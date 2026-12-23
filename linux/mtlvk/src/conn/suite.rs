//! MTLVK_TEST_SUITE=<case file>: replays one recorded wire stream (tests/metal/native/suite) through the same
//! handlers a simulator connection uses, then reads attachments and buffers back and compares them with the
//! expectations recorded on the host. Every refused request, failed completion or wrong value fails the case.
use super::*;

const MAGIC: &[u8; 4] = b"S3D1";
/// {u32 count, u32 timeout_ms[, label]}: that many command buffers complete, each with status Completed; with a label,
/// each one's GPU time and the barriers the runtime placed since the last wait are printed under it.
const P_WAIT: u32 = 0x1_0001;
/// {label, TEX_GETBYTES request, compare spec, expected, care}
const P_CHECK_TEX: u32 = 0x1_0002;
/// {label, u64 buffer, u64 offset, u64 length, compare spec, expected, care}
const P_CHECK_BUF: u32 = 0x1_0003;
/// {u64 buffer, u64 offset, u64 object, u64 add, u32 width, u32 pad}: object's GPU address or resource ID + add.
const P_PATCH: u32 = 0x1_0004;
/// {text}: a note for the log.
const P_NOTE: u32 = 0x1_0005;
/// {text feature, text detail}: the case needs an API the wire does not carry yet; the case fails here.
const P_REQUIRE: u32 = 0x1_0006;
/// {label, u64 buffer, u64 offset, u32 count, u32 cbs, f64 slackNs}: `count` GPU timestamps (C_TIMESTAMP, raw ticks)
/// at the offset, each nonzero, none before the one before it, the last past the first, and the span from the first
/// to the last, at the device's frequency (TS_INFO), within the GPU time of the last `cbs` command buffers waited for
/// (the first one's start to the last one's end) plus the slack (timestamp.rs check_times).
const P_CHECK_TIMES: u32 = 0x1_0073;
/// {label, u64 bufferA, u64 offsetA, u64 bufferB, u64 offsetB, u64 length}: the two ranges hold the same bytes
/// (a resolve's exact copy of values only the GPU knows).
const P_CHECK_SAME: u32 = 0x1_0074;
/// {label, u32 n}: the last timed wait's command buffers placed exactly `n` barriers more than those of the timed wait
/// before it. It holds a barrier to being recorded where the values cannot show it: a CPU driver runs dispatches in order.
const P_CHECK_BARRIERS: u32 = 0x1_0075;
/// {label, u32 offset, u32 length, expected}: the last sparse request's reply (requests 76-79) holds `expected` at
/// `offset`: a sparse texture's tile and tail, a heap's used size.
const P_CHECK_REPLY: u32 = 0x1_0007;
/// {u32 property, u32 0, expected}: what the P_CHECK_TEX after this one expects instead on a GPU whose samplers have no
/// such property (`Instead`): the picture of a sampler that sets none.
const P_INSTEAD: u32 = 0x1_0076;

/// Whether a check of the sampler property `property` (0 lodBias, 1 reductionMode) expects its other picture on the GPU
/// `name`. Apple's Metal Feature Set Tables give both to the Apple10 family (profile 12) and every later one: there the
/// property has to work, whatever `sampler_reads` says. An older GPU's sampler may lack it, and then Metal ignores it.
pub(super) fn instead(name: &str, property: u32) -> Res<bool> {
    let reads = sampler_reads(name);
    let has = match property {
        0 => reads.lod_bias,
        1 => reads.reduction,
        p => return Err(format!("unknown sampler property {p}")),
    };
    Ok(!has && gpu_feature_profile(name) < 12)
}

/// Where a sparse request's reply carries its error text (a u32 length, then the text): after its fixed fields.
fn sparse_err_at(op: u32) -> usize {
    match op {
        SPARSE_POOL_NEW => 8,
        SPARSE_TEX_NEW => 48,
        SPARSE_BUF_NEW => 16,
        _ => usize::MAX,
    }
}

/// How the recorded bytes of one check compare with what the GPU wrote.
struct Spec {
    kind: u32,
    chan: usize,
    pixel: usize,
    fields: Vec<(u32, u32)>,
    tol: f64,
    row: usize,
    care: bool,
}

impl Spec {
    fn read(r: &mut Rd) -> Res<Spec> {
        let (kind, chan, pixel, nfields) = (r.u32(), r.u32() as usize, r.u32() as usize, r.u32() as usize);
        let slots: Vec<(u32, u32)> = (0..4).map(|_| (r.u32(), r.u32())).collect();
        let tol = r.f64();
        let (row, care) = (r.u32() as usize, r.u32() != 0);
        let ok = match kind {
            0 | 1 => matches!(chan, 1 | 2 | 4) && pixel % chan == 0,
            2 => chan == 2 && pixel % 2 == 0,
            3 => chan == 4 && pixel % 4 == 0,
            4 => matches!(pixel, 1 | 2 | 4 | 8) && (1..=4).contains(&nfields),
            5 | 6 => pixel == 4,
            _ => false,
        };
        if r.short || !ok || pixel == 0 || row == 0 || !(tol >= 0.0) {
            return Err(format!("invalid compare spec kind {kind} chan {chan} pixel {pixel}"));
        }
        Ok(Spec { kind, chan, pixel, fields: slots[..nfields.min(4)].to_vec(), tol, row, care })
    }

    /// One pixel's values in the order the case recorded them.
    fn decode(&self, p: &[u8]) -> Vec<f64> {
        let word = |b: &[u8]| b.iter().rev().fold(0u64, |v, &x| (v << 8) | x as u64);
        match self.kind {
            0 => p.chunks_exact(self.chan).map(|c| word(c) as f64).collect(),
            1 => p
                .chunks_exact(self.chan)
                .map(|c| {
                    let bits = 8 * self.chan as u32;
                    let v = word(c);
                    (((v << (64 - bits)) as i64) >> (64 - bits)) as f64
                })
                .collect(),
            2 => p.chunks_exact(2).map(|c| half(u16::from_le_bytes([c[0], c[1]]))).collect(),
            3 => p.chunks_exact(4).map(|c| f32::from_le_bytes(c.try_into().unwrap()) as f64).collect(),
            4 => {
                let v = word(p);
                self.fields.iter().map(|&(shift, width)| ((v >> shift) & ((1u64 << width) - 1)) as f64).collect()
            }
            5 => {
                let v = word(p) as u32;
                vec![small_float(v & 0x7ff, 6), small_float((v >> 11) & 0x7ff, 6), small_float(v >> 22, 5)]
            }
            _ => {
                let v = word(p) as u32;
                let scale = 2f64.powi(((v >> 27) as i32) - 15 - 9);
                vec![(v & 0x1ff) as f64 * scale, ((v >> 9) & 0x1ff) as f64 * scale, ((v >> 18) & 0x1ff) as f64 * scale]
            }
        }
    }

    fn equal(&self, want: &[f64], got: &[f64]) -> bool {
        want.iter().zip(got).all(|(&w, &g)| (w.is_nan() && g.is_nan()) || w == g || (w - g).abs() <= self.tol)
    }
}

fn half(h: u16) -> f64 {
    let (sign, exp, man) = ((h >> 15) as i32, ((h >> 10) & 0x1f) as i32, (h & 0x3ff) as f64);
    let v = match exp {
        0 => man * 2f64.powi(-24),
        31 if man == 0.0 => f64::INFINITY,
        31 => f64::NAN,
        _ => (1.0 + man / 1024.0) * 2f64.powi(exp - 15),
    };
    if sign != 0 { -v } else { v }
}

/// An unsigned float with a 5-bit exponent and `bits` of mantissa (RG11B10Float).
fn small_float(v: u32, bits: u32) -> f64 {
    let (exp, man) = ((v >> bits) as i32, (v & ((1 << bits) - 1)) as f64);
    let one = (1u32 << bits) as f64;
    match exp {
        0 => man / one * 2f64.powi(-14),
        31 if man == 0.0 => f64::INFINITY,
        31 => f64::NAN,
        _ => (1.0 + man / one) * 2f64.powi(exp - 15),
    }
}

fn label(r: &mut Rd) -> Res<String> {
    let n = r.u32() as usize;
    let s = String::from_utf8(r.bytes(n).to_vec()).map_err(err("label"))?;
    if r.short || s.is_empty() || !s.bytes().all(|b| b.is_ascii_alphanumeric() || b"-_.".contains(&b)) {
        return Err("invalid check label".into());
    }
    Ok(s)
}

/// Free-form text (a requirement name or its JSON detail): any UTF-8, unlike a check label.
fn note(r: &mut Rd) -> Res<String> {
    let n = r.u32() as usize;
    let s = String::from_utf8(r.bytes(n).to_vec()).map_err(err("note"))?;
    if r.short || s.is_empty() {
        return Err("invalid requirement text".into());
    }
    Ok(s)
}

/// Compares one readback; returns whether it matched and prints what did not.
fn compare(case: &str, name: &str, spec: &Spec, want: &[u8], care: &[u8], got: &[u8]) -> bool {
    if let Some(dir) = std::env::var_os("MTLVK_SUITE_OUT") {
        let path = std::path::Path::new(&dir).join(format!("{case}.{name}.bin"));
        if let Err(e) = std::fs::write(&path, got) {
            eprintln!("suite: {}: {e}", path.display());
        }
    }
    let mut bad = 0usize;
    let mut cared = 0usize;
    let mut bbox = (usize::MAX, usize::MAX, 0usize, 0usize);
    let mut shown = 0;
    for (i, (w, g)) in want.chunks_exact(spec.pixel).zip(got.chunks_exact(spec.pixel)).enumerate() {
        if spec.care && care[i] == 0 {
            continue;
        }
        cared += 1;
        let (wv, gv) = (spec.decode(w), spec.decode(g));
        if spec.equal(&wv, &gv) {
            continue;
        }
        bad += 1;
        let (x, y) = (i % spec.row, i / spec.row);
        bbox = (bbox.0.min(x), bbox.1.min(y), bbox.2.max(x), bbox.3.max(y));
        if shown < 6 {
            shown += 1;
            println!("suite: {case} {name} ({x},{y}): expected {wv:?} got {gv:?}");
        }
    }
    if bad == 0 {
        println!("suite: {case} {name}: {cared} pixels ok");
        return true;
    }
    println!(
        "suite: {case} {name}: MISMATCH {bad} of {cared} pixels within ({},{})..({},{}) tolerance {}",
        bbox.0, bbox.1, bbox.2, bbox.3, spec.tol
    );
    false
}

fn expected<'a>(r: &mut Rd<'a>, spec: &Spec, len: usize) -> Res<(&'a [u8], &'a [u8])> {
    if len == 0 || len % spec.pixel != 0 || len > 64 << 20 {
        return Err(format!("invalid check length {len}"));
    }
    let want = r.bytes(len);
    let care = if spec.care { r.bytes(len / spec.pixel) } else { &[] };
    if r.short || r.at != r.b.len() {
        return Err("invalid check record".into());
    }
    Ok((want, care))
}

/// `len` bytes of buffer `id` from `off`, read back as a check reads them, or none.
fn read_back(s: &mut State, id: u64, off: u64, len: u64) -> Option<Vec<u8>> {
    let mut q = Wr::default();
    q.u64(id).u64(off).u64(len);
    let reply = s.handle(BUF_READ, &q.0, None)?;
    (reply.get(..4) == Some(&[0; 4]) && reply.len() as u64 == 8 + len).then(|| reply[8..].to_vec())
}

/// Requests whose reply begins with a status word, and those that leave an object behind without a reply.
fn replies(op: u32) -> bool {
    matches!(
        op,
        AS_NEW | BUF_NEW | TEX_NEW | TEX_GETBYTES | BUF_READ | LIB_NEW | FUNC_NEW | CPS_NEW | SAMPLER_NEW | RPS_NEW | DSS_NEW | TEX_NEW_BUF | TEX_VIEW | ICB_NEW | ICB_GPU | PSO_RID | MESH_RPS_NEW
            | super::raster::RRM_NEW | super::timestamp::TS_INFO | CPS_NEW_LINKED | VFT_NEW | VFT_SET | IFT_NEW | IFT_SET | IFT_SET_BUFFER | RPS_LINKED | VFT_NEW_RENDER | TILE_RPS_NEW
            | CPS_LINK | RPS_LINK | LINK_REACH
    )
}

pub(super) fn run(device: &Device, path: &std::path::Path) -> Res<()> {
    let data = std::fs::read(path).map_err(err("read suite case"))?;
    let mut r = Rd::new(&data);
    if r.bytes(4) != MAGIC || r.u32() != 1 {
        return Err("not a suite case (S3D1)".into());
    }
    let case = label(&mut r)?;
    let (tx, rx) = std::sync::mpsc::channel::<Vec<u8>>();
    let tx = Mutex::new(tx);
    let mut s = State::new(
        device.clone(),
        Arc::new(move |op, _, payload| {
            if op == EV_CB_DONE {
                let _ = tx.lock().unwrap().send(payload);
            }
        }),
    )?;
    s.log = std::env::var_os("MTLVK_SUITE_QUIET").is_none();
    let hello = s.handle(HELLO, &2u32.to_le_bytes(), None).ok_or("no HELLO reply")?;
    let mut h = Rd::new(&hello);
    h.bytes(28);
    let n = h.u32() as usize;
    let gpu_name = String::from_utf8_lossy(h.bytes(n)).into_owned();
    println!("suite: case {case} on {gpu_name}");
    // The next texture check's expectation on this GPU, in place of its own (P_INSTEAD).
    let mut other: Option<&[u8]> = None;
    // What each object's creation answered: a buffer's GPU address, a texture's or sampler's resource ID.
    let mut values: HashMap<u64, u64> = HashMap::new();
    // The last sparse request's reply, for P_CHECK_REPLY.
    let mut last_reply: Vec<u8> = Vec::new();
    let (mut step, mut pipelines, mut computes, mut checks, mut failed) = (0usize, 0usize, 0usize, 0usize, 0usize);
    // Each completed command buffer's GPU start and end (EV_CB_DONE, seconds), in completion order.
    let mut gpu: Vec<(f64, f64)> = Vec::new();
    // The runtime's barrier counts at the last wait: a timed wait prints what its command buffer added.
    let mut seen = {
        let m = device.counters().metrics();
        (m.barriers, m.dispatch_hazard_barriers)
    };
    // Renderings the case's render encoders ended and began again inside themselves (a render barrier after a draw
    // that may write memory, among others): on AGX each is one more vertex and fragment kick.
    let interrupts = device.counters().metrics().rendering_interrupts;
    // the barriers of each timed wait
    let mut placed: Vec<u64> = Vec::new();
    while r.at < r.b.len() {
        step += 1;
        let (op, len) = (r.u32(), r.u32() as usize);
        let body = r.bytes(len);
        if r.short {
            return Err(format!("{case}: truncated record {step}"));
        }
        let at = |e: String| format!("{case}: step {step} op {op:#x}: {e}");
        match op {
            P_WAIT => {
                let mut c = Rd::new(body);
                let (n, ms) = (c.u32(), c.u32());
                let timed = if body.len() > 8 { Some(label(&mut c).map_err(at)?) } else { None };
                for i in 0..n {
                    let p = rx.recv_timeout(std::time::Duration::from_millis(ms.max(1000) as u64)).map_err(|_| at(format!("completion {i} of {n} timed out")))?;
                    let mut c = Rd::new(&p);
                    let (cb, status) = (c.u64(), c.u32());
                    if status != 4 {
                        return Err(at(format!("command buffer {cb:#x} status {status}")));
                    }
                    let (start, end) = ({ c.u32(); c.f64() }, c.f64());
                    gpu.push((start, end));
                    if let Some(name) = &timed {
                        let m = device.counters().metrics();
                        println!(
                            "suite: {case}: time {name}: gpu {:.1} us, barriers {}, dispatch hazard barriers {}",
                            (end - start) * 1e6,
                            m.barriers - seen.0,
                            m.dispatch_hazard_barriers - seen.1
                        );
                    }
                }
                let m = device.counters().metrics();
                if timed.is_some() {
                    placed.push(m.barriers - seen.0);
                }
                seen = (m.barriers, m.dispatch_hazard_barriers);
            }
            P_CHECK_TEX => {
                let mut c = Rd::new(body);
                let name = label(&mut c).map_err(at)?;
                let request = c.bytes(8 * 7 + 8 + 24);
                let len = u64::from_le_bytes(request[request.len() - 8..].try_into().unwrap()) as usize;
                let spec = Spec::read(&mut c).map_err(at)?;
                let (mut want, care) = expected(&mut c, &spec, len).map_err(at)?;
                if let Some(other) = other.take() {
                    if other.len() != want.len() {
                        return Err(at(format!("{name}: the other picture has {} bytes of {}", other.len(), want.len())));
                    }
                    println!("suite: {case} {name}: this GPU's samplers lack the property: expecting a sampler without it");
                    want = other;
                }
                let reply = s.handle(TEX_GETBYTES, request, None).ok_or_else(|| at("no getBytes reply".into()))?;
                if reply.get(..4) != Some(&[0; 4]) || reply.len() != 16 + len {
                    return Err(at(format!("getBytes of {name} failed")));
                }
                checks += 1;
                failed += usize::from(!compare(&case, &name, &spec, want, care, &reply[16..]));
            }
            P_INSTEAD => {
                let mut c = Rd::new(body);
                let property = c.u32();
                c.u32();
                if instead(&gpu_name, property).map_err(at)? {
                    other = Some(&body[8..]);
                }
            }
            P_CHECK_BUF => {
                let mut c = Rd::new(body);
                let name = label(&mut c).map_err(at)?;
                let request = c.bytes(24);
                let len = u64::from_le_bytes(request[16..].try_into().unwrap()) as usize;
                let spec = Spec::read(&mut c).map_err(at)?;
                let (want, care) = expected(&mut c, &spec, len).map_err(at)?;
                let reply = s.handle(BUF_READ, request, None).ok_or_else(|| at("no buffer read reply".into()))?;
                if reply.get(..4) != Some(&[0; 4]) || reply.len() != 8 + len {
                    return Err(at(format!("buffer read of {name} failed")));
                }
                checks += 1;
                failed += usize::from(!compare(&case, &name, &spec, want, care, &reply[8..]));
            }
            P_CHECK_TIMES => {
                let mut c = Rd::new(body);
                let name = label(&mut c).map_err(at)?;
                let (buf, off, n, cbs, slack) = (c.u64(), c.u64(), c.u32() as u64, c.u32() as usize, c.f64());
                if c.short || c.at != body.len() || !(2..=1 << 16).contains(&n) || cbs == 0 || cbs > gpu.len() || !(slack >= 0.0) {
                    return Err(at("invalid timestamp check record".into()));
                }
                let freq = s.ts_frequency().map_err(at)?;
                let got = read_back(&mut s, buf, off, 8 * n).ok_or_else(|| at(format!("buffer read of {name} failed")))?;
                let ticks: Vec<u64> = got.chunks_exact(8).map(|b| u64::from_le_bytes(b.try_into().unwrap())).collect();
                let runs = &gpu[gpu.len() - cbs..];
                let window_ns = (runs[cbs - 1].1 - runs[0].0) * 1e9;
                checks += 1;
                match super::timestamp::check_times(&ticks, freq, window_ns, slack) {
                    Ok(what) => println!("suite: {case} {name}: {what}"),
                    Err(what) => {
                        println!("suite: {case} {name}: MISMATCH {what}");
                        failed += 1;
                    }
                }
            }
            P_CHECK_BARRIERS => {
                let mut c = Rd::new(body);
                let name = label(&mut c).map_err(at)?;
                let more = c.u32() as u64;
                let &[.., before, last] = placed.as_slice() else {
                    return Err(at("a barrier check needs two timed waits before it".into()));
                };
                if c.short || c.at != body.len() {
                    return Err(at("invalid barrier check record".into()));
                }
                checks += 1;
                let same = last == before + more;
                failed += usize::from(!same);
                println!("suite: {case} {name}: {}{last} barriers, {before} without, {more} more expected", if same { "" } else { "MISMATCH " });
            }
            P_CHECK_SAME => {
                let mut c = Rd::new(body);
                let name = label(&mut c).map_err(at)?;
                let (a, ao, b, bo, len) = (c.u64(), c.u64(), c.u64(), c.u64(), c.u64());
                if c.short || c.at != body.len() || len == 0 || len > 64 << 20 {
                    return Err(at("invalid same-bytes check record".into()));
                }
                let x = read_back(&mut s, a, ao, len).ok_or_else(|| at(format!("buffer read of {name} (first) failed")))?;
                let y = read_back(&mut s, b, bo, len).ok_or_else(|| at(format!("buffer read of {name} (second) failed")))?;
                checks += 1;
                match x.iter().zip(&y).position(|(p, q)| p != q) {
                    None => println!("suite: {case} {name}: {len} bytes the same"),
                    Some(i) => {
                        println!("suite: {case} {name}: MISMATCH from byte {i} of {len}: {:02x?} vs {:02x?}", &x[i..len.min(i as u64 + 16) as usize], &y[i..len.min(i as u64 + 16) as usize]);
                        failed += 1;
                    }
                }
            }
            P_PATCH => {
                let mut c = Rd::new(body);
                let (buf, off, obj, add, width) = (c.u64(), c.u64(), c.u64(), c.u64(), c.u32());
                let value = values.get(&obj).ok_or_else(|| at(format!("object {obj:#x} has no address or resource ID")))?.wrapping_add(add);
                if value == add || !matches!(width, 4 | 8) {
                    return Err(at(format!("object {obj:#x}: zero address or bad width {width}")));
                }
                let b = s.buf(buf).map_err(at)?;
                let contents = b.contents().ok_or_else(|| at("patched buffer is not host visible".into()))?;
                if off + width as u64 > b.length() {
                    return Err(at("patch outside the buffer".into()));
                }
                // SAFETY: width bytes inside the buffer's contents, checked above.
                unsafe { std::ptr::copy_nonoverlapping(value.to_le_bytes().as_ptr(), contents.as_ptr().add(off as usize), width as usize) };
            }
            P_NOTE => println!("suite: {case}: {}", String::from_utf8_lossy(body)),
            P_CHECK_REPLY => {
                let mut c = Rd::new(body);
                let name = label(&mut c).map_err(at)?;
                let (offset, len) = (c.u32() as usize, c.u32() as usize);
                let want = c.bytes(len);
                if c.short {
                    return Err(at("truncated reply check".into()));
                }
                let got = last_reply.get(offset..offset + len).ok_or_else(|| at(format!("{name}: reply of {} bytes", last_reply.len())))?;
                checks += 1;
                if got != want {
                    println!("suite: {case} {name}: expected {want:02x?} got {got:02x?}");
                    failed += 1;
                }
            }
            // x86Sim Metal 4 sparse (conn/sparse.rs): requests 76-79
            SPARSE_POOL_NEW | SPARSE_TEX_NEW | SPARSE_BUF_NEW | SPARSE_POOL_USED => {
                let reply = s.handle(op, body, None).ok_or_else(|| at("no sparse reply".into()))?;
                if reply.get(..4) != Some(&[0; 4]) {
                    let text = reply.get(sparse_err_at(op).saturating_add(4)..).map(String::from_utf8_lossy).unwrap_or_default();
                    return Err(at(format!("refused {text}")));
                }
                if matches!(op, SPARSE_TEX_NEW | SPARSE_BUF_NEW) {
                    // a texture's resource ID, a buffer's GPU address
                    values.insert(Rd::new(body).u64(), Rd::new(&reply[8..]).u64());
                }
                last_reply = reply;
            }
            P_REQUIRE => {
                let mut c = Rd::new(body);
                let feature = note(&mut c).map_err(at)?;
                let detail = note(&mut c).unwrap_or_default();
                println!("suite: {case}: requires {feature} (no wire op yet): {detail}");
                return Err(at(format!("requires {feature} (no wire op yet)")));
            }
            // indirect command buffers (icb.rs): the handlers only log a refusal, so call them directly
            ICB_ENCODE => s.icb_encode(&mut Rd::new(body)).map_err(at)?,
            ICB_RESET => s.icb_reset(&mut Rd::new(body)).map_err(at)?,
            TEX_REPLACE => {
                // The handler only logs a refusal: call it directly so the case fails.
                s.tex_replace(&mut Rd::new(body)).map_err(at)?;
            }
            BUF_WRITE => {
                let mut c = Rd::new(body);
                let (id, off, n) = (c.u64(), c.u64(), c.u64());
                let fits = {
                    let b = s.buf(id).map_err(at)?;
                    b.contents().is_some() && off.checked_add(n).is_some_and(|end| end <= b.length()) && n as usize + 24 == body.len()
                };
                if !fits {
                    return Err(at(format!("buffer write {id:#x} +{off} {n} does not fit")));
                }
                s.handle(op, body, None);
            }
            QUEUE_NEW | EVENT_NEW => {
                s.handle(op, body, None);
                let id = Rd::new(body).u64();
                if !s.objs.contains_key(&id) {
                    return Err(at(format!("object {id:#x} was not created")));
                }
            }
            CB_COMMIT | OBJ_DEL | EVENT_SET => {
                if s.handle(op, body, None).is_some() {
                    return Err(at("unexpected reply".into()));
                }
            }
            AS_SIZES | AS_RESOURCE_ID => {
                let reply = s.handle(op, body, None).ok_or_else(|| at("missing AS reply".into()))?;
                if reply.len() != if op == AS_SIZES { 24 } else { 8 } {
                    return Err(at("bad AS reply length".into()));
                }
                let value = Rd::new(&reply).u64();
                if op == AS_RESOURCE_ID {
                    values.insert(Rd::new(body).u64(), value);
                } else if value == 0 {
                    return Err(at("AS sizes refused".into()));
                }
            }
            _ if replies(op) => {
                let reply = s.handle(op, body, None).ok_or_else(|| at("no reply".into()))?;
                if reply.get(..4) != Some(&[0; 4]) {
                    let text = reply.get(12..).map(String::from_utf8_lossy).unwrap_or_default();
                    return Err(at(format!("refused {text}")));
                }
                // An older client's TILE_RPS_NEW carries no id (no body); mtlvk refuses it before this point
                let id = if body.len() >= 8 { Rd::new(body).u64() } else { 0 };
                match op {
                    // ICB_GPU / PSO_RID: the resource ID an argument buffer holds (P_PATCH)
                    AS_NEW | BUF_NEW | TEX_NEW | SAMPLER_NEW | TEX_NEW_BUF | TEX_VIEW | ICB_GPU | PSO_RID => {
                        values.insert(id, Rd::new(&reply[8..]).u64());
                    }
                    RPS_NEW | TILE_RPS_NEW => {
                        s.rps(id).map_err(at)?;
                        pipelines += 1;
                    }
                    CPS_NEW | CPS_NEW_LINKED | CPS_LINK => {
                        if matches!(s.objs.get(&id), Some(Obj::PsoFailed)) {
                            return Err(at("compute pipeline failed".into()));
                        }
                        computes += 1;
                    }
                    _ => {}
                }
            }
            _ => return Err(at("unknown request".into())),
        }
    }
    if step == 0 || checks == 0 {
        return Err(format!("{case}: no checks"));
    }
    println!(
        "suite: {case}: renderings interrupted {}",
        device.counters().metrics().rendering_interrupts - interrupts
    );
    println!("suite: {case}: {pipelines} render pipelines, {computes} compute pipelines, {checks} checks, {failed} mismatched");
    if failed != 0 {
        return Err(format!("{case}: {failed} of {checks} checks mismatched"));
    }
    Ok(())
}
