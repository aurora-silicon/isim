//! The native compute suite (`MTLVK_TEST_COMPUTE=<dir>`): the Apple-compiled kernels of
//! `<dir>/compute.metallib`, built from `compute.metal` beside this file, driven through
//! metalhostd's wire protocol and checked exactly against results computed on the host. A
//! refused pipeline, a failed command buffer or one wrong byte fails its test.
//! `MTLVK_TEST_COMPUTE_ONLY=a,b` runs only those tests; `MTLVK_TEST_COMPUTE_SKIP=a,b` reports
//! those as skipped. `dylib` also needs `<dir>/libcompute_dy.metallib` and
//! `<dir>/compute_dylib.metallib`, built from `compute_dylib.metal` as it says, and is skipped
//! without them.
use super::*;

const POISON: u32 = 0xdead_beef;
const READ: u64 = 1;
const WRITE: u64 = 2;
const RGBA8: u32 = 70;
const RGBA32U: u32 = 123;
const R32F: u32 = 55;
const RGBA16F: u32 = 115;
const BGRA8: u32 = 80;
const RGBA8_SRGB: u32 = 71;
const RENDER_TARGET: u64 = 4;
/// Metal's private `MTLTextureUsageBlockWritesOnly`.
const BLOCK_WRITES_ONLY: u64 = 0x1_0000;
const R32U: u32 = 53;
const R32I: u32 = 54;
const TBUFFER: u32 = 9;
const T1D: u32 = 0;
const T1DARRAY: u32 = 1;
const T2D: u32 = 2;
const T2DARRAY: u32 = 3;
const TCUBE: u32 = 5;
const T3D: u32 = 7;
// MTLDataType
const INT: u32 = 29;
const UINT: u32 = 33;
const FLOAT: u32 = 3;
const HALF2: u32 = 17;
const BOOL: u32 = 53;

fn le<T: Copy, const N: usize>(v: &[T], f: impl Fn(T) -> [u8; N]) -> Vec<u8> {
    v.iter().flat_map(|x| f(*x)).collect()
}
fn u32s(v: &[u32]) -> Vec<u8> {
    le(v, u32::to_le_bytes)
}
fn words(b: &[u8]) -> Vec<u32> {
    b.chunks_exact(4).map(|w| u32::from_le_bytes(w.try_into().unwrap())).collect()
}
/// `f(x, y, z)` over `size`, x fastest.
fn texels(size: [u64; 3], f: &dyn Fn(u32, u32, u32) -> u32) -> Vec<u32> {
    let [w, h, d] = size.map(|n| n as u32);
    (0..d).flat_map(|z| (0..h).flat_map(move |y| (0..w).map(move |x| f(x, y, z)))).collect()
}

fn poison(n: usize) -> Vec<u8> {
    u32s(&vec![POISON; n])
}

/// The binary16 bits of a value exactly representable as a normal half (or zero).
fn half(v: f32) -> u16 {
    let b = v.to_bits();
    if v == 0.0 {
        return (b >> 16) as u16;
    }
    let exp = ((b >> 23) & 0xff) as i32 - 127 + 15;
    assert!((1..31).contains(&exp) && b & 0x1fff == 0, "{v} is no exact half");
    ((b >> 16) & 0x8000) as u16 | (exp as u16) << 10 | ((b >> 13) & 0x3ff) as u16
}

/// One command buffer's compute commands.
#[derive(Default)]
struct Pass {
    stream: Wr,
    count: u32,
}

impl Pass {
    fn new(concurrent: bool) -> Self {
        let mut p = Pass::default();
        p.cmd(C_CS_BEGIN, Wr::default().u32(concurrent as u32).u32(0));
        p
    }
    fn cmd(&mut self, op: u32, body: &Wr) -> &mut Self {
        self.stream.u32(op).u32(body.0.len() as u32).bytes(&body.0);
        self.count += 1;
        self
    }
    fn pipeline(&mut self, p: u64) -> &mut Self {
        self.cmd(C_CS_PIPELINE, Wr::default().u64(p))
    }
    fn buffer(&mut self, id: u64, offset: u64, index: u32) -> &mut Self {
        self.cmd(C_CS_BUFFER, Wr::default().u64(id).u64(offset).u32(index))
    }
    fn offset(&mut self, offset: u64, index: u32) -> &mut Self {
        self.cmd(C_CS_BUFFER_OFFSET, Wr::default().u64(offset).u32(index))
    }
    fn bytes(&mut self, index: u32, data: &[u8]) -> &mut Self {
        self.cmd(C_CS_BYTES, Wr::default().u32(index).u32(data.len() as u32).bytes(data))
    }
    /// `setBuffer:offset:attributeStride:atIndex:`.
    fn buffer_stride(&mut self, id: u64, offset: u64, stride: u32, index: u32) -> &mut Self {
        self.cmd(C_CS_BUFFER_STRIDE, Wr::default().u64(id).u64(offset).u64(stride.into()).u32(index).u32(0))
    }
    /// `setBufferOffset:attributeStride:atIndex:`.
    fn offset_stride(&mut self, offset: u64, stride: u32, index: u32) -> &mut Self {
        self.cmd(C_CS_BUFFER_OFFSET_STRIDE, Wr::default().u64(offset).u64(stride.into()).u32(index).u32(0))
    }
    /// `setBytes:length:attributeStride:atIndex:`.
    fn bytes_stride(&mut self, index: u32, stride: u32, data: &[u8]) -> &mut Self {
        let mut w = Wr::default();
        w.u64(stride.into()).u32(index).u32(data.len() as u32).bytes(data);
        self.cmd(C_CS_BYTES_STRIDE, &w)
    }
    fn texture(&mut self, id: u64, index: u32) -> &mut Self {
        self.cmd(C_CS_TEXTURE, Wr::default().u64(id).u32(index).u32(0))
    }
    fn sampler(&mut self, id: u64, index: u32) -> &mut Self {
        self.cmd(C_CS_SAMPLER, Wr::default().u64(id).u32(index).u32(0).u32(0).u32(0))
    }
    fn tgmem(&mut self, len: u32, index: u32) -> &mut Self {
        self.cmd(C_CS_TGMEM, Wr::default().u32(len).u32(index))
    }
    fn dispatch(&mut self, groups: bool, grid: [u64; 3], group: [u64; 3]) -> &mut Self {
        let mut w = Wr::default();
        w.u32(groups as u32).u32(0);
        for v in grid.into_iter().chain(group) {
            w.u64(v);
        }
        self.cmd(C_CS_DISPATCH, &w)
    }
    fn threads(&mut self, grid: [u64; 3], group: [u64; 3]) -> &mut Self {
        self.dispatch(false, grid, group)
    }
    fn groups(&mut self, groups: [u64; 3], group: [u64; 3]) -> &mut Self {
        self.dispatch(true, groups, group)
    }
    fn indirect(&mut self, buffer: u64, offset: u64, group: [u64; 3]) -> &mut Self {
        let mut w = Wr::default();
        w.u64(buffer).u64(offset).u64(group[0]).u64(group[1]).u64(group[2]);
        self.cmd(C_CS_DISPATCH_INDIRECT, &w)
    }
    fn barrier(&mut self) -> &mut Self {
        self.cmd(C_CS_BARRIER, Wr::default().u64(1))
    }
    /// `useResource:usage:` of buffer `id` (`usage`: Metal's read 1, write 2).
    fn use_buffer(&mut self, id: u64, usage: u32) -> &mut Self {
        self.cmd(C_CS_USE, Wr::default().u64(id).u32(usage).u32(0))
    }
    fn stage_in(&mut self, origin: [u64; 3], size: [u64; 3]) -> &mut Self {
        let mut w = Wr::default();
        for v in origin.into_iter().chain(size) {
            w.u64(v);
        }
        self.cmd(C_CS_STAGE_IN_REGION, &w)
    }
    /// `setStageInRegionWithIndirectBuffer:indirectBufferOffset:`.
    /// `setImageblockWidth:height:`.
    fn imageblock(&mut self, width: u32, height: u32) -> &mut Self {
        self.cmd(C_CS_IMAGEBLOCK, Wr::default().u32(width).u32(height))
    }
    fn stage_in_indirect(&mut self, buffer: u64, offset: u64) -> &mut Self {
        self.cmd(C_CS_STAGE_IN_REGION_INDIRECT, Wr::default().u64(buffer).u64(offset))
    }
}

struct Suite {
    s: State,
    done: std::sync::mpsc::Receiver<Vec<u8>>,
    next: u64,
    lib: u64,
    queue: u64,
}

impl Suite {
    fn id(&mut self) -> u64 {
        self.next += 1;
        self.next
    }

    fn ok(&mut self, op: u32, body: &Wr, what: &str) -> Res<Vec<u8>> {
        let reply = self.s.handle(op, &body.0, None).ok_or_else(|| format!("{what}: no reply"))?;
        if reply.get(..4) != Some(&[0; 4]) {
            return Err(format!("{what} failed"));
        }
        Ok(reply)
    }

    fn buffer(&mut self, bytes: &[u8]) -> Res<u64> {
        let id = self.id();
        self.ok(BUF_NEW, Wr::default().u64(id).u64(bytes.len() as u64).u64(0).u64(0).u32(0).u32(0), "BUF_NEW")?;
        self.s.handle(BUF_WRITE, &Wr::default().u64(id).u64(0).u64(bytes.len() as u64).bytes(bytes).0, None);
        if self.read(id, bytes.len())? != bytes {
            return Err(format!("buffer {id} initialization failed"));
        }
        Ok(id)
    }

    /// A buffer holding `bytes`, and its GPU address (BUF_NEW's reply).
    fn addressed(&mut self, bytes: &[u8]) -> Res<(u64, u64)> {
        let id = self.id();
        let reply = self.ok(BUF_NEW, Wr::default().u64(id).u64(bytes.len() as u64).u64(0).u64(0).u32(0).u32(0), "BUF_NEW")?;
        let address = reply.get(8..16).and_then(|b| b.try_into().ok()).map(u64::from_le_bytes).unwrap_or(0);
        if address == 0 {
            return Err(format!("buffer {id}: no GPU address"));
        }
        self.s.handle(BUF_WRITE, &Wr::default().u64(id).u64(0).u64(bytes.len() as u64).bytes(bytes).0, None);
        if self.read(id, bytes.len())? != bytes {
            return Err(format!("buffer {id} initialization failed"));
        }
        Ok((id, address))
    }

    /// The runtime's hazard barriers before dispatches so far (`Metrics::dispatch_hazard_barriers`).
    fn hazards(&self) -> u64 {
        self.s.device.counters().metrics().dispatch_hazard_barriers
    }

    fn read(&mut self, id: u64, len: usize) -> Res<Vec<u8>> {
        let reply = self.ok(BUF_READ, Wr::default().u64(id).u64(0).u64(len as u64), "BUF_READ")?;
        if reply.len() != 8 + len {
            return Err(format!("buffer {id} readback length {}", reply.len()));
        }
        Ok(reply[8..].to_vec())
    }

    fn words(&mut self, id: u64, n: usize) -> Res<Vec<u32>> {
        Ok(words(&self.read(id, 4 * n)?))
    }

    /// A private texture: `size` in texels, `layers` its array length (6 faces for a cube).
    fn texture(&mut self, ty: u32, pf: u32, size: [u64; 3], mips: u32, layers: u64, usage: u64) -> Res<u64> {
        let id = self.id();
        let mut w = Wr::default();
        w.u64(id).u32(ty).u32(pf).u64(size[0]).u64(size[1]).u64(size[2]).u32(mips).u32(1).u64(layers);
        w.u64(0x20).u64(usage).u32(0x0504_0302).u32(1);
        self.ok(TEX_NEW, &w, "TEX_NEW")?;
        Ok(id)
    }

    /// A view of `parent`: `levels` and `slices` as (first, count).
    fn view(&mut self, parent: u64, pf: u32, ty: u32, levels: (u64, u64), slices: (u64, u64)) -> Res<u64> {
        let id = self.id();
        let mut w = Wr::default();
        w.u64(id).u64(parent).u32(pf).u32(ty).u64(levels.0).u64(levels.1).u64(slices.0).u64(slices.1);
        w.u32(0).u32(0);
        self.ok(TEX_VIEW, &w, "TEX_VIEW")?;
        Ok(id)
    }

    /// Fill level `level`, slice `slice` of an r32 texture of that level's `size` with `f(x, y, z)`.
    fn fill(&mut self, id: u64, size: [u64; 3], level: u32, slice: u32, f: &dyn Fn(u32, u32, u32) -> u32) -> Res<Vec<u32>> {
        let v = texels(size, f);
        self.replace(id, size, level, slice, 4, &u32s(&v))?;
        Ok(v)
    }

    /// A texture buffer of `n` texels of `pf` over the start of `buffer`, `texel` bytes each.
    fn texel_buffer(&mut self, buffer: u64, pf: u32, n: u64, texel: u64, usage: u64) -> Res<u64> {
        self.texel_buffer_at(buffer, 0, pf, n, texel, usage)
    }

    /// A texture buffer of `n` texels at `offset` bytes into `buffer`.
    fn texel_buffer_at(&mut self, buffer: u64, offset: u64, pf: u32, n: u64, texel: u64, usage: u64) -> Res<u64> {
        let id = self.id();
        let mut w = Wr::default();
        w.u64(id).u64(buffer).u32(TBUFFER).u32(pf).u64(n).u64(1).u64(1).u32(1).u32(1).u64(1);
        w.u64(0).u64(usage).u32(0x0504_0302).u32(1);
        w.u64(offset).u64(n * texel).u32(0).u32(0);
        self.ok(TEX_NEW_BUF, &w, "TEX_NEW_BUF")?;
        Ok(id)
    }

    fn region(id: u64, size: [u64; 3], level: u32, slice: u32, texel: u64) -> Wr {
        let (bpr, bpi) = (size[0] * texel, size[0] * size[1] * texel);
        let mut w = Wr::default();
        w.u64(id).u64(0).u64(0).u64(0).u64(size[0]).u64(size[1]).u64(size[2]);
        w.u32(level).u32(slice).u64(bpr).u64(bpi).u64(bpi * size[2]);
        w
    }

    fn replace(&mut self, id: u64, size: [u64; 3], level: u32, slice: u32, texel: u64, bytes: &[u8]) -> Res<()> {
        let mut w = Self::region(id, size, level, slice, texel);
        if bytes.len() as u64 != size.iter().product::<u64>() * texel {
            return Err("texture upload size".into());
        }
        w.bytes(bytes);
        self.s.handle(TEX_REPLACE, &w.0, None);
        if self.get(id, size, level, slice, texel)? != bytes {
            return Err(format!("texture {id} level {level} slice {slice} initialization failed"));
        }
        Ok(())
    }

    fn get(&mut self, id: u64, size: [u64; 3], level: u32, slice: u32, texel: u64) -> Res<Vec<u8>> {
        let len = (size.iter().product::<u64>() * texel) as usize;
        let reply = self.ok(TEX_GETBYTES, &Self::region(id, size, level, slice, texel), "TEX_GETBYTES")?;
        if reply.len() != 16 + len {
            return Err(format!("texture {id} readback length {}", reply.len()));
        }
        Ok(reply[16..].to_vec())
    }

    fn sampler(&mut self, filter: u32, address: u32, normalized: bool) -> Res<u64> {
        let id = self.id();
        let mut w = Wr::default();
        w.u64(id).u32(filter).u32(filter).u32(0).u32(address).u32(address).u32(address).u32(0);
        w.u32(normalized as u32).u32(0f32.to_bits()).u32(f32::MAX.to_bits()).u32(0).u32(1).u32(0);
        self.ok(SAMPLER_NEW, &w, "SAMPLER_NEW")?;
        Ok(id)
    }

    /// A pipeline of the suite's kernel `name`. Constants are (index or u32::MAX, type, name, bytes).
    /// Returns the pipeline and its (execution width, maximum threads, static threadgroup bytes).
    fn kernel(&mut self, name: &str, consts: &[(u32, u32, &str, Vec<u8>)], max_total: u32) -> Res<(u64, (u32, u32, u32))> {
        let f = self.id();
        let mut w = Wr::default();
        w.u64(f).u64(self.lib).u32(name.len() as u32).u32(consts.len() as u32).bytes(name.as_bytes());
        for (index, ty, cname, bytes) in consts {
            w.u32(*index).u32(*ty).u32(bytes.len() as u32).u32(cname.len() as u32);
            w.bytes(cname.as_bytes()).bytes(bytes);
        }
        self.ok(FUNC_NEW, &w, name)?;
        let p = self.id();
        let info = self.s.cps_new(p, f, max_total, false, None).map_err(|e| refused(p, name, e.into()))?;
        Ok((p, info))
    }

    /// A pipeline of the suite's `[[stage_in]]` kernel `name` under the stage input descriptor `si`.
    fn stage_kernel(&mut self, name: &str, si: StageInputDescriptor) -> Res<u64> {
        let f = self.id();
        let mut w = Wr::default();
        w.u64(f).u64(self.lib).u32(name.len() as u32).u32(0).bytes(name.as_bytes());
        self.ok(FUNC_NEW, &w, name)?;
        let p = self.id();
        self.s.cps_new(p, f, 0, false, Some(si)).map_err(|e| refused(p, name, e.into()))?;
        Ok(p)
    }

    fn run(&mut self, mut pass: Pass) -> Res<()> {
        pass.cmd(C_CS_END, &Wr::default());
        let cb = self.id();
        let mut commit = Wr::default();
        commit.u64(self.queue).u64(cb).u32(pass.count).u32(0).bytes(&pass.stream.0);
        self.s.handle(CB_COMMIT, &commit.0, None);
        let result = self
            .done
            .recv_timeout(std::time::Duration::from_secs(20))
            .map_err(err("command buffer completion"))?;
        let mut r = Rd::new(&result);
        let (id, status, error) = (r.u64(), r.u32(), r.u32());
        if r.short || (id, status, error) != (cb, 4, 0) || self.s.skip_draws.get() {
            return Err(format!("command buffer {id}: status {status}, error {error}"));
        }
        Ok(())
    }
}

/// Compares `got` with `want` over `want`'s length and the rest of `got` with POISON.
fn expect(what: &str, got: &[u32], want: &[u32]) -> Res<()> {
    for (i, g) in got.iter().enumerate() {
        let w = want.get(i).copied().unwrap_or(POISON);
        if *g != w {
            let zone = if i < want.len() { "" } else { " (guard band)" };
            return Err(format!("{what}[{i}]{zone}: got {g:#x}, expected {w:#x}"));
        }
    }
    Ok(())
}

fn arith(t: &mut Suite) -> Res<String> {
    const N: usize = 1000;
    const PAD: usize = 64;
    let a: Vec<i32> = (0..N as i32).map(|i| i.wrapping_mul(-1_640_531_535) ^ (i << 7)).collect();
    let x: Vec<f32> = (0..N).map(|i| (i % 64) as f32 * 0.25 - 8.0).collect();
    let y: Vec<f32> = (0..N).map(|i| (i % 32) as f32 * 0.5 - 3.75).collect(); // never ±0: max(0, -0) picks either
    let (k, f, h, v) = (7i32, 1.5f32, 0.75f32, [0.0f32, 1.0, 0.0, -0.25]);
    let (p, _) = t.kernel("c_arith", &[], 0)?;
    let ba = t.buffer(&le(&a, i32::to_le_bytes))?;
    let bx = t.buffer(&le(&x, f32::to_le_bytes))?;
    let by = t.buffer(&le(&y, |v| half(v).to_le_bytes()))?;
    let oi = t.buffer(&poison(4 * N + PAD))?;
    let of = t.buffer(&poison(2 * N + PAD))?;
    let oh = t.buffer(&poison(N + PAD))?;
    let mut params = Wr::default();
    params.u32(N as u32).i32(k).u32(f.to_bits()).u32(u32::from(half(h)) | 0xabcd << 16);
    for c in v {
        params.u32(c.to_bits());
    }
    let mut pass = Pass::new(false);
    pass.pipeline(p);
    for (i, b) in [ba, bx, by, oi, of, oh].into_iter().enumerate() {
        pass.buffer(b, 0, i as u32);
    }
    pass.bytes(6, &params.0).threads([N as u64, 1, 1], [64, 1, 1]);
    t.run(pass)?;
    let mut wi = Vec::new();
    let mut wf = Vec::new();
    let mut wh = Vec::new();
    for i in 0..N {
        let a = a[i];
        let d = k + (i & 7) as i32 + 1;
        let hi = ((a as i64 * 0x12345) >> 32) as i32;
        wi.extend([
            a.wrapping_mul(k).wrapping_add(a >> 3),
            (a ^ 0x5a5a).wrapping_sub(a.min(k)),
            a / d,
            ((a as u32).count_ones() as i32)
                .wrapping_add(((a as u32) | 1).leading_zeros() as i32)
                .wrapping_add(hi)
                .wrapping_add(((a as u32) >> (i & 31)) as i32),
        ]);
        wf.extend([x[i] * f + v[1], (x[i] - 3.0).abs() + (x[i] * 0.5).floor() + v[3]]);
        wh.extend([half(y[i] * h + 0.5), half(y[i].max(-y[i] * 2.0))]);
    }
    let wi: Vec<u32> = wi.into_iter().map(|v| v as u32).collect();
    expect("int", &t.words(oi, 4 * N + PAD)?, &wi)?;
    let wf: Vec<u32> = wf.into_iter().map(f32::to_bits).collect();
    expect("float", &t.words(of, 2 * N + PAD)?, &wf)?;
    let wh: Vec<u32> = wh.chunks(2).map(|c| u32::from(c[0]) | u32::from(c[1]) << 16).collect();
    expect("half", &t.words(oh, N + PAD)?, &wh)?;
    Ok(format!("{N} ragged threads x int/float/half"))
}

fn atomics(t: &mut Suite) -> Res<String> {
    const N: usize = 4096;
    let input: Vec<i32> = (0..N as u32).map(|i| (i.wrapping_mul(2_654_435_761) as i32) >> 3).collect();
    let (p, _) = t.kernel("c_atomic", &[], 0)?;
    let count = t.buffer(&u32s(&[0]))?;
    let lowest = t.buffer(&i32::MAX.to_le_bytes())?;
    let highest = t.buffer(&u32s(&[0]))?;
    let mut hist = vec![0u32; 70];
    hist[66] = 1_000_000;
    hist[67] = u32::MAX;
    hist[68] = 0x1234_5678;
    hist[69] = POISON;
    let bh = t.buffer(&u32s(&hist))?;
    let order = t.buffer(&poison(N))?;
    let bin = t.buffer(&le(&input, i32::to_le_bytes))?;
    let sums = t.buffer(&poison(N / 256 + 4))?;
    let fsum = t.buffer(&0f32.to_le_bytes())?;
    let mut pass = Pass::new(false);
    pass.pipeline(p);
    for (i, b) in [count, lowest, highest, bh, order, bin, sums, fsum].into_iter().enumerate() {
        pass.buffer(b, 0, i as u32);
    }
    pass.groups([(N / 256) as u64, 1, 1], [256, 1, 1]);
    t.run(pass)?;
    expect("count", &t.words(count, 1)?, &[N as u32])?;
    let mut seen = vec![false; N];
    for v in t.words(order, N)? {
        if v as usize >= N || std::mem::replace(&mut seen[v as usize], true) {
            return Err(format!("order: {v:#x} repeated or out of range"));
        }
    }
    let min = *input.iter().min().unwrap();
    expect("min", &t.words(lowest, 1)?, &[min as u32])?;
    let max = input.iter().map(|v| *v as u32 ^ 0x8000_0000).max().unwrap();
    expect("max", &t.words(highest, 1)?, &[max])?;
    let mut want = vec![0u32; 70];
    let xor = input.iter().fold(0u32, |a, v| a ^ *v as u32);
    for v in &input {
        want[(*v as u32 & 63) as usize] += 1;
    }
    want[64] = xor;
    want[65] = u32::MAX;
    want[66] = 1_000_000u32.wrapping_sub(3 * N as u32);
    want[67] = 0x8000_0000;
    want[68] = 0x1234_5678 ^ xor;
    let mut got = t.words(bh, 70)?;
    if got[69] as usize >= N {
        return Err(format!("exchange left {:#x}", got[69]));
    }
    got.truncate(69);
    want.truncate(69);
    expect("hist", &got, &want)?;
    expect("tg sums", &t.words(sums, N / 256 + 4)?, &vec![256 * 257 / 2; N / 256])?;
    expect("float sum", &t.words(fsum, 1)?, &[(N as f32 * 0.5).to_bits()])?;
    Ok(format!("{N} threads: 13 device atomics, threadgroup atomic, CAS loop, float add"))
}

fn reduce(t: &mut Suite) -> Res<String> {
    const G: usize = 64;
    let n = 256 * G;
    let input: Vec<u32> = (0..n as u32).map(|i| i.wrapping_mul(2_654_435_761)).collect();
    let (p, (_, _, stat)) = t.kernel("c_reduce_static", &[], 0)?;
    if stat != 1024 {
        return Err(format!("static threadgroup memory {stat}, expected 1024"));
    }
    let bin = t.buffer(&u32s(&input))?;
    let out = t.buffer(&poison(G + 8))?;
    let mut pass = Pass::new(false);
    pass.pipeline(p).buffer(bin, 0, 0).buffer(out, 0, 1).groups([G as u64, 1, 1], [256, 1, 1]);
    t.run(pass)?;
    let want: Vec<u32> = input.chunks(256).map(|c| c.iter().fold(0u32, |a, v| a.wrapping_add(*v))).collect();
    expect("static", &t.words(out, G + 8)?, &want)?;

    // Dynamic threadgroup memory beside static: two layouts of one pipeline.
    let (p, (_, _, stat)) = t.kernel("c_reduce_dynamic", &[], 0)?;
    let mut detail = format!("static {G}x256; dynamic static={stat}");
    for (local, lens, bias) in [(128usize, [512u32, 1024], 1000u32), (64, [1024, 2048], 2000)] {
        let groups = n / local;
        let out = t.buffer(&poison(4 * groups + 8))?;
        let mut pass = Pass::new(false);
        pass.pipeline(p).buffer(bin, 0, 0).buffer(out, 0, 1).bytes(2, &bias.to_le_bytes());
        pass.tgmem(lens[0], 0).tgmem(lens[1], 1).groups([groups as u64, 1, 1], [local as u64, 1, 1]);
        t.run(pass)?;
        let mut want = Vec::new();
        for (g, c) in input.chunks(local).enumerate() {
            let (arg, max) = c.iter().map(|v| v.wrapping_mul(3)).enumerate().max_by_key(|(_, v)| *v).unwrap();
            want.extend([c.iter().fold(0u32, |a, v| a.wrapping_add(*v)), max, arg as u32, (g as u32 & 31) * 7 + bias]);
        }
        expect(&format!("dynamic {local}"), &t.words(out, 4 * groups + 8)?, &want)?;
        detail += &format!(", {groups}x{local} tg {lens:?}");
    }

    let (p, (_, _, stat)) = t.kernel("c_bigtg", &[], 0)?;
    if stat != 32768 {
        return Err(format!("c_bigtg static threadgroup memory {stat}, expected 32768"));
    }
    let out = t.buffer(&poison(16 * 256 + 8))?;
    let mut pass = Pass::new(false);
    pass.pipeline(p).buffer(out, 0, 0).groups([16, 1, 1], [256, 1, 1]);
    t.run(pass)?;
    let want: Vec<u32> = (0..16 * 256)
        .map(|i| {
            let (g, l) = (i / 256, i % 256);
            ((g * 256 + ((l * 7) & 255)) as f32 + ((l + 1) & 255) as f32).to_bits()
        })
        .collect();
    expect("32 KiB", &t.words(out, 16 * 256 + 8)?, &want)?;
    Ok(detail + ", 32 KiB static")
}

/// One thread's value of `c_occ_values<n>` (compute.metal) at grid index `i`, local index `l`.
fn occ_values(src: &[u32], n: u32, i: u32, l: u32) -> u32 {
    let mut v: Vec<u32> = (0..n)
        .map(|k| src[(i.wrapping_mul(7).wrapping_add(k * 13) & 4095) as usize].wrapping_mul(k + 1).wrapping_add(l))
        .collect();
    for r in 0..4u32 {
        for k in 0..n as usize {
            v[k] = v[k].wrapping_mul(1_664_525).wrapping_add(v[(k + 17) % n as usize]).wrapping_add(r);
        }
    }
    v.iter().enumerate().fold(0, |acc, (k, x)| acc ^ (x << (k & 15)))
}

/// Groups of 1024 threads (32x32) of kernels that keep 64 and 120 values live per thread: the
/// pipeline must report 1024 threads and every group must run whole, its threads swapping values
/// through threadgroup memory after a barrier.
fn occupancy(t: &mut Suite) -> Res<String> {
    const SIDE: usize = 128;
    let src: Vec<u32> = (0..4096u32).map(|i| i.wrapping_mul(2_654_435_761) ^ 0x9e37_79b9).collect();
    let bin = t.buffer(&u32s(&src))?;
    let total = SIDE * SIDE;
    let mut detail = Vec::new();
    for (name, n) in [("c_occ64", 64u32), ("c_occ120", 120)] {
        let (p, (_, max, _)) = t.kernel(name, &[], 1024)?;
        if max != 1024 {
            return Err(format!("{name}: maximum threads per threadgroup {max}, expected 1024"));
        }
        let out = t.buffer(&poison(total + 8))?;
        let mut pass = Pass::new(false);
        let side = SIDE as u64 / 32;
        pass.pipeline(p).buffer(bin, 0, 0).buffer(out, 0, 1).groups([side, side, 1], [32, 32, 1]);
        t.run(pass)?;
        let local = |x: usize, y: usize| (x % 32 + 32 * (y % 32)) as u32;
        let values: Vec<u32> = (0..total).map(|i| occ_values(&src, n, i as u32, local(i % SIDE, i / SIDE))).collect();
        let want: Vec<u32> = (0..total)
            .map(|i| {
                let (x, y) = (i % SIDE, i / SIDE);
                let m = 1023 - local(x, y) as usize;
                let (px, py) = (x / 32 * 32 + m % 32, y / 32 * 32 + m / 32);
                values[py * SIDE + px] ^ values[i]
            })
            .collect();
        expect(name, &t.words(out, total + 8)?, &want)?;
        detail.push(format!("{name} {}x[32,32,1]", total / 1024));
    }
    Ok(detail.join(", "))
}

fn simd(t: &mut Suite) -> Res<String> {
    const N: usize = 1024;
    let input: Vec<u32> = (0..N as u32).map(|i| i.wrapping_mul(0x9e37_79b1) >> 9).collect();
    let (p, (width, _, _)) = t.kernel("c_simd", &[], 0)?;
    let bin = t.buffer(&u32s(&input))?;
    let out = t.buffer(&poison(16 * N + 8))?;
    let mut pass = Pass::new(false);
    pass.pipeline(p).buffer(bin, 0, 0).buffer(out, 0, 1).groups([(N / 64) as u64, 1, 1], [64, 1, 1]);
    t.run(pass)?;
    let mut want = Vec::new();
    for (i, v) in input.iter().enumerate() {
        let base = i & !31;
        let s = &input[base..base + 32];
        let lane = i & 31;
        let sum = s.iter().fold(0u32, |a, x| a.wrapping_add(*x));
        let prefix = s[..lane].iter().fold(0u32, |a, x| a.wrapping_add(*x));
        let ballot = s.iter().enumerate().fold(0u32, |a, (l, x)| a | (x & 1) << l);
        let fsum: u32 = s.iter().map(|x| x & 255).sum();
        want.extend([
            sum,
            *s.iter().max().unwrap(),
            prefix,
            s[(lane * 5 + 3) & 31],
            s[lane ^ 6],
            s[17],
            ballot,
            s[(lane & !3) | ((lane + 1) & 3)],
            fsum,
            s.iter().fold(0, |a, x| a | x),
            *s.iter().min().unwrap(),
            prefix.wrapping_add(*v),
            s.iter().fold(u32::MAX, |a, x| a & (x | 0xff00_0000)),
            s.iter().fold(0, |a, x| a ^ x),
            u32::from(s.iter().all(|x| *x != 7)) | 2,
            32 | (((i % 64) / 32) as u32) << 8 | (lane as u32) << 16,
        ]);
    }
    expect("simd", &t.words(out, 16 * N + 8)?, &want)?;
    Ok(format!("{N} threads, width {width}, 15 simd/quad ops"))
}

fn matrix(t: &mut Suite) -> Res<String> {
    let a: Vec<f32> = (0..128).map(|k| if k < 64 { ((k * 3) % 7) as f32 - 3.0 } else { ((k * 5) % 9) as f32 - 4.0 }).collect();
    let h: Vec<f32> = (0..192).map(|k| ((k * 7) % 5) as f32 - 2.0).collect();
    let (p, _) = t.kernel("c_matrix", &[], 0)?;
    let ba = t.buffer(&le(&a, f32::to_le_bytes))?;
    let bh = t.buffer(&le(&h, |v| half(v).to_le_bytes()))?;
    let c = t.buffer(&poison(64 + 8))?;
    let d = t.buffer(&poison(32 + 8))?;
    let mut pass = Pass::new(false);
    pass.pipeline(p).buffer(ba, 0, 0).buffer(bh, 0, 1).buffer(c, 0, 2).buffer(d, 0, 3);
    pass.groups([1, 1, 1], [32, 1, 1]);
    t.run(pass)?;
    let mm = |x: &[f32], y: &[f32], r: usize, c: usize| (0..8).map(|k| x[r * 8 + k] * y[k * 8 + c]).sum::<f32>();
    let wc: Vec<u32> = (0..64).map(|e| mm(&a[..64], &a[64..], e / 8, e % 8).to_bits()).collect();
    expect("float8x8", &t.words(c, 64 + 8)?, &wc)?;
    let wd: Vec<u16> = (0..64).map(|e| half(mm(&h[..64], &h[64..128], e / 8, e % 8) + h[128 + e])).collect();
    let wd: Vec<u32> = wd.chunks(2).map(|c| u32::from(c[0]) | u32::from(c[1]) << 16).collect();
    expect("half8x8", &t.words(d, 32 + 8)?, &wd)?;
    Ok("float 8x8 multiply, half 8x8 multiply-accumulate".into())
}

fn texel2d(x: u64, y: u64) -> [u8; 4] {
    [(x * 7 + y) as u8, (y * 5 + x) as u8, ((x ^ y) * 3) as u8, (255 - x) as u8]
}

fn textures2d(t: &mut Suite) -> Res<String> {
    let (w, h) = (32u64, 24u64);
    let (gx, gy) = (30u64, 21u64);
    let size = [w, h, 1];
    let (p, _) = t.kernel("c_tex2d", &[], 0)?;
    let src = t.texture(T2D, RGBA8, size, 1, 1, READ)?;
    let dst = t.texture(T2D, RGBA32U, size, 1, 1, WRITE)?;
    let rw = t.texture(T2D, RGBA8, size, 1, 1, READ | WRITE)?;
    let wf = t.texture(T2D, R32F, size, 1, 1, WRITE)?;
    let texels = |f: &dyn Fn(u64, u64) -> Vec<u8>| (0..h).flat_map(|y| (0..w).flat_map(move |x| f(x, y))).collect::<Vec<u8>>();
    t.replace(src, size, 0, 0, 4, &texels(&|x, y| texel2d(x, y).to_vec()))?;
    t.replace(dst, size, 0, 0, 16, &poison((w * h * 4) as usize))?;
    let rw0 = texels(&|x, y| vec![x as u8, y as u8, (x + y) as u8, 200]);
    t.replace(rw, size, 0, 0, 4, &rw0)?;
    t.replace(wf, size, 0, 0, 4, &poison((w * h) as usize))?;
    let info = t.buffer(&poison(8))?;
    let mut pass = Pass::new(false);
    pass.pipeline(p).texture(src, 0).texture(dst, 1).texture(rw, 2).texture(wf, 5).buffer(info, 0, 0);
    pass.threads([gx, gy, 1], [8, 8, 1]);
    t.run(pass)?;
    let inside = |x: u64, y: u64| x < gx && y < gy;
    let want: Vec<u32> = (0..h)
        .flat_map(|y| (0..w).map(move |x| (x, y)))
        .flat_map(|(x, y)| {
            let s = texel2d(x, y);
            if inside(x, y) { [s[0] as u32, x as u32, y as u32, s[3] as u32] } else { [POISON; 4] }
        })
        .collect();
    expect("write uint", &words(&t.get(dst, size, 0, 0, 16)?), &want)?;
    let want: Vec<u8> = texels(&|x, y| match inside(x, y) {
        true => vec![(x + y) as u8, y as u8, x as u8, 200],
        false => vec![x as u8, y as u8, (x + y) as u8, 200],
    });
    expect("read_write", &words(&t.get(rw, size, 0, 0, 4)?), &words(&want))?;
    let want: Vec<u32> = (0..h)
        .flat_map(|y| (0..w).map(move |x| if inside(x, y) { (x as f32 * 0.5 + y as f32).to_bits() } else { POISON }))
        .collect();
    expect("write r32float", &words(&t.get(wf, size, 0, 0, 4)?), &want)?;
    expect("sizes", &t.words(info, 8)?, &[32, 24, 32, 24, 1])?;
    Ok(format!("read rgba8, write rgba32uint + r32float, read_write rgba8 over a {gx}x{gy} ragged grid"))
}

/// Texture atomics: an add, a signed min and an or of 8x8 textures from a 32x8 grid, then one
/// thread per texel of compare-exchange, exchange and max with the values each returns.
fn texture_atomics(t: &mut Suite) -> Res<String> {
    let size = [8u64, 8, 1];
    let (p, _) = t.kernel("c_texatomic", &[], 0)?;
    let base = |x: u32, y: u32| x * 1000 + y * 7;
    let a = t.texture(T2D, R32U, size, 1, 1, READ | WRITE)?;
    let b = t.texture(T2D, R32I, size, 1, 1, READ | WRITE)?;
    let c = t.texture(T2D, R32U, size, 1, 1, READ | WRITE)?;
    let grid = |f: &dyn Fn(u32, u32) -> u32| (0..8).flat_map(|y| (0..8).map(move |x| f(x, y))).collect::<Vec<u32>>();
    t.replace(a, size, 0, 0, 4, &u32s(&grid(&base)))?;
    t.replace(b, size, 0, 0, 4, &u32s(&grid(&|x, y| (x as i32 * 3 - 50 + y as i32) as u32)))?;
    t.replace(c, size, 0, 0, 4, &u32s(&grid(&|x, y| 1 << (x + 1 + y) & !0x0101_0101)))?;
    let mut pass = Pass::new(false);
    pass.pipeline(p).texture(a, 0).texture(b, 1).texture(c, 2).threads([32, 8, 1], [8, 8, 1]);
    t.run(pass)?;
    // Threads x, x + 8, x + 16 and x + 24 of row y meet at texel (x, y).
    expect("add", &words(&t.get(a, size, 0, 0, 4)?), &grid(&|x, y| base(x, y) + 4 * x + 52))?;
    let min = |x: u32, y: u32| (x as i32 * 3 - 50 + y as i32).min(x as i32 - 20 * y as i32) as u32;
    expect("min", &words(&t.get(b, size, 0, 0, 4)?), &grid(&min))?;
    let or = |x: u32, y: u32| (1 << (x + 1 + y) & !0x0101_0101) | 0x0101_0101 << x;
    expect("or", &words(&t.get(c, size, 0, 0, 4)?), &grid(&or))?;

    let (p, _) = t.kernel("c_texswap", &[], 0)?;
    let d = t.texture(T2D, R32U, size, 1, 1, READ | WRITE)?;
    t.replace(d, size, 0, 0, 4, &u32s(&grid(&|x, y| (y * 8 + x) * 3)))?;
    let o = t.buffer(&poison(5 * 64 + 8))?;
    let mut pass = Pass::new(false);
    pass.pipeline(p).texture(d, 0).buffer(o, 0, 0).threads([8, 8, 1], [8, 8, 1]);
    t.run(pass)?;
    let want: Vec<u32> = (0..64).flat_map(|i| [1, 0, i + 1000, i + 1000, i ^ 0xabc]).collect();
    expect("returned", &t.words(o, 5 * 64 + 8)?, &want)?;
    expect("swapped", &words(&t.get(d, size, 0, 0, 4)?), &grid(&|x, y| ((y * 8 + x) ^ 0xabc).max((y * 8 + x) * 5)))?;
    Ok("r32uint add + or, r32sint min over a 32x8 grid; compare-exchange, exchange, max".into())
}

/// Texture atomics through views: a 2D view past level 0 beside atomics on level 0 of the same
/// texture, the level no view reaches untouched, and a 1D texture and a 1D view (Metal gives 1D
/// textures one level).
fn texture_atomic_views(t: &mut Suite) -> Res<String> {
    let (p, _) = t.kernel("c_texviews", &[], 0)?;
    let t2 = t.texture(T2D, R32U, [8, 8, 1], 3, 1, READ | WRITE)?;
    let t1 = t.texture(T1D, R32U, [32, 1, 1], 1, 1, READ | WRITE)?;
    let t1b = t.texture(T1D, R32U, [16, 1, 1], 1, 1, READ | WRITE)?;
    let a0 = t.fill(t2, [8, 8, 1], 0, 0, &|x, y, _| x * 1000 + y * 7)?;
    let a1 = t.fill(t2, [4, 4, 1], 1, 0, &|x, y, _| (x * 13 + y * 29) % 40)?;
    let a2 = t.fill(t2, [2, 2, 1], 2, 0, &|x, y, _| 0x5150 + x + 2 * y)?;
    let b0 = t.fill(t1, [32, 1, 1], 0, 0, &|x, _, _| x * 3 + 100)?;
    let b1 = t.fill(t1b, [16, 1, 1], 0, 0, &|x, _, _| 0x8000_0000 >> x)?;
    let v2 = t.view(t2, R32U, T2D, (1, 1), (0, 1))?;
    let v1 = t.view(t1b, R32U, T1D, (0, 1), (0, 1))?;
    let mut pass = Pass::new(false);
    pass.pipeline(p).texture(t2, 0).texture(v2, 1).texture(t1, 2).texture(v1, 3);
    pass.threads([16, 8, 1], [8, 8, 1]);
    t.run(pass)?;
    // Threads x and x + 8 of row y meet at texel (x, y).
    let want = texels([8, 8, 1], &|x, y, _| a0[(y * 8 + x) as usize] + 2 * x + 32 * y + 8);
    expect("2d level 0", &words(&t.get(t2, [8, 8, 1], 0, 0, 4)?), &want)?;
    let want = texels([4, 4, 1], &|x, y, _| a1[(y * 4 + x) as usize].max(x + 8 + 16 * y));
    expect("2d level 1", &words(&t.get(t2, [4, 4, 1], 1, 0, 4)?), &want)?;
    expect("2d level 2", &words(&t.get(t2, [2, 2, 1], 2, 0, 4)?), &a2)?;
    let want: Vec<u32> = b0.iter().enumerate().map(|(x, v)| v + if x < 16 { x as u32 + 1 } else { 0 }).collect();
    expect("1d level 0", &words(&t.get(t1, [32, 1, 1], 0, 0, 4)?), &want)?;
    let want: Vec<u32> = b1.iter().enumerate().map(|(x, v)| v | 1 << x).collect();
    expect("1d view", &words(&t.get(t1b, [16, 1, 1], 0, 0, 4)?), &want)?;
    Ok("r32uint add and max on a 2D texture and its level 1 view, add on a 1D texture, or through a 1D view".into())
}

/// Texture atomics on a 2D array and a 3D texture, whole and through views past level 0 and
/// slice 0, and through a slice view of a 1D array (Metal gives 1D arrays one level), with the
/// levels and slices no view reaches untouched.
fn texture_atomic_layers(t: &mut Suite) -> Res<String> {
    let (p, _) = t.kernel("c_texlayers", &[], 0)?;
    let ta = t.texture(T2DARRAY, R32U, [8, 8, 1], 2, 3, READ | WRITE)?;
    let t3 = t.texture(T3D, R32U, [8, 8, 4], 2, 1, READ | WRITE)?;
    let tb = t.texture(T1DARRAY, R32U, [16, 1, 1], 1, 3, READ | WRITE)?;
    let mut a0 = vec![];
    for s in 0..3 {
        a0.push(t.fill(ta, [8, 8, 1], 0, s, &|x, y, _| s * 100_000 + x * 1000 + y * 7)?);
    }
    let mut a1 = vec![];
    for s in 0..3 {
        a1.push(t.fill(ta, [4, 4, 1], 1, s, &|x, y, _| 0x00f0_0000 * (s + 1) + x * 16 + y)?);
    }
    let b0 = t.fill(t3, [8, 8, 4], 0, 0, &|x, y, z| (x * 7 + y * 13 + z * 31) % 64 * 9)?;
    let b1 = t.fill(t3, [4, 4, 2], 1, 0, &|x, y, z| 5000 + x + 4 * y + 16 * z)?;
    let mut c0 = vec![];
    for s in 0..3 {
        c0.push(t.fill(tb, [16, 1, 1], 0, s, &|x, _, _| 7000 + x + 100 * s)?);
    }
    let va = t.view(ta, R32U, T2DARRAY, (1, 1), (1, 2))?;
    let v3 = t.view(t3, R32U, T3D, (1, 1), (0, 1))?;
    let vb = t.view(tb, R32U, T1DARRAY, (0, 1), (1, 2))?;
    let mut pass = Pass::new(false);
    pass.pipeline(p).texture(ta, 0).texture(va, 1).texture(t3, 2).texture(v3, 3).texture(vb, 4);
    pass.threads([16, 8, 4], [8, 8, 1]);
    t.run(pass)?;
    // Threads x and x + 8 meet at texel x.
    for s in 0..3u32 {
        let want = texels([8, 8, 1], &|x, y, _| a0[s as usize][(y * 8 + x) as usize] + 2 * (x + 16 * y + 128 * s) + 8);
        expect(&format!("2d array level 0 slice {s}"), &words(&t.get(ta, [8, 8, 1], 0, s, 4)?), &want)?;
        // The view's layers 0 and 1 are slices 1 and 2.
        let or = |x: u32| if s > 0 { 1 << x | 1 << (x + 8) } else { 0 };
        let want = texels([4, 4, 1], &|x, y, _| a1[s as usize][(y * 4 + x) as usize] | or(x));
        expect(&format!("2d array level 1 slice {s}"), &words(&t.get(ta, [4, 4, 1], 1, s, 4)?), &want)?;
    }
    let want = texels([8, 8, 4], &|x, y, z| b0[(z * 64 + y * 8 + x) as usize].max(x + 8 + 16 * y + 128 * z));
    expect("3d level 0", &words(&t.get(t3, [8, 8, 4], 0, 0, 4)?), &want)?;
    let want: Vec<u32> = b1.iter().map(|v| v + 2).collect();
    expect("3d level 1", &words(&t.get(t3, [4, 4, 2], 1, 0, 4)?), &want)?;
    // The view's slices 0 and 1 are slices 1 and 2; threads x and x + 8 meet at texel x < 8.
    for s in 0..3u32 {
        let want: Vec<u32> = c0[s as usize].iter().enumerate()
            .map(|(x, v)| if s > 0 && x < 8 { v + 2 * (x as u32 + 16 * (s - 1)) + 8 } else { *v })
            .collect();
        expect(&format!("1d array slice {s}"), &words(&t.get(tb, [16, 1, 1], 0, s, 4)?), &want)?;
    }
    wide(t)?;
    Ok("r32uint add, max and or on a 2D array and a 3D texture and their level 1 views, add through a 1D array slice view; \
        add, max, xor on a 65x65 2D array and 3D texture and their level 1 views".into())
}

/// texture_atomic_layers past one 64x64 tile: 65x65, two layers or slices. Level 1 starts
/// whole pages past level 0's texels, as the corrections of a Gen9 array or 3D atomic count
/// them (level 1 of the small textures above starts inside the first page).
fn wide(t: &mut Suite) -> Res<()> {
    let (p, _) = t.kernel("c_texwide", &[], 0)?;
    let ta = t.texture(T2DARRAY, R32U, [65, 65, 1], 2, 2, READ | WRITE)?;
    let t3 = t.texture(T3D, R32U, [65, 65, 2], 2, 1, READ | WRITE)?;
    let (mut a0, mut a1) = (vec![], vec![]);
    for s in 0..2 {
        a0.push(t.fill(ta, [65, 65, 1], 0, s, &|x, y, _| s * 1_000_000 + x * 1000 + y * 3)?);
        a1.push(t.fill(ta, [32, 32, 1], 1, s, &|x, y, _| (x * y * 37 + s * 5000) % 9000)?);
    }
    let b0 = t.fill(t3, [65, 65, 2], 0, 0, &|x, y, z| x * 7 + y * 131 + z * 4099)?;
    let b1 = t.fill(t3, [32, 32, 1], 1, 0, &|x, y, _| 9000 + x + 32 * y)?;
    let va = t.view(ta, R32U, T2DARRAY, (1, 1), (0, 2))?;
    let v3 = t.view(t3, R32U, T3D, (1, 1), (0, 1))?;
    let mut pass = Pass::new(false);
    pass.pipeline(p).texture(ta, 0).texture(va, 1).texture(t3, 2).texture(v3, 3);
    pass.threads([72, 72, 2], [8, 8, 1]);
    t.run(pass)?;
    let v = |x: u32, y: u32, z: u32| x + 128 * y + 16384 * z;
    for s in 0..2u32 {
        let want = texels([65, 65, 1], &|x, y, _| a0[s as usize][(y * 65 + x) as usize] + v(x, y, s));
        expect(&format!("65x65 array level 0 slice {s}"), &words(&t.get(ta, [65, 65, 1], 0, s, 4)?), &want)?;
        let want = texels([32, 32, 1], &|x, y, _| a1[s as usize][(y * 32 + x) as usize].max(v(x, y, s)));
        expect(&format!("65x65 array level 1 slice {s}"), &words(&t.get(ta, [32, 32, 1], 1, s, 4)?), &want)?;
    }
    let want = texels([65, 65, 2], &|x, y, z| b0[(z * 65 * 65 + y * 65 + x) as usize] ^ v(x, y, z));
    expect("65x65x2 3d level 0", &words(&t.get(t3, [65, 65, 2], 0, 0, 4)?), &want)?;
    let want: Vec<u32> = b1.iter().map(|v| v + 1).collect();
    expect("65x65x2 3d level 1", &words(&t.get(t3, [32, 32, 1], 1, 0, 4)?), &want)?;
    Ok(())
}

/// Buffer textures: a read, a write and a read-write update over 100 texels, widths, and 28
/// threads past the end that read zeros and drop their writes.
fn texture_buffers(t: &mut Suite) -> Res<String> {
    let (n, over) = (100u32, 28u32);
    let all = n + over;
    let (p, _) = t.kernel("c_texbuf", &[], 0)?;
    let a0: Vec<u32> = (0..4 * n).map(|i| i.wrapping_mul(2654435761u32.wrapping_mul(i | 1)) >> 7).collect();
    let c0: Vec<u32> = (0..n).map(|i| i * 11 + 5).collect();
    // A poisoned tail past each texture's texels, wider than the threads past the end.
    let tail = |texel: u32| (texel * (over + 4)) as usize;
    // a starts 16 bytes into its buffer, Apple's alignment, behind a poisoned texel.
    let ab = t.buffer(&u32s(&[&[POISON; 4][..], &a0[..], &vec![POISON; tail(4)][..]].concat()))?;
    let bb = t.buffer(&poison(4 * n as usize + tail(4)))?;
    let cb = t.buffer(&u32s(&[&c0[..], &vec![POISON; tail(1)][..]].concat()))?;
    // Off 16 bytes is refused when made, as Metal refuses it: Apple's instructions address a
    // texture buffer in 16-byte units, so no dispatch meets a tail.
    if t.texel_buffer_at(cb, 4, R32U, 8, 4, READ).is_ok() {
        return Err("a texture buffer 4 bytes into its buffer was made: native AGX takes 16".into());
    }
    let a = t.texel_buffer_at(ab, 16, RGBA32U, n.into(), 16, READ)?;
    let b = t.texel_buffer(bb, RGBA32U, n.into(), 16, WRITE)?;
    let c = t.texel_buffer(cb, R32U, n.into(), 4, READ | WRITE)?;
    let o = t.buffer(&poison(4 + 5 * all as usize + 8))?;
    let mut pass = Pass::new(false);
    pass.pipeline(p).texture(a, 0).texture(b, 1).texture(c, 2).buffer(o, 0, 0);
    pass.threads([all.into(), 1, 1], [32, 1, 1]);
    t.run(pass)?;
    let want: Vec<u32> = a0.iter().enumerate().map(|(i, v)| v + 1 + (i as u32 & 3)).collect();
    expect("write", &t.words(bb, 4 * n as usize + tail(4))?, &want)?;
    let want: Vec<u32> = c0.iter().enumerate().map(|(i, v)| v * 3 + i as u32).collect();
    expect("read_write", &t.words(cb, n as usize + tail(1))?, &want)?;
    let mut want = vec![n, n, n, 7];
    for g in 0..all as usize {
        if g < n as usize {
            want.extend(&a0[4 * g..4 * g + 4]);
            want.push(c0[g]);
        } else {
            want.extend([0; 5]);
        }
    }
    expect("reads and widths", &t.words(o, 4 + 5 * all as usize + 8)?, &want)?;
    Ok(format!("rgba32uint read at offset 16 + write, r32uint read_write over {n} texels, widths, {over} threads out of range, offset 4 refused"))
}

/// Buffer textures beside an atomic one, all through the texture heap: a read, a write, a
/// read-write update and atomics over 100 texels, and widths.
fn texture_heap(t: &mut Suite) -> Res<String> {
    let n = 100u32;
    let (p, _) = t.kernel("c_texheap", &[], 0)?;
    let a0: Vec<u32> = (0..4 * n).map(|i| i.wrapping_mul(2654435761u32.wrapping_mul(i | 1)) >> 7).collect();
    let c0: Vec<u32> = (0..n).map(|i| i * 11 + 5).collect();
    let d0: Vec<u32> = (0..n).map(|i| i ^ 0x55).collect();
    // A poisoned tail past each texture's texels stays untouched.
    let pad = |v: &[u32]| [v, &[POISON; 8][..]].concat();
    let ab = t.buffer(&u32s(&pad(&a0)))?;
    let bb = t.buffer(&poison(4 * n as usize + 8))?;
    let cb = t.buffer(&u32s(&pad(&c0)))?;
    let db = t.buffer(&u32s(&pad(&d0)))?;
    let a = t.texel_buffer(ab, RGBA32U, n.into(), 16, READ)?;
    let b = t.texel_buffer(bb, RGBA32U, n.into(), 16, WRITE)?;
    let c = t.texel_buffer(cb, R32U, n.into(), 4, READ | WRITE)?;
    let d = t.texel_buffer(db, R32U, n.into(), 4, READ | WRITE)?;
    let o = t.buffer(&poison(4 + 8))?;
    let mut pass = Pass::new(false);
    pass.pipeline(p).texture(a, 0).texture(b, 1).texture(c, 2).texture(d, 3).buffer(o, 0, 0);
    pass.threads([n.into(), 1, 1], [32, 1, 1]);
    t.run(pass)?;
    let want: Vec<u32> = a0.iter().enumerate().map(|(i, v)| v + 1 + (i as u32 & 3)).collect();
    expect("write", &t.words(bb, 4 * n as usize + 8)?, &want)?;
    let want: Vec<u32> = c0.iter().enumerate().map(|(i, v)| v * 3 + i as u32).collect();
    expect("read_write", &t.words(cb, n as usize + 8)?, &want)?;
    let want: Vec<u32> = (0..n)
        .map(|k| d0[k as usize] + if k < 8 { (0..n).filter(|g| g & 7 == k).sum() } else { 0 })
        .collect();
    expect("atomics", &t.words(db, n as usize + 8)?, &want)?;
    expect("widths", &t.words(o, 4 + 8)?, &[n; 4])?;
    Ok(format!("rgba32uint read + write, r32uint read_write + atomic add over {n} texels, widths"))
}

fn sample(t: &mut Suite) -> Res<String> {
    let size = [16u64, 16, 1];
    let (p, _) = t.kernel("c_sample", &[], 0)?;
    let src = t.texture(T2D, RGBA8, size, 2, 1, READ)?;
    let l0 = |x: u64, y: u64| [(x * 16) as u8, (y * 16) as u8, ((x + y) * 8) as u8, 254];
    let l1 = |x: u64, y: u64| [(200 - x * 4) as u8, (100 + y * 4) as u8, 77, 128];
    let img = |n: u64, f: &dyn Fn(u64, u64) -> [u8; 4]| (0..n).flat_map(|y| (0..n).flat_map(move |x| f(x, y))).collect::<Vec<u8>>();
    t.replace(src, size, 0, 0, 4, &img(16, &l0))?;
    t.replace(src, [8, 8, 1], 1, 0, 4, &img(8, &l1))?;
    let repeat = t.sampler(0, 2, true)?;
    let out = t.buffer(&poison(16 * 256 + 8))?;
    let mut pass = Pass::new(false);
    pass.pipeline(p).texture(src, 0).sampler(repeat, 0).buffer(out, 0, 0).threads([16, 16, 1], [8, 8, 1]);
    t.run(pass)?;
    let mut want = Vec::new();
    for y in 0..16 {
        for x in 0..16 {
            let (a, b) = (l0(x, y), l0((x + 1).min(15), y));
            let near = l0(x, y).map(u32::from);
            want.extend(near);
            want.extend(near);
            want.extend((0..4).map(|c| (a[c] as u32 + b[c] as u32) / 2));
            want.extend(l1(x / 2, y / 2).map(u32::from));
        }
    }
    expect("sample", &t.words(out, 16 * 256 + 8)?, &want)?;
    Ok("constexpr nearest/linear pixel samplers, constexpr mipmapped level 1, bound repeat sampler".into())
}

fn texture_types(t: &mut Suite) -> Res<String> {
    // 1D
    let (p, _) = t.kernel("c_tex1d", &[], 0)?;
    let a = t.texture(T1D, RGBA8, [64, 1, 1], 1, 1, READ)?;
    let w = t.texture(T1D, RGBA32U, [64, 1, 1], 1, 1, WRITE)?;
    let t1 = |x: u32| [(x * 3) as u8, (255 - x) as u8, (x ^ 0x55) as u8, 9];
    t.replace(a, [64, 1, 1], 0, 0, 4, &(0..64).flat_map(t1).collect::<Vec<u8>>())?;
    t.replace(w, [64, 1, 1], 0, 0, 16, &poison(256))?;
    let o = t.buffer(&poison(4 * 64 + 8))?;
    let mut pass = Pass::new(false);
    pass.pipeline(p).texture(a, 0).texture(w, 1).buffer(o, 0, 0).threads([64, 1, 1], [32, 1, 1]);
    t.run(pass)?;
    expect("1d read", &t.words(o, 4 * 64 + 8)?, &(0..64).flat_map(|x| t1(x).map(u32::from)).collect::<Vec<u32>>())?;
    expect("1d write", &words(&t.get(w, [64, 1, 1], 0, 0, 16)?), &(0..64).flat_map(|x| [x, 1, 2, 64]).collect::<Vec<u32>>())?;

    // 1D array: 32 texels by 3 layers
    let (p, _) = t.kernel("c_tex1darray", &[], 0)?;
    let a = t.texture(T1DARRAY, RGBA8, [32, 1, 1], 1, 3, READ)?;
    let w = t.texture(T1DARRAY, RGBA32U, [32, 1, 1], 1, 3, WRITE)?;
    let t2 = |x: u32, l: u32| [(x * 7) as u8, (l * 50 + 5) as u8, (x ^ l) as u8, 200];
    for l in 0..3 {
        t.replace(a, [32, 1, 1], 0, l, 4, &(0..32).flat_map(|x| t2(x, l)).collect::<Vec<u8>>())?;
        t.replace(w, [32, 1, 1], 0, l, 16, &poison(128))?;
    }
    let o = t.buffer(&poison(4 * 96 + 8))?;
    let mut pass = Pass::new(false);
    pass.pipeline(p).texture(a, 0).texture(w, 1).buffer(o, 0, 0).threads([32, 3, 1], [32, 1, 1]);
    t.run(pass)?;
    let want: Vec<u32> = (0..3).flat_map(|l| (0..32).flat_map(move |x| t2(x, l).map(u32::from))).collect();
    expect("1d array read", &t.words(o, 4 * 96 + 8)?, &want)?;
    for l in 0..3 {
        let want: Vec<u32> = (0..32).flat_map(|x| [x, l, 32, 3]).collect();
        expect(&format!("1d array write layer {l}"), &words(&t.get(w, [32, 1, 1], 0, l, 16)?), &want)?;
    }

    // 2D array, 3D and cube: read every texel, write every texel (cube: read faces, sample 1x1 faces)
    let texel = |x: u32, y: u32, z: u32, k: u32| [(x * 30) as u8, (y * 30) as u8, (z * k) as u8, 7 + k as u8];
    for (name, ty, depth, layers) in [("c_texarray", T2DARRAY, 1u64, 3u64), ("c_tex3d", T3D, 4, 1)] {
        let (p, _) = t.kernel(name, &[], 0)?;
        let n = (depth * layers) as u32;
        let k = if ty == T3D { 60 } else { 80 };
        let a = t.texture(ty, RGBA8, [8, 8, depth], 1, layers, READ)?;
        let w = t.texture(ty, RGBA32U, [8, 8, depth], 1, layers, WRITE)?;
        let image = |z: u32| (0..64).flat_map(|i| texel(i % 8, i / 8, z, k)).collect::<Vec<u8>>();
        if ty == T3D {
            t.replace(a, [8, 8, depth], 0, 0, 4, &(0..n).flat_map(image).collect::<Vec<u8>>())?;
            t.replace(w, [8, 8, depth], 0, 0, 16, &poison(64 * 4 * n as usize))?;
        } else {
            for z in 0..n {
                t.replace(a, [8, 8, 1], 0, z, 4, &image(z))?;
                t.replace(w, [8, 8, 1], 0, z, 16, &poison(256))?;
            }
        }
        let o = t.buffer(&poison(4 * 64 * n as usize + 8))?;
        let mut pass = Pass::new(false);
        let group = if ty == T3D { [4, 4, 4] } else { [8, 8, 1] };
        pass.pipeline(p).texture(a, 0).texture(w, 1).buffer(o, 0, 0).threads([8, 8, n as u64], group);
        t.run(pass)?;
        let want: Vec<u32> = (0..n).flat_map(|z| (0..64).flat_map(move |i| texel(i % 8, i / 8, z, k).map(u32::from))).collect();
        expect(&format!("{name} read"), &t.words(o, 4 * 64 * n as usize + 8)?, &want)?;
        let want = |z: u32| (0..64).flat_map(move |i| [i % 8, i / 8, z, n]).collect::<Vec<u32>>();
        if ty == T3D {
            expect("3d write", &words(&t.get(w, [8, 8, depth], 0, 0, 16)?), &(0..n).flat_map(want).collect::<Vec<u32>>())?;
        } else {
            for z in 0..n {
                expect(&format!("array write layer {z}"), &words(&t.get(w, [8, 8, 1], 0, z, 16)?), &want(z))?;
            }
        }
    }

    let (p, _) = t.kernel("c_cube", &[], 0)?;
    let faces = t.texture(TCUBE, RGBA8, [8, 8, 1], 1, 1, READ)?;
    let unit = t.texture(TCUBE, RGBA8, [1, 1, 1], 1, 1, READ)?;
    let face = |f: u32| [(f * 40 + 10) as u8, (255 - f * 40) as u8, 3, 250];
    for f in 0..6 {
        t.replace(faces, [8, 8, 1], 0, f, 4, &(0..64).flat_map(|i| texel(i % 8, i / 8, f, 40)).collect::<Vec<u8>>())?;
        t.replace(unit, [1, 1, 1], 0, f, 4, &face(f))?;
    }
    let o = t.buffer(&poison(4 * (384 + 6) + 8))?;
    let mut pass = Pass::new(false);
    pass.pipeline(p).texture(faces, 0).texture(unit, 1).buffer(o, 0, 0).threads([8, 8, 6], [8, 8, 1]);
    t.run(pass)?;
    let mut want: Vec<u32> = (0..6).flat_map(|z| (0..64).flat_map(move |i| texel(i % 8, i / 8, z, 40).map(u32::from))).collect();
    want.extend((0..6).flat_map(|f| face(f).map(u32::from)));
    expect("cube", &t.words(o, 4 * (384 + 6) + 8)?, &want)?;
    Ok("1D, 1D array, 2D array, 3D read+write; cube read + sample".into())
}

/// Every builtin of one dispatch. `ragged`: threads, else whole threadgroups.
fn check_grid(got: &[u32], hits: &[u32], n: [u32; 3], d: [u32; 3]) -> Res<&'static str> {
    let total = (n[0] * n[1] * n[2]) as usize;
    expect("hits", hits, &vec![1; total])?;
    let ntg: [u32; 3] = std::array::from_fn(|a| n[a].div_ceil(d[a]));
    let pack = |v: [u32; 3]| v[0] | v[1] << 10 | v[2] << 20;
    let mut conventions = [true, true];
    let mut want = Vec::with_capacity(16 * total);
    let mut alt = Vec::with_capacity(16 * total);
    for z in 0..n[2] {
        for y in 0..n[1] {
            for x in 0..n[0] {
                let g = [x, y, z];
                let tg: [u32; 3] = std::array::from_fn(|a| g[a] / d[a]);
                let l: [u32; 3] = std::array::from_fn(|a| g[a] % d[a]);
                let tpg: [u32; 3] = std::array::from_fn(|a| d[a].min(n[a] - tg[a] * d[a]));
                for (out, size) in [(&mut want, tpg), (&mut alt, d)] {
                    let li = l[0] + size[0] * (l[1] + size[1] * l[2]);
                    out.extend([n[0], n[1], n[2], li]);
                    out.extend([tg[0], tg[1], tg[2], pack(ntg)]);
                    out.extend([l[0], l[1], l[2], pack(tpg)]);
                    out.extend([d[0], d[1], d[2], (li / 32) << 8 | li % 32]);
                }
            }
        }
    }
    for (i, g) in got.iter().enumerate() {
        let (w, a) = (want.get(i).copied().unwrap_or(POISON), alt.get(i).copied().unwrap_or(POISON));
        conventions[0] &= *g == w;
        conventions[1] &= *g == a;
        if !conventions[0] && !conventions[1] {
            return Err(format!("builtins[{i}] (thread {}, field {}): got {g:#x}, expected {w:#x}", i / 16, i % 16));
        }
    }
    Ok(if conventions[0] { "index by actual size" } else { "index by dispatch size" })
}

fn grids(t: &mut Suite) -> Res<String> {
    let (p, _) = t.kernel("c_grid", &[], 0)?;
    let mut detail = Vec::new();
    // (dispatch, grid in threads, threadgroup size)
    for (kind, n, d) in [(0, [37u32, 13, 10], [7u32, 5, 3]), (1, [40, 12, 4], [8, 4, 2]), (2, [16, 8, 12], [4, 4, 4]), (0, [1000, 1, 1], [1024, 1, 1])] {
        let total = (n[0] * n[1] * n[2]) as usize;
        let out = t.buffer(&poison(16 * total + 16))?;
        let hits = t.buffer(&u32s(&vec![0; total + 16]))?;
        let mut pass = Pass::new(false);
        pass.pipeline(p).buffer(out, 0, 0).buffer(hits, 0, 1);
        let group = d.map(u64::from);
        match kind {
            0 => pass.threads(n.map(u64::from), group),
            1 => pass.groups(std::array::from_fn(|a| (n[a] / d[a]) as u64), group),
            _ => {
                let mut args = vec![POISON; 4];
                args.extend(std::array::from_fn::<u32, 3, _>(|a| n[a] / d[a]));
                let ind = t.buffer(&u32s(&args))?;
                pass.indirect(ind, 16, group)
            }
        };
        t.run(pass)?;
        let mut h = t.words(hits, total + 16)?;
        if h[total..].iter().any(|v| *v != 0) {
            return Err(format!("grid {n:?}: threads past the grid ran"));
        }
        h.truncate(total);
        let how = check_grid(&t.words(out, 16 * total + 16)?, &h, n, d).map_err(|e| format!("grid {n:?} by {d:?}: {e}"))?;
        let name = ["threads", "threadgroups", "indirect"][kind];
        detail.push(format!("{name} {n:?}/{d:?} ({how})"));
    }
    Ok(detail.join(", "))
}

fn many(t: &mut Suite) -> Res<String> {
    const E: usize = 768;
    let (p, _) = t.kernel("c_many", &[], 0)?;
    let mut model: Vec<Vec<u32>> = (0..31).map(|k| (0..E as u32).map(|e| k * 1000 + e).collect()).collect();
    let ids: Vec<u64> = model.iter().map(|b| t.buffer(&u32s(b))).collect::<Res<_>>()?;
    let mut offsets: Vec<usize> = (0..31).map(|k| 4 * k).collect();
    let mut pass = Pass::new(false);
    pass.pipeline(p);
    for (k, id) in ids.iter().enumerate() {
        pass.buffer(*id, 4 * offsets[k] as u64, k as u32);
    }
    let run = |model: &mut Vec<Vec<u32>>, offsets: &[usize]| {
        for i in 0..256 {
            let s = (0..30).fold(0u32, |a, k| a.wrapping_add((k as u32 + 1).wrapping_mul(model[k][offsets[k] + i])));
            model[30][offsets[30] + i] = s;
            model[0][offsets[0] + i] = i as u32;
        }
    };
    pass.threads([256, 1, 1], [64, 1, 1]);
    run(&mut model, &offsets);
    // Move three bindings with setBufferOffset only.
    for (k, by) in [(1usize, 300usize), (17, 150), (30, 300)] {
        offsets[k] += by;
        pass.offset(4 * offsets[k] as u64, k as u32);
    }
    pass.threads([256, 1, 1], [128, 1, 1]);
    run(&mut model, &offsets);
    t.run(pass)?;
    for (k, id) in ids.iter().enumerate() {
        expect(&format!("buffer {k}"), &t.words(*id, E)?, &model[k])?;
    }
    Ok("31 buffers at distinct offsets, then setBufferOffset on three".into())
}

fn constants(t: &mut Suite) -> Res<String> {
    const N: usize = 100;
    let h2 = |a: f32, b: f32| [half(a).to_le_bytes(), half(b).to_le_bytes()].concat();
    let sets: [(Vec<(u32, u32, &str, Vec<u8>)>, [i32; 3], i32, i32); 2] = [
        (
            vec![
                (0, INT, "", 5i32.to_le_bytes().to_vec()),
                (1, BOOL, "", vec![1]),
                (2, FLOAT, "", 2.5f32.to_le_bytes().to_vec()),
                (3, HALF2, "", h2(1.5, 0.25)),
                (u32::MAX, UINT, "fc_named", 77u32.to_le_bytes().to_vec()),
            ],
            [5, 10, 14 + 77],
            1234,
            0,
        ),
        (
            vec![
                (0, INT, "", (-3i32).to_le_bytes().to_vec()),
                (1, BOOL, "", vec![0]),
                (2, FLOAT, "", (-1f32).to_le_bytes().to_vec()),
                (3, HALF2, "", h2(0.0, 2.0)),
                (u32::MAX, UINT, "fc_named", 1u32.to_le_bytes().to_vec()),
                (5, INT, "", 99i32.to_le_bytes().to_vec()),
            ],
            [3, -4, 16 + 1],
            99,
            0,
        ),
    ];
    for (consts, base, opt, _) in &sets {
        let (p, _) = t.kernel("c_fc", consts, 0)?;
        let out = t.buffer(&poison(4 * N + 8))?;
        let mut pass = Pass::new(false);
        pass.pipeline(p).buffer(out, 0, 0).threads([N as u64, 1, 1], [32, 1, 1]);
        t.run(pass)?;
        let want: Vec<u32> = (0..N as i32).flat_map(|i| [base[0] + i, base[1], base[2], *opt].map(|v| v as u32)).collect();
        expect("function constants", &t.words(out, 4 * N + 8)?, &want)?;
    }
    Ok("two specializations: int, bool, float, half2 by index, uint by name, optional constant".into())
}

fn stack(t: &mut Suite) -> Res<String> {
    let input: Vec<u32> = (0..256u32).map(|i| (i * 37) ^ 0x1234).collect();
    let (p, _) = t.kernel("c_stack", &[], 0)?;
    let bin = t.buffer(&u32s(&input))?;
    let out = t.buffer(&poison(256 + 8))?;
    let mut pass = Pass::new(false);
    pass.pipeline(p).buffer(bin, 0, 0).buffer(out, 0, 1).threads([256, 1, 1], [64, 1, 1]);
    t.run(pass)?;
    let want: Vec<u32> = (0..256usize)
        .map(|i| {
            let arr: Vec<u32> = (0..64).map(|k| input[(i + k) & 255] ^ k as u32).collect();
            (0..64).fold(0u32, |s, k| s.wrapping_add(arr[(input[k] as usize + i) & 63]))
        })
        .collect();
    expect("stack", &t.words(out, 256 + 8)?, &want)?;
    Ok("dynamically indexed private array".into())
}

fn uniforms(t: &mut Suite) -> Res<String> {
    let (p, _) = t.kernel("c_uniform", &[], 0)?;
    let table: Vec<u32> = (1..=8).map(|v| v * 11).collect();
    let mut u = Wr::default();
    for f in [1.5f32, 21.25, -2.0, 4.0] {
        u.u32(f.to_bits());
    }
    for v in [100u32, 200, 300, 400] {
        u.u32(v);
    }
    u.i32(-5).i32(9).u32(77f32.to_bits()).u32(3.5f32.to_bits());
    for v in &table {
        u.u32(*v);
    }
    let raw: Vec<u32> = (0..32u32).flat_map(|j| [j * 10, j * 10 + 1, j * 10 + 2, j * 10 + 3]).collect();
    let tbl = t.buffer(&u32s(&raw))?;
    let out = t.buffer(&poison(4 * 64 + 8))?;
    let mut pass = Pass::new(false);
    pass.pipeline(p).bytes(0, &u.0).buffer(tbl, 16, 1).buffer(out, 0, 2).threads([64, 1, 1], [32, 1, 1]);
    t.run(pass)?;
    let row = |k: usize| &raw[4 * (k + 1)..4 * (k + 2)];
    let want: Vec<u32> = (0..64usize)
        .flat_map(|i| [100 + table[i & 7], 42 + 9, row((i * 3) & 15)[2] + 400, 77 ^ row(i & 15)[0]])
        .collect();
    expect("uniforms", &t.words(out, 4 * 64 + 8)?, &want)?;
    Ok("setBytes struct + constant buffer at an offset".into())
}

fn barriers(t: &mut Suite) -> Res<String> {
    const N: usize = 1024;
    let (pb, _) = t.kernel("c_barrier", &[], 0)?;
    let (p2, _) = t.kernel("c_two", &[], 0)?;
    let (pm, (_, max, _)) = t.kernel("c_two", &[], 192)?;
    if max != 192 {
        return Err(format!("maxTotalThreadsPerThreadgroup {max}, expected 192"));
    }
    let a = t.buffer(&poison(N + 8))?;
    let b = t.buffer(&poison(N + 8))?;
    let c = t.buffer(&poison(N + 8))?;
    let d = t.buffer(&poison(960 + 8))?;
    let mut pass = Pass::new(true);
    pass.pipeline(pb).buffer(a, 0, 0).buffer(b, 0, 1).groups([(N / 128) as u64, 1, 1], [128, 1, 1]);
    pass.barrier().pipeline(p2).buffer(c, 0, 0).buffer(b, 0, 1).threads([N as u64, 1, 1], [128, 1, 1]);
    pass.barrier().pipeline(pm).buffer(d, 0, 0).buffer(c, 0, 1).groups([5, 1, 1], [192, 1, 1]);
    t.run(pass)?;
    let wa: Vec<u32> = (0..N as u32).map(|i| i * 3 + 1).collect();
    let wb: Vec<u32> = (0..N).map(|i| wa[(i / 128) * 128 + (i % 128 + 1) % 128]).collect();
    let wc: Vec<u32> = wb.iter().map(|v| v * 3 + 1).collect();
    let wd: Vec<u32> = wc[..960].iter().map(|v| v * 3 + 1).collect();
    expect("a", &t.words(a, N + 8)?, &wa)?;
    expect("device barrier", &t.words(b, N + 8)?, &wb)?;
    expect("encoder barrier", &t.words(c, N + 8)?, &wc)?;
    expect("192-thread groups", &t.words(d, 960 + 8)?, &wd)?;
    Ok("threadgroup_barrier(mem_device), concurrent encoder barriers, max 192 threads".into())
}

/// `c_spin_store`'s value for thread `i`: `spin` linear congruential steps from `i`.
fn spun(i: u32, spin: u32) -> u32 {
    (0..spin).fold(i, |v, _| v.wrapping_mul(1664525).wrapping_add(1013904223))
}

/// Threads of each ordering dispatch, and the rounds `c_spin_store` takes before its store.
const ORDER_N: usize = 4096;
const SPIN: u32 = 4096;

/// A store through an address a kernel loads orders the next dispatch: in one serial encoder,
/// with no barrier of the app's, `c_spin_store` writes X through the address its argument buffer
/// holds (Apple's metadata marks only that argument buffer, read), then `c_two` reads X at a bound
/// slot. The runtime must wait for the store.
fn unbound_store(t: &mut Suite) -> Res<String> {
    let (ps, _) = t.kernel("c_spin_store", &[], 0)?;
    let (p2, _) = t.kernel("c_two", &[], 0)?;
    let (x, xa) = t.addressed(&poison(ORDER_N + 8))?;
    let y = t.buffer(&poison(ORDER_N + 8))?;
    let args = t.buffer(&xa.to_le_bytes())?;
    let before = t.hazards();
    let mut pass = Pass::new(false);
    pass.pipeline(ps).buffer(args, 0, 0).bytes(1, &SPIN.to_le_bytes()).use_buffer(x, 2);
    pass.threads([ORDER_N as u64, 1, 1], [64, 1, 1]);
    pass.pipeline(p2).buffer(y, 0, 0).buffer(x, 0, 1).threads([ORDER_N as u64, 1, 1], [64, 1, 1]);
    t.run(pass)?;
    let hazards = t.hazards() - before;
    let wx: Vec<u32> = (0..ORDER_N as u32).map(|i| spun(i, SPIN)).collect();
    let wy: Vec<u32> = wx.iter().map(|v| v.wrapping_mul(3).wrapping_add(1)).collect();
    expect("stored through the loaded address", &t.words(x, ORDER_N + 8)?, &wx)?;
    expect("read at a bound slot after it", &t.words(y, ORDER_N + 8)?, &wy)?;
    if hazards == 0 {
        return Err("no barrier after a store through a loaded address".into());
    }
    Ok(format!("{ORDER_N} stores through a loaded address after {SPIN} rounds each, then a bound read; {hazards} barrier"))
}

/// A producer and consumer that reach their data only through addresses argument buffers hold:
/// `c_spin_store` writes X, `c_chase_copy` copies X to Z through its argument buffer's two
/// addresses, and `c_two` reads Z at a bound slot, in one serial encoder with no barrier of the
/// app's. Each must wait for the one before it.
fn unbound_chase(t: &mut Suite) -> Res<String> {
    let (ps, _) = t.kernel("c_spin_store", &[], 0)?;
    let (pc, _) = t.kernel("c_chase_copy", &[], 0)?;
    let (p2, _) = t.kernel("c_two", &[], 0)?;
    let (x, xa) = t.addressed(&poison(ORDER_N + 8))?;
    let (z, za) = t.addressed(&poison(ORDER_N + 8))?;
    let w = t.buffer(&poison(ORDER_N + 8))?;
    let store = t.buffer(&xa.to_le_bytes())?;
    let pair = t.buffer(&[xa.to_le_bytes(), za.to_le_bytes()].concat())?;
    let before = t.hazards();
    let mut pass = Pass::new(false);
    pass.pipeline(ps).buffer(store, 0, 0).bytes(1, &SPIN.to_le_bytes()).use_buffer(x, 2);
    pass.threads([ORDER_N as u64, 1, 1], [64, 1, 1]);
    pass.pipeline(pc).buffer(pair, 0, 0).use_buffer(x, 1).use_buffer(z, 2);
    pass.threads([ORDER_N as u64, 1, 1], [64, 1, 1]);
    pass.pipeline(p2).buffer(w, 0, 0).buffer(z, 0, 1).threads([ORDER_N as u64, 1, 1], [64, 1, 1]);
    t.run(pass)?;
    let hazards = t.hazards() - before;
    let wx: Vec<u32> = (0..ORDER_N as u32).map(|i| spun(i, SPIN)).collect();
    let wz: Vec<u32> = wx.iter().map(|v| v ^ 0x5a5a_5a5a).collect();
    let ww: Vec<u32> = wz.iter().map(|v| v.wrapping_mul(3).wrapping_add(1)).collect();
    expect("producer", &t.words(x, ORDER_N + 8)?, &wx)?;
    expect("pointer-chasing consumer", &t.words(z, ORDER_N + 8)?, &wz)?;
    expect("bound read after it", &t.words(w, ORDER_N + 8)?, &ww)?;
    if hazards < 2 {
        return Err(format!("{hazards} barriers among three dependent dispatches"));
    }
    Ok(format!("producer, consumer through an argument buffer's addresses, then a bound read; {hazards} barriers"))
}

/// Dispatches of disjoint buffers at bound slots need no barrier between them: in one serial
/// encoder, 16 `c_two` dispatches each read the one source and write a destination of their own.
/// The runtime places no hazard barrier among them, as it places none among a translation's.
fn disjoint_buffers(t: &mut Suite) -> Res<String> {
    const K: usize = 16;
    const N: usize = 256;
    let (p2, _) = t.kernel("c_two", &[], 0)?;
    let src: Vec<u32> = (0..N as u32).map(|i| i * 7 + 5).collect();
    let s = t.buffer(&u32s(&src))?;
    let mut dsts = Vec::new();
    for _ in 0..K {
        dsts.push(t.buffer(&poison(N + 8))?);
    }
    let before = t.hazards();
    let mut pass = Pass::new(false);
    for &d in &dsts {
        pass.pipeline(p2).buffer(d, 0, 0).buffer(s, 0, 1).threads([N as u64, 1, 1], [64, 1, 1]);
    }
    t.run(pass)?;
    let hazards = t.hazards() - before;
    let want: Vec<u32> = src.iter().map(|v| v * 3 + 1).collect();
    for (k, &d) in dsts.iter().enumerate() {
        expect(&format!("destination {k}"), &t.words(d, N + 8)?, &want)?;
    }
    if hazards != 0 {
        return Err(format!("{hazards} hazard barriers among {K} dispatches of disjoint buffers"));
    }
    Ok(format!("{K} dispatches of disjoint destinations from one source, 0 hazard barriers"))
}

/// Core Image's `ci_affine_clamp_to_alpha_premul_linear_to_srgb_unpremul_asgDownV_nearest`
/// (Settings, iOS 27.3), from the private capture `<dir>/416-compute.metallib`. Its parameters
/// make the 12-tap vertical Lanczos filter one tap: unit scales, a tap step of one row and phase
/// 0 give the centre weight 1, taps 1 and 2 rows away sin(pi k) weights below 1e-7 and the rest
/// 0. Identity transforms then read texel (x, y) for pixel (x, y): each written pixel is the
/// sRGB encoding of its texel, within one unit for Apple's fast pow; pixels past the early-out
/// extent keep their poison.
fn core_image(t: &mut Suite, dir: &std::path::Path) -> Res<String> {
    const NAME: &str = "ci_affine_clamp_to_alpha_premul_linear_to_srgb_unpremul_asgDownV_nearest";
    let (w, h, ex, ey) = (32u64, 16u64, 30u32, 15u32);
    let p = captured(t, dir, "416-compute.metallib", NAME)?;
    let src = t.texture(T2D, RGBA8, [w, h, 1], 1, 1, READ)?;
    let dst = t.texture(T2D, RGBA8, [w, h, 1], 1, 1, WRITE)?;
    let texel = |x: u64, y: u64| [(x * 8) as u8, (y * 16) as u8, ((x + y) * 4) as u8, 255];
    let img: Vec<u8> = (0..h).flat_map(|y| (0..w).flat_map(move |x| texel(x, y))).collect();
    t.replace(src, [w, h, 1], 0, 0, 4, &img)?;
    t.replace(dst, [w, h, 1], 0, 0, 4, &poison((w * h) as usize))?;
    let smp = t.sampler(0, 0, true)?;
    let mut params = [0f32; 44];
    params[4] = 1.0; // destination transform rows
    params[9] = 1.0;
    params[14] = 1.0;
    params[16..20].copy_from_slice(&[1.0, 1.0, ex as f32, ey as f32]); // scale, extent
    params[20] = 1.0 / w as f32; // source transform rows, to normalized coordinates
    params[25] = 1.0 / h as f32;
    params[36..40].copy_from_slice(&[1.0, 1.0, 0.0, 1.0]); // filter scale and tap step
    let buf = t.buffer(&le(&params, f32::to_le_bytes))?;
    let mut pass = Pass::new(false);
    pass.pipeline(p).buffer(buf, 0, 0).sampler(smp, 0).texture(dst, 0).texture(src, 1);
    pass.threads([w, h, 1], [16, 16, 1]);
    t.run(pass)?;
    let got = t.get(dst, [w, h, 1], 0, 0, 4)?;
    let srgb = |v: u8| {
        let c = v as f64 / 255.0;
        let s = if c < 0.0031308 { 12.92 * c } else { 1.055 * c.powf(1.0 / 2.4) - 0.055 };
        s * 255.0
    };
    let mut worst = 0f64;
    for (i, px) in got.chunks_exact(4).enumerate() {
        let (x, y) = ((i as u64) % w, (i as u64) / w);
        if x >= ex as u64 || y >= ey as u64 {
            if px != POISON.to_le_bytes() {
                return Err(format!("pixel ({x},{y}) past the extent was written: {px:?}"));
            }
            continue;
        }
        let want = texel(x, y);
        for c in 0..4 {
            let exact = if c == 3 { 255.0 } else { srgb(want[c]) };
            let off = (px[c] as f64 - exact).abs();
            worst = worst.max(off);
            if off > 1.0 {
                return Err(format!("pixel ({x},{y}) channel {c}: got {}, expected {exact:.2}", px[c]));
            }
        }
    }
    Ok(format!("{ex}x{ey} of {w}x{h} pixels = sRGB(texel), worst {worst:.2} units; extent kept"))
}

/// A kernel from a captured app library `<dir>/<file>`.
fn captured(t: &mut Suite, dir: &std::path::Path, file: &str, name: &str) -> Res<u64> {
    let lib = std::fs::read(dir.join(file)).map_err(err(file))?;
    let id = t.id();
    t.ok(LIB_NEW, Wr::default().u64(id).u64(lib.len() as u64).bytes(&lib), &format!("LIB_NEW {file}"))?;
    let saved = std::mem::replace(&mut t.lib, id);
    let made = t.kernel(name, &[], 0);
    t.lib = saved;
    Ok(made?.0)
}

/// Core Animation's `compute_average_luma` (Settings, iOS 27.3), from the private capture
/// `<dir>/436-compute.metallib`: each thread sums up to 8 half4 texels along x from
/// `origin + (8 gid.x, gid.y)` while inside `bound`, a threadgroup memory tree reduces the
/// group's sums and thread 0 stores one float4 per threadgroup. Texels hold small integers, so
/// every sum is exact in any order.
fn core_animation(t: &mut Suite, dir: &std::path::Path) -> Res<String> {
    let (w, h) = (64u32, 16u32);
    let (origin, bound) = ([3u32, 2], [61u32, 13]);
    let (groups, size) = ([3u32, 2], [8u32, 8]);
    let p = captured(t, dir, "436-compute.metallib", "compute_average_luma")?;
    let texel = |x: u32, y: u32| [x % 5, y % 3, (x + y) % 4, 1];
    let src = t.texture(T2D, RGBA16F, [w as u64, h as u64, 1], 1, 1, READ)?;
    let img: Vec<u8> = (0..h)
        .flat_map(|y| (0..w).flat_map(move |x| texel(x, y)))
        .flat_map(|v| half(v as f32).to_le_bytes())
        .collect();
    t.replace(src, [w as u64, h as u64, 1], 0, 0, 8, &img)?;
    // The uniforms: ushort2 origin, ushort2 bound, then 12 bytes this kernel ignores.
    let mut u = Wr::default();
    u.u32(origin[0] | origin[1] << 16).u32(bound[0] | bound[1] << 16).u32(POISON).u32(POISON).u32(POISON);
    let ub = t.buffer(&u.0)?;
    let n = (groups[0] * groups[1]) as usize;
    let out = t.buffer(&poison(4 * n + 8))?;
    let mut pass = Pass::new(false);
    pass.pipeline(p).texture(src, 0).buffer(ub, 0, 0).buffer(out, 0, 2).tgmem(16 * size[0] * size[1], 0);
    pass.groups([groups[0] as u64, groups[1] as u64, 1], [size[0] as u64, size[1] as u64, 1]);
    t.run(pass)?;
    let mut want = Vec::new();
    for gy in 0..groups[1] {
        for gx in 0..groups[0] {
            let mut sum = [0u32; 4];
            for ty in 0..size[1] {
                for tx in 0..size[0] {
                    let (x0, y) = ((gx * size[0] + tx) * 8 + origin[0], gy * size[1] + ty + origin[1]);
                    for x in (x0..x0 + 8).filter(|&x| x < bound[0] && y < bound[1]) {
                        for (s, v) in sum.iter_mut().zip(texel(x, y)) {
                            *s += v;
                        }
                    }
                }
            }
            want.extend(sum.map(|v| (v as f32).to_bits()));
        }
    }
    expect("luma sums", &t.words(out, 4 * n + 8)?, &want)?;
    Ok(format!("{}x{} threadgroups of {}x{} over a {w}x{h} half4 texture: exact sums", groups[0], groups[1], size[0], size[1]))
}

/// Functions Apple keeps out of line, called from main.
fn calls(t: &mut Suite) -> Res<String> {
    const N: usize = 256;
    let (p, _) = t.kernel("c_call", &[], 0)?;
    let x: Vec<f32> = (0..N).map(|i| (i % 8) as f32 * 0.5 - 2.0).collect();
    let k = [1.0f32, -2.0, 0.5, 3.0, 2.0, -1.0, 4.0];
    let bx = t.buffer(&le(&x, f32::to_le_bytes))?;
    let bk = t.buffer(&le(&k, f32::to_le_bytes))?;
    let of = t.buffer(&poison(N + 8))?;
    let ou = t.buffer(&poison(N + 8))?;
    let mut pass = Pass::new(false);
    pass.pipeline(p).buffer(bx, 0, 0).buffer(bk, 0, 1).buffer(of, 0, 2).buffer(ou, 0, 3);
    pass.threads([N as u64, 1, 1], [64, 1, 1]);
    t.run(pass)?;
    let horner = |x: f32, k: &[f32]| k.iter().fold(0.0f32, |s, &c| s * x + c);
    let mix = |a: u32, b: u32| a.wrapping_mul(2654435761) ^ (b >> 3) ^ a.wrapping_add(b);
    let wf: Vec<u32> = x.iter().map(|&v| (horner(v, &k[..4]) + horner(v * 0.5, &k[4..])).to_bits()).collect();
    let wu: Vec<u32> = (0..N as u32).map(|i| mix(i, mix(i + 7, 3))).collect();
    expect("float calls", &t.words(of, N + 8)?, &wf)?;
    expect("integer calls", &t.words(ou, N + 8)?, &wu)?;
    Ok(format!("{N} threads calling two noinline functions, one in a loop"))
}

/// A kernel that calls two functions of a Metal dynamic library, built from `compute_dylib.metal`:
/// the dynamic library `<dir>/libcompute_dy.metallib`, loaded first, and the kernel's library
/// `<dir>/compute_dylib.metallib`, linked against it. The native compiler request carries the
/// dynamic library, and the worker links its code after the kernel.
fn dylib(t: &mut Suite, dir: &std::path::Path) -> Res<String> {
    const N: usize = 300;
    const K: u32 = 0x9e37_79b9;
    let file = "libcompute_dy.metallib";
    let dy = std::fs::read(dir.join(file)).map_err(err(file))?;
    let id = t.id();
    t.ok(LIB_NEW, Wr::default().u64(id).u64(dy.len() as u64).bytes(&dy), &format!("LIB_NEW {file}"))?;
    let p = captured(t, dir, "compute_dylib.metallib", "c_dylib")?;
    let input: Vec<u32> = (0..N as u32).map(|i| i.wrapping_mul(0x0100_0193) ^ (i << 20) ^ 0xa5a5_0000).collect();
    let rows: Vec<i32> = (0..8 * N as i32).map(|j| j * 37 % 1001 - 500).collect();
    let bi = t.buffer(&u32s(&input))?;
    let br = t.buffer(&le(&rows, i32::to_le_bytes))?;
    let out = t.buffer(&poison(2 * N + 8))?;
    let mut pass = Pass::new(false);
    pass.pipeline(p).buffer(bi, 0, 0).buffer(br, 0, 1).buffer(out, 0, 2);
    pass.bytes(3, &u32s(&[N as u32, K]));
    pass.threads([N as u64, 1, 1], [64, 1, 1]);
    t.run(pass)?;
    let hash = |x: u32, k: u32| {
        let x = (x ^ (x >> 16)).wrapping_mul(0x7feb_352d);
        let x = (x ^ (x >> 15)).wrapping_mul(k | 1);
        x ^ (x >> 16)
    };
    let want: Vec<u32> = (0..N)
        .flat_map(|i| {
            let s = (0..i % 9).fold(i as i32, |s, j| s + rows[8 * i + j] * (j as i32 + 1));
            [hash(input[i], K), (s ^ (hash(s as u32, 3) & 0xff) as i32) as u32]
        })
        .collect();
    expect("dynamic library calls", &t.words(out, 2 * N + 8)?, &want)?;
    Ok(format!("{N} threads calling 2 functions of {file}, one with a loop"))
}

/// SiriBlur (`<dir>/7b-compute.metallib`) at LOD 1: it sizes, samples and writes mip level 1
/// (`write(color, gid, lod)`). Level-1 inputs are constant along the blur direction, so the
/// output is exact; output level 0 keeps its poison.
fn siri_blur_lod(t: &mut Suite, dir: &std::path::Path) -> Res<String> {
    const W: u64 = 32;
    const L: u64 = W / 2;
    let p = captured(t, dir, "7b-compute.metallib", "SiriBlur")?;
    let pattern = |a: u64| [a % 3 == 0, a % 2 == 1, a % 5 < 2, true].map(|b| if b { 255u8 } else { 0 });
    let mut checked = 0;
    for horizontal in [true, false] {
        let src = t.texture(T2D, RGBA8, [W, W, 1], 2, 1, READ)?;
        let dst = t.texture(T2D, RGBA8, [W, W, 1], 2, 1, WRITE)?;
        let img: Vec<u8> =
            (0..L).flat_map(|y| (0..L).flat_map(move |x| pattern(if horizontal { y } else { x }))).collect();
        t.replace(src, [W, W, 1], 0, 0, 4, &vec![0x80; (W * W * 4) as usize])?;
        t.replace(src, [L, L, 1], 1, 0, 4, &img)?;
        t.replace(dst, [W, W, 1], 0, 0, 4, &poison((W * W) as usize))?;
        t.replace(dst, [L, L, 1], 1, 0, 4, &poison((L * L) as usize))?;
        let mut pass = Pass::new(false);
        pass.pipeline(p).texture(src, 0).texture(dst, 1);
        pass.bytes(0, &1f32.to_le_bytes()).bytes(1, &[horizontal as u8]);
        pass.threads([L, L, 1], [8, 8, 1]);
        t.run(pass)?;
        let axis = if horizontal { "horizontal" } else { "vertical" };
        let got = t.get(dst, [L, L, 1], 1, 0, 4)?;
        for (i, (g, w)) in got.chunks_exact(4).zip(img.chunks_exact(4)).enumerate() {
            if g != w {
                let (x, y) = (i as u64 % L, i as u64 / L);
                return Err(format!("{axis} level 1 ({x},{y}): got {g:?}, expected {w:?}"));
            }
        }
        if t.get(dst, [W, W, 1], 0, 0, 4)? != poison((W * W) as usize) {
            return Err(format!("{axis}: level 0 of the output was written"));
        }
        checked += L * L;
    }
    Ok(format!("{checked} level-1 pixels exact in both directions, level 0 kept"))
}

/// Patterns from games: a dynamically indexed texture array after another texture, an array of
/// samplers with different address modes, simdgroup and quad builtins, threadgroup min/max/or.
fn games(t: &mut Suite) -> Res<String> {
    // Texture array at slot 2, after slot 0.
    let (p, _) = t.kernel("c_texarr", &[], 0)?;
    let texel = |k: u32, x: u32| [(k * 60 + x) as u8, (x * 20) as u8, (k * 7 + 1) as u8, 128];
    let mut tex = Vec::new();
    for k in 0..5 {
        let id = t.texture(T2D, RGBA8, [8, 1, 1], 1, 1, READ)?;
        t.replace(id, [8, 1, 1], 0, 0, 4, &(0..8).flat_map(|x| texel(k, x)).collect::<Vec<u8>>())?;
        tex.push(id);
    }
    let smp = t.sampler(0, 0, true)?;
    const N: u32 = 64;
    let o = t.buffer(&poison(8 * N as usize + 8))?;
    let mut pass = Pass::new(false);
    pass.pipeline(p).texture(tex[4], 0).sampler(smp, 0).buffer(o, 0, 0);
    for k in 0..4 {
        pass.texture(tex[k], 2 + k as u32);
    }
    pass.threads([N as u64, 1, 1], [32, 1, 1]);
    t.run(pass)?;
    let mut want = Vec::new();
    for i in 0..N {
        let x = i & 7;
        let (a, f) = (texel((i * 5 + 1) & 3, x), texel(4, x));
        want.extend((0..4).map(|c| a[c] as u32 + f[c] as u32));
        want.extend(texel((i >> 3) & 3, x).map(u32::from));
    }
    expect("texture array", &t.words(o, 8 * N as usize + 8)?, &want)?;

    // Samplers 1..3: clamp to edge, repeat, mirrored repeat; u from -0.625 to 1.125.
    let (p, _) = t.kernel("c_smparr", &[], 0)?;
    let line = t.texture(T2D, RGBA8, [4, 1, 1], 1, 1, READ)?;
    let px = |x: u32| [(x * 70 + 10) as u8, (200 - x * 50) as u8, x as u8, 255];
    t.replace(line, [4, 1, 1], 0, 0, 4, &(0..4).flat_map(px).collect::<Vec<u8>>())?;
    let modes = [0u32, 2, 3];
    let mut pass = Pass::new(false);
    let o = t.buffer(&poison(4 * 24 + 8))?;
    pass.pipeline(p).texture(line, 0).buffer(o, 0, 0);
    for (k, mode) in modes.iter().enumerate() {
        let s = t.sampler(0, *mode, true)?;
        pass.sampler(s, 1 + k as u32);
    }
    pass.threads([24, 1, 1], [24, 1, 1]);
    t.run(pass)?;
    let want: Vec<u32> = (0..24u32)
        .flat_map(|i| {
            let u = ((i % 8) as f32 + 0.5) / 4.0 - 0.75;
            let x = (u * 4.0).floor() as i32; // nearest: the texel containing u
            let x = match modes[(i % 3) as usize] {
                0 => x.clamp(0, 3),
                2 => x.rem_euclid(4),
                _ => {
                    let m = x.rem_euclid(8);
                    if m < 4 { m } else { 7 - m }
                }
            };
            px(x as u32).map(u32::from)
        })
        .collect();
    expect("sampler array", &t.words(o, 4 * 24 + 8)?, &want)?;

    // 3 simdgroups of 32 per threadgroup.
    let (p, _) = t.kernel("c_lanes", &[], 0)?;
    let o = t.buffer(&poison(4 * 384 + 8))?;
    let mut pass = Pass::new(false);
    pass.pipeline(p).buffer(o, 0, 0).threads([384, 1, 1], [96, 1, 1]);
    t.run(pass)?;
    let want: Vec<u32> = (0..384u32).flat_map(|i| {
        let l = i % 96;
        [(l / 32) | 3 << 8, (l % 32) | 32 << 8, 96, l % 4]
    }).collect();
    expect("simdgroup builtins", &t.words(o, 4 * 384 + 8)?, &want)?;

    // Threadgroup min/max/or over 4 groups of 64.
    let (p, _) = t.kernel("c_tgminmax", &[], 0)?;
    let o = t.buffer(&poison(48 + 8))?;
    let mut pass = Pass::new(false);
    pass.pipeline(p).buffer(o, 0, 0).groups([4, 1, 1], [64, 1, 1]);
    t.run(pass)?;
    let mut want = Vec::new();
    for g in 0..4u32 {
        let (mut hi, mut lo, mut bits) = ([0u32; 4], [u32::MAX; 4], [0u32; 4]);
        for l in 0..64u32 {
            let v = (g * 64 + l).wrapping_mul(2654435761) >> 7;
            hi[(l & 3) as usize] = hi[(l & 3) as usize].max(v);
            lo[((l >> 2) & 3) as usize] = lo[((l >> 2) & 3) as usize].min(v);
            bits[((l >> 4) & 3) as usize] |= 1 << (l & 15);
        }
        want.extend(hi.into_iter().chain(lo).chain(bits));
    }
    expect("threadgroup min/max/or", &t.words(o, 48 + 8)?, &want)?;
    Ok("texture array at slot 2 (dynamic index), 3 sampler address modes, simd/quad builtins, threadgroup min/max/or".into())
}

/// A stage input layout of `stride` (None: `MTLBufferLayoutStrideDynamic`) stepping by `step` at
/// `rate`.
fn stage_layout(stride: Option<u32>, step: StepFunction, rate: u32) -> StageInputLayoutDescriptor {
    let mut l = StageInputLayoutDescriptor::new(stride);
    l.step_function = step;
    l.step_rate = rate;
    l
}

/// The element a thread fetches on its step's axis, as Metal fetches it: its position over the
/// step rate, clamped to the region's size less one (a size of 0 clamps nothing), looked up in
/// the index buffer for an indexed step, plus the region's origin.
fn stage_element(pos: u32, rate: u32, origin: u32, size: u32, index: Option<&[u32]>) -> u32 {
    let q = pos / rate;
    let q = if size == 0 { q } else { q.min(size - 1) };
    origin + index.map_or(q, |ix| ix[q as usize])
}

/// `c_stagein`'s buffer 1: element `e`'s 24 bytes, a Float4 and a Half4.
fn stage_a(e: u32) -> [u32; 6] {
    let ef = e as f32;
    let f = [ef * 1.5 + 0.25, -ef, ef * 0.125, 1000.0 + ef];
    let h = [half(ef * 0.5), half(-ef * 0.25), half(2.0), half(ef + 0.75)];
    [
        f[0].to_bits(),
        f[1].to_bits(),
        f[2].to_bits(),
        f[3].to_bits(),
        u32::from(h[0]) | u32::from(h[1]) << 16,
        u32::from(h[2]) | u32::from(h[3]) << 16,
    ]
}

/// `c_stagein`'s buffer 2, element `e`: a UChar4Normalized's bytes, a Short2, a Float3 and an
/// UInt1010102Normalized's fields.
fn stage_n(e: u32) -> [u32; 4] {
    [(e * 3) % 256, 255 - e, (e * 37) % 256, 0x80]
}
fn stage_s(e: u32) -> [i16; 2] {
    [-(e as i16) * 100, (e * 7 + 1) as i16]
}
fn stage_f(e: u32) -> [f32; 3] {
    [e as f32 * -2.5, 0.5, (e * e) as f32]
}
fn stage_q(e: u32) -> [u32; 4] {
    [(e * 13) % 1024, 1023 - e, (e * 29) % 1024, e % 4]
}

/// `c_stagein`'s buffer 2: element `e`'s 24 bytes, the UChar4Normalized, the Short2, the Float3
/// at 8 and the UInt1010102Normalized at 20.
fn stage_b(e: u32) -> [u32; 6] {
    let (n, s, p, q) = (stage_n(e), stage_s(e), stage_f(e), stage_q(e));
    [
        n[0] | n[1] << 8 | n[2] << 16 | n[3] << 24,
        u32::from(s[0] as u16) | u32::from(s[1] as u16) << 16,
        p[0].to_bits(),
        p[1].to_bits(),
        p[2].to_bits(),
        q[0] | q[1] << 10 | q[2] << 20 | q[3] << 30,
    ]
}

/// `c_stagein`'s pipeline descriptor: buffer 1's layout (Float4 at 0, Half4 at 16) steps along x
/// and buffer 2's along y, at `strides` (None: `MTLBufferLayoutStrideDynamic`).
fn stage_formats(strides: [Option<u32>; 2]) -> StageInputDescriptor {
    let mut d = StageInputDescriptor::new();
    d.layouts.insert(1, stage_layout(strides[0], StepFunction::ThreadPositionInGridX, 1));
    d.layouts.insert(2, stage_layout(strides[1], StepFunction::ThreadPositionInGridY, 1));
    let attrs = [
        (AttributeFormat::Float4, 0, 1),
        (AttributeFormat::Half4, 16, 1),
        (AttributeFormat::UChar4Normalized, 0, 2),
        (AttributeFormat::Short2, 4, 2),
        (AttributeFormat::Float3, 8, 2),
        (AttributeFormat::UInt1010102Normalized, 20, 2),
    ];
    for (i, (format, offset, buffer)) in attrs.into_iter().enumerate() {
        d.attributes.insert(i as u32, StageInputAttributeDescriptor::new(format, offset, buffer));
    }
    d
}

/// What `c_stagein` writes, 16 words a thread, over `grid` under a region at `origin` of `size`
/// with buffer 2 bound `skip` elements in.
fn stage_formats_want(grid: [u32; 2], origin: [u32; 2], size: [u32; 2], skip: u32) -> Vec<u32> {
    let mut want = Vec::new();
    for y in 0..grid[1] {
        for x in 0..grid[0] {
            let ex = stage_element(x, 1, origin[0], size[0], None);
            let ey = stage_element(y, 1, origin[1], size[1], None) + skip;
            let (s, p, q) = (stage_s(ey), stage_f(ey), stage_q(ey));
            want.extend(stage_a(ex));
            want.extend(stage_n(ey));
            want.extend([s[0] as i32 as u32, s[1] as i32 as u32]);
            want.extend(p.map(f32::to_bits));
            want.push(q[0] | q[1] << 10 | q[2] << 20 | q[3] << 30);
        }
    }
    want
}

/// `c_stagein_step`'s elements: a UInt4 of each element index.
fn stage_word(e: u32) -> [u32; 4] {
    [e, e * 3 + 1, 0xabc0_0000 | e, !e]
}

/// `e` elements made by `f`, each followed by `pad` words of poison.
fn stage_spread<const N: usize>(e: u32, f: fn(u32) -> [u32; N], pad: usize) -> Vec<u8> {
    u32s(&(0..e).flat_map(|i| f(i).into_iter().chain(std::iter::repeat_n(POISON, pad))).collect::<Vec<_>>())
}

/// `[[stage_in]]` kernels under their pipelines' stage input descriptors: Float4, Half4,
/// UChar4Normalized, Short2, packed Float3 and UInt1010102Normalized attributes over two layouts
/// (x and y, one bound at an offset) clamped to a 2D stage-in region, then the X and Y indexed
/// steps with 16- and 32-bit index buffers, step rates 2 and 3, a region never set and a size of 0.
fn stage_in(t: &mut Suite) -> Res<String> {
    const E: u32 = 64;
    let p = t.stage_kernel("c_stagein", stage_formats([Some(24), Some(24)]))?;
    const SKIP: u32 = 2; // buffer 2 is bound 2 elements in
    let (grid, origin, size) = ([8u32, 6], [2u32, 1], [5u32, 3]);
    let ba = t.buffer(&stage_spread(E, stage_a, 0))?;
    let bb = t.buffer(&stage_spread(E, stage_b, 0))?;
    let n = (grid[0] * grid[1]) as usize;
    let out = t.buffer(&poison(16 * n + 16))?;
    let mut pass = Pass::new(false);
    pass.pipeline(p).buffer(ba, 0, 1).buffer(bb, 24 * u64::from(SKIP), 2).buffer(out, 0, 4);
    pass.stage_in([origin[0].into(), origin[1].into(), 0], [size[0].into(), size[1].into(), 1]);
    pass.threads([grid[0].into(), grid[1].into(), 1], [3, 4, 1]);
    t.run(pass)?;
    expect("formats", &t.words(out, 16 * n + 16)?, &stage_formats_want(grid, origin, size, SKIP))?;

    // Each step function: buffer 1 holds 32-byte elements, a UInt4 then 16 bytes the fetch skips.
    let element = stage_word;
    let data = t.buffer(&stage_spread(256, stage_word, 4))?;
    let idx16: Vec<u32> = (0..64).map(|i| (i * 7 + 3) % 100).collect();
    let idx32: Vec<u32> = (0..64).map(|i| (i * 11 + 1) % 200).collect();
    let b16 = t.buffer(&le(&idx16.iter().map(|&i| i as u16).collect::<Vec<_>>(), u16::to_le_bytes))?;
    let b32 = t.buffer(&u32s(&idx32))?;
    struct Step {
        name: &'static str,
        step: StepFunction,
        rate: u32,
        index: Option<(IndexType, u32)>,
        region: Option<([u32; 2], [u32; 2])>,
        grid: [u32; 2],
        group: [u64; 2],
    }
    let steps = [
        Step { name: "x indexed u16", step: StepFunction::ThreadPositionInGridXIndexed, rate: 1, index: Some((IndexType::UInt16, 3)), region: Some(([5, 0], [10, 1])), grid: [16, 1], group: [5, 1] },
        Step { name: "x indexed u32 rate 2, no region", step: StepFunction::ThreadPositionInGridXIndexed, rate: 2, index: Some((IndexType::UInt32, 3)), region: None, grid: [16, 2], group: [8, 1] },
        Step { name: "y indexed u32", step: StepFunction::ThreadPositionInGridYIndexed, rate: 1, index: Some((IndexType::UInt32, 5)), region: Some(([0, 3], [1, 4])), grid: [4, 6], group: [4, 3] },
        Step { name: "x rate 3", step: StepFunction::ThreadPositionInGridX, rate: 3, index: None, region: Some(([7, 0], [4, 1])), grid: [16, 1], group: [16, 1] },
        Step { name: "y size 0", step: StepFunction::ThreadPositionInGridY, rate: 1, index: None, region: Some(([0, 2], [2, 0])), grid: [3, 5], group: [3, 2] },
    ];
    for s in &steps {
        let mut d = StageInputDescriptor::new();
        d.layouts.insert(1, stage_layout(Some(32), s.step, s.rate));
        d.attributes.insert(0, StageInputAttributeDescriptor::new(AttributeFormat::UInt4, 0, 1));
        if let Some((ty, slot)) = s.index {
            d.index_type = ty;
            d.index_buffer_index = slot;
        }
        let p = t.stage_kernel("c_stagein_step", d)?;
        let n = (s.grid[0] * s.grid[1]) as usize;
        let out = t.buffer(&poison(4 * n + 8))?;
        let mut pass = Pass::new(false);
        pass.pipeline(p).buffer(data, 0, 1).buffer(out, 0, 4);
        let table = match s.index {
            Some((IndexType::UInt16, slot)) => {
                pass.buffer(b16, 0, slot);
                Some(&idx16[..])
            }
            Some((_, slot)) => {
                pass.buffer(b32, 0, slot);
                Some(&idx32[..])
            }
            None => None,
        };
        let (origin, size) = s.region.unwrap_or(([0; 2], [0; 2]));
        if s.region.is_some() {
            pass.stage_in([origin[0].into(), origin[1].into(), 0], [size[0].into(), size[1].into(), 1]);
        }
        pass.threads([s.grid[0].into(), s.grid[1].into(), 1], [s.group[0], s.group[1], 1]);
        t.run(pass)?;
        let axis = usize::from(matches!(s.step, StepFunction::ThreadPositionInGridY | StepFunction::ThreadPositionInGridYIndexed));
        let mut want = Vec::new();
        for y in 0..s.grid[1] {
            for x in 0..s.grid[0] {
                let pos = [x, y][axis];
                want.extend(element(stage_element(pos, s.rate, origin[axis], size[axis], table)));
            }
        }
        expect(s.name, &t.words(out, 4 * n + 8)?, &want)?;
    }
    Ok(format!("6 formats over x and y layouts in a 2D region, then {} step functions", steps.len()))
}

/// `[[stage_in]]` layouts of `MTLBufferLayoutStrideDynamic`, which fetch at the stride their
/// buffer was bound with (Apple's AttributeStride driver constant, 131): `c_stagein` with both
/// layouts dynamic (strides 28 and 32, buffer 2 bound 3 elements in), then with buffer 1's static
/// (24) and buffer 2's dynamic; then `c_stagein_step`'s UInt4 in one pass that binds it at
/// strides 32, 16 and 20 (`setBuffer:offset:attributeStride:`, the last at byte 8), at 64 after
/// `setBufferOffset:attributeStride:`, at 16 from `setBytes:length:attributeStride:` and at 0
/// after a plain bind, which Metal leaves undocumented: every thread fetches the element at the
/// bind offset, as an M3 Max on macOS 27.0.1 did (metal2vulkan-runtime's
/// `set_buffer_with_attribute_stride`); then a Y-indexed step at rate 2 and stride 64.
fn stage_in_dynamic(t: &mut Suite) -> Res<String> {
    const E: u32 = 64;
    const SKIP: u32 = 3;
    let (grid, origin, size) = ([6u32, 5], [1u32, 2], [4u32, 2]);
    let n = (grid[0] * grid[1]) as usize;
    let a24 = t.buffer(&stage_spread(E, stage_a, 0))?;
    let a28 = t.buffer(&stage_spread(E, stage_a, 1))?;
    let b32 = t.buffer(&stage_spread(E, stage_b, 2))?;
    let both = t.stage_kernel("c_stagein", stage_formats([None, None]))?;
    let mixed = t.stage_kernel("c_stagein", stage_formats([Some(24), None]))?;
    let outs = [t.buffer(&poison(16 * n + 16))?, t.buffer(&poison(16 * n + 16))?];
    let mut pass = Pass::new(false);
    pass.pipeline(both).buffer_stride(a28, 0, 28, 1).buffer_stride(b32, 32 * u64::from(SKIP), 32, 2);
    pass.buffer(outs[0], 0, 4);
    pass.stage_in([origin[0].into(), origin[1].into(), 0], [size[0].into(), size[1].into(), 1]);
    pass.threads([grid[0].into(), grid[1].into(), 1], [2, 5, 1]);
    // Buffer 2 keeps its binding and its stride.
    pass.pipeline(mixed).buffer(a24, 0, 1).buffer(outs[1], 0, 4);
    pass.threads([grid[0].into(), grid[1].into(), 1], [3, 3, 1]);
    t.run(pass)?;
    let want = stage_formats_want(grid, origin, size, SKIP);
    expect("two dynamic layouts", &t.words(outs[0], 16 * n + 16)?, &want)?;
    expect("a static and a dynamic layout", &t.words(outs[1], 16 * n + 16)?, &want)?;

    // c_stagein_step: a UInt4 at 0 of buffer 1, along x under a region at 3 of 20 elements.
    let dynamic = |t: &mut Suite, step: StepFunction, rate: u32, index: Option<u32>| {
        let mut d = StageInputDescriptor::new();
        d.layouts.insert(1, stage_layout(None, step, rate));
        d.attributes.insert(0, StageInputAttributeDescriptor::new(AttributeFormat::UInt4, 0, 1));
        if let Some(slot) = index {
            d.index_type = IndexType::UInt16;
            d.index_buffer_index = slot;
        }
        t.stage_kernel("c_stagein_step", d)
    };
    let px = dynamic(t, StepFunction::ThreadPositionInGridX, 1, None)?;
    let data32 = t.buffer(&stage_spread(256, stage_word, 4))?;
    let data16 = t.buffer(&stage_spread(64, stage_word, 0))?;
    // 20-byte elements from byte 8.
    let mut words20 = vec![POISON; 2];
    words20.extend((0..64).flat_map(|e| stage_word(e).into_iter().chain([POISON])));
    let data20 = t.buffer(&u32s(&words20))?;
    let packed = stage_spread(24, stage_word, 0);
    let (gx, ox, sx) = (16u32, 3u32, 20u32);
    let at = move |x: u32| stage_element(x, 1, ox, sx, None);
    type Bind = Box<dyn Fn(&mut Pass)>;
    type Want = Box<dyn Fn(u32) -> [u32; 4]>;
    let rows: [(&str, Bind, Want); 6] = [
        ("stride 32", Box::new(move |p: &mut Pass| { p.buffer_stride(data32, 0, 32, 1); }), Box::new(move |x: u32| stage_word(at(x)))),
        ("stride 16", Box::new(move |p: &mut Pass| { p.buffer_stride(data16, 0, 16, 1); }), Box::new(move |x: u32| stage_word(at(x)))),
        ("stride 20 at byte 8", Box::new(move |p: &mut Pass| { p.buffer_stride(data20, 8, 20, 1); }), Box::new(move |x: u32| stage_word(at(x)))),
        (
            "setBufferOffset:attributeStride: to 64 at byte 64",
            Box::new(move |p: &mut Pass| { p.buffer_stride(data32, 0, 32, 1).offset_stride(64, 64, 1); }),
            Box::new(move |x: u32| stage_word(2 + 2 * at(x))),
        ),
        ("setBytes at stride 16", Box::new(move |p: &mut Pass| { p.bytes_stride(1, 16, &packed); }), Box::new(move |x: u32| stage_word(at(x)))),
        ("a plain bind: stride 0", Box::new(move |p: &mut Pass| { p.buffer(data16, 16 * 5, 1); }), Box::new(|_: u32| stage_word(5))),
    ];
    let outs: Vec<u64> = (0..rows.len()).map(|_| t.buffer(&poison(4 * gx as usize + 8))).collect::<Res<_>>()?;
    let mut pass = Pass::new(false);
    pass.pipeline(px).stage_in([ox.into(), 0, 0], [sx.into(), 1, 1]);
    for ((_, bind, _), &out) in rows.iter().zip(&outs) {
        bind(&mut pass);
        pass.buffer(out, 0, 4).threads([gx.into(), 1, 1], [8, 1, 1]);
    }
    // Y indexed at rate 2 through a 16-bit index buffer at slot 3, at stride 64.
    let py = dynamic(t, StepFunction::ThreadPositionInGridYIndexed, 2, Some(3))?;
    let idx16: Vec<u32> = (0..64).map(|i| (i * 7 + 3) % 100).collect();
    let b16 = t.buffer(&le(&idx16.iter().map(|&i| i as u16).collect::<Vec<_>>(), u16::to_le_bytes))?;
    let (gy, oy, sy) = ([2u32, 12], 4u32, 10u32);
    let ny = (gy[0] * gy[1]) as usize;
    let out_y = t.buffer(&poison(4 * ny + 8))?;
    pass.pipeline(py).buffer_stride(data32, 0, 64, 1).buffer(b16, 0, 3).buffer(out_y, 0, 4);
    pass.stage_in([0, oy.into(), 0], [1, sy.into(), 1]);
    pass.threads([gy[0].into(), gy[1].into(), 1], [2, 4, 1]);
    t.run(pass)?;
    for ((what, _, want), &out) in rows.iter().zip(&outs) {
        let want: Vec<u32> = (0..gx).flat_map(want).collect();
        expect(what, &t.words(out, 4 * gx as usize + 8)?, &want)?;
    }
    let mut want = Vec::new();
    for y in 0..gy[1] {
        for _ in 0..gy[0] {
            want.extend(stage_word(2 * stage_element(y, 2, oy, sy, Some(&idx16))));
        }
    }
    expect("y indexed rate 2 at stride 64", &t.words(out_y, 4 * ny + 8)?, &want)?;
    Ok(format!("2 formats dispatches, then {} binds of one dynamic layout and a Y-indexed one", rows.len()))
}

/// `setStageInRegionWithIndirectBuffer:indirectBufferOffset:`: Apple's fetch reads the region's six
/// words (`MTLStageInRegionIndirectArguments`, the origin then the size) where the buffer holds
/// them, at each dispatch's launch: `c_stagein`'s formats under regions at bytes 20 and 48 of one
/// buffer (the second of size 0 along x, which clamps nothing), then a direct region set after
/// them; `c_stagein_step` under a region a dispatch before it writes (`c_two`, 3w + 1 of each
/// word), which the encoder orders before the read; and an indirect dispatch whose threadgroup
/// counts share the region's buffer.
fn stage_in_indirect(t: &mut Suite) -> Res<String> {
    const E: u32 = 64;
    let p = t.stage_kernel("c_stagein", stage_formats([Some(24), Some(24)]))?;
    let ba = t.buffer(&stage_spread(E, stage_a, 0))?;
    let bb = t.buffer(&stage_spread(E, stage_b, 0))?;
    let grid = [7u32, 4];
    let n = (grid[0] * grid[1]) as usize;
    let mut words = vec![POISON; 5];
    words.extend([2, 1, 0, 5, 3, 1, POISON, 0, 2, 0, 0, 2, 1]);
    let regions = t.buffer(&u32s(&words))?;
    let outs = [t.buffer(&poison(16 * n + 16))?, t.buffer(&poison(16 * n + 16))?, t.buffer(&poison(16 * n + 16))?];
    let mut pass = Pass::new(false);
    pass.pipeline(p).buffer(ba, 0, 1).buffer(bb, 0, 2);
    pass.buffer(outs[0], 0, 4).stage_in_indirect(regions, 20).threads([7, 4, 1], [4, 2, 1]);
    pass.buffer(outs[1], 0, 4).stage_in_indirect(regions, 48).threads([7, 4, 1], [4, 2, 1]);
    pass.buffer(outs[2], 0, 4).stage_in([3, 0, 0], [2, 2, 1]).threads([7, 4, 1], [4, 2, 1]);
    t.run(pass)?;
    expect("region at byte 20", &t.words(outs[0], 16 * n + 16)?, &stage_formats_want(grid, [2, 1], [5, 3], 0))?;
    expect("region at byte 48", &t.words(outs[1], 16 * n + 16)?, &stage_formats_want(grid, [0, 2], [0, 2], 0))?;
    expect("a direct region after", &t.words(outs[2], 16 * n + 16)?, &stage_formats_want(grid, [3, 0], [2, 2], 0))?;

    let (two, _) = t.kernel("c_two", &[], 0)?;
    let mut d = StageInputDescriptor::new();
    d.layouts.insert(1, stage_layout(Some(32), StepFunction::ThreadPositionInGridX, 1));
    d.attributes.insert(0, StageInputAttributeDescriptor::new(AttributeFormat::UInt4, 0, 1));
    let step = t.stage_kernel("c_stagein_step", d)?;
    let data = t.buffer(&stage_spread(64, stage_word, 4))?;
    // c_two writes the region (10, 1, 1) of size (7, 1, 1) at byte 8.
    let written = t.buffer(&poison(8))?;
    // One buffer: threadgroup counts (2, 1, 1), then the region (4, 0, 0) of size (9, 1, 1).
    let shared = t.buffer(&u32s(&[2, 1, 1, 4, 0, 0, 9, 1, 1]))?;
    let outs = [t.buffer(&poison(4 * 16 + 8))?, t.buffer(&poison(4 * 16 + 8))?];
    let mut pass = Pass::new(false);
    pass.pipeline(two).buffer(written, 8, 0).bytes(1, &u32s(&[3, 0, 0, 2, 0, 0])).threads([6, 1, 1], [6, 1, 1]);
    pass.pipeline(step).buffer(data, 0, 1).buffer(outs[0], 0, 4).stage_in_indirect(written, 8);
    pass.threads([16, 1, 1], [8, 1, 1]);
    pass.buffer(outs[1], 0, 4).stage_in_indirect(shared, 12).indirect(shared, 0, [8, 1, 1]);
    t.run(pass)?;
    let want = |origin: u32, size: u32| -> Vec<u32> {
        (0..16).flat_map(|x| stage_word(stage_element(x, 1, origin, size, None))).collect()
    };
    expect("a region a dispatch wrote", &t.words(outs[0], 4 * 16 + 8)?, &want(10, 7))?;
    expect("beside indirect threadgroup counts", &t.words(outs[1], 4 * 16 + 8)?, &want(4, 9))?;
    Ok("3 regions at bytes 20 and 48 and a direct one, a GPU-written region, one beside indirect counts".into())
}

type Test = fn(&mut Suite) -> Res<String>;
type AppTest = fn(&mut Suite, &std::path::Path) -> Res<String>;

/// What thread `(x, y)` of a 64 by 64 grid in `(w, h)` threadgroups writes from its imageblock
/// kernel `name` (two words for `c_ib32`).
fn imageblock_words(name: &str, [w, h]: [u32; 2]) -> Vec<u32> {
    const N: u32 = 64;
    let mut out = vec![];
    for y in 0..N {
        for x in 0..N {
            let (lx, ly) = (x % w, y % h);
            // The grid position of the thread at local (ax, ay) of this threadgroup.
            let at = |ax: u32, ay: u32| (x - lx + ax, y - ly + ay);
            match name {
                "c_ib2" => {
                    let (gx, gy) = at(lx, ly ^ 1);
                    out.push(gx + 2 * gy);
                }
                "c_ib4" => {
                    let (gx, gy) = at(w - 1 - lx, h - 1 - ly);
                    out.push(gx * 100 + gy);
                }
                "c_ib8" => {
                    let (gx, gy) = at(lx ^ 1, ly ^ 1);
                    out.push(gx | gy << 16);
                }
                "c_ib16" => {
                    let (ax, ay) = (lx ^ 1, ly);
                    let (gx, gy) = at(ax, ay);
                    out.push((gx * 7 + gy) | ax << 12 | ay << 18 | 3 << 24 | 1 << 28);
                }
                _ => {
                    let (ax, ay) = (ly, lx);
                    let (gx, gy) = at(ax, ay);
                    out.push(gx | gy << 8 | ax << 16 | ay << 24);
                    out.push(gx * gy | 5 << 16 | 6 << 20 | 7 << 24);
                }
            }
        }
    }
    out
}

/// What thread `(x, y)` of a 64 by 64 grid in `(w, h)` threadgroups writes from `c_ib_tg` and
/// `c_ib_tgs`: the x of the thread at local `(lx ^ 1, ly ^ 1)` (its sample) plus the y of the
/// thread at local index `li ^ 1` (its threadgroup word): `(lx ^ 1, ly)`, for an even `w`.
fn imageblock_tg_words([w, _]: [u32; 2]) -> Vec<u32> {
    const N: u32 = 64;
    assert!(w % 2 == 0);
    let mut out = vec![];
    for y in 0..N {
        for x in 0..N {
            let lx = x % w;
            out.push(x - lx + (lx ^ 1) + y);
        }
    }
    out
}

/// Explicit-layout imageblocks of 2- to 32-byte samples (`c_ib*`), at threadgroup and imageblock
/// sizes up to 32 on a side: each thread reads another's sample after the imageblock barrier.
/// An imageblock beside threadgroup memory, an argument (`c_ib_tg`) or static (`c_ib_tgs`), keeps
/// both apart: each thread reads its neighbour's sample and its neighbour's threadgroup word. An
/// imageblock size past 32 on a side fails its command buffer.
fn imageblock(t: &mut Suite) -> Res<String> {
    const N: usize = 64 * 64;
    let mut runs = 0;
    for (name, words) in [("c_ib2", 1), ("c_ib4", 1), ("c_ib8", 1), ("c_ib16", 1), ("c_ib32", 2)] {
        let (p, (_, max, _)) = t.kernel(name, &[], 0)?;
        let square = name == "c_ib32";
        let sizes: &[[u32; 2]] = if square { &[[8, 8], [16, 16], [32, 32]] } else { &[[32, 8], [8, 32], [16, 16], [32, 32]] };
        for &size in sizes {
            if size[0] * size[1] > max {
                continue;
            }
            let o = t.buffer(&poison(4 * (words * N + 8)))?;
            let mut pass = Pass::new(false);
            pass.pipeline(p).imageblock(size[0], size[1]).buffer(o, 0, 0);
            pass.threads([64, 64, 1], [u64::from(size[0]), u64::from(size[1]), 1]);
            t.run(pass)?;
            expect(&format!("{name} {}x{}", size[0], size[1]), &t.words(o, words * N + 8)?, &imageblock_words(name, size))?;
            runs += 1;
        }
    }
    for name in ["c_ib_tg", "c_ib_tgs"] {
        let (p, (_, max, _)) = t.kernel(name, &[], 0)?;
        for size in [[8u32, 8], [16, 16], [32, 8]] {
            if size[0] * size[1] > max.min(256) {
                continue;
            }
            let o = t.buffer(&poison(4 * (N + 8)))?;
            let mut pass = Pass::new(false);
            pass.pipeline(p).imageblock(size[0], size[1]).buffer(o, 0, 0);
            if name == "c_ib_tg" {
                pass.tgmem(4 * size[0] * size[1], 0);
            }
            pass.threads([64, 64, 1], [u64::from(size[0]), u64::from(size[1]), 1]);
            t.run(pass)?;
            expect(&format!("{name} {}x{}", size[0], size[1]), &t.words(o, N + 8)?, &imageblock_tg_words(size))?;
            runs += 1;
        }
    }
    let (p, _) = t.kernel("c_ib4", &[], 0)?;
    let o = t.buffer(&poison(4 * (N + 8)))?;
    let mut pass = Pass::new(false);
    pass.pipeline(p).imageblock(64, 16).buffer(o, 0, 0).threads([64, 64, 1], [64, 16, 1]);
    if t.run(pass).is_ok() {
        return Err("a 64x16 imageblock was not refused".into());
    }
    expect("refused dispatch", &t.words(o, N + 8)?, &[])?;
    Ok(format!("{runs} dispatches of 2- to 32-byte samples, and beside threadgroup memory, exact; 64x16 refused"))
}

/// What `c_bw` leaves at texel `(x, y)` of a 64 by 64 texture of `pf` from `(w, h)` threadgroups:
/// `(x, y, lx + ly, 1)` with `(lx, ly)` the thread's local coordinates, as unorm bytes of n / 255
/// (`RGBA8`, `BGRA8`), their sRGB codes (`RGBA8_SRGB`) or halves (two words a texel).
fn block_write_texels(pf: u32, [w, h]: [u32; 2]) -> Vec<u32> {
    let f16 = |v: u32| u32::from(half(v as f32));
    let mut out = Vec::new();
    for y in 0..64u32 {
        for x in 0..64u32 {
            let l = x % w + y % h;
            match pf {
                RGBA8 => out.push(x | y << 8 | l << 16 | 255 << 24),
                RGBA8_SRGB => out.push(
                    u32::from(srgb_byte(x)) | u32::from(srgb_byte(y)) << 8 | u32::from(srgb_byte(l)) << 16 | 255 << 24,
                ),
                BGRA8 => out.push(l | y << 8 | x << 16 | 255 << 24),
                _ => out.extend([f16(x) | f16(y) << 16, f16(l) | f16(1) << 16]),
            }
        }
    }
    out
}

/// The 8-bit sRGB code of unorm value `k` / 255 (Metal's linear to sRGB conversion).
fn srgb_byte(k: u32) -> u8 {
    let v = f64::from(k) / 255.0;
    let s = if v <= 0.003_130_8 { 12.92 * v } else { 1.055 * v.powf(1.0 / 2.4) - 0.055 };
    (s * 255.0).round() as u8
}

/// Like `expect` for 8-bit texels, within one unit of each colour byte (a conversion's rounding)
/// and exact in alpha: a texel written without the sRGB encoding is far from its code.
fn expect_srgb(what: &str, got: &[u8], want: &[u8]) -> Res<()> {
    if got.len() != want.len() {
        return Err(format!("{what}: {} bytes, expected {}", got.len(), want.len()));
    }
    for (i, (g, w)) in got.iter().zip(want).enumerate() {
        if g.abs_diff(*w) > u8::from(i % 4 != 3) {
            return Err(format!("{what}[texel {}, byte {}]: got {g}, expected {w}", i / 4, i % 4));
        }
    }
    Ok(())
}

/// Block-slice stores (`c_bw`), as Core Animation's variable blur makes them: each threadgroup's
/// first thread writes its imageblock's field to the texture at the threadgroup's origin. With a
/// 32 by 32 imageblock, the block Borealis lays out: into a `ShaderRead | ShaderWrite |
/// RenderTarget` texture (CA's block-write surfaces as libsimshim carries them) and into one of
/// `ShaderRead | RenderTarget | BlockWritesOnly` (0x10005, CA's own usage), of 8-bit unorm (RGBA
/// and BGRA), 8-bit sRGB (each colour within a unit of its sRGB code, as Metal writes it) and half
/// formats; a plain write (`c_bw_plain`) into the sRGB texture too. A device with no storage
/// element for 8-bit sRGB refuses all three sRGB cases by name instead (`no storage element on
/// this device`), each texture kept; the three run alike, or the test fails. Refused by name, the
/// texture kept: a 16 by 16 and a 32 by 8 imageblock (a store writes the whole 32 by 32 block),
/// and a block store and a plain write into a `ShaderRead | RenderTarget` texture. Every case
/// runs; a failure lists each case that failed.
/// The imageblock sizes, besides 32 by 32, whose block-slice stores every native device lays out
/// a tile of the imageblock's own size for (`isim_create_compute_tile`: each side 8, 16 or 32):
/// exact. 16 by 32 is Core Animation's variable blur's.
const BLOCK_TILES: [[u32; 2]; 8] =
    [[32, 16], [16, 16], [16, 32], [32, 8], [8, 32], [16, 8], [8, 16], [8, 8]];
/// Imageblock sizes whose block-slice stores no native device lays out a tile for: refused by name.
const NO_BLOCK_TILES: [[u32; 2]; 2] = [[4, 4], [32, 4]];

fn block_writes(t: &mut Suite) -> Res<String> {
    let size = [64u64, 64, 1];
    let (p, (_, max, _)) = t.kernel("c_bw", &[], 0)?;
    if max < 1024 {
        return Err(format!("c_bw takes {max} threads a threadgroup, not 32 by 32"));
    }
    let (plain, _) = t.kernel("c_bw_plain", &[], 0)?;
    let mut failed = Vec::new();
    let mut runs = 0;
    // Each sRGB case: whether it ran (true) or was refused with its texture kept (false).
    let mut srgb = Vec::new();
    let formats = [(RGBA8, 4u64, 1.0f32 / 255.0), (BGRA8, 4, 1.0 / 255.0), (RGBA8_SRGB, 4, 1.0 / 255.0), (RGBA16F, 8, 1.0)];
    for (pf, texel, scale) in formats {
        let scale = t.buffer(&scale.to_le_bytes())?;
        for usage in [READ | WRITE | RENDER_TARGET, READ | RENDER_TARGET | BLOCK_WRITES_ONLY] {
            let what = format!("format {pf} usage {usage:#x} 32x32");
            let tex = t.texture(T2D, pf, size, 1, 1, usage)?;
            let before = poison((64 * 64 * texel / 4) as usize);
            t.replace(tex, size, 0, 0, texel, &before)?;
            let mut pass = Pass::new(false);
            pass.pipeline(p).imageblock(32, 32).texture(tex, 1).buffer(scale, 0, 0);
            pass.threads([64, 64, 1], [32, 32, 1]);
            let ran = t.run(pass);
            if pf == RGBA8_SRGB {
                srgb.push(ran.is_ok());
            }
            let checked = match ran {
                Ok(()) => {
                    let (got, want) = (t.get(tex, size, 0, 0, texel)?, block_write_texels(pf, [32, 32]));
                    match pf {
                        RGBA8_SRGB => expect_srgb(&what, &got, &u32s(&want)),
                        _ => expect(&what, &words(&got), &want),
                    }
                }
                Err(_) if pf == RGBA8_SRGB => {
                    expect(&format!("refused {what}"), &words(&t.get(tex, size, 0, 0, texel)?), &words(&before))
                }
                Err(e) => Err(format!("{what}: {e}")),
            };
            match checked {
                Ok(()) if pf == RGBA8_SRGB && !srgb[srgb.len() - 1] => {}
                Ok(()) => runs += 1,
                Err(e) => failed.push(e),
            }
        }
    }
    // A block-slice store of a smaller imageblock writes that imageblock's texels and no others:
    // each threadgroup of the imageblock's size stores its own slice, over a poisoned texture.
    let mut tiled = 0;
    for (pf, texel, scale) in formats.into_iter().filter(|&(pf, ..)| pf != RGBA8_SRGB) {
        let scale = t.buffer(&scale.to_le_bytes())?;
        for usage in [READ | WRITE | RENDER_TARGET, READ | RENDER_TARGET | BLOCK_WRITES_ONLY] {
            for [w, h] in BLOCK_TILES {
                let what = format!("format {pf} usage {usage:#x} {w}x{h}");
                let tex = t.texture(T2D, pf, size, 1, 1, usage)?;
                let before = poison((64 * 64 * texel / 4) as usize);
                t.replace(tex, size, 0, 0, texel, &before)?;
                let mut pass = Pass::new(false);
                pass.pipeline(p).imageblock(w, h).texture(tex, 1).buffer(scale, 0, 0);
                pass.threads([64, 64, 1], [u64::from(w), u64::from(h), 1]);
                let checked = match t.run(pass) {
                    Ok(()) => expect(&what, &words(&t.get(tex, size, 0, 0, texel)?), &block_write_texels(pf, [w, h])),
                    Err(e) => Err(format!("{what}: {e}")),
                };
                match checked {
                    Ok(()) => tiled += 1,
                    Err(e) => failed.push(e),
                }
            }
        }
    }
    let scale = t.buffer(&(1.0f32 / 255.0).to_le_bytes())?;
    let tex = t.texture(T2D, RGBA8_SRGB, size, 1, 1, READ | WRITE | RENDER_TARGET)?;
    let before = poison(64 * 64);
    t.replace(tex, size, 0, 0, 4, &before)?;
    let mut pass = Pass::new(false);
    pass.pipeline(plain).texture(tex, 1).buffer(scale, 0, 0).threads([64, 64, 1], [16, 16, 1]);
    let want: Vec<u8> = (0..64u32)
        .flat_map(|y| (0..64u32).flat_map(move |x| [srgb_byte(x), srgb_byte(y), 0, 255]))
        .collect();
    let ran = t.run(pass);
    srgb.push(ran.is_ok());
    let checked = match ran {
        Ok(()) => expect_srgb("plain write rgba8 sRGB", &t.get(tex, size, 0, 0, 4)?, &want),
        Err(_) => expect("refused plain write rgba8 sRGB", &words(&t.get(tex, size, 0, 0, 4)?), &words(&before)),
    };
    if let Err(e) = checked {
        failed.push(e);
    }
    // The device stores 8-bit sRGB or not: the three sRGB cases run alike.
    let srgb_stored = srgb.iter().all(|&ran| ran);
    if !srgb_stored && srgb.iter().any(|&ran| ran) {
        failed.push(format!(
            "the sRGB cases (two block stores, a plain write) did not run alike: ran {srgb:?}"
        ));
    }
    let refusals = NO_BLOCK_TILES
        .map(|[w, h]| (format!("block store with a {w}x{h} imageblock"), p, Some([w, h]), READ | WRITE | RENDER_TARGET))
        .into_iter()
        .chain([
            ("block store into ShaderRead | RenderTarget".to_string(), p, Some([32, 32]), READ | RENDER_TARGET),
            ("plain write into ShaderRead | RenderTarget".to_string(), plain, None, READ | RENDER_TARGET),
        ]);
    for (name, pipeline, block, usage) in refusals {
        let tex = t.texture(T2D, RGBA8, size, 1, 1, usage)?;
        let before = poison(64 * 64);
        t.replace(tex, size, 0, 0, 4, &before)?;
        let mut pass = Pass::new(false);
        pass.pipeline(pipeline).texture(tex, 1).buffer(scale, 0, 0);
        let group = match block {
            Some([w, h]) => {
                pass.imageblock(w, h);
                [w, h]
            }
            None => [16, 16],
        };
        pass.threads([64, 64, 1], [u64::from(group[0]), u64::from(group[1]), 1]);
        if t.run(pass).is_ok() {
            failed.push(format!("a {name} was not refused"));
        } else if let Err(e) = expect(&format!("refused {name}"), &words(&t.get(tex, size, 0, 0, 4)?), &words(&before)) {
            failed.push(e);
        }
    }
    if !failed.is_empty() {
        return Err(failed.join("; "));
    }
    let (stored, refused) = if srgb_stored {
        (" and rgba8 sRGB (each code within a unit), a plain sRGB write", "")
    } else {
        ("", " rgba8 sRGB storage (2 block stores and a plain write: no storage element on this device),")
    };
    let sizes = |list: &[[u32; 2]]| list.iter().map(|[w, h]| format!("{w}x{h}")).collect::<Vec<_>>().join(", ");
    Ok(format!(
        "{runs} 32x32 block stores into ShaderWrite and BlockWritesOnly render targets of rgba8, bgra8, rgba16f (exact)\
         {stored}; {tiled} more at {} imageblocks (exact); refused by name:{refused} {} imageblocks, a block store and \
         a plain write into ShaderRead | RenderTarget",
        sizes(&BLOCK_TILES),
        sizes(&NO_BLOCK_TILES),
    ))
}

pub(super) fn run(device: &Device, dir: &std::path::Path) -> Res<()> {
    if !cfg!(feature = "native-agx") {
        return Err("the compute suite requires native-agx".into());
    }
    let lib = std::fs::read(dir.join("compute.metallib")).map_err(err("compute.metallib"))?;
    let (tx, rx) = std::sync::mpsc::channel();
    let s = State::new(
        device.clone(),
        Arc::new(move |op, _, payload| {
            if op == EV_CB_DONE {
                let _ = tx.send(payload);
            }
        }),
    )?;
    let mut t = Suite { s, done: rx, next: 1000, lib: 100, queue: 101 };
    t.ok(LIB_NEW, Wr::default().u64(100).u64(lib.len() as u64).bytes(&lib), "LIB_NEW")?;
    t.s.handle(QUEUE_NEW, &Wr::default().u64(101).0, None);
    // A version 1 HELLO changes nothing for the suite: what metalhostd learns of a native mtlvk.
    let hello = t.s.handle(HELLO, &Wr::default().u32(1).u32(0).0, None).ok_or("HELLO: no reply")?;
    let mut r = Rd::new(&hello);
    r.bytes(28);
    let nl = r.u32();
    r.bytes(nl as usize);
    let features = r.u32();
    if r.short || features & FEATURE_NATIVE_AGX == 0 {
        return Err(format!("HELLO offers features {features:#x}, without FEATURE_NATIVE_AGX"));
    }
    println!("compute hello: PASS (features {features:#x}: native AGX, so metalhostd answers 16-byte alignments)");
    let only = std::env::var("MTLVK_TEST_COMPUTE_ONLY").ok();
    // Named tests that are reported as skipped, for a refusal a chip is known to make.
    let skip = std::env::var("MTLVK_TEST_COMPUTE_SKIP").ok();
    let skipped = |name: &str| {
        let hit = skip.as_deref().is_some_and(|s| s.split(',').any(|n| n == name));
        if hit {
            println!("compute {name}: SKIP (MTLVK_TEST_COMPUTE_SKIP)");
        }
        hit
    };
    let tests: [(&str, Test); 30] = [
        ("arith", arith),
        ("atomics", atomics),
        ("reduce", reduce),
        ("occupancy", occupancy),
        ("simd", simd),
        ("matrix", matrix),
        ("textures2d", textures2d),
        ("sample", sample),
        ("texture_types", texture_types),
        ("texture_atomics", texture_atomics),
        ("texture_atomic_views", texture_atomic_views),
        ("texture_atomic_layers", texture_atomic_layers),
        ("texture_buffers", texture_buffers),
        ("texture_heap", texture_heap),
        ("grids", grids),
        ("many", many),
        ("constants", constants),
        ("stack", stack),
        ("uniforms", uniforms),
        ("barriers", barriers),
        ("unbound_store", unbound_store),
        ("unbound_chase", unbound_chase),
        ("disjoint_buffers", disjoint_buffers),
        ("calls", calls),
        ("games", games),
        ("stage_in", stage_in),
        ("stage_in_dynamic", stage_in_dynamic),
        ("stage_in_indirect", stage_in_indirect),
        ("imageblock", imageblock),
        ("block_writes", block_writes),
    ];
    let mut failed = Vec::new();
    let mut ran = 0;
    for (name, test) in tests {
        if only.as_deref().is_some_and(|o| !o.split(',').any(|n| n == name)) || skipped(name) {
            continue;
        }
        ran += 1;
        match test(&mut t) {
            Ok(detail) => println!("compute {name}: PASS ({detail})"),
            Err(e) => {
                println!("compute {name}: FAIL: {e}");
                failed.push(name);
            }
        }
        if crate::hang::is_lost() {
            return Err(format!("device lost after {name}"));
        }
    }
    // Kernels of other libraries beside the suite's: its dynamic library test's
    // (compute_dylib.metal) and kernels captured from iOS apps (private inputs).
    let apps: [(&str, &str, AppTest); 4] = [
        ("dylib", "compute_dylib.metallib", dylib),
        ("core_image_416", "416-compute.metallib", core_image),
        ("core_animation_436", "436-compute.metallib", core_animation),
        ("siri_blur_lod", "7b-compute.metallib", siri_blur_lod),
    ];
    for (name, file, test) in apps {
        if only.as_deref().is_some_and(|o| !o.split(',').any(|n| n == name)) || skipped(name) {
            continue;
        }
        if !dir.join(file).exists() {
            println!("compute {name}: SKIP (no {file})");
            continue;
        }
        ran += 1;
        match test(&mut t, dir) {
            Ok(detail) => println!("compute {name}: PASS ({detail})"),
            Err(e) => {
                println!("compute {name}: FAIL: {e}");
                failed.push(name);
            }
        }
        if crate::hang::is_lost() {
            return Err(format!("device lost after {name}"));
        }
    }
    let metrics = device.counters().metrics();
    if metrics.translations != 0 || metrics.translations_loaded != 0 {
        return Err("the compute suite used a translated shader".into());
    }
    if !failed.is_empty() {
        return Err(format!("{} of {ran} compute tests failed: {failed:?}", failed.len()));
    }
    println!("compute suite: {ran}/{ran} tests passed, exact");
    Ok(())
}

/// A suite pipeline that the native driver refuses writes the same line as an app's CPS_NEW, so a
/// count of `NATIVE REFUSAL` lines counts it. The case fails with the error.
fn refused(id: u64, name: &str, e: String) -> String {
    if cfg!(feature = "native-agx") {
        eprintln!("mtlvk: NATIVE REFUSAL: native AGX required, CPS_NEW {id:#x} {name} failed: {e}");
    }
    format!("pipeline {name}: {e}")
}
