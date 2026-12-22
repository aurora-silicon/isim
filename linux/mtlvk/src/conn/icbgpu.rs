//! Indirect command buffers encoded on the GPU by Apple-compiled kernels (`command_buffer`, `render_command`,
//! `compute_command`).
//!
//! Apple's compiler resolves a `command_buffer` or `*_pipeline_state` ID through driver slot 49: a table whose
//! words 0 and 1 are the bases of the ICB and pipeline object tables, indexed by the 64-bit resource ID. An ICB
//! object is a header H of (offset, stride) u32 pairs and a few scalars; the kernel writes each command's state at
//! `H + offset + index * stride`, with only the header-field offsets and the within-element byte offsets fixed by
//! the compiler (tests/metal/native/icb_layout.md). The values in H and the contents of a pipeline object are the
//! driver's, so here mtlvk chooses them: every field gets its own array in one host-visible buffer per ICB, and a
//! pipeline object is a block of zeros whose address names the pipeline (`set_*_pipeline_state` stores that
//! address in the command: compute `[0x48]`, render `[0x15c]`).
//!
//! Execution reads the commands back. Before an encoder that executes such a buffer (and before a blit that resets
//! or copies one) the command buffer so far is committed and waited for; the execution then decodes each command
//! of the range from the buffer's memory (pipeline, buffer bindings, threadgroup memory lengths, barrier, the
//! dispatch's CDM grid and the draw's VDM Index List) into the same `Cmd` a CPU encoding makes, and replays it
//! through the encoder (icb.rs). Apple's kernels and the replayed pipelines all run natively.
//!
//! Refused: the kernel calls this decoder does not read back exactly (`ALLOWED` lists the ones it does: indexed
//! draws, render `reset()`, render state, mesh and patch calls are refused at pipeline creation), CPU encoding
//! into a GPU-encoded buffer, a draw word this decoder does not know, and an address that is no buffer.
//!
//! The plain build runs translated kernels, which write metal2vulkan's records instead (icbm2v.rs): there a
//! buffer's memory holds those, its resource ID is their address, and no table is kept. Commit, wait and
//! execution are the same; each execution's read-back prints one line, its commands and the wait before it.
use super::icb::*;
use super::icbm2v::Records;
use super::*;
use std::collections::{BTreeMap, HashSet};
use std::sync::atomic::{AtomicU64, Ordering};

// Requests: ICB_GPU (26) and PSO_RID (27), proto.rs.

const TABLE_ENTRIES: u64 = 4096;
const TABLE_HEAD: u64 = 0x100;
const OBJECT_BYTES: u64 = 0x200;
/// The most commands a GPU-encoded buffer holds here (field offsets are u32 from H).
const MAX_GPU_COMMANDS: u32 = 1 << 16;
const HEADER_BYTES: u32 = 0x200;

/// Header field offset and element bytes of each (offset, stride) field Apple's kernels use
/// (icb_layout.md sections 3 and 4; g17s render also reads 0x134 and 0x13c).
const COMPUTE_FIELDS: &[(u32, u32)] = &[
    (0x18, 0x40),  // CDM chunk: barrier word, launch header, grid (threads), threadgroup size
    (0x20, 0x100), // kernel buffer addresses, 8 bytes per slot
    (0x28, 0x140), // launch state (PSO copy, local memory offsets at +0x88..+0x110)
    (0x30, 0x20),  // PSO words 0x58..0x70
    (0x38, 0x40),  // PSO bytes 0..9 at [0x10], local memory packing at +0..+8
    (0x40, 0x100), // threadgroup memory lengths, 4 bytes per index; PSO words at +0x90/+0x94
    (0x48, 0x10),  // the pipeline object's address
    (0x50, 0x20),  // dispatch sysvals: threadgroups (or threads) xyz, threads per threadgroup (or 1) xyz
    (0x58, 0x10),  // dispatch flag byte
    (0x60, 0x80),  // per-slot attribute strides (written only with header bit 3)
];
const RENDER_FIELDS: &[(u32, u32)] = &[
    (0x18, 0x100),
    (0x58, 0x100),
    (0x7c, 0x80), // VDM chunk; sections at [0x6c] [0x70] [0x74] [0x78] below
    (0x84, 0x80),
    (0x8c, 0x100),
    (0x94, 0x100), // fragment buffer addresses
    (0x9c, 0x100),
    (0xa4, 0x100), // vertex buffer addresses
    (0xac, 0x100),
    (0xb4, 0x100),
    (0xbc, 0x100),
    (0xc4, 0x100),
    (0xcc, 0x40),
    (0xdc, 0x100),
    (0xec, 0x40),
    (0xf4, 0x40),
    (0xfc, 0x40),
    (0x104, 0x40),
    (0x10c, 0x20), // draw sysvals: start or base vertex, 0, base instance, 0
    (0x114, 0x40),
    (0x134, 0x80),
    (0x13c, 0x80),
    (0x144, 0x80),
    (0x14c, 0x40),
    (0x15c, 0x10), // the pipeline object's address
    (0x16c, 0x80),
    (0x174, 0x80),
];
/// Byte offsets of the VDM chunk's sections: [0x6c] state words, [0x70] VDM state update (padding before the
/// Index List), [0x74] the Index List, [0x78] the end of the padding after it. [0x68] is read only by
/// set_render_pipeline_state.
const CHUNK_SECTIONS: [(u32, u32); 5] = [(0x68, 0x50), (0x6c, 0x00), (0x70, 0x10), (0x74, 0x20), (0x78, 0x40)];
const INDEX_LIST: u32 = 0x20;
/// The scalar [0x10] of a compute header: where in the [0x38] element the PSO bytes go.
const COMPUTE_PSO_BYTES: u32 = 0x20;
/// VDM Barrier, no flags: what a GPU-side render `reset()` writes at the chunk's start.
const VDM_BARRIER: u32 = 0x2000_0000;
/// CDM Barrier, no flags: clear_barrier (and reset); set_barrier writes a chip's flags on top.
const CDM_BARRIER: u32 = 0x6000_0000;

/// The intrinsics whose effect the decoder reads back exactly. `air.<name>[.<overload>]`.
const ALLOWED: [&str; 12] = [
    "draw_primitives_render_command",
    "set_vertex_buffer_render_command",
    "set_fragment_buffer_render_command",
    "set_pipeline_state_render_command",
    "set_kernel_buffer_compute_command",
    "concurrent_dispatch_threadgroups_compute_command",
    "concurrent_dispatch_threads_compute_command",
    "set_pipeline_state_compute_command",
    "set_barrier_compute_command",
    "clear_barrier_compute_command",
    "reset_compute_command",
    "set_threadgroup_memory_length_compute_command",
];

/// The `air.*_render_command` / `air.*_compute_command` intrinsics `bitcode` names, in order, without overloads.
pub(super) fn encoding_calls(bitcode: &[u8]) -> Vec<&str> {
    let mut out = Vec::new();
    let mut at = 0;
    while let Some(i) = bitcode[at..].windows(4).position(|w| w == b"air.") {
        let start = at + i + 4;
        let end = start
            + bitcode[start..].iter().take_while(|&&c| c.is_ascii_lowercase() || c.is_ascii_digit() || c == b'_').count();
        let name = std::str::from_utf8(&bitcode[start..end]).unwrap_or("");
        if name.ends_with("_render_command") || name.ends_with("_compute_command") {
            out.push(name);
        }
        at = end.max(start);
    }
    out
}

/// The first `air.*_render_command` / `air.*_compute_command` intrinsic in `bitcode` that a GPU encoding may not
/// use here (with a reason), or None.
pub(super) fn unsupported_encoding(bitcode: &[u8]) -> Option<String> {
    let name = encoding_calls(bitcode).into_iter().find(|n| !ALLOWED.contains(n))?;
    let why = match name {
        "draw_indexed_primitives_render_command" => "indexed draws (the Index List word order is unverified)",
        "reset_render_command" => "a render command reset on the GPU (it leaves the Index List in place)",
        _ => "a command call the read-back does not decode",
    };
    Some(format!("air.{name}: {why}"))
}

/// The process's read-backs of GPU-encoded commands: executions, commands decoded, and nanoseconds waited for the
/// work before them (printed at exit, `readback_total`).
static READBACKS: AtomicU64 = AtomicU64::new(0);
static READBACK_COMMANDS: AtomicU64 = AtomicU64::new(0);
static READBACK_WAIT_NS: AtomicU64 = AtomicU64::new(0);

/// The process's read-back total, if any execution read GPU-encoded commands back.
pub(super) fn readback_total() -> Option<String> {
    let n = READBACKS.load(Ordering::Relaxed);
    (n > 0).then(|| {
        format!(
            "mtlvk: icb readback total: {n} executions, {} commands decoded, wait {:.3} ms",
            READBACK_COMMANDS.load(Ordering::Relaxed),
            READBACK_WAIT_NS.load(Ordering::Relaxed) as f64 / 1e6
        )
    })
}

/// The process's object table (Apple's driver slot 49): ICB and pipeline tables, by resource ID.
struct Table {
    buf: Buffer,
    icbs: HashSet<u64>,
    psos: HashSet<u64>,
}

// SAFETY: the table's buffer is only reached through the mutex.
unsafe impl Send for Table {}

static TABLE: Mutex<Option<Table>> = Mutex::new(None);

fn table(device: &Device) -> Res<std::sync::MutexGuard<'static, Option<Table>>> {
    let mut t = TABLE.lock().unwrap_or_else(|e| e.into_inner());
    if t.is_none() {
        let len = TABLE_HEAD + 2 * 8 * TABLE_ENTRIES;
        let buf = own_buffer(device, len)?;
        let base = buf.gpu_address();
        let mem = words(&buf)?;
        mem.fill(0);
        put64(mem, 0, base + TABLE_HEAD);
        put64(mem, 8, base + TABLE_HEAD + 8 * TABLE_ENTRIES);
        metal2vulkan_runtime::set_icb_table(base);
        *t = Some(Table { buf, icbs: HashSet::new(), psos: HashSet::new() });
    }
    Ok(t)
}

/// Registers `address` in the ICB (`pso` false) or pipeline table: its resource ID, the lowest free one (the table
/// is the process's, shared by every connection).
fn register(device: &Device, pso: bool, address: u64) -> Res<u64> {
    let mut g = table(device)?;
    let t = g.as_mut().unwrap();
    let used = if pso { &mut t.psos } else { &mut t.icbs };
    let rid = (1..TABLE_ENTRIES)
        .find(|r| !used.contains(r))
        .ok_or_else(|| format!("more than {} GPU-encodable {}", TABLE_ENTRIES - 1, if pso { "pipelines" } else { "ICBs" }))?;
    used.insert(rid);
    let at = TABLE_HEAD + if pso { 8 * TABLE_ENTRIES } else { 0 } + 8 * rid;
    put64(words(&t.buf)?, at as usize, address);
    Ok(rid)
}

fn unregister(pso: bool, rid: u64) {
    let mut g = TABLE.lock().unwrap_or_else(|e| e.into_inner());
    if let Some(t) = g.as_mut() {
        let used = if pso { &mut t.psos } else { &mut t.icbs };
        if used.remove(&rid) {
            let at = TABLE_HEAD + if pso { 8 * TABLE_ENTRIES } else { 0 } + 8 * rid;
            if let Ok(mem) = words(&t.buf) {
                put64(mem, at as usize, 0);
            }
        }
    }
}

/// The buffer's bytes (shared memory: the GPU's view, coherent once its work completed).
///
/// A mutable slice from a shared reference, so a caller keeps at most one slice of a buffer alive: the table's under
/// `TABLE`'s lock, a buffer's it just made, a GPU-encoded buffer's for one call (`Gpu::copy_from` takes one when it
/// copies within a buffer).
#[allow(clippy::mut_from_ref)]
fn words(buf: &Buffer) -> Res<&mut [u8]> {
    let p = buf.contents().ok_or("indirect command buffer memory is not host visible")?;
    // SAFETY: the buffer's own mapping, of its length; GPU access is ordered by the flushes around executions.
    Ok(unsafe { std::slice::from_raw_parts_mut(p.as_ptr(), buf.length() as usize) })
}

/// Moves commands `from` to `to` within one buffer's memory `mem`, laid out by `fields` (`Gpu::fields`): each field's
/// elements as one run, as memmove does, so however the ranges overlap the destination ends with what `from` held.
fn move_commands(mem: &mut [u8], fields: &BTreeMap<u32, (u32, u32)>, from: std::ops::Range<u32>, to: u32) {
    for &(base, size) in fields.values() {
        let (base, size) = (base as usize, size as usize);
        mem.copy_within(base + from.start as usize * size..base + from.end as usize * size, base + to as usize * size);
    }
}

fn put32(mem: &mut [u8], at: usize, v: u32) {
    mem[at..at + 4].copy_from_slice(&v.to_le_bytes());
}

fn put64(mem: &mut [u8], at: usize, v: u64) {
    mem[at..at + 8].copy_from_slice(&v.to_le_bytes());
}

fn get32(mem: &[u8], at: usize) -> u32 {
    u32::from_le_bytes(mem[at..at + 4].try_into().unwrap())
}

fn get64(mem: &[u8], at: usize) -> u64 {
    u64::from_le_bytes(mem[at..at + 8].try_into().unwrap())
}

/// The memory of a GPU-encoded buffer.
pub(super) struct Gpu {
    pub rid: u64,
    buf: Buffer,
    form: Form,
    count: u32,
}

/// What a GPU-encoded buffer's memory holds.
enum Form {
    /// Apple's layout (the native build): its header H at offset 0 and one array per field, by header field ->
    /// (array offset from H, element bytes). The buffer is in the object table under `rid`.
    Apple(BTreeMap<u32, (u32, u32)>),
    /// metal2vulkan's records (the plain build), at `rid`.
    Records(Records),
}

impl Drop for Gpu {
    fn drop(&mut self) {
        if let Form::Apple(_) = self.form {
            unregister(false, self.rid);
        }
    }
}

fn check_count(count: u32) -> Res<()> {
    if count == 0 || count > MAX_GPU_COMMANDS {
        return Err(format!("GPU-encoded indirect command buffer of {count} commands (1..{MAX_GPU_COMMANDS} here)"));
    }
    Ok(())
}

/// The header and field arrays of a buffer of `count` commands: (header words, fields, total bytes).
pub(super) fn layout(render: bool, count: u32) -> Res<(Vec<(u32, u32)>, BTreeMap<u32, (u32, u32)>, u64)> {
    check_count(count)?;
    let list = if render { RENDER_FIELDS } else { COMPUTE_FIELDS };
    let mut at = HEADER_BYTES as u64;
    let mut header = vec![(0u32, 0u32)];
    let mut fields = BTreeMap::new();
    for &(hdr, size) in list {
        fields.insert(hdr, (at as u32, size));
        header.push((hdr, at as u32));
        header.push((hdr + 4, size));
        at += size as u64 * count as u64;
    }
    if render {
        header.extend(CHUNK_SECTIONS);
        header.push((0x48, 0));
    } else {
        header.push((0x10, COMPUTE_PSO_BYTES));
    }
    Ok((header, fields, at))
}

impl Gpu {
    /// A buffer of `desc`'s commands, encodable on the GPU: Apple's layout on the native build, metal2vulkan's
    /// records on the plain one.
    fn new(device: &Device, desc: &Desc) -> Res<Gpu> {
        let count = desc.count;
        if !cfg!(feature = "native-agx") {
            check_count(count)?;
            let records = Records::of(desc)?;
            let buf = own_buffer(device, records.bytes(count))?;
            let rid = buf.gpu_address();
            records.initialize(words(&buf)?, rid, count)?;
            return Ok(Gpu { rid, buf, form: Form::Records(records), count });
        }
        let (header, fields, len) = layout(desc.render(), count)?;
        let buf = own_buffer(device, len)?;
        let mem = words(&buf)?;
        mem.fill(0);
        for (at, v) in header {
            put32(mem, at as usize, v);
        }
        let rid = register(device, false, buf.gpu_address())?;
        Ok(Gpu { rid, buf, form: Form::Apple(fields), count })
    }

    /// Apple's layout's fields (none for metal2vulkan's records).
    fn fields(&self) -> &BTreeMap<u32, (u32, u32)> {
        static NONE: BTreeMap<u32, (u32, u32)> = BTreeMap::new();
        match &self.form {
            Form::Apple(fields) => fields,
            Form::Records(_) => &NONE,
        }
    }

    fn at(&self, field: u32, index: u32, offset: u32) -> usize {
        let (base, size) = self.fields()[&field];
        debug_assert!(offset < size);
        base as usize + index as usize * size as usize + offset as usize
    }

    /// Resets commands `range`: no pipeline, bindings, dispatch or draw.
    pub(super) fn reset(&self, range: std::ops::Range<u32>) -> Res<()> {
        let mem = words(&self.buf)?;
        if let Form::Records(r) = &self.form {
            return r.reset(mem, self.rid, self.count, range);
        }
        for (&f, &(_, size)) in self.fields() {
            for i in range.clone() {
                let at = self.at(f, i, 0);
                mem[at..at + size as usize].fill(0);
            }
        }
        Ok(())
    }

    fn copy_from(&self, src: &Gpu, from: std::ops::Range<u32>, to: u32) -> Res<()> {
        if let Form::Records(r) = &self.form {
            // read out first: the source may be this buffer
            let bytes = r.read(words(&src.buf)?, from);
            r.write(words(&self.buf)?, self.rid, self.count, to, &bytes, (src.rid, src.count));
            return Ok(());
        }
        if std::ptr::eq(src, self) {
            // One slice of the buffer: a second over the same memory would alias it.
            move_commands(words(&self.buf)?, self.fields(), from, to);
            return Ok(());
        }
        let (s, d) = (words(&src.buf)?, words(&self.buf)?);
        for (&f, &(_, size)) in self.fields() {
            for (k, i) in from.clone().enumerate() {
                let (a, b) = (src.at(f, i, 0), self.at(f, to + k as u32, 0));
                d[b..b + size as usize].copy_from_slice(&s[a..a + size as usize]);
            }
        }
        Ok(())
    }
}

/// Metal's MTLPrimitiveType of an AGX VDM primitive.
fn primitive(agx: u32) -> Option<u32> {
    Some(match agx {
        0 => 0, // point
        1 => 1, // line
        3 => 2, // line strip
        6 => 3, // triangle
        9 => 4, // triangle strip
        _ => return None,
    })
}

impl State {
    /// ICB_GPU: the buffer's gpuResourceID.
    pub(super) fn icb_gpu(&mut self, r: &mut Rd) -> Res<u64> {
        let id = r.u64();
        if r.short {
            return Err("truncated ICB_GPU".into());
        }
        let device = self.device.clone();
        let icb = self.icbs.get_mut(&id).ok_or_else(|| format!("no indirect command buffer {id:#x}"))?;
        if let Some(g) = &icb.gpu {
            return Ok(g.rid);
        }
        if !icb.cmds.is_empty() {
            return Err(format!("ICB {id:#x} has CPU-encoded commands: mixing CPU and GPU encoding is not implemented"));
        }
        let g = Gpu::new(&device, &icb.desc)?;
        let rid = g.rid;
        icb.gpu = Some(g);
        if self.log {
            eprintln!("mtlvk: indirect command buffer {id:#x} is encoded on the GPU, resource ID {rid}");
        }
        Ok(rid)
    }

    /// PSO_RID: the pipeline's gpuResourceID.
    pub(super) fn pso_rid(&mut self, r: &mut Rd) -> Res<u64> {
        let (id, kind) = (r.u64(), r.u32());
        if r.short || kind > 1 {
            return Err("truncated or invalid PSO_RID".into());
        }
        let render = kind == 1;
        let known = if render { self.rps(id).map(|_| ()) } else { self.pso(id).map(|_| ()) };
        known?;
        if !cfg!(feature = "native-agx") {
            // The translation's set_pipeline_state stores the word the kernel reads (metal2vulkan
            // lower/access/icb.rs): the pipeline's own ID here, which the read-back maps back.
            self.icb_pso_va.insert(id, (render, id));
            return Ok(id);
        }
        if let Some(&(rid, _)) = self.icb_psos.get(&id) {
            return Ok(rid);
        }
        let obj = own_buffer(&self.device, OBJECT_BYTES)?;
        words(&obj)?.fill(0);
        let va = obj.gpu_address();
        let rid = register(&self.device, true, va)?;
        self.icb_psos.insert(id, (rid, obj));
        self.icb_pso_va.insert(va, (render, id));
        Ok(rid)
    }

    /// OBJ_DEL of a pipeline with a resource ID.
    pub(super) fn icb_forget(&mut self, id: u64) {
        if let Some((rid, obj)) = self.icb_psos.remove(&id) {
            self.icb_pso_va.remove(&obj.gpu_address());
            unregister(true, rid);
        } else if !cfg!(feature = "native-agx") {
            self.icb_pso_va.remove(&id);
        }
    }

    /// The buffer and offset `address` lies in.
    fn icb_buffer_at(&self, address: u64) -> Res<(u64, u64)> {
        for (&id, o) in &self.objs {
            if let Obj::Buf(b) = o {
                let base = b.gpu_address();
                if address >= base && address - base < b.length().max(1) {
                    return Ok((id, address - base));
                }
            }
        }
        Err(format!("address {address:#x} is in no buffer"))
    }

    fn icb_pipeline(&self, va: u64, render: bool) -> Res<u64> {
        match self.icb_pso_va.get(&va) {
            Some(&(r, id)) if r == render => Ok(id),
            Some(_) => Err(format!("pipeline object {va:#x} of the other encoder kind")),
            None => Err(format!("{va:#x} is no pipeline object")),
        }
    }

    /// The commands `range` of GPU-encoded buffer `id`, read back from its memory, with one line saying so: the
    /// commands decoded and the wait for the work before them (`icb_flush`, since the last read-back).
    pub(super) fn icb_decode(&self, id: u64, icb: &Icb, range: std::ops::Range<u32>) -> Res<BTreeMap<u32, Cmd>> {
        let wait = self.icb_wait_ns.replace(0);
        let n = range.len() as u64;
        let out = self.icb_decode_range(icb, range);
        READBACKS.fetch_add(1, Ordering::Relaxed);
        READBACK_COMMANDS.fetch_add(n, Ordering::Relaxed);
        READBACK_WAIT_NS.fetch_add(wait, Ordering::Relaxed);
        eprintln!(
            "mtlvk: icb readback {id:#x}: {n} commands decoded{}, wait {:.3} ms",
            if out.is_err() { " (refused)" } else { "" },
            wait as f64 / 1e6
        );
        out
    }

    fn icb_decode_range(&self, icb: &Icb, range: std::ops::Range<u32>) -> Res<BTreeMap<u32, Cmd>> {
        let g = icb.gpu.as_ref().unwrap();
        let d = icb.desc;
        if let Form::Records(records) = &g.form {
            let out = records.decode(words(&g.buf)?, g.rid, &d, range, &|t| self.icb_pipeline(t, false), &|a| {
                self.icb_buffer_at(a)
            })?;
            if self.log {
                for (i, cmd) in &out {
                    eprintln!("mtlvk:   GPU-encoded command {i}: {cmd:?}");
                }
            }
            return Ok(out);
        }
        let render = d.render();
        let mem = words(&g.buf)?;
        let r32 = |f: u32, i: u32, o: u32| get32(mem, g.at(f, i, o));
        let r64 = |f: u32, i: u32, o: u32| get64(mem, g.at(f, i, o));
        let mut out = BTreeMap::new();
        debug_assert!(range.end <= g.count);
        for i in range {
            let mut cmd = Cmd::default();
            let r = (|| -> Res<()> {
                let p = r64(if render { 0x15c } else { 0x48 }, i, 0);
                if p != 0 {
                    if d.inherits(INHERIT_PIPELINE) {
                        return Err("sets a pipeline state but the buffer inherits it (inheritPipelineState)".into());
                    }
                    cmd.pipeline = Some(self.icb_pipeline(p, render)?);
                }
                let stages: &[(u32, u32, u32)] =
                    if render { &[(0, 0xa4, d.max_vertex), (1, 0x94, d.max_fragment)] } else { &[(2, 0x20, d.max_kernel)] };
                for &(stage, f, max) in stages {
                    for k in 0..max {
                        let va = r64(f, i, 8 * k);
                        if va == 0 {
                            continue;
                        }
                        if d.inherits(INHERIT_BUFFERS) {
                            return Err("sets a buffer but the buffer inherits them (inheritBuffers)".into());
                        }
                        cmd.buffers.insert((stage, k), self.icb_buffer_at(va)?);
                    }
                }
                if render {
                    let (w0, h) = (r32(0x7c, i, 0), r32(0x7c, i, INDEX_LIST));
                    if h >> 29 != 3 || w0 == VDM_BARRIER {
                        return Ok(());
                    }
                    let p = primitive((h >> 8) & 0xff).ok_or_else(|| format!("Index List {h:#x}: primitive"))?;
                    // Count, instances and start present; no index buffer, Unk 1 or indirect words.
                    if h & (0x7 << 22) != 0x7 << 22 || h & (1 << 21 | 1 << 20 | 1 << 25 | 1 << 26 | 1 << 16) != 0 {
                        return Err(format!("Index List {h:#x} is not a direct non-indexed draw"));
                    }
                    if d.types & T_DRAW == 0 {
                        return Err(format!("draw of a type the buffer's commandTypes {:#x} leave out", d.types));
                    }
                    let (count, inst, start) =
                        (r32(0x7c, i, INDEX_LIST + 4), r32(0x7c, i, INDEX_LIST + 8), r32(0x7c, i, INDEX_LIST + 12));
                    let base = r32(0x10c, i, 8);
                    let mut w = Wr::default();
                    w.u32(p).u32(start).u32(count).u32(inst).u32(base);
                    cmd.work = Some((C_RE_DRAW, w.0));
                } else {
                    for k in 0..MAX_BINDS.min(d.max_tgmem) {
                        let len = r32(0x40, i, 4 * k);
                        if len != 0 {
                            cmd.tgmem.insert(k, len);
                        }
                    }
                    let w0 = r32(0x18, i, 0);
                    cmd.barrier = w0 != 0 && w0 != CDM_BARRIER;
                    let grid = [r32(0x18, i, 0x14), r32(0x18, i, 0x18), r32(0x18, i, 0x1c)];
                    let local = [r32(0x18, i, 0x20), r32(0x18, i, 0x24), r32(0x18, i, 0x28)];
                    if local.contains(&0) {
                        return Ok(());
                    }
                    let a = [r32(0x50, i, 0), r32(0x50, i, 4), r32(0x50, i, 8)];
                    let b = [r32(0x50, i, 12), r32(0x50, i, 16), r32(0x50, i, 20)];
                    // dispatch_threads stores (threads, 1): the grid is the thread count, any size per group.
                    // dispatch_threadgroups stores (groups, threads per group), the CDM grid their product.
                    let threads = b == [1, 1, 1] && grid == a && (local != [1, 1, 1] || d.types & T_DISPATCH == 0);
                    let (k, g3, l3) = if threads {
                        (0, grid, local)
                    } else {
                        if b != local || (0..3).any(|j| a[j] as u64 * b[j] as u64 != grid[j] as u64) {
                            return Err(format!("dispatch words grid {grid:?} local {local:?} sysvals {a:?} {b:?}"));
                        }
                        (1, a, b)
                    };
                    let ty = if k == 0 { T_DISPATCH_THREADS } else { T_DISPATCH };
                    if d.types & ty == 0 {
                        return Err(format!("dispatch of a type the buffer's commandTypes {:#x} leave out", d.types));
                    }
                    let mut w = Wr::default();
                    w.u32(k).u32(0);
                    for v in g3.iter().chain(&l3) {
                        w.u64(*v as u64);
                    }
                    cmd.work = Some((C_CS_DISPATCH, w.0));
                }
                Ok(())
            })();
            if let Err(e) = r {
                cmd.refused = Some(e);
            }
            if self.log {
                // the raw words too: the chunk (VDM or CDM) and the draw / dispatch sysvals
                let (chunk, sys) = if render { (0x7c, 0x10c) } else { (0x18, 0x50) };
                let dump = |f: u32, n: u32| (0..n).map(|k| format!("{:08x}", r32(f, i, 4 * k))).collect::<Vec<_>>().join(" ");
                eprintln!("mtlvk:   GPU-encoded command {i}: {cmd:?}");
                eprintln!("mtlvk:     chunk [{}] sysvals [{}]", dump(chunk, if render { 32 } else { 12 }), dump(sys, if render { 4 } else { 6 }));
            }
            if cmd.work.is_some() || cmd.refused.is_some() {
                out.insert(i, cmd);
            }
        }
        Ok(out)
    }

    /// Whether `id` is a GPU-encoded indirect command buffer.
    fn icb_on_gpu(&self, id: u64) -> bool {
        self.icbs.get(&id).is_some_and(|b| b.gpu.is_some())
    }

    /// The commands of a command buffer (`count` records in `body`) before which the work so far must complete:
    /// an encoder that executes a GPU-encoded buffer, and a blit that resets or copies one.
    pub(super) fn icb_flush_points(&self, body: &[u8], count: u32) -> HashSet<u32> {
        let mut out = HashSet::new();
        if !self.icbs.values().any(|b| b.gpu.is_some()) {
            return out;
        }
        let mut r = Rd::new(body);
        let mut begin = None;
        for n in 0..count {
            let (kind, size) = (r.u32(), r.u32());
            let mut c = Rd::new(r.bytes(size as usize));
            if r.short {
                break;
            }
            match kind {
                C_CS_BEGIN | C_RENDER_PASS | C_RENDER_PASS_TILE => begin = Some(n),
                C_CS_EXECUTE_ICB | C_RE_EXECUTE_ICB if self.icb_on_gpu(c.u64()) => {
                    out.insert(begin.unwrap_or(n));
                }
                C_ICB_BLIT_RESET if self.icb_on_gpu(c.u64()) => {
                    out.insert(n);
                }
                C_ICB_BLIT_COPY => {
                    let src = c.u64();
                    let (_, _) = (c.u64(), c.u64());
                    if self.icb_on_gpu(src) || self.icb_on_gpu(c.u64()) {
                        out.insert(n);
                    }
                }
                _ => {}
            }
        }
        out
    }

    /// Commits the command buffer so far, waits for it, and starts `cb` over: GPU-encoded commands are then in
    /// memory. Mirrors the commands reached go up before and come back after, as around a whole command buffer.
    pub(super) fn icb_flush(&self, q: &CommandQueue, cb: &mut CommandBuffer) -> Res<()> {
        let mirrors: Vec<Mirror> = if self.mirror_all() {
            self.mirrors.values().cloned().collect()
        } else {
            self.touched.borrow().iter().filter_map(|id| self.mirrors.get(id).cloned()).collect()
        };
        for m in &mirrors {
            m.to_gpu();
        }
        let done = std::mem::replace(cb, q.command_buffer().map_err(err("command buffer"))?);
        let t = std::time::Instant::now();
        done.commit().map_err(err("commit"))?;
        done.wait_until_completed().map_err(err("wait"))?;
        self.icb_wait_ns.set(self.icb_wait_ns.get() + t.elapsed().as_nanos() as u64);
        if !matches!(done.status(), CommandBufferStatus::Completed) {
            return Err("the work before a GPU-encoded indirect command buffer's execution failed on the GPU".into());
        }
        for m in &mirrors {
            m.to_host();
        }
        if self.log {
            eprintln!("mtlvk: committed and waited before reading GPU-encoded commands");
        }
        Ok(())
    }

    pub(super) fn icb_gpu_copy(src: &Icb, from: std::ops::Range<u32>, dst: &Icb, to: u32) -> Res<()> {
        match (&src.gpu, &dst.gpu) {
            (Some(s), Some(d)) => d.copy_from(s, from, to),
            _ => Err("copy between a GPU-encoded and a CPU-encoded indirect command buffer is not implemented".into()),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn layouts_fit_and_do_not_overlap() {
        for render in [false, true] {
            let (header, fields, len) = layout(render, 4).unwrap();
            let mut spans: Vec<(u32, u32)> = fields.values().map(|&(at, size)| (at, at + 4 * size)).collect();
            spans.sort();
            assert!(spans[0].0 >= HEADER_BYTES);
            for w in spans.windows(2) {
                assert!(w[0].1 <= w[1].0);
            }
            assert_eq!(spans.last().unwrap().1 as u64, len);
            // every header word is inside the header, written once
            let mut seen = HashSet::new();
            for (at, _) in &header {
                assert!(at + 4 <= HEADER_BYTES && seen.insert(*at), "{at:#x}");
            }
        }
        // the chunk sections fit the chunk element, the Index List with g17s's extra word before [0x78]
        let chunk = RENDER_FIELDS.iter().find(|f| f.0 == 0x7c).unwrap().1;
        assert!(CHUNK_SECTIONS.iter().all(|&(_, at)| at < chunk));
        assert!(INDEX_LIST + 20 <= CHUNK_SECTIONS[4].1);
        assert!(layout(false, 0).is_err() && layout(true, MAX_GPU_COMMANDS + 1).is_err());
    }

    #[test]
    fn a_copy_within_one_buffer_moves_what_its_range_held() {
        // Each field's element i holds its own value, the header and the bytes past the arrays a filler. A copy within
        // one buffer overlapping forward, then backward, must leave the destination what the source held before and
        // every other byte as it was (command by command, the forward copy would read commands it had overwritten).
        let value = |k: usize, i: u8| ((k * 8 + i as usize) % 251) as u8;
        for render in [false, true] {
            let (_, fields, len) = layout(render, 8).unwrap();
            for (from, to, want) in [(1..5u32, 3u32, [0u8, 1, 2, 1, 2, 3, 4, 7]), (3..7, 1, [0, 3, 4, 5, 6, 5, 6, 7])] {
                let fill = |mem: &mut [u8], held: [u8; 8]| {
                    for (k, &(base, size)) in fields.values().enumerate() {
                        for (i, &h) in held.iter().enumerate() {
                            let at = base as usize + i * size as usize;
                            mem[at..at + size as usize].fill(value(k, h));
                        }
                    }
                };
                let mut mem = vec![0xee; len as usize + 16];
                fill(&mut mem[..], [0, 1, 2, 3, 4, 5, 6, 7]);
                let mut expected = mem.clone();
                fill(&mut expected[..], want);
                move_commands(&mut mem, &fields, from.clone(), to);
                assert!(mem == expected, "render {render}: commands {from:?} to {to}");
            }
        }
    }

    #[test]
    fn allowed_intrinsics() {
        assert_eq!(unsupported_encoding(b"..air.draw_primitives_render_command\0air.set_vertex_buffer_render_command.p1i8"), None);
        assert!(unsupported_encoding(b"air.draw_indexed_primitives_render_command.p1i16").unwrap().contains("indexed"));
        assert!(unsupported_encoding(b"x air.reset_render_command y").is_some());
        assert!(unsupported_encoding(b"air.set_cull_mode_render_command").is_some());
        assert_eq!(unsupported_encoding(b"air.reset_compute_command air.command_buffer air.buffer"), None);
    }

    #[test]
    fn primitives() {
        assert_eq!((0..16).filter_map(primitive).collect::<Vec<_>>(), vec![0, 1, 2, 3, 4]);
    }
}
