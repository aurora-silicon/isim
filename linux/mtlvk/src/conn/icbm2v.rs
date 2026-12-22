//! Indirect command buffers encoded on the GPU by translated kernels (the plain build).
//!
//! metal2vulkan's translation lowers a kernel's `compute_command` and `render_command` calls to plain stores into
//! records of its own format at the buffer's `gpuResourceID`, which here is the records' device address
//! (metal2vulkan `lower/access/icb.rs`). A buffer of dispatches takes `indirect_commands`' records: a 16-byte
//! header (the capacity, the sticky fault a refused write sets, the inheritance policy and the bind counts), then
//! one fixed-size record per command. A buffer of draws takes `IndirectDrawLayout`'s: a 32-byte header (the
//! capacity, the slot counts, the stride, the reset index address and the nil buffer's address), then one command
//! per stride; here 64 KiB of zeros follow the commands, which the header names as both the nil buffer and the
//! reset index. A compute pipeline's `gpuResourceID` is the token the kernel's `set_pipeline_state` writes: the
//! pipeline's own ID.
//!
//! An execution reads the records back once the work before it completed (icbgpu.rs `icb_flush`): dispatches
//! through metal2vulkan's host reader (`CommandBuffer::decode`, which checks the header, the fault and every
//! record against the descriptor), draws through the layout's offsets, into the same `Cmd`s a CPU encoding makes,
//! which icb.rs replays through the translation.
//!
//! Refused by name (the command buffer fails): a write the kernel's encoding refused (an index past the capacity,
//! a slot past its count: the fault), records that set what the descriptor leaves out or inherits, a stage-in
//! region or imageblock size, a nil kernel buffer, an address in no buffer, a token of no compute pipeline, an
//! indexed draw of a nil index buffer or from a first index other than 0, and a command holding both a plain and
//! an indexed draw. A kernel that calls anything `PLAIN_ALLOWED` leaves out is refused at pipeline creation.
use super::icb::*;
use super::*;
use metal2vulkan::bind::indirect_commands::{
    Action, BufferStage, CommandBuffer as Commands, CommandDescriptor, CommandRecord, ComputeDispatch, Inheritance,
    StateSource, COMMAND_BUFFER_HEADER_BYTES, COMMAND_BYTES,
};
use metal2vulkan::pipeline::IndirectDrawLayout as Layout;
use std::collections::BTreeMap;
use std::ops::Range;

/// The zeros past a buffer's draws: the nil buffer an encoding writes for a nil address (`IndirectDrawLayout::NIL_AT`
/// asks for 64 KiB) and the index buffer a reset or a plain draw binds with no bytes.
const NIL_BYTES: u64 = 64 << 10;
/// A draw slot's word is the buffer's address less 2^31: the `SlotGuestBase` form the translation pushes.
const SLOT_BIAS: u64 = 1 << 31;
/// MTLPrimitiveTypeTriangle: the translation lowers draws of the constant triangle type only.
const TRIANGLE: u32 = 3;

/// The encoding intrinsics a translated kernel may call here: those metal2vulkan lowers into the records and this
/// reader decodes. `air.<name>[.<overload>]`.
const PLAIN_ALLOWED: [&str; 13] = [
    "set_vertex_buffer_render_command",
    "set_fragment_buffer_render_command",
    "draw_primitives_render_command",
    "draw_indexed_primitives_render_command",
    "reset_render_command",
    "set_pipeline_state_compute_command",
    "set_kernel_buffer_compute_command",
    "set_threadgroup_memory_length_compute_command",
    "set_barrier_compute_command",
    "clear_barrier_compute_command",
    "concurrent_dispatch_threadgroups_compute_command",
    "concurrent_dispatch_threads_compute_command",
    "reset_compute_command",
];

/// The first encoding intrinsic in `bitcode` a translated kernel may not call here (with a reason), or None.
pub(super) fn unsupported_encoding(bitcode: &[u8]) -> Option<String> {
    let name = super::icbgpu::encoding_calls(bitcode).into_iter().find(|n| !PLAIN_ALLOWED.contains(n))?;
    let why = match name {
        "draw_patches_render_command" | "draw_indexed_patches_render_command" => {
            "patch draws (their arguments share the index token's place, which this reader does not tell apart)"
        }
        "set_pipeline_state_render_command" => "a render pipeline set on the GPU (the translation refuses it)",
        "set_stage_in_region_compute_command" | "set_imageblock_size_compute_command" | "copy_compute_command" => {
            "a command call the translation does not lower"
        }
        _ => "a command call the read-back does not decode",
    };
    Some(format!("air.{name}: {why}"))
}

fn get32(mem: &[u8], at: usize) -> u32 {
    u32::from_le_bytes(mem[at..at + 4].try_into().unwrap())
}

fn get64(mem: &[u8], at: usize) -> u64 {
    u64::from_le_bytes(mem[at..at + 8].try_into().unwrap())
}

fn put64(mem: &mut [u8], at: usize, v: u64) {
    mem[at..at + 8].copy_from_slice(&v.to_le_bytes());
}

/// The byte offset of dispatch record `i`.
fn record_at(i: u32) -> usize {
    COMMAND_BUFFER_HEADER_BYTES + i as usize * COMMAND_BYTES
}

/// metal2vulkan's records of a GPU-encoded buffer: their format and what its header holds.
#[derive(Clone, Debug, PartialEq, Eq)]
pub(super) enum Records {
    Dispatches(CommandDescriptor, Inheritance),
    Draws(Layout),
}

impl Records {
    pub(super) fn of(d: &Desc) -> Res<Records> {
        if d.render() {
            return Layout::new(d.max_vertex, d.max_fragment)
                .map(Records::Draws)
                .ok_or_else(|| "GPU-encoded indirect command buffer bind count above 31".into());
        }
        let dispatch = match (d.types & T_DISPATCH != 0, d.types & T_DISPATCH_THREADS != 0) {
            (true, true) => ComputeDispatch::Both,
            (true, false) => ComputeDispatch::Threadgroups,
            _ => ComputeDispatch::Threads,
        };
        let descriptor = CommandDescriptor::Compute {
            dispatch,
            max_buffer_bind_count: d.max_kernel,
            max_threadgroup_memory_bind_count: d.max_tgmem,
            support_dynamic_attribute_stride: false,
        };
        descriptor.validate().map_err(|e| format!("GPU-encoded indirect command buffer: {e}"))?;
        let source = |bit| if d.inherits(bit) { StateSource::Parent } else { StateSource::Command };
        Ok(Records::Dispatches(descriptor, Inheritance { pipeline: source(INHERIT_PIPELINE), buffers: source(INHERIT_BUFFERS) }))
    }

    /// The bytes of a buffer of `count` commands.
    pub(super) fn bytes(&self, count: u32) -> u64 {
        match self {
            Records::Dispatches(..) => record_at(count) as u64,
            Records::Draws(l) => l.bytes(count) + NIL_BYTES,
        }
    }

    /// A buffer of draws' nil buffer address (and reset index), for its memory at `base`; 0 for dispatches.
    fn nil(&self, base: u64, count: u32) -> u64 {
        match self {
            Records::Dispatches(..) => 0,
            Records::Draws(l) => base + l.bytes(count),
        }
    }

    /// Writes the header of `count` commands into `mem` (the buffer's memory, at device address `base`) and resets
    /// every command.
    pub(super) fn initialize(&self, mem: &mut [u8], base: u64, count: u32) -> Res<()> {
        match self {
            Records::Dispatches(descriptor, inheritance) => {
                Commands::initialize(mem, count, descriptor, *inheritance).map_err(|e| e.to_string())
            }
            Records::Draws(l) => {
                mem.fill(0);
                let nil = self.nil(base, count);
                mem[..Layout::HEADER_BYTES as usize].copy_from_slice(&l.header(count, nil, nil));
                self.reset(mem, base, count, 0..count)
            }
        }
    }

    /// Resets commands `range`: a dispatch's record to the empty one, a draw's to what a reset leaves (every slot
    /// nil, draws of nothing). A dispatch buffer's fault stays: it says a write the kernel's encoding refused
    /// happened, whichever command it aimed at.
    pub(super) fn reset(&self, mem: &mut [u8], base: u64, count: u32, range: Range<u32>) -> Res<()> {
        match self {
            Records::Dispatches(..) => {
                let mut empty = [0u8; COMMAND_BYTES];
                CommandRecord::default().encode_into(&mut empty).map_err(|e| e.to_string())?;
                for i in range {
                    mem[record_at(i)..record_at(i + 1)].copy_from_slice(&empty);
                }
            }
            Records::Draws(l) => {
                let nil = self.nil(base, count);
                let command = l.reset_command(nil.wrapping_sub(SLOT_BIAS), nil);
                for i in range {
                    let at = l.command(i) as usize;
                    mem[at..at + command.len()].copy_from_slice(&command);
                }
            }
        }
        Ok(())
    }

    /// The bytes of commands `range`.
    pub(super) fn read(&self, mem: &[u8], range: Range<u32>) -> Vec<u8> {
        let span = match self {
            Records::Dispatches(..) => record_at(range.start)..record_at(range.end),
            Records::Draws(l) => l.command(range.start) as usize..l.command(range.end) as usize,
        };
        mem[span].to_vec()
    }

    /// Writes commands `read` from another buffer of these records (`from`: its memory's address and command count)
    /// at command `to` on. A draw's nil words name the other buffer's nil buffer; they are made to name this one's.
    pub(super) fn write(&self, mem: &mut [u8], base: u64, count: u32, to: u32, bytes: &[u8], from: (u64, u32)) {
        match self {
            Records::Dispatches(..) => {
                let at = record_at(to);
                mem[at..at + bytes.len()].copy_from_slice(bytes);
            }
            Records::Draws(l) => {
                let at = l.command(to) as usize;
                mem[at..at + bytes.len()].copy_from_slice(bytes);
                let (theirs, ours) = (self.nil(from.0, from.1), self.nil(base, count));
                let stride = l.stride() as usize;
                for c in (at..at + bytes.len()).step_by(stride) {
                    for s in 0..l.vertex_slots() + l.fragment_slots() {
                        let w = c + (Layout::SLOT_BYTES * s) as usize;
                        if get64(mem, w) == theirs.wrapping_sub(SLOT_BIAS) {
                            put64(mem, w, ours.wrapping_sub(SLOT_BIAS));
                        }
                    }
                    let w = c + l.index() as usize;
                    if get64(mem, w) == theirs {
                        put64(mem, w, ours);
                    }
                }
            }
        }
    }

    /// The commands `range` of a buffer `d` of `count` commands (its memory `mem` at device address `base`), each
    /// that draws or dispatches (or is refused) as a `Cmd`. `pipeline` names the compute pipeline of a token,
    /// `buffer_at` the buffer and offset an address lies in.
    pub(super) fn decode(
        &self,
        mem: &[u8],
        base: u64,
        d: &Desc,
        range: Range<u32>,
        pipeline: &dyn Fn(u64) -> Res<u64>,
        buffer_at: &dyn Fn(u64) -> Res<(u64, u64)>,
    ) -> Res<BTreeMap<u32, Cmd>> {
        let mut out = BTreeMap::new();
        match self {
            Records::Dispatches(descriptor, inheritance) => {
                let commands = Commands::decode(mem, descriptor, *inheritance)
                    .map_err(|e| format!("GPU-encoded commands refused: {e}"))?;
                let records = commands.records(range.clone()).map_err(|e| e.to_string())?;
                for (i, record) in range.zip(records) {
                    let cmd = dispatch(&record, d, pipeline, buffer_at).unwrap_or_else(|e| Cmd { refused: Some(e), ..Cmd::default() });
                    if cmd.work.is_some() || cmd.refused.is_some() {
                        out.insert(i, cmd);
                    }
                }
            }
            Records::Draws(l) => {
                let count = get32(mem, Layout::CAPACITY_AT as usize);
                if range.end > count || mem.len() as u64 != self.bytes(count) {
                    return Err(format!("GPU-encoded draws: range {range:?} past the header's {count} commands"));
                }
                let nil = self.nil(base, count);
                for i in range {
                    let at = l.command(i) as usize;
                    let c = &mem[at..at + l.stride() as usize];
                    let cmd = draw(*l, c, nil, d, buffer_at).unwrap_or_else(|e| Cmd { refused: Some(e), ..Cmd::default() });
                    if cmd.work.is_some() || cmd.refused.is_some() {
                        out.insert(i, cmd);
                    }
                }
            }
        }
        Ok(out)
    }
}

/// A dispatch record as the `Cmd` that replays it.
fn dispatch(
    record: &CommandRecord,
    d: &Desc,
    pipeline: &dyn Fn(u64) -> Res<u64>,
    buffer_at: &dyn Fn(u64) -> Res<(u64, u64)>,
) -> Res<Cmd> {
    let mut cmd = Cmd::default();
    let (k, grid, local, ty) = match record.action {
        Action::Empty => return Ok(cmd),
        Action::DispatchThreadgroups { grid, local_size } => (1u32, grid, local_size, T_DISPATCH),
        Action::DispatchThreads { grid, local_size } => (0, grid, local_size, T_DISPATCH_THREADS),
        other => return Err(format!("{other:?} in a buffer of dispatches")),
    };
    if d.types & ty == 0 {
        return Err(format!("dispatch of a type the buffer's commandTypes {:#x} leave out", d.types));
    }
    // A reset keeps the pipeline the command ran with (Metal's, measured): the record holds it as retained.
    if let Some(token) = record.bindings.pipeline.or(record.retained_pipeline) {
        cmd.pipeline = Some(pipeline(token.get())?);
    }
    for (index, binding) in record.bindings.buffers(BufferStage::Kernel).iter().enumerate() {
        let Some(b) = binding else { continue };
        if !b.names_buffer() {
            return Err(format!("kernel buffer {index}: a nil buffer (offset {:#x}) is not implemented", b.address));
        }
        cmd.buffers.insert((2, index as u32), buffer_at(b.address)?);
    }
    for (index, &len) in record.threadgroup_memory_lengths.iter().enumerate().take(d.max_tgmem as usize) {
        if len != 0 {
            cmd.tgmem.insert(index as u32, len);
        }
    }
    if record.stage_in_region != [0; 6] {
        return Err("a stage-in region set on the GPU is not implemented".into());
    }
    if record.imageblock_size != [0; 2] {
        return Err("an imageblock size set on the GPU is not implemented".into());
    }
    cmd.barrier = record.barrier;
    let mut w = Wr::default();
    w.u32(k).u32(0);
    for v in grid.iter().chain(&local) {
        w.u64(*v as u64);
    }
    cmd.work = Some((C_CS_DISPATCH, w.0));
    Ok(cmd)
}

/// A draw command's bytes `c` as the `Cmd` that replays it.
fn draw(l: Layout, c: &[u8], nil: u64, d: &Desc, buffer_at: &dyn Fn(u64) -> Res<(u64, u64)>) -> Res<Cmd> {
    let mut cmd = Cmd::default();
    let word = |at: u32, k: u32| get32(c, (at + 4 * k) as usize);
    let (vertices, indices) = (word(l.plain_draw(), 0), word(l.draw(), 0));
    if vertices != 0 && indices != 0 {
        return Err(format!("holds a plain draw of {vertices} vertices and an indexed draw of {indices} indices"));
    }
    if vertices == 0 && indices == 0 {
        return Ok(cmd);
    }
    for (stage, slots, first) in [(0u32, l.vertex_slots(), 0u32), (1, l.fragment_slots(), l.vertex_slots())] {
        for k in 0..slots {
            let address = get64(c, (Layout::SLOT_BYTES * (first + k)) as usize).wrapping_add(SLOT_BIAS);
            if address == nil {
                continue;
            }
            if d.inherits(INHERIT_BUFFERS) {
                return Err("sets a buffer but the buffer inherits them (inheritBuffers)".into());
            }
            cmd.buffers.insert((stage, k), buffer_at(address)?);
        }
    }
    let mut w = Wr::default();
    if vertices != 0 {
        if d.types & T_DRAW == 0 {
            return Err(format!("draw of a type the buffer's commandTypes {:#x} leave out", d.types));
        }
        let at = l.plain_draw();
        w.u32(TRIANGLE).u32(word(at, 2)).u32(vertices).u32(word(at, 1)).u32(word(at, 3));
        cmd.work = Some((C_RE_DRAW, w.0));
        return Ok(cmd);
    }
    if d.types & T_DRAW_INDEXED == 0 {
        return Err(format!("indexed draw of a type the buffer's commandTypes {:#x} leave out", d.types));
    }
    let at = l.draw();
    if word(at, 2) != 0 {
        return Err(format!("indexed draw from first index {} (the translation writes 0)", word(at, 2)));
    }
    let (address, bytes, ty) = (get64(c, l.index() as usize), word(l.index(), 2), word(l.index(), 3));
    // MTLIndexType: 0 UInt16, 1 UInt32
    let (unit, index_type) = match ty {
        Layout::INDEX_UINT16 => (2u64, 0u32),
        Layout::INDEX_UINT32 => (4, 1),
        _ => return Err(format!("index type {ty}")),
    };
    if address == nil {
        return Err("indexed draw of a nil index buffer".into());
    }
    if bytes as u64 != indices as u64 * unit {
        return Err(format!("index token of {bytes} bytes for {indices} indices"));
    }
    let (ib, off) = buffer_at(address)?;
    w.u32(TRIANGLE).u32(indices).u32(index_type).u32(word(at, 1)).u64(ib).u64(off).i32(word(at, 3) as i32).u32(word(at, 4));
    cmd.work = Some((C_RE_DRAW_INDEXED, w.0));
    Ok(cmd)
}

#[cfg(test)]
mod tests {
    use super::*;
    use metal2vulkan::bind::indirect_commands::BufferBinding;
    use std::num::NonZeroU64;

    /// Where the records lie and the one buffer (ID 9) every address below names.
    const BASE: u64 = 0x1_0000_0000;
    const BUF: u64 = 0x2_0000_0000;

    fn desc(types: u32, inherit: u32) -> Desc {
        Desc { types, inherit, max_vertex: 1, max_fragment: 1, max_kernel: 2, max_tgmem: 1, count: 3, flags: 0 }
    }

    fn buffer_at(a: u64) -> Res<(u64, u64)> {
        (BUF..BUF + 0x1000).contains(&a).then_some((9, a - BUF)).ok_or(format!("address {a:#x} is in no buffer"))
    }

    fn pipeline(t: u64) -> Res<u64> {
        (t == 7).then_some(70).ok_or(format!("{t:#x} is no pipeline object"))
    }

    fn records(d: &Desc) -> (Records, Vec<u8>) {
        let r = Records::of(d).unwrap();
        let mut mem = vec![0xa5; r.bytes(d.count) as usize];
        r.initialize(&mut mem, BASE, d.count).unwrap();
        (r, mem)
    }

    fn put(mem: &mut [u8], i: u32, record: &CommandRecord) {
        record.encode_into(&mut mem[record_at(i)..record_at(i + 1)]).unwrap();
    }

    fn dispatch_body(k: u32, grid: [u64; 3], local: [u64; 3]) -> Vec<u8> {
        let mut w = Wr::default();
        w.u32(k).u32(0);
        for v in grid.iter().chain(&local) {
            w.u64(*v);
        }
        w.0
    }

    #[test]
    fn dispatch_records_read_back_as_commands() {
        let d = desc(T_DISPATCH | T_DISPATCH_THREADS, 0);
        let (r, mut mem) = records(&d);
        let mut threads = CommandRecord {
            action: Action::DispatchThreads { grid: [5, 1, 1], local_size: [4, 1, 1] },
            barrier: true,
            ..Default::default()
        };
        threads.bindings.pipeline = NonZeroU64::new(7);
        threads.kernel_pipeline = true;
        threads.bindings.buffers_mut(BufferStage::Kernel)[1] = Some(BufferBinding { address: BUF + 0x10, attribute_stride: None });
        threads.threadgroup_memory_lengths[0] = 64;
        put(&mut mem, 1, &threads);
        // a reset command's pipeline, retained: its later dispatch runs it
        let groups = CommandRecord {
            action: Action::DispatchThreadgroups { grid: [2, 3, 4], local_size: [8, 2, 1] },
            retained_pipeline: NonZeroU64::new(7),
            kernel_pipeline: true,
            ..Default::default()
        };
        put(&mut mem, 2, &groups);
        let out = r.decode(&mem, BASE, &d, 0..3, &pipeline, &buffer_at).unwrap();
        assert_eq!(out.keys().copied().collect::<Vec<_>>(), [1, 2]);
        let c = &out[&1];
        assert!(c.refused.is_none() && c.barrier && c.pipeline == Some(70) && c.tgmem[&0] == 64, "{c:?}");
        assert_eq!(c.buffers.iter().collect::<Vec<_>>(), [(&(2, 1), &(9, 0x10))]);
        assert_eq!(c.work, Some((C_CS_DISPATCH, dispatch_body(0, [5, 1, 1], [4, 1, 1]))));
        let c = &out[&2];
        assert!(c.refused.is_none() && !c.barrier && c.pipeline == Some(70) && c.buffers.is_empty() && c.tgmem.is_empty());
        assert_eq!(c.work, Some((C_CS_DISPATCH, dispatch_body(1, [2, 3, 4], [8, 2, 1]))));
        // only commands 1..3
        assert_eq!(r.decode(&mem, BASE, &d, 2..3, &pipeline, &buffer_at).unwrap().len(), 1);
    }

    #[test]
    fn dispatch_refusals() {
        let d = desc(T_DISPATCH, 0);
        let (r, mut mem) = records(&d);
        // a type the descriptor leaves out, an unknown token, an address in no buffer
        put(&mut mem, 0, &CommandRecord { action: Action::DispatchThreads { grid: [1; 3], local_size: [1; 3] }, ..Default::default() });
        let mut unknown = CommandRecord { action: Action::DispatchThreadgroups { grid: [1; 3], local_size: [1; 3] }, ..Default::default() };
        unknown.bindings.pipeline = NonZeroU64::new(8);
        put(&mut mem, 1, &unknown);
        let mut stray = CommandRecord { action: Action::DispatchThreadgroups { grid: [1; 3], local_size: [1; 3] }, ..Default::default() };
        stray.bindings.buffers_mut(BufferStage::Kernel)[0] = Some(BufferBinding { address: BUF + 0x2000, attribute_stride: None });
        put(&mut mem, 2, &stray);
        let out = r.decode(&mem, BASE, &d, 0..3, &pipeline, &buffer_at).unwrap();
        assert!(out[&0].refused.as_ref().unwrap().contains("commandTypes"));
        assert!(out[&1].refused.as_ref().unwrap().contains("no pipeline"));
        assert!(out[&2].refused.as_ref().unwrap().contains("no buffer"));
        // the fault a refused write sets refuses the whole buffer
        mem[4..8].copy_from_slice(&1u32.to_le_bytes());
        let e = r.decode(&mem, BASE, &d, 0..1, &pipeline, &buffer_at).unwrap_err();
        assert!(e.contains("encoding failed"), "{e}");
        // a reset leaves the fault, empties the commands
        r.reset(&mut mem, BASE, d.count, 0..3).unwrap();
        assert!(r.decode(&mem, BASE, &d, 0..3, &pipeline, &buffer_at).is_err());
        mem[4..8].fill(0);
        assert!(r.decode(&mem, BASE, &d, 0..3, &pipeline, &buffer_at).unwrap().is_empty());
        // a pipeline in a buffer that inherits it
        let d = desc(T_DISPATCH, INHERIT_PIPELINE);
        let (r, mut mem) = records(&d);
        put(&mut mem, 0, &unknown);
        assert!(r.decode(&mem, BASE, &d, 0..1, &pipeline, &buffer_at).unwrap_err().contains("inheriting"));
    }

    /// Writes command `i` as the translation's draw encodings do.
    fn put_draw(l: Layout, mem: &mut [u8], i: u32, at: u32, words: &[u32]) {
        let c = l.command(i) as usize + at as usize;
        for (k, w) in words.iter().enumerate() {
            mem[c + 4 * k..c + 4 * k + 4].copy_from_slice(&w.to_le_bytes());
        }
    }

    #[test]
    fn draw_records_read_back_as_commands() {
        let d = desc(T_DRAW | T_DRAW_INDEXED, INHERIT_PIPELINE);
        let (r, mut mem) = records(&d);
        let &Records::Draws(l) = &r else { panic!() };
        let nil = BASE + l.bytes(3);
        assert_eq!(get64(&mem, Layout::NIL_AT as usize), nil);
        // a plain draw with vertex buffer 0 set, fragment buffer 0 nil
        put64(&mut mem, l.command(0) as usize + l.vertex_slot(0) as usize, BUF - SLOT_BIAS);
        put_draw(l, &mut mem, 0, l.plain_draw(), &[6, 1, 12, 0]);
        // an indexed draw of 6 u16 indices at BUF + 0x100, base vertex -1
        put64(&mut mem, l.command(1) as usize + l.index() as usize, BUF + 0x100);
        put_draw(l, &mut mem, 1, l.index() + 8, &[12, Layout::INDEX_UINT16]);
        put_draw(l, &mut mem, 1, l.draw(), &[6, 2, 0, u32::MAX, 3]);
        let out = r.decode(&mem, BASE, &d, 0..3, &pipeline, &buffer_at).unwrap();
        assert_eq!(out.keys().copied().collect::<Vec<_>>(), [0, 1]);
        let mut w = Wr::default();
        w.u32(TRIANGLE).u32(12).u32(6).u32(1).u32(0);
        assert_eq!(out[&0].work, Some((C_RE_DRAW, w.0)));
        assert_eq!(out[&0].buffers.iter().collect::<Vec<_>>(), [(&(0, 0), &(9, 0))]);
        let mut w = Wr::default();
        w.u32(TRIANGLE).u32(6).u32(0).u32(2).u64(9).u64(0x100).i32(-1).u32(3);
        assert_eq!(out[&1].work, Some((C_RE_DRAW_INDEXED, w.0)));
        assert!(out[&1].buffers.is_empty() && out[&1].pipeline.is_none());
        // both kinds in one command; a type the descriptor leaves out; a nil index buffer
        put_draw(l, &mut mem, 1, l.plain_draw(), &[3]);
        let d2 = desc(T_DRAW, INHERIT_PIPELINE);
        let out = r.decode(&mem, BASE, &d2, 0..2, &pipeline, &buffer_at).unwrap();
        assert!(out[&1].refused.as_ref().unwrap().contains("and an indexed draw"));
        put_draw(l, &mut mem, 1, l.plain_draw(), &[0]);
        assert!(r.decode(&mem, BASE, &d2, 1..2, &pipeline, &buffer_at).unwrap()[&1].refused.as_ref().unwrap().contains("commandTypes"));
        put64(&mut mem, l.command(1) as usize + l.index() as usize, nil);
        assert!(r.decode(&mem, BASE, &d, 1..2, &pipeline, &buffer_at).unwrap()[&1].refused.as_ref().unwrap().contains("nil index"));
        // a reset draws nothing
        r.reset(&mut mem, BASE, d.count, 0..2).unwrap();
        assert!(r.decode(&mem, BASE, &d, 0..3, &pipeline, &buffer_at).unwrap().is_empty());
        assert!(r.decode(&mem, BASE, &d, 0..4, &pipeline, &buffer_at).is_err());
    }

    #[test]
    fn copied_draws_name_their_own_nil_buffer() {
        let d = desc(T_DRAW, INHERIT_PIPELINE);
        let (r, mut src) = records(&d);
        let &Records::Draws(l) = &r else { panic!() };
        put_draw(l, &mut src, 1, l.plain_draw(), &[3, 1, 0, 0]);
        let dd = Desc { count: 5, ..d };
        let other = BASE + 0x10_0000;
        let mut dst = vec![0; r.bytes(5) as usize];
        r.initialize(&mut dst, other, 5).unwrap();
        let bytes = r.read(&src, 0..2);
        r.write(&mut dst, other, 5, 3, &bytes, (BASE, 3));
        let out = r.decode(&dst, other, &dd, 0..5, &pipeline, &buffer_at).unwrap();
        assert_eq!(out.keys().copied().collect::<Vec<_>>(), [4]);
        assert!(out[&4].refused.is_none() && out[&4].buffers.is_empty());
        let nil = other + l.bytes(5);
        assert_eq!(get64(&dst, l.command(4) as usize + l.fragment_slot(0) as usize), nil - SLOT_BIAS);
        assert_eq!(get64(&dst, l.command(3) as usize + l.index() as usize), nil);
    }

    #[test]
    fn plain_allowed_intrinsics() {
        assert_eq!(unsupported_encoding(b"air.set_kernel_buffer_compute_command.p1i8 air.reset_compute_command"), None);
        assert_eq!(unsupported_encoding(b"air.draw_indexed_primitives_render_command.p1i16 air.command_buffer"), None);
        assert!(unsupported_encoding(b"air.draw_patches_render_command").unwrap().contains("patch"));
        assert!(unsupported_encoding(b"air.set_pipeline_state_render_command").unwrap().contains("render pipeline"));
        assert!(unsupported_encoding(b"air.copy_compute_command").unwrap().contains("does not lower"));
        assert!(unsupported_encoding(b"air.set_cull_mode_render_command").is_some());
    }
}
