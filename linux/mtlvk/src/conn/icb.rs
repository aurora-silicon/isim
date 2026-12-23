//! Indirect command buffers (`MTLIndirectCommandBuffer`), encoded on the CPU.
//!
//! The simulator's shim sends the buffer's descriptor (`ICB_NEW`) and every `MTLIndirectRenderCommand` /
//! `MTLIndirectComputeCommand` call (`ICB_ENCODE`, batched; `ICB_RESET` for `resetWithRange:`). mtlvk keeps each
//! command as the state it sets and the one draw or dispatch it holds. An execution
//! (`executeCommandsInBuffer:withRange:`, `C_RE_EXECUTE_ICB` / `C_CS_EXECUTE_ICB`) replays the commands of the range
//! as ordinary encoder commands through the same handlers a direct call uses (`render_command` /
//! `compute_command`), so on the native build every draw and dispatch goes through the native AGX import exactly as
//! one encoded directly would, and on the plain build through the translation. State a command sets is the
//! command's own: the encoder's pipeline state, buffers and render state are put back after the execution
//! (from `Shadow`, what the encoder's own commands set), so the encoder continues as Metal leaves it.
//!
//! Inheritance follows the descriptor: `inheritPipelineState` / `inheritBuffers` (and the newer `inheritCullMode`,
//! `inheritDepthStencilState`, ...) keep the encoder's; a command of a buffer that does not inherit sets its own,
//! and one that sets what it inherits is a Metal validation error, refused. A reset (or never encoded) command
//! draws nothing, as Metal's does.
//!
//! Buffers encoded by kernels on the GPU (`ICB_GPU`) keep their commands in GPU memory instead, in Apple's layout
//! on the native build (icbgpu.rs) and in metal2vulkan's records on the plain one (icbm2v.rs); an execution
//! decodes them into the same `Cmd`s. On the native build the CPU encodes into such a buffer too: each call writes
//! that memory as a kernel's call would, so the last writer of a field wins, whichever side it is on.
//!
//! A command's `setBarrier` waits for everything before it: a dispatch's as the encoder's memoryBarrier, a draw's as
//! the render encoder's (`C_RE_BARRIER`).
//!
//! Refused loudly (the command buffer fails, the native build stops): GPU encoding in a render function, or with
//! a call the build's read-back does not decode; executions with a GPU-held range (`indirectBuffer:`), patch and mesh
//! commands, ray tracing, dynamic attribute strides, colour attachment maps, and every call the shim does not carry
//! (`C_ICB_REFUSE`).
use super::*;
use std::collections::{BTreeMap, BTreeSet};

/// `MTLIndirectCommandType` bits.
pub(super) const T_DRAW: u32 = 1 << 0;
pub(super) const T_DRAW_INDEXED: u32 = 1 << 1;
pub(super) const T_DRAW_PATCHES: u32 = 1 << 2;
pub(super) const T_DRAW_INDEXED_PATCHES: u32 = 1 << 3;
pub(super) const T_DISPATCH: u32 = 1 << 5;
pub(super) const T_DISPATCH_THREADS: u32 = 1 << 6;
pub(super) const T_MESH_THREADGROUPS: u32 = 1 << 7;
pub(super) const T_MESH_THREADS: u32 = 1 << 8;
const RENDER_TYPES: u32 = T_DRAW | T_DRAW_INDEXED;
const COMPUTE_TYPES: u32 = T_DISPATCH | T_DISPATCH_THREADS;

/// `vkmtl_icbdesc.inherit` bits (vkmtl_proto.h VKMTL_ICB_INHERIT_*).
pub(super) const INHERIT_PIPELINE: u32 = 1 << 0;
pub(super) const INHERIT_BUFFERS: u32 = 1 << 1;
pub(super) const INHERIT_DEPTH_STENCIL: u32 = 1 << 2;
pub(super) const INHERIT_DEPTH_BIAS: u32 = 1 << 3;
pub(super) const INHERIT_CULL: u32 = 1 << 4;
pub(super) const INHERIT_DEPTH_CLIP: u32 = 1 << 5;
pub(super) const INHERIT_WINDING: u32 = 1 << 6;
pub(super) const INHERIT_FILL: u32 = 1 << 7;

/// `vkmtl_icbdesc.flags` bits (VKMTL_ICB_*): descriptor properties set to something mtlvk does not implement.
pub(super) const FLAG_RAY_TRACING: u32 = 1 << 0;
pub(super) const FLAG_DYNAMIC_STRIDE: u32 = 1 << 1;
pub(super) const FLAG_COLOR_MAP: u32 = 1 << 2;
pub(super) const FLAG_MESH_BINDS: u32 = 1 << 3;

/// Every MTLBarrierScope (buffers, textures, render targets) and MTLRenderStages (vertex, fragment, tile, object, mesh).
const BARRIER_SCOPES: u64 = 0x7;
const RENDER_STAGES: u32 = 0x1f;

/// Metal's limit of buffer bind slots per stage.
pub(super) const MAX_BINDS: u32 = 31;
/// The most commands one buffer may hold here (Metal states no limit; 2^24 commands is far beyond any app's).
const MAX_COMMANDS: u32 = 1 << 24;

/// The render state commands a command may set where its buffer does not inherit them, with the bit that says so
/// and the body of the encoder default that is put back when the encoder never set it.
const RENDER_STATE: [(u32, u32, &[u8]); 6] = [
    (C_RE_CULL, INHERIT_CULL, &[0; 8]),
    (C_RE_WINDING, INHERIT_WINDING, &[0; 8]),
    (C_RE_FILL, INHERIT_FILL, &[0; 8]),
    (C_RE_DEPTH_CLIP, INHERIT_DEPTH_CLIP, &[0; 8]),
    (C_RE_DEPTH_BIAS, INHERIT_DEPTH_BIAS, &[0; 16]),
    (C_RE_DSS, INHERIT_DEPTH_STENCIL, &[0; 8]),
];

/// Binding slot "stage" of a kernel buffer (render buffers use the wire's 0 vertex / 1 fragment).
pub(super) const KERNEL: u32 = 2;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) struct Desc {
    pub types: u32,
    pub inherit: u32,
    pub max_vertex: u32,
    pub max_fragment: u32,
    pub max_kernel: u32,
    pub max_tgmem: u32,
    pub count: u32,
    pub flags: u32,
}

impl Desc {
    /// `vkmtl_icbdesc`
    pub fn read(r: &mut Rd) -> Res<Desc> {
        let d = Desc {
            types: r.u32(),
            inherit: r.u32(),
            max_vertex: r.u32(),
            max_fragment: r.u32(),
            max_kernel: r.u32(),
            max_tgmem: r.u32(),
            count: r.u32(),
            flags: r.u32(),
        };
        let _options = r.u64();
        if r.short {
            return Err("truncated indirect command buffer descriptor".into());
        }
        d.check()?;
        Ok(d)
    }

    fn check(&self) -> Res<()> {
        let t = self.types;
        if t == 0 {
            return Err("indirect command buffer with no command types".into());
        }
        if t & (T_DRAW_PATCHES | T_DRAW_INDEXED_PATCHES) != 0 {
            return Err("indirect command buffers of patch draws are not implemented".into());
        }
        if t & (T_MESH_THREADGROUPS | T_MESH_THREADS) != 0 || self.flags & FLAG_MESH_BINDS != 0 {
            return Err("indirect command buffers of mesh draws are not implemented".into());
        }
        if t & !(RENDER_TYPES | COMPUTE_TYPES) != 0 {
            return Err(format!("indirect command types {t:#x} are not implemented"));
        }
        if t & RENDER_TYPES != 0 && t & COMPUTE_TYPES != 0 {
            return Err("indirect command buffer mixes render and compute commands (Metal refuses it)".into());
        }
        if self.flags & FLAG_RAY_TRACING != 0 {
            return Err("indirect command buffers with ray tracing support are not implemented".into());
        }
        if self.flags & FLAG_DYNAMIC_STRIDE != 0 {
            return Err("indirect command buffers with dynamic attribute strides are not implemented".into());
        }
        if self.flags & FLAG_COLOR_MAP != 0 {
            return Err("indirect command buffers with colour attachment maps are not implemented".into());
        }
        if self.flags & !(FLAG_RAY_TRACING | FLAG_DYNAMIC_STRIDE | FLAG_COLOR_MAP | FLAG_MESH_BINDS) != 0 {
            return Err(format!("indirect command buffer flags {:#x} unknown", self.flags));
        }
        if self.max_vertex > MAX_BINDS || self.max_fragment > MAX_BINDS || self.max_kernel > MAX_BINDS {
            return Err("indirect command buffer bind count above 31".into());
        }
        if self.count > MAX_COMMANDS {
            return Err(format!("indirect command buffer of {} commands (at most {MAX_COMMANDS})", self.count));
        }
        Ok(())
    }

    pub(super) fn render(&self) -> bool {
        self.types & RENDER_TYPES != 0
    }

    pub(super) fn inherits(&self, bit: u32) -> bool {
        self.inherit & bit != 0
    }
}

/// One command: what it sets and the draw or dispatch it holds.
#[derive(Clone, Debug, Default, PartialEq)]
pub(super) struct Cmd {
    pub pipeline: Option<u64>,
    /// (stage 0 vertex / 1 fragment / 2 kernel, index) -> (buffer, offset)
    pub buffers: BTreeMap<(u32, u32), (u64, u64)>,
    /// threadgroup memory index -> length
    pub tgmem: BTreeMap<u32, u32>,
    /// render state command kind (or C_CS_STAGE_IN_REGION) -> its wire body
    pub state: BTreeMap<u32, Vec<u8>>,
    /// the draw or dispatch: its wire command kind and body
    pub work: Option<(u32, Vec<u8>)>,
    /// setBarrier: the command waits for the commands before it
    pub barrier: bool,
    /// why executing the command must fail (an invalid or unsupported encoding)
    pub refused: Option<String>,
}

impl Cmd {
    /// The command that sets this command's stage-in region (a zero region if it set none).
    fn region_cmd(&self) -> (u32, &[u8]) {
        (C_CS_STAGE_IN_REGION, self.state.get(&C_CS_STAGE_IN_REGION).map(Vec::as_slice).unwrap_or(&[0; 48]))
    }

    /// The encoding calls that make this command, but for its render state: what a buffer that kernels encode holds in
    /// its memory (`Gpu::put`).
    pub(super) fn calls(&self, render: bool) -> Vec<(u32, Vec<u8>)> {
        let mut out = Vec::new();
        if let Some(p) = self.pipeline {
            out.push((if render { C_RE_PIPELINE } else { C_CS_PIPELINE }, p.to_le_bytes().to_vec()));
        }
        for (&(stage, index), &(b, off)) in &self.buffers {
            out.push(bind_cmd(stage, index, Some(&Bind::Buf(b, off))));
        }
        for (&index, &len) in &self.tgmem {
            let mut w = Wr::default();
            w.u32(len).u32(index);
            out.push((C_CS_TGMEM, w.0));
        }
        if self.barrier {
            out.push((C_CS_BARRIER, Vec::new()));
        }
        if let Some(region) = self.state.get(&C_CS_STAGE_IN_REGION) {
            out.push((C_CS_STAGE_IN_REGION, region.clone()));
        }
        out.extend(self.work.clone());
        out
    }
}

/// The GPU's names of what a CPU encoding sets in a buffer that kernels encode too.
pub(super) trait Names {
    /// What a kernel's `set_*_pipeline_state` stores for pipeline `id`.
    fn pipeline(&mut self, id: u64, render: bool) -> Res<u64>;
    /// The address of buffer `id`.
    fn buffer(&self, id: u64) -> Res<u64>;
}

pub(super) struct Icb {
    pub desc: Desc,
    /// Commands the CPU encoded, by index; a missing one is a reset command. Of a buffer with `gpu`, what the CPU set
    /// last: only what no kernel writes is read from here (`Gpu::put`).
    pub cmds: BTreeMap<u32, Cmd>,
    /// encoded on the GPU (ICB_GPU): the commands are in this memory
    pub gpu: Option<super::icbgpu::Gpu>,
}

impl Icb {
    pub fn new(desc: Desc) -> Icb {
        Icb { desc, cmds: BTreeMap::new(), gpu: None }
    }

    pub(super) fn range(&self, location: u64, length: u64) -> Res<std::ops::Range<u32>> {
        match location.checked_add(length) {
            Some(end) if end <= self.desc.count as u64 => Ok(location as u32..end as u32),
            _ => Err(format!("command range {location}+{length} past the buffer's {} commands", self.desc.count)),
        }
    }

    pub fn reset(&mut self, location: u64, length: u64) -> Res<()> {
        let r = self.range(location, length)?;
        if let Some(g) = &self.gpu {
            g.reset(r.clone())?;
        }
        let doomed: Vec<u32> = self.cmds.range(r).map(|(k, _)| *k).collect();
        for k in doomed {
            self.cmds.remove(&k);
        }
        Ok(())
    }

    /// One encoding call on command `index`. An invalid call does not fail here (the request has no reply): the
    /// command is marked refused and executing it fails the command buffer.
    pub fn encode(&mut self, index: u32, kind: u32, body: &[u8], names: &mut dyn Names) {
        if index >= self.desc.count {
            // out of range: Metal's validation; nothing to mark, so the whole buffer refuses its executions
            self.cmds.entry(u32::MAX).or_default().refused =
                Some(format!("encoding of command {index} past the buffer's {} commands", self.desc.count));
            return;
        }
        if kind == C_ICB_RESET_CMD {
            if let Err(e) = self.reset(index as u64, 1) {
                self.cmds.entry(index).or_default().refused = Some(e);
            }
            return;
        }
        let d = self.desc;
        let cmd = self.cmds.entry(index).or_default();
        let put = |g: &super::icbgpu::Gpu| g.put(&d, index, kind, body, names);
        if let Err(e) = apply(&d, cmd, kind, body).and_then(|()| self.gpu.as_ref().map_or(Ok(()), put)) {
            cmd.refused.get_or_insert(e);
        }
    }

    /// The buffer-wide refusal (an encoding past its end), if any.
    fn broken(&self) -> Option<&String> {
        self.cmds.get(&u32::MAX).and_then(|c| c.refused.as_ref())
    }
}

fn apply(d: &Desc, cmd: &mut Cmd, kind: u32, body: &[u8]) -> Res<()> {
    let mut c = Rd::new(body);
    let render = d.render();
    let r = match kind {
        C_ICB_REFUSE => {
            let n = c.u32() as usize;
            return Err(String::from_utf8_lossy(c.bytes(n)).into_owned());
        }
        C_RE_PIPELINE | C_CS_PIPELINE => {
            if render != (kind == C_RE_PIPELINE) {
                return Err("pipeline state of the other encoder kind".into());
            }
            if d.inherits(INHERIT_PIPELINE) {
                return Err("sets a pipeline state but the buffer inherits it (inheritPipelineState)".into());
            }
            cmd.pipeline = Some(c.u64());
            Ok(())
        }
        C_RE_BUFFER | C_CS_BUFFER => {
            let (b, off) = (c.u64(), c.u64());
            let (stage, index) = if kind == C_RE_BUFFER { (c.u32(), c.u32()) } else { (KERNEL, c.u32()) };
            if render != (kind == C_RE_BUFFER) {
                return Err("buffer of the other encoder kind".into());
            }
            if d.inherits(INHERIT_BUFFERS) {
                return Err("sets a buffer but the buffer inherits them (inheritBuffers)".into());
            }
            let max = match stage {
                0 => d.max_vertex,
                1 => d.max_fragment,
                KERNEL => d.max_kernel,
                _ => return Err(format!("buffer of stage {stage}")),
            };
            if index >= max {
                return Err(format!("buffer index {index} of stage {stage} at or past the bind count {max}"));
            }
            if b == 0 {
                cmd.buffers.remove(&(stage, index));
            } else {
                cmd.buffers.insert((stage, index), (b, off));
            }
            Ok(())
        }
        C_RE_DRAW | C_RE_DRAW_INDEXED => {
            let ty = if kind == C_RE_DRAW { T_DRAW } else { T_DRAW_INDEXED };
            if d.types & ty == 0 {
                return Err(format!("draw of a type the buffer's commandTypes {:#x} leave out", d.types));
            }
            cmd.work = Some((kind, body.to_vec()));
            Ok(())
        }
        C_CS_DISPATCH => {
            let k = c.u32();
            let ty = if k == 0 { T_DISPATCH_THREADS } else { T_DISPATCH };
            if d.types & ty == 0 {
                return Err(format!("dispatch of a type the buffer's commandTypes {:#x} leave out", d.types));
            }
            cmd.work = Some((kind, body.to_vec()));
            Ok(())
        }
        C_CS_TGMEM => {
            if render {
                return Err("threadgroup memory in a render command".into());
            }
            let (len, index) = (c.u32(), c.u32());
            if index >= MAX_BINDS {
                return Err(format!("threadgroup memory index {index}"));
            }
            cmd.tgmem.insert(index, len);
            Ok(())
        }
        C_CS_STAGE_IN_REGION => {
            if render {
                return Err("stage-in region in a render command".into());
            }
            cmd.state.insert(kind, body.to_vec());
            Ok(())
        }
        C_CS_BARRIER | C_ICB_CLEAR_BARRIER => {
            cmd.barrier = kind == C_CS_BARRIER;
            Ok(())
        }
        k => match RENDER_STATE.iter().find(|s| s.0 == k) {
            Some(&(_, bit, _)) => {
                if !render {
                    return Err(format!("render state {k} in a compute command"));
                }
                if d.inherits(bit) {
                    return Err(format!("sets render state {k} but the buffer inherits it"));
                }
                cmd.state.insert(k, body.to_vec());
                Ok(())
            }
            None => Err(format!("unknown indirect command call {k}")),
        },
    };
    if c.short {
        return Err(format!("truncated indirect command call {kind}"));
    }
    r
}

/// The `ICB_ENCODE` batch: each entry is applied to its buffer; an entry for a buffer that does not exist is an
/// error of the request (logged by the caller).
pub(super) fn encode_batch(icbs: &mut HashMap<u64, Icb>, r: &mut Rd, names: &mut dyn Names) -> Res<()> {
    let n = r.u32();
    r.u32();
    let mut missing = None;
    for _ in 0..n {
        let (icb, index, kind, size) = (r.u64(), r.u32(), r.u32(), r.u32());
        let body = r.bytes(size as usize);
        if r.short {
            return Err("truncated ICB_ENCODE".into());
        }
        match icbs.get_mut(&icb) {
            Some(b) => b.encode(index, kind, body, names),
            None => missing = Some(icb),
        }
    }
    match missing {
        Some(icb) => Err(format!("no indirect command buffer {icb:#x}")),
        None => Ok(()),
    }
}

/// What the encoder's own commands set: put back after an execution changed it.
#[derive(Clone, Debug, PartialEq)]
pub(super) enum Bind {
    Buf(u64, u64),
    Bytes(Vec<u8>),
}

#[derive(Default, Debug)]
pub(super) struct Shadow {
    pipeline: Option<u64>,
    binds: HashMap<(u32, u32), Bind>,
    state: HashMap<u32, Vec<u8>>,
    tgmem: HashMap<u32, u32>,
    /// Kernel buffer attributeStride by index where it is not 0 (stride.rs's C_CS_*_STRIDE binds).
    strides: HashMap<u32, u64>,
}

impl Shadow {
    /// A new encoder: nothing set.
    pub fn begin(&mut self) {
        *self = Shadow::default();
    }

    /// A render encoder command the encoder ran (its body as sent).
    pub fn render(&mut self, kind: u32, body: &[u8]) {
        let mut c = Rd::new(body);
        match kind {
            C_RE_PIPELINE => self.pipeline = Some(c.u64()),
            C_RE_BUFFER => {
                let (b, off, stage, index) = (c.u64(), c.u64(), c.u32(), c.u32());
                if b == 0 {
                    self.binds.remove(&(stage, index));
                } else {
                    self.binds.insert((stage, index), Bind::Buf(b, off));
                }
            }
            C_RE_BUFFER_OFFSET => {
                let (off, stage, index) = (c.u64(), c.u32(), c.u32());
                if let Some(Bind::Buf(_, o)) = self.binds.get_mut(&(stage, index)) {
                    *o = off;
                }
            }
            C_RE_BYTES => {
                let (stage, index, len, _) = (c.u32(), c.u32(), c.u32(), c.u32());
                self.binds.insert((stage, index), Bind::Bytes(c.bytes(len as usize).to_vec()));
            }
            k if RENDER_STATE.iter().any(|s| s.0 == k) => {
                self.state.insert(k, body.to_vec());
            }
            _ => {}
        }
    }

    /// A compute encoder command the encoder ran.
    pub fn compute(&mut self, kind: u32, body: &[u8]) {
        let mut c = Rd::new(body);
        match kind {
            C_CS_PIPELINE => self.pipeline = Some(c.u64()),
            // A plain bind is at stride 0; a strided one sets its stride after (compute_stride).
            C_CS_BUFFER => {
                let (b, off, index) = (c.u64(), c.u64(), c.u32());
                if b == 0 {
                    self.binds.remove(&(KERNEL, index));
                } else {
                    self.binds.insert((KERNEL, index), Bind::Buf(b, off));
                }
                self.strides.remove(&index);
            }
            C_CS_BUFFER_OFFSET => {
                let (off, index) = (c.u64(), c.u32());
                if let Some(Bind::Buf(_, o)) = self.binds.get_mut(&(KERNEL, index)) {
                    *o = off;
                }
                self.strides.remove(&index);
            }
            C_CS_BYTES => {
                let (index, len) = (c.u32(), c.u32());
                self.binds.insert((KERNEL, index), Bind::Bytes(c.bytes(len as usize).to_vec()));
                self.strides.remove(&index);
            }
            C_CS_TGMEM => {
                let (len, index) = (c.u32(), c.u32());
                self.tgmem.insert(index, len);
            }
            // One region, set either way: the last one is the encoder's.
            C_CS_STAGE_IN_REGION | C_CS_STAGE_IN_REGION_INDIRECT => {
                self.state.remove(&C_CS_STAGE_IN_REGION);
                self.state.remove(&C_CS_STAGE_IN_REGION_INDIRECT);
                self.state.insert(kind, body.to_vec());
            }
            _ => {}
        }
    }

    /// A strided compute bind (C_CS_BUFFER_STRIDE..=C_CS_BYTES_STRIDE, as sent), after `compute` took its plain
    /// command: its stride.
    pub fn compute_stride(&mut self, kind: u32, body: &[u8]) {
        let mut c = Rd::new(body);
        let (stride, index) = match kind {
            C_CS_BUFFER_STRIDE => {
                let (_, _, stride, index) = (c.u64(), c.u64(), c.u64(), c.u32());
                (stride, index)
            }
            C_CS_BUFFER_OFFSET_STRIDE => {
                let (_, stride, index) = (c.u64(), c.u64(), c.u32());
                (stride, index)
            }
            C_CS_BYTES_STRIDE => (c.u64(), c.u32()),
            _ => return,
        };
        if stride != 0 && !c.short {
            self.strides.insert(index, stride);
        }
    }

    /// The command that puts back the encoder's bind at `(stage, index)`: a kernel one with its stride.
    fn restore_cmd(&self, stage: u32, index: u32) -> (u32, Vec<u8>) {
        let bind = self.binds.get(&(stage, index));
        let stride = if stage == KERNEL { self.strides.get(&index).copied().unwrap_or(0) } else { 0 };
        let mut w = Wr::default();
        match bind {
            Some(Bind::Buf(id, off)) if stride != 0 => {
                w.u64(*id).u64(*off).u64(stride).u32(index).u32(0);
                (C_CS_BUFFER_STRIDE, w.0)
            }
            Some(Bind::Bytes(b)) if stride != 0 => {
                w.u64(stride).u32(index).u32(b.len() as u32).bytes(b);
                (C_CS_BYTES_STRIDE, w.0)
            }
            _ => bind_cmd(stage, index, bind),
        }
    }

    /// The command that sets the encoder's stage-in region back (a zero region if it set none).
    fn region_cmd(&self) -> (u32, &[u8]) {
        match self.state.get(&C_CS_STAGE_IN_REGION_INDIRECT) {
            Some(b) => (C_CS_STAGE_IN_REGION_INDIRECT, b),
            None => (C_CS_STAGE_IN_REGION, self.state.get(&C_CS_STAGE_IN_REGION).map(Vec::as_slice).unwrap_or(&[0; 48])),
        }
    }
}

/// The wire command that binds `bind` (or nothing) at `(stage, index)`.
fn bind_cmd(stage: u32, index: u32, bind: Option<&Bind>) -> (u32, Vec<u8>) {
    let mut w = Wr::default();
    match (stage, bind) {
        (KERNEL, Some(Bind::Bytes(b))) => {
            w.u32(index).u32(b.len() as u32).bytes(b);
            (C_CS_BYTES, w.0)
        }
        (KERNEL, b) => {
            let (id, off) = match b {
                Some(Bind::Buf(id, off)) => (*id, *off),
                _ => (0, 0),
            };
            w.u64(id).u64(off).u32(index).u32(0);
            (C_CS_BUFFER, w.0)
        }
        (_, Some(Bind::Bytes(b))) => {
            w.u32(stage).u32(index).u32(b.len() as u32).u32(0).bytes(b);
            (C_RE_BYTES, w.0)
        }
        (_, b) => {
            let (id, off) = match b {
                Some(Bind::Buf(id, off)) => (*id, *off),
                _ => (0, 0),
            };
            w.u64(id).u64(off).u32(stage).u32(index);
            (C_RE_BUFFER, w.0)
        }
    }
}

/// Function bitcode that encodes or passes indirect command buffers on the GPU (MSL `command_buffer`,
/// `render_command`, `compute_command`): Apple's front end names the argument type `air.command_buffer` and the
/// encoding intrinsics `air.<call>_render_command` / `air.<call>_compute_command`.
pub(super) fn gpu_encoding(bitcode: &[u8]) -> Option<&'static str> {
    const MARKERS: [&[u8]; 3] = [b"air.command_buffer", b"_render_command", b"_compute_command"];
    MARKERS.iter().find(|m| contains(bitcode, m)).map(|m| std::str::from_utf8(m).unwrap())
}

impl State {
    /// ICB_NEW: the buffer's gpuResourceID (none: a kernel cannot encode into it, see `gpu_encoding`).
    pub(super) fn icb_new(&mut self, id: u64, r: &mut Rd) -> Res<u64> {
        let desc = Desc::read(r)?;
        if self.log {
            eprintln!("mtlvk: indirect command buffer {id:#x}: {desc:?}");
        }
        self.icbs.insert(id, Icb::new(desc));
        Ok(0)
    }

    /// Runs `f` on the indirect command buffers, with the rest of the state beside them.
    pub(super) fn with_icbs<T>(&mut self, f: impl FnOnce(&mut HashMap<u64, Icb>, &mut State) -> T) -> T {
        let mut icbs = std::mem::take(&mut self.icbs);
        let out = f(&mut icbs, self);
        self.icbs = icbs;
        out
    }

    pub(super) fn icb_encode(&mut self, r: &mut Rd) -> Res<()> {
        self.with_icbs(|icbs, names| encode_batch(icbs, r, names))
    }

    pub(super) fn icb_reset(&mut self, r: &mut Rd) -> Res<()> {
        let (id, loc, len) = (r.u64(), r.u64(), r.u64());
        self.icbs.get_mut(&id).ok_or_else(|| format!("no indirect command buffer {id:#x}"))?.reset(loc, len)
    }

    /// Refuses a pipeline whose function encodes indirect command buffers on the GPU, except a kernel whose every
    /// encoding call the build reads back: on the native build Apple's compiled kernel writes Apple's command
    /// layout (tests/metal/native/icb_layout.md, icbgpu.rs), on the plain build the translated kernel writes
    /// metal2vulkan's records (icbm2v.rs).
    pub(super) fn icb_refuse_gpu_encoding(&self, functions: &[u64], kernel: bool) -> Res<()> {
        for &f in functions {
            if f == 0 {
                continue;
            }
            let Ok(d) = self.func(f) else { continue };
            let code = d.function.bitcode();
            let Some(m) = gpu_encoding(code) else { continue };
            let name = self.func_src.get(&f).map_or("?", |(_, n)| n.as_str());
            let native = cfg!(feature = "native-agx");
            if !kernel {
                return Err(format!(
                    "function {name} encodes indirect command buffers on the GPU ({m}): only kernels{}",
                    if native { " on the native build" } else { "" }
                ));
            }
            let unsupported =
                if native { super::icbgpu::unsupported_encoding(code) } else { super::icbm2v::unsupported_encoding(code) };
            if let Some(why) = unsupported {
                return Err(format!("function {name} encodes indirect command buffers on the GPU with {why}: not implemented"));
            }
        }
        Ok(())
    }

    fn icb_get(&self, id: u64, render: bool) -> Res<&Icb> {
        let icb = self.icbs.get(&id).ok_or_else(|| format!("no indirect command buffer {id:#x}"))?;
        if icb.desc.render() != render {
            return Err(format!(
                "indirect command buffer {id:#x} of {} commands executed in a {} encoder",
                if icb.desc.render() { "render" } else { "compute" },
                if render { "render" } else { "compute" }
            ));
        }
        if let Some(e) = icb.broken() {
            return Err(e.clone());
        }
        Ok(icb)
    }

    /// C_RE_EXECUTE_ICB (and the refused C_RE_EXECUTE_ICB_INDIRECT) in a render encoder.
    pub(super) fn icb_execute_render(&self, enc: &mut RenderCommandEncoder, sh: &Shadow, kind: u32, c: &mut Rd) -> Res<()> {
        if kind == C_RE_EXECUTE_ICB_INDIRECT {
            return Err("executeCommandsInBuffer:indirectBuffer: (a GPU-held range) is not implemented".into());
        }
        let (id, loc, len) = (c.u64(), c.u64(), c.u64());
        if c.short {
            return Err("truncated execute".into());
        }
        let icb = self.icb_get(id, true)?;
        let d = icb.desc;
        let range = icb.range(loc, len)?;
        let decoded;
        let cmds = match icb.gpu {
            Some(_) => {
                decoded = self.icb_decode(id, icb, range.clone())?;
                &decoded
            }
            None => &icb.cmds,
        };
        let mut run = |k: u32, body: &[u8]| self.render_command(enc, k, &mut Rd::new(body));
        let mut set_pipeline = false;
        let mut set_binds: BTreeSet<(u32, u32)> = BTreeSet::new();
        let mut set_state: BTreeSet<u32> = BTreeSet::new();
        let mut draws = 0u32;
        for (i, cmd) in cmds.range(range) {
            if let Some(why) = &cmd.refused {
                return Err(format!("indirect command {i} of {id:#x}: {why}"));
            }
            let Some((work, body)) = &cmd.work else { continue };
            if cmd.barrier {
                let mut w = Wr::default();
                w.u64(BARRIER_SCOPES).u32(RENDER_STAGES).u32(RENDER_STAGES);
                run(C_RE_BARRIER, &w.0)?;
            }
            if d.inherits(INHERIT_PIPELINE) {
                if sh.pipeline.is_none() {
                    return Err(format!("indirect command {i} of {id:#x} inherits the pipeline state; the encoder set none"));
                }
            } else {
                let p = cmd.pipeline.ok_or_else(|| format!("indirect command {i} of {id:#x} draws without a pipeline state"))?;
                run(C_RE_PIPELINE, &p.to_le_bytes())?;
                set_pipeline = true;
            }
            if !d.inherits(INHERIT_BUFFERS) {
                for (&(stage, index), &(b, off)) in &cmd.buffers {
                    let (k, body) = bind_cmd(stage, index, Some(&Bind::Buf(b, off)));
                    run(k, &body)?;
                    set_binds.insert((stage, index));
                }
            }
            for (&k, body) in &cmd.state {
                run(k, body)?;
                set_state.insert(k);
            }
            run(*work, body)?;
            draws += 1;
        }
        // Put the encoder back as its own commands left it.
        if set_pipeline {
            if let Some(p) = sh.pipeline {
                run(C_RE_PIPELINE, &p.to_le_bytes())?;
            }
        }
        for (stage, index) in set_binds {
            let (k, body) = bind_cmd(stage, index, sh.binds.get(&(stage, index)));
            run(k, &body)?;
        }
        for k in set_state {
            let default = RENDER_STATE.iter().find(|s| s.0 == k).map(|s| s.2).unwrap_or(&[]);
            run(k, sh.state.get(&k).map(Vec::as_slice).unwrap_or(default))?;
        }
        if self.log || KNOBS.log_passes {
            eprintln!("mtlvk:   executed indirect commands {loc}+{len} of {id:#x}: {draws} draws");
        }
        Ok(())
    }

    /// C_CS_EXECUTE_ICB (and the refused C_CS_EXECUTE_ICB_INDIRECT) in a compute encoder.
    pub(super) fn icb_execute_compute(&self, enc: &mut ComputeCommandEncoder, sh: &Shadow, kind: u32, c: &mut Rd) -> Res<()> {
        if kind == C_CS_EXECUTE_ICB_INDIRECT {
            return Err("executeCommandsInBuffer:indirectBuffer: (a GPU-held range) is not implemented".into());
        }
        let (id, loc, len) = (c.u64(), c.u64(), c.u64());
        if c.short {
            return Err("truncated execute".into());
        }
        let icb = self.icb_get(id, false)?;
        let d = icb.desc;
        let range = icb.range(loc, len)?;
        let decoded;
        let cmds = match icb.gpu {
            Some(_) => {
                decoded = self.icb_decode(id, icb, range.clone())?;
                &decoded
            }
            None => &icb.cmds,
        };
        let mut run = |k: u32, body: &[u8]| match k {
            C_CS_BUFFER_STRIDE..=C_CS_BYTES_STRIDE => self.compute_stride(enc, k, &mut Rd::new(body)).map(|_| ()),
            _ => self.compute_command(enc, k, &mut Rd::new(body)),
        };
        let mut set_pipeline = false;
        let mut set_binds: BTreeSet<(u32, u32)> = BTreeSet::new();
        let mut set_tgmem: BTreeSet<u32> = BTreeSet::new();
        // The stage-in region is a part of the command, which inherits none: one that set none has none, whatever the
        // encoder or the command before it set.
        let mut region = sh.region_cmd();
        let mut dispatches = 0u32;
        for (i, cmd) in cmds.range(range) {
            if let Some(why) = &cmd.refused {
                return Err(format!("indirect command {i} of {id:#x}: {why}"));
            }
            let Some((work, body)) = &cmd.work else { continue };
            // Metal runs a buffer's commands concurrently except across a barrier; mtlvk's dispatches are ordered at
            // least as strictly as the encoder's dispatch type orders its own, and a barrier command waits for
            // everything before it.
            if cmd.barrier {
                run(C_CS_BARRIER, &u64::MAX.to_le_bytes())?;
            }
            if d.inherits(INHERIT_PIPELINE) {
                if sh.pipeline.is_none() {
                    return Err(format!("indirect command {i} of {id:#x} inherits the pipeline state; the encoder set none"));
                }
            } else {
                let p = cmd.pipeline.ok_or_else(|| format!("indirect command {i} of {id:#x} dispatches without a pipeline state"))?;
                run(C_CS_PIPELINE, &p.to_le_bytes())?;
                set_pipeline = true;
            }
            if !d.inherits(INHERIT_BUFFERS) {
                for (&(stage, index), &(b, off)) in &cmd.buffers {
                    let (k, body) = bind_cmd(stage, index, Some(&Bind::Buf(b, off)));
                    run(k, &body)?;
                    set_binds.insert((stage, index));
                }
            }
            for (&index, &len) in &cmd.tgmem {
                let mut w = Wr::default();
                w.u32(len).u32(index);
                run(C_CS_TGMEM, &w.0)?;
                set_tgmem.insert(index);
            }
            let own = cmd.region_cmd();
            if own != region {
                run(own.0, own.1)?;
                region = own;
            }
            run(*work, body)?;
            dispatches += 1;
        }
        if set_pipeline {
            if let Some(p) = sh.pipeline {
                run(C_CS_PIPELINE, &p.to_le_bytes())?;
            }
        }
        for (stage, index) in set_binds {
            let (k, body) = sh.restore_cmd(stage, index);
            run(k, &body)?;
        }
        for index in set_tgmem {
            let mut w = Wr::default();
            w.u32(sh.tgmem.get(&index).copied().unwrap_or(0)).u32(index);
            run(C_CS_TGMEM, &w.0)?;
        }
        if region != sh.region_cmd() {
            let (k, body) = sh.region_cmd();
            run(k, body)?;
        }
        if self.log || KNOBS.log_passes {
            eprintln!("mtlvk:   executed indirect commands {loc}+{len} of {id:#x}: {dispatches} dispatches");
        }
        Ok(())
    }

    /// C_ICB_BLIT_RESET / C_ICB_BLIT_COPY: a blit encoder's reset or copy of commands, applied where the command
    /// buffer runs it (commands before it in this and earlier command buffers read the old contents, as they were
    /// already replayed).
    pub(super) fn icb_blit(&mut self, kind: u32, c: &mut Rd) -> Res<()> {
        if kind == C_ICB_BLIT_RESET {
            let (id, loc, len) = (c.u64(), c.u64(), c.u64());
            return self.icbs.get_mut(&id).ok_or_else(|| format!("no indirect command buffer {id:#x}"))?.reset(loc, len);
        }
        let (src, loc, len, dst, at) = (c.u64(), c.u64(), c.u64(), c.u64(), c.u64());
        if c.short {
            return Err("truncated indirect command copy".into());
        }
        let s = self.icbs.get(&src).ok_or_else(|| format!("no indirect command buffer {src:#x}"))?;
        let r = s.range(loc, len)?;
        let d = self.icbs.get(&dst).ok_or_else(|| format!("no indirect command buffer {dst:#x}"))?;
        let to = d.range(at, len)?;
        // compatible descriptors: everything but the command count
        if (Desc { count: 0, ..d.desc }) != (Desc { count: 0, ..s.desc }) {
            return Err("copy between indirect command buffers of different descriptors".into());
        }
        // The commands `cmds` holds go along; where a buffer is encoded on the GPU, its memory does (icbgpu.rs).
        let mut moved: Vec<Option<Cmd>> = match (&s.gpu, &d.gpu) {
            (Some(_), None) => {
                super::icbgpu::mixes()?;
                let mut decoded = self.icb_decode(src, s, r.clone())?;
                r.clone().map(|i| decoded.remove(&i)).collect()
            }
            _ => r.clone().map(|i| s.cmds.get(&i).cloned()).collect(),
        };
        match (&s.gpu, &d.gpu) {
            (Some(from), Some(gpu)) => gpu.copy_from(from, r, to.start)?,
            (None, Some(_)) => self.with_icbs(|icbs, names| {
                let d = icbs.get_mut(&dst).unwrap();
                d.reset(at, len)?;
                let gpu = d.gpu.as_ref().unwrap();
                for (i, cmd) in to.clone().zip(&mut moved) {
                    if let Some(cmd) = cmd {
                        gpu.put_command(&d.desc, i, cmd, names);
                    }
                }
                Ok::<(), String>(())
            })?,
            _ => {}
        }
        let d = self.icbs.get_mut(&dst).unwrap();
        for (i, cmd) in to.zip(moved) {
            match cmd {
                Some(cmd) => d.cmds.insert(i, cmd),
                None => d.cmds.remove(&i),
            };
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn desc(types: u32, inherit: u32) -> Desc {
        Desc { types, inherit, max_vertex: 4, max_fragment: 4, max_kernel: 4, max_tgmem: 1, count: 8, flags: 0 }
    }

    /// No buffer here is encoded on the GPU: nothing asks for a name.
    struct NoNames;

    impl Names for NoNames {
        fn pipeline(&mut self, id: u64, _: bool) -> Res<u64> {
            Err(format!("pipeline {id:#x}"))
        }
        fn buffer(&self, id: u64) -> Res<u64> {
            Err(format!("buffer {id:#x}"))
        }
    }

    fn entry(w: &mut Wr, icb: u64, index: u32, kind: u32, body: &[u8]) {
        w.u64(icb).u32(index).u32(kind).u32(body.len() as u32).bytes(body);
    }

    #[test]
    fn descriptor_refusals() {
        assert!(desc(T_DRAW, 0).check().is_ok());
        assert!(desc(T_DISPATCH | T_DISPATCH_THREADS, 0).check().is_ok());
        assert!(desc(T_DRAW | T_DISPATCH, 0).check().is_err());
        assert!(desc(T_DRAW_PATCHES, 0).check().is_err());
        assert!(desc(T_MESH_THREADS, 0).check().is_err());
        assert!(desc(0, 0).check().is_err());
        let mut d = desc(T_DRAW, 0);
        d.flags = FLAG_RAY_TRACING;
        assert!(d.check().is_err());
    }

    #[test]
    fn encode_render_commands() {
        let mut icbs = HashMap::new();
        icbs.insert(7, Icb::new(desc(T_DRAW | T_DRAW_INDEXED, INHERIT_PIPELINE)));
        let mut w = Wr::default();
        let mut b = Wr::default();
        b.u64(0x55).u64(16).u32(0).u32(1);
        let mut e = Wr::default();
        entry(&mut e, 7, 2, C_RE_BUFFER, &b.0);
        let mut dr = Wr::default();
        dr.u32(3).u32(0).u32(6).u32(2).u32(1).u32(0);
        entry(&mut e, 7, 2, C_RE_DRAW, &dr.0);
        // a pipeline in an inheriting buffer: refused on execution
        entry(&mut e, 7, 3, C_RE_PIPELINE, &9u64.to_le_bytes());
        // a buffer past the bind count
        let mut b5 = Wr::default();
        b5.u64(0x55).u64(0).u32(1).u32(4);
        entry(&mut e, 7, 4, C_RE_BUFFER, &b5.0);
        w.u32(4).u32(0).bytes(&e.0);
        encode_batch(&mut icbs, &mut Rd::new(&w.0), &mut NoNames).unwrap();
        let icb = &icbs[&7];
        let c2 = &icb.cmds[&2];
        assert_eq!(c2.buffers.get(&(0, 1)), Some(&(0x55, 16)));
        assert_eq!(c2.work.as_ref().map(|w| w.0), Some(C_RE_DRAW));
        assert!(c2.refused.is_none());
        assert!(icb.cmds[&3].refused.is_some());
        assert!(icb.cmds[&4].refused.is_some());
        // a barrier, set and cleared
        let mut icb = icbs.remove(&7).unwrap();
        icb.encode(2, C_CS_BARRIER, &[], &mut NoNames);
        assert!(icb.cmds[&2].barrier && icb.cmds[&2].refused.is_none());
        icb.encode(2, C_ICB_CLEAR_BARRIER, &[], &mut NoNames);
        assert!(!icb.cmds[&2].barrier);
        // reset of one command and of a range
        icb.encode(2, C_ICB_RESET_CMD, &[], &mut NoNames);
        assert!(!icb.cmds.contains_key(&2));
        icb.reset(3, 2).unwrap();
        assert!(icb.cmds.is_empty());
        assert!(icb.reset(7, 2).is_err());
    }

    #[test]
    fn encode_compute_commands() {
        let mut icb = Icb::new(desc(T_DISPATCH, 0));
        let mut d = Wr::default();
        d.u32(0).u32(0).u64(64).u64(1).u64(1).u64(32).u64(1).u64(1);
        icb.encode(0, C_CS_DISPATCH, &d.0, &mut NoNames); // dispatchThreads: not in the types
        assert!(icb.cmds[&0].refused.is_some());
        let mut d = Wr::default();
        d.u32(1).u32(0).u64(2).u64(1).u64(1).u64(32).u64(1).u64(1);
        icb.encode(1, C_CS_DISPATCH, &d.0, &mut NoNames);
        icb.encode(1, C_CS_PIPELINE, &5u64.to_le_bytes(), &mut NoNames);
        icb.encode(1, C_CS_BARRIER, &[], &mut NoNames);
        let mut t = Wr::default();
        t.u32(256).u32(0);
        icb.encode(1, C_CS_TGMEM, &t.0, &mut NoNames);
        let c = &icb.cmds[&1];
        assert!(c.refused.is_none() && c.barrier && c.pipeline == Some(5) && c.tgmem[&0] == 256);
        icb.encode(1, C_ICB_CLEAR_BARRIER, &[], &mut NoNames);
        assert!(!icb.cmds[&1].barrier);
        icb.encode(1, C_RE_CULL, &[0; 8], &mut NoNames);
        assert!(icb.cmds[&1].refused.is_some());
        icb.encode(9, C_CS_BARRIER, &[], &mut NoNames);
        assert!(icb.broken().is_some());
    }

    #[test]
    fn shadow_and_restore_records() {
        let mut sh = Shadow::default();
        let mut b = Wr::default();
        b.u64(0x10).u64(8).u32(1).u32(0);
        sh.render(C_RE_BUFFER, &b.0);
        let mut o = Wr::default();
        o.u64(32).u32(1).u32(0);
        sh.render(C_RE_BUFFER_OFFSET, &o.0);
        assert_eq!(sh.binds[&(1, 0)], Bind::Buf(0x10, 32));
        let mut by = Wr::default();
        by.u32(0).u32(2).u32(4).u32(0).bytes(&[1, 2, 3, 4]);
        sh.render(C_RE_BYTES, &by.0);
        let (k, body) = bind_cmd(0, 2, sh.binds.get(&(0, 2)));
        assert_eq!(k, C_RE_BYTES);
        assert_eq!(body, by.0);
        let (k, body) = bind_cmd(1, 0, sh.binds.get(&(1, 0)));
        assert_eq!(k, C_RE_BUFFER);
        let mut want = Wr::default();
        want.u64(0x10).u64(32).u32(1).u32(0);
        assert_eq!(body, want.0);
        let (k, body) = bind_cmd(KERNEL, 3, None);
        assert_eq!(k, C_CS_BUFFER);
        assert_eq!(body.len(), 24);
        // a kernel bind is put back with its attributeStride, and the region in its form
        let mut kb = Wr::default();
        kb.u64(0x20).u64(0).u64(12).u32(4).u32(0);
        sh.compute(C_CS_BUFFER, &Wr::default().u64(0x20).u64(0).u32(4).u32(0).0);
        sh.compute_stride(C_CS_BUFFER_STRIDE, &kb.0);
        assert_eq!(sh.restore_cmd(KERNEL, 4), (C_CS_BUFFER_STRIDE, kb.0.clone()));
        let mut ks = Wr::default();
        ks.u64(16).u32(5).u32(4).bytes(&[9, 9, 9, 9]);
        sh.compute(C_CS_BYTES, &Wr::default().u32(5).u32(4).bytes(&[9, 9, 9, 9]).0);
        sh.compute_stride(C_CS_BYTES_STRIDE, &ks.0);
        assert_eq!(sh.restore_cmd(KERNEL, 5), (C_CS_BYTES_STRIDE, ks.0.clone()));
        sh.compute(C_CS_BYTES, &Wr::default().u32(5).u32(4).bytes(&[1, 1, 1, 1]).0);
        assert_eq!(sh.restore_cmd(KERNEL, 5).0, C_CS_BYTES);
        sh.compute(C_CS_BUFFER_OFFSET, &Wr::default().u64(8).u32(4).u32(0).0);
        assert_eq!(sh.restore_cmd(KERNEL, 4).0, C_CS_BUFFER);
        assert_eq!(sh.region_cmd(), (C_CS_STAGE_IN_REGION, &[0u8; 48][..]));
        let mut ri = Wr::default();
        ri.u64(0x30).u64(16);
        sh.compute(C_CS_STAGE_IN_REGION_INDIRECT, &ri.0);
        assert_eq!(sh.region_cmd(), (C_CS_STAGE_IN_REGION_INDIRECT, &ri.0[..]));
        let rd = [1u8; 48];
        sh.compute(C_CS_STAGE_IN_REGION, &rd);
        assert_eq!(sh.region_cmd(), (C_CS_STAGE_IN_REGION, &rd[..]));
        sh.begin();
        assert!(sh.binds.is_empty() && sh.pipeline.is_none());
    }

    #[test]
    fn gpu_encoding_marker() {
        assert_eq!(gpu_encoding(b"..air.draw_primitives_render_command.."), Some("_render_command"));
        assert_eq!(gpu_encoding(b"xx air.command_buffer yy"), Some("air.command_buffer"));
        assert_eq!(gpu_encoding(b"air.buffer air.read"), None);
    }
}
