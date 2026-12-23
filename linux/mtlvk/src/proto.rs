//! The VKMTL wire protocol as mtlvk uses it, from host/metalhostd/vkmtl_proto.h. Keep the two in step.

pub const REPLY: u32 = 0x8000_0000;

pub const HELLO: u32 = 1;
pub const BUF_NEW: u32 = 2;
pub const OBJ_DEL: u32 = 3;
pub const TEX_NEW: u32 = 4;
pub const TEX_REPLACE: u32 = 5;
pub const TEX_GETBYTES: u32 = 6;
pub const QUEUE_NEW: u32 = 7;
pub const CB_COMMIT: u32 = 8;
pub const EVENT_NEW: u32 = 9;
pub const EVENT_SET: u32 = 10;
pub const EVENT_GET: u32 = 11;
pub const BUF_WRITE: u32 = 12;
pub const BUF_READ: u32 = 13;
pub const SYNC: u32 = 14;
pub const LIB_NEW: u32 = 15;
pub const FUNC_NEW: u32 = 16;
pub const CPS_NEW: u32 = 17;
pub const SAMPLER_NEW: u32 = 18;
pub const RPS_NEW: u32 = 19;
pub const DSS_NEW: u32 = 20;
pub const TEX_NEW_BUF: u32 = 21;
pub const TEX_VIEW: u32 = 22;
/// `{vkmtl_texdesc}` -> `{u32 holds}`: 1 where the device holds a texture of the descriptor in its pixel format's own
/// Vulkan format (`Device::holds_texture_directly`, the plan TEX_NEW's make takes, with nothing made), else 0. The
/// client keeps ETC2 and EAC blocks only where it answers 1, and decodes them otherwise. Sent only where HELLO offered
/// FEATURE_FMT_HOLDS: an older mtlvk does not answer an op it does not know.
pub const FMT_HOLDS: u32 = 130;
/// {u64 wait, u64 event, u64 value} (no reply): one EV_EVENT once the event's signaled value reaches `value`. The client
/// numbers its waits; only where HELLO offered FEATURE_EVENT_WAIT (conn/waits.rs).
pub const EVENT_WAIT: u32 = 131;
/// {u64 wait} (no reply): the wait ends without its EV_EVENT, unless that is already on its way.
pub const EVENT_WAIT_CANCEL: u32 = 132;
/// {u64 queue} (no reply): the app the queue is of is gone. Its command buffers that wait for an event or for others
/// before them end now, with EV_CB_DONE and an error, and nothing in them from the wait on runs; what is at the GPU, a
/// part before the wait too, runs to its end. Only where HELLO offered FEATURE_QUEUE_ABANDON.
pub const QUEUE_ABANDON: u32 = 133;
/// conn/tile.rs `State::tile_rps_new`: its answer carries the size of the function's explicit imageblock struct
pub const TILE_RPS_NEW: u32 = 45;
// x86Sim ftab (requests 50-59): a compute state with linked functions, and its visible function tables
pub const CPS_NEW_LINKED: u32 = 50;
pub const VFT_NEW: u32 = 51;
pub const VFT_SET: u32 = 52;
/// {u32 stage (1: fragment), u32 n, n x u64 function}: the linked functions of the next RPS_NEW's
/// fragment function -> {i32 status, u32 pad}; refused: {-1, 0, u32 errLen, err}.
pub const RPS_LINKED: u32 = 53;
/// {u64 table, u64 renderPipelineState, u32 stage (1), u32 count} -> {i32 status, u32 pad, u64 gpuResourceID}.
pub const VFT_NEW_RENDER: u32 = 54;
// x86Sim Metal 4 link (requests 70-72; conn/ftab.rs): every list of MTLLinkedFunctions, as metalhostd
// sends them for a pipeline it makes (CPS_NEW_LINKED and RPS_LINKED carry `functions` only).
/// {u64 id, u64 function, u32 maxTotalThreadsPerThreadgroup, u32 tgSizeIsMultipleOfTEW, vkmtl_linked,
/// [CPS_NEW's optional stage input block]} -> as CPS_NEW. `vkmtl_linked` is {u32 nFunctions, u32 nPrivate,
/// u32 nBinary, u32 nGroups, (nFunctions + nPrivate + nBinary) x u64 function, nGroups x {u32 count,
/// u32 nameLen, name[nameLen], count x u64 function}}.
pub const CPS_LINK: u32 = 70;
/// {u64 renderPipelineState, u32 stage (1: fragment), u32 pad, vkmtl_linked}: the linked functions of
/// the RPS_NEW of that id -> {i32 status, u32 pad, u32 errLen, err}.
pub const RPS_LINK: u32 = 71;
/// {u32 n (<= 32), u32 pad, n x u64 function} -> {i32 status, u32 reach}: bit i set when function i
/// takes a function table (conn/ftab.rs `reaches_tables`). Refused: {-1, 0, u32 errLen, err}.
pub const LINK_REACH: u32 = 72;
// Indirect command buffers (conn/icb.rs): requests 23-29 are this lane's.
/// {u64 id, vkmtl_icbdesc} -> {i32 status, u32 pad, u64 gpuResourceID, u32 errLen, err}
pub const ICB_NEW: u32 = 23;
/// {u32 count, u32 pad, count x {u64 icb, u32 index, u32 kind, u32 size, body[size]}}: CPU encoding of commands.
pub const ICB_ENCODE: u32 = 24;
/// {u64 icb, u64 location, u64 length}: resetWithRange:.
pub const ICB_RESET: u32 = 25;
/// {u64 icb} -> {i32 status, u32 pad, u64 gpuResourceID, u32 errLen, err}: the buffer is encoded by kernels on the
/// GPU (conn/icbgpu.rs); argument buffers name it by the resource ID in the reply.
pub const ICB_GPU: u32 = 26;
/// {u64 pipeline, u32 kind (0 compute, 1 render), u32 pad} -> as ICB_GPU: the pipeline's gpuResourceID, for
/// `set_*_pipeline_state` in an encoding kernel (made with supportIndirectCommandBuffers).
pub const PSO_RID: u32 = 27;

pub const AS_SIZES: u32 = 35;
pub const AS_NEW: u32 = 36;
pub const AS_RESOURCE_ID: u32 = 37;
/// {u64 id, u64 computePipelineState, u32 functionCount, u32 zero} -> {i32 status, u32 zero, u64 gpuResourceID}:
/// newIntersectionFunctionTableWithDescriptor: (conn/rt.rs).
pub const IFT_NEW: u32 = 38;
/// {u64 id, u32 first, u32 count, u64 functions[count]} -> {i32 status, u32 zero}: setFunction(s): with
/// functionHandleWithFunction: of each function object id (0: nil).
pub const IFT_SET: u32 = 39;
/// {u64 id, u64 buffer (0: nil), u64 offset, u32 index, u32 zero} -> {i32 status, u32 zero}: setBuffer:offset:atIndex:.
pub const IFT_SET_BUFFER: u32 = 40;

// Metal 4 sparse (conn/sparse.rs; vkmtl_proto.h): requests 76-79, commands 95-96, only where HELLO offered
// FEATURE_SPARSE.
/// {u64 id, u64 size, u32 pageSize, u32 kind (1 sparse heap: mtlvk hands out pages; 2 placement heap)}
/// -> {i32 status, u32 pad, err}: a heap's pool of pages.
pub const SPARSE_POOL_NEW: u32 = 76;
/// {u64 id, u32 pageSize, u32 pad, texdesc} -> {i32 status, u32 firstMipmapInTail, u64 gpuResourceID,
/// u64 tailSizeInBytes, u32 tile[3], u32 pad, err}: a sparse texture, unmapped.
pub const SPARSE_TEX_NEW: u32 = 77;
/// {u64 id, u64 length, u64 options, u32 pageSize, u32 pad} -> {i32 status, u32 pad, u64 gpuAddress, err}: a
/// placement sparse buffer, unmapped.
pub const SPARSE_BUF_NEW: u32 = 78;
/// {u64 pool} -> {i32 status, u32 pad, u64 usedBytes}: a sparse heap's pages in use.
pub const SPARSE_POOL_USED: u32 = 79;
/// A texture's mapping change, between encoders (vkmtl_proto.h): {u32 op, u32 mode, u64 texture, u64 pool,
/// u64 source, u32 level, u32 slice, u32 srcLevel, u32 srcSlice, u64 region[6], u64 origin[3], u64 page,
/// u64 indirectOffset}; op 1 update, 2 copy, 3 move, 4 indirect.
pub const C_SPARSE_TEXTURE: u32 = 95;
/// A placement sparse buffer's mapping change: {u32 op, u32 mode, u64 buffer, u64 pool, u64 source, u64 start,
/// u64 count, u64 offset}; op 1 update, 2 copy.
pub const C_SPARSE_BUFFER: u32 = 96;

/// {u64 cb, u32 status, u32 error, f64 start, f64 end}, for a failed one then {u32 code, u32 command, u32 len, u32 0, text}
/// (conn/failed.rs).
pub const EV_CB_DONE: u32 = 100;
/// {u64 wait, u64 value (the event's), u32 status (EVENT_*), u32 pad}: an EVENT_WAIT's one answer.
pub const EV_EVENT: u32 = 101;
/// The value was reached.
pub const EVENT_MET: u32 = 1;
/// The event is gone (deleted, or never made): the value never comes.
pub const EVENT_GONE: u32 = 2;

// Mesh and tessellation (conn/mesh.rs, conn/tess.rs). Requests 60..=69, render commands 75..=84; RPS_NEW's
// tessellation block (conn/tess.rs).
pub const MESH_RPS_NEW: u32 = 60;
pub const C_RE_MESH_BUFFER: u32 = 75;
pub const C_RE_MESH_BUFFER_OFFSET: u32 = 76;
pub const C_RE_MESH_BYTES: u32 = 77;
pub const C_RE_DRAW_MESH_THREADGROUPS: u32 = 78;
pub const C_RE_DRAW_MESH_THREADS: u32 = 79;
pub const C_RE_DRAW_MESH_INDIRECT: u32 = 80;
pub const C_RE_TESS_FACTOR_BUFFER: u32 = 81;
pub const C_RE_DRAW_PATCHES: u32 = 82;
pub const C_RE_DRAW_INDEXED_PATCHES: u32 = 83;
/// {f32 scale, u32 pad}: setTessellationFactorScale: (conn/tess.rs).
pub const C_RE_TESS_FACTOR_SCALE: u32 = 84;
pub const C_RE_MESH_FIRST: u32 = C_RE_MESH_BUFFER;
pub const C_RE_MESH_LAST: u32 = C_RE_TESS_FACTOR_SCALE;
/// The stage field of the mesh buffer commands: the object or the mesh function's table.
pub const MESH_STAGE_OBJECT: u32 = 2;
pub const MESH_STAGE_MESH: u32 = 3;
/// {u32 len, text}: the simulator client used a render encoder call that is not carried (metalhostd's mesh
/// stream, host/simshim/compat/simshim_meshstream.h): the command buffer fails with the text, none of its work runs.
pub const C_RE_REFUSE: u32 = 94;
// Mesh and tile render pipelines from the MTL4 compiler and the tile stage of render encoders (conn/tile.rs; Metal 4
// lane "pipes": requests 80..=82, render commands 98..=99).
/// {u32 width, u32 height}: dispatchThreadsPerTile: with the bound tile render pipeline.
pub const C_RE_DISPATCH_TILE: u32 = 98;
/// {u32 stage (MESH_STAGE_OBJECT or TILE_STAGE), u32 index, u32 length, u32 offset}: setObjectThreadgroupMemoryLength:atIndex:
/// (offset 0) and setThreadgroupMemoryLength:offset:atIndex: (the tile stage).
pub const C_RE_TGMEM: u32 = 99;
/// The stage field of C_RE_BUFFER / _BUFFER_OFFSET / _BYTES / _TEXTURE / _SAMPLER sent for setTile*.
pub const TILE_STAGE: u32 = 4;

pub const C_COPY_BB: u32 = 1;
pub const C_COPY_BT: u32 = 2;
pub const C_COPY_TB: u32 = 3;
pub const C_COPY_TT: u32 = 4;
pub const C_FILL: u32 = 5;
pub const C_MIPMAPS: u32 = 6;
pub const C_RENDER_PASS: u32 = 7;
pub const C_RENDER_PASS_TILE: u32 = 112;
// Occlusion queries (conn/visibility.rs). Only sent where HELLO offered FEATURE_VISIBILITY.
/// {u64 buffer, u32 MTLVisibilityResultType, u32 goes on}: the visibilityResultBuffer of the render pass that comes next.
pub const C_VISIBILITY_BUFFER: u32 = 113;
/// {u64 offset, u32 MTLVisibilityResultMode, u32 pad}: setVisibilityResultMode:offset:, among a pass's commands.
pub const C_RE_VISIBILITY: u32 = 114;
pub const C_SIGNAL: u32 = 8;
/// {u64 event, u64 value, u64 limit in ns (0 or left out: none)}: past the limit the command buffer ends with
/// MTLCommandBufferErrorTimeout.
pub const C_WAIT: u32 = 9;
pub const C_CS_BEGIN: u32 = 10;
pub const C_CS_PIPELINE: u32 = 11;
pub const C_CS_BUFFER: u32 = 12;
pub const C_CS_BYTES: u32 = 13;
pub const C_CS_TEXTURE: u32 = 14;
pub const C_CS_SAMPLER: u32 = 15;
pub const C_CS_TGMEM: u32 = 16;
pub const C_CS_DISPATCH: u32 = 17;
pub const C_CS_BARRIER: u32 = 18;
pub const C_CS_USE: u32 = 19;
pub const C_CS_END: u32 = 20;
pub const C_CS_BUFFER_OFFSET: u32 = 21;
pub const C_CS_DISPATCH_INDIRECT: u32 = 22;
pub const C_CS_STAGE_IN_REGION: u32 = 23;
/// The last compute encoder command: a new one takes the next number and moves this.
pub const C_CS_LAST: u32 = C_CS_STAGE_IN_REGION;
// x86Sim ftab (compute commands 27-29): setVisibleFunctionTable:atBufferIndex:
pub const C_CS_VFT: u32 = 27;
/// {u64 table, u32 stage (1), u32 index}: setFragmentVisibleFunctionTable:atBufferIndex:.
pub const C_RE_VFT: u32 = 28;
// Indirect command buffers (conn/icb.rs), compute commands 24-26 (outside C_CS_PIPELINE..=C_CS_LAST: matched
// on their own).
/// {u64 icb, u64 location, u64 length}: executeCommandsInBuffer:withRange: in a compute encoder.
pub const C_CS_EXECUTE_ICB: u32 = 24;
/// {u64 icb, u64 rangeBuffer, u64 rangeOffset}: executeCommandsInBuffer:indirectBuffer:indirectBufferOffset: (refused).
pub const C_CS_EXECUTE_ICB_INDIRECT: u32 = 25;
/// ICB_ENCODE only: {} clearBarrier of a compute command (C_CS_BARRIER there is setBarrier).
pub const C_ICB_CLEAR_BARRIER: u32 = 26;
// x86Sim: binds with an attribute stride (conn/stride.rs), commands 85-90, matched on their own. The stride is a u64:
// MTLAttributeStrideStatic (NSUIntegerMax) included.
/// {u64 buffer (0: unbind), u64 offset, u64 stride, u32 index, u32 pad}: setBuffer:offset:attributeStride:atIndex:.
pub const C_CS_BUFFER_STRIDE: u32 = 85;
/// {u64 offset, u64 stride, u32 index, u32 pad}: setBufferOffset:attributeStride:atIndex:.
pub const C_CS_BUFFER_OFFSET_STRIDE: u32 = 86;
/// {u64 stride, u32 index, u32 len, bytes[len]}: setBytes:length:attributeStride:atIndex:.
pub const C_CS_BYTES_STRIDE: u32 = 87;
/// {u64 buffer (0: unbind), u64 offset, u64 stride, u32 index, u32 pad}: setVertexBuffer:offset:attributeStride:atIndex:.
pub const C_RE_BUFFER_STRIDE: u32 = 88;
/// {u64 offset, u64 stride, u32 index, u32 pad}: setVertexBufferOffset:attributeStride:atIndex:.
pub const C_RE_BUFFER_OFFSET_STRIDE: u32 = 89;
/// {u64 stride, u32 index, u32 len, bytes[len]}: setVertexBytes:length:attributeStride:atIndex:.
pub const C_RE_BYTES_STRIDE: u32 = 90;
/// {u64 buffer, u64 offset}: setStageInRegionWithIndirectBuffer:indirectBufferOffset: (MTLStageInRegionIndirectArguments, read
/// by the GPU at each later dispatch). A compute encoder command, matched beside C_CS_PIPELINE..=C_CS_LAST.
pub const C_CS_STAGE_IN_REGION_INDIRECT: u32 = 91;
/// {u32 width, u32 height}: setImageblockWidth:height:, the imageblock size of later dispatches. A compute
/// encoder command, matched beside C_CS_PIPELINE..=C_CS_LAST.
pub const C_CS_IMAGEBLOCK: u32 = 92;
/// {u64 scope (MTLBarrierScope), u32 after, u32 before (MTLRenderStages)}: a render encoder's
/// memoryBarrierWithScope:afterStages:beforeStages: (the client sends memoryBarrierWithResources: and textureBarrier as
/// it too). Only to an mtlvk whose HELLO offered FEATURE_RE_BARRIER. The Metal 4 lane owns commands 93..=99.
pub const C_RE_BARRIER: u32 = 97;
/// {u64 after, u64 before (MTLStages)}: barrierAfterQueueStages:beforeStages:, among the commands of the encoder the
/// client encoded it in (a blit encoder's among its copies): the work of `before` encoded after it waits for the work of
/// `after` that earlier encoders encoded. Only to an mtlvk whose HELLO offered FEATURE_QUEUE_BARRIER.
pub const C_QUEUE_BARRIER: u32 = 100;
pub const C_RE_PIPELINE: u32 = 30;
pub const C_RE_BUFFER: u32 = 31;
pub const C_RE_BYTES: u32 = 32;
pub const C_RE_TEXTURE: u32 = 33;
pub const C_RE_SAMPLER: u32 = 34;
pub const C_RE_BUFFER_OFFSET: u32 = 35;
pub const C_RE_VIEWPORT: u32 = 36;
pub const C_RE_SCISSOR: u32 = 37;
pub const C_RE_CULL: u32 = 38;
pub const C_RE_WINDING: u32 = 39;
pub const C_RE_FILL: u32 = 40;
pub const C_RE_DEPTH_BIAS: u32 = 41;
pub const C_RE_STENCIL_REF: u32 = 42;
pub const C_RE_BLEND_COLOR: u32 = 43;
pub const C_RE_DSS: u32 = 44;
pub const C_RE_DEPTH_CLIP: u32 = 45;
pub const C_RE_DRAW: u32 = 46;
pub const C_RE_DRAW_INDEXED: u32 = 47;
pub const C_RE_END: u32 = 48;
pub const C_RE_USE: u32 = 49;
pub const C_RE_DRAW_INDIRECT: u32 = 50;
pub const C_RE_DRAW_INDEXED_INDIRECT: u32 = 51;
pub const C_RE_VIEWPORTS: u32 = 52;
pub const C_RE_SCISSORS: u32 = 53;
/// The last render encoder command: a new one takes the next number and moves this.
pub const C_RE_LAST: u32 = C_RE_SCISSORS;
// Indirect command buffers (conn/icb.rs), render commands 54-59 (outside C_RE_PIPELINE..=C_RE_LAST: matched on
// their own).
/// {u64 icb, u64 location, u64 length}: executeCommandsInBuffer:withRange: in a render encoder.
pub const C_RE_EXECUTE_ICB: u32 = 54;
/// {u64 icb, u64 rangeBuffer, u64 rangeOffset}: executeCommandsInBuffer:indirectBuffer:indirectBufferOffset: (refused).
pub const C_RE_EXECUTE_ICB_INDIRECT: u32 = 55;
/// ICB_ENCODE only: {} reset of one command.
pub const C_ICB_RESET_CMD: u32 = 56;
/// ICB_ENCODE only: {u32 len, text}: the shim met a call it does not carry; executing the command fails.
pub const C_ICB_REFUSE: u32 = 57;
/// Blit: {u64 icb, u64 location, u64 length}: resetCommandsInBuffer:withRange: (in command buffer order).
pub const C_ICB_BLIT_RESET: u32 = 58;
/// Blit: {u64 src, u64 srcLocation, u64 length, u64 dst, u64 dstIndex}: copyIndirectCommandBuffer:sourceRange:...
pub const C_ICB_BLIT_COPY: u32 = 59;
/// {u32 count, u32 pad, u64 ids[count]}: buffers and textures the command buffer's shaders may reach without a
/// command naming them (an argument buffer's, a used heap's). Only sent where HELLO offered FEATURE_TOUCH.
pub const C_TOUCH: u32 = 60;
pub const C_AS_BEGIN: u32 = 61;
pub const C_AS_BUILD: u32 = 62;
pub const C_AS_REFIT: u32 = 63;
pub const C_AS_COPY: u32 = 64;
pub const C_AS_END: u32 = 65;
pub const C_CS_AS: u32 = 66;
pub const C_CS_IFT: u32 = 67;

/// HELLO's reply ends with a u32 of these: what this mtlvk takes beyond version 1 of the protocol.
pub const FEATURE_TOUCH: u32 = 1;
/// ICB_NEW / ICB_ENCODE / ICB_RESET and the C_*_ICB commands (conn/icb.rs).
pub const FEATURE_ICB: u32 = 2;
pub const FEATURE_AS: u32 = 4;
/// This mtlvk runs Metal natively on Apple's GPU (`--features native-agx`): the client answers the
/// device queries Apple's GPUs answer, e.g. 16-byte texture-buffer and linear texture alignments.
pub const FEATURE_NATIVE_AGX: u32 = 8;
/// C_RE_BARRIER (the Metal 4 lane's bits are 0x100..=0x8000).
pub const FEATURE_RE_BARRIER: u32 = 0x200;
/// Sparse textures, buffers and heaps' pools: SPARSE_* requests and C_SPARSE_* commands (conn/sparse.rs).
pub const FEATURE_SPARSE: u32 = 0x100;
/// GPU timestamps for Metal 4 counter heaps: TS_INFO (73) and C_TIMESTAMP (93), `conn/timestamp.rs`.
pub const FEATURE_TIMESTAMPS: u32 = 0x400;
/// C_QUEUE_BARRIER (100): barrierAfterQueueStages:beforeStages: (`metal2vulkan_runtime::Stages`).
pub const FEATURE_QUEUE_BARRIER: u32 = 0x2000;
/// LINK_REACH (72): which functions take a function table.
pub const FEATURE_LINK_REACH: u32 = 0x4000;
/// FMT_HOLDS (mtl4ml's HELLO bit in modern's WIRE-NUMBERS).
pub const FEATURE_FMT_HOLDS: u32 = 0x10;
/// EVENT_WAIT, EVENT_WAIT_CANCEL and EV_EVENT.
pub const FEATURE_EVENT_WAIT: u32 = 0x20;
/// C_VISIBILITY_BUFFER and C_RE_VISIBILITY.
pub const FEATURE_VISIBILITY: u32 = 0x40;
/// QUEUE_ABANDON.
pub const FEATURE_QUEUE_ABANDON: u32 = 0x80;

/// HELLO's reply then has the feature profile and a u32 of these: what the GPU offers for the client's answers to an
/// app's device queries (offers.rs).
/// Every BC format, sampled and filtered: supportsBCTextureCompression
pub const OFFERS_BC: u32 = 1;
/// R32, RG32 and RGBA32 float filtered: supports32BitFloatFiltering
pub const OFFERS_FLOAT32_FILTER: u32 = 2;
/// [[barycentric_coord]]: supportsShaderBarycentricCoordinates
pub const OFFERS_BARYCENTRIC: u32 = 4;
/// calculate_clamped_lod and calculate_unclamped_lod: supportsQueryTextureLOD
pub const OFFERS_QUERY_LOD: u32 = 8;
/// interpolant<>: supportsPullModelInterpolation
pub const OFFERS_PULL_MODEL: u32 = 16;
/// 4 samples of the 32-bit float and integer colour formats: supports32BitMSAA
pub const OFFERS_MSAA32: u32 = 32;
/// A pass with several samples a pixel has 48 KB of tile memory, not 32 (offers.rs `tile_memory`): a render encoder's
/// tileWidth and tileHeight
pub const OFFERS_TILE_48K: u32 = 64;
/// It has 64 KB; OFFERS_TILE_48K is set too
pub const OFFERS_TILE_64K: u32 = 128;

pub const MAX_COLOR: usize = 8;

/// Little-endian reader over a message payload. Reads past the end yield zeros (and set `short`).
pub struct Rd<'a> {
    pub b: &'a [u8],
    pub at: usize,
    pub short: bool,
}

impl<'a> Rd<'a> {
    pub fn new(b: &'a [u8]) -> Self {
        Rd { b, at: 0, short: false }
    }
    #[inline]
    pub fn bytes(&mut self, n: usize) -> &'a [u8] {
        // (n comes from the wire: compared so that a huge n cannot overflow)
        if n > self.b.len() - self.at {
            self.short = true;
            self.at = self.b.len();
            return &[];
        }
        let s = &self.b[self.at..self.at + n];
        self.at += n;
        s
    }
    #[inline(always)]
    pub fn u32(&mut self) -> u32 {
        u32::from_le_bytes(self.array())
    }
    #[inline(always)]
    pub fn u64(&mut self) -> u64 {
        u64::from_le_bytes(self.array())
    }
    /// The next N bytes, or zeros past the end. Always inlined, as its callers are: a draw reads some twenty numbers.
    #[inline(always)]
    fn array<const N: usize>(&mut self) -> [u8; N] {
        match self.b.get(self.at..).and_then(<[u8]>::first_chunk) {
            Some(s) => {
                self.at += N;
                *s
            }
            None => {
                self.short = true;
                self.at = self.b.len();
                [0; N]
            }
        }
    }
    pub fn f64(&mut self) -> f64 {
        f64::from_bits(self.u64())
    }
    pub fn i32(&mut self) -> i32 {
        self.u32() as i32
    }
    pub fn f32(&mut self) -> f32 {
        f32::from_bits(self.u32())
    }
    pub fn rest(&mut self) -> &'a [u8] {
        let s = &self.b[self.at..];
        self.at = self.b.len();
        s
    }
}

/// Little-endian writer.
#[derive(Default)]
pub struct Wr(pub Vec<u8>);

impl Wr {
    pub fn u32(&mut self, v: u32) -> &mut Self {
        self.0.extend_from_slice(&v.to_le_bytes());
        self
    }
    pub fn i32(&mut self, v: i32) -> &mut Self {
        self.0.extend_from_slice(&v.to_le_bytes());
        self
    }
    pub fn u64(&mut self, v: u64) -> &mut Self {
        self.0.extend_from_slice(&v.to_le_bytes());
        self
    }
    pub fn f64(&mut self, v: f64) -> &mut Self {
        self.u64(v.to_bits())
    }
    pub fn bytes(&mut self, v: &[u8]) -> &mut Self {
        self.0.extend_from_slice(v);
        self
    }
    /// {u32 len, text}
    pub fn text(&mut self, v: &str) -> &mut Self {
        self.u32(v.len() as u32).bytes(v.as_bytes())
    }
}
