// VKMTL wire protocol: metalhostd (Darling, our MTLDevice classes) <-> mtlvk (native Linux, Vulkan).
// One AF_UNIX stream connection per metalhostd process. All integers little-endian, fields naturally
// aligned, no padding beyond what is written here. linux/mtlvk/src/proto.rs mirrors this file.
//
// Every message: vkmtl_hdr + `size` payload bytes. Requests that expect a reply carry a nonzero seq;
// the reply has op | VKMTL_REPLY and the same seq. Messages without reply are processed in order, so a
// later request observes earlier ones. mtlvk also sends unsolicited events (seq 0): VKMTL_EV_*.
// File descriptors (memfds of buffer memory) travel as SCM_RIGHTS on the sendmsg of their message.
#ifndef VKMTL_PROTO_H
#define VKMTL_PROTO_H
#include <stdint.h>

#define VKMTL_SOCKET_DEFAULT "/tmp/x86sim-mtlvk.sock"
// 2: the client reports what its command buffers reach without naming it (VKMTL_C_TOUCH) where mtlvk takes it;
// mtlvk copies every mirror around each command buffer of a version 1 client
#define VKMTL_VERSION 2
// HELLO's reply ends with a u32 of these (an older mtlvk sends none): what it takes beyond version 1
#define VKMTL_FEATURE_TOUCH 1u
// indirect command buffers: VKMTL_ICB_NEW / _ENCODE / _RESET and the VKMTL_C_*ICB* commands (linux/mtlvk/src/conn/icb.rs)
#define VKMTL_FEATURE_ICB 2u
#define VKMTL_FEATURE_AS 4u
// mtlvk runs Metal natively on Apple's GPU: answer the device queries Apple's GPUs answer
#define VKMTL_FEATURE_NATIVE_AGX 8u
// VKMTL_FMT_HOLDS (mtl4ml's HELLO bit in modern's WIRE-NUMBERS)
#define VKMTL_FEATURE_FMT_HOLDS 0x10u
// VKMTL_EVENT_WAIT, VKMTL_EVENT_WAIT_CANCEL and VKMTL_EV_EVENT
#define VKMTL_FEATURE_EVENT_WAIT 0x20u
// occlusion queries: VKMTL_C_VISIBILITY_BUFFER and VKMTL_C_RE_VISIBILITY (linux/mtlvk/src/conn/visibility.rs)
#define VKMTL_FEATURE_VISIBILITY 0x40u
// VKMTL_QUEUE_ABANDON
#define VKMTL_FEATURE_QUEUE_ABANDON 0x80u
// the Metal 4 lane's bits are 0x100..0x8000. A render encoder's memory barriers (VKMTL_C_RE_BARRIER)
#define VKMTL_FEATURE_RE_BARRIER 0x200u
// sparse resources (requests 76-79, commands 95-96; linux/mtlvk/src/conn/sparse.rs): only send them where HELLO's
// reply offers this (an older mtlvk never answers an op it does not know)
#define VKMTL_FEATURE_SPARSE 0x100u
// GPU timestamps for Metal 4 counter heaps (VKMTL_TS_INFO, VKMTL_C_TIMESTAMP, vkmtl_ts_header)
#define VKMTL_FEATURE_TIMESTAMPS 0x400u
// barrierAfterQueueStages:beforeStages: (VKMTL_C_QUEUE_BARRIER)
#define VKMTL_FEATURE_QUEUE_BARRIER 0x2000u
// VKMTL_LINK_REACH: which functions take a function table
#define VKMTL_FEATURE_LINK_REACH 0x4000u
// x86Sim: what the GPU offers, as mtlvk reads it from Vulkan's queries (HELLO's last word: linux/mtlvk/src/offers.rs).
// metalhostd's device answers each query from its bit, and tells libsimshim (VKMTL_CARRY_OFFERS).
#define VKMTL_OFFERS_BC 1u              // supportsBCTextureCompression
#define VKMTL_OFFERS_FLOAT32_FILTER 2u  // supports32BitFloatFiltering
#define VKMTL_OFFERS_BARYCENTRIC 4u     // supportsShaderBarycentricCoordinates
#define VKMTL_OFFERS_QUERY_LOD 8u       // supportsQueryTextureLOD
#define VKMTL_OFFERS_PULL_MODEL 16u     // supportsPullModelInterpolation
#define VKMTL_OFFERS_MSAA32 32u         // supports32BitMSAA
// no feature: the tile memory of a pass with several samples a pixel, 32 KB without either bit
#define VKMTL_OFFERS_TILE_48K 64u       // tileWidth and tileHeight, 48 KB
#define VKMTL_OFFERS_TILE_64K 128u      // tileWidth and tileHeight, 64 KB (TILE_48K is set too)

// x86Sim Metal 4 counter heaps (host/simshim/compat/simshim_mtl4.m X86SimMTL4CounterHeap; linux/mtlvk/src/conn/timestamp.rs).
// The client keeps an MTL4CounterHeap of timestamps in a Shared MTLBuffer of its own: a VKMTL_TS_HEADER-byte header,
// then `count` 8-byte entries (MTL4TimestampHeapEntry, the GPU's raw ticks). The client writes the magic, the count and
// the version, then reads the buffer's gpuAddress, a synchronous call that reaches -[VKMTLBuffer gpuAddress]: there
// metalhostd recognises the header, asks mtlvk VKMTL_TS_INFO once, and writes the frequency and state CARRIED (or
// REFUSED and why). From then on an 8-byte fillBuffer of value 0 over one entry of that buffer (what the client's
// replay encodes for each timestamp) goes to mtlvk as VKMTL_C_TIMESTAMP. A metalhostd that does not know the header
// leaves the state ASKED (the client refuses the heap) and would fill the entry with 0, Metal 4's "no timestamp".
#define VKMTL_TS_MAGIC "x86Sim MTL4 ts\0\1"  // the first 16 bytes
#define VKMTL_TS_HEADER 128u
#define VKMTL_TS_VERSION 1u
enum { VKMTL_TS_ASKED = 0, VKMTL_TS_CARRIED = 1, VKMTL_TS_REFUSED = 2 };
typedef struct {
	char magic[16];        // VKMTL_TS_MAGIC (client)
	uint64_t count;        // entries after the header (client)
	uint64_t frequency;    // timestamp ticks per second, MTLDevice queryTimestampFrequency (metalhostd)
	uint32_t state;        // VKMTL_TS_* (metalhostd)
	uint32_t version;      // VKMTL_TS_VERSION (client)
	char why[88];          // REFUSED: why, NUL-terminated (metalhostd)
} vkmtl_ts_header;

// x86Sim serializer carriers (host/simshim/compat/simshim_carry.m). Apple's MetalSerializer carries every encoder call
// of a simulator app to metalhostd, but drops a compute encoder's dispatch type (a segment header holds only the encoder
// type, and the deserializer opens every compute encoder with -computeCommandEncoder), raises for attribute strides
// (its stride setters raise for any stride but MTLAttributeStrideStatic), and has no barrierAfterQueueStages:
// beforeStages: (_MTLCommandEncoder's raises; the parallel render encoder has none). libsimshim carries them in calls
// the stream holds, once metalhostd answered its handshake: the client writes VKMTL_CARRY_MAGIC and
// VKMTL_CARRY_VERSION into a Shared buffer of VKMTL_CARRY_BUFFER_LENGTH bytes and reads its gpuAddress (as the counter
// heaps' handshake), and metalhostd sets `carried` and then `answered`. A metalhostd that does not know the header
// leaves `answered` 0 and the client sends no carrier.
// * VKMTL_CARRY_DISPATCH_TYPE: a compute encoder's first command memoryBarrierWithScope:(VKMTL_CARRY_SCOPE_TAG | type)
//   (the stream holds a scope's low 16 bits; Metal's scopes are bits 0-2) is the encoder's dispatch type, not a
//   barrier: metalhostd rewrites the encoder's VKMTL_C_CS_BEGIN.
// * VKMTL_CARRY_STRIDE: a vertex or compute buffer bind (or offset) whose offset has VKMTL_CARRY_TAG set is the stride
//   form of that bind: the stride is bits 40-62 of the offset, the offset bits 0-39 (VKMTL_CARRY_OFFSET).
// * VKMTL_CARRY_QUEUE_BARRIER (answered only where mtlvk's HELLO offered VKMTL_FEATURE_QUEUE_BARRIER): a compute
//   encoder's barrierAfterQueueStages:a beforeStages:b is two memory barriers, of scope VKMTL_CARRY_QBAR_TAG |
//   vkmtl_qbar_pack(a), then VKMTL_CARRY_QBAR_TAG | VKMTL_CARRY_QBAR_BEFORE | vkmtl_qbar_pack(b) (16 bits each, as the
//   stream holds them); a blit encoder's is fillBuffer: of the handshake's buffer at range {VKMTL_CARRY_QBAR_FILL_AT +
//   pack(a), 1 + pack(b)}, value VKMTL_CARRY_QBAR_FILL_VALUE; a render encoder's is updateFence:afterStages: of the
//   carrier fence with stages VKMTL_CARRY_FENCE_QBAR | pack(a) | pack(b) << 10. metalhostd sends VKMTL_C_QUEUE_BARRIER
//   in their place, and records no barrier, fill or fence update.
// * VKMTL_CARRY_RENDER_BARRIER (answered only where mtlvk's HELLO offered VKMTL_FEATURE_RE_BARRIER): a render
//   encoder's memoryBarrierWithScope:s afterStages:a beforeStages:b (and the resource form, scope buffers | textures;
//   iOS has no textureBarrier) is updateFence:afterStages: of the carrier fence with
//   stages VKMTL_CARRY_FENCE_RBAR | (s & 7) << 10 | (a & 0x1f) | (b & 0x1f) << 5. Apple's deserializer (iOS 27.3)
//   drops all three render barriers: it reads the scope and the resource form and calls nothing for
//   them, nor for a texture barrier.
//   It passes updateFence:afterStages: on with all 32 stage bits as they were sent (command
//   24). The carrier fence is one of the device's, made for it; metalhostd
//   sends VKMTL_C_RE_BARRIER among the pass's commands for it, and VKMTL_C_QUEUE_BARRIER for a queue barrier.
// * VKMTL_CARRY_WORKING_SET: no carrier: metalhostd wrote the device's recommendedMaxWorkingSetSize (mtlvk's HELLO) to
//   the header's workingSet, for -[MTLSimDevice recommendedMaxWorkingSetSize], which answers 0.
// * VKMTL_CARRY_OFFERS: no carrier either: the header's offers are what mtlvk's HELLO said the GPU offers
//   (VKMTL_OFFERS_*), for the device queries of simshim_features.h's rows that name one.
// * VKMTL_CARRY_MAX_BUFFER: nor for the header's maxBuffer, the device's maxBufferLength (HELLO), for
//   -[MTLSimDevice maxBufferLength], which answers 256 MB whatever the host.
// * VKMTL_CARRY_AMPLIFY: a render encoder's setVertexAmplificationCount:n viewMappings:m, which never reaches metalhostd
//   (measured: its encoder is not called, for 2 views or 3), is updateFence:afterStages: of the carrier fence with
//   stages VKMTL_CARRY_FENCE_AMPMAP | i << 17 | min(viewport offset, 31) << 12 | min(render target offset, 4095) for each
//   mapping i of at most 2, then VKMTL_CARRY_FENCE_AMPLIFY | min(n, 255) | 256 where it has mappings. Both limits are past
//   what Metal has (16 viewports, 2048 layers).
// * VKMTL_CARRY_SAMPLER: a sampler descriptor's lodBias and reductionMode (iOS 26), which do not reach metalhostd (measured;
//   nor does its label, but its LOD clamps do): where either is set, the client fills a free slot (`filled` 0) of the
//   VKMTL_CARRY_SAMPLERS at VKMTL_CARRY_SAMPLER_AT in the handshake's buffer, and the descriptor's lodMaxClamp is the float
//   whose bits are VKMTL_CARRY_SAMPLER_TAG | the header's id << 7 | the slot (4e37 and more). metalhostd takes all three
//   values from the slot and frees it.
// * VKMTL_CARRY_PARALLEL: the stream holds each render encoder of a parallel render encoder as an encoder of its own, and
//   nothing says that they are one pass. The first call of the second one and of each later one is updateFence:afterStages:
//   of the carrier fence with stages VKMTL_CARRY_FENCE_PARALLEL: its visibility results add to the ones of the encoders
//   before it (VKMTL_C_VISIBILITY_BUFFER). The encoder of a resumed Metal 4 pass says the same.
// * VKMTL_CARRY_FAILURES: of a failed command buffer's NSError only the domain and the code reach the client, and Apple's
//   code here lets no code through but Internal and Timeout (vk_cb_error, vkmtl.m). So metalhostd writes what it knows to
//   one of the VKMTL_CARRY_FAILURE_SLOTS vkmtl_carry_failure at VKMTL_CARRY_FAILURE_AT in the handshake's buffer of the app
//   whose command buffer it is, in turn, before the command buffer completes. No other app gets it. The client finds the
//   command buffer's by its GPU times, which it hears as it completes: metalhostd gives no two failed ones the same. A
//   record that is overwritten before it is read is lost, and the error is the plain one.
#define VKMTL_CARRY_MAGIC "x86Sim carry\0\0\0\1"  // the first 16 bytes
#define VKMTL_CARRY_VERSION 1u
#define VKMTL_CARRY_DISPATCH_TYPE 1u
#define VKMTL_CARRY_STRIDE 2u
#define VKMTL_CARRY_QUEUE_BARRIER 4u
#define VKMTL_CARRY_RENDER_BARRIER 8u
#define VKMTL_CARRY_WORKING_SET 16u  // the header's workingSet is answered: recommendedMaxWorkingSetSize
#define VKMTL_CARRY_AMPLIFY 32u
#define VKMTL_CARRY_SAMPLER 64u
#define VKMTL_CARRY_OFFERS 128u  // the header's offers are answered
#define VKMTL_CARRY_MAX_BUFFER 256u  // the header's maxBuffer is answered: maxBufferLength
#define VKMTL_CARRY_PARALLEL 512u
#define VKMTL_CARRY_FAILURES 1024u
#define VKMTL_CARRY_BUFFER_LENGTH 8192u
typedef struct {
	char magic[16];      // VKMTL_CARRY_MAGIC (client)
	uint32_t version;    // VKMTL_CARRY_VERSION (client)
	uint32_t answered;   // 1 once metalhostd answered (metalhostd)
	uint32_t carried;    // the VKMTL_CARRY_* metalhostd decodes (metalhostd)
	uint32_t id;         // of this buffer, 1 to VKMTL_CARRY_IDS - 1 (metalhostd, with VKMTL_CARRY_SAMPLER)
	uint64_t workingSet; // recommendedMaxWorkingSetSize, where carried has VKMTL_CARRY_WORKING_SET (metalhostd)
	uint32_t offers;     // VKMTL_OFFERS_*, where carried has VKMTL_CARRY_OFFERS (metalhostd)
	uint32_t pad;
	uint64_t maxBuffer;  // maxBufferLength, where carried has VKMTL_CARRY_MAX_BUFFER (metalhostd)
} vkmtl_carry_header;
typedef struct {
	// 0 free (metalhostd stores it once it has read the slot), VKMTL_CARRY_SAMPLER_CLAIMED while the client writes the
	// values, then a number of this fill alone, by which the client frees a slot that no sampler came of
	uint32_t filled;
	uint32_t reductionMode;
	float lodBias, lodMaxClamp;
} vkmtl_carry_sampler;
#define VKMTL_CARRY_SAMPLER_AT 2560u  // past every VKMTL_CARRY_QBAR_FILL range
#define VKMTL_CARRY_SAMPLERS 96u
#define VKMTL_CARRY_SAMPLER_CLAIMED 1u
#define VKMTL_CARRY_SAMPLER_TAG 0x7e000000u
#define VKMTL_CARRY_SAMPLER_MASK 0xff800000u
#define VKMTL_CARRY_IDS 4096u
typedef struct {
	uint64_t seq;        // 0 while metalhostd writes the record and where none is, else the number of this failure alone
	uint64_t start, end; // the command buffer's GPU times, in mach ticks as the client has them (vkmtl_failtime.h)
	uint32_t code;       // the MTLCommandBufferError
	uint32_t encoder;    // which of the encoders failed, by their order, or VKMTL_CARRY_NO_ENCODER where that is not known
	uint32_t encoders;   // how many encoders it has: a parallel render encoder is one, Metal's own progress blits are none.
	                     // 0: metalhostd does not know, as an exception ended the replay (vkmtl_fault.h)
	uint32_t pad;
	char text[472];      // why, UTF-8, always ended by a 0
} vkmtl_carry_failure;
#define VKMTL_CARRY_NO_ENCODER 0xffffffffu
#define VKMTL_CARRY_FAILURE_AT 4096u  // past the samplers' slots
#define VKMTL_CARRY_FAILURE_SLOTS 8u
#define VKMTL_CARRY_SCOPE_TAG 0xc000u  // scope & 0xff00
#define VKMTL_CARRY_TAG (1ull << 63)
#define VKMTL_CARRY_STRIDE_SHIFT 40
#define VKMTL_CARRY_STRIDE_MAX 0x7fffffull
#define VKMTL_CARRY_OFFSET_MAX ((1ull << 40) - 1)
#define VKMTL_CARRY_OFFSET(offset, stride) (VKMTL_CARRY_TAG | ((uint64_t)(stride) << VKMTL_CARRY_STRIDE_SHIFT) | (offset))
#define VKMTL_CARRY_QBAR_MASK 0xe000u    // scope & VKMTL_CARRY_QBAR_MASK == VKMTL_CARRY_QBAR_TAG: half a queue barrier
#define VKMTL_CARRY_QBAR_TAG 0xa000u
#define VKMTL_CARRY_QBAR_BEFORE 0x1000u  // the second half: the before stages
#define VKMTL_CARRY_QBAR_STAGES 0x3ffu   // vkmtl_qbar_pack's 10 bits
#define VKMTL_CARRY_QBAR_FILL_AT 64u
#define VKMTL_CARRY_QBAR_FILL_VALUE 0xb7u
// a render encoder's carriers: updateFence:afterStages: with stages & VKMTL_CARRY_FENCE_MASK one of these (Metal's
// render stages are bits 0-4)
#define VKMTL_CARRY_FENCE_MASK 0xfff00000u
#define VKMTL_CARRY_FENCE_QBAR 0xa5b00000u  // | pack(after) | pack(before) << 10
#define VKMTL_CARRY_FENCE_RBAR 0xa5c00000u  // | (scope & 7) << 10 | (after & 0x1f) | (before & 0x1f) << 5
#define VKMTL_CARRY_FENCE_AMPLIFY 0xa5d00000u  // | count | 256 with view mappings
#define VKMTL_CARRY_FENCE_AMPMAP 0xa5e00000u  // | view << 17 | viewport offset << 12 | render target offset
#define VKMTL_CARRY_FENCE_PARALLEL 0xa5f00000u
// MTLStages in 10 bits: Vertex, Fragment, Tile, Object, Mesh (bits 0-4) as they are, ResourceState, Dispatch, Blit,
// AccelerationStructure, MachineLearning (bits 26-30) at bits 5-9. A set with any other bit (MTLStageAll is
// NSIntegerMax) is every stage, 0x3ff, which unpacks as MTLStageAll.
static inline uint32_t vkmtl_qbar_pack(uint64_t s)
{
	if (s & ~(0x1full | 0x1full << 26)) return VKMTL_CARRY_QBAR_STAGES;
	return (uint32_t)(s & 0x1f) | (uint32_t)(s >> 26 & 0x1f) << 5;
}
static inline uint64_t vkmtl_qbar_unpack(uint32_t p)
{
	if ((p & VKMTL_CARRY_QBAR_STAGES) == VKMTL_CARRY_QBAR_STAGES) return 0x7fffffffffffffffull;
	return (uint64_t)(p & 0x1f) | (uint64_t)(p >> 5 & 0x1f) << 26;
}

typedef struct { uint32_t op, size; uint64_t seq; } vkmtl_hdr;

enum {
	VKMTL_REPLY = 0x80000000u,

	// {u32 version, u32 pid} -> {u64 registryID, u64 recommendedMaxWorkingSetSize, u64 maxBufferLength,
	//  u32 hasUnifiedMemory, u32 nameLen, char name[nameLen], u32 features (VKMTL_FEATURE_*),
	//  u32 featureProfile (the MTLDeviceFeatureProfile of a real device with this GPU, native AGX only; 0: none),
	//  u32 offers (VKMTL_OFFERS_*)}
	VKMTL_HELLO = 1,
	// {u64 id, u64 length, u64 options, u64 fdOffset, u32 hasFd, u32 shared} + fd -> {i32 status, u32 copied, u64 gpuAddress}
	// hasFd=0: mtlvk allocates. shared=0: the fd is a snapshot (contents copied from the fd once).
	// copied=1 in the reply: mtlvk could not import the pages and keeps its own copy (see BUF_WRITE/READ).
	VKMTL_BUF_NEW = 2,
	// {u64 id}  (any object)
	VKMTL_OBJ_DEL = 3,
	// {u64 id, vkmtl_texdesc} -> {i32 status, u32 pad, u64 gpuResourceID (the runtime's)}
	VKMTL_TEX_NEW = 4,
	// {u64 id, vkmtl_region, u32 level, u32 slice, u64 bytesPerRow, u64 bytesPerImage, u64 dataLen, data}
	VKMTL_TEX_REPLACE = 5,
	// {u64 id, vkmtl_region, u32 level, u32 slice, u64 bytesPerRow, u64 bytesPerImage, u64 dataLen}
	//   -> {i32 status, u32 pad, u64 dataLen, data}
	VKMTL_TEX_GETBYTES = 6,
	// {u64 id}
	VKMTL_QUEUE_NEW = 7,
	// {u64 queue, u64 cb, u32 count, u32 pad, commands...}; async VKMTL_EV_CB_DONE when it completes
	VKMTL_CB_COMMIT = 8,
	// {u64 id, u32 shared, u32 pad}
	VKMTL_EVENT_NEW = 9,
	// {u64 id, u64 value}
	VKMTL_EVENT_SET = 10,
	// {u64 id} -> {u64 value}
	VKMTL_EVENT_GET = 11,
	// copy fallback for buffers mtlvk could not import: {u64 id, u64 offset, u64 len, data}
	VKMTL_BUF_WRITE = 12,
	// {u64 id, u64 offset, u64 len} -> {i32 status, u32 pad, data[len]}
	VKMTL_BUF_READ = 13,
	// {} -> {}  (a barrier: everything sent before has been processed)
	VKMTL_SYNC = 14,
	// stage 4 (compute). Errors come back as {u32 len, char text[len]} at the end of the reply.
	// {u64 id, u64 len, metallib[len]} -> {i32 status, u32 count, count x {u32 functionType, u32 nameLen, name}, err}
	VKMTL_LIB_NEW = 15,
	// {u64 id, u64 library, u32 nameLen, u32 nconst, name, nconst x vkmtl_fconst + bytes} -> {i32 status, u32 functionType, err}
	VKMTL_FUNC_NEW = 16,
	// {u64 id, u64 function, u32 maxTotalThreadsPerThreadgroup, u32 tgSizeIsMultipleOfTEW}
	//   [x86Sim, optional: u32 hasStageInput, u32 indexType, u32 indexBufferIndex, u32 nlayouts, u32 nattrs, u32 pad,
	//    nlayouts x vkmtl_vlayout (stride ~0: MTLBufferLayoutStrideDynamic), nattrs x vkmtl_vattr (MTLAttributeFormat)]
	//   -> {i32 status, u32 threadExecutionWidth, u32 maxTotalThreadsPerThreadgroup, u32 staticThreadgroupMemoryLength, err}
	VKMTL_CPS_NEW = 17,
	// {u64 id, vkmtl_samplerdesc} -> {i32 status, u32 pad, u64 gpuResourceID, err}
	VKMTL_SAMPLER_NEW = 18,
	// stage 5 (render).
	// {u64 id, vkmtl_rpsdesc, nlayouts x vkmtl_vlayout, nattrs x vkmtl_vattr, [vkmtl_tessdesc]} -> {i32 status, u32 pad, err}
	// (the tessellation block is optional: an older message without it is Metal's defaults; linux/mtlvk/src/conn/tess.rs)
	VKMTL_RPS_NEW = 19,
	// {u64 id, vkmtl_dssdesc} -> {i32 status, u32 pad}
	VKMTL_DSS_NEW = 20,
	// a texture over a buffer's bytes (IOSurface plane, or newTextureWithDescriptor:offset:bytesPerRow:):
	// {u64 id, u64 buffer, vkmtl_texdesc, u64 offset, u64 bytesPerRow, u32 iosurface, u32 planar} -> as TEX_NEW
	VKMTL_TEX_NEW_BUF = 21,
	// x86Sim: a texture view: {u64 id, u64 parent, u32 pixelFormat, u32 textureType, u64 levelStart, u64 levelCount,
	//  u64 sliceStart, u64 sliceCount, u32 hasSwizzle, u32 swizzle (r,g,b,a bytes)} -> as TEX_NEW
	VKMTL_TEX_VIEW = 22,
	// x86Sim: {vkmtl_texdesc} -> {u32 holds}: 1 where mtlvk holds a texture of the descriptor in its pixel format's own
	// Vulkan format (metal2vulkan's plan for it, nothing made), else 0. Only where HELLO offered VKMTL_FEATURE_FMT_HOLDS:
	// an older mtlvk does not answer an op it does not know. simshim keeps ETC2 and EAC blocks where it answers 1.
	VKMTL_FMT_HOLDS = 130,
	// {u64 wait, u64 event, u64 value} (no reply): one VKMTL_EV_EVENT once the event's signaledValue reaches value, also
	// in the middle of a command buffer. The client numbers its waits. Only where HELLO offered VKMTL_FEATURE_EVENT_WAIT.
	VKMTL_EVENT_WAIT = 131,
	// {u64 wait} (no reply): the wait ends (a timeout is the client's). Its answer may already be on its way.
	VKMTL_EVENT_WAIT_CANCEL = 132,
	// {u64 queue} (no reply): the app the queue is of is gone. Its command buffers that wait for an event or for others
	// before them end now, with VKMTL_EV_CB_DONE and an error, and nothing in them from the wait on runs; what is at the
	// GPU, a part before the wait too, runs to its end. Only where HELLO offered VKMTL_FEATURE_QUEUE_ABANDON.
	VKMTL_QUEUE_ABANDON = 133,
	// a tile render pipeline (linux/mtlvk/src/conn/tile.rs): {u64 id, u64 tile function, 8 x u32 colour pixel formats
	//  (0: none), u32 rasterSampleCount, u32 threadgroupSizeMatchesTileSize} -> {0, u32 pad, u32 size, u32 alignment} of
	//  the tile function's explicit imageblock struct (0, 0: it has none), or {i32 status, u32 pad, err}
	VKMTL_TILE_RPS_NEW = 45,
	// Indirect command buffers (requests 23-29; linux/mtlvk/src/conn/icb.rs), only where HELLO offered
	// VKMTL_FEATURE_ICB. mtlvk keeps CPU-encoded commands and replays them as encoder commands at execution.
	// {u64 id, vkmtl_icbdesc} -> {i32 status, u32 pad, u64 gpuResourceID, u32 errLen, err}
	VKMTL_ICB_NEW = 23,
	// no reply: {u32 count, u32 pad, count x {u64 icb, u32 index, u32 kind, u32 size, body[size]}}: the encoding calls
	// of MTLIndirectRenderCommand / MTLIndirectComputeCommand, in order. kind and body are the encoder command's
	// (render: VKMTL_C_RE_PIPELINE, _BUFFER (stage 0/1), _DRAW, _DRAW_INDEXED, _CULL, _WINDING, _FILL, _DEPTH_CLIP,
	// _DEPTH_BIAS, _DSS; compute: VKMTL_C_CS_PIPELINE, _BUFFER, _TGMEM, _STAGE_IN_REGION, _DISPATCH, _BARRIER (empty
	// body: setBarrier)) or VKMTL_C_ICB_RESET_CMD / _CLEAR_BARRIER / _REFUSE. An invalid call fails the executions
	// that reach the command.
	VKMTL_ICB_ENCODE = 24,
	// no reply: {u64 icb, u64 location, u64 length}: resetWithRange:
	VKMTL_ICB_RESET = 25,
	// {u64 icb} -> {i32 status, u32 pad, u64 gpuResourceID, u32 errLen, err}: what a kernel that encodes the buffer
	// reads for it (an argument buffer's command_buffer; native build: linux/mtlvk/src/conn/icbgpu.rs). Refused for
	// a buffer with commands encoded on the CPU.
	VKMTL_ICB_GPU = 26,
	// {u64 pipeline, u32 kind (0 compute, 1 render), u32 pad} -> as VKMTL_ICB_GPU: a pipeline state's resource ID for
	// such a kernel's set_render_pipeline_state / set_compute_pipeline_state
	VKMTL_PSO_RID = 27,
	/* ---- ray tracing (acceleration structures) ---- */
	VKMTL_AS_SIZES = 35,       // descriptor -> u64 size, buildScratch, refitScratch (zero on refusal)
	VKMTL_AS_NEW = 36,         // u64 id, size -> i32 status, u32 zero, u64 address
	VKMTL_AS_RESOURCE_ID = 37, // u64 id -> u64 resourceID (zero if unavailable)
	// Intersection function tables (linux/mtlvk/src/conn/rt.rs). mtlvk records them; binding one (C_CS_IFT) is
	// refused: Apple compiles intersection functions into GEN1 leaf programs no driver path runs yet.
	// {u64 id, u64 computePipelineState, u32 functionCount, u32 zero} -> {i32 status, u32 zero, u64 gpuResourceID}
	VKMTL_IFT_NEW = 38,
	// {u64 id, u32 first, u32 count, u64 functions[count] (function object ids, 0: nil)} -> {i32 status, u32 zero}
	VKMTL_IFT_SET = 39,
	// {u64 id, u64 buffer (0: nil), u64 offset, u32 index, u32 zero} -> {i32 status, u32 zero}
	VKMTL_IFT_SET_BUFFER = 40,

	// x86Sim ftab (requests 50-54; linux/mtlvk/src/conn/ftab.rs): visible function tables. metalhostd sends 51, 52
	// and 54 for the tables libsimshim binds (simshim_link.m; vkmtl.m vk_vft_bind); 50 and 53 are the suite's.
	// {u64 table, u64 computePipelineState, u32 count} -> {i32 status, u32 pad, u64 gpuResourceID}
	VKMTL_VFT_NEW = 51,
	// {u64 table, u32 first, u32 count, u64 functions[count] (function object ids, 0: nil)} -> {i32 status, u32 pad}
	VKMTL_VFT_SET = 52,
	// {u64 table, u64 renderPipelineState, u32 stage (1: fragment), u32 count} -> {i32 status, u32 pad, u64 gpuResourceID}
	VKMTL_VFT_NEW_RENDER = 54,
	// x86Sim Metal 4 link (requests 70-72): every list of MTLLinkedFunctions in one vkmtl_linked block:
	// {u32 nFunctions, u32 nPrivate, u32 nBinary, u32 nGroups, (nFunctions + nPrivate + nBinary) x u64 function,
	//  nGroups x {u32 count, u32 nameLen, name[nameLen], count x u64 function}} (groups sorted by name)
	// {u64 id, u64 function, u32 maxTotalThreadsPerThreadgroup, u32 tgSizeIsMultipleOfTEW, vkmtl_linked,
	//  [VKMTL_CPS_NEW's optional stage input block]} -> as VKMTL_CPS_NEW
	VKMTL_CPS_LINK = 70,
	// {u64 renderPipelineState, u32 stage (1: fragment), u32 pad, vkmtl_linked}: the linked functions of the
	// VKMTL_RPS_NEW of that id, which follows -> {i32 status, u32 pad, u32 errLen, err}
	VKMTL_RPS_LINK = 71,
	// {u32 n (<= 32), u32 pad, n x u64 function} -> {i32 status, u32 reach}: bit i set when function i takes a visible or
	// intersection function table, directly or in a buffer it takes. One that takes none calls linked functions by name
	// only (the compiler fails such a call that survives specialization and that none resolves). Only to an mtlvk whose
	// HELLO offered VKMTL_FEATURE_LINK_REACH. Refused: {-1, 0, u32 errLen, err}.
	VKMTL_LINK_REACH = 72,

	// x86Sim modern-raster (requests 90-99): MTLRasterizationRateMap, one layer:
	// {u64 id, u64 screenWidth, u64 screenHeight, u32 layerCount (1), u32 pad,
	//  {u32 horizontalCount, u32 verticalCount, f32 horizontal[horizontalCount], f32 vertical[verticalCount]}}
	//   -> {i32 status, u32 layerCount, {u64 physicalWidth, u64 physicalHeight}} (refused: status -1, u32 len, text)
	VKMTL_RRM_NEW = 90,

	// x86Sim Metal 4 counter heaps (requests 73-75 are this lane's): {} -> {i32 status, u32 validBits,
	//  u64 frequency (timestamp ticks per second)} (refused: status -1, u32 validBits, u64 0, u32 len, text).
	//  Sent only where HELLO offered VKMTL_FEATURE_TIMESTAMPS.
	VKMTL_TS_INFO = 73,
	// x86Sim Metal 4 sparse (requests 76-79, commands 95-96; linux/mtlvk/src/conn/sparse.rs), only where HELLO offered
	// VKMTL_FEATURE_SPARSE. A sparse texture or buffer has no memory of its own: commands 95-96 map its tiles to the
	// pages of a pool, a VkDeviceMemory mtlvk makes for a heap. Tiles and pages are Metal's: a page is the resource's
	// sparse page size (16, 64 or 256 KiB), a texture's tile the texels one page holds at that size
	// (sparseTileSizeWithTextureType:pixelFormat:sampleCount:sparsePageSize:). Regions, origins and offsets are in
	// tiles and pages, a page counted in the mapped resource's page size (byte offset in the pool: page x pageSize).
	// A tile the resource does not map reads zero and drops writes (Metal's sparse tier 1). A texture's tile and mip
	// tail follow vkmtl_sparse_layout_of (vkmtl_sparse_carrier.h).
	// The pool of a heap: {u64 id, u64 size, u32 pageSize (bytes), u32 kind} -> {i32 status, u32 pad, err}.
	// MetalSerializer drops MTLHeapDescriptor.sparsePageSize, so libsimshim rounds a sparse heap's size up to whole
	// pages and tags the page size into its low 14 bits (1: 16 KiB, 2: 64 KiB, 3: 256 KiB); metalhostd takes the tag
	// off before this request (vkmtl_sparse_shim.h).
	// kind 1: a Metal 3 sparse heap (MTLHeapTypeSparse; pageSize its sparsePageSize, every texture's in it): an update
	// names no page and mtlvk hands out free ones. kind 2: a placement heap (pageSize 16384): an update names the
	// pages (MTL4UpdateSparse*MappingOperation.heapOffset).
	// OBJ_DEL ends the pool; mapped tiles keep its memory until they are unmapped or their resource goes.
	VKMTL_SPARSE_POOL_NEW = 76,
	// A sparse texture, all of it unmapped: a Metal 3 sparse heap's texture or a placement sparse one
	// (MTLTextureDescriptor.placementSparsePageSize): {u64 id, u32 pageSize (bytes), u32 pad, vkmtl_texdesc}
	//   -> {i32 status, u32 firstMipmapInTail, u64 gpuResourceID, u64 tailSizeInBytes (one slice's tail),
	//       u32 tileWidth, u32 tileHeight, u32 tileDepth (texels), u32 pad, err}
	// The reply's tile and tail are vkmtl_sparse_layout_of's, checked against the device's sparse image requirements:
	// mtlvk refuses (status -1, err) a texture the device lays out otherwise, or whose sparse use it lacks.
	VKMTL_SPARSE_TEX_NEW = 77,
	// A placement sparse buffer (newBufferWithLength:options:placementSparsePageSize:), all of it unmapped:
	// {u64 id, u64 length, u64 options, u32 pageSize (bytes), u32 pad} -> {i32 status, u32 pad, u64 gpuAddress, err}
	VKMTL_SPARSE_BUF_NEW = 78,
	// A kind 1 pool's pages in use (MTLHeap.usedSize of a sparse heap), as of the commands executed so far:
	// {u64 pool} -> {i32 status, u32 pad, u64 usedBytes}
	VKMTL_SPARSE_POOL_USED = 79,

	// async from mtlvk: {u64 cb, u32 status (MTLCommandBufferStatus), u32 error (MTLCommandBufferError: Internal
	//  or Timeout, vkmtl.m vk_cb_error says why no other),
	//  double gpuStart, double gpuEnd}, and for a failed one {u32 code (the MTLCommandBufferError a device gives), u32 command
	//  (the one that failed, by its number in VKMTL_CB_COMMIT, or 0xffffffff), u32 len, u32 0, char why[len]}
	VKMTL_EV_CB_DONE = 100,
	// async from mtlvk: {u64 wait, u64 value (the event's), u32 status (1 reached, 2 the event is gone), u32 pad}: a
	// VKMTL_EVENT_WAIT's one answer
	VKMTL_EV_EVENT = 101,
};

typedef struct {
	uint32_t textureType, pixelFormat;   // MTLTextureType, MTLPixelFormat
	uint64_t width, height, depth;
	uint32_t mipmapLevelCount, sampleCount;
	uint64_t arrayLength;
	uint64_t resourceOptions;            // MTLResourceOptions (cpu cache | storage | hazard)
	uint64_t usage;                      // MTLTextureUsage
	uint32_t swizzle;                    // MTLTextureSwizzleChannels packed r,g,b,a bytes
	uint32_t allowGPUOptimizedContents;
} vkmtl_texdesc;

typedef struct { uint64_t x, y, z, w, h, d; } vkmtl_region;

// VKMTL_ICB_NEW: MTLIndirectCommandBufferDescriptor and maxCommandCount / options
#define VKMTL_ICB_INHERIT_PIPELINE      (1u << 0)
#define VKMTL_ICB_INHERIT_BUFFERS       (1u << 1)
#define VKMTL_ICB_INHERIT_DEPTH_STENCIL (1u << 2)
#define VKMTL_ICB_INHERIT_DEPTH_BIAS    (1u << 3)
#define VKMTL_ICB_INHERIT_CULL          (1u << 4)
#define VKMTL_ICB_INHERIT_DEPTH_CLIP    (1u << 5)
#define VKMTL_ICB_INHERIT_WINDING       (1u << 6)
#define VKMTL_ICB_INHERIT_FILL          (1u << 7)
#define VKMTL_ICB_FLAG_RAY_TRACING      (1u << 0)   // supportRayTracing (refused)
#define VKMTL_ICB_FLAG_DYNAMIC_STRIDE   (1u << 1)   // supportDynamicAttributeStride (refused)
#define VKMTL_ICB_FLAG_COLOR_MAP        (1u << 2)   // supportColorAttachmentMapping (refused)
#define VKMTL_ICB_FLAG_MESH_BINDS       (1u << 3)   // object/mesh bind counts (refused)
typedef struct {
	uint32_t commandTypes;               // MTLIndirectCommandType
	uint32_t inherit;                    // VKMTL_ICB_INHERIT_*
	uint32_t maxVertexBufferBindCount, maxFragmentBufferBindCount, maxKernelBufferBindCount;
	uint32_t maxKernelThreadgroupMemoryBindCount;
	uint32_t maxCommandCount;
	uint32_t flags;                      // VKMTL_ICB_FLAG_*
	uint64_t resourceOptions;
} vkmtl_icbdesc;

// Commands of VKMTL_CB_COMMIT: {u32 kind, u32 size} + size bytes.
enum {
	// {u64 src, u64 srcOffset, u64 dst, u64 dstOffset, u64 size}
	VKMTL_C_COPY_BB = 1,
	// {u64 src, u64 srcOffset, u64 bytesPerRow, u64 bytesPerImage, u64 w, h, d, u64 dst, u32 slice, u32 level,
	//  u64 x, y, z, u64 options}
	VKMTL_C_COPY_BT = 2,
	// {u64 src, u32 slice, u32 level, u64 x, y, z, u64 w, h, d, u64 dst, u64 dstOffset, u64 bytesPerRow,
	//  u64 bytesPerImage, u64 options}
	VKMTL_C_COPY_TB = 3,
	// {u64 src, u32 slice, u32 level, u64 x, y, z, u64 w, h, d, u64 dst, u32 slice, u32 level, u64 x, y, z}
	VKMTL_C_COPY_TT = 4,
	// {u64 buffer, u64 start, u64 length, u32 value, u32 pad}
	VKMTL_C_FILL = 5,
	// {u64 texture}
	VKMTL_C_MIPMAPS = 6,
	// vkmtl_pass: begins a render encoder (ended by VKMTL_C_RE_END or any non-render command)
	VKMTL_C_RENDER_PASS = 7,
	// vkmtl_tile_pass: the same pass with explicit tile requirements. A separate command
	// keeps an older server from ignoring a tail it does not understand.
	VKMTL_C_RENDER_PASS_TILE = 112,
	// {u64 buffer, u32 MTLVisibilityResultType, u32 goes on}: the visibilityResultBuffer of the render pass that comes
	// next, sent where the pass sets a mode. "goes on" is 1 for a pass that is another encoder of the parallel render
	// encoder of the last pass that had one, or the rest of a suspended one (VKMTL_CARRY_PARALLEL): results at an offset
	// both set add up.
	VKMTL_C_VISIBILITY_BUFFER = 113,
	// {u64 offset, u32 MTLVisibilityResultMode, u32 pad}: setVisibilityResultMode:offset:, among a pass's commands
	VKMTL_C_RE_VISIBILITY = 114,
	// {u64 event, u64 value}
	VKMTL_C_SIGNAL = 8,
	// {u64 event, u64 value, u64 limit in ns (left out: none)}: past the limit the command buffer ends with
	// MTLCommandBufferErrorTimeout. An older mtlvk ignores the limit and waits on.
	VKMTL_C_WAIT = 9,
	// compute encoder: BEGIN, state and dispatches, END (stage 4)
	VKMTL_C_CS_BEGIN = 10,      // {u32 dispatchType, u32 pad}
	VKMTL_C_CS_PIPELINE = 11,   // {u64 pipelineState}
	VKMTL_C_CS_BUFFER = 12,     // {u64 buffer (0: unbind), u64 offset, u32 index, u32 pad}
	VKMTL_C_CS_BYTES = 13,      // {u32 index, u32 len, bytes[len]}
	VKMTL_C_CS_TEXTURE = 14,    // {u64 texture (0: unbind), u32 index, u32 pad}
	VKMTL_C_CS_SAMPLER = 15,    // {u64 sampler (0: unbind), u32 index, u32 hasLod, f32 lodMin, f32 lodMax}
	VKMTL_C_CS_TGMEM = 16,      // {u32 length, u32 index}
	VKMTL_C_CS_DISPATCH = 17,   // {u32 kind (0 dispatchThreads, 1 dispatchThreadgroups), u32 pad, u64 grid[3], u64 group[3]}
	VKMTL_C_CS_BARRIER = 18,    // {u64 scope (MTLBarrierScope)}
	VKMTL_C_CS_USE = 19,        // {u64 resource, u32 usage (MTLResourceUsage), u32 isTexture}
	VKMTL_C_CS_END = 20,        // {}
	VKMTL_C_CS_BUFFER_OFFSET = 21, // {u64 offset, u32 index, u32 pad}
	VKMTL_C_CS_DISPATCH_INDIRECT = 22, // {u64 indirectBuffer, u64 indirectOffset, u64 group[3]}  (MTLDispatchThreadgroupsIndirectArguments)
	VKMTL_C_CS_STAGE_IN_REGION = 23, // {u64 origin[3], u64 size[3]}  (setStageInRegion:; mtlvk starts each encoder at 0/0)
	// indirect command buffers (compute 24-26)
	VKMTL_C_CS_EXECUTE_ICB = 24,          // {u64 icb, u64 location, u64 length}  (executeCommandsInBuffer:withRange:)
	VKMTL_C_CS_EXECUTE_ICB_INDIRECT = 25, // {u64 icb, u64 rangeBuffer, u64 offset}  (indirectBuffer: form; mtlvk refuses it)
	VKMTL_C_ICB_CLEAR_BARRIER = 26,       // VKMTL_ICB_ENCODE only: {}  (clearBarrier)
	// x86Sim ftab: setVisibleFunctionTable:atBufferIndex: {u64 table (0: unbind), u32 index}
	VKMTL_C_CS_VFT = 27,
	// x86Sim ftab: setFragmentVisibleFunctionTable:atBufferIndex: {u64 table (0: unbind), u32 stage (1), u32 index}
	VKMTL_C_RE_VFT = 28,
	// binds with an attribute stride (u64; MTLAttributeStrideStatic included), matched by mtlvk on their own
	VKMTL_C_CS_BUFFER_STRIDE = 85,        // {u64 buffer (0: unbind), u64 offset, u64 stride, u32 index, u32 pad}
	VKMTL_C_CS_BUFFER_OFFSET_STRIDE = 86, // {u64 offset, u64 stride, u32 index, u32 pad}
	VKMTL_C_CS_BYTES_STRIDE = 87,         // {u64 stride, u32 index, u32 len, bytes[len]}
	VKMTL_C_RE_BUFFER_STRIDE = 88,        // vertex stage: {u64 buffer (0: unbind), u64 offset, u64 stride, u32 index, u32 pad}
	VKMTL_C_RE_BUFFER_OFFSET_STRIDE = 89, // vertex stage: {u64 offset, u64 stride, u32 index, u32 pad}
	VKMTL_C_RE_BYTES_STRIDE = 90,         // vertex stage: {u64 stride, u32 index, u32 len, bytes[len]}
	// {u64 buffer, u64 offset}  (setStageInRegionWithIndirectBuffer:indirectBufferOffset:: MTLStageInRegionIndirectArguments,
	// read by the GPU at each later dispatch)
	VKMTL_C_CS_STAGE_IN_REGION_INDIRECT = 91,
	// {u32 width, u32 height}: setImageblockWidth:height:, the imageblock size of later dispatches
	VKMTL_C_CS_IMAGEBLOCK = 92,
	// render encoder: {u64 scope (MTLBarrierScope), u32 after, u32 before (MTLRenderStages)}:
	// memoryBarrierWithScope:afterStages:beforeStages: (memoryBarrierWithResources: and textureBarrier as every
	// scope); sent only where HELLO offered VKMTL_FEATURE_RE_BARRIER. The Metal 4 lane owns commands 93-99.
	VKMTL_C_RE_BARRIER = 97,
	// {u64 after, u64 before (MTLStages)}: barrierAfterQueueStages:beforeStages:, among the commands of the encoder it
	// came in (a blit encoder's among its copies); sent only where HELLO offered VKMTL_FEATURE_QUEUE_BARRIER
	VKMTL_C_QUEUE_BARRIER = 100,
	// blit: {u64 buffer, u64 offset}: the GPU's timestamp, in raw ticks, once every earlier command has completed, as
	// the 8 bytes at offset (a counter heap entry: vkmtl_ts_header). Only where HELLO offered VKMTL_FEATURE_TIMESTAMPS.
	VKMTL_C_TIMESTAMP = 93,
	// x86Sim Metal 4 sparse (commands 95-96, VKMTL_FEATURE_SPARSE): mapping changes, outside any encoder (between an
	// encoder's end and the next one's begin). Each is ordered after every command before it in its command buffer
	// and before every command after it (mtlvk ends the work so far, waits for it, binds, and goes on).
	// A texture's tiles: {u32 op, u32 mode (MTLSparseTextureMappingMode: 0 map, 1 unmap), u64 texture, u64 pool,
	//  u64 source, u32 level, u32 slice, u32 srcLevel, u32 srcSlice, u64 region[6] (tiles: x, y, z, w, h, d),
	//  u64 origin[3] (tiles), u64 page (the pool's page of the region's first tile; ~0: the pool hands out free
	//  pages), u64 indirectOffset}
	// op 1 update (updateTextureMapping(s), MTL4UpdateSparseTextureMappingOperation): the region of level/slice takes
	//   the pool's pages from page on, in raster order (x fastest, then y, then z), or unmaps (pool and page unread).
	//   A level at or past firstMipmapInTail names the slice's tail, whatever the region (tailSizeInBytes of pages);
	//   a level or slice past the texture's own changes nothing.
	// op 2 copy (MTL4CopySparseTextureMappingOperation): texture's tiles at origin, level, slice take what source's
	//   region at srcLevel, srcSlice maps, mapped or not; source keeps its mappings.
	// op 3 move (moveTextureMappingsFromTexture:...): each unmapped destination tile takes its source tile's mapping,
	//   and that source tile is then unmapped; a mapped destination tile and its source tile keep their own.
	// op 4 indirect (updateTextureMapping:mode:indirectBuffer:indirectBufferOffset:): as update with no page, of each
	//   mapping of the MTLMapIndirectBufferFormat {u32 numMappings, MTLMapIndirectArguments {u32 regionOriginX, Y, Z,
	//   regionSizeWidth, Height, Depth, mipMapLevel, sliceId}[numMappings]} that buffer source holds at
	//   indirectOffset when the command executes, in order.
	VKMTL_C_SPARSE_TEXTURE = 95,
	// A placement sparse buffer's tiles: {u32 op, u32 mode, u64 buffer, u64 pool, u64 source, u64 start, u64 count,
	//  u64 offset} (tiles and pages)
	// op 1 update (MTL4UpdateSparseBufferMappingOperation): tiles [start, start + count) take the pool's pages from
	//   offset on, or unmap (mode 1). op 2 copy (MTL4CopySparseBufferMappingOperation): tiles [offset, offset + count)
	//   take what source's tiles [start, start + count) map; source keeps its mappings.
	VKMTL_C_SPARSE_BUFFER = 96,
	// render encoder (stage 5): VKMTL_C_RENDER_PASS begins it, then state and draws, then RE_END
	// (stage: 0 vertex, 1 fragment)
	VKMTL_C_RE_PIPELINE = 30,   // {u64 renderPipelineState}
	VKMTL_C_RE_BUFFER = 31,     // {u64 buffer (0: unbind), u64 offset, u32 stage, u32 index}
	VKMTL_C_RE_BYTES = 32,      // {u32 stage, u32 index, u32 len, u32 pad, bytes[len]}
	VKMTL_C_RE_TEXTURE = 33,    // {u64 texture (0: unbind), u32 stage, u32 index}
	VKMTL_C_RE_SAMPLER = 34,    // {u64 sampler (0: unbind), u32 stage, u32 index, u32 hasLod, f32 lodMin, f32 lodMax, u32 pad}
	VKMTL_C_RE_BUFFER_OFFSET = 35, // {u64 offset, u32 stage, u32 index}
	VKMTL_C_RE_VIEWPORT = 36,   // {f64 x, y, w, h, znear, zfar}
	VKMTL_C_RE_SCISSOR = 37,    // {u64 x, y, w, h}
	VKMTL_C_RE_CULL = 38,       // {u32 MTLCullMode, u32 pad}
	VKMTL_C_RE_WINDING = 39,    // {u32 MTLWinding, u32 pad}
	VKMTL_C_RE_FILL = 40,       // {u32 MTLTriangleFillMode, u32 pad}
	VKMTL_C_RE_DEPTH_BIAS = 41, // {f32 bias, f32 slope, f32 clamp, u32 pad}
	VKMTL_C_RE_STENCIL_REF = 42, // {u32 front, u32 back}
	VKMTL_C_RE_BLEND_COLOR = 43, // {f32 r, g, b, a}
	VKMTL_C_RE_DSS = 44,        // {u64 depthStencilState (0: default)}
	VKMTL_C_RE_DEPTH_CLIP = 45, // {u32 MTLDepthClipMode, u32 pad}
	VKMTL_C_RE_DRAW = 46,       // {u32 primitive, u32 vertexStart, u32 vertexCount, u32 instanceCount, u32 baseInstance, u32 pad}
	VKMTL_C_RE_DRAW_INDEXED = 47, // {u32 primitive, u32 indexCount, u32 indexType, u32 instanceCount, u64 indexBuffer,
	                              //  u64 indexOffset, i32 baseVertex, u32 baseInstance}
	VKMTL_C_RE_END = 48,        // {}  (store actions set late are already in the pass: it is sent at endEncoding)
	VKMTL_C_RE_USE = 49,        // {u64 resource, u32 usage, u32 isTexture}
	// Platforms 1 (watchOS faces): draws whose arguments a buffer holds (MTLDraw[Indexed]PrimitivesIndirectArguments)
	VKMTL_C_RE_DRAW_INDIRECT = 50, // {u32 primitive, u32 pad, u64 indirectBuffer, u64 indirectOffset}
	VKMTL_C_RE_DRAW_INDEXED_INDIRECT = 51, // {u32 primitive, u32 indexType, u64 indexBuffer, u64 indexOffset,
	                                       //  u64 indirectBuffer, u64 indirectOffset}
	VKMTL_C_RE_VIEWPORTS = 52,  // {u32 count, u32 pad, f64 viewport[count][6]}  (x, y, w, h, znear, zfar each; [[viewport_array_index]])
	VKMTL_C_RE_SCISSORS = 53,   // {u32 count, u32 pad, u64 rect[count][4]}
	// indirect command buffers (render 54-59)
	VKMTL_C_RE_EXECUTE_ICB = 54,          // {u64 icb, u64 location, u64 length}  (executeCommandsInBuffer:withRange:)
	VKMTL_C_RE_EXECUTE_ICB_INDIRECT = 55, // {u64 icb, u64 rangeBuffer, u64 offset}  (indirectBuffer: form; mtlvk refuses it)
	VKMTL_C_ICB_RESET_CMD = 56,           // VKMTL_ICB_ENCODE only: {}  (reset of one command)
	VKMTL_C_ICB_REFUSE = 57,              // VKMTL_ICB_ENCODE only: {u32 len, text}: a call the shim does not carry
	VKMTL_C_ICB_BLIT_RESET = 58,          // blit: {u64 icb, u64 location, u64 length}  (resetCommandsInBuffer:withRange:)
	VKMTL_C_ICB_BLIT_COPY = 59,           // blit: {u64 src, u64 srcLocation, u64 length, u64 dst, u64 dstIndex}
	// x86Sim: {u32 count, u32 pad, u64 ids[count]}: buffers and textures the command buffer's shaders may reach
	// without a command naming them (an argument buffer's slots, a used heap's resources; vkmtl_reach.h), for mtlvk's
	// mirrors. Anywhere in the command buffer (metalhostd sends it last); ids since deleted are ignored. Only sent
	// where HELLO's reply offered VKMTL_FEATURE_TOUCH (an older mtlvk fails the command buffer on it).
	VKMTL_C_TOUCH = 60,
	/* ---- ray tracing (acceleration structures) ---- */
	// Descriptor: u32 kind (1 triangles, 2 bounding boxes), usage, count, zero, then count records.
	// Triangles: u64 vertex, offset, stride; u32 format, indexType (~0u for none); u64 index, offset;
	// u32 triangles, flags (opaque, allowDuplicate), intersectionTableOffset, zero.
	// Bounding boxes: u64 boundingBoxBuffer, offset, stride; u32 boundingBoxCount,
	// flags (opaque, allowDuplicate), intersectionTableOffset, zero.
	// Kind 3 has instance count in the header, then u64 descriptor buffer, offset, stride,
	// u32 descriptor type (0 Default, 1 UserID), BLAS count, then that many u64 AS handles.
	VKMTL_C_AS_BEGIN = 61,
	VKMTL_C_AS_BUILD = 62, // u64 dst, scratch, offset, descriptor
	VKMTL_C_AS_REFIT = 63, // u64 src, dst (0 in place), scratch, offset, descriptor
	VKMTL_C_AS_COPY = 64,  // u64 src, dst
	VKMTL_C_AS_END = 65,
	VKMTL_C_CS_AS = 66,    // u64 acceleration structure, u32 index
	VKMTL_C_CS_IFT = 67,   // u64 intersection function table (0: unbind), u32 index; a table is refused
	// x86Sim modern-raster (render commands 110-119): {u64 rateMap}, the first command of a render encoder whose
	// MTLRenderPassDescriptor.rasterizationRateMap is set (mtlvk replays each draw per zone: conn/raster.rs)
	VKMTL_C_RE_RATE_MAP = 110,
	// {u32 count, u32 mappings, mappings x {u32 viewportArrayIndexOffset, u32 renderTargetArrayIndexOffset}}:
	// setVertexAmplificationCount:viewMappings: (mtlvk replays each later draw once per view: conn/amplify.rs)
	VKMTL_C_RE_AMPLIFY = 111,
};

// VKMTL_RPS_NEW
typedef struct {
	uint32_t pixelFormat, blendingEnabled, srcRGB, dstRGB, rgbOp, srcAlpha, dstAlpha, alphaOp, writeMask, pad;
} vkmtl_colorattachment;
typedef struct {
	uint64_t vertexFunction, fragmentFunction;   // VKMTLFunction ids (fragment 0: none)
	vkmtl_colorattachment color[8];
	uint32_t depthFormat, stencilFormat, rasterSampleCount, alphaToCoverage, alphaToOne, rasterizationEnabled;
	uint32_t inputPrimitiveTopology, hasVertexDescriptor, nlayouts, nattrs;
} vkmtl_rpsdesc;
typedef struct { uint32_t index, stride, stepFunction, stepRate; } vkmtl_vlayout;
typedef struct { uint32_t index, format, offset, bufferIndex; } vkmtl_vattr;
// VKMTL_RPS_NEW's tessellation block after the vertex descriptor: Metal's enum values of MTLRenderPipelineDescriptor's
// tessellation properties (mesh and tessellation lane, request 19 append).
#define VKMTL_TESS_TAG 0x53534554u  // 'TESS'
typedef struct {
	uint32_t tag;  // VKMTL_TESS_TAG
	uint32_t partitionMode, factorStepFunction, factorFormat, maxFactor, outputWindingOrder, controlPointIndexType;
	uint32_t factorScaleEnabled;
} vkmtl_tessdesc;

// VKMTL_DSS_NEW (MTLStencilDescriptor fields; enabled=0: that face's descriptor is nil)
typedef struct { uint32_t enabled, compare, stencilFail, depthFail, depthStencilPass, readMask, writeMask, pad; } vkmtl_stencil;
typedef struct { uint32_t depthCompare, depthWrite; vkmtl_stencil front, back; } vkmtl_dssdesc;

// function constant value of VKMTL_FUNC_NEW: index (or ~0 with a name), MTLDataType, value size, name length;
// followed by the name and the value bytes.
typedef struct { uint32_t index, type, size, nameLen; } vkmtl_fconst;

typedef struct {
	uint32_t minFilter, magFilter, mipFilter, sAddress, tAddress, rAddress, borderColor, normalized;
	float lodMinClamp, lodMaxClamp;
	uint32_t lodAverage, maxAnisotropy, compareFunction, supportArgumentBuffers;
	uint32_t reductionMode;  // an older client sends neither this nor lodBias: 0
	float lodBias;
} vkmtl_samplerdesc;

#define VKMTL_MAX_COLOR 8
typedef struct {
	uint64_t texture;          // 0: none
	// resolveFilter: a depth attachment's MTLMultisampleDepthResolveFilter (Sample0 0, Min 1, Max 2), a stencil
	// attachment's MTLMultisampleStencilResolveFilter (Sample0 0, DepthResolvedSample 1); 0 for a colour attachment.
	// It was a pad that every client sent as 0, the default filters: an older mtlvk resolves by sample 0.
	uint32_t level, slice, depthPlane, loadAction, storeAction, resolveFilter;
	double clear[4];           // colour; depth uses clear[0], stencil (uint) clear[1]
	uint64_t resolveTexture;   // 0: none
	uint32_t resolveLevel, resolveSlice;
} vkmtl_attachment;

typedef struct {
	vkmtl_attachment color[VKMTL_MAX_COLOR], depth, stencil;
	uint64_t renderTargetWidth, renderTargetHeight, renderTargetArrayLength, defaultRasterSampleCount;
} vkmtl_pass;

typedef struct {
	vkmtl_pass pass;
	uint64_t tileWidth, tileHeight, imageblockSampleLength, threadgroupMemoryLength;
} vkmtl_tile_pass;

// ---------------------------------------------------------------------------------------------------------
// Mesh and tessellation (linux/mtlvk/src/conn/mesh.rs, tests/metal/native/mesh_tess.md). Requests 60..69 and render
// commands 75..84 belong to this section.
enum {
	// {u64 id, vkmtl_meshdesc} -> {i32 status, u32 pad, err}
	VKMTL_MESH_RPS_NEW = 60,
};
enum {
	VKMTL_C_RE_MESH_BUFFER = 75,         // {u64 buffer, u64 offset, u32 stage (VKMTL_MESH_STAGE_*), u32 index}
	VKMTL_C_RE_MESH_BUFFER_OFFSET = 76,  // {u64 offset, u32 stage, u32 index}
	VKMTL_C_RE_MESH_BYTES = 77,          // {u32 stage, u32 index, u32 length, u32 pad, bytes}
	VKMTL_C_RE_DRAW_MESH_THREADGROUPS = 78, // {u32 threadgroupsPerGrid[3], threadsPerObjectThreadgroup[3], threadsPerMeshThreadgroup[3]}
	VKMTL_C_RE_DRAW_MESH_THREADS = 79,   // {u32 threadsPerGrid[3], threadsPerObjectThreadgroup[3], threadsPerMeshThreadgroup[3]}
	VKMTL_C_RE_DRAW_MESH_INDIRECT = 80,  // {u64 indirectBuffer, u64 offset, u32 threadsPerObjectThreadgroup[3], threadsPerMeshThreadgroup[3]}
	// tessellation (linux/mtlvk/src/conn/tess.rs): drawn by the native AGX build on the hardware tessellator; the
	// factor buffer and scale hold for the encoder's later draws
	VKMTL_C_RE_TESS_FACTOR_BUFFER = 81,  // {u64 buffer, u64 offset, u32 instanceStride, u32 pad}
	VKMTL_C_RE_DRAW_PATCHES = 82,        // {u32 controlPoints, patchStart, patchCount, instanceCount, baseInstance, pad, u64 patchIndexBuffer, offset}
	VKMTL_C_RE_DRAW_INDEXED_PATCHES = 83, // VKMTL_C_RE_DRAW_PATCHES's body, u64 controlPointIndexBuffer, u64 controlPointIndexBufferOffset
	VKMTL_C_RE_TESS_FACTOR_SCALE = 84,   // {f32 scale, u32 pad}
	// {u32 len, text}: the simulator client used something of a render encoder that is not carried (an object or mesh
	// stage bind or draw: host/simshim/compat/simshim_meshstream.h XMS_REFUSE); mtlvk fails the command buffer with the
	// text and runs none of its work (an mtlvk without it: "unknown command 94", the same failure)
	VKMTL_C_RE_REFUSE = 94,
};
enum { VKMTL_MESH_STAGE_OBJECT = 2, VKMTL_MESH_STAGE_MESH = 3 };
typedef struct {
	uint64_t objectFunction, meshFunction, fragmentFunction;   // VKMTLFunction ids (0: none)
	vkmtl_colorattachment color[8];
	uint32_t depthFormat, stencilFormat, rasterSampleCount, alphaToCoverage, alphaToOne, rasterizationEnabled;
	uint32_t maxTotalThreadsPerObjectThreadgroup, maxTotalThreadsPerMeshThreadgroup, maxTotalThreadgroupsPerMeshGrid;
	uint32_t payloadMemoryLength;
} vkmtl_meshdesc;
// ---------------------------------------------------------------------------------------------------------
// Mesh and tile render pipelines from the MTL4 compiler and the tile stage of render encoders (Metal 4 lane "pipes":
// requests 80-82, render commands 98-99; tests/metal/native/mtl4.md "Mesh and tile render pipelines").
enum {
	// {u32 width, u32 height}: dispatchThreadsPerTile: with the bound tile render pipeline
	VKMTL_C_RE_DISPATCH_TILE = 98,
	// {u32 stage (VKMTL_MESH_STAGE_OBJECT or VKMTL_TILE_STAGE), u32 index, u32 length, u32 offset}:
	// setObjectThreadgroupMemoryLength:atIndex: (offset 0) and setThreadgroupMemoryLength:offset:atIndex: (tile)
	VKMTL_C_RE_TGMEM = 99,
};
// The stage of C_RE_BUFFER / _BUFFER_OFFSET / _BYTES / _TEXTURE / _SAMPLER sent for setTile*: (0 vertex, 1 fragment;
// 2 object and 3 mesh are the mesh commands' stages, which C_RE_TEXTURE / C_RE_SAMPLER take too)
enum {
	VKMTL_TILE_STAGE = 4,
};

#endif
