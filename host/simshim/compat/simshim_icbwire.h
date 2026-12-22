// x86Sim: indirect command buffers between libsimshim (simshim_icb.m) and metalhostd (host/metalhostd/vkmtl.m,
// "Indirect command buffers from the simulator client").
//
// The simulator runtime (iOS 27.3) makes none: MTLSimDevice's newIndirectCommandBufferWithDescriptor: entry points
// abort ("not supported in the simulator"), its compute encoder's executeCommandsInBuffer: calls abort ("Not
// supported"), MTLSimArgumentEncoder's indirect command buffer and pipeline state setters raise, and MetalSerializer's
// host side reads none of the ICB commands its client writes (the render decoder's two execute handlers are empty and
// leave their payload in the stream; the blit decoder throws "Unrecognized command" at copy, optimize and reset).
// metalhostd's VKMTL device already carries CPU- and GPU-encoded indirect command buffers to mtlvk (VKMTL_ICB_*,
// linux/mtlvk/src/conn/icb.rs, icbgpu.rs). Between the two:
// - operations of their own (XI_OP_*), sent as MetalSerializer's operations with reply (message type 12) on the
//   resource connection, where MTLSimArgumentEncoder sends its own (so they stay in order with them): metalhostd takes
//   them before MetalSerializer's deserializer, which has no such type. Each is {u32 type, u32 size} (size counts the
//   8 bytes) then its body; every reply is struct xi_reply. An indirect command buffer lives in the deserializer's
//   object map as a buffer (its reference is MetalSerializer's buffer reference, so useResource: and MetalSerializer's
//   own commands name it, and MetalSerializer's buffer delete releases it);
// - compute stream commands of their own (XI_CS_*), in MetalSerializer's format: {u32 type, u32 total size} then the
//   payload, padded to 4 bytes. MetalSerializer's compute decoder stops at a type it does not know, so metalhostd
//   decodes a compute segment in pieces around them;
// - MetalSerializer's own commands (XI_APPLE_*: what its client encoders write for render executes and the blit
//   encoder's copy, optimize and reset), read by metalhostd with the layouts below.
//
// Plain C, no Apple headers: the pure parts are unit tested on Linux (tests/metal/native/test_icb_client.py).
// Its numbers must not overlap those of the other wire headers here.
#ifndef SIMSHIM_ICBWIRE_H
#define SIMSHIM_ICBWIRE_H
#include <stdint.h>
#include <string.h>

enum {
	// Operations ('XI' << 16 | n). Every one answers struct xi_reply; a refusal has status XI_REFUSED and the reason
	// after it.
	// struct xi_new -> ref: the buffer's reference; value: its size in commands
	XI_OP_NEW = 0x58490001,
	// struct xi_encode, then its entries -> nothing past the status (a call that cannot be carried is refused in the
	// entry: executing that command fails the command buffer)
	XI_OP_ENCODE = 0x58490002,
	// struct xi_ref -> value: the buffer's gpuResourceID, for kernels that encode into it (mtlvk's VKMTL_ICB_GPU)
	XI_OP_GPU_ID = 0x58490003,
	// struct xi_pso -> value: the pipeline's gpuResourceID in such a kernel (mtlvk's VKMTL_PSO_RID)
	XI_OP_PSO_ID = 0x58490004,
	// struct xi_args, then count u32 references -> nothing past the status: MTLArgumentEncoder's indirect command
	// buffer and pipeline state setters
	XI_OP_ARGS = 0x58490005,
	XI_OP_FIRST = XI_OP_NEW,
	XI_OP_LAST = XI_OP_ARGS,

	// Compute stream commands
	// struct xi_execute: executeCommandsInBuffer:withRange:
	XI_CS_EXECUTE = 0x58490081,
	// struct xi_execute_indirect: executeCommandsInBuffer:indirectBuffer:indirectBufferOffset:
	XI_CS_EXECUTE_INDIRECT = 0x58490082,
	XI_CS_FIRST = XI_CS_EXECUTE,
	XI_CS_LAST = XI_CS_EXECUTE_INDIRECT,
};

// MetalSerializer's own commands (iOS 27.3), as its client writes them; payloads packed (u64 fields unaligned)
enum {
	XI_APPLE_RE_EXECUTE_INDIRECT = 0x14,  // {u32 icb, u32 buffer, u64 offset}: 16 bytes
	XI_APPLE_RE_EXECUTE = 0x15,           // {u32 icb, u64 location, u64 length}: 20 bytes
	XI_APPLE_BLIT_COPY = 0x131,           // {u32 src, u32 dst, u64 location, u64 length, u64 dstIndex}: 32 bytes
	XI_APPLE_BLIT_OPTIMIZE = 0x138,       // {u32 icb, u64 location, u64 length}: 20 bytes
	XI_APPLE_BLIT_RESET = 0x139,          // {u32 icb, u64 location, u64 length}: 20 bytes
};

enum { XI_OK = 0, XI_REFUSED = -1 };

// the reply of every operation; status XI_REFUSED: len bytes of the reason follow
struct xi_reply {
	int32_t status;
	uint32_t ref;
	uint64_t value;
	uint32_t len, pad;
};

struct xi_op {
	uint32_t type, size;
};

// MTLIndirectCommandBufferDescriptor's inherit* properties (bit values: vkmtl_proto.h's VKMTL_ICB_INHERIT_*)
enum {
	XI_INHERIT_PIPELINE = 1u << 0,
	XI_INHERIT_BUFFERS = 1u << 1,
	XI_INHERIT_DEPTH_STENCIL = 1u << 2,
	XI_INHERIT_DEPTH_BIAS = 1u << 3,
	XI_INHERIT_CULL = 1u << 4,
	XI_INHERIT_DEPTH_CLIP = 1u << 5,
	XI_INHERIT_WINDING = 1u << 6,
	XI_INHERIT_FILL = 1u << 7,
};
// and what mtlvk refuses (VKMTL_ICB_FLAG_*)
enum {
	XI_FLAG_RAY_TRACING = 1u << 0,
	XI_FLAG_DYNAMIC_STRIDE = 1u << 1,
	XI_FLAG_COLOR_MAP = 1u << 2,
	XI_FLAG_MESH_BINDS = 1u << 3,
};

struct xi_new {
	struct xi_op op;
	uint32_t ref;  // the client's buffer reference (0: the deserializer makes references)
	uint32_t commandTypes;
	uint32_t inherit, flags;
	uint32_t maxVertexBufferBindCount, maxFragmentBufferBindCount, maxKernelBufferBindCount;
	uint32_t maxKernelThreadgroupMemoryBindCount;
	uint64_t maxCommandCount;
	uint64_t options;
};

struct xi_ref {
	struct xi_op op;
	uint32_t ref, pad;
};

enum { XI_PSO_COMPUTE = 0, XI_PSO_RENDER = 1 };  // mtlvk's PSO_RID kinds
struct xi_pso {
	struct xi_op op;
	uint32_t ref, kind;
};

enum { XI_ARGS_ICB = 0, XI_ARGS_RENDER = 1, XI_ARGS_COMPUTE = 2 };
struct xi_args {
	struct xi_op op;
	uint32_t encoder, kind;  // MTLSimArgumentEncoder's reference
	uint64_t first;          // the argument index of refs[0]
	uint32_t count, pad;
};

// XI_OP_ENCODE: the encoding calls of one buffer's commands, in the order they were made
struct xi_encode {
	struct xi_op op;
	uint32_t ref, count;
};
struct xi_entry {
	uint32_t index;   // the command
	uint16_t call;    // enum xi_call
	uint16_t size;    // payload bytes after this, a multiple of 4
};
enum xi_call {
	XI_RENDER_PIPELINE = 1,   // struct xi_obj
	XI_VERTEX_BUFFER,         // struct xi_buffer
	XI_FRAGMENT_BUFFER,       // struct xi_buffer
	XI_DRAW,                  // struct xi_draw
	XI_DRAW_INDEXED,          // struct xi_draw_indexed
	XI_CULL,                  // struct xi_value
	XI_WINDING,               // struct xi_value
	XI_FILL,                  // struct xi_value
	XI_DEPTH_CLIP,            // struct xi_value
	XI_DEPTH_BIAS,            // struct xi_depth_bias
	XI_DEPTH_STENCIL,         // struct xi_obj
	XI_COMPUTE_PIPELINE,      // struct xi_obj
	XI_KERNEL_BUFFER,         // struct xi_buffer
	XI_TG_MEMORY,             // struct xi_tg_memory
	XI_STAGE_IN,              // struct xi_region
	XI_DISPATCH_THREADGROUPS, // struct xi_dispatch
	XI_DISPATCH_THREADS,      // struct xi_dispatch
	XI_BARRIER,               // nothing
	XI_CLEAR_BARRIER,         // nothing
	XI_RESET,                 // nothing: reset of this command
	XI_REFUSE,                // struct xi_refuse, then len bytes: a call that is not carried
	XI_RESET_RANGE,           // struct xi_range: resetWithRange: (index unused)
	XI_CALL_LAST = XI_RESET_RANGE,
};

struct xi_obj {
	uint32_t ref, pad;  // 0: nil
};
struct xi_buffer {
	uint32_t ref, pad;  // 0: nil
	uint64_t offset, index;
};
struct xi_draw {
	uint64_t primitive, start, count, instances, baseInstance;
};
struct xi_draw_indexed {
	uint32_t primitive, indexType, ref, pad;
	uint64_t count, offset, instances;
	int64_t baseVertex;
	uint64_t baseInstance;
};
struct xi_value {
	uint32_t value, pad;
};
struct xi_depth_bias {
	float bias, slope, clamp;
	uint32_t pad;
};
struct xi_tg_memory {
	uint64_t length, index;
};
struct xi_region {
	uint64_t origin[3], size[3];
};
struct xi_dispatch {
	uint64_t grid[3], group[3];
};
struct xi_refuse {
	uint32_t len;
};
struct xi_range {
	uint64_t location, length;
};

struct xi_execute {
	uint32_t ref, pad;
	uint64_t location, length;
};
struct xi_execute_indirect {
	uint32_t ref, buffer;
	uint64_t offset;
};

// The payload size a call has (-1: unknown call); XI_REFUSE's is its least
static inline int xi_call_size(uint32_t call)
{
	switch (call) {
	case XI_RENDER_PIPELINE:
	case XI_DEPTH_STENCIL:
	case XI_COMPUTE_PIPELINE: return (int)sizeof(struct xi_obj);
	case XI_VERTEX_BUFFER:
	case XI_FRAGMENT_BUFFER:
	case XI_KERNEL_BUFFER: return (int)sizeof(struct xi_buffer);
	case XI_DRAW: return (int)sizeof(struct xi_draw);
	case XI_DRAW_INDEXED: return (int)sizeof(struct xi_draw_indexed);
	case XI_CULL:
	case XI_WINDING:
	case XI_FILL:
	case XI_DEPTH_CLIP: return (int)sizeof(struct xi_value);
	case XI_DEPTH_BIAS: return (int)sizeof(struct xi_depth_bias);
	case XI_TG_MEMORY: return (int)sizeof(struct xi_tg_memory);
	case XI_STAGE_IN: return (int)sizeof(struct xi_region);
	case XI_DISPATCH_THREADGROUPS:
	case XI_DISPATCH_THREADS: return (int)sizeof(struct xi_dispatch);
	case XI_BARRIER:
	case XI_CLEAR_BARRIER:
	case XI_RESET: return 0;
	case XI_REFUSE: return (int)sizeof(struct xi_refuse);
	case XI_RESET_RANGE: return (int)sizeof(struct xi_range);
	default: return -1;
	}
}

// Whether one entry's payload (n bytes) is whole: what metalhostd checks before it reads it
static inline int xi_entry_ok(uint32_t call, const uint8_t* p, uint64_t n)
{
	int want = xi_call_size(call);
	if (want < 0 || n < (uint64_t)want || n % 4) return 0;
	if (call == XI_REFUSE) {
		uint32_t len;
		memcpy(&len, p, 4);
		return len <= n - sizeof(struct xi_refuse);
	}
	return n == (uint64_t)want;
}

// The entries of an XI_OP_ENCODE body after struct xi_encode (n bytes): 1 if all `count` are whole and nothing
// follows them
static inline int xi_entries_ok(const uint8_t* p, uint64_t n, uint32_t count)
{
	uint64_t at = 0;
	for (uint32_t i = 0; i < count; i++) {
		struct xi_entry e;
		if (n - at < sizeof e) return 0;
		memcpy(&e, p + at, sizeof e);
		at += sizeof e;
		if (e.size > n - at || !xi_entry_ok(e.call, p + at, e.size)) return 0;
		at += e.size;
	}
	return at == n;
}

// The bytes an entry takes with its payload (payloads are padded to 4)
static inline uint32_t xi_entry_bytes(uint32_t payload) { return (uint32_t)sizeof(struct xi_entry) + ((payload + 3u) & ~3u); }

static inline int xi_is_cs(uint32_t type) { return type >= XI_CS_FIRST && type <= XI_CS_LAST; }
static inline int xi_is_apple_blit(uint32_t type)
{
	return type == XI_APPLE_BLIT_COPY || type == XI_APPLE_BLIT_OPTIMIZE || type == XI_APPLE_BLIT_RESET;
}

// The offset of the first command at or after `off` that `ours` takes, in a segment's commands (len bytes); len if
// none, or where a command's size does not hold together
static inline uint64_t xi_find(const uint8_t* buf, uint64_t off, uint64_t len, int (*ours)(uint32_t))
{
	while (off + 8 <= len) {
		uint32_t type, size;
		memcpy(&type, buf + off, 4);
		memcpy(&size, buf + off + 4, 4);
		if (size < 8 || size > len - off) return len;
		if (ours(type)) return off;
		off += size;
	}
	return len;
}

// MetalSerializer's own ICB commands and ours, read whole: 1 if the payload (n bytes) holds the fields
struct xi_cmd {
	uint32_t icb, other;  // other: the indirect buffer (execute indirect) or the destination (copy)
	uint64_t location, length, index;  // execute indirect: location is the offset
};
static inline int xi_read_cmd(uint32_t type, const uint8_t* p, uint64_t n, struct xi_cmd* c)
{
	memset(c, 0, sizeof *c);
	switch (type) {
	case XI_APPLE_RE_EXECUTE_INDIRECT:
		if (n < 16) return 0;
		memcpy(&c->icb, p, 4), memcpy(&c->other, p + 4, 4), memcpy(&c->location, p + 8, 8);
		return 1;
	case XI_APPLE_RE_EXECUTE:
	case XI_APPLE_BLIT_OPTIMIZE:
	case XI_APPLE_BLIT_RESET:
		if (n < 20) return 0;
		memcpy(&c->icb, p, 4), memcpy(&c->location, p + 4, 8), memcpy(&c->length, p + 12, 8);
		return 1;
	case XI_APPLE_BLIT_COPY:
		if (n < 32) return 0;
		memcpy(&c->icb, p, 4), memcpy(&c->other, p + 4, 4), memcpy(&c->location, p + 8, 8), memcpy(&c->length, p + 16, 8);
		memcpy(&c->index, p + 24, 8);
		return 1;
	case XI_CS_EXECUTE: {
		struct xi_execute e;
		if (n < sizeof e) return 0;
		memcpy(&e, p, sizeof e);
		c->icb = e.ref, c->location = e.location, c->length = e.length;
		return 1;
	}
	case XI_CS_EXECUTE_INDIRECT: {
		struct xi_execute_indirect e;
		if (n < sizeof e) return 0;
		memcpy(&e, p, sizeof e);
		c->icb = e.ref, c->other = e.buffer, c->location = e.offset;
		return 1;
	}
	default:
		return 0;
	}
}

// The first command of [location, location + length) a refusal list names (refused[i]: command i's reason, or
// NULL), or -1. count: the buffer's commands; a range past it is mtlvk's to refuse
static inline int64_t xi_first_refused(const char* const* refused, uint64_t count, uint64_t location, uint64_t length)
{
	if (!refused || location >= count) return -1;
	uint64_t end = length > count - location ? count : location + length;
	for (uint64_t i = location; i < end; i++)
		if (refused[i]) return (int64_t)i;
	return -1;
}

#endif
