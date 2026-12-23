// x86Sim: Metal 3 mesh commands in MetalSerializer's render stream, from libsimshim (simshim_mesh.m) to metalhostd
// (host/metalhostd/vkmtl.m, "Mesh commands from the simulator client").
//
// The simulator runtime carries no mesh shading: MTLSimDevice's mesh pipeline entry points abort ("not supported in
// the simulator"), and the render encoder MetalSerializer gives the client (MTLSimRenderCommandEncoder) has no object
// or mesh stage binds and no mesh draws (Metal's defaults: doesNotRecognizeSelector). libsimshim writes those calls as
// commands of its own into the encoder's stream, in the stream's format: an 8-byte header {u32 type, u32 total size}
// (the size counts the header; payloads padded to 4 bytes) then the payload. Apple's command types end at 0x98, past
// which MetalSerializer's render decoder throws "Unrecognized command", so metalhostd decodes the render segment in
// pieces around these commands and applies them to its encoder between the pieces.
//
// A mesh render pipeline descriptor goes to metalhostd through MetalSerializer's own render pipeline operation with
// XMS_MESH_RPD_MARKER in front of Metal's serialized MTLMeshRenderPipelineDescriptor.
//
// Plain C, no Apple headers: the pure parts are unit tested on Linux (tests/metal/native/test_mesh_client.py).
// Its numbers must not overlap those of the other wire headers here.
#ifndef SIMSHIM_MESHSTREAM_H
#define SIMSHIM_MESHSTREAM_H
#include <stdint.h>
#include <string.h>

enum {
	XMS_FIRST = 0x584d0001,  // 'XM' << 16 | 1
	// {u32 stage, u32 index, u32 buffer ref (0: nil), u32 0, u64 offset}
	XMS_BUFFER = XMS_FIRST,
	// {u32 stage, u32 index, u64 offset}
	XMS_BUFFER_OFFSET,
	// {u32 stage, u32 index, u32 length, u32 0, length bytes}
	XMS_BYTES,
	// {u32 stage, u32 index, u32 texture ref (0: nil), u32 0}
	XMS_TEXTURE,
	// {u32 stage, u32 index, u32 sampler ref (0: nil), u32 lod clamps given, f32 lodMinClamp, f32 lodMaxClamp}
	XMS_SAMPLER,
	// {u32 XMS_DRAW_THREADGROUPS or XMS_DRAW_THREADS, u32 grid[3], u32 object threads[3], u32 mesh threads[3]}
	XMS_DRAW,
	// {u32 indirect buffer ref, u32 0, u64 offset, u32 object threads[3], u32 mesh threads[3]}
	XMS_DRAW_INDIRECT,
	// {u32 length, length bytes of text}: metalhostd fails the command buffer with the text
	XMS_REFUSE,
	// {u32 index, u32 length}: the bytes of an object function's threadgroup memory argument
	XMS_OBJECT_MEMORY,
	XMS_LAST = XMS_OBJECT_MEMORY,
	XMS_RESERVED_LAST = 0x584d00ff,
};
enum { XMS_STAGE_OBJECT = 2, XMS_STAGE_MESH = 3 };  // the vkmtl wire's VKMTL_MESH_STAGE_*
enum { XMS_DRAW_THREADGROUPS = 0, XMS_DRAW_THREADS = 1 };

struct xms_buffer { uint32_t stage, index, ref, pad; uint64_t offset; };
struct xms_buffer_offset { uint32_t stage, index; uint64_t offset; };
struct xms_bytes { uint32_t stage, index, length, pad; };
struct xms_texture { uint32_t stage, index, ref, pad; };
struct xms_sampler { uint32_t stage, index, ref, lod; float min, max; };
struct xms_draw { uint32_t kind, grid[3], object[3], mesh[3]; };
struct xms_draw_indirect { uint32_t ref, pad; uint64_t offset; uint32_t object[3], mesh[3]; };
struct xms_refuse { uint32_t length; };
struct xms_object_memory { uint32_t index, length; };

// in front of the serialized descriptor of a mesh render pipeline
#define XMS_MESH_RPD_MARKER "x86sim-mesh-rpd"
enum { XMS_MESH_RPD_MARKER_LEN = 16 };  // with its NUL

static inline int xms_is_ours(uint32_t type) { return type >= XMS_FIRST && type <= XMS_RESERVED_LAST; }

static inline int xms_stage_ok(uint32_t stage) { return stage == XMS_STAGE_OBJECT || stage == XMS_STAGE_MESH; }

// The stream's total size of a command with an n-byte payload (MetalSerializer's getCommandBytes:forCommand:)
static inline uint64_t xms_total(uint64_t n) { return (n + 8 + 3) & ~(uint64_t)3; }

// The offset of the first of these commands at or after `off` in a segment of `len` bytes, or `len` when there is
// none. A header that does not fit, or a size under 8 or past the end, also answers `len`: MetalSerializer's decoder
// then meets it and reports it as it reports any bad stream.
static inline uint64_t xms_find(const uint8_t* buf, uint64_t off, uint64_t len)
{
	while (off + 8 <= len) {
		uint32_t type, size;
		memcpy(&type, buf + off, 4);
		memcpy(&size, buf + off + 4, 4);
		if (size < 8 || size > len - off) return len;
		if (xms_is_ours(type)) return off;
		off += size;
	}
	return len;
}

// Whether the payload of a command of this type (n bytes after its header) is whole: what metalhostd checks before
// it reads one. A type past XMS_LAST (a newer libsimshim) is not.
static inline int xms_payload_ok(uint32_t type, const uint8_t* p, uint64_t n)
{
	uint32_t a, b;
	switch (type) {
	case XMS_BUFFER: return n >= sizeof(struct xms_buffer) && (memcpy(&a, p, 4), xms_stage_ok(a));
	case XMS_BUFFER_OFFSET: return n >= sizeof(struct xms_buffer_offset) && (memcpy(&a, p, 4), xms_stage_ok(a));
	case XMS_TEXTURE: return n >= sizeof(struct xms_texture) && (memcpy(&a, p, 4), xms_stage_ok(a));
	case XMS_SAMPLER: return n >= sizeof(struct xms_sampler) && (memcpy(&a, p, 4), xms_stage_ok(a));
	case XMS_BYTES:
		if (n < sizeof(struct xms_bytes)) return 0;
		memcpy(&a, p, 4);
		memcpy(&b, p + 8, 4);
		return xms_stage_ok(a) && b <= n - sizeof(struct xms_bytes);
	case XMS_DRAW:
		if (n < sizeof(struct xms_draw)) return 0;
		memcpy(&a, p, 4);
		return a == XMS_DRAW_THREADGROUPS || a == XMS_DRAW_THREADS;
	case XMS_DRAW_INDIRECT: return n >= sizeof(struct xms_draw_indirect);
	case XMS_REFUSE:
		if (n < sizeof(struct xms_refuse)) return 0;
		memcpy(&a, p, 4);
		return a <= n - sizeof(struct xms_refuse);
	case XMS_OBJECT_MEMORY: return n >= sizeof(struct xms_object_memory);
	default: return 0;
	}
}

// Whether a Metal size (MTLSize's NSUInteger fields) fits the commands' 32-bit fields
static inline int xms_size_fits(uint64_t w, uint64_t h, uint64_t d)
{
	return w <= UINT32_MAX && h <= UINT32_MAX && d <= UINT32_MAX;
}

// Whether serialized descriptor bytes start with the mesh marker
static inline int xms_has_marker(const void* p, uint64_t n)
{
	return n >= XMS_MESH_RPD_MARKER_LEN && memcmp(p, XMS_MESH_RPD_MARKER, XMS_MESH_RPD_MARKER_LEN) == 0;
}
#endif
