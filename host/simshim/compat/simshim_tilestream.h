// x86Sim: Metal 3 tile commands in MetalSerializer's render stream, from libsimshim (simshim_tile.m) to metalhostd
// (host/metalhostd/vkmtl.m, "Tile render pipelines and tile commands from the simulator client").
//
// The simulator runtime carries no tile shading: MTLSimDevice's tile pipeline entry points abort ("not supported in
// the simulator"), and the render encoder MetalSerializer gives the client (MTLSimRenderCommandEncoder) raises on
// every tile stage bind, on setThreadgroupMemoryLength:offset:atIndex: and on dispatchThreadsPerTile:. libsimshim
// writes those calls as commands of its own into the encoder's stream, in the stream's format: an 8-byte header
// {u32 type, u32 total size} (the size counts the header; payloads padded to 4 bytes) then the payload. Apple's
// command types end at 0x98, past which MetalSerializer's render decoder throws "Unrecognized command", so
// metalhostd decodes the render segment in pieces around these commands and applies them to its encoder between the
// pieces (as it does for the mesh commands of simshim_meshstream.h).
//
// A tile render pipeline goes to metalhostd through MetalSerializer's render pipeline operation: XT_TILE_RPD_MARKER,
// then struct xt_tile_rpd and the label's and tile function name's bytes. The tile function travels as MetalSerializer's
// own reference of it (MTLSimFunction's functionRef, as a vertex or fragment function in Apple's serialized render
// descriptors), which metalhostd's deserializer turns back into its function. metalhostd asks its VKMTL device for the
// pipeline (TILE_RPS_NEW); the pipeline's reference comes back in the operation's reply, a refusal as its error.
//
// Plain C, no Apple headers: the pure parts are unit tested on Linux (tests/metal/native/test_tile_client.py).
// Its stream types are 0x58540001-0x585400ff, which no other wire header here may use.
#ifndef SIMSHIM_TILESTREAM_H
#define SIMSHIM_TILESTREAM_H
#include <stdint.h>
#include <string.h>

enum {
	XT_FIRST = 0x58540001,  // 'XT' << 16 | 1
	// {u32 index, u32 buffer ref (0: nil), u64 offset}: setTileBuffer:offset:atIndex: (and each of setTileBuffers:)
	XT_BUFFER = XT_FIRST,
	// {u32 index, u32 0, u64 offset}: setTileBufferOffset:atIndex:
	XT_BUFFER_OFFSET,
	// {u32 index, u32 length, length bytes}: setTileBytes:length:atIndex:
	XT_BYTES,
	// {u32 index, u32 texture ref (0: nil)}: setTileTexture:atIndex: (and each of setTileTextures:)
	XT_TEXTURE,
	// {u32 index, u32 sampler ref (0: nil), u32 lod clamps given, f32 lodMinClamp, f32 lodMaxClamp}: setTileSamplerState*
	XT_SAMPLER,
	// {u32 index, u32 length, u32 offset}: setThreadgroupMemoryLength:offset:atIndex:
	XT_TGMEM,
	// {u32 width, u32 height, u32 depth}: dispatchThreadsPerTile:
	XT_DISPATCH,
	// {u32 length, length bytes of text}: metalhostd fails the command buffer with the text
	XT_REFUSE,
	// {u64 tileWidth, tileHeight, imageblockSampleLength, threadgroupMemoryLength} as the encoder's render pass names
	// them, in front of its first XT_TGMEM or XT_DISPATCH where one is not 0: MetalSerializer's copy of the descriptor
	// has none
	XT_PASS,
	// {u32 defaultRasterSampleCount, u32 MTLVisibilityResultType} of the encoder's render pass, its first command where
	// one is not 0: the same copy has neither
	XT_PASS_COUNTS,
	XT_LAST = XT_PASS_COUNTS,
	XT_RESERVED_LAST = 0x585400ff,
};

struct xt_buffer { uint32_t index, ref; uint64_t offset; };
struct xt_buffer_offset { uint32_t index, pad; uint64_t offset; };
struct xt_bytes { uint32_t index, length; };
struct xt_texture { uint32_t index, ref; };
struct xt_sampler { uint32_t index, ref, lod; float min, max; };
struct xt_tgmem { uint32_t index, length, offset; };
struct xt_dispatch { uint32_t width, height, depth; };
struct xt_refuse { uint32_t length; };
struct xt_pass { uint64_t tile_width, tile_height, sample_length, threadgroup_length; };
struct xt_pass_counts { uint32_t raster_samples, visibility_type; };

// in front of a tile render pipeline sent through MetalSerializer's render pipeline operation
#define XT_TILE_RPD_MARKER "x86sim-tile-rpd"
enum { XT_TILE_RPD_MARKER_LEN = 16 };  // with its NUL
enum { XT_TILE_RPD_VERSION = 3, XT_TILE_RPD_COLORS = 8 };
// after the marker: what metalhostd builds its MTLTileRenderPipelineDescriptor from, then labelLength bytes of the
// label and functionLength bytes of the tile function's name (UTF-8, no NUL; for its log). Version 2 adds functionRef,
// the tile function's MetalSerializer reference, version 3 ask. metalhostd refuses another version by name.
struct xt_tile_rpd {
	uint32_t version, rasterSampleCount, threadgroupSizeMatchesTileSize, maxTotalThreadsPerThreadgroup;
	uint32_t colorPixelFormats[XT_TILE_RPD_COLORS];
	uint32_t labelLength, functionLength;
	uint32_t functionRef;
	// the number (low word first) libsimshim asks metalhostd for the pipeline's imageblockSampleLength by, once it is
	// made (XT_ASK_SAMPLE); 0: it will not ask
	uint32_t ask[2];
};

// The key of that question, a dictionary {XT_ASK_SAMPLE: u64 number} on a connection of simshim's own
// (shim_host_ask), and of its answer, the u64 length. An explicit imageblock's struct is in the tile function's
// bitcode, which mtlvk reads as it makes the pipeline; MetalSerializer's reply has no room for it.
#define XT_ASK_SAMPLE "x86simTileSample"

static inline int xt_is_ours(uint32_t type) { return type >= XT_FIRST && type <= XT_RESERVED_LAST; }

// The stream's total size of a command with an n-byte payload (MetalSerializer's getCommandBytes:forCommand:)
static inline uint64_t xt_total(uint64_t n) { return (n + 8 + 3) & ~(uint64_t)3; }

// The offset of the first of these commands at or after `off` in a segment of `len` bytes, or `len` when there is
// none. A header that does not fit, or a size under 8 or past the end, also answers `len`: MetalSerializer's decoder
// then meets it and reports it as it reports any bad stream.
static inline uint64_t xt_find(const uint8_t* buf, uint64_t off, uint64_t len)
{
	while (off + 8 <= len) {
		uint32_t type, size;
		memcpy(&type, buf + off, 4);
		memcpy(&size, buf + off + 4, 4);
		if (size < 8 || size > len - off) return len;
		if (xt_is_ours(type)) return off;
		off += size;
	}
	return len;
}

// Whether the payload of a command of this type (n bytes after its header) is whole: what metalhostd checks before
// it reads one. A type past XT_LAST (a newer libsimshim) is not.
static inline int xt_payload_ok(uint32_t type, const uint8_t* p, uint64_t n)
{
	uint32_t a;
	switch (type) {
	case XT_BUFFER: return n >= sizeof(struct xt_buffer);
	case XT_BUFFER_OFFSET: return n >= sizeof(struct xt_buffer_offset);
	case XT_TEXTURE: return n >= sizeof(struct xt_texture);
	case XT_SAMPLER: return n >= sizeof(struct xt_sampler);
	case XT_TGMEM: return n >= sizeof(struct xt_tgmem);
	case XT_DISPATCH: return n >= sizeof(struct xt_dispatch);
	case XT_BYTES:
		if (n < sizeof(struct xt_bytes)) return 0;
		memcpy(&a, p + 4, 4);
		return a <= n - sizeof(struct xt_bytes);
	case XT_REFUSE:
		if (n < sizeof(struct xt_refuse)) return 0;
		memcpy(&a, p, 4);
		return a <= n - sizeof(struct xt_refuse);
	case XT_PASS: return n >= sizeof(struct xt_pass);
	case XT_PASS_COUNTS: return n >= sizeof(struct xt_pass_counts);
	default: return 0;
	}
}

// Whether a Metal size or count (NSUInteger) fits the commands' 32-bit fields
static inline int xt_fits(uint64_t w, uint64_t h, uint64_t d)
{
	return w <= UINT32_MAX && h <= UINT32_MAX && d <= UINT32_MAX;
}

// Whether serialized descriptor bytes start with the tile marker
static inline int xt_has_marker(const void* p, uint64_t n)
{
	return n >= XT_TILE_RPD_MARKER_LEN && memcmp(p, XT_TILE_RPD_MARKER, XT_TILE_RPD_MARKER_LEN) == 0;
}

// The version of the struct xt_tile_rpd after the marker, 0 when not even that is there
static inline uint32_t xt_tile_rpd_version(const uint8_t* p, uint64_t n)
{
	uint32_t v;
	if (n < sizeof v) return 0;
	memcpy(&v, p, sizeof v);
	return v;
}

// Whether the bytes after the marker are a whole struct xt_tile_rpd of this version with its two strings
static inline int xt_tile_rpd_ok(const uint8_t* p, uint64_t n)
{
	struct xt_tile_rpd r;
	if (n < sizeof r) return 0;
	memcpy(&r, p, sizeof r);
	return r.version == XT_TILE_RPD_VERSION && (uint64_t)r.labelLength + r.functionLength <= n - sizeof r;
}

// A colour pixel format's texel in an imageblock: its bytes and the alignment it sits at (a component's, a packed
// format's word). 0 for a format with no tile layout on Apple GPUs that the native path takes (tests/metal/native/
// isr2_targets.py: the same formats and numbers, checked by test_tile_client.py).
static inline int xt_texel(uint32_t format, uint32_t* size, uint32_t* align)
{
	static const uint8_t t[][3] = {
		{ 10, 1, 1 }, { 11, 1, 1 }, { 12, 1, 1 }, { 13, 1, 1 }, { 14, 1, 1 },                // R8
		{ 20, 2, 2 }, { 22, 2, 2 }, { 23, 2, 2 }, { 24, 2, 2 }, { 25, 2, 2 },                // R16
		{ 30, 2, 1 }, { 31, 2, 1 }, { 32, 2, 1 }, { 33, 2, 1 }, { 34, 2, 1 },                // RG8
		{ 40, 2, 2 }, { 41, 2, 2 }, { 42, 2, 2 }, { 43, 2, 2 },                              // packed 16-bit
		{ 53, 4, 4 }, { 54, 4, 4 }, { 55, 4, 4 },                                            // R32
		{ 60, 4, 2 }, { 62, 4, 2 }, { 63, 4, 2 }, { 64, 4, 2 }, { 65, 4, 2 },                // RG16
		{ 70, 4, 1 }, { 71, 4, 1 }, { 72, 4, 1 }, { 73, 4, 1 }, { 74, 4, 1 },                // RGBA8
		{ 80, 4, 1 }, { 81, 4, 1 },                                                          // BGRA8
		{ 90, 4, 4 }, { 91, 4, 4 }, { 92, 4, 4 }, { 93, 4, 4 }, { 94, 4, 4 },                // packed 32-bit
		{ 103, 8, 4 }, { 104, 8, 4 }, { 105, 8, 4 },                                         // RG32
		{ 110, 8, 2 }, { 112, 8, 2 }, { 113, 8, 2 }, { 114, 8, 2 }, { 115, 8, 2 },           // RGBA16
		{ 123, 16, 4 }, { 124, 16, 4 }, { 125, 16, 4 },                                      // RGBA32
	};
	for (size_t i = 0; i < sizeof t / sizeof *t; i++)
		if (t[i][0] == format) {
			*size = t[i][1];
			*align = t[i][2];
			return 1;
		}
	return 0;
}

// Metal's imageblockSampleLength of a tile (or render) pipeline with these colour formats (0: none): each set
// format's texel in index order, at its alignment, the end not rounded (metal2vulkan's imageblock_sample_length, as
// Apple's driver answers). -1 - i when colour attachment i's format has no texel here.
static inline int64_t xt_imageblock_sample_length(const uint32_t formats[XT_TILE_RPD_COLORS])
{
	uint64_t end = 0;
	for (int i = 0; i < XT_TILE_RPD_COLORS; i++) {
		uint32_t size, align;
		if (!formats[i]) continue;
		if (!xt_texel(formats[i], &size, &align)) return -1 - i;
		end = (end + align - 1) / align * align + size;
	}
	return (int64_t)end;
}

// The same of a tile pipeline whose function names an explicit imageblock struct of `size` bytes aligned to `align` (0:
// none): the struct lies behind the colours, from a multiple of 8 or of its own larger alignment, and the end is not
// rounded. This is the sample size Apple's compiler writes into its output (applegpu-nt 27.3 for g15s and g17s;
// test_tile_client.py lists the sets of structs and formats; for colours alone the same field is what an M3 Max and an M4 answered). It counts the formats
// tile memory holds as halves so: the packed 16-bit ones and RGB10A2Uint, 6 or 8 bytes. What macOS answers an app for
// a pipeline with a struct has not been read from a Mac.
static inline int64_t xt_tile_sample_length(const uint32_t formats[XT_TILE_RPD_COLORS], uint32_t struct_size, uint32_t struct_align)
{
	uint64_t end = 0, start = struct_align > 8 ? struct_align : 8;
	int64_t colours = xt_imageblock_sample_length(formats);
	if (colours < 0 || !struct_size) return colours;
	for (int i = 0; i < XT_TILE_RPD_COLORS; i++) {
		uint32_t f = formats[i], size, align;
		if (!f) continue;
		xt_texel(f, &size, &align);
		if ((f >= 40 && f <= 43) || f == 91) size = f == 40 ? 6 : 8, align = 2;
		end = (end + align - 1) / align * align + size;
	}
	return (int64_t)((end + start - 1) / start * start + struct_size);
}

// Bytes a pixel of a colour attachment holds in tile memory: its texel's, except the formats kept as four or three
// halves there, and the one and two channel sRGB ones, kept as RGBA8. A8Unorm and the extended range formats have no
// tile pipeline (xt_texel), but a pass may have one: their texel's. 0 for no attachment; 8 for a format not known here.
static inline uint32_t xt_tile_bytes(uint32_t format)
{
	uint32_t size, align;
	switch (format) {
	case 0: return 0;
	case 1: return 1;                                    // A8Unorm
	case 11: case 31: return 4;                          // R8Unorm_sRGB, RG8Unorm_sRGB
	case 40: return 6;                                   // B5G6R5Unorm
	case 41: case 42: case 43: case 91: return 8;        // A1BGR5Unorm, ABGR4Unorm, BGR5A1Unorm, RGB10A2Uint
	case 554: case 555: return 4;                        // BGR10_XR, BGR10_XR_sRGB
	default: return xt_texel(format, &size, &align) ? size : 8;
	}
}

// The tile size of a render pass, what its encoder's tileWidth and tileHeight answer. `width` and `height` are the
// descriptor's: an app that names a size gets it (or a refusal by name). Where it names none, the largest tile whose
// pixels fit its memory. With one sample a pixel that is 32 KB, the smallest native chip's, and a pixel holds its colours,
// or imageblockSampleLength where that is more, in steps of 8 bytes. The tile is square, as the native path's tile passes
// are, and mtlvk begins a pass that dispatches a tile function with this same size. With more samples Borealis takes a
// size of its own whatever a pass asks for, so the answer is its rule (agx_select_tile_size): the colours alone in
// `memory` bytes, which the driver tells (simshim_features.h shim_tile_memory), and at most 2048 samples a tile, so 32x16
// at four. The pass then names this size to mtlvk (simshim_tile.m cb_render_encoder), which works out the driver's too
// (conn/tile.rs `tile_size`); tile_size.tsv holds both to one list.
static inline void xt_tile_size(const uint32_t formats[XT_TILE_RPD_COLORS], uint32_t samples, uint32_t memory,
                                uint64_t sample_length, uint64_t* width, uint64_t* height)
{
	uint64_t held = 0;
	if (*width || *height) return;
	for (int i = 0; i < XT_TILE_RPD_COLORS; i++) held += xt_tile_bytes(formats[i]);
	*width = *height = 16;
	if (samples <= 1) {
		if (sample_length > held) held = sample_length < 1024 ? sample_length : 1024;
		if ((held + 7) / 8 * 8 * 1024 <= 32768) *width = *height = 32;
		return;
	}
	held = held ? (held + 7) / 8 * 8 * samples : 8 * samples;
	if (samples * 1024 <= 2048 && held * 1024 <= memory) *width = *height = 32;
	else if (samples * 512 <= 2048 && held * 512 <= memory) *width = 32;
}
#endif
