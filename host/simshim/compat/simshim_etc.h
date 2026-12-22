// x86Sim: which ETC2 and EAC textures keep their blocks on the host (simshim.c, shim_etc_*).
// MTLSimDriver stores every PVRTC, ETC2, EAC, ASTC and XR10 texture in a decoded format: +[MTLSimTexture
// getDecompressedFormat:] answers from a fixed table, with no device or host query; the device sends the host a texture
// of that format, and copyFromBuffer:toTexture: decodes the app's blocks with a compute kernel of its own (the CPU for
// replaceRegion:). The app still sees its format. That decode is the simulator's, not an Apple GPU's: the texture unit
// of an Apple GPU reads the blocks itself, and for the EAC 11-bit formats its values are c / 2047 and c / 1023 exactly
// as floats, where the decode path's R16 / RG16 codes read k / 65535 and k / 32767 (tests/metal/native/test_etc2.py
// checks the expected values against metal2vulkan's recordings of an Apple M3 Max).
// So each of the ten ETC2 and EAC formats keeps its own format wherever the host holds a texture of the descriptor
// directly: metalhostd asks mtlvk (FMT_HOLDS), which answers from metal2vulkan's plan for the descriptor, the Vulkan
// device's format and image format queries. Where the host does not (lavapipe holds none of them; no device stores
// blocks, so a ShaderWrite texture is decoded), the table's answer stands and MTLSimDriver decodes as before. The
// answer is the host's alone: no chip, driver or profile is tested here. A view takes its texture's answer. PVRTC,
// ASTC and the XR formats keep the table's answer.
// Header-only so tests/metal/native/test_etc2.py builds it on the host.
#ifndef SIMSHIM_ETC_H
#define SIMSHIM_ETC_H
#include <stdbool.h>
#include <stdint.h>
#include <string.h>

// EAC_R11Unorm 170, EAC_R11Snorm 172, EAC_RG11Unorm 174, EAC_RG11Snorm 176, EAC_RGBA8 178 and its sRGB form 179,
// ETC2_RGB8 180 and 181, ETC2_RGB8A1 182 and 183.
static inline bool shim_etc_passes(uint64_t format)
{
	return (format >= 170 && format <= 176 && format % 2 == 0) || (format >= 178 && format <= 183);
}

// The usages the host's answer depends on: ShaderRead, ShaderWrite, RenderTarget, PixelFormatView and ShaderAtomic.
// Metal's unknown usage (0) is the first four, and the private BlockWritesOnly (0x10000) is a ShaderWrite, as
// metal2vulkan takes them; other bits name no usage.
enum { SHIM_ETC_READ = 0x1, SHIM_ETC_WRITE = 0x2, SHIM_ETC_RENDER = 0x4, SHIM_ETC_VIEW = 0x10, SHIM_ETC_ATOMIC = 0x20 };
static inline uint64_t shim_etc_usage(uint64_t usage)
{
	const uint64_t every = SHIM_ETC_READ | SHIM_ETC_WRITE | SHIM_ETC_RENDER | SHIM_ETC_VIEW;
	if (usage == 0)
		return every;
	return (usage & (every | SHIM_ETC_ATOMIC)) | ((usage & 0x10000) ? SHIM_ETC_WRITE : 0);
}

// What the host is asked about, and what its answer is kept under: the format, those usages, the texture type and the
// storage mode (resourceOptions bits 4-7). The host is asked about a texture of 4 x 4 (x 4 for a 3D one), one level,
// one sample and one slice, so its answer depends on nothing else.
static inline uint64_t shim_etc_key(uint64_t format, uint64_t usage, uint64_t type, uint64_t options)
{
	return (format & 0xffff) | shim_etc_usage(usage) << 16 | (type & 0xff) << 40 | ((options >> 4) & 0xf) << 48;
}

// The format the host's texture gets: the app's own for an ETC2 or EAC format the host holds, else the table's.
static inline uint64_t shim_etc_host_format(uint64_t format, uint64_t table, bool holds)
{
	return holds && shim_etc_passes(format) ? format : table;
}

// getBytes and replaceRegion: of a texture whose blocks MTLSimDriver copies as they are (simshim.c, shim_etc_blocks): an
// ETC2 or EAC one that keeps its blocks, and every BC one (BC is not in its table). The blocks go to and from the right
// places, but its plain copy takes bytesPerRow for every row of texels, the height rounded up to a row of blocks (4),
// where Metal's layout for a block format has one row of bytesPerRow for each row of blocks: the caller's bytes, then
// three times as many past them. Measured on iOS 27.3: ETC2 and EAC for 2D textures a whole level at a time, BC1 for
// parts of a level, small levels, odd sizes, slices, cube faces, 3D textures and parts of them, with bytesPerImage and
// without, BC3 for whole and part levels (tests/metal/native/test_etc2.py has the numbers).
// BC1_RGBA 130 and 131, BC2 132 and 133, BC3 134 and 135, BC4 140 and 141, BC5 142 and 143, BC6H 150 and 151, BC7 152 and 153
static inline bool shim_bc(uint64_t format)
{
	return (format >= 130 && format <= 135) || (format >= 140 && format <= 143) || (format >= 150 && format <= 153);
}
static inline uint64_t shim_etc_block_bytes(uint64_t format)
{
	// BC1, BC4, EAC R11 (170, 172) and ETC2 RGB8 / RGB8A1 (180-183): 8; the other BC, EAC RG11 (174, 176) and EAC RGBA8
	// (178, 179): 16
	return format == 130 || format == 131 || format == 140 || format == 141 || format == 170 || format == 172 || format >= 180 ? 8 : 16;
}
static inline uint64_t shim_etc_row_bytes(uint64_t format, uint64_t width)
{
	return (width + 3) / 4 * shim_etc_block_bytes(format);
}
// What the client's copy takes: planes bytesPerImage apart, of bytesPerRow for each row of texels. 0 where that does not
// fit in 64 bits.
static inline uint64_t shim_etc_copied_bytes(uint64_t bpr, uint64_t bpi, uint64_t height, uint64_t depth)
{
	uint64_t last, before, n;
	if (!depth || __builtin_mul_overflow(bpr, (height + 3) / 4 * 4, &last) || __builtin_mul_overflow(bpi, depth - 1, &before) ||
	    __builtin_add_overflow(last, before, &n))
		return 0;
	return n;
}
// The region's blocks between two such layouts, and nothing between its rows or planes: those bytes are the caller's.
static inline void shim_etc_copy_blocks(uint8_t* to, const uint8_t* from, uint64_t format, uint64_t bpr, uint64_t bpi,
	uint64_t width, uint64_t height, uint64_t depth)
{
	for (uint64_t z = 0; z < depth; z++)
		for (uint64_t y = 0; y < (height + 3) / 4; y++)
			memcpy(to + z * bpi + y * bpr, from + z * bpi + y * bpr, shim_etc_row_bytes(format, width));
}

#endif
