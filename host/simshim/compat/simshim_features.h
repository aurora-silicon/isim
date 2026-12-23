// x86Sim: what MTLSimDevice answers for Metal's feature queries (simshim.c, shim_feat_install). In the iOS 27.3 runtime
// MTLSimDevice has none of them, so it inherits _MTLDevice's, which ask -[_MTLDeviceFeatureQueries familySupports...]:
// nearly all of those are -supportsFamily: 0, NO whatever families the device has. Metal fills its feature table from
// these answers (-[_MTLDeviceFeatureQueries initWithDevice:], before the device has that object, so every inherited
// one is NO there), its validation stops the process on a NO (a cube array texture, a swizzle, tessellation, a 64-bit
// atomic texture), and the debug layer asks a few more (MSAA depth and stencil resolve, layered rendering). Each row
// below answers one query: YES when this process claims the feature (one of the row's GPU families, as
// -supportsFamily: answers them) and the stack implements it end to end in the process's mode (client, wire,
// metalhostd and mtlvk, then Apple's compiled shader on Borealis (native) or metal2vulkan (translation)); else NO, as
// before. A public query a row names answers the same as Metal's own, so an app that asks first is told what the stack
// does. One exception, named in its row: a query Metal's own validation stops the process on has no NO an app could
// act on, so where the host refuses the feature by name (nil and an NSError, or a command buffer error) it answers YES
// and lets the host say so.
// - Native: a native AGX profile (above 1 and below 10000: metalhostd's 10 or 12 in a user app).
// - Translation: a Mac profile (10000 and up: metalhostd's 10001 in a user app on a translating host).
// - Profile 0 and 1 (every system process, and a device before its connect reply) answer NO to every row, as the
//   first four rows always did there: system UI keeps its answers (tests/metal/native/test_profile1_answers.py).
// - The indirect command buffer rows answer NO until simshim_icb.m's entry points are in (shim_feat_icb_row;
//   simshim.c asks shim_icb_ready): until then an app gets MTLSimDriver's, which abort.
// - The function pointer rows answer NO unless simshim_link.m's client is in (shim_feat_link_row; simshim.c asks
//   shim_link_ready): without it the tables are MTLSimDriver's, which abort.
// - A row that names an offer (VKMTL_OFFERS_*, vkmtl_proto.h) answers YES only where mtlvk read from Vulkan that the GPU has
//   the feature (simshim.c asks shim_carry_offers), so the answer follows the host's device and no list of chips.
// Features a family claims that no row answers keep Metal's NO; tests/metal/coverage/apicov-features.txt says why for
// each ("no" lines), and apicov-gaps.txt lists the ones with no public query for an app to ask first.
// Header-only so tests/metal/native/test_feature_queries.py and mtlprobe build it.
#ifndef SIMSHIM_FEATURES_H
#define SIMSHIM_FEATURES_H
#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>
#include <string.h>

// The GPU families a row names: any one of them claims the feature. AppleN is MTLGPUFamilyAppleN (1000 + N), which a
// device with a later Apple family has too; Mac2 is MTLGPUFamilyMac2 (2002), which the translating profile has.
#define SHIM_FAM_APPLE(n) (1u << ((n) - 1))   // Apple1 to Apple10: bits 0 to 9
#define SHIM_FAM_MAC2 (1u << 10)
#define SHIM_FAM_BITS 11
static inline long shim_feat_family(unsigned bit)
{
	return bit < 10 ? 1001 + (long) bit : 2002;
}

// The modes a row's feature works in
#define SHIM_MODE_NATIVE 1u
#define SHIM_MODE_TRANSLATION 2u
static inline unsigned shim_feat_mode(uint64_t profile)
{
	return profile >= 10000 ? SHIM_MODE_TRANSLATION : profile > 1 ? SHIM_MODE_NATIVE : 0;
}

// What the host's GPU offers (vkmtl_proto.h, VKMTL_OFFERS_*; test_feature_queries.py compares them)
#define SHIM_OFFERS_BC 1u
#define SHIM_OFFERS_FLOAT32_FILTER 2u
#define SHIM_OFFERS_BARYCENTRIC 4u
#define SHIM_OFFERS_QUERY_LOD 8u
#define SHIM_OFFERS_PULL_MODEL 16u
#define SHIM_OFFERS_MSAA32 32u
#define SHIM_OFFERS_TILE_48K 64u
#define SHIM_OFFERS_TILE_64K 128u

// The tile memory in bytes of a pass with several samples a pixel, from the offers: xt_tile_size (simshim_tilestream.h)
// works out its tile size with it, as mtlvk does (linux/mtlvk/src/offers.rs). 32 KB where nothing says
static inline unsigned shim_tile_memory(unsigned offers)
{
	return offers & SHIM_OFFERS_TILE_64K ? 65536 : offers & SHIM_OFFERS_TILE_48K ? 49152 : 32768;
}

struct shim_feat_row {
	const char* sel;       // the query MTLSimDevice answers: Metal's own (-[_MTLDevice ...]) or a public one
	const char* feature;   // its feature in tests/metal/coverage/apicov-features.txt
	unsigned families;     // SHIM_FAM_*
	unsigned modes;        // SHIM_MODE_*
	const char* why;
	unsigned offers;       // SHIM_OFFERS_*, all of which the host's GPU must offer; 0: any GPU does
};

static const struct shim_feat_row shim_feat_rows[] = {
	{ "supportsTextureCubeArray", "texture-cube-array", SHIM_FAM_APPLE(3) | SHIM_FAM_MAC2,
	  SHIM_MODE_NATIVE | SHIM_MODE_TRANSLATION,
	  "texture validation stops on a NO (Godot 4.7); both paths sample cube arrays (suite cube array cases)" },
	{ "supportsTextureSwizzle", "texture-swizzle", SHIM_FAM_APPLE(3) | SHIM_FAM_MAC2,
	  SHIM_MODE_NATIVE | SHIM_MODE_TRANSLATION,
	  "texture validation stops on a NO; mtlvk makes swizzled views on both paths" },
	{ "supportsTessellation", "tessellation", SHIM_FAM_APPLE(3) | SHIM_FAM_MAC2, SHIM_MODE_NATIVE | SHIM_MODE_TRANSLATION,
	  "only the native AGX build draws patches (modern_tess_*). Translation answers YES too: render pipeline "
	  "validation stops the process on a NO, and with YES the host refuses the pipeline or its draw by name" },
	{ "supportsLossyCompression", "lossy-compression", SHIM_FAM_APPLE(8), SHIM_MODE_NATIVE | SHIM_MODE_TRANSLATION,
	  "asked for every lossy texture (Impeller); nothing compresses, so a lossy texture is stored exactly" },
	{ "supportsBCTextureCompression", "bc-textures", SHIM_FAM_APPLE(7) | SHIM_FAM_MAC2,
	  SHIM_MODE_NATIVE | SHIM_MODE_TRANSLATION,
	  "games ask it before they load BC textures: BC1 to BC7 blocks stay as they are and the GPU samples them (suite "
	  "textures_bc*, coverage answers/bc_textures)", SHIM_OFFERS_BC },
	{ "supportsNonUniformThreadgroupSize", "nonuniform-threadgroups", SHIM_FAM_APPLE(4) | SHIM_FAM_MAC2,
	  SHIM_MODE_NATIVE | SHIM_MODE_TRANSLATION,
	  "dispatchThreads: runs partial threadgroups: AGX natively, metal2vulkan by its partial-threadgroups variant "
	  "(a kernel it cannot vary fails its command buffer by name); modern_nonuniform_threads_*" },
	{ "supports32BitFloatFiltering", "float32-filtering", SHIM_FAM_APPLE(7) | SHIM_FAM_MAC2,
	  SHIM_MODE_NATIVE | SHIM_MODE_TRANSLATION,
	  "a linear sampler of R32Float, RG32Float and RGBA32Float (coverage answers/float32_filtering)", SHIM_OFFERS_FLOAT32_FILTER },
	{ "isFloat32FilteringSupported", "float32-filtering", SHIM_FAM_APPLE(7) | SHIM_FAM_MAC2,
	  SHIM_MODE_NATIVE | SHIM_MODE_TRANSLATION,
	  "Metal's own: its format table lets the 32-bit float formats be filtered by it", SHIM_OFFERS_FLOAT32_FILTER },
	{ "supportsRasterOrderGroups", "raster-order-groups", SHIM_FAM_APPLE(4) | SHIM_FAM_MAC2,
	  SHIM_MODE_NATIVE | SHIM_MODE_TRANSLATION,
	  "AGX orders colour and device memory groups natively (modern_rog_*); metal2vulkan orders memory groups in "
	  "Borealis' sample interlock in a pipeline of one sample, where it orders every fragment of the pixel, and "
	  "refuses a multisampled one by name (the sample interlock orders only fragments sharing a covered sample)" },
	{ "areRasterOrderGroupsSupported", "raster-order-groups", SHIM_FAM_APPLE(4) | SHIM_FAM_MAC2,
	  SHIM_MODE_NATIVE | SHIM_MODE_TRANSLATION,
	  "the public query: Metal's own is -supportsFamily: Apple4, and both modes answer as the row above" },
	{ "supportsMSAADepthResolve", "msaa-depth-resolve", SHIM_FAM_APPLE(3) | SHIM_FAM_MAC2,
	  SHIM_MODE_NATIVE | SHIM_MODE_TRANSLATION,
	  "mtlvk resolves depth in the render pass by the attachment's filter (modern_msaa_depth_resolve_*)" },
	{ "supportsMSAADepthResolveFilter", "msaa-depth-resolve", SHIM_FAM_APPLE(3) | SHIM_FAM_MAC2,
	  SHIM_MODE_NATIVE | SHIM_MODE_TRANSLATION,
	  "the debug layer asks it for a Min or Max filter; mtlvk resolves by each (Vulkan's min and max resolve modes)" },
	{ "supportsMSAAStencilResolve", "msaa-stencil-resolve", SHIM_FAM_APPLE(5) | SHIM_FAM_MAC2,
	  SHIM_MODE_NATIVE | SHIM_MODE_TRANSLATION,
	  "the debug layer asks it; mtlvk resolves stencil by sample 0 (modern_msaa_stencil_resolve_sample0). The "
	  "DepthResolvedSample filter fails its command buffer by name, so -supportsMSAAStencilResolveFilter stays NO" },
	{ "supports32BitMSAA", "msaa-32bit", SHIM_FAM_APPLE(7) | SHIM_FAM_MAC2,
	  SHIM_MODE_NATIVE | SHIM_MODE_TRANSLATION,
	  "4 samples of a 32-bit float target and their resolve (coverage answers/float32_msaa)", SHIM_OFFERS_MSAA32 },
	{ "isMsaa32bSupported", "msaa-32bit", SHIM_FAM_APPLE(7) | SHIM_FAM_MAC2,
	  SHIM_MODE_NATIVE | SHIM_MODE_TRANSLATION,
	  "Metal's own: its format table goes by it, and texture validation stops the process on a NO", SHIM_OFFERS_MSAA32 },
	{ "supportsLayeredRendering", "layered-rendering", SHIM_FAM_APPLE(5) | SHIM_FAM_MAC2,
	  SHIM_MODE_NATIVE | SHIM_MODE_TRANSLATION,
	  "[[render_target_array_index]] picks the layer of a renderTargetArrayLength pass (modern_layered_rendering*)" },
	{ "supportsQueryTextureLOD", "query-texture-lod", SHIM_FAM_APPLE(7) | SHIM_FAM_MAC2,
	  SHIM_MODE_NATIVE | SHIM_MODE_TRANSLATION,
	  "calculate_clamped_lod and calculate_unclamped_lod in a fragment function (coverage answers/query_lod)", SHIM_OFFERS_QUERY_LOD },
	{ "supportsViewportAndScissorArray", "viewport-arrays", SHIM_FAM_APPLE(5) | SHIM_FAM_MAC2,
	  SHIM_MODE_NATIVE | SHIM_MODE_TRANSLATION,
	  "setViewports:count: and setScissorRects:count: reach Vulkan's 16 viewports; [[viewport_array_index]] picks one "
	  "(modern_viewport_arrays)" },
	{ "supportsStencilFeedback", "stencil-feedback", SHIM_FAM_APPLE(5) | SHIM_FAM_MAC2,
	  SHIM_MODE_NATIVE | SHIM_MODE_TRANSLATION,
	  "[[stencil]] fragment output: AGX natively, VK_EXT_shader_stencil_export on translation "
	  "(modern_stencil_feedback)" },
	{ "supportsShaderBarycentricCoordinates", "barycentric-coordinates", SHIM_FAM_APPLE(7) | SHIM_FAM_MAC2,
	  SHIM_MODE_NATIVE | SHIM_MODE_TRANSLATION,
	  "[[barycentric_coord]]: AGX natively (barycentric_position), VK_KHR_fragment_shader_barycentric on translation "
	  "(coverage answers/barycentric_coord)", SHIM_OFFERS_BARYCENTRIC },
	{ "supportsAtomicFloat", "float-atomics", SHIM_FAM_APPLE(7) | SHIM_FAM_MAC2,
	  SHIM_MODE_NATIVE | SHIM_MODE_TRANSLATION,
	  "atomic_float add: AGX natively, VK_EXT_shader_atomic_float on translation (modern_atomic_float_add)" },
	{ "supportsSIMDGroupMatrix", "simdgroup-matrix", SHIM_FAM_APPLE(7) | SHIM_FAM_MAC2,
	  SHIM_MODE_NATIVE | SHIM_MODE_TRANSLATION,
	  "simdgroup_matrix multiply is exact on both paths (modern_simdgroup_float8x8, _half8x8, _matmul16)" },
	{ "supportsPullModelInterpolation", "pull-model-interpolation", SHIM_FAM_APPLE(7) | SHIM_FAM_MAC2,
	  SHIM_MODE_NATIVE | SHIM_MODE_TRANSLATION,
	  "interpolant<> fragment inputs and their interpolate_at_* methods (coverage answers/pull_model)", SHIM_OFFERS_PULL_MODEL },
	{ "supportsAtomicUlongVoidMinMax", "atomics-64bit", SHIM_FAM_APPLE(9), SHIM_MODE_NATIVE,
	  "texture validation asks it for an RG32Uint atomic texture; AGX runs 64-bit min and max on buffers and textures "
	  "(modern_atomic64_*); translation runs the texture form as 64-bit image atomics where the Vulkan device "
	  "enables shaderImageInt64Atomics and fails it elsewhere (and claims no Apple9)" },
	{ "supportsGFXIndirectCommandBuffers", "indirect-command-buffers", SHIM_FAM_APPLE(3) | SHIM_FAM_MAC2,
	  SHIM_MODE_NATIVE | SHIM_MODE_TRANSLATION,
	  "simshim_icb.m encodes render commands on the CPU and metalhostd runs them on both paths; a kernel encodes "
	  "them natively, and translation refuses that kernel by name (mtlprobe features icb)" },
	{ "supportsCMPIndirectCommandBuffers", "compute-indirect-command-buffers", SHIM_FAM_APPLE(3) | SHIM_FAM_MAC2,
	  SHIM_MODE_NATIVE | SHIM_MODE_TRANSLATION,
	  "the same for compute commands (executeCommandsInBuffer: on a compute encoder): CPU-encoded on both paths, "
	  "GPU-encoded natively (mtlprobe features icb)" },
	{ "supportsFunctionPointers", "function-pointers", SHIM_FAM_APPLE(6) | SHIM_FAM_MAC2,
	  SHIM_MODE_NATIVE | SHIM_MODE_TRANSLATION,
	  "simshim_link.m carries linked functions, function handles and compute visible function tables, and mtlvk runs "
	  "them on both paths (coverage compute/visible_function_table, mtlprobe features function-pointers). "
	  "Render pipelines: the next row" },
	{ "supportsFunctionPointersFromRender", "function-pointers-render", SHIM_FAM_APPLE(6) | SHIM_FAM_MAC2,
	  SHIM_MODE_NATIVE,
	  "simshim_link.m carries fragment linked functions, their handles and tables, and added fragment binary "
	  "functions; mtlvk and the driver run them natively (suite modern_vft_fragment and modern_mtl4_fragment_binary, "
	  "coverage render/fragment_function_table and render/fragment_add_binary_functions). Vertex, tile, object and "
	  "mesh functions link nothing: simshim_link.m refuses their handles, tables and binary functions by name. "
	  "Translation refuses fragment tables (mtlvk, VFT_NEW_RENDER), so it answers NO there" },
};
#define SHIM_FEAT_N (sizeof shim_feat_rows / sizeof shim_feat_rows[0])

// The rows simshim_icb.m carries: simshim.c answers them NO until its entry points are in (shim_icb_ready)
static inline bool shim_feat_icb_row(size_t f)
{
	return f < SHIM_FEAT_N && (strcmp(shim_feat_rows[f].feature, "indirect-command-buffers") == 0 ||
		strcmp(shim_feat_rows[f].feature, "compute-indirect-command-buffers") == 0);
}

// The rows simshim_link.m carries: simshim.c answers them NO until the link client is in (shim_link_ready)
static inline bool shim_feat_link_row(size_t f)
{
	return f < SHIM_FEAT_N && (strcmp(shim_feat_rows[f].feature, "function-pointers") == 0 ||
		strcmp(shim_feat_rows[f].feature, "function-pointers-render") == 0);
}

// fams: the row's families this process has (SHIM_FAM_* bits, as -supportsFamily: answers them); the other bits are
// ignored. offers: what the host's GPU offers (SHIM_OFFERS_*)
static inline bool shim_feat_supported(size_t f, uint64_t profile, unsigned fams, unsigned offers)
{
	return f < SHIM_FEAT_N && (shim_feat_rows[f].modes & shim_feat_mode(profile)) &&
		(shim_feat_rows[f].families & fams) != 0 && (shim_feat_rows[f].offers & ~offers) == 0;
}

// arm64 encodes the NSInteger argument at byte 16. Also accept the shorter
// encoding used by runtimes which omit the final offset.
static inline bool shim_compression_setter(const char* types)
{
	return types && (strcmp(types, "v24@0:8q16") == 0 || strcmp(types, "v24@0:8Q16") == 0 ||
	                 strcmp(types, "v24@0:8q") == 0 || strcmp(types, "v24@0:8Q") == 0);
}

// The compression type a texture descriptor keeps (-[MTLTextureDescriptor setCompressionType:], simshim.c): Lossy (1)
// is kept as Lossless (0), every other type as it is. With Apple8 in a user app's families (native profiles 10 and 12),
// Flutter's Impeller asks for lossy textures, and the app's own Metal then stops it: "MTLTextureDescriptor has
// compressionType set to MTLTextureCompressionTypeLossy, but the pixel format MTLPixelFormatBGRA8Unorm does not support
// lossy compression" (flame-klondike). Nothing in this stack compresses, so a lossless texture holds what the lossy one
// would have: the app sees the same pixels.
static inline long shim_kept_compression_type(long type)
{
	return type == 1 ? 0 : type;
}

#endif
