// x86Sim MetalCoverage: textures: types, formats, views, textures over buffers.
#import "mtlcov.h"
#include <sys/mman.h>
#include <unistd.h>
#import <IOSurface/IOSurfaceRef.h>

// replaceRegion then getBytes of every slice/level/plane of a texture type: the bytes come back.
static NSString* round_trip(id<MTLDevice> dev, MTLTextureType type, NSUInteger samples) {
	MTLTextureDescriptor* d = [MTLTextureDescriptor new];
	d.textureType = type;
	d.pixelFormat = MTLPixelFormatRGBA8Unorm;
	d.width = 16; d.height = type == MTLTextureType1D || type == MTLTextureType1DArray ? 1 : 16;
	d.depth = type == MTLTextureType3D ? 4 : 1;
	d.arrayLength = (type == MTLTextureType2DArray || type == MTLTextureType1DArray || type == MTLTextureTypeCubeArray) ? 3 : 1;
	d.sampleCount = samples;
	d.storageMode = MTLStorageModeShared;
	if (samples > 1) d.storageMode = MTLStorageModePrivate;
	d.usage = MTLTextureUsageShaderRead | (samples > 1 ? MTLTextureUsageRenderTarget : 0);
	id<MTLTexture> t = [dev newTextureWithDescriptor:d];
	if (!t) return @"newTextureWithDescriptor: nil";
	if (t.textureType != type || t.width != d.width || t.arrayLength != d.arrayLength) return @"descriptor not kept";
	if (samples > 1) return nil;  // made; not CPU accessible
	NSUInteger slices = d.arrayLength * (type == MTLTextureTypeCube || type == MTLTextureTypeCubeArray ? 6 : 1);
	NSUInteger bpr = d.width * 4, bpi = bpr * d.height, n = bpi * d.depth;
	uint8_t *in = malloc(n), *out = malloc(n);
	for (NSUInteger s = 0; s < slices; s++) {
		for (NSUInteger i = 0; i < n; i++) in[i] = (uint8_t)(i * 13 + s * 101);
		MTLRegion r = MTLRegionMake3D(0, 0, 0, d.width, d.height, d.depth);
		[t replaceRegion:r mipmapLevel:0 slice:s withBytes:in bytesPerRow:bpr bytesPerImage:bpi];
		memset(out, 0, n);
		[t getBytes:out bytesPerRow:bpr bytesPerImage:bpi fromRegion:r mipmapLevel:0 slice:s];
		if (memcmp(in, out, n)) { free(in); free(out); return [NSString stringWithFormat:@"slice %lu differs", (unsigned long)s]; }
	}
	free(in); free(out);
	return nil;
}

#define TYPE_TEST(nm, type, samples, claim)                                                                       \
	MC_TEST(texture, nm, "MTLDevice newTextureWithDescriptor:;MTLTexture replaceRegion:mipmapLevel:slice:withBytes:bytesPerRow:bytesPerImage:;" \
	        "MTLTexture getBytes:bytesPerRow:bytesPerImage:fromRegion:mipmapLevel:slice:;MTLTexture textureType;MTLTexture width;"           \
	        "MTLTexture height;MTLTexture depth;MTLTexture arrayLength;MTLTexture sampleCount;MTLTexture pixelFormat") {                       \
		MC_CLAIM(claim);                                                                                          \
		NSString* e = round_trip(dev, type, samples);                                                              \
		MC_CHECK(!e, @"%@", e);                                                                                    \
		return MC_PASS;                                                                                            \
	}
TYPE_TEST(type_1d, MTLTextureType1D, 1, YES)
TYPE_TEST(type_1d_array, MTLTextureType1DArray, 1, YES)
TYPE_TEST(type_2d, MTLTextureType2D, 1, YES)
TYPE_TEST(type_2d_array, MTLTextureType2DArray, 1, YES)
TYPE_TEST(type_3d, MTLTextureType3D, 1, YES)
TYPE_TEST(type_cube, MTLTextureTypeCube, 1, YES)
TYPE_TEST(type_cube_array, MTLTextureTypeCubeArray, 1, [dev supportsFamily:MTLGPUFamilyApple4] || [dev supportsFamily:MTLGPUFamilyMac2])
TYPE_TEST(type_2d_multisample, MTLTextureType2DMultisample, 4, YES)

// Formats an iPhone app uses: write a texel pattern, read it back unchanged.
MC_TEST(texture, formats, "MTLDevice newTextureWithDescriptor:;MTLTexture replaceRegion:mipmapLevel:withBytes:bytesPerRow:;"
        "MTLTexture getBytes:bytesPerRow:fromRegion:mipmapLevel:") {
	struct { MTLPixelFormat f; int bpp; const char* n; } fs[] = {
		{ MTLPixelFormatR8Unorm, 1, "R8Unorm" }, { MTLPixelFormatR8Uint, 1, "R8Uint" }, { MTLPixelFormatRG8Unorm, 2, "RG8Unorm" },
		{ MTLPixelFormatR16Float, 2, "R16Float" }, { MTLPixelFormatR16Uint, 2, "R16Uint" }, { MTLPixelFormatRGBA8Unorm, 4, "RGBA8" },
		{ MTLPixelFormatRGBA8Unorm_sRGB, 4, "RGBA8_sRGB" }, { MTLPixelFormatBGRA8Unorm, 4, "BGRA8" }, { MTLPixelFormatRGB10A2Unorm, 4, "RGB10A2" },
		{ MTLPixelFormatRG11B10Float, 4, "RG11B10F" }, { MTLPixelFormatRGB9E5Float, 4, "RGB9E5" }, { MTLPixelFormatR32Float, 4, "R32Float" },
		{ MTLPixelFormatRG16Float, 4, "RG16Float" }, { MTLPixelFormatRGBA16Float, 8, "RGBA16Float" }, { MTLPixelFormatRG32Float, 8, "RG32Float" },
		{ MTLPixelFormatRGBA16Uint, 8, "RGBA16Uint" }, { MTLPixelFormatRGBA32Float, 16, "RGBA32Float" }, { MTLPixelFormatRGBA32Uint, 16, "RGBA32Uint" },
		{ MTLPixelFormatBGR10_XR, 4, "BGR10_XR" }, { MTLPixelFormatBGRA10_XR, 8, "BGRA10_XR" },
	};
	NSMutableArray* bad = [NSMutableArray array];
	for (size_t i = 0; i < sizeof fs / sizeof *fs; i++) {
		id<MTLTexture> t = mc_tex(dev, fs[i].f, 8, 8, MTLTextureUsageShaderRead);
		if (!t) { [bad addObject:[NSString stringWithFormat:@"%s:nil", fs[i].n]]; continue; }
		NSUInteger bpr = 8 * fs[i].bpp, n = bpr * 8;
		uint8_t in[1024], out[1024];
		for (NSUInteger k = 0; k < n; k++) in[k] = (uint8_t)(k * 37 + 11);
		if (fs[i].f == MTLPixelFormatR16Float || fs[i].f == MTLPixelFormatRG16Float || fs[i].f == MTLPixelFormatRGBA16Float)
			for (NSUInteger k = 0; k < n; k += 2) in[k + 1] &= 0x3b;  // finite halves (no NaN payloads to canonicalize)
		if (fs[i].f == MTLPixelFormatR32Float || fs[i].f == MTLPixelFormatRG32Float || fs[i].f == MTLPixelFormatRGBA32Float)
			for (NSUInteger k = 0; k < n; k += 4) in[k + 3] &= 0x3f;
		if (fs[i].f == MTLPixelFormatRG11B10Float || fs[i].f == MTLPixelFormatRGB9E5Float) continue;  // packed floats: canonical forms vary
		[t replaceRegion:MTLRegionMake2D(0, 0, 8, 8) mipmapLevel:0 withBytes:in bytesPerRow:bpr];
		memset(out, 0, n);
		[t getBytes:out bytesPerRow:bpr fromRegion:MTLRegionMake2D(0, 0, 8, 8) mipmapLevel:0];
		if (memcmp(in, out, n)) [bad addObject:@(fs[i].n)];
	}
	MC_CHECK(bad.count == 0, @"%@", [bad componentsJoinedByString:@" "]);
	return MC_PASS;
}

MC_TEST(texture, views_swizzle, "MTLTexture newTextureViewWithPixelFormat:;MTLTexture newTextureViewWithPixelFormat:textureType:levels:slices:;"
        "MTLTexture newTextureViewWithPixelFormat:textureType:levels:slices:swizzle:;MTLTexture parentTexture;MTLTexture swizzle;"
        "MTLTexture parentRelativeLevel;MTLTexture parentRelativeSlice") {
	MTLTextureDescriptor* d = [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:MTLPixelFormatRGBA8Unorm width:8 height:8 mipmapped:YES];
	d.textureType = MTLTextureType2DArray; d.arrayLength = 2;
	d.storageMode = MTLStorageModeShared;
	d.usage = MTLTextureUsageShaderRead | MTLTextureUsagePixelFormatView;
	id<MTLTexture> t = [dev newTextureWithDescriptor:d];
	uint32_t px[64];
	for (int i = 0; i < 64; i++) px[i] = 0x44332211;
	[t replaceRegion:MTLRegionMake2D(0, 0, 8, 8) mipmapLevel:0 slice:1 withBytes:px bytesPerRow:32 bytesPerImage:0];
	id<MTLTexture> v1 = [t newTextureViewWithPixelFormat:MTLPixelFormatRGBA8Uint];
	id<MTLTexture> v2 = [t newTextureViewWithPixelFormat:MTLPixelFormatRGBA8Unorm textureType:MTLTextureType2D levels:NSMakeRange(0, 1) slices:NSMakeRange(1, 1)];
	MTLTextureSwizzleChannels sw = MTLTextureSwizzleChannelsMake(MTLTextureSwizzleBlue, MTLTextureSwizzleGreen, MTLTextureSwizzleRed, MTLTextureSwizzleOne);
	id<MTLTexture> v3 = [t newTextureViewWithPixelFormat:MTLPixelFormatRGBA8Unorm textureType:MTLTextureType2D levels:NSMakeRange(0, 1) slices:NSMakeRange(1, 1) swizzle:sw];
	MC_NOTNIL(v1, nil); MC_NOTNIL(v2, nil); MC_NOTNIL(v3, nil);
	MC_CHECK(v2.parentTexture == t, @"parent %p", v2.parentTexture);
	uint32_t got = 0;
	[v2 getBytes:&got bytesPerRow:4 fromRegion:MTLRegionMake2D(3, 3, 1, 1) mipmapLevel:0];
	MC_CHECK(got == 0x44332211, @"view of slice 1 reads %08x", got);
	MC_CHECK(v3.swizzle.red == MTLTextureSwizzleBlue, @"swizzle not kept");
	MC_CLIENT_CHECK(v2.parentRelativeSlice == 1, @"parentRelativeSlice %lu (MTLSimTexture's own)", (unsigned long)v2.parentRelativeSlice);
	return MC_PASS;
}

MC_TEST(texture, over_buffer, "MTLBuffer newTextureWithDescriptor:offset:bytesPerRow:;MTLTexture buffer;MTLTexture bufferOffset;MTLTexture bufferBytesPerRow") {
	NSUInteger align = [dev minimumLinearTextureAlignmentForPixelFormat:MTLPixelFormatRGBA8Unorm];
	NSUInteger bpr = ((16 * 4 + align - 1) / align) * align;
	id<MTLBuffer> b = mc_buf(dev, bpr * 16 + align);
	MTLTextureDescriptor* d = [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:MTLPixelFormatRGBA8Unorm width:16 height:16 mipmapped:NO];
	d.storageMode = MTLStorageModeShared;
	d.usage = MTLTextureUsageShaderRead | MTLTextureUsageShaderWrite;
	id<MTLTexture> t = [b newTextureWithDescriptor:d offset:align bytesPerRow:bpr];
	MC_NOTNIL(t, nil);
	MC_CHECK(t.buffer == b && t.bufferOffset == align && t.bufferBytesPerRow == bpr, @"buffer properties");
	((uint32_t*)((uint8_t*)b.contents + align + bpr * 5))[7] = 0xdeadbeef;
	uint32_t v = 0;
	[t getBytes:&v bytesPerRow:4 fromRegion:MTLRegionMake2D(7, 5, 1, 1) mipmapLevel:0];
	MC_CHECK(v == 0xdeadbeef, @"texel (7,5) %08x: the texture does not see the buffer's bytes", v);
	return MC_PASS;
}

MC_TEST(texture, compressed_astc_etc, "MTLDevice newTextureWithDescriptor:;MTLTexture replaceRegion:mipmapLevel:withBytes:bytesPerRow:") {
	// one 4x4 ASTC block and one ETC2 block, uploaded and read back as blocks
	MTLPixelFormat fs[] = { MTLPixelFormatASTC_4x4_LDR, MTLPixelFormatETC2_RGB8, MTLPixelFormatEAC_RGBA8 };
	NSUInteger bs[] = { 16, 8, 16 };
	for (int i = 0; i < 3; i++) {
		id<MTLTexture> t = mc_tex(dev, fs[i], 4, 4, MTLTextureUsageShaderRead);
		MC_NOTNIL(t, nil);
		uint8_t in[16], out[16] = { 0 };
		for (int k = 0; k < 16; k++) in[k] = (uint8_t)(k * 29 + 3);
		[t replaceRegion:MTLRegionMake2D(0, 0, 4, 4) mipmapLevel:0 withBytes:in bytesPerRow:bs[i]];
		[t getBytes:out bytesPerRow:bs[i] fromRegion:MTLRegionMake2D(0, 0, 4, 4) mipmapLevel:0];
		MC_CHECK(!memcmp(in, out, bs[i]), @"format %lu block differs", (unsigned long)fs[i]);
	}
	return MC_PASS;
}

// n bytes that end where a page without access begins: a read past them stops the test
static const uint8_t* at_end(const uint8_t* bytes, size_t n) {
	const size_t page = (size_t)getpagesize();
	uint8_t* p = mmap(NULL, 2 * page, PROT_READ | PROT_WRITE, MAP_ANON | MAP_PRIVATE, -1, 0);
	if (p == MAP_FAILED || mprotect(p + page, page, PROT_NONE)) return NULL;
	return memcpy(p + page - n, bytes, n);
}
// The blocks of an array's slice (4 by 4 blocks of w x h texels and `size` bytes), then 2 by 2 of them in its middle, both
// from memory that ends with them, and the slice read back with room for a block between its rows: only the region's
// blocks change, in the texture and in the app's memory
static MCStatus regions(id<MTLDevice> dev, NSMutableString* detail, MTLPixelFormat f, NSUInteger w, NSUInteger h, NSUInteger size) {
	MTLTextureDescriptor* d = [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:f width:4 * w height:4 * h mipmapped:NO];
	d.textureType = MTLTextureType2DArray; d.arrayLength = 2; d.usage = MTLTextureUsageShaderRead; d.storageMode = MTLStorageModeShared;
	id<MTLTexture> t = [dev newTextureWithDescriptor:d];
	MC_CHECK(t, @"no array of format %lu", (unsigned long)f);
	uint8_t all[256], part[80], got[2048];
	for (int i = 0; i < 256; i++) all[i] = (uint8_t)(i * 7 + 1);
	for (int i = 0; i < 80; i++) part[i] = (uint8_t)(i * 13 + 5);
	memset(got, 0xa5, sizeof got);
	const uint8_t *a = at_end(all, 16 * size), *b = at_end(part, 5 * size);
	MC_CHECK(a && b, @"no pages");
	[t replaceRegion:MTLRegionMake2D(0, 0, 4 * w, 4 * h) mipmapLevel:0 slice:1 withBytes:a bytesPerRow:4 * size bytesPerImage:16 * size];
	[t replaceRegion:MTLRegionMake2D(w, h, 2 * w, 2 * h) mipmapLevel:0 slice:1 withBytes:b bytesPerRow:3 * size bytesPerImage:6 * size];
	[t getBytes:got bytesPerRow:5 * size bytesPerImage:20 * size fromRegion:MTLRegionMake2D(0, 0, 4 * w, 4 * h) mipmapLevel:0 slice:1];
	for (NSUInteger i = 0; i < sizeof got; i++) {
		const NSUInteger y = i / (5 * size), x = i % (5 * size) / size, k = i % size;
		const BOOL in = y >= 1 && y < 3 && x >= 1 && x < 3;
		const uint8_t want = y > 3 || x > 3 ? 0xa5 : in ? part[((y - 1) * 3 + x - 1) * size + k] : all[(y * 4 + x) * size + k];
		MC_CHECK(got[i] == want, @"format %lu, row %lu block %lu byte %lu%s: %#x, want %#x", (unsigned long)f, (unsigned long)y, (unsigned long)x,
			(unsigned long)k, y > 3 ? " (past the app's bytes)" : x > 3 ? " (between its rows)" : in ? " (the part)" : "", got[i], want);
	}
	return MC_PASS;
}
#define REGIONS "MTLTexture replaceRegion:mipmapLevel:slice:withBytes:bytesPerRow:bytesPerImage:;MTLTexture getBytes:bytesPerRow:bytesPerImage:fromRegion:mipmapLevel:slice:"
MC_TEST(texture, regions_etc2, REGIONS) { return regions(dev, detail, MTLPixelFormatETC2_RGB8, 4, 4, 8); }
MC_TEST(texture, regions_eac, REGIONS) { return regions(dev, detail, MTLPixelFormatEAC_RG11Unorm, 4, 4, 16); }
MC_TEST(texture, regions_astc4x4, REGIONS) { return regions(dev, detail, MTLPixelFormatASTC_4x4_LDR, 4, 4, 16); }
MC_TEST(texture, regions_astc8x5, REGIONS) { return regions(dev, detail, MTLPixelFormatASTC_8x5_LDR, 8, 5, 16); }
MC_TEST(texture, regions_bc, REGIONS) {
	MC_CLAIM(dev.supportsBCTextureCompression);
	if (!dev.supportsBCTextureCompression) MC_SKIPF(@"the device answers NO to BC textures");
	MCStatus s = regions(dev, detail, MTLPixelFormatBC1_RGBA, 4, 4, 8);
	return s == MC_PASS ? regions(dev, detail, MTLPixelFormatBC7_RGBAUnorm, 4, 4, 16) : s;
}

// PVRTC goes a whole level at a time, with bytesPerRow 0: a slice's second level there and back, from memory that ends with
// it, and the app's bytes after it stay
MC_TEST(texture, regions_pvrtc, REGIONS) {
#pragma clang diagnostic push
#pragma clang diagnostic ignored "-Wdeprecated-declarations"
	const MTLPixelFormat fs[] = { MTLPixelFormatPVRTC_RGBA_4BPP, MTLPixelFormatPVRTC_RGBA_2BPP };
#pragma clang diagnostic pop
	for (int f = 0; f < 2; f++) {
		const NSUInteger n = 16 * 16 * (f ? 2 : 4) / 8;
		MTLTextureDescriptor* d = [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:fs[f] width:32 height:32 mipmapped:YES];
		d.textureType = MTLTextureType2DArray; d.arrayLength = 2; d.usage = MTLTextureUsageShaderRead; d.storageMode = MTLStorageModeShared;
		id<MTLTexture> t = [dev newTextureWithDescriptor:d];
		MC_CHECK(t, @"no array of format %lu", (unsigned long)fs[f]);
		uint8_t all[128], got[1024];
		for (int i = 0; i < 128; i++) all[i] = (uint8_t)(i * 7 + 1);
		memset(got, 0xa5, sizeof got);
		const uint8_t* a = at_end(all, n);
		MC_CHECK(a, @"no pages");
		[t replaceRegion:MTLRegionMake2D(0, 0, 16, 16) mipmapLevel:1 slice:1 withBytes:a bytesPerRow:0 bytesPerImage:0];
		[t getBytes:got bytesPerRow:0 bytesPerImage:0 fromRegion:MTLRegionMake2D(0, 0, 16, 16) mipmapLevel:1 slice:1];
		for (NSUInteger i = 0; i < sizeof got; i++)
			MC_CHECK(got[i] == (i < n ? all[i] : 0xa5), @"format %lu, byte %lu%s: %#x, want %#x", (unsigned long)fs[f], (unsigned long)i,
				i < n ? "" : " (past the app's bytes)", got[i], i < n ? all[i] : 0xa5);
	}
	return MC_PASS;
}

MC_TEST(texture, memoryless, "MTLDevice newTextureWithDescriptor:") {
	MC_CLAIM([dev supportsFamily:MTLGPUFamilyApple2]);
	MTLTextureDescriptor* d = [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:MTLPixelFormatDepth32Float width:64 height:64 mipmapped:NO];
	d.storageMode = MTLStorageModeMemoryless;
	d.usage = MTLTextureUsageRenderTarget;
	id<MTLTexture> t = [dev newTextureWithDescriptor:d];
	MC_NOTNIL(t, nil);
	MC_CHECK(t.storageMode == MTLStorageModeMemoryless, @"storageMode %lu", (unsigned long)t.storageMode);
	return MC_PASS;
}

// 16-bit packed formats: every iOS GPU has them (Apple1+); a Mac's GPUs do not
MC_TEST(texture, formats_packed16, "MTLDevice newTextureWithDescriptor:") {
	MC_CLAIM([dev supportsFamily:MTLGPUFamilyApple1]);
	MTLPixelFormat fs[] = { MTLPixelFormatB5G6R5Unorm, MTLPixelFormatA1BGR5Unorm, MTLPixelFormatABGR4Unorm, MTLPixelFormatBGR5A1Unorm };
	for (int i = 0; i < 4; i++) {
		id<MTLTexture> t = mc_tex(dev, fs[i], 8, 8, MTLTextureUsageShaderRead);
		MC_NOTNIL(t, nil);
		uint16_t in[64], out[64] = { 0 };
		for (int k = 0; k < 64; k++) in[k] = (uint16_t)(k * 997 + 3);
		[t replaceRegion:MTLRegionMake2D(0, 0, 8, 8) mipmapLevel:0 withBytes:in bytesPerRow:16];
		[t getBytes:out bytesPerRow:16 fromRegion:MTLRegionMake2D(0, 0, 8, 8) mipmapLevel:0];
		MC_CHECK(!memcmp(in, out, sizeof in), @"format %lu differs", (unsigned long)fs[i]);
	}
	return MC_PASS;
}

// A pipeline of a packed 16-bit format. The same one of an ordinary format goes first, so that its time holds the compiler's
// start: once, on a machine at a load of 100, the packed one alone passed the 20 seconds a test has.
MC_TEST(texture, packed16_pipeline, "MTLDevice newRenderPipelineStateWithDescriptor:error:") {
	MC_CLAIM([dev supportsFamily:MTLGPUFamilyApple1]);
	const MTLPixelFormat fs[] = { MTLPixelFormatBGRA8Unorm, MTLPixelFormatB5G6R5Unorm };
	for (int i = 0; i < 2; i++) {
		NSError* err = nil;
		const CFAbsoluteTime t0 = CFAbsoluteTimeGetCurrent();
		id<MTLRenderPipelineState> p = mc_rps(dev, MC_MSL "vertex float4 v(uint i [[vertex_id]]) { return float4(i == 1 ? 3 : -1, i == 2 ? 3 : -1, 0.5, 1); }\n"
			"fragment float4 f() { return float4(1, 0.5, 0, 1); }\n", @"v", @"f", fs[i], &err);
		[detail appendFormat:@"%sformat %lu in %d ms", i ? ", " : "", (unsigned long)fs[i], (int)((CFAbsoluteTimeGetCurrent() - t0) * 1000)];
		fprintf(stderr, "packed16_pipeline: %s\n", detail.UTF8String);  // a test that hangs has no result line
		MC_CHECK(p, @" no pipeline: %@", err.localizedDescription);
	}
	return MC_PASS;
}

// A sampler's lodBias and reductionMode (Apple10 in Apple's feature tables). Before it a reduction leaves the sample as it
// is; so may a bias, which this stack applies where the GPU's sampler has it (docs/METAL.md).
static NSString* const SAMPLER_SRC = MC_MSL
	"struct V { float4 p [[position]]; float2 uv; };\n"
	"vertex V vs(uint v [[vertex_id]]) { V o; o.uv = float2(v & 1, v >> 1); o.p = float4(o.uv * 2 - 1, 0.5, 1); return o; }\n"
	"fragment float4 fs(V i [[stage_in]], texture2d<float> t [[texture(0)]], sampler s [[sampler(0)]]) { return t.sample(s, i.uv); }\n"
	"fragment float4 mid(V i [[stage_in]], texture2d<float> t [[texture(0)]], sampler s [[sampler(0)]]) {\n"
	"  return t.sample(s, float2(0.5), level(0)); }\n";

static NSString* sampled(id<MTLDevice> dev, NSString* fs, id<MTLTexture> src, MTLSamplerDescriptor* sd, uint32_t want) {
	NSError* err = nil;
	id<MTLSamplerState> s = [dev newSamplerStateWithDescriptor:sd];
	id<MTLRenderPipelineState> p = mc_rps(dev, SAMPLER_SRC, @"vs", fs, MTLPixelFormatRGBA8Unorm, &err);
	if (!s || !p) return [NSString stringWithFormat:@"sampler %@ pipeline %@ %@", s, p, err.localizedDescription];
	id<MTLTexture> t = mc_tex(dev, MTLPixelFormatRGBA8Unorm, 16, 16, MTLTextureUsageRenderTarget | MTLTextureUsageShaderRead);
	MTLRenderPassDescriptor* rp = [MTLRenderPassDescriptor renderPassDescriptor];
	rp.colorAttachments[0].texture = t;
	rp.colorAttachments[0].loadAction = MTLLoadActionClear;
	rp.colorAttachments[0].storeAction = MTLStoreActionStore;
	id<MTLCommandBuffer> cb = [mc_queue(dev) commandBuffer];
	id<MTLRenderCommandEncoder> re = [cb renderCommandEncoderWithDescriptor:rp];
	[re setRenderPipelineState:p];
	[re setFragmentTexture:src atIndex:0];
	[re setFragmentSamplerState:s atIndex:0];
	[re drawPrimitives:MTLPrimitiveTypeTriangleStrip vertexStart:0 vertexCount:4];
	[re endEncoding];
	NSString* e = mc_run(cb);
	if (e) return e;
	NSUInteger w = mc_count_wrong_rgba8(t, want, 1);
	return w ? [NSString stringWithFormat:@"%lu texels wrong, (8,8) = %08x, want %08x", (unsigned long)w, mc_texel_rgba8(t, 8, 8), want] : nil;
}

MC_TEST(texture, sampler_bias_and_reduction, "MTLSamplerDescriptor lodBias;MTLSamplerDescriptor reductionMode") {
	if (@available(iOS 26.0, *)) {
		BOOL reads = [dev supportsFamily:MTLGPUFamilyApple10] || ![dev supportsFamily:MTLGPUFamilyApple8];
		// 16x16 texels on 16x16 pixels: level 0, and level 2 with a bias of 2
		MTLTextureDescriptor* td = [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:MTLPixelFormatRGBA8Unorm width:16 height:16 mipmapped:YES];
		id<MTLTexture> t = [dev newTextureWithDescriptor:td];
		uint32_t level[5] = { 0xff0000ff, 0xff00ff00, 0xffff0000, 0xff00ffff, 0xffffffff }, px[256];
		for (int l = 0; l < 5; l++) {
			for (int i = 0; i < 256; i++) px[i] = level[l];
			[t replaceRegion:MTLRegionMake2D(0, 0, 16 >> l, 16 >> l) mipmapLevel:l withBytes:px bytesPerRow:4 * (16 >> l)];
		}
		MTLSamplerDescriptor* sd = [MTLSamplerDescriptor new];
		sd.minFilter = sd.magFilter = MTLSamplerMinMagFilterLinear;
		sd.mipFilter = MTLSamplerMipFilterLinear;
		NSString* e = sampled(dev, @"fs", t, sd, level[0]);
		MC_CHECK(!e, @"no bias: %@", e);
		sd.lodBias = 2;
		sd.label = @"biased; L";
		MC_CHECK([[dev newSamplerStateWithDescriptor:sd].label isEqual:sd.label], @"label");
		MTLSamplerDescriptor* bare = [MTLSamplerDescriptor new];
		NSString* none = [dev newSamplerStateWithDescriptor:bare].label;
		bare.lodBias = 2;
		NSString* l = [dev newSamplerStateWithDescriptor:bare].label;
		MC_CHECK(l == none || [l isEqual:none], @"label of none: %@, without a bias %@", l, none);
		e = sampled(dev, @"fs", t, sd, level[2]);
		if (e && !reads) e = sampled(dev, @"fs", t, sd, level[0]);
		MC_CHECK(!e, @"lodBias 2: %@", e);
		sd.lodBias = 0;
		// between four texels, two of 40 and two of 200 in red, the other way round in green
		uint32_t four[4] = { 0xff00c828, 0xff0028c8, 0xff00c828, 0xff0028c8 };
		id<MTLTexture> q = mc_tex(dev, MTLPixelFormatRGBA8Unorm, 2, 2, MTLTextureUsageShaderRead);
		[q replaceRegion:MTLRegionMake2D(0, 0, 2, 2) mipmapLevel:0 withBytes:four bytesPerRow:8];
		uint32_t mean = 0xff007878, least = 0xff002828, most = 0xff00c8c8;
		e = sampled(dev, @"mid", q, sd, mean);
		MC_CHECK(!e, @"weighted average: %@", e);
		sd.reductionMode = MTLSamplerReductionModeMinimum;
		e = sampled(dev, @"mid", q, sd, reads ? least : mean);
		MC_CHECK(!e, @"minimum: %@", e);
		sd.reductionMode = MTLSamplerReductionModeMaximum;
		e = sampled(dev, @"mid", q, sd, reads ? most : mean);
		MC_CHECK(!e, @"maximum: %@", e);
		return MC_PASS;
	}
	MC_SKIPF(@"before iOS 26");
}

// 200 samplers made in a row, each of its own bias, all kept, then each one sampled with: more than are on their way to
// Metal's process at once (libsimshim's slots). None is nil, none waits long, and each has its own bias.
MC_TEST(texture, many_biased_samplers, "MTLSamplerDescriptor lodBias") {
	if (@available(iOS 26.0, *)) {
		enum { N = 200 };
		if ([dev supportsFamily:MTLGPUFamilyApple8] && ![dev supportsFamily:MTLGPUFamilyApple10]) MC_SKIPF(@"a GPU before Apple10");
		NSError* err = nil;
		id<MTLRenderPipelineState> p = mc_rps(dev, SAMPLER_SRC, @"vs", @"fs", MTLPixelFormatRGBA8Unorm, &err);
		MC_NOTNIL(p, err);
		// level l is 60 l in red: a bias of b, between two levels, is 60 b
		MTLTextureDescriptor* td = [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:MTLPixelFormatRGBA8Unorm width:16 height:16 mipmapped:YES];
		id<MTLTexture> t = [dev newTextureWithDescriptor:td];
		uint32_t px[256];
		for (int l = 0; l < 5; l++) {
			for (int i = 0; i < 256; i++) px[i] = 0xff000000u | 60 * l;
			[t replaceRegion:MTLRegionMake2D(0, 0, 16 >> l, 16 >> l) mipmapLevel:l withBytes:px bytesPerRow:4 * (16 >> l)];
		}
		MTLSamplerDescriptor* sd = [MTLSamplerDescriptor new];
		sd.minFilter = sd.magFilter = MTLSamplerMinMagFilterLinear;
		sd.mipFilter = MTLSamplerMipFilterLinear;
		// one after the other, then from as many threads as the system gives
		for (int threads = 0; threads < 2; threads++) {
			__strong id<MTLSamplerState>* all = (__strong id<MTLSamplerState>*)calloc(N, sizeof(id));
			double* each = calloc(N, sizeof(double));
			void (^make)(size_t) = ^(size_t i) {
				MTLSamplerDescriptor* d = [sd copy];
				d.lodBias = 4.0f * (i + 1) / N;
				double a = CFAbsoluteTimeGetCurrent();
				all[i] = [dev newSamplerStateWithDescriptor:d];
				each[i] = CFAbsoluteTimeGetCurrent() - a;
			};
			double t0 = CFAbsoluteTimeGetCurrent(), most = 0;
			if (threads) dispatch_apply(N, dispatch_get_global_queue(QOS_CLASS_USER_INITIATED, 0), make);
			else for (int i = 0; i < N; i++) make(i);
			double took = CFAbsoluteTimeGetCurrent() - t0;
			int nil_ = 0, wrong = 0, one = -1;
			for (int i = 0; i < N; i++) { most = MAX(most, each[i]); if (!all[i]) nil_++; }
			// one row of 200 pixels, each drawn with its sampler
			id<MTLTexture> row = mc_tex(dev, MTLPixelFormatRGBA8Unorm, 16 * N, 16, MTLTextureUsageRenderTarget);
			MTLRenderPassDescriptor* rp = [MTLRenderPassDescriptor renderPassDescriptor];
			rp.colorAttachments[0].texture = row;
			rp.colorAttachments[0].loadAction = MTLLoadActionClear;
			rp.colorAttachments[0].storeAction = MTLStoreActionStore;
			id<MTLCommandBuffer> cb = [mc_queue(dev) commandBuffer];
			id<MTLRenderCommandEncoder> re = [cb renderCommandEncoderWithDescriptor:rp];
			[re setRenderPipelineState:p];
			[re setFragmentTexture:t atIndex:0];
			for (int i = 0; i < N; i++) {
				[re setViewport:(MTLViewport){ 16.0 * i, 0, 16, 16, 0, 1 }];
				[re setFragmentSamplerState:all[i] atIndex:0];
				[re drawPrimitives:MTLPrimitiveTypeTriangleStrip vertexStart:0 vertexCount:4];
			}
			[re endEncoding];
			NSString* e = mc_run(cb);
			MC_CHECK(!e, @"%@", e);
			for (int i = 0; i < N; i++) {
				int got = mc_texel_rgba8(row, 16 * i + 8, 8) & 0xff;
				if (abs(got - (int)lround(240.0 * (i + 1) / N)) > 2 && !wrong++) one = i;
			}
			for (int i = 0; i < N; i++) all[i] = nil;
			free(all);
			free(each);
			printf("MTLCOV SAMPLERS %d %s in %.1f ms, the longest %.1f ms, %d nil, %d wrong\n", N, threads ? "from threads" : "in a row", took * 1000, most * 1000, nil_, wrong);
			fflush(stdout);
			MC_CHECK(!nil_, @"%d samplers are nil", nil_);
			MC_CHECK(!wrong, @"%d samplers without their own bias, the first %d", wrong, one);
			MC_CHECK(most < 1, @"one sampler took %.0f ms", most * 1000);
		}
		return MC_PASS;
	}
	MC_SKIPF(@"before iOS 26");
}

// A shared texture handle (not in the iOS SDK) around a surface the app made: a texture of the surface's own format, or none.
@protocol SharedTexture
- (id)initWithIOSurface:(IOSurfaceRef)s label:(NSString*)l;
- (id<MTLTexture>)newSharedTextureWithHandle:(id)h;
@end
static IOSurfaceRef surface(OSType format, int bytes) {
	NSDictionary* d = @{ (id)kIOSurfaceWidth : @16, (id)kIOSurfaceHeight : @16, (id)kIOSurfaceBytesPerElement : @(bytes),
		(id)kIOSurfaceBytesPerRow : @(16 * bytes), (id)kIOSurfacePixelFormat : @(format) };
	return IOSurfaceCreate((CFDictionaryRef)d);
}

MC_TEST(texture, shared_handle_format, "MTLDevice newSharedTextureWithHandle:") {
	Class handle = NSClassFromString(@"MTLSharedTextureHandle");
	if (![handle instancesRespondToSelector:@selector(initWithIOSurface:label:)] || ![dev respondsToSelector:@selector(newSharedTextureWithHandle:)])
		MC_SKIPF(@"no shared textures: handle class %d, its init %d, the device's method %d", handle != nil,
		         [handle instancesRespondToSelector:@selector(initWithIOSurface:label:)], [dev respondsToSelector:@selector(newSharedTextureWithHandle:)]);
	struct { OSType code; int bytes; MTLPixelFormat want; } rows[] = {
		{ 'BGRA', 4, MTLPixelFormatBGRA8Unorm }, { 'RGhA', 8, MTLPixelFormatRGBA16Float }, { 'L008', 1, MTLPixelFormatR8Unorm },
		{ 'zzzz', 4, MTLPixelFormatInvalid } };
	for (int i = 0; i < 4; i++) {
		IOSurfaceRef s = surface(rows[i].code, rows[i].bytes);
		MC_CHECK(s, @"no surface %d", i);
		id<MTLTexture> t = [(id<SharedTexture>)dev newSharedTextureWithHandle:[(id<SharedTexture>)[handle alloc] initWithIOSurface:s label:nil]];
		CFRelease(s);
		MC_CHECK((t ? t.pixelFormat : MTLPixelFormatInvalid) == rows[i].want, @"surface %d: format %lu, want %lu", i,
		         (unsigned long)t.pixelFormat, (unsigned long)rows[i].want);
	}
	return MC_PASS;
}
