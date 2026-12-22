// x86Sim MetalCoverage: the features an app asks the device for by a query that varies with the GPU
// (supportsBCTextureCompression and the like), each used whatever the answer is. "claimed" is the answer. A YES has to
// work, pixel for pixel. A NO that works passes too (it could be a YES), and one whose use is refused is right: SKIP.
#import "mtlcov.h"

#define USED(e, yes, ...) do { if (e) { [detail appendFormat:__VA_ARGS__]; if (yes) return MC_FAIL; \
	[detail insertString:@"the device answers NO, and a use is refused: " atIndex:0]; return MC_SKIP; } } while (0)

static NSString* const SRC = MC_MSL
	"struct V { float4 pos [[position]]; float2 uv; float4 c; };\n"
	"vertex V tri(uint v [[vertex_id]]) { V o; float2 p = float2(v == 1 ? 3 : -1, v == 2 ? 3 : -1); o.pos = float4(p, 0.5, 1);\n"
	"	o.uv = p * 0.5 + 0.5; o.c = float4(v == 0, v == 1, v == 2, 1); return o; }\n"
	"struct R { float4 a; float4 b; };\n"
	"kernel void fetch(texture2d<float> t [[texture(0)]], sampler s [[sampler(0)]], device R& r [[buffer(0)]]) {\n"
	"	r.a = t.read(uint2(2, 1)); r.b = t.sample(s, float2(0.5), level(0)); }\n";

static id<MTLSamplerState> sampler(id<MTLDevice> dev, MTLSamplerMinMagFilter f) {
	MTLSamplerDescriptor* d = [MTLSamplerDescriptor new];
	d.minFilter = d.magFilter = f;
	return [dev newSamplerStateWithDescriptor:d];
}

// texel (2, 1) and a sample of the middle, read by a kernel
static NSString* fetch(id<MTLDevice> dev, id<MTLTexture> t, MTLSamplerMinMagFilter f, float r[8]) {
	NSError* err = nil;
	id<MTLComputePipelineState> p = mc_cps(dev, SRC, @"fetch", &err);
	if (!p) return err.localizedDescription ?: @"no pipeline";
	id<MTLBuffer> b = mc_buf(dev, 32);
	id<MTLCommandBuffer> cb = [mc_queue(dev) commandBuffer];
	id<MTLComputeCommandEncoder> ce = [cb computeCommandEncoder];
	[ce setComputePipelineState:p];
	[ce setTexture:t atIndex:0]; [ce setSamplerState:sampler(dev, f) atIndex:0]; [ce setBuffer:b offset:0 atIndex:0];
	[ce dispatchThreadgroups:MTLSizeMake(1, 1, 1) threadsPerThreadgroup:MTLSizeMake(1, 1, 1)];
	[ce endEncoding];
	NSString* e = mc_run(cb);
	memcpy(r, b.contents, 32);
	return e;
}

static void put(uint8_t* block, int* at, int bits, uint32_t v) {
	for (int i = 0; i < bits; i++, ++*at) block[*at / 8] |= (uint8_t)((v >> i & 1) << (*at % 8));
}

// Blocks of one colour, in a Shared texture and (as games load them) copied from a buffer into a Private one.
MC_TEST(answers, bc_textures, "MTLDevice supportsBCTextureCompression") {
	const BOOL yes = dev.supportsBCTextureCompression;
	MC_CLAIM(yes);
	uint8_t red[8] = { 0x00, 0xf8 }, full[8] = { 0xff }, bc1[16] = { 0 }, bc3[16], bc5[16], bc7[16] = { 0 };
	memcpy(bc1, red, 8);
	memcpy(bc3, full, 8); memcpy(bc3 + 8, red, 8);
	memcpy(bc5, full, 8); memcpy(bc5 + 8, full, 8); bc5[8] = 128;
	int at = 0;  // mode 6: the endpoints of red and alpha 127, of green and blue 0, both p-bits set, every index 0
	put(bc7, &at, 7, 0x40);
	for (int ch = 0; ch < 4; ch++) for (int e = 0; e < 2; e++) put(bc7, &at, 7, ch == 0 || ch == 3 ? 127 : 0);
	put(bc7, &at, 2, 3);
	const float lo = 1 / 255.f;
	const struct { MTLPixelFormat f; const char* n; const uint8_t* block; NSUInteger size; float want[4]; } fs[] = {
		{ MTLPixelFormatBC1_RGBA, "BC1", bc1, 8, { 1, 0, 0, 1 } }, { MTLPixelFormatBC3_RGBA, "BC3", bc3, 16, { 1, 0, 0, 1 } },
		{ MTLPixelFormatBC5_RGUnorm, "BC5", bc5, 16, { 1, 128 / 255.f, 0, 1 } }, { MTLPixelFormatBC7_RGBAUnorm, "BC7", bc7, 16, { 1, lo, lo, 1 } },
	};
	for (size_t i = 0; i < sizeof fs / sizeof *fs; i++) for (int private = 0; private < 2; private++) {
		NSUInteger bpr = fs[i].size * 2;
		id<MTLBuffer> blocks = mc_buf(dev, bpr * 2);
		for (int k = 0; k < 4; k++) memcpy((uint8_t*)blocks.contents + k * fs[i].size, fs[i].block, fs[i].size);
		MTLTextureDescriptor* d = [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:fs[i].f width:8 height:8 mipmapped:NO];
		d.usage = MTLTextureUsageShaderRead;
		d.storageMode = private ? MTLStorageModePrivate : MTLStorageModeShared;
		id<MTLTexture> t = [dev newTextureWithDescriptor:d];
		USED(!t, yes, @"no %s texture, %s", fs[i].n, private ? "private" : "shared");
		if (private) {
			id<MTLCommandBuffer> cb = [mc_queue(dev) commandBuffer];
			id<MTLBlitCommandEncoder> be = [cb blitCommandEncoder];
			[be copyFromBuffer:blocks sourceOffset:0 sourceBytesPerRow:bpr sourceBytesPerImage:bpr * 2 sourceSize:MTLSizeMake(8, 8, 1)
				toTexture:t destinationSlice:0 destinationLevel:0 destinationOrigin:MTLOriginMake(0, 0, 0)];
			[be endEncoding];
			NSString* e = mc_run(cb);
			USED(e, yes, @"%s copy: %@", fs[i].n, e);
		} else {
			uint8_t out[64] = { 0 };
			[t replaceRegion:MTLRegionMake2D(0, 0, 8, 8) mipmapLevel:0 withBytes:blocks.contents bytesPerRow:bpr];
			[t getBytes:out bytesPerRow:bpr fromRegion:MTLRegionMake2D(0, 0, 8, 8) mipmapLevel:0];
			MC_CHECK(!memcmp(out, blocks.contents, bpr * 2), @"%s: other blocks come back", fs[i].n);
		}
		float r[8];
		NSString* e = fetch(dev, t, MTLSamplerMinMagFilterLinear, r);
		USED(e, yes, @"%s: %@", fs[i].n, e);
		for (int c = 0; c < 8; c++)
			MC_CHECK(fabsf(r[c] - fs[i].want[c % 4]) < 0.003f, @"%s %s channel %d: %f, want %f", fs[i].n, private ? "private" : "shared", c, r[c], fs[i].want[c % 4]);
	}
	// two by two blocks inside an array's slice, and the slice read back with room between its rows: nothing else changes
	MTLTextureDescriptor* d = [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:MTLPixelFormatBC1_RGBA width:16 height:16 mipmapped:NO];
	d.textureType = MTLTextureType2DArray; d.arrayLength = 2; d.usage = MTLTextureUsageShaderRead; d.storageMode = MTLStorageModeShared;
	id<MTLTexture> t = [dev newTextureWithDescriptor:d];
	USED(!t, yes, @"no BC1 array");
	uint8_t all[128], part[40], got[256];
	for (int i = 0; i < 128; i++) all[i] = (uint8_t)i;
	for (int i = 0; i < 40; i++) part[i] = (uint8_t)(200 + i);
	memset(got, 0xa5, sizeof got);
	[t replaceRegion:MTLRegionMake2D(0, 0, 16, 16) mipmapLevel:0 slice:1 withBytes:all bytesPerRow:32 bytesPerImage:128];
	[t replaceRegion:MTLRegionMake2D(4, 8, 8, 8) mipmapLevel:0 slice:1 withBytes:part bytesPerRow:24 bytesPerImage:48];
	[t getBytes:got bytesPerRow:40 bytesPerImage:160 fromRegion:MTLRegionMake2D(0, 0, 16, 16) mipmapLevel:0 slice:1];
	for (int i = 0; i < 256; i++) {
		int y = i / 40, x = i % 40, want = y > 3 || x > 31 ? 0xa5 : y > 1 && x > 7 && x < 24 ? part[(y - 2) * 24 + x - 8] : all[y * 32 + x];
		MC_CHECK(got[i] == want, @"BC1 slice, row of blocks %d, byte %d: %d, want %d", y, x, got[i], want);
	}
	return MC_PASS;
}

MC_TEST(answers, float32_filtering, "MTLDevice supports32BitFloatFiltering") {
	const BOOL yes = dev.supports32BitFloatFiltering;
	MC_CLAIM(yes);
	MTLTextureDescriptor* d = [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:MTLPixelFormatRGBA32Float width:4 height:4 mipmapped:YES];
	d.usage = MTLTextureUsageShaderRead; d.storageMode = MTLStorageModeShared;
	id<MTLTexture> t = [dev newTextureWithDescriptor:d];
	MC_NOTNIL(t, nil);
	float px[64];
	for (int i = 0; i < 64; i++) px[i] = (float)(i / 4) * 1000 + i % 4;  // the middle: the mean of texels 5, 6, 9 and 10
	[t replaceRegion:MTLRegionMake2D(0, 0, 4, 4) mipmapLevel:0 withBytes:px bytesPerRow:64];
	float r[8];
	NSString* e = fetch(dev, t, MTLSamplerMinMagFilterLinear, r);
	USED(e, yes, @"%@", e);
	for (int c = 0; c < 4; c++) MC_CHECK(r[c] == 6000 + c && fabsf(r[4 + c] - (7500 + c)) < 1, @"channel %d: texel %f, filtered %f", c, r[c], r[4 + c]);
	id<MTLCommandBuffer> cb = [mc_queue(dev) commandBuffer];
	id<MTLBlitCommandEncoder> be = [cb blitCommandEncoder];
	[be generateMipmapsForTexture:t];
	[be endEncoding];
	e = mc_run(cb);
	USED(e, yes, @"mipmaps: %@", e);
	[t getBytes:r bytesPerRow:32 fromRegion:MTLRegionMake2D(0, 0, 2, 1) mipmapLevel:1];
	for (int c = 0; c < 8; c++) MC_CHECK(fabsf(r[c] - (2500 + c / 4 * 2000 + c % 4)) < 1, @"level 1 value %d: %f", c, r[c]);
	return MC_PASS;
}

// draws the triangle with fragment function `fs` of `src` into `t` (4 samples: resolved into `into`)
static NSString* draw(id<MTLDevice> dev, NSString* src, NSString* fs, id<MTLTexture> t, id<MTLTexture> into, id<MTLTexture> tex) {
	NSError* err = nil;
	id<MTLLibrary> lib = mc_lib(dev, [SRC stringByAppendingString:src], &err);
	if (!lib) return err.localizedDescription;
	MTLRenderPipelineDescriptor* d = [MTLRenderPipelineDescriptor new];
	d.vertexFunction = [lib newFunctionWithName:@"tri"];
	d.fragmentFunction = [lib newFunctionWithName:fs];
	d.colorAttachments[0].pixelFormat = t.pixelFormat;
	d.rasterSampleCount = t.sampleCount;
	id<MTLRenderPipelineState> p = [dev newRenderPipelineStateWithDescriptor:d error:&err];
	if (!p) return err.localizedDescription ?: @"no pipeline";
	MTLRenderPassDescriptor* rp = [MTLRenderPassDescriptor renderPassDescriptor];
	rp.colorAttachments[0].texture = t;
	rp.colorAttachments[0].resolveTexture = into;
	rp.colorAttachments[0].loadAction = MTLLoadActionClear;
	rp.colorAttachments[0].storeAction = into ? MTLStoreActionMultisampleResolve : MTLStoreActionStore;
	id<MTLCommandBuffer> cb = [mc_queue(dev) commandBuffer];
	id<MTLRenderCommandEncoder> re = [cb renderCommandEncoderWithDescriptor:rp];
	[re setRenderPipelineState:p];
	if (tex) { [re setFragmentTexture:tex atIndex:0]; [re setFragmentSamplerState:sampler(dev, MTLSamplerMinMagFilterNearest) atIndex:0]; }
	[re drawPrimitives:MTLPrimitiveTypeTriangle vertexStart:0 vertexCount:3];
	[re endEncoding];
	return mc_run(cb);
}

// the texel at (3, 5) of a 16x16 RGBA32Float target
static NSString* shade(id<MTLDevice> dev, NSString* src, NSString* fs, id<MTLTexture> tex, float px[4]) {
	id<MTLTexture> t = mc_tex(dev, MTLPixelFormatRGBA32Float, 16, 16, MTLTextureUsageRenderTarget | MTLTextureUsageShaderRead);
	NSString* e = draw(dev, src, fs, t, nil, tex);
	if (!e) [t getBytes:px bytesPerRow:16 * 16 fromRegion:MTLRegionMake2D(3, 5, 1, 1) mipmapLevel:0];
	return e;
}

MC_TEST(answers, float32_msaa, "MTLDevice supports32BitMSAA") {
	const BOOL yes = dev.supports32BitMSAA;
	MC_CLAIM(yes);
	MTLTextureDescriptor* d = [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:MTLPixelFormatRGBA32Float width:16 height:16 mipmapped:NO];
	d.textureType = MTLTextureType2DMultisample; d.sampleCount = 4; d.usage = MTLTextureUsageRenderTarget; d.storageMode = MTLStorageModePrivate;
	id<MTLTexture> ms = [dev newTextureWithDescriptor:d], t = mc_tex(dev, MTLPixelFormatRGBA32Float, 16, 16, MTLTextureUsageRenderTarget | MTLTextureUsageShaderRead);
	USED(!ms, yes, @"no multisampled texture");
	MC_NOTNIL(t, nil);
	NSString* e = draw(dev, @"fragment float4 samples(uint s [[sample_id]]) { return float4(1000 * s, 0.25, 70000, 1); }\n", @"samples", ms, t, nil);
	USED(e, yes, @"%@", e);
	float px[4];
	[t getBytes:px bytesPerRow:16 * 16 fromRegion:MTLRegionMake2D(3, 5, 1, 1) mipmapLevel:0];
	MC_CHECK(fabsf(px[0] - 1500) < 1 && px[1] == 0.25f && px[2] == 70000 && px[3] == 1, @"resolved %f %f %f %f", px[0], px[1], px[2], px[3]);
	return MC_PASS;
}

// uv of pixel (3, 5) of 16: (3.5 / 16, 1 - 5.5 / 16). The triangle is twice the target: vertex 1 weighs u / 2, vertex 2 v / 2.
static const float U = 3.5f / 16, W = 1 - 5.5f / 16;

MC_TEST(answers, barycentric_coord, "MTLDevice supportsShaderBarycentricCoordinates") {
	const BOOL yes = dev.supportsShaderBarycentricCoordinates;
	MC_CLAIM(yes);
	float px[4];
	NSString* e = shade(dev, @"fragment float4 bary(float3 b [[barycentric_coord]]) { return float4(b, 1); }\n", @"bary", nil, px);
	USED(e, yes, @"%@", e);
	MC_CHECK(fabsf(px[1] - U / 2) < 1e-4f && fabsf(px[2] - W / 2) < 1e-4f && fabsf(px[0] + px[1] + px[2] - 1) < 1e-4f, @"%f %f %f, want %f %f %f",
		px[0], px[1], px[2], 1 - (U + W) / 2, U / 2, W / 2);
	return MC_PASS;
}

MC_TEST(answers, pull_model, "MTLDevice supportsPullModelInterpolation") {
	const BOOL yes = dev.supportsPullModelInterpolation;
	MC_CLAIM(yes);
	float px[4];
	NSString* e = shade(dev, @"struct I { float4 pos [[position]]; interpolant<float2, interpolation::perspective> uv; };\n"
		"fragment float4 pull(I i [[stage_in]]) { return float4(i.uv.interpolate_at_center(), i.uv.interpolate_at_offset(float2(0.75, 0.5))); }\n", @"pull", nil, px);
	USED(e, yes, @"%@", e);
	// an offset is from the pixel's top left corner
	MC_CHECK(fabsf(px[0] - U) < 1e-3f && fabsf(px[1] - W) < 1e-3f && fabsf(px[2] - 3.75f / 16) < 1e-3f && fabsf(px[3] - W) < 1e-3f,
		@"%f %f %f %f, want %f %f %f %f", px[0], px[1], px[2], px[3], U, W, 3.75f / 16, W);
	return MC_PASS;
}

MC_TEST(answers, query_lod, "MTLDevice supportsQueryTextureLOD") {
	const BOOL yes = dev.supportsQueryTextureLOD;
	MC_CLAIM(yes);
	MTLTextureDescriptor* d = [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:MTLPixelFormatRGBA8Unorm width:64 height:64 mipmapped:YES];
	d.usage = MTLTextureUsageShaderRead; d.storageMode = MTLStorageModeShared;
	id<MTLTexture> t = [dev newTextureWithDescriptor:d];
	MC_NOTNIL(t, nil);
	float px[4];
	NSString* e = shade(dev, @"fragment float4 lod(V i [[stage_in]], texture2d<float> t [[texture(0)]]) {\n"
		"	constexpr sampler s(filter::linear, mip_filter::linear);\n"
		"	return float4(t.calculate_clamped_lod(s, i.uv), t.calculate_unclamped_lod(s, i.uv / 16), 0, 1); }\n", @"lod", t, px);
	USED(e, yes, @"%@", e);
	MC_CHECK(fabsf(px[0] - 2) < 0.05f && fabsf(px[1] + 2) < 0.05f, @"clamped %f, unclamped %f, want 2 and -2", px[0], px[1]);  // 4 texels a pixel, then a quarter
	return MC_PASS;
}
