// x86Sim MetalCoverage: render passes, draws, fixed-function state, blending, MSAA, depth/stencil, layered rendering.
#import "mtlcov.h"
#include <objc/message.h>

static NSString* const SRC = MC_MSL
	"struct VO { float4 p [[position]]; float4 c; float ps [[point_size]]; };\n"
	// full-viewport triangle pair from vertex_id; colour from a constant buffer
	"vertex VO vquad(uint v [[vertex_id]], constant float4& c [[buffer(0)]]) {\n"
	"  float2 p = float2((v & 1) ? 1.0 : -1.0, (v & 2) ? 1.0 : -1.0); VO o; o.p = float4(p, 0.5, 1); o.c = c; o.ps = 1; return o; }\n"
	"fragment float4 color(VO i [[stage_in]]) { return i.c; }\n"
	// vertex descriptor input; per-instance offset; instance/vertex ids into the colour
	"struct VI { float2 pos [[attribute(0)]]; float4 col [[attribute(1)]]; };\n"
	"vertex VO vdesc(VI i [[stage_in]]) { VO o; o.p = float4(i.pos, 0.5, 1); o.c = i.col; o.ps = 1; return o; }\n"
	"vertex VO inst(uint v [[vertex_id]], uint ii [[instance_id]], device const float2* pos [[buffer(0)]]) {\n"
	"  VO o; float2 p = pos[v]; p.x += ii * 0.5; o.p = float4(p, 0.5, 1); o.c = float4(ii / 4.0, v / 8.0, 1, 1); o.ps = 1; return o; }\n"
	"vertex VO pts(uint v [[vertex_id]]) { VO o; o.p = float4(-0.75 + (v % 4) * 0.5, -0.75 + (v / 4) * 0.5, 0.5, 1);\n"
	"  o.c = float4(1, 1, 0, 1); o.ps = 4; return o; }\n"
	"struct MRT { float4 a [[color(0)]]; float4 b [[color(1)]]; float4 c [[color(2)]]; float4 d [[color(3)]]; };\n"
	"fragment MRT mrt(VO i [[stage_in]]) { MRT o; o.a = float4(1,0,0,1); o.b = float4(0,1,0,1); o.c = float4(0,0,1,1); o.d = float4(1,1,1,1); return o; }\n"
	// depth from a constant: a quad at depth z
	"vertex VO quadz(uint v [[vertex_id]], constant float4& c [[buffer(0)]], constant float& z [[buffer(1)]]) {\n"
	"  float2 p = float2((v & 1) ? 1.0 : -1.0, (v & 2) ? 1.0 : -1.0); VO o; o.p = float4(p, z, 1); o.c = c; o.ps = 1; return o; }\n"
	// layered: the layer from the instance
	"struct VL { float4 p [[position]]; float4 c; uint layer [[render_target_array_index]]; };\n"
	"vertex VL layered(uint v [[vertex_id]], uint ii [[instance_id]]) {\n"
	"  float2 p = float2((v & 1) ? 1.0 : -1.0, (v & 2) ? 1.0 : -1.0); VL o; o.p = float4(p, 0.5, 1);\n"
	"  o.c = float4(ii == 0, ii == 1, ii == 2, 1); o.layer = ii; return o; }\n"
	"fragment float4 lcolor(VL i [[stage_in]]) { return i.c; }\n"
	// programmable blending: read the attachment
	"fragment float4 fetch(VO i [[stage_in]], float4 dst [[color(0)]]) { return float4(1.0 - dst.r, dst.g * 0.5, dst.b, 1); }\n"
	// viewport index
	"struct VV { float4 p [[position]]; float4 c; uint vp [[viewport_array_index]]; };\n"
	"vertex VV vports(uint v [[vertex_id]], uint ii [[instance_id]]) {\n"
	"  float2 p = float2((v & 1) ? 1.0 : -1.0, (v & 2) ? 1.0 : -1.0); VV o; o.p = float4(p, 0.5, 1); o.c = float4(ii == 0, ii == 1, 0, 1); o.vp = ii; return o; }\n"
	"fragment float4 vcolor(VV i [[stage_in]]) { return i.c; }\n";

static MTLRenderPassDescriptor* pass(id<MTLTexture> t, MTLClearColor c) {
	MTLRenderPassDescriptor* p = [MTLRenderPassDescriptor renderPassDescriptor];
	p.colorAttachments[0].texture = t;
	p.colorAttachments[0].loadAction = MTLLoadActionClear;
	p.colorAttachments[0].clearColor = c;
	p.colorAttachments[0].storeAction = MTLStoreActionStore;
	return p;
}
static id<MTLTexture> rt(id<MTLDevice> dev) {
	return mc_tex(dev, MTLPixelFormatRGBA8Unorm, 64, 64, MTLTextureUsageRenderTarget | MTLTextureUsageShaderRead);
}
#define RGBA(r, g, b, a) ((uint32_t)(r) | ((uint32_t)(g) << 8) | ((uint32_t)(b) << 16) | ((uint32_t)(a) << 24))

MC_TEST(render, clear, "MTLCommandBuffer renderCommandEncoderWithDescriptor:;MTLRenderPassDescriptor renderPassDescriptor;"
        "MTLRenderPassColorAttachmentDescriptor clearColor;MTLRenderPassAttachmentDescriptor loadAction;MTLRenderPassAttachmentDescriptor storeAction") {
	id<MTLTexture> t = rt(dev);
	id<MTLCommandBuffer> cb = [mc_queue(dev) commandBuffer];
	[[cb renderCommandEncoderWithDescriptor:pass(t, MTLClearColorMake(1, 0.5, 0.25, 1))] endEncoding];
	NSString* e = mc_run(cb);
	MC_CHECK(!e, @"%@", e);
	NSUInteger w = mc_count_wrong_rgba8(t, RGBA(255, 128, 64, 255), 1);
	MC_CHECK(w == 0, @"%lu texels wrong, (0,0) = %08x", (unsigned long)w, mc_texel_rgba8(t, 0, 0));
	return MC_PASS;
}

MC_TEST(render, draw_quad, "MTLDevice newRenderPipelineStateWithDescriptor:error:;MTLRenderCommandEncoder setRenderPipelineState:;"
        "MTLRenderCommandEncoder setVertexBytes:length:atIndex:;MTLRenderCommandEncoder drawPrimitives:vertexStart:vertexCount:") {
	NSError* err = nil;
	id<MTLRenderPipelineState> p = mc_rps(dev, SRC, @"vquad", @"color", MTLPixelFormatRGBA8Unorm, &err);
	MC_NOTNIL(p, err);
	id<MTLTexture> t = rt(dev);
	float c[4] = { 0, 1, 0, 1 };
	id<MTLCommandBuffer> cb = [mc_queue(dev) commandBuffer];
	id<MTLRenderCommandEncoder> re = [cb renderCommandEncoderWithDescriptor:pass(t, MTLClearColorMake(0, 0, 0, 1))];
	[re setRenderPipelineState:p];
	[re setVertexBytes:c length:16 atIndex:0];
	[re drawPrimitives:MTLPrimitiveTypeTriangleStrip vertexStart:0 vertexCount:4];
	[re endEncoding];
	NSString* e = mc_run(cb);
	MC_CHECK(!e, @"%@", e);
	NSUInteger w = mc_count_wrong_rgba8(t, RGBA(0, 255, 0, 255), 0);
	MC_CHECK(w == 0, @"%lu of 4096 wrong", (unsigned long)w);
	return MC_PASS;
}

// vertex descriptor + 16- and 32-bit indices: two triangles of a quad, each its own colour
static NSString* indexed(id<MTLDevice> dev, MTLIndexType it, NSUInteger baseVertex, BOOL withBase) {
	NSError* err = nil;
	id<MTLLibrary> l = mc_lib(dev, SRC, &err);
	MTLRenderPipelineDescriptor* d = [MTLRenderPipelineDescriptor new];
	d.vertexFunction = [l newFunctionWithName:@"vdesc"];
	d.fragmentFunction = [l newFunctionWithName:@"color"];
	d.colorAttachments[0].pixelFormat = MTLPixelFormatRGBA8Unorm;
	MTLVertexDescriptor* vd = [MTLVertexDescriptor vertexDescriptor];
	vd.attributes[0].format = MTLVertexFormatFloat2; vd.attributes[0].offset = 0; vd.attributes[0].bufferIndex = 1;
	vd.attributes[1].format = MTLVertexFormatUChar4Normalized; vd.attributes[1].offset = 8; vd.attributes[1].bufferIndex = 1;
	vd.layouts[1].stride = 12;
	d.vertexDescriptor = vd;
	id<MTLRenderPipelineState> p = [dev newRenderPipelineStateWithDescriptor:d error:&err];
	if (!p) return [NSString stringWithFormat:@"pipeline: %@", err];
	struct V { float x, y; uint8_t c[4]; } verts[16] = { 0 };
	struct V q[6] = { { -1, -1, { 255, 0, 0, 255 } }, { 1, -1, { 255, 0, 0, 255 } }, { -1, 1, { 255, 0, 0, 255 } },
	                  { 1, -1, { 0, 0, 255, 255 } }, { 1, 1, { 0, 0, 255, 255 } }, { -1, 1, { 0, 0, 255, 255 } } };
	memcpy(&verts[baseVertex], q, sizeof q);
	id<MTLBuffer> vb = [dev newBufferWithBytes:verts length:sizeof verts options:0];
	uint32_t i32[6] = { 0, 1, 2, 3, 4, 5 }; uint16_t i16[6] = { 0, 1, 2, 3, 4, 5 };
	if (!withBase) for (int k = 0; k < 6; k++) { i32[k] += (uint32_t)baseVertex; i16[k] += (uint16_t)baseVertex; }
	id<MTLBuffer> ib = it == MTLIndexTypeUInt32 ? [dev newBufferWithBytes:i32 length:24 options:0] : [dev newBufferWithBytes:i16 length:12 options:0];
	id<MTLTexture> t = rt(dev);
	id<MTLCommandBuffer> cb = [mc_queue(dev) commandBuffer];
	id<MTLRenderCommandEncoder> re = [cb renderCommandEncoderWithDescriptor:pass(t, MTLClearColorMake(0, 0, 0, 1))];
	[re setRenderPipelineState:p];
	[re setVertexBuffer:vb offset:0 atIndex:1];
	if (withBase)
		[re drawIndexedPrimitives:MTLPrimitiveTypeTriangle indexCount:6 indexType:it indexBuffer:ib indexBufferOffset:0
		            instanceCount:1 baseVertex:baseVertex baseInstance:0];
	else
		[re drawIndexedPrimitives:MTLPrimitiveTypeTriangle indexCount:6 indexType:it indexBuffer:ib indexBufferOffset:0];
	[re endEncoding];
	NSString* e = mc_run(cb);
	if (e) return e;
	uint32_t a = mc_texel_rgba8(t, 4, 60), b = mc_texel_rgba8(t, 60, 4);
	// texture y runs down: (4,60) is bottom-left (first triangle, red), (60,4) top-right (blue)
	if (a != RGBA(255, 0, 0, 255) || b != RGBA(0, 0, 255, 255)) return [NSString stringWithFormat:@"bottom-left %08x top-right %08x", a, b];
	return nil;
}
MC_TEST(render, indexed_uint16_vertex_descriptor, "MTLRenderCommandEncoder drawIndexedPrimitives:indexCount:indexType:indexBuffer:indexBufferOffset:;"
        "MTLRenderCommandEncoder setVertexBuffer:offset:atIndex:;MTLRenderPipelineDescriptor vertexDescriptor") {
	NSString* e = indexed(dev, MTLIndexTypeUInt16, 0, NO); MC_CHECK(!e, @"%@", e); return MC_PASS;
}
MC_TEST(render, indexed_uint32, "MTLRenderCommandEncoder drawIndexedPrimitives:indexCount:indexType:indexBuffer:indexBufferOffset:") {
	NSString* e = indexed(dev, MTLIndexTypeUInt32, 0, NO); MC_CHECK(!e, @"%@", e); return MC_PASS;
}
MC_TEST(render, base_vertex, "MTLRenderCommandEncoder drawIndexedPrimitives:indexCount:indexType:indexBuffer:indexBufferOffset:instanceCount:baseVertex:baseInstance:") {
	MC_CLAIM([dev supportsFamily:MTLGPUFamilyApple3] || [dev supportsFamily:MTLGPUFamilyMac2]);
	NSString* e = indexed(dev, MTLIndexTypeUInt16, 7, YES); MC_CHECK(!e, @"%@", e); return MC_PASS;
}

static NSString* instanced(id<MTLDevice> dev, NSUInteger baseInstance, BOOL indirect) {
	NSError* err = nil;
	id<MTLRenderPipelineState> p = mc_rps(dev, SRC, @"inst", @"color", MTLPixelFormatRGBA8Unorm, &err);
	if (!p) return err.localizedDescription;
	float pos[6] = { -1, -1, -0.5f, -1, -1, 1 };  // a thin triangle at the left; instance i moves it 0.5 right
	id<MTLBuffer> pb = [dev newBufferWithBytes:pos length:sizeof pos options:0];
	id<MTLTexture> t = rt(dev);
	id<MTLCommandBuffer> cb = [mc_queue(dev) commandBuffer];
	id<MTLRenderCommandEncoder> re = [cb renderCommandEncoderWithDescriptor:pass(t, MTLClearColorMake(0, 0, 0, 1))];
	[re setRenderPipelineState:p];
	[re setVertexBuffer:pb offset:0 atIndex:0];
	if (indirect) {
		MTLDrawPrimitivesIndirectArguments a = { 3, 2, 0, (uint32_t)baseInstance };
		id<MTLBuffer> ib = mc_buf(dev, 64);
		memcpy((uint8_t*)ib.contents + 16, &a, sizeof a);
		[re drawPrimitives:MTLPrimitiveTypeTriangle indirectBuffer:ib indirectBufferOffset:16];
	} else {
		[re drawPrimitives:MTLPrimitiveTypeTriangle vertexStart:0 vertexCount:3 instanceCount:2 baseInstance:baseInstance];
	}
	[re endEncoding];
	NSString* e = mc_run(cb);
	if (e) return e;
	// instance k covers x in [-1 + 0.5k, -0.5 + 0.5k]; at y near the bottom: pixels 8k + 1
	NSMutableString* bad = [NSMutableString string];
	for (NSUInteger k = baseInstance; k < baseInstance + 2; k++) {
		uint32_t v = mc_texel_rgba8(t, 16 * k + 1, 62);
		int r = v & 0xff;
		if (abs(r - (int)(k * 255 / 4)) > 2) [bad appendFormat:@"instance %lu: %08x ", (unsigned long)k, v];
	}
	return bad.length ? bad : nil;
}
MC_TEST(render, instanced, "MTLRenderCommandEncoder drawPrimitives:vertexStart:vertexCount:instanceCount:") {
	NSString* e = instanced(dev, 0, NO); MC_CHECK(!e, @"%@", e); return MC_PASS;
}
MC_TEST(render, base_instance, "MTLRenderCommandEncoder drawPrimitives:vertexStart:vertexCount:instanceCount:baseInstance:") {
	MC_CLAIM([dev supportsFamily:MTLGPUFamilyApple3] || [dev supportsFamily:MTLGPUFamilyMac2]);
	NSString* e = instanced(dev, 1, NO); MC_CHECK(!e, @"%@", e); return MC_PASS;
}
MC_TEST(render, indirect_draw, "MTLRenderCommandEncoder drawPrimitives:indirectBuffer:indirectBufferOffset:") {
	MC_CLAIM([dev supportsFamily:MTLGPUFamilyApple3] || [dev supportsFamily:MTLGPUFamilyMac2]);
	NSString* e = instanced(dev, 1, YES); MC_CHECK(!e, @"%@", e); return MC_PASS;
}

MC_TEST(render, indirect_indexed_draw, "MTLRenderCommandEncoder drawIndexedPrimitives:indexType:indexBuffer:indexBufferOffset:indirectBuffer:indirectBufferOffset:") {
	MC_CLAIM([dev supportsFamily:MTLGPUFamilyApple3] || [dev supportsFamily:MTLGPUFamilyMac2]);
	NSError* err = nil;
	id<MTLRenderPipelineState> p = mc_rps(dev, SRC, @"vquad", @"color", MTLPixelFormatRGBA8Unorm, &err);
	MC_NOTNIL(p, err);
	uint16_t idx[4] = { 0, 1, 2, 3 };
	id<MTLBuffer> ib = [dev newBufferWithBytes:idx length:8 options:0];
	MTLDrawIndexedPrimitivesIndirectArguments a = { 4, 1, 0, 0, 0 };
	id<MTLBuffer> ab = [dev newBufferWithBytes:&a length:sizeof a options:0];
	id<MTLTexture> t = rt(dev);
	float c[4] = { 1, 1, 0, 1 };
	id<MTLCommandBuffer> cb = [mc_queue(dev) commandBuffer];
	id<MTLRenderCommandEncoder> re = [cb renderCommandEncoderWithDescriptor:pass(t, MTLClearColorMake(0, 0, 0, 1))];
	[re setRenderPipelineState:p];
	[re setVertexBytes:c length:16 atIndex:0];
	[re drawIndexedPrimitives:MTLPrimitiveTypeTriangleStrip indexType:MTLIndexTypeUInt16 indexBuffer:ib indexBufferOffset:0
	           indirectBuffer:ab indirectBufferOffset:0];
	[re endEncoding];
	NSString* e = mc_run(cb);
	MC_CHECK(!e, @"%@", e);
	NSUInteger w = mc_count_wrong_rgba8(t, RGBA(255, 255, 0, 255), 0);
	MC_CHECK(w == 0, @"%lu wrong", (unsigned long)w);
	return MC_PASS;
}

MC_TEST(render, primitive_points_lines, "MTLRenderCommandEncoder drawPrimitives:vertexStart:vertexCount:") {
	NSError* err = nil;
	id<MTLRenderPipelineState> p = mc_rps(dev, SRC, @"pts", @"color", MTLPixelFormatRGBA8Unorm, &err);
	MC_NOTNIL(p, err);
	id<MTLTexture> t = rt(dev);
	id<MTLCommandBuffer> cb = [mc_queue(dev) commandBuffer];
	id<MTLRenderCommandEncoder> re = [cb renderCommandEncoderWithDescriptor:pass(t, MTLClearColorMake(0, 0, 0, 1))];
	[re setRenderPipelineState:p];
	[re drawPrimitives:MTLPrimitiveTypePoint vertexStart:0 vertexCount:16];
	[re endEncoding];
	NSString* e = mc_run(cb);
	MC_CHECK(!e, @"%@", e);
	// 16 points of size 4 at ndc (-0.75 + 0.5i): pixel centres 8 + 16i
	NSUInteger lit = 4096 - mc_count_wrong_rgba8(t, RGBA(255, 255, 0, 255), 0);
	MC_CHECK(lit == 16 * 16, @"%lu texels lit, want 256 (16 points of 4x4)", (unsigned long)lit);
	MC_CHECK(mc_texel_rgba8(t, 8, 8) == RGBA(255, 255, 0, 255), @"point centre (8,8) = %08x", mc_texel_rgba8(t, 8, 8));
	return MC_PASS;
}

MC_TEST(render, scissor_viewport, "MTLRenderCommandEncoder setScissorRect:;MTLRenderCommandEncoder setViewport:") {
	NSError* err = nil;
	id<MTLRenderPipelineState> p = mc_rps(dev, SRC, @"vquad", @"color", MTLPixelFormatRGBA8Unorm, &err);
	MC_NOTNIL(p, err);
	id<MTLTexture> t = rt(dev);
	float c[4] = { 1, 0, 0, 1 };
	id<MTLCommandBuffer> cb = [mc_queue(dev) commandBuffer];
	id<MTLRenderCommandEncoder> re = [cb renderCommandEncoderWithDescriptor:pass(t, MTLClearColorMake(0, 0, 0, 1))];
	[re setRenderPipelineState:p];
	[re setVertexBytes:c length:16 atIndex:0];
	[re setViewport:(MTLViewport){ 0, 0, 32, 64, 0, 1 }];          // left half
	[re setScissorRect:(MTLScissorRect){ 8, 16, 32, 32 }];         // x 8..39, y 16..47 -> lit: x 8..31, y 16..47
	[re drawPrimitives:MTLPrimitiveTypeTriangleStrip vertexStart:0 vertexCount:4];
	[re endEncoding];
	NSString* e = mc_run(cb);
	MC_CHECK(!e, @"%@", e);
	NSUInteger lit = 4096 - mc_count_wrong_rgba8(t, RGBA(255, 0, 0, 255), 0);
	MC_CHECK(lit == 24 * 32, @"%lu lit, want %d", (unsigned long)lit, 24 * 32);
	MC_CHECK(mc_texel_rgba8(t, 40, 20) == RGBA(0, 0, 0, 255) && mc_texel_rgba8(t, 10, 20) == RGBA(255, 0, 0, 255), @"edges");
	return MC_PASS;
}

MC_TEST(render, multiple_viewports, "MTLRenderCommandEncoder setViewports:count:;MTLRenderCommandEncoder setScissorRects:count:") {
	MC_CLAIM([dev supportsFamily:MTLGPUFamilyApple5] || [dev supportsFamily:MTLGPUFamilyMac2]);
	NSError* err = nil;
	id<MTLRenderPipelineState> p = mc_rps(dev, SRC, @"vports", @"vcolor", MTLPixelFormatRGBA8Unorm, &err);
	MC_NOTNIL(p, err);
	id<MTLTexture> t = rt(dev);
	id<MTLCommandBuffer> cb = [mc_queue(dev) commandBuffer];
	id<MTLRenderCommandEncoder> re = [cb renderCommandEncoderWithDescriptor:pass(t, MTLClearColorMake(0, 0, 0, 1))];
	[re setRenderPipelineState:p];
	MTLViewport vp[2] = { { 0, 0, 32, 64, 0, 1 }, { 32, 0, 32, 64, 0, 1 } };
	MTLScissorRect sr[2] = { { 0, 0, 64, 64 }, { 0, 0, 64, 64 } };
	[re setViewports:vp count:2];
	[re setScissorRects:sr count:2];
	[re drawPrimitives:MTLPrimitiveTypeTriangleStrip vertexStart:0 vertexCount:4 instanceCount:2];
	[re endEncoding];
	NSString* e = mc_run(cb);
	MC_CHECK(!e, @"%@", e);
	uint32_t l = mc_texel_rgba8(t, 10, 30), r = mc_texel_rgba8(t, 50, 30);
	MC_CHECK(l == RGBA(255, 0, 0, 255) && r == RGBA(0, 255, 0, 255), @"left %08x right %08x", l, r);
	return MC_PASS;
}

static NSString* blend_test(id<MTLDevice> dev, MTLPixelFormat f, NSUInteger bpp) {
	NSError* err = nil;
	id<MTLLibrary> l = mc_lib(dev, SRC, &err);
	MTLRenderPipelineDescriptor* d = [MTLRenderPipelineDescriptor new];
	d.vertexFunction = [l newFunctionWithName:@"vquad"];
	d.fragmentFunction = [l newFunctionWithName:@"color"];
	d.colorAttachments[0].pixelFormat = f;
	d.colorAttachments[0].blendingEnabled = YES;
	d.colorAttachments[0].sourceRGBBlendFactor = MTLBlendFactorSourceAlpha;
	d.colorAttachments[0].destinationRGBBlendFactor = MTLBlendFactorOneMinusSourceAlpha;
	d.colorAttachments[0].rgbBlendOperation = MTLBlendOperationAdd;
	d.colorAttachments[0].sourceAlphaBlendFactor = MTLBlendFactorOne;
	d.colorAttachments[0].destinationAlphaBlendFactor = MTLBlendFactorZero;
	id<MTLRenderPipelineState> p = [dev newRenderPipelineStateWithDescriptor:d error:&err];
	if (!p) return [NSString stringWithFormat:@"pipeline: %@", err.localizedDescription];
	id<MTLTexture> t = mc_tex(dev, f, 16, 16, MTLTextureUsageRenderTarget);
	float c[4] = { 1, 0, 0, 0.25f };
	id<MTLCommandBuffer> cb = [mc_queue(dev) commandBuffer];
	id<MTLRenderCommandEncoder> re = [cb renderCommandEncoderWithDescriptor:pass(t, MTLClearColorMake(0, 0, 1, 1))];
	[re setRenderPipelineState:p];
	[re setVertexBytes:c length:16 atIndex:0];
	[re drawPrimitives:MTLPrimitiveTypeTriangleStrip vertexStart:0 vertexCount:4];
	[re endEncoding];
	NSString* e = mc_run(cb);
	if (e) return e;
	uint8_t px[16] = { 0 };
	[t getBytes:px bytesPerRow:16 * bpp fromRegion:MTLRegionMake2D(5, 5, 1, 1) mipmapLevel:0];
	float r, b;
	if (bpp == 4) { r = px[0] / 255.f; b = px[2] / 255.f; }
	else if (bpp == 8) { __fp16* h = (__fp16*)px; r = h[0]; b = h[2]; }
	else { float* ff = (float*)px; r = ff[0]; b = ff[2]; }
	if (fabsf(r - 0.25f) > 0.01f || fabsf(b - 0.75f) > 0.01f) return [NSString stringWithFormat:@"r %f b %f, want 0.25 0.75", r, b];
	return nil;
}
MC_TEST(render, blend_rgba8, "MTLRenderPipelineColorAttachmentDescriptor blendingEnabled;MTLRenderPipelineColorAttachmentDescriptor sourceRGBBlendFactor;"
        "MTLRenderPipelineColorAttachmentDescriptor destinationRGBBlendFactor;MTLRenderPipelineColorAttachmentDescriptor rgbBlendOperation") {
	NSString* e = blend_test(dev, MTLPixelFormatRGBA8Unorm, 4); MC_CHECK(!e, @"%@", e); return MC_PASS;
}
MC_TEST(render, blend_rgba16float, "MTLRenderPipelineColorAttachmentDescriptor blendingEnabled") {
	NSString* e = blend_test(dev, MTLPixelFormatRGBA16Float, 8); MC_CHECK(!e, @"%@", e); return MC_PASS;
}
// Vulkan's hdr example blends into RGBA32Float: Apple7+ (A14) GPUs blend 32-bit float formats
MC_TEST(render, blend_rgba32float, "MTLRenderPipelineColorAttachmentDescriptor blendingEnabled") {
	MC_CLAIM([dev supportsFamily:MTLGPUFamilyApple7] || [dev supportsFamily:MTLGPUFamilyMac2]);
	NSString* e = blend_test(dev, MTLPixelFormatRGBA32Float, 16); MC_CHECK(!e, @"%@", e); return MC_PASS;
}

MC_TEST(render, msaa_resolve, "MTLRenderPipelineDescriptor rasterSampleCount;MTLRenderPassAttachmentDescriptor resolveTexture;"
        "MTLStoreActionMultisampleResolve") {
	NSError* err = nil;
	id<MTLLibrary> l = mc_lib(dev, SRC, &err);
	MTLRenderPipelineDescriptor* d = [MTLRenderPipelineDescriptor new];
	d.vertexFunction = [l newFunctionWithName:@"inst"];
	d.fragmentFunction = [l newFunctionWithName:@"color"];
	d.colorAttachments[0].pixelFormat = MTLPixelFormatRGBA8Unorm;
	d.rasterSampleCount = 4;
	id<MTLRenderPipelineState> p = [dev newRenderPipelineStateWithDescriptor:d error:&err];
	MC_NOTNIL(p, err);
	MTLTextureDescriptor* md = [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:MTLPixelFormatRGBA8Unorm width:64 height:64 mipmapped:NO];
	md.textureType = MTLTextureType2DMultisample; md.sampleCount = 4; md.storageMode = MTLStorageModePrivate; md.usage = MTLTextureUsageRenderTarget;
	id<MTLTexture> ms = [dev newTextureWithDescriptor:md];
	id<MTLTexture> t = rt(dev);
	float pos[6] = { -1, -1, 1, -1, -1, 1 };  // lower-left half: the diagonal is an edge
	id<MTLBuffer> pb = [dev newBufferWithBytes:pos length:sizeof pos options:0];
	MTLRenderPassDescriptor* rp = [MTLRenderPassDescriptor renderPassDescriptor];
	rp.colorAttachments[0].texture = ms;
	rp.colorAttachments[0].resolveTexture = t;
	rp.colorAttachments[0].loadAction = MTLLoadActionClear;
	rp.colorAttachments[0].clearColor = MTLClearColorMake(0, 0, 0, 1);
	rp.colorAttachments[0].storeAction = MTLStoreActionMultisampleResolve;
	id<MTLCommandBuffer> cb = [mc_queue(dev) commandBuffer];
	id<MTLRenderCommandEncoder> re = [cb renderCommandEncoderWithDescriptor:rp];
	[re setRenderPipelineState:p];
	[re setVertexBuffer:pb offset:0 atIndex:0];
	[re drawPrimitives:MTLPrimitiveTypeTriangle vertexStart:0 vertexCount:3];
	[re endEncoding];
	NSString* e = mc_run(cb);
	MC_CHECK(!e, @"%@", e);
	// inside: blue 255; outside: 0; on the diagonal some texel holds a blend
	int partial = 0;
	for (int i = 0; i < 64; i++) { int b = (mc_texel_rgba8(t, i, i) >> 16) & 0xff; if (b > 20 && b < 235) partial++; }
	uint32_t in = mc_texel_rgba8(t, 5, 58), out = mc_texel_rgba8(t, 58, 5);
	MC_CHECK(((in >> 16) & 0xff) == 255 && ((out >> 16) & 0xff) == 0, @"inside %08x outside %08x", in, out);
	MC_CHECK(partial > 16, @"only %d edge texels are blends: no multisampling", partial);
	return MC_PASS;
}

MC_TEST(render, depth_test, "MTLDevice newDepthStencilStateWithDescriptor:;MTLRenderCommandEncoder setDepthStencilState:;"
        "MTLRenderPassDescriptor depthAttachment;MTLRenderPassDepthAttachmentDescriptor clearDepth;MTLDepthStencilDescriptor depthCompareFunction;"
        "MTLDepthStencilDescriptor depthWriteEnabled") {
	NSError* err = nil;
	id<MTLLibrary> l = mc_lib(dev, SRC, &err);
	MTLRenderPipelineDescriptor* d = [MTLRenderPipelineDescriptor new];
	d.vertexFunction = [l newFunctionWithName:@"quadz"];
	d.fragmentFunction = [l newFunctionWithName:@"color"];
	d.colorAttachments[0].pixelFormat = MTLPixelFormatRGBA8Unorm;
	d.depthAttachmentPixelFormat = MTLPixelFormatDepth32Float;
	id<MTLRenderPipelineState> p = [dev newRenderPipelineStateWithDescriptor:d error:&err];
	MC_NOTNIL(p, err);
	MTLDepthStencilDescriptor* dd = [MTLDepthStencilDescriptor new];
	dd.depthCompareFunction = MTLCompareFunctionLess; dd.depthWriteEnabled = YES;
	id<MTLDepthStencilState> ds = [dev newDepthStencilStateWithDescriptor:dd];
	MTLTextureDescriptor* zd = [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:MTLPixelFormatDepth32Float width:64 height:64 mipmapped:NO];
	zd.storageMode = MTLStorageModePrivate; zd.usage = MTLTextureUsageRenderTarget;
	id<MTLTexture> z = [dev newTextureWithDescriptor:zd], t = rt(dev);
	MTLRenderPassDescriptor* rp = pass(t, MTLClearColorMake(0, 0, 0, 1));
	rp.depthAttachment.texture = z; rp.depthAttachment.clearDepth = 1; rp.depthAttachment.loadAction = MTLLoadActionClear;
	rp.depthAttachment.storeAction = MTLStoreActionDontCare;
	id<MTLCommandBuffer> cb = [mc_queue(dev) commandBuffer];
	id<MTLRenderCommandEncoder> re = [cb renderCommandEncoderWithDescriptor:rp];
	[re setRenderPipelineState:p];
	[re setDepthStencilState:ds];
	float red[4] = { 1, 0, 0, 1 }, green[4] = { 0, 1, 0, 1 }, z1 = 0.3f, z2 = 0.6f;
	[re setVertexBytes:red length:16 atIndex:0]; [re setVertexBytes:&z1 length:4 atIndex:1];
	[re drawPrimitives:MTLPrimitiveTypeTriangleStrip vertexStart:0 vertexCount:4];
	[re setVertexBytes:green length:16 atIndex:0]; [re setVertexBytes:&z2 length:4 atIndex:1];  // behind: rejected
	[re drawPrimitives:MTLPrimitiveTypeTriangleStrip vertexStart:0 vertexCount:4];
	[re endEncoding];
	NSString* e = mc_run(cb);
	MC_CHECK(!e, @"%@", e);
	NSUInteger w = mc_count_wrong_rgba8(t, RGBA(255, 0, 0, 255), 0);
	MC_CHECK(w == 0, @"%lu texels not red: the farther quad passed the depth test", (unsigned long)w);
	return MC_PASS;
}

MC_TEST(render, stencil, "MTLDepthStencilDescriptor frontFaceStencil;MTLStencilDescriptor stencilCompareFunction;MTLStencilDescriptor depthStencilPassOperation;"
        "MTLRenderCommandEncoder setStencilReferenceValue:;MTLRenderPassDescriptor stencilAttachment") {
	NSError* err = nil;
	id<MTLLibrary> l = mc_lib(dev, SRC, &err);
	MTLRenderPipelineDescriptor* d = [MTLRenderPipelineDescriptor new];
	d.vertexFunction = [l newFunctionWithName:@"vquad"];
	d.fragmentFunction = [l newFunctionWithName:@"color"];
	d.colorAttachments[0].pixelFormat = MTLPixelFormatRGBA8Unorm;
	d.stencilAttachmentPixelFormat = MTLPixelFormatStencil8;
	id<MTLRenderPipelineState> p = [dev newRenderPipelineStateWithDescriptor:d error:&err];
	MC_NOTNIL(p, err);
	MTLStencilDescriptor* write = [MTLStencilDescriptor new];
	write.stencilCompareFunction = MTLCompareFunctionAlways; write.depthStencilPassOperation = MTLStencilOperationReplace;
	MTLStencilDescriptor* test = [MTLStencilDescriptor new];
	test.stencilCompareFunction = MTLCompareFunctionEqual;
	MTLDepthStencilDescriptor *dw = [MTLDepthStencilDescriptor new], *dt = [MTLDepthStencilDescriptor new];
	dw.frontFaceStencil = dw.backFaceStencil = write;
	dt.frontFaceStencil = dt.backFaceStencil = test;
	id<MTLDepthStencilState> sw = [dev newDepthStencilStateWithDescriptor:dw], st = [dev newDepthStencilStateWithDescriptor:dt];
	MTLTextureDescriptor* sd = [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:MTLPixelFormatStencil8 width:64 height:64 mipmapped:NO];
	sd.storageMode = MTLStorageModePrivate; sd.usage = MTLTextureUsageRenderTarget;
	id<MTLTexture> s = [dev newTextureWithDescriptor:sd], t = rt(dev);
	MTLRenderPassDescriptor* rp = pass(t, MTLClearColorMake(0, 0, 0, 1));
	rp.stencilAttachment.texture = s; rp.stencilAttachment.clearStencil = 0; rp.stencilAttachment.loadAction = MTLLoadActionClear;
	id<MTLCommandBuffer> cb = [mc_queue(dev) commandBuffer];
	id<MTLRenderCommandEncoder> re = [cb renderCommandEncoderWithDescriptor:rp];
	[re setRenderPipelineState:p];
	float black[4] = { 0, 0, 0, 1 }, white[4] = { 1, 1, 1, 1 };
	// write 7 into the left half only
	[re setDepthStencilState:sw]; [re setStencilReferenceValue:7];
	[re setScissorRect:(MTLScissorRect){ 0, 0, 32, 64 }];
	[re setVertexBytes:black length:16 atIndex:0];
	[re drawPrimitives:MTLPrimitiveTypeTriangleStrip vertexStart:0 vertexCount:4];
	// draw white everywhere where stencil == 7
	[re setDepthStencilState:st];
	[re setScissorRect:(MTLScissorRect){ 0, 0, 64, 64 }];
	[re setVertexBytes:white length:16 atIndex:0];
	[re drawPrimitives:MTLPrimitiveTypeTriangleStrip vertexStart:0 vertexCount:4];
	[re endEncoding];
	NSString* e = mc_run(cb);
	MC_CHECK(!e, @"%@", e);
	uint32_t l1 = mc_texel_rgba8(t, 10, 10), r1 = mc_texel_rgba8(t, 50, 10);
	MC_CHECK(l1 == 0xffffffff && r1 == RGBA(0, 0, 0, 255), @"left %08x right %08x", l1, r1);
	return MC_PASS;
}

MC_TEST(render, multiple_render_targets, "MTLRenderPassDescriptor colorAttachments;MTLRenderPipelineDescriptor colorAttachments") {
	NSError* err = nil;
	id<MTLLibrary> l = mc_lib(dev, SRC, &err);
	MTLRenderPipelineDescriptor* d = [MTLRenderPipelineDescriptor new];
	d.vertexFunction = [l newFunctionWithName:@"vquad"];
	d.fragmentFunction = [l newFunctionWithName:@"mrt"];
	for (int i = 0; i < 4; i++) d.colorAttachments[i].pixelFormat = MTLPixelFormatRGBA8Unorm;
	id<MTLRenderPipelineState> p = [dev newRenderPipelineStateWithDescriptor:d error:&err];
	MC_NOTNIL(p, err);
	MTLRenderPassDescriptor* rp = [MTLRenderPassDescriptor renderPassDescriptor];
	id<MTLTexture> ts[4];
	for (int i = 0; i < 4; i++) {
		ts[i] = mc_tex(dev, MTLPixelFormatRGBA8Unorm, 16, 16, MTLTextureUsageRenderTarget);
		rp.colorAttachments[i].texture = ts[i]; rp.colorAttachments[i].loadAction = MTLLoadActionClear;
		rp.colorAttachments[i].storeAction = MTLStoreActionStore;
	}
	float c[4] = { 0 };
	id<MTLCommandBuffer> cb = [mc_queue(dev) commandBuffer];
	id<MTLRenderCommandEncoder> re = [cb renderCommandEncoderWithDescriptor:rp];
	[re setRenderPipelineState:p]; [re setVertexBytes:c length:16 atIndex:0];
	[re drawPrimitives:MTLPrimitiveTypeTriangleStrip vertexStart:0 vertexCount:4];
	[re endEncoding];
	NSString* e = mc_run(cb);
	MC_CHECK(!e, @"%@", e);
	uint32_t want[4] = { RGBA(255, 0, 0, 255), RGBA(0, 255, 0, 255), RGBA(0, 0, 255, 255), 0xffffffff };
	for (int i = 0; i < 4; i++) MC_CHECK(mc_count_wrong_rgba8(ts[i], want[i], 0) == 0, @"target %d: %08x", i, mc_texel_rgba8(ts[i], 3, 3));
	return MC_PASS;
}

MC_TEST(render, layered_rendering, "MTLRenderPassDescriptor renderTargetArrayLength;MTLRenderPipelineDescriptor inputPrimitiveTopology") {
	MC_CLAIM([dev supportsFamily:MTLGPUFamilyApple5] || [dev supportsFamily:MTLGPUFamilyMac2]);
	NSError* err = nil;
	id<MTLLibrary> l = mc_lib(dev, SRC, &err);
	MTLRenderPipelineDescriptor* d = [MTLRenderPipelineDescriptor new];
	d.vertexFunction = [l newFunctionWithName:@"layered"];
	d.fragmentFunction = [l newFunctionWithName:@"lcolor"];
	d.colorAttachments[0].pixelFormat = MTLPixelFormatRGBA8Unorm;
	d.inputPrimitiveTopology = MTLPrimitiveTopologyClassTriangle;
	id<MTLRenderPipelineState> p = [dev newRenderPipelineStateWithDescriptor:d error:&err];
	MC_NOTNIL(p, err);
	MTLTextureDescriptor* td = [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:MTLPixelFormatRGBA8Unorm width:16 height:16 mipmapped:NO];
	td.textureType = MTLTextureType2DArray; td.arrayLength = 3; td.storageMode = MTLStorageModeShared; td.usage = MTLTextureUsageRenderTarget;
	id<MTLTexture> t = [dev newTextureWithDescriptor:td];
	MTLRenderPassDescriptor* rp = pass(t, MTLClearColorMake(0, 0, 0, 1));
	rp.renderTargetArrayLength = 3;
	id<MTLCommandBuffer> cb = [mc_queue(dev) commandBuffer];
	id<MTLRenderCommandEncoder> re = [cb renderCommandEncoderWithDescriptor:rp];
	[re setRenderPipelineState:p];
	[re drawPrimitives:MTLPrimitiveTypeTriangleStrip vertexStart:0 vertexCount:4 instanceCount:3];
	[re endEncoding];
	NSString* e = mc_run(cb);
	MC_CHECK(!e, @"%@", e);
	uint32_t want[3] = { RGBA(255, 0, 0, 255), RGBA(0, 255, 0, 255), RGBA(0, 0, 255, 255) };
	for (NSUInteger s = 0; s < 3; s++) {
		uint32_t v = 0;
		[t getBytes:&v bytesPerRow:4 bytesPerImage:4 fromRegion:MTLRegionMake2D(5, 5, 1, 1) mipmapLevel:0 slice:s];
		MC_CHECK(v == want[s], @"layer %lu = %08x", (unsigned long)s, v);
	}
	return MC_PASS;
}

MC_TEST(render, programmable_blending, "MTLRenderCommandEncoder drawPrimitives:vertexStart:vertexCount:") {
	MC_CLAIM([dev supportsFamily:MTLGPUFamilyApple1]);
	NSError* err = nil;
	id<MTLRenderPipelineState> p = mc_rps(dev, SRC, @"vquad", @"fetch", MTLPixelFormatRGBA8Unorm, &err);
	MC_CLIENT_CHECK(p, @"%@", err.localizedDescription);
	id<MTLTexture> t = rt(dev);
	float c[4] = { 0 };
	id<MTLCommandBuffer> cb = [mc_queue(dev) commandBuffer];
	id<MTLRenderCommandEncoder> re = [cb renderCommandEncoderWithDescriptor:pass(t, MTLClearColorMake(0.25, 1, 0.5, 1))];
	[re setRenderPipelineState:p]; [re setVertexBytes:c length:16 atIndex:0];
	[re drawPrimitives:MTLPrimitiveTypeTriangleStrip vertexStart:0 vertexCount:4];
	[re endEncoding];
	NSString* e = mc_run(cb);
	MC_CHECK(!e, @"%@", e);
	uint32_t v = mc_texel_rgba8(t, 7, 7);
	MC_CHECK(abs((int)(v & 0xff) - 191) <= 1 && abs((int)((v >> 8) & 0xff) - 128) <= 1 && abs((int)((v >> 16) & 0xff) - 128) <= 1,
		@"%08x, want (191,128,128)", v);
	return MC_PASS;
}

static NSString* ff_draw(id<MTLDevice> dev, void (^state)(id<MTLRenderCommandEncoder>), NSUInteger vstart, id<MTLTexture>* out) {
	NSError* err = nil;
	id<MTLRenderPipelineState> p = mc_rps(dev, SRC, @"vquad", @"color", MTLPixelFormatRGBA8Unorm, &err);
	if (!p) return err.localizedDescription;
	id<MTLTexture> t = rt(dev);
	float c[4] = { 1, 1, 1, 1 };
	id<MTLCommandBuffer> cb = [mc_queue(dev) commandBuffer];
	id<MTLRenderCommandEncoder> re = [cb renderCommandEncoderWithDescriptor:pass(t, MTLClearColorMake(0, 0, 0, 1))];
	[re setRenderPipelineState:p]; [re setVertexBytes:c length:16 atIndex:0];
	state(re);
	[re drawPrimitives:MTLPrimitiveTypeTriangle vertexStart:vstart vertexCount:3];
	[re endEncoding];
	*out = t;
	return mc_run(cb);
}
// vertices 0,1,2 = (-1,-1) (1,-1) (-1,1): counter-clockwise in normalized device coordinates (y up)
MC_TEST(render, cull_mode_winding, "MTLRenderCommandEncoder setCullMode:;MTLRenderCommandEncoder setFrontFacingWinding:") {
	id<MTLTexture> t = nil;
	NSString* e = ff_draw(dev, ^(id<MTLRenderCommandEncoder> re) {
		[re setFrontFacingWinding:MTLWindingCounterClockwise]; [re setCullMode:MTLCullModeFront]; }, 0, &t);
	MC_CHECK(!e, @"%@", e);
	NSUInteger lit = mc_count_wrong_rgba8(t, RGBA(0, 0, 0, 255), 0);  // texels not left black
	MC_CHECK(lit == 0, @"%lu texels lit: a CCW triangle drawn with CCW front and front culling", (unsigned long)lit);
	e = ff_draw(dev, ^(id<MTLRenderCommandEncoder> re) {
		[re setFrontFacingWinding:MTLWindingClockwise]; [re setCullMode:MTLCullModeFront]; }, 0, &t);
	MC_CHECK(!e, @"%@", e);
	lit = mc_count_wrong_rgba8(t, RGBA(0, 0, 0, 255), 0);
	MC_CHECK(lit > 1900, @"%lu texels lit: with CW front the CCW triangle is a back face and stays", (unsigned long)lit);
	return MC_PASS;
}
MC_TEST(render, fill_mode_lines, "MTLRenderCommandEncoder setTriangleFillMode:") {
	id<MTLTexture> t = nil;
	NSString* e = ff_draw(dev, ^(id<MTLRenderCommandEncoder> re) { [re setTriangleFillMode:MTLTriangleFillModeLines]; }, 0, &t);
	MC_CHECK(!e, @"%@", e);
	NSUInteger lit = mc_count_wrong_rgba8(t, RGBA(0, 0, 0, 255), 0);
	MC_CHECK(lit > 60 && lit < 400, @"%lu texels lit: want only the triangle's outline", (unsigned long)lit);
	return MC_PASS;
}
MC_TEST(render, depth_bias_clip_blend_color, "MTLRenderCommandEncoder setDepthBias:slopeScale:clamp:;MTLRenderCommandEncoder setDepthClipMode:;"
        "MTLRenderCommandEncoder setBlendColorRed:green:blue:alpha:") {
	id<MTLTexture> t = nil;
	NSString* e = ff_draw(dev, ^(id<MTLRenderCommandEncoder> re) {
		[re setDepthBias:0 slopeScale:0 clamp:0]; [re setDepthClipMode:MTLDepthClipModeClamp]; [re setBlendColorRed:0 green:0 blue:0 alpha:0]; }, 0, &t);
	MC_CHECK(!e, @"%@", e);
	return MC_PASS;
}

MC_TEST(render, occlusion_query, "MTLRenderPassDescriptor visibilityResultBuffer;MTLRenderCommandEncoder setVisibilityResultMode:offset:") {
	NSError* err = nil;
	id<MTLRenderPipelineState> p = mc_rps(dev, SRC, @"vquad", @"color", MTLPixelFormatRGBA8Unorm, &err);
	MC_NOTNIL(p, err);
	id<MTLBuffer> vis = mc_buf(dev, 32);
	memset(vis.contents, 0xcc, 32);
	id<MTLTexture> t = rt(dev);
	MTLRenderPassDescriptor* rp = pass(t, MTLClearColorMake(0, 0, 0, 1));
	rp.visibilityResultBuffer = vis;
	float c[4] = { 1, 1, 1, 1 };
	id<MTLCommandBuffer> cb = [mc_queue(dev) commandBuffer];
	id<MTLRenderCommandEncoder> re = [cb renderCommandEncoderWithDescriptor:rp];
	[re setRenderPipelineState:p]; [re setVertexBytes:c length:16 atIndex:0];
	[re setVisibilityResultMode:MTLVisibilityResultModeCounting offset:0];
	[re drawPrimitives:MTLPrimitiveTypeTriangleStrip vertexStart:0 vertexCount:4];  // 4096 samples
	[re setVisibilityResultMode:MTLVisibilityResultModeCounting offset:8];
	[re setScissorRect:(MTLScissorRect){ 0, 0, 10, 10 }];
	[re drawPrimitives:MTLPrimitiveTypeTriangleStrip vertexStart:0 vertexCount:4];  // 100 samples
	[re setVisibilityResultMode:MTLVisibilityResultModeBoolean offset:16];
	[re setScissorRect:(MTLScissorRect){ 0, 0, 1, 1 }];
	[re drawPrimitives:MTLPrimitiveTypeTriangle vertexStart:0 vertexCount:0];       // nothing
	[re setVisibilityResultMode:MTLVisibilityResultModeDisabled offset:0];
	[re endEncoding];
	NSString* e = mc_run(cb);
	MC_CHECK(!e, @"%@", e);
	uint64_t* v = vis.contents;
	MC_CHECK(v[0] == 4096 && v[1] == 100 && v[2] == 0, @"counts %llu %llu %llu, want 4096 100 0", v[0], v[1], v[2]);
	return MC_PASS;
}

// One query a cell of an 8x8 grid: cell k of `frame` is drawn over (k + frame) % 9 of its rows, 8 samples each (0: a draw
// that hits nothing), and the odd cells of an odd frame set their mode and draw nothing at all.
static NSUInteger oq_want(NSUInteger k, NSUInteger frame) { return (k & 1) && (frame & 1) ? 0 : (k + frame) % 9 * 8; }
static void oq_cells(id<MTLRenderCommandEncoder> re, NSUInteger from, NSUInteger to, NSUInteger frame)
{
	for (NSUInteger k = from; k < to; k++) {
		NSUInteger rows = oq_want(k, frame) / 8;
		[re setVisibilityResultMode:MTLVisibilityResultModeCounting offset:8 * k];
		if ((k & 1) && (frame & 1)) continue;
		[re setScissorRect:rows ? (MTLScissorRect){ k % 8 * 8, k / 8 * 8, 8, rows } : (MTLScissorRect){ 0, 0, 1, 1 }];
		[re drawPrimitives:MTLPrimitiveTypeTriangleStrip vertexStart:0 vertexCount:rows ? 4 : 0];
	}
	[re setVisibilityResultMode:MTLVisibilityResultModeDisabled offset:0];
}

// What an occlusion culler does: every frame writes its queries into one of three buffers it uses in turn and reads
// them in the completion handler. A result left from an earlier frame, or read before the GPU wrote it, is a wrong
// count here (in RealityKit it made meshes vanish at random).
MC_TEST(render, occlusion_frames, "MTLRenderCommandEncoder setVisibilityResultMode:offset:;MTLCommandBuffer addCompletedHandler:") {
	NSError* err = nil;
	id<MTLRenderPipelineState> p = mc_rps(dev, SRC, @"vquad", @"color", MTLPixelFormatRGBA8Unorm, &err);
	MC_NOTNIL(p, err);
	id<MTLCommandQueue> q = mc_queue(dev);
	id<MTLTexture> t = rt(dev);
	id<MTLBuffer> vis[3];
	for (int i = 0; i < 3; i++) memset((vis[i] = mc_buf(dev, 65 * 8)).contents, 0xcc, 65 * 8);
	dispatch_semaphore_t room = dispatch_semaphore_create(0);  // from 0: one freed below its first value traps
	for (int i = 0; i < 3; i++) dispatch_semaphore_signal(room);
	__block NSUInteger wrong = 0;
	__block NSString* first = nil;
	NSObject* lock = [NSObject new];
	const NSUInteger frames = 90;
	for (NSUInteger f = 0; f < frames; f++) {
		MC_CHECK(!dispatch_semaphore_wait(room, dispatch_time(DISPATCH_TIME_NOW, 20ll * NSEC_PER_SEC)), @"frame %lu: no completion", (unsigned long)f);
		id<MTLBuffer> v = vis[f % 3];
		MTLRenderPassDescriptor* rp = pass(t, MTLClearColorMake(0, 0, 0, 1));
		rp.visibilityResultBuffer = v;
		float c[4] = { 1, 1, 1, 1 };
		id<MTLCommandBuffer> cb = [q commandBuffer];
		id<MTLRenderCommandEncoder> re = [cb renderCommandEncoderWithDescriptor:rp];
		[re setRenderPipelineState:p]; [re setVertexBytes:c length:16 atIndex:0];
		oq_cells(re, 0, 64, f);
		[re endEncoding];
		[cb addCompletedHandler:^(id<MTLCommandBuffer> done) {
			const uint64_t* r = v.contents;
			@synchronized (lock) {
				if (done.error && !first) first = [NSString stringWithFormat:@"frame %lu: %@", (unsigned long)f, done.error];
				for (NSUInteger k = 0; k < 64; k++)
					if (r[k] != oq_want(k, f) && !wrong++ && !first)
						first = [NSString stringWithFormat:@"frame %lu query %lu: %llu, want %lu", (unsigned long)f, (unsigned long)k, r[k],
							(unsigned long)oq_want(k, f)];
				if (r[64] != 0xccccccccccccccccull && !first) first = [NSString stringWithFormat:@"frame %lu wrote past its queries", (unsigned long)f];
			}
			dispatch_semaphore_signal(room);
		}];
		[cb commit];
	}
	for (int i = 0; i < 3; i++)
		MC_CHECK(!dispatch_semaphore_wait(room, dispatch_time(DISPATCH_TIME_NOW, 20ll * NSEC_PER_SEC)), @"no completion at the end");
	@synchronized (lock) { MC_CHECK(!first, @"%lu results wrong; %@", (unsigned long)wrong, first); }
	return MC_PASS;
}

// The results on the GPU: a Private buffer written by the two encoders of a parallel encoder and, at another offset, by
// a later pass, copied by the same command buffer.
MC_TEST(render, occlusion_parallel_private, "MTLParallelRenderCommandEncoder renderCommandEncoder;MTLRenderPassDescriptor visibilityResultBuffer") {
	NSError* err = nil;
	id<MTLRenderPipelineState> p = mc_rps(dev, SRC, @"vquad", @"color", MTLPixelFormatRGBA8Unorm, &err);
	MC_NOTNIL(p, err);
	id<MTLBuffer> vis = [dev newBufferWithLength:65 * 8 options:MTLResourceStorageModePrivate], out = mc_buf(dev, 65 * 8);
	MC_CHECK(vis, @"no private buffer");
	id<MTLTexture> t = rt(dev);
	MTLRenderPassDescriptor* rp = pass(t, MTLClearColorMake(0, 0, 0, 1));
	rp.visibilityResultBuffer = vis;
	float c[4] = { 1, 1, 1, 1 };
	id<MTLCommandBuffer> cb = [mc_queue(dev) commandBuffer];
	id<MTLParallelRenderCommandEncoder> pe = [cb parallelRenderCommandEncoderWithDescriptor:rp];
	MC_NOTNIL(pe, nil);
	id<MTLRenderCommandEncoder> a = [pe renderCommandEncoder], b = [pe renderCommandEncoder];
	for (id<MTLRenderCommandEncoder> re in @[ a, b ]) { [re setRenderPipelineState:p]; [re setVertexBytes:c length:16 atIndex:0]; }
	oq_cells(b, 32, 64, 5);
	oq_cells(a, 0, 32, 5);
	[a endEncoding]; [b endEncoding]; [pe endEncoding];
	id<MTLRenderCommandEncoder> re = [cb renderCommandEncoderWithDescriptor:rp];
	[re setRenderPipelineState:p]; [re setVertexBytes:c length:16 atIndex:0];
	[re setVisibilityResultMode:MTLVisibilityResultModeCounting offset:64 * 8];
	[re drawPrimitives:MTLPrimitiveTypeTriangleStrip vertexStart:0 vertexCount:4];
	[re endEncoding];
	id<MTLBlitCommandEncoder> be = [cb blitCommandEncoder];
	[be copyFromBuffer:vis sourceOffset:0 toBuffer:out destinationOffset:0 size:65 * 8];
	[be endEncoding];
	NSString* e = mc_run(cb);
	MC_CHECK(!e, @"%@", e);
	const uint64_t* r = out.contents;
	for (NSUInteger k = 0; k < 64; k++) MC_CHECK(r[k] == oq_want(k, 5), @"query %lu: %llu, want %lu", (unsigned long)k, r[k], (unsigned long)oq_want(k, 5));
	MC_CHECK(r[64] == 4096, @"the later pass: %llu, want 4096", r[64]);
	return MC_PASS;
}

// The two encoders of a parallel encoder count at the same offset: one pass, so the answer is their sum, not the last
// encoder's own, here none. A pass after them with the same descriptor is another pass, whose count replaces theirs.
MC_TEST(render, occlusion_parallel_same, "MTLParallelRenderCommandEncoder renderCommandEncoder;MTLRenderPassDescriptor visibilityResultBuffer") {
	NSError* err = nil;
	id<MTLRenderPipelineState> p = mc_rps(dev, SRC, @"vquad", @"color", MTLPixelFormatRGBA8Unorm, &err);
	MC_NOTNIL(p, err);
	id<MTLBuffer> vis = mc_buf(dev, 24);
	MTLRenderPassDescriptor* rp = pass(rt(dev), MTLClearColorMake(0, 0, 0, 1));
	rp.colorAttachments[0].loadAction = MTLLoadActionLoad;
	rp.visibilityResultBuffer = vis;
	float c[4] = { 1, 1, 1, 1 };
	id<MTLCommandBuffer> cb = [mc_queue(dev) commandBuffer];
	id<MTLParallelRenderCommandEncoder> pe = [cb parallelRenderCommandEncoderWithDescriptor:rp];
	MC_NOTNIL(pe, nil);
	id<MTLRenderCommandEncoder> es[2] = { [pe renderCommandEncoder], [pe renderCommandEncoder] };
	for (int i = 0; i < 2; i++) {
		[es[i] setRenderPipelineState:p]; [es[i] setVertexBytes:c length:16 atIndex:0];
		for (int at = 0; at < 3; at++) {  // offset 0: 100 then none; offsets 8 and 16: 100 each
			[es[i] setVisibilityResultMode:MTLVisibilityResultModeCounting offset:8 * at];
			[es[i] setScissorRect:(MTLScissorRect){ 0, 0, 10, 10 }];
			[es[i] drawPrimitives:MTLPrimitiveTypeTriangleStrip vertexStart:0 vertexCount:i && !at ? 0 : 4];
		}
		[es[i] endEncoding];
	}
	[pe endEncoding];
	id<MTLRenderCommandEncoder> re = [cb renderCommandEncoderWithDescriptor:rp];
	[re setRenderPipelineState:p]; [re setVertexBytes:c length:16 atIndex:0];
	[re setVisibilityResultMode:MTLVisibilityResultModeCounting offset:16];
	[re setScissorRect:(MTLScissorRect){ 0, 0, 3, 5 }];
	[re drawPrimitives:MTLPrimitiveTypeTriangleStrip vertexStart:0 vertexCount:4];
	[re endEncoding];
	NSString* e = mc_run(cb);
	MC_CHECK(!e, @"%@", e);
	const uint64_t* v = vis.contents;
	MC_CHECK(v[0] == 100 && v[1] == 200 && v[2] == 15, @"%llu %llu %llu, want 100 200 15", v[0], v[1], v[2]);
	return MC_PASS;
}

// A pass with no attachment has its size and its sample count from the descriptor alone. The fragment function marks each
// sample it runs for in its pixel's word.
static NSString* const NO_ATTACHMENT = MC_MSL
	"vertex float4 whole(uint v [[vertex_id]]) { return float4((v & 1) ? 3.0 : -1.0, (v & 2) ? 3.0 : -1.0, 0.5, 1); }\n"
	"fragment void mark(float4 p [[position]], uint s [[sample_id]], device atomic_uint* seen [[buffer(0)]]) {\n"
	"  atomic_fetch_or_explicit(&seen[uint(p.y) * 16u + uint(p.x)], 1u << s, memory_order_relaxed); }\n";

MC_TEST(render, no_attachment, "MTLRenderPassDescriptor defaultRasterSampleCount;MTLRenderPassDescriptor renderTargetWidth;"
        "MTLRenderPassDescriptor renderTargetHeight") {
	NSError* err = nil;
	id<MTLLibrary> lib = mc_lib(dev, NO_ATTACHMENT, &err);
	MC_NOTNIL(lib, err);
	for (NSUInteger samples = 1; samples <= 4; samples *= 4) {
		MTLRenderPipelineDescriptor* pd = [MTLRenderPipelineDescriptor new];
		pd.vertexFunction = [lib newFunctionWithName:@"whole"];
		pd.fragmentFunction = [lib newFunctionWithName:@"mark"];
		pd.rasterSampleCount = samples;
		id<MTLRenderPipelineState> p = [dev newRenderPipelineStateWithDescriptor:pd error:&err];
		MC_NOTNIL(p, err);
		id<MTLBuffer> seen = mc_buf(dev, 16 * 16 * 4);
		MTLRenderPassDescriptor* rp = [MTLRenderPassDescriptor renderPassDescriptor];
		rp.renderTargetWidth = rp.renderTargetHeight = 16;
		rp.defaultRasterSampleCount = samples;
		id<MTLCommandBuffer> cb = [mc_queue(dev) commandBuffer];
		id<MTLRenderCommandEncoder> re = [cb renderCommandEncoderWithDescriptor:rp];
		MC_NOTNIL(re, nil);
		[re setRenderPipelineState:p];
		[re setFragmentBuffer:seen offset:0 atIndex:0];
		[re drawPrimitives:MTLPrimitiveTypeTriangle vertexStart:0 vertexCount:3];
		[re endEncoding];
		NSString* e = mc_run(cb);
		MC_CHECK(!e, @"%lu sample(s): %@", (unsigned long)samples, e);
		const uint32_t* v = seen.contents;
		for (int i = 0; i < 16 * 16; i++)
			MC_CHECK(v[i] == (1u << samples) - 1, @"%lu sample(s), pixel %d, %d: samples %#x", (unsigned long)samples, i % 16,
			         i / 16, v[i]);
	}
	return MC_PASS;
}

// A parallel encoder of a pass that accumulates: its two encoders draw 100 and 15 samples at offset 0 and the second one
// 15 at offset 8, each added to the 7 that was there.
MC_TEST(render, occlusion_parallel_accumulates, "MTLParallelRenderCommandEncoder renderCommandEncoder;MTLRenderPassDescriptor visibilityResultType") {
	NSError* err = nil;
	id<MTLRenderPipelineState> p = mc_rps(dev, SRC, @"vquad", @"color", MTLPixelFormatRGBA8Unorm, &err);
	MC_NOTNIL(p, err);
	id<MTLBuffer> vis = mc_buf(dev, 16);
	uint64_t* v = vis.contents;
	v[0] = v[1] = 7;
	MTLRenderPassDescriptor* rp = pass(rt(dev), MTLClearColorMake(0, 0, 0, 1));
	rp.visibilityResultBuffer = vis;
	SEL type = sel_registerName("setVisibilityResultType:");  // iOS 26: not in every SDK this builds against
	if (![rp respondsToSelector:type]) MC_SKIPF(@"this iOS has no -[MTLRenderPassDescriptor setVisibilityResultType:]; mtl4/occlusion_resumed_accumulates takes the same way");
	((void (*)(id, SEL, NSInteger))objc_msgSend)(rp, type, 1);  // MTLVisibilityResultTypeAccumulate
	float c[4] = { 1, 1, 1, 1 };
	id<MTLCommandBuffer> cb = [mc_queue(dev) commandBuffer];
	id<MTLParallelRenderCommandEncoder> pe = [cb parallelRenderCommandEncoderWithDescriptor:rp];
	MC_NOTNIL(pe, nil);
	id<MTLRenderCommandEncoder> es[2] = { [pe renderCommandEncoder], [pe renderCommandEncoder] };
	for (int i = 0; i < 2; i++) {
		[es[i] setRenderPipelineState:p]; [es[i] setVertexBytes:c length:16 atIndex:0];
		[es[i] setScissorRect:i ? (MTLScissorRect){ 0, 0, 3, 5 } : (MTLScissorRect){ 0, 0, 10, 10 }];
		for (int at = 0; at <= i; at++) {
			[es[i] setVisibilityResultMode:MTLVisibilityResultModeCounting offset:8 * at];
			[es[i] drawPrimitives:MTLPrimitiveTypeTriangleStrip vertexStart:0 vertexCount:4];
		}
		[es[i] endEncoding];
	}
	[pe endEncoding];
	NSString* e = mc_run(cb);
	MC_CHECK(!e, @"%@", e);
	MC_CHECK(v[0] == 122 && v[1] == 22, @"%llu %llu, want 122 22", v[0], v[1]);
	return MC_PASS;
}

// An offset taken twice in a pass, whose two counts add up (Apple's page allows an offset once in a pass; a device adds
// all the same), and a pass that accumulates: its count is added to what the buffer held, 7.
MC_TEST(render, occlusion_adds, "MTLRenderCommandEncoder setVisibilityResultMode:offset:;MTLRenderPassDescriptor visibilityResultType") {
	NSError* err = nil;
	id<MTLRenderPipelineState> p = mc_rps(dev, SRC, @"vquad", @"color", MTLPixelFormatRGBA8Unorm, &err);
	MC_NOTNIL(p, err);
	id<MTLBuffer> vis = mc_buf(dev, 32);
	memset(vis.contents, 0, 32);
	((uint64_t*)vis.contents)[3] = 7;
	id<MTLTexture> t = rt(dev);
	MTLRenderPassDescriptor* rp = pass(t, MTLClearColorMake(0, 0, 0, 1));
	rp.visibilityResultBuffer = vis;
	float c[4] = { 1, 1, 1, 1 };
	id<MTLCommandBuffer> cb = [mc_queue(dev) commandBuffer];
	BOOL accumulates = NO;
	for (int i = 0; i < 2; i++) {
		if (i) {
			SEL type = sel_registerName("setVisibilityResultType:");  // iOS 26: not in every SDK this builds against
			if (![rp respondsToSelector:type]) break;
			((void (*)(id, SEL, NSInteger))objc_msgSend)(rp, type, 1);  // MTLVisibilityResultTypeAccumulate
			accumulates = YES;
		}
		id<MTLRenderCommandEncoder> re = [cb renderCommandEncoderWithDescriptor:rp];
		[re setRenderPipelineState:p]; [re setVertexBytes:c length:16 atIndex:0];
		[re setScissorRect:(MTLScissorRect){ 0, 0, 10, 10 }];
		for (int k = 0; k < (i ? 1 : 3); k++) {
			[re setVisibilityResultMode:MTLVisibilityResultModeCounting offset:i ? 24 : k == 1 ? 8 : 0];
			[re drawPrimitives:MTLPrimitiveTypeTriangleStrip vertexStart:0 vertexCount:4];
		}
		[re endEncoding];
	}
	NSString* e = mc_run(cb);
	MC_CHECK(!e, @"%@", e);
	const uint64_t* v = vis.contents;
	[detail appendFormat:@"twice %llu once %llu accumulated %llu%s", v[0], v[1], v[3], accumulates ? "" : " (no visibilityResultType here)"];
	MC_CHECK(v[0] == 200 && v[1] == 100, @": want twice 200, once 100");
	MC_CHECK(!accumulates || v[3] == 107, @": want accumulated 107");
	return MC_PASS;
}

MC_TEST(render, parallel_encoder, "MTLCommandBuffer parallelRenderCommandEncoderWithDescriptor:;MTLParallelRenderCommandEncoder renderCommandEncoder") {
	NSError* err = nil;
	id<MTLRenderPipelineState> p = mc_rps(dev, SRC, @"vquad", @"color", MTLPixelFormatRGBA8Unorm, &err);
	MC_NOTNIL(p, err);
	id<MTLTexture> t = rt(dev);
	id<MTLCommandBuffer> cb = [mc_queue(dev) commandBuffer];
	id<MTLParallelRenderCommandEncoder> pe = [cb parallelRenderCommandEncoderWithDescriptor:pass(t, MTLClearColorMake(0, 0, 0, 1))];
	MC_NOTNIL(pe, nil);
	float red[4] = { 1, 0, 0, 1 }, blue[4] = { 0, 0, 1, 1 };
	id<MTLRenderCommandEncoder> a = [pe renderCommandEncoder], b = [pe renderCommandEncoder];
	[a setRenderPipelineState:p]; [a setVertexBytes:red length:16 atIndex:0];
	[a setScissorRect:(MTLScissorRect){ 0, 0, 32, 64 }];
	[a drawPrimitives:MTLPrimitiveTypeTriangleStrip vertexStart:0 vertexCount:4];
	[b setRenderPipelineState:p]; [b setVertexBytes:blue length:16 atIndex:0];
	[b setScissorRect:(MTLScissorRect){ 32, 0, 32, 64 }];
	[b drawPrimitives:MTLPrimitiveTypeTriangleStrip vertexStart:0 vertexCount:4];
	[a endEncoding]; [b endEncoding]; [pe endEncoding];
	NSString* e = mc_run(cb);
	MC_CHECK(!e, @"%@", e);
	MC_CHECK(mc_texel_rgba8(t, 5, 5) == RGBA(255, 0, 0, 255) && mc_texel_rgba8(t, 60, 5) == RGBA(0, 0, 255, 255),
		@"left %08x right %08x", mc_texel_rgba8(t, 5, 5), mc_texel_rgba8(t, 60, 5));
	return MC_PASS;
}

MC_TEST(render, load_store_actions, "MTLRenderPassAttachmentDescriptor loadAction;MTLLoadActionLoad;MTLStoreActionDontCare") {
	id<MTLTexture> t = rt(dev);
	id<MTLCommandBuffer> cb = [mc_queue(dev) commandBuffer];
	[[cb renderCommandEncoderWithDescriptor:pass(t, MTLClearColorMake(0, 0, 1, 1))] endEncoding];
	MTLRenderPassDescriptor* rp = pass(t, MTLClearColorMake(1, 0, 0, 1));
	rp.colorAttachments[0].loadAction = MTLLoadActionLoad;  // keeps blue
	[[cb renderCommandEncoderWithDescriptor:rp] endEncoding];
	NSString* e = mc_run(cb);
	MC_CHECK(!e, @"%@", e);
	MC_CHECK(mc_count_wrong_rgba8(t, RGBA(0, 0, 255, 255), 0) == 0, @"load lost the first pass: %08x", mc_texel_rgba8(t, 1, 1));
	return MC_PASS;
}

MC_TEST(render, depth_plane_3d, "MTLRenderPassAttachmentDescriptor depthPlane") {
	// a colour attachment renders one depth plane of a 3D texture; the level's other planes keep their texels
	enum { W = 16, D = 4, PLANE = 2 };
	MTLTextureDescriptor* td = [MTLTextureDescriptor new];
	td.textureType = MTLTextureType3D; td.pixelFormat = MTLPixelFormatRGBA8Unorm;
	td.width = W; td.height = W; td.depth = D;
	td.usage = MTLTextureUsageRenderTarget | MTLTextureUsageShaderRead; td.storageMode = MTLStorageModeShared;
	id<MTLTexture> t = [dev newTextureWithDescriptor:td];
	MC_NOTNIL(t, nil);
	static uint32_t texels[W * W * D];
	for (int i = 0; i < W * W * D; i++) texels[i] = RGBA(0, 0, 255, 255);
	[t replaceRegion:MTLRegionMake3D(0, 0, 0, W, W, D) mipmapLevel:0 slice:0 withBytes:texels bytesPerRow:W * 4 bytesPerImage:W * W * 4];
	NSError* err = nil;
	id<MTLRenderPipelineState> ps = mc_rps(dev, SRC, @"vquad", @"color", MTLPixelFormatRGBA8Unorm, &err);
	MC_NOTNIL(ps, err);
	MTLRenderPassDescriptor* p = pass(t, MTLClearColorMake(0, 0, 0, 1));
	p.colorAttachments[0].loadAction = MTLLoadActionLoad;
	p.colorAttachments[0].depthPlane = PLANE;
	id<MTLCommandBuffer> cb = [mc_queue(dev) commandBuffer];
	id<MTLRenderCommandEncoder> e = [cb renderCommandEncoderWithDescriptor:p];
	float red[4] = {1, 0, 0, 1};
	[e setRenderPipelineState:ps];
	[e setVertexBytes:red length:sizeof red atIndex:0];
	[e drawPrimitives:MTLPrimitiveTypeTriangleStrip vertexStart:0 vertexCount:4];
	[e endEncoding];
	NSString* s = mc_run(cb);
	MC_CHECK(!s, @"%@", s);
	memset(texels, 0, sizeof texels);
	[t getBytes:texels bytesPerRow:W * 4 bytesPerImage:W * W * 4 fromRegion:MTLRegionMake3D(0, 0, 0, W, W, D) mipmapLevel:0 slice:0];
	for (int z = 0; z < D; z++) {
		uint32_t want = z == PLANE ? RGBA(255, 0, 0, 255) : RGBA(0, 0, 255, 255);
		NSUInteger wrong = 0;
		for (int i = 0; i < W * W; i++) wrong += texels[z * W * W + i] != want;
		MC_CHECK(wrong == 0, @"plane %d: %lu texels wrong, first %08x (want %08x)", z, (unsigned long)wrong, texels[z * W * W], want);
	}
	return MC_PASS;
}

// MTLBufferLayoutStrideDynamic: the stride comes with each bind. Apple's simulator client raises for any stride but
// MTLAttributeStrideStatic, so on x86Sim libsimshim carries it to metalhostd (host/simshim/compat/simshim_carry.m).
// Six vertices STRIDE bytes apart after LEAD bytes of filler, which a wrong stride or offset fetches: a red
// bottom-left triangle and a blue top-right one. `form`: 0 the buffer bind, 1 the offset form after a bind at another
// offset and stride, 2 the bytes form, 3 the array form.
static NSString* vertex_stride(id<MTLDevice> dev, int form) {
	enum { STRIDE = 20, LEAD = 40 };
	NSError* err = nil;
	id<MTLLibrary> l = mc_lib(dev, SRC, &err);
	if (!l) return [NSString stringWithFormat:@"library: %@", err];
	MTLRenderPipelineDescriptor* d = [MTLRenderPipelineDescriptor new];
	d.vertexFunction = [l newFunctionWithName:@"vdesc"];
	d.fragmentFunction = [l newFunctionWithName:@"color"];
	d.colorAttachments[0].pixelFormat = MTLPixelFormatRGBA8Unorm;
	MTLVertexDescriptor* vd = [MTLVertexDescriptor vertexDescriptor];
	vd.attributes[0].format = MTLVertexFormatFloat2; vd.attributes[0].offset = 0; vd.attributes[0].bufferIndex = 1;
	vd.attributes[1].format = MTLVertexFormatUChar4Normalized; vd.attributes[1].offset = 8; vd.attributes[1].bufferIndex = 1;
	vd.layouts[1].stride = MTLBufferLayoutStrideDynamic;
	d.vertexDescriptor = vd;
	id<MTLRenderPipelineState> p = [dev newRenderPipelineStateWithDescriptor:d error:&err];
	if (!p) return [NSString stringWithFormat:@"pipeline: %@", err];
	struct V { float x, y; uint8_t c[4]; } q[6] = {
		{ -1, -1, { 255, 0, 0, 255 } }, { 1, -1, { 255, 0, 0, 255 } }, { -1, 1, { 255, 0, 0, 255 } },
		{ 1, -1, { 0, 0, 255, 255 } }, { 1, 1, { 0, 0, 255, 255 } }, { -1, 1, { 0, 0, 255, 255 } } };
	uint8_t data[LEAD + 6 * STRIDE];
	memset(data, 0x3c, sizeof data);
	for (int k = 0; k < 6; k++) memcpy(data + LEAD + k * STRIDE, &q[k], sizeof q[k]);
	id<MTLBuffer> vb = [dev newBufferWithBytes:data length:sizeof data options:0];
	id<MTLTexture> t = rt(dev);
	id<MTLCommandBuffer> cb = [mc_queue(dev) commandBuffer];
	id<MTLRenderCommandEncoder> re = [cb renderCommandEncoderWithDescriptor:pass(t, MTLClearColorMake(0, 0, 0, 1))];
	[re setRenderPipelineState:p];
	switch (form) {
	case 0: [re setVertexBuffer:vb offset:LEAD attributeStride:STRIDE atIndex:1]; break;
	case 1:
		[re setVertexBuffer:vb offset:0 attributeStride:12 atIndex:1];
		[re setVertexBufferOffset:LEAD attributeStride:STRIDE atIndex:1];
		break;
	case 2: [re setVertexBytes:data + LEAD length:6 * STRIDE attributeStride:STRIDE atIndex:1]; break;
	default: {
		__unsafe_unretained id<MTLBuffer> bs[1] = { vb };
		NSUInteger os[1] = { LEAD }, ss[1] = { STRIDE };
		[re setVertexBuffers:bs offsets:os attributeStrides:ss withRange:NSMakeRange(1, 1)];
	}
	}
	[re drawPrimitives:MTLPrimitiveTypeTriangle vertexStart:0 vertexCount:6];
	[re endEncoding];
	NSString* e = mc_run(cb);
	if (e) return e;
	uint32_t a = mc_texel_rgba8(t, 4, 60), b = mc_texel_rgba8(t, 60, 4);
	if (a != RGBA(255, 0, 0, 255) || b != RGBA(0, 0, 255, 255))
		return [NSString stringWithFormat:@"bottom-left %08x (want red) top-right %08x (want blue)", a, b];
	return nil;
}
MC_TEST(render, vertex_attribute_stride_dynamic, "MTLRenderCommandEncoder setVertexBuffer:offset:attributeStride:atIndex:;"
        "MTLBufferLayoutStrideDynamic") {
	NSString* e = vertex_stride(dev, 0); MC_CHECK(!e, @"%@", e); return MC_PASS;
}
MC_TEST(render, vertex_offset_attribute_stride, "MTLRenderCommandEncoder setVertexBufferOffset:attributeStride:atIndex:") {
	NSString* e = vertex_stride(dev, 1); MC_CHECK(!e, @"%@", e); return MC_PASS;
}
MC_TEST(render, vertex_bytes_attribute_stride, "MTLRenderCommandEncoder setVertexBytes:length:attributeStride:atIndex:") {
	NSString* e = vertex_stride(dev, 2); MC_CHECK(!e, @"%@", e); return MC_PASS;
}
MC_TEST(render, vertex_buffers_attribute_strides, "MTLRenderCommandEncoder setVertexBuffers:offsets:attributeStrides:withRange:") {
	NSString* e = vertex_stride(dev, 3); MC_CHECK(!e, @"%@", e); return MC_PASS;
}

// Fragment visible function tables: a fragment function that links two [[visible]] functions calls them through a
// fragment table (left half entry 0, right half entry 1), whose entries swap between two command buffers. Plain mtlvk
// refuses fragment function tables by name (the native path builds them): skipped there.
static NSString* const SRC_FVFT = MC_MSL
	"struct FO { float4 p [[position]]; };\n"
	"vertex FO fv_quad(uint v [[vertex_id]]) {\n"
	"  FO o; o.p = float4((v & 1) ? 1.0 : -1.0, (v & 2) ? 1.0 : -1.0, 0.5, 1); return o; }\n"
	"[[visible]] float4 fv_red(float2 p) { return float4(1, 0, 0, 1); }\n"
	"[[visible]] float4 fv_blue(float2 p) { return float4(0, 0, 1, 1); }\n"
	"fragment float4 fv_frag(FO i [[stage_in]], visible_function_table<float4(float2)> t [[buffer(0)]]) {\n"
	"  return t[i.p.x < 32.0 ? 0 : 1](i.p.xy); }\n";

// pixels of `t` (64x64 RGBA8) that are not `left` in its left half or `right` in its right half
static NSUInteger fvft_wrong(id<MTLTexture> t, uint32_t left, uint32_t right, uint32_t* first)
{
	uint32_t px[64 * 64];
	[t getBytes:px bytesPerRow:64 * 4 fromRegion:MTLRegionMake2D(0, 0, 64, 64) mipmapLevel:0];
	NSUInteger wrong = 0;
	for (int i = 0; i < 64 * 64; i++)
		if (px[i] != (i % 64 < 32 ? left : right) && !wrong++) *first = px[i];
	return wrong;
}

static NSString* fvft_draw(id<MTLDevice> dev, id<MTLRenderPipelineState> p, id<MTLVisibleFunctionTable> vt, uint32_t left,
                           uint32_t right)
{
	id<MTLTexture> t = rt(dev);
	id<MTLCommandBuffer> cb = [mc_queue(dev) commandBuffer];
	id<MTLRenderCommandEncoder> re = [cb renderCommandEncoderWithDescriptor:pass(t, MTLClearColorMake(0, 0, 0, 1))];
	[re setRenderPipelineState:p];
	[re setFragmentVisibleFunctionTable:vt atBufferIndex:0];
	[re drawPrimitives:MTLPrimitiveTypeTriangleStrip vertexStart:0 vertexCount:4];
	[re endEncoding];
	NSString* e = mc_run(cb);
	if (e) return e;
	uint32_t first = 0;
	NSUInteger w = fvft_wrong(t, left, right, &first);
	return w ? [NSString stringWithFormat:@"%lu of 4096 pixels wrong, the first %08x", (unsigned long)w, first] : nil;
}

MC_TEST(render, fragment_function_table, "MTLRenderPipelineDescriptor setFragmentLinkedFunctions:;"
        "MTLRenderPipelineState newVisibleFunctionTableWithDescriptor:stage:;"
        "MTLRenderPipelineState functionHandleWithFunction:stage:;"
        "MTLRenderCommandEncoder setFragmentVisibleFunctionTable:atBufferIndex:") {
	NSError* err = nil;
	id<MTLLibrary> l = mc_lib(dev, SRC_FVFT, &err);
	MC_NOTNIL(l, err);
	id<MTLFunction> red = [l newFunctionWithName:@"fv_red"], blue = [l newFunctionWithName:@"fv_blue"];
	MC_CHECK(red && blue, @"visible functions %@ %@", red, blue);
	MTLRenderPipelineDescriptor* d = [MTLRenderPipelineDescriptor new];
	d.vertexFunction = [l newFunctionWithName:@"fv_quad"];
	d.fragmentFunction = [l newFunctionWithName:@"fv_frag"];
	d.colorAttachments[0].pixelFormat = MTLPixelFormatRGBA8Unorm;
	MTLLinkedFunctions* lf = [MTLLinkedFunctions linkedFunctions];
	lf.functions = @[ red, blue ];
	d.fragmentLinkedFunctions = lf;
	id<MTLRenderPipelineState> p = [dev newRenderPipelineStateWithDescriptor:d error:&err];
	if (!p && [err.localizedDescription containsString:@"need the native path"])
		MC_SKIPF(@"%@", err.localizedDescription);
	MC_NOTNIL(p, err);
	MTLVisibleFunctionTableDescriptor* vd = [MTLVisibleFunctionTableDescriptor visibleFunctionTableDescriptor];
	vd.functionCount = 2;
	id<MTLVisibleFunctionTable> vt = [p newVisibleFunctionTableWithDescriptor:vd stage:MTLRenderStageFragment];
	MC_CHECK(vt, @"no fragment visible function table");
	id<MTLFunctionHandle> hr = [p functionHandleWithFunction:red stage:MTLRenderStageFragment];
	id<MTLFunctionHandle> hb = [p functionHandleWithFunction:blue stage:MTLRenderStageFragment];
	MC_CHECK(hr && hb, @"function handles %@ %@", hr, hb);
	[vt setFunction:hr atIndex:0];
	[vt setFunction:hb atIndex:1];
	NSString* e = fvft_draw(dev, p, vt, RGBA(255, 0, 0, 255), RGBA(0, 0, 255, 255));
	MC_CHECK(!e, @"first entries: %@", e);
	[vt setFunction:hb atIndex:0];
	[vt setFunction:hr atIndex:1];
	e = fvft_draw(dev, p, vt, RGBA(0, 0, 255, 255), RGBA(255, 0, 0, 255));
	MC_CHECK(!e, @"swapped entries: %@", e);
	return MC_PASS;
}

// fv_red linked with the pipeline, fv_blue (compiled to binary) added to it later: the new pipeline state's fragment
// table holds both. Vertex binary functions link nothing: refused by name (nil).
MC_TEST(render, fragment_add_binary_functions, "MTLRenderPipelineState newRenderPipelineStateWithAdditionalBinaryFunctions:error:;"
        "MTLRenderPipelineState newVisibleFunctionTableWithDescriptor:stage:;"
        "MTLRenderPipelineState functionHandleWithFunction:stage:") {
	NSError* err = nil;
	id<MTLLibrary> l = mc_lib(dev, SRC_FVFT, &err);
	MC_NOTNIL(l, err);
	id<MTLFunction> red = [l newFunctionWithName:@"fv_red"];
	MTLFunctionDescriptor* fd = [MTLFunctionDescriptor functionDescriptor];
	fd.name = @"fv_blue";
	fd.options = MTLFunctionOptionCompileToBinary;
	id<MTLFunction> blue = [l newFunctionWithDescriptor:fd error:&err];
	MC_NOTNIL(blue, err);
	MC_CHECK(red, @"no fv_red");
	MTLRenderPipelineDescriptor* d = [MTLRenderPipelineDescriptor new];
	d.vertexFunction = [l newFunctionWithName:@"fv_quad"];
	d.fragmentFunction = [l newFunctionWithName:@"fv_frag"];
	d.colorAttachments[0].pixelFormat = MTLPixelFormatRGBA8Unorm;
	d.supportAddingFragmentBinaryFunctions = YES;
	MTLLinkedFunctions* lf = [MTLLinkedFunctions linkedFunctions];
	lf.functions = @[ red ];
	d.fragmentLinkedFunctions = lf;
	id<MTLRenderPipelineState> p = [dev newRenderPipelineStateWithDescriptor:d error:&err];
	if (!p && [err.localizedDescription containsString:@"need the native path"])
		MC_SKIPF(@"%@", err.localizedDescription);
	MC_NOTNIL(p, err);
	MTLRenderPipelineFunctionsDescriptor* vadd = [MTLRenderPipelineFunctionsDescriptor new];
	vadd.vertexAdditionalBinaryFunctions = @[ blue ];
	MC_CHECK(![p newRenderPipelineStateWithAdditionalBinaryFunctions:vadd error:&err],
	         @"a pipeline state with a vertex binary function added");
	MTLRenderPipelineFunctionsDescriptor* add = [MTLRenderPipelineFunctionsDescriptor new];
	add.fragmentAdditionalBinaryFunctions = @[ blue ];
	err = nil;
	id<MTLRenderPipelineState> q = [p newRenderPipelineStateWithAdditionalBinaryFunctions:add error:&err];
	MC_NOTNIL(q, err);
	MTLVisibleFunctionTableDescriptor* vd = [MTLVisibleFunctionTableDescriptor visibleFunctionTableDescriptor];
	vd.functionCount = 2;
	id<MTLVisibleFunctionTable> vt = [q newVisibleFunctionTableWithDescriptor:vd stage:MTLRenderStageFragment];
	MC_CHECK(vt, @"no fragment visible function table");
	id<MTLFunctionHandle> hr = [q functionHandleWithFunction:red stage:MTLRenderStageFragment];
	id<MTLFunctionHandle> hb = [q functionHandleWithFunction:blue stage:MTLRenderStageFragment];
	MC_CHECK(hr && hb, @"function handles %@ %@", hr, hb);
	[vt setFunction:hr atIndex:0];
	[vt setFunction:hb atIndex:1];
	NSString* e = fvft_draw(dev, q, vt, RGBA(255, 0, 0, 255), RGBA(0, 0, 255, 255));
	MC_CHECK(!e, @"added binary function: %@", e);
	return MC_PASS;
}

// a mesh pipeline this stack refuses is nil with the reason, and the app goes on: mtlvk used to quit, or to hand out a
// state whose draws were skipped
static NSString* const MESH_SRC = MC_MSL
	"struct V { float4 p [[position]]; };\n"
	"using M = mesh<V, void, 3, 1, topology::triangle>;\n"
	"[[mesh]] void one(M m, uint t [[thread_index_in_threadgroup]]) {\n"
	"  V v; v.p = float4(t == 1 ? 3 : -1, t == 2 ? 3 : -1, 0.5, 1); m.set_vertex(t, v); m.set_index(t, t);\n"
	"  if (t == 0) m.set_primitive_count(1); }\n"
	"fragment float4 green() { return float4(0, 1, 0, 1); }\n";

MC_TEST(render, refused_mesh_pipeline, "MTLDevice newRenderPipelineStateWithMeshDescriptor:options:reflection:error:") {
	NSError* err = nil;
	id<MTLLibrary> lib = mc_lib(dev, MESH_SRC, &err);
	MC_NOTNIL(lib, err);
	MTLMeshRenderPipelineDescriptor* d = [MTLMeshRenderPipelineDescriptor new];
	d.meshFunction = [lib newFunctionWithName:@"one"];
	d.fragmentFunction = [lib newFunctionWithName:@"green"];
	d.colorAttachments[0].pixelFormat = MTLPixelFormatRGBA8Unorm;
	d.rasterSampleCount = 3;	// no GPU has it
	id<MTLRenderPipelineState> p = [dev newRenderPipelineStateWithMeshDescriptor:d options:MTLPipelineOptionNone reflection:nil error:&err];
	MC_CHECK(!p, @"a state with 3 samples");
	MC_CHECK(err.localizedDescription.length, @"no reason");
	// the process behind the device still answers
	id<MTLTexture> t = rt(dev);
	id<MTLCommandBuffer> cb = [mc_queue(dev) commandBuffer];
	[[cb renderCommandEncoderWithDescriptor:pass(t, MTLClearColorMake(0, 1, 0, 1))] endEncoding];
	NSString* e = mc_run(cb);
	MC_CHECK(!e, @"%@", e);
	NSUInteger w = mc_count_wrong_rgba8(t, RGBA(0, 255, 0, 255), 0);
	MC_CHECK(w == 0, @"%lu texels wrong", (unsigned long)w);
	return MC_PASS;
}

// a pipeline with an object function draws, or is nil with the reason: what the GPU and its kernel lack is known when the
// pipeline is made, and an app can act on an NSError but not on a command buffer that fails at the first draw. The payload is
// none, 8 bytes and Metal's most; the mesh draws only where the object's grid and payload arrive.
static NSString* const OBJECT_SRC = MC_MSL
	"struct V { float4 p [[position]]; float4 c [[flat]]; };\n"
	"using M = mesh<V, void, 3, 1, topology::triangle>;\n"
	"static void full(M m, uint t, float4 c) {\n"
	"  V v; v.p = float4(t == 1 ? 3 : -1, t == 2 ? 3 : -1, 0.5, 1); v.c = c; m.set_vertex(t, v); m.set_index(t, t);\n"
	"  if (t == 0) m.set_primitive_count(1); }\n"
	"fragment float4 colour(V in [[stage_in]]) { return in.c; }\n"
	"#if WORDS\n"
	"struct P { uint word[WORDS]; };\n"
	"[[object]] void obj(object_data P& p [[payload]], mesh_grid_properties g, uint t [[thread_index_in_threadgroup]]) {\n"
	"  if (t == 3) { p.word[0] = 7; p.word[WORDS - 1] = 9; }\n"
	"  if (t == 0) g.set_threadgroups_per_grid(uint3(1, 1, 1)); }\n"
	"[[mesh]] void msh(M m, const object_data P& p [[payload]], uint t [[thread_index_in_threadgroup]]) {\n"
	"  full(m, t, p.word[0] == 7 && p.word[WORDS - 1] == 9 ? float4(0, 1, 0, 1) : float4(0, 0, 1, 1)); }\n"
	"#else\n"
	"[[object]] void obj(mesh_grid_properties g, uint t [[thread_index_in_threadgroup]]) {\n"
	"  if (t == 0) g.set_threadgroups_per_grid(uint3(1, 1, 1)); }\n"
	"[[mesh]] void msh(M m, uint t [[thread_index_in_threadgroup]]) { full(m, t, float4(0, 1, 0, 1)); }\n"
	"#endif\n";

MC_TEST(render, object_pipeline_draws_or_is_nil, "MTLDevice newRenderPipelineStateWithMeshDescriptor:options:reflection:error:;"
	"MTLRenderCommandEncoder drawMeshThreadgroups:threadsPerObjectThreadgroup:threadsPerMeshThreadgroup:") {
	MC_CLAIM([dev supportsFamily:MTLGPUFamilyApple7] || [dev supportsFamily:MTLGPUFamilyMetal3]);
	static const NSUInteger payloads[] = { 0, 8, 16384 };
	for (int i = 0; i < 3; i++) {
		const unsigned long bytes = payloads[i];
		NSError* err = nil;
		id<MTLLibrary> lib = mc_lib(dev, [NSString stringWithFormat:@"#define WORDS %lu\n%@", bytes / 4, OBJECT_SRC], &err);
		MC_NOTNIL(lib, err);
		MTLMeshRenderPipelineDescriptor* d = [MTLMeshRenderPipelineDescriptor new];
		d.objectFunction = [lib newFunctionWithName:@"obj"];
		d.meshFunction = [lib newFunctionWithName:@"msh"];
		d.fragmentFunction = [lib newFunctionWithName:@"colour"];
		MC_CHECK(d.objectFunction && d.meshFunction && d.fragmentFunction, @"%lu bytes: no functions", bytes);
		d.colorAttachments[0].pixelFormat = MTLPixelFormatRGBA8Unorm;
		d.maxTotalThreadsPerObjectThreadgroup = 4;
		d.payloadMemoryLength = bytes;
		err = nil;
		id<MTLRenderPipelineState> p = [dev newRenderPipelineStateWithMeshDescriptor:d options:MTLPipelineOptionNone reflection:nil error:&err];
		if (!p) {
			MC_CHECK(err.localizedDescription.length, @"%lu bytes: nil without a reason", bytes);
			[detail appendFormat:@"%lu bytes: nil: %@; ", bytes, err.localizedDescription];
			continue;
		}
		id<MTLTexture> t = rt(dev);
		id<MTLCommandBuffer> cb = [mc_queue(dev) commandBuffer];
		id<MTLRenderCommandEncoder> re = [cb renderCommandEncoderWithDescriptor:pass(t, MTLClearColorMake(1, 0, 0, 1))];
		[re setRenderPipelineState:p];
		[re drawMeshThreadgroups:MTLSizeMake(1, 1, 1) threadsPerObjectThreadgroup:MTLSizeMake(4, 1, 1) threadsPerMeshThreadgroup:MTLSizeMake(3, 1, 1)];
		[re endEncoding];
		NSString* e = mc_run(cb);
		MC_CHECK(!e, @"%lu bytes: the pipeline was made, and its draw failed: %@", bytes, e);
		NSUInteger w = mc_count_wrong_rgba8(t, RGBA(0, 255, 0, 255), 0);
		MC_CHECK(w == 0, @"%lu bytes: %lu texels wrong", bytes, (unsigned long)w);
		[detail appendFormat:@"%lu bytes: drawn; ", bytes];
	}
	return MC_PASS;
}

// mesh functions with an output or a size that a driver may not carry: each pipeline draws its whole target, or is nil with
// the reason, and never fails the command buffer of its draw. The five are what native AGX has refused at the first draw.
static NSString* const SHAPE_SRC = MC_MSL
	"struct V { float4 p [[position]]; FIELD };\n"
	"struct P { uint n [[render_target_array_index]]; }; struct Q { uint n [[viewport_array_index]]; };\n"
	"using M = mesh<V, PRIMITIVE, 3, COUNT, topology::TOPOLOGY>;\n"
	"[[mesh]] void msh(M m, uint t [[thread_index_in_threadgroup]]) {\n"
	"  V v; v.p = POINT ? float4(0, 0, 0.5, 1) : float4(t == 1 ? 3 : -1, t == 2 ? 3 : -1, 0.5, 1); SET\n"
	"  m.set_vertex(t, v); m.set_index(t, t);\n"
	"  if (t == 0) { EACH m.set_primitive_count(1); } }\n"
	"fragment float4 green() { return float4(0, 1, 0, 1); }\n";

MC_TEST(render, mesh_pipeline_draws_or_is_nil, "MTLDevice newRenderPipelineStateWithMeshDescriptor:options:reflection:error:;"
	"MTLRenderCommandEncoder drawMeshThreadgroups:threadsPerObjectThreadgroup:threadsPerMeshThreadgroup:") {
	MC_CLAIM([dev supportsFamily:MTLGPUFamilyApple7] || [dev supportsFamily:MTLGPUFamilyMetal3]);
	static const struct { const char *what, *field, *primitive, *count, *topology, *set, *each; } shapes[] = {
		{ "257 primitives", "", "void", "257", "triangle", "", "" },
		{ "a clip distance", "float clip [[clip_distance]][1];", "void", "1", "triangle", "v.clip[0] = 1;", "" },
		{ "a point size", "float size [[point_size]];", "void", "1", "point", "v.size = 200;", "" },
		{ "a layer", "", "P", "1", "triangle", "", "P p; p.n = 0; m.set_primitive(0, p);" },
		{ "a viewport", "", "Q", "1", "triangle", "", "Q p; p.n = 0; m.set_primitive(0, p);" },
	};
	for (size_t i = 0; i < sizeof shapes / sizeof *shapes; i++) {
		NSError* err = nil;
		id<MTLLibrary> lib = mc_lib(dev, [NSString stringWithFormat:@"#define FIELD %s\n#define PRIMITIVE %s\n#define COUNT %s\n"
			"#define TOPOLOGY %s\n#define POINT %d\n#define SET %s\n#define EACH %s\n%@", shapes[i].field, shapes[i].primitive,
			shapes[i].count, shapes[i].topology, shapes[i].field[0] == 'f' && shapes[i].topology[0] == 'p', shapes[i].set,
			shapes[i].each, SHAPE_SRC], &err);
		MC_NOTNIL(lib, err);
		MTLMeshRenderPipelineDescriptor* d = [MTLMeshRenderPipelineDescriptor new];
		d.meshFunction = [lib newFunctionWithName:@"msh"];
		d.fragmentFunction = [lib newFunctionWithName:@"green"];
		MC_CHECK(d.meshFunction && d.fragmentFunction, @"%s: no functions", shapes[i].what);
		d.colorAttachments[0].pixelFormat = MTLPixelFormatRGBA8Unorm;
		err = nil;
		id<MTLRenderPipelineState> p = [dev newRenderPipelineStateWithMeshDescriptor:d options:MTLPipelineOptionNone reflection:nil error:&err];
		if (!p) {
			MC_CHECK(err.localizedDescription.length, @"%s: nil without a reason", shapes[i].what);
			[detail appendFormat:@"%s: nil: %@; ", shapes[i].what, err.localizedDescription];
			continue;
		}
		id<MTLTexture> t = rt(dev);
		id<MTLCommandBuffer> cb = [mc_queue(dev) commandBuffer];
		id<MTLRenderCommandEncoder> re = [cb renderCommandEncoderWithDescriptor:pass(t, MTLClearColorMake(1, 0, 0, 1))];
		[re setRenderPipelineState:p];
		[re drawMeshThreadgroups:MTLSizeMake(1, 1, 1) threadsPerObjectThreadgroup:MTLSizeMake(1, 1, 1) threadsPerMeshThreadgroup:MTLSizeMake(3, 1, 1)];
		[re endEncoding];
		NSString* e = mc_run(cb);
		MC_CHECK(!e, @"%s: the pipeline was made, and its draw failed: %@", shapes[i].what, e);
		NSUInteger w = mc_count_wrong_rgba8(t, RGBA(0, 255, 0, 255), 0);
		MC_CHECK(w == 0, @"%s: %lu texels wrong", shapes[i].what, (unsigned long)w);
		[detail appendFormat:@"%s: drawn; ", shapes[i].what];
	}
	return MC_PASS;
}

// a mesh draw under 1 view and under 2, which it draws the same for each of
MC_TEST(render, mesh_draw_amplified, "MTLRenderCommandEncoder drawMeshThreadgroups:threadsPerObjectThreadgroup:threadsPerMeshThreadgroup:") {
	NSError* err = nil;
	id<MTLLibrary> lib = mc_lib(dev, MESH_SRC, &err);
	MC_NOTNIL(lib, err);
	MTLMeshRenderPipelineDescriptor* d = [MTLMeshRenderPipelineDescriptor new];
	d.meshFunction = [lib newFunctionWithName:@"one"];
	d.fragmentFunction = [lib newFunctionWithName:@"green"];
	d.colorAttachments[0].pixelFormat = MTLPixelFormatRGBA8Unorm;
	id<MTLRenderPipelineState> p = [dev newRenderPipelineStateWithMeshDescriptor:d options:MTLPipelineOptionNone reflection:nil error:&err];
	MC_NOTNIL(p, err);
	for (int views = 1; views <= 2; views++) {
		id<MTLTexture> t = rt(dev);
		id<MTLCommandBuffer> cb = [mc_queue(dev) commandBuffer];
		id<MTLRenderCommandEncoder> re = [cb renderCommandEncoderWithDescriptor:pass(t, MTLClearColorMake(1, 0, 0, 1))];
		[re setRenderPipelineState:p];
		[re setVertexAmplificationCount:views viewMappings:NULL];
		[re drawMeshThreadgroups:MTLSizeMake(1, 1, 1) threadsPerObjectThreadgroup:MTLSizeMake(1, 1, 1) threadsPerMeshThreadgroup:MTLSizeMake(3, 1, 1)];
		[re endEncoding];
		NSString* e = mc_run(cb);
		MC_CHECK(!e, @"%d views: %@", views, e);
		NSUInteger w = mc_count_wrong_rgba8(t, RGBA(0, 255, 0, 255), 0);
		MC_CHECK(w == 0, @"%lu texels wrong", (unsigned long)w);
	}
	return MC_PASS;
}

// The encoder's own tile size is the one its pass has: a tile function dispatched over it covers every pixel once, and
// each thread's position in the grid is the one of its tile and its place there. Over a plain and a parallel encoder,
// for passes that name no size and hold 4 to 48 bytes a pixel, reserve 40, or name 16 x 16. The sizes are checked before
// anything needs a tile function, so a renderer without them fails with the sizes in its detail.
static NSString* const TILE_SRC = MC_MSL
	"kernel void at(imageblock<COLORS, imageblock_layout_implicit> img, ushort2 l [[thread_position_in_threadgroup]],\n"
	"  uint2 g [[threadgroup_position_in_grid]], constant uint2& size [[buffer(0)]]) {\n"
	"  COLORS v = img.read(l); uint2 p = g * size + uint2(l); v.a += float4(p.x, p.y, g.x, g.y); img.write(v, l); }\n";

typedef struct { int colours; NSUInteger sample, named, want; } TileRow;

static MTLRenderPassDescriptor* tile_pass(id<MTLDevice> dev, TileRow row, id<MTLTexture> __strong* t) {
	MTLRenderPassDescriptor* p = [MTLRenderPassDescriptor renderPassDescriptor];
	for (int i = 0; i < row.colours; i++) {
		t[i] = mc_tex(dev, MTLPixelFormatRGBA32Float, 80, 48, MTLTextureUsageRenderTarget | MTLTextureUsageShaderRead);
		p.colorAttachments[i].texture = t[i];
		p.colorAttachments[i].loadAction = MTLLoadActionClear;
		p.colorAttachments[i].clearColor = MTLClearColorMake(1000, 2000, 3000, 4000);
		p.colorAttachments[i].storeAction = MTLStoreActionStore;
	}
	p.imageblockSampleLength = row.sample;
	p.tileWidth = p.tileHeight = row.named;
	return p;
}

MC_TEST(render, tile_size, "MTLRenderCommandEncoder tileWidth;MTLRenderCommandEncoder tileHeight;MTLRenderCommandEncoder dispatchThreadsPerTile:") {
	static const TileRow rows[] = {
		{ 1, 0, 0, 32 }, { 2, 0, 0, 32 }, { 3, 0, 0, 16 }, { 1, 40, 0, 16 }, { 1, 0, 16, 16 },
	};
	const int count = sizeof rows / sizeof *rows;
	for (int k = 0; k < 2 * count; k++) {
		id<MTLTexture> t[3] = { nil };
		MTLRenderPassDescriptor* p = tile_pass(dev, rows[k / 2], t);
		id<MTLCommandBuffer> cb = [mc_queue(dev) commandBuffer];
		id<MTLParallelRenderCommandEncoder> pe = k % 2 ? [cb parallelRenderCommandEncoderWithDescriptor:p] : nil;
		id<MTLRenderCommandEncoder> re = pe ? [pe renderCommandEncoder] : [cb renderCommandEncoderWithDescriptor:p];
		NSUInteger w = re.tileWidth, h = re.tileHeight;
		[re endEncoding]; [pe endEncoding];
		[detail appendFormat:@"%lux%lu ", (unsigned long)w, (unsigned long)h];
		MC_CHECK(w == rows[k / 2].want && h == w, @"pass %d: not %lu", k / 2, (unsigned long)rows[k / 2].want);
	}
	id<MTLRenderPipelineState> made[4] = { nil };
	for (int colours = 1; colours <= 3; colours++) {
		NSString* fields = colours == 1 ? @"float4 a [[color(0)]];" : colours == 2 ? @"float4 a [[color(0)]]; float4 b [[color(1)]];"
			: @"float4 a [[color(0)]]; float4 b [[color(1)]]; float4 c [[color(2)]];";
		NSError* err = nil;
		NSString* src = [NSString stringWithFormat:@"struct COLORS { %@ };\n%@", fields, TILE_SRC];
		src = [@"#include <metal_stdlib>\nusing namespace metal;\n" stringByAppendingString:src];
		id<MTLLibrary> lib = mc_lib(dev, src, &err);
		MC_NOTNIL(lib, err);
		MTLTileRenderPipelineDescriptor* d = [MTLTileRenderPipelineDescriptor new];
		d.tileFunction = [lib newFunctionWithName:@"at"];
		for (int i = 0; i < colours; i++) d.colorAttachments[i].pixelFormat = MTLPixelFormatRGBA32Float;
		d.threadgroupSizeMatchesTileSize = YES;
		made[colours] = [dev newRenderPipelineStateWithTileDescriptor:d options:MTLPipelineOptionNone reflection:nil error:&err];
		MC_NOTNIL(made[colours], err);
	}
	for (int k = 0; k < 2 * count; k++) {
		int row = k / 2;
		id<MTLTexture> t[3] = { nil };
		MTLRenderPassDescriptor* p = tile_pass(dev, rows[row], t);
		id<MTLCommandBuffer> cb = [mc_queue(dev) commandBuffer];
		id<MTLParallelRenderCommandEncoder> pe = k % 2 ? [cb parallelRenderCommandEncoderWithDescriptor:p] : nil;
		id<MTLRenderCommandEncoder> re = pe ? [pe renderCommandEncoder] : [cb renderCommandEncoderWithDescriptor:p];
		NSUInteger w = re.tileWidth, h = re.tileHeight;
		uint32_t size[2] = { (uint32_t)w, (uint32_t)h };
		[re setRenderPipelineState:made[rows[row].colours]];
		[re setTileBytes:size length:sizeof size atIndex:0];
		[re dispatchThreadsPerTile:MTLSizeMake(w, h, 1)];
		[re endEncoding]; [pe endEncoding];
		NSString* e = mc_run(cb);
		MC_CHECK(!e, @"pass %d: %@", row, e);
		float px[80 * 4];
		for (int y = 0; y < 48; y++) {
			[t[0] getBytes:px bytesPerRow:sizeof px fromRegion:MTLRegionMake2D(0, y, 80, 1) mipmapLevel:0];
			for (int x = 0; x < 80; x++) {
				const float want[4] = { 1000 + x, 2000 + y, 3000 + (int)(x / w), 4000 + (int)(y / h) };
				MC_CHECK(!memcmp(px + 4 * x, want, sizeof want), @"pass %d: (%d, %d) is %g %g %g %g", row, x, y,
				         px[4 * x], px[4 * x + 1], px[4 * x + 2], px[4 * x + 3]);
			}
		}
	}
	return MC_PASS;
}

// The same with 2 and 4 samples a pixel and one to three RGBA16Float colours. How much a tile holds then depends on the GPU, so
// the size is any of Metal's; it is the pass's own if the function runs with it and each thread is at the place it says.
static NSString* const TILE_SAMPLES_SRC = MC_MSL
	"kernel void at(imageblock<COLORS, imageblock_layout_implicit> img, ushort2 l [[thread_position_in_threadgroup]],\n"
	"  uint2 g [[threadgroup_position_in_grid]], constant uint2& size [[buffer(0)]]) {\n"
	"  COLORS v = img.read(l); uint2 p = g * size + uint2(l); v.a += half4(p.x, p.y, g.x, g.y);\n"
	"  img.write(v, l, ushort((1 << img.get_num_samples()) - 1)); }\n";

// A half that is no less than 1
static float tile_half(uint16_t v) {
	int e = v >> 10 & 31;
	return e < 15 || v >> 15 ? -1 : (1024 + (v & 1023)) / 1024.0f * (float)(1 << (e - 15));
}

MC_TEST(render, tile_size_samples, "MTLRenderCommandEncoder tileWidth;MTLRenderCommandEncoder tileHeight;MTLRenderCommandEncoder dispatchThreadsPerTile:") {
	for (int k = 0; k < 6; k++) {
		int colours = 1 + k % 3;
		NSUInteger samples = k < 3 ? 2 : 4;
		NSString* fields = colours == 1 ? @"half4 a [[color(0)]];" : colours == 2 ? @"half4 a [[color(0)]]; half4 b [[color(1)]];"
			: @"half4 a [[color(0)]]; half4 b [[color(1)]]; half4 c [[color(2)]];";
		NSError* err = nil;
		id<MTLLibrary> lib = mc_lib(dev, [NSString stringWithFormat:@"#include <metal_stdlib>\nusing namespace metal;\nstruct COLORS { %@ };\n%@", fields, TILE_SAMPLES_SRC], &err);
		MC_NOTNIL(lib, err);
		MTLTileRenderPipelineDescriptor* d = [MTLTileRenderPipelineDescriptor new];
		d.tileFunction = [lib newFunctionWithName:@"at"];
		d.rasterSampleCount = samples;
		d.threadgroupSizeMatchesTileSize = YES;
		id<MTLTexture> to = mc_tex(dev, MTLPixelFormatRGBA16Float, 64, 48, MTLTextureUsageRenderTarget | MTLTextureUsageShaderRead);
		MTLRenderPassDescriptor* p = [MTLRenderPassDescriptor renderPassDescriptor];
		for (int i = 0; i < colours; i++) {
			d.colorAttachments[i].pixelFormat = MTLPixelFormatRGBA16Float;
			MTLTextureDescriptor* md = [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:MTLPixelFormatRGBA16Float width:64 height:48 mipmapped:NO];
			md.textureType = MTLTextureType2DMultisample; md.sampleCount = samples; md.storageMode = MTLStorageModePrivate; md.usage = MTLTextureUsageRenderTarget;
			p.colorAttachments[i].texture = [dev newTextureWithDescriptor:md];
			p.colorAttachments[i].loadAction = MTLLoadActionClear;
			p.colorAttachments[i].clearColor = MTLClearColorMake(256, 512, 768, 1024);
			p.colorAttachments[i].storeAction = i ? MTLStoreActionStore : MTLStoreActionMultisampleResolve;
			p.colorAttachments[i].resolveTexture = i ? nil : to;
		}
		id<MTLRenderPipelineState> made = [dev newRenderPipelineStateWithTileDescriptor:d options:MTLPipelineOptionNone reflection:nil error:&err];
		MC_NOTNIL(made, err);
		id<MTLCommandBuffer> cb = [mc_queue(dev) commandBuffer];
		id<MTLRenderCommandEncoder> re = [cb renderCommandEncoderWithDescriptor:p];
		NSUInteger w = re.tileWidth, h = re.tileHeight;
		uint32_t size[2] = { (uint32_t)w, (uint32_t)h };
		BOOL known = (w == 32 && (h == 32 || h == 16)) || (w == 16 && h == 16);
		if (known) {
			[re setRenderPipelineState:made];
			[re setTileBytes:size length:sizeof size atIndex:0];
			[re dispatchThreadsPerTile:MTLSizeMake(w, h, 1)];
		}
		[re endEncoding];
		[detail appendFormat:@"%lux%lu ", (unsigned long)w, (unsigned long)h];
		MC_CHECK(known && w * h * samples <= 2048, @"%d colours, %lu samples: no tile size", colours, (unsigned long)samples);
		NSString* e = mc_run(cb);
		MC_CHECK(!e, @"%d colours, %lu samples: %@", colours, (unsigned long)samples, e);
		uint16_t px[64 * 4];
		for (int y = 0; y < 48; y++) {
			[to getBytes:px bytesPerRow:sizeof px fromRegion:MTLRegionMake2D(0, y, 64, 1) mipmapLevel:0];
			for (int x = 0; x < 64; x++) {
				const float want[4] = { 256 + x, 512 + y, 768 + (int)(x / w), 1024 + (int)(y / h) };
				for (int i = 0; i < 4; i++)
					MC_CHECK(tile_half(px[4 * x + i]) == want[i], @"%d colours, %lu samples: (%d, %d) channel %d is %g", colours,
					         (unsigned long)samples, x, y, i, tile_half(px[4 * x + i]));
			}
		}
	}
	return MC_PASS;
}

// The threadgroup memory of a pass's tiles, which is one memory over all encoders of a parallel encoder. The first one keeps
// a number for each pixel there and adds it to the colour. The second one only sets a length, or adds the number again: this
// stack does not carry the memory from the one to the other, so the command buffer has to fail and name the argument. It
// must never complete with another colour.
static NSString* const TILE_KEEP = MC_MSL
	"struct COLORS { float4 a [[color(0)]]; };\n"
	"kernel void keep(imageblock<COLORS, imageblock_layout_implicit> img, ushort2 l [[thread_position_in_threadgroup]],\n"
	"  constant uint& w [[buffer(0)]], threadgroup float* m [[threadgroup(0)]]) { m[l.y * w + l.x] = img.read(l).a.x + 1; }\n"
	"kernel void add(imageblock<COLORS, imageblock_layout_implicit> img, ushort2 l [[thread_position_in_threadgroup]],\n"
	"  constant uint& w [[buffer(0)]], threadgroup float* m [[threadgroup(0)]]) {\n"
	"  COLORS v = img.read(l); v.a.y += m[l.y * w + l.x]; img.write(v, l); }\n";

MC_TEST(render, tile_memory_parallel, "MTLRenderCommandEncoder setThreadgroupMemoryLength:offset:atIndex:;"
        "MTLRenderPassDescriptor threadgroupMemoryLength;MTLParallelRenderCommandEncoder renderCommandEncoder") {
	NSError* err = nil;
	id<MTLLibrary> lib = mc_lib(dev, TILE_KEEP, &err);
	MC_NOTNIL(lib, err);
	id<MTLRenderPipelineState> made[2];
	for (int k = 0; k < 2; k++) {
		MTLTileRenderPipelineDescriptor* d = [MTLTileRenderPipelineDescriptor new];
		d.tileFunction = [lib newFunctionWithName:k ? @"add" : @"keep"];
		d.colorAttachments[0].pixelFormat = MTLPixelFormatRGBA32Float;
		d.threadgroupSizeMatchesTileSize = YES;
		made[k] = [dev newRenderPipelineStateWithTileDescriptor:d options:MTLPipelineOptionNone reflection:nil error:&err];
		MC_NOTNIL(made[k], err);
	}
	for (int uses = 0; uses < 2; uses++) {
		id<MTLTexture> t = mc_tex(dev, MTLPixelFormatRGBA32Float, 64, 64, MTLTextureUsageRenderTarget | MTLTextureUsageShaderRead);
		MTLRenderPassDescriptor* p = [MTLRenderPassDescriptor renderPassDescriptor];
		p.colorAttachments[0].texture = t;
		p.colorAttachments[0].loadAction = MTLLoadActionClear;
		p.colorAttachments[0].clearColor = MTLClearColorMake(1000, 2000, 3000, 4000);
		p.colorAttachments[0].storeAction = MTLStoreActionStore;
		p.threadgroupMemoryLength = 4096;
		id<MTLCommandBuffer> cb = [mc_queue(dev) commandBuffer];
		id<MTLParallelRenderCommandEncoder> pe = [cb parallelRenderCommandEncoderWithDescriptor:p];
		id<MTLRenderCommandEncoder> re[2] = { [pe renderCommandEncoder], [pe renderCommandEncoder] };
		for (int half = 0; half < 2; half++) {
			uint32_t w = (uint32_t)re[half].tileWidth, h = (uint32_t)re[half].tileHeight;
			MC_CHECK(w * h * 4 <= 4096, @"tiles of %ux%u", w, h);
			[re[half] setThreadgroupMemoryLength:4096 offset:0 atIndex:0];
			for (int k = half; k < 2 && (!half || uses); k++) {
				[re[half] setRenderPipelineState:made[k]];
				[re[half] setTileBytes:&w length:sizeof w atIndex:0];
				[re[half] dispatchThreadsPerTile:MTLSizeMake(w, h, 1)];
			}
			[re[half] endEncoding];
		}
		[pe endEncoding];
		NSString* e = mc_run(cb);
		if (uses && e) {
			MC_CHECK([e containsString:@"a threadgroup argument has no memory"], @"%@", e);
			[detail appendString:@"a second encoder that reads the memory is refused by name"];
			continue;
		}
		MC_CHECK(!e, @"%s: %@", uses ? "read again" : "only set again", e);
		float px[64 * 4];
		const float want[4] = { 1000, 3001 + 1001 * uses, 3000, 4000 };
		for (int y = 0; y < 64; y++) {
			[t getBytes:px bytesPerRow:sizeof px fromRegion:MTLRegionMake2D(0, y, 64, 1) mipmapLevel:0];
			for (int x = 0; x < 64; x++)
				MC_CHECK(!memcmp(px + 4 * x, want, sizeof want), @"%s: (%d, %d) is %g %g %g %g", uses ? "read again" : "only set again",
				         x, y, px[4 * x], px[4 * x + 1], px[4 * x + 2], px[4 * x + 3]);
		}
	}
	return MC_PASS;
}

// an app that ignores the error and draws with the nil state: its command buffer may fail or the app may end, but Metal goes
// on for every other app (the test after this one runs in a new process and needs it)
MC_TEST(render, draw_with_nil_pipeline, "MTLRenderCommandEncoder setRenderPipelineState:") {
	id<MTLRenderPipelineState> none = nil;
	id<MTLCommandBuffer> cb = [mc_queue(dev) commandBuffer];
	id<MTLRenderCommandEncoder> re = [cb renderCommandEncoderWithDescriptor:pass(rt(dev), MTLClearColorMake(0, 0, 0, 1))];
	[re setRenderPipelineState:none];
	[re drawPrimitives:MTLPrimitiveTypeTriangleStrip vertexStart:0 vertexCount:4];
	[re endEncoding];
	NSString* e = mc_run(cb);
	MC_CHECK(e, @"a command buffer that draws with no pipeline completed");
	return MC_PASS;
}

// MTLCOV_STEADY=<s>: a frame every 16 ms for so long, each of its own colour and read back, while another process does what
// it must not be hurt by (tools/nildraw.m). Any failed or wrong frame fails the test; it says each gap
// over 200 ms, and the longest.
MC_TEST(render, steady_frames, "MTLCommandBuffer waitUntilCompleted") {
	const char* secs = getenv("MTLCOV_STEADY");
	if (!secs) MC_SKIPF(@"MTLCOV_STEADY is not set");
	NSError* err = nil;
	id<MTLRenderPipelineState> p = mc_rps(dev, SRC, @"vquad", @"color", MTLPixelFormatRGBA8Unorm, &err);
	MC_NOTNIL(p, err);
	id<MTLTexture> t = rt(dev);
	double t0 = CFAbsoluteTimeGetCurrent(), last = t0, gap = 0, at = 0;
	int n = 0, bad = 0;
	NSString* first = nil;
	for (; last - t0 < atof(secs); n++) @autoreleasepool {
		if (n == 30) { printf("MTLCOV STEADY drawing at %.3f\n", last + kCFAbsoluteTimeIntervalSince1970); fflush(stdout); }
		int g = n % 250 + 1;
		float c[4] = { 0, g / 255.0f, 0, 1 };
		id<MTLCommandBuffer> cb = [mc_queue(dev) commandBuffer];
		id<MTLRenderCommandEncoder> re = [cb renderCommandEncoderWithDescriptor:pass(t, MTLClearColorMake(1, 0, 0, 1))];
		[re setRenderPipelineState:p];
		[re setVertexBytes:c length:16 atIndex:0];
		[re drawPrimitives:MTLPrimitiveTypeTriangleStrip vertexStart:0 vertexCount:4];
		[re endEncoding];
		NSString* e = mc_run(cb);
		if (!e && mc_count_wrong_rgba8(t, RGBA(0, g, 0, 255), 0)) e = @"wrong pixels";
		double now = CFAbsoluteTimeGetCurrent();
		if (now - last > gap) { gap = now - last; at = last; }
		if (now - last > 0.2) printf("MTLCOV STEADY gap %.0f ms from %.3f\n", (now - last) * 1000, last + kCFAbsoluteTimeIntervalSince1970);
		last = now;
		if (e) {
			if (!bad++) first = [NSString stringWithFormat:@"frame %d at %.3f: %@", n, now + kCFAbsoluteTimeIntervalSince1970, e];
			if (bad > 20) break;
		}
		usleep(16000);
	}
	printf("MTLCOV STEADY %d frames, %d bad, longest gap %.0f ms at %.3f\n", n, bad, gap * 1000, at + kCFAbsoluteTimeIntervalSince1970);
	fflush(stdout);
	MC_CHECK(!bad, @"%d of %d frames, first %@", bad, n, first);
	return MC_PASS;
}

// two views draw everything twice: added up, twice the colour. (A program that reads [[amplification_id]] needs Apple's
// compiler; the native suite has those: modern_amplification_*.)
// The simulator's device answers NO to supportsVertexAmplificationCount:2, as Apple's, and Metal ends an app that makes a
// pipeline for 2; one that sets 2 on another pipeline gets 2.
MC_TEST(render, vertex_amplification, "MTLRenderCommandEncoder setVertexAmplificationCount:viewMappings:") {
	NSError* err = nil;
	id<MTLLibrary> lib = mc_lib(dev, SRC, &err);
	MC_NOTNIL(lib, err);
	MTLRenderPipelineDescriptor* d = [MTLRenderPipelineDescriptor new];
	d.vertexFunction = [lib newFunctionWithName:@"vquad"];
	d.fragmentFunction = [lib newFunctionWithName:@"color"];
	MTLRenderPipelineColorAttachmentDescriptor* a = d.colorAttachments[0];
	a.pixelFormat = MTLPixelFormatRGBA8Unorm;
	a.blendingEnabled = YES;
	a.sourceRGBBlendFactor = a.destinationRGBBlendFactor = MTLBlendFactorOne;
	a.sourceAlphaBlendFactor = a.destinationAlphaBlendFactor = MTLBlendFactorOne;
	id<MTLRenderPipelineState> p = [dev newRenderPipelineStateWithDescriptor:d error:&err];
	MC_NOTNIL(p, err);
	MTLVertexAmplificationViewMapping none[2] = { { 0, 0 }, { 0, 0 } };
	for (int k = 0; k < 4; k++) {	// 1 view, 2, 2 with mappings, and 2 then back to 1
		float c[4] = { 0.2, 0.4, 0, 0.2 };
		id<MTLTexture> t = rt(dev);
		id<MTLCommandBuffer> cb = [mc_queue(dev) commandBuffer];
		id<MTLRenderCommandEncoder> re = [cb renderCommandEncoderWithDescriptor:pass(t, MTLClearColorMake(0, 0, 0, 0))];
		[re setRenderPipelineState:p];
		[re setVertexBytes:c length:16 atIndex:0];
		if (k) [re setVertexAmplificationCount:2 viewMappings:k == 2 ? none : NULL];
		if (k == 3) [re setVertexAmplificationCount:1 viewMappings:NULL];
		[re drawPrimitives:MTLPrimitiveTypeTriangleStrip vertexStart:0 vertexCount:4];
		[re endEncoding];
		NSString* e = mc_run(cb);
		MC_CHECK(!e, @"pass %d: %@", k, e);
		int n = k == 1 || k == 2 ? 2 : 1;
		NSUInteger w = mc_count_wrong_rgba8(t, RGBA(51 * n, 102 * n, 0, 51 * n), 1);
		MC_CHECK(w == 0, @"pass %d: %lu texels wrong for %d views", k, (unsigned long)w, n);
	}
	return MC_PASS;
}

// Apple GPUs amplify at most 2 views: a third fails the command buffer, where the draws after it went on with the count
// set before
MC_TEST(render, refused_vertex_amplification, "MTLRenderCommandEncoder setVertexAmplificationCount:viewMappings:") {
	NSError* err = nil;
	id<MTLRenderPipelineState> p = mc_rps(dev, SRC, @"vquad", @"color", MTLPixelFormatRGBA8Unorm, &err);
	MC_NOTNIL(p, err);
	float c[4] = { 0, 1, 0, 1 };
	id<MTLCommandBuffer> cb = [mc_queue(dev) commandBuffer];
	id<MTLRenderCommandEncoder> re = [cb renderCommandEncoderWithDescriptor:pass(rt(dev), MTLClearColorMake(0, 0, 0, 1))];
	[re setRenderPipelineState:p];
	[re setVertexBytes:c length:16 atIndex:0];
	[re setVertexAmplificationCount:3 viewMappings:NULL];
	[re drawPrimitives:MTLPrimitiveTypeTriangleStrip vertexStart:0 vertexCount:4];
	[re endEncoding];
	MC_CHECK(mc_run(cb), @"a command buffer with 3 views completed");
	return MC_PASS;
}
