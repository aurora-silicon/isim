// x86Sim MetalCoverage: draws and dispatches without a pipeline state, what an app does that ignores a refused
// pipeline's error. On a device they end the app. Here each fails its command buffer, of which nothing runs, and nothing
// else: the next one draws. metalhostd, which every app shares, must live on (it aborted: "Attempting to draw with nil
// pipeline state"); an app cannot see that, launchd starts another one: compare its pid before and after.
#import "mtlcov.h"

static NSString* const SRC = MC_MSL
	"vertex float4 vquad(uint v [[vertex_id]]) { return float4((v & 1) ? 1.0 : -1.0, (v & 2) ? 1.0 : -1.0, 0.5, 1); }\n"
	"fragment float4 red() { return float4(1, 0, 0, 1); }\n"
	"kernel void one(device uint* p [[buffer(0)]], uint i [[thread_position_in_grid]]) { p[i] = 1; }\n";
static const uint32_t RED = 0xff0000ff;

enum { NEVER_SET, SET_NIL, NIL_AFTER_ONE, NIL_MESH, NIL_TILE };

static MTLRenderPassDescriptor* blue(id<MTLTexture> t) {
	MTLRenderPassDescriptor* p = [MTLRenderPassDescriptor renderPassDescriptor];
	p.colorAttachments[0].texture = t;
	p.colorAttachments[0].loadAction = MTLLoadActionClear;
	p.colorAttachments[0].clearColor = MTLClearColorMake(0, 0, 1, 1);
	p.colorAttachments[0].storeAction = MTLStoreActionStore;
	return p;
}

static MCStatus render(id<MTLDevice> dev, NSMutableString* detail, int how, BOOL parallel) {
	NSError* err = nil;
	id<MTLRenderPipelineState> p = mc_rps(dev, SRC, @"vquad", @"red", MTLPixelFormatRGBA8Unorm, &err), none = nil;
	MC_NOTNIL(p, err);
	for (int good = 0; good < 2; good++) {
		id<MTLTexture> t = mc_tex(dev, MTLPixelFormatRGBA8Unorm, 64, 64, MTLTextureUsageRenderTarget | MTLTextureUsageShaderRead);
		id<MTLCommandBuffer> cb = [mc_queue(dev) commandBuffer];
		id<MTLParallelRenderCommandEncoder> pe = parallel ? [cb parallelRenderCommandEncoderWithDescriptor:blue(t)] : nil;
		id<MTLRenderCommandEncoder> re = parallel ? [pe renderCommandEncoder] : [cb renderCommandEncoderWithDescriptor:blue(t)];
		if (good || how == NIL_AFTER_ONE) [re setRenderPipelineState:p];
		if (how == NIL_AFTER_ONE) {
			[re setScissorRect:(MTLScissorRect){ 0, 0, 32, 64 }];
			[re drawPrimitives:MTLPrimitiveTypeTriangleStrip vertexStart:0 vertexCount:4];
			[re setScissorRect:(MTLScissorRect){ 0, 0, 64, 64 }];
		}
		if (!good && how != NEVER_SET) [re setRenderPipelineState:none];
		MTLSize one = MTLSizeMake(1, 1, 1);
		if (!good && how == NIL_MESH) [re drawMeshThreadgroups:one threadsPerObjectThreadgroup:one threadsPerMeshThreadgroup:one];
		else if (!good && how == NIL_TILE) [re dispatchThreadsPerTile:MTLSizeMake(re.tileWidth, re.tileHeight, 1)];
		else [re drawPrimitives:MTLPrimitiveTypeTriangleStrip vertexStart:0 vertexCount:4 instanceCount:1];
		[re endEncoding]; [pe endEncoding];
		NSString* e = mc_run(cb);
		if (good) {
			MC_CHECK(!e, @"the draw after it: %@", e);
			MC_CHECK(mc_count_wrong_rgba8(t, RED, 0) == 0, @"the draw after it: %08x", mc_texel_rgba8(t, 60, 5));
		} else {
			[detail appendFormat:@"%@ ", e ?: @"no error"];
			MC_CHECK(cb.status == MTLCommandBufferStatusError, @"the draw without a pipeline completed");
			MC_CHECK(mc_texel_rgba8(t, 60, 5) != RED, @"the draw without a pipeline drew");
		}
	}
	return MC_PASS;
}

static MCStatus compute(id<MTLDevice> dev, NSMutableString* detail, int how) {
	NSError* err = nil;
	id<MTLComputePipelineState> p = mc_cps(dev, SRC, @"one", &err), none = nil;
	MC_NOTNIL(p, err);
	for (int good = 0; good < 2; good++) {
		id<MTLBuffer> b = mc_buf(dev, 64);
		id<MTLCommandBuffer> cb = [mc_queue(dev) commandBuffer];
		id<MTLComputeCommandEncoder> ce = how == SET_NIL ? [cb computeCommandEncoderWithDispatchType:MTLDispatchTypeConcurrent] : [cb computeCommandEncoder];
		if (good || how == NIL_AFTER_ONE) [ce setComputePipelineState:p];
		if (!good && how != NEVER_SET) [ce setComputePipelineState:none];
		[ce setBuffer:b offset:0 atIndex:0];
		[ce dispatchThreadgroups:MTLSizeMake(1, 1, 1) threadsPerThreadgroup:MTLSizeMake(16, 1, 1)];
		[ce endEncoding];
		NSString* e = mc_run(cb);
		uint32_t got = ((uint32_t*)b.contents)[15];
		if (good) MC_CHECK(!e && got == 1, @"the dispatch after it: %@, %u", e, got);
		else {
			[detail appendFormat:@"%@ ", e ?: @"no error"];
			MC_CHECK(cb.status == MTLCommandBufferStatusError && got == 0, @"the dispatch without a pipeline: status %ld, %u", (long)cb.status, got);
		}
	}
	return MC_PASS;
}

MC_TEST(unbound, render_never_set, "MTLRenderCommandEncoder drawPrimitives:vertexStart:vertexCount:instanceCount:") { return render(dev, detail, NEVER_SET, NO); }
MC_TEST(unbound, render_nil, "MTLRenderCommandEncoder setRenderPipelineState:") { return render(dev, detail, SET_NIL, NO); }
MC_TEST(unbound, render_nil_after_one, "MTLRenderCommandEncoder setRenderPipelineState:") { return render(dev, detail, NIL_AFTER_ONE, NO); }
MC_TEST(unbound, render_nil_parallel, "MTLParallelRenderCommandEncoder renderCommandEncoder") { return render(dev, detail, SET_NIL, YES); }
MC_TEST(unbound, mesh_nil, "MTLRenderCommandEncoder drawMeshThreadgroups:threadsPerObjectThreadgroup:threadsPerMeshThreadgroup:") { return render(dev, detail, NIL_MESH, NO); }
MC_TEST(unbound, tile_nil, "MTLRenderCommandEncoder dispatchThreadsPerTile:") { return render(dev, detail, NIL_TILE, NO); }
MC_TEST(unbound, compute_never_set, "MTLComputeCommandEncoder dispatchThreadgroups:threadsPerThreadgroup:") { return compute(dev, detail, NEVER_SET); }
MC_TEST(unbound, compute_nil, "MTLComputeCommandEncoder setComputePipelineState:") { return compute(dev, detail, SET_NIL); }
MC_TEST(unbound, compute_nil_after_one, "MTLComputeCommandEncoder setComputePipelineState:") { return compute(dev, detail, NIL_AFTER_ONE); }

// A mesh draw or a tile dispatch with its pipeline runs; with nil set after that pipeline it fails the command buffer, and
// the pipeline from before does not draw. Patch draws: test_nil_pipeline.py (Metal stops an app that makes a tessellated
// pipeline here: its device's maxTessellationFactor is 0).
static NSString* const AFTER = MC_MSL
	"struct V { float4 p [[position]]; };\nusing M = mesh<V, void, 3, 1, topology::triangle>;\n"
	"static float4 at(uint i) { return float4(i == 1 ? 3.0 : -1.0, i == 2 ? 3.0 : -1.0, 0.5, 1); }\n"
	"[[mesh]] void m(M o, uint t [[thread_index_in_threadgroup]]) {\n"
	"  if (t == 0) o.set_primitive_count(1);\n  if (t < 3) { V v; v.p = at(t); o.set_vertex(t, v); o.set_index(t, t); } }\n"
	"fragment float4 red() { return float4(1, 0, 0, 1); }\n"
	"struct I { float4 c [[color(0)]]; };\n"
	"kernel void k(imageblock<I, imageblock_layout_implicit> b, ushort2 q [[thread_position_in_threadgroup]]) {\n"
	"  I v = b.read(q); v.c = float4(1, 0, 0, 1); b.write(v, q); }\n";
enum { MESH, TILE };

static MCStatus nil_after(id<MTLDevice> dev, NSMutableString* detail, int what) {
	NSError* err = nil;
	id<MTLLibrary> lib = mc_lib(dev, AFTER, &err);
	MC_NOTNIL(lib, err);
	id<MTLRenderPipelineState> p = nil, none = nil;
	if (what == MESH) {
		MTLMeshRenderPipelineDescriptor* d = [MTLMeshRenderPipelineDescriptor new];
		d.meshFunction = [lib newFunctionWithName:@"m"];
		d.fragmentFunction = [lib newFunctionWithName:@"red"];
		d.colorAttachments[0].pixelFormat = MTLPixelFormatRGBA8Unorm;
		p = [dev newRenderPipelineStateWithMeshDescriptor:d options:MTLPipelineOptionNone reflection:nil error:&err];
	} else {
		MTLTileRenderPipelineDescriptor* d = [MTLTileRenderPipelineDescriptor new];
		d.tileFunction = [lib newFunctionWithName:@"k"];
		d.threadgroupSizeMatchesTileSize = YES;
		d.colorAttachments[0].pixelFormat = MTLPixelFormatRGBA8Unorm;
		p = [dev newRenderPipelineStateWithTileDescriptor:d options:MTLPipelineOptionNone reflection:nil error:&err];
		if (!p) MC_SKIPF(@"no tile pipeline here: %@", err.localizedDescription);
	}
	MC_NOTNIL(p, err);
	MTLSize one = MTLSizeMake(1, 1, 1);
	for (int nil_set = 0; nil_set < 2; nil_set++) {
		id<MTLTexture> t = mc_tex(dev, MTLPixelFormatRGBA8Unorm, 64, 64, MTLTextureUsageRenderTarget | MTLTextureUsageShaderRead);
		id<MTLCommandBuffer> cb = [mc_queue(dev) commandBuffer];
		id<MTLRenderCommandEncoder> re = [cb renderCommandEncoderWithDescriptor:blue(t)];
		[re setRenderPipelineState:p];
		if (nil_set) [re setRenderPipelineState:none];
		if (what == MESH) [re drawMeshThreadgroups:one threadsPerObjectThreadgroup:one threadsPerMeshThreadgroup:MTLSizeMake(3, 1, 1)];
		else [re dispatchThreadsPerTile:MTLSizeMake(re.tileWidth, re.tileHeight, 1)];
		[re endEncoding];
		NSString* e = mc_run(cb);
		if (nil_set) {
			[detail appendFormat:@"%@", e ?: @"no error"];
			MC_CHECK(cb.status == MTLCommandBufferStatusError, @"the draw after nil completed: %08x", mc_texel_rgba8(t, 60, 5));
			MC_CHECK(mc_texel_rgba8(t, 60, 5) != RED, @"the draw after nil drew with the pipeline before it");
		} else MC_CHECK(!e && mc_count_wrong_rgba8(t, RED, 0) == 0, @"with its pipeline: %@ %08x", e, mc_texel_rgba8(t, 60, 5));
	}
	return MC_PASS;
}
MC_TEST(unbound, mesh_nil_after_one, "MTLRenderCommandEncoder drawMeshThreadgroups:threadsPerObjectThreadgroup:threadsPerMeshThreadgroup:") { return nil_after(dev, detail, MESH); }
MC_TEST(unbound, tile_nil_after_one, "MTLRenderCommandEncoder dispatchThreadsPerTile:") { return nil_after(dev, detail, TILE); }

// nil, then a pipeline: the encoder goes on with it, and the command buffer completes. A nil that no draw follows is
// nothing either, and keeps the draw before it.
MC_TEST(unbound, render_nil_then_valid, "MTLRenderCommandEncoder setRenderPipelineState:") {
	NSError* err = nil;
	id<MTLRenderPipelineState> p = mc_rps(dev, SRC, @"vquad", @"red", MTLPixelFormatRGBA8Unorm, &err), none = nil;
	MC_NOTNIL(p, err);
	id<MTLTexture> t = mc_tex(dev, MTLPixelFormatRGBA8Unorm, 64, 64, MTLTextureUsageRenderTarget | MTLTextureUsageShaderRead);
	id<MTLCommandBuffer> cb = [mc_queue(dev) commandBuffer];
	id<MTLRenderCommandEncoder> re = [cb renderCommandEncoderWithDescriptor:blue(t)];
	for (int i = 0; i < 2; i++) {
		[re setRenderPipelineState:none];
		[re setRenderPipelineState:p];
		[re setScissorRect:(MTLScissorRect){ i * 32, 0, 32, 64 }];
		[re drawPrimitives:MTLPrimitiveTypeTriangleStrip vertexStart:0 vertexCount:4];
	}
	[re setRenderPipelineState:none];
	[re endEncoding];
	NSString* e = mc_run(cb);
	MC_CHECK(!e && mc_count_wrong_rgba8(t, RED, 0) == 0, @"%@ left %08x right %08x", e, mc_texel_rgba8(t, 5, 5), mc_texel_rgba8(t, 60, 5));
	return MC_PASS;
}
MC_TEST(unbound, compute_nil_then_valid, "MTLComputeCommandEncoder setComputePipelineState:") {
	NSError* err = nil;
	id<MTLComputePipelineState> p = mc_cps(dev, SRC, @"one", &err), none = nil;
	MC_NOTNIL(p, err);
	id<MTLBuffer> b = mc_buf(dev, 512);
	id<MTLCommandBuffer> cb = [mc_queue(dev) commandBuffer];
	id<MTLComputeCommandEncoder> ce = [cb computeCommandEncoder];
	for (int i = 0; i < 2; i++) {
		[ce setComputePipelineState:none];
		[ce setComputePipelineState:p];
		[ce setBuffer:b offset:256 * i atIndex:0];
		[ce dispatchThreads:MTLSizeMake(16, 1, 1) threadsPerThreadgroup:MTLSizeMake(16, 1, 1)];
	}
	[ce setComputePipelineState:none];
	[ce endEncoding];
	NSString* e = mc_run(cb);
	const uint32_t* v = b.contents;
	MC_CHECK(!e && v[15] == 1 && v[79] == 1, @"%@ %u %u", e, v[15], v[79]);
	return MC_PASS;
}

// Other state set to nil, one command buffer each: it completes and draws (Apple's
// deserializer raises on a nil depth stencil state: vkmtl.m vk_nil_set).
MC_TEST(unbound, other_nils, "MTLRenderCommandEncoder setDepthStencilState:;MTLRenderCommandEncoder setFragmentTexture:atIndex:;"
        "MTLRenderCommandEncoder setFragmentSamplerState:atIndex:") {
	NSError* err = nil;
	id<MTLRenderPipelineState> p = mc_rps(dev, SRC, @"vquad", @"red", MTLPixelFormatRGBA8Unorm, &err);
	MC_NOTNIL(p, err);
	id<MTLDepthStencilState> dss = nil; id<MTLSamplerState> smp = nil; id<MTLTexture> tex = nil; id<MTLBuffer> buf = nil;
	for (int i = 0; i < 5; i++) {
		id<MTLTexture> t = mc_tex(dev, MTLPixelFormatRGBA8Unorm, 64, 64, MTLTextureUsageRenderTarget | MTLTextureUsageShaderRead);
		id<MTLCommandBuffer> cb = [mc_queue(dev) commandBuffer];
		id<MTLRenderCommandEncoder> re = [cb renderCommandEncoderWithDescriptor:blue(t)];
		[re setRenderPipelineState:p];
		if (i == 0) [re setDepthStencilState:dss];
		if (i == 1) [re setFragmentSamplerState:smp atIndex:0];
		if (i == 2) [re setFragmentTexture:tex atIndex:0];
		if (i == 3) [re setFragmentBuffer:buf offset:0 atIndex:0];
		[re drawPrimitives:MTLPrimitiveTypeTriangleStrip vertexStart:0 vertexCount:4];
		[re endEncoding];
		NSString* e = mc_run(cb);
		MC_CHECK(!e && mc_count_wrong_rgba8(t, RED, 0) == 0, @"%d: %@ %08x", i, e, mc_texel_rgba8(t, 5, 5));
	}
	return MC_PASS;
}
