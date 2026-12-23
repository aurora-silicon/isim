// x86Sim: mtlprobe -- Metal stand-in test client, run inside the simulator as a launchd job
// (com.x86sim.mtlprobe=tests/metal/mtlprobe). Goes through the real path: sim Metal.framework ->
// MTLSimDriver -> XPC "com.apple.metal.simulator.mtlprobe" -> metalhostd (Apple's MTLSimImplementation over
// VKMTLDevice) -> mtlvk (Vulkan). Prints one line per check and a summary.
// mtlprobe features [<check>...]: the live half of tests/metal/coverage/apicov-features.txt (features_main).
// mtlprobe features respond [respond-debug]: libsimshim's truthful respondsToSelector: (feat_respond).
// A check that asks for a refusal, or takes one by design, first prints "EXPECT-REFUSAL <native|plain|any> <feature>
// <text>", <text> a literal part of the refusal line it may cause (metalhostd's or mtlvk's): boot-run passes those in
// the probe phase and fails any other refusal there.
#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#import <objc/runtime.h>
#import <objc/message.h>
#import <IOSurface/IOSurfaceRef.h>
#import <spawn.h>
#import <sys/wait.h>
#include "shaders/probe_metallib.h"
#include "shaders/probe_source.h"
#include "simshim_userapp.h"
#include "simshim_features.h"
#include "simshim_respond.h"
#include "vkmtl_proto.h"
#include <dlfcn.h>
#include <mach-o/dyld.h>
#include <dlfcn.h>

static int fails, passes;
#define CHECK(cond, ...) do { if (cond) { passes++; printf("PASS "); } else { fails++; printf("FAIL "); } printf(__VA_ARGS__); printf("\n"); fflush(stdout); } while (0)

static double now(void) { return [NSDate timeIntervalSinceReferenceDate]; }


static id<MTLComputePipelineState> pipeline(id<MTLDevice> dev, id<MTLLibrary> lib, NSString* name, MTLFunctionConstantValues* cv) {
	NSError* err = nil;
	id<MTLFunction> f = cv ? [lib newFunctionWithName:name constantValues:cv error:&err] : [lib newFunctionWithName:name];
	if (!f) { printf("INFO function %s: %s\n", name.UTF8String, err ? err.description.UTF8String : "nil"); return nil; }
	double t0 = now();
	id<MTLComputePipelineState> p = [dev newComputePipelineStateWithFunction:f error:&err];
	if (!p) { printf("INFO pipeline %s: %s\n", name.UTF8String, err ? err.description.UTF8String : "nil"); return nil; }
	printf("INFO pipeline %s: threadExecutionWidth=%lu maxTotalThreadsPerThreadgroup=%lu staticThreadgroupMemoryLength=%lu (%.0f ms)\n", name.UTF8String,
		(unsigned long)p.threadExecutionWidth, (unsigned long)p.maxTotalThreadsPerThreadgroup, (unsigned long)p.staticThreadgroupMemoryLength,
		(now() - t0) * 1000);
	return p;
}

static void compute_tests(id<MTLDevice> dev, id<MTLCommandQueue> q) {
	NSError* err = nil;
	dispatch_data_t dd = dispatch_data_create(probe_metallib, probe_metallib_len, NULL, DISPATCH_DATA_DESTRUCTOR_DEFAULT);
	double t0 = now();
	id<MTLLibrary> lib = [dev newLibraryWithData:dd error:&err];
	CHECK(lib != nil, "newLibraryWithData (probe.metallib, %u bytes, iOS-simulator AIR): %s (%.0f ms)", probe_metallib_len,
		lib ? [lib.functionNames componentsJoinedByString:@","].UTF8String : err.description.UTF8String, (now() - t0) * 1000);
	if (!lib) return;
	const int N = 4096;

	// vector add
	id<MTLComputePipelineState> pv = pipeline(dev, lib, @"vadd", nil);
	CHECK(pv && pv.threadExecutionWidth > 0 && pv.maxTotalThreadsPerThreadgroup >= 256, "compute pipeline vadd (width %lu, max %lu)",
		(unsigned long)pv.threadExecutionWidth, (unsigned long)pv.maxTotalThreadsPerThreadgroup);
	id<MTLBuffer> a = [dev newBufferWithLength:N * 4 options:MTLResourceStorageModeShared];
	id<MTLBuffer> b = [dev newBufferWithLength:N * 4 options:MTLResourceStorageModeShared];
	id<MTLBuffer> c = [dev newBufferWithLength:N * 4 options:MTLResourceStorageModeShared];
	float *fa = a.contents, *fb = b.contents, *fc = c.contents;
	for (int i = 0; i < N; i++) { fa[i] = i * 0.5f; fb[i] = 1000.0f - i; fc[i] = -1; }
	if (pv) {
		id<MTLCommandBuffer> cb = [q commandBuffer];
		id<MTLComputeCommandEncoder> ce = [cb computeCommandEncoder];
		[ce setComputePipelineState:pv];
		[ce setBuffer:a offset:0 atIndex:0];
		[ce setBuffer:b offset:0 atIndex:1];
		[ce setBuffer:c offset:0 atIndex:2];
		[ce dispatchThreads:MTLSizeMake(N, 1, 1) threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];
		[ce endEncoding];
		t0 = now();
		[cb commit];
		[cb waitUntilCompleted];
		int bad = 0;
		for (int i = 0; i < N; i++) if (fc[i] != fa[i] + fb[i]) bad++;
		CHECK(cb.status == MTLCommandBufferStatusCompleted && bad == 0, "vadd float x%d: %d wrong, c[3]=%g (status %lu, %.1f ms)", N, bad, fc[3],
			(unsigned long)cb.status, (now() - t0) * 1000);
	}

	// setBytes
	id<MTLComputePipelineState> ps = pipeline(dev, lib, @"saxpy_bytes", nil);
	if (ps) {
		struct { float scale, bias; uint32_t count; } prm = { 3.0f, -2.0f, N - 5 };
		for (int i = 0; i < N; i++) fc[i] = -7;
		id<MTLCommandBuffer> cb = [q commandBuffer];
		id<MTLComputeCommandEncoder> ce = [cb computeCommandEncoder];
		[ce setComputePipelineState:ps];
		[ce setBuffer:a offset:0 atIndex:0];
		[ce setBuffer:c offset:0 atIndex:1];
		[ce setBytes:&prm length:sizeof(prm) atIndex:2];
		[ce dispatchThreadgroups:MTLSizeMake(N / 128, 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
		[ce endEncoding];
		[cb commit];
		[cb waitUntilCompleted];
		int bad = 0;
		for (int i = 0; i < N; i++) if (fc[i] != (i < N - 5 ? 3.0f * fa[i] - 2.0f : -7.0f)) bad++;
		CHECK(cb.status == MTLCommandBufferStatusCompleted && bad == 0, "setBytes params + dispatchThreadgroups (saxpy): %d wrong", bad);
	} else CHECK(0, "saxpy_bytes pipeline");

	// kernel writing a texture
	id<MTLComputePipelineState> pt = pipeline(dev, lib, @"fill_tex", nil);
	MTLTextureDescriptor* td = [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:MTLPixelFormatRGBA8Unorm width:100 height:60 mipmapped:NO];
	td.usage = MTLTextureUsageShaderWrite | MTLTextureUsageShaderRead;
	td.storageMode = MTLStorageModePrivate;
	id<MTLTexture> wt = [dev newTextureWithDescriptor:td];
	if (pt && wt) {
		id<MTLCommandBuffer> cb = [q commandBuffer];
		id<MTLComputeCommandEncoder> ce = [cb computeCommandEncoder];
		[ce setComputePipelineState:pt];
		[ce setTexture:wt atIndex:0];
		[ce dispatchThreads:MTLSizeMake(100, 60, 1) threadsPerThreadgroup:MTLSizeMake(8, 8, 1)];
		[ce endEncoding];
		[cb commit];
		[cb waitUntilCompleted];
		static uint8_t px[100 * 60 * 4];
		[wt getBytes:px bytesPerRow:400 fromRegion:MTLRegionMake2D(0, 0, 100, 60) mipmapLevel:0];
		int bad = 0;
		for (int y = 0; y < 60; y++)
			for (int x = 0; x < 100; x++) {
				const uint8_t* p = px + (y * 100 + x) * 4;
				if (p[0] != x || p[1] != y || p[2] != ((x + y) & 255) || p[3] != 255) bad++;
			}
		CHECK(cb.status == MTLCommandBufferStatusCompleted && bad == 0, "kernel writes a 100x60 RGBA8 texture (getBytes): %d texels wrong, (7,5) = %u,%u,%u,%u",
			bad, px[(5 * 100 + 7) * 4], px[(5 * 100 + 7) * 4 + 1], px[(5 * 100 + 7) * 4 + 2], px[(5 * 100 + 7) * 4 + 3]);
	} else CHECK(0, "fill_tex pipeline / texture");

	// threadgroup memory reduction
	id<MTLComputePipelineState> pr = pipeline(dev, lib, @"reduce_sum", nil);
	if (pr) {
		id<MTLBuffer> in = [dev newBufferWithLength:N * 4 options:MTLResourceStorageModeShared];
		id<MTLBuffer> part = [dev newBufferWithLength:(N / 256) * 4 options:MTLResourceStorageModeShared];
		uint32_t* iv = in.contents;
		for (int i = 0; i < N; i++) iv[i] = (uint32_t)(i * 7 + 1);
		id<MTLCommandBuffer> cb = [q commandBuffer];
		id<MTLComputeCommandEncoder> ce = [cb computeCommandEncoder];
		[ce setComputePipelineState:pr];
		[ce setBuffer:in offset:0 atIndex:0];
		[ce setBuffer:part offset:0 atIndex:1];
		[ce setThreadgroupMemoryLength:256 * 4 atIndex:0];
		[ce dispatchThreadgroups:MTLSizeMake(N / 256, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
		[ce endEncoding];
		[cb commit];
		[cb waitUntilCompleted];
		int bad = 0;
		uint32_t* pp = part.contents;
		for (int g = 0; g < N / 256; g++) {
			uint32_t want = 0;
			for (int i = 0; i < 256; i++) want += iv[g * 256 + i];
			if (pp[g] != want) bad++;
		}
		CHECK(cb.status == MTLCommandBufferStatusCompleted && bad == 0, "threadgroup-memory reduction (16 groups x 256): %d of %d sums wrong, sum[0]=%u", bad,
			N / 256, pp[0]);
	} else CHECK(0, "reduce_sum pipeline");

	// function constants
	MTLFunctionConstantValues* cv = [[MTLFunctionConstantValues alloc] init];
	float scale = 2.5f; bool neg = true; int32_t offs = 3;
	[cv setConstantValue:&scale type:MTLDataTypeFloat atIndex:0];
	[cv setConstantValue:&neg type:MTLDataTypeBool atIndex:1];
	[cv setConstantValue:&offs type:MTLDataTypeInt withName:@"fc_offset"];
	id<MTLComputePipelineState> pf = pipeline(dev, lib, @"fconst", cv);
	if (pf) {
		id<MTLCommandBuffer> cb = [q commandBuffer];
		id<MTLComputeCommandEncoder> ce = [cb computeCommandEncoder];
		[ce setComputePipelineState:pf];
		[ce setBuffer:a offset:0 atIndex:0];
		[ce setBuffer:c offset:0 atIndex:1];
		[ce dispatchThreads:MTLSizeMake(N, 1, 1) threadsPerThreadgroup:MTLSizeMake(pf.threadExecutionWidth, 1, 1)];
		[ce endEncoding];
		[cb commit];
		[cb waitUntilCompleted];
		int bad = 0;
		for (int i = 0; i < N; i++) if (fc[i] != -(fa[i] * 2.5f + 3.0f)) bad++;
		CHECK(cb.status == MTLCommandBufferStatusCompleted && bad == 0, "function constants (float 2.5, bool true by index; int 3 by name): %d wrong, y[2]=%g",
			bad, fc[2]);
	} else CHECK(0, "fconst pipeline with constants");

	// sampler + texture read
	id<MTLComputePipelineState> pst = pipeline(dev, lib, @"sample_tex", nil);
	MTLSamplerDescriptor* sd = [[MTLSamplerDescriptor alloc] init];
	sd.minFilter = MTLSamplerMinMagFilterNearest; sd.magFilter = MTLSamplerMinMagFilterNearest;
	id<MTLSamplerState> smp = [dev newSamplerStateWithDescriptor:sd];
	if (pst && smp && wt) {
		id<MTLBuffer> out = [dev newBufferWithLength:100 * 60 * 16 options:MTLResourceStorageModeShared];
		id<MTLCommandBuffer> cb = [q commandBuffer];
		id<MTLComputeCommandEncoder> ce = [cb computeCommandEncoder];
		[ce setComputePipelineState:pst];
		[ce setTexture:wt atIndex:0];
		[ce setSamplerState:smp atIndex:0];
		[ce setBuffer:out offset:0 atIndex:0];
		[ce dispatchThreads:MTLSizeMake(100, 60, 1) threadsPerThreadgroup:MTLSizeMake(16, 4, 1)];
		[ce endEncoding];
		[cb commit];
		[cb waitUntilCompleted];
		const float* o = out.contents;
		int bad = 0;
		for (int y = 0; y < 60; y++)
			for (int x = 0; x < 100; x++) {
				const float* p = o + (y * 100 + x) * 4;
				if (fabsf(p[0] - x / 255.0f) > 0.002f || fabsf(p[1] - y / 255.0f) > 0.002f || p[3] != 1.0f) bad++;
			}
		CHECK(cb.status == MTLCommandBufferStatusCompleted && bad == 0, "setSamplerState + texture sample in a kernel: %d of 6000 wrong", bad);
	} else CHECK(0, "sample_tex pipeline / sampler (%p %p)", pst, smp);

	// pointers in memory: gpuAddress + useResource
	id<MTLComputePipelineState> pp = pipeline(dev, lib, @"via_ptr", nil);
	if (pp) {
		id<MTLBuffer> args = [dev newBufferWithLength:64 options:MTLResourceStorageModeShared];
		struct { uint64_t src, dst; uint32_t count; } *ap = args.contents;
		ap->src = a.gpuAddress; ap->dst = c.gpuAddress + 16; ap->count = 100;
		for (int i = 0; i < N; i++) fc[i] = -9;
		id<MTLCommandBuffer> cb = [q commandBuffer];
		id<MTLComputeCommandEncoder> ce = [cb computeCommandEncoder];
		[ce setComputePipelineState:pp];
		[ce setBuffer:args offset:0 atIndex:0];
		[ce useResource:a usage:MTLResourceUsageRead];
		[ce useResource:c usage:MTLResourceUsageWrite];
		[ce dispatchThreads:MTLSizeMake(128, 1, 1) threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];
		[ce endEncoding];
		[cb commit];
		[cb waitUntilCompleted];
		int bad = 0;
		for (int i = 0; i < 200; i++) {
			float want = (i >= 4 && i < 104) ? fa[i - 4] * 2.0f + 1.0f : -9.0f;
			if (fc[i] != want) bad++;
		}
		CHECK(cb.status == MTLCommandBufferStatusCompleted && bad == 0, "kernel reads buffer pointers (gpuAddress %#llx, %#llx) from memory: %d wrong", a.gpuAddress,
			c.gpuAddress, bad);
	} else CHECK(0, "via_ptr pipeline");

	// runtime-compiled source (client-side compile to AIR by the simulator's Metal compiler)
	t0 = now();
	err = nil;
	id<MTLLibrary> slib = [dev newLibraryWithSource:[NSString stringWithUTF8String:probe_metal_source] options:nil error:&err];
	CHECK(slib != nil, "newLibraryWithSource (probe.metal): %s (%.0f ms)", slib ? [slib.functionNames componentsJoinedByString:@","].UTF8String :
		err.description.UTF8String, (now() - t0) * 1000);
	id<MTLComputePipelineState> sv = slib ? pipeline(dev, slib, @"vadd", nil) : nil;
	if (sv) {
		for (int i = 0; i < N; i++) fc[i] = 0;
		id<MTLCommandBuffer> cb = [q commandBuffer];
		id<MTLComputeCommandEncoder> ce = [cb computeCommandEncoder];
		[ce setComputePipelineState:sv];
		[ce setBuffer:a offset:0 atIndex:0];
		[ce setBuffer:b offset:0 atIndex:1];
		[ce setBuffer:c offset:0 atIndex:2];
		[ce dispatchThreads:MTLSizeMake(N, 1, 1) threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];
		[ce endEncoding];
		[cb commit];
		[cb waitUntilCompleted];
		int bad = 0;
		for (int i = 0; i < N; i++) if (fc[i] != fa[i] + fb[i]) bad++;
		CHECK(cb.status == MTLCommandBufferStatusCompleted && bad == 0, "vadd from newLibraryWithSource: %d wrong", bad);
	}
}


// ---- stage 5: render pipelines. Every result is checked on the CPU.
static id<MTLRenderPipelineState> rpipe(id<MTLDevice> dev, id<MTLLibrary> lib, NSString* vs, NSString* fs, MTLPixelFormat cf,
	MTLPixelFormat df, NSUInteger samples, MTLVertexDescriptor* vd, BOOL blend) {
	MTLRenderPipelineDescriptor* d = [MTLRenderPipelineDescriptor new];
	d.vertexFunction = [lib newFunctionWithName:vs];
	d.fragmentFunction = [lib newFunctionWithName:fs];
	d.colorAttachments[0].pixelFormat = cf;
	if (blend) {
		MTLRenderPipelineColorAttachmentDescriptor* c = d.colorAttachments[0];
		c.blendingEnabled = YES;
		c.sourceRGBBlendFactor = c.sourceAlphaBlendFactor = MTLBlendFactorSourceAlpha;
		c.destinationRGBBlendFactor = c.destinationAlphaBlendFactor = MTLBlendFactorOneMinusSourceAlpha;
	}
	d.depthAttachmentPixelFormat = df;
	d.rasterSampleCount = samples;
	if (vd) d.vertexDescriptor = vd;
	NSError* err = nil;
	double t0 = now();
	id<MTLRenderPipelineState> p = [dev newRenderPipelineStateWithDescriptor:d error:&err];
	printf("INFO render pipeline %s/%s: %s (%.0f ms)\n", vs.UTF8String, fs.UTF8String, p ? "ok" : err.description.UTF8String, (now() - t0) * 1000);
	return p;
}
static id<MTLTexture> rtex(id<MTLDevice> dev, MTLPixelFormat f, NSUInteger w, NSUInteger h, NSUInteger samples, MTLStorageMode sm) {
	MTLTextureDescriptor* d = [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:f width:w height:h mipmapped:NO];
	d.usage = MTLTextureUsageRenderTarget | MTLTextureUsageShaderRead;
	d.storageMode = sm;
	if (samples > 1) { d.textureType = MTLTextureType2DMultisample; d.sampleCount = samples; }
	return [dev newTextureWithDescriptor:d];
}
static MTLRenderPassDescriptor* rpass(id<MTLTexture> t, MTLClearColor c) {
	MTLRenderPassDescriptor* p = [MTLRenderPassDescriptor renderPassDescriptor];
	p.colorAttachments[0].texture = t;
	p.colorAttachments[0].loadAction = MTLLoadActionClear;
	p.colorAttachments[0].storeAction = MTLStoreActionStore;
	p.colorAttachments[0].clearColor = c;
	return p;
}
static int near(int a, int b, int tol) { return abs(a - b) <= tol; }
// the triangle (-1,-1) red, (1,-1) green, (-1,1) blue: pixel (x,y) of a 64x64 target is inside when x < y
static int tri_wrong(const uint8_t* px, size_t bpr, int bgra, int* inside) {
	int bad = 0;
	*inside = 0;
	for (int y = 0; y < 64; y++) for (int x = 0; x < 64; x++) {
		if (abs(x - y) <= 1) continue;
		const uint8_t* p = px + y * bpr + x * 4;
		int r = p[bgra ? 2 : 0], g = p[1], b = p[bgra ? 0 : 2], a = p[3];
		if (x < y) {
			(*inside)++;
			double xn = (x + 0.5) / 32 - 1, yn = 1 - (y + 0.5) / 32, bb = (xn + 1) / 2, cc = (yn + 1) / 2, aa = 1 - bb - cc;
			if (!near(r, (int)lround(aa * 255), 2) || !near(g, (int)lround(bb * 255), 2) || !near(b, (int)lround(cc * 255), 2) || a != 255) bad++;
		} else if (r != 0 || g != 255 || b != 0 || a != 255) bad++;  // clear colour: green
	}
	return bad;
}
static const float kTriPos[] = { -1, -1, 0, 1,   1, -1, 0, 1,   -1, 1, 0, 1 };
static const float kTriCol[] = { 1, 0, 0, 1,   0, 1, 0, 1,   0, 0, 1, 1 };

static void draw_tri(id<MTLRenderCommandEncoder> re, id<MTLRenderPipelineState> p) {
	[re setRenderPipelineState:p];
	[re setVertexBytes:kTriPos length:sizeof(kTriPos) atIndex:0];
	[re setVertexBytes:kTriCol length:sizeof(kTriCol) atIndex:1];
	[re drawPrimitives:MTLPrimitiveTypeTriangle vertexStart:0 vertexCount:3];
}

// Metal 3 mesh shading through the simulator client (host/simshim/compat/simshim_mesh.m): the runtime's MTLSimDevice
// aborts every mesh pipeline ("not supported in the simulator"); with libsimshim a pipeline comes back, or nil and an
// NSError naming why. Each check's name is printed before the call it makes, so an abort shows which one.
static const char kMeshSource[] =
	"#include <metal_stdlib>\n"
	"using namespace metal;\n"
	"struct V { float4 pos [[position]]; float4 col; };\n"
	"struct Payload { float scale; };\n"
	"using M = metal::mesh<V, void, 3, 1, topology::triangle>;\n"
	"[[object]] void probe_os(object_data Payload& p [[payload]], mesh_grid_properties g, constant float& s [[buffer(0)]],\n"
	"	uint t [[thread_index_in_threadgroup]]) {\n"
	"	if (t == 0) { p.scale = s; g.set_threadgroups_per_grid(uint3(1, 1, 1)); }\n"
	"}\n"
	"[[object]] void probe_osm(object_data Payload& p [[payload]], mesh_grid_properties g, constant float& s [[buffer(0)]],\n"
	"	threadgroup float* m [[threadgroup(0)]], uint t [[thread_index_in_threadgroup]], uint n [[threads_per_threadgroup]]) {\n"
	"	m[t] = t + 1 == n ? s : 0;\n"
	"	threadgroup_barrier(mem_flags::mem_threadgroup);\n"
	"	if (t == 0) { p.scale = m[n - 1]; g.set_threadgroups_per_grid(uint3(1, 1, 1)); }\n"
	"}\n"
	"[[mesh]] void probe_ms(M m, const object_data Payload& p [[payload]], constant float4* pos [[buffer(0)]],\n"
	"	device const float4* col [[buffer(1)]], uint t [[thread_index_in_threadgroup]]) {\n"
	"	if (t < 3) { V v; v.pos = float4(pos[t].xy * p.scale, pos[t].zw); v.col = col[t]; m.set_vertex(t, v); m.set_index(t, t); }\n"
	"	if (t == 0) m.set_primitive_count(1);\n"
	"}\n"
	"[[mesh]] void probe_ms_only(M m, constant float4* pos [[buffer(0)]], device const float4* col [[buffer(1)]],\n"
	"	uint t [[thread_index_in_threadgroup]]) {\n"
	"	if (t < 3) { V v; v.pos = pos[t]; v.col = col[t]; m.set_vertex(t, v); m.set_index(t, t); }\n"
	"	if (t == 0) m.set_primitive_count(1);\n"
	"}\n"
	"fragment float4 probe_mfs(V in [[stage_in]]) { return in.col; }\n";

static MTLMeshRenderPipelineDescriptor* mesh_desc(id<MTLLibrary> lib, NSString* os, NSString* ms) {
	MTLMeshRenderPipelineDescriptor* d = [MTLMeshRenderPipelineDescriptor new];
	if (os) d.objectFunction = [lib newFunctionWithName:os];
	d.meshFunction = [lib newFunctionWithName:ms];
	d.fragmentFunction = [lib newFunctionWithName:@"probe_mfs"];
	d.colorAttachments[0].pixelFormat = MTLPixelFormatBGRA8Unorm;
	return d;
}

// one triangle drawn with p (as draw_tri's): the command buffer, waited for. tgmem: bytes of threadgroup memory for the
// object function, a float for each of its threads
static id<MTLCommandBuffer> mesh_draw(id<MTLCommandQueue> q, id<MTLRenderPipelineState> p, id<MTLTexture> t, id<MTLBuffer> col,
	BOOL object, NSUInteger tgmem) {
	id<MTLCommandBuffer> cb = [q commandBuffer];
	id<MTLRenderCommandEncoder> re = [cb renderCommandEncoderWithDescriptor:rpass(t, MTLClearColorMake(0, 1, 0, 1))];
	[re setRenderPipelineState:p];
	float one = 1;
	if (object) [re setObjectBytes:&one length:sizeof one atIndex:0];
	if (tgmem) [re setObjectThreadgroupMemoryLength:tgmem atIndex:0];
	[re setMeshBytes:kTriPos length:sizeof(kTriPos) atIndex:0];
	[re setMeshBuffer:col offset:0 atIndex:1];
	[re drawMeshThreadgroups:MTLSizeMake(1, 1, 1) threadsPerObjectThreadgroup:MTLSizeMake(tgmem ? tgmem / sizeof one : 1, 1, 1)
		threadsPerMeshThreadgroup:MTLSizeMake(3, 1, 1)];
	[re endEncoding];
	[cb commit];
	[cb waitUntilCompleted];
	return cb;
}

static void mesh_tests(id<MTLDevice> dev, id<MTLCommandQueue> q) {
	NSError* err = nil;
	printf("INFO mesh: library from source (object, mesh and fragment functions)\n");
	MTLCompileOptions* o = [MTLCompileOptions new];
	o.languageVersion = MTLLanguageVersion3_0;
	id<MTLLibrary> lib = [dev newLibraryWithSource:@(kMeshSource) options:o error:&err];
	CHECK(lib != nil, "mesh: library: %s", lib ? "ok" : err.description.UTF8String);
	if (!lib) return;
	id<MTLBuffer> col = [dev newBufferWithBytes:kTriCol length:sizeof(kTriCol) options:MTLResourceStorageModeShared];
	struct { NSString* os; NSString* ms; const char* what; NSUInteger tgmem; } cases[] = {
		{ @"probe_os", @"probe_ms", "object+mesh", 0 }, { @"probe_osm", @"probe_ms", "object with threadgroup memory+mesh", 16 },
		{ nil, @"probe_ms_only", "mesh only", 0 } };
	for (int i = 0; i < 3; i++) {
		printf("INFO mesh: newRenderPipelineStateWithMeshDescriptor:options:reflection:error: (%s)\n", cases[i].what);
		// the plain path makes no pipeline of an object function with a threadgroup memory argument
		if (cases[i].tgmem) printf("EXPECT-REFUSAL plain mesh probe_osm\n");
		// what this chip, its kernel or the compiler does not carry is refused here (mtlvk's MESH_RPS_NEW), as nil
		printf("EXPECT-REFUSAL native mesh native mesh state\n");
		err = nil;
		double t0 = now();
		id<MTLRenderPipelineState> p = [dev newRenderPipelineStateWithMeshDescriptor:mesh_desc(lib, cases[i].os, cases[i].ms)
			options:MTLPipelineOptionNone reflection:nil error:&err];
		CHECK((p != nil) != (err != nil), "mesh: render pipeline (%s, sync): %s (%.0f ms)", cases[i].what,
			p ? "ok" : err ? err.localizedDescription.UTF8String : "nil and no error", (now() - t0) * 1000);
		if (!p) continue;
		printf("INFO mesh: drawMeshThreadgroups, one triangle (%s)\n", cases[i].what);
		id<MTLTexture> t = rtex(dev, MTLPixelFormatBGRA8Unorm, 64, 64, 1, MTLStorageModeShared);
		id<MTLCommandBuffer> cb = mesh_draw(q, p, t, col, cases[i].os != nil, cases[i].tgmem);
		uint8_t px[64 * 64 * 4];
		[t getBytes:px bytesPerRow:256 fromRegion:MTLRegionMake2D(0, 0, 64, 64) mipmapLevel:0];
		int inside = 0, bad = tri_wrong(px, 256, 1, &inside);
		// a pipeline that was made draws: a refusal is its nil, never this command buffer's error
		CHECK(cb.status == MTLCommandBufferStatusCompleted && bad == 0,
			"mesh: draw (%s): status %lu error %s, %d of %d inside pixels wrong", cases[i].what, (unsigned long)cb.status,
			cb.error ? cb.error.localizedDescription.UTF8String : "none", bad, inside);
	}
	printf("INFO mesh: newRenderPipelineStateWithMeshDescriptor:options:completionHandler: (object+mesh)\n");
	dispatch_semaphore_t sem = dispatch_semaphore_create(0);
	__block id<MTLRenderPipelineState> ap = nil;
	__block NSError* aerr = nil;
	[dev newRenderPipelineStateWithMeshDescriptor:mesh_desc(lib, @"probe_os", @"probe_ms") options:MTLPipelineOptionNone
		completionHandler:^(id<MTLRenderPipelineState> s, MTLRenderPipelineReflection* r, NSError* e) {
			(void)r;
			ap = s;
			aerr = e;
			dispatch_semaphore_signal(sem);
		}];
	long timedout = dispatch_semaphore_wait(sem, dispatch_time(DISPATCH_TIME_NOW, 60 * NSEC_PER_SEC));
	CHECK(!timedout && (ap != nil) != (aerr != nil), "mesh: render pipeline (object+mesh, async): %s", timedout ? "no answer in 60 s" :
		ap ? "ok" : aerr ? aerr.localizedDescription.UTF8String : "nil and no error");
}

static IOSurfaceRef g_surface;
static id<MTLTexture> g_surfaceTex;

static void render_tests(id<MTLDevice> dev, id<MTLCommandQueue> q) {
	NSError* err = nil;
	dispatch_data_t dd = dispatch_data_create(probe_metallib, probe_metallib_len, NULL, DISPATCH_DATA_DESTRUCTOR_DEFAULT);
	id<MTLLibrary> lib = [dev newLibraryWithData:dd error:&err];
	if (!lib) { CHECK(0, "render: library: %s", err.description.UTF8String); return; }
	MTLClearColor green = MTLClearColorMake(0, 1, 0, 1);

	// 1. clear + a triangle with interpolated colours (vertex data from setVertexBytes, no vertex descriptor)
	id<MTLRenderPipelineState> ptri = rpipe(dev, lib, @"tri_vs", @"color_fs", MTLPixelFormatBGRA8Unorm, MTLPixelFormatInvalid, 1, nil, NO);
	CHECK(ptri != nil, "render pipeline tri_vs/color_fs (BGRA8)");
	if (ptri) {
		id<MTLTexture> t = rtex(dev, MTLPixelFormatBGRA8Unorm, 64, 64, 1, MTLStorageModeShared);
		id<MTLCommandBuffer> cb = [q commandBuffer];
		id<MTLRenderCommandEncoder> re = [cb renderCommandEncoderWithDescriptor:rpass(t, green)];
		draw_tri(re, ptri);
		[re endEncoding];
		double t0 = now();
		[cb commit];
		[cb waitUntilCompleted];
		static uint8_t px[64 * 64 * 4];
		[t getBytes:px bytesPerRow:256 fromRegion:MTLRegionMake2D(0, 0, 64, 64) mipmapLevel:0];
		int inside = 0, bad = tri_wrong(px, 256, 1, &inside);
		const uint8_t* c = px + 56 * 256 + 8 * 4;
		CHECK(cb.status == MTLCommandBufferStatusCompleted && bad == 0 && inside > 1800,
			"clear + coloured triangle: %d of %d texels wrong (%d inside), (8,56) BGRA=%u,%u,%u,%u (%.1f ms)", bad, 64 * 64, inside, c[0], c[1], c[2], c[3],
			(now() - t0) * 1000);
	}

	// 2. indexed quad, vertex descriptor, texture + nearest sampler, setVertexBytes/setFragmentBytes
	MTLVertexDescriptor* vd = [MTLVertexDescriptor vertexDescriptor];
	vd.attributes[0].format = MTLVertexFormatFloat2; vd.attributes[0].offset = 0; vd.attributes[0].bufferIndex = 0;
	vd.attributes[1].format = MTLVertexFormatFloat2; vd.attributes[1].offset = 8; vd.attributes[1].bufferIndex = 0;
	vd.layouts[0].stride = 16;
	id<MTLRenderPipelineState> pq = rpipe(dev, lib, @"quad_vs", @"tex_fs", MTLPixelFormatRGBA8Unorm, MTLPixelFormatInvalid, 1, vd, NO);
	CHECK(pq != nil, "render pipeline quad_vs/tex_fs (vertex descriptor, RGBA8)");
	if (pq) {
		uint8_t texels[8 * 8 * 4];
		for (int j = 0; j < 8; j++) for (int i = 0; i < 8; i++) {
			uint8_t* p = texels + (j * 8 + i) * 4;
			p[0] = (uint8_t)(i * 32 + 16); p[1] = (uint8_t)(j * 32 + 8); p[2] = (uint8_t)((i ^ j) * 30); p[3] = 255;
		}
		MTLTextureDescriptor* td = [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:MTLPixelFormatRGBA8Unorm width:8 height:8 mipmapped:NO];
		id<MTLTexture> src = [dev newTextureWithDescriptor:td];
		[src replaceRegion:MTLRegionMake2D(0, 0, 8, 8) mipmapLevel:0 withBytes:texels bytesPerRow:32];
		MTLSamplerDescriptor* sd = [MTLSamplerDescriptor new];
		sd.minFilter = sd.magFilter = MTLSamplerMinMagFilterNearest;
		id<MTLSamplerState> smp = [dev newSamplerStateWithDescriptor:sd];
		const float verts[] = { -1, -1, 0, 1,   1, -1, 1, 1,   -1, 1, 0, 0,   1, 1, 1, 0 };
		const uint16_t idx[] = { 0, 1, 2, 2, 1, 3 };
		id<MTLBuffer> vb = [dev newBufferWithBytes:verts length:sizeof(verts) options:MTLResourceStorageModeShared];
		id<MTLBuffer> ib = [dev newBufferWithBytes:idx length:sizeof(idx) options:MTLResourceStorageModeShared];
		id<MTLTexture> t = rtex(dev, MTLPixelFormatRGBA8Unorm, 64, 64, 1, MTLStorageModeShared);
		const float xf[4] = { 1, 1, 0, 0 }, tint[4] = { 1, 0.5f, 1, 1 };
		id<MTLCommandBuffer> cb = [q commandBuffer];
		id<MTLRenderCommandEncoder> re = [cb renderCommandEncoderWithDescriptor:rpass(t, MTLClearColorMake(0, 0, 0, 0))];
		[re setRenderPipelineState:pq];
		[re setVertexBuffer:vb offset:0 atIndex:0];
		[re setVertexBytes:xf length:sizeof(xf) atIndex:1];
		[re setFragmentTexture:src atIndex:0];
		[re setFragmentSamplerState:smp atIndex:0];
		[re setFragmentBytes:tint length:sizeof(tint) atIndex:0];
		[re setCullMode:MTLCullModeNone];
		[re drawIndexedPrimitives:MTLPrimitiveTypeTriangle indexCount:6 indexType:MTLIndexTypeUInt16 indexBuffer:ib indexBufferOffset:0];
		[re endEncoding];
		[cb commit];
		[cb waitUntilCompleted];
		static uint8_t px[64 * 64 * 4];
		[t getBytes:px bytesPerRow:256 fromRegion:MTLRegionMake2D(0, 0, 64, 64) mipmapLevel:0];
		int bad = 0;
		for (int y = 0; y < 64; y++) for (int x = 0; x < 64; x++) {
			const uint8_t* p = px + y * 256 + x * 4, *e = texels + ((y / 8) * 8 + x / 8) * 4;
			if (p[0] != e[0] || !near(p[1], e[1] / 2, 1) || p[2] != e[2] || p[3] != 255) bad++;
		}
		CHECK(cb.status == MTLCommandBufferStatusCompleted && bad == 0, "indexed quad (uint16), vertex descriptor, texture + sampler, tint: %d of %d wrong, (40,20)=%u,%u,%u,%u",
			bad, 64 * 64, px[20 * 256 + 160], px[20 * 256 + 161], px[20 * 256 + 162], px[20 * 256 + 163]);
	}

	// 3. blending (source alpha over), and 5. scissor
	id<MTLRenderPipelineState> pb = rpipe(dev, lib, @"tri_vs", @"solid_fs", MTLPixelFormatBGRA8Unorm, MTLPixelFormatInvalid, 1, nil, YES);
	id<MTLRenderPipelineState> ps = rpipe(dev, lib, @"tri_vs", @"solid_fs", MTLPixelFormatBGRA8Unorm, MTLPixelFormatInvalid, 1, nil, NO);
	static const float kFull[] = { -1, -1, 0.5f, 1,   3, -1, 0.5f, 1,   -1, 3, 0.5f, 1 };
	if (pb && ps) {
		id<MTLTexture> t = rtex(dev, MTLPixelFormatBGRA8Unorm, 64, 64, 1, MTLStorageModeShared);
		id<MTLTexture> t2 = rtex(dev, MTLPixelFormatBGRA8Unorm, 64, 64, 1, MTLStorageModeShared);
		const float red50[4] = { 1, 0, 0, 0.5f }, red[4] = { 1, 0, 0, 1 };
		id<MTLCommandBuffer> cb = [q commandBuffer];
		id<MTLRenderCommandEncoder> re = [cb renderCommandEncoderWithDescriptor:rpass(t, MTLClearColorMake(0, 0, 1, 1))];
		[re setRenderPipelineState:pb];
		[re setVertexBytes:kFull length:sizeof(kFull) atIndex:0];
		[re setVertexBytes:kTriCol length:sizeof(kTriCol) atIndex:1];
		[re setFragmentBytes:red50 length:16 atIndex:0];
		[re drawPrimitives:MTLPrimitiveTypeTriangle vertexStart:0 vertexCount:3];
		[re endEncoding];
		re = [cb renderCommandEncoderWithDescriptor:rpass(t2, MTLClearColorMake(0, 0, 0, 1))];
		[re setRenderPipelineState:ps];
		[re setVertexBytes:kFull length:sizeof(kFull) atIndex:0];
		[re setVertexBytes:kTriCol length:sizeof(kTriCol) atIndex:1];
		[re setFragmentBytes:red length:16 atIndex:0];
		[re setScissorRect:(MTLScissorRect){ 32, 8, 16, 24 }];
		[re drawPrimitives:MTLPrimitiveTypeTriangle vertexStart:0 vertexCount:3];
		[re endEncoding];
		[cb commit];
		[cb waitUntilCompleted];
		static uint8_t px[64 * 64 * 4];
		[t getBytes:px bytesPerRow:256 fromRegion:MTLRegionMake2D(0, 0, 64, 64) mipmapLevel:0];
		int bad = 0;
		for (int i = 0; i < 64 * 64; i++) { const uint8_t* p = px + i * 4; if (!near(p[0], 128, 1) || p[1] != 0 || !near(p[2], 128, 1) || !near(p[3], 191, 1)) bad++; }
		CHECK(bad == 0, "blending 50%% red over blue (src alpha, 1 - src alpha): %d wrong, BGRA=%u,%u,%u,%u", bad, px[0], px[1], px[2], px[3]);
		[t2 getBytes:px bytesPerRow:256 fromRegion:MTLRegionMake2D(0, 0, 64, 64) mipmapLevel:0];
		bad = 0;
		for (int y = 0; y < 64; y++) for (int x = 0; x < 64; x++) {
			int in = x >= 32 && x < 48 && y >= 8 && y < 32;
			const uint8_t* p = px + y * 256 + x * 4;
			if (p[2] != (in ? 255 : 0) || p[1] != 0 || p[0] != 0) bad++;
		}
		CHECK(bad == 0, "scissor rect (32,8 16x24): %d wrong", bad);
	}

	// 4. depth test: Depth32Float cleared to 1, Less + write: z 0.5 red everywhere, z 0.7 green (hidden), z 0.3 blue on the left
	MTLDepthStencilDescriptor* dsd = [MTLDepthStencilDescriptor new];
	dsd.depthCompareFunction = MTLCompareFunctionLess;
	dsd.depthWriteEnabled = YES;
	id<MTLDepthStencilState> dss = [dev newDepthStencilStateWithDescriptor:dsd];
	id<MTLRenderPipelineState> pd = rpipe(dev, lib, @"tri_vs", @"solid_fs", MTLPixelFormatBGRA8Unorm, MTLPixelFormatDepth32Float, 1, nil, NO);
	CHECK(dss && pd, "depth-stencil state and pipeline with a Depth32Float attachment");
	if (dss && pd) {
		id<MTLTexture> t = rtex(dev, MTLPixelFormatBGRA8Unorm, 64, 64, 1, MTLStorageModeShared);
		id<MTLTexture> dt = rtex(dev, MTLPixelFormatDepth32Float, 64, 64, 1, MTLStorageModePrivate);
		MTLRenderPassDescriptor* rp = rpass(t, MTLClearColorMake(0, 0, 0, 1));
		rp.depthAttachment.texture = dt;
		rp.depthAttachment.loadAction = MTLLoadActionClear;
		rp.depthAttachment.storeAction = MTLStoreActionDontCare;
		rp.depthAttachment.clearDepth = 1.0;
		float z5[12], z7[12];
		memcpy(z5, kFull, sizeof(z5)); memcpy(z7, kFull, sizeof(z7));
		for (int i = 0; i < 3; i++) { z5[i * 4 + 2] = 0.5f; z7[i * 4 + 2] = 0.7f; }
		const float left[] = { -1, -1, 0.3f, 1,   0, -1, 0.3f, 1,   -1, 1, 0.3f, 1,   0, -1, 0.3f, 1,   0, 1, 0.3f, 1,   -1, 1, 0.3f, 1 };
		const float cr[4] = { 1, 0, 0, 1 }, cg[4] = { 0, 1, 0, 1 }, cbl[4] = { 0, 0, 1, 1 };
		float cols[24] = { 0 };
		id<MTLCommandBuffer> cb = [q commandBuffer];
		id<MTLRenderCommandEncoder> re = [cb renderCommandEncoderWithDescriptor:rp];
		[re setRenderPipelineState:pd];
		[re setDepthStencilState:dss];
		[re setVertexBytes:cols length:sizeof(cols) atIndex:1];
		[re setVertexBytes:z5 length:sizeof(z5) atIndex:0];
		[re setFragmentBytes:cr length:16 atIndex:0];
		[re drawPrimitives:MTLPrimitiveTypeTriangle vertexStart:0 vertexCount:3];
		[re setVertexBytes:z7 length:sizeof(z7) atIndex:0];
		[re setFragmentBytes:cg length:16 atIndex:0];
		[re drawPrimitives:MTLPrimitiveTypeTriangle vertexStart:0 vertexCount:3];
		[re setVertexBytes:left length:sizeof(left) atIndex:0];
		[re setFragmentBytes:cbl length:16 atIndex:0];
		[re drawPrimitives:MTLPrimitiveTypeTriangle vertexStart:0 vertexCount:6];
		[re endEncoding];
		[cb commit];
		[cb waitUntilCompleted];
		static uint8_t px[64 * 64 * 4];
		[t getBytes:px bytesPerRow:256 fromRegion:MTLRegionMake2D(0, 0, 64, 64) mipmapLevel:0];
		int bad = 0;
		for (int y = 0; y < 64; y++) for (int x = 0; x < 64; x++) {
			const uint8_t* p = px + y * 256 + x * 4;
			if (x < 32 ? (p[0] != 255 || p[2] != 0) : (p[2] != 255 || p[0] != 0)) bad++;
			if (p[1] != 0) bad++;
		}
		CHECK(cb.status == MTLCommandBufferStatusCompleted && bad == 0, "depth test (Less, write): %d of %d wrong, (8,8) BGRA=%u,%u,%u (40,8)=%u,%u,%u", bad, 64 * 64,
			px[8 * 256 + 32], px[8 * 256 + 33], px[8 * 256 + 34], px[8 * 256 + 160], px[8 * 256 + 161], px[8 * 256 + 162]);
	}

	// 6. 4x MSAA with a resolve
	id<MTLRenderPipelineState> pm = rpipe(dev, lib, @"tri_vs", @"color_fs", MTLPixelFormatBGRA8Unorm, MTLPixelFormatInvalid, 4, nil, NO);
	if (pm) {
		id<MTLTexture> ms = rtex(dev, MTLPixelFormatBGRA8Unorm, 64, 64, 4, MTLStorageModePrivate);
		id<MTLTexture> t = rtex(dev, MTLPixelFormatBGRA8Unorm, 64, 64, 1, MTLStorageModeShared);
		MTLRenderPassDescriptor* rp = rpass(ms, green);
		rp.colorAttachments[0].resolveTexture = t;
		rp.colorAttachments[0].storeAction = MTLStoreActionMultisampleResolve;
		id<MTLCommandBuffer> cb = [q commandBuffer];
		id<MTLRenderCommandEncoder> re = [cb renderCommandEncoderWithDescriptor:rp];
		draw_tri(re, pm);
		[re endEncoding];
		[cb commit];
		[cb waitUntilCompleted];
		static uint8_t px[64 * 64 * 4];
		[t getBytes:px bytesPerRow:256 fromRegion:MTLRegionMake2D(0, 0, 64, 64) mipmapLevel:0];
		int inside = 0, bad = tri_wrong(px, 256, 1, &inside);
		// on the diagonal: a mix of the triangle and the clear colour
		const uint8_t* d = px + 20 * 256 + 20 * 4;
		CHECK(ms && cb.status == MTLCommandBufferStatusCompleted && bad == 0, "4x MSAA triangle resolved: %d wrong off the edge, edge (20,20) BGRA=%u,%u,%u,%u",
			bad, d[0], d[1], d[2], d[3]);
	} else CHECK(0, "4x MSAA pipeline");

	// 7. into an IOSurface-backed texture (com.apple.IOSurface.Remote), read through IOSurface here and in another process
	NSDictionary* props = @{ (id)kIOSurfaceWidth: @64, (id)kIOSurfaceHeight: @64, (id)kIOSurfaceBytesPerElement: @4,
	                         (id)kIOSurfacePixelFormat: @((int)'BGRA') };
	IOSurfaceRef s = IOSurfaceCreate((__bridge CFDictionaryRef)props);
	MTLTextureDescriptor* std_ = [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:MTLPixelFormatBGRA8Unorm width:64 height:64 mipmapped:NO];
	std_.usage = MTLTextureUsageRenderTarget | MTLTextureUsageShaderRead;
	std_.storageMode = MTLStorageModeShared;
	id<MTLTexture> st = s ? [dev newTextureWithDescriptor:std_ iosurface:s plane:0] : nil;
	CHECK(st != nil, "texture over IOSurface %u (64x64 BGRA, bytesPerRow %zu)", s ? IOSurfaceGetID(s) : 0, s ? IOSurfaceGetBytesPerRow(s) : 0);
	if (st && ptri) {
		id<MTLCommandBuffer> cb = [q commandBuffer];
		id<MTLRenderCommandEncoder> re = [cb renderCommandEncoderWithDescriptor:rpass(st, green)];
		draw_tri(re, ptri);
		[re endEncoding];
		[cb commit];
		[cb waitUntilCompleted];
		IOSurfaceLock(s, kIOSurfaceLockReadOnly, NULL);
		int inside = 0, bad = tri_wrong(IOSurfaceGetBaseAddress(s), IOSurfaceGetBytesPerRow(s), 1, &inside);
		IOSurfaceUnlock(s, kIOSurfaceLockReadOnly, NULL);
		CHECK(cb.status == MTLCommandBufferStatusCompleted && bad == 0, "render into the IOSurface, read through IOSurfaceGetBaseAddress: %d wrong", bad);
		// another process looks the surface up by ID and checks the same pixels
		char idbuf[16], path[1024];
		uint32_t psize = sizeof(path);
		snprintf(idbuf, sizeof idbuf, "%u", IOSurfaceGetID(s));
		extern int _NSGetExecutablePath(char*, uint32_t*);
		_NSGetExecutablePath(path, &psize);
		char* args[] = { path, "readsurface", idbuf, NULL };
		extern char** environ;
		// Platforms 1: libSystem's posix_spawn under another name (tvOS/watchOS headers mark it unavailable)
		extern int x86sim_posix_spawn(pid_t*, const char*, const void*, const void*, char* const[], char* const[]) __asm("_posix_spawn");
		pid_t pid = 0;
		int rc = x86sim_posix_spawn(&pid, path, NULL, NULL, args, environ), status = -1;
		if (rc == 0) waitpid(pid, &status, 0);
		CHECK(rc == 0 && WIFEXITED(status) && WEXITSTATUS(status) == 0, "process %d looked IOSurface %s up and read the rendered pixels (exit %d, spawn %d)",
			pid, idbuf, WIFEXITED(status) ? WEXITSTATUS(status) : -1, rc);
		g_surface = s;
		g_surfaceTex = st;
	}

	// x86Sim Speed 1c: arm64 home is 1206 wide — tight rows 4824, IOSurface stride 4864.
	// Render a known pattern into a 1206-wide surface and check every texel + that the 40-byte
	// pad is untouched (a width*4 write would smear into the pad and shift rows when read back).
	{
		const NSUInteger W = 1206, H = 64;
		NSDictionary* props = @{
			(id)kIOSurfaceWidth: @(W), (id)kIOSurfaceHeight: @(H),
			(id)kIOSurfaceBytesPerElement: @4, (id)kIOSurfacePixelFormat: @((int)'BGRA'),
		};
		IOSurfaceRef wide = IOSurfaceCreate((__bridge CFDictionaryRef)props);
		size_t bpr = wide ? IOSurfaceGetBytesPerRow(wide) : 0;
		CHECK(wide && bpr >= W * 4 && (bpr % 64) == 0,
			"1206-wide IOSurface created (bytesPerRow %zu, tight %zu)", bpr, (size_t)W * 4);
		MTLTextureDescriptor* wd = [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:MTLPixelFormatBGRA8Unorm
			width:W height:H mipmapped:NO];
		wd.usage = MTLTextureUsageRenderTarget | MTLTextureUsageShaderRead;
		wd.storageMode = MTLStorageModeShared;
		id<MTLTexture> wt = wide ? [dev newTextureWithDescriptor:wd iosurface:wide plane:0] : nil;
		CHECK(wt != nil, "texture over 1206-wide IOSurface (bytesPerRow %zu)", bpr);
		if (wt && ptri) {
			// Fill pad with 0xCD before the GPU write so a tight write is visible.
			IOSurfaceLock(wide, 0, NULL);
			uint8_t* base = IOSurfaceGetBaseAddress(wide);
			memset(base, 0xCD, bpr * H);
			IOSurfaceUnlock(wide, 0, NULL);
			id<MTLCommandBuffer> cb = [q commandBuffer];
			id<MTLRenderCommandEncoder> re = [cb renderCommandEncoderWithDescriptor:rpass(wt, green)];
			// tri_wrong checks the triangle in a 64x64 viewport (the default one would stretch it over all 1206 columns);
			// every texel right of it keeps the clear colour
			[re setViewport:(MTLViewport){ 0, 0, 64, 64, 0, 1 }];
			draw_tri(re, ptri);
			[re endEncoding];
			[cb commit];
			[cb waitUntilCompleted];
			IOSurfaceLock(wide, kIOSurfaceLockReadOnly, NULL);
			base = IOSurfaceGetBaseAddress(wide);
			int inside = 0, bad = tri_wrong(base, bpr, 1, &inside);
			for (NSUInteger y = 0; y < H; y++) for (NSUInteger x = y < 64 ? 64 : 0; x < W; x++) {
				const uint8_t* p = base + y * bpr + x * 4;
				if (p[2] != 0 || p[1] != 255 || p[0] != 0 || p[3] != 255) bad++;  // BGRA clear colour: green
			}
			size_t pad = bpr - W * 4, pad_bad = 0;
			for (NSUInteger y = 0; y < H; y++) {
				uint8_t* p = base + y * bpr + W * 4;
				for (size_t i = 0; i < pad; i++) if (p[i] != 0xCD) pad_bad++;
			}
			IOSurfaceUnlock(wide, kIOSurfaceLockReadOnly, NULL);
			CHECK(cb.status == MTLCommandBufferStatusCompleted && bad == 0 && pad_bad == 0,
				"1206-wide IOSurface render (bpr %zu): %d texel wrong, %zu pad bytes clobbered (inside %d)",
				bpr, bad, pad_bad, inside);
		}
		if (wide) CFRelease(wide);
	}
}

// child: IOSurfaceLookup(id), check the triangle; exit status = wrong texels (capped)
// ---- stage 1b: the GPU families and limits the app sees (simshim: the host's profile, docs/METAL.md "GPU families and
// limits"). Expected: what the runtime's own getSupportedFamilies(MTLDeviceFeatureProfile) gives a real device with
// the profile metalhostd answered (the connect reply's hostFeatureProfile, -simulatorHostFeatureProfile):
//   iOS profiles: 0 Apple1, 1 Apple2, 4 Apple3, 5 Apple4, 6 Apple5, 7 Apple6, 8 Apple7, 9 Apple8, 10 and 11 Apple9,
//   12 Apple10, 13 Apple11 (each with every lower Apple family); Common1, Common2 from Apple3, Common3 from Apple5;
//   Metal3 from Apple7 (from Apple6 for an app built with an SDK before fall 2024); no Mac family.
//   10000: Mac1, Common1-2; 10001: with Mac2, Common3; 10002: with Metal3. The shim adds Apple1-2 to all three, and
//   Apple3-7 and Metal3 to 10001. MacCatalyst1-2: a Mac Catalyst app only (never here).
// Metal4 is answered by simshim's Metal 4 layer (YES unless X86SIM_METAL4=0), not by the profile: shown, not
// compared. The layer hooks supportsFamily: from a dyld add-image callback once MTLSimDevice exists, so a process
// that loads no image after Metal's dlopen of MTLSimDriver (this probe) can still answer NO.
// MTLPROBE_PROFILE=<n>: also check that the host answered n (X86SIM_METAL_PROFILE / mtlvk's HELLO).
typedef struct { uint32_t platform, version; } probe_build_version_t;
extern bool dyld_program_sdk_at_least(probe_build_version_t) __attribute__((weak_import));
static int top_apple(unsigned long p) {
	if (p >= 10000 && p <= 10002) return p == 10001 ? 7 : 2;
	static const int t[] = { 1, 2, 0, 0, 3, 4, 5, 6, 7, 8, 9, 9, 10, 11 };
	return p < sizeof(t) / sizeof(*t) ? t[p] : 0;
}
static int expect_family(unsigned long p, long f) {
	int apple = top_apple(p), mac = p >= 10000 && p <= 10002;
	// Metal's own gate: dyld_program_sdk_at_least({all platforms, 2024 set}) (getSupportedFamilies)
	int new_sdk = &dyld_program_sdk_at_least ? dyld_program_sdk_at_least((probe_build_version_t){ 0xffffffffu, 0x07e80000u }) : 1;
	if (f >= 1001 && f <= 1011) return apple >= (int)(f - 1000);
	switch (f) {
	case 2001: return mac;
	case 2002: return mac && p >= 10001;
	case 3001: return apple >= 1 || mac;
	case 3002: return apple >= 3 || mac;
	case 3003: return apple >= 5 || (mac && p >= 10001);
	case 4001: case 4002: return 0;
	case 5001: return mac ? p >= 10001 : apple >= (new_sdk ? 7 : 6);
	case 5002: { const char* e = getenv("X86SIM_METAL4"); return !(e && !strcmp(e, "0")); }
	}
	return 0;
}
static unsigned long spi_ul(id o, const char* sel) {
	SEL s = sel_registerName(sel);
	return [o respondsToSelector:s] ? ((unsigned long (*)(id, SEL))objc_msgSend)(o, s) : (unsigned long)-1;
}
static int spi_bool(id o, const char* sel) {
	SEL s = sel_registerName(sel);
	return [o respondsToSelector:s] ? ((BOOL (*)(id, SEL))objc_msgSend)(o, s) : -1;
}
// The profile simshim answers in this process: the host's in a user-installed app, 1 in any other for a host above 1
// (simshim_userapp.h). mtlprobe runs as a launchd job, so it sees 1 unless it was installed as an app.
static int user_app(char* exe, uint32_t n) {
	const char* data = getenv("SIMULATOR_SHARED_RESOURCES_DIRECTORY");
	if (!data || !*data) data = getenv("IPHONE_SHARED_RESOURCES_DIRECTORY");
	return _NSGetExecutablePath(exe, &n) == 0 && shim_user_app(exe, data);
}
static unsigned long process_profile(unsigned long host) {
	char exe[1024];
	int user = user_app(exe, sizeof exe);
	printf("INFO process: %s (%s)\n", user ? "a user-installed app: a translating host's 1 is 10001" :
		"not a user-installed app: profile 1 above 1", exe);
	return shim_process_profile(host, user);
}
// whether this process answers the translating profile (plain: AIR through metal2vulkan), without printing
static int probe_translating(id<MTLDevice> dev) {
	char exe[1024];
	return shim_process_profile(spi_ul(dev, "simulatorHostFeatureProfile"), user_app(exe, sizeof exe)) >= 10000;
}
// A texture handle a kernel stores into an argument buffer: metal2vulkan does not lower it yet ("Lowering(Access):
// HandleUse"), so on the translating path mtlvk makes no pipeline of such a kernel and skips its dispatches by name in
// its log. Expected there until metal2vulkan carries it; anywhere else a wrong value is a failure.
static const char* kGpuHandleRefusal = "expected refusal on the translating path: metal2vulkan does not lower a texture "
	"handle a kernel stores into an argument buffer (HandleUse); mtlvk skips that kernel's dispatches and names it in its log";
// What the host's GPU offers (VKMTL_OFFERS_*), asked of metalhostd here as libsimshim asks it: a Shared buffer that begins
// with the carriers' header, answered by the time its gpuAddress returns
static unsigned probe_offers;
static unsigned host_offers(id<MTLDevice> dev) {
	static unsigned offers;
	static dispatch_once_t once;
	dispatch_once(&once, ^{
		id<MTLBuffer> b = [dev newBufferWithLength:VKMTL_CARRY_BUFFER_LENGTH options:MTLResourceStorageModeShared];
		vkmtl_carry_header* h = b.contents;
		if (!h) return;
		memset(h, 0, sizeof *h);
		memcpy(h->magic, VKMTL_CARRY_MAGIC, sizeof h->magic);
		h->version = VKMTL_CARRY_VERSION;
		__atomic_thread_fence(__ATOMIC_SEQ_CST);
		(void)b.gpuAddress;
		if (__atomic_load_n(&h->answered, __ATOMIC_ACQUIRE) && (h->carried & VKMTL_CARRY_OFFERS)) offers = h->offers;
	});
	return offers;
}
// The answer simshim_features.h gives a row for profile p, with the families expect_family gives p, on this host's GPU
static int feature_want(size_t f, unsigned long p) {
	unsigned fams = 0;
	for (unsigned b = 0; b < SHIM_FAM_BITS; b++)
		fams |= expect_family(p, shim_feat_family(b)) ? 1u << b : 0;
	return shim_feat_supported(f, p, fams, probe_offers);
}
static int feature_want_sel(const char* sel, unsigned long p) {
	for (size_t f = 0; f < SHIM_FEAT_N; f++)
		if (!strcmp(shim_feat_rows[f].sel, sel)) return feature_want(f, p);
	return 0;
}
// The feature queries Metal validates before it makes a texture or a render pipeline (simshim_features.h): asked of the
// device, then a cube array texture and a swizzled texture made, written and read back where the answer is YES (a NO
// stops the process inside Metal, so those are not made)
static void feature_query_tests(id<MTLDevice> dev, unsigned long p) {
	for (size_t f = 0; f < SHIM_FEAT_N; f++) {
		int want = feature_want(f, p), has = spi_bool(dev, shim_feat_rows[f].sel);
		CHECK(has == want, "feature query %s %d (want %d, profile %lu)", shim_feat_rows[f].sel, has, want, p);
	}
	if (feature_want_sel("supportsTextureCubeArray", p)) {
		MTLTextureDescriptor* td = [MTLTextureDescriptor new];
		td.textureType = MTLTextureTypeCubeArray;
		td.pixelFormat = MTLPixelFormatRGBA8Unorm;
		td.width = td.height = 4;
		td.arrayLength = 2;
		td.usage = MTLTextureUsageShaderRead;
		id<MTLTexture> t = [dev newTextureWithDescriptor:td];
		int bad = 0;
		if (t) {
			uint32_t px[16], back[16];
			for (int s = 0; s < 12; s++) {
				for (int i = 0; i < 16; i++) px[i] = 0xff000000u | (uint32_t)(s * 16 + i) << 8 | (uint32_t)s;
				[t replaceRegion:MTLRegionMake2D(0, 0, 4, 4) mipmapLevel:0 slice:s withBytes:px bytesPerRow:16 bytesPerImage:64];
			}
			for (int s = 0; s < 12; s++) {
				[t getBytes:back bytesPerRow:16 bytesPerImage:64 fromRegion:MTLRegionMake2D(0, 0, 4, 4) mipmapLevel:0 slice:s];
				for (int i = 0; i < 16; i++) bad += back[i] != (0xff000000u | (uint32_t)(s * 16 + i) << 8 | (uint32_t)s);
			}
		}
		CHECK(t && t.textureType == MTLTextureTypeCubeArray && t.arrayLength == 2 && bad == 0,
			"cube array texture 4x4, 2 cubes (12 slices), RGBA8: %s, %d of 192 texels wrong after replaceRegion/getBytes", t ? "made" : "nil", bad);
		id<MTLTexture> v = t ? [t newTextureViewWithPixelFormat:MTLPixelFormatRGBA8Unorm textureType:MTLTextureTypeCube
			levels:NSMakeRange(0, 1) slices:NSMakeRange(6, 6)] : nil;
		CHECK(v && v.textureType == MTLTextureTypeCube, "cube view of the second cube of a cube array: %s", v ? "made" : "nil");
	}
	if (feature_want_sel("supportsTextureSwizzle", p)) {
		MTLTextureDescriptor* td = [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:MTLPixelFormatRGBA8Unorm width:4 height:4 mipmapped:NO];
		td.swizzle = MTLTextureSwizzleChannelsMake(MTLTextureSwizzleBlue, MTLTextureSwizzleGreen, MTLTextureSwizzleRed, MTLTextureSwizzleOne);
		id<MTLTexture> t = [dev newTextureWithDescriptor:td];
		CHECK(t && t.swizzle.red == MTLTextureSwizzleBlue && t.swizzle.alpha == MTLTextureSwizzleOne,
			"swizzled texture (BGR1): %s", t ? "made" : "nil");
	}
}
#if TARGET_OS_IOS
// iOS 27.3 maps the public iOS feature sets to Apple families. Other platforms' sets map to family 0.
static void feature_set_tests(id<MTLDevice> dev, unsigned long host) {
	static const struct { unsigned long value; const char* name; int apple; } sets[] = {
#define IOS(f, v) { MTLFeatureSet_iOS_GPUFamily##f##_v##v, "iOS_GPUFamily" #f "_v" #v, f }
		IOS(1, 1), IOS(2, 1), IOS(1, 2), IOS(2, 2), IOS(3, 1), IOS(1, 3), IOS(2, 3), IOS(3, 2),
		IOS(1, 4), IOS(2, 4), IOS(3, 3), IOS(4, 1), IOS(1, 5), IOS(2, 5), IOS(3, 4), IOS(4, 2), IOS(5, 1),
#undef IOS
		// The iOS SDK marks the named constants unavailable.
		{ 10000, "macOS_GPUFamily1_v1", 0 }, { 10001, "macOS_GPUFamily1_v2", 0 },
		{ 10002, "macOS_ReadWriteTextureTier2", 0 }, { 10003, "macOS_GPUFamily1_v3", 0 },
		{ 10004, "macOS_GPUFamily1_v4", 0 }, { 10005, "macOS_GPUFamily2_v1", 0 },
		{ 30000, "tvOS_GPUFamily1_v1", 0 }, { 30001, "tvOS_GPUFamily1_v2", 0 },
		{ 30002, "tvOS_GPUFamily1_v3", 0 }, { 30003, "tvOS_GPUFamily2_v1", 0 },
		{ 30004, "tvOS_GPUFamily1_v4", 0 }, { 30005, "tvOS_GPUFamily2_v2", 0 },
	};
	for (size_t i = 0; i < sizeof(sets) / sizeof(*sets); i++) {
		int has = [dev supportsFeatureSet:(MTLFeatureSet)sets[i].value];
		int exp = sets[i].apple && top_apple(host) >= sets[i].apple;
		CHECK(has == exp, "supportsFeatureSet:%s %s (want %s, profile %lu)", sets[i].name,
			has ? "YES" : "NO", exp ? "YES" : "NO", host);
	}
}
#endif
// tier 2 from Apple6, as a real device
static MTLArgumentBuffersTier argbuf_tier(int apple) {
	return apple >= 6 ? MTLArgumentBuffersTier2 : MTLArgumentBuffersTier1;
}
static void family_tests(id<MTLDevice> dev) {
	unsigned long reply = spi_ul(dev, "simulatorHostFeatureProfile"), client = spi_ul(dev, "featureProfile");
	printf("INFO featureProfile: host %ld, client %ld\n", (long)reply, (long)client);
	const char* want = getenv("MTLPROBE_PROFILE");
	if (want && *want) CHECK(reply == strtoul(want, NULL, 0), "host feature profile %ld is MTLPROBE_PROFILE=%s", (long)reply, want);
	// from here on "host" is the profile this process answers (process_profile)
	unsigned long host = process_profile(reply);
	// a Mac profile is the family list's only: the iOS runtime's Metal has no limits for one (simshim keeps 1 there)
	unsigned long want_client = host >= 10000 ? 1 : host;
	CHECK(client == want_client, "client feature profile %ld is %s %ld", (long)client,
		host >= 10000 ? "MTLSimDriver's own for a Mac host profile:" : "the host's", (long)want_client);
	struct { long f; const char* n; } fams[] = {
		{ 1001, "Apple1" }, { 1002, "Apple2" }, { 1003, "Apple3" }, { 1004, "Apple4" }, { 1005, "Apple5" }, { 1006, "Apple6" },
		{ 1007, "Apple7" }, { 1008, "Apple8" }, { 1009, "Apple9" }, { 1010, "Apple10" }, { 1011, "Apple11" },
		{ 2001, "Mac1" }, { 2002, "Mac2" }, { 3001, "Common1" }, { 3002, "Common2" }, { 3003, "Common3" },
		{ 4001, "MacCatalyst1" }, { 4002, "MacCatalyst2" }, { 5001, "Metal3" }, { 5002, "Metal4" } };
	char got[512] = "", bad[512] = "";
	int nbad = 0;
	for (size_t i = 0; i < sizeof(fams) / sizeof(*fams); i++) {
		int has = [dev supportsFamily:(MTLGPUFamily)fams[i].f], exp = expect_family(host, fams[i].f);
		snprintf(got + strlen(got), sizeof got - strlen(got), " %s=%d", fams[i].n, has);
		if (has != exp && fams[i].f != 5002) { nbad++; snprintf(bad + strlen(bad), sizeof bad - strlen(bad), " %s=%d(want %d)", fams[i].n, has, exp); }
	}
	printf("INFO supportsFamily:%s\n", got);
	printf("INFO Metal4 %d (simshim's Metal 4 layer; want %d, not compared)\n", [dev supportsFamily:(MTLGPUFamily)5002], expect_family(host, 5002));
	CHECK(nbad == 0, "supportsFamily: every MTLGPUFamily for profile %ld%s%s", (long)host, nbad ? ": wrong" : "", bad);
#if TARGET_OS_IOS
	feature_set_tests(dev, host);
#endif
	int apple = top_apple(host), mac2 = host >= 10001 && host <= 10002, big = apple >= 4 || host >= 10000;
	MTLSize tg = dev.maxThreadsPerThreadgroup;
	// 1024 threads per dimension on an Apple4 or later GPU and on Macs (512 before), lowered to the host's (metalhostd: 1024x1024x64)
	CHECK(tg.width == (big ? 1024 : 512) && tg.height == tg.width, "maxThreadsPerThreadgroup %lux%lux%lu (a real device: %dx%dx%d, then the host's limit)",
		(unsigned long)tg.width, (unsigned long)tg.height, (unsigned long)tg.depth, big ? 1024 : 512, big ? 1024 : 512, big ? 1024 : 512);
	CHECK(dev.maxThreadgroupMemoryLength == (big ? 32768u : 16384u), "maxThreadgroupMemoryLength %lu (want %u)",
		(unsigned long)dev.maxThreadgroupMemoryLength, big ? 32768u : 16384u);
	// tier 2 from Apple6, as a real device
	MTLArgumentBuffersTier abt = argbuf_tier(apple);
	CHECK(dev.argumentBuffersSupport == abt, "argumentBuffersSupport tier %lu (want %lu)", (unsigned long)dev.argumentBuffersSupport + 1,
		(unsigned long)abt + 1);
	MTLTextureDescriptor* td = [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:MTLPixelFormatRGBA8Unorm width:4 height:4 mipmapped:NO];
	id<MTLTexture> rt = [dev newTextureWithDescriptor:td];
	MTLSamplerDescriptor* sd = [MTLSamplerDescriptor new];
	sd.supportArgumentBuffers = YES;
	id<MTLSamplerState> rs = [dev newSamplerStateWithDescriptor:sd];
	sd.minFilter = sd.magFilter = MTLSamplerMinMagFilterLinear;
	sd.sAddressMode = MTLSamplerAddressModeMirrorRepeat;
	id<MTLSamplerState> rs2 = [dev newSamplerStateWithDescriptor:sd];
	uint64_t trid = rt ? rt.gpuResourceID._impl : 0, srid = rs ? rs.gpuResourceID._impl : 0, srid2 = rs2 ? rs2.gpuResourceID._impl : 0;
	// what an app writes into a tier 2 argument buffer: the host's IDs (metalhostd's -uniqueIdentifier). A texture's is
	// never 0; sampler states are mtlvk's, shared by descriptor (the first descriptor anyone made holds index 0), so two
	// descriptors that differ name two IDs
	// (a tier 1 process keeps MTLSim's IDs, 0 for a texture: its argument buffers resolve none; checked below)
	if (abt == MTLArgumentBuffersTier2)
		CHECK(rt && rs && rs2 && trid && srid != srid2, "gpuResourceID: texture %#llx, sampler states %#llx and %#llx (two descriptors)",
			(unsigned long long)trid, (unsigned long long)srid, (unsigned long long)srid2);
	else
		printf("INFO gpuResourceID (tier 1: MTLSim's): texture %#llx, sampler states %#llx and %#llx\n", (unsigned long long)trid,
			(unsigned long long)srid, (unsigned long long)srid2);
	// A texture's ID is nonzero exactly where argument buffers are tier 2, which only a user-installed app reports: its
	// argument buffers and Metal 4 argument tables carry the ID (simshim.c shim_names_texture_ids, the one test that both
	// shim_rid_install and simshim_mtl4.m's getter take). Apple's client (profile 1, tier 1) reads MTLSimDriver's 0 on
	// every path, the Metal 4 getter included, which its renderers expect. int-3.5 cand3 named every process's texture
	// IDs: Home lost its icons' foreground layers.
	{
		char exe[1024];
		int user = user_app(exe, sizeof exe), t2 = abt == MTLArgumentBuffersTier2;
		CHECK(rt && (t2 ? trid != 0 : trid == 0) && (user || !t2), "texture gpuResourceID %#llx (want %s)", (unsigned long long)trid,
			!user ? "0: Apple's client process, tier 1, as MTLSimDriver answers" :
			t2 ? "nonzero: a user app's tier 2 argument buffers and Metal 4 tables name it" : "0: a tier 1 user app");
	}
	// libsimshim's linked-function client (simshim_link.m) is a user app's only: in Apple's client processes no link
	// hook stands on MTLSimDevice (in every process, it took the foreground layers off Home's app icons: int-3.5 cand3).
	// Asked of libsimshim's own image: MTLSimDriver only declares the two serializers (a protocol's method list, no
	// implementations), so MTLSimDevice's come from another image, which the line names.
	{
		char exe[1024];
		const char* lk = getenv("X86SIM_LINK");
		int user = user_app(exe, sizeof exe), want_shim = user && !(lk && !strcmp(lk, "0"));
		const struct mach_header* shim = NULL;
		for (uint32_t i = 0, n = _dyld_image_count(); i < n && !shim; i++) {
			const char* nm = _dyld_get_image_name(i);
			const char* base = nm ? strrchr(nm, '/') : NULL;
			if (base && !strcmp(base + 1, "libsimshim.dylib"))
				shim = _dyld_get_image_header(i);
		}
		static const char* const link_sels[] = { "serializeRenderPipelineDescriptor:", "serializeComputePipelineDescriptor:",
			"newRenderPipelineWithDescriptor:vertexVariant:fragmentVariant:errorMessage:",
			"newComputePipelineWithDescriptor:variant:errorMessage:" };
		Class sdev = objc_getClass("MTLSimDevice");
		for (size_t i = 0; sdev && i < sizeof link_sels / sizeof *link_sels; i++) {
			Method m = class_getInstanceMethod(sdev, sel_registerName(link_sels[i]));
			Dl_info mi = { 0 };
			int found = m && dladdr((const void*)method_getImplementation(m), &mi);
			int in_shim = found && shim && mi.dli_fbase == (const void*)shim;
			CHECK(m && in_shim == want_shim, "-[MTLSimDevice %s] is in %s (want %s)", link_sels[i],
				!m ? "no image (missing)" : !found ? "an unknown image" : mi.dli_fname, want_shim ?
				"libsimshim: a user app carries linked functions" : "not libsimshim: Apple's client process keeps Apple's own");
		}
	}
	MTLReadWriteTextureTier rwt = apple >= 4 ? MTLReadWriteTextureTier2 : MTLReadWriteTextureTierNone;
	CHECK(dev.readWriteTextureSupport == rwt, "readWriteTextureSupport %lu (want %lu: tier 2 from Apple4)", (unsigned long)dev.readWriteTextureSupport,
		(unsigned long)rwt);
	// Apple4 or Mac2, native and translation (simshim_features.h): translation orders a group at one sample
	int rog = feature_want_sel("areRasterOrderGroupsSupported", host);
	CHECK(dev.rasterOrderGroupsSupported == rog, "rasterOrderGroupsSupported %d (want %d: Apple4 or Mac2)", dev.rasterOrderGroupsSupported, rog);
	// image cube arrays: Apple3 or Mac2 (Metal's feature set tables); Godot refuses to start without them
	int cube = [dev supportsFamily:MTLGPUFamilyApple3] || [dev supportsFamily:MTLGPUFamilyMac2];
	CHECK(cube == (apple >= 3 || mac2), "cube arrays (Apple3 or Mac2): %d", cube);
	probe_offers = host_offers(dev);
	printf("INFO the host's GPU offers %#x\n", probe_offers);
	feature_query_tests(dev, host);
	printf("INFO name=\"%s\" maxBufferLength=%lu maxArgumentBufferSamplerCount=%lu programmableSamplePositions=%d depth24Stencil8=%d "
		"msaa4=%d barycentrics=%d functionPointers=%d dynamicLibraries=%d raytracing=%d float32Filtering=%d bc=%d queryLOD=%d "
		"pullModel=%d\n", dev.name.UTF8String, (unsigned long)dev.maxBufferLength, (unsigned long)dev.maxArgumentBufferSamplerCount,
		dev.programmableSamplePositionsSupported, (int)spi_ul(dev, "isDepth24Stencil8PixelFormatSupported"), [dev supportsTextureSampleCount:4],
		dev.supportsShaderBarycentricCoordinates, dev.supportsFunctionPointers, dev.supportsDynamicLibraries, dev.supportsRaytracing,
		dev.supports32BitFloatFiltering, dev.supportsBCTextureCompression, dev.supportsQueryTextureLOD, dev.supportsPullModelInterpolation);
}

// --- mtlprobe features [<check>...]: the live half of tests/metal/coverage/apicov-features.txt. A GPU family the
// process is told it has must mean each feature in it works, or fails the way the API allows (nil and an NSError, NO
// from a query), never an abort. Prints the families ("FAMILY"), every feature query, public and Metal's own
// ("QUERY"), then runs each entry-point check of a claimed feature. Each check prints "FEATURE <name> begin" before it
// does anything, and "FEATURE <name> calling -[Class sel]" before an entry point that may abort, so when the process
// dies the last line names the check and the call. Results: ok, refused (nil, nil and an NSError, or a query's NO: the
// API's own way), missing (the object does not answer the selector), skipped (the family or query is not claimed),
// exception. The checks that abort on the iOS 27.3 runtime today run last (lossy-texture in a process that claims
// Apple8, mesh-pipeline, tile-pipeline, icb without libsimshim's simshim_icb.m, sparse). Name checks to run only those, e.g. to go past one that aborts:
//   mtlprobe features                      every check, in the order below
//   mtlprobe features families queries     the read-backs only
//   mtlprobe features icb sparse           just those two
// The families each check needs are apicov-features.txt's (Apple's Metal feature set tables). Every class here is
// looked up by name: the runtime's Metal lacks some the SDK has (MTLIOCommandQueueDescriptor), and a direct
// reference would keep mtlprobe from loading at all.
#define FCLS(n) ((Class)objc_getClass(#n))

static const char feat_compute_source[] =
	"#include <metal_stdlib>\n"
	"using namespace metal;\n"
	"kernel void feat_fill(device uint* out [[buffer(0)]], uint i [[thread_position_in_grid]]) { out[i] = i + 1; }\n"
	"kernel void feat_fill3(device uint* out [[buffer(0)]], uint3 i [[thread_position_in_grid]], uint3 g [[threads_per_grid]],\n"
	"\tuint3 t [[threads_per_threadgroup]]) {\n"
	"\tout[(i.z * g.y + i.y) * g.x + i.x] = ((i.z * g.y + i.y) * g.x + i.x + 1) | (t.x * t.y * t.z) << 16;\n"
	"}\n";

// raster order groups, layered rendering and viewport arrays: a full-target triangle per instance (8x8 targets)
static const char feat_render_source[] =
	"#include <metal_stdlib>\n"
	"using namespace metal;\n"
	"struct FeatV { float4 pos [[position]]; uint k [[flat]]; };\n"
	"static float4 feat_corner(uint v) { return float4(float2((v << 1) & 2, v & 2) * 2.0 - 1.0, 0.5, 1.0); }\n"
	"vertex FeatV feat_rog_vertex(uint v [[vertex_id]], uint k [[instance_id]]) { return FeatV{ feat_corner(v), k }; }\n"
	"fragment float4 feat_rog_fragment(FeatV in [[stage_in]], device uint* acc [[buffer(0), raster_order_group(0)]]) {\n"
	"\tuint i = uint(in.pos.y) * 8u + uint(in.pos.x);\n"
	"\tacc[i] = acc[i] * 3u + in.k + 1u;\n"
	"\treturn float4(1.0);\n"
	"}\n"
	"struct FeatLayerV { float4 pos [[position]]; uint k [[flat]]; uint layer [[render_target_array_index]]; };\n"
	"vertex FeatLayerV feat_layer_vertex(uint v [[vertex_id]], uint k [[instance_id]]) { return FeatLayerV{ feat_corner(v), k, k }; }\n"
	"struct FeatViewV { float4 pos [[position]]; uint k [[flat]]; uint vp [[viewport_array_index]]; };\n"
	"vertex FeatViewV feat_view_vertex(uint v [[vertex_id]], uint k [[instance_id]]) { return FeatViewV{ feat_corner(v), k, k }; }\n"
	"fragment float4 feat_k_fragment(FeatV in [[stage_in]]) { return in.k ? float4(0, 1, 0, 1) : float4(1, 0, 0, 1); }\n"
	"vertex float4 feat_depth_vertex(uint v [[vertex_id]]) { return feat_corner(v); }\n"
	"struct FeatDepth { float d [[depth(any)]]; };\n"
	"fragment FeatDepth feat_depth_fragment(uint s [[sample_id]]) { return FeatDepth{ 0.125 * float(s + 1u) }; }\n";

static const char feat_mesh_source[] =
	"#include <metal_stdlib>\n"
	"using namespace metal;\n"
	"struct FeatPayload { uint n; };\n"
	"struct FeatVertex { float4 position [[position]]; };\n"
	"using FeatMesh = metal::mesh<FeatVertex, void, 3, 1, metal::topology::triangle>;\n"
	"[[object]] void feat_object(object_data FeatPayload& p [[payload]], mesh_grid_properties g) {\n"
	"\tp.n = 1;\n"
	"\tg.set_threadgroups_per_grid(uint3(1, 1, 1));\n"
	"}\n"
	"[[mesh]] void feat_mesh(FeatMesh m, const object_data FeatPayload& p [[payload]], uint t [[thread_index_in_threadgroup]]) {\n"
	"\tif (t == 0 && p.n) {\n"
	"\t\tm.set_primitive_count(1);\n"
	"\t\tm.set_vertex(0, FeatVertex{ float4(-1, -1, 0, 1) });\n"
	"\t\tm.set_vertex(1, FeatVertex{ float4(1, -1, 0, 1) });\n"
	"\t\tm.set_vertex(2, FeatVertex{ float4(-1, 1, 0, 1) });\n"
	"\t\tm.set_index(0, 0);\n"
	"\t\tm.set_index(1, 1);\n"
	"\t\tm.set_index(2, 2);\n"
	"\t}\n"
	"}\n"
	"fragment float4 feat_mesh_fragment() { return float4(1, 0, 0, 1); }\n";

// the tile function of feat_tile_pixels: colour attachment 0 (the implicit imageblock) from its own value, k and the
// pixel's position in its tile
static const char feat_tile_source[] =
	"#include <metal_stdlib>\n"
	"using namespace metal;\n"
	"struct FeatIB { float4 color [[color(0)]]; };\n"
	"kernel void feat_tile(imageblock<FeatIB, imageblock_layout_implicit> img, ushort2 lid [[thread_position_in_threadgroup]],\n"
	"\tconstant float4& k [[buffer(0)]]) {\n"
	"\tFeatIB v = img.read(lid);\n"
	"\tFeatIB o;\n"
	"\to.color = float4(v.color.g + k.r, float(lid.x * 4u + lid.y % 4u) / 255.0, v.color.r + k.b, v.color.a);\n"
	"\timg.write(o, lid);\n"
	"}\n";

// a tile function with an explicit imageblock of 16 bytes: a pipeline of it and one BGRA8Unorm attachment has 24 bytes a
// sample, the colour's 4, then the struct from byte 8 (tests/metal/native/tile_client.md)
static const char feat_tile_struct_source[] =
	"#include <metal_stdlib>\n"
	"using namespace metal;\n"
	"struct FeatEx { half4 a; uint n; float z; };\n"
	"kernel void feat_tile_struct(imageblock<FeatEx, imageblock_layout_explicit> img,\n"
	"\tushort2 lid [[thread_position_in_threadgroup]]) {\n"
	"\tthreadgroup_imageblock FeatEx* d = img.data(lid);\n"
	"\td->a = half4(d->a.wzyx);\n"
	"\td->n = d->n + lid.x;\n"
	"\td->z = d->z * 2.0;\n"
	"}\n";

static const char feat_fp_source[] =
	"#include <metal_stdlib>\n"
	"using namespace metal;\n"
	"[[visible]] int feat_visible(int x) { return x + 1; }\n"
	"kernel void feat_fp(device int* out [[buffer(0)]], visible_function_table<int(int)> table [[buffer(1)]],\n"
	"\tuint i [[thread_position_in_grid]]) { out[i] = table[0](int(i)); }\n";
// two visible functions of the kernel's own source, both linked, picked per thread: the compiler keeps the table call
// (with one function it can resolve table[0] at compile time), and the simulator's module of the kernel defines both
// functions too (tests/metal/native/batch.py linked_modules)
static const char feat_fp2_source[] =
	"#include <metal_stdlib>\n"
	"using namespace metal;\n"
	"[[visible]] int feat_visible(int x) { return x + 1; }\n"
	"[[visible]] int feat_twice(int x) { return x * 2; }\n"
	"kernel void feat_fp2(device int* out [[buffer(0)]], visible_function_table<int(int)> table [[buffer(1)]],\n"
	"\tuint i [[thread_position_in_grid]]) { out[i] = table[i & 1](int(i)); }\n";

struct feat_ctx {
	id<MTLDevice> dev;
	id<MTLCommandQueue> q;
	int ran, wrong, icb_wrong, output_wrong;
};

static void feat_say(const char* name, const char* fmt, ...) __attribute__((format(printf, 2, 3)));
static void feat_say(const char* name, const char* fmt, ...) {
	va_list ap;
	va_start(ap, fmt);
	printf("FEATURE %s ", name);
	vprintf(fmt, ap);
	printf("\n");
	fflush(stdout);
	va_end(ap);
}
static const char* feat_err(NSError* e) { return e ? e.localizedDescription.UTF8String : "nil, no NSError"; }
// before an entry point that may abort: the class that answers it
static void feat_calling(const char* name, id o, const char* sel) {
	feat_say(name, "calling -[%s %s]", o ? object_getClassName(o) : "nil", sel);
}
static int feat_responds(const char* name, id o, const char* sel) {
	if ([o respondsToSelector:sel_registerName(sel)]) return 1;
	feat_say(name, "missing: -[%s %s]", o ? object_getClassName(o) : "nil", sel);
	return 0;
}
static id<MTLLibrary> feat_library(const char* name, id<MTLDevice> dev, const char* src) {
	NSError* err = nil;
	feat_calling(name, dev, "newLibraryWithSource:options:error:");
	id<MTLLibrary> lib = [dev newLibraryWithSource:[NSString stringWithUTF8String:src] options:nil error:&err];
	if (!lib) feat_say(name, "refused: library: %s", feat_err(err));
	return lib;
}
static id<MTLFunction> feat_function(const char* name, id<MTLLibrary> lib, NSString* fn) {
	id<MTLFunction> f = [lib newFunctionWithName:fn];
	if (!f) feat_say(name, "refused: no function %s in the library (%s)", fn.UTF8String,
		[lib.functionNames componentsJoinedByString:@","].UTF8String);
	return f;
}
static int feat_wait(const char* name, id<MTLCommandBuffer> cb) {
	feat_calling(name, cb, "commit");
	[cb commit];
	[cb waitUntilCompleted];
	if (cb.status != MTLCommandBufferStatusCompleted) {
		feat_say(name, "refused: command buffer status %lu: %s", (unsigned long)cb.status, feat_err(cb.error));
		return 0;
	}
	return 1;
}
static id<MTLTexture> feat_target(id<MTLDevice> dev, MTLStorageMode sm) {
	MTLTextureDescriptor* td = [FCLS(MTLTextureDescriptor) texture2DDescriptorWithPixelFormat:MTLPixelFormatBGRA8Unorm width:64 height:64
		mipmapped:NO];
	td.usage = MTLTextureUsageRenderTarget | MTLTextureUsageShaderRead;
	td.storageMode = sm;
	return [dev newTextureWithDescriptor:td];
}

// families
static const struct { long f; const char* n; } feat_families[] = {
	{ 1001, "Apple1" }, { 1002, "Apple2" }, { 1003, "Apple3" }, { 1004, "Apple4" }, { 1005, "Apple5" }, { 1006, "Apple6" },
	{ 1007, "Apple7" }, { 1008, "Apple8" }, { 1009, "Apple9" }, { 1010, "Apple10" }, { 2002, "Mac2" },
	{ 3001, "Common1" }, { 3002, "Common2" }, { 3003, "Common3" }, { 5001, "Metal3" }, { 5002, "Metal4" } };
static void feat_print_families(struct feat_ctx* c) {
	printf("INFO features: device %s (%s), featureProfile host %ld client %ld\n", c->dev.name.UTF8String, object_getClassName(c->dev),
		(long)spi_ul(c->dev, "simulatorHostFeatureProfile"), (long)spi_ul(c->dev, "featureProfile"));
	for (size_t i = 0; i < sizeof(feat_families) / sizeof(*feat_families); i++) {
		printf("FAMILY %s ", feat_families[i].n);
		fflush(stdout);
		printf("%d\n", [c->dev supportsFamily:(MTLGPUFamily)feat_families[i].f]);
	}
	fflush(stdout);
}

// queries: the public ones an app asks, then the _MTLDevice ones Metal asks itself (apicov-features.txt's "metal")
enum { FQ_BOOL, FQ_UINT, FQ_BOOL_ARG };
static const struct { const char* sel; int kind; NSUInteger arg; } feat_queries[] = {
	{ "supportsRaytracing", FQ_BOOL, 0 }, { "supportsRaytracingFromRender", FQ_BOOL, 0 },
	{ "supportsFunctionPointers", FQ_BOOL, 0 }, { "supportsFunctionPointersFromRender", FQ_BOOL, 0 },
	{ "supportsDynamicLibraries", FQ_BOOL, 0 }, { "supportsRenderDynamicLibraries", FQ_BOOL, 0 },
	{ "supportsShaderBarycentricCoordinates", FQ_BOOL, 0 }, { "supportsPullModelInterpolation", FQ_BOOL, 0 },
	{ "supportsQueryTextureLOD", FQ_BOOL, 0 }, { "supports32BitMSAA", FQ_BOOL, 0 }, { "supports32BitFloatFiltering", FQ_BOOL, 0 },
	{ "supportsBCTextureCompression", FQ_BOOL, 0 }, { "supportsPrimitiveMotionBlur", FQ_BOOL, 0 },
	{ "areRasterOrderGroupsSupported", FQ_BOOL, 0 }, { "areProgrammableSamplePositionsSupported", FQ_BOOL, 0 },
	{ "argumentBuffersSupport", FQ_UINT, 0 }, { "readWriteTextureSupport", FQ_UINT, 0 },
	{ "supportsVertexAmplificationCount:", FQ_BOOL_ARG, 2 }, { "supportsRasterizationRateMapWithLayerCount:", FQ_BOOL_ARG, 1 },
	{ "supportsPlacementSparse", FQ_BOOL, 0 }, { "sparseTileSizeInBytes", FQ_UINT, 0 },
	// Metal's own
	{ "supportsLossyCompression", FQ_BOOL, 0 }, { "supportsMeshShaders", FQ_BOOL, 0 }, { "supportsTileShaders", FQ_BOOL, 0 },
	{ "supportsImageBlocks", FQ_BOOL, 0 }, { "supportsRasterOrderGroups", FQ_BOOL, 0 },
	{ "supportsNonUniformThreadgroupSize", FQ_BOOL, 0 }, { "supportsGFXIndirectCommandBuffers", FQ_BOOL, 0 },
	{ "supportsCMPIndirectCommandBuffers", FQ_BOOL, 0 }, { "supportsMSAADepthResolve", FQ_BOOL, 0 },
	{ "supportsMSAADepthResolveFilter", FQ_BOOL, 0 },
	{ "supportsTextureCubeArray", FQ_BOOL, 0 }, { "supportsTextureSwizzle", FQ_BOOL, 0 }, { "supportsTessellation", FQ_BOOL, 0 },
	{ "supportsLayeredRendering", FQ_BOOL, 0 }, { "supportsViewportAndScissorArray", FQ_BOOL, 0 },
	{ "supportsStencilFeedback", FQ_BOOL, 0 }, { "supportsSparseTextures", FQ_BOOL, 0 }, { "supportsAtomicFloat", FQ_BOOL, 0 },
	{ "supportsSIMDGroupMatrix", FQ_BOOL, 0 }, { "supportsAtomicUlongVoidMinMax", FQ_BOOL, 0 },
	{ "supportsMemorylessRenderTargets", FQ_BOOL, 0 } };
static void feat_print_queries(struct feat_ctx* c) {
	for (size_t i = 0; i < sizeof(feat_queries) / sizeof(*feat_queries); i++) {
		const char* sel = feat_queries[i].sel;
		SEL s = sel_registerName(sel);
		printf("QUERY %s ", sel);   // the name first: a query that aborts is named by the last line
		fflush(stdout);
		if (![c->dev respondsToSelector:s]) {
			printf("missing\n");
			continue;
		}
		@try {
			switch (feat_queries[i].kind) {
			case FQ_BOOL: printf("%d\n", ((BOOL (*)(id, SEL))objc_msgSend)(c->dev, s)); break;
			case FQ_UINT: printf("%lu\n", (unsigned long)((NSUInteger (*)(id, SEL))objc_msgSend)(c->dev, s)); break;
			default:
				printf("%d (%lu)\n", ((BOOL (*)(id, SEL, NSUInteger))objc_msgSend)(c->dev, s, feat_queries[i].arg),
					(unsigned long)feat_queries[i].arg);
			}
		} @catch (NSException* e) {
			printf("exception %s: %s\n", e.name.UTF8String, e.reason.UTF8String);
		}
	}
	fflush(stdout);
}

// --- respond: libsimshim's truthful respondsToSelector: (host/simshim/compat/simshim_respond.h). On each live object
// (the device, a command buffer, a render, compute and blit encoder, a parallel encoder and its render encoder, an
// argument encoder, a heap, a compute and a render pipeline state) and for each method of the table the object's class
// inherits: -respondsToSelector:, and +instancesRespondToSelector: of its class, against what they should be. NO while
// the method the class runs is still the runtime's stub (the entry's class's own method, in that class's image), in a
// user-installed app; YES once anything else implements it, and in any other process (libsimshim leaves a system
// process's answers alone; this probe runs as a launchd job unless it was installed as an app). A wrapper of Metal's
// validation layers (MTL_DEBUG_LAYER=1: MTLDebugDevice, MTLDebugRenderCommandEncoder, ...) answers, for a method its
// class has, as the object it wraps (-baseObject). Then methods that stay YES: implemented ones, and ones that raise or
// abort only on some paths (an attributeStride setter, -accelerationStructureSizesWithDescriptor:). Then
// -supportsPlacementSparse of the device itself (a wrapper lacks it: MetalTools does not have it), which must answer
// YES exactly when the device makes a placement sparse buffer (Metal 4: what mtlvk offers). One
// line each:
//   RESPOND <class> <selector> <respondsToSelector:> <instancesRespondToSelector: or -> want <0|1> (<why>) ok|WRONG
// respond-debug runs "features respond" in a child process with MTL_DEBUG_LAYER=1.
static int resp_same_image(const void* a, const void* b) {
	Dl_info x, y;
	return dladdr(a, &x) && dladdr(b, &y) && x.dli_fbase && x.dli_fbase == y.dli_fbase;
}
static id resp_unwrap(id o) {
	SEL b = sel_registerName("baseObject");
	for (int i = 0; i < 8 && o && [o respondsToSelector:b]; i++) {
		id in = ((id (*)(id, SEL))objc_msgSend)(o, b);
		if (!in || in == o) break;
		o = in;
	}
	return o;
}
// the method c runs for sel is still the runtime's stub of an entry c inherits: its entry, else NULL
static const struct shim_resp_stub* resp_stub_of(Class c, SEL sel) {
	for (size_t e = 0; e < SHIM_RESP_N; e++) {
		if (strcmp(shim_resp_stubs[e].sel, sel_getName(sel)) != 0) continue;
		Class ec = objc_getClass(shim_resp_stubs[e].cls);
		if (!ec || ![c isSubclassOfClass:ec]) continue;
		Method m = class_getInstanceMethod(ec, sel);
		IMP stub = m ? method_getImplementation(m) : NULL;
		if (stub && class_getMethodImplementation(c, sel) == stub && resp_same_image((const void*)stub, (__bridge const void*)ec))
			return &shim_resp_stubs[e];
	}
	return NULL;
}
static int resp_line(id o, const char* sel, int want, int inst, const char* why) {
	SEL s = sel_registerName(sel);
	int has = [o respondsToSelector:s], ok = has == want;
	int ih = inst ? [object_getClass(o) instancesRespondToSelector:s] : -1;
	if (inst) ok &= ih == want;
	char is[4] = "-";
	if (inst) snprintf(is, sizeof is, "%d", ih);
	printf("RESPOND %s %s %d %s want %d (%s) %s\n", object_getClassName(o), sel, has, is, want, why, ok ? "ok" : "WRONG");
	return !ok;
}
// every method of the table o's class (or the class of the object it wraps) inherits, then the ones that stay YES
static int resp_object(id o, int user, const char* const* stay) {
	if (!o) return 0;
	id base = resp_unwrap(o);
	int wrapped = base != o, wrong = 0;
	Class bc = object_getClass(base), oc = object_getClass(o);
	const char* seen[SHIM_RESP_N];
	size_t nseen = 0;
	for (size_t e = 0; e < SHIM_RESP_N; e++) {
		Class ec = objc_getClass(shim_resp_stubs[e].cls);
		if (!ec || ![bc isSubclassOfClass:ec]) continue;
		const char* sel = shim_resp_stubs[e].sel;
		size_t k = 0;
		while (k < nseen && strcmp(seen[k], sel)) k++;
		if (k < nseen) continue;
		seen[nseen++] = sel;
		SEL s = sel_registerName(sel);
		const struct shim_resp_stub* st = resp_stub_of(bc, s);
		int base_want = class_respondsToSelector(bc, s) && !(user && st);
		char why[160];
		snprintf(why, sizeof why, "%s%s", st ? (st->kind == 'r' ? "the stub raises" : "the stub aborts") : "implemented",
			wrapped ? ", wraps one" : "");
		int want = wrapped ? class_respondsToSelector(oc, s) && (user ? base_want : 1) : base_want;
		wrong += resp_line(o, sel, want, !wrapped, why);
	}
	for (int i = 0; stay && stay[i]; i++)
		wrong += resp_line(o, stay[i], wrapped ? class_respondsToSelector(oc, sel_registerName(stay[i])) : 1, !wrapped, "stays");
	return wrong;
}
static int feat_respond(struct feat_ctx* c) {
	char exe[1024];
	int user = user_app(exe, sizeof exe), wrong = 0;
	printf("RESPOND process: %s; device %s\n", user ? "a user-installed app: the table's stubs answer NO" :
		"not a user-installed app: answers as Apple's runtime gives them", object_getClassName(c->dev));
	static const char* const dev_stay[] = { "newBufferWithLength:options:", "newRenderPipelineStateWithDescriptor:error:",
		"supportsPlacementSparse", "accelerationStructureSizesWithDescriptor:", "heapAccelerationStructureSizeAndAlignWithSize:",
		"minimumLinearTextureAlignmentForPixelFormat:", NULL };
	static const char* const render_stay[] = { "setVertexBuffer:offset:atIndex:", "setVertexBuffer:offset:attributeStride:atIndex:",
		"drawPrimitives:vertexStart:vertexCount:", NULL };
	static const char* const compute_stay[] = { "setBuffer:offset:atIndex:", "setBuffer:offset:attributeStride:atIndex:",
		"dispatchThreads:threadsPerThreadgroup:", NULL };
	static const char* const blit_stay[] = { "copyFromBuffer:sourceOffset:toBuffer:destinationOffset:size:", NULL };
	static const char* const cb_stay[] = { "commit", "accelerationStructureCommandEncoder", NULL };
	static const char* const argenc_stay[] = { "setBuffer:offset:atIndex:", "setAccelerationStructure:atIndex:", NULL };
	static const char* const heap_stay[] = { "newBufferWithLength:options:", NULL };
	static const char* const pso_stay[] = { "maxTotalThreadsPerThreadgroup", NULL };
	@try {
		wrong += resp_object(c->dev, user, dev_stay);
		// asked of the device itself: MetalTools' wrappers (iOS 27.3) lack it. The answer must be true: YES exactly when
		// the device makes a placement sparse buffer. With Metal 4 installed, simshim_mtl4.m answers what mtlvk offers;
		// without it, respond.c's NO stands and the device has no such buffer either.
		id base = resp_unwrap(c->dev);
		SEL ps = sel_registerName("supportsPlacementSparse");
		int v = [base respondsToSelector:ps] ? ((BOOL (*)(id, SEL))objc_msgSend)(base, ps) : -1;
		int want = 0;
		if ([base respondsToSelector:@selector(newBufferWithLength:options:placementSparsePageSize:)])
			@autoreleasepool {
				want = [(id<MTLDevice>)base newBufferWithLength:65536 options:MTLResourceStorageModePrivate
					placementSparsePageSize:MTLSparsePageSize16] != nil;
			}
		printf("RESPOND %s supportsPlacementSparse = %d want %d (%s) %s\n", object_getClassName(base), v, want,
			want ? "it makes a placement sparse buffer" : "it makes no placement sparse buffer", v == want ? "ok" : "WRONG");
		wrong += v != want;
		id<MTLTexture> t = feat_target(c->dev, MTLStorageModePrivate);
		id<MTLCommandBuffer> cb = [c->q commandBuffer];
		wrong += resp_object(cb, user, cb_stay);
		id<MTLRenderCommandEncoder> re = [cb renderCommandEncoderWithDescriptor:rpass(t, MTLClearColorMake(0, 0, 0, 1))];
		wrong += resp_object(re, user, render_stay);
		[re endEncoding];
		id<MTLComputeCommandEncoder> ce = [cb computeCommandEncoder];
		wrong += resp_object(ce, user, compute_stay);
		[ce endEncoding];
		id<MTLBlitCommandEncoder> be = [cb blitCommandEncoder];
		wrong += resp_object(be, user, blit_stay);
		[be endEncoding];
		id<MTLParallelRenderCommandEncoder> pe = [cb parallelRenderCommandEncoderWithDescriptor:rpass(t, MTLClearColorMake(0, 0, 0, 1))];
		wrong += resp_object(pe, user, NULL);
		id<MTLRenderCommandEncoder> sub = [pe renderCommandEncoder];
		wrong += resp_object(sub, user, render_stay);
		[sub endEncoding];
		[pe endEncoding];
		MTLArgumentDescriptor* ad = [FCLS(MTLArgumentDescriptor) argumentDescriptor];
		ad.dataType = MTLDataTypePointer;
		ad.index = 0;
		wrong += resp_object([c->dev newArgumentEncoderWithArguments:@[ ad ]], user, argenc_stay);
		MTLHeapDescriptor* hd = [FCLS(MTLHeapDescriptor) new];
		hd.size = 1 << 20;
		hd.storageMode = MTLStorageModePrivate;
		wrong += resp_object([c->dev newHeapWithDescriptor:hd], user, heap_stay);
		NSError* err = nil;
		id<MTLLibrary> lib = [c->dev newLibraryWithSource:[NSString stringWithUTF8String:feat_compute_source] options:nil error:&err];
		id<MTLFunction> f = [lib newFunctionWithName:@"feat_fill"];
		id<MTLComputePipelineState> cp = f ? [c->dev newComputePipelineStateWithFunction:f error:&err] : nil;
		if (!cp) printf("RESPOND compute pipeline: %s\n", feat_err(err));
		wrong += resp_object(cp, user, pso_stay);
		id<MTLLibrary> rl = [c->dev newLibraryWithSource:[NSString stringWithUTF8String:probe_metal_source] options:nil error:&err];
		id<MTLRenderPipelineState> rp = rl ? rpipe(c->dev, rl, @"tri_vs", @"color_fs", MTLPixelFormatBGRA8Unorm, MTLPixelFormatInvalid, 1, nil, NO) : nil;
		if (!rp) printf("RESPOND render pipeline: %s\n", feat_err(err));
		wrong += resp_object(rp, user, NULL);
	} @catch (NSException* e) {
		printf("RESPOND exception: %s: %s WRONG\n", e.name.UTF8String, e.reason.UTF8String);
		wrong++;
	}
	printf("RESPOND summary: %d wrong\n", wrong);
	return wrong;
}
static int feat_respond_debug(const char* self) {
	extern char** environ;
	extern int x86sim_posix_spawn(pid_t*, const char*, const void*, const void*, char* const[], char* const[]) __asm("_posix_spawn");
	char path[1024];
	uint32_t psize = sizeof path;
	if (_NSGetExecutablePath(path, &psize) != 0) snprintf(path, sizeof path, "%s", self);
	size_t n = 0;
	while (environ[n]) n++;
	char** env = calloc(n + 2, sizeof *env);
	for (size_t i = 0, j = 0; i < n; i++)
		if (strncmp(environ[i], "MTL_DEBUG_LAYER=", 16)) env[j++] = environ[i];
	for (n = 0; env[n]; n++) {}
	env[n] = "MTL_DEBUG_LAYER=1";
	char* args[] = { path, "features", "respond", NULL };
	printf("RESPOND respond-debug: %s features respond, with MTL_DEBUG_LAYER=1\n", path);
	fflush(stdout);
	pid_t pid = 0;
	int status = -1, rc = x86sim_posix_spawn(&pid, path, NULL, NULL, args, env);
	if (rc == 0) waitpid(pid, &status, 0);
	free(env);
	int ok = rc == 0 && WIFEXITED(status) && WEXITSTATUS(status) == 0;
	printf("RESPOND respond-debug: child %d exit %d (spawn %d) %s\n", pid, WIFEXITED(status) ? WEXITSTATUS(status) : -1, rc,
		ok ? "ok" : "WRONG");
	return !ok;
}

// --- entry points (in the order they run)
static void feat_memoryless(struct feat_ctx* c, const char* name) {
	feat_calling(name, c->dev, "newTextureWithDescriptor: (memoryless BGRA8 64x64 render target)");
	id<MTLTexture> t = feat_target(c->dev, MTLStorageModeMemoryless);
	if (!t) { feat_say(name, "refused: newTextureWithDescriptor: nil"); return; }
	MTLRenderPassDescriptor* p = [FCLS(MTLRenderPassDescriptor) renderPassDescriptor];
	p.colorAttachments[0].texture = t;
	p.colorAttachments[0].loadAction = MTLLoadActionClear;
	p.colorAttachments[0].storeAction = MTLStoreActionDontCare;
	id<MTLCommandBuffer> cb = [c->q commandBuffer];
	feat_calling(name, cb, "renderCommandEncoderWithDescriptor: (into the memoryless texture)");
	id<MTLRenderCommandEncoder> re = [cb renderCommandEncoderWithDescriptor:p];
	if (!re) { feat_say(name, "refused: render encoder nil"); return; }
	[re endEncoding];
	if (feat_wait(name, cb)) feat_say(name, "ok: %s storageMode %lu, a render pass into it completed", object_getClassName(t), (unsigned long)t.storageMode);
}

static void feat_cube_array(struct feat_ctx* c, const char* name) {
	MTLTextureDescriptor* td = [FCLS(MTLTextureDescriptor) new];
	td.textureType = MTLTextureTypeCubeArray;
	td.pixelFormat = MTLPixelFormatRGBA8Unorm;
	td.width = td.height = 4;
	td.arrayLength = 2;
	td.usage = MTLTextureUsageShaderRead;
	feat_calling(name, c->dev, "newTextureWithDescriptor: (cube array 4x4, 2 cubes)");
	id<MTLTexture> t = [c->dev newTextureWithDescriptor:td];
	if (!t) feat_say(name, "refused: newTextureWithDescriptor: nil");
	else feat_say(name, "ok: %s textureType %lu arrayLength %lu", object_getClassName(t), (unsigned long)t.textureType, (unsigned long)t.arrayLength);
}

static void feat_dispatch_threads(struct feat_ctx* c, const char* name) {
	id<MTLLibrary> lib = feat_library(name, c->dev, feat_compute_source);
	id<MTLFunction> f = lib ? feat_function(name, lib, @"feat_fill") : nil;
	if (!f) return;
	NSError* err = nil;
	feat_calling(name, c->dev, "newComputePipelineStateWithFunction:error:");
	id<MTLComputePipelineState> p = [c->dev newComputePipelineStateWithFunction:f error:&err];
	if (!p) { feat_say(name, "refused: pipeline: %s", feat_err(err)); return; }
	enum { N = 100, PAD = 28 };   // 100 threads in groups of 32: the last group is partial
	id<MTLBuffer> out = [c->dev newBufferWithLength:(N + PAD) * 4 options:MTLResourceStorageModeShared];
	uint32_t* o = out.contents;
	for (int i = 0; i < N + PAD; i++) o[i] = 0xdeadbeefu;
	id<MTLCommandBuffer> cb = [c->q commandBuffer];
	id<MTLComputeCommandEncoder> ce = [cb computeCommandEncoder];
	[ce setComputePipelineState:p];
	[ce setBuffer:out offset:0 atIndex:0];
	feat_calling(name, ce, "dispatchThreads:threadsPerThreadgroup: (100 threads, groups of 32)");
	[ce dispatchThreads:MTLSizeMake(N, 1, 1) threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
	[ce endEncoding];
	if (!feat_wait(name, cb)) return;
	int wrong = 0, over = 0;
	for (int i = 0; i < N; i++) wrong += o[i] != (uint32_t)i + 1;
	for (int i = N; i < N + PAD; i++) over += o[i] != 0xdeadbeefu;
	c->output_wrong += wrong || over;
	feat_say(name, "%s: %d of %d threads wrong, %d written past the grid", wrong || over ? "wrong" : "ok", wrong, N, over);
	// a 3D grid of 5x3x2 threads in groups of 4x2x2: partial along x and y, and each partial group sees its own size
	// in [[threads_per_threadgroup]] (4x2x2, 1x2x2, 4x1x2, 1x1x2)
	id<MTLFunction> f3 = feat_function(name, lib, @"feat_fill3");
	if (!f3) return;
	feat_calling(name, c->dev, "newComputePipelineStateWithFunction:error: (feat_fill3)");
	id<MTLComputePipelineState> p3 = [c->dev newComputePipelineStateWithFunction:f3 error:&err];
	if (!p3) { feat_say(name, "refused: pipeline: %s", feat_err(err)); return; }
	enum { X = 5, Y = 3, Z = 2, N3 = X * Y * Z };
	id<MTLBuffer> out3 = [c->dev newBufferWithLength:(N3 + PAD) * 4 options:MTLResourceStorageModeShared];
	uint32_t* o3 = out3.contents;
	for (int i = 0; i < N3 + PAD; i++) o3[i] = 0xdeadbeefu;
	cb = [c->q commandBuffer];
	ce = [cb computeCommandEncoder];
	[ce setComputePipelineState:p3];
	[ce setBuffer:out3 offset:0 atIndex:0];
	feat_calling(name, ce, "dispatchThreads:threadsPerThreadgroup: (5x3x2 threads, groups of 4x2x2)");
	[ce dispatchThreads:MTLSizeMake(X, Y, Z) threadsPerThreadgroup:MTLSizeMake(4, 2, 2)];
	[ce endEncoding];
	if (!feat_wait(name, cb)) return;
	wrong = over = 0;
	for (int z = 0; z < Z; z++)
		for (int y = 0; y < Y; y++)
			for (int x = 0; x < X; x++) {
				int i = (z * Y + y) * X + x;
				uint32_t size = (x < 4 ? 4 : 1) * (y < 2 ? 2 : 1) * 2;
				wrong += o3[i] != ((uint32_t)(i + 1) | size << 16);
			}
	for (int i = N3; i < N3 + PAD; i++) over += o3[i] != 0xdeadbeefu;
	c->output_wrong += wrong || over;
	feat_say(name, "%s: 3D grid: %d of %d threads wrong (value or threads_per_threadgroup), %d written past the grid",
		wrong || over ? "wrong" : "ok", wrong, N3, over);
}

static id<MTLRenderPipelineState> feat_render_pipeline(const char* name, id<MTLDevice> dev, NSString* vs, NSString* fs,
	MTLPixelFormat color, MTLPixelFormat depth, NSUInteger samples) {
	id<MTLLibrary> lib = feat_library(name, dev, feat_render_source);
	id<MTLFunction> v = lib ? feat_function(name, lib, vs) : nil, f = lib ? feat_function(name, lib, fs) : nil;
	if (!v || !f) return nil;
	MTLRenderPipelineDescriptor* d = [FCLS(MTLRenderPipelineDescriptor) new];
	d.vertexFunction = v;
	d.fragmentFunction = f;
	d.colorAttachments[0].pixelFormat = color;
	d.depthAttachmentPixelFormat = depth;
	d.rasterSampleCount = samples;
	d.inputPrimitiveTopology = MTLPrimitiveTopologyClassTriangle;   // layered and viewport-indexed draws need it
	NSError* err = nil;
	feat_calling(name, dev, "newRenderPipelineStateWithDescriptor:error:");
	id<MTLRenderPipelineState> p = [dev newRenderPipelineStateWithDescriptor:d error:&err];
	if (!p) feat_say(name, "refused: pipeline: %s", feat_err(err));
	return p;
}
static id<MTLTexture> feat_texture(id<MTLDevice> dev, MTLTextureType type, MTLPixelFormat fmt, NSUInteger layers,
	NSUInteger samples, MTLStorageMode sm, MTLTextureUsage usage) {
	MTLTextureDescriptor* td = [FCLS(MTLTextureDescriptor) new];
	td.textureType = type;
	td.pixelFormat = fmt;
	td.width = td.height = 8;
	td.arrayLength = layers;
	td.sampleCount = samples;
	td.storageMode = sm;
	td.usage = usage;
	return [dev newTextureWithDescriptor:td];
}
// the 8x8 RGBA8 slice's texels that are not red (k 0) in the left half and green (k 1) in the right, or all of one
static int feat_wrong_rgba8(id<MTLTexture> t, NSUInteger slice, int split, uint32_t all) {
	uint32_t px[64];
	[t getBytes:px bytesPerRow:32 bytesPerImage:256 fromRegion:MTLRegionMake2D(0, 0, 8, 8) mipmapLevel:0 slice:slice];
	int bad = 0;
	for (int i = 0; i < 64; i++)
		bad += px[i] != (split ? (i % 8 < 4 ? 0xff0000ffu : 0xff00ff00u) : all);
	return bad;
}

static void feat_raster_order_groups(struct feat_ctx* c, const char* name) {
	if (!c->dev.rasterOrderGroupsSupported) { feat_say(name, "refused: -areRasterOrderGroupsSupported NO"); return; }
	id<MTLRenderPipelineState> p = feat_render_pipeline(name, c->dev, @"feat_rog_vertex", @"feat_rog_fragment",
		MTLPixelFormatRGBA8Unorm, MTLPixelFormatInvalid, 1);
	if (!p) return;
	// the pipeline's own colour format, 8x8 as the viewport: a pass of another format (feat_target's BGRA8Unorm) draws
	// nothing, Metal's validation refuses it and x86Sim's translation names it AttachmentFormats
	id<MTLTexture> t = feat_texture(c->dev, MTLTextureType2D, MTLPixelFormatRGBA8Unorm, 1, 1, MTLStorageModePrivate,
		MTLTextureUsageRenderTarget);
	id<MTLBuffer> acc = [c->dev newBufferWithLength:64 * 4 options:MTLResourceStorageModeShared];
	memset(acc.contents, 0, 64 * 4);
	MTLRenderPassDescriptor* rp = [FCLS(MTLRenderPassDescriptor) renderPassDescriptor];
	rp.colorAttachments[0].texture = t;
	rp.colorAttachments[0].loadAction = MTLLoadActionClear;
	rp.colorAttachments[0].storeAction = MTLStoreActionDontCare;
	id<MTLCommandBuffer> cb = [c->q commandBuffer];
	id<MTLRenderCommandEncoder> re = [cb renderCommandEncoderWithDescriptor:rp];
	if (!re) { feat_say(name, "refused: render encoder nil"); return; }
	[re setRenderPipelineState:p];
	[re setFragmentBuffer:acc offset:0 atIndex:0];
	[re setViewport:(MTLViewport){ 0, 0, 8, 8, 0, 1 }];
	feat_calling(name, re, "drawPrimitives:vertexStart:vertexCount:instanceCount: (4 overlapping instances)");
	[re drawPrimitives:MTLPrimitiveTypeTriangle vertexStart:0 vertexCount:3 instanceCount:4];
	[re endEncoding];
	if (!feat_wait(name, cb)) return;
	// acc = 3 acc + k + 1 for k = 0..3 in order: 1, 5, 18, 58; fragments out of order or lost give another value
	const uint32_t* a = acc.contents;
	int wrong = 0, covered = 0;
	for (int y = 0; y < 8; y++)
		for (int x = 0; x < 8; x++) {
			// the triangle (-1,-1) (3,-1) (-1,3) covers the 8x8 viewport's lower-left half and diagonal
			covered += a[y * 8 + x] != 0;
			wrong += a[y * 8 + x] != 0 && a[y * 8 + x] != 58;
		}
	c->output_wrong += wrong || !covered;
	feat_say(name, "%s: %d of %d covered pixels not 58 (four ordered read-modify-writes)", wrong || !covered ? "wrong" : "ok",
		wrong, covered);
}

static void feat_msaa_depth_resolve(struct feat_ctx* c, const char* name) {
	// no public query: Metal's own (-supportsMSAADepthResolve) is in "queries"; the debug layer is what asks it
	id<MTLRenderPipelineState> p = feat_render_pipeline(name, c->dev, @"feat_depth_vertex", @"feat_depth_fragment",
		MTLPixelFormatInvalid, MTLPixelFormatDepth32Float, 4);
	if (!p) return;
	MTLDepthStencilDescriptor* dd = [FCLS(MTLDepthStencilDescriptor) new];
	dd.depthCompareFunction = MTLCompareFunctionAlways;
	dd.depthWriteEnabled = YES;
	id<MTLDepthStencilState> ds = [c->dev newDepthStencilStateWithDescriptor:dd];
	id<MTLTexture> ms = feat_texture(c->dev, MTLTextureType2DMultisample, MTLPixelFormatDepth32Float, 1, 4,
		MTLStorageModePrivate, MTLTextureUsageRenderTarget);
	// each sample s writes 0.125 (s + 1): Sample0 0.125, Min 0.125, Max 0.5
	static const struct { MTLMultisampleDepthResolveFilter f; const char* n; float want; } filters[] = {
		{ MTLMultisampleDepthResolveFilterSample0, "Sample0", 0.125f }, { MTLMultisampleDepthResolveFilterMin, "Min", 0.125f },
		{ MTLMultisampleDepthResolveFilterMax, "Max", 0.5f } };
	char got[160] = "";
	int bad = 0;
	for (size_t k = 0; k < sizeof(filters) / sizeof(*filters); k++) {
		id<MTLTexture> r = feat_texture(c->dev, MTLTextureType2D, MTLPixelFormatDepth32Float, 1, 1, MTLStorageModePrivate,
			MTLTextureUsageRenderTarget | MTLTextureUsageShaderRead);
		id<MTLBuffer> out = [c->dev newBufferWithLength:64 * 4 options:MTLResourceStorageModeShared];
		MTLRenderPassDescriptor* rp = [FCLS(MTLRenderPassDescriptor) renderPassDescriptor];
		rp.depthAttachment.texture = ms;
		rp.depthAttachment.loadAction = MTLLoadActionClear;
		rp.depthAttachment.clearDepth = 1.0;
		rp.depthAttachment.storeAction = MTLStoreActionMultisampleResolve;
		rp.depthAttachment.resolveTexture = r;
		rp.depthAttachment.depthResolveFilter = filters[k].f;
		rp.renderTargetWidth = rp.renderTargetHeight = 8;
		id<MTLCommandBuffer> cb = [c->q commandBuffer];
		feat_calling(name, cb, "renderCommandEncoderWithDescriptor: (4x depth, resolved)");
		id<MTLRenderCommandEncoder> re = [cb renderCommandEncoderWithDescriptor:rp];
		if (!re) { feat_say(name, "refused: render encoder nil"); return; }
		[re setRenderPipelineState:p];
		[re setDepthStencilState:ds];
		[re drawPrimitives:MTLPrimitiveTypeTriangle vertexStart:0 vertexCount:3];
		[re endEncoding];
		id<MTLBlitCommandEncoder> be = [cb blitCommandEncoder];
		[be copyFromTexture:r sourceSlice:0 sourceLevel:0 sourceOrigin:MTLOriginMake(0, 0, 0) sourceSize:MTLSizeMake(8, 8, 1)
			toBuffer:out destinationOffset:0 destinationBytesPerRow:32 destinationBytesPerImage:256];
		[be endEncoding];
		if (!feat_wait(name, cb)) return;
		const float* d = out.contents;
		int wrong = 0, covered = 0;
		for (int i = 0; i < 64; i++) {
			covered += d[i] != 1.0f;
			wrong += d[i] != 1.0f && d[i] != filters[k].want;
		}
		bad += wrong || !covered;
		snprintf(got + strlen(got), sizeof got - strlen(got), "%s%s %d/%d wrong", k ? ", " : "", filters[k].n, wrong, covered);
	}
	c->output_wrong += bad != 0;
	feat_say(name, "%s: %s (covered texels not the filter's value)", bad ? "wrong" : "ok", got);
}

static void feat_layered_rendering(struct feat_ctx* c, const char* name) {
	id<MTLRenderPipelineState> p = feat_render_pipeline(name, c->dev, @"feat_layer_vertex", @"feat_k_fragment",
		MTLPixelFormatRGBA8Unorm, MTLPixelFormatInvalid, 1);
	if (!p) return;
	id<MTLTexture> t = feat_texture(c->dev, MTLTextureType2DArray, MTLPixelFormatRGBA8Unorm, 2, 1, MTLStorageModeShared,
		MTLTextureUsageRenderTarget | MTLTextureUsageShaderRead);
	MTLRenderPassDescriptor* rp = [FCLS(MTLRenderPassDescriptor) renderPassDescriptor];
	rp.colorAttachments[0].texture = t;
	rp.colorAttachments[0].loadAction = MTLLoadActionClear;
	rp.colorAttachments[0].clearColor = MTLClearColorMake(0, 0, 0, 0);
	rp.colorAttachments[0].storeAction = MTLStoreActionStore;
	rp.renderTargetArrayLength = 2;
	id<MTLCommandBuffer> cb = [c->q commandBuffer];
	feat_calling(name, cb, "renderCommandEncoderWithDescriptor: (2-layer array, renderTargetArrayLength 2)");
	id<MTLRenderCommandEncoder> re = [cb renderCommandEncoderWithDescriptor:rp];
	if (!re) { feat_say(name, "refused: render encoder nil"); return; }
	[re setRenderPipelineState:p];
	feat_calling(name, re, "drawPrimitives:vertexStart:vertexCount:instanceCount: (instance k into layer k)");
	[re drawPrimitives:MTLPrimitiveTypeTriangle vertexStart:0 vertexCount:3 instanceCount:2];
	[re endEncoding];
	if (!feat_wait(name, cb)) return;
	// the triangle covers every texel of the 8x8 target: layer 0 red, layer 1 green
	int w0 = feat_wrong_rgba8(t, 0, 0, 0xff0000ffu), w1 = feat_wrong_rgba8(t, 1, 0, 0xff00ff00u);
	c->output_wrong += w0 || w1;
	feat_say(name, "%s: layer 0 %d of 64 texels not red, layer 1 %d of 64 not green", w0 || w1 ? "wrong" : "ok", w0, w1);
}

static void feat_viewport_arrays(struct feat_ctx* c, const char* name) {
	id<MTLRenderPipelineState> p = feat_render_pipeline(name, c->dev, @"feat_view_vertex", @"feat_k_fragment",
		MTLPixelFormatRGBA8Unorm, MTLPixelFormatInvalid, 1);
	if (!p) return;
	id<MTLTexture> t = feat_texture(c->dev, MTLTextureType2D, MTLPixelFormatRGBA8Unorm, 1, 1, MTLStorageModeShared,
		MTLTextureUsageRenderTarget | MTLTextureUsageShaderRead);
	MTLRenderPassDescriptor* rp = [FCLS(MTLRenderPassDescriptor) renderPassDescriptor];
	rp.colorAttachments[0].texture = t;
	rp.colorAttachments[0].loadAction = MTLLoadActionClear;
	rp.colorAttachments[0].clearColor = MTLClearColorMake(0, 0, 0, 0);
	rp.colorAttachments[0].storeAction = MTLStoreActionStore;
	id<MTLCommandBuffer> cb = [c->q commandBuffer];
	id<MTLRenderCommandEncoder> re = [cb renderCommandEncoderWithDescriptor:rp];
	if (!re) { feat_say(name, "refused: render encoder nil"); return; }
	[re setRenderPipelineState:p];
	// viewport 0 the left half, viewport 1 the right; each scissor the whole target
	MTLViewport vp[2] = { { 0, 0, 4, 8, 0, 1 }, { 4, 0, 4, 8, 0, 1 } };
	MTLScissorRect sc[2] = { { 0, 0, 8, 8 }, { 0, 0, 8, 8 } };
	feat_calling(name, re, "setViewports:count: (2)");
	[re setViewports:vp count:2];
	feat_calling(name, re, "setScissorRects:count: (2)");
	[re setScissorRects:sc count:2];
	[re drawPrimitives:MTLPrimitiveTypeTriangle vertexStart:0 vertexCount:3 instanceCount:2];
	[re endEncoding];
	if (!feat_wait(name, cb)) return;
	int w = feat_wrong_rgba8(t, 0, 1, 0);
	c->output_wrong += w != 0;
	feat_say(name, "%s: %d of 64 texels not red (left, viewport 0) or green (right, viewport 1)", w ? "wrong" : "ok", w);
}

static void feat_vertex_amplification(struct feat_ctx* c, const char* name) {
	if (!feat_responds(name, c->dev, "supportsVertexAmplificationCount:")) return;
	if (![c->dev supportsVertexAmplificationCount:2]) { feat_say(name, "refused: -supportsVertexAmplificationCount:2 NO"); return; }
	id<MTLTexture> t = feat_target(c->dev, MTLStorageModePrivate);
	MTLRenderPassDescriptor* p = [FCLS(MTLRenderPassDescriptor) renderPassDescriptor];
	p.colorAttachments[0].texture = t;
	p.colorAttachments[0].loadAction = MTLLoadActionClear;
	p.colorAttachments[0].storeAction = MTLStoreActionStore;
	id<MTLCommandBuffer> cb = [c->q commandBuffer];
	id<MTLRenderCommandEncoder> re = [cb renderCommandEncoderWithDescriptor:p];
	if (!re) { feat_say(name, "refused: render encoder nil"); return; }
	if (!feat_responds(name, re, "setVertexAmplificationCount:viewMappings:")) { [re endEncoding]; return; }
	feat_calling(name, re, "setVertexAmplificationCount:viewMappings: (2, NULL)");
	[re setVertexAmplificationCount:2 viewMappings:NULL];
	[re endEncoding];
	if (feat_wait(name, cb)) feat_say(name, "ok");
}

static void feat_residency_set(struct feat_ctx* c, const char* name) {
	if (!feat_responds(name, c->dev, "newResidencySetWithDescriptor:error:")) return;
	Class dc = FCLS(MTLResidencySetDescriptor);
	id d = dc ? [dc new] : nil;
	if (d && [d respondsToSelector:@selector(setInitialCapacity:)]) [d setInitialCapacity:4];
	NSError* err = nil;
	feat_calling(name, c->dev, "newResidencySetWithDescriptor:error:");
	id<MTLResidencySet> rs = [c->dev newResidencySetWithDescriptor:d error:&err];
	if (!rs) { feat_say(name, "refused: %s", feat_err(err)); return; }
	id<MTLBuffer> b = [c->dev newBufferWithLength:4096 options:MTLResourceStorageModePrivate];
	feat_calling(name, rs, "addAllocation:, commit, requestResidency");
	[rs addAllocation:b];
	[rs commit];
	[rs requestResidency];
	if ([c->q respondsToSelector:@selector(addResidencySet:)]) {
		feat_calling(name, c->q, "addResidencySet:");
		[c->q addResidencySet:rs];
		[c->q removeResidencySet:rs];
	}
	id<MTLCommandBuffer> cb = [c->q commandBuffer];
	if ([cb respondsToSelector:@selector(useResidencySet:)]) {
		feat_calling(name, cb, "useResidencySet:");
		[cb useResidencySet:rs];
	}
	if (feat_wait(name, cb)) feat_say(name, "ok: %s, %lu allocations", object_getClassName(rs), (unsigned long)rs.allocationCount);
	[rs endResidency];
}

// mtlio: fast resource loading. Writes a file, plain and as a pack of each compression method
// (MTLIOCreateCompressionContext, looked up by name: the runtime's Metal lacks it), loads it with IO command buffers
// into memory, shared and private buffers and textures (mip level, slice, origin, a 3D texture, ASTC blocks), with a
// barrier, a shared event both ways, copyStatusToBuffer, a scratch buffer allocator, serial and concurrent queues and
// tryCancel, compares every byte, and checks the errors the API gives. Prints one line per step; the last line is
// "ok: <n> steps" or "wrong: <k> of <n> steps".
typedef void* (*feat_io_create_fn)(const char*, NSInteger, size_t);
typedef void (*feat_io_append_fn)(void*, const void*, size_t);
typedef NSInteger (*feat_io_flush_fn)(void*);

@interface FeatIOScratch : NSObject <MTLIOScratchBuffer>
@property (readwrite, strong) id<MTLBuffer> buffer;
@end
@implementation FeatIOScratch
@end

@interface FeatIOAllocator : NSObject <MTLIOScratchBufferAllocator>
@property (strong) id<MTLDevice> dev;
@property int calls, refuse;
@end
@implementation FeatIOAllocator
- (id<MTLIOScratchBuffer>)newScratchBufferWithMinimumSize:(NSUInteger)n {
	self.calls++;
	if (self.refuse) return nil;
	FeatIOScratch* s = [FeatIOScratch new];
	s.buffer = [self.dev newBufferWithLength:n options:MTLResourceStorageModeShared];
	return s;
}
@end

struct feat_io {
	struct feat_ctx* c;
	const char* name;
	int steps, bad;
	NSData* data;
	const uint8_t* d;
	size_t n;
};

static void feat_io_step(struct feat_io* t, int good, const char* fmt, ...) __attribute__((format(printf, 3, 4)));
static void feat_io_step(struct feat_io* t, int good, const char* fmt, ...) {
	char buf[512];
	va_list ap;
	va_start(ap, fmt);
	vsnprintf(buf, sizeof buf, fmt, ap);
	va_end(ap);
	t->steps++;
	t->bad += !good;
	feat_say(t->name, "%s %s", good ? "step ok:" : "step wrong:", buf);
}

static const char* feat_io_status(NSInteger s) {
	switch (s) {
	case 0: return "pending";
	case 1: return "cancelled";
	case 2: return "error";
	case 3: return "complete";
	}
	return "?";
}

// commit and wait at most 20 s (a hang is a wrong step, not a stuck probe)
static int feat_io_run(id<MTLIOCommandBuffer> cb) {
	dispatch_semaphore_t s = dispatch_semaphore_create(0);
	[cb addCompletedHandler:^(id<MTLIOCommandBuffer> b) { dispatch_semaphore_signal(s); }];
	[cb commit];
	return dispatch_semaphore_wait(s, dispatch_time(DISPATCH_TIME_NOW, 20 * NSEC_PER_SEC)) == 0;
}

static id<MTLBuffer> feat_io_shared(id<MTLDevice> dev, size_t n, uint8_t fill) {
	id<MTLBuffer> b = [dev newBufferWithLength:n options:MTLResourceStorageModeShared];
	memset(b.contents, fill, n);
	return b;
}

// a private buffer's or texture's bytes, through a blit into a shared buffer
static id<MTLBuffer> feat_io_back(struct feat_ctx* c, id<MTLBuffer> from, size_t n) {
	id<MTLBuffer> to = feat_io_shared(c->dev, n, 0);
	id<MTLCommandBuffer> cb = [c->q commandBuffer];
	id<MTLBlitCommandEncoder> e = [cb blitCommandEncoder];
	[e copyFromBuffer:from sourceOffset:0 toBuffer:to destinationOffset:0 size:n];
	[e endEncoding];
	[cb commit];
	[cb waitUntilCompleted];
	return to;
}
static id<MTLBuffer> feat_io_tex_back(struct feat_ctx* c, id<MTLTexture> t, NSUInteger slice, NSUInteger level, MTLOrigin o,
	MTLSize s, NSUInteger bpr, NSUInteger bpi) {
	id<MTLBuffer> to = feat_io_shared(c->dev, bpi * s.depth, 0);
	id<MTLCommandBuffer> cb = [c->q commandBuffer];
	id<MTLBlitCommandEncoder> e = [cb blitCommandEncoder];
	[e copyFromTexture:t sourceSlice:slice sourceLevel:level sourceOrigin:o sourceSize:s toBuffer:to destinationOffset:0
		destinationBytesPerRow:bpr destinationBytesPerImage:bpi];
	[e endEncoding];
	[cb commit];
	[cb waitUntilCompleted];
	return to;
}

// rows x images of a source laid out with (bpr, bpi) from off, against dst laid out with (dbpr, dbpi)
static int feat_io_rows_equal(const uint8_t* src, size_t off, size_t bpr, size_t bpi, const uint8_t* dst, size_t dbpr,
	size_t dbpi, size_t row, size_t rows, size_t images) {
	for (size_t z = 0; z < images; z++)
		for (size_t y = 0; y < rows; y++)
			if (memcmp(src + off + z * bpi + y * bpr, dst + z * dbpi + y * dbpr, row)) return 0;
	return 1;
}

// loads into shared textures (replaceRegion) and private ones (a staging buffer and a blit), through the app's scratch
// allocator, and the refusals
static void feat_mtlio_textures(struct feat_io* t, id<MTLIOCommandQueue> q, id<MTLIOFileHandle> ph, Class dc) {
	struct feat_ctx* c = t->c;
	id<MTLDevice> dev = c->dev;
	const char* name = t->name;
	NSError* err = nil;
	id<MTLIOCommandBuffer> cb;
	int done;
	FeatIOAllocator* alloc = [FeatIOAllocator new];
	alloc.dev = dev;
	MTLIOCommandQueueDescriptor* ad = [dc new];
	ad.scratchBufferAllocator = alloc;
	ad.type = MTLIOCommandQueueTypeSerial;
	id<MTLIOCommandQueue> aq = [dev newIOCommandQueueWithDescriptor:ad error:&err];

	MTLTextureDescriptor* td = [FCLS(MTLTextureDescriptor) texture2DDescriptorWithPixelFormat:MTLPixelFormatRGBA8Unorm width:64
		height:64 mipmapped:YES];
	td.storageMode = MTLStorageModeShared;
	id<MTLTexture> st2 = [dev newTextureWithDescriptor:td];
	td = [FCLS(MTLTextureDescriptor) texture2DDescriptorWithPixelFormat:MTLPixelFormatRGBA8Unorm width:32 height:32 mipmapped:NO];
	td.textureType = MTLTextureType2DArray;
	td.arrayLength = 2;
	td.storageMode = MTLStorageModePrivate;
	id<MTLTexture> pt = [dev newTextureWithDescriptor:td];
	td = [FCLS(MTLTextureDescriptor) new];
	td.textureType = MTLTextureType3D;
	td.pixelFormat = MTLPixelFormatR8Unorm;
	td.width = 16, td.height = 8, td.depth = 4;
	td.storageMode = MTLStorageModeShared;
	id<MTLTexture> t3 = [dev newTextureWithDescriptor:td];
	id<MTLTexture> astc = nil;
	if ([dev supportsFamily:MTLGPUFamilyApple2]) {
		td = [FCLS(MTLTextureDescriptor) texture2DDescriptorWithPixelFormat:MTLPixelFormatASTC_4x4_LDR width:16 height:16 mipmapped:NO];
		td.storageMode = MTLStorageModePrivate;
		astc = [dev newTextureWithDescriptor:td];
	}
	if (!st2 || !pt || !t3) { feat_io_step(t, 0, "textures: newTextureWithDescriptor: nil"); return; }
	cb = [q commandBuffer];
	[cb loadTexture:st2 slice:0 level:1 size:MTLSizeMake(20, 10, 1) sourceBytesPerRow:96 sourceBytesPerImage:960
		destinationOrigin:MTLOriginMake(3, 5, 0) sourceHandle:ph sourceHandleOffset:1000];
	[cb loadTexture:t3 slice:0 level:0 size:MTLSizeMake(8, 4, 3) sourceBytesPerRow:10 sourceBytesPerImage:50
		destinationOrigin:MTLOriginMake(2, 1, 1) sourceHandle:ph sourceHandleOffset:5000];
	done = feat_io_run(cb);
	feat_io_step(t, done && cb.status == MTLIOStatusComplete, "shared textures: %s %s", done ? feat_io_status(cb.status) : "timed out",
		feat_err(cb.error));
	{
		uint8_t got[10 * 80];
		[st2 getBytes:got bytesPerRow:80 fromRegion:MTLRegionMake2D(3, 5, 20, 10) mipmapLevel:1];
		feat_io_step(t, feat_io_rows_equal(t->d, 1000, 96, 0, got, 80, 0, 80, 10, 1),
			"loadTexture: a shared 2D texture, level 1 at (3, 5), 20x10, rows of 96 bytes");
		uint8_t got3[3 * 4 * 8];
		[t3 getBytes:got3 bytesPerRow:8 bytesPerImage:32 fromRegion:MTLRegionMake3D(2, 1, 1, 8, 4, 3) mipmapLevel:0 slice:0];
		feat_io_step(t, feat_io_rows_equal(t->d, 5000, 10, 50, got3, 8, 32, 8, 4, 3),
			"loadTexture: a shared 3D texture at (2, 1, 1), 8x4x3, images of 50 bytes");
	}
	cb = [aq commandBuffer];
	[cb loadTexture:pt slice:1 level:0 size:MTLSizeMake(32, 32, 1) sourceBytesPerRow:128 sourceBytesPerImage:4096
		destinationOrigin:MTLOriginMake(0, 0, 0) sourceHandle:ph sourceHandleOffset:20000];
	if (astc)
		[cb loadTexture:astc slice:0 level:0 size:MTLSizeMake(16, 16, 1) sourceBytesPerRow:64 sourceBytesPerImage:256
			destinationOrigin:MTLOriginMake(0, 0, 0) sourceHandle:ph sourceHandleOffset:30000];
	done = feat_io_run(cb);
	feat_io_step(t, done && cb.status == MTLIOStatusComplete && alloc.calls > 0,
		"private textures through the app's scratch allocator: %s, %d allocations", done ? feat_io_status(cb.status) : "timed out",
		alloc.calls);
	feat_io_step(t, !memcmp(feat_io_tex_back(c, pt, 1, 0, MTLOriginMake(0, 0, 0), MTLSizeMake(32, 32, 1), 128, 4096).contents,
		t->d + 20000, 4096), "loadTexture: a private 2D array texture, slice 1");
	if (astc)
		feat_io_step(t, !memcmp(feat_io_tex_back(c, astc, 0, 0, MTLOriginMake(0, 0, 0), MTLSizeMake(16, 16, 1), 64, 256).contents,
			t->d + 30000, 256), "loadTexture: a private ASTC 4x4 texture, 16 blocks");
	alloc.refuse = 1;
	cb = [aq commandBuffer];
	[cb loadTexture:pt slice:0 level:0 size:MTLSizeMake(32, 32, 1) sourceBytesPerRow:128 sourceBytesPerImage:4096
		destinationOrigin:MTLOriginMake(0, 0, 0) sourceHandle:ph sourceHandleOffset:0];
	done = feat_io_run(cb);
	feat_io_step(t, done && cb.status == MTLIOStatusCancelled, "a scratch allocator that gives nil: %s",
		done ? feat_io_status(cb.status) : "timed out");
	td = [FCLS(MTLTextureDescriptor) texture2DDescriptorWithPixelFormat:MTLPixelFormatDepth32Float width:16 height:16 mipmapped:NO];
	td.storageMode = MTLStorageModePrivate;
	td.usage = MTLTextureUsageRenderTarget;
	id<MTLTexture> dt = [dev newTextureWithDescriptor:td];
	if (dt) {
		cb = [q commandBuffer];
		[cb loadTexture:dt slice:0 level:0 size:MTLSizeMake(16, 16, 1) sourceBytesPerRow:64 sourceBytesPerImage:1024
			destinationOrigin:MTLOriginMake(0, 0, 0) sourceHandle:ph sourceHandleOffset:0];
		done = feat_io_run(cb);
		feat_say(name, "info: loadTexture into Depth32Float: %s, %s", done ? feat_io_status(cb.status) : "timed out", feat_err(cb.error));
	}

}

static void feat_mtlio(struct feat_ctx* c, const char* name) {
	const char* sels[] = { "newIOCommandQueueWithDescriptor:error:", "newIOFileHandleWithURL:error:",
		"newIOFileHandleWithURL:compressionMethod:error:", "newIOHandleWithURL:error:", "newIOHandleWithURL:compressionMethod:error:" };
	for (size_t i = 0; i < sizeof sels / sizeof *sels; i++)
		if (!feat_responds(name, c->dev, sels[i])) return;
	Class dc = FCLS(MTLIOCommandQueueDescriptor);
	if (!dc) { feat_say(name, "missing: class MTLIOCommandQueueDescriptor"); return; }
	feat_io_create_fn create = (feat_io_create_fn)dlsym(RTLD_DEFAULT, "MTLIOCreateCompressionContext");
	feat_io_append_fn append = (feat_io_append_fn)dlsym(RTLD_DEFAULT, "MTLIOCompressionContextAppendData");
	feat_io_flush_fn flush = (feat_io_flush_fn)dlsym(RTLD_DEFAULT, "MTLIOFlushAndDestroyCompressionContext");
	NSString* __unsafe_unretained* domainp = (NSString* __unsafe_unretained*)dlsym(RTLD_DEFAULT, "MTLIOErrorDomain");
	if (!create || !append || !flush || !domainp) { feat_say(name, "missing: the MTLIOCompressionContext functions"); return; }
	NSString* domain = *domainp;

	struct feat_io t = { c, name, 0, 0, nil, NULL, 200123 };
	NSMutableData* md = [NSMutableData dataWithLength:t.n];
	uint8_t* p = md.mutableBytes;
	uint32_t x = 2463534242u;
	for (size_t i = 0; i < t.n; i++) {  // text-like runs with noise between: chunks that compress and chunks that do not
		if ((i / 4096) % 3 == 2) { x ^= x << 13; x ^= x >> 17; x ^= x << 5; p[i] = (uint8_t)x; }
		else p[i] = (uint8_t)("MTLIO fast resource loading "[i % 28] + (i / 4096) % 7);
	}
	t.data = md, t.d = p;
	NSString* dir = [NSTemporaryDirectory() stringByAppendingPathComponent:[NSString stringWithFormat:@"mtlprobe-mtlio-%d", getpid()]];
	[[NSFileManager defaultManager] createDirectoryAtPath:dir withIntermediateDirectories:YES attributes:nil error:nil];
	NSString* plainPath = [dir stringByAppendingPathComponent:@"plain.bin"];
	[t.data writeToFile:plainPath atomically:NO];
	NSURL* plain = [NSURL fileURLWithPath:plainPath];
	id<MTLDevice> dev = c->dev;

	MTLIOCommandQueueDescriptor* qd = [dc new];
	NSError* err = nil;
	feat_calling(name, dev, "newIOCommandQueueWithDescriptor:error:");
	id<MTLIOCommandQueue> q = [dev newIOCommandQueueWithDescriptor:qd error:&err];
	if (!q) { feat_say(name, "refused: queue: %s", feat_err(err)); return; }
	feat_say(name, "queue %s, error domain \"%s\"", object_getClassName(q), domain.UTF8String);

	// handle errors
	err = nil;
	id<MTLIOFileHandle> h = [dev newIOFileHandleWithURL:[NSURL URLWithString:@"https://example.com/a.bin"] error:&err];
	feat_io_step(&t, !h && [err.domain isEqualToString:domain] && err.code == 1, "a URL that is not a file: nil, %s %ld \"%s\"",
		err.domain.UTF8String, (long)err.code, feat_err(err));
	err = nil;
	h = [dev newIOFileHandleWithURL:[NSURL fileURLWithPath:[dir stringByAppendingPathComponent:@"none.bin"]] error:&err];
	feat_io_step(&t, !h && err, "a missing file: nil, %s %ld", err.domain.UTF8String, (long)err.code);
	err = nil;
	h = [dev newIOFileHandleWithURL:plain compressionMethod:MTLIOCompressionMethodZlib error:&err];
	feat_io_step(&t, !h && err, "a plain file as a compressed one: nil, %s %ld \"%s\"", err.domain.UTF8String, (long)err.code,
		feat_err(err));

	err = nil;
	id<MTLIOFileHandle> ph = [dev newIOFileHandleWithURL:plain error:&err];
	if (!ph) { feat_say(name, "refused: plain handle: %s", feat_err(err)); return; }

	// packs of each method, loaded whole, across chunks and at the end
	static const char* const methods[] = { "zlib", "LZFSE", "LZ4", "LZMA", "LZBitmap" };
	id<MTLIOFileHandle> slow = nil;  // the LZMA pack: the slowest load, for the barrier below
	for (NSInteger m = 0; m < 5; m++) {
		NSString* path = [dir stringByAppendingPathComponent:[NSString stringWithFormat:@"pack-%ld.bin", (long)m]];
		void* ctx = create(path.fileSystemRepresentation, m, 16384);
		if (!ctx) {
			int e = errno;
			feat_io_step(&t, m == 4, "%s: MTLIOCreateCompressionContext refused it (errno %d)", methods[m], e);
			err = nil;
			id<MTLIOFileHandle> lh = [dev newIOFileHandleWithURL:plain compressionMethod:m error:&err];
			feat_io_step(&t, !lh && err, "%s: a handle with it: nil, \"%s\"", methods[m], feat_err(err));
			continue;
		}
		append(ctx, t.d, 1000);
		append(ctx, t.d + 1000, 70000);
		append(ctx, t.d + 71000, t.n - 71000);
		NSInteger st = flush(ctx);
		NSDictionary* attrs = [[NSFileManager defaultManager] attributesOfItemAtPath:path error:nil];
		feat_io_step(&t, st == 0, "%s: pack written (status %ld, %llu bytes for %zu)", methods[m], (long)st,
			(unsigned long long)attrs.fileSize, t.n);
		err = nil;
		id<MTLIOFileHandle> kh = [dev newIOFileHandleWithURL:[NSURL fileURLWithPath:path] compressionMethod:m error:&err];
		if (!kh) { feat_io_step(&t, 0, "%s: handle: %s", methods[m], feat_err(err)); continue; }
		if (m == MTLIOCompressionMethodLZMA) slow = kh;
		NSMutableData* out = [NSMutableData dataWithLength:t.n + 64];
		uint8_t* o = out.mutableBytes;
		memset(o, 0xEE, t.n + 64);
		id<MTLIOCommandBuffer> cb = [q commandBuffer];
		[cb loadBytes:o size:t.n sourceHandle:kh sourceHandleOffset:0];
		int done = feat_io_run(cb), after = 1;
		for (size_t i = t.n; i < t.n + 64; i++) after &= o[i] == 0xEE;
		feat_io_step(&t, done && cb.status == MTLIOStatusComplete && !memcmp(o, t.d, t.n) && after, "%s: the whole file (%s)",
			methods[m], done ? feat_io_status(cb.status) : "timed out");
		NSMutableData* part = [NSMutableData dataWithLength:30000];
		cb = [q commandBuffer];
		[cb loadBytes:part.mutableBytes size:24000 sourceHandle:kh sourceHandleOffset:16000];
		[cb loadBytes:(uint8_t*)part.mutableBytes + 24000 size:100 sourceHandle:kh sourceHandleOffset:t.n - 100];
		done = feat_io_run(cb);
		feat_io_step(&t, done && cb.status == MTLIOStatusComplete && !memcmp(part.bytes, t.d + 16000, 24000) &&
			!memcmp((uint8_t*)part.bytes + 24000, t.d + t.n - 100, 100), "%s: across chunks and the last 100 bytes (%s)",
			methods[m], done ? feat_io_status(cb.status) : "timed out");
		if (m == MTLIOCompressionMethodLZ4) {
			id<MTLBuffer> pb = [dev newBufferWithLength:t.n options:MTLResourceStorageModePrivate];
			cb = [q commandBuffer];
			[cb loadBuffer:pb offset:0 size:t.n sourceHandle:kh sourceHandleOffset:0];
			done = feat_io_run(cb);
			feat_io_step(&t, done && cb.status == MTLIOStatusComplete && !memcmp(feat_io_back(c, pb, t.n).contents, t.d, t.n),
				"%s: into a private buffer (%s)", methods[m], done ? feat_io_status(cb.status) : "timed out");
		}
	}
	void* empty = create([dir stringByAppendingPathComponent:@"empty.bin"].fileSystemRepresentation, MTLIOCompressionMethodLZ4, 0);
	feat_io_step(&t, empty && flush(empty) == 1, "a context with nothing appended: Error");

	// plain loads: memory, shared and private buffers, a barrier. Before the barrier the whole file from the LZMA pack (it
	// decodes slowly), after it 1 KiB of the plain file over it (read at once): without the barrier the later load would
	// most likely land first and be overwritten.
	NSMutableData* all = [NSMutableData dataWithLength:t.n];
	id<MTLBuffer> sb = feat_io_shared(dev, 100200, 0xEE);
	id<MTLBuffer> pb = [dev newBufferWithLength:65536 options:MTLResourceStorageModePrivate];
	id<MTLBuffer> bb = feat_io_shared(dev, t.n, 0xEE);
	id<MTLIOCommandBuffer> cb = [q commandBuffer];
	cb.label = @"plain";
	[cb pushDebugGroup:@"plain loads"];
	[cb loadBytes:all.mutableBytes size:t.n sourceHandle:ph sourceHandleOffset:0];
	[cb loadBuffer:sb offset:64 size:100000 sourceHandle:ph sourceHandleOffset:333];
	[cb loadBuffer:pb offset:0 size:65536 sourceHandle:ph sourceHandleOffset:100000];
	[cb loadBuffer:bb offset:0 size:t.n sourceHandle:slow ? slow : ph sourceHandleOffset:0];
	[cb addBarrier];
	[cb loadBuffer:bb offset:1024 size:1024 sourceHandle:ph sourceHandleOffset:50000];
	[cb popDebugGroup];
	int done = feat_io_run(cb);
	const uint8_t* s = sb.contents;
	const uint8_t* b = bb.contents;
	int untouched = 1;
	for (size_t i = 0; i < 64; i++) untouched &= s[i] == 0xEE;
	for (size_t i = 64 + 100000; i < 100200; i++) untouched &= s[i] == 0xEE;
	feat_io_step(&t, done && cb.status == MTLIOStatusComplete && !cb.error, "plain command buffer: %s",
		done ? feat_io_status(cb.status) : "timed out");
	feat_io_step(&t, !memcmp(all.bytes, t.d, t.n), "loadBytes, the whole file");
	feat_io_step(&t, !memcmp(s + 64, t.d + 333, 100000) && untouched, "loadBuffer into a shared buffer at 64, nothing else written");
	feat_io_step(&t, !memcmp(feat_io_back(c, pb, 65536).contents, t.d + 100000, 65536), "loadBuffer into a private buffer");
	feat_io_step(&t, !memcmp(b, t.d, 1024) && !memcmp(b + 1024, t.d + 50000, 1024) && !memcmp(b + 2048, t.d + 2048, t.n - 2048),
		"addBarrier: the load after it wins (before it: %s)", slow ? "the LZMA pack" : "the plain file");

	feat_mtlio_textures(&t, q, ph, dc);

	// IO signals, the GPU waits
	{
		id<MTLSharedEvent> e = [dev newSharedEvent];
		id<MTLBuffer> ep = [dev newBufferWithLength:8192 options:MTLResourceStorageModePrivate];
		id<MTLBuffer> es = feat_io_shared(dev, 8192, 0);
		id<MTLCommandBuffer> g = [c->q commandBuffer];
		[g encodeWaitForEvent:e value:1];
		id<MTLBlitCommandEncoder> be = [g blitCommandEncoder];
		[be copyFromBuffer:ep sourceOffset:0 toBuffer:es destinationOffset:0 size:8192];
		[be endEncoding];
		dispatch_semaphore_t gs = dispatch_semaphore_create(0);
		[g addCompletedHandler:^(id<MTLCommandBuffer> x) { dispatch_semaphore_signal(gs); }];
		[g commit];
		cb = [q commandBuffer];
		[cb loadBuffer:ep offset:0 size:8192 sourceHandle:ph sourceHandleOffset:7000];
		[cb signalEvent:e value:1];
		done = feat_io_run(cb) && dispatch_semaphore_wait(gs, dispatch_time(DISPATCH_TIME_NOW, 20 * NSEC_PER_SEC)) == 0;
		feat_io_step(&t, done && e.signaledValue == 1 && !memcmp(es.contents, t.d + 7000, 8192),
			"signalEvent: a GPU command buffer that waits for it copies the loaded private buffer (%s)", done ? "done" : "timed out");

		// the CPU signals, the IO command buffer waits
		id<MTLSharedEvent> w = [dev newSharedEvent];
		NSMutableData* wm = [NSMutableData dataWithLength:4096];
		memset(wm.mutableBytes, 0x5A, 4096);
		cb = [q commandBuffer];
		[cb waitForEvent:w value:5];
		[cb loadBytes:wm.mutableBytes size:4096 sourceHandle:ph sourceHandleOffset:9000];
		dispatch_semaphore_t ws = dispatch_semaphore_create(0);
		[cb addCompletedHandler:^(id<MTLIOCommandBuffer> x) { dispatch_semaphore_signal(ws); }];
		[cb commit];
		usleep(200000);
		int held = cb.status == MTLIOStatusPending && ((uint8_t*)wm.bytes)[0] == 0x5A;
		w.signaledValue = 5;
		done = dispatch_semaphore_wait(ws, dispatch_time(DISPATCH_TIME_NOW, 20 * NSEC_PER_SEC)) == 0;
		feat_io_step(&t, held && done && cb.status == MTLIOStatusComplete && !memcmp(wm.bytes, t.d + 9000, 4096),
			"waitForEvent: held until the CPU signals 5, then loaded (%s)", held ? "held" : "not held");

		// tryCancel while it waits: the load after the wait never runs
		id<MTLSharedEvent> cw = [dev newSharedEvent];
		memset(wm.mutableBytes, 0x5A, 4096);
		cb = [q commandBuffer];
		[cb waitForEvent:cw value:1];
		[cb loadBytes:wm.mutableBytes size:4096 sourceHandle:ph sourceHandleOffset:0];
		dispatch_semaphore_t cs = dispatch_semaphore_create(0);
		[cb addCompletedHandler:^(id<MTLIOCommandBuffer> x) { dispatch_semaphore_signal(cs); }];
		[cb commit];
		usleep(50000);
		[cb tryCancel];
		cw.signaledValue = 1;
		done = dispatch_semaphore_wait(cs, dispatch_time(DISPATCH_TIME_NOW, 20 * NSEC_PER_SEC)) == 0;
		feat_io_step(&t, done && cb.status == MTLIOStatusCancelled && ((uint8_t*)wm.bytes)[0] == 0x5A,
			"tryCancel: %s, the load after the wait not run", done ? feat_io_status(cb.status) : "timed out");
	}

	// copyStatusToBuffer, and a load past the end of the file
	{
		id<MTLBuffer> stb = feat_io_shared(dev, 32, 0xFF);
		uint8_t small[16];
		cb = [q commandBuffer];
		[cb loadBytes:small size:16 sourceHandle:ph sourceHandleOffset:0];
		[cb copyStatusToBuffer:stb offset:8];
		done = feat_io_run(cb);
		if (done) [cb waitUntilCompleted];  // its handlers have all run
		NSInteger v = 0;
		memcpy(&v, (uint8_t*)stb.contents + 8, sizeof v);
		feat_io_step(&t, done && v == MTLIOStatusComplete, "copyStatusToBuffer: %ld", (long)v);
		uint8_t over[64];
		cb = [q commandBuffer];
		[cb loadBytes:over size:64 sourceHandle:ph sourceHandleOffset:t.n - 10];
		[cb copyStatusToBuffer:stb offset:16];
		done = feat_io_run(cb);
		if (done) [cb waitUntilCompleted];
		memcpy(&v, (uint8_t*)stb.contents + 16, sizeof v);
		feat_io_step(&t, done && cb.status == MTLIOStatusError && v == MTLIOStatusError,
			"a load past the end of the file: %s, status copied %ld, error \"%s\"", done ? feat_io_status(cb.status) : "timed out",
			(long)v, feat_err(cb.error));
	}

	// command buffer order: a serial queue, and a concurrent one with enqueueBarrier. The first command buffer waits for
	// an event, so the second has every chance to run early: it must stay pending, its load not done, until the first
	// completes.
	for (int serial = 1; serial >= 0; serial--) {
		MTLIOCommandQueueDescriptor* od = [dc new];
		od.type = serial ? MTLIOCommandQueueTypeSerial : MTLIOCommandQueueTypeConcurrent;
		id<MTLIOCommandQueue> oq = [dev newIOCommandQueueWithDescriptor:od error:&err];
		id<MTLSharedEvent> hold = [dev newSharedEvent];
		NSMutableData* om = [NSMutableData dataWithLength:65536];
		memset(om.mutableBytes, 0x5A, 65536);
		id<MTLIOCommandBuffer> first = [oq commandBuffer], second = [oq commandBuffer];
		[first waitForEvent:hold value:1];
		[first loadBytes:om.mutableBytes size:65536 sourceHandle:ph sourceHandleOffset:0];
		[second loadBytes:om.mutableBytes size:65536 sourceHandle:ph sourceHandleOffset:131072];
		dispatch_semaphore_t fs = dispatch_semaphore_create(0), ss = dispatch_semaphore_create(0);
		[first addCompletedHandler:^(id<MTLIOCommandBuffer> x) { dispatch_semaphore_signal(fs); }];
		[second addCompletedHandler:^(id<MTLIOCommandBuffer> x) { dispatch_semaphore_signal(ss); }];
		[first commit];
		if (!serial) [oq enqueueBarrier];
		[second commit];
		usleep(200000);
		int held = second.status == MTLIOStatusPending;
		for (size_t i = 0; i < 65536; i++) held &= ((const uint8_t*)om.bytes)[i] == 0x5A;
		hold.signaledValue = 1;
		done = dispatch_semaphore_wait(fs, dispatch_time(DISPATCH_TIME_NOW, 20 * NSEC_PER_SEC)) == 0 &&
			dispatch_semaphore_wait(ss, dispatch_time(DISPATCH_TIME_NOW, 20 * NSEC_PER_SEC)) == 0;
		feat_io_step(&t, held && done && first.status == MTLIOStatusComplete && second.status == MTLIOStatusComplete &&
			!memcmp(om.bytes, t.d + 131072, 65536), "%s: the later command buffer waits for the earlier one and its load wins (%s, %s)",
			serial ? "a serial queue" : "a concurrent queue with enqueueBarrier", held ? "held" : "not held",
			done ? "done" : "timed out");
	}

	[[NSFileManager defaultManager] removeItemAtPath:dir error:nil];
	c->output_wrong += t.bad != 0;
	if (t.bad) feat_say(name, "wrong: %d of %d steps", t.bad, t.steps);
	else feat_say(name, "ok: %d steps", t.steps);
}

static void feat_function_pointers(struct feat_ctx* c, const char* name) {
	if (!c->dev.supportsFunctionPointers) { feat_say(name, "refused: -supportsFunctionPointers NO"); return; }
	id<MTLLibrary> lib = feat_library(name, c->dev, feat_fp_source);
	id<MTLFunction> k = lib ? feat_function(name, lib, @"feat_fp") : nil, v = k ? feat_function(name, lib, @"feat_visible") : nil;
	if (!v) { c->output_wrong++; return; }
	MTLComputePipelineDescriptor* d = [FCLS(MTLComputePipelineDescriptor) new];
	d.computeFunction = k;
	MTLLinkedFunctions* lf = [FCLS(MTLLinkedFunctions) linkedFunctions];
	lf.functions = @[ v ];
	d.linkedFunctions = lf;
	NSError* err = nil;
	feat_calling(name, c->dev, "newComputePipelineStateWithDescriptor:options:reflection:error: (a linked visible function)");
	id<MTLComputePipelineState> p = [c->dev newComputePipelineStateWithDescriptor:d options:MTLPipelineOptionNone reflection:nil error:&err];
	if (!p) { c->output_wrong++; feat_say(name, "refused: pipeline: %s", feat_err(err)); return; }
	feat_calling(name, p, "functionHandleWithFunction:");
	id<MTLFunctionHandle> h = [p functionHandleWithFunction:v];
	MTLVisibleFunctionTableDescriptor* td = [FCLS(MTLVisibleFunctionTableDescriptor) visibleFunctionTableDescriptor];
	td.functionCount = 1;
	feat_calling(name, p, "newVisibleFunctionTableWithDescriptor:");
	id<MTLVisibleFunctionTable> t = [p newVisibleFunctionTableWithDescriptor:td];
	if (!h || !t) { c->output_wrong++; feat_say(name, "refused: function handle %s, table %s", h ? "made" : "nil", t ? "made" : "nil"); return; }
	[t setFunction:h atIndex:0];
	id<MTLBuffer> out = [c->dev newBufferWithLength:64 * 4 options:MTLResourceStorageModeShared];
	if (!out.contents) { c->output_wrong++; feat_say(name, "wrong: no result buffer"); return; }
	memset(out.contents, 0xff, 64 * 4);
	id<MTLCommandBuffer> cb = [c->q commandBuffer];
	id<MTLComputeCommandEncoder> ce = [cb computeCommandEncoder];
	[ce setComputePipelineState:p];
	[ce setBuffer:out offset:0 atIndex:0];
	feat_calling(name, ce, "setVisibleFunctionTable:atBufferIndex:");
	[ce setVisibleFunctionTable:t atBufferIndex:1];
	[ce dispatchThreads:MTLSizeMake(64, 1, 1) threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
	[ce endEncoding];
	if (!feat_wait(name, cb)) { c->output_wrong++; return; }
	int wrong = 0;
	for (int i = 0; i < 64; i++) wrong += ((int32_t*)out.contents)[i] != i + 1;
	c->output_wrong += wrong != 0;
	feat_say(name, "%s: %d of 64 wrong", wrong ? "wrong" : "ok", wrong);
}

static void feat_function_pointers_two(struct feat_ctx* c, const char* name) {
	if (!c->dev.supportsFunctionPointers) { feat_say(name, "refused: -supportsFunctionPointers NO"); return; }
	id<MTLLibrary> lib = feat_library(name, c->dev, feat_fp2_source);
	id<MTLFunction> k = lib ? feat_function(name, lib, @"feat_fp2") : nil;
	id<MTLFunction> v[2] = { k ? feat_function(name, lib, @"feat_visible") : nil, k ? feat_function(name, lib, @"feat_twice") : nil };
	if (!v[0] || !v[1]) { c->output_wrong++; return; }
	MTLComputePipelineDescriptor* d = [FCLS(MTLComputePipelineDescriptor) new];
	d.computeFunction = k;
	MTLLinkedFunctions* lf = [FCLS(MTLLinkedFunctions) linkedFunctions];
	lf.functions = @[ v[0], v[1] ];
	d.linkedFunctions = lf;
	NSError* err = nil;
	feat_calling(name, c->dev, "newComputePipelineStateWithDescriptor:options:reflection:error: (two linked visible functions)");
	id<MTLComputePipelineState> p = [c->dev newComputePipelineStateWithDescriptor:d options:MTLPipelineOptionNone reflection:nil error:&err];
	if (!p) { c->output_wrong++; feat_say(name, "refused: pipeline: %s", feat_err(err)); return; }
	MTLVisibleFunctionTableDescriptor* td = [FCLS(MTLVisibleFunctionTableDescriptor) visibleFunctionTableDescriptor];
	td.functionCount = 2;
	feat_calling(name, p, "newVisibleFunctionTableWithDescriptor:");
	id<MTLVisibleFunctionTable> t = [p newVisibleFunctionTableWithDescriptor:td];
	if (!t) { c->output_wrong++; feat_say(name, "refused: no visible function table"); return; }
	for (NSUInteger i = 0; i < 2; i++) {
		feat_calling(name, p, "functionHandleWithFunction:");
		id<MTLFunctionHandle> h = [p functionHandleWithFunction:v[i]];
		if (!h) { c->output_wrong++; feat_say(name, "refused: no function handle for %s", v[i].name.UTF8String); return; }
		[t setFunction:h atIndex:i];
	}
	id<MTLBuffer> out = [c->dev newBufferWithLength:64 * 4 options:MTLResourceStorageModeShared];
	if (!out.contents) { c->output_wrong++; feat_say(name, "wrong: no result buffer"); return; }
	memset(out.contents, 0xff, 64 * 4);
	id<MTLCommandBuffer> cb = [c->q commandBuffer];
	id<MTLComputeCommandEncoder> ce = [cb computeCommandEncoder];
	[ce setComputePipelineState:p];
	[ce setBuffer:out offset:0 atIndex:0];
	feat_calling(name, ce, "setVisibleFunctionTable:atBufferIndex:");
	[ce setVisibleFunctionTable:t atBufferIndex:1];
	[ce dispatchThreads:MTLSizeMake(64, 1, 1) threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
	[ce endEncoding];
	if (!feat_wait(name, cb)) { c->output_wrong++; return; }
	// even threads call feat_visible (entry 0), odd ones feat_twice (entry 1)
	int wrong = 0, first = -1;
	const int32_t* o = out.contents;
	for (int i = 0; i < 64; i++) {
		int want = i & 1 ? i * 2 : i + 1;
		if (o[i] != want && !wrong++) first = i;
	}
	c->output_wrong += wrong != 0;
	if (wrong)
		feat_say(name, "wrong: %d of 64 wrong (first out[%d] = %d, want %d)", wrong, first, o[first],
			first & 1 ? first * 2 : first + 1);
	else
		feat_say(name, "ok: 0 of 64 wrong");
}

static void feat_ray_tracing(struct feat_ctx* c, const char* name) {
	if (!c->dev.supportsRaytracing) { feat_say(name, "refused: -supportsRaytracing NO"); return; }
	static const float tri[] = { -1, -1, 0,  1, -1, 0,  -1, 1, 0 };
	id<MTLBuffer> vb = [c->dev newBufferWithBytes:tri length:sizeof tri options:MTLResourceStorageModeShared];
	MTLAccelerationStructureTriangleGeometryDescriptor* g = [FCLS(MTLAccelerationStructureTriangleGeometryDescriptor) descriptor];
	g.vertexBuffer = vb;
	g.vertexStride = 12;
	g.triangleCount = 1;
	MTLPrimitiveAccelerationStructureDescriptor* d = [FCLS(MTLPrimitiveAccelerationStructureDescriptor) descriptor];
	d.geometryDescriptors = @[ g ];
	feat_calling(name, c->dev, "accelerationStructureSizesWithDescriptor:");
	MTLAccelerationStructureSizes sz = [c->dev accelerationStructureSizesWithDescriptor:d];
	feat_say(name, "sizes: structure %lu, build scratch %lu, refit scratch %lu", (unsigned long)sz.accelerationStructureSize,
		(unsigned long)sz.buildScratchBufferSize, (unsigned long)sz.refitScratchBufferSize);
	feat_calling(name, c->dev, "newAccelerationStructureWithSize:");
	id<MTLAccelerationStructure> as = [c->dev newAccelerationStructureWithSize:sz.accelerationStructureSize];
	if (!as) { feat_say(name, "refused: newAccelerationStructureWithSize: nil"); return; }
	id<MTLBuffer> scratch = [c->dev newBufferWithLength:sz.buildScratchBufferSize ? sz.buildScratchBufferSize : 256
		options:MTLResourceStorageModePrivate];
	id<MTLCommandBuffer> cb = [c->q commandBuffer];
	feat_calling(name, cb, "accelerationStructureCommandEncoder");
	id<MTLAccelerationStructureCommandEncoder> ae = [cb accelerationStructureCommandEncoder];
	if (!ae) { feat_say(name, "refused: accelerationStructureCommandEncoder nil"); return; }
	feat_calling(name, ae, "buildAccelerationStructure:descriptor:scratchBuffer:scratchBufferOffset:");
	[ae buildAccelerationStructure:as descriptor:d scratchBuffer:scratch scratchBufferOffset:0];
	[ae endEncoding];
	if (feat_wait(name, cb)) feat_say(name, "ok: %s", object_getClassName(as));
}

// the ones that abort on the iOS 27.3 runtime today
static void feat_lossy_texture(struct feat_ctx* c, const char* name) {
	MTLTextureDescriptor* td = [FCLS(MTLTextureDescriptor) texture2DDescriptorWithPixelFormat:MTLPixelFormatBGRA8Unorm width:64 height:64
		mipmapped:NO];
	td.usage = MTLTextureUsageRenderTarget | MTLTextureUsageShaderRead;
	td.storageMode = MTLStorageModePrivate;
	if (!feat_responds(name, td, "setCompressionType:")) return;
	td.compressionType = MTLTextureCompressionTypeLossy;
	feat_calling(name, c->dev, "newTextureWithDescriptor: (lossy BGRA8 64x64 private render target)");
	id<MTLTexture> t = [c->dev newTextureWithDescriptor:td];
	if (!t) feat_say(name, "refused: newTextureWithDescriptor: nil");
	else feat_say(name, "ok: %s compressionType %ld", object_getClassName(t),
		[t respondsToSelector:@selector(compressionType)] ? (long)t.compressionType : -1L);
}

static void feat_mesh_pipeline(struct feat_ctx* c, const char* name) {
	Class dc = FCLS(MTLMeshRenderPipelineDescriptor);
	if (!dc) { c->output_wrong++; feat_say(name, "missing: class MTLMeshRenderPipelineDescriptor"); return; }
	if (!feat_responds(name, c->dev, "newRenderPipelineStateWithMeshDescriptor:options:reflection:error:")) { c->output_wrong++; return; }
	id<MTLLibrary> lib = feat_library(name, c->dev, feat_mesh_source);
	id<MTLFunction> of = lib ? feat_function(name, lib, @"feat_object") : nil, mf = of ? feat_function(name, lib, @"feat_mesh") : nil,
		ff = mf ? feat_function(name, lib, @"feat_mesh_fragment") : nil;
	if (!ff) { c->output_wrong++; return; }
	MTLMeshRenderPipelineDescriptor* d = [dc new];
	d.objectFunction = of;
	d.meshFunction = mf;
	d.fragmentFunction = ff;
	d.colorAttachments[0].pixelFormat = MTLPixelFormatBGRA8Unorm;
	NSError* err = nil;
	feat_calling(name, c->dev, "newRenderPipelineStateWithMeshDescriptor:options:reflection:error:");
	id<MTLRenderPipelineState> p = [c->dev newRenderPipelineStateWithMeshDescriptor:d options:MTLPipelineOptionNone reflection:nil error:&err];
	if (!p) { c->output_wrong++; feat_say(name, "refused: %s", feat_err(err)); return; }
	id<MTLTexture> t = feat_target(c->dev, MTLStorageModeShared);
	if (!t) { c->output_wrong++; feat_say(name, "wrong: no mesh target"); return; }
	id<MTLCommandBuffer> cb = [c->q commandBuffer];
	id<MTLRenderCommandEncoder> re = [cb renderCommandEncoderWithDescriptor:rpass(t, MTLClearColorMake(0, 0, 0, 1))];
	[re setRenderPipelineState:p];
	feat_calling(name, re, "drawMeshThreadgroups:threadsPerObjectThreadgroup:threadsPerMeshThreadgroup:");
	[re drawMeshThreadgroups:MTLSizeMake(1, 1, 1) threadsPerObjectThreadgroup:MTLSizeMake(1, 1, 1) threadsPerMeshThreadgroup:MTLSizeMake(1, 1, 1)];
	[re endEncoding];
	if (!feat_wait(name, cb)) { c->output_wrong++; return; }
	// Viewport Y points down. The top-left rule excludes this triangle's
	// right edge, so the pixel centres on x == y retain the black clear.
	uint8_t pixels[64 * 64 * 4];
	memset(pixels, 0xa5, sizeof pixels);
	[t getBytes:pixels bytesPerRow:256 fromRegion:MTLRegionMake2D(0, 0, 64, 64) mipmapLevel:0];
	int wrong = 0;
	for (int y = 0; y < 64; y++) for (int x = 0; x < 64; x++) {
		const uint8_t* bgra = pixels + 4 * (y * 64 + x);
		wrong += bgra[0] != 0 || bgra[1] != 0 || bgra[2] != (x < y ? 255 : 0) || bgra[3] != 255;
	}
	c->output_wrong += wrong != 0;
	feat_say(name, "%s: %d of 4096 mesh pixels wrong", wrong ? "wrong" : "ok", wrong);
}

// The tile render pipeline's other entry points, in either mode: the completion handler form answers as the reflection
// form did (`made`), a render pipeline's requiredThreadsPerTileThreadgroup is {0, 0, 0} (it has no tile function), a
// render encoder's tile stage takes every bind with no tile render pipeline bound (the command buffer completes), and
// dispatchThreadsPerTile: without one fails its command buffer. None of it may abort or raise.
static void feat_tile_entries(struct feat_ctx* c, const char* name, MTLTileRenderPipelineDescriptor* d, int made) {
	if (feat_responds(name, c->dev, "newRenderPipelineStateWithTileDescriptor:options:completionHandler:")) {
		dispatch_semaphore_t done = dispatch_semaphore_create(0);
		__block id<MTLRenderPipelineState> ap = nil;
		__block NSError* aerr = nil;
		feat_calling(name, c->dev, "newRenderPipelineStateWithTileDescriptor:options:completionHandler:");
		[c->dev newRenderPipelineStateWithTileDescriptor:d options:MTLPipelineOptionNone
			completionHandler:^(id<MTLRenderPipelineState> s, MTLRenderPipelineReflection* r, NSError* e) {
				(void)r;
				ap = s;
				aerr = e;
				dispatch_semaphore_signal(done);
			}];
		if (dispatch_semaphore_wait(done, dispatch_time(DISPATCH_TIME_NOW, 30 * NSEC_PER_SEC))) {
			c->output_wrong++;
			feat_say(name, "async: no completion in 30 s");
		} else if ((ap != nil) != made) {
			c->output_wrong++;
			feat_say(name, "wrong: sync and async tile pipeline results differ");
		} else if (ap)
			feat_say(name, "async: a tile render pipeline (%s)", object_getClassName(ap));
		else {
			if (!probe_translating(c->dev) || !strstr(feat_err(aerr), "tile render pipelines run only on native AGX"))
				c->output_wrong++;
			feat_say(name, "async refused: %s", feat_err(aerr));
		}
	} else c->output_wrong++;
	NSError* err = nil;
	dispatch_data_t dd = dispatch_data_create(probe_metallib, probe_metallib_len, NULL, DISPATCH_DATA_DESTRUCTOR_DEFAULT);
	id<MTLLibrary> plib = [c->dev newLibraryWithData:dd error:&err];
	id<MTLRenderPipelineState> rp = plib ? rpipe(c->dev, plib, @"tri_vs", @"color_fs", MTLPixelFormatBGRA8Unorm,
		MTLPixelFormatInvalid, 1, nil, NO) : nil;
	if (!rp) { c->output_wrong++; feat_say(name, "refused: render pipeline tri_vs/color_fs: %s", feat_err(err)); }
	else if (feat_responds(name, rp, "requiredThreadsPerTileThreadgroup")) {
		feat_calling(name, rp, "requiredThreadsPerTileThreadgroup");
		MTLSize z = rp.requiredThreadsPerTileThreadgroup;
		if (z.width || z.height || z.depth) c->output_wrong++;
		feat_say(name, "requiredThreadsPerTileThreadgroup of a render pipeline: {%lu, %lu, %lu}", (unsigned long)z.width,
			(unsigned long)z.height, (unsigned long)z.depth);
	} else c->output_wrong++;
	id<MTLTexture> t = feat_target(c->dev, MTLStorageModePrivate), bt = feat_target(c->dev, MTLStorageModePrivate);
	id<MTLBuffer> b = [c->dev newBufferWithLength:256 options:MTLResourceStorageModeShared];
	id<MTLSamplerState> s = [c->dev newSamplerStateWithDescriptor:[FCLS(MTLSamplerDescriptor) new]];
	__unsafe_unretained id<MTLBuffer> bs[2] = { b, b };
	__unsafe_unretained id<MTLTexture> ts[2] = { bt, nil };
	__unsafe_unretained id<MTLSamplerState> ss[2] = { s, s };
	NSUInteger os[2] = { 0, 16 };
	float lo[2] = { 0, 0 }, hi[2] = { 4, 8 };
	uint32_t word = 7;
	id<MTLCommandBuffer> cb = [c->q commandBuffer];
	id<MTLRenderCommandEncoder> re = [cb renderCommandEncoderWithDescriptor:rpass(t, MTLClearColorMake(0, 0, 0, 1))];
	feat_calling(name, re, "setTileBytes:length:atIndex:");
	[re setTileBytes:&word length:sizeof word atIndex:0];
	feat_calling(name, re, "setTileBuffer:offset:atIndex:");
	[re setTileBuffer:b offset:0 atIndex:1];
	feat_calling(name, re, "setTileBuffers:offsets:withRange:");
	[re setTileBuffers:bs offsets:os withRange:NSMakeRange(2, 2)];
	feat_calling(name, re, "setTileBufferOffset:atIndex:");
	[re setTileBufferOffset:32 atIndex:1];
	feat_calling(name, re, "setTileTexture:atIndex:");
	[re setTileTexture:bt atIndex:0];
	feat_calling(name, re, "setTileTextures:withRange:");
	[re setTileTextures:ts withRange:NSMakeRange(1, 2)];
	feat_calling(name, re, "setTileSamplerState:atIndex:");
	[re setTileSamplerState:s atIndex:0];
	feat_calling(name, re, "setTileSamplerState:lodMinClamp:lodMaxClamp:atIndex:");
	[re setTileSamplerState:s lodMinClamp:0 lodMaxClamp:4 atIndex:1];
	feat_calling(name, re, "setTileSamplerStates:withRange:");
	[re setTileSamplerStates:ss withRange:NSMakeRange(2, 2)];
	feat_calling(name, re, "setTileSamplerStates:lodMinClamps:lodMaxClamps:withRange:");
	[re setTileSamplerStates:ss lodMinClamps:lo lodMaxClamps:hi withRange:NSMakeRange(4, 2)];
	feat_calling(name, re, "setThreadgroupMemoryLength:offset:atIndex:");
	[re setThreadgroupMemoryLength:256 offset:0 atIndex:0];
	[re endEncoding];
	if (feat_wait(name, cb)) feat_say(name, "binds: 11 tile stage calls with no tile render pipeline bound, completed");
	else c->output_wrong++;
	cb = [c->q commandBuffer];
	re = [cb renderCommandEncoderWithDescriptor:rpass(t, MTLClearColorMake(0, 0, 0, 1))];
	feat_calling(name, re, "dispatchThreadsPerTile:");
	printf("EXPECT-REFUSAL any tile-pipeline dispatchThreadsPerTile:{16, 16, 1}: no tile render pipeline is bound\n");
	[re dispatchThreadsPerTile:MTLSizeMake(16, 16, 1)];
	[re endEncoding];
	if (feat_wait(name, cb) || cb.status != MTLCommandBufferStatusError) {
		c->output_wrong++;
		feat_say(name, "wrong: unbound tile dispatch ended with status %lu", (unsigned long)cb.status);
	}
}

// Phase B: the tile function rewrites colour attachment 0 of a 64x64 BGRA8Unorm pass (2 x 2 tiles of 32x32, the tile of
// one such attachment at one sample) twice, k first from setTileBytes (set before the pipeline) and then from
// setTileBuffer + setTileBufferOffset (the buffer's first float4 is wrong on purpose). Cleared to (40, 80, 120, 255), every
// pixel ends (R, G, B, A) = (4 lx + ly % 4 + 8, 4 lx + ly % 4, 100, 255), (lx, ly) its position in its tile. Before that,
// the state's own answers.
static void feat_tile_pixels(struct feat_ctx* c, const char* name, id<MTLRenderPipelineState> p) {
	MTLSize rt = MTLSizeMake(0, 0, 0);
	NSUInteger sample = 0, memory = 0, most = 0;
	BOOL matches = NO;
	if (feat_responds(name, p, "requiredThreadsPerTileThreadgroup")) {
		feat_calling(name, p, "requiredThreadsPerTileThreadgroup");
		rt = p.requiredThreadsPerTileThreadgroup;
	}
	feat_calling(name, p, "threadgroupSizeMatchesTileSize");
	matches = p.threadgroupSizeMatchesTileSize;
	feat_calling(name, p, "imageblockSampleLength");
	sample = p.imageblockSampleLength;
	feat_calling(name, p, "imageblockMemoryLengthForDimensions:");
	memory = [p imageblockMemoryLengthForDimensions:MTLSizeMake(32, 32, 1)];
	feat_calling(name, p, "maxTotalThreadsPerThreadgroup");
	most = p.maxTotalThreadsPerThreadgroup;
	feat_say(name, "state: requiredThreadsPerTileThreadgroup {%lu, %lu, %lu} threadgroupSizeMatchesTileSize %d "
		"imageblockSampleLength %lu imageblockMemoryLengthForDimensions:{32, 32, 1} %lu maxTotalThreadsPerThreadgroup %lu",
		(unsigned long)rt.width, (unsigned long)rt.height, (unsigned long)rt.depth, (int)matches, (unsigned long)sample,
		(unsigned long)memory, (unsigned long)most);
	id<MTLTexture> t = feat_target(c->dev, MTLStorageModeShared);
	const float k1[4] = { 16 / 255.f, 0, 32 / 255.f, 0 };
	const float kb[8] = { 200 / 255.f, 200 / 255.f, 200 / 255.f, 0, 8 / 255.f, 0, 4 / 255.f, 0 };
	id<MTLBuffer> b = [c->dev newBufferWithBytes:kb length:sizeof kb options:MTLResourceStorageModeShared];
	id<MTLCommandBuffer> cb = [c->q commandBuffer];
	id<MTLRenderCommandEncoder> re = [cb renderCommandEncoderWithDescriptor:rpass(t, MTLClearColorMake(40 / 255., 80 / 255.,
		120 / 255., 1))];
	int tile = re.tileWidth == 32 && re.tileHeight == 32;
	if (!tile) c->output_wrong++;
	feat_say(name, "%s: pass: tileWidth %lu tileHeight %lu (32 is right)", tile ? "ok" : "wrong", (unsigned long)re.tileWidth,
		(unsigned long)re.tileHeight);
	feat_calling(name, re, "setTileBytes:length:atIndex:");
	[re setTileBytes:k1 length:sizeof k1 atIndex:0];
	[re setRenderPipelineState:p];
	feat_calling(name, re, "dispatchThreadsPerTile:");
	[re dispatchThreadsPerTile:MTLSizeMake(32, 32, 1)];
	feat_calling(name, re, "setTileBuffer:offset:atIndex:");
	[re setTileBuffer:b offset:0 atIndex:0];
	feat_calling(name, re, "setTileBufferOffset:atIndex:");
	[re setTileBufferOffset:16 atIndex:0];
	[re dispatchThreadsPerTile:MTLSizeMake(32, 32, 1)];
	[re endEncoding];
	if (!feat_wait(name, cb)) { c->output_wrong++; return; }
	uint8_t px[64 * 64 * 4];
	memset(px, 0xa5, sizeof px);
	[t getBytes:px bytesPerRow:256 fromRegion:MTLRegionMake2D(0, 0, 64, 64) mipmapLevel:0];
	int bad = 0, fx = -1, fy = -1;
	for (int y = 0; y < 64; y++) for (int x = 0; x < 64; x++) {
		int g = 4 * (x % 32) + (y % 32) % 4;
		const uint8_t want[4] = { 100, (uint8_t)g, (uint8_t)(g + 8), 255 };     // B, G, R, A
		if (memcmp(px + (y * 64 + x) * 4, want, 4)) { if (!bad++) { fx = x; fy = y; } }
	}
	if (!bad) {
		feat_say(name, "ok: pixels: 4096 of 4096 exact after two tile dispatches (setTileBytes, then setTileBuffer + "
			"setTileBufferOffset)");
		return;
	}
	const uint8_t* f = px + (fy * 64 + fx) * 4;
	int g = 4 * (fx % 32) + (fy % 32) % 4;
	c->output_wrong++;
	feat_say(name, "wrong: pixels: %d of 4096 not exact after two tile dispatches; first (%d, %d) BGRA %u,%u,%u,%u, not "
		"%u,%u,%u,%u", bad, fx, fy, f[0], f[1], f[2], f[3], 100u, (unsigned)g, (unsigned)g + 8, 255u);
}

// imageblockSampleLength and imageblockMemoryLengthForDimensions: of a state whose function names an explicit imageblock
static void feat_tile_explicit(struct feat_ctx* c, const char* name) {
	id<MTLLibrary> lib = feat_library(name, c->dev, feat_tile_struct_source);
	id<MTLFunction> tf = lib ? feat_function(name, lib, @"feat_tile_struct") : nil;
	if (!tf) { c->output_wrong++; return; }
	MTLTileRenderPipelineDescriptor* d = [FCLS(MTLTileRenderPipelineDescriptor) new];
	d.tileFunction = tf;
	d.colorAttachments[0].pixelFormat = MTLPixelFormatBGRA8Unorm;
	d.threadgroupSizeMatchesTileSize = YES;
	NSError* err = nil;
	id<MTLRenderPipelineState> p = [c->dev newRenderPipelineStateWithTileDescriptor:d options:MTLPipelineOptionNone reflection:nil error:&err];
	if (!p) { c->output_wrong++; feat_say(name, "refused: explicit imageblock: %s", feat_err(err)); return; }
	NSUInteger sample = p.imageblockSampleLength, memory = [p imageblockMemoryLengthForDimensions:MTLSizeMake(32, 32, 1)];
	int ok = sample == 24 && memory == 24 * 32 * 32;
	if (!ok) c->output_wrong++;
	feat_say(name, "%s: explicit imageblock of 16 bytes beside BGRA8Unorm: imageblockSampleLength %lu (24 is "
		"right), imageblockMemoryLengthForDimensions:{32, 32, 1} %lu", ok ? "ok" : "wrong", (unsigned long)sample, (unsigned long)memory);
}

static void feat_tile_pipeline(struct feat_ctx* c, const char* name) {
	Class dc = FCLS(MTLTileRenderPipelineDescriptor);
	if (!dc) { c->output_wrong++; feat_say(name, "missing: class MTLTileRenderPipelineDescriptor"); return; }
	if (!feat_responds(name, c->dev, "newRenderPipelineStateWithTileDescriptor:options:reflection:error:")) { c->output_wrong++; return; }
	id<MTLLibrary> lib = feat_library(name, c->dev, feat_tile_source);
	id<MTLFunction> tf = lib ? feat_function(name, lib, @"feat_tile") : nil;
	if (!tf) { c->output_wrong++; return; }
	MTLTileRenderPipelineDescriptor* d = [dc new];
	printf("EXPECT-REFUSAL plain tile-pipeline tile render pipeline feat_tile: mtlvk refused: tile render pipelines run only on native AGX\n");
	d.tileFunction = tf;
	d.colorAttachments[0].pixelFormat = MTLPixelFormatBGRA8Unorm;
	d.threadgroupSizeMatchesTileSize = YES;
	NSError* err = nil;
	feat_calling(name, c->dev, "newRenderPipelineStateWithTileDescriptor:options:reflection:error:");
	id<MTLRenderPipelineState> p = [c->dev newRenderPipelineStateWithTileDescriptor:d options:MTLPipelineOptionNone reflection:nil error:&err];
	if (p) feat_say(name, "made: %s", object_getClassName(p));
	else {
		if (!probe_translating(c->dev) || !strstr(feat_err(err), "tile render pipelines run only on native AGX"))
			c->output_wrong++;
		feat_say(name, "refused: %s", feat_err(err));
	}
	if (p) feat_tile_pixels(c, name, p);
	if (p) feat_tile_explicit(c, name);
	feat_tile_entries(c, name, d, p != nil);
}

// icb: indirect command buffers, each step a line "FEATURE icb <step>: ok|wrong|refused: ...". Encoded on the CPU
// (render, render that inherits pipeline and buffers, compute), the blit encoder's copy, optimize and reset and the
// buffer's own resetWithRange:, encoded on the GPU by a kernel (compute and render: the argument encoder's indirect
// command buffer and pipeline state setters), and two refusals that must fail their command buffer with an error that names them. Every result is
// read back: pixels of the render target, words of the buffer.
static const char feat_icb_source[] =
	"#include <metal_stdlib>\n"
	"using namespace metal;\n"
	"struct FeatIcbV { float4 pos [[position]]; float4 color; };\n"
	"vertex FeatIcbV feat_icb_vs(uint vid [[vertex_id]], const device float4* pos [[buffer(0)]],\n"
	"\tconst device float4* col [[buffer(1)]]) {\n"
	"\tFeatIcbV o;\n"
	"\to.pos = float4(pos[vid].xyz, 1.0);\n"
	"\to.color = col[vid];\n"
	"\treturn o;\n"
	"}\n"
	"fragment float4 feat_icb_fs(FeatIcbV in [[stage_in]]) { return in.color; }\n"
	"kernel void feat_icb_fill(device uint* out [[buffer(0)]], uint i [[thread_position_in_grid]]) { out[i] = i * 3 + 7; }\n";

static const char feat_icb_gpu_source[] =
	"#include <metal_stdlib>\n"
	"using namespace metal;\n"
	"struct FeatIcbCompute { command_buffer cmds [[id(0)]]; compute_pipeline_state pso [[id(1)]]; };\n"
	"kernel void feat_icb_encode_compute(device FeatIcbCompute& a [[buffer(0)]], device uint* out [[buffer(1)]],\n"
	"\tuint i [[thread_position_in_grid]]) {\n"
	"\tcompute_command c(a.cmds, i);\n"
	"\tc.set_compute_pipeline_state(a.pso);\n"
	"\tc.set_kernel_buffer(out + 32 * i, 0);\n"
	"\tc.concurrent_dispatch_threadgroups(uint3(1, 1, 1), uint3(32, 1, 1));\n"
	"}\n"
	"struct FeatIcbRender { command_buffer cmds [[id(0)]]; };\n"
	"kernel void feat_icb_encode_render(device FeatIcbRender& a [[buffer(0)]], const device float4* pos [[buffer(1)]],\n"
	"\tconst device float4* col [[buffer(2)]], uint i [[thread_position_in_grid]]) {\n"
	"\trender_command c(a.cmds, i);\n"
	"\tc.set_vertex_buffer(pos, 0);\n"
	"\tc.set_vertex_buffer(col, 1);\n"
	"\tc.draw_primitives(primitive_type::triangle, 0, 3, 1, 0);\n"
	"}\n";

struct feat_icbs {
	struct feat_ctx* c;
	const char* name;
	id<MTLRenderPipelineState> rp;     // feat_icb_vs/fs, supportIndirectCommandBuffers
	id<MTLComputePipelineState> fill;  // feat_icb_fill, supportIndirectCommandBuffers
	id<MTLBuffer> pos, col;            // the triangle of tri_wrong
	int ok, bad, plain_refusals;
};

static void feat_step(struct feat_icbs* s, const char* step, const char* result, const char* fmt, ...) __attribute__((format(printf, 4, 5)));
static void feat_step(struct feat_icbs* s, const char* step, const char* result, const char* fmt, ...) {
	va_list ap;
	va_start(ap, fmt);
	printf("FEATURE %s %s: %s: ", s->name, step, result);
	vprintf(fmt, ap);
	printf("\n");
	fflush(stdout);
	va_end(ap);
	if (!strcmp(result, "ok")) s->ok++;
	else {
		s->bad++;
		if (!strcmp(result, "wrong")) s->c->icb_wrong++;
	}
}

static id<MTLIndirectCommandBuffer> feat_icb_new(struct feat_icbs* s, const char* step, MTLIndirectCommandType t, BOOL pipeline,
	BOOL buffers, NSUInteger vertexBinds, NSUInteger kernelBinds, NSUInteger n) {
	MTLIndirectCommandBufferDescriptor* d = [FCLS(MTLIndirectCommandBufferDescriptor) new];
	d.commandTypes = t;
	d.inheritPipelineState = pipeline;
	d.inheritBuffers = buffers;
	d.maxVertexBufferBindCount = vertexBinds;
	d.maxFragmentBufferBindCount = 0;
	d.maxKernelBufferBindCount = kernelBinds;
	feat_calling(s->name, s->c->dev, "newIndirectCommandBufferWithDescriptor:maxCommandCount:options:");
	id<MTLIndirectCommandBuffer> icb = [s->c->dev newIndirectCommandBufferWithDescriptor:d maxCommandCount:n
		options:MTLResourceStorageModeShared];
	if (!icb) feat_step(s, step, "refused", "newIndirectCommandBufferWithDescriptor: nil (libsimshim says why on stderr)");
	return icb;
}

// commit and wait: 1 completed; 0 failed (said, unless `quiet`: the error is the caller's to judge)
static int feat_icb_run(struct feat_icbs* s, const char* step, id<MTLCommandBuffer> cb, int quiet) {
	[cb commit];
	[cb waitUntilCompleted];
	if (cb.status == MTLCommandBufferStatusCompleted) return 1;
	if (!quiet) feat_step(s, step, "refused", "command buffer status %lu: %s", (unsigned long)cb.status, feat_err(cb.error));
	return 0;
}

static void feat_icb_fill_sentinel(id<MTLBuffer> b) {
	uint32_t* o = b.contents;
	for (NSUInteger i = 0; i < b.length / 4; i++) o[i] = 0xdeadbeefu;
}
// words of `b`: [0, n) i * 3 + 7 within each group of `group` words (feat_icb_fill), the rest the sentinel
static int feat_icb_words_wrong(id<MTLBuffer> b, NSUInteger n, NSUInteger group) {
	const uint32_t* o = b.contents;
	int bad = 0;
	for (NSUInteger i = 0; i < b.length / 4; i++)
		bad += o[i] != (i < n ? (uint32_t)(i % group) * 3 + 7 : 0xdeadbeefu);
	return bad;
}

// the triangle drawn by an indirect command buffer executed in a render pass (encoder state set by `bind`)
static void feat_icb_draw(struct feat_icbs* s, const char* step, id<MTLIndirectCommandBuffer> icb, NSUInteger n, BOOL bind,
	id<MTLCommandBuffer> cb) {
	id<MTLTexture> t = feat_target(s->c->dev, MTLStorageModeShared);
	id<MTLRenderCommandEncoder> re = [cb renderCommandEncoderWithDescriptor:rpass(t, MTLClearColorMake(0, 1, 0, 1))];
	[re setRenderPipelineState:s->rp];
	if (bind) {
		[re setVertexBuffer:s->pos offset:0 atIndex:0];
		[re setVertexBuffer:s->col offset:0 atIndex:1];
	}
	[re useResource:s->pos usage:MTLResourceUsageRead stages:MTLRenderStageVertex];
	[re useResource:s->col usage:MTLResourceUsageRead stages:MTLRenderStageVertex];
	feat_calling(s->name, re, "executeCommandsInBuffer:withRange:");
	[re executeCommandsInBuffer:icb withRange:NSMakeRange(0, n)];
	[re endEncoding];
	if (!feat_icb_run(s, step, cb, 0)) return;
	static uint8_t px[64 * 64 * 4];
	[t getBytes:px bytesPerRow:256 fromRegion:MTLRegionMake2D(0, 0, 64, 64) mipmapLevel:0];
	int inside = 0, bad = tri_wrong(px, 256, 1, &inside);
	feat_step(s, step, bad || !inside ? "wrong" : "ok", "%d of 4096 pixels wrong (%d inside the triangle), (8,40) = %u,%u,%u", bad,
		inside, px[40 * 256 + 8 * 4 + 2], px[40 * 256 + 8 * 4 + 1], px[40 * 256 + 8 * 4]);
}

static void feat_icb_render_cpu(struct feat_icbs* s, BOOL inherit) {
	const char* step = inherit ? "cpu-render-inherit" : "cpu-render";
	id<MTLIndirectCommandBuffer> icb = feat_icb_new(s, step, MTLIndirectCommandTypeDraw, inherit, inherit, inherit ? 0 : 2, 0, 2);
	if (!icb) return;
	id<MTLIndirectRenderCommand> rc = [icb indirectRenderCommandAtIndex:0];
	if (!inherit) {
		[rc setRenderPipelineState:s->rp];
		[rc setVertexBuffer:s->pos offset:0 atIndex:0];
		[rc setVertexBuffer:s->col offset:0 atIndex:1];
	}
	[rc drawPrimitives:MTLPrimitiveTypeTriangle vertexStart:0 vertexCount:3 instanceCount:1 baseInstance:0];
	[[icb indirectRenderCommandAtIndex:1] reset];
	feat_icb_draw(s, step, icb, 2, inherit, [s->c->q commandBuffer]);
}

// a compute encoder that executes [0, n) of `icb`, writing `out`
static void feat_icb_execute(id<MTLCommandBuffer> cb, id<MTLIndirectCommandBuffer> icb, NSUInteger n, id<MTLBuffer> out) {
	id<MTLComputeCommandEncoder> ce = [cb computeCommandEncoder];
	[ce useResource:out usage:MTLResourceUsageWrite];
	[ce executeCommandsInBuffer:icb withRange:NSMakeRange(0, n)];
	[ce endEncoding];
}

static void feat_icb_encode_fill(struct feat_icbs* s, id<MTLIndirectCommandBuffer> icb, NSUInteger i, id<MTLBuffer> out) {
	id<MTLIndirectComputeCommand> k = [icb indirectComputeCommandAtIndex:i];
	[k setComputePipelineState:s->fill];
	[k setKernelBuffer:out offset:0 atIndex:0];
	[k concurrentDispatchThreadgroups:MTLSizeMake(2, 1, 1) threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
}

static void feat_icb_compute_cpu(struct feat_icbs* s) {
	id<MTLDevice> dev = s->c->dev;
	id<MTLBuffer> out = [dev newBufferWithLength:128 * 4 options:MTLResourceStorageModeShared];
	id<MTLIndirectCommandBuffer> icb = feat_icb_new(s, "cpu-compute", MTLIndirectCommandTypeConcurrentDispatch, NO, NO, 0, 1, 2);
	id<MTLIndirectCommandBuffer> dst = icb ? feat_icb_new(s, "cpu-compute", MTLIndirectCommandTypeConcurrentDispatch, NO, NO, 0, 1, 2) : nil;
	if (!dst) return;
	feat_icb_encode_fill(s, icb, 0, out);  // 64 threads
	[[icb indirectComputeCommandAtIndex:1] reset];
	feat_icb_fill_sentinel(out);
	id<MTLCommandBuffer> cb = [s->c->q commandBuffer];
	feat_calling(s->name, cb, "computeCommandEncoder executeCommandsInBuffer:withRange:");
	feat_icb_execute(cb, icb, 2, out);
	if (feat_icb_run(s, "cpu-compute", cb, 0)) {
		int bad = feat_icb_words_wrong(out, 64, 64);
		feat_step(s, "cpu-compute", bad ? "wrong" : "ok", "%d of 128 words wrong (64 written, 64 left)", bad);
	}

	// the blit encoder: command 0 copied to the other buffer's 1, that one optimized, this one reset, then executed
	feat_icb_fill_sentinel(out);
	cb = [s->c->q commandBuffer];
	id<MTLBlitCommandEncoder> be = [cb blitCommandEncoder];
	feat_calling(s->name, be, "copyIndirectCommandBuffer:sourceRange:destination:destinationIndex:");
	[be copyIndirectCommandBuffer:icb sourceRange:NSMakeRange(0, 1) destination:dst destinationIndex:1];
	feat_calling(s->name, be, "optimizeIndirectCommandBuffer:withRange:");
	[be optimizeIndirectCommandBuffer:dst withRange:NSMakeRange(0, 2)];
	feat_calling(s->name, be, "resetCommandsInBuffer:withRange:");
	[be resetCommandsInBuffer:icb withRange:NSMakeRange(0, 2)];
	[be endEncoding];
	feat_icb_execute(cb, icb, 2, out);
	if (feat_icb_run(s, "blit-reset", cb, 0)) {
		int bad = feat_icb_words_wrong(out, 0, 1);
		feat_step(s, "blit-reset", bad ? "wrong" : "ok", "the reset buffer wrote %d of 128 words", bad);
	}
	cb = [s->c->q commandBuffer];
	feat_icb_execute(cb, dst, 2, out);
	if (feat_icb_run(s, "blit-copy", cb, 0)) {
		int bad = feat_icb_words_wrong(out, 64, 64);
		feat_step(s, "blit-copy", bad ? "wrong" : "ok", "the copied command: %d of 128 words wrong", bad);
	}

	// the buffer's own reset
	feat_icb_fill_sentinel(out);
	feat_calling(s->name, dst, "resetWithRange:");
	[dst resetWithRange:NSMakeRange(0, 2)];
	cb = [s->c->q commandBuffer];
	feat_icb_execute(cb, dst, 2, out);
	if (feat_icb_run(s, "reset-range", cb, 0)) {
		int bad = feat_icb_words_wrong(out, 0, 1);
		feat_step(s, "reset-range", bad ? "wrong" : "ok", "the reset buffer wrote %d of 128 words", bad);
	}

	// a buffer with commands encoded on the CPU has a gpuResourceID for kernels to encode it too, and the CPU encodes on
	// after it: both of its commands run. The plain build refuses it (its gpuResourceID is 0 and every later execution
	// fails by name)
	feat_icb_encode_fill(s, dst, 0, out);
	feat_calling(s->name, dst, "gpuResourceID (of a buffer encoded on the CPU)");
	printf("EXPECT-REFUSAL plain icb mixing CPU and GPU encoding is not implemented\n");
	uint64_t rid = dst.gpuResourceID._impl;
	if (rid) {
		id<MTLIndirectComputeCommand> k = [dst indirectComputeCommandAtIndex:1];
		feat_calling(s->name, k, "setKernelBuffer:offset:atIndex: (after gpuResourceID)");
		[k setComputePipelineState:s->fill];
		[k setKernelBuffer:out offset:64 * 4 atIndex:0];
		[k concurrentDispatchThreadgroups:MTLSizeMake(2, 1, 1) threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
	}
	feat_icb_fill_sentinel(out);
	cb = [s->c->q commandBuffer];
	feat_icb_execute(cb, dst, 2, out);
	int done = feat_icb_run(s, "mixing", cb, 1);
	NSString* why = cb.error.localizedDescription;
	int bad = feat_icb_words_wrong(out, rid ? 128 : 0, 64);
	if (!bad && ((rid && done) || (!rid && !done && [why containsString:@"mixing CPU and GPU encoding"])))
		feat_step(s, "mixing", "ok", "gpuResourceID %llu, %s", (unsigned long long)rid,
			done ? "both commands ran" : why.UTF8String);
	else
		feat_step(s, "mixing", "wrong", "gpuResourceID %llu, status %lu, %d of 128 words wrong, error: %s", (unsigned long long)rid,
			(unsigned long)cb.status, bad, feat_err(cb.error));
}

// a kernel that encodes into `icb` (the argument encoder's setters), then the buffer executed
static id<MTLComputePipelineState> feat_icb_encoder(struct feat_icbs* s, const char* step, id<MTLLibrary> lib, NSString* fn_,
	id<MTLFunction>* fn) {
	*fn = [lib newFunctionWithName:fn_];
	if (!*fn) {
		feat_step(s, step, "refused", "no function %s", fn_.UTF8String);
		return nil;
	}
	NSError* err = nil;
	feat_calling(s->name, s->c->dev, "newComputePipelineStateWithFunction:error: (a kernel that encodes an indirect command buffer)");
	id<MTLComputePipelineState> p = [s->c->dev newComputePipelineStateWithFunction:*fn error:&err];
	if (!p) {
		const char* why = feat_err(err);
		if (probe_translating(s->c->dev) && strstr(why, fn_.UTF8String) &&
			strstr(why, "encodes indirect command buffers on the GPU (air.command_buffer): only kernels on the native build"))
			s->plain_refusals++;
		feat_step(s, step, "refused", "the encoding kernel's pipeline: %s", why);
	}
	return p;
}

static void feat_icb_compute_gpu(struct feat_icbs* s, id<MTLLibrary> lib) {
	const char* step = "gpu-compute";
	id<MTLFunction> fn = nil;
	printf("EXPECT-REFUSAL plain icb function feat_icb_encode_compute encodes indirect command buffers on the GPU (air.command_buffer): only kernels on the native build\n");
	id<MTLComputePipelineState> enc = feat_icb_encoder(s, step, lib, @"feat_icb_encode_compute", &fn);
	id<MTLIndirectCommandBuffer> icb = enc ? feat_icb_new(s, step, MTLIndirectCommandTypeConcurrentDispatch, NO, NO, 0, 1, 4) : nil;
	if (!icb) return;
	id<MTLDevice> dev = s->c->dev;
	id<MTLArgumentEncoder> ae = [fn newArgumentEncoderWithBufferIndex:0];
	id<MTLBuffer> arg = [dev newBufferWithLength:ae.encodedLength options:MTLResourceStorageModeShared];
	[ae setArgumentBuffer:arg offset:0];
	feat_calling(s->name, ae, "setIndirectCommandBuffer:atIndex:");
	[ae setIndirectCommandBuffer:icb atIndex:0];
	feat_calling(s->name, ae, "setComputePipelineState:atIndex:");
	[ae setComputePipelineState:s->fill atIndex:1];
	id<MTLBuffer> out = [dev newBufferWithLength:160 * 4 options:MTLResourceStorageModeShared];
	feat_icb_fill_sentinel(out);
	id<MTLCommandBuffer> cb = [s->c->q commandBuffer];
	id<MTLComputeCommandEncoder> ce = [cb computeCommandEncoder];
	[ce setComputePipelineState:enc];
	[ce setBuffer:arg offset:0 atIndex:0];
	[ce setBuffer:out offset:0 atIndex:1];
	[ce useResource:icb usage:MTLResourceUsageWrite];
	[ce dispatchThreadgroups:MTLSizeMake(1, 1, 1) threadsPerThreadgroup:MTLSizeMake(4, 1, 1)];
	[ce endEncoding];
	feat_icb_execute(cb, icb, 4, out);
	if (!feat_icb_run(s, step, cb, 0)) return;
	int bad = feat_icb_words_wrong(out, 128, 32);
	feat_step(s, step, bad ? "wrong" : "ok", "4 dispatches encoded by a kernel: %d of 160 words wrong (gpuResourceID %llu, pipeline %llu)",
		bad, (unsigned long long)icb.gpuResourceID._impl, (unsigned long long)s->fill.gpuResourceID._impl);
}

static void feat_icb_render_gpu(struct feat_icbs* s, id<MTLLibrary> lib) {
	const char* step = "gpu-render";
	id<MTLFunction> fn = nil;
	printf("EXPECT-REFUSAL plain icb function feat_icb_encode_render encodes indirect command buffers on the GPU (air.command_buffer): only kernels on the native build\n");
	id<MTLComputePipelineState> enc = feat_icb_encoder(s, step, lib, @"feat_icb_encode_render", &fn);
	// the encoding kernel sets buffers, not the pipeline: the pass's is inherited
	id<MTLIndirectCommandBuffer> icb = enc ? feat_icb_new(s, step, MTLIndirectCommandTypeDraw, YES, NO, 2, 0, 2) : nil;
	if (!icb) return;
	id<MTLDevice> dev = s->c->dev;
	id<MTLArgumentEncoder> ae = [fn newArgumentEncoderWithBufferIndex:0];
	id<MTLBuffer> arg = [dev newBufferWithLength:ae.encodedLength options:MTLResourceStorageModeShared];
	[ae setArgumentBuffer:arg offset:0];
	feat_calling(s->name, ae, "setIndirectCommandBuffer:atIndex:");
	[ae setIndirectCommandBuffer:icb atIndex:0];
	id<MTLCommandBuffer> cb = [s->c->q commandBuffer];
	id<MTLBlitCommandEncoder> be = [cb blitCommandEncoder];
	[be resetCommandsInBuffer:icb withRange:NSMakeRange(0, 2)];
	[be endEncoding];
	id<MTLComputeCommandEncoder> ce = [cb computeCommandEncoder];
	[ce setComputePipelineState:enc];
	[ce setBuffer:arg offset:0 atIndex:0];
	[ce setBuffer:s->pos offset:0 atIndex:1];
	[ce setBuffer:s->col offset:0 atIndex:2];
	[ce useResource:icb usage:MTLResourceUsageWrite];
	[ce dispatchThreadgroups:MTLSizeMake(1, 1, 1) threadsPerThreadgroup:MTLSizeMake(1, 1, 1)];
	[ce endEncoding];
	feat_icb_draw(s, step, icb, 2, NO, cb);
}

// a render command that waits for the commands before it
static void feat_icb_barrier(struct feat_icbs* s) {
	id<MTLIndirectCommandBuffer> icb = feat_icb_new(s, "render-barrier", MTLIndirectCommandTypeDraw, NO, NO, 2, 0, 2);
	if (!icb) return;
	for (int i = 0; i < 2; i++) {
		id<MTLIndirectRenderCommand> rc = [icb indirectRenderCommandAtIndex:i];
		[rc setRenderPipelineState:s->rp];
		[rc setVertexBuffer:s->pos offset:0 atIndex:0];
		[rc setVertexBuffer:s->col offset:0 atIndex:1];
		feat_calling(s->name, rc, "setBarrier");
		[rc setBarrier];
		if (!i) [rc clearBarrier];
		[rc drawPrimitives:MTLPrimitiveTypeTriangle vertexStart:0 vertexCount:3 instanceCount:1 baseInstance:0];
	}
	feat_icb_draw(s, "render-barrier", icb, 2, NO, [s->c->q commandBuffer]);
}

// refused: a call that is not carried (a render command's mesh buffer) fails the command buffer that executes it, with
// an error naming it
static void feat_icb_refusal_command(struct feat_icbs* s) {
	const char* step = "refusal-command";
	id<MTLIndirectCommandBuffer> icb = feat_icb_new(s, step, MTLIndirectCommandTypeDraw, NO, NO, 2, 0, 1);
	if (!icb) return;
	id<MTLIndirectRenderCommand> rc = [icb indirectRenderCommandAtIndex:0];
	[rc setRenderPipelineState:s->rp];
	[rc setVertexBuffer:s->pos offset:0 atIndex:0];
	[rc setVertexBuffer:s->col offset:0 atIndex:1];
	feat_calling(s->name, rc, "setMeshBuffer:offset:atIndex:");
	printf("EXPECT-REFUSAL native icb setMeshBuffer:offset:atIndex: (mesh shading) in an indirect command buffer is not implemented\n");
	[rc setMeshBuffer:s->pos offset:0 atIndex:0];
	[rc drawPrimitives:MTLPrimitiveTypeTriangle vertexStart:0 vertexCount:3 instanceCount:1 baseInstance:0];
	id<MTLTexture> t = feat_target(s->c->dev, MTLStorageModeShared);
	id<MTLCommandBuffer> cb = [s->c->q commandBuffer];
	id<MTLRenderCommandEncoder> re = [cb renderCommandEncoderWithDescriptor:rpass(t, MTLClearColorMake(0, 1, 0, 1))];
	[re useResource:s->pos usage:MTLResourceUsageRead stages:MTLRenderStageVertex];
	[re useResource:s->col usage:MTLResourceUsageRead stages:MTLRenderStageVertex];
	[re executeCommandsInBuffer:icb withRange:NSMakeRange(0, 1)];
	[re endEncoding];
	int done = feat_icb_run(s, step, cb, 1);
	NSString* why = cb.error.localizedDescription;
	if (!done && [why containsString:@"setMeshBuffer"])
		feat_step(s, step, "ok", "the command buffer failed: %s", why.UTF8String);
	else
		feat_step(s, step, "wrong", "status %lu, error: %s", (unsigned long)cb.status, feat_err(cb.error));
}

static void feat_icb(struct feat_ctx* c, const char* name) {
	Class dc = FCLS(MTLIndirectCommandBufferDescriptor);
	if (!dc) { c->icb_wrong++; feat_say(name, "missing: class MTLIndirectCommandBufferDescriptor"); return; }
	const char* qs[] = { "supportsGFXIndirectCommandBuffers", "supportsCMPIndirectCommandBuffers" };
	for (int i = 0; i < 2; i++)
		if ([c->dev respondsToSelector:sel_registerName(qs[i])])
			feat_say(name, "%s %d", qs[i], ((BOOL (*)(id, SEL))objc_msgSend)(c->dev, sel_registerName(qs[i])));
	struct feat_icbs s = { .c = c, .name = name };
	id<MTLLibrary> lib = feat_library(name, c->dev, feat_icb_source);
	if (!lib) { c->icb_wrong++; return; }
	NSError* err = nil;
	MTLRenderPipelineDescriptor* rd = [FCLS(MTLRenderPipelineDescriptor) new];
	rd.vertexFunction = [lib newFunctionWithName:@"feat_icb_vs"];
	rd.fragmentFunction = [lib newFunctionWithName:@"feat_icb_fs"];
	rd.colorAttachments[0].pixelFormat = MTLPixelFormatBGRA8Unorm;
	rd.supportIndirectCommandBuffers = YES;
	s.rp = [c->dev newRenderPipelineStateWithDescriptor:rd error:&err];
	if (!s.rp) { c->icb_wrong++; feat_say(name, "refused: render pipeline: %s", feat_err(err)); return; }
	MTLComputePipelineDescriptor* cd = [FCLS(MTLComputePipelineDescriptor) new];
	cd.computeFunction = [lib newFunctionWithName:@"feat_icb_fill"];
	cd.supportIndirectCommandBuffers = YES;
	s.fill = [c->dev newComputePipelineStateWithDescriptor:cd options:MTLPipelineOptionNone reflection:nil error:&err];
	if (!s.fill) { c->icb_wrong++; feat_say(name, "refused: compute pipeline: %s", feat_err(err)); return; }
	s.pos = [c->dev newBufferWithBytes:kTriPos length:sizeof(kTriPos) options:MTLResourceStorageModeShared];
	s.col = [c->dev newBufferWithBytes:kTriCol length:sizeof(kTriCol) options:MTLResourceStorageModeShared];
	void (*cpu[])(struct feat_icbs*) = { feat_icb_compute_cpu, feat_icb_barrier, feat_icb_refusal_command };
	@autoreleasepool { feat_icb_render_cpu(&s, NO); }
	@autoreleasepool { feat_icb_render_cpu(&s, YES); }
	for (int i = 0; i < 2; i++)
		@autoreleasepool { cpu[i](&s); }
	id<MTLLibrary> glib = feat_library(name, c->dev, feat_icb_gpu_source);
	if (glib) {
		@autoreleasepool { feat_icb_compute_gpu(&s, glib); }
		@autoreleasepool { feat_icb_render_gpu(&s, glib); }
	}
	// All eight CPU/negative checks and both GPU encoders must give a result.
	// Only the two named plain-build pipeline refusals above can replace a GPU result.
	if (s.ok + s.bad != 10 || s.bad != s.plain_refusals) c->icb_wrong++;
	feat_say(name, "%s: %d steps ok, %d not (refused or wrong)", s.bad ? "done" : "ok", s.ok, s.bad);
}

static void feat_sparse(struct feat_ctx* c, const char* name) {
	if (!feat_responds(name, c->dev, "sparseTileSizeWithTextureType:pixelFormat:sampleCount:")) return;
	feat_calling(name, c->dev, "sparseTileSizeWithTextureType:pixelFormat:sampleCount: (2D RGBA8, 1 sample)");
	MTLSize ts = [c->dev sparseTileSizeWithTextureType:MTLTextureType2D pixelFormat:MTLPixelFormatRGBA8Unorm sampleCount:1];
	feat_say(name, "tile %lux%lux%lu, %lu bytes", (unsigned long)ts.width, (unsigned long)ts.height, (unsigned long)ts.depth,
		(unsigned long)c->dev.sparseTileSizeInBytes);
	MTLHeapDescriptor* hd = [FCLS(MTLHeapDescriptor) new];
	hd.type = MTLHeapTypeSparse;
	hd.storageMode = MTLStorageModePrivate;
	hd.size = 16 * (c->dev.sparseTileSizeInBytes ? c->dev.sparseTileSizeInBytes : 16384);
	feat_calling(name, c->dev, "newHeapWithDescriptor: (sparse)");
	id<MTLHeap> h = [c->dev newHeapWithDescriptor:hd];
	if (!h) { feat_say(name, "refused: sparse heap nil"); return; }
	MTLTextureDescriptor* td = [FCLS(MTLTextureDescriptor) texture2DDescriptorWithPixelFormat:MTLPixelFormatRGBA8Unorm width:256 height:256
		mipmapped:NO];
	td.storageMode = MTLStorageModePrivate;
	feat_calling(name, h, "newTextureWithDescriptor: (256x256 RGBA8 in the sparse heap)");
	id<MTLTexture> t = [h newTextureWithDescriptor:td];
	if (!t) { feat_say(name, "refused: sparse texture nil"); return; }
	id<MTLCommandBuffer> cb = [c->q commandBuffer];
	feat_calling(name, cb, "resourceStateCommandEncoder");
	id<MTLResourceStateCommandEncoder> rse = [cb resourceStateCommandEncoder];
	if (!rse) { feat_say(name, "refused: resourceStateCommandEncoder nil"); return; }
	feat_calling(name, rse, "updateTextureMapping:mode:region:mipLevel:slice:");
	[rse updateTextureMapping:t mode:MTLSparseTextureMappingModeMap region:MTLRegionMake2D(0, 0, ts.width, ts.height) mipLevel:0 slice:0];
	[rse endEncoding];
	if (feat_wait(name, cb)) feat_say(name, "ok: %s in %s, one tile mapped", object_getClassName(t), object_getClassName(h));
}

// the checks, in the order they run. need: the families any one of which claims the feature (0: none); a process
// that claims none skips it. The ones gated by a public query check it themselves (a NO is the API's refusal).
// argbuf-gpu-handles: argument buffers tier 2 written on the GPU. A kernel stores a texture handle into an argument buffer
// whose sampler the CPU wrote, then a draw reads the texture through it (2x1 R32Float: 0.25, 0.75). On the translating
// path this is an expected refusal by name (kGpuHandleRefusal) until metal2vulkan lowers the store.
static void feat_argbuf_gpu_handles(struct feat_ctx* c, const char* name) {
	id<MTLDevice> dev = c->dev;
	if (dev.argumentBuffersSupport != MTLArgumentBuffersTier2) { feat_say(name, "skipped: argument buffers tier %lu",
		(unsigned long)dev.argumentBuffersSupport + 1); return; }
	id<MTLLibrary> lib = feat_library(name, dev,
		"#include <metal_stdlib>\nusing namespace metal;\n"
		"struct G { texture2d<float> t; sampler s; };\n"
		"kernel void gh_store(device G& g [[buffer(0)]], texture2d<float> t [[texture(0)]]) { g.t = t; }\n"
		"struct V { float4 p [[position]]; };\n"
		"vertex V gh_vs(uint v [[vertex_id]]) { V o; o.p = float4(float2((v << 1) & 2, v & 2) * 2.0 - 1.0, 0.0, 1.0); return o; }\n"
		"fragment float4 gh_fs(V in [[stage_in]], constant G& g [[buffer(0)]]) {\n"
		"  return float4(g.t.sample(g.s, float2((floor(in.p.x) + 0.5) / 2.0, 0.5)).r, 0.0, 0.0, 1.0); }\n");
	id<MTLFunction> fk = lib ? feat_function(name, lib, @"gh_store") : nil, fv = lib ? feat_function(name, lib, @"gh_vs") : nil,
		ff = lib ? feat_function(name, lib, @"gh_fs") : nil;
	if (!fk || !fv || !ff) return;
	NSError* err = nil;
	id<MTLComputePipelineState> pk = [dev newComputePipelineStateWithFunction:fk error:&err];
	if (!pk) { feat_say(name, "refused: compute pipeline gh_store: %s", feat_err(err)); return; }
	MTLRenderPipelineDescriptor* rd = [FCLS(MTLRenderPipelineDescriptor) new];
	rd.vertexFunction = fv;
	rd.fragmentFunction = ff;
	rd.colorAttachments[0].pixelFormat = MTLPixelFormatR32Float;
	id<MTLRenderPipelineState> pd = [dev newRenderPipelineStateWithDescriptor:rd error:&err];
	if (!pd) { feat_say(name, "refused: render pipeline gh_vs/gh_fs: %s", feat_err(err)); return; }
	MTLTextureDescriptor* td = [FCLS(MTLTextureDescriptor) texture2DDescriptorWithPixelFormat:MTLPixelFormatR32Float width:2 height:1
		mipmapped:NO];
	id<MTLTexture> t = [dev newTextureWithDescriptor:td];
	const float v[2] = { 0.25f, 0.75f };
	[t replaceRegion:MTLRegionMake2D(0, 0, 2, 1) mipmapLevel:0 withBytes:v bytesPerRow:8];
	td.usage = MTLTextureUsageRenderTarget;
	td.storageMode = MTLStorageModeShared;
	id<MTLTexture> rt = [dev newTextureWithDescriptor:td];
	MTLSamplerDescriptor* sd = [FCLS(MTLSamplerDescriptor) new];
	sd.supportArgumentBuffers = YES;
	id<MTLSamplerState> smp = [dev newSamplerStateWithDescriptor:sd];
	id<MTLBuffer> args = [dev newBufferWithLength:16 options:MTLResourceStorageModeShared];
	uint64_t* w = args.contents;
	w[0] = 0;
	w[1] = smp.gpuResourceID._impl;
	id<MTLCommandBuffer> cb = [c->q commandBuffer];
	id<MTLComputeCommandEncoder> ce = [cb computeCommandEncoder];
	[ce setComputePipelineState:pk];
	[ce setBuffer:args offset:0 atIndex:0];
	[ce setTexture:t atIndex:0];
	[ce dispatchThreads:MTLSizeMake(1, 1, 1) threadsPerThreadgroup:MTLSizeMake(1, 1, 1)];
	[ce endEncoding];
	MTLRenderPassDescriptor* rp = [FCLS(MTLRenderPassDescriptor) new];
	rp.colorAttachments[0].texture = rt;
	rp.colorAttachments[0].loadAction = MTLLoadActionClear;
	rp.colorAttachments[0].clearColor = MTLClearColorMake(0, 0, 0, 0);
	rp.colorAttachments[0].storeAction = MTLStoreActionStore;
	id<MTLRenderCommandEncoder> re = [cb renderCommandEncoderWithDescriptor:rp];
	[re setRenderPipelineState:pd];
	[re setFragmentBuffer:args offset:0 atIndex:0];
	[re useResource:t usage:MTLResourceUsageRead stages:MTLRenderStageFragment];
	[re drawPrimitives:MTLPrimitiveTypeTriangle vertexStart:0 vertexCount:3];
	[re endEncoding];
	if (!feat_wait(name, cb)) return;
	float px[2] = { -1, -1 };
	[rt getBytes:px bytesPerRow:8 fromRegion:MTLRegionMake2D(0, 0, 2, 1) mipmapLevel:0];
	if (px[0] == v[0] && px[1] == v[1]) feat_say(name, "ok: a draw read the texture a kernel stored: %g %g", px[0], px[1]);
	else if (probe_translating(dev)) feat_say(name, "refused: %g %g (want %g %g): %s", px[0], px[1], v[0], v[1], kGpuHandleRefusal);
	else {
		c->output_wrong++;
		feat_say(name, "wrong: %g %g (want %g %g)", px[0], px[1], v[0], v[1]);
	}
}
static const struct {
	const char* name;
	void (*run)(struct feat_ctx*, const char*);
	long need[3];
} feat_checks[] = {
	{ "memoryless", feat_memoryless, { 1002 } },
	{ "cube-array", feat_cube_array, { 1003, 2002 } },
	{ "dispatch-threads", feat_dispatch_threads, { 1004, 2002 } },
	{ "raster-order-groups", feat_raster_order_groups, { 1004, 2002 } },
	{ "msaa-depth-resolve", feat_msaa_depth_resolve, { 1003, 2002 } },
	{ "layered-rendering", feat_layered_rendering, { 1005, 2002 } },
	{ "viewport-arrays", feat_viewport_arrays, { 1005, 2002 } },
	{ "vertex-amplification", feat_vertex_amplification, { 1006, 2002 } },
	{ "residency-set", feat_residency_set, { 1006, 2002 } },
	{ "argbuf-gpu-handles", feat_argbuf_gpu_handles, { 1006, 2002 } },
	// Metal3, the feature's family (test_feature_queries); libsimshim offers MTLIO on every device all the same, as
	// Metal does, so a plain-mode app that calls it without asking still loads
	{ "mtlio", feat_mtlio, { 5001 } },
	{ "function-pointers", feat_function_pointers, { 1006, 2002 } },
	{ "function-pointers-two", feat_function_pointers_two, { 1006, 2002 } },
	{ "ray-tracing", feat_ray_tracing, { 1006, 2002, 5001 } },
	{ "lossy-texture", feat_lossy_texture, { 1008 } },
	{ "mesh-pipeline", feat_mesh_pipeline, { 1007, 2002, 5001 } },
	{ "tile-pipeline", feat_tile_pipeline, { 1004 } },
	{ "icb", feat_icb, { 1003, 2002 } },
	{ "sparse", feat_sparse, { 1006 } },
};

static int feat_wanted(int argc, char** argv, const char* name) {
	if (argc <= 2) return 1;
	for (int i = 2; i < argc; i++)
		if (!strcmp(argv[i], name)) return 1;
	return 0;
}

static int features_main(int argc, char** argv) {
	int skipped = 0;
	for (int i = 2; i < argc; i++) {
		int known = !strcmp(argv[i], "families") || !strcmp(argv[i], "queries") || !strcmp(argv[i], "respond") ||
			!strcmp(argv[i], "respond-debug");
		for (size_t k = 0; k < sizeof(feat_checks) / sizeof(*feat_checks); k++) known |= !strcmp(argv[i], feat_checks[k].name);
		if (!known) printf("FEATURE %s unknown\n", argv[i]);
	}
	struct feat_ctx c = { 0 };
	@autoreleasepool {
		c.dev = MTLCreateSystemDefaultDevice();
		printf("INFO MTLCreateSystemDefaultDevice() = %s\n", c.dev ? object_getClassName(c.dev) : "nil");
		if (!c.dev) return 1;
		c.q = [c.dev newCommandQueue];
		if (feat_wanted(argc, argv, "families")) { feat_print_families(&c); c.ran++; }
		if (feat_wanted(argc, argv, "queries")) { feat_print_queries(&c); c.ran++; }
		if (feat_wanted(argc, argv, "respond")) { @autoreleasepool { c.wrong += feat_respond(&c); } c.ran++; }
		// only when named: a child process with Metal's debug layer
		if (argc > 2 && feat_wanted(argc, argv, "respond-debug")) { c.wrong += feat_respond_debug(argv[0]); c.ran++; }
		for (size_t k = 0; k < sizeof(feat_checks) / sizeof(*feat_checks); k++) {
			const char* name = feat_checks[k].name;
			if (!feat_wanted(argc, argv, name)) continue;
			char fams[128] = "";
			int claimed = 0;
			for (int i = 0; i < 3 && feat_checks[k].need[i]; i++) {
				int has = [c.dev supportsFamily:(MTLGPUFamily)feat_checks[k].need[i]];
				claimed |= has;
				const char* fn = "?";
				for (size_t j = 0; j < sizeof(feat_families) / sizeof(*feat_families); j++)
					if (feat_families[j].f == feat_checks[k].need[i]) fn = feat_families[j].n;
				snprintf(fams + strlen(fams), sizeof fams - strlen(fams), "%s%s=%d", i ? " " : "", fn, has);
			}
			feat_say(name, "begin (%s)", fams);
			if (!claimed) { feat_say(name, "skipped: not claimed"); skipped++; continue; }
			c.ran++;
			@autoreleasepool {
				@try {
					feat_checks[k].run(&c, name);
				} @catch (NSException* e) {
					c.output_wrong++;
					feat_say(name, "exception: %s: %s", e.name.UTF8String, e.reason.UTF8String);
				}
			}
		}
	}
	if (skipped) printf("INFO features: %d unclaimed checks skipped\n", skipped);
	printf("SUMMARY features %d ran%s%s%s\n", c.ran, c.wrong ? ", respond answers wrong" : "",
		c.icb_wrong ? ", ICB output wrong" : "", c.output_wrong ? ", feature output wrong" : "");
	return c.wrong != 0 || c.icb_wrong != 0 || c.output_wrong != 0;
}

// ---- stage 7: argument buffers tier 2 (docs/METAL.md "GPU families and limits"): the app writes resource IDs and GPU
// addresses into its argument buffers itself, from the CPU and from a kernel, and a dispatch and a draw read them.
static const char* kArgbufSrc =
	"#include <metal_stdlib>\nusing namespace metal;\n"
	"struct A { texture2d<float> t; sampler s; device float* out; };\n"
	"kernel void ab_read(constant A& a [[buffer(0)]], uint i [[thread_position_in_grid]]) {\n"
	"  a.out[i] = a.t.sample(a.s, float2((float(i) + 0.5) / 4.0, 0.5)).r; }\n"
	"kernel void ab_write(device A& a [[buffer(0)]], texture2d<float> t [[texture(0)]], device float* out [[buffer(1)]]) {\n"
	"  a.t = t; a.out = out; }\n"
	"struct V { float4 p [[position]]; };\n"
	"vertex V ab_vs(uint v [[vertex_id]]) { V o; o.p = float4(float2((v << 1) & 2, v & 2) * 2.0 - 1.0, 0.0, 1.0); return o; }\n"
	"fragment float4 ab_fs(V in [[stage_in]], constant A& a [[buffer(0)]]) {\n"
	"  return float4(a.t.sample(a.s, float2((floor(in.p.x) + 0.5) / 4.0, 0.5)).r, 0.0, 0.0, 1.0); }\n";
static id<MTLTexture> argbuf_tex(id<MTLDevice> dev, id<MTLCommandQueue> q, const float* v) {
	MTLTextureDescriptor* d = [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:MTLPixelFormatR32Float width:4 height:1 mipmapped:NO];
	d.usage = MTLTextureUsageShaderRead;
	id<MTLTexture> t = [dev newTextureWithDescriptor:d];
	[t replaceRegion:MTLRegionMake2D(0, 0, 4, 1) mipmapLevel:0 withBytes:v bytesPerRow:16];
	(void)q;
	return t;
}
static int argbuf_same(const float* got, const float* want, char* msg, size_t n) {
	snprintf(msg, n, "%g %g %g %g (want %g %g %g %g)", got[0], got[1], got[2], got[3], want[0], want[1], want[2], want[3]);
	return !memcmp(got, want, 16);
}

// The simulator compiler's ablimits outcome, from the boot rows' hook log (SIMULATOR_ISIM_HOOKLOG: libsimshim's
// shim_abl_say appends one line per MTLCompilerService that loads the compiler): any "ablimits patch not applied"
// fails; with no hook log (or no line in it) the outcome is shown, not compared.
static void argbuf_hooklog(void) {
	const char* path = getenv("SIMULATOR_ISIM_HOOKLOG");
	FILE* f = path && *path ? fopen(path, "r") : NULL;
	if (!f) {
		printf("INFO argument buffers tier 2: compiler's argument buffer limits: no hook log (SIMULATOR_ISIM_HOOKLOG %s)\n",
			path && *path ? "unreadable" : "unset");
		return;
	}
	char line[1600], bad[400] = "";
	int applied = 0, missed = 0;
	while (fgets(line, sizeof line, f)) {
		if (strstr(line, "ablimits patch applied")) applied++;
		if (strstr(line, "ablimits patch not applied")) {
			if (!missed++) snprintf(bad, sizeof bad, ": %.*s", (int)strcspn(line, "\n"), line);
		}
	}
	fclose(f);
	// the ab_many pipelines just compiled (a new source each run): their MTLCompilerService wrote its line, unless it never
	// saw SIMULATOR_ISIM_HOOKLOG (an XPC service sees only the device's Bootstrap.Child: set it in the boot's environment)
	CHECK(applied && !missed, "argument buffers tier 2: compiler's argument buffer limits: %d applied, %d not applied in the "
		"hook log%s", applied, missed, missed ? bad : applied ? "" : " (MTLCompilerService wrote no ablimits line)");
}
// --- stage 5b: depth clip mode. A triangle at z = 1.5 (past the far plane) is clipped under MTLDepthClipModeClip and drawn
// under MTLDepthClipModeClamp (its depth clamped to the far plane), as Metal draws it.
static void depth_clip_tests(id<MTLDevice> dev, id<MTLCommandQueue> q) {
	static const char* src =
		"#include <metal_stdlib>\nusing namespace metal;\n"
		"struct DcV { float4 p [[position]]; };\n"
		"vertex DcV dc_vs(uint v [[vertex_id]]) { DcV o; o.p = float4(float2((v << 1) & 2, v & 2) * 2.0 - 1.0, 1.5, 1.0); return o; }\n"
		"fragment float4 dc_fs() { return float4(1, 0, 0, 1); }\n";
	NSError* err = nil;
	id<MTLLibrary> lib = [dev newLibraryWithSource:@(src) options:nil error:&err];
	CHECK(lib != nil, "depth clip: library: %s", lib ? "ok" : err.description.UTF8String);
	if (!lib) return;
	id<MTLRenderPipelineState> p = rpipe(dev, lib, @"dc_vs", @"dc_fs", MTLPixelFormatRGBA8Unorm, MTLPixelFormatInvalid, 1, nil, NO);
	if (!p) { CHECK(0, "depth clip: no pipeline"); return; }
	MTLTextureDescriptor* d = [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:MTLPixelFormatRGBA8Unorm width:4 height:4 mipmapped:NO];
	d.usage = MTLTextureUsageRenderTarget | MTLTextureUsageShaderRead;
	d.storageMode = MTLStorageModeShared;
	const MTLDepthClipMode modes[2] = { MTLDepthClipModeClip, MTLDepthClipModeClamp };
	for (int i = 0; i < 2; i++) {
		id<MTLTexture> t = [dev newTextureWithDescriptor:d];
		MTLRenderPassDescriptor* rp = [MTLRenderPassDescriptor renderPassDescriptor];
		rp.colorAttachments[0].texture = t;
		rp.colorAttachments[0].loadAction = MTLLoadActionClear;
		rp.colorAttachments[0].clearColor = MTLClearColorMake(0, 0, 0, 1);
		rp.colorAttachments[0].storeAction = MTLStoreActionStore;
		id<MTLCommandBuffer> cb = [q commandBuffer];
		id<MTLRenderCommandEncoder> re = [cb renderCommandEncoderWithDescriptor:rp];
		[re setRenderPipelineState:p];
		[re setDepthClipMode:modes[i]];
		[re drawPrimitives:MTLPrimitiveTypeTriangle vertexStart:0 vertexCount:3];
		[re endEncoding];
		[cb commit];
		[cb waitUntilCompleted];
		uint8_t px[4] = { 0 };
		[t getBytes:px bytesPerRow:16 fromRegion:MTLRegionMake2D(1, 1, 1, 1) mipmapLevel:0];
		int drawn = px[0] > 200 && px[1] < 50;
		CHECK(cb.status == MTLCommandBufferStatusCompleted && drawn == i,
			"depth clip mode %s: a triangle at z 1.5 %s (pixel %u,%u,%u,%u; want %s)", i ? "Clamp" : "Clip", drawn ? "drawn" : "not drawn",
			px[0], px[1], px[2], px[3], i ? "drawn" : "clipped");
	}
}

static void argbuf_tests(id<MTLDevice> dev, id<MTLCommandQueue> q) {
	if (dev.argumentBuffersSupport != MTLArgumentBuffersTier2) {
		printf("INFO argument buffers tier 2: skipped (tier %lu)\n", (unsigned long)dev.argumentBuffersSupport + 1);
		return;
	}
	NSError* err = nil;
	id<MTLLibrary> lib = [dev newLibraryWithSource:@(kArgbufSrc) options:nil error:&err];
	CHECK(lib != nil, "argument buffers tier 2: newLibraryWithSource: %s", lib ? "ok" : err.description.UTF8String);
	if (!lib) return;
	id<MTLComputePipelineState> pr = pipeline(dev, lib, @"ab_read", nil), pw = pipeline(dev, lib, @"ab_write", nil);
	id<MTLRenderPipelineState> pd = rpipe(dev, lib, @"ab_vs", @"ab_fs", MTLPixelFormatR32Float, MTLPixelFormatInvalid, 1, nil, NO);
	CHECK(pr && pw && pd, "argument buffers tier 2: pipelines ab_read %p, ab_write %p, ab_vs/ab_fs %p", pr, pw, pd);
	if (!pr || !pw || !pd) return;
	const float va[4] = { 0.25f, 0.5f, 0.75f, 1.0f }, vb[4] = { 2.0f, 3.0f, 5.0f, 7.0f };
	id<MTLTexture> ta = argbuf_tex(dev, q, va), tb = argbuf_tex(dev, q, vb);
	MTLSamplerDescriptor* sd = [MTLSamplerDescriptor new];
	sd.supportArgumentBuffers = YES;
	id<MTLSamplerState> s = [dev newSamplerStateWithDescriptor:sd];
	id<MTLBuffer> out = [dev newBufferWithLength:16 options:MTLResourceStorageModeShared],
		out2 = [dev newBufferWithLength:16 options:MTLResourceStorageModeShared],
		args = [dev newBufferWithLength:24 options:MTLResourceStorageModeShared],
		args2 = [dev newBufferWithLength:24 options:MTLResourceStorageModeShared];
	memset(out.contents, 0, 16);
	memset(out2.contents, 0, 16);
	// from the CPU: struct A is three 64-bit words (texture and sampler resource IDs, a GPU address)
	uint64_t* w = args.contents;
	w[0] = ta.gpuResourceID._impl;
	w[1] = s.gpuResourceID._impl;
	w[2] = out.gpuAddress;
	uint64_t* w2 = args2.contents;
	w2[0] = 0;
	w2[1] = s.gpuResourceID._impl;
	w2[2] = 0;
	id<MTLTexture> rt = rtex(dev, MTLPixelFormatR32Float, 4, 1, 1, MTLStorageModeShared);
	id<MTLCommandBuffer> cb = [q commandBuffer];
	id<MTLComputeCommandEncoder> ce = [cb computeCommandEncoder];
	[ce setComputePipelineState:pr];
	[ce setBuffer:args offset:0 atIndex:0];
	[ce useResource:ta usage:MTLResourceUsageRead];
	[ce useResource:out usage:MTLResourceUsageWrite];
	[ce dispatchThreads:MTLSizeMake(4, 1, 1) threadsPerThreadgroup:MTLSizeMake(4, 1, 1)];
	// from a kernel: it writes texture b and the second output into args2, whose sampler the CPU wrote
	[ce setComputePipelineState:pw];
	[ce setBuffer:args2 offset:0 atIndex:0];
	[ce setTexture:tb atIndex:0];
	[ce setBuffer:out2 offset:0 atIndex:1];
	[ce dispatchThreads:MTLSizeMake(1, 1, 1) threadsPerThreadgroup:MTLSizeMake(1, 1, 1)];
	[ce endEncoding];
	ce = [cb computeCommandEncoder];
	[ce setComputePipelineState:pr];
	[ce setBuffer:args2 offset:0 atIndex:0];
	[ce useResource:tb usage:MTLResourceUsageRead];
	[ce useResource:out2 usage:MTLResourceUsageWrite];
	[ce dispatchThreads:MTLSizeMake(4, 1, 1) threadsPerThreadgroup:MTLSizeMake(4, 1, 1)];
	[ce endEncoding];
	// a draw that reads texture a through the CPU-written argument buffer
	id<MTLRenderCommandEncoder> re = [cb renderCommandEncoderWithDescriptor:rpass(rt, MTLClearColorMake(0, 0, 0, 0))];
	[re setRenderPipelineState:pd];
	[re setFragmentBuffer:args offset:0 atIndex:0];
	[re useResource:ta usage:MTLResourceUsageRead stages:MTLRenderStageFragment];
	[re drawPrimitives:MTLPrimitiveTypeTriangle vertexStart:0 vertexCount:3];
	[re endEncoding];
	[cb commit];
	[cb waitUntilCompleted];
	CHECK(cb.status == MTLCommandBufferStatusCompleted, "argument buffers tier 2: command buffer status %ld", (long)cb.status);
	char msg[160];
	float px[4] = { 0 };
	[rt getBytes:px bytesPerRow:16 fromRegion:MTLRegionMake2D(0, 0, 4, 1) mipmapLevel:0];
	int ok = argbuf_same(out.contents, va, msg, sizeof msg);
	CHECK(ok, "argument buffers tier 2: kernel reads a CPU-written argument buffer: %s", msg);
	ok = argbuf_same(out2.contents, vb, msg, sizeof msg);
	static const float zero[4] = { 0 };
	if (!ok && probe_translating(dev) && !memcmp(out2.contents, zero, 16))
		printf("INFO argument buffers tier 2: kernel reads an argument buffer a kernel wrote: %s (%s)\n", msg, kGpuHandleRefusal);
	else
		CHECK(ok, "argument buffers tier 2: kernel reads an argument buffer a kernel wrote: %s", msg);
	ok = argbuf_same(px, va, msg, sizeof msg);
	CHECK(ok, "argument buffers tier 2: draw reads a CPU-written argument buffer: %s", msg);

	// More samplers and textures than a stage binds directly, through one argument buffer, as Godot 4.7's 3D scene
	// shaders reach (18 samplers in its argument buffers, only with tier 2). The simulator's compiler capped those at
	// tier 1's 16 and 31 (docs/WORKAROUNDS.md, argument buffer limits). t0-t31 hold b (2 3 5 7) and t32 holds a; s0-s16
	// repeat and s17 clamps to edge. A kernel and a draw sample t32 with s17 past the right edge: each value is a's last
	// texel (1) only if both the 33rd texture and the 18th sampler are the ones read.
	enum { NT = 33, NS = 18 };
	NSMutableString* src = [NSMutableString stringWithString:@"#include <metal_stdlib>\nusing namespace metal;\nstruct G {"];
	for (int i = 0; i < NT; i++) [src appendFormat:@" texture2d<float> t%d;", i];
	for (int i = 0; i < NS; i++) [src appendFormat:@" sampler s%d;", i];
	// a per-run constant (never taken: i < 4, x < 4) makes this source and its functions new to Metal's caches in every
	// run, so the simulator's compiler checks them here and its ablimits line comes from this run's libsimshim
	uint32_t nonce = 0x80000000u | arc4random();
	[src appendFormat:@" device float* out; };\n"
		"kernel void ab_many(constant G& g [[buffer(0)]], uint i [[thread_position_in_grid]]) {\n"
		"  if (i == %uu) { g.out[0] = -1.0; return; }\n"
		"  g.out[i] = g.t32.sample(g.s17, float2((float(i) + 0.5) / 4.0 + 1.0, 0.5)).r; }\n"
		"struct V { float4 p [[position]]; };\n"
		"vertex V ab_many_vs(uint v [[vertex_id]]) { V o; o.p = float4(float2((v << 1) & 2, v & 2) * 2.0 - 1.0, 0.0, 1.0); return o; }\n"
		"fragment float4 ab_many_fs(V in [[stage_in]], constant G& g [[buffer(0)]]) {\n"
		"  if (in.p.x > %u.0) return float4(-1.0);\n"
		"  return float4(g.t32.sample(g.s17, float2((floor(in.p.x) + 0.5) / 4.0 + 1.0, 0.5)).r, 0.0, 0.0, 1.0); }\n", nonce, nonce];
	err = nil;
	id<MTLLibrary> lm = [dev newLibraryWithSource:src options:nil error:&err];
	CHECK(lm != nil, "argument buffers tier 2: 33 textures and 18 samplers in an argument buffer: newLibraryWithSource: %s",
		lm ? "ok" : err.description.UTF8String);
	if (!lm) return;
	id<MTLComputePipelineState> pm = pipeline(dev, lm, @"ab_many", nil);
	id<MTLRenderPipelineState> pmd = rpipe(dev, lm, @"ab_many_vs", @"ab_many_fs", MTLPixelFormatR32Float, MTLPixelFormatInvalid, 1, nil, NO);
	argbuf_hooklog();
	CHECK(pm && pmd, "argument buffers tier 2: 33 textures and 18 samplers in an argument buffer: pipelines ab_many %p, ab_many_vs/fs %p",
		pm, pmd);
	if (!pm || !pmd) return;
	MTLSamplerDescriptor* rd = [MTLSamplerDescriptor new];
	rd.supportArgumentBuffers = YES;
	rd.sAddressMode = rd.tAddressMode = MTLSamplerAddressModeRepeat;
	id<MTLSamplerState> srep = [dev newSamplerStateWithDescriptor:rd];
	id<MTLBuffer> out3 = [dev newBufferWithLength:16 options:MTLResourceStorageModeShared],
		args3 = [dev newBufferWithLength:8 * (NT + NS + 1) options:MTLResourceStorageModeShared];
	memset(out3.contents, 0, 16);
	// struct G: NT texture IDs, NS sampler IDs, a GPU address, 64 bits each
	uint64_t* w3 = args3.contents;
	for (int i = 0; i < NT; i++) w3[i] = (i == NT - 1 ? ta : tb).gpuResourceID._impl;
	for (int i = 0; i < NS; i++) w3[NT + i] = (i == NS - 1 ? s : srep).gpuResourceID._impl;
	w3[NT + NS] = out3.gpuAddress;
	id<MTLTexture> rt3 = rtex(dev, MTLPixelFormatR32Float, 4, 1, 1, MTLStorageModeShared);
	cb = [q commandBuffer];
	ce = [cb computeCommandEncoder];
	[ce setComputePipelineState:pm];
	[ce setBuffer:args3 offset:0 atIndex:0];
	[ce useResource:ta usage:MTLResourceUsageRead];
	[ce useResource:tb usage:MTLResourceUsageRead];
	[ce useResource:out3 usage:MTLResourceUsageWrite];
	[ce dispatchThreads:MTLSizeMake(4, 1, 1) threadsPerThreadgroup:MTLSizeMake(4, 1, 1)];
	[ce endEncoding];
	re = [cb renderCommandEncoderWithDescriptor:rpass(rt3, MTLClearColorMake(0, 0, 0, 0))];
	[re setRenderPipelineState:pmd];
	[re setFragmentBuffer:args3 offset:0 atIndex:0];
	[re useResource:ta usage:MTLResourceUsageRead stages:MTLRenderStageFragment];
	[re useResource:tb usage:MTLResourceUsageRead stages:MTLRenderStageFragment];
	[re drawPrimitives:MTLPrimitiveTypeTriangle vertexStart:0 vertexCount:3];
	[re endEncoding];
	[cb commit];
	[cb waitUntilCompleted];
	CHECK(cb.status == MTLCommandBufferStatusCompleted, "argument buffers tier 2: 33 textures and 18 samplers: command buffer status %ld",
		(long)cb.status);
	const float edge[4] = { 1.0f, 1.0f, 1.0f, 1.0f };
	ok = argbuf_same(out3.contents, edge, msg, sizeof msg);
	CHECK(ok, "argument buffers tier 2: kernel reads the 33rd texture with the 18th sampler of an argument buffer: %s", msg);
	float px3[4] = { 0 };
	[rt3 getBytes:px3 bytesPerRow:16 fromRegion:MTLRegionMake2D(0, 0, 4, 1) mipmapLevel:0];
	ok = argbuf_same(px3, edge, msg, sizeof msg);
	CHECK(ok, "argument buffers tier 2: draw reads the 33rd texture with the 18th sampler of an argument buffer: %s", msg);
}

static int read_surface(const char* ids) {
	IOSurfaceRef s = IOSurfaceLookup((IOSurfaceID)strtoul(ids, NULL, 0));
	if (!s) { printf("child: IOSurfaceLookup(%s) failed\n", ids); return 255; }
	IOSurfaceLock(s, kIOSurfaceLockReadOnly, NULL);
	int inside = 0, bad = tri_wrong(IOSurfaceGetBaseAddress(s), IOSurfaceGetBytesPerRow(s), 1, &inside);
	IOSurfaceUnlock(s, kIOSurfaceLockReadOnly, NULL);
	printf("INFO child process %d: IOSurface %s %zux%zu: %d wrong, %d inside\n", getpid(), ids, IOSurfaceGetWidth(s), IOSurfaceGetHeight(s), bad, inside);
	return bad > 254 ? 254 : bad;
}

int main(int argc, char** argv) {
	setvbuf(stdout, NULL, _IOLBF, 0);
	if (argc > 2 && !strcmp(argv[1], "readsurface")) return read_surface(argv[2]);
	// mtlprobe features [<check>...]: families, feature queries and each claimed feature's entry points (features_main)
	if (argc > 1 && !strcmp(argv[1], "features")) return features_main(argc, argv);
	// mtlprobe argbuf: stage 7 only (with stage 1b; exits nonzero on any mismatch)
	if (argc > 1 && !strcmp(argv[1], "argbuf")) {
		@autoreleasepool {
			id<MTLDevice> dev = MTLCreateSystemDefaultDevice();
			CHECK(dev != nil, "MTLCreateSystemDefaultDevice() = %p", dev);
			if (dev) {
				family_tests(dev);
				argbuf_tests(dev, [dev newCommandQueue]);
			}
		}
		printf("SUMMARY %d passed %d failed\n", passes, fails);
		return fails != 0;
	}
	// mtlprobe depthclip: stage 5b only (exits nonzero on any mismatch)
	if (argc > 1 && !strcmp(argv[1], "depthclip")) {
		@autoreleasepool {
			id<MTLDevice> dev = MTLCreateSystemDefaultDevice();
			CHECK(dev != nil, "MTLCreateSystemDefaultDevice() = %p", dev);
			if (dev) depth_clip_tests(dev, [dev newCommandQueue]);
		}
		printf("SUMMARY %d passed %d failed\n", passes, fails);
		return fails != 0;
	}
	// mtlprobe families: stage 1b only (exits nonzero on any mismatch)
	if (argc > 1 && !strcmp(argv[1], "families")) {
		@autoreleasepool {
			id<MTLDevice> dev = MTLCreateSystemDefaultDevice();
			CHECK(dev != nil, "MTLCreateSystemDefaultDevice() = %p", dev);
			if (dev) family_tests(dev);
		}
		printf("SUMMARY %d passed %d failed\n", passes, fails);
		return fails != 0;
	}
	@autoreleasepool {
		double t0 = now();
		id<MTLDevice> dev = MTLCreateSystemDefaultDevice();
		CHECK(dev != nil, "MTLCreateSystemDefaultDevice() = %p (%.0f ms)", dev, (now() - t0) * 1000);
		if (!dev) { printf("SUMMARY %d passed %d failed\n", passes, fails + 1); return 1; }
		printf("INFO name=\"%s\" class=%s registryID=%#llx\n", dev.name.UTF8String, class_getName([(id)dev class]), dev.registryID);
		printf("INFO maxBufferLength=%lu unified=%d lowPower=%d headless=%d recommendedMaxWorkingSet=%llu\n",
			(unsigned long)dev.maxBufferLength, dev.hasUnifiedMemory, dev.isLowPower, dev.isHeadless, dev.recommendedMaxWorkingSetSize);
		MTLSize tg = dev.maxThreadsPerThreadgroup;
		printf("INFO maxThreadsPerThreadgroup=%lux%lux%lu argumentBuffersSupport=%lu\n", (unsigned long)tg.width, (unsigned long)tg.height,
			(unsigned long)tg.depth, (unsigned long)dev.argumentBuffersSupport);
		struct { MTLGPUFamily f; const char* n; } fams[] = { { MTLGPUFamilyApple4, "Apple4" }, { MTLGPUFamilyApple7, "Apple7" },
			{ MTLGPUFamilyApple9, "Apple9" }, { MTLGPUFamilyMac2, "Mac2" }, { MTLGPUFamilyCommon1, "Common1" }, { MTLGPUFamilyCommon2, "Common2" },
			{ MTLGPUFamilyCommon3, "Common3" }, { MTLGPUFamilyMetal3, "Metal3" } };
		printf("INFO families:");
		for (size_t i = 0; i < sizeof(fams) / sizeof(*fams); i++) printf(" %s=%d", fams[i].n, [dev supportsFamily:fams[i].f]);
		printf("\n");
		CHECK(dev.name.length > 0, "device name non-empty");
		family_tests(dev);

		// --- stage 2: buffers
		id<MTLBuffer> b1 = [dev newBufferWithLength:65536 options:MTLResourceStorageModeShared];
		CHECK(b1 && b1.length == 65536 && b1.contents, "newBufferWithLength 64K: %p contents %p", b1, b1.contents);
		uint32_t* w = b1.contents;
		for (int i = 0; i < 16384; i++) w[i] = 0x01000000u * (i & 0xff) + i;
		uint8_t pattern[1000];
		for (int i = 0; i < 1000; i++) pattern[i] = (uint8_t)(i * 7 + 3);
		id<MTLBuffer> b2 = [dev newBufferWithBytes:pattern length:sizeof(pattern) options:MTLResourceStorageModeShared];
		CHECK(b2 && memcmp(b2.contents, pattern, sizeof(pattern)) == 0, "newBufferWithBytes 1000: contents round trip");

		// --- stage 2: textures
		MTLTextureDescriptor* td = [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:MTLPixelFormatRGBA8Unorm width:64 height:64 mipmapped:NO];
		td.usage = MTLTextureUsageShaderRead | MTLTextureUsageRenderTarget;
		td.storageMode = MTLStorageModeShared;
		id<MTLTexture> tex = [dev newTextureWithDescriptor:td];
		CHECK(tex != nil && tex.width == 64, "newTextureWithDescriptor RGBA8 64x64 shared: %p", tex);
		uint8_t img[64 * 64 * 4], back[64 * 64 * 4];
		for (int i = 0; i < (int)sizeof(img); i++) img[i] = (uint8_t)(i ^ (i >> 8));
		[tex replaceRegion:MTLRegionMake2D(0, 0, 64, 64) mipmapLevel:0 withBytes:img bytesPerRow:256];
		memset(back, 0, sizeof(back));
		[tex getBytes:back bytesPerRow:256 fromRegion:MTLRegionMake2D(0, 0, 64, 64) mipmapLevel:0];
		CHECK(memcmp(img, back, sizeof(img)) == 0, "texture replaceRegion/getBytes round trip (64x64)");
		uint8_t sub[8 * 4 * 4], subback[8 * 4 * 4];
		for (int i = 0; i < (int)sizeof(sub); i++) sub[i] = (uint8_t)(200 + i);
		[tex replaceRegion:MTLRegionMake2D(10, 20, 8, 4) mipmapLevel:0 withBytes:sub bytesPerRow:32];
		[tex getBytes:subback bytesPerRow:32 fromRegion:MTLRegionMake2D(10, 20, 8, 4) mipmapLevel:0];
		CHECK(memcmp(sub, subback, sizeof(sub)) == 0, "texture sub-region replace/getBytes (8x4 at 10,20)");

		// --- stage 3: command buffers, clear, blits
		id<MTLCommandQueue> q = [dev newCommandQueue];
		CHECK(q != nil, "newCommandQueue");
		MTLTextureDescriptor* rd = [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:MTLPixelFormatBGRA8Unorm width:128 height:96 mipmapped:NO];
		rd.usage = MTLTextureUsageRenderTarget | MTLTextureUsageShaderRead;
		rd.storageMode = MTLStorageModePrivate;
		id<MTLTexture> rt = [dev newTextureWithDescriptor:rd];
		CHECK(rt != nil, "private BGRA8 128x96 render target");
		id<MTLBuffer> rb = [dev newBufferWithLength:128 * 96 * 4 options:MTLResourceStorageModeShared];
		memset(rb.contents, 0xee, rb.length);

		id<MTLCommandBuffer> cb = [q commandBuffer];
		__block int completed = 0, scheduled = 0;
		__block MTLCommandBufferStatus seen = 0;
		[cb addScheduledHandler:^(id<MTLCommandBuffer> c) { (void)c; scheduled++; }];
		[cb addCompletedHandler:^(id<MTLCommandBuffer> c) { completed++; seen = c.status; }];
		MTLRenderPassDescriptor* pass = [MTLRenderPassDescriptor renderPassDescriptor];
		pass.colorAttachments[0].texture = rt;
		pass.colorAttachments[0].loadAction = MTLLoadActionClear;
		pass.colorAttachments[0].storeAction = MTLStoreActionStore;
		pass.colorAttachments[0].clearColor = MTLClearColorMake(1.0, 0.5, 0.25, 1.0);
		id<MTLRenderCommandEncoder> re = [cb renderCommandEncoderWithDescriptor:pass];
		CHECK(re != nil, "renderCommandEncoderWithDescriptor (clear)");
		[re endEncoding];
		id<MTLBlitCommandEncoder> be = [cb blitCommandEncoder];
		[be copyFromTexture:rt sourceSlice:0 sourceLevel:0 sourceOrigin:MTLOriginMake(0, 0, 0) sourceSize:MTLSizeMake(128, 96, 1)
			toBuffer:rb destinationOffset:0 destinationBytesPerRow:512 destinationBytesPerImage:512 * 96];
		// buffer -> buffer
		[be copyFromBuffer:b1 sourceOffset:1024 toBuffer:b1 destinationOffset:32768 size:4096];
		// buffer -> texture (the 1000-byte pattern buffer's first 8x8 RGBA8 texels = 256 bytes into tex at 40,40)
		[be copyFromBuffer:b2 sourceOffset:0 sourceBytesPerRow:32 sourceBytesPerImage:256 sourceSize:MTLSizeMake(8, 8, 1)
			toTexture:tex destinationSlice:0 destinationLevel:0 destinationOrigin:MTLOriginMake(40, 40, 0)];
		[be fillBuffer:b1 range:NSMakeRange(60000, 100) value:0x5a];
		[be endEncoding];
		id<MTLSharedEvent> ev = [dev newSharedEvent];
		CHECK(ev != nil, "newSharedEvent");
		[cb encodeSignalEvent:ev value:42];
		t0 = now();
		[cb commit];
		[cb waitUntilCompleted];
		double ms = (now() - t0) * 1000;
		usleep(100000); // handlers run asynchronously after waitUntilCompleted may return
		CHECK(cb.status == MTLCommandBufferStatusCompleted, "command buffer completed: status %lu error %s (%.1f ms)", (unsigned long)cb.status,
			cb.error ? cb.error.description.UTF8String : "none", ms);
		CHECK(completed == 1 && seen == MTLCommandBufferStatusCompleted, "addCompletedHandler ran (%d, status %lu)", completed, (unsigned long)seen);
		CHECK(scheduled == 1, "addScheduledHandler ran (%d)", scheduled);
		printf("INFO GPUStartTime=%f GPUEndTime=%f\n", cb.GPUStartTime, cb.GPUEndTime);
		const uint8_t* px = rb.contents;
		int bad = 0;
		for (int i = 0; i < 128 * 96; i++) {
			const uint8_t* p = px + 4 * i;
			// BGRA8 of (r 1.0, g 0.5, b 0.25, a 1.0)
			if (p[0] < 63 || p[0] > 64 || p[1] < 127 || p[1] > 128 || p[2] != 255 || p[3] != 255) bad++;
		}
		CHECK(bad == 0, "GPU clear to (1, 0.5, 0.25, 1) read back via blit: first texel BGRA = %u,%u,%u,%u, %d of %d texels wrong",
			px[0], px[1], px[2], px[3], bad, 128 * 96);
		CHECK(memcmp((char*)b1.contents + 32768, (char*)b1.contents + 1024, 4096) == 0, "blit buffer->buffer (4096 bytes)");
		int fillok = 1;
		for (int i = 60000; i < 60100; i++) if (((uint8_t*)b1.contents)[i] != 0x5a) fillok = 0;
		CHECK(fillok && ((uint8_t*)b1.contents)[60100] != 0x5a, "fillBuffer 100 bytes");
		uint8_t t8[8 * 8 * 4];
		[tex getBytes:t8 bytesPerRow:32 fromRegion:MTLRegionMake2D(40, 40, 8, 8) mipmapLevel:0];
		CHECK(memcmp(t8, pattern, 256) == 0, "blit buffer->texture (8x8 at 40,40), read with getBytes");
		CHECK(ev.signaledValue == 42, "shared event signaled by GPU: %llu", ev.signaledValue);

		// event from the CPU + a command buffer waiting for it
		id<MTLCommandBuffer> cb2 = [q commandBuffer];
		[cb2 encodeWaitForEvent:ev value:50];
		id<MTLBlitCommandEncoder> be2 = [cb2 blitCommandEncoder];
		[be2 fillBuffer:rb range:NSMakeRange(0, 16) value:0x11];
		[be2 endEncoding];
		[cb2 encodeSignalEvent:ev value:60];
		[cb2 commit];
		usleep(200000);
		CHECK(cb2.status != MTLCommandBufferStatusCompleted && ((uint8_t*)rb.contents)[0] != 0x11, "command buffer waits for event value 50 (status %lu)",
			(unsigned long)cb2.status);
		ev.signaledValue = 50;
		[cb2 waitUntilCompleted];
		CHECK(cb2.status == MTLCommandBufferStatusCompleted && ((uint8_t*)rb.contents)[0] == 0x11 && ev.signaledValue == 60,
			"CPU setSignaledValue(50) released it; it signaled 60 (value %llu)", ev.signaledValue);

		// listener
		MTLSharedEventListener* li = [[MTLSharedEventListener alloc] initWithDispatchQueue:dispatch_queue_create("probe.listener", 0)];
		__block uint64_t notified = 0;
		dispatch_semaphore_t sem = dispatch_semaphore_create(0);
		[ev notifyListener:li atValue:70 block:^(id<MTLSharedEvent> e, uint64_t v) { (void)e; notified = v; dispatch_semaphore_signal(sem); }];
		id<MTLCommandBuffer> cb3 = [q commandBuffer];
		[cb3 encodeSignalEvent:ev value:70];
		[cb3 commit];
		long timedout = dispatch_semaphore_wait(sem, dispatch_time(DISPATCH_TIME_NOW, 5 * NSEC_PER_SEC));
		CHECK(!timedout && notified == 70, "notifyListener:atValue:70 fired (%llu)", notified);

		// many small command buffers
		t0 = now();
		id<MTLCommandBuffer> last = nil;
		for (int i = 0; i < 100; i++) {
			id<MTLCommandBuffer> c = [q commandBuffer];
			id<MTLBlitCommandEncoder> e = [c blitCommandEncoder];
			[e fillBuffer:b1 range:NSMakeRange(i * 4, 4) value:(uint8_t)i];
			[e endEncoding];
			[c commit];
			last = c;
		}
		[last waitUntilCompleted];
		int seqok = 1;
		for (int i = 0; i < 100; i++) if (((uint8_t*)b1.contents)[i * 4 + 3] != (uint8_t)i) seqok = 0;
		CHECK(seqok, "100 command buffers in order (%.1f ms total)", (now() - t0) * 1000);

		// --- stage 4: compute
		compute_tests(dev, q);

		// --- stage 5: render
		render_tests(dev, q);
		depth_clip_tests(dev, q);

		// --- stage 6: mesh shading
		mesh_tests(dev, q);

		// --- stage 7: argument buffers tier 2
		argbuf_tests(dev, q);
	}
	printf("SUMMARY %d passed %d failed\n", passes, fails);
	return fails != 0;
}
