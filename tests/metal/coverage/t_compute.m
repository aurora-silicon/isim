// x86Sim MetalCoverage: compute: dispatch forms, bindings, threadgroup memory, atomics, SIMD-groups, textures, constants.
#import "mtlcov.h"

static NSString* const SRC = MC_MSL
	"kernel void add(device const float* a [[buffer(0)]], device const float* b [[buffer(1)]], device float* c [[buffer(2)]],\n"
	"                uint i [[thread_position_in_grid]]) { c[i] = a[i] + b[i]; }\n"
	"struct P { float k; uint n; };\n"
	"kernel void scale(constant P& p [[buffer(0)]], device float* x [[buffer(1)]], uint i [[thread_position_in_grid]]) {\n"
	"  if (i < p.n) x[i] *= p.k; }\n"
	"kernel void tgsum(device const uint* in [[buffer(0)]], device uint* out [[buffer(1)]], threadgroup uint* s [[threadgroup(0)]],\n"
	"                  uint t [[thread_index_in_threadgroup]], uint g [[threadgroup_position_in_grid]], uint n [[threads_per_threadgroup]]) {\n"
	"  s[t] = in[g * n + t]; threadgroup_barrier(mem_flags::mem_threadgroup);\n"
	"  for (uint k = n / 2; k > 0; k /= 2) { if (t < k) s[t] += s[t + k]; threadgroup_barrier(mem_flags::mem_threadgroup); }\n"
	"  if (t == 0) out[g] = s[0]; }\n"
	"kernel void atom(device atomic_uint* c [[buffer(0)]], device atomic_uint* m [[buffer(1)]], uint i [[thread_position_in_grid]]) {\n"
	"  atomic_fetch_add_explicit(c, 1, memory_order_relaxed); atomic_fetch_max_explicit(m, i, memory_order_relaxed); }\n"
	"kernel void simdk(device uint* out [[buffer(0)]], uint i [[thread_position_in_grid]], uint l [[thread_index_in_simdgroup]],\n"
	"                 uint w [[threads_per_simdgroup]]) {\n"
	"  uint s = simd_sum(i); uint b = simd_broadcast(i, 0); out[i] = (simd_shuffle_down(i, 1) == (l + 1 < w ? i + 1 : i)) ? s - b : 0xffffffff; }\n"
	"kernel void writetex(texture2d<float, access::write> t [[texture(0)]], uint2 p [[thread_position_in_grid]]) {\n"
	"  t.write(float4(p.x / 255.0, p.y / 255.0, 0.5, 1.0), p); }\n"
	"kernel void readwrite(texture2d<float, access::read_write> t [[texture(0)]], uint2 p [[thread_position_in_grid]]) {\n"
	"  t.write(t.read(p) * 0.5, p); }\n"
	"constant float fk [[function_constant(0)]];\n"
	"constant bool fb [[function_constant(1)]];\n"
	"kernel void fconst(device float* x [[buffer(0)]], uint i [[thread_position_in_grid]]) { x[i] = fb ? fk * i : -1.0; }\n"
	"kernel void sample(texture2d<float> t [[texture(0)]], sampler s [[sampler(0)]], device float4* o [[buffer(0)]],\n"
	"                   uint i [[thread_position_in_grid]]) { o[i] = t.sample(s, float2((i + 0.5) / 4.0, 0.5)); }\n";

MC_TEST(compute, dispatch_threadgroups, "MTLCommandBuffer computeCommandEncoder;MTLDevice newComputePipelineStateWithFunction:error:;"
        "MTLComputeCommandEncoder setComputePipelineState:;MTLComputeCommandEncoder setBuffer:offset:atIndex:;"
        "MTLComputeCommandEncoder dispatchThreadgroups:threadsPerThreadgroup:;MTLLibrary newFunctionWithName:;"
        "MTLDevice newLibraryWithSource:options:error:;MTLComputePipelineState threadExecutionWidth;"
        "MTLComputePipelineState maxTotalThreadsPerThreadgroup") {
	NSError* err = nil;
	id<MTLComputePipelineState> p = mc_cps(dev, SRC, @"add", &err);
	MC_NOTNIL(p, err);
	[detail appendFormat:@"width %lu max %lu ", (unsigned long)p.threadExecutionWidth, (unsigned long)p.maxTotalThreadsPerThreadgroup];
	int n = 4096;
	id<MTLBuffer> a = mc_buf(dev, n * 4), b = mc_buf(dev, n * 4), c = mc_buf(dev, n * 4);
	for (int i = 0; i < n; i++) { ((float*)a.contents)[i] = i; ((float*)b.contents)[i] = 0.5f * i; }
	id<MTLCommandBuffer> cb = [mc_queue(dev) commandBuffer];
	id<MTLComputeCommandEncoder> ce = [cb computeCommandEncoder];
	[ce setComputePipelineState:p];
	[ce setBuffer:a offset:0 atIndex:0]; [ce setBuffer:b offset:0 atIndex:1]; [ce setBuffer:c offset:0 atIndex:2];
	[ce dispatchThreadgroups:MTLSizeMake(n / 64, 1, 1) threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];
	[ce endEncoding];
	NSString* e = mc_run(cb);
	MC_CHECK(!e, @"%@", e);
	for (int i = 0; i < n; i++) MC_CHECK(((float*)c.contents)[i] == 1.5f * i, @"c[%d] = %f", i, ((float*)c.contents)[i]);
	return MC_PASS;
}

MC_TEST(compute, dispatch_threads_nonuniform, "MTLComputeCommandEncoder dispatchThreads:threadsPerThreadgroup:;"
        "MTLComputeCommandEncoder setBytes:length:atIndex:;MTLComputeCommandEncoder setBufferOffset:atIndex:") {
	MC_CLAIM([dev supportsFamily:MTLGPUFamilyApple4] || [dev supportsFamily:MTLGPUFamilyMac2]);
	NSError* err = nil;
	id<MTLComputePipelineState> p = mc_cps(dev, SRC, @"scale", &err);
	MC_NOTNIL(p, err);
	int n = 1000;
	id<MTLBuffer> x = mc_buf(dev, (n + 16) * 4);
	for (int i = 0; i < n + 16; i++) ((float*)x.contents)[i] = 1;
	struct { float k; uint32_t n; } prm = { 3, (uint32_t)n };
	id<MTLCommandBuffer> cb = [mc_queue(dev) commandBuffer];
	id<MTLComputeCommandEncoder> ce = [cb computeCommandEncoder];
	[ce setComputePipelineState:p];
	[ce setBytes:&prm length:sizeof prm atIndex:0];
	[ce setBuffer:x offset:0 atIndex:1];
	[ce setBufferOffset:16 * 4 atIndex:1];  // the kernel's x[0] is element 16
	[ce dispatchThreads:MTLSizeMake(n, 1, 1) threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];
	[ce endEncoding];
	NSString* e = mc_run(cb);
	MC_CHECK(!e, @"%@", e);
	float* f = x.contents;
	MC_CHECK(f[15] == 1 && f[16] == 3 && f[16 + n - 1] == 3 && f[16 + n - 1 + 1 - 1] == 3, @"%f %f %f", f[15], f[16], f[16 + n - 1]);
	return MC_PASS;
}

MC_TEST(compute, threadgroup_memory, "MTLComputeCommandEncoder setThreadgroupMemoryLength:atIndex:") {
	NSError* err = nil;
	id<MTLComputePipelineState> p = mc_cps(dev, SRC, @"tgsum", &err);
	MC_NOTNIL(p, err);
	int g = 32, n = 256;
	id<MTLBuffer> in = mc_buf(dev, g * n * 4), out = mc_buf(dev, g * 4);
	for (int i = 0; i < g * n; i++) ((uint32_t*)in.contents)[i] = i;
	id<MTLCommandBuffer> cb = [mc_queue(dev) commandBuffer];
	id<MTLComputeCommandEncoder> ce = [cb computeCommandEncoder];
	[ce setComputePipelineState:p];
	[ce setBuffer:in offset:0 atIndex:0]; [ce setBuffer:out offset:0 atIndex:1];
	[ce setThreadgroupMemoryLength:n * 4 atIndex:0];
	[ce dispatchThreadgroups:MTLSizeMake(g, 1, 1) threadsPerThreadgroup:MTLSizeMake(n, 1, 1)];
	[ce endEncoding];
	NSString* e = mc_run(cb);
	MC_CHECK(!e, @"%@", e);
	for (int k = 0; k < g; k++) {
		uint32_t want = (uint32_t)(n * (2u * k * n + n - 1) / 2);
		MC_CHECK(((uint32_t*)out.contents)[k] == want, @"group %d: %u want %u", k, ((uint32_t*)out.contents)[k], want);
	}
	return MC_PASS;
}

MC_TEST(compute, atomics, "MTLComputeCommandEncoder dispatchThreadgroups:threadsPerThreadgroup:") {
	NSError* err = nil;
	id<MTLComputePipelineState> p = mc_cps(dev, SRC, @"atom", &err);
	MC_NOTNIL(p, err);
	id<MTLBuffer> c = mc_buf(dev, 4), m = mc_buf(dev, 4);
	id<MTLCommandBuffer> cb = [mc_queue(dev) commandBuffer];
	id<MTLComputeCommandEncoder> ce = [cb computeCommandEncoder];
	[ce setComputePipelineState:p];
	[ce setBuffer:c offset:0 atIndex:0]; [ce setBuffer:m offset:0 atIndex:1];
	[ce dispatchThreadgroups:MTLSizeMake(1000, 1, 1) threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];
	[ce endEncoding];
	NSString* e = mc_run(cb);
	MC_CHECK(!e, @"%@", e);
	MC_CHECK(*(uint32_t*)c.contents == 64000 && *(uint32_t*)m.contents == 63999, @"count %u max %u",
		*(uint32_t*)c.contents, *(uint32_t*)m.contents);
	return MC_PASS;
}

MC_TEST(compute, simdgroup_ops, "MTLComputeCommandEncoder dispatchThreadgroups:threadsPerThreadgroup:") {
	MC_CLAIM([dev supportsFamily:MTLGPUFamilyApple6] || [dev supportsFamily:MTLGPUFamilyMac2]);
	NSError* err = nil;
	id<MTLComputePipelineState> p = mc_cps(dev, SRC, @"simdk", &err);
	MC_NOTNIL(p, err);
	NSUInteger w = p.threadExecutionWidth, n = w * 8;
	id<MTLBuffer> o = mc_buf(dev, n * 4);
	id<MTLCommandBuffer> cb = [mc_queue(dev) commandBuffer];
	id<MTLComputeCommandEncoder> ce = [cb computeCommandEncoder];
	[ce setComputePipelineState:p];
	[ce setBuffer:o offset:0 atIndex:0];
	[ce dispatchThreadgroups:MTLSizeMake(8, 1, 1) threadsPerThreadgroup:MTLSizeMake(w, 1, 1)];
	[ce endEncoding];
	NSString* e = mc_run(cb);
	MC_CHECK(!e, @"%@", e);
	for (NSUInteger g = 0; g < 8; g++) {
		uint32_t base = (uint32_t)(g * w), sum = (uint32_t)(w * base + w * (w - 1) / 2);
		uint32_t got = ((uint32_t*)o.contents)[base + 1];
		MC_CHECK(got == sum - base, @"group %lu: %u want %u (width %lu)", (unsigned long)g, got, sum - base, (unsigned long)w);
	}
	return MC_PASS;
}

MC_TEST(compute, texture_write_readwrite, "MTLComputeCommandEncoder setTexture:atIndex:;MTLDevice readWriteTextureSupport") {
	NSError* err = nil;
	id<MTLComputePipelineState> pw = mc_cps(dev, SRC, @"writetex", &err);
	MC_NOTNIL(pw, err);
	id<MTLComputePipelineState> prw = mc_cps(dev, SRC, @"readwrite", &err);
	id<MTLTexture> t = mc_tex(dev, MTLPixelFormatRGBA8Unorm, 64, 32, MTLTextureUsageShaderRead | MTLTextureUsageShaderWrite);
	id<MTLCommandBuffer> cb = [mc_queue(dev) commandBuffer];
	id<MTLComputeCommandEncoder> ce = [cb computeCommandEncoder];
	[ce setComputePipelineState:pw];
	[ce setTexture:t atIndex:0];
	[ce dispatchThreadgroups:MTLSizeMake(8, 4, 1) threadsPerThreadgroup:MTLSizeMake(8, 8, 1)];
	if (prw) {
		[ce memoryBarrierWithScope:MTLBarrierScopeTextures];
		[ce setComputePipelineState:prw];
		[ce dispatchThreadgroups:MTLSizeMake(8, 4, 1) threadsPerThreadgroup:MTLSizeMake(8, 8, 1)];
	}
	[ce endEncoding];
	NSString* e = mc_run(cb);
	MC_CHECK(!e, @"%@", e);
	uint32_t v = mc_texel_rgba8(t, 40, 20);
	int r = v & 0xff, g = (v >> 8) & 0xff, b = (v >> 16) & 0xff;
	int f = prw ? 2 : 1;
	MC_CHECK(abs(r - 40 / f) <= 1 && abs(g - 20 / f) <= 1 && abs(b - 128 / f) <= 1, @"(40,20) = %08x", v);
	if (!prw) MC_FAILF(@"read_write texture kernel did not compile: %@", err.localizedDescription);
	return MC_PASS;
}

MC_TEST(compute, function_constants, "MTLLibrary newFunctionWithName:constantValues:error:;MTLFunctionConstantValues setConstantValue:type:atIndex:;"
        "MTLFunctionConstantValues setConstantValue:type:withName:;MTLFunction functionConstantsDictionary") {
	NSError* err = nil;
	id<MTLLibrary> l = mc_lib(dev, SRC, &err);
	MC_NOTNIL(l, err);
	MTLFunctionConstantValues* cv = [MTLFunctionConstantValues new];
	float k = 2.5f; bool b = true;
	[cv setConstantValue:&k type:MTLDataTypeFloat atIndex:0];
	[cv setConstantValue:&b type:MTLDataTypeBool withName:@"fb"];
	id<MTLFunction> f = [l newFunctionWithName:@"fconst" constantValues:cv error:&err];
	MC_NOTNIL(f, err);
	id<MTLComputePipelineState> p = [dev newComputePipelineStateWithFunction:f error:&err];
	MC_NOTNIL(p, err);
	id<MTLBuffer> x = mc_buf(dev, 64 * 4);
	id<MTLCommandBuffer> cb = [mc_queue(dev) commandBuffer];
	id<MTLComputeCommandEncoder> ce = [cb computeCommandEncoder];
	[ce setComputePipelineState:p]; [ce setBuffer:x offset:0 atIndex:0];
	[ce dispatchThreadgroups:MTLSizeMake(1, 1, 1) threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];
	[ce endEncoding];
	NSString* e = mc_run(cb);
	MC_CHECK(!e, @"%@", e);
	MC_CHECK(((float*)x.contents)[10] == 25.0f, @"x[10] = %f", ((float*)x.contents)[10]);
	return MC_PASS;
}

MC_TEST(compute, samplers, "MTLDevice newSamplerStateWithDescriptor:;MTLComputeCommandEncoder setSamplerState:atIndex:;"
        "MTLSamplerDescriptor minFilter;MTLSamplerDescriptor magFilter;MTLSamplerDescriptor sAddressMode") {
	NSError* err = nil;
	id<MTLComputePipelineState> p = mc_cps(dev, SRC, @"sample", &err);
	MC_NOTNIL(p, err);
	id<MTLTexture> t = mc_tex(dev, MTLPixelFormatRGBA8Unorm, 2, 1, MTLTextureUsageShaderRead);
	uint32_t px[2] = { 0xff000000, 0xffffffff };
	[t replaceRegion:MTLRegionMake2D(0, 0, 2, 1) mipmapLevel:0 withBytes:px bytesPerRow:8];
	MTLSamplerDescriptor* sd = [MTLSamplerDescriptor new];
	sd.minFilter = sd.magFilter = MTLSamplerMinMagFilterLinear;
	sd.sAddressMode = sd.tAddressMode = MTLSamplerAddressModeClampToEdge;
	id<MTLSamplerState> s = [dev newSamplerStateWithDescriptor:sd];
	MC_NOTNIL(s, nil);
	id<MTLBuffer> o = mc_buf(dev, 4 * 16);
	id<MTLCommandBuffer> cb = [mc_queue(dev) commandBuffer];
	id<MTLComputeCommandEncoder> ce = [cb computeCommandEncoder];
	[ce setComputePipelineState:p]; [ce setTexture:t atIndex:0]; [ce setSamplerState:s atIndex:0]; [ce setBuffer:o offset:0 atIndex:0];
	[ce dispatchThreadgroups:MTLSizeMake(1, 1, 1) threadsPerThreadgroup:MTLSizeMake(4, 1, 1)];
	[ce endEncoding];
	NSString* e = mc_run(cb);
	MC_CHECK(!e, @"%@", e);
	float* f = o.contents;  // u = 0.125, 0.375, 0.625, 0.875 over 2 texels: 0, 0.25, 0.75, 1 (linear, clamped)
	float want[4] = { 0, 0.25f, 0.75f, 1 };
	for (int i = 0; i < 4; i++) MC_CHECK(fabsf(f[i * 4] - want[i]) < 0.02f, @"sample %d = %f want %f", i, f[i * 4], want[i]);
	return MC_PASS;
}

MC_TEST(compute, indirect_dispatch, "MTLComputeCommandEncoder dispatchThreadgroupsWithIndirectBuffer:indirectBufferOffset:threadsPerThreadgroup:") {
	MC_CLAIM([dev supportsFamily:MTLGPUFamilyApple3] || [dev supportsFamily:MTLGPUFamilyMac2]);
	NSError* err = nil;
	id<MTLComputePipelineState> p = mc_cps(dev, SRC, @"atom", &err);
	MC_NOTNIL(p, err);
	id<MTLBuffer> c = mc_buf(dev, 4), m = mc_buf(dev, 4), ind = mc_buf(dev, 16);
	uint32_t* args = (uint32_t*)((uint8_t*)ind.contents + 4);
	args[0] = 10; args[1] = 2; args[2] = 1;
	id<MTLCommandBuffer> cb = [mc_queue(dev) commandBuffer];
	id<MTLComputeCommandEncoder> ce = [cb computeCommandEncoder];
	[ce setComputePipelineState:p];
	[ce setBuffer:c offset:0 atIndex:0]; [ce setBuffer:m offset:0 atIndex:1];
	[ce dispatchThreadgroupsWithIndirectBuffer:ind indirectBufferOffset:4 threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
	[ce endEncoding];
	NSString* e = mc_run(cb);
	MC_CHECK(!e, @"%@", e);
	MC_CHECK(*(uint32_t*)c.contents == 10 * 2 * 32, @"threads ran %u, want %u", *(uint32_t*)c.contents, 10 * 2 * 32);
	return MC_PASS;
}

MC_TEST(compute, concurrent_dispatch_and_barrier, "MTLCommandBuffer computeCommandEncoderWithDispatchType:;MTLComputeCommandEncoder memoryBarrierWithScope:;"
        "MTLComputeCommandEncoder memoryBarrierWithResources:count:;MTLComputeCommandEncoder dispatchType") {
	NSError* err = nil;
	id<MTLComputePipelineState> p = mc_cps(dev, SRC, @"scale", &err);
	MC_NOTNIL(p, err);
	id<MTLBuffer> x = mc_buf(dev, 256 * 4);
	for (int i = 0; i < 256; i++) ((float*)x.contents)[i] = 1;
	struct { float k; uint32_t n; } prm = { 2, 256 };
	id<MTLCommandBuffer> cb = [mc_queue(dev) commandBuffer];
	id<MTLComputeCommandEncoder> ce = [cb computeCommandEncoderWithDispatchType:MTLDispatchTypeConcurrent];
	MC_CHECK(ce.dispatchType == MTLDispatchTypeConcurrent, @"dispatchType");
	[ce setComputePipelineState:p];
	[ce setBytes:&prm length:sizeof prm atIndex:0];
	[ce setBuffer:x offset:0 atIndex:1];
	for (int k = 0; k < 4; k++) {
		[ce dispatchThreadgroups:MTLSizeMake(4, 1, 1) threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];
		if (k & 1) [ce memoryBarrierWithScope:MTLBarrierScopeBuffers];
		else [ce memoryBarrierWithResources:(id<MTLResource>[]){ x } count:1];
	}
	[ce endEncoding];
	NSString* e = mc_run(cb);
	MC_CHECK(!e, @"%@", e);
	MC_CHECK(((float*)x.contents)[100] == 16, @"x = %f after 4 barriered doublings", ((float*)x.contents)[100]);
	return MC_PASS;
}

// A kernel's stage_in with MTLBufferLayoutStrideDynamic: the stride comes with each bind, which Apple's simulator
// client raises for, so libsimshim carries it (host/simshim/compat/simshim_carry.m). N records STRIDE bytes apart
// after LEAD bytes of -1: each has its value at byte 4, which the kernel doubles. `form`: 0 the buffer bind, 1 the
// offset form after a bind at another offset and stride, 2 the bytes form, 3 the array form.
static NSString* const KSTAGE = MC_MSL
	"struct KI { float v [[attribute(0)]]; };\n"
	"kernel void kstage(KI i [[stage_in]], device float* o [[buffer(1)]], uint g [[thread_position_in_grid]]) {\n"
	"  o[g] = i.v * 2; }\n";
static NSString* kernel_stride(id<MTLDevice> dev, int form) {
	enum { N = 16, STRIDE = 12, LEAD = 24 };
	NSError* err = nil;
	id<MTLLibrary> l = mc_lib(dev, KSTAGE, &err);
	if (!l) return [NSString stringWithFormat:@"library: %@", err];
	MTLComputePipelineDescriptor* d = [MTLComputePipelineDescriptor new];
	d.computeFunction = [l newFunctionWithName:@"kstage"];
	MTLStageInputOutputDescriptor* s = [MTLStageInputOutputDescriptor stageInputOutputDescriptor];
	s.attributes[0].format = MTLAttributeFormatFloat; s.attributes[0].offset = 4; s.attributes[0].bufferIndex = 0;
	s.layouts[0].stride = MTLBufferLayoutStrideDynamic;
	s.layouts[0].stepFunction = MTLStepFunctionThreadPositionInGridX;
	d.stageInputDescriptor = s;
	id<MTLComputePipelineState> p = [dev newComputePipelineStateWithDescriptor:d options:MTLPipelineOptionNone
	                                                                reflection:nil error:&err];
	if (!p) return [NSString stringWithFormat:@"pipeline: %@", err];
	float data[(LEAD + N * STRIDE) / 4];
	for (unsigned k = 0; k < sizeof data / 4; k++) data[k] = -1;
	for (int k = 0; k < N; k++) data[(LEAD + k * STRIDE + 4) / 4] = k + 1;
	id<MTLBuffer> in = [dev newBufferWithBytes:data length:sizeof data options:0], out = mc_buf(dev, N * 4);
	id<MTLCommandBuffer> cb = [mc_queue(dev) commandBuffer];
	id<MTLComputeCommandEncoder> ce = [cb computeCommandEncoder];
	[ce setComputePipelineState:p];
	[ce setBuffer:out offset:0 atIndex:1];
	switch (form) {
	case 0: [ce setBuffer:in offset:LEAD attributeStride:STRIDE atIndex:0]; break;
	case 1:
		[ce setBuffer:in offset:0 attributeStride:8 atIndex:0];
		[ce setBufferOffset:LEAD attributeStride:STRIDE atIndex:0];
		break;
	case 2: [ce setBytes:(const uint8_t*)data + LEAD length:N * STRIDE attributeStride:STRIDE atIndex:0]; break;
	default: {
		__unsafe_unretained id<MTLBuffer> bs[1] = { in };
		NSUInteger os[1] = { LEAD }, ss[1] = { STRIDE };
		[ce setBuffers:bs offsets:os attributeStrides:ss withRange:NSMakeRange(0, 1)];
	}
	}
	[ce dispatchThreads:MTLSizeMake(N, 1, 1) threadsPerThreadgroup:MTLSizeMake(N, 1, 1)];
	[ce endEncoding];
	NSString* e = mc_run(cb);
	if (e) return e;
	const float* o = out.contents;
	for (int k = 0; k < N; k++)
		if (o[k] != 2.0f * (k + 1)) return [NSString stringWithFormat:@"out[%d] = %g, want %g", k, o[k], 2.0f * (k + 1)];
	return nil;
}
MC_TEST(compute, stage_in_attribute_stride_dynamic, "MTLComputeCommandEncoder setBuffer:offset:attributeStride:atIndex:;"
        "MTLComputePipelineDescriptor stageInputDescriptor;MTLBufferLayoutStrideDynamic") {
	NSString* e = kernel_stride(dev, 0); MC_CHECK(!e, @"%@", e); return MC_PASS;
}
MC_TEST(compute, stage_in_offset_attribute_stride, "MTLComputeCommandEncoder setBufferOffset:attributeStride:atIndex:") {
	NSString* e = kernel_stride(dev, 1); MC_CHECK(!e, @"%@", e); return MC_PASS;
}
MC_TEST(compute, stage_in_bytes_attribute_stride, "MTLComputeCommandEncoder setBytes:length:attributeStride:atIndex:") {
	NSString* e = kernel_stride(dev, 2); MC_CHECK(!e, @"%@", e); return MC_PASS;
}
MC_TEST(compute, stage_in_buffers_attribute_strides, "MTLComputeCommandEncoder setBuffers:offsets:attributeStrides:withRange:") {
	NSString* e = kernel_stride(dev, 3); MC_CHECK(!e, @"%@", e); return MC_PASS;
}

// Visible function tables (Metal 3): a kernel that links two [[visible]] functions calls them through a table, whose
// entries change between two command buffers; each dispatch sees the entries of its bind.
static NSString* const SRC_VFT = MC_MSL
	@"[[visible]] int vf_twice(int x) { return 2 * x; }\n"
	@"[[visible]] int vf_plus9(int x) { return x + 9; }\n"
	@"kernel void vf_call(device int* a [[buffer(0)]], visible_function_table<int(int)> t [[buffer(1)]],\n"
	@"                    uint i [[thread_position_in_grid]]) { a[i] = t[i & 1](a[i]); }\n";

static NSString* vft_dispatch(id<MTLDevice> dev, id<MTLComputePipelineState> p, id<MTLVisibleFunctionTable> t,
                              int (^want)(int))
{
	const int n = 256;
	id<MTLBuffer> a = mc_buf(dev, n * 4);
	for (int i = 0; i < n; i++) ((int32_t*)a.contents)[i] = i;
	id<MTLCommandBuffer> cb = [mc_queue(dev) commandBuffer];
	id<MTLComputeCommandEncoder> ce = [cb computeCommandEncoder];
	[ce setComputePipelineState:p];
	[ce setBuffer:a offset:0 atIndex:0];
	[ce setVisibleFunctionTable:t atBufferIndex:1];
	[ce dispatchThreads:MTLSizeMake(n, 1, 1) threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];
	[ce endEncoding];
	NSString* e = mc_run(cb);
	if (e) return e;
	for (int i = 0; i < n; i++)
		if (((int32_t*)a.contents)[i] != want(i))
			return [NSString stringWithFormat:@"a[%d] = %d, want %d", i, ((int32_t*)a.contents)[i], want(i)];
	return nil;
}

MC_TEST(compute, visible_function_table, "MTLComputePipelineDescriptor setLinkedFunctions:;"
        "MTLComputePipelineState functionHandleWithFunction:;MTLComputePipelineState newVisibleFunctionTableWithDescriptor:;"
        "MTLVisibleFunctionTable setFunction:atIndex:;MTLComputeCommandEncoder setVisibleFunctionTable:atBufferIndex:") {
	NSError* err = nil;
	id<MTLLibrary> l = mc_lib(dev, SRC_VFT, &err);
	MC_NOTNIL(l, err);
	id<MTLFunction> twice = [l newFunctionWithName:@"vf_twice"], plus9 = [l newFunctionWithName:@"vf_plus9"];
	MC_CHECK(twice && plus9, @"visible functions %@ %@", twice, plus9);
	MTLComputePipelineDescriptor* pd = [MTLComputePipelineDescriptor new];
	pd.computeFunction = [l newFunctionWithName:@"vf_call"];
	MTLLinkedFunctions* lf = [MTLLinkedFunctions linkedFunctions];
	lf.functions = @[ twice, plus9 ];
	pd.linkedFunctions = lf;
	id<MTLComputePipelineState> p = [dev newComputePipelineStateWithDescriptor:pd options:MTLPipelineOptionNone
	                                                                reflection:nil error:&err];
	MC_NOTNIL(p, err);
	MTLVisibleFunctionTableDescriptor* vd = [MTLVisibleFunctionTableDescriptor visibleFunctionTableDescriptor];
	vd.functionCount = 2;
	id<MTLVisibleFunctionTable> t = [p newVisibleFunctionTableWithDescriptor:vd];
	MC_CHECK(t, @"no visible function table");
	id<MTLFunctionHandle> ht = [p functionHandleWithFunction:twice], hp = [p functionHandleWithFunction:plus9];
	MC_CHECK(ht && hp, @"function handles %@ %@", ht, hp);
	[t setFunction:ht atIndex:0];
	[t setFunction:hp atIndex:1];
	NSString* e = vft_dispatch(dev, p, t, ^int(int i) { return i & 1 ? i + 9 : 2 * i; });
	MC_CHECK(!e, @"first entries: %@", e);
	[t setFunction:hp atIndex:0];
	[t setFunction:ht atIndex:1];
	e = vft_dispatch(dev, p, t, ^int(int i) { return i & 1 ? 2 * i : i + 9; });
	MC_CHECK(!e, @"swapped entries: %@", e);
	return MC_PASS;
}

// Two visible functions in a table of a pipeline state of their own, *p.
static id<MTLVisibleFunctionTable> vft_and_pipeline(id<MTLDevice> dev, id<MTLComputePipelineState>* p, NSError** err)
{
	id<MTLLibrary> l = mc_lib(dev, SRC_VFT, err);
	id<MTLFunction> twice = [l newFunctionWithName:@"vf_twice"], plus9 = [l newFunctionWithName:@"vf_plus9"];
	if (!twice || !plus9) return nil;
	MTLComputePipelineDescriptor* pd = [MTLComputePipelineDescriptor new];
	pd.computeFunction = [l newFunctionWithName:@"vf_call"];
	MTLLinkedFunctions* lf = [MTLLinkedFunctions linkedFunctions];
	lf.functions = @[ twice, plus9 ];
	pd.linkedFunctions = lf;
	*p = [dev newComputePipelineStateWithDescriptor:pd options:MTLPipelineOptionNone reflection:nil error:err];
	MTLVisibleFunctionTableDescriptor* vd = [MTLVisibleFunctionTableDescriptor visibleFunctionTableDescriptor];
	vd.functionCount = 2;
	id<MTLVisibleFunctionTable> t = [*p newVisibleFunctionTableWithDescriptor:vd];
	[t setFunction:[*p functionHandleWithFunction:twice] atIndex:0];
	[t setFunction:[*p functionHandleWithFunction:plus9] atIndex:1];
	return t;
}
// A committed command buffer that runs `p` on 0, 1, 2 … in *a, with `t` bound beside it.
static id<MTLCommandBuffer> vft_commit(id<MTLDevice> dev, id<MTLComputePipelineState> p, id<MTLVisibleFunctionTable> t, id<MTLBuffer>* a)
{
	const int n = 256;
	*a = mc_buf(dev, n * 4);
	for (int i = 0; i < n; i++) ((int32_t*)(*a).contents)[i] = i;
	id<MTLCommandBuffer> cb = [mc_queue(dev) commandBuffer];
	id<MTLComputeCommandEncoder> ce = [cb computeCommandEncoder];
	[ce setComputePipelineState:p];
	[ce setBuffer:*a offset:0 atIndex:0];
	[ce setVisibleFunctionTable:t atBufferIndex:1];
	[ce dispatchThreads:MTLSizeMake(n, 1, 1) threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];
	[ce endEncoding];
	[cb commit];
	return cb;
}
// Waits for it. nil: it has the kernel's results, or *failed with an error of Metal's; else what is wrong.
static NSString* vft_either(id<MTLCommandBuffer> cb, id<MTLBuffer> a, int (^want)(int), BOOL* failed)
{
	[cb waitUntilCompleted];
	*failed = cb.status == MTLCommandBufferStatusError;
	if (*failed) return [cb.error.domain isEqual:MTLCommandBufferErrorDomain] ? nil : [NSString stringWithFormat:@"failed with %@", cb.error];
	if (cb.status != MTLCommandBufferStatusCompleted || cb.error) return [NSString stringWithFormat:@"status %lu, %@", (unsigned long)cb.status, cb.error];
	for (int i = 0; i < 256; i++)
		if (((int32_t*)a.contents)[i] != want(i))
			return [NSString stringWithFormat:@"a[%d] = %d, want %d", i, ((int32_t*)a.contents)[i], want(i)];
	return nil;
}

// A table that outlives its pipeline state: the app lets go of the pipeline state and its handles, keeps the table, and binds
// it beside a kernel that has no table. What a device does with it is not documented and not known here, so either is right:
// the kernel's results, or a command buffer that failed with an error of Metal's. Never right: a Metal that is gone for the
// next command buffer, or for the other apps.
MC_TEST(compute, table_outlives_pipeline, "MTLComputePipelineState newVisibleFunctionTableWithDescriptor:;"
        "MTLComputeCommandEncoder setVisibleFunctionTable:atBufferIndex:;MTLCommandBuffer error") {
	NSError* err = nil;
	id<MTLComputePipelineState> plain = mc_cps(dev, MC_MSL
		@"kernel void vf_none(device int* a [[buffer(0)]], uint i [[thread_position_in_grid]]) { a[i] = 3 * a[i] + 1; }\n",
		@"vf_none", &err);
	MC_NOTNIL(plain, err);
	int (^want)(int) = ^int(int i) { return 3 * i + 1; };
	id<MTLVisibleFunctionTable> t = nil;
	@autoreleasepool {
		id<MTLComputePipelineState> p = nil;
		t = vft_and_pipeline(dev, &p, &err);
		MC_NOTNIL(t, err);
	}
	// (a whole command buffer: what let go of the pipeline state has arrived everywhere when it is done)
	NSString* e = vft_dispatch(dev, plain, nil, want);
	MC_CHECK(!e, @"with no table: %@", e);

	id<MTLBuffer> a = nil;
	id<MTLCommandBuffer> cb = vft_commit(dev, plain, t, &a);
	BOOL failed = NO;
	e = vft_either(cb, a, want, &failed);
	MC_CHECK(!e, @"%@", e);
	[detail appendString:failed ? [@"the command buffer fails: " stringByAppendingString:cb.error.localizedDescription] : @"the table is taken"];
	e = vft_dispatch(dev, plain, nil, want);
	MC_CHECK(!e, @"; the next command buffer: %@", e);
	return MC_PASS;
}

// The app lets go of the pipeline state right after the commit, while the command buffer that binds its table is on its way: 50
// times, each at a moment of its own, or as many as 8 seconds have. Either is right each time, as above; what must not happen is
// that Metal goes with it. Where all rounds end the same way, the moment was most likely never met.
MC_TEST(compute, table_bound_as_pipeline_goes, "MTLComputePipelineState newVisibleFunctionTableWithDescriptor:;"
        "MTLComputeCommandEncoder setVisibleFunctionTable:atBufferIndex:;MTLCommandBuffer error") {
	NSError* err = nil;
	id<MTLComputePipelineState> plain = mc_cps(dev, MC_MSL
		@"kernel void vf_none(device int* a [[buffer(0)]], uint i [[thread_position_in_grid]]) { a[i] = 3 * a[i] + 1; }\n",
		@"vf_none", &err);
	MC_NOTNIL(plain, err);
	int (^want)(int) = ^int(int i) { return 3 * i + 1; };
	enum { ROUNDS = 50 };
	int fails = 0, round = 0;
	CFAbsoluteTime until = CFAbsoluteTimeGetCurrent() + 8;
	for (; round < ROUNDS && CFAbsoluteTimeGetCurrent() < until; round++) {
		@autoreleasepool {
			id<MTLVisibleFunctionTable> t = nil;
			id<MTLBuffer> a = nil;
			id<MTLCommandBuffer> cb = nil;
			@autoreleasepool {
				id<MTLComputePipelineState> p = nil;
				t = vft_and_pipeline(dev, &p, &err);
				MC_CHECK(t, @"round %d: no table: %@", round, err);
				cb = vft_commit(dev, plain, t, &a);
				usleep(round * 20);
			}
			BOOL failed = NO;
			NSString* e = vft_either(cb, a, want, &failed);
			MC_CHECK(!e, @"round %d: %@", round, e);
			fails += failed;
		}
	}
	NSString* e = vft_dispatch(dev, plain, nil, want);
	MC_CHECK(!e, @"the next command buffer: %@", e);
	[detail appendFormat:@"%d of %d command buffers fail", fails, round];
	return MC_PASS;
}

// Pipeline-independent function handles (Metal 3): one handle of vf_twice, made with
// MTLFunctionOptionPipelineIndependent, from the device, in the tables of two pipeline states that link it in different
// places; vf_plus9, made without the option, has none.
static MCStatus independent_handle(id<MTLDevice> dev, NSMutableString* detail) API_AVAILABLE(ios(26.0)) {
	NSError* err = nil;
	id<MTLLibrary> l = mc_lib(dev, SRC_VFT, &err);
	MC_NOTNIL(l, err);
	MTLFunctionDescriptor* fd = [MTLFunctionDescriptor functionDescriptor];
	fd.name = @"vf_twice";
	fd.options = MTLFunctionOptionCompileToBinary | MTLFunctionOptionPipelineIndependent;
	id<MTLFunction> twice = [l newFunctionWithDescriptor:fd error:&err];
	MC_NOTNIL(twice, err);
	id<MTLFunction> plus9 = [l newFunctionWithName:@"vf_plus9"];
	MC_CHECK(plus9, @"no vf_plus9");
	id<MTLFunctionHandle> h = [dev functionHandleWithFunction:twice];
	MC_CHECK(h, @"no pipeline-independent handle of vf_twice (options %lu)", (unsigned long)twice.options);
	MC_CHECK(![dev functionHandleWithFunction:plus9],
	         @"a pipeline-independent handle of vf_plus9, made without the option");
	NSArray* orders = @[ @[ twice, plus9 ], @[ plus9, twice ] ];
	for (NSArray* fs in orders) {
		MTLComputePipelineDescriptor* pd = [MTLComputePipelineDescriptor new];
		pd.computeFunction = [l newFunctionWithName:@"vf_call"];
		MTLLinkedFunctions* lf = [MTLLinkedFunctions linkedFunctions];
		lf.functions = fs;
		pd.linkedFunctions = lf;
		id<MTLComputePipelineState> p = [dev newComputePipelineStateWithDescriptor:pd options:MTLPipelineOptionNone
		                                                                reflection:nil error:&err];
		MC_NOTNIL(p, err);
		MTLVisibleFunctionTableDescriptor* vd = [MTLVisibleFunctionTableDescriptor visibleFunctionTableDescriptor];
		vd.functionCount = 2;
		id<MTLVisibleFunctionTable> t = [p newVisibleFunctionTableWithDescriptor:vd];
		MC_CHECK(t, @"no visible function table");
		id<MTLFunctionHandle> hp = [p functionHandleWithFunction:plus9];
		MC_CHECK(hp, @"no handle of vf_plus9");
		[t setFunction:h atIndex:0];
		[t setFunction:hp atIndex:1];
		NSString* e = vft_dispatch(dev, p, t, ^int(int i) { return i & 1 ? i + 9 : 2 * i; });
		MC_CHECK(!e, @"vf_twice linked at %lu: %@", (unsigned long)[fs indexOfObject:twice], e);
	}
	return MC_PASS;
}

MC_TEST(compute, independent_function_handle, "MTLDevice functionHandleWithFunction:") {
	if (@available(iOS 26.0, *)) return independent_handle(dev, detail);
	MC_SKIPF(@"iOS before 26");
}

// A stitched function: combo(x, y) = st_mul(st_add(x, y), y), from a graph over two [[stitchable]] functions, called
// through a visible function table of a kernel that links it.
static NSString* const SRC_STITCH = MC_MSL
	@"[[stitchable]] int st_add(int a, int b) { return a + b; }\n"
	@"[[stitchable]] int st_mul(int a, int b) { return a * b; }\n"
	@"kernel void st_call(device int* a [[buffer(0)]], visible_function_table<int(int, int)> t [[buffer(1)]],\n"
	@"                    uint i [[thread_position_in_grid]]) { a[i] = t[0](a[i], 7); }\n";

MC_TEST(compute, stitched_library, "MTLDevice newLibraryWithStitchedDescriptor:error:") {
	NSError* err = nil;
	id<MTLLibrary> l = mc_lib(dev, SRC_STITCH, &err);
	MC_NOTNIL(l, err);
	id<MTLFunction> add = [l newFunctionWithName:@"st_add"], mul = [l newFunctionWithName:@"st_mul"];
	MC_CHECK(add && mul, @"stitchable functions %@ %@", add, mul);
	MTLFunctionStitchingInputNode* x = [[MTLFunctionStitchingInputNode alloc] initWithArgumentIndex:0];
	MTLFunctionStitchingInputNode* y = [[MTLFunctionStitchingInputNode alloc] initWithArgumentIndex:1];
	MTLFunctionStitchingFunctionNode* sum = [[MTLFunctionStitchingFunctionNode alloc] initWithName:@"st_add"
	                                                                                    arguments:@[ x, y ]
	                                                                          controlDependencies:@[]];
	MTLFunctionStitchingFunctionNode* prod = [[MTLFunctionStitchingFunctionNode alloc] initWithName:@"st_mul"
	                                                                                     arguments:@[ sum, y ]
	                                                                           controlDependencies:@[]];
	MTLFunctionStitchingGraph* g = [[MTLFunctionStitchingGraph alloc] initWithFunctionName:@"combo"
	                                                                                  nodes:@[ sum ]
	                                                                             outputNode:prod
	                                                                             attributes:@[]];
	MTLStitchedLibraryDescriptor* sd = [MTLStitchedLibraryDescriptor new];
	sd.functions = @[ add, mul ];
	sd.functionGraphs = @[ g ];
	id<MTLLibrary> sl = [dev newLibraryWithStitchedDescriptor:sd error:&err];
	MC_NOTNIL(sl, err);
	id<MTLFunction> combo = [sl newFunctionWithName:@"combo"];
	MC_CHECK(combo, @"no combo in %@", sl.functionNames);
	MTLComputePipelineDescriptor* pd = [MTLComputePipelineDescriptor new];
	pd.computeFunction = [l newFunctionWithName:@"st_call"];
	MTLLinkedFunctions* lf = [MTLLinkedFunctions linkedFunctions];
	lf.functions = @[ combo ];
	pd.linkedFunctions = lf;
	id<MTLComputePipelineState> p = [dev newComputePipelineStateWithDescriptor:pd options:MTLPipelineOptionNone
	                                                                reflection:nil error:&err];
	MC_NOTNIL(p, err);
	MTLVisibleFunctionTableDescriptor* vd = [MTLVisibleFunctionTableDescriptor visibleFunctionTableDescriptor];
	vd.functionCount = 1;
	id<MTLVisibleFunctionTable> t = [p newVisibleFunctionTableWithDescriptor:vd];
	MC_CHECK(t, @"no visible function table");
	id<MTLFunctionHandle> h = [p functionHandleWithFunction:combo];
	MC_CHECK(h, @"no function handle for combo");
	[t setFunction:h atIndex:0];
	NSString* e = vft_dispatch(dev, p, t, ^int(int i) { return (i + 7) * 7; });
	MC_CHECK(!e, @"%@", e);
	return MC_PASS;
}
