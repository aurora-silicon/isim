// x86Sim MetalCoverage: residency sets (MTLResidencySet, Metal 3.2). The simulator runtime's own client makes none (nil)
// and raises on useResidencySet: (tests/metal/native/mtl4.md); libsimshim provides them (on by default;
// X86SIM_METAL_RESIDENCY=0 turns them off). Each GPU test reaches its buffers only through GPU addresses in an argument buffer, so the
// set is what declares them.
#import "mtlcov.h"

static NSString* const SRC = MC_MSL
	"struct Args { device const uint* src; device uint* dst; };\n"
	"kernel void chase(constant Args& a [[buffer(0)]], uint i [[thread_position_in_grid]]) { a.dst[i] = a.src[i] * 3u + 1u; }\n";

enum { N = 256 };

// A set holding src and dst (committed), the argument buffer pointing at them, and the pipeline; nil set: Apple's client.
static id<MTLResidencySet> chase_setup(id<MTLDevice> dev, id<MTLBuffer> __strong* src, id<MTLBuffer> __strong* dst,
                                       id<MTLBuffer> __strong* args, id<MTLComputePipelineState> __strong* p, NSError** err) {
	*src = mc_buf(dev, N * 4), *dst = mc_buf(dev, N * 4), *args = mc_buf(dev, 16);
	for (uint32_t i = 0; i < N; i++) ((uint32_t*)(*src).contents)[i] = i * 2654435761u >> 4, ((uint32_t*)(*dst).contents)[i] = 0xdeadbeef;
	((uint64_t*)(*args).contents)[0] = (*src).gpuAddress;
	((uint64_t*)(*args).contents)[1] = (*dst).gpuAddress;
	*p = mc_cps(dev, SRC, @"chase", err);
	MTLResidencySetDescriptor* d = [MTLResidencySetDescriptor new];
	d.label = @"mtlcov";
	id<MTLResidencySet> s = [dev newResidencySetWithDescriptor:d error:err];
	[s addAllocation:*src];
	[s addAllocation:*dst];
	[s commit];
	return s;
}
static void chase_dispatch(id<MTLComputeCommandEncoder> ce, id<MTLComputePipelineState> p, id<MTLBuffer> args) {
	[ce setComputePipelineState:p];
	[ce setBuffer:args offset:0 atIndex:0];
	[ce dispatchThreads:MTLSizeMake(N, 1, 1) threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];
}
static NSUInteger chase_wrong(id<MTLBuffer> src, id<MTLBuffer> dst) {
	NSUInteger bad = 0;
	for (uint32_t i = 0; i < N; i++) bad += ((uint32_t*)dst.contents)[i] != ((uint32_t*)src.contents)[i] * 3u + 1u;
	return bad;
}

MC_TEST(residency, set_object, "MTLDevice newResidencySetWithDescriptor:error:;MTLResidencySet addAllocation:;"
        "MTLResidencySet addAllocations:count:;MTLResidencySet removeAllocation:;MTLResidencySet removeAllAllocations;"
        "MTLResidencySet containsAllocation:;MTLResidencySet allAllocations;MTLResidencySet allocationCount;"
        "MTLResidencySet commit;MTLResidencySet allocatedSize;MTLResidencySet requestResidency;MTLResidencySet endResidency;"
        "MTLResidencySet label;MTLResidencySet device") {
	MTLResidencySetDescriptor* d = [MTLResidencySetDescriptor new];
	d.label = @"mtlcov";
	d.initialCapacity = 4;
	NSError* err = nil;
	id<MTLResidencySet> s = [dev newResidencySetWithDescriptor:d error:&err];
	MC_CLIENT_CHECK(s != nil, @"newResidencySetWithDescriptor answered nil (%@)", err);
	MC_CHECK(s.device == dev && [s.label isEqualToString:@"mtlcov"], @"device %p label %@", s.device, s.label);
	id<MTLBuffer> a = mc_buf(dev, 4096), b = mc_buf(dev, 8192);
	id<MTLTexture> t = mc_tex(dev, MTLPixelFormatRGBA8Unorm, 16, 16, MTLTextureUsageShaderRead);
	[s addAllocation:a];
	id<MTLAllocation> two[2] = { b, t };
	[s addAllocations:two count:2];
	[s addAllocation:a];   // already there
	MC_CHECK(s.allocationCount == 3 && [s containsAllocation:t] && s.allAllocations.count == 3, @"count %lu", (unsigned long)s.allocationCount);
	MC_CHECK(s.allocatedSize == 0, @"allocatedSize %lu before commit", (unsigned long)s.allocatedSize);
	[s commit];
	[s requestResidency];
	MC_CHECK(s.allocatedSize >= 4096 + 8192 + 16 * 16 * 4, @"allocatedSize %lu", (unsigned long)s.allocatedSize);
	[s removeAllocation:a];
	MC_CHECK(s.allocationCount == 2 && ![s containsAllocation:a], @"count %lu after remove", (unsigned long)s.allocationCount);
	[s removeAllAllocations];
	[s commit];
	MC_CHECK(s.allocationCount == 0 && s.allocatedSize == 0, @"count %lu size %lu", (unsigned long)s.allocationCount, (unsigned long)s.allocatedSize);
	[s endResidency];
	return MC_PASS;
}

MC_TEST(residency, queue_set, "MTLCommandQueue addResidencySet:;MTLCommandQueue removeResidencySet:") {
	id<MTLBuffer> src, dst, args;
	id<MTLComputePipelineState> p;
	NSError* err = nil;
	id<MTLResidencySet> s = chase_setup(dev, &src, &dst, &args, &p, &err);
	MC_NOTNIL(p, err);
	MC_CLIENT_CHECK(s != nil, @"newResidencySetWithDescriptor answered nil");
	id<MTLCommandQueue> q = [dev newCommandQueue];
	[q addResidencySet:s];
	id<MTLCommandBuffer> cb = [q commandBuffer];
	id<MTLComputeCommandEncoder> ce = [cb computeCommandEncoder];
	chase_dispatch(ce, p, args);
	[ce endEncoding];
	NSString* e = mc_run(cb);
	[q removeResidencySet:s];
	MC_CHECK(!e, @"%@", e);
	NSUInteger bad = chase_wrong(src, dst);
	MC_CHECK(bad == 0, @"%lu of %d words wrong (dst[0] %#x)", (unsigned long)bad, N, ((uint32_t*)dst.contents)[0]);
	return MC_PASS;
}

MC_TEST(residency, command_buffer_set, "MTLCommandBuffer useResidencySet:") {
	id<MTLBuffer> src, dst, args;
	id<MTLComputePipelineState> p;
	NSError* err = nil;
	id<MTLResidencySet> s = chase_setup(dev, &src, &dst, &args, &p, &err);
	MC_NOTNIL(p, err);
	MC_CLIENT_CHECK(s != nil, @"newResidencySetWithDescriptor answered nil");
	id<MTLCommandBuffer> cb = [mc_queue(dev) commandBuffer];
	[cb useResidencySet:s];
	id<MTLComputeCommandEncoder> ce = [cb computeCommandEncoder];
	chase_dispatch(ce, p, args);
	[ce endEncoding];
	NSString* e = mc_run(cb);
	MC_CHECK(!e, @"%@", e);
	NSUInteger bad = chase_wrong(src, dst);
	MC_CHECK(bad == 0, @"%lu of %d words wrong (dst[0] %#x)", (unsigned long)bad, N, ((uint32_t*)dst.contents)[0]);
	return MC_PASS;
}

MC_TEST(residency, metal4, "MTLDevice supportsFamily:") {
	// libsimshim carries Metal 4 (simshim_mtl4.m, on by default; X86SIM_METAL4=0 turns it off): the device claims the
	// family and answers the MTL4 factory methods
	MC_CHECK([dev supportsFamily:(MTLGPUFamily)5002], @"supportsFamily(MTLGPUFamilyMetal4 = 5002) is NO");
	MC_CHECK([(id)dev respondsToSelector:@selector(newMTL4CommandQueue)], @"device does not answer newMTL4CommandQueue");
	MC_CHECK([(id)dev respondsToSelector:@selector(newCommandAllocator)], @"device does not answer newCommandAllocator");
	return MC_PASS;
}
