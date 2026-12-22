// x86Sim MetalCoverage: Metal 4 (MTL4) counter heaps and argument tables. The iOS 27.3 simulator runtime's Metal has
// no Metal 4; libsimshim provides it (host/simshim/compat/simshim_mtl4.m, tests/metal/native/mtl4.md; X86SIM_METAL4=0
// turns it off), so a device without it is Apple's client (CLIENT). MTL4 classes are looked up by name: libsimshim
// defines them, and the app still launches where nothing does.
#import "mtlcov.h"

static id mc4_new(NSString* cls) {
	Class c = NSClassFromString(cls);
	return c ? [c new] : nil;
}

// A timestamp heap of `n` entries (nil and *err when refused).
static id<MTL4CounterHeap> ts_heap(id<MTLDevice> dev, NSUInteger n, NSError** err) API_AVAILABLE(ios(26.0)) {
	MTL4CounterHeapDescriptor* d = mc4_new(@"MTL4CounterHeapDescriptor");
	d.type = MTL4CounterHeapTypeTimestamp;
	d.count = n;
	return d ? [dev newCounterHeapWithDescriptor:d error:err] : nil;
}

// Commit `cb` on `q` and wait (at most 10 s) for its feedback: nil when it completed, else what went wrong.
static NSString* mc4_run(id<MTL4CommandQueue> q, id<MTL4CommandBuffer> cb, CFTimeInterval* start, CFTimeInterval* end)
	API_AVAILABLE(ios(26.0)) {
	MTL4CommitOptions* o = mc4_new(@"MTL4CommitOptions");
	if (!o) return @"no MTL4CommitOptions class";
	dispatch_semaphore_t done = dispatch_semaphore_create(0);
	__block NSError* err = nil;
	__block CFTimeInterval s = 0, e = 0;
	[o addFeedbackHandler:^(id<MTL4CommitFeedback> f) {
		err = f.error, s = f.GPUStartTime, e = f.GPUEndTime;
		dispatch_semaphore_signal(done);
	}];
	id<MTL4CommandBuffer> cbs[1] = { cb };
	[q commit:cbs count:1 options:o];
	if (dispatch_semaphore_wait(done, dispatch_time(DISPATCH_TIME_NOW, 10 * NSEC_PER_SEC)))
		return @"no commit feedback within 10 s";
	if (start) *start = s;
	if (end) *end = e;
	return err ? [NSString stringWithFormat:@"commit feedback error: %@", err.localizedDescription] : nil;
}

MC_TEST(mtl4, counter_heap, "MTLDevice newCounterHeapWithDescriptor:error:;MTLDevice sizeOfCounterHeapEntry:;"
        "MTLDevice queryTimestampFrequency;MTL4CounterHeapDescriptor type;MTL4CounterHeapDescriptor count;"
        "MTL4CounterHeap count;MTL4CounterHeap type;MTL4CounterHeap label;MTL4CounterHeap resolveCounterRange:;"
        "MTL4CounterHeap invalidateCounterRange:") {
	if (@available(iOS 26.0, *)) {
		MC_CLIENT_CHECK([(id)dev respondsToSelector:@selector(newCounterHeapWithDescriptor:error:)],
		                @"the device has no Metal 4 (X86SIM_METAL4=0)");
		NSUInteger size = [dev sizeOfCounterHeapEntry:MTL4CounterHeapTypeTimestamp];
		MC_CHECK(size == sizeof(MTL4TimestampHeapEntry), @"sizeOfCounterHeapEntry(Timestamp) %lu", (unsigned long)size);
		uint64_t freq = [dev queryTimestampFrequency];
		MC_CHECK(freq > 0, @"queryTimestampFrequency 0");
		NSError* err = nil;
		id<MTL4CounterHeap> h = ts_heap(dev, 8, &err);
		MC_NOTNIL(h, err);
		h.label = @"mtlcov";
		MC_CHECK(h.count == 8 && h.type == MTL4CounterHeapTypeTimestamp && [h.label isEqualToString:@"mtlcov"],
		         @"count %lu type %ld label %@", (unsigned long)h.count, (long)h.type, h.label);
		[h invalidateCounterRange:NSMakeRange(0, 8)];
		NSData* r = [h resolveCounterRange:NSMakeRange(2, 4)];
		MC_CHECK(r.length == 4 * sizeof(MTL4TimestampHeapEntry), @"resolveCounterRange(2, 4): %lu bytes", (unsigned long)r.length);
		const uint64_t* v = r.bytes;
		MC_CHECK(!v[0] && !v[1] && !v[2] && !v[3], @"invalidated entries resolve as %#llx %#llx %#llx %#llx",
		         v[0], v[1], v[2], v[3]);
		return MC_PASS;
	}
	MC_SKIPF(@"iOS before 26");
}

static NSString* const LCG = MC_MSL
	"kernel void lcg(device uint* out [[buffer(0)]], uint i [[thread_position_in_grid]]) {\n"
	"  uint x = i;\n"
	"  for (uint k = 0u; k < 1024u; k++) x = x * 1664525u + 1013904223u;\n"
	"  out[i] = x;\n"
	"}\n";
enum { TN = 8192 };

static uint32_t lcg_of(uint32_t x) {
	for (int k = 0; k < 1024; k++) x = x * 1664525u + 1013904223u;
	return x;
}

MC_TEST(mtl4, timestamps, "MTL4CommandBuffer writeTimestampIntoHeap:atIndex:;"
        "MTL4ComputeCommandEncoder writeTimestampWithGranularity:intoHeap:atIndex:;"
        "MTL4RenderCommandEncoder writeTimestampWithGranularity:afterStage:intoHeap:atIndex:;"
        "MTL4CommandBuffer resolveCounterHeap:withRange:intoBuffer:waitFence:updateFence:;"
        "MTL4CommitOptions addFeedbackHandler:;MTL4CommitFeedback GPUStartTime;MTL4CommitFeedback GPUEndTime") {
	if (@available(iOS 26.0, *)) {
		MC_CLIENT_CHECK([(id)dev respondsToSelector:@selector(newCounterHeapWithDescriptor:error:)],
		                @"the device has no Metal 4 (X86SIM_METAL4=0)");
		NSError* err = nil;
		id<MTL4CounterHeap> h = ts_heap(dev, 8, &err);
		MC_NOTNIL(h, err);
		id<MTLComputePipelineState> p = mc_cps(dev, LCG, @"lcg", &err);
		MC_NOTNIL(p, err);
		MTL4ArgumentTableDescriptor* td = mc4_new(@"MTL4ArgumentTableDescriptor");
		td.maxBufferBindCount = 1;
		id<MTL4ArgumentTable> t = [dev newArgumentTableWithDescriptor:td error:&err];
		MC_NOTNIL(t, err);
		id<MTLBuffer> out = mc_buf(dev, TN * 4), dst = mc_buf(dev, 64);
		memset(dst.contents, 0xA5, 64);
		id<MTLTexture> rt = mc_tex(dev, MTLPixelFormatRGBA8Unorm, 16, 16, MTLTextureUsageRenderTarget);
		MTLResidencySetDescriptor* sd = [MTLResidencySetDescriptor new];
		id<MTLResidencySet> s = [dev newResidencySetWithDescriptor:sd error:&err];
		MC_NOTNIL(s, err);
		[s addAllocation:out];
		[s addAllocation:dst];
		[s addAllocation:rt];
		[s commit];
		id<MTL4CommandQueue> q = [dev newMTL4CommandQueue];
		id<MTL4CommandAllocator> a = [dev newCommandAllocator];
		id<MTL4CommandBuffer> cb = [dev newCommandBuffer];
		MC_CHECK(q && a && cb, @"queue %p allocator %p command buffer %p", q, a, cb);
		[q addResidencySet:s];

		[cb beginCommandBufferWithAllocator:a];
		[cb writeTimestampIntoHeap:h atIndex:0];
		id<MTL4ComputeCommandEncoder> ce = [cb computeCommandEncoder];
		[ce setComputePipelineState:p];
		[t setAddress:out.gpuAddress atIndex:0];
		[ce setArgumentTable:t];
		[ce dispatchThreads:MTLSizeMake(TN, 1, 1) threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];
		[ce writeTimestampWithGranularity:MTL4TimestampGranularityPrecise intoHeap:h atIndex:1];
		[ce dispatchThreads:MTLSizeMake(TN, 1, 1) threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];
		[ce endEncoding];
		MTL4RenderPassDescriptor* rp = mc4_new(@"MTL4RenderPassDescriptor");
		rp.colorAttachments[0].texture = rt;
		rp.colorAttachments[0].loadAction = MTLLoadActionClear;
		rp.colorAttachments[0].storeAction = MTLStoreActionStore;
		rp.colorAttachments[0].clearColor = MTLClearColorMake(0, 1, 0, 1);
		id<MTL4RenderCommandEncoder> re = [cb renderCommandEncoderWithDescriptor:rp];
		[re writeTimestampWithGranularity:MTL4TimestampGranularityRelaxed afterStage:MTLRenderStageFragment intoHeap:h atIndex:2];
		[re endEncoding];
		[cb writeTimestampIntoHeap:h atIndex:3];
		[cb resolveCounterHeap:h withRange:NSMakeRange(0, 4) intoBuffer:(MTL4BufferRange){ dst.gpuAddress + 16, 32 }
		             waitFence:nil updateFence:nil];
		[cb endCommandBuffer];
		CFTimeInterval start = 0, end = 0;
		NSString* e = mc4_run(q, cb, &start, &end);
		[q removeResidencySet:s];
		MC_CHECK(!e, @"%@", e);

		NSData* r = [h resolveCounterRange:NSMakeRange(0, 4)];
		MC_CHECK(r.length == 32, @"resolveCounterRange(0, 4): %lu bytes", (unsigned long)r.length);
		const uint64_t* ts = r.bytes;
		for (int i = 0; i < 4; i++) MC_CHECK(ts[i] != 0, @"timestamp %d is 0 (%llu %llu %llu %llu)", i, ts[0], ts[1], ts[2], ts[3]);
		for (int i = 1; i < 4; i++)
			MC_CHECK(ts[i] >= ts[i - 1], @"timestamp %d before %d (%llu %llu %llu %llu)", i, i - 1, ts[0], ts[1], ts[2], ts[3]);
		MC_CHECK(ts[3] > ts[0], @"all four timestamps are tick %llu", ts[0]);
		uint64_t freq = [dev queryTimestampFrequency];
		double span = (double)(ts[3] - ts[0]) / (double)freq, gpu = end - start;
		MC_CHECK(gpu > 0 && span <= gpu + 1e-5, @"timestamps span %.1f us at %llu Hz, the command buffer's GPU time %.1f us",
		         span * 1e6, freq, gpu * 1e6);
		const uint8_t* d = dst.contents;
		MC_CHECK(memcmp(d + 16, r.bytes, 32) == 0, @"resolveCounterHeap into the buffer differs from resolveCounterRange");
		for (int i = 0; i < 64; i++)
			if (i < 16 || i >= 48) MC_CHECK(d[i] == 0xA5, @"resolveCounterHeap wrote byte %d outside its range", i);
		NSUInteger bad = 0;
		for (uint32_t i = 0; i < TN; i++) bad += ((uint32_t*)out.contents)[i] != lcg_of(i);
		MC_CHECK(bad == 0, @"%lu of %d words of the dispatches wrong", (unsigned long)bad, TN);
		NSUInteger wrong = mc_count_wrong_rgba8(rt, 0xff00ff00u, 0);
		MC_CHECK(wrong == 0, @"%lu of 256 texels not the clear colour (%#x)", (unsigned long)wrong, mc_texel_rgba8(rt, 0, 0));
		return MC_PASS;
	}
	MC_SKIPF(@"iOS before 26");
}

MC_TEST(mtl4, table_texture, "MTL4ArgumentTable setTexture:atIndex:;MTLTexture gpuResourceID") {
	// A texture bound by its resource ID: the simulator's client answers 0 for gpuResourceID; libsimshim answers the
	// texture's uniqueIdentifier and the replay binds the texture it names
	if (@available(iOS 26.0, *)) {
		MC_CLIENT_CHECK([(id)dev respondsToSelector:@selector(newArgumentTableWithDescriptor:error:)],
		                @"the device has no Metal 4 (X86SIM_METAL4=0)");
		NSError* err = nil;
		id<MTLComputePipelineState> p = mc_cps(dev, MC_MSL
			"kernel void rd(texture2d<uint, access::read> t [[texture(0)]], device uint4* out [[buffer(0)]],\n"
			"               uint2 g [[thread_position_in_grid]]) { out[g.y * 4 + g.x] = t.read(g); }\n", @"rd", &err);
		MC_NOTNIL(p, err);
		id<MTLTexture> tex = mc_tex(dev, MTLPixelFormatRGBA8Uint, 4, 4, MTLTextureUsageShaderRead);
		uint8_t px[4 * 4 * 4];
		for (int i = 0; i < (int)sizeof px; i++) px[i] = (uint8_t)(i * 37 + 11);
		[tex replaceRegion:MTLRegionMake2D(0, 0, 4, 4) mipmapLevel:0 withBytes:px bytesPerRow:16];
		MC_CHECK(tex.gpuResourceID._impl != 0, @"gpuResourceID is 0");
		id<MTLBuffer> out = mc_buf(dev, 16 * 16);
		memset(out.contents, 0xA5, 16 * 16);
		MTL4ArgumentTableDescriptor* td = mc4_new(@"MTL4ArgumentTableDescriptor");
		td.maxBufferBindCount = 1;
		td.maxTextureBindCount = 1;
		id<MTL4ArgumentTable> t = [dev newArgumentTableWithDescriptor:td error:&err];
		MC_NOTNIL(t, err);
		MTLResidencySetDescriptor* sd = [MTLResidencySetDescriptor new];
		id<MTLResidencySet> s = [dev newResidencySetWithDescriptor:sd error:&err];
		MC_NOTNIL(s, err);
		[s addAllocation:tex];
		[s addAllocation:out];
		[s commit];
		id<MTL4CommandQueue> q = [dev newMTL4CommandQueue];
		id<MTL4CommandAllocator> a = [dev newCommandAllocator];
		id<MTL4CommandBuffer> cb = [dev newCommandBuffer];
		MC_CHECK(q && a && cb, @"queue %p allocator %p command buffer %p", q, a, cb);
		[q addResidencySet:s];
		[cb beginCommandBufferWithAllocator:a];
		id<MTL4ComputeCommandEncoder> ce = [cb computeCommandEncoder];
		[ce setComputePipelineState:p];
		[t setTexture:tex.gpuResourceID atIndex:0];
		[t setAddress:out.gpuAddress atIndex:0];
		[ce setArgumentTable:t];
		[ce dispatchThreads:MTLSizeMake(4, 4, 1) threadsPerThreadgroup:MTLSizeMake(4, 4, 1)];
		[ce endEncoding];
		[cb endCommandBuffer];
		NSString* e = mc4_run(q, cb, NULL, NULL);
		[q removeResidencySet:s];
		MC_CHECK(!e, @"%@", e);
		const uint32_t* o = out.contents;
		for (int i = 0; i < 16 * 4; i++)
			MC_CHECK(o[i] == px[i], @"texel %d channel %d: %u, want %u", i / 4, i % 4, o[i], px[i]);
		return MC_PASS;
	}
	MC_SKIPF(@"iOS before 26");
}
