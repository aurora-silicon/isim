// x86Sim MetalCoverage: Metal 4 (MTL4) counter heaps and argument tables. The iOS 27.3 simulator runtime's Metal has
// no Metal 4; libsimshim provides it (host/simshim/compat/simshim_mtl4.m, tests/metal/native/mtl4.md; X86SIM_METAL4=0
// turns it off), so a device without it is Apple's client (CLIENT). MTL4 classes are looked up by name: libsimshim
// defines them, and the app still launches where nothing does.
#import "mtlcov.h"
#include <dlfcn.h>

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

// A commit that fails says so in Metal 4's own domain and codes (MTL4CommandQueueError, MTL4CommandQueue.h), not in those of
// an MTLCommandBuffer. What fails it: a copy out of a memoryless texture, which MTLResource.h disallows ("Blit operations").
MC_TEST(mtl4, feedback_error, "MTL4CommitFeedback error") {
	if (@available(iOS 26.0, *)) {
		MC_CLIENT_CHECK([(id)dev respondsToSelector:@selector(newMTL4CommandQueue)], @"the device has no Metal 4 (X86SIM_METAL4=0)");
		NSError* err = nil;
		MTLTextureDescriptor* d = [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:MTLPixelFormatRGBA8Unorm width:16 height:16 mipmapped:NO];
		d.storageMode = MTLStorageModeMemoryless;
		d.usage = MTLTextureUsageRenderTarget;
		id<MTLTexture> none = [dev newTextureWithDescriptor:d];
		id<MTLBuffer> b = mc_buf(dev, 1024);
		id<MTLResidencySet> s = [dev newResidencySetWithDescriptor:[MTLResidencySetDescriptor new] error:&err];
		MC_NOTNIL(s, err);
		[s addAllocation:b];
		[s commit];
		id<MTL4CommandQueue> q = [dev newMTL4CommandQueue];
		id<MTL4CommandAllocator> a = [dev newCommandAllocator];
		[q addResidencySet:s];
		for (int bad = 1; bad >= 0; bad--) { // and the queue goes on
			id<MTL4CommandBuffer> cb = [dev newCommandBuffer];
			[cb beginCommandBufferWithAllocator:a];
			id<MTL4ComputeCommandEncoder> ce = [cb computeCommandEncoder];
			if (bad)
				[ce copyFromTexture:none sourceSlice:0 sourceLevel:0 sourceOrigin:MTLOriginMake(0, 0, 0) sourceSize:MTLSizeMake(16, 16, 1)
				           toBuffer:b destinationOffset:0 destinationBytesPerRow:64 destinationBytesPerImage:1024];
			else
				[ce fillBuffer:b range:NSMakeRange(0, 1024) value:7];
			[ce endEncoding];
			[cb endCommandBuffer];
			MTL4CommitOptions* o = mc4_new(@"MTL4CommitOptions");
			dispatch_semaphore_t done = dispatch_semaphore_create(0);
			__block NSError* e = nil;
			[o addFeedbackHandler:^(id<MTL4CommitFeedback> f) { e = f.error; dispatch_semaphore_signal(done); }];
			id<MTL4CommandBuffer> cbs[1] = { cb };
			[q commit:cbs count:1 options:o];
			MC_CHECK(!dispatch_semaphore_wait(done, dispatch_time(DISPATCH_TIME_NOW, 5 * NSEC_PER_SEC)), @"no commit feedback within 5 s");
			if (bad) {
				MC_CHECK(e, @"it completed");
				[detail appendFormat:@"%@ %ld: %@", e.domain, (long)e.code, e.localizedDescription];
				// looked up as Metal 4's classes are: no simulator SDK's Metal lists it
				NSErrorDomain const* domain = (NSErrorDomain const*)dlsym(RTLD_DEFAULT, "MTL4CommandQueueErrorDomain");
				MC_CHECK(domain && [e.domain isEqual:*domain] && e.code >= MTL4CommandQueueErrorTimeout && e.code <= MTL4CommandQueueErrorInternal,
					@": not one of Metal 4's errors");
			} else {
				MC_CHECK(!e && ((uint8_t*)b.contents)[1023] == 7, @": the next commit: %@", e);
			}
		}
		return MC_PASS;
	}
	MC_SKIPF(@"iOS before 26");
}

static NSString* const FILLED = MC_MSL
	"vertex float4 filled(uint v [[vertex_id]]) { return float4((v & 1) ? 3.0 : -1.0, (v & 2) ? 3.0 : -1.0, 0.5, 1); }\n"
	"fragment float4 one() { return 1; }\n";

// A pass suspended in one command buffer and resumed in the next: Apple's way to encode one pass on several threads
// (MTL4RenderCommandEncoder.h). The first half draws 10 x 10 pixels at each of its offsets and the second one 4 x 4. Offset 8
// is the first half's alone and 16 the second one's: Apple promises their samples exactly. Offsets 0 and 24 are set in both
// halves, which Apple's page does not allow; an Apple M3 Max adds the two for the encoders of a parallel encoder, and so
// does this. At 24 the second half draws nothing. Every word holds 7 before: a pass that resets drops it, one that
// accumulates adds to it.
static MCStatus occlusion_resumed(id<MTLDevice> dev, NSMutableString* detail, MTLVisibilityResultType type) API_AVAILABLE(ios(26.0)) {
	MC_CLIENT_CHECK([(id)dev respondsToSelector:@selector(newMTL4CommandQueue)], @"the device has no Metal 4 (X86SIM_METAL4=0)");
	NSError* err = nil;
	id<MTLRenderPipelineState> p = mc_rps(dev, FILLED, @"filled", @"one", MTLPixelFormatRGBA8Unorm, &err);
	MC_NOTNIL(p, err);
	id<MTLTexture> rt = mc_tex(dev, MTLPixelFormatRGBA8Unorm, 16, 16, MTLTextureUsageRenderTarget);
	id<MTLBuffer> vis = mc_buf(dev, 32);
	uint64_t* v = vis.contents;
	v[0] = v[1] = v[2] = v[3] = 7;
	id<MTLResidencySet> s = [dev newResidencySetWithDescriptor:[MTLResidencySetDescriptor new] error:&err];
	MC_NOTNIL(s, err);
	[s addAllocation:rt];
	[s addAllocation:vis];
	[s commit];
	id<MTL4CommandQueue> q = [dev newMTL4CommandQueue];
	[q addResidencySet:s];
	id<MTL4CommandBuffer> cbs[2];
	id<MTL4CommandAllocator> a[2];
	for (int half = 0; half < 2; half++) {
		a[half] = [dev newCommandAllocator];
		cbs[half] = [dev newCommandBuffer];
		[cbs[half] beginCommandBufferWithAllocator:a[half]];
		MTL4RenderPassDescriptor* rp = mc4_new(@"MTL4RenderPassDescriptor");
		rp.colorAttachments[0].texture = rt;
		rp.colorAttachments[0].loadAction = MTLLoadActionClear;
		rp.colorAttachments[0].storeAction = MTLStoreActionStore;
		rp.visibilityResultBuffer = vis;
		rp.visibilityResultType = type;
		id<MTL4RenderCommandEncoder> re = [cbs[half] renderCommandEncoderWithDescriptor:rp
			options:half ? MTL4RenderEncoderOptionResuming : MTL4RenderEncoderOptionSuspending];
		[re setRenderPipelineState:p];
		NSUInteger side = half ? 4 : 10, at[3] = { 0, half ? 16 : 8, 24 };
		[re setScissorRect:(MTLScissorRect){ 0, 0, side, side }];
		for (int i = 0; i < 3; i++) {
			[re setVisibilityResultMode:MTLVisibilityResultModeCounting offset:at[i]];
			if (!half || i < 2) [re drawPrimitives:MTLPrimitiveTypeTriangle vertexStart:0 vertexCount:3];
		}
		[re endEncoding];
		[cbs[half] endCommandBuffer];
	}
	MTL4CommitOptions* o = mc4_new(@"MTL4CommitOptions");
	dispatch_semaphore_t done = dispatch_semaphore_create(0);
	__block NSError* e = nil;
	[o addFeedbackHandler:^(id<MTL4CommitFeedback> f) { e = f.error; dispatch_semaphore_signal(done); }];
	[q commit:cbs count:2 options:o];
	MC_CHECK(!dispatch_semaphore_wait(done, dispatch_time(DISPATCH_TIME_NOW, 10 * NSEC_PER_SEC)), @"no commit feedback within 10 s");
	MC_CHECK(!e, @"%@", e);
	const uint64_t had = type == MTLVisibilityResultTypeAccumulate ? 7 : 0;
	[detail appendFormat:@"first half %llu, second %llu, both %llu, both and nothing drawn %llu", v[1], v[2], v[0], v[3]];
	MC_CHECK(v[1] == had + 100 && v[2] == had + 16, @": the halves' own are not %llu and %llu", had + 100, had + 16);
	MC_CHECK(v[0] == had + 116 && v[3] == had + 100, @": those of both are not %llu and %llu", had + 116, had + 100);
	return MC_PASS;
}
MC_TEST(mtl4, occlusion_resumed, "MTL4CommandBuffer renderCommandEncoderWithDescriptor:options:;"
        "MTL4RenderPassDescriptor visibilityResultBuffer;MTL4RenderCommandEncoder setVisibilityResultMode:offset:") {
	if (@available(iOS 26.0, *)) return occlusion_resumed(dev, detail, MTLVisibilityResultTypeReset);
	MC_SKIPF(@"iOS before 26");
}
MC_TEST(mtl4, occlusion_resumed_accumulates, "MTL4CommandBuffer renderCommandEncoderWithDescriptor:options:;"
        "MTL4RenderPassDescriptor visibilityResultType") {
	if (@available(iOS 26.0, *)) return occlusion_resumed(dev, detail, MTLVisibilityResultTypeAccumulate);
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

static NSString* const WHOLE = MC_MSL
	"vertex float4 whole(uint v [[vertex_id]]) { return float4((v & 1) ? 3.0 : -1.0, (v & 2) ? 3.0 : -1.0, 0.5, 1); }\n"
	"fragment float4 white() { return 1; }\n";

// A pass of MTLVisibilityResultTypeAccumulate adds to what the buffer holds. libsimshim draws it as a Metal 3 pass, whose
// descriptor has no such property in iOS 27.3. The count is exact all the same: the 7 there were and the pass's 100.
MC_TEST(mtl4, visibility_accumulates, "MTL4RenderPassDescriptor visibilityResultType;"
        "MTL4RenderPassDescriptor visibilityResultBuffer;MTL4RenderCommandEncoder setVisibilityResultMode:offset:") {
	if (@available(iOS 26.0, *)) {
		MC_CLIENT_CHECK([(id)dev respondsToSelector:@selector(newArgumentTableWithDescriptor:error:)],
		                @"the device has no Metal 4 (X86SIM_METAL4=0)");
		NSError* err = nil;
		id<MTLRenderPipelineState> p = mc_rps(dev, WHOLE, @"whole", @"white", MTLPixelFormatRGBA8Unorm, &err);
		MC_NOTNIL(p, err);
		id<MTLTexture> rt = mc_tex(dev, MTLPixelFormatRGBA8Unorm, 16, 16, MTLTextureUsageRenderTarget);
		id<MTLBuffer> vis = mc_buf(dev, 16);
		uint64_t* v = vis.contents;
		v[0] = v[1] = 7;
		MTLResidencySetDescriptor* sd = [MTLResidencySetDescriptor new];
		id<MTLResidencySet> s = [dev newResidencySetWithDescriptor:sd error:&err];
		MC_NOTNIL(s, err);
		[s addAllocation:rt];
		[s addAllocation:vis];
		[s commit];
		id<MTL4CommandQueue> q = [dev newMTL4CommandQueue];
		id<MTL4CommandAllocator> a = [dev newCommandAllocator];
		id<MTL4CommandBuffer> cb = [dev newCommandBuffer];
		MC_CHECK(q && a && cb, @"queue %p allocator %p command buffer %p", q, a, cb);
		[q addResidencySet:s];
		[cb beginCommandBufferWithAllocator:a];
		for (NSUInteger i = 0; i < 2; i++) {  // offset 0: a pass that resets; offset 8: one that accumulates
			MTL4RenderPassDescriptor* rp = mc4_new(@"MTL4RenderPassDescriptor");
			rp.colorAttachments[0].texture = rt;
			rp.colorAttachments[0].loadAction = MTLLoadActionClear;
			rp.colorAttachments[0].storeAction = MTLStoreActionStore;
			rp.visibilityResultBuffer = vis;
			rp.visibilityResultType = i ? MTLVisibilityResultTypeAccumulate : MTLVisibilityResultTypeReset;
			id<MTL4RenderCommandEncoder> re = [cb renderCommandEncoderWithDescriptor:rp];
			[re setRenderPipelineState:p];
			[re setScissorRect:(MTLScissorRect){ 0, 0, 10, 10 }];
			[re setVisibilityResultMode:MTLVisibilityResultModeCounting offset:8 * i];
			[re drawPrimitives:MTLPrimitiveTypeTriangle vertexStart:0 vertexCount:3];
			[re endEncoding];
		}
		[cb endCommandBuffer];
		NSString* e = mc4_run(q, cb, NULL, NULL);
		[q removeResidencySet:s];
		MC_CHECK(!e, @"%@", e);
		[detail appendFormat:@"reset %llu accumulated %llu", v[0], v[1]];
		MC_CHECK(v[0] == 100 && v[1] == 107, @": want 100 and 107");
		return MC_PASS;
	}
	MC_SKIPF(@"iOS before 26");
}
