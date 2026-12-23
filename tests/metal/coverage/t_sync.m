// x86Sim MetalCoverage: command buffer life cycle, handlers, errors, events, shared events, fences, queue barriers.
#import <objc/runtime.h>
#import "mtlcov.h"

static NSString* const SRC = MC_MSL
	"kernel void inc(device uint* x [[buffer(0)]], uint i [[thread_position_in_grid]]) { x[i] += 1; }\n"
	"kernel void spin(device uint* x [[buffer(0)]], uint i [[thread_position_in_grid]]) {\n"
	"  uint v = x[i]; for (uint k = 0; k < 200000; k++) v = v * 1664525u + 1013904223u; x[i] = v; }\n"
	"kernel void oob(device uint* x [[buffer(0)]], uint i [[thread_position_in_grid]]) { x[i * 1000000000u] = 1; }\n";

static void inc_dispatch(id<MTLCommandBuffer> cb, id<MTLComputePipelineState> p, id<MTLBuffer> b) {
	id<MTLComputeCommandEncoder> ce = [cb computeCommandEncoder];
	[ce setComputePipelineState:p]; [ce setBuffer:b offset:0 atIndex:0];
	[ce dispatchThreadgroups:MTLSizeMake(1, 1, 1) threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];
	[ce endEncoding];
}

MC_TEST(sync, handlers_and_status, "MTLCommandBuffer addScheduledHandler:;MTLCommandBuffer addCompletedHandler:;MTLCommandBuffer status;"
        "MTLCommandBuffer enqueue;MTLCommandBuffer waitUntilScheduled;MTLCommandBuffer GPUStartTime;MTLCommandBuffer GPUEndTime;"
        "MTLCommandBuffer kernelStartTime;MTLCommandBuffer kernelEndTime;MTLCommandBuffer label;MTLCommandBuffer commandQueue;"
        "MTLCommandBuffer retainedReferences;MTLCommandBuffer error") {
	NSError* err = nil;
	id<MTLComputePipelineState> p = mc_cps(dev, SRC, @"inc", &err);
	MC_NOTNIL(p, err);
	id<MTLBuffer> b = mc_buf(dev, 256);
	id<MTLCommandBuffer> cb = [mc_queue(dev) commandBuffer];
	cb.label = @"cb";
	MC_CHECK(cb.status == MTLCommandBufferStatusNotEnqueued && cb.commandQueue == mc_queue(dev) && cb.retainedReferences, @"fresh state");
	__block int order = 0, sched = 0, done = 0;
	[cb addScheduledHandler:^(id<MTLCommandBuffer> c) { (void)c; sched = ++order; }];
	[cb addCompletedHandler:^(id<MTLCommandBuffer> c) { (void)c; done = ++order; }];
	inc_dispatch(cb, p, b);
	[cb enqueue];
	MC_CHECK(cb.status == MTLCommandBufferStatusEnqueued, @"after enqueue %ld", (long)cb.status);
	[cb commit];
	[cb waitUntilScheduled];
	[cb waitUntilCompleted];
	for (int i = 0; i < 100 && !done; i++) usleep(10000);
	MC_CHECK(sched == 1 && done == 2, @"handlers: scheduled #%d completed #%d", sched, done);
	MC_CHECK(cb.status == MTLCommandBufferStatusCompleted && !cb.error, @"status %ld error %@", (long)cb.status, cb.error);
	MC_CHECK(cb.GPUEndTime >= cb.GPUStartTime && cb.GPUStartTime > 0, @"GPU times %f %f", cb.GPUStartTime, cb.GPUEndTime);
	MC_CHECK(((uint32_t*)b.contents)[63] == 1, @"work not done");
	return MC_PASS;
}

MC_TEST(sync, in_order_execution, "MTLCommandBuffer commit") {
	NSError* err = nil;
	id<MTLComputePipelineState> p = mc_cps(dev, SRC, @"inc", &err);
	MC_NOTNIL(p, err);
	id<MTLBuffer> b = mc_buf(dev, 256);
	id<MTLCommandBuffer> last = nil;
	for (int i = 0; i < 200; i++) { last = [mc_queue(dev) commandBuffer]; inc_dispatch(last, p, b); [last commit]; }
	[last waitUntilCompleted];
	MC_CHECK(((uint32_t*)b.contents)[0] == 200, @"%u of 200 increments (a lost write = out of order)", ((uint32_t*)b.contents)[0]);
	return MC_PASS;
}

// a kernel that faults: the command buffer reports an error, the queue keeps working
MC_TEST(sync, gpu_fault_reported, "MTLCommandBuffer error;MTLCommandBuffer status") {
	NSError* err = nil;
	id<MTLComputePipelineState> p = mc_cps(dev, SRC, @"oob", &err);
	MC_NOTNIL(p, err);
	id<MTLBuffer> b = mc_buf(dev, 256);
	id<MTLCommandBuffer> cb = [mc_queue(dev) commandBuffer];
	inc_dispatch(cb, p, b);
	[cb commit]; [cb waitUntilCompleted];
	[detail appendFormat:@"status %ld error %@ ", (long)cb.status, cb.error.localizedDescription];
	id<MTLComputePipelineState> pi = mc_cps(dev, SRC, @"inc", &err);
	id<MTLCommandBuffer> cb2 = [mc_queue(dev) commandBuffer];
	inc_dispatch(cb2, pi, b);
	NSString* e = mc_run(cb2);
	MC_CHECK(!e, @"the queue did not recover: %@", e);
	return MC_PASS;  // whether an out-of-bounds write is reported is the GPU's (Apple's often is not): informational
}

// MoltenVK's semaphore pattern on one queue: signal A=n; wait A>=n + work + signal R=m; wait R>=m + signal A=n (again).
// shared: the same with MTLSharedEvents, whose values a stall's diagnosis can read.
static MCStatus event_chain(id<MTLDevice> dev, NSMutableString* detail, BOOL shared) {
	NSError* err = nil;
	id<MTLComputePipelineState> p = mc_cps(dev, SRC, @"inc", &err);
	MC_NOTNIL(p, err);
	id<MTLBuffer> b = mc_buf(dev, 256);
	id<MTLEvent> A[3], R[2];
	for (int i = 0; i < 3; i++) A[i] = shared ? [dev newSharedEvent] : [dev newEvent];
	for (int i = 0; i < 2; i++) R[i] = shared ? [dev newSharedEvent] : [dev newEvent];
	uint64_t a[3] = { 0 }, r[2] = { 0 };
	NSMutableArray* subs = [NSMutableArray array];
	int frames = 600;
	for (int f = 0; f < frames; f++) {
		int ai = f % 3, ri = f % 2;
		uint64_t n = ++a[ai], m = ++r[ri];
		id<MTLCommandBuffer> c1 = [mc_queue(dev) commandBuffer]; [c1 encodeSignalEvent:A[ai] value:n]; [c1 commit];
		id<MTLCommandBuffer> c2 = [mc_queue(dev) commandBuffer]; [c2 encodeWaitForEvent:A[ai] value:n];
		inc_dispatch(c2, p, b); [c2 encodeSignalEvent:R[ri] value:m]; [c2 commit];
		id<MTLCommandBuffer> c3 = [mc_queue(dev) commandBuffer]; [c3 encodeWaitForEvent:R[ri] value:m];
		[c3 encodeSignalEvent:A[ai] value:n]; [c3 commit];
		[subs addObject:c2];
		if (subs.count > 2) {
			id<MTLCommandBuffer> old = subs[0];
			[subs removeObjectAtIndex:0];
			CFAbsoluteTime t0 = CFAbsoluteTimeGetCurrent();
			while (old.status < MTLCommandBufferStatusCompleted && CFAbsoluteTimeGetCurrent() - t0 < 5) usleep(500);
			if (old.status != MTLCommandBufferStatusCompleted) {
				// diagnosis: an unrelated commit on another queue makes the device's scheduler look again (a lost
				// wake-up then completes it); with shared events, reading every value makes the device observe what
				// the GPU reached (a signal that landed unobserved then completes it)
				id<MTLCommandBuffer> poke = [[dev newCommandQueue] commandBuffer];
				[poke commit]; [poke waitUntilCompleted];
				CFAbsoluteTime t1 = CFAbsoluteTimeGetCurrent();
				while (old.status < MTLCommandBufferStatusCompleted && CFAbsoluteTimeGetCurrent() - t1 < 2) usleep(500);
				NSString* poked = old.status == MTLCommandBufferStatusCompleted ? @"completed (a lost wake-up)" : @"still did not";
				NSMutableString* read = [NSMutableString string];
				if (shared && old.status != MTLCommandBufferStatusCompleted) {
					for (int i = 0; i < 3; i++) [read appendFormat:@"A%d=%llu/%llu ", i, ((id<MTLSharedEvent>)A[i]).signaledValue, a[i]];
					for (int i = 0; i < 2; i++) [read appendFormat:@"R%d=%llu/%llu ", i, ((id<MTLSharedEvent>)R[i]).signaledValue, r[i]];
					CFAbsoluteTime t2 = CFAbsoluteTimeGetCurrent();
					while (old.status < MTLCommandBufferStatusCompleted && CFAbsoluteTimeGetCurrent() - t2 < 2) usleep(500);
					[read appendFormat:@"; after reading the values it %@", old.status == MTLCommandBufferStatusCompleted ?
						@"completed (the GPU's signal had landed unobserved)" : @"still did not"];
				}
				MC_FAILF(@"frame %d: the submit of frame %d did not complete in 5 s (status %ld); after a commit on another queue it %@. %@",
					f, f - 2, (long)old.status, poked, read);
			}
		}
	}
	for (id<MTLCommandBuffer> c in subs) [c waitUntilCompleted];
	MC_CHECK(((uint32_t*)b.contents)[0] == (uint32_t)frames, @"%u of %d increments", ((uint32_t*)b.contents)[0], frames);
	return MC_PASS;
}
MC_TEST(sync, event_chain_moltenvk, "MTLDevice newEvent;MTLCommandBuffer encodeSignalEvent:value:;MTLCommandBuffer encodeWaitForEvent:value:") {
	return event_chain(dev, detail, NO);
}
MC_TEST(sync, event_chain_shared, "MTLDevice newSharedEvent;MTLCommandBuffer encodeSignalEvent:value:;MTLCommandBuffer encodeWaitForEvent:value:") {
	return event_chain(dev, detail, YES);
}

// wait first, signal later from another queue
MC_TEST(sync, event_cross_queue, "MTLCommandBuffer encodeWaitForEvent:value:;MTLCommandBuffer encodeSignalEvent:value:") {
	NSError* err = nil;
	id<MTLComputePipelineState> p = mc_cps(dev, SRC, @"inc", &err);
	MC_NOTNIL(p, err);
	id<MTLBuffer> b = mc_buf(dev, 256);
	id<MTLCommandQueue> q2 = [dev newCommandQueue];
	id<MTLEvent> e = [dev newEvent];
	id<MTLCommandBuffer> w = [mc_queue(dev) commandBuffer];
	[w encodeWaitForEvent:e value:1];
	inc_dispatch(w, p, b);
	[w commit];
	usleep(100000);
	MC_CHECK(w.status < MTLCommandBufferStatusCompleted, @"ran before its event was signalled");
	id<MTLCommandBuffer> s = [q2 commandBuffer];
	inc_dispatch(s, p, b);
	[s encodeSignalEvent:e value:1];
	[s commit];
	NSString* er = nil;
	[w waitUntilCompleted];
	if (w.status != MTLCommandBufferStatusCompleted) er = [NSString stringWithFormat:@"status %ld", (long)w.status];
	MC_CHECK(!er, @"%@", er);
	MC_CHECK(((uint32_t*)b.contents)[0] == 2, @"%u increments", ((uint32_t*)b.contents)[0]);
	return MC_PASS;
}

MC_TEST(sync, shared_event_cpu, "MTLDevice newSharedEvent;MTLSharedEvent signaledValue;MTLSharedEvent setSignaledValue:;"
        "MTLSharedEvent notifyListener:atValue:block:;MTLSharedEvent waitUntilSignaledValue:timeoutMS:;MTLSharedEvent newSharedEventHandle") {
	NSError* err = nil;
	id<MTLComputePipelineState> p = mc_cps(dev, SRC, @"inc", &err);
	MC_NOTNIL(p, err);
	id<MTLBuffer> b = mc_buf(dev, 256);
	id<MTLSharedEvent> e = [dev newSharedEvent];
	MTLSharedEventListener* l = [[MTLSharedEventListener alloc] initWithDispatchQueue:dispatch_queue_create("l", 0)];
	__block uint64_t heard = 0;
	[e notifyListener:l atValue:3 block:^(id<MTLSharedEvent> ev, uint64_t v) { (void)ev; heard = v; }];
	id<MTLCommandBuffer> cb = [mc_queue(dev) commandBuffer];
	[cb encodeWaitForEvent:e value:2];        // released by the CPU
	inc_dispatch(cb, p, b);
	[cb encodeSignalEvent:e value:3];         // then the GPU
	[cb commit];
	usleep(50000);
	MC_CHECK(cb.status < MTLCommandBufferStatusCompleted, @"ran before the CPU set the value");
	e.signaledValue = 2;
	MC_CHECK([e waitUntilSignaledValue:3 timeoutMS:5000], @"value %llu: the GPU signal never landed", e.signaledValue);
	for (int i = 0; i < 200 && heard != 3; i++) usleep(10000);
	MC_CHECK(heard == 3, @"listener heard %llu", heard);
	MC_CHECK([e newSharedEventHandle] != nil, @"no shared handle");
	return MC_PASS;
}

// a listener answers the command buffer that signalled it: signal A=1, wait B>=1 (the listener sets it), signal A=2
MC_TEST(sync, listener_in_command_buffer, "MTLSharedEvent notifyListener:atValue:block:") {
	NSError* err = nil;
	id<MTLComputePipelineState> p = mc_cps(dev, SRC, @"inc", &err);
	MC_NOTNIL(p, err);
	id<MTLBuffer> b = mc_buf(dev, 256);
	id<MTLSharedEvent> a = [dev newSharedEvent], r = [dev newSharedEvent];
	MTLSharedEventListener* l = [[MTLSharedEventListener alloc] initWithDispatchQueue:dispatch_queue_create("l", 0)];
	double took = 0;
	int rounds = 50;
	for (int i = 0; i < rounds; i++) {
		uint64_t n = 2 * i + 1;
		__block uint64_t heard = 0;
		__block uint32_t seen = 0;
		[a notifyListener:l atValue:n block:^(id<MTLSharedEvent> ev, uint64_t v) {
			(void)ev; heard = v; seen = ((uint32_t*)b.contents)[0]; r.signaledValue = n;
		}];
		id<MTLCommandBuffer> cb = [mc_queue(dev) commandBuffer];
		inc_dispatch(cb, p, b);
		[cb encodeSignalEvent:a value:n];
		[cb encodeWaitForEvent:r value:n];
		inc_dispatch(cb, p, b);
		[cb encodeSignalEvent:a value:n + 1];
		CFAbsoluteTime t0 = CFAbsoluteTimeGetCurrent();
		[cb commit];
		while (cb.status < MTLCommandBufferStatusCompleted && CFAbsoluteTimeGetCurrent() - t0 < 5) usleep(200);
		BOOL hung = cb.status < MTLCommandBufferStatusCompleted;
		if (hung) r.signaledValue = n;   // let it go
		[cb waitUntilCompleted];
		MC_CHECK(!hung, @"round %d: hangs: the listener of the signal in the middle was not called in 5 s (heard %llu)", i, heard);
		MC_CHECK(heard == n && seen == (uint32_t)n, @"round %d: heard %llu, saw %u increments, not %llu", i, heard, seen, n);
		took += CFAbsoluteTimeGetCurrent() - t0;
	}
	MC_CHECK(((uint32_t*)b.contents)[0] == 2 * (uint32_t)rounds, @"%u increments", ((uint32_t*)b.contents)[0]);
	[detail appendFormat:@"%.2f ms a round", took / rounds * 1e3];
	return MC_PASS;
}

// many threads and listeners on one event, each for a value of its own; a signal that jumps past most of them
MC_TEST(sync, event_many_waiters, "MTLSharedEvent waitUntilSignaledValue:timeoutMS:;MTLSharedEvent notifyListener:atValue:block:") {
	id<MTLSharedEvent> e = [dev newSharedEvent];
	MTLSharedEventListener* l = [[MTLSharedEventListener alloc] initWithDispatchQueue:dispatch_queue_create("l", 0)];
	enum { N = 12 };
	__block _Atomic int early = 0, met = 0, heard = 0, wrong = 0;
	__block _Atomic uint64_t top = 0;
	dispatch_group_t g = dispatch_group_create();
	for (int i = 1; i <= N; i++) {
		uint64_t want = i * 10;
		[e notifyListener:l atValue:want block:^(id<MTLSharedEvent> ev, uint64_t v) {
			if (top < want) early++;
			if (v != want || ev.signaledValue < want) wrong++;
			heard++;
		}];
		dispatch_group_enter(g);
		[NSThread detachNewThreadWithBlock:^{
			if ([e waitUntilSignaledValue:want timeoutMS:20000]) met++;
			if (top < want) early++;
			dispatch_group_leave(g);
		}];
	}
	usleep(100000);
	MC_CHECK(met == 0 && heard == 0, @"%d threads and %d listeners before any signal", met, heard);
	top = 85;   // 1..8 of them at once
	id<MTLCommandBuffer> cb = [mc_queue(dev) commandBuffer];
	[cb encodeSignalEvent:e value:85];
	[cb commit];
	for (int i = 0; i < 1000 && (met < 8 || heard < 8); i++) usleep(5000);
	usleep(50000);
	MC_CHECK(met == 8 && heard == 8, @"%d threads and %d listeners of 8 at 85", met, heard);
	top = 1000;
	e.signaledValue = 1000;
	MC_CHECK(dispatch_group_wait(g, dispatch_time(DISPATCH_TIME_NOW, 10 * NSEC_PER_SEC)) == 0, @"%d of %d threads", met, N);
	for (int i = 0; i < 1000 && heard < N; i++) usleep(5000);
	MC_CHECK(met == N && heard == N && !early && !wrong, @"%d threads, %d listeners of %d, %d early, %d wrong", met, heard, N, early, wrong);
	return MC_PASS;
}

// waits that time out, some as their value comes; the next ones are not disturbed by an old answer
MC_TEST(sync, event_wait_timeouts, "MTLSharedEvent waitUntilSignaledValue:timeoutMS:") {
	id<MTLSharedEvent> e = [dev newSharedEvent];
	CFAbsoluteTime t0 = CFAbsoluteTimeGetCurrent();
	MC_CHECK(![e waitUntilSignaledValue:1 timeoutMS:0], @"a poll of a value that is not there");
	MC_CHECK(![e waitUntilSignaledValue:1 timeoutMS:200], @"a wait for a value that is not there");
	double took = CFAbsoluteTimeGetCurrent() - t0;
	MC_CHECK(took > .19 && took < 5, @"a timeout of 200 ms took %.0f ms", took * 1e3);
	int met = 0;
	dispatch_queue_t q = dispatch_queue_create("set", 0);
	for (uint64_t n = 1; n <= 200; n++) {
		dispatch_async(q, ^{ usleep(n * 137 % 4000); e.signaledValue = n; });
		if ([e waitUntilSignaledValue:n timeoutMS:2]) { met++; MC_CHECK(e.signaledValue >= n, @"%llu met at %llu", n, e.signaledValue); }
		dispatch_sync(q, ^{});
		MC_CHECK([e waitUntilSignaledValue:n timeoutMS:5000], @"value %llu, which was set", n);
		MC_CHECK(![e waitUntilSignaledValue:n + 1 timeoutMS:1], @"value %llu, which was not", n + 1);
	}
	[detail appendFormat:@"%d of 200 before their timeout", met];
	return MC_PASS;
}

// an event let go while listeners wait for it: they are not called, and nothing breaks; a thread that waits keeps it
MC_TEST(sync, event_released_while_waited, "MTLSharedEvent notifyListener:atValue:block:") {
	__block _Atomic int heard = 0;
	MTLSharedEventListener* l = [[MTLSharedEventListener alloc] initWithDispatchQueue:dispatch_queue_create("l", 0)];
	for (int i = 0; i < 100; i++) {
		@autoreleasepool {
			id<MTLSharedEvent> e = [dev newSharedEvent];
			[e notifyListener:l atValue:5 block:^(id<MTLSharedEvent> ev, uint64_t v) { (void)ev; (void)v; heard++; }];
			id<MTLCommandBuffer> cb = [mc_queue(dev) commandBuffer];
			[cb encodeSignalEvent:e value:i % 4 == 3 ? 5 : 4];   // one in four comes as the event goes
			[cb commit];
		}
	}
	id<MTLSharedEvent> e = [dev newSharedEvent];
	id<MTLCommandBuffer> cb = [mc_queue(dev) commandBuffer];
	[cb encodeSignalEvent:e value:1];
	[cb commit];
	MC_CHECK([e waitUntilSignaledValue:1 timeoutMS:10000], @"the events after them");
	usleep(100000);
	MC_CHECK(heard <= 25, @"%d listeners heard, 25 values came", heard);
	[detail appendFormat:@"%d of 25 heard", heard];
	return MC_PASS;
}

// a handle that outlives its event names that event still (Metal's), or none: never one that nobody else signals
MC_TEST(sync, event_handle_outlives_event, "MTLDevice newSharedEventWithHandle:;MTLSharedEvent newSharedEventHandle") {
	MTLSharedEventHandle* h;
	@autoreleasepool {
		id<MTLSharedEvent> e = [dev newSharedEvent];
		h = [e newSharedEventHandle];
		id<MTLSharedEvent> same = [dev newSharedEventWithHandle:h];
		MC_CHECK(h && same, @"no event for the handle of a live one");
		same.signaledValue = 3;
		MC_CHECK([e waitUntilSignaledValue:3 timeoutMS:5000], @"the handle of a live event is another event");
	}
	usleep(200000);
	id<MTLSharedEvent> x = [dev newSharedEventWithHandle:h], y = [dev newSharedEventWithHandle:h];
	if (!x || !y) { [detail appendString:@"none"]; return MC_PASS; }
	id<MTLCommandBuffer> cb = [mc_queue(dev) commandBuffer];
	[cb encodeWaitForEvent:x value:9];
	[cb commit];
	y.signaledValue = 9;
	for (int i = 0; i < 300 && cb.status < MTLCommandBufferStatusCompleted; i++) usleep(10000);
	BOOL hung = cb.status < MTLCommandBufferStatusCompleted;
	if (hung) x.signaledValue = 9;
	[cb waitUntilCompleted];
	MC_CHECK(!hung, @"a wait on it hangs: two events of one handle are not the same");
	[detail appendFormat:@"an event, status %ld", (long)cb.status];
	return MC_PASS;
}

// Metal's private wait with a limit: it gives up with an error, and the queue goes on
@protocol MCTimedWait
- (void)encodeWaitForEvent:(id<MTLEvent>)e value:(uint64_t)v timeout:(uint32_t)t;
@end
MC_TEST(sync, event_wait_gives_up, "MTLCommandBuffer encodeWaitForEvent:value:") {
	id<MTLSharedEvent> e = [dev newSharedEvent];
	id<MTLCommandBuffer> cb = [mc_queue(dev) commandBuffer];
	SEL sel = @selector(encodeWaitForEvent:value:timeout:);
	Method m = class_getInstanceMethod(object_getClass(cb), sel);
	[detail appendFormat:@"%s %s; ", object_getClassName(cb), m ? method_getTypeEncoding(m) : "has none"];
	if (!m) return MC_PASS;
	[(id<MCTimedWait>)cb encodeWaitForEvent:e value:1 timeout:300];
	[cb encodeSignalEvent:e value:1];
	CFAbsoluteTime t0 = CFAbsoluteTimeGetCurrent();
	[cb commit];
	while (cb.status < MTLCommandBufferStatusCompleted && CFAbsoluteTimeGetCurrent() - t0 < 8) usleep(1000);
	double took = CFAbsoluteTimeGetCurrent() - t0;
	BOOL hung = cb.status < MTLCommandBufferStatusCompleted;
	if (hung) e.signaledValue = 1;
	[cb waitUntilCompleted];
	MC_CHECK(!hung, @"a wait with a limit of 300 still waits after 8 s");
	MC_CHECK(cb.status == MTLCommandBufferStatusError && cb.error.code == MTLCommandBufferErrorTimeout, @"status %ld, %@", (long)cb.status, cb.error);
	MC_CHECK(took > .29, @"gave up after %.0f ms", took * 1e3);
	id<MTLCommandBuffer> next = [mc_queue(dev) commandBuffer];
	[next encodeSignalEvent:e value:2];
	[next commit];
	MC_CHECK([e waitUntilSignaledValue:2 timeoutMS:5000], @"the queue does not go on");
	[detail appendFormat:@"%.0f ms", took * 1e3];
	return MC_PASS;
}

// an event that is not known (nil): a command buffer that signals it still runs, one that waits for it fails and does
// not hang, and the queue goes on after both
MC_TEST(sync, event_unknown, "MTLCommandBuffer encodeSignalEvent:value:;MTLCommandBuffer encodeWaitForEvent:value:") {
	NSError* err = nil;
	id<MTLComputePipelineState> p = mc_cps(dev, SRC, @"inc", &err);
	MC_NOTNIL(p, err);
	id<MTLCommandQueue> q = [dev newCommandQueue];
	id<MTLBuffer> b = mc_buf(dev, 256);
	id<MTLEvent> none = nil;
	MTLCommandBufferStatus st[3];
	NSError* e[3];
	for (int i = 0; i < 3; i++) { // signal nil, wait for nil, plain
		id<MTLCommandBuffer> cb = [q commandBuffer];
		if (i == 1) [cb encodeWaitForEvent:none value:1];
		inc_dispatch(cb, p, b);
		if (i == 0) [cb encodeSignalEvent:none value:1];
		[cb commit];
		CFAbsoluteTime t0 = CFAbsoluteTimeGetCurrent();
		while (cb.status < MTLCommandBufferStatusCompleted && CFAbsoluteTimeGetCurrent() - t0 < 10) usleep(1000);
		st[i] = cb.status, e[i] = cb.error;
		MC_CHECK(st[i] >= MTLCommandBufferStatusCompleted, @"command buffer %d (0 signals nil, 1 waits for nil) still runs after 10 s", i);
		uint32_t want = i == 2 ? 2 : 1; // the failed one's work does not run
		for (int k = 0; k < 64; k++) MC_CHECK(((uint32_t*)b.contents)[k] == want, @"after command buffer %d: [%d] is %u, not %u", i, k, ((uint32_t*)b.contents)[k], want);
	}
	MC_CHECK(st[0] == MTLCommandBufferStatusCompleted && !e[0], @"signalling nil: status %ld, %@", (long)st[0], e[0]);
	MC_CHECK(st[1] == MTLCommandBufferStatusError, @"waiting for nil: status %ld", (long)st[1]);
	MC_CHECK(st[2] == MTLCommandBufferStatusCompleted && !e[2], @"the queue after them: status %ld, %@", (long)st[2], e[2]);
	[detail appendFormat:@"waiting for nil: %@", e[1].localizedDescription];
	return MC_PASS;
}

// ---- What a failed command buffer says: Metal's code, times, and with errorOptions which encoder it was ----

static void fill_as(id<MTLCommandBuffer> cb, id<MTLBuffer> b, uint8_t v, NSString* label, NSString* post) {
	id<MTLBlitCommandEncoder> be = [cb blitCommandEncoder];
	be.label = label;
	if (post) [be insertDebugSignpost:post];
	[be fillBuffer:b range:NSMakeRange(0, b.length) value:v];
	[be endEncoding];
}
static const char* state_name(MTLCommandEncoderErrorState s) {
	static const char* const n[] = { "unknown", "completed", "affected", "pending", "faulted" };
	return s >= 0 && s <= 4 ? n[s] : "?";
}
// `cb` ended with `code`, has positive times in order, and names its three encoders "first", "second" and "third", of which
// the second is at fault. The first and the third filled `a` and `c` with 1: one said to have completed did it, and one said
// to be pending (not begun) did not.
static NSString* second_failed(id<MTLCommandBuffer> cb, MTLCommandBufferError code, id<MTLBuffer> a, id<MTLBuffer> c, NSMutableString* detail) {
	NSError* e = cb.error;
	[detail appendFormat:@"%@", e.localizedDescription];
	if (cb.status != MTLCommandBufferStatusError || ![e.domain isEqual:MTLCommandBufferErrorDomain] || e.code != (NSInteger)code)
		return [NSString stringWithFormat:@"status %ld, %@ %ld, not %lu", (long)cb.status, e.domain, (long)e.code, (unsigned long)code];
	if (!(cb.GPUStartTime > 0 && cb.GPUEndTime >= cb.GPUStartTime)) return [NSString stringWithFormat:@"times %f %f", cb.GPUStartTime, cb.GPUEndTime];
	NSArray<id<MTLCommandBufferEncoderInfo>>* infos = e.userInfo[MTLCommandBufferEncoderInfoErrorKey];
	NSArray* names = @[ @"first", @"second", @"third" ];
	if (infos.count != 3) return [NSString stringWithFormat:@"%lu encoder infos, not 3: %@", (unsigned long)infos.count, infos];
	for (NSUInteger i = 0; i < 3; i++) {
		[detail appendFormat:@"; %@ %s", infos[i].label, state_name(infos[i].errorState)];
		if (![infos[i].label isEqual:names[i]]) return [NSString stringWithFormat:@"encoder %lu is \"%@\"", (unsigned long)i, infos[i].label];
	}
	if (infos[1].errorState != MTLCommandEncoderErrorStateFaulted) return @"the second encoder is not the one at fault";
	if (![infos[0].debugSignposts isEqual:@[ @"mark" ]]) return [NSString stringWithFormat:@"the first encoder's signposts are %@", infos[0].debugSignposts];
	for (int i = 0; i < 2; i++) {
		MTLCommandEncoderErrorState s = infos[i * 2].errorState;
		uint8_t v = *(uint8_t*)(i ? c : a).contents;
		if (s == MTLCommandEncoderErrorStateFaulted || s == MTLCommandEncoderErrorStateUnknown || (s == MTLCommandEncoderErrorStateCompleted && v != 1) ||
		    (s == MTLCommandEncoderErrorStatePending && v != 0))
			return [NSString stringWithFormat:@"%@ is %s, and its buffer holds %d", names[i * 2], state_name(s), v];
	}
	return nil;
}
static id<MTLCommandBuffer> followed(id<MTLCommandQueue> q) {
	MTLCommandBufferDescriptor* cd = [MTLCommandBufferDescriptor new];
	cd.errorOptions = MTLCommandBufferErrorOptionEncoderExecutionStatus;
	return [q commandBufferWithDescriptor:cd];
}

// A blit of a memoryless texture ends the command buffer with InvalidResource (an Apple M3 Max: metal2vulkan's recordings
// command-buffer-error-work and command-buffer-error-times), and the queue goes on.
MC_TEST(sync, error_invalid_resource, "MTLCommandBufferDescriptor errorOptions;MTLCommandBuffer errorOptions;MTLCommandBuffer error;"
        "MTLCommandBufferEncoderInfo label;MTLCommandBufferEncoderInfo debugSignposts;MTLCommandBufferEncoderInfo errorState") {
	id<MTLCommandQueue> q = [dev newCommandQueue];
	id<MTLBuffer> a = mc_buf(dev, 64), b = mc_buf(dev, 16 * 16 * 4), c = mc_buf(dev, 64);
	MTLTextureDescriptor* d = [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:MTLPixelFormatRGBA8Unorm width:16 height:16 mipmapped:NO];
	d.storageMode = MTLStorageModeMemoryless;
	d.usage = MTLTextureUsageRenderTarget;
	id<MTLTexture> t = [dev newTextureWithDescriptor:d];
	MC_NOTNIL(t, nil);
	id<MTLCommandBuffer> cb = followed(q), plain = [q commandBuffer];
	MC_CHECK(cb.errorOptions == MTLCommandBufferErrorOptionEncoderExecutionStatus && plain.errorOptions == MTLCommandBufferErrorOptionNone,
		@"%lu %lu", (unsigned long)cb.errorOptions, (unsigned long)plain.errorOptions);
	for (int i = 0; i < 2; i++) {
		id<MTLCommandBuffer> x = i ? plain : cb;
		fill_as(x, a, 1, @"first", @"mark");
		id<MTLBlitCommandEncoder> be = [x blitCommandEncoder];
		be.label = @"second";
		[be copyFromTexture:t sourceSlice:0 sourceLevel:0 sourceOrigin:MTLOriginMake(0, 0, 0) sourceSize:MTLSizeMake(16, 16, 1)
		           toBuffer:b destinationOffset:0 destinationBytesPerRow:64 destinationBytesPerImage:1024];
		[be endEncoding];
		fill_as(x, c, 1, @"third", nil);
		[x commit];
		[x waitUntilCompleted];
	}
	NSString* e = second_failed(cb, MTLCommandBufferErrorInvalidResource, a, c, detail);
	MC_CHECK(!e, @": %@", e);
	MC_CHECK(plain.error.code == MTLCommandBufferErrorInvalidResource && !plain.error.userInfo[MTLCommandBufferEncoderInfoErrorKey],
		@": with no errorOptions: %@", plain.error);
	id<MTLCommandBuffer> next = [q commandBuffer];
	fill_as(next, a, 7, nil, nil);
	e = mc_run(next);
	MC_CHECK(!e && *(uint8_t*)a.contents == 7, @": the next command buffer: %@", e);
	return MC_PASS;
}

// A draw with no pipeline, in a render encoder and in the second one of a parallel render encoder, which is one encoder. What
// a device does with such a draw is not known here: the test is that the right encoder is named.
MC_TEST(sync, error_names_encoder, "MTLCommandBufferEncoderInfo errorState;MTLCommandBuffer error") {
	MTLRenderPassDescriptor* rp = [MTLRenderPassDescriptor renderPassDescriptor];
	rp.colorAttachments[0].texture = mc_tex(dev, MTLPixelFormatRGBA8Unorm, 16, 16, MTLTextureUsageRenderTarget);
	rp.colorAttachments[0].loadAction = MTLLoadActionClear;
	rp.colorAttachments[0].storeAction = MTLStoreActionStore;
	id<MTLRenderPipelineState> none = nil;
	for (int parallel = 0; parallel < 2; parallel++) {
		id<MTLBuffer> a = mc_buf(dev, 64), c = mc_buf(dev, 64);
		id<MTLCommandBuffer> cb = followed(mc_queue(dev));
		fill_as(cb, a, 1, @"first", @"mark");
		id<MTLParallelRenderCommandEncoder> pe = parallel ? [cb parallelRenderCommandEncoderWithDescriptor:rp] : nil;
		pe.label = @"second";
		if (pe) [[pe renderCommandEncoder] endEncoding];
		id<MTLRenderCommandEncoder> re = pe ? [pe renderCommandEncoder] : [cb renderCommandEncoderWithDescriptor:rp];
		re.label = pe ? @"part" : @"second";
		[re setRenderPipelineState:none];
		[re drawPrimitives:MTLPrimitiveTypeTriangle vertexStart:0 vertexCount:3];
		[re endEncoding];
		[pe endEncoding];
		fill_as(cb, c, 1, @"third", nil);
		[cb commit];
		[cb waitUntilCompleted];
		[detail appendString:parallel ? @"; parallel: " : @""];
		NSString* e = second_failed(cb, MTLCommandBufferErrorInternal, a, c, detail);
		MC_CHECK(!e, @": %@", e);
	}
	return MC_PASS;
}

// how long after a GPU signal the waiting thread goes on (reported, not judged)
MC_TEST(sync, event_wait_latency, "MTLSharedEvent waitUntilSignaledValue:timeoutMS:") {
	id<MTLSharedEvent> e = [dev newSharedEvent];
	enum { N = 200 };
	double t[N];
	for (int i = 0; i < N; i++) {
		id<MTLCommandBuffer> cb = [mc_queue(dev) commandBuffer];
		[cb encodeSignalEvent:e value:i + 1];
		CFAbsoluteTime t0 = CFAbsoluteTimeGetCurrent();
		[cb commit];
		MC_CHECK([e waitUntilSignaledValue:i + 1 timeoutMS:10000], @"signal %d", i + 1);
		t[i] = (CFAbsoluteTimeGetCurrent() - t0) * 1e3;
	}
	qsort_b(t, N, sizeof(double), ^(const void* x, const void* y) { double d = *(double*)x - *(double*)y; return d < 0 ? -1 : d > 0; });
	[detail appendFormat:@"commit to the wait's end, ms: p50 %.2f p95 %.2f", t[N / 2], t[N * 95 / 100]];
	return MC_PASS;
}

MC_TEST(sync, fences_between_encoders, "MTLDevice newFence;MTLComputeCommandEncoder updateFence:;MTLComputeCommandEncoder waitForFence:;"
        "MTLRenderCommandEncoder updateFence:afterStages:;MTLRenderCommandEncoder waitForFence:beforeStages:") {
	NSError* err = nil;
	id<MTLComputePipelineState> p = mc_cps(dev, SRC, @"spin", &err), pi = mc_cps(dev, SRC, @"inc", &err);
	MC_NOTNIL(p, err);
	// untracked buffer: only the fence orders the second encoder after the first
	id<MTLBuffer> b = [dev newBufferWithLength:256 options:MTLResourceStorageModeShared | MTLResourceHazardTrackingModeUntracked];
	memset(b.contents, 0, 256);
	id<MTLFence> f = [dev newFence];
	id<MTLCommandBuffer> cb = [mc_queue(dev) commandBuffer];
	id<MTLComputeCommandEncoder> c1 = [cb computeCommandEncoder];
	[c1 setComputePipelineState:p]; [c1 setBuffer:b offset:0 atIndex:0];
	[c1 dispatchThreadgroups:MTLSizeMake(1, 1, 1) threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];
	[c1 updateFence:f];
	[c1 endEncoding];
	id<MTLComputeCommandEncoder> c2 = [cb computeCommandEncoder];
	[c2 waitForFence:f];
	[c2 setComputePipelineState:pi]; [c2 setBuffer:b offset:0 atIndex:0];
	[c2 dispatchThreadgroups:MTLSizeMake(1, 1, 1) threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];
	[c2 endEncoding];
	NSString* e = mc_run(cb);
	MC_CHECK(!e, @"%@", e);
	uint32_t v = 0;
	for (uint32_t k = 0; k < 200000; k++) v = v * 1664525u + 1013904223u;
	MC_CHECK(((uint32_t*)b.contents)[5] == v + 1, @"%u, want %u: the increment did not wait for the fence", ((uint32_t*)b.contents)[5], v + 1);
	return MC_PASS;
}

MC_TEST(sync, untracked_without_fence_is_allowed, "MTLResource hazardTrackingMode") {
	id<MTLBuffer> b = [dev newBufferWithLength:64 options:MTLResourceHazardTrackingModeUntracked];
	MC_CHECK(b.hazardTrackingMode == MTLHazardTrackingModeUntracked, @"mode %lu", (unsigned long)b.hazardTrackingMode);
	return MC_PASS;
}

// barrierAfterQueueStages:beforeStages: (iOS 26) on every encoder: libsimshim carries it to metalhostd
// (host/simshim/compat/simshim_carry.m), which sends mtlvk C_QUEUE_BARRIER. Each case reads, after the barrier, what a
// dispatch wrote before it: a later dispatch, a blit, a draw's vertex and fragment stages, the draws of a parallel
// render encoder.
static NSString* const QSRC = MC_MSL
	"kernel void qfill(device uint* x [[buffer(0)]], constant uint& k [[buffer(1)]], uint i [[thread_position_in_grid]]) {\n"
	"  x[i] = k + i; }\n"
	"kernel void qdouble(device uint* x [[buffer(0)]], uint i [[thread_position_in_grid]]) { x[i] *= 2; }\n"
	"struct QO { float4 p [[position]]; float4 c; };\n"
	"vertex QO qquad(uint v [[vertex_id]], device const uint* x [[buffer(0)]]) {\n"
	"  QO o; o.p = float4((v & 1) ? 1.0 : -1.0, (v & 2) ? 1.0 : -1.0, 0, 1);\n"
	"  o.c = float4(float(x[0] & 255) / 255.0, 0, 0, 1); return o; }\n"
	"fragment float4 qcolor(QO i [[stage_in]], device const uint* x [[buffer(0)]]) {\n"
	"  return float4(i.c.r, float(x[1] & 255) / 255.0, float(x[2] & 255) / 255.0, 1); }\n";
#define QRGBA(r, g, b, a) ((uint32_t)(r) | ((uint32_t)(g) << 8) | ((uint32_t)(b) << 16) | ((uint32_t)(a) << 24))
enum { QN = 64 };

static void qfill(id<MTLCommandBuffer> cb, id<MTLComputePipelineState> p, id<MTLBuffer> b, uint32_t k) {
	id<MTLComputeCommandEncoder> ce = [cb computeCommandEncoderWithDispatchType:MTLDispatchTypeConcurrent];
	[ce setComputePipelineState:p]; [ce setBuffer:b offset:0 atIndex:0]; [ce setBytes:&k length:4 atIndex:1];
	[ce dispatchThreads:MTLSizeMake(QN, 1, 1) threadsPerThreadgroup:MTLSizeMake(QN, 1, 1)];
	[ce endEncoding];
}

static id<MTLTexture> qtarget(id<MTLDevice> dev, MTLRenderPassDescriptor** rp) {
	id<MTLTexture> t = mc_tex(dev, MTLPixelFormatRGBA8Unorm, 16, 16, MTLTextureUsageRenderTarget);
	*rp = [MTLRenderPassDescriptor renderPassDescriptor];
	(*rp).colorAttachments[0].texture = t;
	(*rp).colorAttachments[0].loadAction = MTLLoadActionClear;
	(*rp).colorAttachments[0].clearColor = MTLClearColorMake(0, 0, 0, 1);
	(*rp).colorAttachments[0].storeAction = MTLStoreActionStore;
	return t;
}

static MCStatus queue_barrier_compute(id<MTLDevice> dev, NSMutableString* detail) API_AVAILABLE(ios(26.0)) {
	NSError* err = nil;
	id<MTLComputePipelineState> f = mc_cps(dev, QSRC, @"qfill", &err), d = mc_cps(dev, QSRC, @"qdouble", &err);
	MC_NOTNIL(f, err);
	MC_NOTNIL(d, err);
	id<MTLBuffer> x = mc_buf(dev, QN * 4);
	id<MTLCommandBuffer> cb = [mc_queue(dev) commandBuffer];
	qfill(cb, f, x, 5);
	id<MTLComputeCommandEncoder> ce = [cb computeCommandEncoderWithDispatchType:MTLDispatchTypeConcurrent];
	[ce barrierAfterQueueStages:MTLStageDispatch beforeStages:MTLStageDispatch];
	[ce setComputePipelineState:d]; [ce setBuffer:x offset:0 atIndex:0];
	[ce dispatchThreads:MTLSizeMake(QN, 1, 1) threadsPerThreadgroup:MTLSizeMake(QN, 1, 1)];
	// every stage, and empty sets (a no-op), mid-encoder
	[ce barrierAfterQueueStages:MTLStageAll beforeStages:MTLStageAll];
	[ce barrierAfterQueueStages:0 beforeStages:MTLStageDispatch];
	[ce endEncoding];
	NSString* e = mc_run(cb);
	MC_CHECK(!e, @"%@", e);
	uint32_t* v = x.contents;
	for (uint32_t i = 0; i < QN; i++) MC_CHECK(v[i] == 2 * (5 + i), @"x[%u] = %u, want %u", i, v[i], 2 * (5 + i));
	return MC_PASS;
}

static MCStatus queue_barrier_blit(id<MTLDevice> dev, NSMutableString* detail) API_AVAILABLE(ios(26.0)) {
	NSError* err = nil;
	id<MTLComputePipelineState> f = mc_cps(dev, QSRC, @"qfill", &err);
	MC_NOTNIL(f, err);
	id<MTLBuffer> x = mc_buf(dev, QN * 4), y = mc_buf(dev, QN * 4);
	id<MTLCommandBuffer> cb = [mc_queue(dev) commandBuffer];
	qfill(cb, f, x, 7);
	id<MTLBlitCommandEncoder> be = [cb blitCommandEncoder];
	[be barrierAfterQueueStages:MTLStageDispatch beforeStages:MTLStageBlit];
	[be copyFromBuffer:x sourceOffset:0 toBuffer:y destinationOffset:0 size:QN * 4];
	[be endEncoding];
	// a blit encoder whose only command is the barrier, then a dispatch that reads what the copy wrote
	be = [cb blitCommandEncoder];
	[be barrierAfterQueueStages:MTLStageBlit | MTLStageAccelerationStructure beforeStages:MTLStageDispatch];
	[be endEncoding];
	id<MTLComputePipelineState> d = mc_cps(dev, QSRC, @"qdouble", &err);
	MC_NOTNIL(d, err);
	id<MTLComputeCommandEncoder> ce = [cb computeCommandEncoder];
	[ce setComputePipelineState:d]; [ce setBuffer:y offset:0 atIndex:0];
	[ce dispatchThreads:MTLSizeMake(QN, 1, 1) threadsPerThreadgroup:MTLSizeMake(QN, 1, 1)];
	[ce endEncoding];
	NSString* e = mc_run(cb);
	MC_CHECK(!e, @"%@", e);
	uint32_t* v = y.contents;
	for (uint32_t i = 0; i < QN; i++) MC_CHECK(v[i] == 2 * (7 + i), @"y[%u] = %u, want %u", i, v[i], 2 * (7 + i));
	return MC_PASS;
}

static MCStatus queue_barrier_render(id<MTLDevice> dev, NSMutableString* detail) API_AVAILABLE(ios(26.0)) {
	NSError* err = nil;
	id<MTLComputePipelineState> f = mc_cps(dev, QSRC, @"qfill", &err);
	MC_NOTNIL(f, err);
	id<MTLRenderPipelineState> p = mc_rps(dev, QSRC, @"qquad", @"qcolor", MTLPixelFormatRGBA8Unorm, &err);
	MC_NOTNIL(p, err);
	id<MTLBuffer> x = mc_buf(dev, QN * 4);
	MTLRenderPassDescriptor* rp;
	id<MTLTexture> t = qtarget(dev, &rp);
	id<MTLCommandBuffer> cb = [mc_queue(dev) commandBuffer];
	qfill(cb, f, x, 100);  // x[0..2] = 100, 101, 102
	id<MTLRenderCommandEncoder> re = [cb renderCommandEncoderWithDescriptor:rp];
	[re barrierAfterQueueStages:MTLStageDispatch beforeStages:MTLStageVertex | MTLStageFragment];
	[re setRenderPipelineState:p];
	[re setVertexBuffer:x offset:0 atIndex:0]; [re setFragmentBuffer:x offset:0 atIndex:0];
	[re drawPrimitives:MTLPrimitiveTypeTriangleStrip vertexStart:0 vertexCount:4];
	// after the draws: the next encoder's dispatch waits for this pass's fragments
	[re barrierAfterQueueStages:MTLStageFragment beforeStages:MTLStageDispatch];
	[re endEncoding];
	qfill(cb, f, x, 7);
	NSString* e = mc_run(cb);
	MC_CHECK(!e, @"%@", e);
	MC_CHECK(mc_count_wrong_rgba8(t, QRGBA(100, 101, 102, 255), 1) == 0, @"texel %08x, want %08x", mc_texel_rgba8(t, 3, 3),
	         QRGBA(100, 101, 102, 255));
	MC_CHECK(((uint32_t*)x.contents)[0] == 7, @"x[0] = %u after the second fill", ((uint32_t*)x.contents)[0]);
	return MC_PASS;
}

static MCStatus queue_barrier_parallel_render(id<MTLDevice> dev, NSMutableString* detail) API_AVAILABLE(ios(26.0)) {
	NSError* err = nil;
	id<MTLComputePipelineState> f = mc_cps(dev, QSRC, @"qfill", &err);
	MC_NOTNIL(f, err);
	id<MTLRenderPipelineState> p = mc_rps(dev, QSRC, @"qquad", @"qcolor", MTLPixelFormatRGBA8Unorm, &err);
	MC_NOTNIL(p, err);
	id<MTLBuffer> x = mc_buf(dev, QN * 4);
	MTLRenderPassDescriptor* rp;
	id<MTLTexture> t = qtarget(dev, &rp);
	id<MTLCommandBuffer> cb = [mc_queue(dev) commandBuffer];
	qfill(cb, f, x, 30);  // x[0..2] = 30, 31, 32
	id<MTLParallelRenderCommandEncoder> pe = [cb parallelRenderCommandEncoderWithDescriptor:rp];
	MC_NOTNIL(pe, nil);
	MC_CHECK([pe respondsToSelector:@selector(barrierAfterQueueStages:beforeStages:)], @"no barrierAfterQueueStages:beforeStages:");
	// kept for the next render encoder it makes; two kept join
	[pe barrierAfterQueueStages:MTLStageDispatch beforeStages:MTLStageVertex];
	[pe barrierAfterQueueStages:MTLStageBlit beforeStages:MTLStageFragment];
	id<MTLRenderCommandEncoder> a = [pe renderCommandEncoder], b = [pe renderCommandEncoder];
	[a setRenderPipelineState:p]; [a setVertexBuffer:x offset:0 atIndex:0]; [a setFragmentBuffer:x offset:0 atIndex:0];
	[a setScissorRect:(MTLScissorRect){ 0, 0, 8, 16 }];
	[a drawPrimitives:MTLPrimitiveTypeTriangleStrip vertexStart:0 vertexCount:4];
	[b setRenderPipelineState:p]; [b setVertexBuffer:x offset:0 atIndex:0]; [b setFragmentBuffer:x offset:0 atIndex:0];
	[b setScissorRect:(MTLScissorRect){ 8, 0, 8, 16 }];
	[b drawPrimitives:MTLPrimitiveTypeTriangleStrip vertexStart:0 vertexCount:4];
	[a endEncoding]; [b endEncoding];
	// none made after it: one made for it at the end, which must keep both halves' draws
	[pe barrierAfterQueueStages:MTLStageFragment beforeStages:MTLStageDispatch];
	[pe endEncoding];
	qfill(cb, f, x, 9);
	NSString* e = mc_run(cb);
	MC_CHECK(!e, @"%@", e);
	MC_CHECK(mc_count_wrong_rgba8(t, QRGBA(30, 31, 32, 255), 1) == 0, @"left %08x right %08x, want %08x",
	         mc_texel_rgba8(t, 3, 3), mc_texel_rgba8(t, 12, 3), QRGBA(30, 31, 32, 255));
	MC_CHECK(((uint32_t*)x.contents)[0] == 9, @"x[0] = %u after the second fill", ((uint32_t*)x.contents)[0]);
	return MC_PASS;
}

MC_TEST(sync, queue_barrier_compute, "MTLCommandEncoder barrierAfterQueueStages:beforeStages:") {
	if (@available(iOS 26.0, *)) return queue_barrier_compute(dev, detail);
	MC_SKIPF(@"iOS before 26");
}

MC_TEST(sync, queue_barrier_blit, "MTLCommandEncoder barrierAfterQueueStages:beforeStages:") {
	if (@available(iOS 26.0, *)) return queue_barrier_blit(dev, detail);
	MC_SKIPF(@"iOS before 26");
}

MC_TEST(sync, queue_barrier_render, "MTLCommandEncoder barrierAfterQueueStages:beforeStages:") {
	if (@available(iOS 26.0, *)) return queue_barrier_render(dev, detail);
	MC_SKIPF(@"iOS before 26");
}

MC_TEST(sync, queue_barrier_parallel_render, "MTLCommandEncoder barrierAfterQueueStages:beforeStages:;"
        "MTLParallelRenderCommandEncoder renderCommandEncoder") {
	if (@available(iOS 26.0, *)) return queue_barrier_parallel_render(dev, detail);
	MC_SKIPF(@"iOS before 26");
}

// A render encoder's memory barriers between draws: the second draw's fragments read what the first draw's wrote to a
// buffer. Apple's deserializer drops both forms; libsimshim carries them (VKMTL_CARRY_RENDER_BARRIER).
static NSString* const RSRC = MC_MSL
	"struct RO { float4 p [[position]]; };\n"
	"vertex RO rquad(uint v [[vertex_id]]) {\n"
	"  RO o; o.p = float4((v & 1) ? 1.0 : -1.0, (v & 2) ? 1.0 : -1.0, 0, 1); return o; }\n"
	"fragment float4 rwrite(RO i [[stage_in]], device uint* x [[buffer(0)]], constant uint& k [[buffer(1)]]) {\n"
	"  uint2 p = uint2(i.p.xy); x[p.y * 16 + p.x] = k; return float4(0, 0, 0, 1); }\n"
	"fragment float4 rread(RO i [[stage_in]], device const uint* x [[buffer(0)]]) {\n"
	"  uint2 p = uint2(i.p.xy); return float4(float(x[p.y * 16 + p.x] & 255) / 255.0, 0, 0, 1); }\n";

MC_TEST(sync, render_memory_barriers, "MTLRenderCommandEncoder memoryBarrierWithScope:afterStages:beforeStages:;"
        "MTLRenderCommandEncoder memoryBarrierWithResources:count:afterStages:beforeStages:") {
	NSError* err = nil;
	id<MTLRenderPipelineState> w = mc_rps(dev, RSRC, @"rquad", @"rwrite", MTLPixelFormatRGBA8Unorm, &err);
	MC_NOTNIL(w, err);
	id<MTLRenderPipelineState> r = mc_rps(dev, RSRC, @"rquad", @"rread", MTLPixelFormatRGBA8Unorm, &err);
	MC_NOTNIL(r, err);
	id<MTLBuffer> x = mc_buf(dev, 16 * 16 * 4);
	MTLRenderPassDescriptor* rp;
	id<MTLTexture> t = qtarget(dev, &rp);
	id<MTLCommandBuffer> cb = [mc_queue(dev) commandBuffer];
	id<MTLRenderCommandEncoder> re = [cb renderCommandEncoderWithDescriptor:rp];
	uint32_t k[3] = { 40, 80, 120 };
	for (int form = 0; form < 3; form++) {
		[re setRenderPipelineState:w];
		[re setFragmentBuffer:x offset:0 atIndex:0]; [re setFragmentBytes:&k[form] length:4 atIndex:1];
		[re drawPrimitives:MTLPrimitiveTypeTriangleStrip vertexStart:0 vertexCount:4];
		if (form == 0)
			[re memoryBarrierWithScope:MTLBarrierScopeBuffers afterStages:MTLRenderStageFragment beforeStages:MTLRenderStageFragment];
		else if (form == 1)
			[re memoryBarrierWithResources:(id<MTLResource>[]){ x } count:1 afterStages:MTLRenderStageFragment
			                  beforeStages:MTLRenderStageFragment];
		else
			[re memoryBarrierWithScope:MTLBarrierScopeBuffers | MTLBarrierScopeTextures afterStages:MTLRenderStageFragment
			              beforeStages:MTLRenderStageVertex | MTLRenderStageFragment];
		[re setRenderPipelineState:r];
		[re drawPrimitives:MTLPrimitiveTypeTriangleStrip vertexStart:0 vertexCount:4];
		// the next form's writes wait for these reads
		[re memoryBarrierWithScope:MTLBarrierScopeBuffers afterStages:MTLRenderStageFragment beforeStages:MTLRenderStageFragment];
	}
	[re endEncoding];
	NSString* e = mc_run(cb);
	MC_CHECK(!e, @"%@", e);
	MC_CHECK(mc_count_wrong_rgba8(t, QRGBA(120, 0, 0, 255), 1) == 0, @"texel %08x, want %08x", mc_texel_rgba8(t, 3, 3),
	         QRGBA(120, 0, 0, 255));
	return MC_PASS;
}

// A shader's own messages (metal_logging): one, from the thread that writes it, with the level, subsystem and category of
// its logger. Where the shader compiler takes no such function, the pipeline is refused with a reason: no message is lost.
MC_TEST(sync, shader_log, "MTLDevice newLogStateWithDescriptor:error:;MTLLogState addLogHandler:;MTLCommandBufferDescriptor logState;"
        "MTLCompileOptions enableLogging;MTLLogStateDescriptor level;MTLLogStateDescriptor bufferSize") {
	if (@available(iOS 18.0, *)) {
		NSError* err = nil;
		MTLCompileOptions* o = [MTLCompileOptions new];
		o.enableLogging = YES;
		id<MTLLibrary> lib = [dev newLibraryWithSource:@"#include <metal_stdlib>\n#include <metal_logging>\nusing namespace metal;\n"
			"constant os_log mine(\"com.x86sim.test\", \"shader\");\n"
			"kernel void logs(device uint* out [[buffer(0)]], uint i [[thread_position_in_grid]]) {\n"
			"  if (i == 3) mine.log_info(\"thread %u of %d\", i, -64);\n"
			"  if (i == 5) mine.log_debug(\"below the level\");\n"
			"  out[i] = i + 1; }\n" options:o error:&err];
		MC_NOTNIL(lib, err);
		id<MTLComputePipelineState> p = [dev newComputePipelineStateWithFunction:[lib newFunctionWithName:@"logs"] error:&err];
		if (!p) {
			MC_CHECK(err.localizedDescription.length, @"no pipeline and no reason");
			MC_SKIPF(@"no pipeline for a function that logs: %@", err.localizedDescription);
		}
		MTLLogStateDescriptor* d = [MTLLogStateDescriptor new];
		d.level = MTLLogLevelInfo; d.bufferSize = 4096;
		id<MTLLogState> log = [dev newLogStateWithDescriptor:d error:&err];
		MC_NOTNIL(log, err);
		NSMutableArray<NSString*>* got = [NSMutableArray new];
		[log addLogHandler:^(NSString* subsystem, NSString* category, MTLLogLevel level, NSString* message) {
			@synchronized (got) { [got addObject:[NSString stringWithFormat:@"%@ %@ %ld %@", subsystem, category, (long)level, message]]; }
		}];
		MTLCommandBufferDescriptor* c = [MTLCommandBufferDescriptor new];
		c.logState = log;
		id<MTLCommandBuffer> cb = [mc_queue(dev) commandBufferWithDescriptor:c];
		id<MTLBuffer> b = mc_buf(dev, 256);
		inc_dispatch(cb, p, b);
		NSString* e = mc_run(cb);
		MC_CHECK(!e, @"%@", e);
		for (uint32_t i = 0; i < 64; i++) MC_CHECK(((uint32_t*)b.contents)[i] == i + 1, @"out[%u] = %u", i, ((uint32_t*)b.contents)[i]);
		for (int i = 0; i < 100; i++) {	// when the handler runs isn't promised
			@synchronized (got) { if (got.count) break; }
			usleep(20000);
		}
		@synchronized (got) {
			MC_CHECK(got.count == 1 && [got[0] isEqualToString:@"com.x86sim.test shader 2 thread 3 of -64"], @"%lu messages: %@",
			         (unsigned long)got.count, [got componentsJoinedByString:@" | "]);
		}
		return MC_PASS;
	}
	MC_SKIPF(@"before iOS 18");
}
