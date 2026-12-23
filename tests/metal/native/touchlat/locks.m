// touchlat -stress locks: an IOSurface that the GPU writes, locked by the CPU meanwhile. How long each Lock takes, and
// what the surface holds then. Needs no phone's screen, nor a simulator: on a Mac
//   clang -fobjc-arc -DLOCKS_MAIN locks.m -framework Foundation -framework Metal -framework IOSurface -o locks && ./locks
// says what Apple's own driver does.
//
// long       well over a second of short command buffers, the last of which writes the surface: the Lock waits for all of it.
// chain      the same on one queue, and on another the pass that writes the surface, which waits for an event the first queue
//            signals: it is on its way, so the Lock waits for both.
// enqueued   A is enqueued, B committed after it, which writes the surface, and only then A: B cannot run while the thread
//            is in the Lock. It has to come back by itself, and at once: Metal's queue gives the driver only the committed
//            command buffers at the head of its order, so B has not left the program and nobody knows of it.
// event      B waits for an event which this thread signals only after the Lock.
// After the last two the work goes on, and the next Lock has it. If a Lock does not come back in 15 s, another thread does
// what it waits for, and it is said.
// commit     a Lock right behind the commit, over and over, once with a command buffer of one pass and once of 200. After
//            waitUntilScheduled each one has to see what the GPU wrote. Without it nothing says so: -commit is back before
//            the queue has given the command buffer to the driver, on a Mac too. How many Locks came too early is said, for
//            several pauses between the commit and the Lock, and how long after the commit "scheduled" came.
//
// touchlat -stress locks-loop: for two minutes a pass into a surface and a Lock of it, over and over, for a test that stops or
// ends a program meanwhile. It says the surface's number, each Lock of more than half a second, and once a second how many
// were good and how many were wrong.
//
// Elsewhere a Lock follows waitUntilScheduled: only then does everybody know of the command buffer (Metal's rule for a surface
// that another program reads). A command buffer that cannot run yet is never "scheduled" on a Mac, so those get a moment instead.
#import <Foundation/Foundation.h>
#import <IOSurface/IOSurfaceRef.h>
#import <Metal/Metal.h>
#include <math.h>
#include <time.h>
#include <unistd.h>

int locks(id<MTLDevice> dev);
int locks_loop(id<MTLDevice> dev);

static NSString* const SPIN =
	@"#include <metal_stdlib>\nusing namespace metal;\n"
	 "kernel void spin(device uint* out [[buffer(0)]], constant uint& n [[buffer(1)]], uint i [[thread_position_in_grid]]) {\n"
	 "  uint x = i + out[i]; for (uint k = 0; k < n; k++) x = x * 1664525u + 1013904223u; out[i] = x; }\n";

static double now(void) { return clock_gettime_nsec_np(CLOCK_UPTIME_RAW) / 1e9; }

typedef struct { double s; uint32_t pixel; } locked;
static locked lock_it(IOSurfaceRef s) {
	double t = now();
	locked l = { 0, 0 };
	if (IOSurfaceLock(s, kIOSurfaceLockReadOnly, NULL)) { printf("locks: IOSurfaceLock failed\n"); return l; }
	l.s = now() - t;
	memcpy(&l.pixel, (const char*)IOSurfaceGetBaseAddress(s) + IOSurfaceGetBytesPerRow(s) * 40 + 40 * 4, 4);
	IOSurfaceUnlock(s, kIOSurfaceLockReadOnly, NULL);
	return l;
}
// clears the surface's texture to `blue` / 255, green and red 0: 0xff0000BB as it lies there
static void clear(id<MTLCommandBuffer> b, id<MTLTexture> t, unsigned blue) {
	MTLRenderPassDescriptor* pass = [MTLRenderPassDescriptor renderPassDescriptor];
	pass.colorAttachments[0].texture = t;
	pass.colorAttachments[0].loadAction = MTLLoadActionClear;
	pass.colorAttachments[0].storeAction = MTLStoreActionStore;
	pass.colorAttachments[0].clearColor = MTLClearColorMake(0, 0, blue / 255.0, 1);
	[[b renderCommandEncoderWithDescriptor:pass] endEncoding];
}
// PARTS command buffers with 5 dispatches of about 30 ms each, one after the other: long work, but no long command
static id<MTLCommandBuffer> spin(id<MTLCommandQueue> q, id<MTLComputePipelineState> p, id<MTLBuffer> out, uint32_t n, unsigned parts) {
	id<MTLCommandBuffer> b = nil;
	for (unsigned k = 0; k < parts; k++) {
		if (b) [b commit];
		b = [q commandBuffer];
		id<MTLComputeCommandEncoder> e = [b computeCommandEncoder];
		[e setComputePipelineState:p];
		[e setBuffer:out offset:0 atIndex:0];
		[e setBytes:&n length:4 atIndex:1];
		for (unsigned i = 0; i < 5; i++) [e dispatchThreads:MTLSizeMake(4096, 1, 1) threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];
		[e endEncoding];
	}
	return b;   // the last one, not committed yet
}
static IOSurfaceRef surface(id<MTLDevice> dev, id<MTLTexture>* t) {
	IOSurfaceRef s = IOSurfaceCreate((__bridge CFDictionaryRef)@{ (id)kIOSurfaceWidth: @64, (id)kIOSurfaceHeight: @64,
		(id)kIOSurfaceBytesPerElement: @4, (id)kIOSurfacePixelFormat: @((uint32_t)'BGRA') });
	MTLTextureDescriptor* d = [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:MTLPixelFormatBGRA8Unorm width:64 height:64 mipmapped:NO];
	d.usage = MTLTextureUsageRenderTarget;
	*t = s ? [dev newTextureWithDescriptor:d iosurface:s plane:0] : nil;
	return s;
}

int locks_loop(id<MTLDevice> dev) {
	id<MTLTexture> t = nil;
	IOSurfaceRef s = surface(dev, &t);
	id<MTLCommandQueue> q = [dev newCommandQueue];
	if (!t || !q) { printf("loop: no surface\n"); return 1; }
	printf("loop: surface %u\n", IOSurfaceGetID(s));
	fflush(stdout);
	unsigned good = 0, wrong = 0;
	double begun = now(), said = begun, longest = 0;
	for (unsigned k = 0; now() - begun < 120; k++) @autoreleasepool {
		uint32_t want = 0xff000000 | (k % 250 + 1);
		id<MTLCommandBuffer> b = [q commandBuffer];
		clear(b, t, k % 250 + 1);
		[b commit];
		[b waitUntilScheduled];
		locked l = lock_it(s);
		if (l.pixel == want) good++; else wrong++;
		if (l.s > longest) longest = l.s;
		if (l.s > .5 || l.pixel != want) printf("loop: a Lock of %.2f s, %08x%s\n", l.s, l.pixel, l.pixel == want ? "" : " is WRONG");
		if (now() - said > 1 || l.s > .5) {
			printf("loop: %u good, %u wrong, longest %.4f s\n", good, wrong, longest);
			fflush(stdout);
			said = now(), longest = 0;
		}
		[b waitUntilCompleted];
		if (b.error) { printf("loop: the work failed: %s\n", b.error.localizedDescription.UTF8String); fflush(stdout); return 1; }
		usleep(5000);
	}
	CFRelease(s);
	return wrong != 0;
}

static int by_size(const void* a, const void* b) { double x = *(const double*)a, y = *(const double*)b; return (x > y) - (x < y); }
// ROUNDS command buffers of PASSES passes, the last of which writes the surface, each with a Lock `pause` us after its commit
// (-1: after waitUntilScheduled). Returns how many Locks did not see what it wrote.
static unsigned behind_commit(id<MTLCommandQueue> q, IOSurfaceRef s, id<MTLTexture> t, id<MTLTexture> scratch, unsigned passes, int pause) {
	enum { ROUNDS = 100 };
	static unsigned blue;   // another one each time, so that an old picture shows
	double* sched = calloc(ROUNDS, sizeof(double));
	unsigned early = 0;
	double longest = 0;
	for (unsigned k = 0; k < ROUNDS; k++) @autoreleasepool {
		blue = blue % 250 + 1;
		id<MTLCommandBuffer> b = [q commandBuffer];
		for (unsigned i = 1; i < passes; i++) clear(b, scratch, i % 250);
		clear(b, t, blue);
		__block double at = 0;
		[b addScheduledHandler:^(id<MTLCommandBuffer> _) { at = now(); }];
		double from = now();
		[b commit];
		if (pause < 0) [b waitUntilScheduled];
		else if (pause) while (now() - from < pause / 1e6) {}   // (a sleep would be longer than asked for)
		locked l = lock_it(s);
		[b waitUntilCompleted];
		if (b.error) { printf("locks commit: %s\n", b.error.localizedDescription.UTF8String); early = ROUNDS; break; }
		early += l.pixel != (0xff000000 | blue);
		longest = fmax(longest, l.s);
		sched[k] = at - from;
	}
	qsort(sched, ROUNDS, sizeof(double), by_size);
	char when[32];
	if (pause < 0) snprintf(when, sizeof(when), "after waitUntilScheduled");
	else snprintf(when, sizeof(when), "%.1f ms after", pause / 1e3);
	printf("locks commit: %u passes, a Lock %s: %u of %u too early, longest Lock %.1f ms; scheduled after %.2f ms (median), %.2f at most%s\n",
		passes, when, early, ROUNDS, longest * 1e3, sched[ROUNDS / 2] * 1e3, sched[ROUNDS - 1] * 1e3, pause >= 0 ? "" : early ? ": BAD" : ": ok");
	fflush(stdout);
	free(sched);
	return early;
}

int locks(id<MTLDevice> dev) {
	NSError* e = nil;
	id<MTLLibrary> lib = [dev newLibraryWithSource:SPIN options:nil error:&e];
	id<MTLComputePipelineState> p = lib ? [dev newComputePipelineStateWithFunction:[lib newFunctionWithName:@"spin"] error:&e] : nil;
	if (!p) { printf("locks: no kernel: %s\n", e.localizedDescription.UTF8String); return 1; }
	id<MTLTexture> t = nil;
	IOSurfaceRef s = surface(dev, &t);
	id<MTLBuffer> out = [dev newBufferWithLength:4096 * 4 options:MTLResourceStorageModeShared];
	id<MTLCommandQueue> q = [dev newCommandQueue], other = [dev newCommandQueue];
	id<MTLSharedEvent> event = [dev newSharedEvent];
	if (!t || !out || !event) { printf("locks: no surface\n"); return 1; }

	uint32_t n = 1000;      // turns of one dispatch: about 30 ms
	double took;
	for (;; n *= 2) {
		id<MTLCommandBuffer> b = spin(q, p, out, n, 1);
		double from = now();
		[b commit]; [b waitUntilCompleted];
		if (b.error) { printf("locks: %s\n", b.error.localizedDescription.UTF8String); return 1; }
		if ((took = now() - from) > .1 || n > 1u << 28) break;
	}
	unsigned parts = 2 / took + 1;   // of these command buffers: about two seconds
	int bad = 0;
	id<MTLCommandBuffer> a = spin(q, p, out, n, parts), b;
	clear(a, t, 11);
	double from = now();
	[a commit];
	[a waitUntilScheduled];
	locked l = lock_it(s);
	double lasted = now() - from;
	[a waitUntilCompleted];
	int r = l.pixel != 0xff00000b;
	bad |= r;
	printf("locks long: %.2f s in the Lock, %.2f since the last commit (%u command buffers of %.2f s), %08x: %s\n",
		l.s, lasted, parts, took, l.pixel, r ? "BAD" : "ok");
	fflush(stdout);

	a = spin(q, p, out, n, parts); [a encodeSignalEvent:event value:1];
	b = [other commandBuffer];
	[b encodeWaitForEvent:event value:1]; clear(b, t, 22);
	[b commit]; [a commit];
	[b waitUntilScheduled];
	l = lock_it(s);
	[b waitUntilCompleted];
	r = l.pixel != 0xff000016;
	bad |= r;
	printf("locks chain: %.2f s in the Lock, %08x: %s\n", l.s, l.pixel, r ? "BAD" : "ok");
	fflush(stdout);

	for (int k = 0; k < 2; k++) {
		unsigned blue = 33 + 11 * k;
		__block BOOL helped = NO, back = NO;
		NSObject* once = [NSObject new];
		a = k ? nil : [q commandBuffer];
		[a enqueue];
		b = [q commandBuffer];
		if (k) [b encodeWaitForEvent:event value:2];
		clear(b, t, blue);
		[b commit];
		usleep(100000);
		id<MTLCommandBuffer> held = a;
		void (^go_on)(void) = ^{ if (held) [held commit]; else event.signaledValue = 2; };
		dispatch_after(dispatch_time(DISPATCH_TIME_NOW, 15 * NSEC_PER_SEC), dispatch_get_global_queue(0, 0), ^{
			@synchronized (once) { if (back) return; helped = YES; }
			go_on();
		});
		l = lock_it(s);
		@synchronized (once) { back = YES; }
		if (!helped) go_on();
		[b waitUntilCompleted];
		locked after = lock_it(s);
		uint32_t want = 0xff000000 | blue;
		r = helped || after.pixel != want || b.status != MTLCommandBufferStatusCompleted;
		bad |= r;
		printf("locks %s: %s after %.2f s with %08x; then %08x after %.3f s: %s\n", k ? "event" : "enqueued",
			helped ? "the Lock came back only with the work, " : "the Lock came back by itself", l.s, l.pixel, after.pixel, after.s, r ? "BAD" : "ok");
		fflush(stdout);
	}
	id<MTLTexture> scratch = nil;
	IOSurfaceRef not_read = surface(dev, &scratch);
	if (!scratch) { printf("locks: no surface\n"); return 1; }
	static const int pauses[] = { -1, 0, 100, 1000, 5000 };
	for (int k = 0; k < 2; k++)
		for (unsigned i = 0; i < sizeof(pauses) / sizeof(*pauses); i++) {
			unsigned early = behind_commit(q, s, t, scratch, k ? 200 : 1, pauses[i]);
			if (pauses[i] < 0) bad |= early != 0;
		}
	CFRelease(not_read);
	CFRelease(s);
	return bad;
}

#ifdef LOCKS_MAIN
int main(void) { @autoreleasepool { return locks(MTLCreateSystemDefaultDevice()); } }
#endif
