// touchlat -stress killed N: an app with command buffers that wait for an event is gone. What a Lock of its surface takes then,
// in this process, and what stays counted on it (host/iosurfaced/surf_work.h, host/metalhostd/vkmtl_client.h). N times each:
// killed     with SIGKILL.
// aborted    by its own abort().
// forked     with SIGKILL, and a child it had forked lives on.
// Without the fix each Lock takes 1.0 s and the counts stay for good.
#import <Foundation/Foundation.h>
#import <IOSurface/IOSurfaceRef.h>
#import <Metal/Metal.h>
#include <crt_externs.h>
#include <signal.h>
#include <spawn.h>
#include <sys/wait.h>
#include <time.h>
#include "../../../../host/iosurfaced/surf_work.h"

int killed(const char* self, unsigned n);
int holding(id<MTLDevice> dev, unsigned how);

enum { KILLED, ABORTED, FORKED, WAYS };
static const char* const NAMES[] = { "killed", "aborted", "forked" };
static double now(void) { return clock_gettime_nsec_np(CLOCK_UPTIME_RAW) / 1e9; }

// The app: two command buffers that draw into its surface, the first of them behind an event nobody signals; one more behind
// a command buffer that was enqueued and never committed; and a thread that waits for the event. Says the surface's number,
// and stays. In a simulated phone Metal keeps the third in the app, as what is before it isn't committed: metalhostd has two.
int holding(id<MTLDevice> dev, unsigned how) {
	pid_t child = 0;
	IOSurfaceRef s = IOSurfaceCreate((__bridge CFDictionaryRef)@{ (id)kIOSurfaceWidth: @64, (id)kIOSurfaceHeight: @64,
		(id)kIOSurfaceBytesPerElement: @4, (id)kIOSurfacePixelFormat: @((uint32_t)'BGRA') });
	MTLTextureDescriptor* d = [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:MTLPixelFormatBGRA8Unorm width:64 height:64 mipmapped:NO];
	d.usage = MTLTextureUsageRenderTarget;
	id<MTLTexture> t = s ? [dev newTextureWithDescriptor:d iosurface:s plane:0] : nil;
	id<MTLCommandQueue> q = [dev newCommandQueue], other = [dev newCommandQueue];
	id<MTLSharedEvent> event = [dev newSharedEvent];
	if (!t || !event) return 1;
	id<MTLCommandBuffer> enqueued = [other commandBuffer];
	[enqueued enqueue];
	for (int i = 0; i < 3; i++) {
		id<MTLCommandBuffer> b = [i < 2 ? q : other commandBuffer];
		if (!i) [b encodeWaitForEvent:event value:1];
		MTLRenderPassDescriptor* pass = [MTLRenderPassDescriptor renderPassDescriptor];
		pass.colorAttachments[0].texture = t;
		pass.colorAttachments[0].loadAction = MTLLoadActionClear;
		pass.colorAttachments[0].storeAction = MTLStoreActionStore;
		[[b renderCommandEncoderWithDescriptor:pass] endEncoding];
		[b commit];
	}
	[NSThread detachNewThreadWithBlock:^{ [event waitUntilSignaledValue:1 timeoutMS:600000]; }];
	usleep(20000);
	if (how == FORKED && !(child = fork())) for (;;) pause();
	printf("holding %u %d\n", IOSurfaceGetID(s), child);
	fflush(stdout);
	if (how == ABORTED) { getchar(); abort(); }
	for (;;) pause();
}

static bool one(const char* self, int how, surf_work* table, double* took, uint32_t* left, uint32_t* most) {
	int in[2], out[2], child = 0;
	char number[16], line[64] = "";
	unsigned sid = 0;
	if (pipe(in) || pipe(out)) return false;
	snprintf(number, sizeof number, "%d", how);
	const char* args[] = { self, "-stress", "holding", number, NULL };
	posix_spawn_file_actions_t to;
	posix_spawn_file_actions_init(&to);
	posix_spawn_file_actions_adddup2(&to, in[0], 0);
	posix_spawn_file_actions_adddup2(&to, out[1], 1);
	for (int i = 0; i < 2; i++) { posix_spawn_file_actions_addclose(&to, in[i]); posix_spawn_file_actions_addclose(&to, out[i]); }
	pid_t pid;
	int r = posix_spawn(&pid, self, &to, NULL, (char**)args, *_NSGetEnviron());
	posix_spawn_file_actions_destroy(&to);
	close(in[0]); close(out[1]);
	if (r) { printf("killed: posix_spawn: %s\n", strerror(r)); close(in[1]); close(out[0]); return false; }
	for (size_t n = 0; n + 1 < sizeof line && read(out[0], line + n, 1) == 1 && line[n] != '\n'; n++) {}
	bool ok = sscanf(line, "holding %u %d", &sid, &child) == 2;
	IOSurfaceRef s = ok ? IOSurfaceLookup(sid) : NULL;
	// its commits reach metalhostd some time after they return
	for (int i = 0; s && i < 5000 && surf_work_left(table, sid) < 2; i++) usleep(1000);
	for (int i = 0; s && i < 30 && surf_work_left(table, sid) < 3; i++) usleep(1000);
	uint32_t before = s ? surf_work_left(table, sid) : 0;
	*most = before > *most ? before : *most;
	if (how == FORKED && child <= 0) { printf("killed: no fork here\n"); ok = false; }
	double from = now();
	if (how == ABORTED) { char c = 0; write(in[1], &c, 1); waitpid(pid, NULL, 0); from = now(); }
	else kill(pid, SIGKILL);
	if (s) {
		ok = ok && !IOSurfaceLock(s, kIOSurfaceLockReadOnly, NULL);
		*took = now() - from;
		IOSurfaceUnlock(s, kIOSurfaceLockReadOnly, NULL);
		*left = surf_work_left(table, sid);
		CFRelease(s);
	}
	if (how != ABORTED) waitpid(pid, NULL, 0);
	if (child > 0) kill(child, SIGKILL);
	close(in[1]); close(out[0]);
	const bool counted = before == 2 || before == 3;
	if (!s || !counted) printf("killed: surface %u, %u command buffers counted on it before, not 2 or 3\n", sid, before);
	return ok && s && counted;
}

int killed(const char* self, unsigned n) {
	surf_work* table = surf_work_map(SURF_WORK_PATH);
	int bad = 0;
	if (!table) { printf("killed: %s: %s\n", SURF_WORK_PATH, strerror(errno)); return 1; }
	for (int how = 0; how < WAYS; how++) {
		double sum = 0, longest = 0;
		unsigned ran = 0, stayed = 0;
		uint32_t most = 0;
		for (unsigned i = 0; i < n; i++) @autoreleasepool {
			double took = 0;
			uint32_t left = 0;
			if (!one(self, how, table, &took, &left, &most)) { bad = 1; if (ran == i && i >= 2) break; continue; }
			ran++; sum += took; stayed += left != 0;
			if (took > longest) longest = took;
		}
		const bool r = ran != n || stayed || longest > .3;
		bad |= r;
		printf("killed %s: %u of %u; the Lock took %.1f ms, %.1f at most; %u times something stayed counted: %s\n", NAMES[how], ran, n,
			ran ? sum / ran * 1e3 : 0, longest * 1e3, stayed, r ? "BAD" : "ok");
		printf("killed %s: before each, %u command buffers were counted at most\n", NAMES[how], most);
		fflush(stdout);
	}
	return bad;
}
