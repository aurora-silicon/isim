// tools/native/lean/spawnprobe.c: the smallest simulator program, for spawnprof.py. One line on stdout: when its own
// constructor (after every dylib's initializers: libSystem, the inserted libsimshim / libsimaudio) and main ran, in
// mach time (Darling's mach_absolute_time is the host's CLOCK_MONOTONIC), and the kernel's start time of the process.
// -DPROBE_OBJC: linked with Foundation, and main touches it (the ObjC / Foundation part of a daemon's start).
// Built by build/mac-build-arm64-shims.sh spawnprobe into tools/native/lean/arm64/.
#include <mach/mach_time.h>
#include <stdio.h>
#include <stdlib.h>
#include <sys/sysctl.h>
#include <sys/time.h>
#include <unistd.h>
#ifdef PROBE_OBJC
#import <Foundation/Foundation.h>
#endif

static uint64_t ctor_t;

static uint64_t ns(uint64_t t) {
	static mach_timebase_info_data_t tb;
	if (!tb.denom) mach_timebase_info(&tb);
	return t * tb.numer / tb.denom;
}

__attribute__((constructor)) static void early(void) { ctor_t = mach_absolute_time(); }

int main(int argc, char** argv) {
	uint64_t main_t = mach_absolute_time();
	struct timeval now;
	gettimeofday(&now, NULL);
	// the kernel's start of this process (Darling: darlingserver's), wall clock
	struct kinfo_proc kp;
	size_t len = sizeof kp;
	int mib[4] = {CTL_KERN, KERN_PROC, KERN_PROC_PID, getpid()};
	double start = -1;
	if (sysctl(mib, 4, &kp, &len, NULL, 0) == 0 && len >= sizeof kp)
		start = kp.kp_proc.p_starttime.tv_sec + kp.kp_proc.p_starttime.tv_usec / 1e6;
	uint64_t objc_t = 0;
#ifdef PROBE_OBJC
	@autoreleasepool {
		NSString* s = [NSString stringWithFormat:@"%@ %d", NSProcessInfo.processInfo.processName, argc];
		if (!s.length) return 1;
	}
	objc_t = mach_absolute_time();
#endif
	uint64_t end_t = mach_absolute_time();
	printf("spawnprobe pid %d ctor_ns %llu main_ns %llu objc_ns %llu end_ns %llu start_wall %.6f main_wall %.6f\n", getpid(),
	       (unsigned long long)ns(ctor_t), (unsigned long long)ns(main_t), (unsigned long long)(objc_t ? ns(objc_t) : 0),
	       (unsigned long long)ns(end_t), start, now.tv_sec + now.tv_usec / 1e6);
	fflush(stdout);
	// held a moment so the host sees the process (its /proc entry) before it exits
	if (argc > 1) usleep(atoi(argv[1]) * 1000);
	return 0;
}
