// touchlat -stress: why it ended, in its own output. A crash report of a phone needs ReportCrash, and a trap of a system
// library (libdispatch's "BUG IN CLIENT ...", the allocator's, a Swift precondition) leaves nothing else but the signal.
// Written: the signal, what each loaded library has left in its __crash_info, and the frames of the thread that ended.
// Then the process ends of that signal as it would have. Made for one thread that traps: what it calls is not all safe in a
// signal handler, so the plain numbers come first, and an alarm ends one that hangs.
#include <dlfcn.h>
#include <mach-o/dyld.h>
#include <mach-o/getsect.h>
#include <pthread.h>
#include <signal.h>
#include <stdarg.h>
#include <stdint.h>
#include <stdio.h>
#include <string.h>
#include <sys/ucontext.h>
#include <unistd.h>

static void reason_says(const char* format, ...) __attribute__((format(printf, 1, 2)));
static void reason_says(const char* format, ...) {
	char line[600];
	va_list all;
	va_start(all, format);
	int n = vsnprintf(line, sizeof line, format, all);
	va_end(all);
	if (n > (int)sizeof line - 1) n = sizeof line - 1;
	if (n > 0) (void)!write(1, line, (size_t)n);
}
static void reason_frame(int i, uintptr_t pc) {
	Dl_info at;
	if (!dladdr((void*)pc, &at) || !at.dli_fname) { reason_says("reason: %2d %#lx\n", i, (unsigned long)pc); return; }
	const char* file = strrchr(at.dli_fname, '/');
	reason_says("reason: %2d %s +%#lx  %s +%lu\n", i, file ? file + 1 : at.dli_fname, (unsigned long)(pc - (uintptr_t)at.dli_fbase),
	            at.dli_sname ? at.dli_sname : "?", at.dli_sname ? (unsigned long)(pc - (uintptr_t)at.dli_saddr) : 0);
}
static void reason_given(int number, siginfo_t* info, void* context) {
	static volatile int once;
	if (__sync_lock_test_and_set(&once, 1)) { sleep(5); return; }   // a second thread: the first one ends the process
	uintptr_t pc = 0, lr = 0, fp = 0;
	ucontext_t* c = context;
	if (c && c->uc_mcontext) {
#if defined(__arm64__)
		pc = c->uc_mcontext->__ss.__pc, lr = c->uc_mcontext->__ss.__lr, fp = c->uc_mcontext->__ss.__fp;
#elif defined(__x86_64__)
		pc = c->uc_mcontext->__ss.__rip, fp = c->uc_mcontext->__ss.__rbp;
#endif
	}
	reason_says("reason: signal %d, code %d, at %#lx, called from %#lx\n", number, info ? info->si_code : 0, (unsigned long)pc, (unsigned long)lr);
	alarm(5);
	for (uint32_t i = 0; i < _dyld_image_count(); i++) {
		const char* const places[] = { "__DATA", "__DATA_DIRTY", "__DATA_CONST" };
		for (int k = 0; k < 3; k++) {
			unsigned long size = 0;
			// CrashReporterClient.h's: version, message, signature, backtrace, message2, ..., the cause at 0x38
			const uint64_t* said = (const uint64_t*)getsectiondata((const void*)_dyld_get_image_header(i), places[k], "__crash_info", &size);
			if (!said || size < 40) continue;
			const char *name = _dyld_get_image_name(i), *file = strrchr(name, '/');
			for (int m = 1; m <= 4; m += 3)
				if (said[m]) reason_says("reason: %s says: %.400s\n", file ? file + 1 : name, (const char*)said[m]);
			if ((said[1] || said[4]) && size >= 64 && said[7]) reason_says("reason: %s's number: %#llx\n", file ? file + 1 : name, (unsigned long long)said[7]);
		}
	}
	char name[64] = "";
	pthread_getname_np(pthread_self(), name, sizeof name);
	reason_says("reason: thread \"%s\"%s\n", name, pthread_main_np() ? ", the main one" : "");
	reason_frame(0, pc);
	if (lr) reason_frame(1, lr);
	const uintptr_t top = (uintptr_t)pthread_get_stackaddr_np(pthread_self()), bottom = top - pthread_get_stacksize_np(pthread_self());
	for (int i = 2; i < 40 && fp >= bottom && fp + 16 <= top && !(fp & 7); i++) {
		const uintptr_t* frame = (const uintptr_t*)fp;
		if (frame[1]) reason_frame(i, frame[1] & 0x7fffffffffff);
		if (frame[0] <= fp) break;
		fp = frame[0];
	}
	reason_says("reason: that is all\n");
	signal(number, SIG_DFL);   // going on runs into the same place again; a signal someone sent is sent again
	if (info && info->si_code <= 0) raise(number);
}
static void reason_wanted(void) {
	struct sigaction how = { .sa_sigaction = reason_given, .sa_flags = SA_SIGINFO };
	sigemptyset(&how.sa_mask);
	const int which[] = { SIGTRAP, SIGILL, SIGABRT, SIGBUS, SIGSEGV, SIGSYS };
	for (size_t i = 0; i < sizeof which / sizeof *which; i++) sigaction(which[i], &how, NULL);
}
