// x86Sim simulator shim, injected into every simulator process (mksimdevice).
// Stands in for host services a Linux host does not provide:
//
// - System power: IORegisterForSystemPower needs IOPMrootDomain, which Darling's
//   iokitd lacks. Return a working registration whose notification port never fires
//   (the "machine" never sleeps). Interposition only reaches callers outside the dyld
//   shared cache (plugins, daemons' own code), which is where these calls come from.
#include "simshim_real.h"
#include "simshim_userapp.h"
#include "simshim_features.h"
#include "vkmtl_ibcarry.h"   // host/metalhostd: the imageblock size carried to metalhostd
#include "simshim_etc.h"
#include <IOKit/IOKitLib.h>
#include <TargetConditionals.h>
#include <Block.h>
#include <CoreFoundation/CoreFoundation.h>
#include <bsm/audit.h>
#include <dispatch/dispatch.h>
#include <dlfcn.h>
#include <errno.h>
#include <execinfo.h>
#include <fcntl.h>
#include <mach-o/dyld.h>
#include <mach-o/getsect.h>
#include <mach-o/nlist.h>
#include <mach/mach.h>
#include <objc/message.h>
#include <mach/mach_time.h>
#include <time.h>
#include <objc/runtime.h>
#include <pthread.h>
#include <semaphore.h>
#include <sqlite3.h>
#include <stdarg.h>
#include <stdbool.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/mman.h>
#include <libkern/OSCacheControl.h>
#include <sys/socket.h>
#include <sys/stat.h>
#include <sys/un.h>
#include <unistd.h>
#include <xpc/xpc.h>

// isim: is this the native arm64 port (Darling on an arm64 Linux kernel, no libarm64jit)? Natively "svc #0xfffe" is
// an ordinary arm64 Linux system call: 178 is gettid there (> 0), and the long-removed query_module under the JIT's
// x86_64 numbering (-ENOSYS). Probed once, as in simfb / simshim_net.
static bool shim_native_arm64(void)
{
	static int native = -1;
	if (native < 0) {
		register long x0 __asm__("x0") = 0;
		register long x8 __asm__("x8") = 178;
		__asm__ volatile("svc #0xfffe" : "+r"(x0) : "r"(x8) : "memory");
		native = x0 > 0;
	}
	return native;
}

// Writes `n` bytes over an image's code or __TEXT constants. The protection changes over whole 16 KiB pages: a native
// arm64 Linux host (Apple silicon) has 16 KiB pages and refuses a 4 KiB-aligned mprotect with EINVAL, and the dyld
// shared cache maps its regions (arm64 images their segments) on 16 KiB boundaries, so such a page never leaves a
// mapping of one protection. The pages stay executable during the write: natively another thread may be running
// code on them.
// (simshim_mesh.m uses it too)
__attribute__((visibility("hidden"))) bool shim_patch_bytes(void* at, const void* bytes, size_t n)
{
	const uintptr_t pg = 16384;
	uintptr_t lo = (uintptr_t) at & ~(pg - 1), hi = ((uintptr_t) at + n + pg - 1) & ~(pg - 1);
	if (mprotect((void*) lo, hi - lo, PROT_READ | PROT_WRITE | PROT_EXEC) != 0)
		return false;
	memcpy(at, bytes, n);
	mprotect((void*) lo, hi - lo, PROT_READ | PROT_EXEC);
	sys_icache_invalidate(at, n);
	return true;
}

// isim (native, lean): SIMULATOR_ISIM_PARK=substr[,substr] parks every process whose executable path contains one of
// the entries, before any of the program's own initializers run (dyld runs inserted libraries' initializers first).
// The process stays alive, so RunningBoard/SpringBoard assertions on it hold, but it never builds its UI or heap: the
// native counterpart of the JIT's X86SIM_A64_SLIM_PARK (Spotlight.app ~190 MB PSS). launchd_sim hands SIMULATOR_*
// variables to every job and app. Unset or empty: park nothing.
__attribute__((constructor(101))) static void shim_park(void)
{
	const char* e = getenv("SIMULATOR_ISIM_PARK");
	if (!e || !*e)
		return;
	char exe[1024];
	uint32_t n = sizeof exe;
	if (_NSGetExecutablePath(exe, &n))
		return;
	for (const char* i = e; *i;) {
		const char* j = strchr(i, ',');
		size_t len = j ? (size_t) (j - i) : strlen(i);
		if (len) {
			char want[256];
			if (len < sizeof want) {
				memcpy(want, i, len);
				want[len] = 0;
				if (strstr(exe, want)) {
					fprintf(stderr, "simshim: parked %s\n", exe);
					for (;;)
						pause();
				}
			}
		}
		if (!j)
			break;
		i = j + 1;
	}
}

// isim (native, golden builds only): SIMULATOR_ISIM_UPTIME_ADD=<s> adds s seconds to -[NSProcessInfo systemUptime] in
// PosterBoard. While that uptime is inside its 600 s boot window, PosterBoard defers the wallpaper snapshot to a later
// -prewarm: that a simulator boot never sends, and Darling's uptime is the host's: a golden made within 10 min of a host
// reboot would never get its snapshot. tools/native/build.sh golden sets it (through ISIM_SIMENV_); normal boots never
// do. The offset is constant, so intervals are unchanged; negative values (for testing) are clamped at 0.
static double shim_uptime_add;
// Foundation's +processInfo is the Swift subclass _NSSwiftProcessInfo, which overrides -systemUptime: both are hooked
// (each Method once; a class that doesn't override it resolves to its superclass's Method)
static const char* const shim_uptime_cls[] = {"NSProcessInfo", "_NSSwiftProcessInfo", "_TtC10Foundation19_NSSwiftProcessInfo"};
#define SHIM_UPTIME_N (sizeof shim_uptime_cls / sizeof shim_uptime_cls[0])
static Method shim_uptime_m[SHIM_UPTIME_N];
static double (*shim_uptime_orig[SHIM_UPTIME_N])(id, SEL);
static double shim_uptime_call(int i, id self, SEL sel)
{
	double t = shim_uptime_orig[i](self, sel) + shim_uptime_add;
	return t > 0 ? t : 0;
}
static double shim_uptime0(id self, SEL sel) { return shim_uptime_call(0, self, sel); }
static double shim_uptime1(id self, SEL sel) { return shim_uptime_call(1, self, sel); }
static double shim_uptime2(id self, SEL sel) { return shim_uptime_call(2, self, sel); }
static const IMP shim_uptime_imp[SHIM_UPTIME_N] = {(IMP) shim_uptime0, (IMP) shim_uptime1, (IMP) shim_uptime2};
static void shim_uptime_added(const struct mach_header* mh, intptr_t slide)
{
	(void) mh, (void) slide;
	static pthread_mutex_t lock = PTHREAD_MUTEX_INITIALIZER;
	pthread_mutex_lock(&lock);
	for (unsigned i = 0; i < SHIM_UPTIME_N; i++) {
		if (shim_uptime_m[i])
			continue;
		Class c = objc_getClass(shim_uptime_cls[i]);
		Method m = c ? class_getInstanceMethod(c, sel_registerName("systemUptime")) : NULL;
		if (!m)
			continue;
		bool dup = false;
		for (unsigned j = 0; j < SHIM_UPTIME_N; j++)
			dup |= shim_uptime_m[j] == m;
		shim_uptime_m[i] = m;
		if (dup)
			continue;
		// the original first: once the hook is visible another thread may call it
		shim_uptime_orig[i] = (void*) method_getImplementation(m);
		method_setImplementation(m, shim_uptime_imp[i]);
		fprintf(stderr, "simshim: -[%s systemUptime] %+.0f s\n", shim_uptime_cls[i], shim_uptime_add);
	}
	pthread_mutex_unlock(&lock);
}
__attribute__((constructor)) static void shim_uptime_init(void)
{
	const char* e = getenv("SIMULATOR_ISIM_UPTIME_ADD");
	if (!e || !*e || strcmp(getprogname(), "PosterBoard"))
		return;
	shim_uptime_add = atof(e);
	_dyld_register_func_for_add_image(shim_uptime_added);
}

// isim (native, lean): SIMULATOR_ISIM_POSTER=static keeps SpringBoard on its saved RuntimeSnapshot-...-home.atx
// wallpaper image instead of transitioning to a live MercuryPosterExtension scene (~106 MB PSS / 30 MB PD saved).
static BOOL shim_ret_no(id self, SEL sel) { (void) self; (void) sel; return NO; }
static BOOL shim_ret_yes_arg(id self, SEL sel, long arg) { (void) self; (void) sel; (void) arg; return YES; }
static void shim_poster_static_added(const struct mach_header* mh, intptr_t slide)
{
	(void) mh;
	(void) slide;
	static pthread_mutex_t lock = PTHREAD_MUTEX_INITIALIZER;
	static bool done_home, done_var, done_idle;
	pthread_mutex_lock(&lock);
	if (!done_home) {
		Class c = objc_getClass("PBUIPosterHomeViewController");
		Method m = c ? class_getInstanceMethod(c, sel_registerName("_snapshotViewShouldBeHidden")) : NULL;
		if (m) {
			method_setImplementation(m, (IMP) shim_ret_no);
			done_home = true;
			fprintf(stderr, "simshim: static poster: hooked -[PBUIPosterHomeViewController _snapshotViewShouldBeHidden]\n");
		}
	}
	if (!done_idle) {
		Class c = objc_getClass("PBUIPosterHomeViewController");
		Method m = c ? class_getInstanceMethod(c, sel_registerName("showsSnapshotWhenIdleForMode:")) : NULL;
		if (m) {
			method_setImplementation(m, (IMP) shim_ret_yes_arg);
			done_idle = true;
		}
	}
	if (!done_var) {
		Class c = objc_getClass("PBUIPosterVariantViewController");
		Method m = c ? class_getInstanceMethod(c, sel_registerName("_snapshotViewShouldBeHidden")) : NULL;
		if (m) {
			method_setImplementation(m, (IMP) shim_ret_no);
			done_var = true;
		}
	}
	pthread_mutex_unlock(&lock);
}
__attribute__((constructor)) static void shim_poster_static_init(void)
{
	const char* e = getenv("SIMULATOR_ISIM_POSTER");
	if (!e || strcmp(e, "static") != 0 || strcmp(getprogname(), "SpringBoard") != 0)
		return;
	_dyld_register_func_for_add_image(shim_poster_static_added);
}

#define DYLD_INTERPOSE(_replacement, _replacee) \
	__attribute__((used)) static struct { const void* replacement; const void* replacee; } _interpose_##_replacee \
	__attribute__((section("__DATA,__interpose"))) = { (const void*) (unsigned long) &_replacement, (const void*) (unsigned long) &_replacee };

// isim (native, lean): MTLCompilerService exits once it has been idle for SIMULATOR_ISIM_MTLC_IDLE seconds (natively
// 30 by default; 0: never; under the JIT only when set). Metal.framework's Info.plist makes it a _MultipleInstances
// XPC service, one per Metal client, and this simulator build compiles out its own idle exit (MTLCompilerService's
// createIdleTimer lambda only names the timer): every poster extension / app that once compiled a shader kept one
// alive for good (A18 Pro: 8 of them, ~210 MB RSS each; M3 Pro: 68 MB PSS, 14.7 MB private dirty each). The client copes
// with the exit: Metal's MTLXPCCompilerConnection ignores the INTERRUPTED event and checks the connection before every
// request, relaunching the service and retrying (the path Apple's own idle exit and jetsam take). The service handles
// each request inside its connection's event handler (it replies there; no dispatch_async), so wrapping the handlers
// it sets counts requests in flight; the timer exits only between requests. _exit, not exit: LLVM's static destructors.
static pthread_mutex_t shim_mtlci_mu = PTHREAD_MUTEX_INITIALIZER;
static long shim_mtlci_inflight;
static uint64_t shim_mtlci_last, shim_mtlci_idle_ns;
static bool shim_mtlci_on;
static void shim_xpc_connection_set_event_handler(xpc_connection_t c, xpc_handler_t handler)
{
	if (!shim_mtlci_on || !handler) {
		xpc_connection_set_event_handler(c, handler);
		return;
	}
	xpc_connection_set_event_handler(c, ^(xpc_object_t ev) {
		pthread_mutex_lock(&shim_mtlci_mu);
		shim_mtlci_inflight++;
		pthread_mutex_unlock(&shim_mtlci_mu);
		handler(ev);
		pthread_mutex_lock(&shim_mtlci_mu);
		shim_mtlci_inflight--;
		shim_mtlci_last = clock_gettime_nsec_np(CLOCK_UPTIME_RAW);
		pthread_mutex_unlock(&shim_mtlci_mu);
	});
}
DYLD_INTERPOSE(shim_xpc_connection_set_event_handler, xpc_connection_set_event_handler)

__attribute__((constructor)) static void shim_mtlc_idle_init(void)
{
	char exe[1024];
	uint32_t n = sizeof exe;
	if (_NSGetExecutablePath(exe, &n) || !strstr(exe, "MTLCompilerService.xpc/"))
		return;
	const char* e = getenv("SIMULATOR_ISIM_MTLC_IDLE");
	long s = e && *e ? atol(e) : shim_native_arm64() ? 30 : 0;
	if (s <= 0)
		return;
	shim_mtlci_idle_ns = (uint64_t) s * NSEC_PER_SEC;
	shim_mtlci_last = clock_gettime_nsec_np(CLOCK_UPTIME_RAW);
	shim_mtlci_on = true;
	dispatch_source_t t = dispatch_source_create(DISPATCH_SOURCE_TYPE_TIMER, 0, 0,
		dispatch_get_global_queue(QOS_CLASS_UTILITY, 0));
	uint64_t every = shim_mtlci_idle_ns / 2 ? shim_mtlci_idle_ns / 2 : NSEC_PER_SEC;
	dispatch_source_set_timer(t, dispatch_time(DISPATCH_TIME_NOW, (int64_t) every), every, every / 4);
	dispatch_source_set_event_handler(t, ^{
		pthread_mutex_lock(&shim_mtlci_mu);
		if (!shim_mtlci_inflight && clock_gettime_nsec_np(CLOCK_UPTIME_RAW) - shim_mtlci_last >= shim_mtlci_idle_ns) {
			fprintf(stderr, "simshim: MTLCompilerService idle %lds, exiting\n", s);
			_exit(0);
		}
		pthread_mutex_unlock(&shim_mtlci_mu);
	});
	dispatch_resume(t);
}

typedef void (*IOServiceInterestCallback)(void* refcon, io_service_t service, uint32_t messageType, void* messageArgument);
extern io_connect_t IORegisterForSystemPower(void* refcon, IONotificationPortRef* thePortRef,
	IOServiceInterestCallback callback, io_object_t* notifier);
extern IOReturn IODeregisterForSystemPower(io_object_t* notifier);
extern IOReturn IOAllowPowerChange(io_connect_t kernelPort, intptr_t notificationID);

// x86Sim (Speed 24): the fake ports are dead names, and IOServiceClose / IOObjectRelease on them succeed here. They
// are MIG calls to the object's port; while this process held the receive right, nothing ever replied. iOS 27.2's
// NSURLSession closes its system-power connection with IOServiceClose when a session is invalidated, so geod's
// session queue blocked for good, and Maps waited for geod at launch (black screen, SpringBoard waiting on Maps).
static mach_port_t fake_ports[64];
static int fake_nports;
static mach_port_t fake_port(void)
{
	mach_port_t port = MACH_PORT_NULL;
	if (mach_port_allocate(mach_task_self(), MACH_PORT_RIGHT_RECEIVE, &port) == KERN_SUCCESS) {
		mach_port_insert_right(mach_task_self(), port, port, MACH_MSG_TYPE_MAKE_SEND);
		// a dead name: a MIG request on it (io_service_close, io_object_release, ... from code the interposers below
		// don't reach, inside the shared cache) fails at once instead of waiting for a reply nobody sends
		mach_port_mod_refs(mach_task_self(), port, MACH_PORT_RIGHT_RECEIVE, -1);
	}
	int i = __atomic_fetch_add(&fake_nports, 1, __ATOMIC_RELAXED);
	if (i < 64)
		fake_ports[i] = port;
	return port;
}
static int is_fake_port(mach_port_t port)
{
	if (port == MACH_PORT_NULL)
		return 0;
	int n = __atomic_load_n(&fake_nports, __ATOMIC_RELAXED);
	for (int i = 0; i < n && i < 64; i++)
		if (fake_ports[i] == port)
			return 1;
	return 0;
}
static IOReturn shim_IOServiceClose(io_connect_t connect)
{
	return is_fake_port(connect) ? kIOReturnSuccess : SHIM_REAL(IOServiceClose)(connect);
}
DYLD_INTERPOSE(shim_IOServiceClose, IOServiceClose)
static kern_return_t shim_IOObjectRelease(io_object_t object)
{
	return is_fake_port(object) ? KERN_SUCCESS : SHIM_REAL(IOObjectRelease)(object);
}
DYLD_INTERPOSE(shim_IOObjectRelease, IOObjectRelease)

static io_connect_t shim_IORegisterForSystemPower(void* refcon, IONotificationPortRef* thePortRef,
	IOServiceInterestCallback callback, io_object_t* notifier)
{
	io_connect_t real = SHIM_REAL(IORegisterForSystemPower)(refcon, thePortRef, callback, notifier);
	if (real != MACH_PORT_NULL)
		return real;
	if (thePortRef)
		*thePortRef = IONotificationPortCreate(MACH_PORT_NULL);
	if (notifier)
		*notifier = fake_port();
	return fake_port();
}
DYLD_INTERPOSE(shim_IORegisterForSystemPower, IORegisterForSystemPower)

static IOReturn shim_IODeregisterForSystemPower(io_object_t* notifier) { return kIOReturnSuccess; }
DYLD_INTERPOSE(shim_IODeregisterForSystemPower, IODeregisterForSystemPower)

static IOReturn shim_IOAllowPowerChange(io_connect_t kernelPort, intptr_t id) { return kIOReturnSuccess; }
DYLD_INTERPOSE(shim_IOAllowPowerChange, IOAllowPowerChange)

// libsystem_sim_kernel's csops_audittoken serves entitlement blobs itself but fails a short
// buffer with ENOENT instead of ERANGE (Darling's csops syscall gets it right), so libxpc gives up on
// any client whose entitlements exceed its first 0x408-byte guess (lsd: containermanagerd
// then refuses it). Route those ops through csops; the audit token names the same pid.
// Platforms 1: the same libSystem symbol under another name (tvOS/watchOS headers mark syscall() unavailable)
extern int x86sim_syscall(int, ...) __asm("_syscall");
static int is_entitlements_op(unsigned int ops)
{
	return ops == 7 /* CS_OPS_ENTITLEMENTS_BLOB */ || ops == 16 /* CS_OPS_DER_ENTITLEMENTS_BLOB */;
}
extern int csops_audittoken(pid_t pid, unsigned int ops, void* useraddr, size_t usersize, audit_token_t* token);
static int shim_csops_audittoken(pid_t pid, unsigned int ops, void* useraddr, size_t usersize, audit_token_t* token)
{
	if (is_entitlements_op(ops))
	{
		// the raw syscall: csops() in the simulator is libsystem_sim_kernel's own version
		int r = x86sim_syscall(169 /* SYS_csops */, pid, ops, useraddr, usersize);
		if (getenv("X86SIM_SHIMLOG"))
		{
			char line[128];
			int n = snprintf(line, sizeof(line), "simshim: csops_audittoken(%d, %u, %zu) -> %d errno %d\n", pid, ops, usersize, r, r ? errno : 0);
			write(2, line, n);
		}
		return r;
	}
	return SHIM_REAL(csops_audittoken)(pid, ops, useraddr, usersize, token);
}
DYLD_INTERPOSE(shim_csops_audittoken, csops_audittoken)

// Same for plain csops() (Security's SecTask uses it): entitlement blobs via the syscall
extern int csops(pid_t pid, unsigned int ops, void* useraddr, size_t usersize);
static int shim_csops(pid_t pid, unsigned int ops, void* useraddr, size_t usersize)
{
	if (is_entitlements_op(ops))
		return x86sim_syscall(169 /* SYS_csops */, pid, ops, useraddr, usersize);
	return SHIM_REAL(csops)(pid, ops, useraddr, usersize);
}
DYLD_INTERPOSE(shim_csops, csops)

// x86Sim: the entitlements installd records for an installed app. The simulator's installd (InstalledContentLibrary's
// MICodeSigningVerifier) reads a bundle's entitlements with _sim_load_entitlements_blob, which takes them only from the
// executable's __TEXT,__entitlements section, where Xcode links a simulator build's entitlements. A device build
// (devapp.rs) and x86Sim's own simulator builds (dev/simsign.rs) carry them in the code signature instead, which the
// process itself sees at run time (Darling's csops falls back to the signature), so installd registered such an app and
// its extensions with containermanagerd without entitlements (no com.apple.MobileContainerManager.Entitlements in its
// code signing info): a lookup of the app groups of that client (cfprefsd's, above) found none. When the section is
// missing (the real function returns -2 and leaves errno alone), the signature's entitlements blob (slot 5, magic
// 0xfade7171: the same header + XML the section path returns) is answered the same way: 0 and the blob when it fits,
// else -1 / ERANGE with its 8-byte header, as the real function answers a short buffer.
extern int _sim_load_entitlements_blob(const char* path, void* buf, size_t size) __attribute__((weak_import));
static int shim_signature_entitlements(const char* path, uint8_t* buf, size_t size)
{
	int fd = open(path, O_RDONLY), r = -2;
	uint32_t h[8], magic;
	uint64_t base = 0;
	uint8_t* cmds = NULL;
	if (fd < 0)
		return -2;
	if (pread(fd, &magic, 4, 0) != 4)
		goto out;
	if (magic == 0xbebafeca) {   // fat (big-endian): the first architecture, as the real function
		if (pread(fd, h, 28, 0) != 28)
			goto out;
		base = OSSwapBigToHostInt32(h[4]);
	}
	if (pread(fd, h, 32, base) != 32 || h[0] != 0xfeedfacf || h[5] > (1 << 20))
		goto out;
	uint32_t ncmds = h[4], sizeofcmds = h[5], csoff = 0, cssize = 0;
	cmds = malloc(sizeofcmds);
	if (!cmds || pread(fd, cmds, sizeofcmds, base + 32) != (ssize_t) sizeofcmds)
		goto out;
	// at <= sizeofcmds throughout (a cmdsize past the end stops the walk), so the subtraction cannot wrap
	for (uint32_t i = 0, at = 0; i < ncmds && sizeofcmds - at >= 16; i++) {
		uint32_t* lc = (uint32_t*) (cmds + at);
		if (lc[0] == 0x1d /* LC_CODE_SIGNATURE */) {
			csoff = lc[2];
			cssize = lc[3];
			break;
		}
		if (lc[1] < 8 || lc[1] > sizeofcmds - at)
			break;
		at += lc[1];
	}
	uint32_t sb[3];
	if (!cssize || pread(fd, sb, 12, base + csoff) != 12 || OSSwapBigToHostInt32(sb[0]) != 0xfade0cc0)
		goto out;
	uint32_t count = OSSwapBigToHostInt32(sb[2]);
	for (uint32_t i = 0; i < count && i < 64; i++) {
		uint32_t ix[2], blob[2];
		if (pread(fd, ix, 8, base + csoff + 12 + 8 * i) != 8)
			goto out;
		if (OSSwapBigToHostInt32(ix[0]) != 5 /* CSSLOT_ENTITLEMENTS */)
			continue;
		uint32_t off = OSSwapBigToHostInt32(ix[1]);
		if (off >= cssize || pread(fd, blob, 8, base + csoff + off) != 8 || OSSwapBigToHostInt32(blob[0]) != 0xfade7171)
			goto out;
		uint32_t len = OSSwapBigToHostInt32(blob[1]);
		if (len <= 8 || len > cssize - off)
			goto out;
		if (size < len) {
			if (size >= 8)
				memcpy(buf, blob, 8);
			errno = ERANGE;
			r = -1;
		} else
			r = pread(fd, buf, len, base + csoff + off) == (ssize_t) len ? 0 : -2;
		break;
	}
out:
	free(cmds);
	close(fd);
	return r;
}
static int shim_sim_load_entitlements_blob(const char* path, void* buf, size_t size)
{
	int r = SHIM_REAL(_sim_load_entitlements_blob)(path, buf, size), e = errno;
	if (r != -2 || !path || !buf)
		return r;
	int s = shim_signature_entitlements(path, buf, size);
	if (s == -2)
		errno = e;
	return s == -2 ? r : s;
}
DYLD_INTERPOSE(shim_sim_load_entitlements_blob, _sim_load_entitlements_blob)

// x86Sim: app group preferences (UserDefaults(suiteName: "group.…"), what an app shares with its widget extension).
// cfprefsd puts a "group." domain in the group's container only for a client that is entitled to the group and is not
// root: CoreFoundation's suite-container lookup (_CFPrefsGetSuiteContainer) asks xpc_connection_get_euid and, for 0,
// logs "Process X running as root is attempting to look up an app group container. That's not supported" and falls
// back to the client's own home. In Apple's simulator every process runs as the Mac user, so that check passes; under
// Darling every process is uid 0, so the app wrote the suite into its own data container and its widget extension
// (another home) never saw it: each read its own copy. In cfprefsd, that one call site (the call to xpc_connection_get_euid
// whose result goes straight to _CFCreateContainerURLForSecurityApplicationIdentifierGroupIdentifierAndUser, found by
// that bl within the next instructions, so any runtime's build) answers 501, the simulator's mobile user, as Apple's
// does; every other euid check of cfprefsd (file permissions, the user a domain belongs to) still sees 0. The lookup
// passes that uid on to its container query (container_query_set_uid), and libsystem_containermanager sends a query
// for another uid to that user's session (xpc_connection_set_target_user_session_uid). There is none here: the
// connection was invalidated at once ("Error getting app group containers for X: XPC_INVALID_REPLY"). In Apple's
// simulator the client's uid is cfprefsd's own, so in cfprefsd the query asks for cfprefsd's own uid (0) here too.
static uintptr_t shim_prefs_group_lookup;   // _CFCreateContainerURLForSecurityApplicationIdentifierGroupIdentifierAndUser
static uintptr_t shim_prefs_group_site;     // the return address of the euid call before it, once seen
static bool shim_prefs_is_group_site(uintptr_t ret)
{
	// cfprefsd asks from many threads at once: the site is published with an atomic store
	if (ret == __atomic_load_n(&shim_prefs_group_site, __ATOMIC_RELAXED))
		return true;
	const uint32_t* code = (const uint32_t*) ret;
	for (int i = 0; i < 8; i++) {
		if ((code[i] & 0xfc000000) != 0x94000000)   // bl imm26
			continue;
		int64_t off = (int64_t) ((int32_t) (code[i] << 6) >> 6) * 4;
		if ((uintptr_t) &code[i] + off != shim_prefs_group_lookup)
			return false;   // the first bl after the call is the lookup, or this is another site
		__atomic_store_n(&shim_prefs_group_site, ret, __ATOMIC_RELAXED);
		write(2, "simshim: cfprefsd app group lookup site\n", 40);
		return true;
	}
	return false;
}
static uid_t shim_xpc_connection_get_euid(xpc_connection_t c)
{
	uid_t u = SHIM_REAL(xpc_connection_get_euid)(c);
	if (u == 0 && shim_prefs_group_lookup && shim_prefs_is_group_site((uintptr_t) __builtin_return_address(0)))
		return 501;
	return u;
}
DYLD_INTERPOSE(shim_xpc_connection_get_euid, xpc_connection_get_euid)
// isim (native, lean): the install name of a loaded image from its own load commands (LC_ID_DYLIB), for the hooks
// below that look for one library. dladdr() also looks for the closest symbol, a walk of the image's whole symbol
// table: the add-image callbacks did it for every image of every process, and geteuid() for each call from root until
// libAccessibility made one. Images without an install name (the executable, bundles) take dyld's path for them
// (no dladdr either).
extern const char* dyld_image_path_containing_address(const void* addr) __attribute__((weak_import));
__attribute__((visibility("hidden"))) const char* shim_image_name(const struct mach_header* mh)
{
	if (mh && mh->magic == MH_MAGIC_64) {
		const struct load_command* lc = (const struct load_command*) ((const struct mach_header_64*) mh + 1);
		for (uint32_t i = 0; i < mh->ncmds; i++) {
			if (lc->cmd == LC_ID_DYLIB)
				return (const char*) lc + ((const struct dylib_command*) lc)->dylib.name.offset;
			lc = (const struct load_command*) ((const char*) lc + lc->cmdsize);
		}
	}
	return dyld_image_path_containing_address ? dyld_image_path_containing_address(mh) : NULL;
}
__attribute__((visibility("hidden"))) bool shim_name_ends(const char* n, const char* suffix)
{
	size_t l = n ? strlen(n) : 0, k = strlen(suffix);
	return l >= k && !strcmp(n + l - k, suffix);
}

// isim (native, lean): launchd_sim starts each job's xpcproxy_sim with the job's whole environment, so
// DYLD_INSERT_LIBRARIES put libsimshim and libsimaudio into every xpcproxy_sim, and with them the framework closure
// libsimshim links (CoreFoundation, IOKit, libobjc: about 470 images, 125 ms for a plain C process on an M3 Pro
// against 17 ms without the insert). launchd_sim reports a job spawned only when xpcproxy_sim has exec'd it, and
// RunningBoard starts its next queued launch (widget and poster extensions, apps) only then, so each launch in that
// serial queue paid for the closure. xpcproxy_sim never reads its own environment: it execs the job with the one
// launchd_sim sends it, so the job keeps the insert. (tvOS and watchOS headers mark posix_spawnp unavailable;
// libsystem has it in every simulator runtime.)
#pragma push_macro("__API_UNAVAILABLE")
#undef __API_UNAVAILABLE
#define __API_UNAVAILABLE(...)
#include <spawn.h>
#pragma pop_macro("__API_UNAVAILABLE")
static int shim_posix_spawnp(pid_t* restrict pid, const char* restrict file, const posix_spawn_file_actions_t* fa,
	const posix_spawnattr_t* restrict attr, char* const argv[restrict], char* const envp[restrict])
{
	static const char insert[] = "DYLD_INSERT_LIBRARIES=";
	if (!envp || !file || !(shim_name_ends(file, "/xpcproxy_sim") || !strcmp(file, "xpcproxy_sim")))
		return posix_spawnp(pid, file, fa, attr, argv, envp);
	size_t n = 0;
	while (envp[n])
		n++;
	char** env = malloc((n + 1) * sizeof *env);
	if (!env)
		return posix_spawnp(pid, file, fa, attr, argv, envp);
	size_t k = 0;
	for (size_t i = 0; i < n; i++)
		if (strncmp(envp[i], insert, sizeof insert - 1))
			env[k++] = envp[i];
	env[k] = NULL;
	int r = posix_spawnp(pid, file, fa, attr, argv, env);
	free(env);
	return r;
}
DYLD_INTERPOSE(shim_posix_spawnp, posix_spawnp)

// isim (native arm64): geteuid() as libAccessibility and fileproviderd see it: the Mac user (501), not root. Darling
// answers 0 for every process. libAccessibility reads its preferences directly unless the caller is root; then it asks
// the AX server in backboardd over IPC with a timeout. backboardd is "root" too, so it waited on its own server: its
// startup's Accessibility step took 52 s, and SpringBoard's boot overlay stayed up ~2.5 min. fileproviderd denies
// every IPC as euid 0. Only those callers change: launchd_sim's domain is uid 0, and a non-root launchd bootstraps no job.
static uintptr_t shim_ax_lo, shim_ax_hi;
static bool shim_euid_all;
static uid_t shim_geteuid(void)
{
	uid_t u = SHIM_REAL(geteuid)();
	if (u != 0)
		return u;
	if (shim_euid_all)
		return 501;
	uintptr_t r = (uintptr_t) __builtin_return_address(0);
	uintptr_t lo = __atomic_load_n(&shim_ax_lo, __ATOMIC_ACQUIRE);
	return lo && r >= lo && r < __atomic_load_n(&shim_ax_hi, __ATOMIC_RELAXED) ? 501 : u;
}
DYLD_INTERPOSE(shim_geteuid, geteuid)
// libAccessibility's text, as dyld loads it (a call from it before that cannot happen)
static void shim_euid_added(const struct mach_header* mh, intptr_t slide)
{
	(void) slide;
	if (__atomic_load_n(&shim_ax_lo, __ATOMIC_RELAXED) || !shim_name_ends(shim_image_name(mh), "/libAccessibility.dylib"))
		return;
	unsigned long size = 0;
	uint8_t* text = getsegmentdata((const struct mach_header_64*) mh, "__TEXT", &size);
	if (!text)
		return;
	__atomic_store_n(&shim_ax_hi, (uintptr_t) text + size, __ATOMIC_RELAXED);
	__atomic_store_n(&shim_ax_lo, (uintptr_t) text, __ATOMIC_RELEASE);
}
__attribute__((constructor)) static void shim_euid_init(void)
{
	shim_euid_all = !strcmp(getprogname(), "fileproviderd");
	if (!shim_euid_all)
		_dyld_register_func_for_add_image(shim_euid_added);
}
extern void container_query_set_uid(void* query, uid_t uid) __attribute__((weak_import));
static void shim_container_query_set_uid(void* query, uid_t uid)
{
	SHIM_REAL(container_query_set_uid)(query, uid == 501 && shim_prefs_group_lookup ? getuid() : uid);
}
DYLD_INTERPOSE(shim_container_query_set_uid, container_query_set_uid)
__attribute__((constructor)) static void shim_prefs_init(void)
{
	if (strcmp(getprogname(), "cfprefsd"))
		return;
	shim_prefs_group_lookup = (uintptr_t) dlsym(RTLD_DEFAULT, "_CFCreateContainerURLForSecurityApplicationIdentifierGroupIdentifierAndUser");
}

// Diagnostics: print every Objective-C exception's name and reason to stderr (os_log may be
// off), then throw it as usual
extern void objc_exception_throw(id exception) __attribute__((noreturn));
static void shim_print_cfstring(const char* label, CFStringRef s)
{
	char buf[1024] = "(null)";
	if (s)
		CFStringGetCString(s, buf, sizeof(buf), kCFStringEncodingUTF8);
	char line[1200];
	int n = snprintf(line, sizeof(line), "simshim: exception %s: %s\n", label, buf);
	write(2, line, n);
}
static void shim_objc_exception_throw(id exception) __attribute__((noreturn));
static void shim_objc_exception_throw(id exception)
{
	// any object can be thrown (CIBarcode throws an NSError and catches it itself): ask only what it answers, else
	// the hook's own "unrecognized selector" exception escapes the thrower's @catch and kills the app
	CFStringRef (*msg)(id, SEL) = (CFStringRef (*)(id, SEL)) objc_msgSend;
	SEL nameSel = sel_registerName("name"), reasonSel = sel_registerName("reason");
	Class cls = exception ? object_getClass(exception) : NULL;
	if (cls && class_respondsToSelector(cls, nameSel) && class_respondsToSelector(cls, reasonSel))
	{
		shim_print_cfstring("name", msg(exception, nameSel));
		shim_print_cfstring("reason", msg(exception, reasonSel));
	}
	else
	{
		char line[256];
		int n = snprintf(line, sizeof(line), "simshim: exception object of class %s\n", cls ? class_getName(cls) : "nil");
		write(2, line, n);
	}
	void* frames[48];
	int n = backtrace(frames, 48);
	for (int i = 0; i < n; i++)
	{
		Dl_info info;
		char line[512];
		int len;
		if (dladdr(frames[i], &info) && info.dli_fname)
			len = snprintf(line, sizeof(line), "simshim:   %p %s+%#lx (%s+%#lx)\n", frames[i], strrchr(info.dli_fname, '/') ? strrchr(info.dli_fname, '/') + 1 : info.dli_fname,
				(unsigned long) ((char*) frames[i] - (char*) info.dli_fbase), info.dli_sname ? info.dli_sname : "?", info.dli_saddr ? (unsigned long) ((char*) frames[i] - (char*) info.dli_saddr) : 0);
		else
			len = snprintf(line, sizeof(line), "simshim:   %p\n", frames[i]);
		write(2, line, len);
	}
	SHIM_REAL(objc_exception_throw)(exception);
	__builtin_unreachable();
}
DYLD_INTERPOSE(shim_objc_exception_throw, objc_exception_throw)

// With os_log disabled (OS_ACTIVITY_MODE=disable, there is no logd), os_state_add_handler
// returns 0 and BaseBoard's BSLogAddStateCaptureBlockWithTitle returns nil, which SpringBoard
// adds to a set (PaperBoardUI) and crashes. Hand out dummy handles instead.
typedef uint64_t os_state_handle_t;
extern os_state_handle_t os_state_add_handler(dispatch_queue_t queue, void* block);
extern void os_state_remove_handler(os_state_handle_t handle);
#define SHIM_STATE_HANDLE_BASE 0x7a000000ULL
// x86Sim (Speed 24, diagnostics): X86SIM_STATEDUMP=<dir> in a job's environment (X86SIM_JOBENV) keeps its
// state-capture handlers (what sysdiagnose collects: RunningBoard's assertions and process states, ...); creating
// <dir>/req runs them all (every 5 s while it exists) and writes each one's title and data (a binary plist holding a
// description string; `strings` reads it) to <dir>/<pid>.<n>. <dir> must not be in the prefix overlay (the guest
// caches the miss): use a guest path into the device data, e.g. /Volumes/SystemRoot<data>/tmp/x86sim-state.
struct shim_state_hints { uint32_t version; const char* requestor; uint32_t api; uint32_t reason; };
struct shim_state_data { uint32_t type; uint32_t size; char decoder[96]; char title[64]; uint8_t data[]; };
typedef struct shim_state_data* (^shim_state_block)(struct shim_state_hints*);
static struct { dispatch_queue_t q; shim_state_block b; } shim_state[64];
static int shim_nstate;
static void shim_state_run(void* ctx)
{
	char req[512];
	snprintf(req, sizeof req, "%s/req", (const char*) ctx);
	if (access(req, F_OK))
		return;
	for (int i = 0; i < shim_nstate; i++)
		dispatch_async(shim_state[i].q ? shim_state[i].q : dispatch_get_global_queue(0, 0), ^{
			struct shim_state_hints h = { 1, "x86sim", 1, 1 };
			struct shim_state_data* d = shim_state[i].b(&h);
			if (!d)
				return;
			char p[512];
			snprintf(p, sizeof p, "%s/%d.%d", (const char*) ctx, getpid(), i);
			int fd = open(p, O_WRONLY | O_CREAT | O_TRUNC, 0644);
			if (fd >= 0) { dprintf(fd, "%.64s\n", d->title); write(fd, d->data, d->size); close(fd); }
			free(d);
		});
}
static void shim_state_keep(dispatch_queue_t queue, void* block)
{
	static dispatch_source_t timer;
	const char* dir = getenv("X86SIM_STATEDUMP");
	if (!dir || shim_nstate >= 64)
		return;
	shim_state[shim_nstate].q = queue;
	shim_state[shim_nstate].b = Block_copy((shim_state_block) block);
	shim_nstate++;
	if (!timer) {
		timer = dispatch_source_create(DISPATCH_SOURCE_TYPE_TIMER, 0, 0, dispatch_get_global_queue(0, 0));
		dispatch_set_context(timer, strdup(dir));
		dispatch_source_set_event_handler_f(timer, shim_state_run);
		dispatch_source_set_timer(timer, dispatch_time(DISPATCH_TIME_NOW, 5 * NSEC_PER_SEC), 5 * NSEC_PER_SEC, NSEC_PER_SEC);
		dispatch_resume(timer);
	}
}
static os_state_handle_t shim_os_state_add_handler(dispatch_queue_t queue, void* block)
{
	static uint64_t next = SHIM_STATE_HANDLE_BASE;
	os_state_handle_t h = SHIM_REAL(os_state_add_handler)(queue, block);
	shim_state_keep(queue, block);
	return h ? h : __atomic_add_fetch(&next, 1, __ATOMIC_RELAXED);
}
DYLD_INTERPOSE(shim_os_state_add_handler, os_state_add_handler)
static void shim_os_state_remove_handler(os_state_handle_t handle)
{
	if (handle <= SHIM_STATE_HANDLE_BASE || handle > SHIM_STATE_HANDLE_BASE + 0x1000000)
		SHIM_REAL(os_state_remove_handler)(handle);
}
DYLD_INTERPOSE(shim_os_state_remove_handler, os_state_remove_handler)

// x86Sim: with os_log disabled here (OS_ACTIVITY_MODE=disable, shim_quiet_os_log below) os_signpost_id_generate returns
// OS_SIGNPOST_ID_NULL, where Apple's simulator (signposts on) gives an id. Code keys work on that id, not only signposts:
// SpringBoard's _createProcessExecutionContextFromContext:entity: takes an app launch's signpost id from
// libapp_launch_measurement's alm_app_will_launch_with_details_and_metrics_payload (os_signpost_id_generate on
// com.apple.FrontBoard/AppLaunch) and hands it to the app in its UIApplicationSceneTransitionContext (signpostID);
// the app's UIKit passes it to alm_app_did_present_with_metrics_payload, which records the launch only for a non-zero
// id. With 0 the launch was never recorded, and MetricKit's finishExtendedLaunchMeasurement failed MXErrorDomain 5
// (alm 6, no launch measured) where Apple's answers 4 (unknown task; sdkcov func:MetricKit). Give an id the way
// libtrace does when signposts are on (a process-wide counter); emitting with it stays a no-op while os_log is off.
// (With OS_ACTIVITY_MODE=disable os_log_create itself hands out OS_LOG_DISABLED, so that log gets ids too.)
typedef uint64_t shim_signpost_id_t;
extern shim_signpost_id_t os_signpost_id_generate(void* log);
static shim_signpost_id_t shim_os_signpost_id_generate(void* log)
{
	static shim_signpost_id_t next;
	shim_signpost_id_t id = SHIM_REAL(os_signpost_id_generate)(log);
	if (id)
		return id;
	const char* m = getenv("OS_ACTIVITY_MODE");
	if (!m || strcmp(m, "disable"))
		return id;
	return __atomic_add_fetch(&next, 1, __ATOMIC_RELAXED);
}
DYLD_INTERPOSE(shim_os_signpost_id_generate, os_signpost_id_generate)

// BaseBoard's BSPathExistsOnSystemPartition(path): [path stringByStandardizingPath] hasPrefix BSSystemRootDirectory()
// (IPHONE_SIMULATOR_ROOT). On a Mac the runtime is a cryptex mounted under /private/var/run/com.apple.security.cryptexd/
// mnt/..., and standardizing drops the /private, so no path is ever "on the system partition" in Apple's simulator.
// Here the root has no /private and every runtime binary was: FrontBoard's FBServiceClientAuthenticator then let any
// system daemon through its "system partition" credential (e.g. SpringBoard's CFUserNotification server took
// mobiletimerd's AlarmKit prompt that Apple's refuses, FBServiceClientAuthenticatorErrorDomain 13). Answer as Apple's.
// (BaseBoard is referenced weakly and looked up at run time: -Wl,-U in mac-build-arm64-shims.sh.)
extern bool BSPathExistsOnSystemPartition(const void* path) __attribute__((weak_import));
static bool shim_BSPathExistsOnSystemPartition(const void* path) { (void) path; return false; }
DYLD_INTERPOSE(shim_BSPathExistsOnSystemPartition, BSPathExistsOnSystemPartition)

// Diagnostics: log failing sqlite3_open_v2 calls (path, result, message, errno)
static int shim_sqlite3_open_v2(const char* filename, sqlite3** db, int flags, const char* vfs)
{
	int rc = SHIM_REAL(sqlite3_open_v2)(filename, db, flags, vfs);
	if (rc != SQLITE_OK)
	{
		char line[1200];
		int n = snprintf(line, sizeof(line), "simshim: sqlite3_open_v2(%s, flags %#x, vfs %s) -> %d %s errno %d\n",
			filename, flags, vfs ? vfs : "-", rc, db && *db ? sqlite3_errmsg(*db) : "?", db && *db ? sqlite3_system_errno(*db) : 0);
		write(2, line, n);
	}
	return rc;
}
DYLD_INTERPOSE(shim_sqlite3_open_v2, sqlite3_open_v2)

// Sandbox extensions: the simulator's libsystem_sandbox issues them through __mac_syscall("Sandbox"), which
// Darling does not implement (ENOSYS), and nothing is sandboxed here anyway. Issue opaque tokens and accept any
// token. Without them PosterBoard could not hand poster paths to its extensions ("cannot extend access ...
// sandbox errno=78") and drew no wallpaper.
extern char* sandbox_extension_issue_file(const char*, const char*, uint32_t);
extern char* sandbox_extension_issue_file_to_process(const char*, const char*, uint32_t, audit_token_t);
extern char* sandbox_extension_issue_file_to_process_by_pid(const char*, const char*, uint32_t, pid_t);
extern char* sandbox_extension_issue_file_to_self(const char*, const char*, uint32_t);
extern char* sandbox_extension_issue_generic(const char*, uint32_t);
extern char* sandbox_extension_issue_generic_to_process(const char*, uint32_t, audit_token_t);
extern char* sandbox_extension_issue_generic_to_process_by_pid(const char*, uint32_t, pid_t);
extern char* sandbox_extension_issue_mach(const char*, const char*, uint32_t);
extern char* sandbox_extension_issue_mach_to_process(const char*, const char*, uint32_t, audit_token_t);
extern char* sandbox_extension_issue_mach_to_process_by_pid(const char*, const char*, uint32_t, pid_t);
extern char* sandbox_extension_issue_iokit_registry_entry_class(const char*, const char*, uint32_t);
extern char* sandbox_extension_issue_iokit_registry_entry_class_to_process(const char*, const char*, uint32_t, audit_token_t);
extern char* sandbox_extension_issue_iokit_registry_entry_class_to_process_by_pid(const char*, const char*, uint32_t, pid_t);
extern int64_t sandbox_extension_consume(const char*);
extern int sandbox_extension_release(int64_t);
static char* fake_token(const char* cls, const char* what)
{
	char buf[1200];
	snprintf(buf, sizeof(buf), "x86sim-sandbox-extension;%s;%s", cls ? cls : "", what ? what : "");
	return strdup(buf);
}
#define SB_FILE(name, ...) static char* shim_##name(const char* cls, const char* path, uint32_t flags, ##__VA_ARGS__) { return fake_token(cls, path); } DYLD_INTERPOSE(shim_##name, name)
#define SB_GEN(name, ...) static char* shim_##name(const char* cls, uint32_t flags, ##__VA_ARGS__) { return fake_token(cls, NULL); } DYLD_INTERPOSE(shim_##name, name)
SB_FILE(sandbox_extension_issue_file)
SB_FILE(sandbox_extension_issue_file_to_process, audit_token_t t)
SB_FILE(sandbox_extension_issue_file_to_process_by_pid, pid_t p)
SB_FILE(sandbox_extension_issue_file_to_self)
SB_GEN(sandbox_extension_issue_generic)
SB_GEN(sandbox_extension_issue_generic_to_process, audit_token_t t)
SB_GEN(sandbox_extension_issue_generic_to_process_by_pid, pid_t p)
SB_FILE(sandbox_extension_issue_mach)
SB_FILE(sandbox_extension_issue_mach_to_process, audit_token_t t)
SB_FILE(sandbox_extension_issue_mach_to_process_by_pid, pid_t p)
SB_FILE(sandbox_extension_issue_iokit_registry_entry_class)
SB_FILE(sandbox_extension_issue_iokit_registry_entry_class_to_process, audit_token_t t)
SB_FILE(sandbox_extension_issue_iokit_registry_entry_class_to_process_by_pid, pid_t p)
static int64_t shim_sandbox_extension_consume(const char* token)
{
	if (!token) { errno = EINVAL; return -1; }
	static int64_t next = 1;
	return __atomic_fetch_add(&next, 1, __ATOMIC_RELAXED);
}
DYLD_INTERPOSE(shim_sandbox_extension_consume, sandbox_extension_consume)
static int shim_sandbox_extension_release(int64_t handle) { return 0; }
DYLD_INTERPOSE(shim_sandbox_extension_release, sandbox_extension_release)

// x86Sim: no Metal here. IconFoundation's -[IFConcreteImage ICRIconLayer] (and CALayer, which calls it) builds the icon layer natively
// (ICRIconLayer: needs an RBDevice, i.e. Metal, and the image's layer data, which iconservicesagent cannot
// produce with its software renderer: "layer data size zero", TextureIOError.usingSoftwareRenderer), else nil.
// SpringBoard's home screen asks for native layers only (SBHGetIconLayerFromIconServicesImage without the
// CGImage-fallback option), so every icon loaded asynchronously after a cache miss stayed a gray placeholder
// (only icons served synchronously from a warm cache, which go the UIImage path, had colour). Fall back to a
// plain CALayer with the flat CGImage as contents, as SBHGetIconLayerFromIconServicesImage itself does with
// that option.
static IMP shim_ifimage_calayer_orig;
static id shim_ifimage_calayer(id self, SEL sel)
{
	id layer = ((id (*)(id, SEL)) shim_ifimage_calayer_orig)(self, sel);
	static int n;
	if (n++ < 3) { char b[160]; int k = snprintf(b, sizeof b, "simshim: IFConcreteImage ICRIconLayer -> %p\n", (void*) layer); write(2, b, k); }
	if (layer)
		return layer;
	void* image = ((void* (*)(id, SEL)) objc_msgSend)(self, sel_registerName("CGImage"));
	Class ca = objc_getClass("CALayer");
	if (!image || !ca)
		return nil;
	// off the main thread CA aborts on an implicit transaction: use an explicit background one, as
	// SBHGetIconLayerFromIconServicesImage does
	Class tx = objc_getClass("CATransaction");
	bool bg = !pthread_main_np() && tx;
	if (bg) {
		((void (*)(Class, SEL)) objc_msgSend)(tx, sel_registerName("begin"));
		if (class_respondsToSelector(object_getClass((id) tx), sel_registerName("activateBackground:")))
			((void (*)(Class, SEL, BOOL)) objc_msgSend)(tx, sel_registerName("activateBackground:"), YES);
	}
	layer = ((id (*)(Class, SEL)) objc_msgSend)(ca, sel_registerName("layer"));
	((void (*)(id, SEL, id)) objc_msgSend)(layer, sel_registerName("setContents:"), (id) image);
	double scale = ((double (*)(id, SEL)) objc_msgSend)(self, sel_registerName("scale"));
	if (scale > 0)
		((void (*)(id, SEL, double)) objc_msgSend)(layer, sel_registerName("setContentsScale:"), scale);
	if (bg)
		((void (*)(Class, SEL)) objc_msgSend)(tx, sel_registerName("commit"));
	return layer;
}
static void shim_ifimage_added(const struct mach_header* mh, intptr_t slide)
{
	if (shim_ifimage_calayer_orig)
		return;
	Class c = objc_getClass("IFConcreteImage");
	Method m = c ? class_getInstanceMethod(c, sel_registerName("ICRIconLayer")) : NULL;
	if (!m)
		return;
	shim_ifimage_calayer_orig = method_setImplementation(m, (IMP) shim_ifimage_calayer);
	write(2, "simshim: hooked IFConcreteImage ICRIconLayer\n", 45);
}
__attribute__((constructor)) static void shim_ifimage_init(void)
{
	_dyld_register_func_for_add_image(shim_ifimage_added);
}

// UIScreen.maximumFramesPerSecond at the display's rate. UIKit takes it from the display mode's refresh rate, and an
// internal display has one fixed mode, whose rate the simulator's QuartzCore gives as 60 whatever rate SimFramebuffer's
// mode has: on a 120 Hz device CADisplayLink ran at 120 Hz while an app that asks the screen for its rate drew at 60.
// Answered here from the display's own rate, for the main screen. This is the step behind the public getter, so UIKit's
// 60 for apps of an old SDK stays, and nothing of CADisplay's changes.
static long (*shim_maxfps_orig)(id, SEL);
static long shim_fps_of(double period) { return period > 0.001 && period < 1 ? (long) (1 / period + 0.5) : 0; }   // 0: no rate
static long shim_maxfps(id self, SEL cmd)
{
	Class screen = objc_getClass("UIScreen"), display = objc_getClass("CADisplay");
	if (display && self == ((id (*)(Class, SEL)) objc_msgSend)(screen, sel_registerName("mainScreen"))) {
		id d = ((id (*)(Class, SEL)) objc_msgSend)(display, sel_registerName("mainDisplay"));
		long fps = d ? shim_fps_of(((double (*)(id, SEL)) objc_msgSend)(d, sel_registerName("refreshRate"))) : 0;
		if (fps)
			return fps;
	}
	return shim_maxfps_orig(self, cmd);
}
static void shim_maxfps_added(const struct mach_header* mh, intptr_t slide)
{
	if (shim_maxfps_orig)
		return;
	Class c = objc_getClass("UIScreen");
	Method m = c ? class_getInstanceMethod(c, sel_registerName("_maximumFramesPerSecond")) : NULL;
	if (!m)
		return;
	shim_maxfps_orig = (long (*)(id, SEL)) method_getImplementation(m);
	method_setImplementation(m, (IMP) shim_maxfps);
}
__attribute__((constructor)) static void shim_maxfps_init(void)
{
	_dyld_register_func_for_add_image(shim_maxfps_added);
}

// x86Sim: watchOS face snapshots. At every boot ClockFace has nanotimekitd's NTKFaceSnapshotService render the face
// gallery (~150 faces and variants; nothing is persisted across boots on this platform). Most gallery faces carry
// complications of apps the watchOS simulator runtime ships only as localization stubs (no executable: Heart Rate,
// Activity, World Clock, Timer, Mind, Weather), so chronod has no extension for them, the widget scene never gets live
// content, and each such complication waits out its content confirmation: 5 s (ensureContentWithTimeout:) + 10 s
// (prepareForSnapshotWithTimeout:, +[NTKWidgetRichComplicationView _widgetSnapshotTimeout]) per face, then renders
// empty anyway. The pass took ~37 min, and all that time the service stayed dirty (an XPC transaction) at 35-260 MB
// PSS (each render faults ~150-200 MB of dyld cache / AOT image back in), and relaunched at once when reclaimed.
// For a widget whose extension the host's CHSWidgetExtensionProvider does not know, the same calls run with a 50 ms
// timeout: the same empty complication, ~0.2-0.5 s per face, the pass is done in ~2-3 min and the idle service exits.
// Widgets of installed extensions keep their timeouts. X86SIM_CHUIS_FAST=0: off.
#if TARGET_OS_WATCH
static void (*shim_chuis_ensure_orig)(id, SEL, double, void*);
static void (*shim_chuis_snap_orig)(id, SEL, double, id, void*);
static void (*shim_chuis_prep_orig)(id, SEL, double, void*);
static Ivar shim_chuis_prov, shim_chuis_widget;
static double shim_chuis_timeout(id self, double t)
{
	id prov = shim_chuis_prov ? object_getIvar(self, shim_chuis_prov) : nil;
	id w = shim_chuis_widget ? object_getIvar(self, shim_chuis_widget) : nil;
	id ident = w ? ((id (*)(id, SEL)) objc_msgSend)(w, sel_registerName("extensionIdentity")) : nil;
	if (!prov || !ident || t <= 0.05)
		return t;
	id ext = ((id (*)(id, SEL, id)) objc_msgSend)(prov, sel_registerName("widgetExtensionForExtensionIdentity:"), ident);
	return ext ? t : 0.05;
}
static void shim_chuis_ensure(id self, SEL sel, double t, void* completion)
{
	shim_chuis_ensure_orig(self, sel, shim_chuis_timeout(self, t), completion);
}
static void shim_chuis_snap(id self, SEL sel, double t, id queue, void* completion)
{
	shim_chuis_snap_orig(self, sel, shim_chuis_timeout(self, t), queue, completion);
}
static void shim_chuis_prep(id self, SEL sel, double t, void* completion)
{
	shim_chuis_prep_orig(self, sel, shim_chuis_timeout(self, t), completion);
}
static void shim_chuis_added(const struct mach_header* mh, intptr_t slide)
{
	static bool done;
	Class h = objc_getClass("CHUISWidgetHostViewController"), wh = objc_getClass("CHUISWatchComplicationsWidgetHostViewController");
	if (done || !h || !wh)
		return;
	done = true;
	shim_chuis_prov = class_getInstanceVariable(h, "_extensionProvider");
	shim_chuis_widget = class_getInstanceVariable(h, "_widget");
	if (!shim_chuis_prov || !shim_chuis_widget)
		return;
	Method m;
	if ((m = class_getInstanceMethod(h, sel_registerName("ensureContentWithTimeout:completion:"))))
		shim_chuis_ensure_orig = (void*) method_setImplementation(m, (IMP) shim_chuis_ensure);
	if ((m = class_getInstanceMethod(h, sel_registerName("snapshotContentWithTimeout:queue:completion:"))))
		shim_chuis_snap_orig = (void*) method_setImplementation(m, (IMP) shim_chuis_snap);
	if ((m = class_getInstanceMethod(wh, sel_registerName("prepareForSnapshotWithTimeout:completion:"))))
		shim_chuis_prep_orig = (void*) method_setImplementation(m, (IMP) shim_chuis_prep);
}
__attribute__((constructor)) static void shim_chuis_init(void)
{
	const char* e = getenv("X86SIM_CHUIS_FAST");
	if (!(e && *e == '0'))
		_dyld_register_func_for_add_image(shim_chuis_added);
}
#endif

// x86Sim Platforms 1: tvOS system sleep. PineBoard's sleep (power button held, Settings > Sleep Now, the idle timer) runs
// -[PBPowerManager sleepSystemWithReason:completion:]: its own will-sleep step sends HDMI-CEC standby through
// +[PBExternalControlSystem sendAction:withCompletion:] and then cycles the display mode for sleep, and neither ever
// answers here (no HDMI sink, no CEC). The power state stayed "going down to sleep" (2), PineBoard's hot-black window
// covered the screen, and every wake was refused ("Unable to wake device for launch ... (wake failed)", power manager
// error 8001): a black TV until the device was restarted. The simulator has no TV to put in standby: the request
// completes at once as declined (NO, nil) and the system stays awake. X86SIM_TV_SLEEP=1 keeps PineBoard's own.
static void shim_pb_sleep(id self, SEL sel, unsigned long reason, void (^completion)(BOOL, id))
{
	(void) self; (void) sel;
	char b[120];
	int k = snprintf(b, sizeof b, "simshim: PineBoard sleep request (reason %lu) declined: no TV to put in standby\n", reason);
	write(2, b, k);
	if (completion)
		completion(NO, nil);
}
static void shim_pb_added(const struct mach_header* mh, intptr_t slide)
{
	static bool done;
	if (done)
		return;
	Class c = objc_getClass("PBPowerManager");
	Method m = c ? class_getInstanceMethod(c, sel_registerName("sleepSystemWithReason:completion:")) : NULL;
	if (!m)
		return;
	done = true;
	method_setImplementation(m, (IMP) shim_pb_sleep);
	write(2, "simshim: hooked PBPowerManager sleepSystemWithReason:completion:\n", 65);
}
// x86Sim Platforms 2 (visionOS): wakeboardd (the compositor) opens the named semaphore "wakeboardd.first-boot" and,
// when it has no count (the first wakeboardd since the device booted), keeps the display "pulsing until system shell
// (backboardd) comes up". Here that never ended: its real-time render loop never started, so backboardd's compositor
// layer timed out every 10 s (com.apple.compositor.layer -1000) and nothing was ever drawn. The semaphore is given its
// count before wakeboardd looks, as on its later starts. X86SIM_XR_PULSE=1 keeps the first-boot pulse.
// DEBUG (Platforms 2): log compositor-layer errors with their userInfo (the underlying error a -1000 wraps)
static id (*orig_err)(id, SEL, id, long, id);
static id dbg_err(id cls, SEL sel, id domain, long code, id info)
{
	if (code == -1000 && info) {
		id d = ((id (*)(id, SEL))objc_msgSend)(info, sel_registerName("description"));
		const char* c = d ? ((const char* (*)(id, SEL))objc_msgSend)(d, sel_registerName("UTF8String")) : "?";
		fprintf(stderr, "simshim: -1000 userInfo: %s\n", c);
	}
	return orig_err(cls, sel, domain, code, info);
}

static id (*orig_nst)(id, SEL, id);
static id dbg_nst(id self, SEL sel, id desc)
{
	id r = orig_nst(self, sel, desc);
	fprintf(stderr, "simshim: MTLSimDevice newSharedTextureWithDescriptor -> %p\n", (void*)r);
	return r;
}
static id (*orig_tinit)(id, SEL, id, unsigned long, void*, unsigned long, void*, id, id, BOOL);
static id dbg_tinit(id self, SEL sel, id desc, unsigned long fmt, void* surf, unsigned long plane, void* ref, id heap, id dev, BOOL shareable)
{
	id r = orig_tinit(self, sel, desc, fmt, surf, plane, ref, heap, dev, shareable);
	fprintf(stderr, "simshim: MTLSimTexture init iosurface %p plane %lu ref %p shareable %d -> %p\n", surf, plane, ref, shareable, (void*)r);
	return r;
}
static void dbg_add_image(const struct mach_header* mh, intptr_t slide)
{
	(void)mh; (void)slide;
	static int done;
	Class d = objc_getClass("MTLSimDevice"), t = objc_getClass("MTLSimTexture");
	if (done || !d || !t) return;
	done = 1;
	Method m = class_getInstanceMethod(d, sel_registerName("newSharedTextureWithDescriptor:"));
	if (m) orig_nst = (void*)method_setImplementation(m, (IMP)dbg_nst);
	m = class_getInstanceMethod(t, sel_registerName("initWithDescriptor:decompressedPixelFormat:iosurface:plane:textureRef:heap:device:shareable:"));
	if (m) orig_tinit = (void*)method_setImplementation(m, (IMP)dbg_tinit);
	fprintf(stderr, "simshim: MTLSimDriver debug hooks %p %p\n", (void*)orig_nst, (void*)orig_tinit);
}

// Platforms 2 debug (X86SIM_XR_EVLOG=1): shared event handles as they cross processes
static id (*ev_initcoder_orig)(id, SEL, id);
static id (*ev_open_orig)(id, SEL, id);
static id (*ev_newhandle_orig)(id, SEL);
static uint32_t ev_port(id h) { return h ? ((uint32_t (*)(id, SEL)) objc_msgSend)(h, sel_registerName("eventPort")) : 0; }
static id ev_initcoder(id self, SEL sel, id coder)
{
	id r = ev_initcoder_orig(self, sel, coder);
	fprintf(stderr, "simshim: event handle decoded: port %#x (%p)\n", ev_port(r), (void*) r);
	return r;
}
static id ev_open(id self, SEL sel, id h)
{
	id r = ev_open_orig(self, sel, h);
	fprintf(stderr, "simshim: newSharedEventWithHandle %p port %#x -> %p\n", (void*) h, ev_port(h), (void*) r);
	if (!h) {
		id st = ((id (*)(id, SEL)) objc_msgSend)((id) objc_getClass("NSThread"), sel_registerName("callStackSymbols"));
		id d = ((id (*)(id, SEL)) objc_msgSend)(st, sel_registerName("description"));
		fprintf(stderr, "%s\n", ((const char* (*)(id, SEL)) objc_msgSend)(d, sel_registerName("UTF8String")));
	}
	return r;
}
static id ev_newhandle(id self, SEL sel)
{
	id r = ev_newhandle_orig(self, sel);
	fprintf(stderr, "simshim: event %p newSharedEventHandle -> %p port %#x\n", (void*) self, (void*) r, ev_port(r));
	return r;
}
static void ev_added(const struct mach_header* mh, intptr_t slide)
{
	(void) mh; (void) slide;
	static bool h1, h2, h3;
	Class hc = objc_getClass("MTLSharedEventHandle"), dc = objc_getClass("MTLSimDevice"), ec = objc_getClass("MTLSimSharedEvent");
	Method m;
	if (!h1 && hc && (m = class_getInstanceMethod(hc, sel_registerName("initWithCoder:")))) { h1 = true; ev_initcoder_orig = (void*) method_setImplementation(m, (IMP) ev_initcoder); }
	if (!h2 && dc && (m = class_getInstanceMethod(dc, sel_registerName("newSharedEventWithHandle:")))) { h2 = true; ev_open_orig = (void*) method_setImplementation(m, (IMP) ev_open); }
	if (!h3 && ec && (m = class_getInstanceMethod(ec, sel_registerName("newSharedEventHandle")))) { h3 = true; ev_newhandle_orig = (void*) method_setImplementation(m, (IMP) ev_newhandle); }
}
__attribute__((constructor)) static void shim_ev_init(void)
{
	if (getenv("X86SIM_XR_EVLOG")) _dyld_register_func_for_add_image(ev_added);
}

// x86Sim: Metal libraries built for a device. x86Sim runs device builds (.ipa, .xcarchive, a device .app): their
// precompiled metallibs (Rive's in Duolingo, Unity's, an app's default.metallib) hold AIR with a device triple
// (air64-apple-ios<version>). The simulator runtime's compiler takes only a "-simulator" triple:
// MTLCompilerObject::readModuleFromBinaryRequest (MTLCompiler.framework) fails every function of such a library with
// "Target OS is incompatible: library was not compiled for the simulator", so the app's pipelines are never made and
// what they draw stays empty. On Apple's simulator the app would have been rebuilt for the simulator target, which
// changes the triple and nothing else in the AIR. The same compiler function first applies the library's override
// triple (-[_MTLLibrary setOverrideTriple:], MTLLibraryData's overrideTriple), so a library whose metallib header does
// not say it was built for a simulator gets this platform's simulator triple, the version taken from the header (older
// metallibs, format 2.4 and before, record no target: the platform's minimum is used). A library the app gave an
// override triple itself, and libraries already built for a simulator, are left as they are.
// X86SIM_METAL_RETARGET=0: off. X86SIM_METAL_RETARGET=log: also log every library it looks at.
#if TARGET_OS_TV
#define SHIM_AIR_OS "tvos"
#define SHIM_AIR_MIN "13.0.0"
#elif TARGET_OS_WATCH
#define SHIM_AIR_OS "watchos"
#define SHIM_AIR_MIN "6.0.0"
#elif TARGET_OS_VISION
#define SHIM_AIR_OS "xros"
#define SHIM_AIR_MIN "1.0.0"
#else
#define SHIM_AIR_OS "ios"
#define SHIM_AIR_MIN "13.0.0"
#endif
// visionOS device builds record their own target (0x8b), past the range of the other device platforms
#if TARGET_OS_VISION
#define SHIM_AIR_XROS_DEVICE(os) ((os) == 0x8b)
#else
#define SHIM_AIR_XROS_DEVICE(os) false
#endif
static id (*shim_mtllib_init_orig)(id, SEL, void*, id);
static int shim_mtllib_log;
// The metallib header's target OS byte (offset 11): 0 = not recorded, else 0x80 | the LC_BUILD_VERSION platform:
// 0x81-0x86 = macOS, iOS, tvOS, watchOS, bridgeOS, Mac Catalyst; 0x87-0x89 = the iOS, tvOS and watchOS simulators;
// 0x8b / 0x8c = visionOS and its simulator (taken as a device target only in visionOS's build). Returns false when the
// library needs no override (a simulator target, or a header this does not know).
static bool shim_mtllib_triple(id lib, char* out, size_t n, unsigned* target)
{
	*target = 0xff;
	id data = class_respondsToSelector(object_getClass(lib), sel_registerName("libraryDataContents"))
		? ((id (*)(id, SEL)) objc_msgSend)(lib, sel_registerName("libraryDataContents")) : nil;
	if (!data)
		return false;
	const uint8_t* h = NULL;
	size_t len = 0;
	dispatch_data_t map = NULL;
	if (class_respondsToSelector(object_getClass(data), sel_registerName("bytes"))) {
		h = ((const void* (*)(id, SEL)) objc_msgSend)(data, sel_registerName("bytes"));
		len = ((size_t (*)(id, SEL)) objc_msgSend)(data, sel_registerName("length"));
	} else {
		const void* p = NULL;
		map = dispatch_data_create_map((dispatch_data_t) data, &p, &len);
		h = p;
	}
	bool ok = false;
	if (h && len >= 16 && memcmp(h, "MTLB", 4) == 0) {
		unsigned os = h[11], major = h[12] | h[13] << 8, minor = h[14] | h[15] << 8;
		*target = os;
		if (os == 0 || (os >= 0x81 && os <= 0x86) || SHIM_AIR_XROS_DEVICE(os)) {
			if (os == 0 || major == 0)
				snprintf(out, n, "air64-apple-" SHIM_AIR_OS SHIM_AIR_MIN "-simulator");
			else
				snprintf(out, n, "air64-apple-" SHIM_AIR_OS "%u.%u.0-simulator", major, minor);
			ok = true;
		}
	}
	if (map)
		dispatch_release(map);
	return ok;
}
static id shim_mtllib_init(id self, SEL sel, void* container, id device)
{
	self = shim_mtllib_init_orig(self, sel, container, device);
	if (!self)
		return self;
	SEL ot = sel_registerName("overrideTriple");
	if (((id (*)(id, SEL)) objc_msgSend)(self, ot))
		return self;  // the app chose one
	if (class_respondsToSelector(object_getClass(self), sel_registerName("isStub"))
		&& ((BOOL (*)(id, SEL)) objc_msgSend)(self, sel_registerName("isStub")))
		return self;
	char triple[96];
	unsigned target;
	if (!shim_mtllib_triple(self, triple, sizeof triple, &target)) {
		if (shim_mtllib_log)
			fprintf(stderr, "simshim: Metal library %p: target %#x, left as it is\n", (void*) self, target);
		return self;
	}
	id s = ((id (*)(Class, SEL, const char*)) objc_msgSend)(objc_getClass("NSString"), sel_registerName("stringWithUTF8String:"), triple);
	((void (*)(id, SEL, id)) objc_msgSend)(self, sel_registerName("setOverrideTriple:"), s);
	static int n;
	if (shim_mtllib_log || n++ < 3)
		fprintf(stderr, "simshim: Metal library %p built for a device (target %#x): override triple %s\n", (void*) self, target, triple);
	return self;
}
// The Metal hooks go in once their class is there: from dyld's add-image callback, or after a dlopen (shim_metal_dlopen).
// Installed at most once (a second method_setImplementation would make the hook call itself): the flag is taken
// atomically, as a dlopen on another thread can race the callback.
static bool shim_mtllib_on, shim_mtllib_done;
static void shim_mtllib_added(const struct mach_header* mh, intptr_t slide)
{
	(void) mh; (void) slide;
	if (__atomic_load_n(&shim_mtllib_done, __ATOMIC_ACQUIRE))
		return;
	Class c = objc_getClass("_MTLLibrary");
	Method m = c ? class_getInstanceMethod(c, sel_registerName("initWithLibraryContainer:device:")) : NULL;
	if (!m || !class_getInstanceMethod(c, sel_registerName("setOverrideTriple:")))
		return;
	if (__atomic_exchange_n(&shim_mtllib_done, true, __ATOMIC_ACQ_REL))
		return;
	// the original first: once the hook is visible another thread may call it
	shim_mtllib_init_orig = (void*) method_getImplementation(m);
	method_setImplementation(m, (IMP) shim_mtllib_init);
}
__attribute__((constructor)) static void shim_mtllib_setup(void)
{
	const char* e = getenv("X86SIM_METAL_RETARGET");
	if (e && strcmp(e, "0") == 0)
		return;
	shim_mtllib_log = e && strcmp(e, "log") == 0;
	shim_mtllib_on = true;
	_dyld_register_func_for_add_image(shim_mtllib_added);
}

// isim (native arm64): two patches libarm64jit applied in every process under the JIT (linux/arm64jit/objc.cpp,
// sim_service_patches). Natively there is no JIT to apply them, so they're made here, in-process, from dyld's
// add-image callback (the libraries are in the shared cache, whose text is a private mapping). Only natively: under
// the JIT these images are already patched there. Same switches as the JIT's.
//
// 1. Speed 5: -[_BKSHIDUISensorOverseer _connectionLock_connectToRemoteServiceIfNeeded] -> nil. The simulator
//    backboardd has no UI sensor server, so BoardServices invalidates SpringBoard's connection. If that invalidation
//    wins the race against -remoteTarget, SpringBoard aborts (brk, "we must have a remote target"). The method is
//    objc_direct, so it can't be swizzled: its prologue becomes "mov x0, #0; ret", the result it ends up with on a Mac
//    as well. It is found by its first 9 instructions (one hit per 27.x BackBoardServices), else at the iOS offset;
//    either way the prologue is checked. X86SIM_A64_UISENSOR=1 leaves it alone.
// 2. Issue #333: RB::ImageProvider::wait_for_phase()'s GPU deadline (RenderBox.__TEXT,__const {phase2 250, gpu 2000,
//    cpu 5000} ms) -> 30000 ms. A cold shader compile (Metal through mtlvk) can take longer than 2 s, and then
//    SwiftUI.ImageRenderer returns a blank image. The table is found through the unique ms->ns deadline sequence that
//    loads it, and all three values are checked. X86SIM_A64_RB_TIMEOUT_MS=<ms> sets the deadline; 0 leaves it alone.
static void shim_patch_bks_ui_sensor(const struct mach_header* mh)
{
	static const uint32_t sig[] = {0xd102c3ffu, 0xa9075ff8u, 0xa90857f6u, 0xa9094ff4u, 0xa90a7bfdu,
	                               0x910283fdu, 0xb4000000u, 0xaa0003f3u, 0x91004000u};
	static const uint32_t mask[] = {~0u, ~0u, ~0u, ~0u, ~0u, ~0u, 0xff00001fu, ~0u, ~0u};
	const size_t kn = sizeof sig / sizeof sig[0];
	unsigned long size = 0;
	const uint32_t* text = (const uint32_t*) getsectiondata((const struct mach_header_64*) mh, "__TEXT", "__text", &size);
	const uint32_t* hit = NULL;
	int hits = 0;
	for (unsigned long i = 0; text && i + kn <= size / 4; i++) {
		size_t k = 0;
		while (k < kn && (text[i + k] & mask[k]) == sig[k])
			k++;
		if (k == kn) {
			hit = &text[i];
			hits++;
		}
	}
	uint32_t* fn = (uint32_t*) (hits == 1 ? hit : (const uint32_t*) ((const char*) mh + 0xb22c));
	if (fn[0] != 0xd102c3ffu) {  // sub sp, sp, #0xb0
		fprintf(stderr, "simshim: BKS UI sensor connect: prologue mismatch at %p (%#x, %d matches); not patched\n", (void*) fn, fn[0], hits);
		return;
	}
	const uint32_t nil_ret[2] = {0xd2800000u, 0xd65f03c0u};  // mov x0, #0; ret
	if (!shim_patch_bytes(fn, nil_ret, sizeof nil_ret))
		fprintf(stderr, "simshim: BKS UI sensor connect: mprotect %d; not patched\n", errno);
	else if (getenv("X86SIM_A64_STATS"))
		fprintf(stderr, "simshim: BKS UI sensor connect -> nil at %p\n", (void*) fn);
}

static void shim_patch_rb_timeout(const struct mach_header* mh)
{
	uint64_t timeout_ms = 30000;
	const char* e = getenv("X86SIM_A64_RB_TIMEOUT_MS");
	if (e) {
		long v = atol(e);
		if (v <= 0)
			return;
		timeout_ms = (uint64_t) v;
	}
	unsigned long tsize = 0, ssize = 0;
	const uint32_t* text = (const uint32_t*) getsectiondata((const struct mach_header_64*) mh, "__TEXT", "__text", &tsize);
	const uint8_t* seg = getsegmentdata((const struct mach_header_64*) mh, "__TEXT", &ssize);
	if (!text || !seg || tsize < 48)
		return;
	uintptr_t seg_lo = (uintptr_t) seg, seg_hi = seg_lo + ssize;
	uint64_t* hit = NULL;
	int hits = 0;
	for (unsigned long i = 9; i + 3 <= tsize / 4; i++) {
		const uint32_t* w = &text[i];
		// mov w8, #0x4240; movk w8, #0xf, lsl #16 (1_000_000 ns/ms); madd x8, x23, x8, x0
		if (w[0] != 0x52884808u || w[1] != 0x72a001e8u || w[2] != 0x9b0802e8u)
			continue;
		// adrp x9, ...; add x9, x9, #uimm (loads &gpu_timeout_ms), 9 and 8 instructions earlier
		uint32_t adrp = w[-9], add = w[-8];
		if ((adrp & 0x9f00001fu) != 0x90000009u || (add & 0xffc003ffu) != 0x91000129u)
			continue;
		int64_t imm21 = (int64_t) ((((adrp >> 5) & 0x7ffffu) << 2) | ((adrp >> 29) & 3u));
		int64_t sext = (int64_t) ((uint64_t) imm21 << 43) >> 43;
		uintptr_t page = ((uintptr_t) &w[-9] & ~(uintptr_t) 0xfff) + (uintptr_t) (sext * 4096);
		uintptr_t gpu = page + ((add >> 10) & 0xfffu);
		if ((gpu & 7u) || gpu < seg_lo + 8 || gpu + 16 > seg_hi)
			continue;
		const uint64_t* tbl = (const uint64_t*) (gpu - 8);
		if (tbl[0] != 250 || tbl[1] != 2000 || tbl[2] != 5000)
			continue;
		hit = (uint64_t*) gpu;
		hits++;
	}
	if (hits != 1) {
		fprintf(stderr, "simshim: RenderBox ImageProvider timeout: %d matches; not patched\n", hits);
		return;
	}
	uint64_t v[2] = {timeout_ms, hit[1] > timeout_ms ? hit[1] : timeout_ms};  // gpu, cpu (never lowered)
	if (!shim_patch_bytes(hit, v, sizeof v))
		fprintf(stderr, "simshim: RenderBox ImageProvider timeout: mprotect %d; not patched\n", errno);
	else if (getenv("X86SIM_A64_STATS"))
		fprintf(stderr, "simshim: RenderBox ImageProvider GPU timeout 2000 -> %llu ms at %p\n", (unsigned long long) timeout_ms, (void*) hit);
}

static void shim_native_added(const struct mach_header* mh, intptr_t slide)
{
	(void) slide;
	static bool bks_done, rb_done;
	if (bks_done && rb_done)
		return;
	const char* n = shim_image_name(mh);
	if (!n)
		return;
	size_t l = strlen(n);
	const char* bks = "/BackBoardServices.framework/BackBoardServices";
	const char* rb = "/RenderBox.framework/RenderBox";
	if (!bks_done && l >= strlen(bks) && !strcmp(n + l - strlen(bks), bks)) {
		bks_done = true;
		const char* e = getenv("X86SIM_A64_UISENSOR");
		if (!e || atoi(e) != 1)
			shim_patch_bks_ui_sensor(mh);
	} else if (!rb_done && l >= strlen(rb) && !strcmp(n + l - strlen(rb), rb)) {
		rb_done = true;
		shim_patch_rb_timeout(mh);
	}
}

__attribute__((constructor)) static void shim_native_setup(void)
{
	if (shim_native_arm64())
		_dyld_register_func_for_add_image(shim_native_added);
}

// x86Sim: colour attachments read in fragment shaders (framebuffer fetch) in device builds. Every iPhone GPU can read
// the render target, so a device build may do it without asking (Rive's renderer in a device build always does).
// The simulator runtime's compiler refuses such a function: MTLCompilerObject::runFragmentPasses passes a flag from
// the request (bit 29 of its header's word 1) to MTLCheckPixelFormatValidPass::checkPixelFormatValid, and without it
// formatIsValid fails an [[color(n)]] input with "reading from a rendertarget is not supported", so the pipeline is
// never made. x86Sim's GPU stand-in can read them: metal2vulkan takes the colour attachments' formats from the
// pipeline and reads them as input attachments (docs/METAL.md, "Render path"). In MTLCompiler that flag's load,
// ubfx w4, w8, #29, #1 between ldr w8, [x8, #4] and ldr x1, [x1, #0x30] (one place in iOS 27.2's), becomes
// mov w4, #1: the check of the formats themselves still runs. A compiler without that sequence is left unpatched.
// X86SIM_METAL_FBFETCH=0: off.
static void shim_mtlc_added(const struct mach_header* mh, intptr_t slide)
{
	(void) slide;
	static bool done;
	if (done)
		return;
	if (!shim_name_ends(shim_image_name(mh), "/MTLCompiler.framework/MTLCompiler"))
		return;
	done = true;
	unsigned long size = 0;
	uint32_t* text = (uint32_t*) getsectiondata((const struct mach_header_64*) mh, "__TEXT", "__text", &size);
	uint32_t* hit = NULL;
	int hits = 0;
	for (unsigned long i = 0; text && i + 3 <= size / 4; i++)
		if (text[i] == 0xb9400508u && text[i + 1] == 0x531d7504u && text[i + 2] == 0xf9401821u) {
			hit = &text[i + 1];
			hits++;
		}
	if (hits != 1) {
		fprintf(stderr, "simshim: MTLCompiler render-target read flag: %d matches, not patched\n", hits);
		return;
	}
	const uint32_t mov = 0x52800024u;  // mov w4, #1
	if (!shim_patch_bytes(hit, &mov, 4)) {
		fprintf(stderr, "simshim: MTLCompiler render-target read flag: mprotect %d\n", errno);
		return;
	}
	// The runtime's code is translated ahead of time, and the translator finds an AOT block to drop only by its first
	// instruction: invalidate from up to 4 KB before the patch, so the block holding it (it starts after the last
	// branch before it) is dropped too, not only blocks that start at the patched instruction.
	// (x86sim/dynarmic#7 makes the translator drop every block overlapping the range: then this goes back to 4 bytes)
	size_t back = (size_t) ((uintptr_t) hit - (uintptr_t) text);
	if (back > 4096)
		back = 4096;
	sys_icache_invalidate((char*) hit - back, back + 4);
	fprintf(stderr, "simshim: MTLCompiler allows colour attachment reads (framebuffer fetch)\n");
}
__attribute__((constructor)) static void shim_mtlc_setup(void)
{
	const char* e = getenv("X86SIM_METAL_FBFETCH");
	if (e && strcmp(e, "0") == 0)
		return;
	_dyld_register_func_for_add_image(shim_mtlc_added);
}

// x86Sim: a tier 2 device's argument buffer limits in the simulator's compiler. The simulator runtime's own
// check of a function's resources, in that compiler, caps the samplers and textures a function reaches through
// its argument buffers at 16 and 31, tier 1's limits on Apple2-3: Apple's simulator is tier 1. Those two totals count
// argument buffer members only; a directly bound texture or sampler gets its index check
// alone (texture 30, sampler 15), which stays, as do the buffer total (direct and argument buffer buffers together), the
// constant buffer, interpolant and nested argument buffer checks. x86Sim is tier 2 from Apple6 (docs/METAL.md "GPU
// families and limits"), and its stand-ins read argument buffers through resource IDs, so the two caps become a tier 2
// device's, from Apple's Metal feature set tables ("Maximum number of samplers / textures you can access, per stage, from
// an argument buffer"): samplers 996 (Apple7 and Apple8, the plain profile's M1; Apple9 and later have 500 K, so native
// profiles get the lower one), textures 983,040 (Apple6 and later: 1M; the largest bound at or below it that the check's
// compare and message instructions hold). A check compares its count with the limit and, past it, prints its own message; the patch
// raises the limit. Both must be found exactly once, each followed by its message, or neither is patched and a line says so
// (shim_abl_say). (Godot 4.7's 3D scene pipelines reach 18 samplers: "only 16 sampelrs are supported in the simulator but 18 were used".)
#include "simshim_a64.h"
static uint32_t* shim_abl_find(uint32_t* text, unsigned long n, const uint32_t* want, const char* msg, int* hits)
{
	uint32_t* hit = NULL;
	*hits = 0;
	for (unsigned long i = 0; text && i + 7 <= n; i++) {
		if (memcmp(&text[i], want, 5 * sizeof(uint32_t)) != 0)
			continue;
		uint32_t adrp = text[i + 5], add = text[i + 6];
		// adrp xN, page; add xN, xN, #off (64-bit, unshifted)
		if ((adrp & 0x9f000000u) != 0x90000000u || (add & 0xffc00000u) != 0x91000000u || (adrp & 31) != (add & 31) ||
			(adrp & 31) != ((add >> 5) & 31))
			continue;
		uint64_t imm21 = ((uint64_t) ((adrp >> 5) & 0x7ffff) << 2) | ((adrp >> 29) & 3);
		int64_t page = (int64_t) (imm21 << 43) >> 31;   // sign-extended, times 4096
		uintptr_t at = ((uintptr_t) &text[i + 5] & ~(uintptr_t) 0xfff) + (uintptr_t) page + ((add >> 10) & 0xfff);
		if (strcmp((const char*) at, msg) != 0)
			continue;
		hit = &text[i];
		(*hits)++;
	}
	return hit;
}
// Each outcome is one line on stderr and, since no boot row sees MTLCompilerService's stderr, one line appended to the
// boot rows' hook log (SIMULATOR_ISIM_HOOKLOG, shim_hooks_report's file) naming the process: "simshim: ablimits patch
// applied: ..." or "simshim: ablimits patch not applied: ...". mtlprobe argbuf fails on a "not applied" line there.
static void shim_abl_say(const char* fmt, ...)
{
	char what[256];
	va_list ap;
	va_start(ap, fmt);
	vsnprintf(what, sizeof what, fmt, ap);
	va_end(ap);
	fprintf(stderr, "simshim: %s\n", what);
	const char* path = getenv("SIMULATOR_ISIM_HOOKLOG");
	if (!path || !*path)
		return;
	char exe[1024] = "";
	uint32_t n = sizeof exe;
	bool got = _NSGetExecutablePath(exe, &n) == 0;
	char line[1400];
	int len = snprintf(line, sizeof line, "simshim: %s pid=%d exe=%s\n", what, (int) getpid(), got ? exe : "?");
	if (len <= 0)
		return;
	if ((size_t) len >= sizeof line) {
		len = sizeof line - 1;
		line[len - 1] = '\n';
	}
	int fd = open(path, O_WRONLY | O_APPEND | O_CREAT | O_CLOEXEC, 0644);
	if (fd < 0)
		return;
	ssize_t w = write(fd, line, (size_t) len);
	(void) w;
	close(fd);
}
static void shim_abl_added(const struct mach_header* mh, intptr_t slide)
{
	(void) slide;
	static bool done;
	if (done)
		return;
	if (!shim_name_ends(shim_image_name(mh), "/MTLCompiler.framework/MTLCompiler"))
		return;
	done = true;
	unsigned long size = 0;
	uint32_t* text = (uint32_t*) getsectiondata((const struct mach_header_64*) mh, "__TEXT", "__text", &size);
	// the sampler check: its count, the first count refused, the way past the message, the message's limit and count
	static const uint32_t smp[5] = { A64_LOAD_X_SP(9, 0x40), A64_COMPARE_W(9, 17), A64_BRANCH_IF(A64_LO, 0x24), A64_SET_W(8, 16), A64_STORE_PAIR_SP(8, 9, 0) };
	// the texture check, the same way
	static const uint32_t tex[5] = { A64_LOAD_W_SP(8, 0x3c), A64_COMPARE_W(8, 32), A64_BRANCH_IF(A64_LO, 0x24), A64_SET_W(8, 31), A64_STORE_PAIR_SP(8, 8, 0) };
	int ns = 0, nt = 0;
	uint32_t* s = shim_abl_find(text, size / 4, smp, "only %u sampelrs are supported in the simulator but %u were used", &ns);
	uint32_t* t = shim_abl_find(text, size / 4, tex, "only %u textures are supported in the simulator but %u were used", &nt);
	if (ns != 1 || nt != 1) {
		shim_abl_say("ablimits patch not applied: pattern not found (sampler check %d matches, texture check %d)", ns, nt);
		return;
	}
	// samplers: past the message up to 996
	static const uint32_t sfix[3] = { A64_COMPARE_W(9, 996), A64_BRANCH_IF(A64_LS, 0x24), A64_SET_W(8, 996) };
	// textures: up to 983,040, which is 0xf0 times 4096 and 15 times 65536
	static const uint32_t tfix[3] = { A64_COMPARE_W_4K(8, 0xf0), A64_BRANCH_IF(A64_LS, 0x24), A64_SET_W_HIGH(8, 15) };
	if (!shim_patch_bytes(s + 1, sfix, sizeof sfix) || !shim_patch_bytes(t + 1, tfix, sizeof tfix)) {
		shim_abl_say("ablimits patch not applied: mprotect %d", errno);
		return;
	}
	// as for the framebuffer fetch patch: the translator drops an AOT block only by its first instruction
	uint32_t* lo = s < t ? s : t;
	uint32_t* hi = (s < t ? t : s) + 4;
	size_t back = (size_t) ((uintptr_t) lo - (uintptr_t) text);
	if (back > 4096)
		back = 4096;
	sys_icache_invalidate((char*) lo - back, back + (size_t) ((char*) hi - (char*) lo));
	shim_abl_say("ablimits patch applied: MTLCompiler takes a tier 2 device's argument buffer limits (samplers 996, textures "
		"983040)");
}
__attribute__((constructor)) static void shim_abl_setup(void)
{
	_dyld_register_func_for_add_image(shim_abl_added);
}

// x86Sim: surfaces backboardd renders on request come back in the device's colour space. CA's surface renders
// (the render server's: the scene snapshots FrontBoardServices takes with CARenderServerCreateSnapshots for
// PosterBoard's saved Home and Lock Screen wallpaper images and the app switcher, CARenderServerRenderDisplay's
// screenshots) are read as the display's colour space: CA stamps every surface it makes sRGB primaries and transfer
// and UIKit makes such an untagged surface's image DeviceRGB, which ImageIO's ATX writer saves as
// Display P3 (our iPhones' panel: UIScreen, FrontBoard and CA's display all say P3). On a device the render context has
// the panel's colour space. Here the simulator's display manages no colour,
// so the render context keeps the sRGB it was made with: snapshots came back as sRGB numbers read as
// Display P3, a shift between a saved image and the live scene it stands for (Mercury's Home wallpaper: live
// 167.5/135.0/100.2, its saved image's warm glow 173.6/133.2/94.0). Such a render is now done in Display P3,
// so CA's colour matching converts tagged content (layers with a colour space, images, colours) into the space the
// surface is read in, and the context gets back its own colour space once the surface is rendered. The display itself
// (render_display: the live frames, shown on an sRGB host) renders as before. Only backboardd (the render server) is
// patched, through its server's vtable; the functions are found by their symbols, and a QuartzCore without one of them
// is left as it is and names it.
static void* (*shim_sg_getcs)(int);                 // CAGetColorSpace
static void (*shim_sg_setcs)(void* ctx, void* cs);  // sets a render context's colour space
static void* (*shim_sg_renderer)(void* server);     // the server's renderer
static uintptr_t (*shim_sg_orig)(void*, void*, void*, const void*, uintptr_t, uintptr_t);  // QuartzCore's own surface render
static int shim_sg_renders;
#define SHIM_SG_DISPLAY_P3 6      // CAGetColorSpace's Display P3
#define SHIM_SG_SRGB 36           // and sRGB, the context's own
#define SHIM_SG_CTX_CS 0x258      // the render context's colour space
#define SHIM_SG_SURF_FOURCC 0x40  // the surface's pixel format
static uintptr_t shim_sg_render_surface(void* server, void* update, void* surface, const void* bounds, uintptr_t clear, uintptr_t flags)
{
	// the renderer leads to its render context; only a context in its own sRGB is switched (anything else is left to CA)
	void* r = surface ? shim_sg_renderer(server) : NULL;
	void* ctx = r ? *(void**) r : NULL;
	void* prev = ctx ? *(void**) ((char*) ctx + SHIM_SG_CTX_CS) : NULL;
	if (!prev || prev != shim_sg_getcs(SHIM_SG_SRGB))
		return shim_sg_orig(server, update, surface, bounds, clear, flags);
	CFRetain(prev);
	shim_sg_setcs(ctx, shim_sg_getcs(SHIM_SG_DISPLAY_P3));
	uintptr_t ret = shim_sg_orig(server, update, surface, bounds, clear, flags);
	// render_surface returns on every path (QuartzCore throws no C++ exceptions, and its few Objective-C throws are
	// frame-rate setters), so this puts the context's colour space back after every render
	shim_sg_setcs(ctx, prev);
	CFRelease(prev);
	if (__atomic_fetch_add(&shim_sg_renders, 1, __ATOMIC_RELAXED) == 0) {
		uint32_t f = *(const uint32_t*) ((const char*) surface + SHIM_SG_SURF_FOURCC);
		fprintf(stderr, "simshim: wide-gamut snapshots: first surface render ('%c%c%c%c') in Display P3\n",
		        (int) (f >> 24 & 0xff), (int) (f >> 16 & 0xff), (int) (f >> 8 & 0xff), (int) (f & 0xff));
	}
	return ret;
}
// Looks up names in a loaded image's own symbol table (its LC_SYMTAB in __LINKEDIT, which the simulator runtime's dyld
// cache keeps with each image's local symbols too): out[k] is names[k]'s address, NULL if the image has none
static void shim_image_symbols(const struct mach_header* mh, intptr_t slide, const char* const* names, void** out, size_t n)
{
	memset(out, 0, n * sizeof *out);
	const struct mach_header_64* h = (const struct mach_header_64*) mh;
	const struct load_command* lc = (const struct load_command*) (h + 1);
	const struct segment_command_64* le = NULL;
	const struct symtab_command* st = NULL;
	for (uint32_t i = 0; i < h->ncmds; i++, lc = (const struct load_command*) ((const char*) lc + lc->cmdsize)) {
		if (lc->cmd == LC_SEGMENT_64 && !strcmp(((const struct segment_command_64*) lc)->segname, "__LINKEDIT"))
			le = (const struct segment_command_64*) lc;
		else if (lc->cmd == LC_SYMTAB)
			st = (const struct symtab_command*) lc;
	}
	if (!le || !st)
		return;
	uintptr_t base = (uintptr_t) slide + le->vmaddr - le->fileoff;
	const struct nlist_64* sym = (const struct nlist_64*) (base + st->symoff);
	const char* str = (const char*) (base + st->stroff);
	for (uint32_t i = 0; i < st->nsyms; i++) {
		if ((sym[i].n_type & N_STAB) || (sym[i].n_type & N_TYPE) != N_SECT || sym[i].n_un.n_strx >= st->strsize)
			continue;
		const char* s = str + sym[i].n_un.n_strx;
		for (size_t k = 0; k < n; k++)
			if (!out[k] && !strcmp(s, names[k]))
				out[k] = (void*) (uintptr_t) (sym[i].n_value + (uint64_t) slide);
	}
}
static void shim_sg_added(const struct mach_header* mh, intptr_t slide)
{
	static bool done;
	if (done || !shim_name_ends(shim_image_name(mh), "/QuartzCore.framework/QuartzCore"))
		return;
	done = true;
	enum { GETCS, SETCS, RENDER_SURFACE, RENDERER, VTABLE, NSYM };
	static const char* const names[NSYM] = {
		"_CAGetColorSpace",
		"__ZN2CA3OGL7Context14set_colorspaceEP12CGColorSpace",
		"__ZN2CA12WindowServer9SimServer14render_surfaceEPNS_6Render6UpdateEPNS0_7SurfaceERKNS_6BoundsEbj",
		"__ZN2CA12WindowServer9SimServer8rendererEv",
		"__ZTVN2CA12WindowServer9SimServerE",
	};
	void* sym[NSYM];
	shim_image_symbols(mh, slide, names, sym, NSYM);
	for (int k = 0; k < NSYM; k++)
		if (!sym[k]) {
			fprintf(stderr, "simshim: wide-gamut snapshots: QuartzCore has no %s; not patched\n", names[k]);
			return;
		}
	// render_surface's one entry in SimServer's vtable (from its address point, after the offset to top and the type
	// info), which also has renderer(); the vtable lies in __DATA_CONST,__const
	unsigned long csize = 0;
	uintptr_t* cdata = (uintptr_t*) getsectiondata((const struct mach_header_64*) mh, "__DATA_CONST", "__const", &csize);
	uintptr_t* vt = (uintptr_t*) sym[VTABLE] + 2;
	uintptr_t* slot = NULL;
	int slots = 0, renderers = 0;
	for (uintptr_t* e = vt; cdata && e >= cdata && e < cdata + csize / sizeof *cdata && e < vt + 512; e++) {
		if (*e == (uintptr_t) sym[RENDER_SURFACE]) {
			slot = e;
			slots++;
		}
		renderers += *e == (uintptr_t) sym[RENDERER];
	}
	if (slots != 1 || renderers != 1) {
		fprintf(stderr, "simshim: wide-gamut snapshots: SimServer's vtable has render_surface %d times, renderer %d; not patched\n", slots, renderers);
		return;
	}
	shim_sg_getcs = (void* (*)(int)) sym[GETCS];
	shim_sg_setcs = (void (*)(void*, void*)) sym[SETCS];
	shim_sg_renderer = (void* (*)(void*)) sym[RENDERER];
	shim_sg_orig = (uintptr_t (*)(void*, void*, void*, const void*, uintptr_t, uintptr_t)) sym[RENDER_SURFACE];
	const uintptr_t pg = 16384, lo = (uintptr_t) slot & ~(pg - 1);
	if (mprotect((void*) lo, pg, PROT_READ | PROT_WRITE) != 0) {
		fprintf(stderr, "simshim: wide-gamut snapshots: mprotect %d; not patched\n", errno);
		return;
	}
	__atomic_store_n(slot, (uintptr_t) shim_sg_render_surface, __ATOMIC_RELEASE);
	mprotect((void*) lo, pg, PROT_READ);
	fprintf(stderr, "simshim: wide-gamut snapshots render in Display P3\n");
}
__attribute__((constructor)) static void shim_sg_setup(void)
{
	if (!strcmp(getprogname(), "backboardd"))
		_dyld_register_func_for_add_image(shim_sg_added);
}

// x86Sim: Metal pipelines and libraries from source the compiler refuses, in any process: one line each on stderr (the
// app's console: `x86sim launch --console`, `x86sim logs`), with the functions and the compiler's message. Most apps
// drop such an error without a word and draw nothing, as Duolingo's Rive views did on device-built shaders; first 30
// per process.
// X86SIM_METAL_ERRLOG=0: off.
static int shim_mtlerr_n;
static const char* shim_objc_str(id o)
{
	return o ? ((const char* (*)(id, SEL)) objc_msgSend)(o, sel_registerName("UTF8String")) : NULL;
}
static const char* shim_fn_name(id desc, const char* getter)
{
	id fn = desc ? ((id (*)(id, SEL)) objc_msgSend)(desc, sel_registerName(getter)) : nil;
	const char* s = fn ? shim_objc_str(((id (*)(id, SEL)) objc_msgSend)(fn, sel_registerName("name"))) : NULL;
	return s ? s : "-";
}
static void shim_mtlerr_say(const char* kind, id desc, bool render, id err)
{
	if (!err || __atomic_fetch_add(&shim_mtlerr_n, 1, __ATOMIC_RELAXED) >= 30)
		return;
	const char* msg = shim_objc_str(((id (*)(id, SEL)) objc_msgSend)(err, sel_registerName("localizedDescription")));
	if (render)
		fprintf(stderr, "simshim: Metal %s pipeline refused (vertex %s, fragment %s): %s\n", kind,
			shim_fn_name(desc, "vertexFunction"), shim_fn_name(desc, "fragmentFunction"), msg ? msg : "?");
	else
		fprintf(stderr, "simshim: Metal %s pipeline refused (%s): %s\n", kind, shim_fn_name(desc, "computeFunction"), msg ? msg : "?");
}
static id (*shim_rps_orig)(id, SEL, id, id*);
static id shim_rps(id self, SEL sel, id desc, id* err)
{
	id e = nil;
	id r = shim_rps_orig(self, sel, desc, err ? err : &e);
	if (!r)
		shim_mtlerr_say("render", desc, true, err ? *err : e);
	return r;
}
static id (*shim_rpso_orig)(id, SEL, id, unsigned long, id*, id*);
static id shim_rpso(id self, SEL sel, id desc, unsigned long opt, id* refl, id* err)
{
	id e = nil;
	id r = shim_rpso_orig(self, sel, desc, opt, refl, err ? err : &e);
	if (!r)
		shim_mtlerr_say("render", desc, true, err ? *err : e);
	return r;
}
static void (*shim_rpsa_orig)(id, SEL, id, void (^)(id, id));
// (simshim.c is C: a block does not retain the id it captures. The descriptor is retained here until the handler
// runs, or an app that released it after the call made the failure line read a freed object)
static void shim_rpsa(id self, SEL sel, id desc, void (^h)(id, id))
{
	if (desc)
		CFRetain((CFTypeRef) desc);
	shim_rpsa_orig(self, sel, desc, ^(id st, id err) {
		if (!st)
			shim_mtlerr_say("render", desc, true, err);
		if (desc)
			CFRelease((CFTypeRef) desc);
		if (h)
			h(st, err);
	});
}
static void (*shim_rpsoa_orig)(id, SEL, id, unsigned long, void (^)(id, id, id));
static void shim_rpsoa(id self, SEL sel, id desc, unsigned long opt, void (^h)(id, id, id))
{
	if (desc)
		CFRetain((CFTypeRef) desc);
	shim_rpsoa_orig(self, sel, desc, opt, ^(id st, id refl, id err) {
		if (!st)
			shim_mtlerr_say("render", desc, true, err);
		if (desc)
			CFRelease((CFTypeRef) desc);
		if (h)
			h(st, refl, err);
	});
}
static id (*shim_cpso_orig)(id, SEL, id, unsigned long, id*, id*);
static id shim_cpso(id self, SEL sel, id desc, unsigned long opt, id* refl, id* err)
{
	id e = nil;
	id r = shim_cpso_orig(self, sel, desc, opt, refl, err ? err : &e);
	if (!r)
		shim_mtlerr_say("compute", desc, false, err ? *err : e);
	return r;
}
// Libraries from source the compiler refuses: its error lines (not its warnings), first 3, with the source's length.
// Apps often drop that NSError too (Godot 4.7's lazy shader libraries on iOS do), and Metal's own line ("Compiler
// failed to build request") names no reason. The completion handler form is wrapped only when the app calls it: the
// synchronous one may run through it (shim_libsrc_key), and a refusal is said once.
static pthread_key_t shim_libsrc_key;
static void shim_libsrc_say(id src, id err)
{
	if (!err || __atomic_fetch_add(&shim_mtlerr_n, 1, __ATOMIC_RELAXED) >= 30)
		return;
	const char* msg = shim_objc_str(((id (*)(id, SEL)) objc_msgSend)(err, sel_registerName("localizedDescription")));
	unsigned long n = src ? ((unsigned long (*)(id, SEL)) objc_msgSend)(src, sel_registerName("length")) : 0;
	long code = ((long (*)(id, SEL)) objc_msgSend)(err, sel_registerName("code"));
	int shown = 0;
	for (const char* l = msg; l && *l && shown < 3;) {
		const char* e = strchr(l, '\n');
		size_t len = e ? (size_t) (e - l) : strlen(l);
		if (memmem(l, len, ": error: ", 9)) {
			fprintf(stderr, "simshim: Metal library from source refused (%lu characters, code %ld): %.*s\n", n, code,
				(int) (len > 400 ? 400 : len), l);
			shown++;
		}
		l = e ? e + 1 : NULL;
	}
	if (!shown) {
		size_t len = msg ? strcspn(msg, "\n") : 0;
		fprintf(stderr, "simshim: Metal library from source refused (%lu characters, code %ld): %.*s\n", n, code,
			(int) (len > 400 ? 400 : len), msg ? msg : "?");
	}
}
static id (*shim_libsrc_orig)(id, SEL, id, id, id*);
static id shim_libsrc(id self, SEL sel, id src, id opts, id* err)
{
	id e = nil;
	void* was = pthread_getspecific(shim_libsrc_key);
	pthread_setspecific(shim_libsrc_key, (void*) 1);
	id r = shim_libsrc_orig(self, sel, src, opts, err ? err : &e);
	pthread_setspecific(shim_libsrc_key, was);
	if (!r)
		shim_libsrc_say(src, err ? *err : e);
	return r;
}
static void (*shim_libsrca_orig)(id, SEL, id, id, void (^)(id, id));
static void shim_libsrca(id self, SEL sel, id src, id opts, void (^h)(id, id))
{
	if (pthread_getspecific(shim_libsrc_key)) {
		shim_libsrca_orig(self, sel, src, opts, h);
		return;
	}
	if (src)
		CFRetain((CFTypeRef) src);
	shim_libsrca_orig(self, sel, src, opts, ^(id lib, id err) {
		if (!lib)
			shim_libsrc_say(src, err);
		if (src)
			CFRelease((CFTypeRef) src);
		if (h)
			h(lib, err);
	});
}
static bool shim_mtlerr_on, shim_mtlerr_done;
static void shim_mtlerr_added(const struct mach_header* mh, intptr_t slide)
{
	(void) mh; (void) slide;
	Class d = __atomic_load_n(&shim_mtlerr_done, __ATOMIC_ACQUIRE) ? Nil : objc_getClass("MTLSimDevice");
	if (!d || __atomic_exchange_n(&shim_mtlerr_done, true, __ATOMIC_ACQ_REL))
		return;
	struct { const char* sel; IMP mine; void** orig; } h[] = {
		{"newRenderPipelineStateWithDescriptor:error:", (IMP) shim_rps, (void**) &shim_rps_orig},
		{"newRenderPipelineStateWithDescriptor:options:reflection:error:", (IMP) shim_rpso, (void**) &shim_rpso_orig},
		{"newRenderPipelineStateWithDescriptor:completionHandler:", (IMP) shim_rpsa, (void**) &shim_rpsa_orig},
		{"newRenderPipelineStateWithDescriptor:options:completionHandler:", (IMP) shim_rpsoa, (void**) &shim_rpsoa_orig},
		{"newComputePipelineStateWithDescriptor:options:reflection:error:", (IMP) shim_cpso, (void**) &shim_cpso_orig},
		{"newLibraryWithSource:options:error:", (IMP) shim_libsrc, (void**) &shim_libsrc_orig},
		{"newLibraryWithSource:options:completionHandler:", (IMP) shim_libsrca, (void**) &shim_libsrca_orig},
	};
	for (size_t i = 0; i < sizeof h / sizeof h[0]; i++) {
		Method m = class_getInstanceMethod(d, sel_registerName(h[i].sel));
		if (m) {
			*h[i].orig = (void*) method_getImplementation(m);  // the original first, as for shim_mtllib_init
			method_setImplementation(m, h[i].mine);
		}
	}
}
__attribute__((constructor)) static void shim_mtlerr_setup(void)
{
	const char* e = getenv("X86SIM_METAL_ERRLOG");
	if (e && strcmp(e, "0") == 0)
		return;
	if (pthread_key_create(&shim_libsrc_key, NULL) != 0)
		return;
	shim_mtlerr_on = true;
	_dyld_register_func_for_add_image(shim_mtlerr_added);
}

// x86Sim: the GPU families and limits an app sees are the host's (docs/METAL.md "GPU families and limits").
// MTLSimDriver's -[MTLSimDevice featureProfile] always answers 1 in the iOS 27.3 runtime, so every
// app saw Apple1, Apple2 and Common1 only, whatever GPU metalhostd serves: Godot refused to start ("does not support
// image cube arrays"). The connect reply's hostFeatureProfile (metalhostd: 10 or 12 on the native AGX path, else
// 10001; X86SIM_METAL_PROFILE) is kept: createNewConnection stores it in the ivar _hostFeatureProfile
// (-simulatorHostFeatureProfile, which MTLSimDriver reads only for its "connection lost" message) inside
// -[MTLSimDevice init]. Metal's MTLAddDevice then runs -initLimits and the feature queries' set-up on the new device;
// -initGPUFamilySupport fills the family list -[_MTLDevice supportsFamily:] searches, once, from
// getSupportedFamilies([self featureProfile]), and -initLimits reads the profile too. So featureProfile answers the
// host's profile here, and Metal's own tables answer families, limits and feature queries as on a real device with
// that profile (10: Apple1-9, Metal3, Common1-3; 12: with Apple10). A Mac profile (10000 and up; 10001: Mac1, Mac2,
// Common1-3) is answered only inside -initGPUFamilySupport: the iOS runtime's Metal has no limits for one
// (-[_MTLDevice initLimits] asserts "_limits.maxColorAttachments > 0" on 10001), so limits and every other lookup
// keep the driver's own profile 1 there, as before. Mac lists lack Apple families, so -supportsFamily: adds back
// profile 1's Apple1-2, through Apple7 (M1) for the plain 10001 path, and Metal3 there too: Metal 3 is every Apple7
// GPU's and every Apple silicon Mac's (Metal feature set tables), and Metal's list for 10001 has no Metal3 (Mac1,
// Mac2, Common1-3). In iOS 27.3 -supportsFeatureSet: goes through the device's own answer for the set and
// MTLGetGPUFamilyFromFeatureSet to -supportsFamily: (Flutter checks iOS_GPUFamily1_v3, which maps to Apple1). Leave
// Metal's vector alone and let Metal answer both APIs. Besides:
// - argument buffers are tier 2 when the families have Apple6 (A13 and later are; profiles 10, 12 and 10001), as on a
//   real device. MTLSimDevice inherits _MTLDevice's -indirectArgumentBufferCapabilities (0; tier 2 needs its three
//   low bits), so that answers 7 there: -initLimits sizes the argument buffer limits from the tier before
//   the feature queries are set up, so the family list is filled first (-initGPUFamilySupport fills it once). A tier 2 app
//   writes resource IDs into its argument buffers itself (Godot's Metal driver drops its argument encoders with
//   Metal3 and tier 2; with tier 1 it binds every texture and sampler directly, and its 3D scene shaders then name
//   samplers past 15, which the compiler refuses: "'sampler' attribute parameter is out of bounds"), and Apple's
//   client has none: -[MTLSimTexture gpuResourceID] always answers 0 and MTLSimSamplerState has
//   no -gpuResourceID. Both answer their -uniqueIdentifier here (shim_rid_install), which MTLSimDriver asks of the
//   host once per object and keeps (an operation with reply, _MTLDeserializer
//   uniqueIdentifier:serializedDataSize:allocator:, which answers the host object's -uniqueIdentifier), and
//   metalhostd's textures and sampler states answer their gpuResourceID there: the ID mtlvk replied when it made
//   them, which its shaders (translated, and Apple-compiled on the native AGX path) read. Where the driver's classes
//   are not the ones this was written for, argument buffers stay tier 1. A tier 1 process (a system process, profile 1)
//   keeps MTLSim's resource IDs (0 for a texture): its argument buffers resolve none. Real IDs and tier 2 go together,
//   as on a real device: a user app gets both (its Metal 4 argument tables name the same IDs), no other process either.
// - -[MTLSimDevice init] seeds maxThreadsPerThreadgroup 512x512x512 and maxThreadgroupMemoryLength from its own
//   table of iOS profiles (16 KiB for 0, 1 and 4; 64 KiB for 5-13; 0 for any other, as Apple's client is always 1),
//   then lowers both to the host's (the compute-info reply, deserializer version 4 and up). Just before that request
//   the seeds become a real device's: 1024 threads per dimension for profiles 5-13 (Apple4 and up) and Mac profiles,
//   and 64 KiB for a profile the table leaves at 0 and for a Mac profile (the table sees 1 there: 16 KiB). The
//   host's limits then stand: 1024x1024x64 and 32 KiB.
// X86SIM_METAL_FAMILIES=0: Apple's client (profile 1); =log: one line per device with what it reports.
static int shim_fam_mode = 1;   // 0 off, 1 on, 2 log
static bool shim_fam_user;   // a user-installed app: the host's profile (shim_user_app); else 1
static bool shim_fam_ready;   // shim_fam_setup has read the environment
static bool shim_fam_done;
static ptrdiff_t shim_fam_off_prof, shim_fam_off_tg, shim_fam_off_mem;
// Whether this process's textures answer a nonzero gpuResourceID: only where something here resolves one. The one test
// for every path: shim_rid_install's real IDs (and with them tier 2), and simshim_mtl4.m hk_tex_rid's fallback where
// that hook is not in. A user app (the host's profile) resolves them: its tier 2 argument buffers carry them to the GPU,
// its Metal 4 argument tables name textures by them, and the client's replay resolves those through its registry.
// Apple's client processes (SpringBoard, backboardd and the
// rest: profile 1, argument buffers tier 1, no Metal 4 family) keep MTLSimDriver's 0 (-[MTLSimTexture gpuResourceID]
// answers 0), as they had before Metal 4 was installed in every process after Metal's dlopen of MTLSimDriver:
// with a nonzero ID, Home drew app icons without their foreground layers.
__attribute__((visibility("hidden"))) bool shim_names_texture_ids(void)
{
	return shim_fam_mode != 0 && shim_fam_user;
}
static pthread_key_t shim_fam_key;   // the MTLSimDevice whose -init runs on this thread
static pthread_key_t shim_fam_fkey;  // the MTLSimDevice whose -initGPUFamilySupport runs on this thread
static SEL shim_fam_sel_fam, shim_fam_sel_initfam;
// The profile this process answers: the connect reply's hostFeatureProfile in a user-installed app, 1 in every other
// process (Apple1 and Apple2: no family with imageblocks, so system UI keeps CoreAnimation off its imageblock and
// compute paths whatever GPU metalhostd serves; mtlvk's hello_profile). 0 (no reply yet) and 1 pass as they are.
static uint64_t shim_fam_profile_of(id dev)
{
	return shim_process_profile(*(const uint64_t*) ((const char*) dev + shim_fam_off_prof), shim_fam_user);
}
static bool shim_fam_mac(uint64_t p)
{
	return p >= 10000;
}

// x86Sim: Core Animation's block-write textures. CA's variable blur makes its mip surfaces ShaderRead | RenderTarget |
// BlockWritesOnly (0x10005: QuartzCore adds the private bit 0x10000 for a surface kernels write only with imageblock
// block-slice stores, a texture2d::write of an imageblock slice), and its kernels write them only that way. Apple's
// MetalSerializer encodes a descriptor's usage as one byte (in the iOS 27.3
// runtime), so the bit never reaches the host: there the texture is ShaderRead | RenderTarget,
// one no kernel may write, and every command buffer with the blur is refused. A native AGX profile (the host's: not 1,
// not a Mac profile; Core Animation takes its imageblock paths there only) has each MTLSerializer method that encodes
// a texture descriptor take a copy whose usage carries the bit as ShaderWrite, the usage a block-slice store needs on
// the host (metal2vulkan takes BlockWritesOnly as ShaderWrite too), so the texture is made writable as any a kernel
// writes. The app's own descriptor and every other texture are untouched.
// Each method takes the descriptor first and, after it, at most five integer or pointer arguments, and returns an
// object or a 16-byte MTLSizeAndAlign: one wrapper forwards x0-x7 and returns x0-x1 for all of them (arm64), and a
// method whose encoding differs is left alone, with a line.
enum { SHIM_BW_SHADER_WRITE = 0x2, SHIM_BW_BLOCK_WRITES_ONLY = 0x10000 };
typedef struct {
	uint64_t x0, x1;
} shim_bw_ret;
typedef shim_bw_ret (*shim_bw_fn)(id, SEL, id, uint64_t, uint64_t, uint64_t, uint64_t, uint64_t);
static const char* const shim_bw_names[] = {
	"newTextureWithDescriptor:",
	"newTextureWithDescriptor:allocator:",
	"newTextureWithDescriptor:heap:offset:useOffset:allocator:",
	"newSharedTextureWithDescriptor:allocator:",
	"newIOSurfaceTextureWithDescriptor:plane:allocator:",
	"heapTextureSizeAndAlignWithDescriptor:allocator:",
};
#define SHIM_BW_N (sizeof(shim_bw_names) / sizeof(shim_bw_names[0]))
static SEL shim_bw_sel[SHIM_BW_N];
static shim_bw_fn shim_bw_orig[SHIM_BW_N];
static SEL shim_bw_sel_usage, shim_bw_sel_setusage, shim_bw_sel_copy, shim_bw_sel_release;
static bool shim_bw_native;   // a device was made with a native AGX profile
static shim_bw_ret shim_bw(id self, SEL sel, id d, uint64_t a3, uint64_t a4, uint64_t a5, uint64_t a6, uint64_t a7)
{
	shim_bw_fn orig = NULL;
	for (size_t i = 0; i < SHIM_BW_N && !orig; i++)
		if (shim_bw_sel[i] == sel)
			orig = shim_bw_orig[i];
	uint64_t usage = d && __atomic_load_n(&shim_bw_native, __ATOMIC_RELAXED)
		? ((uint64_t (*)(id, SEL)) objc_msgSend)(d, shim_bw_sel_usage) : 0;
	id c = (usage & (SHIM_BW_BLOCK_WRITES_ONLY | SHIM_BW_SHADER_WRITE)) == SHIM_BW_BLOCK_WRITES_ONLY
		? ((id (*)(id, SEL)) objc_msgSend)(d, shim_bw_sel_copy) : NULL;
	if (!c)
		return orig(self, sel, d, a3, a4, a5, a6, a7);
	((void (*)(id, SEL, uint64_t)) objc_msgSend)(c, shim_bw_sel_setusage, usage | SHIM_BW_SHADER_WRITE);
	shim_bw_ret r = orig(self, sel, c, a3, a4, a5, a6, a7);
	((void (*)(id, SEL)) objc_msgSend)(c, shim_bw_sel_release);
	return r;
}
// An argument the wrapper forwards in an x register: an integer, a pointer, an object, a selector or a class.
static bool shim_bw_int(const char* t)
{
	while (*t && strchr("rnNoORV", *t))   // type qualifiers
		t++;
	return *t && (strchr("@#:*^cCsSiIlLqQB", *t) != NULL);
}
static bool shim_bw_types(Method m)
{
	unsigned n = method_getNumberOfArguments(m);
	if (n < 3 || n > 8)
		return false;
	bool ok = true;
	for (unsigned i = 2; i < n && ok; i++) {
		char* t = method_copyArgumentType(m, i);
		ok = t && (i == 2 ? t[0] == '@' : shim_bw_int(t));
		free(t);
	}
	char* r = method_copyReturnType(m);
	const char* eq = r && r[0] == '{' ? strchr(r, '=') : NULL;
	ok = ok && r && (r[0] == '@' || (eq && strcmp(eq, "=QQ}") == 0));
	free(r);
	return ok;
}
static void shim_bw_install(Class s)
{
	shim_bw_sel_usage = sel_registerName("usage");
	shim_bw_sel_setusage = sel_registerName("setUsage:");
	shim_bw_sel_copy = sel_registerName("copy");
	shim_bw_sel_release = sel_registerName("release");
	for (size_t i = 0; i < SHIM_BW_N; i++) {
		SEL sel = sel_registerName(shim_bw_names[i]);
		Method m = class_getInstanceMethod(s, sel);
		if (!m || !shim_bw_types(m)) {
			fprintf(stderr, "simshim: MTLSerializer -%s is not the one block-write textures were written for: its "
				"textures keep the low byte of their usage\n", shim_bw_names[i]);
			continue;
		}
		// the original first: once the wrapper is visible another thread may call it
		shim_bw_sel[i] = sel;
		shim_bw_orig[i] = (shim_bw_fn) method_getImplementation(m);
		if (!class_addMethod(s, sel, (IMP) shim_bw, method_getTypeEncoding(m)))
			method_setImplementation(m, (IMP) shim_bw);
	}
}
// x86Sim: a compute encoder's imageblock size. The simulator's command serializer drops setImageblockWidth:height:
// (its compute encoder's implementation encodes nothing, and the host's compute decoder has no command for it), so on
// the host every dispatch ran its kernel's imageblock 1 by 1, the size Metal gives an encoder that never sets one: Core
// Animation's blur and glass kernels, which set 16 by 32 and 32 by 32 and store imageblock slices, were refused on
// native AGX. The size goes to metalhostd as setThreadgroupMemoryLength:atIndex: at index 31 with a tagged length
// (vkmtl_ibcarry.h); an app's own call at index 31 goes with the tag cleared, so metalhostd never takes it for a size
// (mtlvk refuses the index by name). The Metal 4 encoder (simshim_mtl4.m) sets sizes on a serializer compute encoder,
// so it takes this path too.
typedef void (*shim_ib_tgmem_fn)(id, SEL, unsigned long, unsigned long);
static shim_ib_tgmem_fn shim_ib_tgmem;
static SEL shim_ib_sel_tgmem;
static void shim_ib_set(id self, SEL sel, unsigned long w, unsigned long h)
{
	(void) sel;
	shim_ib_tgmem(self, shim_ib_sel_tgmem, (unsigned long) vkmtl_ib_encode(w, h), VKMTL_IB_INDEX);
}
static void shim_ib_app_tgmem(id self, SEL sel, unsigned long length, unsigned long index)
{
	shim_ib_tgmem(self, sel, (unsigned long) vkmtl_ib_app_length(index, length), index);
}
static void shim_ib_install(void)
{
	static const char types[] = "v32@0:8Q16Q24";   // (void)m:(NSUInteger)a b:(NSUInteger)b, both
	Class c = objc_getClass("MTLSerializerComputeCommandEncoder");
	SEL si = sel_registerName("setImageblockWidth:height:");
	shim_ib_sel_tgmem = sel_registerName("setThreadgroupMemoryLength:atIndex:");
	Method mi = c ? class_getInstanceMethod(c, si) : NULL, mt = c ? class_getInstanceMethod(c, shim_ib_sel_tgmem) : NULL;
	if (!mi || !mt || strcmp(method_getTypeEncoding(mi), types) != 0 || strcmp(method_getTypeEncoding(mt), types) != 0) {
		fprintf(stderr, "simshim: the serializer's compute encoder is not the one imageblock sizes were written for: "
			"the host runs every imageblock 1 by 1\n");
		return;
	}
	// the original first: once a hook is visible another thread may call it
	shim_ib_tgmem = (shim_ib_tgmem_fn) method_getImplementation(mt);
	if (!class_addMethod(c, shim_ib_sel_tgmem, (IMP) shim_ib_app_tgmem, types))
		method_setImplementation(mt, (IMP) shim_ib_app_tgmem);
	if (!class_addMethod(c, si, (IMP) shim_ib_set, types))
		method_setImplementation(mi, (IMP) shim_ib_set);
}
static bool (*shim_fam_supports_orig)(id, SEL, long);
static bool shim_fam_supports(id self, SEL sel, long family)
{
	uint64_t p = shim_fam_profile_of(self);
	if (p >= 10000 && p <= 10002 && family >= 1001 /* Apple1 */ && family <= (p == 10001 ? 1007 : 1002))
		return true;
	if (p == 10001 && family == 5001 /* Metal3 */)
		return true;
	return shim_fam_supports_orig(self, sel, family);
}
static unsigned long (*shim_fam_profile_orig)(id, SEL);
static unsigned long shim_fam_profile(id self, SEL sel)
{
	uint64_t p = shim_fam_profile_of(self);
	if (shim_fam_mac(p) && pthread_getspecific(shim_fam_fkey) != (void*) self)
		return shim_fam_profile_orig(self, sel);
	return (unsigned long) p;
}
static void (*shim_fam_initfam_orig)(id, SEL);
static void shim_fam_initfam(id self, SEL sel)
{
	void* outer = pthread_getspecific(shim_fam_fkey);
	pthread_setspecific(shim_fam_fkey, (void*) self);
	shim_fam_initfam_orig(self, sel);
	pthread_setspecific(shim_fam_fkey, outer);
}
static void shim_fam_seed(id dev)
{
	uint64_t p = shim_fam_profile_of(dev);
	uint64_t* tg = (uint64_t*) ((char*) dev + shim_fam_off_tg);
	uint64_t* mem = (uint64_t*) ((char*) dev + shim_fam_off_mem);
	if ((p >= 5 && p <= 13) || shim_fam_mac(p))
		tg[0] = tg[1] = tg[2] = 1024;
	if (!*mem || shim_fam_mac(p))
		*mem = 65536;
}
static id (*shim_fam_cinfo_orig)(id, SEL, id);
static id shim_fam_cinfo(id self, SEL sel, id alloc)
{
	id dev = (id) pthread_getspecific(shim_fam_key);
	if (dev) {
		shim_fam_seed(dev);
		pthread_setspecific(shim_fam_key, NULL);
	}
	return shim_fam_cinfo_orig(self, sel, alloc);
}
static id (*shim_fam_init_orig)(id, SEL);
static id shim_fam_init(id self, SEL sel)
{
	void* outer = pthread_getspecific(shim_fam_key);
	pthread_setspecific(shim_fam_key, (void*) self);
	id r = shim_fam_init_orig(self, sel);
	// no compute-info request (an older host): the seeds stand unlowered, as the driver's own do then
	if (r && pthread_getspecific(shim_fam_key) == (void*) self)
		shim_fam_seed(r);
	pthread_setspecific(shim_fam_key, outer);
	if (r && shim_fam_profile_of(r) > 1 && !shim_fam_mac(shim_fam_profile_of(r)))
		__atomic_store_n(&shim_bw_native, true, __ATOMIC_RELAXED);
	if (r && (shim_fam_mode == 2 || shim_fam_user)) {
		const uint64_t* tg = (const uint64_t*) ((const char*) r + shim_fam_off_tg);
		fprintf(stderr, "simshim: Metal device %p: featureProfile %llu (%s%s), maxThreadsPerThreadgroup %llux%llux%llu, "
			"maxThreadgroupMemoryLength %llu\n", (void*) r, (unsigned long long) shim_fam_profile_of(r),
			shim_fam_user ? "a user app: the host's, or 10001 for a translating host's 1" :
				"a system process: 1 unless the host's is 0 or 1",
			shim_fam_mac(shim_fam_profile_of(r)) ? "; families only, limits from 1" : "", (unsigned long long) tg[0],
			(unsigned long long) tg[1], (unsigned long long) tg[2],
			(unsigned long long) *(const uint64_t*) ((const char*) r + shim_fam_off_mem));
	}
	return r;
}
static SEL shim_fam_sel_uid;
// -gpuResourceID of a texture or sampler state: its -uniqueIdentifier (MTLResourceID is one 64-bit word, returned in x0)
static uint64_t shim_fam_rid(id self, SEL sel)
{
	(void) sel;
	return ((uint64_t (*)(id, SEL)) objc_msgSend)(self, shim_fam_sel_uid);
}
static bool shim_fam_own(Class c, Method m)
{
	bool own = false;
	unsigned n = 0;
	Method* ms = class_copyMethodList(c, &n);
	for (unsigned i = 0; i < n; i++)
		own |= ms[i] == m;
	free(ms);
	return own;
}
// cls's -gpuResourceID (its own, or the one it inherits: _MTLSamplerState's for sampler states) answers its own
// -uniqueIdentifier (the host's query); false where cls has no -uniqueIdentifier of its own or no -gpuResourceID
static bool shim_fam_rid_hook(const char* cls)
{
	Class c = objc_getClass(cls);
	SEL g = sel_registerName("gpuResourceID");
	Method u = c ? class_getInstanceMethod(c, shim_fam_sel_uid) : NULL, m = c ? class_getInstanceMethod(c, g) : NULL;
	char rt[4] = "";
	if (u)
		method_getReturnType(u, rt, sizeof(rt));
	if (!u || !m || !shim_fam_own(c, u) || strcmp(rt, "Q") != 0 || method_getNumberOfArguments(u) != 2)
		return false;
	if (!class_addMethod(c, g, (IMP) shim_fam_rid, method_getTypeEncoding(m)))
		method_setImplementation(m, (IMP) shim_fam_rid);
	return true;
}
// Real resource IDs for textures and sampler states, once MTLSimDriver's classes are there: true when both answer
// their -uniqueIdentifier. Only a user-installed app gets them (its profile is the host's, every one of which has
// Apple6), and only a process with them reports tier 2. The test is shim_names_texture_ids(), which the Metal 4 layer's
// texture getter takes too (a user app, unless X86SIM_METAL_FAMILIES=0), so a Metal 4 app reports tier 2 with the IDs
// its argument tables hold, and a system process reads MTLSim's 0 on every path.
// Every other process (system processes: profile 1, Apple1-2, tier 1) keeps MTLSim's answers (0 for a texture), as its
// argument buffers resolve no IDs. Both shim_fam_added and simshim_mtl4.m's m4_added call it before their own hooks go in,
// whichever runs first, so the Metal 4 layer's -gpuResourceID (which records each ID for its argument tables) always
// wraps this one and never gets replaced by it. Until the classes exist it tries again on the next call.
__attribute__((visibility("hidden"))) bool shim_rid_install(void)
{
	static pthread_mutex_t mu = PTHREAD_MUTEX_INITIALIZER;
	static int state;   // 0 not yet, 1 real IDs, -1 not the classes this was written for, -2 a tier 1 process
	pthread_mutex_lock(&mu);
	if (!state && __atomic_load_n(&shim_fam_ready, __ATOMIC_ACQUIRE) && !shim_names_texture_ids())
		state = -2;
	if (!state && __atomic_load_n(&shim_fam_ready, __ATOMIC_ACQUIRE) && objc_getClass("MTLSimTexture") &&
		objc_getClass("MTLSimSamplerState")) {
		shim_fam_sel_uid = sel_registerName("uniqueIdentifier");
		bool t = shim_fam_rid_hook("MTLSimTexture"), s = shim_fam_rid_hook("MTLSimSamplerState");
		state = t && s ? 1 : -1;
		if (state < 0)
			fprintf(stderr, "simshim: MTLSimDriver's %s not the ones resource IDs were written for: argument "
				"buffers stay tier 1\n", !t && !s ? "textures and sampler states are" : !t ? "textures are" :
				"sampler states are");
	}
	bool r = state == 1;
	pthread_mutex_unlock(&mu);
	return r;
}
static uint32_t (*shim_fam_iab_orig)(id, SEL);
static uint32_t shim_fam_iab(id self, SEL sel)
{
	uint32_t v = shim_fam_iab_orig ? shim_fam_iab_orig(self, sel) : 0;
	// not inside the device's -init: the reply's profile is not there yet, and the list is filled once
	if (pthread_getspecific(shim_fam_key) == (void*) self)
		return v;
	((void (*)(id, SEL)) objc_msgSend)(self, shim_fam_sel_initfam);
	if (((bool (*)(id, SEL, long)) objc_msgSend)(self, shim_fam_sel_fam, 1006 /* MTLGPUFamilyApple6 */))
		v |= 7;
	return v;
}
// x86Sim: the feature queries Metal checks itself. Their set-up in _MTLDevice runs -initGPUFamilySupport, then
// fills _MTLDeviceFeatureQueries' table from the device's own answers (-supportsTextureCubeArray, -supportsTextureSwizzle,
// -supportsTessellation and the rest: -[_MTLDeviceFeatureQueries initWithDevice:], in the iOS 27.3
// runtime's Metal), and _MTLValidateFeatureSupport stops the process on a NO: -[MTLTextureDescriptorInternal
// validateWithDevice:] for a cube array ("Texture Cube Array is not supported on this device": Godot 4.7, a user app
// on profile 10), a swizzled descriptor and 3D ASTC; the render pipeline descriptor's for tessellation. MTLSimDevice
// has none of these, so it inherits _MTLDevice's, which ask the feature queries' family fallbacks
// (for cube arrays that is -supportsFamily: 0): NO on every profile. Each row of
// simshim_features.h added here answers from this process's mode and the families it reports, and so does the public
// query a row names (-areRasterOrderGroupsSupported). 3D ASTC stays NO. A runtime whose MTLSimDevice answers one
// itself keeps its own. The indirect command buffer rows answer NO until simshim_icb.m's entry points are in
// (shim_icb_ready), and the function pointer rows until simshim_link.m's are (shim_link_ready): until then an app gets
// MTLSimDriver's, which abort.
_Static_assert(SHIM_FEAT_N <= 32, "shim_feat_answer logs each row once by a bit");
static SEL shim_feat_sels[SHIM_FEAT_N];
int shim_icb_ready(void);   // simshim_icb.m: its entry points are in
int shim_link_ready(void);  // simshim_link.m: its entry points are in
uint32_t shim_carry_offers(id dev);  // simshim_carry.m: what the host's GPU offers
static bool shim_feat_answer(id self, size_t f)
{
	uint64_t p = shim_fam_profile_of(self);
	unsigned fams = 0;
	// else NO, without asking: profile 0 and 1 have no mode, an indirect command buffer row waits for simshim_icb.m
	// and the function pointer rows for simshim_link.m
	if ((shim_feat_rows[f].modes & shim_feat_mode(p)) && (!shim_feat_icb_row(f) || shim_icb_ready()) &&
		(!shim_feat_link_row(f) || shim_link_ready()))
		for (unsigned b = 0; b < SHIM_FAM_BITS; b++)
			if ((shim_feat_rows[f].families >> b & 1) &&
				((bool (*)(id, SEL, long)) objc_msgSend)(self, shim_fam_sel_fam, shim_feat_family(b)))
				fams |= 1u << b;
	// asked only for a row it can decide: it is a call to the host, once in a process
	bool r = shim_feat_supported(f, p, fams, fams && shim_feat_rows[f].offers ? shim_carry_offers(self) : 0);
	// -supportsLossyCompression is asked for every lossy texture: a user app logs each answer once
	static unsigned said;
	if (shim_fam_mode == 2 || (shim_fam_user && !(__atomic_fetch_or(&said, 1u << f, __ATOMIC_RELAXED) & (1u << f))))
		fprintf(stderr, "simshim: Metal device %p: %s %s (profile %llu)\n", (void*) self, shim_feat_rows[f].sel,
			r ? "YES" : "NO", (unsigned long long) p);
	return r;
}
static bool shim_feat_imp(id self, SEL sel)
{
	for (size_t f = 0; f < SHIM_FEAT_N; f++)
		if (shim_feat_sels[f] == sel)
			return shim_feat_answer(self, f);
	return false;
}
static void shim_feat_install(Class d)
{
	for (size_t i = 0; i < SHIM_FEAT_N; i++) {
		SEL s = sel_registerName(shim_feat_rows[i].sel);
		Method m = class_getInstanceMethod(d, s);
		if (!m || strcmp(method_getTypeEncoding(m), "B16@0:8") != 0) {
			fprintf(stderr, "simshim: Metal's -%s is not the one feature queries were written for: Metal answers it\n",
				shim_feat_rows[i].sel);
			continue;
		}
		shim_feat_sels[i] = s;   // before the method is visible
		// NO when MTLSimDevice has its own: that stands
		class_addMethod(d, s, (IMP) shim_feat_imp, method_getTypeEncoding(m));
	}
}
// The native and plain test devices can report ray tracing to an app even though
// MTLSimDevice inherits _MTLDevice's raising newAccelerationStructureWithSize:.
// Keep the test renderer's capability separate from the simulator client's.
static bool shim_no_client_rt(id self, SEL sel)
{
	(void) self;
	(void) sel;
	return false;
}
static void shim_client_rt_install(Class d)
{
	if (!shim_fam_user)
		return;
	SEL s = sel_registerName("supportsRaytracing");
	Method m = class_getInstanceMethod(d, s);
	const char* types = m ? method_getTypeEncoding(m) : NULL;
	if (types && strcmp(types, "B16@0:8") == 0)
		class_replaceMethod(d, sel_registerName("supportsRaytracing"), (IMP) shim_no_client_rt, types);
}
// x86Sim: a lossy texture descriptor is kept lossless (shim_kept_compression_type, simshim_features.h: why). Installed
// with the families, which are what make an app ask for one.
static void (*shim_lossless_orig)(id, SEL, long);
static void shim_lossless_set(id self, SEL sel, long type)
{
	long kept = shim_kept_compression_type(type);
	static bool said;
	if (kept != type && !__atomic_exchange_n(&said, true, __ATOMIC_RELAXED))
		fprintf(stderr, "simshim: a lossy texture (MTLTextureCompressionTypeLossy) is kept lossless: nothing here "
			"compresses\n");
	shim_lossless_orig(self, sel, kept);
}
static void shim_lossless_install(void)
{
	Class c = objc_getClass("MTLTextureDescriptorInternal");
	Method m = c ? class_getInstanceMethod(c, sel_registerName("setCompressionType:")) : NULL;
	const char* t = m ? method_getTypeEncoding(m) : NULL;
	if (!shim_compression_setter(t)) {
		fprintf(stderr, "simshim: unexpected -[MTLTextureDescriptor setCompressionType:] encoding %s: "
			"a lossy texture stays lossy\n", t ? t : "(missing)");
		return;
	}
	shim_lossless_orig = (void (*)(id, SEL, long)) method_setImplementation(m, (IMP) shim_lossless_set);
}
static void shim_fam_added(const struct mach_header* mh, intptr_t slide)
{
	(void) mh; (void) slide;
	if (__atomic_load_n(&shim_fam_done, __ATOMIC_ACQUIRE))
		return;
	Class d = objc_getClass("MTLSimDevice"), s = objc_getClass("MTLSerializer");
	if (!d || !s)
		return;
	if (__atomic_exchange_n(&shim_fam_done, true, __ATOMIC_ACQ_REL))
		return;
	Ivar ip = class_getInstanceVariable(d, "_hostFeatureProfile"), it = class_getInstanceVariable(d, "_maxThreadsPerThreadgroup"),
	     im = class_getInstanceVariable(d, "_maxThreadgroupMemoryLength");
	SEL sp = sel_registerName("featureProfile"), si = sel_registerName("init"), sc = sel_registerName("getComputeInfoWithAllocator:"),
	    sa = sel_registerName("indirectArgumentBufferCapabilities");
	shim_fam_sel_fam = sel_registerName("supportsFamily:");
	shim_fam_sel_initfam = sel_registerName("initGPUFamilySupport");
	Method mp = class_getInstanceMethod(d, sp), mi = class_getInstanceMethod(d, si), mc = class_getInstanceMethod(s, sc),
	       ma = class_getInstanceMethod(d, sa), mf = class_getInstanceMethod(d, shim_fam_sel_initfam),
	       msf = class_getInstanceMethod(d, shim_fam_sel_fam);
	// MTLSimDevice's own featureProfile and init (not inherited ones), and the layout this was written against
	bool own = shim_fam_own(d, mp);
	if (!ip || !it || !im || !own || !mi || !mc || !ma || !mf || !msf || strcmp(ivar_getTypeEncoding(ip), "Q") != 0 ||
		strcmp(ivar_getTypeEncoding(im), "Q") != 0 || pthread_key_create(&shim_fam_key, NULL) != 0 ||
		pthread_key_create(&shim_fam_fkey, NULL) != 0) {
		fprintf(stderr, "simshim: MTLSimDriver is not the one GPU families were written for: apps see its own (profile 1)\n");
		return;
	}
	shim_fam_off_prof = ivar_getOffset(ip);
	shim_fam_off_tg = ivar_getOffset(it);
	shim_fam_off_mem = ivar_getOffset(im);
	// the originals first: once a hook is visible another thread may call it (as for shim_mtllib_init)
	shim_fam_cinfo_orig = (id (*)(id, SEL, id)) method_getImplementation(mc);
	method_setImplementation(mc, (IMP) shim_fam_cinfo);
	shim_fam_init_orig = (id (*)(id, SEL)) method_getImplementation(mi);
	shim_fam_profile_orig = (unsigned long (*)(id, SEL)) method_getImplementation(mp);
	method_setImplementation(mp, (IMP) shim_fam_profile);
	// inherited from _MTLDevice: added to MTLSimDevice, calling _MTLDevice's
	shim_fam_initfam_orig = (void (*)(id, SEL)) method_getImplementation(mf);
	if (!class_addMethod(d, shim_fam_sel_initfam, (IMP) shim_fam_initfam, method_getTypeEncoding(mf)))
		method_setImplementation(mf, (IMP) shim_fam_initfam);
	// Chain either the inherited implementation or simshim_mtl4's Metal4 override, whichever is installed.
	shim_fam_supports_orig = (bool (*)(id, SEL, long)) method_getImplementation(msf);
	if (!class_addMethod(d, shim_fam_sel_fam, (IMP) shim_fam_supports, method_getTypeEncoding(msf)))
		method_setImplementation(class_getInstanceMethod(d, shim_fam_sel_fam), (IMP) shim_fam_supports);
	shim_feat_install(d);
	shim_lossless_install();
	shim_client_rt_install(d);
	// resource IDs before tier 2: an app that sees tier 2 writes them into its argument buffers
	bool rids = shim_rid_install();
	shim_fam_iab_orig = (uint32_t (*)(id, SEL)) method_getImplementation(ma);
	if (rids && !class_addMethod(d, sa, (IMP) shim_fam_iab, method_getTypeEncoding(ma)))
		method_setImplementation(class_getInstanceMethod(d, sa), (IMP) shim_fam_iab);
	shim_bw_install(s);
	shim_ib_install();
	if (!class_addMethod(d, si, (IMP) shim_fam_init, method_getTypeEncoding(mi)))
		method_setImplementation(mi, (IMP) shim_fam_init);
}
__attribute__((constructor)) static void shim_fam_setup(void)
{
	const char* e = getenv("X86SIM_METAL_FAMILIES");
	if (e && strcmp(e, "0") == 0) {
		shim_fam_mode = 0;
		__atomic_store_n(&shim_fam_ready, true, __ATOMIC_RELEASE);
		return;
	}
	shim_fam_mode = e && strcmp(e, "log") == 0 ? 2 : 1;
	char exe[1024];
	uint32_t exelen = sizeof exe;
	const char* data = getenv("SIMULATOR_SHARED_RESOURCES_DIRECTORY");
	if (!data || !*data)
		data = getenv("IPHONE_SHARED_RESOURCES_DIRECTORY");
	shim_fam_user = _NSGetExecutablePath(exe, &exelen) == 0 && shim_user_app(exe, data);
	__atomic_store_n(&shim_fam_ready, true, __ATOMIC_RELEASE);
	_dyld_register_func_for_add_image(shim_fam_added);
}

// x86Sim: ETC2 and EAC textures keep their blocks where the host holds them (simshim_etc.h has the rule and why).
// +[MTLSimTexture getDecompressedFormat:] is MTLSimDriver's one answer for the format a texture gets on the host:
// -[MTLSimDevice newTextureWithDescriptor:], the heap's texture and size queries and the texture view methods ask it,
// and the texture keeps the answer as its decompressedPixelFormat, which copyFromBuffer:toTexture:, replaceRegion: and
// the read-backs compare with its pixelFormat to choose a plain copy or a decode. A format that keeps its blocks
// answers itself, so the descriptor reaches the host as the app made it, usage included (the decode path adds
// ShaderWrite and PixelFormatView for its kernel), and a blit copies the app's blocks.
// The answer needs the descriptor (its usage, type and storage mode), which the class method is not given: wrappers on
// the MTLDevice, MTLHeap and MTLTexture methods that make a texture keep the descriptor (for a view, its texture) for
// the thread while the original runs, and the hook asks the host about it. A view keeps its texture's answer: blocks
// where its texture's decompressedPixelFormat is its pixelFormat. A call the wrappers do not cover gets the table's
// answer, with a line. Every part is installed or none: a missing method, or one of another type encoding, leaves the
// table's answers, with a line.
// getBytes and replaceRegion: of a texture that keeps its blocks, and of every BC one, go through wrappers too
// (shim_etc_getbytes, shim_etc_replace*): MTLSimDriver copies such a texture's bytes as a plain copy of bytesPerRow for
// every row of texels, past the caller's bytes.
// The host is metalhostd, asked with a dictionary holding x86simFormatHolds on a connection of its own, which its
// connection guard answers (before MTLSimImplementation) from mtlvk's FMT_HOLDS. The names are MTLSimDriver's, in its
// order: com.apple.metal.simulator.<process name>, then com.apple.metal.simulator (the launcher registers the generic
// name only when every process gets Metal). Each key (simshim_etc.h) is asked once a process. No answer is 0, the
// decode path: a name nobody serves fails at once, an older metalhostd's guard cancels the connection (a message on a
// connection that never sent its init), an older mtlvk is not asked (metalhostd sends FMT_HOLDS only where HELLO
// offered it), and no reply within 5 s is none; after a failed ask nothing more is asked.
// Only the iOS simulator build asks: a gate on where the question can go, set when it is compiled, not on which device
// answers. The answer lives in metalhostd's connection guard, which is installed through MTLSimImplementation's GOT;
// on iOS 27.3 the guard is installed (metalhostd says "1 connection handler guards"), but on tvOS and watchOS that
// image is in the dyld shared cache, where the rebind finds nothing, so the question would reach MTLSimImplementation
// itself. Measured on iOS without the guard: it takes the dictionary for a connection's init and replies with its
// connect reply (no answer key), so the client decodes, but that connection then has an application context. Until
// the guard is measured there, tvOS, watchOS and visionOS builds keep the table's answers, with one line a process.
#if TARGET_OS_IOS && !TARGET_OS_TV && !TARGET_OS_WATCH && !TARGET_OS_VISION
#define SHIM_ETC_ASKS 1
#else
#define SHIM_ETC_ASKS 0
#endif
typedef struct shim_etc_call {
	struct shim_etc_call* prev;
	id desc;     // the descriptor of a texture being made, or nil for a view
	id texture;  // a view's texture
} shim_etc_call;
static pthread_key_t shim_etc_tls;
static bool shim_etc_done;
static uint64_t (*shim_etc_orig)(id, SEL, uint64_t);
static SEL shim_etc_sel_usage, shim_etc_sel_type, shim_etc_sel_options, shim_etc_sel_pf, shim_etc_sel_dpf;
static uint64_t shim_etc_u64(id o, SEL s)
{
	return ((uint64_t (*)(id, SEL)) objc_msgSend)(o, s);
}

// The host's answers, each key once, and the lines said (each once).
static pthread_mutex_t shim_etc_lock = PTHREAD_MUTEX_INITIALIZER;
static struct { uint64_t key; bool holds; } shim_etc_known[64];
static unsigned shim_etc_nknown;
static uint64_t shim_etc_said[64];
static unsigned shim_etc_nsaid;
static const char* shim_etc_unanswered;   // why the host did not answer: nothing more is asked
#if SHIM_ETC_ASKS
static xpc_connection_t shim_etc_conn;
static dispatch_queue_t shim_etc_queue;
static dispatch_semaphore_t shim_etc_replied;
static uint64_t shim_etc_answer;
static bool shim_etc_answered;
static bool shim_etc_late;   // an ask got no reply in time: its reply may still come, so nothing more is asked
#endif
static bool shim_etc_first_say(uint64_t key)   // under shim_etc_lock
{
	for (unsigned i = 0; i < shim_etc_nsaid; i++)
		if (shim_etc_said[i] == key)
			return false;
	if (shim_etc_nsaid < sizeof(shim_etc_said) / sizeof(shim_etc_said[0]))
		shim_etc_said[shim_etc_nsaid++] = key;
	return true;
}

#if SHIM_ETC_ASKS
// metalhostd's answer under a key of simshim's own (1 or 0 for x86simFormatHolds, for a texture of the key's format,
// usages, type and storage mode): 0 with the answer in shim_etc_answer, -1 for none, -2 for no reply in time. Asks are
// one at a time (under shim_etc_lock), so one semaphore serves them; a reply after its ask timed out finds nothing
// more asked.
// (the iOS SDK marks it unavailable; the simulator's libxpc has it, as metalhostd.m uses it)
extern xpc_connection_t shim_etc_mach_service(const char* name, dispatch_queue_t q, uint64_t flags)
	__asm__("_xpc_connection_create_mach_service");
static char shim_etc_why[256];   // the last failed ask: the names tried and what each answered
static int shim_etc_send(xpc_connection_t c, const char* key, xpc_object_t m)
{
	shim_etc_answered = false;
	xpc_connection_send_message_with_reply(c, m, shim_etc_queue, ^(xpc_object_t r) {
		if (xpc_get_type(r) == XPC_TYPE_DICTIONARY && xpc_dictionary_get_value(r, key)) {
			shim_etc_answer = xpc_dictionary_get_uint64(r, key);
			shim_etc_answered = true;
		} else if (xpc_get_type(r) == XPC_TYPE_ERROR)
			snprintf(shim_etc_why + strlen(shim_etc_why), sizeof shim_etc_why - strlen(shim_etc_why), "%s",
				r == XPC_ERROR_CONNECTION_INVALID ? "invalid" : r == XPC_ERROR_CONNECTION_INTERRUPTED ? "interrupted" : "error");
		else if (xpc_get_type(r) == XPC_TYPE_DICTIONARY) {
			// a reply from code that does not know the ask (a metalhostd whose guard is not installed passes it to
			// MTLSimImplementation): its keys, to say what answered
			snprintf(shim_etc_why + strlen(shim_etc_why), sizeof shim_etc_why - strlen(shim_etc_why), "a reply without the answer, keys");
			xpc_dictionary_apply(r, ^bool(const char* k, xpc_object_t v) {
				(void) v;
				snprintf(shim_etc_why + strlen(shim_etc_why), sizeof shim_etc_why - strlen(shim_etc_why), " %s", k);
				return true;
			});
		} else
			snprintf(shim_etc_why + strlen(shim_etc_why), sizeof shim_etc_why - strlen(shim_etc_why), "no answer");
		dispatch_semaphore_signal(shim_etc_replied);
	});
	if (dispatch_semaphore_wait(shim_etc_replied, dispatch_time(DISPATCH_TIME_NOW, 5 * NSEC_PER_SEC)) != 0) {
		snprintf(shim_etc_why + strlen(shim_etc_why), sizeof shim_etc_why - strlen(shim_etc_why), "no reply within 5 s");
		shim_etc_late = true;
		return -2;
	}
	return shim_etc_answered ? 0 : -1;
}
// Sends m on simshim's connection, made at the first ask; as shim_etc_send.
static int shim_etc_deliver(const char* key, xpc_object_t m)
{
	shim_etc_why[0] = 0;
	if (shim_etc_late) {
		snprintf(shim_etc_why, sizeof shim_etc_why, "an earlier ask had no reply");
		return -1;
	}
	if (shim_etc_conn)
		return shim_etc_send(shim_etc_conn, key, m);
	if (!shim_etc_queue) {
		shim_etc_queue = dispatch_queue_create("com.x86sim.simshim.etc", NULL);
		shim_etc_replied = dispatch_semaphore_create(0);
	}
	int a = -1;
	char own[128];
	snprintf(own, sizeof own, "com.apple.metal.simulator.%s", getprogname());
	const char* names[] = { own, "com.apple.metal.simulator" };
	for (unsigned i = 0; i < 2 && a == -1; i++) {
		snprintf(shim_etc_why + strlen(shim_etc_why), sizeof shim_etc_why - strlen(shim_etc_why), "%s%s: ",
			i ? ", " : "", names[i]);
		xpc_connection_t c = shim_etc_mach_service(names[i], shim_etc_queue, 0);
		if (!c)
			continue;
		xpc_connection_set_event_handler(c, ^(xpc_object_t e) { (void) e; });
		xpc_connection_resume(c);
		a = shim_etc_send(c, key, m);
		if (a == 0)
			shim_etc_conn = c;
		else {
			xpc_connection_cancel(c);
			xpc_release(c);
		}
	}
	return a;
}
static int shim_etc_ask(uint64_t format, uint64_t usage, uint64_t type, uint64_t options)
{
	xpc_object_t m = xpc_dictionary_create(NULL, NULL, 0);
	xpc_dictionary_set_uint64(m, "x86simFormatHolds", 1);
	xpc_dictionary_set_uint64(m, "pixelFormat", format);
	xpc_dictionary_set_uint64(m, "textureType", type);
	xpc_dictionary_set_uint64(m, "usage", usage);
	xpc_dictionary_set_uint64(m, "resourceOptions", options & 0xf0);
	xpc_dictionary_set_uint64(m, "width", 4);
	xpc_dictionary_set_uint64(m, "height", 4);
	xpc_dictionary_set_uint64(m, "depth", type == 7 ? 4 : 1);   // MTLTextureType3D
	int a = shim_etc_deliver("x86simFormatHolds", m);
	xpc_release(m);
	return a < 0 ? a : shim_etc_answer == 1;
}
#endif

// The same connection for simshim's other files: asks metalhostd with {key: number}. True with the u64 the reply has
// under the key; else false and why (a build that does not ask, as above, says so too).
bool shim_host_ask(const char* key, uint64_t number, uint64_t* answer, char* why, size_t cap)
{
#if SHIM_ETC_ASKS
	xpc_object_t m = xpc_dictionary_create(NULL, NULL, 0);
	xpc_dictionary_set_uint64(m, key, number);
	pthread_mutex_lock(&shim_etc_lock);
	bool got = shim_etc_deliver(key, m) == 0;
	if (got)
		*answer = shim_etc_answer;
	else
		snprintf(why, cap, "%s", shim_etc_why);
	pthread_mutex_unlock(&shim_etc_lock);
	xpc_release(m);
	return got;
#else
	(void) key, (void) number, (void) answer;
	snprintf(why, cap, "not asked on this platform");
	return false;
#endif
}

// Whether the host holds a texture of desc's kind of format (an ETC2 or EAC one) directly, with the line said once
// per key.
static bool shim_etc_holds(uint64_t format, uint64_t table, id desc)
{
	uint64_t usage = shim_etc_usage(shim_etc_u64(desc, shim_etc_sel_usage)), type = shim_etc_u64(desc, shim_etc_sel_type),
		 options = shim_etc_u64(desc, shim_etc_sel_options);
	uint64_t key = shim_etc_key(format, usage, type, options);
	pthread_mutex_lock(&shim_etc_lock);
	for (unsigned i = 0; i < shim_etc_nknown; i++)
		if (shim_etc_known[i].key == key) {
			bool holds = shim_etc_known[i].holds;
			pthread_mutex_unlock(&shim_etc_lock);
			return holds;
		}
#if SHIM_ETC_ASKS
	struct timespec t0, t1;
	clock_gettime(CLOCK_MONOTONIC, &t0);
	int a = shim_etc_unanswered ? -1 : shim_etc_ask(format, usage, type, options);
	if (a < 0 && !shim_etc_unanswered) {
		clock_gettime(CLOCK_MONOTONIC, &t1);
		shim_etc_unanswered = "metalhostd did not answer";
		fprintf(stderr, "simshim: metalhostd did not answer FMT_HOLDS (%s; %ld ms): every ETC2 and EAC texture is "
			"decoded as MTLSimDriver does\n", shim_etc_why,
			(long) ((t1.tv_sec - t0.tv_sec) * 1000 + (t1.tv_nsec - t0.tv_nsec) / 1000000));
	}
	const char* said = a == 1 ? "the host holds it" : a == 0 ? "the host does not hold it" : shim_etc_unanswered;
#else
	int a = -1;
	if (!shim_etc_unanswered) {
		shim_etc_unanswered = "not asked on this platform";
		fprintf(stderr, "simshim: format holds: not asked on this platform (metalhostd's connection guard is "
			"unmeasured here); every ETC2 and EAC texture is decoded as MTLSimDriver does\n");
	}
	const char* said = shim_etc_unanswered;
#endif
	bool holds = a == 1;
	if (shim_etc_nknown < sizeof(shim_etc_known) / sizeof(shim_etc_known[0]))
		shim_etc_known[shim_etc_nknown++] = (typeof(shim_etc_known[0])) { key, holds };
	if (shim_etc_first_say(key))
		fprintf(stderr, "simshim: MTLPixelFormat %llu (usage %#llx, type %llu, storage mode %llu) %s %llu: %s\n",
			(unsigned long long) format, (unsigned long long) usage, (unsigned long long) type,
			(unsigned long long) ((options >> 4) & 0xf), holds ? "keeps its blocks, not" : "is decoded to",
			(unsigned long long) table, said);
	pthread_mutex_unlock(&shim_etc_lock);
	return holds;
}

static uint64_t shim_etc_format(id self, SEL sel, uint64_t format)
{
	uint64_t table = shim_etc_orig(self, sel, format);
	if (table == format || !shim_etc_passes(format))
		return table;
	shim_etc_call* c = pthread_getspecific(shim_etc_tls);
	bool holds = false;
	if (c && c->desc)
		holds = shim_etc_holds(format, table, c->desc);
	else {
		// a view: its texture's answer; else a call no wrapper covers: the table's
		if (c && c->texture)
			holds = shim_etc_u64(c->texture, shim_etc_sel_dpf) == shim_etc_u64(c->texture, shim_etc_sel_pf);
		pthread_mutex_lock(&shim_etc_lock);
		if (shim_etc_first_say((format & 0xffff) | (c ? 1ull : 2ull) << 56 | (uint64_t) holds << 60))
			fprintf(stderr, "simshim: %s MTLPixelFormat %llu %s %llu%s\n", c ? "a view of" : "a texture of",
				(unsigned long long) format, holds ? "keeps its blocks, not" : "is decoded to", (unsigned long long) table,
				c ? ", as its texture" : ": made through a method simshim does not wrap");
		pthread_mutex_unlock(&shim_etc_lock);
	}
	return shim_etc_host_format(format, table, holds);
}

// The wrappers: the methods that make a texture of a descriptor (MTLDevice's and MTLHeap's), forwarded in x0-x7 as
// shim_bw's are, one wrapper a class (the classes share selectors), and the three MTLTexture view methods, of their
// public prototypes.
#define SHIM_ETC_MAKERS 2
typedef struct {
	SEL sel[SHIM_ETC_MAKERS];
	shim_bw_fn orig[SHIM_ETC_MAKERS];
} shim_etc_makers;
static shim_etc_makers shim_etc_dev, shim_etc_heap;
static shim_bw_ret shim_etc_make(const shim_etc_makers* t, id self, SEL sel, id d, uint64_t a3, uint64_t a4, uint64_t a5,
	uint64_t a6, uint64_t a7)
{
	shim_bw_fn orig = NULL;
	for (size_t i = 0; i < SHIM_ETC_MAKERS && !orig; i++)
		if (t->sel[i] == sel)
			orig = t->orig[i];
	shim_etc_call c = { pthread_getspecific(shim_etc_tls), d, NULL };
	pthread_setspecific(shim_etc_tls, &c);
	shim_bw_ret r = orig(self, sel, d, a3, a4, a5, a6, a7);
	pthread_setspecific(shim_etc_tls, c.prev);
	return r;
}
static shim_bw_ret shim_etc_make_dev(id self, SEL sel, id d, uint64_t a3, uint64_t a4, uint64_t a5, uint64_t a6, uint64_t a7)
{
	return shim_etc_make(&shim_etc_dev, self, sel, d, a3, a4, a5, a6, a7);
}
static shim_bw_ret shim_etc_make_heap(id self, SEL sel, id d, uint64_t a3, uint64_t a4, uint64_t a5, uint64_t a6, uint64_t a7)
{
	return shim_etc_make(&shim_etc_heap, self, sel, d, a3, a4, a5, a6, a7);
}
typedef struct { unsigned long location, length; } shim_etc_range;
typedef struct { uint8_t red, green, blue, alpha; } shim_etc_swizzle;
static id (*shim_etc_view1_orig)(id, SEL, uint64_t);
static id (*shim_etc_view2_orig)(id, SEL, uint64_t, uint64_t, shim_etc_range, shim_etc_range);
static id (*shim_etc_view3_orig)(id, SEL, uint64_t, uint64_t, shim_etc_range, shim_etc_range, shim_etc_swizzle);
#define SHIM_ETC_VIEW(call) \
	shim_etc_call c = { pthread_getspecific(shim_etc_tls), NULL, self }; \
	pthread_setspecific(shim_etc_tls, &c); \
	id r = call; \
	pthread_setspecific(shim_etc_tls, c.prev); \
	return r
static id shim_etc_view1(id self, SEL sel, uint64_t pf)
{
	SHIM_ETC_VIEW(shim_etc_view1_orig(self, sel, pf));
}
static id shim_etc_view2(id self, SEL sel, uint64_t pf, uint64_t type, shim_etc_range levels, shim_etc_range slices)
{
	SHIM_ETC_VIEW(shim_etc_view2_orig(self, sel, pf, type, levels, slices));
}
static id shim_etc_view3(id self, SEL sel, uint64_t pf, uint64_t type, shim_etc_range levels, shim_etc_range slices,
	shim_etc_swizzle swizzle)
{
	SHIM_ETC_VIEW(shim_etc_view3_orig(self, sel, pf, type, levels, slices, swizzle));
}

// getBytes and replaceRegion: of a texture whose blocks MTLSimDriver copies as they are, a view of one too. Its plain
// copy takes bytesPerRow for every row of texels: four rows for each row of blocks the caller has (simshim_etc.h).
// Measured on iOS 27.3: getBytes of a 16x16 EAC_RGBA8 level with bytesPerRow 64 wrote 1024 bytes for the caller's
// 256 (without room after them the process later crashed in the heap), and replaceRegion: of those 256 bytes at the end
// of a page with a PROT_NONE page after it faulted. So both go through a scratch of what the copy takes: getBytes reads
// into it and gives the caller the region's blocks, replaceRegion: puts the caller's blocks in it, and the bytes between
// the caller's rows are left alone. 4 KB of guard bytes follow the scratch: one that getBytes wrote is said, and the
// caller's bytes are left as they were. A bytesPerRow shorter than the region's row of blocks is refused, with a line. The
// six-argument getBytes is wrapped; the four-argument one reaches it through shim_getbytes4 (bytesPerImage 0, slice 0),
// which goes in wherever both methods are of MTLTexture's prototype, which the install checks here too. Both forms of
// replaceRegion: are wrapped. In iOS 27.3's MTLSimDriver the four-argument one calls the six-argument one, so its blocks go
// through two scratches, and arrive the same.
#define SHIM_ETC_GUARD 4096
typedef struct { uint64_t origin[3], size[3]; } shim_etc_region;   // MTLRegion
static bool shim_etc_blocks(id self, uint64_t pf)
{
	return shim_bc(pf) || (shim_etc_passes(pf) && shim_etc_u64(self, shim_etc_sel_dpf) == pf);
}
// a scratch of the *n bytes the copy takes, zeroed, and the guard after it, or NULL (with a line)
static uint8_t* shim_etc_scratch(const char* call, uint64_t pf, uint64_t bpr, uint64_t bpi, const uint64_t size[3], uint64_t* n)
{
	bool narrow = bpr < shim_etc_row_bytes(pf, size[0]);
	*n = narrow ? 0 : shim_etc_copied_bytes(bpr, bpi, size[1], size[2]);
	uint8_t* scratch = *n && *n <= SIZE_MAX - SHIM_ETC_GUARD ? calloc(1, *n + SHIM_ETC_GUARD) : NULL;
	pthread_mutex_lock(&shim_etc_lock);
	if (shim_etc_first_say((pf & 0xffff) | (uint64_t) (uint8_t) call[0] << 48 | (scratch ? 3ull : 4ull) << 56))
		fprintf(stderr, "simshim: %s a texture of MTLPixelFormat %llu %s\n", call, (unsigned long long) pf,
			scratch ? "goes through a scratch: MTLSimDriver copies bytesPerRow for every row of texels, not of blocks" :
			narrow ? "is refused: bytesPerRow is shorter than a row of blocks" : "is refused: no memory for its scratch");
	pthread_mutex_unlock(&shim_etc_lock);
	return scratch;
}
static void (*shim_etc_getbytes_orig)(id, SEL, void*, uint64_t, uint64_t, shim_etc_region, uint64_t, uint64_t);
static void shim_etc_getbytes(id self, SEL sel, void* bytes, uint64_t bpr, uint64_t bpi, shim_etc_region region,
	uint64_t level, uint64_t slice)
{
	uint64_t pf = shim_etc_u64(self, shim_etc_sel_pf), n, past = 0, far = 0;
	if (!shim_etc_blocks(self, pf)) {
		shim_etc_getbytes_orig(self, sel, bytes, bpr, bpi, region, level, slice);
		return;
	}
	uint8_t* scratch = shim_etc_scratch("getBytes of", pf, bpr, bpi, region.size, &n);
	if (!scratch)
		return;
	memset(scratch + n, 0xa5, SHIM_ETC_GUARD);
	shim_etc_getbytes_orig(self, sel, scratch, bpr, bpi, region, level, slice);
	for (uint64_t i = 0; i < SHIM_ETC_GUARD; i++)
		if (scratch[n + i] != 0xa5) {
			past++;
			far = i + 1;
		}
	if (past)
		fprintf(stderr, "simshim: getBytes of a texture of MTLPixelFormat %llu, level %llu (%llux%llux%llu, bytesPerRow "
			"%llu): MTLSimDriver wrote %llu bytes past the %llu it was measured to write, the farthest at +%llu; the "
			"caller's bytes are left as they were\n", (unsigned long long) pf, (unsigned long long) level,
			(unsigned long long) region.size[0], (unsigned long long) region.size[1], (unsigned long long) region.size[2],
			(unsigned long long) bpr, (unsigned long long) past, (unsigned long long) n, (unsigned long long) far);
	else
		shim_etc_copy_blocks(bytes, scratch, pf, bpr, bpi, region.size[0], region.size[1], region.size[2]);
	free(scratch);
}

static void (*shim_etc_replace4_orig)(id, SEL, shim_etc_region, uint64_t, const void*, uint64_t);
static void (*shim_etc_replace6_orig)(id, SEL, shim_etc_region, uint64_t, uint64_t, const void*, uint64_t, uint64_t);
// *blocks: whether the texture's blocks are copied as they are (else the caller's bytes go as they are); the scratch
// holding the caller's blocks, or NULL (with a line)
static uint8_t* shim_etc_replace_scratch(id self, const void* bytes, uint64_t bpr, uint64_t bpi,
	const shim_etc_region* region, bool* blocks)
{
	uint64_t pf = shim_etc_u64(self, shim_etc_sel_pf), n;
	const uint64_t* size = region->size;
	*blocks = shim_etc_blocks(self, pf);
	uint8_t* scratch = *blocks ? shim_etc_scratch("replaceRegion of", pf, bpr, bpi, size, &n) : NULL;
	if (scratch)
		shim_etc_copy_blocks(scratch, bytes, pf, bpr, bpi, size[0], size[1], size[2]);
	return scratch;
}
static void shim_etc_replace4(id self, SEL sel, shim_etc_region region, uint64_t level, const void* bytes, uint64_t bpr)
{
	bool blocks;
	uint8_t* scratch = shim_etc_replace_scratch(self, bytes, bpr, 0, &region, &blocks);
	if (!blocks) {
		shim_etc_replace4_orig(self, sel, region, level, bytes, bpr);
		return;
	}
	if (scratch) {
		shim_etc_replace4_orig(self, sel, region, level, scratch, bpr);
		free(scratch);
	}
}
static void shim_etc_replace6(id self, SEL sel, shim_etc_region region, uint64_t level, uint64_t slice, const void* bytes,
	uint64_t bpr, uint64_t bpi)
{
	bool blocks;
	uint8_t* scratch = shim_etc_replace_scratch(self, bytes, bpr, bpi, &region, &blocks);
	if (!blocks) {
		shim_etc_replace6_orig(self, sel, region, level, slice, bytes, bpr, bpi);
		return;
	}
	if (scratch) {
		shim_etc_replace6_orig(self, sel, region, level, slice, scratch, bpr, bpi);
		free(scratch);
	}
}

// The methods of class k that make a texture of a descriptor, named in names (the required ones first, need of them),
// of a type shim_bw forwards, into t; NULL, or what is missing.
static const char* shim_etc_makers_of(Class k, const char* const* names, size_t n, size_t need, shim_etc_makers* t,
	Method* m)
{
	for (size_t i = 0; i < n; i++) {
		m[i] = class_getInstanceMethod(k, sel_registerName(names[i]));
		if ((!m[i] || !shim_bw_types(m[i])) && i < need)
			return names[i];
		if (m[i] && !shim_bw_types(m[i]))
			m[i] = NULL;
		t->sel[i] = m[i] ? method_getName(m[i]) : NULL;
		t->orig[i] = m[i] ? (shim_bw_fn) method_getImplementation(m[i]) : NULL;
	}
	return NULL;
}
static void shim_etc_put(Class k, Method m, IMP imp)
{
	if (m && !class_addMethod(k, method_getName(m), imp, method_getTypeEncoding(m)))
		method_setImplementation(m, imp);
}
// k's method of name where it is MTLTexture's, of its prototype (the protocol's type encoding), else NULL.
static Method shim_etc_texture_method(Class k, Protocol* p, const char* name)
{
	SEL sel = sel_registerName(name);
	Method m = class_getInstanceMethod(k, sel);
	struct objc_method_description want = { 0 };
	if (p)
		want = protocol_getMethodDescription(p, sel, true, true);
	if (p && !want.types)
		want = protocol_getMethodDescription(p, sel, false, true);
	return m && want.types && strcmp(method_getTypeEncoding(m), want.types) == 0 ? m : NULL;
}
static const char* shim_etc_install(Class tex, Class dev, Class heap, Method fmt)
{
	// (not the IOSurface and shared textures makers: the hosts answer is for an image of its own, and those
	// textures are decoded as before, with the line of a call no wrapper covers)
	static const char* const dev_names[] = { "newTextureWithDescriptor:", "heapTextureSizeAndAlignWithDescriptor:" };
	static const char* const heap_names[] = { "newTextureWithDescriptor:", "newTextureWithDescriptor:offset:" };
	static const char* const view_names[] = { "newTextureViewWithPixelFormat:",
		"newTextureViewWithPixelFormat:textureType:levels:slices:",
		"newTextureViewWithPixelFormat:textureType:levels:slices:swizzle:" };
	static const char* const getbytes_names[] = { "getBytes:bytesPerRow:fromRegion:mipmapLevel:",
		"getBytes:bytesPerRow:bytesPerImage:fromRegion:mipmapLevel:slice:" };
	static const char* const replace_names[] = { "replaceRegion:mipmapLevel:withBytes:bytesPerRow:",
		"replaceRegion:mipmapLevel:slice:withBytes:bytesPerRow:bytesPerImage:" };
	static const char* const size_names[] = { "width", "height", "textureType" };
	Method dm[2], hm[2], vm[3], gm[2], rm[2];
	const char* missing;
	if (strcmp(method_getTypeEncoding(fmt), "Q24@0:8Q16") != 0)
		return "+[MTLSimTexture getDecompressedFormat:]";
	shim_etc_sel_pf = sel_registerName("pixelFormat");
	shim_etc_sel_dpf = sel_registerName("decompressedPixelFormat");
	Method pf = class_getInstanceMethod(tex, shim_etc_sel_pf), dpf = class_getInstanceMethod(tex, shim_etc_sel_dpf);
	if (!pf || !dpf || strcmp(method_getTypeEncoding(pf), "Q16@0:8") != 0 || strcmp(method_getTypeEncoding(dpf), "Q16@0:8") != 0)
		return "-[MTLSimTexture decompressedPixelFormat]";
	if ((missing = shim_etc_makers_of(dev, dev_names, 2, 2, &shim_etc_dev, dm)) ||
	    (missing = shim_etc_makers_of(heap, heap_names, 2, 2, &shim_etc_heap, hm)))
		return missing;
	Protocol* p = objc_getProtocol("MTLTexture");
	for (size_t i = 0; i < 3; i++)
		if (!(vm[i] = shim_etc_texture_method(tex, p, view_names[i])))
			return view_names[i];
	for (size_t i = 0; i < 2; i++)
		if (!(gm[i] = shim_etc_texture_method(tex, p, getbytes_names[i])))
			return getbytes_names[i];
	for (size_t i = 0; i < 2; i++)
		if (!(rm[i] = shim_etc_texture_method(tex, p, replace_names[i])))
			return replace_names[i];
	for (size_t i = 0; i < 3; i++) {
		Method m = class_getInstanceMethod(tex, sel_registerName(size_names[i]));
		if (!m || strcmp(method_getTypeEncoding(m), "Q16@0:8") != 0)
			return size_names[i];
	}
	if (pthread_key_create(&shim_etc_tls, NULL) != 0)
		return "a thread key";
	shim_etc_sel_usage = sel_registerName("usage");
	shim_etc_sel_type = sel_registerName("textureType");
	shim_etc_sel_options = sel_registerName("resourceOptions");
	// the originals first: once a wrapper is visible another thread may call it
	shim_etc_view1_orig = (typeof(shim_etc_view1_orig)) method_getImplementation(vm[0]);
	shim_etc_view2_orig = (typeof(shim_etc_view2_orig)) method_getImplementation(vm[1]);
	shim_etc_view3_orig = (typeof(shim_etc_view3_orig)) method_getImplementation(vm[2]);
	shim_etc_getbytes_orig = (typeof(shim_etc_getbytes_orig)) method_getImplementation(gm[1]);
	shim_etc_replace4_orig = (typeof(shim_etc_replace4_orig)) method_getImplementation(rm[0]);
	shim_etc_replace6_orig = (typeof(shim_etc_replace6_orig)) method_getImplementation(rm[1]);
	shim_etc_orig = (uint64_t (*)(id, SEL, uint64_t)) method_getImplementation(fmt);
	for (size_t i = 0; i < 2; i++)
		shim_etc_put(dev, dm[i], (IMP) shim_etc_make_dev);
	for (size_t i = 0; i < 2; i++)
		shim_etc_put(heap, hm[i], (IMP) shim_etc_make_heap);
	shim_etc_put(tex, vm[0], (IMP) shim_etc_view1);
	shim_etc_put(tex, vm[1], (IMP) shim_etc_view2);
	shim_etc_put(tex, vm[2], (IMP) shim_etc_view3);
	shim_etc_put(tex, gm[1], (IMP) shim_etc_getbytes);
	shim_etc_put(tex, rm[0], (IMP) shim_etc_replace4);
	shim_etc_put(tex, rm[1], (IMP) shim_etc_replace6);
	// the hook last: every call it answers from here on comes through a wrapper or says it did not
	method_setImplementation(fmt, (IMP) shim_etc_format);
	return NULL;
}
static void shim_etc_added(const struct mach_header* mh, intptr_t slide)
{
	(void) mh; (void) slide;
	if (__atomic_load_n(&shim_etc_done, __ATOMIC_ACQUIRE))
		return;
	Class t = objc_getClass("MTLSimTexture"), dev = objc_getClass("MTLSimDevice"), heap = objc_getClass("MTLSimHeap");
	Method m = t ? class_getClassMethod(t, sel_registerName("getDecompressedFormat:")) : NULL;
	if (!m || !dev || !heap || __atomic_exchange_n(&shim_etc_done, true, __ATOMIC_ACQ_REL))
		return;
	const char* missing = shim_etc_install(t, dev, heap, m);
	if (missing)
		fprintf(stderr, "simshim: %s is not the one ETC2 and EAC textures were written for: MTLSimDriver decodes every "
			"ETC2 and EAC texture\n", missing);
}
__attribute__((constructor)) static void shim_etc_setup(void)
{
	_dyld_register_func_for_add_image(shim_etc_added);
}

// -[MTLSimTexture getBytes:bytesPerRow:fromRegion:mipmapLevel:] reads level 0 whatever level it is given (iOS 27.3,
// measured with none of libsimshim's MTLSimTexture hooks in): at levels 1-4 of a plain 16x16x5 RGBA8Unorm
// texture, and of slice 0 of a 2D-array one, it returns level 0's top-left region of the asked size, metalhostd being
// asked for level 0 with the region and bytesPerRow of the asked level, and for a texture MTLSimDriver decodes (ETC2,
// EAC) level 0's first blocks. The six-argument getBytes:bytesPerRow:bytesPerImage:fromRegion:mipmapLevel:slice:
// reads every level right, and the four-argument replaceRegion writes every level right. So the four-argument
// getBytes becomes the six-argument one, with the same region, bytesPerRow and level, bytesPerImage 0 and slice 0.
// Put in by its own add-image hook (and after every dlopen), once, on every platform; left out, with one line, when
// either method is not of MTLTexture's prototype. Nothing of the four-argument method is kept (the wrapper sends the
// six-argument selector), and an install that finds the wrapper in place leaves it.
typedef struct { uint64_t origin[3], size[3]; } shim_region;   // MTLRegion
static SEL shim_getbytes6_sel;
static bool shim_getbytes_done;
static void shim_getbytes4(id self, SEL sel, void* bytes, uint64_t bpr, shim_region region, uint64_t level)
{
	(void) sel;
	((void (*)(id, SEL, void*, uint64_t, uint64_t, shim_region, uint64_t, uint64_t)) objc_msgSend)(self,
		shim_getbytes6_sel, bytes, bpr, 0, region, level, 0);
}
// NULL, or the method of tex that is not of MTLTexture's prototype
static const char* shim_getbytes_install(Class tex)
{
	static const char* const names[2] = { "getBytes:bytesPerRow:fromRegion:mipmapLevel:",
		"getBytes:bytesPerRow:bytesPerImage:fromRegion:mipmapLevel:slice:" };
	// the prototypes of the SDK's Metal headers (MTLRegion is two structs of three NSUInteger)
	static const char* const types[2] = { "v88@0:8^v16Q24{?={?=QQQ}{?=QQQ}}32Q80",
		"v104@0:8^v16Q24Q32{?={?=QQQ}{?=QQQ}}40Q88Q96" };
	Method m[2];
	for (size_t i = 0; i < 2; i++)
		if (!(m[i] = class_getInstanceMethod(tex, sel_registerName(names[i]))) ||
		    strcmp(method_getTypeEncoding(m[i]), types[i]) != 0)
			return names[i];
	if (method_getImplementation(m[0]) == (IMP) shim_getbytes4)
		return NULL;
	shim_getbytes6_sel = method_getName(m[1]);
	if (!class_addMethod(tex, method_getName(m[0]), (IMP) shim_getbytes4, method_getTypeEncoding(m[0])))
		method_setImplementation(m[0], (IMP) shim_getbytes4);
	return NULL;
}
static void shim_getbytes_added(const struct mach_header* mh, intptr_t slide)
{
	(void) mh; (void) slide;
	if (__atomic_load_n(&shim_getbytes_done, __ATOMIC_ACQUIRE))
		return;
	Class t = objc_getClass("MTLSimTexture");
	if (!t || __atomic_exchange_n(&shim_getbytes_done, true, __ATOMIC_ACQ_REL))
		return;
	const char* missing = shim_getbytes_install(t);
	if (missing)
		fprintf(stderr, "simshim: -[MTLSimTexture %s] is not of MTLTexture's prototype: the four-argument getBytes "
			"stays MTLSimDriver's, which reads level 0 at every level\n", missing);
}
__attribute__((constructor)) static void shim_getbytes_setup(void)
{
	_dyld_register_func_for_add_image(shim_getbytes_added);
}

// dyld calls the add-image callbacks of a dlopen before the image's classes are registered: Metal loads its
// simulator driver (MTLSimDriver, MTLSimDevice) with dlopen when the first device is made, so a process that loaded
// nothing after it never got the pipeline hook (and one that dlopens Metal itself, the library hook). After the real
// dlopen returns its classes are there: the hooks not in yet are tried again.
// The real one is dlopen_from with the caller's address: dyld resolves @loader_path and the caller's LC_RPATH from
// the address dlopen was called from, which behind this interposer was libsimshim (a dlopen("@loader_path/x") looked
// in host/simshim/arm64/compat). Both through SHIM_REAL (#231).
extern void* dlopen_from(const char* path, int mode, void* addressInCaller) __attribute__((weak_import));
static void shim_applibs_load(void);
void shim_tile_load(void);   // simshim_tile.m
void shim_arkit_load(void);   // simshim_arkit.c
void shim_nfc_load(void);   // simshim_nfc.c
void shim_present_load(void);   // simshim_present.m
void shim_residency_load(void);   // simshim_residency.c
void shim_mtl4_load(void);   // simshim_mtl4.m
void shim_mesh_load(void);   // simshim_mesh.m
void shim_respond_load(void);   // simshim_respond.c
void shim_coverage_load(void);   // simshim_coverage.m
void shim_icb_load(void);   // simshim_icb.m
void shim_mtlio_load(void);   // simshim_mtlio.m
void shim_link_load(void);   // simshim_link.m
void shim_carry_load(void);   // simshim_carry.m
void shim_blit_load(void);   // simshim_blit.m
void shim_sizes_load(void);   // simshim_sizes.c
void shim_pipelines_load(void);   // simshim_pipelines.m
void shim_reflect_load(void);   // simshim_reflect.m
void shim_rows_load(void);   // simshim_rows.c
bool shim_link_on(void);   // simshim_link.m
bool shim_mtl4_on(void);   // simshim_mtl4.m
bool shim_carry_on(void);   // simshim_carry.m
bool shim_respond_on(void);   // simshim_respond.c
bool shim_sizes_on(void);   // simshim_sizes.c
bool shim_reflect_on(void);   // simshim_reflect.m
bool shim_rows_on(void);   // simshim_rows.c
// The hook groups a system process (Apple's client: not a user-installed app) may install, in one place. The hooks
// line carries this list, test_simshim_hooks reads it, and boot-run fails a row whose system process names a group
// outside it: a new group is a user app's only until it is added here.
#define SHIM_SYSTEM_GROUPS "mtl4,tile,lossless,carry,blit,pipelines,rows"
// Boot rows (tools: boot-run) see which of libsimshim's hook groups each process installs: with
// SIMULATOR_ISIM_HOOKLOG set (a path in the device), one line per process that loads Metal, appended with one write
// once MTLSimDriver is in: "simshim: hooks pid=<pid> user=<0|1> groups=<a,b|-> system=<SHIM_SYSTEM_GROUPS>
// exe=<path>". user is
// simshim_userapp.h's answer; groups are this process's decisions: link (simshim_link.m), rid (real resource IDs and
// argument buffers tier 2: shim_names_texture_ids), mtl4, tile, lossless (with the families), carry, respond, blit
// (simshim_blit.m, every process), sizes, reflect, rows (where the driver is one simshim_rows.c knows; its first row still decides). Apple's client processes must have no link, rid, respond, sizes or reflect (int-3.5 cand3: the
// linked-function client in SpringBoard took the foreground layers off Home's app icons). Unset: nothing.
static void shim_hooks_report(void)
{
	static int said;
	if (__atomic_load_n(&said, __ATOMIC_ACQUIRE) || !objc_getClass("MTLSimDevice") ||
		__atomic_exchange_n(&said, 1, __ATOMIC_ACQ_REL))
		return;
	const char* path = getenv("SIMULATOR_ISIM_HOOKLOG");
	if (!path || !*path)
		return;
	char exe[1024] = "";
	uint32_t n = sizeof exe;
	const char* data = getenv("SIMULATOR_SHARED_RESOURCES_DIRECTORY");
	if (!data || !*data)
		data = getenv("IPHONE_SHARED_RESOURCES_DIRECTORY");
	bool got = _NSGetExecutablePath(exe, &n) == 0, user = got && shim_user_app(exe, data);
	struct { const char* name; bool on; } g[] = {
		{ "link", shim_link_on() }, { "rid", shim_names_texture_ids() }, { "mtl4", shim_mtl4_on() }, { "tile", true },
		{ "lossless", shim_fam_mode != 0 }, { "carry", shim_carry_on() }, { "respond", shim_respond_on() },
		{ "blit", true }, { "sizes", shim_sizes_on() }, { "reflect", shim_reflect_on() }, { "pipelines", true },
		{ "rows", shim_rows_on() },
	};
	char groups[128] = "";
	for (size_t i = 0; i < sizeof g / sizeof *g; i++)
		if (g[i].on)
			snprintf(groups + strlen(groups), sizeof groups - strlen(groups), "%s%s", *groups ? "," : "", g[i].name);
	char line[1200];
	int len = snprintf(line, sizeof line, "simshim: hooks pid=%d user=%d groups=%s system=%s exe=%s\n", (int) getpid(),
		user, *groups ? groups : "-", SHIM_SYSTEM_GROUPS, got ? exe : "?");
	if (len <= 0)
		return;
	if ((size_t) len >= sizeof line) {
		len = sizeof line - 1;
		line[len - 1] = '\n';
	}
	int fd = open(path, O_WRONLY | O_APPEND | O_CREAT | O_CLOEXEC, 0644);
	if (fd < 0)
		return;
	ssize_t w = write(fd, line, (size_t) len);
	(void) w;
	close(fd);
}
static void* shim_metal_dlopen(const char* path, int mode)
{
	void* caller = __builtin_return_address(0);
	void* h = &dlopen_from ? SHIM_REAL(dlopen_from)(path, mode, caller) : SHIM_REAL(dlopen)(path, mode);
	if (h && shim_mtllib_on && !__atomic_load_n(&shim_mtllib_done, __ATOMIC_ACQUIRE))
		shim_mtllib_added(NULL, 0);
	if (h && shim_mtlerr_on && !__atomic_load_n(&shim_mtlerr_done, __ATOMIC_ACQUIRE))
		shim_mtlerr_added(NULL, 0);
	if (h && shim_fam_mode && !__atomic_load_n(&shim_fam_done, __ATOMIC_ACQUIRE))
		shim_fam_added(NULL, 0);
	if (h && !__atomic_load_n(&shim_etc_done, __ATOMIC_ACQUIRE))
		shim_etc_added(NULL, 0);
	if (h && !__atomic_load_n(&shim_getbytes_done, __ATOMIC_ACQUIRE))
		shim_getbytes_added(NULL, 0);
	if (h) {
		shim_applibs_load();
		shim_tile_load();
		shim_arkit_load();
		shim_nfc_load();
		shim_present_load();
		shim_residency_load();
		shim_mtl4_load();
		shim_mesh_load();
		shim_respond_load();
		shim_coverage_load();
		shim_icb_load();
		shim_mtlio_load();
		shim_link_load();
		shim_carry_load();
		shim_blit_load();
		shim_sizes_load();
		shim_pipelines_load();
		shim_reflect_load();
		shim_rows_load();
		shim_hooks_report();
	}
	return h;
}
DYLD_INTERPOSE(shim_metal_dlopen, dlopen)

// Platforms 2 debug (X86SIM_XR_INLOG=1): what RealitySimulation's digitizer input sees
extern int64_t IOHIDEventGetIntegerValue(void*, uint32_t) __attribute__((weak_import));
extern uint64_t IOHIDEventGetSenderID(void*) __attribute__((weak_import));
extern uint32_t IOHIDEventGetType(void*) __attribute__((weak_import));
extern CFArrayRef IOHIDEventGetChildren(void*) __attribute__((weak_import));
static void (*in_handle_orig)(id, SEL, void*);
static void in_handle(id self, SEL sel, void* ev)
{
	if (ev && IOHIDEventGetType) {
		CFArrayRef ch = IOHIDEventGetChildren(ev);
		fprintf(stderr, "simshim: RSDigitizerInput event type %u sender %#llx field6 %lld children %ld\n", IOHIDEventGetType(ev),
			(unsigned long long) IOHIDEventGetSenderID(ev), (long long) IOHIDEventGetIntegerValue(ev, 6), ch ? (long) CFArrayGetCount(ch) : -1L);
	}
	in_handle_orig(self, sel, ev);
}
static void in_added(const struct mach_header* mh, intptr_t slide)
{
	(void) mh; (void) slide;
	static bool done;
	Class c = objc_getClass("RSDigitizerInput");
	Method m = c ? class_getInstanceMethod(c, sel_registerName("handleEvent:")) : NULL;
	if (done || !m) return;
	done = true;
	in_handle_orig = (void (*)(id, SEL, void*)) method_setImplementation(m, (IMP) in_handle);
	fprintf(stderr, "simshim: hooked RSDigitizerInput handleEvent:\n");
}
// X86SIM_XR_HOOKS="Class:sel,Class:sel" (debug): log each call of these one-argument methods (first 40 per method)
#define HK_MAX 8
static struct { char cls[96], sel[96]; IMP orig; int n; bool done; } hk[HK_MAX];
static int hk_count;
#define HK_FN(k) static void* hk_fn##k(id self, SEL sel, void* a) { \
	if (hk[k].n++ < 40) { \
		uint32_t t = (a && IOHIDEventGetType && strstr(hk[k].sel, "vent")) ? IOHIDEventGetType(a) : 0; \
		fprintf(stderr, "simshim: hook -[%s %s] arg %p (hid type %u)\n", hk[k].cls, hk[k].sel, a, t); } \
	void* r = ((void* (*)(id, SEL, void*)) hk[k].orig)(self, sel, a); \
	if (hk[k].n < 40) fprintf(stderr, "simshim: hook -[%s %s] -> %p\n", hk[k].cls, hk[k].sel, r); \
	return r; }
HK_FN(0) HK_FN(1) HK_FN(2) HK_FN(3) HK_FN(4) HK_FN(5) HK_FN(6) HK_FN(7)
static IMP hk_fns[HK_MAX] = { (IMP) hk_fn0, (IMP) hk_fn1, (IMP) hk_fn2, (IMP) hk_fn3, (IMP) hk_fn4, (IMP) hk_fn5, (IMP) hk_fn6, (IMP) hk_fn7 };
static void hk_added(const struct mach_header* mh, intptr_t slide)
{
	(void) mh; (void) slide;
	for (int k = 0; k < hk_count; k++) {
		if (hk[k].done) continue;
		Class c = objc_getClass(hk[k].cls);
		Method m = c ? class_getInstanceMethod(c, sel_registerName(hk[k].sel)) : NULL;
		if (!m) continue;
		hk[k].done = true;
		hk[k].orig = method_setImplementation(m, hk_fns[k]);
		fprintf(stderr, "simshim: hooked -[%s %s]\n", hk[k].cls, hk[k].sel);
	}
}
__attribute__((constructor)) static void shim_in_init(void)
{
	if (getenv("X86SIM_XR_INLOG")) _dyld_register_func_for_add_image(in_added);
	const char* h = getenv("X86SIM_XR_HOOKS");
	if (!h) return;
	char buf[1024];
	snprintf(buf, sizeof buf, "%s", h);
	for (char *save = NULL, *t = strtok_r(buf, ",", &save); t && hk_count < HK_MAX; t = strtok_r(NULL, ",", &save)) {
		char* c = strchr(t, ':');
		if (!c) continue;
		*c = 0;
		snprintf(hk[hk_count].cls, sizeof hk[0].cls, "%s", t);
		snprintf(hk[hk_count].sel, sizeof hk[0].sel, "%s", c + 1);
		hk_count++;
	}
	_dyld_register_func_for_add_image(hk_added);
}

__attribute__((constructor)) static void shim_wb_init(void)
{
	const char* e = getenv("X86SIM_XR_PULSE");
	if (strcmp(getprogname(), "wakeboardd") || (e && *e == '1')) return;
	if (getenv("X86SIM_XR_ERRLOG")) {
		Method m = class_getClassMethod(objc_getClass("NSError"), sel_registerName("errorWithDomain:code:userInfo:"));
		if (m) orig_err = (void*)method_setImplementation(m, (IMP)dbg_err);
		_dyld_register_func_for_add_image(dbg_add_image);
	}
	sem_unlink("wakeboard.is-running");   // left by a wakeboardd that crashed: its successor got EACCES and aborted
	sem_t* s = sem_open("wakeboardd.first-boot", O_CREAT, 0644, 1);
	if (s == SEM_FAILED) { fprintf(stderr, "simshim: wakeboardd.first-boot: %d\n", errno); return; }
	sem_trywait(s);   // take the count if there is one, then give one back: exactly one either way
	sem_post(s);
	fprintf(stderr, "simshim: wakeboardd.first-boot given a count (no boot pulse)\n");
	// EXPERIMENT (Platforms 2): the compositor's state machine goes to Run (7) only while its "run requested" byte is
	// set (a layer asked for the display); otherwise it settles in Idle / DisplayOff and its real-time render context
	// never starts, so no layer ever gets the frame pacing it waits for. The read of that byte (ldarb w23 at
	// 0x10001a4f4 in wakeboardd 24N120) becomes mov w23, #1.
	const char* r = getenv("X86SIM_XR_RUN");
	if (r && *r == '0') return;
	const struct mach_header* mh = NULL;
	for (uint32_t i = 0; i < _dyld_image_count(); i++) {
		const char* n = _dyld_get_image_name(i);
		if (n && strlen(n) >= 23 && !strcmp(n + strlen(n) - 23, "/usr/libexec/wakeboardd")) { mh = _dyld_get_image_header(i); break; }
	}
	if (!mh) { fprintf(stderr, "simshim: wakeboardd image not found\n"); return; }
	// and from Idle the target is 4 - display-on (DisplayOff, or Idle): mov w8, #4 at 0x10001a4a0 becomes #7 (Run)
	uint32_t* insn = (uint32_t*)((uintptr_t)mh + (0x10001a4f4 - 0x100000000));
	uint32_t* insn2 = (uint32_t*)((uintptr_t)mh + (0x10001a4a0 - 0x100000000));
	if (*insn != 0x08dffd17u || *insn2 != 0x52800088u) { fprintf(stderr, "simshim: wakeboardd run check not found (%#x %#x)\n", *insn, *insn2); return; }
	const uint32_t run = 0x52800037u, to7 = 0x528000e8u;  // mov w23, #1; mov w8, #7
	if (!shim_patch_bytes(insn, &run, 4) || !shim_patch_bytes(insn2, &to7, 4)) { fprintf(stderr, "simshim: mprotect %d\n", errno); return; }
	sys_icache_invalidate(insn2, 0x60);
	fprintf(stderr, "simshim: wakeboardd always runs its compositor\n");
}

// x86Sim Platforms 2 (visionOS): RealityKit's spatial audio. When its PHASE engine fails to start (here AudioToolbox's
// AQME finds no "Default-InputOutput" device: AudioIOUnit::Initialize -10851), REPHASEContext still turns every
// scene-understanding mesh into an audio occluder, and -[PHASEMaterial initWithEngine:...] throws "Cannot create a
// PHASEMaterial with nil or invalid PHASEEngine": backboardd (the RealityKit render server) aborted every few seconds
// and the compositor never got a frame. Without an engine the occluder calls do nothing (occluders only shape sound).
static id (*shim_re_create_orig)(id, SEL, const void*);
static void (*shim_re_void_orig[4])(id, SEL, const void*);
static bool shim_re_noengine(id self)
{
	id e = ((id (*)(id, SEL)) objc_msgSend)(self, sel_registerName("maybeEngine"));
	static bool said;
	if (!e && !said) {
		said = true;
		write(2, "simshim: RealityKit has no audio engine: audio occluders skipped\n", 65);
	}
	return e == nil;
}
static id shim_re_create(id self, SEL sel, const void* o)
{
	return shim_re_noengine(self) ? nil : shim_re_create_orig(self, sel, o);
}
#define SHIM_RE_VOID(k) static void shim_re_void##k(id self, SEL sel, const void* o) \
	{ if (!shim_re_noengine(self)) shim_re_void_orig[k](self, sel, o); }
SHIM_RE_VOID(0) SHIM_RE_VOID(1) SHIM_RE_VOID(2) SHIM_RE_VOID(3)
static void shim_re_added(const struct mach_header* mh, intptr_t slide)
{
	static bool done;
	(void) mh; (void) slide;
	if (done)
		return;
	Class c = objc_getClass("REPHASEContext");
	if (!c || !class_getInstanceMethod(c, sel_registerName("maybeEngine")))
		return;
	done = true;
	Method m = class_getInstanceMethod(c, sel_registerName("createPHASEShapeAndOccluder:"));
	if (m)
		shim_re_create_orig = (id (*)(id, SEL, const void*)) method_setImplementation(m, (IMP) shim_re_create);
	static const char* const sels[4] = { "addOccluder:", "updateOccluder:", "applyOccluderAdditions:", "applyOccluderUpdates:" };
	IMP imps[4] = { (IMP) shim_re_void0, (IMP) shim_re_void1, (IMP) shim_re_void2, (IMP) shim_re_void3 };
	for (int k = 0; k < 4; k++) {
		m = class_getInstanceMethod(c, sel_registerName(sels[k]));
		if (m)
			shim_re_void_orig[k] = (void (*)(id, SEL, const void*)) method_setImplementation(m, imps[k]);
	}
}
__attribute__((constructor)) static void shim_re_init(void)
{
	_dyld_register_func_for_add_image(shim_re_added);
}

// x86Sim Platforms 2 (visionOS): SurfBoard blanks the headset like a phone's auto-lock. Without user activity its
// user-active display assertion lapses right after boot ("Display assertions updated ... displayActive: 0" ->
// "Transitioning headset to not in use..." -> "Display will blank"), it locks the system and RealitySimulation puts its
// black reveal dome back over everything ("SurfBoard Display Blank" obscure assertion): the simulator showed black.
// A simulator display stays on (as the iOS simulator's never auto-locks). X86SIM_XR_BLANK=1 keeps SurfBoard's behavior.
// -[SFBDisplayController _queue_blankHeadsetIfNeeded:] is objc_direct (no method to swizzle): its first instruction
// (sub sp, sp, #0x50 at 0x22d278 in SurfBoardFramework 24N120) becomes ret.
__attribute__((constructor)) static void shim_sfb_init(void)
{
	const char* e = getenv("X86SIM_XR_BLANK");
	if ((e && *e == '1') || strcmp(getprogname(), "SurfBoard"))
		return;
	const struct mach_header* mh = NULL;
	for (uint32_t i = 0; i < _dyld_image_count(); i++) {
		const char* n = _dyld_get_image_name(i);
		size_t l = n ? strlen(n) : 0;
		if (l >= 19 && !strcmp(n + l - 19, "/SurfBoardFramework")) { mh = _dyld_get_image_header(i); break; }
	}
	if (!mh) { fprintf(stderr, "simshim: SurfBoardFramework not loaded: headset blank kept\n"); return; }
	// and -[SFBDisplayController _queue_acquireUserPresentDisplayBlankAssertionIfNeeded] (direct too, 0x22ca34: cbz x0),
	// which obscures the display while no user presence is detected
	uint32_t* insn = (uint32_t*)((uintptr_t)mh + 0x22d278);
	uint32_t* insn2 = (uint32_t*)((uintptr_t)mh + 0x22ca34);
	if (*insn != 0xd10143ffu || *insn2 != 0xb40006c0u) {
		fprintf(stderr, "simshim: SurfBoard headset blank not found (%#x %#x): kept\n", *insn, *insn2);
		return;
	}
	const uint32_t ret = 0xd65f03c0u;
	if (!shim_patch_bytes(insn, &ret, 4) || !shim_patch_bytes(insn2, &ret, 4)) { fprintf(stderr, "simshim: mprotect %d\n", errno); return; }
	sys_icache_invalidate(insn2, 0x848);
	fprintf(stderr, "simshim: SurfBoard never blanks the headset (simulator display stays on)\n");
}

// x86Sim Platforms 2 (visionOS): a worn headset. SurfBoard counts a user as present from the headset's gaze or
// proximity signals (in Xcode, Simulator.app feeds gaze samples: -[SFBHeadset _simulator_updateGazeSample:error:]).
// With neither, the headset is never "in use": the system stays locked from boot ("Performing keybag lock
// immediately", isLayoutLocked 1), the Digital Crown's Home UI is refused ("Cannot show home when device is not
// allowing it") and the lock screen never comes up. Here the headset reports proximity, as one being worn does:
// -[SFBHeadset isProximityPresent] answers YES and the presence monitor gets the don event its headset would send.
// X86SIM_XR_PRESENCE=0: no simulated wearer.
static Boolean (*shim_sfb_prox_orig)(id, SEL);
static id (*shim_sfb_upm_init_orig)(id, SEL, id, id);
static Boolean shim_sfb_prox(id self, SEL sel)
{
	(void) self; (void) sel;
	return true;
}
static id shim_sfb_upm_init(id self, SEL sel, id headset, id queue)
{
	id m = shim_sfb_upm_init_orig(self, sel, headset, queue);
	if (!m || !headset || !queue)
		return m;
	SEL don = sel_registerName("headset:proximityPresenceDidChange:timestamp:");
	Method dm = class_getInstanceMethod(object_getClass(m), don);
	if (!dm) { write(2, "simshim: SFBUserPresenceMonitor has no proximity handler\n", 57); return m; }
	char t[16] = { 0 };
	method_getArgumentType(dm, 4, t, sizeof t);
	bool dbl = t[0] == 'd';
	dispatch_after(dispatch_time(DISPATCH_TIME_NOW, 2 * NSEC_PER_SEC), (dispatch_queue_t) queue, ^{
		if (dbl)
			((void (*)(id, SEL, id, BOOL, double)) objc_msgSend)(m, don, headset, YES, (double) clock_gettime_nsec_np(CLOCK_UPTIME_RAW) / 1e9);
		else
			((void (*)(id, SEL, id, BOOL, uint64_t)) objc_msgSend)(m, don, headset, YES, mach_absolute_time());
		write(2, "simshim: simulated headset worn (proximity present)\n", 52);
	});
	return m;
}
// and the unlock that follows a wearer on a device without a passcode: SurfBoard locks the keybag at boot and only a
// lock screen interaction (SleepLockScreen, never shown here) asks to unlock. -[SFBLockScreenController
// unlockWithRequest:completion:] with an SFBSUnlockRequest, sent on the display controller's queue.
static void (*shim_sfb_setlsc_orig)(id, SEL, id);
static void shim_sfb_setlsc(id self, SEL sel, id lsc)
{
	shim_sfb_setlsc_orig(self, sel, lsc);
	if (!lsc)
		return;
	id q = ((id (*)(id, SEL)) objc_msgSend)(self, sel_registerName("queue"));
	Class rc = objc_getClass("SFBSUnlockRequest");
	if (!q || !rc) { write(2, "simshim: no queue or SFBSUnlockRequest: no boot unlock\n", 55); return; }
	CFRetain((CFTypeRef) lsc);
	dispatch_after(dispatch_time(DISPATCH_TIME_NOW, 4 * NSEC_PER_SEC), (dispatch_queue_t) q, ^{
		id req = ((id (*)(id, SEL, id)) objc_msgSend)(((id (*)(id, SEL)) objc_msgSend)((id) rc, sel_registerName("alloc")),
			sel_registerName("initWithReason:"), (id) CFSTR("x86Sim simulated wearer"));
		((void (*)(id, SEL, id, void (^)(id, id))) objc_msgSend)(lsc, sel_registerName("unlockWithRequest:completion:"), req,
			^(id a, id b) {
				char m[200];
				int k = snprintf(m, sizeof m, "simshim: boot unlock finished (%p %p)\n", (void*) a, (void*) b);
				write(2, m, k);
			});
		// then what a headset's transition to in use tells its observers: -[SFBDisplayController
		// _observers_displayControllerDidUnblankHeadset:] (objc_direct: self in x0, the headset in x1). The headset
		// already counts as in use here (queuedState 2: _queue_unblankHeadsetIfNeeded: returns at once), so the
		// cover sheet never heard of a display that is on (_displayIsOn) and kept the layout locked (no Home View)
		const struct mach_header* fh = NULL;
		for (uint32_t i = 0; i < _dyld_image_count(); i++) {
			const char* n = _dyld_get_image_name(i);
			size_t l = n ? strlen(n) : 0;
			if (l >= 19 && !strcmp(n + l - 19, "/SurfBoardFramework")) { fh = _dyld_get_image_header(i); break; }
		}
		Ivar hv = class_getInstanceVariable(object_getClass(self), "_headset");
		uint32_t* fn = fh ? (uint32_t*)((uintptr_t)fh + 0x22d904) : NULL;
		if (!fn || !hv || *fn != 0xaa1e03e2u) { write(2, "simshim: headset unblank not found\n", 35); return; }
		id hs = object_getIvar(self, hv);
		((void (*)(id, id)) fn)(self, hs);
		write(2, "simshim: display on (observers told)\n", 37);
		write(2, "simshim: boot unlock requested\n", 31);
	});
}
static void shim_sfb_presence_added(const struct mach_header* mh, intptr_t slide)
{
	static bool done;
	(void) mh; (void) slide;
	if (done)
		return;
	Class h = objc_getClass("SFBHeadset"), u = objc_getClass("SFBUserPresenceMonitor");
	Method hp = h ? class_getInstanceMethod(h, sel_registerName("isProximityPresent")) : NULL;
	Method ui = u ? class_getInstanceMethod(u, sel_registerName("initWithHeadset:queue:")) : NULL;
	if (!hp || !ui)
		return;
	done = true;
	shim_sfb_prox_orig = (Boolean (*)(id, SEL)) method_setImplementation(hp, (IMP) shim_sfb_prox);
	shim_sfb_upm_init_orig = (id (*)(id, SEL, id, id)) method_setImplementation(ui, (IMP) shim_sfb_upm_init);
	Class dc = objc_getClass("SFBDisplayController");
	Method sl = dc ? class_getInstanceMethod(dc, sel_registerName("setLockScreenController:")) : NULL;
	if (sl)
		shim_sfb_setlsc_orig = (void (*)(id, SEL, id)) method_setImplementation(sl, (IMP) shim_sfb_setlsc);
	write(2, "simshim: hooked SurfBoard headset presence\n", 43);
}
__attribute__((constructor)) static void shim_sfb_presence_init(void)
{
	const char* e = getenv("X86SIM_XR_PRESENCE");
	if (!strcmp(getprogname(), "SurfBoard") && !(e && *e == '0'))
		_dyld_register_func_for_add_image(shim_sfb_presence_added);
}

__attribute__((constructor)) static void shim_pb_init(void)
{
	const char* e = getenv("X86SIM_TV_SLEEP");
	if (!strcmp(getprogname(), "PineBoard") && !(e && *e == '1'))
		_dyld_register_func_for_add_image(shim_pb_added);
}

// x86Sim: button haptics. backboardd's BKButtonHapticsController enters a dispatch group, asks ButtonResolver
// -[BRButtonResolverController scheduleReadyNotificationOnDispatchQueue:withBlock:] and leaves the group in that block;
// every later haptics configuration waits on the group first (_configureAsyncWithBlock: -> dispatch_group_wait
// forever). ButtonResolver reports ready only once the button-haptics hardware answers, and there is none here: the
// first side-button press (lock) queued a configuration that never ran, and the unlock that followed froze the phone
// (SpringBoard's AnimationKit waited on it with the screen dimmed). The block now also runs 2 s after it was scheduled
// if ButtonResolver has not called it, and runs once either way: no hardware, zero haptic slots.
static IMP shim_br_ready_orig;
static void shim_br_ready(id self, SEL sel, dispatch_queue_t q, void (^blk)(void))
{
	if (!blk || !q) {
		((void (*)(id, SEL, dispatch_queue_t, void (^)(void))) shim_br_ready_orig)(self, sel, q, blk);
		return;
	}
	int* fired = calloc(1, sizeof(int));
	void (^b)(void) = Block_copy(blk);
	void (^once)(void) = ^{
		if (__sync_bool_compare_and_swap(fired, 0, 1))
			b();
	};
	((void (*)(id, SEL, dispatch_queue_t, void (^)(void))) shim_br_ready_orig)(self, sel, q, once);
	dispatch_after(dispatch_time(DISPATCH_TIME_NOW, 2 * NSEC_PER_SEC), q, ^{
		if (__sync_bool_compare_and_swap(fired, 0, 1)) {
			write(2, "simshim: ButtonResolver not ready after 2 s (no button haptics hardware): ready block run\n", 90);
			b();
		}
	});
}
static void shim_br_added(const struct mach_header* mh, intptr_t slide)
{
	if (shim_br_ready_orig)
		return;
	Class c = objc_getClass("BRButtonResolverController");
	Method m = c ? class_getInstanceMethod(c, sel_registerName("scheduleReadyNotificationOnDispatchQueue:withBlock:")) : NULL;
	if (m)
		shim_br_ready_orig = method_setImplementation(m, (IMP) shim_br_ready);
}
__attribute__((constructor)) static void shim_br_init(void)
{
	_dyld_register_func_for_add_image(shim_br_added);
}

// x86Sim (arm64, Speed 11): iconservicesagent keeps its icon store (IconsCache/<uuid>/, which also holds the Metal
// shader cache __METAL_CACHE__ it points MTLSetShaderCachePath at) only if the store directory's owner is
// "_iconservices", the daemon's user on a device. Here every process runs as the host user, so the store was wiped
// at every launch ("one or more preconditions have been met to delete previous cache"): every boot re-rendered all
// icons and MTLCompilerService recompiled RenderBox's pipelines (~12 CPU-s, home 8-11 s later). In iconservicesagent
// only, a file owned by our own uid reports "_iconservices" as its owner account name.
static IMP shim_owner_orig[2];
static id shim_owner_name(id self, SEL sel, int k)
{
	id num = ((id (*)(id, SEL)) objc_msgSend)(self, sel_registerName("fileOwnerAccountID"));
	if (num && ((unsigned (*)(id, SEL)) objc_msgSend)(num, sel_registerName("unsignedIntValue")) == getuid())
		return (id) CFSTR("_iconservices");
	return ((id (*)(id, SEL)) shim_owner_orig[k])(self, sel);
}
static id shim_owner_name0(id self, SEL sel) { return shim_owner_name(self, sel, 0); }
static id shim_owner_name1(id self, SEL sel) { return shim_owner_name(self, sel, 1); }
static void shim_owner_added(const struct mach_header* mh, intptr_t slide)
{
	static const char* cls[2] = { "NSDictionary", "NSFileAttributes" };
	static const IMP imp[2] = { (IMP) shim_owner_name0, (IMP) shim_owner_name1 };
	SEL sel = sel_registerName("fileOwnerAccountName");
	for (int k = 0; k < 2; k++) {
		Class c = shim_owner_orig[k] ? Nil : objc_getClass(cls[k]);
		if (!c)
			continue;
		// only a method the class itself defines (NSFileAttributes may inherit NSDictionary's)
		unsigned n = 0;
		Method* ms = class_copyMethodList(c, &n);
		for (unsigned i = 0; i < n; i++)
			if (method_getName(ms[i]) == sel) {
				shim_owner_orig[k] = method_setImplementation(ms[i], imp[k]);
				char b[96]; int l = snprintf(b, sizeof b, "simshim: hooked %s fileOwnerAccountName\n", cls[k]); write(2, b, l);
			}
		free(ms);
	}
}
__attribute__((constructor)) static void shim_owner_init(void)
{
	if (!strcmp(getprogname(), "iconservicesagent"))
		_dyld_register_func_for_add_image(shim_owner_added);
}

// x86Sim (arm64, Speed 24): the simulator build of RunningBoard never suspends an app whose Info.plist lists the
// "audio" background mode (-[RBProcess _lock_suspend]: "Ignoring suspend because this process is simulated and has
// background audio capabilities"; a device suspends it unless it holds a running assertion, e.g. while it plays).
// Maps and Health stayed running in the background after every use (~1 GB each; jetsam only reclaims suspended
// processes). _lock_suspend is objc_direct (not swizzlable): -supportsBackgroundAudio answers NO when called from
// that one site, found by its log string in RunningBoard's __TEXT (the bl right before the cbz w0 that skips the
// message), so it holds for any runtime's build. The audio domain checks (RBPropertyDomainRestriction) see the
// real value.
static uintptr_t shim_rb_site;   // return address of _lock_suspend's [props supportsBackgroundAudio]
static IMP shim_rb_audio_orig[2];
static BOOL shim_rb_audio(id self, SEL sel, int k, uintptr_t ret)
{
	BOOL r = ((BOOL (*)(id, SEL)) shim_rb_audio_orig[k])(self, sel);
	if (ret != shim_rb_site)
		return r;
	static int n;
	if (r && n++ < 20)
		write(2, "simshim: RunningBoard suspends a background-audio app\n", 54);
	return NO;
}
__attribute__((noinline)) static BOOL shim_rb_audio0(id self, SEL sel) { return shim_rb_audio(self, sel, 0, (uintptr_t) __builtin_return_address(0)); }
__attribute__((noinline)) static BOOL shim_rb_audio1(id self, SEL sel) { return shim_rb_audio(self, sel, 1, (uintptr_t) __builtin_return_address(0)); }
static uintptr_t shim_rb_find_site(const struct mach_header* mh)
{
	unsigned long size = 0;
	const uint8_t* text = getsegmentdata((const struct mach_header_64*) mh, "__TEXT", &size);
	static const char msg[] = "Ignoring suspend because this process is simulated and has background audio";
	const uint8_t* str = text ? memmem(text, size, msg, sizeof msg - 1) : NULL;
	if (!str)
		return 0;
	while (str > text && str[-1])
		str--;   // the format string starts with "%{public}@ "
	const uint32_t* code = (const uint32_t*) text;
	for (unsigned long i = 1; i < size / 4; i++) {
		uint32_t add = code[i], adrp = code[i - 1];
		if ((add & 0xffc00000) != 0x91000000 || (adrp & 0x9f000000) != 0x90000000)
			continue;
		int64_t pg = ((int64_t) ((((adrp >> 5) & 0x7ffff) << 2) | ((adrp >> 29) & 3)) << 43) >> 31;
		uintptr_t target = (((uintptr_t) &code[i - 1]) & ~(uintptr_t) 0xfff) + pg + ((add >> 10) & 0xfff);
		if (target != (uintptr_t) str)
			continue;
		// back to "bl objc_msgSend; cbz w0" (the log-enabled checks are "bl; bl _OUTLINED; cbz w0")
		for (unsigned long j = i - 1; j > 1 && j + 24 > i; j--)
			if ((code[j] & 0xff00001f) == 0x34000000 && (code[j - 1] & 0xfc000000) == 0x94000000 &&
			    (code[j - 2] & 0xfc000000) != 0x94000000)
				return (uintptr_t) &code[j];
	}
	return 0;
}
static void shim_rb_added(const struct mach_header* mh, intptr_t slide)
{
	const char* rbn;
	if (shim_rb_site || !(rbn = shim_image_name(mh)) || !strstr(rbn, "RunningBoard.framework/RunningBoard"))
		return;
	shim_rb_site = shim_rb_find_site(mh);
	if (!shim_rb_site) {
		write(2, "simshim: RunningBoard suspend site not found\n", 45);
		return;
	}
	static const char* cls[2] = { "RBBundleProperties", "RBLSBundleProperties" };
	static const IMP imp[2] = { (IMP) shim_rb_audio0, (IMP) shim_rb_audio1 };
	SEL sel = sel_registerName("supportsBackgroundAudio");
	for (int k = 0; k < 2; k++) {
		Class c = objc_getClass(cls[k]);
		unsigned n = 0;
		Method* ms = c ? class_copyMethodList(c, &n) : NULL;
		for (unsigned i = 0; i < n; i++)
			if (method_getName(ms[i]) == sel)
				shim_rb_audio_orig[k] = method_setImplementation(ms[i], imp[k]);
		free(ms);
	}
	char b[96]; int l = snprintf(b, sizeof b, "simshim: RunningBoard suspend site +0x%lx\n", (unsigned long) (shim_rb_site - (uintptr_t) mh)); write(2, b, l);
}
__attribute__((constructor)) static void shim_rb_init(void)
{
	if (!strcmp(getprogname(), "runningboardd"))
		_dyld_register_func_for_add_image(shim_rb_added);
}

// x86Sim: the Metal stand-in (host/metalhostd). MTLSimDriver marks its connections to com.apple.metal.simulator[.<proc>]
// as sim-to-host (xpc_connection_enable_sim2host_4sim: messages packed in the host's macOS XPC format, for the
// Mac-side SimMetalHost). Our service, metalhostd, runs inside the simulator on the simulator's libxpc, which drops
// such messages (the handshake failed with an XPC error), so those connections stay plain simulator connections.
// The same holds for com.apple.IOSurface.Remote (host/iosurfaced) and com.apple.FileProvider.sim2host
// (host/fpsim2host), com.apple.CoreSimulator.NearbyInteraction (host/nisimhost) and com.apple.modelmanager.simulator
// (host/mmhost, which relays FoundationModels to a Mac itself). iOS 27 may call enable_sim2host before the connection's name is set (MTLSimDriver, possibly
// IOSurface.Remote); sim2host framing on such an unnamed connection hung its first sync message
// (MTLCreateSystemDefaultDevice against metalhostd), so unnamed connections stay simulator connections too. Host
// services that really are forwarded set their name first.
extern void xpc_connection_enable_sim2host_4sim(xpc_connection_t c);
static void shim_xpc_connection_enable_sim2host_4sim(xpc_connection_t c)
{
	const char* name = xpc_connection_get_name(c);
	static int logged;
	if (getenv("X86SIM_SIMSHIM_XPC_LOG") && logged < 32) {
		logged++;
		fprintf(stderr, "simshim: enable_sim2host name=%s\n", name ? name : "(null)");
	}
	if (!name || strncmp(name, "com.apple.metal.simulator", 25) == 0 || strcmp(name, "com.apple.IOSurface.Remote") == 0 ||
	    strcmp(name, "com.apple.FileProvider.sim2host") == 0 || strcmp(name, "com.apple.CoreSimulator.NearbyInteraction") == 0 ||
	    strcmp(name, "com.apple.modelmanager.simulator") == 0)
		return;
	SHIM_REAL(xpc_connection_enable_sim2host_4sim)(c);
}
DYLD_INTERPOSE(shim_xpc_connection_enable_sim2host_4sim, xpc_connection_enable_sim2host_4sim)

// x86Sim: diagnostics, opt-in. Apps get no log file from launchd here; if the Darling file
// /private/var/tmp/x86sim-stderr-progs (~/.darling/private/var/tmp/) lists a process name (comma-separated, e.g.
// "Preferences,Photos,Maps"), that process sends stderr, and its os_log (DT mode), to
// /private/var/tmp/x86sim-<name>.log. Off by default: DT mode also streams to diagnosticd (see X86SIM_NODT).
static void shim_quiet_os_log(void)
{
	// x86Sim: every process logs as in Apple's simulator: into its firehose buffer, which the runtime's logd drains into
	// the device's data/var/db/diagnostics and diagnosticd streams live (logd, logd_helper and diagnosticd are
	// the boot's MIN jobs on every platform). Readers: OSLogStore (tests/apps/sdkcov func:OSLog), `log stream` in the
	// phone, and testmanagerd's signpost listener: XCTApplicationLaunchMetric measures a launch from SpringBoard's
	// com.apple.FrontBoard / com.apple.app_launch_measurement AppLaunch intervals (begun in SpringBoard, ended in the
	// app), so with SpringBoard quiet it recorded nothing.
	// X86SIM_OS_LOG=off (the boot writes /private/var/tmp/x86sim-os-log-off; apps that RunningBoard starts don't
	// get our environment) brings back the old quiet mode: os_log off everywhere but in installed apps (and their
	// extensions: data/Containers/Bundle/Application/...). libtrace reads OS_ACTIVITY_MODE at its first log call,
	// after this constructor. (Before logd and diagnosticd were jobs, each message of a process with os_log on looked
	// up com.apple.diagnosticd: ~45,000 failed lookups in a few minutes, the reason for the quiet mode.)
	if (access("/private/var/tmp/x86sim-os-log-off", F_OK) != 0)
		return;
	char exe[1024];
	uint32_t exelen = sizeof exe;
	if (_NSGetExecutablePath(exe, &exelen) == 0 && strstr(exe, "/Containers/Bundle/Application/"))
		return;
	if (!getenv("OS_ACTIVITY_MODE") && !getenv("OS_ACTIVITY_DT_MODE"))
		setenv("OS_ACTIVITY_MODE", "disable", 1);
}

__attribute__((constructor)) static void shim_app_stderr_init(void)
{
	char buf[1024] = "";
	int lf = open("/private/var/tmp/x86sim-stderr-progs", O_RDONLY);
	ssize_t got = lf >= 0 ? read(lf, buf, sizeof buf - 1) : 0;
	if (lf >= 0)
		close(lf);
	buf[got > 0 ? got : 0] = 0;
	for (char* q = buf; *q; q++) if (*q == '\n' || *q == ' ') *q = ',';
	const char* p = getprogname();
	size_t n = strlen(p);
	for (const char* s = buf; *s; ) {
		const char* e = strchr(s, ',');
		size_t l = e ? (size_t) (e - s) : strlen(s);
		// x86Sim: "name+" also turns on info/debug messages (OS_ACTIVITY_MODE=debug)
		int dbg = l > 0 && s[l - 1] == '+';
		if (dbg) l--;
		if (l == n && !strncmp(s, p, n)) {
			// x86Sim: launchd jobs get OS_ACTIVITY_MODE=disable (mksimdevice), which also silences DT mode
			if (dbg) setenv("OS_ACTIVITY_MODE", "debug", 1);
			else if (getenv("OS_ACTIVITY_MODE") && !strcmp(getenv("OS_ACTIVITY_MODE"), "disable")) unsetenv("OS_ACTIVITY_MODE");
			char path[256];
			snprintf(path, sizeof path, "/private/var/tmp/x86sim-%s.log", p);
			int fd = open(path, O_WRONLY | O_CREAT | O_APPEND, 0644);
			if (fd >= 0) { dup2(fd, 2); close(fd); setenv("OS_ACTIVITY_DT_MODE", "1", 1); }
			break;
		}
		if (!e)
			break;
		s = e + 1;
	}
	shim_quiet_os_log();
}


// x86Sim (agents): host/simax, the accessibility reader agents read the screen through (x86sim snapshot, the MCP
// server's snapshot / tap tools), runs in every process with UIKit: apps, SpringBoard, view services. It links UIKit
// and WebKit, so it is not inserted everywhere: processes that have UIKitCore at launch dlopen it here
// (X86SIM_AX_DYLIB, set by mksimdevice; X86SIM_AX_OFF=1 turns it off).
static void shim_ax_load(void* ax)
{
	if (!dlopen((const char*) ax, RTLD_NOW | RTLD_LOCAL)) {
		char b[512]; int k = snprintf(b, sizeof b, "simshim: simax: %s\n", dlerror() ?: "dlopen failed"); write(2, b, k);
	}
}

static int shim_is_uikitcore(const char* n)
{
	size_t l = n ? strlen(n) : 0;
	return l >= 10 && !strcmp(n + l - 10, "/UIKitCore");
}

// UIKit loaded after launch: a Unity app's executable links no UIKit; its main() loads UnityFramework, which does.
// dlopen is not allowed inside dyld's add-image callback, so it waits for the main queue (UIApplicationMain's run loop);
// simax then starts itself in the running app.
static void shim_ax_added(const struct mach_header* mh, intptr_t slide)
{
	static int queued;
	(void) slide;
	if (queued || !shim_is_uikitcore(shim_image_name(mh)))
		return;
	queued = 1;
	dispatch_async_f(dispatch_get_main_queue(), (void*) getenv("X86SIM_AX_DYLIB"), shim_ax_load);
}

__attribute__((constructor)) static void shim_ax_init(void)
{
	const char* ax = getenv("X86SIM_AX_DYLIB");
	if (!ax || !*ax || getenv("X86SIM_AX_OFF"))
		return;
	for (uint32_t i = 0; i < _dyld_image_count(); i++) {
		if (shim_is_uikitcore(_dyld_get_image_name(i))) {
			shim_ax_load((void*) ax);
			return;
		}
	}
	_dyld_register_func_for_add_image(shim_ax_added);
}

// x86Sim: libraries mksimdevice names, each with its device feature (off by default), for third-party apps
// (executables under .../Containers/Bundle/Application/, as simnet), the code developers test; system processes keep
// Apple's simulator behaviour. Each is dlopened once the image it works with is loaded: at launch (a UIKit app has
// UIKitCore, and CoreMotion, which UIKitCore links), or right after the dlopen that brought it (a Unity app's
// UnityFramework; shim_metal_dlopen).
//   - libsimmotion (X86SIM_MOTION_DYLIB, feature "motion", with CoreMotion; apps and their extensions): CoreMotion's
//     sensors (`x86sim motion`, host/simmotion, docs/protocols/MOTION.md). Apple's simulator CoreMotion answers every
//     CMMotionManager call with "not available" (simmotion.m says why).
//   - libsimbg (X86SIM_BG_DYLIB, feature "bgtask", with UIKit; apps, not their extensions, which BackgroundTasks
//     refuses): BGTaskScheduler tasks and content-available pushes on demand (`x86sim bgtask`, `x86sim push`,
//     host/simbg, docs/protocols/BGTASK.md), which Apple's simulator never delivers (simbg.m says why).
//   - libsimcam (X86SIM_CAMERA_DYLIB, feature "camera", with CMCapture, which AVFoundation's capture classes load; apps
//     and their extensions): a virtual camera (`x86sim camera`, host/simcam). Apple's simulator CMCapture lists no
//     capture device and its capture session never runs (simcam.m says why).
static struct shim_applib {
	const char *env, *image, *name;
	int no_extensions, wanted, loaded;
} shim_applibs[] = {
	{ "X86SIM_MOTION_DYLIB", "/CoreMotion.framework/CoreMotion", "simmotion", 0, -1, 0 },
	{ "X86SIM_BG_DYLIB", "/UIKitCore", "simbg", 1, -1, 0 },
	{ "X86SIM_CAMERA_DYLIB", "/CMCapture", "simcam", 0, -1, 0 },
};

static int shim_has_image(const char* suffix)
{
	size_t s = strlen(suffix);
	for (uint32_t i = 0; i < _dyld_image_count(); i++) {
		const char* n = _dyld_get_image_name(i);
		size_t l = n ? strlen(n) : 0;
		if (l >= s && !strcmp(n + l - s, suffix))
			return 1;
	}
	return 0;
}

static void shim_applibs_load(void)
{
	for (size_t i = 0; i < sizeof shim_applibs / sizeof *shim_applibs; i++) {
		struct shim_applib* a = &shim_applibs[i];
		if (a->wanted < 0) {
			const char* lib = getenv(a->env);
			char exe[1024];
			uint32_t exelen = sizeof exe;
			a->wanted = lib && *lib && _NSGetExecutablePath(exe, &exelen) == 0 && strstr(exe, "/Containers/Bundle/Application/") &&
				!(a->no_extensions && strstr(exe, ".appex/"));
		}
		if (!a->wanted || __atomic_load_n(&a->loaded, __ATOMIC_ACQUIRE) || !shim_has_image(a->image) ||
		    __atomic_exchange_n(&a->loaded, 1, __ATOMIC_ACQ_REL))
			continue;
		if (!dlopen(getenv(a->env), RTLD_NOW | RTLD_LOCAL)) {
			char b[512];
			int k = snprintf(b, sizeof b, "simshim: %s: %s\n", a->name, dlerror() ?: "dlopen failed");
			write(2, b, k);
		}
	}
}

__attribute__((constructor)) static void shim_applibs_init(void)
{
	shim_applibs_load();
}

// x86Sim (Web Inspector): webinspectord's debugger socket. The job (com.apple.webinspectord) declares a launchd socket
// (SecureSocketWithKey RWI_LISTEN_SOCKET, the socket Safari's Develop menu connects to on a Mac). launchd_sim binds it in
// a mkdtemp directory of the device's /private/var/tmp, which on the host is longer than a sun_path: Darling truncates it
// (com.apple.launchd.XXXXXXXXXX/com.apple.t, the same for every such socket of a job), and launchd_sim refuses
// SockPathName. mksimdevice drops the Sockets entry and sets X86SIM_RWI_SOCKET, a short path in the host's
// /run/user/<uid> (/Volumes/SystemRoot/run/user/... inside), and this binds the listener there instead of asking launchd:
// -[_RWITCPServer _listenOnLaunchdProvidedSocket:] is launch_activate_socket(name), the first fd into _listenSocket,
// then _createListenDispatchSource (WebInspector.framework, iOS 27.2). The launcher's RWI client
// (tools/launcher/core/src/rwi.rs) connects to it from the host.
static BOOL (*shim_rwi_listen_orig)(id, SEL, const char*);
static BOOL shim_rwi_listen(id self, SEL sel, const char* name)
{
	const char* path = getenv("X86SIM_RWI_SOCKET");
	Ivar iv = class_getInstanceVariable(object_getClass(self), "_listenSocket");
	if (!path || !*path || !iv || strlen(path) >= sizeof(((struct sockaddr_un*) 0)->sun_path))
		return shim_rwi_listen_orig(self, sel, name);
	char b[300];
	int s = socket(AF_UNIX, SOCK_STREAM, 0), k;
	struct sockaddr_un a;
	memset(&a, 0, sizeof a);
	a.sun_family = AF_UNIX;
	strlcpy(a.sun_path, path, sizeof a.sun_path);
	unlink(path);
	if (s < 0 || bind(s, (struct sockaddr*) &a, sizeof a) < 0 || listen(s, 16) < 0) {
		k = snprintf(b, sizeof b, "simshim: webinspectord socket %s: %s\n", path, strerror(errno));
		write(2, b, k);
		if (s >= 0)
			close(s);
		return NO;
	}
	chmod(path, 0600);
	fcntl(s, F_SETFD, FD_CLOEXEC);
	*(int*) ((char*) (void*) self + ivar_getOffset(iv)) = s;
	k = snprintf(b, sizeof b, "simshim: webinspectord listens on %s (for %s)\n", path, name ? name : "?");
	write(2, b, k);
	return ((BOOL (*)(id, SEL)) objc_msgSend)(self, sel_registerName("_createListenDispatchSource"));
}
static void shim_rwi_added(const struct mach_header* mh, intptr_t slide)
{
	static bool done;
	if (done)
		return;
	Class c = objc_getClass("_RWITCPServer");
	Method m = c ? class_getInstanceMethod(c, sel_registerName("_listenOnLaunchdProvidedSocket:")) : NULL;
	if (!m)
		return;
	done = true;
	shim_rwi_listen_orig = (BOOL (*)(id, SEL, const char*)) method_setImplementation(m, (IMP) shim_rwi_listen);
	write(2, "simshim: hooked _RWITCPServer _listenOnLaunchdProvidedSocket:\n", 62);
}
__attribute__((constructor)) static void shim_rwi_init(void)
{
	if (getenv("X86SIM_RWI_SOCKET"))
		_dyld_register_func_for_add_image(shim_rwi_added);
}
