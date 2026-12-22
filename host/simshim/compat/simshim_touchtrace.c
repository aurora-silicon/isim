// x86Sim: touch-to-photon trace for the native simulator (tools/native/lean/touchtrace.py reads it). Off unless the
// directory $CFFIXED_USER_HOME/tmp/isim-touchtrace exists when a process starts; then SpringBoard (and every process
// named in that directory's file "procs", one name a line) writes <dir>/<name>.<pid>.log: the touch UIEvents it
// dispatches with the HID event's own timestamp (set by indigohid when it sent the touch), gesture recognizer state
// changes, UIScrollView content offset changes and explicit CATransaction commits/flushes while a touch is recent;
// and, for the boot, every view controller that appears and every window shown or hidden (what Home waits for).
// Times are Darling's mach time in ns, which is the host's CLOCK_MONOTONIC, so they line up with the host side
// (isim-view, the probes, simfb's FRAME times) and with indigohid's own trace lines.
#include <CoreGraphics/CGGeometry.h>
#include <fcntl.h>
#include <mach-o/dyld.h>
#include <mach/mach_time.h>
#include <objc/message.h>
#include <objc/runtime.h>
#include <stdarg.h>
#include <stdbool.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/stat.h>
#include <time.h>
#include <unistd.h>

static int tt_fd = -1;
static _Atomic uint64_t tt_touch_ns;   // the last touch event: commits are logged up to 2 s after it

static uint64_t tt_now(void)
{
	static mach_timebase_info_data_t tb;
	if (!tb.denom)
		mach_timebase_info(&tb);
	return mach_absolute_time() * tb.numer / tb.denom;
}

static void tt_log(const char* fmt, ...)
{
	char b[400];
	int n = snprintf(b, sizeof b, "%llu ", (unsigned long long) tt_now());
	va_list ap;
	va_start(ap, fmt);
	int m = vsnprintf(b + n, sizeof b - n - 1, fmt, ap);
	va_end(ap);
	if (m < 0)
		return;
	n += m < (int) (sizeof b - n - 1) ? m : (int) (sizeof b - n - 2);
	b[n++] = '\n';
	(void) !write(tt_fd, b, n);
}

static bool tt_recent(void)
{
	uint64_t t = tt_touch_ns;
	return t && tt_now() - t < 2000000000ull;
}

typedef void (*imp_v_id)(id, SEL, id);
typedef void (*imp_v_l)(id, SEL, long);
typedef void (*imp_v_pt)(id, SEL, CGPoint);
typedef void (*imp_v)(id, SEL);
typedef void (*cimp_v)(Class, SEL);
typedef void (*imp_v_b)(id, SEL, BOOL);

static imp_v_id orig_app_send, orig_win_send;
static imp_v_l orig_gr_state;
static imp_v_pt orig_sv_offset;
static imp_v orig_sv_drag;
static cimp_v orig_tx_commit, orig_tx_flush;
static imp_v_b orig_vc_appear, orig_win_hidden;
static imp_v orig_win_key;

static void tt_event(const char* tag, id event)
{
	long type = ((long (*)(id, SEL)) objc_msgSend)(event, sel_registerName("type"));
	if (type != 0)   // UIEventTypeTouches
		return;
	id touches = ((id (*)(id, SEL)) objc_msgSend)(event, sel_registerName("allTouches"));
	id touch = ((id (*)(id, SEL)) objc_msgSend)(touches, sel_registerName("anyObject"));
	long phase = touch ? ((long (*)(id, SEL)) objc_msgSend)(touch, sel_registerName("phase")) : -1;
	CGPoint p = touch ? ((CGPoint (*)(id, SEL, id)) objc_msgSend)(touch, sel_registerName("locationInView:"), nil) : (CGPoint){ 0, 0 };
	double ts = ((double (*)(id, SEL)) objc_msgSend)(event, sel_registerName("timestamp"));
	tt_touch_ns = tt_now();
	tt_log("%s ph=%ld x=%.1f y=%.1f n=%lu hid=%llu", tag, phase, p.x, p.y,
		(unsigned long) ((unsigned long (*)(id, SEL)) objc_msgSend)(touches, sel_registerName("count")),
		(unsigned long long) (ts * 1e9));
}

static void tt_app_send(id self, SEL cmd, id event)
{
	tt_event("app", event);
	orig_app_send(self, cmd, event);
}

static void tt_win_send(id self, SEL cmd, id event)
{
	tt_event("win", event);
	orig_win_send(self, cmd, event);
	if (((long (*)(id, SEL)) objc_msgSend)(event, sel_registerName("type")) == 0)
		tt_log("win-done");
}

static void tt_gr_state(id self, SEL cmd, long state)
{
	long old = ((long (*)(id, SEL)) objc_msgSend)(self, sel_registerName("state"));
	orig_gr_state(self, cmd, state);
	// possible 0, began 1, changed 2, ended 3, cancelled 4, failed 5: every change but changed -> changed
	if (!(old == 2 && state == 2))
		tt_log("gr %s %ld->%ld %p", object_getClassName(self), old, state, (void*) self);
}

static void tt_sv_offset(id self, SEL cmd, CGPoint off)
{
	CGPoint old = ((CGPoint (*)(id, SEL)) objc_msgSend)(self, sel_registerName("contentOffset"));
	orig_sv_offset(self, cmd, off);
	if (old.x != off.x || old.y != off.y)
		tt_log("off %s x=%.1f y=%.1f %p", object_getClassName(self), off.x, off.y, (void*) self);
}

static void tt_sv_drag(id self, SEL cmd)
{
	tt_log("drag-begin %s %p", object_getClassName(self), (void*) self);
	orig_sv_drag(self, cmd);
}

static void tt_tx_commit(Class self, SEL cmd)
{
	bool on = tt_recent();
	uint64_t t0 = on ? tt_now() : 0;
	orig_tx_commit(self, cmd);
	if (on)
		tt_log("tx-commit %.2f", (tt_now() - t0) / 1e6);
}

static void tt_tx_flush(Class self, SEL cmd)
{
	bool on = tt_recent();
	uint64_t t0 = on ? tt_now() : 0;
	orig_tx_flush(self, cmd);
	if (on)
		tt_log("tx-flush %.2f", (tt_now() - t0) / 1e6);
}

static void tt_vc_appear(id self, SEL cmd, BOOL animated)
{
	orig_vc_appear(self, cmd, animated);
	tt_log("vc-appear %s", object_getClassName(self));
}

static void tt_win_hidden(id self, SEL cmd, BOOL hidden)
{
	BOOL old = ((BOOL (*)(id, SEL)) objc_msgSend)(self, sel_registerName("isHidden"));
	orig_win_hidden(self, cmd, hidden);
	if (old != hidden)
		tt_log("window %s %s %p", hidden ? "hidden" : "shown", object_getClassName(self), (void*) self);
}

static void tt_win_key(id self, SEL cmd)
{
	orig_win_key(self, cmd);
	tt_log("window key+visible %s %p", object_getClassName(self), (void*) self);
}

static void tt_hook(Class c, const char* sel, bool cls, IMP hook, void* orig, const char* name)
{
	if (!c || *(IMP*) orig)
		return;
	SEL s = sel_registerName(sel);
	Method m = cls ? class_getClassMethod(c, s) : class_getInstanceMethod(c, s);
	if (!m)
		return;
	// an inherited method (UIWindow's setHidden: may be UIView's): an override on this class only, calling the
	// inherited one, so other classes are not hooked
	bool own = false;
	unsigned n = 0;
	Method* list = class_copyMethodList(cls ? object_getClass((id) c) : c, &n);
	for (unsigned i = 0; i < n && !own; i++)
		own = method_getName(list[i]) == s;
	free(list);
	if (own)
		*(IMP*) orig = method_setImplementation(m, hook);
	else if (class_addMethod(cls ? object_getClass((id) c) : c, s, hook, method_getTypeEncoding(m)))
		*(IMP*) orig = method_getImplementation(m);
	else
		return;
	tt_log("hooked %s", name);
}

static void tt_added(const struct mach_header* mh, intptr_t slide)
{
	(void) mh; (void) slide;
	tt_hook(objc_getClass("UIApplication"), "sendEvent:", false, (IMP) tt_app_send, &orig_app_send, "UIApplication sendEvent:");
	tt_hook(objc_getClass("UIWindow"), "sendEvent:", false, (IMP) tt_win_send, &orig_win_send, "UIWindow sendEvent:");
	tt_hook(objc_getClass("UIGestureRecognizer"), "setState:", false, (IMP) tt_gr_state, &orig_gr_state, "UIGestureRecognizer setState:");
	tt_hook(objc_getClass("UIScrollView"), "setContentOffset:", false, (IMP) tt_sv_offset, &orig_sv_offset, "UIScrollView setContentOffset:");
	tt_hook(objc_getClass("UIScrollView"), "_scrollViewWillBeginDragging", false, (IMP) tt_sv_drag, &orig_sv_drag, "UIScrollView _scrollViewWillBeginDragging");
	tt_hook(objc_getClass("CATransaction"), "commit", true, (IMP) tt_tx_commit, &orig_tx_commit, "CATransaction +commit");
	tt_hook(objc_getClass("CATransaction"), "flush", true, (IMP) tt_tx_flush, &orig_tx_flush, "CATransaction +flush");
	tt_hook(objc_getClass("UIViewController"), "viewDidAppear:", false, (IMP) tt_vc_appear, &orig_vc_appear, "UIViewController viewDidAppear:");
	tt_hook(objc_getClass("UIWindow"), "setHidden:", false, (IMP) tt_win_hidden, &orig_win_hidden, "UIWindow setHidden:");
	tt_hook(objc_getClass("UIWindow"), "makeKeyAndVisible", false, (IMP) tt_win_key, &orig_win_key, "UIWindow makeKeyAndVisible");
}

static bool tt_wanted(const char* dir, const char* name)
{
	if (!strcmp(name, "SpringBoard"))
		return true;
	char p[1100], line[256];
	snprintf(p, sizeof p, "%s/procs", dir);
	FILE* f = fopen(p, "r");
	bool yes = false;
	while (f && !yes && fgets(line, sizeof line, f)) {
		line[strcspn(line, "\r\n")] = 0;
		yes = !strcmp(line, name);
	}
	if (f)
		fclose(f);
	return yes;
}

__attribute__((constructor)) static void tt_init(void)
{
	const char* home = getenv("CFFIXED_USER_HOME");
	if (!home || !*home)
		return;
	char dir[1024], p[1100];
	struct stat st;
	snprintf(dir, sizeof dir, "%s/tmp/isim-touchtrace", home);
	if (stat(dir, &st) != 0 || !S_ISDIR(st.st_mode) || !tt_wanted(dir, getprogname()))
		return;
	snprintf(p, sizeof p, "%s/%s.%d.log", dir, getprogname(), (int) getpid());
	tt_fd = open(p, O_WRONLY | O_CREAT | O_APPEND | O_CLOEXEC, 0644);
	if (tt_fd < 0)
		return;
	struct timespec wall;
	clock_gettime(CLOCK_REALTIME, &wall);
	tt_log("init %s pid=%d wall=%llu", getprogname(), (int) getpid(),
		(unsigned long long) wall.tv_sec * 1000000000ull + (unsigned long long) wall.tv_nsec);
	_dyld_register_func_for_add_image(tt_added);
}
