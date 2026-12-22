// x86Sim: the drawable presents the simulator runtime (iOS 27.3) lacks.
//
// Its Metal.framework has -[_MTLCommandBuffer presentDrawable:] and -presentDrawable:atTime: but not
// -presentDrawable:afterMinimumDuration:, and its QuartzCore's CAMetalDrawable has -present and -presentAtTime: but
// not -presentAfterMinimumDuration:, -addPresentedHandler: or -presentedTime, all public since iOS 10.3: an app that
// paces its frames (Godot, MoltenVK) died at its first present on "unrecognized selector". QuartzCore's own
// -presentWithOptions: takes the minimum-duration kind and logs "kCAMetalLayerPresentAfterMinimumDuration not
// supported" before presenting at once; here it is carried out:
// - each CAMetalLayer keeps when its latest present is due; a present after a minimum duration is due that long
//   after it, and never before now (simshim_present.h), through the drawable's own -presentAtTime:;
// - -presentDrawable:afterMinimumDuration: marks the drawable and presents it through Metal's own -presentDrawable:,
//   so the command buffer keeps Metal's bookkeeping (the drawables in flight it counts and releases); Metal sends
//   -present to the drawable once the command buffer is scheduled, and that is when the due time is reckoned, as the
//   API says ("defers calculation of the presentation time until the previous frame's actual presentation time is
//   known"): -present of a marked drawable presents it after its minimum duration instead;
// - -addPresentedHandler: runs its handler from the drawable's present-scheduled handlers (QuartzCore calls them with
//   the drawable once its present is scheduled with the compositor), which is when the simulator's drawable counts
//   as presented; -presentedTime is then that time (not before the time it was due), 0 before it. It is kept for every
//   drawable presented after a minimum duration, and for every drawable once the process has asked for a presented
//   time or handler (-present and -presentAtTime: then note it).
// Methods the runtime has are left alone. X86SIM_METAL_PRESENT=log prints what is added and each paced present.
#import <Metal/Metal.h>
#include <mach/mach_time.h>
#include <mach-o/dyld.h>
#include <objc/message.h>
#include <objc/runtime.h>
#include <os/lock.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include "simshim_coverage.h"
#include "simshim_present.h"

#pragma clang diagnostic ignored "-Wunguarded-availability"
#pragma clang diagnostic ignored "-Wunguarded-availability-new"

@protocol SimShimDrawableSPI
- (void)addPresentScheduledHandler:(void (^)(id drawable))handler;
- (NSUInteger)drawableID;
- (id)layer;
@end

// A layer's present clock
@interface SimShimPresentClock : NSObject {
@public
	os_unfair_lock lock;
	struct shim_pace pace;
}
@end
@implementation SimShimPresentClock
@end

// A drawable's paced present and presented time, for the drawableID it was made for (QuartzCore may hand the same
// object out again as a later drawable: a state of another ID is a stale one)
@interface SimShimDrawableState : NSObject {
@public
	NSUInteger drawable_id;
	bool pending;   // presented after a minimum duration by its command buffer: -present does that
	double duration, due, presented;
}
@end
@implementation SimShimDrawableState
@end

static int present_log;
static mach_timebase_info_data_t present_tb;
static os_unfair_lock present_state_lock = OS_UNFAIR_LOCK_INIT;
static char present_clock_key, present_state_key;
static bool present_paced;   // a paced present was asked for in this process: plain presents move the clocks too
static bool present_timed;   // a presented time or handler was asked for: every present notes its presented time
static void (*present_orig)(id, SEL);
static void (*present_at_orig)(id, SEL, double);

// CACurrentMediaTime's clock (libsimshim links no QuartzCore)
static double present_now(void)
{
	return (double)mach_absolute_time() * present_tb.numer / present_tb.denom / 1e9;
}

static id present_layer(id drawable)
{
	id l = [(id<SimShimDrawableSPI>)drawable layer];
	return l ? l : drawable;
}

static SimShimPresentClock* present_clock(id drawable, bool make)
{
	id l = present_layer(drawable);
	os_unfair_lock_lock(&present_state_lock);
	SimShimPresentClock* c = objc_getAssociatedObject(l, &present_clock_key);
	if (!c && make) {
		c = [SimShimPresentClock new];
		c->lock = OS_UNFAIR_LOCK_INIT;
		objc_setAssociatedObject(l, &present_clock_key, c, OBJC_ASSOCIATION_RETAIN_NONATOMIC);
	}
	os_unfair_lock_unlock(&present_state_lock);
	return c;
}

// The drawable's state for its current drawableID (made fresh for a new one when `make`; NULL when there is none)
static SimShimDrawableState* present_state(id drawable, bool make)
{
	NSUInteger id_ = [(id<SimShimDrawableSPI>)drawable drawableID];
	os_unfair_lock_lock(&present_state_lock);
	SimShimDrawableState* s = objc_getAssociatedObject(drawable, &present_state_key);
	if (s && s->drawable_id != id_)
		s = nil;
	if (!s && make) {
		s = [SimShimDrawableState new];
		s->drawable_id = id_;
		objc_setAssociatedObject(drawable, &present_state_key, s, OBJC_ASSOCIATION_RETAIN_NONATOMIC);
	}
	os_unfair_lock_unlock(&present_state_lock);
	return s;
}

// Once the drawable's present is scheduled: its presented time
static void present_note(id drawable)
{
	SimShimDrawableState* s = present_state(drawable, false);
	if (!s)
		return;
	os_unfair_lock_lock(&present_state_lock);
	if (s->presented == 0)
		s->presented = shim_pace_presented_time(present_now(), s->due);
	os_unfair_lock_unlock(&present_state_lock);
}

// A present of this drawable due at `t`: its layer's clock, and its presented time when that is kept
static void present_seen(id drawable, double t, bool paced)
{
	if (__atomic_load_n(&present_paced, __ATOMIC_RELAXED) && !paced) {
		SimShimPresentClock* c = present_clock(drawable, false);
		if (c) {
			os_unfair_lock_lock(&c->lock);
			shim_pace_presented(&c->pace, t);
			os_unfair_lock_unlock(&c->lock);
		}
	}
	if (paced || __atomic_load_n(&present_timed, __ATOMIC_RELAXED)) {
		SimShimDrawableState* s = present_state(drawable, true);
		os_unfair_lock_lock(&present_state_lock);
		s->due = t;
		os_unfair_lock_unlock(&present_state_lock);
		[(id<SimShimDrawableSPI>)drawable addPresentScheduledHandler:^(id d) { present_note(d); }];
	}
}

// Present now, due `duration` after the layer's previous present
static void present_paced_now(id drawable, double duration)
{
	SimShimPresentClock* c = present_clock(drawable, true);
	os_unfair_lock_lock(&c->lock);
	double now = present_now(), last = c->pace.last, t = shim_pace_target(&c->pace, now, duration);
	shim_pace_presented(&c->pace, t);
	os_unfair_lock_unlock(&c->lock);
	present_seen(drawable, t, true);
	if (present_log)
		fprintf(stderr, "simshim present: drawable %lu of layer %p after %.3f ms: due in %.3f ms (%.3f ms after the last)\n",
			(unsigned long)[(id<SimShimDrawableSPI>)drawable drawableID], (__bridge void*)present_layer(drawable),
			duration * 1e3, (t - now) * 1e3, last > 0 ? (t - last) * 1e3 : 0.0);
	if (t > now)
		present_at_orig(drawable, @selector(presentAtTime:), t);
	else
		present_orig(drawable, @selector(present));
}

// -[CAMetalDrawable presentAfterMinimumDuration:]
static void dr_present_after(id self, SEL _cmd, CFTimeInterval duration)
{
	(void)_cmd;
	__atomic_store_n(&present_paced, true, __ATOMIC_RELAXED);
	present_paced_now(self, duration);
}

// -[CAMetalDrawable present]: a drawable its command buffer presents after a minimum duration is paced now, when
// the command buffer is scheduled; any other present is noted (present_seen)
static void dr_present(id self, SEL _cmd)
{
	if (shim_coverage_on)
		shim_coverage_present(self);   // X86SIM_METAL_COVERAGE: once, after the first present
	if (__atomic_load_n(&present_paced, __ATOMIC_RELAXED)) {
		SimShimDrawableState* s = present_state(self, false);
		bool pending = false;
		double duration = 0;
		if (s) {
			os_unfair_lock_lock(&present_state_lock);
			pending = s->pending;
			duration = s->duration;
			s->pending = false;
			os_unfair_lock_unlock(&present_state_lock);
		}
		if (pending) {
			present_paced_now(self, duration);
			return;
		}
	}
	if (__atomic_load_n(&present_paced, __ATOMIC_RELAXED) || __atomic_load_n(&present_timed, __ATOMIC_RELAXED))
		present_seen(self, present_now(), false);
	present_orig(self, _cmd);
}

// -[CAMetalDrawable presentAtTime:]
static void dr_present_at(id self, SEL _cmd, CFTimeInterval t)
{
	if (__atomic_load_n(&present_paced, __ATOMIC_RELAXED) || __atomic_load_n(&present_timed, __ATOMIC_RELAXED)) {
		double now = present_now();
		present_seen(self, t > now ? t : now, false);
	}
	present_at_orig(self, _cmd, t);
}

// -[CAMetalDrawable presentAfterMinimumDuration:] where the drawable is not the one pacing was written for: at once,
// as QuartzCore's own -presentWithOptions: does with that kind
static void dr_present_at_once(id self, SEL _cmd, CFTimeInterval duration)
{
	(void)_cmd;
	(void)duration;
	[(id<MTLDrawable>)self present];
}

// -[CAMetalDrawable addPresentedHandler:]
static void dr_add_presented(id self, SEL _cmd, MTLDrawablePresentedHandler handler)
{
	(void)_cmd;
	__atomic_store_n(&present_timed, true, __ATOMIC_RELAXED);
	if (!handler)
		return;
	present_state(self, true);   // so the present-scheduled time is kept for -presentedTime
	[(id<SimShimDrawableSPI>)self addPresentScheduledHandler:^(id drawable) {
		present_note(drawable);
		handler(drawable);
	}];
}

// -[CAMetalDrawable presentedTime]
static CFTimeInterval dr_presented_time(id self, SEL _cmd)
{
	(void)_cmd;
	__atomic_store_n(&present_timed, true, __ATOMIC_RELAXED);
	SimShimDrawableState* s = present_state(self, false);
	if (!s)
		return 0;
	os_unfair_lock_lock(&present_state_lock);
	double t = s->presented;
	os_unfair_lock_unlock(&present_state_lock);
	return t;
}

// -[MTLCommandBuffer presentDrawable:afterMinimumDuration:]
static void cb_present_after(id self, SEL _cmd, id drawable, CFTimeInterval duration)
{
	(void)_cmd;
	Class dc = objc_getClass("CAMetalDrawable");
	if (drawable && dc && [drawable isKindOfClass:dc]) {
		__atomic_store_n(&present_paced, true, __ATOMIC_RELAXED);
		SimShimDrawableState* s = present_state(drawable, true);
		os_unfair_lock_lock(&present_state_lock);
		s->pending = true;
		s->duration = duration;
		os_unfair_lock_unlock(&present_state_lock);
	} else if (drawable)
		fprintf(stderr, "simshim present: %s is no CAMetalDrawable: presented without its minimum duration\n",
			object_getClassName(drawable));
	[(id<MTLCommandBuffer>)self presentDrawable:drawable];
}

static bool present_add(Class c, const char* name, IMP imp, const char* types)
{
	SEL s = sel_registerName(name);
	if (class_getInstanceMethod(c, s))
		return false;   // the runtime has it
	bool ok = class_addMethod(c, s, imp, types);
	if (present_log)
		fprintf(stderr, "simshim present: -[%s %s] %s\n", class_getName(c), name, ok ? "added" : "could not be added");
	return ok;
}

static bool present_cb_done, present_tools_done, present_dr_done;

static void present_cb(Class c, bool* done)
{
	if (!c || __atomic_exchange_n(done, true, __ATOMIC_ACQ_REL))
		return;
	if (class_getInstanceMethod(c, @selector(presentDrawable:)))
		present_add(c, "presentDrawable:afterMinimumDuration:", (IMP)cb_present_after, "v32@0:8@16d24");
}

static void present_drawable(Class c)
{
	if (!c || __atomic_exchange_n(&present_dr_done, true, __ATOMIC_ACQ_REL))
		return;
	if (class_getInstanceMethod(c, sel_registerName("presentAfterMinimumDuration:")))
		return;   // the runtime paces its own presents
	Method mp = class_getInstanceMethod(c, @selector(present)), ma = class_getInstanceMethod(c, @selector(presentAtTime:));
	// -present and -presentAtTime: are hooked only to pace and to note presented times: a CAMetalDrawable that is not
	// the one this was written against presents at once and keeps no presented times
	if (!mp || !ma || strcmp(method_getTypeEncoding(mp), "v16@0:8") != 0 || strcmp(method_getTypeEncoding(ma), "v24@0:8d16") != 0 ||
		!class_getInstanceMethod(c, @selector(addPresentScheduledHandler:)) ||
		!class_getInstanceMethod(c, @selector(drawableID)) || !class_getInstanceMethod(c, @selector(layer))) {
		fprintf(stderr, "simshim present: CAMetalDrawable is not the one paced presents were written for: they present at once\n");
		present_add(c, "presentAfterMinimumDuration:", (IMP)dr_present_at_once, "v24@0:8d16");
		return;
	}
	present_orig = (void (*)(id, SEL))method_getImplementation(mp);
	present_at_orig = (void (*)(id, SEL, double))method_getImplementation(ma);
	present_add(c, "presentAfterMinimumDuration:", (IMP)dr_present_after, "v24@0:8d16");
	present_add(c, "addPresentedHandler:", (IMP)dr_add_presented, "v24@0:8@?16");
	present_add(c, "presentedTime", (IMP)dr_presented_time, "d16@0:8");
	// the originals are kept before a hook is visible (another thread may present at once)
	if (!class_addMethod(c, @selector(presentAtTime:), (IMP)dr_present_at, "v24@0:8d16"))
		method_setImplementation(ma, (IMP)dr_present_at);
	if (!class_addMethod(c, @selector(present), (IMP)dr_present, "v16@0:8"))
		method_setImplementation(mp, (IMP)dr_present);
}

// After each image (and after a dlopen returns: shim_metal_dlopen in simshim.c): Metal's and QuartzCore's classes,
// and the Metal tools layer's command buffer when a capture or validation layer is loaded
void shim_present_load(void)
{
	if (!__atomic_load_n(&present_cb_done, __ATOMIC_ACQUIRE))
		present_cb(objc_getClass("_MTLCommandBuffer"), &present_cb_done);
	if (!__atomic_load_n(&present_tools_done, __ATOMIC_ACQUIRE))
		present_cb(objc_getClass("MTLToolsCommandBuffer"), &present_tools_done);
	if (!__atomic_load_n(&present_dr_done, __ATOMIC_ACQUIRE))
		present_drawable(objc_getClass("CAMetalDrawable"));
}

static void present_added(const struct mach_header* mh, intptr_t slide)
{
	(void)mh;
	(void)slide;
	shim_present_load();
}

__attribute__((constructor)) static void shim_present_setup(void)
{
	const char* e = getenv("X86SIM_METAL_PRESENT");
	present_log = e && strcmp(e, "log") == 0;
	mach_timebase_info(&present_tb);
	_dyld_register_func_for_add_image(present_added);
}
