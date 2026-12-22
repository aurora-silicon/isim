// x86Sim: the pacing rule of a present "after minimum duration" (simshim_present.m), apart so it can be tested on
// any host (tests/metal/native/test_present_pacing.py).
//
// -[MTLCommandBuffer presentDrawable:afterMinimumDuration:] and -[MTLDrawable presentAfterMinimumDuration:] show a
// drawable no sooner than `duration` seconds after the previous drawable of the same layer was shown. Times are host
// times in seconds (CACurrentMediaTime's clock).
#pragma once
#include <math.h>
#include <stdbool.h>

// One layer's clock: when its latest present is due (0: nothing presented yet).
struct shim_pace {
	double last;
};

// A duration that is not a finite non-negative number asks for no minimum.
static inline double shim_pace_duration(double duration)
{
	return isfinite(duration) && duration > 0 ? duration : 0;
}

// When a present asked for at `now` with this minimum duration is due: `duration` after the previous present, and
// never before now (a frame that comes later than that is shown at once).
static inline double shim_pace_target(const struct shim_pace* p, double now, double duration)
{
	double t = p->last + shim_pace_duration(duration);
	return p->last > 0 && t > now ? t : now;
}

// A present of this layer due at `t` (a paced one's target, or the time a plain present was asked for): the next
// paced present counts from the latest of them.
static inline void shim_pace_presented(struct shim_pace* p, double t)
{
	if (t > p->last)
		p->last = t;
}

// A drawable's presentedTime once its present is scheduled at `now`: not before the time it was due.
static inline double shim_pace_presented_time(double now, double due)
{
	return due > now ? due : now;
}
