// Which refresh of the display a frame is for, and when it leaves for it, once the display's deadline is known
// (simfb_glass.h). While it isn't, the slots of simfb_pace.h count.
//
// A display takes at its deadline the newest frame that is there, and shows one a refresh. When a frame leaves makes no
// difference on the screen, only whether it is there in time. So each refresh gets one frame, in order, and a frame leaves
// at once, or, when the deadline before its own is still to come, soon after that. Most of a refresh is then left to get
// there: a timer or a viewer that is late by some ms loses nothing.
//
// A frame that comes too late for the refresh after the last one's is shown in the next, and so are all that follow it: one
// picture stays for two refreshes, once. From then on each may come later by a refresh. When none has needed that for
// SIMFB_AIM_KEEP, the next goes to the refresh of the one before it: one picture is passed over, once. So a stream whose
// frames come now just in time, now just too late, moves once, not to and fro. (SIMFB.md has the figures.)
//
// It is the frames' own times that decide, with no guess at how long the next will take. SIMFB_AIM_CLEAR covers what comes
// after a frame has left: by how much the viewer's time varies, and how exactly the deadline is known.
#pragma once
#include "simfb_glass.h"

#define SIMFB_AIM_CLEAR 750000       // ns: a frame that leaves later than so long before the deadline is too late for it
#define SIMFB_AIM_KEEP 10000000000   // ns: when no frame has needed the later refresh for so long, back to the one before
#define SIMFB_AIM_STILL 100000000    // ns: no frame for so long: the screen stood still

struct simfb_aim {
	uint64_t left_ns;               // when the last frame left
	uint64_t ready_ns, before_ns;   // when the last one that asked for its time was ready, and the one before it
	uint64_t needed_ns;             // when a frame last needed its refresh and couldn't have made the one before
	int64_t age_ns;                 // from ready to the deadline, as a rule
};

// The first deadline for what leaves simfb at T or later
static inline int64_t simfb_aim_deadline(const struct simfb_glass* g, int64_t t) {
	int64_t R = (int64_t)g->refresh_ns, since = (t - (int64_t)g->shown_ns + g->lead_ns + g->commit_ns) % R;
	return since > 0 ? t + R - since : t - since;
}

// A frame is ready NOW and none waits: when it (or a newer one that comes until then) leaves, NOW or later. 0: it can't be
// said, for the deadline isn't known, or PERIOD, the time between two frames, isn't a whole number of refreshes.
static inline uint64_t simfb_aim_slot(struct simfb_aim* a, const struct simfb_glass* g, uint64_t now, uint64_t period) {
	int64_t R = (int64_t)g->refresh_ns, P = (int64_t)period, t = (int64_t)now;
	// an app that draws fewer frames than the display shows, not one that is late: the second such gap in a row
	bool slow = now - a->ready_ns > period * 3 / 2 && a->ready_ns - a->before_ns > period * 3 / 2;
	a->before_ns = a->ready_ns, a->ready_ns = now;
	if (!g->lead_ns || t - (int64_t)g->shown_ns > SIMFB_GLASS_OLD) return 0;
	int64_t times = (P + R / 2) / R, off = P - times * R;
	if (!times || off > P / 256 || off < -P / 256) return 0;

	int64_t to = simfb_aim_deadline(g, t + SIMFB_AIM_CLEAR);   // the first it can make
	int64_t last = simfb_aim_deadline(g, (int64_t)a->left_ns), next;
	if (now - a->left_ns > SIMFB_AIM_STILL) next = to;   // a single frame: there is nothing to be even with
	else if (slow) next = simfb_aim_deadline(g, t + (a->age_ns < R * 3 / 2 ? a->age_ns : R * 3 / 2) - R / 2);   // as long after it is ready as the others: that is even
	else next = simfb_aim_deadline(g, last + times * R - R / 2);
	if (next <= last) next = last + R;
	if (to > next) a->needed_ns = now, a->age_ns = to - t;   // too late, and so are the next ones
	else if (to > next - R) a->needed_ns = now, to = next;
	else if (now - a->needed_ns < SIMFB_AIM_KEEP) to = next;
	else a->needed_ns = now, a->age_ns -= R, to = next - R;   // back
	a->age_ns += (to - t - a->age_ns) / 16;
	int64_t from = to - R + R / 4;
	return from > t ? (uint64_t)from : now;
}
