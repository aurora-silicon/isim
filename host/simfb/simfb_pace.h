// When a present that is ready is published: at the next slot of a grid of one slot a refresh (SIMFB_HZ).
//
// The slots stand for the display's refreshes: it shows one frame in each, and frames that are ready now early, now
// late must still leave here evenly, or the compositor meets none in one refresh and two in the next. So a ready frame
// waits for its slot, a newer one replaces it there, and one that has just missed its slot is published at once. After
// a missing frame the next one keeps its own slot: it is too late for the one before by more than half a period. The
// frames of an app at half the display's rate wait for the grid too, up to half a period: that is what makes them even.
// No frame waits for longer than a refresh.
//
// Where the grid lies decides how long frames wait, and how many come too late. The phone's refresh tick runs evenly and
// doesn't follow what is published here (measured on an M5; on an M3, whose frames wait for the viewer's buffers, it may),
// so its frames have a fixed place in the refresh, and the grid lies just behind the latest of them. A late frame moves
// it later, by a quarter of a period at most. When no frame has needed that room for a second, the grid goes back in one
// step, to where the tightest of that second has three sixteenths of a period to spare: however long the way, that costs
// one frame that is never shown, and no refresh. A longer memory loses fewer frames and lets all others wait (SIMFB.md
// has the figures).
//
// While the screen stands still the grid stays, as the phone's tick does, and what the last frames before didn't need is
// given back unseen. The first frame after that leaves at once and says nothing about the grid: it is often a slow one.
//
// A source faster than the display is held to the slots: its frames come at every place in the refresh, some of them
// just before their slot, so the grid stays. (One that is faster by less than a frame a second is followed. Either way
// one of its frames is never shown each time it is a whole one ahead.)
#pragma once
#include <stdbool.h>
#include <stdint.h>

#define SIMFB_PACE_KEEP_NS 1000000000   // room that no frame has needed for so long is given back
#define SIMFB_PACE_STILL_NS 100000000   // no frame for so long: the screen stands still

struct simfb_pace {
	int64_t slot_ns;      // the last slot used, or the one a frame waits for; may lie up to half a period ahead
	uint64_t moved_ns;    // the frame that waits has missed a slot by more than half a period: when it was ready; or 0
	uint64_t needed_ns;   // when a frame last needed the room there is
	int64_t least_ns;     // the shortest wait since
	bool late;            // the last frame came after its slot
	bool first;           // the first one after the screen stood still
};

// Back to where the frame with the shortest wait has just enough to spare.
static inline void simfb_pace_back(struct simfb_pace* p, uint64_t now, int64_t spare) {
	if (p->least_ns != INT64_MAX && p->least_ns > spare) p->slot_ns -= p->least_ns - spare;
	p->needed_ns = now, p->least_ns = INT64_MAX;
}

// A frame is ready and none waits: when to publish it (or a newer one that comes until then), NOW or later.
static inline uint64_t simfb_pace_slot(struct simfb_pace* p, uint64_t now, uint64_t period) {
	int64_t P = (int64_t)period, slot = p->slot_ns + P, late = (int64_t)now - slot;
	p->moved_ns = 0;
	p->first = late >= SIMFB_PACE_STILL_NS;
	if (p->first) {   // at once, and the next one in the slot after now
		simfb_pace_back(p, now, P * 3 / 16);
		slot = p->slot_ns + ((int64_t)now - p->slot_ns) / P * P, late = 0;
	} else if (late >= P) slot += (late + P / 2) / P * P, late = 0;   // a slow app: at once, in the nearest slot
	else if (late >= P / 2 && !p->late) slot += P, late = -1, p->moved_ns = now;
	else if (late < -P) slot -= P;   // the grid went later: the last frame's slot is still to come
	p->slot_ns = slot;
	return late < 0 ? (uint64_t)slot : now;
}

// The frame that was ready at READY is published.
static inline void simfb_pace_published(struct simfb_pace* p, uint64_t ready, uint64_t period) {
	int64_t P = (int64_t)period, wait = p->slot_ns - (int64_t)ready, spare = P * 3 / 16;
	p->late = wait < 0 && !p->first;
	if (p->first) return;
	// a slot without a frame, then two frames for the next one: the first was late, not alone
	if (p->moved_ns && ready > p->moved_ns) wait = -P / 2;
	if (wait < 0) p->slot_ns += -wait < P / 4 ? -wait : P / 4;
	if (wait <= spare) p->needed_ns = ready, p->least_ns = INT64_MAX;
	else if (wait < p->least_ns) p->least_ns = wait;
	if (ready - p->needed_ns >= SIMFB_PACE_KEEP_NS) simfb_pace_back(p, ready, spare);
}
