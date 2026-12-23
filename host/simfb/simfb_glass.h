// Where the display's deadline lies.
//
// A compositor shows in a refresh what a viewer committed some time before it. The viewer says of each frame when it was
// shown (op SHOWN): its commit was early enough for that refresh, and too late for the one before. So each frame speaks
// against every deadline but those of one period. The one that the fewest speak against is it, as soon as frames have come
// close enough to it on both sides to place it within an eighth of a refresh; from then on it gets more exact.
//
// Where frames slip, every second one is replaced on its way by the next, and the viewer has nothing to say of it. The next
// was early for its refresh, which tells little; the one replaced had just missed the refresh before. So it counts as well:
// without it the deadline stays unknown exactly where the frames meet it. When its commit came can only be guessed. If the
// viewer took longer than usual, the deadline may be somewhat later than it says, and for that much it counts half.
//
// The refreshes are even, but what a compositor says of them needn't be: single times come late, or all are inexact. So the even
// ones are followed (simfb_glass_follow), and a frame counts for the one next to the time it was shown at. While the times are
// so rough that nothing can be told from them, no deadline is known.
//
// What is known stays until a frame speaks against it: then all that was said before counts for an eighth less. One late
// frame changes nothing, a deadline that has moved is found within some twenty frames that come close to it.
#pragma once
#include <stdbool.h>
#include <stdint.h>

#define SIMFB_GLASS_OLD 2000000000 // ns: without a report for so long, a display no longer counts
#define SIMFB_GLASS_LATER 1000000  // ns: so much longer than usual a viewer may have taken for a frame that was replaced
#define SIMFB_GLASS_STEPS 64       // of a refresh period; a deadline is at most two periods before its refresh

struct simfb_glass {
	uint64_t shown_ns, refresh_ns;   // a refresh of the display, on this clock, the evened one; its period, 0: none known
	uint64_t moved_ns;               // the last time that was told
	int moved;                       // so many in a row were far from the even ones, and all by as much
	int64_t rough_ns;                // by how much the times are off the even ones, as a rule
	bool rough;                      // so much that they say nothing
	int64_t commit_ns;               // from here to the viewer's commit, as a rule
	int64_t lead_ns;                 // the deadline: so long before a refresh; 0: not known
	uint8_t against[2 * SIMFB_GLASS_STEPS];   // [i]: what speaks against a lead of i to i + 1 steps: 2 for each frame, at most 64
};

// How far AT is from the nearest of the refreshes that are even with ONE
static inline int64_t simfb_glass_off(uint64_t at, uint64_t one, uint64_t refresh) {
	int64_t R = (int64_t)refresh, off = (int64_t)(at - one) % R;
	return off > R / 2 ? off - R : off < -(R / 2) ? off + R : off;
}

// A refresh was at AT, says the compositor: the even ones go a sixteenth of the way there, at most a 128th of a refresh, or
// all the way when that is no more than two clocks may differ by since the last one. When eight in a row are far off, and all
// by as much, the display itself has moved. False: AT was far off, and says nothing of the deadline.
static inline bool simfb_glass_follow(struct simfb_glass* g, uint64_t at) {
	int64_t R = (int64_t)g->refresh_ns, off = simfb_glass_off(at, g->shown_ns, g->refresh_ns), size = off < 0 ? -off : off, step = off / 16;
	int64_t since = (int64_t)(at - g->shown_ns), again = simfb_glass_off(at, g->moved_ns, g->refresh_ns);
	if (step > R / 128) step = R / 128;
	if (step < -R / 128) step = -R / 128;
	if (size <= since / 1024) step = off;
	bool far = size > R / 8;
	g->moved = !far ? 0 : g->moved && again < R / 16 && again > -R / 16 ? g->moved + 1 : 1;
	g->moved_ns = at;
	g->rough_ns += (size - g->rough_ns) / 128;
	g->rough = g->rough_ns > R / (g->rough ? 6 : 5);   // (times that say nothing are off by a quarter)
	if (g->moved == 8) step = off, g->moved = 0, far = false;
	g->shown_ns = at - (uint64_t)(off - step);
	return !far;
}

// A frame committed COMMIT ns after PUBLISHED, or up to LATER ns after that, was in time for the refresh at SHOWN, and too
// late for the one before it.
static inline void simfb_glass_says(struct simfb_glass* g, uint64_t published, uint64_t commit, uint64_t later, uint64_t shown) {
	const int all = 2 * SIMFB_GLASS_STEPS;
	int64_t R = (int64_t)g->refresh_ns, enough = (int64_t)(shown - published - commit), few = enough - R;
	if (enough < 0) return;
	// ENOUGH before the refresh was in time, FEW before the one before it was not
	bool wrong = g->lead_ns && (g->lead_ns > enough || g->lead_ns <= few - (int64_t)later);
	int least = 255, from = 0, to = 0;
	// while nothing is known: when more than two frames speak against every one, the deadline has moved
	for (int i = 0; i < all; i++) if (g->against[i] < least) least = g->against[i];
	wrong |= !g->lead_ns && least > 4, least = 255;
	for (int i = 0; i < all; i++) {
		uint8_t* a = &g->against[i];
		if (wrong) *a -= (*a + 7) / 8;
		if (i * R >= enough * SIMFB_GLASS_STEPS || (i + 1) * R <= (few - (int64_t)later) * SIMFB_GLASS_STEPS) *a += 2;
		else if ((i + 1) * R <= few * SIMFB_GLASS_STEPS) *a += 1;
		if (*a > 64) *a = 64;
		if (*a < least) least = *a;
	}
	// the longest run that the fewest speak against (one frame more is chance): its middle, if it is short enough
	for (int i = 0, run = 0; i < all; i++) {
		run = g->against[i] <= least + 2 ? run + 1 : 0;
		if (run > to - from) from = i + 1 - run, to = i + 1;
	}
	g->lead_ns = to - from <= SIMFB_GLASS_STEPS / 4 && !g->rough ? (from + to) * R / (2 * SIMFB_GLASS_STEPS) : 0;
}

// The frame that was to leave at PUBLISHED was committed by the viewer COMMIT ns later and shown SHOWN ns later, on a
// display with a refresh every REFRESH ns (0: it can't say). A timer that runs late is part of both: it will again.
static inline void simfb_glass_shown(struct simfb_glass* g, uint64_t published, uint64_t commit, uint64_t shown, uint64_t refresh) {
	if (refresh < 2000000 || refresh > 50000000 || shown < commit || shown > 1000000000) return;
	int64_t R = (int64_t)refresh, other = R - (int64_t)g->refresh_ns;
	if (other > R / 128 || other < -R / 128) *g = (struct simfb_glass) { .commit_ns = (int64_t)commit, .shown_ns = published + shown };
	g->refresh_ns = refresh;
	if (simfb_glass_follow(g, published + shown)) simfb_glass_says(g, published, commit, 0, g->shown_ns);
	else if (g->rough) g->lead_ns = 0;
	g->commit_ns += ((int64_t)commit - g->commit_ns) / 16;
}

// The frame that was to leave at PUBLISHED, and did LATE ns after that, was never shown: the next one, shown SHOWN ns after
// PUBLISHED, took its place.
static inline void simfb_glass_replaced(struct simfb_glass* g, uint64_t published, uint64_t late, uint64_t shown, uint64_t refresh) {
	uint64_t usual = (uint64_t)g->commit_ns;
	if (!refresh || g->refresh_ns != refresh || shown > 1000000000) return;
	int64_t R = (int64_t)refresh, off = simfb_glass_off(published + shown, g->shown_ns, refresh);
	if (off < R / 8 && off > -R / 8) simfb_glass_says(g, published, late > usual ? late : usual, SIMFB_GLASS_LATER, published + shown - (uint64_t)off);
}
