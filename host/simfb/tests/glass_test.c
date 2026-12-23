// A phone's frames through simfb's slot grid (simfb_pace.h), without and with the display's deadline (simfb_glass.h,
// simfb_aim.h), to a viewer, a compositor and a display: how many pictures stay there for a refresh too long, or are passed
// over, in every place the display's refreshes can have.
#include <assert.h>
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include "../simfb_pace.h"
#include "../simfb_glass.h"
#include "../simfb_aim.h"

static uint64_t bits;
static double any(void) { bits ^= bits << 13, bits ^= bits >> 7, bits ^= bits << 17; return (double)(bits >> 11) / 9007199254740992.0; }
static void seed(unsigned n) { bits = n * 0x9E3779B97F4A7C15ull | 1; for (int i = 0; i < 8; i++) any(); }
static double late(double usual, double rare) { return any() < .02 ? rare * any() : usual * any(); }

struct setup {
	const char* name;
	double hz, display, ppm;       // the phone's rate, the display's, and how much slower the display's clock runs
	double frames, frames_rare;    // ms the frames' times differ by, and one time in 50
	double commits, commits_rare;  // ms the viewer takes, and one time in 50
	double timers, timers_rare;    // ms simfb's timers run late, .2 more or less, and one time in 50
	int every;                     // the app draws a frame each so many of the phone's
	double jump, moves;            // the deadline moves by so much of a refresh, after half the time; the display with it
	double told, told_rare;        // ms the times that the compositor tells are off by, either way, and too late one time in 10
	double mean, most;             // repeats a minute there may be, over all places, and in one; 0: as many as with the grid
};
static const struct setup setups[] = {
	{ "even frames", 120, 120, 0, 1, 2, .05, .3, 0, 0, 1, 0, 0, 0, 0, 0.5, 10 },
	{ "even frames, none late", 120, 120, 0, 1, 1, .05, .3, 0, 0, 1, 0, 0, 0, 0, 0.5, 10 },
	{ "all timers late by 1", 120, 120, 0, 1, 1, .05, .3, 1, 1, 1, 0, 0, 0, 0, 0.5, 10 },
	{ "some timers late by up to 3", 120, 120, 0, 1, 2, .05, .3, 0, 3, 1, 0, 0, 0, 0, 2, 20 },
	{ "some commits late by up to 3", 120, 120, 0, 1, 2, .1, 3, 0, 0, 1, 0, 0, 0, 0, 8, 80 },
	{ "both, 100 ppm", 120, 120, 100, 1, 2, .1, 3, 0, 3, 1, 0, 0, 0, 0, 4, 20 },
	{ "clocks 25 ppm apart", 120, 120, 25, 1, 2, .05, .3, 0, 0, 1, 0, 0, 0, 0, 0.3, 6 },
	{ "clocks 25 ppm apart, the other way", 120, 120, -25, 1, 2, .05, .3, 0, 0, 1, 0, 0, 0, 0, 1.6, 16 },
	{ "uneven frames, 100 ppm", 120, 120, 100, 5, 10, .1, 1, 0, 0, 1, 0, 0, 0, 0, 25, 75 },
	{ "60 Hz", 60, 60, 0, 1.5, 3, .05, .3, 0, 0, 1, 0, 0, 0, 0, 0.5, 8 },
	{ "60 Hz, uneven, 100 ppm", 60, 60, 100, 6, 12, .1, 1, 0, 0, 1, 0, 0, 0, 0, 1.5, 12 },
	{ "60 on 120 Hz", 60, 120, 25, 1.5, 3, .05, .3, 0, 0, 1, 0, 0, 0, 0, 0.5, 6 },
	{ "an app at 60 on 120 Hz, 140 ppm", 120, 120, 140, 1.5, 3, .05, .3, 0, 0, 2, 0, 0, 0, 0, 1.5, 5 },
	{ "an app at 30 on 60 Hz", 60, 60, 25, 3, 6, .05, .3, 0, 0, 2, 0, 0, 0, 0, 1.2, 9 },
	{ "60 on 60.4 Hz: no deadline to go by", 60, 60.4, 0, 1.5, 3, .05, .3, 0, 0, 1, 0, 0, 0, 0, 0, 0 },
	{ "the deadline moves by .2", 120, 120, 0, 1, 2, .05, .3, 0, 0, 1, .2, 0, 0, 0, 2, 20 },
	{ "it moves by .4 the other way, 25 ppm", 120, 120, 25, 1, 2, .05, .3, 0, 0, 1, -.4, 0, 0, 0, 3, 30 },
	{ "the display moves by .3", 120, 120, 0, 1, 2, .05, .3, 0, 0, 1, 0, .3, 0, 0, 2, 12 },
	{ "times told up to 1.5 off", 120, 120, 25, 1, 2, .05, .3, 0, 0, 1, 0, 0, 1.5, 0, 1, 12 },
	{ "one in 10 told up to 4 late", 120, 120, 25, 1, 2, .05, .3, 0, 0, 1, 0, 0, 0, 4, 1, 12 },
	{ "times told up to 3 off, it moves", 120, 120, 25, 1, 2, .05, .3, 0, 0, 1, 0, .3, 3, 0, 8, 110 },
	{ "times told that say nothing", 120, 120, 0, 1, 2, .05, .3, 0, 0, 1, 0, 0, 4.2, 0, 6, 150 },
};
enum { SECONDS = 48, SETTLED = 8, PLACES = 64 };
static const double lead_ns = 6.6e6;   // before a refresh the compositor starts
struct result { double repeats, skips, ms; };   // a minute, a minute, from ready to shown

static struct result show(const struct setup* s, bool aim, double place) {
	struct simfb_pace p = { 0 };
	struct simfb_glass g = { 0 };
	struct simfb_aim a = { 0 };
	const double tick = 1e9 / s->hz * s->every, R = 1e9 / s->display * (1 + s->ppm / 1e6);
	const uint64_t period = (uint64_t)(1e9 / s->hz);
	const int frames = (int)(SECONDS * 1e9 / tick), usual = (int)round(tick / R);
	struct { uint64_t slot, fire, ready; int frame; } waits = { .frame = -1 };                                     // in simfb
	struct { uint64_t slot, late, commit, ready; double shown; int frame; } comes = { .frame = -1 }, sent = comes, on = comes, gone = comes;  // at the viewer; at the compositor; shown, but not yet told; replaced on its way
	struct result r = { 0 };
	double before = 0, lead = lead_ns, base = 5e9 + place * R;
	int n = 0, last = -1;
	uint64_t ready = 0;
	for (int i = 0; i < frames || waits.frame >= 0; ) {
		if (i == frames / 2) lead = lead_ns + s->jump * R, base = 5e9 + (place + s->moves) * R;
		if (!ready) ready = i < frames ? (uint64_t)(5e9 + i * tick + 2e6 + late(s->frames, s->frames_rare) * 1e6) : UINT64_MAX;
		const double takes = sent.frame < 0 ? INFINITY : base + ceil(((double)sent.commit + lead - base) / R) * R - lead;
		const double told = on.frame < 0 ? INFINITY : on.shown, next = fmin(fmin((double)ready, waits.frame < 0 ? INFINITY : (double)waits.fire), comes.frame < 0 ? INFINITY : (double)comes.commit);
		if (told <= next && told <= takes) {
			const uint64_t at = (uint64_t)(on.shown + (s->told ? s->told * (2 * any() - 1) : s->told_rare && any() < .1 ? s->told_rare * any() : 0) * 1e6);
			if (gone.frame >= 0) simfb_glass_replaced(&g, gone.slot, gone.late, at - gone.slot, (uint64_t)R);
			simfb_glass_shown(&g, on.slot, on.commit - on.slot, at - on.slot, (uint64_t)R);
			on.frame = gone.frame = -1;
		} else if (takes <= next) {   // the display takes what is there
			memcpy(&on, &sent, sizeof(on));
			on.shown = takes + lead, sent.frame = -1;
			if (on.frame > SETTLED * 1e9 / tick) {
				int stays = (int)round((on.shown - before) / R);
				r.repeats += stays > usual ? stays - usual : 0, r.skips += on.frame - last - 1, r.ms += (on.shown - (double)on.ready) / 1e6, n++;
			}
			before = on.shown, last = on.frame;
		} else if (comes.frame >= 0 && (double)comes.commit <= next) {   // it takes the place of one that the display hasn't taken
			if (sent.frame >= 0) memcpy(&gone, &sent, sizeof(gone));
			memcpy(&sent, &comes, sizeof(sent)), comes.frame = -1;
		} else if (waits.frame >= 0 && waits.fire <= ready) {   // it leaves, and takes the place of one that the viewer hasn't committed
			simfb_pace_published(&p, waits.ready, period);
			a.left_ns = waits.fire;
			if (comes.frame >= 0) memcpy(&gone, &comes, sizeof(gone));
			comes.slot = waits.slot, comes.late = waits.fire - waits.slot, comes.ready = waits.ready, comes.frame = waits.frame, waits.frame = -1;
			comes.commit = waits.fire + 20000 + (uint64_t)(late(s->commits, s->commits_rare) * 1e6);
		} else {
			if (waits.frame < 0) {
				uint64_t slot = simfb_pace_slot(&p, ready, period), aimed = aim ? simfb_aim_slot(&a, &g, ready, period) : 0;
				waits.slot = aimed ? aimed : slot > ready ? slot : ready;
				waits.fire = waits.slot + (uint64_t)((s->timers || s->timers_rare ? .2 * any() + (any() < .02 ? s->timers_rare * any() : s->timers) : 0) * 1e6);
			}
			waits.ready = ready, waits.frame = i++, ready = 0;
		}
	}
	return (struct result) { r.repeats * 60 / (SECONDS - SETTLED), r.skips * 60 / (SECONDS - SETTLED), r.ms / n };
}

static void displays(void) {
	unsigned bad = 0;
	for (unsigned i = 0; i < sizeof(setups) / sizeof(setups[0]); i++) {
		const struct setup* s = &setups[i];
		struct result mean[2] = { 0 }, most[2] = { 0 };
		for (int k = 0; k < PLACES; k++)
			for (int aim = 0; aim < 2; aim++) {
				seed(11 + (unsigned)k);
				struct result r = show(s, aim, k / (double)PLACES);
				mean[aim].repeats += r.repeats / PLACES, mean[aim].skips += r.skips / PLACES, mean[aim].ms += r.ms / PLACES;
				most[aim].repeats = fmax(most[aim].repeats, r.repeats), most[aim].skips = fmax(most[aim].skips, r.skips);
			}
		printf("%-36s", s->name);
		for (int aim = 1; aim >= 0; aim--) printf("%s repeats a minute %6.1f (at most %4.0f), skips %6.1f (%4.0f), ready to shown %5.2f ms", aim ? "" : ";  the grid's:",
			mean[aim].repeats, most[aim].repeats, mean[aim].skips, most[aim].skips, mean[aim].ms);
		puts("");
		bool same = mean[1].repeats == mean[0].repeats && mean[1].ms == mean[0].ms;
		if (s->mean ? mean[1].repeats > s->mean || most[1].repeats > s->most || mean[1].skips > s->mean + .7 || mean[1].ms > mean[0].ms + 2.3 : !same) puts("       ^ too many, or too late"), bad++;
	}
	fflush(stdout);
	assert(!bad);
}

// The rules of simfb_aim.h, each by itself, with a deadline that is known: at D + k R for what leaves simfb.
static const uint64_t R = 8333333, D = 1000000000000;
static uint64_t leaves(struct simfb_aim* a, uint64_t now) {
	const struct simfb_glass g = { .shown_ns = D + (now - D) / R * R + 6650000, .refresh_ns = R, .commit_ns = 50000, .lead_ns = 6600000 };
	uint64_t t = simfb_aim_slot(a, &g, now, R);
	assert(t >= now && t <= now + R * 5 / 4);
	return a->left_ns = t;
}
static uint64_t taken(uint64_t t) { return (t - D + R - 1) / R; }   // by which refresh

static void rules(void) {
	const uint64_t ms = 1000000, quarter = R / 4 + 1;
	struct simfb_aim a = { 0 };
	// Frames that are ready 3 ms before a deadline leave at once. One is late by 4 ms: it is shown a refresh later, and so are
	// all after it, which leave when the one before has been taken. After 10 s in which none needed that they go back, once.
	uint64_t k = 1, late = 100, back = late + SIMFB_AIM_KEEP / R + 1;
	for (; k < late; k++) assert(leaves(&a, D + k * R - 3 * ms) == D + k * R - 3 * ms);
	uint64_t t = leaves(&a, D + k * R + ms);
	assert(taken(t) == k + 1 && t <= D + k * R + quarter), k++;
	for (; k < back; k++) t = leaves(&a, D + k * R - 3 * ms), assert(taken(t) == k + 1 && t >= D + k * R && t <= D + k * R + quarter);
	for (; k < back + 2000; k++) assert(leaves(&a, D + k * R - 3 * ms) == D + k * R - 3 * ms);
	// One that comes less than .75 ms before the deadline is too late for it; each such starts the 10 s again.
	assert(taken(leaves(&a, D + k * R - ms)) == k), k++;
	for (int i = 0; i < 3; i++) {
		assert(taken(leaves(&a, D + k * R - ms / 2)) == k + 1), k++;
		for (uint64_t end = k + SIMFB_AIM_KEEP / R - 10; k < end; k++) assert(taken(leaves(&a, D + k * R - 3 * ms)) == k + 1);
	}
	// After a gap a frame goes to the first refresh it can make, and so do those that follow.
	k += 6;
	for (uint64_t end = k + 100; k < end; k++) assert(leaves(&a, D + k * R - 3 * ms) == D + k * R - 3 * ms);
	// An app that draws every third refresh: one frame late by 1.5 ms, then all a refresh later, for 10 s.
	k += 3;
	for (uint64_t end = k + 300; k < end; k += 3) assert(taken(leaves(&a, D + k * R - 2 * ms)) == k);
	assert(taken(leaves(&a, D + k * R - ms / 2)) == k + 1), k += 3;
	for (uint64_t end = k + SIMFB_AIM_KEEP / R - 4; k < end; k += 3) assert(taken(leaves(&a, D + k * R - 2 * ms)) == k + 1);
	k += 3;
	for (uint64_t end = k + 300; k < end; k += 3) assert(taken(leaves(&a, D + k * R - 2 * ms)) == k);
	// The timer of one came a refresh late: the next one doesn't go to the same refresh.
	assert(taken(leaves(&a, D + k * R - 2 * ms)) == k), a.left_ns = D + (k + 1) * R + ms;
	assert(taken(leaves(&a, D + (k + 1) * R + R * 6 / 10 - 2 * ms)) == k + 3), k += 6;
	// Single frames, more than 100 ms apart, have nothing to be even with: none waits for a later refresh, whatever was before.
	assert(taken(leaves(&a, D + k * R - ms / 2)) == k + 1), k += 3;
	assert(taken(leaves(&a, D + k * R - 2 * ms)) == k + 1), k += 13;
	for (uint64_t end = k + 130; k < end; k += 13) assert(taken(leaves(&a, D + k * R - 2 * ms)) == k);
	// When nothing can be said: no deadline, none for 2 s, or a display that doesn't show the phone's rate in whole refreshes
	struct simfb_glass g = { .shown_ns = D, .refresh_ns = R, .commit_ns = 50000, .lead_ns = 6600000 }, none = g;
	none.lead_ns = 0;
	assert(simfb_aim_slot(&a, &g, D + 1999 * ms, R) && !simfb_aim_slot(&a, &g, D + 2001 * ms, R) && !simfb_aim_slot(&a, &none, D, R));
	const uint64_t whole[] = { R + R / 300, R - R / 300, 2 * R, 5 * R }, other[] = { R + R / 200, R - R / 200, R / 2, R * 3 / 2 };
	for (int i = 0; i < 4; i++) assert(simfb_aim_slot(&a, &g, D, whole[i]) && !simfb_aim_slot(&a, &g, D, other[i]));
	// Whatever comes: each refresh takes one frame, but for a step back, which needs 10 s.
	seed(5), a = (struct simfb_aim) { 0 };
	uint64_t now = D + R, last = 0, stepped = 0;
	for (int even = 0; even < 2; even++) {
		unsigned steps = 0;
		const uint64_t from = now;
		for (uint64_t i = 0; i < 400000; i++) {
			const double how = any();
			uint64_t next = even ? from + i * R + (uint64_t)((how < .0005 ? 14 : 2) * any() * 1e6) : now + (uint64_t)((how < .001 ? 300 : how < .5 ? 9 : how < .9 ? 17 : 40) * any() * 1e6) + 1;
			if (next <= now) continue;
			now = next;
			if (now < a.left_ns) continue;   // one waits: this one takes its place
			t = leaves(&a, now);
			assert(taken(t) >= last);
			if (taken(t) == last) assert(now - stepped >= SIMFB_AIM_KEEP), stepped = now, steps++;
			last = taken(t);
		}
		printf("%s frames: %u steps back in %.0f s\n", even ? "even" : "any", steps, (double)(now - from) / 1e9);
		assert(even ? steps > 10 : steps < 10);
	}
}

// The deadline by itself, with even refreshes:
static bool same(struct simfb_glass a, struct simfb_glass b) {
	return a.shown_ns == b.shown_ns && a.refresh_ns == b.refresh_ns && a.commit_ns == b.commit_ns && a.lead_ns == b.lead_ns && !memcmp(a.against, b.against, sizeof(a.against));
}
static const uint64_t commit = 50000;
static void frame(struct simfb_glass* g, uint64_t t, uint64_t takes, uint64_t before) {   // committed BEFORE the refresh at T, TAKES after it left
	simfb_glass_shown(g, t - before - takes, takes, takes + before, R);
}
static uint64_t shows(struct simfb_glass* g, uint64_t t, unsigned frames, uint64_t one, uint64_t other) {   // in turn ONE and OTHER before the refresh
	for (unsigned i = 0; i < frames; i++, t += R) frame(g, t, commit, i & 1 ? one : other);
	return t;
}
static bool about(int64_t lead_ns, double ms) { return fabs((double)lead_ns / 1e6 - ms) < .13; }

static void deadline(void) {
	struct simfb_glass known = { 0 };   // 6.2 to 7 ms before the refresh
	uint64_t t = shows(&known, D, 100, 7000000, 6200000 + R);
	assert(about(known.lead_ns, 6.6));
	// It counts as soon as it is within an eighth of a refresh either way, no sooner.
	struct simfb_glass g = { 0 };
	shows(&g, D, 20, 7000000, 7000000 - R / 4 - 400000 + R), assert(!g.lead_ns);
	g = (struct simfb_glass) { 0 };
	shows(&g, D, 20, 7000000, 7000000 - R / 4 + 400000 + R), assert(about(g.lead_ns, 6.16));
	// Shown before it was committed, or more than a second after it was sent, or at no known rate: no report of this display.
	g = known;
	simfb_glass_shown(&g, t, commit, commit - 1, R), simfb_glass_shown(&g, t, commit, 1000000001, R), simfb_glass_shown(&g, t, commit, 7000000, 0);
	simfb_glass_shown(&g, t, commit, 7000000, 1999999), simfb_glass_shown(&g, t, commit, 7000000, 50000001);
	assert(same(g, known));
	simfb_glass_shown(&g, t, commit, 1000000000, R);
	assert(!same(g, known));
	// One frame against a part of the time between is chance, two are not.
	g = known;
	frame(&g, t, commit, 6600000);
	assert(g.lead_ns == known.lead_ns);
	frame(&g, t, commit, 6600000);
	assert(g.lead_ns > 6300000 && g.lead_ns < 6500000);
	// A frame that speaks against what is known makes all that was said before count for an eighth less.
	g = known;
	frame(&g, t, commit, 5000000);
	assert(known.against[0] == 64 && g.against[0] == 56);
	// One report that doesn't fit changes nothing: a refresh late, half a refresh too soon, long after, committed late for its refresh.
	const uint64_t odd[] = { 6200000 + 2 * R, 7000000 - R / 2, 90000000, 1200000 + R }, commits[] = { commit, commit, commit, commit + 5000000 };
	for (int i = 0; i < 4; i++) g = known, frame(&g, t, commits[i], odd[i]), assert(about(g.lead_ns, 6.6));
	// When the deadline does move, it is found again within thirty frames.
	g = known;
	unsigned frames = 0;
	for (uint64_t at = t; frames < 100 && !about(g.lead_ns, 3.6); frames += 2) at = shows(&g, at, 2, 4000000, 3200000 + R);
	assert(frames <= 30);
	// Also when it wasn't known before: frames that all came long before the deadline, and then all after the one it is now.
	g = (struct simfb_glass) { 0 };
	t = shows(&g, shows(&g, D, 100, 9000000, 9500000), 200, 9300000 + R, 9900000 + R), assert(!g.lead_ns);
	shows(&g, t, 30, 10400000, 9600000 + R), assert(g.lead_ns > 9600000 && g.lead_ns < 10400000);
	// At another refresh rate (by more than a 128th) all starts anew.
	const uint64_t other[] = { R + R / 100, R - R / 100, R * 2 }, near[] = { R + R / 200, R - R / 200 };
	for (int i = 0; i < 3; i++) {
		struct simfb_glass none = { .commit_ns = 70000 };
		g = known;
		simfb_glass_shown(&g, t, 70000, 7000000, other[i]), simfb_glass_shown(&none, t, 70000, 7000000, other[i]);
		assert(same(g, none) && !g.lead_ns);
	}
	for (int i = 0; i < 2; i++) g = known, simfb_glass_shown(&g, t - 7000000, commit, commit + 7000000, near[i]), assert(g.lead_ns);
	// A viewer that takes longer from now on is followed: a sixteenth of the way with each frame.
	g = known;
	frame(&g, t, commit + 1600000, 7000000);
	assert(g.commit_ns >= known.commit_ns + 99000 && g.commit_ns <= known.commit_ns + 101000);
	for (int i = 0; i < 100; i++) frame(&g, t += R, commit + 1600000, 7000000);
	assert(g.commit_ns > (int64_t)commit + 1590000);
	// All frames leave .1 ms before the deadline: nobody knows. Some are replaced, for the viewer took a little longer: it can't
	// be much later than that. Its usual time stays as it is. A timer that ran late, though, explains it.
	for (int late_timer = 0; late_timer < 2; late_timer++) {
		g = (struct simfb_glass) { 0 };
		t = shows(&g, D, 50, 6700000, 6700000), assert(!g.lead_ns);
		for (int i = 0; i < 4; i++) simfb_glass_replaced(&g, t - 6700000 - commit, late_timer ? 5000000 : 20000, commit + 6700000 + R, R), t = shows(&g, t + R, 10, 6700000, 6700000);
		assert(late_timer ? !g.lead_ns : g.lead_ns > 5600000 && g.lead_ns < 6700000);
		assert(g.commit_ns > 45000 && g.commit_ns < 55000);
	}
	// They leave up to .3 ms before or after it, and each that comes after is replaced: that says where it is, to .2 ms.
	g = (struct simfb_glass) { 0 };
	for (int i = 0; i < 60; i++, t += 2 * R) {
		uint64_t before = (uint64_t)(6.6e6 - .3e6 * any()) + R;
		simfb_glass_replaced(&g, t - before - commit, 20000, commit + before, R);
		frame(&g, t, commit, (uint64_t)(6.6e6 + .3e6 * any()));
	}
	assert(g.lead_ns > 6400000 && g.lead_ns < 6800000);
}

// The refreshes by themselves: what is told of them comes late, or is off either way.
static uint64_t apart(const struct simfb_glass* g, uint64_t t) { return (uint64_t)llabs(simfb_glass_off(g->shown_ns, t, R)); }
static void refreshes(void) {
	struct simfb_glass known = { 0 };
	const uint64_t t = shows(&known, D, 200, 7000000, 6200000 + R);
	assert(apart(&known, t) < 2 && !known.rough_ns);
	// One time that is 3 ms late moves them by a 128th at most, and says nothing of the deadline. The next ones bring them back.
	struct simfb_glass g = known;
	simfb_glass_shown(&g, t - 7000000, commit, commit + 9950000, R);
	assert(apart(&g, t) == R / 128 && g.lead_ns == known.lead_ns && !memcmp(g.against, known.against, sizeof(g.against)));
	shows(&g, t + R, 60, 7000000, 6200000 + R), assert(apart(&g, t) < 3000);
	// So do seven that are all as late. With the eighth the display has moved, and the deadline with it.
	g = known;
	for (unsigned i = 0; i < 7; i++) frame(&g, t + 3000000 + i * R, commit, 7000000), assert(apart(&g, t) <= (i + 1) * (R / 128) && g.lead_ns == known.lead_ns);
	frame(&g, t + 3000000 + 7 * R, commit, 7000000);
	assert(apart(&g, t + 3000000) < 2 && about(g.lead_ns, 6.6));
	// Eight that are late, but each by another time, are only late.
	g = known, seed(3);
	for (unsigned i = 0; i < 24; i++) frame(&g, t + (i & 1 ? 1500000 : 3500000) + i * R, commit, 7000000);
	assert(g.moved <= 1 && apart(&g, t) <= 24 * (R / 128));
	// A frame that was replaced counts for the even refresh, too. When the time told is far off, it says nothing, and neither
	// does one of another rate or from long ago.
	struct simfb_glass even = known;
	const uint64_t before = 6500000 + R + commit;
	simfb_glass_replaced(&even, t - before, 20000, before, R), assert(!same(even, known));
	g = known, simfb_glass_replaced(&g, t - before, 20000, before + 900000, R), assert(same(g, even));
	g = known, simfb_glass_replaced(&g, t - before, 20000, before + 1500000, R), assert(same(g, known));
	simfb_glass_replaced(&g, t - before, 20000, before, R * 2), simfb_glass_replaced(&g, t - before, 20000, before, 0);
	simfb_glass_replaced(&g, t - before, 20000, before + 120 * R, R), assert(same(g, known));
	// After a pause a clock that runs otherwise by up to a 1024th is followed at once, more only by and by.
	g = known, frame(&g, t + 1000 * R + 1000 * R / 1100, commit, 7000000), assert(apart(&g, t + 1000 * R / 1100) < 2);
	g = known, frame(&g, t + 100 * R + 100 * R / 900, commit, 7000000), assert(apart(&g, t) <= R / 128);
	// All are off by up to 1.5 ms: they are known to .8 ms, and the deadline to 1.3.
	g = known;
	unsigned without = 0, again = 0;
	for (unsigned i = 1; i < 30000; i++) {
		frame(&g, t + i * R + (uint64_t)(3e6 * any()) - 1500000, commit, i & 1 ? 7000000 : 6200000 + R);
		assert(apart(&g, t) < 800000 && (!g.lead_ns || (g.lead_ns > 5300000 && g.lead_ns < 7900000))), without += !g.lead_ns;
	}
	assert(without < 600);
	// They say nothing: then no deadline is known, a second later. It is again a second after they are better.
	without = 0;
	for (unsigned i = 0; i < 1200; i++) frame(&g, t + (uint64_t)(any() * 1e9), commit, 7000000), without += i >= 240 && g.lead_ns;
	assert(without < 100);
	g = known;
	for (unsigned i = 0; i < 600; i++) frame(&g, t + i * R + R / 2 + (i & 1 ? R / 8 : 0), commit, 7000000);
	assert(!g.lead_ns);
	for (uint64_t at = t; !g.lead_ns; again += 2) at = shows(&g, at, 2, 7000000, 6200000 + R), assert(again < 200);
}

// Whatever a viewer reports, a frame leaves within a refresh and a quarter.
static void anything(void) {
	seed(1);
	for (int turn = 0; turn < 20000; turn++) {
		struct simfb_glass g = { 0 };
		struct simfb_aim a = { 0 };
		const uint64_t rates[] = { 0, 1, 1999999, 4166666, 8333333, 16666666, 50000000, 4294967295u };
		uint64_t refresh = rates[turn % 8], period = turn % 3 ? 8333333 : 16666666, now = turn % 5 ? (uint64_t)(any() * 1e15) : 1;
		for (int i = 0; i < 100; i++) {
			now += (uint64_t)(any() * 3e7) + (any() < .01 ? 3000000000u : 0);
			if (now < a.left_ns) now = a.left_ns;
			uint64_t slot = simfb_aim_slot(&a, &g, now, period);
			assert(!slot || (g.lead_ns && slot >= now && slot <= now + period * 5 / 4 + 100000));
			if (slot) a.left_ns = slot;
			uint64_t took = (uint64_t)(any() * (any() < .1 ? 4e9 : 1e6)), shown = any() < .1 ? (uint64_t)(any() * 1.8e19) : took + (uint64_t)(any() * 2e7);
			if (any() < .2) simfb_glass_replaced(&g, now, took, shown, refresh);
			else simfb_glass_shown(&g, now, took, shown, any() < .02 ? rates[(unsigned)(any() * 8)] : refresh);
			assert(g.lead_ns >= 0 && g.lead_ns <= 2 * (int64_t)g.refresh_ns);
			if (g.refresh_ns != refresh) refresh = g.refresh_ns ? g.refresh_ns : refresh;
		}
	}
}

int main(void) {
	deadline();
	refreshes();
	rules();
	anything();
	displays();
	puts("ok");
	return 0;
}
