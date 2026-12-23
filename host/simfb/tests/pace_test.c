// Streams of frames through simfb_pace.h as simfb.c drives it: one frame waits at a time, a newer one takes its place.
// Each also goes through the rule before it (`before`), and what leaves both to a display with a clock of its own, in
// every phase: how many frames are repeated or skipped there, and how long they take.
#include <assert.h>
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include "../simfb_pace.h"

#define MOST 20000
static struct { uint64_t submitted, gpu; } in[MOST];
static uint64_t ready[MOST], out[MOST], out_ready[MOST];
static unsigned count, published, replaced;

static uint32_t dice;
static double part(void) { return (dice = dice * 1664525u + 1013904223u) / 4294967296.0; }
static void frame(double at_ms, double gpu_ms) {
	assert(count < MOST);
	in[count].submitted = 1000000000ull + (uint64_t)(at_ms * 1e6), in[count++].gpu = (uint64_t)(gpu_ms * 1e6);
}
static int by_time(const void* a, const void* b) { return (*(const uint64_t*)a > *(const uint64_t*)b) - (*(const uint64_t*)a < *(const uint64_t*)b); }
static int by_ms(const void* a, const void* b) { return (*(const double*)a > *(const double*)b) - (*(const double*)a < *(const double*)b); }

// The rule before: the grid moves to every frame that is early by less than a quarter period, and to no other.
struct before { uint64_t last, budget, at; };
static uint64_t before_slot(struct before* p, uint64_t now, uint64_t period) {
	uint64_t next = p->last + period, past = now - p->at < 2000000000ull ? now - p->at : 2000000000ull;
	p->budget += past * (period / 16) / 1000000000ull;
	if (p->budget > period / 4) p->budget = period / 4;
	p->at = now;
	if (next > now && next - now < period / 4) {
		uint64_t move = next - now < period / 8 ? next - now : period / 8;
		if (move > p->budget) move = p->budget;
		p->budget -= move, p->last -= move, next -= move;
	}
	return next > now ? next : now;
}
static void before_published(struct before* p, uint64_t now, uint64_t period) {
	if (now - p->last < 2 * period) p->last += period;
	else p->last = now, p->budget = period / 4, p->at = now;
	if (p->last > now) p->last = now;
}

static void run(bool now, uint64_t period) {
	struct simfb_pace pace = { 0 };
	struct before old = { 0 };
	uint64_t slot = 0, done = 0;
	unsigned newest = 0;
	bool armed = false;
	qsort(in, count, sizeof(in[0]), by_time);
	for (unsigned i = 0; i < count; i++) ready[i] = done = (done > in[i].submitted ? done : in[i].submitted) + in[i].gpu;
	published = replaced = 0;
	for (unsigned i = 0; i < count || armed;) {
		if (armed && (i == count || slot <= ready[i])) {
			assert(slot >= ready[newest]);
			now ? simfb_pace_published(&pace, ready[newest], period) : before_published(&old, slot, period);
			out_ready[published] = ready[newest], out[published++] = slot;
			armed = false;
			continue;
		}
		newest = i++;
		if (armed) {
			replaced++;
			continue;
		}
		slot = now ? simfb_pace_slot(&pace, ready[newest], period) : before_slot(&old, ready[newest], period);
		armed = true;
	}
}

// Mean a phase: refreshes with no new frame, and frames never shown; the time from ready to shown.
struct seen { double repeats, skipped, ms; };
static struct seen display(uint64_t period, double ppm) {
	struct seen r = { 0 };
	for (int phase = 0; phase < 16; phase++) {
		double refresh = (double)period * (1 - ppm / 1e6), t = (double)(out[0] - out[0] % period) + phase * refresh / 16, ms = 0;
		unsigned shown = 0;
		for (unsigned i = 0; i < published; t += refresh) {
			unsigned next = i;
			while (next < published && (double)out[next] <= t) next++;
			if (next == i) { r.repeats += i ? 1. / 16 : 0; continue; }
			r.skipped += (next - i - 1) / 16.;
			ms += (t - (double)out_ready[next - 1]) / 1e6, shown++, i = next;
		}
		r.ms += ms / shown / 16;
	}
	r.skipped += replaced;
	return r;
}

// ---- streams: what the render server submits in SECONDS on a display of HZ, each frame's GPU time LEAST to MOST ms
struct stream {
	const char* name;
	double least, most;
	double rate;          // frames a second at the display's refreshes; 0: every refresh
	double other;         // a second source of so many a second, at any time
	double extra;         // one more frame half a refresh after every this many
	double rare, slow;    // this part of the frames takes SLOW ms
	double motion, pause; // so many seconds of frames, up to so many seconds of none
	bool open;            // more repeats than before are no fault: the rule before kept one frame waiting, or the stream has no one place
};
static const double seconds = 30;
static void make(const struct stream* s, double hz, unsigned seed) {
	double refresh = 1e3 / hz, other = 0, until = s->motion ? s->motion : seconds, again = 0;
	dice = seed * 7919;
	count = 0;
	for (unsigned i = 0; i < seconds * hz; i++) {
		double at = i * refresh, late = part() < .02 ? part() * refresh / 2 : part() * refresh / 16;
		if (at / 1e3 > until) {
			if (!again) again = until + s->pause * (.1 + .9 * part());
			if (at / 1e3 < again) continue;
			until = again + s->motion * (.2 + .8 * part()), again = 0;
		}
		if (s->rate && floor(i * s->rate / hz) == floor((i + 1) * s->rate / hz)) continue;
		frame(at + late, s->rare && part() < s->rare ? s->slow : s->least + (s->most - s->least) * part());
		if (s->extra && i % (unsigned)s->extra == 100) frame(at + refresh / 2, s->least);
	}
	if (s->other)
		for (other = part() * 1e3 / s->other; other < seconds * 1e3; other += 1e3 / s->other) frame(other, s->least + (s->most - s->least) * part());
}
static const struct stream streams[] = {
	{ .name = "every refresh", 2, 3 },
	{ .name = "every refresh, one extra frame in 600", 2, 3, .extra = 600 },
	{ .name = "GPU 1 to 7 ms", 1, 7 },
	{ .name = "GPU 2 to 14 ms", 2, 14 },
	{ .name = "GPU 2 or 14 ms", 2, 2, .rare = .5, .slow = 14, .open = true },
	{ .name = "GPU 2 ms, one in 20 of 14 ms", 2, 3, .rare = .05, .slow = 14 },
	{ .name = "GPU 2 ms, one in 100 of 14 ms", 2, 3, .rare = .01, .slow = 14 },
	{ .name = "an app at 24 frames a second", 2, 5, .rate = 24 },
	{ .name = "an app at 30", 2, 5, .rate = 30 },
	{ .name = "an app at 40", 2, 5, .rate = 40 },
	{ .name = "an app at 40, GPU 2 to 14 ms", 2, 14, .rate = 40 },
	{ .name = "an app at 45", 2, 5, .rate = 45 },
	{ .name = "two apps, one at 24", 1, 3, .other = 24 },
	{ .name = "two apps, one at 30", 1, 3, .other = 30 },
	{ .name = "two apps, one at 59", 1, 3, .other = 59 },
	{ .name = "two apps, at 40 and 30", 1, 3, .rate = 40, .other = 30, .open = true },
	{ .name = "motion after a long pause", 2, 4, .motion = 2, .pause = 8 },
	{ .name = "motion after short pauses", 2, 4, .motion = 1, .pause = .3 },
	{ .name = "motion after short pauses, GPU 2 to 14 ms", 2, 14, .motion = 1, .pause = .3 },
};
static void against_before(void) {
	const double rates[] = { 60, 75, 90, 120 }, clocks[] = { 0, 1000, -1000, 150 };
	unsigned worse = 0;
	for (int h = 0; h < 4; h++)
		for (unsigned i = 0; i < sizeof(streams) / sizeof(streams[0]); i++) {
			uint64_t period = (uint64_t)(1e9 / rates[h]);
			struct seen was = { 0 }, is = { 0 };
			const int seeds = 4;
			for (int seed = 1; seed <= seeds; seed++) {
				make(&streams[i], rates[h], (unsigned)seed);
				for (int now = 0; now < 2; now++) {
					run(now, period);
					for (int c = 0; c < 4; c++) {
						struct seen r = display(period, clocks[c]), *to = now ? &is : &was;
						to->repeats += r.repeats / 4 / seeds, to->skipped += r.skipped / 4 / seeds, to->ms += r.ms / 4 / seeds;
					}
				}
			}
			printf("%3.0f Hz %-42s repeats %6.1f, were %6.1f; skipped %6.1f, were %6.1f; ready to shown %5.2f ms, was %5.2f\n",
				rates[h], streams[i].name, is.repeats, was.repeats, is.skipped, was.skipped, is.ms, was.ms);
			// (the streams are random: a tenth, and four frames, is what differs from one set to the next)
			if (!streams[i].open && (is.repeats > was.repeats * 1.1 + 4 || is.skipped > was.skipped * 1.1 + 4)) puts("       ^ worse"), worse++;
		}
	fflush(stdout);
	assert(!worse);
}

// ---- what the grid promises
static struct { double wait[2], wait_most, rate, interval; } settled;   // ms, from SECONDS on: waits p50 p95 max; the longest interval
static void settle(double hz, double from) {
	static double waits[MOST];
	uint64_t period = (uint64_t)(1e9 / hz), first = 0;
	unsigned m = 0;
	run(true, period);
	settled.interval = 0;
	for (unsigned i = 1; i < published; i++) {
		if (out[i] < 1000000000ull + (uint64_t)(from * 1e9)) continue;
		if (!first) first = out[i];
		else settled.interval = fmax(settled.interval, (double)(out[i] - out[i - 1]) / 1e6);
		waits[m++] = (double)(out[i] - out_ready[i]) / 1e6;
	}
	qsort(waits, m, sizeof(waits[0]), by_ms);
	settled.wait[0] = waits[m / 2], settled.wait[1] = waits[m * 95 / 100], settled.wait_most = waits[m - 1];
	settled.rate = (m - 1) * 1e9 / (double)(out[published - 1] - first);
}
static void source(unsigned n, double rate, double jitter) {
	count = 0, dice = 1;
	for (unsigned i = 0; i < n; i++) frame(i * 1e3 / rate + part() * jitter, 0);
}
static void promises(double hz) {
	double period = 1e3 / hz;
	// Even frames leave as they come.
	source(3600, hz, .1), settle(hz, 10);
	assert(settled.wait[1] < period / 8 && settled.interval < period * 1.02 && !replaced);
	// Uneven ones wait hardly longer than the latest of them needs, also after frames too many.
	source(3600, hz, period * .45);
	for (int i = 0; i < 6; i++) frame(i * 9e3 + 1e3 + period / 2, 0);
	settle(hz, 10);
	assert(settled.wait[0] < period * .4 && settled.rate < hz * 1.002);
	// When frames are late again and again, the grid makes room for them at once, and keeps it while they come.
	source(3600, hz, .1);
	for (int i = 0; i < 12; i++) in[2000 + i * (int)hz / 2].submitted += (uint64_t)(period * .4e6);
	run(true, (uint64_t)(1e9 / hz));
	unsigned behind = 0;
	for (unsigned i = 1200; i < published; i++) behind += (double)(out[i] - out[i - 1]) > period * 1.1e6;
	assert(behind <= 3 && !replaced);
	// A source faster than the display is held to the display's rate (the first of these, less than one frame a second
	// faster, isn't), a slower one never waits for long.
	const double faster[] = { 1.0025, 1.02, 1.04, 1.14, 1.9 }, slower[] = { .75, .5, .4, .25 };
	for (int i = 0; i < 5; i++) {
		source(6000, hz * faster[i], .3), settle(hz, 10);
		assert(settled.rate < (i ? hz * 1.0001 + .01 : hz * faster[0] + .01) && settled.rate > hz * .997 && (replaced || !i) && settled.wait_most < period * 1.05);
	}
	for (int i = 0; i < 4; i++) {
		source(3000, hz * slower[i], .3), settle(hz, 10);
		assert(!replaced && settled.wait[1] < period * .55);
	}
	// An app at half the display's rate is shown evenly, also when its frames are ready now early, now late.
	source((unsigned)(20 * hz), hz / 2, period * .3), settle(hz, 10);
	assert(!replaced && settled.interval < period * 2.02);
	// After a pause the first frame leaves at once, and the grid is where it was.
	source(1200, hz, 0);
	unsigned first = count;
	for (int i = 0; i < 1200; i++) frame(1200e3 / hz + 777.7 * period + i * period + (i ? 0 : period * .2), 0);
	run(true, (uint64_t)(1e9 / hz));
	assert(published == count && out[first] == ready[first] && !replaced);
}

// SECONDS of even frames, those from FROM to TO (in s) and every EVERY-th later by LATE periods; how long frame I waited.
static void slow_ones(double hz, double from, double to, unsigned every, double late) {
	source((unsigned)(seconds * hz), hz, 1e3 / hz / 16);
	for (unsigned i = 0; i < count; i++)
		if ((i >= from * hz && i < to * hz) || (every && i % every == every - 1)) in[i].submitted += (uint64_t)(late * 1e9 / hz);
	run(true, (uint64_t)(1e9 / hz));
}
static double waited(double from, double to) {   // the longest, in ms
	double most = 0;
	for (unsigned i = 0; i < published; i++) {
		double at = (double)(out_ready[i] - 1000000000ull) / 1e9;
		if (at >= from && at < to) most = fmax(most, (double)(out[i] - out_ready[i]) / 1e6);
	}
	return most;
}
static void slow_frames(double hz) {
	const double period = 1e3 / hz, usual = period * .27;   // three sixteenths, and what the frames differ by
	// The room that a second of slow frames took is given back a second after the last of them, all of it in one step.
	slow_ones(hz, 10, 11, 0, .45);
	assert(waited(11.05, 11.9) > period * .45 && waited(12.1, seconds) < usual);
	unsigned skipped = 0;
	for (unsigned i = 1; i < published; i++) skipped += out[i] - out[i - 1] < (uint64_t)(period * .9e6);
	assert(skipped <= 1 && replaced <= 1);
	// One slow frame every 1.5 s doesn't keep the others waiting all the time.
	slow_ones(hz, 0, 0, (unsigned)(1.5 * hz), .45);
	unsigned few = 0;
	for (unsigned i = 0; i < published; i++) few += out[i] - out_ready[i] < (uint64_t)(usual * 1e6);
	assert(few > published * .25);
	// A frame that is late by more than half a period gives its slot to the next one. It gets room too: the ones like it
	// that come within the second are all shown.
	slow_ones(hz, 0, 0, (unsigned)(hz / 2), .6);
	assert(replaced <= 4);
	// Two slow ones in a row, the second still slower: it leaves at once as the first did, the one after it takes neither's
	// place.
	slow_ones(hz, 0, 0, (unsigned)(1.5 * hz), .3);
	for (unsigned i = (unsigned)(1.5 * hz); i < count; i += (unsigned)(1.5 * hz)) in[i].submitted += (uint64_t)(.85e9 / hz);
	run(true, (uint64_t)(1e9 / hz));
	assert(!replaced);
	// Slow frames before the screen stands still: what comes after it waits for them for a second at most, and not at all
	// when they weren't the last ones.
	for (int rest = 0; rest < 2; rest++) {
		source(1200, hz, period / 16);
		for (int i = 0; i < 100; i++) in[1199 - (rest ? (int)hz / 2 : 0) - i].submitted += (uint64_t)(period * .45e6);
		for (int i = 0; i < 1200; i++) frame(1200e3 / hz + 500 * period + i * period + part() * period / 16, 0);
		run(true, (uint64_t)(1e9 / hz));
		double again = 1700. / hz;
		assert(waited(again + (rest ? 0 : 1.1), again + 9) < usual);
	}
}

// Two frames 3 ms apart after a pause, at every place on the grid: the first at once, the second within a refresh.
static void after_a_pause(double hz) {
	const uint64_t period = (uint64_t)(1e9 / hz);
	for (unsigned place = 0; place < 100; place++) {
		struct simfb_pace pace = { 0 };
		uint64_t t = 5000000000ull;
		for (int i = 0; i < 300; i++, t += period) t = simfb_pace_slot(&pace, t, period), simfb_pace_published(&pace, t, period);
		int64_t grid = pace.slot_ns;
		t += 700000000 + period * place / 100;
		assert(simfb_pace_slot(&pace, t, period) == t && pace.slot_ns <= (int64_t)t);
		simfb_pace_published(&pace, t, period);
		assert((pace.slot_ns - grid) % (int64_t)period == 0);   // however late, it doesn't move the grid
		assert(simfb_pace_slot(&pace, t + 3000000, period) <= t + (period > 3000000 ? period : 3000000));
	}
}

// ---- the numbers in simfb_pace.h, each by itself: how long a frame waits, in periods
static struct simfb_pace grid;
static uint64_t slot_at;   // the one of the last even frame
static double P;
static double frame_at(double t) {   // ready at this time
	uint64_t now = (uint64_t)t, to = simfb_pace_slot(&grid, now, (uint64_t)P);
	simfb_pace_published(&grid, now, (uint64_t)P);
	return (double)(to - now) / P;
}
// N frames, each EARLY before its slot; how long the last one waited
static double even(int n, double early) {
	double waited = 0;
	for (int i = 0; i < n; i++) waited = frame_at((double)(slot_at += (uint64_t)P) - early * P);
	return waited;
}
static double later(double by) { return frame_at((double)(slot_at += (uint64_t)P) + by * P); }   // a frame after its slot
static void start(double early) { grid = (struct simfb_pace) { 0 }, slot_at = (uint64_t)P * 1000, frame_at((double)slot_at), even(1, early); }
static bool is(double a, double b) { return fabs(a - b) < 1e-5; }
static void numbers(double hz) {
	const double spare = 3. / 16;
	const int second = (int)hz;
	P = floor(1e9 / hz);
	// Room is given back a second after a frame last needed it, not before; three sixteenths of a period are left.
	start(.45);
	for (int i = 2; i < 3 * second; i++) {
		bool old = (i - 1.45) * P >= 1e9;
		assert(is(even(1, .45), old ? spare : .45));
	}
	// A late frame leaves at once and moves the grid by as much, a quarter of a period at most.
	const double lates[] = { .1, .2, .25, .3, .45 };
	for (int i = 0; i < 5; i++) {
		start(spare);
		assert(is(later(lates[i]), 0) && is(even(1, spare), spare + fmin(lates[i], .25)));
	}
	// No frame for less than 100 ms is a slow app: such a frame moves the grid. For longer, and the screen stood still: it
	// doesn't, and what the frames before had too much is given back.
	for (int more = 0; more < 2; more++) {
		int rest = (int)(1e8 / P) + (more ? 1 : -1);
		start(.4), even(second / 4, .4);
		slot_at += (uint64_t)P * (unsigned)rest;
		assert(is(later(.2), 0) && is(even(1, .4), more ? spare : .6));
	}
	// The first frame after a rest leaves late by nature. The next one is judged by itself: past half its period it waits for the
	// next slot.
	start(spare), slot_at += (uint64_t)P * 100;
	assert(is(later(.1), 0) && is(later(.7), .3));
	// The room that is given back is what the frames since the last time had: they come earlier now, by more than was left.
	start(.45), even(second + 2, .45);
	assert(is(even(1, .45), spare));
	even(second + 2, .85);
	assert(is(even(1, .85), spare));
}

// ---- any stream at any clock: no frame waits longer than a period, publishes stay in order, no more frames
// leave than the display has refreshes
static uint64_t bits = 88172645463325252ull;
static double any(void) { bits ^= bits << 13, bits ^= bits >> 7, bits ^= bits << 17; return (double)(bits >> 11) / 9007199254740992.0; }
static void anything(void) {
	const double rates[] = { 48, 60, 75, 90, 120, 144 };
	for (int turn = 0; turn < 8000; turn++) {
		struct simfb_pace pace = { 0 };
		uint64_t period = (uint64_t)(1e9 / rates[turn % 6]), slot = 0, first = 0, last = 0, newest = 0;
		uint64_t t = turn % 5 == 0 ? 1 + (uint64_t)(any() * 1000) : turn % 5 == 1 ? 4000000000000000000ull : (uint64_t)(any() * 1e15);
		const double rate = .3 + 2.5 * any();
		bool armed = false, changes = turn % 7 == 3;
		unsigned frames = 0;
		for (int i = 0; i < 600; i++) {
			double gaps[] = { 1 / rate, 2 * any() / rate, i % 2 ? .02 : .98, any() < .02 ? 300 * any() : 1, (i & 63) < 40 ? .01 : 3,
				1 + .5 * (any() - .5), any() < .5 ? .26 : .74, .97 };
			t += (uint64_t)(gaps[turn / 7 % 8] * (double)period) + 1 + (turn % 11 == 4 && i == 200 ? 10000000000000ull : 0);
			if (changes && i == 300) period = period * 3 / 2;
			if (armed && slot <= t) {
				simfb_pace_published(&pace, newest, period);
				assert(slot >= last);
				if (!frames++) first = slot;
				last = slot, armed = false;
			}
			newest = t;
			if (armed) continue;
			slot = simfb_pace_slot(&pace, t, period), armed = true;
			assert(slot >= t && slot - t <= period);
		}
		assert(changes || (double)(last - first) / (double)period > frames - 2.6);
	}
}

int main(void) {
	anything();
	against_before();
	for (int i = 0; i < 4; i++) {
		double hz = (const double[]) { 60, 75, 90, 120 }[i];
		promises(hz), slow_frames(hz), after_a_pause(hz), numbers(hz);
	}
	puts("ok");
	return 0;
}
