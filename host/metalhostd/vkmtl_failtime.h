// x86Sim: the times by which an app finds the record of its failed command buffer (vkmtl_proto.h, VKMTL_CARRY_FAILURES).
//
// metalhostd knows a command buffer's GPU times in seconds. Apple's client in the app hears those and makes whole mach ticks
// of them, which is all that the app's side has to compare. A tick is 1 ns on an x86 host and 125/3 ns on arm64 (24 MHz), so
// a record in ns was found on no Mac. Records hold ticks, worked out the way the client does.
//
// Both sides include this: metalhostd (vkmtl.m) and libsimshim (simshim_carry.m). Test: vkmtl_failtime_test.c, at both rates.
#ifndef VKMTL_FAILTIME_H
#define VKMTL_FAILTIME_H
#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>
#include <string.h>

// ticks in a second, from mach_timebase_info's two numbers; as a double, for the client rounds as this does
static inline double vkmtl_failtime_rate(uint32_t numer, uint32_t denom) { return (double)denom / (double)numer * 1e9; }
static inline uint64_t vkmtl_failtime_ticks(double seconds, double rate) { return (uint64_t)(seconds * rate); }

// the same time on both sides: one may have rounded once more
static inline bool vkmtl_failtime_same(uint64_t a, uint64_t b) { return a == b || a + 1 == b || b + 1 == a; }

// The last failed command buffers. Two with the same times would be told the same, so the later one's end moves.
enum { VKMTL_FAILTIME_KEPT = 8, VKMTL_FAILTIME_APART = 4 };  // as many as there are records; ticks
typedef struct {
	uint64_t kept[VKMTL_FAILTIME_KEPT][2];
	unsigned next;
} vkmtl_failtimes;
static inline bool vkmtl_failtime_near(uint64_t a, uint64_t b) { return (a > b ? a - b : b - a) < VKMTL_FAILTIME_APART; }

// the end, in seconds, to give the one that ran from `start` to `end`; it is kept
static inline double vkmtl_failtime_apart(vkmtl_failtimes* f, double rate, double start, double end)
{
	uint64_t s = vkmtl_failtime_ticks(start, rate), e = vkmtl_failtime_ticks(end, rate);
	for (unsigned i = 0; i < VKMTL_FAILTIME_KEPT; i++) {
		if (!vkmtl_failtime_near(s, f->kept[i][0]) || !vkmtl_failtime_near(e, f->kept[i][1])) continue;
		end += 2 * VKMTL_FAILTIME_APART / rate;
		e = vkmtl_failtime_ticks(end, rate);
		i = (unsigned)-1;  // again, against all
	}
	f->kept[f->next][0] = s;
	f->kept[f->next][1] = e;
	f->next = (f->next + 1) % VKMTL_FAILTIME_KEPT;
	return end;
}

// How a record begins (vkmtl_carry_failure). `seq` counts up with each failure; it is 0 where there is no record, and while
// metalhostd writes one.
typedef struct { uint64_t seq, start, end; } vkmtl_failtime_record;

// The record of the command buffer that ran from `start` to `end`, among `n` of `size` bytes each at `all`: copied to `to`, or
// false. Times are kept apart for the last VKMTL_FAILTIME_KEPT failures of all apps, and an app's records are the last ones of
// its own. So an old one may have the same times: the newest is this command buffer's, as it failed last.
static inline bool vkmtl_failtime_find(const void* all, unsigned n, size_t size, uint64_t start, uint64_t end, void* to)
{
	for (unsigned tries = 0; tries < 2 * n; tries++) {  // again where metalhostd has written over the one that was found
		const vkmtl_failtime_record* found = NULL;
		uint64_t seq = 0;
		for (unsigned i = 0; i < n; i++) {
			const vkmtl_failtime_record* r = (const vkmtl_failtime_record*) ((const char*) all + i * size);
			uint64_t of = __atomic_load_n(&r->seq, __ATOMIC_ACQUIRE);
			if (of <= seq || !vkmtl_failtime_same(__atomic_load_n(&r->start, __ATOMIC_RELAXED), start) ||
				!vkmtl_failtime_same(__atomic_load_n(&r->end, __ATOMIC_RELAXED), end)) continue;
			found = r;
			seq = of;
		}
		if (!found) return false;
		memcpy(to, found, size);
		__atomic_thread_fence(__ATOMIC_SEQ_CST);
		if (__atomic_load_n(&found->seq, __ATOMIC_SEQ_CST) == seq) return true;
	}
	return false;
}
#endif
