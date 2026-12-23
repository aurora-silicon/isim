// vkmtl_failtime.h: an app finds the record of its own failed command buffer and no other's, at the clock rate of an x86 host
// and at that of a Mac. Prints what fails; exit 1.
#include "vkmtl_failtime.h"
#include <stdio.h>

static int bad;
#define CHECK(what) ((what) ? (void) 0 : (void) (bad++, printf("FAILED %s:%d, %u/%u: %s\n", __func__, __LINE__, numer, denom, #what)))

// What the app has: the seconds that metalhostd answered, as mach ticks in whole numbers. Worked out here without the
// header, in integers: ns * denom / numer.
static uint64_t heard(double seconds, uint32_t numer, uint32_t denom)
{
	return (uint64_t) ((unsigned __int128) (seconds * 1e9) * denom / numer);
}

static void known_values(void)
{
	uint32_t numer = 125, denom = 3;  // a Mac: 24,000,000 ticks a second
	double rate = vkmtl_failtime_rate(numer, denom);
	CHECK(rate > 23999999.999 && rate < 24000000.001);
	CHECK(vkmtl_failtime_same(vkmtl_failtime_ticks(1.0, rate), 24000000));
	CHECK(vkmtl_failtime_same(vkmtl_failtime_ticks(86400.5, rate), 2073612000000));
	numer = denom = 1;
	rate = vkmtl_failtime_rate(numer, denom);
	CHECK(rate == 1e9);
	CHECK(vkmtl_failtime_same(vkmtl_failtime_ticks(86400.5, rate), 86400500000000));
}

static void its_own_and_no_other(uint32_t numer, uint32_t denom)
{
	double rate = vkmtl_failtime_rate(numer, denom);
	for (double up = 3; up < 3e7; up *= 7.3) {  // seconds since the host started, to about a year
		vkmtl_failtimes f = {0};
		uint64_t record[VKMTL_FAILTIME_KEPT][2], app[VKMTL_FAILTIME_KEPT][2];
		for (int i = 0; i < VKMTL_FAILTIME_KEPT; i++) {
			// three pairs with the same times, then two 1 us after the one before
			double start = up + (i < 6 ? i / 2 * 0.001 : i * 1e-6), end = start;
			end = vkmtl_failtime_apart(&f, rate, start, end);
			CHECK(end >= start && end < start + 1e-5);
			record[i][0] = vkmtl_failtime_ticks(start, rate); record[i][1] = vkmtl_failtime_ticks(end, rate);
			app[i][0] = heard(start, numer, denom); app[i][1] = heard(end, numer, denom);
		}
		for (int a = 0; a < VKMTL_FAILTIME_KEPT; a++)
			for (int r = 0; r < VKMTL_FAILTIME_KEPT; r++) {
				bool found = vkmtl_failtime_same(record[r][0], app[a][0]) && vkmtl_failtime_same(record[r][1], app[a][1]);
				CHECK(found == (a == r));
			}
		// the fault this is here for: a record in ns is found on an x86 host and on no Mac
		CHECK(vkmtl_failtime_same((uint64_t) (up * 1e9), heard(up, numer, denom)) == (numer == denom));
	}
}

int main(void)
{
	known_values();
	its_own_and_no_other(1, 1);
	its_own_and_no_other(125, 3);
	printf("vkmtl_failtime_test: %s\n", bad ? "FAIL" : "PASS");
	return bad != 0;
}
