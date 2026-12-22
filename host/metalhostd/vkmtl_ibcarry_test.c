// x86Sim: tests of vkmtl_ibcarry.h (an app's imageblock size, carried from simshim to metalhostd), on Linux:
//   cc -O1 -Wall -o vkmtl_ibcarry_test vkmtl_ibcarry_test.c && ./vkmtl_ibcarry_test
#include <stdio.h>
#include "vkmtl_ibcarry.h"

static int failures;
#define CHECK(c) do { if (!(c)) { printf("FAIL %s:%d: %s\n", __FILE__, __LINE__, #c); failures++; } } while (0)

// what metalhostd makes of the command simshim sends for setImageblockWidth:w height:h
static void round_trip(uint64_t w, uint64_t h, uint32_t want_w, uint32_t want_h)
{
	uint32_t gw = 0, gh = 0;
	CHECK(vkmtl_ib_decode(VKMTL_IB_INDEX, vkmtl_ib_encode(w, h), &gw, &gh));
	CHECK(gw == want_w && gh == want_h);
}

// what metalhostd makes of an app's own setThreadgroupMemoryLength:length atIndex:index, as simshim sends it
static int app_call_is_size(uint64_t index, uint64_t length)
{
	uint32_t w, h;
	return vkmtl_ib_decode(index, vkmtl_ib_app_length(index, length), &w, &h);
}

int main(void)
{
	// sizes apps set, the 1 by 1 Metal gives an encoder that never sets one, and the largest Metal takes
	round_trip(16, 32, 16, 32);
	round_trip(32, 32, 32, 32);
	round_trip(1, 1, 1, 1);
	round_trip(1024, 1, 1024, 1);
	round_trip(0, 0, 0, 0);
	// a side past 24 bits arrives clamped, a size mtlvk refuses by name, never a smaller valid one
	round_trip(1ull << 40, 8, 0xffffff, 8);
	round_trip(8, ~0ull, 8, 0xffffff);
	// the carrier is index 31 with the tag; nothing else is a size
	uint32_t w, h;
	CHECK(!vkmtl_ib_decode(30, vkmtl_ib_encode(16, 16), &w, &h));
	CHECK(!vkmtl_ib_decode(VKMTL_IB_INDEX, 16 << 24 | 16, &w, &h));
	CHECK(!vkmtl_ib_decode(VKMTL_IB_INDEX, 0, &w, &h));
	// an app's own call at index 31 is never a size, even one whose length carries the tag
	CHECK(!app_call_is_size(VKMTL_IB_INDEX, 4096));
	CHECK(!app_call_is_size(VKMTL_IB_INDEX, vkmtl_ib_encode(16, 32)));
	CHECK(vkmtl_ib_app_length(VKMTL_IB_INDEX, vkmtl_ib_encode(16, 32)) == (16ull << 24 | 32));
	// and an app's call at any other index goes through unchanged
	CHECK(vkmtl_ib_app_length(0, 32768) == 32768);
	CHECK(vkmtl_ib_app_length(30, vkmtl_ib_encode(16, 32)) == vkmtl_ib_encode(16, 32));
	if (failures)
		return 1;
	printf("vkmtl_ibcarry: all checks passed\n");
	return 0;
}
