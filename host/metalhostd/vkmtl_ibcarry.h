// x86Sim: a compute encoder's imageblock size (setImageblockWidth:height:), carried from an app (simshim) to metalhostd.
// The simulator's command stream between them is the runtime's own serializer format, fixed in the runtime: its compute
// encoder drops setImageblockWidth:height: (it encodes nothing) and the host's decoder has no command for it, so a
// dedicated command cannot be added. The size travels instead as the one compute command the stream carries in order
// with the dispatches with a 64-bit integer, setThreadgroupMemoryLength:atIndex:, at an index past the 31 threadgroup
// memory indices Metal takes (0 to 30), with a tagged length:
//   index  VKMTL_IB_INDEX (31)
//   length bits 63..48: VKMTL_IB_TAG ("IB"), bits 47..24: width, bits 23..0: height (each side clamped to 24 bits)
// metalhostd consumes such a command as setImageblockWidth:height: and never forwards it to mtlvk. An app's own call at
// index 31 has the tag cleared by simshim (vkmtl_ib_app_length), so it is never taken for a size: metalhostd forwards it
// as a threadgroup memory length at index 31, which mtlvk refuses by name, as Metal's validation refuses the index.
// Tests: vkmtl_ibcarry_test.c (cc -O1 -Wall -o vkmtl_ibcarry_test vkmtl_ibcarry_test.c && ./vkmtl_ibcarry_test).
#ifndef VKMTL_IBCARRY_H
#define VKMTL_IBCARRY_H
#include <stdint.h>

#define VKMTL_IB_INDEX 31u
#define VKMTL_IB_TAG 0x4942ull
#define VKMTL_IB_SIDE_MAX 0xffffffull

// The tagged length that carries a width by height imageblock.
static inline uint64_t vkmtl_ib_encode(uint64_t width, uint64_t height)
{
	if (width > VKMTL_IB_SIDE_MAX)
		width = VKMTL_IB_SIDE_MAX;
	if (height > VKMTL_IB_SIDE_MAX)
		height = VKMTL_IB_SIDE_MAX;
	return VKMTL_IB_TAG << 48 | width << 24 | height;
}

// Whether setThreadgroupMemoryLength:length atIndex:index carries an imageblock size, and if so which.
static inline int vkmtl_ib_decode(uint64_t index, uint64_t length, uint32_t* width, uint32_t* height)
{
	if (index != VKMTL_IB_INDEX || length >> 48 != VKMTL_IB_TAG)
		return 0;
	*width = (uint32_t) (length >> 24 & VKMTL_IB_SIDE_MAX);
	*height = (uint32_t) (length & VKMTL_IB_SIDE_MAX);
	return 1;
}

// The length simshim sends for an app's own setThreadgroupMemoryLength:length atIndex:index: unchanged, but at
// VKMTL_IB_INDEX with the tag cleared, so metalhostd never takes it for an imageblock size.
static inline uint64_t vkmtl_ib_app_length(uint64_t index, uint64_t length)
{
	return index == VKMTL_IB_INDEX && length >> 48 == VKMTL_IB_TAG ? length & ((1ull << 48) - 1) : length;
}
#endif
