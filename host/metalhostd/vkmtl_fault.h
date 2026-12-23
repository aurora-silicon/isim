// x86Sim: which encoder of a failed command buffer is at fault, worked out by both sides (vkmtl_proto.h, VKMTL_CARRY_FAILURES).
//
// metalhostd (vkmtl.m): Apple's deserializer raises for a draw or a dispatch without a pipeline state. Its decoder catches
// that, ends its encoder and throws the same exception on, and so does its caller. Three throws were logged for one draw, and
// only at the first is the encoder still open. The replay ends there, so metalhostd never hears of the encoders after it, and
// its count of them is not the command buffer's.
//
// libsimshim (simshim_carry.m): Metal lists the encoders of the command buffer as each ends. The record's number is a place in
// that list where both sides count the same encoders, or where metalhostd says that it does not know how many there are.
//
// Test: vkmtl_fault_test.c.
#ifndef VKMTL_FAULT_H
#define VKMTL_FAULT_H
#include <stdbool.h>
#include <stdint.h>

#define VKMTL_FAULT_NONE 0xffffffffu  // no encoder, or not known: VKMTL_CARRY_NO_ENCODER

// The exception raised last during a replay, and the encoder that was open when it was
typedef struct {
	const void* raised;  // only compared
	uint32_t in;
} vkmtl_fault_note;

// a replay begins, or an exception was caught and the replay goes on
static inline void vkmtl_fault_forget(vkmtl_fault_note* n) { *n = (vkmtl_fault_note){ 0, VKMTL_FAULT_NONE }; }

// `exception` is thrown while `open` takes commands. Thrown on once its encoder has ended, it keeps what is noted.
static inline void vkmtl_fault_raised(vkmtl_fault_note* n, const void* exception, uint32_t open)
{
	if (open == VKMTL_FAULT_NONE && n->raised == exception) return;
	*n = (vkmtl_fault_note){ exception, open };
}

// the encoder at fault for the exception that ended the replay
static inline uint32_t vkmtl_fault_caught(const vkmtl_fault_note* n, const void* exception)
{
	return n->raised == exception ? n->in : VKMTL_FAULT_NONE;
}

// how many encoders the record names; 0: not known, as an exception cut the replay
static inline uint32_t vkmtl_fault_count(uint32_t begun, bool cut) { return cut ? 0 : begun; }

// The place in Metal's list of `listed` encoders of a record's `encoder` of `encoders`. Where the two sides count different
// ones the number names another encoder: none.
static inline uint32_t vkmtl_fault_pick(uint32_t encoder, uint32_t encoders, uint32_t listed)
{
	return encoder < listed && (!encoders || encoders == listed) ? encoder : VKMTL_FAULT_NONE;
}
#endif
