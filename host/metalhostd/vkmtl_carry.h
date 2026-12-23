// x86Sim: metalhostd's side of the carriers' handshake (vkmtl_proto.h "x86Sim serializer carriers"): which buffers asked and
// whose they are, what they are answered, and what is read from them and written to them later.
//
// Such a buffer is the app's memory. What the app wrote there is read once (vkmtl_copy.h), and what was decided is kept here
// and never read back. It was read back: an app that wrote its header anew had metalhostd forget that the buffer had asked, so
// the buffer stayed in the table when it was freed, and the next failed command buffer of any app went through it.
//
// A buffer keeps its contents and its length as long as it lives, and vkmtl_carry_drop comes before they go.
// Test: vkmtl_carry_test.c.
#ifndef VKMTL_CARRY_H
#define VKMTL_CARRY_H
#include <pthread.h>
#include <stdbool.h>
#include <stdint.h>
#include "vkmtl_client.h"
#include "vkmtl_copy.h"
#include "vkmtl_proto.h"

typedef struct {
	const void* of;        // the buffer, only compared; NULL: this id is free
	char* at;              // its contents
	uint64_t length;
	vkmtl_client* client;  // whose it is, NULL: not known
	uint32_t told;         // how many failures it was told
} vkmtl_carry_buffer;
typedef struct {
	pthread_mutex_t lock;
	uint64_t failures;     // how many there were
	vkmtl_carry_buffer by_id[VKMTL_CARRY_IDS];  // [0] stays free: the id 0 is none
} vkmtl_carry_table;

// what there is to answer beside the carriers metalhostd decodes on its own
typedef struct {
	bool queueBarrier, renderBarrier;
	uint32_t offers;
	uint64_t workingSet, maxBuffer;  // 0: not known
} vkmtl_carry_gpu;

_Static_assert(sizeof(vkmtl_carry_failure) == 512, "vkmtl_carry_failure is 512 bytes");
_Static_assert(VKMTL_CARRY_SAMPLER_AT + VKMTL_CARRY_SAMPLERS * sizeof(vkmtl_carry_sampler) <= VKMTL_CARRY_FAILURE_AT &&
	VKMTL_CARRY_FAILURE_AT + VKMTL_CARRY_FAILURE_SLOTS * sizeof(vkmtl_carry_failure) <= VKMTL_CARRY_BUFFER_LENGTH, "the handshake's buffer holds both");

// The id of the buffer `of` from now on, 0 where all are taken. With the lock held.
static inline uint32_t vkmtl_carry_hold(vkmtl_carry_table* t, const void* of, void* at, uint64_t length, vkmtl_client* client)
{
	for (uint32_t i = 1; i < VKMTL_CARRY_IDS; i++) {
		if (t->by_id[i].of) continue;
		t->by_id[i] = (vkmtl_carry_buffer){ .of = of, .at = (char*)at, .length = length, .client = vkmtl_client_retain(client) };
		return i;
	}
	return 0;
}

// The app asks for the address of its buffer `of`. If its contents begin with the carriers' header (answered 0), it is
// answered, once in the buffer's life: `*asked` is the buffer's own, false at first, and true from then on.
// What it is told that is carried, 0: it did not ask now, or nothing is.
static inline uint32_t vkmtl_carry_answer(vkmtl_carry_table* t, const void* of, void* contents, uint64_t length, vkmtl_client* client,
	const vkmtl_carry_gpu* gpu, bool* asked)
{
	vkmtl_carry_header h;
	if (!contents || length < sizeof h) return 0;
	vkmtl_copy_in(&h, contents, sizeof h);
	if (memcmp(h.magic, VKMTL_CARRY_MAGIC, sizeof h.magic) != 0 || h.answered) return 0;
	pthread_mutex_lock(&t->lock);
	if (*asked) {
		pthread_mutex_unlock(&t->lock);
		return 0;
	}
	uint32_t carried = 0, id = 0;
	if (h.version == VKMTL_CARRY_VERSION) {
		carried = VKMTL_CARRY_DISPATCH_TYPE | VKMTL_CARRY_STRIDE | VKMTL_CARRY_AMPLIFY | VKMTL_CARRY_PARALLEL | VKMTL_CARRY_OFFERS;
		if (gpu->queueBarrier) carried |= VKMTL_CARRY_QUEUE_BARRIER;
		if (gpu->renderBarrier) carried |= VKMTL_CARRY_RENDER_BARRIER;
		if (gpu->workingSet) carried |= VKMTL_CARRY_WORKING_SET;
		if (gpu->maxBuffer) carried |= VKMTL_CARRY_MAX_BUFFER;
		if (length >= VKMTL_CARRY_FAILURE_AT) id = vkmtl_carry_hold(t, of, contents, length, client);
		if (id) carried |= VKMTL_CARRY_SAMPLER;
		if (id && length >= VKMTL_CARRY_BUFFER_LENGTH) carried |= VKMTL_CARRY_FAILURES;
	}
	*asked = carried != 0;
	pthread_mutex_unlock(&t->lock);
	vkmtl_carry_header* to = (vkmtl_carry_header*)contents;
	to->carried = carried;
	to->id = id;
	if (gpu->workingSet && carried) to->workingSet = gpu->workingSet;
	if (gpu->maxBuffer && carried) to->maxBuffer = gpu->maxBuffer;
	if (carried) to->offers = gpu->offers;
	__atomic_store_n(&to->answered, 1, __ATOMIC_RELEASE);
	return carried;
}

// The buffer `of` goes.
static inline void vkmtl_carry_drop(vkmtl_carry_table* t, const void* of)
{
	pthread_mutex_lock(&t->lock);
	for (uint32_t i = 1; i < VKMTL_CARRY_IDS; i++) {
		if (t->by_id[i].of != of) continue;
		vkmtl_client_release(t->by_id[i].client);
		t->by_id[i] = (vkmtl_carry_buffer){ 0 };
	}
	pthread_mutex_unlock(&t->lock);
}

// Takes the sampler in slot `slot` of buffer `id` to *s, which frees the slot. False where there is none.
static inline bool vkmtl_carry_take_sampler(vkmtl_carry_table* t, uint32_t id, uint32_t slot, vkmtl_carry_sampler* s)
{
	bool ok = false;
	pthread_mutex_lock(&t->lock);
	if (id < VKMTL_CARRY_IDS && t->by_id[id].of && slot < VKMTL_CARRY_SAMPLERS) {
		vkmtl_carry_sampler* from = (vkmtl_carry_sampler*)(t->by_id[id].at + VKMTL_CARRY_SAMPLER_AT) + slot;
		if ((ok = __atomic_load_n(&from->filled, __ATOMIC_ACQUIRE) > VKMTL_CARRY_SAMPLER_CLAIMED)) {
			vkmtl_copy_in(s, from, sizeof *s);
			__atomic_store_n(&from->filled, 0, __ATOMIC_RELEASE);
		}
	}
	pthread_mutex_unlock(&t->lock);
	return ok;
}

// Tells `client`'s app of a failure and no other app. In how many buffers; *asked: how many there are of all apps.
static inline uint32_t vkmtl_carry_tell(vkmtl_carry_table* t, vkmtl_client* client, const vkmtl_carry_failure* f, uint32_t* asked)
{
	uint32_t n = 0;
	*asked = 0;
	pthread_mutex_lock(&t->lock);
	const uint64_t seq = ++t->failures;
	for (uint32_t i = 1; i < VKMTL_CARRY_IDS; i++) {
		vkmtl_carry_buffer* b = &t->by_id[i];
		if (!b->of) continue;
		++*asked;
		if (!vkmtl_client_same(b->client, client) || b->length < VKMTL_CARRY_BUFFER_LENGTH) continue;
		vkmtl_carry_failure* to = (vkmtl_carry_failure*)(b->at + VKMTL_CARRY_FAILURE_AT) + b->told++ % VKMTL_CARRY_FAILURE_SLOTS;
		// a record in the making reads as none: its number is 0 first, and there last
		__atomic_store_n(&to->seq, 0, __ATOMIC_SEQ_CST);
		__atomic_thread_fence(__ATOMIC_SEQ_CST);
		memcpy(&to->start, &f->start, sizeof *f - offsetof(vkmtl_carry_failure, start));
		__atomic_store_n(&to->seq, seq, __ATOMIC_RELEASE);
		n++;
	}
	pthread_mutex_unlock(&t->lock);
	return n;
}
#endif
