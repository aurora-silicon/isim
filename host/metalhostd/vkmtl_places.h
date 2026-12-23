// x86Sim: how many of the apps' pipelines metalhostd has made on worker threads at once (metalhostd.m, pipeline_on_worker).
// Each holds its thread until its compiler is done, and a process has only so many: 64 on a translated phone (Darling's
// workq_kernreturn.c). When they are all taken, whoever asks for another one blocks. That can be the thread that reads
// mtlvk's answers (vkmtl.m, vk_reader), and then no pipeline ends any more and nothing draws. So a pipeline takes one of
// VKMTL_PLACES first. Without a free one its request stays on its connection's own queue, as every request was before:
// one after the other there, and at most one thread for each app.
//
// The message itself holds the place (metalhostd.m, hold_place): MTLSimImplementation keeps it until its worker has sent the
// answer, and lets go of it wherever a request ends sooner. So no way out can forget to give the place back.
// Plain C so that it builds and is tested on Linux: tests/metal/native/test_metalhostd_pipelines.py.
#ifndef VKMTL_PLACES_H
#define VKMTL_PLACES_H

#include <stdatomic.h>
#include <stdint.h>
#include <string.h>

enum { VKMTL_PLACES = 16 };
// The operations that take a place: a compute and a render pipeline (docs/protocols/METAL.md)
enum { VKMTL_OP_COMPUTE_PIPELINE = 11, VKMTL_OP_RENDER_PIPELINE = 14 };
// told: one was missing since all were last free, and the log says so
typedef struct { _Atomic int taken, told; } vkmtl_places;

// The operation of a serialized command, its first u32; 0 without one (no operation has that number)
static inline uint32_t vkmtl_operation(const void* command, uint64_t size) {
	uint32_t op = 0;
	if (command && size >= sizeof op) memcpy(&op, command, sizeof op);
	return op;
}
static inline int vkmtl_makes_pipeline(uint32_t op) { return op == VKMTL_OP_COMPUTE_PIPELINE || op == VKMTL_OP_RENDER_PIPELINE; }

// Takes a place: 1, or 0 when none is free, or -1 when that is so for the first time since all were free.
static inline int vkmtl_place_take(vkmtl_places* p) {
	int n = atomic_load(&p->taken);
	while (n < VKMTL_PLACES)
		if (atomic_compare_exchange_weak(&p->taken, &n, n + 1)) return 1;
	return atomic_exchange(&p->told, 1) ? 0 : -1;
}
static inline void vkmtl_place_give(vkmtl_places* p) {
	if (atomic_fetch_sub(&p->taken, 1) == 1) atomic_store(&p->told, 0);
}

#endif
