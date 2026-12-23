// x86Sim: the GPU work in flight on each IOSurface, for iosurfaced's Lock.
//
// On a Mac, IOSurfaceLock without kIOSurfaceLockAvoidSync waits until the GPU work already submitted against the surface is
// done, however long that takes, so a CPU reader sees what the GPU wrote. Here the work is counted in a table that three
// programs map: metalhostd counts every committed command buffer once for each surface it uses, backboardd's simfb the
// command buffers it commits itself, before metalhostd has them; iosurfaced answers a Lock once those from before it are done.
//
// Work at the GPU is done some day, whatever the reader does, so a Lock waits for it to the end. A committed command buffer
// need not get there: one enqueued before it is not committed yet, or it waits for an event, and the thread that would do
// that may be the one in the Lock. So metalhostd counts it as "before" the GPU until nothing but the GPU is in its way
// (vkmtl_runs.h), and a Lock waits for those SURF_WORK_BEFORE_S at most. simfb's are all "before": they hold the Lock until
// metalhostd has the command buffer and counts it itself.
//
// Of both only the work from before the Lock: a program that always has the next command buffer committed when one is done
// would never bring a plain count to 0, and the reader would wait for good, or a whole second each time. So each of the two
// has two sides and a turn of its own. Work is counted on the side the turn says and taken back from that same one; a Lock
// turns it over, so that newer work goes to the other side, and waits for the side it left. (To turn it over the other side
// must be empty: that is work from before the Lock as well.)
//
// A count that nobody will take back must not hold a reader for good. An app's work is counted by metalhostd, which lives on
// when the app is gone: it then drops what has not reached the GPU and takes those counts back (vkmtl_client.h). mtlvk
// answers every other command buffer it was sent, a failed one too. So a count stays only where metalhostd or backboardd
// itself ended. Each of the two holds a lock on a file while it lives, and the kernel lets go of it however the program
// ends: whoever gets that lock knows there is no such program, and clears its counts. Without a metalhostd there is no GPU
// work at all, so then backboardd's counts are cleared as well.
// Tests: tests/surf_work_test.c.
#ifndef SURF_WORK_H
#define SURF_WORK_H
#include <errno.h>
#include <fcntl.h>
#include <stdatomic.h>
#include <stdbool.h>
#include <stdint.h>
#include <stdio.h>
#include <string.h>
#include <sys/file.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>

// The table; the lock files: this and .0, .1. Another layout gets another number: programs of two builds then do not see each
// other's counts, where a Lock would else wait for good for what the other one counted in its own way.
#define SURF_WORK_PATH "/private/tmp/x86sim-iosurface-pending-2"
#define SURF_WORK_N 65536                                       // places; a surface's is its id % this (surf_work_new_id)
#define SURF_WORK_BEFORE_S 1.0                                  // a Lock's longest wait for work that is not at the GPU
enum { SURF_WORK_METALHOSTD, SURF_WORK_SIMFB, SURF_WORK_PROGRAMS };

typedef struct {
	_Atomic uint32_t before[SURF_WORK_PROGRAMS][2][SURF_WORK_N];
	_Atomic uint32_t gpu[2][SURF_WORK_N];  // metalhostd's
	_Atomic uint32_t turn[2][SURF_WORK_N];  // how often `before` and `gpu` were turned over (by iosurfaced); the lowest bit is the side
} surf_work;
_Static_assert(sizeof(surf_work) == 8 * 4 * SURF_WORK_N, "another layout: another number in SURF_WORK_PATH");

// The table, made where there is none. What is in it stays: the programs that count may be older than who maps it.
static inline surf_work* surf_work_map(const char* path)
{
	int fd = open(path, O_RDWR | O_CREAT | O_CLOEXEC, 0666);
	if (fd < 0)
		return NULL;
	fchmod(fd, 0666);
	struct stat st;
	void* m = MAP_FAILED;
	if (fstat(fd, &st) == 0 && (st.st_size >= (off_t) sizeof(surf_work) || ftruncate(fd, sizeof(surf_work)) == 0))
		m = mmap(NULL, sizeof(surf_work), PROT_READ | PROT_WRITE, MAP_SHARED, fd, 0);
	close(fd);
	return m == MAP_FAILED ? NULL : (surf_work*) m;
}

static inline int surf_work_lock_file(const char* path, int program)
{
	char name[1024];
	snprintf(name, sizeof(name), "%s.%d", path, program);
	int fd = open(name, O_RDWR | O_CREAT | O_CLOEXEC, 0666);
	if (fd >= 0)
		fchmod(fd, 0666);
	return fd;
}
static inline bool surf_work_flock(int fd, int how)
{
	int r;
	while ((r = flock(fd, how)) != 0 && errno == EINTR) {}
	return r == 0;
}

// The counts of a program that has ended, under its lock. metalhostd's end ends all GPU work.
static inline void surf_work_clear(surf_work* t, int program)
{
	_Atomic uint32_t* columns[] = { t->before[SURF_WORK_SIMFB][0], t->before[SURF_WORK_SIMFB][1],
		t->before[SURF_WORK_METALHOSTD][0], t->before[SURF_WORK_METALHOSTD][1], t->gpu[0], t->gpu[1] };
	for (int k = 0; k < (program == SURF_WORK_METALHOSTD ? 6 : 2); k++)
		for (uint32_t i = 0; i < SURF_WORK_N; i++)
			if (atomic_load_explicit(&columns[k][i], memory_order_relaxed))
				atomic_store(&columns[k][i], 0);
}

// For a program that counts, once, before its first count: holds its lock until the program ends. false: it must not count.
static inline bool surf_work_begin(surf_work* t, const char* path, int program)
{
	int fd = surf_work_lock_file(path, program);  // stays open
	if (fd < 0)
		return false;
	// nobody had it: what the last such program left is dead. Somebody has it: iosurfaced, which is clearing just that
	if (surf_work_flock(fd, LOCK_EX | LOCK_NB))
		surf_work_clear(t, program);
	if (surf_work_flock(fd, LOCK_SH))
		return true;
	close(fd);
	return false;
}
// One command buffer more that uses the surface, before the GPU. Returns where it is counted, for the calls below.
enum { SURF_WORK_SIDE = SURF_WORK_N, SURF_WORK_GPU = 2 * SURF_WORK_N };  // the bits above the surface's
static inline uint32_t surf_work_add(surf_work* t, int program, uint32_t surface)
{
	uint32_t i = surface % SURF_WORK_N, side = atomic_load(&t->turn[0][i]) & 1;
	atomic_fetch_add(&t->before[program][side][i], 1);
	return i | side * SURF_WORK_SIDE;
}
static inline bool surf_work_is(uint32_t added, uint32_t surface) { return added % SURF_WORK_N == surface % SURF_WORK_N; }
static inline void surf_work_done(surf_work* t, int program, uint32_t added)  // never below 0: it may have been cleared
{
	uint32_t i = added % SURF_WORK_N, side = (added & SURF_WORK_SIDE) != 0;
	_Atomic uint32_t* c = added & SURF_WORK_GPU ? &t->gpu[side][i] : &t->before[program][side][i];
	uint32_t v = atomic_load(c);
	while (v && !atomic_compare_exchange_weak(c, &v, v - 1)) {}
}
// metalhostd's, when only the GPU is in its way from now on (`gpu`), or no longer so. Counted in the new place first: a Lock
// never finds it in neither.
static inline uint32_t surf_work_move(surf_work* t, uint32_t added, bool gpu)
{
	uint32_t i = added % SURF_WORK_N;
	if (gpu == ((added & SURF_WORK_GPU) != 0))
		return added;
	// back from the GPU: to the side a Lock waits for, if one does, as the work may be from before it
	uint32_t side = (atomic_load(&t->turn[gpu][i]) & 1) ^ !gpu;
	atomic_fetch_add(gpu ? &t->gpu[side][i] : &t->before[SURF_WORK_METALHOSTD][side][i], 1);
	surf_work_done(t, SURF_WORK_METALHOSTD, added);
	return i | side * SURF_WORK_SIDE | (gpu ? SURF_WORK_GPU : 0);
}

// For iosurfaced: how many command buffers that use the surface are not done: on one side, before the GPU, and in all.
static inline uint32_t surf_work_side(surf_work* t, uint32_t surface, bool gpu, uint32_t side)
{
	uint32_t i = surface % SURF_WORK_N;
	return gpu ? atomic_load(&t->gpu[side][i])
		: atomic_load(&t->before[SURF_WORK_METALHOSTD][side][i]) + atomic_load(&t->before[SURF_WORK_SIMFB][side][i]);
}
static inline uint32_t surf_work_before(surf_work* t, uint32_t surface)
{
	return surf_work_side(t, surface, false, 0) + surf_work_side(t, surface, false, 1);
}
static inline uint32_t surf_work_left(surf_work* t, uint32_t surface)
{
	uint32_t before = surf_work_before(t, surface);  // first: what goes to the GPU meanwhile is counted there
	return before + surf_work_side(t, surface, true, 0) + surf_work_side(t, surface, true, 1);
}
// For iosurfaced: a Lock that finds work left asks until the work from before it is over. `w` is its own, all 0 at first.
typedef struct {
	bool begun, gpu;    // it has asked before; it waits for the GPU only
	uint32_t turn;      // that of what it waits for, when it began to
	uint32_t given_up;  // how much had not reached the GPU when its second was over
} surf_work_wait;
// What a Lock waits for when the turn was w->turn: how much of it is left, after turning it over if that was still to do
static inline uint32_t surf_work_older(surf_work* t, uint32_t surface, const surf_work_wait* w)
{
	_Atomic uint32_t* turn = &t->turn[w->gpu][surface % SURF_WORK_N];
	uint32_t turns = atomic_load(turn) - w->turn, side = w->turn & 1;
	if (turns >= 2)  // the second time needed the side it left empty
		return 0;
	uint32_t other = turns ? 0 : surf_work_side(t, surface, w->gpu, !side);
	if (!turns && !other)
		atomic_store(turn, w->turn + 1);
	return other + surf_work_side(t, surface, w->gpu, side);
}
static inline bool surf_work_over(surf_work* t, uint32_t surface, surf_work_wait* w, double waited_s)
{
	uint32_t i = surface % SURF_WORK_N;
	if (!w->begun) {
		w->begun = true;
		w->turn = atomic_load(&t->turn[0][i]);
	}
	if (!w->gpu) {
		uint32_t left = surf_work_older(t, surface, w);
		if (left && waited_s < SURF_WORK_BEFORE_S)
			return false;
		w->given_up = left;
		// (What was before the GPU and got there is counted there by now. What comes back from there after this has only a
		// program to wait for: the Lock leaves it.)
		w->gpu = true;
		w->turn = atomic_load(&t->turn[1][i]);
	}
	return surf_work_older(t, surface, w) == 0;
}
// For iosurfaced: the id of a new surface, the first from `next` on whose place no living surface has (`living`: how many each
// place has) and nothing is counted on: two surfaces in one place would wait for each other's work. With every place taken
// they share.
static inline uint32_t surf_work_new_id(surf_work* t, const uint32_t living[SURF_WORK_N], uint32_t next)
{
	for (uint32_t i = 0, id = next; i < SURF_WORK_N; i++, id++)
		if (id && !living[id % SURF_WORK_N] && !(t && surf_work_left(t, id)))
			return id;
	return next ? next : 1;
}
// For iosurfaced, with a lock file of its own for each program: clears the counts of those that have ended. Says which (bits).
static inline unsigned surf_work_sweep(surf_work* t, const int lock[SURF_WORK_PROGRAMS])
{
	unsigned ended = 0;
	for (int p = 0; p < SURF_WORK_PROGRAMS; p++) {
		if (lock[p] < 0 || !surf_work_flock(lock[p], LOCK_EX | LOCK_NB))
			continue;
		surf_work_clear(t, p);
		surf_work_flock(lock[p], LOCK_UN);
		ended |= 1u << p;
	}
	return ended;
}
#endif
