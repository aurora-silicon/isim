// x86Sim: work a serial queue would do piece by piece, done side by side; what each piece has to say when it is done is
// still said one at a time and in the order the pieces came.
//
// The pieces come one at a time, from the serial queue. Up to `limit` threads do them, each the next one that nobody does
// yet, until none is left. A piece that is done leaves its answer; `says` gets the answers in the pieces' order, and hands
// them back to the serial queue. No thread ever waits for another piece: with only one thread to be had, all pieces are
// done and answered one after the other.
// Tests: simshim_lane_test.c.
#ifndef SIMSHIM_LANE_H
#define SIMSHIM_LANE_H
#include <pthread.h>
#include <stdbool.h>
#include <stddef.h>

typedef struct shim_piece {
	struct shim_piece* after;  // the one that came next
	bool taken, done;          // someone does it; it is done
} shim_piece;

typedef struct shim_lane {
	void (*thread)(struct shim_lane* l);  // has a thread call shim_lane_work
	void (*does)(shim_piece* p);          // does the work
	void (*says)(shim_piece* p);          // passes on the answer. Under the lock: it must not call the app. The piece is its own
	unsigned limit;                       // the most threads
	pthread_mutex_t lock;                 // of what follows
	shim_piece *first, *last;             // the pieces whose answers are not passed on, in the order they came
	shim_piece* next;                     // none before it is without a thread, if there is one without
	unsigned threads;
} shim_lane;

static inline void shim_lane_add(shim_lane* l, shim_piece* p, bool taken)
{
	p->after = NULL;
	p->taken = taken;
	p->done = false;
	*(l->first ? &l->last->after : &l->first) = p;
	l->last = p;
	if (!l->next)
		l->next = p;
}
static inline void shim_lane_done(shim_lane* l, shim_piece* p)
{
	pthread_mutex_lock(&l->lock);
	p->done = true;
	while ((p = l->first) && p->done) {
		l->first = p->after;
		if (l->next == p)
			l->next = p->after;
		l->says(p);
	}
	pthread_mutex_unlock(&l->lock);
}

// On the serial queue: the next piece, for one of the threads.
static inline void shim_lane_beside(shim_lane* l, shim_piece* p)
{
	pthread_mutex_lock(&l->lock);
	shim_lane_add(l, p, false);
	bool more = l->threads < l->limit;
	l->threads += more;
	pthread_mutex_unlock(&l->lock);
	if (more)
		l->thread(l);
}
// On the serial queue: the next piece, done here and before the next one comes. Its answer has its place among the others.
static inline void shim_lane_in_place(shim_lane* l, shim_piece* p)
{
	pthread_mutex_lock(&l->lock);
	shim_lane_add(l, p, true);
	pthread_mutex_unlock(&l->lock);
	l->does(p);
	shim_lane_done(l, p);
}
// What each thread does.
static inline void shim_lane_work(shim_lane* l)
{
	for (;;) {
		pthread_mutex_lock(&l->lock);
		shim_piece* p = l->next;
		while (p && p->taken)
			p = p->after;
		l->next = p ? p->after : NULL;
		if (p)
			p->taken = true;
		else
			l->threads--;
		pthread_mutex_unlock(&l->lock);
		if (!p)
			return;
		l->does(p);
		shim_lane_done(l, p);
	}
}
#endif
