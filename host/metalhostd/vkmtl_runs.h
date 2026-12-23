// x86Sim: which of the command buffers mtlvk has will be done with no more help from any program (vkmtl.m).
//
// A CPU reader's Lock waits for those to the end, and for the others a second at most (host/iosurfaced/surf_work.h). In a
// command buffer's way, besides the GPU's work, are the events it waits for and the command buffers sent before it to its
// queue. An event gets its value from a program (setSignaledValue:) or from a command buffer. One from a command buffer that
// runs by itself is as good as there: the GPU may take seconds until it signals, and what waits for it is done after that.
//
// Every signal passes through metalhostd, so it knows without asking mtlvk: the command buffers are gone through in the
// order they were sent, each as far as it gets, again and again until none gets further. If one fails, some of its signals
// never come, and what counted on them is not on its way any more: so all of it is worked out anew each time. Which of them
// had come only mtlvk knows (all those before a wait that gave up, none of one it refused): the caller asks it for the
// events' values, and says them with runs_set before runs_done. A value taken for higher than it is would be the worse
// mistake: a Lock would wait to the end for what does not run.
// Not thread-safe: the caller has a lock. Test: vkmtl_runs_test.c.
#ifndef VKMTL_RUNS_H
#define VKMTL_RUNS_H
#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

typedef struct { uint64_t is, will; } runs_event;       // its value now, and the one it gets without help
typedef struct { bool stuck; } runs_queue;              // while it is worked out: one of its command buffers gets no further
typedef struct { runs_event* event; uint64_t value; bool signal; } runs_point;  // a signal, or else a wait
typedef struct runs_cb {
	struct runs_cb *prev, *next;
	runs_queue* queue;
	runs_point* points;   // in the command buffer's order
	uint32_t n, waits;   // points, and how many of them are waits
	uint32_t at;         // the point it gets to
	bool runs;           // the answer
	bool sent;           // it is in the list
	void* of;            // the caller's
} runs_cb;
typedef struct {
	runs_cb *first, *last;  // sent and not done, in the order they were sent
	uint32_t waiting;      // how many of them have a wait
} runs_list;

static inline void runs_work_out(runs_list* l)
{
	for (runs_cb* c = l->first; c; c = c->next) {
		c->at = 0;
		for (uint32_t i = 0; i < c->n; i++)
			c->points[i].event->will = c->points[i].event->is;
	}
	for (bool further = true; further;) {
		further = false;
		for (runs_cb* c = l->first; c; c = c->next)
			c->queue->stuck = false;
		for (runs_cb* c = l->first; c; c = c->next) {
			while (!c->queue->stuck && c->at < c->n) {
				runs_point* p = &c->points[c->at];
				if (p->signal && p->event->will < p->value)
					p->event->will = p->value;
				if (p->event->will < p->value)
					c->queue->stuck = true;
				else {
					c->at++;
					further = true;
				}
			}
			c->runs = !c->queue->stuck;
		}
	}
}
// Each of these returns whether another command buffer's `runs` may have changed. (With no wait in the list all of them run.)
static inline bool runs_sent(runs_list* l, runs_cb* c)
{
	c->prev = l->last;
	c->next = NULL;
	if (l->last) l->last->next = c; else l->first = c;
	l->last = c;
	c->sent = c->runs = true;
	l->waiting += c->waits != 0;
	if (l->waiting) runs_work_out(l);
	return l->waiting != 0;
}
static inline bool runs_done(runs_list* l, runs_cb* c, bool completed)
{
	if (!c->sent) return false;
	if (c->prev) c->prev->next = c->next; else l->first = c->next;
	if (c->next) c->next->prev = c->prev; else l->last = c->prev;
	c->sent = false;
	l->waiting -= c->waits != 0;
	for (uint32_t i = 0; completed && i < c->n; i++)
		if (c->points[i].signal && c->points[i].event->is < c->points[i].value)
			c->points[i].event->is = c->points[i].value;
	if (l->waiting) runs_work_out(l);
	return l->waiting != 0;
}
static inline bool runs_set(runs_list* l, runs_event* e, uint64_t value)
{
	if (e->is < value) e->is = value;
	if (l->waiting) runs_work_out(l);
	return l->waiting != 0;
}
#endif
