// x86Sim: the apps metalhostd works for, one for each connection to MTLSimImplementation, and what ends with one.
//
// One metalhostd serves every app and outlives them all. A command buffer that waits for an event has not reached the GPU,
// and once its app is gone nobody may ever signal that event. It would stay for good, and with it the app's memory and the
// count of every surface it uses (host/iosurfaced/surf_work.h), which holds up whoever reads one of those next. So when a
// connection has ended its queues drop all that has not reached the GPU. What is there runs to its end.
//
// Whose a queue is says the thread that makes it: MTLSimImplementation does that in the connection's event handler
// (metalhostd.m, for_client). A command buffer is committed later, from other threads, maybe after its app has ended; it
// finds the app through its queue.
//
// Locks: a client's, then a queue's. Test: vkmtl_client_test.c.
#ifndef VKMTL_CLIENT_H
#define VKMTL_CLIENT_H
#include <pthread.h>
#include <stdatomic.h>
#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>
#include <stdlib.h>
#include <sys/types.h>

struct vkmtl_queue;
typedef struct vkmtl_client {
	_Atomic int refs;            // its connection's, its queues' and those of what is done for it on other threads
	_Atomic int pid;             // 0: not known yet
	_Atomic bool found;          // kill(pid, 0) finds it from here: it did while the app was surely there
	_Atomic bool gone;
	pthread_mutex_t lock;
	struct vkmtl_queue* queues;  // under `lock`
} vkmtl_client;

// a command buffer's place in its queue's order
typedef struct vkmtl_turn {
	struct vkmtl_turn* next;
	void* of;      // the command buffer
	bool in;       // it is in the order: enqueued, not sent yet
	bool ready;    // committed
} vkmtl_turn;
// A queue's command buffers that are not sent yet, in the order they were enqueued.
typedef struct vkmtl_queue {
	pthread_mutex_t lock;
	vkmtl_turn *first, *last;
	vkmtl_client* client;        // NULL: nobody's, or not known
	struct vkmtl_queue* next;    // the client's next
	void* of;                    // the queue
} vkmtl_queue;

static inline vkmtl_client* vkmtl_client_new(void)
{
	vkmtl_client* c = (vkmtl_client*) calloc(1, sizeof(*c));
	if (!c) return NULL;
	c->refs = 1;
	pthread_mutex_init(&c->lock, NULL);
	return c;
}
static inline vkmtl_client* vkmtl_client_retain(vkmtl_client* c)
{
	if (c) atomic_fetch_add(&c->refs, 1);
	return c;
}
static inline void vkmtl_client_release(vkmtl_client* c)
{
	if (!c || atomic_fetch_sub(&c->refs, 1) != 1) return;
	pthread_mutex_destroy(&c->lock);
	free(c);
}
static inline bool vkmtl_client_gone(vkmtl_client* c) { return c && atomic_load(&c->gone); }
// Whether two connections are one app's: an app has more than one. No where that is not known, or where one has ended, as
// its pid may be another app's by now.
static inline bool vkmtl_client_same(vkmtl_client* a, vkmtl_client* b)
{
	if (!a || !b || vkmtl_client_gone(a) || vkmtl_client_gone(b)) return false;
	return a == b || (atomic_load(&a->pid) > 0 && atomic_load(&a->pid) == atomic_load(&b->pid));
}

static inline void vkmtl_queue_begin(vkmtl_queue* q, vkmtl_client* c, void* of)
{
	pthread_mutex_init(&q->lock, NULL);
	q->of = of;
	q->client = vkmtl_client_retain(c);
	if (!c) return;
	pthread_mutex_lock(&c->lock);
	q->next = c->queues;
	c->queues = q;
	pthread_mutex_unlock(&c->lock);
}
// Before anything of the queue goes: its client's end may be dropping its work just now.
static inline void vkmtl_queue_end(vkmtl_queue* q)
{
	vkmtl_client* c = q->client;
	if (c) {
		pthread_mutex_lock(&c->lock);
		struct vkmtl_queue** at = &c->queues;
		while (*at && *at != q) at = &(*at)->next;
		if (*at) *at = q->next;
		pthread_mutex_unlock(&c->lock);
	}
	pthread_mutex_destroy(&q->lock);
	vkmtl_client_release(c);
}

// These three with the queue's lock held.
static inline bool vkmtl_turn_take(vkmtl_queue* q, vkmtl_turn* t)  // false: it has had its place already
{
	if (t->in || t->ready) return false;
	t->in = true;
	t->next = NULL;
	if (q->last) q->last->next = t; else q->first = t;
	q->last = t;
	return true;
}
static inline void vkmtl_turn_leave(vkmtl_queue* q, vkmtl_turn* t)
{
	vkmtl_turn *before = NULL, *at = q->first;
	while (at && at != t) { before = at; at = at->next; }
	if (at) {
		if (before) before->next = t->next; else q->first = t->next;
		if (q->last == t) q->last = before;
	}
	t->next = NULL;
	t->in = false;
}
// The next one to go, out of the order now: the first, once it is committed. Of a client that is gone (`drop`: it is not to
// be sent) any that is committed: what it enqueued and never committed holds up nobody.
static inline vkmtl_turn* vkmtl_turn_next(vkmtl_queue* q, bool* drop)
{
	vkmtl_turn* t = q->first;
	*drop = vkmtl_client_gone(q->client);
	while (*drop && t && !t->ready) t = t->next;
	if (!t || !t->ready) return NULL;
	vkmtl_turn_leave(q, t);
	return t;
}

// The client is gone. Once: `drop` for each of its queues, which takes what vkmtl_turn_next gives and has mtlvk drop the
// rest. A command buffer sent before that is in mtlvk already, as it is sent under the queue's lock; a later one is not sent.
static inline bool vkmtl_client_end(vkmtl_client* c, void (*drop)(void* queue))
{
	if (!c || atomic_exchange(&c->gone, true)) return false;
	pthread_mutex_lock(&c->lock);
	for (vkmtl_queue* q = c->queues; q; q = q->next) drop(q->of);
	pthread_mutex_unlock(&c->lock);
	return true;
}
// Whether metalhostd ends the program whose message it refused (metalhostd.m, refuse). Not one that waits for the answer: it
// gets an error and ends itself. Not for a deleteObject, which is dropped: the object is gone anyway, nobody waits, and the
// program may have a new device by then. `pid` and `version` are the sender's by the message, `peer` the pid at the other end of the connection,
// `now` the version of the process that has the pid at this moment (0: none).
enum { VKMTL_DELETE_OBJECT = 14 };
static inline bool vkmtl_refused_ends(uint64_t type, bool waits, pid_t pid, pid_t peer, pid_t self, uint32_t version, uint32_t now)
{
	return !waits && type != VKMTL_DELETE_OBJECT && pid > 1 && pid != self && pid == peer && version && version == now;
}
#endif
