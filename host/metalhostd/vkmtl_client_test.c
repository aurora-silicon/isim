// vkmtl_client.h: a queue's order, and what an app's end does to it. Prints what fails; exit 1.
#include "vkmtl_client.h"
#include <sched.h>
#include <stdio.h>
#include <string.h>

static int bad;
#define CHECK(what) ((what) ? (void) 0 : (void) (bad++, printf("FAILED %s:%d: %s\n", __func__, __LINE__, #what)))

typedef struct { vkmtl_turn turn; _Atomic int sent, dropped; } cb;  // how often it went to mtlvk, and how often it was ended here
typedef struct { vkmtl_queue order; int drops; int log[64], n; cb* all; } queue;

// as vkmtl.m's vkEnqueue, commit, vkFlush, vkRemove and vk_queue_drop
static void flush(queue* q)
{
	pthread_mutex_lock(&q->order.lock);
	bool drop;
	for (vkmtl_turn* t; (t = vkmtl_turn_next(&q->order, &drop));) {
		cb* c = t->of;
		if (drop) c->dropped++; else c->sent++;
		if (q->all && q->n < 64) q->log[q->n++] = (int) (c - q->all);
	}
	pthread_mutex_unlock(&q->order.lock);
}
static void enqueue(queue* q, cb* c)
{
	pthread_mutex_lock(&q->order.lock);
	c->turn.of = c;
	vkmtl_turn_take(&q->order, &c->turn);
	pthread_mutex_unlock(&q->order.lock);
}
static void commit(queue* q, cb* c)
{
	enqueue(q, c);
	pthread_mutex_lock(&q->order.lock);
	c->turn.ready = true;
	pthread_mutex_unlock(&q->order.lock);
	flush(q);
}
static void forget(queue* q, cb* c)
{
	pthread_mutex_lock(&q->order.lock);
	vkmtl_turn_leave(&q->order, &c->turn);
	pthread_mutex_unlock(&q->order.lock);
	flush(q);
}
static void drop(void* of) { queue* q = of; flush(q); q->drops++; }

static void in_the_order_enqueued(void)
{
	cb c[4] = {0};
	queue q = { .all = c };
	vkmtl_queue_begin(&q.order, NULL, &q);  // nobody's: it works as any other
	for (int i = 0; i < 3; i++) enqueue(&q, &c[i]);
	commit(&q, &c[2]); commit(&q, &c[1]);
	CHECK(q.n == 0);
	commit(&q, &c[0]);
	CHECK(q.n == 3 && q.log[0] == 0 && q.log[1] == 1 && q.log[2] == 2);
	commit(&q, &c[0]);  // twice
	CHECK(q.n == 3);
	enqueue(&q, &c[3]);
	forget(&q, &c[3]);
	CHECK(!q.order.first && !q.order.last);
	vkmtl_queue_end(&q.order);
}
static void an_app_ends(void)
{
	cb c[7] = {0}, o[2] = {0};
	vkmtl_client *app = vkmtl_client_new(), *other = vkmtl_client_new();
	queue q = { .all = c }, r = {0}, theirs = { .all = o };
	vkmtl_queue_begin(&q.order, app, &q); vkmtl_queue_begin(&r.order, app, &r); vkmtl_queue_begin(&theirs.order, other, &theirs);
	CHECK(app->refs == 3 && other->refs == 2);
	commit(&q, &c[0]);
	for (int i = 1; i < 6; i++) enqueue(&q, &c[i]);
	commit(&q, &c[2]); commit(&q, &c[4]); commit(&q, &c[5]);  // behind 1, which is never committed
	enqueue(&theirs, &o[0]); commit(&theirs, &o[1]);
	CHECK(vkmtl_client_end(app, drop) && !vkmtl_client_end(app, drop) && !vkmtl_client_end(NULL, drop));
	CHECK(q.drops == 1 && r.drops == 1 && theirs.drops == 0);
	CHECK(c[0].sent == 1 && c[0].dropped == 0);
	CHECK(q.n == 4 && q.log[1] == 2 && q.log[2] == 4 && q.log[3] == 5 && c[2].dropped == 1 && c[4].dropped == 1 && c[5].dropped == 1);
	CHECK(q.order.first == &c[1].turn && q.order.last == &c[3].turn);
	commit(&q, &c[3]); commit(&q, &c[6]);  // by a thread that did not know yet
	CHECK(c[3].dropped == 1 && c[6].dropped == 1 && c[3].sent + c[6].sent == 0);
	CHECK(theirs.n == 0 && !vkmtl_client_gone(other) && !vkmtl_client_gone(NULL));
	commit(&theirs, &o[0]);
	CHECK(o[0].sent == 1 && o[1].sent == 1);
	forget(&q, &c[1]);
	CHECK(!q.order.first && !q.order.last);
	vkmtl_client_release(app);  // the connection's: its queues still have it
	vkmtl_queue_end(&r.order);
	CHECK(app->refs == 1 && app->queues == &q.order);
	vkmtl_queue_end(&q.order); vkmtl_queue_end(&theirs.order);
	CHECK(other->refs == 1 && !other->queues);
	vkmtl_client_release(other);
}
// Four threads commit on two queues of an app, others make and end queues of it, and it ends in the middle. Each command
// buffer goes exactly once, and none is sent after the queue's drop.
enum { ROUNDS = 200, EACH = 40 };
static struct { queue q[2]; cb c[4][EACH]; vkmtl_client* app; _Atomic int go; _Atomic bool dropped[2]; _Atomic int late, committed; } w;
static void* commits(void* x)
{
	int me = (int) (size_t) x;
	queue* q = &w.q[me & 1];
	while (!w.go) sched_yield();
	for (int i = 0; i < EACH; i++) {
		bool was = w.dropped[me & 1];
		commit(q, &w.c[me][i]);
		if (was && w.c[me][i].sent) w.late++;
		w.committed++;
	}
	return NULL;
}
static void* queues(void* x)
{
	while (!w.go) sched_yield();
	for (int i = 0; i < EACH; i++) {
		queue q = {0};
		vkmtl_queue_begin(&q.order, w.app, &q);
		vkmtl_queue_end(&q.order);
	}
	return x;
}
static void drop_marked(void* of) { drop(of); for (int i = 0; i < 2; i++) if (of == &w.q[i]) w.dropped[i] = true; }
static void at_once(void)
{
	int sent = 0, dropped = 0;
	for (int round = 0; round < ROUNDS; round++) {
		pthread_t t[5];
		memset(&w, 0, sizeof(w));
		w.app = vkmtl_client_new();
		for (int i = 0; i < 2; i++) vkmtl_queue_begin(&w.q[i].order, w.app, &w.q[i]);
		for (int i = 0; i < 4; i++) pthread_create(&t[i], NULL, commits, (void*) (size_t) i);
		pthread_create(&t[4], NULL, queues, NULL);
		w.go = 1;
		while (w.committed < round * 4 * EACH / ROUNDS) sched_yield();
		vkmtl_client_end(w.app, drop_marked);
		for (int i = 0; i < 5; i++) pthread_join(t[i], NULL);
		for (int i = 0; i < 4; i++) for (int k = 0; k < EACH; k++) {
			CHECK(w.c[i][k].sent + w.c[i][k].dropped == 1);
			sent += w.c[i][k].sent; dropped += w.c[i][k].dropped;
		}
		for (int i = 0; i < 2; i++) {
			CHECK(!w.q[i].order.first && !w.q[i].order.last && w.q[i].drops == 1);
			vkmtl_queue_end(&w.q[i].order);
		}
		CHECK(w.app->refs == 1 && !w.app->queues && !w.late);
		vkmtl_client_release(w.app);
	}
	CHECK(sent > 0 && dropped > 0);
}
static void one_apps_connections(void)
{
	vkmtl_client *a = vkmtl_client_new(), *a2 = vkmtl_client_new(), *b = vkmtl_client_new();
	CHECK(vkmtl_client_same(a, a));
	CHECK(!vkmtl_client_same(a, a2));  // no pid is known yet: 0 is no app
	a->pid = a2->pid = 70; b->pid = 71;
	CHECK(vkmtl_client_same(a, a2) && vkmtl_client_same(a2, a));
	CHECK(!vkmtl_client_same(a, b) && !vkmtl_client_same(b, a2));
	CHECK(!vkmtl_client_same(NULL, a) && !vkmtl_client_same(a, NULL) && !vkmtl_client_same(NULL, NULL));
	vkmtl_client_end(a, drop);         // its app has ended, and another one has its pid
	b->pid = 70;
	CHECK(!vkmtl_client_same(a, b) && !vkmtl_client_same(b, a) && !vkmtl_client_same(a, a));
	vkmtl_client_release(a); vkmtl_client_release(a2); vkmtl_client_release(b);
}
static void whose_message_was_refused(void)
{
	enum { SUBMIT = 6, OBJECT = 8, LET_GO = 14, SELF = 88, APP = 93, V = 412 };
	CHECK(vkmtl_refused_ends(SUBMIT, false, APP, APP, SELF, V, V));       // a command buffer: nobody tells the app
	CHECK(!vkmtl_refused_ends(OBJECT, true, APP, APP, SELF, V, V));       // it waits, and gets an error
	CHECK(!vkmtl_refused_ends(LET_GO, false, APP, APP, SELF, V, V));      // it needs no answer
	CHECK(!vkmtl_refused_ends(SUBMIT, false, APP, APP, SELF, V, V + 1));  // another process has the pid now
	CHECK(!vkmtl_refused_ends(SUBMIT, false, APP, APP, SELF, V, 0));      // it is gone
	CHECK(!vkmtl_refused_ends(SUBMIT, false, APP, APP, SELF, 0, 0));      // a message that names no version
	CHECK(!vkmtl_refused_ends(SUBMIT, false, APP, 71, SELF, V, V));       // not the connection's own process
	CHECK(!vkmtl_refused_ends(SUBMIT, false, SELF, SELF, SELF, V, V));
	const pid_t never[] = { 1, 0, -1, -APP };                             // launchd, and what kill() takes for many processes
	for (int i = 0; i < 4; i++) CHECK(!vkmtl_refused_ends(SUBMIT, false, never[i], never[i], SELF, V, V));
}
int main(void)
{
	in_the_order_enqueued(); an_app_ends(); one_apps_connections(); whose_message_was_refused(); at_once();
	if (!bad) printf("vkmtl_client_test: PASS\n");
	return bad != 0;
}
