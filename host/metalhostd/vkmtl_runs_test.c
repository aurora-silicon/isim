// vkmtl_runs.h: which command buffers are done with no more help from a program. Prints what fails; exit 1.
#include "vkmtl_runs.h"
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static int bad;
#define CHECK(what) ((what) ? (void) 0 : (void) (bad++, printf("FAILED %s:%d: %s\n", __func__, __LINE__, #what)))
enum { MAX = 8 };
typedef struct { runs_cb c; runs_point p[MAX]; } cb;
static runs_list l;
static runs_queue q[3];
static void begin(void) { memset(&l, 0, sizeof(l)); memset(q, 0, sizeof(q)); }
static cb* make(cb* b, int queue) { memset(b, 0, sizeof(*b)); b->c.points = b->p; b->c.queue = &q[queue]; return b; }
static cb* wait_for(cb* b, runs_event* e, uint64_t v) { b->p[b->c.n++] = (runs_point){ e, v, false }; b->c.waits++; return b; }
static cb* signals(cb* b, runs_event* e, uint64_t v) { b->p[b->c.n++] = (runs_point){ e, v, true }; return b; }

static void plain(void)
{
	cb a, b;
	begin();
	CHECK(!runs_sent(&l, &make(&a, 0)->c) && a.c.runs);
	CHECK(!runs_sent(&l, &make(&b, 0)->c) && b.c.runs);
	runs_event e = {0};
	cb refused;  // it ends without having been sent: the list stays as it is
	CHECK(!runs_done(&l, &wait_for(make(&refused, 0), &e, 1)->c, false) && l.first == &a.c && l.last == &b.c && !l.waiting);
	CHECK(!runs_done(&l, &a.c, true) && l.first == &b.c && l.last == &b.c);
	CHECK(!runs_done(&l, &a.c, true));  // (one that never was in the list, or no more)
	runs_done(&l, &b.c, true);
	CHECK(!l.first && !l.last && !l.waiting);
}
// the thread that is in the Lock would be the one to signal: B does not run, nor what comes after it on its queue
static void a_program_signals(void)
{
	runs_event e = {0};
	cb b, after, other;
	begin();
	runs_sent(&l, &wait_for(make(&b, 0), &e, 5)->c);
	runs_sent(&l, &make(&after, 0)->c);
	runs_sent(&l, &make(&other, 1)->c);
	CHECK(!b.c.runs && !after.c.runs && other.c.runs);
	CHECK(runs_set(&l, &e, 4) && !b.c.runs);
	CHECK(runs_set(&l, &e, 5) && b.c.runs && after.c.runs);
	runs_done(&l, &b.c, true);
	CHECK(!l.waiting && after.c.runs);
	cb again;  // the value is there already
	CHECK(runs_sent(&l, &wait_for(make(&again, 0), &e, 5)->c) && again.c.runs);
}
// the GPU will signal, however long it takes until then: B runs, also in a chain across queues, whichever is sent first
static void the_gpu_signals(void)
{
	runs_event e = {0}, f = {0};
	cb a, b, c;
	begin();
	runs_sent(&l, &wait_for(make(&c, 2), &f, 1)->c);
	runs_sent(&l, &signals(wait_for(make(&b, 1), &e, 1), &f, 1)->c);
	CHECK(!b.c.runs && !c.c.runs);
	runs_sent(&l, &signals(make(&a, 0), &e, 1)->c);
	CHECK(a.c.runs && b.c.runs && c.c.runs && e.is == 0);
	runs_done(&l, &a.c, true);
	CHECK(e.is == 1 && b.c.runs && c.c.runs);
	runs_done(&l, &b.c, true); runs_done(&l, &c.c, true);
	CHECK(f.is == 1 && !l.first && !l.waiting);
}
static void a_signal_that_never_comes(void)
{
	runs_event e = {0};
	cb a, b;
	begin();
	runs_sent(&l, &signals(make(&a, 0), &e, 1)->c);
	runs_sent(&l, &wait_for(make(&b, 1), &e, 1)->c);
	CHECK(b.c.runs);
	CHECK(runs_done(&l, &a.c, false) && !b.c.runs && e.is == 0);  // A failed
}
// A signals, then waits for a program that never comes. B, which waits for that signal, is at the GPU when A gives up: it
// stays there, as mtlvk is asked for the event's value first. What waits for A's second signal does not run any more.
static void a_signal_before_the_failure(void)
{
	runs_event e = {0}, f = {0};
	cb a, b, c;
	begin();
	runs_sent(&l, &signals(wait_for(signals(make(&a, 0), &e, 1), &f, 1), &e, 2)->c);
	runs_sent(&l, &wait_for(make(&b, 1), &e, 1)->c);
	runs_sent(&l, &wait_for(make(&c, 2), &e, 2)->c);
	CHECK(!a.c.runs && b.c.runs && !c.c.runs);
	CHECK(runs_set(&l, &e, 1) && b.c.runs);
	CHECK(runs_done(&l, &a.c, false) && b.c.runs && !c.c.runs && e.is == 1);
}
// an event's value never falls: mtlvk's does not either
static void no_way_back(void)
{
	runs_event e = {0};
	cb a, b;
	begin();
	runs_sent(&l, &signals(make(&a, 0), &e, 5)->c);
	runs_sent(&l, &signals(make(&b, 1), &e, 3)->c);
	runs_done(&l, &a.c, true);
	runs_done(&l, &b.c, true);
	CHECK(e.is == 5);
	runs_set(&l, &e, 4);
	CHECK(e.is == 5);
}
// signals and waits in the same command buffer count in its order: two that hand over to each other run, a circle does not
static void in_its_order(void)
{
	runs_event e = {0}, f = {0};
	cb a, b;
	begin();
	runs_sent(&l, &wait_for(signals(make(&a, 0), &e, 1), &f, 1)->c);
	CHECK(!a.c.runs);
	runs_sent(&l, &signals(wait_for(make(&b, 1), &e, 1), &f, 1)->c);
	CHECK(a.c.runs && b.c.runs);
	begin(); e = f = (runs_event){0};
	runs_sent(&l, &signals(wait_for(make(&a, 0), &f, 1), &e, 1)->c);
	runs_sent(&l, &signals(wait_for(make(&b, 1), &e, 1), &f, 1)->c);
	CHECK(!a.c.runs && !b.c.runs);
	begin(); e = (runs_event){0};
	runs_sent(&l, &wait_for(make(&a, 0), &e, 1)->c);  // on one queue the signal comes too late for the wait before it
	runs_sent(&l, &signals(make(&b, 0), &e, 1)->c);
	CHECK(!a.c.runs && !b.c.runs);
}
// Random ones, against a GPU that runs them: what is said to run comes to its end with no program doing anything more, and
// what is said not to run does not.
static void any_order(void)
{
	enum { CBS = 10, EVENTS = 3 };
	int ran = 0, held = 0, wrong = 0;
	srand(5);
	for (int round = 0; round < 20000; round++) {
		static cb b[CBS];
		runs_event e[EVENTS] = {{0}};
		uint64_t is[EVENTS] = {0}, next[EVENTS] = {1, 1, 1};
		int at[CBS] = {0};
		begin();
		for (int i = 0; i < CBS; i++) {
			make(&b[i], rand() % 3);
			for (int k = rand() % 3; k > 0; k--) {
				int v = rand() % EVENTS;
				if (rand() & 1) signals(&b[i], &e[v], next[v]++); else wait_for(&b[i], &e[v], 1 + (uint64_t) rand() % (next[v] + 1));
			}
			runs_sent(&l, &b[i].c);
			if (rand() % 8 == 0) { int v = rand() % EVENTS; is[v] = is[v] > 2 ? is[v] : 2; runs_set(&l, &e[v], 2); }
		}
		for (bool further = true; further;) {  // the GPU: each queue's oldest that is not done goes on by one point
			further = false;
			for (int k = 0; k < 3; k++) for (int i = 0; i < CBS; i++) {
				if (b[i].c.queue != &q[k] || at[i] > (int) b[i].c.n) continue;
				if (at[i] < (int) b[i].c.n) {
					runs_point* p = &b[i].p[at[i]];
					uint64_t* v = &is[p->event - e];
					if (!p->signal && *v < p->value) break;
					if (p->signal && *v < p->value) *v = p->value;
				}
				at[i]++; further = true;
				break;
			}
		}
		for (int i = 0; i < CBS; i++) {
			bool done = at[i] > (int) b[i].c.n;
			wrong += done != b[i].c.runs;
			ran += done; held += !done;
		}
	}
	CHECK(wrong == 0);
	CHECK(ran > 20000 && held > 20000);
}
int main(void)
{
	plain(); a_program_signals(); the_gpu_signals(); a_signal_that_never_comes(); a_signal_before_the_failure(); no_way_back(); in_its_order(); any_order();
	if (!bad) printf("vkmtl_runs_test: PASS\n");
	return bad != 0;
}
