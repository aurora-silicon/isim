#include <assert.h>
#include <stdio.h>
#include "../simfb_hold.h"

static struct simfb_hold_gate gate = SIMFB_HOLD_INIT;
static struct simfb_hold_display display, other;
static const uint32_t targets[] = { 11, 44 };

struct action {
	struct simfb_hold_client* viewer;
	bool drop;
};

static void* viewer_thread(void* arg) {
	struct action* a = arg;
	struct timespec delay = { .tv_nsec = 30000000 };
	assert(nanosleep(&delay, NULL) == 0);
	if (a->drop) simfb_hold_drop(&gate, a->viewer);
	else simfb_hold_release(&gate, a->viewer, 44, 2);
	return NULL;
}

static void check_wake(struct simfb_hold_client* viewer, bool drop) {
	struct action a = { viewer, drop };
	pthread_t thread;
	struct simfb_hold_stats before = gate.stats, after;
	assert(pthread_create(&thread, NULL, viewer_thread, &a) == 0);
	assert(simfb_hold_wait(&gate, targets, 2, &after));
	assert(pthread_join(thread, NULL) == 0);
	double ms = (after.wait_ns - before.wait_ns) / 1e6;
	assert(after.waits == before.waits + 1 && after.timeouts == before.timeouts);
	assert(ms >= 25 && ms < gate.wait_ms / 2);
	assert(!simfb_hold_wait(&gate, targets, 2, &after));
	printf("%s woke commit after %.1f ms\n", drop ? "disconnect" : "RELEASE", ms);
}

int main(void) {
	struct simfb_hold_stats st;
	assert(gate.wait_ms == 25);
	gate.wait_ms = 1000;
	assert(simfb_inflight(&display, false, 0) == 1);
	assert(simfb_inflight(&display, true, 2) == 2);
	struct simfb_hold_client* a = simfb_hold_connect(&gate, &display);
	assert(a && display.connected && !gate.active);
	// The cached frame may already have gone out when HELLO arrives.
	assert(simfb_hold_frame(&gate, a, 44, 2));
	assert(!simfb_hold_wait(&gate, targets, 2, &st));
	simfb_hold_hello(&gate, a, 1);
	assert(gate.active && simfb_inflight(&display, false, 0) == 2);
	assert(simfb_inflight(&display, true, 0) == 0);
	assert(simfb_inflight(&display, true, 1) == 1);
	assert(simfb_inflight(&other, false, 0) == 1);
	assert(!simfb_hold_wait(&gate, targets, 1, &st));
	check_wake(a, false);

	struct simfb_hold_client* old = simfb_hold_connect(&gate, &display);
	assert(old && old->id != a->id);
	assert(gate.active && simfb_inflight(&display, false, 0) == 1);
	assert(simfb_hold_frame(&gate, old, 11, 3));
	assert(!simfb_hold_wait(&gate, targets, 2, &st));
	simfb_hold_hello(&gate, old, 2);
	assert(!simfb_hold_wait(&gate, targets, 2, &st));
	simfb_hold_drop(&gate, old);
	assert(simfb_inflight(&display, false, 0) == 2);

	// Another viewer's RELEASE and a stale RELEASE must both leave the newest hold intact.
	struct simfb_hold_client* b = simfb_hold_connect(&gate, &other);
	assert(b);
	simfb_hold_hello(&gate, b, 3);
	assert(simfb_hold_frame(&gate, a, 44, 4));
	assert(simfb_hold_frame(&gate, a, 44, 5));
	assert(simfb_hold_frame(&gate, b, 44, 6));
	simfb_hold_release(&gate, b, 44, 7);
	simfb_hold_release(&gate, a, 44, 4);
	gate.wait_ms = 35;
	uint64_t start = simfb_hold_now_ns();
	assert(simfb_hold_wait(&gate, targets, 2, &st));
	double ms = (simfb_hold_now_ns() - start) / 1e6;
	assert(ms >= 30 && ms < 250 && st.waits == 2 && st.timeouts == 1);
	printf("stale RELEASE ignored, timeout after %.1f ms (%llu timeout)\n", ms, (unsigned long long)st.timeouts);

	gate.wait_ms = 1000;
	assert(simfb_hold_frame(&gate, a, 11, 6));
	check_wake(a, true);
	assert(!display.connected && simfb_inflight(&display, false, 0) == 1);
	assert(gate.active && simfb_inflight(&other, false, 0) == 2);
	simfb_hold_drop(&gate, b);
	assert(!gate.active);

	gate.wait_ms = 0;
	a = simfb_hold_connect(&gate, &display);
	assert(a);
	simfb_hold_hello(&gate, a, 1);
	assert(simfb_hold_frame(&gate, a, 44, 8));
	assert(!gate.active && simfb_inflight(&display, false, 0) == 1);
	assert(!simfb_hold_wait(&gate, targets, 2, &st));
	simfb_hold_drop(&gate, a);
	puts("hold_test: PASS");
	return 0;
}
