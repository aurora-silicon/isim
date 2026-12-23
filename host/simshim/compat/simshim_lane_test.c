// simshim_lane.h against what a serial queue does (test_simshim_pipelines.py builds and runs it; no phone, no Metal).
// The main thread plays the serial queue: it hands in pieces and takes the answers. Checked: each piece is done once and
// answered once, in the order they came; no more than `limit` run beside each other, and that many do; while the first one
// takes its time, all others get done; pieces in place run on the queue's thread; with fewer threads than the lane asked
// for, down to one, everything still ends.
#include "simshim_lane.h"
#include <stdatomic.h>
#include <stdio.h>
#include <stdlib.h>
#include <unistd.h>

static int bad;
#define CHECK(c, ...) do { if (!(c)) { if (bad++ < 10) { printf("line %d: ", __LINE__); printf(__VA_ARGS__); printf("\n"); } } } while (0)

typedef struct { shim_piece p; unsigned number, us; bool in_place; pthread_t by; int answer; } job;
static atomic_uint running, most, did;
static unsigned wants_beside, wants_done;  // every piece waits until that many ran at once; the first until that many are done
static unsigned answers;             // plain on purpose: the lane's lock orders them (ThreadSanitizer would see otherwise)
static atomic_int threads_there = 1000;  // how many threads the "system" still has; the others start when one has ended
static unsigned kept_back;
static pthread_mutex_t system_lock = PTHREAD_MUTEX_INITIALIZER;

static void does(shim_piece* p)
{
	job* j = (job*) p;
	if (!j->in_place) {
		unsigned n = atomic_fetch_add(&running, 1) + 1, m = atomic_load(&most);
		while (n > m && !atomic_compare_exchange_weak(&most, &m, n)) {}
	}
	for (int i = 0; i < 100000 && (most < wants_beside || (!j->number && did < wants_done)); i++)
		usleep(100);
	if (j->us)
		usleep(j->us);
	j->by = pthread_self();
	j->answer = (int) (j->number * 3 + 1);
	atomic_fetch_add(&did, 1);
	if (!j->in_place)
		atomic_fetch_sub(&running, 1);
}
static pthread_t queue;
static void says(shim_piece* p)
{
	job* j = (job*) p;
	CHECK(j->number == answers, "answer %u when %u was due", j->number, answers);
	CHECK(j->answer == (int) (j->number * 3 + 1), "piece %u is not done", j->number);
	CHECK(pthread_equal(j->by, queue) == j->in_place, "piece %u on the wrong thread", j->number);
	answers++;
	free(j);
}
static void* body(void* l)
{
	for (;;) {
		shim_lane_work(l);
		pthread_mutex_lock(&system_lock);
		bool again = kept_back > 0;
		kept_back -= again;
		if (!again)
			threads_there++;
		pthread_mutex_unlock(&system_lock);
		if (!again)
			return NULL;
	}
}
static void thread(shim_lane* l)
{
	pthread_mutex_lock(&system_lock);
	bool there = threads_there > 0;
	if (there)
		threads_there--;
	else
		kept_back++;
	pthread_mutex_unlock(&system_lock);
	pthread_t t;
	if (!there)
		return;
	if (pthread_create(&t, NULL, body, l)) { perror("pthread_create"); exit(2); }
	pthread_detach(t);
}

static void round_of(unsigned limit, unsigned n, unsigned in_place_of_10, unsigned us, bool meet, int threads, unsigned seed)
{
	shim_lane lane = { .thread = thread, .does = does, .says = says, .limit = limit, .lock = PTHREAD_MUTEX_INITIALIZER };
	answers = 0;
	did = most = 0;
	wants_beside = meet ? limit : 0;
	wants_done = meet ? n - 1 : 0;
	threads_there = threads;
	for (unsigned i = 0; i < n; i++) {
		job* j = calloc(1, sizeof *j);
		j->number = i;
		j->us = us ? (unsigned) rand_r(&seed) % us : 0;
		j->in_place = (unsigned) rand_r(&seed) % 10 < in_place_of_10;
		if (j->in_place) {
			j->us = 0;
			shim_lane_in_place(&lane, &j->p);
		} else
			shim_lane_beside(&lane, &j->p);
	}
	unsigned there = 0;
	for (int i = 0; i < 20000; i++) {
		pthread_mutex_lock(&lane.lock);
		bool over = !lane.first && !lane.threads;
		there = answers;
		pthread_mutex_unlock(&lane.lock);
		pthread_mutex_lock(&system_lock);
		over = over && threads_there == threads && !kept_back;
		pthread_mutex_unlock(&system_lock);
		if (over)
			break;
		usleep(1000);
	}
	CHECK(there == n && did == n, "%u of %u answered, %u done (limit %u, %d threads)", there, n, (unsigned) did, limit, threads);
	CHECK(!lane.first && !lane.next && !lane.threads, "the lane is not empty (limit %u, %d threads)", limit, threads);
	CHECK(most <= limit && most <= (unsigned) threads, "%u at once (limit %u, %d threads)", (unsigned) most, limit, threads);
	if (meet)
		CHECK(most == limit, "%u at once, not %u", (unsigned) most, limit);
}

int main(int argc, char** argv)
{
	unsigned rounds = argc > 1 ? (unsigned) atoi(argv[1]) : 16;
	queue = pthread_self();
	for (unsigned r = 0; r < rounds; r++) {
		round_of(1 + r % 8, 200, 0, 0, false, 1000, r);
		round_of(1 + r % 8, 200, r % 5, 100, false, 1000, r + 1000);
		round_of(2 + r % 7, 40, 0, 300, true, 1000, r + 2000);
		round_of(8, 60, r % 3, 300, false, 1 + (int) (r % 3), r + 3000);  // fewer threads than the lane may have
	}
	printf("simshim_lane_test: %s\n", bad ? "FAIL" : "PASS");
	return bad != 0;
}
