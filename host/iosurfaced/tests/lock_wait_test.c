// iosurfaced.m's waiting Locks, run with stand-ins for xpc, dispatch and the clock: lock_wait.inc is that part of its text
// (tests/metal/native/test_surface_work.py cuts it out). lock_wait_test FOLDER; prints what fails, exit 1.
#include "../surf_work.h"
#include <stdlib.h>
#undef SURF_WORK_PATH
#define SURF_WORK_PATH "table"  // in FOLDER

#define NSEC_PER_SEC 1000000000ull
#define NSEC_PER_USEC 1000ull
#define DISPATCH_TIME_NOW 0
#define kIOReturnNotFound 0xe00002f0u
#define LOG(...) ((void) 0)
typedef struct { int refs, answers; uint64_t options; uint32_t error, seed; double at; } object;
typedef object* xpc_object_t;
typedef object* xpc_connection_t;
typedef struct { uint32_t seed; } Surf;
typedef struct lock_wait lock_wait_;

typedef struct { uint32_t numer, denom; } mach_timebase_info_data_t;
static double clock_s;  // the time, in seconds
static Surf surface = { 1 };
static bool surface_there = true;
static int bad, polls, alive;  // alive: metalhostd's lock file
#define CHECK(what) ((what) ? (void) 0 : (void) (bad++, printf("FAILED %s:%d: %s\n", __func__, __LINE__, #what)))
static uint64_t mach_absolute_time(void) { return (uint64_t) (clock_s * 1e9); }
static int mach_timebase_info(mach_timebase_info_data_t* t) { t->numer = t->denom = 1; return 0; }
static xpc_object_t xpc_retain(xpc_object_t o) { o->refs++; return o; }
static void xpc_release(xpc_object_t o) { o->refs--; }
static uint64_t xpc_dictionary_get_uint64(xpc_object_t m, const char* k) { return strcmp(k, "Options") ? 0 : m->options; }
static void xpc_dictionary_set_uint64(xpc_object_t r, const char* k, uint64_t v) { if (!strcmp(k, "ErrorCode")) r->error = (uint32_t) v; }
static void xpc_connection_send_message(xpc_connection_t peer, xpc_object_t r) { peer->answers++; r->answers++; r->at = clock_s; }
static Surf* surfFor(uint32_t sid) { (void) sid; return surface_there ? &surface : NULL; }
static void putState(xpc_object_t r, Surf* s) { r->seed = s->seed; }

static struct { double at; lock_wait_* w; } queue[16];  // the main queue's timers
static int queued;
static double dispatch_time(int now, int64_t ns) { (void) now; return clock_s + (double) ns / 1e9; }
static int dispatch_get_main_queue(void) { return 0; }
static void dispatch_after(double at, int q, lock_wait_* w) { (void) q; queue[queued].at = at; queue[queued++].w = w; }

#include "lock_wait.inc"

// what the main queue does until then
static void until(double end)
{
	for (;;) {
		int first = -1;
		for (int i = 0; i < queued; i++) if (queue[i].at <= end && (first < 0 || queue[i].at < queue[first].at)) first = i;
		if (first < 0) break;
		lock_wait* w = queue[first].w;
		clock_s = queue[first].at;
		queue[first] = queue[--queued];
		polls++;
		lockPoll(w);
	}
	clock_s = end;
}
typedef struct { object peer, msg, reply; } lock;
static void ask(lock* l, uint32_t sid, uint64_t options)
{
	memset(l, 0, sizeof(*l));
	l->peer.refs = l->msg.refs = l->reply.refs = 1;
	l->msg.options = options;
	request(&l->peer, &l->reply, sid, &l->msg);
}
static bool let_go(lock* l) { return l->peer.refs == 1 && l->reply.refs == 0 && !gWaits && !queued; }
static uint32_t work(uint32_t sid, bool gpu) { return surf_work_move(gWork, surf_work_add(gWork, SURF_WORK_METALHOSTD, sid), gpu); }
static void done(uint32_t added) { surf_work_done(gWork, SURF_WORK_METALHOSTD, added); }

static void no_work(void)
{
	lock l;
	double t = clock_s;
	ask(&l, 3, 0);
	CHECK(l.reply.answers == 1 && l.reply.at == t && l.reply.error == 0);
}
// To the end, however long; the reply has the state as it is then. The others are answered meanwhile, AvoidSync's too.
static void a_long_pass(void)
{
	lock l, other, avoid;
	double t = clock_s;
	uint32_t w = work(3, true);
	surface.seed = 7;
	ask(&l, 3, 1);
	until(t + 20);
	CHECK(l.reply.answers == 0);
	ask(&other, 4, 0); ask(&avoid, 3, 1 | 2);
	CHECK(other.reply.answers == 1 && avoid.reply.answers == 1 && avoid.reply.error == 0 && l.reply.answers == 0);
	surface.seed = 8;
	uint32_t newer = work(3, false);  // neither holds it nor is spoken of
	done(w);
	until(t + 21);
	done(newer);
	CHECK(l.reply.answers == 1 && l.reply.error == 0 && l.reply.seed == 8 && l.reply.at <= t + 20.021);
	CHECK(let_go(&l));
}
// a tenth later than it could be at most, and few questions in a long wait
static void how_often(void)
{
	for (double passes = .0003; passes < 100; passes *= 3) {
		lock l;
		double t = clock_s;
		uint32_t w = work(3, true);
		polls = 0;
		ask(&l, 3, 0);
		until(t + passes);
		done(w);
		int asked = polls;
		until(t + 2 * passes + 1);
		double late = l.reply.at - (t + passes);
		CHECK(l.reply.answers == 1 && late < .0006 + passes / 9 && late < .021);
		CHECK(asked <= 100 + passes / .02 && let_go(&l));
	}
}
// A is enqueued, B, which draws into the surface, committed after it: it never gets to the GPU, for the thread that would
// commit A is in the Lock. One second, then the answer. A then goes, and B: the next Lock has all of it.
static void it_would_block_itself(void)
{
	lock l, next;
	double t = clock_s;
	uint32_t b = work(3, false);
	ask(&l, 3, 0);
	until(t + .999);
	CHECK(l.reply.answers == 0);
	until(t + 5);
	CHECK(l.reply.answers == 1 && l.reply.error == 0 && l.reply.at >= t + 1 && l.reply.at <= t + 1.021 && let_go(&l));
	b = surf_work_move(gWork, b, true);
	ask(&next, 3, 0);
	until(t + 30);
	CHECK(next.reply.answers == 0);
	done(b);
	until(t + 31);
	CHECK(next.reply.answers == 1 && let_go(&next));
}
// Command buffers that need 20 ms to get to the GPU, a new one every 8: a Lock waits for the three from before it, not for
// its whole second, and nothing is said of the newer ones
static void newer_ones_all_the_time(void)
{
	lock l;
	double t = clock_s;
	uint32_t w[40];
	int first = 0, n = 0;
	for (; n < 40; n++) {
		w[n] = work(3, false);
		if (n == 3) ask(&l, 3, 0);
		until(t + n * .008 + .004);
		if (n >= 2) done(w[first++]);
		until(t + (n + 1) * .008);
	}
	CHECK(l.reply.answers == 1 && l.reply.at < t + 4 * .008 + .022 && let_go(&l));
	while (first < n) done(w[first++]);
}
static void the_reader_goes(void)
{
	lock l, stays;
	double t = clock_s;
	uint32_t w = work(3, true);
	ask(&l, 3, 0); ask(&stays, 3, 0);
	until(t + 2);
	peer_gone(&l.peer);
	until(t + 3);
	CHECK(l.reply.answers == 0 && l.peer.refs == 1 && l.reply.refs == 0 && stays.reply.answers == 0);
	done(w);
	until(t + 4);
	CHECK(l.reply.answers == 0 && stays.reply.answers == 1 && let_go(&stays));
}
static void the_surface_goes(void)
{
	lock l;
	double t = clock_s;
	uint32_t w = work(3, true);
	ask(&l, 3, 0);
	until(t + 2);
	surface_there = false;
	done(w);
	until(t + 3);
	CHECK(l.reply.answers == 1 && l.reply.error == kIOReturnNotFound && let_go(&l));
	surface_there = true;
}
// metalhostd ends in the middle of it: nobody will take its work back (it held its lock file until then)
static void metalhostd_ends(void)
{
	lock l;
	double t = clock_s;
	work(3, true); work(3, false);
	ask(&l, 3, 0);
	until(t + 3);
	CHECK(l.reply.answers == 0);
	surf_work_flock(alive, LOCK_UN);
	until(t + 4);
	CHECK(l.reply.answers == 1 && l.reply.error == 0 && let_go(&l) && surf_work_left(gWork, 3) == 0);
}
int main(int argc, char** argv)
{
	if (argc < 2 || chdir(argv[1])) return 2;
	workInit();
	alive = surf_work_lock_file(SURF_WORK_PATH, SURF_WORK_METALHOSTD);
	if (!gWork || alive < 0 || !surf_work_flock(alive, LOCK_SH)) { printf("FAILED: no table\n"); return 1; }
	no_work(); a_long_pass(); how_often(); it_would_block_itself(); newer_ones_all_the_time(); the_reader_goes(); the_surface_goes(); metalhostd_ends();
	if (!bad) printf("ok\n");
	return bad != 0;
}
