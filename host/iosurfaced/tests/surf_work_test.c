// surf_work.h with real programs: forked, and killed with SIGKILL. surf_work_test FOLDER; prints what fails, exit 1.
#include "../surf_work.h"
#include <signal.h>
#include <stdlib.h>
#include <sys/wait.h>
#include <time.h>

static char path[512];
static int bad;
#define CHECK(what) ((what) ? (void) 0 : (void) (bad++, printf("FAILED %s:%d: %s\n", __func__, __LINE__, #what)))
enum { M = SURF_WORK_METALHOSTD, S = SURF_WORK_SIMFB };
static surf_work* t;     // iosurfaced's
static int lock[2];

static double now(void) { struct timespec s; clock_gettime(CLOCK_MONOTONIC, &s); return s.tv_sec + s.tv_nsec / 1e9; }
static uint32_t at_gpu(uint32_t surface) { return surf_work_move(t, surf_work_add(t, M, surface), true); }
static void rest(int us) { struct timespec s = { us / 1000000, us % 1000000 * 1000L }; nanosleep(&s, NULL); }
// a program that counts `n` command buffers on a surface and stays, until it is killed; back once it has counted
static pid_t program(int which, uint32_t surface, int n)
{
	int p[2];
	if (pipe(p)) exit(2);
	pid_t pid = fork();
	if (!pid) {
		surf_work* mine = surf_work_map(path);
		if (!mine || !surf_work_begin(mine, path, which)) _exit(3);
		for (int i = 0; i < n; i++) {
			uint32_t a = surf_work_add(mine, which, surface);
			if (which == M && i) surf_work_move(mine, a, true);  // the first one stays before the GPU
		}
		if (write(p[1], "", 1) != 1) _exit(4);
		for (;;) pause();
	}
	char c;
	close(p[1]);
	if (read(p[0], &c, 1) != 1) { printf("FAILED: a program did not start\n"); exit(1); }
	close(p[0]);
	return pid;
}
static void end(pid_t pid) { kill(pid, SIGKILL); waitpid(pid, NULL, 0); }

static void counts(void)
{
	uint32_t a = surf_work_add(t, M, 5), b = surf_work_add(t, M, 5), c = surf_work_add(t, S, 5 + SURF_WORK_N);
	CHECK(surf_work_left(t, 5) == 3 && surf_work_before(t, 5) == 3 && surf_work_left(t, 6) == 0);
	a = surf_work_move(t, a, true);
	CHECK(surf_work_left(t, 5) == 3 && surf_work_before(t, 5) == 2 && surf_work_move(t, a, true) == a);
	CHECK(surf_work_is(a, 5) && surf_work_is(c, 5) && !surf_work_is(a, 6));
	a = surf_work_move(t, a, false);
	CHECK(surf_work_left(t, 5) == 3 && surf_work_before(t, 5) == 3);
	a = surf_work_move(t, a, true);
	surf_work_done(t, M, a); surf_work_done(t, S, c);
	CHECK(surf_work_left(t, 5) == 1);
	surf_work_done(t, M, b); surf_work_done(t, M, b); surf_work_done(t, S, c); surf_work_done(t, M, a);  // more than were counted
	CHECK(surf_work_left(t, 5) == 0);
}
// a program that always has two command buffers at the GPU: the Lock waits for the two from before it and no longer
static void never_idle(void)
{
	surf_work_wait w = {0};
	uint32_t a = at_gpu(6), b = at_gpu(6);
	CHECK(!surf_work_over(t, 6, &w, 0));
	uint32_t c = at_gpu(6);
	surf_work_done(t, M, a);
	CHECK(!surf_work_over(t, 6, &w, 9));
	uint32_t d = at_gpu(6);
	surf_work_done(t, M, b);
	CHECK(surf_work_over(t, 6, &w, 9) && surf_work_left(t, 6) == 2);
	w = (surf_work_wait) {0};  // the next one, with work on the side in use only, and one that is done out of order
	uint32_t e = at_gpu(6);
	CHECK(!surf_work_over(t, 6, &w, 0));
	surf_work_done(t, M, d);
	CHECK(!surf_work_over(t, 6, &w, 9));
	surf_work_done(t, M, c); surf_work_done(t, M, e);
	CHECK(surf_work_over(t, 6, &w, 9) && surf_work_left(t, 6) == 0);
}
// metalhostd says of all its work where it is whenever one command buffer is sent or done: what is at the GPU already stays
// on its side, also where a Lock has turned the surface over since
static void said_again(void)
{
	surf_work_wait w = {0};
	uint32_t a = at_gpu(14);
	CHECK(!surf_work_over(t, 14, &w, 0));
	CHECK(surf_work_move(t, a, true) == a && !surf_work_over(t, 14, &w, 9));
	surf_work_done(t, M, a);
	CHECK(surf_work_over(t, 14, &w, 9) && surf_work_left(t, 14) == 0);
}
// a Lock that asks again only when others have turned the surface over twice: what is on its side by then is newer
static void asks_late(void)
{
	surf_work_wait w = {0}, other = {0};
	uint32_t a = at_gpu(15);
	CHECK(!surf_work_over(t, 15, &w, 0));
	surf_work_done(t, M, a);
	uint32_t b = at_gpu(15);
	CHECK(!surf_work_over(t, 15, &other, 0));
	uint32_t c = at_gpu(15);
	CHECK(!surf_work_over(t, 15, &other, 9) && surf_work_over(t, 15, &w, 9));
	surf_work_done(t, M, b);
	CHECK(surf_work_over(t, 15, &other, 9) && surf_work_left(t, 15) == 1);
	surf_work_done(t, M, c);
}
// every count of the program that has ended goes, on both sides, and simfb's end leaves metalhostd's
static void cleared(void)
{
	surf_work_wait w = {0};
	for (int side = 0; side < 2; side++) {
		surf_work_add(t, S, 16); surf_work_add(t, M, 16); at_gpu(16);
		CHECK(!surf_work_over(t, 16, &w, 1));  // turns both over
	}
	for (int side = 0; side < 2; side++)
		CHECK(t->before[S][side][16] == 1 && t->before[M][side][16] == 1 && t->gpu[side][16] == 1);
	surf_work_clear(t, S);
	CHECK(surf_work_left(t, 16) == 4 && surf_work_before(t, 16) == 2);
	surf_work_add(t, S, 16);
	surf_work_clear(t, M);
	CHECK(surf_work_left(t, 16) == 0);
}
// Work that is not at the GPU: a Lock waits for it SURF_WORK_BEFORE_S and no longer. Once it is there, to the end.
static void before_the_gpu(void)
{
	surf_work_wait w = {0};
	uint32_t a = surf_work_add(t, M, 13);
	CHECK(!surf_work_over(t, 13, &w, 0) && !surf_work_over(t, 13, &w, .99));
	CHECK(surf_work_over(t, 13, &w, 1));
	w = (surf_work_wait) {0};  // it gets there while the Lock waits
	CHECK(!surf_work_over(t, 13, &w, .5));
	a = surf_work_move(t, a, true);
	CHECK(!surf_work_over(t, 13, &w, .6) && !surf_work_over(t, 13, &w, 100));
	uint32_t late = surf_work_add(t, M, 13);  // newer work does not hold it
	surf_work_done(t, M, a);
	CHECK(surf_work_over(t, 13, &w, 100));
	surf_work_done(t, M, late);
	w = (surf_work_wait) {0};  // some at the GPU and some not: a second for these, those to the end
	a = at_gpu(13);
	uint32_t b = surf_work_add(t, M, 13);
	CHECK(!surf_work_over(t, 13, &w, 0) && !surf_work_over(t, 13, &w, 2));
	surf_work_done(t, M, a);
	CHECK(surf_work_over(t, 13, &w, 2));
	surf_work_done(t, M, b);
	uint32_t s = surf_work_add(t, S, 13);  // backboardd's, until metalhostd has it and counts it itself
	w = (surf_work_wait) {0};
	CHECK(!surf_work_over(t, 13, &w, .5));
	a = at_gpu(13);
	CHECK(!surf_work_over(t, 13, &w, 1.5));
	surf_work_done(t, M, a);
	CHECK(surf_work_over(t, 13, &w, 1.5));
	surf_work_done(t, S, s);
	CHECK(surf_work_left(t, 13) == 0);
}
// backboardd always has the next one committed before the last is done: a Lock waits for those from before it only, and not
// for the second it would give to what never gets there. metalhostd's the same, whichever way they go.
static void never_idle_before(void)
{
	surf_work_wait w = {0};
	uint32_t s[4] = { surf_work_add(t, S, 17) };
	CHECK(!surf_work_over(t, 17, &w, 0));
	for (int k = 1; k < 4; k++) {
		s[k] = surf_work_add(t, S, 17);
		CHECK(!surf_work_over(t, 17, &w, .001));
		surf_work_done(t, S, s[k - 1]);
		CHECK(surf_work_over(t, 17, &w, .002) && w.given_up == 0);
		w = (surf_work_wait) {0};  // the next Lock
		CHECK(!surf_work_over(t, 17, &w, 0));
	}
	uint32_t a = surf_work_add(t, M, 17);
	surf_work_done(t, S, s[3]);
	CHECK(surf_work_over(t, 17, &w, .003));
	w = (surf_work_wait) {0};
	CHECK(!surf_work_over(t, 17, &w, 0));
	uint32_t b = surf_work_add(t, M, 17);
	a = surf_work_move(t, a, true);
	CHECK(!surf_work_over(t, 17, &w, .1));  // it waits for the GPU now
	b = surf_work_move(t, b, true);         // and b goes there after it, on the newer side
	surf_work_done(t, M, a);
	CHECK(surf_work_over(t, 17, &w, .2) && surf_work_left(t, 17) == 1);
	surf_work_done(t, M, b);
	surf_work_add(t, M, 17); surf_work_add(t, S, 17);
	w = (surf_work_wait) {0};
	CHECK(!surf_work_over(t, 17, &w, .9) && surf_work_over(t, 17, &w, 1) && w.given_up == 2);
	surf_work_clear(t, M);
}
// It was at the GPU when the Lock came, and is not any more: what it waits for failed, and only a program can signal now.
// The Lock still gives it its second.
static void back_from_the_gpu(void)
{
	surf_work_wait w = {0};
	uint32_t a = at_gpu(18), b = surf_work_add(t, M, 18);
	CHECK(!surf_work_over(t, 18, &w, 0));
	a = surf_work_move(t, a, false);
	surf_work_done(t, M, b);
	CHECK(!surf_work_over(t, 18, &w, .5) && surf_work_over(t, 18, &w, 1) && w.given_up == 1);
	surf_work_done(t, M, a);
	CHECK(surf_work_left(t, 18) == 0);
}
// Random work and Locks on one surface, against a list of what was committed, got to the GPU and was done when. A Lock is
// never over while work from before it is at the GPU, nor in its first second while any from before it is not done. And it
// waits no longer than it has to, whatever newer work is in flight: for what is not at the GPU, until what was there at its
// first poll has gone, and what came until the poll after that; then the same for what is at the GPU by then.
static void any_order(void)
{
	enum { WORK = 6000, LOCKS = 8 };
	static struct { uint32_t added; int gpu; bool done; } w[WORK];  // gpu: the step it got there, 0 not yet
	struct { bool on; surf_work_wait wait; int before, since, second, limit, seen, more, gpu, then; } l[LOCKS] = {0};
	int n = 0, early = 0, late = 0, over = 0, busy = 0, cut = 0, first = 0, quick = 0;
	srand(7);
	for (int step = 1; step < 90000 && n < WORK; step++) {
		int r = rand() % 20;
		while (first < n && w[first].done) first++;
		if (r < 3) {
			w[n].gpu = 0; w[n].done = false; w[n].added = surf_work_add(t, M, 12); n++;
		} else if (r < 9) {  // the oldest that is not there or one of the last few gets to the GPU
			int k = first;
			while (k < n && (w[k].gpu || w[k].done)) k++;
			if (rand() % 3) k = n - 1 - rand() % 6;
			if (k >= 0 && k < n && !w[k].gpu && !w[k].done) { w[k].added = surf_work_move(t, w[k].added, true); w[k].gpu = step; }
		} else if (r < 14) {  // one of the last few there is done, in any order; at least one stays in flight
			int k = n - 1 - rand() % 8, left = 0;
			for (int i = first; i < n; i++) left += !w[i].done;
			for (int i = first; i < n && left > 8; i++) if (!w[i].done && w[i].gpu) { k = i; break; }
			if (k >= 0 && left > 1 && !w[k].done && w[k].gpu) { w[k].done = true; surf_work_done(t, M, w[k].added); }
		} else if (r < 16) {
			int k = rand() % LOCKS;
			if (!l[k].on) { memset(&l[k], 0, sizeof(l[k])); l[k].on = true; l[k].before = n; l[k].since = step; l[k].second = rand() & 1 ? 15 : 2000; }  // steps
		} else for (int k = 0; k < LOCKS; k++) if (l[k].on) {
			int waited = step - l[k].since, open = 0, there = 0, then = 0, all = 0, seen = 0, more = 0, newer = 0;
			if (waited >= l[k].second && !l[k].limit) l[k].limit = step;
			if (!l[k].seen) l[k].seen = n + 1;
			for (int i = first; i < n; i++) if (!w[i].done && !w[i].gpu) {
				seen += i + 1 < l[k].seen; more += i + 1 < l[k].more; newer += i >= l[k].before;
			}
			// (the latest poll at which it begins to wait for the GPU only)
			if (!l[k].gpu && (l[k].limit || (l[k].more && more == 0))) l[k].gpu = step;
			if (!l[k].more && seen == 0) l[k].more = n + 1;
			for (int i = first; i < n; i++) if (!w[i].done) {
				if (i < l[k].before) { open++; there += w[i].gpu && (!l[k].limit || w[i].gpu < l[k].limit); }
				all += w[i].gpu && w[i].gpu < l[k].gpu;
				then += w[i].gpu && w[i].gpu < l[k].then;
			}
			bool is = surf_work_over(t, 12, &l[k].wait, (double) waited / l[k].second);
			early += is && (there || (open && !l[k].limit));
			late += !is && l[k].then && then == 0;
			if (!l[k].then && l[k].gpu && all == 0) l[k].then = step;
			if (is) { l[k].on = false; over++; busy += first < n; cut += open != 0; quick += !l[k].limit && newer; }
		}
	}
	CHECK(early == 0); CHECK(late == 0); CHECK(over > 500 && busy > 500 && cut > 10 && quick > 50);
	for (int i = 0; i < n; i++) if (!w[i].done) surf_work_done(t, M, w[i].added);
	CHECK(surf_work_left(t, 12) == 0);
}
static void living_keep_theirs(void)
{
	pid_t m = program(M, 7, 2), s = program(S, 7, 1);
	for (int i = 0; i < 1000; i++) if (surf_work_sweep(t, lock)) { CHECK(!"swept a living program"); break; }
	CHECK(surf_work_left(t, 7) == 3);
	end(s);  // backboardd ends: metalhostd's count stays
	CHECK(surf_work_sweep(t, lock) == 1u << S);
	CHECK(surf_work_left(t, 7) == 2);
	end(m);
	CHECK(surf_work_sweep(t, lock) == 3u);
	CHECK(surf_work_left(t, 7) == 0);
}
static void no_metalhostd_no_work(void)
{
	pid_t m = program(M, 8, 2), s = program(S, 9, 4);
	end(m);
	CHECK(surf_work_left(t, 8) == 2 && surf_work_before(t, 8) == 1 && surf_work_left(t, 9) == 4);
	CHECK(surf_work_sweep(t, lock) == 1u << M);  // simfb lives, but what it counted will not be done
	CHECK(surf_work_left(t, 8) == 0 && surf_work_left(t, 9) == 0);
	end(s);
}
static void next_one_starts_clean(void)
{
	pid_t m = program(M, 10, 3), s = program(S, 10, 1);
	end(m);
	m = program(M, 11, 1);  // nobody swept in between
	CHECK(surf_work_left(t, 10) == 0 && surf_work_left(t, 11) == 1);
	surf_work* again = surf_work_map(path);  // an iosurfaced that starts anew finds the counts as they are
	CHECK(again && surf_work_left(again, 11) == 1);
	munmap(again, sizeof(*again));
	end(m); end(s);
	surf_work_sweep(t, lock);
}
// two programs count up and down while iosurfaced sweeps all the time, and others start and end: nothing is lost or left
static void all_at_once(void)
{
	pid_t w[2];
	for (int k = 0; k < 2; k++) if (!(w[k] = fork())) {
		surf_work* mine = surf_work_map(path);
		if (!mine || !surf_work_begin(mine, path, k)) _exit(3);
		int lost = 0;
		for (double end = now() + .8; now() < end;) {
			uint32_t a = surf_work_add(mine, k, 20 + (uint32_t) k);
			lost += surf_work_left(mine, 20 + (uint32_t) k) != 1;
			if (k == M) a = surf_work_move(mine, a, true);
			lost += surf_work_left(mine, 20 + (uint32_t) k) != 1;
			surf_work_done(mine, k, a);
		}
		_exit(lost ? 5 : 0);
	}
	rest(20000);  // both have begun
	int left = 2, status, sweeps = 0;  // (they count for 0.8 s)
	while (left) {
		surf_work_sweep(t, lock); sweeps++;
		for (uint32_t s = 20; s < 22; s++) surf_work_over(t, s, &(surf_work_wait) {0}, 1);  // turned over all the time as well
		if (sweeps % 64 == 0) end(program(S, 30, 1));
		pid_t p = waitpid(-1, &status, WNOHANG);
		if (p == w[1] || p == w[0]) { left--; CHECK(WIFEXITED(status) && (WEXITSTATUS(status) == 0 || (p == w[1] && kill(w[0], 0) != 0))); }
	}
	CHECK(sweeps > 1000);
	surf_work_sweep(t, lock);
	CHECK(surf_work_left(t, 20) == 0 && surf_work_left(t, 21) == 0 && surf_work_left(t, 30) == 0);
}
static void old_table_is_grown(void)
{
	char name[600];
	snprintf(name, sizeof(name), "%s.old", path);
	int fd = open(name, O_RDWR | O_CREAT, 0600);
	uint32_t v = 9;
	CHECK(fd >= 0 && ftruncate(fd, SURF_WORK_N * 4) == 0 && pwrite(fd, &v, 4, 12) == 4);  // as before this header: one column
	close(fd);
	surf_work* o = surf_work_map(name);
	int l[2] = { surf_work_lock_file(name, M), surf_work_lock_file(name, S) };
	CHECK(o && surf_work_left(o, 3) == 9);
	CHECK(surf_work_sweep(o, l) == 3u && surf_work_left(o, 3) == 0);
	surf_work_add(o, S, SURF_WORK_N - 1);
	CHECK(surf_work_left(o, SURF_WORK_N - 1) == 1);
}
// New surfaces: none in the place of one that lives or that has work left, whatever ids have been given already
static void a_place_of_its_own(void)
{
	static uint32_t living[SURF_WORK_N], ids[SURF_WORK_N];
	uint32_t next = 1, n = 0;
	#define NEW() (ids[n] = surf_work_new_id(t, living, next), next = ids[n] + 1, living[ids[n] % SURF_WORK_N]++, ids[n++])
	for (uint32_t i = 1; i <= 8; i++) CHECK(NEW() == i);
	next = 7 + SURF_WORK_N;                     // 7 and 8 still live
	CHECK(NEW() == 9 + SURF_WORK_N);
	living[3]--;                                // 3 is gone, but a command buffer that uses it is not done
	uint32_t w = surf_work_add(t, M, 3);
	next = 3 + 2 * SURF_WORK_N;
	CHECK(NEW() == 10 + 2 * SURF_WORK_N);
	surf_work_done(t, M, w);
	next = 3 + 3 * SURF_WORK_N;
	CHECK(NEW() == 3 + 3 * SURF_WORK_N);
	next = 0xffffffffu;                         // the last id; there is no surface 0
	CHECK(NEW() == 0xffffffffu && next == 0 && NEW() == 11);
	next = 20;
	while (n < SURF_WORK_N) {                   // every place taken, one surface each
		uint32_t id = NEW();
		if (!id || living[id % SURF_WORK_N] != 1) { CHECK(!"two surfaces in a place"); break; }
	}
	CHECK(NEW() != 0);                          // one more has to share
	#undef NEW
	memset(living, 0, sizeof(living));
	CHECK(surf_work_new_id(NULL, living, 5) == 5);  // no table
}
int main(int argc, char** argv)
{
	if (argc < 2) return 2;
	snprintf(path, sizeof(path), "%s/table", argv[1]);
	alarm(60);
	t = surf_work_map(path);
	for (int p = 0; p < 2; p++) lock[p] = surf_work_lock_file(path, p);
	if (!t || lock[0] < 0 || lock[1] < 0) { printf("FAILED: no table in %s\n", argv[1]); return 1; }
	counts(); never_idle(); said_again(); asks_late(); cleared(); before_the_gpu(); never_idle_before(); back_from_the_gpu(); any_order(); living_keep_theirs(); no_metalhostd_no_work(); next_one_starts_clean(); all_at_once(); old_table_is_grown(); a_place_of_its_own();
	if (!bad) printf("ok\n");
	return bad != 0;
}
