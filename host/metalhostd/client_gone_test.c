// An app is killed with work on its way: what its end does to the surfaces it used, with real processes and a real mtlvk.
//   client_gone_test FOLDER MTLVK_SOCKET ROUNDS [forgets]
// metalhostd runs in a phone only, so the server here stands in for it: the headers it is made of (vkmtl_client.h,
// vkmtl_runs.h, vkmtl_proto.h, surf_work.h), used in the order vkmtl.m uses them, and a socket for each app where it has an
// XPC connection. The kernel ends both with the process. `forgets`: a server that takes no notice of an app's end.
// Each round has an app that is killed, one that lives, and Locks from processes of their own. Prints what fails; exit 1.
#define _GNU_SOURCE
#include "../iosurfaced/surf_work.h"
#include "vkmtl_client.h"
#include "vkmtl_proto.h"
#include "vkmtl_runs.h"
#include <poll.h>
#include <signal.h>
#include <stdio.h>
#include <sys/prctl.h>
#include <sys/socket.h>
#include <sys/un.h>
#include <sys/wait.h>
#include <time.h>

static char table[512], door[108];
static int bad;
#define CHECK(what) ((what) ? (void) 0 : (void) (bad++, printf("FAILED round %d, line %d: %s\n", round_, __LINE__, #what)))
static int round_;
static double now(void) { struct timespec s; clock_gettime(CLOCK_MONOTONIC, &s); return s.tv_sec + s.tv_nsec / 1e9; }
static void rest(int us) { struct timespec s = { us / 1000000, us % 1000000 * 1000L }; nanosleep(&s, NULL); }
// A process that ends with this one, also where this one gives up.
static pid_t starts_process(void)
{
	pid_t pid = fork();
	if (!pid) prctl(PR_SET_PDEATHSIG, SIGKILL);
	return pid;
}
static bool all(int fd, void* p, size_t n, bool out)
{
	for (ssize_t r; n; n -= (size_t) r, p = (char*) p + r) {
		r = out ? send(fd, p, n, MSG_NOSIGNAL) : read(fd, p, n);
		if (r <= 0) return false;
	}
	return true;
}
static int connected(const char* path)
{
	struct sockaddr_un a = { .sun_family = AF_UNIX };
	snprintf(a.sun_path, sizeof(a.sun_path), "%s", path);
	for (int i = 0; i < 1500; i++, rest(20000)) {  // a busy computer takes seconds to start the other side
		int s = socket(AF_UNIX, SOCK_STREAM | SOCK_CLOEXEC, 0);
		if (!connect(s, (struct sockaddr*) &a, sizeof(a))) return s;
		close(s);
	}
	printf("FAILED: nobody at %s\n", path);
	exit(1);
}

// ---- the server -----------------------------------------------------------------------------------------------------------
// What an app asks for. Answered with the number of the object, except COMMIT and SIGNAL; ENDED comes by itself.
enum { QUEUE, EVENT, ENQUEUE, COMMIT, SIGNAL, WORK, ENDED };
typedef struct { uint32_t what, surface; uint64_t queue, event, value, cb; } ask;  // COMMIT: surface 0, event 0: none. cb: from ENQUEUE
typedef struct { vkmtl_queue order; runs_queue runs; uint64_t id; } queue;
typedef struct event { struct event* next; uint64_t id; runs_event runs; } event;
typedef struct cb {
	struct cb* next;
	vkmtl_turn turn; runs_cb runs; runs_point point;
	queue* q;
	uint64_t id, event, value;
	uint32_t surface, count;  // where it is counted, 0: nowhere
	bool counted, heavy, refused;
	int app;
} cb;
static surf_work* counts;
static runs_list runs;
static pthread_mutex_t runs_lock = PTHREAD_MUTEX_INITIALIZER, list_lock = PTHREAD_MUTEX_INITIALIZER, send_lock = PTHREAD_MUTEX_INITIALIZER;
static cb* inflight;
static event* events;
static int renderer;
static bool abandons, forgets;
static _Atomic uint64_t last_id = 1;
#ifndef HEAVY_FILLS
#define HEAVY_FILLS 6  // enough for the CPU driver; a GPU that fills 100 GB/s and more needs some 240 to be busy as long
#endif
enum { HEAVY = 900001, HEAVY_BYTES = 256 << 20 };  // the buffer that keeps the GPU busy

static void tell(uint32_t op, uint64_t seq, const void* p, uint32_t n)
{
	vkmtl_hdr h = { op, n, seq };
	pthread_mutex_lock(&send_lock);
	if (!all(renderer, &h, sizeof(h), true) || !all(renderer, (void*) p, n, true)) { printf("FAILED: mtlvk is gone\n"); fflush(stdout); _exit(1); }
	pthread_mutex_unlock(&send_lock);
}
static void surfaces_move(void)  // vk_surfaces_move
{
	for (runs_cb* c = runs.first; c; c = c->next) {
		cb* b = c->of;
		if (b->counted) b->count = surf_work_move(counts, b->count, c->runs);
	}
}
static void ended(uint64_t id, uint32_t status)  // vk_cb_done, finishWithStatus:
{
	pthread_mutex_lock(&list_lock);
	cb** at = &inflight;
	while (*at && (*at)->id != id) at = &(*at)->next;
	cb* b = *at;
	if (b) *at = b->next;
	pthread_mutex_unlock(&list_lock);
	if (!b) { printf("FAILED: command buffer %llu ended twice\n", (unsigned long long) id); fflush(stdout); _exit(1); }
	pthread_mutex_lock(&runs_lock);
	if (b->counted) surf_work_done(counts, SURF_WORK_METALHOSTD, b->count);
	if (runs_done(&runs, &b->runs, status == 4)) surfaces_move();
	pthread_mutex_unlock(&runs_lock);
	ask a = { .what = ENDED, .cb = id, .value = status };
	all(b->app, &a, sizeof(a), true);  // (nobody may be there)
	// (it and its queue stay: this program ends soon)
}
static void put(cb* b)  // vkSend
{
	if (b->refused) { ended(b->id, 5); return; }
	pthread_mutex_lock(&runs_lock);
	b->runs.queue = &b->q->runs; b->runs.of = b;
	runs_sent(&runs, &b->runs);
	surfaces_move();
	pthread_mutex_unlock(&runs_lock);
	struct { uint64_t queue, cb; uint32_t count, pad; uint32_t body[HEAVY_FILLS * 10 + 6]; } m = { b->q->id, b->id, 0, 0, {0} };
	uint32_t* p = m.body;
	if (b->event) { uint64_t e[2] = { b->event, b->value }; *p++ = VKMTL_C_WAIT; *p++ = 16; memcpy(p, e, 16); p += 4; m.count++; }
	for (int i = 0; b->heavy && i < HEAVY_FILLS; i++) {
		uint64_t f[3] = { HEAVY, 0, HEAVY_BYTES };
		*p++ = VKMTL_C_FILL; *p++ = 32; memcpy(p, f, 24); p += 6; *p++ = (uint32_t) i; *p++ = 0; m.count++;
	}
	tell(VKMTL_CB_COMMIT, 0, &m, (uint32_t) ((char*) p - (char*) &m));
}
static void flush(queue* q)
{
	pthread_mutex_lock(&q->order.lock);
	bool drop;
	for (vkmtl_turn* t; (t = vkmtl_turn_next(&q->order, &drop));) {
		cb* b = t->of;
		if (drop) b->refused = true;
		put(b);
	}
	pthread_mutex_unlock(&q->order.lock);
}
static void enqueue(cb* b)
{
	pthread_mutex_lock(&b->q->order.lock);
	b->turn.of = b;
	vkmtl_turn_take(&b->q->order, &b->turn);
	pthread_mutex_unlock(&b->q->order.lock);
}
static void commit(cb* b, const ask* a, event* e)
{
	b->event = a->event; b->value = a->value; b->heavy = a->what == WORK;
	if (e) { b->point = (runs_point) { &e->runs, a->value, false }; b->runs.points = &b->point; b->runs.n = b->runs.waits = 1; }
	pthread_mutex_lock(&list_lock);
	b->next = inflight; inflight = b;
	pthread_mutex_unlock(&list_lock);
	if (a->surface) {
		pthread_mutex_lock(&runs_lock);
		b->count = surf_work_add(counts, SURF_WORK_METALHOSTD, a->surface); b->counted = true;
		pthread_mutex_unlock(&runs_lock);
	}
	enqueue(b);
	pthread_mutex_lock(&b->q->order.lock);
	b->turn.ready = true;
	pthread_mutex_unlock(&b->q->order.lock);
	flush(b->q);
}
static void drop(void* of)  // vk_queue_drop
{
	queue* q = of;
	flush(q);
	if (abandons) tell(VKMTL_QUEUE_ABANDON, 0, &q->id, 8);
}
static void* app(void* x)  // the handler of one app's connection
{
	int fd = (int) (size_t) x;
	vkmtl_client* client = vkmtl_client_new();
	queue* queues[8]; cb* waiting[256];
	int nq = 0, nw = 0;
	for (ask a; all(fd, &a, sizeof(a), false);) {
		uint64_t id = ++last_id;
		if (a.what == QUEUE) {
			queue* q = queues[nq++] = calloc(1, sizeof(*q));
			q->id = id;
			vkmtl_queue_begin(&q->order, client, q);
			tell(VKMTL_QUEUE_NEW, 0, &id, 8);
		} else if (a.what == EVENT) {
			uint64_t p[2] = { id, 1 };
			event* e = calloc(1, sizeof(*e));
			e->id = id;
			pthread_mutex_lock(&list_lock);
			e->next = events; events = e;
			pthread_mutex_unlock(&list_lock);
			tell(VKMTL_EVENT_NEW, 0, p, 16);
		} else if (a.what == SIGNAL) {
			uint64_t p[2] = { a.event, a.value };
			tell(VKMTL_EVENT_SET, 0, p, 16);
			pthread_mutex_lock(&list_lock);
			event* e = events;
			while (e->id != a.event) e = e->next;
			pthread_mutex_unlock(&list_lock);
			pthread_mutex_lock(&runs_lock);
			if (runs_set(&runs, &e->runs, a.value)) surfaces_move();
			pthread_mutex_unlock(&runs_lock);
		} else {
			cb* b = NULL;
			for (int i = 0; a.cb && i < nw; i++) if (waiting[i]->id == a.cb) b = waiting[i];
			if (!b) {
				b = calloc(1, sizeof(*b));
				b->id = id; b->app = fd;
				for (int i = 0; i < nq; i++) if (queues[i]->id == a.queue) b->q = queues[i];
			}
			if (a.what == ENQUEUE) { enqueue(b); waiting[nw++] = b; }
			else {
				pthread_mutex_lock(&list_lock);
				event* e = events;
				while (e && e->id != a.event) e = e->next;
				pthread_mutex_unlock(&list_lock);
				commit(b, &a, e);
			}
			id = b->id;
		}
		ask r = { .what = a.what, .cb = id };
		if (a.what != SIGNAL && !all(fd, &r, sizeof(r), true)) break;
	}
	if (!forgets) vkmtl_client_end(client, drop);
	return NULL;
}
static void* answers(void* x)
{
	static char p[1 << 16];
	for (vkmtl_hdr h; all(renderer, &h, sizeof(h), false) && h.size <= sizeof(p) && all(renderer, p, h.size, false);) {
		uint64_t id; uint32_t status;
		memcpy(&id, p, 8); memcpy(&status, p + 8, 4);
		if (h.op == VKMTL_EV_CB_DONE) ended(id, status);
	}
	return x;
}
static void server(const char* socket_path)
{
	signal(SIGPIPE, SIG_IGN);
	counts = surf_work_map(table);
	if (!counts || !surf_work_begin(counts, table, SURF_WORK_METALHOSTD)) _exit(3);
	renderer = connected(socket_path);
	uint32_t hello[2] = { VKMTL_VERSION, (uint32_t) getpid() }, len, features = 0;
	vkmtl_hdr h;
	char p[4096];
	tell(VKMTL_HELLO, 1, hello, 8);
	if (!all(renderer, &h, sizeof(h), false) || h.size > sizeof(p) || !all(renderer, p, h.size, false)) _exit(4);
	memcpy(&len, p + 28, 4); memcpy(&features, p + 32 + len, 4);
	abandons = features & VKMTL_FEATURE_QUEUE_ABANDON;
	printf("mtlvk %s\n", abandons ? "drops an abandoned queue's work" : "does not know VKMTL_QUEUE_ABANDON");
	struct { uint64_t id, length, options, off; uint32_t fd, shared; } b = { HEAVY, HEAVY_BYTES, 0, 0, 0, 1 };
	tell(VKMTL_BUF_NEW, 2, &b, sizeof(b));
	int32_t status = -1;
	if (!all(renderer, &h, sizeof(h), false) || h.size > sizeof(p) || !all(renderer, p, h.size, false)) _exit(4);
	memcpy(&status, p, 4);
	if (status) { printf("FAILED: no buffer\n"); fflush(stdout); _exit(1); }
	pthread_t t;
	pthread_create(&t, NULL, answers, NULL);
	struct sockaddr_un a = { .sun_family = AF_UNIX };
	snprintf(a.sun_path, sizeof(a.sun_path), "%s", door);
	int l = socket(AF_UNIX, SOCK_STREAM | SOCK_CLOEXEC, 0);
	if (bind(l, (struct sockaddr*) &a, sizeof(a)) || listen(l, 16)) _exit(5);
	fflush(stdout);
	for (int fd; (fd = accept4(l, NULL, NULL, SOCK_CLOEXEC)) >= 0;) pthread_create(&t, NULL, app, (void*) (size_t) fd);
	_exit(6);
}

// ---- the apps and the readers --------------------------------------------------------------------------------------------
static int endings;  // how many ENDED `asks` read on its way
static uint64_t asks(int fd, ask a)
{
	if (!all(fd, &a, sizeof(a), true)) _exit(7);
	if (a.what == SIGNAL) return 0;
	for (ask r;;) {
		if (!all(fd, &r, sizeof(r), false)) _exit(8);
		if (r.what != ENDED) return r.cb;
		endings++;
	}
}
// the next command buffer that ends: its number and status
static bool ends(int fd, ask* r, double patience)
{
	struct pollfd p = { fd, POLLIN, 0 };
	return poll(&p, 1, (int) (patience * 1000)) == 1 && all(fd, r, sizeof(*r), false) && r->what == ENDED;
}
enum { HIS = 7, SAME_PLACE = HIS + SURF_WORK_N, BEHIND = 8, LIVES = 9, AT_GPU = 10 };  // surfaces
typedef enum { WAITS, MANY, WORKS } what_it_does;
// An app that has committed its work and stays until it is killed. WAITS: a command buffer that waits for an event, one behind
// it, one enqueued and never committed and one committed behind that, on two queues. MANY: 100 behind an event. WORKS: work
// at the GPU for a while, and behind it a command buffer that waits.
static pid_t starts(what_it_does what)
{
	int p[2];
	char c;
	if (pipe(p)) exit(2);
	pid_t pid = starts_process();
	if (!pid) {
		int s = connected(door);
		uint64_t q = asks(s, (ask) { QUEUE }), r = asks(s, (ask) { QUEUE }), e = asks(s, (ask) { EVENT });
		if (what == WORKS) asks(s, (ask) { WORK, .queue = q, .surface = AT_GPU });
		asks(s, (ask) { COMMIT, .queue = q, .event = e, .value = 1, .surface = HIS });
		for (int i = 0; i < (what == MANY ? 100 : 1); i++) asks(s, (ask) { COMMIT, .queue = q, .surface = BEHIND });
		asks(s, (ask) { ENQUEUE, .queue = r });
		asks(s, (ask) { COMMIT, .queue = r, .surface = HIS });
		if (write(p[1], "", 1) != 1) _exit(9);
		for (;;) pause();
	}
	close(p[1]);
	if (read(p[0], &c, 1) != 1) { printf("FAILED: an app did not start\n"); exit(1); }
	close(p[0]);
	return pid;
}
typedef struct { pid_t pid; int fd; double begun; } reader;
// iosurfaced's answer to a Lock, in a process of its own: how long it took (lockPoll)
static reader locks(uint32_t surface)
{
	int p[2];
	if (pipe(p)) exit(2);
	reader r = { .begun = now() };
	if (!(r.pid = starts_process())) {
		surf_work* t = surf_work_map(table);
		surf_work_wait w = {0};
		double waited = 0;
		while (t && surf_work_left(t, surface) && !surf_work_over(t, surface, &w, waited)) {
			rest(waited / 10 < .0005 ? 500 : waited / 10 > .02 ? 20000 : (int) (waited * 1e5));
			waited = now() - r.begun;
		}
		waited = now() - r.begun;
		_exit(!t || write(p[1], &waited, sizeof(waited)) != sizeof(waited));
	}
	close(p[1]);
	r.fd = p[0];
	return r;
}
static double answered(reader r)
{
	double t = 1e9;
	if (read(r.fd, &t, sizeof(t)) != sizeof(t)) t = 1e9;
	close(r.fd);
	waitpid(r.pid, NULL, 0);
	return t;
}
static int smaller(const void* a, const void* b) { double x = *(const double*) a, y = *(const double*) b; return (x > y) - (x < y); }

int main(int argc, char** argv)
{
	if (argc < 4) return 2;
	enum { MOST = 1000 };
	static double took[3 * MOST];
	int rounds = atoi(argv[3]), n = 0, at_gpu = 0;
	if (rounds > MOST) return 2;
	forgets = argc > 4 && !strcmp(argv[4], "forgets");
	snprintf(table, sizeof(table), "%s/table", argv[1]);
	snprintf(door, sizeof(door), "%s/door", argv[1]);
	setvbuf(stdout, NULL, _IOLBF, 0);
	alarm(60 + (unsigned) rounds);
	pid_t metalhostd = starts_process();
	if (!metalhostd) server(argv[2]);
	surf_work* t = surf_work_map(table);
	int s = connected(door);  // the app that lives: one queue, and an event of its own
	uint64_t q = asks(s, (ask) { QUEUE }), e = asks(s, (ask) { EVENT });
	for (round_ = 1; t && round_ <= rounds && bad < 10; round_++) {
		what_it_does what = round_ % 20 == 0 ? WORKS : round_ % 5 == 0 ? MANY : WAITS;
		asks(s, (ask) { COMMIT, .queue = q, .event = e, .value = (uint64_t) round_, .surface = LIVES });
		pid_t dies = starts(what);
		CHECK(surf_work_left(t, HIS) == 2 && surf_work_left(t, BEHIND) == (what == MANY ? 100 : 1) && surf_work_left(t, LIVES) == 1);
		bool busy = false;
		if (what == WORKS) { rest(30000); busy = surf_work_left(t, AT_GPU) == 1; }
		reader before = locks(HIS);  // it waits when the app is killed
		rest(2000);
		kill(dies, SIGKILL);
		reader his = locks(HIS), same = locks(SAME_PLACE), behind = locks(BEHIND), gpu = locks(AT_GPU);
		double it = answered(gpu), a = answered(his), b = answered(same), c = answered(before), d = answered(behind);
		if (what == WORKS) {
			// the GPU's work is not cut off: the Lock of its surface is answered when that is done, and the command buffers
			// behind it end in their queue's order, after it
			CHECK(it < 60 && surf_work_left(t, AT_GPU) == 0);
			at_gpu += busy && it > .05;
			for (int i = 0; i < 500 && surf_work_left(t, HIS) + surf_work_left(t, BEHIND); i++) rest(1000);
		} else {
			took[n++] = a; took[n++] = b; took[n++] = d;
			CHECK(it < .5 && a < .5 && b < .5 && c < .5 && d < .5);
		}
		// each surface has had its Lock: a hundred command buffers end one after the other, and only it waits for the last
		CHECK(surf_work_left(t, HIS) == 0 && surf_work_left(t, SAME_PLACE) == 0 && surf_work_left(t, BEHIND) == 0);
		waitpid(dies, NULL, 0);
		ask r;  // the other app's command buffer is still there, and is done once its event is signalled
		CHECK(surf_work_left(t, LIVES) == 1 && !ends(s, &r, 0));
		asks(s, (ask) { SIGNAL, .event = e, .value = (uint64_t) round_ });
		CHECK(ends(s, &r, 20) && r.value == 4 && endings == 0);
		CHECK(surf_work_left(t, LIVES) == 0);
	}
	int status;
	CHECK(waitpid(metalhostd, &status, WNOHANG) == 0);
	kill(metalhostd, SIGKILL);
	CHECK(rounds < 20 || at_gpu > 0);
	qsort(took, (size_t) n, sizeof(*took), smaller);
	if (n) printf("%d kills; Locks after them: median %.1f ms, longest %.1f ms; %d with work at the GPU, which was waited for\n",
		round_ - 1, took[n / 2] * 1e3, took[n - 1] * 1e3, at_gpu);
	if (!bad) printf("ok\n");
	return bad != 0;
}
