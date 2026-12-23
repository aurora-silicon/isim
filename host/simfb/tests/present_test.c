// simfb.c itself on a Linux host: frames from a render server, viewers at its socket, and a GPU that is done with a frame when
// the test says so, or never. host.h stands in for Apple's libraries and for the clock: every run is the same.
#include <math.h>
#include <sys/wait.h>
#include "../simfb.c"

#define W 64
#define H 128
#define WORDS (W * H)
static SFBSwapchainRef chain;
static IOSurfaceRef surfaces[3];
static uint32_t drawn;
static uint64_t drawn_at[4096];
static double longest_hold;   // how long SwapBegin held the render server, at most
static unsigned bad;
#define CHECK(ok, ...) do { if (!(ok)) { bad++; printf("  WRONG: "); } else printf("  "); printf(__VA_ARGS__); printf("\n"); fflush(stdout); } while (0)

static double ms_since(uint64_t t) { return (now_ns() - t) / 1e6; }
static void sleep_until(uint64_t t) { host_wait(host_at, &t); }
static void sleep_ms(double ms) { sleep_until(now_ns() + (uint64_t)(ms * 1e6)); }

// --- the GPU: done with each command buffer some time after its commit, in a task of its own

static bool one_by_one;
static uint64_t busy_until;
static struct { id cb; uint64_t at; uint32_t number; } gpu[64];
static unsigned gpu_n;
static uint64_t gpu_due(void* arg) {
	(void)arg;
	uint64_t first = NEVER;
	for (unsigned i = 0; i < gpu_n; i++) if (gpu[i].at < first) first = gpu[i].at;
	return first;
}
static void gpu_task(void* arg) {
	(void)arg;
	for (;;) {
		host_wait(gpu_due, NULL);
		unsigned i = 0;
		while (i < gpu_n && gpu[i].at > host_now) i++;
		id cb = gpu[i].cb;
		for (int k = 0; k < WORDS; k++) cb->target->px[k] = gpu[i].number;   // the picture is there only now
		memmove(&gpu[i], &gpu[i + 1], (--gpu_n - i) * sizeof(gpu[0]));
		host_finish(cb);
	}
}
static void finish_the_stuck(uint32_t from) {   // from this frame on
	for (unsigned i = 0; i < gpu_n; i++) if (gpu[i].at == NEVER && gpu[i].number >= from) gpu[i].at = 0;
}

// One frame as the render server makes it: its command buffer, with work that takes so long (ns, or NEVER), then the present.
static IOSurfaceRef draw(uint64_t work) {
	IOSurfaceRef s = surfaces[++drawn % 3];
	drawn_at[drawn % 4096] = now_ns();
	struct objc_object pass = { .isa = &host_pass, .target = s };
	id cb = host_new_command_buffer();
	((id (*)(id, SEL, id))method_getImplementation(class_getInstanceMethod(cb->isa, "renderCommandEncoderWithDescriptor:")))(cb, "renderCommandEncoderWithDescriptor:", &pass);
	((void (*)(id, SEL))method_getImplementation(class_getInstanceMethod(cb->isa, "commit")))(cb, "commit");
	assert(gpu_n < 64);
	gpu[gpu_n].cb = cb, gpu[gpu_n].number = drawn, gpu[gpu_n++].at = work == NEVER ? NEVER : (busy_until = (one_by_one && busy_until > now_ns() ? busy_until : now_ns()) + work);
	return s;
}
static void begin(void) {
	uint64_t begun = now_ns();
	SFBSwapchainSwapBegin(chain, 0, NULL);
	if (ms_since(begun) > longest_hold) longest_hold = ms_since(begun);
}
static void submit(IOSurfaceRef s) {
	SFBSwapchainSwapAddSurface(chain, s, 0, 0, NULL, (CGRect) { 0 }, (CGRect) { 0 });
	SFBSwapchainSwapSubmit(chain, NULL);
}
static void present(uint64_t work) { begin(); submit(draw(work)); }
// `ms` of an app that draws at 60 frames a second, or as fast as SwapBegin lets it
static void animate(double ms, uint64_t work) {
	uint64_t t0 = now_ns(), next = t0;
	while (ms_since(t0) < ms) {
		present(work);
		next = next + 16666667 > now_ns() ? next + 16666667 : now_ns();
		sleep_until(next);
	}
}

static uint64_t bits;
static double any(void) { bits ^= bits << 13, bits ^= bits >> 7, bits ^= bits << 17; return (double)(bits >> 11) / 9007199254740992.0; }

// --- a viewer: takes the surfaces, gives each frame back when the next one comes, notes when they came

#define MOST 4096
struct viewer { int fd; struct host_task* task; bool reports /* when the display showed a frame */, surface[16], strange; unsigned n;
	uint64_t refresh, deadline;         // its display, if it has one: the period, and when it takes a frame next
	unsigned coming, there, shown;      // the frame the viewer will commit, the one the display will take, and the one it shows: 1 + their places in what follows
	uint64_t commit[MOST];
	unsigned taken_n; struct { uint64_t at; uint32_t picture; } taken[MOST];
	 uint64_t at[MOST], seq[MOST]; uint32_t sid[MOST], picture[MOST]; bool finished[MOST]; };
static bool report(struct viewer* v, uint32_t sid, uint64_t seq) {
	dmabuf_msg m = { .op = DMABUF_OP_SHOWN, .sid = sid, .f0 = seq, .f1 = 9000000, .width = 1000000, .height = 16666667 };
	return send(v->fd, &m, sizeof(m), MSG_NOSIGNAL) == sizeof(m);
}
#define LEAD 6600000   // ns from a deadline to the refresh
static uint64_t viewer_due(void* arg) {
	struct viewer* v = arg;
	uint64_t first = v->shown ? v->deadline - v->refresh + LEAD : v->there ? v->deadline : NEVER;
	if (v->coming && v->commit[v->coming - 1] < first) first = v->commit[v->coming - 1];
	return host_readable(v->fd) ? 0 : first;
}
// The compositor takes the newest frame at each deadline, and the viewer hears of it when it is on the screen.
static bool screen(struct viewer* v) {
	if (v->shown && host_now >= v->deadline - v->refresh + LEAD) {
		unsigned i = v->shown - 1;
		dmabuf_msg m = { .op = DMABUF_OP_SHOWN, .sid = v->sid[i], .f0 = v->seq[i], .f1 = v->deadline - v->refresh + LEAD - v->at[i] - 1500000 + (uint64_t)(any() * 3e6),   // (told inexactly)
			.width = (uint32_t)(v->commit[i] - v->at[i]), .height = (uint32_t)v->refresh };
		v->shown = 0;
		if (send(v->fd, &m, sizeof(m), MSG_NOSIGNAL) != sizeof(m)) return false;
	}
	for (;;) {
		bool commits = v->coming && v->commit[v->coming - 1] <= host_now;
		if (host_now >= v->deadline && !(commits && v->commit[v->coming - 1] <= v->deadline)) {
			if (v->there) v->taken[v->taken_n].at = v->deadline, v->taken[v->taken_n++].picture = v->picture[v->there - 1], v->shown = v->there, v->there = 0;
			v->deadline += v->refresh;
		} else if (commits) v->there = v->coming, v->coming = 0;
		else return true;
	}
}
static void viewer_task(void* arg) {
	struct viewer* v = arg;
	uint32_t held = 0;
	uint64_t held_seq = 0;
	for (;;) {
		dmabuf_msg m;
		struct iovec iov = { &m, sizeof(m) };
		union { struct cmsghdr c; char buf[CMSG_SPACE(sizeof(int))]; } u;
		struct msghdr h = { .msg_iov = &iov, .msg_iovlen = 1, .msg_control = u.buf, .msg_controllen = sizeof(u.buf) };
		host_wait(viewer_due, v);
		if (v->refresh && !screen(v)) return;
		if (!host_readable(v->fd)) continue;
		if (recvmsg(v->fd, &h, MSG_WAITALL) != sizeof(m)) return;
		struct cmsghdr* c = CMSG_FIRSTHDR(&h);
		if (m.op == DMABUF_OP_SURFACE) {
			if (!c || m.sid >= 16) { v->strange = true; continue; }
			int fd;
			memcpy(&fd, CMSG_DATA(c), sizeof(fd));
			close(fd);
			v->surface[m.sid] = true;
		} else if (m.op == DMABUF_OP_FRAME) {
			if (m.sid >= 16 || !v->surface[m.sid] || v->n == MOST) { v->strange = true; continue; }
			const uint32_t* px = host_surfaces[m.sid - 1]->px;
			v->picture[v->n] = px[0] == px[WORDS - 1] ? px[0] : 0;   // the number of the frame that is in it
			v->at[v->n] = now_ns(), v->sid[v->n] = m.sid, v->finished[v->n] = !host_surfaces[m.sid - 1]->work, v->seq[v->n] = m.f0, v->n++;
			dmabuf_msg back = { .op = DMABUF_OP_RELEASE, .sid = held, .f0 = held_seq };
			if (held && send(v->fd, &back, sizeof(back), MSG_NOSIGNAL) != sizeof(back)) return;
			held = m.sid, held_seq = m.f0;
			if (v->refresh) v->coming = v->n, v->commit[v->n - 1] = v->at[v->n - 1] + 20000 + (uint64_t)(any() * 1e6);   // it takes up to 1 ms
			if (v->reports && !report(v, m.sid, m.f0)) return;
		} else v->strange = true;
	}
}
static struct viewer* viewer_at(bool reports, uint64_t refresh, uint64_t deadline) {
	struct viewer* v = calloc(1, sizeof(*v));
	v->refresh = refresh, v->deadline = deadline;
	struct sockaddr_un a = { .sun_family = AF_UNIX };
	snprintf(a.sun_path, sizeof(a.sun_path), "%s", getenv("SIMFB_DMABUF_SOCK"));
	v->reports = reports;
	v->fd = socket(AF_UNIX, SOCK_STREAM, 0);
	while (connect(v->fd, (struct sockaddr*)&a, sizeof(a)) != 0) sleep_ms(1);   // simfb makes it at its first frame
	dmabuf_msg hello = { .op = DMABUF_OP_HELLO, .f0 = 1 };
	assert(send(v->fd, &hello, sizeof(hello), 0) == sizeof(hello));
	v->task = host_start(viewer_task, v);
	return v;
}
static struct viewer* viewer(bool reports) { return viewer_at(reports, 0, 0); }
static bool gone(struct viewer* v) {
	shutdown(v->fd, SHUT_RDWR);
	host_wait(host_end, v->task);
	close(v->fd);
	bool ok = !v->strange;
	free(v);
	return ok;
}
static void leave(struct viewer* v) { CHECK(gone(v), "a viewer that left had only got surfaces with their files, and frames of those"); }
// ms from t until the viewer has a frame that came after it; `most` if there is none by then
static double first_after(struct viewer* v, uint64_t t, double most) {
	for (unsigned i = 0; ms_since(t) < most; ) {
		if (i < v->n) { if (v->at[i++] > t) return (v->at[i - 1] - t) / 1e6; }
		else sleep_ms(0.5);
	}
	return most;
}
// the longest time without a frame from t on, and how many came
static double longest_gap(struct viewer* v, uint64_t t, unsigned* came) {
	uint64_t last = t, now = now_ns(), longest = 0;
	*came = 0;
	for (unsigned i = 0; i < v->n; i++) {
		if (v->at[i] < t) continue;
		if (v->at[i] - last > longest) longest = v->at[i] - last;
		last = v->at[i], ++*came;
	}
	return (now - last > longest ? now - last : longest) / 1e6;
}
static double shortest_gap(struct viewer* v, uint64_t t) {
	uint64_t least = NEVER;
	for (unsigned i = 1; i < v->n; i++) if (v->at[i - 1] >= t && v->at[i] - v->at[i - 1] < least) least = v->at[i] - v->at[i - 1];
	return least / 1e6;
}
// The frames drawn from t on were shown, once each. (One more or less: the last may be on its way, one from before t come after it.)
static bool shown_all(unsigned came, uint64_t t) {
	unsigned made = 0;
	for (uint32_t i = 1; i <= drawn; i++) made += drawn_at[i] >= t;
	return came + 1 >= made && came <= made + 1;
}
static uint32_t last_picture(struct viewer* v) { return v->picture[v->n - 1]; }
static uint32_t ring_picture(void) {   // the number in the ring's latest frame: its first word, 0 if the others differ
	struct ring_hdr* r = disps[0].ring;
	if (!r) return 0;
	atomic_store(&r->want_ns, wall_ns() + 3000000000ull);   // as its readers do
	sleep_ms(60);
	const uint32_t* px = (uint32_t*)((char*)r + RING_HDR + atomic_load(&r->latest) * disps[0].ring_slot_bytes);
	for (int i = 1; i < WORDS; i++) if (px[i] != px[0]) return 0;
	return px[0];
}

static uint64_t reporting(void) {   // the viewer (they are numbered from 1) whose reports of the display count
	pthread_mutex_lock(&gpu_lock);
	uint64_t id = disps[0].glass_viewer;
	pthread_mutex_unlock(&gpu_lock);
	return id;
}

// Command buffers that are lost, or late, while the GPU goes on
static void lost(void) {
	unsigned came;
	printf("every frame's GPU work takes 5 ms\n");
	animate(200, 5000000);
	uint64_t t0 = now_ns();
	struct viewer* a = viewer(true);
	double first = first_after(a, t0, 5000);
	CHECK(first < 1, "a viewer has its first frame after %.1f ms", first);
	animate(50, 5000000);
	struct viewer* b = viewer(true);
	t0 = now_ns();
	animate(1000, 5000000);
	double gap = longest_gap(a, t0, &came);
	CHECK(came == 60 && gap < 16.8, "%u frames in a second, %.1f ms at most between two", came, gap);
	CHECK(host_youngest_ns == UINT64_MAX, "none was sent before its work was done");
	sleep_until(now_ns() + 100000000);
	assert(report(b, b->sid[b->n - 1], b->seq[b->n - 1]));   // the last to say so is the second viewer
	sleep_until(now_ns() + 100000000);
	CHECK(reporting() == 1, "two viewers say when the display showed a frame: number %llu counts, the first", (unsigned long long)reporting());

	printf("one frame's work never finishes, and the app goes on\n");
	a->reports = false;
	uint64_t stuck = now_ns();
	present(NEVER);
	animate(3000, 5000000);
	gap = longest_gap(a, stuck, &came);
	CHECK(gap < 1017, "%.0f ms at most between two frames (simfb waits 1 s for work)", gap);
	gap = longest_gap(a, stuck + 1050000000, &came);
	CHECK(shown_all(came, stuck + 1050000000) && gap < 16.8, "after that %u frames in 1.95 s, %.1f ms at most between two", came, gap);
	CHECK(host_youngest_ns >= 1000000000, "no frame was sent unfinished whose work was younger than 1 s");
	CHECK(reporting() == 2, "the first viewer has reported no frame for 3 s: number %llu counts", (unsigned long long)reporting());
	leave(b);
	for (t0 = now_ns(); reporting() == 2 && ms_since(t0) < 2000; ) sleep_ms(1);   // simfb hears of it soon
	CHECK(reporting() != 2, "it left: its reports count no more");
	t0 = now_ns();
	b = viewer(false);
	animate(200, 5000000);
	first = first_after(b, t0, 5000);
	CHECK(first < 1, "another viewer has its first frame after %.1f ms", first);
	leave(b);
	animate(200, 5000000);
	uint32_t shown = ring_picture();
	CHECK(shown == drawn, "the last picture is there for a screenshot (%u of %u)", shown, drawn);

	printf("the lost work is still out, and every frame's takes 2 or 12 ms\n");
	t0 = now_ns();
	for (unsigned i = 1; i <= 60; i++) present(i % 2 ? 2000000 : 12000000), sleep_until(t0 + i * 16666667ull);
	gap = longest_gap(a, t0 + 200000000, &came);
	double least = shortest_gap(a, t0 + 200000000);
	CHECK(shown_all(came, t0 + 200000000) && gap < 16.8 && least > 16.5, "the viewer gets them evenly: %u frames, %.1f to %.1f ms between two", came, least, gap);

	printf("after that a frame whose work takes 1.4 s, and nothing more\n");
	sleep_until(now_ns() + 100000000);
	t0 = now_ns();
	present(1400000000);
	first = first_after(a, t0, 5000);
	CHECK(first >= 1000 && first < 1001, "the viewer has it after %.0f ms, unfinished", first);
	sleep_until(t0 + 1410000000);
	shown = ring_picture();
	CHECK(last_picture(a) == drawn && shown == drawn, "then the finished one: picture %u, and %u in the ring, of %u", last_picture(a), shown, drawn);

	printf("late work of an older frame comes when a newer one is about to be shown\n");
	finish_the_stuck(0);
	uint32_t late = drawn + 1;
	t0 = now_ns();
	present(NEVER);
	sleep_until(t0 + 850000000);
	dispatch_async(dump_q, ^{ sleep_until(t0 + 1150000000); });   // simfb's queue is busy, before the watchdog comes
	sleep_until(t0 + 1075000000);
	dispatch_async(dump_q, ^{ sleep_until(t0 + 1500000000); });   // and after it: its copy waits
	sleep_until(t0 + 1300000000);
	finish_the_stuck(late);
	sleep_until(t0 + 1375000000);
	present(0);   // takes the place of that copy
	sleep_until(t0 + 1700000000);
	shown = ring_picture();
	CHECK(last_picture(a) == drawn && shown == drawn, "the newer one is the last: picture %u, and %u in the ring, of %u", last_picture(a), shown, drawn);

	printf("late work of an older frame comes while a newer one waits for its own\n");
	late = drawn + 1;
	t0 = now_ns();
	present(NEVER);
	sleep_until(t0 + 1100000000);
	present(300000000);
	unsigned had = a->n;
	sleep_until(t0 + 1200000000);
	finish_the_stuck(late);
	sleep_until(t0 + 1300000000);
	CHECK(a->n == had, "the older one is not sent again: its surface may be drawn to by then (%u more frames)", a->n - had);
	sleep_until(t0 + 1500000000);
	CHECK(a->n == had + 1 && last_picture(a) == drawn, "the newer one follows: picture %u of %u", last_picture(a), drawn);

	printf("a frame's work is lost, the next one's takes longer than a second and is the last\n");
	sleep_ms(100);
	present(NEVER), present(1200000000);
	sleep_ms(1300);
	shown = ring_picture();
	CHECK(last_picture(a) == drawn && shown == drawn, "it is there when it is done: picture %u, and %u in the ring, of %u", last_picture(a), shown, drawn);

	printf("the same frame is presented again, with no new work, while its own takes longer than a second\n");
	finish_the_stuck(0);
	sleep_ms(100);
	begin();
	IOSurfaceRef one = draw(1200000000);
	submit(one), sleep_ms(8), begin(), submit(one);
	sleep_ms(1300);
	shown = ring_picture();
	CHECK(last_picture(a) == drawn && shown == drawn, "it is there when it is done: picture %u, and %u in the ring, of %u", last_picture(a), shown, drawn);

	printf("a frame's work is committed before the frame before it is submitted, takes longer than a second and is the last\n");
	finish_the_stuck(0);
	sleep_ms(100);
	begin();
	one = draw(5000000);
	IOSurfaceRef two = draw(1300000000);
	submit(one), begin(), submit(two);
	sleep_ms(1500);
	shown = ring_picture();
	CHECK(last_picture(a) == drawn && shown == drawn, "it is there when it is done: picture %u, and %u in the ring, of %u", last_picture(a), shown, drawn);

	printf("lost work comes after all, when newer frames have long been shown\n");
	present(NEVER);
	animate(1500, 5000000);
	sleep_ms(100);
	had = a->n;
	finish_the_stuck(0);
	sleep_ms(100);
	CHECK(a->n == had && last_picture(a) == drawn, "nothing is sent again (%u more frames)", a->n - had);

	printf("the work of two frames is lost\n");
	t0 = now_ns();
	present(NEVER), present(NEVER);
	animate(3000, 5000000);
	gap = longest_gap(a, t0 + 2050000000, &came);
	CHECK(shown_all(came, t0 + 2050000000) && gap < 16.8, "a second for each, then it goes on: %u frames in 0.95 s, %.1f ms at most between two", came, gap);

	printf("the last frame's work does not finish, and nothing comes after it\n");
	sleep_until(now_ns() + 100000000);
	stuck = now_ns();
	present(NEVER);
	first = first_after(a, stuck, 5000);
	CHECK(first >= 1000 && first < 1001, "the viewer has it after %.0f ms", first);
	t0 = now_ns();
	b = viewer(false);
	first = first_after(b, t0, 5000);
	CHECK(first < 1, "another viewer has it %.1f ms after it came", first);
	t0 = now_ns();
	finish_the_stuck(0);
	first = first_after(a, t0, 5000);
	CHECK(first < 1, "the work finishes after all: sent again after %.1f ms", first);
	sleep_until(now_ns() + 100000000);
	shown = ring_picture();
	CHECK(last_picture(a) == drawn && shown == drawn, "and the picture is the finished one: %u, and %u in the ring, of %u", last_picture(a), shown, drawn);
	leave(b);

	printf("then as before\n");
	t0 = now_ns();
	host_youngest_ns = UINT64_MAX;
	animate(1000, 5000000);
	gap = longest_gap(a, t0, &came);
	CHECK(came == 60 && gap < 30 && host_youngest_ns == UINT64_MAX, "%u frames in a second, %.1f ms at most between two, all finished", came, gap);
	leave(a);
}

// A frame whose work takes 1.4 s is the last, and comes with no new work of its own: once it is done, screenshots and viewers
// must have it finished. Without a viewer that gives surfaces back, SwapBegin holds until the watchdog has given up the work.
static void again(struct viewer* a) {
	const char* cases[] = { "is presented again after 1.1 s", "is presented again at once", "was committed before the frame before it was submitted" };
	for (int i = 0; i < 3; i++) {
		sleep_ms(100), begin();
		IOSurfaceRef one = draw(i == 2 ? 5000000 : 1400000000), two = i == 2 ? draw(1400000000) : one;
		uint64_t t0 = now_ns();
		submit(one);
		if (i == 0) sleep_ms(1100);
		begin(), submit(two);
		sleep_until(t0 + 1500000000);
		uint32_t shown = ring_picture();
		CHECK(shown == drawn && (!a || last_picture(a) == drawn), "%s: picture %u in the ring, %u at the viewer, of %u", cases[i], shown, a ? last_picture(a) : 0, drawn);
	}
}
static void alone(void) {
	animate(200, 5000000);
	printf("no viewer; the last frame's work takes longer than a second, and it\n");
	again(NULL);
	struct viewer* a = viewer(false);
	animate(200, 5000000);
	printf("the same with a viewer\n");
	again(a);
	leave(a);
}

// A viewer on a display that takes the newest frame at a deadline of its own, in sixteen places of the refresh. The app draws
// at the display's rate, and its frames are ready within 1.5 ms: each belongs on the screen for one refresh.
static void screens(void) {
	printf("an app at 60 frames a second, on a display that takes a frame every 16.7 ms\n");
	animate(200, 2000000);
	const uint64_t period = 16666667;
	unsigned all = 0, most = 0;
	double latest = 0;
	bits = 77;
	for (unsigned place = 0; place < 16; place++) {
		sleep_ms(200);
		const uint64_t t0 = now_ns() + 20000000;
		struct viewer* a = viewer_at(false, period, t0 + place * period / 16);
		for (uint64_t i = 0; i < 360; i++) {
			sleep_until(t0 + i * period);
			present(2000000 + (uint64_t)(any() * 1500000));
			if (i % 120 == 100) dispatch_async(dump_q, ^{ sleep_until(now_ns() + 4000000); });   // simfb's queue comes 4 ms late
		}
		unsigned odd = 0;
		for (unsigned i = 1; i < a->taken_n; i++) {
			if (a->taken[i].at < t0 + 1500000000) continue;
			odd += a->taken[i].at - a->taken[i - 1].at != period || a->taken[i].picture != a->taken[i - 1].picture + 1;
			latest = fmax(latest, (a->taken[i].at - drawn_at[a->taken[i].picture % 4096]) / 1e6);
		}
		if (a->taken_n < 350) odd += 1000;
		all += odd, most = odd > most ? odd : most;
		assert(gone(a));
	}
	CHECK(all <= 6 && most <= 3, "from 1.5 s on %u of 4320 frames are not shown for one refresh each, in one place %u", all, most);
	CHECK(latest < 2.5 * 16.7, "from draw to the deadline %.1f ms at most", latest);
}

// A GPU that is slow: it starts a command buffer only when the one before is done
static void slow(void) {
	unsigned came;
	animate(200, 5000000);
	struct viewer* a = viewer(false);
	animate(200, 5000000);
	one_by_one = true;

	printf("the GPU needs 250 ms for every frame\n");
	uint64_t t0 = now_ns();
	animate(2000, 250000000);
	double left = busy_until > now_ns() ? (busy_until - now_ns()) / 1e6 : 0;
	CHECK(left < 510, "%.0f ms of work left for the GPU at the end: the frames are not drawn faster than it can", left);
	sleep_until(busy_until + 100000000);
	double gap = longest_gap(a, t0, &came);
	CHECK(shown_all(came, t0) && gap < 270, "%u frames, %.0f ms at most between two", came, gap);
	CHECK(host_youngest_ns == UINT64_MAX, "all finished");

	printf("it needs 400 ms and 10 ms in turn\n");
	t0 = now_ns();
	while (ms_since(t0) < 2000) present(drawn % 2 ? 10000000 : 400000000), sleep_until(now_ns() + 8000000);
	sleep_until(busy_until + 100000000);
	gap = longest_gap(a, t0, &came);
	CHECK(shown_all(came, t0) && gap < 420, "%u frames, %.0f ms at most between two", came, gap);
	leave(a);
}

// A GPU that hangs
static void hang(void) {
	animate(200, 5000000);
	struct viewer* a = viewer(false);
	animate(200, 5000000);
	one_by_one = true;

	printf("the GPU hangs for 3 s, then it needs 160 ms for every frame\n");
	uint64_t t0 = now_ns();
	uint32_t before = drawn;
	longest_hold = 0;
	busy_until = t0 + 3000000000;
	animate(5000, 160000000);
	double first = 5000;
	for (unsigned i = 0; i < a->n && first == 5000; i++) if (a->at[i] > t0 && a->picture[i] > before) first = (a->at[i] - t0) / 1e6;
	CHECK(first < 4020, "the first finished frame came %.0f ms after that", first - 3000);
	CHECK(longest_hold < 1001, "the render server was held for %.0f ms at most", longest_hold);
	unsigned came;
	double gap = longest_gap(a, t0 + 4500000000, &came);
	CHECK(came >= 1 && gap < 180, "%.0f ms at most between two frames at the end", gap);
	sleep_until(busy_until + 100000000);

	printf("it hangs for good\n");
	longest_hold = 0;
	before = drawn;
	animate(2500, NEVER);
	CHECK(longest_hold < 1001, "the render server was held for %.0f ms at most (%u frames in 2.5 s)", longest_hold, drawn - before);
	t0 = now_ns();
	struct viewer* b = viewer(false);
	first = first_after(b, t0, 5000);
	CHECK(first < 1, "a viewer still connects, and has a frame after %.1f ms", first);
	leave(b);

	printf("and then it works again after all\n");
	busy_until = 0;
	finish_the_stuck(0);
	t0 = now_ns();
	animate(1000, 100000000);
	gap = longest_gap(a, t0, &came);
	sleep_until(busy_until + 200000000);
	CHECK(shown_all(came, t0) && gap < 120, "%u frames in a second, %.0f ms at most between two", came, gap);
	uint32_t shown = ring_picture();
	CHECK(last_picture(a) == drawn && shown == drawn, "the last picture is there: %u, and %u in the ring, of %u", last_picture(a), shown, drawn);
	leave(a);
}

// Any frames for 8 s: their work, how even it is, how many are lost, pauses; a line if something is wrong.
static void random_frames(unsigned n) {
	bits = n * 0x9E3779B97F4A7C15ull | 1;
	for (int i = 0; i < 8; i++) any();
	const double longest[] = { 5, 14, 30, 90, 200, 450, 900 }, rates[] = { 30, 60, 120, 60 };
	const double most = longest[n % 7], lose = n % 3 ? 0 : .01 + .03 * any(), rest = n % 2 ? .01 : 0;
	const bool same = n / 28 % 2;
	one_by_one = n % 5;
	animate(200, 2000000);
	struct viewer* a = n % 4 ? viewer(n / 56 % 2) : NULL;   // or none, only the ring
	animate(200, 2000000);
	longest_hold = 0;
	const unsigned from = a ? a->n : 0;
	const uint64_t t0 = now_ns();
	double pause = 0;
	unsigned lost = 0;
	for (uint64_t next = t0; ms_since(t0) < 8000; sleep_until(next)) {
		bool gone = any() < lose;
		lost += gone;
		uint64_t work = gone ? NEVER : (uint64_t)((same ? most : most * any()) * 1e6) + 1000;
		double how = any();
		if (how < .03) {   // two frames' work first, then both presents
			begin();
			IOSurfaceRef one = draw((uint64_t)(most * any() * 1e6)), two = draw(work);
			submit(one), begin(), submit(two);
		} else if (how < .1) begin(), submit(surfaces[drawn % 3]);   // the last one again, with no new work
		else present(work);
		next += (uint64_t)(1e9 / rates[n / 7 % 4]);
		double p = any() < rest ? 1500 * any() : 0;
		pause = fmax(pause, p);
		if (p > 0 || next < now_ns()) next = now_ns() + (uint64_t)(p * 1e6);
	}
	if (n % 2) present(1000000);
	else {   // a slow one at last: after one that is lost, or presented twice
		if (n % 6 == 2) present(NEVER), lost++;
		present((uint64_t)((800 + 600 * any()) * 1e6));
		if (n % 6 == 0) begin(), submit(surfaces[drawn % 3]);
	}
	const uint64_t end = now_ns();
	sleep_until((busy_until > end ? busy_until : end) + 3000000000);
	const uint32_t shown = ring_picture();
	double gap = 0;
	unsigned back = 0;
	uint32_t newest = 0;
	for (unsigned i = from; a && i < a->n; i++) {
		if (a->at[i] < end) gap = fmax(gap, (a->at[i] - (i > from ? a->at[i - 1] : t0)) / 1e6);
		if (a->finished[i]) { back += a->picture[i] < newest; newest = a->picture[i]; }
	}
	bool ok = (!a || last_picture(a) == drawn) && shown == drawn && !back && longest_hold < 1001 && host_youngest_ns >= 1000000000 &&
		gap < 1020 * lost + 2 * most + pause + 80;
	if (!ok) CHECK(ok, "frames %u (up to %.0f ms, %u lost): picture %u at last, and %u in the ring, of %u; %u older after a newer; gap %.0f ms, held %.0f ms",
		n, most, lost, a ? last_picture(a) : 0, shown, drawn, back, gap, longest_hold);
}

int main(int argc, char** argv) {
	if (argc > 3) {   // any FROM TO: these, each in a process of its own
		for (unsigned n = (unsigned)atoi(argv[2]); n < (unsigned)atoi(argv[3]); n++) {
			int status = 0;
			if (fork()) { wait(&status), bad += status != 0; continue; }
			setenv("SIMFB_HZ", n % 4 == 3 ? "120" : "60", 1);
			host_start(gpu_task, NULL);
			chain = SFBDisplayCreateSwapchain(NULL, 0, NULL, NULL, CGSizeMake(W, H));
			for (int i = 0; i < 3; i++) surfaces[i] = host_surface(W, H);
			bad = 0;
			random_frames(n);
			unlink(getenv("SIMFB_DMABUF_SOCK"));
			_exit(bad != 0);
		}
		printf(bad ? "%u WRONG\n" : "ok\n", bad);
		return bad != 0;
	}
	host_start(gpu_task, NULL);
	chain = SFBDisplayCreateSwapchain(NULL, 0, NULL, NULL, CGSizeMake(W, H));
	for (int i = 0; i < 3; i++) surfaces[i] = host_surface(W, H);
	if (argc > 1 && !strcmp(argv[1], "slow")) slow();
	else if (argc > 1 && !strcmp(argv[1], "hang")) hang();
	else if (argc > 1 && !strcmp(argv[1], "alone")) alone();
	else if (argc > 1 && !strcmp(argv[1], "screens")) screens();
	else lost();
	printf(bad ? "%u WRONG\n" : "ok\n", bad);
	return bad != 0;
}
