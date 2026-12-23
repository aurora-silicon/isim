// x86Sim: tests of simshim_rows.h (rows of a texture gathered into one upload), on Linux:
//   cc -O1 -Wall -pthread -o simshim_rows_test simshim_rows_test.c && ./simshim_rows_test
// Two sets of textures get the same calls: one as metalhostd sees them, through the gathering, the other row by row. Whatever
// looks at a texture must find the same bytes in both; and a thread that is told of a row must find it in the texture.
#include <sched.h>
#include <setjmp.h>
#include <signal.h>
#include <stdio.h>
#include <sys/mman.h>
#include <unistd.h>
#include <stdlib.h>
static int mallocs;
static void* counted(size_t n) { mallocs++; return malloc(n); }
#define malloc counted
#include "simshim_rows.h"
#undef malloc

static int failures;
#define CHECK(c) do { if (!(c)) { printf("FAIL %s:%d: %s\n", __FILE__, __LINE__, #c); __atomic_fetch_add(&failures, 1, __ATOMIC_RELAXED); } } while (0)

enum { TEXTURES = 4, LEVELS = 2, SLICES = 2, SIDE = 48, TEXEL = 4, LARGE = 4096 };  // TEXTURE(TEXTURES) is LARGE rows high
typedef uint8_t textures[TEXTURES][LEVELS][SLICES][SIDE][SIDE * TEXEL];
static textures seen, want;  // metalhostd's, and what the app's calls make
static char names[TEXTURES + 1];
#define TEXTURE(n) ((void*) &names[n])
static int kept, uploads, looks, slow;  // textures kept, uploads and other messages sent; whether an upload takes its time

static void message(void);
static void send_rows(const shim_row* f, uint64_t count, const void* data);
static void keep(void* t) { (void) t; __atomic_fetch_add(&kept, 1, __ATOMIC_RELAXED); }
static void lines(size_t t, uint32_t level, uint32_t slice, unsigned from, unsigned to);
static int last;  // the next release uploads a row itself, as an object that goes with its texture may
static void let_go(void* t)  // the last one: a texture that goes says so in a message
{
	(void) t;
	__atomic_fetch_sub(&kept, 1, __ATOMIC_RELAXED);
	if (last) {
		last = 0;
		lines(3, 0, 0, 5, 6);
		return;
	}
	message();
}
static shim_rows gathered = { .send = send_rows, .keep = keep, .let_go = let_go,
	.next = PTHREAD_MUTEX_INITIALIZER, .lock = PTHREAD_MUTEX_INITIALIZER };

// any message, as rows_send_message
static void message(void)
{
	shim_rows_flush(&gathered);
	shim_rows_saw(false);
}

static void arrive(const shim_row* f, uint64_t count, const void* data)
{
	__atomic_fetch_add(&uploads, 1, __ATOMIC_RELAXED);
	size_t t = (size_t) ((char*) f->texture - names);
	if (t >= TEXTURES)
		return;  // (the large uploads below only count)
	for (uint64_t r = 0; r < count; r++)
		memcpy(&seen[t][f->level][f->slice][f->y + r][f->x * TEXEL], (const char*) data + r * f->bytes, f->bytes);
}
// MTLSimDriver's replaceRegion:, for `count` rows: it may call the method again, then sends a message, whose answer it waits for
static void send_rows(const shim_row* f, uint64_t count, const void* data)
{
	CHECK(!shim_rows_put(&gathered, f, data));
	shim_rows_flush(&gathered);
	if (slow)
		usleep(20);
	CHECK(f->bytes == f->width * TEXEL && count && count <= f->rest && count * f->bytes <= SHIM_ROWS_MAX);
	arrive(f, count, data);
	shim_rows_saw(true);
}
// a message that looks at every texture
static void look(void)
{
	message();
	looks++;
	CHECK(!memcmp(seen, want, sizeof(seen)) && !kept);
}
// replaceRegion: with one row
static void row(size_t t, uint32_t level, uint32_t slice, uint64_t x, uint64_t y, uint64_t width, const uint8_t* bytes)
{
	const shim_row r = { TEXTURE(t), x, y, width, width * TEXEL, level, slice, (t < TEXTURES ? SIDE : LARGE) - y };
	if (!shim_rows_put(&gathered, &r, bytes)) {
		message();
		CHECK(r.rest == 1 || 2 * r.bytes > SHIM_ROWS_MAX);
		arrive(&r, 1, bytes);
	}
	if (t < TEXTURES)
		memcpy(&want[t][level][slice][y][x * TEXEL], bytes, width * TEXEL);
}

static uint32_t state = 1;
static uint32_t roll(uint32_t n) { state = state * 1664525 + 1013904223; return (state >> 8) % n; }
static const uint8_t* noise(void)
{
	static uint8_t bytes[SIDE * TEXEL];
	for (unsigned i = 0; i < sizeof(bytes); i++)
		bytes[i] = (uint8_t) roll(256);
	return bytes;
}
static void lines(size_t t, uint32_t level, uint32_t slice, unsigned from, unsigned to)
{
	for (unsigned y = from; y < to; y++)
		row(t, level, slice, 0, y, SIDE, noise());
}
#define UPLOADS(n, ...) do { int before = uploads; __VA_ARGS__; look(); CHECK(uploads - before == (n)); } while (0)

// The first row of a process shows whether the driver waits for the answer of an upload. Drivers that do not all differ:
enum { WAITS, HANDS_ON, SENDS_ONLY, NOTES, NO_ANSWER, TWICE, WAITS_AND_SENDS, DRIVERS };
static void driver_replaces(int driver, const shim_row* r, const uint8_t* bytes);
static bool replaces(int driver, const shim_row* r, const uint8_t* bytes)  // rows_replace of simshim_rows.c
{
	if (shim_rows_put(&gathered, r, bytes))
		return true;
	bool ask = shim_rows_ask(&gathered);
	driver_replaces(driver, r, bytes);
	return !ask || !shim_rows_asked(&gathered);
}
static bool meanwhile;  // before the driver sends the row, another thread uploads its first two: the second one is gathered
static void* two_rows(void* arg)
{
	shim_row r = *(const shim_row*) arg;
	for (r.y = 0; r.y < 2; r.y++)
		CHECK(replaces(WAITS, &r, noise()));
	CHECK(gathered.state == SHIM_ROWS_ON && kept == 1);
	return NULL;
}
static void driver_replaces(int driver, const shim_row* r, const uint8_t* bytes)
{
	int state = SHIM_ROWS_ASKED;
	if (meanwhile) {
		meanwhile = false;
		state = SHIM_ROWS_ON;
		pthread_t t;
		pthread_create(&t, NULL, two_rows, (void*) r);
		pthread_join(t, NULL);
	}
	if (driver == HANDS_ON) {  // to the parent of a view
		CHECK(replaces(WAITS, r, bytes) && gathered.state == state);
		return;
	}
	if (driver == NOTES)  // for its next message, which it builds before it sends it
		return;
	for (int i = 0; i < (driver == TWICE ? 2 : 1); i++) {
		shim_rows_flush(&gathered);
		arrive(r, 1, bytes);
		shim_rows_saw(driver != SENDS_ONLY && driver != NO_ANSWER);
	}
	if (driver == WAITS_AND_SENDS)
		shim_rows_saw(false);
}
static void drivers(void)
{
	const uint8_t* bytes = noise();
	const shim_row r = { TEXTURE(TEXTURES), 0, 0, SIDE, SIDE * TEXEL, 0, 0, LARGE };
	shim_row next = r;
	next.y = 1;
	gathered.state = SHIM_ROWS_OFF;
	UPLOADS(2, CHECK(replaces(WAITS, &r, bytes) && replaces(WAITS, &next, bytes) && uploads == before + 2));
	CHECK(gathered.state == SHIM_ROWS_OFF);
	for (int i = 0; i < DRIVERS + 2; i++) {
		int d = i % DRIVERS, others = i < DRIVERS ? 0 : 2;  // (the last two: WAITS and HANDS_ON again, with another thread)
		bool waits = d == WAITS || d == HANDS_ON;
		meanwhile = others;
		gathered.state = SHIM_ROWS_ASKED;
		shim_rows_saw(false);  // (what was sent before does not count)
		int before = uploads;
		CHECK(replaces(d, &r, bytes) == waits && !kept && uploads - before == others + (d == NOTES ? 0 : d == TWICE ? 2 : 1));
		CHECK(gathered.state == (waits ? SHIM_ROWS_ON : SHIM_ROWS_OFF) && !shim_rows_seen.looking);
		before = uploads;
		replaces(d, &next, bytes);
		CHECK(kept == waits && (waits ? uploads == before : d == NOTES || uploads > before));  // the next row: gathered or not
		look();
	}
	// two threads ask, and one sees a driver that does not wait: off, whichever is first
	for (int first = 0; first < 2; first++) {
		gathered.state = SHIM_ROWS_ASKED;
		CHECK(shim_rows_ask(&gathered));
		shim_rows_saw(true);
		if (first)
			gathered.state = SHIM_ROWS_OFF;  // (the other thread's answer)
		CHECK(!shim_rows_asked(&gathered) && gathered.state == (first ? SHIM_ROWS_OFF : SHIM_ROWS_ON));
	}
	gathered.state = SHIM_ROWS_ON;
}

// Threads: each writes its texture row by row and tells its partner of each, who sends a message and must find the row.
// Two more threads send messages all the time, so a row is often on its way on another thread when it is asked for.
enum { PAIRS = 2, ROUNDS = 60 };
static int told[PAIRS], found[PAIRS], over;
static uint8_t texel(int pair, int n, unsigned x) { return (uint8_t) (n * 31 + pair * 7 + (int) x); }
static void* writes(void* arg)
{
	int p = (int) (intptr_t) arg;
	uint8_t bytes[SIDE * TEXEL];
	for (int n = 0; n < ROUNDS * SIDE; n++) {
		for (unsigned x = 0; x < sizeof(bytes); x++)
			bytes[x] = texel(p, n, x);
		const shim_row r = { TEXTURE(p), 0, (uint64_t) (n % SIDE), SIDE, sizeof(bytes), 0, 0, (uint64_t) (SIDE - n % SIDE) };
		if (!shim_rows_put(&gathered, &r, bytes)) {
			CHECK(r.rest == 1);  // (the one before it went with a message)
			message();
			arrive(&r, 1, bytes);
		}
		if (n % 5 == 4 || n == ROUNDS * SIDE - 1) {  // (a few rows gather first)
			__atomic_store_n(&told[p], n + 1, __ATOMIC_RELEASE);
			while (__atomic_load_n(&found[p], __ATOMIC_ACQUIRE) != n + 1)
				sched_yield();
		}
	}
	return NULL;
}
static void* reads(void* arg)
{
	int p = (int) (intptr_t) arg, last = 0;
	while (last != ROUNDS * SIDE) {
		int n = __atomic_load_n(&told[p], __ATOMIC_ACQUIRE);
		if (n == last) {
			sched_yield();
			continue;
		}
		message();
		for (int i = last; i < n; i++)
			for (unsigned x = 0; x < SIDE * TEXEL; x++)
				if (seen[p][0][0][i % SIDE][x] != texel(p, i, x)) {
					CHECK(!"a row that was told of is not in the texture");
					break;
				}
		__atomic_store_n(&found[p], last = n, __ATOMIC_RELEASE);
	}
	return NULL;
}
static void* sends(void* arg)
{
	(void) arg;
	while (!__atomic_load_n(&over, __ATOMIC_ACQUIRE)) {
		message();
		sched_yield();
	}
	return NULL;
}
// a row that never goes on, again and again: each call uploads the one before
static void* repeats(void* arg)
{
	static const uint8_t bytes[SIDE * TEXEL];
	const shim_row r = { TEXTURE(TEXTURES), 0, 0, SIDE, sizeof(bytes), 0, 0, LARGE };
	(void) arg;
	while (!__atomic_load_n(&over, __ATOMIC_ACQUIRE))
		shim_rows_put(&gathered, &r, bytes);
	return NULL;
}

// An app's bad pointer: the row ends in a page that is not there. A crash handler sends a message on the thread that
// crashed, and one on a thread of its own (as those do that get the crash as a Mach message): neither may hang.
static sigjmp_buf handled;
static void* reports(void* arg) { message(); return arg; }
static void crashed(int sig)
{
	(void) sig;
	pthread_t t;
	message();
	pthread_create(&t, NULL, reports, NULL);
	pthread_join(t, NULL);
	siglongjmp(handled, 1);
}
static void bad_pointer(void)
{
	size_t page = (size_t) sysconf(_SC_PAGESIZE);
	uint8_t* p = mmap(NULL, 2 * page, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
	CHECK(p != MAP_FAILED && !mprotect(p + page, page, PROT_NONE));
	struct sigaction a = { .sa_handler = crashed }, was;
	sigaction(SIGSEGV, &a, &was);
	alarm(20);  // (a hang ends the test)
	if (!sigsetjmp(handled, 1)) {
		row(0, 0, 0, 0, 3, SIDE, p + page - TEXEL);
		CHECK(!"a row of a page that is not there was read");
	}
	alarm(0);
	sigaction(SIGSEGV, &was, NULL);
	munmap(p, 2 * page);
}

int main(void)
{
	drivers();
	free(gathered.data);
	gathered.data = NULL;
	gathered.room = mallocs = 0;
	// where no row can follow there is no room made and nothing taken: textures of one row, last rows
	UPLOADS(SLICES * 8, for (int i = 0; i < 8; i++) { lines(0, 0, 0, SIDE - 1, SIDE); lines(0, 0, 1, SIDE - 1, SIDE); });
	CHECK(!mallocs && !gathered.room);
	// room for the rows that can come, no more
	UPLOADS(1, lines(0, 0, 0, SIDE - 3, SIDE));
	CHECK(mallocs == 1 && gathered.room == 3 * SIDE * TEXEL);
	// a whole image is one upload, and nothing is sent while its rows still come
	int before = uploads;
	lines(0, 0, 0, 0, SIDE);
	CHECK(uploads == before && kept == 1 && mallocs == 2 && gathered.room == SIDE * SIDE * TEXEL);
	UPLOADS(1, (void) 0);
	UPLOADS(0, (void) 0);
	// a look between two rows sees the first and not the second; the rest goes on in an upload of its own
	UPLOADS(2, lines(0, 0, 0, 0, 7); look(); lines(0, 0, 0, 7, SIDE));
	UPLOADS(SIDE, for (unsigned y = 0; y < SIDE; y++) { lines(1, 0, 0, y, y + 1); look(); });
	// the same row twice: the later one stays
	UPLOADS(2, lines(0, 0, 0, 5, 6); lines(0, 0, 0, 5, 6));
	UPLOADS(2, lines(0, 0, 0, 0, 9); lines(0, 0, 0, 3, 12));
	// a gap, a step back, another texture, level, slice, column or width each begin a new upload
	UPLOADS(2, lines(0, 0, 0, 0, 3); lines(0, 0, 0, 4, 6));
	UPLOADS(3, lines(0, 0, 0, 2, 3); lines(0, 0, 0, 1, 2); lines(0, 0, 0, 0, 1));
	UPLOADS(3, lines(0, 0, 0, 0, 3); lines(1, 0, 0, 3, 6); lines(0, 0, 0, 6, 8));
	UPLOADS(2, lines(0, 0, 0, 0, 3); lines(0, 1, 0, 3, 6));
	UPLOADS(2, lines(0, 0, 0, 0, 3); lines(0, 0, 1, 3, 6));
	UPLOADS(2, row(2, 0, 0, 0, 0, 8, noise()); row(2, 0, 0, 1, 1, 8, noise()));
	UPLOADS(2, row(2, 0, 0, 0, 0, 8, noise()); row(2, 0, 0, 0, 1, 9, noise()));
	// two textures written by turns
	UPLOADS(2 * SIDE, for (unsigned y = 0; y < SIDE; y++) { lines(1, 0, 0, y, y + 1); lines(2, 0, 0, y, y + 1); });
	// 4096 rows of 16 KB: 64 uploads of 1 MB, not 4096
	static uint8_t wide[SHIM_ROWS_MAX + TEXEL];
	UPLOADS(64, for (unsigned y = 0; y < LARGE; y++) row(TEXTURES, 0, 0, 0, y, 4096, wide));
	CHECK(gathered.room == SHIM_ROWS_MAX);
	// the room is there now: it is not made again, for an image or for single rows
	before = mallocs;
	lines(0, 0, 0, 0, SIDE);
	for (unsigned y = 0; y < 1000; y++) { row(TEXTURES, 0, 0, 0, y, 4096, wide); look(); }
	CHECK(mallocs == before);
	// a row that no second one has room beside is not taken, and comes after what is gathered
	UPLOADS(2, row(TEXTURES, 0, 0, 0, 0, SHIM_ROWS_MAX / TEXEL, wide); row(TEXTURES, 0, 0, 0, 1, SHIM_ROWS_MAX / TEXEL, wide));
	UPLOADS(2, lines(0, 0, 0, 0, 2); row(TEXTURES, 0, 0, 0, 1, SHIM_ROWS_MAX / TEXEL + 1, wide));
	// a release that uploads a row, in a message and between two rows
	UPLOADS(2, lines(0, 0, 0, 0, 1); last = 1; message());
	UPLOADS(3, lines(0, 0, 0, 0, 1); last = 1; lines(1, 0, 0, 6, 7));
	// a row that cannot be read crashes the app, with nothing locked; what came before it is there
	UPLOADS(1, lines(0, 0, 0, 0, 3); bad_pointer());
	UPLOADS(2, lines(0, 0, 0, 0, 3); bad_pointer(); lines(0, 0, 0, 3, 6));
	// any order of calls: mostly rows that go on, now and then a jump or a look
	uint32_t t = 0, level = 0, slice = 0, x = 0, width = SIDE, y = 0;
	before = uploads;
	int calls = 0, looked = looks;
	for (int i = 0; i < 200000; i++) {
		switch (roll(24)) {
		case 0: look(); break;
		case 1: t = roll(TEXTURES); break;
		case 2: level = roll(LEVELS); break;
		case 3: slice = roll(SLICES); break;
		case 4: x = roll(SIDE); width = 1 + roll(SIDE - x); break;
		case 5: x = 0; width = SIDE; break;
		case 6: y = roll(SIDE); break;
		case 7: y = y ? y - 1 : 0; break;
		default: row(t, level, slice, x, y, width, noise()); calls++; y = (y + 1) % SIDE;
		}
	}
	look();
	CHECK(looks - looked > 5000 && uploads - before < calls / 2);
	// threads
	slow = 1;
	pthread_t threads[2 * PAIRS + 2];
	for (intptr_t p = 0; p < PAIRS; p++) {
		pthread_create(&threads[2 * p], NULL, writes, (void*) p);
		pthread_create(&threads[2 * p + 1], NULL, reads, (void*) p);
	}
	pthread_create(&threads[2 * PAIRS], NULL, sends, NULL);
	pthread_create(&threads[2 * PAIRS + 1], NULL, sends, NULL);
	for (int i = 0; i < 2 * PAIRS; i++)
		pthread_join(threads[i], NULL);
	__atomic_store_n(&over, 1, __ATOMIC_RELEASE);
	pthread_join(threads[2 * PAIRS], NULL);
	pthread_join(threads[2 * PAIRS + 1], NULL);
	// a message waits for an upload or two of another thread, not until that thread is done with all of them. (Most messages:
	// a busy computer may leave any one of them waiting.)
	over = 0;
	pthread_create(&threads[0], NULL, repeats, NULL);
	int waited = 0;
	for (int i = 0; i < 50 && waited < 25; i++) {
		usleep(500);
		before = __atomic_load_n(&uploads, __ATOMIC_RELAXED);
		message();
		waited += __atomic_load_n(&uploads, __ATOMIC_RELAXED) - before > 20;
	}
	CHECK(waited < 25);
	__atomic_store_n(&over, 1, __ATOMIC_RELEASE);
	pthread_join(threads[0], NULL);
	message();
	CHECK(!kept && !gathered.count && !gathered.held);
	if (failures)
		return 1;
	printf("simshim_rows_test: PASS\n");
	return 0;
}
