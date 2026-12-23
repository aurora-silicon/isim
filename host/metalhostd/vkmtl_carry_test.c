// vkmtl_carry.h: who is answered what, and that an app which writes to its handshake's buffer again reaches nothing but its
// own memory. A buffer is freed here as one is in metalhostd, so built with -fsanitize=address a use of it after that is
// seen. Prints what fails; exit 1.
#include "vkmtl_carry.h"
#include <stdio.h>
#include <string.h>

// how an app copies a record: metalhostd may write in the middle of it
static void (*halfway)(void);
static void copy_with_a_break(void* to, const void* from, size_t size)
{
	memcpy(to, from, size / 2);
	if (halfway) halfway();
	memcpy((char*) to + size / 2, (const char*) from + size / 2, size - size / 2);
}
#define memcpy copy_with_a_break
#include "vkmtl_failtime.h"
#undef memcpy

static int bad;
#define CHECK(what) ((what) ? (void) 0 : (void) (bad++, printf("FAILED %s:%d: %s\n", __func__, __LINE__, #what)))

static vkmtl_carry_table table = { .lock = PTHREAD_MUTEX_INITIALIZER };
static const vkmtl_carry_gpu gpu = { .queueBarrier = true, .offers = 5, .workingSet = 1ull << 34, .maxBuffer = 1ull << 33 };

// as VKMTLBuffer: gpuAddress, then dealloc
typedef struct { void* contents; uint64_t length; bool asked; } buffer;
static buffer* buffer_new(uint64_t length)
{
	buffer* b = calloc(1, sizeof *b);
	b->contents = calloc(1, length);
	b->length = length;
	vkmtl_carry_header h = { .magic = VKMTL_CARRY_MAGIC, .version = VKMTL_CARRY_VERSION };
	memcpy(b->contents, &h, length < sizeof h ? length : sizeof h);
	return b;
}
static uint32_t address(buffer* b, vkmtl_client* c) { return vkmtl_carry_answer(&table, b, b->contents, b->length, c, &gpu, &b->asked); }
static void buffer_free(buffer* b)
{
	if (b->asked) vkmtl_carry_drop(&table, b);
	free(b->contents);
	free(b);
}
static vkmtl_carry_header* header(buffer* b) { return b->contents; }
static vkmtl_carry_failure* record(buffer* b, int i) { return (vkmtl_carry_failure*) ((char*) b->contents + VKMTL_CARRY_FAILURE_AT) + i; }
static int held(void)
{
	int n = 0;
	for (int i = 0; i < (int) VKMTL_CARRY_IDS; i++) n += table.by_id[i].of != NULL;
	return n;
}
static vkmtl_client* app(int pid)
{
	vkmtl_client* c = vkmtl_client_new();
	atomic_store(&c->pid, pid);
	return c;
}
static uint32_t fails(vkmtl_client* c, uint64_t start, const char* why)
{
	vkmtl_carry_failure f = { .start = start, .end = start + 5, .code = 9, .encoder = 1, .encoders = 2 };
	uint32_t asked;
	snprintf(f.text, sizeof f.text, "%s", why);
	return vkmtl_carry_tell(&table, c, &f, &asked);
}

static void what_is_answered(void)
{
	vkmtl_client* c = app(11);
	buffer *all = buffer_new(VKMTL_CARRY_BUFFER_LENGTH), *samplers = buffer_new(VKMTL_CARRY_FAILURE_AT), *small = buffer_new(sizeof(vkmtl_carry_header));
	const uint32_t every = 1 | 2 | 4 | 16 | 32 | 128 | 256 | 512;  // all of vkmtl_proto.h's but 8, which this gpu has not
	CHECK(address(all, c) == (every | 64 | 1024));
	CHECK(header(all)->carried == (every | 64 | 1024) && header(all)->id == 1 && header(all)->answered == 1);
	CHECK(header(all)->offers == 5 && header(all)->workingSet == 1ull << 34 && header(all)->maxBuffer == 1ull << 33);
	CHECK(address(samplers, c) == (every | 64) && header(samplers)->id == 2);
	CHECK(address(small, c) == every && header(small)->id == 0 && small->asked);
	CHECK(address(all, c) == 0 && all->asked && held() == 2);
	buffer *shorter = buffer_new(sizeof(vkmtl_carry_header) - 1), *other = buffer_new(VKMTL_CARRY_BUFFER_LENGTH), *newer = buffer_new(VKMTL_CARRY_BUFFER_LENGTH);
	((char*) other->contents)[15] = 2;
	header(newer)->version = VKMTL_CARRY_VERSION + 1;
	CHECK(address(shorter, c) == 0 && !shorter->asked);
	CHECK(address(other, c) == 0 && !other->asked && !header(other)->answered);
	CHECK(address(newer, c) == 0 && !newer->asked && header(newer)->answered == 1 && header(newer)->carried == 0 && header(newer)->offers == 0);
	buffer* each[] = { all, samplers, small, shorter, other, newer };
	for (int i = 0; i < 6; i++) buffer_free(each[i]);
	CHECK(held() == 0 && c->refs == 1);
	vkmtl_client_release(c);
}

// An app has its buffer answered, writes the header anew so that it would be answered differently, and asks again. The buffer
// goes, and then a command buffer fails: another app's, and one of its own.
static void a_header_written_again(void)
{
	for (int how = 0; how < 3; how++) {
		vkmtl_client *c = app(11), *second = app(11), *theirs = app(12);
		buffer *b = buffer_new(VKMTL_CARRY_BUFFER_LENGTH), *t = buffer_new(VKMTL_CARRY_BUFFER_LENGTH);
		CHECK(address(b, c) && address(t, theirs) && held() == 2);
		header(b)->answered = 0;
		if (how == 0) header(b)->version = VKMTL_CARRY_VERSION + 1;  // it would be told that nothing is carried
		if (how == 1) header(b)->id = 77;
		if (how == 2) header(b)->carried = 0;
		CHECK(address(b, c) == 0);
		CHECK(b->asked && held() == 2 && header(b)->answered == 0);
		buffer_free(b);
		CHECK(held() == 1);
		CHECK(fails(theirs, 100, "theirs") == 1);
		CHECK(record(t, 0)->seq && record(t, 0)->start == 100 && strcmp(record(t, 0)->text, "theirs") == 0);
		CHECK(fails(second, 200, "its own") == 0);
		vkmtl_carry_sampler s;
		CHECK(!vkmtl_carry_take_sampler(&table, 1, 0, &s));
		buffer_free(t);
		CHECK(held() == 0);
		vkmtl_client_release(c); vkmtl_client_release(second); vkmtl_client_release(theirs);
	}
}

// The same with no moment that could be the right one: another thread of the app writes to the header all the time.
static buffer* _Atomic written;
static _Atomic bool writing, stop;
static void* writes(void* arg)
{
	for (uint32_t i = 0; !stop; i++) {
		writing = true;
		buffer* b = written;
		if (b) {
			volatile vkmtl_carry_header* h = b->contents;
			h->carried = 0; h->id = i; h->version = i & 1; h->answered = 0;
		}
		writing = false;
	}
	return arg;
}
static void a_header_written_all_the_time(void)
{
	pthread_t thread;
	pthread_create(&thread, NULL, writes, NULL);
	vkmtl_client* c = app(11);
	for (int i = 0; i < 3000; i++) {
		buffer* b = buffer_new(VKMTL_CARRY_BUFFER_LENGTH);
		written = b;
		uint32_t carried = 0;
		for (int ask = 0; ask < 4; ask++) {
			uint32_t now = address(b, c);
			CHECK(!now || !carried);  // once
			carried |= now;
			CHECK(b->asked == (carried != 0) && held() == (carried != 0));
		}
		written = NULL;
		while (writing) {}
		buffer_free(b);
		CHECK(held() == 0);
	}
	stop = true;
	pthread_join(thread, NULL);
	CHECK(c->refs == 1);
	vkmtl_client_release(c);
}

static void whose_records(void)
{
	vkmtl_client *c = app(11), *second = app(11), *theirs = app(12), *unknown = app(0);
	buffer *b = buffer_new(VKMTL_CARRY_BUFFER_LENGTH), *t = buffer_new(VKMTL_CARRY_BUFFER_LENGTH), *u = buffer_new(VKMTL_CARRY_BUFFER_LENGTH);
	address(b, c); address(t, theirs); address(u, unknown);
	CHECK(fails(second, 100, "one") == 1);  // by another connection of the app
	CHECK(record(b, 0)->code == 9 && record(b, 0)->encoder == 1 && record(b, 0)->encoders == 2 && record(b, 0)->end == 105);
	CHECK(!record(t, 0)->seq && !record(u, 0)->seq);
	for (int i = 0; i < 8; i++) CHECK(fails(c, 200 + i, "more") == 1);
	CHECK(record(b, 0)->start == 207 && record(b, 1)->start == 200);  // the ninth is where the first was
	// an app that never asked, and one that is gone: nobody is told, and there are three who asked
	vkmtl_client* never = app(13);
	vkmtl_carry_failure f = { .start = 1 };
	uint32_t asked = 0;
	CHECK(vkmtl_carry_tell(&table, never, &f, &asked) == 0 && asked == 3);
	atomic_store(&theirs->gone, true);
	CHECK(fails(theirs, 300, "gone") == 0 && !record(t, 0)->seq);
	buffer_free(b); buffer_free(t); buffer_free(u);
	vkmtl_client* all[] = { c, second, theirs, unknown, never };
	for (int i = 0; i < 5; i++) { CHECK(all[i]->refs == 1); vkmtl_client_release(all[i]); }
}

// An app's failures are few and far between, and other apps' come in the meantime, so two of its records may have the same
// times: each of its command buffers has the reason that was told last when it failed.
static bool finds(buffer* b, uint64_t start, const char* why)
{
	vkmtl_carry_failure f;
	return vkmtl_failtime_find(record(b, 0), VKMTL_CARRY_FAILURE_SLOTS, sizeof f, start, start + 5, &f) && strcmp(f.text, why) == 0;
}
static void the_newest_of_the_same_times(void)
{
	vkmtl_client* c = app(11);
	buffer* b = buffer_new(VKMTL_CARRY_BUFFER_LENGTH);
	address(b, c);
	vkmtl_carry_failure none;
	CHECK(!vkmtl_failtime_find(record(b, 0), VKMTL_CARRY_FAILURE_SLOTS, sizeof none, 0, 0, &none));  // none yet: an empty one is no record
	for (int i = 0; i < 40; i++) {
		char why[16];
		snprintf(why, sizeof why, "no. %d", i);
		fails(c, i % 3 ? 1000 * (uint64_t) i : 100, why);  // every third one at the same time
		CHECK(finds(b, i % 3 ? 1000 * (uint64_t) i : 100, why));
	}
	CHECK(finds(b, 38000, "no. 38") && finds(b, 32000, "no. 32") && !finds(b, 31000, "no. 31"));  // the last eight
	CHECK(!vkmtl_failtime_find(record(b, 0), VKMTL_CARRY_FAILURE_SLOTS, sizeof none, 38000, 38007, &none));
	record(b, 38 % 8)->seq = 0;  // being written
	CHECK(!finds(b, 38000, "no. 38"));
	buffer_free(b);
	vkmtl_client_release(c);
}

// Metalhostd writes over the very record that the app is copying. The app never has half of one and half of another: it looks
// again and has the newer one of the same times, or none; and it gives up where that never ends.
static vkmtl_client* failing;
static uint64_t failing_at;
static int breaks, breaks_wanted;
static char older[400], newer[400];  // long enough to be on both sides of the break
static void eight_more(void)
{
	if (breaks++ >= breaks_wanted) return;
	for (int i = 0; i < 7; i++) fails(failing, 7000 + i, "another");
	fails(failing, failing_at, newer);  // the eighth is where the copied one is
}
static void a_record_written_over(void)
{
	vkmtl_client* c = failing = app(11);
	buffer* b = buffer_new(VKMTL_CARRY_BUFFER_LENGTH);
	address(b, c);
	memset(older, 'o', sizeof older - 1);
	memset(newer, 'n', sizeof newer - 1);
	vkmtl_carry_failure f;
	CHECK(offsetof(vkmtl_carry_failure, text) + 1 < sizeof f / 2 && offsetof(vkmtl_carry_failure, text) + sizeof older > sizeof f / 2 + 1);
	static const struct { uint64_t at; int breaks; bool found; int copies; } cases[] = {
		{ 100, 0, true, 1 },     // nothing is written
		{ 7100, 1, false, 1 },   // over it, with other times
		{ 100, 1, true, 2 },     // over it, with the same times
		{ 100, 1000, false, 2 * VKMTL_CARRY_FAILURE_SLOTS },  // each time
	};
	for (unsigned i = 0; i < sizeof cases / sizeof *cases; i++) {
		halfway = NULL;
		fails(c, 100, older);
		failing_at = cases[i].at; breaks = 0; breaks_wanted = cases[i].breaks;
		halfway = eight_more;
		bool found = vkmtl_failtime_find(record(b, 0), VKMTL_CARRY_FAILURE_SLOTS, sizeof f, 100, 105, &f);
		halfway = NULL;
		if (found != cases[i].found || breaks != cases[i].copies) printf("case %u: found %d, %d copies\n", i, found, breaks);
		CHECK(found == cases[i].found && breaks == cases[i].copies);
		CHECK(!found || strcmp(f.text, cases[i].breaks ? newer : older) == 0);
	}
	buffer_free(b);
	vkmtl_client_release(c);
}

static void samplers(void)
{
	vkmtl_client* c = app(11);
	buffer* b = buffer_new(VKMTL_CARRY_BUFFER_LENGTH);
	address(b, c);
	vkmtl_carry_sampler *at = (vkmtl_carry_sampler*) ((char*) b->contents + VKMTL_CARRY_SAMPLER_AT) + 95, s = { 0 };
	*at = (vkmtl_carry_sampler){ .filled = 7, .reductionMode = 2, .lodBias = 0.5f, .lodMaxClamp = 3 };
	CHECK(vkmtl_carry_take_sampler(&table, 1, 95, &s) && s.reductionMode == 2 && s.lodBias == 0.5f && s.lodMaxClamp == 3 && at->filled == 0);
	CHECK(!vkmtl_carry_take_sampler(&table, 1, 95, &s));  // taken
	at->filled = VKMTL_CARRY_SAMPLER_CLAIMED;
	CHECK(!vkmtl_carry_take_sampler(&table, 1, 95, &s) && at->filled == VKMTL_CARRY_SAMPLER_CLAIMED);  // being written
	CHECK(!vkmtl_carry_take_sampler(&table, 1, VKMTL_CARRY_SAMPLERS, &s) && !vkmtl_carry_take_sampler(&table, 0, 95, &s) &&
		!vkmtl_carry_take_sampler(&table, 2, 95, &s) && !vkmtl_carry_take_sampler(&table, VKMTL_CARRY_IDS, 95, &s));
	buffer_free(b);
	vkmtl_client_release(c);
}

int main(void)
{
	what_is_answered();
	a_header_written_again();
	a_header_written_all_the_time();
	whose_records();
	the_newest_of_the_same_times();
	a_record_written_over();
	samplers();
	printf("vkmtl_carry_test: %s\n", bad ? "FAIL" : "PASS");
	return bad != 0;
}
