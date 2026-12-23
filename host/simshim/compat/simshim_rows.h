// x86Sim: rows of a texture that an app uploads one replaceRegion: after another, gathered and uploaded together.
//
// WebKit's WebGL (ANGLE) hands an image that needs converting to replaceRegion: a row at a time, so a 4096 by 4096 image is
// 4096 calls, and MTLSimDriver sends each to metalhostd as a message whose answer it waits for. Here a row that goes on where
// the last one ended (the next y of the same texture, level, slice, x and width) joins it, up to SHIM_ROWS_MAX bytes.
//
// The order stays what the app asked for. What is gathered goes out before any message this process sends
// (shim_rows_flush), so every draw, copy, read and release after a row's call, on any thread, finds that row in the texture.
// MTLSimDriver has more than one connection to metalhostd, and only the answer it waits for orders an upload with what goes
// over another: so the lock is held until the answer is there, and whoever sends meanwhile waits for it (`held` is cleared
// only then). The thread that uploads sends messages itself, and MTLSimDriver may call replaceRegion: again for a view's
// parent: shim_rows_sending lets both through.
// All this holds with a driver that sends an upload before replaceRegion: returns, and waits for its answer. One that did not
// wait could note the upload for its next message and build that message before shim_rows_flush runs: a draw without its rows.
// So the first row of a process goes alone, and only if its thread is seen to send one message and get its answer are the rows
// after it gathered (shim_rows_ask, shim_rows_asked).
// What reaches a texture's bytes without a message is the CPU, where they are a buffer's or an IOSurface's, and another
// process: simshim_rows.c never gathers rows of such a texture.
// Tests: simshim_rows_test.c.
#ifndef SIMSHIM_ROWS_H
#define SIMSHIM_ROWS_H
#include <pthread.h>
#include <stdbool.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>

#define SHIM_ROWS_MAX (1u << 20)  // the most bytes of rows in one upload

// One row of an upload, `bytes` long.
typedef struct shim_row {
	void* texture;
	uint64_t x, y, width, bytes, level, slice;
	uint64_t rest;  // how many rows its level has from this one on
} shim_row;

enum { SHIM_ROWS_OFF, SHIM_ROWS_ASKED, SHIM_ROWS_ON };  // ASKED: the next row shows whether the driver waits

typedef struct shim_rows {
	void (*send)(const shim_row* first, uint64_t count, const void* data);  // uploads rows, one after another in data, and waits
	void (*keep)(void* texture);    // retains, while rows of it are gathered
	void (*let_go)(void* texture);  // releases: may be the last one, and send a message
	pthread_mutex_t next;           // held while waiting for the lock: see shim_rows_lock
	pthread_mutex_t lock;           // of what follows
	shim_row first;
	uint64_t count;  // rows gathered; 0: none
	char* data;      // the rows, and room for more: kept for the next upload
	uint64_t room;   // the bytes data has
	int held;        // whether rows are gathered or on their way; read without the lock
	int state;       // SHIM_ROWS_...; read without the lock
} shim_rows;

static __thread int shim_rows_sending;  // this thread is in send

// What this thread has sent since `looking` was set, as the interposed functions see it.
static __thread struct { bool looking; int answered, other; } shim_rows_seen;
static inline void shim_rows_saw(bool answered)
{
	if (shim_rows_seen.looking)
		*(answered ? &shim_rows_seen.answered : &shim_rows_seen.other) += 1;
}
// Whether the row at hand is the one to look at: the caller uploads it and then calls shim_rows_asked. (Not for the row that
// MTLSimDriver hands on to a view's parent meanwhile.)
static inline bool shim_rows_ask(shim_rows* g)
{
	if (__atomic_load_n(&g->state, __ATOMIC_ACQUIRE) != SHIM_ROWS_ASKED || shim_rows_seen.looking)
		return false;
	shim_rows_seen.answered = shim_rows_seen.other = 0;
	shim_rows_seen.looking = true;
	return true;
}
// NULL: rows are gathered from now on; or why they are not. Threads that ask at the same time must all see the same.
static inline const char* shim_rows_asked(shim_rows* g)
{
	shim_rows_seen.looking = false;
	if (shim_rows_seen.answered == 1 && !shim_rows_seen.other) {
		int asked = SHIM_ROWS_ASKED;
		__atomic_compare_exchange_n(&g->state, &asked, SHIM_ROWS_ON, false, __ATOMIC_ACQ_REL, __ATOMIC_ACQUIRE);
		return NULL;
	}
	__atomic_store_n(&g->state, SHIM_ROWS_OFF, __ATOMIC_RELEASE);
	return shim_rows_seen.other ? "MTLSimDriver got no answer to the first row's upload before it went on" :
	       shim_rows_seen.answered ? "MTLSimDriver sent the first row's upload in more than one message" :
	       "MTLSimDriver sent the first row's upload past the interposed functions, or not at once";
}

// Whether `row` goes on where the gathered rows end, and has room.
static inline bool shim_rows_follows(const shim_rows* g, const shim_row* row)
{
	const shim_row* f = &g->first;
	return g->count && row->texture == f->texture && row->level == f->level && row->slice == f->slice && row->x == f->x &&
	       row->width == f->width && row->y == f->y + g->count &&
	       (g->count + 1) * f->bytes <= g->room;
}

// A mutex is not fair: a thread that uploads row after row, each upload under the lock, takes it again before one that
// waits for it wakes up, and a message of another thread would wait as long as the uploads go on. So who wants the lock
// queues for it, and the uploading thread behind them: a message waits for the upload that is on its way.
static inline void shim_rows_lock(shim_rows* g)
{
	pthread_mutex_lock(&g->next);
	pthread_mutex_lock(&g->lock);
	pthread_mutex_unlock(&g->next);
}

// Uploads what is gathered. Under the lock; the texture it returns (or NULL) is let go of after the lock is.
static inline void* shim_rows_out(shim_rows* g)
{
	if (!g->count)
		return NULL;
	shim_rows_sending = 1;
	g->send(&g->first, g->count, g->data);
	shim_rows_sending = 0;
	g->count = 0;
	__atomic_store_n(&g->held, 0, __ATOMIC_RELEASE);
	return g->first.texture;
}

// Before any message: uploads what is gathered.
static inline void shim_rows_flush(shim_rows* g)
{
	if (!__atomic_load_n(&g->held, __ATOMIC_ACQUIRE) || shim_rows_sending)
		return;
	// (another thread's rows, sent before the message of the row this thread looks at: they do not count for that one)
	bool looking = shim_rows_seen.looking;
	shim_rows_seen.looking = false;
	shim_rows_lock(g);
	void* done = shim_rows_out(g);
	pthread_mutex_unlock(&g->lock);
	if (done)
		g->let_go(done);
	shim_rows_seen.looking = looking;
}

// Begins an upload with `row`: with room for the rows that can still follow it. Not where none can (the last row of its level, a
// 1x1 texture) or no second one has room. The room is kept, so an app that uploads single rows pays for it once. Under the lock.
static inline bool shim_rows_begin(shim_rows* g, const shim_row* row)
{
	uint64_t n = SHIM_ROWS_MAX / row->bytes;
	if (n > row->rest)
		n = row->rest;
	if (n < 2)
		return false;
	if (g->room < n * row->bytes) {
		free(g->data);
		g->data = (char*) malloc(n * row->bytes);
		g->room = g->data ? n * row->bytes : 0;
		if (!g->data)
			return false;
	}
	g->first = *row;
	g->keep(row->texture);
	__atomic_store_n(&g->held, 1, __ATOMIC_RELEASE);
	return true;
}

// Reads something of every page of a row, before the lock is taken: a bad pointer of the app faults here, and a crash handler
// that sends a message, from this thread or another, does not find the lock taken by the thread that crashed.
static inline void shim_rows_touch(const void* bytes, uint64_t n)
{
	const volatile char* b = (const volatile char*) bytes;
	for (uint64_t i = 0; i < n; i += 4096)
		(void) b[i];
	(void) b[n - 1];
}

// Takes a row of an upload: it waits for the rows after it, or for the next message. false: not taken, the caller uploads it.
static inline bool shim_rows_put(shim_rows* g, const shim_row* row, const void* bytes)
{
	if (shim_rows_sending || row->bytes > SHIM_ROWS_MAX || __atomic_load_n(&g->state, __ATOMIC_ACQUIRE) != SHIM_ROWS_ON)
		return false;
	if (shim_rows_seen.looking)  // the row this thread looks at, handed on: it must be seen, whatever another thread saw by now
		return false;
	shim_rows_touch(bytes, row->bytes);
	shim_rows_lock(g);
	while (g->count && !shim_rows_follows(g, row)) {
		// its texture goes before this row is there: the message a last release sends would upload the row alone
		void* done = shim_rows_out(g);
		pthread_mutex_unlock(&g->lock);
		g->let_go(done);
		shim_rows_lock(g);
	}
	bool taken = g->count || shim_rows_begin(g, row);
	if (taken)
		memcpy(g->data + g->count++ * row->bytes, bytes, row->bytes);
	pthread_mutex_unlock(&g->lock);
	return taken;
}
#endif
