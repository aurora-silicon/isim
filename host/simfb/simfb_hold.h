// x86Sim: udmabuf has no implicit fence between the compositor and the next GPU write.
#ifndef SIMFB_HOLD_H
#define SIMFB_HOLD_H

#include <errno.h>
#include <pthread.h>
#include <stdatomic.h>
#include <stdbool.h>
#include <stdint.h>
#include <stdlib.h>
#include <time.h>

struct simfb_hold_display {
	_Atomic bool connected, all_releasing;
};
struct simfb_hold_frame { uint32_t sid; uint64_t seq; };
struct simfb_hold_client {
	struct simfb_hold_client* next;
	struct simfb_hold_display* display;
	uint64_t id;
	bool releases;
	struct simfb_hold_frame* frames;
	size_t count, capacity;
};
struct simfb_hold_stats { uint64_t waits, wait_ns, timeouts; };
struct simfb_hold_gate {
	pthread_mutex_t lock;
	pthread_cond_t cond;
	struct simfb_hold_client* clients;
	uint64_t next_id;
	long wait_ms;
	_Atomic bool active;
	struct simfb_hold_stats stats;
};
#define SIMFB_HOLD_INIT { .lock = PTHREAD_MUTEX_INITIALIZER, .cond = PTHREAD_COND_INITIALIZER, .wait_ms = 25 }

// x86Sim: dump_q owns the connections. Publish one decision per display for SwapBegin.
// Commits have only IOSurface IDs, so they check for readers across all displays.
static inline void simfb_hold_update(struct simfb_hold_gate* g, struct simfb_hold_display* d) {
	bool connected = false, all = true, any = false;
	for (struct simfb_hold_client* c = g->clients; c; c = c->next) {
		any |= c->releases;
		if (c->display == d) { connected = true; all &= c->releases; }
	}
	atomic_store(&g->active, any && g->wait_ms > 0);
	atomic_store(&d->connected, connected);
	atomic_store(&d->all_releasing, connected && all && g->wait_ms > 0);
}

static inline long simfb_inflight(const struct simfb_hold_display* d, bool overridden, long limit) {
	if (overridden) return limit;
	return atomic_load(&d->all_releasing) ? 2 : 1;
}

static inline struct simfb_hold_client* simfb_hold_connect(struct simfb_hold_gate* g, struct simfb_hold_display* d) {
	struct simfb_hold_client* c = calloc(1, sizeof(*c));
	if (!c) return NULL;
	pthread_mutex_lock(&g->lock);
	c->display = d;
	c->id = ++g->next_id;
	c->next = g->clients;
	g->clients = c;
	simfb_hold_update(g, d);
	pthread_mutex_unlock(&g->lock);
	return c;
}

static inline void simfb_hold_hello(struct simfb_hold_gate* g, struct simfb_hold_client* c, uint64_t flags) {
	if (!(flags & 1)) return;
	pthread_mutex_lock(&g->lock);
	c->releases = true;
	simfb_hold_update(g, c->display);
	pthread_mutex_unlock(&g->lock);
}

static inline void simfb_hold_drop(struct simfb_hold_gate* g, struct simfb_hold_client* c) {
	pthread_mutex_lock(&g->lock);
	struct simfb_hold_client** p = &g->clients;
	while (*p != c) p = &(*p)->next;
	*p = c->next;
	simfb_hold_update(g, c->display);
	if (c->releases && c->count) pthread_cond_broadcast(&g->cond);
	pthread_mutex_unlock(&g->lock);
	free(c->frames);
	free(c);
}

// x86Sim: the idle-screen FRAME can beat HELLO. Remember up to the export cache size
// for legacy viewers, but never evict an outstanding hold after HELLO.
static inline bool simfb_hold_frame(struct simfb_hold_gate* g, struct simfb_hold_client* c, uint32_t sid, uint64_t seq) {
	if (g->wait_ms <= 0) return true;
	pthread_mutex_lock(&g->lock);
	size_t i = 0;
	while (i < c->count && c->frames[i].sid != sid) i++;
	if (i == c->capacity) {
		if (c->capacity && !c->releases) {
			i = 0;
			for (size_t j = 1; j < c->count; j++)
				if (c->frames[j].seq < c->frames[i].seq) i = j;
		} else {
			size_t n = c->capacity ? c->capacity * 2 : 16;
			void* frames = realloc(c->frames, n * sizeof(*c->frames));
			if (!frames) { pthread_mutex_unlock(&g->lock); return false; }
			c->frames = frames;
			c->capacity = n;
		}
	}
	if (i == c->count) c->count++;
	c->frames[i] = (struct simfb_hold_frame){ sid, seq };
	pthread_mutex_unlock(&g->lock);
	return true;
}

static inline void simfb_hold_release(struct simfb_hold_gate* g, struct simfb_hold_client* c, uint32_t sid, uint64_t seq) {
	pthread_mutex_lock(&g->lock);
	for (size_t i = 0; i < c->count; i++) {
		if (c->frames[i].sid != sid || seq < c->frames[i].seq) continue;
		c->frames[i] = c->frames[--c->count];
		pthread_cond_broadcast(&g->cond);
		break;
	}
	pthread_mutex_unlock(&g->lock);
}

static inline bool simfb_held_locked(struct simfb_hold_gate* g, const uint32_t* ids, size_t n) {
	for (struct simfb_hold_client* c = g->clients; c; c = c->next) {
		if (!c->releases) continue;
		for (size_t i = 0; i < c->count; i++)
			for (size_t j = 0; j < n; j++)
				if (c->frames[i].sid == ids[j]) return true;
	}
	return false;
}

static inline uint64_t simfb_hold_now_ns(void) {
	struct timespec t;
	clock_gettime(CLOCK_MONOTONIC, &t);
	return (uint64_t)t.tv_sec * 1000000000ull + t.tv_nsec;
}

// x86Sim: one deadline per commit, even for several targets or viewers.
// A timeout lets this commit through without releasing the viewer's buffer.
static inline bool simfb_hold_wait(struct simfb_hold_gate* g, const uint32_t* ids, size_t n, struct simfb_hold_stats* stats) {
	pthread_mutex_lock(&g->lock);
	if (!simfb_held_locked(g, ids, n)) { pthread_mutex_unlock(&g->lock); return false; }
	uint64_t start = simfb_hold_now_ns();
	struct timespec until;
	clock_gettime(CLOCK_REALTIME, &until);
	until.tv_nsec += (g->wait_ms % 1000) * 1000000;
	until.tv_sec += g->wait_ms / 1000 + until.tv_nsec / 1000000000;
	until.tv_nsec %= 1000000000;
	do {
		int err = pthread_cond_timedwait(&g->cond, &g->lock, &until);
		if (err == ETIMEDOUT) g->stats.timeouts++;
		if (err) break;
	} while (simfb_held_locked(g, ids, n));
	g->stats.waits++;
	g->stats.wait_ns += simfb_hold_now_ns() - start;
	*stats = g->stats;
	pthread_mutex_unlock(&g->lock);
	return true;
}

#endif
