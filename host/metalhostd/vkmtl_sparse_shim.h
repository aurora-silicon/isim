// x86Sim: the parts of sparse resources that libsimshim (simshim_mtl4.m) and metalhostd (vkmtl.m) share beside the
// wire (vkmtl_proto.h, requests 76-79, commands 95-96) and the carrier (vkmtl_sparse_carrier.h): a sparse heap's page
// size on its way through MetalSerializer, building and reading a carrier, and what a placement heap's own resources
// hold. Plain C so that it builds and is tested on Linux: vkmtl_sparse_shim_test.c
// (cc -O1 -Wall -o vkmtl_sparse_shim_test vkmtl_sparse_shim_test.c -lpthread && ./vkmtl_sparse_shim_test).
#ifndef VKMTL_SPARSE_SHIM_H
#define VKMTL_SPARSE_SHIM_H

#include <pthread.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>
#include "vkmtl_copy.h"
#include "vkmtl_sparse_carrier.h"

// MTLSparsePageSize (MTLSparsePageSize16 = 101, 64 = 102, 256 = 103) in bytes, 0 for anything else
static inline uint32_t vkmtl_sparse_page_bytes(int64_t mtlSparsePageSize) {
	return mtlSparsePageSize == 101 ? 16384u : mtlSparsePageSize == 102 ? 65536u : mtlSparsePageSize == 103 ? 262144u : 0u;
}
static inline int64_t vkmtl_sparse_page_enum(uint32_t bytes) {
	return bytes == 16384 ? 101 : bytes == 65536 ? 102 : bytes == 262144 ? 103 : 0;
}

// A Metal 3 sparse heap's page size. MetalSerializer sends a heap descriptor's size, resource options and type only
// (no sparsePageSize), so libsimshim sends a sparse heap's size rounded up to whole pages with the page size's code
// in the low 14 bits (1: 16 KiB, 2: 64 KiB, 3: 256 KiB) and metalhostd takes it off. A size with no code (0) or one
// libsimshim never sends (4 and up) is a size of 16 KiB pages, Metal's default.
#define VKMTL_SPARSE_TAG_BITS 16383ull
static inline uint64_t vkmtl_sparse_heap_tag(uint64_t size, uint32_t pageSize) {
	if (!vkmtl_sparse_page_enum(pageSize)) pageSize = 16384;
	uint64_t code = pageSize == 262144 ? 3 : pageSize == 65536 ? 2 : 1;
	if (!size) size = 1;
	return (size + pageSize - 1) / pageSize * pageSize | code;
}
// The page size (bytes) of a tagged size, and *size: the heap's size, whole pages (at least one).
static inline uint32_t vkmtl_sparse_heap_untag(uint64_t tagged, uint64_t* size) {
	uint64_t code = tagged & VKMTL_SPARSE_TAG_BITS, base = tagged & ~VKMTL_SPARSE_TAG_BITS;
	uint32_t page = code == 3 ? 262144u : code == 2 ? 65536u : 16384u;
	if (code > 3) base = tagged;   // not a tag: the size as it came
	if (!base) base = 1;
	*size = (base + page - 1) / page * page;
	return page;
}

// Building a carrier (libsimshim): ops are added until it is full, then it is sent with setBytes:length:atIndex:
// (vkmtl_sparse_carrier_bytes of it) and reset.
// An op of kind VKMTL_SPARSE_OP_REFUSED (0, vkmtl_sparse_carrier.h) is a mapping change libsimshim refused.
typedef struct {
	vkmtl_sparse_carrier_head head;
	vkmtl_sparse_carrier_op op[VKMTL_SPARSE_CARRIER_MAX_OPS];
} vkmtl_sparse_carrier;

static inline void vkmtl_sparse_carrier_reset(vkmtl_sparse_carrier* c) {
	memset(&c->head, 0, sizeof(c->head));
	c->head.magic = VKMTL_SPARSE_CARRIER_MAGIC;
	c->head.version = VKMTL_SPARSE_CARRIER_VERSION;
}
static inline size_t vkmtl_sparse_carrier_bytes(const vkmtl_sparse_carrier* c) {
	return sizeof(c->head) + c->head.count * sizeof(vkmtl_sparse_carrier_op);
}
// A new op (no objects, no page), NULL when the carrier is full.
static inline vkmtl_sparse_carrier_op* vkmtl_sparse_carrier_add(vkmtl_sparse_carrier* c, uint32_t kind, uint32_t mode) {
	if (c->head.count >= VKMTL_SPARSE_CARRIER_MAX_OPS) return NULL;
	vkmtl_sparse_carrier_op* o = &c->op[c->head.count++];
	memset(o, 0, sizeof(*o));
	o->kind = kind;
	o->mode = mode;
	o->target = o->source = o->heap = VKMTL_SPARSE_CARRIER_NONE;
	o->page = ~0ull;
	return o;
}

// Reading one (metalhostd) of the len bytes at p to *c, as those are the app's and may change (vkmtl_copy.h). How many ops it
// has (0 to MAX_OPS); -1: not a carrier (no magic: an ordinary bind at the carrier's index); -2: a malformed carrier (the
// magic, but a version, count, pad or length this metalhostd does not take).
static inline int vkmtl_sparse_carrier_read(const void* p, uint64_t len, vkmtl_sparse_carrier* c) {
	if (!p || len < sizeof(c->head)) return -1;
	vkmtl_copy_in(&c->head, p, sizeof(c->head));
	if (c->head.magic != VKMTL_SPARSE_CARRIER_MAGIC) return -1;
	if (c->head.version != VKMTL_SPARSE_CARRIER_VERSION || c->head.pad || c->head.count > VKMTL_SPARSE_CARRIER_MAX_OPS ||
	    len < vkmtl_sparse_carrier_bytes(c))
		return -2;
	vkmtl_copy_in(c->op, (const char*)p + sizeof(c->head), vkmtl_sparse_carrier_bytes(c) - sizeof(c->head));
	return (int)c->head.count;
}

// The pages a map op takes: a texture's region of tiles (a level at or past firstMipmapInTail: the slice's tail,
// tailBytes of pages), a buffer's count of tiles.
static inline uint64_t vkmtl_sparse_op_pages(const vkmtl_sparse_carrier_op* o, uint32_t firstMipmapInTail,
                                             uint64_t tailBytes, uint32_t pageSize) {
	if (o->kind == VKMTL_SPARSE_OP_BUFFER_UPDATE) return o->region[1];
	if (o->level >= firstMipmapInTail) return pageSize ? (tailBytes + pageSize - 1) / pageSize : 0;
	return o->region[3] * o->region[4] * o->region[5];
}

// What a placement heap's own resources hold (byte ranges of the heap, under the heap's key): a mapping of its pages
// over one of them is refused (metalhostd), never laid over it.
typedef struct { uint64_t heap, res, lo, hi; } vkmtl_place;
typedef struct {
	pthread_mutex_t mu;
	vkmtl_place* v;
	size_t n, cap;
} vkmtl_place_tab;

static inline vkmtl_place_tab* vkmtl_places(void) {
	static vkmtl_place_tab t = { PTHREAD_MUTEX_INITIALIZER, NULL, 0, 0 };
	return &t;
}
static inline void vkmtl_place_add(uint64_t heap, uint64_t res, uint64_t off, uint64_t size) {
	vkmtl_place_tab* t = vkmtl_places();
	if (!size) return;
	pthread_mutex_lock(&t->mu);
	if (t->n == t->cap) {
		t->cap = t->cap ? t->cap * 2 : 64;
		t->v = (vkmtl_place*)realloc(t->v, t->cap * sizeof(*t->v));
	}
	t->v[t->n++] = (vkmtl_place){ heap, res, off, off + size };
	pthread_mutex_unlock(&t->mu);
}
static inline void vkmtl_place_drop(uint64_t heap, uint64_t res, int all) {
	vkmtl_place_tab* t = vkmtl_places();
	pthread_mutex_lock(&t->mu);
	for (size_t i = 0; i < t->n;) {
		if (t->v[i].heap == heap && (all || t->v[i].res == res)) t->v[i] = t->v[--t->n];
		else i++;
	}
	pthread_mutex_unlock(&t->mu);
}
// Resource `res` of `heap` is gone / the heap is gone.
static inline void vkmtl_place_remove(uint64_t heap, uint64_t res) { if (res) vkmtl_place_drop(heap, res, 0); }
static inline void vkmtl_place_forget(uint64_t heap) { vkmtl_place_drop(heap, 0, 1); }
// The resource of `heap` whose bytes overlap [lo, hi) (and its range), 0 for none.
static inline uint64_t vkmtl_place_overlap(uint64_t heap, uint64_t lo, uint64_t hi, uint64_t* rlo, uint64_t* rhi) {
	vkmtl_place_tab* t = vkmtl_places();
	uint64_t found = 0;
	pthread_mutex_lock(&t->mu);
	for (size_t i = 0; i < t->n && !found; i++) {
		const vkmtl_place* p = &t->v[i];
		if (p->heap == heap && p->lo < hi && lo < p->hi) {
			found = p->res;
			if (rlo) *rlo = p->lo;
			if (rhi) *rhi = p->hi;
		}
	}
	pthread_mutex_unlock(&t->mu);
	return found;
}

#endif
