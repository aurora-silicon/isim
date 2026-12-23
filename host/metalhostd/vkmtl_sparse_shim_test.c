// x86Sim: tests of vkmtl_sparse_shim.h (sparse heap page sizes through MetalSerializer, the carrier libsimshim builds
// and metalhostd reads, placement heap ranges), on Linux:
//   cc -O1 -Wall -o vkmtl_sparse_shim_test vkmtl_sparse_shim_test.c -lpthread && ./vkmtl_sparse_shim_test
#include <stdio.h>
#include "vkmtl_sparse_shim.h"

static int failures;
#define CHECK(c) do { if (!(c)) { printf("FAIL %s:%d: %s\n", __FILE__, __LINE__, #c); failures++; } } while (0)

static void test_page_sizes(void) {
	CHECK(vkmtl_sparse_page_bytes(101) == 16384 && vkmtl_sparse_page_bytes(102) == 65536 && vkmtl_sparse_page_bytes(103) == 262144);
	CHECK(vkmtl_sparse_page_bytes(0) == 0 && vkmtl_sparse_page_bytes(100) == 0 && vkmtl_sparse_page_bytes(104) == 0);
	for (int64_t e = 101; e <= 103; e++) CHECK(vkmtl_sparse_page_enum(vkmtl_sparse_page_bytes(e)) == e);
	CHECK(vkmtl_sparse_page_enum(4096) == 0);
}

static void test_heap_tag(void) {
	const uint32_t pages[] = { 16384, 65536, 262144 };
	const uint64_t sizes[] = { 0, 1, 16383, 16384, 16385, 65536, 100000, 262144, 262145, 1ull << 33, (1ull << 33) + 5 };
	for (unsigned p = 0; p < 3; p++)
		for (unsigned s = 0; s < sizeof(sizes) / sizeof(sizes[0]); s++) {
			uint64_t got = 0, want = (sizes[s] ? sizes[s] : 1);
			want = (want + pages[p] - 1) / pages[p] * pages[p];
			uint32_t page = vkmtl_sparse_heap_untag(vkmtl_sparse_heap_tag(sizes[s], pages[p]), &got);
			CHECK(page == pages[p]);
			CHECK(got == want);
		}
	// untagged sizes: 16 KiB pages, whole pages
	uint64_t got = 0;
	CHECK(vkmtl_sparse_heap_untag(4 * 16384, &got) == 16384 && got == 4 * 16384);
	CHECK(vkmtl_sparse_heap_untag(100000, &got) == 16384 && got == 7 * 16384);
	CHECK(vkmtl_sparse_heap_untag(0, &got) == 16384 && got == 16384);
	// a tagged size keeps the page size's code below every page size
	CHECK((vkmtl_sparse_heap_tag(5, 262144) & VKMTL_SPARSE_TAG_BITS) == 3);
}

static void test_carrier(void) {
	vkmtl_sparse_carrier c;
	vkmtl_sparse_carrier_reset(&c);
	CHECK(vkmtl_sparse_carrier_bytes(&c) == 16);
	for (unsigned i = 0; i < VKMTL_SPARSE_CARRIER_MAX_OPS; i++) {
		vkmtl_sparse_carrier_op* o = vkmtl_sparse_carrier_add(&c, VKMTL_SPARSE_OP_TEXTURE_UPDATE, i & 1);
		CHECK(o != NULL);
		if (!o) return;
		CHECK(o->target == VKMTL_SPARSE_CARRIER_NONE && o->source == VKMTL_SPARSE_CARRIER_NONE && o->heap == VKMTL_SPARSE_CARRIER_NONE);
		CHECK(o->page == ~0ull);
		o->target = i;
		o->region[3] = o->region[4] = o->region[5] = 1;
	}
	CHECK(vkmtl_sparse_carrier_add(&c, VKMTL_SPARSE_OP_TEXTURE_UPDATE, 0) == NULL);
	CHECK(vkmtl_sparse_carrier_bytes(&c) == 16 + 31 * 128 && vkmtl_sparse_carrier_bytes(&c) <= 4096);

	vkmtl_sparse_carrier got;
	CHECK(vkmtl_sparse_carrier_read(&c, vkmtl_sparse_carrier_bytes(&c), &got) == 31);
	CHECK(got.op[30].target == 30 && got.op[1].mode == 1);
	// a longer buffer (MetalSerializer's staging buffer from the bytes on) reads the same
	CHECK(vkmtl_sparse_carrier_read(&c, sizeof(c) + 4096, &got) == 31);
	// short: malformed; no magic: not a carrier
	CHECK(vkmtl_sparse_carrier_read(&c, vkmtl_sparse_carrier_bytes(&c) - 1, &got) == -2);
	CHECK(vkmtl_sparse_carrier_read(&c, 15, &got) == -1);
	CHECK(vkmtl_sparse_carrier_read(NULL, 4096, &got) == -1);
	vkmtl_sparse_carrier d = c;
	d.head.magic ^= 1;
	CHECK(vkmtl_sparse_carrier_read(&d, sizeof(d), &got) == -1);
	d = c;
	d.head.version = 2;
	CHECK(vkmtl_sparse_carrier_read(&d, sizeof(d), &got) == -2);
	d = c;
	d.head.count = 32;
	CHECK(vkmtl_sparse_carrier_read(&d, sizeof(d) + 128, &got) == -2);
	d = c;
	d.head.pad = 1;
	CHECK(vkmtl_sparse_carrier_read(&d, sizeof(d), &got) == -2);
	vkmtl_sparse_carrier_reset(&d);
	CHECK(vkmtl_sparse_carrier_read(&d, 16, &got) == 0);
	// what was read stays what it was when the app writes there again
	d = c;
	CHECK(vkmtl_sparse_carrier_read(&d, sizeof(d), &got) == 31);
	memset(&d, 0xff, sizeof(d));
	CHECK(got.head.count == 31 && got.op[30].target == 30 && got.op[30].page == ~0ull && got.op[30].region[3] == 1);
	// a refused change (kind 0) travels like any op: metalhostd refuses it by kind
	vkmtl_sparse_carrier_reset(&c);
	CHECK(vkmtl_sparse_carrier_add(&c, VKMTL_SPARSE_OP_REFUSED, 0) != NULL);
	CHECK(vkmtl_sparse_carrier_read(&c, vkmtl_sparse_carrier_bytes(&c), &got) == 1 && got.op[0].kind == VKMTL_SPARSE_OP_REFUSED);
}

static void test_op_pages(void) {
	vkmtl_sparse_carrier c;
	vkmtl_sparse_carrier_reset(&c);
	vkmtl_sparse_carrier_op* t = vkmtl_sparse_carrier_add(&c, VKMTL_SPARSE_OP_TEXTURE_UPDATE, 0);
	t->region[3] = 2, t->region[4] = 3, t->region[5] = 1;
	t->level = 0;
	CHECK(vkmtl_sparse_op_pages(t, 2, 65536, 16384) == 6);
	t->level = 2;   // the tail, whatever the region
	CHECK(vkmtl_sparse_op_pages(t, 2, 65536, 16384) == 4);
	CHECK(vkmtl_sparse_op_pages(t, 2, 65536, 65536) == 1);
	vkmtl_sparse_carrier_op* b = vkmtl_sparse_carrier_add(&c, VKMTL_SPARSE_OP_BUFFER_UPDATE, 0);
	b->region[0] = 7, b->region[1] = 5;
	CHECK(vkmtl_sparse_op_pages(b, 0, 0, 16384) == 5);
}

static void test_places(void) {
	// heap 1: [0, 64K) resource 10, [128K, 192K) resource 11; heap 2: [0, 1M) resource 20
	vkmtl_place_add(1, 10, 0, 65536);
	vkmtl_place_add(1, 11, 131072, 65536);
	vkmtl_place_add(2, 20, 0, 1 << 20);
	vkmtl_place_add(1, 12, 300000, 0);   // empty: holds nothing
	uint64_t lo = 0, hi = 0;
	CHECK(vkmtl_place_overlap(1, 65536, 131072, &lo, &hi) == 0);          // the gap
	CHECK(vkmtl_place_overlap(1, 65535, 65536 + 16384, &lo, &hi) == 10 && lo == 0 && hi == 65536);
	CHECK(vkmtl_place_overlap(1, 131072 + 65536 - 1, 1 << 20, NULL, NULL) == 11);
	CHECK(vkmtl_place_overlap(1, 196608, 1 << 30, NULL, NULL) == 0);
	CHECK(vkmtl_place_overlap(3, 0, ~0ull, NULL, NULL) == 0);
	vkmtl_place_remove(1, 10);
	CHECK(vkmtl_place_overlap(1, 0, 65536, NULL, NULL) == 0);
	CHECK(vkmtl_place_overlap(1, 0, 1 << 20, NULL, NULL) == 11);
	vkmtl_place_remove(1, 0);   // no resource: nothing
	CHECK(vkmtl_place_overlap(1, 0, 1 << 20, NULL, NULL) == 11);
	vkmtl_place_forget(1);
	CHECK(vkmtl_place_overlap(1, 0, ~0ull, NULL, NULL) == 0);
	CHECK(vkmtl_place_overlap(2, 4096, 8192, NULL, NULL) == 20);
	vkmtl_place_forget(2);
	CHECK(vkmtl_places()->n == 0);
	// many: removal keeps the others
	for (uint64_t i = 1; i <= 1000; i++) vkmtl_place_add(5, i, i * 16384, 16384);
	for (uint64_t i = 2; i <= 1000; i += 2) vkmtl_place_remove(5, i);
	CHECK(vkmtl_places()->n == 500);
	CHECK(vkmtl_place_overlap(5, 3 * 16384, 3 * 16384 + 1, NULL, NULL) == 3);
	CHECK(vkmtl_place_overlap(5, 4 * 16384, 5 * 16384, NULL, NULL) == 0);
	vkmtl_place_forget(5);
}

int main(void) {
	test_page_sizes();
	test_heap_tag();
	test_carrier();
	test_op_pages();
	test_places();
	if (failures) {
		printf("%d failure(s)\n", failures);
		return 1;
	}
	printf("vkmtl_sparse_shim: all passed\n");
	return 0;
}
