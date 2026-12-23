// x86Sim: -[MTLSimTexture replaceRegion:mipmapLevel:slice:withBytes:bytesPerRow:bytesPerImage:] gathers an image that is
// uploaded a row a call (simshim_rows.h: why, and how the order stays).
// - In every process: WebKit draws a page's WebGL in com.apple.WebKit.GPU, not in the app. The four-argument replaceRegion:
//   goes through the six-argument one (iOS 27.3); where it did not, its rows would go alone, in order all the same.
// - MTLSimDriver (iOS 27.3's, read) sends with xpc_connection_send_message and xpc_connection_send_message_with_reply_sync
//   only: both are interposed, for every connection of the process. libsimshim's own messages call shim_rows_before_message.
//   A driver that sends in another way would draw before the rows are there. So nothing is gathered but with a driver that was
//   read (drivers_read), and with that one only once the first row's upload was seen to wait for its answer (simshim_rows.h).
// - Gathered: one row of texels inside its level, of a 2D, 2D array or cube texture in a plain color format that
//   MTLSimDriver keeps as it is. Not where the bytes are reached without a message: a texture (or a view of one) over a
//   buffer or an IOSurface, one MTLSimDriver writes itself (backingBuffer), a shareable one; nor a sparse one.
#include "simshim_real.h"
#include "simshim_rows.h"
#include <dlfcn.h>
#include <mach-o/dyld.h>
#include <objc/message.h>
#include <objc/runtime.h>
#include <stdio.h>
#include <uuid/uuid.h>
#include <xpc/xpc.h>

#ifndef DYLD_INTERPOSE  // (simshim_rows_driver_test.c has its own)
#define DYLD_INTERPOSE(_replacement, _replacee) \
	__attribute__((used)) static struct { const void* replacement; const void* replacee; } _interpose_##_replacee \
	__attribute__((section("__DATA,__interpose"))) = { (const void*) (unsigned long) &_replacement, (const void*) (unsigned long) &_replacee };
#endif

extern id objc_retain(id);
extern void objc_release(id);

typedef struct { uint64_t origin[3], size[3]; } region;  // MTLRegion
typedef void (*replace_fn)(id, SEL, region, uint64_t, uint64_t, const void*, uint64_t, uint64_t);
static replace_fn replace_orig;
static SEL s_replace;

// what a texture says of itself: each getter's name and the first letter of what it answers
enum { TYPE, FORMAT, KEPT, WIDTH, HEIGHT, MIPS, ARRAY, PARENT, BUFFER, BACKING, SURFACE, SPARSE, SHAREABLE, GETTERS };
static const struct { const char* name; char type; } getters[GETTERS] = {
	{ "textureType", 'Q' }, { "pixelFormat", 'Q' }, { "decompressedPixelFormat", 'Q' }, { "width", 'Q' }, { "height", 'Q' },
	{ "mipmapLevelCount", 'Q' }, { "arrayLength", 'Q' }, { "parentTexture", '@' }, { "buffer", '@' }, { "backingBuffer", '@' },
	{ "iosurface", '^' }, { "isSparse", 'B' }, { "isShareable", 'B' },
};
static SEL s_get[GETTERS];
static uint64_t number(id t, int what) { return ((uint64_t (*)(id, SEL)) objc_msgSend)(t, s_get[what]); }
static void* pointer(id t, int what) { return ((void* (*)(id, SEL)) objc_msgSend)(t, s_get[what]); }
static bool yes(id t, int what) { return ((bool (*)(id, SEL)) objc_msgSend)(t, s_get[what]); }

// Metal's own pixel format table, as simshim_sizes.c reads it
typedef struct {
	const char* name;
	uint32_t flags, pad;
	uint64_t q10, bytes;
	uint64_t more[19];
} pf_info;
enum { BLOCKS = 1 << 10 };                                     // flags: a texel is not on its own
enum { TYPE_2D = 2, TYPE_2D_ARRAY = 3, TYPE_CUBE = 5 };        // MTLTextureType
enum { FORMAT_GBGR422 = 240 };                                 // MTLPixelFormat: from here on 4:2:2, depth, stencil and extended range
static pf_info (*format_info)(id, unsigned long);

// The bytes of `r` where it is a row this gathers (see above), else 0. *rest: how many rows its level has from it on.
static uint64_t row_bytes(id t, const region* r, uint64_t level, uint64_t slice, uint64_t* rest)
{
	if (r->size[1] != 1 || r->size[2] != 1 || r->origin[2] || !r->size[0])
		return 0;
	uint64_t type = number(t, TYPE), format = number(t, FORMAT);
	if ((type != TYPE_2D && type != TYPE_2D_ARRAY && type != TYPE_CUBE) || format >= FORMAT_GBGR422 || format != number(t, KEPT))
		return 0;
	if (level >= number(t, MIPS) || slice >= number(t, ARRAY) * (type == TYPE_CUBE ? 6 : 1))
		return 0;
	uint64_t w = number(t, WIDTH) >> level, h = number(t, HEIGHT) >> level;
	w = w ? w : 1, h = h ? h : 1;
	if (r->origin[0] >= w || r->size[0] > w - r->origin[0] || r->origin[1] >= h)
		return 0;
	for (id p = t; p; p = (id) pointer(p, PARENT))
		if (pointer(p, BUFFER) || pointer(p, BACKING) || pointer(p, SURFACE) || yes(p, SPARSE) || yes(p, SHAREABLE))
			return 0;
	*rest = h - r->origin[1];
	pf_info f = format_info(NULL, format);
	return f.flags & BLOCKS ? 0 : f.bytes * r->size[0];
}

static uint64_t rows_uploads, rows_sent;  // uploads of gathered rows, and the rows in them; written under the lock
static void rows_send(const shim_row* f, uint64_t count, const void* data)
{
	const region r = { { f->x, f->y, 0 }, { f->width, count, 1 } };
	replace_orig((id) f->texture, s_replace, r, f->level, f->slice, data, f->bytes, 0);
	__atomic_store_n(&rows_sent, rows_sent + count, __ATOMIC_RELAXED);
	__atomic_store_n(&rows_uploads, rows_uploads + 1, __ATOMIC_RELEASE);
	static bool said;  // (under the lock)
	if (count > 1 && !said) {
		said = true;
		fprintf(stderr, "simshim: rows of an upload go together: the first %llu went in one\n", (unsigned long long) count);
	}
}
static void rows_keep(void* t) { objc_retain((id) t); }
static void rows_let_go(void* t) { objc_release((id) t); }
static shim_rows rows = { .send = rows_send, .keep = rows_keep, .let_go = rows_let_go,
	.next = PTHREAD_MUTEX_INITIALIZER, .lock = PTHREAD_MUTEX_INITIALIZER };

// whether rows are gathered, or the first one is still to come; for simshim.c's hooks line too
__attribute__((visibility("hidden"))) bool shim_rows_on(void)
{
	return __atomic_load_n(&rows.state, __ATOMIC_ACQUIRE) != SHIM_ROWS_OFF;
}
static const char* rows_why;  // they go one by one
static void rows_one_by_one(const char* why)
{
	__atomic_store_n(&rows_why, why, __ATOMIC_RELEASE);
	fprintf(stderr, "simshim: rows of an upload go one by one: %s\n", why);
}
static void rows_replace(id self, SEL sel, region r, uint64_t level, uint64_t slice, const void* bytes, uint64_t bpr, uint64_t bpi)
{
	uint64_t rest = 0, n = bytes && shim_rows_on() ? row_bytes(self, &r, level, slice, &rest) : 0;
	if (n && bpr >= n) {
		const shim_row row = { self, r.origin[0], r.origin[1], r.size[0], n, level, slice, rest };
		if (shim_rows_put(&rows, &row, bytes))
			return;
		if (shim_rows_ask(&rows)) {
			replace_orig(self, sel, r, level, slice, bytes, bpr, bpi);
			const char* why = shim_rows_asked(&rows);
			if (why)
				rows_one_by_one(why);
			return;
		}
	}
	replace_orig(self, sel, r, level, slice, bytes, bpr, bpi);
}

// The MTLSimDrivers somebody has read, by the LC_UUID of the file. To read before a line is added here:
// - It sends with the two interposed functions only (its undefined symbols: test_simshim_rows.py looks at an installed one's).
// - replaceRegion: with one row is one message, and returns once the answer is there.
// - Which textures' bytes are reached without a message: row_bytes leaves those alone.
static const uint8_t drivers_read[][16] = {
	// iOS 27.3 (24C64), MTLSimDriver 384.7
	{ 0x6a, 0x4e, 0xc9, 0x89, 0xe7, 0xa5, 0x39, 0xbf, 0xb9, 0x33, 0xdc, 0x18, 0x1e, 0xaa, 0x39, 0x4f },
};
// NULL, or why the image that holds the class `tex` is none of them. (Its method's code says nothing about that: simshim.c's
// wrapper for compressed textures is in front of it by now.)
static const char* rows_driver(Class tex)
{
	static char unread[96];
	Dl_info at;
	if (!dladdr((const void*) tex, &at) || !at.dli_fbase)
		return "MTLSimTexture is in no image";
	const struct mach_header_64* h = (const struct mach_header_64*) at.dli_fbase;
	const struct load_command* lc = (const struct load_command*) (h + 1);
	for (uint32_t i = 0; h->magic == MH_MAGIC_64 && i < h->ncmds; i++, lc = (const struct load_command*) ((const char*) lc + lc->cmdsize)) {
		if (lc->cmd != LC_UUID)
			continue;
		const uint8_t* id = ((const struct uuid_command*) lc)->uuid;
		for (size_t d = 0; d < sizeof drivers_read / sizeof *drivers_read; d++)
			if (!memcmp(id, drivers_read[d], sizeof drivers_read[d]))
				return NULL;
		uuid_string_t name;
		uuid_unparse_upper(id, name);
		snprintf(unread, sizeof unread, "nobody has read this MTLSimDriver yet (%s)", name);
		return unread;
	}
	return "MTLSimDriver has no LC_UUID";
}

// NULL, or what of this runtime's MTLSimTexture is not as it was written for
static const char* rows_install(Class tex)
{
	const char* why = rows_driver(tex);
	if (why)
		return why;
	static const char name[] = "replaceRegion:mipmapLevel:slice:withBytes:bytesPerRow:bytesPerImage:";
	s_replace = sel_registerName(name);
	Method m = class_getInstanceMethod(tex, s_replace);
	Protocol* p = objc_getProtocol("MTLTexture");
	struct objc_method_description want = { 0 };
	if (p)
		want = protocol_getMethodDescription(p, s_replace, true, true);
	if (!m || !want.types || strcmp(method_getTypeEncoding(m), want.types) != 0)
		return "MTLSimTexture has another replaceRegion:";
	for (int i = 0; i < GETTERS; i++) {
		s_get[i] = sel_registerName(getters[i].name);
		Method g = class_getInstanceMethod(tex, s_get[i]);
		if (!g || method_getTypeEncoding(g)[0] != getters[i].type)
			return "MTLSimTexture has other getters";
	}
	format_info = (pf_info (*)(id, unsigned long)) dlsym(RTLD_DEFAULT, "MTLPixelFormatGetInfoForDevice");
	if (!format_info)
		return "Metal's pixel format table is not found";
	replace_orig = (replace_fn) method_getImplementation(m);
	__atomic_store_n(&rows.state, SHIM_ROWS_ASKED, __ATOMIC_RELEASE);
	if (!class_addMethod(tex, s_replace, (IMP) rows_replace, method_getTypeEncoding(m)))
		method_setImplementation(m, (IMP) rows_replace);
	return NULL;
}
static bool rows_done;
static void rows_added(const struct mach_header* mh, intptr_t slide)
{
	(void) mh; (void) slide;
	if (__atomic_load_n(&rows_done, __ATOMIC_ACQUIRE))
		return;
	Class tex = objc_getClass("MTLSimTexture");
	if (!tex || __atomic_exchange_n(&rows_done, true, __ATOMIC_ACQ_REL))
		return;
	const char* why = rows_install(tex);
	if (why)
		rows_one_by_one(why);
}
__attribute__((constructor)) static void shim_rows_setup(void)
{
	_dyld_register_func_for_add_image(rows_added);
}

// after each dlopen (simshim.c shim_metal_dlopen): MTLSimDriver's classes are registered by then
__attribute__((visibility("hidden"))) void shim_rows_load(void)
{
	if (__atomic_load_n(&rows_done, __ATOMIC_ACQUIRE))
		return;
	// (first: another thread's dlopen may bring both classes at any moment)
	bool device = objc_getClass("MTLSimDevice") != NULL;
	rows_added(NULL, 0);
	if (device && !__atomic_exchange_n(&rows_done, true, __ATOMIC_ACQ_REL))
		rows_one_by_one("MTLSimDriver has no MTLSimTexture");
}

// For a test that can look it up (tests/metal/coverage: rows_in_one_upload), as gathered rows leave the same bytes as others: how
// many uploads of gathered rows there were, and of how many rows. NULL while rows are gathered, else why they are not.
__attribute__((visibility("default"))) const char* x86sim_texture_rows(uint64_t* uploads, uint64_t* sent)
{
	*uploads = __atomic_load_n(&rows_uploads, __ATOMIC_ACQUIRE);
	*sent = __atomic_load_n(&rows_sent, __ATOMIC_RELAXED);
	int state = __atomic_load_n(&rows.state, __ATOMIC_ACQUIRE);
	const char* why = __atomic_load_n(&rows_why, __ATOMIC_ACQUIRE);
	return state == SHIM_ROWS_ON ? NULL : state == SHIM_ROWS_ASKED ? "no row has shown yet how MTLSimDriver uploads" :
	       why ? why : "MTLSimDriver is not loaded";
}

// before a message that libsimshim sends itself: interposing leaves its own calls alone
__attribute__((visibility("hidden"))) void shim_rows_before_message(void)
{
	shim_rows_flush(&rows);
}
static void rows_send_message(xpc_connection_t c, xpc_object_t m)
{
	shim_rows_flush(&rows);
	SHIM_REAL(xpc_connection_send_message)(c, m);
	shim_rows_saw(false);
}
DYLD_INTERPOSE(rows_send_message, xpc_connection_send_message)
static xpc_object_t rows_send_message_sync(xpc_connection_t c, xpc_object_t m)
{
	shim_rows_flush(&rows);
	xpc_object_t answer = SHIM_REAL(xpc_connection_send_message_with_reply_sync)(c, m);
	shim_rows_saw(answer && xpc_get_type(answer) == XPC_TYPE_DICTIONARY);
	return answer;
}
DYLD_INTERPOSE(rows_send_message_sync, xpc_connection_send_message_with_reply_sync)
