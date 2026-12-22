// x86Sim: MTLIO pack files and their chunk codecs (simshim_mtlio_codec.h).
//
// The pack file, as Metal's MTLIOCreateCompressionContext writes it and its compressed file handles read it (learned
// from how macOS Metal behaves; no code or table is taken from it):
// - a 24-byte header: the magic 0xbadc0fee, 32 zero bits, the chunk size and the number of chunks (all little-endian;
//   the last two 64-bit);
// - one 24-byte entry per chunk: a flag byte (1: compressed, 0: stored as it is), 7 bytes of padding (Metal leaves
//   whatever was in memory there; written as zeros here and never read), the chunk's offset in the file and its
//   stored size (64-bit each);
// - the chunks' data, in order, right after the table.
// The data is cut into chunks of the chunk size (the last one shorter). Each is compressed on its own with
// libcompression's buffer API, with room for at most the chunk size; a chunk that does not fit is stored as it is.
// The file names neither its method (the app passes the method again when it opens the file) nor the length of the
// data: a handle's length is chunk size times count. The methods are libcompression's ZLIB (raw DEFLATE, level 5),
// LZFSE, LZ4_RAW (one raw LZ4 block, no frame), LZMA (the xz container, preset 6) and LZBITMAP.
//
// The codecs come from public specifications and open-source code only:
// - zlib: the runtime's own libz (zlib licence), raw DEFLATE (RFC 1951) set up as compression.h documents it,
//   deflateInit2(5, Z_DEFLATED, -15, 8, Z_DEFAULT_STRATEGY);
// - LZMA: the runtime's own liblzma (xz-utils: public domain / 0BSD), the xz container, preset 6;
// - LZFSE: Apple's open-source reference lzfse (BSD-3-Clause; linux/arm64jit/third_party/lzfse, with its LICENSE);
// - LZ4: written here from the LZ4 block format specification (doc/lz4_Block_format.md in github.com/lz4/lz4);
// - LZBitmap has no public specification: it is refused by name.
// libz and liblzma are opened with dlopen when first used, so no process gains a dependency it does not use.
#include "simshim_mtlio_codec.h"

#include <dlfcn.h>
#include <errno.h>
#include <fcntl.h>
#include <pthread.h>
#include <stdarg.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/stat.h>
#include <sys/types.h>
#include <unistd.h>
#include <zlib.h>

#include "lzfse/lzfse.h"
#include "lzfse/lzfse_internal.h"

#ifdef __APPLE__
#define LIBZ_PATH "/usr/lib/libz.1.dylib"
#define LIBLZMA_PATH "/usr/lib/liblzma.5.dylib"
#else
#define LIBZ_PATH "libz.so.1"
#define LIBLZMA_PATH "liblzma.so.5"
#endif

// ---------------------------------------------------------------------------------------------------------------------
// The libraries

// liblzma's public API (lzma.h: the iOS SDK has the library but not the header), the two calls used
enum { XZ_OK = 0, XZ_CHECK_CRC64 = 4, XZ_PRESET = 6 };
#define XZ_MEMLIMIT ((uint64_t)256 << 20)  // preset 9 needs 65 MiB to decode; a stream asking for more is refused
typedef int (*xz_encode_fn)(uint32_t preset, int check, const void* allocator, const uint8_t* in, size_t in_size,
	uint8_t* out, size_t* out_pos, size_t out_size);
typedef int (*xz_decode_fn)(uint64_t* memlimit, uint32_t flags, const void* allocator, const uint8_t* in,
	size_t* in_pos, size_t in_size, uint8_t* out, size_t* out_pos, size_t out_size);

static struct {
	int (*definit)(z_streamp, int, int, int, int, int, const char*, int);  // deflateInit2_
	int (*def)(z_streamp, int);
	int (*defend)(z_streamp);
	int (*infinit)(z_streamp, int, const char*, int);  // inflateInit2_
	int (*inf)(z_streamp, int);
	int (*infend)(z_streamp);
	xz_encode_fn xzenc;  // lzma_easy_buffer_encode
	xz_decode_fn xzdec;  // lzma_stream_buffer_decode
} lib;
static pthread_once_t z_once = PTHREAD_ONCE_INIT, xz_once = PTHREAD_ONCE_INIT;

#define SYM(h, field, name) (lib.field = (__typeof__(lib.field))dlsym(h, name))

static void z_load(void)
{
	void* h = dlopen(LIBZ_PATH, RTLD_NOW | RTLD_LOCAL);
	if (!h) return;
	if (!SYM(h, definit, "deflateInit2_") || !SYM(h, def, "deflate") || !SYM(h, defend, "deflateEnd") ||
		!SYM(h, infinit, "inflateInit2_") || !SYM(h, inf, "inflate") || !SYM(h, infend, "inflateEnd"))
		lib.definit = NULL;
}

static void xz_load(void)
{
	void* h = dlopen(LIBLZMA_PATH, RTLD_NOW | RTLD_LOCAL);
	if (!h) return;
	if (!SYM(h, xzenc, "lzma_easy_buffer_encode") || !SYM(h, xzdec, "lzma_stream_buffer_decode")) lib.xzenc = NULL;
}

static int z_ok(void)
{
	pthread_once(&z_once, z_load);
	return lib.definit != NULL;
}

static int xz_ok(void)
{
	pthread_once(&xz_once, xz_load);
	return lib.xzenc != NULL;
}

const char* mtlio_method_name(int method)
{
	static const char* const names[MTLIO_METHODS] = {"zlib", "LZFSE", "LZ4", "LZMA", "LZBitmap"};
	return method >= 0 && method < MTLIO_METHODS ? names[method] : NULL;
}

const char* mtlio_method_refusal(int method)
{
	if (method < 0 || method >= MTLIO_METHODS) return "not an MTLIOCompressionMethod";
	if (method == MTLIO_LZBITMAP) return "LZBitmap is Apple's own codec with no public specification; x86Sim does not carry it";
	if (method == MTLIO_ZLIB && !z_ok()) return "the runtime's libz (" LIBZ_PATH ") could not be loaded";
	if (method == MTLIO_LZMA && !xz_ok()) return "the runtime's liblzma (" LIBLZMA_PATH ") could not be loaded";
	return NULL;
}

// ---------------------------------------------------------------------------------------------------------------------
// zlib (raw DEFLATE) and LZMA (xz)

static size_t z_encode(uint8_t* dst, size_t cap, const uint8_t* src, size_t n)
{
	if (n > UINT32_MAX) return 0;
	if (cap > UINT32_MAX) cap = UINT32_MAX;
	z_stream s;
	memset(&s, 0, sizeof s);
	if (lib.definit(&s, 5, Z_DEFLATED, -15, 8, Z_DEFAULT_STRATEGY, ZLIB_VERSION, (int)sizeof s) != Z_OK) return 0;
	s.next_in = (Bytef*)src;
	s.avail_in = (uInt)n;
	s.next_out = dst;
	s.avail_out = (uInt)cap;
	int r = lib.def(&s, Z_FINISH);
	size_t out = cap - s.avail_out;
	lib.defend(&s);
	return r == Z_STREAM_END ? out : 0;
}

static size_t z_decode(uint8_t* dst, size_t cap, const uint8_t* src, size_t n)
{
	if (n > UINT32_MAX) return (size_t)-1;
	if (cap > UINT32_MAX) cap = UINT32_MAX;
	z_stream s;
	memset(&s, 0, sizeof s);
	if (lib.infinit(&s, -15, ZLIB_VERSION, (int)sizeof s) != Z_OK) return (size_t)-1;
	s.next_in = (Bytef*)src;
	s.avail_in = (uInt)n;
	s.next_out = dst;
	s.avail_out = (uInt)cap;
	int r = lib.inf(&s, Z_FINISH);
	size_t out = cap - s.avail_out;
	lib.infend(&s);
	return r == Z_STREAM_END ? out : (size_t)-1;
}

static size_t xz_encode(uint8_t* dst, size_t cap, const uint8_t* src, size_t n)
{
	size_t pos = 0;
	return lib.xzenc(XZ_PRESET, XZ_CHECK_CRC64, NULL, src, n, dst, &pos, cap) == XZ_OK ? pos : 0;
}

static size_t xz_decode(uint8_t* dst, size_t cap, const uint8_t* src, size_t n)
{
	uint64_t mem = XZ_MEMLIMIT;
	size_t ip = 0, op = 0;
	return lib.xzdec(&mem, 0, NULL, src, &ip, n, dst, &op, cap) == XZ_OK ? op : (size_t)-1;
}

// ---------------------------------------------------------------------------------------------------------------------
// LZFSE: the reference library. Decoding checks the decoder's own status, so a stream that does not end or decodes to
// more than cap is an error (lzfse_decode_buffer answers cap for both).

static size_t lzf_decode(uint8_t* dst, size_t cap, const uint8_t* src, size_t n)
{
	lzfse_decoder_state* s = malloc(sizeof *s);
	if (!s) return (size_t)-1;
	memset(s, 0, sizeof *s);
	s->src = s->src_begin = src;
	s->src_end = src + n;
	s->dst = s->dst_begin = dst;
	s->dst_end = dst + cap;
	int status = lzfse_decode(s);
	size_t out = (size_t)(s->dst - dst);
	free(s);
	return status == LZFSE_STATUS_OK ? out : (size_t)-1;
}

// ---------------------------------------------------------------------------------------------------------------------
// LZ4 block format (lz4_Block_format.md): sequences of a token (literal length high nibble, match length - 4 low
// nibble; 15 continues in bytes of 255 until one below), the literals, a 16-bit little-endian offset and the match
// length's extra bytes. The last sequence is literals only; a match starts at least 12 bytes before the end and the
// last 5 bytes are literals (what decoders built for speed rely on, so the encoder keeps both).

enum { LZ4_MINMATCH = 4, LZ4_LASTLITERALS = 5, LZ4_MFLIMIT = 12, LZ4_HASHLOG = 12, LZ4_MAXOFF = 65535 };

static uint32_t rd32(const uint8_t* p)
{
	uint32_t v;
	memcpy(&v, p, 4);
	return v;
}

static uint32_t lz4_hash(uint32_t v) { return (v * 2654435761u) >> (32 - LZ4_HASHLOG); }

static uint8_t* lz4_len(uint8_t* op, size_t r)
{
	for (; r >= 255; r -= 255) *op++ = 255;
	*op++ = (uint8_t)r;
	return op;
}

// lit literals, then a match of ml bytes off back (ml 0: none, the last sequence)
static int lz4_seq(uint8_t** o, const uint8_t* oend, const uint8_t* lits, size_t lit, size_t off, size_t ml)
{
	uint8_t* op = *o;
	size_t need = 1 + lit + lit / 255 + 1 + (ml ? 2 + ml / 255 + 1 : 0);
	if ((size_t)(oend - op) < need) return 0;
	uint8_t* tok = op++;
	*tok = (uint8_t)((lit >= 15 ? 15 : lit) << 4);
	if (lit >= 15) op = lz4_len(op, lit - 15);
	memcpy(op, lits, lit);
	op += lit;
	if (ml) {
		size_t m = ml - LZ4_MINMATCH;
		*op++ = (uint8_t)off;
		*op++ = (uint8_t)(off >> 8);
		*tok |= (uint8_t)(m >= 15 ? 15 : m);
		if (m >= 15) op = lz4_len(op, m - 15);
	}
	*o = op;
	return 1;
}

static size_t lz4_encode(uint8_t* dst, size_t cap, const uint8_t* src, size_t n)
{
	uint8_t* op = dst;
	const uint8_t* oend = dst + cap;
	size_t anchor = 0;
	if (n > 0x7E000000) return 0;  // LZ4_MAX_INPUT_SIZE
	if (n > LZ4_MFLIMIT) {
		uint32_t* table = calloc((size_t)1 << LZ4_HASHLOG, sizeof *table);  // position + 1, 0: none
		if (!table) return 0;
		size_t limit = n - LZ4_MFLIMIT, mend = n - LZ4_LASTLITERALS;
		size_t i = 0;
		while (i <= limit) {
			uint32_t h = lz4_hash(rd32(src + i));
			size_t cand = table[h];
			table[h] = (uint32_t)(i + 1);
			if (cand && i - (cand - 1) <= LZ4_MAXOFF && rd32(src + cand - 1) == rd32(src + i)) {
				size_t c = cand - 1, len = LZ4_MINMATCH;
				while (i + len < mend && src[c + len] == src[i + len]) len++;
				while (i > anchor && c > 0 && src[i - 1] == src[c - 1]) i--, c--, len++;
				if (!lz4_seq(&op, oend, src + anchor, i - anchor, i - c, len)) {
					free(table);
					return 0;
				}
				i += len;
				anchor = i;
				if (i - 2 <= limit) table[lz4_hash(rd32(src + i - 2))] = (uint32_t)(i - 2 + 1);
				continue;
			}
			i += 1 + ((i - anchor) >> 6);  // skip faster through data that does not compress
		}
		free(table);
	}
	if (!lz4_seq(&op, oend, src + anchor, n - anchor, 0, 0)) return 0;
	return (size_t)(op - dst);
}

static size_t lz4_decode(uint8_t* dst, size_t cap, const uint8_t* src, size_t n)
{
	const uint8_t *ip = src, *iend = src + n;
	uint8_t *op = dst, *oend = dst + cap;
	for (;;) {
		if (ip == iend) return (size_t)-1;  // empty, or the block ended on a match
		unsigned tok = *ip++, b;
		size_t lit = tok >> 4, ml = tok & 15;
		if (lit == 15) do {
				if (ip == iend) return (size_t)-1;
				b = *ip++;
				lit += b;
			} while (b == 255);
		if (lit > (size_t)(iend - ip) || lit > (size_t)(oend - op)) return (size_t)-1;
		memcpy(op, ip, lit);
		op += lit;
		ip += lit;
		if (ip == iend) break;  // the last sequence: literals only
		if (iend - ip < 2) return (size_t)-1;
		size_t off = ip[0] | (size_t)ip[1] << 8;
		ip += 2;
		if (off == 0 || off > (size_t)(op - dst)) return (size_t)-1;
		if (ml == 15) do {
				if (ip == iend) return (size_t)-1;
				b = *ip++;
				ml += b;
			} while (b == 255);
		ml += LZ4_MINMATCH;
		if (ml > (size_t)(oend - op)) return (size_t)-1;
		const uint8_t* m = op - off;
		if (off >= ml)
			memcpy(op, m, ml);
		else
			for (size_t k = 0; k < ml; k++) op[k] = m[k];  // overlapping: repeats the last off bytes
		op += ml;
	}
	return (size_t)(op - dst);
}

// ---------------------------------------------------------------------------------------------------------------------

size_t mtlio_encode(int method, uint8_t* dst, size_t cap, const uint8_t* src, size_t n)
{
	if (mtlio_method_refusal(method)) return 0;
	switch (method) {
	case MTLIO_ZLIB: return z_encode(dst, cap, src, n);
	case MTLIO_LZFSE: return lzfse_encode_buffer(dst, cap, src, n, NULL);
	case MTLIO_LZ4: return lz4_encode(dst, cap, src, n);
	case MTLIO_LZMA: return xz_encode(dst, cap, src, n);
	}
	return 0;
}

size_t mtlio_decode(int method, uint8_t* dst, size_t cap, const uint8_t* src, size_t n)
{
	if (mtlio_method_refusal(method)) return (size_t)-1;
	switch (method) {
	case MTLIO_ZLIB: return z_decode(dst, cap, src, n);
	case MTLIO_LZFSE: return lzf_decode(dst, cap, src, n);
	case MTLIO_LZ4: return lz4_decode(dst, cap, src, n);
	case MTLIO_LZMA: return xz_decode(dst, cap, src, n);
	}
	return (size_t)-1;
}

// ---------------------------------------------------------------------------------------------------------------------
// Pack files

static void put32(uint8_t* p, uint32_t v)
{
	for (int i = 0; i < 4; i++) p[i] = (uint8_t)(v >> 8 * i);
}
static void put64(uint8_t* p, uint64_t v)
{
	for (int i = 0; i < 8; i++) p[i] = (uint8_t)(v >> 8 * i);
}
static uint32_t get32(const uint8_t* p)
{
	uint32_t v = 0;
	for (int i = 3; i >= 0; i--) v = v << 8 | p[i];
	return v;
}
static uint64_t get64(const uint8_t* p)
{
	uint64_t v = 0;
	for (int i = 7; i >= 0; i--) v = v << 8 | p[i];
	return v;
}

static int fail(char* why, size_t len, const char* fmt, ...) __attribute__((format(printf, 3, 4)));
static int fail(char* why, size_t len, const char* fmt, ...)
{
	if (why && len) {
		va_list ap;
		va_start(ap, fmt);
		vsnprintf(why, len, fmt, ap);
		va_end(ap);
	}
	return -1;
}

static int write_all(int fd, const uint8_t* p, size_t n)
{
	while (n) {
		ssize_t r = write(fd, p, n);
		if (r < 0 && errno == EINTR) continue;
		if (r <= 0) return -1;
		p += r;
		n -= (size_t)r;
	}
	return 0;
}

// the bytes read: n, fewer at the end of the file, or -1
static int64_t read_at(int fd, void* dst, uint64_t n, uint64_t off)
{
	uint64_t got = 0;
	while (got < n) {
		size_t want = n - got > ((size_t)1 << 30) ? ((size_t)1 << 30) : (size_t)(n - got);
		ssize_t r = pread(fd, (char*)dst + got, want, (off_t)(off + got));
		if (r < 0 && errno == EINTR) continue;
		if (r < 0) return -1;
		if (r == 0) break;
		got += (uint64_t)r;
	}
	return (int64_t)got;
}

struct mtlio_writer {
	int fd, method, failed;
	size_t chunk, fill;
	uint8_t *cur, *enc;
	struct wchunk {
		uint8_t* data;
		size_t size;
		int packed;
	}* v;
	size_t n, cap;
};

mtlio_writer* mtlio_writer_open(const char* path, int method, size_t chunk)
{
	if (method < 0 || method >= MTLIO_METHODS || !path) return errno = EINVAL, NULL;
	if (mtlio_method_refusal(method)) return errno = ENOTSUP, NULL;
	if (!chunk) chunk = MTLIO_DEFAULT_CHUNK;
	if (chunk > MTLIO_MAX_CHUNK) return errno = EINVAL, NULL;
	mtlio_writer* w = calloc(1, sizeof *w);
	if (w) w->cur = malloc(chunk), w->enc = malloc(chunk);
	if (!w || !w->cur || !w->enc) {
		if (w) free(w->cur), free(w->enc);
		free(w);
		return errno = ENOMEM, NULL;
	}
	w->fd = open(path, O_WRONLY | O_CREAT | O_TRUNC | O_CLOEXEC, 0644);
	if (w->fd < 0) {
		int e = errno;
		free(w->cur), free(w->enc), free(w);
		return errno = e, NULL;
	}
	w->method = method;
	w->chunk = chunk;
	return w;
}

// the filled chunk, compressed (or as it is when that does not fit in a chunk), into the list
static void w_seal(mtlio_writer* w)
{
	if (w->failed || !w->fill) return;
	if (w->n == w->cap) {
		size_t cap = w->cap ? 2 * w->cap : 16;
		struct wchunk* v = realloc(w->v, cap * sizeof *v);
		if (!v) {
			w->failed = 1;
			return;
		}
		w->v = v, w->cap = cap;
	}
	size_t z = mtlio_encode(w->method, w->enc, w->chunk, w->cur, w->fill);
	size_t size = z ? z : w->fill;
	uint8_t* d = malloc(size);
	if (!d) {
		w->failed = 1;
		return;
	}
	memcpy(d, z ? w->enc : w->cur, size);
	w->v[w->n++] = (struct wchunk){d, size, z != 0};
	w->fill = 0;
}

void mtlio_writer_append(mtlio_writer* w, const void* data, size_t n)
{
	if (!w || w->failed || !n) return;
	if (!data) {
		w->failed = 1;
		return;
	}
	const uint8_t* p = data;
	while (n && !w->failed) {
		size_t k = w->chunk - w->fill;
		if (k > n) k = n;
		memcpy(w->cur + w->fill, p, k);
		w->fill += k, p += k, n -= k;
		if (w->fill == w->chunk) w_seal(w);
	}
}

int mtlio_writer_finish(mtlio_writer* w)
{
	if (!w) return 1;
	w_seal(w);
	int ok = !w->failed && w->n > 0;  // Metal too: no data, an empty file and Error
	if (ok) {
		uint64_t at = MTLIO_HEADER + (uint64_t)MTLIO_ENTRY * w->n;
		uint8_t* h = calloc(1, (size_t)at);
		ok = h != NULL;
		if (ok) {
			put32(h, MTLIO_MAGIC);
			put64(h + 8, w->chunk);
			put64(h + 16, w->n);
			for (size_t i = 0; i < w->n; i++) {
				uint8_t* e = h + MTLIO_HEADER + MTLIO_ENTRY * i;
				e[0] = (uint8_t)w->v[i].packed;
				put64(e + 8, at);
				put64(e + 16, w->v[i].size);
				at += w->v[i].size;
			}
			ok = write_all(w->fd, h, MTLIO_HEADER + MTLIO_ENTRY * w->n) == 0;
			for (size_t i = 0; ok && i < w->n; i++) ok = write_all(w->fd, w->v[i].data, w->v[i].size) == 0;
			free(h);
		}
	}
	if (close(w->fd) != 0) ok = 0;
	for (size_t i = 0; i < w->n; i++) free(w->v[i].data);
	free(w->v), free(w->cur), free(w->enc), free(w);
	return ok ? 0 : 1;
}

int mtlio_pack_open(mtlio_pack* p, int fd, int method, char* why, size_t whylen)
{
	memset(p, 0, sizeof *p);
	p->fd = -1;
	const char* no = mtlio_method_refusal(method);
	if (no) return fail(why, whylen, "%s", no);
	struct stat st;
	if (fstat(fd, &st) != 0) return fail(why, whylen, "fstat: %s", strerror(errno));
	uint64_t fsz = (uint64_t)st.st_size;
	uint8_t h[MTLIO_HEADER];
	if (fsz < MTLIO_HEADER || read_at(fd, h, sizeof h, 0) != (int64_t)sizeof h)
		return fail(why, whylen, "the file (%llu bytes) is shorter than a pack header", (unsigned long long)fsz);
	if (get32(h) != MTLIO_MAGIC)
		return fail(why, whylen, "no pack header: it starts %08x, not the magic badc0fee", get32(h));
	uint64_t chunk = get64(h + 8), count = get64(h + 16);
	if (!chunk || chunk > MTLIO_MAX_CHUNK)
		return fail(why, whylen, "its chunk size (%llu) is 0 or over 1 GiB", (unsigned long long)chunk);
	if (count > (fsz - MTLIO_HEADER) / MTLIO_ENTRY)
		return fail(why, whylen, "its chunk table (%llu entries) runs past the end of the file (%llu bytes)",
			(unsigned long long)count, (unsigned long long)fsz);
	uint8_t* t = malloc(count ? (size_t)count * MTLIO_ENTRY : 1);
	p->chunks = calloc(count ? (size_t)count : 1, sizeof *p->chunks);
	if (!t || !p->chunks) {
		free(t), free(p->chunks), p->chunks = NULL;
		return fail(why, whylen, "no memory for its chunk table (%llu entries)", (unsigned long long)count);
	}
	int rc = read_at(fd, t, count * MTLIO_ENTRY, MTLIO_HEADER) == (int64_t)(count * MTLIO_ENTRY)
		? 0 : fail(why, whylen, "its chunk table could not be read");
	for (uint64_t i = 0; rc == 0 && i < count; i++) {
		const uint8_t* e = t + MTLIO_ENTRY * i;
		mtlio_chunk* c = &p->chunks[i];
		c->packed = e[0] != 0;
		c->off = get64(e + 8);
		c->size = get64(e + 16);
		if (c->off > fsz || c->size > fsz - c->off)
			rc = fail(why, whylen, "chunk %llu (%llu bytes at %llu) runs past the end of the file (%llu bytes)",
				(unsigned long long)i, (unsigned long long)c->size, (unsigned long long)c->off, (unsigned long long)fsz);
		else if (!c->size || c->size > chunk)  // Metal's writer gives a chunk at most the chunk size
			rc = fail(why, whylen, "chunk %llu stores %llu bytes: none, or more than the chunk size (%llu)",
				(unsigned long long)i, (unsigned long long)c->size, (unsigned long long)chunk);
	}
	free(t);
	if (rc) {
		free(p->chunks);
		p->chunks = NULL;
		return rc;
	}
	p->fd = fd;
	p->method = method;
	p->chunk = chunk;
	p->count = count;
	p->length = chunk * count;  // count <= file size / 24 and chunk <= 2^30: no overflow
	return 0;
}

int mtlio_pack_read(const mtlio_pack* p, uint64_t off, void* dst, uint64_t n, char* why, size_t whylen)
{
	if (off > p->length || n > p->length - off)
		return fail(why, whylen, "it reads %llu bytes at %llu, past the end of the data (%llu chunks of %llu bytes)",
			(unsigned long long)n, (unsigned long long)off, (unsigned long long)p->count, (unsigned long long)p->chunk);
	uint8_t *out = dst, *tmp = NULL, *in = NULL;
	int rc = 0;
	while (n && rc == 0) {
		uint64_t ci = off / p->chunk, within = off % p->chunk, k = p->chunk - within;
		if (k > n) k = n;
		const mtlio_chunk* c = &p->chunks[ci];
		if (!c->packed) {  // stored as it is: its bytes, then zeros (a short last chunk)
			uint64_t have = c->size > within ? c->size - within : 0;
			if (have > k) have = k;
			if (have && read_at(p->fd, out, have, c->off + within) != (int64_t)have)
				rc = fail(why, whylen, "chunk %llu could not be read (the file changed?)", (unsigned long long)ci);
			memset(out + have, 0, (size_t)(k - have));
		} else {
			if (!in) in = malloc((size_t)p->chunk);
			uint8_t* to = within == 0 && k == p->chunk ? out : (tmp ? tmp : (tmp = malloc((size_t)p->chunk)));
			if (!in || !to) {
				rc = fail(why, whylen, "no memory for a %llu-byte chunk", (unsigned long long)p->chunk);
				break;
			}
			if (read_at(p->fd, in, c->size, c->off) != (int64_t)c->size) {
				rc = fail(why, whylen, "chunk %llu could not be read (the file changed?)", (unsigned long long)ci);
				break;
			}
			size_t z = mtlio_decode(p->method, to, (size_t)p->chunk, in, (size_t)c->size);
			if (z == (size_t)-1) {
				rc = fail(why, whylen, "chunk %llu (%llu bytes at %llu) is not %s data", (unsigned long long)ci,
					(unsigned long long)c->size, (unsigned long long)c->off, mtlio_method_name(p->method));
				break;
			}
			memset(to + z, 0, (size_t)p->chunk - z);
			if (to == tmp) memcpy(out, tmp + within, (size_t)k);
		}
		out += k, off += k, n -= k;
	}
	free(tmp), free(in);
	return rc;
}

void mtlio_pack_close(mtlio_pack* p)
{
	free(p->chunks);
	memset(p, 0, sizeof *p);
	p->fd = -1;
}
