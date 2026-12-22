// x86Sim: MTLIO pack files (what MTLIOCreateCompressionContext writes and a compressed MTLIOFileHandle reads) and
// their chunk codecs, in portable C: libsimshim builds it for the simulator (simshim_mtlio.m is the Metal side) and
// tests/metal/native/test_mtlio_codec.py builds it on the host.
#pragma once
#include <stddef.h>
#include <stdint.h>

// MTLIOCompressionMethod
enum { MTLIO_ZLIB = 0, MTLIO_LZFSE = 1, MTLIO_LZ4 = 2, MTLIO_LZMA = 3, MTLIO_LZBITMAP = 4, MTLIO_METHODS = 5 };

#define MTLIO_DEFAULT_CHUNK ((size_t)64 * 1024)  // MTLIOCompressionContextDefaultChunkSize
#define MTLIO_MAX_CHUNK ((size_t)1 << 30)        // larger chunks are refused (EINVAL)
#define MTLIO_MAGIC 0xbadc0feeu
#define MTLIO_HEADER 24  // magic, 0, chunk size, chunk count
#define MTLIO_ENTRY 24   // flag byte and 7 zero bytes, file offset, stored size

// The method's name ("zlib", "LZFSE", ...), or NULL when it is not an MTLIOCompressionMethod
const char* mtlio_method_name(int method);
// NULL when this build codes the method, else why not, in words a refusal can name
const char* mtlio_method_refusal(int method);

// One chunk, the libcompression buffer formats Metal uses: raw DEFLATE (zlib), the LZFSE stream, a raw LZ4 block,
// the xz container (LZMA). encode: the size written, 0 when it does not fit in cap (or the method is refused).
// decode: the size written (at most cap), or (size_t)-1 when src is not one whole stream of the method or decodes to
// more than cap.
size_t mtlio_encode(int method, uint8_t* dst, size_t cap, const uint8_t* src, size_t n);
size_t mtlio_decode(int method, uint8_t* dst, size_t cap, const uint8_t* src, size_t n);

// Writing a pack file (MTLIOCreateCompressionContext and friends). open: NULL with errno set (EINVAL: not a method or
// a chunk size over MTLIO_MAX_CHUNK; ENOTSUP: a refused method; open(2)'s errno) and the file untouched unless open(2)
// itself failed. finish writes the file, closes it and frees w: 0 (MTLIOCompressionStatusComplete) or 1 (Error: no
// data was appended, memory ran out or a write failed).
typedef struct mtlio_writer mtlio_writer;
mtlio_writer* mtlio_writer_open(const char* path, int method, size_t chunk);
void mtlio_writer_append(mtlio_writer* w, const void* data, size_t n);
int mtlio_writer_finish(mtlio_writer* w);

// Reading one (a compressed MTLIOFileHandle). open reads and checks the header and the chunk table of fd (which it
// does not own) for method: 0, or -1 with why filled. read fills dst with [off, off + n) of the decoded data, whose
// length is chunk * count (bytes after the end of the data in the last chunk read as zero): 0, or -1 with why filled.
// read may run on several threads at once.
typedef struct {
	uint64_t off, size;
	int packed;
} mtlio_chunk;
typedef struct {
	int fd, method;
	uint64_t chunk, count, length;
	mtlio_chunk* chunks;
} mtlio_pack;
int mtlio_pack_open(mtlio_pack* p, int fd, int method, char* why, size_t whylen);
int mtlio_pack_read(const mtlio_pack* p, uint64_t off, void* dst, uint64_t n, char* why, size_t whylen);
void mtlio_pack_close(mtlio_pack* p);
