"""libsimshim's MTLIO pack files and chunk codecs (host/simshim/compat/simshim_mtlio_codec.c), built on the host.

Reference data comes from standard tools only, never Apple's binaries: Python's zlib (raw DEFLATE, wbits -15) and lzma
(the xz container), the host's liblz4 (LZ4_compress_default / LZ4_decompress_safe, when its header is installed) and
a pack reader and writer written here from the format's description (simshim_mtlio_codec.c's header comment). LZFSE is
the reference lzfse on both sides, so it is checked by round trips. LZBitmap has no public specification: refused."""
import lzma
import os
import random
import shutil
import struct
import subprocess
import tempfile
import unittest
import zlib

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", ".."))
COMPAT = os.path.join(ROOT, "host", "simshim", "compat")
THIRD = os.path.join(ROOT, "linux", "arm64jit", "third_party")
LZFSE = ["lzfse_decode.c", "lzfse_decode_base.c", "lzfse_encode.c", "lzfse_encode_base.c", "lzfse_fse.c",
         "lzvn_decode_base.c", "lzvn_encode_base.c"]
ZLIB, LZFSE_M, LZ4, LZMA, LZBITMAP = range(5)
CODED = (ZLIB, LZFSE_M, LZ4, LZMA)
MAGIC = 0xBADC0FEE

DRIVER = r"""
#include <errno.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include "simshim_mtlio_codec.h"

static unsigned char* slurp(const char* path, size_t* n)
{
	FILE* f = fopen(path, "rb");
	if (!f) exit(9);
	fseek(f, 0, SEEK_END);
	*n = (size_t)ftell(f);
	fseek(f, 0, SEEK_SET);
	unsigned char* b = malloc(*n + 1);
	if (*n && fread(b, 1, *n, f) != *n) exit(9);
	fclose(f);
	return b;
}

static void spill(const char* path, const void* b, size_t n)
{
	FILE* f = fopen(path, "wb");
	if (!f || (n && fwrite(b, 1, n, f) != n)) exit(9);
	fclose(f);
}

int main(int argc, char** argv)
{
	const char* op = argv[1];
	int m = atoi(argv[2]);
	char why[512] = "";
	if (!strcmp(op, "refusal")) {  // refusal <method>
		const char* r = mtlio_method_refusal(m);
		printf("%s\n", r ? r : "ok");
		return 0;
	}
	if (!strcmp(op, "enc") || !strcmp(op, "dec")) {  // enc|dec <method> <cap> <in> <out>
		size_t n, cap = strtoull(argv[3], NULL, 0);
		unsigned char* in = slurp(argv[4], &n);
		unsigned char* out = malloc(cap + 1);
		size_t z = op[0] == 'e' ? mtlio_encode(m, out, cap, in, n) : mtlio_decode(m, out, cap, in, n);
		if (op[0] == 'e' ? z == 0 : z == (size_t)-1) return 3;
		spill(argv[5], out, z);
		return 0;
	}
	if (!strcmp(op, "pack")) {  // pack <method> <chunk> <out> <piece size> <in>: appends <in> in pieces
		mtlio_writer* w = mtlio_writer_open(argv[4], m, strtoull(argv[3], NULL, 0));
		if (!w) {
			printf("errno %d\n", errno);
			return 4;
		}
		size_t n = 0, piece = strtoull(argv[5], NULL, 0);
		unsigned char* in = argc > 6 ? slurp(argv[6], &n) : NULL;
		for (size_t at = 0; at < n; at += piece) mtlio_writer_append(w, in + at, n - at < piece ? n - at : piece);
		printf("status %d\n", mtlio_writer_finish(w));
		return 0;
	}
	if (!strcmp(op, "read")) {  // read <method> <pack> <out> (<off> <n>)...: the reads, one after another
		FILE* f = fopen(argv[3], "rb");
		if (!f) return 9;
		mtlio_pack p;
		if (mtlio_pack_open(&p, fileno(f), m, why, sizeof why)) {
			printf("open: %s\n", why);
			return 4;
		}
		printf("length %llu chunk %llu count %llu\n", (unsigned long long)p.length, (unsigned long long)p.chunk,
			(unsigned long long)p.count);
		FILE* o = fopen(argv[4], "wb");
		for (int i = 5; i + 1 < argc; i += 2) {
			unsigned long long off = strtoull(argv[i], NULL, 0), n = strtoull(argv[i + 1], NULL, 0);
			unsigned char* b = malloc(n + 1);
			memset(b, 0xA5, n);
			if (mtlio_pack_read(&p, off, b, n, why, sizeof why)) {
				printf("read: %s\n", why);
				return 5;
			}
			fwrite(b, 1, n, o);
			free(b);
		}
		fclose(o);
		mtlio_pack_close(&p);
		return 0;
	}
	return 2;
}
"""

# the host's liblz4, the LZ4 library's own block functions
LZ4REF = r"""
#include <lz4.h>
#include <stdio.h>
#include <stdlib.h>
int main(int argc, char** argv)
{
	FILE* f = fopen(argv[3], "rb");
	fseek(f, 0, SEEK_END);
	long n = ftell(f);
	fseek(f, 0, SEEK_SET);
	char* in = malloc(n + 1);
	if (n && fread(in, 1, n, f) != (size_t)n) return 9;
	int cap = atoi(argv[2]);
	char* out = malloc(cap + 1);
	int z = argv[1][0] == 'c' ? LZ4_compress_default(in, out, (int)n, cap) : LZ4_decompress_safe(in, out, (int)n, cap);
	if (z < 0 || (argv[1][0] == 'c' && z == 0)) return 3;
	FILE* o = fopen(argv[4], "wb");
	fwrite(out, 1, z, o);
	fclose(o);
	return 0;
}
"""


def samples():
    rnd = random.Random(20261216)
    text = b"".join(b"MTLIO chunk %d of the asset pack, tile %d\n" % (i, i * 7 % 13) for i in range(4000))
    noise = bytes(rnd.getrandbits(8) for _ in range(70000))
    far = bytes(rnd.getrandbits(8) for _ in range(300)) * 2 + noise[:65535 - 300] + noise[:400]  # a match 65535 back
    farther = noise[:500] + bytes(65036) + noise[:500]  # one 65536 back: too far, one 65036 back
    pixels = b"".join(struct.pack("<4B", x & 255, (x >> 3) & 255, 128, 255) for x in range(50000))
    return {
        "one": b"x", "five": b"abcde", "thirteen": b"aaaaaaaaaaaaa", "fourteen": b"abcdabcdabcdab",
        "zeros": bytes(1 << 20), "text": text, "noise": noise, "far": far, "farther": farther, "pixels": pixels,
        "mixed": text[:30000] + noise[:20000] + bytes(30000) + pixels[:40000],
    }


def py_pack(method, chunk, data, compress):
    """a pack file written from the format's description: compress(chunk bytes) -> bytes, or None to store it"""
    chunks = [data[i:i + chunk] for i in range(0, len(data), chunk)]
    stored = []
    for c in chunks:
        z = compress(c)
        stored.append((1, z) if z is not None and len(z) <= chunk else (0, c))
    at = 24 + 24 * len(stored)
    out = struct.pack("<IIQQ", MAGIC, 0, chunk, len(stored))
    for flag, b in stored:
        out += struct.pack("<B7xQQ", flag, at, len(b))
        at += len(b)
    return out + b"".join(b for _, b in stored)


def py_unpack(blob, decompress):
    """(chunk, count, entries, data) of a pack file, read from the format's description"""
    magic, zero, chunk, count = struct.unpack_from("<IIQQ", blob, 0)
    assert magic == MAGIC and zero == 0, (hex(magic), zero)
    entries, data = [], b""
    for i in range(count):
        flag, pad, off, size = struct.unpack_from("<B7sQQ", blob, 24 + 24 * i)
        entries.append((flag, pad, off, size))
        raw = blob[off:off + size]
        data += decompress(raw) if flag else raw
    return chunk, count, entries, data


def raw_deflate(b):
    c = zlib.compressobj(level=5, wbits=-15)
    return c.compress(b) + c.flush()


def raw_inflate(b):
    d = zlib.decompressobj(wbits=-15)
    out = d.decompress(b) + d.flush()
    assert d.eof
    return out


@unittest.skipUnless(shutil.which("cc"), "no host C compiler")
class MTLIOCodec(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmp = tempfile.mkdtemp(prefix="mtlio-codec-")
        src = os.path.join(cls.tmp, "drv.c")
        with open(src, "w") as f:
            f.write(DRIVER)
        cls.drv = os.path.join(cls.tmp, "drv")
        objs = []
        for n in LZFSE:  # the vendored library is upstream's: its own warnings are not ours
            o = os.path.join(cls.tmp, n + ".o")
            subprocess.run(["cc", "-O1", "-w", "-c", "-o", o, os.path.join(THIRD, "lzfse", n)], check=True)
            objs.append(o)
        subprocess.run(["cc", "-std=c11", "-D_GNU_SOURCE", "-O1", "-Wall", "-Werror", "-I", COMPAT, "-I", THIRD,
                        "-o", cls.drv, src, os.path.join(COMPAT, "simshim_mtlio_codec.c"), *objs, "-ldl", "-lpthread"],
                       check=True)
        cls.lz4ref = None
        if os.path.exists("/usr/include/lz4.h"):
            s = os.path.join(cls.tmp, "lz4ref.c")
            with open(s, "w") as f:
                f.write(LZ4REF)
            cls.lz4ref = os.path.join(cls.tmp, "lz4ref")
            subprocess.run(["cc", "-O1", "-Wall", "-o", cls.lz4ref, s, "-llz4"], check=True)
        cls.data = samples()

    @classmethod
    def tearDownClass(cls):
        shutil.rmtree(cls.tmp, ignore_errors=True)

    def file(self, name, data):
        p = os.path.join(self.tmp, name)
        with open(p, "wb") as f:
            f.write(data)
        return p

    def read(self, p):
        with open(p, "rb") as f:
            return f.read()

    def run_drv(self, *args):
        return subprocess.run([self.drv, *map(str, args)], capture_output=True, text=True)

    def code(self, op, method, cap, data):
        i, o = self.file("in", data), os.path.join(self.tmp, "out")
        r = self.run_drv(op, method, cap, i, o)
        return self.read(o) if r.returncode == 0 else None

    def lz4(self, op, cap, data):
        i, o = self.file("lz4in", data), os.path.join(self.tmp, "lz4out")
        r = subprocess.run([self.lz4ref, op, str(cap), i, o])
        return self.read(o) if r.returncode == 0 else None

    # -- codecs ------------------------------------------------------------------------------------------------------

    def test_refusals(self):
        for m in CODED:
            self.assertEqual(self.run_drv("refusal", m).stdout.strip(), "ok", m)
        self.assertIn("LZBitmap", self.run_drv("refusal", LZBITMAP).stdout)
        self.assertIn("no public specification", self.run_drv("refusal", LZBITMAP).stdout)
        for m in (5, -1, 99):
            self.assertIn("not an MTLIOCompressionMethod", self.run_drv("refusal", m).stdout)
        self.assertIsNone(self.code("enc", LZBITMAP, 1 << 20, b"abc" * 100))
        self.assertIsNone(self.code("dec", LZBITMAP, 1 << 20, b"abc" * 100))

    def test_round_trips(self):
        for m in CODED:
            for name, d in self.data.items():
                with self.subTest(method=m, sample=name):
                    z = self.code("enc", m, 2 * len(d) + 4096, d)
                    self.assertIsNotNone(z)
                    self.assertEqual(self.code("dec", m, len(d), z), d)
                    if len(d) > 1:  # one byte short of room: an error, never a cut-off success
                        self.assertIsNone(self.code("dec", m, len(d) - 1, z))

    def test_zlib_is_raw_deflate(self):
        for name, d in self.data.items():
            with self.subTest(sample=name):
                z = self.code("enc", ZLIB, 2 * len(d) + 4096, d)
                self.assertEqual(raw_inflate(z), d)
                self.assertEqual(self.code("dec", ZLIB, len(d), raw_deflate(d)), d)
                c = zlib.compressobj(level=9, wbits=-15)  # any level decodes
                self.assertEqual(self.code("dec", ZLIB, len(d), c.compress(d) + c.flush()), d)
        self.assertIsNone(self.code("dec", ZLIB, 1 << 16, zlib.compress(b"zlib-wrapped, not raw" * 50)))

    def test_lzma_is_xz(self):
        for name, d in self.data.items():
            with self.subTest(sample=name):
                z = self.code("enc", LZMA, 2 * len(d) + 4096, d)
                self.assertEqual(z[:6], b"\xfd7zXZ\x00")
                self.assertEqual(lzma.decompress(z, format=lzma.FORMAT_XZ), d)
                for preset in (0, 6, 9):
                    ref = lzma.compress(d, format=lzma.FORMAT_XZ, preset=preset)
                    self.assertEqual(self.code("dec", LZMA, len(d), ref), d)
        self.assertIsNone(self.code("dec", LZMA, 1 << 16, lzma.compress(b"lzma-alone" * 50, format=lzma.FORMAT_ALONE)))

    def test_lz4_is_the_block_format(self):
        if not self.lz4ref:
            self.skipTest("no lz4.h on this host")
        for name, d in self.data.items():
            with self.subTest(sample=name):
                z = self.code("enc", LZ4, 2 * len(d) + 4096, d)
                self.assertEqual(self.lz4("d", len(d), z), d)  # the LZ4 library decodes ours
                ref = self.lz4("c", 2 * len(d) + 4096, d)
                self.assertEqual(self.code("dec", LZ4, len(d), ref), d)  # and we decode the library's

    def test_lz4_rejects_bad_blocks(self):
        good = self.code("enc", LZ4, 1 << 16, self.data["text"][:5000])
        for bad in (b"", good[:-1], good[:len(good) // 2], b"\x1f" + b"a" + b"\x00\x00",  # offset 0
                    b"\x1f" + b"a" + b"\x05\x00",  # offset past the start
                    b"\x10a\x01\x00"):  # ends on a match
            self.assertIsNone(self.code("dec", LZ4, 1 << 16, bad), bad[:16])

    def test_lzfse_rejects_bad_streams(self):
        d = self.data["text"][:20000]
        good = self.code("enc", LZFSE_M, 1 << 16, d)
        self.assertTrue(good.startswith(b"bvx"))
        for bad in (good[:-4], good[:len(good) // 2], b"nope" + good[4:]):
            self.assertIsNone(self.code("dec", LZFSE_M, 1 << 16, bad))

    # -- pack files --------------------------------------------------------------------------------------------------

    def pack(self, method, chunk, data, piece=1000):
        out = os.path.join(self.tmp, "p.pack")
        if os.path.exists(out):
            os.unlink(out)
        r = self.run_drv("pack", method, chunk, out, piece, self.file("pin", data))
        return r.stdout.strip(), out

    def decoder(self, m):
        if m == ZLIB:
            return raw_inflate
        if m == LZMA:
            return lambda b: lzma.decompress(b, format=lzma.FORMAT_XZ)
        return lambda b: self.code("dec", m, 1 << 20, b)

    def test_pack_layout(self):
        d = self.data["mixed"]
        for m in CODED:
            for chunk, piece in ((4096, 1000), (0, 7777), (65536, len(d))):
                with self.subTest(method=m, chunk=chunk, piece=piece):
                    st, p = self.pack(m, chunk, d, piece)
                    self.assertEqual(st, "status 0")
                    blob = self.read(p)
                    c, count, entries, data = py_unpack(blob, self.decoder(m))
                    want = chunk or 65536
                    self.assertEqual((c, count), (want, -(-len(d) // want)))
                    self.assertEqual(data, d)
                    at = 24 + 24 * count
                    for flag, pad, off, size in entries:
                        self.assertEqual((pad, off), (bytes(7), at))
                        self.assertLessEqual(size, want)
                        at += size
                    self.assertEqual(at, len(blob))
                    flags = {e[0] for e in entries}
                    if chunk == 4096:  # the noise does not fit in a chunk compressed: stored as it is
                        self.assertEqual(flags, {0, 1})
                    else:
                        self.assertIn(1, flags)

    def test_pack_reads(self):
        d = self.data["mixed"]
        for m in CODED:
            st, p = self.pack(m, 4096, d)
            n = len(d)
            length = -(-n // 4096) * 4096
            padded = d + bytes(length - n)
            reads = [(0, n), (0, 1), (4095, 2), (4096, 4096), (5000, 30000), (n - 10, 10), (n - 1000, length - n + 1000),
                     (length - 1, 1), (12345, 0)]
            with self.subTest(method=m):
                out = os.path.join(self.tmp, "r.out")
                args = [a for r in reads for a in r]
                r = self.run_drv("read", m, p, out, *args)
                self.assertEqual(r.returncode, 0, r.stdout)
                self.assertEqual(r.stdout.splitlines()[0], "length %d chunk 4096 count %d" % (length, length // 4096))
                self.assertEqual(self.read(out), b"".join(padded[o:o + k] for o, k in reads))
                for off, k in ((length - 1, 2), (length, 1), (1 << 40, 1)):
                    r = self.run_drv("read", m, p, out, off, k)
                    self.assertEqual(r.returncode, 5)
                    self.assertIn("past the end of the data", r.stdout)

    def test_reads_packs_written_from_the_description(self):
        d = self.data["mixed"]
        for m, comp in ((ZLIB, raw_deflate), (LZMA, lambda b: lzma.compress(b, format=lzma.FORMAT_XZ)),
                        (ZLIB, lambda b: None), (LZMA, lambda b: None)):
            with self.subTest(method=m):
                p = self.file("ref.pack", py_pack(m, 8192, d, comp))
                out = os.path.join(self.tmp, "r.out")
                r = self.run_drv("read", m, p, out, 0, len(d))
                self.assertEqual(r.returncode, 0, r.stdout)
                self.assertEqual(self.read(out), d)
        # Metal leaves the padding after the flag as it was in memory: not read
        blob = bytearray(py_pack(ZLIB, 8192, d, raw_deflate))
        for i in range(blob[16]):
            blob[24 + 24 * i + 1:24 + 24 * i + 8] = b"\xde\xad\xbe\xef\x55\xaa\x01"
        r = self.run_drv("read", ZLIB, self.file("pad.pack", bytes(blob)), os.path.join(self.tmp, "r.out"), 0, len(d))
        self.assertEqual(r.returncode, 0, r.stdout)

    def test_malformed_packs(self):
        d = self.data["text"][:50000]
        good = py_pack(ZLIB, 8192, d, raw_deflate)
        count = struct.unpack_from("<Q", good, 16)[0]

        def entry(i, flag=None, off=None, size=None):
            b = bytearray(good)
            f, o, s = struct.unpack_from("<B7xQQ", b, 24 + 24 * i)
            struct.pack_into("<B7xQQ", b, 24 + 24 * i, f if flag is None else flag, o if off is None else off,
                             s if size is None else size)
            return bytes(b)

        stored = py_pack(ZLIB, 8192, d, lambda b: None)
        off0 = struct.unpack_from("<Q", good, 32)[0]
        corrupt = bytearray(good)
        corrupt[off0] = 0x07  # a final block of type 3: no such DEFLATE block type
        cases = {
            "short": (good[:20], "shorter than a pack header"),
            "magic": (b"\0\0\0\0" + good[4:], "no pack header"),
            "plain": (d, "no pack header"),
            "chunk0": (good[:8] + struct.pack("<Q", 0) + good[16:], "chunk size (0)"),
            "table": (good[:24 + 24 * count - 1], "chunk table"),
            "past": (entry(count - 1, off=len(good) - 3), "runs past the end of the file"),
            "big": (stored[:24] + struct.pack("<B7xQQ", 0, 24 + 24 * count, 8193) + stored[48:],
                    "more than the chunk size"),
            "empty": (entry(1, size=0), "none, or more than the chunk size"),
            "corrupt": (bytes(corrupt), "is not zlib data"),
        }
        for name, (blob, why) in cases.items():
            with self.subTest(case=name):
                r = self.run_drv("read", ZLIB, self.file("bad.pack", blob), os.path.join(self.tmp, "r.out"), 0, 100)
                self.assertNotEqual(r.returncode, 0, name)
                self.assertIn(why, r.stdout)

    def test_writer_edges(self):
        st, p = self.pack(ZLIB, 4096, b"")  # Metal too: nothing appended, Error and an empty file
        self.assertEqual(st, "status 1")
        self.assertEqual(self.read(p), b"")
        for m, chunk, err in ((LZBITMAP, 0, "errno 95"), (5, 0, "errno 22"), (ZLIB, (1 << 30) + 1, "errno 22")):
            out = os.path.join(self.tmp, "never.pack")
            r = self.run_drv("pack", m, chunk, out, 100)
            self.assertEqual((r.returncode, r.stdout.strip()), (4, err))
            self.assertFalse(os.path.exists(out))  # a refused method leaves no file
        r = self.run_drv("pack", ZLIB, 0, os.path.join(self.tmp, "no", "such", "dir"), 100)
        self.assertEqual((r.returncode, r.stdout.strip()), (4, "errno 2"))
        st, p = self.pack(LZ4, 4096, b"q")  # one byte: a 2-byte block fits in the chunk, so it is compressed
        self.assertEqual(st, "status 0")
        chunk, count, entries, data = py_unpack(self.read(p), self.decoder(LZ4))
        self.assertEqual((chunk, count, entries[0][0], entries[0][3], data), (4096, 1, 1, 2, b"q"))


if __name__ == "__main__":
    unittest.main()
