"""The simulator client's Metal 3 tile shading path (host/simshim/compat/simshim_tile.m -> metalhostd's vkmtl.m ->
mtlvk's TILE_RPS_NEW): the commands libsimshim writes into MetalSerializer's render stream and the tile render
pipeline descriptor it sends (simshim_tilestream.h, version 3: the tile function as MetalSerializer's reference), the
imageblock sample length a tile state answers (checked against isr2_targets.py, the native path's own table), how
metalhostd finds, checks, records and sends them, how libsimshim makes the app's pipeline state, the method types it
installs by, how it installs, and the refusal command (94) both ends agree on. tests/metal/native/tile_client.md has
the whole path."""
import os
import re
import shutil
import struct
import subprocess
import sys
import tempfile
import unittest

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", ".."))
COMPAT = os.path.join(ROOT, "host", "simshim", "compat")
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import isr2_targets  # noqa: E402


def read(*p):
    with open(os.path.join(ROOT, *p)) as f:
        return f.read()


def body(src, name):
    """the body of the C function `name` in src (from its definition's brace to the matching one)"""
    m = re.search(r"^[^\n;]*\b%s\s*\([^;{]*\)\s*\{" % re.escape(name), src, re.M)
    if not m:
        return ""
    depth, i = 0, m.end() - 1
    for j in range(i, len(src)):
        depth += {"{": 1, "}": -1}.get(src[j], 0)
        if depth == 0:
            return src[i:j + 1]
    return src[i:]


# One request per stdin line, one answer per stdout line:
#   find OFF HEX   xt_find over the bytes from OFF      ok TYPE HEX   xt_payload_ok of a payload
#   total N        xt_total                             fits W H D    xt_fits
#   marker HEX     xt_has_marker                        rpd HEX       xt_tile_rpd_ok
#   version HEX    xt_tile_rpd_version                  texel F       xt_texel: "1 SIZE ALIGN" or "0"
#   sample F0..F7  xt_imageblock_sample_length          consts        the types and struct sizes
#   struct SIZE ALIGN F0..F7  xt_tile_sample_length     bytes F       xt_tile_bytes
#   tile SAMPLES MEMORY LENGTH W H F0..F7  xt_tile_size: "WxH"    memory OFFERS  shim_tile_memory
DRIVER = r"""
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include "simshim_features.h"
#include "simshim_tilestream.h"
static uint8_t buf[1 << 16];
static uint64_t unhex(const char* s)
{
	uint64_t n = 0;
	for (; s && s[0] && s[1] && n < sizeof buf; s += 2) {
		unsigned v;
		sscanf(s, "%2x", &v);
		buf[n++] = (uint8_t)v;
	}
	return n;
}
int main(void)
{
	static char line[1 << 18];
	while (fgets(line, sizeof line, stdin)) {
		line[strcspn(line, "\n")] = 0;
		char* w = strtok(line, " ");
		if (!w) continue;
		if (!strcmp(w, "find")) {
			uint64_t off = strtoull(strtok(NULL, " "), NULL, 0);
			uint64_t n = unhex(strtok(NULL, " "));
			printf("%llu\n", (unsigned long long)xt_find(buf, off, n));
		} else if (!strcmp(w, "ok")) {
			uint32_t t = (uint32_t)strtoul(strtok(NULL, " "), NULL, 0);
			uint64_t n = unhex(strtok(NULL, " "));
			printf("%d\n", xt_payload_ok(t, buf, n));
		} else if (!strcmp(w, "total")) {
			printf("%llu\n", (unsigned long long)xt_total(strtoull(strtok(NULL, " "), NULL, 0)));
		} else if (!strcmp(w, "fits")) {
			uint64_t a = strtoull(strtok(NULL, " "), NULL, 0), b = strtoull(strtok(NULL, " "), NULL, 0),
				c = strtoull(strtok(NULL, " "), NULL, 0);
			printf("%d\n", xt_fits(a, b, c));
		} else if (!strcmp(w, "marker")) {
			uint64_t n = unhex(strtok(NULL, " "));
			printf("%d\n", xt_has_marker(buf, n));
		} else if (!strcmp(w, "rpd")) {
			uint64_t n = unhex(strtok(NULL, " "));
			printf("%d\n", xt_tile_rpd_ok(buf, n));
		} else if (!strcmp(w, "version")) {
			uint64_t n = unhex(strtok(NULL, " "));
			printf("%u\n", xt_tile_rpd_version(buf, n));
		} else if (!strcmp(w, "texel")) {
			uint32_t size = 0, align = 0;
			int ok = xt_texel((uint32_t)strtoul(strtok(NULL, " "), NULL, 0), &size, &align);
			if (ok) printf("1 %u %u\n", size, align);
			else printf("0\n");
		} else if (!strcmp(w, "sample")) {
			uint32_t f[XT_TILE_RPD_COLORS];
			for (int i = 0; i < XT_TILE_RPD_COLORS; i++) f[i] = (uint32_t)strtoul(strtok(NULL, " "), NULL, 0);
			printf("%lld\n", (long long)xt_imageblock_sample_length(f));
		} else if (!strcmp(w, "struct")) {
			uint32_t f[XT_TILE_RPD_COLORS], size = (uint32_t)strtoul(strtok(NULL, " "), NULL, 0),
				align = (uint32_t)strtoul(strtok(NULL, " "), NULL, 0);
			for (int i = 0; i < XT_TILE_RPD_COLORS; i++) f[i] = (uint32_t)strtoul(strtok(NULL, " "), NULL, 0);
			printf("%lld\n", (long long)xt_tile_sample_length(f, size, align));
		} else if (!strcmp(w, "bytes")) {
			printf("%u\n", xt_tile_bytes((uint32_t)strtoul(strtok(NULL, " "), NULL, 0)));
		} else if (!strcmp(w, "tile")) {
			uint32_t f[XT_TILE_RPD_COLORS], samples = (uint32_t)strtoul(strtok(NULL, " "), NULL, 0),
				memory = (uint32_t)strtoul(strtok(NULL, " "), NULL, 0);
			uint64_t length = strtoull(strtok(NULL, " "), NULL, 0), tw = strtoull(strtok(NULL, " "), NULL, 0),
				th = strtoull(strtok(NULL, " "), NULL, 0);
			for (int i = 0; i < XT_TILE_RPD_COLORS; i++) f[i] = (uint32_t)strtoul(strtok(NULL, " "), NULL, 0);
			xt_tile_size(f, samples, memory, length, &tw, &th);
			printf("%llux%llu\n", (unsigned long long)tw, (unsigned long long)th);
		} else if (!strcmp(w, "memory")) {
			printf("%u\n", shim_tile_memory((unsigned)strtoul(strtok(NULL, " "), NULL, 0)));
		} else if (!strcmp(w, "consts")) {
			printf("%#x %#x %#x %#x %#x %#x %#x %#x %#x %#x %#x %#x %#x\n", XT_FIRST, XT_BUFFER, XT_BUFFER_OFFSET, XT_BYTES,
				XT_TEXTURE, XT_SAMPLER, XT_TGMEM, XT_DISPATCH, XT_REFUSE, XT_PASS, XT_PASS_COUNTS, XT_LAST,
				XT_RESERVED_LAST);
			printf("%zu %zu %zu %zu %zu %zu %zu %zu %zu %zu %zu %d %s %d %d\n", sizeof(struct xt_buffer),
				sizeof(struct xt_buffer_offset), sizeof(struct xt_bytes), sizeof(struct xt_texture),
				sizeof(struct xt_sampler), sizeof(struct xt_tgmem), sizeof(struct xt_dispatch), sizeof(struct xt_refuse),
				sizeof(struct xt_pass), sizeof(struct xt_pass_counts), sizeof(struct xt_tile_rpd), XT_TILE_RPD_MARKER_LEN,
				XT_TILE_RPD_MARKER, XT_TILE_RPD_VERSION, XT_TILE_RPD_COLORS);
		}
	}
	return 0;
}
"""

XT_BUFFER, XT_BUFFER_OFFSET, XT_BYTES, XT_TEXTURE = 0x58540001, 0x58540002, 0x58540003, 0x58540004
XT_SAMPLER, XT_TGMEM, XT_DISPATCH, XT_REFUSE = 0x58540005, 0x58540006, 0x58540007, 0x58540008
XT_PASS, XT_PASS_COUNTS = 0x58540009, 0x5854000A
# MetalSerializer's own render command types end at 0x98 (its decoder's jump table): two of them
APPLE_DRAW, APPLE_BUFFER = 0x10, 0x98
# the mesh client's range (simshim_meshstream.h): another client stream in the same segments
XMS_DRAW = 0x584D0006


def command(kind, payload=b""):
    """a command as MetalSerializer's getCommandBytes:forCommand: lays it out: {u32 type, u32 total} + payload, the
    total rounded up to 4"""
    total = (len(payload) + 8 + 3) & ~3
    return struct.pack("<II", kind, total) + payload + b"\0" * (total - 8 - len(payload))


def rpd(label=b"", function=b"", version=3, samples=1, formats=(80,) + (0,) * 7, ref=7, ask=0):
    """struct xt_tile_rpd (version 3: functionRef and ask after the lengths; version 2 had no ask, version 1, Phase A's,
    neither) and its strings"""
    tail = (struct.pack("<I", ref) if version >= 2 else b"") + (struct.pack("<Q", ask) if version >= 3 else b"")
    return (struct.pack("<4I8I2I", version, samples, 0, 0, *formats, len(label), len(function)) + tail + label +
            function)


# applegpu-nt 27.3's output for a tile function with an explicit imageblock, on g15s and g17s alike:
# (sample size, struct size, struct alignment, colour formats)
MEASURED = (
    (10, 2, 2, "BGRA8Unorm"),
    (10, 2, 2, "R8Unorm"),
    (10, 2, 2, "B5G6R5Unorm"),
    (12, 4, 4, "BGRA8Unorm"),
    (12, 4, 4, "R8Unorm"),
    (12, 4, 4, "B5G6R5Unorm"),
    (16, 8, 8, "BGRA8Unorm"),
    (16, 8, 8, "R8Unorm"),
    (16, 8, 8, "B5G6R5Unorm"),
    (16, 16, 8),
    (24, 16, 8, "BGRA8Unorm"),
    (24, 16, 8, "R8Unorm"),
    (24, 16, 8, "RGBA16Float"),
    (24, 16, 8, "R8Unorm", "RG16Float"),
    (32, 16, 8, "BGRA8Unorm", "RGBA16Float", "R8Unorm"),
    (32, 16, 8, "RGBA32Float"),
    (24, 16, 8, "B5G6R5Unorm"),
    (24, 16, 8, "RGB10A2Uint"),
    (24, 16, 8, "RGB10A2Unorm"),
    (16, 16, 16),
    (32, 16, 16, "BGRA8Unorm"),
    (32, 16, 16, "R8Unorm"),
    (32, 16, 16, "RGBA16Float"),
    (32, 16, 16, "R8Unorm", "RG16Float"),
    (32, 16, 16, "BGRA8Unorm", "RGBA16Float", "R8Unorm"),
    (32, 16, 16, "RGBA32Float"),
    (32, 16, 16, "B5G6R5Unorm"),
    (32, 16, 16, "RGB10A2Uint"),
    (32, 16, 16, "RGB10A2Unorm"),
    (32, 24, 8, "BGRA8Unorm"),
    (32, 24, 8, "R8Unorm"),
    (32, 24, 8, "B5G6R5Unorm"),
    (48, 32, 16, "BGRA8Unorm"),
    (48, 32, 16, "R8Unorm"),
    (48, 32, 16, "B5G6R5Unorm"),
)


@unittest.skipUnless(shutil.which("cc"), "no host C compiler")
class TileStream(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmp = tempfile.TemporaryDirectory()
        src, cls.exe = os.path.join(cls.tmp.name, "t.c"), os.path.join(cls.tmp.name, "t")
        with open(src, "w") as f:
            f.write(DRIVER)
        subprocess.run(["cc", "-std=c11", "-Wall", "-Werror", "-I", COMPAT, "-o", cls.exe, src], check=True)

    @classmethod
    def tearDownClass(cls):
        cls.tmp.cleanup()

    def ask(self, *lines):
        out = subprocess.run([self.exe], input="\n".join(lines) + "\n", check=True, capture_output=True, text=True)
        return out.stdout.splitlines()

    def find(self, data, off=0):
        return int(self.ask(f"find {off} {data.hex()}")[0])

    def ok(self, kind, payload):
        return self.ask(f"ok {kind} {payload.hex()}")[0] == "1"

    def test_numbers(self):
        types, sizes = self.ask("consts")
        # modern's WIRE-NUMBERS.md gives tile-client 0x58540001-0x585400ff ("XT")
        self.assertEqual(types.split(), ["0x58540001", "0x58540001", "0x58540002", "0x58540003", "0x58540004",
                                         "0x58540005", "0x58540006", "0x58540007", "0x58540008", "0x58540009",
                                         "0x5854000a", "0x5854000a", "0x585400ff"])
        # the payload layouts the header documents, which metalhostd reads with memcpy
        self.assertEqual(sizes.split(), ["16", "16", "8", "8", "20", "12", "12", "4", "32", "8", "68", "16",
                                         "x86sim-tile-rpd", "3", "8"])

    def test_find(self):
        a = command(APPLE_DRAW, b"\1" * 20) + command(APPLE_BUFFER, b"\2" * 12)
        ours = command(XT_DISPATCH, struct.pack("<3I", 16, 16, 1))
        self.assertEqual(self.find(a), len(a), "a segment of Apple's commands only")
        self.assertEqual(self.find(a + ours), len(a))
        self.assertEqual(self.find(a + ours + a), len(a))
        self.assertEqual(self.find(ours + a), 0)
        two = a + ours + a + ours
        self.assertEqual(self.find(two, len(a) + len(ours)), 2 * len(a) + len(ours))
        self.assertEqual(self.find(two, len(two)), len(two))
        # the reserved range is ours; the type past it, Apple's and the mesh client's are not
        self.assertEqual(self.find(a + command(0x585400FF)), len(a))
        self.assertEqual(self.find(a + command(0x58540100)), len(a) + 8)
        self.assertEqual(self.find(command(0x98) + command(0x58540000)), 16)
        mesh = command(XMS_DRAW, b"\0" * 40)
        self.assertEqual(self.find(mesh + a + ours), len(mesh) + len(a), "walks over the mesh client's commands")

    def test_find_stops_at_a_bad_stream(self):
        a = command(APPLE_DRAW, b"\1" * 4)
        ours = command(XT_BUFFER, b"\0" * 16)
        # a header that does not fit, a size under 8, a size past the end: the end (Apple's decoder meets it)
        self.assertEqual(self.find(a + b"\1\2\3\4"), len(a) + 4)
        self.assertEqual(self.find(a + struct.pack("<II", APPLE_DRAW, 4) + ours), len(a) + 8 + len(ours))
        self.assertEqual(self.find(a + struct.pack("<II", APPLE_DRAW, 64) + ours), len(a) + 8 + len(ours))
        self.assertEqual(self.find(struct.pack("<II", XT_BUFFER, 40) + b"\0" * 16), 24)

    def test_payloads(self):
        self.assertTrue(self.ok(XT_BUFFER, struct.pack("<IIQ", 3, 7, 64)))
        self.assertFalse(self.ok(XT_BUFFER, struct.pack("<II", 3, 7)), "short")
        self.assertTrue(self.ok(XT_BUFFER_OFFSET, struct.pack("<IIQ", 0, 0, 16)))
        self.assertTrue(self.ok(XT_TEXTURE, struct.pack("<II", 1, 9)))
        self.assertFalse(self.ok(XT_TEXTURE, struct.pack("<I", 1)))
        self.assertTrue(self.ok(XT_SAMPLER, struct.pack("<IIIff", 0, 4, 1, 0.0, 8.0)))
        self.assertFalse(self.ok(XT_SAMPLER, struct.pack("<III", 0, 4, 1)))
        self.assertTrue(self.ok(XT_BYTES, struct.pack("<II", 2, 5) + b"abcde"))
        self.assertTrue(self.ok(XT_BYTES, struct.pack("<II", 2, 5) + b"abcde\0\0\0"), "padded")
        self.assertTrue(self.ok(XT_BYTES, struct.pack("<II", 2, 0)))
        self.assertFalse(self.ok(XT_BYTES, struct.pack("<II", 2, 6) + b"abcde"), "past the payload")
        self.assertFalse(self.ok(XT_BYTES, struct.pack("<II", 2, 0xFFFFFFFF)))
        self.assertTrue(self.ok(XT_TGMEM, struct.pack("<3I", 0, 1024, 0)))
        self.assertFalse(self.ok(XT_TGMEM, struct.pack("<2I", 0, 1024)))
        self.assertTrue(self.ok(XT_DISPATCH, struct.pack("<3I", 32, 32, 1)))
        self.assertFalse(self.ok(XT_DISPATCH, struct.pack("<2I", 32, 32)))
        self.assertTrue(self.ok(XT_REFUSE, struct.pack("<I", 3) + b"why"))
        self.assertTrue(self.ok(XT_REFUSE, struct.pack("<I", 0)))
        self.assertFalse(self.ok(XT_REFUSE, struct.pack("<I", 4) + b"why"))
        self.assertFalse(self.ok(XT_REFUSE, b""))
        self.assertTrue(self.ok(XT_PASS, struct.pack("<4Q", 16, 16, 40, 1024)))
        self.assertFalse(self.ok(XT_PASS, struct.pack("<3Q", 16, 16, 40)))
        self.assertTrue(self.ok(XT_PASS_COUNTS, struct.pack("<2I", 4, 1)))
        self.assertFalse(self.ok(XT_PASS_COUNTS, struct.pack("<I", 4)))
        # a type a newer libsimshim might write: not read
        self.assertFalse(self.ok(XT_PASS_COUNTS + 1, struct.pack("<I", 0) * 16))
        self.assertFalse(self.ok(APPLE_DRAW, struct.pack("<I", 0) * 16))

    def test_sizes(self):
        self.assertEqual(self.ask("total 0", "total 1", "total 4", "total 5", "total 12", "total 16"),
                         ["8", "12", "12", "16", "20", "24"])
        self.assertEqual(self.ask("fits 4294967295 1 1", "fits 4294967296 1 1", "fits 1 1 4294967296", "fits 0 0 0"),
                         ["1", "0", "0", "1"])

    def test_marker(self):
        m = b"x86sim-tile-rpd\0"
        self.assertEqual(self.ask(f"marker {(m + rpd()).hex()}", f"marker {m.hex()}", f"marker {m[:15].hex()}",
                                  f"marker {(b'X' + m[1:]).hex()}", f"marker {b'x86sim-mesh-rpd'.hex()}00",
                                  f"marker {b'bplist00'.hex()}"),
                         ["1", "1", "0", "0", "0", "0"])

    def test_descriptor(self):
        self.assertEqual(self.ask(f"rpd {rpd().hex()}", f"rpd {rpd(b'blur', b'tileMain').hex()}",
                                  f"rpd {rpd(b'blur', b'tileMain')[:-1].hex()}", f"rpd {rpd(version=2).hex()}",
                                  f"rpd {rpd()[:67].hex()}", f"rpd {rpd(version=1).hex()}",
                                  f"rpd {rpd(b'blur', b'tileMain', version=1).hex()}"),
                         ["1", "1", "0", "0", "0", "0", "0"])
        # the version alone, for metalhostd to name an older client's descriptor (Phase A's, version 1)
        self.assertEqual(self.ask(f"version {rpd(version=1).hex()}", f"version {rpd().hex()}", f"version {b'abc'.hex()}"),
                         ["1", "3", "0"])
        # functionRef is the u32 after the two lengths
        self.assertEqual(struct.unpack_from("<I", rpd(ref=0x1234), 56)[0], 0x1234)
        self.assertEqual(struct.unpack_from("<2I", rpd(ask=0x500000006), 60), (6, 5), "the low word first")

    def texel(self, value):
        got = self.ask(f"texel {value}")[0].split()
        return (int(got[1]), int(got[2])) if got[0] == "1" else None

    def test_texels_are_the_native_tables(self):
        """xt_texel has exactly isr2_targets.METAL's formats (the colour formats the native tile path maps), each at
        isr2_targets' texel size and alignment"""
        values = {v: name for name, (v, _) in isr2_targets.METAL.items()}
        lines = self.ask(*(f"texel {v}" for v in range(0, 700)))
        got = {v: tuple(map(int, line.split()[1:])) for v, line in enumerate(lines) if line.startswith("1 ")}
        self.assertEqual(sorted(got), sorted(values))
        for v, name in values.items():
            size, align, _ = isr2_targets._shape(name)
            self.assertEqual(got[v], (size, align), name)

    def sample(self, *formats):
        formats = list(formats) + [0] * (8 - len(formats))
        return int(self.ask("sample " + " ".join(map(str, formats)))[0])

    def test_sample_length(self):
        """xt_imageblock_sample_length is isr2_targets.imageblock_sample_length (metal2vulkan's rule, Apple's answers)"""
        v = {name: value for name, (value, _) in isr2_targets.METAL.items()}
        # measured on Apple's driver (metal2vulkan pipeline_facts): R8Unorm then RG16Float is 6, not 5 or 8
        self.assertEqual(self.sample(v["R8Unorm"], v["RG16Float"]), 6)
        self.assertEqual(self.sample(v["BGRA8Unorm"]), 4)
        self.assertEqual(self.sample(v["R8Unorm"], v["R32Float"]), 8)
        self.assertEqual(self.sample(*[v["RGBA32Float"]] * 8), 128)
        self.assertEqual(self.sample(), 0)
        self.assertEqual(self.sample(0, v["R8Unorm"], 0, v["R16Float"]), 4, "an unset slot takes no room")
        names = sorted(v)
        combos = [[names[(i * 7 + k * 13) % len(names)] for k in range(1 + i % 8)] for i in range(40)]
        combos += [["R8Unorm", "B5G6R5Unorm"], ["RG8Unorm", "RGB10A2Unorm", "R8Uint"], ["R16Float", "RGBA16Float", "R8Snorm"]]
        for c in combos:
            want = isr2_targets.imageblock_sample_length([{"pixel_format": n} for n in c])
            self.assertEqual(self.sample(*(v[n] for n in c)), want, c)
        # a format with no texel here: -1 - its slot (the client refuses the pipeline by name)
        self.assertEqual(self.sample(v["BGRA8Unorm"], 552), -2, "BGRA10_XR: no native tile mapping")
        self.assertEqual(self.sample(252), -1, "Depth32Float is no colour format")


    def test_sample_length_with_a_struct(self):
        """an explicit imageblock's struct behind the colours: the sample size in applegpu-nt 27.3's output for a tile
        function with that struct (g15s and g17s alike)"""
        v = {name: value for name, (value, _) in isr2_targets.METAL.items()}

        def length(size, align, *names):
            f = [v[n] for n in names] + [0] * (8 - len(names))
            return int(self.ask(f"struct {size} {align} " + " ".join(map(str, f)))[0])
        for want, *args in MEASURED:
            self.assertEqual(length(*args), want, args)
        for names in (["BGRA8Unorm"], ["R8Unorm", "RG16Float"], []):
            f = [v[n] for n in names]
            self.assertEqual(length(0, 0, *names), self.sample(*f), "no struct: the colours alone")
        self.assertEqual(int(self.ask("struct 16 8 80 552 0 0 0 0 0 0")[0]), -2, "a format with no texel, as without one")

    def test_tile_sizes(self):
        """tile_size.tsv: what an encoder's tileWidth and tileHeight answer. mtlvk's side of the same list is
        conn::tile's a_pass_with_tile_dispatches_begins_at_the_size_its_encoder_answered."""
        seen = {"format": 0, "pass": 0}
        for line in read("tests", "metal", "native", "tile_size.tsv").splitlines():
            if line.startswith("#"):
                continue
            kind, *row = line.split("\t")
            seen[kind] += 1
            if kind == "format":
                self.assertEqual(self.ask(f"bytes {row[0]}"), [row[1]], line)
                continue
            colors, samples, memory, length, size, want = row
            f = [int(v) for v in colors.split(",") if v != "-"]
            f = " ".join(map(str, f + [0] * (8 - len(f))))
            self.assertEqual(self.ask(f"tile {samples} {int(memory) << 10} {length} {size.replace('x', ' ')} {f}"), [want], line)
        self.assertGreater(seen["format"], 40)
        self.assertGreater(seen["pass"], 60)
        # The memory comes from what mtlvk says the GPU offers (linux/mtlvk/src/offers.rs `tile_step` has the same steps)
        header = read("host", "simshim", "compat", "simshim_features.h")
        offers = {n: int(v) for n, v in re.findall(r"#define SHIM_OFFERS_(\w+) (\d+)u", header)}
        small, large = offers["TILE_48K"], offers["TILE_48K"] | offers["TILE_64K"]
        self.assertEqual(self.ask("memory 0", f"memory {small - 1}", f"memory {small}", f"memory {large}"),
                         ["32768", "32768", "49152", "65536"])
        self.assertEqual(self.ask("bytes 0", "bytes 252"), ["0", "8"], "no attachment; a format not known")
        # A tile function's explicit imageblock starts where tile memory's colours end, by the same bytes
        for name, (value, _) in isr2_targets.METAL.items():
            if name not in ("R8Unorm_sRGB", "RG8Unorm_sRGB"):
                self.assertEqual(self.ask(f"bytes {value}"), [str(isr2_targets.tile_bytes(name))], name)


# simshim_tile.m's normalized type encodings (xt_norm: no offsets, no const, anonymous structs) -> argument kinds
TOKEN = re.compile(r"\^?(?:\{=[^}]*\}|@\?|[@:vQIfdc*#])")


def args_of(types):
    toks = TOKEN.findall(types)
    if "".join(toks) != types:
        raise ValueError(f"cannot read {types!r}")
    return toks


class TileHooks(unittest.TestCase):
    """The tables simshim_tile.m installs by: each method's type encoding as Metal's headers declare it"""

    def table(self, name):
        src = read("host", "simshim", "compat", "simshim_tile.m")
        m = re.search(r"%s\[\] = \{(.*?)\n\};" % name, src, re.S)
        self.assertIsNotNone(m, name)
        return re.findall(r'\{ "([^"]+)", \(IMP\)(\w+), "([^"]+)" \}', m.group(1))

    # what each selector's arguments are in MTLRenderCommandEncoder.h / MTLDevice.h / MTLRenderPipeline.h (iOS 27 SDK)
    KINDS = {
        "setTileBuffer:offset:atIndex:": ["@", "Q", "Q"],
        "setTileBuffers:offsets:withRange:": ["^@", "^Q", "{=QQ}"],
        "setTileBufferOffset:atIndex:": ["Q", "Q"],
        "setTileBytes:length:atIndex:": ["^v", "Q", "Q"],
        "setTileTexture:atIndex:": ["@", "Q"],
        "setTileTextures:withRange:": ["^@", "{=QQ}"],
        "setTileSamplerState:atIndex:": ["@", "Q"],
        "setTileSamplerStates:withRange:": ["^@", "{=QQ}"],
        "setTileSamplerState:lodMinClamp:lodMaxClamp:atIndex:": ["@", "f", "f", "Q"],
        "setTileSamplerStates:lodMinClamps:lodMaxClamps:withRange:": ["^@", "^f", "^f", "{=QQ}"],
        "setThreadgroupMemoryLength:offset:atIndex:": ["Q", "Q", "Q"],
        "dispatchThreadsPerTile:": ["{=QQQ}"],
    }

    def test_encoder_types(self):
        rows = self.table("tile_encoder_hooks") + self.table("tile_tgmem_hooks")
        self.assertEqual([s for s, _, _ in self.table("tile_tgmem_hooks")], ["setThreadgroupMemoryLength:offset:atIndex:"])
        self.assertEqual(sorted(s for s, _, _ in rows), sorted(self.KINDS))
        for sel, _, types in rows:
            toks = args_of(types)
            self.assertEqual(toks[:3], ["v", "@", ":"], sel)
            self.assertEqual(toks[3:], self.KINDS[sel], sel)

    def test_device_types(self):
        rows = self.table("tile_device_hooks")
        self.assertEqual({s: args_of(t) for s, _, t in rows}, {
            "newRenderPipelineStateWithTileDescriptor:options:reflection:error:": ["@", "@", ":", "@", "Q", "^@", "^@"],
            "newRenderPipelineStateWithTileDescriptor:options:completionHandler:": ["v", "@", ":", "@", "Q", "@?"],
        })

    def test_pipeline_state_types(self):
        self.assertEqual([(s, args_of(t)) for s, _, t in self.table("tile_pso_hooks")],
                         [("requiredThreadsPerTileThreadgroup", ["{=QQQ}", "@", ":"])])
        # MTLSimRenderPipelineState's own (0 for every state), replaced with the original kept for other states
        self.assertEqual([(s, args_of(t)) for s, _, t in self.table("tile_pso_own")],
                         [("imageblockSampleLength", ["Q", "@", ":"]),
                          ("imageblockMemoryLengthForDimensions:", ["Q", "@", ":", "{=QQQ}"])])

    def test_every_function_is_defined(self):
        src = read("host", "simshim", "compat", "simshim_tile.m")
        for name in ("tile_device_hooks", "tile_encoder_hooks", "tile_tgmem_hooks", "tile_pso_hooks", "tile_pso_own"):
            for sel, imp, _ in self.table(name):
                self.assertRegex(src, r"\nstatic \w+ %s\(id self, SEL _cmd" % imp, f"{sel}: {imp}")


class TileInstall(unittest.TestCase):
    def test_installs_once_and_after_dlopen(self):
        src = read("host", "simshim", "compat", "simshim_tile.m")
        added = body(src, "tile_added")
        self.assertRegex(added, r"__atomic_exchange_n\(&done, ", "tile_added can install twice")
        for cls in ("MTLSimDevice", "MTLSimRenderCommandEncoder", "MTLSimRenderPipelineState", "MTLSimOperation"):
            self.assertIn(f'objc_getClass("{cls}")', added)
        self.assertIn("tile_added(NULL, 0)", body(src, "shim_tile_load"))
        self.assertIn("_dyld_register_func_for_add_image(tile_added)", body(src, "shim_tile_setup"))
        shim = read("host", "simshim", "compat", "simshim.c")
        self.assertRegex(shim, r"\nvoid shim_tile_load\(void\);")
        self.assertRegex(body(shim, "shim_metal_dlopen"), r"\bshim_tile_load\(\);")

    def test_every_encoder_answers_its_tile_size(self):
        """MetalSerializer's render encoder declares tileWidth and tileHeight, answers them and never sets them.
        MTLSimCommandBuffer's renderCommandEncoderWithDescriptor: makes every one of them, a parallel encoder's too."""
        src = read("host", "simshim", "compat", "simshim_tile.m")
        make = body(src, "xt_install_tile_size")
        for want in ('"renderCommandEncoderWithDescriptor:"', 'xt_own_ivar(rser, "tileWidth")',
                     'xt_own_ivar(rser, "tileHeight")', 'xt_types_are(make, "@@:@", "MTLSimCommandBuffer")'):
            self.assertIn(want, make)
        self.assertLess(make.index("cb_render_was ="), make.index("method_setImplementation"))
        self.assertIn("xt_install_tile_size();", body(src, "tile_added"))
        encoder = body(src, "cb_render_encoder")
        self.assertIn("cb_render_was)(self, _cmd, d)", encoder)
        self.assertIn("shim_tile_size([(id<MTLCommandBuffer>)self device], d, &w, &h);", encoder)
        self.assertIn("*(NSUInteger*)((char*)enc + off_tile_width) = w;", encoder)
        self.assertIn("*(NSUInteger*)((char*)enc + off_tile_height) = h;", encoder)
        size = body(src, "shim_tile_size")
        for want in ("colorAttachments", "depthAttachment", "stencilAttachment", "defaultRasterSampleCount",
                     "imageblockSampleLength", "tileWidth", "tileHeight", "xt_tile_size(",
                     "shim_tile_memory(shim_carry_offers(dev))"):
            self.assertIn(want, size)
        # Metal 4's encoder is libsimshim's own: the same answer
        mtl4 = read("host", "simshim", "compat", "simshim_mtl4.m")
        self.assertIn("shim_tile_size([cb device], p, &_tileWidth, &_tileHeight);", mtl4)

    def test_a_pass_names_the_size_that_depends_on_the_tile_memory(self):
        """With several samples a pixel the answer goes by what the client knows of the tile memory. mtlvk takes the size from
        the pass, so that both go by one, also where the client was told of no memory (X86SIM_CARRY=0). mtlvk counts on
        32 KB for a pass that names none, as an older libsimshim does (conn/tile.rs `open_sizes`)."""
        src = read("host", "simshim", "compat", "simshim_tile.m")
        encoder, size = body(src, "cb_render_encoder"), body(src, "shim_tile_size")
        order = ["BOOL by_memory = shim_tile_size(", "struct xt_pass c = ", "if (by_memory) c.tile_width = w, c.tile_height = h;",
                 "objc_setAssociatedObject(enc, &k_pass, "]
        self.assertEqual(sorted(order, key=encoder.index), order)
        # A pass that names none is an older client's (`older_client`), so every pass with several samples names it, also one
        # that has no colour. metal2vulkan counts the samples in the same order (`RenderPassDescriptor::samples`)
        order = ["if (!any) any = t;", "depthAttachment", "stencilAttachment", "defaultRasterSampleCount", "return samples > 1;"]
        self.assertEqual(sorted(order, key=size.index), order)

    def test_a_pass_sends_what_it_names_before_its_first_tile_dispatch(self):
        """MetalSerializer's copy of a render pass descriptor has no tileWidth, tileHeight, imageblockSampleLength or
        threadgroupMemoryLength: the encoder keeps them, and sends them once, only if it dispatches tiles or sets
        threadgroup memory, which its draws may read without any dispatch."""
        src = read("host", "simshim", "compat", "simshim_tile.m")
        encoder = body(src, "cb_render_encoder")
        self.assertIn("{ [d tileWidth], [d tileHeight], [d imageblockSampleLength], [d threadgroupMemoryLength] }", encoder,
                      "in the order of struct xt_pass")
        self.assertIn("if (c.tile_width || c.tile_height || c.sample_length || c.threadgroup_length)", encoder)
        self.assertIn("objc_setAssociatedObject(enc, &k_pass, ", encoder)
        self.assertNotIn("xt_cmd(enc, XT_PASS, ", encoder, "a pass that uses no tile memory sends none of the four")
        send = body(src, "xt_send_pass")
        self.assertLess(send.index("if (!pass) return;"), send.index("xt_cmd(enc, XT_PASS, "))
        self.assertLess(send.index("xt_cmd(enc, XT_PASS, "), send.index("&k_pass, nil, "), "once an encoder")
        dispatch = body(src, "enc_dispatch")
        self.assertLess(dispatch.index("xt_send_pass(self);"), dispatch.index("s_splits"), "in front of the dispatch")
        memory = body(src, "enc_tgmem")
        self.assertLess(memory.index("xt_send_pass(self);"), memory.index("xt_cmd(self, XT_TGMEM, "))
        self.assertEqual(src.count("xt_send_pass(self);"), 2)

    def test_a_pass_sends_what_it_counts_by_as_its_encoder_begins(self):
        """MetalSerializer's copy of a render pass descriptor has no defaultRasterSampleCount and no
        visibilityResultType either, and any draw may depend on them: they go before every other command."""
        src = read("host", "simshim", "compat", "simshim_tile.m")
        encoder = body(src, "cb_render_encoder")
        self.assertIn("{ (uint32_t)[d defaultRasterSampleCount], xt_visibility_type(d) }", encoder,
                      "in the order of struct xt_pass_counts")
        self.assertIn("if (off_stream && (n.raster_samples || n.visibility_type))", encoder,
                      "nothing new for a pass that names neither, or into a stream that is not the one written for")
        self.assertLess(encoder.index("if (off_stream && "), encoder.index("xt_cmd(enc, XT_PASS_COUNTS, "))
        # iOS 27.3's MTLRenderPassDescriptor has no visibilityResultType: a Metal 4 pass hands its own over
        kind = body(src, "xt_visibility_type")
        self.assertLess(kind.index("respondsToSelector:type"), kind.index("objc_getAssociatedObject(d, &k_visibility)"))
        self.assertIn("objc_setAssociatedObject(d, &k_visibility, ", body(src, "shim_pass_visibility"))
        made = body(read("host", "simshim", "compat", "simshim_mtl4.m"), "m3_pass")
        self.assertIn("shim_pass_visibility(p, (NSUInteger)[d visibilityResultType]);", made)
        self.assertLess(made.index(" copy];"), made.index("shim_pass_visibility("), "on the copy the encoder is made with")

    def test_no_runtime_switch(self):
        """merged code takes no environment switch: the refusal is the behaviour"""
        self.assertNotIn("getenv", read("host", "simshim", "compat", "simshim_tile.m"))
        self.assertNotRegex(body(read("host", "metalhostd", "vkmtl.m"), "vk_tile_hooks"), r"getenv")

    def test_replaces_only_what_the_runtime_has(self):
        src = read("host", "simshim", "compat", "simshim_tile.m")
        dev = body(src, "xt_install_device")
        self.assertIn("xt_own(dev,", dev, "only MTLSimDevice's own (aborting) entry points are replaced")
        self.assertIn("xt_types_are(own,", dev)
        self.assertLess(dev.index("xt_pso_ok()"), dev.index("method_setImplementation"),
                        "the entry points stay the runtime's when no pipeline state can be made")
        add = body(src, "xt_add_table")
        self.assertIn("xt_own(cls, s)", add, "a newer runtime's own method is kept")
        self.assertIn("class_respondsToSelector(cls, s)", add)
        # iOS 27.3's MTLRenderPipelineState protocol does not declare requiredThreadsPerTileThreadgroup (x86 loop
        # 12-16: "left out", so an app's call raised): a method the protocol has no types for gets the SDK's
        self.assertIn("if (!d.types) types = xt_anon(t[i].types);", add)
        self.assertLess(add.index("xt_anon(t[i].types)"), add.index("strcmp(got, t[i].types) == 0"))
        anon = body(src, "xt_anon")
        self.assertIn("*p == '{' && p[1] == '='", anon, "{=QQQ} becomes {?=QQQ}, Metal's anonymous MTLSize")
        pso = body(src, "xt_install_pso")
        self.assertIn("xt_own(pso,", pso)
        self.assertLess(pso.index("method_getImplementation(own)"), pso.index("method_setImplementation"),
                        "the runtime's answer is kept before the replacement runs")
        ok = body(src, "xt_pso_ok")
        for want in ('xt_own_ivar(c_pso, "_device")', 'xt_own_ivar(c_pso, "_pipelineRef")', '"@@:@@"', '"I@:"',
                     'strcmp(ivar_getTypeEncoding(rv), "I")'):
            self.assertIn(want, ok)


class TilePipelineState(unittest.TestCase):
    """How libsimshim makes the app's tile pipeline state: MTLSimDevice's way (RE of MTLSimDriver's
    initWithDevice:pipelineRef:descriptor:: the superclass's initializer, then _device retained and _pipelineRef)"""

    def test_state_is_made_as_the_simulator_makes_its_own(self):
        src = read("host", "simshim", "compat", "simshim_tile.m")
        st = body(src, "xt_state")
        self.assertIn("[c_pso alloc]", st)
        self.assertIn("objc_msgSendSuper)(&sup, s_tile_init, dev, d)", st)
        self.assertIn(".super_class = class_getSuperclass(c_pso)", st)
        self.assertIn("*(id*)((char*)p + off_pso_device) = [dev retain];", st)
        self.assertIn("*(uint32_t*)((char*)p + off_pso_ref) = ref;", st)
        self.assertIn('"initWithDeviceAndTileDesc:tilePipelineStateDescriptor:"', src)

    def test_request_sends_the_function_reference(self):
        src = read("host", "simshim", "compat", "simshim_tile.m")
        req = body(src, "xt_tile_request")
        # an app's library function has functionRef 0 (x86 loop 12-16: "the tile function has no MetalSerializer
        # reference"): it is sent as a function variant first, as simshim_link.m sends a linked function
        self.assertIn("shim_function_ref(tf, fwhy, sizeof fwhy)", req)
        self.assertIn("return lk_ref(f, why, wn);", body(read("host", "simshim", "compat", "simshim_link.m"),
                                                          "shim_function_ref"))
        self.assertIn("xt_tile_rpd_data(d, fref, ask)", req)
        self.assertIn(".functionRef = function_ref", body(src, "xt_tile_rpd_data"))
        # MetalSerializer's reference is 0 where metalhostd makes it (its reply carries it): sent all the same
        self.assertNotIn("MetalSerializer made no render pipeline reference", src)
        self.assertNotRegex(req, r"ref \? xt_send|if \(!ref\)")
        self.assertIn("state = xt_state(dev, r, d, &a)", req)
        self.assertIn("s_ser_release, ref", req)

    def test_async_hands_over_the_state(self):
        src = read("host", "simshim", "compat", "simshim_tile.m")
        a = body(src, "dev_tile_pipeline_async")
        self.assertIn("id state = dev_tile_pipeline(self, _cmd, copy, options, &reflection, &e);", a)
        self.assertIn("h(state, reflection, e);", a)
        self.assertIn("[state release];", a)
        self.assertIn('"x86Sim: tile render pipeline refused: %s"', body(src, "dev_tile_pipeline"))

    def test_reflection_is_made_for_a_made_state_only(self):
        """The options' reflection comes with a state, never with a refusal; Metal's reader of it aborts on a function
        type other than a kernel's or a fragment function's, so those are left out before it is asked."""
        d = body(read("host", "simshim", "compat", "simshim_tile.m"), "dev_tile_pipeline")
        self.assertRegex(d, r"if \(state\) \{\s+if \(reflection\) \*reflection = shim_tile_reflection\(self, \[d tileFunction\], options\);")
        self.assertIn("if (reflection) *reflection = nil;", d)
        r = body(read("host", "simshim", "compat", "simshim_reflect.m"), "shim_tile_reflection")
        self.assertIn("if (!shim_reflection_asked(options) || !function) return nil;", r)
        self.assertLess(r.index("type != MTLFunctionTypeKernel && type != MTLFunctionTypeFragment"), r.index("[c alloc]"))

    def test_answers(self):
        src = read("host", "simshim", "compat", "simshim_tile.m")
        nc = body(src, "xt_not_carried")
        self.assertIn("xt_imageblock_sample_length(f)", nc)
        for why in ("requiredThreadsPerThreadgroup", "linked functions", "preloaded libraries", "has no imageblock texel"):
            self.assertIn(why, nc)
        self.assertIn("a.sample_length * s.width * s.height * a.samples", body(src, "pso_memory_length"))
        self.assertIn("pso_sample_length_was)(self, _cmd)", body(src, "pso_sample_length"))
        self.assertIn("return (MTLSize){ 0, 0, 0 };", body(src, "pso_required_threads"))

    def test_the_sample_length_is_metalhostds(self):
        """mtlvk's TILE_RPS_NEW answer -> vkmtl.m's length, kept under the descriptor's number -> metalhostd's guard ->
        libsimshim's state: every link of the path an app's imageblockSampleLength takes"""
        src = read("host", "simshim", "compat", "simshim_tile.m")
        req = body(src, "xt_tile_request")
        self.assertIn("while (!ask) arc4random_buf(&ask, sizeof ask);", req)
        self.assertLess(req.index("xt_ask_sample(ask, &a);"), req.index("state = xt_state(dev, r, d, &a)"),
                        "the state keeps a copy of the answers: asked before it is made")
        self.assertLess(req.index("if (r) {"), req.index("xt_ask_sample(ask, &a);"), "only for a pipeline that was made")
        self.assertIn("shim_host_ask(XT_ASK_SAMPLE, ask, &a->sample_length", body(src, "xt_ask_sample"))
        ask = body(read("host", "simshim", "compat", "simshim.c"), "shim_host_ask")
        self.assertIn("pthread_mutex_lock(&shim_etc_lock);", ask, "one ask at a time")
        self.assertNotIn("shim_etc_unanswered", ask, "a missing answer here does not end the format asks")
        guard = body(read("host", "metalhostd", "metalhostd.m"), "guarded_set_event_handler")
        self.assertLess(guard.index("answer_tile_sample(r, e); return;"), guard.index("xpc_connection_get_context"))
        vk = read("host", "metalhostd", "vkmtl.m")
        self.assertIn("vk_tile_sample_keep(objc_getAssociatedObject(d, k_tile_ask), p->_tileSample);", vk)
        self.assertIn("(uint64_t)r.ask[1] << 32 | r.ask[0]", body(vk, "vk_tile_rpd"))
        self.assertIn("w.i32(0).u32(0).u32(size).u32(align);", read("linux", "mtlvk", "src", "conn.rs"))


class TileHost(unittest.TestCase):
    def test_both_ends_share_the_header(self):
        for path in (("host", "simshim", "compat", "simshim_tile.m"), ("host", "metalhostd", "vkmtl.m")):
            self.assertIn('#include "simshim_tilestream.h"', read(*path), "/".join(path))
        build = read("build", "mac-build-arm64-shims.sh")
        self.assertRegex(build, r"simshim_tile\.m simshim_tilestream\.h")
        self.assertRegex(build, r"-fno-objc-arc -c -o tile\.o simshim_tile\.m &&")
        self.assertRegex(build, r"\btile\.o\b[^\n]*\" ;;|\btile\.o \\")
        self.assertRegex(build, r'-C "\$X/host/simshim/compat" [^|]*simshim_tilestream\.h')
        self.assertIn('"host/simshim/compat/simshim_tilestream.h"', read("tests", "ci", "guest-binaries.toml"))

    def test_metalhostd_reads_every_command(self):
        vk = read("host", "metalhostd", "vkmtl.m")
        apply = body(vk, "vk_tile_apply")
        for t in ("XT_BUFFER", "XT_BUFFER_OFFSET", "XT_BYTES", "XT_TEXTURE", "XT_SAMPLER", "XT_TGMEM", "XT_DISPATCH",
                  "XT_REFUSE", "XT_PASS", "XT_PASS_COUNTS"):
            self.assertRegex(apply, r"case %s:" % t, t)
        self.assertIn("xt_payload_ok(type, p, n)", apply, "a payload is checked before it is read")
        # each bind is recorded on the encoder; a dispatch with a tile render pipeline bound sends the ones changed
        # since the last (vk_tile_send), then itself; with none bound it fails the command buffer by name. Threadgroup
        # memory goes to a native mtlvk at once, for the draws that read it, and is recorded for a plain one
        cases = {m.group(1): m.group(2) for m in re.finditer(r"case (XT_\w+): \{(.*?)\n\t\}", apply, re.S)}
        for t, kind in (("XT_BUFFER", '"buffer"'), ("XT_BYTES", '"buffer"'), ("XT_TEXTURE", '"texture"'),
                        ("XT_SAMPLER", '"sampler"'), ("XT_TGMEM", '"threadgroup"')):
            self.assertIn("vk_tile_record(e, %s, c.index," % kind, cases[t], t)
        self.assertRegex(cases["XT_TGMEM"], r"if \(g_vk_native\)\s+\[\(id<MTLRenderCommandEncoder>\)e setThreadgroupMemoryLength:"
                                            r"c\.length offset:c\.offset atIndex:c\.index\];\s+else\s+vk_tile_record\(")
        # setTileBufferOffset: moves the recorded buffer; with none recorded, the offset alone
        off = cases["XT_BUFFER_OFFSET"]
        self.assertIn('vk_tile_record(e, "buffer", c.index, @[ was[0], @(c.offset) ])', off)
        self.assertIn('vk_tile_record(e, "buffer offset", c.index, @(c.offset))', off)
        # what the pass names goes to mtlvk with it, as the encoder ends
        for field, sent in (("tile_width", "_tileWidth"), ("tile_height", "_tileHeight"),
                            ("sample_length", "_imageblockSampleLength"), ("threadgroup_length", "_threadgroupMemoryLength")):
            self.assertIn("e->%s = c->%s;" % (sent, field), body(vk, "vk_tile_pass"))
        # a plain mtlvk refuses a pass that has any of them: there they wait for a tile dispatch, so that an encoder that
        # only sets a threadgroup memory length completes
        self.assertRegex(cases["XT_PASS"], r"if \(g_vk_native\) vk_tile_pass\(e, &c\);\s+else e->_asked = c;")
        self.assertRegex(cases["XT_DISPATCH"], r"if \(!g_vk_native\) vk_tile_pass\(e, &e->_asked\);\s+vk_tile_send\(e\);")
        self.assertEqual(vk.count("vk_tile_pass(e, "), 2)
        for field, sent in (("raster_samples", "_pass.defaultRasterSampleCount"), ("visibility_type", "_visType")):
            self.assertIn("e->%s = c.%s;" % (sent, field), cases["XT_PASS_COUNTS"])
        d = cases["XT_DISPATCH"]
        self.assertIn("!e->_bound || !e->_bound->_tile", d)
        self.assertIn("no tile render pipeline is bound", d)
        self.assertLess(d.index("vk_tile_send(e);"), d.index("dispatchThreadsPerTile:MTLSizeMake(c.width, c.height, 1)"))
        self.assertIn("vk_tile_refuse(e, t)", d)
        self.assertNotRegex(apply, r"cmd:VKMTL_C_RE_(DISPATCH_TILE|TGMEM)", "through the encoder's own calls only")
        record = body(vk, "vk_tile_record")
        self.assertIn("objc_setAssociatedObject(e, &g_tile_record_key, r, OBJC_ASSOCIATION_RETAIN", record,
                      "the record, and the objects it names, live as long as the encoder")
        self.assertIn("[dirty addObject:k];", record)
        send = body(vk, "vk_tile_send")
        for call in ("setTileBytes:", "setTileBuffer:", "setTileBufferOffset:", "setTileTexture:",
                     "setTileSamplerState:first lodMinClamp:", "setTileSamplerState:v atIndex:",
                     "setThreadgroupMemoryLength:"):
            self.assertIn(call, send, call)
        self.assertIn("[dirty removeAllObjects];", send, "a slot goes once until it is set again")

    def test_tile_memory_is_not_carried_across_encoders(self):
        """Each encoder of a parallel render encoder, or of a suspended Metal 4 pass, is a pass of its own to mtlvk, whose
        tiles' threadgroup memory begins at zero: after one that set a length, a later one's is sent as 0, so that mtlvk
        refuses what takes the argument and nothing else. Runs metalhostd's own lines."""
        vk = read("host", "metalhostd", "vkmtl.m")
        tile = vk[vk.index("@implementation VKMTLRenderCommandEncoder (VKTile)"):]
        method = "- (void)setThreadgroupMemoryLength:(NSUInteger)n offset:(NSUInteger)o atIndex:(NSUInteger)i {\n"
        tile = tile[tile.index(method) + len(method):]
        tile = tile[:tile.index("\n}\n")]
        self.assertEqual(tile.count("[self cmd:VKMTL_C_RE_TGMEM data:c size:sizeof(c)];"), 1)
        encoder = vk[vk.index("@implementation VKMTLRenderCommandEncoder\n"):]
        end = encoder[encoder.index("- (void)endEncoding {"):]
        end = end[:end.index("\n}\n")]
        kept = [line for line in end.splitlines() if "_tileMemory" in line]
        self.assertEqual(len(kept), 2)
        source = '''
#include <stdint.h>
#include <stdio.h>
#include <string.h>
typedef unsigned long NSUInteger;
enum { NO, YES, VKMTL_TILE_STAGE = 4 };
#define VK_GAP_ONCE(text) (void)text
static struct { int _tileMemory; } buffer, *_cb = &buffer;
static int _goesOn, _tileMemory;
static void set(NSUInteger n, NSUInteger o, NSUInteger i)
{
%s
}
static void end(void)
{
%s
}
int main(int argc, char** argv)  // an argument for each encoder: + a later one of its pass, then its lengths' digits
{
	for (int a = 1; a < argc; a++) {
		_goesOn = argv[a][0] == '+';
		_tileMemory = NO;
		for (const char* p = argv[a] + 1; *p; p++) set(16 * (*p - '0'), 32, p - argv[a] - 1);
		end();
		printf(a + 1 < argc ? "/" : "");
	}
}
''' % (tile.replace("[self cmd:VKMTL_C_RE_TGMEM data:c size:sizeof(c)];", 'printf("%u:%u+%u ", c[1], c[2], c[3]);'),
       "\n".join(kept))
        if not shutil.which("cc"):
            self.skipTest("no host C compiler")
        with tempfile.TemporaryDirectory() as d:
            exe = os.path.join(d, "memory")
            subprocess.run(["cc", "-std=c11", "-Wall", "-Werror", "-Wno-format-security", "-x", "c", "-", "-o", exe],
                           input=source, text=True, check=True)
            for encoders, want in (
                    ("-1", "0:16+32"),                       # an encoder of its own
                    ("-12", "0:16+32 1:32+32"),
                    ("-1 +1", "0:16+32 /0:0+0"),             # a later one of the same pass
                    ("-1 + +1", "0:16+32 //0:0+0"),          # with one between them that sets none
                    ("- +1", "/0:16+32"),                    # the first that sets one may be a later one
                    ("- +1 +2", "/0:16+32 /0:0+0"),
                    ("-0 +1", "0:0+32 /0:16+32"),            # a length of zero is no memory
                    ("-1 +0", "0:16+32 /0:0+32"),
                    ("-1 -1", "0:16+32 /0:16+32"),           # two passes
                    ("-1 - +1", "0:16+32 //0:16+32")):       # the pass between ends what the first one had
                out = subprocess.run([exe] + encoders.split(), check=True, capture_output=True, text=True).stdout
                self.assertEqual(out.strip(), want, encoders)

    def test_metalhostd_knows_tile_states(self):
        vk = read("host", "metalhostd", "vkmtl.m")
        self.assertRegex(vk, r"\n\tBOOL _tile;")
        self.assertRegex(vk, r"VKMTLRenderPipelineState\* _bound;")
        bind = re.search(r"- \(void\)setRenderPipelineState:\(id<MTLRenderPipelineState>\)p \{\n\tuint64_t c = vid\(p\);\n"
                         r"\t\[_cb keep:p\];\n(.*?)\n\}", vk, re.S)
        self.assertIn("_bound = ", bind.group(1), "the render encoder keeps the bound state")
        tile = re.search(r"newRenderPipelineStateWithTileDescriptor:\(MTLTileRenderPipelineDescriptor\*\)d\s*"
                         r"options:\(MTLPipelineOption\)o reflection:.*?\n\}", vk, re.S).group(0)
        self.assertIn("p->_tile = YES;", tile)
        self.assertIn("xt_tile_sample_length(formats, layout[0], layout[1])", tile)
        rpd = body(vk, "vk_tile_rpd")
        self.assertIn("vk_tile_function(ctx, r.functionRef)", rpd)
        self.assertIn("objc_setAssociatedObject(d, k_link_error, why, OBJC_ASSOCIATION_RETAIN)", rpd,
                      "what metalhostd cannot make rides on the descriptor for the tile maker to refuse by name")
        self.assertIn("xt_tile_rpd_version(body, bn)", rpd)
        self.assertNotIn("return nil;", rpd, "a tile descriptor is always made: the maker refuses it by name")
        self.assertIn('"functionWithFunctionRef:"', body(vk, "vk_tile_function"))
        hooks = body(vk, "vk_tile_hooks")
        self.assertIn("decodeWithHeader:withIterator:", hooks)
        self.assertIn("newRenderPipelineDescriptorWithSerializedData:deserializationContext:", hooks)
        self.assertIn("vkRenderWithDescriptor:error:", hooks)
        make = body(vk, "vk_make_device")
        self.assertLess(make.index("vk_borrow_device_methods();"), make.index("vk_tile_hooks();"),
                        "the tile hooks wrap the borrowed deserializer")
        if "vk_mesh_stream_hook();" in make:
            self.assertLess(make.index("vk_mesh_stream_hook();"), make.index("vk_tile_hooks();"),
                            "the tile decoder hook wraps the mesh one")

    def test_tile_pipeline_goes_to_the_tile_maker(self):
        vk = read("host", "metalhostd", "vkmtl.m")
        render = body(vk, "vk_tile_render")
        self.assertIn("MTLTileRenderPipelineDescriptor", render)
        self.assertIn("newRenderPipelineStateWithTileDescriptor:", render)
        rpd = body(vk, "vk_tile_rpd")
        self.assertIn("xt_has_marker(", rpd)
        self.assertIn("xt_tile_rpd_ok(", rpd)
        self.assertIn("g_tile_rpd)(self, _cmd, data, ctx)", rpd, "anything else goes to the deserializer before")
        tile = re.search(r"newRenderPipelineStateWithTileDescriptor:\(MTLTileRenderPipelineDescriptor\*\)d\s*"
                         r"options:\(MTLPipelineOption\)o reflection:.*?\n\}", vk, re.S)
        self.assertIn("VKMTL_TILE_RPS_NEW", tile.group(0))


class TileWire(unittest.TestCase):
    def test_refusal_number(self):
        """VKMTL_C_RE_REFUSE: metalhostd, mtlvk and the suite's wire agree, and mtlvk fails the command buffer"""
        self.assertRegex(read("host", "metalhostd", "vkmtl_proto.h"), r"\bVKMTL_C_RE_REFUSE = 94,")
        self.assertRegex(read("linux", "mtlvk", "src", "proto.rs"), r"pub const C_RE_REFUSE: u32 = 94;")
        self.assertRegex(read("tests", "metal", "native", "suite", "wire.py"), r"\nC_RE_REFUSE = 94\n")
        conn = read("linux", "mtlvk", "src", "conn.rs")
        arm = re.search(r"C_RE_REFUSE => \{(.*?)\n\s*\}", conn, re.S)
        self.assertIsNotNone(arm, "conn.rs has no C_RE_REFUSE arm")
        self.assertIn("return Err(", arm.group(1))
        self.assertIn("VKMTL_C_RE_REFUSE", body(read("host", "metalhostd", "vkmtl.m"), "vk_tile_refuse"))


class TileProbe(unittest.TestCase):
    def test_features_tile_pipeline_covers_every_entry(self):
        """mtlprobe features tile-pipeline (the Mac row): in either mode it calls the other maker,
        requiredThreadsPerTileThreadgroup of a render pipeline and every tile encoder call with no tile pipeline bound,
        each named before it is called; with a tile pipeline (native) it checks the state's answers and the pixels"""
        src = read("tests", "metal", "mtlprobe.m")
        pipeline = body(src, "feat_tile_pipeline")
        self.assertIn("feat_tile_entries(c, name, d, p != nil);", pipeline, "every other entry, in either mode")
        self.assertIn("if (p) feat_tile_pixels(c, name, p);", pipeline)
        self.assertIn("if (p) feat_tile_explicit(c, name);", pipeline)
        self.assertIn("sample == 24 && memory == 24 * 32 * 32", body(src, "feat_tile_explicit"))
        px = body(src, "feat_tile_pixels")
        for want in ("dispatchThreadsPerTile:MTLSizeMake(32, 32, 1)", "setTileBytes:", "setTileBufferOffset:",
                     "getBytes:", "imageblockSampleLength", "threadgroupSizeMatchesTileSize",
                     "requiredThreadsPerTileThreadgroup", "imageblockMemoryLengthForDimensions:"):
            self.assertIn(want, px, want)
        self.assertLess(px.index('feat_responds(name, p, "requiredThreadsPerTileThreadgroup")'),
                        px.index("p.requiredThreadsPerTileThreadgroup"), "a runtime without it says missing, never raises")
        self.assertLess(px.index("setTileBytes:"), px.index("setRenderPipelineState:p"),
                        "a bind set before the tile pipeline reaches its dispatch")
        self.assertIn("imageblock<FeatIB, imageblock_layout_implicit>", src)
        refused = body(src, "feat_tile_entries")
        sels = list(TileHooks.KINDS) + ["newRenderPipelineStateWithTileDescriptor:options:completionHandler:",
                                        "requiredThreadsPerTileThreadgroup"]
        for sel in sels:
            self.assertIn('feat_calling(name, %s, "%s");' % ("c->dev" if "Descriptor" in sel else "rp" if
                          sel.startswith("required") else "re", sel), refused, sel)


if __name__ == "__main__":
    unittest.main()
