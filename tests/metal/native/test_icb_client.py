"""Indirect command buffers from the simulator client: the wire between libsimshim (host/simshim/compat/simshim_icb.m)
and metalhostd (host/metalhostd/vkmtl.m), host/simshim/compat/simshim_icbwire.h. Its numbers stay in the block the
lane claimed and clear of MetalSerializer's own, its bits are vkmtl_proto.h's, and the checks metalhostd makes before
it reads a client's bytes (encodings, segment splitting, command payloads) hold. The header is built here with the
host's C compiler: no Apple toolchain, no GPU."""
from pathlib import Path
import re
import shutil
import struct
import subprocess
import tempfile
import unittest

ROOT = Path(__file__).resolve().parents[3]
HDR = ROOT / "host/simshim/compat/simshim_icbwire.h"
PROTO = ROOT / "host/metalhostd/vkmtl_proto.h"

BLOCK = range(0x58490001, 0x58490100)  # 'XI': the icb-client block of WIRE-NUMBERS.md

DRIVER = r"""
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include "simshim_icbwire.h"
static uint8_t in[1 << 16];
static size_t slurp(void) { return fread(in, 1, sizeof in, stdin); }
int main(int argc, char** argv)
{
	const char* m = argv[1];
	if (!strcmp(m, "sizes")) {
		printf("reply %zu new %zu ref %zu pso %zu args %zu encode %zu entry %zu\n", sizeof(struct xi_reply),
			sizeof(struct xi_new), sizeof(struct xi_ref), sizeof(struct xi_pso), sizeof(struct xi_args),
			sizeof(struct xi_encode), sizeof(struct xi_entry));
		printf("execute %zu execute_indirect %zu\n", sizeof(struct xi_execute), sizeof(struct xi_execute_indirect));
		for (uint32_t c = 0; c <= XI_CALL_LAST + 1; c++) printf("%d ", xi_call_size(c));
		printf("\n");
		return 0;
	}
	size_t n = slurp();
	if (!strcmp(m, "entries")) printf("%d\n", xi_entries_ok(in, n, (uint32_t)strtoul(argv[2], NULL, 0)));
	else if (!strcmp(m, "find"))
		printf("%llu\n", (unsigned long long)xi_find(in, strtoull(argv[2], NULL, 0), n,
			!strcmp(argv[3], "cs") ? xi_is_cs : xi_is_apple_blit));
	else if (!strcmp(m, "read")) {
		struct xi_cmd c;
		int ok = xi_read_cmd((uint32_t)strtoul(argv[2], NULL, 0), in, n, &c);
		printf("%d %u %u %llu %llu %llu\n", ok, c.icb, c.other, (unsigned long long)c.location,
			(unsigned long long)c.length, (unsigned long long)c.index);
	} else if (!strcmp(m, "refused")) {
		// argv: count location length, then the refused commands
		uint64_t count = strtoull(argv[2], NULL, 0);
		const char** r = calloc(count ? count : 1, sizeof(char*));
		for (int i = 5; i < argc; i++) r[strtoull(argv[i], NULL, 0)] = "x";
		printf("%lld\n", (long long)xi_first_refused(argc > 5 ? r : NULL, count, strtoull(argv[3], NULL, 0),
			strtoull(argv[4], NULL, 0)));
	}
	return 0;
}
"""


def enum_values(text, prefix):
    out = {}
    for name, v in re.findall(r"\b(" + prefix + r"[A-Z0-9_]+) = (0x[0-9a-fA-F]+|\d+u? << \d+|\d+|XI_[A-Z0-9_]+)\b", text):
        m = re.fullmatch(r"(\d+)u? << (\d+)", v)
        if v.startswith("XI_"):  # another's alias (xi_call's implicit values are read from the enum itself)
            if v in out:
                out[name] = out[v]
        else:
            out[name] = int(m[1]) << int(m[2]) if m else int(v, 0)
    return out


def proto_bits(text):
    return {n: 1 << int(b) for n, b in re.findall(r"#define VKMTL_ICB_([A-Z_]+)\s+\(1u << (\d+)\)", text)}


@unittest.skipUnless(HDR.exists() and PROTO.exists(), "needs the isim tree")
class Numbers(unittest.TestCase):
    def setUp(self):
        self.text = HDR.read_text()

    def test_ops_in_the_block(self):
        v = enum_values(self.text, "XI_OP_")
        ops = [v[n] for n in ("XI_OP_NEW", "XI_OP_ENCODE", "XI_OP_GPU_ID", "XI_OP_PSO_ID", "XI_OP_ARGS")]
        self.assertEqual(ops, list(range(v["XI_OP_FIRST"], v["XI_OP_LAST"] + 1)))
        for o in ops:
            self.assertIn(o, BLOCK)

    def test_compute_commands_in_the_block(self):
        v = enum_values(self.text, "XI_CS_")
        cs = [v["XI_CS_EXECUTE"], v["XI_CS_EXECUTE_INDIRECT"]]
        self.assertEqual(cs, list(range(v["XI_CS_FIRST"], v["XI_CS_LAST"] + 1)))
        ops = enum_values(self.text, "XI_OP_")
        for c in cs:
            self.assertIn(c, BLOCK)
            self.assertNotIn(c, range(ops["XI_OP_FIRST"], ops["XI_OP_LAST"] + 1))
            # MetalSerializer's command types are small (its jump tables end below 0x200)
            self.assertGreater(c, 0xFFFF)

    def test_metalserializer_types(self):
        # MetalSerializer's own commands, as its iOS 27.3 client encoders write them
        v = enum_values(self.text, "XI_APPLE_")
        self.assertEqual(v, {"XI_APPLE_RE_EXECUTE_INDIRECT": 0x14, "XI_APPLE_RE_EXECUTE": 0x15, "XI_APPLE_BLIT_COPY": 0x131,
                             "XI_APPLE_BLIT_OPTIMIZE": 0x138, "XI_APPLE_BLIT_RESET": 0x139})

    def test_bits_are_vkmtl_proto(self):
        p = proto_bits(PROTO.read_text())
        inherit = enum_values(self.text, "XI_INHERIT_")
        flags = enum_values(self.text, "XI_FLAG_")
        self.assertEqual(len(inherit), 8)
        self.assertEqual(len(flags), 4)
        for n, v in inherit.items():
            self.assertEqual(v, p[n.replace("XI_", "")], n)
        for n, v in flags.items():
            self.assertEqual(v, p[n.replace("XI_", "")], n)


@unittest.skipUnless(HDR.exists() and shutil.which("cc"), "needs the isim tree and a host C compiler")
class Helpers(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.dir = tempfile.TemporaryDirectory()
        src = Path(cls.dir.name) / "t.c"
        cls.exe = str(Path(cls.dir.name) / "t")
        src.write_text(DRIVER)
        subprocess.run(["cc", "-std=c11", "-Wall", "-Werror", "-I", str(HDR.parent), "-o", cls.exe, str(src)], check=True)
        v = enum_values(HDR.read_text(), "XI_")
        cls.v = v
        calls = re.search(r"enum xi_call \{(.*?)\};", HDR.read_text(), re.S)[1]
        names = re.findall(r"^\s*(XI_[A-Z_]+)(?: = (\d+))?,", calls, re.M)
        cls.call = {}
        n = 0
        for name, val in names:
            if name == "XI_CALL_LAST":
                continue
            n = int(val) if val else n + 1
            cls.call[name] = n

    @classmethod
    def tearDownClass(cls):
        cls.dir.cleanup()

    def run_c(self, *args, data=b""):
        return subprocess.run([self.exe, *map(str, args)], input=data, check=True, capture_output=True).stdout.decode().split()

    def test_struct_sizes(self):
        out = self.run_c("sizes")
        self.assertEqual(out[:14], ["reply", "24", "new", "56", "ref", "16", "pso", "16", "args", "32", "encode", "16",
                                    "entry", "8"])
        self.assertEqual(out[14:18], ["execute", "24", "execute_indirect", "16"])

    def test_call_sizes(self):
        sizes = [int(x) for x in self.run_c("sizes")[18:]]
        c = self.call
        self.assertEqual(sizes[0], -1)
        self.assertEqual(sizes[-1], -1)  # past XI_CALL_LAST
        self.assertEqual(len(sizes), c["XI_RESET_RANGE"] + 2)
        want = {"XI_RENDER_PIPELINE": 8, "XI_VERTEX_BUFFER": 24, "XI_FRAGMENT_BUFFER": 24, "XI_DRAW": 40,
                "XI_DRAW_INDEXED": 56, "XI_CULL": 8, "XI_WINDING": 8, "XI_FILL": 8, "XI_DEPTH_CLIP": 8,
                "XI_DEPTH_BIAS": 16, "XI_DEPTH_STENCIL": 8, "XI_COMPUTE_PIPELINE": 8, "XI_KERNEL_BUFFER": 24,
                "XI_TG_MEMORY": 16, "XI_STAGE_IN": 48, "XI_DISPATCH_THREADGROUPS": 48, "XI_DISPATCH_THREADS": 48,
                "XI_BARRIER": 0, "XI_CLEAR_BARRIER": 0, "XI_RESET": 0, "XI_REFUSE": 4, "XI_RESET_RANGE": 16}
        self.assertEqual(set(want), set(c))
        for name, size in want.items():
            self.assertEqual(sizes[c[name]], size, name)
            self.assertEqual(size % 4, 0, name)  # entries keep 4-byte alignment

    def entry(self, index, call, payload):
        payload += b"\0" * (-len(payload) % 4)
        return struct.pack("<IHH", index, self.call[call], len(payload)) + payload

    def refuse(self, index, why):
        return self.entry(index, "XI_REFUSE", struct.pack("<I", len(why)) + why)

    def ok(self, data, count):
        return self.run_c("entries", count, data=data) == ["1"]

    def test_entries(self):
        draw = self.entry(0, "XI_DRAW", struct.pack("<5Q", 3, 0, 3, 1, 0))
        pipe = self.entry(0, "XI_RENDER_PIPELINE", struct.pack("<II", 7, 0))
        bar = self.entry(1, "XI_BARRIER", b"")
        ref = self.refuse(2, b"drawPatches: in an indirect command buffer is not implemented")
        batch = pipe + draw + bar + ref
        self.assertTrue(self.ok(batch, 4))
        self.assertTrue(self.ok(b"", 0))
        self.assertFalse(self.ok(batch, 3))                 # an entry nobody counted
        self.assertFalse(self.ok(batch, 5))                 # one counted that is not there
        self.assertFalse(self.ok(batch[:-4], 4))            # cut short
        self.assertFalse(self.ok(batch + b"\0" * 4, 4))     # bytes after the last
        self.assertFalse(self.ok(self.entry(0, "XI_DRAW", struct.pack("<4Q", 3, 0, 3, 1)), 1))  # payload too small
        self.assertFalse(self.ok(self.entry(0, "XI_CULL", struct.pack("<4I", 0, 0, 0, 0)), 1))  # payload too big
        bad = struct.pack("<IHH", 0, self.call["XI_RESET_RANGE"] + 1, 0)
        self.assertFalse(self.ok(bad, 1))                   # an unknown call
        self.assertFalse(self.ok(struct.pack("<IHH", 0, 0, 0), 1))
        # a refusal's text within its payload, the payload a multiple of 4
        self.assertTrue(self.ok(self.refuse(0, b""), 1))
        self.assertTrue(self.ok(self.refuse(0, b"abc"), 1))
        long_ = struct.pack("<IHH", 0, self.call["XI_REFUSE"], 8) + struct.pack("<I", 5) + b"abcd"
        self.assertFalse(self.ok(long_, 1))
        odd = struct.pack("<IHH", 0, self.call["XI_REFUSE"], 6) + struct.pack("<I", 2) + b"ab"
        self.assertFalse(self.ok(odd + b"\0\0", 1))

    @staticmethod
    def cmd(t, payload):
        payload += b"\0" * (-len(payload) % 4)
        return struct.pack("<II", t, 8 + len(payload)) + payload

    def find(self, data, off, kind):
        return int(self.run_c("find", off, kind, data=data)[0])

    def test_find(self):
        v = self.v
        a = self.cmd(0x3, b"\1" * 12)  # MetalSerializer's commands, which its decoders take
        b = self.cmd(0x5, b"")
        ex = self.cmd(v["XI_CS_EXECUTE"], struct.pack("<IIQQ", 4, 0, 0, 2))
        exi = self.cmd(v["XI_CS_EXECUTE_INDIRECT"], struct.pack("<IIQ", 4, 9, 16))
        seg = a + ex + b + exi
        self.assertEqual(self.find(seg, 0, "cs"), len(a))
        self.assertEqual(self.find(seg, len(a) + len(ex), "cs"), len(a) + len(ex) + len(b))
        self.assertEqual(self.find(seg, len(seg), "cs"), len(seg))
        self.assertEqual(self.find(a + b, 0, "cs"), len(a + b))
        self.assertEqual(self.find(seg, 0, "blit"), len(seg))
        blit = a + self.cmd(v["XI_APPLE_BLIT_RESET"], struct.pack("<IQQ", 4, 0, 8))
        self.assertEqual(self.find(blit, 0, "blit"), len(a))
        self.assertEqual(self.find(self.cmd(v["XI_APPLE_BLIT_COPY"], b"\0" * 32), 0, "blit"), 0)
        # a size that does not hold together ends the search: the decoder sees the rest as it is
        self.assertEqual(self.find(struct.pack("<II", 3, 4) + ex, 0, "cs"), 8 + len(ex))
        self.assertEqual(self.find(struct.pack("<II", 3, 64) + ex, 0, "cs"), 8 + len(ex))
        self.assertEqual(self.find(ex[:-4], 0, "cs"), len(ex) - 4)

    def read(self, t, payload):
        out = self.run_c("read", t, data=payload)
        return [int(x) for x in out]

    def test_read_commands(self):
        v = self.v
        big = 0x1122334455667788
        # MetalSerializer's, packed: u64 fields at 4-byte offsets
        self.assertEqual(self.read(v["XI_APPLE_RE_EXECUTE"], struct.pack("<IQQ", 7, 2, 5)), [1, 7, 0, 2, 5, 0])
        self.assertEqual(self.read(v["XI_APPLE_RE_EXECUTE_INDIRECT"], struct.pack("<IIQ", 7, 9, big)), [1, 7, 9, big, 0, 0])
        self.assertEqual(self.read(v["XI_APPLE_BLIT_RESET"], struct.pack("<IQQ", 7, 1, 3)), [1, 7, 0, 1, 3, 0])
        self.assertEqual(self.read(v["XI_APPLE_BLIT_OPTIMIZE"], struct.pack("<IQQ", 7, 1, 3)), [1, 7, 0, 1, 3, 0])
        self.assertEqual(self.read(v["XI_APPLE_BLIT_COPY"], struct.pack("<IIQQQ", 7, 8, 1, 3, 4)), [1, 7, 8, 1, 3, 4])
        # ours, aligned
        self.assertEqual(self.read(v["XI_CS_EXECUTE"], struct.pack("<IIQQ", 7, 0, 2, 5)), [1, 7, 0, 2, 5, 0])
        self.assertEqual(self.read(v["XI_CS_EXECUTE_INDIRECT"], struct.pack("<IIQ", 7, 9, 16)), [1, 7, 9, 16, 0, 0])
        # short payloads are not read
        for t, n in ((v["XI_APPLE_RE_EXECUTE"], 20), (v["XI_APPLE_RE_EXECUTE_INDIRECT"], 16), (v["XI_APPLE_BLIT_COPY"], 32),
                     (v["XI_APPLE_BLIT_RESET"], 20), (v["XI_CS_EXECUTE"], 24), (v["XI_CS_EXECUTE_INDIRECT"], 16)):
            self.assertEqual(self.read(t, b"\1" * (n - 1))[0], 0, hex(t))
            self.assertEqual(self.read(t, b"\0" * n)[0], 1, hex(t))
        self.assertEqual(self.read(0x16, b"\0" * 32)[0], 0)

    def first(self, count, location, length, *refused):
        return int(self.run_c("refused", count, location, length, *refused)[0])

    def test_first_refused(self):
        self.assertEqual(self.first(8, 0, 8), -1)               # none refused
        self.assertEqual(self.first(8, 0, 8, 5), 5)
        self.assertEqual(self.first(8, 0, 5, 5), -1)            # past the range
        self.assertEqual(self.first(8, 5, 1, 5), 5)
        self.assertEqual(self.first(8, 2, 100, 7, 3), 3)        # a range past the buffer: up to its end
        self.assertEqual(self.first(8, 8, 1, 7), -1)            # a range past it: mtlvk's to refuse
        self.assertEqual(self.first(8, 0, 0, 0), -1)


if __name__ == "__main__":
    unittest.main()
