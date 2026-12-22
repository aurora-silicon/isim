"""Indirect command buffer wire encoding: the numbers in host/metalhostd/vkmtl_proto.h (the shim),
linux/mtlvk/src/proto.rs and conn/icb.rs (mtlvk) and suite/wire.py (the suite) agree, and the suite's records
have the layouts the headers document. No GPU, no Apple toolchain."""
from pathlib import Path
import re
from struct import calcsize, unpack_from
import sys
import unittest

NATIVE = Path(__file__).resolve().parent
ROOT = NATIVE.parents[2]
SUITE = NATIVE / "suite"
if str(SUITE) not in sys.path:
    sys.path.append(str(SUITE))

import wire  # noqa: E402

HEADER = ROOT / "host/metalhostd/vkmtl_proto.h"
PROTO = ROOT / "linux/mtlvk/src/proto.rs"
ICB = ROOT / "linux/mtlvk/src/conn/icb.rs"


def rust_consts(path):
    out = {}
    for name, value in re.findall(r"const ([A-Z0-9_]+): u32 = ([^;]+);", path.read_text()):
        value = value.strip()
        m = re.fullmatch(r"1 << (\d+)", value)
        if m:
            out[name] = 1 << int(m[1])
        elif re.fullmatch(r"\d+", value):
            out[name] = int(value)
    return out


def header_consts(path):
    text = path.read_text()
    out = {name: int(v) for name, v in re.findall(r"\bVKMTL_([A-Z0-9_]+) = (\d+),", text)}
    for name, v in re.findall(r"#define VKMTL_([A-Z0-9_]+)\s+\(1u << (\d+)\)", text):
        out[name] = 1 << int(v)
    for name, v in re.findall(r"#define VKMTL_([A-Z0-9_]+)\s+(\d+)u", text):
        out[name] = int(v)
    return out


@unittest.skipUnless(HEADER.exists() and PROTO.exists() and ICB.exists(), "needs the isim tree")
class Numbers(unittest.TestCase):
    OPS = ("ICB_NEW", "ICB_ENCODE", "ICB_RESET", "C_CS_EXECUTE_ICB", "C_CS_EXECUTE_ICB_INDIRECT",
           "C_ICB_CLEAR_BARRIER", "C_RE_EXECUTE_ICB", "C_RE_EXECUTE_ICB_INDIRECT", "C_ICB_RESET_CMD",
           "C_ICB_REFUSE", "C_ICB_BLIT_RESET", "C_ICB_BLIT_COPY", "C_CS_STAGE_IN_REGION", "ICB_GPU", "PSO_RID")

    def setUp(self):
        self.h, self.p, self.i = header_consts(HEADER), rust_consts(PROTO), rust_consts(ICB)

    def test_ops_agree(self):
        for name in self.OPS:
            with self.subTest(name):
                self.assertEqual(self.h[name], self.p[name])
                self.assertEqual(self.p[name], getattr(wire, name))

    def test_numbers_are_the_lanes(self):
        # requests 23-25, compute commands 24-26, render/blit commands 54-59, HELLO feature bit 2
        self.assertEqual([self.p[n] for n in ("ICB_NEW", "ICB_ENCODE", "ICB_RESET")], [23, 24, 25])
        # GPU encoding's resource IDs (conn/icbgpu.rs): the requests after them
        self.assertEqual([self.p[n] for n in ("ICB_GPU", "PSO_RID")], [26, 27])
        self.assertEqual([self.p[n] for n in ("C_CS_EXECUTE_ICB", "C_CS_EXECUTE_ICB_INDIRECT", "C_ICB_CLEAR_BARRIER")],
                         [24, 25, 26])
        self.assertEqual([self.p[n] for n in self.OPS[6:12]], list(range(54, 60)))
        self.assertEqual(self.h["FEATURE_ICB"], self.p["FEATURE_ICB"])
        self.assertEqual(self.p["FEATURE_ICB"], 2)
        self.assertFalse(self.p["FEATURE_ICB"] & self.p["FEATURE_TOUCH"])

    def test_execute_ops_follow_the_encoder_ranges(self):
        # the generic range checks (C_CS_LAST / C_RE_LAST) must not swallow the ICB commands
        text = PROTO.read_text()
        cs_last = self.p[re.search(r"const C_CS_LAST: u32 = ([A-Z_]+);", text)[1]]
        re_last = self.p[re.search(r"const C_RE_LAST: u32 = ([A-Z_]+);", text)[1]]
        self.assertLess(cs_last, self.p["C_CS_EXECUTE_ICB"])
        self.assertLess(re_last, self.p["C_RE_EXECUTE_ICB"])

    def test_bits_agree(self):
        for name in ("PIPELINE", "BUFFERS", "DEPTH_STENCIL", "DEPTH_BIAS", "CULL", "DEPTH_CLIP", "WINDING", "FILL"):
            with self.subTest(name):
                self.assertEqual(self.h[f"ICB_INHERIT_{name}"], self.i[f"INHERIT_{name}"])
                self.assertEqual(self.i[f"INHERIT_{name}"], getattr(wire, f"INHERIT_{name}"))
        for name in ("RAY_TRACING", "DYNAMIC_STRIDE", "COLOR_MAP", "MESH_BINDS"):
            self.assertEqual(self.h[f"ICB_FLAG_{name}"], self.i[f"FLAG_{name}"])
        # MTLIndirectCommandType raw values
        for rust, py in (("T_DRAW", "ICB_DRAW"), ("T_DRAW_INDEXED", "ICB_DRAW_INDEXED"),
                         ("T_DRAW_PATCHES", "ICB_DRAW_PATCHES"), ("T_DRAW_INDEXED_PATCHES", "ICB_DRAW_INDEXED_PATCHES"),
                         ("T_DISPATCH", "ICB_DISPATCH"), ("T_DISPATCH_THREADS", "ICB_DISPATCH_THREADS"),
                         ("T_MESH_THREADGROUPS", "ICB_MESH_THREADGROUPS"), ("T_MESH_THREADS", "ICB_MESH_THREADS")):
            self.assertEqual(self.i[rust], getattr(wire, py))

    def test_descriptor_struct(self):
        text = HEADER.read_text()
        end = text.index("} vkmtl_icbdesc;")
        body = text[text.rindex("typedef struct {", 0, end):end]
        fields = re.findall(r"(uint32_t|uint64_t) ([^;]+);", body)
        fmt = "<" + "".join(("I" if t == "uint32_t" else "Q") * len(names.split(",")) for t, names in fields)
        self.assertEqual(fmt, "<IIIIIIIIQ")
        self.assertEqual(len(wire.icb_desc(wire.ICB_DRAW, 4)), calcsize(fmt))


class Records(unittest.TestCase):
    def test_descriptor_fields(self):
        d = wire.icb_desc(wire.ICB_DISPATCH_THREADS, 3, inherit=0, max_kernel=2, max_tgmem=1, options=0x20)
        self.assertEqual(unpack_from("<8IQ", d), (wire.ICB_DISPATCH_THREADS, 0, 0, 0, 2, 1, 3, 0, 0x20))
        # Metal's newer render-state inherit properties default to YES
        self.assertEqual(unpack_from("<I", wire.icb_desc(wire.ICB_DRAW, 1), 4)[0], 0xfc)

    def test_encode_batch(self):
        e0 = wire.icb_entry(0x101, 2, wire.draw(wire.TRIANGLE, 6, 6, 2, 1))
        e1 = wire.icb_entry(0x101, 3, wire.icb_reset_cmd())
        batch = wire.icb_encode([e0, e1])
        self.assertEqual(unpack_from("<II", batch), (2, 0))
        icb, index, kind, n = unpack_from("<QIII", batch, 8)
        self.assertEqual((icb, index, kind), (0x101, 2, wire.C_RE_DRAW))
        self.assertEqual(batch[28:28 + n], wire.draw(wire.TRIANGLE, 6, 6, 2, 1)[8:])
        self.assertEqual(unpack_from("<QIII", batch, 28 + n), (0x101, 3, wire.C_ICB_RESET_CMD, 0))
        self.assertEqual(len(batch), 28 + n + 20)

    def test_barrier_records(self):
        # setBarrier is C_CS_BARRIER with an empty body inside ICB_ENCODE (a scope only on an encoder)
        self.assertEqual(wire.icb_set_barrier(), wire.cmd(wire.C_CS_BARRIER))
        self.assertEqual(wire.icb_clear_barrier(), wire.cmd(wire.C_ICB_CLEAR_BARRIER))

    def test_execute_and_blit_records(self):
        self.assertEqual(unpack_from("<II3Q", wire.execute_icb(7, 1, 2)), (wire.C_RE_EXECUTE_ICB, 24, 7, 1, 2))
        self.assertEqual(unpack_from("<II3Q", wire.cs_execute_icb(7, 0, 3)), (wire.C_CS_EXECUTE_ICB, 24, 7, 0, 3))
        self.assertEqual(unpack_from("<II3Q", wire.icb_blit_reset(7, 2, 1)), (wire.C_ICB_BLIT_RESET, 24, 7, 2, 1))
        self.assertEqual(unpack_from("<II5Q", wire.icb_blit_copy(7, 0, 3, 8, 1)),
                         (wire.C_ICB_BLIT_COPY, 40, 7, 0, 3, 8, 1))


if __name__ == "__main__":
    unittest.main()
