"""Residency-set cases (suite/cases/modern_residency.py): their command buffers carry exactly what libsimshim
(host/simshim/compat/simshim_residency.c) makes metalhostd send. No Metal toolchain needed: libraries are stubbed."""
from pathlib import Path
from struct import unpack_from
import sys
import unittest
from unittest import mock

SUITE = Path(__file__).resolve().parent / "suite"
if str(SUITE) not in sys.path:
    sys.path.append(str(SUITE))

import case  # noqa: E402
import precheck  # noqa: E402
import wire  # noqa: E402


def commands(c):
    """The command kinds of each CB_COMMIT of case `c`, in order."""
    out = []
    for _, op, body in precheck.records(c.encode()):
        if op != wire.CB_COMMIT:
            continue
        count = unpack_from("<I", body, 16)[0]
        off, kinds = 24, []
        for _ in range(count):
            kind, size = unpack_from("<II", body, off)
            kinds.append(kind)
            off += 8 + size
        assert off == len(body)
        out.append(kinds)
    return out


class Residency(unittest.TestCase):
    def setUp(self):
        stub = mock.patch.object(case, "compile_metal", lambda source, extra=(): b"MTLB stub")
        stub.start()
        self.addCleanup(stub.stop)
        from cases import modern_residency
        self.m = modern_residency

    def test_touch_record_matches_mtlvk(self):
        # conn.rs C_TOUCH: u32 count, u32 pad, count x u64
        rec = wire.touch(5, 7)
        self.assertEqual(unpack_from("<II", rec), (wire.C_TOUCH, 24))
        self.assertEqual(unpack_from("<IIQQ", rec, 8), (2, 0, 5, 7))

    def test_command_buffer_set_is_a_trailing_use_encoder(self):
        W = wire
        self.assertEqual(commands(self.m.command_buffer_set()),
                         [[W.C_CS_BEGIN, W.C_CS_PIPELINE, W.C_CS_BUFFER, W.C_CS_DISPATCH, W.C_CS_END,
                           W.C_CS_BEGIN, W.C_CS_USE, W.C_CS_USE, W.C_CS_END]])

    def test_encoder_set_uses_before_the_dispatch(self):
        W = wire
        self.assertEqual(commands(self.m.encoder_set()),
                         [[W.C_CS_BEGIN, W.C_CS_USE, W.C_CS_USE, W.C_CS_PIPELINE, W.C_CS_BUFFER, W.C_CS_DISPATCH,
                           W.C_CS_END]])

    def test_heap_set_ends_with_touch(self):
        kinds = commands(self.m.heap_set())[0]
        self.assertEqual(kinds[-3:], [wire.C_CS_BEGIN, wire.C_CS_END, wire.C_TOUCH])

    def test_render_set_declares_after_the_pass(self):
        kinds = commands(self.m.render_set())[0]
        self.assertEqual(kinds[0], wire.C_RENDER_PASS)
        self.assertEqual(kinds[-4:], [wire.C_RE_END, wire.C_CS_BEGIN, wire.C_CS_USE, wire.C_CS_END])

    def test_every_case_has_exact_checks_and_no_requires(self):
        for f in self.m.MODERN_CASES:
            c = f()
            self.assertTrue(c.checks, c.name)
            self.assertEqual(c.requires_, [], c.name)
            self.assertTrue(c.name.startswith("modern_residency_"), c.name)


if __name__ == "__main__":
    unittest.main()
