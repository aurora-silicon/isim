"""agx3_patch.grid_patch on synthetic mesh programs (no Apple output): the payload-address reads
become uniform copies of the same size and width, the mesh payload-entry barrier becomes NOPs."""
import os
from pathlib import Path
import unittest

MESA = Path(os.environ.get("ISIM_MESA", Path(__file__).resolve().parents[4] / "mesa"))
TABLES = MESA / "src/aurora/compiler/agx3_compose"


def fields(**kv):
    f = [0] * 160  # agx3_table.NUM_FIELDS
    for k, v in kv.items():
        f[int(k[1:])] = v
    return f


@unittest.skipUnless((TABLES / "agx3b_tables.txt").exists(), "needs the mesa tree (ISIM_MESA)")
class GridPatch(unittest.TestCase):
    def setUp(self):
        from relocate import isa
        from test_agx3walk import use_library
        if not use_library():
            self.skipTest("no libagx3walk.so and no C compiler")
        self.decoder, self.walker = isa(MESA, "agx3b")

    def encode(self, name, ep, values):
        from agx3_patch import _form
        form = _form(self.decoder, name, ep)
        data = self.decoder.C.compose(form, values)
        self.assertTrue(data, name)
        return data

    def program(self, reads=1):
        # As Apple's g15s mesh main: rld lo (32-bit, r0), rld hi (16-bit, half 2), the
        # payload-entry barrier, then end.
        lo = self.encode("rld", 0, fields(f9=2, f10=2, f12=1, f21=62, f23=7, f24=2, f38=1))
        hi = self.encode("rld", 0, fields(f2=2, f9=2, f10=1, f12=1, f21=63, f23=7, f24=1, f38=1))
        barrier = self.encode("barrier", 0, fields(f24=1, f30=3, f40=1))
        end = self.encode("end", 0, fields())
        return (lo + hi) * reads + barrier + end, len(lo), len(hi), len(barrier)

    def test_reads_become_uniform_copies(self):
        from agx3_patch import NOP, grid_patch
        from relocate import instructions
        text, lo, hi, barrier = self.program()
        out = grid_patch("g15s", text, 0, 16, MESA)
        self.assertEqual(len(out), len(text))
        ops = list(instructions(out, self.decoder, self.walker))
        copies = [(pc, f) for pc, _, name, _, f in ops if name == "copy"]
        self.assertEqual([pc for pc, _ in copies], [0, lo])
        (_, a), (_, b) = copies
        self.assertEqual((a[2], a[10], a[17], a[23], a[24]), (0, 2, 16, 3, 2))
        self.assertEqual((b[2], b[10], b[17], b[23], b[24]), (2, 1, 18, 3, 1))
        self.assertEqual(out[lo + hi:lo + hi + barrier], NOP * (barrier // 2))
        self.assertFalse([name for *_, name, _, _ in ops if name in ("rld", "barrier")])

    def test_refuses(self):
        from agx3_patch import grid_patch
        text, *_ = self.program(reads=2)
        with self.assertRaisesRegex(ValueError, "more than once"):
            grid_patch("g15s", text, 0, 16, MESA)
        text, *_ = self.program()
        with self.assertRaisesRegex(ValueError, "uniform"):
            grid_patch("g15s", text, 0, 18, MESA)


if __name__ == "__main__":
    unittest.main()
