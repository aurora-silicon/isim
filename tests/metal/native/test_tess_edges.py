"""suite/tess_edges.py against the D3D11 reference tessellator (Mesa gallium/auxiliary/tessellator, values
printed by its p_tessellate for a quad's v = 0 edge)."""
from fractions import Fraction as Fr
from pathlib import Path
import sys
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parent / "suite"))
import tess_edges  # noqa: E402


def q(*v):
    return [Fr(x, 65536) for x in v]


class TessEdges(unittest.TestCase):
    def test_reference_points(self):
        cases = {
            (1.5, "Integer"): q(0, 32768, 65536),
            (2.5, "Integer"): q(0, 21845, 43691, 65536),
            (3.25, "Integer"): q(0, 16384, 32768, 49152, 65536),
            (4.75, "Integer"): q(0, 13107, 26214, 39322, 52429, 65536),
            (1.5, "FractionalOdd"): q(0, 5461, 60075, 65536),
            (2.5, "FractionalOdd"): q(0, 16384, 49152, 65536),
            (3.25, "FractionalOdd"): q(0, 20753, 22391, 43145, 44783, 65536),
            (4.75, "FractionalOdd"): q(0, 14199, 25668, 39868, 51337, 65536),
            (1.5, "FractionalEven"): q(0, 32768, 65536),
            (2.5, "FractionalEven"): q(0, 28672, 32768, 36864, 65536),
            (3.25, "FractionalEven"): q(0, 22528, 32768, 43008, 65536),
            (4.75, "FractionalEven"): q(0, 14336, 18432, 32768, 47104, 51200, 65536),
        }
        for (f, part), want in cases.items():
            with self.subTest(f=f, partition=part):
                self.assertEqual(tess_edges.edge_points(Fr(f), part), want)

    def test_metal_state(self):
        self.assertEqual(tess_edges.edge_factor(3, "Pow2"), (4, False))
        self.assertEqual(tess_edges.edge_factor(1, "Pow2"), (1, True))
        self.assertEqual(tess_edges.edge_factor(5, "Pow2", max_factor=16), (8, False))
        self.assertEqual(tess_edges.edge_factor(3, "Integer", scale=2), (6, False))
        self.assertEqual(tess_edges.edge_factor(8, "Integer", max_factor=4), (4, False))
        self.assertEqual(tess_edges.edge_factor(Fr(5, 2), "Integer"), (3, True))
        self.assertEqual(tess_edges.edge_factor(Fr(3, 2), "FractionalEven"), (2, False))
        self.assertEqual(tess_edges.edge_factor(64, "FractionalOdd"), (63, True))
        self.assertEqual(tess_edges.edge_factor(20, "FractionalOdd", max_factor=16), (15, True))
        self.assertEqual(tess_edges.edge_factor(Fr(29, 2), "FractionalOdd", max_factor=16), (Fr(29, 2), True))
        self.assertEqual(len(tess_edges.edge_points(64, "Integer")), 65)
        self.assertEqual(tess_edges.edge_points(4, "Integer"), [Fr(k, 4) for k in range(5)])

    def test_symmetric(self):
        for part in ("Integer", "FractionalOdd", "FractionalEven"):
            for k in range(4, 257):
                ps = tess_edges.edge_points(Fr(k, 4), part)
                self.assertEqual(ps, sorted(1 - p for p in ps), (part, k))

    def test_refuses(self):
        with self.assertRaises(ValueError):
            tess_edges.edge_points(Fr(1, 3) + 2, "FractionalOdd")
        with self.assertRaises(ValueError):
            tess_edges.edge_factor(2, "Square")


if __name__ == "__main__":
    unittest.main()
