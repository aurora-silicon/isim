"""The cases of boxes behind instances: each wrong table lookup, a lost mask and a lost geometry must fail one."""
from pathlib import Path
import sys
import unittest
from unittest.mock import patch

sys.path[:0] = [str(Path(__file__).resolve().parent / "suite")]
import case  # noqa: E402
from cases import rt_box_instances as R, rt_box_refused  # noqa: E402


def lost(index=None, masks=None):
    """The names of the cases whose expected hits a broken launch does not give."""
    names = []
    for make in R.CASES:
        structures, instances, functions, rows = make.scene
        if functions == [None]:
            continue
        right = R.model(structures, instances, functions, rows)
        wrong = R.model(structures, instances, functions, masks or rows, **({"index": index} if index else {}))
        if right != wrong:
            names.append(make.__name__)
    return names


def clearance(structures, instances):
    """The least distance, in an instance's space, between a ray and the line of a box side or a triangle edge."""
    least = float("inf")
    for inst in instances:
        s, (a, b, _), (c, d, _) = structures[inst.structure], *inst.basis[:2]
        for x, y in ((x - inst.move[0], y - inst.move[1]) for y in range(R.N) for x in range(R.N)):
            u, v = (d * x - c * y) / (a * d - b * c), (a * y - b * x) / (a * d - b * c)
            sides = [side for _, rows in s.geometries for box in rows
                     for side in (u - box[0], u - box[3], v - box[1], v - box[4])]
            if s.triangle is not None:
                sides += [u + 1, v + 1, (u + v - 19) / 2 ** 0.5]
            least = min(least, *map(abs, sides))
    return least


class BoxInstanceTests(unittest.TestCase):
    def test_no_ray_is_near_an_edge(self):
        for make in R.CASES + rt_box_refused.CASES:
            with self.subTest(make.__name__):
                self.assertGreaterEqual(clearance(*make.scene[:2]), 0.25)
        edge = R.Structure(triangle=2.0)
        self.assertEqual(clearance([edge], [R.Instance(0, (4, -1, 0))]), 0)
        # The functions of the turned case draw discs: no ray is near a rim either.
        for y in range(R.N):
            for x in range(R.N):
                for cx, cy, _, square in R.DISCS:
                    self.assertGreater(abs((y - 3.5 - cx) ** 2 + ((3.5 - x) / 2 - cy) ** 2 - square), 0.1)

    def test_the_cases_build(self):
        with patch.object(case, "compile_metal", return_value=b"MTLB-fake"):
            self.assertEqual(len({make().name for make in R.CASES}), len(R.CASES))

    def test_every_wrong_lookup_fails_a_case(self):
        self.assertEqual(lost(), [])
        for what, index, want in (
                ("no instance offset", lambda i, g, geometry: g, "instance_offsets"),
                ("no geometry offset", lambda i, g, geometry: i, "geometry_offsets"),
                ("the geometry id for its offset", lambda i, g, geometry: i + geometry, "geometry_offsets"),
                ("only the first function", lambda i, g, geometry: 0, "many"),
                ("the instance offset twice", lambda i, g, geometry: 2 * i + g, "nearest"),
                ("no offset kept by a refit", lambda i, g, geometry: i, "refit")):
            with self.subTest(what):
                self.assertIn(want, lost(index))
        self.assertEqual(lost(masks=(0xFF,) * R.N), ["masks_users", "triangles"])


if __name__ == "__main__":
    unittest.main()
