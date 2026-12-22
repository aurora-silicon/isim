import unittest

import batch
from test_compute import MODULE, mtlb


class StageAirTests(unittest.TestCase):
    """Render stage libraries: the simulator's one-entry wire format, and a macOS application's whole library."""

    def test_one_entry_library(self):
        library = mtlb([("vs", 0, MODULE + b"vertex")])
        self.assertEqual(batch.function_count(library), 1)
        self.assertEqual(batch.stage_air(library, "vertex", "vs"), MODULE + b"vertex")

    def test_one_entry_rules_unchanged(self):
        with self.assertRaisesRegex(ValueError, "invalid vertex library for vs"):
            batch.stage_air(mtlb([("other", 0, MODULE + b"vertex")]), "vertex", "vs")

    def test_application_library(self):
        vs, fs = MODULE + b"vertex air.render_target_array_index", MODULE + b"fragment"
        library = mtlb([("k", 2, MODULE + b"kernel"), ("vs", 0, vs), ("fs", 1, fs), ("fs2", 1, MODULE + b"other")])
        self.assertEqual(batch.function_count(library), 4)
        self.assertEqual(batch.stage_air(library, "vertex", "vs"), vs)
        self.assertEqual(batch.stage_air(library, "fragment", "fs"), fs)
        with self.assertRaisesRegex(ValueError, "no vertex function fs in its library"):
            batch.stage_air(library, "vertex", "fs")
        with self.assertRaisesRegex(ValueError, "no fragment function missing in its library"):
            batch.stage_air(library, "fragment", "missing")

    def test_not_a_library(self):
        self.assertEqual(batch.function_count(b"BC\xc0\xde"), 0)
        self.assertEqual(batch.function_count(b"MTLB"), 0)


if __name__ == "__main__":
    unittest.main()
