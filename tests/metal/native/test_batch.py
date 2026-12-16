"""Exercise native-only preflight without a Metal installation."""
import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

import batch


class NativeBatch(unittest.TestCase):
    def test_preflight_requires_all_pipelines(self):
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            for ident in ("b", "12"):
                (root / (ident + ".txt")).touch()

            def make(path, chip, out, row):
                row.update(linked=True, compiled=True, stages={})
                return "vfx" if path.stem == "b" else None

            out = root / "compiled"
            with patch.object(batch, "compile_one", make), patch.object(batch, "export_pair") as export, \
                    patch.object(sys, "argv", ["batch", "g15s", str(root), str(out), "--runtime"]):
                self.assertEqual(batch.main(), 1)
                export.assert_called_once()
            report = json.loads((out / "report.json").read_text())
            self.assertEqual(report["compiled"], 2)
            self.assertEqual(report["exported"], 1)
            self.assertEqual(report["unavailable"], ["12"])

    def test_helper_kept_between_entries(self):
        image = b"constant" + b"outlined" + b"main"
        with patch.object(batch, "section", side_effect=[(b"obj",), (image,)]):
            self.assertEqual(batch.stage_image(b"", "g15s", "fragment", {"main_offset_bytes": 16},
                                               b"constant", b"main"), image)
        with patch.object(batch, "section", side_effect=[(b"obj",), (image,)]):
            with self.assertRaises(ValueError):
                batch.stage_image(b"", "g15s", "fragment", {"main_offset_bytes": 8}, b"constant", b"main")

    def test_refuse_compute_specialization(self):
        with tempfile.TemporaryDirectory() as d:
            path = Path(d) / "7b.txt"
            header = "compute 0 multiple false stage_input None constants "
            path.write_text(header + batch.EMPTY_CONSTANTS + "\ncompute: kernel\n")
            self.assertEqual(batch.descriptor(path), ("compute", {"compute_function": "kernel"}))
            path.write_text(header + "specialized\ncompute: kernel\n")
            with self.assertRaises(ValueError):
                batch.descriptor(path)


if __name__ == "__main__":
    unittest.main()
