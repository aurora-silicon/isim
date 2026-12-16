"""Exercise native-only preflight without a Metal installation."""
import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

import batch
from relocate import pixel_protocol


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

    def test_loader_and_fragment_release_disjoint_classes(self):
        ops = [("pixwait", 512), ("pixwait", 7), ("pixrel", 2),
               ("pixrel", 1), ("pixwait", 8), ("pixrel", 524)]
        pixel_protocol(ops, 0x2f0)
        pixel_protocol([("pixwait", 512), ("pixwait", 48), ("pixrel", 560)], 0x2cf)
        for broken in [ops[1:], ops[:-1], ops[:2] + ops[3:], ops + ops[-1:]]:
            with self.subTest(ops=broken), self.assertRaises(ValueError):
                pixel_protocol(broken, 0x2f0)
        with self.assertRaises(ValueError):
            pixel_protocol(ops, 0x2f3)

    def test_rg_color_mask(self):
        def colors(fmt, mask):
            fields = [fmt, "false", "One", "Zero", "Add", "One", "Zero", "Add", mask]
            state = ", ".join(f"{k}: {v}" for k, v in zip(batch.COLOR_FIELDS, fields))
            return batch.colors("Some(ColorAttachmentDescriptor { " + state + " })" +
                                ", None" * 7, ["0:" + fmt])
        mask = "MTLColorWriteMaskRed | MTLColorWriteMaskGreen"
        wire = {"color_attachments": colors("RG16Float", mask)}
        compiler = batch.compiler_pipeline(wire)
        self.assertEqual(wire["color_attachments"][0]["write_mask"], "RG")
        self.assertEqual(compiler["color_attachments"][0]["write_mask"], "All")
        with self.assertRaises(ValueError):
            colors("RGBA16Float", mask)
        with self.assertRaises(ValueError):
            colors("RG16Float", mask.replace("Green", "Blue"))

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
