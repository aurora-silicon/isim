import unittest

from audit import audit


class AuditTests(unittest.TestCase):
    def test_commands(self):
        header = [
            "mtlvk: native AGX only, translation disabled",
            "mtlvk startup: lowered 0 (0 ms in the translator), from the cache dir: 0 lowerings, 0 render records",
            "mtlvk: direct AGX test/test",
            "mtlvk: render pipeline 0xb test/test: colors [0:BGRA8Unorm]",
            "mtlvk: direct AGX SiriBlur local [16, 16, 1]",
        ]
        submit = "mtlvk: native submitting 0xc draws 2 dispatches 1 conn "
        complete = submit.replace("submitting", "completed")
        records = [submit + "0", submit + "1", complete + "1", complete + "0"]
        self.assertEqual(audit(header + records),
                         dict(render_pipelines=1, compute_pipelines=1, draws=4, dispatches=2, completed=2))
        current = header[:-1] + ["mtlvk: direct AGX kernel SiriBlur"]
        self.assertEqual(audit(current + records), audit(header + records))
        for bad in ("mtlvk: direct AGX kernel ", "mtlvk: direct AGX kernel",
                    "mtlvk: NATIVE REFUSAL: native AGX requires every draw, skipping plane"):
            with self.subTest(line=bad), self.assertRaises(ValueError):
                audit(current + records + [bad])
        for broken in [header[1:] + records, header[:2] + header[3:] + records,
                       header + records[:-1], header + records + [complete + "0"],
                       header + [submit + "0", complete.replace("draws 2", "draws 1") + "0"],
                       header + records + ["mtlvk: draw skipped"], header + records + ["mtlvk: native draw refused"],
                       header + records + ["mtlvk startup: lowered 1"]]:
            with self.subTest(log=broken), self.assertRaises(ValueError):
                audit(broken)
