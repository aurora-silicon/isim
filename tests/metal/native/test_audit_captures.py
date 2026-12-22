"""A name match is insufficient proof of native shader reuse."""
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from audit import audit


class Captures(unittest.TestCase):
    def test_reuse(self):
        with TemporaryDirectory() as d:
            root = Path(d)
            for key in ("1", "2"):
                (root / (key + ".txt")).write_text("vert: a\nfrag: b\n")
                (root / (key + ".state")).write_bytes(b"state")
                (root / (key + "-vert.metallib")).write_bytes(b"MTLBv")
                (root / (key + "-frag.metallib")).write_bytes(b"MTLBf")
            (root / "3.txt").write_text("compute: c\n")
            (root / "3.state").write_bytes(b"state")
            (root / "3-compute.metallib").write_bytes(b"MTLBc")
            lines = [
                "mtlvk: native AGX only, translation disabled",
                "mtlvk: capture render 0x1: /var/tmp/boot-20261217T012345Z/out/native/capture/boot0/"
                "1-vert.metallib: File exists (os error 17)",
                "mtlvk: direct AGX a/b",
                "mtlvk: render pipeline 0x1 a/b: colors [0:BGRA8Unorm] (0.1 ms)",
                "mtlvk: render pipeline 0x2 a/b: colors [0:BGRA8Unorm] (0.0 ms)",
                "mtlvk: direct AGX kernel c",
                "mtlvk: native submitting 0x4 draws 3 dispatches 1 conn 0",
                "mtlvk: native completed 0x4 draws 3 dispatches 1 conn 0",
                "mtlvk startup: pipelines 2 (0 ms in the driver), lowered 0 (0 ms in the translator), "
                "from the cache dir: 0 lowerings, 0 render records",
            ]
            self.assertEqual(audit(lines, root)["reused"], 1)
            self.assertEqual(audit(lines, root)["request_hashes"], 0)
            signed = lines.copy()
            for i in (3, 4):
                signed[i] += " framebuffer fetch request-sha256=" + "a" * 64
            self.assertEqual(audit(signed, root)["request_hashes"], 2)
            for digest in ("b" * 64, "a" * 63, "z" * 64):
                bad = signed.copy()
                bad[4] = bad[4][:-64] + digest
                with self.assertRaises(ValueError):
                    audit(bad, root)
            signed[4] = lines[4]
            with self.assertRaises(ValueError):
                audit(signed, root)
            with self.assertRaises(ValueError):
                audit(lines)
            with self.assertRaises(ValueError):
                audit(lines[:1] + lines[2:])
            with self.assertRaises(ValueError):
                audit([line.replace("conn 0", "conn 1") for line in lines], root)
            with self.assertRaises(ValueError):
                audit(lines[:2] + lines[3:4] + lines[2:3] + lines[4:], root)
            orphan = root / "4.state"
            orphan.write_bytes(b"partial capture")
            with self.assertRaises(ValueError):
                audit(lines, root)
            orphan.unlink()
            for i, old, new in ((1, "0x1", "0x2"), (1, "error 17", "error 13"),
                                (1, "render", "compute"), (3, "0x1", "0x2"),
                                (4, "BGRA", "RGBA"), (5, "kernel c", "kernel d"), (8, "pipelines 2", "pipelines 1")):
                bad = lines.copy()
                bad[i] = lines[i].replace(old, new)
                with self.subTest(line=i), self.assertRaises(ValueError):
                    audit(bad, root)
            for name in ("2.state", "2-frag.metallib", "2-vert.metallib", "2.txt", "3.txt"):
                path = root / name
                data = path.read_bytes()
                path.write_bytes(data.rstrip() + b"different")
                with self.subTest(file=name), self.assertRaises(ValueError):
                    audit(lines, root)
                path.write_bytes(data)
            for key in ("1", "2"):
                (root / f"{key}-dylib.metallibs").write_bytes(b"dynamic")
            self.assertEqual(audit(lines, root)["reused"], 1)
            (root / "2-dylib.metallibs").write_bytes(b"other")
            with self.assertRaises(ValueError):
                audit(lines, root)
