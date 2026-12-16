"""CPU tests of the wire and compiler boundary, with no guest libraries."""
from argparse import Namespace
from contextlib import redirect_stdout
from hashlib import sha256
from io import BytesIO, StringIO
from pathlib import Path
from struct import pack
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import dynamic
from extend import merge
from render_set import encode
from tiles import FORMATS, offsets
import worker


class WorkerTests(unittest.TestCase):
    def setUp(self):
        temp = TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.request = b"".join(pack("<I", len(v)) + v for v in (b"txt", b"state", b"vs", b"fs"))

    def test_exact_request(self):
        digest = worker.receive(BytesIO(self.request), self.root)
        self.assertEqual(digest, sha256(self.request).digest())
        self.assertEqual((self.root / "1-vert.metallib").read_bytes(), b"vs")
        for data in (b"", self.request[:-1], self.request + b"\x00", pack("<I", 65537), bytes(4)):
            with self.subTest(length=len(data)), self.assertRaises(ValueError):
                worker.receive(BytesIO(data), self.root)

    def test_cache_requires_match_and_integrity(self):
        args = Namespace(chip="g15s", cache=self.root / "cache", mesa=self.root)
        answer = b"AGX1" + sha256(self.request).digest() + b"payload"
        with patch.object(worker, "compile_pair", return_value=answer) as compile_one:
            for _ in range(2):
                with patch.object(worker.sys, "stdin", Namespace(buffer=BytesIO(self.request))):
                    self.assertEqual(worker.reply(args), answer)
            compile_one.assert_called_once()
            entry, = args.cache.iterdir()
            entry.write_bytes(entry.read_bytes()[:-1])
            with patch.object(worker.sys, "stdin", Namespace(buffer=BytesIO(self.request))), self.assertRaises(ValueError):
                worker.reply(args)
            args.chip = "g17s"
            compile_one.return_value = b"AGX1" + bytes(33)
            with patch.object(worker.sys, "stdin", Namespace(buffer=BytesIO(self.request))), self.assertRaises(ValueError):
                worker.reply(args)

    def test_cross_boot_ids(self):
        old, new, delta = [self.root / p for p in ("old", "new", "delta")]
        old.mkdir()
        new.mkdir()
        for directory, ident, lib in [(old, "b", b"a"), (new, "a", b"a"), (new, "b", b"b")]:
            (directory / f"{ident}.txt").write_text("compute 0 multiple false stage_input None\ncompute: blur\n")
            (directory / f"{ident}-compute.metallib").write_bytes(lib)
        with redirect_stdout(StringIO()):
            merge(old, new, delta)
        self.assertEqual(sorted(p.name for p in delta.iterdir()), ["c-compute.metallib", "c.txt"])
        self.assertEqual((delta / "c-compute.metallib").read_bytes(), b"b")

    def test_recipe_rejects_missing_bindings_and_invalid_pixel_class(self):
        stage = dict(digest='"' + "0" * 64 + '"', size=2, entry=0, pre_size=0, live="UINT64_C(0x0)",
                     uniforms=4, textures=0, samplers=0, first=0, gprs=2, pre_gprs=0,
                     scratch=0, pre_scratch=0, staging=0, pre_staging=0, ptr_base=0, ptr_count=0,
                     pointers="{0}", load_count=0, loads="{{0}}", constants="{0}", constant_count=0)
        def pair(vs, release):
            return dynamic.encode([vs, stage], [dynamic.FORMATS[1]], [15], 1, 0, 1, release, 0)
        self.assertEqual(pair(stage, 0x2f3)[:4], b"ISR1")
        with self.assertRaises(ValueError):
            pair(stage, 0x2cf)
        for b in (0, 49, 53):
            with self.assertRaises(ValueError):
                pair(dict(stage, ptr_count=1, pointers="{%d}" % b), 0x2f3)

    def test_attachment_alignment_and_empty_replay(self):
        for primary, expected in [("R8Unorm", [4, 0]), ("BGRA8Unorm", [4, 0]),
                                  ("RGB10A2Unorm", [0, 4]), ("RGBA16Float", [0, 8])]:
            formats = [FORMATS[primary], FORMATS["RG16Float"]]
            order = sorted(range(2), key=lambda i: -formats[i][0])
            self.assertEqual(offsets(formats, order), expected)
        with self.assertRaises(ValueError):
            encode(self.root)
