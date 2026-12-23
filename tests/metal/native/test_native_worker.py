"""CPU tests of the wire and compiler boundary, with no guest libraries."""
from argparse import Namespace
from contextlib import redirect_stdout
from hashlib import sha256
from io import BytesIO, StringIO
from pathlib import Path
from struct import pack
from tempfile import TemporaryDirectory
import sys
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

    def test_accept_record_is_optional_and_bound_to_the_digest(self):
        accept = b"ISR1 ISR2 01 10"
        data = self.request + pack("<I", len(accept)) + accept
        self.assertEqual(worker.receive(BytesIO(data), self.root), sha256(data).digest())
        self.assertEqual((self.root / "1.accept").read_bytes(), accept)
        for bad in (data + b"\x00", self.request + pack("<I", 0), self.request + pack("<I", 257) + bytes(257),
                    data[:-1]):
            with self.subTest(length=len(bad)), self.assertRaises(ValueError):
                worker.receive(BytesIO(bad), self.root)

    def test_dynamic_library_record_follows_the_accept_record(self):
        accept, libraries = b"ISR1 ISR2 01 RC", b"MTLB libraries"
        data = self.request + pack("<I", len(accept)) + accept + pack("<I", len(libraries)) + libraries
        self.assertEqual(worker.receive(BytesIO(data), self.root), sha256(data).digest())
        self.assertEqual((self.root / "1-dylib.metallibs").read_bytes(), libraries)
        self.assertEqual((self.root / "1.accept").read_bytes(), accept)
        for bad in (data + b"\x00", data[:-1], self.request + pack("<I", len(accept)) + accept + pack("<I", 0),
                    self.request + pack("<I", len(accept)) + accept + pack("<I", worker.BUNDLE_LIMIT + 1),
                    self.request + pack("<I", len(accept)) + accept + b"\x01"):
            with self.subTest(length=len(bad)), self.assertRaises(ValueError):
                worker.receive(BytesIO(bad), self.root)

    def test_worker_answers_only_in_an_accepted_form(self):
        isr1 = dynamic.container(bytes(10))
        isr2 = dynamic.container(bytes(10), [(dynamic.TARGETS, b"\x01" + bytes(6))])
        legacy = dynamic.accepted(self.root / "absent.accept")
        self.assertEqual(legacy, (frozenset({"ISR1"}), frozenset()))
        dynamic.check_accepted(isr1, legacy)
        with self.assertRaisesRegex(ValueError, "driver accepts ISR1, worker emits ISR2"):
            dynamic.check_accepted(isr2, legacy)
        (self.root / "1.accept").write_bytes(b"ISR1 ISR2 01")
        narrow = dynamic.accepted(self.root / "1.accept")
        with self.assertRaisesRegex(ValueError, "driver accepts ISR2 records 01, worker emits 10"):
            dynamic.check_accepted(isr2, narrow)
        (self.root / "1.accept").write_bytes(b"ISR1 ISR2 01 10")
        dynamic.check_accepted(isr2, dynamic.accepted(self.root / "1.accept"))
        dynamic.check_linkage(b"\x01", legacy)
        with self.assertRaisesRegex(ValueError, "driver accepts linkage 1, worker emits linkage 2"):
            dynamic.check_linkage(b"\x02", dynamic.accepted(self.root / "1.accept"))
        (self.root / "1.accept").write_bytes(b"ISR1 ISR2 01 10 L2")
        dynamic.check_linkage(b"\x02", dynamic.accepted(self.root / "1.accept"))
        # A varying's spec is no code; the weights are, and need a driver that says BC.
        plain, weights = bytes([2, 0, 8, 5, 1, 0, 2, 0xf0, 0, 0, 3]), bytes([2, 0, 4, 2, 0, 0, 1, 0xf5, 9])
        for forms in (b"ISR1 L2 IBC", b"ISR1 L2 IBC BC"):
            (self.root / "1.accept").write_bytes(forms)
            accept = dynamic.accepted(self.root / "1.accept")
            dynamic.check_linkage(plain, accept)
            if b" BC" in forms:
                dynamic.check_linkage(weights, accept)
            else:
                with self.assertRaisesRegex(ValueError, "driver accepts no barycentric coordinates \\(BC\\)"):
                    dynamic.check_linkage(weights, accept)

    def test_aot_skips_failed_copies(self):
        import aot
        with TemporaryDirectory() as tmp:
            # a game row keeps a directory per boot under each since fam5
            for sub, first in (("capture", "colors []"), ("failed", "refused: reason"),
                               ("capture/boot0", "colors [] depth 252"), ("failed/boot0", "refused: other")):
                d = Path(tmp) / "run-log" / sub
                d.mkdir(parents=True)
                (d / "1bb.txt").write_text(first + "\nvert: v\nfrag: f\n")
                (d / "1bb.state").write_text("state")
                (d / "1bb-vert.metallib").write_bytes(b"MTLB")
            found = aot.captures([Path(tmp)])
            self.assertEqual(sorted(str(p.parent.relative_to(tmp)) for p, _ in found.values()),
                             ["run-log/capture", "run-log/capture/boot0"])
            # --skip leaves a stale capture out
            found = aot.captures([Path(tmp)], [Path(tmp) / "run-log/capture/boot0/1bb.txt"])
            self.assertEqual([str(p.parent.relative_to(tmp)) for p, _ in found.values()], ["run-log/capture"])

    def test_aot_request_frames_the_accept_record(self):
        import aot
        for suffix, data in ((".txt", b"txt"), (".state", b"state"), ("-vert.metallib", b"vs")):
            (self.root / f"7{suffix}").write_bytes(data)
        plain = b"".join(pack("<I", len(v)) + v for v in (b"txt", b"state", b"vs", b""))
        self.assertEqual(aot.request(self.root / "7.txt"), plain)
        with patch.object(aot, "ACCEPT", b"ISR1 ISR2 01 10"):
            self.assertEqual(aot.request(self.root / "7.txt"), plain + pack("<I", 15) + b"ISR1 ISR2 01 10")
        # Dynamic libraries follow the accept record, as the runtime frames them, and only it.
        (self.root / "7-dylib.metallibs").write_bytes(b"")
        with patch.object(aot, "ACCEPT", b"RC"):
            self.assertEqual(aot.request(self.root / "7.txt"), plain + pack("<I", 2) + b"RC")
        (self.root / "7-dylib.metallibs").write_bytes(b"libs")
        self.assertEqual(aot.request(self.root / "7.txt"), plain)
        with patch.object(aot, "ACCEPT", b"RC"):
            self.assertEqual(aot.request(self.root / "7.txt"), plain + pack("<I", 2) + b"RC" + pack("<I", 4) + b"libs")

    def test_aot_request_of_a_compute_capture(self):
        # mtlvk's CPS_NEW request: descriptor, state, the kernel's library, then the bundle of its
        # dynamic or linked libraries (empty for none), then the accept record.
        import aot
        for suffix, data in ((".txt", b"compute 0 multiple false\ncompute: k\n"), (".state", b"state"),
                             ("-compute.metallib", b"cs")):
            (self.root / f"9{suffix}").write_bytes(data)
        plain = b"".join(pack("<I", len(v)) + v
                         for v in (b"compute 0 multiple false\ncompute: k\n", b"state", b"cs", b""))
        self.assertEqual(aot.request(self.root / "9.txt"), plain)
        accept = b"ISR1 ISR2 01 10 ISC1 CH"
        with patch.object(aot, "ACCEPT", accept):
            self.assertEqual(aot.request(self.root / "9.txt"), plain + pack("<I", len(accept)) + accept)
        found = aot.captures([self.root])
        self.assertEqual(found[sha256(plain).hexdigest()][0], self.root / "9.txt")

    def test_only_a_refusal_is_final(self):
        import oncc_client as bridge
        script = self.root / "flaky"
        count = self.root / "count"
        script.write_text("import sys, pathlib\n"
                          f"p = pathlib.Path({str(count)!r}); n = int(p.read_text()) if p.exists() else 0\n"
                          "p.write_text(str(n + 1)); codes = [int(c) for c in sys.argv[1].split(',')]\n"
                          "sys.stdout.write('AGX1' if codes[min(n, len(codes) - 1)] == 0 else '')\n"
                          "sys.exit(codes[min(n, len(codes) - 1)])\n")
        logs = []
        with patch.object(bridge, "BACKOFF", (0, 0, 0, 0)):
            for codes, answer, calls in (("255,75,0", b"AGX1", 3), ("1", None, 1), ("255", None, bridge.ATTEMPTS)):
                count.unlink(missing_ok=True)
                with self.subTest(codes=codes):
                    command = [sys.executable, str(script), codes]
                    self.assertEqual(bridge.run(command, b"x", lambda *a: logs.append(a)), answer)
                    self.assertEqual(int(count.read_text()), calls)

    def test_a_boot_burst_is_queued_not_refused(self):
        import oncc_client as bridge
        import socket
        path = self.root / "b.sock"
        clients = []
        with bridge.Server(str(path), bridge.Compile):
            try:
                for _ in range(64):
                    clients.append(socket.socket(socket.AF_UNIX))
                    clients[-1].setblocking(False)
                    clients[-1].connect(str(path))
            finally:
                for client in clients:
                    client.close()

    def test_a_prefetch_message_starts_no_worker(self):
        import oncc_client as bridge
        ran = self.root / "ran"
        command = [sys.executable, "-c", f"import pathlib; pathlib.Path({str(ran)!r}).touch()"]
        self.assertIsNone(bridge.answer(command, b"PFT1" + bytes(40), lambda *a: None))
        self.assertFalse(ran.exists())
        bridge.answer(command, b"x", lambda *a: None)
        self.assertTrue(ran.exists())

    def test_the_bridge_client_exits_1_only_for_a_refusal(self):
        import oncc_client as bridge
        import os
        import socket
        import subprocess
        import threading
        path = self.root / "c.sock"
        reply = b"AGX1" + bytes(32) + b"payload"

        def client():
            env = dict(os.environ, ISIM_AGX_SOCKET=str(path))
            return subprocess.run([sys.executable, "-I", bridge.__file__], input=b"request", capture_output=True,
                                  env=env, timeout=60)

        refused = "native compiler refused request"
        exhausted = "Exhausted: temporary failure 5 times: Temporary: timed out"
        for answer, code, said in ((reply, 0, ""),
                                   (b"AGXRValueError: unsupported", bridge.REFUSED, f"{refused}: ValueError: unsupported\n"),
                                   (b"", bridge.REFUSED, f"{refused}\n"),
                                   (b"AGXR" + exhausted.encode(), os.EX_TEMPFAIL, f"{refused}: {exhausted}\n")):
            with self.subTest(answer=answer[:16]):
                listener = socket.socket(socket.AF_UNIX)
                listener.bind(str(path))
                listener.listen(1)

                def serve(listener=listener, answer=answer):
                    conn, _ = listener.accept()
                    with conn:
                        while conn.recv(1 << 16):
                            pass
                        conn.sendall(answer)

                thread = threading.Thread(target=serve)
                thread.start()
                result = client()
                thread.join(60)
                listener.close()
                path.unlink()
                self.assertEqual((result.returncode, result.stderr.decode()), (code, said))
                self.assertEqual(result.stdout, reply if code == 0 else b"")
        # No server: load, not the pipeline.
        result = client()
        self.assertEqual((result.returncode, result.stdout), (os.EX_TEMPFAIL, b""))
        self.assertEqual(result.stderr.decode(), "native compiler unreachable: FileNotFoundError: "
                                                 "[Errno 2] No such file or directory\n")

    def test_worker_exit_code_separates_refusals_from_load(self):
        import subprocess
        args = ["worker.py", "g15s", "--mesa", str(self.root)]
        for error, code in ((ValueError("unsupported"), worker.REFUSED),
                            (subprocess.TimeoutExpired("batch", 300), worker.TEMPORARY),
                            (OSError("no route"), worker.TEMPORARY)):
            with self.subTest(error=type(error).__name__), patch.object(sys, "argv", args), \
                    patch.object(worker, "reply", side_effect=error), redirect_stdout(StringIO()), \
                    patch.object(sys, "stderr", StringIO()):
                self.assertEqual(worker.main(), code)

    def test_cache_requires_match_and_integrity(self):
        args = Namespace(chip="g15s", cache=self.root / "cache", mesa=self.root)
        answer = b"AGX1" + sha256(self.request).digest() + b"payload"
        with patch.object(worker, "compile_pair", return_value=answer) as compile_one:
            for _ in range(2):
                with patch.object(worker.sys, "stdin", Namespace(buffer=BytesIO(self.request))):
                    self.assertEqual(worker.reply(args), answer)
            compile_one.assert_called_once()
            entry, = args.cache.iterdir()
            good = entry.read_bytes()
            # a torn entry (truncated, or empty as an unclean reset leaves it) is compiled again and replaced, never used
            for torn in (good[:-1], b"", good[:32]):
                entry.write_bytes(torn)
                calls = compile_one.call_count
                with patch.object(worker.sys, "stdin", Namespace(buffer=BytesIO(self.request))), redirect_stdout(StringIO()), \
                        patch.object(worker.sys, "stderr", StringIO()) as err:
                    self.assertEqual(worker.reply(args), answer)
                self.assertEqual(compile_one.call_count, calls + 1)
                self.assertIn("corrupt cache entry", err.getvalue())
                self.assertEqual(entry.read_bytes(), good)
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

    def test_isr2_container(self):
        core = bytes(range(10))
        self.assertEqual(dynamic.container(core), b"ISR1" + core)
        blob = dynamic.container(core, [(dynamic.DEPTH, b"\xfc\x00\x00\x00")])
        self.assertEqual(blob, b"ISR2\x02\x01\x0a\x00" + core + b"\x11\x04\x00\xfc\x00\x00\x00")
        for bad in ([(dynamic.CORE, b"")], [(dynamic.DEPTH, b""), (dynamic.DEPTH, b"")]):
            with self.assertRaises(ValueError):
                dynamic.container(core, bad)

    def test_targets_record_names_metal_formats_and_tile_layout(self):
        import recipes
        targets = [{"pixel_format": "BGRA8Unorm_sRGB"}, {"pixel_format": "RG16Float"}]
        self.assertEqual(recipes.targets_record(targets, [15, 3]),
                         b"\x02" + pack("<HBHB", 81, 15, 0, 4) + pack("<HBHB", 65, 3, 4, 4))
        # CORE cannot name sRGB, so the recipe carries record TARGETS.
        self.assertFalse(dynamic.isr1_colours(["PIPE_FORMAT_B8G8R8A8_SRGB"], [15], 1))
        self.assertTrue(dynamic.isr1_colours([dynamic.FORMATS[1]], [15], 1))

    def test_recipe_rejects_missing_bindings_and_invalid_pixel_class(self):
        stage = dict(digest='"' + "0" * 64 + '"', size=2, entry=0, pre_size=0, live="UINT64_C(0x0)",
                     uniforms=4, textures=0, samplers=0, first=0, gprs=2, pre_gprs=0,
                     scratch=0, pre_scratch=0, staging=0, pre_staging=0, ptr_base=0, ptr_count=0,
                     pointers="{0}", load_count=0, loads="{{0}}", constants="{0}", constant_count=0)
        def pair(vs, release):
            return dynamic.encode([vs, stage], [dynamic.FORMATS[1]], [15], 1, 0, 1, release, 0)
        for release in (0x2f3, 0x2f2, 0x2f0):
            self.assertEqual(pair(stage, release)[12:14], pack("<H", release))
        # Any partition may hold attachment 0 (raster_order_group); bad masks refuse.
        self.assertEqual(pair(stage, 0x2cf)[12:14], pack("<H", 0x2cf))
        for bad in (0x0f3, 0x2f1, 0x3f3):
            with self.subTest(release=hex(bad)), self.assertRaises(ValueError):
                pair(stage, bad)
        with self.assertRaises(ValueError):
            pair(stage, 0)
        # RenderBox can update only the RG pair, or both color targets.
        def mrt(primary, secondary, classes, release, fmt=3):
            return dynamic.encode([stage, stage], [dynamic.FORMATS[2], dynamic.FORMATS[fmt]],
                                  [primary, secondary], 1, 0, classes, release, 0)
        r16 = dynamic.encode([stage, stage], [dynamic.FORMATS[6], dynamic.FORMATS[3]],
                             [0, 2], 1, 0, 2, 0x2cf, 0)
        self.assertEqual(r16[4:8], bytes([6, 3, 0, 2]))
        self.assertEqual(mrt(0, 3, 2, 0x2cf)[6:8], bytes([0, 3]))
        self.assertEqual(mrt(15, 2, 3, 0x2c3)[6:8], bytes([15, 2]))
        for args in [(15, 2, 3, 0x2c1), (0, 3, 3, 0x2c3), (0, 3, 2, 0x2cf, 1)]:
            with self.subTest(args=args), self.assertRaises(ValueError):
                mrt(*args)
        self.assertEqual(pair(dict(stage, ptr_count=1, pointers="{45}"), 0x2f3)[:4], b"ISR1")
        for b in (0, 49, 53):
            with self.assertRaises(ValueError):
                pair(dict(stage, ptr_count=1, pointers="{%d}" % b), 0x2f3)
        # The Metal heaps (47, 52) come with record ARGUMENTS (test_argument_heaps_and_limits).
        for b in (42, 48, 51):
            with self.subTest(b=b), self.assertRaises(ValueError):
                pair(dict(stage, ptr_count=1, pointers="{%d}" % b), 0x2f3)

    def test_depth_and_pixel_records(self):
        self.assertEqual(dynamic.depth(260, 260), pack("<HH", 260, 260))
        self.assertEqual(dynamic.pixel(2, 1, 0x2f2, dynamic.WRITES_DEPTH), pack("<BBHI", 2, 1, 0x2f2, 1))
        for bad in ((3, 1, 0x2f3, 0), (1, 256, 0x2f3, 0), (1, 1, 1 << 16, 0), (1, 1, 0x2f3, 1 << 32)):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                dynamic.pixel(*bad)
        with self.assertRaises(ValueError):
            dynamic.depth(1 << 16, 0)

    def test_zs_pairs(self):
        stage = dict(digest='"' + "0" * 64 + '"', size=2, entry=0, pre_size=0, live="UINT64_C(0x0)",
                     uniforms=4, textures=0, samplers=0, first=0, gprs=2, pre_gprs=0,
                     scratch=0, pre_scratch=0, staging=0, pre_staging=0, ptr_base=0, ptr_count=0,
                     pointers="{0}", load_count=0, loads="{{0}}", constants="{0}", constant_count=0)
        depth = (dynamic.DEPTH, dynamic.depth(260, 260))
        # A vertex-only pass with no colour slot at all.
        blob = dynamic.encode([stage], [], [], 1, 0, 0, 0, 0, [depth])
        self.assertEqual(blob[:6], b"ISR2\x02\x01")
        self.assertEqual(blob[8:12], bytes(4))
        # 2 and 8 samples only with record PIXEL.
        two = (dynamic.PIXEL, dynamic.pixel(2, 1, 0x2f3, 0))
        for samples in (2, 8):
            with self.assertRaises(ValueError):
                dynamic.encode([stage, stage], [dynamic.FORMATS[1]], [15], samples, 0, 1, 0x2f3, 0, [depth])
        self.assertEqual(dynamic.encode([stage, stage], [dynamic.FORMATS[1]], [15], 2, 0, 1, 0x2f3, 0,
                                        [depth, two])[:5], b"ISR2\x03")
        # The viewport depth-range table is a fragment pointer only.
        ranged = dict(stage, ptr_count=1, pointers="{%d}" % dynamic.DEPTH_RANGE)
        dynamic.encode([stage, ranged], [dynamic.FORMATS[1]], [15], 1, 0, 1, 0x2f2, 0)
        with self.assertRaisesRegex(ValueError, "pointer table"):
            dynamic.encode([ranged, stage], [dynamic.FORMATS[1]], [15], 1, 0, 1, 0x2f2, 0)

    def test_zs_records(self):
        import recipes
        d32s8 = {"depth_attachment_pixel_format": "Depth32Float_Stencil8",
                 "stencil_attachment_pixel_format": "Depth32Float_Stencil8", "raster_sample_count": 4}
        depth = (dynamic.DEPTH, pack("<HH", 260, 260))
        # Colour-only fragment at 4x: CORE says it all but the formats.
        self.assertEqual(recipes.zs_records(d32s8, {"pixel_writes": []}, 1, 0x2f3), [depth])
        writes = {"pixel_writes": ["depth", "per_sample", "sample_loop", "stencil"]}
        self.assertEqual(recipes.zs_records(d32s8, writes, 1, 0x2f2),
                         [depth, (dynamic.PIXEL, pack("<BBHI", 4, 1, 0x2f2, 0x23))])
        with self.assertRaisesRegex(ValueError, "pixel class"):
            recipes.zs_records(d32s8, writes, 1, 0x2f3)
        a2c = {"raster_sample_count": 2, "alpha_to_coverage_enabled": True, "alpha_to_one_enabled": True}
        self.assertEqual(recipes.zs_records(a2c, {"pixel_writes": ["coverage"]}, 1, 0x2f2),
                         [(dynamic.PIXEL, pack("<BBHI", 2, 1, 0x2f2, 0x1c))])
        # Vertex-only: formats and samples, no fragment flags.
        depth_only = {"depth_attachment_pixel_format": "Depth32Float", "raster_sample_count": 2}
        self.assertEqual(recipes.zs_records(depth_only, None, 0, 0),
                         [(dynamic.DEPTH, pack("<HH", 252, 0)), (dynamic.PIXEL, pack("<BBHI", 2, 0, 0, 0))])
        for pipeline, layout, message in (
                (dict(d32s8, depth_attachment_pixel_format="Depth99"), None, "unknown depth format"),
                (dict(d32s8, raster_sample_count=3), None, "sample count"),
                (d32s8, {}, "pixel protocol")):
            with self.subTest(message), self.assertRaisesRegex(ValueError, message):
                recipes.zs_records(pipeline, layout, 1, 0x2f3)

    def test_colourless_fragment(self):
        stage = dict(digest='"' + "0" * 64 + '"', size=2, entry=0, pre_size=0, live="UINT64_C(0x0)",
                     uniforms=4, textures=0, samplers=0, first=0, gprs=2, pre_gprs=0,
                     scratch=0, pre_scratch=0, staging=0, pre_staging=0, ptr_base=0, ptr_count=0,
                     pointers="{0}", load_count=0, loads="{{0}}", constants="{0}", constant_count=0)
        # A depth-only pass's fragment: no colour, the loader releases all but
        # class 1, which the fragment holds for its depth or coverage update.
        writes = (dynamic.PIXEL, dynamic.pixel(1, 0, 0x2fe, dynamic.WRITES_DEPTH))
        blob = dynamic.encode([stage, stage], [], [], 1, 0, 0, 0x2fe, 0, [writes])
        self.assertEqual(blob[:5], b"ISR2\x02")
        # CORE: no formats or masks, 1 sample, no buffers, classes 0, release 0x2fe.
        self.assertEqual(blob[8:18], bytes(4) + bytes([1, 0, 0, 0]) + pack("<H", 0x2fe))
        # An empty fragment: the loader releases every class.
        dynamic.encode([stage, stage], [], [], 1, 0, 0, 0x2ff, 0)
        for specs, release in (([stage], 0x2fe), ([stage, stage], 0), ([stage, stage], 0x2f3)):
            with self.subTest(release=release), self.assertRaises(ValueError):
                dynamic.encode(specs, [], [], 1, 0, 0, release, 0)
        # The driver names the form; one that does not would read it as vertex-only.
        accept = self.root / "1.accept"
        accept.write_bytes(b"ISR1 ISR2 01 12 L2 FZ")
        self.assertEqual(dynamic.accepted(accept), (frozenset({"ISR1", "ISR2", "L2", "FZ"}), frozenset({1, 0x12})))
        dynamic.check_colourless(dynamic.accepted(accept))
        accept.write_bytes(b"ISR1 ISR2 01 12 L2")
        with self.assertRaisesRegex(ValueError, "FZ"):
            dynamic.check_colourless(dynamic.accepted(accept))

    def test_fragment_writes(self):
        from recipes import DEPTH_ANY, DEPTH_UNCHANGED, fragment_writes
        from test_bindings import flatbuffer
        info = lambda *flags: {"bindings": {"pointers": [{"slot": i, "flags": f} for i, f in enumerate(flags)]}}
        mode = lambda m: bytes(flatbuffer({2: {4: m}}))
        W, E = dynamic.WRITES_MEMORY, dynamic.EARLY_TESTS
        self.assertEqual(fragment_writes(info(0, 0), mode(DEPTH_ANY), False), 0)
        # Apple's depth mode says where the tests run: ANY (also an absent
        # field) after the stores, UNCHANGED before them.
        self.assertEqual(fragment_writes(info(0, 1), mode(DEPTH_ANY), False), W)
        self.assertEqual(fragment_writes(info(0, 1), mode(DEPTH_ANY), True), W)
        self.assertEqual(fragment_writes(info(1), bytes(flatbuffer({2: {0: 1}})), True), W)
        self.assertEqual(fragment_writes(info(0, 1), mode(DEPTH_UNCHANGED), False), W | E)
        # Conservative depth, and early tests over a depth write, the driver
        # does not program for a storing fragment.
        for m, depth in ((1, False), (2, False), (DEPTH_UNCHANGED, True)):
            with self.subTest(mode=m, depth=depth), self.assertRaisesRegex(ValueError, f"depth mode {m}"):
                fragment_writes(info(1), mode(m), depth)
        # FW: the draw writes memory. FD: early tests, or a depth or stencil
        # attachment to test against.
        accept = self.root / "fw.accept"
        accept.write_bytes(b"ISR1 ISR2 01 12 L2 FZ FW FD")
        for flags, attachment in ((W, False), (W, True), (W | E, False), (W | E, True)):
            dynamic.check_fragment_writes(dynamic.accepted(accept), flags, attachment)
        accept.write_bytes(b"ISR1 ISR2 01 12 L2 FZ FW")
        dynamic.check_fragment_writes(dynamic.accepted(accept), W, False)
        for flags, attachment in ((W, True), (W | E, False)):
            with self.subTest(flags=flags, attachment=attachment), self.assertRaisesRegex(ValueError, "FD"):
                dynamic.check_fragment_writes(dynamic.accepted(accept), flags, attachment)
        accept.write_bytes(b"ISR1 ISR2 01 12 L2 FZ")
        with self.assertRaisesRegex(ValueError, "FW"):
            dynamic.check_fragment_writes(dynamic.accepted(accept), W, False)
        self.assertEqual(dynamic.pixel(1, 1, 0x2f3, W)[4:], pack("<I", 0x100))
        self.assertEqual(dynamic.pixel(1, 1, 0x2f3, W | E)[4:], pack("<I", 0x300))

    def test_owned_fragment(self):
        import recipes
        stage = dict(digest='"' + "0" * 64 + '"', size=2, entry=0, pre_size=0, live="UINT64_C(0x0)",
                     uniforms=4, textures=0, samplers=0, first=0, gprs=2, pre_gprs=0,
                     scratch=0, pre_scratch=0, staging=0, pre_staging=0, ptr_base=0, ptr_count=0,
                     pointers="{0}", load_count=0, loads="{{0}}", constants="{0}", constant_count=0)
        # RealityKit's PBR: release 0 (the loader releases nothing), a coverage
        # update, 4x MSAA with unrolled per-sample blending.
        d32s8 = {"depth_attachment_pixel_format": "Depth32Float_Stencil8",
                 "stencil_attachment_pixel_format": "Depth32Float_Stencil8", "raster_sample_count": 4}
        depth = (dynamic.DEPTH, pack("<HH", 260, 260))
        flags = dynamic.WRITES_SAMPLE_MASK | dynamic.PER_SAMPLE | dynamic.OWNS_PIXEL
        owned = (dynamic.PIXEL, pack("<BBHI", 4, 1, 0, flags))
        self.assertEqual(recipes.zs_records(d32s8, {"pixel_writes": ["coverage", "per_sample"]}, 1, 0),
                         [depth, owned])
        self.assertEqual(recipes.PIXEL_OWNED, dynamic.OWNS_PIXEL)
        blob = dynamic.encode([stage, stage], [dynamic.FORMATS[2]], [15], 4, 0, 1, 0, 0, [depth, owned])
        # CORE: RGBA16F, mask 15, 4 samples, classes 1, release 0.
        self.assertEqual(blob[8:18], bytes([2, 0, 15, 0, 4, 0, 1, 0]) + pack("<H", 0))
        unowned = (dynamic.PIXEL, pack("<BBHI", 4, 1, 0, flags & ~dynamic.OWNS_PIXEL))
        bad = [
            # Release 0 without the flag is a vertex-only pass.
            ([stage, stage], 1, 0, [depth, unowned]),
            # The flag needs release 0, a fragment and a written slot.
            ([stage, stage], 1, 0x2f2, [depth, (dynamic.PIXEL, pack("<BBHI", 4, 1, 0x2f2, flags))]),
            ([stage], 1, 0, [depth, owned]),
            ([stage, stage], 0, 0, [depth, (dynamic.PIXEL, pack("<BBHI", 4, 0, 0, flags))]),
            # The driver tests an owned fragment late: no early tests.
            ([stage, stage], 1, 0, [depth, (dynamic.PIXEL, pack("<BBHI", 4, 1, 0,
                                                                flags | dynamic.WRITES_MEMORY | dynamic.EARLY_TESTS))]),
        ]
        self.assertEqual(owned[1][4:], pack("<I", 0x424))
        with self.assertRaisesRegex(ValueError, "early tests"):
            recipes.zs_records(d32s8, {"pixel_writes": ["coverage"]}, 1, 0,
                               dynamic.WRITES_MEMORY | dynamic.EARLY_TESTS)
        for specs, classes, release, records in bad:
            with self.subTest(classes=classes, release=release), self.assertRaises(ValueError):
                masks = [15] if classes else [0]
                dynamic.encode(specs, [dynamic.FORMATS[2]], masks, 4, 0, classes, release, 0, records)
        accept = self.root / "1.accept"
        accept.write_bytes(b"ISR1 ISR2 01 11 12 L2 FZ PO")
        dynamic.check_owned(dynamic.accepted(accept))
        accept.write_bytes(b"ISR1 ISR2 01 11 12 L2 FZ")
        with self.assertRaisesRegex(ValueError, "PO"):
            dynamic.check_owned(dynamic.accepted(accept))

    def test_call_record_pointer(self):
        stage = dict(digest='"' + "0" * 64 + '"', size=2, entry=0, pre_size=0, live="UINT64_C(0x0)",
                     uniforms=48, textures=0, samplers=0, first=0, gprs=2, pre_gprs=0,
                     scratch=0, pre_scratch=0, staging=0, pre_staging=0, ptr_base=0, ptr_count=11,
                     pointers="{255, 255, 255, 255, 255, 255, 255, 255, 255, 254, 0}", load_count=0,
                     constants="{0}", constant_count=0, loads="{{0}}")
        blob = dynamic.encode([stage, stage], [dynamic.FORMATS[1]], [15], 1, 1, 1, 0x2f3, 0)
        self.assertIn(bytes([255] * 9 + [dynamic.CALL_RECORD, 0]), blob)
        # The driver names RC when it fills code 254.
        accept = self.root / "1.accept"
        accept.write_bytes(b"ISR1 ISR2 01 L2 FZ RC")
        dynamic.check_calls(dynamic.accepted(accept))
        for text in (b"ISR1 ISR2 01 L2 FZ", b"ISR1 ISR2 01 L2 FZ CR"):
            accept.write_bytes(text)
            with self.subTest(accept=text), self.assertRaisesRegex(ValueError, r"\(RC\)"):
                dynamic.check_calls(dynamic.accepted(accept))
        accept.unlink()
        with self.assertRaisesRegex(ValueError, r"\(RC\)"):
            dynamic.check_calls(dynamic.accepted(accept))

    def test_load_limit(self):
        def stage(loads):
            items = ", ".join(f"{{.start = {2 * i}, .count = 2, .binding = 0, .offset = {4 * i}}}"
                              for i in range(loads))
            return dict(digest='"' + "0" * 64 + '"', size=2, entry=0, pre_size=0, live="UINT64_C(0x0)",
                        uniforms=max(2 * loads, 2), textures=0, samplers=0, first=0, gprs=2, pre_gprs=0,
                        scratch=0, pre_scratch=0, staging=0, pre_staging=0, ptr_base=0, ptr_count=0,
                        pointers="{0}", load_count=loads, constants="{0}", constant_count=0,
                        loads="{" + items + "}" if loads else "{{0}}")
        # ISIM_MAX_LOADS: HK_AGX3_G17P_GRAPHICS_MAX_RANGES (28) less the
        # pointer table and the packed vertex clamp; drivers without UL hold 12.
        self.assertEqual((dynamic.MAX_LOADS, dynamic.LEGACY_LOADS), (26, 12))
        fs = stage(0)
        blob = dynamic.encode([stage(dynamic.MAX_LOADS), fs], [dynamic.FORMATS[1]], [15], 1, 1, 1, 0x2f3, 0)
        # ISR1, the 10-byte CORE header, then the vertex stage, whose 83-byte
        # header ends in u8 load_count.
        self.assertEqual(blob[:4], b"ISR1")
        self.assertEqual(blob[4 + 10 + 82], dynamic.MAX_LOADS)
        self.assertIn(pack("<HHBI", 50, 2, 0, 100), blob)
        with self.assertRaisesRegex(ValueError, "native stage limits"):
            dynamic.encode([stage(dynamic.MAX_LOADS + 1), fs], [dynamic.FORMATS[1]], [15], 1, 1, 1, 0x2f3, 0)
        # More than twelve loads answer only a driver that names UL.
        accept = self.root / "1.accept"
        accept.write_bytes(b"ISR1 ISR2 01 L2 FZ RC UL")
        dynamic.check_loads([stage(dynamic.MAX_LOADS), fs], dynamic.accepted(accept))
        for text in (b"ISR1 ISR2 01 L2 FZ RC", b"ISR1 ISR2 01 L2 FZ RC LU", None):
            if text is None:
                accept.unlink()
            else:
                accept.write_bytes(text)
            with self.subTest(accept=text):
                dynamic.check_loads([stage(dynamic.LEGACY_LOADS), fs], dynamic.accepted(accept))
                with self.assertRaisesRegex(ValueError, r"accepts 12 uniform loads a stage, worker emits 13 \(UL\)"):
                    dynamic.check_loads([fs, stage(dynamic.LEGACY_LOADS + 1)], dynamic.accepted(accept))

    def test_load_data_past_the_literal(self):
        def stage(loads, count):
            return dict(digest='"' + "0" * 64 + '"', size=2, entry=0, pre_size=0, live="UINT64_C(0x0)",
                        uniforms=512, textures=0, samplers=0, first=0, gprs=2, pre_gprs=0,
                        scratch=0, pre_scratch=0, staging=0, pre_staging=0, ptr_base=0, ptr_count=0,
                        pointers="{0}", load_count=count, constants="{0}", constant_count=0,
                        loads="{" + ", ".join(loads) + "}" if loads else "{{0}}")

        def literal(start, data):
            return (f"{{.start = {start}, .count = {len(data) // 2}, .binding = 255, "
                    f".literal = {{{', '.join(map(str, data))}}}}}")

        def constant(start, data):
            return (f"{{.start = {start}, .count = 4, .binding = {dynamic.CONSTANT_DATA}, "
                    f".offset = {len(data)}, .literal = {{{', '.join(map(str, data))}}}}}")

        self.assertEqual((dynamic.MAX_LOAD_DATA, dynamic.LEGACY_LOAD_DATA), (65536, 128))
        fs = stage([], 0)
        big = bytes(range(256)) * 4  # the whole 512-half uniform file
        data = bytes((7 * i) & 0xff for i in range(dynamic.MAX_LOAD_DATA))
        vs = stage([literal(0, big)], 1)
        blob = dynamic.encode([vs, fs], [dynamic.FORMATS[1]], [15], 1, 1, 1, 0x2f3, 0)
        self.assertIn(pack("<HHBI", 0, 512, 255, 0) + big, blob)
        self.assertEqual(dynamic.load_data(vs), 1024)
        cs = stage([constant(0, data)], 1)
        cs["uniforms"] = 4
        blob = dynamic.encode([cs, fs], [dynamic.FORMATS[1]], [15], 1, 1, 1, 0x2f3, 0)
        self.assertIn(pack("<HHBI", 0, 4, dynamic.CONSTANT_DATA, len(data)) + data, blob)
        for bad in (stage([literal(0, big + b"\0\0")], 1),
                    stage([constant(0, data + bytes(4))], 1), stage([constant(0, bytes(6))], 1)):
            with self.subTest(load=bad["loads"][:60]), self.assertRaisesRegex(ValueError, "invalid load source"):
                dynamic.encode([bad, fs], [dynamic.FORMATS[1]], [15], 1, 1, 1, 0x2f3, 0)
        # Past 128 bytes only for a driver that names LD.
        accept = self.root / "1.accept"
        small, large = stage([constant(0, bytes(128))], 1), stage([constant(0, bytes(132))], 1)
        accept.write_bytes(b"ISR1 ISR2 01 L2 FZ RC UL LD")
        dynamic.check_load_data([large, stage([literal(8, big[:140])], 1)], dynamic.accepted(accept))
        for text in (b"ISR1 ISR2 01 L2 FZ RC UL", None):
            if text is None:
                accept.unlink()
            else:
                accept.write_bytes(text)
            with self.subTest(accept=text):
                dynamic.check_load_data([small, fs], dynamic.accepted(accept))
                with self.assertRaisesRegex(ValueError, r"accepts 128 bytes of load data, worker emits 132 \(LD\)"):
                    dynamic.check_load_data([fs, large], dynamic.accepted(accept))
                with self.assertRaisesRegex(ValueError, r"worker emits 140 \(LD\)"):
                    dynamic.check_load_data([stage([literal(8, big[:140])], 1)], dynamic.accepted(accept))

    def test_preamble_record(self):
        stage = dict(digest='"' + "0" * 64 + '"', size=4, entry=2, pre_size=2, live="UINT64_C(0x0)",
                     uniforms=96, textures=0, samplers=0, first=0, gprs=2, pre_gprs=1,
                     scratch=0, pre_scratch=0, staging=0, pre_staging=0, ptr_base=0, ptr_count=21,
                     pointers="{" + ", ".join(["255"] * 20 + ["254"]) + "}", load_count=0,
                     constants="{0}", constant_count=0, loads="{{0}}")
        # The fragment constant program reads the call record pointer, u80..83.
        fs = dict(stage, live_high=[0xf << 16, 0, 0, 0, 0, 0, 0])
        records = dynamic.preamble([stage, fs])
        self.assertEqual(records, [(dynamic.PREAMBLE, bytes(56) + pack("<7Q", 0xf << 16, *[0] * 6))])
        blob = dynamic.encode([stage, fs], [dynamic.FORMATS[1]], [15], 1, 0, 1, 0x2f3, 0, records)
        self.assertEqual(blob[:5], b"ISR2\x02")
        self.assertEqual(dynamic.preamble([stage, stage]), [])
        for specs, recs, error in (([stage, fs], [], "PREAMBLE"),
                                   ([stage, dict(fs, live_high=[1 << 40] + [0] * 6)], None, "unbound"),
                                   ([stage, dict(fs, pre_size=0, entry=0)], None, "limits|unbound"),
                                   ([stage, dict(fs, live_high=[1])], records, "preamble inputs")):
            with self.subTest(error=error), self.assertRaisesRegex(ValueError, error):
                recs = dynamic.preamble(specs) if recs is None else recs
                dynamic.encode(specs, [dynamic.FORMATS[1]], [15], 1, 0, 1, 0x2f3, 0, recs)
        # Only a driver that names the record takes it.
        accept = self.root / "1.accept"
        accept.write_bytes(b"ISR1 ISR2 01 L2 FZ RC")
        with self.assertRaisesRegex(ValueError, "worker emits 38"):
            dynamic.check_accepted(blob, dynamic.accepted(accept))
        accept.write_bytes(b"ISR1 ISR2 01 38 L2 FZ RC")
        dynamic.check_accepted(blob, dynamic.accepted(accept))

    def test_texture_index_load(self):
        stage = dict(digest='"' + "0" * 64 + '"', size=2, entry=0, pre_size=0, live="UINT64_C(0x0)",
                     uniforms=8, textures=0x21, samplers=0, first=0, gprs=2, pre_gprs=0,
                     scratch=0, pre_scratch=0, staging=0, pre_staging=0, ptr_base=0, ptr_count=0,
                     pointers="{0}", load_count=1, constants="{0}", constant_count=0,
                     loads="{{.start = 4, .count = 4, .binding = 254, .literal = {1, 255}}}")
        vs = dict(stage, textures=0, load_count=0, loads="{{0}}")
        blob = dynamic.encode([vs, stage], [dynamic.FORMATS[1]], [15], 1, 0, 1, 0x2f3, 0)
        self.assertTrue(blob.endswith(pack("<HHBI", 4, 4, 254, 0) + bytes([1, 255])))
        for loads in ("{{.start = 4, .count = 4, .binding = 254, .literal = {2, 255}}}",
                      "{{.start = 4, .count = 3, .binding = 254, .literal = {1}}}",
                      "{{.start = 4, .count = 4, .binding = 254, .literal = {1, 255, 0}}}"):
            with self.subTest(loads=loads), self.assertRaises(ValueError):
                dynamic.encode([vs, dict(stage, loads=loads)], [dynamic.FORMATS[1]], [15], 1, 0, 1, 0x2f3, 0)

    def test_call_context_is_no_info_heap_read(self):
        import bindings
        import recipes
        context = [{"slot": source, "start_halfs": offset // 2, "flags": 0,
                    "call": "record" if source == bindings.CALL_RECORD else "zero"}
                   for offset, source in sorted(bindings.CALL_CONTEXT["fragment"].items())]
        self.assertIn(51, [e["slot"] for e in context])
        self.assertFalse(recipes.uses_info_heap(context, None))
        # A read of the heap beside the context still counts, and stage() refuses the pair.
        self.assertTrue(recipes.uses_info_heap(context + [{"slot": 51, "start_halfs": 96, "flags": 0}], None))

    def test_argument_heaps_and_limits(self):
        stage = dict(digest='"' + "0" * 64 + '"', size=2, entry=0, pre_size=0, live="UINT64_C(0x0)",
                     uniforms=24, textures=0x2, samplers=0x8, first=0, gprs=2, pre_gprs=0,
                     scratch=0, pre_scratch=0, staging=0, pre_staging=0, ptr_base=0, ptr_count=3,
                     pointers="{47, 52, 0}", load_count=2, constants="{0}", constant_count=0,
                     loads="{{.start = 12, .count = 8, .binding = 240, .literal = {64, 255, 0, 255}}, "
                           "{.start = 20, .count = 4, .binding = 241, .offset = 8, .literal = {0, 0, 128, 63, 0, 0, 0, 64}}}")
        vs = dict(stage, textures=0, samplers=0, ptr_count=0, pointers="{0}", load_count=0, loads="{{0}}",
                  uniforms=4)
        def pair(fs, records=None, buffers=1):
            specs = [vs, fs]
            return dynamic.encode(specs, [dynamic.FORMATS[1]], [15], 1, buffers, 1, 0x2f3, 0,
                                  dynamic.arguments(specs) if records is None else records)
        blob = pair(stage)
        self.assertTrue(blob.endswith(pack("<BH", dynamic.ARGUMENTS, 3) + bytes([1, 0, 3])))
        self.assertIn(pack("<HHBI", 12, 8, 240, 0) + bytes([64, 255, 0, 255]), blob)
        self.assertIn(pack("<HHBI", 20, 4, 241, 8) + bytes([0, 0, 128, 63, 0, 0, 0, 64]), blob)
        bad = [dict(stage, loads=stage["loads"].replace("{64, 255, 0, 255}", "{65, 255, 0, 255}")),
               dict(stage, loads=stage["loads"].replace("{64, 255, 0, 255}", "{1, 255, 0, 255}")),
               dict(stage, loads=stage["loads"].replace(".offset = 8", ".offset = 6"))]
        for fs in bad:
            with self.subTest(loads=fs["loads"]), self.assertRaises(ValueError):
                pair(fs)
        indexed = dict(stage, pointers="{47, 51, 53}", load_count=1,
                       loads="{{.start = 12, .count = 4, .binding = 254, .literal = {0, 255}}}")
        image = pair(indexed)
        self.assertTrue(image.endswith(pack("<BH", dynamic.ARGUMENTS, 3) + bytes([1, 0, 5])))
        forms = {"ISR2", "IH"}
        tags = {dynamic.CORE, dynamic.ARGUMENTS}
        dynamic.check_accepted(image, (forms, tags))
        with self.assertRaisesRegex(ValueError, "information heap"):
            dynamic.check_accepted(image, ({"ISR2"}, tags))
        for bad in (dict(indexed, pointers="{49, 51, 53}"), dict(indexed, pointers="{47, 51, 0}"),
                    dict(indexed, textures=3), dict(indexed, textures=0),
                    dict(indexed, loads=indexed["loads"].replace("254", "240"))):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                pair(bad)
        with self.assertRaises(ValueError):
            pair(indexed, [(dynamic.ARGUMENTS, bytes([1, 0, 1]))])
        # The heaps and record ARGUMENTS come together.
        for records in ([], [(dynamic.ARGUMENTS, bytes([1, 0, 1]))]):
            with self.subTest(records=records), self.assertRaises(ValueError):
                pair(stage, records)
        # Metal's per-stage limits: 31 textures and 16 samplers, 64 resource words in all.
        plain = dict(stage, ptr_count=2, pointers="{49, 53}", load_count=0, loads="{{0}}",
                     textures=0x7fffffff, samplers=0xffff)
        self.assertIn(pair(plain)[:4], (b"ISR1", b"ISR2"))
        with self.assertRaises(ValueError):
            pair(dict(plain, samplers=0x1ffff))
        heavy = dict(plain, first=0)
        with self.assertRaises(ValueError):
            dynamic.encode([dict(heavy, ptr_count=1, pointers="{49}", samplers=0), dict(heavy, first=31)],
                           [dynamic.FORMATS[1]], [15], 1, 1, 1, 0x2f3, 0)
        # Past 16 IDs textures take 4 bytes and samplers stay whole: a fragment at
        # Metal limits takes 252 of the 256 push bytes, so a vertex texture and
        # sampler beside it do not fit.
        self.assertEqual(dynamic.push_bytes([vs, plain]), 252)
        self.assertEqual(dynamic.push_bytes([dict(vs, textures=1, samplers=1),
                                             dict(plain, textures=0xffff, samplers=7)]), 100)
        self.assertEqual(dynamic.push_bytes([vs, dict(plain, textures=0xffff, samplers=0)]), 128)
        with self.assertRaisesRegex(ValueError, "push window"):
            dynamic.encode([dict(plain, textures=1, samplers=1), dict(plain, first=2)],
                           [dynamic.FORMATS[1]], [15], 1, 1, 1, 0x2f3, 0)

    def test_attachment_alignment_and_empty_replay(self):
        for primary, expected in [("R16Float", [0, 2]), ("R8Unorm", [4, 0]), ("BGRA8Unorm", [4, 0]),
                                  ("RGB10A2Unorm", [0, 4]), ("RGBA16Float", [0, 8])]:
            formats = [FORMATS[primary], FORMATS["RG16Float"]]
            order = sorted(range(2), key=lambda i: -formats[i][0])
            self.assertEqual(offsets(formats, order), expected)
        with self.assertRaises(ValueError):
            encode(self.root)
