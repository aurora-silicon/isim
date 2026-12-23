"""Tile render pipelines (tile.py): requests, capture, records and refusals. CPU only, synthetic data."""
from pathlib import Path
import re
import struct
from tempfile import TemporaryDirectory
import unittest
from unittest import mock

from batch import EMPTY_CONSTANTS
from bindings import FRAGMENT_MEMORY, decode, launch_layout
from dynamic import DISPATCH, WRITES_MEMORY
from extract import CHIPS
from linkage import tile_linkage
from recipes import fragment_writes
import tile
from test_bindings import flatbuffer
from test_linkage import interface

ACCEPT = "ISR1 ISR2 01 03 10 11 12 13 14 20 21 30 31 38 39 L2 FZ FW"
TEXT = 'tile colors ["0:BGRA8Unorm"] samples 1 matches 1\ntile: tile_rewrite\n'
SHADER = {0: 4, 26: [{0: b"agc.main.constant_program", 2: 1, 3: []}], 38: 368}


def macho(sections, filetype=13, chip="g15s"):
    """A thin GPU Mach-O with one LC_SEGMENT_64 holding (section name, bytes) in __TEXT."""
    size = 72 + 80 * len(sections)
    at = 32 + size
    data = struct.pack("<8I", 0xFEEDFACF, 0x1000013, CHIPS[chip], filetype, 1, size, 0, 0)
    data += struct.pack("<II16s4Q2i2I", 25, size, b"__TEXT", 0, 0, at, 0, 7, 5, len(sections), 0)
    body = b""
    for name, payload in sections:
        data += struct.pack("<16s16sQQ8I", name, b"__TEXT", 0, len(payload), at + len(body), 0, 0, 0, 0, 0, 0, 0)
        body += payload
    return data + body


class RequestTests(unittest.TestCase):
    def test_parse(self):
        self.assertEqual(tile.parse(TEXT), (["0:BGRA8Unorm"], 1, True, "tile_rewrite"))
        self.assertEqual(tile.parse('tile colors [] samples 4 matches 0\ntile: t\n'), ([], 4, False, "t"))
        for bad in ('tile colors ["0:BGRA8Unorm"] samples 1 matches 1\n',
                    'tile colors ["0:BGRA8Unorm"] samples 1 matches 2\ntile: t\n',
                    'tile colors {"a": 1} samples 1 matches 1\ntile: t\n',
                    'tile colors [1] samples 1 matches 1\ntile: t\n',
                    'tile colors [] samples 1 matches 1\ntile: 9t\n',
                    'tile colors [] samples 1 matches 1\ntile: t\nfrag: f\n',
                    'colors [] samples 1 matches 1\ntile: t\n'):
            with self.subTest(bad=bad), self.assertRaisesRegex(ValueError, "invalid tile request"):
                tile.parse(bad)

    def capture(self, text=TEXT, accept=ACCEPT, extra=False, chip=None, helper=False):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        capture = Path(tmp.name) / "capture"
        capture.mkdir()
        (capture / "1.txt").write_text(text)
        if accept is not None:
            (capture / "1.accept").write_text(accept)
        (capture / "1-vert.metallib").write_bytes(b"TILE")
        if extra:
            (capture / "1-frag.metallib").write_bytes(b"MORE")
        if helper:
            (capture / "1.helper").touch()
        tile.capture(capture, vertex=lambda work, source: source.encode(), chip=chip)
        return capture

    def test_capture_is_a_render_form(self):
        # The tile function becomes the fragment, the worker's vertex function the vertex stage.
        capture = self.capture()
        self.assertEqual((capture / "1-frag.metallib").read_bytes(), b"TILE")
        self.assertEqual((capture / "1-vert.metallib").read_text(), tile.VERTEX_SOURCE)
        self.assertEqual((capture / "1.txt").read_text().splitlines(),
                         ['colors ["0:BGRA8Unorm"] depth 0 stencil 0 samples 1 topo 3 vd 0 layouts 0 attrs 0 '
                          'a2c 0 a2o 0 raster 1', "vert: isim_tile_vertex", "frag: tile_rewrite"])
        self.assertEqual(tile.options(capture / "1.tile"), {"matches": True})
        capture = self.capture(TEXT.replace("matches 1", "matches 0"))
        self.assertEqual(tile.options(capture / "1.tile"), {"matches": False})

    def test_linked_once_the_linker_has_made_both_libraries(self):
        path = self.capture("tile colors [] samples 1 matches 1\ntile: t\n") / "1.txt"
        path.with_suffix(".state").write_text(f"[{', '.join(['None'] * 8)}]\nNone\n{EMPTY_CONSTANTS}\n"
                                              f"Some({EMPTY_CONSTANTS})\n")
        runs = ("metallib", "applegpu-nt") * 2
        for fails in range(4):
            row, ran = {"linked": False}, []

            def tool(directory, name, *args):
                ran.append(name)
                if len(ran) > fails:
                    raise ValueError("stop")

            with (self.subTest(fails=runs[fails]), mock.patch("batch.tool", tool), TemporaryDirectory() as out,
                  mock.patch("batch.air", lambda *_: b"AIR"), mock.patch("batch.function_air", lambda *_: b"AIR"),
                  self.assertRaisesRegex(ValueError, "stop")):
                tile.compile_one(path, "g17s", Path(out), row, "mesa")
            self.assertEqual((ran, row["linked"]), (list(runs[:fails + 1]), fails == 3))

    def test_strip_requires_chip_and_driver_support(self):
        for chip, accept, strip in (("g15s", ACCEPT, False), ("g17s", ACCEPT + " TQ", False),
                                    ("g17s", ACCEPT + " TQ3", False), ("g17s", ACCEPT + " TQ TQ3", True),
                                    ("g16g", ACCEPT + " TQ TQ3", True), ("g17p", ACCEPT + " TQ TQ3", True),
                                    ("g16g", ACCEPT + " TQ", False), ("g17p", ACCEPT + " TQ", False),
                                    ("g15s", ACCEPT + " TQ", True)):
            with self.subTest(chip=chip, accept=accept):
                path = self.capture(chip=chip, accept=accept)
                opts = tile.options(path / "1.tile")
                self.assertEqual((path / "1-vert.metallib").read_text(), tile.STRIP_SOURCE if strip else tile.VERTEX_SOURCE)
                self.assertEqual(tile.dispatch_record(opts), bytes([2 if strip else 1, 1]))
        with self.assertRaisesRegex(ValueError, "TQ"):
            tile.check_dispatch((frozenset({"ISR2"}), frozenset({0x14})), True)
        with self.assertRaisesRegex(ValueError, "TQ3"):
            tile.check_dispatch((frozenset({"ISR2", "TQ"}), frozenset({0x14})), True, "g17s")
        for chip in ("g15s", "g16g", "g17p", "g17s"):
            tile.check_dispatch((frozenset({"ISR2", "TQ", "TQ3"}), frozenset({0x14})), True, chip)
        self.assertEqual(tile.dispatch_record({"matches": False, "strip": True}), bytes([2, 0]))

    def test_capture_refusals(self):
        for kwargs, why in ((dict(accept=ACCEPT.replace(" 14", "")), r"no tile dispatch \(ISR2 record 14\)"),
                            (dict(accept=None), "no tile dispatch"),
                            (dict(text=TEXT.replace("samples 1", "samples 3")), "rasterSampleCount 3$"),
                            (dict(text=TEXT.replace("samples 1", "samples 4")), r"rasterSampleCount 4: .* \(TMS\)"),
                            (dict(extra=True), "carries one library")):
            with self.subTest(kwargs=kwargs), self.assertRaisesRegex(ValueError, why):
                self.capture(**kwargs)

    def test_several_samples(self):
        # The triangle, cut outside the pass (TM1), runs the function once in each pixel. An older driver's would run it twice in some.
        whole = ACCEPT + " TQ TQ3 TC TR TMS"
        for chip in ("g15s", "g16g", "g17p", "g17s"):
            for samples in (2, 4, 8):
                for text in (TEXT, TEXT.replace("matches 1", "matches 0")):
                    with self.subTest(chip=chip, samples=samples, text=text), \
                            self.assertRaisesRegex(ValueError, "without a threadgroup barrier .* would run twice"):
                        self.capture(text.replace("samples 1", f"samples {samples}"), whole, chip=chip)
                    path = self.capture(text.replace("samples 1", f"samples {samples}"), whole + " TM1", chip=chip)
                    with self.subTest(chip=chip, samples=samples, text=text, once=True):
                        self.assertEqual((path / "1-vert.metallib").read_text(), tile.VERTEX_SOURCE)
                        self.assertIn(f" samples {samples} topo 3 ", (path / "1.txt").read_text().splitlines()[0])
                        opts = tile.options(path / "1.tile")
                        self.assertEqual(opts, {"matches": text == TEXT, "plain": True})
                        self.assertEqual(tile.dispatch_record(opts), bytes([1, text == TEXT]))
            self.assertEqual(tile.options(self.capture(accept=whole, chip=chip) / "1.tile"),
                             {"matches": True, "strip": True, "plain": True})
            # A driver that names TMS without what comes with it: tile_air.py has not looked at the function.
            for lost in ("TQ", "TC", "TR", "TMS"):
                accept = " ".join(t for t in whole.split() if t != lost)
                with self.subTest(chip=chip, lost=lost), self.assertRaisesRegex(ValueError, r"\(TMS\)"):
                    self.capture(TEXT.replace("samples 1", "samples 4"), accept + " TM1", chip=chip)

    def test_every_layer(self):
        # The driver draws an instance for each layer of the pass, which the vertex function puts there.
        whole = ACCEPT + " TQ TQ3 TC TR TMS TLA TM1"
        for chip in ("g15s", "g16g", "g17p", "g17s"):
            for samples, strip, helper in ((1, True, False), (1, True, True), (4, False, False), (4, False, True)):
                path = self.capture(TEXT.replace("samples 1", f"samples {samples}"), whole, chip=chip, helper=helper)
                with self.subTest(chip=chip, samples=samples, helper=helper):
                    source = (path / "1-vert.metallib").read_text()
                    self.assertIn("uint layer [[render_target_array_index]]; };", source)
                    self.assertIn("return V{float4(" + ("(id & 1u)" if strip else "id == 1"), source)
                    self.assertIn(", 0.0f, 1.0f), layer};", source)
                    self.assertTrue((path / "1.txt").read_text().splitlines()[0].endswith(" raster 1 view 1 layered 1"))
                    opts = tile.options(path / "1.tile")
                    self.assertEqual(opts, {"matches": True, "helper" if helper else "plain": True, "layered": True} | ({"strip": True} if strip else {}))
                    self.assertEqual(tile.dispatch_record(opts), bytes([2 if strip else 1, 7 if helper else 5]))
            for lost in ("TQ", "TC", "TR", "TLA"):
                accept = " ".join(t for t in whole.split() if t != lost)
                self.assertNotIn("layer", (self.capture(accept=accept, chip=chip) / "1-vert.metallib").read_text())
        self.assertEqual(tile.dispatch_record({"matches": True, "strip": True, "helper": True, "layered": True}), b"\x02\x07")

    def test_barrier_geometry(self):
        # A driver names one geometry for tile functions with barriers, beside the strip of its chip.
        for chip, accept, local in (("g15s", ACCEPT + " TQ TG1", 1), ("g15s", ACCEPT + " TQ TG2", 2),
                                    ("g15s", ACCEPT + " TQ", 0), ("g15s", ACCEPT + " TG1", 0),
                                    ("g15s", ACCEPT + " TQ TG1 TG2", 0), ("g15s", ACCEPT + " TQ TG3", 0),
                                    ("g17s", ACCEPT + " TQ TQ3 TG1", 1), ("g17s", ACCEPT + " TQ TQ3 TG2", 2),
                                    ("g17s", ACCEPT + " TQ TG1", 0), ("g17s", ACCEPT + " TQ3 TG1", 0),
                                    ("g17s", ACCEPT + " TQ TQ3 TG1 TG2", 0), ("g17s", ACCEPT + " TQ TQ3", 0),
                                    ("g16g", ACCEPT + " TQ TQ3 TG1", 1), ("g17p", ACCEPT + " TQ TQ3 TG2", 2),
                                    ("g16g", ACCEPT + " TQ TG1", 0), ("g17p", ACCEPT + " TQ TG2", 0)):
            with self.subTest(chip=chip, accept=accept):
                path = self.capture(chip=chip, accept=accept)
                opts = tile.options(path / "1.tile")
                self.assertEqual(opts.get("local", 0), local)
                # Other tile functions keep the strip; the triangle waits beside it.
                if local:
                    self.assertEqual((path / "1-vert.metallib").read_text(), tile.STRIP_SOURCE)
                    self.assertEqual(tile.dispatch_record(opts), b"\x02\x01")
                self.assertEqual((path / "1-local.metallib").exists(), local == 1)
                if local == 1:
                    self.assertEqual((path / "1-local.metallib").read_text(), tile.VERTEX_SOURCE)

    def test_what_apples_compiler_hears(self):
        # threadgroupSizeMatchesTileSize as the app set it with one sample a pixel; with several the draw covers the tile.
        for samples, matches, says in ((1, True, True), (1, False, False), (4, True, True), (4, False, True)):
            pipeline = {"fragment_function": "t", "vertex_function": "v", "color_attachments": [{"pixel_format": "BGRA8Unorm"}],
                        "raster_sample_count": samples}
            with self.subTest(samples=samples, matches=matches), mock.patch("batch.compiler_pipeline", lambda p: p), \
                    mock.patch("batch.render_script", lambda p, _: p):
                script = tile.scripts(pipeline, {"matches": matches})["tile"]["pipelines"]["tile_render_pipelines"][0]
                self.assertEqual((script["raster_sample_count"], script["threadgroup_size_matches_tile_size"]), (samples, says))

    def test_options(self):
        with TemporaryDirectory() as tmp:
            path = Path(tmp) / "1.tile"
            for bad in ('{"matches": true, "strip": 1}', '{"matches": true, "strip": false}',
                        '{"matches": 1}', '{"matches": true, "x": 0}', "{}",
                        '{"matches": true, "strip": true, "local": 0}', '{"matches": true, "strip": true, "local": 3}',
                        '{"matches": true, "layered": true}', '{"matches": true, "plain": true, "layered": 1}',
                        '{"matches": true, "strip": true, "local": 1, "layered": true}',
                        '{"matches": true, "strip": true, "local": true}', '{"matches": true, "local": 1}'):
                path.write_text(bad)
                with self.subTest(bad=bad), self.assertRaisesRegex(ValueError, "invalid tile marker"):
                    tile.options(path)


class RecordTests(unittest.TestCase):
    def test_dispatch_record(self):
        # Record DISPATCH: version 1, flag 1 = threadgroupSizeMatchesTileSize.
        self.assertEqual(DISPATCH, 0x14)
        self.assertEqual(tile.dispatch_record({"matches": True}), b"\x01\x01")
        self.assertEqual(tile.dispatch_record({"matches": False}), b"\x01\x00")
        tile.check_dispatch((frozenset({"ISR2"}), frozenset({0x13, 0x14})))
        with self.assertRaisesRegex(ValueError, r"ISR2 record 14"):
            tile.check_dispatch((frozenset({"ISR2"}), frozenset({0x13})))

    def test_barrier_dispatch_record(self):
        # Version 4: flags (always the matching tile), geometry, threadgroup argument or 255.
        for local in (1, 2):
            opts = {"matches": True, "strip": True, "local": local}
            for slot in (0, 30, 255):
                self.assertEqual(tile.dispatch_record(opts, [local, slot]), bytes([4, 1, local, slot]))
            for bad in ([3 - local, 0], [local, 31], [local, 254], [local, -1], [0, 0]):
                with self.subTest(bad=bad), self.assertRaisesRegex(ValueError, "invalid tile dispatch"):
                    tile.dispatch_record(opts, bad)
            with self.assertRaisesRegex(ValueError, "invalid tile dispatch"):
                tile.dispatch_record(opts | {"matches": False}, [local, 0])
        with self.assertRaisesRegex(ValueError, "invalid tile dispatch"):
            tile.dispatch_record({"matches": True, "strip": True}, [2, 0])

    def test_threadgroup_argument(self):
        ld = flatbuffer({0: {2: b"tile", 7: b"sum"}})

        def slot(constants, count=1, **fields):
            fields = {int(k[1:]): v for k, v in fields.items()}
            md = flatbuffer({0: {**SHADER, 1: 4, 2: [{0: 0, 2: count}], 10: constants, **fields}})
            return tile.check_program({"GPU_METADATA": md, "GPU_LD_MD": ld}, "sum", 1)

        self.assertEqual(slot([{0: 43}], f18=1), 0)
        self.assertEqual(slot([{0: 43}], f18=1, f32=1), 0)
        self.assertEqual(slot([{0: 43, 1: 30}], f18=1, f32=3, f33=1), 30)
        for fields in ({}, {"f32": 1}, {"f18": 2}, {"f18": 1, "f32": 2}, {"f18": 1, "f32": 3},
                       {"f18": 1, "f32": 1, "f33": 1}, {"f18": 2, "f32": 1}):
            with self.subTest(fields=fields), self.assertRaisesRegex(ValueError, "beside threadgroup memory"):
                slot([{0: 43}], **fields)
        with self.assertRaisesRegex(ValueError, r"2 threadgroup arguments, slots \[0, 1\]"):
            slot([{0: 43}, {0: 43, 1: 1, 2: 2}], 3, f18=1, f32=1)
        # Without an argument the fields of one stay refused.
        plain = {"GPU_METADATA": flatbuffer({0: SHADER}), "GPU_LD_MD": ld}
        self.assertIsNone(tile.check_program(plain, "sum", 1))
        for field in tile.THREADGROUP_FIELDS:
            with self.subTest(field=field), self.assertRaisesRegex(ValueError, rf"fields \[{field}\]"):
                tile.check_program({"GPU_METADATA": flatbuffer({0: {**SHADER, field: 1}})}, "sum", 1)

    def test_threadgroup_memory_is_refused(self):
        tile.check_program({"GPU_METADATA": flatbuffer({0: {38: 368, 10: [{0: 93, 1: 5}]}})}, "f")
        for field in tile.THREADGROUP_FIELDS:
            with self.subTest(field=field), self.assertRaisesRegex(ValueError, rf"fields \[{field}\]"):
                tile.check_program({"GPU_METADATA": flatbuffer({0: {field: 1}})}, "f")

    def test_threadgroup_variables_are_refused(self):
        # A function's own threadgroup variable leaves no driver constant: only its instructions show it.
        main = b"\x06\x00" * 2
        parts = {"GPU_LD_MD": flatbuffer({0: {6: 0, 2: b"tile"}}), None: main}

        def own(chip, name, barriers=False):
            ops = [(0, 0, "nop", 2, []), (2, 0, name, 2, [])]
            with (mock.patch.object(tile, "extract", lambda data, chip, stage, key=None: parts[key]),
                  mock.patch.object(tile, "macho_section", lambda data, *_: (0, 0, len(data))),
                  mock.patch("relocate.isa", lambda *_: (None, None)),
                  mock.patch("relocate.instructions", lambda *_: ops)):
                tile.own_pixels(main, chip, None, barriers)

        for chip in ("g15s", "g17s"):
            for name in ("ldtg", "sttg", "atomictg"):
                with self.subTest(chip=chip, name=name), self.assertRaisesRegex(ValueError, "variables of its own"):
                    own(chip, name)
            with self.assertRaisesRegex(ValueError, "with a threadgroup barrier"):
                own(chip, "barrier")
            # The next check is the pixel protocol's: device memory and DISPATCH v4 get that far.
            for args in (("stdev",), ("sttg", True)):
                with self.subTest(chip=chip, args=args), self.assertRaisesRegex(ValueError, "pixel protocol"):
                    own(chip, *args)

    def test_threadgroup_offset_uses_dma_destination(self):
        md = flatbuffer({0: {**SHADER, 1: 4, 2: [{0: 3, 2: 2}, {0: 0, 2: 1, 3: 2}],
                            3: 8, 4: [{0: 5, 1: 0, 3: 1}], 10: [{0: 43}], 18: 1, 32: 1}})
        ld = flatbuffer({0: {2: b"tile", 7: b"sum"}})
        plan = decode(md, ld, "fragment", "sum", tile=True)
        self.assertEqual(plan["ranges"], [dict(start_halfs=4, size_halfs=2, threadgroup_offset=0)])
        self.assertEqual(plan["pointers"], [dict(start_halfs=0, slot=0, flags=1)])
        with self.assertRaisesRegex(ValueError, r"tile threadgroup memory .*constant 43.*slot, uniform half.*\(0, 4\)"):
            tile.check_program({"GPU_METADATA": md, "GPU_LD_MD": ld}, "sum")
        with self.assertRaisesRegex(ValueError, f"^{FRAGMENT_MEMORY}$"):
            decode(md, flatbuffer({0: {2: b"fragment", 7: b"sum"}}), "fragment", "sum")

    def test_threadgroup_offset_padding(self):
        constants = [{0: 43, 1: 7}, {0: 43, 1: 2, 2: 2}]
        fields = {**SHADER, 1: 4, 2: [{0: 0, 2: 3}], 10: constants}
        ld = flatbuffer({0: {2: b"tile", 7: b"pair"}})

        def plan(edits):
            return decode(flatbuffer({0: fields | edits}), ld, "fragment", "pair", tile=True)

        self.assertEqual(plan({})["ranges"], [dict(start_halfs=0, size_halfs=2, threadgroup_offset=7),
                                              dict(start_halfs=4, size_halfs=2, threadgroup_offset=2)])
        for bad in ({1: 7}, {1: 31}, {2: 0}, {2: 1}, {2: 4}, {0: 93}, {3: 1}):
            with self.subTest(bad=bad), self.assertRaisesRegex(ValueError, "tile threadgroup argument"):
                plan({10: [constants[0], constants[1] | bad]})
        for ranges in ([], [{0: 0, 2: 2}], [{0: 0, 2: 4}], [{0: 0, 2: 3, 4: 1}],
                       [{0: 0, 2: 3, 1: 1}], [{0: 0, 2: 3}, {0: 5, 2: 1, 3: 1}]):
            with self.subTest(ranges=ranges), self.assertRaisesRegex(ValueError, "uniform range"):
                plan({2: ranges})
        with self.assertRaisesRegex(ValueError, "unnamed driver word"):
            plan({26: [{0: b"agc.main.constant_program", 3: [2]}]})

    def test_launch_layout(self):
        # Apple's tile program releases class 8; owning every class, it runs as release 0.
        md = {"GPU_METADATA": flatbuffer({0: {38: 368}}), "GPU_LD_MD": flatbuffer({1: {3: 4}}),
              "GPU_METADATA_2": flatbuffer({1: 0x100})}
        pipeline = {"color_attachments": [{"write_mask": 15}]}
        self.assertEqual(launch_layout(md, "fragment", pipeline, tile=True),
                         {"staging_bytes": 368, "pixel_release_mask": "0x0", "color_classes": 1})
        md["GPU_METADATA_2"] = flatbuffer({1: 0x2f0})
        with self.assertRaisesRegex(ValueError, "unexpected tile program pixel release 0x2f0"):
            launch_layout(md, "fragment", pipeline, tile=True)

    def test_memory_writes(self):
        # A storing tile program has no depth state: its stores are late (WRITES_MEMORY).
        stores = {"bindings": {"pointers": [{"flags": 1}]}}
        self.assertEqual(fragment_writes(stores, flatbuffer({0: {6: 64}}), False, tiled=True), WRITES_MEMORY)
        self.assertEqual(fragment_writes({"bindings": {"pointers": [{"flags": 0}]}}, flatbuffer({0: {6: 64}}),
                                         False, tiled=True), 0)
        with self.assertRaisesRegex(ValueError, "tile program with fragment depth state"):
            fragment_writes(stores, flatbuffer({0: {6: 64}, 2: {4: 0}}), False, tiled=True)

    def test_linkage(self):
        # Linkage version 2, position only: no coefficients, no bindings.
        vertex, _, _, arch = interface([])
        with TemporaryDirectory() as tmp:
            directory = Path(tmp)
            (directory / "g15s.vertex.GPU_LD_MD").write_bytes(flatbuffer({1: vertex}))
            (directory / "g15s.vertex.GPU_ARCH_LD_MD").write_bytes(flatbuffer({0: arch}))
            (directory / "g15s.vertex.GPU_METADATA").write_bytes(flatbuffer({0: SHADER}))
            (directory / "g15s.fragment.GPU_METADATA").write_bytes(flatbuffer({0: SHADER}))
            (directory / "g15s.fragment.GPU_LD_MD").write_bytes(flatbuffer({0: {6: 64}}))
            info, blob = tile_linkage(directory, "g15s")
            self.assertEqual(blob, bytes.fromhex("02000400000000"))
            self.assertEqual(info["remap"], {})
            with self.assertRaisesRegex(ValueError, "unexpected tile vertex outputs"):
                tile_linkage(directory, "g15s", True)
            # With the layer, in a word of its own.
            (directory / "g15s.vertex.GPU_LD_MD").write_bytes(flatbuffer({1: vertex | {3: 5}}))
            (directory / "g15s.vertex.GPU_ARCH_LD_MD").write_bytes(flatbuffer({0: arch | {1: 1}}))
            self.assertEqual(tile_linkage(directory, "g15s", True)[1], bytes.fromhex("02020500000000"))
            with self.assertRaisesRegex(ValueError, "unexpected tile vertex outputs"):
                tile_linkage(directory, "g15s")
            (directory / "g15s.vertex.GPU_LD_MD").write_bytes(flatbuffer({1: vertex}))
            (directory / "g15s.vertex.GPU_ARCH_LD_MD").write_bytes(flatbuffer({0: arch}))
            (directory / "g15s.fragment.GPU_LD_MD").write_bytes(flatbuffer({0: {6: 64}, 5: {2: []}}))
            with self.assertRaisesRegex(ValueError, "tile program reads varyings"):
                tile_linkage(directory, "g15s")


class MachOTests(unittest.TestCase):
    def test_as_fragment(self):
        data = macho([(b"__compute", b"\0" * 16)])
        out = tile.as_fragment(data, "g15s")
        self.assertEqual(len(out), len(data))
        self.assertEqual(tile.macho_section(out, 13, b"__fragment")[1:],
                         tile.macho_section(data, 13, b"__compute")[1:])
        with self.assertRaisesRegex(ValueError, "one '__compute'|one b'__compute'"):
            tile.macho_section(out, 13, b"__compute")

    def test_as_fragment_refusals(self):
        with self.assertRaisesRegex(ValueError, "already has a fragment section"):
            tile.as_fragment(macho([(b"__compute", b"\0" * 8), (b"__fragment", b"\0" * 8)]), "g15s")
        with self.assertRaisesRegex(ValueError, "wrong Mach-O type"):
            tile.as_fragment(macho([(b"__compute", b"\0" * 8)], filetype=1), "g15s")
        with self.assertRaisesRegex(ValueError, "wrong GPU"):
            tile.as_fragment(macho([(b"__compute", b"\0" * 8)], chip="g17p"), "g15s")



class ClientTests(unittest.TestCase):
    ROOT = Path(__file__).resolve().parents[3]

    def test_metalhostd_sends_what_mtlvk_reads(self):
        """TILE_RPS_NEW: {u64 id, u64 tile function, 8 x u32 colour pixel formats, u32 rasterSampleCount,
        u32 threadgroupSizeMatchesTileSize} from metalhostd, read in that order by conn.rs and conn/tile.rs"""
        src = (self.ROOT / "host/metalhostd/vkmtl.m").read_text()
        at = src.index("- (id<MTLRenderPipelineState>)newRenderPipelineStateWithTileDescriptor:")
        body = src[at:src.index("\n}\n", at)]
        self.assertEqual(re.findall(r"wb_(u64|u32)\(&b,", body), ["u64", "u64", "u32", "u32", "u32"])
        self.assertRegex(body, r"for \(int i = 0; i < 8; i\+\+\) \{[^}]*wb_u32\(&b,[^}]*\}\s*wb_u32\(&b,")
        self.assertIn("vk_call(VKMTL_TILE_RPS_NEW, b.p, (uint32_t)b.n,", body)
        conn = (self.ROOT / "linux/mtlvk/src/conn.rs").read_text()
        arm = conn[conn.index("            TILE_RPS_NEW => {"):]
        self.assertRegex(arm[:arm.index("\n            }\n")], r"let id = r\.u64\(\);\s*match self\.tile_rps_new\(id, &mut r\)")
        rs = (self.ROOT / "linux/mtlvk/src/conn/tile.rs").read_text()
        fn = rs[rs.index("fn tile_rps_new"):]
        self.assertRegex(fn[:fn.index("\n    }\n")],
                         r"let tf = r\.u64\(\);\s*let pixel_formats: Vec<u32> = \(0\.\.8\)\.map\(\|_\| r\.u32\(\)\)\.collect\(\);\s*"
                         r"let \(samples, matches\) = \(r\.u32\(\), r\.u32\(\)\);")


if __name__ == "__main__":
    unittest.main()
