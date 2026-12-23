"""mesh.py: the mesh/fragment link (version 2 blob) and the MSH1 trailer, on the interfaces measured from
Apple's compiler (mesh_tess.md)."""
import struct
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import mesh
import meshcull
from batch import EMPTY_CONSTANTS
from test_bindings import flatbuffer

ADDRESS = mesh.PRIMITIVE_ADDRESS
NONE = 0xFFFFFFFF


class Entry:
    def __init__(self, *values):
        self.values = values

    def scalar(self, index, size=4):
        return self.values[index]


class CF:
    """A fragment coefficient table: (kind, index, width, base) entries and the register count."""

    def __init__(self, entries):
        self.entries = [Entry(*e) for e in entries]
        self.count = sum(e[2] for e in entries)

    def tables(self, index):
        assert index == 2
        return self.entries

    def scalar(self, index, size=4):
        assert index == 0
        return self.count


INFO = dict(max_vertices=3, max_primitives=1, topology=2, words=5, object_bytes=96, primitive_bytes=16,
            field10=40, field11=40, field25=1, field28=16, shared=0)


class MeshLink(unittest.TestCase):
    def test_flat_record_only(self):
        # The suite seed: a per-primitive colour. The fragment reads the primitive coefficient and the
        # address word, then loads its record.
        outputs = [(ADDRESS, 0, 1), (b"generated(5colorDv4_f)", 2, 3)]
        blob = mesh.mesh_varyings(outputs, outputs, [NONE, 0, NONE], CF([(7, 0, 1, 0), (1, 1, 1, 1)]), 5)
        self.assertEqual(blob, bytes((2, 0, 5, 2, 2, 0xFF, 4, 0, 4)))

    def test_smooth_then_flat(self):
        # mesh2: smooth user(c), then the address word; W first in CF order.
        outputs = [(ADDRESS, 8, 1), (b"user(c)", 0, 0), (b"generated(2pcDv4_f)", 10, 3)]
        inputs = [(b"user(c)", 0, 0), (ADDRESS, 8, 1), (b"generated(2pcDv4_f)", 10, 3)]
        cf = CF([(1, 0, 4, 1), (0, 0, 1, 0), (7, 0, 1, 5), (1, 2, 1, 6)])
        blob = mesh.mesh_varyings(outputs, inputs, [0, NONE, 1, NONE], cf, 9)
        self.assertEqual(blob, bytes((2, 2, 9, 7, 3, 0, 3, 0xFF, 4, 1, 4)))

    def test_barycentric_weights(self):
        outputs = [(b"user(c)", 0, 0)]
        cf = CF([(0, 0, 1, 0), (1, 0, 4, 1), (8, 0, 2, 5), (8, 1, 2, 7)])
        self.assertEqual(mesh.mesh_varyings(outputs, outputs, [0, NONE, NONE], cf, 8),
                         bytes((2, 2, 8, 9, 3, 0, 3, 0xFE, 1, 0xFD, 9)))
        self.assertEqual(mesh.mesh_varyings([], [], [NONE], CF([(8, 0, 2, 0)]), 4), bytes((2, 0, 4, 2, 1, 0xFE, 1)))
        with self.assertRaisesRegex(ValueError, "unsupported coefficient binding"):
            mesh.mesh_varyings([], [], [NONE], CF([(8, 0, 2, 0), (8, 0, 2, 2)]), 4)

    def test_refuses_unpartitioned_outputs(self):
        outputs = [(b"tint", 0, 1), (b"shade", 8, 0)]
        cf = CF([(0, 0, 1, 0), (1, 0, 4, 1), (1, 1, 4, 5)])
        with self.assertRaisesRegex(ValueError, "partitioned"):
            mesh.mesh_varyings(outputs, outputs, [0, 1], cf, 12)

    def test_refuses_record_mismatch(self):
        outputs = [(ADDRESS, 0, 1), (b"generated(5colorDv4_f)", 2, 3)]
        inputs = [(ADDRESS, 0, 1), (b"generated(5colorDv4_f)", 4, 3)]
        with self.assertRaisesRegex(ValueError, "record layout"):
            mesh.mesh_varyings(outputs, inputs, [NONE, 0, NONE], CF([(7, 0, 1, 0), (1, 1, 1, 1)]), 5)

    def test_point_size_and_coordinate(self):
        # A smooth pair and the coordinate; the size is the ninth word, which no list names.
        outputs = [(b"user(c)", 0, 0)]
        cf = CF([(0, 0, 1, 0), (1, 0, 4, 1), (5, 0, 2, 5)])
        self.assertEqual(mesh.mesh_varyings(outputs, outputs, [0], cf, 9, True), bytes((2, 3, 9, 7, 2, 0, 3, 0xFC, 1)))
        self.assertEqual(mesh.mesh_varyings([], [], [], CF([(5, 0, 2, 0)]), 5, True), bytes((2, 1, 5, 2, 1, 0xFC, 1)))
        self.assertEqual(mesh.mesh_varyings([], [], [], CF([]), 5, True), bytes((2, 1, 5, 0, 0)))
        with self.assertRaisesRegex(ValueError, r"\[\[point_coord\]\] behind a mesh function that draws no points"):
            mesh.mesh_varyings([], [], [], CF([(5, 0, 2, 0)]), 4)
        for words in (8, 10):
            with self.assertRaises(ValueError):
                mesh.mesh_varyings(outputs, outputs, [0], cf, words, True)

    def test_clip_distance_words(self):
        # A smooth pair, a point size and three distances: words 6, then 7 to 9.
        outputs = [(b"user(c)", 0, 0)]
        cf = CF([(0, 0, 1, 0), (1, 0, 2, 1)])
        self.assertEqual(mesh.mesh_varyings(outputs, outputs, [0], cf, 10, True, 3), bytes((2, 19, 10, 3, 1, 0, 1, 3)))
        self.assertEqual(mesh.mesh_varyings(outputs, outputs, [0], cf, 9, False, 3), bytes((2, 18, 9, 3, 1, 0, 1, 3)))
        self.assertEqual(mesh.mesh_varyings([], [], [], None, 12, False, 8), bytes((2, 16, 12, 0, 0, 8)))
        self.assertEqual(mesh.mesh_varyings([], [], [], None, 4), bytes((2, 0, 4, 0, 0)))
        for words in (8, 10):
            with self.assertRaises(ValueError):
                mesh.mesh_varyings(outputs, outputs, [0], cf, words, False, 3)

    def test_layer_word(self):
        # Flag 4: one word between the point size and the distances, which the count of distances leaves out.
        outputs = [(b"user(c)", 0, 0)]
        cf = CF([(0, 0, 1, 0), (1, 0, 2, 1)])
        self.assertEqual(mesh.mesh_varyings([], [], [], None, 5, layer=True), bytes((2, 4, 5, 0, 0)))
        self.assertEqual(mesh.mesh_varyings(outputs, outputs, [0], cf, 7, layer=True), bytes((2, 6, 7, 3, 1, 0, 1)))
        self.assertEqual(mesh.mesh_varyings(outputs, outputs, [0], cf, 11, True, 3, True), bytes((2, 23, 11, 3, 1, 0, 1, 3)))
        for words in (6, 8):
            with self.assertRaises(ValueError):
                mesh.mesh_varyings(outputs, outputs, [0], cf, words, layer=True)

    def test_refuses_unread_output(self):
        outputs = [(b"user(c)", 0, 0), (ADDRESS, 8, 1)]
        inputs = [(ADDRESS, 8, 1)]
        with self.assertRaises(ValueError):
            mesh.mesh_varyings(outputs, inputs, [0], CF([(7, 0, 1, 0), (1, 0, 1, 1)]), 9)


class Trailer(unittest.TestCase):
    def test_words(self):
        data = mesh.trailer(dict(INFO, shared=48), 1, 3)
        self.assertEqual(data[:4], b"MSH1")
        self.assertEqual(struct.unpack("<10I", data[4:]), (3, 1, 2, 5, 48, 160, 16, 16, 1, 3))

    def test_total_covers_field28_without_slack(self):
        # Kit gen9-4 on G16G: shared 48 (16-aligned from 37) and a 336-byte object make a 64-aligned 384, which left
        # field 28 (32 at 8 primitives) uncovered; primitives 4 and up then drew all-zero records. The total counts
        # field 28 itself.
        info = dict(INFO, max_vertices=16, max_primitives=8, shared=37, object_bytes=336, field28=32)
        self.assertEqual(mesh.allocation(info), (48, 416))
        self.assertEqual(struct.unpack("<10I", mesh.trailer(info, 1, 1024)[4:])[4:6], (48, 416))
        for shared, objects in ((0, 96), (0, 176), (0, 208), (0, 432), (32, 176), (48, 336)):
            at, total = mesh.allocation(dict(INFO, shared=shared, object_bytes=objects, field28=16))
            self.assertEqual(total, at + objects + 16)

    def test_no_records(self):
        data = mesh.trailer(dict(INFO, primitive_bytes=0), 0, 32)
        self.assertEqual(struct.unpack("<10I", data[4:])[6:], (0, 0, 0, 32))

    def test_limits(self):
        with self.assertRaises(ValueError):
            mesh.trailer(dict(INFO, shared=32768), 1, 3)
        with self.assertRaises(ValueError):
            mesh.trailer(INFO, 1, 0)
        # Per-primitive records: 0x7ffc bytes a threadgroup at most.
        mesh.trailer(dict(INFO, primitive_bytes=124, max_primitives=256), 1, 3)
        with self.assertRaisesRegex(ValueError, "primitive storage past the hardware limits$"):
            mesh.trailer(dict(INFO, primitive_bytes=128, max_primitives=256), 1, 3)


if __name__ == "__main__":
    unittest.main()


class FakeTable:
    """A metadata table of {field: value}, u32 each, and {field: table} below it."""
    def __init__(self, values=None, tables=None):
        self.values, self.below, self.pos = values or {}, tables or {}, 0
        size = max([*self.values, *self.below, 0]) + 1
        self.fields = [4 * (i + 1) if i in self.values or i in self.below else 0 for i in range(size)]
        self.length = 4 * (size + 1)
        self.data = b"".join(struct.pack("<I", self.values.get(i - 1, 0)) for i in range(size + 1))

    def field(self, index, _):
        return self.fields[index] or None if index < len(self.fields) else None

    def table(self, index):
        return self.below[index]

    def tables(self, _):
        return []


def tables(metadata, linker):
    """mesh.Table for a program with these two roots."""
    return mock.patch.object(mesh, "Table", side_effect={b"md": metadata, b"ld": linker}.__getitem__)


class Limits(unittest.TestCase):
    """mesh_info: what the mesh table may say, and the name of each thing it may not."""
    # Apple's table of mesh<V, void, 3, 1, triangle> with a position alone: no record, no user word.
    POSITION = {1: 3, 2: 1, 3: 2, 4: 4, 6: 80, 10: 36, 11: 36, 28: 16}

    def info(self, layer=False, **changed):
        fields = {**self.POSITION, **{int(k[1:]): v for k, v in changed.items()}}
        with tables(FakeTable(tables={0: FakeTable({28: 0})}), FakeTable(tables={0: FakeTable(), 9: FakeTable(fields)})):
            return mesh.mesh_info(b"md", b"ld", "g17s", layer)[0]

    def test_position_alone(self):
        info = self.info()
        self.assertEqual((info["words"], info["primitive_bytes"]), (mesh.POSITION_WORDS, 0))
        self.assertEqual(mesh.trailer(info, 0, 3)[:4], b"MSH1")

    def test_most_and_least(self):
        self.info(f1=256, f2=512)
        for n in (257, 512):
            with self.assertRaisesRegex(ValueError, rf"^unsupported mesh limits: {n} max primitives \(1 to 256 for a driver without MP512"):
                mesh.check_outputs(self.info(f2=n), frozenset({"MZ", "MLV"}))
            mesh.check_outputs(self.info(f2=n), frozenset({"MP512"}))
        mesh.check_outputs(self.info(f2=256), frozenset({"ISR1"}))
        self.info(f1=1, f2=1, f3=1)
        self.info(f4=mesh.MAX_WORDS)

    def test_past_a_limit(self):
        for changed, why in ((dict(f2=513), r"513 max primitives \(1 to 512\)"), (dict(f1=0), r"0 max vertices \(1 to 256\)"),
                             (dict(f4=3), r"3 output words a vertex \(4 to 128\)"), (dict(f4=129), "129 output words"),
                             (dict(f6=90), r"90 bytes of the mesh object \(16 to 32768 in steps of 16\)"),
                             (dict(f8=2), "2 bytes of a primitive's record")):
            with self.subTest(changed), self.assertRaisesRegex(ValueError, "^unsupported mesh limits: " + why):
                self.info(**changed)

    def test_a_point_needs_its_size(self):
        with self.assertRaisesRegex(ValueError, r"^unsupported mesh topology point: without \[\[point_size\]\]"):
            self.info(f3=0)
        with self.assertRaisesRegex(ValueError, "^unsupported mesh topology 3$"):
            self.info(f3=3)
        with self.assertRaisesRegex(ValueError, r"^unsupported mesh topology triangle with \[\[point_size\]\]$"):
            self.info(f4=5, f14=1)
        info = self.info(f3=0, f4=5, f14=1)
        self.assertEqual((info["topology"], info["words"], info["point_size"]), (mesh.POINT, 5, True))
        with self.assertRaisesRegex(ValueError, r"^mesh points need a driver that takes MPS: \[\[point_size\]\]"):
            mesh.check_outputs(info, frozenset({"ISR1", "ISR2", "MZ"}))
        mesh.check_outputs(info, frozenset({"MPS"}))
        mesh.check_outputs(self.info(), frozenset({"ISR1"}))

    def test_clip_distances(self):
        for n in (1, 8):
            info = self.info(f4=4 + n, f15=n)
            self.assertEqual((info["words"], info["clip"]), (4 + n, n))
            with self.assertRaisesRegex(ValueError, r"^mesh clip distances need a driver that takes MCD"):
                mesh.check_outputs(info, frozenset({"ISR1", "MZ", "MPS"}))
            mesh.check_outputs(info, frozenset({"MCD"}))
        with self.assertRaisesRegex(ValueError, r"^unsupported mesh limits: 9 clip distances \(0 to 8\)"):
            self.info(f4=13, f15=9)

    def test_layers_and_viewports(self):
        # The first of Apple's clip distances is the word; a program with all eight has seven of its own.
        for field, clip in ((1, 0), (8, 7)):
            info = self.info(True, f4=4 + field, f15=field)
            self.assertEqual((info["words"], info["clip"], info["layer"]), (4 + field, clip, True))
            with self.assertRaisesRegex(ValueError, r"^mesh layers and viewports need a driver that takes MLV: "):
                mesh.check_outputs(info, frozenset({"MZ", "MPS", "MCD"}))
            mesh.check_outputs(info, frozenset({"MCD", "MLV"}))
        mesh.check_outputs(self.info(True, f4=5, f15=1), frozenset({"MLV"}))
        with self.assertRaisesRegex(ValueError, r"-1 clip distances"):
            self.info(True)

    def test_layers_go_through_the_rewrite(self):
        import meshlayer
        plain, marked = b"no index", b"air.set_viewport_array_index_mesh.i16"
        self.assertEqual(mesh.indexed(Path("/"), plain, "ms"), (plain, False))
        with mock.patch.object(meshlayer, "vertex_words", return_value=b"words"):
            self.assertEqual(mesh.indexed(Path("/"), marked, "ms"), (b"words", True))
            self.assertIs(meshlayer.vertex_words.call_args[0][-1], True)
            mesh.indexed(Path("/"), marked, "ms", False)
            self.assertIs(meshlayer.vertex_words.call_args[0][-1], False)
        with mock.patch.object(meshlayer, "vertex_words", side_effect=ValueError("why")):
            with self.assertRaisesRegex(ValueError, r"^mesh outputs that are not imported: \[\[render_target_array_index\]\] or "
                                                    r"\[\[viewport_array_index\]\] here \(mesh_tess.md\): why$"):
                mesh.indexed(Path("/"), marked, "ms")

    def test_outputs_without_a_place(self):
        for field, name in ((16, "viewport_array_index"),
                            (17, "render_target_array_index")):
            with self.subTest(name), self.assertRaisesRegex(ValueError, rf"^mesh outputs that are not imported: \[\[{name}\]\]"):
                self.info(**{f"f{field}": 1, "f24": 1})


class Reply(unittest.TestCase):
    """reply() asks the driver's accept record about what a program needs. Apple's compiler and the decoder are stood in for."""
    OLD = frozenset({"ISR1", "ISR2", "MCP"})
    LINK = bytes((2, 0, 4, 0, 0))

    def reply(self, forms, layer=False, link=LINK, classes=1, **changed):
        import recipes
        import tiles
        root = Path(self.enterContext(tempfile.TemporaryDirectory()))
        capture = root / "capture"
        capture.mkdir()
        (capture / "1.accept").write_text(" ".join(sorted(forms)))
        row = {"id": "1", "stages": {"mesh": {}, "fragment": {"layout": {}}}, "layer": layer}

        def compiled(chip, capture, out, mesa):
            (out / "pipeline.gpubin").write_bytes(b"")
            return {"fragment_function": "fs"}, row
        fields = {**Limits.POSITION, **{int(k[1:]): v for k, v in changed.items()}}
        stage = lambda *a, **k: ({}, b"code", [], (0, 0), None)
        with (tables(FakeTable(tables={0: FakeTable({28: 0})}), FakeTable(tables={0: FakeTable(), 9: FakeTable(fields)})),
              mock.patch.multiple(mesh, compile_mesh=compiled, check_constant_program=mock.DEFAULT, core_colours=mock.DEFAULT,
                                  stage_sections=lambda *a: (b"", {"GPU_METADATA": b"md", "GPU_LD_MD": b"ld"}),
                                  mesh_linkage=lambda *a: ({"ms": {}, "fs": {}}, link, 0)),
              mock.patch.object(tiles, "imageblock_struct", return_value=(0, 0)),
              mock.patch.multiple(recipes, stage=stage, recipe=lambda *a, **k: b"abi",
                                  pixel_state=lambda *a, **k: mock.Mock(classes=classes, size=4)),
              mock.patch("builtins.print")):
            return mesh.reply("g17s", capture, None, bytes(32))

    def test_each_form_an_older_driver_lacks(self):
        self.assertIn(b"g17s\x03\0\0\0abi" + self.LINK + b"MSH1", self.reply(self.OLD))
        weights = bytes((2, 0, 4, 3, 1, 0xFE, 0))
        for form, program in (("MPS", dict(f3=0, f4=5, f14=1)), ("MCD", dict(f4=5, f15=1)), ("MLV", dict(layer=True, f4=5, f15=1)),
                              ("MP512", dict(f2=257)), ("MZ", dict(classes=0)), ("BC", dict(link=weights))):
            with self.subTest(form):
                with self.assertRaisesRegex(ValueError, rf"\b{form}\b"):
                    self.reply(self.OLD, **program)
                self.assertEqual(self.reply(self.OLD | {form}, **program)[:4], b"AGX1")

    def test_words_that_nothing_reads(self):
        """mesh_linkage() without a fragment function: the position and the outputs of the rasterizer's own."""
        root = Path(self.enterContext(tempfile.TemporaryDirectory()))
        (root / "g17s.mesh.GPU_LD_MD").write_bytes(b"ld")
        (root / "g17s.mesh.GPU_METADATA").write_bytes(b"md")
        alone = dict(point_size=True, clip=2, layer=True, primitive_bytes=0, words=8)
        with (tables(FakeTable(tables={0: FakeTable()}), FakeTable(tables={9: FakeTable()})), mock.patch.object(mesh, "_named", return_value=[]),
              mock.patch("linkage.launch", return_value={})):
            self.assertEqual(mesh.mesh_linkage(root, "g17s", alone)[1], bytes((2, 1 | 4 | 16, 8, 0, 0, 2)))
            for more in (dict(words=9), dict(words=7), dict(primitive_bytes=16)):
                with self.subTest(more), self.assertRaisesRegex(ValueError, "^mesh outputs without a fragment function to read them$"):
                    mesh.mesh_linkage(root, "g17s", {**alone, **more})


class ObjectTable(unittest.TestCase):
    """object_info: Apple's object table for the payloads and hints of ob.metal's functions (mesh_tess.md)."""

    def info(self, fields, reads_grid=False, **pipeline):
        fields = {0: {}, 1: {}, **fields}
        return mesh.object_info(flatbuffer({0: {28: 16}}), flatbuffer({0: {0: 1}, 8: fields}), pipeline, reads_grid)

    def test_field_3_is_the_payloads_alignment(self):
        for size, align in ((80, 16), (8, 4), (8, 8), (6, 2), (1, 1)):
            with self.subTest(size=size, align=align):
                self.assertEqual(self.info({2: size, 3: align, 4: 4}), dict(payload=size, threads=4, shared=16))
        for align in (0, 3, 32):
            with self.subTest(align=align), self.assertRaisesRegex(ValueError, "^unsupported object table"):
                self.info({2: 64, 3: align, 4: 4})

    def test_no_payload_and_no_hint(self):
        self.assertEqual(self.info({3: 1}), dict(payload=0, threads=1024, shared=16))

    def test_the_grid_before_the_payload_is_the_slots_record(self):
        info = self.info({2: 24, 3: 4, 4: 3}, reads_grid=True, payload_memory_length=8)
        self.assertEqual((info["payload"], mesh.object_slot(info["payload"])), (8, 24))
        self.assertEqual(self.info({2: 16, 3: 4}, reads_grid=True)["payload"], 0)

    def test_payload_the_pipeline_does_not_name(self):
        for size, reads in ((12, False), (24, False), (8, True)):
            with self.subTest(size=size, reads=reads), self.assertRaisesRegex(ValueError, "in a pipeline that names 8$"):
                self.info({2: size, 3: 4}, reads, payload_memory_length=8)

    def test_threads(self):
        for threads in (1, 2, 1024):
            self.assertEqual(self.info({3: 1, 4: threads})["threads"], threads)
        for threads in (0, 1025):
            with self.subTest(threads=threads), self.assertRaisesRegex(ValueError, f"^object threadgroup of {threads} threads"):
                self.info({3: 1, 4: threads})

    def test_a_table_field_no_capture_has(self):
        with self.assertRaisesRegex(ValueError, "^unsupported object table"):
            self.info({3: 1, 5: 1})
        # The tables at 0 and 1 are empty, wherever Apple's file puts them.
        for field in (0, 1):
            with self.subTest(field), self.assertRaisesRegex(ValueError, rf"^unsupported object table .*{field}: \[2\]"):
                self.info({field: {2: 7}, 3: 1})

    def test_the_places_of_threadgroup_arguments(self):
        def load(start):
            return struct.pack("<HHBI", start, 2, mesh.LITERAL, 0) + bytes(4)
        section = b"recipe" + load(4) + load(12) + b"image" + mesh.OBJECT_MAGIC + bytes(20)
        self.assertEqual(mesh.object_memory(section, []), b"")
        out = mesh.object_memory(section, [(2, 12), (0, 4)])
        self.assertEqual(out[-8:], struct.pack("<I", 2) + mesh.OBJECT_MEMORY_MAGIC)
        # Each distance leads back to the four bytes behind the load's header.
        for (index, back), (slot, start) in zip(struct.iter_unpack("<2I", out[:-8]), [(2, 12), (0, 4)], strict=True):
            at = len(section) - back
            self.assertEqual((index, section[at - 9:at + 4]), (slot, load(start)))
        for wrong in (section + load(4), section.replace(load(4), b"")):
            with self.assertRaisesRegex(ValueError, "^object threadgroup argument 0: no single load"):
                mesh.object_memory(wrong, [(0, 4)])


class Colours(unittest.TestCase):
    """The attachments of a mesh request: a render pipeline's (recipes.py), not a table of their own."""

    def pipeline(self, *formats, samples=1, blend=False):
        return dict(raster_sample_count=samples, color_attachments=[
            dict(pixel_format=f, blending_enabled=blend, write_mask=15) for f in formats])

    def test_core_colours_are_the_ones_a_driver_without_tiles_takes(self):
        layout = dict(color_classes=1)
        self.assertTrue(mesh.core_colours(self.pipeline("BGRA8Unorm"), layout))
        self.assertTrue(mesh.core_colours(self.pipeline("BGRA8Unorm", samples=4), layout))
        self.assertFalse(mesh.core_colours(self.pipeline("BGRA8Unorm", samples=2), layout))
        self.assertFalse(mesh.core_colours(self.pipeline("RGBA32Uint"), layout))
        self.assertFalse(mesh.core_colours(self.pipeline(*["BGRA8Unorm"] * 3), dict(color_classes=7)))


class Cull(unittest.TestCase):
    def test_no_chip_takes_the_fields(self):
        self.assertEqual(mesh.CULL_CHIPS, frozenset())

    def test_no_cull(self):
        for chip in ("g15s", "g16g", "g17p", "g17s"):
            self.assertEqual(mesh.cull_fields({1, 2, 3}, chip), set())

    def test_refused_without_a_row(self):
        for chip in ("g15s", "g16g", "g17p", "g17s", None):
            with self.assertRaisesRegex(ValueError, "primitive_culled"):
                mesh.cull_fields({18, 24}, chip)

    def test_refuses_half(self):
        for fields in ({18}, {24}):
            with self.assertRaisesRegex(ValueError, "primitive_culled"):
                mesh.cull_fields(fields, "g17p")

    INFO = dict(max_vertices=16, max_primitives=8, topology=2, words=5, shared=0,
                object_bytes=368, primitive_bytes=16, field28=32, culls=False)

    def test_trailer_without_cull_is_msh1(self):
        t = mesh.trailer(self.INFO, 1, 1024)
        self.assertEqual(t[:4], b"MSH1")
        self.assertEqual(struct.unpack("<10I", t[4:]),
                         (16, 8, 2, 5, 0, 400, 16, 128, 1, 1024))

    def test_degenerate_leaves_a_function_without_cull(self):
        air = b"plain mesh AIR"
        for chip in (*mesh.CHIPS, None):
            self.assertIs(mesh.degenerate(Path("/nonexistent"), air, chip, "ms"), air)

    def test_degenerate_only_where_the_rewrite_runs(self):
        self.assertEqual(mesh.DEGENERATE_CHIPS, frozenset({"g15g", "g15s", "g16g", "g17p", "g17g", "g17s"}))
        calls = []

        def rewritten(directory, air, name, tool):
            calls.append((directory, air, name, tool))
            return b"rewritten"
        air = b"..air.set_primitive_culled_mesh.."
        with mock.patch.object(meshcull, "degenerate", rewritten):
            for chip in ("unknown", None):
                with self.assertRaisesRegex(ValueError, "^mesh primitive_culled is not imported on this chip"):
                    mesh.degenerate(Path("/out"), air, chip, "ms")
            self.assertEqual(calls, [])
            for chip in sorted(mesh.DEGENERATE_CHIPS):
                self.assertEqual(mesh.degenerate(Path("/out"), air, chip, "ms"), b"rewritten")
        self.assertEqual(calls, [(Path("/out/cull"), air, "ms", mesh.tool)] * len(mesh.DEGENERATE_CHIPS))

    def test_degenerate_refuses_by_name_when_the_rewrite_does_not_apply(self):
        def refused(directory, air, name, tool):
            raise ValueError("line topology: no zero-area primitive")
        with mock.patch.object(meshcull, "degenerate", refused):
            with self.assertRaisesRegex(ValueError, r"^mesh primitive_culled is not imported on this chip: .*; its AIR "
                                                    r"rewrite does not apply: line topology"):
                mesh.degenerate(Path("/out"), b"!air.primitive_culled", "g16g", "ms")

    def test_trailer_with_cull_is_msh2(self):
        # The threadgroup total covers field 28 past the object; the object bytes follow the flag.
        t = mesh.trailer(dict(self.INFO, culls=True), 1, 1024)
        self.assertEqual(t[:4], b"MSH2")
        self.assertEqual(struct.unpack("<12I", t[4:]),
                         (16, 8, 2, 5, 0, 400, 16, 128, 1, 1024, mesh.MESH_CULL, 368))


class Bindings(unittest.TestCase):
    """mesh_bindings: the driver block behind the mesh object's address, and the tables a mesh function reads."""
    OBJECT = {0: mesh.LOCAL_ARGUMENT_OFFSET, 1: mesh.MESH_OBJECT}
    ADDRESS = "20000000"  # behind 20 bytes of the function's own threadgroup memory

    def plan(self, constants=(OBJECT,), words=1, slots=(), **linker):
        """`words` u32 of driver block, then one pointer each for `slots`."""
        table = [{0: 3, 2: 2 * len(slots), 3: words}] if slots else []
        md = {1: 64, 2: [{0: 0, 2: words}, *table], 3: 8 * len(slots), 4: [{0: 5, 1: s, 2: 2 * i} for i, s in enumerate(slots)],
              9: 4 * words, 10: list(constants), 26: [{0: b"agc.main.constant_program", 3: [0]}], 28: 20}
        ld = {**{int(k[1:]): v for k, v in linker.items()}, 2: b"mesh", 7: b"ms"}
        return mesh.mesh_bindings(flatbuffer({0: md}), flatbuffer({0: ld}), "ms")

    def test_the_mesh_object_alone(self):
        self.assertEqual(self.plan()["ranges"], [{"start_halfs": 0, "size_halfs": 2, "literal_hex": self.ADDRESS}])
        for constants in ((), (self.OBJECT, self.OBJECT), ({0: mesh.LOCAL_ARGUMENT_OFFSET, 1: 1},), ({**self.OBJECT, 2: 1},)):
            with self.subTest(constants), self.assertRaisesRegex(ValueError, "mesh driver constant|without its mesh object"):
                self.plan(constants)

    def test_an_argument_buffers_textures_and_samplers(self):
        plan = self.plan(slots=(0, mesh.TEXTURE_HEAP, mesh.SAMPLER_HEAP))
        self.assertEqual([p["slot"] for p in plan["pointers"]], [0, 47, 52])
        self.assertEqual((plan["texture_read_mask"], plan["sampler_mask"]), ("0x0", "0x0"))

    def test_bound_ones_beside_them_are_heap_indices(self):
        constants = ({0: mesh.IMAGE_HEAP_INDEX, 1: 3}, {**self.OBJECT, 2: 2}, {0: mesh.IMAGE_HEAP_INDEX, 1: 5, 2: 3},
                     {0: mesh.SAMPLER_HEAP_INDEX, 1: 2, 2: 5})
        self.assertEqual(self.plan(constants, 7, (47, 52))["ranges"], [
            {"start_halfs": 0, "size_halfs": 4, "heap_index": [[93, 3], None]},
            {"start_halfs": 4, "size_halfs": 2, "literal_hex": self.ADDRESS},
            {"start_halfs": 6, "size_halfs": 8, "heap_index": [[93, 5], None, [113, 2], None]}])
        for wrong in ({0: 113, 1: 2, 2: 7}, {0: 113, 1: 2, 2: 3}, {0: 94, 1: 2, 2: 5}):
            with self.subTest(wrong), self.assertRaisesRegex(ValueError, "^unsupported mesh driver constant"):
                self.plan((*constants[:3], wrong), 7, (47, 52))

    def test_what_a_function_reads_has_its_table(self):
        self.plan(slots=(49, 53), f9=1, f13=1)
        one = [0]  # constexpr sampler: only their number counts
        self.plan(slots=(47, 53), f4=one)  # the constexpr samplers behind the bound ones, or in front of the heap
        self.plan(slots=(47, 52), f4=one)
        sampler = (self.OBJECT, {0: mesh.SAMPLER_HEAP_INDEX, 1: 2, 2: 1})
        for slots, linker, constants in (((53,), dict(f9=1, f13=1), sampler[:1]), ((49,), dict(f9=1, f13=1), sampler[:1]),
                                         ((47,), dict(f4=one), sampler[:1]), ((47,), {}, sampler)):
            with self.subTest(slots=slots), self.assertRaisesRegex(ValueError, "without their table"):
                self.plan(constants, len(constants), slots, **linker)

    def test_other_tables_by_slot(self):
        for slot in (48, 49, 51, 53):  # writable textures, texture and sampler tables without a use, texture information
            with self.subTest(slot), self.assertRaisesRegex(ValueError, f"^unsupported mesh binding slot {slot}$"):
                self.plan(slots=(slot,))


class ConstantProgram(unittest.TestCase):
    # A mesh stage whose constant program the recipe kept imports with a driver that takes MCP on the gen1
    # chips (hk_isim_mesh.h isim_mesh_stage); everything else is refused by name before the driver sees it.
    KEPT = dict(pre_size=14, entry=64)

    def test_g17s_mesh_identity_copy_requires_exact_operands_end_and_padding(self):
        from extract import check_preamble
        prefix = bytes.fromhex("430007024220a0020e000000") + bytes.fromhex("0600") * 26
        check_preamble("g17s", "mesh", prefix)
        for chip, stage in (("g17s", "vertex"), ("g17s", "fragment"), ("g17p", "mesh"),
                            ("g15s", "mesh"), ("g16g", "mesh"), ("g17s", "object")):
            with self.assertRaises(ValueError):
                check_preamble(chip, stage, prefix)
        for offset in range(len(prefix)):
            changed = bytearray(prefix)
            changed[offset] ^= 1
            with self.assertRaises(ValueError):
                check_preamble("g17s", "mesh", changed)
        with self.assertRaises(ValueError):
            check_preamble("g17s", "mesh", prefix[:12])
        check_preamble("g17s", "mesh", bytes.fromhex("230007024220a002") + prefix[8:])

    def test_dropped_constant_program_passes(self):
        for stage in ("mesh", "object"):
            for chip in ("g15s", "g16g", "g17p", "g17s"):
                mesh.check_constant_program(stage, dict(pre_size=0, entry=0), chip, frozenset())

    def test_mesh_with_mcp_on_gen1(self):
        for chip in ("g15s", "g16g", "g17p"):
            mesh.check_constant_program("mesh", self.KEPT, chip, frozenset({"MSH2", mesh.CPROG_FORM}))

    def test_mesh_refused_without_mcp(self):
        for chip in ("g15s", "g16g", "g17p"):
            with self.assertRaisesRegex(ValueError, r"^mesh program with a constant program the recipe keeps "
                                                    r"\(14 bytes\) needs a driver that takes MCP"):
                mesh.check_constant_program("mesh", self.KEPT, chip, frozenset({"MSH2"}))

    def test_g17s_has_a_form_of_its_own(self):
        for stage in ("mesh", "object"):
            mesh.check_constant_program(stage, self.KEPT, "g17s", frozenset({mesh.CPROG_M5_FORM}))
            with self.assertRaisesRegex(ValueError, f"^{stage} program with a constant program the recipe keeps "
                                                    r"\(14 bytes\) needs a driver that takes MC5"):
                mesh.check_constant_program(stage, self.KEPT, "g17s", frozenset({mesh.CPROG_FORM}))

    def test_object_refused_on_gen1(self):
        for chip in ("g15s", "g16g", "g17p"):
            with self.assertRaisesRegex(ValueError, r"^object program with a constant program the recipe keeps "
                                                    r"\(14 bytes\): the object stage imports without one"):
                mesh.check_constant_program("object", self.KEPT, chip, frozenset({mesh.CPROG_FORM, mesh.CPROG_M5_FORM}))

    def test_staging_has_no_place_in_the_mesh_state(self):
        for chip in ("g15s", "g17s"):
            with self.subTest(chip), self.assertRaisesRegex(ValueError, "and 4 staging halves: a mesh draw imports none"):
                mesh.check_constant_program("mesh", dict(self.KEPT, pre_staging=4), chip, frozenset({"MCP", "MC5"}))

    def test_form_is_not_a_record_tag(self):
        # dynamic.accepted reads two hex digits as an ISR2 record tag, not a form.
        for form in (mesh.CPROG_FORM, mesh.CPROG_M5_FORM):
            self.assertFalse(len(form) == 2 and all(c in "0123456789abcdef" for c in form))


class ObjectChips(unittest.TestCase):
    # Apple's object program runs as G17S's native task stage. On gen1 the object function is compiled as a kernel, for a
    # driver that takes KERNEL_OBJECT_FORM (hk_isim_mesh.h isim_import_object_mesh). For any other driver it is refused by
    # name before anything compiles.
    GEN1 = ("g15s", "g16g", "g17p")

    def test_g17s_needs_no_form(self):
        mesh.check_object("g17s", frozenset())

    def test_gen1_needs_the_form(self):
        for chip in self.GEN1:
            with self.subTest(chip=chip):
                mesh.check_object(chip, frozenset({mesh.CPROG_FORM, mesh.KERNEL_OBJECT_FORM}))
                # A kernel of fewer threads than Apple's object program needs lanes is as good as any.
                mesh.check_object(chip, frozenset({mesh.KERNEL_OBJECT_FORM}), 1)
                with self.assertRaisesRegex(ValueError, r"^object functions on this chip need a driver that takes OBS "):
                    mesh.check_object(chip, frozenset({mesh.CPROG_FORM, "OBJ1"}))

    def test_form_is_not_a_record_tag(self):
        # dynamic.accepted reads two hex digits as an ISR2 record tag, not a form.
        self.assertFalse(len(mesh.KERNEL_OBJECT_FORM) == 2 and all(c in "0123456789abcdef" for c in mesh.KERNEL_OBJECT_FORM))

    def test_payload_slot(self):
        # The 80-byte payload of modern_object_payload_amplify: a 96-byte slot.
        self.assertEqual([mesh.object_slot(n) for n in (0, 1, 6, 8, 80)], [16, 20, 24, 24, 96])
        self.assertEqual(mesh.object_slot(mesh.MAX_PAYLOAD_B), mesh.GRID_RECORD_B + mesh.MAX_PAYLOAD_B)
        with self.assertRaisesRegex(ValueError, "^object payload of 16385 bytes past Metal's 16384$"):
            mesh.object_slot(mesh.MAX_PAYLOAD_B + 1)

    def test_kernel_section(self):
        import meshobject
        blob = bytes(range(8))
        kernel = dict(recipe=blob, code=b"\x90" * 32, record=30, slot=96, threads=64, shared=40, buffers=[2, 30, 0], arguments=[1, 4])
        section, slots = mesh.kernel_section("g16g", kernel, 5)
        self.assertEqual(slots, [2, 0])
        region = meshobject.KERNEL_MAGIC + struct.pack("<I", 8) + blob + bytes([5, 0xFF, 6]) + bytes(8)
        framed = b"g16g" + struct.pack("<I", len(region)) + region + mesh.OBJECT_LINK
        tail = mesh.OBJECT_MAGIC + struct.pack("<5I", 96, 64, 48, len(region), 32)
        body = framed + kernel["code"] + tail
        self.assertEqual(section[:len(body)], body)
        # Behind it: index and distance back from the section's end to the offset of each argument, their number, a magic.
        first, second, count = struct.unpack("<2I2II", section[len(body):-4])[0:2], struct.unpack("<2I2II", section[len(body):-4])[2:4], 2
        self.assertEqual(section[-8:], struct.pack("<I", count) + mesh.OBJECT_MEMORY_MAGIC)
        for (index, back), place in ((first, len(region) - 8), (second, len(region) - 4)):
            self.assertEqual(len(body) - back, 8 + place)
        self.assertEqual((first[0], second[0]), (1, 4))
        plain, _ = mesh.kernel_section("g16g", dict(kernel, arguments=[]), 0)
        self.assertTrue(plain.endswith(struct.pack("<5I", 96, 64, 48, len(region) - 8, 32)))

    def test_the_hardware_stage_stores_nothing(self):
        def info(flags, **more):
            return dict(bindings={"pointers": [{"slot": 0, "start_halfs": 0, "flags": flags}]}, **more)
        mesh.check_runs_once(info(0))
        mesh.check_runs_once(info(0, stores=False))
        # What the code and the AIR say counts, not the mark Apple may give a pointer that is only read.
        mesh.check_runs_once(info(1, stores=False))
        for stores in (info(1), info(0, stores=True), info(1, stores=True)):
            with self.subTest(info=stores), self.assertRaisesRegex(ValueError, "^object function that stores to memory: "):
                mesh.check_runs_once(stores)

    def test_only_the_hardware_stage_is_asked(self):
        # object_section() is the hardware's stage. The kernel's way does not ask: there a threadgroup runs once.
        class Asked(Exception):
            pass
        info = dict(bindings={"pointers": [], "ranges": []}, layout={})
        stage = mock.Mock(return_value=({}, b"", [], (0, 0), None))
        with mock.patch("recipes.stage", stage), mock.patch.object(mesh, "check_runs_once", side_effect=Asked) as check:
            with self.assertRaises(Asked):
                mesh.object_section(None, "g17s", info, 0, None, {}, frozenset())
            check.reset_mock()
            kernel = dict(recipe=bytes(8), code=b"", record=30, slot=16, threads=32, shared=0, buffers=[0, 30], arguments=[])
            mesh.kernel_section("g16g", kernel, 0)
            check.assert_not_called()

    def test_few_threads_need_the_form(self):
        for threads in (1, 2):
            with self.subTest(threads=threads):
                with self.assertRaisesRegex(ValueError, "^object threadgroups of fewer than 3 threads need a driver that takes OT1"):
                    mesh.check_object("g17s", frozenset({"ISR2"}), threads)
                mesh.check_object("g17s", frozenset({"ISR2", mesh.FEW_THREADS_FORM}), threads)
        # Without a maximum the program takes any size, and the runtime refuses the draw (render/agx/mesh.rs).
        mesh.check_object("g17s", frozenset({"ISR2"}))
        self.assertFalse(len(mesh.FEW_THREADS_FORM) == 2 and all(c in "0123456789abcdef" for c in mesh.FEW_THREADS_FORM))

    def test_compile_refuses_before_any_compile(self):
        root = Path(self.enterContext(tempfile.TemporaryDirectory()))
        (root / "1.txt").write_text('mesh colors ["0:BGRA8Unorm"] depth 0 stencil 0 samples 1\nmesh: ms\n'
                                    "frag: fs\nobj: os\nobject threads 4 payload 80 grid 0\n")
        (root / "1.state").write_text(f"{ObjectRequest.COLORS}\n{EMPTY_CONSTANTS}\nSome({EMPTY_CONSTANTS})\n"
                                      f"{EMPTY_CONSTANTS}\n")
        (root / "1.accept").write_bytes(b"ISR1 ISR2 MCP")
        for chip in self.GEN1:
            with self.subTest(chip=chip), mock.patch.object(mesh, "libraries", side_effect=AssertionError):
                with self.assertRaisesRegex(ValueError, "need a driver that takes OBS"):
                    mesh.compile_mesh(chip, root, root, None)


class ObjectSection(unittest.TestCase):
    def test_the_row_learns_what_the_object_function_stores(self):
        """A store through a pointer in an argument buffer: no pointer of the function's own is writable."""
        import recipes
        info = {"bindings": {"pointers": [], "ranges": [{"threadgroup_offset": 0, "start_halfs": 8}]},
                "layout": {"payload": 8, "threads": 4, "shared": 16}}
        row = {"stages": {"object": info, "mesh": {"stores": False, "bindings": {"pointers": []}}}}

        def stage(out, chip, name, info, *_):
            self.assertEqual(info["bindings"]["ranges"], [{"start_halfs": 8, "size_halfs": 2, "literal_hex": "00000000"}])
            info["stores"] = True
            return {}, b"", [], (0, 0), None
        fakes = [mock.patch("recipes.stage", stage), mock.patch("linkage.launch", return_value={}), mock.patch.object(mesh, "Table"),
                 mock.patch.object(mesh, "check_constant_program"), mock.patch.object(mesh, "object_memory", return_value=b""),
                 mock.patch("dynamic.encode", return_value=b""), mock.patch("dynamic.arguments", return_value=[]),
                 mock.patch("dynamic.preamble", return_value=[])]
        for fake in fakes:
            fake.start()
            self.addCleanup(fake.stop)
        with tempfile.TemporaryDirectory() as tmp:
            Path(tmp, "g17s.object.GPU_METADATA").write_bytes(b"")
            self.assertEqual(recipes.vertex_writes(row), 0)
            with self.assertRaisesRegex(ValueError, "^object function that stores to memory: "):
                mesh.object_section(Path(tmp), "g17s", info, 0, None, {}, frozenset())
        self.assertEqual(recipes.vertex_writes(row), 1 << 11)


class ObjectGrid(unittest.TestCase):
    """object_grid: the two addresses an object program of G17S reads for the size of its grid."""
    FORMS = frozenset({mesh.OBJECT_GRID_FORM})

    @staticmethod
    def bindings(*slots, ranges=()):
        pointers = [dict(slot=s, start_halfs=4 * k, flags=0) for k, s in enumerate(slots)]
        return dict(pointers=pointers, ranges=list(ranges), uniform_halfs=40)

    def test_two_loads_in_front_of_the_table(self):
        literal = dict(start_halfs=24, size_halfs=2, literal_hex="01000000")
        for order in (35, 36), (36, 35):
            old = self.bindings(*order, 0, 3, ranges=[literal])
            new = mesh.object_grid(old, self.FORMS)
            self.assertEqual(new["pointers"], old["pointers"][2:])
            self.assertEqual(new["ranges"], [dict(start_halfs=4 * k, size_halfs=4, mesh_grid=True, offset_bytes={35: 0, 36: 8}[s])
                                             for k, s in enumerate(order)] + [literal])
            self.assertEqual((len(old["pointers"]), len(old["ranges"]), new["uniform_halfs"]), (4, 1, 40))

    def test_no_grid_needs_no_form(self):
        plain = self.bindings(0, 1)
        self.assertIs(mesh.object_grid(plain, frozenset()), plain)

    def test_refused(self):
        with self.assertRaisesRegex(ValueError, "^an object function that reads the size of its grid needs a driver that "
                                                "takes OGS "):
            mesh.object_grid(self.bindings(35, 36, 0), frozenset({"MC5", "OT1"}))
        written = self.bindings(35, 36, 0)
        written["pointers"][1]["flags"] = 1
        for wrong in (self.bindings(0, 35, 36), self.bindings(35, 0, 36), written,
                      self.bindings(0, ranges=[dict(slot=35, start_halfs=8, size_halfs=4, offset_bytes=0)])):
            with self.subTest(wrong), self.assertRaisesRegex(ValueError, "^unsupported object grid layout$"):
                mesh.object_grid(wrong, self.FORMS)

    def test_the_loads_encode(self):
        from dynamic import LOAD_MESH_GRID, MESH_GRID_THREADS, _loads
        self.assertEqual(sorted(mesh.OBJECT_GRID_SLOTS.values()), [0, MESH_GRID_THREADS])
        text = "{{.start = 0, .count = 4, .binding = 239}, {.start = 4, .count = 4, .binding = 239, .offset = 8}}"
        self.assertEqual(list(_loads(text, 2)), [(0, 4, LOAD_MESH_GRID, 0, b""), (4, 4, LOAD_MESH_GRID, 8, b"")])
        for wrong in ".offset = 4", ".offset = 16", ".offset = 8, .literal = {1, 2, 3, 4}":
            with self.subTest(wrong), self.assertRaisesRegex(ValueError, "^invalid load source$"):
                list(_loads(f"{{{{.start = 0, .count = 4, .binding = 239, {wrong}}}}}", 1))


class ObjectRequest(unittest.TestCase):
    """The object lines and libraries of a mesh request (conn/mesh.rs MESH_RPS_NEW)."""
    HEAD = 'mesh colors ["0:BGRA8Unorm"] depth 0 stencil 0 samples 1\nmesh: ms\nfrag: fs\n'
    COLORS = ("[Some(ColorAttachmentDescriptor { pixel_format: BGRA8Unorm, blending_enabled: false, "
              "source_rgb_blend_factor: One, destination_rgb_blend_factor: Zero, rgb_blend_operation: Add, "
              "source_alpha_blend_factor: One, destination_alpha_blend_factor: Zero, "
              "alpha_blend_operation: Add, write_mask: MTLColorWriteMaskAll }), None, None, None, None, None, "
              "None, None]")

    def capture(self, text, state, mesh_lib=b"m"):
        root = Path(self.enterContext(tempfile.TemporaryDirectory()))
        (root / "1.txt").write_text(text)
        (root / "1.state").write_text(state)
        (root / "1-vert.metallib").write_bytes(mesh_lib)
        (root / "1-frag.metallib").write_bytes(b"f")
        return root

    def state(self, extra=""):
        return f"{self.COLORS}\n{EMPTY_CONSTANTS}\nSome({EMPTY_CONSTANTS})\n{extra}"

    def test_object_lines(self):
        root = self.capture(self.HEAD + "obj: os\nobject threads 4 payload 80 grid 0\n",
                            self.state(f"{EMPTY_CONSTANTS}\n"))
        pipeline = mesh.descriptor(root / "1.txt")
        self.assertEqual(pipeline["object_function"], "os")
        self.assertEqual(pipeline["max_total_threads_per_object_threadgroup"], 4)
        self.assertEqual(pipeline["payload_memory_length"], 80)
        self.assertNotIn("max_total_threadgroups_per_mesh_grid", pipeline)

    def test_alpha_to_coverage_and_one(self):
        for flags, keys in (("a2c 1 a2o 0", {"alpha_to_coverage_enabled"}), ("a2c 0 a2o 1", {"alpha_to_one_enabled"})):
            pipeline = mesh.descriptor(self.capture(self.HEAD.replace("samples 1", "samples 4 " + flags), self.state()) / "1.txt")
            self.assertEqual({k for k in pipeline if k.startswith("alpha")}, keys)
        # Unset, the request is the one mtlvk always sent.
        with self.assertRaisesRegex(ValueError, "invalid mesh descriptor"):
            mesh.descriptor(self.capture(self.HEAD.replace("samples 1", "samples 1 a2c 0 a2o 0"), self.state()) / "1.txt")

    def test_a_pass_of_one_layer(self):
        every = self.capture(self.HEAD, self.state()) / "1.txt"
        for samples in ("samples 1", "samples 4 a2c 1 a2o 0"):
            one = self.capture(self.HEAD.replace("samples 1", samples + " layered 0"), self.state()) / "1.txt"
            self.assertEqual((mesh.layered(every), mesh.layered(one)), (True, False))
            # Apple's script does not know the word.
            self.assertNotIn("layered", str(mesh.descriptor(one)))
            for path, layers in ((every, True), (one, False)):
                with (mock.patch.object(mesh, "function_air"), mock.patch.object(mesh, "degenerate", return_value=b"culled"),
                      mock.patch.object(mesh, "indexed", side_effect=InterruptedError) as indexed):
                    self.assertRaises(InterruptedError, mesh.compile_mesh, "g17s", path.parent, path.parent, None)
                self.assertIs(indexed.call_args[0][-1], layers)
                # The rewrite for culled primitives comes first: it takes no function whose outputs a loop at the end writes.
                self.assertEqual(indexed.call_args[0][1], b"culled")
        self.assertEqual(mesh.descriptor(self.capture(self.HEAD.replace("samples 1", "samples 1 layered 0"), self.state()) / "1.txt"),
                         mesh.descriptor(every))

    def bare(self, text, state):
        root = self.capture(text, state)
        (root / "1-frag.metallib").unlink()
        return root / "1.txt"

    def test_no_fragment_function(self):
        head = 'mesh colors [] depth 252 stencil 0 samples 1\nmesh: ms\n'
        none = "[None, None, None, None, None, None, None, None]"
        pipeline = mesh.descriptor(self.bare(head, f"{none}\n{EMPTY_CONSTANTS}\nNone\n"))
        self.assertNotIn("fragment_function", pipeline)
        self.assertEqual((pipeline["mesh_function"], pipeline["color_attachments"], pipeline["depth_attachment_pixel_format"]),
                         ("ms", [], "Depth32Float"))
        pipeline = mesh.descriptor(self.bare(head + "obj: os\nobject threads 4 payload 80 grid 0\n",
                                             f"{none}\n{EMPTY_CONSTANTS}\nNone\n{EMPTY_CONSTANTS}\n"))
        self.assertEqual((pipeline["object_function"], pipeline["payload_memory_length"]), ("os", 80))
        # The state and the library agree with the descriptor.
        with self.assertRaisesRegex(ValueError, "function constants"):
            mesh.descriptor(self.bare(head, f"{none}\n{EMPTY_CONSTANTS}\nSome({EMPTY_CONSTANTS})\n"))
        with self.assertRaisesRegex(ValueError, "function constants"):
            mesh.descriptor(self.capture(self.HEAD, f"{self.COLORS}\n{EMPTY_CONSTANTS}\nNone\n") / "1.txt")
        with self.assertRaisesRegex(ValueError, "unexpected fragment library"):
            mesh.descriptor(self.capture(head, f"{none}\n{EMPTY_CONSTANTS}\nNone\n") / "1.txt")
        for text in (head + "obj: os\n", head + "frag: fs\nobj: os\n", head + "object threads 4 payload 80 grid 0\n"):
            with self.assertRaisesRegex(ValueError, "unsupported mesh descriptor"):
                mesh.descriptor(self.bare(text, f"{none}\n{EMPTY_CONSTANTS}\nNone\n"))

    def test_no_colour_needs_the_form(self):
        with self.assertRaisesRegex(ValueError, "^a mesh pipeline that writes no colour needs a driver that takes MZ "):
            mesh.check_colours(0, frozenset({"ISR2", "FZ"}))
        mesh.check_colours(0, frozenset({"ISR2", mesh.COLOURLESS_FORM}))
        mesh.check_colours(1, frozenset({"ISR2"}))
        self.assertFalse(all(c in "0123456789abcdef" for c in mesh.COLOURLESS_FORM))

    def test_object_needs_its_constants_line(self):
        root = self.capture(self.HEAD + "obj: os\nobject threads 4 payload 80 grid 0\n", self.state())
        with self.assertRaisesRegex(ValueError, "function constants"):
            mesh.descriptor(root / "1.txt")

    def test_mesh_only_unchanged(self):
        pipeline = mesh.descriptor(self.capture(self.HEAD, self.state()) / "1.txt")
        self.assertNotIn("object_function", pipeline)

    def test_libraries_split(self):
        both = mesh.LIBRARIES + struct.pack("<I", 3) + b"MMMOO"
        root = self.capture(self.HEAD, self.state(), both)
        sources = mesh.libraries(root, {"object_function": "os", "fragment_function": "fs"})
        self.assertEqual(list(sources), ["object", "mesh", "fragment"])
        self.assertEqual((sources["object"], sources["mesh"], sources["fragment"]), (b"OO", b"MMM", b"f"))
        # Without a fragment function, no library of one.
        self.assertEqual(mesh.libraries(root, {"object_function": "os"}), {"object": b"OO", "mesh": b"MMM"})
        self.assertEqual(mesh.libraries(root, {}), {"mesh": both})

    def test_libraries_refused(self):
        for lib in (b"MMMOO", mesh.LIBRARIES + struct.pack("<I", 5) + b"MMMOO",
                    mesh.LIBRARIES + struct.pack("<I", 0) + b"OO"):
            root = self.capture(self.HEAD, self.state(), lib)
            with self.assertRaisesRegex(ValueError, "both libraries"):
                mesh.libraries(root, {"object_function": "os"})
