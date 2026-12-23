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

    def info(self, **changed):
        fields = {**self.POSITION, **{int(k[1:]): v for k, v in changed.items()}}
        with tables(FakeTable(tables={0: FakeTable({28: 0})}), FakeTable(tables={0: FakeTable(), 9: FakeTable(fields)})):
            return mesh.mesh_info(b"md", b"ld", "g17s")[0]

    def test_position_alone(self):
        info = self.info()
        self.assertEqual((info["words"], info["primitive_bytes"]), (mesh.POSITION_WORDS, 0))
        self.assertEqual(mesh.trailer(info, 0, 3)[:4], b"MSH1")

    def test_most_and_least(self):
        self.info(f1=256, f2=256)
        self.info(f1=1, f2=1, f3=1)
        self.info(f4=mesh.MAX_WORDS)

    def test_past_a_limit(self):
        for changed, why in ((dict(f2=257), r"257 max primitives \(1 to 256\)"), (dict(f1=0), r"0 max vertices \(1 to 256\)"),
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

    def test_outputs_without_a_place(self):
        for field, name in ((14, "point_size"), (15, "clip_distance"), (16, "viewport_array_index"),
                            (17, "render_target_array_index")):
            with self.subTest(name), self.assertRaisesRegex(ValueError, rf"^mesh outputs that are not imported: \[\[{name}\]\]"):
                self.info(**{f"f{field}": 1, "f24": 1})


class ObjectTable(unittest.TestCase):
    """object_info: Apple's object table for the payloads and hints of ob.metal's functions (mesh_tess.md)."""

    def info(self, fields, reads_grid=False, chip="g17s", **pipeline):
        with tables(FakeTable(tables={0: FakeTable({28: 16})}), FakeTable(tables={0: FakeTable(), 8: FakeTable(fields)})):
            return mesh.object_info(b"md", b"ld", pipeline, chip, reads_grid)

    def test_field_3_is_the_payloads_alignment(self):
        for size, align in ((80, 16), (8, 4), (8, 8), (6, 2), (1, 1)):
            with self.subTest(size=size, align=align):
                self.assertEqual(self.info({0: 8, 1: 8, 2: size, 3: align, 4: 4}), dict(payload=size, threads=4, shared=16))
        for align in (0, 3, 32):
            with self.subTest(align=align), self.assertRaisesRegex(ValueError, "^unsupported object table"):
                self.info({0: 8, 1: 8, 2: 64, 3: align, 4: 4})

    def test_no_payload_and_no_hint(self):
        self.assertEqual(self.info({0: 8, 1: 8, 3: 1}), dict(payload=0, threads=1024, shared=16))

    def test_the_grid_before_the_payload_is_the_slots_record(self):
        info = self.info({0: 8, 1: 8, 2: 24, 3: 4, 4: 3}, reads_grid=True, payload_memory_length=8)
        self.assertEqual((info["payload"], mesh.object_slot("g17s", info["payload"])), (8, 24))
        self.assertEqual(self.info({0: 8, 1: 8, 2: 16, 3: 4}, reads_grid=True)["payload"], 0)

    def test_payload_the_pipeline_does_not_name(self):
        for size, reads in ((12, False), (24, False), (8, True)):
            with self.subTest(size=size, reads=reads), self.assertRaisesRegex(ValueError, "in a pipeline that names 8$"):
                self.info({0: 8, 1: 8, 2: size, 3: 4}, reads, payload_memory_length=8)

    def test_threads(self):
        for threads in (1, 2, 1024):
            self.assertEqual(self.info({0: 8, 1: 8, 3: 1, 4: threads})["threads"], threads)
        for threads in (0, 1025):
            with self.subTest(threads=threads), self.assertRaisesRegex(ValueError, f"^object threadgroup of {threads} threads"):
                self.info({0: 8, 1: 8, 3: 1, 4: threads})

    def test_a_table_field_no_capture_has(self):
        with self.assertRaisesRegex(ValueError, "^unsupported object table"):
            self.info({0: 8, 1: 8, 3: 1, 5: 1})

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
        for chip in ("g15s", "g16g", "g17p", "g17s", None):
            self.assertIs(mesh.degenerate(Path("/nonexistent"), air, chip, "ms"), air)

    def test_degenerate_only_where_the_rewrite_runs(self):
        self.assertEqual(mesh.DEGENERATE_CHIPS, frozenset({"g15s", "g16g", "g17p", "g17s"}))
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
        self.assertEqual(calls, [(Path("/out/cull"), air, "ms", mesh.tool)] * 4)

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

    def test_mesh_refused_on_g17s(self):
        with self.assertRaisesRegex(ValueError, "not imported on this chip"):
            mesh.check_constant_program("mesh", self.KEPT, "g17s", frozenset({mesh.CPROG_FORM}))

    def test_object_refused_with_mcp(self):
        for chip in ("g16g", "g17s"):
            with self.assertRaisesRegex(ValueError, r"^object program with a constant program the recipe keeps "
                                                    r"\(14 bytes\): the object stage imports without one"):
                mesh.check_constant_program("object", self.KEPT, chip, frozenset({mesh.CPROG_FORM}))

    def test_form_is_not_a_record_tag(self):
        # dynamic.accepted reads two hex digits as an ISR2 record tag, not a form.
        self.assertFalse(len(mesh.CPROG_FORM) == 2 and all(c in "0123456789abcdef" for c in mesh.CPROG_FORM))


class ObjectChips(unittest.TestCase):
    # Apple's object program runs as G17S's native task stage, and on gen1 as the render's hardware object stage
    # for a driver that takes OBJECT_FORM (hk_isim_mesh.h isim_import_object_mesh). For any other driver it is
    # refused by name before anything compiles.
    GEN1 = ("g15s", "g16g", "g17p")

    def test_g17s_needs_no_form(self):
        mesh.check_object("g17s", frozenset())

    def test_gen1_needs_the_form(self):
        for chip in self.GEN1:
            with self.subTest(chip=chip):
                mesh.check_object(chip, frozenset({mesh.CPROG_FORM, mesh.OBJECT_FORM}))
                with self.assertRaisesRegex(ValueError, r"^object functions on this chip need a driver that takes OBJ1 "):
                    mesh.check_object(chip, frozenset({mesh.CPROG_FORM}))

    def test_form_is_not_a_record_tag(self):
        # dynamic.accepted reads two hex digits as an ISR2 record tag, not a form.
        self.assertFalse(len(mesh.OBJECT_FORM) == 2 and all(c in "0123456789abcdef" for c in mesh.OBJECT_FORM))

    def test_payload_slot(self):
        # The 80-byte payload of modern_object_payload_amplify: a 96-byte slot everywhere.
        for chip in (*self.GEN1, "g17s"):
            self.assertEqual(mesh.object_slot(chip, 80), 96)
        for chip in self.GEN1:
            self.assertEqual(mesh.object_slot(chip, mesh.GEN1_OBJECT_SLOT_B - mesh.GRID_RECORD_B),
                             mesh.GEN1_OBJECT_SLOT_B)
        self.assertEqual(mesh.object_slot("g17s", mesh.MAX_PAYLOAD_B), mesh.GRID_RECORD_B + mesh.MAX_PAYLOAD_B)
        self.assertEqual([mesh.object_slot("g17s", n) for n in (0, 1, 6, 8)], [16, 20, 24, 24])

    def test_gen1_slot_past_the_measured_size(self):
        for chip in self.GEN1:
            with self.assertRaisesRegex(ValueError, r"^object payload slot of 1028 bytes past the 1024 measured "):
                mesh.object_slot(chip, mesh.GEN1_OBJECT_SLOT_B - mesh.GRID_RECORD_B + 4)
        for chip in (*self.GEN1, "g17s"):
            with self.assertRaisesRegex(ValueError, "^object payload of 16385 bytes past Metal's 16384$"):
                mesh.object_slot(chip, mesh.MAX_PAYLOAD_B + 1)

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
                with self.assertRaisesRegex(ValueError, "need a driver that takes OBJ1"):
                    mesh.compile_mesh(chip, root, root, None)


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
        sources = mesh.libraries(root, {"object_function": "os"})
        self.assertEqual(list(sources), ["object", "mesh", "fragment"])
        self.assertEqual((sources["object"], sources["mesh"], sources["fragment"]), (b"OO", b"MMM", b"f"))

    def test_libraries_refused(self):
        for lib in (b"MMMOO", mesh.LIBRARIES + struct.pack("<I", 5) + b"MMMOO",
                    mesh.LIBRARIES + struct.pack("<I", 0) + b"OO"):
            root = self.capture(self.HEAD, self.state(), lib)
            with self.assertRaisesRegex(ValueError, "both libraries"):
                mesh.libraries(root, {"object_function": "os"})
