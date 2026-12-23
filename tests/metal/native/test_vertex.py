"""Vertex descriptor record (owner f): guard placement, layouts and encoding."""
from struct import unpack_from
import unittest
from unittest.mock import patch

import dynamic
import vertex


def rld(sr, reg=0, slot=1, width=2):
    fields = [0] * 32
    fields[2], fields[9], fields[10], fields[12], fields[21] = reg, 2, width, slot, sr
    return "rld", 4, fields


def branch(offset, name="b"):
    fields = [0] * 32
    fields[0] = offset & ((1 << 48) - 1)
    return name, 10, fields


def plain(name="imadd", size=12):
    return name, size, [0] * 32


def nop(*slots):
    fields = [0] * 32
    for slot in slots:
        fields[1 + slot] = 1
    return "nop", 2, fields


def imm(reg, width=2, kind=2, name="ldimm", count=0):
    fields = [0] * 32
    fields[2], fields[9], fields[10], fields[12] = reg, kind, width, count
    return name, 8, fields


def program(*ops):
    """Patch the decoder to walk ``ops`` (name, size, fields) from the entry."""
    def walk(code, decoder, buckets):
        pc = 0
        for name, size, fields in ops:
            yield pc, 0, name, size, fields
            pc += size
    return patch.multiple(vertex, instructions=walk, isa=lambda mesa, arch: (None, None))


class GuardTests(unittest.TestCase):
    def site(self, *ops):
        with program(*ops):
            return vertex.guard_site("g17p", b"", 0, None)

    def test_first_instruction(self):
        self.assertEqual(self.site(rld(51), plain("lddev"), plain("end", 4)), (4, 0, 1))

    def test_after_other_reads(self):
        # vd-steps: instance ID first, vertex ID into r0 again at 0x10.
        ops = (rld(46), plain("imadd"), rld(51, reg=6, slot=2), plain("srl"), plain("end", 4))
        self.assertEqual(self.site(*ops), (20, 6, 2))

    def test_no_vertex_id(self):
        self.assertIsNone(self.site(rld(46), plain("end", 4)))

    def test_refusals(self):
        cases = {
            "more than once": (rld(51), rld(51), plain("end", 4)),
            "branch across": (rld(51), branch(-4), plain("end", 4)),
            "indirect call": (rld(51), plain("cndcall", 6), plain("end", 4)),
            "unexpected vertex ID": (rld(51, width=1), plain("end", 4)),
        }
        for message, ops in cases.items():
            with self.subTest(message), self.assertRaisesRegex(ValueError, message):
                self.site(*ops)

    def test_branches_on_one_side(self):
        # A forward branch after the read, and a call into a helper behind main.
        ops = (rld(51), branch(14), plain("nop", 4), plain("end", 4), branch(10, "bl"), plain("end", 4))
        self.assertEqual(self.site(*ops), (4, 0, 1))

    def test_after_the_padding(self):
        # g15g: a NOP waits for the ID, three empty ones follow, then its first use.
        pad = (nop(), nop(), nop())
        for ops, site in (
            ((rld(51), nop(1), *pad, plain(), plain("end", 4)), 12),
            ((rld(51, reg=6, slot=2), rld(46, reg=4), nop(1, 2), *pad, plain(), plain("end", 4)), 16),
            ((rld(51), nop(2), *pad, imm(2), nop(1), *pad, plain(), plain("end", 4)), 28),
            # An instruction before it could use the ID: the bound has to come first.
            ((rld(51), nop(2), *pad, plain("iadd"), nop(1), *pad, plain(), plain("end", 4)), 4),
            # A wait without the padding is no reason to move, nor is padding for another result.
            ((rld(51), nop(1), plain(), plain("end", 4)), 4),
            ((rld(51), nop(1), nop(), nop(), plain(), plain("end", 4)), 4),
            ((rld(51), nop(1), nop(), nop(2), nop(), plain(), plain("end", 4)), 4),
            ((rld(51), nop(2), *pad, plain(), plain("end", 4)), 4),
        ):
            with self.subTest(site=site, ops=[op[0] for op in ops]):
                self.assertEqual(self.site(*ops)[0], site)
        self.assertEqual(self.site(rld(51, reg=6, slot=2), nop(2), *pad, plain("end", 4)), (12, 6, 2))

    def test_padding_behind_a_write_of_the_register(self):
        # The bound clamps what the register holds: nothing may replace the ID before it.
        pad = (nop(1), nop(), nop(), nop(), plain(), plain("end", 4))
        for op, moves in (
            (imm(4), True), (imm(8), True), (imm(5, 1), True), (imm(8, 1, name="clr"), True),
            (imm(6), False), (imm(6, 1), False), (imm(7, 1), False), (imm(5), False), (imm(6, name="clr"), False),
            (rld(46, reg=4, slot=2), True), (rld(46, reg=6, slot=2), False), (rld(46, reg=7, slot=2, width=1), False),
            # An output of the stage is no register. Any other destination is not known to spare it.
            (imm(6, kind=5, count=2), True), (imm(20, kind=0), False), (imm(20, kind=4), False),
            (imm(20, count=2), False), (imm(20, 3), False),
        ):
            with self.subTest(op=op[0], half=op[2][2], width=op[2][10], kind=op[2][9]):
                site = self.site(rld(51, reg=6), op, *pad)[0]
                self.assertEqual(site, 12 + op[1] if moves else 4)

    def test_padding_behind_a_branch(self):
        # The bound cannot go where a branch passes over it: it stays right after the read.
        pad = (nop(), nop(), nop())
        self.assertEqual(self.site(rld(51), branch(18), nop(1), *pad, plain("end", 4)), (4, 0, 1))
        # A loop that jumps back between the read and the padding.
        ops = (rld(51), imm(4, name="clr"), nop(1), *pad, branch(-12), plain("end", 4))
        self.assertEqual(self.site(*ops), (4, 0, 1))
        # One that jumps back to the padding's end stays behind the bound.
        ops = (rld(51), nop(1), *pad, plain("iadd"), branch(-12), plain("end", 4))
        self.assertEqual(self.site(*ops), (12, 0, 1))


class LayoutTests(unittest.TestCase):
    PIPELINE = {"vertex_descriptor": {"layouts": [
        {"stride": 32, "step_rate": 1, "step_function": "PerVertex"},
        {"stride": 0, "step_rate": 1, "step_function": "PerVertex"},
        {"stride": 4, "step_rate": 2, "step_function": "PerInstance"},
        {"stride": 12, "step_rate": 1, "step_function": "PerVertex"},
        {"stride": 16, "step_rate": 0, "step_function": "Constant"},
    ]}}

    def test_fetched_per_vertex_only(self):
        # Slot 1 is an unused default layout; 4 is Constant (promoted range).
        slots = [0, 2, 3, 4]
        self.assertEqual(vertex.layouts(self.PIPELINE, slots, [0, 2, 3]), [(0, 32), (2, 12)])
        self.assertEqual(vertex.layouts(self.PIPELINE, slots, [2]), [])

    def test_refusals(self):
        bad = {"layouts": [{"stride": 6, "step_rate": 1, "step_function": "PerVertex"}]}
        with self.assertRaisesRegex(ValueError, "invalid vertex buffer layout"):
            vertex.layouts({"vertex_descriptor": bad}, [0], [0])
        patch_fn = {"layouts": [{"stride": 4, "step_rate": 1, "step_function": "PerPatch"}]}
        with self.assertRaisesRegex(ValueError, "step function"):
            vertex.layouts({"vertex_descriptor": patch_fn}, [0], [0])
        with self.assertRaisesRegex(ValueError, "no binding"):
            vertex.layouts(self.PIPELINE, [1], [0])


    def test_dynamic_stride(self):
        # MTLBufferLayoutStrideDynamic (Apple's NSUIntegerMax, or the wire's u32 maximum): the element count
        # divides by the stride the draw binds (BIND_STRIDE); a PerInstance one is not bounded by the vertex ID.
        for stride in vertex.DYNAMIC:
            lays = {"layouts": [{"stride": stride, "step_rate": 1, "step_function": "PerVertex"},
                                {"stride": 12, "step_rate": 1, "step_function": "PerVertex"},
                                {"stride": stride, "step_rate": 1, "step_function": "PerInstance"}]}
            with self.subTest(stride=stride):
                self.assertEqual(vertex.layouts({"vertex_descriptor": lays}, [0, 1, 2], [0, 1, 2]),
                                 [(0, vertex.BIND_STRIDE), (1, 12)])
        payload = vertex.record((4, 0, 1), 16, [(0, vertex.BIND_STRIDE)])
        self.assertEqual(unpack_from("<BI", payload, 8), (0, 0xFFFFFFFF))

    def test_dynamic_stride_patches_take_the_bind_stride(self):
        # PerPatchControlPoint: the control points per patch; PerPatch: one element (accept form TA)
        lays = {"layouts": [{"stride": (1 << 64) - 1, "step_rate": 1, "step_function": "PerPatchControlPoint"},
                            {"stride": 0xFFFFFFFF, "step_rate": 1, "step_function": "PerPatch"},
                            {"stride": 12, "step_rate": 1, "step_function": "PerPatch"}]}
        self.assertEqual(vertex.patch_layouts({"vertex_descriptor": lays}, [2, 0, 1], [0, 1, 2], 4),
                         [(1, vertex.PATCH_BIND_STRIDE + 4), (2, vertex.PATCH_BIND_STRIDE + 1), (0, 12)])
        huge = {"layouts": [{"stride": 0x7FFFFFC0, "step_rate": 1, "step_function": "PerPatchControlPoint"}]}
        with self.assertRaisesRegex(ValueError, "per-patch"):  # no static layout reaches the sentinel
            vertex.patch_layouts({"vertex_descriptor": huge}, [0], [0], 2)


class RecordTests(unittest.TestCase):
    def test_encoding(self):
        payload = vertex.record((20, 6, 2), 24, [(0, 12), (3, 48)])
        self.assertEqual(unpack_from("<BHBBHB", payload), (1, 20, 6, 2, 24, 2))
        self.assertEqual(unpack_from("<BIBI", payload, 8), (0, 12, 3, 48))
        self.assertEqual(len(payload), 18)
        self.assertEqual(vertex.record(None, 0, []), bytes([1, 0, 0, 0, 0, 0, 0, 0]))

    def test_refusals(self):
        for guard, clamp, layouts in (((4, 1, 1), 16, [(0, 8)]), ((4, 0, 9), 16, [(0, 8)]),
                                      ((4, 0, 1), 15, [(0, 8)]), (None, 0, [(32, 8)]),
                                      (None, 0, [(0, 8)] * 32)):
            with self.subTest(guard=guard, clamp=clamp), self.assertRaises(ValueError):
                vertex.record(guard, clamp, layouts)

    def test_bound_appends_count_load(self):
        pipeline = {"vertex_descriptor": {"layouts": [{"stride": 8, "step_rate": 1, "step_function": "PerVertex"}]}}
        spec = {"entry": 0, "uniforms": 16, "load_count": 1,
                "loads": "{{.start = 8, .count = 2, .binding = 1, .offset = 16}}"}
        with program(rld(51), plain("end", 4)):
            payload = vertex.bound("g17p", pipeline, spec, b"", [0, 1], [0], None)
        self.assertEqual(unpack_from("<BHBBHB", payload), (1, 4, 0, 1, 16, 1))
        self.assertEqual(spec["uniforms"], 18)
        self.assertEqual(spec["load_count"], 2)
        loads = list(dynamic._loads(spec["loads"], spec["load_count"]))
        self.assertEqual(loads[-1], (16, 2, dynamic.LOAD_VERTEX_COUNT, 0, b""))


class StageTests(unittest.TestCase):
    """The worker's own encoder admits load 248 only as one vertex-stage word."""
    SPEC = dict(digest='"' + "0" * 64 + '"', size=64, entry=0, pre_size=0, scratch=0, pre_scratch=0,
                gprs=8, staging=0, pre_gprs=0, pre_staging=0, uniforms=18, live="UINT64_C(0x0)",
                textures=0, samplers=0, first=0, constant_count=0, constants="{0}",
                ptr_base=0, ptr_count=1, pointers="{0}")

    def stage(self, loads, count, vertex_stage=True):
        return dynamic._stage(dict(self.SPEC, loads=loads, load_count=count), 1, 0, vertex_stage, 0)

    def test_count_load(self):
        self.stage("{{.start = 16, .count = 2, .binding = 248}}", 1)
        with self.assertRaisesRegex(ValueError, "invalid uniform binding"):
            self.stage("{{.start = 16, .count = 2, .binding = 248}}", 1, vertex_stage=False)
        with self.assertRaisesRegex(ValueError, "invalid uniform binding"):
            self.stage("{{.start = 12, .count = 4, .binding = 248}}", 1)


    def test_attribute_stride_load(self):
        # Load 249: one byte per word, a dense vertex binding (below the stage's buffers) or 255.
        self.stage("{{.start = 8, .count = 4, .binding = 249, .literal = {0, 255}}}", 1)
        self.stage("{{.start = 8, .count = 2, .binding = 249, .literal = {0}}}", 1)
        for loads, vertex_stage in (("{{.start = 8, .count = 2, .binding = 249, .literal = {1}}}", True),
                                    ("{{.start = 8, .count = 2, .binding = 249, .literal = {0}}}", False)):
            with self.subTest(loads=loads), self.assertRaisesRegex(ValueError, "invalid uniform binding"):
                self.stage(loads, 1, vertex_stage)
        for loads in ("{{.start = 8, .count = 2, .binding = 249}}",
                      "{{.start = 8, .count = 2, .binding = 249, .offset = 4, .literal = {0}}}",
                      "{{.start = 8, .count = 3, .binding = 249, .literal = {0}}}"):
            with self.subTest(loads=loads), self.assertRaisesRegex(ValueError, "invalid"):
                self.stage(loads, 1)

    def test_attribute_strides_need_va(self):
        spec = dict(self.SPEC, loads="{{.start = 8, .count = 2, .binding = 249, .literal = {0}}}", load_count=1)
        plain = dict(self.SPEC, loads="{{0}}", load_count=0)
        bound = vertex.record((4, 0, 1), 16, [(0, vertex.BIND_STRIDE)])
        fixed = vertex.record((4, 0, 1), 16, [(0, 16)])
        old, new = (frozenset({"ISR1", "ISR2"}), frozenset()), (frozenset({"ISR1", "ISR2", "VA"}), frozenset())
        for specs, records in (([spec], []), ([plain], [(dynamic.VERTEX, bound)])):
            with self.subTest(records=records):
                with self.assertRaisesRegex(ValueError, r"\(VA\): MTLBufferLayoutStrideDynamic"):
                    dynamic.check_attribute_strides(specs, records, old)
                dynamic.check_attribute_strides(specs, records, new)
        dynamic.check_attribute_strides([plain], [(dynamic.VERTEX, fixed)], old)

    def test_patch_attribute_strides_need_ta(self):
        spec = dict(self.SPEC, loads="{{.start = 8, .count = 4, .binding = 249, .literal = {0, 255}}}", load_count=1)
        tess = dynamic.tess_record({"quads": True}, [(0, vertex.PATCH_BIND_STRIDE + 4), (1, 16)])
        static = dynamic.tess_record({"quads": True}, [(0, 32)])
        va = (frozenset({"ISR1", "ISR2", "VA"}), frozenset())
        ta = (frozenset({"ISR1", "ISR2", "VA", "TA"}), frozenset())
        with self.assertRaisesRegex(ValueError, r"\(TA\)"):
            dynamic.check_attribute_strides([spec], [(dynamic.TESS, tess)], va)
        with self.assertRaisesRegex(ValueError, r"\(VA\)"):
            dynamic.check_attribute_strides([spec], [(dynamic.TESS, tess)], (frozenset({"ISR1", "TA"}), frozenset()))
        dynamic.check_attribute_strides([spec], [(dynamic.TESS, tess)], ta)
        dynamic.check_attribute_strides([dict(self.SPEC, loads="{{0}}", load_count=0)], [(dynamic.TESS, static)],
                                        (frozenset({"ISR1"}), frozenset()))


class BufferLimitTests(unittest.TestCase):
    """Metal's 31 buffers per stage fit the dense table and pointer limits."""
    SPEC = dict(StageTests.SPEC, uniforms=136, loads="{{0}}", load_count=0)

    def stage(self, pointers, buffers):
        spec = dict(self.SPEC, ptr_count=len(pointers), pointers="{" + ", ".join(map(str, pointers)) + "}")
        return dynamic._stage(spec, buffers, 0, False, 0)

    def test_thirty_one_pointers(self):
        self.stage(list(range(31)), 31)
        self.stage(list(range(32)), 32)
        with self.assertRaisesRegex(ValueError, "invalid native stage limits"):
            self.stage(list(range(32)) + [255], 32)
        with self.assertRaisesRegex(ValueError, "invalid pointer table"):
            self.stage(list(range(31)), 30)

    def test_buffer_loads(self):
        spec = dict(self.SPEC, ptr_count=0, pointers="{0}", ptr_base=0, uniforms=8,
                    loads="{{.start = 0, .count = 4, .binding = 30, .offset = 16}}", load_count=1)
        dynamic._stage(spec, 31, 0, False, 0)
        with self.assertRaisesRegex(ValueError, "invalid uniform binding"):
            dynamic._stage(spec, 30, 0, False, 0)

    def test_core_buffer_count(self):
        spec = dict(self.SPEC, ptr_count=0, pointers="{0}", uniforms=4)
        dynamic.encode([spec], ["PIPE_FORMAT_B8G8R8A8_UNORM"], [0], 1, 32, 0, 0, 0)
        with self.assertRaisesRegex(ValueError, "invalid native recipe"):
            dynamic.encode([spec], ["PIPE_FORMAT_B8G8R8A8_UNORM"], [0], 1, 33, 0, 0, 0)


if __name__ == "__main__":
    unittest.main()
