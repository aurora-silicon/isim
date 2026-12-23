"""CPU-only binding tests. All tables are synthetic, without runtime data."""
import struct
import unittest

from bindings import CALL_CONTEXT, CALL_WORDS, decode, launch_layout


def flatbuffer(fields):
    """Build a test table. Dictionaries are tables, lists are offset vectors."""
    data = bytearray(8)

    def emit(value, pos):
        if isinstance(value, int):
            struct.pack_into("<Q" if value > 0xffffffff else "<I", data, pos, value)
            return
        if isinstance(value, dict):
            offsets = [0] * (max(value, default=-1) + 1)
            for i, key in enumerate(value):
                offsets[key] = 8 * (i + 1)
            start = len(data)
            size = 4 + 2 * len(offsets)
            length = 8 + 8 * len(value)
            data.extend(struct.pack("<HH" + "H" * len(offsets), size, length, *offsets))
            data.extend(bytes(-len(data) % 8))
            table = len(data)
            data.extend(bytes(length))
            struct.pack_into("<I", data, table, table - start)
            for key, val in value.items():
                emit(val, table + offsets[key])
        else:
            table = len(data)
            data.extend(struct.pack("<I", len(value)))
            if isinstance(value, bytes):
                data.extend(value)
            else:
                data.extend(bytes(4 * len(value)))
                for i, val in enumerate(value):
                    emit(val, table + 4 + 4 * i)
            data.extend(bytes(-len(data) % 8))
        struct.pack_into("<I", data, pos, table - pos)

    emit(fields, 0)
    return data


class BindingTests(unittest.TestCase):
    def setUp(self):
        self.ld = flatbuffer({0: {2: b"vertex", 6: 64, 7: b"test",
                                  9: 1 << 40, 10: 64, 12: 1 << 21, 13: 5}})
        self.fields = {
            1: 12,
            2: [{0: 3, 2: 2, 3: 2}, {0: 5, 1: 11, 2: 3, 3: 6, 4: 6}, {0: 6, 2: 1, 3: 9}],
            3: 8, 4: [{0: 5, 1: 7}], 13: bytes.fromhex("0080ff43"),
            26: [{0: b"agc.main.constant_program", 3: [4, 5, 6, 7]}],
        }

    def plan(self):
        return decode(flatbuffer({0: self.fields}), self.ld, "vertex", "test")

    def test_binding_units(self):
        plan = self.plan()
        self.assertEqual(plan["uniform_halfs"], 24)
        self.assertEqual(plan["pointers"], [{"slot": 7, "start_halfs": 4, "flags": 0}])
        self.assertEqual(plan["ranges"], [
            {"slot": 11, "start_halfs": 12, "size_halfs": 6, "offset_bytes": 24},
            {"literal_hex": "0080ff43", "start_halfs": 18, "size_halfs": 2},
        ])
        self.assertEqual(plan["constant_live_in_halfs"], [4, 5, 6, 7])
        self.assertEqual(plan["texture_read_mask"], hex(1 << 40 | 1 << 70))
        self.assertEqual(plan["texture_write_mask"], hex(1 << 85))
        self.assertEqual(plan["sampler_mask"], "0x5")

    def test_constant_program_with_control_flow(self):
        # Apple names a constant program with branches <function>.constant_program.cfg: the same entry.
        plain = self.plan()
        self.fields[26][0][0] = b"agc.main.constant_program.cfg"
        self.assertEqual(self.plan(), plain)
        for name in (b"agc.main.constant_program.cfg2", b"agc.main.thread_invariants", b"agc.main"):
            with self.subTest(name=name), self.assertRaisesRegex(ValueError, "unexpected constant program"):
                self.fields[26][0][0] = name
                self.plan()

    def test_invalid_plans(self):
        for field, value in [(1, 8), (3, 4), (4, []), (13, b"")]:
            with self.subTest(field=field), self.assertRaises(ValueError):
                self.fields[field] = value
                self.plan()
            self.setUp()

    def calling(self, stage="vertex", drop=(), extra=()):
        """A stage that calls dynamic library functions: Apple's call context
        words, then buffer 3's pointer, the context flag at u96."""
        context = CALL_CONTEXT[stage]
        size = max(context) + 8
        words = [{0: 5, 1: s, 2: o // 4} for o, s in context.items() if o not in drop]
        words += [{0: 0, 1: w, 2: o // 4} for o, w in CALL_WORDS.items()]
        self.ld = flatbuffer({0: {2: stage.encode(), 6: 64, 7: b"test", 13: 5}})
        self.fields = {
            1: 64,
            2: [{0: 3, 2: (size + 8) // 4, 3: 0}, {0: 5, 1: 65, 2: 1, 3: 48}, *extra],
            3: size + 8, 4: words + [{0: 5, 1: 3, 2: size // 4}],
            26: [{0: b"agc.main.constant_program", 3: [size // 2 - 4 + i for i in range(4)]}],
        }
        return decode(flatbuffer({0: self.fields}), self.ld, stage, "test", calls={"gprs": 24})

    def test_call_context(self):
        for stage, record in (("vertex", 152), ("fragment", 160)):
            for drop in ((), (120,)):
                with self.subTest(stage=stage, drop=drop):
                    plan = self.calling(stage, drop)
                    calls = [p for p in plan["pointers"] if "call" in p]
                    self.assertEqual([p["start_halfs"] for p in calls],
                                     [o // 2 for o in sorted(CALL_CONTEXT[stage]) if o not in drop])
                    self.assertEqual([p["start_halfs"] for p in calls if p["call"] == "record"], [record // 2])
                    self.assertEqual(plan["pointers"][-1], {"slot": 3, "start_halfs": record // 2 + 4, "flags": 0})
                    self.assertEqual(plan["call_flag"], 96)
                    self.assertIn({"start_halfs": 96, "size_halfs": 2, "literal_hex": "00000000"}, plan["ranges"])
        # The plain decode refuses the context, and keeps its form without calls.
        self.calling()
        with self.assertRaisesRegex(ValueError, "invalid pointer table entry"):
            decode(flatbuffer({0: self.fields}), self.ld, "vertex", "test")
        self.setUp()
        self.assertNotIn("call_flag", self.plan())

    def test_call_flag_pointer(self):
        # A fragment whose constant program loads a buffer also points at the flag's source
        # past the context: that pointer reads the zero record.
        self.calling("fragment")
        size = max(CALL_CONTEXT["fragment"]) + 8
        self.fields[2][0] = {0: 3, 2: (size + 16) // 4, 3: 0}
        self.fields[3] = size + 16
        self.fields[4].append({0: 5, 1: 65, 2: size // 4 + 2})
        plan = decode(flatbuffer({0: self.fields}), self.ld, "fragment", "test", calls={"gprs": 24})
        self.assertEqual(plan["pointers"][-2:], [
            {"slot": 3, "start_halfs": size // 2, "flags": 0},
            {"slot": 65, "start_halfs": size // 2 + 4, "flags": 0, "call": "flag"}])
        self.assertEqual(plan["call_flag"], 96)

    def test_call_word_gap(self):
        # g15s: a fifth driver word past the context, after the flag's pointer, is a gap.
        self.calling()
        size = max(CALL_CONTEXT["vertex"]) + 8
        self.fields[2][0] = {0: 3, 2: (size + 16) // 4, 3: 0}
        self.fields[3] = size + 16
        self.fields[4].append({0: 0, 1: CALL_WORDS[88] | 4, 2: size // 4 + 2})
        plan = decode(flatbuffer({0: self.fields}), self.ld, "vertex", "test", calls={"gprs": 24})
        self.assertEqual(plan["pointers"][-1], {"slot": 3, "start_halfs": size // 2, "flags": 0})
        # Only a driver word, inside the table.
        for word in ({0: 0, 1: 7, 2: size // 4 + 2}, {0: 0, 1: CALL_WORDS[88] | 4, 2: size // 4 + 4},
                     {0: 0, 1: CALL_WORDS[88] | 4, 2: size // 4 + 2, 3: 1}):
            with self.subTest(word=word), self.assertRaisesRegex(ValueError, "invalid pointer table entry"):
                self.fields[4][-1] = word
                decode(flatbuffer({0: self.fields}), self.ld, "vertex", "test", calls={"gprs": 24})

    def test_call_context_refusals(self):
        with self.assertRaisesRegex(ValueError, "unsupported call context layout"):
            self.calling(drop=(8,))
        with self.assertRaisesRegex(ValueError, "unsupported call context layout"):
            self.calling("fragment", drop=(144,))
        with self.assertRaisesRegex(ValueError, "invalid call context flag"):
            self.calling(extra=[{0: 5, 1: 65, 2: 1, 3: 50}])
        self.calling()
        with self.assertRaisesRegex(ValueError, "no call context"):
            decode(flatbuffer({0: self.fields}), flatbuffer({0: {2: b"compute", 6: 64, 7: b"test", 13: 5}}),
                   "compute", "test", calls={"gprs": 2})
        self.fields[2] = self.fields[2][:1]
        with self.assertRaisesRegex(ValueError, "missing call context flag"):
            decode(flatbuffer({0: self.fields}), self.ld, "vertex", "test", calls={"gprs": 24})

    def test_image_heap_index(self):
        # is_null_texture(): ImageHeapIndex of Metal texture 5 and of the null sentinel.
        self.fields[2].append({0: 0, 2: 2, 3: 10})
        self.fields[10] = [{0: 93, 1: 5}, {0: 93, 1: 0x400000, 2: 1}]
        plan = self.plan()
        self.assertIn({"start_halfs": 20, "size_halfs": 4, "image_heap_index": [5, 0x400000]},
                      plan["ranges"])
        for heap in ([{0: 94, 1: 5}, {0: 93, 1: 0x400000, 2: 1}],
                     [{0: 93, 1: 5}, {0: 93, 1: 0x400000, 2: 2}], [{0: 93, 1: 5}]):
            with self.subTest(heap=heap), self.assertRaises(ValueError):
                self.fields[10] = heap
                self.plan()
        self.setUp()
        self.fields[10] = [{0: 93, 1: 5}]
        with self.assertRaises(ValueError):
            self.plan()

    def test_refused_constants_are_named(self):
        # modern-raster: vertex amplification (84) and layer / viewport index output (108) say what they are.
        for kind, word in ((84, "amplification"), (108, "render_target_array_index")):
            self.setUp()
            self.fields[2].append({0: 0, 2: 1, 3: 10})
            self.fields[10] = [{0: kind}]
            with self.subTest(kind=kind), self.assertRaisesRegex(ValueError, word):
                self.plan()

    def test_amplification_driver_words(self):
        # modern-raster: with driver values, 84 (view count) and 108 (layer / viewport word) become literals next to
        # image-heap words, one load per word; a word no constant names is zero and must not be a preamble input.
        self.fields[1] = 14
        self.fields[2].append({0: 0, 2: 3, 3: 10})
        self.fields[10] = [{0: 84}, {0: 93, 1: 5, 2: 1}]
        driver = {"view": 2, "layered": True, "layer_viewport": 0xffffffff}
        plan = decode(flatbuffer({0: self.fields}), self.ld, "vertex", "test", driver)
        self.assertEqual([r for r in plan["ranges"] if r["start_halfs"] >= 20], [
            {"start_halfs": 20, "size_halfs": 2, "literal_hex": "02000000"},
            {"start_halfs": 22, "size_halfs": 2, "image_heap_index": [5]},
            {"start_halfs": 24, "size_halfs": 2, "literal_hex": "00000000"},
        ])
        self.fields[10] = [{0: 84}, {0: 108, 2: 2}]
        plan = decode(flatbuffer({0: self.fields}), self.ld, "vertex", "test", driver)
        self.assertIn({"start_halfs": 24, "size_halfs": 2, "literal_hex": "ffffffff"}, plan["ranges"])
        # the unnamed word 1 (halves 22, 23) read by the constant program
        self.fields[26] = [{0: b"agc.main.constant_program", 3: [4, 5, 6, 7, 22]}]
        with self.assertRaisesRegex(ValueError, "unnamed driver word"):
            decode(flatbuffer({0: self.fields}), self.ld, "vertex", "test", driver)
        # 108 without a named output is LayeredVRREnabled, a literal 0 (no rate map); either constant without
        # driver values stays refused
        self.setUp()
        self.fields[2].append({0: 0, 2: 1, 3: 10})
        self.fields[10] = [{0: 108}]
        plan = decode(flatbuffer({0: self.fields}), self.ld, "vertex", "test", {"view": 1, "layered": False,
                                                                               "layer_viewport": None})
        self.assertIn({"start_halfs": 20, "size_halfs": 2, "literal_hex": "00000000"}, plan["ranges"])
        with self.assertRaisesRegex(ValueError, "render_target_array_index"):
            self.plan()

    def test_heap_mode_and_constant_data(self):
        # Argument-buffer stage: texture heap (47) and sampler heap (52)
        # pointers, a bound sampler's SamplerHeapIndex with its zero high
        # word, and a pointer to the constant literal data.
        self.fields[1] = 16
        self.fields[2][0] = {0: 3, 2: 4, 3: 2}
        self.fields[2].append({0: 0, 2: 2, 3: 10})
        self.fields[2].append({0: 9, 2: 2, 3: 12})
        self.fields[3] = 16
        self.fields[4] = [{0: 5, 1: 47}, {0: 5, 1: 52, 2: 2}]
        self.fields[10] = [{0: 113, 1: 3}]
        plan = self.plan()
        self.assertEqual([p["slot"] for p in plan["pointers"]], [47, 52])
        self.assertIn({"start_halfs": 20, "size_halfs": 4, "heap_index": [[113, 3], None]}, plan["ranges"])
        self.assertIn({"start_halfs": 24, "size_halfs": 4, "constant_data_hex": "0080ff43"}, plan["ranges"])
        # A sampler heap index needs a heap-mode stage; constant data a pointer-sized range.
        self.fields[4] = [{0: 5, 1: 7}]
        with self.assertRaises(ValueError):
            self.plan()
        self.fields[4] = [{0: 5, 1: 47}, {0: 5, 1: 52, 2: 2}]
        self.fields[2][-1] = {0: 9, 2: 1, 3: 12}
        with self.assertRaises(ValueError):
            self.plan()

    def test_blend_color_constant(self):
        # FragmentBlendColor: four floats Apple's fragment reads through a kind-0 range.
        self.ld = flatbuffer({0: {2: b"fragment", 6: 64, 7: b"test",
                                  9: 1 << 40, 10: 64, 12: 1 << 21, 13: 5}})
        self.fields[1] = 16
        self.fields[2].append({0: 0, 2: 4, 3: 10})
        self.fields[10] = [{0: 27}]
        plan = decode(flatbuffer({0: self.fields}), self.ld, "fragment", "test")
        self.assertIn({"start_halfs": 20, "size_halfs": 8, "blend_constant": True}, plan["ranges"])
        self.fields[2][-1][2] = 5
        self.fields[10] = [{0: 27}, {0: 93, 1: 5, 2: 4}]
        plan = decode(flatbuffer({0: self.fields}), self.ld, "fragment", "test")
        self.assertIn({"start_halfs": 20, "size_halfs": 8, "blend_constant": True}, plan["ranges"])
        self.assertIn({"start_halfs": 28, "size_halfs": 2, "image_heap_index": [5]}, plan["ranges"])
        for constants in ([{0: 27, 1: 1}], [{0: 27}, {0: 93, 1: 5, 2: 5}], [{0: 27, 2: 1}]):
            with self.subTest(constants=constants), \
                    self.assertRaisesRegex(ValueError, "unsupported driver constant"):
                self.fields[10] = constants
                decode(flatbuffer({0: self.fields}), self.ld, "fragment", "test")
        # Only a fragment reads the blend colour.
        self.ld = flatbuffer({0: {2: b"vertex", 6: 64, 7: b"test",
                                  9: 1 << 40, 10: 64, 12: 1 << 21, 13: 5}})
        self.fields[2][-1][2] = 4
        self.fields[10] = [{0: 27}]
        with self.assertRaisesRegex(ValueError, "unsupported driver constant"):
            self.plan()

    def test_attribute_stride_constant(self):
        # AttributeStride (131): a 64-bit word per dynamic-stride layout, its value the layout's buffer index.
        # Apple's range ends after the last one's low word (measured: dwords 0 and 2 in a range of three).
        self.fields[1] = 16
        self.fields[2].append({0: 0, 2: 1, 3: 10})
        self.fields[10] = [{0: 131, 1: 3}]
        self.assertIn({"start_halfs": 20, "size_halfs": 2, "attribute_stride": 3}, self.plan()["ranges"])
        for dwords, last in ((3, 2), (4, 4)):
            with self.subTest(dwords=dwords):
                self.fields[2][-1][2] = dwords
                self.fields[10] = [{0: 131, 1: 2}, {0: 131, 1: 5, 2: 2}]
                ranges = self.plan()["ranges"]
                self.assertIn({"start_halfs": 20, "size_halfs": 4, "attribute_stride": 2}, ranges)
                self.assertIn({"start_halfs": 24, "size_halfs": last, "attribute_stride": 5}, ranges)
        # Beside an image heap index: the stride's high word stays in the range.
        self.fields[2][-1][2] = 3
        self.fields[10] = [{0: 131, 1: 1}, {0: 93, 1: 4, 2: 2}]
        ranges = self.plan()["ranges"]
        self.assertIn({"start_halfs": 20, "size_halfs": 4, "attribute_stride": 1}, ranges)
        self.assertIn({"start_halfs": 24, "size_halfs": 2, "image_heap_index": [4]}, ranges)
        for count, constants in ((1, [{0: 131, 1: 31}]), (2, [{0: 131, 1: 2}, {0: 131, 1: 5, 2: 1}]),
                                 (1, [{0: 131, 1: 1}, {0: 93, 1: 4, 2: 2}]), (5, [{0: 131, 1: 2}])):
            with self.subTest(constants=constants), self.assertRaises(ValueError):
                self.fields[2][-1][2] = count
                self.fields[10] = constants
                self.plan()
        # A fragment stage has no vertex layout to read a stride of.
        self.ld = flatbuffer({0: {2: b"fragment", 6: 64, 7: b"test",
                                  9: 1 << 40, 10: 64, 12: 1 << 21, 13: 5}})
        self.fields[2][-1][2] = 1
        self.fields[10] = [{0: 131, 1: 3}]
        with self.assertRaisesRegex(ValueError, "attribute stride outside a vertex stage"):
            decode(flatbuffer({0: self.fields}), self.ld, "fragment", "test")

    def post(self, constants, dwords, live=(4, 5, 6, 7)):
        """A post-tessellation program: pointer table with slot 39 (the patch index buffer) and the driver range at
        half 20 of `dwords` dwords with `constants`."""
        ld = flatbuffer({0: {2: b"post-tessellation-vertex-hw", 6: 64, 7: b"test",
                             9: 1 << 40, 10: 64, 12: 1 << 21, 13: 5}, 6: {0: 1, 5: 2}})
        fields = dict(self.fields)
        fields.update({1: 16, 3: 16, 4: [{0: 5, 1: 7}, {0: 5, 1: 39, 2: 2}], 10: constants})
        fields[2] = [{0: 3, 2: 4, 3: 2}] + self.fields[2][1:] + [{0: 0, 2: dwords, 3: 10}]
        fields[26] = [{0: b"agc.main.constant_program", 3: list(live)}]
        return decode(flatbuffer({0: fields}), ld, "vertex", "test")

    def test_patch_id_beside_attribute_strides(self):
        # PatchID alone: one zero dword (no patch index buffer).
        plan = self.post([{0: 60, 1: 3}], 1)
        self.assertIn({"start_halfs": 20, "size_halfs": 2, "literal_hex": "00000000"}, plan["ranges"])
        self.assertEqual(plan["tessellation"], {"quads": True, "partition": 0, "step": 0})
        # Witnessed (g15s, g17s): PatchID at dword 0, the strides of buffers 0 and 1 at dwords 2 and 4, five
        # dwords; dword 1 is a zero hole.
        plan = self.post([{0: 60, 1: 3}, {0: 131, 1: 0, 2: 2}, {0: 131, 1: 1, 2: 4}], 5)
        self.assertEqual([r for r in plan["ranges"] if r["start_halfs"] >= 20], [
            {"start_halfs": 20, "size_halfs": 2, "literal_hex": "00000000"},
            {"start_halfs": 22, "size_halfs": 2, "literal_hex": "00000000"},
            {"start_halfs": 24, "size_halfs": 4, "attribute_stride": 0},
            {"start_halfs": 28, "size_halfs": 2, "attribute_stride": 1}])
        with self.assertRaisesRegex(ValueError, "unnamed driver word"):
            self.post([{0: 60, 1: 3}, {0: 131, 1: 0, 2: 2}], 3, live=(4, 5, 22))
        for constants, dwords in (([{0: 60, 1: 3}, {0: 93, 1: 4, 2: 2}], 3),
                                  ([{0: 60, 1: 3}, {0: 131, 1: 0, 2: 2}], 2),
                                  ([{0: 60, 1: 3, 2: 2}, {0: 131, 1: 0}], 4)):
            with self.subTest(constants=constants), self.assertRaises(ValueError):
                self.post(constants, dwords)

    def test_layered_vrr_constant(self):
        # LayeredVRREnabled (108): SceneKit's depth-only vertex reads it from dword 0 of its kind-0 range and names no
        # layer or viewport output, so it is a literal 0 (isim binds no rate map). A fragment stage's 108 and a
        # nonzero value stay refused.
        driver = {"view": 1, "layered": False, "layer_viewport": None}
        self.fields[1] = 16
        self.fields[2].append({0: 0, 2: 1, 3: 10})
        self.fields[10] = [{0: 108}]
        vertex = flatbuffer({0: {2: b"vertex", 6: 64, 7: b"test", 9: 1 << 40, 10: 64, 12: 1 << 21, 13: 5}})
        fragment = flatbuffer({0: {2: b"fragment", 6: 64, 7: b"test", 9: 1 << 40, 10: 64, 12: 1 << 21, 13: 5}})
        plan = decode(flatbuffer({0: self.fields}), vertex, "vertex", "test", driver)
        self.assertIn({"start_halfs": 20, "size_halfs": 2, "literal_hex": "00000000"}, plan["ranges"])
        with self.assertRaisesRegex(ValueError, "unsupported driver constant 108"):
            decode(flatbuffer({0: self.fields}), fragment, "fragment", "test", driver)
        # Beside an ImageHeapIndex, each keeps its own dword.
        self.fields[2][-1][2] = 2
        self.fields[10] = [{0: 108}, {0: 93, 1: 3, 2: 1}]
        plan = decode(flatbuffer({0: self.fields}), vertex, "vertex", "test", driver)
        self.assertIn({"start_halfs": 20, "size_halfs": 2, "literal_hex": "00000000"}, plan["ranges"])
        self.assertIn({"start_halfs": 22, "size_halfs": 2, "image_heap_index": [3]}, plan["ranges"])
        # A value names state isim does not have.
        self.fields[2][-1][2] = 1
        self.fields[10] = [{0: 108, 1: 1}]
        with self.assertRaisesRegex(ValueError, "unsupported driver constant"):
            decode(flatbuffer({0: self.fields}), vertex, "vertex", "test", driver)

    def test_launch_layout_follows_apple_release(self):
        md = {"GPU_METADATA": flatbuffer({0: {38: 368}}),
              "GPU_LD_MD": flatbuffer({1: {3: 17}}),
              "GPU_METADATA_2": flatbuffer({1: 0x2ff})}
        # A no-op blend: the slot is masked but Apple's fragment stores nothing.
        pipeline = {"color_attachments": [{"write_mask": 15}]}
        self.assertEqual(launch_layout(md, "fragment", pipeline)["color_classes"], 0)
        md["GPU_METADATA_2"] = flatbuffer({1: 0x2f3})
        self.assertEqual(launch_layout(md, "fragment", pipeline)["color_classes"], 1)
        for release in (0x2f3, 0xf3, 0x3f3):
            with self.subTest(release=hex(release)), \
                    self.assertRaisesRegex(ValueError, "pixel release mask disagrees"):
                md["GPU_METADATA_2"] = flatbuffer({1: release})
                mask = 0 if release == 0x2f3 else 15
                launch_layout(md, "fragment", {"color_attachments": [{"write_mask": mask}]})

    def test_launch_layout_owned_release(self):
        # RealityKit's PBR: release 0 is the default, so Apple omits root field 1
        # and the root is empty. The loader releases nothing and the masked
        # partitions bound the written ones.
        empty = bytes.fromhex("08000000" "04000600" "04000000" "0000")
        md = {"GPU_METADATA": flatbuffer({0: {38: 368}}),
              "GPU_LD_MD": flatbuffer({1: {3: 17}}),
              "GPU_METADATA_2": empty}
        for masks, classes in (([15], 1), ([0, 15], 2), ([15, 0, 0, 3], 1), ([], 0)):
            with self.subTest(masks=masks):
                pipeline = {"color_attachments": [{"write_mask": m} for m in masks]}
                self.assertEqual(launch_layout(md, "fragment", pipeline),
                                 {"staging_bytes": 368, "pixel_release_mask": "0x0",
                                  "color_classes": classes})

    def test_launch_layout(self):
        md = {"GPU_METADATA": flatbuffer({0: {38: 368}}),
              "GPU_LD_MD": flatbuffer({1: {3: 17}}),
              "GPU_METADATA_2": flatbuffer({1: 0x2f0})}
        self.assertEqual(launch_layout(md, "vertex", {}),
                         {"staging_bytes": 368, "vertex_output_words": 17})
        attachments = [{"write_mask": 15}, {"write_mask": 0}]
        pipeline = {"color_attachments": attachments}
        layout = launch_layout(md, "fragment", pipeline)
        self.assertEqual(layout["pixel_release_mask"], "0x2f0")
        self.assertEqual(layout["color_classes"], 1)
        attachments.reverse()
        # Written attachments and owned partitions are independent (raster order groups).
        self.assertEqual(launch_layout(md, "fragment", pipeline)["color_classes"], 2)
        md["GPU_METADATA_2"] = flatbuffer({1: 0x2cf})
        self.assertEqual(launch_layout(md, "fragment", pipeline)["color_classes"], 2)
        for bad in (0x0f3, 0x2f1, 0x3f3):
            md["GPU_METADATA_2"] = flatbuffer({1: bad})
            with self.subTest(release=hex(bad)), self.assertRaises(ValueError):
                launch_layout(md, "fragment", pipeline)

    def test_loader_mask(self):
        from bindings import loader_mask, loader_partitions
        # Apple's own masks for whole partitions are Borealis' masks.
        for release, parts in ((0x2f3, 1), (0x2f2, 1), (0x2f0, 1), (0x2cf, 2), (0x2c3, 3),
                               (0x23f, 4), (0x233, 5), (0x20f, 6), (0x203, 7), (0x232, 5)):
            self.assertEqual(loader_mask(release), release)
            self.assertEqual(loader_partitions(release), parts)
        # A read-only [[color(1)]] keeps class 0x10 only: Borealis keeps the partition.
        self.assertEqual(loader_mask(0x2e3), 0x2c3)
        self.assertEqual(loader_partitions(0x2e3), 3)
        # A fragment with calls keeps classes 0 and 1 beside any colour partitions.
        for release, parts in ((0x2cc, 2), (0x23c, 4), (0x20c, 6), (0x2c0, 3), (0x230, 5), (0x200, 7)):
            with self.subTest(release=hex(release)):
                self.assertEqual(loader_mask(release), release)
                self.assertEqual(loader_partitions(release), parts)
        self.assertEqual(loader_mask(0x2e0), 0x2c0)
        # Class 1 never goes alone, and nothing that keeps the two leaves every colour to the loader.
        for bad in (0x2f1, 0x2c1, 0x201, 0x2fd, 0x2fc, 0x0f0, 0x3f0):
            with self.subTest(bad=hex(bad)), self.assertRaises(ValueError):
                loader_mask(bad)

    def test_bad_promotion(self):
        for field, value in [(0, 7), (2, 0), (3, 2), (3, 12)]:
            with self.subTest(field=field, value=value), self.assertRaises(ValueError):
                self.fields[2][1][field] = value
                self.plan()
            self.setUp()

    def test_bad_live_in(self):
        self.fields[26][0][3] = [10]
        with self.assertRaises(ValueError):
            self.plan()

    def test_mismatched_or_truncated_linker(self):
        with self.assertRaises(ValueError):
            decode(flatbuffer({0: self.fields}), self.ld, "fragment", "test")
        self.ld = self.ld[:16]
        with self.assertRaises(ValueError):
            self.plan()


if __name__ == "__main__":
    unittest.main()
