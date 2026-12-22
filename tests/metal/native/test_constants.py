"""Render function constants: mtlvk's Debug state, the specialized pipeline script."""
from pathlib import Path
from struct import pack
import tempfile
import unittest

import batch
from matrix import Case, FULL, debug_constants


def f32(x):
    return list(pack("<f", x))


class StageConstantsTests(unittest.TestCase):
    def test_round_trip(self):
        text = debug_constants([(2, "Float", f32(0.5)), ("kCount", "Int", [3, 0, 0, 0]), (0, "Bool", [1]),
                                ("kTint", "Float4", f32(1) + f32(0) + f32(0.5) + f32(1))])
        self.assertTrue(text.startswith("FunctionConstantValues { by_index: {0: FunctionConstantValue "
                                        "{ ty: Bool, bytes: [1] }, 2: "))
        index = lambda i: {"id_type": "FunctionConstantIndex", "id": {"data": i}}
        name = lambda n: {"id_type": "FunctionConstantName", "id": n}
        self.assertEqual(batch.stage_constants(text), [
            dict(index(0), value_type="ConstantBool", value={"data": True}),
            dict(index(2), value_type="ConstantFloat", value={"data": 0.5}),
            dict(name("kCount"), value_type="ConstantInt", value={"data": 3}),
            dict(name("kTint"), value_type="ConstantFloat4", value={"data": [1.0, 0.0, 0.5, 1.0]}),
        ])

    def test_empty(self):
        self.assertEqual(batch.stage_constants(batch.EMPTY_CONSTANTS), [])
        self.assertEqual(debug_constants([]), batch.EMPTY_CONSTANTS)

    def test_refusals(self):
        value = "FunctionConstantValue { ty: Int, bytes: [1, 0, 0, 0] }"
        for text, message in (
                ("FunctionConstantValues { by_index: {...}, by_name: {...} }", "invalid function constants"),
                (f"FunctionConstantValues {{ by_index: {{0: {value} 1: {value}}}, by_name: {{}} }}",
                 "invalid function constants"),
                (f"FunctionConstantValues {{ by_index: {{}}, by_name: {{\"a b\": {value}}} }}",
                 "invalid function constants"),
                ("FunctionConstantValues { by_index: {0: FunctionConstantValue { ty: Struct, bytes: [] }}, "
                 "by_name: {} }", "unsupported function constant type"),
                ("FunctionConstantValues { by_index: {0: FunctionConstantValue { ty: UChar, bytes: [256] }}, "
                 "by_name: {} }", "invalid function constants"),
                ("FunctionConstantValues { by_index: {0: FunctionConstantValue { ty: Int, bytes: [1, 0] }}, "
                 "by_name: {} }", "function constant size")):
            with self.subTest(text=text), self.assertRaisesRegex(ValueError, message):
                batch.stage_constants(text)


class ScriptTests(unittest.TestCase):
    PIPELINE = {"vertex_function": "vs", "fragment_function": "fs", "raster_sample_count": 1}

    def test_plain(self):
        self.assertEqual(batch.render_script(dict(self.PIPELINE), False),
                         {"pipelines": {"render_pipelines": [self.PIPELINE]}})

    def test_specialized(self):
        values = [{"id_type": "FunctionConstantIndex", "id": {"data": 0},
                   "value_type": "ConstantBool", "value": {"data": True}}]
        pipeline = dict(self.PIPELINE, function_constants={"vertex": [], "fragment": values})
        script = batch.render_script(pipeline, True)
        entry, = script["pipelines"]["render_pipelines"]
        self.assertEqual(entry, dict(self.PIPELINE, vertex_function="alias:V#vs__isim_specialized",
                                     fragment_function="alias:F#fs__isim_specialized"))
        self.assertEqual(script["libraries"], {
            "specialized_functions": [
                {"label": "V", "function": "vs", "specialized_name": "vs__isim_specialized",
                 "constant_values": []},
                {"label": "F", "function": "alias:FL#fs", "specialized_name": "fs__isim_specialized",
                 "constant_values": values}],
            "paths": [{"label": "FL", "path": "fragment.metallib"}]})
        # The descriptor itself keeps the plain names for the import checks.
        self.assertEqual(pipeline["vertex_function"], "vs")

    def test_vertex_only(self):
        script = batch.render_script({"vertex_function": "vs"}, True)
        self.assertNotIn("paths", script["libraries"])
        self.assertEqual(len(script["libraries"]["specialized_functions"]), 1)


class DescriptorTests(unittest.TestCase):
    def descriptor(self, constants):
        case = Case("t", "", [(0, "BGRA8Unorm", 15, None)], vs=FULL, constants=constants)
        text, state = case.files()
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "5000.txt"
            path.write_text(text)
            path.with_suffix(".state").write_text(state)
            return batch.descriptor(path)[1]

    def test_constants(self):
        self.assertNotIn("function_constants", self.descriptor({}))
        pipeline = self.descriptor({"vertex": [("kShift", "Bool", [1])]})
        self.assertEqual(pipeline["function_constants"]["fragment"], [])
        self.assertEqual(pipeline["function_constants"]["vertex"][0]["id"], "kShift")


if __name__ == "__main__":
    unittest.main()
