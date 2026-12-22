"""suite/precheck.py: a kernel linked against a dynamic library sends it as the second stage, as mtlvk's
dynamic_record does (synthetic metallib containers: header file_type and the HDYN region's NAME/DYNL tags); a
[[stage_in]] kernel's stage input descriptor goes into the compute request's JSON, as mtlvk's compute_state writes
it."""
import json
import os
import subprocess
import sys
import unittest
from struct import pack
from unittest.mock import patch

sys.path[:0] = [os.path.join(os.path.dirname(os.path.abspath(__file__)), "suite")]
import precheck  # noqa: E402
import wire  # noqa: E402


def tag(fourcc, value):
    data = value.encode() + b"\0"
    return fourcc + pack("<H", len(data)) + data


def metallib(file_type, name=None, deps=()):
    region = b"".join([tag(b"NAME", name)] if name else []) + b"".join(tag(b"DYNL", d) for d in deps) + b"ENDT"
    head = bytearray(b"MTLB" + bytes(0x58 - 4))
    head[10] = file_type
    ext = b"HDYN" + pack("<H", 16)
    at = 0x58 + len(ext) + 16 + 4
    return bytes(head) + ext + pack("<QQ", at, len(region)) + b"ENDT" + region


class StageInputRequest(unittest.TestCase):
    def test_stage_input_reaches_the_request_json(self):
        import case
        si = case.StageInput([(2, wire.STRIDE_DYNAMIC, wire.STEP_GRID_Y, 1), (1, 8, wire.STEP_GRID_X, 1)],
                             [(1, "UInt", 4, 2), (0, "Float", 0, 1)])
        stage = precheck.stage_input(pack("<QQII", 7, 9, 64, 0) + si.encode(), 24)
        self.assertEqual(stage, {
            "index_type": wire.U16, "index_buffer_index": 0,
            "layouts": [{"index": 1, "stride": 8, "step_function": wire.STEP_GRID_X, "step_rate": 1},
                        {"index": 2, "stride": None, "step_function": wire.STEP_GRID_Y, "step_rate": 1}],
            "attributes": [{"index": 0, "format": wire.VF["Float"], "offset": 0, "buffer_index": 1},
                           {"index": 1, "format": wire.VF["UInt"], "offset": 4, "buffer_index": 2}]})
        req = precheck.compute_request(b"MTLB", "k", 64, False, [], stage=stage)
        self.assertIn(b"compute 64 multiple false stage_input Some constants", req)
        self.assertIn(json.dumps({"constants": [], "stage_input": stage}, separators=(",", ":")).encode(), req)
        plain = precheck.compute_request(b"MTLB", "k", 64, False, [])
        self.assertIn(b"stage_input None", plain)
        self.assertNotIn(b'"stage_input"', plain)

    def test_apple_script_takes_positional_slots_and_a_dynamic_stride(self):
        import case
        si = case.StageInput([(2, wire.STRIDE_DYNAMIC, wire.STEP_GRID_Y, 1)], [(1, "UInt", 4, 2)])
        s = si.script()
        self.assertEqual(s["layouts"][2], {"stride": (1 << 64) - 1, "step_rate": 1,
                                           "step_function": "ThreadPositionInGridY"})
        self.assertEqual(s["layouts"][0]["stride"], 0)
        self.assertEqual(s["attributes"], [{"format": "Invalid", "offset": 0, "buffer_index": 0},
                                           {"format": "UInt", "offset": 4, "buffer_index": 2}])
        with self.assertRaises(ValueError):
            case.StageInput([(1, 8, wire.STEP_GRID_X, 1)], [(0, "Float", 0, 2)])


class DynamicRecord(unittest.TestCase):
    def test_linkage(self):
        self.assertEqual(precheck.linkage(metallib(2, "libA.metallib")), (2, "libA.metallib", []))
        self.assertEqual(precheck.linkage(metallib(0, deps=["libA.metallib", "libB.metallib"])),
                         (0, None, ["libA.metallib", "libB.metallib"]))
        self.assertEqual(precheck.linkage(b"not a metallib"), (None, None, []))

    def test_record_follows_link_order_and_first_library(self):
        a1, a2 = metallib(2, "libA.metallib"), metallib(2, "libA.metallib") + b"x"
        b, ex = metallib(2, "libB.metallib"), metallib(0, "libB.metallib")
        kernel = metallib(0, deps=["libB.metallib", "libA.metallib", "libC.metallib"])
        libs = {3: kernel, 5: ex, 7: b, 9: a1, 11: a2}
        self.assertEqual(precheck.dynamic_record(libs, kernel),
                         wire.u32(len(b)) + b + wire.u32(len(a1)) + a1)
        self.assertEqual(precheck.dynamic_record(libs, metallib(0)), b"")

    def test_compute_request_second_stage(self):
        kernel, dy = metallib(0, deps=["libA.metallib"]), metallib(2, "libA.metallib")
        record = precheck.dynamic_record({1: dy, 2: kernel}, kernel)
        req = precheck.compute_request(kernel, "k", 64, False, [], dynamic=record)
        self.assertTrue(req.endswith(wire.u32(len(record)) + record))
        self.assertTrue(precheck.compute_request(kernel, "k", 64, False, []).endswith(wire.u32(0)))

    def test_render_record_follows_the_accept_record(self):
        # Both stages' libraries name their dynamic libraries; each install name goes once.
        vs, fs = metallib(0, deps=["libA.metallib"]), metallib(0, deps=["libA.metallib", "libB.metallib"])
        a, b = metallib(2, "libA.metallib"), metallib(2, "libB.metallib")
        record = precheck.dynamic_record({1: a, 2: b, 3: vs, 4: fs}, vs, fs)
        self.assertEqual(record, wire.u32(len(a)) + a + wire.u32(len(b)) + b)
        self.assertEqual(precheck.dynamic_record({1: a, 3: vs}, vs, None), wire.u32(len(a)) + a)
        req = precheck.Request(b"records")
        req.dynamic = record
        sent = []

        def run(argv, input, **kwargs):
            sent.append(input)
            return subprocess.CompletedProcess(argv, 1, b"", b"native AGX worker: refused")

        with patch.object(precheck.subprocess, "run", run):
            precheck.run("worker", ("case", "v", "f", req, "colors []"), b"ISR1 RC")
            precheck.run("worker", ("case", "v", "f", req, "colors []"))
        self.assertEqual(sent, [b"records" + wire.u32(7) + b"ISR1 RC" + wire.u32(len(record)) + record,
                                b"records"])


if __name__ == "__main__":
    unittest.main()
