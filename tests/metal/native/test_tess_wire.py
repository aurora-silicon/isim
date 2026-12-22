"""Tessellation on the suite wire (suite/wire.py, case.py, precheck.py): RPS_NEW's tessellation block and render
commands 81-84 as linux/mtlvk/src/conn/tess.rs reads them (no GPU, no Apple toolchain)."""
from pathlib import Path
from struct import pack, unpack_from
import sys
import tempfile
import unittest
from unittest import mock

SUITE = Path(__file__).resolve().parent / "suite"
if str(SUITE) not in sys.path:
    sys.path.append(str(SUITE))

import case  # noqa: E402
import precheck  # noqa: E402
import ref  # noqa: E402
import wire  # noqa: E402

TESS = dict(max_tessellation_factor=16, tessellation_partition_mode="Integer",
            tessellation_factor_step_function="PerPatch", tessellation_output_winding_order="Clockwise",
            tessellation_control_point_index_type="None", tessellation_factor_format="Half",
            tessellation_factor_scale_enabled=False)


def body_of(data, op):
    (body,) = [b for _, o, b in precheck.records(data) if o == op]
    return body


class TessWire(unittest.TestCase):
    def test_block_is_tag_then_metal_values(self):
        self.assertEqual(wire.tess_block(TESS), pack("<8I", 0x53534554, 1, 1, 0, 16, 0, 0, 0))
        self.assertEqual(wire.tess_values({}), wire.TESS_DEFAULT)
        self.assertEqual(wire.tess_values(dict(tessellation_partition_mode="FractionalEven", max_tessellation_factor=64,
                                               tessellation_output_winding_order="CounterClockwise",
                                               tessellation_control_point_index_type="UInt32",
                                               tessellation_factor_scale_enabled=True,
                                               tessellation_factor_step_function="PerPatchAndPerInstance")),
                         (3, 3, 0, 64, 1, 2, 1))
        with self.assertRaises(ValueError):
            wire.tess_values({"tessellation_partition": "Integer"})
        with self.assertRaises(KeyError):
            wire.tess_values({"tessellation_partition_mode": "Odd"})

    def test_header_suffix_only_off_the_defaults(self):
        self.assertEqual(wire.tess_header(wire.TESS_DEFAULT), "")
        self.assertEqual(wire.tess_header(wire.tess_values(TESS)), " tess 1 1 0 16 0 0 0")

    def test_commands(self):
        self.assertEqual(wire.tess_factor_buffer(7, 8, 12), pack("<II", 81, 24) + pack("<QQII", 7, 8, 12, 0))
        self.assertEqual(wire.draw_patches(4, 1, 2, 0, 0, 3, 5), pack("<II", 82, 40) + pack("<6I2Q", 4, 1, 2, 3, 5, 0, 0, 0))
        self.assertEqual(wire.draw_indexed_patches(3, 0, 4, 9, 16, instances=2),
                         pack("<II", 83, 56) + pack("<6I4Q", 3, 0, 4, 2, 0, 0, 0, 0, 9, 16))
        self.assertEqual(wire.tess_factor_scale(2.5), pack("<II", 84, 8) + pack("<fI", 2.5, 0))


class TessPipeline(unittest.TestCase):
    def make(self, tess):
        with mock.patch.object(case, "compile_metal", lambda src, extra=(): b"MTLB-fake"):
            c = case.Case("unit_tess", "modern", "tessellation block", 4, 4)
            vs = c.function("vertex float4 @FN@() { return 0; }", "vertex")
            fs = c.function("fragment float4 @FN@() { return 0; }", "fragment")
            c.pipeline(vs, fs, ["BGRA8Unorm"], tess=tess)
            c.check("color", c.texture("BGRA8Unorm"), "BGRA8Unorm", ref.Image(4, 4, (0, 0, 0, 1)))
        return c

    def test_block_follows_the_vertex_descriptor(self):
        c = self.make(TESS)
        body = body_of(c.encode(), wire.RPS_NEW)
        self.assertEqual(len(body), 24 + 8 * 40 + 40 + 32)
        self.assertEqual(body[-32:], wire.tess_block(TESS))
        (render,) = [i["entry"] for i in c.apple_items if i["kind"] == "render"]
        for k, v in TESS.items():
            self.assertEqual(render[k], v)

    def test_no_tess_keeps_the_message(self):
        c = self.make(None)
        body = body_of(c.encode(), wire.RPS_NEW)
        self.assertEqual(len(body), 24 + 8 * 40 + 40)
        (render,) = [i["entry"] for i in c.apple_items if i["kind"] == "render"]
        self.assertNotIn("tessellation_partition_mode", render)

    def test_precheck_header_carries_the_fields(self):
        for tess, suffix in ((TESS, " tess 1 1 0 16 0 0 0"), ({}, ""), (None, "")):
            c = self.make(tess)
            with tempfile.TemporaryDirectory() as d:
                path = Path(d) / "unit_tess.s3d"
                path.write_bytes(c.encode())
                (item,) = [i for i in precheck.requests(path) if isinstance(i[3], bytes)]
            header = item[4]
            self.assertTrue(header.endswith("raster 1" + suffix), header)
            n = unpack_from("<I", item[3])[0]
            self.assertEqual(item[3][4:4 + n].decode().splitlines()[0], header)


if __name__ == "__main__":
    unittest.main()
