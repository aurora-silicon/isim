"""Post-tessellation vertex functions on the native path (mesh_tess.md): the header's tess suffix, the
GPU_LD_MD tessellation table and the ISR2 TESS record."""
from struct import pack
import unittest

import batch
import bindings
import dynamic
import vertex

HEADER = "colors [70] depth 0 stencil 0 samples 1 topo 3 vd 0 layouts 0 attrs 0 a2c 0 a2o 0 raster 1"


def linker(fields):
    """A GPU_LD_MD root whose table 6 holds `fields` ({index: u8})."""
    n = max(fields) + 1 if fields else 1
    sub_vt = pack("<HH", 4 + 2 * n, 8) + b"".join(
        pack("<H", 4 + sorted(fields).index(i)) if i in fields else b"\0\0" for i in range(n))
    sub_body = bytes(fields[i] for i in sorted(fields)).ljust(4, b"\0")
    root_vt = pack("<HH", 18, 8) + b"\0\0" * 6 + pack("<H", 4)
    data = bytearray(pack("<I", 24) + root_vt.ljust(20, b"\0"))
    assert len(data) == 24
    sub_vt_at = 32
    sub_at = sub_vt_at + len(sub_vt) + (-(sub_vt_at + len(sub_vt)) % 4)
    data += pack("<iI", 24 - 4, sub_at - 28)
    data += sub_vt.ljust(sub_at - sub_vt_at, b"\0")
    data += pack("<i", sub_at - sub_vt_at) + sub_body
    return bytes(data)


class TessHeader(unittest.TestCase):
    def test_suffix(self):
        m = batch.HEADER.fullmatch(HEADER + " tess 1 1 0 16 0 0 0")
        self.assertEqual(batch.tessellation(m.groups()[11:18]), {
            "max_tessellation_factor": 16, "tessellation_partition_mode": "Integer",
            "tessellation_factor_step_function": "PerPatch", "tessellation_output_winding_order": "Clockwise",
            "tessellation_control_point_index_type": "None", "tessellation_factor_format": "Half",
            "tessellation_factor_scale_enabled": False})
        m = batch.HEADER.fullmatch(HEADER + " tess 3 3 0 64 1 2 1")
        t = batch.tessellation(m.groups()[11:18])
        self.assertEqual((t["tessellation_partition_mode"], t["tessellation_factor_step_function"],
                          t["tessellation_output_winding_order"], t["tessellation_control_point_index_type"],
                          t["tessellation_factor_scale_enabled"]),
                         ("FractionalEven", "PerPatchAndPerInstance", "CounterClockwise", "UInt32", True))

    def test_absent_suffix_keeps_old_headers(self):
        m = batch.HEADER.fullmatch(HEADER)
        self.assertIsNotNone(m)
        self.assertIsNone(m[12])

    def test_refusals(self):
        for values in ("0 0 0 16 0 0 0", "4 0 0 16 0 0 0", "1 4 0 16 0 0 0", "1 1 1 16 0 0 0",
                       "1 1 0 0 0 0 0", "1 1 0 65 0 0 0", "1 1 0 16 2 0 0", "1 1 0 16 0 3 0",
                       "1 1 0 16 0 0 2"):
            with self.assertRaises(ValueError, msg=values):
                batch.tessellation(values.split())


class TessLinker(unittest.TestCase):
    def test_quad_and_triangle(self):
        self.assertEqual(bindings.tessellation(linker({0: 1, 1: 1, 2: 1, 5: 2})),
                         {"quads": True, "partition": 1, "step": 1})
        self.assertEqual(bindings.tessellation(linker({1: 1, 2: 1, 5: 2})),
                         {"quads": False, "partition": 1, "step": 1})

    def test_partition_and_step(self):
        # Pow2 and Constant are 0, so FlatBuffers omits their fields.
        self.assertEqual(bindings.tessellation(linker({0: 1, 5: 2})), {"quads": True, "partition": 0, "step": 0})
        self.assertEqual(bindings.tessellation(linker({0: 1, 1: 3, 2: 3, 5: 2})),
                         {"quads": True, "partition": 3, "step": 3})

    def test_unwitnessed_fields_refused(self):
        for fields in ({0: 1, 1: 1, 2: 1, 5: 3}, {0: 1, 1: 1, 2: 1, 3: 1, 5: 2}, {0: 2, 1: 1, 2: 1, 5: 2},
                       {0: 1, 1: 4, 2: 1, 5: 2}, {0: 1, 1: 1, 2: 4, 5: 2}, {0: 1, 1: 1, 2: 1}):
            with self.assertRaises(ValueError, msg=fields):
                bindings.tessellation(linker(fields))


class TessRecord(unittest.TestCase):
    def test_record(self):
        self.assertEqual(dynamic.TESS, 0x21)
        self.assertEqual(dynamic.tess_record({"quads": True}), b"\1")
        self.assertEqual(dynamic.tess_record({"quads": False}), b"\0")
        blob = dynamic.container(b"core", [(dynamic.TESS, dynamic.tess_record({"quads": True}))])
        self.assertEqual(blob[:5], b"ISR2\2")
        self.assertIn(pack("<BH", 0x21, 1) + b"\1", blob)


def metallib(functions):
    """A minimal metallib function list: (name, TESS byte or None) per function."""
    entries = b""
    for name, tess in functions:
        tags = b"NAME" + pack("<H", len(name) + 1) + name.encode() + b"\0"
        if tess is not None:
            tags += b"TESS" + pack("<H", 1) + bytes([tess])
        tags += b"ENDT"
        entries += pack("<I", 4 + len(tags)) + tags
    flist = 0x58
    head = b"MTLB" + bytes(0x14) + pack("<8Q", flist, 0, 0, 0, 0, 0, 0, 0)
    return head.ljust(flist, b"\0") + pack("<I", len(functions)) + entries


class TessStageIn(unittest.TestCase):
    def test_patch_tag(self):
        lib = metallib([("frag", None), ("quad4", 4 << 2 | 2), ("tri", 3 << 2 | 1), ("any", 63 << 2 | 2)])
        self.assertEqual(vertex.patch_tag(lib, "quad4"), (True, 4))
        self.assertEqual(vertex.patch_tag(lib, "tri"), (False, 3))
        self.assertEqual(vertex.patch_tag(lib, "any"), (True, None))
        self.assertIsNone(vertex.patch_tag(lib, "frag"))
        with self.assertRaises(ValueError):
            vertex.patch_tag(lib, "missing")
        with self.assertRaises(ValueError):
            vertex.patch_tag(metallib([("bad", 4 << 2 | 3)]), "bad")

    def test_patch_layouts(self):
        def vd(*layouts):
            return {"vertex_descriptor": {"layouts": [
                {"stride": s, "step_rate": 1, "step_function": f} for s, f in layouts]}}
        pipe = vd((8, "PerPatchControlPoint"), (16, "PerPatch"), (0, "PerVertex"), (4, "PerInstance"))
        # slots: Metal buffer slot by dense binding; pointers: slots the stage addresses
        self.assertEqual(vertex.patch_layouts(pipe, [1, 0, 3], [39, 0, 1, 3], 4), [(1, 32), (0, 16)])
        self.assertEqual(vertex.patch_layouts(pipe, [0], [39, 0], 16), [(0, 128)])
        with self.assertRaises(ValueError):  # control points without a declared count
            vertex.patch_layouts(pipe, [0, 1], [0, 1], None)
        with self.assertRaises(ValueError):  # no vertex ID behind a fetched PerVertex layout
            vertex.patch_layouts(vd((8, "PerVertex")), [0], [0], 4)
        with self.assertRaises(ValueError):
            vertex.patch_layouts(pipe, [1], [0, 1], 4)

    def test_record_with_layouts(self):
        self.assertEqual(dynamic.tess_record({"quads": True}, [(0, 32), (1, 16)]),
                         bytes.fromhex("010200200000000110000000"))
        self.assertEqual(dynamic.tess_record({"quads": False}, []), b"\0")
        with self.assertRaises(ValueError):
            dynamic.tess_record({"quads": True}, [(32, 4)])
        with self.assertRaises(ValueError):
            dynamic.tess_record({"quads": True}, [(0, 0)])


if __name__ == "__main__":
    unittest.main()
