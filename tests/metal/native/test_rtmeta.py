"""CPU-only tests of the ray-tracing metadata decoder. All tables are synthetic."""
import unittest

import rtmeta
from test_bindings import flatbuffer


def pointers(stage, skip=(), users=((0, 168, 0), (1, 176, 1))):
    out = []
    for offset, slot in rtmeta.SLOTS[stage].items():
        if offset in skip:
            continue
        if isinstance(slot, str):
            out.append({0: 0, 1: rtmeta.RELOCATION_BASE[stage] | int(slot[1]), 2: offset // 4})
        else:
            out.append({0: 5, 1: slot, 2: offset // 4})
    for slot, offset, flags in users:
        out.append({0: 5, 1: slot, 2: offset // 4, 3: flags})
    return out


def kernel(stage="compute", table=184, dma=None, ptrs=None, rt=1):
    req, scalar = sorted(rtmeta.DRIVER_LOADS[stage])
    fields = {
        2: dma if dma is not None else [{0: 3, 2: table // 4, 3: 0},
                                         {0: 5, 1: req, 2: 2, 3: 54},
                                         {0: 5, 1: scalar, 2: 1, 3: 56}],
        3: table, 4: ptrs if ptrs is not None else pointers(stage),
        31: 48, 38: 12, 40: rt, 42: 12,
    }
    return flatbuffer({0: fields}), flatbuffer({0: {27: 72, 29: 1}})


class RtMetaTests(unittest.TestCase):
    def test_compute_layout(self):
        info = rtmeta.decode(*kernel(), "compute")
        self.assertTrue(info["admitted"])
        self.assertEqual(info["roles"][48], "request")
        self.assertEqual(info["roles"][64], "as_table")
        self.assertEqual(info["roles"][104], "scs_packed")
        self.assertEqual(info["roles"][144], "scs_parameters")
        self.assertEqual(info["users"], {0: 168, 1: 176})
        self.assertEqual((info["request_load"], info["scalar_load"]), (108, 112))
        self.assertEqual((info["ld27_rt_bytes"], info["ld29_rt"]), (72, 1))

    def test_agx3c_omits_one_entry(self):
        info = rtmeta.decode(*kernel(ptrs=pointers("compute", skip={120})), "compute")
        self.assertNotIn(120, info["roles"])

    def test_required_entry_missing(self):
        with self.assertRaisesRegex(ValueError, "missing runtime entries"):
            rtmeta.decode(*kernel(ptrs=pointers("compute", skip={64})), "compute")

    def test_moved_entry(self):
        ptrs = pointers("compute")
        for p in ptrs:
            if p[1] == 59:
                p[1] = 60
        with self.assertRaisesRegex(ValueError, "not the GEN1 layout"):
            rtmeta.decode(*kernel(ptrs=ptrs), "compute")

    def test_unknown_relocation(self):
        ptrs = pointers("compute")
        ptrs[11][1] = 0x83E00000
        with self.assertRaisesRegex(ValueError, "unknown relocation"):
            rtmeta.decode(*kernel(ptrs=ptrs), "compute")

    def test_relocation_must_be_driver_type(self):
        ptrs = pointers("compute")
        ptrs[11][0] = 5
        with self.assertRaisesRegex(ValueError, "source type"):
            rtmeta.decode(*kernel(ptrs=ptrs), "compute")

    def test_user_buffer_inside_runtime_words(self):
        with self.assertRaisesRegex(ValueError, "inside the runtime words"):
            rtmeta.decode(*kernel(ptrs=pointers("compute", skip={160}, users=((3, 160, 0),))),
                          "compute")

    def test_register_request_has_no_request_load(self):
        dma = [{0: 3, 2: 46, 3: 0}, {0: 5, 1: 62, 2: 1, 3: 52}]
        info = rtmeta.decode(*kernel(dma=dma), "compute")
        self.assertIsNone(info["request_load"])
        self.assertEqual(info["scalar_load"], 104)

    def test_scalar_load_required(self):
        dma = [{0: 3, 2: 46, 3: 0}, {0: 5, 1: 50, 2: 2, 3: 54}]
        with self.assertRaisesRegex(ValueError, "missing driver buffer load"):
            rtmeta.decode(*kernel(dma=dma), "compute")

    def test_driver_load_size(self):
        dma = [{0: 3, 2: 46, 3: 0}, {0: 5, 1: 50, 2: 1, 3: 54}, {0: 5, 1: 62, 2: 1, 3: 56}]
        with self.assertRaisesRegex(ValueError, "unexpected driver buffer load"):
            rtmeta.decode(*kernel(dma=dma), "compute")

    def test_fragment_decoded_not_admitted(self):
        info = rtmeta.decode(*kernel("fragment", ptrs=pointers("fragment", users=((0, 176, 0),))),
                             "fragment")
        self.assertFalse(info["admitted"])
        self.assertEqual(info["roles"][152], "fragment_152")
        self.assertEqual(info["users"], {0: 176})

    def test_plain_kernel(self):
        md, ld = kernel(rt=0, ptrs=[{0: 5, 1: 0, 2: 0}], dma=[{0: 3, 2: 2, 3: 0}], table=8)
        self.assertIsNone(rtmeta.decode(md, ld, "compute"))

    def test_runtime_words_without_intersect(self):
        with self.assertRaisesRegex(ValueError, "without has_intersect_ray"):
            rtmeta.decode(*kernel(rt=0), "compute")


if __name__ == "__main__":
    unittest.main()
