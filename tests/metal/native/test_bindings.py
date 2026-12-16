"""CPU-only binding tests. All tables are synthetic, without runtime data."""
import struct
import unittest

from bindings import decode, launch_layout


def flatbuffer(fields):
    """Build a test table. Dictionaries are tables, lists are offset vectors."""
    data = bytearray(8)

    def emit(value, pos):
        if isinstance(value, int):
            struct.pack_into("<Q" if value > 0xffffffff else "<I", data, pos, value)
            return
        if isinstance(value, dict):
            offsets = [0] * (max(value) + 1)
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

    def test_invalid_plans(self):
        for field, value in [(1, 8), (3, 4), (4, []), (13, b"")]:
            with self.subTest(field=field), self.assertRaises(ValueError):
                self.fields[field] = value
                self.plan()
            self.setUp()

    def test_launch_layout(self):
        md = {"GPU_METADATA": flatbuffer({0: {38: 368}}),
              "GPU_LD_MD": flatbuffer({1: {3: 17}}),
              "GPU_METADATA_2": flatbuffer({1: 0x2f0})}
        self.assertEqual(launch_layout(md, "vertex", {}),
                         {"staging_bytes": 368, "vertex_output_words": 17})
        attachments = [{"write_mask": "All"}, {"write_mask": "None"}]
        pipeline = {"color_attachments": attachments}
        layout = launch_layout(md, "fragment", pipeline)
        self.assertEqual(layout["pixel_release_mask"], "0x2f0")
        self.assertEqual(layout["color_classes"], 1)
        attachments.reverse()
        with self.assertRaises(ValueError):
            launch_layout(md, "fragment", pipeline)
        md["GPU_METADATA_2"] = flatbuffer({1: 0x2cf})
        self.assertEqual(launch_layout(md, "fragment", pipeline)["color_classes"], 2)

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
