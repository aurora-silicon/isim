"""Synthetic tests for native graphics stage linkage, with no Apple binaries."""
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from bindings import Table
from linkage import launch, linkage_blob, relocate_vertex, varyings
from test_bindings import flatbuffer


def table(fields):
    return Table(bytes(flatbuffer(fields)))


def interface(slots, point=False, w=False):
    """Supply user varyings in argument order, with physical UVS word offsets."""
    entries = [{4: f"out{i}".encode(), 2: offset * 2, 3: mode}
               for i, (offset, _, mode) in enumerate(slots)]
    words = sum(width for _, width, _ in slots)
    cf = [{2: 1}] if w else []
    if point:
        cf.append({0: 5, 2: 2, 3: 1})
    base = int(w) + 2 * point
    for i, (_, width, _) in enumerate(slots):
        cf.append({0: 1, 1: i, 2: width, 3: base})
        base += width
    return ({9: entries, 2: int(point), 3: words + 4 + point}, {2: list(range(len(entries))), 3: entries},
            {0: base, 2: cf})


class LinkageTests(unittest.TestCase):
    def blob(self, data, *, linked_count=None):
        vertex, fragment, cf = data
        shader = {0: 4, 26: [{0: b"agc.main.constant_program", 2: 1, 3: []}]}
        # The empty root and the secondary linked coefficient
        # table at byte 32 have independent vtables in GPU_METADATA_2.
        linked = flatbuffer({1: cf[0] if linked_count is None else linked_count, 2: cf[2]})
        self.assertEqual(Table(linked).pos, 24)
        md2 = bytes.fromhex("0c000000080004000000000008000000") + linked[8:]
        with TemporaryDirectory() as tmp:
            directory = Path(tmp)
            (directory / "g15s.vertex.GPU_LD_MD").write_bytes(flatbuffer({1: vertex}))
            (directory / "g15s.fragment.GPU_LD_MD").write_bytes(flatbuffer({5: fragment}))
            (directory / "g15s.vertex.GPU_METADATA").write_bytes(flatbuffer({0: shader}))
            (directory / "g15s.fragment.GPU_METADATA").write_bytes(flatbuffer({0: shader, 2: cf}))
            (directory / "g15s.fragment.GPU_METADATA_2").write_bytes(md2)
            return linkage_blob(directory, "g15s")

    def test_dynamic_linkage(self):
        self.assertEqual(self.blob(interface([])), bytes([1, 0, 4, 0, 0]))
        self.assertEqual(self.blob(interface([(2, 2, 2), (0, 2, 2)])),
                         bytes([1, 0, 8, 4, 2, 1, 9, 0, 9]))
        point = interface([(0, 2, 0), (4, 2, 0), (2, 2, 0), (6, 2, 0), (8, 4, 0)],
                          point=True, w=True)
        self.assertEqual(self.blob(point),
                         bytes([1, 7, 17, 15, 5, 0, 1, 2, 1, 1, 1, 3, 1, 4, 3]))
        mixed = interface([(1, 1, 0), (0, 1, 0), (3, 1, 0), (4, 1, 1), (2, 1, 1)], w=True)
        self.assertEqual(self.blob(mixed),
                         bytes([1, 2, 9, 6, 5, 1, 0, 0, 0, 3, 0, 4, 4, 2, 4]))
        with self.assertRaisesRegex(ValueError, "linked coefficient"):
            self.blob(point, linked_count=14)
        with self.assertRaisesRegex(ValueError, "non-contiguous UVS"):
            self.blob(interface([(0, 2, 2), (1, 2, 2)]))

    def test_depth_and_reciprocal_w(self):
        vs, fs, cf = interface([], w=True)
        cf[0] = 2
        cf[2].insert(0, {0: 6, 2: 1, 3: 1})
        self.assertEqual(self.blob((vs, fs, cf)), bytes([1, 10, 4, 2, 0]))
        _, init, _ = varyings(*map(table, (vs, fs, cf)))
        self.assertIn(".reads_z = 1", init)
        self.assertLess(init.index(".offset = 3"), init.index(".offset = 2"))
        cf[2][0][3] = 0
        with self.assertRaises(ValueError):
            self.blob((vs, fs, cf))

    def test_units(self):
        shader = {0: 96, 14: 48, 31: 32, 37: 4, 38: 368, 41: 48, 42: 256,
                  26: [{0: b"agc.main.constant_program", 2: 94, 3: [8, 9, 10, 11]}]}
        self.assertEqual(launch(table(shader)), dict(gprs=192, pre_gprs=188, staging=184,
                                                   pre_staging=2, scratch=48, pre_scratch=32))
        for field, value in ((0, 129), (31, 16), (38, 365), (42, 400), (41, 52)):
            with self.subTest(field=field), self.assertRaises(ValueError):
                launch(table({**shader, field: value}))

    def test_point_and_reordered_coordinates(self):
        data = interface([(0, 2, 0), (4, 2, 0), (2, 2, 0), (6, 2, 0), (8, 4, 0)],
                         point=True, w=True)
        vs, fs, remap = varyings(*map(table, data))
        self.assertEqual(remap, {})
        self.assertIn("uvs->size = 17;", vs)
        self.assertIn("uvs->group_offs[UVS_PSIZ] = 16;", vs)
        self.assertIn(".nr_cf = 15, .nr_bindings = 7", fs)
        self.assertIn(".cf_base = 0, .count = 1, .slot = VARYING_SLOT_POS, .offset = 3", fs)
        self.assertIn(".cf_base = 1, .count = 2, .slot = VARYING_SLOT_PNTC", fs)
        for base, slot, width in [(3, 0, 2), (5, 2, 2), (7, 1, 2), (9, 3, 2), (11, 4, 4)]:
            self.assertIn(f".cf_base = {base}, .count = {width}, .slot = VARYING_SLOT_VAR0 + {slot}, "
                          ".smooth = 1, .perspective = 1", fs)

    def test_empty_and_linear(self):
        vs, fs, remap = varyings(*map(table, interface([])))
        self.assertIn("uvs->size = 4;", vs)
        self.assertEqual((fs, remap), ("", {}))
        _, fs, remap = varyings(*map(table, interface([(2, 2, 2), (0, 2, 2)])))
        self.assertEqual(remap, {})
        self.assertIn(".cf_base = 0, .count = 2, .slot = VARYING_SLOT_VAR0 + 1", fs)
        self.assertEqual(fs.count("interp.linear"), 2)

    def test_partition(self):
        data = interface([(1, 1, 0), (0, 1, 0), (3, 1, 0), (4, 1, 1), (2, 1, 1)], w=True)
        _, fs, remap = varyings(*map(table, data))
        self.assertEqual(fs.count("interp.flat"), 2)
        self.assertEqual([remap[i] for i in range(9)], [0, 1, 2, 3, 4, 5, 7, 6, 8])
        with self.assertRaises(ValueError):
            relocate_vertex("g15s", b"", remap, None)
        with self.assertRaises(ValueError):
            relocate_vertex("g15s", b"", {0: 0, 1: 0}, None)

    def test_refuse_invalid_interface(self):
        vs, fs, cf = interface([(0, 2, 2), (2, 2, 2)])
        invalid = [
            ({**vs, 3: 9}, fs, cf),
            (vs, {**fs, 3: fs[3][::-1]}, cf),
            (vs, {**fs, 2: [1, 0]}, cf),
            interface([(0, 2, 0)]),
            (vs, fs, {**cf, 0: 3}),
            (vs, fs, {**cf, 2: [cf[2][0], {**cf[2][1], 3: 1}]}),
            (vs, fs, {**cf, 2: [cf[2][0], {**cf[2][1], 1: 0}]}),
            interface([(0, 2, 2), (1, 2, 2)]),
            interface([(0, 1, 3)]),
        ]
        for example in invalid:
            with self.subTest(example=example), self.assertRaises(ValueError):
                varyings(*map(table, example))

    @patch("relocate.isa")
    @patch("relocate.instructions")
    def test_uvsw_round_trip(self, instructions, isa):
        machine = isa.return_value
        isa.return_value = machine, []
        def fields(i):
            return [0] * 15 + [i] + [0] * 7 + [1]
        def stores():
            yield 0, 5, "uvsw", 1, fields(0)
            yield 1, 5, "uvsw", 1, fields(1)
        machine.C.compose.side_effect = lambda form, f: bytes([f[15]])
        machine.decode.side_effect = lambda data, forms: (forms[0], fields(data[0]))
        instructions.side_effect = lambda *args: stores()
        args = "g15s", bytes([0, 1]), {0: 1, 1: 0}, Path(".")
        self.assertEqual(relocate_vertex(*args), bytes([1, 0]))
        machine.decode.side_effect = lambda data, forms: (forms[0], fields(0))
        with self.assertRaises(ValueError):
            relocate_vertex(*args)


if __name__ == "__main__":
    unittest.main()
