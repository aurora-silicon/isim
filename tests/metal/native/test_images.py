"""CPU tests of fragment texture writes: the imgwci check (images.py) and record IMAGES (dynamic.py)."""
from pathlib import Path
from struct import pack
from tempfile import TemporaryDirectory
import unittest

import dynamic
import images


def op(name="imgwci", **fields):
    f = [0] * 160
    for key, value in fields.items():
        f[int(key[1:])] = value
    return name, f


def ops(*items):
    return [(4 * pc, name, f) for pc, (name, f) in enumerate(items)]


# Apple's imgwci in modern_texture_write_fragment (g15s): the table at u8,
# immediate position 1 of a 2D texture.
WRITE = dict(f72=1, f79=8, f91=1, f99=1, f100=1)


class ImageWriteTests(unittest.TestCase):
    def test_positions_count_read_and_written_textures(self):
        # Reads 0 and 3, writes 1: the write is position 1, texture 3 position 2.
        self.assertEqual(images.positions(0b1011, 0b0010), {1})
        self.assertEqual(images.positions(0b10010, 0b10010), {0, 1})
        self.assertEqual(images.positions(0b1, 0b1), {0})

    def test_immediate_2d_writes_through_the_table(self):
        self.assertEqual(images.check(ops(op("smp", f83=4, f95=2), op(**WRITE)), 8, 0b1011, 0b0010), (0, 0, 0))
        # read_write at slot 1 and write at slot 4: positions 0 and 1.
        images.check(ops(op(**dict(WRITE, f91=0)), op(**WRITE)), 8, 0b10010, 0b10010)

    def test_types_are_those_of_metal_slots(self):
        # Slots 0, 2, 5, 6 and 9, all but slot 2 written: an array, a 2D texture, an array and a 3D texture.
        textures, writes = 0b1001100101, 0b1001100001
        at = lambda position, kind, layer: op(**dict(WRITE, f91=position, f72=kind, f73=layer))
        whole = [at(0, 1, 1), at(2, 1, 0), at(3, 1, 1), at(4, 3, 0)]
        layer = op("pack_imgwir")
        self.assertEqual(images.check(ops(layer, *whole, whole[0]), 8, textures, writes), (1 | 1 << 6, 0, 1 << 9))
        # A layer from a register (field 2) is one too, beside a constant one or alone.
        staged = [at(0, 1, 2), at(2, 1, 0), at(3, 1, 2), at(4, 3, 0)]
        self.assertEqual(images.check(ops(layer, *staged, *whole), 8, textures, writes), (1 | 1 << 6, 0, 1 << 9))
        with self.assertRaisesRegex(ValueError, "position 0. written as two types"):
            images.check(ops(*whole, at(0, 1, 0)), 8, textures, writes)

    def test_cubes_are_refused(self):
        # A cube's face, constant or staged, is no layer (f73 0); a cube array's index is one.
        layer = op("pack_imgwir")
        for staged in (0, 1, 2):
            with self.subTest(layer=staged), self.assertRaisesRegex(ValueError, r"^unsupported fragment cube texture write at 0x4: "):
                images.check(ops(layer, op(**dict(WRITE, f72=4, f73=staged))), 8, 0b1011, 0b0010)
        # One among others that are served.
        with self.assertRaisesRegex(ValueError, "fragment cube texture write at 0x8"):
            images.check(ops(op(**dict(WRITE, f91=0, f73=1)), op(**dict(WRITE, f91=2, f72=3)), op(**dict(WRITE, f72=4))), 8, 0b111, 0b111)
        # A cube that is only read stands in the texture table alone.
        self.assertEqual(images.check(ops(op("smp", f76=4), op(**WRITE)), 8, 0b11, 0b10), (0, 0, 0))

    def test_refused_forms_name_themselves(self):
        cases = [
            (dict(WRITE, f79=4), "not the image table u8"),
            (dict(WRITE, f99=2, f91=0, f92=6), "register index"),
            (dict(WRITE, f99=3, f91=0, f93=50), "uniform index"),
            (dict(WRITE, f72=2), "of type 2 with layer field 0"),
            (dict(WRITE, f72=3, f73=1), "of type 3 with layer field 1"),
            (dict(WRITE, f72=3, f73=2), "of type 3 with layer field 2"),
            (dict(WRITE, f73=3), "of type 1 with layer field 3"),
            (dict(WRITE, f91=2), "position 2, which the stage does not write"),
            (dict(WRITE, f91=0), "position 0, which the stage does not write"),
        ]
        for fields, message in cases:
            with self.subTest(message=message), self.assertRaisesRegex(ValueError, message):
                images.check(ops(op(**fields)), 8, 0b1011, 0b0010)
        with self.assertRaisesRegex(ValueError, "imgwblk"):
            images.check(ops(op("imgwblk"), op(**WRITE)), 8, 0b1011, 0b0010)
        with self.assertRaisesRegex(ValueError, "without an image write"):
            images.check(ops(op("smp", f83=4)), 8, 0b1011, 0b0010)
        with self.assertRaisesRegex(ValueError, r"without an image write \(position 1\)"):
            images.check(ops(op(**dict(WRITE, f91=0))), 8, 0b10010, 0b10010)
        with self.assertRaisesRegex(ValueError, "outside the stage's textures"):
            images.check(ops(op(**WRITE)), 8, 0b0001, 0b0010)

    def test_scan_needs_the_compiler_tables(self):
        with self.assertRaisesRegex(ValueError, "live compiler"):
            images.scan("g15s", b"", 8, 1, 1, None)


class ImagesRecordTests(unittest.TestCase):
    STAGE = dict(digest='"' + "0" * 64 + '"', size=2, entry=0, pre_size=0, live="UINT64_C(0x0)",
                 uniforms=4, textures=0, samplers=0, first=0, gprs=2, pre_gprs=0,
                 scratch=0, pre_scratch=0, staging=0, pre_staging=0, ptr_base=0, ptr_count=0,
                 pointers="{0}", load_count=0, loads="{{0}}", constants="{0}", constant_count=0)

    def setUp(self):
        temp = TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        # The fragment reads texture 0 and writes texture 1: texture table
        # (49) at u0, image table (50) at u4.
        self.fs = dict(self.STAGE, uniforms=8, textures=0b11, ptr_count=2, pointers="{49, 50}", images=0b10)
        self.pixel = (dynamic.PIXEL, dynamic.pixel(1, 1, 0x2f3, dynamic.WRITES_MEMORY))

    def encode(self, specs, records):
        return dynamic.encode(specs, [dynamic.FORMATS[1]], [15], 1, 0, 1, 0x2f3, 0, records)

    def test_record_names_the_written_textures(self):
        self.assertEqual(dynamic.images_record([self.STAGE, self.fs]), [(0x32, b"\x01\x02\x00\x00\x00")])
        self.assertEqual(dynamic.images_record([self.STAGE, self.STAGE]), [])
        self.assertEqual(dynamic.images_record([self.STAGE]), [])
        self.assertEqual(dynamic.images_record([self.STAGE, dict(self.fs, image_types=(0, 0, 0))]),
                         dynamic.images_record([self.STAGE, self.fs]))
        typed = lambda *types: dict(self.fs, textures=0b111, images=0b110, image_types=types)
        self.assertEqual(dynamic.images_record([self.STAGE, typed(6, 2, 0)]), [(0x32, pack("<B4I", 2, 6, 6, 2, 0))])
        self.assertEqual(dynamic.images_record([self.STAGE, typed(2, 0, 4)]), [(0x32, pack("<B4I", 2, 6, 2, 0, 4))])
        for types in ((1, 0, 0), (0, 0, 1), (2, 0, 2), (0, 4, 4)):
            with self.subTest(types), self.assertRaisesRegex(ValueError, "types of the written textures"):
                dynamic.images_record([self.STAGE, typed(*types)])
        with self.assertRaisesRegex(ValueError, "vertex texture writes"):
            dynamic.images_record([dict(self.STAGE, images=1), self.fs])
        blob = self.encode([self.STAGE, self.fs], [self.pixel, *dynamic.images_record([self.STAGE, self.fs])])
        self.assertIn(b"\x32\x05\x00\x01\x02\x00\x00\x00", blob)
        # The fragment's pointer table carries codes 49 and 50.
        self.assertIn(bytes([49, 50]), blob)

    def test_pointer_record_and_flags_agree(self):
        record = dynamic.images_record([self.STAGE, self.fs])
        bad = [
            # Record without the pointer, pointer without the record.
            ([self.STAGE, dict(self.fs, ptr_count=1, pointers="{49}")], [self.pixel, *record], "pointer table"),
            ([self.STAGE, self.fs], [self.pixel], "disagree with record IMAGES"),
            # The written textures are the fragment's.
            ([self.STAGE, dict(self.fs, images=0b100)], [self.pixel, (0x32, pack("<BI", 1, 0b100))],
             "pointer table"),
            # The vertex stage has no image table.
            ([dict(self.STAGE, textures=1, ptr_count=1, pointers="{50}", images=1), self.fs],
             [self.pixel, *record], "vertex texture writes"),
            ([dict(self.STAGE, textures=1, ptr_count=1, pointers="{50}"), self.fs], [self.pixel, *record],
             "pointer table"),
            # A texture write writes memory.
            ([self.STAGE, self.fs], [(dynamic.PIXEL, dynamic.pixel(1, 1, 0x2f3, dynamic.WRITES_DEPTH)), *record],
             "WRITES_MEMORY"),
        ]
        for specs, records, message in bad:
            with self.subTest(message=message), self.assertRaisesRegex(ValueError, message):
                self.encode(specs, records)

    def test_driver_names_the_record(self):
        accept = self.root / "1.accept"
        accept.write_bytes(b"ISR1 ISR2 01 12 32 FW FD")
        dynamic.check_texture_writes(dynamic.accepted(accept))
        for types in ((1, 0, 0), (0, 1, 0), (0, 0, 1)):
            with self.subTest(types), self.assertRaisesRegex(ValueError, "IMT"):
                dynamic.check_texture_writes(dynamic.accepted(accept), types)
            dynamic.check_texture_writes((frozenset({"IMT"}), frozenset({0x32})), types)
        blob = self.encode([self.STAGE, self.fs], [self.pixel, *dynamic.images_record([self.STAGE, self.fs])])
        dynamic.check_accepted(blob, dynamic.accepted(accept))
        accept.write_bytes(b"ISR1 ISR2 01 12 FW FD")
        with self.assertRaisesRegex(ValueError, r"no fragment texture writes \(record IMAGES, 32\)"):
            dynamic.check_texture_writes(dynamic.accepted(accept))
        with self.assertRaisesRegex(ValueError, "worker emits 32"):
            dynamic.check_accepted(blob, dynamic.accepted(accept))


if __name__ == "__main__":
    unittest.main()
