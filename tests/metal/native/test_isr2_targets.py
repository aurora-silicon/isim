"""CPU tests of record TARGETS, the colour format facts and Apple's pixel release."""
from struct import pack
import unittest

import dynamic
from isr2_targets import (METAL, apple_tile_offsets, imageblock_sample_length, lanes_of,
                          targets_record, tile_format)
from recipes import Pixels, recipe


def targets(*names):
    return [{"pixel_format": name} for name in names]


STAGE = dict(digest='"' + "0" * 64 + '"', size=2, entry=0, pre_size=0, live="UINT64_C(0x0)",
             uniforms=8, textures=0, samplers=0, first=0, gprs=2, pre_gprs=0,
             scratch=0, pre_scratch=0, staging=0, pre_staging=0, ptr_base=0, ptr_count=0,
             pointers="{0}", load_count=0, loads="{{0}}", constants="{0}", constant_count=0)
BLEND = dict(STAGE, load_count=1, loads="{{.start = 0, .count = 8, .binding = 253}}")


class TargetsTests(unittest.TestCase):
    def test_metal_values_and_apple_tile_shapes(self):
        # (MTLPixelFormat, tile bytes) and Apple's LSTCOL (lane width, lanes).
        for name, metal, shape in [
                ("R8Unorm", (10, 1), (0, 1)), ("RG8Snorm", (32, 2), (0, 2)),
                ("RGBA8Unorm_sRGB", (71, 4), (0, 4)), ("BGRA8Unorm_sRGB", (81, 4), (0, 4)),
                ("R16Uint", (23, 2), (1, 1)), ("RGBA16Float", (115, 8), (1, 4)),
                ("RG32Sint", (104, 8), (2, 2)), ("RGBA32Float", (125, 16), (2, 4)),
                ("RGB10A2Unorm", (90, 4), (2, 1)), ("BGR10A2Unorm", (94, 4), (2, 1)),
                ("RG11B10Float", (92, 4), (2, 1)), ("RGB9E5Float", (93, 4), (2, 1)),
                ("RGB10A2Uint", (91, 8), (1, 4)), ("B5G6R5Unorm", (40, 6), (1, 3)),
                ("A1BGR5Unorm", (41, 8), (1, 4)), ("ABGR4Unorm", (42, 8), (1, 4)),
                ("BGR5A1Unorm", (43, 8), (1, 4))]:
            with self.subTest(name=name):
                self.assertEqual(METAL[name], metal)
                self.assertEqual(tile_format(name), shape)
        self.assertEqual(len(METAL), 50)
        for name in ("BGR10_XR", "BGRA10_XR_sRGB", "R32Unorm", "RGBA16Unorm_sRGB", "Depth32Float"):
            with self.subTest(name=name), self.assertRaises(ValueError):
                tile_format(name)
            self.assertNotIn(name, METAL)
        with self.assertRaisesRegex(ValueError, "extended-range colour target BGRA10_XR"):
            targets_record(targets("BGRA10_XR"), [15])

    def test_lanes_of_a_write_mask(self):
        # A packed 32-bit word is one lane; Apple merges a partial mask in the shader.
        self.assertEqual(lanes_of("RGB10A2Unorm", 5), 1)
        self.assertEqual(lanes_of("RGB10A2Unorm", 0), 0)
        self.assertEqual(lanes_of("RGBA8Unorm", 5), 5)
        self.assertEqual(lanes_of("B5G6R5Unorm", 15), 7)
        self.assertEqual(lanes_of("RG16Float", 15), 3)

    def test_imageblock_and_tile_offsets(self):
        self.assertEqual(imageblock_sample_length(targets("B5G6R5Unorm")), 2)
        self.assertEqual(imageblock_sample_length(targets("R8Unorm", "RG16Float")), 6)
        self.assertEqual(imageblock_sample_length(targets("Invalid", "RGBA32Float")), 16)
        self.assertEqual(apple_tile_offsets(targets("R8Unorm", "RG16Float")), [0, 2])
        self.assertEqual(apple_tile_offsets(targets("Invalid", "RGBA8Unorm")), [0, 0])
        self.assertEqual(apple_tile_offsets(targets("B5G6R5Unorm", "R32Float")), [0, 8])

    def test_targets_record(self):
        self.assertEqual(targets_record(targets("Invalid", "RGBA8Unorm_sRGB"), [0, 7]),
                         b"\x02" + bytes(6) + pack("<HBHB", 71, 7, 0, 4))
        self.assertEqual(targets_record(targets("RG16Float"), [3], [8]),
                         b"\x01" + pack("<HBHB", 65, 3, 8, 4))
        for args in [(targets("Invalid"), [1]), (targets("RGBA8Unorm"), [16]),
                     (targets("RGBA8Unorm"), [15, 0]), (targets(), [])]:
            with self.subTest(args=args), self.assertRaises(ValueError):
                targets_record(*args)


class ReleaseTests(unittest.TestCase):
    def test_release_rule(self):
        for written, release in [(0, 0), (0, 0x2ff), (1, 0x2f3), (1, 0x2f2), (1, 0x2f0),
                                 (2, 0x2cf), (3, 0x2c3), (4, 0x23f), (8, 0x2f3),
                                 # ordered partitions need not be the written slots:
                                 # raster_order_group(0) on slot 1, read-only [[color(1)]]
                                 (2, 0x2f3), (1, 0x2e3),
                                 # calls: classes 0 and 1 stay with the fragment
                                 (2, 0x2cc), (3, 0x2c0), (7, 0x200)]:
            with self.subTest(written=written, release=hex(release)):
                self.assertTrue(dynamic.release_ok(written, release))
        for written, release in [(1, 0), (1, 0x2ff), (0, 0x2f3), (1, 0x2f1), (1, 0x3f3),
                                 (1, 0xf3), (0, 0x2f0), (0, 0x2fc), (1, 0x2fc), (3, 0x2c1)]:
            with self.subTest(written=written, release=hex(release)):
                self.assertFalse(dynamic.release_ok(written, release))

    def test_targets_recipe_writes_what_apple_stores(self):
        record = (dynamic.TARGETS, targets_record(targets("RGBA16Uint"), [5]))
        blob = dynamic.encode([STAGE, STAGE], [], [], 1, 0, 1, 0x2f3, 0, [record])
        self.assertEqual(blob[:5], b"ISR2\x02")
        # A no-op blend stores nothing, but the fragment still releases.
        dynamic.encode([STAGE, STAGE], [], [], 4, 0, 0, 0x2ff, 0, [record])
        for args in [([STAGE, STAGE], [], [], 1, 0, 2, 0x2cf, 0),
                     ([STAGE, STAGE], [dynamic.FORMATS[1]], [15], 1, 0, 1, 0x2f3, 0),
                     ([STAGE], [], [], 1, 0, 0, 0x2ff, 0)]:
            with self.subTest(args=args), self.assertRaises(ValueError):
                dynamic.encode(*args, [record])
        three = (dynamic.TARGETS, targets_record(targets("R8Unorm", "R8Unorm", "R8Unorm"), [1, 1, 1]))
        with self.assertRaises(ValueError):
            dynamic.encode([STAGE, STAGE], [], [], 1, 0, 1, 0x2f3, 0, [three])
        # Without TARGETS the ISR1 whitelist still applies.
        self.assertFalse(dynamic.isr1_colours([dynamic.FORMATS[1]], [7], 1))
        self.assertFalse(dynamic.isr1_colours([dynamic.FORMATS[1]], [15], 0))

    def test_blend_constant_load(self):
        pixel = (dynamic.PIXEL, dynamic.pixel(1, 1, 0x2f3, dynamic.RECIPE_BLEND_CONSTANT))
        blob = dynamic.encode([STAGE, BLEND], [dynamic.FORMATS[1]], [15], 1, 0, 1, 0x2f3, 0, [pixel])
        load = pack("<HHBI", 0, 8, dynamic.BLEND_CONSTANT, 0)
        self.assertTrue(blob.endswith(load + dynamic.record(*pixel)))
        for stages in ([BLEND, STAGE],
                       [STAGE, dict(BLEND, loads="{{.start = 0, .count = 4, .binding = 253}}")],
                       [STAGE, dict(BLEND, loads="{{.start = 0, .count = 8, .binding = 253, .offset = 4}}")]):
            with self.subTest(stages=stages), self.assertRaises(ValueError):
                dynamic.encode(stages, [dynamic.FORMATS[1]], [15], 1, 0, 1, 0x2f3, 0, [pixel])

    def test_threadgroup_offset_load(self):
        # A tile function's threadgroup argument: 2 halves of the fragment stage, no offset or literal.
        local = dict(STAGE, load_count=1, loads="{{.start = 4, .count = 2, .binding = 238}}")
        pixel = (dynamic.PIXEL, dynamic.pixel(1, 1, 0x2f3, 0))
        blob = dynamic.encode([STAGE, local], [dynamic.FORMATS[1]], [15], 1, 0, 1, 0x2f3, 0, [pixel])
        self.assertTrue(blob.endswith(pack("<HHBI", 4, 2, 238, 0) + dynamic.record(*pixel)))
        for stages in ([local, STAGE],
                       [STAGE, dict(local, loads="{{.start = 4, .count = 4, .binding = 238}}")],
                       [STAGE, dict(local, loads="{{.start = 4, .count = 2, .binding = 238, .offset = 16}}")],
                       [STAGE, dict(local, loads="{{.start = 4, .count = 2, .binding = 238, .literal = {0}}}")],
                       [STAGE, dict(local, loads="{{.start = 7, .count = 2, .binding = 238}}")]):
            with self.subTest(stages=stages), self.assertRaises(ValueError):
                dynamic.encode(stages, [dynamic.FORMATS[1]], [15], 1, 0, 1, 0x2f3, 0, [pixel])


MRT = ["BGRA8Unorm", "RGBA16Float", "R8Unorm", "RG16Float", "R32Float", "RGBA8Unorm", "R16Float", "RG8Unorm"]


class AppleLayoutTests(unittest.TestCase):
    """Apple's tile offsets of the MRT matrix cases, read from the LLDCOL and
    LSTCOL Apple's compiler emits for them (g17p and g17s agree)."""

    def test_mrt_offsets(self):
        self.assertEqual(apple_tile_offsets(targets(*MRT)), [0, 4, 12, 14, 20, 24, 28, 30])
        self.assertEqual(imageblock_sample_length(targets(*MRT)), 32)
        self.assertEqual(apple_tile_offsets(targets(*["RGBA32Float"] * 8)), list(range(0, 128, 16)))
        self.assertEqual(imageblock_sample_length(targets(*["RGBA32Float"] * 8)), 128)

    def test_nil_slots_take_no_room(self):
        def gap(*slots):
            return targets(*[MRT[i] if i in slots else "Invalid" for i in range(max(slots) + 1)])
        self.assertEqual(apple_tile_offsets(gap(0, 2)), [0, 0, 4])
        self.assertEqual(apple_tile_offsets(gap(1)), [0, 0])
        self.assertEqual(apple_tile_offsets(gap(0, 3, 7)), [0, 0, 0, 4, 0, 0, 0, 8])
        self.assertEqual(apple_tile_offsets(gap(2, 5)), [0, 0, 0, 0, 0, 1])


class PartitionTests(unittest.TestCase):
    def test_partitions(self):
        self.assertEqual(dynamic.colour_partitions(0x89), 0x1)
        self.assertEqual(dynamic.colour_partitions(0x24), 0x5)
        self.assertEqual(dynamic.colour_partitions(0xff), 0x7)
        self.assertEqual(dynamic.colour_partitions(0x02), 0x2)

    def test_mrt_releases(self):
        # Apple's releases: gap-0-3-7, gap-2-5, gap-0-2, mrt-3..8.
        for written, release in [(0x89, 0x2f3), (0x24, 0x233), (0x05, 0x233), (0xff, 0x203),
                                 (0x07, 0x203), (0x02, 0x2cf)]:
            with self.subTest(written=hex(written)):
                self.assertTrue(dynamic.release_ok(written, release))
        # The release names the partitions the fragment orders, which need
        # not be its written slots' (raster order groups, read-only colour),
        # so a release is checked on its own (bindings.loader_partitions).
        for written, release in [(0x89, 0x0c3), (0x24, 0x33f)]:
            with self.subTest(written=hex(written)):
                self.assertFalse(dynamic.release_ok(written, release))


class TilesTests(unittest.TestCase):
    def test_tiles_carries_eight_slots(self):
        record = (dynamic.TARGETS, targets_record(targets(*MRT), [15, 15, 1, 3, 1, 15, 1, 3]))
        tiles = (dynamic.TILES, b"")
        blob = dynamic.encode([STAGE, STAGE], [], [], 1, 0, 0xff, 0x203, 0, [record, tiles])
        self.assertEqual(blob[:5], b"ISR2\x03")
        # CORE: no legacy slots, written slots 0xff, release 0x203.
        self.assertEqual(blob[8:18], bytes([0, 0, 0, 0, 1, 0, 0xff, 0, 0x03, 0x02]))
        for records in ([record], [tiles]):
            with self.subTest(records=records), self.assertRaises(ValueError):
                dynamic.encode([STAGE, STAGE], [], [], 1, 0, 0xff, 0x203, 0, records)
        with self.assertRaises(ValueError):
            dynamic.encode([STAGE, STAGE], [], [], 1, 0, 0xff, 0x0c3, 0, [record, tiles])
        accept = (frozenset({"ISR1", "ISR2"}), frozenset({0x01, 0x10, 0x11, 0x12, 0x20}))
        with self.assertRaises(ValueError):
            dynamic.check_accepted(blob, accept)
        dynamic.check_accepted(blob, (accept[0], accept[1] | {0x13}))

    def test_no_colour_written(self):
        # A deferred renderer marks depth and stencil in the pass of its colours: without a fragment
        # function (one stage, release 0), or with a fragment whose write masks are all 0.
        for n in (1, 2, 3, 4, 8):
            formats = targets(*MRT[:n])
            record, tiles = (dynamic.TARGETS, targets_record(formats, [0] * n)), (dynamic.TILES, b"")
            with self.subTest(slots=n):
                blob = dynamic.encode([STAGE], [], [], 1, 0, 0, 0, 0, [record])
                self.assertEqual(blob[8:18], bytes([0, 0, 0, 0, 1, 0, 0, 0, 0, 0]))
                dynamic.encode([STAGE, STAGE], [], [], 1, 0, 0, 0x2ff, 0, [record, tiles])
                if n > 2:   # a fragment's code may reach a slot, so it needs TILES
                    with self.assertRaisesRegex(ValueError, "invalid native recipe"):
                        dynamic.encode([STAGE, STAGE], [], [], 1, 0, 0, 0x2ff, 0, [record])
        with self.assertRaisesRegex(ValueError, "invalid native recipe"):
            dynamic.encode([STAGE], [], [], 1, 0, 1, 0, 0, [(dynamic.TARGETS, targets_record(targets(*MRT[:3]), [15, 0, 0]))])

    def test_records_of_a_masked_fragment(self):
        # recipe() keeps the form of one and two slots, which needs no TILES.
        accept = frozenset({"ISR1", "ISR2", "FZ"}), frozenset({0x01, 0x10, 0x11, 0x12, 0x13, 0x20})
        row = {"stages": {"fragment": {"layout": {"pixel_writes": []}}}}
        for n in (1, 2, 3, 8):
            for fragment in (True, False):
                pipeline = dict(color_attachments=targets(*MRT[:n]), raster_sample_count=1,
                                **{"fragment_function": "f"} if fragment else {})
                pixels = Pixels([0] * n, 0, 0x2ff if fragment else 0, 0, 0)
                specs = [dict(STAGE, compare=0, one_d=0, one_d_array=0)] * (1 + fragment)
                with self.subTest(slots=n, fragment=fragment):
                    blob, used, at = recipe("g17s", accept, row, pipeline, specs, [], pixels, [], tiles=True), {}, 5
                    for _ in range(blob[4] if blob[:4] == b"ISR2" else 0):
                        size = int.from_bytes(blob[at + 1:at + 3], "little")
                        used[blob[at]], at = blob[at + 3:at + 3 + size], at + 3 + size
                    self.assertEqual(dynamic.TILES in used, fragment and n > 2)
                    if n > 2:
                        self.assertEqual(used[dynamic.TARGETS], targets_record(targets(*MRT[:n]), [0] * n))


if __name__ == "__main__":
    unittest.main()
