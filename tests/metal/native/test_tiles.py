"""Tile layouts for programmable blending (tiles.py)."""
import json
import os
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import tiles
from tiles import FORMATS, map_pixel_classes, offsets, pixel_pair_map


MESA = Path(os.environ.get("ISIM_MESA", Path(__file__).resolve().parents[4] / "mesa"))
# One sample's loads and stores of three 4x colours (4, 8 and 4 bytes), as applegpu-nt 27.3 compiles them for the case
# modern_rog_color_three_msaa: "multisampled": {chip: hex} in a file that is not published, as it is Apple's compiler output.
APPLE_CODE = Path(__file__).resolve().parent / "airtext/apple_code.json"
MULTISAMPLED = json.loads(APPLE_CODE.read_text())["multisampled"] if APPLE_CODE.is_file() else {}


class TileLayoutTests(unittest.TestCase):
    def test_apple_and_borealis_orders(self):
        # Apple: attachment order. Borealis: stable sort by descending lane alignment.
        formats = [FORMATS["BGRA8Unorm"], FORMATS["RGBA16Float"]]
        self.assertEqual(offsets(formats, range(2)), [0, 4])
        self.assertEqual(offsets(formats, sorted(range(2), key=lambda i: -formats[i][0])), [8, 0])
        same = [FORMATS["BGRA8Unorm"], FORMATS["BGRA8Unorm"]]
        self.assertEqual(offsets(same, range(2)), offsets(same, sorted(range(2), key=lambda i: -same[i][0])))


# The first byte of an explicit imageblock's struct in applegpu-nt 27.3's code on g15s and g17s alike, the struct's
# alignment and the colours in front of it.
STRUCT_AT = (
    (8, 4, "BGRA8Unorm"),
    (8, 4, "R8Unorm"),
    (8, 4, "RGBA16Float"),
    (8, 4, "R8Unorm", "RG16Float"),
    (16, 4, "BGRA8Unorm", "RGBA16Float", "R8Unorm"),
    (16, 4, "RGBA32Float"),
    (8, 4, "B5G6R5Unorm"),
    (16, 4, "BGRA8Unorm", "B5G6R5Unorm"),
    (8, 4, "RGB10A2Uint"),
    (8, 4, "RGB10A2Unorm"),
    (16, 4, "RG11B10Float", "R32Float", "BGRA8Unorm_sRGB"),
    (24, 4, "RGBA16Float", "RGBA16Float", "R16Float"),
    (8, 4, "Invalid", "BGRA8Unorm"),
    (16, 4, "RG8Unorm", "R8Unorm", "R32Uint", "RGBA8Unorm"),
    (16, 16, "BGRA8Unorm"),
    (16, 16, "R8Unorm"),
    (16, 16, "RGBA16Float"),
    (16, 16, "R8Unorm", "RG16Float"),
    (16, 16, "BGRA8Unorm", "RGBA16Float", "R8Unorm"),
    (16, 16, "RGBA32Float"),
    (16, 16, "B5G6R5Unorm"),
    (16, 16, "BGRA8Unorm", "B5G6R5Unorm"),
    (16, 16, "RGB10A2Uint"),
    (16, 16, "RGB10A2Unorm"),
    (16, 16, "RG11B10Float", "R32Float", "BGRA8Unorm_sRGB"),
    (32, 16, "RGBA16Float", "RGBA16Float", "R16Float"),
    (16, 16, "Invalid", "BGRA8Unorm"),
    (16, 16, "RG8Unorm", "R8Unorm", "R32Uint", "RGBA8Unorm"),
)


class ExplicitImageblockTests(unittest.TestCase):
    def test_private_attachments(self):
        for size, slots in ((1, [4]), (4, [4]), (6, [8]), (8, [8]), (12, [16]), (20, [16, 4]), (24, [16, 8]), (28, [16, 16]),
                            (32, [16, 16]), (64, [16] * 4)):
            self.assertEqual(tiles.block_slots(size), slots)
            self.assertEqual(tiles.block_bytes(size), sum(slots))

    def test_air_layout(self):
        fragment = ('!17 = !{!"air.imageblock_data", !"air.imageblock_data_size", i32 24, '
                    '!"air.struct_type_info", !18, !"air.arg_type_align_size", i32 8, !"air.arg_name", !"ib"}\n')
        tile = fragment.replace('!"air.imageblock_data"', '!"air.imageblock", !"explicit"')
        for text, tiled in [(fragment, False), (tile, True)]:
            self.assertEqual(tiles.check_imageblock(text, tiled), (24, 8))
            self.assertEqual(tiles.check_imageblock(text.replace('align_size", i32 8', 'align_size", i32 16'), tiled), (24, 16))
            for wrong in [text.replace('align_size", i32 8', 'align_size", i32 32'), text.replace('size", i32 24', 'size", i32 68'),
                          text.replace('size", i32 24', 'size", i32 0'), text + text.replace("i32 24", "i32 16"),
                          text.replace("struct_type_info", "other"), '']:
                with self.subTest(wrong=wrong), self.assertRaises(ValueError):
                    tiles.check_imageblock(wrong, tiled)
            with self.assertRaises(ValueError):
                tiles.check_imageblock(text, not tiled)
        # A fragment may read the struct and return it.
        self.assertEqual(tiles.check_imageblock(fragment * 2, False), (24, 8))

    def test_only_the_private_attachments_can_be_accessed(self):
        def stores(offset=8, width=2, lanes=1, op="lstcol", size=4, static=1, formats=("BGRA8Unorm",), at=8, more=()):
            fields = {57: offset, 10: width, 26: lanes, 43: static, 58: 0 if static else 8, 65: 1 if static else 2,
                      69: 0 if static else 1}
            pipe = dict(color_attachments=[dict(pixel_format=f, write_mask=15) for f in formats], explicit_block=(size, at))
            with patch.object(tiles, "tile_accesses", return_value=[(0, None, op, 0, fields), *more]):
                return tiles.tile_stores("g15s", b"", pipe, "mesa")
        self.assertEqual(stores(), [0, 1])
        self.assertEqual(stores(op="lldcol"), [0, 0])
        # Members of any width, anywhere inside one attachment: bytes 8 to 23 and 24 to 31 of the sample.
        for args in [dict(lanes=15), dict(offset=8, width=1, lanes=15), dict(offset=21, width=0), dict(offset=20, lanes=1)]:
            self.assertEqual(stores(size=24, **args), [0, 1, 0])
        for args in [dict(offset=24, lanes=3), dict(offset=30, width=1)]:
            self.assertEqual(stores(size=24, **args), [0, 0, 1])
        for args in [dict(offset=4), dict(offset=12), dict(lanes=2), dict(lanes=3), dict(offset=0, width=0), dict(size=0),
                     dict(size=24, offset=20, lanes=3), dict(size=24, offset=24, lanes=7), dict(size=24, offset=32),
                     dict(size=24, width=3), dict(size=24, lanes=0), dict(size=24, static=0),
                     dict(formats=("RGBA16Float", "BGRA8Unorm"))]:
            with self.subTest(args=args), self.assertRaises(ValueError):
                stores(**args)
        # Behind two colours, of which the second has bytes 8 to 15, and behind a gap.
        two = dict(formats=("BGRA8Unorm", "RGBA16Float"), at=16, size=24)
        self.assertEqual(stores(offset=16, lanes=15, **two), [0, 0, 1, 0])
        self.assertEqual(stores(offset=32, lanes=3, **two), [0, 0, 0, 1])
        member = (0, None, "lldcol", 0, {57: 16, 10: 2, 26: 1, 43: 1, 58: 0, 65: 1, 69: 0})
        self.assertEqual(stores(offset=4, width=1, lanes=15, more=[member], **two), [0, 15, 0, 0])
        with self.assertRaisesRegex(ValueError, "has no accesses"):
            stores(offset=4, width=1, lanes=15, **two)
        for args in [dict(offset=12, width=1), dict(offset=40), dict(offset=8, width=1, lanes=15)]:
            with self.subTest(args=args), self.assertRaises(ValueError):
                stores(**args, **two)
        # A place the function computes, of a colour too.
        with self.assertRaisesRegex(ValueError, "indexed tile offset"):
            stores(offset=0, width=0, lanes=15, size=0, static=0)

    def test_where_the_struct_starts(self):
        for start, align, *names in STRUCT_AT:
            targets = [dict(pixel_format=n) for n in names]
            self.assertEqual(tiles.block_start(targets, align), start, (names, align))

    def test_which_drivers_take_which_structs(self):
        from dynamic import IMAGEBLOCK
        text = ('!17 = !{!"air.imageblock", !"explicit", !"air.imageblock_data_size", i32 %d, '
                '!"air.struct_type_info", !18, !"air.arg_type_align_size", i32 %d, !"air.arg_name", !"ib"}\n')

        def of(forms, size=24, align=8, samples=1, formats=("BGRA8Unorm",), **rest):
            with tempfile.TemporaryDirectory() as d:
                (Path(d) / "tile.air").write_bytes(b"air.imageblock_data_size")
                made = lambda directory, *args: (directory / "imageblock.ll").write_text(text % (size, align))
                with patch("batch.tool", side_effect=made), patch("meshcull.triple", return_value="T"):
                    pipe = dict(color_attachments=[dict(pixel_format=f, write_mask=15) for f in formats],
                                raster_sample_count=samples, **rest)
                    return tiles.imageblock_struct(Path(d), "g15s", pipe, True, (set(forms.split()), {IMAGEBLOCK}))
        self.assertEqual(of("IB"), (24, 8))
        # Without the function's AIR nobody knows. A dynamic library's stages have none, and a pass may have no fragment.
        with tempfile.TemporaryDirectory() as d:
            for tile, pipe in ((True, {}), (False, {"fragment_function": "f"})):
                with self.assertRaisesRegex(ValueError, "no (tile|fragment).air to look for"):
                    tiles.imageblock_struct(Path(d), "g15s", pipe, tile, (set(), set()))
            self.assertEqual(tiles.imageblock_struct(Path(d), "g15s", {}, False, (set(), set())), (0, 0))
            (Path(d) / "dylib0.metallib").touch()
            self.assertEqual(tiles.imageblock_struct(Path(d), "g15s", pipe, False, (set(), set())), (0, 0))
        self.assertEqual(of("", size=4, align=4), (4, 8))
        for want, more in [((24, 16), dict(formats=("BGRA8Unorm", "RGBA16Float"))), ((24, 8), dict(formats=("RGBA16Float",))),
                           ((32, 16), dict(size=32, align=16)), ((24, 8), dict(depth_attachment_pixel_format="Depth32Float"))]:
            self.assertEqual(of("IB IBC", **more), want)
            with self.subTest(more=more), self.assertRaisesRegex(ValueError, "takes none .IBC."):
                of("IB", **more)
        for why, more in [("rasterSampleCount 4", dict(samples=4)), ("without a colour", dict(formats=("Invalid",))),
                          ("8 attachments hold", dict(formats=("BGRA8Unorm",) * 7))]:
            with self.subTest(why=why), self.assertRaisesRegex(ValueError, why):
                of("IB IBC", **more)

    def test_a_register_picks_the_sample_or_the_offset(self):
        def stores(samples, **changed):
            fields = {57: 4, 10: 1, 26: 15, 43: 0, 58: 0, 65: 1, 69: 0} | {int(k[1:]): v for k, v in changed.items()}
            pipe = dict(raster_sample_count=samples,
                        color_attachments=[dict(pixel_format=f, write_mask=15) for f in ("BGRA8Unorm", "RGBA16Float")])
            with patch.object(tiles, "tile_accesses", return_value=[(0, None, "lstcol", 0, fields)]):
                return tiles.tile_stores("g15s", b"", pipe, "mesa")
        for samples in (2, 4):
            self.assertEqual(stores(samples), [0, 15])
        self.assertEqual(stores(1, f43=1), [0, 15])
        self.assertEqual(stores(1, f43=15), [0, 15])
        self.assertEqual(stores(4, f43=1), [0, 15])
        # The offset has a register, one of the three signs of it is there, or a register has no sample to pick.
        for samples, changed in [(4, dict(f65=2, f58=8, f69=1)), (4, dict(f65=2)), (4, dict(f58=8)), (4, dict(f69=1)),
                                 (1, dict(f65=2, f58=8, f69=1)), (1, {}), (1, dict(f43=14))]:
            with self.subTest(samples=samples, changed=changed), \
                 self.assertRaisesRegex(ValueError, "indexed tile offset"):
                stores(samples, **changed)

    @unittest.skipUnless((MESA / "src/aurora/compiler/agx3_compose/agx3b_tables.txt").exists(),
                         "needs the mesa tree (ISIM_MESA)")
    @unittest.skipUnless(MULTISAMPLED, "no airtext/apple_code.json (Apple's compiler output, not published)")
    def test_recorded_multisampled_accesses(self):
        pipe = dict(raster_sample_count=4, color_attachments=[
            dict(pixel_format=f, write_mask=15) for f in ("BGRA8Unorm", "RGBA16Float", "BGRA8Unorm")])
        source = {0: 0, 1: 4, 2: 12}
        for chip, code in MULTISAMPLED.items():
            with self.subTest(chip=chip):
                self.assertEqual(tiles.tile_stores(chip, bytes.fromhex(code), pipe, MESA, source), [15, 15, 15])


class PixelPairTests(unittest.TestCase):
    def test_owned_pairs_move_to_pairs_0_and_2(self):
        # Raster order group 1 on one target, and a lone pair 2.
        self.assertEqual(pixel_pair_map(0x2cf), (1, 0, 2))
        self.assertEqual(map_pixel_classes(0x2cf, (1, 0, 2)), 0x2f3)
        self.assertEqual(map_pixel_classes(0x20, (1, 0, 2)), 0x08)
        self.assertEqual(pixel_pair_map(0x23f), (1, 2, 0))
        self.assertEqual(map_pixel_classes(0x23f, (1, 2, 0)), 0x2f3)
        # Two read-modify-write targets: pairs 0 and 1 become 0 and 2.
        self.assertEqual(pixel_pair_map(0x2c3), (0, 2, 1))
        self.assertEqual(map_pixel_classes(0x2c3, (0, 2, 1)), 0x233)
        self.assertEqual([map_pixel_classes(m, (0, 2, 1)) for m in (0x10, 0x20, 0x30, 0x20c)],
                         [0x40, 0x80, 0xc0, 0x20c])
        # Pairs 1 and 2 become 0 and 2.
        self.assertEqual(pixel_pair_map(0x20f), (1, 0, 2))
        self.assertEqual(map_pixel_classes(0x20f, (1, 0, 2)), 0x233)
        # A read-only attachment 1 keeps one class of its pair.
        self.assertEqual(pixel_pair_map(0x2e3), (0, 2, 1))
        self.assertEqual(map_pixel_classes(0x2e3, (0, 2, 1)), 0x2b3)

    def test_pairs_kept(self):
        # Pairs 0 and 2, no colour at all, and all three pairs (three or more
        # targets, ordered on pair 0 by pixel_protocol_rewrite) keep Apple's masks.
        for release in (0x2f3, 0x233, 0x2f0, 0x2f2, 0x203, 0x202):
            self.assertIsNone(pixel_pair_map(release))
            self.assertEqual(map_pixel_classes(release, None), release)


class HoistTests(unittest.TestCase):
    # Gate wait, a colour wait for class 4 (and coverage), a later wait for
    # class 8: the rewrite hoists class 8 into the first colour wait.
    @staticmethod
    def ops(branch):
        def op(pc, name, mask=0, offset=0):
            fields = [0] * 15
            fields[0], fields[14] = offset & ((1 << 48) - 1), mask
            return (pc, "form", name, 10 if name == "bn" else 6, fields)
        ops = [op(0, "pixwait", 0x200), op(30, "pixwait", 0x7), op(40, "pixrel", 0x3),
               op(50, "pixwait", 0x8), op(60, "pixrel", 0x20c)]
        if branch is not None:
            ops.insert(1, op(6, "bn", offset=branch))
        return ops

    def rewrite(self, branch):
        return self.rewrite_ops(self.ops(branch))

    def rewrite_ops(self, ops, release=0x2f0):
        masks = []

        class Decoder:
            class C:
                @staticmethod
                def compose(form, fields):
                    masks.append(fields[14])
                    Decoder.last = list(fields)
                    return bytes(6)

            def decode(self, raw, forms):
                return forms[0], Decoder.last

        with patch.object(tiles, "isa", return_value=(Decoder(), None)), \
                patch.object(tiles, "instructions", return_value=ops):
            tiles.pixel_protocol_rewrite("g16g", bytes(70), release, "mesa")
        return masks

    def test_hoist_over_a_forward_branch(self):
        # No branch, and a prologue skip landing before the colour wait (6 + 20, 6 + 24).
        for branch in (None, 20, 24):
            with self.subTest(branch=branch):
                self.assertEqual(self.rewrite(branch), [0x200, 0xf, 0x3, 0x8, 0x20c])
        # A branch over the colour wait, a backward one, or one to the gate.
        for branch in (30, -4, -6):
            with self.subTest(branch=branch), self.assertRaisesRegex(ValueError, "inside control flow"):
                self.rewrite(branch)

    def test_hoist_over_a_loop_before_the_colour_wait(self):
        # CoreAnimation's gradient fragments loop between the gate and the
        # first colour wait: a back edge (b) and its exit (bn), both inside.
        def op(pc, name, offset):
            fields = [0] * 15
            fields[0] = offset & ((1 << 48) - 1)
            return (pc, "form", name, 10, fields)
        cases = (([op(6, "bn", 18), op(16, "b", -10)], True),    # exit to 24, back edge to 6
                 ([op(6, "bn", 18), op(16, "b", -16)], False),   # back edge to the gate
                 ([op(6, "bn", 26), op(16, "b", -10)], False),   # exit past the colour wait
                 ([op(6, "bl", 18)], False))                     # a call
        for loop, ok in cases:
            ops = self.ops(None)
            ops[1:1] = loop
            with self.subTest(loop=[(o[2], o[4][0]) for o in loop]):
                if ok:
                    self.assertEqual(self.rewrite_ops(ops), [0x200, 0xf, 0x3, 0x8, 0x20c])
                else:
                    with self.assertRaisesRegex(ValueError, "inside control flow"):
                        self.rewrite_ops(ops)

    def test_owned_gate(self):
        # Release 0 (RealityKit's PBR): one gate wait holds every class and the
        # final release frees them. The loader releases no pair, so the
        # fragment is ordered on pair 0 as a three-pair MRT one (PairZeroTests).
        def op(pc, name, mask):
            fields = [0] * 15
            fields[14] = mask
            return (pc, "form", name, 6, fields)
        owned = [op(0, "pixwait", 0x3ff), op(30, "pixrel", 0x3ff)]
        self.assertIsNone(pixel_pair_map(0))
        self.assertEqual(tiles.owned_pairs(0), [0, 1, 2])
        self.assertEqual(self.rewrite_ops(owned, 0), [0x30f, 0x3ff])
        # Only release 0 lets the gate wait carry classes.
        with self.assertRaisesRegex(ValueError, "missing pixel gate"):
            self.rewrite_ops(owned, 0x2f0)
        with self.assertRaisesRegex(ValueError, "missing pixel gate"):
            self.rewrite_ops([op(0, "pixwait", 0xff), op(30, "pixrel", 0x3ff)], 0)


class PairZeroTests(unittest.TestCase):
    """All three pairs owned (Apple's mrt_count_3 and scenes_deferred shape on
    every chip): every colour wait waits for pair 0 and the releases stay."""

    @staticmethod
    def op(pc, name, mask=0, offset=0, size=None):
        fields = [0] * 58
        fields[0], fields[14] = offset & ((1 << 48) - 1), mask
        return (pc, "form", name, size or (10 if name == "bn" else 6), fields)

    def shape(self, *extra):
        # wait200 wait30 st@4 rel30 waitc0 st@12 relc0 waitc st@0 rel20c
        op = self.op
        ops = [op(0, "pixwait", 0x200), op(6, "pixwait", 0x30), op(12, "lstcol"), op(24, "pixrel", 0x30),
               op(30, "pixwait", 0xc0), op(36, "lstcol"), op(48, "pixrel", 0xc0), op(54, "pixwait", 0xc),
               op(60, "lstcol"), op(72, "pixrel", 0x20c)]
        return sorted(ops + list(extra), key=lambda o: o[0])

    def rewrite(self, ops, release=0x203):
        masks = []

        class Decoder:
            class C:
                @staticmethod
                def compose(form, fields):
                    masks.append(fields[14])
                    Decoder.last = list(fields)
                    return bytes(6)

            def decode(self, raw, forms):
                return forms[0], Decoder.last

        with patch.object(tiles, "isa", return_value=(Decoder(), None)), \
                patch.object(tiles, "instructions", return_value=ops):
            tiles.pixel_protocol_rewrite("g17p", bytes(100), release, "mesa")
        return masks

    def test_colour_waits_wait_for_pair_zero(self):
        self.assertEqual(self.rewrite(self.shape()), [0x200, 0xc, 0x30, 0xc, 0xc0, 0xc, 0x20c])
        # Pair 0 first and held across pairs 2 and 1 (mrt_count_8), with a
        # coverage class beside a colour wait, and a branch past the waits.
        op = self.op
        held = [op(0, "pixwait", 0x200), op(6, "pixwait", 0xd), op(12, "lstcol"), op(18, "pixwait", 0xc0),
                op(24, "bn", offset=12), op(34, "lstcol"), op(46, "pixrel", 0xc0), op(52, "pixwait", 0x20),
                op(58, "lldcol"), op(70, "pixrel", 0x30), op(76, "lstcol"), op(88, "pixrel", 0x20d),
                op(94, "bn", offset=10)]
        self.assertEqual(self.rewrite(held, 0x202), [0x200, 0xd, 0xc, 0xc0, 0xc, 0x30, 0x20d])

    def test_refusals(self):
        op = self.op
        cases = {
            "pair 0 released before": [op(78, "pixrel", 0x4)],
            "not one final": [op(78, "pixrel", 0x200)],
            "tile access after": [op(78, "lstcol")],
            "branch back": [op(78, "bn", offset=-20)],
        }
        for message, extra in cases.items():
            with self.subTest(message), self.assertRaisesRegex(ValueError, message):
                ops = self.shape(*extra)
                if message == "pair 0 released before":
                    # Both pair-0 classes released early, none held to the end.
                    ops = [o for o in ops if o[0] not in (72, 78)] + [op(78, "pixrel", 0xc), op(84, "pixrel", 0x200)]
                self.rewrite(ops)
        with self.assertRaisesRegex(ValueError, "not released exactly once"):
            self.rewrite([o if o[0] != 24 else op(24, "pixrel", 0x34) for o in self.shape()])
        # Pair 0's read class never released, or released twice.
        for final in (0x204, 0x20c):
            with self.subTest(final=final), self.assertRaisesRegex(ValueError, "not released exactly once"):
                self.rewrite([o if o[0] != 72 else op(72, "pixrel", final) for o in self.shape()] +
                             ([op(27, "pixrel", 0x4)] if final == 0x20c else []), 0x20b)

    def test_a_loop_behind_the_final_release(self):
        # A library function's code follows main's, and its loop stays there. One that reaches the release again,
        # or what lies before it, would order the pixel twice.
        op, plain = self.op, self.rewrite(self.shape())
        self.assertEqual(self.rewrite(self.shape(op(84, "bn", offset=20), op(94, "b", offset=-10, size=10))), plain)
        for target in (72, 60, 6):
            with self.subTest(target=target), self.assertRaisesRegex(ValueError, "branch back over the final release"):
                self.rewrite(self.shape(op(94, "b", offset=target - 94, size=10)))

    def test_loop_over_the_samples(self):
        # Three colours at 4x, one run a sample: every class awaited once, the stores in a loop, one plain release.
        op = self.op

        def loop(wait=0xfc, back=-24, release=0x200, extra=()):
            ops = [op(0, "pixwait", 0x200), op(6, "pixwait", wait), op(12, "bn", offset=20), op(32, "lstcol"),
                   op(44, "lstcol"), op(56, "b", offset=back, size=10), op(66, "pixrel", release)]
            return sorted(ops + list(extra), key=lambda o: o[0])
        self.assertEqual(self.rewrite(loop()), [0x200, 0xc, 0x2fc])
        # Apple's own form of the same release stays as it is.
        self.assertEqual(self.rewrite(loop(release=0x2fc)), [0x200, 0xc, 0x2fc])
        refused = {
            "a pair without a wait": loop(wait=0x3c),
            "one class without a wait": loop(wait=0xf8),
            "a second colour wait": loop(extra=[op(22, "pixwait", 0x30)]),
            "back to the wait": loop(back=-50),
            "an access before the wait": loop(extra=[op(3, "lldcol")]),
            "a call": loop(extra=[op(24, "bl", offset=200, size=10)]),
            "an early release": loop(extra=[op(24, "pixrel", 0x30)]),
        }
        for why, ops in refused.items():
            with self.subTest(why), self.assertRaisesRegex(ValueError, "not released exactly once"):
                self.rewrite(ops)

    def test_read_only_attachment_zero(self):
        # Apple's backdrop filter (modern_fbfetch_ca_pass fs1): attachment 0
        # read only, its write class released after the read, its read class
        # held to the final release with pair 1.
        op = self.op
        ops = [op(0, "pixwait", 0x200), op(6, "pixwait", 0x8), op(12, "lldcol"), op(24, "pixrel", 0x4),
               op(30, "pixwait", 0x80), op(36, "lldcol"), op(48, "pixwait", 0x40), op(54, "lstcol"),
               op(66, "pixrel", 0xc0), op(72, "pixwait", 0x30), op(78, "lstcol"), op(90, "pixrel", 0x238)]
        self.assertEqual(self.rewrite(ops, 0x20b), [0x200, 0xc, 0x4, 0xc, 0xc, 0xc0, 0xc, 0x238])

    def test_two_pairs_hold_pair_zero(self):
        # mrt_sparse_2_6 fs0: pair 0 released early, pair 2 held to the end.
        # The pairs swap, then the first colour wait is hoisted.
        op = self.op
        ops = [op(0, "pixwait", 0x200), op(6, "pixwait", 0xc), op(12, "lstcol"), op(24, "pixrel", 0xc),
               op(30, "pixwait", 0xc0), op(36, "lstcol"), op(48, "pixrel", 0x2c0)]
        self.assertEqual(self.rewrite(ops, 0x233), [0x200, 0xcc, 0xc0, 0xc, 0x20c])
        # Pair 0 already held (cross_only): no swap.
        ops = [op(0, "pixwait", 0x200), op(6, "pixwait", 0xc0), op(12, "lstcol"), op(24, "pixrel", 0xc0),
               op(30, "pixwait", 0xc), op(36, "lstcol"), op(48, "pixrel", 0x20c)]
        self.assertEqual(self.rewrite(ops, 0x233), [0x200, 0xcc, 0xc0, 0xc, 0x20c])
        # The release mask treats the pairs differently: no swap.
        ops = [op(0, "pixwait", 0x200), op(6, "pixwait", 0xc), op(12, "lstcol"), op(24, "pixrel", 0xc),
               op(30, "pixwait", 0x80), op(36, "lstcol"), op(48, "pixrel", 0x280)]
        self.assertEqual(self.rewrite(ops, 0x273), [0x200, 0x8c, 0xc, 0x80, 0x280])


class SplitTests(PairZeroTests):
    """A fragment made for two runs: one if/else on special register 42, coverage or shading."""

    def split(self, waits, release=0x200, entry=0, middle="cndef", end="cndend", over=0, coverage=1, skip="bn"):
        """Apple's shape for webgl_split_two_colors: a colour store behind each of WAITS."""
        op = self.op
        read = op(entry, "rld", size=8)
        read[4][21], read[4][23] = tiles.HALF_REGISTER, 7
        ops = [read, op(18, "pixwait", 0x200), op(24, "cndst", size=4), op(28, skip, offset=36, size=10),
               op(40, "pixwait", coverage), op(64, middle, size=4)]
        pc = 78
        for wait in waits:
            ops += [op(pc, "pixwait", wait), op(pc + 6, "lstcol", size=14)]
            pc += 20
        ops += [op(68, "bn", offset=pc - 68 + over, size=10), op(pc, end, size=4), op(pc + 4, "pixrel", release)]
        return sorted(ops, key=lambda o: o[0])

    def rewrite(self, ops, release=0x2c2, two_runs=True):
        masks = []

        class Decoder:
            class C:
                @staticmethod
                def compose(form, fields):
                    masks.append(fields[14])
                    Decoder.last = list(fields)
                    return bytes(6)

            def decode(self, raw, forms):
                return forms[0], Decoder.last

        with patch.object(tiles, "isa", return_value=(Decoder(), None)), \
                patch.object(tiles, "instructions", return_value=ops):
            tiles.pixel_protocol_rewrite("g17s", bytes(200), release, "mesa", two_runs=two_runs)
        return masks

    def test_colour_waits_of_the_shading_half(self):
        # One colour stays Apple's. Two: pair 1 becomes pair 2 and the first wait takes both, over the branch that leaves
        # the shading out. The driver gives the final release the classes these waits name.
        self.assertEqual(self.rewrite(self.split([0xc]), 0x2f2), [0x200, 0x1, 0xc, 0x200])
        self.assertEqual(self.rewrite(self.split([0x30, 0xc])), [0x200, 0x1, 0xcc, 0xc, 0x200])
        # Three pairs: every wait is on pair 0 and names no other, so the release names every colour class, as Apple's
        # does in a fragment made for one run.
        self.assertEqual(self.rewrite(self.split([0xc0, 0x30, 0xc]), 0x202), [0x200, 0x1, 0xc, 0xc, 0xc, 0x2fc])

    def test_metadata_and_code_agree(self):
        with self.assertRaisesRegex(ValueError, "without Apple's mark"):
            self.rewrite(self.split([0xc]), 0x2f2, two_runs=False)
        with self.assertRaisesRegex(ValueError, "only by Apple's mark"):
            self.rewrite([op for op in self.split([0xc]) if op[2] != "rld"], 0x2f2)
        # Another special register is not the mark.
        other = self.split([0xc])
        other[0][4][21] = 39
        self.assertEqual(self.rewrite(other, 0x2f2, two_runs=False), [0x200, 0x1, 0xc, 0x200])

    def test_other_forms_are_refused(self):
        forms = {
            "read behind the entry": dict(entry=2), "no else": dict(middle="cndst"), "no end": dict(end="cndef"),
            "past the end": dict(over=4), "a colour wait beside the coverage": dict(coverage=0xd),
            "a release that names classes": dict(release=0x20c), "a call for a branch": dict(skip="bl"),
        }
        for name, form in forms.items():
            with self.subTest(name), self.assertRaisesRegex(ValueError, "unsupported form of a fragment made for two runs"):
                self.rewrite(self.split([0xc], **form), 0x2f2)
        twice = self.split([0xc])
        twice.insert(1, (8, *twice[0][1:]))
        with self.assertRaisesRegex(ValueError, "unsupported form"):
            self.rewrite(twice, 0x2f2)

    test_colour_waits_wait_for_pair_zero = test_refusals = test_a_loop_behind_the_final_release = None
    test_read_only_attachment_zero = test_two_pairs_hold_pair_zero = test_loop_over_the_samples = None


if __name__ == "__main__":
    unittest.main()
