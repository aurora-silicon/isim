"""The thread index of tile functions (tile.position_index). CPU only: the code is decoded and followed here."""
import os
from pathlib import Path
import unittest

from bindings import Table
from compute import max_threads
import relocate
from relocate import instructions, isa
from test_bindings import flatbuffer
from tile import (INDEX_GPRS, _fields, add_shifted, and_bits, copy_half, encode, index_prologue, indexed_program,
                  position_index, shift_right, sr_read)

MESA = Path(os.environ.get("ISIM_MESA", Path(__file__).resolve().parents[4] / "mesa"))
CHIPS = {"g15s": "agx3b", "g16g": "agx3b", "g17p": "agx3b", "g17s": "agx3c"}
END = b"\x0e\x00\x00\x00"
TILES = ((16, 16), (32, 16), (32, 32))
# What Mesa's C encoders give (agx3_sr_encode, agx3_alu_bit_imm, agx3_alu_srl_imm16, agx3_iadd_encode,
# agx3_copy_encode_reg16): the instruction here, then its AGX3B and AGX3C bytes.
MESA_BYTES = (
    ((sr_read, 16, 9, 1), "84a41006", "84a41006"),
    ((sr_read, 17, 10, 2), "84a51426", "84a51426"),
    ((and_bits, 20, 16, 1, (1, 2)), "a3100781106200000000", "a30c07023020a30a4080"),
    ((and_bits, 21, 16, 6), "a3100787040200000000", "a30007033020a30a8081"),
    ((add_shifted, 22, 20, False, 21, 1), "9f015416022854481005", "b70004ba2100a30a40050400"),
    ((add_shifted, 22, 22, True, 20, 3), "9f015416022c50681015", "b70204ba2100a30a08050001"),
    ((shift_right, 18, 16, 3), "a700541202200c00c0100100", "b70000982200a102f08000340000"),
    ((copy_half, 2, 22), "13160100", "13160100"),
    ((copy_half, 2, 22, 0, 5), "1316070002a000000000", "3316072a2220a002"),
    ((copy_half, 2, 22, 1), "13162100", "13162100"),
)


def quad_order(x, y):
    """The lane of a pixel in its 8x4 block, as G15S numbered them on hardware (M3 Pro, 22 Dec 2026)."""
    return x & 1 | (y & 1) << 1 | (x & 6) << 1 | (y & 2) << 3


def run(ops, registers, special):
    """Follow straight-line code: `registers` are halves, `special` what each special register holds."""
    def value(f, at, wide):
        return registers[at] | (registers[at + 1] << 16 if wide else 0)

    for pc, _, name, _, f in ops:
        if name == "rld":
            out, wide = special[f[21]], f[10] == 2
        elif name == "copy":
            out, wide = value(f, f[16], f[24] == 2), f[10] == 2
        elif name == "bit_and":
            out, wide = value(f, f[16], f[24] == 2) & f[29], f[10] == 2
        elif name == "srl":
            out, wide = value(f, f[16], f[24] == 2) >> f[30], f[10] == 2
        elif name in ("iadd", "iadd32"):
            out, wide = value(f, f[16], f[24] == 2) + (value(f, f[31], f[39] == 2) << (f[54] or f[55])), f[10] == 2
        elif name in ("nop", "end"):
            continue
        else:
            raise AssertionError(f"{name} at {pc:#x}")
        registers[f[2]] = out & 0xffff
        if wide:
            registers[f[2] + 1] = out >> 16 & 0xffff


@unittest.skipUnless((MESA / "src/aurora/compiler/agx3_compose/agx3b_tables.txt").exists(),
                     "needs the mesa tree (ISIM_MESA)")
class TileIndexTests(unittest.TestCase):
    def isa(self, chip):
        return isa(MESA, CHIPS[chip])

    def code(self, chip, *ops):
        """A program of these instructions (functions above without `m5`, or bytes)."""
        decoder, _ = self.isa(chip)
        m5 = chip == "g17s"
        return b"".join(op if isinstance(op, bytes) else encode(decoder, *op[0](m5, *op[1:])) for op in ops) + END

    def index_program(self, chip):
        """thread_index_in_threadgroup as Apple's compiler makes it: group * 32 + lane, into words 4 and 6."""
        return self.code(chip, (sr_read, 2, 7, 1), (sr_read, 3, 6, 2), (and_bits, 8, 3, 7, (1, 2)),
                         (and_bits, 9, 3, 24), (add_shifted, 4, 2, False, 8, 0), (copy_half, 10, 2), (copy_half, 11, 3))

    def walk(self, chip, code):
        return list(instructions(code, *self.isa(chip)))

    def test_encoders_are_mesas(self):
        for i, chip in enumerate(("g15s", "g17s"), 1):
            decoder, _ = self.isa(chip)
            for row in MESA_BYTES:
                (make, *args), want = row[0], row[i]
                with self.subTest(chip=chip, make=make.__name__, args=args):
                    self.assertEqual(encode(decoder, *make(chip == "g17s", *args)).hex(), want)

    def test_index_is_unique_in_every_tile(self):
        # Every thread of every tile size, through the code each chip gets. The group register reads 0
        # and the lane register repeats, as on hardware: neither may be used.
        for chip in CHIPS:
            for gprs in (12, 26, 90):
                out, registers = position_index(self.index_program(chip), gprs, chip, MESA)
                self.assertEqual(registers, gprs + INDEX_GPRS)
                ops = self.walk(chip, out)
                self.assertNotIn(6, [op[4][21] for op in ops if op[2] == "rld"])
                self.assertNotIn(7, [op[4][21] for op in ops if op[2] == "rld"])
                index = {}
                for y in range(32):
                    for x in range(32):
                        halves = [0xdead] * 256
                        run(ops, halves, {9: x, 10: y})
                        lane, group = halves[10], halves[11]
                        self.assertEqual(lane, quad_order(x, y))
                        index[x, y] = group * 32 + lane
                        # Nothing past the registers the driver is told of.
                        self.assertEqual(set(halves[registers:]), {0xdead})
                for w, h in TILES:
                    with self.subTest(chip=chip, gprs=gprs, tile=(w, h)):
                        self.assertEqual(sorted(index[x, y] for y in range(h) for x in range(w)), list(range(w * h)))

    def test_quads_and_groups(self):
        # A SIMD group is an 8x4 block and four lanes in a row are a 2x2 quad.
        ops = self.walk("g15s", position_index(self.index_program("g15s"), 12, "g15s", MESA)[0])
        blocks, quads = {}, {}
        for y in range(32):
            for x in range(32):
                halves = [0] * 256
                run(ops, halves, {9: x, 10: y})
                blocks.setdefault(halves[11], set()).add((x // 8, y // 4))
                quads.setdefault((halves[11], halves[10] >> 2), []).append((x, y))
        self.assertEqual((len(blocks), {len(b) for b in blocks.values()}), (32, {1}))
        self.assertEqual(len(quads), 256)
        for pixels in quads.values():
            x, y = min(pixels)
            self.assertEqual(sorted(pixels), sorted((x + i, y + j) for i in (0, 1) for j in (0, 1)))
            self.assertEqual((x % 2, y % 2), (0, 0))

    def test_only_the_reads_change(self):
        for chip in CHIPS:
            code = self.index_program(chip)
            out, _ = position_index(code, 12, chip, MESA)
            before, after = self.walk(chip, code), self.walk(chip, out)
            self.assertEqual(len(after), len(before) + len(index_prologue(chip == "g17s", 12)))
            tail = after[-len(before):]
            start = len(out) - len(code)
            self.assertEqual([op[0] - start for op in tail], [op[0] for op in before])
            self.assertEqual([i for i, (a, b) in enumerate(zip(before, tail)) if a[1:] != b[1:]], [0, 1])
            self.assertEqual([op[2] for op in tail[:2]], ["copy", "copy"])

    def test_program_without_the_group_is_kept(self):
        for chip in CHIPS:
            for ops in ([(sr_read, 0, 9, 1), (sr_read, 1, 10, 1)], [(sr_read, 2, 7, 1)], [(sr_read, 2, 34, 1)]):
                code = self.code(chip, *ops)
                self.assertEqual(position_index(code, 4, chip, MESA), (code, 4))
        self.assertEqual(position_index(END, 4, "g15s", MESA), (END, 4))

    def test_the_layer(self):
        # Special register 12, a half, for a driver that draws the function in every layer.
        for chip in CHIPS:
            code = self.code(chip, (sr_read, 2, 12, 1))
            self.assertEqual(position_index(code, 4, chip, MESA, layered=True), (code, 4))
            with self.assertRaisesRegex(ValueError, r"reads render_target_array_index \(special register 12\)"):
                position_index(code, 4, chip, MESA)

    def test_covered_samples(self):
        # Apple's compiler reads them with several samples a pixel only.
        for chip in CHIPS:
            code = self.code(chip, (sr_read, 2, 39, 1))
            for samples in (2, 4, 8):
                self.assertEqual(position_index(code, 4, chip, MESA, samples), (code, 4))
            with self.subTest(chip=chip), self.assertRaisesRegex(ValueError, "special register 39"):
                position_index(code, 4, chip, MESA)
            with self.subTest(chip=chip), self.assertRaisesRegex(ValueError, "special register 17"):
                position_index(self.code(chip, (sr_read, 2, 17, 1)), 4, chip, MESA, 4)

    def test_the_cache_hint_and_waits_of_a_read_are_kept(self):
        decoder, _ = self.isa("g17s")
        name, fields = sr_read(True, 3, 6, 2)
        code = encode(decoder, name, fields | {11: 1, 30: 1, 32: 1}) + END
        out, _ = position_index(code, 8, "g17s", MESA)
        moved = self.walk("g17s", out)[len(index_prologue(True, 8))]
        self.assertEqual(moved[4], _fields(copy_half(True, 3, 16, 1, 5)[1]))
        self.assertEqual(moved[3], 8)
        # G17S reads with the cache hint are 8 bytes, the copy 4: the rest is filled up.
        code = encode(decoder, name, fields | {11: 1}) + END
        self.assertEqual(len(code), 12)
        out, _ = position_index(code, 12, "g17s", MESA)
        moved = self.walk("g17s", out)[len(index_prologue(True, 12)):]
        self.assertEqual([op[2] for op in moved], ["copy", "nop", "nop", "end"])
        self.assertEqual(moved[0][4], _fields(copy_half(True, 3, 20, 1)[1]))
        # A read that waits, on the other chips.
        decoder, _ = self.isa("g15s")
        name, fields = sr_read(False, 3, 6, 2)
        out, _ = position_index(encode(decoder, name, fields | {30: 1}) + END, 12, "g15s", MESA)
        self.assertEqual(self.walk("g15s", out)[len(index_prologue(False, 12))][4],
                         _fields(copy_half(False, 3, 20, 0, 1)[1]))

    def test_refusals(self):
        for chip in CHIPS:
            for sr, why in ((17, "threads_per_threadgroup"), (18, "threads_per_threadgroup"), (13, "a value"),
                            (11, "a value"), (36, "a value")):
                with self.subTest(chip=chip, sr=sr), self.assertRaisesRegex(ValueError, rf"{why}.*register {sr}\)"):
                    position_index(self.code(chip, (sr_read, 2, sr, 1)), 8, chip, MESA)
            # The group beside the active lane.
            with self.assertRaisesRegex(ValueError, "beside its active lane"):
                position_index(self.code(chip, (sr_read, 2, 6, 1), (sr_read, 3, 34, 1)), 8, chip, MESA)
            for gprs in (7, 184, 256):
                with self.subTest(gprs=gprs), self.assertRaisesRegex(ValueError, "no room beside its"):
                    position_index(self.index_program(chip), gprs, chip, MESA)

    def test_registers_do_not_cost_threads(self):
        # A barrier needs every thread of the tile at once, so the added registers may not lower how many fit.
        steps = [g for g in range(4, 180, 2) if max_threads(g + INDEX_GPRS) != max_threads(g)]
        self.assertTrue(steps)
        for gprs in steps:
            with self.assertRaisesRegex(ValueError, "no room"):
                position_index(self.index_program("g15s"), gprs, "g15s", MESA)

    def test_lane_operations_are_refused_beside_the_group(self):
        # One instruction of each kind, by its name in the walker's result: which encoding it has does not matter.
        original = relocate.instructions
        code = self.index_program("g15s")
        ops = self.walk("g15s", code)
        for name in ("sRediadd", "qRediadd", "simdbcast", "simdiballot", "quadshfl", "shfl", "f32dfdx", "bl", "smp"):
            changed = [list(op) for op in ops]
            changed[4][2] = name
            relocate.instructions = lambda *_, changed=changed: iter(changed)
            try:
                with self.subTest(name=name), self.assertRaisesRegex(ValueError, f"SIMD group beside {name} at"):
                    position_index(code, 12, "g15s", MESA)
            finally:
                relocate.instructions = original

    def test_program_and_register_count(self):
        # Main grows behind the constant program and the metadata names the registers it now uses.
        pre = b"\x06\x00" * 32
        metadata = flatbuffer({0: {0: 13, 38: 368}})
        for chip in CHIPS:
            code = self.index_program(chip)
            image, main, launch = indexed_program(pre, pre + code, code, metadata, chip, MESA)
            self.assertEqual(image, pre + main)
            self.assertEqual(main, position_index(code, 26, chip, MESA)[0])
            self.assertEqual((Table(launch).table(0).scalar(0), Table(launch).table(0).scalar(38)), (18, 368))
            self.assertEqual(sum(a != b for a, b in zip(launch, metadata)), 1)
            for image in (pre + code + END, pre + END + code):
                with self.assertRaisesRegex(ValueError, "beside outlined functions"):
                    indexed_program(pre, image, code, metadata, chip, MESA)
            # Any other program, and all it comes with, is left alone, outlined functions or not.
            for image in (pre + END, pre + END + END):
                self.assertEqual(indexed_program(pre, image, END, metadata, chip, MESA), (image, END, metadata))
        with self.assertRaisesRegex(ValueError, "without a register count"):
            indexed_program(pre, pre + code, code, flatbuffer({0: {38: 368}}), "g15s", MESA)


if __name__ == "__main__":
    unittest.main()
