import sys
import unittest
from pathlib import Path
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).parent))
import relocate  # noqa: E402

# A toy encoding with the same shape as the AGX3 control-flow forms: the real
# 2-byte NOP, 4-byte END/CNDRET, 6-byte CNDCALL and 10-byte B/BL with a signed
# 48-bit byte offset in field 0 and the mode in field 11.
SIZES = {b"\x06": 2, b"E": 4, b"R": 4, b"C": 6, b"B": 10, b"L": 10}
NAMES = {b"\x06": "nop", b"E": "end", b"R": "cndret", b"C": "cndcall", b"B": "b", b"L": "bl"}


def op(kind, offset=0):
    if kind in "BL":
        return kind.encode() + (offset & ((1 << 48) - 1)).to_bytes(6, "little") + b"\0\0\0"
    tag = b"\x06" if kind == "N" else kind.encode()
    return tag + b"\0" * (SIZES[tag] - 1)


def toy(code, decoder, buckets):
    pc = 0
    while pc < len(code):
        tag = bytes(code[pc:pc + 1])
        size = SIZES[tag]
        fields = [0] * 12
        if tag in b"BL":
            fields[0] = int.from_bytes(code[pc + 1:pc + 7], "little")
        yield pc, tag, NAMES[tag], size, fields
        pc += size


class ToyWalk:
    """agx3walk.Walk over the toy encoding."""

    def __init__(self, code):
        self.ops = list(toy(code, None, None))
        self.pcs, self.forms, self.sizes = ([op[i] for op in self.ops] for i in (0, 1, 3))
        self.error = None

    def names(self):
        return [op[2] for op in self.ops]

    def select(self, names):
        return [i for i, op in enumerate(self.ops) if op[2] in names]

    def fields(self, i):
        return list(self.ops[i][4])

    def check(self):
        pass


class ToyWalker:
    """agx3walk.Walker over the toy encoding."""

    def scan(self, code):
        return ToyWalk(code)

    def walk(self, code, names=None):
        return (op for op in toy(code, None, None) if names is None or op[2] in names)


WALKER = ToyWalker()


class Composer:
    @staticmethod
    def compose(form, fields):
        return form + fields[0].to_bytes(6, "little") + b"\0\0\0"


class Decoder:
    C = Composer


class RelocateTest(unittest.TestCase):
    def targets(self, body):
        return [(pc, name, pc + (f[0] ^ (1 << 47)) - (1 << 47))
                for pc, _, name, _, f in toy(body, None, None) if name in ("b", "bl")]

    def test_helpers_before_main(self):
        program = op("N") * 2
        helper = op("N") + op("R") + op("N") * 3 + op("R")
        main = op("L", -len(helper)) + op("B", 20) + op("L", -24) + op("E")
        body = relocate.move(program + helper + main, len(program), len(program) + len(helper),
                             Decoder(), WALKER)
        self.assertEqual(body[:len(main)][10:20], main[10:20])
        self.assertEqual(body[len(main):64], op("N") * ((64 - len(main)) // 2))
        self.assertEqual(body[64:], helper)
        self.assertEqual(self.targets(body), [(0, "bl", 64), (10, "b", 30), (20, "bl", 76)])

    def test_helper_after_main(self):
        main = op("L", 14) + op("E") + op("R")
        self.assertEqual(relocate.move(op("N") + main, 2, 2, Decoder(), WALKER), main)

    def test_refusals(self):
        helper = op("R")
        cases = {
            "leaves its function block": op("B", -4) + op("E"),
            "outside the shader body": op("L", -6) + op("E"),
            "indirect call": op("C") + op("E"),
            "no terminator": op("L", -4),
        }
        for message, main in cases.items():
            with self.subTest(message), self.assertRaisesRegex(ValueError, message):
                relocate.move(helper + main, 0, len(helper), Decoder(), WALKER)


def pixel_ops(*ops):
    """(pc, form, name, size, fields) rows for pixel_scan; fields[0] is a
    branch offset, [14] a pixel mask, [25]/[26] depthf's depth/stencil, [57]
    an lstcol tile offset."""
    pc = 0
    for name, values in ops:
        fields = [0] * 64
        for index, value in values.items():
            fields[index] = value
        size = 10 if name in relocate.BRANCHES else 4
        yield pc, name.encode(), name, size, fields
        pc += size


class PixelTest(unittest.TestCase):
    GATE = ("pixwait", 0x200)

    def test_protocol_held_class(self):
        colour = [self.GATE, ("pixwait", 0xc), ("pixrel", 0x20c)]
        relocate.pixel_protocol(colour, 0x2f3)
        # Apple's per-sample depth/coverage loop: class 1 is taken once and
        # ends with the final release.
        loop = [self.GATE, ("pixwait", 0x1), ("pixwait", 0xc), ("pixrel", 0x20c)]
        relocate.pixel_protocol(loop, 0x2f2)
        # A held class must be the fragment's: the loader may not release it too.
        with self.assertRaisesRegex(ValueError, "unexpected pixel wait"):
            relocate.pixel_protocol([self.GATE, ("pixwait", 0xd), ("pixrel", 0x20c)], 0x2f3)
        # Any of the fragment's classes may be held, the others released early.
        relocate.pixel_protocol([self.GATE, ("pixwait", 0xd), ("pixrel", 0x208)], 0x2f2)

    def test_protocol_final_release_keeps_classes(self):
        # a glass background's fragment (Home 0x63a): coverage, then the colour
        # wait and store, and one final release with no class bits: it is made
        # for two runs (tiles.split_else), so that release ends either half.
        glass = [self.GATE, ("pixwait", 0x1), ("pixwait", 0xc), ("pixrel", 0x200)]
        relocate.pixel_protocol(glass, 0x2f2)
        relocate.pixel_protocol([self.GATE, ("pixwait", 0xc), ("pixrel", 0x200)], 0x2f3)
        broken = [
            # The loader releases class 1 too.
            ("unexpected pixel wait", glass, 0x2f3),
            # Class 1 is neither the loader's nor waited for.
            ("incomplete pixel release", [self.GATE, ("pixwait", 0xc), ("pixrel", 0x200)], 0x2f2),
            # A wait after the class's early release, or after the final one.
            ("unexpected pixel wait", [self.GATE, ("pixwait", 0xc), ("pixrel", 0xc),
                                       ("pixwait", 0x4), ("pixrel", 0x200)], 0x2f3),
            ("invalid pixel protocol", glass + [("pixwait", 0x1)], 0x2f2),
            # No final release at all.
            ("incomplete pixel release", glass[:-1] + [("pixrel", 0xd)], 0x2f2),
        ]
        for message, ops, release in broken:
            with self.subTest(ops=ops, release=release), self.assertRaisesRegex(ValueError, message):
                relocate.pixel_protocol(ops, release)

    def test_protocol_owned(self):
        # RealityKit's PBR fragment: release 0, so the loader releases
        # nothing. The fragment waits for the gate and every class at once,
        # class 0x100 included, and releases them all at its end.
        pbr = [("pixwait", 0x3ff), ("pixrel", 0x3ff)]
        relocate.pixel_protocol(pbr, 0)
        relocate.pixel_protocol([self.GATE, ("pixwait", 0xff), ("pixrel", 0xc), ("pixrel", 0x200)], 0)
        broken = [
            # A loader that releases classes leaves the fragment no 0x100 and no combined gate.
            ("invalid pixel protocol", pbr, 0x2f3),
            ("missing pixel gate", [("pixwait", 0x2ff), ("pixrel", 0x2ff)], 0x2f3),
            # Release 0: every class is the fragment's.
            ("incomplete pixel release", [("pixwait", 0x20f), ("pixrel", 0x20f)], 0),
            ("missing pixel gate", [("pixwait", 0xff), ("pixwait", 0x200), ("pixrel", 0x2ff)], 0),
            ("unowned or duplicate pixel release", [("pixwait", 0x2ff), ("pixrel", 0x3ff)], 0),
            ("incomplete pixel release", [("pixwait", 0x3ff), ("pixrel", 0xff)], 0),
        ]
        for message, ops, release in broken:
            with self.subTest(ops=ops, release=release), self.assertRaisesRegex(ValueError, message):
                relocate.pixel_protocol(ops, release)
        # No loader PIXREL: the driver's loader releases nothing.
        with patch("relocate.isa", lambda mesa, arch: (None, None)), \
                patch("relocate.pixel_scan", lambda chip, code, mesa: (tuple(pbr), 229, frozenset())):
            self.assertEqual(relocate.pixel_loader("g16g", b"", {"pixel_release_mask": "0x0"}, None), b"")

    def scan(self, *ops):
        relocate.pixel_scan.cache_clear()
        with patch("relocate.isa", lambda mesa, arch: (None, None)), \
                patch("relocate.instructions", lambda code, d, w, names: (
                    op for op in pixel_ops(*ops) if op[2] in names)):
            return relocate.pixel_scan("g15s", bytes(len(ops)), None)

    def test_scan_writes(self):
        ops, form, writes = self.scan(("pixwait", {14: 0x200}), ("pixwait", {14: 1}),
                                      ("depthf", {25: 1, 26: 1}), ("pixrel", {14: 0x20c}))
        self.assertEqual(ops, (("pixwait", 0x200), ("pixwait", 1), ("pixrel", 0x20c)))
        self.assertEqual(form, b"pixrel")
        self.assertEqual(writes, {"depth", "stencil"})
        # An update inside a backward branch is the per-sample loop.
        _, _, writes = self.scan(("pixwait", {14: 0x200}), ("movmsk", {}),
                                 ("b", {0: (1 << 48) - 4}), ("pixrel", {14: 0x20c}))
        self.assertEqual(writes, {"coverage", "sample_loop", "per_sample"})
        # A forward branch is no loop; one tile offset stored twice is an
        # unrolled per-sample colour.
        _, _, writes = self.scan(("movmsk", {}), ("b", {0: 10}), ("lstcol", {57: 4}),
                                 ("lstcol", {57: 4}), ("pixrel", {14: 0x20c}))
        self.assertEqual(writes, {"coverage", "per_sample"})
        with self.assertRaisesRegex(ValueError, "without a target"):
            self.scan(("depthf", {}))


class RetargetTest(unittest.TestCase):
    # A constant program, main with two unresolved calls (target 0, as Apple
    # leaves a dynamic library call) and a branch, then library code at 64.
    PROGRAM = op("N") * 2
    MAIN = op("L", -4) + op("B", 20) + op("L", -24) + op("E")
    LIBRARY = op("R") + op("N") + op("R")

    def code(self):
        text = self.PROGRAM + self.MAIN
        return text + op("N") * ((64 - len(text)) // 2) + self.LIBRARY

    def test_retarget(self):
        code = self.code()
        body = relocate.retarget(code, [(4, 0, 64), (24, 0, 68)], Decoder(), WALKER, 4)
        self.assertEqual(len(body), len(code))
        self.assertEqual(RelocateTest.targets(None, body[4:]), [(0, "bl", 60), (10, "b", 30), (20, "bl", 64)])
        self.assertEqual(body[:4] + body[14:24] + body[34:], code[:4] + code[14:24] + code[34:])
        # Moving the linked image keeps the calls on their functions.
        moved = relocate.move(body, 4, 4, Decoder(), WALKER)
        self.assertEqual(moved, body[4:])

    def test_refusals(self):
        cases = {
            "invalid call sites": ([(4, 0, 64), (4, 0, 68)], 4),
            "invalid call sites ": ([(4, 0, 64)], 8),
            "unexpected call": ([(14, 34, 64)], 4),
            "unexpected call ": ([(4, 8, 64)], 4),
            "not a branch instruction": ([(6, 0, 64)], 4),
            "did not round-trip": ([(4, 0, 66)], 4),
        }
        for message, (calls, start) in cases.items():
            with self.subTest(message), self.assertRaisesRegex(ValueError, message.strip()):
                relocate.retarget(self.code(), calls, Decoder(), WALKER, start)


class DeviceStores(unittest.TestCase):
    """relocate.device_stores(): what of a function's code stores to device memory. An instruction here is its name and
    the fields the check reads: 2 the GPR written, 9 and 10 its kind and size, 21 and 23 a special register and its kind,
    31 the GPR of a store's address, 38 and 39 the address's kind and size. isel has the GPR it writes in 3, 10 and 11."""

    LOW, HIGH = ("rld", {2: 18, 9: 2, 10: 2, 21: 64, 23: 7}), ("rld", {2: 20, 9: 2, 10: 1, 21: 65, 23: 7})
    RECORD = ("stdev", {2: 10, 9: 2, 10: 2, 31: 18, 38: 2, 39: 3})

    def stores(self, stage, *ops, target=None):
        def walk(code, decoder, walker, names=None):
            for pc, (name, fields) in enumerate(ops):
                if name is None:
                    raise ValueError("no form")
                if names is None or name in names:
                    yield pc, 0, name, 8, [fields.get(i, 0) for i in range(160)]
        jumps = [] if target is None else [(9, 0, "b", [], target)]
        with (patch.object(relocate, "isa", lambda mesa, arch: (None, None)), patch.object(relocate, "instructions", walk),
              patch.object(relocate, "branches", lambda *a: (set(), jumps, []))):
            return relocate.device_stores("g17s", stage, b"", None)

    def test_any_store(self):
        load = ("lddev", {2: 4, 9: 2, 10: 2})
        for stage in ("vertex", "fragment", "mesh"):
            self.assertFalse(self.stores(stage, load, ("sttg", {}), ("imgld", {})))
            for op in ("stdev", "atomicdev"):
                self.assertTrue(self.stores(stage, load, (op, {38: 3, 39: 3})), (stage, op))
            # Code past an instruction the tables do not name is not known.
            self.assertTrue(self.stores(stage, load, (None, {})))

    def test_a_mesh_functions_own_records(self):
        add = lambda at, size=2: ("iadd32", {2: at, 9: 2, 10: size})
        self.assertFalse(self.stores("mesh", self.LOW, self.HIGH, self.RECORD))
        # Its neighbours may change between, and a record may be stored twice.
        self.assertFalse(self.stores("mesh", self.LOW, self.HIGH, add(16), add(21, 1), add(22), self.RECORD, self.RECORD))
        for op in ("copy", "ldimm", "sll", "bit_or", "iadd", "iself32", "iseli16"):
            self.assertFalse(self.stores("mesh", self.LOW, self.HIGH, (op, {2: 21, 9: 2, 10: 1}), self.RECORD), op)
        # A staging register is no GPR, and the select of the older encoding names its GPR in other fields.
        self.assertFalse(self.stores("mesh", self.LOW, self.HIGH, ("copy", {2: 18, 9: 5, 10: 2}), self.RECORD))
        self.assertFalse(self.stores("mesh", self.LOW, self.HIGH, ("isel", {2: 1, 3: 21, 10: 2, 11: 1}), self.RECORD))
        # A branch to the first of the reads or past the store is outside.
        for target in (0, 3):
            self.assertFalse(self.stores("mesh", self.LOW, self.HIGH, self.RECORD, ("end", {}), target=target))
        # Not in another stage: an object function has two registers of its own for its payload, the others none.
        payload = ("rld", {**self.LOW[1], 21: 62}), ("rld", {**self.HIGH[1], 21: 63})
        for stage in ("vertex", "fragment", "object"):
            self.assertTrue(self.stores(stage, self.LOW, self.HIGH, self.RECORD))
        for stage in ("vertex", "fragment", "mesh"):
            self.assertTrue(self.stores(stage, *payload, self.RECORD))
        self.assertFalse(self.stores("object", *payload, self.RECORD))
        self.assertTrue(self.stores("object", *payload, self.RECORD, ("stdev", {**self.RECORD[1], 31: 30})))

    def test_a_mesh_functions_other_stores(self):
        write = lambda at, size, name="iadd32": (name, {2: at, 9: 2, 10: size})
        other = lambda **k: ("stdev", {**self.RECORD[1], **{int(n[1:]): v for n, v in k.items()}})
        for name, ops in {
            "no address": (self.RECORD,),
            "half an address": (self.LOW, self.RECORD),
            "the high word alone": (self.HIGH, self.RECORD),
            "words apart": (self.LOW, ("rld", {**self.HIGH[1], 2: 24}), self.RECORD),
            "words in staging registers": (("rld", {**self.LOW[1], 9: 5}), ("rld", {**self.HIGH[1], 9: 5}), self.RECORD),
            "another special register": (self.LOW, ("rld", {**self.HIGH[1], 21: 63}), self.RECORD),
            "another register": (self.LOW, self.HIGH, other(f31=4)),
            "a uniform": (self.LOW, self.HIGH, other(f38=3)),
            "32 bits": (self.LOW, self.HIGH, other(f39=2)),
            "an atomic": (self.LOW, self.HIGH, ("atomicdev", self.RECORD[1])),
            "the low word written again": (self.LOW, self.HIGH, write(19, 1), self.RECORD),
            "the high word written again": (self.LOW, self.HIGH, write(20, 1), self.RECORD),
            "a pair that reaches it": (self.LOW, self.HIGH, write(17, 2), self.RECORD),
            "an instruction that may write more": (self.LOW, self.HIGH, write(4, 2, "lddev"), self.RECORD),
            "a select over it": (self.LOW, self.HIGH, ("isel", {2: 1, 3: 19, 10: 2, 11: 1}), self.RECORD),
            "a select of another form": (self.LOW, self.HIGH, ("isel", {2: 1}), self.RECORD),
            "another block": (self.LOW, self.HIGH, ("cndst", {}), self.RECORD),
            "behind a branch": (self.LOW, self.HIGH, ("bn", {}), self.RECORD),
            "the function's own first": (self.LOW, self.HIGH, other(f31=30), self.RECORD),
            "the function's own behind it": (self.LOW, self.HIGH, self.RECORD, other(f31=30)),
        }.items():
            with self.subTest(name):
                self.assertTrue(self.stores("mesh", *ops))
        for target in (1, 2):
            self.assertTrue(self.stores("mesh", self.LOW, self.HIGH, self.RECORD, target=target))


if __name__ == "__main__":
    unittest.main()
