"""Which tile functions with barriers the worker takes (rendezvous.py). Synthetic instructions, CPU only."""
import unittest

from rendezvous import PLAIN, rendezvous

GROUP, DEVICE = bytes.fromhex("070454610900"), bytes.fromhex("070454850800")
# The same two on agx3c (G17S).
GROUP_C, DEVICE_C = bytes.fromhex("275100060000"), bytes.fromhex("0f6900060000")
SIZES = {"b": 10, "bn": 10, "barrier": 6, "end": 4}


class Program:
    """Instructions laid out one after another; branches name the instruction they go to."""

    def __init__(self, *items):
        self.items = items

    def build(self):
        at, places = 0, []
        for item in self.items:
            places.append(at)
            at += SIZES.get(item[0], 4)
        ops, code = [], bytearray(at)
        for pc, (name, values, *extra) in zip(places, self.items):
            fields = [0] * 90
            for i, value in values.items():
                fields[i] = value
            if name in ("b", "bn"):
                fields[0] = (places[extra[0]] - pc) & (1 << 48) - 1
            size = SIZES.get(name, 4)
            code[pc:pc + size] = extra[0] if name == "barrier" else bytes([1] * size)
            ops.append((pc, 0, name, size, fields))
        return ops, bytes(code)

    def check(self):
        return rendezvous(*self.build())


def barrier(kind=GROUP):
    return ("barrier", {}, kind)


END = ("end", {})
STORE = ("sttg", {2: 10})
THEN, ELSE, FI = ("cndst", {12: 1}), ("cndef", {12: 1}), ("cndend", {10: 1})


def loop(limit=None, step=None, start=None, test=None, pop=None, body=(), late=()):
    """for (r = 128; r >= 4; r >>= 2) { barrier; body }, as applegpu-nt compiles modern_tile_average."""
    head = [start or ("ldimm", {2: 4, 9: 2, 10: 2, 14: 128})]
    inside = [*body, limit or ("icmp", {2: 4, 9: 2, 10: 2, 16: 4, 24: 1, 25: 1, 42: 1}), barrier(),
              step or ("srl", {2: 4, 9: 2, 10: 2, 16: 4, 23: 2, 24: 2, 30: 2, 38: 1, 39: 2, 52: 1, 53: 2}), *late]
    return [*head, *inside, test or ("cndlt", {0: 1, 12: 2}), ("b", {}, 1), pop or ("cndend", {10: 2}), END]


class RendezvousTests(unittest.TestCase):
    def refuse(self, why, *items):
        with self.assertRaisesRegex(ValueError, "tile function with a threadgroup barrier: " + why):
            Program(*items).check()

    def test_straight_line(self):
        self.assertEqual(Program(STORE, barrier(), STORE, barrier(DEVICE), END).check(), 2)
        self.assertEqual(Program(STORE, barrier(GROUP_C), STORE, barrier(DEVICE_C), END).check(), 2)
        self.assertEqual(Program(STORE, END).check(), 0)

    def test_barriers_beside_conditions(self):
        self.assertEqual(Program(barrier(), THEN, STORE, FI, barrier(), END).check(), 2)
        # bn to the else, and to the end of the condition.
        self.assertEqual(Program(THEN, ("bn", {}, 3), STORE, ELSE, ("bn", {}, 6), STORE, FI, barrier(), END).check(), 1)

    def test_a_barrier_some_threads_skip(self):
        for items in ((THEN, barrier(), FI, END), (THEN, STORE, ELSE, barrier(), FI, END),
                      (THEN, THEN, FI, barrier(), FI, END)):
            with self.subTest(items=items):
                self.refuse("a barrier only some threads reach", *items)

    def test_branches(self):
        self.refuse("a branch out of its condition", THEN, ("bn", {}, 4), STORE, FI, barrier(), END)
        self.refuse("a branch out of its condition", THEN, ("bn", {}, 4), STORE, ELSE, FI, barrier(), END)
        self.refuse("a branch out of its condition", STORE, THEN, ("bn", {}, 0), FI, barrier(), END)
        self.refuse("a branch out of its condition", THEN, ("bn", {}, 1), FI, barrier(), END)
        self.refuse("unsupported branch", ("bn", {}, 1), barrier(), END)
        self.refuse("unsupported branch", ("b", {}, 2), barrier(), END)
        self.refuse("unsupported branch", THEN, ("bn", {11: 1}, 2), FI, barrier(), END)

    def test_branch_into_an_instruction(self):
        ops, code = Program(THEN, ("bn", {}, 2), FI, barrier(), END).build()
        ops[1][4][0] += 2
        with self.assertRaisesRegex(ValueError, "a branch out of its condition"):
            rendezvous(ops, code)

    def test_conditions(self):
        self.refuse("unsupported condition", ("cndst", {12: 2}), FI, barrier(), END)
        self.refuse("unsupported else", ELSE, barrier(), END)
        self.refuse("unsupported else", THEN, ELSE, ELSE, FI, barrier(), END)
        self.refuse("unsupported else", THEN, ("cndef", {12: 2}), FI, barrier(), END)
        self.refuse("unsupported end of a condition", FI, barrier(), END)
        self.refuse("unsupported end of a condition", THEN, ("cndend", {10: 2}), barrier(), END)
        self.refuse("an early end", THEN, barrier(), END)
        self.refuse("an early end", END, barrier(), END)
        self.refuse("it does not finish at its end", barrier())

    def test_code_past_the_end(self):
        ops, code = Program(barrier(), END).build()
        with self.assertRaisesRegex(ValueError, "it does not finish at its end"):
            rendezvous(ops, code + b"\0\0")

    def test_instructions(self):
        for name in ("brk", "bl", "cndcall", "cndret", "cndcf", "movmsk", "quadshfl", "simdbcast", "sRedAND",
                     "atomictg", "atomicdev", "f32dfdx", "sel_unknown", "vseli32", "iadd32x"):
            with self.subTest(name=name):
                self.assertNotIn(name, PLAIN)
                self.refuse(f"unsupported instruction {name}", (name, {}), barrier(), END)

    def test_barrier_kinds(self):
        # The imageblock barrier, a memory-only fence and one never seen; on agx3c a barrier of no
        # memory, a device fence and a texture fence.
        for code in ("070454690900", "070454410901", "070454000000", "075100060000", "0f2b00060000", "872700060000"):
            with self.subTest(code=code):
                self.refuse("unsupported barrier", barrier(bytes.fromhex(code)), END)

    def test_loop(self):
        self.assertEqual(Program(*loop()).check(), 1)
        self.assertEqual(Program(*loop(body=[THEN, STORE, FI, ("lddev", {2: 6})])).check(), 1)
        # A register of the body may not reach the counter, r2 (halves 4 and 5).
        for register in (0, 3, 4, 5):
            with self.subTest(register=register):
                self.refuse("a barrier in a loop whose count may differ", *loop(body=[("lddev", {2: register})]))

    def test_loop_agx3c(self):
        # G17S's modern_tile_average: the fields above beside the class constants of agx3c.
        start = ("ldimm", {2: 4, 9: 2, 10: 2, 14: 128, 15: 3, 16: 105})
        limit = ("icmp", {2: 4, 9: 2, 10: 2, 16: 4, 24: 1, 25: 1, 32: 3, 33: 82, 42: 1})
        shift = {2: 4, 9: 2, 10: 2, 16: 4, 23: 2, 24: 2, 27: 1, 30: 2, 38: 1, 39: 2, 52: 1, 53: 2, 58: 3, 59: 183}
        test, pop = ("cndlt", {0: 1, 2: 3, 3: 31, 12: 2}), ("cndend", {0: 3, 1: 30, 10: 2, 14: 2, 15: 1, 16: 2})
        parts = dict(start=start, limit=limit, step=("srl", shift), test=test, pop=pop)
        self.assertEqual(Program(*loop(**parts, body=[("iadd32", {2: 6}), ("fseli32", {2: 8})])).check(), 1)
        for change in (dict(body=[("iadd32", {2: 4})]), dict(step=("srl", shift | {30: 0})),
                       dict(limit=("icmp", limit[1] | {31: 1}))):
            with self.subTest(change=change):
                self.refuse("a barrier in a loop whose count may differ", *loop(**parts | change))

    def test_loop_count(self):
        why = "a barrier in a loop whose count may differ"
        shift = {2: 4, 9: 2, 10: 2, 16: 4, 23: 2, 24: 2, 30: 2, 38: 1, 39: 2, 52: 1, 53: 2}
        compare = {2: 4, 9: 2, 10: 2, 16: 4, 24: 1, 25: 1, 42: 1}
        for edit in ({30: 0}, {16: 8}, {24: 1}, {52: 0}, {2: 6}):
            with self.subTest(shift=edit):
                self.refuse(why, *loop(step=("srl", shift | edit)))
        for edit in ({24: 2}, {25: 2}, {31: 1}, {2: 8}, {2: 5}):
            with self.subTest(compare=edit):
                self.refuse(why, *loop(limit=("icmp", compare | edit)))
        self.refuse(why, *loop(limit=("fcmp", compare)))
        self.refuse(why, *loop(step=("iadd", shift)))
        self.refuse(why, *loop(start=("lddev", {2: 4})))
        self.refuse(why, *loop(start=("ldimm", {2: 4, 9: 2, 10: 1})))
        self.refuse(why, *loop(start=("ldimm", {2: 20, 9: 2, 10: 2})))
        # Another compare after it could decide the loop.
        self.refuse(why, *loop(late=[("icmp", {2: 8})]))
        self.refuse(why, *loop(late=[("fcmp", {2: 8})]))
        self.refuse(why, *loop(test=("cndlt", {0: 1, 1: 1, 12: 2})))
        # A step or test only some threads run.
        self.refuse(why, *loop(step=("nop", {}), late=[THEN, ("srl", shift), FI]))
        self.refuse(why, *loop(limit=("nop", {}), late=[THEN, ("icmp", compare), FI]))

    def test_loop_shape(self):
        self.refuse("unsupported loop", *loop(test=("cndlt", {0: 1, 12: 1})))
        self.refuse("unsupported loop", *loop(pop=("cndend", {10: 1})))
        items = loop()
        items[-3] = ("bn", {}, 1)
        self.refuse("unsupported loop", *items)
        # A loop that starts inside a condition, runs forward, or closes another.
        items = [THEN, STORE, FI, barrier(), ("cndlt", {12: 2}), ("b", {}, 1), ("cndend", {10: 2}), END]
        self.refuse("unsupported loop", *items)
        items[-3] = ("b", {}, 7)
        self.refuse("unsupported loop", *items)
        self.refuse("unsupported loop", barrier(), STORE, ("cndlt", {12: 2}), ("b", {}, 1), ("cndend", {10: 2}),
                    ("cndlt", {12: 2}), ("b", {}, 0), ("cndend", {10: 2}), END)
        self.refuse("unsupported loop", THEN, STORE, ("cndlt", {12: 2}), ("b", {}, 1), ("cndend", {10: 2}), FI,
                    barrier(), END)
        self.refuse("unsupported loop", barrier(), ("cndlt", {12: 2}), END)

    def test_a_loop_without_a_barrier(self):
        # Its count is its own business; the barrier after it is met by every thread.
        self.assertEqual(Program(("lddev", {2: 4}), STORE, ("icmp", {2: 4}), ("cndlt", {12: 2}), ("b", {}, 1),
                                 ("cndend", {10: 2}), barrier(), END).check(), 1)


if __name__ == "__main__":
    unittest.main()
