"""agx3walk.py: relocate's instruction walk on Mesa's C decoder (libagx3walk.so), against the same walk on Mesa's
Python decoder (agx3_table.py), over code made only with Mesa's decoder: random bytes with a form's constant bits,
kept where the Python decoder decodes them as that form."""
import atexit
import os
from pathlib import Path
import random
import shutil
import tempfile
import unittest

import agx3walk

MESA = Path(os.environ.get("ISIM_MESA", Path(__file__).resolve().parents[4] / "mesa"))
TABLES = agx3walk.tables(MESA)
CC = os.environ.get("CC", "cc")
BUILT = {}


def use_library():
    """Point agx3walk at a libagx3walk.so for MESA: the library path's when it matches, else one this test run builds
    (CC). Its path, or None when there is neither."""
    if "path" not in BUILT:
        try:
            agx3walk.library(MESA)
            BUILT["path"] = agx3walk.LIBRARY
        except agx3walk.Unavailable:
            BUILT["path"] = None
            if shutil.which(CC.split()[0]):
                tmp = tempfile.mkdtemp(prefix="test-agx3walk-")
                atexit.register(shutil.rmtree, tmp, True)
                agx3walk.build(MESA, Path(tmp) / "libagx3walk.so", CC)
                BUILT["path"] = agx3walk.LIBRARY = str(Path(tmp) / "libagx3walk.so")
    return BUILT["path"]


def table(arch):
    from relocate import isa
    decoder, walker = isa(MESA, arch)
    return decoder, walker


def reference(code, decoder):
    """relocate.instructions() as oncc v1.2 walked: each form of the lead byte whose constant bits match, decoded alone
    by Mesa's Python decoder; exactly one must reproduce the bytes."""
    forms = decoder.T["forms"]
    code = bytes(code)
    pc = 0
    while pc < len(code):
        matches = []
        for form, (name, _, size, root) in enumerate(forms):
            raw = code[pc:pc + size]
            if pc + size > len(code) or not decoder.fixed_ok(root, raw):
                continue
            result = decoder.decode(raw, [form])
            if result:
                matches.append((form, name, size, list(result[1])))
        if len(matches) != 1:
            raise ValueError(f"unknown or ambiguous instruction at {pc:#x}")
        form, name, size, fields = matches[0]
        yield pc, form, name, size, fields
        pc += size


def reference_branches(code, walker, base, indirect=False):
    """relocate.branches() as p2a had it: over a walk of every instruction."""
    from relocate import BRANCHES, INDIRECT
    starts, transfers, names = set(), [], []
    for pc, form, name, size, fields in walker.walk(code):
        starts.add(base + pc)
        names.append(name)
        if name in INDIRECT and not indirect:
            raise ValueError(f"indirect call at {base + pc:#x}")
        if name in BRANCHES:
            if size != 10 or fields[11]:
                raise ValueError(f"unexpected branch mode at {base + pc:#x}")
            target = base + pc + (fields[0] ^ (1 << 47)) - (1 << 47)
            transfers.append((pc, form, name, fields, target))
    return starts, transfers, names


def outcome(walk):
    """The instructions a walk yields, and its error."""
    ops = []
    try:
        for op in walk:
            ops.append(op)
    except ValueError as exc:
        return ops, str(exc)
    return ops, None


def outcome_of(call):
    """A call's result, or its ValueError's message."""
    try:
        return call(), None
    except ValueError as exc:
        return None, str(exc)


def samples(decoder, rng, densities=(0, 0.05, 0.15, 0.3)):
    """(form, bytes) per form: its root's constant bits alone, and with each other bit set at random at these
    densities, wherever the Python walk takes the bytes alone as one instruction of that form."""
    T = decoder.T
    out = []
    for form, (_, _, size, root) in enumerate(T["forms"]):
        start, count = T["nodes"][root][:2]
        for density in densities:
            bits = sum(1 << i for i in range(8 * size) if rng.random() < density)
            raw = bytearray(bits.to_bytes(size, "little"))
            for w, m, v in T["fixeds"][start:start + count]:
                word = (raw[2 * w] | raw[2 * w + 1] << 8) & ~m | v
                raw[2 * w:2 * w + 2] = word.to_bytes(2, "little")
            ops, error = outcome(reference(raw, decoder))
            if not error and [op[1] for op in ops] == [form]:
                out.append((form, bytes(raw)))
    return out


@unittest.skipUnless((TABLES / "agx3b_tables.txt").exists(), "needs the mesa tree (ISIM_MESA)")
class Agx3WalkTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        if not use_library():
            raise unittest.SkipTest(f"no libagx3walk.so for {MESA} and no C compiler ({CC})")

    def test_c_walk_is_the_python_walk(self):
        rng = random.Random(1)
        for arch in agx3walk.ARCHS:
            decoder, walker = table(arch)
            ops = samples(decoder, rng)
            forms = {form for form, _ in ops}
            self.assertGreater(len(forms), 0.9 * len(decoder.T["forms"]), arch)
            buffers = [raw for _, raw in ops]
            for _ in range(60):
                code = b"".join(raw for _, raw in rng.choices(ops, k=rng.randrange(1, 60)))
                buffers.append(code)
                buffers.append(code[:rng.randrange(len(code))])  # cut anywhere: an error at the cut, or before it
            walked = set()
            for i, code in enumerate(buffers):
                with self.subTest(arch=arch, buffer=i):
                    c, py = outcome(walker.walk(code)), outcome(reference(code, decoder))
                    self.assertEqual(c, py)
                    walked |= {op[1] for op in c[0]}
            self.assertEqual(walked, forms, arch)

    def test_repeated_instructions_and_the_end(self):
        # The C walk keeps what each (form, bytes) it has tried decoded to within a call: repeats, also nearer the
        # end where fewer bytes follow, decode as the Python walk does.
        decoder, walker = table("agx3b")
        ops = [raw for _, raw in samples(decoder, random.Random(2))]
        short, long = min(ops, key=len), max(ops, key=len)
        for code in (short * 50, b"".join(ops[:40]) * 6, (short + long) * 9 + long[:3], long * 4 + short):
            self.assertEqual(outcome(walker.walk(code)), outcome(reference(code, decoder)))

    def test_fields_are_new_lists(self):
        decoder, walker = table("agx3b")
        code = min((raw for _, raw in samples(decoder, random.Random(3))), key=len) * 2
        first, second = list(walker.walk(bytearray(code)))
        first[4][0] ^= 1  # callers edit the fields they get (linkage.py)
        self.assertEqual(second[4], next(reference(code, decoder))[4])
        self.assertEqual(len(first[4]), agx3walk.NUM_FIELDS)
        self.assertEqual(list(walker.walk(b"")), [])

    def test_the_error_follows_the_instructions_before_it(self):
        decoder, walker = table("agx3b")
        code = min((raw for _, raw in samples(decoder, random.Random(4))), key=len)
        walk = walker.walk(code * 3 + code[:1])
        self.assertEqual([op[0] for op in (next(walk), next(walk), next(walk))], [0, len(code), 2 * len(code)])
        with self.assertRaisesRegex(ValueError, f"^unknown or ambiguous instruction at {3 * len(code):#x}$"):
            next(walk)

    def test_named_walk_is_the_walk_filtered(self):
        rng = random.Random(5)
        for arch in agx3walk.ARCHS:
            decoder, walker = table(arch)
            ops = samples(decoder, rng, (0, 0.15))
            names = sorted({decoder.T["forms"][form][0] for form, _ in ops})
            for i in range(60):
                code = b"".join(raw for _, raw in rng.choices(ops, k=rng.randrange(1, 40)))
                code = code[:rng.randrange(len(code) + 1)] if i % 2 else code
                wanted = tuple(rng.sample(names, rng.randrange(1, 6)))
                every, error = outcome(walker.walk(code))
                with self.subTest(arch=arch, buffer=i):
                    self.assertEqual(outcome(walker.walk(code, wanted)),
                                     ([op for op in every if op[2] in wanted], error))

    def test_scan(self):
        decoder, walker = table("agx3b")
        rng = random.Random(6)
        ops = samples(decoder, rng, (0, 0.15))
        whole = b"".join(raw for _, raw in rng.choices(ops, k=60))
        for code in (whole, whole + whole[:-1]):
            every, error = outcome(reference(code, decoder))
            found = walker.scan(code)
            self.assertEqual(list(found.pcs), [op[0] for op in every])
            self.assertEqual(list(found.forms), [op[1] for op in every])
            self.assertEqual(found.names(), [op[2] for op in every])
            self.assertEqual(list(found.sizes), [op[3] for op in every])
            self.assertEqual([found.fields(i) for i in range(len(every))], [op[4] for op in every])
            wanted = tuple({op[2] for op in every[::7]})
            self.assertEqual(found.select(wanted), [i for i, op in enumerate(every) if op[2] in wanted])
            if error:
                self.assertEqual(found.error, every[-1][0] + every[-1][3])
                with self.assertRaisesRegex(ValueError, f"^{error}$"):
                    found.check()
            else:
                self.assertIsNone(found.error)
                found.check()
            self.assertEqual(error is None, code is whole)

    def test_walks_kept(self):
        decoder, walker = table("agx3b")
        a, b, c = (raw * 3 for _, raw in samples(decoder, random.Random(7), (0,))[:3])
        first = walker.scan(a)
        self.assertIs(walker.scan(bytearray(a)), first)
        walker.scan(b)
        self.assertIs(walker.scan(a), first)
        walker.scan(b)
        walker.scan(c)  # a is the third most recent: no longer kept
        self.assertIsNot(walker.scan(a), first)
        # A kept walk still gives each caller new field lists.
        mine = next(walker.walk(a))
        mine[4][0] ^= 1
        self.assertEqual(next(walker.walk(a))[4], next(reference(a, decoder))[4])
        self.assertEqual(next(walker.walk(a, (mine[2],)))[4], next(reference(a, decoder))[4])

    def test_branches_is_the_walk_of_every_instruction(self):
        from relocate import TRANSFERS, branches
        rng = random.Random(8)
        decoder, walker = table("agx3b")
        ops = samples(decoder, rng, (0, 0.05, 0.15))
        transfers = [op for op in ops if decoder.T["forms"][op[0]][0] in TRANSFERS]
        plain = [op for op in ops if decoder.T["forms"][op[0]][0] not in TRANSFERS]
        self.assertTrue(transfers)
        seen = set()
        for i in range(120):
            picks = rng.choices(plain, k=rng.randrange(0, 30)) + rng.choices(transfers, k=rng.randrange(0, 4))
            rng.shuffle(picks)
            code = b"".join(raw for _, raw in picks)
            code = code[:rng.randrange(len(code) + 1)] if i % 3 == 0 else code
            for base, indirect in ((0, False), (0x40, True)):
                want = outcome_of(lambda: reference_branches(code, walker, base, indirect))
                with self.subTest(buffer=i, base=base):
                    self.assertEqual(outcome_of(lambda: branches(code, decoder, walker, base, indirect)), want)
                seen.add(want[1].split(" at ")[0] if want[1] else "ok")
        self.assertGreaterEqual(seen, {"ok", "unknown or ambiguous instruction"})

    def test_refusals(self):
        path = use_library()
        with tempfile.TemporaryDirectory() as tmp:
            with self.assertRaisesRegex(agx3walk.Unavailable, "libagx3walk.so not loaded"):
                agx3walk.library(MESA, Path(tmp) / "libagx3walk.so")
            # a library built from other Mesa descriptions
            other = Path(tmp) / "mesa"
            shutil.copytree(TABLES, agx3walk.tables(other))
            txt = agx3walk.tables(other) / "agx3b_tables.txt"
            txt.write_bytes(txt.read_bytes() + b"\n")
            with self.assertRaisesRegex(agx3walk.Unavailable, "built from other sources"):
                agx3walk.library(other, path)
        decoder, _ = table("agx3b")
        forms = list(decoder.T["forms"])
        forms[0], forms[1] = forms[1], forms[0]
        with self.assertRaisesRegex(agx3walk.Unavailable, "forms differ"):
            agx3walk.Walker(MESA, "agx3b", forms, path)
        with self.assertRaisesRegex(agx3walk.Unavailable, "no agx3z table"):
            agx3walk.Walker(MESA, "agx3z", forms, path)
        abi = agx3walk.ABI
        agx3walk.ABI = abi + 1
        try:
            with self.assertRaisesRegex(agx3walk.Unavailable, f"needs {abi + 1}"):
                agx3walk._library.__wrapped__(MESA, path)
        finally:
            agx3walk.ABI = abi


if __name__ == "__main__":
    unittest.main()
