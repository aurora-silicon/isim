"""Visible function table recipes (ftab.py) on synthetic inputs."""
import json
import os
from pathlib import Path
from struct import pack, unpack_from
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import batch
import compute
import dynamic
import ftab
import relocate
from agx3walk import Unavailable

MESA = Path(os.environ.get("ISIM_MESA", Path(__file__).resolve().parents[4] / "mesa"))
TABLES = MESA / "src/aurora/compiler/agx3_compose"
ARCHES = ("agx3b", "agx3c")
OWN = Path(__file__).resolve().parent / "airtext/apple_code.json"  # as test_tiles.py
needs_tables = unittest.skipUnless((TABLES / "agx3b_tables.txt").exists(), "needs the mesa tree (ISIM_MESA)")


def isa(test, arch):
    try:
        return relocate.isa(MESA, arch)
    except Unavailable as error:
        test.skipTest(str(error))


class EncodeTests(unittest.TestCase):
    def test_trailer(self):
        blob = ftab.encode([2, 9], [128, 192], [(40, False, 1, list(range(32))), (60, True, 0xFF, list(range(32, 64)))])
        self.assertEqual(blob[:4], b"ISF1")
        self.assertEqual(unpack_from("<BBH", blob, 4), (2, 2, 2))
        self.assertEqual(blob[8:10], bytes([2, 9]))
        self.assertEqual(unpack_from("<2I", blob, 10), (128, 192))
        self.assertEqual(unpack_from("<IBB", blob, 18), (40, 0, 1))
        self.assertEqual(blob[24:56], bytes(range(32)))
        self.assertEqual(unpack_from("<IBB", blob, 56), (60, 1, 0xFF))
        self.assertEqual(len(blob), 18 + 2 * 38)


class ContextTests(unittest.TestCase):
    # Context words (kind, source, byte offset); the directory (51) at 56.
    PLAN = [(5, 42, 8), (5, 51, 56), (5, 46, 24), (0, 0x83D00000, 88)]
    BUFFERS = {5: 64, 9: 72, 2: 80}  # Metal buffer index: its word's byte offset

    def context(self, tables, reads=frozenset(range(28, 32)), indexed=frozenset({32, 36}),
                main=frozenset(), start=0, plan=None, buffers=None):
        return ftab.context(plan or self.PLAN, buffers or self.BUFFERS, tables, start,
                            set(reads), set(indexed), set(main))

    def folded(self, **kwargs):
        args = dict(plan_context=self.PLAN, buffers={0: 144}, tables=[1], table_start=0,
                    reads=set(range(72, 76)), patches=[],
                    instructions_used=["end", "rld", "iadd", "stdev", "end", "iadd", "cndret"])
        return ftab.folded_context(**(args | kwargs))

    def test_single_inlined_target_keeps_its_table_and_handle(self):
        self.assertEqual(self.folded(), [(51, 56, 0), (46, 24, 0)])

    def test_folded_table_requires_no_live_calls_or_context(self):
        for changes in (dict(instructions_used=["cndcall"]), dict(patches=[1]), dict(tables=[1, 2]),
                        dict(buffers={1: 144}), dict(reads={12}), dict(reads={31}),
                        dict(table_start=100, reads={104}), dict(reads={44})):
            with self.subTest(changes=changes), self.assertRaises(ValueError):
                self.folded(**changes)

    def test_a_direct_call_needs_no_table(self):
        self.assertEqual(self.folded(instructions_used=["bl", "end"]), [(51, 56, 0), (46, 24, 0)])

    def test_called_tables(self):
        # A table without a word was folded. One table stays for the recipe when all were.
        self.assertEqual(ftab.called_tables([1, 3, 7], {0: 8, 3: 16, 7: 24}), [3, 7])
        self.assertEqual(ftab.called_tables([1, 3], {0: 8}), [1])
        self.assertEqual(ftab.called_tables([], {0: 8}), [])

    def test_folded_slots_must_belong_to_the_object(self):
        for plan in (self.PLAN[:-2], self.PLAN + [(5, 46, 32)], self.PLAN + [(5, 51, 56)],
                     [(5, 51, 48), (5, 46, 24)], [(5, 51, 56), (5, 46, 56)],
                     [(5, 51, 56), (5, 46, 144)], [(5, 51, 56), (5, 46, 26)]):
            with self.subTest(plan=plan), self.assertRaises(ValueError):
                self.folded(plan_context=plan)

    def test_directory_and_table_index_words(self):
        self.assertEqual(self.context([5, 9]), [(51, 56, 0), (46, 64, 0), (47, 72, 0)])

    def test_table_start_offsets_halves(self):
        self.assertEqual(self.context([5], reads=range(128, 132), indexed={132}, start=100),
                         [(51, 56, 0), (46, 64, 0)])

    def test_refuses_a_read_context_slot(self):
        with self.assertRaisesRegex(ValueError, "context slot 0x2a"):
            self.context([5], reads={4, 28})
        with self.assertRaisesRegex(ValueError, "context slot"):
            self.context([5], reads={28, 44})

    def test_refuses_a_directory_main_reads_or_indexes(self):
        with self.assertRaisesRegex(ValueError, "directory"):
            self.context([5], main={30})
        with self.assertRaisesRegex(ValueError, "directory"):
            self.context([5], indexed={28, 32})
        with self.assertRaisesRegex(ValueError, "directory"):
            self.context([5], reads=set())

    def test_refuses_a_table_word_used_as_an_address(self):
        with self.assertRaisesRegex(ValueError, "only an index"):
            self.context([5, 9], indexed={32})
        with self.assertRaisesRegex(ValueError, "only an index"):
            self.context([5], main={33})

    def test_refuses_more_tables_than_slots(self):
        with self.assertRaisesRegex(ValueError, "more visible function tables"):
            self.context([5, 9, 2, 3])

    def test_refuses_missing_directory_or_word(self):
        with self.assertRaisesRegex(ValueError, "missing function table directory"):
            self.context([5], plan=[(5, 42, 8)], reads=set())
        with self.assertRaisesRegex(ValueError, "index word"):
            self.context([7])


class TpsTests(unittest.TestCase):
    def test_inputs_compact_from_half_8(self):
        self.assertEqual(ftab.tps_inputs([83, 28, 76, 29]), {8: 28, 9: 29, 10: 76, 11: 83})


class RenderContextTests(unittest.TestCase):
    # The g15s fragment f: directory 57 at half 28, buffers 0 and 1 at 76/80.
    ENTRIES = [(5, 59, 0), (5, 47, 4), (5, 57, 28), (0, 0x84000000, 44), (5, 0, 76), (5, 1, 80)]

    def both(self, tables=(1,), reads=frozenset(range(28, 32)) | frozenset(range(76, 84)),
             indexed=frozenset({80}), main=frozenset(), entries=None):
        return ftab.render_context(entries or self.ENTRIES, 0, list(tables), set(reads),
                                   set(indexed), set(main))

    def bind(self, **kwargs):
        bindings, words = self.both(**kwargs)
        self.assertEqual(words, {})
        return bindings

    def test_context_51_is_not_a_fragment_info_heap(self):
        from recipes import uses_info_heap
        entries = self.ENTRIES + [(5, 51, 8)]
        pointers = [dict(slot=slot) for _, slot, _ in entries]
        linked = dict(bindings=self.bind(entries=entries))
        self.assertEqual(linked["bindings"][2], ftab.ZERO)
        self.assertFalse(uses_info_heap(pointers, linked))
        self.assertTrue(uses_info_heap(pointers, None))
        with self.assertRaisesRegex(ValueError, "context slot 0x33"):
            self.bind(entries=entries, reads={8, 28, 80})
        with self.assertRaisesRegex(ValueError, "linked fragment binding"):
            uses_info_heap(pointers, dict(bindings=[51]))

    def test_bindings(self):
        b = self.bind()
        self.assertEqual(len(b), 21)
        self.assertEqual(b[7], 1)       # directory: the table's buffer
        self.assertEqual(b[19], 0)      # buffer 0
        self.assertEqual(b[20], ftab.ZERO)  # the table's own word: index 0
        self.assertEqual(b[0], ftab.ZERO)

    def test_refusals(self):
        with self.assertRaisesRegex(ValueError, "without a visible function table"):
            self.bind(tables=())
        with self.assertRaisesRegex(ValueError, "only an index"):
            self.bind(indexed=set())
        with self.assertRaisesRegex(ValueError, "only an index"):
            self.both(tables=(0, 1))
        with self.assertRaisesRegex(ValueError, "directory"):
            self.bind(main={29})
        with self.assertRaisesRegex(ValueError, "context slot 0x3b"):
            self.bind(reads={0, 28, 80})
        with self.assertRaisesRegex(ValueError, "invalid pointer table entry"):
            self.bind(entries=self.ENTRIES + [(5, 2, 81)])
        with self.assertRaisesRegex(ValueError, "missing"):
            self.bind(entries=[e for e in self.ENTRIES if e[1] != 57])


    def test_the_depth_ranges(self):
        # A fragment that stores to a buffer does its own depth test, against the ranges of context slot 35.
        from recipes import uses_info_heap
        entries = self.ENTRIES + [(5, 35, 12)]
        base = set(range(28, 32)) | set(range(76, 84))
        bindings = self.bind(entries=entries, reads=base | {12, 13, 14, 15})
        self.assertEqual((bindings[3], bindings[7], bindings[19]), (dynamic.DEPTH_RANGE, 1, 0))
        self.assertFalse(uses_info_heap([], dict(bindings=bindings)))
        # Unread, the word stays empty: no driver has to know the code then.
        self.assertEqual(self.bind(entries=entries)[3], ftab.ZERO)
        with self.assertRaisesRegex(ValueError, "unexpected use of the viewport depth ranges"):
            self.bind(entries=entries, reads=base | {12}, indexed={80, 12})
        with self.assertRaisesRegex(ValueError, "without a visible function table"):
            self.bind(entries=entries, reads=base | {12}, tables=())

    def test_several_tables_name_their_own_buffers(self):
        bindings, words = self.both(tables=(0, 1), indexed={76, 80})
        self.assertEqual((bindings[7], bindings[19], bindings[20]), (ftab.ZERO, 0, 1))
        self.assertEqual(words, {28: False, 76: True, 80: True})

    def test_a_folded_table_needs_no_word(self):
        entries = [e for e in self.ENTRIES if e[1] != 1]
        # Nothing calls through a table: no word of the context is read, the buffers stay.
        bindings = self.bind(entries=entries, reads=set(range(76, 80)), indexed=set())
        self.assertEqual([i for i, b in enumerate(bindings) if b != ftab.ZERO], [19])
        with self.assertRaisesRegex(ValueError, "context slot 0x39"):
            self.bind(entries=entries, reads={28}, indexed=set())
        # One of two tables is left: it is the only one, so the directory word takes its buffer.
        bindings = self.bind(entries=self.ENTRIES, tables=(1, 2))
        self.assertEqual((bindings[7], bindings[19], bindings[20]), (1, 0, ftab.ZERO))


# Instructions of Apple's compiler: `ldimm r0, #0x400`, end, a function's return and a 2-byte nop, by table.
LDIMM, END, NOP = ftab.LDIMM, bytes.fromhex("0e000000"), b"\x06\x00"
RETURN = {"agx3b": bytes.fromhex("8f025400"), "agx3c": bytes.fromhex("270004002000a502")}
CHIP = {"agx3b": "g15s", "agx3c": "g17s"}


def block(*code):
    code = b"".join(code)
    return code + NOP * ((-len(code) % 64) // 2)


def ldimm(isa_, value):
    decoder, walker = isa_
    (_, form, _, size, fields), = relocate.instructions(LDIMM, decoder, walker)
    fields[14] = value
    code = bytes(decoder.C.compose(form, fields))
    assert len(code) == size
    return code


@needs_tables
class ImageTests(unittest.TestCase):
    """Images of small programs in both encodings: where functions and address patches end up."""

    def read(self, code, at, bits):
        return sum((code[at + b // 8] >> b % 8 & 1) << i for i, b in enumerate(bits))

    def test_addresses_in_the_constant_program_and_in_main(self):
        for arch in ARCHES:
            with self.subTest(arch=arch):
                both = isa(self, arch)
                low = lambda v: ldimm(both, v)  # noqa: E731
                text = block(low(0xc0), low(0), END) + block(low(0x80), END) + block(RETURN[arch]) + block(RETURN[arch])
                names = {0: "_agc.main.constant_program", 0x40: "_agc.main", 0x80: "_f", 0xc0: "_g"}
                relocs = [(0, 3), (8, 4), (0x40, 3)]
                code, entry, functions, patches = ftab.layout(CHIP[arch], text, names, relocs, MESA, ["f", "g"])
                self.assertEqual((entry, functions, len(code)), (0x40, [0x40, 0x80], len(text)))
                self.assertEqual([p[:3] for p in patches], [(0, 0, 0), (0, 2, 1), (8, 3, 0xff)])
                # Each low half holds its function's offset from main, wherever the patch lies.
                self.assertEqual(self.read(code, entry, patches[0][3]), 0x40)
                self.assertEqual(self.read(code, 0, patches[1][3]), 0x80)
                self.assertEqual(self.read(code, 8, patches[2][3]), 0)
                self.assertTrue(ftab.program_patches(patches))
                self.assertFalse(ftab.program_patches(patches[:1]))
                trailer = ftab.encode([1], functions, patches)
                self.assertEqual([trailer[17 + 38 * i + 4] for i in range(3)], [0, 2, 3])

    def test_fragment_functions_before_main_follow_it(self):
        for arch in ARCHES:
            with self.subTest(arch=arch):
                both = isa(self, arch)
                text = block(END) + block(RETURN[arch]) + block(ldimm(both, 0x40), END) + block(RETURN[arch])
                names = {0: "_agc.main.constant_program", 0x40: "_f", 0x80: "_agc.main", 0xc0: "_g"}
                image, functions, patches = ftab.render_layout(CHIP[arch], text, names, [(0x80, 3)], MESA, ["f", "g"])
                self.assertEqual(functions, [0xc0, 0x80])
                self.assertEqual(image[0x40:0x40 + 8], ldimm(both, 0xc0))
                self.assertEqual([p[:3] for p in patches], [(0x40, False, 0)])
                self.assertEqual(self.read(image, 0x40, patches[0][3]), 0xc0)
                # Nothing before main: Apple's image, unchanged.
                text = block(END) + block(ldimm(both, 0x80), END) + block(RETURN[arch])
                names = {0: "_agc.main.constant_program", 0x40: "_agc.main", 0x80: "_f"}
                self.assertEqual(ftab.render_layout(CHIP[arch], text, names, [(0x40, 3)], MESA, ["f"])[:2], (text, [0x80]))

    def test_address_carrier(self):
        for arch in ARCHES:
            with self.subTest(arch=arch):
                image = block(END) + END + RETURN[arch]
                carried, patches = ftab.address_carrier(image, [0x44, 0x80], *isa(self, arch))
                (at, high, index, bits), = patches
                self.assertEqual((at, high, index, len(carried)), (0x80, False, 0, 0x88))
                self.assertEqual(carried[:len(image)], image)
                self.assertEqual(self.read(carried, at, bits), 0x44)
                names = [n for _, _, n, _, _ in relocate.instructions(carried[len(image):], *isa(self, arch))]
                self.assertEqual(set(names), {"nop", "ldimm"})

    def test_stack_of_functions_called_through_a_table(self):
        both = isa(self, "agx3c")
        blobs = {"_f@md": {0: 12, 14: 16, 41: 16}, "_g@md": {0: 11, 14: 32, 41: 16}, "_h@md": {0: 10}}
        strings = b"\0" + b"".join(n.encode() + b"\0" for n in blobs)
        symbols = b"".join(pack("<IBBHQ", strings.index(n.encode()), 14, 2, 0, 0x1000 + i) for i, n in enumerate(blobs))
        obj = symbols + strings + bytes(range(len(blobs)))
        found = {("__GPU_METADATA", "__helpers"): (0x1000, len(blobs), len(symbols + strings), 0, 0, 2)}
        table = lambda data: SimpleNamespace(table=lambda _: list(blobs.values())[data[0]] if data else {0: 12})  # noqa: E731

        def stack(linked, text, names=None):
            with patch.object(ftab, "sections", return_value=(found, (0, len(blobs), len(symbols), len(strings)))), \
                    patch.object(ftab, "Table", table), patch.object(compute, "value", lambda t, i: t.get(i, 0)):
                return ftab.indirect_stack(obj, text, names or {0: "_agc.main", 0x40: "_f"}, linked, *both, b"")

        call = bytes.fromhex("0700040010008412")
        indirect, direct = block(call, END) + block(RETURN["agx3c"]), block(END) + block(RETURN["agx3c"])
        self.assertEqual(stack(["f", "g", "h"], indirect), 32)
        self.assertEqual(stack(["h"], indirect), 0)
        self.assertEqual(stack(["f", "g"], direct), 0)  # main's own metadata counts what it calls directly
        with self.assertRaisesRegex(ValueError, "beside linked functions with a stack"):
            stack(["f"], direct + block(call), {0: "_agc.main", 0x40: "_f", 0x80: "_g"})
        with self.assertRaisesRegex(ValueError, "without metadata"):
            stack(["f", "other"], indirect)
        for more in ({0: 13}, {0: 12, 38: 2}, {0: 12, 37: 2}):
            with self.subTest(more=more), patch.dict(blobs, {"_f@md": more}), \
                    self.assertRaisesRegex(ValueError, "needs more than its caller's launch"):
                stack(["f"], indirect)


@needs_tables
class OperandTests(unittest.TestCase):
    """What the encoding tables say of the audited instructions' operands."""

    # Wide fields no operand kind explains: branch distances, condition masks, memory and stack offsets, the 32-bit
    # immediate, tile slots and pixel classes.
    IMMEDIATES = {("b", 0), ("bl", 0), ("bn", 0), ("cndcf", 12), ("cndef", 12), ("cndend", 10), ("cndlt", 12),
                  ("cndst", 12), ("incStk", 24), ("incStk", 25), ("lddev", 76), ("ldimm", 14), ("lldcol", 14),
                  ("lldcol", 15), ("lstcol", 14), ("lstcol", 15), ("pixrel", 14), ("pixwait", 14), ("stdev", 74)}

    def test_every_wide_field_is_explained(self):
        known = set()
        for arch in ARCHES:
            with self.subTest(arch=arch):
                self.assertEqual(ftab.unconventional(MESA, arch, ftab.REGISTER_OPS), [])
                self.assertLessEqual(set(ftab.unconventional(MESA, arch, ftab.AUDITED)), self.IMMEDIATES)
            known |= {name for name, _ in ftab.form_alternatives(MESA, arch)}
        self.assertLessEqual(ftab.REGISTER_OPS, known)
        # The rule can fail: a message names registers and state the kinds say nothing of.
        for arch in ARCHES:
            self.assertEqual({name for name, _ in ftab.unconventional(MESA, arch, {"msg", "ldtg", "f32add"})}, {"msg", "ldtg"})

    def reads(self, arch, code, **kwargs):
        return ftab.uniform_reads(code, *isa(self, arch), ftab.uniform_fields(MESA, arch), **kwargs)

    def test_fseli16_reads_each_operand(self):
        # Test render/fragment_function_table: fseli16 r0h <- r0, u84, 0, 0
        code, both = bytes.fromhex("02010d54228003022081"), isa(self, "agx3c")
        self.assertEqual(self.reads("agx3c", code), {84})
        (_, form, name, _, fields), = relocate.instructions(code, *both)
        self.assertEqual(name, "fseli16")
        forms = {f: k for f, (n, _) in enumerate(ftab.form_alternatives(MESA, "agx3c"))
                 for k in [ftab.uniform_fields(MESA, "agx3c")[f]] if n == "fseli16"}
        # Two compared and two selected operands, and the destination.
        self.assertEqual(set().union(*forms.values()), {9, 23, 40, 57, 71})
        seen = set()
        for form, kinds in forms.items():
            for kind in kinds - {9}:
                trial = list(fields)
                trial[34] = trial[27] = trial[63] = 0  # the uniform, and what goes with r0 and the immediate 0
                trial[40] = 1
                trial[kind], trial[kind + 1], trial[kind - 6] = 3, 1, 300 + kind
                encoded = both[0].C.compose(form, trial)
                if encoded and [x[2:3] for x in relocate.instructions(bytes(encoded), *both)] == [("fseli16",)]:
                    self.assertEqual(self.reads("agx3c", bytes(encoded)), {300 + kind})
                    seen.add(kind)
        self.assertEqual(seen, {23, 40, 57, 71})

    def test_storage_reads(self):
        # rld r4 <- half 12 of the thread's storage: an input of a constant program, a function's own stack elsewhere.
        code = bytes.fromhex("248021184601a18a")
        self.assertEqual(self.reads("agx3c", code, tps={12: 76, 13: 77}), {76, 77})
        self.assertEqual(self.reads("agx3c", code), set())
        with self.assertRaisesRegex(ValueError, "beyond its inputs"):
            self.reads("agx3c", code, tps={12: 76})


@needs_tables
@unittest.skipUnless(OWN.is_file(), "no airtext/apple_code.json (Apple's compiler output, not published)")
class OwnDirectoryTests(unittest.TestCase):
    """The constant program of a fragment with two tables (buffers 0 and 2, words at halves 76 and 80; directory 28),
    as Apple's compiler wrote it, for each encoding: "own_directories": {"agx3b": hex, "agx3c": hex} in OWN."""

    LIVE = [28, 29, 30, 31, *range(76, 84)]
    WORDS = {28: False, 76: True, 80: True}
    PROGRAM = json.loads(OWN.read_text())["own_directories"] if OWN.is_file() else {}

    def rewrite(self, arch, program=None, words=None):
        return ftab.own_directories(program or bytes.fromhex(self.PROGRAM[arch]), *isa(self, arch),
                                    ftab.operand_fields(MESA, arch), ftab.tps_inputs(self.LIVE), words or self.WORDS)

    def test_the_words_become_addresses(self):
        for arch in ARCHES:
            with self.subTest(arch=arch):
                old = bytes.fromhex(self.PROGRAM[arch])
                changed = 0
                for a, b in zip(relocate.instructions(old, *isa(self, arch)),
                                relocate.instructions(self.rewrite(arch), *isa(self, arch))):
                    self.assertEqual(a[:4], b[:4])
                    if a[2] == "sll":  # by 0 instead of 3, and without the bits sllu carried
                        changed += 1
                        self.assertEqual((a[4][30], b[4][30], b[4][45], b[4][52]), (3, 0, 0, 1))
                        a[4][30] = a[4][45] = a[4][56] = 0
                        a[4][52] = 1
                    self.assertEqual(a[4], b[4])
                self.assertEqual(changed, 4)

    def test_refuses_any_other_use(self):
        for arch in ARCHES:
            old = bytes.fromhex(self.PROGRAM[arch])
            code = list(relocate.instructions(old, *isa(self, arch)))
            at = {name: [pc for pc, _, n, _, _ in code if n == name] for name in {n for _, _, n, _, _ in code}}
            copy, = {old[pc:pc + size] for pc, _, n, size, f in code if n == "copy" and f[16] == 4}
            add, load = at["iadd64" if arch == "agx3c" else "iadd"], at["lddev"]
            for what, start, end, new in (
                    ("a word copied out", add[0], add[0], copy),            # copy u84 <- r4, the first word shifted
                    ("an entry copied out", load[0], load[0], copy),        # and after the sum
                    ("no load of the second", load[1], at["copy"][0], b""),
                    ("no sum of the second", add[1], load[0], b"")):
                with self.subTest(arch=arch, what=what), self.assertRaisesRegex(ValueError, "function table"):
                    self.rewrite(arch, old[:start] + new + old[end:])
            with self.subTest(arch=arch, what="the other word is the directory"), self.assertRaisesRegex(ValueError, "function table"):
                self.rewrite(arch, words={28: True, 76: False, 80: True})


class ProgramPatchTests(unittest.TestCase):
    def test_a_driver_without_the_token_is_refused_by_name(self):
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            (root / "1").mkdir()
            stage = {"linked_functions": ["f"], "functions": {"program_patches": True}}
            (root / "report.json").write_text(json.dumps(
                {"chip": "g17s", "pipelines": [{"id": "1", "stages": {"compute": stage}}]}))
            for key in ("GPU_METADATA", "GPU_LD_MD", "linked", "isf"):
                (root / "1" / f"g17s.compute.{key}").write_bytes(b"")
            for accept in (None, (frozenset({"ISC1", "CF"}), frozenset())):
                with self.subTest(accept=accept), self.assertRaisesRegex(ValueError, r"constant program \(CP\)"):
                    compute.reply("g17s", root, "1", bytes(32), None, accept)
            with self.assertRaises(KeyError):  # past the check, at the next thing the record lacks
                compute.reply("g17s", root, "1", bytes(32), None, (frozenset({"ISC1", "CF", "CP"}), frozenset()))


class LayoutTests(unittest.TestCase):
    def test_placement(self):
        # constant program 0..64, callee 64..128, main 128..200, callee 200..256
        new = relocate.placement(256, 64, 128)
        self.assertEqual([new(128), new(200), new(64), new(100)], [0, 72, 128, 164])
        with self.assertRaises(ValueError):
            new(32)


class DescriptorTests(unittest.TestCase):
    HEAD = "compute 0 multiple false stage_input None\ncompute: k\n"

    def parse(self, text):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "1.txt"
            path.write_text(text)
            return batch.compute_descriptor(path, text.splitlines())

    def test_linked_functions(self):
        kind, pipeline = self.parse(self.HEAD + "linked: f0 f1\n")
        self.assertEqual(pipeline["linked_functions"], ["f0", "f1"])
        script = compute.script(pipeline)
        self.assertEqual(script["pipelines"]["compute_pipelines"][0]["linked_functions"], {"functions": ["f0", "f1"]})

    def test_private_functions(self):
        kind, pipeline = self.parse(self.HEAD + "linked: f0\nprivate: p0 p1\n")
        self.assertEqual(pipeline["private_functions"], ["p0", "p1"])
        entry = compute.script(pipeline)["pipelines"]["compute_pipelines"][0]
        self.assertEqual(entry["linked_functions"], {"functions": ["f0"], "private_functions": ["p0", "p1"]})
        kind, pipeline = self.parse(self.HEAD + "private: p0\n")
        self.assertNotIn("linked_functions", pipeline)

    def test_refusals(self):
        for line in ("linked:", "linked: f0 f0", "linked: 0f", "linked:  f0", "linked: " + " ".join(
                f"f{i}" for i in range(ftab.MAX_FUNCTIONS + 1)), "private: p0\nlinked: f0",
                "linked: f0\nprivate: f0", "linked: f0\nlinked: f1", "other: f0"):
            with self.subTest(line=line), self.assertRaisesRegex(ValueError, "unsupported"):
                self.parse(self.HEAD + line + "\n")

    def test_refuses_constants_with_linked_functions(self):
        with self.assertRaisesRegex(ValueError, "function constants with linked functions"):
            compute.script({"compute_function": "k", "linked_functions": ["f"], "constants": [{}]})


class LinkedFragmentSamplesNothingTests(unittest.TestCase):
    """A fragment with linked functions samples nothing. The worker refuses
    textures, samplers and image heap reads beside its functions, and every
    instruction outside ftab.AUDITED (the texture sample and image forms among
    them), by name. The driver's record FUNCTIONS relies on it: it binds no
    sampler, and carries Apple's default constant sampler unread."""

    TEXT = bytes(range(64))

    def render_linked(self, **changes):
        bindings = dict(main_offset_bytes=32, texture_read_mask="0x0", texture_write_mask="0x0",
                        sampler_mask="0x0", ranges=[])
        bindings.update(changes)
        with tempfile.TemporaryDirectory() as d:
            d = Path(d)
            (d / "pipeline.gpubin").write_bytes(b"")
            (d / "g15s.fragment.text").write_bytes(self.TEXT)
            with patch.object(ftab, "stage_object", return_value=object()), \
                    patch.object(ftab, "text_symbols", return_value=(self.TEXT, {}, [])), \
                    patch.object(ftab, "render_layout", side_effect=AssertionError("layout reached")):
                info = {"bindings": bindings, "constant_bytes": 32, "fragment_linked": ["f"]}
                batch.render_linked("g15s", d, info, None)

    def test_refuses_textures_and_samplers_beside_linked_functions(self):
        for change in (dict(texture_read_mask="0x1"), dict(texture_write_mask="0x2"), dict(sampler_mask="0x1"),
                       dict(ranges=[{"image_heap_index": 0}])):
            with self.subTest(change=change), \
                    self.assertRaisesRegex(ValueError, "textures or samplers beside linked functions"):
                self.render_linked(**change)
        with self.assertRaisesRegex(AssertionError, "layout reached"):
            self.render_linked()

    def test_refuses_sampling_instructions_in_function_table_code(self):
        for name in ("smp", "imgwblk", "imgwci"):
            self.assertNotIn(name, ftab.AUDITED)
            with self.subTest(name=name), patch.object(ftab, "instructions", return_value=[(0x40, 0, name, 8, ())]), \
                    self.assertRaisesRegex(ValueError, f"unaudited instruction {name} at 0x40"):
                ftab.uniform_reads(b"", None, None, ())


if __name__ == "__main__":
    unittest.main()
