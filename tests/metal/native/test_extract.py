"""CPU-only tests of extract.py on synthetic nested Mach-O objects, with no Apple binaries."""
from struct import pack
import unittest

from extract import CHIPS, CONSTANT_PROGRAMS, extract
import ftab

END = bytes.fromhex("0e000000")
NOP = bytes.fromhex("0600")


def segment(sections, segname=b""):
    """An LC_SEGMENT_64 command for (segment, section, address, contents, file offset) entries."""
    body = pack("<16sQQQQIIII", segname, 0, 0, 0, 0, 7, 7, len(sections), 0)
    for seg, sect, addr, data, pos in sections:
        body += pack("<16s16sQQIIIIIIII", sect, seg, addr, len(data), pos, 0, 0, 0, 0, 0, 0, 0)
    return pack("<II", 25, 8 + len(body)) + body


def macho(chip, filetype, sections, symbols=None):
    """A GPU Mach-O: `sections` are (segment, section, contents), laid out after the load commands;
    `symbols` (name, section index, address) go in a symbol table after them."""
    def commands(start):
        pos, placed = start, []
        for seg, sect, data in sections:
            placed.append((seg, sect, pos - start, data, pos))
            pos += len(data)
        cmds = segment(placed)
        if symbols is not None:
            strings = b"\0" + b"".join(name + b"\0" for name, _, _ in symbols)
            cmds += pack("<IIIIII", 2, 24, pos, len(symbols), pos + 16 * len(symbols), len(strings))
        return cmds, pos
    size = len(commands(0)[0])
    cmds, end = commands(32 + size)
    data = pack("<8I", 0xFEEDFACF, 0x1000013, CHIPS[chip], filetype, 1 + (symbols is not None), size, 0, 0) + cmds
    for _, _, contents in sections:
        data += contents
    assert len(data) == end
    if symbols is not None:
        strx = 1
        for name, sect, addr in symbols:
            data += pack("<IBBHQ", strx, 15, sect, 0, addr)
            strx += len(name) + 1
        data += b"\0" + b"".join(name + b"\0" for name, _, _ in symbols)
    return data


def stage(chip, text, symbols, name=b"__vertex"):
    """A pipeline gpubin whose `name` section holds one shader object with `text` and `symbols`."""
    inner = macho(chip, 1, [(b"__TEXT", b"__text", text)], [(s, 1, a) for s, a in symbols])
    return macho(chip, 13, [(b"__TEXT", name, inner)])


# A constant program with a branch over its body, padded to main at 64.
PROGRAM = bytes.fromhex("0f055421" "0f01540e0a0000000000" "0f0624010000") + END
PROGRAM += NOP * ((64 - len(PROGRAM)) // 2)
MAIN = bytes.fromhex("1c8a0827") + END


class ExtractTests(unittest.TestCase):
    def test_constant_program_names(self):
        # Apple appends .cfg to the constant program's name when it has control flow: the same program.
        for name in CONSTANT_PROGRAMS:
            with self.subTest(name=name):
                data = stage("g17p", PROGRAM + MAIN, [(b"_" + name, 0), (b"_agc.main", 64)])
                self.assertEqual(extract(data, "g17p", "vertex", constant_program=True), PROGRAM)
                self.assertEqual(extract(data, "g17p", "vertex"), MAIN)

    def test_fragment_and_compute(self):
        for section, what in ((b"__fragment", "fragment"), (b"__compute", "compute")):
            with self.subTest(stage=what):
                data = stage("g15s", PROGRAM + MAIN, [(b"_agc.main.constant_program.cfg", 0), (b"_agc.main", 64)],
                             section)
                self.assertEqual(extract(data, "g15s", what, constant_program=True), PROGRAM)

    def test_refusals(self):
        both = [(b"_agc.main.constant_program", 0), (b"_agc.main.constant_program.cfg", 0), (b"_agc.main", 64)]
        with self.assertRaisesRegex(ValueError, "ambiguous constant program"):
            extract(stage("g17p", PROGRAM + MAIN, both), "g17p", "vertex", constant_program=True)
        # Only Apple's two names: another suffix, or no leading underscore, is no constant program.
        for name in (b"_agc.main.constant_program.cfg2", b"_agc.main.thread_invariants",
                     b"agc.main.constant_program", b"_agc.main.constant_program.cf"):
            with self.subTest(name=name), self.assertRaisesRegex(ValueError, "missing constant program"):
                data = stage("g17p", PROGRAM + MAIN, [(name, 0), (b"_agc.main", 64)])
                extract(data, "g17p", "vertex", constant_program=True)

    def test_standalone_program_must_be_trivial(self):
        # A standalone stage keeps only the trivial preamble: a program with branches is refused.
        data = stage("g17p", PROGRAM + MAIN, [(b"_agc.main.constant_program.cfg", 0), (b"_agc.main", 64)])
        with self.assertRaisesRegex(ValueError, "unsupported constant program"):
            extract(data, "g17p", "vertex", standalone=True)
        trivial = END + NOP * 30
        data = stage("g17p", trivial + MAIN, [(b"_agc.main.constant_program.cfg", 0), (b"_agc.main", 64)])
        self.assertEqual(extract(data, "g17p", "vertex", standalone=True), MAIN)


class ProgramOffsetTests(unittest.TestCase):
    def test_either_name(self):
        self.assertIsNone(ftab.program_offset({"_agc.main": 64}))
        for name in CONSTANT_PROGRAMS:
            with self.subTest(name=name):
                self.assertEqual(ftab.program_offset({f"_{name.decode()}": 0, "_agc.main": 64}), 0)
        with self.assertRaisesRegex(ValueError, "ambiguous constant program"):
            ftab.program_offset({"_agc.main.constant_program": 0, "_agc.main.constant_program.cfg": 0})
        self.assertIsNone(ftab.program_offset({"_agc.main.constant_program.cfg2": 0}))


if __name__ == "__main__":
    unittest.main()
