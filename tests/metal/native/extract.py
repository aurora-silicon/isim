#!/usr/bin/env python3
"""Extract a single applegpu-nt shader entry point or metadata from a nested Mach-O."""
import argparse
from pathlib import Path
from struct import error as StructError, unpack_from

METADATA = ("GPU_METADATA", "GPU_LD_MD", "GPU_ARCH_LD_MD", "GPU_METADATA_2")
# The targets of Apple's compiler (`applegpu_<name>`) for the GPUs Borealis runs on, with the Mach-O cpusubtype it writes:
# M3, M3 Pro and M3 Max, M4, A18 Pro (and M4 Pro and Max, as Borealis runs them), M5, M5 Pro and M5 Max. A Max has no
# target of its own, the compiler knows none: it uses the Pro's (gpuchip.name says so for a Mac).
CHIPS = {"g15g": 275, "g15s": 419, "g16g": 403, "g17p": 323, "g17g": 339, "g17s": 355}
# The targets of the AGX3C encoding. What a target of it needs here is the same for both: Apple's compiler writes the
# same code for g17g and g17s. No g15g or g17g code has run on an M3 or an M5 yet: compiled and imported on a PC only.
AGX3C = frozenset({"g17g", "g17s"})


def isa_of(chip):
    """The instruction encoding of a target, as Borealis' decoder tables name it."""
    return "agx3c" if chip in AGX3C else "agx3b"


# A stage's constant program, by the name its symbol (with a leading "_") and its GPU_METADATA field 26 entry
# carry. Apple's compiler names it "<function>.constant_program" and appends ".cfg" when the program has
# control flow of its own (an `if` on uniform values: cndst, bn, cndend). Either is the stage's one constant
# program at the start of its text, with the same metadata and the same launch: Apple's driver tells
# program symbols apart only by their "agc.main" prefix.
CONSTANT_PROGRAMS = (b"agc.main.constant_program", b"agc.main.constant_program.cfg")


def checked(data, offset, size):
    if offset + size > len(data):
        raise ValueError("truncated Mach-O")
    return data[offset:offset + size]


def section(data, subtype, kind, name, segment=b"__TEXT"):
    magic, cpu, chip, filetype, count, size, _, _ = unpack_from("<8I", data)
    if (magic, cpu, chip, filetype) != (0xFEEDFACF, 0x1000013, subtype, kind):
        raise ValueError("wrong GPU or Mach-O type")
    cmds = checked(data, 32, size)
    end = 32 + size
    offset = index = 0
    found = symbols = None
    for _ in range(count):
        op, length = unpack_from("<II", cmds, offset)
        cmd = checked(cmds, offset, length)
        if length < 8 or length % 8:
            raise ValueError("invalid load command")
        offset += length
        if op == 25:  # LC_SEGMENT_64
            for i in range(unpack_from("<I", cmd, 64)[0]):
                index += 1
                sect, seg, addr, n, pos = unpack_from("<16s16sQQI", cmd, 72 + 80 * i)
                end = max(end, pos + n)
                if (seg.rstrip(b"\0"), sect.rstrip(b"\0")) == (segment, name):
                    if found:
                        raise ValueError("duplicate shader section")
                    found = checked(data, pos, n), addr, index
        elif op == 2:  # LC_SYMTAB
            if symbols:
                raise ValueError("multiple symbol tables")
            pos, n, strings, length = unpack_from("<4I", cmd, 8)
            symbols = checked(data, pos, n * 16), checked(data, strings, length)
            end = max(end, pos + n * 16, strings + length)
    if end > len(data):
        raise ValueError("truncated Mach-O section")
    if offset != size or not found:
        raise ValueError(f"missing or invalid {name!r}")
    # A stage section can concatenate objects when a script has several pipelines.
    if kind == 1 and any(data[end:]):
        raise ValueError("expected one complete shader object")
    return (*found, symbols)


def check_preamble(chip, stage, prefix):
    # END then 16-bit NOPs up to the main entry. The textured quad can
    # additionally start with a scoreboard wait on COPY16 r0l, r0l.
    wait = {
        "vertex": ("03000700020000006000", "230007024220a002"),
        "fragment": ("03000700020000002000", "430007022220a002"),
    }
    end = bytes.fromhex("0e000000")
    nop = bytes.fromhex("0600")
    if prefix == end + nop * 30:
        return
    # AGX3C mesh textures use COPY16 r0l, r0l with both f41 and f42.
    # Same operands as the vertex and fragment copies above (f2=f16=0,
    # f9=f23=2, f10=f24=1). No uniform destination, memory operation or
    # producer precedes END. Require the entire padded prefix, never a
    # matching first instruction of a real constant program.
    if stage == "mesh":
        if chip in AGX3C and prefix == bytes.fromhex("430007024220a002") + end + nop * 26:
            return
        stage = "vertex"
    if stage in wait:
        copy = bytes.fromhex(wait[stage][chip in AGX3C])
        if prefix == copy + end + nop * ((60 - len(copy)) // 2):
            return
    raise ValueError(f"{stage} requires an unsupported constant program")


def extract(data, chip, stage="compute", metadata=None, *, standalone=False, constant_program=False):
    name = f"__{stage}".encode()
    inner, *_ = section(data, CHIPS[chip], 13, name)
    if metadata:
        return section(inner, CHIPS[chip], 1, name, f"__{metadata}".encode())[0]
    text, base, index, symbols = section(inner, CHIPS[chip], 1, b"__text")
    if not symbols:
        raise ValueError("missing shader symbol table")
    table, names = symbols
    start = None
    constant = None
    end = len(text)
    entries = []
    for off in range(0, len(table), 16):
        pos, _, sect, _, addr = unpack_from("<IBBHQ", table, off)
        if sect != index:
            continue
        if not base <= addr < base + len(text):
            raise ValueError("invalid text symbol")
        entries.append(addr - base)
        symbol = names[pos:names.index(b"\0", pos)]
        if symbol[:1] == b"_" and symbol[1:] in CONSTANT_PROGRAMS:
            if constant is not None:
                raise ValueError("ambiguous constant program")
            constant = addr - base
        elif symbol == b"_agc.main":
            if start is not None:
                raise ValueError("ambiguous shader entry")
            start = addr - base
    if start is None:
        raise ValueError("missing _agc.main")
    if standalone:
        if constant != 0 or len(entries) != 2:
            raise ValueError(f"unexpected {stage} entry points")
        check_preamble(chip, stage, text[:start])
    if constant_program:
        if constant is None:
            raise ValueError("missing constant program")
        start = constant
    return text[start:min((x for x in entries if x > start), default=end)]


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("chip", choices=CHIPS)
    parser.add_argument("input", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--stage", choices=("compute", "vertex", "fragment"), default="compute")
    part = parser.add_mutually_exclusive_group()
    part.add_argument("--metadata", choices=METADATA)
    part.add_argument("--constant-program", action="store_true")
    args = parser.parse_args()
    try:
        result = extract(args.input.read_bytes(), args.chip, args.stage, args.metadata, constant_program=args.constant_program)
    except (ValueError, StructError) as e:
        parser.error(str(e))
    args.output.write_bytes(result)
