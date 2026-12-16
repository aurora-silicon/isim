#!/usr/bin/env python3
"""Extract a single applegpu-nt compute entry point from a nested Mach-O."""
import argparse
from pathlib import Path
from struct import unpack_from

CHIPS = {"g15s": 419, "g16g": 403, "g17p": 323, "g17s": 355}


def checked(data, offset, size):
    if offset + size > len(data):
        raise ValueError("truncated Mach-O")
    return data[offset:offset + size]


def section(data, subtype, kind, name):
    magic, cpu, chip, filetype, count, size, _, _ = unpack_from("<8I", data)
    if (magic, cpu, chip, filetype) != (0xFEEDFACF, 0x1000013, subtype, kind):
        raise ValueError("wrong GPU or Mach-O type")
    cmds = checked(data, 32, size)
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
                if (seg.rstrip(b"\0"), sect.rstrip(b"\0")) == (b"__TEXT", name):
                    if found:
                        raise ValueError("multiple compute programs")
                    found = checked(data, pos, n), addr, index
        elif op == 2:  # LC_SYMTAB
            if symbols:
                raise ValueError("multiple symbol tables")
            pos, n, strings, length = unpack_from("<4I", cmd, 8)
            symbols = checked(data, pos, n * 16), checked(data, strings, length)
    if offset != size or not found:
        raise ValueError(f"missing or invalid {name!r}")
    return (*found, symbols)


def extract(data, chip):
    inner, *_ = section(data, CHIPS[chip], 13, b"__compute")
    text, base, index, symbols = section(inner, CHIPS[chip], 1, b"__text")
    if not symbols:
        raise ValueError("missing compute symbol table")
    table, names = symbols
    start = None
    end = len(text)
    entries = []
    for off in range(0, len(table), 16):
        pos, _, sect, _, addr = unpack_from("<IBBHQ", table, off)
        if sect != index:
            continue
        if not base <= addr < base + len(text):
            raise ValueError("invalid text symbol")
        entries.append(addr - base)
        if names[pos:names.index(b"\0", pos)] == b"_agc.main":
            if start is not None:
                raise ValueError("ambiguous compute entry")
            start = addr - base
    if start is None:
        raise ValueError("missing _agc.main")
    return text[start:min((x for x in entries if x > start), default=end)]


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("chip", choices=CHIPS)
    parser.add_argument("input", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    args.output.write_bytes(extract(args.input.read_bytes(), args.chip))
