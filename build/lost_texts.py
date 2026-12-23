#!/usr/bin/env python3
"""Finds the texts of a program's source that are missing in the finished program: code the compiler has left out.

    lost_texts.py PROGRAM PREPROCESSED...      (PREPROCESSED: the output of clang -E with the flags it is compiled with)

metalhostd read a member of a pipeline state that was nil where a check before had failed. A compiler may take such a read for
proof that the pointer is never nil. It did: three checks went, with their messages, and a function table that outlived its
pipeline state ended the Metal server of the whole phone. No warning says so, but the messages are not in the program. So the
build (mac-build-arm64-shims.sh) looks for them.

A text that is missing for a good reason goes into KNOWN, with the reason. Not looked at: texts of fewer than 8 bytes, which
compilers put into instructions; those of headers, as a program need not use all their functions; and those that never reach a
program (static asserts, attributes, asm). It finds no check that says nothing, and no read through NULL that takes no check away;
nor a check whose message is still in the program from a second place in the source, or as part of a longer text.
Tests: tests/metal/native/test_lost_texts.py."""
import re
import sys

KNOWN = {
    "x86Sim MTL4 ts\0\1": "vkmtl.m compares these 16 bytes in registers",
    "-+ #0123456789.*": "oslogdiag.m looks for one character among them, which is a mask of bits",
}
SHORT = 8
# what follows in brackets is for the compiler alone
COMPILER = {"_Static_assert", "static_assert", "__attribute__", "__asm__", "__asm", "asm", "_Pragma", "__pragma",
            "__builtin_nanf", "__builtin_nan"}
MARK = re.compile(r'# (\d+) "((?:[^"\\]|\\.)*)"([ \d]*)$')
TOKEN = re.compile(r'"(?:[^"\\\n]|\\.)*"|\'(?:[^\'\\\n]|\\.)*\'|\w+|\s+|.', re.S)
ESCAPE = re.compile(rb'\\(?:x([0-9a-fA-F]+)|([0-7]{1,3})|u([0-9a-fA-F]{4})|U([0-9a-fA-F]{8})|(.))', re.S)
PLAIN = {b"n": b"\n", b"t": b"\t", b"r": b"\r", b"a": b"\a", b"b": b"\b", b"f": b"\f", b"v": b"\v", b"e": b"\x1b"}


def unescaped(text):
    def one(m):
        if m[1] or m[2]:
            return bytes([int(m[1] or m[2], 16 if m[1] else 8) & 255])
        if m[3] or m[4]:
            return chr(int(m[3] or m[4], 16)).encode()
        return PLAIN.get(m[5], m[5])
    return ESCAPE.sub(one, text.encode())


def own_lines(preprocessed):
    """(file, line, text) of the lines that are no header's"""
    file, line, header = "?", 1, False
    for text in preprocessed.split("\n"):
        m = MARK.match(text)
        if m:
            file, line, header = m[2], int(m[1]), m[2].endswith(".h") or "3" in m[3].split()
            continue
        if not header and not text.lstrip().startswith("#"):
            yield file, line, text
        line += 1


def texts(preprocessed):
    """(file, line, the bytes) of each string; neighbours are one, as in C"""
    places, source, at = [], [], 0
    for file, line, text in own_lines(preprocessed):
        places.append((at, file, line))
        source.append(text)
        at += len(text) + 1
    out, joins, skip, depth, where = [], False, False, 0, 0
    for m in TOKEN.finditer("\n".join(source)):
        t = m[0]
        if t.isspace() or t == "@" and joins:
            continue
        if skip:  # the brackets after one of COMPILER; `asm volatile (` has a word between
            depth += {"(": 1, ")": -1}.get(t, 0)
            if depth == 0 and (t == ")" or not re.match(r"\w", t)):
                skip = False
            continue
        if t in COMPILER:
            skip, joins = True, False
        elif t[0] == '"':
            if joins:
                out[-1][2] += unescaped(t[1:-1])
            else:
                while where + 1 < len(places) and places[where + 1][0] <= m.start():
                    where += 1
                out.append([places[where][1], places[where][2], unescaped(t[1:-1])])
            joins = True
        else:
            joins = False
    return out


def lost(program, preprocessed):
    """(file, line, text) of what `program` (its bytes) does not have"""
    seen, out = set(), []
    for file, line, text in texts(preprocessed):
        text = text.rstrip(b"\n")  # printf("...\n") may become puts("...")
        if len(text) < SHORT or text in seen:
            continue
        seen.add(text)
        wide = text.decode("utf-8", "replace").encode("utf-16-le")  # how @"..." is kept where it is not ASCII
        # a text with a NUL in it is found whole or, cut there, as the C string it is used as
        if text not in program and wide not in program and text.split(b"\0")[0] not in program:
            out.append((file, line, text.decode("utf-8", "replace")))
    return out


def main(program, sources):
    with open(program, "rb") as f:
        data = f.read()
    bad = n = 0
    for source in sources:
        with open(source, encoding="utf-8", errors="replace") as f:
            preprocessed = f.read()
        n += len(texts(preprocessed))
        for file, line, text in lost(data, preprocessed):
            if text in KNOWN:
                continue
            bad += 1
            print(f"{file}:{line}: not in {program}: {text[:200]!r}", file=sys.stderr)
    if not n:
        print(f"lost_texts.py: no text in {' '.join(sources)}: nothing was checked", file=sys.stderr)
        return 1
    if bad:
        print(f"lost_texts.py: {bad} text(s) of the source are missing in {program}. The compiler left out the code that says "
              "them: look for a pointer that is read before, or although, a check found it NULL. If it is right that a text is "
              "missing, add it to KNOWN in build/lost_texts.py with the reason.", file=sys.stderr)
    return 1 if bad else 0


if __name__ == "__main__":
    if len(sys.argv) < 3:
        sys.exit(__doc__)
    sys.exit(main(sys.argv[1], sys.argv[2:]))
