#!/usr/bin/env python3
"""libagx3walk.so: relocate.instructions() in C, over Mesa's AGX3 decoder (agx3walk.c).

Walker.walk() is relocate.instructions(): every instruction with a new list of its fields, or only the instructions of
the names a caller reads (pixel_scan, the tile checks, sampling). Walker.scan() gives relocate.branches() a whole
buffer at once: every pc and name, and fields only for the branches. The last walks are kept (Walker.KEPT), since one
fragment body goes through several of these in turn.

Build it from a Mesa tree (the --mesa the generator uses: it needs only src/aurora/compiler/agx3_compose):

  python3 agx3walk.py MESA OUT [--cc CC]

compiles agx3walk.c, Mesa's agx3_compose.c and agx3_decode.c, and the agx3b and agx3c tables that Mesa's
gen_agx3_tables.py generates from MESA's descriptions, into the shared library OUT (CC: default cc; a cross compiler
such as aarch64-linux-gnu-gcc builds a payload's). The generator loads it as libagx3walk.so from the library path
(LD_LIBRARY_PATH, like libblake3). The library names the SHA-256 of what it was built from (sources()): a library
built from another agx3walk.c or other Mesa sources than --mesa's is refused, as is a missing one."""
import argparse
from array import array
import ctypes
from functools import lru_cache
from hashlib import sha256
from pathlib import Path
import shlex
import subprocess
import sys
import tempfile

HERE = Path(__file__).resolve().parent
LIBRARY = "libagx3walk.so"
ABI = 2
ARCHS = ("agx3b", "agx3c")
# The Mesa files a build reads, in src/aurora/compiler/agx3_compose.
MESA_SOURCES = ("agx3_compose.c", "agx3_compose.h", "agx3_decode.c", "agx3_decode.h", "agx3_mnemonics.h",
                "agx3_table.py", "gen_agx3_tables.py", "agx3b_tables.txt", "agx3c_tables.txt")
NUM_FIELDS = 160


class Unavailable(RuntimeError):
    """No libagx3walk.so that matches this generator and --mesa."""


def tables(mesa):
    return Path(mesa) / "src/aurora/compiler/agx3_compose"


def sources(mesa):
    """SHA-256 (hex) of agx3walk.c and MESA's files that a build reads: what a usable library was built from."""
    h = sha256(b"agx3walk\0")
    for path in [HERE / "agx3walk.c"] + [tables(mesa) / name for name in MESA_SOURCES]:
        data = path.read_bytes()
        h.update(f"{path.name}\0{len(data)}\0".encode() + data)
    return h.hexdigest()


def build(mesa, out, cc="cc"):
    d = tables(mesa)
    with tempfile.TemporaryDirectory(prefix="agx3walk-") as tmp:
        generated = []
        for arch in ARCHS:
            generated.append(f"{tmp}/{arch}_tables.c")
            subprocess.run([sys.executable, "-B", str(d / "gen_agx3_tables.py"), str(d / f"{arch}_tables.txt"),
                            "-o", generated[-1]], check=True)
        subprocess.run([*shlex.split(cc), "-std=gnu11", "-O2", "-fPIC", "-shared", "-fvisibility=hidden",
                        f'-DAGX3WALK_SOURCES="{sources(mesa)}"', "-I", str(d), str(HERE / "agx3walk.c"),
                        str(d / "agx3_compose.c"), str(d / "agx3_decode.c"), *generated, "-o", str(out)], check=True)


class _Walk(ctypes.Structure):
    _fields_ = [("n", ctypes.c_uint32), ("status", ctypes.c_int32), ("error_pc", ctypes.c_uint32),
                ("npairs", ctypes.c_uint32), ("pc", ctypes.POINTER(ctypes.c_uint32)),
                ("form", ctypes.POINTER(ctypes.c_uint16)), ("size", ctypes.POINTER(ctypes.c_uint8)),
                ("nfields", ctypes.POINTER(ctypes.c_uint8)), ("first", ctypes.POINTER(ctypes.c_uint32)),
                ("field", ctypes.POINTER(ctypes.c_uint8)), ("value", ctypes.POINTER(ctypes.c_uint64))]


def library(mesa, path=None):
    """The loaded library (PATH, default LIBRARY from the library path), checked against this generator's agx3walk.c
    and MESA. Raises Unavailable."""
    return _library(Path(mesa), str(path or LIBRARY))


@lru_cache(maxsize=None)
def _library(mesa, path):
    name = Path(path).name
    try:
        lib = ctypes.CDLL(path)
    except OSError as exc:
        raise Unavailable(f"{name} not loaded ({exc}): build it with tests/metal/native/agx3walk.py and put it "
                          f"on LD_LIBRARY_PATH") from None
    try:
        lib.agx3walk_abi.restype = ctypes.c_uint32
        lib.agx3walk_sources.restype = ctypes.c_char_p
        lib.agx3walk_open.restype = ctypes.c_void_p
        lib.agx3walk_open.argtypes = [ctypes.c_char_p]
        lib.agx3walk_num_forms.restype = ctypes.c_uint32
        lib.agx3walk_num_forms.argtypes = [ctypes.c_void_p]
        lib.agx3walk_form.restype = ctypes.c_char_p
        lib.agx3walk_form.argtypes = [ctypes.c_void_p, ctypes.c_uint32, ctypes.POINTER(ctypes.c_uint32),
                                      ctypes.POINTER(ctypes.c_uint32)]
        lib.agx3walk_run.restype = ctypes.POINTER(_Walk)
        lib.agx3walk_run.argtypes = [ctypes.c_void_p, ctypes.c_char_p, ctypes.c_size_t]
        lib.agx3walk_free.restype = None
        lib.agx3walk_free.argtypes = [ctypes.POINTER(_Walk)]
    except AttributeError as exc:
        raise Unavailable(f"{name} is not an agx3walk library: {exc}") from None
    if lib.agx3walk_abi() != ABI:
        raise Unavailable(f"{name} has interface {lib.agx3walk_abi()}, this generator needs {ABI}: rebuild it")
    try:
        want = sources(mesa)
    except OSError as exc:
        raise Unavailable(f"cannot read what {name} is built from: {exc}") from None
    have = lib.agx3walk_sources().decode()
    if have != want:
        raise Unavailable(f"{name} was built from other sources ({have[:16]}) than this generator's agx3walk.c "
                          f"and --mesa's agx3_compose ({want[:16]}): rebuild it with agx3walk.py")
    return lib


def _array(typecode, pointer, count):
    a = array(typecode)
    a.frombytes(ctypes.string_at(pointer, count * a.itemsize))
    return a


class Walk:
    """One code buffer through the C walk (Walker.scan): the pc, form and size of each instruction (arrays), and its
    fields on demand. error is the pc where not exactly one form reproduces the bytes (the walk stops there), else
    None."""

    def __init__(self, walker, code):
        self.walker = walker
        lib = walker.lib
        result = lib.agx3walk_run(walker.isa, code, len(code))
        if not result:
            raise MemoryError("agx3walk: out of memory")
        try:
            w = result.contents
            if w.status < 0:
                raise MemoryError("agx3walk: out of memory")
            n, pairs = w.n, w.npairs
            self.pcs, self.forms, self.sizes = _array("I", w.pc, n), _array("H", w.form, n), _array("B", w.size, n)
            self._counts, self._firsts = _array("B", w.nfields, n), _array("I", w.first, n)
            self._ids, self._values = _array("B", w.field, pairs), _array("Q", w.value, pairs)
            self.error = w.error_pc if w.status else None
        finally:
            lib.agx3walk_free(result)

    def names(self):
        """Every instruction's form name, a new list."""
        return list(map(self.walker.names.__getitem__, self.forms))

    def select(self, names):
        """The indices of the instructions whose form name is in NAMES, in order."""
        wanted = self.walker.named(names)
        return [i for i, form in enumerate(self.forms) if form in wanted]

    def fields(self, i):
        """Instruction i's fields: a new list of every field."""
        first = self._firsts[i]
        end = first + self._counts[i]
        fields = [0] * NUM_FIELDS
        for field, value in zip(self._ids[first:end], self._values[first:end]):
            fields[field] = value
        return fields

    def every(self):
        """(pc, form, name, size, fields) per instruction, fields a new list each, then check()."""
        names, zero = self.walker.names, [0] * NUM_FIELDS
        ids, values = self._ids.tolist(), self._values.tolist()
        for pc, form, size, count, first in zip(self.pcs, self.forms, self.sizes, self._counts, self._firsts):
            fields = zero[:]
            for j in range(first, first + count):
                fields[ids[j]] = values[j]
            yield pc, form, names[form], size, fields
        self.check()

    def check(self):
        """ValueError when the walk stopped before the end of the buffer."""
        if self.error is not None:
            raise ValueError(f"unknown or ambiguous instruction at {self.error:#x}")


class Walker:
    """relocate.instructions() for one table: Mesa's C decoder over a whole code buffer per call."""

    # Walks kept, most recent first: one fragment body goes through relocate.move()'s check, pixel_scan(), the tile
    # checks and sampling.masks() in turn, each a walk of the same bytes.
    KEPT = 2

    def __init__(self, mesa, arch, forms, path=None):
        self.lib = library(mesa, path)
        self.isa = self.lib.agx3walk_open(arch.encode())
        if not self.isa:
            raise Unavailable(f"{LIBRARY} has no {arch} table")
        # The C tables number the forms as agx3_table.py does (both in description order): the composer and the
        # callers take these numbers.
        ep, size = ctypes.c_uint32(), ctypes.c_uint32()
        mine = [(self.lib.agx3walk_form(self.isa, i, ep, size).decode(), ep.value, size.value)
                for i in range(self.lib.agx3walk_num_forms(self.isa))]
        if mine != [tuple(f[:3]) for f in forms]:
            raise Unavailable(f"{LIBRARY}'s {arch} forms differ from agx3_table.py's")
        self.names = [f[0] for f in forms]
        self._named = {}
        self._kept = []

    def named(self, names):
        """The forms whose name is in NAMES (a tuple or frozenset)."""
        forms = self._named.get(names)
        if forms is None:
            forms = self._named[names] = frozenset(i for i, name in enumerate(self.names) if name in names)
        return forms

    def scan(self, code):
        """The whole buffer CODE as one Walk, shared by the callers that walk the same bytes in turn (KEPT)."""
        data = bytes(code)
        for k, (kept, found) in enumerate(self._kept):
            if kept == data:
                if k:
                    self._kept.insert(0, self._kept.pop(k))
                return found
        found = Walk(self, data)
        self._kept.insert(0, (data, found))
        del self._kept[self.KEPT:]
        return found

    def walk(self, code, names=None):
        """(pc, form, name, size, fields) per instruction from the start of CODE, fields a new list of every field;
        ValueError at the first pc where not exactly one form reproduces the bytes. With NAMES, only the instructions
        whose form name is in NAMES come out (the error still follows them)."""
        found = self.scan(code)
        if names is None:
            yield from found.every()
            return
        pcs, forms, sizes, own = found.pcs, found.forms, found.sizes, self.names
        for i in found.select(names):
            form = forms[i]
            yield pcs[i], form, own[form], sizes[i], found.fields(i)
        found.check()


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("mesa", type=Path, help="Mesa tree with src/aurora/compiler/agx3_compose")
    parser.add_argument("out", type=Path)
    parser.add_argument("--cc", default="cc", help="C compiler (default cc)")
    args = parser.parse_args()
    build(args.mesa, args.out, args.cc)


if __name__ == "__main__":
    main()
