"""Whether a function stores to device memory, told by its AIR.

A mesh program stores the records of its primitives by itself, an object program its payload (relocate.device_stores), and the
code shows that only where the address goes straight from the special registers to the store. In AIR the two kinds differ: a
function stores through a pointer to address space 1 or to a texture. It hands its primitives' records to air.set_* intrinsics,
and its payload has an address space of its own.

Only what is known to store nothing passes. A call of a function the module does not define, one of a dynamic library or of a
function table, may store."""
import re

from tile_air import split

DEVICE = "addrspace(1)"
DEFINED = re.compile(r'^define\b.*?@("[^"]+"|[\w.$]+)\(', re.M)
# What a call names: a function (@) or a pointer to one (%).
CALLEE = re.compile(r'([@%])("[^"]+"|[\w.$]+)\(')
VALUE = re.compile(r'[%@]("[^"]+"|[-\w.$]+)')
# Intrinsics that only read the memory or the texture they are given.
READERS = re.compile(r"air\.((sample|read|gather|get|is_null|calculate|sparse)_\w+|simdgroup_matrix_\w+_load)(\.|$)")
QUIET = ("llvm.mem", "llvm.lifetime.", "llvm.dbg.", "llvm.invariant.", "llvm.assume")
COPIES_TO_DEVICE = re.compile(r"llvm\.mem\w+(\.inline|\.element\.unordered\.atomic)?\.p1")


def calls_a_store(rest, own):
    """Whether a call, its text behind the word `call`, may store."""
    callee = CALLEE.search(rest)
    if callee is None or callee[1] == "%":
        return True
    name, given = callee[2].strip('"'), DEVICE in rest[callee.end():]
    if name in own:
        return False                    # the module has its code
    if name.startswith("llvm."):
        return bool(COPIES_TO_DEVICE.match(name)) or given and not name.startswith(QUIET)
    return not name.startswith("air.") or given and not READERS.match(name)


def stores(text):
    """Whether a function of the AIR module (its text) may store to device memory."""
    own = {name.strip('"') for name in DEFINED.findall(text)}
    for line in text.splitlines():
        line = line.strip()
        if line.startswith("%"):
            line = line.partition(" = ")[2]
        word, _, rest = line.partition(" ")
        if word == "store":
            # `store TYPE VALUE, POINTER_TYPE POINTER, align N`
            kind, _, name = split(rest)[1].rpartition(" ")
            if not VALUE.fullmatch(name) or kind.endswith((DEVICE, DEVICE + "*")):
                return True
        elif word in ("atomicrmw", "cmpxchg"):
            if DEVICE in rest:
                return True
        elif word in ("call", "tail", "musttail", "notail") and calls_a_store(rest.removeprefix("call "), own):
            return True
    return False
