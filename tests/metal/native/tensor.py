"""Tensor arguments of Apple-compiled kernels (Metal 4 MTLTensor).

Everything below is the measured behaviour of Apple-compiled kernels (our own
probes, compiled for g15s, g16g, g17p and g17s), not a description of Apple's
format.

A kernel's tensor argument at [[buffer(n)]] has an ordinary pointer-table
entry for slot n, but the kernel reads that 64-bit word as an index: the
tensor's 256-byte descriptor is at `table + 256 * index`, where `table` is
the pointer-table word of driver source 64 (compute.TENSORS). Element
accesses use only the descriptor's data address and byte strides.
get_extent and get_stride also read its extents, its rank byte and its
data-type code. The byte offsets are listed under DESCRIPTOR_BYTES. Dimension
0 is the innermost one (MTLTensorExtents order). Its stride is the element
size and is not stored.

get_stride(i) is the byte stride times 8, divided by the bit width that the
low 5 bits of the data-type code select from a table each such kernel carries
in its literal blob. The kernel reaches that table through a uniform range of
kind 9 (compute.LITERAL_ADDRESS): a 64-bit pointer to the literal blob plus
4 * the range's offset. CODES gives each element type a code of the right
width. A code's meaning beyond its width is unverified.

Binding (compute.py, Borealis hk_isim_compute_ranges.h): a tensor slot is
bound like a buffer, into a table of descriptors at a multiple of 256. Its
recipe buffer has ACCESS_TENSOR and ACCESS_BOUNDS, so the runtime pushes the
bind offset beside the address. The driver takes the table as the address
less the offset, and the index as the offset / 256. Every tensor slot of one
dispatch is therefore bound into the same buffer. libsimshim keeps one such
table per device, and each tensor's gpuResourceID is its entry index: the
value a kernel reads from an argument buffer.
"""
import re
from struct import pack, unpack_from

DESCRIPTOR_BYTES = 256
MAX_RANK = 16
# Descriptor fields (measured).
DATA, RANK, CODE = 0, 54, 56


def extent_at(i):
    """Byte offset of extent i (u32)."""
    return 16 + 4 * i if i < 4 else 64 + 4 * (i - 4)


def stride_at(i):
    """Byte offset of the low 32 bits of byte stride i >= 1 (u32)."""
    if not 1 <= i < MAX_RANK:
        raise ValueError("stride 0 is implicit")
    return 32 + 4 * (i - 1) if i <= 3 else 112 + 4 * (i - 4)


def stride_high_at(i):
    """Byte offset of bits 32..47 of byte stride i, 1 <= i <= 3 (u16). Only kernels
    with 64-bit indices read them. The place of the high bits for i >= 4 is
    unknown: such kernels are refused (admit)."""
    if not 1 <= i <= 3:
        raise ValueError("no measured high stride bits")
    return 48 + 2 * (i - 1)


# Element type (as the kernel's reflection names it): (data-type code, bytes,
# MTLTensorDataType). Each code has the bit width these kernels' literal
# table gives it (64, 32, 32, 16, 16, 8, 8, 6, 6, 4, 2, 2, 3, 3, 4, 4, 8, 8,
# 16, 16, 32, 32, 8, 8, 8 for codes 0..24). Sub-byte and 8-bit float types
# are not carried.
CODES = {
    "float": (1, 4, 3), "half": (3, 2, 16), "bfloat": (4, 2, 121),
    "char": (16, 1, 45), "uchar": (17, 1, 49), "short": (18, 2, 37), "ushort": (19, 2, 41),
    "int": (20, 4, 29), "uint": (21, 4, 33),
}
WIDTHS = (64, 32, 32, 16, 16, 8, 8, 6, 6, 4, 2, 2, 3, 3, 4, 4, 8, 8, 16, 16, 32, 32, 8, 8, 8)
# Index types (the extents' first argument). 32- and 16-bit indices behave
# alike. 64-bit ones also read the high stride bits (stride_high_at).
INDEX_TYPES = ("int", "uint", "short", "ushort", "long")

_NAME = re.compile(r"tensor<(\w+), (dextents|extents)<(\w+)((?:, \d+)*)>>")


def parse(name):
    """(element, index type, rank, static extents or None) of a reflection type name
    such as 'tensor<half, dextents<int, 2>>' or 'tensor<float, extents<int, 4, 4>>'."""
    m = _NAME.fullmatch(name)
    if not m:
        raise ValueError(f"unsupported tensor argument {name!r}")
    element, kind, index, rest = m.groups()
    values = [int(v) for v in rest.split(", ")[1:]] if rest else []
    if kind == "dextents":
        if len(values) != 1:
            raise ValueError(f"unsupported tensor argument {name!r}")
        return element, index, values[0], None
    return element, index, len(values), tuple(values)


def admit(name):
    """Parse a tensor argument and refuse, by name, what has not been measured."""
    element, index, rank, static = parse(name)
    if element not in CODES:
        raise ValueError(f"tensor element type {element} is not carried ({name})")
    if index not in INDEX_TYPES:
        raise ValueError(f"tensor index type {index} is not carried ({name})")
    if not 1 <= rank <= MAX_RANK or (static is not None and not all(static)):
        raise ValueError(f"unsupported tensor rank or extents ({name})")
    if index == "long" and rank > 4:
        raise ValueError(f"64-bit tensor index beyond rank 4 is not carried ({name})")
    return element, index, rank, static


def arguments(data):
    """{buffer slot: type name} of the tensor arguments in a compiled pipeline's
    reflection (AIRR, ftab._reflection). Their sub-table has the slot in
    field 1 and the type name in field 5 (measured)."""
    import ftab
    from bindings import Table
    try:
        blob = ftab._reflection(data)
    except ValueError as exc:
        if str(exc) != "missing reflection":
            raise
        # No reflection, no tensors: a kernel that reads the tensor table is refused.
        return {}
    found = {}
    for arg in Table(blob).tables(1):
        try:
            sub = arg.table(1)
            name = sub.blob(5)
        except (ValueError, IndexError):
            continue
        if not name.startswith(b"tensor<"):
            continue
        slot = sub.scalar(1)
        if slot >= 31 or slot in found:
            raise ValueError("invalid tensor argument slot")
        found[slot] = name.decode()
    return found


def packed_strides(dims):
    """Element strides of a packed tensor (dimension 0 innermost)."""
    strides, step = [], 1
    for d in dims:
        strides.append(step)
        step *= d
    return strides


def descriptor(address, dims, strides, element):
    """The 256 descriptor bytes of a tensor whose data starts at GPU address
    `address`, with extents `dims` and element strides `strides`."""
    code, size, _ = CODES[element]
    rank = len(dims)
    if not 1 <= rank <= MAX_RANK or len(strides) != rank or strides[0] != 1:
        raise ValueError("invalid tensor shape")
    if any(not 1 <= d < 1 << 31 for d in dims) or any(s < 1 for s in strides):
        raise ValueError("invalid tensor extents or strides")
    out = bytearray(DESCRIPTOR_BYTES)
    out[DATA:DATA + 8] = pack("<Q", address)
    for i, d in enumerate(dims):
        out[extent_at(i):extent_at(i) + 4] = pack("<I", d)
    for i in range(1, rank):
        stride = strides[i] * size
        if stride >= 1 << 32:
            raise ValueError("byte stride past 32 bits")
        out[stride_at(i):stride_at(i) + 4] = pack("<I", stride)
    out[RANK] = rank
    out[CODE:CODE + 8] = pack("<Q", code)
    return bytes(out)


def offset(index, strides, element):
    """CPU reference: the byte offset of element `index` (innermost first)."""
    size = CODES[element][1]
    return sum(i * s for i, s in zip(index, strides)) * size


def get_stride(raw, i):
    """CPU reference of what get_stride(i) answers for descriptor bytes `raw`:
    1 for dimension 0, else the byte stride in elements of its code's width."""
    if i == 0:
        return 1
    stride = unpack_from("<I", raw, stride_at(i))[0]
    return stride * 8 // WIDTHS[unpack_from("<Q", raw, CODE)[0] & 31]


def get_extent(raw, i):
    """CPU reference of get_extent(i) for descriptor bytes `raw`."""
    return unpack_from("<I", raw, extent_at(i))[0]
