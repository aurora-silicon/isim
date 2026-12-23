"""In-place rewrites of Apple AGX3 mesh programs (mesh.py, mesh_tess.md).

A mesh program that reads threadgroups_per_grid takes it from +0 of the object payload address
(special registers 62/63), after the mesh payload-entry barrier. Apple's driver runs a passthrough
object that writes that record. Borealis' mesh-only objects write no payload, so the importer
points the program at the draw's grid instead: each special-register read becomes a copy of the
same width from a uniform the driver fills with the grid's address (ISIM_LOAD_MESH_GRID), and the
payload-entry barrier, which nothing would release, becomes NOPs. Every rewrite keeps the
instruction's size, so no branch moves.
"""
from pathlib import Path

from extract import isa_of
from relocate import isa, instructions

NOP = b"\x06\x00"
SR_PAYLOAD = (62, 63)
# The mesh payload-entry barrier (agx3_pack.c, AGX3_BARRIER_SCOPE_MESH_PAYLOAD_ENTRY); AGX3C
# forms also carry the fixed pair 14=3 15=9.
ENTRY_BARRIER = {24: 1, 30: 3, 40: 1}
ENTRY_BARRIER_AGX3C = {14: 3, 15: 9, **ENTRY_BARRIER}
# copy dest, uniform (agx3_copy_core.c agx3_copy_encode_uniform_to_reg{16,32}): 9 destination
# kind (2 register), 10 destination width (1 half, 2 word), 23/24 source kind (3 uniform) and
# width, 2 destination half, 17 uniform half; AGX3C adds its 28=3 29=35 pair.
SR_SOURCE = 7


def _arch(chip):
    return isa_of(chip)


def _form(decoder, name, ep):
    for i, (n, e, _, _) in enumerate(decoder.T["forms"]):
        if n == name and e == ep:
            return i
    raise ValueError(f"no {name}.ep{ep} form")


def _nonzero(fields):
    return {i: v for i, v in enumerate(fields) if v}


def grid_patch(chip, text, entry, uniform_half, mesa):
    """``text`` with its payload-address reads taken from uniform halves ``uniform_half`` (low
    word) and ``uniform_half + 2`` (high word), and its mesh payload-entry barriers removed."""
    arch = _arch(chip)
    decoder, buckets = isa(Path(mesa), arch)
    if uniform_half % 4 or uniform_half + 4 > 512 or entry % 2:
        raise ValueError("invalid mesh grid uniform")
    barrier = ENTRY_BARRIER_AGX3C if arch == "agx3c" else ENTRY_BARRIER
    reads, barriers = {sr: [] for sr in SR_PAYLOAD}, []
    for pc, form, name, size, fields in instructions(text, decoder, buckets):
        if name == "rld" and fields[21] in SR_PAYLOAD:
            reads[fields[21]].append((pc, size, fields))
        elif name == "barrier" and _nonzero(fields) == barrier:
            barriers.append((pc, size))
        elif name == "barrier" and {k: v for k, v in _nonzero(fields).items() if k in (24, 30, 40)} \
                == ENTRY_BARRIER:
            raise ValueError("unexpected mesh payload-entry barrier form")
    if any(len(r) != 1 for r in reads.values()) or len(barriers) > 1:
        raise ValueError("mesh payload address read more than once")
    forms = [_form(decoder, "copy", ep) for ep in (0, 1)]
    out = bytearray(text)
    for sr, ((pc, size, fields),) in reads.items():
        if pc < entry or fields[23] != SR_SOURCE or fields[9] != 2 or fields[10] not in (1, 2) \
                or fields[24] != fields[10] or fields[2] >= 128:
            raise ValueError(f"unexpected special register {sr} read")
        f = [0] * len(fields)
        f[9], f[10], f[23], f[24] = 2, fields[10], 3, fields[10]
        # 11: the destination cache hint, kept as the read had it.
        f[2], f[11], f[17] = fields[2], fields[11], uniform_half + 2 * (sr - SR_PAYLOAD[0])
        if arch == "agx3c":
            f[28], f[29] = 3, 35
        for copy in forms:
            data = decoder.C.compose(copy, f)
            if data and len(data) <= size:
                break
        else:
            raise ValueError(f"cannot encode the special register {sr} copy in {size} bytes")
        check = decoder.decode(data, [copy])
        if not check or list(check[1]) != f:
            raise ValueError("uniform copy did not round-trip")
        out[pc:pc + size] = data + NOP * ((size - len(data)) // 2)
    for pc, size in barriers:
        out[pc:pc + size] = NOP * (size // 2)
    if not barriers:
        raise ValueError("mesh payload read without its payload-entry barrier")
    return bytes(out)
