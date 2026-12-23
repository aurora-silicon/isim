#!/usr/bin/env python3
"""Move outlined helpers after main for Borealis' single body upload.

retarget() points calls at code appended after main: the functions a kernel
imports from Metal dynamic libraries (dylib.py).

Usage: relocate.py g15s 12/g15s.fragment.text body.agx --mesa /path/to/mesa
Reads the adjacent GPU_METADATA and GPU_LD_MD for the entry and constant
program. The constant program stays separate.
"""
import argparse
from functools import lru_cache
from importlib.util import module_from_spec, spec_from_file_location
from pathlib import Path

from agx3walk import Walker
from bindings import PIXEL_CLASSES, decode, loader_mask
from extract import CHIPS, isa_of

# Every PC-relative control transfer these ISAs encode: a signed 48-bit byte
# offset in field 0 of a 10-byte form. CNDCALL takes its target from a
# register, so an image that uses it cannot be moved safely.
BRANCHES = ("b", "bn", "bl")
INDIRECT = ("cndcall",)
TRANSFERS = BRANCHES + INDIRECT


@lru_cache(maxsize=2)
def isa(mesa, arch):
    """Mesa's Python decoder and composer for ARCH (agx3_table.py), and the walker that decodes whole code buffers
    with Mesa's C decoder (agx3walk.py, libagx3walk.so)."""
    source = mesa / "src/aurora/compiler/agx3_compose"
    spec = spec_from_file_location("agx3_table", source / "agx3_table.py")
    module = module_from_spec(spec)
    spec.loader.exec_module(module)
    table = module.load(source / f"{arch}_tables.txt")
    return module.Decoder(table), Walker(mesa, arch, table["forms"])


def instructions(code, decoder, walker, names=None):
    """(pc, form, name, size, fields) for each instruction from the start of CODE, as isa()'s walker decodes them:
    the one form of the table that reproduces the bytes at pc, with a new list of all its fields. ValueError at the
    first pc where no form or more than one does, after the instructions before it. With NAMES (a tuple of form
    names), only the instructions it names come out: a caller that reads no other skips building their fields."""
    return walker.walk(code, names)


# Stores to device memory.
STORES = ("stdev", "atomicdev")
# The special registers (rld field 21, of kind 23 = 7) that hold the address of what the compiler stores by itself, 32 bits
# and 16: the records of a mesh threadgroup, and the payload and grid of an object threadgroup.
OWN = {"mesh": (64, 65), "object": (62, 63)}
# What may stand between them and the store: instructions that write one register and nothing else, each with the fields
# of its first half, its kind (2 = GPR, 5 = a staging register) and its size (1 << size bytes).
SCALAR = dict.fromkeys(("rld", "copy", "clr", "ldimm", "iadd", "isub", "imadd", "iadd32", "isub32", "imadd32", "sll", "srl",
                        "bit_and", "bit_andc", "bit_or", "bit_xor", "iself16", "iseli16", "iself32", "iseli32"),
                       (2, 9, 10)) | {"isel": (3, 10, 11)}


def device_stores(chip, name, code, mesa):
    """Whether stage NAME's code (constant program and linked functions included) stores to device memory.

    A pointer table entry is writable only where a function stores through that Metal slot. A store through an address
    the function reads from memory, such as a pointer in a `constant` argument buffer, shows in its code alone. A texture
    write needs no look at the code: Apple marks it, one through a handle in an argument buffer too (slot 48).

    A mesh function's record of a primitive and an object function's payload are not counted: those stores are the
    compiler's own, and their address comes from two special registers (OWN). It is known by nothing less: both words
    read into one GPR pair, and from there to the store only SCALAR instructions that leave the pair alone, with no
    branch and nothing that branches in. Any other store counts, and code with an instruction the tables do not name
    may store. So True is not certain for those two: the function's AIR tells (air_stores.stores)."""
    decoder, walker = isa(mesa, isa_of(chip))
    try:
        if name not in OWN:
            return any(True for _ in instructions(code, decoder, walker, STORES))
        targets = {move[4] for move in branches(code, decoder, walker, 0, True)[1]}
        words = [(2, size, register, 7) for size, register in zip((2, 1), OWN[name])]
        low = own = None  # the GPR halves that hold the low word of the address, and the whole of it
        for pc, _, op, _, f in instructions(code, decoder, walker):
            if pc in targets:
                low = own = None
            if op in STORES:
                # Its base operand (31): a GPR (38 = 2) of 64 bits (39 = 3).
                if op != "stdev" or own is None or (f[31], f[38], f[39]) != (own, 2, 3):
                    return True
            elif op == "rld" and (f[9], f[10], f[21], f[23]) == words[0]:
                low, own = f[2], None
            elif op == "rld" and (f[9], f[10], f[21], f[23]) == words[1] and low is not None and f[2] == low + 2:
                own = low
            elif low is not None:
                first, kind, size = (f[i] for i in SCALAR[op]) if op in SCALAR else (0, 0, 0)
                if kind != 5 and (kind != 2 or first < low + 3 and low < first + ((1 << size) // 2 or 1)):
                    low = own = None
        return False
    except ValueError:
        return True


def pixel_protocol(ops, release, held=0):
    """Borealis' loader (loader_mask of Apple's release) and the fragment own disjoint classes that
    together cover all.

    The loader releases loader_mask(release) up front. The fragment opens
    with the gate wait (0x200) and waits for each class it uses that the
    loader leaves. It may release a class once: early, also one it never
    waited for (Apple's read-only attachment releases its write class after
    the read), and finally (bit 9) only classes it waited for. The final
    release releases every class it still holds,
    so it may keep any of its classes to the end instead: Apple does so for
    the per-sample depth and coverage loop (class 1) and for a fragment made
    for two runs, whose coverage half branches past the colour waits to the
    final release (tiles.split_else). ``held`` is accepted for callers and no
    longer restricts the kept classes.

    A release of 0 (GPU_METADATA_2 root field 1 absent) leaves the gate and
    every class to the fragment, and Borealis' loader then releases none: its
    gate wait may take classes with it, class 0x100 among them, and it holds
    or releases every class 0-7 itself. RealityKit's PBR fragment opens with
    pixwait 0x3ff and ends with pixrel 0x3ff."""
    owned = not release
    release = 0 if owned else loader_mask(release)
    low = 0x1ff if owned else 0xff
    waits = released = 0
    gate = final = False
    for name, mask in ops:
        if final or not mask or mask & ~(0x3ff if owned else PIXEL_CLASSES):
            raise ValueError("invalid pixel protocol")
        if name == "pixwait":
            if not gate:
                if not mask & 0x200 or (mask != 0x200 and not owned):
                    raise ValueError("missing pixel gate")
                gate = True
                waits |= mask & 0x1ff
            elif mask & (0x200 | released | release):
                raise ValueError("unexpected pixel wait")
            else:
                waits |= mask
        elif name == "pixrel":
            final = bool(mask & 0x200)
            classes = mask & low
            if classes & (released | release) or (final and classes & ~waits):
                raise ValueError("unowned or duplicate pixel release")
            released |= classes
        else:
            raise ValueError("unknown pixel operation")
    kept = waits & ~released
    if (not gate or not final or kept & release
            or ((released | kept) & 0xff != 0xff if owned
                else (released | kept | release) != PIXEL_CLASSES)):
        raise ValueError("incomplete pixel release")


# depthf enables (agx3_zs_core.h): f25 depth, f26 stencil on both encodings.
DEPTHF_DEPTH, DEPTHF_STENCIL = 25, 26
# The instructions pixel_scan() reads.
PIXEL_SCAN = ("pixwait", "pixrel", "depthf", "movmsk", "lstcol") + BRANCHES


@lru_cache(maxsize=8)
def pixel_scan(chip, code, mesa):
    """Apple's pixel transactions and depth, stencil and coverage updates.

    Returns (ops, release_form, writes). ``writes`` names what the fragment
    updates: "depth" and "stencil" (DEPTHF enables), "coverage" (MOVMSK: a
    discard, [[sample_mask]] or alpha-to-coverage, which Apple spells alike),
    "sample_loop" when an update sits inside a backward branch (the
    per-sample loop of a sample-rate fragment) and "per_sample" when it has a
    sample loop or stores one tile offset more than once (unrolled samples)."""
    decoder, walker = isa(mesa, isa_of(chip))
    ops, updates, loops, stores = [], [], [], {}
    release_form = None
    writes = set()
    for pc, form, name, size, fields in instructions(code, decoder, walker, PIXEL_SCAN):
        if name in ("pixwait", "pixrel"):
            ops.append((name, fields[14]))
            if name == "pixrel":
                release_form = form
        elif name == "depthf":
            if not fields[DEPTHF_DEPTH] and not fields[DEPTHF_STENCIL]:
                raise ValueError(f"depth/stencil update without a target at {pc:#x}")
            writes.update(k for k, f in (("depth", DEPTHF_DEPTH), ("stencil", DEPTHF_STENCIL))
                          if fields[f])
            updates.append(pc)
        elif name == "movmsk":
            writes.add("coverage")
            updates.append(pc)
        elif name == "lstcol":
            stores[fields[57]] = stores.get(fields[57], 0) + 1
        elif name in BRANCHES and size == 10 and not fields[11]:
            target = pc + (fields[0] ^ (1 << 47)) - (1 << 47)
            if target < pc:
                loops.append((target, pc))
    if any(start <= at < end for at in updates for start, end in loops):
        writes.update(("sample_loop", "per_sample"))
    if any(n > 1 for n in stores.values()):
        writes.add("per_sample")
    return tuple(ops), release_form, frozenset(writes)


def pixel_loader(chip, code, layout, mesa):
    """Encode the complementary loader PIXREL with the fragment's ISA form."""
    arch = isa_of(chip)
    decoder, walker = isa(mesa, arch)
    ops, release_form, writes = pixel_scan(chip, bytes(code), mesa)
    if release_form is None:
        raise ValueError("missing fragment PIXREL")
    release = int(layout["pixel_release_mask"], 16)
    pixel_protocol(ops, release, 1 if "sample_loop" in writes else 0)
    if not release:
        # The loader releases nothing: no loader PIXREL (ISIM_RECIPE_OWNS_PIXEL).
        return b""
    release = loader_mask(release)
    # Borealis uses an unscheduled release with no scoreboard waits.
    data = (bytes.fromhex("070254") + release.to_bytes(2, "little") + b"\x00"
            if arch == "agx3b" else (7 | release << 3).to_bytes(2, "little") + bytes.fromhex("00040000"))
    result = decoder.decode(data, [release_form])
    if not result or result[1][14] != release or decoder.C.compose(release_form, result[1]) != data:
        raise ValueError("loader PIXREL did not round-trip")
    return data


def branches(code, decoder, walker, base, indirect=False):
    """Decode one block that starts at byte ``base`` of the image.

    indirect admits ``cndcall``: its target is a register, which moving code
    does not change. Whoever produces that value (a function table entry, a
    relocated ``ldimm``) must account for the move (ftab.py)."""
    found = walker.scan(code)
    pcs, names, transfers = found.pcs, found.names(), []
    # In pc order, then the walk's own error: as a walk of every instruction raises them.
    for i in found.select(TRANSFERS):
        pc, name = pcs[i], names[i]
        if name in INDIRECT and not indirect:
            raise ValueError(f"indirect call at {base + pc:#x}")
        if name in BRANCHES:
            fields = found.fields(i)
            if found.sizes[i] != 10 or fields[11]:
                raise ValueError(f"unexpected branch mode at {base + pc:#x}")
            target = base + pc + (fields[0] ^ (1 << 47)) - (1 << 47)
            transfers.append((pc, found.forms[i], name, fields, target))
    found.check()
    return {base + pc for pc in pcs}, transfers, names


def placement(size, program, entry):
    """Where move() puts byte ``offset`` of a __text of ``size`` bytes,
    counted from the first byte of the body it returns."""
    tail = size - entry
    padded = tail + (-tail % 64)

    def new(offset):
        if not program <= offset < size:
            raise ValueError("offset outside the shader body")
        return offset - entry if offset >= entry else padded + offset - program
    return new


def move(text, program, entry, decoder, walker, indirect=False):
    """Return main followed by the helpers that preceded it.

    Apple's linker places outlined functions anywhere in __text: between the
    constant program and main, after main, or both. Borealis runs the body from
    its first byte. Each block keeps its internal layout, so only calls that
    cross from one block into the other change. Plain branches must stay in
    their block; a branch elsewhere is refused rather than guessed.
    indirect admits indirect calls (see branches()).
    """
    if not program <= entry <= len(text) or program % 2 or entry % 2:
        raise ValueError("invalid shader image layout")
    head, tail = text[program:entry], text[entry:]
    tail_starts, tail_moves, tail_names = branches(tail, decoder, walker, entry, indirect)
    if "end" not in tail_names:
        raise ValueError("main has no terminator")
    if not head:
        if any(t not in tail_starts for *_, t in tail_moves):
            raise ValueError("branch target outside the shader body")
        return bytes(tail)
    head_starts, head_moves, head_names = branches(head, decoder, walker, program, indirect)
    padded = len(tail) + (-len(tail) % 64)
    new = placement(len(text), program, entry)

    body = bytearray(tail) + b"\x06\x00" * ((padded - len(tail)) // 2) + head
    expected, known = [], tail_starts | head_starts
    for base, moves, own in ((entry, tail_moves, tail_starts), (program, head_moves, head_starts)):
        for pc, form, name, fields, target in moves:
            if target not in known:
                raise ValueError(f"branch target outside the shader body at {base + pc:#x}")
            if name != "bl" and target not in own:
                raise ValueError(f"branch leaves its function block at {base + pc:#x}")
            at = new(base + pc)
            expected.append((at, name, new(target)))
            if target in own:
                continue
            fields = list(fields)
            fields[0] = (new(target) - at) & ((1 << 48) - 1)
            encoded = decoder.C.compose(form, fields)
            if not encoded or len(encoded) != 10:
                raise ValueError(f"cannot re-encode call at {base + pc:#x}")
            body[at:at + 10] = encoded
    # Decode the result again, including the alignment NOPs, and check every
    # transfer: position, kind and destination.
    starts, moves, _ = branches(body, decoder, walker, 0, indirect)
    if sorted((pc, name, target) for pc, _, name, _, target in moves) != sorted(expected) \
            or any(t not in starts for *_, t in moves):
        raise ValueError("relocated branches did not round-trip")
    return bytes(body)


def retarget(code, calls, decoder, walker, start=0):
    """Point the calls at given sites to new targets: link calls into code placed after main.

    ``calls`` is [(site, old, new)]: the byte offset in ``code`` of a 10-byte
    BL whose current target is ``old``, and its callee ``new`` (dylib.py:
    Apple's unresolved branch to a dynamic library symbol targets 0). Decode
    ``code`` from ``start`` (past the constant program), re-encode exactly
    those BLs, then decode again and check every transfer: the sites reach
    their callees, the other branches are unchanged and every new target is
    an instruction start. Anything else is refused.
    """
    sites = {site: (old, new) for site, old, new in calls}
    if len(sites) != len(calls) or any(site < start for site in sites):
        raise ValueError("invalid call sites")
    body = bytearray(code)
    _, before, _ = branches(code[start:], decoder, walker, start)
    done = {}
    for pc, form, name, fields, target in before:
        at = start + pc
        if at not in sites:
            continue
        old, new = sites[at]
        if name != "bl" or target != old:
            raise ValueError(f"unexpected call at {at:#x}")
        fields = list(fields)
        fields[0] = (new - at) & ((1 << 48) - 1)
        encoded = decoder.C.compose(form, fields)
        if not encoded or len(encoded) != 10:
            raise ValueError(f"cannot re-encode call at {at:#x}")
        body[at:at + 10] = encoded
        done[at] = new
    if set(done) != set(sites):
        raise ValueError("call site is not a branch instruction")
    starts, after, _ = branches(bytes(body[start:]), decoder, walker, start)
    expected = sorted((start + pc, name, done.get(start + pc, target))
                      for pc, _, name, _, target in before)
    if (sorted((start + pc, name, target) for pc, _, name, _, target in after) != expected
            or any(target not in starts for target in done.values())):
        raise ValueError("retargeted calls did not round-trip")
    return bytes(body)


def relocate(chip, path, mesa, stage="fragment", function=None, entry=None):
    """Relocate ``<chip>.<stage>.text`` using its own metadata.

    ``entry`` is main's offset when the caller has already read it, as batch.py
    does for compute stages whose call context bindings.decode() refuses.
    """
    if path.name != f"{chip}.{stage}.text":
        raise ValueError("expected the batch shader text for this chip")
    arch = isa_of(chip)
    text = path.read_bytes()
    metadata = path.with_suffix(".GPU_METADATA").read_bytes()
    linker = path.with_suffix(".GPU_LD_MD").read_bytes()
    if entry is None:
        entry = decode(metadata, linker, stage, function)["main_offset_bytes"]
    program = len(path.with_suffix(".pre").read_bytes())
    decoder, walker = isa(mesa, arch)
    return move(text, program, entry, decoder, walker)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("chip", choices=CHIPS)
    parser.add_argument("input", type=Path, help="<chip>.<stage>.text from batch.py")
    parser.add_argument("output", type=Path)
    parser.add_argument("--mesa", type=Path, required=True, help="Borealis Mesa source tree")
    args = parser.parse_args()
    try:
        stage = args.input.name.split(".")[1]
        result = relocate(args.chip, args.input, args.mesa, stage)
        with args.output.open("xb") as output:
            output.write(result)
    except (ImportError, OSError, ValueError) as e:
        parser.error(str(e))


if __name__ == "__main__":
    main()
