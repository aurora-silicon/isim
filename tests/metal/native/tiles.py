"""Relocate Apple fragment tile accesses to the Borealis attachment layout."""

from batch import channels as write_channels
from bindings import COLOUR_PARTITIONS, loader_mask
from extract import CHIPS, isa_of
from isr2_targets import VALUE, lanes_of, tile_format
from relocate import BRANCHES, instructions, isa


def _renderable(name):
    try:
        return tile_format(name)
    except ValueError:
        return None


# Apple's and Borealis' tile lane shape of each renderable colour format:
# log2(bytes per lane) and physical lane count (isr2_targets.tile_format).
# Packed 32-bit formats are one lane, including when all channels are written.
FORMATS = {name: shape for name in VALUE if (shape := _renderable(name))}


def offsets(formats, order):
    result = [0] * len(formats)
    end = 0
    for i in order:
        width, count = formats[i]
        align = 1 << width
        result[i] = (end + align - 1) & -align
        end = result[i] + count * align
    return result


def write_lanes(target):
    """Tile lanes the write mask of a target covers."""
    return lanes_of(target["pixel_format"], write_channels(target))


def tile_accesses(chip, code, mesa):
    """Yield (pc, form, name, size, fields) of every LLDCOL and LSTCOL."""
    decoder, walker = isa(mesa, isa_of(chip))
    yield from instructions(code, decoder, walker, TILE_OPS)


def static_offset(fields, samples):
    """Whether field 57 is an access's whole offset in the sample.

    applegpu-nt 27.3 on g15s and g17s: an access with a register in its offset has field 65 = 2, field 69 = 1 and a
    value in field 58; every other one has 1, 0 and 0. Field 43 is the constant mask of the samples or colours it covers
    (img.write(o, at, 0xf) has 15, none named 1), and 0 where a register picks them. With one sample there is none to
    pick, and a mask with that sample covers it, whatever else it names."""
    return (fields[65], fields[58], fields[69]) == (1, 0, 0) and (fields[43] & 1 == 1 or samples > 1)


# An explicit imageblock's data (imageblock_layout_explicit, [[imageblock_data]]) lives in private integer
# attachments behind the pass's colours, one for each 16 bytes of the struct, the last one cut to 4, 8 or 16. Apple's
# code reaches the struct at block_start(), each member at its C offset (applegpu-nt 27.3 on g17s: half4, mixed members,
# arrays, packed pixel types, two raster order groups), so none crosses two of them.
MAX_BLOCK = 64
BLOCK_FORMATS = {4: "R32Uint", 8: "RG32Uint", 16: "RGBA32Uint"}


def block_slots(size):
    """Bytes of each private attachment of a `size`-byte explicit imageblock."""
    tail = size % 16
    return [16] * (size // 16) + ([4 if tail <= 4 else 8 if tail <= 8 else 16] if tail else [])


def block_bytes(size):
    """What those attachments hold: record IMAGEBLOCK's byte."""
    return sum(block_slots(size))


def block_start(targets, align):
    """Where Apple's code has a struct of alignment `align` in the sample: behind the colours of `targets`, whatever
    they are, at the next multiple of 8 or of its own larger alignment (applegpu-nt 27.3, test_tiles.py STRUCT_AT)."""
    from isr2_targets import apple_tile_offsets, tile_bytes
    end = max((at + tile_bytes(t["pixel_format"]) for t, at in zip(targets, apple_tile_offsets(targets))
               if t["pixel_format"] != "Invalid"), default=0)
    align = max(8, align)
    return -(-end // align) * align


def check_imageblock(text, tile):
    """(bytes, alignment) of the one explicit imageblock struct a function's AIR names."""
    import re
    kind = r'!"air\.imageblock", !"explicit"' if tile else r'!"air\.imageblock_data"'
    declared = [line for line in text.splitlines() if '!"air.imageblock_data_size"' in line]
    found = [re.search(kind + r', !"air\.imageblock_data_size", i32 (\d+), !"air\.struct_type_info", !\d+, '
                       r'!"air\.arg_type_align_size", i32 (\d+),', line) for line in declared]
    if not declared or not all(found) or len({m.groups() for m in found}) != 1 or len(found) > (1 if tile else 2):
        raise ValueError("unsupported explicit imageblock declarations")
    size, align = map(int, found[0].groups())
    if not 0 < size <= MAX_BLOCK:
        raise ValueError(f"explicit imageblock of {size} bytes a pixel: at most {MAX_BLOCK}")
    if align not in (1, 2, 4, 8, 16):
        raise ValueError(f"explicit imageblock with {align}-byte aligned members")
    return size, align


def beside_one_colour(pipeline):
    """Whether a pipeline with an explicit imageblock is one that form IB takes: one BGRA8 target, written whole."""
    targets = pipeline["color_attachments"]
    return (len(targets) == 1 and targets[0]["pixel_format"] == "BGRA8Unorm" and not targets[0].get("blending_enabled")
            and write_channels(targets[0]) == 15 and not pipeline.get("depth_attachment_pixel_format")
            and not pipeline.get("stencil_attachment_pixel_format"))


def imageblock_struct(directory, chip, pipeline, tile, accept):
    """(bytes, its first byte in Apple's sample) of the explicit imageblock of the selected function, from its AIR
    (the compiler input is left untouched), or (0, 0) without one."""
    from batch import tool
    from meshcull import triple
    from dynamic import IMAGEBLOCK, tile_strip
    path = directory / ("tile.air" if tile else "fragment.air")
    if not path.is_file():
        # Only stages with dynamic libraries have no AIR of their own here (batch.compile_one).
        if (tile or "fragment_function" in pipeline) and not (directory / "dylib0.metallib").is_file():
            raise ValueError(f"no {path.name} to look for an explicit imageblock in")
        return 0, 0
    if b"air.imageblock_data_size" not in path.read_bytes():
        return 0, 0
    targets = pipeline["color_attachments"]
    if not (chip == "g15s" or tile_strip(chip, accept)) or IMAGEBLOCK not in accept[1]:
        raise ValueError("explicit imageblock requires G15S or a driver with TQ3, and ISR2 record 15")
    if pipeline["raster_sample_count"] != 1:
        raise ValueError(f"explicit imageblock with rasterSampleCount {pipeline['raster_sample_count']}")
    if all(t["pixel_format"] == "Invalid" for t in targets):
        raise ValueError("explicit imageblock without a colour attachment")
    tool(directory, "metal", "-target", triple(path.read_bytes()), "-Xclang", "-disable-llvm-passes",
         "-x", "ir", "-S", "-emit-llvm", path.name, "-o", "imageblock.ll")
    size, align = check_imageblock((directory / "imageblock.ll").read_text(), tile)
    if block_bytes(size) != 4 and "IB" not in accept[0]:
        raise ValueError(f"explicit imageblock of {size} bytes: this driver takes one uint")
    if (not beside_one_colour(pipeline) or align > 8) and "IBC" not in accept[0]:
        raise ValueError("explicit imageblock beside other than one opaque BGRA8 target, or with 16-byte aligned members: "
                         "this driver takes none (IBC)")
    check_room(len(targets), size)
    return size, block_start(targets, align)


def check_room(colours, size):
    if colours + len(block_slots(size)) > 8:
        raise ValueError(f"{colours} colours and an explicit imageblock of {block_bytes(size)} bytes a pixel, more than "
                         "the hardware's 8 attachments hold")


def tile_stores(chip, code, pipeline, mesa, source=None):
    """Per colour slot, the lanes Apple's fragment stores.

    Every access must hit a present target at its offset with the target's
    lane width and lanes inside its format; stores must stay inside the write
    mask. A no-op blend stores nothing although its mask is set.

    The private attachments of an explicit imageblock (pipeline "explicit_block", imageblock_struct()'s pair) follow the
    colours: an access may lie anywhere inside one, in lanes of any width."""
    targets = pipeline["color_attachments"]
    if chip not in CHIPS:
        raise ValueError("unsupported AGX target")
    if mesa is None:
        raise ValueError("native tile checks require --mesa")
    # tile_format() refuses an unsupported format with the precise reason.
    formats = [None if t["pixel_format"] == "Invalid" else tile_format(t["pixel_format"])
               for t in targets]
    if source is None:
        present = [i for i, f in enumerate(formats) if f]
        source = offsets([formats[i] for i in present], range(len(present)))
        source = dict(zip(present, source))
    block, at = pipeline.get("explicit_block", (0, 0))
    slots = block_slots(block)
    private = {}
    if slots:
        if any(start + (formats[rt][1] << formats[rt][0]) > at for rt, start in source.items()):
            raise ValueError("explicit imageblock overlaps colour slots")
        for i, size in enumerate(slots):
            private[len(targets) + i] = (at, size)
            at += size
    samples = pipeline.get("raster_sample_count", 1)
    stored = [0] * (len(targets) + len(slots))
    touched = False
    for pc, _, name, _, fields in tile_accesses(chip, code, mesa):
        if not static_offset(fields, samples):
            # A register is part of the offset: nothing shows which slot it reaches.
            raise ValueError(f"{name} at an indexed tile offset at {pc:#x}")
        offset, width, lanes = fields[57], fields[10], fields[26]
        inside = [i for i, (at, size) in private.items() if at <= offset < at + size]
        if inside:
            at, size = private[inside[0]]
            if width > 2 or not 0 < lanes < 16 or offset - at + (lanes.bit_length() << width) > size:
                raise ValueError(f"invalid {name} imageblock access at {pc:#x}")
            touched = True
            if name == "lstcol":
                stored[inside[0]] = 1
            continue
        rt = [i for i, at in source.items() if at == offset]
        if len(rt) != 1:
            # No physical storage was allocated at this offset.
            raise ValueError(f"unsupported {name} tile offset {offset} (imageblock data) at {pc:#x}")
        rt = rt[0]
        if width != formats[rt][0] or not 0 < lanes < 1 << formats[rt][1]:
            raise ValueError(f"invalid {name} tile format at {pc:#x}")
        if name == "lstcol":
            if lanes & ~write_lanes(targets[rt]):
                raise ValueError(f"lstcol outside the write mask at {pc:#x}")
            stored[rt] |= lanes
    if slots and not touched:
        raise ValueError("explicit imageblock has no accesses")
    return stored


def relocate_tiles(chip, code, pipeline, mesa):
    """Re-encode LLDCOL and LSTCOL byte offsets in a verified fragment body.

    Returns the body and tile_stores() (None for one target without --mesa)."""
    targets = pipeline["color_attachments"]
    if chip not in CHIPS:
        raise ValueError("unsupported AGX target")
    # One target keeps its offsets; with none the body has no tile access.
    if len(targets) <= 1:
        return code, None if mesa is None else tile_stores(chip, code, pipeline, mesa)
    if mesa is None:
        raise ValueError("native MRT relocation requires --mesa")
    if len(targets) > 2 or any(t["pixel_format"] not in FORMATS for t in targets):
        raise ValueError("unsupported native MRT layout")

    # Apple lays out these targets in attachment order. Borealis stably
    # sorts by descending alignment. Masked attachments still occupy space.
    formats = [FORMATS[t["pixel_format"]] for t in targets]
    indices = range(len(targets))
    source = offsets(formats, indices)
    dest = offsets(formats, sorted(indices, key=lambda i: -formats[i][0]))
    if source != dest and pipeline["raster_sample_count"] != 1:
        raise ValueError("unsupported multisample MRT relocation")
    # Stores stay inside the write masks (tile_stores); a fragment may store a
    # subset: an attachment it only reads ([[color(n)]]), or a no-op blend.
    stored = tile_stores(chip, code, pipeline, mesa, dict(enumerate(source)))

    decoder, _ = isa(mesa, isa_of(chip))
    output = bytearray(code)
    for pc, form, name, size, fields in tile_accesses(chip, code, mesa):
        rt = source.index(fields[57])
        if source[rt] == dest[rt]:
            continue
        fields[57] = dest[rt]
        encoded = decoder.C.compose(form, fields)
        if (not encoded or len(encoded) != size or
                decoder.decode(encoded, [form]) != (form, fields)):
            raise ValueError(f"cannot relocate {name} at {pc:#x}")
        output[pc:pc + size] = encoded
    return bytes(output), stored


# Apple orders [[color(n)]] reads and writes, and raster order group n, with
# pixel class pair n (12 << 2n): the high class before a read, the low one
# before a write. Suite3d rows show which of those waits Borealis' launch
# honours on g15s, g16g, g17p and g17s:
#  - tile-3 and tile-4: an MRT fragment whose first colour PIXWAIT after the
#    0x200 gate is on pair 1 (as Apple wrote it) or pair 2 (renamed) reads
#    attachment 1 before earlier fragments wrote it. modern_fbfetch_mrt_cross_only
#    gets the same 428/1024 wrong pixels either way, which is what no wait at
#    all gives, not a race. Single-target raster order group 1 (pair 1) fails
#    alike and is exact on pair 0;
#  - int-2: the same MRT programs with their first colour wait widened to
#    every colour class, pair 0 included, are exact (cross_only, mrt_half,
#    mrt_rmw1, mrt_unorm, readonly_mrt, blend_other, memoryless_fetch_mrt).
# A pair-0 wait orders, a wait on pair 1 or on pair 2's read class need not.
# Every Apple MRT fragment releases pair 0 last, in its final PIXREL, so a
# wait on pair 0 orders it after the whole of an earlier fragment. The
# rewrites keep Apple's code otherwise intact:
#  - one or two owned pairs (the loader releases the rest): the pairs are
#    renamed onto pair 0, then pair 2, in every PIXWAIT/PIXREL and in the
#    release mask Borealis derives the loader from, and the first colour
#    PIXWAIT also waits for every colour class the fragment waits for later.
#    Earlier fragments release those classes without waiting on this one, so
#    waiting early only orders more. When Apple releases pair 0 early and
#    holds pair 2 to the end (mrt_sparse_2_6), the two pairs swap first;
#  - all three pairs (three or more targets: deferred renderers' G-buffers,
#    MRT blending): every colour PIXWAIT waits for both pair-0 classes in
#    place of its own; the PIXRELs and the release mask stay Apple's. When a
#    pair-0 class is released only by the final PIXREL and no tile access
#    follows it, the fragment holds pair 0 from its first colour access to its
#    end and overlapping fragments run their colour accesses in primitive
#    order. A read-only attachment 0 releases its write class early and holds
#    its read class (Apple's backdrop-filter shape); both pair-0 classes must
#    be released explicitly, so no later wait relies on an implicit release.
#    Borealis' own compiler
#    orders four to eight targets the same way, holding class 12 across
#    partitions 2 and 1 (agx3_pack_binary.c, G17P colour-tile partition
#    protocol). Pairs 1 and 2 are then only released, as Apple releases a
#    read-only attachment's write class without a wait.
#
# A fragment made for two runs (split_else) is not ordered by its releases: Apple's hardware runs its coverage half,
# then its shading half, and frees what each waited for, so one plain final PIXREL ends both. Borealis runs the halves
# as one program and adds the colour classes its waits name to that release (hk_isim_halves.h). With all three pairs
# the waits name only pair 0 after the rewrite, so the release gets every colour class here.
#
# A fragment that runs once per sample may be a loop over the samples (applegpu-nt 27.3: three colours of different
# formats at 4x): it waits for every colour class before the loop and ends with one plain final PIXREL after it, which
# frees what it waited for. With all three pairs the release gets every colour class here too, for the same reason.
PIXEL_OPS = ("pixwait", "pixrel")
SPLIT_OPS = ("rld", "cndst", "cndef", "cndend")
HALF_REGISTER = 42  # of RLD's special register file (7)
TILE_OPS = ("lldcol", "lstcol")
COLOUR_CLASSES = 0xfc
PAIR_ZERO = 0xc
FINAL_RELEASE = 0x200


def owned_pairs(release):
    """Pixel class pairs the fragment orders itself; the loader releases the others.

    Release 0 (relocate.pixel_protocol: the fragment owns every class, its
    loader releases none) owns all three. RealityKit's PBR fragment waits for
    the gate and every class at once (pixwait 0x3ff) and releases them in its
    final PIXREL, so order_on_pair_zero orders it like a three-pair MRT
    fragment: the wait becomes 0x30f."""
    if not release:
        return list(range(COLOUR_PARTITIONS))
    loader = loader_mask(release)
    return [c for c in range(COLOUR_PARTITIONS) if not loader & (12 << (2 * c))]


def pixel_pair_map(release):
    """New pair of each pixel class pair, or None when the masks stay as they are.

    A fragment owning all three pairs keeps them: pixel_protocol_rewrite orders
    it on pair 0. Release 0 is one (owned_pairs)."""
    owned = owned_pairs(release)
    if len(owned) == COLOUR_PARTITIONS:
        return None
    targets = (0, 2)[:len(owned)]
    free = [c for c in range(COLOUR_PARTITIONS) if c not in targets]
    mapping = dict(zip(owned, targets))
    mapping.update(zip([c for c in range(COLOUR_PARTITIONS) if c not in owned], free))
    result = tuple(mapping[c] for c in range(COLOUR_PARTITIONS))
    return None if result == tuple(range(COLOUR_PARTITIONS)) else result


def map_pixel_classes(mask, pairs):
    if pairs is None:
        return mask
    result = mask & ~COLOUR_CLASSES
    for c, new in enumerate(pairs):
        result |= ((mask >> (2 + 2 * c)) & 3) << (2 + 2 * new)
    return result


def branch_target(op):
    """Byte target of a decoded branch (pc, form, name, size, fields), as relocate.branches."""
    return op[0] + (op[4][0] ^ (1 << 47)) - (1 << 47)


def direct_forward(op):
    """Whether a branch is direct: the 10-byte form without a register target."""
    return op[3] == 10 and not op[4][11]


def hold_pair_zero(ops, release):
    """One or two owned pairs: swap pairs 0 and 2 when only pair 2 is held to the end.

    Apple may release pair 0 early and hold pair 2 to the final PIXREL
    (mrt_sparse_2_6: a pair-2 store after pair 0's release). Waits on pair 2
    need not order, so the swap puts the held pair on pair 0. The release mask
    and the classes the code releases must treat both pairs alike, so the
    loader and the driver's colour classes stay as they are."""
    releases = [op for op in ops if op[2] == "pixrel"]
    finals = [op for op in releases if op[4][14] & FINAL_RELEASE]
    if len(finals) != 1:
        return
    early = 0
    for op in releases:
        if op is not finals[0]:
            early |= op[4][14]
    held = finals[0][4][14] & ~early
    if held & PAIR_ZERO or not held & (PAIR_ZERO << 4):
        return
    released = early | finals[0][4][14]
    if any((mask >> 2) & 3 != (mask >> 6) & 3 for mask in (release, released)):
        return
    for op in ops:
        if op[2] in PIXEL_OPS:
            op[4][14] = map_pixel_classes(op[4][14], (2, 1, 0))


def split_else(ops, marks):
    """The branch from the coverage half to the end of a fragment made for two runs; None for any other fragment.

    A long opaque fragment that discards or writes a sample mask comes out of Apple's compiler as one if/else on
    special register 42: its coverage half, else its shading half with every colour access. ``marks``: the SPLIT_OPS."""
    reads = [op[0] for op in marks if op[2] == "rld" and op[4][23] == 7 and op[4][21] == HALF_REGISTER]
    if not reads:
        return None
    at = {op[0]: op for op in marks if op[2] != "rld"}
    branches = {op[0]: op for op in ops if op[2] in BRANCHES}
    choice = min(at, default=None)
    if reads == [0] and choice is not None and at[choice][2] == "cndst":
        skip = branches.get(choice + at[choice][3])
        middle = at.get(branch_target(skip)) if skip and skip[2] == "bn" and direct_forward(skip) else None
        other = branches.get(middle[0] + middle[3]) if middle and middle[2] == "cndef" else None
        end = at.get(branch_target(other)) if other and other[2] == "bn" and direct_forward(other) else None
        if end and end[2] == "cndend" and end[0] > other[0]:
            behind = [op for op in ops if op[2] in PIXEL_OPS and op[0] > end[0]]
            colour = [op[0] for op in ops if op[2] == "pixwait" and op[4][14] & COLOUR_CLASSES]
            if len(behind) == 1 and behind[0][2] == "pixrel" and behind[0][4][14] == FINAL_RELEASE and \
                    colour and all(other[0] < pc < end[0] for pc in colour):
                return other
    raise ValueError("unsupported form of a fragment made for two runs")


def hoist_colour_waits(ops, waits, other=None):
    """One or two owned pairs: the first colour PIXWAIT also waits for the later ones."""
    colour = 0
    for op in waits:
        colour |= op[4][14] & COLOUR_CLASSES
    first = next((i for i, op in enumerate(ops) if op[2] == "pixwait" and op[4][14] & COLOUR_CLASSES), None)
    if first is not None and ops[first][4][14] & COLOUR_CLASSES != colour:
        start = ops.index(waits[0])
        gate_end = waits[0][0] + waits[0][3]
        # A branch between the gate and the first colour wait that lands after
        # the gate and at or before that wait leaves the wait on every path
        # from the gate: a dynamic library call's prologue skip
        # (dylib.prologue), or a loop wholly before the wait with its exit
        # (CoreAnimation's gradient fragments). A call, or a branch to the
        # gate or past the wait, is refused. The branch behind a coverage half
        # (``other``) leaves the wait out of a run without colour accesses.
        if any(op[2] in BRANCHES and op is not other and not (op[2] != "bl" and op[3] == 10 and not op[4][11] and
                                          gate_end <= branch_target(op) <= ops[first][0])
               for op in ops[start:first]):
            raise ValueError("unsupported first colour pixel wait inside control flow")
        ops[first][4][14] |= colour


def held_to_the_end(ops, tiles):
    """Whether a fragment waits for all its colours once, ahead of every access and loop, and leaves them to its end.

    Its one PIXREL names no colour class then: it frees each that the fragment waited for."""
    waits = [op for op in ops if op[2] == "pixwait" and op[4][14] & COLOUR_CLASSES]
    releases = [op for op in ops if op[2] == "pixrel"]
    if len(waits) != 1 or len(releases) != 1 or releases[0][4][14] & COLOUR_CLASSES or \
            waits[0][4][14] & COLOUR_CLASSES != COLOUR_CLASSES:
        return False
    # No access or branch before the wait, no call, and no branch back to the wait.
    start = waits[0][0]
    return all(pc > start for pc in tiles) and \
        all(op[0] > start and op[2] != "bl" and op[3] == 10 and not op[4][11] and branch_target(op) > start
            for op in ops if op[2] in BRANCHES)


def order_on_pair_zero(ops, tiles):
    """All three pairs owned: every colour PIXWAIT waits for pair 0 (above)."""
    releases = [op for op in ops if op[2] == "pixrel"]
    finals = [op for op in releases if op[4][14] & FINAL_RELEASE]
    if len(finals) != 1:
        raise ValueError("unsupported MRT pixel protocol: not one final pixel release")
    end = finals[0][0]
    early = 0
    for op in releases:
        if op is not finals[0]:
            early |= op[4][14]
    final = finals[0][4][14]
    # Later fragments wait for both pair-0 classes: each is released once,
    # explicitly, and one of them only by the final release.
    if (early | final) & PAIR_ZERO != PAIR_ZERO or early & final & PAIR_ZERO:
        raise ValueError("unsupported MRT pixel protocol: pixel class pair 0 not released exactly once")
    if not final & ~early & PAIR_ZERO:
        raise ValueError("unsupported MRT pixel protocol: pixel class pair 0 released before the final release")
    if any(op[0] > end for op in ops if op[2] in PIXEL_OPS) or any(pc > end for pc in tiles):
        raise ValueError("unsupported MRT pixel protocol: pixel operation or tile access after the final release")
    # A branch back over the final release would run it twice; one at or after
    # it may only leave (end of program, a discard's exit) or stay behind it
    # (a loop in a library function, whose code follows main's).
    if any(op[2] in BRANCHES and op[0] >= end and not (direct_forward(op) and branch_target(op) > end)
           for op in ops):
        raise ValueError("unsupported MRT pixel protocol: branch back over the final release")
    for op in ops:
        if op[2] == "pixwait" and op[4][14] & COLOUR_CLASSES:
            op[4][14] = (op[4][14] & ~COLOUR_CLASSES) | PAIR_ZERO


def pixel_protocol_rewrite(chip, code, release, mesa, constant=b"", two_runs=False):
    """Rename pixel class pairs and order colour waits (above) in a fragment body.

    two_runs: Apple's metadata says that the fragment is made for two runs (linkage.two_runs); its code must agree."""
    serial = len(owned_pairs(release)) == COLOUR_PARTITIONS
    pairs = None if serial else pixel_pair_map(release)
    if chip not in CHIPS:
        raise ValueError("unsupported AGX target")
    if mesa is None:
        raise ValueError("pixel protocol rewrite requires --mesa")
    decoder, walker = isa(mesa, isa_of(chip))
    if constant and any(instructions(constant, decoder, walker, PIXEL_OPS)):
        raise ValueError("pixel operation in the constant program")
    ops, tiles, marks = [], [], []
    for op in instructions(code, decoder, walker, TILE_OPS + PIXEL_OPS + BRANCHES + SPLIT_OPS):
        if op[2] in TILE_OPS:
            tiles.append(op[0])
        elif op[2] in SPLIT_OPS:
            marks.append(op)
        elif op[2] in PIXEL_OPS or op[2] in BRANCHES:
            ops.append(list(op))
    for op in ops:
        if op[2] in PIXEL_OPS:
            op[4] = list(op[4])
            op[4][14] = map_pixel_classes(op[4][14], pairs)
    waits = [op for op in ops if op[2] == "pixwait"]
    # Release 0: the gate wait may carry classes (relocate.pixel_protocol).
    if not waits or not waits[0][4][14] & 0x200 or (release and waits[0][4][14] != 0x200):
        raise ValueError("missing pixel gate")
    other = split_else(ops, marks)
    if (other is not None) != two_runs:
        raise ValueError("fragment made for two runs " + ("without Apple's mark" if other else "only by Apple's mark"))
    if serial:
        if other or held_to_the_end(ops, tiles):
            next(op for op in ops if op[2] == "pixrel")[4][14] |= COLOUR_CLASSES
        order_on_pair_zero(ops, tiles)
    else:
        hold_pair_zero(ops, map_pixel_classes(release, pairs))
        hoist_colour_waits(ops, waits, other)
    output = bytearray(code)
    for pc, form, name, size, fields in ops:
        if name not in PIXEL_OPS:
            continue
        encoded = decoder.C.compose(form, fields)
        decoded = decoder.decode(encoded, [form]) if encoded else None
        if not encoded or len(encoded) != size or not decoded or list(decoded[1]) != fields:
            raise ValueError(f"cannot re-encode {name} at {pc:#x}")
        output[pc:pc + size] = encoded
    return bytes(output)
