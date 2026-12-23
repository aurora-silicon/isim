"""Tile render pipelines (MTLTileRenderPipelineDescriptor) as native render pairs (tile.md).

mtlvk's request (TILE_RPS_NEW) has a header `tile colors [...] samples S matches M`, a `tile: NAME`
line, the render form's four-line state (the vertex constants empty, the tile function's in the
fourth line), the tile function's library in the third record and an empty fourth record.

Apple's driver runs a tile function as the fragment program of a draw over whole tiles
(tile.md). The worker compiles it with
Apple's compiler as a tile pipeline (`tile_render_pipelines`), next to a vertex function of its own
(isim_tile_vertex, one triangle over the render target) compiled as a vertex-only render pipeline,
and answers the pair as a render reply with record DISPATCH: the driver draws it only through
isim_cmd_dispatch_tile. Apple's compiler emits the tile object in its outer `__compute` section,
its metadata in `__fragment` sections as a fragment's; the tile program waits for and releases the
gate and pixel class 8 (pixwait 0x300 ... pixrel 0x300). The worker renames the section, and the
program takes the gate and every class (0x3ff), as a fragment that owns every pixel class
(ISIM_RECIPE_OWNS_PIXEL): it waits for every earlier fragment of its pixel and holds every later
one until it ends, which orders it at least as strictly as Apple's protocol.
"""
import hashlib
import json
from pathlib import Path
import re
from struct import pack, unpack_from

from bindings import LOCAL_ARGUMENT_OFFSET, Table, decode, launch_layout
from dynamic import (DISPATCH, SAMPLES, tile_layers, tile_local, tile_plain, tile_samples, tile_samples_once,
                     tile_strip)
from extract import AGX3C, CHIPS, METADATA, extract, isa_of, section

# The request's first line and Apple's pipeline-script entry it maps to.
REQUEST = re.compile(r"tile colors (\[.*\]) samples (\d+) matches ([01])")
# A function that does not wait for its tile runs as a draw. The hardware cuts the triangle into pieces, and a pixel with samples in
# two of them would run its thread twice (tile.md, "Several samples a pixel"), unless the driver keeps the cuts out of the pass (TM1).
# metal2vulkan refuses such a reply with the same words.
DRAWN_SAMPLES = ("a tile function without a threadgroup barrier or threadgroup memory in a pass with several samples a pixel: "
                 "some of its threads would run twice")
# The internal vertex function: one triangle over the render target, as Apple's driver vertex
# program (agc.tile_dispatch_vertex_rect) covers every tile of the render target.
VERTEX_NAME = "isim_tile_vertex"
VERTEX_SOURCE = """#include <metal_stdlib>
using namespace metal;
vertex float4 isim_tile_vertex(uint id [[vertex_id]]) {
    return float4(id == 1 ? 3.0f : -1.0f, id == 2 ? 3.0f : -1.0f, 0.0f, 1.0f);
}
"""
# DISPATCH v2. Keep all four vertices inside clip space. With the oversized
# triangle on G15S a 64x48 render pass lost the bottom right of its 64x64 grid.
# Not in a pass with several samples a pixel: the strip's two triangles share the
# pixels of its diagonal, each with some of their samples, and the function would
# run twice in them. There the triangle draws it, and the driver refuses one that
# writes to memory if the last tiles reach past the pass (hk_cmd_draw.c).
STRIP_SOURCE = """#include <metal_stdlib>
using namespace metal;
vertex float4 isim_tile_vertex(uint id [[vertex_id]]) {
    return float4((id & 1u) ? 1.0f : -1.0f, (id & 2u) ? 1.0f : -1.0f, 0.0f, 1.0f);
}
"""
# Either of them for a driver that draws an instance for each layer of the pass (form TLA). It writes the
# layer in a pass with one too, which is layer 0.
LAYERED_SOURCE = """#include <metal_stdlib>
using namespace metal;
struct V { float4 at [[position]]; uint layer [[render_target_array_index]]; };
vertex V isim_tile_vertex(uint id [[vertex_id]], uint layer [[instance_id]]) {
    return V{@AT@, layer};
}
"""
# The front end and library tool the suite compiles its functions with (suite/case.py TARGET).
VERTEX_TARGET = "air64-apple-ios26.0-simulator"
# Record DISPATCH (ISR2.md): u8 version, u8 flags; flag 1 threadgroupSizeMatchesTileSize.
DISPATCH_VERSION, MATCHES = 1, 1
# Flag 2, with version 2 and form TC: a helper of tile_air.py. Its threads outside the pass have no
# effect, and it may write the explicit imageblock word.
HELPER = 2
# Flag 4, with form TLA: the vertex function is a LAYERED_SOURCE.
LAYERED = 4
# DISPATCH v4: a tile function whose threads meet at barriers. Its fourth byte names the
# function's [[threadgroup(n)]] argument, or this for none.
LOCAL_VERSION, NO_THREADGROUP = 4, 255
TRIANGLE, STRIP = 1, 2
# The root fields applegpu-nt 27.3 sets on a tile function with threadgroup memory. 18 comes with the
# argument. 32 and 33 describe the code and appear without one too: 32 bit 0 above about 256 bytes of
# code (never up to 248, always from 278), 32 bit 1 and 33 with a loop.
LOCAL_FIELDS = ({18: 1}, {18: 1, 32: 1}, {18: 1, 32: 3, 33: 1})
# Apple's tile program's pixel protocol (all four chips, applegpu-nt 27.3): the gate and class 8.
APPLE_TILE_PIXELS = 0x300
OWNED_PIXELS = 0x3ff
# Special registers a tile function reads its SIMD group and lane from, thread_index_in_threadgroup
# being group * 32 + lane (all four chips, applegpu-nt 27.3).
SR_SOURCE = 7
SIMD_GROUP, LANE, ACTIVE_LANE = 6, 7, 34
# What a fragment's launch supplies, by special register, with its width (1 half, 2 word): the lane;
# thread_position_in_threadgroup; thread_position_in_grid, the pixel (Mesa's load_pixel_coord);
# threadgroup_position_in_grid; and the active lane simd_is_first() compares.
SUPPLIED = {LANE: 1, 9: 1, 10: 1, 23: 2, 24: 2, 26: 2, 27: 2, ACTIVE_LANE: 1}
# The samples of its pixel that a fragment covers (Mesa's load_sample_mask), which the draw covers all. Apple's compiler
# reads it with several samples a pixel, for pixinfo: how many colours the pixel has and which samples each of them.
COVERED = {39: 1}
# The layer, [[render_target_array_index]], which Apple's compiler reads as a half on all four chips. A fragment's launch
# supplies the layer its tile is in there: Borealis's background programs, and its fragments that store a spilled
# colour, find theirs in the same register (Mesa's AGX_SR_BACKGROUND_LAYER_ID).
LAYER = {12: 1}
# The others Apple's compiler reads; the SIMD groups, quad groups and threads per threadgroup or grid
# are made from 17 and 18 too.
SR_NAMES = {12: "render_target_array_index", 17: "threads_per_threadgroup", 18: "threads_per_threadgroup"}
# The registers position_index() takes above a program's own, in halves: x, y, x >> 3, y >> 2, two of
# scratch, then the lane and the group, a word each.
INDEX_GPRS, INDEX_LANE, INDEX_GROUP = 10, 6, 8
# Load, store and atomic of threadgroup memory, by the names of agx3b and agx3c alike.
THREADGROUP_OPS = frozenset({"ldtg", "sttg", "atomictg"})
# What a function that asks for the pixel's colours has besides, all of it a thread's own: the question, and the
# number and the place of the set bits in the answer.
SAMPLE_OPS = frozenset({"pixinfo", "cbs", "ft1"})
NOP = b"\x06\x00"
# GPU_METADATA root fields set beside it on a tile program with threadgroup memory (modern_tile_average
# on g17p: 18 = 1, 32 = 3, 33 = 1) and absent on every accepted one.
THREADGROUP_FIELDS = (18, 32, 33)
THREADGROUP_MEMORY = ("tile threadgroup memory ([[threadgroup(n)]] argument, driver constant 43): the size of a tile's local "
                      "memory belongs in the render command, and Borealis' drm/aurora render command takes it "
                      "from the imageblock sample size alone (tile.md)")


def parse(text):
    """(colour labels, samples, matches, function) of a tile request's first record."""
    lines = text.splitlines()
    match = REQUEST.fullmatch(lines[0]) if lines else None
    if (not match or len(lines) != 2 or not lines[1].startswith("tile: ")
            or not re.fullmatch(r"[A-Za-z_][A-Za-z0-9_]{0,1023}", lines[1][6:])):
        raise ValueError("invalid tile request")
    labels = json.loads(match[1])
    if not isinstance(labels, list) or not all(isinstance(x, str) for x in labels):
        raise ValueError("invalid tile request")
    return labels, int(match[2]), match[3] == "1", lines[1][6:]


def vertex_source(strip, layered):
    source = STRIP_SOURCE if strip else VERTEX_SOURCE
    return LAYERED_SOURCE.replace("@AT@", re.search(r"return (.*);", source)[1]) if layered else source


def compile_vertex(directory, source=VERTEX_SOURCE):
    """The internal vertex function's one-function library, compiled with Apple's front end."""
    from batch import tool
    (directory / "tile-vertex.metal").write_text(source)
    tool(directory, "metal", "-target", VERTEX_TARGET, "-c", "tile-vertex.metal", "-o", "tile-vertex.air")
    tool(directory, "metallib", "tile-vertex.air", "-o", "tile-vertex.metallib")
    return (directory / "tile-vertex.metallib").read_bytes()


def capture(capture, vertex=compile_vertex, *, chip=None):
    """Rewrite a received tile request in `capture` into the render form batch.py compiles: the
    internal vertex function and the tile function as the fragment, with marker 1.tile."""
    from dynamic import accepted
    accept = accepted(capture / "1.accept")
    labels, samples, matches, name = parse((capture / "1.txt").read_text())
    strip, layered = samples == 1 and tile_strip(chip, accept), tile_layers(chip, accept)
    check_dispatch(accept, strip, chip, samples)
    helper = (capture / "1.helper").exists()
    if samples != 1 and not helper and not tile_samples_once(chip, accept):
        raise ValueError(DRAWN_SAMPLES)
    if (capture / "1-frag.metallib").exists():
        raise ValueError("a tile request carries one library")
    work = capture.parent / "tile-vertex"
    work.mkdir(mode=0o700, exist_ok=True)
    (capture / "1-vert.metallib").rename(capture / "1-frag.metallib")
    (capture / "1-vert.metallib").write_bytes(vertex(work, vertex_source(strip, layered)))
    header = (f"colors {json.dumps(labels)} depth 0 stencil 0 samples {samples} topo 3 vd 0 layouts 0 attrs 0 "
              "a2c 0 a2o 0 raster 1" + (" view 1 layered 1" if layered else ""))
    (capture / "1.txt").write_text(f"{header}\nvert: {VERTEX_NAME}\nfrag: {name}\n")
    opts = {"matches": matches}
    if strip:
        opts["strip"] = True
    if layered:
        opts["layered"] = True
    local = tile_local(chip, accept)
    if helper:
        opts["helper"] = True
        block = (capture / "1.helper").read_text()
        if block:
            opts["block"] = int(block)      # bytes in its last attachments, an explicit imageblock's (tiles.py)
    elif tile_plain(chip, accept):
        opts["plain"] = True            # tile_air.reply had every function with a barrier
    elif local:
        # Only compiling shows whether the function has barriers. Every other tile function keeps
        # the strip, so the triangle waits beside it.
        opts["local"] = local
        if local == TRIANGLE:
            (capture / "1-local.metallib").write_bytes(vertex(work, VERTEX_SOURCE))
    (capture / "1.tile").write_text(json.dumps(opts) + "\n")


def options(path):
    value = json.loads(Path(path).read_text())
    if (not isinstance(value, dict) or set(value) - {"matches", "strip", "local", "helper", "plain", "block", "layered"}
            or not isinstance(value.get("matches"), bool) or value.get("strip", True) is not True
            or ("layered" in value and (value["layered"] is not True or not {"helper", "plain"} & set(value)))
            or ("helper" in value and ({k: v for k, v in value.items() if k not in ("block", "strip", "layered")}
                                       != {"matches": True, "helper": True}))
            or ("block" in value and (not {"helper", "strip"} <= set(value) or type(value["block"]) is not int
                                      or not 0 < value["block"] <= 64 or value["block"] % 16 not in (0, 4, 8)))
            or ("plain" in value and (value["plain"] is not True or "local" in value))
            or ("local" in value and (type(value["local"]) is not int or value["local"] not in (TRIANGLE, STRIP)
                                      or "strip" not in value))):
        raise ValueError("invalid tile marker")
    return value


def scripts(pipeline, opts):
    """Apple's two pipeline scripts: the internal vertex function as a vertex-only render
    pipeline, and the tile function as a tile render pipeline of the same colour formats."""
    from batch import compiler_pipeline, render_script
    vertex = {k: v for k, v in pipeline.items() if k not in ("fragment_function", "function_constants")}
    # Apple's compiler crashes on some functions for several samples a pixel that may run on part of a tile. One that runs as
    # a draw never does: a dispatch of another size than the tile is refused by name (metal2vulkan `whole_tile`, Borealis).
    whole = opts["matches"] or pipeline["raster_sample_count"] != 1
    tile = {"tile_function": pipeline["fragment_function"],
            "color_attachments": [{"pixel_format": a["pixel_format"]} for a in pipeline["color_attachments"]],
            "raster_sample_count": pipeline["raster_sample_count"],
            "threadgroup_size_matches_tile_size": whole}
    return {"vertex": render_script(compiler_pipeline(vertex), False),
            "tile": {"pipelines": {"tile_render_pipelines": [tile]}}}


def macho_section(data, kind, name, segment=b"__TEXT"):
    """(header offset, file offset, size) of one section of a thin Mach-O (extract.section's walk)."""
    magic, _, _, filetype, count, size = unpack_from("<6I", data)
    if magic != 0xFEEDFACF or filetype != kind:
        raise ValueError("wrong Mach-O type")
    offset, found = 32, []
    for _ in range(count):
        op, length = unpack_from("<II", data, offset)
        if op == 25:
            for i in range(unpack_from("<I", data, offset + 64)[0]):
                at = offset + 72 + 80 * i
                sect, seg, _, n, pos = unpack_from("<16s16sQQI", data, at)
                if (seg.rstrip(b"\0"), sect.rstrip(b"\0")) == (segment, name):
                    found.append((at, pos, n))
        offset += length
    if len(found) != 1:
        raise ValueError(f"expected one {name!r} section")
    return found[0]


def as_fragment(data, chip):
    """The tile object of Apple's tile pipeline under a fragment's outer section name, so the
    stage extraction reads it as the fragment it runs as (its metadata already names __fragment)."""
    data = bytearray(data)
    try:
        macho_section(data, 13, b"__fragment")
    except ValueError:
        pass
    else:
        raise ValueError("tile pipeline object already has a fragment section")
    at, _, _ = macho_section(data, 13, b"__compute")
    data[at:at + 16] = b"__fragment".ljust(16, b"\0")
    section(bytes(data), CHIPS[chip], 13, b"__fragment")
    return bytes(data)


def own_pixels(data, chip, mesa, barriers=False):
    """Give the tile program the gate and every pixel class: Apple's pixwait 0x300 at its start
    and final pixrel 0x300 at its end become 0x3ff, re-encoded in place in the gpubin.

    Returns the gpubin and how many barriers the program has: 0 unless the caller takes
    `barriers`, which every thread of a tile must then reach (rendezvous.py)."""
    from relocate import isa, instructions
    from tiles import PIXEL_OPS
    _, inner_at, inner_size = macho_section(data, 13, b"__fragment")
    inner = data[inner_at:inner_at + inner_size]
    _, text_at, text_size = macho_section(inner, 1, b"__text")
    linker = extract(data, chip, "fragment", "GPU_LD_MD")
    entry = Table(linker).table(0).scalar(6)
    main = extract(data, chip, "fragment")
    if inner[text_at + entry:text_at + entry + len(main)] != main:
        raise ValueError("inconsistent tile program entry")
    decoder, buckets = isa(mesa, isa_of(chip))
    ops = list(instructions(main, decoder, buckets))
    count = 0
    if barriers:
        if any(op[2] == "barrier" for op in ops):
            from rendezvous import rendezvous
            count = rendezvous(ops, main)
    elif any(op[2] == "barrier" for op in ops):
        raise ValueError("tile function with a threadgroup barrier: a barrier among the tile's threads "
                         "launched as a fragment is unwitnessed (tile.md)")
    elif any(op[2] in THREADGROUP_OPS for op in ops):
        raise ValueError("tile function with threadgroup variables of its own: a tile dispatch launched as a "
                         "fragment reserves no threadgroup memory")
    # Only the classes change: Apple's waits and releases stay where its compiler put them, and
    # relocate.pixel_protocol checks the result as any fragment's.
    pixel = [op for op in ops if op[2] in PIXEL_OPS]
    if ({op[2] for op in pixel} != set(PIXEL_OPS)
            or any(op[4][14] != APPLE_TILE_PIXELS for op in pixel)):
        raise ValueError("unsupported tile pixel protocol: Apple's tile program waits for and releases the gate "
                         "and class 8 (pixwait 0x300, final pixrel 0x300), found "
                         + ", ".join(f"{op[2]} {op[4][14]:#x}" for op in pixel))
    out = bytearray(data)
    for pc, form, name, size, fields in pixel:
        fields = list(fields)
        fields[14] = OWNED_PIXELS
        encoded = decoder.C.compose(form, fields)
        decoded = decoder.decode(encoded, [form]) if encoded else None
        if not encoded or len(encoded) != size or not decoded or list(decoded[1]) != fields:
            raise ValueError(f"cannot re-encode {name} at {pc:#x}")
        at = inner_at + text_at + entry + pc
        out[at:at + size] = encoded
    return bytes(out), count


def _fields(values):
    from agx3walk import NUM_FIELDS
    out = [0] * NUM_FIELDS
    for i, value in values.items():
        out[i] = value
    return out


def encode(decoder, name, values):
    """The shortest encoding of `name` that carries exactly these fields."""
    fields, best = _fields(values), None
    for form, (known, *_) in enumerate(decoder.T["forms"]):
        if known != name:
            continue
        data = decoder.C.compose(form, fields)
        check = decoder.decode(data, [form]) if data else None
        if check and list(check[1]) == fields and (best is None or len(data) < len(best)):
            best = data
    if best is None:
        raise ValueError(f"tile function that reads its SIMD group: cannot encode {name}")
    return best


# The field vectors of Mesa's encoders (src/aurora/compiler/agx3_*_core.c), whose bytes test_tile.py
# holds. `m5`: agx3c, G17S. No operand is marked as last used.
def sr_read(m5, dest, sr, slot):
    """agx3_sr_encode: a special register into a half; it signals scoreboard slot `slot`."""
    return "rld", {2: dest, 9: 2, 10: 1, 12: slot, 21: sr, 23: SR_SOURCE, 24: 1, 38: 1,
                   **({28: 4, 29: 144} if m5 else {})}


def and_bits(m5, dest, src, bits, waits=()):
    """agx3_alu_bit_imm: dest = src & bits, halves, after scoreboard slots `waits`."""
    return "bit_and", {2: dest, 9: 2, 10: 1, 16: src, 23: 2, 24: 1, 29: bits, 37: 1, 38: 2,
                       **({42: 3, 43: 10} if m5 else {}), **{43 + slot: 1 for slot in waits}}


def shift_right(m5, dest, src, count):
    """agx3_alu_srl_imm16: dest = src >> count, halves."""
    return "srl", {2: dest, 9: 2, 10: 1, 16: src, 23: 2, 24: 1, 30: count, 38: 1, 39: 2, 52: 1, 53: 2,
                   **({58: 3, 59: 183} if m5 else {})}


def add_shifted(m5, dest, a, wide, b, count):
    """agx3_iadd_encode: the word dest = a (a word if `wide`, else a half) + (the half b << count)."""
    return "iadd32" if m5 else "iadd", {2: dest, 9: 2, 10: 2, 16: a, 23: 2, 24: 2 if wide else 1, 31: b,
                                        38: 2, 39: 1, **({44: 3, 45: 80, 55: count} if m5 else {54: count})}


def copy_half(m5, dest, src, cache=0, waits=0):
    """agx3_copy_encode_reg16: a half, after the scoreboard slots of bit mask `waits`."""
    return "copy", {2: dest, 9: 2, 10: 1, 11: cache, 16: src, 23: 2, 24: 1,
                    **({28: 3, 29: 35} if m5 else {}), **{30 + i: 1 for i in range(8) if waits >> i & 1}}


def index_prologue(m5, base):
    """The instructions that make the lane and the group of position_index() in the registers from `base`."""
    x, y, xs, ys, t, u = range(base, base + 6)
    lane, group = base + INDEX_LANE, base + INDEX_GROUP
    return [
        sr_read(m5, x, 9, 1),
        sr_read(m5, y, 10, 2),
        and_bits(m5, t, x, 1, (1, 2)),
        and_bits(m5, u, x, 6),
        add_shifted(m5, lane, t, False, u, 1),
        and_bits(m5, t, y, 1),
        add_shifted(m5, lane, lane, True, t, 1),
        and_bits(m5, t, y, 2),
        add_shifted(m5, lane, lane, True, t, 3),
        shift_right(m5, xs, x, 3),
        shift_right(m5, ys, y, 2),
        and_bits(m5, t, xs, 1),
        and_bits(m5, u, ys, 3),
        add_shifted(m5, group, t, False, u, 1),
        and_bits(m5, t, xs, 2),
        add_shifted(m5, group, group, True, t, 2),
        and_bits(m5, t, ys, 4),
        add_shifted(m5, group, group, True, t, 2),
    ]


def position_index(code, gprs, chip, mesa, samples=1, layered=False):
    """(code, half registers) of a tile program, its SIMD group and lane made from the thread's position.

    Metal gives each thread of a tile a unique index in [0, width * height), in no set order (Metal
    Shading Language Specification 4.1, 5.2.3.6: "For a tile function, the thread index is not a linear
    mapping from the lx and ly values"). Apple's compiler makes it from the SIMD group and the lane,
    and simdgroup_index_in_threadgroup and quadgroup_index_in_threadgroup too. Launched as a fragment
    on G15S the lane counted, but the SIMD group read 0 in all 4096 threads of a 64x64 pass, so every
    SIMD group of a tile had the same 32 indices; the position in the tile was right in every thread.
    A program that reads the SIMD group gets both numbers from the position instead, bit 0 first:

      lane   x0 y0 x1 x2 y1      the 2x2 quads of an 8x4 block, as those lanes were
      group  x3 y2 y3 x4 y4

    Each position bit is one bit of the index, so no two threads share one. Its lowest 8 bits are
    those of a 16x16 tile, bit 8 is x4 (32x16) and bit 9 is y4 (32x32): it stays below
    width * height in each tile size, whichever the pass has.

    This lane need not be the one the hardware runs the thread in, so a program that reads the SIMD
    group beside anything that depends on that one (SIMD and quad operations, or an instruction not
    known here) is refused, as is every value a fragment's launch is not known to supply. A program
    that does not read the SIMD group comes back as it is. `samples`: of the pass. `layered`: the driver draws the
    function in every layer."""
    from compute import max_threads
    from relocate import isa, instructions
    from rendezvous import CONTROL, PLAIN
    m5 = chip in AGX3C
    decoder, walker = isa(mesa, "agx3c" if m5 else "agx3b")
    ops = list(instructions(code, decoder, walker))
    supplied = SUPPLIED | (COVERED if samples > 1 else {}) | (LAYER if layered else {})
    reads = [op for op in ops if op[2] == "rld"]
    for pc, _, _, _, fields in reads:
        sr = fields[21]
        if fields[23] != SR_SOURCE or (sr != SIMD_GROUP and fields[10] != supplied.get(sr)):
            raise ValueError(f"tile function that reads {SR_NAMES.get(sr, 'a value')} (special register {sr}) at "
                             f"{pc:#x}: a tile function launched as a fragment is not known to get it (tile.md)")
    if not any(op[4][21] == SIMD_GROUP for op in reads):
        return code, gprs
    for pc, _, name, _, fields in ops:
        if (name not in PLAIN | CONTROL | {"atomicdev", "atomictg"} | SAMPLE_OPS
                or name == "rld" and fields[21] == ACTIVE_LANE):
            what = "its active lane" if name == "rld" else name
            raise ValueError(f"tile function that reads its SIMD group beside {what} at {pc:#x}: the group comes from "
                             "the thread's position, not from the lanes that run together (tile.md)")
    # The threads of a tile must all fit at once to meet at a barrier: the added registers may not cost any.
    if gprs % 2 or gprs + INDEX_GPRS > 192 or max_threads(gprs + INDEX_GPRS) != max_threads(gprs):
        raise ValueError(f"tile function that reads its SIMD group: no room beside its {gprs} half registers")
    source = {LANE: gprs + INDEX_LANE, SIMD_GROUP: gprs + INDEX_GROUP}
    head = [encode(decoder, *op) for op in index_prologue(m5, gprs)]
    start, body, want = sum(map(len, head)), bytearray(code), []
    for pc, _, name, size, fields in ops:
        sr = fields[21]
        if name != "rld" or sr not in source:
            want.append((start + pc, name, size, list(fields)))
            continue
        waits = [i for i in range(8) if fields[30 + i]]
        if list(fields) != _fields(sr_read(m5, fields[2], sr, fields[12])[1] | {11: fields[11]}
                                   | {30 + i: 1 for i in waits}):
            raise ValueError(f"unexpected special register read at {pc:#x}")
        # In place, so no branch changes; the copy waits for what the read waited for.
        put = copy_half(m5, fields[2], source[sr], fields[11], sum(1 << i for i in waits))
        data = encode(decoder, *put)
        if len(data) > size:
            raise ValueError(f"tile function that reads its SIMD group: no room for a copy at {pc:#x}")
        body[pc:pc + size] = data + NOP * ((size - len(data)) // 2)
        want.append((start + pc, "copy", len(data), _fields(put[1])))
    out = b"".join(head) + bytes(body)
    after = [(pc, name, size, list(fields)) for pc, _, name, size, fields in instructions(out, decoder, walker)]
    count = len(head)
    kept = {pc for pc, *_ in want}
    if ([(name, fields) for _, name, _, fields in after[:count]]
            != [(name, _fields(values)) for name, values in index_prologue(m5, gprs)]
            or [op for op in after[count:] if op[0] in kept] != want
            or any(op[1] != "nop" for op in after[count:] if op[0] not in kept)):
        raise ValueError("tile program did not round-trip")
    return out, gprs + INDEX_GPRS


def indexed_program(program, image, code, metadata, chip, mesa, samples=1, layered=False):
    """(image, code, GPU_METADATA) of a tile function after position_index(), the metadata with the
    register count Borealis launches the program with (linkage.launch). `program`: its constant program."""
    at = Table(metadata).table(0).field(0)
    if at is None:
        raise ValueError("tile program without a register count")
    out, gprs = position_index(code, 2 * unpack_from("<I", metadata, at)[0], chip, mesa, samples, layered)
    if out == code:
        return image, code, metadata
    if image != program + code:
        # A function before or after main would move against main's calls.
        raise ValueError("tile function that reads its SIMD group beside outlined functions")
    return program + out, out, metadata[:at] + pack("<I", gprs // 2) + metadata[at + 4:]


def check_program(metadata, function, local=0, helper=False, plain=False):
    """Refuse, by name, what a tile program launched as a fragment does not reproduce. With a
    driver that takes DISPATCH v4 (`local`), returns the slot of its one threadgroup argument,
    or None without one. `plain`: its AIR has no barrier and no threadgroup argument."""
    m = Table(metadata["GPU_METADATA"]).table(0)
    if local:
        return threadgroup_argument(metadata, m, function)
    if any(e.scalar(0, 1) == LOCAL_ARGUMENT_OFFSET for e in m.tables(10)):
        bindings = decode(metadata["GPU_METADATA"], metadata["GPU_LD_MD"], "fragment", function, tile=True)
        offsets = [(r["threadgroup_offset"], r["start_halfs"]) for r in bindings["ranges"]
                   if "threadgroup_offset" in r]
        raise ValueError(f"unsupported {THREADGROUP_MEMORY}; (slot, uniform half) {offsets}")
    # These are adjacent single-byte fields. Even an unknown form must stop here.
    fields = [i for i in THREADGROUP_FIELDS if m.field(i, 1) is not None]
    # Field 32 describes the code (LOCAL_FIELDS): bit 0 only says a helper is over about 256 bytes.
    # So with `plain` they only say that the function is long or has a loop.
    if fields and not (helper and fields == [32] and m.scalar(32, 1) == 1 or plain and 18 not in fields):
        raise ValueError(f"unsupported tile program fields {fields} (set with threadgroup memory)")


def threadgroup_argument(metadata, m, function):
    fields = {i: m.scalar(i, 1) for i in THREADGROUP_FIELDS if m.field(i, 1) is not None}
    if not any(e.scalar(0, 1) == LOCAL_ARGUMENT_OFFSET for e in m.tables(10)):
        if fields:
            raise ValueError(f"unsupported tile program fields {sorted(fields)} (set with threadgroup memory)")
        return None
    bindings = decode(metadata["GPU_METADATA"], metadata["GPU_LD_MD"], "fragment", function, tile=True)
    slots = [r["threadgroup_offset"] for r in bindings["ranges"] if "threadgroup_offset" in r]
    if len(slots) != 1:
        raise ValueError(f"tile function with {len(slots)} threadgroup arguments, slots {slots}: one is imported")
    if fields not in LOCAL_FIELDS:
        raise ValueError(f"unsupported tile program fields {fields} beside threadgroup memory")
    return slots[0]


def compile_one(path, chip, out, row, mesa):
    """batch.compile_one for a tile request's render form (1.tile): the vertex-only render
    pipeline of the internal vertex function and the tile pipeline, each its own compile; then
    the plain render stage outputs batch.compile_one writes (no linked functions or dynamic
    library calls, which a tile request does not carry)."""
    from batch import air, descriptor, driver_values, driver_words, function_air, sampler_sites, stage_image, tool
    import dylib
    if mesa is None:
        raise ValueError("tile render pipelines need the instruction tables (--mesa)")
    opts = options(path.with_suffix(".tile"))
    kind, pipeline = descriptor(path)
    if kind != "render" or pipeline.get("vertex_function") != VERTEX_NAME or "fragment_function" not in pipeline:
        raise ValueError("invalid tile capture")
    samples = pipeline["raster_sample_count"]
    if (samples != 1 or "helper" in opts and "strip" not in opts) and (
            samples == 1 or set(opts) - {"layered"} not in ({"matches", "plain"}, {"matches", "helper"})):
        raise ValueError("invalid tile capture")
    if pipeline.get("function_constants", {}).get("fragment"):
        raise ValueError("tile function constants are not imported")
    if any(k in pipeline for k in ("depth_attachment_pixel_format", "stencil_attachment_pixel_format",
                                   "vertex_descriptor", "fragment_linked_functions")):
        raise ValueError("invalid tile capture")
    if path.with_name(f"{path.stem}-dylib.metallibs").exists():
        raise ValueError("a tile request carries no dynamic libraries")
    script = scripts(pipeline, opts)
    (out / "pipeline.mtlp-json").write_text(json.dumps(script, indent=2) + "\n")
    row["stages"] = {}
    sources = {}
    for stage, suffix, kind_name in (("vertex", "vert", "vertex"), ("fragment", "frag", "compute")):
        name = pipeline[f"{stage}_function"]
        data = path.with_name(f"{path.stem}-{suffix}.metallib").read_bytes()
        row["stages"][stage] = {"function": name, "library_sha256": hashlib.sha256(data).hexdigest()}
        if stage == "vertex":
            (out / "vertex.air").write_bytes(air(data, "vertex", name))
        else:
            (out / "tile.air").write_bytes(function_air(data, "compute", name))
        sources[stage] = data

    def build(label):
        (out / f"{label}.mtlp-json").write_text(json.dumps(script[label], indent=2) + "\n")
        tool(out, "metallib", f"{label}.air", "-o", f"{label}.metallib")
        if label == "tile":  # the last of the two libraries
            row["linked"] = True
        tool(out, "applegpu-nt", "-arch", f"applegpu_{chip}", "-platform_version", "macos", "27.3", "27.3",
             "-N", f"{label}.mtlp-json", f"{label}.metallib", "-o", f"{label}.gpubin")

    build("vertex")
    build("tile")
    row["compiled"] = True
    # Threadgroup memory first: it is what a tile program with barriers is refused for in the end.
    tile_object = as_fragment((out / "tile.gpubin").read_bytes(), chip)
    local = opts.get("local", 0)
    slot = check_program({k: extract(tile_object, chip, "fragment", k) for k in ("GPU_METADATA", "GPU_LD_MD")},
                         pipeline["fragment_function"], local, bool(opts.get("helper")),
                         bool(opts.get("plain")))
    fragment, barriers = own_pixels(tile_object, chip, mesa, bool(local))
    if barriers or slot is not None:
        if not opts["matches"]:
            raise ValueError("tile function with threadgroup memory or barriers without "
                             "threadgroupSizeMatchesTileSize: its threadgroup would not be the tile")
        row["tile_local"] = [local, NO_THREADGROUP if slot is None else slot]
        if local == TRIANGLE:
            data = path.with_name(f"{path.stem}-local.metallib").read_bytes()
            path.with_name(f"{path.stem}-vert.metallib").write_bytes(data)
            row["stages"]["vertex"]["library_sha256"] = hashlib.sha256(data).hexdigest()
            (out / "vertex.air").write_bytes(air(data, "vertex", VERTEX_NAME))
            build("vertex")
    gpubins = {"vertex": (out / "vertex.gpubin").read_bytes(), "fragment": fragment}
    driver = {"view": 1, "layered": False, "layer_viewport": None}
    if opts.get("layered"):
        # The driver constant that lets the vertex function's layer through.
        driver = driver_words(driver_values(path), path.with_name(f"{path.stem}-vert.metallib").read_bytes())
        if driver["layer_viewport"] != 0xffffffff:
            raise ValueError("invalid tile capture")
    for stage, info in row["stages"].items():
        data = gpubins[stage]
        prefix = f"{chip}.{stage}"
        code = extract(data, chip, stage)
        program = extract(data, chip, stage, constant_program=True)
        (out / f"{prefix}.agx").write_bytes(code)
        (out / f"{prefix}.pre").write_bytes(program)
        info.update(main_bytes=len(code), constant_bytes=len(program), sha256=hashlib.sha256(code).hexdigest())
        metadata = {}
        for key in METADATA:
            if key != "GPU_METADATA_2" or stage == "fragment":
                metadata[key] = extract(data, chip, stage, key)
                (out / f"{prefix}.{key}").write_bytes(metadata[key])
        tile = stage == "fragment"
        info["bindings"] = decode(metadata["GPU_METADATA"], metadata["GPU_LD_MD"], stage, info["function"],
                                  driver, tile=tile)
        ld = Table(metadata["GPU_LD_MD"]).table(0)
        words = [unpack_from("<Q", metadata["GPU_LD_MD"], p)[0] for p in ld.vector(4, 8)]
        info["layout"] = launch_layout(metadata, stage, pipeline, tile=tile)
        image = stage_image(data, chip, stage, info["bindings"], program, code)
        sites = sampler_sites(data, chip, stage)
        if sites:
            image = dylib.resolve_sampler_heap(image, sites, words, chip, mesa, len(program))
            entry = info["bindings"]["main_offset_bytes"]
            code = image[entry:entry + len(code)]
            (out / f"{prefix}.agx").write_bytes(code)
            info.update(sha256=hashlib.sha256(code).hexdigest(), sampler_heap_sites=len(sites))
        if tile:
            image, code, launch = indexed_program(program, image, code, metadata["GPU_METADATA"], chip, mesa,
                                                  samples, bool(opts.get("layered")))
            if launch != metadata["GPU_METADATA"]:
                (out / f"{prefix}.agx").write_bytes(code)
                (out / f"{prefix}.GPU_METADATA").write_bytes(launch)
                info.update(main_bytes=len(code), sha256=hashlib.sha256(code).hexdigest())
        (out / f"{prefix}.text").write_bytes(image)
        info.update(text_bytes=len(image), text_sha256=hashlib.sha256(image).hexdigest(),
                    auxiliary_bytes=len(image) - len(program) - len(code))
        try:
            extract(data, chip, stage, standalone=True)
        except ValueError as exc:
            info["blocked"] = str(exc)
    row["standalone"] = all("blocked" not in s for s in row["stages"].values())
    return None


def dispatch_record(opts, local=None):
    """Record DISPATCH: u8 version, u8 flags (MATCHES: threadgroupSizeMatchesTileSize; HELPER; LAYERED). For a
    function with barriers or threadgroup memory (`local`, compile_one's geometry and argument
    slot), version 4 adds u8 geometry and u8 slot."""
    if local is not None:
        geometry, slot = local
        if (geometry != opts.get("local") or geometry not in (TRIANGLE, STRIP) or not opts["matches"]
                or not (0 <= slot < 31 or slot == NO_THREADGROUP)):
            raise ValueError("invalid tile dispatch")
        return pack("<BBBB", LOCAL_VERSION, MATCHES, geometry, slot)
    return pack("<BB", 2 if opts.get("strip") else DISPATCH_VERSION,
                (MATCHES if opts["matches"] else 0) | (HELPER if opts.get("helper") else 0)
                | (LAYERED if opts.get("layered") else 0))


def check_dispatch(accept, strip=False, chip=None, samples=1):
    """Refuse, by name, a tile pipeline for a driver without isim_cmd_dispatch_tile (record 14), or without the
    dispatch its passes need."""
    if DISPATCH not in accept[1]:
        raise ValueError("driver accepts no tile dispatch (ISR2 record 14)")
    if strip and not tile_strip(chip, accept):
        raise ValueError("driver accepts no tile strip (TQ, plus TQ3 on every chip but G15S)")
    if samples not in SAMPLES:
        raise ValueError(f"tile render pipeline with rasterSampleCount {samples}")
    if samples != 1 and not tile_samples(chip, accept):
        raise ValueError(f"tile render pipeline with rasterSampleCount {samples}: driver accepts no tile dispatch in a "
                         "pass with several samples a pixel (TMS)")
