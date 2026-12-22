"""Probes of tile functions that wait for their tile in passes whose last tiles are partial (`tile.md`). The threads past the
pass's edge run too, and here all of them read the imageblock and store what they saw. For their own pixels that is what
the pass started with, whatever was written there (tile_edges_values):

  tile_partial_colour   one colour, through a function that does not wait and three dispatches of one that does
  tile_partial_struct   a struct and two colours, which functions that do not wait fill over whole tiles; one that waits
                        names the struct alone, and the next one everything"""
from struct import pack, unpack

from cases.common import *  # noqa: F401,F403
from cases.modern_tile_dispatch import FMT, codes
from cases.tile_block import DATA, THREAD, half_words, unorm
from cases.tile_kernel import tile
from cases.tile_local import GUARD
import case as C
import ref
import wire
from wire import TILE_STAGE

W, H = 47, 35


def whole(side):
    """Every pixel of the tiles that cover the pass, and their row length."""
    w, h = (-(-n // side) * side for n in (W, H))
    return [(x, y) for y in range(h) for x in range(w)], w


def cover(c, vs, pipeline, rect, data):
    pos = c.buffer(C.clip_positions(ref.rect_tris(*rect), W, H))
    return [wire.pipeline(pipeline), wire.buffer(VERTEX, 0, pos), wire.set_bytes(FRAGMENT, 0, data), wire.draw(TRIANGLE, 0, 6)]


def inside(rect):
    return [(x, y) for y in range(rect[1], rect[3]) for x in range(rect[0], rect[2])]


def shown(c, label, texture, fmt, color, tol=0.0):
    img = Image(W, H, None)
    ref.fill_rect(img, 0, 0, W, H, lambda x, y: color[x, y])
    c.check(label, texture, fmt, img, tol=tol)


def words(c, label, out, want):
    c.check_buffer(label, out, 0, pack(f"<{len(want)}I", *want), wire.spec(wire.UNSIGNED, 4, 4, 256))


# One colour. ----------------------------------------------------------------------------------------------------------

COLOUR = """
struct IB { float4 color [[color(0)]]; };
kernel void @FN@(imageblock<IB, imageblock_layout_implicit> img, ushort2 lid [[thread_position_in_threadgroup]],
                 uint2 at [[thread_position_in_grid]], device uint *out [[buffer(0)]]) {
    IB v = img.read(ushort2(31, 31) - lid);
    threadgroup_barrier(mem_flags::mem_threadgroup_imageblock);
    out[at.y * 64u + at.x] = pack_float_to_unorm4x8(v.color);
    v.color = v.color.gbra;
    img.write(v, lid);
}
"""
PLAIN = """
struct IB { float4 color [[color(0)]]; };
kernel void @FN@(imageblock<IB, imageblock_layout_implicit> img, ushort2 lid [[thread_position_in_threadgroup]],
                 uint2 at [[thread_position_in_grid]], device uint *out [[buffer(0)]]) {
    IB v = img.read(lid);
    out[at.y * 64u + at.x] = pack_float_to_unorm4x8(v.color);
    v.color.a = float(at.x + at.y) / 255.0;
    img.write(v, lid);
}
"""


def colour():
    c = Case("tile_partial_colour", "modern", "a 47x35 pass in tiles of 32x32: a draw, a tile function that does not "
             "wait, and between more draws three times one that waits and exchanges the colours of opposite threads; each "
             "stores the colour every thread read", W, H)
    t = c.texture(FMT)
    vs = c.function(C.VS_POS, "vertex")
    put = c.pipeline(vs, c.function(C.FS_CONST, "fragment"), [FMT])
    wait, plain = tile(c, COLOUR), tile(c, PLAIN)
    grid, row = whole(32)
    px = dict.fromkeys(grid, (10, 20, 30, 40))
    cmds, seen = [target_pass(t, W, H, clear=codes(10, 20, 30, 40), tile_size=(32, 32))], []

    def draw(rect, color):
        cmds.extend(cover(c, vs, put, rect, f32(*codes(*color))))
        px.update(dict.fromkeys(inside(rect), color))

    def run(pipeline):
        out = c.buffer(pack("<I", GUARD) * len(grid))
        cmds.extend([wire.pipeline(pipeline), wire.buffer(TILE_STAGE, 0, out), wire.dispatch_tile(32, 32)])
        old, read = dict(px), []
        for x, y in grid:
            v = old[x ^ 31, y ^ 31] if pipeline == wait else old[x, y]
            read.append(unorm(*v))
            if x < W and y < H:
                px[x, y] = (v[1], v[2], v[0], v[3]) if pipeline == wait else (*v[:3], x + y)
        seen.append((out, read))
    draw((3, 5, 40, 33), (200, 100, 50, 255))
    run(plain)
    run(wait)
    draw((20, 0, 47, 12), (1, 2, 3, 4))
    run(wait)
    run(wait)
    c.commit(cmds, wire.end())
    for i, (out, want) in enumerate(seen):
        words(c, f"seen{i}", out, want)
    shown(c, "color", t, FMT, {p: codes(*v) for p, v in px.items()})
    return c


# A struct and two colours. ------------------------------------------------------------------------------------------

STRUCT = """
struct IB { half4 a [[raster_order_group(0)]]; float b [[raster_order_group(0)]]; uint n [[raster_order_group(0)]]; };
struct C { float4 x [[color(0)]]; float4 y [[color(1)]]; };
struct FO { float4 x [[color(0)]]; float4 y [[color(1)]]; IB ib [[imageblock_data]]; };
"""
TS_FILL = f"kernel void @FN@({DATA}, {THREAD}) {{" + """
    threadgroup_imageblock IB *p = img.data(lid);
    p->a = half4(half(at.x), half(at.y), 0.5h, -1.0h); p->b = 1000.0; p->n = at.y * 256u + at.x;
}
"""
TS_COLOURS = """
kernel void @FN@(imageblock<C, imageblock_layout_implicit> col, """ + THREAD + """) {
    C o; o.x = float4(float(at.x), float(at.y), 7.0, 255.0) / 255.0; o.y = float4(float2(at), 0.25, -8.0);
    col.write(o, lid);
}
"""
FS_NEAR = """
fragment FO @FN@(IB ib [[imageblock_data]], constant float4 &v [[buffer(0)]]) {
    FO o; o.ib = ib; o.ib.b = min(ib.b, v.x); o.ib.n = ib.n + 0x10000u; o.x = v / 255.0; o.y = v.wzyx; return o; }
"""
TS_LEAST = f"kernel void @FN@({DATA}, {THREAD}, ushort2 size [[threads_per_threadgroup]]) {{" + """
    IB far = *img.data(ushort2(15, 15) - lid);
    threadgroup_barrier(mem_flags::mem_threadgroup_imageblock);
    threadgroup_imageblock IB *p = img.data(lid);
    p->b = p->b + far.b; p->n = far.n;
}
"""
TS_ALL = f"kernel void @FN@({DATA}, imageblock<C, imageblock_layout_implicit> col, {THREAD}, device uint *out [[buffer(0)]]) {{" + """
    ushort2 there = ushort2(15, 15) - lid;
    IB far = *img.data(there);
    C o = col.read(there);
    threadgroup_barrier(mem_flags::mem_threadgroup_imageblock);
    device uint *w = out + (at.y * 48u + at.x) * 8u;
    uint2 a = as_type<uint2>(far.a), y0 = as_type<uint2>(half4(o.y));
    w[0] = a.x; w[1] = a.y; w[2] = as_type<uint>(far.b); w[3] = far.n;
    w[4] = pack_float_to_unorm4x8(o.x); w[5] = y0.x; w[6] = y0.y; w[7] = at.x;
}
"""


def struct():
    c = Case("tile_partial_struct", "modern", "a 47x35 pass in tiles of 16x16 with 16 bytes a pixel beside a BGRA8 and an "
             "RGBA16Float attachment: tile functions that do not wait fill all three over whole tiles, draws take the "
             "smaller of two numbers, a tile function that waits exchanges the struct alone, a draw, and one that waits "
             "stores the struct and both colours of the opposite thread", W, H)
    formats = [FMT, "RGBA16Float"]
    targets = [c.texture(f) for f in formats]
    vs = c.function(C.VS_POS, "vertex")
    near = c.pipeline(vs, c.function(STRUCT + FS_NEAR, "fragment"), formats)
    fill, colours, least, every = (tile(c, STRUCT + s, formats) for s in (TS_FILL, TS_COLOURS, TS_LEAST, TS_ALL))
    grid, row = whole(16)
    out = c.buffer(pack("<I", GUARD) * (8 * len(grid)))
    # Not on a step of either format: 79.05, and 0.7 is next to the half above it.
    clears = [(0.31, 0.0, 1.0, 0.31), (0.7, -2.0, 0.0, 8.0)]
    inner = lambda x, y: x < W and y < H
    px = {(x, y): ((x, y, 7, 255), (x, y, 0.25, -8), (x, y, 0.5, -1), 1000.0, y * 256 + x) if inner(x, y)
          else ((79, 0, 255, 79), clears[1], (0, 0, 0, 0), 0.0, 0) for x, y in grid}
    run = lambda p: [wire.pipeline(p), wire.dispatch_tile(16, 16)]
    cmds = [wire.render_pass([Attachment(t, clear=v) for t, v in zip(targets, clears)], W, H, tile_size=(16, 16),
                             imageblock_sample_length=32), run(fill), run(colours)]

    def draw(rect, v):
        cmds.extend(cover(c, vs, near, rect, f32(*v)))
        for p in inside(rect):
            _, _, a, b, n = px[p]
            px[p] = v, v[::-1], a, min(b, v[0]), n + 0x10000
    draw((0, 0, 30, 30), (50, 60, 70, 80))
    draw((11, 13, 47, 35), (40, 90, 91, 92))
    cmds.append(run(least))
    old = dict(px)
    for x, y in grid:
        far, (c0, c1, a, b, _) = old[x ^ 15, y ^ 15], old[x, y]
        if inner(x, y):
            px[x, y] = c0, c1, a, b + far[3], far[4]
    draw((33, 2, 47, 20), (30, 31, 32, 33))
    cmds += [wire.pipeline(every), wire.buffer(TILE_STAGE, 0, out), wire.dispatch_tile(16, 16)]
    c.commit(cmds, wire.end())
    want = []
    for x, y in grid:
        c0, c1, a, b, n = px[x ^ 15, y ^ 15]
        want += [*half_words(*a), unpack("<I", pack("<f", b))[0], n, unorm(*c0), *half_words(*c1), x]
    words(c, "seen", out, want)
    shown(c, "color0", targets[0], FMT, {p: codes(*v[0]) for p, v in px.items() if inner(*p)})
    shown(c, "color1", targets[1], formats[1], {p: v[1] for p, v in px.items() if inner(*p)})
    return c


CASES = [colour, struct]
