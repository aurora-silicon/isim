"""Probes of explicit imageblocks beside other than one opaque BGRA8 target (`tile.md`):

  tile_struct_targets   24 bytes beside two colours of different width and a depth attachment, with draws that do not name
                        the struct, all past a function that waits for its tile
  tile_struct_aligned   a 16-byte aligned struct beside RGBA16Float, written by blended and by masked draws
  tile_struct_lengths   a pass whose sample length is that of its colour, without a struct; then one uint beside R8 and
                        BGRA8, with a draw that stores to memory only

The last function of each struct's pass has it alone and stores every member."""
from struct import pack, unpack

from cases.common import *  # noqa: F401,F403
from cases.modern_tile_dispatch import FMT, codes
from cases.tile_block import DATA, THREAD, half_words, store_source
from cases.tile_kernel import GRID, KEEP, WORDS, tile
from cases.tile_local import GUARD
import case as C
import ref
import wire
from wire import TILE_STAGE

HALF = "RGBA16Float"


def toward_zero(value):
    """A float as a colour output keeps it in a half: cut, not rounded to nearest (colorformats.py; tile_air.py's
    toward_zero, measured on an M5 Pro)."""
    near = unpack("<e", pack("<e", value))[0]
    if abs(near) <= abs(value):
        return near
    return unpack("<e", pack("<H", unpack("<H", pack("<e", near))[0] - 1))[0]


class Pass:
    """One 64x64 pass of a case, with a struct every fragment source may name."""

    def __init__(self, c, struct, formats, side, sample, depth=None):
        self.c, self.struct, self.formats, self.side = c, struct, formats, side
        self.targets = [c.texture(f) for f in formats]
        self.vs = c.function(C.VS_POS, "vertex")
        self.depth = C.formats.DEPTH[depth] if depth else 0
        ds = Attachment(c.texture(depth), clear=(1.0, 0, 0, 0), store=wire.STORE_DONT_CARE) if depth else None
        self.cmds = [wire.render_pass([Attachment(t, clear=(0, 0, 0, 0)) for t in self.targets], 64, 64, depth=ds,
                                      tile_size=(side, side), imageblock_sample_length=sample)]
        if depth:
            self.cmds.append(wire.dss(c.depth_stencil("Less", True)))

    def fragment(self, source, colors=None):
        return self.c.pipeline(self.vs, self.c.function(self.struct + source, "fragment"), colors or self.formats, self.depth)

    def draw(self, pipeline, rect, data, z=0.0):
        pos = self.c.buffer(C.clip_positions(ref.rect_tris(*rect), 64, 64, z))
        self.cmds += [wire.pipeline(pipeline), wire.buffer(VERTEX, 0, pos), wire.set_bytes(FRAGMENT, 0, data),
                      wire.draw(TRIANGLE, 0, 6)]
        return [(x, y) for x, y in GRID if rect[0] <= x < rect[2] and rect[1] <= y < rect[3]]

    def run(self, source, *more):
        self.cmds += [wire.pipeline(tile(self.c, self.struct + source, self.formats)), *more,
                      wire.dispatch_tile(self.side, self.side)]

    def finish(self, colors, words=(), want=None):
        """`colors`: per attachment, each pixel's value; `words`: the struct's, expressions of `v`, and `want` theirs."""
        if words:
            out = self.c.buffer(pack("<I", GUARD) * (4096 * len(words)))
            self.run(store_source(words), wire.buffer(TILE_STAGE, 0, out))
        self.c.commit(self.cmds, wire.end())
        for k in range(len(words)):
            self.c.check_buffer(f"word{k}", out, 16384 * k, pack("<4096I", *(want[p][k] for p in GRID)), WORDS)
        for i, (t, fmt, color) in enumerate(zip(self.targets, self.formats, colors)):
            img = Image(64, 64, None)
            if fmt == HALF:
                color = {p: tuple(map(toward_zero, v)) for p, v in color.items()}
            ref.fill_rect(img, 0, 0, 64, 64, lambda x, y: color[x, y])
            self.c.check(f"color{i}", t, fmt, img)


# Two colours and depth. ---------------------------------------------------------------------------------------------

GBUFFER = """
struct IB { half4 a [[raster_order_group(0)]]; float b [[raster_order_group(0)]]; uint n [[raster_order_group(0)]];
            uint m [[raster_order_group(0)]] [2]; };
struct C { float4 x [[color(0)]]; float4 y [[color(1)]]; };
struct FO { float4 x [[color(0)]]; float4 y [[color(1)]]; IB ib [[imageblock_data]]; };
struct V { float4 x, y; uint n; };
"""
FS_FILL = """
fragment FO @FN@(float4 pos [[position]], constant V &v [[buffer(0)]]) {
    uint p = uint(pos.x) + uint(pos.y) * 64u;
    FO o; o.x = v.x; o.y = v.y;
    o.ib.a = half4(v.y) * 2.0h; o.ib.b = float(p) + 0.5; o.ib.n = v.n + p; o.ib.m[0] = v.n ^ 5u; o.ib.m[1] = p * 7u;
    return o;
}
"""
FS_PLAIN = """
fragment C @FN@(constant V &v [[buffer(0)]]) { C o; o.x = v.x; o.y = v.y; return o; }
"""
FS_SHOW = """
fragment FO @FN@(IB ib [[imageblock_data]], constant V &v [[buffer(0)]]) {
    FO o; o.ib = ib;
    o.x = float4(float(ib.n & 255u), float(ib.m[1] & 255u), float(ib.m[0] & 255u), 255.0) / 255.0;
    o.y = float4(ib.a) + float4(ib.b, 0.0, 0.0, 0.0);
    o.ib.b = ib.b * 2.0; o.ib.m[0] = v.n;
    return o;
}
"""
TS_EXCHANGE = f"kernel void @FN@({DATA}, imageblock<C, imageblock_layout_implicit> col, {THREAD}) {{" + """
    ushort2 there = ushort2(15, 15) - lid;
    IB far = *img.data(there);
    C o = col.read(there);
    threadgroup_barrier(mem_flags::mem_threadgroup_imageblock);
    threadgroup_imageblock IB *p = img.data(lid);
    p->a = far.a.wzyx; p->n = far.n; p->m[0] = far.m[1];
    o.x = o.x.gbra;
    o.y = o.y.yxwz + float4(1.0, 2.0, 3.0, 4.0);
    col.write(o, lid);
}
"""


def targets():
    c = Case("tile_struct_targets", "modern", "24 bytes a pixel beside a BGRA8 and an RGBA16Float attachment, with depth: "
             "depth-tested draws fill all of it, one writes the colours only; a tile function exchanges the struct and both "
             "colours of opposite threads; depth-tested draws show and change the struct, and one writes the colours only")
    s = Pass(c, GBUFFER, [FMT, HALF], 16, 40, "Depth32Float")
    fill, plain, show = s.fragment(FS_FILL), s.fragment(FS_PLAIN), s.fragment(FS_SHOW)
    px = {p: [(0, 0, 0, 0), (0, 0, 0, 0), None, 1.0] for p in GRID}     # both colours, the struct, depth

    def draw(pipeline, rect, z, n=0, x=(0, 0, 0, 0), y=(0, 0, 0, 0)):
        for p in s.draw(pipeline, rect, f32(*codes(*x), *y) + pack("<I12x", n), z):
            now, i = px[p], p[0] + p[1] * 64
            if z >= now[3]:
                continue
            now[3] = z
            if pipeline == show:
                a, b, k, m = now[2]
                x, y = (k & 255, m[1] & 255, m[0] & 255, 255), (a[0] + b, *a[1:])
                now[2] = a, b * 2, k, (n, m[1])
            elif pipeline == fill:
                now[2] = tuple(v * 2 for v in y), i + 0.5, n + i, (n ^ 5, i * 7)
            now[0], now[1] = x, y
    draw(fill, (0, 0, 64, 64), 0.8, 0x10000, (10, 60, 130, 255), (1, 2.5, -3, 4))
    draw(fill, (9, 5, 47, 50), 0.5, 0x20000, (200, 150, 20, 51), (20, 21, 22, 23))
    draw(plain, (30, 0, 55, 33), 0.3, 0, (33, 44, 55, 102), (-7, 8, 9, 10.25))
    draw(fill, (0, 24, 64, 41), 0.6, 0x30000, (1, 2, 3, 4), (30, 31, 32, 33))
    s.run(TS_EXCHANGE)
    old = {p: list(v) for p, v in px.items()}
    for (x, y), now in px.items():
        c0, c1, (a, _, n, m), _ = old[x ^ 15, y ^ 15]
        mine = now[2]
        now[0] = c0[1], c0[2], c0[0], c0[3]
        now[1] = c1[1] + 1, c1[0] + 2, c1[3] + 3, c1[2] + 4
        now[2] = a[::-1], mine[1], n, (m[1], mine[3][1])
    draw(show, (0, 0, 64, 64), 0.7, 0x4001)
    draw(show, (20, 10, 60, 37), 0.25, 0x5002)
    draw(plain, (25, 0, 33, 64), 0.1, 0, (90, 80, 70, 60), (5, 6, 7, 8))
    s.finish([{p: codes(*v[0]) for p, v in px.items()}, {p: v[1] for p, v in px.items()}],
             ["as_type<uint2>(v.a).x", "as_type<uint2>(v.a).y", "as_type<uint>(v.b)", "v.n", "v.m[0]", "v.m[1]"],
             {p: (*half_words(*a), unpack("<I", pack("<f", b))[0], n, *m) for p, (_, _, (a, b, n, m), _) in px.items()})
    return c


# Alignment, blending and masks. -------------------------------------------------------------------------------------

ALIGNED = """
struct IB { float4 m [[raster_order_group(0)]]; uint n [[raster_order_group(0)]]; };
struct C { float4 x [[color(0)]]; };
struct FO { float4 x [[color(0)]]; IB ib [[imageblock_data]]; };
struct V { float4 x, m; uint n; };
"""
FS_ALIGNED = """
fragment FO @FN@(constant V &v [[buffer(0)]]) { FO o; o.x = v.x; o.ib.m = v.m; o.ib.n = v.n; return o; }
"""
FS_COUNT = """
fragment FO @FN@(IB ib [[imageblock_data]], constant V &v [[buffer(0)]]) {
    FO o; o.x = v.x; o.ib.m = ib.m + v.m; o.ib.n = ib.n * 3u + v.n; return o; }
"""


def aligned():
    c = Case("tile_struct_aligned", "modern", "a struct of a float4 and a uint beside one RGBA16Float attachment, in a pass "
             "that reserves 64 bytes a sample: blended draws and draws of two channels write it; a tile function exchanges "
             "the struct and the colour of opposite threads; more such draws follow")
    s = Pass(c, ALIGNED, [HALF], 16, 64)
    put = s.fragment(FS_ALIGNED)
    add = s.fragment(FS_COUNT, [C.Color(HALF, blend=True, src="One", dst="One")])
    some = s.fragment(FS_COUNT, [C.Color(HALF, mask=8 | 1)])
    px = {}

    def draw(pipeline, rect, x, m, n):
        for p in s.draw(pipeline, rect, f32(*x, *m) + pack("<I12x", n)):
            if pipeline == put:
                px[p] = x, m, n
                continue
            c0, m0, n0 = px[p]
            c1 = tuple(a + b for a, b in zip(c0, x)) if pipeline == add else (x[0], *c0[1:3], x[3])
            px[p] = c1, tuple(a + b for a, b in zip(m0, m)), n0 * 3 + n & 0xffffffff
    draw(put, (0, 0, 64, 64), (1, 2, 3, 4), (0.5, 100000, -3, 7), 11)
    draw(put, (12, 7, 50, 29), (9, 8, 7, 6), (1.25, 2, 70000, 9), 0x40000000)
    draw(add, (0, 11, 40, 64), (0.5, 10, 20, 30), (1, 2, 3, 4), 5)
    draw(some, (22, 0, 64, 40), (-1, 99, 99, -2), (4, 3, 2, 1), 6)
    s.run(TS_ALIGNED)
    old = dict(px)
    for x, y in GRID:
        far, mine = old[x ^ 15, y ^ 15], old[x, y]
        px[x, y] = far[0][::-1], (*far[1][1:], far[1][0]), mine[2] + far[2] & 0xffffffff
    draw(add, (5, 5, 45, 60), (1, 1, 2, 2), (8, 8, 8, 8), 1)
    draw(some, (30, 20, 64, 64), (55, 99, 99, 66), (16, 32, 64, 128), 2)
    s.finish([{p: v[0] for p, v in px.items()}], [f"as_type<uint4>(v.m).{x}" for x in "xyzw"] + ["v.n"],
             {p: (*unpack("<4I", pack("<4f", *m)), n) for p, (_, m, n) in px.items()})
    return c


TS_ALIGNED = f"kernel void @FN@({DATA}, imageblock<C, imageblock_layout_implicit> col, {THREAD}) {{" + """
    ushort2 there = ushort2(15, 15) - lid;
    IB far = *img.data(there);
    C o = col.read(there);
    threadgroup_barrier(mem_flags::mem_threadgroup_imageblock);
    threadgroup_imageblock IB *p = img.data(lid);
    p->m = far.m.yzwx; p->n += far.n;
    o.x = o.x.wzyx;
    col.write(o, lid);
}
"""


# The pass's sample length. ------------------------------------------------------------------------------------------

WORD = """
struct IB { uint n [[raster_order_group(0)]]; };
struct FO { float r [[color(0)]]; float4 x [[color(1)]]; IB ib [[imageblock_data]]; };
struct V { float4 x; uint n; };
"""
FS_WORD = """
fragment FO @FN@(constant V &v [[buffer(0)]]) { FO o; o.r = v.x.w; o.x = v.x; o.ib.n = v.n; return o; }
"""
FS_MEMORY = """
fragment void @FN@(float4 pos [[position]], constant V &v [[buffer(0)]], device uint *out [[buffer(1)]]) {
    out[uint(pos.y) * 64u + uint(pos.x)] = v.n + uint(pos.x); }
"""
TS_WORD = """
struct C { float r [[color(0)]]; float4 x [[color(1)]]; };
""" + f"kernel void @FN@({DATA}, imageblock<C, imageblock_layout_implicit> col, {THREAD}) {{" + """
    ushort2 there = ushort2(31, 31) - lid;
    uint far = img.data(there)->n;
    C o = col.read(there);
    threadgroup_barrier(mem_flags::mem_threadgroup_imageblock);
    img.data(lid)->n = far + 1u;
    o.r = o.x.g; o.x = o.x.brga;
    col.write(o, lid);
}
"""


def lengths():
    c = Case("tile_struct_lengths", "modern", "a pass that sets a sample length of 4 bytes, those of its one colour, with no "
             "struct; then one uint a pixel beside an R8 and a BGRA8 attachment: draws fill it, one stores to memory only, "
             "and a tile function exchanges all of it between opposite threads")
    s = Pass(c, "", [FMT], 32, 4)
    solid = s.fragment(C.FS_CONST)
    color = {}
    for rect, v in (((0, 0, 64, 64), (10, 20, 30, 255)), ((7, 9, 40, 51), (200, 100, 50, 25))):
        color.update((p, v) for p in s.draw(solid, rect, f32(*codes(*v))))
    out = c.buffer(pack("<I", GUARD) * 4096)
    s.run(KEEP, wire.buffer(TILE_STAGE, 0, out))
    s.finish([{p: codes(*v[:3], 153) for p, v in color.items()}])
    c.check_buffer("seen", out, 0, pack("<4096I", *(sum(b << 8 * i for i, b in enumerate(color[p])) for p in GRID)), WORDS)

    s = Pass(c, WORD, ["R8Unorm", FMT], 32, 12)
    fill, memory = s.fragment(FS_WORD), s.fragment(FS_MEMORY)
    px, stored = {}, dict.fromkeys(GRID, GUARD)
    kept = c.buffer(pack("<I", GUARD) * 4096)

    def draw(rect, x, n):
        px.update((p, (x[3], x, n)) for p in s.draw(fill, rect, f32(*codes(*x)) + pack("<I12x", n)))
    draw((0, 0, 64, 64), (11, 22, 33, 44), 0x1000)
    draw((3, 30, 44, 61), (55, 66, 77, 88), 0x2000)
    s.cmds.append(wire.buffer(FRAGMENT, 1, kept))
    for p in s.draw(memory, (13, 2, 58, 48), bytes(16) + pack("<I12x", 0x70000)):
        stored[p] = 0x70000 + p[0]
    draw((25, 14, 64, 35), (99, 110, 121, 132), 0x3000)
    s.run(TS_WORD)
    old = dict(px)
    for x, y in GRID:
        _, v, n = old[x ^ 31, y ^ 31]
        px[x, y] = v[1], (v[2], v[0], v[1], v[3]), n + 1
    draw((40, 40, 50, 50), (5, 6, 7, 8), 0x4000)
    s.finish([{p: (v[0] / 255, 0.0, 0.0, 1.0) for p, v in px.items()}, {p: codes(*v[1]) for p, v in px.items()}],
             ["v.n"], {p: (v[2],) for p, v in px.items()})
    c.check_buffer("stored", kept, 0, pack("<4096I", *(stored[p] for p in GRID)), WORDS)
    return c


CASES = [targets, aligned, lengths]
