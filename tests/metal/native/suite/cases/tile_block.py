"""Probes of explicit imageblocks of several members (`tile.md`), in passes whose fragments and tile functions share them:

  tile_block_deferred   24 bytes in two raster order groups; a function without a barrier resolves them into the colour
  tile_block_layers     four layers of colour and depth, 24 bytes, sorted and blended in a tile function
  tile_block_large      48 bytes, more than a 32x32 tile holds; a function copies the struct of the opposite thread
  tile_block_beside     16 bytes, past a function that waits for its tile and one that does not, neither naming them

The last function of each pass has the struct alone and stores every member, so the buffers show what the earlier ones
left."""
from struct import pack, unpack

from cases.common import *  # noqa: F401,F403
from cases.modern_tile_dispatch import FMT, codes
from cases.tile_kernel import GRID, IMPLICIT, KEEP, WORDS, tile
from cases.tile_local import GUARD
import case as C
import ref
import wire
from wire import TILE_STAGE

COLOR = "struct C { float4 c [[color(0)]]; };\n"
FO = "struct FO { float4 c [[color(0)]]; IB ib [[imageblock_data]]; };\n"
DATA = "imageblock<IB, imageblock_layout_explicit> img"
THREAD = "ushort2 lid [[thread_position_in_threadgroup]], uint2 at [[thread_position_in_grid]]"
BOTH = f"kernel void @FN@({DATA}, imageblock<C, imageblock_layout_implicit> col, {THREAD}"


def store_source(words):
    """The struct's words, each an expression of `v`, to the buffer."""
    lines = "".join(f"    out[at.y * 64u + at.x + {4096 * k}u] = {w};\n" for k, w in enumerate(words))
    return f"kernel void @FN@({DATA}, {THREAD}, device uint *out [[buffer(0)]]) {{\n    IB v = *img.data(lid);\n{lines}}}\n"


class Scene:
    def __init__(self, name, about, struct, words, sample, side=32, chosen=False, memory=0):
        self.c = Case(name, "modern", about)
        self.struct, self.words, self.side = struct, words, side
        self.t = self.c.texture(FMT)
        self.vs = self.c.function(C.VS_POS, "vertex")
        size = {} if chosen else dict(tile_size=(side, side))
        self.cmds = [target_pass(self.t, 64, 64, imageblock_sample_length=sample, threadgroup_memory_length=memory, **size)]
        self.last = tile(self.c, struct + store_source(words))

    def fragment(self, source):
        return self.c.pipeline(self.vs, self.c.function(self.struct + source, "fragment"), [FMT])

    def tile(self, source):
        return tile(self.c, self.struct + source)

    def draw(self, pipeline, rect, data):
        """The pixels the draw covers."""
        pos = self.c.buffer(C.clip_positions(ref.rect_tris(*rect), 64, 64))
        self.cmds += [wire.pipeline(pipeline), wire.buffer(VERTEX, 0, pos), wire.set_bytes(FRAGMENT, 0, data),
                      wire.draw(TRIANGLE, 0, 6)]
        return [(x, y) for x, y in GRID if rect[0] <= x < rect[2] and rect[1] <= y < rect[3]]

    def run(self, pipeline, *more):
        self.cmds += [wire.pipeline(pipeline), *more, wire.dispatch_tile(self.side, self.side)]

    def finish(self, want, color, seen=None):
        """`want`: the words of each pixel's struct at the end; `seen`: a buffer and the words it holds by then."""
        out = self.c.buffer(pack("<I", GUARD) * (4096 * len(self.words)))
        self.run(self.last, wire.buffer(TILE_STAGE, 0, out))
        self.c.commit(self.cmds, wire.end())
        for k in range(len(self.words)):
            self.c.check_buffer(f"word{k}", out, 16384 * k, pack("<4096I", *(want[p][k] for p in GRID)), WORDS)
        if seen:
            self.c.check_buffer("seen", seen[0], 0, pack("<4096I", *(seen[1][p] for p in GRID)), WORDS)
        img = Image(64, 64, None)
        ref.fill_rect(img, 0, 0, 64, 64, lambda x, y: color[x, y])
        self.c.check("color", self.t, FMT, img)
        return self.c


half_words = lambda *v: unpack(f"<{len(v) // 2}I", pack(f"<{len(v)}e", *v))
unorm = lambda *v: sum(b << 8 * i for i, b in enumerate(v))
half = lambda v: unpack("<e", pack("<e", v))[0]
single = lambda v: unpack("<f", pack("<f", v))[0]

# A G-buffer. --------------------------------------------------------------------------------------------------------

GBUFFER = """
struct IB { half4 light [[raster_order_group(0)]]; rgba8unorm<half4> albedo [[raster_order_group(1)]];
            float depth [[raster_order_group(1)]]; uint id [[raster_order_group(1)]]; };
"""
FS_SURFACE = FO + """
struct V { float4 albedo; float depth; uint id; };
fragment FO @FN@(constant V &v [[buffer(0)]]) {
    FO o; o.c = float4(1.0, 0.0, 0.0, 0.2);
    o.ib.light = 0; o.ib.albedo = half4(v.albedo); o.ib.depth = v.depth; o.ib.id = v.id;
    return o;
}
"""
FS_LIGHT = FO + """
fragment FO @FN@(IB ib [[imageblock_data]], constant float4 &v [[buffer(0)]]) {
    FO o; o.ib = ib; o.c = float4(0.0, 0.0, 1.0, 0.4);
    o.ib.light += half4(v) + half4(half(ib.depth), 0, 0, half(ib.id & 7u));
    return o;
}
"""
RESOLVE = COLOR + BOTH + """, device uint *out [[buffer(0)]]) {
    threadgroup_imageblock IB *p = img.data(lid);
    C o = col.read(lid);
    half4 light = p->light;
    uint id = p->id;
    out[at.y * 64u + at.x] = id + uint(p->depth * 1024.0);
    o.c = float4(float(light.x) / 255.0, float(half4(p->albedo).g), float(id & 255u) / 255.0, 1.0 - o.c.a);
    p->light = light.yzwx;
    p->id = id ^ 0x5a5a0000u;
    col.write(o, lid);
}
"""


def deferred():
    s = Scene("tile_block_deferred", "fragments fill a G-buffer of 24 bytes in two raster order groups and add three "
              "overlapping lights to it; a tile function without a barrier resolves it into the colour and changes two "
              "members; another light follows", GBUFFER,
              ["as_type<uint2>(v.light).x", "as_type<uint2>(v.light).y", "pack_float_to_unorm4x8(float4(v.albedo))",
               "as_type<uint>(v.depth)", "v.id"], 32)
    surface, light, resolve = s.fragment(FS_SURFACE), s.fragment(FS_LIGHT), s.tile(RESOLVE)
    px, color = {}, {}
    for rect, albedo, depth, number in (((0, 0, 64, 64), (10, 200, 30, 255), 2.0, 0x10021),
                                        ((5, 3, 47, 39), (90, 17, 111, 128), 3.0, 0x20032),
                                        ((30, 20, 61, 64), (255, 254, 1, 0), 9.0, 0x30043)):
        data = f32(*codes(*albedo)) + pack("<fI8x", depth, number)
        for p in s.draw(surface, rect, data):
            px[p] = [[0, 0, 0, 0], albedo, depth, number]
            color[p] = (1, 0, 0, 51)

    def shine(rect, v):
        for p in s.draw(light, rect, f32(*v)):
            now = px[p]
            now[0] = [a + b for a, b in zip(now[0], (v[0] + now[2], v[1], v[2], v[3] + (now[3] & 7)))]
            color[p] = (0, 0, 255, 102)
    for rect, v in (((0, 0, 40, 64), (20, 3, 40, 5)), ((10, 8, 64, 50), (31, 60, 7, 8)), ((24, 0, 33, 64), (9, 100, 11, 12))):
        shine(rect, v)
    out = s.c.buffer(pack("<I", GUARD) * 4096)
    s.run(resolve, wire.buffer(TILE_STAGE, 0, out))
    seen = {p: number + int(depth * 1024) for p, (_, _, depth, number) in px.items()}
    for p, now in px.items():
        color[p] = (int(now[0][0]), now[1][1], now[3] & 255, 255 - color[p][3])
        now[0], now[3] = now[0][1:] + now[0][:1], now[3] ^ 0x5a5a0000
    shine((12, 28, 52, 36), (1, 2, 3, 4))
    return s.finish({p: (*half_words(*v), unorm(*a), unpack("<I", pack("<f", d))[0], n) for p, (v, a, d, n) in px.items()},
                    {p: codes(*v) for p, v in color.items()}, seen=(out, seen))


# Order-independent transparency. ------------------------------------------------------------------------------------

LAYERS = """
struct IB { rgba8unorm<half4> c [[raster_order_group(0)]] [4]; half d [[raster_order_group(0)]] [4]; };
"""
TS_EMPTY = f"kernel void @FN@({DATA}, {THREAD}) {{" + """
    threadgroup_imageblock IB *p = img.data(lid);
    for (ushort i = 0; i < 4; i++) { p->c[i] = half4(0); p->d[i] = 1000; }
}
"""
FS_LAYER = """
struct FI { IB ib [[imageblock_data]]; };
struct V { float4 c; float d; };
fragment FI @FN@(IB ib [[imageblock_data]], constant V &v [[buffer(0)]]) {
    FI o; o.ib = ib;
    ushort k = 0;
    for (ushort i = 1; i < 4; i++) if (o.ib.d[i] > o.ib.d[k]) k = i;
    if (half(v.d) < o.ib.d[k]) { o.ib.d[k] = half(v.d); o.ib.c[k] = half4(v.c); }
    return o;
}
"""
TS_BLEND = COLOR + BOTH + """) {
    threadgroup_imageblock IB *p = img.data(lid);
    ushort order[4] = {0, 1, 2, 3};
    for (ushort i = 1; i < 4; i++)
        for (ushort k = i; k > 0 && p->d[order[k]] > p->d[order[k - 1]]; k--) {
            ushort t = order[k]; order[k] = order[k - 1]; order[k - 1] = t;
        }
    C o = col.read(lid);
    float3 c = o.c.rgb;
    for (ushort i = 0; i < 4; i++) { float4 s = float4(half4(p->c[order[i]])); c = s.rgb * s.a + c * (1.0 - s.a); }
    p->d[order[3]] = -1;
    o.c = float4(c, 1.0);
    col.write(o, lid);
}
"""


def layers():
    s = Scene("tile_block_layers", "a tile function empties four layers of colour and depth, 24 bytes a pixel; six "
              "overlapping draws that write no colour each take the farthest layer they are in front of; a tile "
              "function sorts the layers and blends them over the pass's clear colour, and marks the nearest. The app leaves "
              "the tile's size to Metal", LAYERS,
              [f"pack_float_to_unorm4x8(float4(v.c[{i}]))" for i in range(4)] + [f"as_type<uint2>(half4(v.d[0], v.d[1], v.d[2], v.d[3])).{x}" for x in "xy"],
              32, chosen=True)
    empty, layer, blend = s.tile(TS_EMPTY), s.fragment(FS_LAYER), s.tile(TS_BLEND)
    s.run(empty)
    px = {p: ([(0, 0, 0, 0)] * 4, [1000.0] * 4) for p in GRID}
    for rect, col, d in (((0, 0, 40, 64), (200, 10, 90, 128), 5.0), ((8, 4, 64, 60), (20, 210, 100, 64), 3.0),
                         ((16, 10, 50, 40), (30, 40, 220, 200), 8.0), ((20, 0, 60, 33), (250, 240, 10, 100), 1.5),
                         ((22, 12, 64, 64), (90, 90, 160, 30), 4.0), ((0, 20, 45, 31), (0, 255, 255, 180), 2.0)):
        for p in s.draw(layer, rect, f32(*codes(*col)) + pack("<f12x", d)):
            c, depths = map(list, px[p])
            k = max(range(4), key=lambda i: (depths[i], -i))
            if d < depths[k]:
                depths[k], c[k] = d, col
            px[p] = c, depths
    s.run(blend)
    color = {}
    for p, (c, depths) in px.items():
        order = sorted(range(4), key=lambda i: (-depths[i], i))
        # As compiled (applegpu-nt 27.3, g17s): normflt unpacks a layer to halves, which one f32mul and one f32fma blend.
        now = CLEAR[:3]
        for i in order:
            *rgb, a = (half(v / 255) for v in c[i])
            now = [single(b * single(1 - a) + single(v * a)) for v, b in zip(rgb, now)]
        depths[order[3]] = -1.0
        color[p] = (*now, 1.0)
    return s.finish({p: (*(unorm(*v) for v in c), *half_words(*d)) for p, (c, d) in px.items()}, color)


# More than a 32x32 tile holds. --------------------------------------------------------------------------------------

LARGE = "\nstruct IB { uint a [[raster_order_group(0)]] [8]; half4 h [[raster_order_group(0)]]; float f [[raster_order_group(0)]] [2]; };\n"
FS_LARGE = FO + """
fragment FO @FN@(float4 pos [[position]], constant uint &v [[buffer(0)]]) {
    uint n = v + uint(pos.x) + uint(pos.y) * 256u;
    FO o; o.c = float4(0.0, float(v >> 24) / 255.0, 0.0, 1.0);
    for (uint i = 0; i < 8; i++) o.ib.a[i] = n + i * 0x10000u;
    o.ib.h = half4(half(n & 63u), half(v >> 24), 3, -4);
    o.ib.f[0] = float(n & 0xffffu); o.ib.f[1] = 0.5;
    return o;
}
"""
FS_CHANGE = FO + """
fragment FO @FN@(IB ib [[imageblock_data]], constant uint &v [[buffer(0)]]) {
    FO o; o.ib = ib; o.c = float4(float(ib.a[2] & 63u) / 255.0, 0.0, 0.0, 1.0);
    o.ib.a[5] = ib.a[6] + v; o.ib.f[1] += ib.f[0];
    return o;
}
"""
TS_LARGE = COLOR + BOTH + """) {
    IB far = *img.data(ushort2(15, 15) - lid);
    threadgroup_barrier(mem_flags::mem_threadgroup_imageblock);
    threadgroup_imageblock IB *p = img.data(lid);
    p->a[lid.x & 7] = far.a[lid.y & 7];
    p->h = far.h.wzyx;
    if (lid.x < 5) p->f[0] = far.f[0];
    C o; o.c = float4(float(far.a[0] & 63u), float(far.h.y), float(far.a[7] >> 16 & 255u), 255.0) / 255.0;
    col.write(o, lid);
}
"""


def large():
    s = Scene("tile_block_large", "fragments fill 48 bytes a pixel; a tile function copies the struct of the opposite "
              "thread, waits, and stores parts of it to its own pixel and to the colour; a draw reads and changes the "
              "struct. The app leaves the tile's size to Metal, and 32x32 pixels do not fit", LARGE,
              [f"v.a[{i}]" for i in range(8)] + ["as_type<uint2>(v.h).x", "as_type<uint2>(v.h).y"]
              + [f"as_type<uint>(v.f[{i}])" for i in range(2)], 56, side=16, chosen=True)
    fill, change, swap = s.fragment(FS_LARGE), s.fragment(FS_CHANGE), s.tile(TS_LARGE)
    px, color = {}, {}
    for rect, v in (((0, 0, 64, 64), 0x11000000), ((7, 5, 42, 51), 0x22000000), ((20, 30, 64, 44), 0x73000000)):
        for x, y in s.draw(fill, rect, u32(v)):
            n = v + x + y * 256
            px[x, y] = [n + i * 0x10000 for i in range(8)], [n & 63, v >> 24, 3, -4], [float(n & 0xffff), 0.5]
    s.run(swap)
    old, px = px, {}
    for x, y in GRID:
        i, j, far = x % 16, y % 16, old[x ^ 15, y ^ 15]
        a, _, f = old[x, y]
        a, f = list(a), list(f)
        a[i & 7] = far[0][j & 7]
        if i < 5:
            f[0] = far[2][0]
        px[x, y] = a, far[1][::-1], f
        color[x, y] = (far[0][0] & 63, far[1][1], far[0][7] >> 16 & 255, 255)
    for p in s.draw(change, (3, 9, 60, 35), u32(1000)):
        a, _, f = px[p]
        color[p] = (a[2] & 63, 0, 0, 255)
        a[5] = a[6] + 1000
        f[1] += f[0]
    return s.finish({p: (*a, *half_words(*h), *unpack("<2I", pack("<2f", *f))) for p, (a, h, f) in px.items()},
                    {p: codes(*v) for p, v in color.items()})


# Functions that do not name the struct. -----------------------------------------------------------------------------

PAIR = "\nstruct IB { half4 a [[raster_order_group(0)]]; float b [[raster_order_group(0)]]; };\n"
FS_PAIR = FO + """
fragment FO @FN@(constant float4 *v [[buffer(0)]]) {
    FO o; o.c = v[1]; o.ib.a = half4(v[0]); o.ib.b = v[0].x * 3.0; return o; }
"""
FS_SHOW = FO + """
fragment FO @FN@(IB ib [[imageblock_data]]) {
    FO o; o.c = float4(float(ib.a.x) / 255.0, ib.b / 255.0, 0.0, 1.0); o.ib.a = ib.a.wzyx; o.ib.b = ib.b + 0.25; return o; }
"""
TURN = IMPLICIT + """                 threadgroup uint *part [[threadgroup(0)]]) {
    uint2 p = uint2(lid);
    part[p.y * 32u + p.x] = pack_float_to_unorm4x8(img.read(lid).color);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    IB o; o.color = unpack_unorm4x8_to_float(part[1023u - p.y * 32u - p.x]).gbra;
    img.write(o, lid);
}
"""


def beside():
    s = Scene("tile_block_beside", "fragments set 16 bytes and the colour; a tile function that waits for its tile turns "
              "the colours round, one that does not wait stores and changes them, and neither names the 16 bytes; a draw "
              "shows and changes them", PAIR,
              ["as_type<uint2>(v.a).x", "as_type<uint2>(v.a).y", "as_type<uint>(v.b)"], 24, memory=4096)
    put, show = s.fragment(FS_PAIR), s.fragment(FS_SHOW)
    turn, keep = tile(s.c, TURN), tile(s.c, KEEP)
    px, color = {}, {}
    for rect, v, col in (((0, 0, 64, 64), (7, 1.5, -2, 40), (10, 60, 130, 255)), ((3, 9, 50, 41), (21, 0.25, 6, -8), (200, 150, 20, 255)),
                         ((28, 17, 64, 64), (55, 100, -0.5, 9), (33, 44, 55, 102))):
        for p in s.draw(put, rect, f32(*v) + f32(*codes(*col))):
            px[p], color[p] = (list(v), v[0] * 3.0), col
    s.run(turn, wire.threadgroup_memory(TILE_STAGE, 0, 4096))
    color = {(x, y): (lambda r, g, b, a: (g, b, r, a))(*color[x ^ 31, y ^ 31]) for x, y in GRID}
    out = s.c.buffer(pack("<I", GUARD) * 4096)
    s.run(keep, wire.buffer(TILE_STAGE, 0, out))
    seen = {p: unorm(*v) for p, v in color.items()}
    color = {p: (*v[:3], 153) for p, v in color.items()}
    for p in s.draw(show, (10, 0, 37, 64), bytes(4)):
        a, b = px[p]
        color[p] = (int(a[0]), int(b), 0, 255)
        px[p] = a[::-1], b + 0.25
    return s.finish({p: (*half_words(*a), *unpack("<I", pack("<f", b))) for p, (a, b) in px.items()},
                    {p: codes(*v) for p, v in color.items()}, seen=(out, seen))


CASES = [deferred, layers, large, beside]
