"""Tile functions in layered passes (`tile.md`, "Layered passes"). Such a function runs in every layer of its pass, and
[[render_target_array_index]] says in which.

  tile_layers_colour     between draws that differ in each layer: a function that does not ask for its layer, one that adds
                         its layer's own value, and one that writes a value of its layer without a read
  tile_layers_store      every pixel stored to the layer's part of a buffer, no colour written
  tile_layers_index      each thread counts at its layer's, its tile's and its own place: every one comes once
  tile_layers_one        the same functions in a pass with one layer, which is layer 0
  tile_layers_samples    every sample gets the opposite one's colour and its layer's value, with 2 and 4 samples: refused by name, as
                         tile_samples.py's functions that do not wait

Then functions that wait for their whole tile, so each runs as a kernel between two halves of its pass:

  tile_layers_wait_swap     opposite threads exchange their colours through threadgroup memory
  tile_layers_wait_swap_small   the same with the 16x16 tiles the pass names
  tile_layers_wait_memory   what a tile's memory holds stays there until the next dispatch, in each layer by itself
  tile_layers_wait_edges    a 47x29 pass: the threads past its edge read the clear value in every layer
  tile_layers_wait_samples  tile_layers_samples with a barrier

Every layer of the pass is checked by itself, and all values are exact."""
from struct import pack

from cases.common import *  # noqa: F401,F403
from cases.modern_tile_dispatch import FMT
from cases.tile_samples import DRAWN
import case as C
import ref
import wire
from wire import TILE_STAGE

L = 3
SIDE = 32
MS_ARRAY = 8            # MTLTextureType2DMultisampleArray
TILES = {1: (32, 32), 2: (32, 32), 4: (32, 16)}

VS = """
struct V { float4 pos [[position]]; uint layer [[render_target_array_index]]; uint in [[flat]]; };
vertex V @FN@(uint vid [[vertex_id]], uint iid [[instance_id]], const device float4 *p [[buffer(0)]]) {
    V o; o.pos = p[iid * 6u + vid]; o.layer = iid; o.in = iid; return o; }
"""
# Every sample of every pixel of every layer its own value, in whole numbers.
FS_SEED = """
struct V { float4 pos [[position]]; uint in [[flat]]; };
fragment float4 @FN@(V v [[stage_in]]@SAMPLE@) {
    uint2 p = uint2(v.pos.xy); uint s = @S@;
    return float4(float(p.x), float(p.y), float(40u * v.in + 8u * s + 1u), float((p.x * 7u + p.y * 13u) % 61u + 61u * v.in)) / 255.0; }
"""
FS_LAYER = """
struct V { float4 pos [[position]]; uint in [[flat]]; };
fragment float4 @FN@(V v [[stage_in]], constant float4 *c [[buffer(0)]]) { return c[v.in]; }
"""
FS_SHOW = """
fragment float4 @FN@(float4 at [[position]], texture2d_ms_array<float> t [[texture(0)]]) {
    uint2 p = uint2(at.xy); return rint(t.read(uint2(p.x / @N@u, p.y % @H@u), p.y / @H@u, p.x % @N@u) * 255.0); }
"""
IB = """
struct IB { float4 color [[color(0)]]; };
kernel void @FN@(imageblock<IB, imageblock_layout_implicit> img, ushort2 lid [[thread_position_in_threadgroup]],
"""
LAYER = "                 @T@ layer [[render_target_array_index]], "


def seed(x, y, k, s=0):
    return float(x), float(y), float(40 * k + 8 * s + 1), float((x * 7 + y * 13) % 61 + 61 * k)


class Scene:
    """A pass over `layers` layers, every sample of every pixel modelled, from 0 to 255."""

    def __init__(self, what, about, n=1, w=64, h=48, layers=L):
        self.c, self.n, self.w, self.h, self.layers = Case(f"tile_layers_{what}", "modern", about, w=w, h=h), n, w, h, layers
        kind = dict(ttype=wire.TEX_2D_ARRAY if n == 1 else MS_ARRAY, array=layers) if layers > 1 or n > 1 else {}
        self.to, self.vs = self.c.texture(FMT, samples=n, **kind), self.c.function(VS, "vertex")
        # One rectangle for each layer in each draw.
        self.rects = [(0, 0, w, h)] * layers
        self.px = [[[[seed(x, y, k, s) for s in range(n)] for x in range(w)] for y in range(h)] for k in range(layers)]
        each = (", uint s0 [[sample_id]]", "s0") if n > 1 else ("", "0u")
        self.seeded = self.pipeline(FS_SEED.replace("@SAMPLE@", each[0]).replace("@S@", each[1]))
        self.flat = self.pipeline(FS_LAYER)

    def pipeline(self, fs):
        return self.c.pipeline(self.vs, self.c.function(fs, "fragment"), [FMT], samples=self.n, topo=wire.TOPO_TRIANGLE)

    def tile(self, source, layer="ushort"):
        c, fn = self.c, self.c.function(source.replace("@T@", layer).replace("@N@", str(self.n)), "tile")
        c.apple("tile_render", tile_function=fn, color_attachments=[{"pixel_format": FMT}], raster_sample_count=self.n,
                threadgroup_size_matches_tile_size=True)
        return c.tile_pipeline(fn, [FMT], samples=self.n)

    def begin(self, clear=BLACK, **tile):
        return wire.render_pass([Attachment(self.to, clear=clear)], self.w, self.h, layers=self.layers, samples=self.n, **tile)

    def seeds(self):
        return [wire.pipeline(self.seeded), wire.draw(TRIANGLE, 0, 6, self.layers)]

    def run(self, pid, *bindings, size=None):
        return [wire.pipeline(pid), *bindings, wire.dispatch_tile(*size or TILES[self.n])]

    def draw(self, rects, cols):
        """A draw of one rectangle in each layer, on whole pixels, and what it changes."""
        first = len(self.rects)
        self.rects = self.rects + rects
        for k, (r, col) in enumerate(zip(rects, cols)):
            for y in range(max(r[1], 0), min(r[3], self.h)):
                for x in range(max(r[0], 0), min(r[2], self.w)):
                    self.px[k][y][x] = [tuple(map(float, col))] * self.n
        return [wire.pipeline(self.flat), wire.set_bytes(FRAGMENT, 0, C.float4s([tuple(q / 255 for q in col) for col in cols])),
                wire.draw(TRIANGLE, 6 * first, 6, self.layers)]

    def turn(self, value):
        """Every sample gets value(its colour, x, y, layer, sample)."""
        self.px = [[[[tuple(map(float, value(px[s], x, y, k, s))) for s in range(self.n)] for x, px in enumerate(row)]
                    for y, row in enumerate(rows)] for k, rows in enumerate(self.px)]

    def vertices(self):
        return wire.buffer(VERTEX, 0, self.c.buffer(b"".join(C.clip_positions(ref.rect_tris(*r), self.w, self.h) for r in self.rects)))

    def show(self, begin, *steps):
        """Commit the pass, then check each layer."""
        c, n, w, h = self.c, self.n, self.w, self.h
        c.commit(begin, self.vertices(), *steps, wire.end())
        if n == 1:
            for k in range(self.layers):
                img = Image(w, h, None)
                for y in range(h):
                    for x in range(w):
                        img[x, y] = tuple(q / 255 for q in self.px[k][y][x][0])
                c.check(f"layer{k}", self.to, FMT, img, slice=k)
            return c
        p = c.pipeline(c.function(C.VS_POS, "vertex"),
                       c.function(FS_SHOW.replace("@N@", str(n)).replace("@H@", str(h)), "fragment"), ["RGBA32Float"])
        out, size = c.texture("RGBA32Float", w=n * w, h=self.layers * h), (n * w, self.layers * h)
        vb = c.buffer(C.clip_positions(ref.rect_tris(0, 0, *size), *size))
        c.commit(wire.render_pass([Attachment(out, clear=BLACK)], *size), wire.pipeline(p), wire.buffer(VERTEX, 0, vb),
                 wire.texture(FRAGMENT, 0, self.to), wire.draw(TRIANGLE, 0, 6), wire.end())
        img = Image(*size, None)
        for k in range(self.layers):
            for y in range(h):
                for x in range(w):
                    for s in range(n):
                        img[n * x + s, k * h + y] = self.px[k][y][x][s]
        c.check("samples", out, "RGBA32Float", img)
        return c


def values(layers=L):
    """A value to add for each layer, for a buffer of the function."""
    return C.float4s([(3 + 10 * k, 5 + k, 2 * k, 7 - k) for k in range(layers)])


# Between draws --------------------------------------------------------------------------------------------------------

TS_TURN = IB + """                 uint2 tg [[threadgroup_position_in_grid]]) {
    IB o; o.color = img.read(lid).color.gbra + float4(0, 0, float(tg.x + 2u * tg.y), 0) / 255.0; img.write(o, lid);
}
"""
TS_ADD = IB + LAYER + """constant float4 *add [[buffer(0)]]) {
    IB o; o.color = (rint(img.read(lid).color * 255.0) + add[layer]) / 255.0; img.write(o, lid);
}
"""
TS_OWN = IB + LAYER + """uint2 at [[thread_position_in_grid]]) {
    // Only the upper rows of a layer, further down in each one.
    if (at.y >= 8u + 8u * uint(layer)) return;
    IB o; o.color = float4(float(layer) * 50.0 + 1.0, float(at.x), float(at.y), 255.0) / 255.0; img.write(o, lid);
}
"""


def colour(layers=L, name="colour"):
    v = Scene(name, "draws that differ in each layer, and between them a tile function that turns the channels, one that adds its "
              "layer's value and one that writes a value of its layer to the upper rows" + (", in a pass with one layer" if layers == 1 else ""),
              layers=layers)
    turn, add, own = v.tile(TS_TURN), v.tile(TS_ADD), v.tile(TS_OWN, "uint")
    steps = [v.seeds(), v.run(turn)]
    v.turn(lambda p, x, y, k, s: (p[1], p[2], p[0] + x // SIDE + 2 * (y // SIDE), p[3]))
    steps += [v.draw([(5 + 9 * k, 3 + 4 * k, 40 + 7 * k, 30 + 5 * k) for k in range(layers)],
                     [(60 + 20 * k, 9, 90 - k, 128 + k) for k in range(layers)]),
              v.run(add, wire.set_bytes(TILE_STAGE, 0, values(layers)))]
    v.turn(lambda p, x, y, k, s: (p[0] + 3 + 10 * k, p[1] + 5 + k, p[2] + 2 * k, p[3] + 7 - k))
    steps += [v.draw([(30 - 8 * k, 0, 50 - 8 * k, 48) for k in range(layers)], [(200 + k, 100 + k, 50 + k, 25) for k in range(layers)]),
              v.run(own)]
    v.turn(lambda p, x, y, k, s: (50 * k + 1, x, y, 255) if y < 8 + 8 * k else p)
    steps.append(v.draw([(0, 5 * k, 6, 5 * k + 9) for k in range(layers)], [(k, 2 * k, 3 * k, 4 * k) for k in range(layers)]))
    return v.show(v.begin(), *steps)


def one():
    return colour(1, "one")


# Memory ---------------------------------------------------------------------------------------------------------------

TS_STORE = IB + LAYER + """uint2 at [[thread_position_in_grid]], device uint *out [[buffer(0)]]) {
    out[(uint(layer) * 64u + at.y) * 64u + at.x] = pack_float_to_unorm4x8(img.read(lid).color);
}
"""
TS_INDEX = IB + LAYER + """ushort li [[thread_index_in_threadgroup]], uint2 tg [[threadgroup_position_in_grid]],
                 device atomic_uint *out [[buffer(0)]]) {
    atomic_fetch_add_explicit(&out[((uint(layer) * 2u + tg.y) * 2u + tg.x) * 1024u + li], 1u, memory_order_relaxed);
}
"""


def store():
    v = Scene("store", "a tile function stores each pixel of whole tiles to its layer's part of a buffer and writes no colour", h=64)
    c, t, tail = v.c, v.tile(TS_STORE), bytes([0xa5]) * 64
    out = c.buffer(bytes([0xa5]) * (4 * 64 * 64 * L) + tail)
    words = b"".join(pack("<4B", *map(int, px[0])) for rows in v.px for row in rows for px in row) + tail
    v.show(v.begin(), v.seeds(), v.run(t, wire.buffer(TILE_STAGE, 0, out)))
    c.check_buffer("stored", out, 0, words, wire.spec(wire.UNSIGNED, 4, 4, 256))
    return c


def index():
    v = Scene("index", "each thread counts at its layer's, its tile's and its own place of a buffer: every one comes once", h=64)
    c, t = v.c, v.tile(TS_INDEX)
    out = c.buffer(bytes(4 * 4096 * L + 256))
    v.show(v.begin(), v.seeds(), v.run(t, wire.buffer(TILE_STAGE, 0, out)))
    c.check_buffer("counts", out, 0, pack("<I", 1) * (4096 * L) + bytes(256), wire.spec(wire.UNSIGNED, 4, 4, 256))
    return c


# Samples --------------------------------------------------------------------------------------------------------------

TS_SAMPLES = IB + LAYER + """constant float4 *add [[buffer(0)]]) {
    float4 v[@N@];
    for (ushort s = 0; s < @N@; s++) v[s] = rint(img.read(lid, s, imageblock_data_rate::sample).color * 255.0);
    @WAIT@
    for (ushort s = 0; s < @N@; s++) { IB o; o.color = (v[@N@ - 1 - s] + add[layer]) / 255.0; img.write(o, lid, ushort(1u << s)); }
}
"""


def samples(n, wait=False):
    v = Scene(f"{'wait_' if wait else ''}samples_{n}x", "a tile function gives every sample the colour of the opposite one and adds its layer's "
              "value, between draws that differ in each layer", n)
    v.c.refused = "" if wait else DRAWN
    t = v.tile(TS_SAMPLES.replace("@WAIT@", "threadgroup_barrier(mem_flags::mem_threadgroup_imageblock);" if wait else ""))
    steps = [v.seeds(), v.draw([(3 + 9 * k, 7 + 4 * k, 33 + 9 * k, 25 + 4 * k) for k in range(L)], [(60 + 20 * k, 9, 90, 11 * k) for k in range(L)]),
             v.run(t, wire.set_bytes(TILE_STAGE, 0, values()))]
    old = v.px
    v.turn(lambda p, x, y, k, s: tuple(q + a for q, a in zip(old[k][y][x][n - 1 - s], (3 + 10 * k, 5 + k, 2 * k, 7 - k))))
    steps.append(v.draw([(40 - 9 * k, 0, 44 - 9 * k, 48) for k in range(L)], [(k, 200, 100 + k, 50) for k in range(L)]))
    return v.show(v.begin(), *steps)


# Functions that wait ----------------------------------------------------------------------------------------------------

TS_SWAP = IB + LAYER + """ushort li [[thread_index_in_threadgroup]], threadgroup half4 *part [[threadgroup(0)]]) {
    part[li] = half4(rint(img.read(lid).color * 255.0));
    threadgroup_barrier(mem_flags::mem_threadgroup);
    IB o; o.color = (float4(part[@LAST@u - li]).gbra + float4(0, float(layer), 0, 0)) / 255.0; img.write(o, lid);
}
"""
# The first dispatch keeps a colour of the tile and a tag; the second one shows them, although a draw came between.
TS_MEMORY = IB + LAYER + """ushort li [[thread_index_in_threadgroup]], uint2 tg [[threadgroup_position_in_grid]],
                 constant uint &k [[buffer(0)]], threadgroup uint4 *kept [[threadgroup(0)]], threadgroup uint *tag [[threadgroup(1)]]) {
    if (k == 0u) {
        kept[li] = uint4(rint(img.read(lid).color * 255.0));
        if (li == 0) tag[0] = 1u + layer * 16u + tg.y * 4u + tg.x; }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (k != 0u) {
        IB o; o.color = (float4(kept[li ^ 1u]) * float4(1, 1, 1, 0) + float4(0, 0, 0, float(tag[0]))) / 255.0; img.write(o, lid); }
}
"""
TS_EDGES = IB + LAYER + """ushort2 size [[threads_per_threadgroup]]) {
    float4 v = img.read(size - 1 - lid).color;
    threadgroup_barrier(mem_flags::mem_threadgroup_imageblock);
    IB o; o.color = v.gbra + float4(float(layer), 0, 0, 0) / 255.0; img.write(o, lid);
}
"""


def swap(side=SIDE):
    small = side != SIDE
    v = Scene("wait_swap" + ("_small" if small else ""), "opposite threads of a tile exchange their colours through threadgroup memory in every "
              "layer, between draws that differ in each layer, twice" + (f", in tiles of {side}x{side}" if small else ""), h=64)
    t, last = v.tile(TS_SWAP.replace("@LAST@", str(side * side - 1))), side - 1
    named = {"tile_size": (side, side)} if small else {}
    steps = [v.seeds()]
    for i in (0, 1):
        steps += [v.draw([(4 + 7 * k + 9 * i, 6 + 5 * k, 30 + 8 * k, 44 + 4 * k) for k in range(L)],
                         [(90 + 10 * k + i, 20 * k, 7 + i, 128) for k in range(L)]),
                  v.run(t, wire.threadgroup_memory(TILE_STAGE, 0, 8 * side * side), size=(side, side))]
        old = v.px
        v.turn(lambda p, x, y, k, s: (lambda q: (q[1], q[2] + k, q[0], q[3]))(old[k][y ^ last][x ^ last][0]))
    return v.show(v.begin(threadgroup_memory_length=8 * side * side, **named), *steps)


def swap_small():
    return swap(16)


def memory():
    v = Scene("wait_memory", "a tile function keeps the colours of its tile and a tag in threadgroup memory; after a draw over all of it, a "
              "second dispatch shows them: each layer's own", h=64)
    t = v.tile(TS_MEMORY, "uint")
    places = [wire.threadgroup_memory(TILE_STAGE, 0, 16384), wire.threadgroup_memory(TILE_STAGE, 1, 16, 16384)]
    kept = [[list(row) for row in rows] for rows in v.px]
    steps = [v.seeds(), v.run(t, wire.set_bytes(TILE_STAGE, 0, u32(0)), *places),
             v.draw([(0, 0, 64, 64)] * L, [(9, 9, 9, 9)] * L), v.run(t, wire.set_bytes(TILE_STAGE, 0, u32(1)))]
    v.turn(lambda p, x, y, k, s: (*kept[k][y][x ^ 1][0][:3], 1 + 16 * k + 4 * (y // 32) + x // 32))
    return v.show(v.begin(threadgroup_memory_length=16400), *steps)


def edges():
    v = Scene("wait_edges", "each thread of the tiles of a 47x29 pass gets the opposite one's colour; those past the edge hold the clear "
              "value in every layer", w=47, h=29)
    t, clear = v.tile(TS_EDGES), (40, 80, 120, 255)
    old = v.px

    def far(p, x, y, k, s):
        x, y = x ^ 31, y ^ 31
        r, g, b, a = old[k][y][x][0] if x < v.w and y < v.h else clear
        return g + k, b, r, a
    v.turn(far)
    return v.show(v.begin(tuple(q / 255 for q in clear)), v.seeds(), v.run(t))


def make(n, wait):
    def build():
        return samples(n, wait)
    build.__name__ = f"{'wait_' if wait else ''}samples_{n}x"
    return build


CASES = [colour, store, index, one, *(make(n, False) for n in (2, 4)), swap, swap_small, memory, edges, *(make(n, True) for n in (2, 4))]
