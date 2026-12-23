"""Tile functions in passes with several samples a pixel (`tile.md`, "Several samples a pixel"). Such a function runs once for
each pixel and names the samples it means. Each case comes with 2 and 4 samples, whose tiles are 32x32 and 32x16. The functions that do
not wait for their tile would run as draws, some threads twice: these pipelines are refused by name (refused.sh). Their expected values
are those of a driver that runs each thread once.

  tile_samples_resolve   the application's own resolve: every sample of two attachments read, the pass resolves the result
  tile_samples_each      every sample gets another one's colour, between draws with partial coverage and a depth test
  tile_samples_masks     writes to some of the samples: a constant mask, one from a buffer, and one for each pixel
  tile_samples_plain     a read and a write that name no sample: both mean sample 0
  tile_samples_colors    the colours of a pixel and the samples each of them covers, of pixels an edge cuts
  tile_samples_store     every sample stored to a buffer
  tile_samples_index     each thread of a tile has an index of its own
  tile_samples_edges     what samples past the edge of a 47x29 pass hold: the clear value

Then functions that wait for their whole tile, so each runs as a kernel between two halves of its pass:

  tile_samples_wait_resolve, _each, _masks, _plain, _edges   the functions above with a barrier
  tile_samples_wait_resolve_refused   that function where the driver keeps more than 8 bytes a sample in memory once the pass was
                                      interrupted: refused by name on those chips (refused.sh)
  tile_samples_wait_swap   the threads of a tile exchange every sample through threadgroup memory
  tile_samples_wait_lights a list for each tile, which draws with partial coverage read (tile_read.py); also with the
                           16x16 tiles that Apple's forward plus sample names

A last pass shows every sample by itself, except where the pass resolves; all values are exact."""
from fractions import Fraction as Fr
from struct import pack

from cases.common import *  # noqa: F401,F403
from cases.modern_tile_dispatch import FMT, codes
from cases.tile_read import FILL, FS_BARE, FS_LIST, source as placed
from formats import DEPTH
import case as C
import ref
import wire
from wire import TILE_STAGE

# The refusal of a tile function that would run as a draw in a multisampled pass.
DRAWN = "a tile function without a threadgroup barrier or threadgroup memory in a pass with several samples a pixel"

HALF, DEEP = "RGBA16Float", "Depth32Float"
X = Fr(1, 16)
TILES = {2: (32, 32), 4: (32, 16)}
IB = """
struct IB { float4 color [[color(0)]]; };
kernel void @FN@(imageblock<IB, imageblock_layout_implicit> img, ushort2 lid [[thread_position_in_threadgroup]],
"""
# Every sample of every pixel its own value, in whole numbers.
FS_SEED = """
struct O { float4 c [[color(0)]]; };
fragment O @FN@(float4 at [[position]], uint s [[sample_id]]) {
    uint2 p = uint2(at.xy);
    O o; o.c = float4(float(p.x), float(p.y), float(16u * s + 1u), float((p.x * 7u + p.y * 13u) % 61u + 64u * s)) / @ONE@;
    return o; }
"""
FS_SHOW = """
fragment float4 @FN@(float4 at [[position]], texture2d_ms<float> t [[texture(0)]]) {
    uint2 p = uint2(at.xy); return rint(t.read(p / uint2(@N@u, 1u), p.x % @N@u) * @ONE@); }
"""


def named(what, wait):
    return f"wait_{what}" if wait else what


def one(fmt):
    return 255.0 if fmt.endswith("8Unorm") else 1.0


def seed(x, y, s):
    return float(x), float(y), float(16 * s + 1), float((x * 7 + y * 13) % 61 + 64 * s)


class Scene:
    """A pass over a multisampled texture, every sample of every pixel modelled, and the pass that shows them."""

    def __init__(self, what, n, about, fmt=FMT, w=64, h=48):
        self.c, self.n, self.fmt, self.w, self.h = Case(f"tile_samples_{what}_{n}x", "modern", about, w=w, h=h), n, fmt, w, h
        self.ms, self.vs = self.c.texture(fmt, samples=n), self.c.function(C.VS_POS, "vertex")
        self.rects, self.px = [(0, 0, w, h)], [[[seed(x, y, s) for s in range(n)] for x in range(w)] for y in range(h)]
        self.seed = self.pipeline(FS_SEED.replace("@ONE@", str(one(fmt))))

    def pipeline(self, fs, colors=None, depth=0):
        return self.c.pipeline(self.vs, self.c.function(fs, "fragment"), colors or [self.fmt], depth, 0, self.n)

    def tile(self, source, formats=None, wait=False):
        c, formats = self.c, formats or [self.fmt]
        barrier = "threadgroup_barrier(mem_flags::mem_threadgroup_imageblock);" if wait else ""
        fn = c.function(source.replace("@N@", str(self.n)).replace("@WAIT@", barrier), "tile")
        c.apple("tile_render", tile_function=fn, color_attachments=[{"pixel_format": f} for f in formats],
                raster_sample_count=self.n, threadgroup_size_matches_tile_size=True)
        return c.tile_pipeline(fn, formats, samples=self.n)

    def rect(self, x0, y0, x1, y1, z=0.0):
        """A draw of the rectangle; its corners lie on odd sixteenths of a pixel, so no sample is on an edge."""
        self.rects.append((x0, y0, x1, y1, z))
        return wire.draw(TRIANGLE, 6 * (len(self.rects) - 1), 6)

    def covered(self, k):
        """(x, y, sample) of each sample rectangle k covers."""
        x0, y0, x1, y1 = self.rects[k][:4]
        for y in range(self.h):
            for x in range(self.w):
                for s, (dx, dy) in enumerate(ref.SAMPLES[self.n]):
                    if x0 < x + dx < x1 and y0 < y + dy < y1:
                        yield x, y, s

    def vertices(self):
        return self.c.buffer(b"".join(clip_positions([(float(x), float(y), *(r[4:] or (0.0,))) for x, y in ref.rect_tris(*r[:4])],
                                                     self.w, self.h) for r in self.rects))

    def begin(self, extra=(), resolve=0, depth=None, **tile):
        store = wire.RESOLVE if resolve else wire.STORE
        return wire.render_pass([Attachment(self.ms, clear=BLACK, resolve=resolve, store=store), *extra], self.w, self.h,
                                depth=depth, samples=self.n, **tile)

    def dispatch(self, pid, size=None):
        return [wire.pipeline(pid), wire.dispatch_tile(*size or TILES[self.n])]

    def show(self, steps):
        """Commit the pass's steps, then show and check every sample."""
        c, n, w, h = self.c, self.n, self.w, self.h
        p = c.pipeline(self.vs, c.function(FS_SHOW.replace("@N@", str(n)).replace("@ONE@", str(one(self.fmt))), "fragment"), ["RGBA32Float"])
        to, vb = c.texture("RGBA32Float", w=n * w, h=h), self.vertices()
        c.commit(steps(vb), wire.render_pass([Attachment(to, clear=BLACK)], n * w, h), wire.pipeline(p), wire.buffer(VERTEX, 0, vb),
                 wire.texture(FRAGMENT, 0, self.ms), wire.draw(TRIANGLE, 0, 6), wire.end())
        img = Image(n * w, h, None)
        for y in range(h):
            for x in range(w):
                for s in range(n):
                    img[n * x + s, y] = self.px[y][x][s]
        c.check("samples", to, "RGBA32Float", img)
        return c


# The application's own resolve ----------------------------------------------------------------------------------------

TS_RESOLVE = """
struct IB { float4 color [[color(0)]]; half4 more [[color(1)]]; };
kernel void @FN@(imageblock<IB, imageblock_layout_implicit> img, ushort2 lid [[thread_position_in_threadgroup]]) {
    float4 sum = 0.0; float4 more = 0.0;
    for (ushort s = 0; s < img.get_num_samples(); s++) {
        IB v = img.read(lid, s, imageblock_data_rate::sample);
        sum += rint(v.color * 255.0) * float(s + 1); more += float4(v.more) * float(img.get_num_samples() - s); }
    @WAIT@
    IB o; o.color = rint(sum / 16.0) / 255.0; o.more = half4(more);
    img.write(o, lid, ushort((1 << img.get_num_samples()) - 1));
}
"""
FS_BOTH = """
struct O { float4 c [[color(0)]]; half4 more [[color(1)]]; };
fragment O @FN@(float4 at [[position]], uint s [[sample_id]], constant uint &k [[buffer(0)]]) {
    uint2 p = uint2(at.xy) + k;
    O o; o.c = float4(float(p.x), float(p.y), float(16u * s + 1u), float(16u * (p.x % 8u) + s)) / 255.0;
    o.more = half4(half(s), half(p.x + s), half(p.y), 1.0h); return o; }
"""


def resolve(n, wait=False, refused=False):
    v = Scene(named("resolve", wait) + "_refused" * refused, n, "a tile function reads every sample of two attachments and writes one "
              "result to all of them, which the pass then resolves" + ": refused, never an answer" * refused)
    c, w, h = v.c, v.w, v.h
    if refused:
        c.refused = "the pass keeps its colours in memory, not in the tile"
    both = [FMT, HALF]
    p, t = v.pipeline(FS_BOTH, both), v.tile(TS_RESOLVE, both, wait)
    more, out, out2 = c.texture(HALF, samples=n), c.texture(FMT), c.texture(HALF)
    draw = v.rect(5 + 3 * X, 4 + 7 * X, 50 + 5 * X, 41 + 9 * X)
    c.commit(v.begin([Attachment(more, clear=BLACK, resolve=out2, store=wire.RESOLVE)], out), wire.pipeline(p),
             wire.buffer(VERTEX, 0, v.vertices()), wire.set_bytes(FRAGMENT, 0, u32(0)), wire.draw(TRIANGLE, 0, 6),
             wire.set_bytes(FRAGMENT, 0, u32(9)), draw, v.dispatch(t), wire.end())

    def value(x, y, s, k):
        x, y = x + k, y + k
        return (x, y, 16 * s + 1, 16 * (x % 8) + s), (s, x + s, y, 1)
    at = {(x, y, s): value(x, y, s, 0) for y in range(h) for x in range(w) for s in range(n)}
    at.update({(x, y, s): value(x, y, s, 9) for x, y, s in v.covered(1)})
    a, b = Image(w, h, None), Image(w, h, None)
    for y in range(h):
        for x in range(w):
            colour = [sum(at[x, y, s][0][i] * (s + 1) for s in range(n)) for i in range(4)]
            # rint() of a half goes to the even number, as round() does.
            a[x, y] = codes(*(min(round(q / 16), 255) for q in colour))
            b[x, y] = tuple(float(sum(at[x, y, s][1][i] * (n - s) for s in range(n))) for i in range(4))
    c.check("color", out, FMT, a)
    c.check("half", out2, HALF, b)
    return c


# Every sample by itself -----------------------------------------------------------------------------------------------

TS_EACH = IB + """                 constant float4 &add [[buffer(0)]]) {
    float4 v[@N@];
    for (ushort s = 0; s < @N@; s++) v[s] = img.read(lid, s, imageblock_data_rate::sample).color;
    @WAIT@
    for (ushort s = 0; s < @N@; s++) { IB o; o.color = v[@N@ - 1 - s].gbra + add; img.write(o, lid, ushort(1u << s)); }
}
"""


def each(n, wait=False):
    v = Scene(named("each", wait), n, "a tile function gives every sample the colour of the opposite one, its channels turned; then a depth tested "
              "draw with partial coverage, the function again and one more draw", HALF)
    c, w, h = v.c, v.w, v.h
    d32 = DEPTH[DEEP]
    seeded, flat = v.pipeline(FS_SEED.replace("@ONE@", "1.0"), depth=d32), v.pipeline(C.FS_CONST, depth=d32)
    # A tile function names no depth attachment: Metal gives its pipeline none.
    t = v.tile(TS_EACH, wait=wait)
    zs = c.texture(DEEP, samples=n, usage=wire.RENDER_TARGET)
    write, less = c.depth_stencil("Always", True), c.depth_stencil("Less", True)
    near = v.rect(8 + 3 * X, 6 + 5 * X, 30 + 9 * X, 40 + 7 * X, 0.25)
    far = v.rect(16 + 5 * X, 12 + X, 52 + 11 * X, 33 + 3 * X, 0.5)
    last = v.rect(20 + 7 * X, 3 + 9 * X, 60 + 5 * X, 20 + 13 * X, 0.125)
    cols = [(200.0, 201.0, 202.0, 203.0), (210.0, 211.0, 212.0, 213.0), (220.0, 221.0, 222.0, 223.0)]
    adds = [(1.0, 2.0, 3.0, 4.0), (5.0, 6.0, 7.0, 8.0)]

    def turn(add):
        for row in v.px:
            for x, px in enumerate(row):
                row[x] = [tuple(px[n - 1 - s][(i + 1) % 3 if i < 3 else 3] + add[i] for i in range(4)) for s in range(n)]
    depth = {(x, y, s): 0.9 for y in range(h) for x in range(w) for s in range(n)}

    def draw(k, z, col):
        for x, y, s in v.covered(k):
            if z < depth[x, y, s]:
                depth[x, y, s], v.px[y][x][s] = z, col
    v.rects[0] = (0, 0, w, h, 0.9)
    draw(1, 0.25, cols[0])
    turn(adds[0])
    draw(2, 0.5, cols[1])
    turn(adds[1])
    draw(3, 0.125, cols[2])

    def steps(vb):
        put = lambda i: [wire.pipeline(flat), wire.set_bytes(FRAGMENT, 0, f32(*cols[i]))]
        run = lambda i: [wire.set_bytes(TILE_STAGE, 0, f32(*adds[i])), v.dispatch(t)]
        return [v.begin(depth=Attachment(zs, clear=(1.0, 0, 0, 0), store=wire.STORE_DONT_CARE)), wire.buffer(VERTEX, 0, vb),
                wire.dss(write), wire.pipeline(seeded), wire.draw(TRIANGLE, 0, 6), wire.dss(less), put(0), near, run(0), put(1),
                far, run(1), put(2), last, wire.end()]
    return v.show(steps)


# Some of the samples --------------------------------------------------------------------------------------------------

TS_MASKS = IB + """                 uint2 at [[thread_position_in_grid]], constant uint &m [[buffer(0)]]) {
    IB o;
    @WAIT@
    if (at.y < 16u) { o.color = float4(11, 12, 13, 14) / 255.0; img.write(o, lid, ushort(2)); }
    else if (at.y < 32u) { o.color = float4(21, 22, 23, 24) / 255.0; img.write(o, lid, ushort(m)); }
    else { o.color = float4(31, 32, 33, 34) / 255.0; img.write(o, lid, ushort(at.x & ((1u << @N@) - 1u))); }
}
"""


def masks(n, wait=False):
    v = Scene(named("masks", wait), n, "a tile function writes one sample, those of a mask from a buffer, and those that a pixel's place names; "
              "the others keep their colours")
    t = v.tile(TS_MASKS, wait=wait)
    m = 0b1001 if n == 4 else 0b01
    for y, row in enumerate(v.px):
        for x, px in enumerate(row):
            mask, base = ((2, 10) if y < 16 else (m, 20) if y < 32 else (x & (1 << n) - 1, 30))
            row[x] = [tuple(base + i + 1.0 for i in range(4)) if mask >> s & 1 else px[s] for s in range(n)]
    return v.show(lambda vb: [v.begin(), wire.buffer(VERTEX, 0, vb), wire.pipeline(v.seed), wire.draw(TRIANGLE, 0, 6),
                              wire.set_bytes(TILE_STAGE, 0, u32(m)), v.dispatch(t), wire.end()])


TS_PLAIN = IB + """                 uint2 at [[thread_position_in_grid]]) {
    float4 v = rint(img.read(lid).color * 255.0);
    @WAIT@
    // Every other column keeps all its samples.
    if (at.x & 1u) return;
    IB o; o.color = (v.gbra + float4(1, 2, 3, 4)) / 255.0; img.write(o, lid);
}
"""


def plain(n, wait=False):
    v = Scene(named("plain", wait), n, "a tile function reads and writes the pixels of every other column and names no sample: both mean "
              "sample 0, and the others keep their colours")
    flat, t = v.pipeline(C.FS_CONST), v.tile(TS_PLAIN, wait=wait)
    draw, col = v.rect(7 + 5 * X, 5 + 3 * X, 49 + 9 * X, 37 + 11 * X), (90.0, 80.0, 70.0, 60.0)
    for x, y, s in v.covered(1):
        v.px[y][x][s] = col
    for row in v.px:
        for x in range(0, v.w, 2):
            r, g, b, a = row[x][0]
            row[x] = [(g + 1, b + 2, r + 3, a + 4), *row[x][1:]]
    return v.show(lambda vb: [v.begin(), wire.buffer(VERTEX, 0, vb), wire.pipeline(v.seed), wire.draw(TRIANGLE, 0, 6),
                              wire.pipeline(flat), wire.set_bytes(FRAGMENT, 0, f32(*(q / 255 for q in col))), draw,
                              v.dispatch(t), wire.end()])


# The colours of a pixel -----------------------------------------------------------------------------------------------

TS_COLORS = IB + """                 uint2 at [[thread_position_in_grid]]) {
    ushort n = img.get_num_colors(lid), seen = 0, twice = 0; float4 a = 0.0, b = 0.0;
    for (ushort i = 0; i < n; i++) {
        ushort mask = img.get_color_coverage_mask(lid, i);
        twice |= seen & mask; seen |= mask;
        a += rint(img.read(lid, i, imageblock_data_rate::color).color * 255.0) * float(popcount(mask)); }
    for (ushort s = 0; s < @N@; s++) b += rint(img.read(lid, s, imageblock_data_rate::sample).color * 255.0);
    IB o;
    // Every sample is in one colour, the colours are those of the samples, and there are no more of them than samples.
    o.color = float4(float(seen), float(twice), all(a == b) ? 1.0 : 0.0, n >= 1 && n <= @N@ ? 1.0 : 0.0) / 255.0;
    img.write(o, lid, ushort((1 << @N@) - 1));
}
"""


def colors(n):
    v = Scene("colors", n, "a tile function asks for the colours of each pixel and for the samples of each colour: together they are "
              "every sample once, and their colours are the samples'")
    c = v.c
    flat, t = v.pipeline(C.FS_CONST), v.tile(TS_COLORS)
    draws = [v.rect(3 + 3 * X, 2 + 7 * X, 44 + 11 * X, 30 + 13 * X), v.rect(20 + 9 * X, 11 + 5 * X, 61 + X, 45 + 15 * X),
             v.rect(33 + 5 * X, 20 + X, 38 + 3 * X, 47 + 9 * X)]
    v.px = [[[(float((1 << n) - 1), 0.0, 1.0, 1.0)] * n for _ in range(v.w)] for _ in range(v.h)]
    return v.show(lambda vb: [v.begin(), wire.buffer(VERTEX, 0, vb), wire.pipeline(flat)] +
                  [[wire.set_bytes(FRAGMENT, 0, f32(*codes(40 * i + 9, 30, 20 * i, 255))), d] for i, d in enumerate(draws)] +
                  [v.dispatch(t), wire.end()])


# Memory ---------------------------------------------------------------------------------------------------------------

TS_STORE = IB + """                 uint2 at [[thread_position_in_grid]], device uint *out [[buffer(0)]]) {
    for (ushort s = 0; s < @N@; s++)
        out[(at.y * 64u + at.x) * @N@u + s] = pack_float_to_unorm4x8(img.read(lid, s, imageblock_data_rate::sample).color);
}
"""
TS_INDEX = IB + """                 ushort li [[thread_index_in_threadgroup]], uint2 tg [[threadgroup_position_in_grid]],
                 device atomic_uint *out [[buffer(0)]]) {
    atomic_fetch_add_explicit(&out[(tg.y * 2u + tg.x) * @T@u + li], 1u, memory_order_relaxed);
    IB o; o.color = float4(float(img.get_num_samples()), 1.0, 2.0, 3.0) / 255.0; img.write(o, lid, ushort((1 << @N@) - 1));
}
"""


def store(n):
    v = Scene("store", n, "a tile function stores each sample of each pixel of whole tiles to a buffer and writes no colour", h=64)
    c, t = v.c, v.tile(TS_STORE)
    out = c.buffer(bytes([0xa5]) * (4 * 64 * 64 * n + 64))
    words = b"".join(pack("<4B", *(int(q) for q in px)) for row in v.px for p in row for px in p) + bytes([0xa5]) * 64
    v.show(lambda vb: [v.begin(), wire.buffer(VERTEX, 0, vb), wire.pipeline(v.seed), wire.draw(TRIANGLE, 0, 6),
                       wire.buffer(TILE_STAGE, 0, out), v.dispatch(t), wire.end()])
    c.check_buffer("stored", out, 0, words, wire.spec(wire.UNSIGNED, 4, 4, 256))
    return c


def index(n):
    v = Scene("index", n, "each thread counts at its own index in its tile's part of a buffer: every one comes once", h=64)
    size = TILES[n][0] * TILES[n][1]
    c, t = v.c, v.tile(TS_INDEX.replace("@T@", str(size)))
    out = c.buffer(bytes(4 * 64 * 64 + 256))
    v.px = [[[(float(n), 1.0, 2.0, 3.0)] * n for _ in range(64)] for _ in range(64)]
    v.show(lambda vb: [v.begin(), wire.buffer(TILE_STAGE, 0, out), v.dispatch(t), wire.end()])
    c.check_buffer("counts", out, 0, pack("<I", 1) * 4096 + bytes(256), wire.spec(wire.UNSIGNED, 4, 4, 256))
    return c


# Past the edge ---------------------------------------------------------------------------------------------------------

# The source is colour 1, which each thread writes back as it was; the opposite thread's lands in colour 0. All is read before
# anything is written: what a thread reads back past the edge is not known, and refused there.
TS_EDGES = """
struct IB { float4 color [[color(0)]]; float4 from [[color(1)]]; };
kernel void @FN@(imageblock<IB, imageblock_layout_implicit> img, ushort2 lid [[thread_position_in_threadgroup]]) {
    ushort2 far = ushort2(@SIZE@) - 1 - lid;
    IB o[@N@];
    for (ushort s = 0; s < @N@; s++) {
        o[s] = img.read(lid, s, imageblock_data_rate::sample);
        o[s].color = img.read(far, @N@ - 1 - s, imageblock_data_rate::sample).from.gbra; }
    @WAIT@
    for (ushort s = 0; s < @N@; s++) img.write(o[s], lid, ushort(1u << s));
}
"""
FS_PAIR = """
struct O { float4 c [[color(0)]]; float4 from [[color(1)]]; };
fragment O @FN@(float4 at [[position]], uint s [[sample_id]]) {
    uint2 p = uint2(at.xy);
    O o; o.c = 0.0;
    o.from = float4(float(p.x), float(p.y), float(16u * s + 1u), float((p.x * 7u + p.y * 13u) % 61u + 64u * s)) / 255.0;
    return o; }
"""


def edges(n, wait=False):
    v = Scene(named("edges", wait), n, "each thread of the tiles of a 47x29 pass gets the opposite one's samples, of which some lie "
              "past the edge: they hold the clear value", w=47, h=29)
    c, w, h, (tw, th) = v.c, v.w, v.h, TILES[n]
    both, clear = [FMT, FMT], (40.0, 80.0, 120.0, 255.0)
    # Only a kernel is told the imageblock's size (tile.md).
    size = "img.get_width(), img.get_height()" if wait else f"{tw}, {th}"
    p, t = v.pipeline(FS_PAIR, both), v.tile(TS_EDGES.replace("@SIZE@", size), both, wait)
    more = c.texture(FMT, samples=n)

    def opposite(x, y, s):
        x, y, s = x ^ (tw - 1), y ^ (th - 1), n - 1 - s
        r, g, b, a = seed(x, y, s) if x < w and y < h else clear
        return g, b, r, a
    v.px = [[[opposite(x, y, s) for s in range(n)] for x in range(w)] for y in range(h)]
    extra = Attachment(more, clear=tuple(q / 255 for q in clear), store=wire.STORE)
    return v.show(lambda vb: [v.begin([extra]), wire.buffer(VERTEX, 0, vb), wire.pipeline(p), wire.draw(TRIANGLE, 0, 6),
                              v.dispatch(t), wire.end()])


# Functions that wait ----------------------------------------------------------------------------------------------------

TS_SWAP = IB + """                 threadgroup half4 *part [[threadgroup(0)]]) {
    uint w = img.get_width(), n = w * img.get_height(), i = lid.y * w + lid.x;
    for (ushort s = 0; s < @N@; s++) part[i * @N@u + s] = half4(img.read(lid, s, imageblock_data_rate::sample).color);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (ushort s = 0; s < @N@; s++) {
        IB o; o.color = float4(part[(n - 1u - i) * @N@u + (s ^ 1u)]).gbra; img.write(o, lid, ushort(1u << s)); }
}
"""


def swap(n, wait=True):
    v = Scene("wait_swap", n, "opposite threads of a tile exchange every sample through threadgroup memory, between draws with "
              "partial coverage, twice", HALF, h=64)
    c, (tw, th) = v.c, TILES[n]
    flat, t = v.pipeline(C.FS_CONST), v.tile(TS_SWAP)
    draws = [v.rect(5 + 7 * X, 3 + 5 * X, 41 + 3 * X, 50 + 9 * X), v.rect(21 + X, 13 + 11 * X, 60 + 13 * X, 61 + 3 * X)]
    cols = [(300.0, 301.0, 302.0, 303.0), (400.0, 401.0, 402.0, 403.0)]
    for i, col in enumerate(cols):
        for x, y, s in v.covered(i + 1):
            v.px[y][x][s] = col
        old = v.px
        v.px = [[[tuple(old[y ^ (th - 1)][x ^ (tw - 1)][s ^ 1][k] for k in (1, 2, 0, 3)) for s in range(n)] for x in range(64)]
                for y in range(64)]
    length = 8 * n * tw * th
    return v.show(lambda vb: [v.begin(threadgroup_memory_length=length), wire.buffer(VERTEX, 0, vb), wire.pipeline(v.seed),
                              wire.draw(TRIANGLE, 0, 6), wire.threadgroup_memory(TILE_STAGE, 0, length)] +
                  [[wire.pipeline(flat), wire.set_bytes(FRAGMENT, 0, f32(*col)), d, v.dispatch(t)] for col, d in zip(cols, draws)] +
                  [wire.end()])


def lights(n, wait=True, size=None):
    v = Scene("wait_lights" + ("_small" if size else ""), n, "a tile function makes a list for each tile in threadgroup memory, which two draws "
              "with partial coverage read")
    c, (tw, th) = v.c, size or TILES[n]
    fill = v.tile(placed(FILL))
    p, bare = (v.pipeline(placed(f)) for f in (FS_LIST, FS_BARE))
    draws = [v.rect(3 + 5 * X, 2 + 9 * X, 57 + 7 * X, 45 + 3 * X), v.rect(12 + 11 * X, 7 + 3 * X, 62 + 5 * X, 39 + 13 * X)]
    v.px = [[[(0.0, 0.0, 0.0, 0.0)] * n for _ in range(v.w)] for _ in range(v.h)]
    for i in (0, 1):
        for x, y, s in v.covered(i + 1):
            tx, ty = x // tw, y // th
            count, tag = 2 + tx + ty, 1 + tx + 8 * ty
            total = count * (3 + 2 * tx + ty)
            v.px[y][x][s] = tuple(map(float, (count, total, tag, 255) if i == 0 else (tag, count + 1, total + 2, 255)))
    named_size = {"tile_size": size} if size else {}
    return v.show(lambda vb: [
        v.begin(threadgroup_memory_length=8192, **named_size), wire.buffer(VERTEX, 0, vb),
        wire.threadgroup_memory(TILE_STAGE, 0, 16), wire.threadgroup_memory(TILE_STAGE, 1, 4096, 16),
        wire.set_bytes(TILE_STAGE, 0, u32(0)), v.dispatch(fill, size), wire.pipeline(p), draws[0], wire.pipeline(bare),
        wire.set_bytes(FRAGMENT, 30, f32(*codes(0, 1, 2, 0))), draws[1], wire.end()])


def make(what, n, *more):
    def build():
        c = what(n, *more)
        if not more:
            c.refused = DRAWN
        return c
    build.__name__ = "_".join([what.__name__, *("wait" for _ in more[:1]), *("more" for _ in more[1:]), f"{n}x"])
    return build


CASES = ([make(what, n) for what in (resolve, each, masks, plain, colors, store, index, edges) for n in (2, 4)]
         + [make(what, n, True) for what in (resolve, each, masks, plain, edges, swap, lights) for n in (2, 4)]
         + [make(lights, 4, True, (16, 16)), *(make(resolve, n, True, True) for n in (2, 4))])
