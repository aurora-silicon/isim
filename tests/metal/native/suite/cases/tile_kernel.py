"""Probes of tile functions that run as a kernel between two halves of their pass (`tile.md`), each for one thing the
split must keep:

  tile_kernel_private   an imageblock word fragments wrote, through a function that waits but never names the word
  tile_kernel_marks     four dispatches that each write some pixels, with draws between them
  tile_kernel_loop      barriers in a loop, on 64x48
  tile_kernel_formats   an sRGB and a half-float attachment, of which the function writes one
  tile_kernel_persist   threadgroup memory from one dispatch to the next, with a draw between them
  tile_kernel_small     a threadgroup smaller than the tile
  tile_kernel_depth     a depth and a stencil attachment, tested after the split
  tile_kernel_resolve   barrier-free functions that name the imageblock word and store the colour
  tile_kernel_end       passes that end after the split, with nothing or no visible draw behind it
  tile_kernel_read_back_half, _float   a colour read after the same dispatch wrote it, in eleven formats

Every split function exchanges a value between opposite threads of its tile, so none passes without the barrier."""
from struct import pack

from cases.common import *  # noqa: F401,F403
from cases.modern_tile_dispatch import FMT, FS_IB_SET, IB_N, TS_IB_EXPLICIT, apple_tile, codes
from cases.tile_local import GUARD, exchange_source, seed
import case as C
import ref
import wire
from wire import TILE_STAGE

GRID = [(x, y) for y in range(64) for x in range(64)]
WORDS = wire.spec(wire.UNSIGNED, 4, 4, 256)
IMPLICIT = """
struct IB { float4 color [[color(0)]]; };
kernel void @FN@(imageblock<IB, imageblock_layout_implicit> img, ushort2 lid [[thread_position_in_threadgroup]],
                 ushort li [[thread_index_in_threadgroup]], uint2 tg [[threadgroup_position_in_grid]],
"""


def opposite(x, y):
    """The pixel of the opposite thread of a 32x32 tile."""
    return x ^ 31, y ^ 31


def tile(c, source, formats=(FMT,)):
    fn = c.function(source, "tile")
    c.apple("tile_render", tile_function=fn, color_attachments=[{"pixel_format": f} for f in formats],
            raster_sample_count=1, threadgroup_size_matches_tile_size=True)
    return c.tile_pipeline(fn, list(formats))


# The colour of the opposite thread, its channels turned. ----------------------------------------------------------

SWAP = IMPLICIT + """                 threadgroup float4 *part [[threadgroup(0)]]) {
    part[li] = img.read(lid).color;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    IB o; o.color = part[1023u - li].gbra;
    img.write(o, lid);
}
"""
FS_IB_SHOW = IB_N + """
fragment FO @FN@(IB ib [[imageblock_data]]) {
    FO o; o.ib.n = ib.n * 2u + 1u; o.c = float4(0.0, 0.0, float(ib.n) / 255.0, 1.0); return o; }
"""


def private():
    c = Case("tile_kernel_private", "modern", "fragments set an imageblock word and colour 0; a tile function that "
             "waits for its tile swaps the colours of opposite pixels and never names the word; then a draw over the "
             "right half shows and changes the word, and a tile function stores it")
    t = c.texture(FMT)
    vs = c.function(C.VS_POS, "vertex")
    put, show = (c.pipeline(vs, c.function(f, "fragment"), [FMT]) for f in (FS_IB_SET, FS_IB_SHOW))
    swap, store = tile(c, SWAP), tile(c, TS_IB_EXPLICIT)
    rects = [(0, 0, 64, 64), (0, 0, 48, 40), (16, 24, 64, 60), (32, 0, 64, 64)]
    pos = c.buffer(C.clip_positions([q for r in rects for q in ref.rect_tris(*r)], 64, 64))
    out = c.buffer(pack("<I", GUARD) * 4096)
    values = (33, 77, 150)
    draws = [[wire.set_bytes(FRAGMENT, 0, u32(v)), wire.draw(TRIANGLE, 6 * k, 6)] for k, v in enumerate(values)]
    c.commit(target_pass(t, 64, 64, tile_size=(32, 32), imageblock_sample_length=8, threadgroup_memory_length=16384),
             wire.pipeline(put), wire.buffer(VERTEX, 0, pos), draws, wire.pipeline(swap),
             wire.threadgroup_memory(TILE_STAGE, 0, 16384), wire.dispatch_tile(32, 32), wire.pipeline(show),
             wire.draw(TRIANGLE, 18, 6), wire.pipeline(store), wire.buffer(TILE_STAGE, 0, out),
             wire.dispatch_tile(32, 32), wire.end())
    n = Image(64, 64, 0)
    for r, v in zip(rects, values):
        ref.fill_rect(n, *r, v)
    img = Image(64, 64, None)
    ref.fill_rect(img, 0, 0, 64, 64, lambda x, y: codes(0, 0, n[opposite(x, y)], 255))
    ref.fill_rect(img, *rects[3], lambda x, y: codes(0, 0, n[x, y], 255))
    ref.fill_rect(n, *rects[3], lambda x, y: n[x, y] * 2 + 1)
    c.check_buffer("word", out, 0, pack("<4096I", *(n[p] for p in GRID)), WORDS)
    c.check("color", t, FMT, img)
    return c


# Stores under a condition. ------------------------------------------------------------------------------------------

MARKS = IMPLICIT + """                 constant uint &k [[buffer(0)]], threadgroup uint *part [[threadgroup(0)]]) {
    part[li] = li;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (uint(lid.x + lid.y) % 4u == k) {
        uint v = part[1023u - li];
        IB o; o.color = float4(float(v & 255u) / 255.0, float(v >> 8) / 255.0, float(k + 1u) / 255.0, 1.0);
        img.write(o, lid);
    }
}
"""


def marks():
    c = Case("tile_kernel_marks", "modern", "four dispatches of one tile function in a pass, each writing another "
             "quarter of the pixels after its threads met, with a draw over everything the earlier ones wrote in one "
             "rectangle before each: a pixel a dispatch did not write keeps what it had")
    t = c.texture(FMT)
    p = c.pipeline(c.function(C.VS_POS, "vertex"), c.function(C.FS_CONST, "fragment"), [FMT])
    tp = tile(c, MARKS)
    rects = [(4, 4, 44, 60), (20, 10, 64, 40), (0, 30, 50, 50), (12, 0, 40, 64)]
    cols = [codes(200, 10, 90, 255), codes(20, 210, 100, 255), codes(30, 40, 220, 255), codes(240, 230, 110, 255)]
    pos = c.buffer(C.clip_positions([q for r in rects for q in ref.rect_tris(*r)], 64, 64))
    colors = c.buffer(C.colors_block(cols))
    img, steps = Image(64, 64, CLEAR), []
    for k, (r, col) in enumerate(zip(rects, cols)):
        steps += [wire.pipeline(p), wire.buffer(VERTEX, 0, pos), wire.buffer(FRAGMENT, 0, colors, 256 * k),
                  wire.draw(TRIANGLE, 6 * k, 6), wire.pipeline(tp), wire.set_bytes(TILE_STAGE, 0, u32(k)),
                  wire.threadgroup_memory(TILE_STAGE, 0, 4096), wire.dispatch_tile(32, 32)]
        ref.fill_rect(img, *r, col)

        def wrote(x, y, k=k):
            v = 1023 - (y % 32 * 32 + x % 32)
            return codes(v & 255, v >> 8, k + 1, 255) if (x % 32 + y % 32) % 4 == k else img[x, y]
        ref.fill_rect(img, 0, 0, 64, 64, wrote)
    c.commit(target_pass(t, 64, 64, tile_size=(32, 32), threadgroup_memory_length=4096), steps, wire.end())
    c.check("color", t, FMT, img)
    return c


# Barriers in a loop. ------------------------------------------------------------------------------------------------

LOOP = IMPLICIT + """                 constant uint &n [[buffer(0)]], device uint *out [[buffer(1)]],
                 threadgroup uint *part [[threadgroup(0)]]) {
    part[li] = 0x10000u + ((tg.y * 256u + tg.x) << 20) + li;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    uint v = 0;
    for (uint i = 0; i < n; i++) {
        v = part[(li + 97u) & 1023u];
        threadgroup_barrier(mem_flags::mem_threadgroup);
        part[li] = v;
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    uint2 p = tg * 32u + uint2(lid);
    out[p.y * 64u + p.x] = v;
    IB o; o.color = float4(float(v & 255u) / 255.0, float((v >> 8) & 3u) / 255.0, 0.2, 1.0);
    img.write(o, lid);
}
"""


def loop():
    c = Case("tile_kernel_loop", "modern", "64x48: every thread's word moves 97 threads on in each of seven rounds "
             "(the count is a constant buffer's), with two barriers a round; the words pass through threads that have "
             "no pixel", h=48)
    t = c.texture(FMT)
    tp = tile(c, LOOP)
    out = c.buffer(pack("<I", GUARD) * 4096)
    c.commit(target_pass(t, 64, 48, tile_size=(32, 32), threadgroup_memory_length=4096),
             wire.pipeline(tp), wire.set_bytes(TILE_STAGE, 0, u32(7)), wire.buffer(TILE_STAGE, 1, out),
             wire.threadgroup_memory(TILE_STAGE, 0, 4096), wire.dispatch_tile(32, 32), wire.end())
    v = {(x, y): seed(x // 32, y // 32, (y % 32 * 32 + x % 32 + 7 * 97) % 1024) for x, y in GRID}
    c.check_buffer("words", out, 0, pack("<4096I", *(v[p] for p in GRID)), WORDS)
    img = Image(64, 48, None)
    ref.fill_rect(img, 0, 0, 64, 48, lambda x, y: codes(v[x, y] & 255, v[x, y] >> 8 & 3, 51, 255))
    c.check("color", t, FMT, img)
    return c


# Two attachments. ---------------------------------------------------------------------------------------------------

TWO = """
struct IB { float4 a [[color(0)]]; half4 b [[color(1)]]; };
kernel void @FN@(imageblock<IB, imageblock_layout_implicit> img, ushort2 lid [[thread_position_in_threadgroup]],
                 ushort li [[thread_index_in_threadgroup]], threadgroup float4 *part [[threadgroup(0)]]) {
    IB v = img.read(lid);
    part[li] = v.a + float4(v.b);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    v.b = half4(part[1023u - li]) * 0.5h;
    img.write(v, lid);
}
"""
FS_TWO = """
struct O { float4 a [[color(0)]]; float4 b [[color(1)]]; };
fragment O @FN@(constant float4 *v [[buffer(0)]]) { O o; o.a = v[0]; o.b = v[1]; return o; }
"""
SRGB, HALF = "BGRA8Unorm_sRGB", "RGBA16Float"


def two_formats():
    c = Case("tile_kernel_formats", "modern", "an sRGB and a half-float attachment: a tile function reads both, and "
             "after its threads met gives the second half the sum the opposite pixel had, and the first its own value")
    a, b = c.texture(SRGB), c.texture(HALF)
    p = c.pipeline(c.function(C.VS_POS, "vertex"), c.function(FS_TWO, "fragment"), [SRGB, HALF])
    tp = tile(c, TWO, (SRGB, HALF))
    rects = [(0, 0, 64, 64), (8, 2, 40, 50), (30, 20, 64, 36)]
    values = [((0.0, 1.0, 0.0, 1.0), (4.0, -2.5, 0.25, 8.0)), ((1.0, 0.0, 1.0, 1.0), (100.0, 0.0, -0.5, 1.0)),
              ((1.0, 1.0, 0.0, 0.0), (-3.0, 0.125, 16.0, 2.0))]
    pos = c.buffer(C.clip_positions([q for r in rects for q in ref.rect_tris(*r)], 64, 64))
    draws = [[wire.set_bytes(FRAGMENT, 0, f32(*v[0], *v[1])), wire.draw(TRIANGLE, 6 * k, 6)]
             for k, v in enumerate(values)]
    c.commit(wire.render_pass([Attachment(a, clear=CLEAR), Attachment(b, clear=CLEAR)], 64, 64, tile_size=(32, 32),
                              threadgroup_memory_length=16384),
             wire.pipeline(p), wire.buffer(VERTEX, 0, pos), draws, wire.pipeline(tp),
             wire.threadgroup_memory(TILE_STAGE, 0, 16384), wire.dispatch_tile(32, 32), wire.end())
    first, second = Image(64, 64, None), Image(64, 64, None)
    for r, v in zip(rects, values):
        ref.fill_rect(first, *r, v[0])
        ref.fill_rect(second, *r, v[1])
    out = Image(64, 64, None)
    ref.fill_rect(out, 0, 0, 64, 64, lambda x, y: tuple(
        (p + q) / 2 for p, q in zip(first[opposite(x, y)], second[opposite(x, y)])))
    c.check("first", a, SRGB, first)
    c.check("second", b, HALF, out)
    return c


# Threadgroup memory that stays. -------------------------------------------------------------------------------------

LATER = IMPLICIT + """                 device uint *out [[buffer(0)]], threadgroup uint *part [[threadgroup(0)]]) {
    uint2 p = tg * 32u + uint2(lid);
    out[4096u + p.y * 64u + p.x] = part[li ^ 1u] + uint(img.read(lid).color.r * 255.0 + 0.5);
}
"""


def persist():
    c = Case("tile_kernel_persist", "modern", "one tile function fills the tile's threadgroup memory and exchanges it, "
             "a draw follows, and a second function with no barrier reads the first one's words and the drawn colour")
    t = c.texture(FMT)
    p = c.pipeline(c.function(C.VS_POS, "vertex"), c.function(C.FS_CONST, "fragment"), [FMT])
    first, later = tile(c, exchange_source(32)), tile(c, LATER)
    pos = c.buffer(C.clip_positions(ref.rect_tris(10, 20, 50, 60), 64, 64))
    out = c.buffer(pack("<I", GUARD) * 8192)
    c.commit(target_pass(t, 64, 64, tile_size=(32, 32), threadgroup_memory_length=4096), wire.pipeline(first),
             wire.buffer(TILE_STAGE, 0, out), wire.threadgroup_memory(TILE_STAGE, 0, 4096), wire.dispatch_tile(32, 32),
             wire.pipeline(p), wire.buffer(VERTEX, 0, pos), wire.set_bytes(FRAGMENT, 0, f32(*codes(7, 0, 0, 255))),
             wire.draw(TRIANGLE, 0, 6), wire.pipeline(later), wire.dispatch_tile(32, 32), wire.end())
    img = Image(64, 64, (0.0, 1.0, 0.0, 1.0))
    ref.fill_rect(img, 10, 20, 50, 60, codes(7, 0, 0, 255))
    at = lambda x, y, other: seed(x // 32, y // 32, (y % 32 * 32 + x % 32) ^ other)
    c.check_buffer("exchanged", out, 0, pack("<4096I", *(at(x, y, 1023) for x, y in GRID)), WORDS)
    c.check_buffer("kept", out, 16384, pack("<4096I", *(at(x, y, 1) + round(img[x, y][0] * 255) for x, y in GRID)),
                   WORDS)
    c.check("color", t, FMT, img)
    return c


# threadsPerTile below the tile. -------------------------------------------------------------------------------------

SMALL = """
struct IB { float4 color [[color(0)]]; };
kernel void @FN@(imageblock<IB, imageblock_layout_implicit> img, ushort2 lid [[thread_position_in_threadgroup]],
                 ushort li [[thread_index_in_threadgroup]], uint2 tg [[threadgroup_position_in_grid]],
                 uint2 at [[thread_position_in_grid]], ushort2 size [[threads_per_threadgroup]],
                 uint2 tiles [[threadgroups_per_grid]], device uint *out [[buffer(0)]],
                 threadgroup uint *part [[threadgroup(0)]]) {
    part[li] = 1u + at.x + (at.y << 8);
    float4 far = img.read(ushort2(31, 31) - lid).color;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    uint n = uint(size.x) * size.y, k = ((tg.y * tiles.x + tg.x) * n + li) * 2u;
    out[k] = part[n - 1u - li];
    out[k + 1] = pack_float_to_unorm4x8(far);
    IB o; o.color = far.gbra;
    img.write(o, lid);
}
"""


def small():
    c = Case("tile_kernel_small", "modern", "threadsPerTile 16x8 in 32x32 tiles: each tile has one threadgroup of 128 "
             "threads at its corner, whose threads meet, read the pixels no thread stands on and write their own")
    t = c.texture(FMT)
    p = c.pipeline(c.function(C.VS_POS, "vertex"), c.function(C.FS_CONST, "fragment"), [FMT])
    fn = c.function(SMALL, "tile")
    c.apple("tile_render", tile_function=fn, color_attachments=[{"pixel_format": FMT}], raster_sample_count=1,
            threadgroup_size_matches_tile_size=False)
    tp = c.tile_pipeline(fn, [FMT], matches=False)
    rects = [(0, 0, 64, 64), (20, 26, 47, 60), (5, 58, 60, 64)]
    cols = [codes(10, 20, 30, 255), codes(210, 90, 40, 255), codes(60, 160, 250, 255)]
    pos = c.buffer(C.clip_positions([q for r in rects for q in ref.rect_tris(*r)], 64, 64))
    colors = c.buffer(C.colors_block(cols))
    out = c.buffer(pack("<I", GUARD) * (4 * 256 + 64))
    draws = [[wire.buffer(FRAGMENT, 0, colors, 256 * k), wire.draw(TRIANGLE, 6 * k, 6)] for k in range(3)]
    c.commit(target_pass(t, 64, 64, tile_size=(32, 32), threadgroup_memory_length=512), wire.pipeline(p),
             wire.buffer(VERTEX, 0, pos), draws, wire.pipeline(tp), wire.buffer(TILE_STAGE, 0, out),
             wire.threadgroup_memory(TILE_STAGE, 0, 512), wire.dispatch_tile(16, 8), wire.end())
    img = Image(64, 64, None)
    for r, col in zip(rects, cols):
        ref.fill_rect(img, *r, col)
    before, words = img.copy(), []
    for ty in range(2):
        for tx in range(2):
            for li in range(128):
                x, y, o = li % 16, li // 16, 127 - li
                far = before[32 * tx + 31 - x, 32 * ty + 31 - y]
                words += [1 + 32 * tx + o % 16 + (32 * ty + o // 16 << 8),
                          sum(round(v * 255) << 8 * i for i, v in enumerate(far))]
                img[32 * tx + x, 32 * ty + y] = (far[1], far[2], far[0], far[3])
    c.check_buffer("words", out, 0, pack("<1088I", *words, *[GUARD] * 64), WORDS)
    c.check("color", t, FMT, img)
    return c


# A depth and stencil attachment. ------------------------------------------------------------------------------------

DEPTH = "Depth32Float_Stencil8"
KEEP = IMPLICIT + """                 device uint *out [[buffer(0)]]) {
    IB v = img.read(lid);
    uint2 p = tg * 32u + uint2(lid);
    out[p.y * 64u + p.x] = pack_float_to_unorm4x8(v.color);
    v.color.a = 0.6;
    img.write(v, lid);
}
"""


def depth():
    c = Case("tile_kernel_depth", "modern", "a pass with depth and stencil that nothing stores: a draw sets both, a tile "
             "function that waits for its tile swaps the colours of opposite pixels, a depth-tested and a stencil-tested "
             "draw follow, then a tile function that does not wait stores the colours and changes them")
    t = c.texture(FMT)
    raw = C.formats.DEPTH[DEPTH]
    d = c.texture(DEPTH)
    q = Quads(c, [FMT], depth=raw, stencil=raw)
    put = c.depth_stencil("Always", True, C.Stencil("Always", passed="Replace"))
    less = c.depth_stencil("Less", True)
    equal = c.depth_stencil("Always", False, C.Stencil("Equal"))
    rects = [(0, 0, 40, 50), (20, 10, 64, 64), (30, 4, 60, 56)]
    cols = [codes(200, 10, 90, 255), codes(20, 210, 100, 255), codes(30, 40, 220, 255)]
    a, b, e = (q.rect(*r, col, z=z) for r, col, z in zip(rects, cols, (0.5, 0.75, 0.25)))
    swap, keep = tile(c, SWAP), tile(c, KEEP)
    out = c.buffer(pack("<I", GUARD) * 4096)
    ds = lambda clear: Attachment(d, clear=clear, store=wire.STORE_DONT_CARE)
    c.commit(target_pass(t, 64, 64, depth=ds((1.0, 0, 0, 0)), stencil=ds((0, 0, 0, 0)), tile_size=(32, 32),
                         threadgroup_memory_length=16384),
             q.bind(), wire.dss(put), wire.stencil_ref(3), q.draw(a), wire.pipeline(swap),
             wire.threadgroup_memory(TILE_STAGE, 0, 16384), wire.dispatch_tile(32, 32), q.bind(), wire.dss(less), q.draw(b),
             wire.dss(equal), wire.stencil_ref(3), q.draw(e), wire.pipeline(keep), wire.buffer(TILE_STAGE, 0, out),
             wire.dispatch_tile(32, 32), wire.end())
    first = Image(64, 64, CLEAR)
    ref.fill_rect(first, *rects[0], cols[0])
    drawn = Image(64, 64, False)
    ref.fill_rect(drawn, *rects[0], True)
    img = Image(64, 64, None)

    def turned(x, y):
        v = first[opposite(x, y)]
        return v[1], v[2], v[0], v[3]
    ref.fill_rect(img, 0, 0, 64, 64, turned)
    ref.fill_rect(img, *rects[1], lambda x, y: img[x, y] if drawn[x, y] else cols[1])
    ref.fill_rect(img, *rects[2], lambda x, y: cols[2] if drawn[x, y] else img[x, y])
    c.check_buffer("seen", out, 0, pack("<4096I", *(sum(round(v * 255) << 8 * i for i, v in enumerate(img[p]))
                                                    for p in GRID)), WORDS)
    ref.fill_rect(img, 0, 0, 64, 64, lambda x, y: img[x, y][:3] + (0.6,))
    c.check("color", t, FMT, img)
    return c


# The imageblock word resolved into the colour. ----------------------------------------------------------------------

RESOLVE = IB_N + """
struct C { float4 c [[color(0)]]; };
kernel void @FN@(imageblock<IB, imageblock_layout_explicit> img, imageblock<C, imageblock_layout_implicit> col,
                 ushort2 lid [[thread_position_in_threadgroup]], uint2 tg [[threadgroup_position_in_grid]],
                 device uint *out [[buffer(0)]]) {
    uint n = img.data(lid)->n;
    C o = col.read(lid);
    @BODY@
}
"""
RESOLVES = (  # the colour alone; with the word; with memory; with both
    "o.c = float4(o.c.r, float(n & 255u) / 255.0, 0.0, 1.0); col.write(o, lid);",
    "o.c.b = float(n & 255u) / 255.0; col.write(o, lid); img.data(lid)->n = n * 3u + uint(lid.x);",
    "o.c.r = float(n & 255u) / 255.0; col.write(o, lid); uint2 p = tg * 32u + uint2(lid); out[p.y * 64u + p.x] = n;",
    "o.c.g = float((n >> 1) & 255u) / 255.0; col.write(o, lid); img.data(lid)->n = n ^ 0x5a5a0000u;"
    " uint2 p = tg * 32u + uint2(lid); out[4096u + p.y * 64u + p.x] = n + uint(o.c.b * 255.0 + 0.5);")


def resolve():
    c = Case("tile_kernel_resolve", "modern", "fragments set an imageblock word and colour 0; four tile functions without "
             "a barrier resolve the word into the colour, two of them change it and two store to a buffer; a draw between "
             "them and a fifth function read what they left")
    t = c.texture(FMT)
    vs = c.function(C.VS_POS, "vertex")
    put, show = (c.pipeline(vs, c.function(f, "fragment"), [FMT]) for f in (FS_IB_SET, FS_IB_SHOW))
    tiles = [tile(c, RESOLVE.replace("@BODY@", body)) for body in RESOLVES]
    store = tile(c, TS_IB_EXPLICIT)
    rects = [(0, 0, 64, 64), (0, 0, 48, 40), (16, 24, 64, 60), (32, 8, 64, 50)]
    pos = c.buffer(C.clip_positions([q for r in rects for q in ref.rect_tris(*r)], 64, 64))
    out = c.buffer(pack("<I", GUARD) * 12288)
    values = (33, 77, 150)
    draws = [[wire.set_bytes(FRAGMENT, 0, u32(v)), wire.draw(TRIANGLE, 6 * k, 6)] for k, v in enumerate(values)]
    run = lambda p, at=0: [wire.pipeline(p), wire.buffer(TILE_STAGE, 0, out, at), wire.dispatch_tile(32, 32)]
    c.commit(target_pass(t, 64, 64, tile_size=(32, 32), imageblock_sample_length=8), wire.pipeline(put),
             wire.buffer(VERTEX, 0, pos), draws, run(tiles[0]), run(tiles[1]), wire.pipeline(show),
             wire.draw(TRIANGLE, 18, 6), run(tiles[2]), run(tiles[3]), run(store, 32768), wire.end())
    n, words = {p: values[0] for p in GRID}, []
    for r, v in zip(rects[1:3], values[1:]):
        n.update({(x, y): v for x, y in GRID if r[0] <= x < r[2] and r[1] <= y < r[3]})
    img = {}
    for x, y in GRID:
        v = n[x, y]
        r, g = v, v                                     # FS_IB_SET's red, then the first function
        b, v = v & 255, v * 3 + x % 32                  # the second
        if rects[3][0] <= x < rects[3][2] and rects[3][1] <= y < rects[3][3]:
            r, g, b, v = 0, 0, min(v, 255), v * 2 + 1   # FS_IB_SHOW
        r = v & 255                                     # the third
        words.append((v, v + b, v ^ 0x5a5a0000))
        img[x, y] = codes(r, v >> 1 & 255, b, 255)      # the fourth
    for k, name in enumerate(("third", "fourth", "word")):
        c.check_buffer(name, out, 16384 * k, pack("<4096I", *(w[k] for w in words)), WORDS)
    want = Image(64, 64, None)
    ref.fill_rect(want, 0, 0, 64, 64, lambda x, y: img[x, y])
    c.check("color", t, FMT, want)
    return c


# A pass that ends after the split. ----------------------------------------------------------------------------------

LAST = """
struct IB { float4 a [[color(0)]]; float4 b [[color(1)]]; };
kernel void @FN@(imageblock<IB, imageblock_layout_implicit> img, ushort2 lid [[thread_position_in_threadgroup]],
                 ushort li [[thread_index_in_threadgroup]], threadgroup float4 *part [[threadgroup(0)]]) {
    IB v = img.read(lid);
    part[li] = v.b;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    v.a = part[1023u - li].gbra;
    img.write(v, lid);
}
"""
FS_GONE = """
struct O { float4 a [[color(0)]]; float4 b [[color(1)]]; };
fragment O @FN@(constant float4 *v [[buffer(0)]]) {
    if (v[0].a > 0.0) discard_fragment();
    O o; o.a = v[0]; o.b = v[1]; return o; }
"""


def end():
    c = Case("tile_kernel_end", "modern", "a tile function that waits for its tile gives colour 0 the opposite pixel's "
             "memoryless colour 1, and the pass ends: with nothing more, a draw outside the target, a draw that discards "
             "every pixel, one behind everything; a second pass loads colour and depth and draws where depth lets it. "
             "Then the same end in a pass with an imageblock word")
    raw = C.formats.DEPTH["Depth32Float"]
    vs = c.function(C.VS_POS, "vertex")
    two, gone = (c.pipeline(vs, c.function(f, "fragment"), [FMT, FMT], depth=raw) for f in (FS_TWO, FS_GONE))
    one = c.pipeline(vs, c.function(C.FS_CONST, "fragment"), [FMT], depth=raw)
    put = c.pipeline(vs, c.function(FS_IB_SET, "fragment"), [FMT])
    last, swap = tile(c, LAST, (FMT, FMT)), tile(c, SWAP)
    less = c.depth_stencil("Less", True)
    whole = (0, 0, 64, 64)
    rects = [((0, 0, 40, 50), 0.5), ((20, 10, 64, 64), 0.25), ((70, 0, 100, 64), 0.1), (whole, 0.1), (whole, 0.9), (whole, 0.6)]
    pos = c.buffer(C.clip_positions([(*q, z) for r, z in rects for q in ref.rect_tris(*r)], 64, 64))
    red, gray = codes(255, 0, 0, 255), codes(90, 90, 90, 255)
    seconds = [codes(20, 210, 100, 255), codes(30, 40, 220, 255)]
    behind = codes(5, 15, 25, 255)
    draw = lambda k, a, b: [wire.set_bytes(FRAGMENT, 0, f32(*a, *b)), wire.draw(TRIANGLE, 6 * k, 6)]
    start = lambda p: [wire.pipeline(p), wire.buffer(VERTEX, 0, pos)]
    split = lambda p: [wire.pipeline(p), wire.threadgroup_memory(TILE_STAGE, 0, 16384), wire.dispatch_tile(32, 32)]
    before = Image(64, 64, behind)
    drawn = Image(64, 64, False)
    for (r, _), col in zip(rects, seconds):
        ref.fill_rect(before, *r, col)
        ref.fill_rect(drawn, *r, True)

    def turned(x, y):
        v = before[opposite(x, y)]
        return v[1], v[2], v[0], v[3]
    img = Image(64, 64, None)
    ref.fill_rect(img, *whole, lambda x, y: turned(x, y) if drawn[x, y] else gray)
    colors, cmds = [], []
    for more in ([], start(two) + draw(2, red, red), start(gone) + draw(3, red, red), start(two) + draw(4, red, red)):
        t, d = c.texture(FMT), c.texture("Depth32Float")
        m = c.texture(FMT, usage=wire.RENDER_TARGET, storage=wire.MEMORYLESS)
        colors.append(t)
        cmds += [wire.render_pass([Attachment(t, clear=CLEAR), Attachment(m, clear=behind, store=wire.STORE_DONT_CARE)], 64, 64,
                                  depth=Attachment(d, clear=(0.8, 0, 0, 0)), tile_size=(32, 32), threadgroup_memory_length=16384),
                 start(two), wire.dss(less), [draw(k, red, col) for k, col in enumerate(seconds)], split(last), more, wire.end(),
                 target_pass(t, 64, 64, load=wire.LOAD, depth=Attachment(d, load=wire.LOAD)), start(one), wire.dss(less),
                 draw(5, gray, gray), wire.end()]
    t = c.texture(FMT)
    cmds += [target_pass(t, 64, 64, tile_size=(32, 32), imageblock_sample_length=8, threadgroup_memory_length=16384), start(put),
             [[wire.set_bytes(FRAGMENT, 0, u32(v)), wire.draw(TRIANGLE, 6 * k, 6)] for k, v in ((3, 33), (0, 77), (1, 150))],
             split(swap), wire.end()]
    c.commit(cmds)
    for name, tex in zip(("nothing", "outside", "discarded", "behind"), colors):
        c.check(name, tex, FMT, img)
    n = Image(64, 64, 33)
    ref.fill_rect(n, *rects[0][0], 77)
    ref.fill_rect(n, *rects[1][0], 150)
    img = Image(64, 64, None)
    ref.fill_rect(img, *whole, lambda x, y: codes(0, 0, n[opposite(x, y)], 255))
    c.check("word", t, FMT, img)
    return c


# A colour read after it is written. ---------------------------------------------------------------------------------

# Values that show how a format rounds and clamps: every half that is a number, or for float a sweep over [-1.25, 1.25],
# the neighbours of each rounding's tie, and bit patterns of every exponent.
VALUES = {"half4": """
static half4 value(uint i, uint round, uint most) {
    ushort4 v = ushort4(i, i * 40503u + 1u, i ^ 0x5555u, 65535u - i);
    return as_type<half4>(select(v, v & 0xfbffu, (v & 0x7c00u) == 0x7c00u));
}
static uint4 bits(half4 v) { return uint4(as_type<ushort4>(v)); }
""", "float4": """
static float4 value(uint i, uint round, uint most) {
    uint4 v = uint4(i, i * 40503u + 1u, i ^ 0x5555u, 65535u - i) & 0xffffu;
    if (round == 0) return float4(v) * (2.5f / 65535.0f) - 1.25f;
    if (round == 1) return as_type<float4>(as_type<uint4>((float4((v >> 3) % most) + 0.5f) / float(most)) + (v & 7u) - 4u);
    v = v << 16 | v;
    return as_type<float4>(select(v, v & 0xff7fffffu, (v & 0x7f800000u) == 0x7f800000u));
}
static uint4 bits(float4 v) { return as_type<uint4>(v); }
"""}
ONE = """
struct IB { @T@ color [[color(0)]]; };
kernel void @FN@(imageblock<IB, imageblock_layout_implicit> img, ushort2 lid [[thread_position_in_threadgroup]],
                 uint2 tg [[threadgroup_position_in_grid]], constant uint2 &how [[buffer(0)]], device uint4 *out [[buffer(1)]]) {
    uint2 p = tg * 32u + uint2(lid);
    uint i = p.y * 256u + p.x;
"""
PUT = ONE + "    IB o; o.color = value(i, how.x, how.y);\n    img.write(o, lid);\n}\n"
GET = ONE + "    IB o = img.read(lid);\n    out[i] = bits(o.color);\n    img.write(o, lid);\n}\n"
BACK = ONE + """    IB o; o.color = value(i, how.x, how.y);
    img.write(o, lid);
    threadgroup_barrier(mem_flags::mem_threadgroup_imageblock);
    ushort2 far = ushort2(31, 31) - lid;
    uint2 q = tg * 32u + uint2(far);
    out[q.y * 256u + q.x] = bits(img.read(far).color);
}
"""
COMPARE = """
kernel void @FN@(device uint4 *whole [[buffer(0)]], device uint4 *split [[buffer(1)]], device uint4 *after [[buffer(2)]],
                 device atomic_uint *result [[buffer(3)]], uint i [[thread_position_in_grid]]) {
    uint4 guard = uint4(0xa5a5a5a5u), w = whole[i], s = split[i], a = after[i];
    bool unwritten = all(w == guard) || all(s == guard) || all(a == guard);
    if (unwritten) atomic_fetch_add_explicit(&result[0], 1, memory_order_relaxed);
    if (any(a != w)) atomic_fetch_add_explicit(&result[2], 1, memory_order_relaxed);
    if (any(s != w)) atomic_fetch_add_explicit(&result[1], 1, memory_order_relaxed);
    atomic_fetch_add_explicit(&result[56], 1, memory_order_relaxed);
    if (unwritten || any(s != w) || any(a != w)) {
        uint n = atomic_fetch_add_explicit(&result[3], 1, memory_order_relaxed);
        if (n < 4) {
            uint at = 4 + n * 13;
            atomic_store_explicit(&result[at], i, memory_order_relaxed);
            for (uint k = 0; k < 4; k++) {
                atomic_store_explicit(&result[at + 1 + k], w[k], memory_order_relaxed);
                atomic_store_explicit(&result[at + 5 + k], s[k], memory_order_relaxed);
                atomic_store_explicit(&result[at + 9 + k], a[k], memory_order_relaxed);
            }
        }
    }
    whole[i] = split[i] = after[i] = guard;
}
"""
# Each with the largest code of its narrowest rounding that has many ties.
READ_BACK = {"half": ("half4", (0,), [("BGRA8Unorm", 1), ("BGRA8Unorm_sRGB", 1), ("RGBA8Snorm", 1), ("RGB10A2Unorm", 1),
                                      ("RGBA16Unorm", 1), ("RGBA16Float", 1), ("R8Unorm", 1)]),
             "float": ("float4", (0, 1, 2), [("BGRA8Unorm", 255), ("BGRA8Unorm_sRGB", 255), ("RG8Snorm", 127), ("RGB10A2Unorm", 1023),
                                             ("RGBA16Snorm", 32767), ("RGBA16Float", 2047), ("R16Float", 2047),
                                             ("RGBA32Float", 2047)])}


def read_back(kind):
    of, rounds, formats = READ_BACK[kind]
    c = Case(f"tile_kernel_read_back_{kind}", "modern", f"65536 {of} values stored to {len(formats)} attachment formats and "
             "read again by the opposite thread after a barrier: the bits a tile function without a barrier reads from "
             "tile memory in a later dispatch, and so are those left in tile memory", w=256, h=256)
    source = lambda body: VALUES[of] + body.replace("@T@", of)
    fns = [c.function(source(body), "tile") for body in (PUT, GET, BACK)]
    compare = c.compute_pipeline(c.function(COMPARE, "kernel"))
    slabs = c.buffer(pack("<I", GUARD) * (3 * 4 * 65536))
    count = len(formats) * len(rounds)
    result = c.buffer(bytes(256 * count))
    k = 0
    for fmt, most in formats:
        t = c.texture(fmt)
        pipelines = []
        for fn in fns:
            c.apple("tile_render", tile_function=fn, color_attachments=[{"pixel_format": fmt}], raster_sample_count=1,
                    threadgroup_size_matches_tile_size=True)
            pipelines.append(c.tile_pipeline(fn, [fmt]))
        put, get, back = pipelines
        run = lambda p, slab: [wire.pipeline(p), wire.buffer(TILE_STAGE, 1, slabs, slab << 20), wire.dispatch_tile(32, 32)]
        for r in rounds:
            start = lambda: [target_pass(t, 256, 256, tile_size=(32, 32)), wire.set_bytes(TILE_STAGE, 0, u32(r, most))]
            c.commit(start(), run(put, 0), run(get, 0), wire.end(), start(), run(back, 1), run(get, 2), wire.end(),
                     wire.cs_begin(), wire.cs_pipeline(compare), [wire.cs_buffer(i, slabs, i << 20) for i in range(3)],
                     wire.cs_buffer(3, result, 256 * k), wire.dispatch_threads((65536, 1, 1), (256, 1, 1)), wire.cs_end())
            k += 1
    # Of each format and round: values never written, wrong ones, wrong ones left in tile memory, how many were wrong and
    # the first four; word 56 counts all that were compared.
    c.check_buffer("differences", result, 0, (bytes(224) + u32(65536) + bytes(28)) * count, wire.spec(wire.UNSIGNED, 4, 4, 256))
    return c


CASES = [private, marks, loop, two_formats, persist, small, depth, resolve, end, lambda: read_back("half"), lambda: read_back("float")]
