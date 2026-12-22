"""Tile dispatch inside a render pass (tests/metal/native/tile.md): newRenderPipelineStateWithTileDescriptor
(TILE_RPS_NEW with its descriptor), setTile* binds (stage 4 of C_RE_BUFFER / _BUFFER_OFFSET / _BYTES) and
dispatchThreadsPerTile (C_RE_DISPATCH_TILE) between draws of one pass.

A native build compiles the tile function with Apple's compiler and Borealis runs it as a fragment program over one
full-screen triangle at the pass's tile size (isim_cmd_dispatch_tile); a plain build refuses TILE_RPS_NEW by name.
Every pass here has one BGRA8Unorm colour attachment at one sample, whose tile is 32x32 on Apple's driver and on
Borealis, so threadsPerTile is 32x32 and thread_position_in_threadgroup is the pixel's position in its tile. Values
stay on the k/255 grid, so the pixels are exact.

The modern_mtl4_tile_* cases are the wire libsimshim's MTL4 replay (host/simshim/compat/simshim_mtl4.m) sends for the
MTL4 calls in their docstrings: setRenderPipelineState re-sends the vertex table at the next draw or dispatch, a
changed table re-sends its slots, and the tile table binds as setTileBuffer (C_RE_BUFFER of stage 4)."""
from struct import pack

from cases.common import *  # noqa: F401,F403
from cases.modern_mtl4 import residency_tail
import case as C
import ref
import wire
from wire import VERTEX, FRAGMENT, TILE_STAGE, TRIANGLE, u32

FMT = "BGRA8Unorm"
TILE = 32           # the tile of one BGRA8Unorm attachment at one sample


def codes(*k):
    return tuple(v / 255 for v in k)


def apple_tile(c, ts):
    c.apple("tile_render", tile_function=ts, color_attachments=[{"pixel_format": FMT}], raster_sample_count=1,
            threadgroup_size_matches_tile_size=True)


# 1. a tile kernel reads and rewrites [[color(0)]] mid-pass ---------------------------------------------------------

TS_REWRITE = """
struct IB { float4 color [[color(0)]]; };
kernel void @FN@(imageblock<IB, imageblock_layout_implicit> img, ushort2 lid [[thread_position_in_threadgroup]],
                 uint2 tg [[threadgroup_position_in_grid]]) {
    IB v = img.read(lid);
    IB o;
    o.color = float4(1.0 - v.color.r, float(lid.x * 8u) / 255.0,
                     float(lid.y * 8u + tg.y * 4u + tg.x * 2u) / 255.0, v.color.a);
    img.write(o, lid);
}
"""

REWRITE_W, REWRITE_H = 64, 48       # two tile rows, the second one partial
REWRITE_CLEAR = codes(40, 0, 0, 255)
REWRITE_RECTS = [(8, 4, 56, 40), (0, 40, 24, 48), (16, 8, 48, 24)]     # A before, B and C after the dispatch
REWRITE_COLS = [codes(200, 0, 0, 255), codes(0, 102, 0, 255), codes(8, 0, 0, 0)]


def _rewrite_ref():
    img = Image(REWRITE_W, REWRITE_H, REWRITE_CLEAR)
    ref.fill_rect(img, *REWRITE_RECTS[0], REWRITE_COLS[0])

    def tile(x, y):
        r = round(img[x, y][0] * 255)
        return codes(255 - r, (x % TILE) * 8, (y % TILE) * 8 + (y // TILE) * 4 + (x // TILE) * 2, 255)
    ref.fill_rect(img, 0, 0, REWRITE_W, REWRITE_H, tile)
    ref.fill_rect(img, *REWRITE_RECTS[1], REWRITE_COLS[1])
    ref.fill_rect(img, *REWRITE_RECTS[2], lambda x, y: (img[x, y][0] + 8 / 255,) + img[x, y][1:])
    return img


def _rewrite_objects(c):
    t = c.texture(FMT)
    vs = c.function(C.VS_POS, "vertex")
    fs = c.function(C.FS_CONST, "fragment")
    p = c.pipeline(vs, fs, [FMT])
    p_add = c.pipeline(vs, fs, [Color(FMT, blend=True, src="One", dst="One")])
    ts = c.function(TS_REWRITE, "tile")
    apple_tile(c, ts)
    tp = c.tile_pipeline(ts, [FMT])
    pos = c.buffer(C.clip_positions([q for r in REWRITE_RECTS for q in ref.rect_tris(*r)], c.w, c.h))
    cols = c.buffer(C.colors_block(REWRITE_COLS))
    return t, p, p_add, tp, pos, cols


def tile_color_rewrite():
    """Metal 3 calls: render pass (t, Clear, Store); setRenderPipelineState(p); setVertexBuffer(pos, 0, 0);
    setFragmentBuffer(cols, 0, 0); draw 6 (A); setRenderPipelineState(tile pipeline: tile function ts, colour 0
    BGRA8Unorm, rasterSampleCount 1, threadgroupSizeMatchesTileSize YES); dispatchThreadsPerTile((32, 32, 1));
    setRenderPipelineState(p); setFragmentBufferOffset(256, 0); draw 6 (B); setRenderPipelineState(p_add: One + One);
    setFragmentBufferOffset(512, 0); draw 6 (C); endEncoding."""
    c = Case("modern_tile_color_rewrite", "modern", "tile dispatch mid-pass: after a draw, a tile kernel reads the "
             "implicit imageblock ([[color(0)]]) and rewrites every pixel from its value, its position in the tile "
             "and its tile (64x48: the second tile row is partial); then a plain draw and an additive-blend draw "
             "land on the rewritten pixels", w=REWRITE_W, h=REWRITE_H)
    t, p, p_add, tp, pos, cols = _rewrite_objects(c)
    c.commit(target_pass(t, c.w, c.h, clear=REWRITE_CLEAR),
             wire.pipeline(p), wire.buffer(VERTEX, 0, pos), wire.buffer(FRAGMENT, 0, cols), wire.draw(TRIANGLE, 0, 6),
             wire.pipeline(tp), wire.dispatch_tile(TILE, TILE),
             wire.pipeline(p), wire.buffer_offset(FRAGMENT, 0, 256), wire.draw(TRIANGLE, 6, 6),
             wire.pipeline(p_add), wire.buffer_offset(FRAGMENT, 0, 512), wire.draw(TRIANGLE, 12, 6),
             wire.end())
    c.check("color", t, FMT, _rewrite_ref())
    return c


def mtl4_tile_color_rewrite():
    """MTL4 calls (one MTL4CommandBuffer, one commit; residency set of pos, cols and t on the queue): compiler:
    MTL4RenderPipelineDescriptor p (vertex vs, fragment fs, colour 0 BGRA8Unorm), p_add (the same, blending One +
    One), MTL4TileRenderPipelineDescriptor tp (tile function ts, colour 0 BGRA8Unorm, rasterSampleCount 1,
    threadgroupSizeMatchesTileSize YES); render encoder (MTL4RenderPassDescriptor: t, Clear, Store):
    setRenderPipelineState(p); vertexTable.setAddress(pos, 0); setArgumentTable(vertexTable, Vertex);
    fragmentTable.setAddress(cols, 0); setArgumentTable(fragmentTable, Fragment); draw 6 (A);
    setRenderPipelineState(tp); dispatchThreadsPerTile((32, 32, 1)); setRenderPipelineState(p);
    fragmentTable.setAddress(cols + 256, 0); draw 6 (B); setRenderPipelineState(p_add);
    fragmentTable.setAddress(cols + 512, 0); draw 6 (C); endEncoding."""
    c = Case("modern_mtl4_tile_color_rewrite", "modern", "MTL4 twin of modern_tile_color_rewrite: the tile "
             "pipeline from MTL4TileRenderPipelineDescriptor and dispatchThreadsPerTile between argument-table draws, "
             "as libsimshim's replay sends them (the vertex table again after each setRenderPipelineState)",
             w=REWRITE_W, h=REWRITE_H)
    t, p, p_add, tp, pos, cols = _rewrite_objects(c)
    c.commit(target_pass(t, c.w, c.h, clear=REWRITE_CLEAR),
             wire.pipeline(p), wire.buffer(VERTEX, 0, pos), wire.buffer(FRAGMENT, 0, cols), wire.draw(TRIANGLE, 0, 6),
             wire.pipeline(tp), wire.buffer(VERTEX, 0, pos), wire.dispatch_tile(TILE, TILE),
             wire.pipeline(p), wire.buffer(VERTEX, 0, pos), wire.buffer(FRAGMENT, 0, cols, 256),
             wire.draw(TRIANGLE, 6, 6),
             wire.pipeline(p_add), wire.buffer(VERTEX, 0, pos), wire.buffer(FRAGMENT, 0, cols, 512),
             wire.draw(TRIANGLE, 12, 6),
             wire.end(), residency_tail([pos, cols], [t]))
    c.check("color", t, FMT, _rewrite_ref())
    return c


# 2. tile binds: setTileBytes, setTileBuffer / setTileBufferOffset, two dispatches ---------------------------------

TS_SWIZZLE_ADD = """
struct IB { float4 color [[color(0)]]; };
kernel void @FN@(imageblock<IB, imageblock_layout_implicit> img, ushort2 lid [[thread_position_in_threadgroup]],
                 constant float4 &k [[buffer(0)]]) {
    IB v = img.read(lid);
    IB o;
    o.color = float4(v.color.g + k.r, v.color.b + k.g, v.color.r + k.b, 1.0);
    img.write(o, lid);
}
"""
BYTES_RECTS = [(0, 0, 40, 40), (24, 24, 64, 64)]
BYTES_COLS = [codes(51, 102, 153, 255), codes(204, 0, 51, 255)]
K1, K2, K_WRONG = codes(16, 32, 48, 0), codes(0, 8, 16, 0), (1.0, 1.0, 1.0, 0.0)


def _swizzle_add(k):
    def f(img):
        return lambda x, y: (img[x, y][1] + k[0], img[x, y][2] + k[1], img[x, y][0] + k[2], 1.0)
    return f


def _bytes_ref():
    img = Image(64, 64, codes(0, 0, 0, 255))
    ref.fill_rect(img, *BYTES_RECTS[0], BYTES_COLS[0])
    ref.fill_rect(img, 0, 0, 64, 64, _swizzle_add(K1)(img.copy()))
    ref.fill_rect(img, *BYTES_RECTS[1], BYTES_COLS[1])
    ref.fill_rect(img, 0, 0, 64, 64, _swizzle_add(K2)(img.copy()))
    return img


def _bytes_objects(c):
    t = c.texture(FMT)
    p = c.pipeline(c.function(C.VS_POS, "vertex"), c.function(C.FS_CONST, "fragment"), [FMT])
    ts = c.function(TS_SWIZZLE_ADD, "tile")
    apple_tile(c, ts)
    tp = c.tile_pipeline(ts, [FMT])
    pos = c.buffer(C.clip_positions([q for r in BYTES_RECTS for q in ref.rect_tris(*r)], c.w, c.h))
    cols = c.buffer(C.colors_block(BYTES_COLS))
    return t, p, tp, pos, cols


def tile_bytes_twice():
    """Metal 3 calls: render pass (t, Clear, Store); setRenderPipelineState(p); setVertexBuffer(pos, 0, 0);
    setFragmentBuffer(cols, 0, 0); draw 6; setRenderPipelineState(tile pipeline: ts, colour 0 BGRA8Unorm,
    threadgroupSizeMatchesTileSize YES); setTileBytes(k1, 16, 0); dispatchThreadsPerTile((32, 32, 1));
    setRenderPipelineState(p); setFragmentBufferOffset(256, 0); draw 6; setRenderPipelineState(tile pipeline);
    setTileBuffer(k, 0, 0); setTileBufferOffset(256, 0); dispatchThreadsPerTile((32, 32, 1)); endEncoding."""
    c = Case("modern_tile_bytes_twice", "modern", "two tile dispatches in one pass with draws between: the tile "
             "kernel swizzles [[color(0)]] and adds a constant from tile buffer 0, first from setTileBytes, then "
             "from setTileBuffer + setTileBufferOffset (offset 0 holds a wrong constant)")
    t, p, tp, pos, cols = _bytes_objects(c)
    k = c.buffer(C.colors_block([K_WRONG, K2]))
    c.commit(target_pass(t, c.w, c.h),
             wire.pipeline(p), wire.buffer(VERTEX, 0, pos), wire.buffer(FRAGMENT, 0, cols), wire.draw(TRIANGLE, 0, 6),
             wire.pipeline(tp), wire.set_bytes(TILE_STAGE, 0, C.float4s([K1])), wire.dispatch_tile(TILE, TILE),
             wire.pipeline(p), wire.buffer_offset(FRAGMENT, 0, 256), wire.draw(TRIANGLE, 6, 6),
             wire.pipeline(tp), wire.buffer(TILE_STAGE, 0, k), wire.buffer_offset(TILE_STAGE, 0, 256),
             wire.dispatch_tile(TILE, TILE),
             wire.end())
    c.check("color", t, FMT, _bytes_ref())
    return c


def mtl4_tile_bytes():
    """MTL4 calls (one MTL4CommandBuffer, one commit; residency set of pos, cols, k and t on the queue): compiler:
    MTL4RenderPipelineDescriptor p (vs, fs, colour 0 BGRA8Unorm), MTL4TileRenderPipelineDescriptor tp (ts, colour 0
    BGRA8Unorm, threadgroupSizeMatchesTileSize YES); render encoder (t, Clear, Store): setRenderPipelineState(p);
    vertexTable.setAddress(pos, 0); setArgumentTable(vertexTable, Vertex); fragmentTable.setAddress(cols, 0);
    setArgumentTable(fragmentTable, Fragment); draw 6; setRenderPipelineState(tp); tileTable.setAddress(k + 512, 0);
    setArgumentTable(tileTable, Tile); dispatchThreadsPerTile((32, 32, 1)); setRenderPipelineState(p);
    fragmentTable.setAddress(cols + 256, 0); draw 6; setRenderPipelineState(tp); tileTable.setAddress(k + 256, 0);
    dispatchThreadsPerTile((32, 32, 1)); endEncoding. (MTL4 has no setBytes: both constants are table addresses.)"""
    c = Case("modern_mtl4_tile_bytes", "modern", "MTL4 twin of modern_tile_bytes_twice: the tile argument table "
             "(setArgumentTable ... Tile) holds the constant's address, re-set between the two dispatches; the replay "
             "binds it as setTileBuffer")
    t, p, tp, pos, cols = _bytes_objects(c)
    k = c.buffer(C.colors_block([K_WRONG, K2, K1]))
    c.commit(target_pass(t, c.w, c.h),
             wire.pipeline(p), wire.buffer(VERTEX, 0, pos), wire.buffer(FRAGMENT, 0, cols), wire.draw(TRIANGLE, 0, 6),
             wire.pipeline(tp), wire.buffer(VERTEX, 0, pos), wire.buffer(TILE_STAGE, 0, k, 512),
             wire.dispatch_tile(TILE, TILE),
             wire.pipeline(p), wire.buffer(VERTEX, 0, pos), wire.buffer(FRAGMENT, 0, cols, 256),
             wire.draw(TRIANGLE, 6, 6),
             wire.pipeline(tp), wire.buffer(VERTEX, 0, pos), wire.buffer(TILE_STAGE, 0, k, 256),
             wire.dispatch_tile(TILE, TILE),
             wire.end(), residency_tail([pos, cols, k], [t]))
    c.check("color", t, FMT, _bytes_ref())
    return c


# 3. a tile kernel that writes a device buffer -----------------------------------------------------------------------

TS_STORE = """
struct IB { float4 color [[color(0)]]; };
kernel void @FN@(imageblock<IB, imageblock_layout_implicit> img, ushort2 lid [[thread_position_in_threadgroup]],
                 uint2 tg [[threadgroup_position_in_grid]], device uint *out [[buffer(0)]],
                 constant uint &width [[buffer(1)]]) {
    IB v = img.read(lid);
    uint2 p = tg * 32u + uint2(lid);
    out[p.y * width + p.x] = pack_float_to_unorm4x8(v.color);
    IB o;
    o.color = float4(v.color.b, v.color.r, v.color.g, 1.0);
    img.write(o, lid);
}
"""
STORE_RECTS = [(4, 4, 40, 28), (20, 12, 60, 44)]
STORE_COLS = [codes(255, 51, 0, 255), codes(0, 153, 204, 255)]


def _store_case(c):
    t = c.texture(FMT)
    p = c.pipeline(c.function(C.VS_POS, "vertex"), c.function(C.FS_CONST, "fragment"), [FMT])
    ts = c.function(TS_STORE, "tile")
    apple_tile(c, ts)
    tp = c.tile_pipeline(ts, [FMT])
    pos = c.buffer(C.clip_positions([q for r in STORE_RECTS for q in ref.rect_tris(*r)], c.w, c.h))
    cols = c.buffer(C.colors_block(STORE_COLS))
    rows = -(-c.h // TILE) * TILE                      # Apple's edge-tile threads store rows up to here
    out = c.buffer(bytes(4 * c.w * rows))
    c.commit(target_pass(t, c.w, c.h),
             wire.pipeline(p), wire.buffer(VERTEX, 0, pos), wire.buffer(FRAGMENT, 0, cols), wire.draw(TRIANGLE, 0, 6),
             wire.buffer_offset(FRAGMENT, 0, 256), wire.draw(TRIANGLE, 6, 6),
             wire.pipeline(tp), wire.buffer(TILE_STAGE, 0, out), wire.set_bytes(TILE_STAGE, 1, u32(c.w)),
             wire.dispatch_tile(TILE, TILE),
             wire.end())
    img = Image(c.w, c.h, CLEAR)
    for r, col in zip(STORE_RECTS, STORE_COLS):
        ref.fill_rect(img, *r, col)
    words = b"".join(pack("<I", sum(round(img[x, y][i] * 255) << (8 * i) for i in range(4)))
                     for y in range(c.h) for x in range(c.w))
    c.check_buffer("pixels", out, 0, words, wire.spec(wire.UNSIGNED, 4, 4, 4 * c.w))
    c.check("color", t, FMT, img.map(lambda v: (v[2], v[0], v[1], 1.0)))
    return c


def tile_store_pixels():
    """Metal 3 calls: render pass (t 64x64, Clear, Store); setRenderPipelineState(p); setVertexBuffer(pos, 0, 0);
    setFragmentBuffer(cols, 0, 0); draw 6; setFragmentBufferOffset(256, 0); draw 6; setRenderPipelineState(tile
    pipeline: ts, colour 0 BGRA8Unorm, threadgroupSizeMatchesTileSize YES); setTileBuffer(out, 0, 0);
    setTileBytes(&64, 4, 1); dispatchThreadsPerTile((32, 32, 1)); endEncoding."""
    c = Case("modern_tile_store_pixels", "modern", "a tile kernel stores each pixel it reads (packed unorm4x8) to a "
             "device buffer at tile * 32 + thread_position_in_threadgroup and rewrites [[color(0)]]; 64x64, whole "
             "tiles")
    return _store_case(c)


def tile_store_partial():
    """Metal 3 calls: as modern_tile_store_pixels on a 64x48 pass (the second tile row is partial)."""
    c = Case("modern_tile_store_partial", "modern", "modern_tile_store_pixels on 64x48: Apple runs the threads of an "
             "edge tile's pixels outside the framebuffer too, so a memory-writing tile function over partial tiles "
             "is refused by name (isim_cmd_dispatch_tile); the expected values are the framebuffer's pixels, rows "
             "48-63 of the edge tiles are not checked", h=48)
    return _store_case(c)


# 4. refused by name: tile threadgroup memory, explicit imageblock layouts ------------------------------------------

TS_TILE_MAX = """
struct IB { float4 color [[color(0)]]; };
kernel void @FN@(imageblock<IB, imageblock_layout_implicit> img, ushort2 lid [[thread_position_in_threadgroup]],
                 ushort li [[thread_index_in_threadgroup]], threadgroup float *part [[threadgroup(0)]]) {
    IB v = img.read(lid);
    part[li] = v.color.r;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (ushort s = 512; s > 0; s >>= 1) {
        if (li < s) part[li] = max(part[li], part[li + s]);
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    IB o;
    o.color = float4(part[0], v.color.g, v.color.b, 1.0);
    img.write(o, lid);
}
"""
MAX_RECTS = [(2, 2, 10, 10), (40, 6, 44, 30), (6, 40, 30, 50), (50, 50, 64, 64)]
MAX_COLS = [codes(51, 0, 0, 255), codes(102, 51, 0, 255), codes(204, 0, 51, 255), codes(153, 0, 0, 255)]


def tile_reduce_tgmem():
    """Metal 3 calls: render pass (t 64x64, Clear, Store); setRenderPipelineState(p); setVertexBuffer(pos, 0, 0);
    setFragmentBuffer(cols, 0, 0); 4 x { setFragmentBufferOffset(256 k, 0); draw 6 }; setRenderPipelineState(tile
    pipeline: ts, colour 0 BGRA8Unorm, threadgroupSizeMatchesTileSize YES); setThreadgroupMemoryLength(4096,
    offset 0, index 0); dispatchThreadsPerTile((32, 32, 1)); endEncoding."""
    c = Case("modern_tile_reduce_tgmem", "modern", "per-tile reduction in tile threadgroup memory: every pixel's red "
             "becomes its 32x32 tile's maximum red (a tree over threadgroup float part[1024] with barriers); refused "
             "by name unless the driver takes DISPATCH version 4 (tile.md)")
    t = c.texture(FMT)
    p = c.pipeline(c.function(C.VS_POS, "vertex"), c.function(C.FS_CONST, "fragment"), [FMT])
    ts = c.function(TS_TILE_MAX, "tile")
    apple_tile(c, ts)
    tp = c.tile_pipeline(ts, [FMT])
    pos = c.buffer(C.clip_positions([q for r in MAX_RECTS for q in ref.rect_tris(*r)], c.w, c.h))
    cols = c.buffer(C.colors_block(MAX_COLS))
    draws = []
    for k in range(len(MAX_RECTS)):
        draws += [wire.buffer_offset(FRAGMENT, 0, 256 * k), wire.draw(TRIANGLE, 6 * k, 6)]
    c.commit(target_pass(t, c.w, c.h, threadgroup_memory_length=4096),
             wire.pipeline(p), wire.buffer(VERTEX, 0, pos), wire.buffer(FRAGMENT, 0, cols), draws,
             wire.pipeline(tp), wire.threadgroup_memory(TILE_STAGE, 0, 4096), wire.dispatch_tile(TILE, TILE),
             wire.end())
    img = Image(c.w, c.h, CLEAR)
    for r, col in zip(MAX_RECTS, MAX_COLS):
        ref.fill_rect(img, *r, col)
    for ty in range(2):
        for tx in range(2):
            box = (TILE * tx, TILE * ty, TILE * tx + TILE, TILE * ty + TILE)
            m = max(img[x, y][0] for y in range(box[1], box[3]) for x in range(box[0], box[2]))
            ref.fill_rect(img, *box, lambda x, y, m=m: (m, img[x, y][1], img[x, y][2], 1.0))
    c.check("color", t, FMT, img)
    return c


IB_N = """
struct IB { uint n [[raster_order_group(0)]]; };
struct FO { float4 c [[color(0)]]; IB ib [[imageblock_data]]; };
"""
FS_IB_SET = IB_N + """
fragment FO @FN@(constant uint &n [[buffer(0)]]) {
    FO o; o.ib.n = n; o.c = float4(float(n) / 255.0, 0.0, 0.0, 1.0); return o; }
"""
TS_IB_EXPLICIT = IB_N + """
kernel void @FN@(imageblock<IB, imageblock_layout_explicit> img, ushort2 lid [[thread_position_in_threadgroup]],
                 uint2 tg [[threadgroup_position_in_grid]], device uint *out [[buffer(0)]]) {
    uint2 p = tg * 32u + uint2(lid);
    out[p.y * 64u + p.x] = img.data(lid)->n;
}
"""


def tile_imageblock_explicit():
    """Metal 3 calls: render pass (t 64x64, Clear, Store, imageblockSampleLength 4); setRenderPipelineState(p:
    fragment writes [[imageblock_data]] IB { uint n } and colour 0); setVertexBuffer(pos, 0, 0); setFragmentBytes(n,
    4, 0) before each of 2 draws; setRenderPipelineState(tile pipeline: ts, colour 0 BGRA8Unorm,
    threadgroupSizeMatchesTileSize YES); setTileBuffer(out, 0, 0); dispatchThreadsPerTile((32, 32, 1)); endEncoding."""
    c = Case("modern_tile_imageblock_explicit", "modern", "explicit imageblock layout shared by fragments and a tile "
             "kernel (no threadgroup memory): fragments set IB { uint n } per pixel, the tile kernel stores each "
             "pixel's n to a buffer; the pass reserves four bytes of imageblock storage per sample")
    t = c.texture(FMT)
    p = c.pipeline(c.function(C.VS_POS, "vertex"), c.function(FS_IB_SET, "fragment"), [FMT])
    ts = c.function(TS_IB_EXPLICIT, "tile")
    apple_tile(c, ts)
    rects = [(0, 0, 48, 40), (16, 24, 64, 64)]
    pos = c.buffer(C.clip_positions([q for r in rects for q in ref.rect_tris(*r)], c.w, c.h))
    out = c.buffer(bytes(4 * 64 * 64))
    tp = c.tile_pipeline(ts, [FMT])
    c.commit(target_pass(t, c.w, c.h, imageblock_sample_length=4), wire.pipeline(p), wire.buffer(VERTEX, 0, pos),
             wire.set_bytes(FRAGMENT, 0, u32(77)), wire.draw(TRIANGLE, 0, 6),
             wire.set_bytes(FRAGMENT, 0, u32(150)), wire.draw(TRIANGLE, 6, 6),
             wire.pipeline(tp), wire.buffer(TILE_STAGE, 0, out), wire.dispatch_tile(TILE, TILE), wire.end())
    n = Image(64, 64, 0)
    ref.fill_rect(n, *rects[0], 77)
    ref.fill_rect(n, *rects[1], 150)
    c.check_buffer("n", out, 0, b"".join(pack("<I", n[x, y]) for y in range(64) for x in range(64)),
                   wire.spec(wire.UNSIGNED, 4, 4, 256))
    c.check("color", t, FMT, n.map(lambda v: (v / 255, 0.0, 0.0, 1.0) if v else CLEAR))
    return c


MODERN_CASES = [tile_color_rewrite, mtl4_tile_color_rewrite, tile_bytes_twice, mtl4_tile_bytes, tile_store_pixels,
                tile_store_partial, tile_reduce_tgmem, tile_imageblock_explicit]
