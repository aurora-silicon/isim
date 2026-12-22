"""Extra hardware checks of dispatchThreadsPerTile on partial tiles.

Build separately with build.py OUT --family tile_edges. These cases keep the original suite
unchanged. In the first ones the device write depends only on the thread's position, and the
colour check covers just the attachment. tile_edges_values is about the pixels past the edge
themselves: they hold the clear value from the pass's start to its end, or zero where it loads
its attachment, and what a tile function writes there is dropped (M5 Pro, 22 December: tile.md).
"""
from struct import pack

import case as C
from cases.common import Case, Image, target_pass
from cases.modern_tile_dispatch import FMT, TILE, apple_tile
import wire


STORE = """
struct IB { float4 color [[color(0)]]; };
kernel void @FN@(imageblock<IB, imageblock_layout_implicit> img, ushort2 lid [[thread_position_in_threadgroup]],
                 uint2 tg [[threadgroup_position_in_grid]], device uint *out [[buffer(0)]],
                 constant uint &stride [[buffer(1)]]) {
    uint2 p = tg * 32u + uint2(lid);
    out[p.y * stride + p.x] = 1u + p.x + (p.y << 16);
    IB v;
    v.color = float4(0, 1, 0, 1);
    img.write(v, lid);
}
"""


def edge_case(width, height):
    c = Case(f"tile_edges_{width}x{height}", "modern", "whole tile stores and guard bands", width, height)
    texture = c.texture(FMT)
    fn = c.function(STORE, "tile")
    apple_tile(c, fn)
    pipeline = c.tile_pipeline(fn, [FMT])
    cols, rows = (-(-v // TILE) * TILE for v in (width, height))
    # Leave an extra tile to the right and below. Neither region may be written.
    stride = cols + TILE
    out = c.buffer(bytes([0xa5]) * (4 * stride * (rows + TILE)))
    c.commit(target_pass(texture, width, height), wire.pipeline(pipeline),
             wire.buffer(wire.TILE_STAGE, 0, out), wire.set_bytes(wire.TILE_STAGE, 1, wire.u32(stride)),
             wire.dispatch_tile(TILE, TILE), wire.end())
    words = b"".join(pack("<I", 1 + x + (y << 16) if x < cols and y < rows else 0xa5a5a5a5)
                     for y in range(rows + TILE) for x in range(stride))
    c.check_buffer("grid", out, 0, words, wire.spec(wire.UNSIGNED, 4, 4, 4 * stride))
    c.check("color", texture, FMT, Image(width, height, (0.0, 1.0, 0.0, 1.0)))
    return c


READ = """
struct IB { float4 color [[color(0)]]; };
kernel void @FN@(imageblock<IB, imageblock_layout_implicit> img, ushort2 lid [[thread_position_in_threadgroup]],
                 uint2 at [[thread_position_in_grid]], device uint *out [[buffer(0)]]) {
    out[at.y * 64u + at.x] = pack_float_to_unorm4x8(img.read(lid).color);
}
"""
WRITE = """
struct IB { float4 color [[color(0)]]; };
kernel void @FN@(imageblock<IB, imageblock_layout_implicit> img, ushort2 lid [[thread_position_in_threadgroup]],
                 uint2 at [[thread_position_in_grid]]) {
    IB o; o.color = float4(float2(at * 4u) / 255.0, 0.2, 1.0);
    img.write(o, lid);
}
"""


def values_case():
    w, h = 47, 49
    c = Case("tile_edges_values", "modern", "what threads past the edge of a 47x49 pass read: before and after a draw "
             "over all of it, after a tile function wrote every pixel of its tiles, that function's opposite pixels, and in "
             "passes that load what those and a cleared one stored", w, h)
    kept, cleared = c.texture(FMT), c.texture(FMT)
    draw = c.pipeline(c.function(C.VS_POS, "vertex"), c.function(C.FS_CONST, "fragment"), [FMT])

    def tile(source):
        fn = c.function(source, "tile")
        apple_tile(c, fn)
        return c.tile_pipeline(fn, [FMT])
    read, far, write = (tile(s) for s in (READ, READ.replace("read(lid)", "read(ushort2(31, 31) - lid)"), WRITE))
    pos = c.buffer(C.clip_positions([(0, 0), (w, 0), (w, h), (0, 0), (w, h), (0, h)], w, h))
    clear, drawn, zero = (40, 80, 120, 255), (200, 100, 50, 255), (0, 0, 0, 0)
    colour = lambda v: tuple(x / 255 for x in v)
    grid = [(x, y) for y in range(64) for x in range(64)]
    checks = []

    def look(label, inside, outside, pipeline=read):
        out = c.buffer(bytes([0xa5]) * 16384)
        at = (lambda x, y: (x ^ 31, y ^ 31)) if pipeline == far else lambda x, y: (x, y)
        value = lambda x, y: inside(x, y) if x < w and y < h else outside
        checks.append((label, out, [value(*at(x, y)) for x, y in grid]))
        return [wire.pipeline(pipeline), wire.buffer(wire.TILE_STAGE, 0, out), wire.dispatch_tile(TILE, TILE)]
    written = lambda x, y: (x * 4, y * 4, 51, 255)
    begin = lambda t, **k: target_pass(t, w, h, clear=colour(clear), tile_size=(TILE, TILE), **k)
    c.commit(begin(kept), look("cleared", lambda x, y: clear, clear),
             wire.pipeline(draw), wire.buffer(wire.VERTEX, 0, pos), wire.set_bytes(wire.FRAGMENT, 0, wire.f32(*colour(drawn))),
             wire.draw(wire.TRIANGLE, 0, 6), look("drawn", lambda x, y: drawn, clear),
             wire.pipeline(write), wire.dispatch_tile(TILE, TILE), look("written", written, clear),
             look("opposite", written, clear, far), wire.end(),
             begin(kept, load=wire.LOAD), look("loaded", written, zero), wire.end())
    c.commit(begin(cleared), wire.end(),
             begin(cleared, load=wire.LOAD), look("loaded_clear", lambda x, y: clear, zero), wire.end())
    for label, out, want in checks:
        c.check_buffer(label, out, 0, b"".join(map(bytes, want)), wire.spec(wire.UNSIGNED, 4, 4, 256))
    image = Image(w, h, None)
    for y in range(h):
        for x in range(w):
            image[x, y] = colour(written(x, y))
    c.check("color", kept, FMT, image)
    return c


CASES = [lambda: edge_case(64, 48), lambda: edge_case(47, 49), lambda: edge_case(64, 64), values_case]
