"""Extra hardware checks of dispatchThreadsPerTile on partial tiles.

Build separately with build.py OUT --family tile_edges. These cases keep the original suite
unchanged. In the first ones the device write depends only on the thread's position, and the
colour check covers just the attachment. In tile_edges_values threads read pixels: every one
inside the pass must hold what was drawn or written, whichever thread reads it, and writes past
the edge must not change any. What a pixel past the edge itself holds, Metal does not say (the
Metal Shading Language Specification 4.1 bounds an imageblock's coordinates by the tile alone and
names no value there), and it differs between GPUs (tile.md), so no check looks at one.

The last two are passes in which a tile function that writes memory is refused, since what it reads past the edge is not
known. One that stores through an argument buffer runs there (tile.md): every word it stores is checked, and for a pixel
past the edge it stores a number of its own in place of the colour.
"""
from struct import pack

import case as C
import ref
from cases.common import Attachment, Case, Image, target_pass
from cases.modern_tile_dispatch import FMT, TILE, apple_tile
from formats import DEPTH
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


# What every thread reads at its own place, past the pass's edge too: for tile_measure.py, which looks there, and for
# tile_refused.py, whose passes never run.
READ_ALL = """
struct IB { float4 color [[color(0)]]; };
kernel void @FN@(imageblock<IB, imageblock_layout_implicit> img, ushort2 lid [[thread_position_in_threadgroup]],
                 uint2 at [[thread_position_in_grid]], device uint *out [[buffer(0)]]) {
    out[at.y * 64u + at.x] = pack_float_to_unorm4x8(img.read(lid).color);
}
"""
READ = """
struct IB { float4 color [[color(0)]]; };
kernel void @FN@(imageblock<IB, imageblock_layout_implicit> img, ushort2 lid [[thread_position_in_threadgroup]],
                 uint2 at [[thread_position_in_grid]], device uint *out [[buffer(0)]]) {
    ushort2 from = FROM;
    uint2 pixel = at - uint2(lid) + uint2(from);
    // A pixel of the 47x49 pass, or one past its edge, whose value is nobody's to check
    out[at.y * 64u + at.x] = all(pixel < uint2(47, 49)) ? pack_float_to_unorm4x8(img.read(from).color) : 0x01020304u;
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
    c = Case("tile_edges_values", "modern", "what every pixel of a 47x49 pass holds for its own thread, and for the "
             "opposite one, also from past the edge: before and after a draw over all of it, after a tile function wrote "
             "every pixel of its whole tiles, and in passes that load what those and a cleared one stored", w, h)
    kept, cleared = c.texture(FMT), c.texture(FMT)
    draw = c.pipeline(c.function(C.VS_POS, "vertex"), c.function(C.FS_CONST, "fragment"), [FMT])

    def tile(source):
        fn = c.function(source, "tile")
        apple_tile(c, fn)
        return c.tile_pipeline(fn, [FMT])
    read, far, write = (tile(s) for s in (READ.replace("FROM", "lid"), READ.replace("FROM", "ushort2(31, 31) - lid"), WRITE))
    pos = c.buffer(C.clip_positions([(0, 0), (w, 0), (w, h), (0, 0), (w, h), (0, h)], w, h))
    clear, drawn, past = (40, 80, 120, 255), (200, 100, 50, 255), (4, 3, 2, 1)
    colour = lambda v: tuple(x / 255 for x in v)
    grid = [(x, y) for y in range(64) for x in range(64)]
    checks = []

    def look(label, inside, pipeline=read):
        out = c.buffer(bytes([0xa5]) * 16384)
        at = (lambda x, y: (x ^ 31, y ^ 31)) if pipeline == far else lambda x, y: (x, y)
        value = lambda x, y: inside(x, y) if x < w and y < h else past
        checks.append((label, out, [value(*at(x, y)) for x, y in grid]))
        return [wire.pipeline(pipeline), wire.buffer(wire.TILE_STAGE, 0, out), wire.dispatch_tile(TILE, TILE)]
    written = lambda x, y: (x * 4, y * 4, 51, 255)
    begin = lambda t, **k: target_pass(t, w, h, clear=colour(clear), tile_size=(TILE, TILE), **k)
    c.commit(begin(kept), look("cleared", lambda x, y: clear),
             wire.pipeline(draw), wire.buffer(wire.VERTEX, 0, pos), wire.set_bytes(wire.FRAGMENT, 0, wire.f32(*colour(drawn))),
             wire.draw(wire.TRIANGLE, 0, 6), look("drawn", lambda x, y: drawn),
             wire.pipeline(write), wire.dispatch_tile(TILE, TILE), look("written", written),
             look("opposite", written, far), wire.end(),
             begin(kept, load=wire.LOAD), look("loaded", written), wire.end())
    c.commit(begin(cleared), wire.end(),
             begin(cleared, load=wire.LOAD), look("loaded_clear", lambda x, y: clear), wire.end())
    for label, out, want in checks:
        c.check_buffer(label, out, 0, b"".join(map(bytes, want)), wire.spec(wire.UNSIGNED, 4, 4, 256))
    image = Image(w, h, None)
    for y in range(h):
        for x in range(w):
            image[x, y] = colour(written(x, y))
    c.check("color", kept, FMT, image)
    return c


ARGUMENT = """
struct IB { float4 color [[color(0)]]; };
struct Args { device uint2 *out; };
kernel void @FN@(imageblock<IB, imageblock_layout_implicit> img, ushort2 lid [[thread_position_in_threadgroup]],
                 uint2 at [[thread_position_in_grid]], constant Args &a [[buffer(0)]]) {
    uint colour = pack_float_to_unorm4x8(img.read(lid).color);
    // A pixel of the 47x49 pass, or one past its edge, whose value is nobody's to check
    a.out[at.y * 64u + at.x] = uint2(1u + at.x + (at.y << 16), all(at < uint2(47, 49)) ? colour : 0x01020304u);
}
"""
# It interrupts the pass, and writes no colour.
WAIT = READ.replace("FROM", "lid").replace("    out[at.y", "    threadgroup_barrier(mem_flags::mem_threadgroup_imageblock);\n    out[at.y")


def argument_case(again):
    w, h = 47, 49
    c = Case("tile_edges_argument" + ("_again" if again else ""), "modern", "a tile function stores its position and the colour of its "
             "pixel through a pointer in an argument buffer for every pixel of the tiles that cover a 47x49 pass, "
             + ("after one with a threadgroup barrier" if again else "beside a 64x64 depth attachment, before and after a draw"), w, h)
    t, clear, drawn, past = c.texture(FMT), (40, 80, 120, 255), (200, 100, 50, 255), (4, 3, 2, 1)
    colour = lambda v: tuple(x / 255 for x in v)

    def tile(source):
        fn = c.function(source, "tile")
        apple_tile(c, fn)
        return c.tile_pipeline(fn, [FMT])
    store, checks = tile(ARGUMENT), []

    def look(label, inside):
        out, args = c.buffer(bytes([0xa5]) * (8 * 64 * 65)), c.buffer(bytes(16))
        c.patch(args, 0, out)
        checks.append((label, out, inside))
        return [wire.pipeline(store), wire.buffer(wire.TILE_STAGE, 0, args), wire.use(out, 3), wire.dispatch_tile(TILE, TILE)]
    if again:
        seen = c.buffer(bytes(16384))
        c.commit(target_pass(t, w, h, clear=colour(clear), tile_size=(TILE, TILE)), wire.pipeline(tile(WAIT)),
                 wire.buffer(wire.TILE_STAGE, 0, seen), wire.dispatch_tile(TILE, TILE), look("cleared", clear), wire.end())
        want = b"".join(bytes(clear if x < w and y < h else past) for y in range(64) for x in range(64))
        c.check_buffer("waited", seen, 0, want, wire.spec(wire.UNSIGNED, 4, 4, 256))
    else:
        depth = "Depth32Float"
        larger = Attachment(c.texture(depth, 64, 64, usage=wire.RENDER_TARGET), clear=(1, 0, 0, 0))
        draw = c.pipeline(c.function(C.VS_POS, "vertex"), c.function(C.FS_CONST, "fragment"), [FMT], depth=DEPTH[depth])
        pos = c.buffer(C.clip_positions(ref.rect_tris(0, 0, w, h), w, h))
        c.commit(target_pass(t, w, h, clear=colour(clear), tile_size=(TILE, TILE), depth=larger), look("cleared", clear),
                 wire.pipeline(draw), wire.buffer(wire.VERTEX, 0, pos), wire.set_bytes(wire.FRAGMENT, 0, wire.f32(*colour(drawn))),
                 wire.draw(wire.TRIANGLE, 0, 6), look("drawn", drawn), wire.end())
    for label, out, inside in checks:
        want = b"".join(pack("<I", 1 + x + (y << 16)) + bytes(inside if x < w and y < h else past) for y in range(64) for x in range(64))
        c.check_buffer(label, out, 0, want + bytes([0xa5]) * 512, wire.spec(wire.UNSIGNED, 4, 4, 512))
    c.check("color", t, FMT, Image(w, h, colour(clear if again else drawn)))
    return c


CASES = [lambda: edge_case(64, 48), lambda: edge_case(47, 49), lambda: edge_case(64, 64), values_case,
         lambda: argument_case(False), lambda: argument_case(True)]
