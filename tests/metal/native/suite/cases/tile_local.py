"""Probes of tile functions whose threads meet at a barrier, for a trial driver (`tile.md`, "Barriers and threadgroup
memory"). Each function is straight-line code with one barrier, so a failure names one mechanism:

  tile_local_barrier    whole tiles, exchange through a device buffer: does the barrier hold every thread of a tile?
  tile_local_exchange   1 KiB at 16x16, exchange through threadgroup memory
  tile_local_full       4 KiB at 32x32, the same
  tile_local_fill       16 KiB at 32x32 beside a drawn colour attachment: do the two overlap?
  tile_local_partial    tile_local_full on 64x48, where the lower rows need the threads outside the framebuffer

Every value names the tile and the thread that wrote it, and every thread stores what it saw, so the buffers show which
threads missed the barrier and whose data they got instead."""
from struct import pack

from cases.common import *  # noqa: F401,F403
from cases.modern_tile_dispatch import FMT, apple_tile, codes
import case as C
import ref
import wire
from wire import TILE_STAGE

GUARD = 0xa5a5a5a5
GREEN = (0.0, 1.0, 0.0, 1.0)

BARRIER = """
struct IB { float4 color [[color(0)]]; };
kernel void @FN@(imageblock<IB, imageblock_layout_implicit> img, ushort2 lid [[thread_position_in_threadgroup]],
                 uint2 tg [[threadgroup_position_in_grid]], device uint *grid [[buffer(0)]]) {
    uint2 base = tg * 32u;
    uint2 p = base + uint2(lid);
    uint2 peer = base + 31u - uint2(lid);
    grid[p.y * 64u + p.x] = 0x10000u + p.y * 64u + p.x;
    threadgroup_barrier(mem_flags::mem_device);
    grid[4096u + p.y * 64u + p.x] = grid[peer.y * 64u + peer.x];
    IB o; o.color = float4(0, 1, 0, 1);
    img.write(o, lid);
}
"""


def tile_barrier():
    c = Case("tile_local_barrier", "modern", "whole 32x32 tiles: every thread writes a device word, meets the others "
             "at one barrier and stores the word of the opposite thread; no threadgroup memory")
    t = c.texture(FMT)
    fn = c.function(BARRIER, "tile")
    apple_tile(c, fn)
    pipeline = c.tile_pipeline(fn, [FMT])
    out = c.buffer(pack("<I", GUARD) * 8192)
    c.commit(target_pass(t, 64, 64), wire.pipeline(pipeline), wire.buffer(TILE_STAGE, 0, out),
             wire.dispatch_tile(32, 32), wire.end())
    for name, offset, mask in (("written", 0, 0), ("exchanged", 16384, 31)):
        c.check_buffer(name, out, offset, b"".join(pack("<I", 0x10000 + (y ^ mask) * 64 + (x ^ mask))
                                                   for y in range(64) for x in range(64)),
                       wire.spec(wire.UNSIGNED, 4, 4, 256))
    c.check("color", t, FMT, Image(64, 64, GREEN))
    return c


def exchange_source(side):
    return f"""
struct IB {{ float4 color [[color(0)]]; }};
kernel void @FN@(imageblock<IB, imageblock_layout_implicit> img, ushort2 lid [[thread_position_in_threadgroup]],
                 ushort li [[thread_index_in_threadgroup]], uint2 tg [[threadgroup_position_in_grid]],
                 device uint *out [[buffer(0)]], threadgroup uint *part [[threadgroup(0)]]) {{
    part[li] = 0x10000u + ((tg.y * 256u + tg.x) << 20) + li;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    uint2 p = tg * {side}u + uint2(lid);
    out[p.y * 64u + p.x] = part[{side * side - 1}u - li];
    IB o; o.color = float4(0, 1, 0, 1);
    img.write(o, lid);
}}
"""


def seed(tx, ty, li):
    return (0x10000 + ((ty * 256 + tx) << 20) + li) & 0xffffffff


def exchange(name, side, desc, h=64):
    c = Case(name, "modern", desc, h=h)
    t = c.texture(FMT)
    fn = c.function(exchange_source(side), "tile")
    apple_tile(c, fn)
    pipeline = c.tile_pipeline(fn, [FMT])
    size = 4 * side * side
    out = c.buffer(pack("<I", GUARD) * 4096)
    c.commit(target_pass(t, c.w, c.h, tile_size=(side, side), threadgroup_memory_length=size), wire.pipeline(pipeline),
             wire.buffer(TILE_STAGE, 0, out), wire.threadgroup_memory(TILE_STAGE, 0, size),
             wire.dispatch_tile(side, side), wire.end())
    words = [seed(x // side, y // side, side * side - 1 - (y % side * side + x % side))
             for y in range(64) for x in range(64)]
    c.check_buffer("exchanged", out, 0, pack("<4096I", *words), wire.spec(wire.UNSIGNED, 4, 4, 256))
    c.check("color", t, FMT, Image(c.w, c.h, GREEN))
    return c


def tile_exchange():
    return exchange("tile_local_exchange", 16, "16x16 tiles, 1 KiB of threadgroup memory: every thread writes its "
                    "word, meets the others at one barrier and stores the word of the opposite thread")


def tile_full():
    return exchange("tile_local_full", 32, "tile_local_exchange with 32x32 tiles and 4 KiB")


def tile_partial():
    return exchange("tile_local_partial", 32, "tile_local_full on 64x48: the threads of rows 48-63 have no pixel, and "
                    "the visible rows of their tiles need the words they write", h=48)


FILL = """
struct IB { float4 color [[color(0)]]; };
kernel void @FN@(imageblock<IB, imageblock_layout_implicit> img, ushort2 lid [[thread_position_in_threadgroup]],
                 ushort li [[thread_index_in_threadgroup]], uint2 tg [[threadgroup_position_in_grid]],
                 device uint *out [[buffer(0)]], threadgroup uint4 *part [[threadgroup(0)]]) {
    uint s = 0x10000u + ((tg.y * 256u + tg.x) << 20) + li;
    part[li] = uint4(s, s ^ 0x5a5a5a5au, s * 3u, ~s);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    IB v = img.read(lid);
    uint4 w = part[1023u - li];
    uint2 p = tg * 32u + uint2(lid);
    uint at = p.y * 64u + p.x;
    out[at] = pack_float_to_unorm4x8(v.color);
    out[4096u + at] = w.x;
    out[8192u + at] = w.y;
    out[12288u + at] = w.z;
    out[16384u + at] = w.w;
    IB o; o.color = float4(1.0 - v.color.r, v.color.g, v.color.b, 1.0);
    img.write(o, lid);
}
"""


def tile_fill():
    c = Case("tile_local_fill", "modern", "32x32 tiles, 16 KiB of threadgroup memory beside a drawn colour attachment: "
             "every thread fills its 16 bytes, meets the others at one barrier, then stores the colour its pixel had "
             "and the 16 bytes of the opposite thread, and rewrites the colour")
    t = c.texture(FMT)
    p = c.pipeline(c.function(C.VS_POS, "vertex"), c.function(C.FS_CONST, "fragment"), [FMT])
    fn = c.function(FILL, "tile")
    apple_tile(c, fn)
    pipeline = c.tile_pipeline(fn, [FMT])
    # 8x8 blocks of 64 colours, no two alike and none the clear colour.
    rects = [(8 * i, 8 * j, 8 * i + 8, 8 * j + 8) for j in range(8) for i in range(8)]
    cols = [codes(3 + 4 * k, 255 - 3 * k, 7 * k % 256, 255) for k in range(64)]
    pos = c.buffer(C.clip_positions([q for r in rects for q in ref.rect_tris(*r)], 64, 64))
    colors = c.buffer(C.colors_block(cols))
    out = c.buffer(pack("<I", GUARD) * (5 * 4096))
    draws = [[wire.buffer_offset(wire.FRAGMENT, 0, 256 * k), wire.draw(wire.TRIANGLE, 6 * k, 6)] for k in range(64)]
    c.commit(target_pass(t, 64, 64, tile_size=(32, 32), threadgroup_memory_length=16384), wire.pipeline(p),
             wire.buffer(wire.VERTEX, 0, pos), wire.buffer(wire.FRAGMENT, 0, colors), draws, wire.pipeline(pipeline),
             wire.buffer(TILE_STAGE, 0, out), wire.threadgroup_memory(TILE_STAGE, 0, 16384),
             wire.dispatch_tile(32, 32), wire.end())
    drawn = Image(64, 64, None)
    for r, col in zip(rects, cols):
        ref.fill_rect(drawn, *r, col)
    code = lambda px: sum(round(v * 255) << (8 * i) for i, v in enumerate(px))
    grid = [(x, y) for y in range(64) for x in range(64)]
    c.check_buffer("before", out, 0, pack("<4096I", *(code(drawn[x, y]) for x, y in grid)),
                   wire.spec(wire.UNSIGNED, 4, 4, 256))
    seeds = [seed(x // 32, y // 32, 1023 - (y % 32 * 32 + x % 32)) for x, y in grid]
    for k, (name, f) in enumerate((("x", lambda s: s), ("y", lambda s: s ^ 0x5a5a5a5a),
                                   ("z", lambda s: s * 3 & 0xffffffff), ("w", lambda s: s ^ 0xffffffff)), 1):
        c.check_buffer(name, out, 16384 * k, pack("<4096I", *map(f, seeds)), wire.spec(wire.UNSIGNED, 4, 4, 256))
    c.check("color", t, FMT, drawn.map(lambda v: (1 - round(v[0] * 255) / 255, v[1], v[2], 1.0)))
    return c


CASES = [tile_barrier, tile_exchange, tile_full, tile_fill, tile_partial]
