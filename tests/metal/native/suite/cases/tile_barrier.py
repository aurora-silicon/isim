"""Standalone tile-wide rendezvous check. No local-memory allocation or attachment reads."""
from struct import pack

from cases.common import Case, Image, target_pass
from cases.modern_tile_dispatch import FMT, TILE, apple_tile
import wire


EXCHANGE = """
struct IB { float4 color [[color(0)]]; };
kernel void @FN@(imageblock<IB, imageblock_layout_implicit> img, ushort2 lid [[thread_position_in_threadgroup]],
                 uint2 tg [[threadgroup_position_in_grid]], device uint *grid [[buffer(0)]]) {
    uint2 base = tg * 32u;
    uint2 p = base + uint2(lid);
    uint2 peer = base + 31u - uint2(lid);
    grid[p.y * 96u + p.x] = 1u + p.x + (p.y << 16);
    threadgroup_barrier(mem_flags::mem_device);
    uint word = grid[peer.y * 96u + peer.x];
    grid[96u * 96u + p.y * 96u + p.x] = word;
    IB v;
    v.color = float4(0, 1, 0, 1);
    img.write(v, lid);
}
"""


def exchange():
    # Original and reflected output planes both have a guard tile on two sides.
    # The lower 16 visible rows consume data written by the padded rows.
    c = Case("tile_barrier_exchange", "modern", "opposite tile lanes exchange device writes after a barrier", 64, 48)
    texture = c.texture(FMT)
    fn = c.function(EXCHANGE, "tile")
    apple_tile(c, fn)
    pipeline = c.tile_pipeline(fn, [FMT])
    stride = 3 * TILE
    plane = 4 * stride * stride
    out = c.buffer(bytes([0xa5]) * (2 * plane))
    c.commit(target_pass(texture, c.w, c.h), wire.pipeline(pipeline),
             wire.buffer(wire.TILE_STAGE, 0, out), wire.dispatch_tile(TILE, TILE), wire.end())
    for name, offset, mask in (("written", 0, 0), ("exchanged", plane, TILE - 1)):
        words = b"".join(pack("<I", 1 + (x ^ mask) + ((y ^ mask) << 16)
                              if x < 64 and y < 64 else 0xa5a5a5a5)
                         for y in range(stride) for x in range(stride))
        c.check_buffer(name, out, offset, words, wire.spec(wire.UNSIGNED, 4, 4, 4 * stride))
    c.check("color", texture, FMT, Image(c.w, c.h, (0.0, 1.0, 0.0, 1.0)))
    return c


CASES = [exchange]
