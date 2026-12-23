"""Measurements, not checks: what threads past the edge of a pass read where the rules of tile.md do not say. Build with
build.py OUT --family tile_measure. The checks named past_* expect one of the possible answers; either way the run is good,
and a mismatch leaves what was read in the run's dumps. The other checks have to pass.

  tile_measure_larger   a colour attachment larger than the pass, loaded and cleared
  tile_measure_reread   the thread's own colour and struct after it stored them, in the same dispatch
  tile_measure_partial  whether every thread past the edge of a multisampled pass runs, once. The driver refuses a function that
                        stores to memory there (tile.md), so this needs a test driver without that check"""
from struct import pack

import case as C
from cases.common import Case, target_pass
from cases.modern_tile_dispatch import FMT, TILE, apple_tile
from cases.tile_edges import READ_ALL
import wire

W, H, SIDE = 47, 49, 64
CLEAR = (40, 80, 120, 255)
GRID = [(x, y) for y in range(SIDE) for x in range(SIDE)]
COLOUR = tuple(v / 255 for v in CLEAR)

# `own` holds each thread's own position, which the compiler does not know: the load is a load.
REREAD = """
struct IB { float4 color [[color(0)]]; };
kernel void @FN@(imageblock<IB, imageblock_layout_implicit> img, ushort2 lid [[thread_position_in_threadgroup]],
                 uint2 at [[thread_position_in_grid]], device uint *out [[buffer(0)]],
                 const device ushort2 *own [[buffer(1)]]) {
    IB v; v.color = float4(float2(at * 4u), 51.0, 255.0) / 255.0;
    img.write(v, lid);
    out[at.y * 64u + at.x] = pack_float_to_unorm4x8(img.read(own[lid.y * 32u + lid.x]).color);
}
"""
REREAD_STRUCT = """
struct IB { uint n [[raster_order_group(0)]]; };
kernel void @FN@(imageblock<IB, imageblock_layout_explicit> img, ushort2 lid [[thread_position_in_threadgroup]],
                 uint2 at [[thread_position_in_grid]], device uint *out [[buffer(0)]],
                 const device ushort2 *own [[buffer(1)]]) {
    img.data(lid)->n = 1u + at.x + (at.y << 16);
    out[at.y * 64u + at.x] = img.data(own[lid.y * 32u + lid.x])->n;
}
"""


COUNT = """
struct IB { float4 color [[color(0)]]; };
kernel void @FN@(imageblock<IB, imageblock_layout_implicit> img, ushort2 lid [[thread_position_in_threadgroup]],
                 uint2 at [[thread_position_in_grid]], device atomic_uint *out [[buffer(0)]]) {
    atomic_fetch_add_explicit(&out[at.y * 64u + at.x], 1u, memory_order_relaxed);
}
"""


def tile(c, source):
    fn = c.function(source, "tile")
    apple_tile(c, fn)
    return c.tile_pipeline(fn, [FMT])


def look(c, pipeline, *more):
    out = c.buffer(bytes([0xa5]) * (4 * SIDE * SIDE))
    return out, [wire.pipeline(pipeline), wire.buffer(wire.TILE_STAGE, 0, out), *more, wire.dispatch_tile(TILE, TILE)]


def judge(c, label, inside, past, *, out=None, texture=None):
    """`inside` has to be right; `past` is one of the possible answers."""
    data = b"".join(inside(x, y) if x < W and y < H else past(x, y) for x, y in GRID)
    within = [x < W and y < H for x, y in GRID]
    for name, care in (("in_", within), ("past_", [not w for w in within])):
        if texture is None:
            c.check_buffer(name + label, out, 0, data, wire.spec(wire.UNSIGNED, 4, 4, 4 * SIDE, care=True), care)
        else:
            c.check_raw(name + label, texture, 4, wire.spec(wire.UNSIGNED, 1, 4, SIDE, care=True), data, care, SIDE, SIDE)


def larger():
    c = Case("tile_measure_larger", "modern", "MEASURES what threads past the edge of a 47x49 pass read in a 64x64 texture: "
             "loaded (past_loaded expects the texture there) and cleared (past_cleared expects the clear value), and "
             "whether the pass changes the texture there (past_kept_*)", SIDE, SIDE)
    read = tile(c, READ_ALL)
    texel = lambda x, y: bytes((x * 4, y * 4, 51, 255))
    clear = lambda x, y: bytes(CLEAR)
    bgra = lambda v: bytes((v[2], v[1], v[0], v[3]))
    for name, load, value in (("loaded", wire.LOAD, texel), ("cleared", wire.CLEAR, clear)):
        t = c.texture(FMT)
        c.upload(t, b"".join(bgra(texel(x, y)) for x, y in GRID), SIDE, SIDE)
        out, cmds = look(c, read)
        c.commit(target_pass(t, W, H, clear=COLOUR, load=load, tile_size=(TILE, TILE)), cmds, wire.end())
        judge(c, name, value, value, out=out)
        judge(c, "kept_" + name, lambda x, y: bgra(value(x, y)), lambda x, y: bgra(texel(x, y)), texture=t)
    return c


def reread():
    c = Case("tile_measure_reread", "modern", "MEASURES what threads past the edge of a 47x49 pass read of a colour and of a "
             "struct that they stored in the same dispatch: past_colour expects the clear value, past_struct zero", W, H)
    own = c.buffer(b"".join(pack("<HH", x, y) for y in range(TILE) for x in range(TILE)))
    at = wire.buffer(wire.TILE_STAGE, 1, own)
    # The driver takes a struct beside stores to memory only in a texture of whole tiles; the struct is in none.
    for name, source, size, inside, past in (
            ("colour", REREAD, (W, H), lambda x, y: bytes((x * 4, y * 4, 51, 255)), lambda x, y: bytes(CLEAR)),
            ("struct", REREAD_STRUCT, (SIDE, SIDE), lambda x, y: pack("<I", 1 + x + (y << 16)), lambda x, y: bytes(4))):
        t = c.texture(FMT, *size)
        out, cmds = look(c, tile(c, source), at)
        c.commit(target_pass(t, W, H, clear=COLOUR, tile_size=(TILE, TILE), imageblock_sample_length=8), cmds, wire.end())
        judge(c, name, inside, past, out=out)
    return c


def partial(n):
    def build():
        c = Case(f"tile_measure_partial_{n}x", "modern", f"MEASURES which threads run past the edge of a 47x49 pass with {n} samples a "
                 "pixel: each of the pass's whole tiles counts at its own place, and past_threads expects one everywhere", W, H)
        fn = c.function(COUNT, "tile")
        c.apple("tile_render", tile_function=fn, color_attachments=[{"pixel_format": FMT}], raster_sample_count=n,
                threadgroup_size_matches_tile_size=True)
        t, out = c.texture(FMT, W, H, samples=n), c.buffer(bytes(4 * SIDE * SIDE))
        size = {2: (TILE, TILE), 4: (32, 16)}[n]
        c.commit(target_pass(t, W, H, clear=COLOUR, samples=n), wire.pipeline(c.tile_pipeline(fn, [FMT], samples=n)),
                 wire.buffer(wire.TILE_STAGE, 0, out), wire.dispatch_tile(*size), wire.end())
        once = lambda x, y: pack("<I", 1)
        judge(c, "threads", once, once, out=out)
        return c
    build.__name__ = f"partial_{n}x"
    return build


CASES = [larger, reread, partial(2), partial(4)]
