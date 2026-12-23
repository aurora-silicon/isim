"""The tile size of a pass that names none, with a tile dispatch in it: libsimshim's encoder answers it as tileWidth and
tileHeight (simshim_tilestream.h `xt_tile_size`), the app hands it to dispatchThreadsPerTile:, and mtlvk begins the pass
so (conn/tile.rs `tile_size`). Up to 32 bytes a pixel the tile is 32 x 32, above that 16 x 16, where the driver's own
choice for a pass without a tile dispatch is larger.

Each case draws a rectangle into every colour, runs a tile function that rewrites every pixel from the drawn value, its
position in the tile and its tile, and draws another. A pass begun with another tile than the dispatch names has other
positions and tiles, so other pixels."""
import case as C
from cases.common import Attachment, Case, Image, ref, wire
from formats import FORMATS

W, H = 80, 48          # 3 x 2 tiles of 32 x 32, or 5 x 3 of 16 x 16; the last column and row of the larger ones partial
CLEAR, DRAWN, LAST = 64.0, 8.0, 2.0
BEFORE, AFTER = (4, 6, 70, 40), (36, 2, 44, 46)

FS = """
struct O { %s };
fragment O @FN@(float4 at [[position]], constant float &v [[buffer(0)]]) {
    O o;
    %s
    return o;
}
"""

TS = """
struct IB { %s };
kernel void @FN@(imageblock<IB, imageblock_layout_implicit> img, ushort2 lid [[thread_position_in_threadgroup]],
                 uint2 tile [[threadgroup_position_in_grid]]) {
    IB v = img.read(lid);
    %s
    img.write(v, lid);
}
"""


def case(name, about, formats, side, **tile):
    """`formats` of the colour attachments, all float; `side` the dispatch's; `tile` the pass's own tile properties."""
    fmts = [FORMATS[f] for f in formats]
    c = Case(f"tile_size_{name}", "modern", about, W, H)
    every = range(len(formats))
    textures = [c.texture(f) for f in formats]
    fields = " ".join(f"float4 c{i} [[color({i})]];" for i in every)
    draw = c.pipeline(c.function(C.VS_POS, "vertex"),
                      c.function(FS % (fields, " ".join(f"o.c{i} = v + {i}.0;" for i in every)), "fragment"), formats)
    # The drawn value, at most 71, and 128 x the tile (at most 14: exact in a half); the position in the tile
    rewrite = " ".join(f"v.c{i} += float4(128.0 * float(tile.x + 5u * tile.y), lid.x, lid.y, lid.x + 32u * lid.y);" for i in every)
    fn = c.function(TS % (fields, rewrite), "tile")
    c.apple("tile_render", tile_function=fn, color_attachments=[{"pixel_format": f} for f in formats], raster_sample_count=1,
            threadgroup_size_matches_tile_size=True)
    pipeline = c.tile_pipeline(fn, formats)
    pos = c.buffer(C.clip_positions([p for r in (BEFORE, AFTER) for p in ref.rect_tris(*r)], W, H))
    c.commit(wire.render_pass([Attachment(t, clear=(CLEAR,) * 4) for t in textures], W, H, **tile),
             wire.pipeline(draw), wire.buffer(wire.VERTEX, 0, pos), wire.set_bytes(wire.FRAGMENT, 0, wire.f32(DRAWN)),
             wire.draw(wire.TRIANGLE, 0, 6),
             wire.pipeline(pipeline), wire.dispatch_tile(side, side),
             wire.pipeline(draw), wire.buffer(wire.VERTEX, 0, pos), wire.set_bytes(wire.FRAGMENT, 0, wire.f32(LAST)),
             wire.draw(wire.TRIANGLE, 6, 6), wire.end())
    inside = lambda r, x, y: r[0] <= x < r[2] and r[1] <= y < r[3]
    for i in every:
        image = Image(W, H, None)
        for y in range(H):
            for x in range(W):
                v = DRAWN + i if inside(BEFORE, x, y) else CLEAR
                lx, ly = x % side, y % side
                image[x, y] = (LAST + i,) * 4 if inside(AFTER, x, y) else (
                    v + 128 * (x // side + 5 * (y // side)), v + lx, v + ly, v + lx + 32 * ly)
        c.check(f"color{i}", textures[i], fmts[i], image)
    return c


CASES = [
    lambda: case("32_bytes", "two RGBA32Float colours, 32 bytes a pixel, the most of a 32 x 32 tile", ["RGBA32Float"] * 2, 32),
    lambda: case("40_bytes", "five RGBA16Float colours, 40 bytes a pixel: 16 x 16", ["RGBA16Float"] * 5, 16),
    lambda: case("48_bytes", "three RGBA32Float colours, 48 bytes a pixel: 16 x 16", ["RGBA32Float"] * 3, 16),
    lambda: case("sample_length", "one RGBA16Float colour and an imageblockSampleLength of 40: 16 x 16", ["RGBA16Float"], 16,
                 imageblock_sample_length=40),
    lambda: case("sample_length_below", "three RGBA32Float colours and an imageblockSampleLength of 4, less than they "
                 "hold: 16 x 16", ["RGBA32Float"] * 3, 16, imageblock_sample_length=4),
    lambda: case("sample_length_wide", "one RGBA32Float colour and an imageblockSampleLength of 40: 16 x 16", ["RGBA32Float"], 16,
                 imageblock_sample_length=40),
    lambda: case("named_wide", "one RGBA32Float colour in a pass that names 16 x 16", ["RGBA32Float"], 16, tile_size=(16, 16)),
    lambda: case("named", "one RGBA16Float colour in a pass that names 16 x 16", ["RGBA16Float"], 16, tile_size=(16, 16)),
]
