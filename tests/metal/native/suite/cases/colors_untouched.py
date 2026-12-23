"""A pass that loads and stores its colours and changes none of them.

The first pass gives every colour its own value at each pixel. The second one loads them, makes a draw without a fragment function, whose
samples are counted, and stores them. It has a command buffer of its own, because a driver may join two passes of one command buffer.
Afterwards the count must be right and every colour must hold what the first pass drew. A driver may leave out such a load and store
altogether; it must then leave the memory alone too. Two of the passes name a tile of 16 x 16 pixels, because a driver chooses a larger one
where it can and may end a pass in small tiles differently."""
from cases.common import *  # noqa: F401,F403
import case as C
import wire

W, H = 80, 48
COUNTED = (4, 6, 70, 40)


def value(i, x, y):
    """The bytes of colour i at a pixel."""
    return x ^ (37 * i & 127), y ^ (59 * i & 127), (x + 3 * y + 11 * i) & 255, 255 - i


def scene(name, about, fmt, count, **tile):
    c = Case(f"colors_untouched_{name}", "colors_untouched", about, w=W, h=H)
    every = range(count)
    colors = [c.texture(fmt, usage=wire.RENDER_TARGET) for _ in every]
    vs = c.function(C.VS_POS, "vertex")
    fields = " ".join(f"float4 c{i} [[color({i})]];" for i in every)
    bytes_of = " ".join(f"o.c{i} = float4(float(p.x ^ {37 * i & 127}u), float(p.y ^ {59 * i & 127}u), "
                        f"float((p.x + 3u * p.y + {11 * i}u) & 255u), {255 - i}.0) / 255.0;" for i in every)
    draw = c.pipeline(vs, c.function(f"struct O {{ {fields} }};\nfragment O @FN@(float4 at [[position]]) {{\n"
                                     f"    uint2 p = uint2(at.xy); O o; {bytes_of} return o; }}", "fragment"), [fmt] * count)
    alone = c.pipeline(vs, 0, [Color(fmt, mask=0) for _ in every])
    pos = c.buffer(clip_positions([p for r in ((0, 0, W, H), COUNTED) for p in ref.rect_tris(*r)], W, H))
    samples = c.buffer(u32(*[7] * 4))
    c.commit(wire.render_pass([Attachment(t, clear=PALETTE[4]) for t in colors], W, H),
             wire.pipeline(draw), wire.buffer(VERTEX, 0, pos), wire.draw(TRIANGLE, 0, 6), wire.end())
    c.commit(wire.visibility_buffer(samples), wire.render_pass([Attachment(t, load=wire.LOAD) for t in colors], W, H, **tile),
             wire.pipeline(alone), wire.visibility(wire.VIS_COUNTING, 0), wire.buffer(VERTEX, 0, pos), wire.draw(TRIANGLE, 6, 6),
             wire.visibility(wire.VIS_OFF, 0), wire.end())
    x0, y0, x1, y1 = COUNTED
    c.check_buffer("samples", samples, 0, u32((x1 - x0) * (y1 - y0), 0), wire.spec(wire.UNSIGNED, 4, 4, 2))
    for i, t in enumerate(colors):
        image = Image(W, H, None)
        image.px = [tuple(b / 255 for b in value(i, x, y)) for y in range(H) for x in range(W)]
        c.check(f"color{i}", t, fmt, image, tol=1e-4 if fmt == "RGBA32Float" else 0)
    return c


CASES = [
    lambda: scene("wide", "three RGBA32Float colours, 48 bytes a pixel, loaded, not drawn and stored, in a pass that names a tile of 16 x 16", "RGBA32Float", 3,
                  tile_size=(16, 16)),
    lambda: scene("named", "one RGBA8Unorm colour, loaded, not drawn and stored, in a pass that names a tile of 16 x 16", "RGBA8Unorm", 1, tile_size=(16, 16)),
    lambda: scene("two", "two RGBA8Unorm colours, loaded, not drawn and stored, in the driver's own tile", "RGBA8Unorm", 2),
]
