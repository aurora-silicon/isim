"""Passes of one size in a row that keep one or both of two colours.

pass_sampled: three of them sample the colour that an earlier one drew, at the mirrored position, so nearly every texel comes from another
tile. It must be in memory by then, also where a draw that samples nothing comes first in the pass, and where the passes share a depth
attachment. A texel read too early is the clear colour, black or an older step's colour, none of which the picture has there. This tests the
order of passes: textures that can be sampled change their layout after each pass, and the driver never joins passes across that.

pass_joined: the same passes with plain colours only, in textures that nothing can sample, so no change of layout keeps a driver from
making one pass of the GPU out of several. If it does, it has to keep the colour that a pass leaves out, and to take in one that a pass
adds: the third pass adds the second colour, and its first draw writes only the first. The pictures say whether the result is right, not
whether passes were joined."""
from cases.common import *  # noqa: F401,F403
import case as C
import wire

FMT, OTHER = "RGBA8Unorm", "BGRA8Unorm"
W, H = 112, 72         # whole and partial tiles of every size
FIRST_CLEAR, OTHER_CLEAR = (0.2, 0.2, 0.2, 1.0), (0.4, 0.4, 0.4, 1.0)
FS_ONE = "fragment float4 @FN@(constant float4 *c [[buffer(0)]]) { return c[0]; }"
FS_BOTH = """
struct O { float4 a [[color(0)]]; float4 b [[color(1)]]; };
fragment O @FN@(constant float4 *c [[buffer(0)]]) { return {c[0], c[1]}; }
"""
FS_OTHER = "struct O { float4 b [[color(1)]]; };\nfragment O @FN@(constant float4 *c [[buffer(0)]]) { return {c[0]}; }"
# The texel at the mirrored position, its components in another order, so that a copy of the attachment itself is not right either
SAMPLE = "t.sample(s, float2(c[0].x < 0.0 ? -c[0].x - at.x : at.x, c[0].y < 0.0 ? -c[0].y - at.y : at.y)).gbra"
HEAD = "constexpr sampler s(coord::pixel, filter::nearest, address::clamp_to_edge);"
FS_ONE_SAMPLED = f"""
fragment float4 @FN@(float4 at [[position]], constant float4 *c [[buffer(0)]], texture2d<float> t [[texture(0)]]) {{
    {HEAD} return {SAMPLE}; }}
"""
FS_OTHER_SAMPLED = f"""
struct O {{ float4 b [[color(1)]]; }};
fragment O @FN@(float4 at [[position]], constant float4 *c [[buffer(0)]], texture2d<float> t [[texture(0)]]) {{
    {HEAD} return {{{SAMPLE}}}; }}
"""
FLIP_X, FLIP_Y, FLIP = (-W, 0, 0, 0), (0, -H, 0, 0), (-W, -H, 0, 0)


def scene(joined, depth):
    c = Case(("pass_joined" if joined else "pass_sampled") + "_depth" * depth, "pass_sampled", "six passes of one size in a command buffer that "
             "keep one or both of two colours" + (", drawn plainly" if joined else "; three sample the other one") + ", with one depth attachment" * depth, w=W, h=H)
    usage = dict(usage=wire.RENDER_TARGET) if joined else {}
    a, b = c.texture(FMT, **usage), c.texture(OTHER, **usage)
    d = c.texture("Depth32Float", usage=wire.RENDER_TARGET) if depth else 0
    raw = C.formats.DEPTH["Depth32Float"] if depth else 0
    less = c.depth_stencil("Less", True) if depth else 0
    vs = c.function(C.VS_POS, "vertex")
    P, first, other, both = PALETTE, [FMT], [None, OTHER], [FMT, OTHER]
    plain, two, fill = (c.pipeline(vs, c.function(f, "fragment"), colors, raw) for f, colors in ((FS_ONE, first), (FS_BOTH, both), (FS_OTHER, other)))
    writes = {plain: "a", two: "ab", fill: "b"}
    if joined:
        take, take_other = (plain, (P[11],), 0), (fill, (P[5],), 0)
        start = c.pipeline(vs, c.function(FS_BOTH, "fragment"), [FMT, C.Color(OTHER, mask=0)], raw)
        writes[start] = "a"
        added = [(start, (12, 30, 70, 58), 0.55, (P[7], P[10]), 0)]
    else:
        take, take_other = (c.pipeline(vs, c.function(f, "fragment"), colors, raw) for f, colors in ((FS_ONE_SAMPLED, first), (FS_OTHER_SAMPLED, other)))
        writes.update({take: "a", take_other: "b"})
        added = []
    sampled = lambda pipeline, rect, z, flip, tex: (pipeline[0], rect, z, *pipeline[1:]) if joined else (pipeline, rect, z, (flip,), tex)
    img_a, img_b = Image(W, H, FIRST_CLEAR), Image(W, H, OTHER_CLEAR)
    zs = [[1.0] * W for _ in range(H)]
    # the pass's colours, then its draws: pipeline, rectangle, depth, constants, the texture it samples
    steps = [
        ("ab", [(two, (0, 0, 60, 40), 0.8, (P[0], P[6]), 0), (two, (60, 0, W, 40), 0.8, (P[1], P[7]), 0),
                (two, (0, 40, 60, H), 0.8, (P[2], P[8]), 0), (two, (60, 40, W, H), 0.4, (P[3], P[9]), 0)]),
        ("a", [sampled(take, (8, 6, 88, 56), 0.6, FLIP_X, b)]),
        ("ab", added + [(two, (20, 20, 44, 64), 0.5, (P[4], P[5]), 0)]),
        ("b", [(fill, (50, 4, 100, 30), 0.45, (P[0],), 0), sampled(take_other, (32, 12, 104, 68), 0.42, FLIP_Y, a)]),
        ("a", [sampled(take, (30, 2, 110, 50), 0.3, FLIP, b)]),
        ("a", [(plain, (70, 30, 90, 70), 0.2, (P[10],), 0)]),
    ]
    points = [(x, y, z) for _, draws in steps for _, rect, z, _, _ in draws for x, y in ref.rect_tris(*rect)]
    verts, ops, at = c.buffer(clip_positions(points, W, H)), [], 0
    for i, (which, draws) in enumerate(steps):
        load = wire.LOAD if i else wire.CLEAR
        colors = [Attachment(a, load=load, clear=FIRST_CLEAR) if "a" in which else None]
        colors += [Attachment(b, load=load, clear=OTHER_CLEAR)] if "b" in which else []
        ops += [wire.render_pass(colors, W, H, depth=Attachment(d, load=load, clear=(1.0, 0, 0, 0)) if depth else None)]
        ops += [wire.dss(less)] if depth else []
        for pipeline, rect, z, constants, tex in draws:
            ops += [wire.pipeline(pipeline), wire.buffer(VERTEX, 0, verts), wire.set_bytes(FRAGMENT, 0, b"".join(f32(*v) for v in constants))]
            ops += [wire.texture(FRAGMENT, 0, tex)] if tex else []
            ops += [wire.draw(TRIANGLE, at, 6)]
            at += 6
            source = {a: img_a, b: img_b}.get(tex)
            for y in range(rect[1], rect[3]):
                for x in range(rect[0], rect[2]):
                    if depth and z >= zs[y][x]:
                        continue
                    zs[y][x] = z
                    if tex:
                        fx, fy = constants[0][:2]
                        t = source[W - 1 - x if fx else x, H - 1 - y if fy else y]
                        values = [(t[1], t[2], t[0], t[3])]
                    else:
                        values = list(constants)
                    for name, v in zip(writes[pipeline], values):
                        (img_a if name == "a" else img_b)[x, y] = v
        ops += [wire.end()]
    c.commit(ops)
    c.check("first", a, FMT, img_a)
    c.check("other", b, OTHER, img_b)
    return c


CASES = [lambda joined=joined, depth=depth: scene(joined, depth) for joined in (False, True) for depth in (False, True)]
