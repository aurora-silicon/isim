"""Mesh functions that choose the layer ([[render_target_array_index]]) and the viewport ([[viewport_array_index]]) of a primitive.

The worker gives the vertices that choice (meshlayer.py) in one of two forms: a word for the whole threadgroup, where every
primitive provably has the same layer and viewport, and else vertices of its own for each primitive. `group` cases take the
first, `each` cases the second."""
from cases.common import *  # noqa: F401,F403
from cases.mesh_outputs import D32, PTS, point_source, points_buffer, squares
from cases.mesh_shapes import FMT, mesh_pipe, rect_source, rects_buffer
from cases.modern_family import LOCAL, QUADS, SCISSORS, _vp_cover
from cases.visibility import _depth_att
import case as C
import formats
import ref
import wire
from fractions import Fraction as Fr
from formats import DEPTH

LAYER = "struct P { uint layer [[render_target_array_index]]; };"
VIEWPORT = "struct P { uint at [[viewport_array_index]]; };"
INDICES = ", constant uint *to [[buffer(1)]]"
FS_LAYER = """
fragment float4 @FN@(uint layer [[render_target_array_index]], constant float4 *colors [[buffer(0)]]) { return colors[layer]; }
"""
FS_VIEWPORT = """
fragment float4 @FN@(uint at [[viewport_array_index]], constant float4 *colors [[buffer(0)]]) { return colors[at]; }
"""
FS_RECORD = """
struct P { float4 color [[flat]]; }; struct I { P p; };
fragment float4 @FN@(I in [[stage_in]]) { return in.p.color; }
"""
RECTS = [(2, 3, 20, 17), (9, 12, 30, 29), (15, 1, 31, 9)]
COLORS = [PALETTE[k] for k in (1, 4, 7, 9, 2, 5)]


def to_group(what="layer"):
    return dict(ptype="P", args=INDICES, pset=f"P q; q.{what} = to[g]; m.set_primitive(t, q);")


def to_each(what="layer"):
    return dict(ptype="P", args=INDICES, pset=f"P q; q.{what} = to[2 * g + t]; m.set_primitive(t, q);")


def halves(r):
    """The two triangles of mesh_shapes.RECT."""
    x0, y0, x1, y1 = r
    return [[(x0, y0), (x1, y0), (x0, y1)], [(x1, y0), (x0, y1), (x1, y1)]]


def slices(c, t, n, draw):
    """Check each of n slices of a 32x32 target: draw(image, slice) paints what is in it."""
    for s in range(n):
        img = Image(32, 32, CLEAR)
        draw(img, s)
        c.check(f"slice{s}", t, FMT, img, slice=s)


def layered(name, about, to, each=False, n=3, fs=FS_LAYER, source=None, rects=RECTS, ttype=wire.TEX_2D_ARRAY, threads=4, behind=False, **parts):
    """The rectangles, a threadgroup each, into the slices `to`: one a threadgroup, or with `each` one a triangle. `behind`: `to` lies
    behind a pointer in an argument buffer."""
    def make():
        c = Case(f"mesh_layer_{name}", "modern", about, w=32, h=32)
        t = c.texture(FMT, 32, 32, ttype=ttype, array=n)
        code = source or rect_source(pstruct=LAYER, **{**(to_each() if each else to_group()), **parts})
        p = mesh_pipe(c, c.function(code, "mesh"), c.function(fs, "fragment"), [FMT], threads=(0, threads))
        colors = COLORS[:n] if fs == FS_LAYER else [COLORS[0]] * n
        bound = [wire.mesh_bytes(wire.MESH_STAGE, 1, u32(*to))]
        if behind:
            far, table = c.buffer(u32(*to, *[0] * (4 - len(to) % 4))), c.buffer(bytes(16))
            c.patch(table, 0, far)
            bound = [wire.use(far), wire.mesh_buffer(wire.MESH_STAGE, 1, table)]
        c.commit(wire.render_pass([Attachment(t, clear=CLEAR)], 32, 32, layers=n), wire.pipeline(p),
                 wire.mesh_buffer(wire.MESH_STAGE, 0, rects_buffer(c, rects)), *bound,
                 wire.set_bytes(FRAGMENT, 0, f32(*(v for color in colors for v in color))),
                 wire.draw_mesh_threadgroups((len(rects), 1, 1), (1, 1, 1), (threads, 1, 1)), wire.end())

        def draw(img, s):
            for g, r in enumerate(rects):
                if not each and to[g] == s:
                    ref.fill_rect(img, *r, colors[s])
                for k, tri in enumerate(halves(r) if each else []):
                    if to[2 * g + k] == s:
                        ref.fill_tri(img, tri, colors[s])
        slices(c, t, n, draw)
        return c
    make.__name__ = name
    return make


# A 7 x 7 grid of squares over each rectangle: more triangles than 256 vertices of their own could hold.
MESHLET = """
struct V { float4 pos [[position]]; };
""" + LAYER + """
using M = mesh<V, P, 64, 98, topology::triangle>;
[[mesh]] void @FN@(M m, uint t [[thread_index_in_threadgroup]], uint n [[threads_per_threadgroup]], uint3 g [[threadgroup_position_in_grid]],
                   constant float4 *rects [[buffer(0)]], constant uint *to [[buffer(1)]]) {
    float4 r = rects[g.x];
    for (uint i = t; i < 64; i += n) {
        V v; v.pos = float4(mix(r.xy, r.zw, float2(i % 8, i / 8) / 7.0), 0.0, 1.0); m.set_vertex(i, v);
    }
    for (uint i = t; i < 98; i += n) {
        uint q = i / 2, a = q / 7 * 8 + q % 7;
        m.set_index(3 * i, i & 1 ? a + 1 : a); m.set_index(3 * i + 1, i & 1 ? a + 9 : a + 1); m.set_index(3 * i + 2, a + 8);
        P p; p.layer = to[g.x]; m.set_primitive(i, p);
    }
    if (t == 0) m.set_primitive_count(98);
}
"""
BEHIND = MESHLET.replace("\nusing M", "\nstruct Scene { device uint *to; };\nusing M").replace(
    "constant uint *to [[buffer(1)]]", "constant Scene &scene [[buffer(1)]]").replace("= to[", "= scene.to[")
# Six triangles of a strip, one for each face, with a colour of their own.
FACES = """
struct V { float4 pos [[position]]; };
struct P { ushort face [[render_target_array_index]]; float4 color [[flat]]; };
using M = mesh<V, P, 8, 6, topology::triangle>;
[[mesh]] void @FN@(M m, uint t [[thread_index_in_threadgroup]]) {
    if (t < 8) { V v; v.pos = float4((2.0 + 4.0 * t) / 16.0 - 1.0, t & 1 ? -0.875 : 0.875, 0.0, 1.0); m.set_vertex(t, v); }
    if (t < 6) {
        m.set_index(3 * t, t); m.set_index(3 * t + 1, t + 1); m.set_index(3 * t + 2, t + 2);
        P p; p.face = 5 - t; p.color = float4(t / 16.0, 1.0, 0.25, 1.0); m.set_primitive(t, p);
    }
    if (t == 0) m.set_primitive_count(6);
}
"""


def cube():
    c = Case("mesh_layer_cube", "modern", "one threadgroup whose six triangles share vertices and go to the six faces of a cube, a face "
             "each, with a colour of the primitive", w=32, h=32)
    t = c.texture(FMT, 32, 32, ttype=wire.TEX_CUBE)
    p = mesh_pipe(c, c.function(FACES, "mesh"), c.function(FS_RECORD, "fragment"), [FMT], threads=(0, 8))
    c.commit(wire.render_pass([Attachment(t, clear=CLEAR)], 32, 32, layers=6), wire.pipeline(p),
             wire.draw_mesh_threadgroups((1, 1, 1), (1, 1, 1), (8, 1, 1)), wire.end())
    at = [(2 + 4 * k, 30 if k & 1 else 2) for k in range(8)]
    slices(c, t, 6, lambda img, s: ref.fill_tri(img, at[5 - s:8 - s], ((5 - s) / 16, 1.0, 0.25, 1.0)))
    return c


def shadow():
    c = Case("mesh_layer_shadow", "modern", "the cascades of a shadow map: a depth array alone, no fragment function, a rectangle and a "
             "depth for each threadgroup's slice", w=32, h=32)
    d, to, zs = c.texture(D32, 32, 32, ttype=wire.TEX_2D_ARRAY, array=3), [2, 0, 2], [0.25, 0.5, 0.75]
    source = rect_source(pstruct=LAYER, **{**to_group(), "args": INDICES + ", constant float *depth [[buffer(2)]]"}, z="depth[g]")
    p = mesh_pipe(c, c.function(source, "mesh"), 0, [], threads=(0, 4), depth=DEPTH[D32])
    c.commit(wire.render_pass([], 32, 32, layers=3, depth=_depth_att(d, 1.0)), wire.pipeline(p), wire.dss(c.depth_stencil("Less", True)),
             wire.mesh_buffer(wire.MESH_STAGE, 0, rects_buffer(c, RECTS)), wire.mesh_bytes(wire.MESH_STAGE, 1, u32(*to)),
             wire.mesh_bytes(wire.MESH_STAGE, 2, f32(*zs)), wire.draw_mesh_threadgroups((3, 1, 1), (1, 1, 1), (4, 1, 1)), wire.end())
    for s in range(3):
        values = Image(32, 32, 1.0)
        for r, layer, z in reversed(list(zip(RECTS, to, zs))):   # the nearest last
            if layer == s:
                ref.fill_rect(values, *r, z)
        c.check_raw(f"slice{s}", d, 4, wire.spec(wire.FLOAT, 4, 4, 32, 0.0), b"".join(formats.depth_value(DEPTH[D32], z) for z in values.px),
                    [True] * 1024, 32, 32, slice=s)
    return c


def points():
    c = Case("mesh_layer_points", "modern", "points with a size, a clip distance and a layer of their own: the size, the layer and the "
             "distance are three words of a vertex", w=32, h=32)
    t = c.texture(FMT, 32, 32, ttype=wire.TEX_2D_ARRAY, array=3)
    source = point_source(vfields="float clip [[clip_distance]] [1];", vset="v.pos.z = 0.0; v.clip[0] = p[t].w;", ptype="P",
                          pstruct=LAYER, pset="P q; q.layer = t % 3; m.set_primitive(t, q);")
    p = mesh_pipe(c, c.function(source, "mesh"), c.function(FS_LAYER, "fragment"), [FMT], threads=(0, len(PTS)))
    at = [(5.5, 5.5, 1), (12, 12, 2), (20.5, 20.5, 3), (28, 28, 4), (22.5, 8.5, 5), (6, 20, 2), (8, 28, 4)]
    ds = [1.0, 0.5, 0.25, -1.0, 1.0, 1.0, 0.125]
    c.commit(wire.render_pass([Attachment(t, clear=CLEAR)], 32, 32, layers=3), wire.pipeline(p),
             wire.mesh_buffer(wire.MESH_STAGE, 0, points_buffer(c, at, ds)),
             wire.set_bytes(FRAGMENT, 0, f32(*(v for color in COLORS[:3] for v in color))),
             wire.draw_mesh_threadgroups((1, 1, 1), (1, 1, 1), (len(PTS), 1, 1)), wire.end())
    slices(c, t, 3, lambda img, s: squares(img, [q for k, q in enumerate(at) if k % 3 == s and ds[k] > 0], COLORS[s]))
    return c


def clipped():
    c = Case("mesh_layer_clip", "modern", "two clip distances behind the layer of a threadgroup, and a coordinate before it", w=32, h=32)
    t = c.texture(FMT, 32, 32, ttype=wire.TEX_2D_ARRAY, array=3)
    fs = c.function("""
struct I { float4 pos [[position]]; float2 uv; };
fragment float4 @FN@(I in [[stage_in]]) { return float4(floor(in.uv * 32.0) / 255.0, 0.0, 1.0); }
""", "fragment")
    source = rect_source(pstruct=LAYER, **to_group(), vfields="float2 uv; float clip [[clip_distance]] [2];",
                         vset="v.uv = float2(v.pos.x * 0.5 + 0.5, 0.5 - v.pos.y * 0.5); v.clip[0] = v.uv.x - 0.375; v.clip[1] = 0.75 - v.uv.y;")
    p = mesh_pipe(c, c.function(source, "mesh"), fs, [FMT], threads=(0, 4))
    to = [1, 2, 0]
    c.commit(wire.render_pass([Attachment(t, clear=CLEAR)], 32, 32, layers=3), wire.pipeline(p),
             wire.mesh_buffer(wire.MESH_STAGE, 0, rects_buffer(c, RECTS)), wire.mesh_bytes(wire.MESH_STAGE, 1, u32(*to)),
             wire.draw_mesh_threadgroups((3, 1, 1), (1, 1, 1), (4, 1, 1)), wire.end())
    slices(c, t, 3, lambda img, s: ref.fill_rect(img, *RECTS[to.index(s)], lambda x, y: (x / 255, y / 255, 0.0, 1.0) if x >= 12 and y < 24 else CLEAR))
    return c


def culled():
    c = Case("mesh_layer_culled", "modern", "triangles with a layer of their own, one of each two [[primitive_culled]]", w=32, h=32)
    t, to = c.texture(FMT, 32, 32, ttype=wire.TEX_2D_ARRAY, array=3), [0, 1, 2, 0, 1, 2]
    source = rect_source(ptype="P", args=INDICES, pstruct="struct P { uint layer [[render_target_array_index]]; bool out [[primitive_culled]]; };",
                         pset="P q; q.layer = to[2 * g + t]; q.out = ((g + t) & 1) != 0; m.set_primitive(t, q);")
    p = mesh_pipe(c, c.function(source, "mesh"), c.function(FS_LAYER, "fragment"), [FMT], threads=(0, 4))
    c.commit(wire.render_pass([Attachment(t, clear=CLEAR)], 32, 32, layers=3), wire.pipeline(p),
             wire.mesh_buffer(wire.MESH_STAGE, 0, rects_buffer(c, RECTS)), wire.mesh_bytes(wire.MESH_STAGE, 1, u32(*to)),
             wire.set_bytes(FRAGMENT, 0, f32(*(v for color in COLORS[:3] for v in color))),
             wire.draw_mesh_threadgroups((3, 1, 1), (1, 1, 1), (4, 1, 1)), wire.end())

    def draw(img, s):
        for g, r in enumerate(RECTS):
            for k, tri in enumerate(halves(r)):
                if to[2 * g + k] == s and not (g + k) & 1:
                    ref.fill_tri(img, tri, COLORS[s])
    slices(c, t, 3, draw)
    return c


def payload():
    c = Case("mesh_layer_payload", "modern", "an object function that asks for a mesh threadgroup for each of three layers and names them in its "
             "payload", w=32, h=32)
    t, to = c.texture(FMT, 32, 32, ttype=wire.TEX_2D_ARRAY, array=3), [1, 2, 0]
    os_ = c.function("""
struct D { uint to[3]; };
[[object]] void @FN@(object_data D &d [[payload]], mesh_grid_properties grid, uint t [[thread_index_in_threadgroup]],
                     constant uint *to [[buffer(0)]]) {
    if (t < 3) d.to[t] = to[t];
    if (t == 0) grid.set_threadgroups_per_grid(uint3(3, 1, 1));
}
""", "object")
    source = rect_source(pstruct="struct D { uint to[3]; }; " + LAYER, ptype="P", args=", object_data const D &d [[payload]]",
                         pset="P q; q.layer = d.to[g]; m.set_primitive(t, q);")
    p = mesh_pipe(c, c.function(source, "mesh"), c.function(FS_LAYER, "fragment"), [FMT], object_=os_, threads=(4, 4), payload=12)
    c.commit(wire.render_pass([Attachment(t, clear=CLEAR)], 32, 32, layers=3), wire.pipeline(p),
             wire.mesh_bytes(wire.OBJECT_STAGE, 0, u32(*to)), wire.mesh_buffer(wire.MESH_STAGE, 0, rects_buffer(c, RECTS)),
             wire.set_bytes(FRAGMENT, 0, f32(*(v for color in COLORS[:3] for v in color))),
             wire.draw_mesh_threadgroups((1, 1, 1), (4, 1, 1), (4, 1, 1)), wire.end())
    slices(c, t, 3, lambda img, s: ref.fill_rect(img, *RECTS[to.index(s)], COLORS[s]))
    return c


def payload_each():
    c = Case("mesh_layer_payload_each", "modern", "an object function that names a layer for each triangle in its payload: the two of a mesh "
             "threadgroup go to different layers", w=32, h=32)
    t, to = c.texture(FMT, 32, 32, ttype=wire.TEX_2D_ARRAY, array=3), [1, 2, 0, 1, 2, 0]
    os_ = c.function("""
struct D { uint to[6]; };
[[object]] void @FN@(object_data D &d [[payload]], mesh_grid_properties grid, uint t [[thread_index_in_threadgroup]],
                     constant uint *to [[buffer(0)]]) {
    if (t == 0) { for (uint i = 0; i < 6; i++) d.to[i] = to[i]; grid.set_threadgroups_per_grid(uint3(3, 1, 1)); }
}
""", "object")
    source = rect_source(pstruct="struct D { uint to[6]; }; " + LAYER, ptype="P", args=", object_data const D &d [[payload]]",
                         pset="P q; q.layer = d.to[2 * g + t]; m.set_primitive(t, q);")
    p = mesh_pipe(c, c.function(source, "mesh"), c.function(FS_LAYER, "fragment"), [FMT], object_=os_, threads=(4, 4), payload=24)
    c.commit(wire.render_pass([Attachment(t, clear=CLEAR)], 32, 32, layers=3), wire.pipeline(p),
             wire.mesh_bytes(wire.OBJECT_STAGE, 0, u32(*to)), wire.mesh_buffer(wire.MESH_STAGE, 0, rects_buffer(c, RECTS)),
             wire.set_bytes(FRAGMENT, 0, f32(*(v for color in COLORS[:3] for v in color))),
             wire.draw_mesh_threadgroups((1, 1, 1), (4, 1, 1), (4, 1, 1)), wire.end())

    def draw(img, s):
        for g, r in enumerate(RECTS):
            for k, tri in enumerate(halves(r)):
                if to[2 * g + k] == s:
                    ref.fill_tri(img, tri, COLORS[s])
    slices(c, t, 3, draw)
    return c


def mixed():
    c = Case("mesh_layer_mixed", "modern", "a mesh function with a layer, one without, and the first again, in one pass of three layers: the one "
             "without draws into layer 0", w=32, h=32)
    t = c.texture(FMT, 32, 32, ttype=wire.TEX_2D_ARRAY, array=3)
    fs = c.function(C.FS_CONST, "fragment")
    to = mesh_pipe(c, c.function(rect_source(pstruct=LAYER, **to_group()), "mesh"), fs, [FMT], threads=(0, 4))
    plain = mesh_pipe(c, c.function(rect_source(), "mesh"), fs, [FMT], threads=(0, 4))
    ops, drawn = [], [(to, 2), (plain, 0), (to, 1)]
    for k, (p, layer) in enumerate(drawn):
        ops += [wire.pipeline(p), wire.mesh_buffer(wire.MESH_STAGE, 0, rects_buffer(c, [RECTS[k]])), wire.mesh_bytes(wire.MESH_STAGE, 1, u32(layer)),
                wire.set_bytes(FRAGMENT, 0, f32(*COLORS[k])), wire.draw_mesh_threadgroups((1, 1, 1), (1, 1, 1), (4, 1, 1))]
    c.commit(wire.render_pass([Attachment(t, clear=CLEAR)], 32, 32, layers=3), ops, wire.end())
    slices(c, t, 3, lambda img, s: [ref.fill_rect(img, *RECTS[k], COLORS[k]) for k, (_, layer) in enumerate(drawn) if layer == s])
    return c


def flat():
    c = Case("mesh_layer_flat", "modern", "a mesh function that writes layer 0 into a target that is no array", w=32, h=32)
    t = c.texture(FMT, 32, 32)
    p = mesh_pipe(c, c.function(rect_source(pstruct=LAYER, **to_group()), "mesh"), c.function(C.FS_CONST, "fragment"), [FMT], threads=(0, 4))
    c.commit(target_pass(t, 32, 32), wire.pipeline(p), wire.mesh_buffer(wire.MESH_STAGE, 0, rects_buffer(c, RECTS)),
             wire.mesh_bytes(wire.MESH_STAGE, 1, u32(0, 0, 0)), wire.set_bytes(FRAGMENT, 0, f32(*COLORS[1])),
             wire.draw_mesh_threadgroups((3, 1, 1), (1, 1, 1), (4, 1, 1)), wire.end())
    img = Image(32, 32, CLEAR)
    for r in RECTS:
        ref.fill_rect(img, *r, COLORS[1])
    c.check("color", t, FMT, img)
    return c


def one_layer():
    """What Metal draws for a layer past a pass's only one is not measured. Here it goes to that one (meshlayer.py), and the case is
    about the rest: the texture's other slices stay as they were, and the same pipeline still chooses layers in the next pass."""
    c = Case("mesh_layer_one", "modern", "a pipeline that names layers 2, 0 and 1 in a pass of three layers, in one of a single layer of "
             "such a texture, and in one of three again: nothing leaves the single layer", w=32, h=32)
    a, b, d = (c.texture(FMT, 32, 32, ttype=wire.TEX_2D_ARRAY, array=3) for _ in range(3))
    p = mesh_pipe(c, c.function(rect_source(pstruct=LAYER, **to_group()), "mesh"), c.function(C.FS_CONST, "fragment"), [FMT], threads=(0, 4))
    to, ops = [2, 0, 1], [wire.render_pass([Attachment(b, clear=CLEAR)], 32, 32, layers=3), wire.end()]
    for t, layers in ((a, 3), (b, 1), (d, 3)):
        ops += [wire.render_pass([Attachment(t, clear=CLEAR)], 32, 32, layers=layers), wire.pipeline(p),
                wire.mesh_buffer(wire.MESH_STAGE, 0, rects_buffer(c, RECTS)), wire.mesh_bytes(wire.MESH_STAGE, 1, u32(*to)),
                wire.set_bytes(FRAGMENT, 0, f32(*COLORS[0])), wire.draw_mesh_threadgroups((3, 1, 1), (1, 1, 1), (4, 1, 1)), wire.end()]
    c.commit(ops)
    for name, t in (("first", a), ("single", b), ("again", d)):
        for s in range(3):
            img = Image(32, 32, CLEAR)
            for r, layer in zip(RECTS, to):
                if s == (0 if t == b else layer):
                    ref.fill_rect(img, *r, COLORS[0])
            c.check(f"{name}{s}", t, FMT, img, slice=s)
    return c


# Viewports ------------------------------------------------------------------------------------------------------------

def viewport_ops(c, p, to, rects):
    return [wire.pipeline(p), wire.viewports([(x, y, 32, 32, 0.0, 1.0) for x, y in QUADS]), wire.scissors(SCISSORS),
            wire.mesh_buffer(wire.MESH_STAGE, 0, rects_buffer(c, rects, (32, 32))), wire.mesh_bytes(wire.MESH_STAGE, 1, u32(*to)),
            wire.set_bytes(FRAGMENT, 0, f32(*(v for color in COLORS[:4] for v in color))),
            wire.draw_mesh_threadgroups((len(rects), 1, 1), (1, 1, 1), (4, 1, 1)), wire.end()]


def triangle_in(img, tri, k, color):
    """A triangle of viewport k's own pixels, cut by its scissor."""
    (qx, qy), (sx, sy, sw, sh) = QUADS[k], SCISSORS[k]
    for y in range(sy, sy + sh):
        for x in range(sx, sx + sw):
            hit = ref.inside(tri, (Fr(2 * (x - qx) + 1, 2), Fr(2 * (y - qy) + 1, 2)))
            if hit != 0:
                img[x, y] = color if hit else None


def viewport_group():
    c = Case("mesh_viewport_group", "modern", "four viewports and scissors, one for each threadgroup; the fragment function reads its number", w=64, h=64)
    t = c.texture(FMT)
    p = mesh_pipe(c, c.function(rect_source(pstruct=VIEWPORT, **to_group("at")), "mesh"), c.function(FS_VIEWPORT, "fragment"), [FMT], threads=(0, 4))
    c.commit(target_pass(t, 64, 64), viewport_ops(c, p, range(4), LOCAL))
    img = Image(64, 64, CLEAR)
    for k in range(4):
        ref.fill_rect(img, *_vp_cover(k), COLORS[k])
    c.check("color", t, FMT, img)
    return c


def viewport_each():
    c = Case("mesh_viewport_each", "modern", "a viewport and a scissor for each triangle of two that share an edge", w=64, h=64)
    t, to = c.texture(FMT), [3, 0, 1, 2]
    p = mesh_pipe(c, c.function(rect_source(pstruct=VIEWPORT, **to_each("at")), "mesh"), c.function(FS_VIEWPORT, "fragment"), [FMT], threads=(0, 4))
    c.commit(target_pass(t, 64, 64), viewport_ops(c, p, to, LOCAL[:2]))
    img = Image(64, 64, CLEAR)
    for g in range(2):
        for k, tri in enumerate(halves(LOCAL[g])):
            triangle_in(img, tri, to[2 * g + k], COLORS[to[2 * g + k]])
    c.check("color", t, FMT, img)
    return c


def viewport_layer():
    c = Case("mesh_viewport_layer", "modern", "a layer for each threadgroup and a viewport for each triangle", w=64, h=64)
    t, to = c.texture(FMT, ttype=wire.TEX_2D_ARRAY, array=2), [3, 0, 1, 2]
    source = rect_source(pstruct="struct P { uint at [[viewport_array_index]]; uint layer [[render_target_array_index]]; };", ptype="P", args=INDICES,
                         pset="P q; q.at = to[2 * g + t]; q.layer = 1 - g; m.set_primitive(t, q);")
    p = mesh_pipe(c, c.function(source, "mesh"), c.function(FS_VIEWPORT, "fragment"), [FMT], threads=(0, 4))
    c.commit(wire.render_pass([Attachment(t, clear=CLEAR)], 64, 64, layers=2), viewport_ops(c, p, to, LOCAL[:2]))
    for s in range(2):
        img = Image(64, 64, CLEAR)
        for k, tri in enumerate(halves(LOCAL[1 - s])):
            triangle_in(img, tri, to[2 * (1 - s) + k], COLORS[to[2 * (1 - s) + k]])
        c.check(f"slice{s}", t, FMT, img, slice=s)
    return c


def viewport_one_layer():
    c = Case("mesh_viewport_one_layer", "modern", "a layer and a viewport for each triangle in a pass of one layer, whose target is no array: "
             "the viewports hold", w=64, h=64)
    t, to = c.texture(FMT), [3, 0, 1, 2]
    source = rect_source(pstruct="struct P { uint at [[viewport_array_index]]; uint layer [[render_target_array_index]]; };", ptype="P", args=INDICES,
                         pset="P q; q.at = to[2 * g + t]; q.layer = 1 + t; m.set_primitive(t, q);")
    p = mesh_pipe(c, c.function(source, "mesh"), c.function(FS_VIEWPORT, "fragment"), [FMT], threads=(0, 4))
    c.commit(target_pass(t, 64, 64), viewport_ops(c, p, to, LOCAL[:2]))
    img = Image(64, 64, CLEAR)
    for g in range(2):
        for k, tri in enumerate(halves(LOCAL[g])):
            triangle_in(img, tri, to[2 * g + k], COLORS[to[2 * g + k]])
    c.check("color", t, FMT, img)
    return c


CASES = [
    layered("group", "a layer for each threadgroup; the fragment function reads no index", [2, 0, 2], fs=C.FS_CONST),
    layered("group_read", "a layer for each threadgroup; the fragment function reads its index", [2, 0, 2]),
    layered("each", "a layer for each triangle of two that share an edge; the fragment function reads its index", [0, 2, 1, 1, 2, 0], each=True),
    layered("meshlet", "98 triangles of 64 vertices a threadgroup, all in its layer: too many for vertices of their own", [1, 0, 2],
            source=MESHLET, threads=32),
    layered("meshlet_alone", "the same from threadgroups of one thread", [2, 1, 0], source=MESHLET, threads=1),
    layered("meshlet_behind", "the same with the layers behind a device pointer of an argument buffer", [2, 0, 1], source=BEHIND, threads=32,
            behind=True),
    cube, shadow, points, clipped, culled, payload, payload_each, mixed, flat, one_layer, viewport_group, viewport_each, viewport_layer, viewport_one_layer]
