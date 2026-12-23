"""What a mesh pipeline writes beside colour, and without any: depth, stencil and visibility of a pass without a colour
target, as a shadow map is drawn, with no fragment function and with ones that store no colour. And what a mesh function
writes beside a position and user values: point sizes and clip distances.

The passes without a colour draw the same rectangles at depths of their own; the depth texture itself is read back."""
from cases.common import *  # noqa: F401,F403
from cases.mesh_shapes import FMT, mesh_pipe, rect_source, rects_buffer
from cases.visibility import VIS_COUNTING, VIS_OFF, _depth_att, check_words, results
import case as C
import formats
import ref
import wire
from formats import DEPTH

D32, D16, D32S8 = "Depth32Float", "Depth16Unorm", "Depth32Float_Stencil8"
# Each over a part of the one before: the depth test keeps the nearest.
RECTS, ZS = [(4, 6, 40, 44), (20, 24, 60, 60), (0, 0, 64, 30)], [0.25, 0.5, 0.75]
SOURCE = dict(z="depth[g]", args=", constant float *depth [[buffer(1)]]")
FS_NOTHING = "\nfragment void @FN@() { }\n"
FS_DISCARD = """
fragment void @FN@(float4 p [[position]]) { if (((uint(p.x) ^ uint(p.y)) & 1u) != 0u) discard_fragment(); }
"""
FS_DISCARD_UV = """
struct V { float4 pos [[position]]; float2 uv; };
fragment void @FN@(V in [[stage_in]]) { if (in.uv.x > 0.5) discard_fragment(); }
"""
FS_DEPTH = """
struct O { float z [[depth(any)]]; };
fragment O @FN@(float4 p [[position]]) { O o; o.z = p.z * 0.5; return o; }
"""
FS_STORE = """
fragment void @FN@(float4 p [[position]], device atomic_uint *n [[buffer(1)]]) {
    atomic_fetch_add_explicit(n + (uint(p.y) < 32u ? 0 : 1), 1u, memory_order_relaxed);
}
"""


def depths(shown=lambda k, x, y: True, z=lambda z: z, clear=1.0):
    """The nearest depth at each pixel of RECTS at ZS over `clear`, and how many pixels each rectangle put there in turn."""
    out, counts = [clear] * 4096, []
    for k, ((x0, y0, x1, y1), depth) in enumerate(zip(RECTS, ZS)):
        n = 0
        for y in range(y0, y1):
            for x in range(x0, x1):
                if shown(k, x, y) and z(depth) < out[64 * y + x]:
                    out[64 * y + x], n = z(depth), n + 1
        counts.append(n)
    return out, counts


def check_depth(c, tex, name, values, label="depth"):
    raw = DEPTH[name]
    wide = raw != formats.Depth16Unorm
    spec = wire.spec(wire.FLOAT, 4, 4, 64, 0.0) if wide else wire.spec(wire.UNSIGNED, 2, 2, 64, 1.0)
    c.check_raw(label, tex, 4 if wide else 2, spec, b"".join(formats.depth_value(raw, z) for z in values), [True] * 4096, 64, 64)


def draws(c, state, threads=(4, 1, 1)):
    """The three rectangles in one draw, a threadgroup each."""
    return [wire.dss(state), wire.mesh_buffer(wire.MESH_STAGE, 0, rects_buffer(c, RECTS, (64, 64))),
            wire.mesh_bytes(wire.MESH_STAGE, 1, f32(*ZS)), wire.draw_mesh_threadgroups((3, 1, 1), (1, 1, 1), threads)]


def shadow(name, about, fs="", depth=D32, source=SOURCE, **want):
    """A pass with a depth target alone."""
    def make():
        c = Case(f"mesh_shadow_{name}", "modern", f"a {depth} target and no colour: {about}")
        d = c.texture(depth)
        p = mesh_pipe(c, c.function(rect_source(**source), "mesh"), c.function(fs, "fragment") if fs else 0, [], threads=(0, 4),
                      depth=DEPTH[depth])
        c.commit(wire.render_pass([], 64, 64, depth=_depth_att(d, 1.0)), wire.pipeline(p),
                 draws(c, c.depth_stencil("Less", True)), wire.end())
        check_depth(c, d, depth, depths(**want)[0])
        return c
    make.__name__ = name
    return make


def sampled():
    c = Case("mesh_shadow_sampled", "modern", "a shadow map drawn by a mesh function and no fragment function, then compared with a "
             "depth by a second mesh pass that has a colour target")
    d, t = c.texture(D32), c.texture(FMT)
    source = c.function(rect_source(**SOURCE), "mesh")
    first = mesh_pipe(c, source, 0, [], threads=(0, 4), depth=DEPTH[D32])
    fs = c.function("""
fragment float4 @FN@(float4 p [[position]], depth2d<float> shadow [[texture(0)]]) {
    return float4(shadow.read(uint2(p.xy)) < 0.6 ? 1.0 : 0.0, shadow.read(uint2(p.xy)) < 1.0 ? 1.0 : 0.0, 0.0, 1.0); }
""", "fragment")
    second = mesh_pipe(c, source, fs, [FMT], threads=(0, 4))
    c.commit(wire.render_pass([], 64, 64, depth=_depth_att(d, 1.0)), wire.pipeline(first), draws(c, c.depth_stencil("Less", True)),
             wire.end())
    c.commit(target_pass(t, 64, 64), wire.pipeline(second), wire.texture(FRAGMENT, 0, d),
             wire.mesh_buffer(wire.MESH_STAGE, 0, rects_buffer(c, [(0, 0, 64, 64)])), wire.mesh_bytes(wire.MESH_STAGE, 1, f32(0.0)),
             wire.draw_mesh_threadgroups((1, 1, 1), (1, 1, 1), (4, 1, 1)), wire.end())
    img = Image(64, 64, None)
    img.px = [(float(z < 0.6), float(z < 1.0), 0.0, 1.0) for z in depths()[0]]
    c.check("color", t, FMT, img)
    return c


def counted(samples):
    def make():
        c = Case("mesh_shadow_counted" + (f"_{samples}x" if samples > 1 else ""), "modern", "a counting visibility query over mesh "
                 f"draws with no fragment function, {samples} sample(s) a pixel: the samples each rectangle put into the depth target")
        d, vis = c.texture(D32, samples=samples), results(c, 5)
        p = mesh_pipe(c, c.function(rect_source(**SOURCE), "mesh"), 0, [], threads=(0, 4), depth=DEPTH[D32], samples=samples)
        ops = [wire.visibility_buffer(vis), wire.render_pass([], 64, 64, depth=_depth_att(d, 1.0), samples=samples), wire.pipeline(p),
               wire.dss(c.depth_stencil("Less", True))]
        for k, (r, z) in enumerate(zip(RECTS, ZS)):
            ops += [wire.visibility(VIS_COUNTING, 8 * k), wire.mesh_buffer(wire.MESH_STAGE, 0, rects_buffer(c, [r])),
                    wire.mesh_bytes(wire.MESH_STAGE, 1, f32(z)), wire.draw_mesh_threadgroups((1, 1, 1), (1, 1, 1), (4, 1, 1))]
        c.commit(ops, wire.visibility(VIS_COUNTING, 24), wire.visibility(VIS_OFF), wire.end())
        values, counts = depths()
        check_words(c, "counts", vis, [*(samples * n for n in counts), 0, 0xcccccccccccccccc])
        if samples == 1:
            check_depth(c, d, D32, values)
        return c
    return make


def stored():
    c = Case("mesh_shadow_stored", "modern", "a fragment function that stores to a buffer and writes no colour, behind a depth "
             "target: one count for each pixel, in two halves")
    d, out = c.texture(D32), c.buffer(bytes(16))
    p = mesh_pipe(c, c.function(rect_source(**SOURCE), "mesh"), c.function(FS_STORE, "fragment"), [], threads=(0, 4), depth=DEPTH[D32])
    c.commit(wire.render_pass([], 64, 64, depth=_depth_att(d, 1.0)), wire.pipeline(p), wire.buffer(FRAGMENT, 1, out),
             draws(c, c.depth_stencil("Always", True)), wire.end())
    values = [1.0] * 4096
    halves = [0, 0]
    for (x0, y0, x1, y1), z in zip(RECTS, ZS):
        for y in range(y0, y1):
            halves[y >= 32] += x1 - x0
            values[64 * y + x0:64 * y + x1] = [z] * (x1 - x0)
    c.check_buffer("counts", out, 0, u32(*halves), wire.spec(wire.UNSIGNED, 4, 4, 8))
    check_depth(c, d, D32, values)
    return c


def stencil():
    c = Case("mesh_shadow_stencil", "modern", "a stencil target and no colour: mesh draws with no fragment function count the "
             "rectangles over a pixel, and a colour pass then draws where the count is two")
    ds, t = c.texture(D32S8), c.texture(FMT)
    raw = DEPTH[D32S8]
    source = c.function(rect_source(**SOURCE), "mesh")
    count = mesh_pipe(c, source, 0, [], threads=(0, 4), depth=raw, stencil=raw)
    show = mesh_pipe(c, source, c.function(C.FS_CONST, "fragment"), [FMT], threads=(0, 4), depth=raw, stencil=raw)
    up = c.depth_stencil("Always", False, front=Stencil("Always", "Keep", "Keep", "IncrementClamp"))
    two = c.depth_stencil("Always", False, front=Stencil("Equal", "Keep", "Keep", "Keep"))
    att = lambda load: dict(depth=Attachment(ds, load=load, clear=(1.0, 0, 0, 0)), stencil=Attachment(ds, load=load, clear=(0, 0, 0, 0)))
    c.commit(wire.render_pass([], 64, 64, **att(wire.CLEAR)), wire.pipeline(count), draws(c, up), wire.end())
    c.commit(wire.render_pass([Attachment(t, clear=CLEAR)], 64, 64, **att(wire.LOAD)), wire.pipeline(show), wire.dss(two),
             wire.stencil_ref(2), wire.set_bytes(FRAGMENT, 0, f32(*PALETTE[2])),
             wire.mesh_buffer(wire.MESH_STAGE, 0, rects_buffer(c, [(0, 0, 64, 64)])), wire.mesh_bytes(wire.MESH_STAGE, 1, f32(0.0)),
             wire.draw_mesh_threadgroups((1, 1, 1), (1, 1, 1), (4, 1, 1)), wire.end())
    img = Image(64, 64, CLEAR)
    for y in range(64):
        for x in range(64):
            if sum(x0 <= x < x1 and y0 <= y < y1 for x0, y0, x1, y1 in RECTS) == 2:
                img.px[64 * y + x] = PALETTE[2]
    c.check("color", t, FMT, img)
    return c


def colors_kept():
    c = Case("mesh_shadow_color_kept", "modern", "a colour target beside the depth target and no fragment function: the colour keeps "
             "its clear value, the depth is drawn")
    d, t = c.texture(D32), c.texture(FMT)
    p = mesh_pipe(c, c.function(rect_source(**SOURCE), "mesh"), 0, [FMT], threads=(0, 4), depth=DEPTH[D32])
    c.commit(wire.render_pass([Attachment(t, clear=CLEAR)], 64, 64, depth=_depth_att(d, 1.0)), wire.pipeline(p),
             draws(c, c.depth_stencil("Less", True)), wire.end())
    c.check("color", t, FMT, Image(64, 64, CLEAR))
    check_depth(c, d, D32, depths()[0])
    return c


def objects():
    c = Case("mesh_shadow_object", "modern", "an object function that asks for a mesh threadgroup for each rectangle, a depth target "
             "and neither a colour nor a fragment function")
    d = c.texture(D32)
    os_ = c.function("""
[[object]] void @FN@(mesh_grid_properties grid, uint t [[thread_index_in_threadgroup]], constant uint4 &counts [[buffer(0)]]) {
    if (t == 0) grid.set_threadgroups_per_grid(counts.xyz);
}
""", "object")
    p = mesh_pipe(c, c.function(rect_source(**SOURCE), "mesh"), 0, [], object_=os_, threads=(4, 4), depth=DEPTH[D32])
    c.commit(wire.render_pass([], 64, 64, depth=_depth_att(d, 1.0)), wire.pipeline(p), wire.dss(c.depth_stencil("Less", True)),
             wire.mesh_bytes(wire.OBJECT_STAGE, 0, u32(3, 1, 1, 0)),
             wire.mesh_buffer(wire.MESH_STAGE, 0, rects_buffer(c, RECTS)), wire.mesh_bytes(wire.MESH_STAGE, 1, f32(*ZS)),
             wire.draw_mesh_threadgroups((1, 1, 1), (4, 1, 1), (4, 1, 1)), wire.end())
    check_depth(c, d, D32, depths()[0])
    return c


# Points -------------------------------------------------------------------------------------------------------------

# A point for each vertex, from (clip x, y, size, z). %s as in mesh_shapes.RECT; count: vertices and primitives.
POINT_MESH = """
struct V { float4 pos [[position]]; %(vfields)s float size [[point_size]]; };
%(pstruct)s
using M = mesh<V, %(ptype)s, %(count)s, %(count)s, topology::point>;
[[mesh]] void @FN@(M m, uint t [[thread_index_in_threadgroup]], constant float4 *p [[buffer(0)]]) {
    if (t < %(count)s) {
        V v; v.pos = float4(p[t].xy, p[t].w, 1.0); v.size = p[t].z; %(vset)s
        m.set_vertex(t, v); m.set_index(t, %(index)s); %(pset)s
    }
    if (t == 0) m.set_primitive_count(%(count_drawn)s);
}
"""
# Window x, y and size. Each square's edges lie between pixels.
PTS = [(5.5, 5.5, 1), (12, 12, 2), (20.5, 20.5, 3), (30, 30, 4), (45.5, 12.5, 5), (50, 50, 2), (8, 56, 4)]
VS_POINTS = """
struct V { float4 pos [[position]]; float size [[point_size]]; };
vertex V @FN@(uint vid [[vertex_id]], constant float4 *p [[buffer(0)]]) {
    V o; o.pos = float4(p[vid].xy, 0.0, 1.0); o.size = p[vid].z; return o; }
"""
FS_USER = """
struct I { float4 pos [[position]]; float3 a; float b [[flat]]; };
fragment float4 @FN@(I in [[stage_in]]) { return float4(in.a, in.b); }
"""
FS_RECORD = """
struct P { float4 color [[flat]]; }; struct I { P p; };
fragment float4 @FN@(I in [[stage_in]]) { return in.p.color; }
"""
# The coordinate runs from 0 to 1 over the point, from its top left corner.
FS_COORD = """
struct I { float4 pos [[position]]; float n [[flat]]; };
fragment float4 @FN@(I in [[stage_in]], float2 at [[point_coord]]) { return float4(floor(at * in.n) / 255.0, in.n / 255.0, 1.0); }
"""


def point_source(count=len(PTS), **parts):
    return POINT_MESH % {**dict(count=count, count_drawn=count, vfields="", pstruct="", ptype="void", vset="", index="t", pset=""), **parts}


def points_buffer(c, points, zs=None):
    return c.buffer(b"".join(f32(2 * x / c.w - 1, 1 - 2 * y / c.h, s, zs[k] if zs else 0.0) for k, (x, y, s) in enumerate(points)))


def squares(img, points, color):
    """The square of each point, in the order drawn. color: its value, or value(k, column, row)."""
    for k, (x, y, s) in enumerate(points):
        x0, y0 = int(x - s / 2), int(y - s / 2)
        value = (lambda x, y, k=k, x0=x0, y0=y0: color(k, x - x0, y - y0)) if callable(color) else color
        ref.fill_rect(img, x0, y0, x0 + int(s), y0 + int(s), value)


def points(name, about, color, points=PTS, fs=C.FS_CONST, drawn=None, modes=(0,), **parts):
    """A draw of `points` for each cull mode, each a colour (buffer 0) of its own under C.FS_CONST."""
    def make():
        c = Case(f"mesh_points_{name}", "modern", about)
        t = c.texture(FMT)
        p = mesh_pipe(c, c.function(point_source(len(points), **parts), "mesh"), c.function(fs, "fragment"), [FMT], threads=(0, len(points)))
        ops = [wire.pipeline(p), wire.mesh_buffer(wire.MESH_STAGE, 0, points_buffer(c, points)), wire.set_bytes(FRAGMENT, 0, f32(*PALETTE[3]))]
        for mode in modes:
            ops += [wire.cull(mode), wire.draw_mesh_threadgroups((1, 1, 1), (1, 1, 1), (len(points), 1, 1))]
        c.commit(target_pass(t, 64, 64), ops, wire.end())
        img = Image(64, 64, CLEAR)
        squares(img, points if drawn is None else [points[k] for k in drawn], color)
        c.check("color", t, FMT, img)
        return c
    make.__name__ = name
    return make


def points_depth():
    c = Case("mesh_points_depth", "modern", "points into a depth target alone, with no fragment function")
    d = c.texture(D32)
    p = mesh_pipe(c, c.function(point_source(), "mesh"), 0, [], threads=(0, len(PTS)), depth=DEPTH[D32])
    zs = [(k + 1) / 16 for k in range(len(PTS))]
    c.commit(wire.render_pass([], 64, 64, depth=_depth_att(d, 1.0)), wire.pipeline(p), wire.dss(c.depth_stencil("Less", True)),
             wire.mesh_buffer(wire.MESH_STAGE, 0, points_buffer(c, PTS, zs)),
             wire.draw_mesh_threadgroups((1, 1, 1), (1, 1, 1), (len(PTS), 1, 1)), wire.end())
    img = Image(64, 64, 1.0)
    squares(img, PTS, lambda k, x, y: zs[k])
    check_depth(c, d, D32, img.px)
    return c


def points_4x():
    c = Case("mesh_points_4x", "modern", "points into 4 samples, resolved")
    ms, t = c.texture(FMT, samples=4), c.texture(FMT)
    p = mesh_pipe(c, c.function(point_source(), "mesh"), c.function(C.FS_CONST, "fragment"), [FMT], threads=(0, len(PTS)), samples=4)
    c.commit(target_pass(ms, 64, 64, samples=4, resolve=t, store=wire.RESOLVE), wire.pipeline(p),
             wire.mesh_buffer(wire.MESH_STAGE, 0, points_buffer(c, PTS)), wire.set_bytes(FRAGMENT, 0, f32(*PALETTE[3])),
             wire.draw_mesh_threadgroups((1, 1, 1), (1, 1, 1), (len(PTS), 1, 1)), wire.end())
    img = Image(64, 64, CLEAR)
    squares(img, PTS, PALETTE[3])
    c.check("resolve", t, FMT, img)
    return c


def points_mixed():
    c = Case("mesh_points_mixed", "modern", "points of a mesh function, triangles of another, points of a vertex function and points of "
             "the first mesh function again, in one pass")
    t = c.texture(FMT)
    fs = c.function(C.FS_CONST, "fragment")
    mesh_points = mesh_pipe(c, c.function(point_source(4), "mesh"), fs, [FMT], threads=(0, 4))
    rects = mesh_pipe(c, c.function(rect_source(), "mesh"), fs, [FMT], threads=(0, 4))
    vertex_points = c.pipeline(c.function(VS_POINTS, "vertex"), fs, [FMT])
    at = [(6, 10, 4), (22, 10, 8), (38, 10, 2), (54, 10, 6)]
    rows = [[(x, y + 16 * k, s) for x, y, s in at] for k in range(4)]
    box = (10, 20, 50, 32)
    grid = ((1, 1, 1), (1, 1, 1), (4, 1, 1))
    ops = []
    for k, row in ((0, rows[0]), (1, None), (2, rows[2]), (3, rows[3])):
        ops.append(wire.set_bytes(FRAGMENT, 0, f32(*PALETTE[k + 1])))
        if k == 2:
            ops += [wire.pipeline(vertex_points), wire.buffer(VERTEX, 0, points_buffer(c, row)), wire.draw(wire.POINT, 0, 4)]
        else:
            buffer = rects_buffer(c, [box]) if row is None else points_buffer(c, row)
            ops += [wire.pipeline(rects if row is None else mesh_points), wire.mesh_buffer(wire.MESH_STAGE, 0, buffer),
                    wire.draw_mesh_threadgroups(*grid)]
    c.commit(target_pass(t, 64, 64), ops, wire.end())
    img = Image(64, 64, CLEAR)
    ref.fill_rect(img, *box, PALETTE[2])
    for k in (0, 2, 3):
        squares(img, rows[k], PALETTE[k + 1])
    c.check("color", t, FMT, img)
    return c


GRID = [(4 * (k % 16) + 2, 4 * (k // 16) + 2, 2) for k in range(256)]
POINT_CASES = [
    points("sizes", "seven points of sizes 1 to 5", PALETTE[3]),
    points("user", "points with a smooth and a flat value of the vertex", lambda k, x, y: (k / 16, 0.25, 1.0, 1.0), fs=FS_USER,
           vfields="float3 a; float b [[flat]];", vset="v.a = float3(t / 16.0, 0.25, 1.0); v.b = 1.0;"),
    points("record", "points with a colour of the primitive", lambda k, x, y: (k / 16, 1.0, 0.25, 1.0), fs=FS_RECORD,
           pstruct="struct P { float4 color [[flat]]; };", ptype="P", pset="P q; q.color = float4(t / 16.0, 1, 0.25, 1); m.set_primitive(t, q);"),
    points("coord", "[[point_coord]] over points of 8, 16 and 32 pixels", lambda k, x, y: (x / 255, y / 255, (8 << k) / 255, 1.0),
           points=[(8, 8, 8), (40, 12, 16), (32, 44, 32)], fs=FS_COORD, vfields="float n [[flat]];", vset="v.n = p[t].z;"),
    points("indexed", "three of seven vertices, by their indices backwards", PALETTE[3], drawn=(6, 5, 4), index="6 - t", count_drawn=3),
    points("most", "256 points of one threadgroup", PALETTE[3], points=GRID),
    points("cull", "points under both cull modes, which are for triangles", PALETTE[3], modes=(1, 2)),
    points_depth, points_4x, points_mixed]
# Clip distances ---------------------------------------------------------------------------------------------------------

# A clip distance for each plane (a, b, c): a x + b y + c at the vertex's window position. No pixel centre is on a plane.
PLANES = [(1, 0, -8), (-1, 0, 56), (0, 1, -10), (0, -1, 58), (1, 1, -31.5), (-1, -1, 96.5), (1, -1, 35.5), (-1, 1, 34.5)]
CLIP_SET = "for (uint k = 0; k < %d; k++) v.clip[k] = dot(planes[k].xyz, float3(v.pos.x * 32 + 32, 32 - v.pos.y * 32, 1));"
VS_CLIP = """
struct V { float4 pos [[position]]; float clip [[clip_distance]] [%d]; };
vertex V @FN@(uint t [[vertex_id]], constant float4 *rects [[buffer(0)]], constant float4 *planes [[buffer(1)]]) {
    float4 r = rects[0]; V v; v.pos = float4((t & 1) ? r.z : r.x, (t & 2) ? r.w : r.y, 0.0, 1.0); %s return v; }
"""
FS_UV = """
struct I { float4 pos [[position]]; float2 uv; };
fragment float4 @FN@(I in [[stage_in]]) { return float4(floor(in.uv * 64.0) / 255.0, 0.0, 1.0); }
"""
FS_UV_RECORD = """
struct P { float4 color [[flat]]; }; struct I { float4 pos [[position]]; float2 uv; P p; };
fragment float4 @FN@(I in [[stage_in]]) { return float4(floor(in.uv * 64.0) / 255.0, in.p.color.zw); }
"""
WHOLE, PLANE_BYTES = (4, 2, 60, 62), f32(*(v for p in PLANES for v in (*p, 0)))


def kept(n, x, y):
    return all(a * (x + 0.5) + b * (y + 0.5) + c > 0 for a, b, c in PLANES[:n])


def clip_source(n, vfields="", vset="", **parts):
    return rect_source(vfields=f"{vfields} float clip [[clip_distance]] [{n}];", vset=f"{vset} {CLIP_SET % n}",
                       args=", constant float4 *planes [[buffer(1)]]", **parts)


def clipped(name, n, about, color, fs=C.FS_CONST, **parts):
    def make():
        c = Case(f"mesh_clip_{name}", "modern", about)
        t = c.texture(FMT)
        p = mesh_pipe(c, c.function(clip_source(n, **parts), "mesh"), c.function(fs, "fragment"), [FMT], threads=(0, 4))
        c.commit(target_pass(t, 64, 64), wire.pipeline(p), wire.mesh_buffer(wire.MESH_STAGE, 0, rects_buffer(c, [WHOLE])),
                 wire.mesh_bytes(wire.MESH_STAGE, 1, PLANE_BYTES), wire.set_bytes(FRAGMENT, 0, f32(*PALETTE[4])),
                 wire.draw_mesh_threadgroups((1, 1, 1), (1, 1, 1), (4, 1, 1)), wire.end())
        img = Image(64, 64, CLEAR)
        ref.fill_rect(img, *WHOLE, lambda x, y: (color(x, y) if callable(color) else color) if kept(n, x, y) else CLEAR)
        c.check("color", t, FMT, img)
        return c
    make.__name__ = name
    return make


def clip_vertex():
    c = Case("mesh_clip_control", "modern", "the control of mesh_clip_eight: the same rectangle and distances from a vertex function")
    t = c.texture(FMT)
    p = c.pipeline(c.function(VS_CLIP % (8, CLIP_SET % 8), "vertex"), c.function(C.FS_CONST, "fragment"), [FMT])
    c.commit(target_pass(t, 64, 64), wire.pipeline(p), wire.buffer(VERTEX, 0, rects_buffer(c, [WHOLE])),
             wire.set_bytes(VERTEX, 1, PLANE_BYTES), wire.set_bytes(FRAGMENT, 0, f32(*PALETTE[4])),
             wire.draw(wire.TRIANGLE_STRIP, 0, 4), wire.end())
    img = Image(64, 64, CLEAR)
    ref.fill_rect(img, *WHOLE, lambda x, y: PALETTE[4] if kept(8, x, y) else CLEAR)
    c.check("color", t, FMT, img)
    return c


def clip_points():
    c = Case("mesh_clip_points", "modern", "points with a clip distance at their centre: whole or not at all")
    t = c.texture(FMT)
    ds = [1.0, -1.0, 0.5, 0.25, -0.25, 0.125, -4.0]
    # The distance is the z of points_buffer(), which clips nothing between 0 and 1 and is out of the way at 0.
    source = point_source(vfields="float clip [[clip_distance]] [1];", vset="v.pos.z = 0.0; v.clip[0] = p[t].w;")
    p = mesh_pipe(c, c.function(source, "mesh"), c.function(C.FS_CONST, "fragment"), [FMT], threads=(0, len(PTS)))
    c.commit(target_pass(t, 64, 64), wire.pipeline(p), wire.mesh_buffer(wire.MESH_STAGE, 0, points_buffer(c, PTS, ds)),
             wire.set_bytes(FRAGMENT, 0, f32(*PALETTE[3])), wire.draw_mesh_threadgroups((1, 1, 1), (1, 1, 1), (len(PTS), 1, 1)), wire.end())
    img = Image(64, 64, CLEAR)
    squares(img, [at for at, d in zip(PTS, ds) if d > 0], PALETTE[3])
    c.check("color", t, FMT, img)
    return c


def clip_depth():
    c = Case("mesh_clip_depth", "modern", "clip distances into a depth target alone, with no fragment function")
    d = c.texture(D32)
    p = mesh_pipe(c, c.function(clip_source(2, z="0.25"), "mesh"), 0, [], threads=(0, 4), depth=DEPTH[D32])
    c.commit(wire.render_pass([], 64, 64, depth=_depth_att(d, 1.0)), wire.pipeline(p), wire.dss(c.depth_stencil("Less", True)),
             wire.mesh_buffer(wire.MESH_STAGE, 0, rects_buffer(c, [WHOLE])), wire.mesh_bytes(wire.MESH_STAGE, 1, PLANE_BYTES),
             wire.draw_mesh_threadgroups((1, 1, 1), (1, 1, 1), (4, 1, 1)), wire.end())
    img = Image(64, 64, 1.0)
    ref.fill_rect(img, *WHOLE, lambda x, y: 0.25 if kept(2, x, y) else 1.0)
    check_depth(c, d, D32, img.px)
    return c


UV_OUT = dict(vfields="float2 uv;", vset="v.uv = float2(v.pos.x * 0.5 + 0.5, 0.5 - v.pos.y * 0.5);")
CLIP_CASES = [
    clipped("one", 1, "a rectangle cut by one [[clip_distance]]", PALETTE[4]),
    clipped("eight", 8, "a rectangle cut to an octagon by eight clip distances", PALETTE[4]),
    clipped("user", 5, "five clip distances beside a coordinate that the fragment function reads", lambda x, y: (x / 255, y / 255, 0.0, 1.0),
            fs=FS_UV, **UV_OUT),
    clipped("record", 3, "three clip distances beside a coordinate and a colour of the primitive", lambda x, y: (x / 255, y / 255, 0.6, 1.0),
            fs=FS_UV_RECORD, pstruct="struct P { float4 color [[flat]]; };", ptype="P",
            pset="P q; q.color = float4(0, 0, 0.6, 1); m.set_primitive(t, q);", **UV_OUT),
    clip_points, clip_depth, clip_vertex]
UV = dict(SOURCE, vfields="float2 uv;", vset="v.uv = float2(t & 1, t >> 1);")
CASES = [
    shadow("only", "no fragment function"),
    shadow("only_d16", "no fragment function", depth=D16),
    shadow("dropped", "no fragment function, so nothing reads the coordinates the mesh function writes", source=UV),
    shadow("nothing", "a fragment function that does nothing", FS_NOTHING),
    shadow("discard", "a fragment function that discards every other pixel", FS_DISCARD, shown=lambda k, x, y: not (x ^ y) & 1),
    shadow("discard_uv", "a fragment function that discards by a coordinate of the mesh function's", FS_DISCARD_UV, source=UV,
           shown=lambda k, x, y: 2 * x + 1 < RECTS[k][0] + RECTS[k][2]),
    shadow("depth", "a fragment function that writes half the depth", FS_DEPTH, z=lambda z: 0.5 * z),
    sampled, counted(1), counted(4), stored, stencil, colors_kept, objects, *POINT_CASES, *CLIP_CASES]
