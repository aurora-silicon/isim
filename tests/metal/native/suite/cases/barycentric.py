"""[[barycentric_coord]] in fragment functions: the weights of a triangle's three vertices, perspective-correct and linear, alone
and beside every other coefficient the rasterizer makes, with samples, behind a mesh function, and in triangles that reach far past
the target, which the clipper cuts: the weights stay those of the vertices drawn, not of the ones it makes. In a strip each odd
triangle has the vertices (i, i + 2, i + 1), as Vulkan numbers them with the first vertex provoking and as the G16G's rasterizer
does; what Metal gives there on a Mac or a phone is not measured.

The vertices have w = 1, 2 and 4 wherever the two kinds should differ. Apple's compiler reads the perspective-correct weights
from the rasterizer over w, and multiplies by w only in a fragment that reads 1/w for something else as well (its code for a
fragment that reads those weights alone is that of the linear ones, on G15S and G17S). What a phone draws there with vertices
of different w is not measured, so no case has that: `alone` has w = 1."""
from math import hypot
from cases.common import *  # noqa: F401,F403
from cases.mesh_shapes import mesh_pipe
import wire

F32 = "RGBA32Float"
SIZE = 32
POINTS = [(3, 2), (30, 7), (10, 29)]  # window positions of the vertices, on whole pixels
PAST = [(0, 32), (64, 32), (0, -32)]  # twice the target: what covers it with one triangle
STRIP = [(1, 2), (8, 30), (16, 2), (24, 30), (31, 2)]  # an even, an odd and an even triangle
PAST_STRIP = [(-18 + 12 * i, 96 if i % 2 else -64) for i in range(6)]  # on the target: an odd, an even and an odd one
SPREAD = (1.0, 2.0, 4.0)
FLAT, SLOPE = (0.25, 0.25, 0.25), (0.125, 0.375, 0.75)  # depths of the vertices
TINT = [(0.25, 1.0), (0.5, 0.0), (1.0, 0.5)]
VS = """
struct V { float4 pos [[position]]; float2 tint; };
vertex V @FN@(uint v [[vertex_id]], constant float4 *at [[buffer(0)]]) {
    const float2 tint[3] = {float2(0.25, 1), float2(0.5, 0), float2(1, 0.5)};
    V o; o.pos = at[v]; o.tint = tint[v % 3]; return o; }
"""
OWN = """
struct V { float4 pos [[position]]; float2 own; };
vertex V @FN@(uint v [[vertex_id]], constant float4 *at [[buffer(0)]]) { V o; o.pos = at[v]; o.own = float2(v == 0, v == 1); return o; }
"""
OWN_STRIP = """
struct V { float4 pos [[position]]; float2 own; };
vertex V @FN@(uint v [[vertex_id]], constant float4 *at [[buffer(0)]]) {
    V o; o.pos = at[v]; o.own = float2(v % 3 == 0, v % 3 == 1); return o; }
"""
VS_ALONE = "vertex float4 @FN@(uint v [[vertex_id]], constant float4 *at [[buffer(0)]]) { return at[v]; }"
IN = "struct V { float4 pos [[position]]; float2 tint; };\n"
MESH_TINT = """
struct V { float4 pos [[position]]; float2 tint; };
using M = mesh<V, void, 3, 1, topology::triangle>;
[[mesh]] void @FN@(M m, uint t [[thread_index_in_threadgroup]], constant float4 *at [[buffer(0)]]) {
    const float2 tint[3] = {float2(0.25, 1), float2(0.5, 0), float2(1, 0.5)};
    if (t < 3) { V v; v.pos = at[t]; v.tint = tint[t]; m.set_vertex(t, v); m.set_index(t, t); }
    if (t == 0) m.set_primitive_count(1);
}
"""
BESIDE = IN + "fragment float4 @FN@(V in [[stage_in]], float3 b [[barycentric_coord]]) { return float4(b.xy, in.tint.x, in.pos.z); }"
OWN_FS = "struct V { float4 pos [[position]]; float2 own; };\n" \
         "fragment float4 @FN@(V in [[stage_in]], float3 b [[barycentric_coord]]) { return float4(b.xy, in.own); }"
MESH = """
struct V { float4 pos [[position]]; };
using M = mesh<V, void, 3, 1, topology::triangle>;
[[mesh]] void @FN@(M m, uint t [[thread_index_in_threadgroup]], constant float4 *at [[buffer(0)]]) {
    if (t < 3) { V v; v.pos = at[t]; m.set_vertex(t, v); m.set_index(t, t); }
    if (t == 0) m.set_primitive_count(1);
}
"""


def corners(points, w, z=FLAT):
    """The clip positions of these window positions with these w and depths."""
    return [((2.0 * x / SIZE - 1.0) * k, (1.0 - 2.0 * y / SIZE) * k, d * k, k)
            for (x, y), k, d in zip(points, w, z)]


def weights(points, x, y, w):
    """(linear weights, perspective-correct weights, 1/w) at pixel (x, y)'s centre, or None within a pixel of an edge or outside."""
    (ax, ay), (bx, by), (cx, cy) = points
    px, py = x + 0.5, y + 0.5
    area = (bx - ax) * (cy - ay) - (by - ay) * (cx - ax)
    q = ((bx - px) * (cy - py) - (by - py) * (cx - px)) / area
    r = ((cx - px) * (ay - py) - (cy - py) * (ax - px)) / area
    linear = (q, r, 1.0 - q - r)
    if min(linear) < 0.08:  # the triangle's heights are over 19 pixels
        return None
    over = [a / k for a, k in zip(linear, w)]
    return linear, tuple(a / sum(over) for a in over), sum(over)


def picture(points, w, pixel):
    img = Image(SIZE, SIZE, None)
    for y in range(SIZE):
        for x in range(SIZE):
            at = weights(points, x, y, w)
            if at is not None:
                img[x, y] = pixel(*at)
    return img


def strip_picture(points, pixel):
    """What a strip draws whose vertices have w = SPREAD in turn: pixel(the triangle's vertices, linear, perspective-correct)."""
    img = Image(SIZE, SIZE, None)
    for i in range(len(points) - 2):
        order = (i, i + 2, i + 1) if i % 2 else (i, i + 1, i + 2)
        tri, w = [points[v] for v in order], [SPREAD[v % 3] for v in order]
        (ax, ay), (bx, by), (cx, cy) = tri
        area = abs((bx - ax) * (cy - ay) - (by - ay) * (cx - ax))
        # each weight at the distance of a pixel from the edge where it is 0
        near = [hypot(p[0] - q[0], p[1] - q[1]) / area for p, q in ((tri[1], tri[2]), (tri[2], tri[0]), (tri[0], tri[1]))]
        for y in range(SIZE):
            for x in range(SIZE):
                px, py = x + 0.5, y + 0.5
                q = ((bx - px) * (cy - py) - (by - py) * (cx - px)) / ((bx - ax) * (cy - ay) - (by - ay) * (cx - ax))
                r = ((cx - px) * (ay - py) - (cy - py) * (ax - px)) / ((bx - ax) * (cy - ay) - (by - ay) * (cx - ax))
                linear = (q, r, 1.0 - q - r)
                if all(a > b for a, b in zip(linear, near)):
                    over = [a / k for a, k in zip(linear, w)]
                    img[x, y] = pixel(order, linear, tuple(a / sum(over) for a in over))
    return img


def own(order, linear, persp):
    """Two weights, then the shares of the vertices v % 3 == 0 and 1, which OWN_STRIP interpolates."""
    share = {v % 3: b for v, b in zip(order, persp)}
    return (*persp[:2], share[0], share[1])


def strip(name, about, vs, fs, points, pixel, w=SPREAD):
    def make():
        c = Case(f"barycentric_{name}", "barycentric", about, w=SIZE, h=SIZE)
        t = c.texture(F32)
        n = len(points)
        at = c.buffer(b"".join(f32(*p) for p in corners(points, [w[v % 3] for v in range(n)], [FLAT[0]] * n)))
        p = c.pipeline(c.function(vs, "vertex"), c.function(fs, "fragment"), (F32,))
        ops = [target_pass(t, SIZE, SIZE), wire.pipeline(p), wire.buffer(VERTEX, 0, at)]
        c.commit(ops, wire.draw(wire.TRIANGLE_STRIP, 0, n), wire.end())
        c.check("color", t, F32, strip_picture(points, pixel), tol=1e-4)
        return c
    make.__name__ = name
    return make


def beside(linear, persp, over):
    """What BESIDE gives: two weights, the interpolated value and the depth."""
    return (*persp[:2], sum(b * c[0] for b, c in zip(persp, TINT)), sum(b * z for b, z in zip(linear, SLOPE)))


def case(name, about, vs, fs, w, pixel, fmt=F32, samples=1, tol=1e-4, mesh=False, points=POINTS, z=FLAT):
    def make():
        c = Case(f"barycentric_{name}", "barycentric", about, w=SIZE, h=SIZE)
        t = c.texture(fmt)
        to = dict(samples=samples, resolve=t, store=wire.RESOLVE) if samples > 1 else {}
        drawn = c.texture(fmt, samples=samples, ttype=wire.TEX_2D_MS) if samples > 1 else t
        ops = [target_pass(drawn, SIZE, SIZE, **to)]
        at = c.buffer(b"".join(f32(*p) for p in corners(points, w, z)))
        if mesh:
            p = mesh_pipe(c, c.function(vs, "mesh"), c.function(fs, "fragment"), [fmt], threads=(0, 3))
            ops += [wire.pipeline(p), wire.mesh_buffer(wire.MESH_STAGE, 0, at), wire.draw_mesh_threadgroups((1, 1, 1), (1, 1, 1), (3, 1, 1))]
        else:
            p = c.pipeline(c.function(vs, "vertex"), c.function(fs, "fragment"), (fmt,), samples=samples)
            ops += [wire.pipeline(p), wire.buffer(VERTEX, 0, at), wire.draw(TRIANGLE, 0, 3)]
        c.commit(ops, wire.end())
        c.check("color", t, fmt, picture(points, w, pixel), tol=tol)
        return c
    make.__name__ = name
    return make


CASES = [
    case("alone", "a fragment that reads the perspective-correct weights and nothing else, all vertices at w = 1", VS_ALONE,
         "fragment float4 @FN@(float3 b [[barycentric_coord]]) { return float4(b, 1); }", (1.0, 1.0, 1.0),
         lambda linear, persp, over: (*persp, 1.0)),
    case("linear", "a fragment that reads the linear weights and nothing else, vertices at w = 1, 2 and 4", VS_ALONE,
         "fragment float4 @FN@(float3 b [[barycentric_coord, center_no_perspective]]) { return float4(b, 1); }", SPREAD,
         lambda linear, persp, over: (*linear, 1.0)),
    case("position", "the perspective-correct weights beside [[position]], vertices at w = 1, 2 and 4", VS_ALONE,
         "fragment float4 @FN@(float4 p [[position]], float3 b [[barycentric_coord]]) { return float4(b, p.w); }", SPREAD,
         lambda linear, persp, over: (*persp, over)),
    case("position_linear", "the linear weights beside [[position]], vertices at w = 1, 2 and 4", VS_ALONE,
         "fragment float4 @FN@(float4 p [[position]], float3 b [[barycentric_coord, center_no_perspective]]) { return float4(b, p.w); }",
         SPREAD, lambda linear, persp, over: (*linear, over)),
    case("varying", "two of the perspective-correct weights, an interpolated value, and the difference of the other to what the "
         "weights give, with depth and the primitive's ID in the sum", VS, IN +
         "fragment float4 @FN@(V in [[stage_in]], float3 b [[barycentric_coord]], uint id [[primitive_id]]) {\n"
         "    return float4(b.xy, in.tint.x, in.tint.y - dot(b, float3(1, 0, 0.5)) + in.pos.z + id); }", SPREAD,
         lambda linear, persp, over: (*persp[:2], sum(b * c[0] for b, c in zip(persp, TINT)), 0.25)),
    case("samples", "4 samples a pixel, each shaded with the weights at its place, resolved to the centre's", VS_ALONE,
         "fragment float4 @FN@(float3 b [[barycentric_coord, sample_perspective]]) { return float4(b, 1); }", (1.0, 1.0, 1.0),
         lambda linear, persp, over: (*persp, 1.0), fmt="RGBA16Float", samples=4, tol=2e-3),
    case("mesh", "the perspective-correct weights of a mesh function's triangle, vertices at w = 1, 2 and 4", MESH,
         "fragment float4 @FN@(float4 p [[position]], float3 b [[barycentric_coord]]) { return float4(b, p.w); }", SPREAD,
         lambda linear, persp, over: (*persp, over), mesh=True),
    case("mesh_linear", "the linear weights alone of a mesh function's triangle, vertices at w = 1, 2 and 4", MESH,
         "fragment float4 @FN@(float3 b [[barycentric_coord, center_no_perspective]]) { return float4(b, 1); }", SPREAD,
         lambda linear, persp, over: (*linear, 1.0), mesh=True),
    case("past", "a fragment that reads the perspective-correct weights and nothing else, a triangle twice the target", VS_ALONE,
         "fragment float4 @FN@(float3 b [[barycentric_coord]]) { return float4(b, 1); }", (1.0, 1.0, 1.0),
         lambda linear, persp, over: (*persp, 1.0), points=PAST),
    case("past_linear", "the linear weights and nothing else, a triangle twice the target", VS_ALONE,
         "fragment float4 @FN@(float3 b [[barycentric_coord, center_no_perspective]]) { return float4(b, 1); }", (1.0, 1.0, 1.0),
         lambda linear, persp, over: (*linear, 1.0), points=PAST),
    case("past_varying", "two perspective-correct weights beside the same two as an interpolated value, a triangle twice the target, "
         "vertices at w = 1, 2 and 4", OWN, "struct V { float4 pos [[position]]; float2 own; };\n"
         "fragment float4 @FN@(V in [[stage_in]], float3 b [[barycentric_coord]]) { return float4(b.xy, in.own); }", SPREAD,
         lambda linear, persp, over: (*persp[:2], *persp[:2]), points=PAST),
    case("past_mesh", "the perspective-correct weights of a mesh function's triangle, twice the target, vertices at w = 1, 2 and 4", MESH,
         "fragment float4 @FN@(float4 p [[position]], float3 b [[barycentric_coord]]) { return float4(b, p.w); }", SPREAD,
         lambda linear, persp, over: (*persp, over), mesh=True, points=PAST),
    case("past_depth", "two perspective-correct weights beside an interpolated value and a depth that differs from vertex to vertex, "
         "a triangle twice the target, vertices at w = 1, 2 and 4", VS, BESIDE, SPREAD, beside, points=PAST, z=SLOPE),
    case("mesh_varying", "two perspective-correct weights of a mesh function's triangle beside an interpolated value and a depth "
         "that differs from vertex to vertex, vertices at w = 1, 2 and 4", MESH_TINT, BESIDE, SPREAD, beside, mesh=True, z=SLOPE),
    case("past_mesh_varying", "the same of a mesh function's triangle twice the target", MESH_TINT, BESIDE, SPREAD, beside, mesh=True,
         points=PAST, z=SLOPE),
    strip("strip", "a strip: two perspective-correct weights beside the vertices' own shares as an interpolated value, vertices at "
          "w = 1, 2 and 4 in turn", OWN_STRIP, OWN_FS, STRIP, own),
    strip("past_strip", "the same of a strip that reaches five times the target", OWN_STRIP, OWN_FS, PAST_STRIP, own),
    strip("past_strip_linear", "the linear weights and nothing else, a strip that reaches five times the target, all vertices at w = 1",
          VS_ALONE, "fragment float4 @FN@(float3 b [[barycentric_coord, center_no_perspective]]) { return float4(b, 1); }", PAST_STRIP,
          lambda order, linear, persp: (*linear, 1.0), w=(1.0, 1.0, 1.0)),
]
