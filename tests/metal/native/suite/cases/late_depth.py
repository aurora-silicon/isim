"""The depth of [[position]] read only behind a discard, in a long fragment function.

Apple's compiler makes a long fragment function that discards or writes a sample mask for two runs, coverage and then shading
(webgl.py's split cases). The interpolated values that the coverage run reads get the first coefficient registers. So the depth,
which otherwise follows 1/w at once, stands behind them when only the shading run reads it, as in the fog of Maps' ground. Here every
kind of value stands in front of it: perspective, flat, linear and 16-bit ones, the point coordinate, the primitive's ID and the
barycentric weights. `first` reads the depth in the coverage run, where it keeps its usual place.

A wrong register shows: the depth, the two components of `tint` and a value of the first kind are different numbers, and a colour
holds all four. The vertices have w = 1, 2 and 4. STEPS steps of arithmetic, each times 1 plus 0 from a buffer, make the function
long and change nothing."""
from cases.common import *  # noqa: F401,F403
from formats import DEPTH
from cases.barycentric import POINTS, SLOPE, SPREAD, corners
import wire

F32 = "RGBA32Float"
SIZE = 32
STEPS = 48
TINT = [(0.25, 1.0), (0.5, 0.0), (1.0, 0.5)]
CUT = [(1.0, 0.25), (0.0, 0.75), (0.0, 0.5)]  # x decides what is discarded: what vertex 0 has less than half a share of
POINT, POINT_SIZE = (16, 16), 24
VS = """
struct V { float4 pos [[position]]; @CUT@; float2 tint;@SIZE@ };
vertex V @FN@(uint v [[vertex_id]], constant float4 *at [[buffer(0)]], constant float4 *more [[buffer(1)]]) {
    V o; o.pos = at[v]; o.cut = @KIND@(more[v].xy); o.tint = more[v].zw;@SET@ return o; }
"""
FS = """
struct V { float4 pos [[position]]; @CUT@; float2 tint; };
@OUT@fragment @RET@ @FN@(V in [[stage_in]], constant float2 *k [[buffer(0)]]@ARGS@) {
    @TEST@
    float4 q = @VALUE@;
""" + "".join(f"    q = q * k[{n}].x + k[{n}].y;\n" for n in range(STEPS)) + "    @END@ }\n"
DISCARD = "if (%s) discard_fragment();"
MASK = "struct O { float4 c [[color(0)]]; uint m [[sample_mask]]; };\n"


def fill(source, **names):
    for name, value in names.items():
        source = source.replace(f"@{name}@", value)
    return source


def shares(x, y):
    """The linear weights of POINTS at the centre of pixel (x, y); None within a pixel of an edge (the heights are over 19 pixels)."""
    (ax, ay), (bx, by), (cx, cy) = POINTS
    px, py = x + 0.5, y + 0.5
    area = (bx - ax) * (cy - ay) - (by - ay) * (cx - ax)
    q = ((bx - px) * (cy - py) - (by - py) * (cx - px)) / area
    r = ((cx - px) * (ay - py) - (cy - py) * (ax - px)) / area
    linear = (q, r, 1.0 - q - r)
    return None if abs(min(linear)) < 0.08 else linear


def mix(share, values):
    return sum(a * b for a, b in zip(share, values))


def picture(tested, last, behind=lambda x, y: CLEAR, limit=0.5):
    """tested(linear, perspective-correct weights): what is discarded below LIMIT (None: nothing of this triangle);
    last(the same): the fourth component; behind(x, y): what shows where nothing is drawn."""
    img = Image(SIZE, SIZE, None)
    for y in range(SIZE):
        for x in range(SIZE):
            linear = shares(x, y)
            if linear is None:
                continue
            if min(linear) < 0:
                img[x, y] = behind(x, y)
                continue
            over = [a / k for a, k in zip(linear, SPREAD)]
            persp = [a / sum(over) for a in over]
            value = tested(linear, persp) if tested else 1.0
            if abs(value - limit) < 0.02:
                continue
            img[x, y] = behind(x, y) if value < limit else (
                mix(linear, SLOPE), *(mix(persp, [t[i] for t in TINT]) for i in (0, 1)), last(linear, persp))
    return img


def scene(name, about, cut="float2 cut", kind="float2", args="", test="in.cut.x < 0.5", value="float4(in.pos.z, in.tint, in.cut.y)",
          expected=None, samples=1, fmt=F32, tol=1e-4, mask=False, twice=False, point=False):
    """TWICE: a second triangle over the first one, farther away and in other colours, that has to be discarded whole."""
    def make():
        c = Case(f"late_depth_{name}", "late_depth", about, w=SIZE, h=SIZE)
        t = c.texture(fmt)
        drawn = c.texture(fmt, samples=samples, ttype=wire.TEX_2D_MS) if samples > 1 else t
        to = dict(samples=samples, resolve=t, store=wire.RESOLVE) if samples > 1 else {}
        vs = fill(VS, CUT=cut, KIND=kind, SIZE=" float size [[point_size]];" if point else "",
                  SET=f" o.size = {POINT_SIZE};" if point else "")
        fs = fill(FS, CUT=cut, ARGS=args, VALUE=value, OUT=MASK if mask else "", RET="O" if mask else "float4",
                  TEST=f"uint m = {test} ? 0u : ~0u;" if mask else DISCARD % test, END="O o; o.c = q; o.m = m; return o;" if mask
                  else "return q;")
        if point:
            at = corners([POINT], [2.0], [0.375])
            more = [(0.0, 0.0, 0.75, 0.25)]
        else:
            at, more = corners(POINTS, SPREAD, SLOPE), [(*a, *b) for a, b in zip(CUT, TINT)]
            if twice:
                at += corners(POINTS, SPREAD, (0.875,) * 3)
                more += [(1.0 - a[0], 0.0, 0.0, 0.0) for a in CUT]
        p = c.pipeline(c.function(vs, "vertex"), c.function(fs, "fragment"), (fmt,), samples=samples,
                       topo=wire.TOPO_POINT if point else wire.TOPO_TRIANGLE)
        ops = [target_pass(drawn, SIZE, SIZE, **to), wire.pipeline(p)]
        ops += [wire.buffer(VERTEX, i, c.buffer(b"".join(f32(*row) for row in rows))) for i, rows in enumerate((at, more))]
        ops += [wire.buffer(FRAGMENT, 0, c.buffer(f32(1.0, 0.0) * STEPS)), wire.draw(wire.POINT if point else TRIANGLE, 0, len(at))]
        c.commit(ops, wire.end())
        c.check("color", t, fmt, expected() if expected else picture(lambda _, p: p[0], lambda _, p: mix(p, [k[1] for k in CUT])), tol=tol)
        return c
    make.__name__ = name
    return make


def point_picture():
    img, half = Image(SIZE, SIZE, None), POINT_SIZE / 2
    for y in range(SIZE):
        for x in range(SIZE):
            at = [(p + 0.5 - m + half) / POINT_SIZE for p, m in zip((x, y), POINT)]
            if min(*at, 1 - at[0], 1 - at[1]) < 0 or at[0] < 0.5:
                img[x, y] = CLEAR
            else:
                img[x, y] = (0.375, 0.75, 0.25, at[1])
    return img


def ground():
    """Maps' pipeline: 4 samples, BGRA8 sRGB, depth and stencil. What it discards leaves both as they were: a later rectangle shows
    there through the depth test (upper half) and another one through the stencil test (lower half), and nowhere else inside."""
    c = Case("late_depth_ground", "late_depth", "Maps' ground: 1/w, the coordinate that decides the discard, the depth, then the "
             "rest; 4 samples, BGRA8 sRGB, Depth32Float_Stencil8, with later draws that show only where it discarded", w=SIZE, h=SIZE)
    fmt, ds, n = "BGRA8Unorm_sRGB", "Depth32Float_Stencil8", 4
    shown, drawn = c.texture(fmt), c.texture(fmt, samples=n, ttype=wire.TEX_2D_MS)
    planes = c.texture(ds, samples=n, ttype=wire.TEX_2D_MS)
    kw = dict(samples=n, depth=DEPTH[ds], stencil=DEPTH[ds])
    first = c.pipeline(c.function(fill(VS, CUT="float2 cut", KIND="float2", SIZE="", SET=""), "vertex"),
                       c.function(fill(FS, CUT="float2 cut", ARGS="", OUT="", RET="float4", TEST=DISCARD % "in.cut.x < 0.5",
                                       VALUE="float4(in.pos.z, in.tint, in.cut.y)", END="return q;"), "fragment"), (fmt,), **kw)
    later = c.pipeline(c.function(C.VS_POS, "vertex"), c.function(C.FS_CONST, "fragment"), (fmt,), **kw)
    put, zero = Stencil("Always", passed="Replace"), Stencil("Equal")
    near = c.depth_stencil("Less", True, put, put)
    by_depth, by_stencil = c.depth_stencil("Less", False), c.depth_stencil("Always", False, zero, zero)
    half = SIZE // 2
    rects = [ref.rect_tris(0, 0, SIZE, half), ref.rect_tris(0, half, SIZE, SIZE)]
    back = c.buffer(b"".join(f32(2.0 * x / SIZE - 1.0, 1.0 - 2.0 * y / SIZE, 0.9375, 1.0) for r in rects for x, y in r))
    colours = c.buffer(b"".join(f32(*p).ljust(256, b"\0") for p in (PALETTE[4], PALETTE[3])))
    at = c.buffer(b"".join(f32(*p) for p in corners(POINTS, SPREAD, SLOPE)))
    more = c.buffer(b"".join(f32(*a, *b) for a, b in zip(CUT, TINT)))
    zs = Attachment(planes, clear=(1.0, 0, 0, 0), store=wire.STORE_DONT_CARE)
    ops = [target_pass(drawn, SIZE, SIZE, depth=zs, stencil=zs, samples=n, resolve=shown, store=wire.RESOLVE),
           wire.pipeline(first), wire.dss(near), wire.stencil_ref(3), wire.buffer(VERTEX, 0, at), wire.buffer(VERTEX, 1, more),
           wire.buffer(FRAGMENT, 0, c.buffer(f32(1.0, 0.0) * STEPS)), wire.draw(TRIANGLE, 0, 3),
           wire.pipeline(later), wire.buffer(VERTEX, 0, back), wire.buffer(FRAGMENT, 0, colours),
           wire.dss(by_depth), wire.draw(TRIANGLE, 0, 6),
           wire.dss(by_stencil), wire.stencil_ref(0), wire.buffer_offset(FRAGMENT, 0, 256), wire.draw(TRIANGLE, 6, 6)]
    c.commit(ops, wire.end())
    c.check("color", shown, fmt, picture(lambda _, p: p[0], lambda _, p: mix(p, [k[1] for k in CUT]),
                                         lambda x, y: PALETTE[4] if y < half else PALETTE[3]), tol=1)
    return c


def whole(last):
    """The first of two triangles, of which nothing is discarded."""
    return lambda: picture(None, lambda linear, persp: last)


CASES = [
    ground,
    scene("varying", "behind the perspective-correct value that decides the discard, 1 sample"),
    scene("varying_4x", "the same with 4 samples, resolved", samples=4, fmt="RGBA16Float", tol=2e-3),
    scene("mask_4x", "behind the value that decides the sample mask, 4 samples, resolved", samples=4, fmt="RGBA16Float", tol=2e-3,
          mask=True),
    scene("half", "behind a 16-bit value", cut="half2 cut", kind="half2", test="in.cut.x < 0.5h", tol=2e-3),
    scene("linear", "behind a linear value", cut="float2 cut [[center_no_perspective]]",
          expected=lambda: picture(lambda l, _: l[0], lambda l, _: mix(l, [k[1] for k in CUT]))),
    scene("flat", "behind a flat value, which discards the second of two triangles", cut="float2 cut [[flat]]", twice=True,
          expected=whole(0.25)),
    scene("primitive", "behind the primitive's ID, which discards the second of two triangles", args=", uint id [[primitive_id]]",
          test="id == 1", value="float4(in.pos.z, in.tint, float(id) + 0.5)", twice=True, expected=whole(0.5)),
    scene("point", "behind the point coordinate", args=", float2 p [[point_coord]]", test="p.x < 0.5",
          value="float4(in.pos.z, in.tint, p.y)", point=True, expected=point_picture, tol=2e-3),
    scene("weights", "behind the perspective-correct barycentric weights", args=", float3 b [[barycentric_coord]]", test="b.x < 0.5",
          value="float4(in.pos.z, in.tint, b.y)", expected=lambda: picture(lambda _, p: p[0], lambda _, p: p[1])),
    scene("weights_linear", "behind the linear barycentric weights",
          args=", float3 b [[barycentric_coord, center_no_perspective]]", test="b.x < 0.5",
          value="float4(in.pos.z, in.tint, b.y)", expected=lambda: picture(lambda l, _: l[0], lambda l, _: l[1])),
    scene("first", "the depth decides the discard and keeps its place behind 1/w", test="in.pos.z < 0.375",
          expected=lambda: picture(lambda l, _: mix(l, SLOPE), lambda _, p: mix(p, [k[1] for k in CUT]), limit=0.375)),
]
