"""Mesh pipelines of the shapes and descriptors real apps use beside the per-primitive colour of modern_geometry: vertices
of a position alone, one primitive, lines, the largest meshes, and every colour format and number of
targets a vertex pipeline takes, blended, masked, read back and multisampled.

Apple's linker drops what the fragment function does not read, so a mesh whose fragment function reads none of its outputs
ends at the four words of the position, whatever its source declares."""
from cases.common import *  # noqa: F401,F403
from cases.blend_util import blend, format_values, fs_mrt, quantize, tile_bytes, value_bytes, RED, GREEN, BLUE, ALPHA
from cases.colorformats import CLEAR_GROUPS
import case as C
import ref
import wire
from fractions import Fraction as Fr
from formats import DEPTH, FORMATS

FMT = "RGBA8Unorm"


def script(colors):
    """An Apple pipeline script's colour attachments."""
    colors = [c if isinstance(c, Color) or c is None else Color(c) for c in colors]
    return [c.script() if c else {"pixel_format": "Invalid"} for c in colors]


def mesh_pipe(c, ms, fs, colors, object_=0, threads=(0, 0), payload=0, **more):
    """The mesh pipeline (MESH_RPS_NEW) and its Apple script."""
    entry = dict(mesh_function=ms, color_attachments=script(colors))
    if fs:
        entry["fragment_function"] = fs
    if object_:
        entry["object_function"] = object_
    if more.get("samples", 1) > 1:
        entry["raster_sample_count"] = more["samples"]
    if more.get("a2c"):
        entry["alpha_to_coverage_enabled"] = True
    c.apple("mesh_render", **entry)
    return c.mesh_pipeline(ms, fs, colors, os_=object_, max_object=threads[0], max_mesh=threads[1], payload=payload, **more)


def rects_buffer(c, rects, size=None):
    """(clip x0, y0, x1, y1) of rectangles in a window of `size` (the case's), one float4 each."""
    w, h = size or (c.w, c.h)
    return c.buffer(b"".join(f32(2.0 * x0 / w - 1.0, 1.0 - 2.0 * y0 / h, 2.0 * x1 / w - 1.0, 1.0 - 2.0 * y1 / h)
                             for x0, y0, x1, y1 in rects))


# A rectangle of two triangles for each threadgroup. %s: the vertex's and the primitive's further fields and what sets them.
RECT = """
struct V { float4 pos [[position]]; %(vfields)s };
%(pstruct)s
using M = mesh<V, %(ptype)s, 4, 2, topology::triangle>;
[[mesh]] void @FN@(M m, uint t [[thread_index_in_threadgroup]], uint g [[threadgroup_position_in_grid]],
                   constant float4 *rects [[buffer(0)]]%(args)s) {
    float4 r = rects[g];
    if (t < 4) {
        V v; v.pos = float4((t & 1) ? r.z : r.x, (t & 2) ? r.w : r.y, %(z)s, 1.0); %(vset)s
        m.set_vertex(t, v);
    }
    if (t < 2) {
        %(pset)s
        m.set_index(3 * t, t); m.set_index(3 * t + 1, t + 1); m.set_index(3 * t + 2, t + 2);
    }
    if (t == 0) m.set_primitive_count(2);
}
"""


def rect_source(**parts):
    return RECT % {**dict(vfields="", pstruct="", ptype="void", args="", z="0.0", vset="", pset=""), **parts}


RECTS = [(2, 3, 20, 30), (24, 8, 60, 26), (10, 36, 50, 62)]
DRAW = ((3, 1, 1), (1, 1, 1), (4, 1, 1))


def draw_rects(c, source, name_color, formats=(FMT,)):
    """Three rectangles of one colour by a mesh function of `source`, whose fragment function returns buffer(0)."""
    t = c.texture(formats[0])
    p = mesh_pipe(c, c.function(source, "mesh"), c.function(C.FS_CONST, "fragment"), list(formats), threads=(0, 4))
    c.commit(target_pass(t, c.w, c.h), wire.pipeline(p), wire.mesh_buffer(wire.MESH_STAGE, 0, rects_buffer(c, RECTS)),
             wire.set_bytes(FRAGMENT, 0, f32(*name_color)), wire.draw_mesh_threadgroups(*DRAW), wire.end())
    return t


# Positions alone ----------------------------------------------------------------------------------------------------

MS_TRIANGLE = """
struct V { float4 p [[position]]; };
using M = mesh<V, void, 3, 1, topology::triangle>;
[[mesh]] void @FN@(M m, uint t [[thread_index_in_threadgroup]]) {
    V v; v.p = float4(t == 1 ? 3 : -1, t == 2 ? 3 : -1, 0.5, 1); m.set_vertex(t, v); m.set_index(t, t);
    if (t == 0) m.set_primitive_count(1); }
"""
FS_GREEN = "\nfragment float4 @FN@() { return float4(0, 1, 0, 1); }\n"


def only_triangle():
    c = Case("mesh_only_triangle", "modern", "mesh<V, void, 3, 1, triangle> of a position alone and a fragment function "
             "without input: one triangle over the whole target")
    t = c.texture(FMT)
    p = mesh_pipe(c, c.function(MS_TRIANGLE, "mesh"), c.function(FS_GREEN, "fragment"), [FMT])
    c.commit(target_pass(t, 64, 64), wire.pipeline(p), wire.draw_mesh_threadgroups((1, 1, 1), (1, 1, 1), (3, 1, 1)), wire.end())
    c.check("color", t, FMT, Image(64, 64, (0.0, 1.0, 0.0, 1.0)))
    return c


def only(name, about, drawn=(0, 1, 2), **parts):
    c = Case(f"mesh_only_{name}", "modern", about)
    color = PALETTE[5]
    t = draw_rects(c, rect_source(**parts), color)
    img = Image(64, 64, CLEAR)
    for i in drawn:
        ref.fill_rect(img, *RECTS[i], color)
    c.check("color", t, FMT, img)
    return c


def only_rects():
    return only("rects", "three threadgroups of a rectangle, positions alone")


def only_unread():
    return only("unread", "a vertex colour and a primitive's record that the fragment function does not read: the linker "
                "leaves the position", vfields="float4 color; float2 uv;", pstruct="struct P { float4 tint; };", ptype="P",
                vset="v.color = r; v.uv = r.xy;", pset="P p; p.tint = r; m.set_primitive(t, p);")


def only_culled():
    return only("culled", "positions alone beside [[primitive_culled]]: both triangles of the second rectangle are culled",
                drawn=(0, 2), pstruct="struct P { bool culled [[primitive_culled]]; };", ptype="P",
                pset="P p; p.culled = g == 1; m.set_primitive(t, p);")


# One primitive, lines, the largest mesh -----------------------------------------------------------------------------

MS_LINE = """
struct V { float4 pos [[position]]; };
using M = mesh<V, void, 2, 1, topology::line>;
[[mesh]] void @FN@(M m, uint t [[thread_index_in_threadgroup]], uint g [[threadgroup_position_in_grid]],
                   constant float4 *at [[buffer(0)]]) {
    V v; v.pos = float4(t ? at[g].zw : at[g].xy, 0.0, 1.0); m.set_vertex(t, v); m.set_index(t, t);
    if (t == 0) m.set_primitive_count(1); }
"""
SEGMENTS = [(4, 10.5, 40, 10.5), (50.5, 4, 50.5, 60), (10, 30.5, 45, 30.5)]


def line():
    from cases.raster import _line_image
    c = Case("mesh_line", "modern", "mesh<V, void, 2, 1, line> of positions alone: three lines along pixel centres (ends "
             "ignored)")
    t = c.texture(FMT)
    p = mesh_pipe(c, c.function(MS_LINE, "mesh"), c.function(C.FS_CONST, "fragment"), [FMT])
    c.commit(target_pass(t, 64, 64), wire.pipeline(p), wire.mesh_buffer(wire.MESH_STAGE, 0, rects_buffer(c, SEGMENTS)),
             wire.set_bytes(FRAGMENT, 0, f32(*PALETTE[4])), wire.draw_mesh_threadgroups((3, 1, 1), (1, 1, 1), (2, 1, 1)),
             wire.end())
    c.check("color", t, FMT, _line_image(c, [((x0, y0), (x1, y1)) for x0, y0, x1, y1 in SEGMENTS], PALETTE[4]))
    return c


MS_RECORD = """
struct V { float4 pos [[position]]; };
struct P { float4 color [[flat]]; };
using M = mesh<V, P, 3, 1, topology::triangle>;
[[mesh]] void @FN@(M m, uint t [[thread_index_in_threadgroup]], uint g [[threadgroup_position_in_grid]],
                   constant float4 *at [[buffer(0)]], constant float4 *colors [[buffer(1)]]) {
    V v; v.pos = float4(at[3 * g + t].xy, 0.0, 1.0); m.set_vertex(t, v); m.set_index(t, t);
    if (t == 0) { P p; p.color = colors[g]; m.set_primitive(0, p); m.set_primitive_count(1); } }
"""
FS_RECORD = """
struct P { float4 color [[flat]]; };
struct F { P p; };
fragment float4 @FN@(F in [[stage_in]]) { return in.p.color; }
"""


def one_record():
    c = Case("mesh_one_record", "modern", "one primitive with a record and positions alone: four triangles, a colour each")
    tris = [[(4, 4), (28, 4), (4, 28)], [(36, 4), (60, 4), (60, 28)], [(4, 36), (4, 60), (28, 60)], [(60, 36), (60, 60), (36, 60)]]
    t = c.texture(FMT)
    p = mesh_pipe(c, c.function(MS_RECORD, "mesh"), c.function(FS_RECORD, "fragment"), [FMT])
    c.commit(target_pass(t, 64, 64), wire.pipeline(p),
             wire.mesh_buffer(wire.MESH_STAGE, 0, c.buffer(clip_positions([q for tri in tris for q in tri], 64, 64))),
             wire.mesh_buffer(wire.MESH_STAGE, 1, c.buffer(float4s(PALETTE[:4]))),
             wire.draw_mesh_threadgroups((4, 1, 1), (1, 1, 1), (3, 1, 1)), wire.end())
    img = Image(64, 64, CLEAR)
    for tri, color in zip(tris, PALETTE):
        ref.fill_tri(img, tri, color)
    c.check("color", t, FMT, img)
    return c


MS_LARGEST = """
struct V { float4 pos [[position]]; };
using M = mesh<V, void, 256, 256, topology::triangle>;
[[mesh]] void @FN@(M m, uint t [[thread_index_in_threadgroup]]) {
    float2 at = float2(t % 8, t / 8) * 8.0;
    for (uint k = 0; k < 4; k++) {
        float2 p = at + float2((k & 1) ? 7.0 : 1.0, (k & 2) ? 6.0 : 2.0);
        V v; v.pos = float4(p.x / 32.0 - 1.0, 1.0 - p.y / 32.0, 0.0, 1.0); m.set_vertex(4 * t + k, v);
    }
    // each cell's two triangles, then both again: 256 primitives
    for (uint k = 0; k < 4; k++)
        for (uint i = 0; i < 3; i++) m.set_index(3 * (4 * t + k) + i, 4 * t + (k & 1) + i);
    if (t == 0) m.set_primitive_count(256);
}
"""


def largest():
    c = Case("mesh_largest", "modern", "mesh<V, void, 256, 256, triangle> by 64 threads: 8 x 8 "
             "rectangles, each drawn twice with additive blending")
    t = c.texture(FMT)
    p = mesh_pipe(c, c.function(MS_LARGEST, "mesh"), c.function(C.FS_CONST, "fragment"),
                  [Color(FMT, blend=True, src="One", dst="One")])
    c.commit(target_pass(t, 64, 64, clear=(0.0, 0.0, 0.0, 0.0)), wire.pipeline(p), wire.set_bytes(FRAGMENT, 0, f32(0.2, 0.4, 0.0, 0.2)),
             wire.draw_mesh_threadgroups((1, 1, 1), (1, 1, 1), (64, 1, 1)), wire.end())
    img = Image(64, 64, (0.0, 0.0, 0.0, 0.0))
    for k in range(64):
        x, y = k % 8 * 8, k // 8 * 8
        ref.fill_rect(img, x + 1, y + 2, x + 7, y + 6, (0.4, 0.8, 0.0, 0.4))
    c.check("color", t, FMT, img)
    return c


# More than 256 primitives. Primitive k < drawn draws triangle k % 392 of a grid of 14 x 14 cells of 4 pixels, two to a cell; the
# others, one or two, cover the window's upper left half. Vertices 0 to 224 are the grid's corners, 225 to 227 the half's, whose
# long edge passes no pixel centre.
MS_MANY = """
struct V { float4 pos [[position]]; };
%(pstruct)s
using M = mesh<V, %(ptype)s, 256, %(most)d, topology::triangle>;
[[mesh]] void @FN@(M m, uint t [[thread_index_in_threadgroup]], uint n [[threads_per_threadgroup]],
                   uint g [[threadgroup_position_in_grid]], constant uint2 *counts [[buffer(0)]], constant float4 *at [[buffer(1)]]) {
    uint count = counts[g].x, drawn = counts[g].y;
    for (uint k = t; k < 228; k += n) {
        float2 p = k < 225 ? float2(k %% 15, k / 15) * 4.0 + 4.0 : float2(k == 226 ? 63.5 : 0.0, k == 227 ? 63.5 : 0.0);
        V v; v.pos = float4(at[g].xy + p * at[g].zw, 0.0, 1.0); m.set_vertex(k, v);
    }
    for (uint k = t; k < count; k += n) {
        uint j = k %% 392, cell = j / 2, corner = cell / 14 * 15 + cell %% 14, odd = j & 1;
        m.set_index(3 * k, k < drawn ? corner + odd : 225);
        m.set_index(3 * k + 1, k < drawn ? (odd ? corner + 15 : corner + 1) : 226);
        m.set_index(3 * k + 2, k < drawn ? (odd ? corner + 16 : corner + 15) : 227);
        %(pset)s
    }
    if (t == 0) m.set_primitive_count(count);
}
"""


def many_source(most, **parts):
    return MS_MANY % {**dict(pstruct="", ptype="void", pset="", most=most), **parts}


def many_buffers(c, counts, window=64):
    """The two buffers of MS_MANY: a count for each threadgroup, whose windows of 64 x 64 pixels lie side by side."""
    scale = 2.0 / window
    at = b"".join(f32(g % (window // 64) * 64 * scale - 1.0, 1.0 - g // (window // 64) * 64 * scale, scale, -scale) for g in range(len(counts)))
    return [wire.mesh_buffer(wire.MESH_STAGE, 0, c.buffer(u32(*(x for n in counts for x in (n, many_drawn(n)))))),
            wire.mesh_buffer(wire.MESH_STAGE, 1, c.buffer(at))]


def many_drawn(count):
    """How many primitives draw the grid: an even number, so whole cells."""
    return max(0, count - 2 + count % 2)


def many(name, about, most, counts, window=64):
    """Each primitive adds the same colour, so a pixel says how many covered it."""
    def make():
        c = Case(f"mesh_primitives_{name}", "modern", about, window, window)
        t = c.texture(FMT)
        p = mesh_pipe(c, c.function(many_source(most), "mesh"), c.function(C.FS_CONST, "fragment"),
                      [Color(FMT, blend=True, src="One", dst="One")])
        c.commit(target_pass(t, window, window, clear=(0.0, 0.0, 0.0, 0.0)), wire.pipeline(p), *many_buffers(c, counts, window),
                 wire.set_bytes(FRAGMENT, 0, f32(0.2, 0.0, 0.2, 0.2)),
                 wire.draw_mesh_threadgroups((len(counts), 1, 1), (1, 1, 1), (64, 1, 1)), wire.end())
        times, img = Image(window, window, 0), Image(window, window, CLEAR)
        for g, count in enumerate(counts):
            x0, y0, drawn = g % (window // 64) * 64, g // (window // 64) * 64, many_drawn(count)
            for cell in range(196):
                x, y = x0 + 4 + cell % 14 * 4, y0 + 4 + cell // 14 * 4
                ref.fill_rect(times, x, y, x + 4, y + 4, len(range(2 * cell, drawn, 392)))
            half = [(x0, y0), (x0 + Fr(127, 2), y0), (x0, y0 + Fr(127, 2))]
            ref.fill_tri(times, half, lambda x, y: times[x, y] + count - drawn)
        ref.fill_rect(img, 0, 0, window, window, lambda x, y: (times[x, y] / 5, 0.0, times[x, y] / 5, times[x, y] / 5))
        c.check("color", t, FMT, img)
        return c
    make.__name__ = name
    return make


def many_colour(k):
    return ((k & 15) / 15, (k >> 4 & 15) / 15, (k >> 8) / 1.0, 1.0)


def many_shown(name, about, count, shown=lambda k: True, **parts):
    """Every primitive has a record with its number as a colour, and the last one drawn shows."""
    def make():
        c = Case(f"mesh_primitives_{name}", "modern", about)
        t = c.texture(FMT)
        source = many_source(count, ptype="P", **parts)
        p = mesh_pipe(c, c.function(source, "mesh"), c.function(FS_RECORD, "fragment"), [FMT])
        # Every primitive is one of the grid's.
        buffers = [wire.mesh_buffer(wire.MESH_STAGE, 0, c.buffer(u32(count, count))),
                   wire.mesh_buffer(wire.MESH_STAGE, 1, c.buffer(f32(-1.0, 1.0, 2.0 / 64, -2.0 / 64)))]
        c.commit(target_pass(t, 64, 64), wire.pipeline(p), *buffers,
                 wire.draw_mesh_threadgroups((1, 1, 1), (1, 1, 1), (32, 1, 1)), wire.end())
        img = Image(64, 64, CLEAR)
        for k in filter(shown, range(count)):
            x, y = 4 + k % 392 // 2 % 14 * 4, 4 + k % 392 // 2 // 14 * 4
            tri = [(x + 4, y), (x, y + 4), (x + 4, y + 4)] if k & 1 else [(x, y), (x + 4, y), (x, y + 4)]
            ref.fill_tri(img, tri, many_colour(k))
        c.check("color", t, FMT, img)
        return c
    make.__name__ = name
    return make


NUMBER = "float4(k & 15, k >> 4 & 15, 15 * (k >> 8), 15) / 15.0"
MANY = [
    many("257", "257 triangles of one threadgroup, the last over half the target, adding up", 257, [257]),
    many("320", "320 triangles of one threadgroup, the last two over half the target, adding up", 320, [320]),
    many("511", "511 triangles of one threadgroup, the last over half the target, adding up", 511, [511]),
    many("512", "512 triangles of one threadgroup, the last two over half the target, adding up", 512, [512]),
    many("counts", "threadgroups of 1, 512, 256 and 300 triangles, of 512 there can be", 512, [1, 512, 256, 300], 128),
    many_shown("record", "512 triangles, each with a record that names it", 512,
               pstruct="struct P { float4 color [[flat]]; };", pset=f"P p; p.color = {NUMBER}; m.set_primitive(k, p);"),
    many_shown("cull", "512 triangles, of which every third is culled", 512, lambda k: k % 3 != 1,
               pstruct="struct P { float4 color [[flat]]; bool culled [[primitive_culled]]; };",
               pset=f"P p; p.color = {NUMBER}; p.culled = k % 3 == 1; m.set_primitive(k, p);"),
]


# Colour targets -----------------------------------------------------------------------------------------------------

def targets(name, about, atts):
    """One mesh pipeline that writes every target; None: an attachment that is not set. Two of the three rectangles, each
    with its own values."""
    c = Case(f"mesh_targets_{name}", "modern", f"{about}: {', '.join(a or 'none' for a in atts)}")
    values = {i: format_values(f) for i, f in enumerate(atts) if f}
    textures = {i: c.texture(atts[i]) for i in values}
    p = mesh_pipe(c, c.function(rect_source(), "mesh"), c.function(fs_mrt(atts), "fragment"), atts, threads=(0, 4))
    att = [Attachment(textures[i], clear=values[i][i % 4]) if i in values else None for i in range(len(atts))]
    ops = [wire.render_pass(att, 64, 64), wire.pipeline(p)]
    for k in (0, 1):
        ops += [wire.mesh_buffer(wire.MESH_STAGE, 0, rects_buffer(c, [RECTS[k]])),
                wire.set_bytes(FRAGMENT, 0, b"".join(value_bytes(atts[i], v[(i + k + 1) % 4]) for i, v in values.items())),
                wire.draw_mesh_threadgroups((1, 1, 1), *DRAW[1:])]
    c.commit(ops, wire.end())
    for i, v in values.items():
        img = Image(64, 64, v[i % 4])
        for k in (0, 1):
            ref.fill_rect(img, *RECTS[k], v[(i + k + 1) % 4])
        c.check(f"color{i}", textures[i], atts[i], img, tol=1 if FORMATS[atts[i]].kind == "srgb" else 0)
    return c


def format_groups():
    """Every format a vertex pipeline draws to, at most 8 and 64 bytes a pixel at a time."""
    out = []
    for kind, names in CLEAR_GROUPS.items():
        part = []
        for n in names + [None]:
            if n is None or len(part) == 8 or tile_bytes(part + [n]) > 64:
                out.append((f"{kind}_{sum(k.startswith(kind) for k, _ in out)}", part))
                part = []
            if n:
                part.append(n)
    return out


def blended():
    c = Case("mesh_blend", "modern", "two targets of one mesh pipeline, each with its own blending and write mask")
    atts = [Color(FMT, blend=True, src="SourceAlpha", dst="OneMinusSourceAlpha", src_a="One", dst_a="Zero", mask=RED | BLUE | ALPHA),
            Color("RGBA16Float", blend=True, src="One", dst="One", op="ReverseSubtract", op_a="Max", mask=GREEN | ALPHA)]
    clear = [(0.2, 0.4, 0.6, 1.0), (4.0, 8.0, 2.0, 0.5)]
    s = [(1.0, 0.8, 0.0, 0.4), (1.0, 2.5, 0.25, 0.75)]
    textures = [c.texture(a.fmt.name) for a in atts]
    p = mesh_pipe(c, c.function(rect_source(), "mesh"), c.function(fs_mrt([a.fmt for a in atts]), "fragment"), atts, threads=(0, 4))
    c.commit(wire.render_pass([Attachment(t, clear=v) for t, v in zip(textures, clear)], 64, 64), wire.pipeline(p),
             wire.mesh_buffer(wire.MESH_STAGE, 0, rects_buffer(c, RECTS)),
             wire.set_bytes(FRAGMENT, 0, b"".join(value_bytes(a.fmt, v) for a, v in zip(atts, s))),
             wire.draw_mesh_threadgroups(*DRAW), wire.end())
    for i, a in enumerate(atts):
        img = Image(64, 64, clear[i])
        for r in RECTS:
            ref.fill_rect(img, *r, blend(a, s[i], quantize(a.fmt, clear[i])))
        c.check(f"color{i}", textures[i], a.fmt, img)
    return c


FS_FETCH = """
fragment float4 @FN@(float4 dst [[color(0)]], constant float4 &c [[buffer(0)]]) { return float4(dst.gbr, 1.0) * c; }
"""


def fetch():
    c = Case("mesh_fetch", "modern", "the fragment function of a mesh pipeline reads [[color(0)]]: two draws over each other")
    t = c.texture(FMT)
    clear = (0.2, 0.4, 0.8, 1.0)
    p = mesh_pipe(c, c.function(rect_source(), "mesh"), c.function(FS_FETCH, "fragment"), [FMT], threads=(0, 4))
    rects = rects_buffer(c, [RECTS[1], RECTS[2], RECTS[1]])
    c.commit(target_pass(t, 64, 64, clear=clear), wire.pipeline(p), wire.mesh_buffer(wire.MESH_STAGE, 0, rects),
             wire.set_bytes(FRAGMENT, 0, f32(1.0, 1.0, 1.0, 1.0)), wire.draw_mesh_threadgroups(*DRAW), wire.end())
    turn = lambda v: (v[1], v[2], v[0], 1.0)
    img = Image(64, 64, clear)
    ref.fill_rect(img, *RECTS[1], turn(turn(clear)))
    ref.fill_rect(img, *RECTS[2], turn(clear))
    c.check("color", t, FMT, img)
    return c


def alpha_to_coverage():
    c = Case("mesh_a2c", "modern", "4 samples and alpha to coverage: alpha 1 covers every sample, alpha 0 none")
    ms, rt = c.texture(FMT, samples=4), c.texture(FMT)
    p = mesh_pipe(c, c.function(rect_source(), "mesh"), c.function(C.FS_CONST, "fragment"), [FMT], threads=(0, 4), samples=4, a2c=True)
    ops = [target_pass(ms, 64, 64, samples=4, resolve=rt, store=wire.RESOLVE), wire.pipeline(p)]
    for r, alpha in zip(RECTS, (1.0, 0.0, 1.0)):
        ops += [wire.mesh_buffer(wire.MESH_STAGE, 0, rects_buffer(c, [r])), wire.set_bytes(FRAGMENT, 0, f32(0.8, 0.4, 0.2, alpha)),
                wire.draw_mesh_threadgroups((1, 1, 1), *DRAW[1:])]
    c.commit(ops, wire.end())
    img = Image(64, 64, CLEAR)
    for r in (RECTS[0], RECTS[2]):
        ref.fill_rect(img, *r, (0.8, 0.4, 0.2, 1.0))
    c.check("resolve", rt, FMT, img)
    return c


def depth():
    c = Case("mesh_depth", "modern", "a Depth32Float attachment and two targets: the depth test of three rectangles over each "
             "other, the nearest drawn first")
    t, u, d = c.texture(FMT), c.texture("RG16Float"), c.texture("Depth32Float")
    source = rect_source(z="depth[g]", args=", constant float *depth [[buffer(1)]]")
    fs = c.function(fs_mrt([FMT, "RG16Float"]), "fragment")
    p = mesh_pipe(c, c.function(source, "mesh"), fs, [FMT, "RG16Float"], threads=(0, 4), depth=DEPTH["Depth32Float"])
    state = c.depth_stencil("Less", True)
    rects, zs = [(8, 8, 40, 40), (24, 24, 60, 60), (0, 0, 64, 64)], [0.25, 0.5, 0.75]
    ops = [wire.render_pass([Attachment(t), Attachment(u, clear=(0.0, 0.0, 0.0, 1.0))], 64, 64, depth=Attachment(d, clear=(1.0, 0, 0, 0))),
           wire.pipeline(p), wire.dss(state)]
    colors = [(PALETTE[k], (k + 1.0, k + 0.5)) for k in range(3)]
    for r, z, (a, b) in zip(rects, zs, colors):
        ops += [wire.mesh_buffer(wire.MESH_STAGE, 0, rects_buffer(c, [r])), wire.mesh_bytes(wire.MESH_STAGE, 1, f32(z)),
                wire.set_bytes(FRAGMENT, 0, value_bytes(FMT, a) + value_bytes("RG16Float", b)),
                wire.draw_mesh_threadgroups((1, 1, 1), *DRAW[1:])]
    c.commit(ops, wire.end())
    for i, (tex, fmt) in enumerate(((t, FMT), (u, "RG16Float"))):
        img = Image(64, 64, None)
        for k in (2, 1, 0):
            ref.fill_rect(img, *rects[k], colors[k][i])
        c.check(f"color{i}", tex, fmt, img)
    return c


# A pass that draws everything more than once ------------------------------------------------------------------------

def rate_map():
    sw, sh, pw = 256, 64, 160
    c = Case("mesh_rate_map", "modern",
             "mesh draws through a rasterization rate map: screen 256x64, columns [1.0, 0.25], a target of 160x64, a screen "
             "x of 128 on at 128 + (x - 128) / 4; a scissor in screen space for the second draw", w=pw, h=sh)
    rects = [(0, 0, 132, 32), (140, 8, 256, 40), (60, 40, 148, 64)]
    t, rid = c.texture(FMT, pw, sh), c.new_id()
    p = mesh_pipe(c, c.function(rect_source(), "mesh"), c.function(C.FS_CONST, "fragment"), [FMT], threads=(0, 4))
    c.records.append((wire.RRM_NEW, wire.rate_map_new(rid, sw, sh, [1.0, 0.25], [1.0])))
    c.commit(target_pass(t, pw, sh), wire.rate_map(rid), wire.viewport(0, 0, sw, sh), wire.pipeline(p),
             wire.mesh_buffer(wire.MESH_STAGE, 0, rects_buffer(c, rects, (sw, sh))),
             wire.set_bytes(FRAGMENT, 0, f32(*PALETTE[6])), wire.draw_mesh_threadgroups(*DRAW),
             wire.scissor(100, 0, 60, 64), wire.set_bytes(FRAGMENT, 0, f32(*PALETTE[7])), wire.draw_mesh_threadgroups(*DRAW),
             wire.end())
    img = Image(pw, sh, CLEAR)
    for px in range(pw):
        sx = px + 0.5 if px < 128 else 128 + (px - 127.5) * 4
        for py in range(sh):
            for x0, y0, x1, y1 in rects:
                if x0 < sx < x1 and y0 <= py < y1:
                    img[px, py] = PALETTE[7] if 100 <= sx < 160 else PALETTE[6]
                elif sx in (x0, x1) and y0 <= py < y1:
                    img[px, py] = None
    c.check("physical", t, FMT, img)
    return c


def two_views():
    c = Case("mesh_two_views", "modern",
             "a mesh draw whose functions read no amplification id under a vertex amplification count of 2, then one under 1: "
             "added up, three times the colour")
    a = Color("RGBA16Float", blend=True, src="One", dst="One")
    colour = (0.25, 0.125, 0.5, 0.0625)
    t = c.texture("RGBA16Float")
    p = mesh_pipe(c, c.function(rect_source(), "mesh"), c.function(C.FS_CONST, "fragment"), [a], threads=(0, 4))
    c.commit(target_pass(t, 64, 64, clear=(0.0, 0.0, 0.0, 0.0)), wire.pipeline(p),
             wire.mesh_buffer(wire.MESH_STAGE, 0, rects_buffer(c, RECTS)), wire.set_bytes(FRAGMENT, 0, f32(*colour)),
             wire.amplify(2), wire.draw_mesh_threadgroups(*DRAW), wire.amplify(1), wire.draw_mesh_threadgroups(*DRAW), wire.end())
    img = Image(64, 64, (0.0, 0.0, 0.0, 0.0))
    for r in RECTS:
        ref.fill_rect(img, *r, tuple(3 * v for v in colour))
    c.check("color", t, "RGBA16Float", img)
    return c


CASES = [rate_map, two_views, only_triangle, only_rects, only_unread, only_culled, line, one_record, largest, *MANY, blended, fetch, alpha_to_coverage,
         depth,
         *(lambda n=n, a=a: targets(n, "the formats a vertex pipeline draws to", a) for n, a in format_groups()),
         lambda: targets("gaps", "attachments 1, 3 and 6 alone", [None, "RGBA8Unorm", None, "RG16Float", None, None, "R32Uint"])]
