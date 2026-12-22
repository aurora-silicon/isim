"""Rasterization: triangles, culling and winding, scissor, viewport, points, lines, strips, primitive restart."""
from cases.common import *  # noqa: F401,F403
import case as C
from struct import pack

FMT = "BGRA8Unorm"


def clear_image(c):
    return Image(c.w, c.h, CLEAR)


def baseline():
    """Two axis-aligned rectangles, one constant colour each: the smallest native draw."""
    c = Case("raster_baseline", "raster", "two constant-colour rectangles, BGRA8Unorm")
    t = c.texture(FMT)
    q = Quads(c, [FMT])
    a = q.rect(4, 4, 30, 60, PALETTE[0])
    b = q.rect(34, 10, 60, 40, PALETTE[6])
    c.commit(target_pass(t, c.w, c.h), q.bind(), q.draw(a), q.draw(b), wire.end())
    img = clear_image(c)
    ref.fill_rect(img, 4, 4, 30, 60, PALETTE[0])
    ref.fill_rect(img, 34, 10, 60, 40, PALETTE[6])
    c.check("color", t, FMT, img)
    return c


def triangles():
    c = Case("raster_triangles", "raster", "arbitrary triangles; centres exactly on an edge are ignored")
    t = c.texture(FMT)
    q = Quads(c, [FMT])
    tris = [((3, 2), (40, 9), (12, 50)), ((60, 3), (63, 60), (30, 40)), ((10, 62), (50, 45), (55, 63))]
    hs = [q.tris(tri, PALETTE[i + 2]) for i, tri in enumerate(tris)]
    c.commit(target_pass(t, c.w, c.h), q.bind(), [q.draw(h) for h in hs], wire.end())
    img = clear_image(c)
    for i, tri in enumerate(tris):
        ref.fill_tri(img, tri, PALETTE[i + 2])
    c.check("color", t, FMT, img)
    return c


def cull_winding():
    """Six cells: cull None/Front/Back x winding CW/CCW; each cell has a CW and a CCW triangle."""
    c = Case("raster_cull_winding", "raster", "cull mode x front-facing winding", w=96, h=64)
    t = c.texture(FMT, 96, 64)
    q = Quads(c, [FMT])
    cells = []
    for i, (mode, wind) in enumerate([(m, w) for w in (wire.CW, wire.CCW)
                                      for m in (wire.CULL_NONE, wire.CULL_FRONT, wire.CULL_BACK)]):
        x0, y0 = 32 * (i % 3), 32 * (i // 3)
        cw = ((x0 + 2, y0 + 2), (x0 + 15, y0 + 2), (x0 + 2, y0 + 29))     # clockwise on screen
        ccw = ((x0 + 17, y0 + 2), (x0 + 17, y0 + 29), (x0 + 30, y0 + 2))  # counter-clockwise
        cells.append((mode, wind, cw, ccw, q.tris(cw, PALETTE[0]), q.tris(ccw, PALETTE[1])))
    cmds = [target_pass(t, 96, 64), q.bind()]
    img = Image(96, 64, CLEAR)
    for mode, wind, cw, ccw, hcw, hccw in cells:
        cmds += [wire.cull(mode), wire.winding(wind), q.draw(hcw), q.draw(hccw)]
        for tri, color in ((cw, PALETTE[0]), (ccw, PALETTE[1])):
            if not ref.culled(tri, mode, wind == wire.CCW):
                ref.fill_tri(img, tri, color)
    c.commit(cmds, wire.end())
    c.check("color", t, FMT, img)
    return c


def scissor():
    c = Case("raster_scissor", "raster", "scissor rectangles, changed between draws")
    t = c.texture(FMT)
    q = Quads(c, [FMT])
    full = q.rect(0, 0, 64, 64, PALETTE[0])
    full2 = q.rect(0, 0, 64, 64, PALETTE[2])
    full3 = q.rect(0, 0, 64, 64, PALETTE[7])
    c.commit(target_pass(t, 64, 64), q.bind(), wire.scissor(5, 7, 20, 30), q.draw(full),
             wire.scissor(30, 3, 33, 9), q.draw(full2), wire.scissor(0, 50, 64, 14), q.draw(full3),
             wire.scissor(40, 20, 0, 10), q.draw(full), wire.end())
    img = clear_image(c)
    ref.fill_rect(img, 5, 7, 25, 37, PALETTE[0])
    ref.fill_rect(img, 30, 3, 63, 12, PALETTE[2])
    ref.fill_rect(img, 0, 50, 64, 64, PALETTE[7])
    c.check("color", t, FMT, img)
    return c


def viewport():
    c = Case("raster_viewport", "raster", "viewports smaller than and offset within the target")
    t = c.texture(FMT)
    q = Quads(c, [FMT])
    # Full-NDC rectangles: corners at window (0,0)..(64,64) of the full target map to the viewport.
    full = q.rect(0, 0, 64, 64, PALETTE[1])
    half = q.rect(16, 16, 48, 48, PALETTE[5])
    c.commit(target_pass(t, 64, 64), q.bind(), wire.viewport(8, 4, 32, 16), q.draw(full),
             wire.viewport(32, 32, 32, 32), q.draw(half), wire.viewport(0, 40, 16, 8), q.draw(full), wire.end())
    img = clear_image(c)
    ref.fill_rect(img, 8, 4, 40, 20, PALETTE[1])
    ref.fill_rect(img, 40, 40, 56, 56, PALETTE[5])
    ref.fill_rect(img, 0, 40, 16, 48, PALETTE[1])
    c.check("color", t, FMT, img)
    return c


VS_POINTS = """
struct V { float4 pos [[position]]; float size [[point_size]]; };
vertex V @FN@(uint vid [[vertex_id]], const device float4 *p [[buffer(0)]]) {
    V o; o.pos = float4(p[vid].xy, 0.0, 1.0); o.size = p[vid].z; return o; }
"""


def points(name="raster_points", topo=wire.TOPO_UNSPECIFIED, about="point list with [[point_size]] 1..5"):
    c = Case(name, "raster", about)
    t = c.texture(FMT)
    vs = c.function(VS_POINTS, "vertex")
    fs = c.function(C.FS_CONST, "fragment")
    pid = c.pipeline(vs, fs, [FMT], topo=topo)
    pts = [(5.5, 5.5, 1), (12, 12, 2), (20.5, 20.5, 3), (30, 30, 4), (45.5, 12.5, 5), (50, 50, 2), (8, 56, 4)]
    vb = c.buffer(b"".join(wire.f32(2 * x / 64 - 1, 1 - 2 * y / 64, s, 1) for x, y, s in pts))
    cb = c.buffer(C.colors_block([PALETTE[3]]))
    c.commit(target_pass(t, 64, 64), wire.pipeline(pid), wire.buffer(VERTEX, 0, vb), wire.buffer(FRAGMENT, 0, cb),
             wire.draw(wire.POINT, 0, len(pts)), wire.end())
    img = clear_image(c)
    for x, y, s in pts:
        ref.fill_rect(img, int(x - s / 2), int(y - s / 2), int(x + s / 2), int(y + s / 2), PALETTE[3])
    c.check("color", t, FMT, img)
    return c


def points_class():
    return points("raster_points_class", wire.TOPO_POINT,
                  "point list with [[point_size]] 1..5, inputPrimitiveTopology Point")


def topology_classes():
    """Line and triangle draws from pipelines that declare their input primitive topology class."""
    c = Case("raster_topology_class", "raster", "inputPrimitiveTopology Line and Triangle pipelines")
    t = c.texture(FMT)
    ql = Quads(c, [FMT], topo=wire.TOPO_LINE)
    qt = Quads(c, [FMT], topo=wire.TOPO_TRIANGLE)
    segs = [((4, 10.5), (40, 10.5)), ((50.5, 4), (50.5, 60))]
    hl = ql.tris([p for s in segs for p in s], PALETTE[4])
    ht = qt.rect(8, 20, 40, 50, PALETTE[1])
    c.commit(target_pass(t, 64, 64), qt.bind(), qt.draw(ht), ql.bind(), ql.draw(hl, wire.LINE), wire.end())
    img = _line_image(c, segs, PALETTE[4])
    ref.fill_rect(img, 8, 20, 40, 50, PALETTE[1])
    c.check("color", t, FMT, img)
    return c


def _line_image(c, segs, color):
    """Axis-aligned segments along pixel centres: interior pixels covered, ends ignored."""
    img = clear_image(c)
    for (x0, y0), (x1, y1) in segs:
        if y0 == y1:
            y = int(y0)
            lo, hi = sorted((int(x0), int(x1)))
            for x in range(lo - 1, hi + 2):
                if 0 <= x < c.w:
                    img[x, y] = color if lo + 1 <= x <= hi - 2 else None
        else:
            x = int(x0)
            lo, hi = sorted((int(y0), int(y1)))
            for y in range(lo - 1, hi + 2):
                if 0 <= y < c.h:
                    img[x, y] = color if lo + 1 <= y <= hi - 2 else None
    return img


def lines():
    c = Case("raster_lines", "raster", "line list and line strip along pixel centres (ends ignored)")
    t = c.texture(FMT)
    t2 = c.texture(FMT)
    q = Quads(c, [FMT])
    segs = [((4, 10.5), (40, 10.5)), ((50.5, 4), (50.5, 60)), ((10, 30.5), (45, 30.5))]
    hl = q.tris([p for s in segs for p in s], PALETTE[4])
    hs = q.tris([(8, 40.5), (56, 40.5), (56.5, 41), (56.5, 60)], PALETTE[5])
    c.commit(target_pass(t, 64, 64), q.bind(), q.draw(hl, wire.LINE), wire.end(),
             target_pass(t2, 64, 64), q.bind(), q.draw(hs, wire.LINE_STRIP), wire.end())
    c.check("line_list", t, FMT, _line_image(c, segs, PALETTE[4]))
    img = _line_image(c, [((8, 40.5), (56, 40.5))], PALETTE[5])
    vert = _line_image(c, [((56.5, 41), (56.5, 60))], PALETTE[5])
    for i, p in enumerate(vert.px):
        if p != CLEAR:
            img.px[i] = p
    for x, y in [(55, 40), (56, 40), (57, 40), (56, 41), (56, 42), (55, 41), (57, 41)]:
        img[x, y] = None
    c.check("line_strip", t2, FMT, img)
    return c


def strip_cull():
    """A triangle strip keeps every triangle front-facing (odd triangles are reversed): with back-face
    culling the whole band is drawn."""
    c = Case("raster_strip", "raster", "triangle strip with back-face culling", w=64, h=32)
    t = c.texture(FMT, 64, 32)
    q = Quads(c, [FMT])
    # bottom, top, bottom, top, ...: the first triangle is clockwise on screen (front-facing)
    pts = [(4 + 10 * (i // 2), 28 if i % 2 == 0 else 4) for i in range(12)]
    h = q.tris(pts, PALETTE[8])
    c.commit(target_pass(t, 64, 32), q.bind(), wire.cull(wire.CULL_BACK), q.draw(h, wire.TRIANGLE_STRIP), wire.end())
    img = Image(64, 32, CLEAR)
    ref.fill_rect(img, 4, 4, 54, 28, PALETTE[8])
    first = (pts[0], pts[1], pts[2])
    if not ref.front_facing(first):
        raise ValueError("raster_strip: first triangle must be front-facing")
    c.check("color", t, FMT, img)
    return c


def restart(index_type):
    bits = 16 if index_type == wire.U16 else 32
    c = Case(f"raster_restart_u{bits}", "raster", f"indexed triangle strip with primitive restart (0x{'f' * (bits // 4)})")
    t = c.texture(FMT)
    q = Quads(c, [FMT])
    quads = [(4, 4, 28, 28), (36, 36, 60, 60), (36, 4, 60, 28)]
    pts = []
    for x0, y0, x1, y1 in quads:
        pts += ref.rect_strip(x0, y0, x1, y1)
    h = q.tris(pts, PALETTE[9])
    idx = []
    for i in range(len(quads)):
        idx += [4 * i, 4 * i + 1, 4 * i + 2, 4 * i + 3, (1 << bits) - 1]
    idx.pop()
    data = pack(f"<{len(idx)}{'H' if bits == 16 else 'I'}", *idx)
    ib = c.buffer(data)
    c.commit(target_pass(t, 64, 64), q.bind(), wire.buffer_offset(FRAGMENT, 0, 0),
             wire.draw_indexed(wire.TRIANGLE_STRIP, len(idx), index_type, ib), wire.end())
    img = clear_image(c)
    for x0, y0, x1, y1 in quads:
        ref.fill_rect(img, x0, y0, x1, y1, PALETTE[9])
    c.check("color", t, FMT, img)
    return c


def fill_lines():
    """MTLTriangleFillModeLines: the interior of a large triangle stays clear; its edges are drawn."""
    c = Case("raster_fill_lines", "raster", "wireframe fill mode: interior untouched, edges ignored")
    t = c.texture(FMT)
    q = Quads(c, [FMT])
    tri = ((4, 4), (60, 4), (4, 60))
    h = q.tris(tri, PALETTE[0])
    c.commit(target_pass(t, 64, 64), q.bind(), wire.fill_mode(wire.LINES), q.draw(h), wire.end())
    img = Image(64, 64, CLEAR)
    for y in range(64):
        for x in range(64):
            # within 2 px of an edge: ignored; strictly inside further than that: clear
            near = min(abs(x + 0.5 - 4), abs(y + 0.5 - 4), abs((x + 0.5) + (y + 0.5) - 64) / 1.4142)
            if near < 2.5 and ref.inside(((1, 1), (67, 1), (1, 67)), (x + 0.5, y + 0.5)) != 0:
                img[x, y] = None
    c.check("color", t, FMT, img)
    return c


CASES = [baseline, triangles, cull_winding, scissor, viewport, points, points_class, topology_classes, lines,
         strip_cull,
         lambda: restart(wire.U16), lambda: restart(wire.U32), fill_lines]
