"""Tile-memory gap cases of the modern family (modern-tile lane): read-only [[color(n)]] inputs, programmable
blending next to fixed-function blending, and raster order groups on colour attachments. Every value stays on the
51/255 grid (modern_fbfetch_ca_pass: on k/255 with no rounding ties), so the pixels are exact."""
from cases.common import *  # noqa: F401,F403
from cases.modern_render import FS_FETCH_OPS, _op8, f8, rects_buffer, u8
import struct

import case as C
import ref
import wire
from wire import VERTEX, FRAGMENT, TRIANGLE, u32

FMT = "BGRA8Unorm"

FS_RO_WRITE = """
struct O { float4 c0 [[color(0)]]; float4 c1 [[color(1)]]; };
fragment O @FN@(float4 d0 [[color(0)]], constant float4 &col [[buffer(0)]]) { O o; o.c0 = d0; o.c1 = col; return o; }
"""
FS_RO_READ = """
fragment float4 @FN@(float4 d1 [[color(1)]]) { return float4(d1.b, d1.r, 1.0 - d1.g, 1.0); }
"""


def fbfetch_readonly_mrt():
    c = Case("modern_fbfetch_readonly_mrt", "modern", "read-only [[color(1)]]: a fragment that writes only "
             "attachment 0 reads attachment 1 (Apple keeps one pixel class of its partition); writes of attachment 1 "
             "by another pipeline before and after each read must be ordered", w=32, h=32)
    t0, t1 = c.texture(FMT), c.texture(FMT)
    vs = c.function(C.VS_POS, "vertex")
    p_w = c.pipeline(vs, c.function(FS_RO_WRITE, "fragment"), [FMT, FMT])
    p_r = c.pipeline(vs, c.function(FS_RO_READ, "fragment"), [FMT, FMT])
    steps = [("w", (0, 0, 20, 24), (0.2, 0.4, 1.0, 1.0)), ("r", (4, 4, 28, 20), None),
             ("w", (8, 8, 32, 32), (1.0, 0.0, 0.6, 1.0)), ("r", (0, 12, 24, 32), None),
             ("w", (12, 0, 24, 16), (0.4, 0.8, 0.0, 1.0)), ("r", (10, 2, 30, 30), None)]
    vb = rects_buffer(c, [r for _, r, _ in steps])
    cols = [col for kind, _, col in steps if kind == "w"]
    cb = c.buffer(C.colors_block(cols))
    clear0, clear1 = (0.0, 0.0, 0.0, 1.0), (0.6, 0.2, 0.8, 1.0)
    cmds = [wire.render_pass([Attachment(t0, clear=clear0), Attachment(t1, clear=clear1)], 32, 32),
            wire.buffer(VERTEX, 0, vb), wire.buffer(FRAGMENT, 0, cb)]
    i0, i1 = Image(32, 32, clear0), Image(32, 32, clear1)
    w = 0
    for i, (kind, r, col) in enumerate(steps):
        if kind == "w":
            cmds += [wire.pipeline(p_w), wire.buffer_offset(FRAGMENT, 0, 256 * w), wire.draw(TRIANGLE, 6 * i, 6)]
            ref.fill_rect(i1, *r, col)
            w += 1
        else:
            cmds += [wire.pipeline(p_r), wire.draw(TRIANGLE, 6 * i, 6)]
            ref.fill_rect(i0, *r, lambda x, y: (i1[x, y][2], i1[x, y][0], 1.0 - i1[x, y][1], 1.0))
    c.commit(cmds, wire.end())
    c.check("color0", t0, FMT, i0)
    c.check("color1", t1, FMT, i1)
    return c


FS_FETCH_BLEND = """
struct O { float4 c0 [[color(0)]]; float4 c1 [[color(1)]]; };
fragment O @FN@(float4 d0 [[color(0)]], constant float4 &add [[buffer(0)]]) {
    O o; o.c0 = float4(1.0 - d0.rgb, d0.a); o.c1 = add; return o; }
"""


def fbfetch_blend_other():
    c = Case("modern_fbfetch_blend_other", "modern", "programmable blending on attachment 0 (invert of "
             "[[color(0)]]) while attachment 1 uses fixed-function One + One blending, overlapping draws", w=32, h=32)
    t0, t1 = c.texture(FMT), c.texture(FMT)
    vs = c.function(C.VS_POS, "vertex")
    pid = c.pipeline(vs, c.function(FS_FETCH_BLEND, "fragment"), [FMT, Color(FMT, True, "One", "One")])
    draws = [((0, 0, 24, 24), (0.2, 0.0, 0.4, 0.0)), ((8, 4, 32, 28), (0.0, 0.2, 0.2, 0.2)),
             ((4, 10, 20, 32), (0.4, 0.2, 0.0, 0.0))]
    vb = rects_buffer(c, [r for r, _ in draws])
    cb = c.buffer(C.colors_block([a for _, a in draws]))
    clear0, clear1 = (0.2, 0.6, 1.0, 1.0), (0.2, 0.2, 0.2, 0.4)
    cmds = [wire.render_pass([Attachment(t0, clear=clear0), Attachment(t1, clear=clear1)], 32, 32),
            wire.pipeline(pid), wire.buffer(VERTEX, 0, vb), wire.buffer(FRAGMENT, 0, cb)]
    i0, i1 = Image(32, 32, u8(clear0)), Image(32, 32, u8(clear1))
    for i, (r, add) in enumerate(draws):
        cmds += [wire.buffer_offset(FRAGMENT, 0, 256 * i), wire.draw(TRIANGLE, 6 * i, 6)]
        ref.fill_rect(i0, *r, lambda x, y: tuple(255 - v for v in i0[x, y][:3]) + (i0[x, y][3],))
        ref.fill_rect(i1, *r, lambda x, y, a=u8(add): tuple(min(v + k, 255) for v, k in zip(i1[x, y], a)))
    c.commit(cmds, wire.end())
    c.check("color0", t0, FMT, i0.map(f8))
    c.check("color1", t1, FMT, i1.map(f8))
    return c


def rog_color_group1():
    """The rmw chain of modern_fbfetch_rmw_chain with [[color(0), raster_order_group(1)]]: Apple orders the
    attachment's reads and writes in pixel partition 1 instead of 0."""
    c = Case("modern_rog_color_group1", "modern", "raster order group 1 on a [[color(0)]] input: six overlapping "
             "rotate/invert/double/add draws (as modern_fbfetch_rmw_chain) ordered in pixel partition 1")
    t = c.texture(FMT)
    vs = c.function(C.VS_POS, "vertex")
    fs = FS_FETCH_OPS.replace("[[color(0)]]", "[[color(0), raster_order_group(1)]]")
    assert fs != FS_FETCH_OPS
    pid = c.pipeline(vs, c.function(fs, "fragment"), [FMT])
    draws = [((0, 0, 40, 40), 3), ((8, 8, 48, 48), 1), ((16, 4, 60, 30), 0), ((4, 20, 30, 60), 2),
             ((24, 24, 64, 64), 1), ((10, 10, 54, 54), 0)]
    vb = rects_buffer(c, [r for r, _ in draws])
    clear = (0.2, 0.4, 0.6, 1.0)
    cmds = [target_pass(t, 64, 64, clear=clear), wire.pipeline(pid), wire.buffer(VERTEX, 0, vb)]
    for i, (_, op) in enumerate(draws):
        cmds += [wire.set_bytes(FRAGMENT, 0, u32(op, 0, 0, 0)), wire.draw(TRIANGLE, 6 * i, 6)]
    c.commit(cmds, wire.end())
    codes = Image(64, 64, u8(clear))
    for r, op in draws:
        ref.fill_rect(codes, *r, lambda x, y, op=op: _op8(op, codes[x, y]))
    c.check("color", t, FMT, codes.map(f8))
    return c


FS_ROG_MIXED = """
struct O { float4 c0 [[color(0)]]; float4 c1 [[color(1)]]; };
fragment O @FN@(float4 d0 [[color(0), raster_order_group(0)]], float4 d1 [[color(1), raster_order_group(2)]]) {
    O o; o.c0 = d0.gbra; o.c1 = float4(1.0 - d1.rgb, d1.a); return o; }
"""


FS_ROG_THREE = """
struct O { float4 c0 [[color(0)]]; float4 c1 [[color(1)]]; float4 c2 [[color(2)]]; };
fragment O @FN@(float4 d0 [[color(0), raster_order_group(0)]], float4 d1 [[color(1), raster_order_group(1)]],
                float4 d2 [[color(2), raster_order_group(2)]]) {
    O o; o.c0 = d0.gbra; o.c1 = float4(1.0 - d1.rgb, d1.a); o.c2 = float4(saturate(d2.rgb + 0.2), d2.a); return o; }
"""


def rog_color_three():
    """Groups 0, 1 and 2 on three attachments: the fragment owns all three pixel pairs, which the native path
    orders on pair 0 (tiles.order_on_pair_zero)."""
    c = Case("modern_rog_color_three", "modern", "three attachments read and written in raster order groups 0, 1 "
             "and 2: rotate attachment 0, invert attachment 1, add 51/255 to attachment 2, eight overlapping draws",
             w=32, h=32)
    t0, t1, t2 = c.texture(FMT), c.texture(FMT), c.texture(FMT)
    vs = c.function(C.VS_POS, "vertex")
    pid = c.pipeline(vs, c.function(FS_ROG_THREE, "fragment"), [FMT, FMT, FMT])
    rects = [(0, 0, 20, 20), (4, 2, 26, 18), (8, 6, 32, 30), (2, 10, 22, 32), (12, 0, 28, 24), (6, 4, 30, 26),
             (0, 14, 18, 28), (10, 8, 24, 32)]
    vb = rects_buffer(c, rects)
    clears = [(0.2, 0.6, 1.0, 1.0), (0.4, 0.0, 0.8, 0.6), (0.0, 0.2, 0.4, 1.0)]
    cmds = [wire.render_pass([Attachment(t, clear=k) for t, k in zip((t0, t1, t2), clears)], 32, 32),
            wire.pipeline(pid), wire.buffer(VERTEX, 0, vb)]
    imgs = [Image(32, 32, u8(k)) for k in clears]
    for i, r in enumerate(rects):
        cmds.append(wire.draw(TRIANGLE, 6 * i, 6))
        for img, op in zip(imgs, (0, 1, 3)):
            ref.fill_rect(img, *r, lambda x, y, img=img, op=op: _op8(op, img[x, y]))
    c.commit(cmds, wire.end())
    for i, (t, img) in enumerate(zip((t0, t1, t2), imgs)):
        c.check(f"color{i}", t, FMT, img.map(f8))
    return c


def rog_color_mixed():
    c = Case("modern_rog_color_mixed", "modern", "two attachments read and written in raster order groups 0 and 2: "
             "rotate attachment 0, invert attachment 1, five overlapping draws", w=32, h=32)
    t0, t1 = c.texture(FMT), c.texture(FMT)
    vs = c.function(C.VS_POS, "vertex")
    pid = c.pipeline(vs, c.function(FS_ROG_MIXED, "fragment"), [FMT, FMT])
    rects = [(0, 0, 20, 20), (4, 2, 26, 18), (8, 6, 32, 30), (2, 10, 22, 32), (12, 0, 28, 24)]
    vb = rects_buffer(c, rects)
    clear0, clear1 = (0.2, 0.6, 1.0, 1.0), (0.4, 0.0, 0.8, 0.6)
    cmds = [wire.render_pass([Attachment(t0, clear=clear0), Attachment(t1, clear=clear1)], 32, 32),
            wire.pipeline(pid), wire.buffer(VERTEX, 0, vb)]
    i0, i1 = Image(32, 32, u8(clear0)), Image(32, 32, u8(clear1))
    for i, r in enumerate(rects):
        cmds.append(wire.draw(TRIANGLE, 6 * i, 6))
        ref.fill_rect(i0, *r, lambda x, y: _op8(0, i0[x, y]))
        ref.fill_rect(i1, *r, lambda x, y: _op8(1, i1[x, y]))
    c.commit(cmds, wire.end())
    c.check("color0", t0, FMT, i0.map(f8))
    c.check("color1", t1, FMT, i1.map(f8))
    return c



# Apple lays the attachments out in index order and Borealis by descending alignment, so BGRA8Unorm before
# RGBA16Unorm sits at different tile offsets in the two layouts. RGBA16Unorm holds every k/255 exactly (k * 257).
ROG_MS_FORMATS = ("BGRA8Unorm", "RGBA16Unorm", "BGRA8Unorm")


def _rog_color_msaa(name, fs, formats, rects, clears, ops, desc):
    """Raster order groups on a 4x pass whose tile layouts differ: the driver moves the fragment's tile accesses
    when it links it for the pass (record TILES). Edges are whole pixels, so every sample of a pixel holds the
    same value and each resolve is exact."""
    n, w, h = 4, 32, 32
    c = Case(name, "modern", desc, w=w, h=h)
    ms = [c.texture(f, w, h, samples=n) for f in formats]
    rts = [c.texture(f, w, h) for f in formats]
    vs = c.function(C.VS_POS, "vertex")
    pid = c.pipeline(vs, c.function(fs, "fragment"), list(formats), samples=n)
    vb = rects_buffer(c, rects)
    cmds = [wire.render_pass([Attachment(t, clear=k, store=wire.RESOLVE, resolve=rt)
                              for t, rt, k in zip(ms, rts, clears)], w, h, samples=n),
            wire.pipeline(pid), wire.buffer(VERTEX, 0, vb)]
    imgs = [Image(w, h, u8(k)) for k in clears]
    for i, r in enumerate(rects):
        cmds.append(wire.draw(TRIANGLE, 6 * i, 6))
        for img, op in zip(imgs, ops):
            ref.fill_rect(img, *r, lambda x, y, img=img, op=op: _op8(op, img[x, y]))
    c.commit(cmds, wire.end())
    for i, (rt, f, img) in enumerate(zip(rts, formats, imgs)):
        c.check(f"color{i}", rt, f, img.map(f8))
    return c


def rog_color_msaa_mrt():
    return _rog_color_msaa(
        "modern_rog_color_msaa_mrt", FS_ROG_MIXED, ROG_MS_FORMATS[:2],
        [(0, 0, 20, 20), (4, 2, 26, 18), (8, 6, 32, 30), (2, 10, 22, 32), (12, 0, 28, 24)],
        [(0.2, 0.6, 1.0, 1.0), (0.4, 0.0, 0.8, 0.6)], (0, 1),
        "4x MSAA, BGRA8Unorm and RGBA16Unorm read and written in raster order groups 0 and 2 (Apple's and "
        "Borealis' tile layouts differ): rotate attachment 0, invert attachment 1, five overlapping draws, "
        "both resolved")


def rog_color_three_msaa():
    return _rog_color_msaa(
        "modern_rog_color_three_msaa", FS_ROG_THREE, ROG_MS_FORMATS,
        [(0, 0, 20, 20), (4, 2, 26, 18), (8, 6, 32, 30), (2, 10, 22, 32), (12, 0, 28, 24), (6, 4, 30, 26),
         (0, 14, 18, 28), (10, 8, 24, 32)],
        [(0.2, 0.6, 1.0, 1.0), (0.4, 0.0, 0.8, 0.6), (0.0, 0.2, 0.4, 1.0)], (0, 1, 3),
        "4x MSAA, BGRA8Unorm, RGBA16Unorm and BGRA8Unorm read and written in raster order groups 0, 1 and 2 "
        "(ordered on pair 0; the tile layouts differ): rotate, invert, add 51/255, eight overlapping draws, all "
        "resolved")

FS_PLAIN_COL = """
fragment float4 @FN@(constant float4 &col [[buffer(0)]]) { return col; }
"""
FS_INV = """
fragment float4 @FN@(float4 d [[color(0)]]) { return float4(1.0 - d.rgb, d.a); }
"""


def fbfetch_pipeline_switch():
    c = Case("modern_fbfetch_pipeline_switch", "modern", "one attachment, alternating pipelines: a plain colour "
             "draw (no tile read) then an invert of [[color(0)]] over it, three times; each fetch must see the "
             "previous pipeline's write", w=32, h=32)
    t = c.texture(FMT)
    vs = c.function(C.VS_POS, "vertex")
    p_w = c.pipeline(vs, c.function(FS_PLAIN_COL, "fragment"), [FMT])
    p_i = c.pipeline(vs, c.function(FS_INV, "fragment"), [FMT])
    steps = [((0, 0, 20, 24), (0.2, 0.4, 1.0, 1.0)), ((4, 4, 28, 20), None), ((8, 8, 32, 32), (1.0, 0.0, 0.6, 1.0)),
             ((0, 12, 24, 32), None), ((12, 0, 24, 16), (0.4, 0.8, 0.0, 1.0)), ((10, 2, 30, 30), None)]
    vb = rects_buffer(c, [r for r, _ in steps])
    cb = c.buffer(C.colors_block([col for _, col in steps if col]))
    clear = (0.6, 0.2, 0.8, 1.0)
    cmds = [target_pass(t, 32, 32, clear=clear), wire.buffer(VERTEX, 0, vb), wire.buffer(FRAGMENT, 0, cb)]
    img = Image(32, 32, clear)
    w = 0
    for i, (r, col) in enumerate(steps):
        if col:
            cmds += [wire.pipeline(p_w), wire.buffer_offset(FRAGMENT, 0, 256 * w), wire.draw(TRIANGLE, 6 * i, 6)]
            ref.fill_rect(img, *r, col)
            w += 1
        else:
            cmds += [wire.pipeline(p_i), wire.draw(TRIANGLE, 6 * i, 6)]
            ref.fill_rect(img, *r, lambda x, y: tuple(1.0 - v for v in img[x, y][:3]) + (img[x, y][3],))
    c.commit(cmds, wire.end())
    c.check("color", t, FMT, img)
    return c


FS_MRT_RMW1 = """
struct O { float4 c0 [[color(0)]]; float4 c1 [[color(1)]]; };
fragment O @FN@(float4 d1 [[color(1)]], constant uint &op [[buffer(0)]]) {
    O o; o.c0 = float4(0.0, 0.0, 0.0, 1.0);
    switch (op) {
    case 0: o.c1 = d1.gbra; break;
    case 1: o.c1 = float4(1.0 - d1.rgb, d1.a); break;
    case 2: o.c1 = float4(saturate(d1.rgb * 2.0), d1.a); break;
    default: o.c1 = float4(saturate(d1.rgb + 0.2), d1.a); break;
    }
    return o;
}
"""


def fbfetch_mrt_rmw1():
    c = Case("modern_fbfetch_mrt_rmw1", "modern", "MRT, one pipeline: six overlapping draws read-modify-write "
             "[[color(1)]] (rotate/invert/double/add) and write attachment 0; ordering of attachment 1 alone")
    t0, t1 = c.texture(FMT), c.texture(FMT)
    vs = c.function(C.VS_POS, "vertex")
    pid = c.pipeline(vs, c.function(FS_MRT_RMW1, "fragment"), [FMT, FMT])
    draws = [((0, 0, 40, 40), 0), ((8, 8, 48, 48), 1), ((16, 4, 60, 30), 2), ((4, 20, 30, 60), 3),
             ((24, 24, 64, 64), 0), ((10, 10, 54, 54), 1)]
    vb = rects_buffer(c, [r for r, _ in draws])
    clear0, clear1 = (0.2, 0.2, 0.2, 1.0), (0.2, 0.4, 0.6, 1.0)
    cmds = [wire.render_pass([Attachment(t0, clear=clear0), Attachment(t1, clear=clear1)], 64, 64),
            wire.pipeline(pid), wire.buffer(VERTEX, 0, vb)]
    i0, i1 = Image(64, 64, u8(clear0)), Image(64, 64, u8(clear1))
    for i, (r, op) in enumerate(draws):
        cmds += [wire.set_bytes(FRAGMENT, 0, u32(op, 0, 0, 0)), wire.draw(TRIANGLE, 6 * i, 6)]
        ref.fill_rect(i0, *r, (0, 0, 0, 255))
        ref.fill_rect(i1, *r, lambda x, y, op=op: _op8(op, i1[x, y]))
    c.commit(cmds, wire.end())
    c.check("color0", t0, FMT, i0.map(f8))
    c.check("color1", t1, FMT, i1.map(f8))
    return c


FS_MRT_CROSS_ONLY = """
struct O { float4 c0 [[color(0)]]; float4 c1 [[color(1)]]; };
fragment O @FN@(float4 d0 [[color(0)]], float4 d1 [[color(1)]], constant uint &op [[buffer(0)]]) {
    O o;
    if (op == 0) { o.c0 = float4(1.0 - d1.rgb, 1.0); o.c1 = d1.gbra; }
    else         { o.c0 = d0.gbra; o.c1 = float4(d0.rgb, d1.a); }
    return o;
}
"""


def fbfetch_mrt_cross_only():
    c = Case("modern_fbfetch_mrt_cross_only", "modern", "MRT, one pipeline, no init pipeline: overlapping draws "
             "alternately write attachment 0 from [[color(1)]] and attachment 1 from [[color(0)]]", w=32, h=32)
    t0, t1 = c.texture(FMT), c.texture(FMT)
    vs = c.function(C.VS_POS, "vertex")
    pid = c.pipeline(vs, c.function(FS_MRT_CROSS_ONLY, "fragment"), [FMT, FMT])
    cross = [((4, 4, 28, 16), 0), ((8, 10, 24, 30), 1), ((0, 20, 16, 32), 0), ((2, 0, 30, 24), 1),
             ((6, 6, 26, 26), 0)]
    vb = rects_buffer(c, [r for r, _ in cross])
    clear0, clear1 = (0.2, 0.6, 1.0, 1.0), (0.4, 0.0, 0.8, 0.6)
    cmds = [wire.render_pass([Attachment(t0, clear=clear0), Attachment(t1, clear=clear1)], 32, 32),
            wire.pipeline(pid), wire.buffer(VERTEX, 0, vb)]
    i0, i1 = Image(32, 32, clear0), Image(32, 32, clear1)
    for i, (r, op) in enumerate(cross):
        cmds += [wire.set_bytes(FRAGMENT, 0, u32(op, 0, 0, 0)), wire.draw(TRIANGLE, 6 * i, 6)]
        for y in range(r[1], r[3]):
            for x in range(r[0], r[2]):
                d0, d1 = i0[x, y], i1[x, y]
                if op == 0:
                    i0[x, y] = (1.0 - d1[0], 1.0 - d1[1], 1.0 - d1[2], 1.0)
                    i1[x, y] = (d1[1], d1[2], d1[0], d1[3])
                else:
                    i0[x, y] = (d0[1], d0[2], d0[0], d0[3])
                    i1[x, y] = (d0[0], d0[1], d0[2], d1[3])
    c.commit(cmds, wire.end())
    c.check("color0", t0, FMT, i0)
    c.check("color1", t1, FMT, i1)
    return c


def stress_rects(n, w, h, size=8):
    """n deterministic rectangles that overlap their neighbours heavily (pixel-ordering stress)."""
    rects = []
    for k in range(n):
        x0, y0 = (k * 7) % (w - size), (k * 11) % (h - size)
        rects.append((x0, y0, min(w, x0 + size + (k * 5) % 13), min(h, y0 + size + (k * 3) % 13)))
    return rects


def fbfetch_mrt_cross_stress():
    c = Case("modern_fbfetch_mrt_cross_stress", "modern", "modern_fbfetch_mrt_cross_only repeated: 48 heavily "
             "overlapping draws alternately write attachment 0 from [[color(1)]] and attachment 1 from [[color(0)]]",
             w=32, h=32)
    t0, t1 = c.texture(FMT), c.texture(FMT)
    vs = c.function(C.VS_POS, "vertex")
    pid = c.pipeline(vs, c.function(FS_MRT_CROSS_ONLY, "fragment"), [FMT, FMT])
    rects = stress_rects(48, 32, 32)
    vb = rects_buffer(c, rects)
    clear0, clear1 = (0.2, 0.6, 1.0, 1.0), (0.4, 0.0, 0.8, 0.6)
    cmds = [wire.render_pass([Attachment(t0, clear=clear0), Attachment(t1, clear=clear1)], 32, 32),
            wire.pipeline(pid), wire.buffer(VERTEX, 0, vb)]
    i0, i1 = Image(32, 32, clear0), Image(32, 32, clear1)
    for i, r in enumerate(rects):
        op = i % 2
        cmds += [wire.set_bytes(FRAGMENT, 0, u32(op, 0, 0, 0)), wire.draw(TRIANGLE, 6 * i, 6)]
        for y in range(r[1], r[3]):
            for x in range(r[0], r[2]):
                d0, d1 = i0[x, y], i1[x, y]
                if op == 0:
                    i0[x, y] = (1.0 - d1[0], 1.0 - d1[1], 1.0 - d1[2], 1.0)
                    i1[x, y] = (d1[1], d1[2], d1[0], d1[3])
                else:
                    i0[x, y] = (d0[1], d0[2], d0[0], d0[3])
                    i1[x, y] = (d0[0], d0[1], d0[2], d1[3])
    c.commit(cmds, wire.end())
    c.check("color0", t0, FMT, i0)
    c.check("color1", t1, FMT, i1)
    return c


# Four attachments own pixel class pairs 0, 1 and 2 (attachment 3 shares
# pair 0): op k writes attachment k from [[color(k + 1)]], so the first
# colour access rotates over every pair.
FS_MRT4_CROSS = """
struct O { float4 c0 [[color(0)]]; float4 c1 [[color(1)]]; float4 c2 [[color(2)]]; float4 c3 [[color(3)]]; };
fragment O @FN@(float4 d0 [[color(0)]], float4 d1 [[color(1)]], float4 d2 [[color(2)]], float4 d3 [[color(3)]],
                constant uint &op [[buffer(0)]]) {
    O o;
    if (op == 0)      { o.c0 = float4(1.0 - d1.rgb, 1.0); o.c1 = d2.gbra; o.c2 = d3.brga; o.c3 = d0; }
    else if (op == 1) { o.c1 = float4(1.0 - d2.rgb, 1.0); o.c2 = d3.gbra; o.c3 = d0.brga; o.c0 = d1; }
    else if (op == 2) { o.c2 = float4(1.0 - d3.rgb, 1.0); o.c3 = d0.gbra; o.c0 = d1.brga; o.c1 = d2; }
    else              { o.c3 = float4(1.0 - d0.rgb, 1.0); o.c0 = d1.gbra; o.c1 = d2.brga; o.c2 = d3; }
    return o;
}
"""


def fbfetch_mrt4_cross_stress():
    c = Case("modern_fbfetch_mrt4_cross_stress", "modern", "four-attachment framebuffer fetch (pixel class pairs "
             "0, 1 and 2): 48 heavily overlapping draws, draw k writes attachment k mod 4 from the next one and "
             "rotates the others", w=32, h=32)
    texs = [c.texture(FMT) for _ in range(4)]
    vs = c.function(C.VS_POS, "vertex")
    pid = c.pipeline(vs, c.function(FS_MRT4_CROSS, "fragment"), [FMT] * 4)
    rects = stress_rects(48, 32, 32)
    vb = rects_buffer(c, rects)
    clears = [(0.2, 0.6, 1.0, 1.0), (0.4, 0.0, 0.8, 0.6), (1.0, 0.2, 0.4, 0.8), (0.0, 0.8, 0.6, 0.4)]
    cmds = [wire.render_pass([Attachment(t, clear=cl) for t, cl in zip(texs, clears)], 32, 32),
            wire.pipeline(pid), wire.buffer(VERTEX, 0, vb)]
    imgs = [Image(32, 32, cl) for cl in clears]
    for i, r in enumerate(rects):
        op = i % 4
        cmds += [wire.set_bytes(FRAGMENT, 0, u32(op, 0, 0, 0)), wire.draw(TRIANGLE, 6 * i, 6)]
        for y in range(r[1], r[3]):
            for x in range(r[0], r[2]):
                d = [img[x, y] for img in imgs]
                a, b, e, f = op, (op + 1) % 4, (op + 2) % 4, (op + 3) % 4
                imgs[a][x, y] = (1.0 - d[b][0], 1.0 - d[b][1], 1.0 - d[b][2], 1.0)
                imgs[b][x, y] = (d[e][1], d[e][2], d[e][0], d[e][3])
                imgs[e][x, y] = (d[f][2], d[f][0], d[f][1], d[f][3])
                imgs[f][x, y] = d[a]
    c.commit(cmds, wire.end())
    for i, (t, img) in enumerate(zip(texs, imgs)):
        c.check(f"color{i}", t, FMT, img)
    return c


# Three attachments, attachment 0 written only: the fragment's first colour
# access reads [[color(1)]] (pair 1), as modern_fbfetch_mrt_cross_only's did.
FS_MRT3_CROSS = """
struct O { float4 c0 [[color(0)]]; float4 c1 [[color(1)]]; float4 c2 [[color(2)]]; };
fragment O @FN@(float4 d1 [[color(1)]], float4 d2 [[color(2)]], constant uint &op [[buffer(0)]]) {
    O o;
    if (op == 0) { o.c0 = float4(1.0 - d1.rgb, 1.0); o.c1 = d2.gbra; o.c2 = d1.brga; }
    else         { o.c0 = d2.brga; o.c1 = float4(1.0 - d2.rgb, d1.a); o.c2 = d1.gbra; }
    return o;
}
"""


def fbfetch_mrt3_cross_stress():
    c = Case("modern_fbfetch_mrt3_cross_stress", "modern", "three attachments (pixel class pairs 0, 1 and 2), "
             "attachments 1 and 2 read and every attachment written: 48 heavily overlapping draws", w=32, h=32)
    texs = [c.texture(FMT) for _ in range(3)]
    vs = c.function(C.VS_POS, "vertex")
    pid = c.pipeline(vs, c.function(FS_MRT3_CROSS, "fragment"), [FMT] * 3)
    rects = stress_rects(48, 32, 32)
    vb = rects_buffer(c, rects)
    clears = [(0.2, 0.6, 1.0, 1.0), (0.4, 0.0, 0.8, 0.6), (1.0, 0.2, 0.4, 0.8)]
    cmds = [wire.render_pass([Attachment(t, clear=cl) for t, cl in zip(texs, clears)], 32, 32),
            wire.pipeline(pid), wire.buffer(VERTEX, 0, vb)]
    imgs = [Image(32, 32, cl) for cl in clears]
    for i, r in enumerate(rects):
        op = i % 2
        cmds += [wire.set_bytes(FRAGMENT, 0, u32(op, 0, 0, 0)), wire.draw(TRIANGLE, 6 * i, 6)]
        for y in range(r[1], r[3]):
            for x in range(r[0], r[2]):
                d1, d2 = imgs[1][x, y], imgs[2][x, y]
                if op == 0:
                    imgs[0][x, y] = (1.0 - d1[0], 1.0 - d1[1], 1.0 - d1[2], 1.0)
                    imgs[1][x, y] = (d2[1], d2[2], d2[0], d2[3])
                    imgs[2][x, y] = (d1[2], d1[0], d1[1], d1[3])
                else:
                    imgs[0][x, y] = (d2[2], d2[0], d2[1], d2[3])
                    imgs[1][x, y] = (1.0 - d2[0], 1.0 - d2[1], 1.0 - d2[2], d1[3])
                    imgs[2][x, y] = (d1[1], d1[2], d1[0], d1[3])
    c.commit(cmds, wire.end())
    for i, (t, img) in enumerate(zip(texs, imgs)):
        c.check(f"color{i}", t, FMT, img)
    return c


# Core Animation's shape once its framebuffer-fetch capability is on: one
# pass, three BGRA8 attachments, pipelines switching every draw, each
# reading the destination of two attachments and blending into them.
# OVER composites a colour through attachment 1's alpha (read-only) onto 0;
# FILTER mixes attachment 0 into 2 and rewrites 0 and 1 (all three pixel
# class pairs); LIGHTER adds into 0 and takes a max into 2. Every result is
# k/255 with a fractional part a multiple of 1/5 before rounding, so the
# reference is exact.
FS_CA_OVER = """
struct U { float4 col; float4 k; };
fragment float4 @FN@(float4 d0 [[color(0)]], float4 d1 [[color(1)]], constant U &u [[buffer(0)]]) {
    float m = d1.a;
    return float4(u.col.rgb * m + d0.rgb * (1.0 - m), 1.0);
}
"""
FS_CA_FILTER = """
struct U { float4 col; float4 k; };
struct O { float4 c0 [[color(0)]]; float4 c1 [[color(1)]]; float4 c2 [[color(2)]]; };
fragment O @FN@(float4 d0 [[color(0)]], float4 d2 [[color(2)]], constant U &u [[buffer(0)]]) {
    O o;
    o.c0 = d0;
    o.c1 = float4(d2.gbr, u.k.a);
    o.c2 = float4(d0.rgb * 0.6 + d2.rgb * 0.4, 1.0);
    return o;
}
"""
FS_CA_LIGHTER = """
struct U { float4 col; float4 k; };
struct O { float4 c0 [[color(0)]]; float4 c2 [[color(2)]]; };
fragment O @FN@(float4 d0 [[color(0)]], float4 d2 [[color(2)]], constant U &u [[buffer(0)]]) {
    O o;
    o.c0 = min(d0 + u.col, 1.0);
    o.c2 = max(d2, d0.bgra);
    return o;
}
"""


def fbfetch_ca_pass():
    from fractions import Fraction
    c = Case("modern_fbfetch_ca_pass", "modern", "Core Animation shape: one pass, three BGRA8 attachments, three "
             "framebuffer-fetch pipelines switching every draw over 36 heavily overlapping draws (composite through a "
             "read-only mask, a backdrop filter writing all three attachments, plus-lighter and max)", w=32, h=32)
    texs = [c.texture(FMT) for _ in range(3)]
    vs = c.function(C.VS_POS, "vertex")
    pids = [c.pipeline(vs, c.function(fs, "fragment"), [FMT] * 3) for fs in (FS_CA_OVER, FS_CA_FILTER, FS_CA_LIGHTER)]
    rects = stress_rects(36, 32, 32)
    vb = rects_buffer(c, rects)
    clears = [(0.2, 0.6, 1.0, 1.0), (0.4, 0.0, 0.8, 0.6), (1.0, 0.2, 0.4, 0.8)]
    cmds = [wire.render_pass([Attachment(t, clear=cl) for t, cl in zip(texs, clears)], 32, 32),
            wire.buffer(VERTEX, 0, vb)]
    img = [[[u8(cl)] * 32 for _ in range(32)] for cl in clears]  # img[att][y][x] = unorm8 codes
    grid = [0, 51, 102, 153, 204, 255]
    q = lambda v: int(round(v))
    for i, r in enumerate(rects):
        op = i % 3
        col = (grid[i % 6], grid[(i * 2 + 1) % 6], grid[(i * 5 + 2) % 6], grid[(i + 3) % 6])
        ka = grid[(i * 3 + 1) % 6]
        data = b"".join(struct.pack("<f", v / 255) for v in col) + struct.pack("<4f", 0.0, 0.0, 0.0, ka / 255)
        cmds += [wire.pipeline(pids[op]), wire.set_bytes(FRAGMENT, 0, data), wire.draw(TRIANGLE, 6 * i, 6)]
        for y in range(r[1], r[3]):
            for x in range(r[0], r[2]):
                d0, d1, d2 = (img[a][y][x] for a in range(3))
                if op == 0:
                    m = d1[3]
                    img[0][y][x] = tuple(q(Fraction(col[ch] * m + d0[ch] * (255 - m), 255)) for ch in range(3)) + (255,)
                elif op == 1:
                    img[1][y][x] = (d2[1], d2[2], d2[0], ka)
                    img[2][y][x] = tuple(q(Fraction(6 * d0[ch] + 4 * d2[ch], 10)) for ch in range(3)) + (255,)
                else:
                    img[0][y][x] = tuple(min(d0[ch] + col[ch], 255) for ch in range(4))
                    img[2][y][x] = tuple(max(d2[ch], (d0[2], d0[1], d0[0], d0[3])[ch]) for ch in range(4))
    c.commit(cmds, wire.end())
    for a, t in enumerate(texs):
        out = Image(32, 32, (0.0, 0.0, 0.0, 0.0))
        for y in range(32):
            for x in range(32):
                out[x, y] = f8(img[a][y][x])
        c.check(f"color{a}", t, FMT, out)
    return c


MODERN_CASES = [fbfetch_readonly_mrt, fbfetch_blend_other, rog_color_group1, rog_color_mixed, rog_color_three,
                rog_color_msaa_mrt, rog_color_three_msaa,
                fbfetch_pipeline_switch, fbfetch_mrt_rmw1, fbfetch_mrt_cross_only, fbfetch_mrt_cross_stress,
                fbfetch_mrt3_cross_stress, fbfetch_mrt4_cross_stress, fbfetch_ca_pass]
