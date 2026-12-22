"""Blending: every blend factor as source and as destination factor (incl. blend colour and dual-source),
every blend operation, separate alpha factors and operations, float (RGBA16Float, exact in half) and unorm8
(BGRA8Unorm, tolerance 1 where a product is not on a 1/255 step) targets, sRGB blending and write masks.

Every case is a grid of 16x16 cells: a non-blending pipeline first writes the destination colour of each
cell, then one row per blending pipeline draws the source over the cell's inner 10x10 pixels."""
from cases.common import *  # noqa: F401,F403
from cases.blend_util import (F16, U8, RED, GREEN, BLUE, ALPHA, ALL, FS_DUAL, Scene, f4, quantize, blend, exact,
                              check_split, uses, BLEND_COLOR_FACTORS, DUAL_FACTORS)
import case as C
from formats import FORMATS

# (source, source 1, destination). Half cells: every product and sum is exact in half.
CELLS_F16 = [((0.75, 0.25, 0.5, 0.5), (0.25, 0.5, 0.75, 0.125), (0.5, 0.75, 0.25, 0.25)),
             ((0.125, 1.0, 0.0, 0.75), (1.0, 0.0, 0.5, 0.875), (1.0, 0.5, 0.375, 0.625)),
             ((0.5, 0.5, 0.875, 0.25), (0.375, 0.625, 0.25, 0.5), (0.0, 0.25, 1.0, 1.0)),
             ((1.0, 0.375, 0.25, 1.0), (0.75, 0.25, 0.0, 0.25), (0.25, 0.125, 0.5, 0.0))]
BC_F16 = (0.25, 0.75, 0.5, 0.375)
# Unorm8 cells: multiples of 0.2 (= 51/255)
CELLS_U8 = [((0.6, 0.2, 0.4, 0.4), (0.2, 0.4, 0.6, 0.8), (0.4, 0.6, 0.2, 0.2)),
            ((0.2, 0.8, 0.0, 0.6), (1.0, 0.0, 0.4, 0.2), (0.8, 0.4, 0.6, 0.4)),
            ((0.4, 0.4, 0.8, 0.2), (0.6, 0.8, 0.2, 0.4), (0.0, 0.2, 1.0, 1.0)),
            ((1.0, 0.6, 0.2, 1.0), (0.4, 0.2, 0.0, 0.6), (0.2, 0.0, 0.4, 0.0))]
BC_U8 = (0.2, 0.6, 0.4, 0.8)
# Float range: values outside [0, 1] stay unclamped on a float target.
CELLS_RANGE = [((1.5, -0.5, 2.0, 0.75), (0, 0, 0, 0), (0.25, 0.5, -1.0, 4.0)),
               ((-2.0, 3.0, 0.5, -1.0), (0, 0, 0, 0), (1.5, -0.25, 8.0, 0.5)),
               ((64.0, 0.125, -0.75, 1.25), (0, 0, 0, 0), (-64.0, 2.5, 0.75, -0.5)),
               ((0.0, -4.0, 1.0, 2.0), (0, 0, 0, 0), (2.0, 4.0, -2.0, 1.0))]

FACTORS = ["Zero", "One", "SourceColor", "OneMinusSourceColor", "SourceAlpha", "OneMinusSourceAlpha",
           "DestinationColor", "OneMinusDestinationColor", "DestinationAlpha", "OneMinusDestinationAlpha",
           "SourceAlphaSaturated", "BlendColor", "OneMinusBlendColor", "BlendAlpha", "OneMinusBlendAlpha",
           "Source1Color", "OneMinusSource1Color", "Source1Alpha", "OneMinusSource1Alpha"]
OPS = ["Add", "Subtract", "ReverseSubtract", "Min", "Max"]


def snake(name):
    out = ""
    for ch in name:
        out += ("_" + ch.lower()) if ch.isupper() and out else ch.lower()
    return out.replace("1", "_1")


def grid(name, about, fmt, roles, cells, bc=None, tol=1):
    """One row of `cells` per role (case.Color). cells: [(s, s1, d) or (s, s1, d, bc)]."""
    fobj = FORMATS[fmt]
    w, h = 16 * len(cells), 16 * len(roles)
    c = Case(name, "blend", about, w=w, h=h)
    t = c.texture(fmt, w, h)
    sc = Scene(c)
    fs = c.function(C.FS_CONST, "fragment")
    dual = any(uses(r, DUAL_FACTORS) for r in roles)
    fsb = c.function(FS_DUAL, "fragment") if dual else fs
    plain = c.pipeline(sc.vs, fs, [Color(fmt)])
    pids = [c.pipeline(sc.vs, fsb, [r]) for r in roles]
    img, ex = Image(w, h, None), Image(w, h, True)
    cmds = [target_pass(t, w, h), sc.bind(plain)]
    for r in range(len(roles)):
        for i, cell in enumerate(cells):
            d = cell[2]
            cmds += sc.draw((16 * i, 16 * r, 16 * i + 16, 16 * r + 16), f4(*d))
            ref.fill_rect(img, 16 * i, 16 * r, 16 * i + 16, 16 * r + 16, quantize(fobj, d))
            ref.fill_rect(ex, 16 * i, 16 * r, 16 * i + 16, 16 * r + 16, exact(fobj, d))
    current = None
    for r, (role, pid) in enumerate(zip(roles, pids)):
        cmds += sc.bind(pid)
        for i, cell in enumerate(cells):
            s, s1, d = cell[:3]
            cbc = cell[3] if len(cell) > 3 else bc
            if uses(role, BLEND_COLOR_FACTORS) and cbc != current:
                cmds.append(wire.blend_color(*cbc))
                current = cbc
            cmds += sc.draw((16 * i + 3, 16 * r + 3, 16 * i + 13, 16 * r + 13), f4(*s) + (f4(*s1) if dual else b""))
            res = blend(role, s, quantize(fobj, d), s1, cbc or (0, 0, 0, 0))
            ok = exact(fobj, res)
            if fobj.kind == "half" and not ok:
                raise ValueError(f"{name}: {res} is not exact in half")
            ref.fill_rect(img, 16 * i + 3, 16 * r + 3, 16 * i + 13, 16 * r + 13, res)
            ref.fill_rect(ex, 16 * i + 3, 16 * r + 3, 16 * i + 13, 16 * r + 13, ok)
    cmds.append(wire.end())
    sc.commit(cmds)
    check_split(c, "color", t, fmt, img, ex, tol)
    return c


def _set(unorm8):
    return (U8, CELLS_U8, BC_U8) if unorm8 else (F16, CELLS_F16, BC_F16)


def factor_case(f, unorm8):
    fmt, cells, bc = _set(unorm8)
    roles = [Color(fmt, True, src=f, dst="One"), Color(fmt, True, src="One", dst=f)]
    extra = ""
    if f in DUAL_FACTORS:
        extra = "; dual-source: source 1 from [[color(0), index(1)]]"
    elif f in BLEND_COLOR_FACTORS:
        extra = "; setBlendColor"
    tol = ("exact" if not unorm8 else "tolerance 1 where a product is not on a 1/255 step")
    return grid(f"blend_factor_{snake(f)}" + ("_unorm8" if unorm8 else ""),
                f"{f} as source factor (dst One) and as destination factor (src One), Add, {fmt}, {tol}{extra}",
                fmt, roles, cells, bc)


def op_case(op, unorm8):
    fmt, cells, bc = _set(unorm8)
    roles = [Color(fmt, True, "One", "One", op)]
    if op not in ("Min", "Max"):
        roles.append(Color(fmt, True, "SourceAlpha", "DestinationColor", op))
    note = "; unorm result clamped to [0, 1]" if unorm8 else ""
    return grid(f"blend_op_{snake(op)}" + ("_unorm8" if unorm8 else ""),
                f"blend operation {op} ({', '.join(r.src + '/' + r.dst for r in roles)}), {fmt}{note}",
                fmt, roles, cells, bc)


def minmax_factors():
    roles = [Color(F16, True, "Zero", "Zero", "Min"), Color(F16, True, "SourceAlpha", "OneMinusSourceColor", "Max"),
             Color(F16, True, "BlendColor", "DestinationAlpha", "Min", "Zero", "One", "Max")]
    return grid("blend_minmax_factors", "Min/Max ignore the blend factors (Metal: min(S, D), max(S, D)), RGBA16Float",
                F16, roles, CELLS_F16, BC_F16)


def separate_factors(unorm8):
    fmt, cells, bc = _set(unorm8)
    roles = [Color(fmt, True, "SourceColor", "Zero", src_a="Zero", dst_a="One"),
             Color(fmt, True, "OneMinusDestinationAlpha", "SourceAlpha", src_a="DestinationAlpha",
                   dst_a="OneMinusSourceColor"),
             Color(fmt, True, "BlendColor", "One", src_a="One",
                   dst_a="BlendAlpha"),
             Color(fmt, True, "Zero", "DestinationColor", src_a="SourceAlphaSaturated", dst_a="Zero")]
    return grid("blend_separate_factors" + ("_unorm8" if unorm8 else ""),
                f"different RGB and alpha blend factors per pipeline, {fmt}", fmt, roles, cells, bc)


def separate_ops(unorm8):
    fmt, cells, bc = _set(unorm8)
    roles = [Color(fmt, True, "One", "One", "Add", op_a="Subtract"),
             Color(fmt, True, "One", "One", "Max", op_a="Add"),
             Color(fmt, True, "SourceAlpha", "One", "ReverseSubtract", src_a="One", dst_a="One", op_a="Min"),
             Color(fmt, True, "One", "DestinationAlpha", "Subtract", src_a="SourceAlpha", dst_a="One",
                   op_a="ReverseSubtract")]
    return grid("blend_separate_ops" + ("_unorm8" if unorm8 else ""),
                f"different RGB and alpha blend operations per pipeline, {fmt}", fmt, roles, cells, bc)


def color_change():
    cells = [cell + (b,) for cell, b in zip(CELLS_F16, [(0.25, 0.75, 0.5, 0.375), (1.0, 0.0, 0.125, 0.5),
                                                        (0.5, 0.5, 0.75, 1.0), (0.0, 0.625, 1.0, 0.0)])]
    roles = [Color(F16, True, "BlendColor", "OneMinusBlendAlpha"), Color(F16, True, "OneMinusBlendColor", "BlendAlpha")]
    return grid("blend_color_change", "setBlendColor changed between draws of one encoder, RGBA16Float",
                F16, roles, cells)


def float_range():
    roles = [Color(F16, True, "One", "One"), Color(F16, True, "SourceColor", "DestinationColor"),
             Color(F16, True, "One", "One", "Subtract"), Color(F16, True, "One", "One", "Max", op_a="Min")]
    return grid("blend_float_range", "source and destination outside [0, 1] on RGBA16Float: no clamping of "
                "inputs or results", F16, roles, CELLS_RANGE)


def disabled():
    roles = [Color(U8, False, "Zero", "One", "ReverseSubtract"),
             Color(U8, False, "DestinationColor", "SourceAlpha", "Max", "Zero", "Zero", "Subtract")]
    return grid("blend_disabled", "blendingEnabled false: factors and operations are ignored, BGRA8Unorm",
                U8, roles, CELLS_U8)


def srgb():
    fmt = "BGRA8Unorm_sRGB"
    roles = [Color(fmt, True, "SourceAlpha", "OneMinusSourceAlpha"), Color(fmt, True, "One", "One"),
             Color(fmt, True, "DestinationColor", "Zero")]
    return grid("blend_srgb", "BGRA8Unorm_sRGB: destination decoded to linear, blended, encoded again; tolerance 1 "
                "(sRGB conversion precision)", fmt, roles, CELLS_U8)


def mask_case(name, fmt, masks, about):
    roles = [Color(fmt, mask=m) for m in masks]
    cells = CELLS_U8 if fmt == U8 else CELLS_F16
    return grid(name, about, fmt, roles, cells)


def mask_names(m):
    return "".join(c for c, b in zip("RGBA", (RED, GREEN, BLUE, ALPHA)) if m & b) or "None"


def masks(name, fmt, ms):
    return lambda: mask_case(name, fmt, ms, f"writeMask {', '.join(mask_names(m) for m in ms)} without blending, "
                             f"{fmt}")


def mask_blend(unorm8):
    fmt, cells, bc = _set(unorm8)
    roles = [Color(fmt, True, "SourceAlpha", "OneMinusSourceAlpha", mask=RED | BLUE),
             Color(fmt, True, "One", "One", mask=ALPHA),
             Color(fmt, True, "DestinationColor", "Zero", mask=GREEN | ALPHA),
             Color(fmt, True, "One", "One", "Max", mask=ALL)]
    return grid("blend_mask_blend" + ("_unorm8" if unorm8 else ""), f"writeMask combined with blending, {fmt}",
                fmt, roles, cells, bc)


CASES = ([(lambda f=f, u=u: factor_case(f, u)) for f in FACTORS for u in (False, True)]
         + [(lambda o=o, u=u: op_case(o, u)) for o in OPS for u in (False, True)]
         + [minmax_factors, lambda: separate_factors(False), lambda: separate_factors(True),
            lambda: separate_ops(False), lambda: separate_ops(True), color_change, float_range, disabled, srgb,
            masks("blend_mask_single", U8, [RED, GREEN, BLUE, ALPHA]),
            masks("blend_mask_pairs", U8, [RED | GREEN, GREEN | BLUE, BLUE | ALPHA, RED | ALPHA]),
            masks("blend_mask_triples", U8, [RED | GREEN | BLUE, RED | GREEN | ALPHA, GREEN | BLUE | ALPHA,
                                             RED | BLUE | ALPHA]),
            masks("blend_mask_none", U8, [0]),
            masks("blend_mask_f16", F16, [RED, GREEN | ALPHA, BLUE, 0]),
            lambda: mask_blend(False), lambda: mask_blend(True)])
