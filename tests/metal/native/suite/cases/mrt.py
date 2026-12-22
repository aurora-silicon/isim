"""Multiple render targets: 1..8 colour attachments with mixed formats in one pass, sparse attachment
indices, integer and float targets together, per-attachment write masks and blending, store DontCare on one
attachment, and 8 RGBA8Unorm / BGRA8Unorm targets.

Every pass stays within 64 bytes per pixel of Apple tile memory, counted conservatively by
blend_util.tile_bytes (each attachment 4-byte aligned, sRGB and packed formats at twice their size).
One fragment function writes every attachment of its pipeline from a uniform block (one 16-byte value per
attachment); each attachment is cleared to its own colour and two rectangles are drawn."""
from cases.common import *  # noqa: F401,F403
from cases.blend_util import (Scene, fs_mrt, value_bytes, format_values, quantize, blend, exact, check_split,
                              tile_bytes, RED, GREEN, BLUE, ALPHA, ALL)
from formats import FORMATS

W = H = 32
RECTS = [(2, 2, 14, 30), (16, 4, 30, 20)]
MIXED8 = ["BGRA8Unorm", "RGBA16Float", "R32Uint", "RG8Unorm", "R16Sint", "R32Float", "RGBA8Uint", "RG16Float"]


def _fmt(f):
    return FORMATS[f] if isinstance(f, str) else f


def mrt_case(name, about, atts, values=None, store=None, check=None):
    """atts: format names (or None for an unused index). values[i] = (clear, draw A, draw B) per attachment;
    by default rotated entries of formats_values so neighbouring attachments differ."""
    budget = tile_bytes(atts)
    if budget > 64:
        raise ValueError(f"{name}: {budget} bytes of tile memory per pixel")
    c = Case(name, "mrt", f"{about} ({budget} B/pixel of tile memory)", w=W, h=H)
    sc = Scene(c)
    fs = c.function(fs_mrt(atts), "fragment")
    present = [i for i, f in enumerate(atts) if f is not None]
    pid = c.pipeline(sc.vs, fs, [Color(f) if f else None for f in atts])
    texs, pass_atts = {}, [None] * len(atts)
    vals = {}
    for i in present:
        fmt = _fmt(atts[i])
        fv = format_values(fmt)
        vals[i] = values[i] if values else (fv[i % 4], fv[(i + 1) % 4], fv[(i + 2) % 4])
        texs[i] = c.texture(atts[i], W, H)
        st = store[i] if store else wire.STORE
        pass_atts[i] = Attachment(texs[i], clear=vals[i][0], store=st)
    cmds = [wire.render_pass(pass_atts, W, H), sc.bind(pid)]
    for k, r in enumerate(RECTS):
        cmds += sc.draw(r, b"".join(value_bytes(_fmt(atts[i]), vals[i][k + 1]) for i in present))
    sc.commit(cmds, wire.end())
    for i in present:
        if check is not None and i not in check:
            continue
        fmt = _fmt(atts[i])
        img = Image(W, H, vals[i][0])
        for k, r in enumerate(RECTS):
            ref.fill_rect(img, *r, vals[i][k + 1])
        c.check(f"color{i}", texs[i], fmt, img, tol=1 if fmt.kind == "srgb" else 0)
    return c


def count_case(n):
    atts = MIXED8[:n]
    return mrt_case(f"mrt_count_{n}", f"{n} colour attachment(s), mixed formats: {', '.join(atts)}", atts)


def eight(fmt):
    atts = [fmt] * 8
    # distinct values per attachment: unorm8 steps of 0.2
    pal = PALETTE
    values = [(pal[(i + 10) % 12], pal[i], pal[(i + 6) % 12]) for i in range(8)]
    return mrt_case(f"mrt_eight_{fmt.lower()}", f"8 {fmt} colour attachments", atts, values)


def sparse_0_3():
    return mrt_case("mrt_sparse_0_3", "colour attachments 0 and 3 only (1 and 2 unused)",
                    ["BGRA8Unorm", None, None, "RGBA16Float"])


def sparse_2_6():
    return mrt_case("mrt_sparse_2_6", "colour attachments 2 and 6 only, no attachment 0",
                    [None, None, "BGRA8Unorm", None, None, None, "R16Float"])


def mixed_int_float():
    return mrt_case("mrt_int_float", "uint, sint, float and unorm attachments in one pass",
                    ["RGBA32Uint", "RGBA16Float", "RGBA16Sint", "R32Float", "RG8Sint", "BGRA8Unorm"])


def wide():
    return mrt_case("mrt_wide", "three 8- and 16-byte attachments", ["RGBA32Float", "RGBA32Uint", "RGBA16Float"])


def store_dontcare():
    atts = ["BGRA8Unorm", "RGBA16Float", "R32Uint"]
    return mrt_case("mrt_store_dontcare", "attachment 1 stores with DontCare (not checked); 0 and 2 store", atts,
                    store=[wire.STORE, wire.STORE_DONT_CARE, wire.STORE], check={0, 2})


def blend_masks():
    """Per-attachment blend state and write mask; destination = each attachment's clear colour."""
    atts = [Color("BGRA8Unorm", True, "SourceAlpha", "OneMinusSourceAlpha"),
            Color("RGBA16Float", True, "One", "One", "Add", "Zero", "One", "Max"),
            Color("RGBA16Float", True, "DestinationColor", "Zero", "Add", mask=RED | GREEN | ALPHA),
            Color("BGRA8Unorm", mask=GREEN | BLUE),
            Color("R32Uint", mask=RED),
            Color("BGRA8Unorm", True, "One", "One", "ReverseSubtract", mask=RED | BLUE | ALPHA),
            Color("R32Float", mask=GREEN)]  # no stored channel enabled: R32Float keeps its clear value
    fmts = [a.fmt for a in atts]
    budget = tile_bytes(fmts)
    if budget > 64:
        raise ValueError(f"mrt_blend_masks: {budget} bytes")
    c = Case("mrt_blend_masks", "mrt", "different blending and write mask per attachment in one pass "
             f"(unorm8 tolerance 1 where a product is not on a 1/255 step; {budget} B/pixel of tile memory)", w=W, h=H)
    sc = Scene(c)
    fs = c.function(fs_mrt(fmts), "fragment")
    pid = c.pipeline(sc.vs, fs, atts)
    clears = {"BGRA8Unorm": [(0.4, 0.6, 0.2, 0.8), (0.2, 0.4, 0.6, 0.4), (0.6, 0.8, 0.4, 0.2)],
              "RGBA16Float": [(0.5, 0.25, 0.75, 0.5), (0.25, 0.5, 1.0, 0.75)]}
    draws = {"BGRA8Unorm": [(0.8, 0.2, 0.4, 0.6), (0.2, 1.0, 0.6, 0.2)],
             "RGBA16Float": [(0.75, 0.125, 0.5, 0.25), (1.5, 0.5, 0.25, 1.0)]}
    used = {}
    vals = []
    for a in atts:
        n = a.fmt.name
        if n in clears:
            k = used.get(n, 0)
            used[n] = k + 1
            vals.append((clears[n][k], *draws[n]))
        else:
            fv = format_values(a.fmt)
            vals.append((fv[0], fv[1], fv[2]))
    texs = [c.texture(a.fmt.name, W, H) for a in atts]
    cmds = [wire.render_pass([Attachment(t, clear=v[0]) for t, v in zip(texs, vals)], W, H), sc.bind(pid)]
    for k, r in enumerate(RECTS):
        cmds += sc.draw(r, b"".join(value_bytes(a.fmt, v[k + 1]) for a, v in zip(atts, vals)))
    sc.commit(cmds, wire.end())
    for i, (a, v, t) in enumerate(zip(atts, vals, texs)):
        if a.fmt.kind in ("uint", "sint") or a.fmt.name == "R32Float":
            # not blended: masked channels keep the clear value
            img = Image(W, H, v[0])
            for k, r in enumerate(RECTS):
                ref.fill_rect(img, *r, tuple(v[k + 1][ch] if a.mask & (RED, GREEN, BLUE, ALPHA)[ch] else v[0][ch]
                                             for ch in range(4)))
            c.check(f"color{i}", t, a.fmt, img)
            continue
        d = quantize(a.fmt, v[0])
        img, ex = Image(W, H, d), Image(W, H, exact(a.fmt, d))
        for k, r in enumerate(RECTS):
            res = blend(a, v[k + 1], d)
            if a.fmt.kind == "half" and not exact(a.fmt, res):
                raise ValueError(f"mrt_blend_masks: {res} not exact in half")
            ref.fill_rect(img, *r, res)
            ref.fill_rect(ex, *r, exact(a.fmt, res))
        check_split(c, f"color{i}", t, a.fmt, img, ex)
    return c


def overlap_case(name, about, atts):
    """Store-only MRT ordering (deferred G-buffer writes): 48 heavily overlapping draws, each writing every
    attachment; draw k writes value (i + k) mod 4 of attachment i, so neighbouring draws always differ.
    atts may leave indices unused (None)."""
    present = [i for i, f in enumerate(atts) if f is not None]
    budget = tile_bytes(atts)
    c = Case(name, "mrt", f"{about}, 48 overlapping store-only draws in "
             f"primitive order ({budget} B/pixel of tile memory)", w=W, h=H)
    sc = Scene(c)
    fs = c.function(fs_mrt(atts), "fragment")
    pid = c.pipeline(sc.vs, fs, [Color(f) if f else None for f in atts])
    fvs = {i: format_values(_fmt(atts[i])) for i in present}
    texs = {i: c.texture(atts[i], W, H) for i in present}
    pass_atts = [None] * len(atts)
    for i in present:
        pass_atts[i] = Attachment(texs[i], clear=fvs[i][i % 4])
    cmds = [wire.render_pass(pass_atts, W, H), sc.bind(pid)]
    imgs = {i: Image(W, H, fvs[i][i % 4]) for i in present}
    for k in range(48):
        x0, y0 = (k * 7) % (W - 8), (k * 11) % (H - 8)
        r = (x0, y0, min(W, x0 + 8 + (k * 5) % 13), min(H, y0 + 8 + (k * 3) % 13))
        vals = {i: fvs[i][(i + k + 1) % 4] for i in present}
        cmds += sc.draw(r, b"".join(value_bytes(_fmt(atts[i]), vals[i]) for i in present))
        for i in present:
            ref.fill_rect(imgs[i], *r, vals[i])
    sc.commit(cmds, wire.end())
    for i in present:
        f = _fmt(atts[i])
        c.check(f"color{i}", texs[i], f, imgs[i], tol=1 if f.kind == "srgb" else 0)
    return c


def overlap_stress(n):
    return overlap_case(f"mrt_overlap_stress_{n}", f"{n} mixed-format attachments", MIXED8[:n])


def overlap_sparse_2_6():
    # Apple releases pair 0 (attachment 6) early and holds pair 2 (attachment 2) to the end.
    return overlap_case("mrt_overlap_stress_sparse_2_6", "colour attachments 2 and 6 only",
                        [None, None, "BGRA8Unorm", None, None, None, "R16Float"])


CASES = ([(lambda n=n: count_case(n)) for n in range(1, 9)]
         + [lambda: overlap_stress(4), lambda: overlap_stress(8), overlap_sparse_2_6]
         + [lambda: eight("RGBA8Unorm"), lambda: eight("BGRA8Unorm"), sparse_0_3, sparse_2_6, mixed_int_float,
            wide, store_dontcare, blend_masks])
