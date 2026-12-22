"""Depth: every compare function per depth format, write enable, load/store across passes, bias + clamp,
depth clip/clamp mode, viewport depth range, depth readback."""
from cases.common import *  # noqa: F401,F403
import formats
from formats import DEPTH
from struct import pack

FMT = "BGRA8Unorm"
GRAY = (0.2, 0.2, 0.2, 1.0)
COMPARES = ["Never", "Less", "Equal", "LessEqual", "Greater", "NotEqual", "GreaterEqual", "Always"]


def _formats(name):
    raw = DEPTH[name]
    return (raw, raw if name == "Depth32Float_Stencil8" else 0)


def _depth_att(tex, clear, load=wire.CLEAR, store=wire.STORE):
    return Attachment(tex, load=load, store=store, clear=(clear, 0, 0, 0))


def _stencil_att(tex, stencil):
    """The stencil attachment of a pipeline that names a stencil format: Metal's validation wants the pass to
    attach one ("For stencil attachment, the renderPipelineState pixelFormat must be ..."), so a combined
    depth/stencil texture is attached as both."""
    return Attachment(tex, clear=(0, 0, 0, 0)) if stencil else None


def compare_case(name, short):
    c = Case(f"depth_compare_{short}", "depth", f"{name}: the 8 compare functions at depths below, at and above "
             "a stored 0.5 (written by a draw)", w=64, h=48)
    d, s = _formats(name)
    t = c.texture(FMT, 64, 48)
    dt = c.texture(name, 64, 48)
    q = Quads(c, [FMT], depth=d, stencil=s)
    always = c.depth_stencil("Always", True)
    states = [c.depth_stencil(f, False) for f in COMPARES]
    base = q.rect(0, 0, 64, 48, GRAY, z=0.5)
    zs = (0.25, 0.5, 0.75)
    cells = {}
    for i in range(8):
        for j, z in enumerate(zs):
            cells[i, j] = q.rect(8 * i + 1, 16 * j + 1, 8 * i + 7, 16 * j + 15, PALETTE[j], z=z)
    cmds = [wire.render_pass([Attachment(t, clear=CLEAR)], 64, 48, depth=_depth_att(dt, 1.0),
                             stencil=_stencil_att(dt, s)), q.bind(),
            wire.dss(always), q.draw(base)]
    img = Image(64, 48, GRAY)
    for i, f in enumerate(COMPARES):
        cmds += [wire.dss(states[i])]
        for j, z in enumerate(zs):
            cmds += q.draw(cells[i, j])
            if ref.compare(f, z, 0.5):
                ref.fill_rect(img, 8 * i + 1, 16 * j + 1, 8 * i + 7, 16 * j + 15, PALETTE[j])
    c.commit(cmds, wire.end())
    c.check("color", t, FMT, img)
    return c


def write_enable():
    c = Case("depth_write_enable", "depth", "depthWriteEnabled false leaves depth; true replaces it (Depth32Float)")
    t, dt = c.texture(FMT), c.texture("Depth32Float")
    q = Quads(c, [FMT], depth=DEPTH["Depth32Float"])
    no_write = c.depth_stencil("Always", False)
    less_write = c.depth_stencil("Less", True)
    a = q.rect(0, 0, 32, 64, PALETTE[0], z=0.3)
    b = q.rect(0, 0, 64, 64, PALETTE[1], z=0.6)
    cc = q.rect(0, 32, 64, 64, PALETTE[2], z=0.7)
    c.commit(wire.render_pass([Attachment(t, clear=CLEAR)], 64, 64, depth=_depth_att(dt, 1.0)), q.bind(),
             wire.dss(no_write), q.draw(a), wire.dss(less_write), q.draw(b), q.draw(cc), wire.end())
    c.check("color", t, FMT, Image(64, 64, PALETTE[1]))
    return c


def load_store():
    c = Case("depth_load_store", "depth", "depth stored by one pass, loaded by the next; clear value honoured")
    t, dt = c.texture(FMT), c.texture("Depth32Float")
    q = Quads(c, [FMT], depth=DEPTH["Depth32Float"])
    always, less = c.depth_stencil("Always", True), c.depth_stencil("Less", False)
    left = q.rect(0, 0, 32, 64, PALETTE[0], z=0.2)
    full = q.rect(0, 0, 64, 64, PALETTE[1], z=0.5)
    full2 = q.rect(0, 0, 64, 64, PALETTE[2], z=0.5)
    c.commit(wire.render_pass([Attachment(t, clear=CLEAR)], 64, 64, depth=_depth_att(dt, 0.75)), q.bind(),
             wire.dss(always), q.draw(left), wire.end(),
             wire.render_pass([Attachment(t, load=wire.LOAD)], 64, 64, depth=_depth_att(dt, 0.0, load=wire.LOAD)),
             q.bind(), wire.dss(less), q.draw(full), wire.end(),
             wire.render_pass([Attachment(t, load=wire.LOAD)], 64, 64, depth=_depth_att(dt, 0.1)),
             q.bind(), wire.dss(less), q.draw(full2), wire.end())
    img = Image(64, 64, PALETTE[1])
    ref.fill_rect(img, 0, 0, 32, 64, PALETTE[0])
    c.check("color", t, FMT, img)
    return c


def bias(name, short, unit):
    c = Case(f"depth_bias_{short}", "depth", f"{name}: constant depth bias, its clamp, slope-scaled bias", w=64, h=48)
    d, s = _formats(name)
    t, dt = c.texture(FMT, 64, 48), c.texture(name, 64, 48)
    q = Quads(c, [FMT], depth=d, stencil=s)
    always, less = c.depth_stencil("Always", True), c.depth_stencil("Less", False)
    base = q.rect(0, 0, 64, 24, GRAY, z=0.5)
    # (bias in units, slope scale, clamp, test depth, passes)
    big = 0.05 / unit
    cells = [(0.0, 0.0, 0.0, 0.5, False), (-4.0, 0.0, 0.0, 0.5, True), (4.0, 0.0, 0.0, 0.5, False),
             (-big, 0.0, -0.0002, 0.5001, True), (-big, 0.0, -0.001, 0.5, True), (-big, 0.0, -0.0001, 0.5005, False),
             (-big, 0.0, 0.0, 0.5005, True), (big, 0.0, 0.001, 0.4985, True)]
    hs = [q.rect(8 * i + 1, 1, 8 * i + 7, 23, PALETTE[i % 6], z=z) for i, (_, _, _, z, _) in enumerate(cells)]
    # slope: the same sloped quad twice; z from 0.4 at x=0 to 0.6 at x=64 (dz/dx = 0.003125 per pixel)
    def sloped(y0, y1, color):
        pts = [(x, y, 0.4 + 0.2 * x / 64) for x, y in ref.rect_tris(0, y0, 64, y1)]
        return q.tris(pts, color)
    s_base, s_minus, s_plus = sloped(24, 48, GRAY), sloped(26, 32, PALETTE[1]), sloped(34, 40, PALETTE[2])
    cmds = [wire.render_pass([Attachment(t, clear=CLEAR)], 64, 48, depth=_depth_att(dt, 1.0)), q.bind(),
            wire.dss(always), q.draw(base), q.draw(s_base), wire.dss(less)]
    img = Image(64, 48, GRAY)
    for i, (b, sl, cl, z, ok) in enumerate(cells):
        cmds += [wire.depth_bias(b, sl, cl), q.draw(hs[i])]
        if ok:
            ref.fill_rect(img, 8 * i + 1, 1, 8 * i + 7, 23, PALETTE[i % 6])
    cmds += [wire.depth_bias(0, -2.0, 0), q.draw(s_minus), wire.depth_bias(0, 2.0, 0), q.draw(s_plus), wire.end()]
    ref.fill_rect(img, 0, 26, 64, 32, PALETTE[1])
    c.commit(cmds)
    c.check("color", t, FMT, img)
    return c


def clip_clamp():
    c = Case("depth_clip_clamp", "depth", "depthClipMode Clip discards z outside [0,1]; Clamp keeps and clamps it")
    t, dt = c.texture(FMT), c.texture("Depth32Float")
    q = Quads(c, [FMT], depth=DEPTH["Depth32Float"])
    le = c.depth_stencil("LessEqual", False)
    ge = c.depth_stencil("GreaterEqual", False)
    cells = [(wire.CLIP, 1.5, le, False), (wire.CLAMP, 1.5, le, True), (wire.CLIP, -0.5, ge, False),
             (wire.CLAMP, -0.5, ge, True)]
    hs = [q.rect(16 * i + 2, 2, 16 * i + 14, 62, PALETTE[i], z=z) for i, (_, z, _, _) in enumerate(cells)]
    cmds = [wire.render_pass([Attachment(t, clear=CLEAR)], 64, 64, depth=_depth_att(dt, 1.0)), q.bind()]
    img = Image(64, 64, CLEAR)
    for i, (mode, z, state, ok) in enumerate(cells):
        # clamped -0.5 -> 0.0, tested GreaterEqual against a cleared 1.0 would fail; use a second clear value
        cmds += [wire.depth_clip(mode), wire.dss(state), q.draw(hs[i])]
        if ok and z > 1:
            ref.fill_rect(img, 16 * i + 2, 2, 16 * i + 14, 62, PALETTE[i])
    c.commit(cmds, wire.end())
    t2, dt2 = c.texture(FMT), c.texture("Depth32Float")
    c.commit(wire.render_pass([Attachment(t2, clear=CLEAR)], 64, 64, depth=_depth_att(dt2, 0.0)), q.bind(),
             [[wire.depth_clip(mode), wire.dss(state), q.draw(hs[i])] for i, (mode, z, state, _) in enumerate(cells) if z < 0],
             wire.end())
    img2 = Image(64, 64, CLEAR)
    for i, (mode, z, state, ok) in enumerate(cells):
        if ok and z < 0:
            ref.fill_rect(img2, 16 * i + 2, 2, 16 * i + 14, 62, PALETTE[i])
    c.check("far", t, FMT, img)
    c.check("near", t2, FMT, img2)
    return c


def viewport_range():
    c = Case("depth_viewport_range", "depth", "viewport znear/zfar map NDC z, including a reversed range")
    t, dt = c.texture(FMT), c.texture("Depth32Float")
    q = Quads(c, [FMT], depth=DEPTH["Depth32Float"])
    less = c.depth_stencil("Less", False)
    # (znear, zfar, ndc z) against a stored 0.6
    cells = [(0.25, 0.75, 0.6), (0.25, 0.75, 0.0), (0.25, 0.75, 1.0), (0.75, 0.25, 0.2), (0.75, 0.25, 0.4),
             (0.0, 1.0, 0.6), (0.5, 0.5, 0.9), (0.7, 1.0, 0.0)]
    hs = [q.rect(8 * i + 1, 2, 8 * i + 7, 62, PALETTE[i % 6], z=z) for i, (_, _, z) in enumerate(cells)]
    cmds = [wire.render_pass([Attachment(t, clear=CLEAR)], 64, 64, depth=_depth_att(dt, 0.6)), q.bind(), wire.dss(less)]
    img = Image(64, 64, CLEAR)
    for i, (n, f, z) in enumerate(cells):
        cmds += [wire.viewport(0, 0, 64, 64, n, f), q.draw(hs[i])]
        if n + z * (f - n) < 0.6:
            ref.fill_rect(img, 8 * i + 1, 2, 8 * i + 7, 62, PALETTE[i % 6])
    c.commit(cmds, wire.end())
    c.check("color", t, FMT, img)
    return c


def readback(name, short):
    c = Case(f"depth_readback_{short}", "depth", f"{name}: depth values written by draws, read with getBytes")
    raw = DEPTH[name]
    t, dt = c.texture(FMT), c.texture(name)
    q = Quads(c, [FMT], depth=raw)
    always = c.depth_stencil("Always", True)
    hs = [q.rect(0, 0, 32, 64, PALETTE[0], z=0.25), q.rect(32, 0, 64, 32, PALETTE[1], z=0.75),
          q.rect(40, 40, 56, 56, PALETTE[2], z=0.0)]
    c.commit(wire.render_pass([Attachment(t, clear=CLEAR)], 64, 64, depth=_depth_att(dt, 1.0)), q.bind(),
             wire.dss(always), [q.draw(h) for h in hs], wire.end())
    vals = [1.0] * 4096
    for (x0, y0, x1, y1, z) in [(0, 0, 32, 64, 0.25), (32, 0, 64, 32, 0.75), (40, 40, 56, 56, 0.0)]:
        for y in range(y0, y1):
            for x in range(x0, x1):
                vals[y * 64 + x] = z
    data = b"".join(formats.depth_value(raw, z) for z in vals)
    if raw == formats.Depth16Unorm:
        spec = wire.spec(wire.UNSIGNED, 2, 2, 64, 1.0)
    else:
        spec = wire.spec(wire.FLOAT, 4, 4, 64, 0.0)
    pixel = 2 if raw == formats.Depth16Unorm else 4
    c.check_raw("depth", dt, pixel, spec, data, [True] * 4096, 64, 64)
    return c


CASES = [lambda: compare_case("Depth16Unorm", "d16"), lambda: compare_case("Depth32Float", "d32f"),
         lambda: compare_case("Depth32Float_Stencil8", "d32fs8"), write_enable, load_store,
         lambda: bias("Depth32Float", "d32f", 2.0 ** -24), lambda: bias("Depth16Unorm", "d16", 1 / 65535),
         clip_clamp, viewport_range, lambda: readback("Depth32Float", "d32f"),
         lambda: readback("Depth16Unorm", "d16")]
