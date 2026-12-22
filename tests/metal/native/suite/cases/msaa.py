"""MSAA: resolve of fully and partially covered pixels at 2 and 4 samples (and a 1-sample baseline), triangle edges,
[[sample_mask]], [[sample_id]] per-sample shading, discard_fragment, alpha-to-coverage, multisample depth, a
load/store across passes and resolve into a mip level / array slice.

Coverage is evaluated at Metal's default sample positions (ref.SAMPLES) with a per-sample host model (`MS`).
Rectangle edges sit on odd sixteenths of a pixel, never on a sample position (those are even sixteenths), so
partial coverage is exact; vertex positions on a 1/16 grid survive the clip-space round trip and sub-pixel
snapping exactly. Shared triangle diagonals are assumed watertight (as raster_baseline does).

A resolved pixel whose samples all hold the same value must match exactly. A pixel whose samples differ is the
average of the stored unorm8 sample values; Metal does not specify the rounding of that average, so those
pixels are a separate check with a tolerance of 1 LSB.
"""
from cases.common import *  # noqa: F401,F403
import case as C
from formats import DEPTH
from fractions import Fraction as Fr
import math

FMT = "BGRA8Unorm"
X = Fr(1, 16)

FS_MASK = """
struct U { float4 c; uint mask; };
struct O { float4 c [[color(0)]]; uint mask [[sample_mask]]; };
fragment O @FN@(constant U &u [[buffer(0)]]) { O o; o.c = u.c; o.mask = u.mask; return o; }
"""
FS_SAMPLE_ID = """
fragment float4 @FN@(uint s [[sample_id]], constant float4 *t [[buffer(0)]]) { return t[s]; }
"""
FS_DISCARD_CHECKER = """
struct V { float4 pos [[position]]; };
fragment float4 @FN@(V in [[stage_in]], constant float4 &c [[buffer(0)]]) {
    uint2 p = uint2(in.pos.xy) / 4u;
    if (((p.x + p.y) & 1u) != 0u) discard_fragment();
    return c; }
"""
FS_DISCARD_ODD = """
fragment float4 @FN@(uint s [[sample_id]], constant float4 &c [[buffer(0)]]) {
    if ((s & 1u) != 0u) discard_fragment();
    return c; }
"""


def col(c):
    return f32(*c)


class Geo:
    """Window-space triangles at vertex buffer 0 and one 256-byte uniform block per draw at fragment buffer 0."""

    def __init__(self, c):
        self.c, self.verts, self.blocks, self.vb = c, [], [], None

    def add(self, points, block, z=0.0):
        if self.vb is not None:
            raise ValueError("geometry added after upload")
        start = len(self.verts)
        self.verts += [(p[0], p[1], p[2] if len(p) > 2 else z) for p in points]
        if block not in self.blocks:
            self.blocks.append(block)
        return (start, len(points), self.blocks.index(block))

    def bind(self, pid):
        if self.vb is None:
            self.vb = self.c.buffer(clip_positions([(float(x), float(y), z) for x, y, z in self.verts], self.c.w, self.c.h))
            self.ub = self.c.buffer(b"".join(b.ljust(256, b"\0") for b in self.blocks))
        return [wire.pipeline(pid), wire.buffer(VERTEX, 0, self.vb), wire.buffer(FRAGMENT, 0, self.ub)]

    def draw(self, h):
        start, count, b = h
        return [wire.buffer_offset(FRAGMENT, 0, 256 * b), wire.draw(TRIANGLE, start, count)]


def _q(v):
    return tuple(int(math.floor(min(max(float(c), 0.0), 1.0) * 255 + 0.5)) for c in v)


class MS:
    """Per-sample colour and depth of an n-sample target; pixels with a sample exactly on a triangle edge are
    marked ambiguous and ignored."""

    def __init__(self, n, w, h, clear=CLEAR, zclear=1.0):
        self.n, self.w, self.h = n, w, h
        self.s = [[tuple(clear)] * n for _ in range(w * h)]
        self.z = [[zclear] * n for _ in range(w * h)]
        self.amb = [False] * (w * h)

    def copy(self):
        o = MS(self.n, self.w, self.h)
        o.s = [list(p) for p in self.s]
        o.z = [list(p) for p in self.z]
        o.amb = list(self.amb)
        return o

    def cover(self, geom, x, y):
        pos = [(x + sx, y + sy) for sx, sy in ref.SAMPLES[self.n]]
        if geom[0] == "rect":
            x0, y0, x1, y1 = geom[1:]
            out = []
            for px, py in pos:
                if px in (x0, x1) or py in (y0, y1):
                    raise ValueError(f"sample ({px}, {py}) on the edge of rectangle {geom}")
                out.append(x0 < px < x1 and y0 < py < y1)
            return out
        out = []
        for p in pos:
            hit = False
            for tri in geom[1]:
                c = ref.inside(tri, p)
                if c is None:
                    return None
                hit = hit or bool(c)
            out.append(hit)
        return out

    def draw(self, geom, color, mask=0xffffffff, depth=None, z=0.0, discard=None):
        """color: value or f(sample); depth: (compare, write) or None; discard: f(x, y, sample) -> bool."""
        if geom[0] == "rect":
            xs, ys = (geom[1], geom[3]), (geom[2], geom[4])
        else:
            xs = [p[0] for t in geom[1] for p in t]
            ys = [p[1] for t in geom[1] for p in t]
        for y in range(max(0, math.floor(min(ys))), min(self.h, math.ceil(max(ys)) + 1)):
            for x in range(max(0, math.floor(min(xs))), min(self.w, math.ceil(max(xs)) + 1)):
                i = y * self.w + x
                cov = self.cover(geom, x, y)
                if cov is None:
                    self.amb[i] = True
                    continue
                for s in range(self.n):
                    if not cov[s] or not (mask >> s) & 1 or (discard and discard(x, y, s)):
                        continue
                    if depth:
                        if not ref.compare(depth[0], z, self.z[i][s]):
                            continue
                        if depth[1]:
                            self.z[i][s] = z
                    self.s[i][s] = color(s) if callable(color) else color

    def expect(self):
        """(pixels whose samples agree, exact; pixels whose samples differ, their average)"""
        uni, edge = Image(self.w, self.h, None), Image(self.w, self.h, None)
        for i, samples in enumerate(self.s):
            if self.amb[i]:
                continue
            qs = [_q(v) for v in samples]
            if all(q == qs[0] for q in qs):
                uni.px[i] = samples[0]
            else:
                edge.px[i] = tuple(sum(q[k] for q in qs) / (255.0 * self.n) for k in range(4))
        return uni, edge


def check_resolve(c, label, tex, model, partial=True, **kw):
    uni, edge = model.expect()
    c.check(label, tex, FMT, uni, **kw)
    has_edge = any(p is not None for p in edge.px)
    if partial and not has_edge:
        raise ValueError(f"{c.name}/{label}: no partially covered pixel")
    if has_edge:
        c.check(label + "_partial", tex, FMT, edge, tol=1, **kw)


def ms_pass(c, ms, rt, n, load=wire.CLEAR, store=None, depth=None, resolve_level=0, resolve_slice=0):
    if n == 1:
        a = Attachment(rt, load=load, clear=CLEAR, store=wire.STORE)
    else:
        a = Attachment(ms, load=load, clear=CLEAR, store=store or wire.RESOLVE, resolve=rt,
                       resolve_level=resolve_level, resolve_slice=resolve_slice)
    return wire.render_pass([a], c.w, c.h, depth=depth, samples=n)


def setup(c, n, fs=C.FS_CONST, **kw):
    rt = c.texture(FMT)
    ms = c.texture(FMT, samples=n) if n > 1 else rt
    vs = c.function(C.VS_POS, "vertex")
    pid = c.pipeline(vs, c.function(fs, "fragment"), [FMT], samples=n, **kw)
    return rt, ms, vs, pid


def resolve_case(n):
    name = "msaa_baseline_1x" if n == 1 else f"msaa_resolve_{n}x"
    c = Case(name, "msaa", f"{n} sample(s): rectangles with edges at odd sixteenths of a pixel; "
             + ("pixel-centre coverage, exact" if n == 1 else
                "MultisampleResolve; fully covered pixels exact, partially covered k/N within 1 LSB"))
    rt, ms, _, pid = setup(c, n)
    g, m = Geo(c), MS(n, 64, 64)
    rects = [((4 + 3 * X, 4 + 7 * X, 28 + 11 * X, 30 + 13 * X), PALETTE[0]),
             ((20 + 9 * X, 20 + 5 * X, 50 + X, 44 + 15 * X), PALETTE[7]),
             ((36 + 13 * X, 2 + X, 62 + 5 * X, 18 + 9 * X), PALETTE[9]),
             ((6, 40, 30 + 7 * X, 60), PALETTE[4]),
             ((40, 50, 60, 62), PALETTE[2])]
    hs = []
    for r, color in rects:
        hs.append(g.add(ref.rect_tris(*r), col(color)))
        m.draw(("rect",) + r, color)
    c.commit(ms_pass(c, ms, rt, n), g.bind(pid), [g.draw(h) for h in hs], wire.end())
    check_resolve(c, "resolve", rt, m, partial=n > 1)
    return c


def triangles_case(n):
    c = Case(f"msaa_triangles_{n}x", "msaa", f"{n} samples: arbitrary triangles on a 1/16 grid; pixels with a sample "
             "exactly on an edge ignored, partial coverage within 1 LSB")
    rt, ms, _, pid = setup(c, n)
    g, m = Geo(c), MS(n, 64, 64)
    tris = [((3 + 5 * X, 2 + 3 * X), (40 + 11 * X, 9 + X), (12 + 7 * X, 50 + 13 * X)),
            ((60 + 3 * X, 3 + 9 * X), (63 + X, 60 + 5 * X), (30 + 15 * X, 40 + 7 * X)),
            ((10 + X, 62 + 11 * X), (50 + 9 * X, 45 + 3 * X), (55 + 13 * X, 63 + 7 * X))]
    hs = []
    for k, t in enumerate(tris):
        hs.append(g.add(t, col(PALETTE[k + 2])))
        m.draw(("tris", [t]), PALETTE[k + 2])
    c.commit(ms_pass(c, ms, rt, n), g.bind(pid), [g.draw(h) for h in hs], wire.end())
    check_resolve(c, "resolve", rt, m)
    return c


def sample_mask_case(n):
    masks = [0b0001, 0b0101, 0b1110, 0b1111, 0b0000, 0xFFFFFFF0] if n == 4 else \
            [0b01, 0b10, 0b11, 0b00, 0b100, 0xFFFFFFFF]
    c = Case(f"msaa_sample_mask_{n}x", "msaa", f"{n} samples: [[sample_mask]] output ANDed with coverage, masks "
             + ", ".join(f"{m:#x}" for m in masks) + "; top row fully covered, bottom row partially covered")
    rt, ms, _, pid = setup(c, n, FS_MASK)
    g, m = Geo(c), MS(n, 64, 64)
    hs = []
    color = PALETTE[7]
    for i, mask in enumerate(masks):
        for r in [(2 + 10 * i, 4, 10 + 10 * i, 30), (2 + 10 * i + 7 * X, 34 + 3 * X, 10 + 10 * i + 9 * X, 60 + 11 * X)]:
            hs.append(g.add(ref.rect_tris(*r), col(color) + u32(mask)))
            m.draw(("rect",) + r, color, mask=mask)
    c.commit(ms_pass(c, ms, rt, n), g.bind(pid), [g.draw(h) for h in hs], wire.end())
    check_resolve(c, "resolve", rt, m)
    return c


def sample_id_case(n):
    table = [(0.8, 0.0, 0.2, 1.0), (0.0, 0.8, 0.4, 1.0), (0.8, 0.8, 0.0, 1.0), (0.2, 0.4, 1.0, 1.0)][:n]
    c = Case(f"msaa_sample_id_{n}x", "msaa", f"{n} samples: [[sample_id]] per-sample shading, one colour per "
             "sample; partially covered rectangles tie each sample id to its default position")
    rt, ms, _, pid = setup(c, n, FS_SAMPLE_ID)
    g, m = Geo(c), MS(n, 64, 64)
    block = b"".join(col(t) for t in table)
    rects = [(4, 4, 30, 30), (34 + 3 * X, 4, 62, 14 + 5 * X), (34 + 7 * X, 18 + 9 * X, 62, 30),
             (34 + 11 * X, 34 + 13 * X, 62 + 7 * X, 46 + X), (4, 34, 30 + 11 * X, 60 + 3 * X),
             (34 + 13 * X, 50 + 7 * X, 62, 62 + 3 * X)]
    hs = []
    for r in rects:
        hs.append(g.add(ref.rect_tris(*r), block))
        m.draw(("rect",) + r, lambda s: table[s])
    c.commit(ms_pass(c, ms, rt, n), g.bind(pid), [g.draw(h) for h in hs], wire.end())
    check_resolve(c, "resolve", rt, m)
    return c


def discard_case(n):
    c = Case(f"msaa_discard_{n}x", "msaa", f"{n} samples: discard_fragment() in a 4x4-pixel checker (pixel rate, "
             "top) and on odd [[sample_id]] (sample rate, bottom)")
    rt, ms, vs, pid = setup(c, n, FS_DISCARD_CHECKER)
    pid2 = c.pipeline(vs, c.function(FS_DISCARD_ODD, "fragment"), [FMT], samples=n)
    g, m = Geo(c), MS(n, 64, 64)
    top, bottom = (4, 4, 60, 30), (4, 34, 60, 60)
    h1 = g.add(ref.rect_tris(*top), col(PALETTE[7]))
    h2 = g.add(ref.rect_tris(*bottom), col(PALETTE[9]))
    m.draw(("rect",) + top, PALETTE[7], discard=lambda x, y, s: (x // 4 + y // 4) & 1)
    m.draw(("rect",) + bottom, PALETTE[9], discard=lambda x, y, s: s & 1)
    c.commit(ms_pass(c, ms, rt, n), g.bind(pid), g.draw(h1), g.bind(pid2), g.draw(h2), wire.end())
    check_resolve(c, "resolve", rt, m)
    return c


def a2c_case(n):
    half = n >= 4
    c = Case(f"msaa_a2c_{n}x", "msaa", f"{n} samples, alphaToCoverage: alpha 1 covers every sample and alpha 0 none "
             "(exact)" + ("; alpha 0.5 covers an implementation-defined (possibly dithered) subset, checked only as "
                          "1..3 of 4 samples per pixel (tolerance 52 around 2 of 4)" if half else ""))
    rt, ms, _, pid = setup(c, n, a2c=True)
    g = Geo(c)
    rgb = (0.8, 0.8, 0.8)
    cells = [((4, 4, 20, 60), 1.0), ((24, 4, 40, 60), 0.0)] + ([((44, 4, 60, 60), 0.5)] if half else [])
    hs = [g.add(ref.rect_tris(*r), col(rgb + (a,))) for r, a in cells]
    c.commit(ms_pass(c, ms, rt, n), g.bind(pid), [g.draw(h) for h in hs], wire.end())
    exact = Image(64, 64, CLEAR)
    ref.fill_rect(exact, 4, 4, 20, 60, rgb + (1.0,))
    if half:
        ref.fill_rect(exact, 44, 4, 60, 60, None)
    c.check("resolve", rt, FMT, exact)
    if half:
        # 2 of 4 samples at (0.8, 0.8, 0.8, 0.5), 2 at the clear colour; 1 or 3 of 4 stay within 52 steps
        mid = Image(64, 64, None)
        q = _q(rgb + (0.5,))
        cl = _q(CLEAR)
        ref.fill_rect(mid, 44, 4, 60, 60, tuple((2 * a + 2 * b) / (4 * 255.0) for a, b in zip(q, cl)))
        c.check("resolve_half", rt, FMT, mid, tol=52)
    return c


def depth_case(n):
    c = Case(f"msaa_depth_{n}x", "msaa", f"{n} samples with a {n}-sample Depth32Float attachment: the depth test "
             "runs per sample, so rectangles meeting inside a pixel resolve to a mix")
    rt, ms, _, pid = setup(c, n, depth=DEPTH["Depth32Float"])
    dt = c.texture("Depth32Float", samples=n)
    less = c.depth_stencil("Less", True)
    g, m = Geo(c), MS(n, 64, 64)
    rects = [((4, 4, 20 + 7 * X, 60), PALETTE[0], 0.3), ((12 + 5 * X, 10, 52, 54 + 9 * X), PALETTE[4], 0.6),
             ((16 + 13 * X, 30 + 3 * X, 60, 62), PALETTE[7], 0.45)]
    hs = []
    for r, color, z in rects:
        hs.append(g.add(ref.rect_tris(*r), col(color), z))
        m.draw(("rect",) + r, color, depth=("Less", True), z=z)
    da = Attachment(dt, clear=(1.0, 0, 0, 0), store=wire.STORE_DONT_CARE)
    c.commit(ms_pass(c, ms, rt, n, depth=da), g.bind(pid), wire.dss(less), [g.draw(h) for h in hs], wire.end())
    check_resolve(c, "resolve", rt, m)
    return c


def depth_stencil_rt_case(n):
    """A render-only combined Depth32Float_Stencil8 target (RenderTarget usage only, so mtlvk allocates a transfer +
    depth/stencil attachment image) stored by one pass and loaded by the next: the second pass draws only where the
    loaded depth is farther and the loaded stencil still holds the clear value, so either plane coming back wrong
    changes the resolved pixels."""
    ref_stencil = 0x5A
    c = Case(f"msaa_depth_stencil_rt_{n}x", "msaa", f"{n} samples, render-only Depth32Float_Stencil8 (RenderTarget "
             "usage only): pass 1 depth-tests three rectangles and stores depth and stencil (cleared to 0x5A); pass 2 "
             "loads both and draws a z=0.5 rectangle with depth Less (no write) and stencil Equal 0x5A")
    ds = DEPTH["Depth32Float_Stencil8"]
    rt, ms, vs, pid = setup(c, n, depth=ds, stencil=ds)
    rt2 = c.texture(FMT)
    ms2 = c.texture(FMT, samples=n)
    dt = c.texture("Depth32Float_Stencil8", samples=n, usage=wire.RENDER_TARGET)
    write = c.depth_stencil("Less", True)
    test = c.depth_stencil("Less", False, front=Stencil("Equal"))
    g, m = Geo(c), MS(n, 64, 64)
    rects = [((4, 4, 20 + 7 * X, 60), PALETTE[0], 0.3), ((12 + 5 * X, 10, 52, 54 + 9 * X), PALETTE[4], 0.6),
             ((16 + 13 * X, 30 + 3 * X, 60, 62), PALETTE[7], 0.45)]
    hs = []
    for r, color, z in rects:
        hs.append(g.add(ref.rect_tris(*r), col(color), z))
        m.draw(("rect",) + r, color, depth=("Less", True), z=z)
    second = MS(n, 64, 64)
    second.z = [list(p) for p in m.z]
    second.amb = list(m.amb)
    full = (2, 2, 62, 62)
    hf = g.add(ref.rect_tris(*full), col(PALETTE[9]), 0.5)
    second.draw(("rect",) + full, PALETTE[9], depth=("Less", False), z=0.5)

    def rp(color_ms, color_rt, ds_load):
        a = Attachment(color_ms, clear=CLEAR, store=wire.RESOLVE, resolve=color_rt)
        d = Attachment(dt, load=ds_load, clear=(1.0, 0, 0, 0), store=wire.STORE)
        s = Attachment(dt, load=ds_load, clear=(0, ref_stencil, 0, 0), store=wire.STORE)
        return wire.render_pass([a], c.w, c.h, depth=d, stencil=s, samples=n)

    c.commit(rp(ms, rt, wire.CLEAR), g.bind(pid), wire.dss(write), [g.draw(h) for h in hs], wire.end(),
             rp(ms2, rt2, wire.LOAD), g.bind(pid), wire.dss(test), wire.stencil_ref(ref_stencil), g.draw(hf),
             wire.end())
    check_resolve(c, "first", rt, m)
    check_resolve(c, "second", rt2, second)
    return c


def load_store_case(n):
    c = Case(f"msaa_load_store_{n}x", "msaa", f"{n} samples: StoreAndMultisampleResolve, then a second pass loads "
             "the samples, draws and resolves again")
    rt = c.texture(FMT)
    rt2 = c.texture(FMT)
    ms = c.texture(FMT, samples=n)
    vs = c.function(C.VS_POS, "vertex")
    pid = c.pipeline(vs, c.function(C.FS_CONST, "fragment"), [FMT], samples=n)
    g, m = Geo(c), MS(n, 64, 64)
    p = (6 + 3 * X, 6 + 11 * X, 40 + 7 * X, 40 + 5 * X)
    q = (24 + 9 * X, 24 + 13 * X, 58 + X, 58 + 15 * X)
    hp = g.add(ref.rect_tris(*p), col(PALETTE[0]))
    hq = g.add(ref.rect_tris(*q), col(PALETTE[2]))
    m.draw(("rect",) + p, PALETTE[0])
    first = m.copy()
    m.draw(("rect",) + q, PALETTE[2])
    c.commit(ms_pass(c, ms, rt, n, store=wire.STORE_AND_RESOLVE), g.bind(pid), g.draw(hp), wire.end(),
             ms_pass(c, ms, rt2, n, load=wire.LOAD, store=wire.RESOLVE), g.bind(pid), g.draw(hq), wire.end())
    check_resolve(c, "first", rt, first)
    check_resolve(c, "second", rt2, m)
    return c


def resolve_target_case(n):
    c = Case(f"msaa_resolve_level_slice_{n}x", "msaa", f"{n} samples resolved into mip level 1 of a 128x128 "
             "texture and into slice 1 of a 2D array")
    ms = c.texture(FMT, samples=n)
    mip = c.texture(FMT, 128, 128, mips=2)
    arr = c.texture(FMT, ttype=wire.TEX_2D_ARRAY, array=2)
    vs = c.function(C.VS_POS, "vertex")
    pid = c.pipeline(vs, c.function(C.FS_CONST, "fragment"), [FMT], samples=n)
    g = Geo(c)
    a, b = MS(n, 64, 64), MS(n, 64, 64)
    ra = (8 + 5 * X, 4 + 9 * X, 50 + 3 * X, 36 + 7 * X)
    rb = (14 + 11 * X, 20 + X, 60 + 13 * X, 58 + 5 * X)
    ha = g.add(ref.rect_tris(*ra), col(PALETTE[8]))
    hb = g.add(ref.rect_tris(*rb), col(PALETTE[9]))
    a.draw(("rect",) + ra, PALETTE[8])
    b.draw(("rect",) + rb, PALETTE[9])
    c.commit(ms_pass(c, ms, mip, n, resolve_level=1), g.bind(pid), g.draw(ha), wire.end(),
             ms_pass(c, ms, arr, n, resolve_slice=1), g.bind(pid), g.draw(hb), wire.end())
    check_resolve(c, "level1", mip, a, level=1)
    check_resolve(c, "slice1", arr, b, slice=1)
    return c


CASES = [lambda: resolve_case(1), lambda: resolve_case(2), lambda: resolve_case(4), lambda: triangles_case(2),
         lambda: triangles_case(4), lambda: sample_mask_case(2), lambda: sample_mask_case(4),
         lambda: sample_id_case(2), lambda: sample_id_case(4), lambda: discard_case(4), lambda: a2c_case(2),
         lambda: a2c_case(4), lambda: depth_case(2), lambda: depth_case(4), lambda: depth_stencil_rt_case(4),
         lambda: load_store_case(4),
         lambda: resolve_target_case(4)]
