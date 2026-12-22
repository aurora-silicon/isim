"""Sampling: min/mag filters, mip filters, every address mode incl. the three border colours, non-normalized
coordinates, sampler and encoder LOD clamps, shader min_lod_clamp and texel offsets, compare functions, and
anisotropy with an isotropic footprint. Most cases come twice: samplers made through the API (SAMPLER_NEW, bound
per draw) and the same samplers declared constexpr in MSL (one shader selects them per draw).

Exactness: nearest samples never fall on a texel boundary; linear samples use weights 0, 1/4, 1/2, 3/4 or 1 only
(U.sample2d refuses anything else) and are checked with tolerance 1: the filtered unorm8 value may land on .5 of
a step, and Metal leaves filter arithmetic precision open. LODs are exact powers of two or explicit values."""
from fractions import Fraction as Fr
from struct import pack

from cases.common import *  # noqa: F401,F403
from cases import textures_util as U
import case as C  # noqa: F401
import wire

FMT = U.TARGET
SRC = "RGBA8Unorm"
FAM = "sampling"
N, L = wire.NEAREST, wire.LINEAR
MN, MNE, MLI = wire.MIP_NONE, wire.MIP_NEAREST, wire.MIP_LINEAR

FS_LOOK = U.FS_HEAD + """$DECLS
static inline float4 look($TEX t, sampler S, float4 q, float2 p) {
$BODY
}
fragment float4 @FN@(V in [[stage_in]], $TEX t [[texture(0)]],$SARG constant float4 &q [[buffer(0)]]) {
    float2 p = floor(in.pos.xy);
    $DISPATCH
}
"""

ADDR = dict(ClampToEdge="clamp_to_edge", MirrorClampToEdge="mirrored_clamp_to_edge", Repeat="repeat",
            MirrorRepeat="mirrored_repeat", ClampToZero="clamp_to_zero", ClampToBorderColor="clamp_to_border")
BORDERS = dict(TransparentBlack=(0.0, 0.0, 0.0, 0.0), OpaqueBlack=(0.0, 0.0, 0.0, 1.0),
               OpaqueWhite=(1.0, 1.0, 1.0, 1.0))
MSL_BORDER = dict(TransparentBlack="transparent_black", OpaqueBlack="opaque_black", OpaqueWhite="opaque_white")
MSL_COMPARE = dict(Never="never", Less="less", Equal="equal", LessEqual="less_equal", Greater="greater",
                   NotEqual="not_equal", GreaterEqual="greater_equal", Always="always")


def msl_sampler(min_f=N, mag_f=N, mip=MN, address="ClampToEdge", address_t=None, address_r=None,
                border="TransparentBlack", normalized=True, lod_min=0.0, lod_max=1000.0, aniso=1, compare=None):
    """The constexpr sampler arguments equal to a c.sampler(...) descriptor."""
    f = ("nearest", "linear")
    parts = [f"min_filter::{f[min_f]}", f"mag_filter::{f[mag_f]}",
             f"mip_filter::{('none', 'nearest', 'linear')[mip]}",
             f"s_address::{ADDR[address]}", f"t_address::{ADDR[address_t or address]}",
             f"r_address::{ADDR[address_r or address]}"]
    if "ClampToBorderColor" in (address, address_t, address_r):
        parts.append(f"border_color::{MSL_BORDER[border]}")
    if not normalized:
        parts.append("coord::pixel")
    if (lod_min, lod_max) != (0.0, 1000.0):
        parts.append(f"lod_clamp({lod_min!r}, {lod_max!r})")
    if aniso > 1:
        parts.append(f"max_anisotropy({aniso})")
    if compare:
        parts.append(f"compare_func::{MSL_COMPARE[compare]}")
    return ", ".join(parts)


def look_shader(tex, body, samplers, constexpr):
    """Fragment source: `look(t, S, q, p)` evaluates `body` with sampler S, the draw's float4 q (q.w selects the
    constexpr sampler) and the pixel's integer position p."""
    if constexpr:
        decls = "".join(f"constexpr sampler cs{i}({msl_sampler(**kw)});\n" for i, kw in enumerate(samplers))
        cases = " ".join(f"case {i}: return look(t, cs{i}, q, p);" for i in range(len(samplers)))
        dispatch, sarg = f"switch (int(q.w)) {{ {cases} default: return float4(0.0); }}", ""
    else:
        decls, dispatch, sarg = "", "return look(t, s, q, p);", " sampler s [[sampler(0)]],"
    return (FS_LOOK.replace("$DECLS", decls).replace("$TEX", tex).replace("$BODY", body).replace("$SARG", sarg)
            .replace("$DISPATCH", dispatch))


class Cell:
    def __init__(self, rect, q=(0.0, 0.0, 0.0), smp=0, lod=None):
        self.rect, self.q, self.smp, self.lod = rect, tuple(float(v) for v in q), smp, lod


def run(c, tex, tex_type, body, samplers, cells, constexpr, w, h, target=FMT, before=()):
    """Draw every cell (a rectangle with its own q and sampler) into a new w x h target."""
    t = c.texture(target, w, h)
    q = Quads(c, [target], fs=look_shader(tex_type, body, samplers, constexpr))
    hs = [q.rect(*cell.rect, cell.q + (float(cell.smp) if constexpr else 0.0,)) for cell in cells]
    api = [] if constexpr else [c.sampler(**kw) for kw in samplers]
    cmds = [list(before), target_pass(t, w, h), q.bind(), wire.texture(FRAGMENT, 0, tex)]
    for cell, hd in zip(cells, hs):
        if not constexpr:
            cmds.append(wire.sampler(FRAGMENT, 0, api[cell.smp], lod=cell.lod))
        cmds += q.draw(hd)
    c.commit(cmds, wire.end())
    return t


def _suffix(constexpr):
    return "_constexpr" if constexpr else ""


def _how(constexpr):
    return "constexpr samplers in MSL" if constexpr else "API samplers (SAMPLER_NEW) bound per draw"


def _img(w, h, cells, f, value=None):
    """Image with f(cell index, local x, local y) inside every cell, `value` elsewhere."""
    img = Image(w, h, value)
    for i, cell in enumerate(cells):
        x0, y0, x1, y1 = cell.rect
        for y in range(y0, y1):
            for x in range(x0, x1):
                img[x, y] = f(i, x - x0, y - y0)
    return img


def _sub(img, rect):
    x0, y0, x1, y1 = rect
    out = Image(x1 - x0, y1 - y0, None)
    for y in range(y0, y1):
        for x in range(x0, x1):
            out[x - x0, y - y0] = img[x, y]
    return out


def _pattern_tex(c, n, salt=0):
    tex = U.shared(c, SRC, n, n)
    c.upload(tex, U.image_bytes(n, n, lambda x, y: U.pattern(x, y, salt)), n, n)
    return tex, (lambda x, y: U.pattern(x, y, salt))


# Min / mag filters -----------------------------------------------------------------------------------------------

MINMAG = [(N, N), (N, L), (L, N), (L, L)]


def minmag(constexpr=False):
    """8x8 texture. Each row: a 16x16 magnified cell (uv = x/16: 0.5 texel per pixel, LOD -1) and a 4x4 minified
    cell (uv = x/4: 2 texels per pixel, LOD 1). Offsets keep nearest samples off texel boundaries and linear
    samples on weights 1 or 1/2."""
    c = Case(f"sampling_minmag{_suffix(constexpr)}", FAM, "min/mag filter Nearest/Linear combinations on a "
             f"magnified (LOD -1) and a minified (LOD 1) cell of a single-level texture; {_how(constexpr)}",
             w=32, h=64)
    tex, texel = _pattern_tex(c, 8, 1)
    samplers = [dict(min_f=mn, mag_f=mg) for mn, mg in MINMAG]
    body = "    float2 l = fmod(p, 16.0);\n    return t.sample(S, l * q.x + q.yz);"
    cells, specs = [], []
    for r, (mn, mg) in enumerate(MINMAG):
        y0 = 16 * r
        off = (Fr(0), Fr(0)) if mg == L else (Fr(1, 64), Fr(1, 64))
        cells.append(Cell((0, y0, 16, y0 + 16), (1 / 16, *off), r))
        specs.append((Fr(1, 16), off, mg))
        off = (Fr(1, 16), Fr(1, 8)) if mn == L else (Fr(1, 16), Fr(3, 32))
        cells.append(Cell((16, y0, 20, y0 + 4), (1 / 4, *off), r))
        specs.append((Fr(1, 4), off, mn))
    t = run(c, tex, "texture2d<float>", body, samplers, cells, constexpr, 32, 64)
    for i, (cell, (scale, off, filt)) in enumerate(zip(cells, specs)):
        x0, y0, x1, y1 = cell.rect
        img = Image(x1 - x0, y1 - y0, None)
        for y in range(img.h):
            for x in range(img.w):
                img[x, y] = U.sample2d(texel, 8, 8, x * scale + off[0], y * scale + off[1], filt)
        which = ("mag" if i % 2 == 0 else "min") + ("_linear" if filt == L else "_nearest")
        c.check(f"row{i // 2}_{which}", t, FMT, img, 1.0 if filt == L else 0.0, x=x0, y=y0)
    return c


# Mip filters and LOD clamps --------------------------------------------------------------------------------------

BODY_LEVEL = "    return t.sample(S, float2(0.5), level(q.x));"


def mip_filters(constexpr=False):
    c = Case(f"sampling_mip_filter{_suffix(constexpr)}", FAM, "mip filter NotMipmapped / Nearest / Linear on a "
             f"16x16 texture with 5 uniform levels at explicit LODs (rows); {_how(constexpr)}; linear blends of 1/4 "
             "and 1/2 with tolerance 1", w=64, h=24)
    tex = U.uniform_mips(c, SRC, 16, 5)
    rows = [(MN, [0, 0.25, 0.75, 1, 1.25, 2.75, 4, 7]), (MNE, [0, 0.25, 0.75, 1, 1.25, 2.75, 4, 7]),
            (MLI, [0, 0.25, 0.5, 1, 1.5, 2.25, 3.5, 7])]
    samplers = [dict(mip=m) for m, _ in rows]
    cells = [Cell((8 * i, 8 * r, 8 * i + 8, 8 * r + 8), (lod, 0, 0), r) for r, (_, lods) in enumerate(rows)
             for i, lod in enumerate(lods)]
    t = run(c, tex, "texture2d<float>", BODY_LEVEL, samplers, cells, constexpr, 64, 24)
    img = _img(64, 24, cells, lambda i, x, y: U.mip_value(Fr(cells[i].q[0]), rows[cells[i].smp][0], 5))
    c.check("none_nearest", t, FMT, _sub(img, (0, 0, 64, 16)))
    c.check("linear", t, FMT, _sub(img, (0, 16, 64, 24)), 1.0, y=16)
    return c


def lod_clamp(constexpr=False):
    """Explicit LODs 0, 1, 2, 4, 6 through samplers with LOD clamps (and, for API samplers, encoder clamps)."""
    c = Case(f"sampling_lod_clamp{_suffix(constexpr)}", FAM, "sampler lodMinClamp/lodMaxClamp (mip nearest 1..3, "
             "linear 0.5..1.5, max 0)" + ("" if constexpr else " and setFragmentSamplerState lod clamps on a "
                                          "sampler with default clamps") + f"; {_how(constexpr)}", w=40, h=40)
    tex = U.uniform_mips(c, SRC, 16, 5)
    lods = [0, 1, 2, 4, 6]
    samplers = [dict(mip=MNE, lod_min=1.0, lod_max=3.0), dict(mip=MLI, lod_min=0.5, lod_max=1.5),
                dict(mip=MLI, lod_max=0.0), dict(mip=MNE)]
    # (sampler, encoder clamps, effective clamp range)
    rows = [(0, None, (1, 3)), (1, None, (Fr(1, 2), Fr(3, 2))), (2, None, (0, 0))]
    if not constexpr:
        rows += [(3, (2.0, 3.0), (2, 3)), (3, (0.0, 1.0), (0, 1))]
    cells = [Cell((8 * i, 8 * r, 8 * i + 8, 8 * r + 8), (lod, 0, 0), s, enc) for r, (s, enc, _) in enumerate(rows)
             for i, lod in enumerate(lods)]
    t = run(c, tex, "texture2d<float>", BODY_LEVEL, samplers, cells, constexpr, 40, 40)

    def val(i, x, y):
        cell = cells[i]
        lo, hi = rows[i // 5][2]
        return U.mip_value(min(max(Fr(cell.q[0]), Fr(lo)), Fr(hi)), samplers[cell.smp]["mip"], 5)
    img = _img(40, 40, cells, val)
    for r in range(len(rows)):
        c.check(f"row{r}", t, FMT, _sub(img, (0, 8 * r, 40, 8 * r + 8)), 1.0 if r == 1 else 0.0, y=8 * r)
    return c


BODY_MIN_LOD = """    float2 uv = p / 16.0 + 1.0 / 32.0;
    if (q.x < 0.5) return t.sample(S, uv, min_lod_clamp(q.y));
    if (q.x < 1.5) return t.sample(S, uv, bias(q.z), min_lod_clamp(q.y));
    return t.sample(S, uv, gradient2d(float2(q.z, 0.0), float2(0.0, q.z)), min_lod_clamp(q.y));"""


def min_lod_clamp():
    """uv = p/16 on a 16x16 texture: one texel per pixel, implicit LOD 0."""
    c = Case("sampling_min_lod_clamp", FAM, "shader min_lod_clamp() with the implicit LOD (0), with bias() and with "
             "gradient2d(); 5 uniform levels, mip nearest", w=64, h=16)
    tex = U.uniform_mips(c, SRC, 16, 5)
    # (mode, clamp, bias or gradient, effective LOD)
    specs = [(0, 2, 0, 2), (0, 9, 0, 4), (1, 3, 1, 3), (2, 3, 2 / 16, 3)]
    cells = [Cell((16 * i, 0, 16 * i + 16, 16), (m, cl, b)) for i, (m, cl, b, _) in enumerate(specs)]
    t = run(c, tex, "texture2d<float>", BODY_MIN_LOD, [dict(mip=MNE)], cells, False, 64, 16)
    c.check("color", t, FMT, _img(64, 16, cells, lambda i, x, y: U.mip_value(specs[i][3], MNE, 5)))
    return c


BODY_GRAD = "    return t.sample(S, p / 16.0 + 1.0 / 32.0, gradient2d(float2(q.x, 0.0), float2(0.0, q.x)));"


def aniso():
    """Isotropic footprints (equal gradients on both axes): anisotropic filtering takes one sample at the
    isotropic LOD, so the result equals a plain sampler's."""
    c = Case("sampling_aniso_isotropic", FAM, "maxAnisotropy 16 (min/mag linear, mip nearest) with isotropic "
             "gradient2d() footprints: LOD k picks uniform level k", w=64, h=16)
    tex = U.uniform_mips(c, SRC, 16, 5)
    ks = [0, 1, 2, 3]
    cells = [Cell((16 * i, 0, 16 * i + 16, 16), (2.0 ** k / 16, 0, 0)) for i, k in enumerate(ks)]
    t = run(c, tex, "texture2d<float>", BODY_GRAD, [dict(min_f=L, mag_f=L, mip=MNE, aniso=16)], cells, False,
            64, 16)
    c.check("color", t, FMT, _img(64, 16, cells, lambda i, x, y: U.LEVELS[ks[i]]))
    return c


# Address modes ---------------------------------------------------------------------------------------------------

BODY_GRID = "    return t.sample(S, (fmod(p, 16.0) - 6.0 + 0.5) / 4.0);"
GRID_MODES = [("ClampToEdge", "ClampToEdge"), ("MirrorClampToEdge", "MirrorClampToEdge"), ("Repeat", "Repeat"),
              ("MirrorRepeat", "MirrorRepeat"), ("ClampToZero", "ClampToZero"), ("Repeat", "MirrorRepeat"),
              ("ClampToEdge", "Repeat"), ("MirrorClampToEdge", "ClampToZero")]
# MSL has no constexpr mirror-clamp-to-edge address mode (MTLSamplerAddressModeMirrorClampToEdge is API-only)
GRID_MODES_CONSTEXPR = [("ClampToEdge", "ClampToEdge"), ("MirrorRepeat", "ClampToEdge"), ("Repeat", "Repeat"),
                        ("MirrorRepeat", "MirrorRepeat"), ("ClampToZero", "ClampToZero"), ("Repeat", "MirrorRepeat"),
                        ("ClampToEdge", "Repeat"), ("ClampToZero", "Repeat")]


def _grid(c, constexpr, modes, border="TransparentBlack", label="address"):
    """4x4 texture; per 16x16 cell, texel coordinates -6..9 on both axes (nearest, texel centres)."""
    tex, texel = _pattern_tex(c, 4, 2)
    samplers = [dict(address=s, address_t=t_, border=border) for s, t_ in modes]
    cols = 4
    cells = [Cell((16 * (i % cols), 16 * (i // cols), 16 * (i % cols) + 16, 16 * (i // cols) + 16), smp=i)
             for i in range(len(modes))]
    w, h = 16 * min(cols, len(modes)), 16 * ((len(modes) + cols - 1) // cols)
    t = run(c, tex, "texture2d<float>", BODY_GRID, samplers, cells, constexpr, w, h)
    bval = BORDERS[border]

    def val(i, x, y):
        s, t_ = modes[i]
        xi, yi = U.wrap(x - 6, 4, s), U.wrap(y - 6, 4, t_)
        if xi is None or yi is None:
            return bval
        return texel(xi, yi)
    c.check(label, t, FMT, _img(w, h, cells, val))
    return c


def address_modes(constexpr=False):
    c = Case(f"sampling_address{_suffix(constexpr)}", FAM, "address modes ClampToEdge, "
             + ("" if constexpr else "MirrorClampToEdge, ") + "Repeat, MirrorRepeat, ClampToZero and mixed s/t "
             "modes over texel coordinates -6..9 of a 4x4 RGBA texture (ClampToZero reads transparent black); "
             + _how(constexpr), w=64, h=32)
    return _grid(c, constexpr, GRID_MODES_CONSTEXPR if constexpr else GRID_MODES)


def border(constexpr=False):
    c = Case(f"sampling_border{_suffix(constexpr)}", FAM, "ClampToBorderColor with TransparentBlack, OpaqueBlack "
             f"and OpaqueWhite on an RGBA texture (one case per colour in a row); {_how(constexpr)}", w=48, h=16)
    tex, texel = _pattern_tex(c, 4, 2)
    names = list(BORDERS)
    samplers = [dict(address="ClampToBorderColor", border=b) for b in names]
    cells = [Cell((16 * i, 0, 16 * i + 16, 16), smp=i) for i in range(3)]
    t = run(c, tex, "texture2d<float>", BODY_GRID, samplers, cells, constexpr, 48, 16)

    def val(i, x, y):
        xi, yi = U.wrap(x - 6, 4, "ClampToBorderColor"), U.wrap(y - 6, 4, "ClampToBorderColor")
        return BORDERS[names[i]] if xi is None or yi is None else texel(xi, yi)
    for i, b in enumerate(names):
        c.check(b, t, FMT, _sub(_img(48, 16, cells, val), cells[i].rect), x=16 * i)
    return c


# Non-normalized coordinates --------------------------------------------------------------------------------------

BODY_PIXEL = "    return t.sample(S, p - q.xy + float2(q.z, 0.5));"


def pixel_coords(constexpr=False):
    """16x16 texture. Left 24x24: nearest at pixel coordinates (x - 4 + 0.5, y - 4 + 0.5), clamped at the edges.
    Right 16x16: linear at (x + 1, y + 0.5), halfway between texels x and x + 1."""
    c = Case(f"sampling_pixel_coords{_suffix(constexpr)}", FAM, "non-normalized coordinates (coord::pixel / "
             "normalizedCoordinates = NO), nearest with ClampToEdge outside the texture and linear at texel "
             f"midpoints (weight 1/2, tolerance 1); {_how(constexpr)}", w=48, h=24)
    tex, texel = _pattern_tex(c, 16, 3)
    samplers = [dict(normalized=False), dict(normalized=False, min_f=L, mag_f=L)]
    cells = [Cell((0, 0, 24, 24), (4, 4, 0.5), 0), Cell((24, 0, 40, 16), (24, 0, 1.0), 1)]
    t = run(c, tex, "texture2d<float>", BODY_PIXEL, samplers, cells, constexpr, 48, 24)
    near = _img(24, 24, cells[:1], lambda i, x, y: U.sample2d(texel, 16, 16, Fr(2 * x - 7, 32), Fr(2 * y - 7, 32), N))
    lin = _img(16, 16, [Cell((0, 0, 16, 16))], lambda i, x, y: U.sample2d(texel, 16, 16, Fr(x + 1, 16),
                                                                            Fr(2 * y + 1, 32), L))
    c.check("nearest", t, FMT, near)
    c.check("linear", t, FMT, lin, 1.0, x=24)
    return c


# Texel offsets ---------------------------------------------------------------------------------------------------

OFFSETS = [(0, 0), (3, -2), (-8, 7), (7, -8)]
BODY_OFFSET = "    float2 uv = (fmod(p, 16.0) + 0.5) / 16.0;\n    switch (int(p.x) / 16) {\n" + "".join(
    f"        case {i}: return t.sample(S, uv, int2({dx}, {dy}));\n" for i, (dx, dy) in enumerate(OFFSETS)) + \
    "    }\n    return float4(0.0);"


def offsets():
    c = Case("sampling_offset", FAM, "sample() with constant texel offsets (-8..7), applied before the address "
             "mode: ClampToEdge (top row) and Repeat (bottom row)", w=64, h=32)
    tex, texel = _pattern_tex(c, 16, 4)
    modes = ["ClampToEdge", "Repeat"]
    cells = [Cell((0, 16 * r, 64, 16 * r + 16), smp=r) for r in range(2)]
    t = run(c, tex, "texture2d<float>", BODY_OFFSET, [dict(address=m) for m in modes], cells, False, 64, 32)

    def val(i, x, y):
        dx, dy = OFFSETS[x // 16]
        return texel(U.wrap(x % 16 + dx, 16, modes[i]), U.wrap(y + dy, 16, modes[i]))
    c.check("color", t, FMT, _img(64, 32, cells, val))
    return c


# Compare functions -----------------------------------------------------------------------------------------------

COMPARES = ["Never", "Less", "Equal", "LessEqual", "Greater", "NotEqual", "GreaterEqual", "Always"]
BANDS = [0.25, 0.5, 0.75, 1.0]
REFS = [0.25, 0.5, 0.6, 1.0]
BODY_COMPARE = """    uint2 i = uint2(p);
    const float refs[4] = {""" + ", ".join(repr(r) for r in REFS) + """};
    uint band = (i.x % 8) / 2;
    float r = t.sample_compare(S, float2((float(band) * 8.0 + 4.5) / 32.0, 4.5 / 8.0), refs[i.y / 2]);
    return float4(r, r, r, 1.0);"""


def compare(constexpr=False):
    """A 32x8 Depth32Float texture with four 8-texel bands (0.25, 0.5, 0.75, 1.0). Cell i (8x8) uses compare
    function i; inside it, 2x2 blocks: column = band, row = reference (0.25, 0.5, 0.6, 1.0). Result 1 when
    reference <op> texel."""
    c = Case(f"sampling_compare{_suffix(constexpr)}", FAM, "sample_compare on depth2d with all 8 compare functions "
             f"(Never in its own check), references below, at and above the stored depths; {_how(constexpr)}",
             w=64, h=8)
    # The depth comes from a buffer -> texture blit (copyFromBuffer:toTexture:), so no depth-attachment pipeline
    # is involved (textures_shadow_map covers a rendered depth map).
    d = c.texture("Depth32Float", 32, 8, usage=wire.READ)
    data = b"".join(pack("<f", BANDS[x // 8]) for y in range(8) for x in range(32))
    buf = c.buffer(data)
    depth_pass = [wire.copy_buffer_to_texture(buf, 0, 32 * 4, 32 * 4 * 8, (32, 8, 1), d, 0, 0, (0, 0, 0))]
    cells = [Cell((8 * i, 0, 8 * i + 8, 8), smp=i) for i in range(8)]
    t = run(c, d, "depth2d<float>", BODY_COMPARE, [dict(compare=f) for f in COMPARES], cells, constexpr, 64, 8,
            before=depth_pass)

    def val(i, x, y):
        r = 1.0 if ref.compare(COMPARES[i], REFS[y // 2], BANDS[x // 2]) else 0.0
        return (r, r, r, 1.0)
    img = _img(64, 8, cells, val)
    c.check("never", t, FMT, _sub(img, (0, 0, 8, 8)))
    c.check("functions", t, FMT, _sub(img, (8, 0, 64, 8)), x=8)
    return c


CASES = [lambda: minmag(False), lambda: minmag(True), lambda: mip_filters(False), lambda: mip_filters(True),
         lambda: lod_clamp(False), lambda: lod_clamp(True), min_lod_clamp, aniso,
         lambda: address_modes(False), lambda: address_modes(True), lambda: border(False), lambda: border(True),
         lambda: pixel_coords(False), lambda: pixel_coords(True), offsets, lambda: compare(False),
         lambda: compare(True)]
