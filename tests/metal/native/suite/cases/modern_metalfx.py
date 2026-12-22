"""MetalFX (host/metalfx): the kernels of our MetalFX framework for the simulator, run on fixed inputs.

Each case compiles the framework's own kernel source (host/metalfx/mfx_kernels.metal), one entry point per library as
the simulator sends it, with the safe math mode the framework uses, and encodes exactly what the framework encodes
for one effect: the same textures at the same indices and the same parameter block (setBytes at buffer 0), in one
serial compute encoder. The expected pixels are the exact rational result of the same math (suite/metalfx_ref.py),
stored in the output format (a float the kernel writes to a half-float texture rounds toward zero:
metalfx_ref.quantize); a pixel whose exact value lies within 3e-5 of a rounding boundary of that format is not
checked (the GPU computes in float32), every other pixel must match with zero tolerance. Each case asserts how many
pixels that leaves out.
"""
from pathlib import Path
from struct import pack, unpack

from cases.common import *  # noqa: F401,F403
import formats
import metalfx_ref as R
from metalfx_ref import F, Tex
import wire

KERNELS = Path(__file__).resolve().parents[5] / "host/metalfx/mfx_kernels.metal"
FLAGS = ("-fno-fast-math",)           # MTLMathModeSafe in MetalFX.m
RD, RW = wire.READ, wire.READ | wire.WRITE
SHARPNESS = F(1, 2)                   # MFX_SPATIAL_SHARPNESS in MetalFX.m
MAX_SKIPPED = 0.10   # share of pixels allowed within the margin (3e-5 per channel: ~1.5% per channel, ~4.5% per pixel)


def kernel_source(name, path=KERNELS):
    """The shared part of the kernel file plus the one `// @kernel name` block, its entry point renamed @FN@."""
    lines = path.read_text().splitlines(keepends=True)
    first = next(i for i, ln in enumerate(lines) if ln.startswith("// @kernel "))
    start = next(i for i, ln in enumerate(lines) if ln.strip() == f"// @kernel {name}")
    end = next(i for i in range(start, len(lines)) if lines[i].strip() == "// @end")
    block = "".join(lines[start:end + 1])
    if block.count(f" {name}(") != 1:
        raise ValueError(f"{name}: entry point not found once in its block")
    return "".join(lines[:first]) + block.replace(f" {name}(", " @FN@(", 1)


def kernel(c, name):
    return c.compute_pipeline(c.function(kernel_source(name), "kernel", extra=FLAGS))


# formats: (suite name, bytes of one texel, exact read value)
def _unorm8(vals):
    return bytes(vals), tuple(F(v, 255) for v in vals) + (F(0), F(0), F(0), F(1))[len(vals):]


def _half(vals):
    b = pack(f"<{len(vals)}e", *[float(v) for v in vals])
    exact = tuple(F(x) for x in unpack(f"<{len(vals)}e", b))
    return b, exact + (F(0), F(0), F(0), F(1))[len(vals):]


def _float(vals):
    b = pack(f"<{len(vals)}f", *[float(v) for v in vals])
    exact = tuple(F(x) for x in unpack(f"<{len(vals)}f", b))
    return b, exact + (F(0), F(0), F(0), F(1))[len(vals):]


def _codes(fmt, bits):
    """Unorm format of up to 4 channels of the given widths (formats.store packs it): raw codes in, exact values out."""
    def enc(codes):
        codes = tuple(codes) + ((1 << bits[3]) - 1,)[:4 - len(codes)]
        exact = tuple(F(v, (1 << b) - 1) for v, b in zip(codes, bits))
        return formats.store(formats.FORMATS[fmt], tuple(float(v) for v in exact)), exact
    return enc


def _rg11b10(vals):
    """RG11B10Float from exact r, g, b (each exactly representable); reads back with alpha 1."""
    exact = tuple(F(v) for v in vals[:3]) + (F(1),)
    return formats.store(formats.FORMATS["RG11B10Float"], tuple(float(v) for v in exact)), exact


ENC = {"RGBA8Unorm": _unorm8, "R8Unorm": _unorm8, "RGBA16Float": _half, "RG16Float": _half, "R16Float": _half,
       "R32Float": _float, "RG32Float": _float, "RGBA32Float": _float,
       "BGRA8Unorm": _codes("BGRA8Unorm", (8, 8, 8, 8)), "RGBA16Unorm": _codes("RGBA16Unorm", (16, 16, 16, 16)),
       "RGB10A2Unorm": _codes("RGB10A2Unorm", (10, 10, 10, 2)), "BGR10A2Unorm": _codes("BGR10A2Unorm", (10, 10, 10, 2)),
       "RG11B10Float": _rg11b10}


def upload(c, fmt, w, h, f):
    """A w x h input texture of fmt whose texel (x, y) holds f(x, y) (raw channel values: ints for unorm8, numbers for
    float formats); returns (texture id, Tex of the exact values a read returns, as metalfx_ref.Exact)."""
    t = c.texture(fmt, w, h, usage=RD)
    data, px = b"", [[None] * w for _ in range(h)]
    for y in range(h):
        for x in range(w):
            b, v = ENC[fmt](f(x, y))
            data += b
            px[y][x] = tuple(R.Exact(ch) for ch in v)
    c.upload(t, data, w, h)
    return t, Tex(w, h, px)


def depth32(c, w, h, f):
    """A Depth32Float texture filled by a buffer blit (the copy goes first in the commit); (id, copy cmd, Tex)."""
    t = c.texture("Depth32Float", w, h, usage=RD)
    vals = [[F(float(f(x, y))) for x in range(w)] for y in range(h)]
    buf = c.buffer(b"".join(pack("<f", float(vals[y][x])) for y in range(h) for x in range(w)))
    return t, wire.copy_buffer_to_texture(buf, 0, 4 * w, 4 * w * h, (w, h, 1), t, 0, 0, (0, 0, 0)), Tex(w, h, vals)


# output formats: (quantize kind, channel widths)
OUT = {"RGBA8Unorm": ("unorm", (8, 8, 8, 8)), "BGRA8Unorm": ("unorm", (8, 8, 8, 8)),
       "RGB10A2Unorm": ("unorm", (10, 10, 10, 2)), "RGBA16Float": ("half", None), "RGBA32Float": ("float", None)}


def check(c, label, tex, fmt, want, w, h, x=0, y=0, exact=False):
    """Check region (x, y, w, h) of tex against the exact values want[y][x] (rows of the region). exact=True: every
    value must be representable in fmt as is (the kernel's arithmetic is exact in float32), all pixels are checked."""
    kind, bits = OUT[fmt]
    img, skipped = Image(w, h, None), 0
    for j in range(h):
        for i in range(w):
            q = R.quantize_px(kind, want[j][i], bits, exact)
            if exact and (q is None or q != tuple(want[j][i])):
                raise ValueError(f"{c.name}/{label}: ({i},{j}) = {want[j][i]} is not exact in {fmt}")
            if q is None:
                skipped += 1
            else:
                img[i, j] = tuple(float(v) for v in q)
    if skipped > MAX_SKIPPED * w * h:
        raise ValueError(f"{c.name}/{label}: {skipped} of {w * h} pixels sit on a rounding boundary; change the inputs")
    c.note(f"{label}: {w * h - skipped} of {w * h} pixels checked exactly ({skipped} within the rounding margin)")
    c.check(label, tex, fmt, img, x=x, y=y, w=w, h=h)


def region(t, x, y, w, h):
    return [[t.px[y + j][x + i] for i in range(w)] for j in range(h)]


def dispatch(w, h):
    return wire.dispatch_threads((w, h, 1), (8, 8, 1))


def textures(*ids):
    return [wire.cs_texture(i, t) for i, t in enumerate(ids)]


# parameter blocks: the layouts of mfx_kernels.metal (and MetalFX.m)

def spatial_params(inW, inH, outW, outH, mode, sharpness):
    return pack("<5If2I", inW, inH, outW, outH, mode, float(sharpness), 0, 0)


def temporal_params(p):
    return pack("<16I8f", p["inW"], p["inH"], p["outW"], p["outH"], p["colorX"], p["colorY"], p["depthX"],
                p["depthY"], p["motionX"], p["motionY"], p["reactX"], p["reactY"], p["outX"], p["outY"], p["flags"],
                0, float(p["jitterX"]), float(p["jitterY"]), float(p["prevJitterX"]), float(p["prevJitterY"]),
                float(p["mvScaleX"]), float(p["mvScaleY"]), float(p["preExposure"]), 0.0)


def interp_params(p):
    return pack("<16I8f", p["inW"], p["inH"], p["outW"], p["outH"], p["depthX"], p["depthY"], p["motionX"],
                p["motionY"], p["outX"], p["outY"], p["distX"], p["distY"], p["distW"], p["distH"], p["flags"], 0,
                float(p["mvScaleX"]), float(p["mvScaleY"]), float(p["jitterX"]), float(p["jitterY"]), 0.0, 0.0, 0.0,
                0.0)


def denoise_params(w, h, flags):
    return pack("<4I", w, h, flags, 0)


def tparams(**kw):
    p = dict(inW=8, inH=8, outW=16, outH=16, colorX=0, colorY=0, depthX=0, depthY=0, motionX=0, motionY=0, reactX=0,
             reactY=0, outX=0, outY=0, flags=0, jitterX=0, jitterY=0, prevJitterX=0, prevJitterY=0, mvScaleX=1,
             mvScaleY=1, preExposure=1)
    p.update(kw)
    return p


# input patterns (deterministic, with edges, gradients and flat areas)

def _mix(x, y, s):
    v = (x * 73856093) ^ (y * 19349663) ^ (s * 83492791)
    return (v ^ (v >> 13)) & 0xffff


def pattern8(x, y, s=0):
    """RGBA8 texel (multiples of 16, so 50/50 and quarter blends of two texels never tie at half a step): a diagonal
    edge between two colours, a 2x2 checker, a ramp in one row, some texture. Coordinates outside 0..7 clamp."""
    x, y = min(max(x, 0), 7), min(max(y, 0), 7)
    a, b = (48, 96, 160), (208, 160, 96)
    base = a if x + y < 7 else b
    if 4 <= x <= 5 and 1 <= y <= 2:
        base = (240, 240, 240) if (x + y) % 2 else (0, 0, 0)
    if y == 6:
        base = (16 * x, 32 * min(x, 7), 240 - 16 * x)
    n = _mix(x, y, s) % 3 * 16
    return (min(base[0] + n, 240), base[1], max(base[2] - n, 0), 240)


def pattern_hdr(x, y, s=0):
    """RGBA16Float texel in [0, 4]: multiples of 1/8."""
    v = _mix(x, y, s)
    hot = 4 if (x == 3 and y == 2) else 1
    return (F(v % 17, 8) * hot / 2, F(v // 17 % 9, 8), F(v // 153 % 13, 8), F(1))


def pattern_hdr_ramp(x, y, s=0):
    """RGBA16Float texel of ramps with a little noise and alpha 1, one hot texel (3, 2) at 4x: values up to 33/8,
    multiples of 1/64. No channel is 0: a 0 turns the sharpening lobe off, which hands values on unchanged, and a value
    the arithmetic brings back exactly onto a half can't be checked (a float written to a half rounds toward zero)."""
    v = _mix(x, y, s)
    hot = 4 if (x, y) == (3, 2) else 1
    return (F(8 + 5 * x + 3 * y + v % 5, 32) * hot, F(6 + 5 * y + 2 * x + v % 7, 32), F(3 + 3 * x + 7 * y + v % 3, 64),
            F(1))


# ---- spatial --------------------------------------------------------------------------------------------------------

def _spatial_case(name, about, in_fmt, tex_w, tex_h, inW, inH, outW, outH, mode, out_fmt, pat):
    c = Case(name, "modern", about, w=outW, h=outH)
    src, s_ex = upload(c, in_fmt, tex_w, tex_h, pat)
    mid = c.texture("RGBA32Float", outW, outH, usage=RW)
    out = c.texture(out_fmt, outW, outH, usage=RW)
    up, sh = kernel(c, "mfx_spatial_upscale"), kernel(c, "mfx_spatial_sharpen")
    prm = spatial_params(inW, inH, outW, outH, mode, SHARPNESS)
    c.commit(wire.cs_begin(), wire.cs_pipeline(up), textures(src, mid), wire.cs_bytes(0, prm), dispatch(outW, outH),
             wire.cs_pipeline(sh), textures(mid, out), dispatch(outW, outH), wire.cs_end())
    _, res = R.spatial(s_ex, inW, inH, outW, outH, mode, SHARPNESS)
    check(c, "output", out, out_fmt, res.px, outW, outH)
    return c


def spatial_linear_2x():
    return _spatial_case("modern_metalfx_spatial_linear_2x", "MetalFX spatial scaler, linear mode, 8x8 RGBA8Unorm to "
                         "16x16 RGBA8Unorm: edge-adaptive Lanczos-2 upscale then RCAS-style sharpening (sharpness 1/2)",
                         "RGBA8Unorm", 8, 8, 8, 8, 16, 16, 1, "RGBA8Unorm", pattern8)


def spatial_perceptual_15x():
    return _spatial_case("modern_metalfx_spatial_perceptual_1_5x", "MetalFX spatial scaler, perceptual mode, 6x6 to "
                         "9x9 (non-integer scale), RGBA8Unorm", "RGBA8Unorm", 6, 6, 6, 6, 9, 9, 0, "RGBA8Unorm",
                         lambda x, y: pattern8(x + 1, y, 3))


def spatial_hdr_content():
    return _spatial_case("modern_metalfx_spatial_hdr_content", "MetalFX spatial scaler, HDR mode (reversible tone "
                         "map), input content 8x6 of a 10x10 RGBA16Float texture (ramps, values up to 33/8, junk "
                         "outside the content), 12x9 RGBA16Float output (the store rounds toward zero)", "RGBA16Float",
                         10, 10, 8, 6, 12, 9, 2, "RGBA16Float",
                         lambda x, y: pattern_hdr_ramp(x, y, 1) if x < 8 and y < 6 else (64, 64, 64, 64))


# ---- temporal -------------------------------------------------------------------------------------------------------

def temporal_two_frames():
    """Frame 1: reset; frame 2: motion (dilated by Depth32Float), reactive mask, exposure texture, content offsets."""
    c = Case("modern_metalfx_temporal_two_frames", "modern", "MetalFX temporal scaler, two frames: 8x8 content at "
             "(1,2) of a 10x10 RGBA8Unorm colour texture to 16x16 at (2,1) of a 20x18 RGBA8Unorm output; frame 1 "
             "reset with jitter (1/8,3/16); frame 2 jitter (-3/16,5/16), RG16Float motion dilated by the closest "
             "Depth32Float depth, R8Unorm reactive mask, R16Float exposure 2; history in RGBA32Float ping-pong",
             w=20, h=18)
    k = kernel(c, "mfx_temporal")
    d, dcopy, d_ex = depth32(c, 8, 8, lambda x, y: F(1 + (x * 5 + y * 3) % 7, 8))
    mv, mv_ex = upload(c, "RG16Float", 8, 8, lambda x, y: (F((x * 3 + y) % 9 - 4, 4), F((y * 5 + x) % 7 - 3, 8)))
    re, re_ex = upload(c, "R8Unorm", 8, 8, lambda x, y: (255 if (x, y) == (6, 6) else 102 if x == 2 else 0,))
    ex, ex_ex = upload(c, "R16Float", 1, 1, lambda x, y: (2,))
    c1, c1_ex = upload(c, "RGBA8Unorm", 10, 10, lambda x, y: pattern8(x - 1, y - 2, 1))
    c2, c2_ex = upload(c, "RGBA8Unorm", 10, 10, lambda x, y: pattern8(x, y - 2, 2))
    ha, hb = c.texture("RGBA32Float", 16, 16, usage=RW), c.texture("RGBA32Float", 16, 16, usage=RW)
    out = c.texture("RGBA8Unorm", 20, 18, usage=RW)
    out_ex = Tex(20, 18, [[None] * 20 for _ in range(18)])
    base = dict(colorX=1, colorY=2, outX=2, outY=1)
    p1 = tparams(flags=R.T_RESET, jitterX=F(1, 8), jitterY=F(3, 16), **base)
    p2 = tparams(flags=R.T_REACTIVE | R.T_EXPOSURE, jitterX=F(-3, 16), jitterY=F(5, 16), prevJitterX=F(1, 8),
                 prevJitterY=F(3, 16), **base)
    c.commit(dcopy, wire.cs_begin(), wire.cs_pipeline(k), textures(c1, d, mv, c1, c1, hb, ha, out),
             wire.cs_bytes(0, temporal_params(p1)), dispatch(16, 16), wire.cs_end())
    h1 = R.temporal(p1, c1_ex, d_ex, mv_ex, None, None, None, out_ex)
    check(c, "frame1", out, "RGBA8Unorm", region(out_ex, 2, 1, 16, 16), 16, 16, 2, 1)
    c.commit(wire.cs_begin(), wire.cs_pipeline(k), textures(c2, d, mv, re, ex, ha, hb, out),
             wire.cs_bytes(0, temporal_params(p2)), dispatch(16, 16), wire.cs_end())
    R.temporal(p2, c2_ex, d_ex, mv_ex, re_ex, ex_ex, h1, out_ex)
    check(c, "frame2", out, "RGBA8Unorm", region(out_ex, 2, 1, 16, 16), 16, 16, 2, 1)
    return c


def temporal_variants():
    """R32Float depth (colour-format variant), reversed depth, output-resolution motion with the jitter included
    (the scaler adds prevJitter - jitter back), pre-exposure 2 and RGBA16Float colour and output."""
    c = Case("modern_metalfx_temporal_variants", "modern", "MetalFX temporal scaler, the cdepth kernel: R32Float "
             "reversed depth, RG16Float motion at output resolution (16x16) with jittered motion vectors (the scaler "
             "adds the previous frame's jitter minus this one's back), "
             "pre-exposure 1/2, RGBA16Float colour (values up to 1/2), RGBA8Unorm output, two frames", w=16, h=16)
    k = kernel(c, "mfx_temporal_cdepth")
    d, d_rgba = upload(c, "R32Float", 8, 8, lambda x, y: (F(1 + (x * 3 + y * 5) % 7, 8),))
    d_ex = Tex(8, 8, [[v[0] for v in row] for row in d_rgba.px])   # mfx_depth reads .x
    mv, mv_ex = upload(c, "RG16Float", 16, 16, lambda x, y: (F((x + 2 * y) % 7 - 3, 2), F((3 * x + y) % 5 - 2, 4)))
    col = [upload(c, "RGBA16Float", 8, 8, lambda x, y, s=s: tuple(v / 4 if i < 3 else v for i, v in
                                                                    enumerate(pattern_hdr(x, y, s)))) for s in (7, 8)]
    ha, hb = c.texture("RGBA32Float", 16, 16, usage=RW), c.texture("RGBA32Float", 16, 16, usage=RW)
    out = c.texture("RGBA8Unorm", 16, 16, usage=RW)
    out_ex = Tex(16, 16, [[None] * 16 for _ in range(16)])
    fl = R.T_DEPTH_REVERSED | R.T_MOTION_OUTPUT | R.T_JITTERED
    p1 = tparams(flags=fl | R.T_RESET, jitterX=F(1, 16), jitterY=F(-3, 16), preExposure=F(1, 2), mvScaleX=F(1, 2),
                 mvScaleY=F(-1, 2))
    p2 = tparams(flags=fl, jitterX=F(-5, 16), jitterY=F(1, 8) + F(1, 16), prevJitterX=F(1, 16), prevJitterY=F(-3, 16),
                 preExposure=F(1, 2), mvScaleX=F(1, 2), mvScaleY=F(-1, 2))
    h = None
    for (ct, cex), p, (hi, ho), label in ((col[0], p1, (hb, ha), "frame1"), (col[1], p2, (ha, hb), "frame2")):
        c.commit(wire.cs_begin(), wire.cs_pipeline(k), textures(ct, d, mv, ct, ct, hi, ho, out),
                 wire.cs_bytes(0, temporal_params(p)), dispatch(16, 16), wire.cs_end())
        h = R.temporal(p, cex, d_ex, mv_ex, None, None, h, out_ex)
        check(c, label, out, "RGBA8Unorm", out_ex.px, 16, 16)
    return c


# ---- frame interpolator ---------------------------------------------------------------------------------------------

def quarter(x, y, s=0):
    """RGBA16Float texel of quarter values (0..1) with a diagonal edge: every bilinear blend of these at the case's
    dyadic positions, and the 50/50 midpoint, is a dyadic number half represents exactly."""
    v = _mix(min(max(x, 0), 7), min(max(y, 0), 7), s)
    edge = 3 if x + 2 * y > 9 else 0
    return (F((v % 3 + edge) % 5, 4), F(v // 3 % 5, 4), F((v // 15 % 3 + 4 - edge) % 5, 4), F(1))


def interpolate():
    c = Case("modern_metalfx_interpolate", "modern", "MetalFX frame interpolator, 8x8 depth and motion with 16x16 "
             "colour, bit exact: the midpoint of the previous and current RGBA16Float frames (quarter values) by the "
             "Depth32Float-dilated RG16Float motion, jittered; then with a premultiplied RGBA16Float UI composited "
             "into the colour, an RG16Float distortion field and an output offset; then a reset (current frame only)",
             w=24, h=20)
    k = kernel(c, "mfx_interpolate")
    d, dcopy, d_ex = depth32(c, 8, 8, lambda x, y: F(1 + (x * 3 + y * 2) % 5, 8))
    mv, mv_ex = upload(c, "RG16Float", 8, 8, lambda x, y: (F((x * 5 + y) % 7 - 3, 4), F((x + y * 3) % 5 - 2, 4)))
    cur, cur_ex = upload(c, "RGBA16Float", 16, 16, lambda x, y: quarter(x // 2 + (x * y) % 3, y // 2, 4))
    prv, prv_ex = upload(c, "RGBA16Float", 16, 16, lambda x, y: quarter(x // 2 + 1, y // 2 + (x + y) % 2, 4))
    ui, ui_ex = upload(c, "RGBA16Float", 16, 16, lambda x, y: (0, 0, 0, 0) if (x + y) % 5 else
                       (F(1, 4), 0, F(1, 2), F(1, 2)) if x < 8 else (1, F(3, 4), F(1, 4), 1))
    dist, dist_ex = upload(c, "RG16Float", 16, 16, lambda x, y: (F((x + y) % 3 - 1, 8), F((x * y) % 3 - 1, 4)))
    oa, ob, oc = (c.texture("RGBA16Float", 16, 16, usage=RW), c.texture("RGBA16Float", 24, 20, usage=RW),
                  c.texture("RGBA16Float", 16, 16, usage=RW))
    base = dict(inW=8, inH=8, outW=16, outH=16, depthX=0, depthY=0, motionX=0, motionY=0, outX=0, outY=0, distX=0,
                distY=0, distW=16, distH=16, mvScaleX=1, mvScaleY=1, jitterX=F(9, 32), jitterY=F(-11, 32))
    pa = dict(base, flags=0)
    pb = dict(base, flags=R.I_UI | R.I_UI_COMPOSITED | R.I_DISTORTION, outX=5, outY=3)
    pc = dict(base, flags=R.I_NO_PREV | R.I_DEPTH_REVERSED)
    cmds = [dcopy, wire.cs_begin(), wire.cs_pipeline(k)]
    exp = []
    for p, o, ow, oh in ((pa, oa, 16, 16), (pb, ob, 24, 20), (pc, oc, 16, 16)):
        cmds += [textures(cur, prv, d, mv, ui, dist, o), wire.cs_bytes(0, interp_params(p)), dispatch(16, 16)]
        o_ex = Tex(ow, oh, [[None] * ow for _ in range(oh)])
        R.interpolate(p, cur_ex, prv_ex, d_ex, mv_ex, ui_ex, dist_ex, o_ex)
        exp.append(o_ex)
    c.commit(cmds, wire.cs_end())
    check(c, "midpoint", oa, "RGBA16Float", exp[0].px, 16, 16, exact=True)
    check(c, "ui_distortion", ob, "RGBA16Float", region(exp[1], 5, 3, 16, 16), 16, 16, 5, 3, exact=True)
    check(c, "reset", oc, "RGBA16Float", exp[2].px, 16, 16, exact=True)
    return c


def _fx_levels(fmt):
    """Texel maker for one input format of the formats case: channel c of texel (x, y) is one of the levels of a
    parity class fixed per channel, so the midpoint of any two texels is exact in the paired output format. Red and
    blue are in different classes, so they never hold the same value (a swapped red and blue cannot pass). For unorm
    formats the levels are raw codes, for float formats exact values."""
    cls = (0, 0, 1, 1)
    def lv(x, y, s, ch, n):
        return (_mix(x, y, s * 8 + ch) >> 4) % n
    if fmt == "BGRA8Unorm":        # codes 85k (k/3): with the same parity of k, midpoints are k/3 too (RGB10A2 holds k/3)
        return lambda x, y, s: tuple(85 * (2 * lv(x, y, s, ch, 2) + cls[ch]) for ch in range(3)) + (255,)
    if fmt == "RGB10A2Unorm":      # codes 341k (k/3): midpoints k/3, which BGRA8 holds
        return lambda x, y, s: tuple(341 * (2 * lv(x, y, s, ch, 2) + cls[ch]) for ch in range(3)) + (3,)
    if fmt == "BGR10A2Unorm":      # any 10-bit code of a fixed parity per channel: midpoints are 10-bit codes
        return lambda x, y, s: tuple(2 * lv(x, y, s, ch, 512) + cls[ch] for ch in range(3)) + (3,)
    if fmt == "RGBA16Unorm":       # 257 * an 8-bit code (exactly c/255) of a fixed parity: midpoints are 8-bit codes
        return lambda x, y, s: tuple(257 * (2 * lv(x, y, s, ch, 128) + cls[ch]) for ch in range(4))
    if fmt == "RGBA32Float":       # quarters in [-2, 6) (blue: odd quarters): midpoints are eighths
        return lambda x, y, s: tuple(F(2 * lv(x, y, s, ch, 16) + cls[ch] - 8, 4) for ch in range(4))
    if fmt == "RG11B10Float":      # quarters in [0, 4) (blue: odd quarters), exact in 6- and 5-bit mantissas
        return lambda x, y, s: tuple(F(2 * lv(x, y, s, ch, 8) + cls[ch], 4) for ch in range(3))
    raise ValueError(fmt)


# (colour format, output format): the colour formats the framework takes beyond RGBA8Unorm / RGBA16Float, and the
# output formats beyond them
FX_FORMATS = [("BGRA8Unorm", "RGB10A2Unorm"), ("RGB10A2Unorm", "BGRA8Unorm"), ("BGR10A2Unorm", "RGB10A2Unorm"),
              ("RGBA16Unorm", "RGBA8Unorm"), ("RGBA32Float", "RGBA32Float"), ("RG11B10Float", "RGBA32Float")]


def interpolate_formats():
    c = Case("modern_metalfx_formats", "modern", "MetalFX frame interpolator through the other colour and output "
             "formats the framework takes, bit exact: " + ", ".join(f"{i} to {o}" for i, o in FX_FORMATS) + ". "
             "16x16 colour, 8x8 Depth32Float and RG16Float motion of whole output pixels (each texel is fetched "
             "unblended), jittered; the midpoint of the two frames", w=16, h=16)
    k = kernel(c, "mfx_interpolate")
    d, dcopy, d_ex = depth32(c, 8, 8, lambda x, y: F(1 + (x * 5 + y * 3) % 7, 8))
    mv, mv_ex = upload(c, "RG16Float", 8, 8, lambda x, y: ((x * 3 + y) % 5 - 2, (x + y * 2) % 3 - 1))
    p = dict(inW=8, inH=8, outW=16, outH=16, depthX=0, depthY=0, motionX=0, motionY=0, outX=0, outY=0, distX=0,
             distY=0, distW=16, distH=16, mvScaleX=1, mvScaleY=1, jitterX=F(-7, 32), jitterY=F(13, 32), flags=0)
    cmds, exp = [dcopy, wire.cs_begin(), wire.cs_pipeline(k)], []
    for n, (in_fmt, out_fmt) in enumerate(FX_FORMATS):
        texel = _fx_levels(in_fmt)
        cur, cur_ex = upload(c, in_fmt, 16, 16, lambda x, y: texel(x, y, 2 * n + 1))
        prv, prv_ex = upload(c, in_fmt, 16, 16, lambda x, y: texel(x, y, 2 * n + 2))
        o = c.texture(out_fmt, 16, 16, usage=RW)
        # the framework's bindings: the colour texture in the UI slot, the motion texture in the distortion slot
        cmds += [textures(cur, prv, d, mv, cur, mv, o), wire.cs_bytes(0, interp_params(p)), dispatch(16, 16)]
        o_ex = Tex(16, 16, [[None] * 16 for _ in range(16)])
        R.interpolate(p, cur_ex, prv_ex, d_ex, mv_ex, cur_ex, mv_ex, o_ex)
        exp.append((in_fmt, out_fmt, o, o_ex))
    c.commit(cmds, wire.cs_end())
    for in_fmt, out_fmt, o, o_ex in exp:
        check(c, f"{in_fmt}_to_{out_fmt}", o, out_fmt, o_ex.px, 16, 16, exact=True)
    return c


# ---- temporal denoised scaler ---------------------------------------------------------------------------------------

def _denoise_case(name, about, normal_fmt, flags, normal_f):
    c = Case(name, "modern", about, w=16, h=16)
    dn, tk = kernel(c, "mfx_denoise"), kernel(c, "mfx_temporal")
    d, dcopy, d_ex = depth32(c, 8, 8, lambda x, y: F(4, 8) if x < 5 else F(5 + y % 2, 8))
    col, col_ex = upload(c, "RGBA16Float", 8, 8, lambda x, y: (F(_mix(x, y, 9) % 17, 16), F(_mix(x, y, 10) % 13, 16),
                                                                 F(_mix(x, y, 11) % 11, 16), F(1)))
    da, da_ex = upload(c, "RGBA8Unorm", 8, 8, lambda x, y: (204, 153, 102, 255) if x < 5 else (51, 102, 153, 255))
    sa, sa_ex = upload(c, "RGBA8Unorm", 8, 8, lambda x, y: (51, 51, 51, 255) if y < 4 else (0, 0, 0, 255))
    nm, nm_ex = upload(c, normal_fmt, 8, 8, normal_f)
    ro, ro_ex = upload(c, "R8Unorm", 8, 8, lambda x, y: (51 * (x % 6),))
    hd, hd_ex = upload(c, "R16Float", 8, 8, lambda x, y: (F(x + y, 4),))
    st, st_ex = upload(c, "R8Unorm", 8, 8, lambda x, y: (255 if (x, y) in ((1, 1), (6, 2)) else 0,))
    ov, ov_ex = upload(c, "RGBA16Float", 8, 8, lambda x, y: (F(3, 2), F(1, 4), F(0), F(1, 2)) if (x, y) == (3, 5)
                       else (F(0),) * 4)
    mid = c.texture("RGBA32Float", 8, 8, usage=RW)
    ha, hb = c.texture("RGBA32Float", 16, 16, usage=RW), c.texture("RGBA32Float", 16, 16, usage=RW)
    out = c.texture("RGBA8Unorm", 16, 16, usage=RW)
    mv, mv_ex = upload(c, "RG16Float", 8, 8, lambda x, y: (0, 0))
    tp = tparams(flags=R.T_RESET | R.T_DEPTH_REVERSED, jitterX=F(-1, 8), jitterY=F(1, 16))
    c.commit(dcopy, wire.cs_begin(), wire.cs_pipeline(dn), textures(col, d, da, sa, nm, ro, hd, st, ov, mid),
             wire.cs_bytes(0, denoise_params(8, 8, flags)), dispatch(8, 8),
             wire.cs_pipeline(tk), textures(mid, d, mv, mid, mid, hb, ha, out), wire.cs_bytes(0, temporal_params(tp)),
             dispatch(16, 16), wire.cs_end())
    m_ex = R.denoise(dict(inW=8, inH=8, flags=flags), col_ex, d_ex, da_ex, sa_ex, nm_ex, ro_ex, hd_ex, st_ex, ov_ex)
    out_ex = Tex(16, 16, [[None] * 16 for _ in range(16)])
    R.temporal(tp, m_ex, d_ex, mv_ex, None, None, None, out_ex)
    check(c, "output", out, "RGBA8Unorm", out_ex.px, 16, 16)
    return c


def denoise_full():
    return _denoise_case("modern_metalfx_denoise_full", "MetalFX temporal denoised scaler, 8x8 to 16x16: albedo "
                         "demodulation, 5x5 normal/depth-guided filter narrowed by roughness, specular albedo, "
                         "specular hit distance and the strength mask, transparency overlay, then the temporal pass "
                         "(reset, reversed depth); RGBA16Float normals and colour, RGBA8Unorm output",
                         "RGBA16Float", R.D_HIT | R.D_STRENGTH | R.D_OVERLAY,
                         lambda x, y: (F(0), F(0), F(1), F(0)) if x < 3 else (F(3, 5), F(0), F(4, 5), F(0)) if y < 5
                         else (F(0), F(1, 2), F(1, 2), F(0)))


def denoise_unorm_normals():
    return _denoise_case("modern_metalfx_denoise_unorm_normals", "MetalFX temporal denoised scaler with RGBA8Unorm "
                         "normals (decoded 2v-1) and no hit distance, strength mask or overlay", "RGBA8Unorm",
                         R.D_NORMAL_UNORM, lambda x, y: (128, 128, 255, 0) if x + y < 8 else (230, 128, 179, 0))


# ---- auto exposure --------------------------------------------------------------------------------------------------

def auto_exposure():
    c = Case("modern_metalfx_auto_exposure", "modern", "MetalFX auto exposure: one 256-thread group sums the luma of a "
             "16x16 RGBA16Float content at (2,1) of a 20x20 texture (pre-exposure 2) in a fixed order; exposure = "
             "1/4 / mean = 2, written to an R32Float 1x1 texture (bit exact: every partial sum is exact and both "
             "divisions are by powers of two)", w=1, h=1)
    k = kernel(c, "mfx_auto_exposure")

    def px(x, y):
        """luma 1/4 on average: pairs (1/4 - d, 1/4 + d) along each row; junk outside the content"""
        if not (2 <= x < 18 and 1 <= y < 17):
            return (8, 8, 8, 1)
        d = F((x - 2) // 2 % 5, 64) * (1 if (x - 2) % 2 else -1)
        v = F(1, 4) + d
        return (v, v, v, F(1))
    src, src_ex = upload(c, "RGBA16Float", 20, 20, px)
    out = c.texture("R32Float", 1, 1, usage=RW)
    e = R.auto_exposure(src_ex, 16, 16, 2, 1, 2)
    assert e == 2, e
    c.commit(wire.cs_begin(), wire.cs_pipeline(k), textures(src, out),
             wire.cs_bytes(0, pack("<4I4f", 16, 16, 2, 1, 2.0, 0, 0, 0)),
             wire.dispatch_threadgroups((1, 1, 1), (256, 1, 1)), wire.cs_end())
    c.check("exposure", out, "R32Float", Image(1, 1, (float(e), 0.0, 0.0, 1.0)))
    return c


MODERN_CASES = [spatial_linear_2x, spatial_perceptual_15x, spatial_hdr_content, temporal_two_frames, temporal_variants,
                interpolate, interpolate_formats, denoise_full, denoise_unorm_normals, auto_exposure]
