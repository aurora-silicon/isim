"""Reference for the FSR 2 temporal upscaler of our MetalFX (host/metalfx/mfx_fsr2.metal): the same passes, the same
operations in the same order, evaluated in the interval arithmetic of fsr2_iv.py, so each value is an interval
guaranteed to contain what the GPU computes. A stored value is narrowed to its texture format (half: toward zero;
unorm: to nearest); a checked texel is one whose interval narrows to a single stored value, and every other one is a
don't-care, counted per frame.

Derived from AMD FidelityFX Super Resolution 2.2.1 (https://github.com/GPUOpen-Effects/FidelityFX-FSR2, commit
1680d1edd5c034f88ebbbb793d8b88f8842cf804, src/ffx-fsr2-api/shaders/): the functions below keep FSR 2's names and
follow ffx_fsr2_common.h, ffx_fsr2_sample.h, ffx_fsr2_upsample.h, ffx_fsr2_reproject.h,
ffx_fsr2_postprocess_lock_status.h, ffx_fsr2_accumulate.h, ffx_fsr2_depth_clip.h, ffx_fsr2_lock.h,
ffx_fsr2_reconstruct_dilated_velocity_and_previous_depth.h and ffx_fsr2_compute_luminance_pyramid.h. The notice of
those files:

    Copyright (c) 2022-2023 Advanced Micro Devices, Inc. All rights reserved.

    Permission is hereby granted, free of charge, to any person obtaining a copy
    of this software and associated documentation files (the "Software"), to deal
    in the Software without restriction, including without limitation the rights
    to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
    copies of the Software, and to permit persons to whom the Software is
    furnished to do so, subject to the following conditions:
    The above copyright notice and this permission notice shall be included in
    all copies or substantial portions of the Software.

    THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
    IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
    FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
    AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
    LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
    OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN
    THE SOFTWARE.

Where the port differs from FSR 2 (host/metalfx/README.md lists the same):
  * the luminance pyramid is one dispatch per level, each texel the mean of its 2x2 children in float32 (FSR 2 uses
    AMD's single-pass downsampler, ffx_spd.h, which is not used here);
  * the hardware bilinear samples are computed in the kernel (fsr2_bilinear: the texel position uv * size - 0.5,
    clamped to the texture, then FSR 2's own Linear/Bilinear lerps);
  * the history is reprojected with FSR 2's approximate Lanczos (FFX_FSR2_OPTION_REPROJECT_USE_LANCZOS_TYPE 2; the
    default, 0, uses sin);
  * a load outside a texture returns 0, as in D3D (EvaluateSurface reads one row past the edges);
  * the luma instability test keeps the 8-bit luma history as integer codes (FSR 2 compares k/255 differences in
    float with 1/255, a rounding tie whenever two codes differ by one);
  * no transparency-and-composition mask (MetalFX has none): its terms drop out;
  * no RCAS: the accumulate pass writes the output (FFX_FSR2_OPTION_APPLY_SHARPENING 0);
  * every ffxPow(x, y) but pow(2, x) is written exp2(y * log2(x)) (fsr2_pow), which this reference bounds one exp2
    and one log2 at a time; it has no bound for a general pow;
  * the history colour is RGBA32Float (FSR 2: RGBA16Float). AGX narrows a float written to a half texture toward
    zero, which in the history's feedback loop would pull the accumulated colour down by up to about one half step
    per frame of accumulation weight; a 32-bit store is exact.
"""
import math
from fractions import Fraction

from fsr2_iv import _FLUSH, _frac_interval, _ulp_hi, ULP_DIV, rd, ru, v_wmean_parts, wmean_exact
from fsr2_iv import (I, FULL, v_lerp, v_wmean, INF, cv, f32, hull, sel, lt, le, gt, ge, eq, ne, b_and, b_or, b_not,
                     as_float, vmin, vmax, clamp, saturate, vabs, sign, floor_split, rint, vsqrt, vexp, vexp2, vlog,
                     vlog2, vpow2, f32_bits, bits_f32, store_half, store_unorm, unorm_codes, unorm_read, Unbounded)

# ffx_fsr2_common.h
FSR2_FP16_MAX = cv(65504.0)
FSR2_EPSILON = cv(1e-03)
FSR2_TONEMAP_EPSILON = cv(1.0) / FSR2_FP16_MAX
FSR2_FLT_MAX = cv(3.402823466e+38)
fReconstructedDepthBilinearWeightThreshold = cv(0.01)
fUpsampleLanczosWeightScale = cv(1.0) / cv(12.0)
fMaxAccumulationLanczosWeight = cv(1.0)
fAverageLanczosWeightPerFrame = cv(0.74) * fUpsampleLanczosWeightScale
resetAutoExposureAverageSmoothing = cv(1e8)
LOCK_LIFETIME_REMAINING, LOCK_TEMPORAL_LUMA = 0, 1
LUMA_MIP_LEVEL = 4      # FFX_FSR2_SHADING_CHANGE_MIP_LEVEL

ZERO, ONE, HALF = I(0.0), I(1.0), I(0.5)


class Img:
    """A texture's texels: px[y][x] is a tuple of intervals (the channels the kernel reads)."""

    def __init__(self, w, h, fill=None, px=None):
        self.w, self.h = w, h
        self.px = px if px is not None else [[fill] * w for _ in range(h)]

    def at(self, x, y):
        return self.px[y][x]

    def load0(self, x, y, n):
        """A load that returns 0 outside the texture (D3D, and the port's fsr2_load0)."""
        if 0 <= x < self.w and 0 <= y < self.h:
            return self.px[y][x]
        return (ZERO,) * n

    def copy(self):
        return Img(self.w, self.h, px=[list(r) for r in self.px])


class Params:
    """FSR 2's constants for one frame (the kernels' MFXFsr2Params): ints, flags and float32 points."""

    def __init__(self, **kw):
        self.__dict__.update(kw)

    def Jitter(self):
        return self.jitter

    def RenderSize(self):
        return self.render


# ---- shared helpers (ffx_fsr2_common.h) ----------------------------------------------------------------------------

def lerp(x, y, t):
    """ffxLerp, written x + (y - x) * t in the port."""
    return v_lerp(x, y, t)


def fsr2_pow(x, y):
    """fsr2_pow: exp2(y * log2(x)), for x >= 0 and y > 0 (every ffxPow but pow(2, x) in the port)."""
    y = cv(y)
    if x.lo < 0 or y.lo <= 0 or not x.bounded or not y.bounded:
        return FULL
    if x.hi == 0:
        return I(0.0)
    r = vexp2(y * vlog2(x))
    return I(max(r.lo, 0.0), r.hi)


def len2(x, y):
    return vsqrt(x * x + y * y)


def len3(x, y, z):
    return vsqrt(x * x + y * y + z * z)


def RGBToYCoCg(r, g, b):
    return (cv(0.25) * r + cv(0.5) * g + cv(0.25) * b,
            cv(0.5) * r - cv(0.5) * b,
            cv(-0.25) * r + cv(0.5) * g - cv(0.25) * b)


def YCoCgToRGB(y, co, cg):
    return (y + co - cg, y + cg, y - co - cg)


def RGBToLuma(r, g, b):
    return r * cv(0.2126) + g * cv(0.7152) + b * cv(0.0722)


def RGBToPerceivedLuma(r, g, b):
    fLuminance = RGBToLuma(r, g, b)
    c = le(fLuminance, cv(216.0) / cv(24389.0))
    lin = fLuminance * (cv(24389.0) / cv(27.0))
    curve = (lambda: fsr2_pow(fLuminance, cv(1.0) / cv(3.0)) * cv(116.0) - cv(16.0))
    if c is True:
        p = lin
    elif c is False:
        p = curve()
    else:
        p = hull(lin, curve())
    return p * cv(0.01)


def Tonemap(r, g, b):
    d = vmax(vmax(ZERO, r), vmax(g, b)) + ONE
    return (r / d, g / d, b / d)


def InverseTonemap(r, g, b):
    d = vmax(FSR2_TONEMAP_EPSILON, ONE - vmax(r, vmax(g, b)))
    return (r / d, g / d, b / d)


# ---- the RGB behind a YCoCg colour ---------------------------------------------------------------------------------
# FSR 2 holds colours as YCoCg and turns them back into RGB (with HDR input, into RGB and back again around its
# tonemap). Bounded one operation at a time, the round trip RGB -> YCoCg -> RGB adds all three components' widths into
# each channel. A Ycc keeps the RGB a YCoCg value stands for, so the trip back costs only its roundings.

class Ycc:
    """A YCoCg colour as the kernel holds it: float values within y (the plain bound), and, when rgb is not None, for
    some real RGB r in the box rgb (exact rational pairs), y = RGBToYCoCg(r) + d exactly with |d_k| <= err[k]."""
    __slots__ = ("y", "rgb", "err")

    def __init__(self, y, rgb=None, err=None):
        self.y, self.rgb, self.err = tuple(y), rgb, err


def _fr(v):
    return (Fraction(v.lo), Fraction(v.hi))


def _mag(v):
    return Fraction(max(abs(v.lo), abs(v.hi)))


def _half_ulp(v):
    """At most the rounding (to nearest, or a flushed subnormal) of one operation whose float result lies in v."""
    return _ulp_hi(_mag(v)) / 2 + _FLUSH


def _meet(lo, hi, plain):
    """[lo, hi] (exact rationals) rounded outward to float32 and intersected with the plain bound; an empty meet is a
    bug in one of the two."""
    r = I(rd(math.nextafter(float(lo), -INF)), ru(math.nextafter(float(hi), INF)))
    r = I(max(r.lo, plain.lo), min(r.hi, plain.hi))
    if r.lo > r.hi:
        raise AssertionError(f"disjoint bounds [{float(lo)}, {float(hi)}] and {plain}")
    return r


def ycc_from_rgb(c):
    """RGBToYCoCg(c) for float RGB values in the intervals c: (0.25 r + 0.5 g) + 0.25 b, 0.5 r - 0.5 b,
    (-0.25 r + 0.5 g) - 0.25 b. The products by powers of two are exact (or flushed); each add rounds once."""
    y = RGBToYCoCg(*c)
    if not all(v.bounded for v in c):
        return Ycc(y)
    r, g, b = c
    p0 = cv(0.25) * r + cv(0.5) * g
    p2 = cv(-0.25) * r + cv(0.5) * g
    err = (_half_ulp(p0) + _half_ulp(y[0]) + 3 * _FLUSH, _half_ulp(y[1]) + 2 * _FLUSH,
           _half_ulp(p2) + _half_ulp(y[2]) + 3 * _FLUSH)
    return Ycc(y, tuple(_fr(v) for v in c), err)


def ycc_to_rgb(f):
    """YCoCgToRGB(f.y) as the kernel computes it, (y + co) - cg, y + cg, (y - co) - cg. With the RGB known: that is
    r + (d0 + d1 - d2, d0 + d2, d0 - d1 - d2) before its own roundings (YCoCgToRGB(RGBToYCoCg(r)) = r exactly)."""
    plain = YCoCgToRGB(*f.y)
    if f.rgb is None:
        return plain
    y0, y1, _ = f.y
    e0, e1, e2 = f.err
    rnd = (_half_ulp(y0 + y1) + _half_ulp(plain[0]), _half_ulp(plain[1]), _half_ulp(y0 - y1) + _half_ulp(plain[2]))
    prop = (e0 + e1 + e2, e0 + e2, e0 + e1 + e2)
    return tuple(_meet(f.rgb[k][0] - prop[k] - rnd[k], f.rgb[k][1] + prop[k] + rnd[k], plain[k]) for k in range(3))


def ycc_lerp(a, b, t):
    """lerp(a.y, b.y, t) per component (x + (y - x) * t, the product possibly fused). For float x, y, t that is
    x + (y - x) t plus at most |t| 1/2 ulp (y - x), 1/2 ulp of the product and 1/2 ulp of the result; with
    x = RGBToYCoCg(ra) + da and y = RGBToYCoCg(rb) + db it is RGBToYCoCg(ra + (rb - ra) t) + (1 - t) da + t db plus
    those roundings (one t for all three components). ra + (rb - ra) t is multilinear: its range is at the corners."""
    y = tuple(lerp(a.y[k], b.y[k], t) for k in range(3))
    if a.rgb is None or b.rgb is None or not t.bounded:
        return Ycc(y)
    ts = _fr(t)
    mt = max(abs(v) for v in ts)
    m1t = max(abs(1 - v) for v in ts)
    rgb, err = [], []
    for k in range(3):
        vals = [x + (z - x) * s for x in a.rgb[k] for z in b.rgb[k] for s in ts]
        rgb.append((min(vals), max(vals)))
        d = b.y[k] - a.y[k]
        rho = mt * _half_ulp(d) + _half_ulp(d * t) + _half_ulp(y[k])
        err.append(m1t * a.err[k] + mt * b.err[k] + rho)
    return Ycc(y, tuple(rgb), tuple(err))


def ycc_hull(a, b):
    y = hull(a.y, b.y)
    if a.rgb is None or b.rgb is None:
        return Ycc(y)
    return Ycc(y, tuple((min(p[0], q[0]), max(p[1], q[1])) for p, q in zip(a.rgb, b.rgb)),
               tuple(max(p, q) for p, q in zip(a.err, b.err)))


def tonemap_rgb(c, inverse=False):
    """Tonemap (c_k / (max(0, r, g, b) + 1)) or InverseTonemap (c_k / max(eps, 1 - max(r, g, b))) of float RGB in the
    intervals c, bounded as a whole. With m the maximum of 0 (Tonemap only) and the other two channels, channel k is
    g(c, m) = c / (max(c, m) + 1), or c / max(eps, 1 - max(c, m)): non-decreasing in c (for c <= m the denominator is
    fixed; above m, c / (c + 1) and c / (1 - c) rise), and monotone in m and eps with the sign of c, so its exact range
    is at the corners. The kernel's denominator is within a relative 2^-24 of the exact one (one rounding; max is
    exact) and the divide adds ULP_DIV ulps: ULP_DIV + 2 ulps of the range cover both."""
    plain = InverseTonemap(*c) if inverse else Tonemap(*c)
    if not all(v.bounded for v in c):
        return plain
    eps = _fr(FSR2_TONEMAP_EPSILON)
    out = []
    for k in range(3):
        others = [c[j] for j in range(3) if j != k]
        ms = (max(Fraction(o.lo) for o in others), max(Fraction(o.hi) for o in others))
        x0, x1 = _fr(c[k])
        if inverse:
            def g(x, m, e):
                return x / max(e, 1 - max(x, m))
            lo = min(g(x0, m, e) for m in ms for e in eps)
            hi = max(g(x1, m, e) for m in ms for e in eps)
        else:
            ms = tuple(max(Fraction(0), m) for m in ms)
            lo = min(x0 / (max(x0, m) + 1) for m in ms)
            hi = max(x1 / (max(x1, m) + 1) for m in ms)
        t = _frac_interval(lo, hi, ULP_DIV + 2)
        out.append(_meet(Fraction(t.lo), Fraction(t.hi), plain[k]))
    return tuple(out)


def ClampLoad(px, py, ox, oy, sx, sy):
    rx, ry = px + ox, py + oy
    if ox < 0:
        rx = max(rx, 0)
    if ox > 0:
        rx = min(rx, sx - 1)
    if oy < 0:
        ry = max(ry, 0)
    if oy > 0:
        ry = min(ry, sy - 1)
    return rx, ry


def ClampUv(u, v, tw, th, rw, rh):
    lx, ly = u * float(tw), v * float(th)
    cx = vmax(HALF, vmin(lx, float(tw) - 0.5))
    cy = vmax(HALF, vmin(ly, float(th) - 0.5))
    return (cx / float(rw), cy / float(rh))


def IsOnScreen(x, y, sx, sy):
    return 0 <= x < sx and 0 <= y < sy


def ComputeAutoExposureFromLavg(Lavg):
    Lavg = vexp(Lavg)
    S, K, q = cv(100.0), cv(12.5), cv(0.65)
    ExposureISO100 = vlog2((Lavg * S) / K)
    Lmax = (cv(78.0) / (q * S)) * vpow2(ExposureISO100)
    return ONE / Lmax


def hr_positions(p, x, y):
    """ComputeHrPosFromLrPos: the candidate HR positions (more than one only when the floor is not decided)."""
    jx, jy = p.jitter
    fx = ((cv(float(x)) + 0.5 - jx) / float(p.render[0])) * float(p.display[0])
    fy = ((cv(float(y)) + 0.5 - jy) / float(p.render[1])) * float(p.display[1])
    return [(kx, ky) for kx, _ in floor_split(fx) for ky, _ in floor_split(fy)]


def GetViewSpaceDepth(p, d):
    return p.d2v[1] / (d - p.d2v[0])


def ComputeNdc(px, py, sx, sy):
    return ((cv(float(px)) / float(sx)) * 2.0 + -1.0, (cv(float(py)) / float(sy)) * -2.0 + 1.0)


def GetViewSpacePosition(p, vx, vy, sx, sy, d):
    Z = GetViewSpaceDepth(p, d)
    nx, ny = ComputeNdc(vx, vy, sx, sy)
    return (p.d2v[2] * nx * Z, p.d2v[3] * ny * Z, Z)


def GetMaxDistanceInMeters(p):
    return GetViewSpaceDepth(p, ZERO if p.reversed else ONE) * ONE


def PrepareRgb(rgb, exposure, pre):
    out = []
    for c in rgb:
        c = c / pre
        c = c * exposure
        out.append(clamp(c, ZERO, FSR2_FP16_MAX))
    return tuple(out)


def UnprepareRgb(p, rgb, exposure):
    return tuple((c / exposure) * p.pre_exposure for c in rgb)


def MinDividedByMax(v0, v1):
    m = vmax(v0, v1)
    c = ne(m, ZERO)
    if c is False:
        return ZERO
    r = vmin(v0, v1) / m if m.lo > 0 or m.hi < 0 else FULL
    if c is None:
        return hull(r, ZERO) if r.bounded else I(min(0.0, r.lo), max(0.0, r.hi))
    return r


# ---- sampling: the port's replacements for the hardware sampler, and FSR 2's Lanczos sampler ------------------------

def _bilinear_combos(img, u, v, w, h):
    """fsr2_bilinear: the texel position uv * size - 0.5 (size: the texture's), base = floor, frac = x - floor(x),
    coordinates clamped to the texture; FSR 2's Bilinear(Linear(c00, c10, fx), Linear(c01, c11, fx), fy) per
    channel. Returns one result per way the floors can go."""
    fx, fy = u * float(w) - 0.5, v * float(h) - 0.5
    out = []
    for bx, xr in floor_split(fx):
        tx = xr - float(bx)
        x0, x1 = min(max(bx, 0), w - 1), min(max(bx + 1, 0), w - 1)
        for by, yr in floor_split(fy):
            ty = yr - float(by)
            y0, y1 = min(max(by, 0), h - 1), min(max(by + 1, 0), h - 1)
            c00, c10, c01, c11 = img.at(x0, y0), img.at(x1, y0), img.at(x0, y1), img.at(x1, y1)
            r = []
            for k in range(len(c00)):
                a = lerp(c00[k], c10[k], tx)
                b = lerp(c01[k], c11[k], tx)
                r.append(lerp(a, b, ty))
            out.append(tuple(r))
    return out


def bilinear(img, u, v, w=None, h=None):
    combos = _bilinear_combos(img, u, v, w or img.w, h or img.h)
    r = combos[0]
    for c in combos[1:]:
        r = hull(r, c)
    return r


def Lanczos2ApproxSqNoClamp(x2):
    a = (cv(2.0) / cv(5.0)) * x2 - 1.0
    b = (cv(1.0) / cv(4.0)) * x2 - 1.0
    return ((cv(25.0) / cv(16.0)) * a * a - (cv(25.0) / cv(16.0) - 1.0)) * (b * b)


def Lanczos2ApproxSq(x2):
    return Lanczos2ApproxSqNoClamp(vmin(x2, cv(4.0)))


def Lanczos2ApproxNoClamp(x):
    return Lanczos2ApproxSqNoClamp(x * x)


def _lanczos1d(c0, c1, c2, c3, t):
    w0 = Lanczos2ApproxNoClamp(cv(-1.0) - t)
    w1 = Lanczos2ApproxNoClamp(cv(-0.0) - t)
    w2 = Lanczos2ApproxNoClamp(cv(1.0) - t)
    w3 = Lanczos2ApproxNoClamp(cv(2.0) - t)
    s = w0 + w1 + w2 + w3
    plain = tuple((w0 * c0[k] + w1 * c1[k] + w2 * c2[k] + w3 * c3[k]) / s for k in range(len(c0)))
    return tuple(wmean((w0, w1, w2, w3), (c0[k], c1[k], c2[k], c3[k]), plain[k]) for k in range(len(c0)))


def wmean(ws, cs, plain, extra=0):
    """A normalized weighted sum: the plain evaluation, narrowed by the whole-expression bound (fsr2_iv.v_wmean)."""
    r = v_wmean(ws, cs, extra)
    if r is None:
        return plain
    return I(max(r.lo, plain.lo), min(r.hi, plain.hi))


def lanczos_sample(img, u, v, w, h):
    """DeclareCustomTextureSample(.., Lanczos2Approx, DeclareCustomFetchBicubicSamples(..)): 4x4 texels around the
    sample (ClampCoord: clamped only in the offset's direction), separable approximate Lanczos 2, then deringing
    (clamp to the min / max of the four centre texels)."""
    fx = vmax(ZERO, vmin(cv(float(w)), u * float(w) - 0.5))
    fy = vmax(ZERO, vmin(cv(float(h)), v * float(h) - 0.5))
    res = None
    for bx, xr in floor_split(fx):
        tx = xr - float(bx)
        for by, yr in floor_split(fy):
            ty = yr - float(by)

            def tap(ox, oy):
                x, y = bx + ox, by + oy
                if ox < 0:
                    x = max(x, 0)
                if ox > 0:
                    x = min(x, w - 1)
                if oy < 0:
                    y = max(y, 0)
                if oy > 0:
                    y = min(y, h - 1)
                return img.at(x, y)

            rows = [_lanczos1d(tap(-1, oy), tap(0, oy), tap(1, oy), tap(2, oy), tx) for oy in (-1, 0, 1, 2)]
            col = _lanczos1d(rows[0], rows[1], rows[2], rows[3], ty)
            ring = (tap(0, 0), tap(1, 0), tap(0, 1), tap(1, 1))
            r = []
            for k in range(len(col)):
                lo = ring[0][k]
                hi = ring[0][k]
                for j in range(1, 4):
                    lo, hi = vmin(lo, ring[j][k]), vmax(hi, ring[j][k])
                r.append(clamp(col[k], lo, hi))
            r = tuple(r)
            res = r if res is None else hull(res, r)
    return res


def bilinear_sampling_data(u, v, w, h):
    """GetBilinearSamplingData: [(base x, base y, (w0, w1, w2, w3))] for each way the floors can go."""
    fx, fy = u * float(w) - 0.5, v * float(h) - 0.5
    out = []
    for bx, xr in floor_split(fx):
        tx = xr - float(bx)
        for by, yr in floor_split(fy):
            ty = yr - float(by)
            out.append((bx, by, ((ONE - tx) * (ONE - ty), tx * (ONE - ty), (ONE - tx) * ty, tx * ty)))
    return out


OFFSETS4 = ((0, 0), (1, 0), (0, 1), (1, 1))


# ---- state across frames --------------------------------------------------------------------------------------------

class State:
    """The scaler's own textures (FSR 2's internal resources, in FSR 2's formats). Two of each history resource:
    frame n reads [(n + 1) & 1] (the previous frame's) and writes [n & 1]."""

    def __init__(self, p):
        mw, mh = p.max_render
        dw, dh = p.display
        z2, z4 = (ZERO, ZERO), (ZERO,) * 4
        self.lock_status = [Img(dw, dh, z2), Img(dw, dh, z2)]          # RG16Float
        self.upscaled = [Img(dw, dh, z4), Img(dw, dh, z4)]             # RGBA32Float (the port's history)
        self.dilated_mv = [Img(mw, mh, z2), Img(mw, mh, z2)]           # RG16Float
        self.luma_history = [Img(dw, dh, z4), Img(dw, dh, z4)]         # RGBA8Unorm
        self.auto_exposure = [Img(1, 1, z2), Img(1, 1, z2)]            # RG32Float
        self.new_locks = Img(dw, dh, (ZERO,))                          # R8Unorm
        self.dilated_depth = Img(mw, mh, (ZERO,))                      # R32Float
        self.lock_luma = Img(mw, mh, (ZERO,))                          # R16Float
        self.prepared = Img(mw, mh, z4)                                # RGBA16Float
        self.dilated_reactive = Img(mw, mh, z2)                        # RG8Unorm
        self.shading = Img(*p.luma_mip, fill=(ZERO,))                  # R16Float (level 4 of the luminance pyramid)
        far = 0.0 if p.reversed else 1.0
        self.recon = Img(mw, mh, (I(far),))                            # uint buffer: asuint(depth), as the depth
        self.frames = 0


def Exposure(p, st):
    """The exposure the passes use: the auto exposure (this frame's), the app's exposure texture, or 1 (0 reads 1)."""
    if p.auto_exposure:
        e = st.auto_exposure[st.frames & 1].at(0, 0)[0]
    elif p.exposure is not None:
        e = p.exposure
    else:
        return ONE
    c = eq(e, ZERO)
    return sel(c, ONE, e)


# ---- luminance pyramid (ffx_fsr2_compute_luminance_pyramid.h, without SPD) ---------------------------------------

def mip_count(p):
    m = max(p.render)
    return min(m.bit_length() - 1, 12)


def level_size(p, k):
    return tuple((r + (2 << k) - 1) >> (k + 1) for r in p.render)


def SpdLoadSourceImage(p, color, tx, ty):
    rw, rh = p.render
    if not (tx < rw and ty < rh):
        return ZERO
    u = (cv(float(tx)) + 0.5 + p.jitter[0]) / float(rw)
    v = (cv(float(ty)) + 0.5 + p.jitter[1]) / float(rh)
    u, v = ClampUv(u, v, rw, rh, p.max_render[0], p.max_render[1])
    c = bilinear(color, u, v, p.max_render[0], p.max_render[1])
    r, g, b = c[0] / p.pre_exposure, c[1] / p.pre_exposure, c[2] / p.pre_exposure
    return vlog(vmax(FSR2_EPSILON, RGBToLuma(r, g, b)))


def SpdReduce4(v0, v1, v2, v3):
    return (v0 + v1 + v2 + v3) * 0.25


def pass_pyramid(p, st, color):
    n = mip_count(p)
    prev = None
    for k in range(n):
        w, h = level_size(p, k)
        lvl = Img(w, h, ZERO)
        for y in range(h):
            for x in range(w):
                if k == 0:
                    t = [SpdLoadSourceImage(p, color, 2 * x + dx, 2 * y + dy) for dx, dy in OFFSETS4]
                else:
                    t = [prev.px[2 * y + dy][2 * x + dx] if 2 * x + dx < prev.w and 2 * y + dy < prev.h else ZERO
                         for dx, dy in OFFSETS4]
                v = SpdReduce4(*t)
                lvl.px[y][x] = v
                if k == LUMA_MIP_LEVEL and x < p.luma_mip[0] and y < p.luma_mip[1]:
                    st.shading.px[y][x] = (store_half(v),)
                if k == n - 1 and x == 0 and y == 0:
                    prv = st.auto_exposure[(st.frames + 1) & 1].at(0, 0)[1]
                    result = v
                    c = lt(prv, resetAutoExposureAverageSmoothing)
                    smooth = (lambda: lerp(prv, result, ONE - vexp(-p.delta_time * ONE)))
                    if c is True:
                        result = smooth()
                    elif c is None:
                        result = hull(result, smooth())
                    st.auto_exposure[st.frames & 1].px[0][0] = (ComputeAutoExposureFromLavg(result), result)
        prev = lvl
    return prev


# ---- reconstruct and dilate (ffx_fsr2_reconstruct_dilated_velocity_and_previous_depth.h) --------------------------

NEAREST_OFFSETS = ((0, 0), (1, 0), (0, 1), (0, -1), (-1, 0), (-1, 1), (1, 1), (-1, -1), (1, -1))


def LoadInputMotionVector(p, motion, x, y):
    m = motion.at(x, y)
    u, v = m[0] * p.mv_scale[0], m[1] * p.mv_scale[1]
    if p.jittered:
        u, v = u - p.mv_cancel[0], v - p.mv_cancel[1]
    return (u, v)


def load_mv_at(p, motion, positions):
    r = None
    for x, y in positions:
        m = LoadInputMotionVector(p, motion, x, y)
        r = m if r is None else hull(r, m)
    return r


def FindNearestDepth(p, depth, x, y):
    rw, rh = p.render
    nd, nx, ny = depth.at(x, y)[0], x, y
    for ox, oy in NEAREST_OFFSETS[1:]:
        px, py = x + ox, y + oy
        if IsOnScreen(px, py, rw, rh):
            d = depth.at(px, py)[0]
            c = gt(d, nd) if p.reversed else lt(d, nd)
            if c is None:
                raise Unbounded("depth comparison")   # input depths are exact: never
            if c:
                nd, nx, ny = d, px, py
    return nd, nx, ny


def _merge_store_sets(outcomes):
    """outcomes: one dict per way the decisions can go, target -> True (stored) / None (maybe). A target is stored
    for sure when every outcome stores it for sure."""
    keys = set()
    for o in outcomes:
        keys |= set(o)
    out = {}
    for t in keys:
        sure = all(o.get(t) is True for o in outcomes)
        out[t] = True if sure else None
    return out


def ReconstructPrevDepth(p, x, y, mv):
    rw, rh = p.render
    c = gt(len2(mv[0] * float(p.display[0]), mv[1] * float(p.display[1])), cv(0.1))
    variants = [mv] if c is True else [(ZERO, ZERO)] if c is False else [mv, (ZERO, ZERO)]
    outcomes = []
    for m in variants:
        u = (cv(float(x)) + 0.5) / float(rw) + m[0]
        v = (cv(float(y)) + 0.5) / float(rh) + m[1]
        for bx, by, wts in bilinear_sampling_data(u, v, rw, rh):
            o = {}
            for (ox, oy), wt in zip(OFFSETS4, wts):
                c = gt(wt, fReconstructedDepthBilinearWeightThreshold)
                if c is False:
                    continue
                sx, sy = bx + ox, by + oy
                if IsOnScreen(sx, sy, rw, rh):
                    o[(sx, sy)] = c
            outcomes.append(o)
    return _merge_store_sets(outcomes)


def ComputeLockInputLuma(p, st, color, x, y):
    c = color.at(x, y)
    rgb = [vmax(ZERO, c[k]) for k in range(3)]
    rgb = [v / p.pre_exposure for v in rgb]
    e = Exposure(p, st)
    rgb = [v * e for v in rgb]
    if p.hdr:
        rgb = Tonemap(*rgb)
    return fsr2_pow(RGBToPerceivedLuma(*rgb), cv(1.0) / cv(6.0))


def pass_reconstruct(p, st, color, depth, motion):
    rw, rh = p.render
    cur = st.frames & 1
    stores = {}
    for y in range(rh):
        for x in range(rw):
            nd, nx, ny = FindNearestDepth(p, depth, x, y)
            pos = hr_positions(p, nx, ny) if p.display_mvs else [(nx, ny)]
            mv = load_mv_at(p, motion, pos)
            st.dilated_depth.px[y][x] = (nd,)
            st.dilated_mv[cur].px[y][x] = (store_half(mv[0]), store_half(mv[1]))
            for t, c in ReconstructPrevDepth(p, x, y, mv).items():
                stores.setdefault(t, []).append((nd, c))
            st.lock_luma.px[y][x] = (store_half(ComputeLockInputLuma(p, st, color, x, y)),)
    # the buffer holds farZ (the lock pass of the previous frame, or the clear when the scaler was made); InterlockedMin
    # (InterlockedMax with reversed depth) of asuint(depth) is the min (max) of the depths, all positive
    for (sx, sy), lst in stores.items():
        far = st.recon.at(sx, sy)[0]
        sure = [d for d, c in lst if c is True]
        if p.reversed:
            lo = max([far.lo] + [d.lo for d in sure])
            hi = max([far.hi] + [d.hi for d, _ in lst])
        else:
            lo = min([far.lo] + [d.lo for d, _ in lst])
            hi = min([far.hi] + [d.hi for d in sure])
        st.recon.px[sy][sx] = (I(lo, hi),)


# ---- depth clip (ffx_fsr2_depth_clip.h) ----------------------------------------------------------------------------

def same_value(a, b):
    """Two values the kernel holds bit for bit (exact reads of the same stored number)."""
    return a.point and b.point and a.lo == b.lo


def ComputeDepthClip(p, u, v, fCurrentDepthSample):
    rw, rh = p.render
    fCurrentDepthViewSpace = GetViewSpaceDepth(p, fCurrentDepthSample)
    results = None
    for bx, by, wts in bilinear_sampling_data(u, v, rw, rh):
        states = [(ZERO, ZERO)]   # (fDepth, fWeightSum) for each way the decisions can go
        for (ox, oy), fWeight in zip(OFFSETS4, wts):
            sx, sy = bx + ox, by + oy
            if not IsOnScreen(sx, sy, rw, rh):
                continue
            cw = gt(fWeight, fReconstructedDepthBilinearWeightThreshold)
            if cw is False:
                continue
            fPrevDepthSample = st_recon.at(sx, sy)[0]
            fPrevNearestDepthViewSpace = GetViewSpaceDepth(p, fPrevDepthSample)
            if same_value(fPrevDepthSample, fCurrentDepthSample):
                # the same function of the same float bits: the same result, so the difference is 0
                fDepthDiff = ZERO
            else:
                fDepthDiff = fCurrentDepthViewSpace - fPrevNearestDepthViewSpace
            cd = gt(fDepthDiff, ZERO)
            c = b_and(cw, cd)
            if c is False:
                continue

            def add(state):
                fDepth, fWeightSum = state
                if p.reversed:
                    fPlaneDepth = vmin(fPrevDepthSample, fCurrentDepthSample)
                else:
                    fPlaneDepth = vmax(fPrevDepthSample, fCurrentDepthSample)
                cx, cy = int(rw * 0.5), int(rh * 0.5)
                fCenter = GetViewSpacePosition(p, cx, cy, rw, rh, fPlaneDepth)
                fCorner = GetViewSpacePosition(p, 0, 0, rw, rh, fPlaneDepth)
                fHalfViewportWidth = len2(cv(float(rw)), cv(float(rh)))
                fDepthThreshold = vmax(fCurrentDepthViewSpace, fPrevNearestDepthViewSpace)
                Ksep = cv(1.37e-05)
                Kfov = len3(*fCorner) / len3(*fCenter)
                fRequiredDepthSeparation = Ksep * Kfov * fHalfViewportWidth * fDepthThreshold
                fResolutionFactor = saturate(len2(cv(float(rw)), cv(float(rh))) / len2(cv(1920.0), cv(1080.0)))
                fPower = lerp(ONE, cv(3.0), fResolutionFactor)
                dpos = I(max(fDepthDiff.lo, 2.0 ** -149), fDepthDiff.hi)   # this branch: fDepthDiff > 0
                fDepth = fDepth + fsr2_pow(saturate(fRequiredDepthSeparation / dpos), fPower) * fWeight
                fWeightSum = fWeightSum + fWeight
                return (fDepth, fWeightSum)

            nxt = []
            for s in states:
                if c is True:
                    nxt.append(add(s))
                else:
                    nxt += [s, add(s)]
            states = nxt
            if len(states) > 64:
                raise Unbounded("depth clip decisions")
        for fDepth, fWeightSum in states:
            cs = gt(fWeightSum, ZERO)
            r1 = (lambda: saturate(ONE - fDepth / fWeightSum)) if cs is not False else None
            r = r1() if cs is True else ZERO if cs is False else hull(r1(), ZERO)
            results = r if results is None else hull(results, r)
    return results


def ComputeMotionDivergence(p, motion, px, py, sx, sy):
    minconvergence = ONE
    mvn = LoadInputMotionVector(p, motion, px, py)
    fNucleusVelocityLr = len2(mvn[0] * float(p.render[0]), mvn[1] * float(p.render[1]))
    fMaxVelocityUv = len2(*mvn)
    c = gt(fNucleusVelocityLr, cv(1e-02))
    if c is False:
        return saturate(ONE - minconvergence) * saturate(fMaxVelocityUv / cv(0.01))

    def loop():
        mc, fmax = minconvergence, fMaxVelocityUv
        for oy in (-1, 0, 1):
            for ox in (-1, 0, 1):
                qx, qy = ClampLoad(px, py, ox, oy, sx, sy)
                mv = LoadInputMotionVector(p, motion, qx, qy)
                fVelocityUv = len2(*mv)
                fmax = vmax(fVelocityUv, fmax)
                fVelocityUv = vmax(fVelocityUv, fmax)
                d = (mv[0] / fVelocityUv) * (mvn[0] / fVelocityUv) + (mv[1] / fVelocityUv) * (mvn[1] / fVelocityUv)
                mc = vmin(mc, d)
        return saturate(ONE - mc) * saturate(fmax / cv(0.01))

    a = loop()
    if c is None:
        return hull(a, saturate(ONE - minconvergence) * saturate(fMaxVelocityUv / cv(0.01)))
    return a


def ComputeDepthDivergence(p, st, x, y):
    rw, rh = p.render
    fMaxDistInMeters = GetMaxDistanceInMeters(p)
    far = ZERO if p.reversed else ONE
    fDepthMax, fDepthMin = ZERO, fMaxDistInMeters
    found = False
    for oy in (-1, 0, 1):
        for ox in (-1, 0, 1):
            sx, sy = x + ox, y + oy
            on = IsOnScreen(sx, sy, rw, rh)
            raw = st.dilated_depth.load0(sx, sy, 1)[0]
            fDepth = (GetViewSpaceDepth(p, raw) * ONE) * (ONE if on else ZERO)
            if on and same_value(raw, far):
                e = True        # the same function of the same bits as fMaxDistInMeters
            else:
                e = eq(fMaxDistInMeters, fDepth)
            found = b_or(found, e)
            fDepthMin = vmin(fDepthMin, fDepth)
            fDepthMax = vmax(fDepthMax, fDepth)
    base = ONE - fDepthMin / fDepthMax
    return base * sel(found, ZERO, ONE) if found is not None else hull(base * ZERO, base * ONE)


def ComputeTemporalMotionDivergence(p, st, x, y):
    rw, rh = p.render
    cur, prv = st.frames & 1, (st.frames + 1) & 1
    u, v = (cv(float(x)) + 0.5) / float(rw), (cv(float(y)) + 0.5) / float(rh)
    mv = st.dilated_mv[cur].at(x, y)
    ru_, rv_ = ClampUv(u + mv[0], v + mv[1], rw, rh, p.max_render[0], p.max_render[1])
    pmv = bilinear(st.dilated_mv[prv], ru_, rv_)
    fPxDistance = len2(mv[0] * float(p.display[0]), mv[1] * float(p.display[1]))
    c = gt(fPxDistance, ONE)
    if c is False:
        return ZERO
    a = lerp(ZERO, ONE - saturate(len2(*pmv) / len2(*mv)), saturate(fsr2_pow(fPxDistance / cv(20.0), cv(3.0))))
    return a if c is True else hull(a, ZERO)


def PreProcessReactiveMasks(p, color, reactive, x, y, fMotionDivergence):
    """MetalFX has no transparency-and-composition mask: its terms (+ 0 in the sum, max with pow(0, power) = 0 on a
    value >= 0) drop out, and the second channel stays the motion divergence."""
    rw, rh = p.render
    ref = color.at(x, y)[:3]
    fReactiveFactor = (ZERO, fMotionDivergence)
    fMasksSum = ZERO
    samples = []
    for oy in (-1, 0, 1):
        for ox in (-1, 0, 1):
            qx, qy = ClampLoad(x, y, ox, oy, rw, rh)
            cs = color.at(qx, qy)[:3]
            rs = reactive.at(qx, qy)[0] if reactive is not None else ZERO
            samples.append((cs, rs))
            fMasksSum = fMasksSum + rs
    c = gt(fMasksSum, ZERO)
    if c is False:
        return fReactiveFactor

    def loop():
        f0 = fReactiveFactor[0]
        for cs, rs in samples:
            dd_ref = ref[0] * ref[0] + ref[1] * ref[1] + ref[2] * ref[2]
            dd_c = cs[0] * cs[0] + cs[1] * cs[1] + cs[2] * cs[2]
            fMaxLenSq = vmax(dd_ref, dd_c)
            fSimilarity = (ref[0] * cs[0] + ref[1] * cs[1] + ref[2] * cs[2]) / fMaxLenSq
            fSimilarityPower = ONE + (cv(6.0) - fSimilarity * cv(6.0))
            f0 = vmax(f0, fsr2_pow(rs, fSimilarityPower))
        return (f0, fReactiveFactor[1])

    a = loop()
    return a if c is True else hull(a, fReactiveFactor)


def EvaluateSurface(p, x, y):
    d0 = GetViewSpaceDepth(p, st_recon.load0(x, y - 1, 1)[0])
    d1 = GetViewSpaceDepth(p, st_recon.load0(x, y, 1)[0])
    d2 = GetViewSpaceDepth(p, st_recon.load0(x, y + 1, 1)[0])
    c = b_and(gt(d0 - d1, d1 * cv(0.01)), gt(d1 - d2, d2 * cv(0.01)))
    return ONE - as_float(c)


st_recon = None   # set by pass_depth_clip: the reconstructed depth this frame's passes read


def pass_depth_clip(p, st, color, motion, reactive):
    global st_recon
    st_recon = st.recon
    rw, rh = p.render
    cur = st.frames & 1
    e = Exposure(p, st)
    for y in range(rh):
        for x in range(rw):
            u, v = (cv(float(x)) + 0.5) / float(rw), (cv(float(y)) + 0.5) / float(rh)
            mv = st.dilated_mv[cur].at(x, y)
            c = gt(len2(mv[0] * float(p.display[0]), mv[1] * float(p.display[1])), cv(0.01))
            mvs = [mv] if c is True else [(ZERO, ZERO)] if c is False else [mv, (ZERO, ZERO)]
            fDilatedDepth = st.dilated_depth.at(x, y)[0]
            dc = None
            for m in mvs:
                r = ComputeDepthClip(p, u + m[0], v + m[1], fDilatedDepth) * EvaluateSurface(p, x, y)
                dc = r if dc is None else hull(dc, r)
            rgb = tuple(vmax(ZERO, color.at(x, y)[k]) for k in range(3))
            rgb = PrepareRgb(rgb, e, p.pre_exposure)
            ycocg = RGBToYCoCg(*rgb)
            st.prepared.px[y][x] = tuple(store_half(v_) for v_ in ycocg + (dc,))
            if p.display_mvs:
                md = None
                for hx, hy in hr_positions(p, x, y):
                    r = ComputeMotionDivergence(p, motion, hx, hy, rw, rh)
                    md = r if md is None else hull(md, r)
            else:
                md = ComputeMotionDivergence(p, motion, x, y, rw, rh)
            tmd = saturate(ComputeTemporalMotionDivergence(p, st, x, y) - ComputeDepthDivergence(p, st, x, y))
            f = PreProcessReactiveMasks(p, color, reactive, x, y, vmax(tmd, md))
            st.dilated_reactive.px[y][x] = (store_unorm(f[0]), store_unorm(f[1]))


# ---- lock (ffx_fsr2_lock.h) ----------------------------------------------------------------------------------------

REJECTION_MASKS = ((1 << 0) | (1 << 1) | (1 << 3) | (1 << 4), (1 << 1) | (1 << 2) | (1 << 4) | (1 << 5),
                   (1 << 3) | (1 << 4) | (1 << 6) | (1 << 7), (1 << 4) | (1 << 5) | (1 << 7) | (1 << 8))


def ComputeThinFeatureConfidence(p, st, x, y):
    """True, False, or None when the decisions it takes are not settled."""
    rw, rh = p.render
    fNucleus = st.lock_luma.at(x, y)[0]
    similar_threshold = cv(1.05)
    states = [(1 << 4, FSR2_FLT_MAX, ZERO)]   # (mask, dissimilarLumaMin, dissimilarLumaMax)
    idx = 0
    for oy in (-1, 0, 1):
        for ox in (-1, 0, 1):
            if ox == 0 and oy == 0:
                idx += 1
                continue
            qx, qy = ClampLoad(x, y, ox, oy, rw, rh)
            sampleLuma = st.lock_luma.at(qx, qy)[0]
            difference = vmax(sampleLuma, fNucleus) / vmin(sampleLuma, fNucleus)
            c = b_and(gt(difference, ZERO), lt(difference, similar_threshold)) if difference.bounded else None
            nxt = []
            for mask, dmin, dmax in states:
                if c is not False:
                    nxt.append((mask | (1 << idx), dmin, dmax))
                if c is not True:
                    nxt.append((mask, vmin(dmin, sampleLuma), vmax(dmax, sampleLuma)))
            states = nxt
            if len(states) > 64:
                return None
            idx += 1
    results = set()
    for mask, dmin, dmax in states:
        isRidge = b_or(gt(fNucleus, dmax), lt(fNucleus, dmin))
        rejected = any((mask & m) == m for m in REJECTION_MASKS)
        if isRidge is False:
            results.add(False)
        elif rejected:
            results.add(False)
        elif isRidge is True:
            results.add(True)
        else:
            results |= {True, False}
    return results.pop() if len(results) == 1 else None


def pass_lock(p, st):
    rw, rh = p.render
    for y in range(rh):
        for x in range(rw):
            c = ComputeThinFeatureConfidence(p, st, x, y)
            if c is not False:
                pos = hr_positions(p, x, y)
                sure = c is True and len(pos) == 1
                for hx, hy in pos:
                    old = st.new_locks.at(hx, hy)[0]
                    st.new_locks.px[hy][hx] = (ONE,) if sure else (hull(old, ONE),)
    # ClearResourcesForNextFrame: the reconstructed depth back to farZ
    far = I(0.0 if p.reversed else 1.0)
    for y in range(rh):
        for x in range(rw):
            st.recon.px[y][x] = (far,)


# ---- accumulate (ffx_fsr2_accumulate.h, ffx_fsr2_upsample.h, ffx_fsr2_reproject.h,
#      ffx_fsr2_postprocess_lock_status.h) ---------------------------------------------------------------------------

def bil_chan(img, u, v, chans, w=None, h=None):
    """The bilinear sample of some channels (each channel is computed on its own, as in the kernel)."""
    sub = Img(img.w, img.h, px=[[tuple(t[k] for k in chans) for t in row] for row in img.px]) if chans else img
    return bilinear(sub, u, v, w, h)


def IsUvInside(u, v):
    return b_and(b_and(ge(u, ZERO), le(u, ONE)), b_and(ge(v, ZERO), le(v, ONE)))


def GetShadingChangeLuma(p, st, u, v):
    iw, ih = int(p.render[0] / 32), int(p.render[1] / 32)     # RenderSize() / float(2 << LumaMipLevelToUse())
    u, v = ClampUv(u, v, iw, ih, p.luma_mip[0], p.luma_mip[1])
    s = bilinear(st.shading, u, v)[0]
    return fsr2_pow(Exposure(p, st) * vexp(s), cv(1.0) / cv(6.0))


def UpdateLockStatus(p, st, prm, fReactiveFactor, NewLock, lock):
    fShadingChangeLuma = GetShadingChangeLuma(p, st, *prm["fHrUv"])
    life, ly = lock
    ly = sel(eq(ly, ZERO), fShadingChangeLuma, ly)
    fPreviousShadingChangeLuma = ly
    fLuminanceDiff = ONE - MinDividedByMax(fPreviousShadingChangeLuma, fShadingChangeLuma)
    outs = []
    if NewLock is not False:
        outs.append((sel(ne(life, ZERO), cv(2.0), ONE), fShadingChangeLuma))
    if NewLock is not True:
        c1 = le(life, ONE)
        if c1 is not False:
            outs.append((life, lerp(ly, fShadingChangeLuma, HALF)))
        if c1 is not True:
            c2 = gt(fLuminanceDiff, cv(0.1))
            if c2 is not False:
                outs.append((ZERO, ly))
            if c2 is not True:
                outs.append((life, ly))
    life, ly = outs[0]
    for o in outs[1:]:
        life, ly = hull((life, ly), o)
    fReactiveFactor = vmax(fReactiveFactor, saturate((fLuminanceDiff - cv(0.1)) * cv(10.0)))
    life = life * (ONE - fReactiveFactor)
    life = life * saturate(ONE - prm["fAccumulationMask"])
    life = life * as_float(lt(prm["fDepthClipFactor"], cv(0.1)))
    fLifetimeContribution = saturate(life - ONE)
    fShadingChangeContribution = saturate(MinDividedByMax(ly, fShadingChangeLuma))
    contrib = saturate(saturate(fLifetimeContribution * cv(4.0)) * fShadingChangeContribution)
    return fReactiveFactor, (life, ly), contrib, fLuminanceDiff


class Box:
    __slots__ = ("center", "vec", "mn", "mx", "w")


def ComputeMaxKernelWeight(p):
    fKernelWeight = ONE + (ONE / p.downscale[0] - ONE) * ONE
    return vmin(cv(1.99), fKernelWeight)


def ComputeUpsampledColorAndWeight(p, st, x, y, prm, fReactiveFactor):
    dx, dy = cv(float(x)) + 0.5, cv(float(y)) + 0.5
    sx, sy = dx * p.downscale[0], dy * p.downscale[1]
    results = []
    for ix, _ in floor_split(sx):
        for iy, _ in floor_split(sy):
            ux, uy = (cv(float(ix)) + 0.5) - p.jitter[0], (cv(float(iy)) + 0.5) - p.jitter[1]
            for fc in ([gt(ux, sx)] if gt(ux, sx) is not None else [True, False]):
                for fr in ([gt(uy, sy)] if gt(uy, sy) is not None else [True, False]):
                    results.append(_upsample(p, st, ix, iy, ux, uy, sx, sy, fc, fr, prm, fReactiveFactor))
    r = results[0]
    for o in results[1:]:
        up = Up(hull(r[0], o[0]))
        up.ycc = ycc_hull(r[0].ycc, o[0].ycc)
        r = (up, _box_hull(r[1], o[1]))
    return r


class Up(tuple):
    """An upsampled colour and weight (YCoCg, w), with its colour as a Ycc."""
    ycc = None


def _box_hull(a, b):
    c = Box()
    for f in Box.__slots__:
        setattr(c, f, hull(getattr(a, f), getattr(b, f)))
    return c


def _upsample(p, st, ix, iy, ux, uy, sx, sy, bFlipCol, bFlipRow, prm, fReactiveFactor):
    rw, rh = p.render
    otx, oty = (-2 if bFlipCol else -1), (-2 if bFlipRow else -1)
    samples = {}
    for row in range(3):
        for col in range(3):
            cr = (3 - col if bFlipCol else col, 3 - row if bFlipRow else row)
            qx, qy = ix + otx + cr[0], iy + oty + cr[1]       # ClampLoad with offset (0, 0): unclamped
            samples[(row, col)] = st.prepared.load0(qx, qy, 4)[:3]
    acc = [ZERO, ZERO, ZERO, ZERO]
    bx, by = ux - sx, uy - sy
    fKernelReactiveFactor = vmax(fReactiveFactor, ONE if prm["bIsNewSample"] else ZERO)
    fKernelBiasMax = ComputeMaxKernelWeight(p) * (ONE - fKernelReactiveFactor)
    fKernelBiasMin = vmax(ONE, (ONE + fKernelBiasMax) * cv(0.3))
    fKernelBiasFactor = vmax(ZERO, vmax(cv(0.25) * prm["fDepthClipFactor"], fKernelReactiveFactor))
    fKernelBias = lerp(fKernelBiasMax, fKernelBiasMin, fKernelBiasFactor)
    fRectificationCurveBias = lerp(cv(-2.0), cv(-3.0), saturate(prm["fHrVelocity"] / cv(50.0)))
    box = Box()
    sw, bws, ss = [], [], []
    for row in range(3):
        for col in range(3):
            cr = (3 - col if bFlipCol else col, 3 - row if bFlipRow else row)
            ox, oy = cv(float(otx)) + float(cr[0]), cv(float(oty)) + float(cr[1])
            offx, offy = bx + ox, by + oy
            qx, qy = ix + otx + cr[0], iy + oty + cr[1]
            on = ONE if IsOnScreen(qx, qy, rw, rh) else ZERO
            bsx, bsy = offx * fKernelBias, offy * fKernelBias
            fSampleWeight = on * Lanczos2ApproxSq(bsx * bsx + bsy * bsy)
            s = samples[(row, col)]
            sw.append(fSampleWeight)
            ss.append(s)
            acc = [acc[0] + s[0] * fSampleWeight, acc[1] + s[1] * fSampleWeight, acc[2] + s[2] * fSampleWeight,
                   acc[3] + fSampleWeight]
            fBoxSampleWeight = vexp(fRectificationCurveBias * (offx * offx + offy * offy))
            bws.append(fBoxSampleWeight)
            ws = tuple(c * fBoxSampleWeight for c in s)
            if row == 0 and col == 0:
                box.mn, box.mx = s, s
                box.center = ws
                box.vec = tuple(s[k] * ws[k] for k in range(3))
                box.w = fBoxSampleWeight
            else:
                box.mn = tuple(vmin(box.mn[k], s[k]) for k in range(3))
                box.mx = tuple(vmax(box.mx[k], s[k]) for k in range(3))
                box.center = tuple(box.center[k] + ws[k] for k in range(3))
                box.vec = tuple(box.vec[k] + s[k] * ws[k] for k in range(3))
                box.w = box.w + fBoxSampleWeight
    # RectificationBoxComputeVarianceBoxData
    bw_ok = gt(vabs(box.w), FSR2_EPSILON)
    box.w = sel(bw_ok, box.w, ONE)
    center = tuple(c / box.w for c in box.center)
    vec = tuple(c / box.w for c in box.vec)
    if bw_ok is True:
        center = tuple(wmean(bws, [t[k] for t in ss], center[k]) for k in range(3))
        vec = tuple(wmean(bws, [vsq(t[k]) for t in ss], vec[k], extra=1) for k in range(3))
    box.center, box.vec = center, vec
    box.vec = tuple(vsqrt(vabs(box.vec[k] - box.center[k] * box.center[k])) for k in range(3))
    w = acc[3] * as_float(gt(acc[3], FSR2_EPSILON))
    c = gt(w, FSR2_EPSILON)

    def norm():
        xyz = tuple(wmean(sw, [t[k] for t in ss], acc[k] / w) for k in range(3))
        return tuple(clamp(xyz[k], box.mn[k], box.mx[k]) for k in range(3)) + (w * fUpsampleLanczosWeightScale,), xyz

    plain = (acc[0], acc[1], acc[2], w)
    if c is True:
        o, xyz = norm()
        out = Up(o)
        out.ycc = _upsample_ycc(sw, ss, xyz, box, o)
    else:
        out = Up(plain if c is False else hull(norm()[0], plain))
        out.ycc = Ycc(out[:3])
    return out, box


def _upsample_ycc(sw, ss, xyz, box, o):
    """The upsampled colour as a Ycc, when the deringing clamp leaves it alone: the exact weighted mean of YCoCg
    samples is RGBToYCoCg of the exact weighted mean of their RGB (both linear, the same weights), and the kernel's
    mean is within v_wmean's float error (and the divide's ULP_DIV ulps) of the exact one."""
    plain = Ycc(o[:3])
    if not all(le(box.mn[k], xyz[k]) is True and le(xyz[k], box.mx[k]) is True for k in range(3)):
        return plain
    if not all(v.bounded for t in ss for v in t):
        return plain
    err = []
    for k in range(3):
        r = v_wmean_parts(sw, [t[k] for t in ss])
        if r is None:
            return plain
        lo, hi, f = r
        err.append(f + 2 * ULP_DIV * _ulp_hi(max(abs(lo - f), abs(hi + f))))
    W = [_fr(v) for v in sw]
    pts = []
    for y, co, cg in ss:
        (y0, y1), (o0, o1), (g0, g1) = _fr(y), _fr(co), _fr(cg)
        pts.append(((y0 + o0 - g1, y1 + o1 - g0), (y0 + g0, y1 + g1), (y0 - o1 - g1, y1 - o0 - g0)))
    rgb = tuple(wmean_exact(W, [q[j] for q in pts]) for j in range(3))
    return Ycc(o[:3], rgb, tuple(err))


def vsq(c):
    """The range of c^2 (exact) over the interval c: the value of a c * (c * w) term."""
    lo = 0.0 if c.lo <= 0.0 <= c.hi else min(c.lo * c.lo, c.hi * c.hi)
    hi = max(c.lo * c.lo, c.hi * c.hi)
    return I(math.nextafter(lo, -INF) if lo > 0 else 0.0, math.nextafter(hi, INF))


def ComputeLumaInstabilityFactor(p, st, prm, box, fThisFrameReactiveFactor, fLuminanceDiff):
    """FSR 2's luma instability, in 8-bit code units. FSR 2 rounds the luma to k/255 and compares float differences of
    such values against 1/255, which is a rounding tie whenever two codes differ by one; this port keeps the codes as
    integers (the history texture is RGBA8Unorm, read back as rint(v * 255)), so the same tests are exact."""
    prv = (st.frames + 1) & 1
    cur = box.center[0]
    if p.hdr:
        cur = cur / (ONE + vmax(ZERO, cur))
    cur = rint(cur * cv(255.0))
    b = b_and(lt(vmax(vmax(prm["fDepthClipFactor"], prm["fAccumulationMask"]), fLuminanceDiff), cv(0.1)),
              b_not(prm["bIsNewSample"]))
    zero4 = (ZERO,) * 4
    hist = sel(b, bilinear(st.luma_history[prv], *prm["fReprojectedHrUv"]), zero4) if b is not False else zero4
    inst = ZERO
    d0 = cur - hist[0]
    fMin = vabs(d0)
    c = ge(fMin, ONE)
    if c is not False:
        for i in (1, 2, 3):
            d1 = cur - hist[i]
            s = eq(sign(d0), sign(d1))
            if s is False:
                continue
            fMin = sel(s, vmin(fMin, vabs(d1) * ONE), fMin)
        fBoxSizeFactor = fsr2_pow(saturate(box.vec[0] / cv(0.1)), cv(6.0))
        li = as_float(ne(fMin, vabs(d0))) * fBoxSizeFactor
        li = as_float(gt(li, ONE / cv(255.0)))
        li = li * (ONE - vmax(prm["fAccumulationMask"], fsr2_pow(fThisFrameReactiveFactor, cv(1.0) / cv(6.0))))
        inst = li if c is True else hull(li, ZERO)
    newh = (cur, hist[0], hist[1], hist[2])
    # FSR 2 shifts the history first: its fCurrentFrameLumaHistory[N_MINUS_4] is then the old [N_MINUS_3]
    return inst * as_float(ne(newh[3], ZERO)), newh


def store_code(x):
    """An RGBA8Unorm store of x / 255 (x in code units): the codes it can leave."""
    a, b = unorm_codes(x / cv(255.0))
    return I(float(a), float(b))


def ComputeBaseAccumulationWeight(prm, fThisFrameReactiveFactor, bInMotionLastFrame, fUpsampledWeight):
    e = ONE if prm["bIsExistingSample"] else ZERO
    base = fMaxAccumulationLanczosWeight * e * (ONE - fThisFrameReactiveFactor) * (ONE - prm["fDepthClipFactor"])
    v = prm["fHrVelocity"]
    base = vmin(base, lerp(base, fUpsampledWeight * cv(10.0), vmax(as_float(bInMotionLastFrame),
                                                                    saturate(v * cv(10.0)))))
    base = vmin(base, lerp(base, fUpsampledWeight, saturate(v / cv(20.0))))
    return base


def RectifyHistory(p, prm, box, hist, acc, fLockContributionThisFrame, fLumaInstabilityFactor):
    fScaleFactorInfluence = vmin(cv(20.0), fsr2_pow(ONE / vabs(p.downscale[0] * p.downscale[1]), cv(3.0)))
    fVecolityFactor = saturate(prm["fHrVelocity"] / cv(20.0))
    fBoxScaleT = vmax(prm["fDepthClipFactor"], vmax(prm["fAccumulationMask"], fVecolityFactor))
    fBoxScale = lerp(fScaleFactorInfluence, ONE, fBoxScaleT)
    sv = tuple(box.vec[k] * fBoxScale for k in range(3))
    bmin = tuple(box.center[k] - sv[k] for k in range(3))
    bmax = tuple(box.center[k] + sv[k] for k in range(3))
    bmin = tuple(vmax(box.mn[k], bmin[k]) for k in range(3))
    bmax = tuple(vmin(box.mx[k], bmax[k]) for k in range(3))
    c = False
    for k in range(3):
        c = b_or(c, b_or(gt(bmin[k], hist[k]), gt(hist[k], bmax[k])))
    if c is False:
        return hist, acc
    clamped = tuple(clamp(hist[k], bmin[k], bmax[k]) for k in range(3))
    contrib = vmax(fLumaInstabilityFactor, fLockContributionThisFrame)
    fReactiveContribution = ONE - fsr2_pow(prm["fDilatedReactiveFactor"], cv(1.0) / cv(2.0))
    contrib = contrib * fReactiveContribution
    t = saturate(contrib)
    h2 = tuple(lerp(clamped[k], hist[k], t) for k in range(3))
    a2 = lerp(vmin(acc, cv(0.1)), acc, t)
    if c is True:
        return h2, a2
    return hull(h2, hist), hull(a2, acc)


def AccumulateColor(p, hy, acc, up):
    """hy: the history colour (a Ycc); returns the accumulated RGB."""
    acc = vmax(FSR2_EPSILON, acc + up[3])
    uy = up.ycc
    if p.hdr:
        uy = ycc_from_rgb(tonemap_rgb(ycc_to_rgb(uy)))
        hy = ycc_from_rgb(tonemap_rgb(ycc_to_rgb(hy)))
    alpha = up[3] / acc
    hist = ycc_to_rgb(ycc_lerp(hy, uy, alpha))
    if p.hdr:
        hist = tonemap_rgb(hist, inverse=True)
    return hist


def ComputeTemporalReactiveFactor(prm, f):
    v = prm["fHrVelocity"]
    f = vmin(cv(0.99), f)
    f = vmax(f, lerp(f, cv(0.4), saturate(v)))
    f = vmax(f * f, vmax(prm["fDepthClipFactor"] * cv(0.1), prm["fDilatedReactiveFactor"]))
    if prm["bIsNewSample"]:
        f = ONE
    c = ge(saturate(v * cv(10.0)), ONE)
    neg = vmax(FSR2_EPSILON, f) * cv(-1.0)
    return sel(c, neg, f)


def _accumulate_pixel(p, st, x, y, prm, existing, e):
    prv = (st.frames + 1) & 1
    prm = dict(prm, bIsExistingSample=existing, bIsNewSample=(not existing) or prm["bIsResetFrame"])
    hist = (ZERO, ZERO, ZERO)
    hy = Ycc(hist)
    lock = (ZERO, ZERO)
    fTemporalReactiveFactor = ZERO
    bInMotionLastFrame = False
    NewLock = False
    if existing and not prm["bIsResetFrame"]:
        u, v = prm["fReprojectedHrUv"]
        h = lanczos_sample(st.upscaled[prv], u, v, p.display[0], p.display[1])
        hy = ycc_from_rgb(PrepareRgb(h[:3], e, p.prev_pre_exposure))
        hist = hy.y
        fTemporalReactiveFactor = saturate(vabs(h[3]))
        bInMotionLastFrame = lt(h[3], ZERO)
        NewLock = gt(st.new_locks.at(x, y)[0], cv(127.0) / cv(255.0))
        lock = bilinear(st.lock_status[prv], u, v)
    fThisFrameReactiveFactor = vmax(prm["fDilatedReactiveFactor"], fTemporalReactiveFactor)
    fThisFrameReactiveFactor, lock, contrib, fLuminanceDiff = UpdateLockStatus(p, st, prm, fThisFrameReactiveFactor,
                                                                               NewLock, lock)
    up, box = ComputeUpsampledColorAndWeight(p, st, x, y, prm, fThisFrameReactiveFactor)
    inst, luma_hist = ComputeLumaInstabilityFactor(p, st, prm, box, fThisFrameReactiveFactor, fLuminanceDiff)
    acc = ComputeBaseAccumulationWeight(prm, fThisFrameReactiveFactor, bInMotionLastFrame, up[3])
    if prm["bIsNewSample"]:
        hist = ycc_to_rgb(up.ycc)
    else:
        rect, acc = RectifyHistory(p, prm, box, hist, acc, contrib, inst)
        if rect is not hist:
            hy = Ycc(rect)
        hist = AccumulateColor(p, hy, acc, up)
    hist = UnprepareRgb(p, hist, e)
    # FinalizeLockStatus
    life, ly = lock
    eu, ev = prm["fHrUv"][0] - prm["fMotionVector"][0], prm["fHrUv"][1] - prm["fMotionVector"][1]
    inside = IsUvInside(eu, ev)
    fLifetimeDecreaseLanczosMax = p.jitter_phase_count * fAverageLanczosWeightPerFrame
    dec = vmax(ZERO, life - up[3] / fLifetimeDecreaseLanczosMax)
    life = sel(inside, dec, ZERO)
    f = ComputeTemporalReactiveFactor(prm, fThisFrameReactiveFactor)
    return dict(lock=(life, ly), upscaled=hist + (f,), luma=luma_hist, out=hist)


def pass_accumulate(p, st, motion):
    dw, dh = p.display
    cur = st.frames & 1
    e = Exposure(p, st)
    outs = Img(dw, dh)
    lock_new, up_new, luma_new = Img(dw, dh), Img(dw, dh), Img(dw, dh)
    for y in range(dh):
        for x in range(dw):
            u, v = (cv(float(x)) + 0.5) / float(dw), (cv(float(y)) + 0.5) / float(dh)
            lu, lv = u + p.jitter[0] / float(p.render[0]), v + p.jitter[1] / float(p.render[1])
            lu, lv = ClampUv(lu, lv, p.render[0], p.render[1], p.max_render[0], p.max_render[1])
            if p.display_mvs:
                mv = LoadInputMotionVector(p, motion, x, y)
            else:
                mv = None
                for kx, _ in floor_split(u * float(p.render[0])):
                    for ky, _ in floor_split(v * float(p.render[1])):
                        m = st.dilated_mv[cur].at(kx, ky)
                        mv = m if mv is None else hull(mv, m)
            vel = len2(mv[0] * float(dw), mv[1] * float(dh))
            ru_, rv_ = u + mv[0], v + mv[1]
            existing = IsUvInside(ru_, rv_)
            dc = saturate(bil_chan(st.prepared, lu, lv, (3,))[0])
            masks = bilinear(st.dilated_reactive, lu, lv)
            prm = dict(fHrUv=(u, v), fMotionVector=mv, fHrVelocity=vel, fReprojectedHrUv=(ru_, rv_),
                       fDepthClipFactor=dc, fDilatedReactiveFactor=masks[0], fAccumulationMask=masks[1],
                       bIsResetFrame=p.frame_index == 0)
            if existing is None:
                a, b = _accumulate_pixel(p, st, x, y, prm, True, e), _accumulate_pixel(p, st, x, y, prm, False, e)
                r = {k: hull(a[k], b[k]) for k in a}
            else:
                r = _accumulate_pixel(p, st, x, y, prm, existing, e)
            lock_new.px[y][x] = tuple(store_half(c) for c in r["lock"])
            up_new.px[y][x] = r["upscaled"]             # RGBA32Float: the store is exact
            luma_new.px[y][x] = tuple(store_code(c) for c in r["luma"])
            outs.px[y][x] = r["out"] + (ONE,)
    st.lock_status[cur], st.upscaled[cur], st.luma_history[cur] = lock_new, up_new, luma_new
    st.new_locks = Img(dw, dh, (ZERO,))     # StoreNewLocks(iPxHrPos, 0)
    return outs


# ---- one frame -----------------------------------------------------------------------------------------------------

def run_frame(p, st, color, depth, motion, reactive=None):
    """Every pass of one frame, as MetalFX.m encodes them. Returns the output (intervals, before the store) and the
    intermediates the cases check, as the GPU leaves them."""
    prv = (st.frames + 1) & 1
    if p.frame_index == 0:
        dw, dh = p.display
        st.lock_status[prv] = Img(dw, dh, (ZERO, ZERO))
        st.upscaled[prv] = Img(dw, dh, (ZERO,) * 4)
        st.auto_exposure[prv] = Img(1, 1, (I(-1.0), cv(1e8)))
    pass_pyramid(p, st, color)
    pass_reconstruct(p, st, color, depth, motion)
    seen = dict(recon=st.recon.copy(), dilated_depth=st.dilated_depth.copy(),
                dilated_mv=st.dilated_mv[st.frames & 1].copy())
    pass_depth_clip(p, st, color, motion, reactive)
    pass_lock(p, st)
    seen["new_locks"] = st.new_locks.copy()
    seen["output"] = pass_accumulate(p, st, motion)
    st.frames += 1
    return seen
