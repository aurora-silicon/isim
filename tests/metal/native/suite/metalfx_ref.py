"""Exact reference of the MetalFX kernels (host/metalfx/mfx_kernels.metal), in rationals.

Each function follows its kernel line by line with fractions.Fraction, so the result is the exact value of the
kernel's arithmetic. The GPU computes the same expressions in float32 (safe math), a few ulps away. `quantize` turns
an exact value into the stored value of the output format and refuses (None) a value that sits within `TOL` of a
rounding boundary of that format, where a few ulps could change the stored value; the cases then check every other
pixel with zero tolerance. A float stored to a half-float texture rounds toward zero on AGX (see `quantize`). Inputs are values a texture holds exactly (k/255 for unorm8, dyadic halves and floats).

Textures are `Tex(w, h, px)` with px[y][x] a 4-tuple (colour) or a number (depth), read with `rd(x, y)`.

`lanczos2` and the sharpening lobe and limit of `spatial_sharpen` are AMD FidelityFX Super Resolution 1.0's (EASU's
Lanczos-2 polynomial, RCAS), as in the kernels: Copyright (c) 2021 Advanced Micro Devices, Inc., MIT license; the
full notice is in host/metalfx/mfx_kernels.metal."""
from fractions import Fraction as F
import math
from struct import pack, unpack

TOL = F(3, 100000)          # unorm: 3e-5 absolute band around a rounding boundary (float32 error is ~1e-6 here)
HALF_TOL = F(1, 100000)     # half: 1e-5 relative band


class Tex:
    def __init__(self, w, h, px):
        self.w, self.h, self.px = w, h, px

    def rd(self, x, y):
        assert 0 <= x < self.w and 0 <= y < self.h, (x, y, self.w, self.h)
        return self.px[y][x]

    @staticmethod
    def new(w, h, f):
        return Tex(w, h, [[f(x, y) for x in range(w)] for y in range(h)])


def v4(a, b, c, d):
    return (F(a), F(b), F(c), F(d))


def add(a, b):
    return tuple(x + y for x, y in zip(a, b))


def sub(a, b):
    return tuple(x - y for x, y in zip(a, b))


def mul(a, s):
    return tuple(x * s for x in a)


def vmin(a, b):
    return tuple(min(x, y) for x, y in zip(a, b))


def vmax(a, b):
    return tuple(max(x, y) for x, y in zip(a, b))


class Exact(F):
    """A value the GPU holds bit for bit: a texel as a read returns it (the cases' uploads), passed on unchanged (a
    channel tm/itm and the sharpening leave alone), or a clamp the GPU settles on a bound for certain (vclamp).
    quantize stores it as is instead of refusing it near a rounding boundary. Arithmetic on it gives a plain Fraction,
    so the mark only survives copies."""
    __slots__ = ()


def _clamp(x, lo, hi):
    if lo == hi and isinstance(lo, Exact) and isinstance(hi, Exact):
        return lo               # whatever x is (clamp(x, a, a) is a)
    r = min(max(x, lo), hi)
    if r is x or not isinstance(r, Exact):
        return r
    # a bound the GPU returns only when its float32 x is beyond it: bit exact only with x clear of the band
    return r if abs(x - r) > HALF_TOL * abs(r) + F(1, 10 ** 7) else F(r)


def vclamp(a, lo, hi):
    return tuple(_clamp(x, l, h) for x, l, h in zip(a, lo, hi))


def clampi(v, lo, hi):
    return min(max(v, lo), hi)


def luma(c):
    return (c[0] + 2 * c[1] + c[2]) / 4


def max3(c):
    return max(c[0], c[1], c[2])


def tm(c):
    s = 1 / (1 + max(max3(c), 0))
    return (c[0] * s, c[1] * s, c[2] * s, c[3])


def itm(c):
    s = 1 / max(1 - max(max3(c), 0), F(1, 65536))
    return (c[0] * s, c[1] * s, c[2] * s, c[3])


def tm_e(c, e):
    v = (c[0] * e, c[1] * e, c[2] * e, c[3])
    s = 1 / (1 + max(luma(v), 0))
    return (v[0] * s, v[1] * s, v[2] * s, c[3])


def itm_e(t, e):
    s = 1 / (e * max(1 - max(luma(t), 0), F(1, 65536)))
    return (t[0] * s, t[1] * s, t[2] * s, t[3])


def lanczos2(x2):
    if x2 >= 4:
        return F(0)
    b = x2 - 4
    return (x2 - 1) * b * b * b / 64


def window(x2):
    t = max(1 - x2 * F(4, 9), 0)
    return t * t


def floor(v):
    return math.floor(v)


def bilinear(t, u, v, w, h, ox=0, oy=0):
    fu, fv = floor(u), floor(v)
    a, b = u - fu, v - fv
    xa, xb = clampi(fu, 0, w - 1), clampi(fu + 1, 0, w - 1)
    ya, yb = clampi(fv, 0, h - 1), clampi(fv + 1, 0, h - 1)
    c00, c10 = t.rd(ox + xa, oy + ya), t.rd(ox + xb, oy + ya)
    c01, c11 = t.rd(ox + xa, oy + yb), t.rd(ox + xb, oy + yb)
    top = add(mul(c00, 1 - a), mul(c10, a))
    bot = add(mul(c01, 1 - a), mul(c11, a))
    return add(mul(top, 1 - b), mul(bot, b))


def closest(depth, kx, ky, w, h, ox, oy, reversed_):
    best, bz = (clampi(kx, 0, w - 1), clampi(ky, 0, h - 1)), None
    for j in (-1, 0, 1):
        for i in (-1, 0, 1):
            x, y = clampi(kx + i, 0, w - 1), clampi(ky + j, 0, h - 1)
            z = depth.rd(ox + x, oy + y)
            if bz is None or (z > bz if reversed_ else z < bz):
                bz, best = z, (x, y)
    return best


# ---- spatial ---------------------------------------------------------------------------------------------------------

def spatial_upscale(src, inW, inH, outW, outH, mode):
    out = [[None] * outW for _ in range(outH)]
    for gy in range(outH):
        for gx in range(outW):
            sx = F((2 * gx + 1) * inW, 2 * outW) - F(1, 2)
            sy = F((2 * gy + 1) * inH, 2 * outH) - F(1, 2)
            bx, by = floor(sx), floor(sy)
            fx, fy = sx - bx, sy - by
            c = [[None] * 4 for _ in range(4)]
            lum = [[None] * 4 for _ in range(4)]
            for j in range(4):
                for i in range(4):
                    v = src.rd(clampi(bx - 1 + i, 0, inW - 1), clampi(by - 1 + j, 0, inH - 1))
                    if mode == 2:
                        v = tm(v)
                    c[j][i], lum[j][i] = v, luma(v)
            g_x = g_y = F(0)
            for j in (1, 2):
                for i in (1, 2):
                    w = (1 - fx if i == 1 else fx) * (1 - fy if j == 1 else fy)
                    g_x += w * (lum[j][i + 1] - lum[j][i - 1]) / 2
                    g_y += w * (lum[j + 1][i] - lum[j - 1][i]) / 2
            e2 = g_x * g_x + g_y * g_y
            t = F(1, 64)
            a, k = e2 / (e2 + t), F(3, 2) / (e2 + t)
            s, sw = (F(0),) * 4, F(0)
            for j in range(4):
                for i in range(4):
                    dx, dy = bx - 1 + i - sx, by - 1 + j - sy
                    dg = dx * g_x + dy * g_y
                    w = lanczos2((dx * dx + dy * dy) * (1 - a / 2) + dg * dg * k)
                    s, sw = add(s, mul(c[j][i], w)), sw + w
            lo = vmin(vmin(c[1][1], c[1][2]), vmin(c[2][1], c[2][2]))
            hi = vmax(vmax(c[1][1], c[1][2]), vmax(c[2][1], c[2][2]))
            if sw > F(1, 256):
                r = vclamp(mul(s, 1 / sw), lo, hi)
            else:
                r = c[1 if fy < F(1, 2) else 2][1 if fx < F(1, 2) else 2]
            if mode == 2:
                r = itm(r)
            out[gy][gx] = r
    return Tex(outW, outH, out)


def spatial_sharpen(src, outW, outH, mode, sharpness):
    out = [[None] * outW for _ in range(outH)]
    eps = F(1, 65536)
    for y in range(outH):
        for x in range(outW):
            e = src.rd(x, y)
            n, s = src.rd(x, max(y - 1, 0)), src.rd(x, min(y + 1, outH - 1))
            w, f = src.rd(max(x - 1, 0), y), src.rd(min(x + 1, outW - 1), y)
            if mode == 2:
                e, n, s, w, f = tm(e), tm(n), tm(s), tm(w), tm(f)
            mn, mx = vmin(vmin(n, s), vmin(w, f)), vmax(vmax(n, s), vmax(w, f))
            lobes = [max(-min(mn[i], e[i]) / max(4 * mx[i], eps), (1 - max(mx[i], e[i])) / min(4 * mn[i] - 4, -eps))
                     for i in range(3)]
            lobe = max(F(-3, 16), min(max(lobes), 0)) * sharpness
            r = mul(add(e, mul(add(add(n, s), add(w, f)), lobe)), 1 / (4 * lobe + 1))
            r = (r[0], r[1], r[2], e[3])
            if mode == 2:
                r = itm(r)
            out[y][x] = r
    return Tex(outW, outH, out)


def spatial(src, inW, inH, outW, outH, mode, sharpness):
    mid = spatial_upscale(src, inW, inH, outW, outH, mode)
    return mid, spatial_sharpen(mid, outW, outH, mode, sharpness)


# ---- temporal --------------------------------------------------------------------------------------------------------

T_RESET, T_DEPTH_REVERSED, T_MOTION_OUTPUT, T_REACTIVE, T_EXPOSURE, T_JITTERED = 1, 2, 4, 8, 16, 32


def temporal(p, color, depth, motion, reactive, exposure, hist_in, dst):
    """p: dict of MFXTemporalParams fields. hist_in: Tex (output size) or None (unused when reset). Writes dst (a Tex
    with px rows, the output texture's contents, updated in place) and returns the new history Tex."""
    inW, inH, outW, outH, flags = p["inW"], p["inH"], p["outW"], p["outH"], p["flags"]
    hist = [[None] * outW for _ in range(outH)]
    sx, sy = F(inW, outW), F(inH, outH)
    jx, jy = F(p["jitterX"]), F(p["jitterY"])
    pre = F(p["preExposure"])
    e = max(exposure.rd(0, 0)[0], F(1, 65536)) if flags & T_EXPOSURE else F(1)
    for gy in range(outH):
        for gx in range(outW):
            qx, qy = (gx + F(1, 2)) * sx, (gy + F(1, 2)) * sy
            kx, ky = floor(qx - jx), floor(qy - jy)
            cur, sw, lo, hi = (F(0),) * 4, F(0), None, None
            for j in (-1, 0, 1):
                for i in (-1, 0, 1):
                    x, y = clampi(kx + i, 0, inW - 1), clampi(ky + j, 0, inH - 1)
                    c = color.rd(p["colorX"] + x, p["colorY"] + y)
                    t = tm_e((c[0] / pre, c[1] / pre, c[2] / pre, c[3]), e)
                    dx, dy = kx + i + F(1, 2) + jx - qx, ky + j + F(1, 2) + jy - qy
                    w = window(dx * dx + dy * dy)
                    cur, sw = add(cur, mul(t, w)), sw + w
                    lo = t if lo is None else vmin(lo, t)
                    hi = t if hi is None else vmax(hi, t)
            cur = mul(cur, 1 / sw)
            jdx = F(p["prevJitterX"]) - jx if flags & T_JITTERED else F(0)
            jdy = F(p["prevJitterY"]) - jy if flags & T_JITTERED else F(0)
            # jittered vectors hold (x' - prevJitter) - (x - jitter): prevJitter - jitter goes back in (the kernel)
            if flags & T_MOTION_OUTPUT:
                m = motion.rd(p["motionX"] + gx, p["motionY"] + gy)
                mx = m[0] * F(p["mvScaleX"]) + jdx / sx
                my = m[1] * F(p["mvScaleY"]) + jdy / sy
            else:
                bx, by = closest(depth, kx, ky, inW, inH, p["depthX"], p["depthY"], bool(flags & T_DEPTH_REVERSED))
                m = motion.rd(p["motionX"] + bx, p["motionY"] + by)
                mx = (m[0] * F(p["mvScaleX"]) + jdx) / sx
                my = (m[1] * F(p["mvScaleY"]) + jdy) / sy
            alpha = F(1, 8)
            if flags & T_REACTIVE:
                x, y = clampi(kx, 0, inW - 1), clampi(ky, 0, inH - 1)
                alpha = max(alpha, min(max(reactive.rd(p["reactX"] + x, p["reactY"] + y)[0], 0), 1))
            hx, hy = gx + F(1, 2) + mx, gy + F(1, 2) + my
            valid = not (flags & T_RESET) and hx >= 0 and hy >= 0 and hx <= outW and hy <= outH
            res = cur
            if valid:
                h = tm_e(bilinear(hist_in, hx - F(1, 2), hy - F(1, 2), outW, outH), e)
                h = vclamp(h, lo, hi)
                res = add(h, mul(sub(cur, h), alpha))
            lin = itm_e(res, e)
            hist[gy][gx] = lin
            dst.px[p["outY"] + gy][p["outX"] + gx] = (lin[0] * pre, lin[1] * pre, lin[2] * pre, lin[3])
    return Tex(outW, outH, hist)


# ---- frame interpolator ----------------------------------------------------------------------------------------------

I_NO_PREV, I_DEPTH_REVERSED, I_UI, I_UI_COMPOSITED, I_DISTORTION = 1, 2, 4, 8, 16


def interpolate(p, color, prev, depth, motion, ui, distortion, dst):
    inW, inH, outW, outH, flags = p["inW"], p["inH"], p["outW"], p["outH"], p["flags"]
    sx, sy, rx, ry = F(inW, outW), F(inH, outH), F(outW, inW), F(outH, inH)
    for gy in range(outH):
        for gx in range(outW):
            px, py = gx + F(1, 2), gy + F(1, 2)
            if flags & I_DISTORTION:
                d = distortion.rd(p["distX"] + gx * p["distW"] // outW, p["distY"] + gy * p["distH"] // outH)
                px, py = px + d[0], py + d[1]
            kx, ky = floor(px * sx - F(p["jitterX"])), floor(py * sy - F(p["jitterY"]))
            bx, by = closest(depth, kx, ky, inW, inH, p["depthX"], p["depthY"], bool(flags & I_DEPTH_REVERSED))
            m = motion.rd(p["motionX"] + bx, p["motionY"] + by)
            mx, my = m[0] * F(p["mvScaleX"]) * rx / 2, m[1] * F(p["mvScaleY"]) * ry / 2
            c = bilinear(color, px - mx - F(1, 2), py - my - F(1, 2), outW, outH)
            r = c
            if not flags & I_NO_PREV:
                o = bilinear(prev, px + mx - F(1, 2), py + my - F(1, 2), outW, outH)
                r = mul(add(c, o), F(1, 2))
            if flags & I_UI:
                u = ui.rd(gx, gy)
                if flags & I_UI_COMPOSITED and u[3] < 1:
                    s = 1 / (1 - u[3])
                    r = ((r[0] - u[0]) * s, (r[1] - u[1]) * s, (r[2] - u[2]) * s, r[3])
                k = 1 - u[3]
                r = (u[0] + r[0] * k, u[1] + r[1] * k, u[2] + r[2] * k, u[3] + r[3] * k)
            dst.px[p["outY"] + gy][p["outX"] + gx] = r


# ---- denoiser (first pass) -------------------------------------------------------------------------------------------

D_HIT, D_STRENGTH, D_OVERLAY, D_NORMAL_UNORM = 1, 2, 4, 8


def denoise(p, color, depth, dalb, salb, normal, rough, hit, strength, overlay):
    w, h, flags = p["inW"], p["inH"], p["flags"]
    floor_a = F(1, 256)
    out = [[None] * w for _ in range(h)]

    def dec(n):
        return (n[0] * 2 - 1, n[1] * 2 - 1, n[2] * 2 - 1, F(0)) if flags & D_NORMAL_UNORM else n

    def alb(x, y):
        a, b = dalb.rd(x, y), salb.rd(x, y)
        return (max(a[0] + b[0], floor_a), max(a[1] + b[1], floor_a), max(a[2] + b[2], floor_a), F(1))

    for y0 in range(h):
        for x0 in range(w):
            da, sa = dalb.rd(x0, y0), salb.rd(x0, y0)
            ai = alb(x0, y0)
            ci = color.rd(x0, y0)
            ni = dec(normal.rd(x0, y0))
            zi = depth.rd(x0, y0)
            fs = min(luma(sa) / max(luma((da[0] + sa[0], da[1] + sa[1], da[2] + sa[2], 0)), floor_a), 1)
            gloss = fs * (1 - min(max(rough.rd(x0, y0)[0], 0), 1))
            if flags & D_HIT:
                gloss = gloss / (1 + max(hit.rd(x0, y0)[0], 0))
            s = 1 - gloss
            if flags & D_STRENGTH:
                s = s * (1 - min(max(strength.rd(x0, y0)[0], 0), 1))
            acc = mul((ci[0] / ai[0], ci[1] / ai[1], ci[2] / ai[2], F(0)), 9)
            sw = F(9)
            for j in range(-2, 3):
                for i in range(-2, 3):
                    if i == 0 and j == 0:
                        continue
                    x, y = clampi(x0 + i, 0, w - 1), clampi(y0 + j, 0, h - 1)
                    nj = dec(normal.rd(x, y))
                    d = max(ni[0] * nj[0] + ni[1] * nj[1] + ni[2] * nj[2], 0)
                    d = d ** 8
                    zj = depth.rd(x, y)
                    wz = max(1 - 32 * abs(zi - zj) / max(max(zi, zj), F(1, 1024)), 0)
                    wt = (3 - abs(i)) * (3 - abs(j)) * d * wz * s
                    cj, aj = color.rd(x, y), alb(x, y)
                    acc = add(acc, mul((cj[0] / aj[0], cj[1] / aj[1], cj[2] / aj[2], F(0)), wt))
                    sw += wt
            r = (acc[0] / sw * ai[0], acc[1] / sw * ai[1], acc[2] / sw * ai[2], ci[3])
            if flags & D_OVERLAY:
                o = overlay.rd(x0, y0)
                k = 1 - o[3]
                r = (r[0] * k + o[0] * o[3], r[1] * k + o[1] * o[3], r[2] * k + o[2] * o[3], r[3])
            out[y0][x0] = r
    return Tex(w, h, out)


def auto_exposure(color, inW, inH, colorX, colorY, pre):
    acc = sum(max(luma(color.rd(colorX + k % inW, colorY + k // inW)) / F(pre), 0) for k in range(inW * inH))
    return F(1, 4) / max(acc / (inW * inH), F(1, 4096))


# ---- storage ---------------------------------------------------------------------------------------------------------

def quantize(kind, v, bits=8, exact=False):
    """Stored value (as the number the suite's formats.store maps back to the same bytes) of the exact value v in a
    channel of kind 'unorm' (bits), 'half' or 'float'; None when v lies within the tolerance of a rounding boundary:
    TOL absolute for unorm, HALF_TOL relative (plus 1e-7) for half. An exact 0 stays 0 (the kernels produce zeros
    only from zero inputs, exactly). A float32 channel is checked only where v is a float32 itself (its rounding
    boundaries are closer together than the GPU's float32 error).

    'half' is a float the kernel writes to a half-float texture without converting it itself (every write in
    mfx_kernels.metal; none calls half()). AGX's image store narrows it toward zero whichever compiler built the
    kernel (fx-3 on g15s: native and plain byte-identical, every differing channel one half ulp toward zero); an
    explicit half() would round to nearest even. (A render target's float colour output also rounds toward zero
    natively, formats_rgba16float_float_output_rtz, but there it is Apple's compiler that picks it.) So the boundaries
    are the half values themselves: v is refused when the band around it holds one, as a float32 result a few ulps
    below a half value stores the half below it.

    exact=True (or v an Exact): v is the kernel's float32 result with no rounding on the way (the case says why), so
    it is checked as is, and must be stored unchanged (None otherwise): a half value then stores itself whatever the
    rounding."""
    if kind == "unorm":
        m = (1 << bits) - 1
        lo, hi = min(max(v - TOL, 0), 1) * m, min(max(v + TOL, 0), 1) * m
        a, b = math.floor(lo + F(1, 2)), math.floor(hi + F(1, 2))
        return F(a, m) if a == b else None
    if kind == "half":
        if v == 0:
            return F(0)
        if exact or isinstance(v, Exact):
            return v if _to_half(v, rtz=True) == v else None
        tol = HALF_TOL * abs(v) + F(1, 10 ** 7)
        if v - tol <= 0 <= v + tol:
            return None             # either sign of zero (or the smallest subnormals) could be stored
        a, b = _to_half(v - tol, rtz=True), _to_half(v + tol, rtz=True)
        return a if a == b else None
    if kind == "float":
        return v if F(unpack("<f", pack("<f", float(v)))[0]) == v else None
    raise ValueError(f"{kind} outputs are not exactly checkable; use unorm, half or float")


def _to_half(v, rtz=False):
    """The half of an exact rational (finite, normal or subnormal, |v| < 65504): rounded to nearest even, or toward
    zero (rtz=True, a shader's implicit store; see quantize)."""
    if v == 0:
        return F(0)
    sign = -1 if v < 0 else 1
    a = abs(v)
    e = math.floor(math.log2(a)) if a >= F(1, 1 << 14) else -14
    # exact exponent (log2 of a Fraction may be off by one near powers of two)
    while F(2) ** e > a:
        e -= 1
    while F(2) ** (e + 1) <= a:
        e += 1
    e = max(e, -14)
    step = F(2) ** (e - 10)
    q = a / step
    n = math.floor(q)
    r = q - n
    if not rtz and (r > F(1, 2) or (r == F(1, 2) and n % 2 == 1)):
        n += 1
    if n * step > 65504:
        raise ValueError(f"{v} is beyond the largest half")
    return sign * n * step


def quantize_px(kind, px, bits=8, exact=False):
    """A pixel (4 exact channels) -> 4 stored values, or None if any channel is too close to a boundary. bits: one
    width for every channel, or one per channel (RGB10A2Unorm: 10, 10, 10, 2). exact: see quantize."""
    bits = bits if isinstance(bits, tuple) else (bits,) * 4
    q = [quantize(kind, c, b, exact) for c, b in zip(px, bits)]
    return None if any(x is None for x in q) else tuple(q)
