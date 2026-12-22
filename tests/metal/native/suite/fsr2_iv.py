"""Interval arithmetic over float32 for the FSR 2 reference (suite/fsr2_ref.py).

Every value the GPU computes is represented by an interval [lo, hi] of float64 numbers on the float32 grid that is
guaranteed to contain it. Why it is sound for the MetalFX kernels (host/metalfx/mfx_fsr2.metal, compiled with
MTLMathModeSafe, through either Apple's compiler or metal2vulkan and Mesa):

* add, sub and mul are correctly rounded (IEEE 754, both backends). The result interval is [rd(lo), ru(hi)] where lo
  and hi bound the exact result over the input intervals (computed exactly in float64: products of float32 values
  are exact, sums are made exact or pushed outward with an error-free TwoSum). A result is a single point only when
  that exact result is a float32 number.
* FMA contraction (allowed in the safe math mode, and done by both compilers) is covered without knowing where it
  happens. A fused a*b+c is round(a*b + c), with the exact product. The mul interval contains the exact product (it
  is [rd(min ab), ru(max ab)] and a point only when ab is exact), so the add interval, which contains round(m + c)
  for every m in it, contains round(a*b + c) too. The same holds for a*b-c, c-a*b and a*b+c*d whichever product is
  fused. Nothing else changes the order of operations (no fast math: no reassociation).
* divide, sqrt, exp, exp2, log, log2 and pow(2, x) carry the larger of Metal's precise-mode bound and Vulkan's
  (SPIR-V through Mesa) bound, with a margin (ULP_* below), as an error of K units in the last place of the largest
  result magnitude, plus the absolute error Vulkan allows log and log2 near 1. pow(2, x) is also bounded as
  exp2(x * log2(2)), as Vulkan defines it, and the result is the union of both. The port writes every other pow as
  exp2(y * log2(x)), so the reference bounds those as exactly that (fsr2_pow in fsr2_ref).
* subnormal results may be flushed to zero: rd and ru widen such a result to include 0.
* lerp (x + (y - x) * t, the only form the kernels use) is also bounded as a whole when its operands are not all
  points: the exact x + (y - x) t is multilinear, so its range over the input box is the range over the 8 corners
  (computed with exact rationals), and the float32 evaluation differs from it by at most the three roundings,
  1/2 ulp(max|y - x|) max|t| + 1/2 ulp(max|(y - x) t|) + 1/2 ulp(max|result|) (bounded with the maxima over the
  box); a fused (y - x) * t + x drops one of them. This keeps the dependency between x and -x * t.
* a weighted mean (sum w_i c_i) / (sum w_i), as the kernels' filters compute it, is also bounded as a whole
  (v_wmean): a centred form for the exact mean, which keeps the dependency between the numerator and the
  denominator, plus a running bound on the roundings of the two float sums (fused or not) and the divide's ulps.
  fsr2_ref.py does the same for FSR 2's YCoCg round trips (Ycc) and its tonemap (tonemap_rgb).
* comparisons give True, False or None (the intervals overlap: either may happen); callers take both branches and
  join the results (hull).
* stores narrow the interval to the stored format: half rounds toward zero on AGX (an image store), unorm rounds to
  nearest; reads of the stored value continue from that.
"""
import math
from fractions import Fraction
from struct import pack, unpack

INF = math.inf
F32_MAX = 3.4028234663852886e38
_TINY = 2.0 ** -149
_MIN_NORMAL = 2.0 ** -126

# error bounds, in float32 ulps of the result
ULP_DIV = 3          # Vulkan 2.5
ULP_SQRT = 8         # Vulkan: inherited from 1/inversesqrt (2 + 2.5)
ULP_EXP2 = 6         # Vulkan 3 + 2|x|, Metal precise 4: 6 + 2|x|
ULP_EXP = 6          # Vulkan 3 + 2|x| (as exp2(x * log2 e) adds |x| more): 6 + 4|x|
ULP_LOG = 6          # Vulkan 3 (outside [0.5, 2]), Metal precise 4
ABS_LOG = 2.0 ** -20  # Vulkan: absolute 2^-21 inside [0.5, 2] (log2 and log)
ULP_POW = 20         # Metal precise 16


def f32(x):
    """x rounded to the nearest float32 (as a constant in the kernel source)."""
    return unpack("<f", pack("<f", x))[0]


def _ulp(ax):
    """Spacing of float32 numbers in the binade of ax >= 0."""
    if ax < _MIN_NORMAL:
        return _TINY
    return math.ldexp(1.0, math.frexp(ax)[1] - 24)


def rd(x):
    """The largest float32 <= x (-inf past the range). A positive result below the smallest normal may be flushed to
    zero by either backend, so it bounds to 0."""
    if x == INF or x == -INF:
        return x
    if 0.0 < x < _MIN_NORMAL:
        return 0.0
    u = _ulp(abs(x))
    r = math.floor(x / u) * u
    if r > F32_MAX:
        return F32_MAX
    return r if r >= -F32_MAX else -INF


def ru(x):
    """The smallest float32 >= x (+inf past the range); a negative subnormal result bounds to 0 (flush to zero)."""
    if x == INF or x == -INF:
        return x
    if -_MIN_NORMAL < x < 0.0:
        return 0.0
    u = _ulp(abs(x))
    r = math.ceil(x / u) * u
    if r < -F32_MAX:
        return -F32_MAX
    return r if r <= F32_MAX else INF


def prev32(x):
    return rd(math.nextafter(x, -INF))


def next32(x):
    return ru(math.nextafter(x, INF))


def _sum(a, b, up):
    """A bound on the exact a + b (float64 operands): exact when float64 holds it, else one float64 step outward."""
    if a in (INF, -INF) or b in (INF, -INF):
        s = a + b
        if s != s:  # inf - inf: unbounded
            return INF if up else -INF
        return s
    s = a + b
    if s in (INF, -INF):
        return s
    bb = s - a
    err = (a - (s - bb)) + (b - bb)
    if err > 0 and up:
        return math.nextafter(s, INF)
    if err < 0 and not up:
        return math.nextafter(s, -INF)
    return s


def _pow2(x):
    m, _ = math.frexp(x)
    return m == 0.5


def _mul(a, b):
    if a == 0 or b == 0:
        return 0.0
    return a * b


class I:
    """A float32 value known to lie in [lo, hi]."""
    __slots__ = ("lo", "hi")

    def __init__(self, lo, hi=None):
        self.lo = lo
        self.hi = lo if hi is None else hi

    def __repr__(self):
        return f"I({self.lo!r})" if self.lo == self.hi else f"I({self.lo!r}, {self.hi!r})"

    @property
    def point(self):
        return self.lo == self.hi

    @property
    def width(self):
        return self.hi - self.lo

    @property
    def bounded(self):
        return -INF < self.lo and self.hi < INF

    def __add__(self, o):
        o = cv(o)
        return I(rd(_sum(self.lo, o.lo, False)), ru(_sum(self.hi, o.hi, True)))

    __radd__ = __add__

    def __sub__(self, o):
        o = cv(o)
        return I(rd(_sum(self.lo, -o.hi, False)), ru(_sum(self.hi, -o.lo, True)))

    def __rsub__(self, o):
        return cv(o) - self

    def __neg__(self):
        return I(-self.hi, -self.lo)

    def __mul__(self, o):
        o = cv(o)
        if self.lo == self.hi and o.lo == o.hi:
            p = _mul(self.lo, o.lo)
            return I(rd(p), ru(p))
        c = (_mul(self.lo, o.lo), _mul(self.lo, o.hi), _mul(self.hi, o.lo), _mul(self.hi, o.hi))
        return I(rd(min(c)), ru(max(c)))

    __rmul__ = __mul__

    def __truediv__(self, o):
        o = cv(o)
        if o.lo <= 0.0 <= o.hi:
            return FULL
        if o.lo == o.hi and _pow2(abs(o.lo)):
            # by a power of two: exact (a multiply by its reciprocal, which both compilers emit and every divide
            # gives for it); only an underflowing result would round
            a, b = self.lo / o.lo, self.hi / o.lo
            return I(rd(min(a, b)), ru(max(a, b)))
        c = (self.lo / o.lo, self.lo / o.hi, self.hi / o.lo, self.hi / o.hi)
        return _widen(min(c), max(c), ULP_DIV)

    def __rtruediv__(self, o):
        return cv(o) / self


FULL = I(-INF, INF)


def cv(x):
    """A constant of the kernel source (float literal: rounded to float32) or an interval as is."""
    if isinstance(x, I):
        return x
    return I(f32(float(x)))


def _widen(lo, hi, k, abs_err=0.0):
    """[lo, hi] (float64 values of an operation, each within one float64 rounding of exact) widened by k float32
    ulps of the larger magnitude (doubled: the ulp of the exact result may be the next binade's) and abs_err."""
    if lo != lo or hi != hi:
        return FULL
    m = max(abs(lo), abs(hi))
    if m == INF:
        return I(rd(lo) if lo != -INF else -INF, ru(hi) if hi != INF else INF)
    u = 2.0 * k * _ulp(m) + abs_err
    lo = math.nextafter(lo, -INF) - u
    hi = math.nextafter(hi, INF) + u
    return I(rd(lo), ru(hi))


def hull(a, b):
    """The union of two outcomes (intervals, or tuples of them)."""
    if isinstance(a, I):
        return I(min(a.lo, b.lo), max(a.hi, b.hi))
    return tuple(hull(x, y) for x, y in zip(a, b))


def sel(c, a, b):
    """The kernel's c ? a : b for a comparison result c in True / False / None (both)."""
    if c is None:
        return hull(a, b)
    return a if c else b


# comparisons: True, False, or None when the intervals allow both
def lt(a, b):
    a, b = cv(a), cv(b)
    if a.hi < b.lo:
        return True
    if a.lo >= b.hi:
        return False
    return None


def le(a, b):
    a, b = cv(a), cv(b)
    if a.hi <= b.lo:
        return True
    if a.lo > b.hi:
        return False
    return None


def gt(a, b):
    return lt(b, a)


def ge(a, b):
    return le(b, a)


def eq(a, b):
    a, b = cv(a), cv(b)
    if a.lo == a.hi == b.lo == b.hi:
        return True
    if a.hi < b.lo or b.hi < a.lo:
        return False
    return None


def ne(a, b):
    r = eq(a, b)
    return None if r is None else not r


def b_and(a, b):
    if a is False or b is False:
        return False
    if a is True and b is True:
        return True
    return None


def b_or(a, b):
    if a is True or b is True:
        return True
    if a is False and b is False:
        return False
    return None


def b_not(a):
    return None if a is None else not a


def as_float(c):
    """FfxFloat32(bool)."""
    return I(0.0) if c is False else I(1.0) if c is True else I(0.0, 1.0)


# exact operations
def vmin(a, b):
    a, b = cv(a), cv(b)
    return I(min(a.lo, b.lo), min(a.hi, b.hi))


def vmax(a, b):
    a, b = cv(a), cv(b)
    return I(max(a.lo, b.lo), max(a.hi, b.hi))


def clamp(x, lo, hi):
    return vmin(vmax(x, lo), hi)


def saturate(x):
    return clamp(x, 0.0, 1.0)


def vabs(x):
    if x.lo >= 0:
        return x
    if x.hi <= 0:
        return -x
    return I(0.0, max(-x.lo, x.hi))


def sign(x):
    if x.lo > 0:
        return I(1.0)
    if x.hi < 0:
        return I(-1.0)
    if x.lo == x.hi == 0:
        return I(0.0)
    return I(-1.0 if x.lo < 0 else 0.0, 1.0 if x.hi > 0 else 0.0)


def floor_split(x):
    """floor(x): [(k, the part of x whose floor is k)], one entry, or two when x straddles an integer."""
    if not x.bounded:
        raise Unbounded("floor of an unbounded value")
    k0, k1 = math.floor(x.lo), math.floor(x.hi)
    if k0 == k1:
        return [(k0, x)]
    if k1 != k0 + 1:
        raise Unbounded(f"floor spans {k0}..{k1}")
    return [(k0, I(x.lo, prev32(float(k1)))), (k1, I(float(k1), x.hi))]


def rint(x):
    """Round to nearest even (the kernel's rint)."""
    return I(float(round(x.lo)), float(round(x.hi)))


class Unbounded(Exception):
    """A decision the reference cannot bound (the pixel is not checked)."""


# operations with an error bound
def _mono(f, x, k, kx=0.0, abs_err=0.0):
    """An increasing function: f at both ends, widened by (k + kx * max|x|) ulps and abs_err."""
    if not x.bounded:
        return FULL
    m = max(abs(x.lo), abs(x.hi))
    try:
        a, b = f(x.lo), f(x.hi)
    except (OverflowError, ValueError):
        return FULL
    return _widen(a, b, k + kx * m, abs_err)


def vsqrt(x):
    if x.lo < 0:
        return FULL
    if x.hi == 0:
        return I(0.0)
    r = _mono(math.sqrt, x, ULP_SQRT)
    return I(max(r.lo, 0.0), r.hi)


def _exp_any(f, x, kx):
    """exp or exp2 (increasing, 0 at -inf), within (ULP_EXP* + kx * max|x|) ulps."""
    if x.hi == -INF:
        return I(0.0)
    if x.hi == INF or x.lo != x.lo:
        return FULL
    lo = x.lo if x.lo != -INF else None
    m = max(abs(x.hi), abs(lo) if lo is not None else 0.0)
    k = (ULP_EXP2 if f is _exp2 else ULP_EXP) + kx * m
    try:
        a = f(lo) if lo is not None else 0.0
        b = f(x.hi)
    except OverflowError:
        return FULL
    r = _widen(a, b, k)
    return I(max(r.lo, 0.0) if lo is not None else 0.0, r.hi)


def _exp2(v):
    return math.pow(2.0, v)


def vexp2(x):
    return _exp_any(_exp2, x, 2.0)


def vexp(x):
    return _exp_any(math.exp, x, 4.0)


def _log_any(f, x):
    if x.lo < 0 or not x.bounded:
        return FULL
    if x.hi == 0:
        return I(-INF)
    lo = f(x.lo) if x.lo > 0 else -INF
    hi = f(x.hi)
    r = _widen(lo if lo != -INF else hi, hi, ULP_LOG, ABS_LOG)
    return I(-INF if lo == -INF else r.lo, r.hi)


def vlog2(x):
    return _log_any(math.log2, x)


def vlog(x):
    return _log_any(math.log, x)


def vpow2(x):
    """pow(2.0f, x): Metal's bound on 2^x, and Vulkan's exp2(x * log2(2)) (log2(2) within its absolute error)."""
    if not x.bounded:
        return FULL
    direct = _widen(math.pow(2.0, x.lo), math.pow(2.0, x.hi), ULP_POW)
    via = vexp2(x * vlog2(I(2.0)))
    r = hull(direct, via)
    return I(max(r.lo, 0.0), r.hi)


# float32 bit patterns (the reconstructed depth buffer holds asuint(depth))
def f32_bits(v):
    return unpack("<I", pack("<f", v))[0]


def bits_f32(b):
    return unpack("<f", pack("<I", b))[0]


# stores
def half_rtz(v):
    """A float32 stored to a half texture by AGX: rounded toward zero (65504 past the range)."""
    if v != v:
        raise ValueError("NaN")
    if abs(v) >= 65504.0:
        return math.copysign(65504.0, v)
    b = unpack("<H", pack("<e", v))[0]
    h = unpack("<e", pack("<H", b))[0]
    if abs(h) > abs(v):
        b = (b & 0x8000) | ((b & 0x7fff) - 1)
        h = unpack("<e", pack("<H", b))[0]
    return h


_HALF_MIN_NORMAL = 2.0 ** -14


def store_half(x):
    """What a half texture holds after the kernel writes x (any value of the interval): rounding toward zero is
    monotonic, so the result is [rtz(lo), rtz(hi)]; a value in the half subnormal range may also be flushed to zero."""
    if not x.bounded:
        return FULL
    a, b = half_rtz(x.lo), half_rtz(x.hi)
    if x.lo < _HALF_MIN_NORMAL and x.hi > -_HALF_MIN_NORMAL:   # touches (-2^-14, 2^-14)
        a, b = min(a, 0.0), max(b, 0.0)
    return I(a, b)


def unorm_codes(x, bits=8):
    """The codes a unorm texture can hold after the kernel writes x: clamp, scale by 2^bits - 1 (float32), round to
    nearest (a value exactly halfway may go either way). Returns (lowest, highest)."""
    if not x.bounded:
        n = (1 << bits) - 1
        return (0, n)
    n = (1 << bits) - 1
    v = saturate(x) * float(n)
    return (math.ceil(v.lo - 0.5), math.floor(v.hi + 0.5))


def unorm_read(code, bits=8):
    """The float32 a read of a unorm code returns: code / (2^bits - 1), within one float32 step."""
    n = (1 << bits) - 1
    if code in (0, n):
        return I(float(code // n))
    v = code / n
    return I(prev32(rd(v)), next32(ru(v)))


def store_unorm(x, bits=8):
    a, b = unorm_codes(x, bits)
    if a == b:
        return unorm_read(a, bits)
    return hull(unorm_read(a, bits), unorm_read(b, bits))


def store_f32(x):
    return x


def _ulp_hi(m):
    """An upper bound on the float32 spacing at any magnitude <= m (m an exact rational or float)."""
    if m == 0:
        return 0
    return Fraction(_ulp(math.nextafter(float(m), INF)))


def v_lerp(x, y, t):
    """x + (y - x) * t, bounded as a whole (see the module notes)."""
    x, y, t = cv(x), cv(y), cv(t)
    if (x.point and y.point and t.point) or not (x.bounded and y.bounded and t.bounded):
        return x + (y - x) * t
    xs = {Fraction(x.lo), Fraction(x.hi)}
    ys = {Fraction(y.lo), Fraction(y.hi)}
    ts = {Fraction(t.lo), Fraction(t.hi)}
    vals = [a + (b - a) * c for a in xs for b in ys for c in ts]
    lo, hi = min(vals), max(vals)
    md = max(abs(b - a) for a in xs for b in ys)
    mt = max(abs(c) for c in ts)
    ud = _ulp_hi(md)
    mp = (md + ud / 2) * mt
    up = _ulp_hi(mp)
    e1 = ud / 2 * mt + up / 2
    mr = max(abs(lo), abs(hi)) + e1
    e = e1 + _ulp_hi(mr) / 2
    r = I(rd(math.nextafter(float(lo - e), -INF)), ru(math.nextafter(float(hi + e), INF)))
    # never wider than the plain evaluation
    p = x + (y - x) * t
    return I(max(r.lo, p.lo), min(r.hi, p.hi))


_U = Fraction(1, 1 << 24)                 # float32 unit roundoff
_FLUSH = Fraction(1, 1 << 126)            # what one flushed subnormal result can lose


def _gamma(k):
    return k * _U / (1 - k * _U)


def _frac_interval(lo, hi, k):
    """[lo, hi] (exact rationals) as float32 bounds, widened by k ulps of the larger magnitude (a final operation)."""
    m = max(abs(lo), abs(hi))
    u = 2 * k * _ulp_hi(m)
    return I(rd(math.nextafter(float(lo - u), -INF)), ru(math.nextafter(float(hi + u), INF)))


def _running_error(terms, extra):
    """A bound on |fl(sum of n terms) - exact sum| for recursive summation in order, every operation rounded to
    nearest (at most 1/2 ulp of its result's magnitude, bounded with the maxima over the box) or fused (one rounding
    fewer), each possibly flushing a subnormal result. terms: the maxima of |term| (exact rationals). extra: the
    roundings inside each term besides the last (c * (c * w): 1, each adding at most 1 ulp of the term); -1: the
    terms are exact (a sum of the weights)."""
    e, s = Fraction(0), Fraction(0)
    for k, t in enumerate(terms):
        if extra >= 0:
            e += (1 + 2 * extra) * _ulp_hi(t) / 2 + (1 + extra) * _FLUSH
        s += t
        if k:
            e += _ulp_hi(s + e) / 2 + _FLUSH
    return e


def v_wmean(ws, cs, extra=0):
    """(sum_i w_i * c_i) / (sum_i w_i) as a kernel computes it: two running sums in index order, each product rounded
    or fused into its add, then one divide; for any w_i in ws[i] and c_i in cs[i]. Returns None when the weights' sum
    is not bounded away from 0 (the caller then evaluates it operation by operation). extra: further roundings in each
    product term (c * (c * w) for a second moment, with c^2 passed as the value).

    Why it holds. Let N = sum w_i c_i and D = sum w_i, exactly, for the weights and values the GPU holds.
    * The exact mean M = N / D over the box: by the mean value theorem along the segment from the box centre
      (w0, c0), M - M(w0, c0) = sum_i dM/dw_i (w_i - w0_i) + sum_i dM/dc_i (c_i - c0_i) at a point of the box, with
      dM/dw_i = (c_i - M) / D and dM/dc_i = w_i / D. So |M - M(w0, c0)| <= (sum_i max|c_i - M| rad(w_i) +
      sum_i max|w_i| rad(c_i)) / min D, with min D = sum lo(w_i) > 0 and M bounded by the plain quotient of the
      sums' ranges. This keeps the dependency between the numerator and the denominator.
    * The float sums: each product and each add is rounded to nearest (or the product is fused into the add, one
      rounding fewer), an error of at most 1/2 ulp of the result's magnitude, which is at most the maximum over the
      box of that partial sum's magnitude (plus the errors so far); a flushed subnormal loses at most 2^-126. The sum
      of these is EN for the numerator, ED for the weights' sum (a running error bound, as Higham, Accuracy and
      Stability of Numerical Algorithms, 2nd ed., section 3.3). Then |n' / d' - N / D| = |(n' - N) - M (d' - D)| / d'
      <= (EN + max|M| ED) / (min D - ED).
    * The divide adds ULP_DIV ulps of the result."""
    r = v_wmean_parts(ws, cs, extra)
    if r is None:
        return None
    lo, hi, f = r
    return _frac_interval(lo - f, hi + f, ULP_DIV)


def wmean_exact(W, C):
    """The range [lo, hi] of the exact (sum_i w_i c_i) / (sum_i w_i) for w_i in W[i] and c_i in C[i] (exact rational
    pairs, sum lo(w_i) > 0): the centred form of v_wmean, intersected with the plain quotient of the sums' ranges."""
    dmin = sum(a for a, _ in W)
    dmax = sum(b for _, b in W)
    mw = [max(abs(a), abs(b)) for a, b in W]
    nlo = sum(min(a * c, a * d, b * c, b * d) for (a, b), (c, d) in zip(W, C))
    nhi = sum(max(a * c, a * d, b * c, b * d) for (a, b), (c, d) in zip(W, C))
    q = [nlo / dmin, nlo / dmax, nhi / dmin, nhi / dmax]
    mlo, mhi = min(q), max(q)
    w0 = [(a + b) / 2 for a, b in W]
    c0 = [(c + d) / 2 for c, d in C]
    m0 = sum(x * y for x, y in zip(w0, c0)) / sum(w0)
    e = (sum(max(abs(d - mlo), abs(mhi - c)) * (b - a) / 2 for (a, b), (c, d) in zip(W, C)) +
         sum(x * (d - c) / 2 for x, (c, d) in zip(mw, C))) / dmin
    return max(m0 - e, mlo), min(m0 + e, mhi)


def v_wmean_parts(ws, cs, extra=0):
    """v_wmean before its last rounding: (lo, hi, f), exact rationals, with the exact mean in [lo, hi] and the kernel's
    n' / d' within f of it (the divide then adds ULP_DIV ulps); None as for v_wmean."""
    n = len(ws)
    if n == 0 or not all(v.bounded for v in ws) or not all(v.bounded for v in cs):
        return None
    W = [(Fraction(w.lo), Fraction(w.hi)) for w in ws]
    C = [(Fraction(c.lo), Fraction(c.hi)) for c in cs]
    dmin = sum(a for a, _ in W)
    mw = [max(abs(a), abs(b)) for a, b in W]
    mc = [max(abs(a), abs(b)) for a, b in C]
    en = _running_error([x * y for x, y in zip(mw, mc)], extra)
    ed = _running_error(mw, -1)
    if dmin - ed <= 0:
        return None
    lo, hi = wmean_exact(W, C)
    f = (en + max(abs(lo), abs(hi)) * ed) / (dmin - ed)
    return lo, hi, f
