"""Outer-edge vertex parameters of the fixed-function tessellator (the D3D11 reference algorithm, as in Mesa's
gallium/auxiliary/tessellator: 16.16 fixed point), for exact tessellation outlines. Only the points on one outer
edge are modelled; the interior mesh does not change a patch's outline."""
from fractions import Fraction as Fr

ONE, HALF = 1 << 16, 1 << 15
_RECIP = [0xffffffff,
          0x10000, 0x8000, 0x5555, 0x4000, 0x3333, 0x2aab, 0x2492, 0x2000, 0x1c72, 0x199a, 0x1746, 0x1555,
          0x13b1, 0x1249, 0x1111, 0x1000, 0xf0f, 0xe39, 0xd79, 0xccd, 0xc31, 0xba3, 0xb21, 0xaab,
          0xa3d, 0x9d9, 0x97b, 0x925, 0x8d4, 0x889, 0x842, 0x800, 0x7c2, 0x788, 0x750, 0x71c,
          0x6eb, 0x6bd, 0x690, 0x666, 0x63e, 0x618, 0x5f4, 0x5d1, 0x5b0, 0x591, 0x572, 0x555,
          0x539, 0x51f, 0x505, 0x4ec, 0x4d5, 0x4be, 0x4a8, 0x492, 0x47e, 0x46a, 0x457, 0x444,
          0x432, 0x421, 0x410, 0x400]
PARTITIONS = ("Pow2", "Integer", "FractionalOdd", "FractionalEven")


def _remove_msb(v):
    if v <= 0xffff:
        check = 0x80 if v <= 0xff else 0x8000
    else:
        check = 0x800000 if v <= 0xffffff else 0x80000000
    for _ in range(8):
        if v & check:
            return v & ~check
        check >>= 1
    return 0


def _ceil(x):
    return (x & ~0xffff) + ONE if x & 0xffff else x


def edge_factor(factor, partition, max_factor=64, scale=1):
    """(effective factor, odd parity) for one edge after Metal's scale and maxTessellationFactor clamp and the
    partition's range and rounding. `factor` and `scale` must be exact binary fractions."""
    f = Fr(factor) * Fr(scale)
    if partition == "Pow2":
        f = min(max(f, 1), max_factor)
        p = 1
        while p < f:
            p *= 2
        return Fr(p), p == 1
    if partition == "Integer":
        f = Fr(-(-min(max(f, 1), max_factor) // 1))
        return f, f % 2 == 1
    if partition == "FractionalOdd":
        # Metal requires an even maxTessellationFactor here; the tessellator stops at the odd one below it.
        return min(max(f, 1), max_factor - 1 + max_factor % 2, 63), True
    if partition == "FractionalEven":
        return min(max(f, 2), max_factor), False
    raise ValueError(partition)


def edge_points(factor, partition, max_factor=64, scale=1):
    """The parameters (exact fractions in [0, 1], ascending) of the vertices on an outer edge."""
    f, odd = edge_factor(factor, partition, max_factor, scale)
    fx = f * ONE
    if fx.denominator != 1:
        raise ValueError(f"tessellation factor {f} is not a 16.16 fixed-point value")
    fx = int(fx)
    if odd:
        n = (_ceil(HALF + (fx + 1) // 2) * 2) >> 16
    else:
        n = ((_ceil((fx + 1) // 2) * 2) >> 16) + 1
    h = (fx + 1) // 2
    if odd or h == HALF:
        h += HALF
    fl, ce = h & ~0xffff, _ceil(h)
    frac = h - fl
    nhalf = ce >> 16
    if ce == fl:
        split = nhalf + 1
    elif odd:
        split = 0 if fl == ONE else (_remove_msb((fl >> 16) - 1) << 1) + 1
    else:
        split = (_remove_msb(fl >> 16) << 1) + 1
    nfloor, nceil = (fl * 2) >> 16, (ce * 2) >> 16
    if odd:
        nfloor, nceil = nfloor - 1, nceil - 1
    invf, invc = _RECIP[nfloor], _RECIP[nceil]

    def place(point):
        flip = point >= nhalf
        if flip:
            point = (nhalf << 1) - point - (1 if odd else 0)
        if point == nhalf:
            return HALF
        ic = point
        ifl = ic - 1 if point > split else ic
        loc = (ifl * invf * (ONE - frac) + ic * invc * frac + HALF) >> 16
        return ONE - loc if flip else loc

    return sorted(Fr(place(q), ONE) for q in range(n))
