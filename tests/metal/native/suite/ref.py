"""Host reference for expected pixels.

Positions are window coordinates (pixels, y down, origin at the top-left corner of pixel 0,0).
Coverage is evaluated at pixel centres (or sample positions) with exact fractions. A centre that lies
exactly on an edge is ambiguous (the top-left rule is not part of the Metal contract): those pixels are
marked "don't care" (None) unless the case says otherwise.
"""
from fractions import Fraction as Fr

# Metal's default sample positions (MTLDevice.getDefaultSamplePositions), within the pixel.
SAMPLES = {
    1: [(Fr(1, 2), Fr(1, 2))],
    2: [(Fr(3, 4), Fr(3, 4)), (Fr(1, 4), Fr(1, 4))],
    4: [(Fr(3, 8), Fr(1, 8)), (Fr(7, 8), Fr(3, 8)), (Fr(1, 8), Fr(5, 8)), (Fr(5, 8), Fr(7, 8))],
    # Vulkan specification, "Standard sample locations".
    8: [(Fr(x, 16), Fr(y, 16)) for x, y in ((9, 5), (7, 11), (13, 9), (5, 3), (3, 13), (1, 7), (11, 15), (15, 1))],
}

DONT_CARE = None


def ndc(x, y, w, h, z=0.0):
    """Window position -> clip position (w = 1) for a full-target viewport."""
    return (2.0 * x / w - 1.0, 1.0 - 2.0 * y / h, float(z), 1.0)


class Image:
    """Expected values per pixel; None marks a pixel the check ignores."""

    def __init__(self, w, h, value):
        self.w, self.h = w, h
        self.px = [value] * (w * h)

    def __getitem__(self, xy):
        return self.px[xy[1] * self.w + xy[0]]

    def __setitem__(self, xy, v):
        self.px[xy[1] * self.w + xy[0]] = v

    def copy(self):
        o = Image(self.w, self.h, None)
        o.px = list(self.px)
        return o

    def map(self, f):
        o = self.copy()
        o.px = [None if p is None else f(p) for p in o.px]
        return o


def edge(a, b, p):
    return (b[0] - a[0]) * (p[1] - a[1]) - (b[1] - a[1]) * (p[0] - a[0])


def area(p0, p1, p2):
    """Twice the signed area in window coordinates (y down). Positive = clockwise as seen on screen."""
    return edge(p0, p1, p2)


def inside(tri, p):
    """1 inside, 0 outside, None exactly on an edge (ambiguous)."""
    p0, p1, p2 = [(Fr(x), Fr(y)) for x, y in tri]
    a = area(p0, p1, p2)
    if a == 0:
        return 0
    es = [edge(p0, p1, p), edge(p1, p2, p), edge(p2, p0, p)]
    if a < 0:
        es = [-e for e in es]
    if all(e > 0 for e in es):
        return 1
    if any(e < 0 for e in es):
        return 0
    return None


def front_facing(tri, winding_ccw=False):
    """Metal: clockwise on screen is front by default (MTLWindingClockwise)."""
    p0, p1, p2 = [(Fr(x), Fr(y)) for x, y in tri]
    cw = area(p0, p1, p2) > 0
    return cw != winding_ccw


def culled(tri, cull, winding_ccw=False):
    if cull == 0:
        return False
    front = front_facing(tri, winding_ccw)
    return front if cull == 1 else not front


def fill_tri(img, tri, value, x0=0, y0=0):
    """Paint `value` (or value(x, y)) where the triangle covers the pixel centre."""
    xs = [t[0] for t in tri]
    ys = [t[1] for t in tri]
    for y in range(max(0, int(min(ys)) - 1), min(img.h, int(max(ys)) + 2)):
        for x in range(max(0, int(min(xs)) - 1), min(img.w, int(max(xs)) + 2)):
            c = inside(tri, (Fr(2 * x + 1, 2), Fr(2 * y + 1, 2)))
            if c is None:
                img[x, y] = DONT_CARE
            elif c:
                img[x, y] = value(x, y) if callable(value) else value


def fill_rect(img, x0, y0, x1, y1, value):
    """Axis-aligned rectangle with integer corners: exactly the pixels [x0, x1) x [y0, y1)."""
    for y in range(max(0, y0), min(img.h, y1)):
        for x in range(max(0, x0), min(img.w, x1)):
            img[x, y] = value(x, y) if callable(value) else value


def rect_tris(x0, y0, x1, y1):
    """Two clockwise (front-facing) triangles covering a rectangle, as a triangle list."""
    return [(x0, y0), (x1, y0), (x1, y1), (x0, y0), (x1, y1), (x0, y1)]


def rect_strip(x0, y0, x1, y1):
    """Four vertices of a triangle strip; the first triangle is clockwise on screen."""
    return [(x0, y0), (x1, y0), (x0, y1), (x1, y1)]


def coverage(tri, x, y, samples):
    """Covered sample mask of pixel (x, y); None when a sample lies exactly on an edge."""
    mask = 0
    for i, (sx, sy) in enumerate(SAMPLES[samples]):
        c = inside(tri, (x + sx, y + sy))
        if c is None:
            return None
        mask |= c << i
    return mask


def interp(tri, attrs, x, y):
    """Screen-space (affine) barycentric interpolation at the pixel centre, w = 1 everywhere."""
    p = (Fr(2 * x + 1, 2), Fr(2 * y + 1, 2))
    p0, p1, p2 = [(Fr(a), Fr(b)) for a, b in tri]
    a = area(p0, p1, p2)
    l0, l1, l2 = edge(p1, p2, p) / a, edge(p2, p0, p) / a, edge(p0, p1, p) / a
    return tuple(float(l0 * Fr(a0) + l1 * Fr(a1) + l2 * Fr(a2)) for a0, a1, a2 in zip(*attrs))


def compare(func, a, b):
    """Metal compare function `func` applied as (incoming a) func (stored b)."""
    return {"Never": False, "Less": a < b, "Equal": a == b, "LessEqual": a <= b, "Greater": a > b,
            "NotEqual": a != b, "GreaterEqual": a >= b, "Always": True}[func]


def stencil_op(op, value, ref, write_mask=0xff):
    new = {"Keep": value, "Zero": 0, "Replace": ref, "IncrementClamp": min(value + 1, 255),
           "DecrementClamp": max(value - 1, 0), "Invert": ~value & 0xff, "IncrementWrap": (value + 1) & 0xff,
           "DecrementWrap": (value - 1) & 0xff}[op]
    return (value & ~write_mask & 0xff) | (new & write_mask)
