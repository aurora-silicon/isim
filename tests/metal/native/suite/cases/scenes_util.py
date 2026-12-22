"""Helpers for the scenes family: matrices as a Metal app builds them, float rounding, convex polygon
distances, unorm8 rounding ranges and half-exact blending."""
import math
from fractions import Fraction as Fr
from struct import pack, unpack

from wire import f32


# floats ----------------------------------------------------------------------------------------------------------
def f32r(v):
    """v rounded to float32, as a uniform holds it."""
    return unpack("<f", pack("<f", v))[0]


def f16r(v):
    """v rounded to half."""
    return unpack("<e", pack("<e", v))[0]


def half_exact(v):
    """Whether the rational v is exactly a finite half."""
    f = float(v)
    return abs(f) <= 65504 and Fr(f16r(f)) == Fr(v)


# matrices (row-major lists; Metal's float4x4 is column-major in memory) ------------------------------------------
IDENTITY = [[1.0 if i == j else 0.0 for j in range(4)] for i in range(4)]


def mat_mul(a, b):
    return [[sum(a[i][k] * b[k][j] for k in range(4)) for j in range(4)] for i in range(4)]


def mat_vec(m, v):
    return [sum(m[i][k] * v[k] for k in range(4)) for i in range(4)]


def pack_mat(m):
    """float4x4 bytes: four columns."""
    return b"".join(f32(m[0][j], m[1][j], m[2][j], m[3][j]) for j in range(4))


def translate(x, y, z):
    m = [row[:] for row in IDENTITY]
    m[0][3], m[1][3], m[2][3] = x, y, z
    return m


def rot_x(c, s):
    return [[1, 0, 0, 0], [0, c, -s, 0], [0, s, c, 0], [0, 0, 0, 1]]


def rot_y(c, s):
    return [[c, 0, s, 0], [0, 1, 0, 0], [-s, 0, c, 0], [0, 0, 0, 1]]


def ortho(l, r, b, t, n, f):
    """Right-handed view space (camera looks down -z) to Metal clip space (z in [0, 1])."""
    return [[2 / (r - l), 0, 0, -(r + l) / (r - l)], [0, 2 / (t - b), 0, -(t + b) / (t - b)],
            [0, 0, -1 / (f - n), -n / (f - n)], [0, 0, 0, 1]]


def to_window(clip, w, h):
    """Clip position (any w) -> (x, y, z) in window pixels for a full-target viewport."""
    x, y, z = clip[0] / clip[3], clip[1] / clip[3], clip[2] / clip[3]
    return ((x + 1) * w / 2, (1 - y) * h / 2, z)


# geometry --------------------------------------------------------------------------------------------------------
def seg_dist(p, a, b):
    ax, ay = b[0] - a[0], b[1] - a[1]
    t = ((p[0] - a[0]) * ax + (p[1] - a[1]) * ay) / (ax * ax + ay * ay)
    t = min(max(t, 0.0), 1.0)
    return math.hypot(p[0] - a[0] - t * ax, p[1] - a[1] - t * ay)


def line_dist(p, a, b, inside):
    """Signed distance from p to the line ab, positive on the side of the point `inside`."""
    nx, ny = -(b[1] - a[1]), b[0] - a[0]
    ln = math.hypot(nx, ny)
    d = ((p[0] - a[0]) * nx + (p[1] - a[1]) * ny) / ln
    s = (inside[0] - a[0]) * nx + (inside[1] - a[1]) * ny
    return d if s > 0 else -d


def poly_depth(poly, p):
    """For a convex polygon: the distance from p to the boundary, positive inside, negative (a lower bound of
    the true distance) outside."""
    cx = sum(q[0] for q in poly) / len(poly)
    cy = sum(q[1] for q in poly) / len(poly)
    return min(line_dist(p, poly[i], poly[(i + 1) % len(poly)], (cx, cy)) for i in range(len(poly)))


# unorm8 ----------------------------------------------------------------------------------------------------------
def unorm8_choices(v, band=0.3):
    """Stored unorm8 values a GPU may produce for the exact value v (in [0, 1]) when its arithmetic carries an
    error of up to `band` LSB: one value, or two when v * 255 lies within `band` of a rounding boundary."""
    s = min(max(Fr(v), Fr(0)), Fr(1)) * 255
    lo = math.floor(s - Fr(band) + Fr(1, 2))
    hi = math.floor(s + Fr(band) + Fr(1, 2))
    return max(lo, 0), min(hi, 255)


def safe_unorm8(v, band=0.1):
    lo, hi = unorm8_choices(v, band)
    return lo if lo == hi else None


# rectangles drawn as two triangles -------------------------------------------------------------------------------
def diagonal_clear(x0, y0, x1, y1):
    """A rectangle split along its (x0,y0)-(x1,y1) diagonal has no pixel centre on that diagonal when one side is
    even and the other odd: (2i+1)H = (2j+1)W has no solution then. Blending would count such a pixel twice if a
    rasterizer let both triangles cover it, so blended cases keep to these rectangles."""
    return ((x1 - x0) + (y1 - y0)) % 2 == 1
