"""Viewports that begin and end between two pixels.

Each of four viewports gets a triangle far larger than itself, which it cuts, and a rectangle inside it whose edges lie between pixels
too. Both show what the vertex function gave, the place in the viewport from -1 to 1, so a viewport that is moved to whole pixels shows
in the colours and one that is cut to whole pixels in the last row or column (mesa#3788).

A sample inside the viewport must be drawn. One outside, in a pixel that the viewport's edge cuts, is not checked: Metal clips the
triangle there, and a GPU that cuts by whole pixels may draw it. Everything farther out keeps the clear colour."""
import math
from fractions import Fraction as Fr

from cases.common import *  # noqa: F401,F403
import wire

FMT = "RGBA16Float"
X = Fr(1, 16)
W = H = 64
# x0, y0, x1, y1: the fraction at each end lies below or above a half, and at other eighths than the samples.
PORTS = [(2 + 5 * X, 3 + 11 * X, 26 + 13 * X, 24 + 3 * X), (34 + 13 * X, 2 + 3 * X, 60 + 5 * X, 27 + 11 * X),
         (3 + 11 * X, 33 + 5 * X, 29 + 3 * X, 60 + 13 * X), (36 + 3 * X, 34 + 13 * X, 61 + 11 * X, 61 + 5 * X)]
INNER = Fr(-9, 16), Fr(-5, 8), Fr(5, 8), Fr(11, 16)      # the rectangle, from -1 to 1 with y upwards

VS = """
struct V { float4 pos [[position]]; float2 at; };
vertex V @FN@(uint vid [[vertex_id]], constant float2 *p [[buffer(0)]]) { V o; o.pos = float4(p[vid], 0, 1); o.at = p[vid]; return o; }
"""
FS = """
struct V { float4 pos [[position]]; float2 at; };
fragment float4 @FN@(V in [[stage_in]], constant float &k [[buffer(0)]]) { return float4(in.at, k, 1); }
"""
VS_SHOW = "\nvertex float4 @FN@(uint vid [[vertex_id]]) { return float4(vid == 1 ? 3 : -1, vid == 2 ? 3 : -1, 0, 1); }\n"
# Every sample of a pixel beside the next.
FS_SHOW = """
fragment float4 @FN@(float4 pos [[position]], texture2d_ms<float> t [[texture(0)]]) {
    uint2 p = uint2(pos.xy); uint n = t.get_num_samples(); return t.read(uint2(p.x / n, p.y), p.x % n); }
"""


def scene(n):
    c = Case(f"viewport_fraction_{n}x", "viewport_fraction", f"four viewports that begin and end between pixels, {n} sample(s): what a "
             "viewport cuts, and a rectangle inside it, with the place in the viewport as colour", w=W, h=H)
    ms = c.texture(FMT, samples=n)
    p = c.pipeline(c.function(VS, "vertex"), c.function(FS, "fragment"), [FMT], samples=n, topo=wire.TOPO_TRIANGLE)
    x0, y0, x1, y1 = map(float, INNER)
    points = [(-5, -5), (15, -5), (-5, 15), (x0, y0), (x1, y0), (x0, y1), (x0, y1), (x1, y0), (x1, y1)]
    ops = [wire.render_pass([Attachment(ms, clear=CLEAR)], W, H, samples=n), wire.pipeline(p),
           wire.buffer(VERTEX, 0, c.buffer(b"".join(f32(*v) for v in points)))]
    img = Image(n * W, H, CLEAR)
    for i, (l, t, r, b) in enumerate(PORTS):
        ops += [wire.viewport(float(l), float(t), float(r - l), float(b - t))]
        for k, (start, count) in enumerate(((0, 3), (3, 6))):
            ops += [wire.set_bytes(FRAGMENT, 0, f32((2 * i + k + 1) / 8)), wire.draw(TRIANGLE, start, count)]
        inner = l + (r - l) * (INNER[0] + 1) / 2, t + (b - t) * (1 - INNER[3]) / 2, l + (r - l) * (INNER[2] + 1) / 2, t + (b - t) * (1 - INNER[1]) / 2
        for y in range(math.floor(t), math.ceil(b)):
            for x in range(math.floor(l), math.ceil(r)):
                at = [float(2 * (v + Fr(1, 2) - lo) / (hi - lo) - 1) for v, lo, hi in ((x, l, r), (y, t, b))]
                for s, (sx, sy) in enumerate(ref.SAMPLES[n]):
                    px, py = x + sx, y + sy
                    if min(abs(px - inner[0]), abs(px - inner[2]), abs(py - inner[1]), abs(py - inner[3]), abs(px - l), abs(px - r),
                           abs(py - t), abs(py - b)) < Fr(1, 64):
                        raise ValueError(f"{c.name}: an edge passes too close to sample {s} of pixel {x}, {y}")
                    k = inner[0] < px < inner[2] and inner[1] < py < inner[3]
                    img[n * x + s, y] = (at[0], -at[1], (2 * i + k + 1) / 8, 1.0) if l < px < r and t < py < b else None
    c.commit(ops, wire.end())
    shown = ms
    if n > 1:
        shown = c.texture(FMT, n * W, H)
        show = c.pipeline(c.function(VS_SHOW, "vertex"), c.function(FS_SHOW, "fragment"), [FMT], topo=wire.TOPO_TRIANGLE)
        c.commit(wire.render_pass([Attachment(shown, clear=PALETTE[5])], n * W, H), wire.pipeline(show), wire.texture(FRAGMENT, 0, ms),
                 wire.draw(TRIANGLE, 0, 3), wire.end())
    c.check("places", shown, FMT, img, tol=3e-3)
    return c


CASES = [lambda: scene(1), lambda: scene(4)]
