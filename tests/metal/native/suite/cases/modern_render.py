"""Modern render features: programmable blending ([[color(n)]] reads), raster order groups, imageblocks and tile
shaders, memoryless attachments, rasterization rate maps, vertex amplification and tier-2 bindless argument buffers.

Wire-runnable cases use a single BGRA8Unorm attachment where the feature allows, so the feature itself is what the
native path is tested on; MRT, integer and float variants are separate cases. Tile cases encode the pass layout and dispatch explicitly."""
from fractions import Fraction as Fr
import functools
from struct import pack

from cases.common import *  # noqa: F401,F403
import case as C
import ref
import formats
import wire
from wire import VERTEX, FRAGMENT, TRIANGLE, f32, u32

FMT = "BGRA8Unorm"


# helpers ------------------------------------------------------------------------------------------------------------

def u8(col):
    """unorm8 codes of an exact colour (components k/255)."""
    return tuple(int(round(v * 255)) for v in col)


def f8(codes):
    return tuple(k / 255 for k in codes)


def rects_buffer(c, rects, w=None, h=None):
    pts = []
    for r in rects:
        pts += ref.rect_tris(*r[:4])
    return c.buffer(C.clip_positions(pts, w or c.w, h or c.h))


def order(draws, stride):
    """Primitive ids k = instance * stride + vertex_id / 6 in Metal submission order: draws in order, instances in
    order within a draw, primitives in order within an instance."""
    out = []
    for start, count, instances in draws:
        for inst in range(instances):
            for prim in range(start // 6, (start + count) // 6):
                out.append((inst * stride + prim, prim))
    return out


def covers(r, x, y):
    return r[0] <= x < r[2] and r[1] <= y < r[3]


def k_draws(draws, stride):
    """Wire draws for VS_K (stride at vertex buffer 1)."""
    cmds = [wire.set_bytes(VERTEX, 1, u32(stride, 0, 0, 0))]
    for start, count, instances in draws:
        cmds.append(wire.draw(TRIANGLE, start, count, instances))
    return cmds


def half_exact(v):
    import struct
    return struct.unpack("<e", struct.pack("<e", v))[0] == v


# Positions at buffer 0; k = instance_id * stride + vertex_id / 6 (one id per rectangle), stride at buffer 1.
VS_K = """
struct V { float4 pos [[position]]; uint k [[flat]]; };
vertex V @FN@(uint vid [[vertex_id]], uint iid [[instance_id]], const device float4 *p [[buffer(0)]],
              constant uint &stride [[buffer(1)]]) {
    V o; o.pos = p[vid]; o.k = iid * stride + vid / 6; return o; }
"""

# Overlapping rectangles with integer corners (32x32 target), used by the ordering cases.
OVERLAP = [(0, 0, 20, 20), (4, 2, 26, 18), (8, 6, 32, 30), (2, 10, 22, 32), (12, 0, 28, 24), (6, 4, 30, 26),
           (0, 14, 18, 28), (10, 8, 24, 32)]
# draw 1: rects 0-3 x 3 instances, draw 2: rects 4-7 x 3 instances -> 24 primitives, k = inst * 8 + rect
OVERLAP_DRAWS = [(0, 24, 3), (24, 24, 3)]


# 1. programmable blending -----------------------------------------------------------------------------------------

FS_FETCH_OPS = """
fragment float4 @FN@(float4 dst [[color(0)]], constant uint &op [[buffer(0)]]) {
    switch (op) {
    case 0: return dst.gbra;                                   // rotate rgb
    case 1: return float4(1.0 - dst.rgb, dst.a);               // invert
    case 2: return float4(saturate(dst.rgb * 2.0), dst.a);     // double
    default: return float4(saturate(dst.rgb + 0.2), dst.a);   // add 51/255
    }
}
"""


def _op8(op, k):
    r, g, b, a = k
    if op == 0:
        return (g, b, r, a)
    if op == 1:
        return (255 - r, 255 - g, 255 - b, a)
    if op == 2:
        return (min(2 * r, 255), min(2 * g, 255), min(2 * b, 255), a)
    return (min(r + 51, 255), min(g + 51, 255), min(b + 51, 255), a)


def fbfetch_rmw_chain():
    c = Case("modern_fbfetch_rmw_chain", "modern", "programmable blending: six overlapping draws each read "
             "[[color(0)]] of a BGRA8Unorm target and write rotate/invert/double/add of it; every value stays on "
             "the 51/255 grid, so the chain is exact")
    t = c.texture(FMT)
    vs = c.function(C.VS_POS, "vertex")
    pid = c.pipeline(vs, c.function(FS_FETCH_OPS, "fragment"), [FMT])
    draws = [((0, 0, 40, 40), 0), ((8, 8, 48, 48), 1), ((16, 4, 60, 30), 2), ((4, 20, 30, 60), 3),
             ((24, 24, 64, 64), 0), ((10, 10, 54, 54), 1)]
    vb = rects_buffer(c, [r for r, _ in draws])
    clear = (0.2, 0.4, 0.6, 1.0)
    cmds = [target_pass(t, 64, 64, clear=clear), wire.pipeline(pid), wire.buffer(VERTEX, 0, vb)]
    for i, (_, op) in enumerate(draws):
        cmds += [wire.set_bytes(FRAGMENT, 0, u32(op, 0, 0, 0)), wire.draw(TRIANGLE, 6 * i, 6)]
    c.commit(cmds, wire.end())
    codes = Image(64, 64, u8(clear))
    for r, op in draws:
        ref.fill_rect(codes, *r, lambda x, y, op=op: _op8(op, codes[x, y]))
    c.check("color", t, FMT, codes.map(f8))
    return c


FS_FETCH_ORDER = """
struct V { float4 pos [[position]]; uint k [[flat]]; };
fragment float4 @FN@(V in [[stage_in]], float4 dst [[color(0)]]) {
    return (in.k & 1) ? float4(dst.g, dst.r, dst.b, dst.a) : dst.gbra;   // swap rg / rotate rgb: do not commute
}
"""


def fbfetch_ordered_overlap():
    c = Case("modern_fbfetch_ordered_overlap", "modern", "programmable blending ordering: 24 overlapping primitives "
             "(2 draws x 3 instances x 4 rects) each apply a channel permutation from S3 (swap rg or rotate rgb, "
             "non-commuting) to [[color(0)]]; exact only if fragments read-modify-write in submission order",
             w=32, h=32)
    t = c.texture(FMT)
    pid = c.pipeline(c.function(VS_K, "vertex"), c.function(FS_FETCH_ORDER, "fragment"), [FMT])
    vb = rects_buffer(c, OVERLAP)
    clear = (0.2, 0.6, 1.0, 1.0)
    c.commit(target_pass(t, 32, 32, clear=clear), wire.pipeline(pid), wire.buffer(VERTEX, 0, vb),
             k_draws(OVERLAP_DRAWS, 8), wire.end())
    img = Image(32, 32, clear)
    for k, rect in order(OVERLAP_DRAWS, 8):
        ref.fill_rect(img, *OVERLAP[rect], lambda x, y, k=k: (lambda d: (d[1], d[0], d[2], d[3]) if k & 1
                                                              else (d[1], d[2], d[0], d[3]))(img[x, y]))
    c.check("color", t, FMT, img)
    return c


FS_FETCH_UINT = """
struct V { float4 pos [[position]]; uint k [[flat]]; };
fragment uint @FN@(V in [[stage_in]], uint dst [[color(0)]]) { return dst * 3u + in.k + 1u; }
"""


def fbfetch_uint_rmw():
    c = Case("modern_fbfetch_uint_rmw", "modern", "programmable blending on an integer target: R32Uint "
             "[[color(0)]] read, x = 3x + k + 1 over 24 overlapping primitives (ordered, exact uint)", w=32, h=32)
    t = c.texture("R32Uint")
    pid = c.pipeline(c.function(VS_K, "vertex"), c.function(FS_FETCH_UINT, "fragment"), ["R32Uint"])
    vb = rects_buffer(c, OVERLAP)
    c.commit(target_pass(t, 32, 32, clear=(7, 0, 0, 0)), wire.pipeline(pid), wire.buffer(VERTEX, 0, vb),
             k_draws(OVERLAP_DRAWS, 8), wire.end())
    img = Image(32, 32, 7)
    for k, rect in order(OVERLAP_DRAWS, 8):
        ref.fill_rect(img, *OVERLAP[rect], lambda x, y, k=k: (img[x, y] * 3 + k + 1) & 0xffffffff)
    c.check("value", t, "R32Uint", img.map(lambda v: (v, 0, 0, 1)))
    return c


FS_FETCH_HALF = """
struct V { float4 pos [[position]]; uint k [[flat]]; };
fragment float4 @FN@(V in [[stage_in]], float4 dst [[color(0)]]) {
    return float4(fract(dst.r * 2.0 + 0.25 * float(in.k & 3u)), fract(dst.g * 3.0 + 0.125 * float(in.k)),
                  1.0 - dst.b, dst.a);
}
"""


def _half_op(d, k):
    return ((d[0] * 2 + Fr(k & 3, 4)) % 1, (d[1] * 3 + Fr(k, 8)) % 1, 1 - d[2], d[3])


def fbfetch_half_rmw():
    c = Case("modern_fbfetch_half_rmw", "modern", "programmable blending on RGBA16Float: [[color(0)]] read, "
             "(fract(2r + (k&3)/4), fract(3g + k/8), 1 - b, a) over 24 ordered overlapping primitives; every "
             "value stays on the 1/8 grid, exact in half", w=32, h=32)
    fmt = "RGBA16Float"
    t = c.texture(fmt)
    pid = c.pipeline(c.function(VS_K, "vertex"), c.function(FS_FETCH_HALF, "fragment"), [fmt])
    vb = rects_buffer(c, OVERLAP)
    clear = (Fr(1, 4), Fr(3, 8), Fr(1, 2), Fr(1))
    c.commit(target_pass(t, 32, 32, clear=[float(v) for v in clear]), wire.pipeline(pid), wire.buffer(VERTEX, 0, vb),
             k_draws(OVERLAP_DRAWS, 8), wire.end())
    img = Image(32, 32, clear)
    for k, rect in order(OVERLAP_DRAWS, 8):
        ref.fill_rect(img, *OVERLAP[rect], lambda x, y, k=k: _half_op(img[x, y], k))
    out = img.map(lambda v: tuple(float(x) for x in v))
    for p in out.px:
        if not all(half_exact(v) for v in p):
            raise ValueError(f"modern_fbfetch_half_rmw: {p} not exact in half")
    c.check("color", t, fmt, out)
    return c


FS_MRT_INIT = """
struct V { float4 pos [[position]]; uint k [[flat]]; };
struct O { float4 c0 [[color(0)]]; float4 c1 [[color(1)]]; };
fragment O @FN@(V in [[stage_in]], constant float4 *a [[buffer(0)]], constant float4 *b [[buffer(1)]]) {
    O o; o.c0 = a[in.k]; o.c1 = b[in.k]; return o; }
"""
# Reads attachment 1 while writing attachment 0, then read-modify-writes both.
FS_MRT_CROSS_UNORM = """
struct O { float4 c0 [[color(0)]]; float4 c1 [[color(1)]]; };
fragment O @FN@(float4 d0 [[color(0)]], float4 d1 [[color(1)]], constant uint &op [[buffer(0)]]) {
    O o;
    if (op == 0) { o.c0 = float4(1.0 - d1.rgb, 1.0); o.c1 = d1.gbra; }   // c0 from c1 only
    else         { o.c0 = d0.gbra; o.c1 = float4(d0.rgb, d1.a); }         // c1 from c0 only
    return o;
}
"""
FS_MRT_CROSS_HALF = """
struct O { float4 c0 [[color(0)]]; float4 c1 [[color(1)]]; };
fragment O @FN@(float4 d0 [[color(0)]], float4 d1 [[color(1)]], constant uint &op [[buffer(0)]]) {
    O o;
    if (op == 0) { o.c0 = float4(step(0.5, d1.rgb), 1.0); o.c1 = d1 * 2.0 + 0.25; }   // c0 from c1 only
    else         { o.c0 = d0.gbra; o.c1 = float4(step(0.5, d0.rgb) * 0.75, d1.a); }   // c1 from c0 only
    return o;
}
"""


def _mrt_case(name, fmt1):
    half = fmt1 == "RGBA16Float"
    c = Case(name, "modern", f"programmable blending with MRT (BGRA8Unorm + {fmt1}): a draw reads [[color(1)]] "
             "while writing attachment 0 (and RMWs attachment 1), then another reads [[color(0)]] into attachment 1",
             w=32, h=32)
    t0, t1 = c.texture(FMT), c.texture(fmt1)
    vs = c.function(VS_K, "vertex")
    p_init = c.pipeline(vs, c.function(FS_MRT_INIT, "fragment"), [FMT, fmt1])
    p_cross = c.pipeline(vs, c.function(FS_MRT_CROSS_HALF if half else FS_MRT_CROSS_UNORM, "fragment"), [FMT, fmt1])
    init = [(0, 0, 20, 32), (12, 0, 32, 20)]
    a_cols = [(0.2, 0.4, 0.6, 1.0), (0.8, 0.0, 1.0, 1.0)]
    b_cols = ([(0.25, 0.75, 1.0, 0.5), (0.75, 0.0, 0.25, 1.0)] if half
              else [(1.0, 0.6, 0.2, 0.4), (0.0, 0.8, 0.4, 1.0)])
    cross = [((4, 4, 28, 16), 0), ((8, 10, 24, 30), 1), ((0, 20, 16, 32), 0)]
    vb = rects_buffer(c, init + [r for r, _ in cross])
    ab, bb = c.buffer(C.float4s(a_cols)), c.buffer(C.float4s(b_cols))
    clear0, clear1 = (0.0, 0.0, 0.0, 1.0), ((0.75, 0.25, 0.0, 1.0) if half else (0.2, 0.2, 0.2, 1.0))
    cmds = [wire.render_pass([Attachment(t0, clear=clear0), Attachment(t1, clear=clear1)], 32, 32),
            wire.pipeline(p_init), wire.buffer(VERTEX, 0, vb), wire.buffer(FRAGMENT, 0, ab),
            wire.buffer(FRAGMENT, 1, bb), k_draws([(0, 12, 1)], 0), wire.pipeline(p_cross)]
    for i, (_, op) in enumerate(cross):
        cmds += [wire.set_bytes(FRAGMENT, 0, u32(op, 0, 0, 0)), wire.draw(TRIANGLE, 12 + 6 * i, 6)]
    c.commit(cmds, wire.end())
    i0, i1 = Image(32, 32, clear0), Image(32, 32, clear1)
    for k, r in enumerate(init):
        ref.fill_rect(i0, *r, a_cols[k])
        ref.fill_rect(i1, *r, b_cols[k])
    for r, op in cross:
        for y in range(r[1], r[3]):
            for x in range(r[0], r[2]):
                d0, d1 = i0[x, y], i1[x, y]
                if op == 0:
                    if half:
                        i0[x, y] = tuple(1.0 if v >= 0.5 else 0.0 for v in d1[:3]) + (1.0,)
                        i1[x, y] = tuple(v * 2.0 + 0.25 for v in d1)
                    else:
                        i0[x, y] = (1.0 - d1[0], 1.0 - d1[1], 1.0 - d1[2], 1.0)
                        i1[x, y] = (d1[1], d1[2], d1[0], d1[3])
                else:
                    i0[x, y] = (d0[1], d0[2], d0[0], d0[3])
                    i1[x, y] = (tuple(0.75 if v >= 0.5 else 0.0 for v in d0[:3]) if half else d0[:3]) + (d1[3],)
    if half:
        for p in i1.px:
            assert all(half_exact(v) for v in p), p
    else:
        for p in i0.px + i1.px:
            assert all(abs(v * 255 - round(v * 255)) < 1e-9 for v in p), p
    c.check("color0", t0, FMT, i0)
    c.check("color1", t1, fmt1, i1)
    return c


def fbfetch_mrt_unorm():
    return _mrt_case("modern_fbfetch_mrt_unorm", FMT)


def fbfetch_mrt_half():
    return _mrt_case("modern_fbfetch_mrt_half", "RGBA16Float")


# 2. raster order groups -------------------------------------------------------------------------------------------

FS_ROG_BUFFER = """
struct V { float4 pos [[position]]; uint k [[flat]]; };
fragment float4 @FN@(V in [[stage_in]], device uint *acc [[buffer(1), raster_order_group(0)]],
                     constant float4 &col [[buffer(0)]]) {
    uint i = uint(in.pos.y) * 32u + uint(in.pos.x);
    acc[i] = acc[i] * 3u + in.k + 1u;
    return col;
}
"""
FS_ROG_TEXTURE = """
struct V { float4 pos [[position]]; uint k [[flat]]; };
fragment float4 @FN@(V in [[stage_in]], texture2d<uint, access::read_write> acc [[texture(0), raster_order_group(0)]],
                     constant float4 &col [[buffer(0)]]) {
    uint2 p = uint2(in.pos.xy);
    uint v = acc.read(p).r * 3u + in.k + 1u;
    acc.write(uint4(v, 0u, 0u, 0u), p);
    return col;
}
"""


def _rog_expected():
    img = Image(32, 32, 0)
    for k, rect in order(OVERLAP_DRAWS, 8):
        ref.fill_rect(img, *OVERLAP[rect], lambda x, y, k=k: (img[x, y] * 3 + k + 1) & 0xffffffff)
    return img


def _rog_color(c, t, col):
    img = Image(32, 32, CLEAR)
    for r in OVERLAP:
        ref.fill_rect(img, *r, col)
    c.check("color", t, FMT, img)


def rog_buffer_ordered():
    c = Case("modern_rog_buffer_ordered", "modern", "raster order group on device memory: each of 24 overlapping "
             "primitives (2 draws x 3 instances) does acc[pixel] = 3*acc + k + 1 non-atomically; exact only if "
             "overlapping fragments are ordered (lost updates or reordering change the value)", w=32, h=32)
    t = c.texture(FMT)
    pid = c.pipeline(c.function(VS_K, "vertex"), c.function(FS_ROG_BUFFER, "fragment"), [FMT])
    vb = rects_buffer(c, OVERLAP)
    acc = c.buffer(bytes(32 * 32 * 4))
    col = (0.4, 0.8, 0.2, 1.0)
    c.commit(target_pass(t, 32, 32), wire.pipeline(pid), wire.buffer(VERTEX, 0, vb),
             wire.set_bytes(FRAGMENT, 0, f32(*col)), wire.buffer(FRAGMENT, 1, acc), k_draws(OVERLAP_DRAWS, 8),
             wire.end())
    exp = _rog_expected()
    c.check_buffer("acc", acc, 0, b"".join(pack("<I", v) for v in exp.px), wire.spec(wire.UNSIGNED, 4, 4, 32 * 4))
    _rog_color(c, t, col)
    return c


# the stress case: OVERLAP 8 times over in one vertex buffer (rectangle k % 8), 8 draws of 8 rectangles x 8 instances,
# stride 64: every one of the 512 primitives has its own k, so the accumulator also tells draws and instances apart
STRESS_DRAWS = [(d * 48, 48, 8) for d in range(8)]


def rog_buffer_stress():
    c = Case("modern_rog_buffer_stress", "modern", "raster order group stress on device memory: 512 overlapping "
             "primitives (8 draws x 8 instances x 8 rectangles, each its own k), up to 64 fragments a pixel in a draw, "
             "each doing acc[pixel] = 3*acc + k + 1 non-atomically; exact only if every overlapping fragment is "
             "ordered, across draws and instances", w=32, h=32)
    t = c.texture(FMT)
    pid = c.pipeline(c.function(VS_K, "vertex"), c.function(FS_ROG_BUFFER, "fragment"), [FMT])
    vb = rects_buffer(c, OVERLAP * 8)
    acc = c.buffer(bytes(32 * 32 * 4))
    col = (0.2, 0.4, 0.8, 1.0)
    c.commit(target_pass(t, 32, 32), wire.pipeline(pid), wire.buffer(VERTEX, 0, vb),
             wire.set_bytes(FRAGMENT, 0, f32(*col)), wire.buffer(FRAGMENT, 1, acc), k_draws(STRESS_DRAWS, 64),
             wire.end())
    exp = Image(32, 32, 0)
    for k, prim in order(STRESS_DRAWS, 64):
        ref.fill_rect(exp, *OVERLAP[prim % 8], lambda x, y, k=k: (exp[x, y] * 3 + k + 1) & 0xffffffff)
    c.check_buffer("acc", acc, 0, b"".join(pack("<I", v) for v in exp.px), wire.spec(wire.UNSIGNED, 4, 4, 32 * 4))
    _rog_color(c, t, col)
    return c


def rog_texture_ordered():
    c = Case("modern_rog_texture_ordered", "modern", "raster order group on a read_write R32Uint texture: "
             "acc = 3*acc + k + 1 per fragment over 24 overlapping primitives; exact only if ordered", w=32, h=32)
    t = c.texture(FMT)
    acc = c.texture("R32Uint", usage=wire.READ | wire.WRITE, storage=wire.SHARED)
    c.upload(acc, bytes(32 * 32 * 4), 32, 32)
    pid = c.pipeline(c.function(VS_K, "vertex"), c.function(FS_ROG_TEXTURE, "fragment"), [FMT])
    vb = rects_buffer(c, OVERLAP)
    col = (0.6, 0.2, 0.8, 1.0)
    c.commit(target_pass(t, 32, 32), wire.pipeline(pid), wire.buffer(VERTEX, 0, vb),
             wire.set_bytes(FRAGMENT, 0, f32(*col)), wire.texture(FRAGMENT, 0, acc), k_draws(OVERLAP_DRAWS, 8),
             wire.end())
    c.check("acc", acc, "R32Uint", _rog_expected().map(lambda v: (v, 0, 0, 1)))
    _rog_color(c, t, col)
    return c


# Raster order groups under 4x MSAA at pixel rate: which fragments does a raster order group order? Each layer
# tiles the target with triangles on a grid whose lines cross pixel interiors, so a pixel on a grid line gets one
# fragment from each triangle that covers any of its samples, and those fragments cover disjoint samples. Ordered per
# pixel (every fragment touching the pixel serialized, in submission order), acc and cnt below are exact. Ordered
# only per covered sample, fragments of one pixel with disjoint samples may overlap: the read-modify-write then can
# lose an update (cnt short) or run out of order (acc differs).
VS_TRI_K = """
struct V { float4 pos [[position]]; uint k [[flat]]; };
vertex V @FN@(uint vid [[vertex_id]], const device float4 *p [[buffer(0)]]) {
    V o; o.pos = p[vid]; o.k = vid / 3u; return o; }
"""
# spin: iterations of a dependent integer loop between the reads and the writes, to widen the race window; zero is 0
# at run time, so the loop result reaches both writes (it cannot be scheduled away) without changing their values.
# The fragment runs at pixel rate and updates one slot per sample its coverage mask ([[sample_mask]]) names: Apple's
# raster order groups order fragments that cover a common sample, not every fragment of a pixel (M3 G15S native,
# 12-16: per-pixel slots lost about 38% of the updates), so per-sample slots are exact under that guarantee.
FS_ROG_BUFFER_4X = """
struct V { float4 pos [[position]]; uint k [[flat]]; };
struct U { uint spin; uint zero; };
fragment float4 @FN@(V in [[stage_in]], uint mask [[sample_mask]],
                     device uint *acc [[buffer(1), raster_order_group(0)]],
                     device uint *cnt [[buffer(2), raster_order_group(0)]], constant U &u [[buffer(3)]],
                     constant float4 &col [[buffer(0)]]) {
    uint p = (uint(in.pos.y) * 32u + uint(in.pos.x)) * 4u;
    for (uint s = 0u; s < 4u; s++) {
        if ((mask & (1u << s)) == 0u)
            continue;
        uint a = acc[p + s];
        uint n = cnt[p + s];
        uint d = a ^ (n << 16) ^ in.k;
        for (uint j = 0u; j < u.spin; j++)
            d = d * 1664525u + 1013904223u;
        acc[p + s] = a * 3u + in.k + 1u + (d & u.zero);
        cnt[p + s] = n + 1u + (d & u.zero);
    }
    return col;
}
"""
# Layers: cell width and height, x and y origin, in sixteenths of a pixel, and the diagonal of each cell. Widths are
# 2 x odd and heights 4 x odd sixteenths, origins odd, so every vertex sits on an odd sixteenth and no 4x sample (even
# sixteenths) lies on a grid line. On a diagonal, (py - y0) * w = +-(px - x0) * h would need odd * w = odd * h, and w
# and h carry different powers of two: no sample lies on any edge, so coverage needs no fill rule (asserted).
ROG4X_LAYERS = [(2 * (21 + 2 * (l % 6)), 4 * (11 + 2 * (l % 3)), -(2 * ((l * 5) % 8) + 1), -(2 * ((l * 3 + 1) % 8) + 1),
                 l % 2) for l in range(16)]
ROG4X_SPINS = [0, 64, 512]


def _rog4x_triangles():
    """(layer, window-space triangle) in submission order; each layer tiles the whole 32x32 target."""
    tris = []
    for layer, (sw, sh, ox, oy, diag) in enumerate(ROG4X_LAYERS):
        for j in range((32 * 16 - oy) // sh + 2):
            for i in range((32 * 16 - ox) // sw + 2):
                x0, y0 = Fr(ox + i * sw, 16), Fr(oy + j * sh, 16)
                x1, y1 = x0 + Fr(sw, 16), y0 + Fr(sh, 16)
                if x1 <= 0 or y1 <= 0 or x0 >= 32 or y0 >= 32:
                    continue
                if diag:
                    pair = [[(x0, y0), (x1, y0), (x0, y1)], [(x1, y0), (x1, y1), (x0, y1)]]
                else:
                    pair = [[(x0, y0), (x1, y0), (x1, y1)], [(x0, y0), (x1, y1), (x0, y1)]]
                tris += [(layer, tri) for tri in pair]
    return tris


def _rog4x_coverage(tri16, x, y):
    """ref.coverage(tri, x, y, 4) in integer sixteenths (every vertex and sample sits on the 1/16 grid)."""
    (ax, ay), (bx, by), (cx, cy) = tri16
    area = (bx - ax) * (cy - ay) - (by - ay) * (cx - ax)
    mask = 0
    for i, (sx, sy) in enumerate(ROG4X_SAMPLES16):
        px, py = 16 * x + sx, 16 * y + sy
        es = ((bx - ax) * (py - ay) - (by - ay) * (px - ax), (cx - bx) * (py - by) - (cy - by) * (px - bx),
              (ax - cx) * (py - cy) - (ay - cy) * (px - cx))
        if area < 0:
            es = tuple(-e for e in es)
        if 0 in es and not any(e < 0 for e in es):
            return None
        mask |= int(all(e > 0 for e in es)) << i
    return mask


ROG4X_SAMPLES16 = [(int(sx * 16), int(sy * 16)) for sx, sy in ref.SAMPLES[4]]


@functools.lru_cache(maxsize=1)
def _rog4x_expected():
    """(acc, cnt, split): per sample slot ((y * 32 + x) * 4 + s), the values of the fragments covering that sample in
    submission order (every layer covers each sample once, so cnt is 16 everywhere); and per pixel the number of
    fragments that share their layer with another fragment of the same pixel (disjoint samples, which per-sample
    ordering leaves unordered: they touch disjoint slots)."""
    acc, cnt, split = [0] * (32 * 32 * 4), [0] * (32 * 32 * 4), Image(32, 32, 0)
    masks = {}
    for k, (layer, tri) in enumerate(_rog4x_triangles()):
        xs, ys = [p[0] for p in tri], [p[1] for p in tri]
        tri16 = [(int(p[0] * 16), int(p[1] * 16)) for p in tri]
        for y in range(max(0, int(min(ys)) - 1), min(32, int(max(ys)) + 2)):
            for x in range(max(0, int(min(xs)) - 1), min(32, int(max(xs)) + 2)):
                m = _rog4x_coverage(tri16, x, y)
                assert m is not None, ("a sample on an edge", k, x, y)
                if m:
                    masks.setdefault((layer, x, y), []).append(m)
                    for s in range(4):
                        if m >> s & 1:
                            i = (y * 32 + x) * 4 + s
                            cnt[i] += 1
                            acc[i] = (acc[i] * 3 + k + 1) & 0xffffffff
    for layer in range(len(ROG4X_LAYERS)):
        for y in range(32):
            for x in range(32):
                ms = masks.get((layer, x, y), [])
                union = 0
                for m in ms:
                    assert union & m == 0, ("a sample covered twice in one layer", layer, x, y)
                    union |= m
                assert union == 15, ("a sample left uncovered in one layer", layer, x, y)
                if len(ms) > 1:
                    split[x, y] += len(ms)
    return acc, cnt, split


def rog_buffer_ordered_4x():
    c = Case("modern_rog_buffer_ordered_4x", "modern", "raster order group on device memory under 4x MSAA at pixel "
             "rate: 16 layers of triangles whose edges cross pixel interiors, so one pixel gets fragments covering "
             "disjoint samples; for each sample in its [[sample_mask]] coverage, a fragment does acc = 3*acc + k + 1 "
             "and cnt += 1 non-atomically on that sample's slot around a dependent delay loop (spin 0, 64, 512, one "
             "pass each). Exact if the group orders the fragments that cover a common sample (Apple's guarantee; "
             "fragments with disjoint coverage touch disjoint slots); unordered, cnt loses updates or acc reorders",
             w=32, h=32)
    pts = [p for _, tri in _rog4x_triangles() for p in tri]
    vb = c.buffer(C.clip_positions(pts, 32, 32))
    ms = c.texture(FMT, samples=4, usage=wire.RENDER_TARGET)
    res = c.texture(FMT)
    pid = c.pipeline(c.function(VS_TRI_K, "vertex"), c.function(FS_ROG_BUFFER_4X, "fragment"), [FMT], samples=4)
    col = (0.2, 0.6, 0.4, 1.0)
    exp_acc, exp_cnt, _ = _rog4x_expected()
    spec = wire.spec(wire.UNSIGNED, 4, 4, 32 * 4 * 4)   # a row of 32 pixels x 4 sample slots
    for spin in ROG4X_SPINS:
        acc = c.buffer(bytes(32 * 32 * 4 * 4))
        cnt = c.buffer(bytes(32 * 32 * 4 * 4))
        c.commit(target_pass(ms, 32, 32, samples=4, resolve=res, store=wire.RESOLVE), wire.pipeline(pid),
                 wire.buffer(VERTEX, 0, vb), wire.set_bytes(FRAGMENT, 0, f32(*col)), wire.buffer(FRAGMENT, 1, acc),
                 wire.buffer(FRAGMENT, 2, cnt), wire.set_bytes(FRAGMENT, 3, u32(spin, 0, 0, 0)),
                 wire.draw(TRIANGLE, 0, len(pts)), wire.end())
        c.check_buffer(f"cnt_spin{spin}", cnt, 0, b"".join(pack("<I", v) for v in exp_cnt), spec)
        c.check_buffer(f"acc_spin{spin}", acc, 0, b"".join(pack("<I", v) for v in exp_acc), spec)
    # every layer covers every sample, so each resolved pixel averages four equal samples: exact
    c.check("color", res, FMT, Image(32, 32, col))
    return c


# A fragment texture write outside any raster order group: the fragment reads texture(0) and texture(3) and writes
# texture(1) (texture(2) unbound). Apple numbers the texture table (reads) and the PBE table (writes) densely over the
# textures the stage reads or writes, so the write is entry 1 of the PBE table and the second read entry 2 of the
# texture table: a driver that numbers either table by the stage's reads or writes alone, or by Metal slot, reads or
# writes the wrong texture. Four disjoint rectangles: no two fragments touch one pixel, so no ordering is needed.
FS_TEXTURE_WRITE = """
struct V { float4 pos [[position]]; uint k [[flat]]; };
fragment float4 @FN@(V in [[stage_in]], texture2d<float> a [[texture(0)]],
                     texture2d<float, access::write> dst [[texture(1)]], texture2d<float> b [[texture(3)]],
                     constant float4 &col [[buffer(0)]]) {
    uint2 p = uint2(in.pos.xy);
    float4 s = a.read(p), t = b.read(p);
    dst.write(float4(s.b, t.r, s.g, float(in.k % 6u) * 0.2), p);
    return col;
}
"""
DISJOINT = [(2, 2, 14, 14), (18, 2, 30, 14), (2, 18, 14, 30), (18, 18, 30, 30)]


def _texture_write_a(x, y):
    """unorm8 codes of texture(0) at (x, y)."""
    return ((x * 8) & 255, (y * 8) & 255, ((x + y) * 4) & 255, 255)


def _texture_write_b(x, y):
    """unorm8 codes of texture(3) at (x, y)."""
    return ((x * 5 + y * 3 + 7) & 255, 17, 34, 255)


def texture_write_fragment():
    c = Case("modern_texture_write_fragment", "modern", "fragment texture write without a raster order group: "
             "each fragment of four disjoint rectangles reads RGBA8Unorm texture(0) and texture(3) and writes their "
             "channels, with its primitive id in alpha, to a write-only RGBA8Unorm texture(1); pixels outside keep "
             "the uploaded contents", w=32, h=32)
    t = c.texture(FMT)
    a = c.texture("RGBA8Unorm", usage=wire.READ, storage=wire.SHARED)
    b = c.texture("RGBA8Unorm", usage=wire.READ, storage=wire.SHARED)
    dst = c.texture("RGBA8Unorm", usage=wire.READ | wire.WRITE, storage=wire.SHARED)
    for tex, codes in ((a, _texture_write_a), (b, _texture_write_b)):
        c.upload(tex, b"".join(bytes(codes(x, y)) for y in range(32) for x in range(32)), 32, 32)
    keep = (10, 20, 30, 40)
    c.upload(dst, bytes(keep) * (32 * 32), 32, 32)
    pid = c.pipeline(c.function(VS_K, "vertex"), c.function(FS_TEXTURE_WRITE, "fragment"), [FMT])
    vb = rects_buffer(c, DISJOINT)
    col = (0.2, 0.6, 1.0, 1.0)
    c.commit(target_pass(t, 32, 32), wire.pipeline(pid), wire.buffer(VERTEX, 0, vb),
             wire.set_bytes(FRAGMENT, 0, f32(*col)), wire.texture(FRAGMENT, 0, a), wire.texture(FRAGMENT, 1, dst),
             wire.texture(FRAGMENT, 3, b), k_draws([(0, 6 * len(DISJOINT), 1)], 8), wire.end())
    out, img = Image(32, 32, f8(keep)), Image(32, 32, CLEAR)
    for k, r in enumerate(DISJOINT):
        def written(x, y, k=k):
            _, green, blue, _ = _texture_write_a(x, y)
            return f8((blue, _texture_write_b(x, y)[0], green, k % 6 * 51))
        ref.fill_rect(out, *r, written)
        ref.fill_rect(img, *r, col)
    c.check("dst", dst, "RGBA8Unorm", out)
    c.check("color", t, FMT, img)
    return c


# The device-memory group with a depth attachment (accept form FD). The cleared depth 0.5 keeps the primitives with
# k % 3 == 2 out (VS_KZ puts them at 0.75, the rest at 0.25); the pass tests Less and writes no depth, so a fragment
# passes or fails on the cleared depth alone, whatever the GPU shades first.
VS_KZ = """
struct V { float4 pos [[position]]; uint k [[flat]]; };
vertex V @FN@(uint vid [[vertex_id]], uint iid [[instance_id]], const device float4 *p [[buffer(0)]],
              constant uint &stride [[buffer(1)]]) {
    V o; o.pos = p[vid]; o.k = iid * stride + vid / 6; o.pos.z = o.k % 3u == 2u ? 0.75 : 0.25; return o; }
"""
FS_ROG_BUFFER_EARLY = FS_ROG_BUFFER.replace("fragment float4", "[[early_fragment_tests]] fragment float4")
# Late tests (Apple's depth mode ANY): every fragment stores, then those with k % 4 == 0 discard; the others write
# their primitive's colour (on the 51/255 grid).
FS_ROG_BUFFER_DISCARD = """
struct V { float4 pos [[position]]; uint k [[flat]]; };
fragment float4 @FN@(V in [[stage_in]], device uint *acc [[buffer(1), raster_order_group(0)]]) {
    uint i = uint(in.pos.y) * 32u + uint(in.pos.x);
    acc[i] = acc[i] * 3u + in.k + 1u;
    if (in.k % 4u == 0u)
        discard_fragment();
    return float4(float(in.k % 6u) * 0.2, float((in.k / 6u) % 6u) * 0.2, 0.2, 1.0);
}
"""


def _rog_depth_case(name, fs, early, text):
    c = Case(name, "modern", text, w=32, h=32)
    t, dt = c.texture(FMT), c.texture("Depth32Float")
    raw = formats.DEPTH["Depth32Float"]
    pid = c.pipeline(c.function(VS_KZ, "vertex"), c.function(fs, "fragment"), [FMT], depth=raw)
    less = c.depth_stencil("Less", False)
    vb = rects_buffer(c, OVERLAP)
    acc = c.buffer(bytes(32 * 32 * 4))
    col = (0.4, 0.8, 0.2, 1.0)
    c.commit(target_pass(t, 32, 32, depth=Attachment(dt, clear=(0.5, 0, 0, 0))), wire.pipeline(pid), wire.dss(less),
             wire.buffer(VERTEX, 0, vb), wire.set_bytes(FRAGMENT, 0, f32(*col)), wire.buffer(FRAGMENT, 1, acc),
             k_draws(OVERLAP_DRAWS, 8), wire.end())
    acc_img, img = Image(32, 32, 0), Image(32, 32, CLEAR)
    for k, rect in order(OVERLAP_DRAWS, 8):
        passes = k % 3 != 2
        if early and not passes:
            continue
        ref.fill_rect(acc_img, *OVERLAP[rect], lambda x, y, k=k: (acc_img[x, y] * 3 + k + 1) & 0xffffffff)
        if not passes:
            continue
        if early:
            ref.fill_rect(img, *OVERLAP[rect], col)
        elif k % 4:
            ref.fill_rect(img, *OVERLAP[rect], f8((k % 6 * 51, k // 6 % 6 * 51, 51, 255)))
    c.check_buffer("acc", acc, 0, b"".join(pack("<I", v) for v in acc_img.px), wire.spec(wire.UNSIGNED, 4, 4, 32 * 4))
    c.check("color", t, FMT, img)
    c.check_raw("depth", dt, 4, wire.spec(wire.FLOAT, 4, 4, 32, 0.0), formats.depth_value(raw, 0.5) * 1024,
                [True] * 1024, 32, 32)
    return c


def rog_buffer_depth_early():
    return _rog_depth_case("modern_rog_buffer_depth_early", FS_ROG_BUFFER_EARLY, True,
                           "raster order group on device memory with a depth attachment and [[early_fragment_tests]]: "
                           "the 24 overlapping primitives of modern_rog_buffer_ordered, a third of them behind the "
                           "cleared depth; only the others store (acc = 3*acc + k + 1), in order, and draw")


def rog_buffer_depth_late():
    return _rog_depth_case("modern_rog_buffer_depth_late", FS_ROG_BUFFER_DISCARD, False,
                           "raster order group on device memory with a depth attachment, tests late: every one of "
                           "the 24 overlapping primitives stores (acc = 3*acc + k + 1) in order, then a quarter "
                           "discard and the third behind the cleared depth fail; the rest draw their colour")


# 3. imageblocks and tile shaders ----------------------------------------------------------------------------------

IB_DECL = """
struct IB { uint n [[raster_order_group(0)]]; };
struct FO { float4 c [[color(0)]]; IB ib [[imageblock_data]]; };
static float4 shade(uint n) { return float4(float(n % 6u) * 0.2, float((n / 6u) % 6u) * 0.2, 0.2, 1.0); }
"""
FS_IB_INIT = IB_DECL + """
fragment FO @FN@() { FO o; o.ib.n = 0u; o.c = shade(0u); return o; }
"""
FS_IB_ACC = IB_DECL + """
struct V { float4 pos [[position]]; uint k [[flat]]; };
fragment FO @FN@(V in [[stage_in]], IB ib [[imageblock_data]]) {
    FO o; o.ib.n = ib.n * 2u + in.k + 1u; o.c = shade(o.ib.n); return o; }
"""


def _shade(n):
    return ((n % 6) * 0.2, ((n // 6) % 6) * 0.2, 0.2, 1.0)


def _ib_scene(c):
    """Full-target init draw (n = 0), then n = 2n + k + 1 by 48 ordered primitives on a 64x64 target: the
    OVERLAP rects repeated in the four quadrants (k 0-31), then quadrant 1 again as 2 instances (stride 32)."""
    vs = c.function(VS_K, "vertex")
    p_init = c.pipeline(c.function(C.VS_POS, "vertex"), c.function(FS_IB_INIT, "fragment"), [FMT])
    p_acc = c.pipeline(vs, c.function(FS_IB_ACC, "fragment"), [FMT])
    full = c.buffer(C.clip_positions(ref.rect_tris(0, 0, 64, 64), 64, 64))
    rects = []                                          # OVERLAP repeated in the four 32x32 quadrants
    for q in range(4):
        rects += [(r[0] + 32 * (q % 2), r[1] + 32 * (q // 2), r[2] + 32 * (q % 2), r[3] + 32 * (q // 2))
                  for r in OVERLAP]
    vb = rects_buffer(c, rects)
    draws = [(0, 6 * 32, 1), (6 * 8, 6 * 8, 2)]          # all 32 rects, then quadrants 1-2 again as 2 instances
    cmds = [wire.pipeline(p_init), wire.buffer(VERTEX, 0, full), wire.draw(TRIANGLE, 0, 6),
            wire.pipeline(p_acc), wire.buffer(VERTEX, 0, vb), k_draws(draws, 32)]
    n = Image(64, 64, 0)
    for k, rect in order(draws, 32):
        ref.fill_rect(n, *rects[rect], lambda x, y, k=k: (n[x, y] * 2 + k + 1) & 0xffffffff)
    return cmds, n


def imageblock_fragment():
    c = Case("modern_imageblock_fragment", "modern", "explicit imageblock in fragment functions: a uint member in "
             "raster order group 0 ([[imageblock_data]] in and out, no attachment) is initialised by a full draw and "
             "updated n = 2n + k + 1 by 40 ordered overlapping primitives; the colour attachment shows shade(n)")
    t = c.texture(FMT)
    cmds, n = _ib_scene(c)
    c.commit(target_pass(t, 64, 64, tile_size=(16, 16), imageblock_sample_length=8), cmds, wire.end())
    c.check("color", t, FMT, n.map(_shade))
    return c


TS_AVERAGE = """
struct IB { float4 color [[color(0)]]; };
kernel void @FN@(imageblock<IB, imageblock_layout_implicit> img, ushort2 lid [[thread_position_in_threadgroup]],
                 ushort li [[thread_index_in_threadgroup]], threadgroup float4 *part [[threadgroup(0)]]) {
    part[li] = img.read(lid).color;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (ushort s = 128; s > 0; s >>= 1) {
        if (li < s) part[li] += part[li + s];
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    IB o; o.color = part[0] / 256.0;
    img.write(o, lid);
}
"""


def tile_average():
    c = Case("modern_tile_average", "modern", "tile shader: after the draws of a pass, a tile kernel reads the "
             "implicit imageblock (colour attachment 0), reduces each 16x16 tile in threadgroup memory and writes "
             "the tile average to every pixel; quarter-tile coverage with codes {0, 204} makes every average exact")
    t = c.texture(FMT)
    q = Quads(c, [FMT])
    A = (0.8, 0.0, 0.8, 1.0)
    clear = (0.0, 0.8, 0.0, 1.0)
    handles, quarters = [], {}
    for ty in range(4):
        for tx in range(4):
            m = (tx + 3 * ty) % 5                       # m/4 of the tile covered
            quarters[tx, ty] = m
            if m:
                handles.append(q.rect(16 * tx, 16 * ty, 16 * tx + 16, 16 * ty + 4 * m, A))
    ts = c.function(TS_AVERAGE, "tile")
    c.apple("tile_render", tile_function=ts, color_attachments=[{"pixel_format": FMT}], raster_sample_count=1,
            threadgroup_size_matches_tile_size=True)
    tp = c.tile_pipeline(ts, [FMT])
    c.commit(target_pass(t, 64, 64, clear=clear, tile_size=(16, 16), threadgroup_memory_length=4096),
             q.bind(), [q.draw(h) for h in handles], wire.pipeline(tp),
             wire.threadgroup_memory(wire.TILE_STAGE, 0, 4096), wire.dispatch_tile(16, 16), wire.end())
    img = Image(64, 64, None)
    for (tx, ty), m in quarters.items():
        avg = tuple(Fr(int(round(a * 255)) * m + int(round(b * 255)) * (4 - m), 4) for a, b in zip(A, clear))
        assert all(v.denominator == 1 for v in avg), avg
        ref.fill_rect(img, 16 * tx, 16 * ty, 16 * tx + 16, 16 * ty + 16, tuple(int(v) / 255 for v in avg))
    c.check("color", t, FMT, img)
    return c


TS_SUM = """
struct IB { uint n [[raster_order_group(0)]]; };
kernel void @FN@(imageblock<IB, imageblock_layout_explicit> img, ushort2 lid [[thread_position_in_threadgroup]],
                 ushort li [[thread_index_in_threadgroup]], uint2 tile [[threadgroup_position_in_grid]],
                 device uint *out [[buffer(0)]], threadgroup uint *part [[threadgroup(0)]]) {
    threadgroup_imageblock IB *p = img.data(lid);
    part[li] = p->n;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (ushort s = 128; s > 0; s >>= 1) {
        if (li < s) part[li] += part[li + s];
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    if (li == 0) out[tile.y * 4u + tile.x] = part[0];
    p->n = part[0];
}
"""


def tile_imageblock_sum():
    c = Case("modern_tile_imageblock_sum", "modern", "threadgroup imageblock in a tile shader: fragments build an "
             "explicit-layout imageblock value n per pixel (ordered overlap), then a tile kernel reads it through "
             "imageblock<IB, explicit>.data() (threadgroup_imageblock pointer), writes the 16x16 tile sum to a "
             "buffer and back into the imageblock; the colour attachment (shade(n) from the fragments) is stored")
    t = c.texture(FMT)
    cmds, n = _ib_scene(c)
    out = c.buffer(bytes(64))
    ts = c.function(TS_SUM, "tile")
    c.apple("tile_render", tile_function=ts, color_attachments=[{"pixel_format": FMT}], raster_sample_count=1,
            threadgroup_size_matches_tile_size=True)
    tp = c.tile_pipeline(ts, [FMT])
    c.commit(target_pass(t, 64, 64, tile_size=(16, 16), imageblock_sample_length=8, threadgroup_memory_length=1024),
             cmds, wire.pipeline(tp), wire.buffer(wire.TILE_STAGE, 0, out),
             wire.threadgroup_memory(wire.TILE_STAGE, 0, 1024), wire.dispatch_tile(16, 16), wire.end())
    sums = []
    for ty in range(4):
        for tx in range(4):
            sums.append(sum(n[x, y] for y in range(16 * ty, 16 * ty + 16) for x in range(16 * tx, 16 * tx + 16)))
    c.check_buffer("tile_sums", out, 0, b"".join(pack("<I", s & 0xffffffff) for s in sums),
                   wire.spec(wire.UNSIGNED, 4, 4, 64))
    c.check("color", t, FMT, n.map(_shade))
    return c


# 4. memoryless attachments ----------------------------------------------------------------------------------------

FS_MRT_WRITE1 = """
struct O { float4 c0 [[color(0)]]; float4 c1 [[color(1)]]; };
fragment O @FN@(float4 d0 [[color(0)]], constant float4 &col [[buffer(0)]]) { O o; o.c0 = d0; o.c1 = col; return o; }
"""
FS_MRT_RESOLVE1 = """
struct O { float4 c0 [[color(0)]]; float4 c1 [[color(1)]]; };
fragment O @FN@(float4 d1 [[color(1)]]) { O o; o.c0 = float4(1.0 - d1.rgb, 1.0); o.c1 = d1; return o; }
"""


def memoryless_fetch_mrt():
    c = Case("modern_memoryless_fetch_mrt", "modern", "memoryless colour attachment 1 (cleared, store DontCare) "
             "written by draws, then read with [[color(1)]] by a full-target draw that writes 1 - c1 to the stored "
             "attachment 0")
    t0 = c.texture(FMT)
    t1 = c.texture(FMT, usage=wire.RENDER_TARGET, storage=wire.MEMORYLESS)
    vs = c.function(C.VS_POS, "vertex")
    p_w = c.pipeline(vs, c.function(FS_MRT_WRITE1, "fragment"), [FMT, FMT])
    p_r = c.pipeline(vs, c.function(FS_MRT_RESOLVE1, "fragment"), [FMT, FMT])
    rects = [((4, 4, 40, 36), PALETTE[6]), ((20, 16, 60, 60), PALETTE[8]), ((0, 40, 24, 64), PALETTE[3])]
    vb = rects_buffer(c, [r for r, _ in rects] + [(0, 0, 64, 64)])
    cb = c.buffer(C.colors_block([col for _, col in rects]))
    clear1 = (0.2, 0.4, 0.6, 1.0)
    cmds = [wire.render_pass([Attachment(t0, clear=CLEAR),
                              Attachment(t1, clear=clear1, store=wire.STORE_DONT_CARE)], 64, 64),
            wire.pipeline(p_w), wire.buffer(VERTEX, 0, vb), wire.buffer(FRAGMENT, 0, cb)]
    for i in range(len(rects)):
        cmds += [wire.buffer_offset(FRAGMENT, 0, 256 * i), wire.draw(TRIANGLE, 6 * i, 6)]
    cmds += [wire.pipeline(p_r), wire.draw(TRIANGLE, 6 * len(rects), 6)]
    c.commit(cmds, wire.end())
    i1 = Image(64, 64, clear1)
    for r, col in rects:
        ref.fill_rect(i1, *r, col)
    c.check("color0", t0, FMT, i1.map(lambda d: (1.0 - d[0], 1.0 - d[1], 1.0 - d[2], 1.0)))
    return c


FS_ML_DUMP = """
fragment float4 @FN@(float4 pos [[position]], float4 d [[color(0)]], device uint *out [[buffer(1)]]) {
    uint4 q = uint4(rint(d * 255.0));
    out[uint(pos.y) * 64u + uint(pos.x)] = q.r | (q.g << 8) | (q.b << 16) | (q.a << 24);
    return d.gbra;
}
"""


def memoryless_fetch_single():
    c = Case("modern_memoryless_fetch_single", "modern", "single memoryless BGRA8Unorm attachment (store DontCare): "
             "draws write it, a full-target draw reads [[color(0)]] and copies the codes to a device buffer (the "
             "only way the contents leave the pass with one attachment)")
    t = c.texture(FMT, usage=wire.RENDER_TARGET, storage=wire.MEMORYLESS)
    q = Quads(c, [FMT])
    rects = [((4, 4, 40, 36), PALETTE[6]), ((20, 16, 60, 60), PALETTE[7]), ((0, 40, 24, 64), PALETTE[9])]
    hs = [q.rect(*r, col) for r, col in rects]
    full = q.rect(0, 0, 64, 64, PALETTE[0])        # geometry only: drawn with the dump pipeline
    p_d = c.pipeline(q.vs, c.function(FS_ML_DUMP, "fragment"), [FMT])
    out = c.buffer(bytes(64 * 64 * 4))
    clear = (0.2, 0.4, 0.6, 1.0)
    c.commit(target_pass(t, 64, 64, clear=clear, store=wire.STORE_DONT_CARE), q.bind(), [q.draw(h) for h in hs],
             wire.pipeline(p_d), wire.buffer(FRAGMENT, 1, out), wire.draw(TRIANGLE, full[0], full[1]), wire.end())
    img = Image(64, 64, clear)
    for r, col in rects:
        ref.fill_rect(img, *r, col)
    data = b""
    for p in img.px:
        k = u8(p)
        data += pack("<I", k[0] | k[1] << 8 | k[2] << 16 | k[3] << 24)
    c.check_buffer("codes", out, 0, data, wire.spec(wire.UNSIGNED, 4, 4, 64 * 4))
    return c


FS_FETCH_INV = """
fragment float4 @FN@(float4 dst [[color(0)]]) { return float4(1.0 - dst.rgb, dst.a); }
"""


def memoryless_msaa_resolve():
    c = Case("modern_memoryless_msaa_resolve", "modern", "memoryless 4x MSAA BGRA8Unorm attachment resolved "
             "(store Resolve) into a normal texture: rects, a triangle and an in-pass [[color(0)]] invert; "
             "interior pixels exact, partially covered triangle-edge pixels within 1 LSB (resolve averaging "
             "rounding is not specified)")
    ms = c.texture(FMT, samples=4, usage=wire.RENDER_TARGET, storage=wire.MEMORYLESS)
    res = c.texture(FMT)
    q = Quads(c, [FMT], samples=4)
    A, B = PALETTE[6], PALETTE[9]
    ra = q.rect(4, 4, 40, 40, A)
    tri = [(30, 20), (62, 4), (62, 62)]
    rt = q.tris(tri, B)
    inv = (0, 24, 20, 64)
    hinv = q.rect(*inv, A)                         # geometry only
    p_inv = c.pipeline(q.vs, c.function(FS_FETCH_INV, "fragment"), [FMT], samples=4)
    clear = (0.0, 0.0, 0.0, 1.0)
    c.commit(target_pass(ms, 64, 64, clear=clear, samples=4, resolve=res, store=wire.RESOLVE), q.bind(),
             q.draw(ra), q.draw(rt), wire.pipeline(p_inv), wire.draw(TRIANGLE, hinv[0], hinv[1]), wire.end())
    base = Image(64, 64, clear)
    ref.fill_rect(base, 4, 4, 40, 40, A)
    ref.fill_rect(base, *inv, lambda x, y: (1 - base[x, y][0], 1 - base[x, y][1], 1 - base[x, y][2], 1.0))
    interior, edges = base.copy(), Image(64, 64, None)
    for y in range(64):
        for x in range(64):
            m = ref.coverage(tri, x, y, 4)
            if m is None:
                interior[x, y] = None
            elif m == 15:
                interior[x, y] = B
            elif m:
                n = bin(m).count("1")
                bg = base[x, y]
                interior[x, y] = None
                edges[x, y] = tuple((n * b + (4 - n) * g) / 4 for b, g in zip(B, bg))
    c.check("interior", res, FMT, interior)
    c.check("edges", res, FMT, edges, tol=1)
    return c


# 5. rasterization rate maps ---------------------------------------------------------------------------------------

def vrr_two_zone():
    SW, SH, PW = 256, 64, 160
    c = Case("modern_vrr_two_zone", "modern", "rasterization rate map, screen 256x64, horizontal zones "
             "[1.0, 0.25], vertical [1.0]: physical target 160x64; screen x in [128, 256) maps to physical "
             "128 + (x - 128) / 4, so a rect edge at screen x = 132 covers exactly one physical column", w=PW, h=SH)
    t = c.texture(FMT, PW, SH)
    vs = c.function(C.VS_POS, "vertex")
    fs = c.function(C.FS_CONST, "fragment")
    pid = c.pipeline(vs, fs, [FMT])
    rects = [((0, 0, 132, 32), PALETTE[6]), ((100, 16, 204, 48), PALETTE[7]), ((140, 8, 256, 40), PALETTE[8]),
             ((60, 40, 148, 64), PALETTE[9])]
    vb = rects_buffer(c, [r for r, _ in rects], SW, SH)
    cb = c.buffer(C.colors_block([col for _, col in rects]))
    # modern-raster: RRM_NEW + C_RE_RATE_MAP replace the requires("rasterization rate maps") marker
    rid = c.new_id()
    c.records.append((wire.RRM_NEW, wire.rate_map_new(rid, SW, SH, [1.0, 0.25], [1.0])))
    cmds = [target_pass(t, PW, SH), wire.rate_map(rid), wire.viewport(0, 0, SW, SH), wire.pipeline(pid), wire.buffer(VERTEX, 0, vb),
            wire.buffer(FRAGMENT, 0, cb)]
    for i in range(len(rects)):
        cmds += [wire.buffer_offset(FRAGMENT, 0, 256 * i), wire.draw(TRIANGLE, 6 * i, 6)]
    c.commit(cmds, wire.end())
    img = Image(PW, SH, CLEAR)
    for px in range(PW):
        sx = Fr(2 * px + 1, 2) if px < 128 else 128 + (px - 128 + Fr(1, 2)) * 4
        for py in range(SH):
            sy = Fr(2 * py + 1, 2)
            for r, col in rects:
                if r[0] < sx < r[2] and r[1] < sy < r[3]:
                    img[px, py] = col
                elif sx in (r[0], r[2]) and r[1] <= sy <= r[3]:
                    img[px, py] = None
    c.check("physical", t, FMT, img)
    return c


# 6. vertex amplification ------------------------------------------------------------------------------------------

VS_AMP_LAYER = """
struct V { float4 pos [[position]]; uint layer [[render_target_array_index]]; float4 col [[flat]]; };
vertex V @FN@(uint vid [[vertex_id]], ushort amp [[amplification_id]], const device float4 *p [[buffer(0)]],
              constant float4 *cols [[buffer(1)]]) {
    V o; o.pos = p[vid] + float4(0.5 * float(amp), 0.0, 0.0, 0.0); o.layer = amp; o.col = cols[amp]; return o; }
"""
VS_AMP_VIEWPORT = """
struct V { float4 pos [[position]]; uint vp [[viewport_array_index]]; float4 col [[flat]]; };
vertex V @FN@(uint vid [[vertex_id]], ushort amp [[amplification_id]], const device float4 *p [[buffer(0)]],
              constant float4 *cols [[buffer(1)]]) {
    V o; o.pos = p[vid]; o.vp = amp; o.col = cols[amp]; return o; }
"""
FS_COL = """
struct V { float4 pos [[position]]; float4 col [[flat]]; };
fragment float4 @FN@(V in [[stage_in]]) { return in.col; }
"""


def _amp_pipeline(c, vs_src):
    vs = c.function(vs_src, "vertex")
    pid = c.pipeline(vs, c.function(FS_COL, "fragment"), [FMT], topo=wire.TOPO_TRIANGLE)
    c.apple_items[-1]["entry"]["max_vertex_amplification_count"] = 2
    return pid


def amplification_layers():
    c = Case("modern_amplification_layers", "modern", "vertex amplification x2: [[amplification_id]] selects "
             "[[render_target_array_index]] and shifts x by 0.5 clip (8 px); slice 0 and 1 of a 2-layer target "
             "get the rect at its own place and colour", w=32, h=32)
    t = c.texture(FMT, ttype=wire.TEX_2D_ARRAY, array=2)
    pid = _amp_pipeline(c, VS_AMP_LAYER)
    vb = rects_buffer(c, [(4, 4, 20, 28)])
    cols = [PALETTE[6], PALETTE[7]]
    c.commit(wire.render_pass([Attachment(t)], 32, 32, layers=2), wire.pipeline(pid), wire.buffer(VERTEX, 0, vb),
             wire.set_bytes(VERTEX, 1, C.float4s(cols)), wire.amplify(2), wire.draw(TRIANGLE, 0, 6), wire.end())
    for s in range(2):
        img = Image(32, 32, (0.0, 0.0, 0.0, 0.0))
        ref.fill_rect(img, 4 + 8 * s, 4, 20 + 8 * s, 28, cols[s])
        c.check(f"slice{s}", t, FMT, img, slice=s)
    return c


def amplification_viewports():
    c = Case("modern_amplification_viewports", "modern", "vertex amplification x2 with [[viewport_array_index]] = "
             "amplification id: one draw lands in the left and right viewport halves with its own colour",
             w=64, h=32)
    t = c.texture(FMT, 64, 32)
    pid = _amp_pipeline(c, VS_AMP_VIEWPORT)
    vb = rects_buffer(c, [(8, 8, 24, 28)], 32, 32)          # in viewport-local pixels of a 32x32 viewport
    cols = [PALETTE[8], PALETTE[9]]
    c.commit(target_pass(t, 64, 32, clear=(0.0, 0.0, 0.0, 0.0)), wire.pipeline(pid),
             wire.cmd(wire.C_RE_VIEWPORTS, u32(2, 0) + wire.f64(0, 0, 32, 32, 0, 1) + wire.f64(32, 0, 32, 32, 0, 1)),
             wire.buffer(VERTEX, 0, vb), wire.set_bytes(VERTEX, 1, C.float4s(cols)), wire.amplify(2), wire.draw(TRIANGLE, 0, 6),
             wire.end())
    img = Image(64, 32, (0.0, 0.0, 0.0, 0.0))
    for s in range(2):
        ref.fill_rect(img, 8 + 32 * s, 8, 24 + 32 * s, 28, cols[s])
    c.check("color", t, FMT, img)
    return c


VS_LAYER_INSTANCE = """
struct V { float4 pos [[position]]; uint layer [[render_target_array_index]]; float4 col [[flat]]; };
vertex V @FN@(uint vid [[vertex_id]], uint iid [[instance_id]], const device float4 *p [[buffer(0)]],
              constant float4 *cols [[buffer(1)]]) {
    V o; o.pos = p[vid + 6u * iid]; o.layer = iid; o.col = cols[iid]; return o; }
"""


def layered_library_released():
    c = Case("modern_layered_library_released", "modern", "a layered pass (2-layer target, [[render_target_array_index]] "
             "= instance id) through a pipeline whose functions and libraries were released once it was made, as an "
             "app's ARC releases them: each slice gets its own instance's rect and colour", w=32, h=32)
    t = c.texture(FMT, ttype=wire.TEX_2D_ARRAY, array=2)
    vs, fs = c.function(VS_LAYER_INSTANCE, "vertex"), c.function(FS_COL, "fragment")
    pid = c.pipeline(vs, fs, [FMT], topo=wire.TOPO_TRIANGLE)
    c.release_function(vs)
    c.release_function(fs)
    rects = [(4, 4, 20, 28), (12, 2, 30, 16)]
    vb = rects_buffer(c, rects)
    cols = [PALETTE[6], PALETTE[7]]
    c.commit(wire.render_pass([Attachment(t)], 32, 32, layers=2), wire.pipeline(pid), wire.buffer(VERTEX, 0, vb),
             wire.set_bytes(VERTEX, 1, C.float4s(cols)), wire.draw(TRIANGLE, 0, 6, instances=2), wire.end())
    for s in range(2):
        img = Image(32, 32, (0.0, 0.0, 0.0, 0.0))
        ref.fill_rect(img, *rects[s], cols[s])
        c.check(f"slice{s}", t, FMT, img, slice=s)
    return c

# 7. tier-2 argument buffers and bindless --------------------------------------------------------------------------

NT, NB = 128, 128
FS_BINDLESS = f"""
struct Args {{ array<texture2d<float>, {NT}> tex; device const float4 *bufs[{NB}]; }};
fragment float4 @FN@(float4 pos [[position]], constant Args &a [[buffer(0)]], constant uint &base [[buffer(1)]]) {{
    uint cell = (uint(pos.y) / 4u) * 16u + uint(pos.x) / 4u;
    uint ti = (cell * 37u + base * 11u) & {NT - 1}u;
    uint bi = (cell * 53u + base * 7u + 5u) & {NB - 1}u;
    return float4(a.tex[ti].read(uint2(0, 0)).rg, a.bufs[bi]->b, 1.0);
}}
"""


def _tex_col(i):
    return (((i * 3) % 6) * 0.2, (((i // 6) + i) % 6) * 0.2, 0.0, 1.0)


def _buf_b(i):
    return ((i * 5 + 1) % 6) * 0.2


def bindless_textures_buffers():
    c = Case("modern_bindless_textures_buffers", "modern", f"tier-2 bindless: an argument buffer with {NT} texture "
             f"resource IDs and {NB} buffer GPU addresses, indexed per pixel (4x4 cells) and per draw (setFragmentBytes "
             "base per quadrant); r,g from the texture, b from the buffer; all resources resident via useResource")
    t = c.texture(FMT)
    pid = c.pipeline(c.function(C.VS_POS, "vertex"), c.function(FS_BINDLESS, "fragment"), [FMT])
    texs, bufs = [], []
    for i in range(NT):
        tx = c.texture("RGBA8Unorm", 1, 1, usage=wire.READ, storage=wire.SHARED)
        c.upload(tx, bytes(u8(_tex_col(i))), 1, 1)
        texs.append(tx)
    for i in range(NB):
        bufs.append(c.buffer(f32(0.0, 0.0, _buf_b(i), 0.0)))
    args = c.buffer(bytes(8 * (NT + NB)))
    for i, tx in enumerate(texs):
        c.patch(args, 8 * i, tx)
    for i, b in enumerate(bufs):
        c.patch(args, 8 * NT + 8 * i, b)
    quads = [(0, 0, 32, 32), (32, 0, 64, 32), (0, 32, 32, 64), (32, 32, 64, 64)]
    vb = rects_buffer(c, quads)
    cmds = [target_pass(t, 64, 64), wire.pipeline(pid), wire.buffer(VERTEX, 0, vb), wire.buffer(FRAGMENT, 0, args),
            [wire.use(x, is_texture=True) for x in texs], [wire.use(b) for b in bufs]]
    for base in range(4):
        cmds += [wire.set_bytes(FRAGMENT, 1, u32(base, 0, 0, 0)), wire.draw(TRIANGLE, 6 * base, 6)]
    c.commit(cmds, wire.end())
    img = Image(64, 64, CLEAR)
    for base, r in enumerate(quads):
        def px(x, y, base=base):
            cell = (y // 4) * 16 + x // 4
            tc = _tex_col((cell * 37 + base * 11) & (NT - 1))
            return (tc[0], tc[1], _buf_b((cell * 53 + base * 7 + 5) & (NB - 1)), 1.0)
        ref.fill_rect(img, *r, px)
    c.check("color", t, FMT, img)
    return c


VS_ARG_INST = """
struct VArgs { device const float4 *pos[16]; };
struct V { float4 pos [[position]]; uint inst [[flat]]; };
vertex V @FN@(uint vid [[vertex_id]], uint iid [[instance_id]], constant VArgs &a [[buffer(1)]]) {
    V o; o.pos = a.pos[iid][vid]; o.inst = iid; return o; }
"""
FS_ARG_INST = """
struct FArgs { array<texture2d<float>, 16> tex; };
struct V { float4 pos [[position]]; uint inst [[flat]]; };
fragment float4 @FN@(V in [[stage_in]], constant FArgs &a [[buffer(0)]]) {
    return a.tex[(in.inst * 5u + 3u) & 15u].read(uint2(0, 0)); }
"""


def argbuf_instance_index():
    c = Case("modern_argbuf_instance_index", "modern", "tier-2 argument buffers indexed per instance: the vertex "
             "stage reads positions through pos[instance_id] (16 GPU addresses), the fragment stage reads "
             "tex[(5*instance + 3) & 15] (16 resource IDs); 16 instances in one draw")
    t = c.texture(FMT)
    pid = c.pipeline(c.function(VS_ARG_INST, "vertex"), c.function(FS_ARG_INST, "fragment"), [FMT])
    cols = [PALETTE[i % 12] if i < 12 else (0.2 * (i - 11), 0.4, 0.8, 1.0) for i in range(16)]
    texs = []
    for col in cols:
        tx = c.texture("RGBA8Unorm", 1, 1, usage=wire.READ, storage=wire.SHARED)
        c.upload(tx, bytes(u8(col)), 1, 1)
        texs.append(tx)
    rects = [(16 * (i % 4) + 2, 16 * (i // 4) + 2, 16 * (i % 4) + 14 - (i % 3), 16 * (i // 4) + 14) for i in range(16)]
    pbufs = [rects_buffer(c, [r]) for r in rects]
    vargs = c.buffer(bytes(8 * 16))
    for i, b in enumerate(pbufs):
        c.patch(vargs, 8 * i, b)
    fargs = c.buffer(bytes(8 * 16))
    for i, tx in enumerate(texs):
        c.patch(fargs, 8 * i, tx)
    c.commit(target_pass(t, 64, 64), wire.pipeline(pid), wire.buffer(VERTEX, 1, vargs),
             wire.buffer(FRAGMENT, 0, fargs), [wire.use(b) for b in pbufs], [wire.use(x, is_texture=True) for x in texs],
             wire.draw(TRIANGLE, 0, 6, instances=16), wire.end())
    img = Image(64, 64, CLEAR)
    for i, r in enumerate(rects):
        ref.fill_rect(img, *r, cols[(i * 5 + 3) & 15])
    c.check("color", t, FMT, img)
    return c


# 8. render passes with no attachment ------------------------------------------------------------------------------

FS_ATTLESS = """
struct U { uint bit; uint w; };
fragment void @FN@(float4 pos [[position]], constant U &u [[buffer(0)]], device atomic_uint *seen [[buffer(1)]]) {
    atomic_fetch_or_explicit(&seen[uint(pos.y) * u.w + uint(pos.x)], u.bit, memory_order_relaxed);
}
"""
ATTLESS_W, ATTLESS_H = 64, 64
ATTLESS_SCISSOR = (12, 20, 24, 16)  # x, y, w, h: pixels 12-35 by 20-35
# A triangle whose edges cross pixel interiors and leave the scissor on every side. Vertices sit on odd sixteenths of a
# pixel and the 4x samples on even ones; no sample or pixel centre lies on an edge (asserted), so no fill rule enters.
ATTLESS_TRI = [(Fr(151, 16), Fr(291, 16)), (Fr(629, 16), Fr(371, 16)), (Fr(311, 16), Fr(629, 16))]


@functools.lru_cache(maxsize=1)
def _attless_expected():
    """(seen, differ): per pixel, bit 0 where the full-target quad drew inside the scissor and bit 1 where the
    triangle covers any of the pixel's four samples inside it (pixel-rate shading at 4x runs a fragment for any
    covered sample); and the scissored pixels where that differs from a centre-sampled (1x) raster."""
    seen = Image(ATTLESS_W, ATTLESS_H, 0)
    sx, sy, sw, sh = ATTLESS_SCISSOR
    differ = 0
    for y in range(sy, sy + sh):
        for x in range(sx, sx + sw):
            mask = ref.coverage(ATTLESS_TRI, x, y, 4)
            centre = ref.inside(ATTLESS_TRI, (x + Fr(1, 2), y + Fr(1, 2)))
            assert mask is not None and centre is not None, ("a sample or centre on an edge", x, y)
            seen[x, y] = 1 | (2 if mask else 0)
            differ += bool(mask) != bool(centre)
    return seen, differ


def attachmentless_msaa4():
    w, h = ATTLESS_W, ATTLESS_H
    c = Case("modern_attachmentless_msaa4", "modern", "render pass with no attachment at 4x: renderTargetWidth and "
             "renderTargetHeight 64, defaultRasterSampleCount 4, a pipeline with no colour, depth or stencil format "
             "and rasterSampleCount 4, scissor 24x16 at (12, 20). A void fragment function ORs its draw's bit into a "
             "per-pixel device word: a full-target quad (bit 0), then a triangle whose edges cross pixel interiors "
             "(bit 1, set where any of the 4 samples is covered). Exact only if the pass rasterizes at 4 samples "
             "within its 64x64 area and the scissor. Borealis took such a pass's render area as the device maximum "
             "(a 4x layout's empty sample counted as an attachment): the kernel refused the submit (E2BIG on G16, "
             "ERANGE job failure on G17P)", w=w, h=h)
    seen = c.buffer(bytes(w * h * 4))
    quad = c.buffer(C.clip_positions(ref.rect_tris(0, 0, w, h), w, h))
    tri = c.buffer(C.clip_positions(ATTLESS_TRI, w, h))
    pid = c.pipeline(c.function(C.VS_POS, "vertex"), c.function(FS_ATTLESS, "fragment"), (), samples=4)
    c.commit(wire.render_pass([], w, h, samples=4), wire.pipeline(pid), wire.scissor(*ATTLESS_SCISSOR),
             wire.buffer(FRAGMENT, 1, seen),
             wire.buffer(VERTEX, 0, quad), wire.set_bytes(FRAGMENT, 0, u32(1, w)), wire.draw(TRIANGLE, 0, 6),
             wire.buffer(VERTEX, 0, tri), wire.set_bytes(FRAGMENT, 0, u32(2, w)), wire.draw(TRIANGLE, 0, 3),
             wire.end())
    exp, _ = _attless_expected()
    c.check_buffer("seen", seen, 0, b"".join(pack("<I", v) for v in exp.px), wire.spec(wire.UNSIGNED, 4, 4, w * 4))
    return c


MODERN_CASES = [fbfetch_rmw_chain, fbfetch_ordered_overlap, fbfetch_uint_rmw, fbfetch_half_rmw, fbfetch_mrt_unorm,
                fbfetch_mrt_half, rog_buffer_ordered, rog_texture_ordered, rog_buffer_stress, texture_write_fragment,
                rog_buffer_ordered_4x, rog_buffer_depth_early, rog_buffer_depth_late, imageblock_fragment, tile_average,
                tile_imageblock_sum, memoryless_fetch_mrt, memoryless_fetch_single, memoryless_msaa_resolve,
                vrr_two_zone, amplification_layers, amplification_viewports, layered_library_released,
                bindless_textures_buffers, argbuf_instance_index, attachmentless_msaa4]
