"""Modern family-table features: non-uniform threadgroups, layered rendering into array and cube targets, viewport
and scissor arrays, multisample depth and stencil resolve filters, float atomics and stencil feedback.

Every check is exact: compute records are integers (or floats that are small integers or binary fractions),
colours are unorm8 palette values on integer pixel corners, depth values are binary fractions and stencil values
are bytes. MSAA rectangles put their edges on odd sixteenths of a pixel (never on a sample position), so the
per-sample host model of cases/msaa.py gives each resolved depth or stencil exactly; a pixel the model marks
ambiguous is don't-care."""
from struct import pack

from cases.common import *  # noqa: F401,F403
from cases.msaa import Geo, MS, X, col
import case as C
from formats import DEPTH
import formats
import ref
import wire
from wire import VERTEX, FRAGMENT, TRIANGLE, u32

FMT = "RGBA8Unorm"
GRAY = (0.2, 0.2, 0.2, 1.0)
SENTINEL = 0xDEADBEEF


def u32s(v):
    return pack(f"<{len(v)}I", *v)


def f32s(v):
    return pack(f"<{len(v)}f", *v)


def check_u32(c, label, buf, data):
    c.check_buffer(label, buf, 0, data, wire.spec(wire.UNSIGNED, 4, 4, 4))


def check_f32(c, label, buf, data):
    c.check_buffer(label, buf, 0, data, wire.spec(wire.FLOAT, 4, 4, 4))


def _ceil(a, b):
    return (a + b - 1) // b


# 1. non-uniform threadgroups ------------------------------------------------------------------------------------

GRID3, GROUP3 = (13, 7, 3), (4, 4, 2)
KS_NONUNIFORM_3D = f"""
struct R {{ uint4 v[8]; }};
kernel void @FN@(device R *out [[buffer(0)]], uint3 gid [[thread_position_in_grid]],
                 uint3 tg [[threadgroup_position_in_grid]], uint3 tpos [[thread_position_in_threadgroup]],
                 uint3 tptg [[threads_per_threadgroup]], uint3 dtptg [[dispatch_threads_per_threadgroup]],
                 uint3 tpg [[threads_per_grid]], uint3 tgpg [[threadgroups_per_grid]]) {{
    threadgroup atomic_uint n;
    if (tpos.x == 0u && tpos.y == 0u && tpos.z == 0u) atomic_store_explicit(&n, 0u, memory_order_relaxed);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    atomic_fetch_add_explicit(&n, 1u, memory_order_relaxed);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    uint i = (gid.z * {GRID3[1]}u + gid.y) * {GRID3[0]}u + gid.x;
    R r;
    r.v[0] = uint4(gid, 0x100u);
    r.v[1] = uint4(tg, 0x101u);
    r.v[2] = uint4(tpos, 0x102u);
    r.v[3] = uint4(tptg, 0x103u);
    r.v[4] = uint4(dtptg, 0x104u);
    r.v[5] = uint4(tpg, 0x105u);
    r.v[6] = uint4(tgpg, 0x106u);
    r.v[7] = uint4(atomic_load_explicit(&n, memory_order_relaxed), i, 0u, 0x107u);
    out[i] = r;
}}
"""


def modern_nonuniform_threads_3d():
    grid, group = GRID3, GROUP3
    c = Case("modern_nonuniform_threads_3d", "modern", f"dispatchThreads {grid} with threadsPerThreadgroup {group} "
             "(non-uniform: partial groups on every axis); each thread stores its grid/threadgroup positions, "
             "threads_per_threadgroup (the partial group's own size), dispatch_threads_per_threadgroup (the stated "
             "size), threads_per_grid, threadgroups_per_grid and the threadgroup's thread count (threadgroup atomic "
             "after a barrier) at its linear grid index; 8 records past the grid stay at the sentinel")
    n = grid[0] * grid[1] * grid[2]
    extra = 8
    out = c.buffer(u32s([SENTINEL] * (32 * (n + extra))))
    pid = c.compute_pipeline(c.function(KS_NONUNIFORM_3D, "kernel"))
    c.commit(wire.cs_begin(), wire.cs_pipeline(pid), wire.cs_buffer(0, out), wire.dispatch_threads(grid, group),
             wire.cs_end())
    groups = tuple(_ceil(g, s) for g, s in zip(grid, group))
    want = []
    for z in range(grid[2]):
        for y in range(grid[1]):
            for x in range(grid[0]):
                gid = (x, y, z)
                tg = tuple(p // s for p, s in zip(gid, group))
                tpos = tuple(p % s for p, s in zip(gid, group))
                tptg = tuple(min(s, g - t * s) for g, s, t in zip(grid, group, tg))
                i = (z * grid[1] + y) * grid[0] + x
                want += [*gid, 0x100, *tg, 0x101, *tpos, 0x102, *tptg, 0x103, *group, 0x104, *grid, 0x105,
                         *groups, 0x106, tptg[0] * tptg[1] * tptg[2], i, 0, 0x107]
    want += [SENTINEL] * (32 * extra)
    check_u32(c, "records", out, u32s(want))
    return c


N1, GROUP1 = 1000, 256
KS_NONUNIFORM_1D = f"""
kernel void @FN@(device uint4 *out [[buffer(0)]], device uint4 *sums [[buffer(1)]],
                 uint gid [[thread_position_in_grid]], uint tg [[threadgroup_position_in_grid]],
                 uint tpos [[thread_position_in_threadgroup]], uint tptg [[threads_per_threadgroup]],
                 uint dtptg [[dispatch_threads_per_threadgroup]], uint tpg [[threads_per_grid]],
                 uint tgpg [[threadgroups_per_grid]]) {{
    threadgroup uint v[{GROUP1}];
    v[tpos] = gid * 3u + 1u;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    out[gid] = uint4(gid, tg, tptg, dtptg);
    if (tpos == 0u) {{
        uint s = 0u;
        for (uint k = 0u; k < tptg; k++) s += v[k];
        sums[tg] = uint4(s, tptg, tpg, tgpg);
    }}
}}
"""


def modern_nonuniform_threads_1d():
    c = Case("modern_nonuniform_threads_1d", "modern", f"dispatchThreads {N1} in groups of {GROUP1} (last group "
             f"{N1 % GROUP1} threads): per-thread position/threadgroup/threads_per_threadgroup/"
             "dispatch_threads_per_threadgroup, and a threadgroup-memory sum over the group's real threads "
             "(threads_per_threadgroup of them) per group; records past the grid stay at the sentinel")
    groups = _ceil(N1, GROUP1)
    out = c.buffer(u32s([SENTINEL] * (4 * (N1 + 24))))
    sums = c.buffer(u32s([SENTINEL] * (4 * (groups + 4))))
    pid = c.compute_pipeline(c.function(KS_NONUNIFORM_1D, "kernel"))
    c.commit(wire.cs_begin(), wire.cs_pipeline(pid), wire.cs_buffer(0, out), wire.cs_buffer(1, sums),
             wire.dispatch_threads((N1, 1, 1), (GROUP1, 1, 1)), wire.cs_end())
    want = []
    for i in range(N1):
        g = i // GROUP1
        want += [i, g, min(GROUP1, N1 - g * GROUP1), GROUP1]
    check_u32(c, "threads", out, u32s(want + [SENTINEL] * (4 * 24)))
    want = []
    for g in range(groups):
        ids = range(g * GROUP1, min(N1, (g + 1) * GROUP1))
        want += [sum(3 * i + 1 for i in ids), len(ids), N1, groups]
    check_u32(c, "sums", sums, u32s(want + [SENTINEL] * 16))
    return c


# 2. layered rendering -----------------------------------------------------------------------------------------

VS_LAYER = """
struct V { float4 pos [[position]]; uint layer [[render_target_array_index]]; };
vertex V @FN@(uint vid [[vertex_id]], uint iid [[instance_id]], const device float4 *p [[buffer(0)]],
              const device uint *layers [[buffer(1)]]) {
    V o; o.pos = p[iid * 6u + vid]; o.layer = layers[iid]; return o; }
"""
FS_LAYER = """
fragment float4 @FN@(uint layer [[render_target_array_index]], constant float4 *cols [[buffer(0)]]) {
    return cols[layer]; }
"""


def _layered(name, about, ttype, slices, plan):
    """plan: (rect, layer) per instance of one draw; slices not named in it keep the clear colour."""
    c = Case(name, "modern", about, w=32, h=32)
    if ttype == wire.TEX_CUBE:
        t = c.texture(FMT, 32, 32, ttype=wire.TEX_CUBE)
    else:
        t = c.texture(FMT, 32, 32, ttype=ttype, array=slices)
    pid = c.pipeline(c.function(VS_LAYER, "vertex"), c.function(FS_LAYER, "fragment"), [FMT],
                     topo=wire.TOPO_TRIANGLE)
    pts = []
    for r, _ in plan:
        pts += ref.rect_tris(*r)
    vb = c.buffer(C.clip_positions(pts, 32, 32))
    lb = c.buffer(u32s([layer for _, layer in plan]))
    cols = [PALETTE[(3 * s + 1) % 10] for s in range(slices)]
    cb = c.buffer(C.float4s(cols))
    c.commit(wire.render_pass([Attachment(t, clear=GRAY)], 32, 32, layers=slices), wire.pipeline(pid),
             wire.buffer(VERTEX, 0, vb), wire.buffer(VERTEX, 1, lb), wire.buffer(FRAGMENT, 0, cb),
             wire.draw(TRIANGLE, 0, 6, len(plan)), wire.end())
    for s in range(slices):
        img = Image(32, 32, GRAY)
        for r, layer in plan:
            if layer == s:
                ref.fill_rect(img, *r, cols[s])
        c.check(f"slice{s}", t, FMT, img, slice=s)
    return c


def modern_layered_rendering():
    return _layered("modern_layered_rendering", "layered rendering into a 3-slice RGBA8Unorm 2D array (render pass "
                    "renderTargetArrayLength 3, triangle input topology): one instanced draw, the vertex shader picks "
                    "[[render_target_array_index]] per instance from a buffer, the fragment shader reads it back to "
                    "pick its colour; slice 1 gets no primitive and keeps the clear colour",
                    wire.TEX_2D_ARRAY, 3, [((2, 3, 20, 17), 2), ((9, 12, 30, 29), 0), ((15, 1, 31, 9), 2)])


def modern_layered_rendering_cube():
    return _layered("modern_layered_rendering_cube", "layered rendering into the 6 faces of an RGBA8Unorm cube "
                    "(renderTargetArrayLength 6): instances pick faces 5, 1, 3 and 1 through "
                    "[[render_target_array_index]], the fragment shader colours by the face it reads; faces 0, 2 "
                    "and 4 keep the clear colour", wire.TEX_CUBE, 6,
                    [((2, 3, 20, 17), 5), ((9, 12, 30, 29), 1), ((15, 1, 31, 9), 3), ((0, 20, 12, 32), 1)])


# 3. viewport and scissor arrays ------------------------------------------------------------------------------

VS_VP = """
struct V { float4 pos [[position]]; uint vp [[viewport_array_index]]; };
vertex V @FN@(uint vid [[vertex_id]], uint iid [[instance_id]], const device float4 *p [[buffer(0)]]) {
    V o; o.pos = p[iid * 6u + vid]; o.vp = iid; return o; }
"""
FS_VP = """
fragment float4 @FN@(uint vp [[viewport_array_index]], constant float4 *cols [[buffer(0)]]) { return cols[vp]; }
"""
QUADS = [(0, 0), (32, 0), (0, 32), (32, 32)]
LOCAL = [(1, 1, 30, 20), (4, 2, 32, 31), (0, 6, 22, 30), (3, 3, 29, 29)]        # in 32x32 viewport pixels
SCISSORS = [(2, 3, 26, 25), (33, 1, 28, 22), (5, 36, 24, 26), (38, 40, 20, 20)]  # x, y, w, h inside each quadrant


def _vp_cover(k):
    """Window pixels instance k covers: its viewport-local rectangle moved to quadrant k, cut by scissor k."""
    qx, qy = QUADS[k]
    x0, y0, x1, y1 = LOCAL[k]
    sx, sy, sw, sh = SCISSORS[k]
    return max(qx + x0, sx), max(qy + y0, sy), min(qx + x1, sx + sw), min(qy + y1, sy + sh)


def _vp_setup(c, depth=0):
    pid = c.pipeline(c.function(VS_VP, "vertex"), c.function(FS_VP, "fragment"), [FMT], depth=depth)
    pts = []
    for r in LOCAL:
        pts += ref.rect_tris(*r)
    return pid, pts


def modern_viewport_arrays():
    c = Case("modern_viewport_arrays", "modern", "setViewports with four 32x32 quadrant viewports and setScissorRects "
             "with four scissors smaller than their quadrant: one instanced draw, [[viewport_array_index]] = "
             "instance_id selects viewport and scissor, the fragment shader reads [[viewport_array_index]] for its "
             "colour; everything outside the scissors keeps the clear colour", w=64, h=64)
    t = c.texture(FMT, 64, 64)
    pid, pts = _vp_setup(c)
    vb = c.buffer(C.clip_positions(pts, 32, 32))
    cols = [PALETTE[k] for k in (0, 4, 7, 9)]
    c.commit(wire.render_pass([Attachment(t, clear=GRAY)], 64, 64), wire.pipeline(pid),
             wire.viewports([(qx, qy, 32, 32, 0.0, 1.0) for qx, qy in QUADS]), wire.scissors(SCISSORS),
             wire.buffer(VERTEX, 0, vb), wire.buffer(FRAGMENT, 0, c.buffer(C.float4s(cols))),
             wire.draw(TRIANGLE, 0, 6, 4), wire.end())
    img = Image(64, 64, GRAY)
    for k in range(4):
        ref.fill_rect(img, *_vp_cover(k), cols[k])
    c.check("color", t, FMT, img)
    return c


VP_DEPTH = [(0.0, 1.0), (0.0, 0.5), (0.5, 1.0), (1.0, 0.0)]   # znear, zfar per viewport (the last one reversed)
VP_Z = 0.25                                                    # clip-space z of every vertex


def modern_viewport_arrays_depth():
    c = Case("modern_viewport_arrays_depth", "modern", "four quadrant viewports with depth ranges [0,1], [0,0.5], "
             "[0.5,1] and the reversed [1,0], scissor rects as modern_viewport_arrays: geometry at clip z 0.25 "
             "written with depth Always stores znear + 0.25 * (zfar - znear) per viewport (0.25, 0.125, 0.625, "
             "0.75), read back from a Depth32Float target; outside the scissors the clear depth 1.0 stays", w=64, h=64)
    raw = DEPTH["Depth32Float"]
    t, dt = c.texture(FMT, 64, 64), c.texture("Depth32Float", 64, 64)
    pid, pts = _vp_setup(c, depth=raw)
    vb = c.buffer(C.clip_positions(pts, 32, 32, VP_Z))
    always = c.depth_stencil("Always", True)
    cols = [PALETTE[k] for k in (1, 3, 5, 8)]
    c.commit(wire.render_pass([Attachment(t, clear=GRAY)], 64, 64, depth=Attachment(dt, clear=(1.0, 0, 0, 0))),
             wire.pipeline(pid), wire.dss(always),
             wire.viewports([(qx, qy, 32, 32, zn, zf) for (qx, qy), (zn, zf) in zip(QUADS, VP_DEPTH)]),
             wire.scissors(SCISSORS), wire.buffer(VERTEX, 0, vb),
             wire.buffer(FRAGMENT, 0, c.buffer(C.float4s(cols))), wire.draw(TRIANGLE, 0, 6, 4), wire.end())
    img = Image(64, 64, GRAY)
    vals = [1.0] * 4096
    for k in range(4):
        x0, y0, x1, y1 = _vp_cover(k)
        ref.fill_rect(img, x0, y0, x1, y1, cols[k])
        zn, zf = VP_DEPTH[k]
        for y in range(y0, y1):
            for x in range(x0, x1):
                vals[y * 64 + x] = zn + VP_Z * (zf - zn)
    c.check("color", t, FMT, img)
    c.check_raw("depth", dt, 4, wire.spec(wire.FLOAT, 4, 4, 64, 0.0),
                b"".join(formats.depth_value(raw, z) for z in vals), [True] * 4096, 64, 64)
    return c


# 4. multisample depth / stencil resolve filters ----------------------------------------------------------------

MS_RECTS = [((2, 2, 20 + 7 * X, 18 + 5 * X), 0.5), ((10 + 3 * X, 8 + 9 * X, 30, 28 + 11 * X), 0.25),
            ((6 + 11 * X, 14 + X, 26 + 13 * X, 30 + 3 * X), 0.75), ((1 + 5 * X, 24 + 7 * X, 13 + 9 * X, 31), 0.125)]
DEPTH_FILTERS = {"sample0": 0, "min": 1, "max": 2}


def _depth_resolved(m, mode):
    out = []
    for zs in m.z:
        out.append(zs[0] if mode == "sample0" else min(zs) if mode == "min" else max(zs))
    return out


def _msaa_depth_resolve(mode):
    n, w, h = 4, 32, 32
    c = Case(f"modern_msaa_depth_resolve_{mode}", "modern", f"4x Depth32Float written by depth-Less rectangles at "
             "z 0.5/0.25/0.75/0.125 with edges on odd sixteenths of a pixel, stored with MultisampleResolve into a 1x "
             f"Depth32Float with depthResolveFilter {mode.capitalize()} (MTLMultisampleDepthResolveFilter "
             f"{DEPTH_FILTERS[mode]}); every resolved depth is exact from the per-sample model", w=w, h=h)
    raw = DEPTH["Depth32Float"]
    ms = c.texture(FMT, w, h, samples=n)
    dms = c.texture("Depth32Float", w, h, samples=n)
    dres = c.texture("Depth32Float", w, h)
    pid = c.pipeline(c.function(C.VS_POS, "vertex"), c.function(C.FS_CONST, "fragment"), [FMT], depth=raw, samples=n)
    less = c.depth_stencil("Less", True)
    g, m = Geo(c), MS(n, w, h)
    hs = []
    for k, (r, z) in enumerate(MS_RECTS):
        hs.append(g.add(ref.rect_tris(*r), col(PALETTE[k]), z))
        m.draw(("rect",) + r, PALETTE[k], depth=("Less", True), z=z)
    vals = {md: _depth_resolved(m, md) for md in DEPTH_FILTERS}
    care = [not a for a in m.amb]
    for a, b in (("sample0", "min"), ("sample0", "max"), ("min", "max")):
        if all(not k or va == vb for k, va, vb in zip(care, vals[a], vals[b])):
            raise ValueError(f"{c.name}: resolve filters {a} and {b} give the same depth everywhere")
    da = Attachment(dms, clear=(1.0, 0, 0, 0), store=wire.RESOLVE, resolve=dres, resolve_filter=DEPTH_FILTERS[mode])
    ca = Attachment(ms, clear=CLEAR, store=wire.STORE_DONT_CARE)
    c.commit(wire.render_pass([ca], w, h, depth=da, samples=n), g.bind(pid), wire.dss(less), [g.draw(hd) for hd in hs],
             wire.end())
    data = b"".join(formats.depth_value(raw, z) for z in vals[mode])
    c.check_raw("depth", dres, 4, wire.spec(wire.FLOAT, 4, 4, w, 0.0), data, care, w, h)
    return c


def modern_msaa_depth_resolve_sample0():
    return _msaa_depth_resolve("sample0")


def modern_msaa_depth_resolve_min():
    return _msaa_depth_resolve("min")


def modern_msaa_depth_resolve_max():
    return _msaa_depth_resolve("max")


def modern_msaa_stencil_resolve_sample0():
    n, w, h = 4, 32, 32
    c = Case("modern_msaa_stencil_resolve_sample0", "modern", "4x Stencil8 written by rectangles with stencil "
             "Always/Replace and references 0x5A/0xC3/0x81/0x3C (edges on odd sixteenths of a pixel, clear 0x0F), "
             "stored with MultisampleResolve into a 1x Stencil8 with stencilResolveFilter Sample0; the resolved "
             "bytes equal sample 0 of the per-sample model", w=w, h=h)
    raw = DEPTH["Stencil8"]
    refs = [0x5A, 0xC3, 0x81, 0x3C]
    ms = c.texture(FMT, w, h, samples=n)
    sms = c.texture("Stencil8", w, h, samples=n)
    sres = c.texture("Stencil8", w, h)
    pid = c.pipeline(c.function(C.VS_POS, "vertex"), c.function(C.FS_CONST, "fragment"), [FMT], stencil=raw,
                     samples=n)
    rep = c.depth_stencil("Always", False, front=Stencil("Always", passed="Replace"))
    g, m = Geo(c), MS(n, w, h, clear=(0x0F,))
    cmds = []
    for k, ((r, _), sv) in enumerate(zip(MS_RECTS, refs)):
        hd = g.add(ref.rect_tris(*r), col(PALETTE[k]))
        m.draw(("rect",) + r, (sv,))
        cmds += [wire.stencil_ref(sv), g.draw(hd)]
    sa = Attachment(sms, clear=(0, 0x0F, 0, 0), store=wire.RESOLVE, resolve=sres, resolve_filter=0)
    ca = Attachment(ms, clear=CLEAR, store=wire.STORE_DONT_CARE)
    c.commit(wire.render_pass([ca], w, h, stencil=sa, samples=n), g.bind(pid), wire.dss(rep), cmds, wire.end())
    if all(a or len({s[0] for s in ss}) == 1 for a, ss in zip(m.amb, m.s)):
        raise ValueError(f"{c.name}: no pixel whose samples differ")
    data = bytes(ss[0][0] for ss in m.s)
    c.check_raw("stencil", sres, 1, wire.spec(wire.UNSIGNED, 1, 1, w), data, [not a for a in m.amb], w, h)
    return c


# 5. float atomics ----------------------------------------------------------------------------------------------

NA, GROUPA = 1024, 128
STD_TG_FLOAT = ("-std=metal4.1",)   # metal_config defines __HAVE_ATOMIC_THREADGROUP_FLOAT__ from MSL 4.1 on


def _addend(i):
    return float((i * 7) % 5 + 1)


KS_ATOMIC_FLOAT = """
kernel void @FN@(device atomic_float *acc [[buffer(0)]], device float *out [[buffer(1)]],
                 uint gid [[thread_position_in_grid]], uint tg [[threadgroup_position_in_grid]],
                 uint tpos [[thread_position_in_threadgroup]]) {
    float a = float((gid * 7u) % 5u + 1u);
    atomic_fetch_add_explicit(&acc[0], a, memory_order_relaxed);
    atomic_fetch_sub_explicit(&acc[1u + (gid & 3u)], a, memory_order_relaxed);
    if (tpos == 0u) {
        out[tg * 4u + 0u] = atomic_exchange_explicit(&acc[8u + tg], float(tg) + 0.5f, memory_order_relaxed);
        out[tg * 4u + 1u] = atomic_load_explicit(&acc[16], memory_order_relaxed);
        out[tg * 4u + 2u] = atomic_fetch_add_explicit(&acc[24u + tg], 2.0f, memory_order_relaxed);
        atomic_store_explicit(&acc[17u + (tg & 3u)], 40.0f + float(tg & 3u), memory_order_relaxed);
    }
}
"""


def modern_atomic_float_add():
    groups = NA // GROUPA
    c = Case("modern_atomic_float_add", "modern", f"device atomic_float, relaxed: {NA} threads ({groups} groups of "
             f"{GROUPA}) atomic_fetch_add small-integer addends 1..5 into one slot and atomic_fetch_sub them from four "
             "slots by gid & 3 (integer sums below 2^24, so any order is exact); one thread per group runs "
             "atomic_exchange, atomic_load, atomic_store and a single-writer atomic_fetch_add whose old values come "
             "back exactly; untouched slots keep their values")
    init = [0.0] * 32
    init[1:5] = [1000.0] * 4
    init[5:8] = [7.0] * 3
    for g in range(groups):
        init[8 + g] = 100.0 + g
        init[24 + g] = 10.0 + g
    init[16] = 3.5
    init[17:21] = [-1.0] * 4
    acc = c.buffer(f32s(init))
    out = c.buffer(f32s([-1.0] * (4 * groups + 4)))
    pid = c.compute_pipeline(c.function(KS_ATOMIC_FLOAT, "kernel"))
    c.commit(wire.cs_begin(), wire.cs_pipeline(pid), wire.cs_buffer(0, acc), wire.cs_buffer(1, out),
             wire.dispatch_threads((NA, 1, 1), (GROUPA, 1, 1)), wire.cs_end())
    a = [_addend(i) for i in range(NA)]
    want = list(init)
    want[0] = sum(a)
    for k in range(4):
        want[1 + k] = 1000.0 - sum(a[i] for i in range(NA) if i & 3 == k)
        want[17 + k] = 40.0 + k
    res = []
    for g in range(groups):
        want[8 + g] = g + 0.5
        want[24 + g] = 12.0 + g
        res += [100.0 + g, 3.5, 10.0 + g, -1.0]
    check_f32(c, "device", acc, f32s(want))
    check_f32(c, "results", out, f32s(res + [-1.0] * 4))
    return c


KS_ATOMIC_FLOAT_TG = """
kernel void @FN@(device float *out [[buffer(0)]], uint gid [[thread_position_in_grid]],
                 uint tg [[threadgroup_position_in_grid]], uint tpos [[thread_position_in_threadgroup]]) {
    threadgroup atomic_float s[2];
    if (tpos == 0u) {
        atomic_store_explicit(&s[0], 0.0f, memory_order_relaxed);
        atomic_store_explicit(&s[1], 500.0f, memory_order_relaxed);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float a = float((gid * 7u) % 5u + 1u);
    atomic_fetch_add_explicit(&s[0], a, memory_order_relaxed);
    atomic_fetch_sub_explicit(&s[1], a, memory_order_relaxed);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tpos == 0u) {
        out[tg * 4u + 0u] = atomic_load_explicit(&s[0], memory_order_relaxed);
        out[tg * 4u + 1u] = atomic_exchange_explicit(&s[1], -2.0f, memory_order_relaxed);
        out[tg * 4u + 2u] = atomic_load_explicit(&s[1], memory_order_relaxed);
        out[tg * 4u + 3u] = float(tg);
    }
}
"""


def modern_atomic_float_add_threadgroup():
    groups = NA // GROUPA
    c = Case("modern_atomic_float_add_threadgroup", "modern", f"threadgroup atomic_float (MSL 4.1), relaxed: {NA} "
             f"threads in groups of {GROUPA} atomic_fetch_add addends 1..5 into one threadgroup atomic_float and "
             "atomic_fetch_sub them from another (initialised to 500 with atomic_store), then after a barrier one "
             "thread reads the sum with atomic_load and swaps the difference out with atomic_exchange; integer "
             "values, so any order is exact")
    out = c.buffer(f32s([-1.0] * (4 * groups + 4)))
    pid = c.compute_pipeline(c.function(KS_ATOMIC_FLOAT_TG, "kernel", extra=STD_TG_FLOAT))
    c.commit(wire.cs_begin(), wire.cs_pipeline(pid), wire.cs_buffer(0, out),
             wire.dispatch_threads((NA, 1, 1), (GROUPA, 1, 1)), wire.cs_end())
    res = []
    for g in range(groups):
        s = sum(_addend(i) for i in range(g * GROUPA, (g + 1) * GROUPA))
        res += [s, 500.0 - s, -2.0, float(g)]
    check_f32(c, "results", out, f32s(res + [-1.0] * 4))
    return c


# 6. stencil feedback --------------------------------------------------------------------------------------------

FS_STENCIL_OUT = """
struct O { float4 c [[color(0)]]; uint s [[stencil]]; };
fragment O @FN@(constant float4 &c [[buffer(0)]], constant uint &s [[buffer(1)]]) { O o; o.c = c; o.s = s; return o; }
"""


def modern_stencil_feedback():
    w, h = 64, 64
    c = Case("modern_stencil_feedback", "modern", "stencil feedback: the fragment shader writes [[stencil]] (a "
             "different value per rectangle, from fragment buffer 1) into a Stencil8 attachment through stencil "
             "Always/Replace with write mask 0xff and setStencilReferenceValue 0x77 (never one of the written values); "
             "overlapping rectangles, clear 0x0F; colour checked and the stencil bytes read back", w=w, h=h)
    raw = DEPTH["Stencil8"]
    t, st = c.texture(FMT, w, h), c.texture("Stencil8", w, h)
    q = Quads(c, [FMT], stencil=raw, fs=FS_STENCIL_OUT)
    rep = c.depth_stencil("Always", False, front=Stencil("Always", passed="Replace", write=0xff))
    plan = [((4, 4, 40, 30), 0x5A), ((20, 12, 60, 44), 0xC3), ((8, 36, 30, 60), 0xFF), ((34, 40, 56, 58), 0x01),
            ((26, 26, 38, 50), 0x00)]
    hs = [q.rect(*r, PALETTE[k]) for k, (r, _) in enumerate(plan)]
    sb = c.buffer(b"".join(u32(v).ljust(256, b"\0") for _, v in plan))
    cmds = [wire.render_pass([Attachment(t, clear=GRAY)], w, h,
                             stencil=Attachment(st, clear=(0, 0x0F, 0, 0), store=wire.STORE)),
            q.bind(), wire.buffer(FRAGMENT, 1, sb), wire.dss(rep), wire.stencil_ref(0x77)]
    img, sten = Image(w, h, GRAY), [0x0F] * (w * h)
    for k, ((r, v), hd) in enumerate(zip(plan, hs)):
        cmds += [wire.buffer_offset(FRAGMENT, 1, 256 * k)] + q.draw(hd)
        ref.fill_rect(img, *r, PALETTE[k])
        x0, y0, x1, y1 = r
        for y in range(y0, y1):
            for x in range(x0, x1):
                sten[y * w + x] = v
    c.commit(cmds, wire.end())
    c.check("color", t, FMT, img)
    c.check_raw("stencil", st, 1, wire.spec(wire.UNSIGNED, 1, 1, w), bytes(sten), [True] * (w * h), w, h)
    return c


MODERN_CASES = [modern_nonuniform_threads_3d, modern_nonuniform_threads_1d, modern_layered_rendering,
                modern_layered_rendering_cube, modern_viewport_arrays, modern_viewport_arrays_depth,
                modern_msaa_depth_resolve_sample0, modern_msaa_depth_resolve_min, modern_msaa_depth_resolve_max,
                modern_msaa_stencil_resolve_sample0, modern_atomic_float_add, modern_atomic_float_add_threadgroup,
                modern_stencil_feedback]
