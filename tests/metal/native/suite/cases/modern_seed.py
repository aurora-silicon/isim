"""Seed cases for the modern family: one per mechanism (wire render, wire compute, requires + Apple precheck)."""
from struct import pack

from cases.common import *  # noqa: F401,F403
import case as C
import wire

FMT = "BGRA8Unorm"

FS_FETCH = """
fragment float4 @FN@(float4 dst [[color(0)]]) { return float4(1.0) - dst; }
"""


def fbfetch_invert():
    """Programmable blending: the second draw reads the attachment with [[color(0)]] and writes 1 - dst."""
    c = Case("modern_fbfetch_invert", "modern", "programmable blending: [[color(0)]] read, 1 - dst written")
    t = c.texture(FMT)
    q = Quads(c, [FMT])
    a = q.rect(4, 4, 44, 44, PALETTE[6])
    vs = q.vs
    fs = c.function(FS_FETCH, "fragment")
    pid = c.pipeline(vs, fs, [FMT])
    q.upload()
    inv = c.buffer(C.clip_positions(ref.rect_tris(20, 20, 60, 60), c.w, c.h))
    c.commit(target_pass(t, 64, 64), q.bind(), q.draw(a),
             wire.pipeline(pid), wire.buffer(VERTEX, 0, inv), wire.draw(TRIANGLE, 0, 6), wire.end())
    img = Image(c.w, c.h, CLEAR)
    ref.fill_rect(img, 4, 4, 44, 44, PALETTE[6])
    ref.fill_rect(img, 20, 20, 60, 60, lambda x, y: tuple(1.0 - v if i < 3 else 0.0 for i, v in enumerate(img[x, y])))
    c.check("color", t, FMT, img)
    return c


KS_ATOMIC64 = """
kernel void @FN@(device atomic_ulong *out [[buffer(0)]], const device ulong *in [[buffer(1)]],
                 uint i [[thread_position_in_grid]]) {
    atomic_max_explicit(&out[0], in[i], memory_order_relaxed);
    atomic_min_explicit(&out[1], in[i], memory_order_relaxed);
}
"""


def atomic64_minmax():
    c = Case("modern_atomic64_minmax", "modern", "64-bit atomic_max/atomic_min (atomic_ulong) over 256 values")
    vals = [((i * 0x9E3779B97F4A7C15) ^ (i << 40)) & 0xFFFFFFFFFFFFFFFF for i in range(1, 257)]
    inp = c.buffer(b"".join(pack("<Q", v) for v in vals))
    out = c.buffer(pack("<QQ", 0, 0xFFFFFFFFFFFFFFFF))
    pid = c.compute_pipeline(c.function(KS_ATOMIC64, "kernel"))
    c.commit(wire.cs_begin(), wire.cs_pipeline(pid), wire.cs_buffer(0, out), wire.cs_buffer(1, inp),
             wire.dispatch_threads((256, 1, 1), (64, 1, 1)), wire.cs_end())
    c.check_buffer("minmax", out, 0, pack("<QQ", max(vals), min(vals)), wire.spec(wire.UNSIGNED, 4, 4, 4))
    return c


MS_TRI = """
struct V { float4 pos [[position]]; };
struct P { float4 color; };
using M = mesh<V, P, 3, 1, topology::triangle>;
[[mesh]] void @FN@(M m, uint t [[thread_index_in_threadgroup]], constant float4 *pos [[buffer(0)]]) {
    if (t < 3) { V v; v.pos = pos[t]; m.set_vertex(t, v); m.set_index(t, t); }
    if (t == 0) { P p; p.color = float4(0.2, 0.4, 0.6, 1.0); m.set_primitive(0, p); m.set_primitive_count(1); }
}
"""
FS_MESH = """
struct P { float4 color; };
fragment float4 @FN@(P p [[stage_in]]) { return p.color; }
"""


def mesh_triangle():
    c = Case("modern_mesh_triangle", "modern", "mesh shader emitting one triangle (no object stage)")
    t = c.texture(FMT)
    ms = c.function(MS_TRI, "mesh")
    fs = c.function(FS_MESH, "fragment")
    tri = [(8, 8), (56, 8), (8, 56)]
    pos = c.buffer(C.clip_positions(tri, c.w, c.h))
    c.apple("mesh_render", mesh_function=ms, fragment_function=fs, color_attachments=[{"pixel_format": FMT}])
    pid = c.mesh_pipeline(ms, fs, [FMT])
    c.commit(target_pass(t, 64, 64), wire.pipeline(pid), wire.mesh_buffer(wire.MESH_STAGE, 0, pos),
             wire.draw_mesh_threadgroups((1, 1, 1), (1, 1, 1), (3, 1, 1)), wire.end())
    img = Image(c.w, c.h, CLEAR)
    ref.fill_tri(img, tri, (0.2, 0.4, 0.6, 1.0))
    c.check("color", t, FMT, img)
    return c


MODERN_CASES = [fbfetch_invert, atomic64_minmax, mesh_triangle]
