"""Draws that iSim replays, for 2 views (conn/amplify.rs) or in 2 zones of a rasterization rate map (conn/raster.rs), with a function
before the rasterizer that stores to memory, which a replay would store again: each scene passes when it is REFUSED by name
(refused.sh). One draw of such a function in a pass of either kind that is not replayed is drawn.

A kernel fills a buffer first, so the driver is there and only the draw is refused."""
from cases.common import *  # noqa: F401,F403
from cases.mesh_refused import KERNEL
from cases.mesh_shapes import mesh_pipe
from cases.vertex_writes import FS_PRIM, MS_STORE, OS_STORE, WORDS
import case as C
import wire
from wire import MESH_STAGE, OBJECT_STAGE, u32

FMT = "RGBA8Unorm"
LINE = "a draw replayed for each view of a vertex amplification or each zone of a rate map, with a vertex, mesh or object function"
GREEN = (0.0, 1.0, 0.0, 1.0)
FS = "\nfragment float4 @FN@() { return float4(0, 1, 0, 1); }\n"
# Counts the runs of each vertex, so that a second one shows.
VS = """
vertex float4 @FN@(uint i [[vertex_id]], device atomic_uint *runs [[buffer(0)]]) {
    atomic_fetch_add_explicit(&runs[i], 1, memory_order_relaxed);
    return float4(i == 1 ? 3 : -1, i == 2 ? 3 : -1, 0, 1); }
"""
VS_ARGUMENT = """
struct Args { device atomic_uint *runs; };
vertex float4 @FN@(uint i [[vertex_id]], constant Args &a [[buffer(0)]]) {
    atomic_fetch_add_explicit(&a.runs[i], 1, memory_order_relaxed);
    return float4(i == 1 ? 3 : -1, i == 2 ? 3 : -1, 0, 1); }
"""
PATCH = """
[[patch(quad, 4)]] vertex float4 @FN@(float2 uv [[position_in_patch]], device atomic_uint *runs [[buffer(0)]]) {
    atomic_fetch_add_explicit(runs, 1, memory_order_relaxed);
    return float4(uv * 2 - 1, 0, 1); }
"""
# The mesh function of OS_STORE's payload that stores nothing.
MS_PLAIN = """
struct L { uint n; };
struct V { float4 pos [[position]]; };
using M = mesh<V, void, 3, 1, topology::triangle>;
[[mesh]] void @FN@(M m, const object_data L &l [[payload]], uint t [[thread_index_in_threadgroup]]) {
    V v; v.pos = float4(t == 1 ? 3 : -1, t == 2 ? 3 : -1, 0, 1); m.set_vertex(t, v); m.set_index(t, t);
    if (t == 0) m.set_primitive_count(1); }
"""


def vertex(c, out):
    return (wire.pipeline(c.pipeline(c.function(VS, "vertex"), c.function(FS, "fragment"), [FMT], topo=wire.TOPO_TRIANGLE)),
            wire.buffer(VERTEX, 0, out), wire.draw(TRIANGLE, 0, 3))


def argument(c, out):
    args = c.buffer(bytes(16))
    c.patch(args, 0, out)
    return (wire.pipeline(c.pipeline(c.function(VS_ARGUMENT, "vertex"), c.function(FS, "fragment"), [FMT], topo=wire.TOPO_TRIANGLE)),
            wire.buffer(VERTEX, 0, args), wire.use(out, 3), wire.draw(TRIANGLE, 0, 3))


def patch(c, out):
    tess = dict(max_tessellation_factor=16, tessellation_partition_mode="Integer", tessellation_factor_step_function="PerPatch",
                tessellation_output_winding_order="Clockwise", tessellation_control_point_index_type="None",
                tessellation_factor_format="Half", tessellation_factor_scale_enabled=False)
    return (wire.pipeline(c.pipeline(c.function(PATCH, "vertex"), c.function(FS, "fragment"), [FMT], tess=tess)),
            wire.tess_factor_buffer(c.buffer(b"\x00\x3c" * 6), 0, 0), wire.buffer(VERTEX, 0, out), wire.draw_patches(4, 0, 1, 0, 0, 1, 0))


def mesh(c, out):
    rects = c.buffer(C.float4s([(-1.0, 1.0, 1.0, -1.0)]))
    return (wire.pipeline(mesh_pipe(c, c.function(MS_STORE, "mesh"), c.function(FS_PRIM, "fragment"), [FMT], threads=(0, 4))),
            wire.mesh_buffer(MESH_STAGE, 0, rects), wire.mesh_bytes(MESH_STAGE, 1, C.float4s([GREEN])), wire.mesh_buffer(MESH_STAGE, 2, out),
            wire.draw_mesh_threadgroups((1, 1, 1), (1, 1, 1), (4, 1, 1)))


def object_(c, out):
    p = mesh_pipe(c, c.function(MS_PLAIN, "mesh"), c.function(FS, "fragment"), [FMT], c.function(OS_STORE, "object"), (8, 3), 16)
    return wire.pipeline(p), wire.mesh_buffer(OBJECT_STAGE, 0, out), wire.draw_mesh_threadgroups((1, 1, 1), (8, 1, 1), (3, 1, 1))


def scene(name, about, draw, rate=False, words=None):
    """Refused, or with WORDS drawn in one zone alone, the last."""
    def make():
        c = Case(f"replay_{'refused' if words is None else 'once'}_{name}", "modern",
                 f"a draw {'through a rasterization rate map of 2 zones' if rate else 'for 2 views'}, {about}"
                 + (": refused, never an answer" if words is None else ""))
        if words is None:
            c.refused = LINE
        filled, kernel = c.buffer(bytes(64)), c.function(KERNEL, "kernel")
        c.apple("compute", compute_function=kernel)
        c.commit(wire.cs_begin(), wire.cs_pipeline(c.compute_pipeline(kernel)), wire.cs_buffer(0, filled),
                 wire.dispatch_threads((16, 1, 1), (16, 1, 1)), wire.cs_end())
        t, out = c.texture(FMT, 48, 64), c.buffer(bytes(64))
        cmds = draw(c, out)
        begin = [wire.amplify(2)]
        if rate:
            c.records.append((wire.RRM_NEW, wire.rate_map_new(rid := c.new_id(), 64, 64, [1.0, 0.5], [1.0])))
            begin = [wire.rate_map(rid), wire.viewport(0, 0, 64, 64), wire.scissor(0 if words is None else 32, 0, 64 if words is None else 32, 64)]
        c.commit(target_pass(t, 48, 64), begin, cmds, wire.end())
        img = Image(48, 64, CLEAR)
        ref.fill_rect(img, 0 if words is None else 32, 0, 48, 64, GREEN)
        c.check("color", t, FMT, img)
        if words is not None:
            c.check_buffer("words", out, 0, words, WORDS)
        return c
    make.__name__ = name
    return make


CASES = [scene("vertex", "its vertex function stores to a buffer", vertex),
         scene("argument", "its vertex function stores through a pointer in an argument buffer", argument),
         scene("patch", "its post-tessellation vertex function stores to a buffer", patch),
         scene("mesh", "its mesh function stores to a buffer", mesh),
         scene("object", "its object function stores to a buffer", object_),
         scene("zones_vertex", "its vertex function stores to a buffer", vertex, True),
         scene("zones_mesh", "its mesh function stores to a buffer", mesh, True),
         scene("zone", "its scissor in the second alone: the vertex function's words count one run of each vertex", vertex, True,
               u32(1, 1, 1, *[0] * 13))]
