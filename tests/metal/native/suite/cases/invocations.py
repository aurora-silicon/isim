"""How often a draw runs its functions before the rasterizer: each threadgroup or vertex adds 1 to a total and to a word of its own.

Metal runs an object threadgroup once for a draw, and a mesh threadgroup once for each time it is launched. On an M5 the hardware's object
stage can run a threadgroup again in a very large draw (mesh_tess.md), so the worker refuses such an object function there (the case
vertex_writes_object_refused). The other chips run object functions as kernels.

In no set, since these measure: build.py OUT --family invocations. On an M5 the object cases need a worker without that refusal. A count that
is too high fails the case, and its dump tells which threadgroups ran again."""
from cases.common import *  # noqa: F401,F403
from cases.mesh_shapes import FMT, FS_GREEN, mesh_pipe
import wire
from wire import MESH_STAGE, u32

GREEN = (0.0, 1.0, 0.0, 1.0)
WORDS = wire.spec(wire.UNSIGNED, 4, 4, 16)
THREADS = 32
# n[0]: threadgroups, n[1]: threads, n[2 + g]: threadgroup g. %(args)s and %(n)s: the counters, bound or behind an argument buffer.
OBJECT = """
struct L { uint g; };
struct Args { device atomic_uint *n; };
[[object]] void @FN@(object_data L &l [[payload]], mesh_grid_properties p, uint t [[thread_index_in_threadgroup]],
                     uint g [[threadgroup_position_in_grid]], %(args)s) {
    atomic_fetch_add_explicit(&%(n)s[1], 1, memory_order_relaxed);
    if (t == 0) {
        atomic_fetch_add_explicit(&%(n)s[0], 1, memory_order_relaxed);
        atomic_fetch_add_explicit(&%(n)s[2 + g], 1, memory_order_relaxed);
        l.g = g; p.set_threadgroups_per_grid(uint3(1)); } }
"""
BOUND = {"args": "device atomic_uint *n [[buffer(0)]]", "n": "n"}
ARGUMENT = {"args": "constant Args &a [[buffer(0)]]", "n": "a.n"}
# Threadgroup g fills cell g of 32 x 32 cells of 2 x 2 pixels. n[0]: threadgroups, n[1 + g]: threadgroup g.
MESH = """
struct L { uint g; };
struct V { float4 pos [[position]]; };
using M = mesh<V, void, 4, 2, topology::triangle>;
[[mesh]] void @FN@(M m, uint t [[thread_index_in_threadgroup]], %s, device atomic_uint *n [[buffer(0)]]) {
    uint g = %s;
    if (t == 0) {
        atomic_fetch_add_explicit(&n[0], 1, memory_order_relaxed); atomic_fetch_add_explicit(&n[1 + g], 1, memory_order_relaxed); }
    float2 corner = float2(g %% 32 + (t & 1), g / 32 + (t >> 1)) / 16.0 - 1.0;
    V v; v.pos = float4(corner.x, -corner.y, 0.0, 1.0); m.set_vertex(t, v);
    if (t < 2) for (uint i = 0; i < 3; i++) m.set_index(3 * t + i, t + i);
    if (t == 0) m.set_primitive_count(2); }
"""
LAUNCHED, ALONE = ("const object_data L &l [[payload]]", "l.g"), ("uint at [[threadgroup_position_in_grid]]", "at")
# Two triangles for each cell, their vertices not shared. n[0]: vertices, n[1 + v]: vertex v.
VERTEX_FN = """
vertex float4 @FN@(uint v [[vertex_id]], device atomic_uint *n [[buffer(0)]]) {
    atomic_fetch_add_explicit(&n[0], 1, memory_order_relaxed); atomic_fetch_add_explicit(&n[1 + v], 1, memory_order_relaxed);
    uint g = v / 6, k = v % 6, t = k < 3 ? k : k - 2;
    float2 at = float2(g % 32 + (t & 1), g / 32 + (t >> 1)) / 16.0 - 1.0;
    return float4(at.x, -at.y, 0.0, 1.0); }
"""


def cells(c, count):
    img = Image(c.w, c.h, CLEAR)
    for g in range(count):
        x, y = 2 * (g % 32), 2 * (g // 32)
        ref.fill_rect(img, x, y, x + 2, y + 2, GREEN)
    return img


def draw(c, groups, how=None):
    """``groups`` threadgroups: of an object function that launches one mesh threadgroup each (``how`` it has its counters), or of the
    mesh function alone. Checks every count and the picture."""
    t, launched, ran = c.texture(FMT), c.buffer(bytes(4 * (2 + groups))), c.buffer(bytes(4 * (1 + groups)))
    object_ = c.function(OBJECT % how, "object") if how else 0
    pid = mesh_pipe(c, c.function(MESH % (LAUNCHED if how else ALONE), "mesh"), c.function(FS_GREEN, "fragment"), [FMT], object_,
                    (THREADS if how else 0, 4), 16 if how else 0)
    counters = [] if not how else wire.mesh_buffer(wire.OBJECT_STAGE, 0, launched)
    if how is ARGUMENT:
        table = c.buffer(bytes(8))
        c.patch(table, 0, launched)
        counters = [wire.mesh_buffer(wire.OBJECT_STAGE, 0, table), wire.use(launched, usage=3)]
    c.commit(target_pass(t, c.w, c.h), wire.pipeline(pid), counters, wire.mesh_buffer(MESH_STAGE, 0, ran),
             wire.draw_mesh_threadgroups((groups, 1, 1), (THREADS if how else 1, 1, 1), (4, 1, 1)), wire.end())
    if how:
        c.check_buffer("object", launched, 0, u32(groups, THREADS * groups, *[1] * groups), WORDS)
    c.check_buffer("mesh", ran, 0, u32(groups, *[1] * groups), WORDS)
    c.check("color", t, FMT, cells(c, groups))
    return c


def object_(groups, name, how=BOUND):
    return lambda: draw(Case(f"invocations_object_{name}", "modern", f"{groups} object threadgroups of {THREADS} threads count themselves, "
                             "their threads and the mesh threadgroup each launches" +
                             (", through a pointer in an argument buffer" if how is ARGUMENT else "")), groups, how)


def mesh():
    return draw(Case("invocations_mesh", "modern", "1024 mesh threadgroups without an object function count themselves"), 1024)


def vertex():
    count = 6 * 512
    c = Case("invocations_vertex", "modern", f"{count} vertices of a draw without indices count themselves. Vulkan lets it run more than once for each")
    t, ran = c.texture(FMT), c.buffer(bytes(4 * (1 + count)))
    pid = c.pipeline(c.function(VERTEX_FN, "vertex"), c.function(FS_GREEN, "fragment"), [FMT], topo=wire.TOPO_TRIANGLE)
    c.commit(target_pass(t, c.w, c.h), wire.pipeline(pid), wire.buffer(VERTEX, 0, ran), wire.draw(TRIANGLE, 0, count), wire.end())
    c.check_buffer("vertex", ran, 0, u32(count, *[1] * count), WORDS)
    c.check("color", t, FMT, cells(c, 512))
    return c


CASES = [object_(3, "few"), object_(1024, "many"), object_(3, "argument", ARGUMENT), mesh, vertex]
