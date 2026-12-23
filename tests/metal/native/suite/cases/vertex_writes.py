"""Vertex, mesh and object functions that store to device buffers: with and without rasterization, with no fragment function, beside a
fragment function that stores too, and read again behind a barrier of the same pass; and a mesh function that only reads them. Every
value depends on the vertex and the instance alone, so a vertex that runs twice stores the same."""
from cases.common import *  # noqa: F401,F403
from cases.mesh_refused import KERNEL, kernel
from cases.mesh_shapes import mesh_pipe, rects_buffer as mesh_rects
from cases.modern_render import FS_COL, rects_buffer
import case as C
import wire
from formats import DEPTH
from wire import MESH_STAGE, f32, u32

FMT = "BGRA8Unorm"
WORDS = wire.spec(wire.UNSIGNED, 4, 4, 16)

VS_STORE = """
struct V { float4 pos [[position]]; float4 col [[flat]]; };
vertex V @FN@(uint vid [[vertex_id]], uint iid [[instance_id]], const device float4 *p [[buffer(0)]],
              constant float4 *cols [[buffer(1)]], device uint *out [[buffer(2)]]) {
    out[8 * iid + vid] = 100000 * (iid + 1) + 1000 * vid + uint(int(p[vid].x * 32.0) + 64);
    V o; o.pos = p[6 * iid + vid]; o.col = cols[iid]; return o; }
"""
# A transform whose results are the draw's only output: vertex attributes in, clip positions out, nothing rasterized.
VS_TRANSFORM = """
struct In { float2 at [[attribute(0)]]; };
vertex void @FN@(In in [[stage_in]], uint vid [[vertex_id]], constant float4 &m [[buffer(1)]], device float4 *out [[buffer(2)]]) {
    out[vid] = float4(in.at * m.xy + m.zw, 0.0, 1.0); }
"""
VS_DEPTH = """
vertex float4 @FN@(uint vid [[vertex_id]], const device float4 *p [[buffer(0)]], device uint *out [[buffer(1)]]) {
    out[vid] = 7 * vid + 3; return p[vid]; }
"""
VS_VOID = """
vertex void @FN@(uint vid [[vertex_id]], uint iid [[instance_id]], device uint *out [[buffer(1)]]) {
    out[6 * iid + vid] = 100 * iid + vid + 1; }
"""
# Bits of one word from every vertex, and a word a fragment stores beside them.
VS_ATOMIC = """
vertex float4 @FN@(uint vid [[vertex_id]], const device float4 *p [[buffer(0)]], device atomic_uint *seen [[buffer(1)]]) {
    atomic_fetch_or_explicit(seen, 1u << vid, memory_order_relaxed); return p[vid]; }
"""
FS_BOTH = """
fragment float4 @FN@(float4 pos [[position]], constant float4 &col [[buffer(0)]], device uint *out [[buffer(1)]]) {
    out[uint(pos.x) & 3] = 40 + (uint(pos.x) & 3); return col; }
"""
FS_READ = """
fragment float4 @FN@(const device uint *seen [[buffer(1)]]) { return seen[0] == 0x3f ? float4(0, 1, 0, 1) : float4(1, 0, 0, 1); }
"""
MS_STORE = """
struct V { float4 pos [[position]]; };
struct P { float4 col [[flat]]; };
using M = mesh<V, P, 4, 2, topology::triangle>;
[[mesh]] void @FN@(M m, uint t [[thread_index_in_threadgroup]], uint g [[threadgroup_position_in_grid]],
                   constant float4 *rects [[buffer(0)]], constant float4 *cols [[buffer(1)]], device uint *out [[buffer(2)]]) {
    float4 r = rects[g];
    out[4 * g + t] = 1000 * (g + 1) + t;
    V v; v.pos = float4((t & 1) ? r.z : r.x, (t & 2) ? r.w : r.y, 0.0, 1.0);
    m.set_vertex(t, v);
    if (t < 2) {
        P q; q.col = cols[g]; m.set_primitive(t, q);
        m.set_index(3 * t, t); m.set_index(3 * t + 1, t + 1); m.set_index(3 * t + 2, t + 2);
    }
    if (t == 0) m.set_primitive_count(2);
}
"""
# The object function stores the grid it launches and a word for each of its threads, the mesh function as above.
OS_STORE = """
struct L { uint n; };
[[object]] void @FN@(object_data L &l [[payload]], mesh_grid_properties g, uint t [[thread_index_in_threadgroup]],
                     uint at [[threadgroup_position_in_grid]], device uint *out [[buffer(0)]]) {
    out[8 * at + t] = 100 * (at + 1) + t;
    if (t == 0) { l.n = 2; g.set_threadgroups_per_grid(uint3(2, 1, 1)); }
}
"""
FS_PRIM = """
struct P { float4 col [[flat]]; };
struct In { P p; };
fragment float4 @FN@(In in [[stage_in]]) { return in.p.col; }
"""
# A meshlet for each threadgroup, all of it read from device buffers, the colour of its primitives too. %(args)s and %(store)s:
# the buffer it writes and what it stores there.
MS_MESHLET = """
struct Meshlet { uint vertices, triangles, vertex_count, triangle_count; };
struct V { float4 pos [[position]]; };
struct P { float4 col [[flat]]; };
using M = mesh<V, P, 8, 4, topology::triangle>;
[[mesh]] void @FN@(M m, uint t [[thread_index_in_threadgroup]], uint g [[threadgroup_position_in_grid]],
                   const device packed_float3 *positions [[buffer(0)]], const device Meshlet *meshlets [[buffer(1)]],
                   const device uint *vertices [[buffer(2)]], const device uchar *triangles [[buffer(3)]],
                   const device float4 *cols [[buffer(4)]]%(args)s) {
    const device Meshlet &l = meshlets[g];
    if (t < l.vertex_count) {
        uint at = vertices[l.vertices + t];
        V v; v.pos = float4(float3(positions[at]), 1.0); m.set_vertex(t, v);%(store)s
    }
    if (t < l.triangle_count) {
        for (uint i = 0; i < 3; i++) m.set_index(3 * t + i, triangles[l.triangles + 3 * t + i]);
        P p; p.col = cols[g]; m.set_primitive(t, p);
    }
    if (t == 0) m.set_primitive_count(l.triangle_count);
}
"""
MESHLET_READS = {"args": "", "store": ""}
MESHLET_STORES = {"args": ", device uint *seen [[buffer(5)]]", "store": "\n        seen[at] = 1000 * (g + 1) + t;"}
# Green where every one of the ten words is there.
FS_SEEN = """
fragment float4 @FN@(const device uint *seen [[buffer(1)]]) {
    uint sum = 0;
    for (uint i = 0; i < 10; i++) sum += seen[i];
    return sum == 16021 ? float4(0, 1, 0, 1) : float4(1, 0, 0, 1); }
"""


def stored(p, w):
    """What VS_STORE's third term is for a vertex at window x of a target w wide."""
    return int((2.0 * p[0] / w - 1.0) * 32.0) + 64


def draw():
    c = Case("vertex_writes_draw", "modern", "a vertex function stores a word for each vertex and instance and returns a position and "
             "a flat colour: an instanced draw, and an indexed one into another part of the buffer")
    rects = [(4, 4, 28, 28), (36, 4, 60, 28), (4, 36, 28, 60)]
    t, out = c.texture(FMT), c.buffer(bytes(4 * 32))
    pid = c.pipeline(c.function(VS_STORE, "vertex"), c.function(FS_COL, "fragment"), [FMT], topo=wire.TOPO_TRIANGLE)
    order = [5, 4, 3, 2, 1, 0]
    c.commit(target_pass(t, c.w, c.h), wire.pipeline(pid), wire.buffer(VERTEX, 0, rects_buffer(c, rects)),
             wire.set_bytes(VERTEX, 1, C.float4s([PALETTE[0], PALETTE[1]])), wire.buffer(VERTEX, 2, out),
             wire.draw(TRIANGLE, 0, 6, 2),
             wire.buffer(VERTEX, 0, rects_buffer(c, rects[2:])), wire.set_bytes(VERTEX, 1, C.float4s([PALETTE[2]])),
             wire.buffer(VERTEX, 2, out, 64),
             wire.draw_indexed(TRIANGLE, 6, wire.U16, c.buffer(b"".join(i.to_bytes(2, "little") for i in order))), wire.end())
    words = [0] * 32
    for at, rect, instances in ((0, rects[0], 2), (16, rects[2], 1)):
        for i in range(instances):
            for v, p in enumerate(ref.rect_tris(*rect)):
                words[at + 8 * i + v] = 100000 * (i + 1) + 1000 * v + stored(p, c.w)
    c.check_buffer("words", out, 0, u32(*words), WORDS)
    img = Image(c.w, c.h, CLEAR)
    for r, col in zip(rects, PALETTE):
        ref.fill_rect(img, *r, col)
    c.check("color", t, FMT, img)
    return c


def transform():
    c = Case("vertex_writes_transform", "modern", "a void vertex function without rasterization or a fragment function transforms its "
             "[[stage_in]] points into a buffer; behind a barrier (vertex -> vertex) of the same pass a draw takes its positions from it")
    rect = (8, 16, 40, 56)
    t, out = c.texture(FMT), c.buffer(bytes(16 * 8))
    vd = C.VertexDescriptor([(0, 8, wire.STEP_VERTEX, 1)], [(0, "Float2", 0, 0)])
    pid = c.pipeline(c.function(VS_TRANSFORM, "vertex"), 0, [FMT], raster=False, topo=wire.TOPO_POINT, vd=vd,
                     apple={"rasterization_enabled": False})
    shown = c.pipeline(c.function(C.VS_POS, "vertex"), c.function(C.FS_CONST, "fragment"), [FMT], topo=wire.TOPO_TRIANGLE)
    points = ref.rect_tris(*rect)
    c.commit(target_pass(t, c.w, c.h), wire.pipeline(pid), wire.buffer(VERTEX, 0, c.buffer(b"".join(f32(*map(float, p)) for p in points))),
             wire.set_bytes(VERTEX, 1, f32(2.0 / c.w, -2.0 / c.h, -1.0, 1.0)), wire.buffer(VERTEX, 2, out), wire.draw(wire.POINT, 0, 6),
             wire.re_barrier(wire.RS_VERTEX, wire.RS_VERTEX),
             wire.pipeline(shown), wire.buffer(VERTEX, 0, out), wire.set_bytes(FRAGMENT, 0, f32(*PALETTE[4])), wire.draw(TRIANGLE, 0, 6),
             wire.end())
    c.check_buffer("positions", out, 0, C.clip_positions(points, c.w, c.h) + bytes(32), wire.spec(wire.FLOAT, 4, 4, 16))
    img = Image(c.w, c.h, CLEAR)
    ref.fill_rect(img, *rect, PALETTE[4])
    c.check("color", t, FMT, img)
    return c


def depth():
    c = Case("vertex_writes_depth", "modern", "a vertex function with no fragment function stores a word for each vertex and its "
             "rectangle's depth; a draw behind it shows where the depth is")
    t, dt, out = c.texture(FMT), c.texture("Depth32Float"), c.buffer(bytes(32))
    raw = DEPTH["Depth32Float"]
    first = c.pipeline(c.function(VS_DEPTH, "vertex"), 0, [Color(FMT, mask=0)], depth=raw, topo=wire.TOPO_TRIANGLE)
    behind = c.pipeline(c.function(C.VS_POS, "vertex"), c.function(C.FS_CONST, "fragment"), [FMT], depth=raw, topo=wire.TOPO_TRIANGLE)
    near = c.buffer(C.clip_positions(ref.rect_tris(12, 8, 44, 40), c.w, c.h, 0.25))
    far = c.buffer(C.clip_positions(ref.rect_tris(0, 0, 64, 64), c.w, c.h, 0.5))
    c.commit(target_pass(t, c.w, c.h, depth=Attachment(dt, clear=(1.0, 0, 0, 0), store=wire.STORE_DONT_CARE)),
             wire.dss(c.depth_stencil("Less", True)), wire.pipeline(first), wire.buffer(VERTEX, 0, near),
             wire.buffer(VERTEX, 1, out), wire.draw(TRIANGLE, 0, 6), wire.pipeline(behind), wire.buffer(VERTEX, 0, far),
             wire.set_bytes(FRAGMENT, 0, f32(*PALETTE[3])), wire.draw(TRIANGLE, 0, 6), wire.end())
    c.check_buffer("words", out, 0, u32(*[7 * v + 3 for v in range(6)], 0, 0), WORDS)
    img = Image(c.w, c.h, PALETTE[3])
    ref.fill_rect(img, 12, 8, 44, 40, CLEAR)
    c.check("color", t, FMT, img)
    return c


def discard():
    c = Case("vertex_writes_discard", "modern", "triangles of a void vertex function without rasterization, in a pass whose depth test "
             "passes and writes: each vertex of 2 instances stores a word, and no colour or depth changes, as a draw behind it shows: "
             "refused, never an answer")
    # The draw still writes depth on an M3 Pro (recipes.check_unrasterized_writes). Once it does not, these two lines go.
    c.refused = "unsupported vertex writable pointer (slot 1) without rasterization, beside a depth or stencil attachment"
    c.commit(*kernel(c))
    t, dt, out = c.texture(FMT), c.texture("Depth32Float"), c.buffer(bytes(64))
    raw = DEPTH["Depth32Float"]
    off = c.pipeline(c.function(VS_VOID, "vertex"), 0, [FMT], depth=raw, raster=False, topo=wire.TOPO_TRIANGLE,
                     apple={"rasterization_enabled": False})
    behind = c.pipeline(c.function(C.VS_POS, "vertex"), c.function(C.FS_CONST, "fragment"), [Color(FMT, blend=True, src="One", dst="One")],
                        depth=raw, topo=wire.TOPO_TRIANGLE)
    far = c.buffer(C.clip_positions(ref.rect_tris(0, 0, 64, 64), c.w, c.h, 0.984375))
    c.commit(target_pass(t, c.w, c.h, depth=Attachment(dt, clear=(1.0, 0, 0, 0), store=wire.STORE_DONT_CARE)),
             wire.dss(c.depth_stencil("Less", True)), wire.pipeline(off), wire.buffer(VERTEX, 1, out), wire.draw(TRIANGLE, 0, 6, 2),
             wire.pipeline(behind), wire.buffer(VERTEX, 0, far), wire.set_bytes(FRAGMENT, 0, f32(0.0, 0.0, 1.0, 0.0)),
             wire.draw(TRIANGLE, 0, 6), wire.end())
    c.check_buffer("words", out, 0, u32(*[100 * i + v + 1 for i in range(2) for v in range(6)], 0, 0, 0, 0), WORDS)
    c.check("color", t, FMT, Image(c.w, c.h, (0.0, 0.0, 1.0, 1.0)))
    return c


def both():
    c = Case("vertex_writes_both", "modern", "the vertex function sets a bit of one word atomically and the fragment function stores "
             "words of its own; behind a barrier (vertex -> fragment) of the same pass a fragment function reads the bits")
    t, seen, out = c.texture(FMT), c.buffer(bytes(16)), c.buffer(bytes(16))
    pid = c.pipeline(c.function(VS_ATOMIC, "vertex"), c.function(FS_BOTH, "fragment"), [FMT], topo=wire.TOPO_TRIANGLE)
    read = c.pipeline(c.function(C.VS_POS, "vertex"), c.function(FS_READ, "fragment"), [FMT], topo=wire.TOPO_TRIANGLE)
    a, b = (4, 4, 28, 28), (36, 36, 60, 60)
    c.commit(target_pass(t, c.w, c.h), wire.pipeline(pid), wire.buffer(VERTEX, 0, rects_buffer(c, [a])), wire.buffer(VERTEX, 1, seen),
             wire.set_bytes(FRAGMENT, 0, f32(*PALETTE[2])), wire.buffer(FRAGMENT, 1, out), wire.draw(TRIANGLE, 0, 6),
             wire.re_barrier(wire.RS_VERTEX, wire.RS_FRAGMENT),
             wire.pipeline(read), wire.buffer(VERTEX, 0, rects_buffer(c, [b])), wire.buffer(FRAGMENT, 1, seen), wire.draw(TRIANGLE, 0, 6),
             wire.end())
    c.check_buffer("bits", seen, 0, u32(0x3f, 0, 0, 0), WORDS)
    c.check_buffer("fragment_words", out, 0, u32(40, 41, 42, 43), WORDS)
    img = Image(c.w, c.h, CLEAR)
    ref.fill_rect(img, *a, PALETTE[2])
    ref.fill_rect(img, *b, (0.0, 1.0, 0.0, 1.0))
    c.check("color", t, FMT, img)
    return c


def mesh(object_=False, refused=False):
    """With an object function in front it launches the same two mesh threadgroups. An M5 must refuse that one by name
    (mesh.check_runs_once): there REFUSED takes its place, behind a kernel that shows the driver is there (refused.sh)."""
    c = Case(("vertex_writes_object" if object_ else "vertex_writes_mesh") + "_refused" * refused, "modern",
             ("an object function stores a word for each thread, and so does the mesh function it launches" if object_
              else "a mesh function stores a word for each thread beside its vertices")
             + ": refused on an M5, never an answer" * refused)
    if refused:
        c.refused = "object function that stores to memory"
        kernel = c.function(KERNEL, "kernel")
        c.apple("compute", compute_function=kernel)
        c.commit(wire.cs_begin(), wire.cs_pipeline(c.compute_pipeline(kernel)), wire.cs_buffer(0, c.buffer(bytes(64))),
                 wire.dispatch_threads((16, 1, 1), (16, 1, 1)), wire.cs_end())
    rects = [(4, 4, 28, 28), (36, 36, 60, 60)]
    t, out = c.texture(FMT), c.buffer(bytes(4 * 12))
    launched = c.buffer(bytes(4 * 12))
    pid = mesh_pipe(c, c.function(MS_STORE, "mesh"), c.function(FS_PRIM, "fragment"), [FMT], c.function(OS_STORE, "object") if object_ else 0,
                    (8 if object_ else 0, 4), 16 if object_ else 0)
    c.commit(target_pass(t, c.w, c.h), wire.pipeline(pid),
             wire.mesh_buffer(MESH_STAGE, 0, mesh_rects(c, rects)), wire.mesh_bytes(MESH_STAGE, 1, C.float4s(PALETTE[5:7])),
             wire.mesh_buffer(MESH_STAGE, 2, out), wire.mesh_buffer(wire.OBJECT_STAGE, 0, launched) if object_ else [],
             wire.draw_mesh_threadgroups((1 if object_ else 2, 1, 1), (8 if object_ else 1, 1, 1), (4, 1, 1)), wire.end())
    if object_:
        c.check_buffer("launched", launched, 0, u32(*[100 + k for k in range(8)], 0, 0, 0, 0), WORDS)
    c.check_buffer("words", out, 0, u32(*[1000 * (g + 1) + k for g in range(2) for k in range(4)], 0, 0, 0, 0), WORDS)
    img = Image(c.w, c.h, CLEAR)
    for r, col in zip(rects, PALETTE[5:7]):
        ref.fill_rect(img, *r, col)
    c.check("color", t, FMT, img)
    return c


def meshlets(stores):
    """Two meshlets, a rectangle of 4 vertices and one of 6, their vertices mixed in one buffer. The fragment reads primitive data:
    with that Apple marks every device buffer of the mesh function as written."""
    c = Case("vertex_writes_meshlets" if stores else "vertex_writes_meshlets_read", "modern",
             "a mesh function that reads meshlets from const device buffers and the fragment function primitive data" +
             ("; it stores a word for each vertex, which a fragment function reads behind a barrier (mesh -> fragment) of the same pass"
              if stores else "; it writes no buffer"))
    a, b, after = (4, 4, 28, 28), (36, 4, 60, 44), (4, 48, 60, 60)
    corners = [(a[0], a[1]), (a[2], a[1]), (a[0], a[3]), (a[2], a[3]),
               (b[0], b[1]), (b[2], b[1]), (b[0], 24), (b[2], 24), (b[0], b[3]), (b[2], b[3])]
    place = [7, 2, 9, 0, 4, 8, 1, 6, 3, 5]  # where vertex i of the two meshlets lies
    points = [None] * 10
    for at, (x, y) in zip(place, corners):
        points[at] = f32(2.0 * x / c.w - 1.0, 1.0 - 2.0 * y / c.h, 0.5)
    quad = lambda i: [i, i + 1, i + 2, i + 1, i + 3, i + 2]
    t, seen = c.texture(FMT), c.buffer(bytes(48))
    buffers = [c.buffer(b"".join(points)), c.buffer(u32(0, 0, 4, 2, 4, 6, 6, 4)), c.buffer(u32(*place)),
               c.buffer(bytes(quad(0) + quad(0) + quad(2)) + bytes(2)), c.buffer(C.float4s(PALETTE[5:7]))] + ([seen] if stores else [])
    pid = mesh_pipe(c, c.function(MS_MESHLET % (MESHLET_STORES if stores else MESHLET_READS), "mesh"), c.function(FS_PRIM, "fragment"),
                    [FMT], threads=(0, 8))
    img = Image(c.w, c.h, CLEAR)
    ref.fill_rect(img, *a, PALETTE[5])
    ref.fill_rect(img, *b, PALETTE[6])
    behind = []
    if stores:
        read = c.pipeline(c.function(C.VS_POS, "vertex"), c.function(FS_SEEN, "fragment"), [FMT], topo=wire.TOPO_TRIANGLE)
        behind = [wire.re_barrier(wire.RS_MESH, wire.RS_FRAGMENT), wire.pipeline(read), wire.buffer(VERTEX, 0, rects_buffer(c, [after])),
                  wire.buffer(FRAGMENT, 1, seen), wire.draw(TRIANGLE, 0, 6)]
        ref.fill_rect(img, *after, (0.0, 1.0, 0.0, 1.0))
    c.commit(target_pass(t, c.w, c.h), wire.pipeline(pid), *[wire.mesh_buffer(MESH_STAGE, i, x) for i, x in enumerate(buffers)],
             wire.draw_mesh_threadgroups((2, 1, 1), (1, 1, 1), (8, 1, 1)), *behind, wire.end())
    if stores:
        words = [0] * 12
        for i, at in enumerate(place):
            words[at] = 1000 + i if i < 4 else 2000 + i - 4
        c.check_buffer("words", seen, 0, u32(*words), WORDS)
    c.check("color", t, FMT, img)
    return c


CASES = [draw, transform, depth, discard, both, mesh, lambda: mesh(True), lambda: mesh(True, True), lambda: meshlets(False), lambda: meshlets(True)]
