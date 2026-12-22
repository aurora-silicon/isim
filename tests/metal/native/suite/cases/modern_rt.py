"""Ray tracing in the modern family: Apple-compiled compute kernels tracing acceleration structures.

Each case builds a triangle BLAS on the GPU and traces an 8x8 grid of rays along +z, one per thread.
The instance cases exercise BLAS selection, transforms, user IDs and the ray mask. The other
triangle cases bind the BLAS directly and use a 0.375 grid. Every hit distance is a plane's exact world-space z,
so the expected types, primitive ids and distances are exact. Barycentrics are
checked to 1e-5, in a case of their own. See rt_layout.md for each target’s admitted profiles.

intersect_boxes traces a bounding-box structure instead: three boxes in one geometry, each around a disc that an
[[intersection(bounding_box)]] function from an intersection function table tests exactly. box_reject_all traces
the same structure and table with a function that accepts no candidate: every ray misses.

Scene (z planes, xy extents):
  0: z=2, (-1,-1) (1,-1) (-1,1)    the lower-left half of the unit square
  1: z=4, (1,1) (-1,1) (1,-1)      the upper-right half
  2: z=5, (-8,-8) (16,-8) (-8,16)  under every ray
The direct BLAS cases use max_distance 3 in odd rows and 100 in even rows.
"""
from struct import pack

from cases.common import *  # noqa: F401,F403
import wire

N = 8
AS_BYTES = 1 << 16
SCRATCH_BYTES = 1 << 16
TRIS = [
    [(-1.0, -1.0, 2.0), (1.0, -1.0, 2.0), (-1.0, 1.0, 2.0)],
    [(1.0, 1.0, 4.0), (-1.0, 1.0, 4.0), (1.0, -1.0, 4.0)],
    [(-8.0, -8.0, 5.0), (16.0, -8.0, 5.0), (-8.0, 16.0, 5.0)],
]
MISS = (0, 0xFFFFFFFF, 0xFFFFFFFF, 0)

HEAD = """
#include <metal_raytracing>
using namespace metal::raytracing;
static ray grid_ray(uint2 t) {
    return ray(float3(-1.4375f + 0.375f * float(t.x), -1.3125f + 0.375f * float(t.y), 0.0f),
               float3(0.0f, 0.0f, 1.0f), 0.0f, (t.y & 1) ? 3.0f : 100.0f);
}
"""

KS_INTERSECT = HEAD + """
kernel void @FN@(primitive_acceleration_structure scene [[buffer(0)]], device uint4 *out [[buffer(1)]],
                 device float2 *bary [[buffer(2)]], uint2 t [[thread_position_in_grid]]) {
    intersector<triangle_data> trace;
    trace.assume_geometry_type(geometry_type::triangle);
    trace.force_opacity(forced_opacity::opaque);
    auto h = trace.intersect(grid_ray(t), scene);
    uint i = t.y * 8 + t.x;
    bool hit = h.type != intersection_type::none;
    out[i] = hit ? uint4(uint(h.type), h.primitive_id, h.geometry_id, as_type<uint>(h.distance))
                 : uint4(0, ~0u, ~0u, 0);
    bary[i] = hit ? h.triangle_barycentric_coord : float2(0.0f);
}
"""

KS_QUERY = HEAD + """
kernel void @FN@(primitive_acceleration_structure scene [[buffer(0)]], device uint4 *out [[buffer(1)]],
                 uint2 t [[thread_position_in_grid]]) {
    intersection_query<triangle_data> q;
    intersection_params p;
    p.assume_geometry_type(geometry_type::triangle);
    p.force_opacity(forced_opacity::non_opaque);
    q.reset(grid_ray(t), scene, p);
    while (q.next()) {
        // Reject triangle 0: its rays go on to what lies behind it.
        if (q.get_candidate_intersection_type() == intersection_type::triangle &&
            q.get_candidate_primitive_id() != 0)
            q.commit_triangle_intersection();
    }
    uint i = t.y * 8 + t.x;
    out[i] = q.get_committed_intersection_type() == intersection_type::none ? uint4(0, ~0u, ~0u, 0) :
        uint4(uint(q.get_committed_intersection_type()), q.get_committed_primitive_id(),
              q.get_committed_geometry_id(), as_type<uint>(q.get_committed_distance()));
}
"""


KS_BOXES = HEAD + """
kernel void @FN@(primitive_acceleration_structure scene [[buffer(0)]], intersection_function_table<> table [[buffer(1)]],
                 device uint4 *out [[buffer(2)]], uint2 t [[thread_position_in_grid]]) {
    intersector<> trace;
    trace.assume_geometry_type(geometry_type::bounding_box);
    auto h = trace.intersect(grid_ray(t), scene, table);
    uint i = t.y * 8 + t.x;
    out[i] = h.type == intersection_type::none ? uint4(0, ~0u, ~0u, 0)
           : uint4(uint(h.type), h.primitive_id, h.geometry_id, as_type<uint>(h.distance));
}
"""

IS_DISC = HEAD + """
struct DiscHit { bool accept [[accept_intersection]]; float distance [[distance]]; };
// Box p holds the disc discs[p] = (x, y, plane z, radius^2), facing -z: accept rays strictly inside it.
[[intersection(bounding_box)]] DiscHit @FN@(float3 o [[origin]], float3 d [[direction]], float tmin [[min_distance]],
                                            float tmax [[max_distance]], uint p [[primitive_id]],
                                            const device float4 *discs [[buffer(0)]]) {
    float4 s = discs[p];
    float2 q = o.xy - s.xy;
    float t = (s.z - o.z) / d.z;
    DiscHit h; h.accept = dot(q, q) < s.w && t >= tmin && t <= tmax; h.distance = t; return h;
}
"""

# (x, y, plane z, radius^2). Ray origins have odd sixteenths, so |o - centre|^2 is 2 mod 8 in 1/256ths and never
# equals a radius^2 that is 0 mod 8 in them (0.5, 4): every disc test is exact.
DISCS = [(-0.5, -0.5, 2.0, 0.5), (0.5, 0.5, 4.0, 0.5), (0.0, 0.0, 5.0, 4.0)]
BOX_TYPE = 2   # intersection_type::bounding_box


def origin(x, y):
    return -1.4375 + 0.375 * x, -1.3125 + 0.375 * y


def inside(p, tri):
    """Strictly inside the triangle's xy projection, at least 0.05 from every edge, or None near an edge."""
    (x, y), sides = p, []
    for a, b in ((tri[0], tri[1]), (tri[1], tri[2]), (tri[2], tri[0])):
        ex, ey = b[0] - a[0], b[1] - a[1]
        sides.append((ex * (y - a[1]) - ey * (x - a[0])) / (ex * ex + ey * ey) ** 0.5)
    if min(abs(s) for s in sides) < 0.05:
        raise ValueError(f"ray {p} too close to an edge of {tri}")
    return all(s > 0 for s in sides) or all(s < 0 for s in sides)


def bary(p, tri):
    """(u, v): the weights of vertices 1 and 2 (Metal's triangle_barycentric_coord)."""
    (x, y), (a, b, c) = p, tri
    det = (b[0] - a[0]) * (c[1] - a[1]) - (c[0] - a[0]) * (b[1] - a[1])
    u = ((x - a[0]) * (c[1] - a[1]) - (c[0] - a[0]) * (y - a[1])) / det
    v = ((b[0] - a[0]) * (y - a[1]) - (x - a[0]) * (b[1] - a[1])) / det
    return u, v


def expected(tris, reject=()):
    """[(type, primitive, geometry, distance bits)] and [(u, v) or None] per ray, row-major."""
    hits, coords = [], []
    for y in range(N):
        for x in range(N):
            p = origin(x, y)
            tmax = 3.0 if y & 1 else 100.0
            best = None
            for k, tri in enumerate(tris):
                if inside(p, tri) and k not in reject and tri[0][2] <= tmax and (best is None or tri[0][2] < tris[best][0][2]):
                    best = k
            if best is None:
                hits.append(MISS)
                coords.append(None)
            else:
                dist = pack("<f", tris[best][0][2])
                hits.append((1, best, 0, int.from_bytes(dist, "little")))
                coords.append(bary(p, tris[best]))
    return hits, coords


def expected_discs():
    """(type, primitive, geometry, distance bits) of the closest accepted disc per ray, row-major."""
    hits = []
    for y in range(N):
        for x in range(N):
            ox, oy = origin(x, y)
            tmax = 3.0 if y & 1 else 100.0
            best = None
            for k, (cx, cy, z, r2) in enumerate(DISCS):
                if (ox - cx) ** 2 + (oy - cy) ** 2 < r2 and z <= tmax and (best is None or z < DISCS[best][2]):
                    best = k
            hits.append(MISS if best is None else
                        (BOX_TYPE, best, 0, int.from_bytes(pack("<f", DISCS[best][2]), "little")))
    return hits


def vertices(tris):
    return b"".join(pack("<3f", *v) for tri in tris for v in tri)


def build(c, vbuf, desc):
    """A new acceleration structure built from desc in its own command buffer."""
    accel = c.accel(AS_BYTES)
    scratch = c.buffer(length=SCRATCH_BYTES)
    c.commit(wire.as_begin(), wire.as_build(accel, scratch, 0, desc), wire.as_end())
    return accel, scratch


def trace(c, kernel, accel, n_out=2):
    pid = c.compute_pipeline(c.function(kernel, "kernel"))
    out = c.buffer(bytes(16 * N * N))
    extra = [c.buffer(bytes(8 * N * N))] if n_out == 2 else []
    binds = [wire.cs_buffer(1, out)] + [wire.cs_buffer(2 + i, b) for i, b in enumerate(extra)]
    c.commit(wire.cs_begin(), wire.cs_pipeline(pid), wire.cs_as(accel, 0), *binds,
             wire.dispatch_threads((N, N, 1), (N, N, 1)), wire.cs_end())
    return out, extra


def check_hits(c, out, hits):
    c.check_buffer("hits", out, 0, b"".join(pack("<4I", *h) for h in hits), wire.spec(wire.UNSIGNED, 4, 4, 4))


def check_bary(c, buf, coords):
    data = b"".join(pack("<2f", *(uv or (0.0, 0.0))) for uv in coords)
    care = [uv is not None for uv in coords for _ in range(2)]
    c.check_buffer("barycentrics", buf, 0, data, wire.spec(wire.FLOAT, 4, 4, 2, 1e-5, care=True), care)


def permuted(c, tris, fmt):
    """Vertices in a permuted order, put back together by an index buffer of `fmt` (H or I)."""
    flat = [v for tri in tris for v in tri]
    order = [4, 0, 7, 2, 8, 5, 1, 6, 3]
    vbuf = c.buffer(b"".join(pack("<3f", *flat[i]) for i in order))
    ibuf = c.buffer(pack(f"<{len(order)}{fmt}", *[order.index(i) for i in range(len(order))]))
    return vbuf, ibuf


def intersect_closest():
    c = Case("modern_rt_intersect_closest", "modern",
             "intersector<triangle_data> closest hit on a 3-triangle primitive acceleration structure: "
             "type, primitive id, geometry id, distance; max_distance culls")
    vbuf = c.buffer(vertices(TRIS))
    accel, _ = build(c, vbuf, wire.desc_triangles(vbuf, len(TRIS)))
    out, _ = trace(c, KS_INTERSECT, accel)
    check_hits(c, out, expected(TRIS)[0])
    return c


def intersect_barycentrics():
    c = Case("modern_rt_intersect_barycentrics", "modern",
             "intersector<triangle_data> triangle_barycentric_coord of each closest hit (1e-5)")
    vbuf = c.buffer(vertices(TRIS))
    accel, _ = build(c, vbuf, wire.desc_triangles(vbuf, len(TRIS)))
    _, (bary_buf,) = trace(c, KS_INTERSECT, accel)
    check_bary(c, bary_buf, expected(TRIS)[1])
    return c


def intersect_indexed():
    c = Case("modern_rt_intersect_indexed", "modern",
             "intersector<triangle_data> over uint16-indexed triangles whose vertices are stored permuted")
    vbuf, ibuf = permuted(c, TRIS, "H")
    accel, _ = build(c, vbuf, wire.desc_triangles(vbuf, len(TRIS), index_buf=ibuf, index_type=wire.U16))
    out, _ = trace(c, KS_INTERSECT, accel)
    check_hits(c, out, expected(TRIS)[0])
    return c


KS_INSTANCES = HEAD + """
kernel void @FN@(instance_acceleration_structure scene [[buffer(0)]], device uint4 *out [[buffer(1)]],
                 uint2 t [[thread_position_in_grid]]) {
    intersector<triangle_data, instancing> trace;
    trace.assume_geometry_type(geometry_type::triangle);
    trace.force_opacity(forced_opacity::opaque);
    float x = (t.x < 4 ? -2.0f : 2.0f) + float(t.x & 3) * 0.5f - 0.75f;
    float y = float(t.y & 3) * 0.5f - 0.625f;
    ray r(float3(x, y, 0.0f), float3(0.0f, 0.0f, 1.0f), 0.0f, 100.0f);
    auto h = trace.intersect(r, scene, t.y < 4 ? 3u : 1u);
    out[t.y * 8 + t.x] = h.type == intersection_type::triangle ?
        uint4(h.instance_id, h.user_instance_id, h.primitive_id, as_type<uint>(h.distance)) : uint4(~0u);
}
"""


def intersect_instances():
    c = Case("modern_rt_intersect_instances", "modern",
             "two masked instances of one BLAS, exact instance index, 32-bit user ID, primitive ID and distance")
    vbuf = c.buffer(vertices(TRIS[:2]))
    blas, _ = build(c, vbuf, wire.desc_triangles(vbuf, 2))
    # Padded UserID records, both indexing entry zero. Vary translation in x and z.
    scene = [(-2, 1, 1, 0xA1234567), (2, 3, 2, 0xFE765432)]
    records = b"".join(pack("<12f5I12x", 1, 0, 0, 0, 1, 0, 0, 0, 1, x, 0, z, 0, mask, 0, 0, uid)
                       for x, z, mask, uid in scene)
    buf = c.buffer(bytes(64) + records)
    desc = wire.desc_instances(buf, 2, [blas], offset=64, stride=80, user_id=True)
    c.records.append(wire.as_sizes(desc))
    tlas, _ = build(c, buf, desc)
    c.records.append((wire.AS_RESOURCE_ID, wire.u64(tlas)))
    out, _ = trace(c, KS_INSTANCES, tlas, n_out=1)
    hits = []
    for y in range(N):
        for x in range(N):
            instance = x // 4
            _, dz, mask, uid = scene[instance]
            point = ((x % 4) * 0.5 - 0.75, (y % 4) * 0.5 - 0.625)
            primitive, = [i for i, tri in enumerate(TRIS[:2]) if inside(point, tri)]
            distance = int.from_bytes(pack("<f", TRIS[primitive][0][2] + dz), "little")
            hits.append((instance, uid, primitive, distance) if mask & (3 if y < 4 else 1) else (0xFFFFFFFF,) * 4)
    check_hits(c, out, hits)
    return c


KS_TRANSFORMS = """
#include <metal_raytracing>
using namespace metal::raytracing;
kernel void @FN@(instance_acceleration_structure scene [[buffer(0)]], device float *out [[buffer(1)]],
                 uint2 t [[thread_position_in_grid]]) {
    intersector<triangle_data, instancing, world_space_data> trace;
    trace.assume_geometry_type(geometry_type::triangle);
    trace.force_opacity(forced_opacity::opaque);
    float x = t.x < 4 ? -4.0f : 4.0f;
    auto h = trace.intersect(ray(float3(x - 0.5f, -0.5f, 0), float3(0, 0, 1), 0, 100), scene);
    if (h.type != intersection_type::triangle) return;
    uint k = (t.y * 8 + t.x) * 28;
    out[k] = float(h.instance_id);
    out[k+1] = h.distance;
    out[k+2] = h.triangle_barycentric_coord.x;
    out[k+3] = h.triangle_barycentric_coord.y;
    for (uint c = 0; c < 4; ++c)
        for (uint r = 0; r < 3; ++r) {
            out[k + 4 + 3*c + r] = h.object_to_world_transform[c][r];
            out[k + 16 + 3*c + r] = h.world_to_object_transform[c][r];
        }
}
"""


def instance_transforms():
    c = Case("modern_rt_instance_transforms", "modern",
             "reverse BLAS order, nonuniform scale, both packed transforms, distance and barycentrics")
    blases = []
    for z in (2, 5):
        v = c.buffer(vertices([[(x, y, z) for x, y, _ in TRIS[0]]]))
        blases.append(build(c, v, wire.desc_triangles(v, 1))[0])
    records, expected = [], []
    for i, x in enumerate((-4, 4)):
        # Local point (-1/4, -1/2) gives exact barycentrics (3/8, 1/4).
        z = 1 + i
        forward = (2, 0, 0, 0, 1, 0, 0, 0, 2, x, 0, z)
        inverse = (0.5, 0, 0, 0, 1, 0, 0, 0, 0.5, -x / 2, 0, -z / 2)
        records.append(pack("<12f4I", *forward, 0, 255, 0, 1 - i))
        expected.append(pack("<28f", i, 2 * (5, 2)[i] + z, 0.375, 0.25, *forward, *inverse))
    buf = c.buffer(b"".join(records))
    tlas, _ = build(c, buf, wire.desc_instances(buf, 2, blases))
    pid = c.compute_pipeline(c.function(KS_TRANSFORMS, "kernel"))
    data = (expected[0] * 4 + expected[1] * 4) * N
    out = c.buffer(bytes(len(data)))
    c.commit(wire.cs_begin(), wire.cs_pipeline(pid), wire.cs_as(tlas, 0), wire.cs_buffer(1, out),
             wire.dispatch_threads((N, N, 1), (N, N, 1)), wire.cs_end())
    c.check_buffer("transforms", out, 0, data, wire.spec(wire.FLOAT, 4, 4, 28))
    return c


def query_candidates():
    c = Case("modern_rt_query_candidates", "modern",
             "intersection_query<triangle_data> over non-opaque uint32-indexed triangles: the loop commits every "
             "candidate but triangle 0, so its rays reach the triangles behind it.")
    vbuf, ibuf = permuted(c, TRIS, "I")
    desc = wire.desc_triangles(vbuf, len(TRIS), index_buf=ibuf, index_type=wire.U32, opaque=False)
    accel, _ = build(c, vbuf, desc)
    out, _ = trace(c, KS_QUERY, accel, n_out=1)
    check_hits(c, out, expected(TRIS, reject={0})[0])
    return c


def refit_copy():
    c = Case("modern_rt_refit_copy", "modern",
             "refit in place after moving triangle 0 to z=1.5 (usage refit), then copy the structure and trace the copy")
    vbuf = c.buffer(vertices(TRIS))
    desc = wire.desc_triangles(vbuf, len(TRIS), usage=1)
    accel, scratch = build(c, vbuf, desc)
    moved = [[(x, y, 1.5) for x, y, _ in TRIS[0]]] + TRIS[1:]
    c.write(vbuf, 0, vertices(moved[:1]))
    copy = c.accel(AS_BYTES)
    c.commit(wire.as_begin(), wire.as_refit(accel, 0, scratch, 0, desc), wire.as_end())
    c.commit(wire.as_begin(), wire.as_copy(accel, copy), wire.as_end())
    out, _ = trace(c, KS_INTERSECT, copy)
    check_hits(c, out, expected(moved)[0])
    return c


def intersect_boxes():
    c = Case("modern_rt_intersect_boxes", "modern",
             "intersector<> over a bounding-box primitive acceleration structure (one geometry of 3 boxes) with an "
             "[[intersection(bounding_box)]] function in slot 0 of an intersection function table (its discs at "
             "table buffer 0): type, primitive id, geometry id, distance. Needs a driver that runs linked "
             "intersection leaf programs (IF3, rt_layout.md)")
    check_hits(c, trace_boxes(c, IS_DISC), expected_discs())
    return c


def trace_boxes(c, function):
    """KS_BOXES over one bounding-box geometry of 3 boxes (one around each disc of DISCS, table offset 0) with
    `function` in slot 0 of an intersection function table and the discs at table buffer 0. Returns the hits buffer."""
    kernel = c.function(KS_BOXES, "kernel")
    disc = c.function(function, "intersection", wire_ok=True)
    pid = c.compute_pipeline_linked(kernel, [disc])
    boxes = c.buffer(b"".join(pack("<6f", x - 2.5, y - 2.5, z - 0.25, x + 2.5, y + 2.5, z + 0.25)
                              for x, y, z, _ in DISCS))
    discs = c.buffer(b"".join(pack("<4f", *d) for d in DISCS))
    accel = c.accel(AS_BYTES)
    scratch = c.buffer(length=SCRATCH_BYTES)
    desc = wire.desc_boxes([wire.box_geometry(boxes, len(DISCS))])
    c.commit(wire.as_begin(), wire.as_build(accel, scratch, 0, desc), wire.as_end())
    table = c.intersection_table(pid, [disc], [(0, discs, 0)])
    out = c.buffer(bytes(16 * N * N))
    c.commit(wire.cs_begin(), wire.cs_pipeline(pid), wire.cs_as(accel, 0), wire.cs_ift(table, 1),
             wire.cs_buffer(2, out), wire.cs_use(discs), wire.dispatch_threads((N, N, 1), (N, N, 1)), wire.cs_end())
    return out


IS_REJECT = HEAD + """
struct DiscHit { bool accept [[accept_intersection]]; float distance [[distance]]; };
// IS_DISC's interface and distance, but no candidate is ever accepted.
[[intersection(bounding_box)]] DiscHit @FN@(float3 o [[origin]], float3 d [[direction]], uint p [[primitive_id]],
                                            const device float4 *discs [[buffer(0)]]) {
    DiscHit h; h.accept = false; h.distance = (discs[p].z - o.z) / d.z; return h;
}
"""


def box_reject_all():
    c = Case("modern_rt_box_reject_all", "modern",
             "intersect_boxes' bounding-box structure and table layout (one geometry of 3 boxes, one "
             "[[intersection(bounding_box)]] function at table offset 0, its discs at table buffer 0), with a "
             "function that sets accept_intersection = false for every candidate: each ray enters 1 to 3 boxes "
             "and every one of the 64 rays misses (type none, ids ~0, distance 0)")
    # Every ray origin lies inside all three boxes' xy extents, so even rows (max distance 100) test 3 candidates
    # and odd rows (max distance 3) test the z = 2 box only.
    if any(not (x - 2.5 < ox < x + 2.5 and y - 2.5 < oy < y + 2.5) for x, y, _, _ in DISCS
           for ox, oy in (origin(i, j) for j in range(N) for i in range(N))):
        raise ValueError("every ray must enter every box")
    check_hits(c, trace_boxes(c, IS_REJECT), [MISS] * (N * N))
    return c


MODERN_CASES = [intersect_closest, intersect_barycentrics, intersect_indexed, intersect_instances, instance_transforms, query_candidates,
                refit_copy, intersect_boxes, box_reject_all]
