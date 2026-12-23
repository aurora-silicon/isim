"""Triangles that share an edge, hit from both sides.

A driver may put two such triangles into one record of its structure, with four vertices for the two, so their vertices are no longer in
the application's order. Here every quad is two triangles with a common edge. Each keeps its own number, winding and order of vertices,
and rays from in front and from behind ask for all that depends on them: the triangle's number, its facing, the distance and the
barycentric coordinates of the closest hit, found by an intersector or by a query that commits every candidate.

Three quads run along their common edge in opposite directions, as neighbours of a mesh do, and can become such a record. In the other
two the triangles are wound against each other, so they can't. The common edge may be any of the three of each triangle, which makes nine
ways to put two triangles together: three structures, whose corners start at another place each, have all nine.

The numbers of a quad's two triangles lie apart, so an answer taken from its partner shows. The case with instances traces a structure
twice, once moved and once turned half around the x axis, which shows its back to the rays from in front, and then the two the other way
round, so that each triangle is hit from both sides."""
from struct import pack

from cases.common import *  # noqa: F401,F403
from cases.modern_geometry import INSTANCE_OPAQUE, front_facing, instance_desc, transform, translate
from cases.modern_rt import bary, build
import wire

N = 16
NEAR_EDGE = 0.02
# Two triangles each, by their corners. The plane z = 7 lies behind the others for the rays from in front and before them for the rest.
QUADS = [
    [[(0.4375, 0, 2), (0, 6.6875, 2), (7.1875, 6.5625, 2)], [(0.4375, 0, 2), (7.1875, 6.5625, 2), (7.4375, 1, 2)]],  # both the same way round
    [[(8.5625, 0.4375, 3), (15.125, 7, 3), (8.625, 6.5625, 3)], [(15.125, 7, 3), (8.5625, 0.4375, 3), (15.4375, 0.4375, 3)]],  # the other way
    [[(0.4375, 8.5625, 4), (6.5625, 15.375, 4), (0.375, 15.4375, 4)], [(6.5625, 15.375, 4), (7.5, 8.75, 4), (0.4375, 8.5625, 4)]],  # one each way
    [[(15.625, 15.125, 5), (8.5625, 8.4375, 5), (8.875, 15.4375, 5)], [(8.5625, 8.4375, 5), (15.625, 15.125, 5), (15.5625, 8.125, 5)]],  # both the first way, the shared edge first
    [[(4.5625, 5.3125, 7), (11.4375, 4.75, 7), (11.25, 11.375, 7)], [(4.5625, 5.3125, 7), (4.625, 11.4375, 7), (11.25, 11.375, 7)]],  # over the middle, behind them
]
TRIS = [q[0] for q in QUADS] + [q[1] for q in reversed(QUADS)]
PAIRED = (0, 1, 3)  # the quads whose triangles run along the common edge in opposite directions
DEEP = 10.0     # where the rays from behind start
TURNED = ((1, 0, 0), (0, -1, 0), (0, 0, -1))

HEAD = """
#include <metal_raytracing>
using namespace metal::raytracing;
struct Hit { uint instance, primitive, front, type; float distance, u, v, zero; };
static ray grid_ray(uint3 t, float deep) {
    return ray(float3(float(t.x) + 0.5f, float(t.y) + 0.5f, t.z ? deep : 0.0f), float3(0.0f, 0.0f, t.z ? -1.0f : 1.0f), 0.0f, 100.0f); }
kernel void @FN@(@KIND@_acceleration_structure scene [[buffer(0)]], device Hit *out [[buffer(1)]], constant float &deep [[buffer(2)]],
                 uint3 t [[thread_position_in_grid]]) {
    Hit o = {~0u, ~0u, ~0u, 0, 0.0f, 0.0f, 0.0f, 0.0f};
"""
CLOSEST = HEAD + """
    intersector<triangle_data@TAGS@> trace;
    trace.assume_geometry_type(geometry_type::triangle);
    trace.force_opacity(forced_opacity::opaque);
    auto h = trace.intersect(grid_ray(t, deep), scene);
    if (h.type != intersection_type::none)
        o = {@ID@, h.primitive_id, uint(h.triangle_front_facing), uint(h.type), h.distance, h.triangle_barycentric_coord.x,
             h.triangle_barycentric_coord.y, 0.0f};
    out[(t.z * 16 + t.y) * 16 + t.x] = o; }
"""
QUERY = HEAD + """
    intersection_query<triangle_data@TAGS@> q;
    intersection_params p;
    p.assume_geometry_type(geometry_type::triangle);
    p.force_opacity(forced_opacity::non_opaque);
    q.reset(grid_ray(t, deep), scene@MASK@, p);
    while (q.next()) if (q.get_candidate_intersection_type() == intersection_type::triangle) q.commit_triangle_intersection();
    if (q.get_committed_intersection_type() != intersection_type::none)
        o = {@ID@, q.get_committed_primitive_id(), uint(q.is_committed_triangle_front_facing()), uint(q.get_committed_intersection_type()),
             q.get_committed_distance(), q.get_committed_triangle_barycentric_coord().x, q.get_committed_triangle_barycentric_coord().y, 0.0f};
    out[(t.z * 16 + t.y) * 16 + t.x] = o; }
"""


FRONT = "uint(q.is_committed_triangle_front_facing())"
CORNERS = "q.get_committed_triangle_barycentric_coord().x, q.get_committed_triangle_barycentric_coord().y"
TAKEN = "if (q.get_candidate_intersection_type() == intersection_type::triangle) "
SIDES = ("0.0f", "1.0f"), ("10.0f", "-1.0f")    # where the rays of one side start (10: DEEP), and which way they go
# The M5 Pro's compiler takes a query that reads the candidate's number (no triangle has the number 10) and whose rays differ only in x
# and y: so each side has a kernel of its own.
BARE = QUERY.replace(FRONT, "0u").replace(CORNERS, "0.0f, 0.0f").replace(TAKEN, TAKEN[:-2] + " && q.get_candidate_primitive_id() != 10u) ") \
    .replace("t.z ? deep : 0.0f", "@FROM@").replace("t.z ? -1.0f : 1.0f", "@WAY@").replace("(t.z * 16 + t.y)", "(@SIDE@u * 16 + t.y)")


def kernel_source(query, instanced, bare=False, side=0):
    ident = ("q.get_committed_instance_id()" if query else "h.instance_id") if instanced else "0u"
    code = BARE.replace("@FROM@", SIDES[side][0]).replace("@WAY@", SIDES[side][1]).replace("@SIDE@", str(side)) if bare else QUERY if query else CLOSEST
    return code.replace("@KIND@", "instance" if instanced else "primitive") \
        .replace("@TAGS@", ", instancing" if instanced else "").replace("@ID@", ident).replace("@MASK@", ", 0xffu" if instanced else "")


def covered(p, tri):
    """Whether the triangle's xy projection holds P, which must not lie close to an edge."""
    sides = []
    for a, b in ((tri[0], tri[1]), (tri[1], tri[2]), (tri[2], tri[0])):
        ex, ey = b[0] - a[0], b[1] - a[1]
        sides.append((ex * (p[1] - a[1]) - ey * (p[0] - a[0])) / (ex * ex + ey * ey) ** 0.5)
    if min(sides) > -NEAR_EDGE and min(map(abs, sides)) < NEAR_EDGE or max(sides) < NEAR_EDGE and min(map(abs, sides)) < NEAR_EDGE:
        raise ValueError(f"ray {p} too close to an edge of {tri}")
    return all(s > 0 for s in sides) or all(s < 0 for s in sides)


def expected(tris, deep):
    """The records of the closest hits, row by row: the rays from in front, then those from behind. tris: [(instance, number, corners)]."""
    words, floats = b"", b""
    for behind in (False, True):
        for y in range(N):
            for x in range(N):
                p, best = (x + 0.5, y + 0.5), None
                for inst, k, tri in tris:
                    z = tri[0][2]
                    if covered(p, tri) and (best is None or (z > best[2][0][2]) == behind):
                        best = inst, k, tri
                if best is None:
                    words += pack("<4I", 0xffffffff, 0xffffffff, 0xffffffff, 0)
                    floats += bytes(16)
                    continue
                inst, k, tri = best
                words += pack("<4I", inst, k, front_facing(tri) != behind, 1)
                floats += pack("<4f", deep - tri[0][2] if behind else tri[0][2], *bary(p, tri), 0.0)
    return words, floats


def started(n):
    """TRIS with the corners of the quads PAIRED starting N places later, and those of quad 3's second triangle one more."""
    turn = lambda tri, k: tri[k % 3:] + tri[:k % 3]
    quads = [[turn(tri, n + (q == 3 and second)) if q in PAIRED else tri for second, tri in enumerate(pair)] for q, pair in enumerate(QUADS)]
    return [q[0] for q in quads] + [q[1] for q in reversed(quads)]


def vertices(tris):
    return b"".join(pack("<3f", *v) for tri in tris for v in tri)


def look(c, label, pid, accel, tris, deep, bare=False):
    """Trace ACCEL with both sets of rays and compare every record with TRIS. The kernel's words and floats lie beside each other.
    BARE: without facing and barycentric coordinates, and PID is a pair, the pipeline of each side."""
    out = c.buffer(bytes(2 * N * N * 32))
    c.commit(wire.cs_begin(), [[wire.cs_pipeline(p), wire.cs_as(accel, 0), wire.cs_buffer(1, out), wire.cs_bytes(2, f32(deep)),
                                wire.dispatch_threads((N, N, 1 if bare else 2), (N, N, 1))] for p in (pid if bare else [pid])], wire.cs_end())
    words, floats = expected(tris, deep)
    data = b"".join(words[i:i + 16] + floats[i:i + 16] for i in range(0, len(words), 16))
    ids, places = [True, True, not bare, True] + [False] * 4, [False] * 4 + [True, not bare, not bare, True]
    c.check_buffer(label + "_ids", out, 0, data, wire.spec(wire.UNSIGNED, 4, 4, 8, care=True), ids * (2 * N * N))
    c.check_buffer(label + "_places", out, 0, data, wire.spec(wire.FLOAT, 4, 4, 8, 2e-5, care=True), places * (2 * N * N))


def placed(tris, inst, m):
    """TRIS of instance INST with the matrix M, as `expected` takes them."""
    return [(inst, k, [transform(m, v) for v in tri]) for k, tri in enumerate(tris)]


def scene(name, about, query=False, instanced=False, bare=False):
    def make():
        c = Case("rt_pairs_" + name, "modern", about)
        pid = [c.compute_pipeline(c.function(kernel_source(query, instanced, bare, side), "kernel")) for side in (range(2) if bare else range(1))]
        pid = pid if bare else pid[0]
        for n in range(3):
            corners = started(n)
            vbuf = c.buffer(vertices(corners))
            accel, _ = build(c, vbuf, wire.desc_triangles(vbuf, len(corners), opaque=not query))
            if not instanced:
                look(c, f"from_{n}", pid, accel, [(0, k, t) for k, t in enumerate(corners)], DEEP, bare)
                continue
            for way, places in (("", [translate(0, 0, 1), translate(0, 16, 20, TURNED)]),
                                ("_back", [translate(0, 16, 9, TURNED), translate(0, 0, 11)])):
                buf = c.buffer(b"".join(instance_desc(m, options=INSTANCE_OPAQUE) for m in places))
                top, _ = build(c, buf, wire.desc_instances(buf, 2, [accel]))
                look(c, f"from_{n}{way}", pid, top, [t for i, m in enumerate(places) for t in placed(corners, i, m)], 24.0)
        return c
    make.__name__ = name
    return make


# A query over instances is refused on every chip, and one that reads barycentric coordinates on the M5 Pro (compute.py).
CASES = [
    scene("closest", "quads of two triangles with a common edge, in all nine ways to put two edges together, rays from both sides: number, "
          "facing, distance and barycentric coordinates of the closest hit"),
    scene("query", "the same with a query that commits every candidate of triangles that are not opaque", query=True),
    scene("query_bare", "the query without facing and barycentric coordinates and with a kernel for each side, which every chip takes", query=True, bare=True),
    scene("instances", "each structure moved and turned around, behind two instances, either of them in front", instanced=True),
]
