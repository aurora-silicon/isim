"""Bounding-box functions of an intersection function table behind instances.

Metal calls the function at the instance's intersectionFunctionTableOffset plus the geometry's. The functions
here return a distance that says which function ran and what it was given, so a hit names the slot,
primitive, geometry and instance on its own; the kernel stores what the intersector says of the same hit beside it.

Rays leave (x, y, 0) along +z, x and y in 0..7, with a minimum distance of 0.5. Boxes reach 0.25 past the grid
points they cover. No ray comes near an edge, where no rule says what is a hit (test_rt_box_instances.py checks it).
Part of the extended set (build.py --set extended).
"""
from struct import pack

from cases.common import Case
from cases.modern_rt import AS_BYTES, HEAD, N, SCRATCH_BYTES, build
from cases.modern_geometry import IDENTITY, instance_desc, packed_float3s, translate
import wire

NONE = 0xFFFFFFFF
KERNEL = HEAD + """
kernel void @FN@(instance_acceleration_structure scene [[buffer(0)]], intersection_function_table<instancing> table [[buffer(1)]],
                 device uint4 *out [[buffer(2)]], const device uint *masks [[buffer(3)]], uint2 t [[thread_position_in_grid]]) {
    intersector<instancing> trace;
    ray r(float3(float(t.x), float(t.y), 0.0f), float3(0.0f, 0.0f, 1.0f), 0.5f, 65536.0f);
    auto h = trace.intersect(r, scene, masks[t.y], table);
    out[t.y * 8 + t.x] = h.type == intersection_type::none ? uint4(~0u) :
        uint4(uint(h.type) | h.primitive_id << 8 | h.geometry_id << 16 | h.instance_id << 24,
              h.user_instance_id, as_type<uint>(h.distance), 0u);
}
"""
HIT = HEAD + """
struct Hit { bool accept [[accept_intersection]]; float distance [[distance]]; };
"""
RAY = "float3 o [[origin]], float3 d [[direction]], float tmin [[min_distance]], float tmax [[max_distance]], "
# Slot k answers 4096 k + 256 instance + 64 geometry + primitive + 4.
PLAIN = HIT + """
[[intersection(bounding_box, instancing)]] Hit @FN@(""" + RAY + """uint p [[primitive_id]], uint g [[geometry_id]],
                                                    uint i [[instance_id]]) {
    Hit h; h.distance = %d.0f + float(256 * i + 64 * g + p); h.accept = h.distance >= tmin && h.distance <= tmax; return h;
}
"""


def plain(slot):
    return PLAIN % (4096 * slot + 4)


def answer(slot, b):
    return True, 4096.0 * slot + 4 + 256 * b["instance"] + 64 * b["geometry"] + b["primitive"]


# As PLAIN, but it takes only the instance whose user ID its table buffer names, and it asks for less.
USERS = HIT + """
[[intersection(bounding_box, instancing)]] Hit @FN@(uint u [[user_instance_id]], uint i [[instance_id]], uint p [[primitive_id]],
                                                    const device float *ids [[buffer(2)]]) {
    Hit h; h.accept = u == as_type<uint>(ids[i]); h.distance = 4.0f + float(256 * i + p); return h;
}
"""
# Discs, tested in the instance's own space.
DISC = HIT + """
[[intersection(bounding_box, instancing)]] Hit @FN@(""" + RAY + """uint p [[primitive_id]],
                                                    const device float4 *discs [[buffer(0)]]) {
    float t = (discs[p].z - o.z) / d.z;
    float2 q = o.xy + t * d.xy - discs[p].xy;
    Hit h; h.accept = dot(q, q) < discs[p].w && t >= tmin && t <= tmax; h.distance = t; return h;
}
"""


# Two functions that share a buffer of structs, as an app's table of shapes. The second reads one of its own too.
ROWS = HIT + """
struct Key { packed_float2 unused; float t; };
struct Row { Key keys[2]; uint2 tag; };
"""
KEY = [ROWS + """
[[intersection(bounding_box, instancing)]] Hit @FN@(uint p [[primitive_id]], const device Row *rows [[buffer(5)]]) {
    Hit h; h.distance = rows[p].keys[0].t; h.accept = rows[p].tag.y == p; return h;
}
""", ROWS + """
[[intersection(bounding_box, instancing)]] Hit @FN@(constant ushort *add [[buffer(3)]], uint i [[instance_id]],
                                                    const device Row *rows [[buffer(5)]], uint p [[primitive_id]]) {
    Hit h; h.distance = rows[p].keys[1].t + float(add[i]); h.accept = rows[p].tag.x == 7; return h;
}
"""]
TAGS = [(7, 0), (7, 9), (6, 2)]


def cover(x0, y0, x1, y1, z=1.0):
    """The box over grid points x0..x1, y0..y1, from z to z + 1."""
    return (x0 - 0.25, y0 - 0.25, z, x1 + 0.25, y1 + 0.25, z + 1)


class Structure:
    """A bottom-level structure: boxes as [(table offset, [box])], or one triangle over the grid at z."""

    def __init__(self, geometries=(), triangle=None, opaque=True):
        self.geometries, self.triangle, self.opaque = list(geometries), triangle, opaque

    def describe(self, c, usage=0):
        if self.triangle is not None:
            z = self.triangle
            corners = c.buffer(packed_float3s([(-1, -1, z), (20, -1, z), (-1, 20, z)]))
            return [corners], wire.desc_triangles(corners, 1, opaque=self.opaque)
        buffers = [c.buffer(b"".join(pack("<6f", *b) for b in rows)) for _, rows in self.geometries]
        return buffers, wire.desc_boxes([wire.box_geometry(b, len(rows), ift_offset=offset)
                                         for b, (offset, rows) in zip(buffers, self.geometries)], usage=usage)

    def build(self, c):
        accel, scratch = c.accel(AS_BYTES), c.buffer(length=SCRATCH_BYTES)
        c.commit(wire.as_begin(), wire.as_build(accel, scratch, 0, self.describe(c)[1]), wire.as_end())
        return accel


class Instance:
    def __init__(self, structure, move=(0, 0, 0), offset=0, mask=0xFF, user=0, basis=IDENTITY[:3], options=0):
        self.structure, self.move, self.offset, self.mask = structure, move, offset, mask
        self.user, self.basis, self.options = user, basis, options


def model(structures, instances, functions, masks=(0xFF,) * N, index=lambda i, g, geometry: i + g):
    """The words the kernel stores. `functions` answer (accept, distance) of a candidate; translations only.
    `index` is the table lookup: a test puts wrong ones in its place."""
    out = b""
    for y in range(N):
        for x in range(N):
            best = None
            for n, inst in enumerate(instances):
                s, (dx, dy, dz) = structures[inst.structure], inst.move
                if not inst.mask & masks[y]:
                    continue
                hits = []
                if s.triangle is not None:
                    if x - dx > -1 and y - dy > -1 and x - dx + y - dy < 19:
                        hits.append((s.triangle + dz, 1, 0, 0))
                for g, (offset, rows) in enumerate(s.geometries):
                    for p, b in enumerate(rows):
                        if not (b[0] < x - dx < b[3] and b[1] < y - dy < b[4]):
                            continue
                        slot = index(inst.offset, offset, g)
                        accept, t = functions[slot](slot, dict(instance=n, geometry=g, primitive=p, user=inst.user)) \
                            if slot < len(functions) else (False, 0.0)
                        if accept:
                            hits.append((t, 2, p, g))
                for t, kind, p, g in hits:
                    if best is None or t < best[0]:
                        best = t, kind | p << 8 | g << 16 | n << 24, inst.user
            out += pack("<4I", *(NONE,) * 4) if best is None else pack("<2IfI", best[1], best[2], best[0], 0)
    return out


def scene(name, about, structures, instances, sources, functions, masks=(0xFF,) * N, buffers=(), want=None, prepare=None,
          refused=None):
    """A case over `structures`, `instances` (static, with user IDs) and the functions `sources` in table order."""
    def make():
        c = Case(f"rt_box_{name}", "modern", about)
        c.refused = refused
        kernel = c.function(KERNEL, "kernel")
        linked = [c.function(source, "intersection", wire_ok=True) for source in sources]
        pid = c.compute_pipeline_linked(kernel, linked)
        accels = prepare(c) if prepare else [s.build(c) for s in structures]
        records = c.buffer(b"".join(
            instance_desc(translate(*i.move, basis=i.basis), i.options, i.mask, i.offset, i.structure) + pack("<I", i.user)
            for i in instances))
        tlas, _ = build(c, records, wire.desc_instances(records, len(instances), accels, user_id=True))
        bound = [(slot, c.buffer(data), 0) for slot, data in buffers]
        table = c.intersection_table(pid, linked, bound)
        rows, out = c.buffer(pack(f"<{N}I", *masks)), c.buffer(b"\xa5" * (16 * N * N))
        c.commit(wire.cs_begin(), wire.cs_pipeline(pid), wire.cs_as(tlas, 0), wire.cs_ift(table, 1), wire.cs_buffer(2, out),
                 wire.cs_buffer(3, rows), *(wire.cs_use(b) for _, b, _ in bound),
                 wire.dispatch_threads((N, N, 1), (N, N, 1)), wire.cs_end())
        c.check_buffer("hits", out, 0, want() if want else model(structures, instances, functions, masks),
                       wire.spec(wire.UNSIGNED, 4, 4, 4))
        return c
    make.__name__ = name
    make.scene = (structures, instances, functions, masks)
    return make


# Two geometries of two boxes over columns 0-1: rows 0, 2 and rows 4, 6. The other rows miss.
PAIR = [[cover(0, 0, 1, 0), cover(0, 2, 1, 2)], [cover(0, 4, 1, 4), cover(0, 6, 1, 6)]]


def pair(a, b):
    return Structure([(a, PAIR[0]), (b, PAIR[1])])


def users():
    ids = [0xA1234567, 0xFE765432, 1, 0x80000000]
    return ids, [Instance(0, (2 * i, 0, 0), user=u, mask=m) for i, (u, m) in enumerate(zip(ids, (1, 2, 3, 0x80)))]


IDS, MASKED = users()


def moved():
    """The refit case: build with every box one row up, then move them where PAIR has them."""
    up = Structure([(offset, [(b[0], b[1] + 1, b[2], b[3], b[4] + 1, b[5]) for b in rows])
                    for offset, rows in pair(2, 1).geometries])

    def prepare(c):
        accel, scratch = c.accel(AS_BYTES), c.buffer(length=SCRATCH_BYTES)
        buffers, desc = up.describe(c, usage=1)
        c.commit(wire.as_begin(), wire.as_build(accel, scratch, 0, desc), wire.as_end())
        for buf, rows in zip(buffers, PAIR):
            c.write(buf, 0, b"".join(pack("<6f", *b) for b in rows))
        c.commit(wire.as_begin(), wire.as_refit(accel, 0, scratch, 0, desc), wire.as_end())
        return [accel]
    return prepare


# (x, y, plane z, radius^2) in the instance's space.
DISCS = [(1.0, -0.5, 1.0, 1.5), (0.0, 0.0, 2.0, 100.0)]


def turned_want():
    """A quarter turn with a stretch: world = (3.5 - 2 y', 3.5 + x', 2 z'), so x' = y - 3.5 and y' = (3.5 - x) / 2."""
    out = b""
    for y in range(N):
        for x in range(N):
            u, v = y - 3.5 - DISCS[0][0], (3.5 - x) / 2 - DISCS[0][1]
            # Box 1 lies behind box 0 and takes every ray that box 0's disc lets by.
            p = 0 if u * u + v * v < DISCS[0][3] else 1
            out += pack("<2IfI", 2 | p << 8, 7, 2.0 * DISCS[p][2], 0)
    return out


CASES = [
    scene("one_instance", "one function, one box of five in one instance that moves nothing",
          [Structure([(0, [cover(0, y, 7, y) for y in (0, 2, 3, 5, 7)])])], [Instance(0)], [plain(0)], [answer]),
    scene("instance_offsets", "four instances of one structure at table offsets 2, 0, 3, 1 of four functions",
          [Structure([(0, PAIR[0])])], [Instance(0, (2 * i, i, 0), offset=k) for i, k in enumerate((2, 0, 3, 1))],
          [plain(k) for k in range(4)], [answer] * 4),
    scene("geometry_offsets", "two geometries at offsets [0, 1], [1, 0], [0, 2] and [1, 1], instances at 0 to 2",
          [pair(0, 1), pair(1, 0), pair(0, 2), pair(1, 1)],
          [Instance(s, (2 * s, s & 1, 0), offset=k) for s, k in enumerate((2, 0, 1, 1))],
          [plain(k) for k in range(4)], [answer] * 4),
    scene("nearest", "two instances over the same rays: the nearer hit wins, whatever the order of the instances",
          [Structure([(0, [cover(2, 2, 5, 5)])]), Structure([(1, [cover(0, 0, 3, 7), cover(4, 0, 7, 3)])])],
          [Instance(1, offset=1), Instance(0, offset=1), Instance(1, (0, 1, 0), offset=0)],
          [plain(k) for k in range(3)], [answer] * 3),
    scene("masks_users", "instance masks 1, 2, 3 and 0x80 under row masks, and the 32-bit user ID in the function and the result",
          [Structure([(0, [cover(0, y, 1, y) for y in range(N)])])], MASKED, [USERS],
          [lambda slot, b: (True, 4.0 + 256 * b["instance"] + b["primitive"])],
          masks=(1, 2, 3, 0x80, 0xFF, 0x7C, 0x81, 0), buffers=[(2, pack("<4I", *IDS))]),
    scene("many", "100 boxes behind two instances at offsets 0 and 1: more than one leaf",
          [Structure([(0, [cover(x, y, x, y) for y in range(10) for x in range(10)])])],
          [Instance(0, (0, -4, 0)), Instance(0, (0, 4, 0), offset=1)], [plain(0), plain(1)], [answer] * 2),
    scene("transform", "a quarter turn with a stretch: the function gets the ray in the instance's space",
          [Structure([(0, [(-4.5, -2.5, 0.75, 4.5, 2.5, 1.25), (-4.5, -2.5, 1.75, 4.5, 2.5, 2.25)])])],
          [Instance(0, (3.5, 3.5, 0), user=7, basis=((0, 1, 0), (-2, 0, 0), (0, 0, 2)))], [DISC], [None],
          buffers=[(0, b"".join(pack("<4f", *d) for d in DISCS))], want=turned_want),
    scene("triangles", "opaque triangles and boxes in one instance structure: triangles in front, behind and masked out",
          [Structure([(1, [cover(0, 0, 7, 3)])]), Structure(triangle=2.0), Structure(triangle=30000.0)],
          [Instance(0, offset=0), Instance(1, (4.5, -1, 0), mask=2), Instance(2, mask=1)],
          [plain(k) for k in range(2)], [answer] * 2, masks=(3, 1, 2, 3, 3, 1, 2, 0)),
    scene("opacity", "options that leave every reachable triangle opaque: Opaque over non-opaque triangles, NonOpaque over "
          "boxes, and NonOpaque over triangles that no mask lets a ray see",
          [Structure([(1, [cover(0, 0, 7, 3)])]), Structure(triangle=2.0, opaque=False), Structure(triangle=1.5)],
          [Instance(0, options=8), Instance(1, (4.5, -1, 0), options=4), Instance(2, options=8, mask=0)],
          [plain(k) for k in range(2)], [answer] * 2),
    scene("structs", "two functions that share a table buffer of structs; one has another of its own",
          [Structure([(0, [cover(0, y, 2, y) for y in (0, 3, 6)])])], [Instance(0), Instance(0, (3, 1, 0), offset=1)], KEY,
          [lambda slot, b: (TAGS[b["primitive"]][1] == b["primitive"], 10.5 + b["primitive"]),
           lambda slot, b: (TAGS[b["primitive"]][0] == 7, 500.25 + b["primitive"] + 100 * b["instance"])],
          buffers=[(3, pack("<2H", 0, 100)),
                   (5, b"".join(pack("<6f2I", -1, -2, 10.5 + p, -3, -4, 500.25 + p, *t) for p, t in enumerate(TAGS)))]),
    scene("refit", "a refit of two geometries at offsets [2, 1] keeps them, and the boxes move",
          [pair(2, 1)], [Instance(0), Instance(0, (4, 1, 0), offset=1)], [plain(k) for k in range(4)], [answer] * 4,
          prepare=moved()),
]
