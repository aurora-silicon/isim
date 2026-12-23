"""Object functions before meshes of a position and a record: the grid of mesh threadgroups each object threadgroup asks for,
written into the pixels, by object threadgroups of few threads, without a payload and with payloads of several alignments
and sizes, and with a mesh function that reads the grid, which the object then hands over before its payload.

Apple's object program hands the grid to the hardware from its lanes 0, 1 and 2, a count each (mesh_tess.md), so the rows
of a grid's y and z show what became of the counts of the lanes a smaller threadgroup does not have."""
from cases.common import *  # noqa: F401,F403
from cases.mesh_shapes import mesh_pipe
import wire

UINT = "RGBA8Uint"
GRIDS = [(2, 3, 4), (4, 2, 3)]
OBJECT = """
[[object]] void @FN@(mesh_grid_properties grid, uint t [[thread_index_in_threadgroup]], constant uint4 &counts [[buffer(0)]]) {
    if (t == 0) grid.set_threadgroups_per_grid(counts.xyz);
}
"""
OBJECT_PAYLOAD = """
[[object]] void @FN@(object_data Payload &p [[payload]], mesh_grid_properties grid, uint t [[thread_index_in_threadgroup]],
                     uint n [[threads_per_threadgroup]], uint g [[threadgroup_position_in_grid]],
                     constant uint4 *counts [[buffer(0)]]) {
    if (t == n - 1) { p.column = 4 * g; p.tag = 100 + counts[g].w; }
    if (t == 0) grid.set_threadgroups_per_grid(counts[g].xyz);
}
"""
# A cell of 8 x 4 pixels for each mesh threadgroup: columns are x, rows y + 4 z, and its colour holds x, y and z.
MESH = """
struct V { float4 pos [[position]]; };
struct P { uint4 cell [[flat]]; };
using M = mesh<V, P, 4, 2, topology::triangle>;
[[mesh]] void @FN@(M m, %(args)s uint t [[thread_index_in_threadgroup]], uint3 at [[threadgroup_position_in_grid]]) {
    if (t < 4) {
        float2 p = float2(8 * (at.x + %(column)s + (t & 1)), 4 * (at.y + 4 * at.z + (t >> 1)));
        V v; v.pos = float4(p.x / 32.0 - 1.0, 1.0 - p.y / 32.0, 0.0, 1.0); m.set_vertex(t, v);
    }
    if (t < 2) {
        P p; p.cell = uint4(at + 1%(add)s, %(tag)s); m.set_primitive(t, p);
        m.set_index(3 * t, t); m.set_index(3 * t + 1, t + 1); m.set_index(3 * t + 2, t + 2);
    }
    if (t == 0) m.set_primitive_count(2);
}
"""
FS = """
struct P { uint4 cell [[flat]]; };
struct F { P p; };
fragment uint4 @FN@(F in [[stage_in]]) { return in.p.cell; }
"""
# Payload structs and their bytes, by the alignment Apple's object table states.
UINTS = ("struct Payload { uint column; uint tag; };\n", 8)
BYTES = ("struct Payload { uchar pad; uchar column; uchar tag; };\n", 3)
VECTOR = ("struct Payload { float4 pad; uint column; uint tag; };\n", 32)
LARGEST = ("struct Payload { uint column; uint pad[4094]; uint tag; };\n", 16384)


def objects(name, size, payload=None, counts=False, hint=True):
    """Two object threadgroups of `size` threads: of one draw, which tell their meshes apart by the payload, or of two draws.
    counts: the mesh function reads [[threadgroups_per_grid]]. hint: the pipeline sets its largest object threadgroup."""
    struct, length = payload or ("", 0)

    def make():
        c = Case(f"mesh_object_{name}", "modern",
                 f"an object threadgroup of {size} threads with {f'a payload of {length} bytes' if payload else 'no payload'} launches "
                 "2 x 3 x 4 mesh threadgroups and another 4 x 2 x 3; each draws a cell at its position, in its position's colour"
                 + (" plus 16 times the grid's counts" if counts else ""))
        t = c.texture(UINT)
        args = ("const object_data Payload &pl [[payload]]," if payload else "constant uint2 &of_draw [[buffer(0)]],") + (
            " uint3 of [[threadgroups_per_grid]]," if counts else "")
        source = struct + MESH % dict(args=args, column="pl.column" if payload else "of_draw.x", tag="pl.tag" if payload else "of_draw.y",
                                      add=" + 16 * of" if counts else "")
        p = mesh_pipe(c, c.function(source, "mesh"), c.function(FS, "fragment"), [UINT],
                      object_=c.function(struct + (OBJECT_PAYLOAD if payload else OBJECT), "object"),
                      threads=(size[0] * size[1] * size[2] if hint else 0, 4), payload=length)
        ops = [target_pass(t, 64, 64, clear=(0, 0, 0, 0)), wire.pipeline(p)]
        if payload:
            ops += [wire.mesh_bytes(wire.OBJECT_STAGE, 0, b"".join(u32(*g, k) for k, g in enumerate(GRIDS))),
                    wire.draw_mesh_threadgroups((2, 1, 1), size, (4, 1, 1))]
        else:
            for k, g in enumerate(GRIDS):
                ops += [wire.mesh_bytes(wire.OBJECT_STAGE, 0, u32(*g, 0)), wire.mesh_bytes(wire.MESH_STAGE, 0, u32(4 * k, 100 + k)),
                        wire.draw_mesh_threadgroups((1, 1, 1), size, (4, 1, 1))]
        c.commit(ops, wire.end())
        img = Image(64, 64, (0, 0, 0, 0))
        for k, n in enumerate(GRIDS):
            for z in range(n[2]):
                for y in range(n[1]):
                    for x in range(n[0]):
                        x0, y0 = 8 * (x + 4 * k), 4 * (y + 4 * z)
                        ref.fill_rect(img, x0, y0, x0 + 8, y0 + 4,
                                      tuple(p + 1 + 16 * m * counts for p, m in zip((x, y, z), n)) + (100 + k,))
        c.check("color", t, UINT, img)
        return c
    make.__name__ = name
    return make


# Threads leave numbers for one another in threadgroup memory: `a` and `b` that the encoder sizes, and `own` of the function.
# After the barrier thread 0 adds them up. A sum is wrong if two of them share a byte, or one has less than it was given.
OBJECT_MEMORY = """
[[object]] void @FN@(object_data Payload &p [[payload]], mesh_grid_properties grid, uint t [[thread_index_in_threadgroup]],
                     uint n [[threads_per_threadgroup]], uint g [[threadgroup_position_in_grid]],
                     constant uint4 *counts [[buffer(0)]], constant uint2 &room [[buffer(1)]]%(args)s) {
    %(own)s
    for (uint i = t; i < room.x; i += n) a[i] = 3 * i + 1;
    %(write)s
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (t == 0) {
        uint wrong = 0;
        for (uint i = 0; i < room.x; i++) wrong += a[i] != 3 * i + 1;
        %(read)s
        p.column = 4 * g; p.tag = 100 + counts[g].w + min(wrong, 100u);
        grid.set_threadgroups_per_grid(counts[g].xyz);
    }
}
"""


def memory(name, lengths, second=False, own=False, size=(4, 1, 1)):
    """An object function with threadgroup memory of the encoder's: for each of `lengths` a draw of the same pipeline, `a` of
    so many bytes and, with `second`, `b` at index 2 of twice as many. own: the function has a variable of its own too."""
    def make():
        c = Case(f"mesh_object_memory_{name}", "modern", f"an object function with threadgroup memory that the encoder sizes: {lengths} bytes"
                 + (", a second argument of twice as many" if second else "") + (", a variable of its own" if own else "")
                 + "; each thread leaves numbers there and thread 0 counts the wrong ones into the colour")
        t = c.texture(UINT)
        struct, length = UINTS
        source = struct + MESH % dict(args="const object_data Payload &pl [[payload]],", column="pl.column", tag="pl.tag", add="")
        parts = dict(args=", threadgroup uint *a [[threadgroup(0)]]" + (", threadgroup uint4 *b [[threadgroup(2)]]" if second else ""),
                     own="threadgroup uint own[64];" if own else "",
                     write=("for (uint i = t; i < room.y; i += n) b[i] = uint4(5 * i, 7, i, t);\n" if second else "")
                     + ("    for (uint i = t; i < 64; i += n) own[i] = 11 * i;" if own else ""),
                     read=("for (uint i = 0; i < room.y; i++) wrong += any(b[i] != uint4(5 * i, 7, i, i % n));\n" if second else "")
                     + ("        for (uint i = 0; i < 64; i++) wrong += own[i] != 11 * i;" if own else ""))
        p = mesh_pipe(c, c.function(source, "mesh"), c.function(FS, "fragment"), [UINT],
                      object_=c.function(struct + OBJECT_MEMORY % parts, "object"), threads=(size[0] * size[1] * size[2], 4), payload=length)
        ops = [target_pass(t, 64, 64, clear=(0, 0, 0, 0)), wire.pipeline(p)]
        for k, n in enumerate(lengths):
            # one object threadgroup a draw: the second's cells go below the first's, by its number of draws before
            ops += [wire.mesh_bytes(wire.OBJECT_STAGE, 0, u32(*GRIDS[k], k)), wire.mesh_bytes(wire.OBJECT_STAGE, 1, u32(n // 4, 2 * n // 16)),
                    wire.threadgroup_memory(wire.OBJECT_STAGE, 0, n)]
            if second:
                ops.append(wire.threadgroup_memory(wire.OBJECT_STAGE, 2, 2 * n))
            ops += [wire.scissor(32 * k, 0, 32, 64), wire.viewport(32 * k, 0, 64, 64), wire.draw_mesh_threadgroups((1, 1, 1), size, (4, 1, 1))]
        c.commit(ops, wire.end())
        img = Image(64, 64, (0, 0, 0, 0))
        for k in range(len(lengths)):
            n = GRIDS[k]
            for z in range(n[2]):
                for y in range(n[1]):
                    for x in range(n[0]):
                        x0, y0 = 8 * (x + 4 * k), 4 * (y + 4 * z)
                        ref.fill_rect(img, x0, y0, x0 + 8, y0 + 4, (x + 1, y + 1, z + 1, 100 + k))
        c.check("color", t, UINT, img)
        return c
    make.__name__ = name
    return make


# A compute encoder writes the object grid of each draw and the grids those threadgroups ask for.
WRITER = """
kernel void @FN@(device uint *grids [[buffer(0)]], device uint4 *counts [[buffer(1)]], constant uint4 *of [[buffer(2)]],
                 uint k [[thread_position_in_grid]]) {
    for (uint i = 0; i < 3; i++) grids[4 * k + 1 + i] = of[2 * k][i];
    counts[k] = of[2 * k + 1];
}
"""


def indirect():
    c = Case("mesh_object_indirect", "modern", "drawMeshThreadgroupsWithIndirectBuffer with an object function: a compute encoder of the "
             "same command buffer writes the object grids (2, 1, 1), (0, 1, 1) and (1, 1, 1) at offsets 4, 20 and 36, and what the "
             "object threadgroups ask for")
    t = c.texture(UINT)
    struct, length = UINTS
    source = struct + MESH % dict(args="const object_data Payload &pl [[payload]],", column="pl.column", tag="pl.tag", add="")
    p = mesh_pipe(c, c.function(source, "mesh"), c.function(FS, "fragment"), [UINT],
                  object_=c.function(struct + OBJECT_PAYLOAD, "object"), threads=(4, 4), payload=length)
    # The second draw runs no object threadgroup, the third one goes over a part of the first, with grid 2 of the buffer.
    grids, asks = [(2, 1, 1), (0, 1, 1), (1, 1, 1)], [(*GRIDS[0], 0), (*GRIDS[1], 1), (1, 2, 2, 20)]
    writer = c.compute_pipeline(c.function(WRITER, "kernel"))
    where, counts = c.buffer(b"\xff" * 64), c.buffer(b"\xff" * 48)
    draws = [[wire.mesh_buffer(wire.OBJECT_STAGE, 0, counts, 32 if k == 2 else 0), wire.draw_mesh_indirect(where, 4 + 16 * k, (4, 1, 1), (4, 1, 1))]
             for k in range(3)]
    c.commit(wire.cs_begin(), wire.cs_pipeline(writer), wire.cs_buffer(0, where), wire.cs_buffer(1, counts),
             wire.cs_bytes(2, b"".join(u32(*g, 0, *a) for g, a in zip(grids, asks))), wire.dispatch_threads((3, 1, 1), (3, 1, 1)),
             wire.cs_end(), target_pass(t, 64, 64, clear=(0, 0, 0, 0)), wire.pipeline(p), draws, wire.end())
    img = Image(64, 64, (0, 0, 0, 0))
    for column, n, tag in ((0, GRIDS[0], 100), (4, GRIDS[1], 101), (0, (1, 2, 2), 120)):
        for z in range(n[2]):
            for y in range(n[1]):
                for x in range(n[0]):
                    x0, y0 = 8 * (x + column), 4 * (y + 4 * z)
                    ref.fill_rect(img, x0, y0, x0 + 8, y0 + 4, (x + 1, y + 1, z + 1, tag))
    c.check("color", t, UINT, img)
    return c


# Only a grid of two object threadgroups asks for mesh threadgroups, so a larger one draws nothing whether it has room or not.
OBJECT_ROOM = """
[[object]] void @FN@(object_data Payload &p [[payload]], mesh_grid_properties grid, uint g [[threadgroup_position_in_grid]],
                     uint of [[threadgroups_per_grid]], constant uint4 *counts [[buffer(0)]]) {
    uint k = of == 2 ? g : 2;
    p.column = 4 * g; p.tag = 100 + counts[k].w;
    grid.set_threadgroups_per_grid(counts[k].xyz);
}
"""


def no_room():
    c = Case("mesh_object_no_room", "modern", "indirect object grids with the largest payload, 16 KiB for each object threadgroup: one of "
             "8,192, then six of 65,535 (1 GiB of payloads), a command buffer each. They ask for no mesh threadgroup. The command "
             "buffer behind them must still draw two object threadgroups")
    t = c.texture(UINT)
    struct, length = LARGEST
    source = struct + MESH % dict(args="const object_data Payload &pl [[payload]],", column="pl.column", tag="pl.tag", add="")
    p = mesh_pipe(c, c.function(source, "mesh"), c.function(FS, "fragment"), [UINT],
                  object_=c.function(struct + OBJECT_ROOM, "object"), threads=(1, 4), payload=length)
    grids = [8192, *[65535] * 6, 2]
    where = c.buffer(b"".join(u32(n, 1, 1, 0) for n in grids))
    asks = b"".join(u32(*g, k) for k, g in enumerate([*GRIDS, (0, 0, 0)]))
    for k in range(len(grids)):
        c.commit(target_pass(t, 64, 64, clear=(0, 0, 0, 0), load=wire.LOAD if k else wire.CLEAR), wire.pipeline(p),
                 wire.mesh_bytes(wire.OBJECT_STAGE, 0, asks), wire.draw_mesh_indirect(where, 16 * k, (1, 1, 1), (4, 1, 1)), wire.end())
    img = Image(64, 64, (0, 0, 0, 0))
    for k, n in enumerate(GRIDS):
        for z in range(n[2]):
            for y in range(n[1]):
                for x in range(n[0]):
                    x0, y0 = 8 * (x + 4 * k), 4 * (y + 4 * z)
                    ref.fill_rect(img, x0, y0, x0 + 8, y0 + 4, (x + 1, y + 1, z + 1, 100 + k))
    c.check("color", t, UINT, img)
    return c


# Every thread of an object threadgroup checks what Metal says about its place, and the last one says how many were wrong.
PLACES = """
[[object]] void @FN@(object_data Payload &p [[payload]], mesh_grid_properties grid, uint t [[thread_index_in_threadgroup]],
                     uint3 g [[threadgroup_position_in_grid]], uint3 of [[threadgroups_per_grid]], ushort3 l [[thread_position_in_threadgroup]],
                     uint3 at [[thread_position_in_grid]], uint3 all_ [[threads_per_grid]], uint3 size [[threads_per_threadgroup]],
                     constant uint4 *counts [[buffer(0)]]) {
    threadgroup atomic_uint wrong;
    uint k = g.x + of.x * (g.y + of.y * g.z);
    if (t == 0) atomic_store_explicit(&wrong, 0, memory_order_relaxed);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    bool good = all(of == uint3(1, 2, 1)) && all(size == uint3(3, 2, 1)) && all(all_ == of * size) && all(at == g * size + uint3(l))
        && t == l.x + size.x * l.y && l.z == 0;
    if (!good) atomic_fetch_add_explicit(&wrong, 1, memory_order_relaxed);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (t == 5) { p.column = 4 * k; p.tag = 100 + counts[k].w + atomic_load_explicit(&wrong, memory_order_relaxed); }
    if (t == 0) grid.set_threadgroups_per_grid(counts[k].xyz);
}
"""


def places():
    c = Case("mesh_object_places", "modern", "object threadgroups of 3 x 2 threads in a grid of 1 x 2 check their thread and threadgroup "
             "positions, sizes and counts")
    t = c.texture(UINT)
    struct, length = UINTS
    source = struct + MESH % dict(args="const object_data Payload &pl [[payload]],", column="pl.column", tag="pl.tag", add="")
    p = mesh_pipe(c, c.function(source, "mesh"), c.function(FS, "fragment"), [UINT],
                  object_=c.function(struct + PLACES, "object"), threads=(6, 4), payload=length)
    c.commit(target_pass(t, 64, 64, clear=(0, 0, 0, 0)), wire.pipeline(p),
             wire.mesh_bytes(wire.OBJECT_STAGE, 0, b"".join(u32(*g, k) for k, g in enumerate(GRIDS))),
             wire.draw_mesh_threadgroups((1, 2, 1), (3, 2, 1), (4, 1, 1)), wire.end())
    img = Image(64, 64, (0, 0, 0, 0))
    for k, n in enumerate(GRIDS):
        for z in range(n[2]):
            for y in range(n[1]):
                for x in range(n[0]):
                    x0, y0 = 8 * (x + 4 * k), 4 * (y + 4 * z)
                    ref.fill_rect(img, x0, y0, x0 + 8, y0 + 4, (x + 1, y + 1, z + 1, 100 + k))
    c.check("color", t, UINT, img)
    return c


# A pixel of a target 256 wide for each mesh threadgroup, from pixel `first` of its object threadgroup on, whose number it holds.
OBJECT_MANY = """
struct Payload { uint first; uint number; };
[[object]] void @FN@(object_data Payload &p [[payload]], mesh_grid_properties grid, uint3 g [[threadgroup_position_in_grid]]) {
    uint k = g.x + %(x)d * (g.y + %(y)d * g.z);
    p.first = %(first)s; p.number = k;
    grid.set_threadgroups_per_grid(%(asks)s);
}
"""
MESH_MANY = """
struct Payload { uint first; uint number; };
struct V { float4 pos [[position]]; };
struct P { uint4 cell [[flat]]; };
using M = mesh<V, P, 4, 2, topology::triangle>;
[[mesh]] void @FN@(M m, const object_data Payload &p [[payload]], uint t [[thread_index_in_threadgroup]],
                   uint3 at [[threadgroup_position_in_grid]], uint3 of [[threadgroups_per_grid]]) {
    uint k = p.first + at.x + of.x * (at.y + of.y * at.z);
    if (t < 4) {
        float2 q = float2(k %% 256 + (t & 1), k / 256 + (t >> 1)) / float2(256.0, %(h)d.0);
        V v; v.pos = float4(2.0 * q.x - 1.0, 1.0 - 2.0 * q.y, 0.0, 1.0); m.set_vertex(t, v);
    }
    if (t < 2) {
        P c; c.cell = uint4(at.x + 1, at.y + 1, p.number & 255, 1 + (p.number >> 8 & 127)); m.set_primitive(t, c);
        m.set_index(3 * t, t); m.set_index(3 * t + 1, t + 1); m.set_index(3 * t + 2, t + 2);
    }
    if (t == 0) m.set_primitive_count(2);
}
"""


def many(name, about, h, grid, first, asks, want):
    """`want`: for each object threadgroup the first of its pixels and the grid it asks for, as `first` and `asks` say in Metal."""
    def make():
        c = Case(f"mesh_object_{name}", "modern", about)
        t = c.texture(UINT, 256, h)
        p = mesh_pipe(c, c.function(MESH_MANY % dict(h=h), "mesh"), c.function(FS, "fragment"), [UINT],
                      object_=c.function(OBJECT_MANY % dict(first=first, asks=asks, x=grid[0], y=grid[1]), "object"), threads=(1, 4), payload=8)
        c.commit(target_pass(t, 256, h, clear=(0, 0, 0, 0)), wire.pipeline(p),
                 wire.draw_mesh_threadgroups(grid, (1, 1, 1), (4, 1, 1)), wire.end())
        img = Image(256, h, (0, 0, 0, 0))
        for number, (start, n) in enumerate(want):
            for k in range(n[0] * n[1] * n[2]):
                img.px[start + k] = (k % n[0] + 1 & 255, k // n[0] % n[1] + 1 & 255, number & 255, 1 + (number >> 8 & 127))
        c.check("color", t, UINT, img)
        return c
    make.__name__ = name
    return make


MANY = [many("many", "66,000 object threadgroups in a grid of 66 x 100 x 10 that ask for 0, 1 or 2 mesh threadgroups: a pixel for each, "
             "which holds its object threadgroup's number", 516, (66, 100, 10), "2 * k", "uint3(k % 3, 1, 1)",
             [(2 * k, (k % 3, 1, 1)) for k in range(66000)]),
        many("wide", "three object threadgroups that ask for 200 x 200, no and 3 x 2 x 2 mesh threadgroups: a pixel for each", 160, (3, 1, 1),
             "k == 0 ? 0 : 40000", "k == 0 ? uint3(200, 200, 1) : k == 1 ? uint3(0) : uint3(3, 2, 2)",
             [(0, (200, 200, 1)), (40000, (0, 0, 0)), (40000, (3, 2, 2))])]

FEW = [objects(f"{name}_{size[0] * size[1]}", size, payload, counts, hint) for size, hint in (((1, 1, 1), False), ((1, 2, 1), True))
       for name, payload, counts in (("grid", None, False), ("payload", UINTS, False), ("counts", UINTS, True))]
CASES = [*FEW, objects("grid", (3, 1, 1), hint=False), objects("payload", (2, 2, 1), UINTS), objects("payload_bytes", (4, 1, 1), BYTES),
         objects("payload_vector", (3, 1, 1), VECTOR, hint=False), objects("payload_largest", (32, 1, 1), LARGEST),
         objects("counts", (3, 1, 1), counts=True), objects("counts_payload", (4, 1, 1), UINTS, counts=True),
         memory("one", [256]), memory("two", [256], second=True), memory("own", [64], second=True, own=True),
         memory("resized", [64, 4096]), memory("largest", [28672], size=(32, 1, 1)),
         indirect, places, *MANY, no_room]
