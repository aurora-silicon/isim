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


FEW = [objects(f"{name}_{size[0] * size[1]}", size, payload, counts, hint) for size, hint in (((1, 1, 1), False), ((1, 2, 1), True))
       for name, payload, counts in (("grid", None, False), ("payload", UINTS, False), ("counts", UINTS, True))]
CASES = [*FEW, objects("grid", (3, 1, 1), hint=False), objects("payload", (2, 2, 1), UINTS), objects("payload_bytes", (4, 1, 1), BYTES),
         objects("payload_vector", (3, 1, 1), VECTOR, hint=False), objects("payload_largest", (32, 1, 1), LARGEST),
         objects("counts", (3, 1, 1), counts=True), objects("counts_payload", (4, 1, 1), UINTS, counts=True),
         memory("one", [256]), memory("two", [256], second=True), memory("own", [64], second=True, own=True),
         memory("resized", [64, 4096]), memory("largest", [28672], size=(32, 1, 1))]
