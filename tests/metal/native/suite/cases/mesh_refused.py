"""Mesh pipelines Metal takes and no driver here draws exactly: each scene passes when it is REFUSED by name (refused.sh).

A kernel fills the checked buffer first, so the driver is there and only the mesh is refused. viewport_refused_range is the same draw
as mesh_refused_viewport_range by a vertex function."""
from cases.common import *  # noqa: F401,F403
from cases.mesh_shapes import FMT, FS_GREEN, mesh_pipe
from cases.visibility import _depth_att
from formats import DEPTH
import wire

MESH = """
struct V { float4 pos [[position]]; %(field)s };
%(primitive)s
using M = mesh<V, %(type)s, 3, %(count)s, topology::%(topology)s>;
[[mesh]] void @FN@(M m, uint t [[thread_index_in_threadgroup]]) {
    V v; v.pos = float4(t == 1 ? 3 : -1, t == 2 ? 3 : -1, 0.5, 1); %(vset)s m.set_vertex(t, v); m.set_index(t, t);
    if (t == 0) { %(pset)s m.set_primitive_count(1); } }
"""
OUTPUTS = "mesh outputs that are not imported: [[render_target_array_index]] or [[viewport_array_index]] here (mesh_tess.md): "
PRIMITIVE = "struct P { uint n [[%s]]; };"
SCENES = {
    "point": ("points without [[point_size]]", dict(topology="point"), "unsupported mesh topology point"),
    "layers": ("86 triangles that may each have a [[render_target_array_index]] of its own",
               dict(count="86", primitive=PRIMITIVE % "render_target_array_index", type="P", vset="P p; p.n = t; m.set_primitive(t, p);"),
               OUTPUTS + "layers that may differ between the primitives of a threadgroup take 3 x 86 vertices, and the hardware holds 256"),
    "layer_clip": ("eight clip distances and a [[viewport_array_index]]",
                   dict(field="float clip [[clip_distance]] [8];", vset="for (uint k = 0; k < 8; k++) v.clip[k] = 1;",
                        primitive=PRIMITIVE % "viewport_array_index", type="P", pset="P p; p.n = 0; m.set_primitive(0, p);"),
                   OUTPUTS + "no output word is left beside 8 clip distances"),
    "viewport_range": ("[[viewport_array_index]] 1, whose viewport's depth range ends at 1.5",
                       dict(primitive=PRIMITIVE % "viewport_array_index", type="P", pset="P p; p.n = 1; m.set_primitive(0, p);"),
                       "a draw with Viewport is not built", True),
}
KERNEL = "\nkernel void @FN@(device uint *out [[buffer(0)]], uint i [[thread_position_in_grid]]) { out[i] = i; }\n"


# A viewport past the first whose depth range no Vulkan viewport has.
RANGE = [wire.viewports([(0, 0, 64, 64, 0.0, 1.0), (0, 0, 64, 64, 0.0, 1.5)]), wire.scissors([(0, 0, 64, 64)] * 2)]


def kernel(c):
    """Fill the case's first buffer by a kernel (refused.sh wants one that ran)."""
    out, k = c.buffer(bytes(64)), c.function(KERNEL, "kernel")
    c.apple("compute", compute_function=k)
    return wire.cs_begin(), wire.cs_pipeline(c.compute_pipeline(k)), wire.cs_buffer(0, out), wire.dispatch_threads((16, 1, 1), (16, 1, 1)), wire.cs_end()


def scene(name):
    what, parts, line, *before = SCENES[name]

    def make():
        c = Case(f"mesh_refused_{name}", "modern", f"a mesh function with {what}: refused, never an answer")
        c.refused = line
        fill = kernel(c)
        ms = c.function(MESH % {**dict(field="", primitive="", type="void", count="1", topology="triangle", vset="", pset=""), **parts},
                        "mesh")
        c.commit(*fill)
        t = c.texture(FMT)
        depth = dict(depth=DEPTH["Depth32Float"]) if before else {}
        p = mesh_pipe(c, ms, c.function(FS_GREEN, "fragment"), [FMT], **depth)
        c.commit(target_pass(t, 64, 64, depth=_depth_att(c.texture("Depth32Float"), 1.0) if before else None), wire.pipeline(p),
                 RANGE if before else [], wire.draw_mesh_threadgroups((1, 1, 1), (1, 1, 1), (3, 1, 1)), wire.end())
        c.check("color", t, FMT, Image(64, 64, (0.0, 1.0, 0.0, 1.0)))
        return c
    make.__name__ = name
    return make


VERTEX_RANGE = """
struct V { float4 pos [[position]]; uint at [[viewport_array_index]]; };
vertex V @FN@(uint i [[vertex_id]]) { return { float4(i == 1 ? 3 : -1, i == 2 ? 3 : -1, 0.5, 1), 1 }; }
"""


def vertex_range():
    c = Case("viewport_refused_range", "modern", "a vertex function with [[viewport_array_index]] 1, whose viewport's depth range ends at 1.5: "
             "refused, never an answer")
    c.refused = "a draw with Viewport is not built"
    c.commit(*kernel(c))
    t, d = c.texture(FMT), c.texture("Depth32Float")
    p = c.pipeline(c.function(VERTEX_RANGE, "vertex"), c.function(FS_GREEN, "fragment"), [Color(FMT)], depth=DEPTH["Depth32Float"])
    c.commit(target_pass(t, 64, 64, depth=_depth_att(d, 1.0)), wire.pipeline(p), RANGE, wire.draw(wire.TRIANGLE, 0, 3), wire.end())
    c.check("color", t, FMT, Image(64, 64, (0.0, 1.0, 0.0, 1.0)))
    return c


CASES = [scene(name) for name in SCENES] + [vertex_range]
