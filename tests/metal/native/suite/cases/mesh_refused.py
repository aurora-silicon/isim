"""Mesh pipelines Metal takes and no driver here draws exactly: each scene passes when it is REFUSED by name (refused.sh).

A kernel fills the checked buffer first, so the driver is there and only the mesh is refused."""
from cases.common import *  # noqa: F401,F403
from cases.mesh_shapes import FMT, FS_GREEN, mesh_pipe
import wire

MESH = """
struct V { float4 pos [[position]]; %(field)s };
%(primitive)s
using M = mesh<V, %(type)s, 3, %(count)s, topology::%(topology)s>;
[[mesh]] void @FN@(M m, uint t [[thread_index_in_threadgroup]]) {
    V v; v.pos = float4(t == 1 ? 3 : -1, t == 2 ? 3 : -1, 0.5, 1); %(vset)s m.set_vertex(t, v); m.set_index(t, t);
    if (t == 0) { %(pset)s m.set_primitive_count(1); } }
"""
OUTPUTS = "mesh outputs that are not imported: "
PRIMITIVE = "struct P { uint n [[%s]]; };"
SCENES = {
    "primitives": ("257 primitives", dict(count="257"), "unsupported mesh limits: 257 max primitives (1 to 256)"),
    "point": ("points without [[point_size]]", dict(topology="point"), "unsupported mesh topology point"),
    "point_size": ("[[point_size]]", dict(topology="point", field="float size [[point_size]];", vset="v.size = 5;"),
                   OUTPUTS + "[[point_size]]"),
    "clip_distance": ("[[clip_distance]]", dict(field="float clip [[clip_distance]][1];", vset="v.clip[0] = 1;"),
                      OUTPUTS + "[[clip_distance]]"),
    "viewport": ("[[viewport_array_index]]", dict(primitive=PRIMITIVE % "viewport_array_index", type="P",
                                                  pset="P p; p.n = 0; m.set_primitive(0, p);"), OUTPUTS + "[[viewport_array_index]]"),
    "layer": ("[[render_target_array_index]]", dict(primitive=PRIMITIVE % "render_target_array_index", type="P",
                                                    pset="P p; p.n = 0; m.set_primitive(0, p);"),
              OUTPUTS + "[[render_target_array_index]]"),
}
KERNEL = "\nkernel void @FN@(device uint *out [[buffer(0)]], uint i [[thread_position_in_grid]]) { out[i] = i; }\n"


def scene(name):
    what, parts, line = SCENES[name]

    def make():
        c = Case(f"mesh_refused_{name}", "modern", f"a mesh function with {what}: refused, never an answer")
        c.refused = line
        out = c.buffer(bytes(64))
        kernel = c.function(KERNEL, "kernel")
        c.apple("compute", compute_function=kernel)
        ms = c.function(MESH % {**dict(field="", primitive="", type="void", count="1", topology="triangle", vset="", pset=""), **parts},
                        "mesh")
        c.commit(wire.cs_begin(), wire.cs_pipeline(c.compute_pipeline(kernel)), wire.cs_buffer(0, out),
                 wire.dispatch_threads((16, 1, 1), (16, 1, 1)), wire.cs_end())
        t = c.texture(FMT)
        p = mesh_pipe(c, ms, c.function(FS_GREEN, "fragment"), [FMT])
        c.commit(target_pass(t, 64, 64), wire.pipeline(p), wire.draw_mesh_threadgroups((1, 1, 1), (1, 1, 1), (3, 1, 1)), wire.end())
        c.check("color", t, FMT, Image(64, 64, (0.0, 1.0, 0.0, 1.0)))
        return c
    make.__name__ = name
    return make


CASES = [scene(name) for name in SCENES]
