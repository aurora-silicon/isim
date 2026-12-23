"""Object functions before mesh functions that choose the layer or the viewport of a primitive: on a gen1 chip the mesh function
is rewritten twice, for its word (meshlayer.py) and to find its task's payload and place (meshobject.py)."""
from cases.common import *  # noqa: F401,F403
from cases.mesh_layers import FS_LAYER, FS_VIEWPORT, COLORS, halves, slices
from cases.mesh_shapes import FMT, mesh_pipe, rects_buffer
from cases.modern_family import _vp_cover
import case as C
import ref
import wire

# Three object threadgroups: 2 x 1 mesh threadgroups, none, 2 x 2. `first`: a task's first rectangle.
GRIDS = [(2, 1, 1), (0, 1, 1), (2, 2, 1)]
FIRST = [0, 2, 2]
RECTS = [(2, 3, 14, 11), (16, 1, 30, 9), (3, 12, 11, 20), (14, 11, 28, 19), (1, 22, 13, 30), (17, 21, 31, 31)]
STRUCT = "struct Payload { uint first; uint pad[2]; uchar to[9]; };\n"
OBJECT = STRUCT + """
[[object]] void @FN@(object_data Payload &p [[payload]], mesh_grid_properties grid, uint t [[thread_index_in_threadgroup]],
                     uint g [[threadgroup_position_in_grid]], constant uint4 *counts [[buffer(0)]], constant uint *to [[buffer(1)]]) {
    if (t == 0) {
        p.first = counts[g].w;
        for (uint i = 0; i < 8; i++) p.to[i] = to[%(each)s * counts[g].w + i];
        grid.set_threadgroups_per_grid(counts[g].xyz);
    }
}
"""
MESH = STRUCT + """
struct V { float4 pos [[position]]; %(vfields)s };
struct P { uint what [[%(what)s]]; };
using M = mesh<V, P, 4, 2, topology::triangle>;
[[mesh]] void @FN@(M m, const object_data Payload &pl [[payload]], %(args)s uint2 at [[threadgroup_position_in_grid]],
                   constant float4 *rects [[buffer(0)]]) {
    uint k = at.x + %(wide)s * at.y;
    float4 r = rects[pl.first + k];
    %(vertices)s {
        V v; v.pos = float4((t & 1) ? r.z : r.x, (t & 2) ? r.w : r.y, 0.0, 1.0); %(vset)s
        m.set_vertex(t, v);
    }
    %(primitives)s {
        m.set_index(3 * t, t); m.set_index(3 * t + 1, t + 1); m.set_index(3 * t + 2, t + 2);
        P p; p.what = pl.to[%(place)s]; m.set_primitive(t, p);
    }
    %(count)s m.set_primitive_count(2);
}
"""


def layers(name, about, each=False, clip=False, counts=False, one=False):
    def make():
        c = Case(f"mesh_object_layer_{name}", "modern", about, w=32, h=32)
        t = c.texture(FMT, 32, 32, ttype=wire.TEX_2D_ARRAY, array=3)
        args = ("" if one else "uint t [[thread_index_in_threadgroup]], ") + ("uint2 of [[threadgroups_per_grid]], " if counts else "")
        source = MESH % dict(what="render_target_array_index", args=args, wide="of.x" if counts else "2",
                             vfields="float cut [[clip_distance]] [1];" if clip else "", vset="v.cut[0] = (t & 1) ? -1.0 : 1.0;" if clip else "",
                             vertices="for (uint t = 0; t < 4; t++)" if one else "if (t < 4)",
                             primitives="for (uint t = 0; t < 2; t++)" if one else "if (t < 2)",
                             count="" if one else "if (t == 0)", place="2 * k + t" if each else "k")
        threads = 1 if one else 4
        p = mesh_pipe(c, c.function(source, "mesh"), c.function(FS_LAYER, "fragment"), [FMT],
                      object_=c.function(OBJECT % dict(each=2 if each else 1), "object"), threads=(2, threads), payload=24)
        to = [0, 2, 2, 1, 1, 0, 2, 0, 1, 1, 0, 2] if each else [1, 0, 2, 2, 0, 1]
        c.commit(wire.render_pass([Attachment(t, clear=CLEAR)], 32, 32, layers=3), wire.pipeline(p),
                 wire.mesh_bytes(wire.OBJECT_STAGE, 0, b"".join(u32(*g, f) for g, f in zip(GRIDS, FIRST))),
                 wire.mesh_bytes(wire.OBJECT_STAGE, 1, u32(*to, *[0] * 8)),
                 wire.mesh_buffer(wire.MESH_STAGE, 0, rects_buffer(c, RECTS)),
                 wire.set_bytes(FRAGMENT, 0, f32(*(v for color in COLORS[:3] for v in color))),
                 wire.draw_mesh_threadgroups((3, 1, 1), (2, 1, 1), (threads, 1, 1)), wire.end())

        def draw(img, s):
            for g, (x0, y0, x1, y1) in enumerate(RECTS):
                if not each and to[g] == s:
                    ref.fill_rect(img, x0, y0, x1, y1, COLORS[s])
                for k, tri in enumerate(halves((x0, y0, x1, y1)) if each else []):
                    if to[2 * g + k] == s:
                        ref.fill_tri(img, tri, COLORS[s])
                if clip:  # the triangles are cut, not made narrower: what is left of them has the slope of the whole
                    ref.fill_rect(img, (x0 + x1) // 2, y0, x1, y1, CLEAR)
        slices(c, t, 3, draw)
        return c
    make.__name__ = name
    return make


CASES = [layers("group", "an object function's payload names the slice of each mesh threadgroup it launches"),
         layers("each", "an object function's payload names a slice for each triangle of the mesh threadgroups it launches", each=True),
         layers("counts", "as mesh_object_layer_group, by a mesh function that finds its slice with [[threadgroups_per_grid]]", counts=True),
         layers("clip", "as mesh_object_layer_group, beside a [[clip_distance]] that takes the right half", clip=True),
         layers("each_clip", "as mesh_object_layer_each, beside a [[clip_distance]] the vertices keep", each=True, clip=True),
         layers("thread", "as mesh_object_layer_group, by a mesh function of one thread, which reads no thread index", one=True),
         layers("thread_each", "as mesh_object_layer_each, by a mesh function of one thread, which reads no thread index", one=True, each=True)]
