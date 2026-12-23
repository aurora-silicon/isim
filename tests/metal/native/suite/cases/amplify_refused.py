"""Draws for 2 views with a function that reads a word of the vertex amplification which a draw replayed for each view would
give it wrong (conn/amplify.rs): each scene passes when it is REFUSED by name (refused.sh).

A kernel fills a buffer first, so the driver is there and only the draw is refused."""
from cases.common import *  # noqa: F401,F403
from cases.mesh_refused import KERNEL
from cases.mesh_shapes import DRAW, RECTS, mesh_pipe, rect_source, rects_buffer
import case as C
import wire

FMT = "RGBA8Unorm"
LINE = "a draw under vertex amplification with a function that reads [[amplification_count]], or [[amplification_id]] outside"
VERTEX_SOURCE = """
struct V { float4 pos [[position]]; float4 col [[flat]]; };
vertex V @FN@(uint i [[vertex_id]]%s) { V o; o.pos = float4(i == 1 ? 3 : -1, i == 2 ? 3 : -1, 0, 1); o.col = float4(%s); return o; }
"""
PATCH = """
struct V { float4 pos [[position]]; float4 col [[flat]]; };
[[patch(quad, 4)]] vertex V @FN@(float2 uv [[position_in_patch]], ushort n [[amplification_id]]) {
    V o; o.pos = float4(uv * 2 - 1, 0, 1); o.col = float4(float(n)); return o; }
"""
COLOUR = """
struct V { float4 pos [[position]]; float4 col [[flat]]; };
fragment float4 @FN@(V in [[stage_in]]) { return in.col; }
"""
WORD = "\nfragment float4 @FN@(ushort n [[%s]]) { return float4(float(n)); }\n"
COUNT, ID = "amplification_count", "amplification_id"


def scene(name, about, draw):
    def make():
        c = Case(f"amplify_refused_{name}", "modern", f"a draw for 2 views, {about}: refused, never an answer")
        c.refused = LINE
        out, kernel = c.buffer(bytes(64)), c.function(KERNEL, "kernel")
        c.apple("compute", compute_function=kernel)
        c.commit(wire.cs_begin(), wire.cs_pipeline(c.compute_pipeline(kernel)), wire.cs_buffer(0, out),
                 wire.dispatch_threads((16, 1, 1), (16, 1, 1)), wire.cs_end())
        t = c.texture(FMT)
        pipeline, *cmds = draw(c)
        c.commit(target_pass(t, 64, 64), wire.pipeline(pipeline), wire.amplify(2), cmds, wire.end())
        c.check("color", t, FMT, Image(64, 64, (0.0, 1.0, 0.0, 1.0)))
        return c
    make.__name__ = name
    return make


def ordinary(vertex="", fragment=""):
    def draw(c):
        vs = VERTEX_SOURCE % (f", ushort n [[{vertex}]]" if vertex else "", "float(n)" if vertex else "1")
        fs = WORD % fragment if fragment else COLOUR
        return c.pipeline(c.function(vs, "vertex"), c.function(fs, "fragment"), [FMT]), wire.draw(TRIANGLE, 0, 3)
    return draw


def patch(c):
    factors = c.buffer(b"\x00\x3c" * 6)
    tess = dict(max_tessellation_factor=16, tessellation_partition_mode="Integer", tessellation_factor_step_function="PerPatch",
                tessellation_output_winding_order="Clockwise", tessellation_control_point_index_type="None",
                tessellation_factor_format="Half", tessellation_factor_scale_enabled=False)
    p = c.pipeline(c.function(PATCH, "vertex"), c.function(COLOUR, "fragment"), [FMT], tess=tess)
    return p, wire.tess_factor_buffer(factors, 0, 0), wire.draw_patches(4, 0, 1, 0, 0, 1, 0)


def mesh(word="", fragment=""):
    def draw(c):
        ms = rect_source(args=f", ushort n [[{word}]]", vset="if (n > 1) v.pos.x = 0.5;") if word else rect_source()
        p = mesh_pipe(c, c.function(ms, "mesh"), c.function(WORD % fragment if fragment else C.FS_CONST, "fragment"), [FMT], threads=(0, 4))
        return (p, wire.mesh_buffer(wire.MESH_STAGE, 0, rects_buffer(c, RECTS)), wire.set_bytes(FRAGMENT, 0, f32(1, 1, 1, 1)),
                wire.draw_mesh_threadgroups(*DRAW))
    return draw


CASES = [scene("vertex_count", "its vertex function reads the count", ordinary(COUNT)),
         scene("fragment_count", "its fragment function reads the count", ordinary(fragment=COUNT)),
         scene("patch_id", "its post-tessellation vertex function reads the id", patch),
         scene("mesh_id", "its mesh function reads the id", mesh(ID)),
         scene("mesh_count", "its mesh function reads the count", mesh(COUNT)),
         scene("mesh_fragment_id", "the fragment function behind its mesh function reads the id", mesh(fragment=ID)),
         scene("mesh_fragment_count", "the fragment function behind its mesh function reads the count", mesh(fragment=COUNT))]
