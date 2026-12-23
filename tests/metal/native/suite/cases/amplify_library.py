"""Draws for 2 views whose functions come from one library, as an app's default.metallib gives them: what counts is what each
function of the pipeline reads (conn/amplify.rs), not what another one of its library does."""
import re

from cases.common import *  # noqa: F401,F403
from cases.modern_render import FS_COL, VS_AMP_VIEWPORT, rects_buffer
import case as C
import wire
from wire import f64, u32, u64

FMT = "RGBA16Float"
# A half holds these exactly. PALETTE's 0.6 it does not: a float colour rounds toward zero there (cases/colorformats.py,
# formats_rgba16float_float_output_rtz), the expected picture to nearest.
LEFT, RIGHT = (0.25, 0.5, 0.75, 1.0), (0.75, 0.125, 0.5, 1.0)
VS_PLAIN = """
struct V { float4 pos [[position]]; float4 col [[flat]]; };
vertex V @FN@(uint vid [[vertex_id]], const device float4 *p [[buffer(0)]], constant float4 *cols [[buffer(1)]]) {
    V o; o.pos = p[vid]; o.col = cols[0]; return o; }
"""
# Two functions no pipeline uses: each reads a word that refuses a draw for 2 views.
UNUSED = """
vertex float4 @LIB@_count(uint v [[vertex_id]], ushort n [[amplification_count]]) { return float4(float(n)); }
fragment float4 @LIB@_id(ushort n [[amplification_id]]) { return float4(float(n)); }
"""


def one_library(c, vertex, fragment):
    """The ids of a vertex and a fragment function made from one library, which has UNUSED too."""
    names = [f"s3d_{c.name}_vs", f"s3d_{c.name}_fs"]
    # Both sources name their struct V, each its own.
    source = (C.PRELUDE + vertex.replace("@FN@", names[0]) + re.sub(r"\bV\b", "In", fragment.replace("@FN@", names[1]))
              + UNUSED.replace("@LIB@", f"s3d_{c.name}"))
    lib, data = c.new_id(), C.compile_metal(source, ())
    c.records.append((wire.LIB_NEW, u64(lib, len(data)) + data))
    ids = []
    for name, stage in zip(names, ("vertex", "fragment")):
        ids.append(c.new_id())
        c.records.append((wire.FUNC_NEW, u64(ids[-1], lib) + u32(len(name), 0) + name.encode()))
        c.functions[ids[-1]] = (name, stage, source, ())
    return ids


def views(name, about, vertex, colours, value, **state):
    """A rectangle in each of two viewports side by side, or twice in the one there is."""
    c = Case(f"amplify_library_{name}", "modern", about, w=64, h=32)
    t = c.texture(FMT)
    p = c.pipeline(*one_library(c, vertex, FS_COL), [Color(FMT, **state)], topo=wire.TOPO_TRIANGLE)
    c.apple_items[-1]["entry"]["max_vertex_amplification_count"] = 2
    c.commit(target_pass(t, 64, 32, clear=(0.0, 0.0, 0.0, 0.0)), wire.pipeline(p),
             wire.cmd(wire.C_RE_VIEWPORTS, u32(2, 0) + f64(0, 0, 32, 32, 0, 1) + f64(32, 0, 32, 32, 0, 1)),
             wire.buffer(VERTEX, 0, rects_buffer(c, [(8, 8, 24, 28)], 32, 32)), wire.set_bytes(VERTEX, 1, C.float4s(colours)),
             wire.amplify(2), wire.draw(TRIANGLE, 0, 6), wire.end())
    img = Image(64, 32, (0.0, 0.0, 0.0, 0.0))
    for left, colour in value:
        ref.fill_rect(img, left, 8, left + 16, 28, colour)
    c.check("color", t, FMT, img)
    return c


CASES = [
    lambda: views("id", "the vertex function reads the id, which selects the viewport and the colour; two unused functions of the library "
                  "read the id and the count", VS_AMP_VIEWPORT, [LEFT, RIGHT], [(8, LEFT), (40, RIGHT)]),
    lambda: views("unused", "neither function of the pipeline reads a word of the amplification: both views add their colour in "
                  "the same place", VS_PLAIN, [(0.25, 0.125, 0.5, 0.0625)], [(8, (0.5, 0.25, 1.0, 0.125))], blend=True, src="One", dst="One"),
]
