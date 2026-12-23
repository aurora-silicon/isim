"""Passes a tile function must refuse, so these cases pass when they FAIL by name (refused.sh).

A 47x49 colour beside 64x64 depth or stencil: the pass ends with its colour inside the last tiles, but its depth or
stencil goes on there. What a tile function's threads past the edge then read of the imageblock is not measured, so a
function that may use it is refused: one with a threadgroup barrier that reads the imageblock, and one without that
writes memory (render_encoder/tile.rs, tile.md).

A pass with three layers, in which tile functions run (tile_layers.py), but neither an explicit imageblock nor threadgroup
memory in a fragment function is there for each layer.
"""
import case as C
import ref
import wire
from cases.common import Attachment, Case, TRIANGLE, VERTEX, target_pass
from cases.modern_tile_dispatch import FMT, TILE, apple_tile
from cases.tile_edges import READ_ALL
from cases.tile_partial import COLOUR
from cases.tile_layers import VS
from cases.tile_local import GUARD

W, H, SIDE = 47, 49, 64
CALL = "dispatchThreadsPerTile: a tile function "
LINES = {
    "barrier": (COLOUR, CALL + "with a threadgroup barrier that reads the imageblock in a pass whose last tiles are partial and "
                "whose attachments are larger than it"),
    "draw": (READ_ALL, CALL + "without a threadgroup barrier that writes memory, in a pass whose last tiles are partial, where an "
             "attachment goes on past them"),
}


def scene(plane, fmt, form):
    def make():
        source, line = LINES[form]
        c = Case(f"tile_refused_{plane}_{form}", "modern", f"a 47x49 colour beside a 64x64 {plane} attachment: refused, never an "
                 "answer", W, H)
        c.refused = line
        fn = c.function(source, "tile")
        apple_tile(c, fn)
        pipeline = c.tile_pipeline(fn, [FMT])
        larger = Attachment(c.texture(fmt, SIDE, SIDE, usage=wire.RENDER_TARGET), clear=(1, 0, 0, 0))
        out = c.buffer(bytes([0xa5]) * (4 * SIDE * SIDE))
        c.commit(target_pass(c.texture(FMT), W, H, tile_size=(TILE, TILE), **{plane: larger}), wire.pipeline(pipeline),
                 wire.buffer(wire.TILE_STAGE, 0, out), wire.dispatch_tile(TILE, TILE), wire.end())
        c.check_buffer("untouched", out, 0, bytes([0xa5]) * (4 * SIDE * SIDE), wire.spec(wire.UNSIGNED, 4, 4, 4 * SIDE))
        return c
    make.__name__ = f"{plane}_{form}"
    return make


LAYERS = 3
FS_MEMORY = """
fragment float4 @FN@(threadgroup uint *t [[threadgroup(0)]]) { return float4(t[0]); }
"""
TS_STRUCT = """
struct IB { uint word; };
kernel void @FN@(imageblock<IB, imageblock_layout_explicit> img, ushort2 lid [[thread_position_in_threadgroup]],
                 uint2 at [[thread_position_in_grid]], device uint *out [[buffer(0)]]) {
    out[at.y * 64u + at.x] = img.data(lid)->word;
}
"""


def layers(form, about, line):
    def make():
        c = Case(f"tile_refused_layers_{form}", "modern", about, SIDE, SIDE)
        c.refused = line
        t = c.texture(FMT, ttype=wire.TEX_2D_ARRAY, array=LAYERS)
        fn = c.function(TS_STRUCT if form == "struct" else COLOUR, "tile")
        apple_tile(c, fn)
        pipeline, out = c.tile_pipeline(fn, [FMT]), c.buffer(GUARD.to_bytes(4, "little") * (SIDE * SIDE))
        more = dict(imageblock_sample_length=8) if form == "struct" else dict(threadgroup_memory_length=8192)
        cmds = [wire.render_pass([Attachment(t)], SIDE, SIDE, layers=LAYERS, tile_size=(TILE, TILE), **more), wire.pipeline(pipeline),
                wire.buffer(wire.TILE_STAGE, 0, out)]
        if form == "draw":
            draw = c.pipeline(c.function(VS, "vertex"), c.function(FS_MEMORY, "fragment"), [FMT], topo=wire.TOPO_TRIANGLE)
            cmds += [wire.threadgroup_memory(wire.TILE_STAGE, 0, 8192), wire.pipeline(draw),
                     wire.buffer(VERTEX, 0, c.buffer(C.clip_positions(ref.rect_tris(0, 0, SIDE, SIDE) * LAYERS, SIDE, SIDE))),
                     wire.draw(TRIANGLE, 0, 6, LAYERS)]
        else:
            cmds.append(wire.dispatch_tile(TILE, TILE))
        c.commit(cmds, wire.end())
        c.check_buffer("untouched", out, 0, GUARD.to_bytes(4, "little") * (SIDE * SIDE), wire.spec(wire.UNSIGNED, 4, 4, 4 * SIDE))
        return c
    make.__name__ = f"layers_{form}"
    return make


CASES = [layers("struct", "an explicit imageblock in a pass with three layers", "an explicit imageblock of 4 bytes in 32 pixel tiles after "
                "1 colours of a pass with 3 layers"),
         layers("draw", "a fragment function with threadgroup memory in a pass with three layers",
                "draw: a fragment function with threadgroup arguments in a layered pass")]
CASES += [scene(plane, fmt, form) for plane, fmt in (("depth", "Depth32Float"), ("stencil", "Stencil8")) for form in LINES]
