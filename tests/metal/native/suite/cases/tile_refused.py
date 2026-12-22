"""Passes a tile function must refuse, so these cases pass when they FAIL by name (refused.sh).

A 47x49 colour beside 64x64 depth or stencil: the pass ends with its colour inside the last tiles, but its depth or
stencil goes on there. What a tile function's threads past the edge then read of the imageblock is not measured, so a
function that may use it is refused: one with a threadgroup barrier that reads the imageblock, and one without that
writes memory (render_encoder/tile.rs, tile.md).
"""
import wire
from cases.common import Attachment, Case, target_pass
from cases.modern_tile_dispatch import FMT, TILE, apple_tile
from cases.tile_edges import READ
from cases.tile_partial import COLOUR

W, H, SIDE = 47, 49, 64
CALL = "dispatchThreadsPerTile: a tile function "
LINES = {
    "barrier": (COLOUR, CALL + "with a threadgroup barrier that reads the imageblock in a pass whose last tiles are partial and "
                "whose attachments are larger than it"),
    "draw": (READ, CALL + "without a threadgroup barrier that writes memory, in a pass whose last tiles are partial, where an "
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


CASES = [scene(plane, fmt, form) for plane, fmt in (("depth", "Depth32Float"), ("stencil", "Stencil8")) for form in LINES]
