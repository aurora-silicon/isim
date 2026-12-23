"""Tile functions in passes that end before an attachment does (`tile.md`, "The area of a pass"): renderTargetWidth and
renderTargetHeight, or a smaller attachment beside it, end the pass inside a 160x96 texture whose pixels all differ. A tile
function runs on the tiles of that area and on no others. Each case comes with 1 and 4 samples, whose tiles are 32x32 and 32x16.

  tile_area_colour   every sample's channels turned, which a second run or one outside would show
  tile_area_store    the same, and each thread counts at its own place in a buffer
  tile_area_sizes    the pass ends with a second, smaller attachment, and the size it is given is the larger one's
  tile_area_wait     the first function with a barrier, which runs as a kernel, over whole tiles
  tile_area_fill     one that waits and only writes, in partial tiles
  tile_area_count, _count_depth   the second one in 97x97 of a 200x200 texture, also with a depth attachment: whole tiles all inside it
  tile_area_outer    the first one there. A look at its picture tells what the pixels from 97 to the end of the last tiles hold
  tile_area_near     the second one in 64x40 of a 96x60 texture: the last tiles end before the texture does, but the texture ends
                     inside the 32 pixels that Vulkan's render area is rounded up to
  tile_area_near_refused   the same with one sample, whose tiles of 32x32 end past the texture: refused, and the error says which passes run
  tile_area_again    the same after a function that waits, so that the pass was interrupted
  tile_area_size_refused   the second one dispatched 16x16 in a pass of 32x32 tiles: refused, and the error names their size

The first three, _count, _outer, _near and _again run as draws and need a driver with `TDA`: with an older one their dispatches
are refused by name. Functions that run as draws run on whole tiles, and what one leaves past the area in the last of them is not
checked: what macOS does there has not been measured. The ones that wait leave every pixel outside the area alone."""
from struct import pack

from cases.common import *  # noqa: F401,F403
from cases.modern_tile_dispatch import FMT, codes
from cases.tile_samples import DEEP, FS_SHOW
import case as C
import wire
from wire import TILE_STAGE

W, H = 160, 96
# 40 rows are three of the tiles with four samples. Rounded up to 32 pixels, as Vulkan's render area is, they would be four.
AREA = 70, 40
TILES = {1: (32, 32), 4: (32, 16)}
WHOLE = {1: (96, 64), 4: (96, 48)}
FILL = 9, 8, 7, 255

FS_SEED = """
fragment float4 @FN@(float4 at [[position]]) {
    uint2 p = uint2(at.xy); return float4(float(p.x), float(p.y), float((p.x * 7u + p.y * 13u) % 61u + 64u), 255.0) / 255.0; }
"""
HEAD = """
struct IB { float4 color [[color(0)]]; @MORE@ };
kernel void @FN@(imageblock<IB, imageblock_layout_implicit> img, ushort2 lid [[thread_position_in_threadgroup]],
                 uint2 at [[thread_position_in_grid]] @ARGS@) {
"""
TURN = HEAD + """    IB v[@N@];
    for (ushort s = 0; s < @N@; s++) v[s] = @READ@;
    @WAIT@
    @COUNT@
    for (ushort s = 0; s < @N@; s++) { IB o = v[s]; o.color = v[s].color.gbra; @COPY@ @WRITE@; }
}
"""
TS_FILL = HEAD + """    @WAIT@
    for (ushort s = 0; s < @N@; s++) { IB o; o.color = float4(9.0, 8.0, 7.0, 255.0) / 255.0; @WRITE@; }
}
"""
BARRIER = "threadgroup_barrier(mem_flags::mem_threadgroup_imageblock);"
COUNT = "atomic_fetch_add_explicit(&out[at.y * @ROW@u + at.x], 1u, memory_order_relaxed);"
OUT = ", device atomic_uint *out [[buffer(0)]]"


def seed(x, y):
    return x, y, (x * 7 + y * 13) % 61 + 64, 255


def turned(x, y):
    r, g, b, a = seed(x, y)
    return g, b, r, a


class Corner:
    """The texture, each pixel its own colour in all of its samples, and a pass over its top left corner."""

    def __init__(self, what, n, about, w=W, h=H):
        self.c, self.n, self.w, self.h = Case(f"tile_area_{what}_{n}x", "modern", about, w=w, h=h), n, w, h
        self.t, self.vs = self.c.texture(FMT, samples=n), self.c.function(C.VS_POS, "vertex")

    def tile(self, source, formats=1, **more):
        c, n = self.c, self.n
        words = {"MORE": "", "ARGS": "", "WAIT": "", "COUNT": "", "COPY": "", "N": str(n), **more, "ROW": str(self.w),
                 "READ": "img.read(lid, s, imageblock_data_rate::sample)" if n > 1 else "img.read(lid)",
                 "WRITE": "img.write(o, lid, ushort(1u << s))" if n > 1 else "img.write(o, lid)"}
        for word, text in words.items():
            source = source.replace(f"@{word}@", text)
        fn = c.function(source, "tile")
        c.apple("tile_render", tile_function=fn, color_attachments=[{"pixel_format": FMT}] * formats, raster_sample_count=n,
                threadgroup_size_matches_tile_size=True)
        return c.tile_pipeline(fn, [FMT] * formats, samples=n)

    def run(self, pid, size, past, inside=turned, *, more=(), binds=(), depth=None, tile=None):
        """Fill the texture, dispatch in a pass of SIZE and check every sample: INSIDE in the area, PAST between its edge and
        that of its last tile, and the texture's own colour elsewhere. MORE: the pass's other attachments. BINDS: commands before
        the dispatch, which is one of TILE, the pass's own size if it is not given."""
        c, n, (tw, th), W, H = self.c, self.n, tile or TILES[self.n], self.w, self.h
        fill = c.pipeline(self.vs, c.function(FS_SEED, "fragment"), [FMT], 0, 0, n)
        vb = c.buffer(clip_positions([(*p, 0.0) for p in ref.rect_tris(0, 0, W, H)], W, H))
        c.commit(wire.render_pass([Attachment(self.t, clear=BLACK)], W, H, samples=n), wire.pipeline(fill),
                 wire.buffer(VERTEX, 0, vb), wire.draw(TRIANGLE, 0, 6), wire.end(),
                 wire.render_pass([Attachment(self.t, load=wire.LOAD), *(Attachment(t, clear=BLACK) for t in more)], *size,
                                  depth=depth, samples=n),
                 binds, wire.pipeline(pid), wire.dispatch_tile(tw, th), wire.end())
        w, h = AREA if more else size
        across, down = -(-w // tw) * tw, -(-h // th) * th
        self.look("colour", self.t, vb, W, H, lambda x, y: inside(x, y) if x < w and y < h else
                  past(x, y) if x < across and y < down else seed(x, y))
        return vb

    def look(self, label, t, vb, w, h, value):
        """VALUE(x, y) is the colour of every sample there, or None."""
        c, n = self.c, self.n
        img = Image(n * w, h, None)
        for y in range(h):
            for x in range(w):
                v = value(x, y)
                for s in range(n) if v else ():
                    img[n * x + s, y] = tuple(map(float, v)) if n > 1 else codes(*v)
        if n == 1:
            return c.check(label, t, FMT, img)
        show = c.pipeline(self.vs, c.function(FS_SHOW.replace("@N@", str(n)).replace("@ONE@", "255.0"), "fragment"), ["RGBA32Float"])
        to = c.texture("RGBA32Float", w=n * w, h=h)
        c.commit(wire.render_pass([Attachment(to, clear=BLACK)], n * w, h), wire.pipeline(show), wire.buffer(VERTEX, 0, vb),
                 wire.texture(FRAGMENT, 0, t), wire.draw(TRIANGLE, 0, 6), wire.end())
        c.check(label, to, "RGBA32Float", img)


def nobody(x, y):
    """The pixel is not checked."""


def colour(n):
    v = Corner("colour", n, "a tile function turns the channels of every sample in a 70x40 pass over a 160x96 texture: the tiles "
               "outside the pass keep their colours")
    v.run(v.tile(TURN), AREA, nobody)
    return v.c


def counted(v, area, **more):
    """The turning function that counts its threads runs in AREA: one thread for each pixel of the tiles that cover it."""
    c, (tw, th) = v.c, TILES[v.n]
    out = c.buffer(bytes(4 * v.w * v.h + 64))
    v.run(v.tile(TURN, ARGS=OUT, COUNT=COUNT), area, nobody, **{**more, "binds": [*more.get("binds", ()), wire.buffer(TILE_STAGE, 0, out)]})
    across, down = -(-area[0] // tw) * tw, -(-area[1] // th) * th
    c.check_buffer("threads", out, 0, b"".join(pack("<I", x < across and y < down) for y in range(v.h) for x in range(v.w)) + bytes(64),
                   wire.spec(wire.UNSIGNED, 4, 4, 4 * v.w))
    return c


def store(n):
    return counted(Corner("store", n, "a tile function counts each of its threads and turns the channels in a 70x40 pass over a 160x96 "
                          "texture: one thread for each pixel of the pass's tiles, none outside"), AREA)


def count(n, deep=False):
    v = Corner("count" + "_depth" * deep, n, "a tile function counts each of its threads and turns the channels in a 97x97 pass over a "
               "200x200 texture" + " and a depth attachment as large" * deep + ": one thread for each pixel of the pass's tiles, none outside",
               200, 200)
    zs = Attachment(v.c.texture(DEEP, samples=n, usage=wire.RENDER_TARGET), clear=(1.0, 0, 0, 0), store=wire.STORE_DONT_CARE) if deep else None
    return counted(v, (97, 97), depth=zs)


def count_depth(n):
    return count(n, True)


def outer(n):
    v = Corner("outer", n, "a tile function turns the channels in a 97x97 pass over a 200x200 texture. What the pixels past the pass hold, "
               "up to the end of its last tiles, is not checked: it is there to be looked at", 200, 200)
    v.run(v.tile(TURN), (97, 97), nobody)
    return v.c


def near(n):
    return counted(Corner("near", n, "a tile function counts each of its threads and turns the channels in a 64x40 pass over a 96x60 "
                          "texture: its tiles end 48 pixels down, before the texture does", 96, 60), (64, 40))


def near_refused(n):
    v = Corner("near_refused", n, "a tile function that counts its threads, in a 64x40 pass over a 96x60 texture whose last tiles end past "
               "the texture: refused, never an answer", 96, 60)
    v.c.refused = ("isim_cmd_dispatch_tile (a tile function without a threadgroup barrier that writes memory, in a pass whose last tiles "
                   "are partial, other than one over the whole of a single BGRA8Unorm attachment")
    return counted(v, (64, 40))


def again(n):
    v = Corner("again", n, "a tile function that waits fills a 64x40 pass over a 96x60 texture, and one that does not wait then counts each "
               "of its threads and turns the channels", 96, 60)
    first = [wire.pipeline(v.tile(TS_FILL, WAIT=BARRIER)), wire.dispatch_tile(*TILES[n])]
    return counted(v, (64, 40), binds=first, inside=lambda x, y: (FILL[1], FILL[2], FILL[0], FILL[3]))


def size_refused(n):
    v = Corner("size_refused", n, "a tile function that counts its threads, dispatched 16x16 in a 47x29 pass of 32x32 tiles: refused, never "
               "an answer", 47, 29)
    v.c.refused = "isim_cmd_dispatch_tile (threadsPerTile is not the pass's tile size, 32x32)"
    out = v.c.buffer(bytes(4 * 64 * 32))
    v.run(v.tile(TURN, ARGS=OUT, COUNT=COUNT), (47, 29), nobody, binds=[wire.buffer(TILE_STAGE, 0, out)], tile=(16, 16))
    return v.c


def sizes(n):
    v = Corner("sizes", n, "a 160x96 colour attachment and one of 70x40, which ends the pass: a tile function turns the channels of the "
               "first and copies it to the second")
    small = v.c.texture(FMT, w=AREA[0], h=AREA[1], samples=n)
    vb = v.run(v.tile(TURN, 2, MORE="float4 more [[color(1)]];", COPY="o.more = v[s].color;"), (W, H), nobody, more=[small])
    v.look("copied", small, vb, *AREA, seed)
    return v.c


def wait(n):
    v = Corner("wait", n, "a tile function with a barrier turns the channels of every sample in a pass of whole tiles over a 160x96 "
               "texture: every pixel outside the pass keeps its colour")
    v.run(v.tile(TURN, WAIT=BARRIER), WHOLE[n], seed)
    return v.c


def fill(n):
    v = Corner("fill", n, "a tile function with a barrier writes one colour in a 70x40 pass over a 160x96 texture: every pixel outside "
               "the pass keeps its colour, in the pass's last tiles too")
    v.run(v.tile(TS_FILL, WAIT=BARRIER), AREA, seed, lambda x, y: FILL)
    return v.c


def make(what, n):
    def build():
        return what(n)
    build.__name__ = f"{what.__name__}_{n}x"
    return build


CASES = ([make(what, n) for what in (colour, store, sizes, wait, fill, count, count_depth, outer) for n in (1, 4)]
         + [make(near, 4), make(near_refused, 1), make(again, 4), make(size_refused, 1)])
