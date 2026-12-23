"""Fragment functions with threadgroup memory: `threadgroup T *p [[threadgroup(n)]]` is the memory of the fragment's own
tile, which tile functions of the same pass filled, or other fragments (`tile.md`, "Threadgroup memory in a draw"). It is
how forward plus rendering hands each tile's list of lights to the draws.

  tile_read_lights   a count and a list for each tile, read by two draws with two functions, on 64x48
  tile_read_small    the same with 16x16 tiles, 47x49, and the arguments at other places of the memory
  tile_read_zero     a draw that reads before any tile function ran
  tile_read_mixed    draws of a function without such memory between them, and both arguments moved between draws
  tile_read_counted  fragments count themselves into the memory and mark it, and a tile function shows both
  tile_read_again    a tile function changes what an earlier draw read, and a later draw reads it again
"""
from struct import pack

from cases.common import *  # noqa: F401,F403
from cases.modern_tile_dispatch import FMT, codes
from cases.tile_kernel import IMPLICIT, tile
import case as C
import ref
import wire
from wire import TILE_STAGE

# What a tile holds: how many entries, two values, and the entries. Every number names its tile.
TILE = """
struct Tile { atomic_uint count; uint tag; float scale; uint pad; };
"""
FILL = TILE + IMPLICIT + """                 constant uint &k [[buffer(0)]], threadgroup Tile *t [[threadgroup(@A@)]],
                 threadgroup uint *list [[threadgroup(@B@)]]) {
    if (li == 0) {
        atomic_store_explicit(&t->count, 0u, memory_order_relaxed);
        t->tag = 1u + tg.x + 8u * tg.y + k; t->scale = 0.5f; }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (li < 2u + tg.x + tg.y) {
        uint at = atomic_fetch_add_explicit(&t->count, 1u, memory_order_relaxed);
        list[at] = 3u + k + tg.x * 2u + tg.y; }
    threadgroup_barrier(mem_flags::mem_threadgroup);
}
"""
SUM = """
static uint total(threadgroup const uint *list, uint n) {
    uint s = 0; for (uint i = 0; i < n; i++) s += list[i];
    return s; }
"""
# (count, sum of the list, tag) of the fragment's tile, over the position's low bits.
FS_LIST = TILE + SUM + """
struct V { float4 pos [[position]]; };
fragment float4 @FN@(V in [[stage_in]], threadgroup Tile *t [[threadgroup(@A@)]], threadgroup uint *list [[threadgroup(@B@)]]) {
    uint n = atomic_load_explicit(&t->count, memory_order_relaxed);
    return float4(float(n), float(total(list, n)), float(t->tag), 255.0 * (t->scale + 0.5)) / 255.0; }
"""
# The same from a function that has neither a position nor any other input, and a buffer of the application's in the
# last slot.
FS_BARE = TILE + SUM + """
fragment float4 @FN@(constant float4 &add [[buffer(30)]], threadgroup uint *list [[threadgroup(@B@)]],
                     threadgroup Tile *t [[threadgroup(@A@)]]) {
    uint n = atomic_load_explicit(&t->count, memory_order_relaxed);
    return float4(float(t->tag), float(n), float(total(list, n)), 255.0) / 255.0 + add; }
"""
FS_LAST = "fragment float4 @FN@(constant float4 &c [[buffer(30)]]) { return c; }"


def source(text, a=0, b=1):
    return text.replace("@A@", str(a)).replace("@B@", str(b))


def filled(x, y, side, k=0):
    """(count, sum of the list, tag) a fragment at x, y reads."""
    tx, ty = x // side, y // side
    n = 2 + tx + ty
    return n, n * (3 + k + 2 * tx + ty), 1 + tx + 8 * ty + k


def scene(name, about, w=64, h=48):
    c = Case(name, "modern", about, w=w, h=h)
    return c, c.texture(FMT, w=w, h=h), c.function(C.VS_POS, "vertex")


def memory(side, a, b, at_tile, at_list, size=8192):
    return [wire.threadgroup_memory(TILE_STAGE, a, 16, at_tile), wire.threadgroup_memory(TILE_STAGE, b, 4096, at_list)]


def lists(name, about, w, h, side, a, b, places):
    c, t, vs = scene(name, about, w, h)
    fill = tile(c, source(FILL, a, b))
    p, bare = (c.pipeline(vs, c.function(source(f, a, b), "fragment"), [FMT]) for f in (FS_LIST, FS_BARE))
    rects = [(0, 0, w - 7, h - 3), (9, 5, w, h - 11)]
    pos = c.buffer(C.clip_positions([q for r in rects for q in ref.rect_tris(*r)], w, h))
    c.commit(target_pass(t, w, h, tile_size=(side, side), threadgroup_memory_length=8192), wire.pipeline(fill),
             wire.set_bytes(TILE_STAGE, 0, u32(0)), memory(side, a, b, *places), wire.dispatch_tile(side, side),
             wire.pipeline(p), wire.buffer(VERTEX, 0, pos), wire.draw(TRIANGLE, 0, 6), wire.pipeline(bare),
             wire.set_bytes(FRAGMENT, 30, f32(*codes(0, 1, 2, 0))), wire.draw(TRIANGLE, 6, 6), wire.end())
    img = Image(w, h, CLEAR)
    ref.fill_rect(img, *rects[0], lambda x, y: codes(*filled(x, y, side), 255))
    ref.fill_rect(img, *rects[1], lambda x, y: codes(filled(x, y, side)[2], filled(x, y, side)[0] + 1, filled(x, y, side)[1] + 2, 255))
    c.check("color", t, FMT, img)
    return c


def zero():
    c, t, vs = scene("tile_read_zero", "a draw whose fragment function reads its tile's threadgroup memory before any tile function "
                     "ran: it is zero; then a tile function fills it and a second draw reads that")
    fill, p = tile(c, source(FILL)), c.pipeline(vs, c.function(source(FS_LIST), "fragment"), [FMT])
    rects = [(0, 0, 64, 48), (8, 8, 60, 44)]
    pos = c.buffer(C.clip_positions([q for r in rects for q in ref.rect_tris(*r)], 64, 48))
    c.commit(target_pass(t, 64, 48, tile_size=(32, 32), threadgroup_memory_length=8192), wire.pipeline(p),
             wire.buffer(VERTEX, 0, pos), memory(32, 0, 1, 0, 16), wire.draw(TRIANGLE, 0, 6), wire.pipeline(fill),
             wire.set_bytes(TILE_STAGE, 0, u32(0)), wire.dispatch_tile(32, 32), wire.pipeline(p),
             wire.draw(TRIANGLE, 6, 6), wire.end())
    img = Image(64, 48, codes(0, 0, 0, 128))
    ref.fill_rect(img, *rects[1], lambda x, y: codes(*filled(x, y, 32), 255))
    c.check("color", t, FMT, img, tol=1)
    return c


def mixed():
    """Two lists at two places of the memory, and the arguments that say which one a draw reads."""
    c, t, vs = scene("tile_read_mixed", "two lists in one tile's memory, which draws read in turn as the encoder moves the arguments, "
                     "with draws of a function between them that has a buffer in slot 30 and no such memory")
    fill = tile(c, source(FILL))
    p, bare, plain = (c.pipeline(vs, c.function(source(f), "fragment"), [FMT]) for f in (FS_LIST, FS_BARE, FS_LAST))
    rects = [(8 * i, 4 * i, 8 * i + 12, 48) for i in range(6)]
    pos = c.buffer(C.clip_positions([q for r in rects for q in ref.rect_tris(*r)], 64, 48))
    places = [memory(32, 0, 1, 0, 16), memory(32, 0, 1, 4112, 4128)]
    img = Image(64, 48, CLEAR)
    steps = [wire.pipeline(fill)]
    for k in (0, 1):
        steps += [wire.set_bytes(TILE_STAGE, 0, u32(20 * k)), places[k], wire.dispatch_tile(32, 32)]
    steps += [wire.buffer(VERTEX, 0, pos), wire.set_bytes(FRAGMENT, 30, f32(*codes(9, 8, 7, 0)))]
    for i, r in enumerate(rects):
        pid, k = [(p, 1), (p, 0), (plain, 0), (bare, 0), (bare, 1), (p, 1)][i]
        steps += [wire.pipeline(pid), *([places[k]] if pid != plain else []), wire.draw(TRIANGLE, 6 * i, 6)]

        def shown(x, y, pid=pid, k=k):
            n, s, tag = filled(x, y, 32, 20 * k)
            return codes(9, 8, 7, 0) if pid == plain else codes(n, s, tag, 255) if pid == p else codes(tag + 9, n + 8, s + 7, 255)
        ref.fill_rect(img, *r, shown)
    c.commit(target_pass(t, 64, 48, tile_size=(32, 32), threadgroup_memory_length=8240), steps, wire.end())
    c.check("color", t, FMT, img)
    return c


FS_COUNT = TILE + """
fragment float4 @FN@(threadgroup Tile *t [[threadgroup(0)]], constant uint &mark [[buffer(0)]], threadgroup uint *list [[threadgroup(1)]]) {
    atomic_fetch_add_explicit(&t->count, 1u, memory_order_relaxed);
    list[mark] = mark + 100u;
    return float4(0, 1, 0, 1); }
"""
SHOW = TILE + IMPLICIT + """                 threadgroup Tile *t [[threadgroup(0)]], threadgroup uint *list [[threadgroup(1)]]) {
    threadgroup_barrier(mem_flags::mem_threadgroup);
    uint n = atomic_load_explicit(&t->count, memory_order_relaxed);
    IB o; o.color = float4(float(n & 255u), float(n >> 8), float(list[0] + list[1]), 255.0) / 255.0;
    img.write(o, lid);
}
"""


def counted():
    c, t, vs = scene("tile_read_counted", "fragments of two draws count themselves in their tile's memory and mark it, and a tile function "
                     "writes the count and the marks to every pixel; no tile function ran before", 64, 64)
    show, p = tile(c, SHOW), c.pipeline(vs, c.function(FS_COUNT, "fragment"), [FMT])
    rects = [(0, 0, 40, 20), (30, 10, 64, 60)]
    pos = c.buffer(C.clip_positions([q for r in rects for q in ref.rect_tris(*r)], 64, 64))
    c.commit(target_pass(t, 64, 64, tile_size=(32, 32), threadgroup_memory_length=8192), memory(32, 0, 1, 0, 16), wire.pipeline(p),
             wire.buffer(VERTEX, 0, pos), [[wire.set_bytes(FRAGMENT, 0, u32(k)), wire.draw(TRIANGLE, 6 * k, 6)] for k in (0, 1)],
             wire.pipeline(show), wire.dispatch_tile(32, 32), wire.end())

    def shown(x, y):
        tx, ty = x // 32 * 32, y // 32 * 32
        hit = [max(0, min(x1, tx + 32) - max(x0, tx)) * max(0, min(y1, ty + 32) - max(y0, ty)) for x0, y0, x1, y1 in rects]
        return codes(sum(hit) & 255, sum(hit) >> 8, sum(100 + k for k in (0, 1) if hit[k]), 255)
    img = Image(64, 64, CLEAR)
    ref.fill_rect(img, 0, 0, 64, 64, shown)
    c.check("color", t, FMT, img)
    return c


def again():
    c, t, vs = scene("tile_read_again", "a tile function fills the memory, a draw reads it, the function fills it with other values, and a "
                     "second draw reads those")
    fill, p = tile(c, source(FILL)), c.pipeline(vs, c.function(source(FS_LIST), "fragment"), [FMT])
    rects = [(0, 0, 64, 48), (20, 3, 57, 40)]
    pos = c.buffer(C.clip_positions([q for r in rects for q in ref.rect_tris(*r)], 64, 48))
    img, steps = Image(64, 48, CLEAR), [memory(32, 0, 1, 0, 16), wire.buffer(VERTEX, 0, pos)]
    for i, r in enumerate(rects):
        steps += [wire.pipeline(fill), wire.set_bytes(TILE_STAGE, 0, u32(7 * i)), wire.dispatch_tile(32, 32), wire.pipeline(p),
                  wire.draw(TRIANGLE, 6 * i, 6)]
        ref.fill_rect(img, *r, lambda x, y, i=i: codes(*filled(x, y, 32, 7 * i), 255))
    c.commit(target_pass(t, 64, 48, tile_size=(32, 32), threadgroup_memory_length=8192), steps, wire.end())
    c.check("color", t, FMT, img)
    return c


CASES = [lambda: lists("tile_read_lights", "a tile function counts and lists entries in each tile's threadgroup memory, and the fragment "
                       "functions of two draws add up the list of their own tile", 64, 48, 32, 0, 1, (0, 16)),
         lambda: lists("tile_read_small", "the same with 16x16 tiles on 47x49, the arguments in slots 5 and 2 and the list before the "
                       "count", 47, 49, 16, 5, 2, (4096, 0)),
         zero, mixed, counted, again]
