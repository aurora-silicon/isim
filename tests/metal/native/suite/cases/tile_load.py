"""Tile functions with barriers on a busy GPU, twenty times over (`tile.md`).

One pass that is right says little: on M5 Pro a barrier that holds no tile passed tile_local_exchange, and all SIMD
groups of a tile met in every run until the GPU was busy (22 December). So every case here makes 20 passes in one command
buffer, behind fragments that finish at very different times, and no two passes have the same result: a pass that takes
another's saved pixels or threadgroup memory, or runs before its own are there, is wrong.

  tile_load_average    modern_tile_average's function, 16x16 tiles
  tile_load_maximum    modern_tile_reduce_tgmem's function, 32x32 tiles
  tile_load_sum        modern_tile_imageblock_sum's function, 16x16 tiles; a second function stores the word it wrote
  tile_load_barrier    tile_local's cases of these names, 32x32 tiles: through a device buffer, 4 KiB and 16 KiB of
  tile_load_full       threadgroup memory
  tile_load_fill
  tile_load_steps      20 dispatches in one pass, each counting on in the threadgroup memory of the last
  tile_load_back       20 dispatches of three functions in one pass with nothing between them
  tile_load_inflight   tile_load_fill's passes in command buffers of which two are always committed together
  tile_load_chain      the same, the second command buffer going on in the first one's textures"""
from fractions import Fraction
from struct import pack

from cases.common import *  # noqa: F401,F403
from cases.modern_render import TS_AVERAGE, TS_SUM
from cases.modern_tile_dispatch import FMT, IB_N, TS_TILE_MAX, apple_tile, codes
import case as C
import ref
import wire
from wire import TILE_STAGE

PASSES, SIDE = 20, 128
GUARD = 0xa5a5a5a5
WORDS = wire.spec(wire.UNSIGNED, 4, 4, 256)
SPIN = """
// Up to 2,000 rounds more in one 8x4 block of pixels than in the next, times `slow`. The result is 1 after any round
// and 0 after none, but in the first two columns: `spun`.
static inline float spin(float2 p, uint pass, uint slow) {
    uint2 q = uint2(p) / uint2(8, 4);
    float v = p.x;
    for (uint i = (q.x * 7u + q.y * 13u + pass * 5u) % 32u * 64u * slow; i > 0u; i--) v = fract(v * 1.37 + 0.11);
    return v < 2.0 ? 1.0 : 0.0;
}
"""
FS_COLOR = SPIN + """
fragment float4 @FN@(float4 p [[position]], constant float4 &c [[buffer(0)]], constant uint2 &pass [[buffer(1)]]) {
    return float4(c.rgb, spin(p.xy, pass.x, pass.y));
}
"""
FS_WORD = IB_N + SPIN + """
fragment FO @FN@(float4 p [[position]], constant uint &n [[buffer(0)]], constant uint2 &pass [[buffer(1)]]) {
    FO o; o.ib.n = n; o.c = float4(0.0, float(n & 255u) / 255.0, 0.0, spin(p.xy, pass.x, pass.y)); return o;
}
"""


def spun(x, y, q):
    """The alpha the fragments of pass q leave: a loop of no rounds keeps p.x, which is below 2 at x = 0 and 1 only."""
    return 0.0 if (x // 8 * 7 + y // 4 * 13 + q * 5) % 32 == 0 and x >= 2 else 1.0


def quarters(side, q):
    """[(x, y, quarters of the tile covered)] in pass q."""
    across = SIDE // side
    return [(side * x, side * y, (x + 3 * y + q) % 5) for y in range(across) for x in range(across)]


def scene(c, fragment, side):
    """Every pass's rectangles in one vertex buffer: (pipeline, vertices, [(first, count)] by pass)."""
    p = c.pipeline(c.function(C.VS_POS, "vertex"), c.function(fragment, "fragment"), [FMT])
    points, draws = [], []
    for q in range(PASSES):
        first = len(points)
        for x, y, m in quarters(side, q):
            if m:
                points += ref.rect_tris(x, y, x + side, y + side * m // 4)
        draws.append((first, len(points) - first))
    return p, c.buffer(C.clip_positions(points, SIDE, SIDE)), draws


def drawn(p, pos, draw, q, value, slow=1):
    return [wire.pipeline(p), wire.buffer(wire.VERTEX, 0, pos), value, wire.set_bytes(wire.FRAGMENT, 1, u32(q, slow)),
            wire.draw(wire.TRIANGLE, *draw)]


def tile(c, source):
    fn = c.function(source, "tile")
    apple_tile(c, fn)
    return c.tile_pipeline(fn, [FMT])


def reduced(name, source, side, length, about, combine):
    c = Case(name, "modern", about, w=SIDE, h=SIDE)
    p, pos, draws = scene(c, FS_COLOR, side)
    tp = tile(c, source)
    # The coverage comes round every five passes, the red then differs. All codes are multiples of 4: whole averages.
    A, B = [codes(204 - 8 * (q // 5), 0, 204, 255) for q in range(PASSES)], codes(0, 204, 0, 255)
    targets = [c.texture(FMT, w=SIDE, h=SIDE) for _ in range(PASSES)]
    c.commit([[target_pass(t, SIDE, SIDE, clear=B, tile_size=(side, side), threadgroup_memory_length=length),
               drawn(p, pos, draws[q], q, wire.set_bytes(wire.FRAGMENT, 0, f32(*A[q]))),
               wire.pipeline(tp), wire.threadgroup_memory(TILE_STAGE, 0, length), wire.dispatch_tile(side, side),
               wire.end()] for q, t in enumerate(targets)])
    for q, t in enumerate(targets):
        img = Image(SIDE, SIDE, None)
        for x, y, m in quarters(side, q):
            combine(img, x, y, m, A[q], B, q)
        c.check(f"color{q}", t, FMT, img)
    return c


def load_average():
    def combine(img, x, y, m, A, B, q):
        px = [Fraction(round(255 * a) * m + round(255 * b) * (4 - m), 4) for a, b in zip(A[:3], B[:3])]
        assert all(v.denominator == 1 for v in px)
        opaque = sum(j >= 4 * m or spun(x + i, y + j, q) == 1.0 for j in range(16) for i in range(16))
        alpha = Fraction(255 * opaque, 256)
        assert abs(alpha % 1 - Fraction(1, 2)) > Fraction(1, 16)        # no rounding rule decides it
        ref.fill_rect(img, x, y, x + 16, y + 16, codes(*map(int, px), round(alpha)))
    return reduced("tile_load_average", TS_AVERAGE, 16, 4096, "every pixel gets the average of its 16x16 tile, in 20 "
                   "passes of different coverage", combine)


def load_maximum():
    def combine(img, x, y, m, A, B, q):
        red = max([A[0]] * bool(m) + [B[0]] * (m < 4))
        for top, bottom, was in ((y, y + 8 * m, A), (y + 8 * m, y + 32, B)):
            if top < bottom:
                ref.fill_rect(img, x, top, x + 32, bottom, (red, was[1], was[2], 1.0))
    return reduced("tile_load_maximum", TS_TILE_MAX, 32, 4096, "every pixel's red becomes the maximum of its 32x32 "
                   "tile, in 20 passes of different coverage", combine)


TS_WORD = """
struct IB { uint n [[raster_order_group(0)]]; };
kernel void @FN@(imageblock<IB, imageblock_layout_explicit> img, ushort2 lid [[thread_position_in_threadgroup]],
                 uint2 tg [[threadgroup_position_in_grid]], device uint *out [[buffer(0)]]) {
    uint2 p = tg * 16u + uint2(lid);
    out[p.y * %du + p.x] = img.data(lid)->n;
}
""" % SIDE


def load_sum():
    c = Case("tile_load_sum", "modern", "an explicit imageblock word summed over each 16x16 tile, to a buffer and back "
             "into the word, which a second tile function then stores: 20 passes of different words", w=SIDE, h=SIDE)
    side, across = 16, SIDE // 16
    p, pos, draws = scene(c, FS_WORD, side)
    assert TS_SUM.count("tile.y * 4u") == 1
    total, store = tile(c, TS_SUM.replace("tile.y * 4u", f"tile.y * {across}u")), tile(c, TS_WORD)
    row, size = 256 * (across * across // 64), 4 * SIDE * SIDE
    sums, stored = c.buffer(pack("<I", GUARD) * (64 * PASSES)), c.buffer(pack("<I", GUARD) * (SIDE * SIDE * PASSES))
    targets = [c.texture(FMT, w=SIDE, h=SIDE) for _ in range(PASSES)]
    value = [1000003 * (q + 1) & ~255 | 51 for q in range(PASSES)]
    c.commit([[target_pass(t, SIDE, SIDE, tile_size=(side, side), imageblock_sample_length=8, threadgroup_memory_length=1024),
               drawn(p, pos, draws[q], q, wire.set_bytes(wire.FRAGMENT, 0, u32(value[q]))),
               wire.pipeline(total), wire.buffer(TILE_STAGE, 0, sums, row * q),
               wire.threadgroup_memory(TILE_STAGE, 0, 1024), wire.dispatch_tile(side, side),
               wire.pipeline(store), wire.buffer(TILE_STAGE, 0, stored, size * q), wire.dispatch_tile(side, side),
               wire.end()] for q, t in enumerate(targets)])
    want, words = [], []
    for q, t in enumerate(targets):
        img = Image(SIDE, SIDE, CLEAR)
        tiles = [64 * m * value[q] & 0xffffffff for _, _, m in quarters(side, q)]
        for x, y, m in quarters(side, q):
            if m:
                ref.fill_rect(img, x, y, x + side, y + side * m // 4, lambda x, y: (*codes(0, 51, 0, 255)[:3], spun(x, y, q)))
        want += tiles
        words += [tiles[y // side * across + x // side] for y in range(SIDE) for x in range(SIDE)]
        c.check(f"color{q}", t, FMT, img)
    c.check_buffer("sums", sums, 0, pack(f"<{len(want)}I", *want), WORDS)
    c.check_buffer("word", stored, 0, pack(f"<{len(words)}I", *words), WORDS)
    return c


ACROSS = SIDE // 32
IB_COLOR = """
struct IB { float4 color [[color(0)]]; };
"""


def exchanged(name, source, words, reserved, value, about, color):
    """20 passes of a 32x32 tile function that stores `words` words a thread: `value(pass, tile, thread, its pixel's
    green)` of the opposite thread, and leaves the pixels `color(pass, its green)`."""
    c = Case(name, "modern", about + ": 20 passes", w=SIDE, h=SIDE)
    p, pos, draws = scene(c, FS_COLOR, 32)
    tp, size = tile(c, source), 4 * words * SIDE * SIDE
    out = c.buffer(pack("<I", GUARD) * (size // 4 * PASSES))
    targets = [c.texture(FMT, w=SIDE, h=SIDE) for _ in range(PASSES)]
    c.commit([exchange_pass(q, t, p, pos, draws, tp, reserved, (out, size * q)) for q, t in enumerate(targets)])
    want = exchange_checks(c, targets, value, color)
    c.check_buffer("exchanged", out, 0, pack(f"<{len(want)}I", *want), WORDS)
    return c


def exchange_pass(q, t, p, pos, draws, tp, reserved, out, slow=1):
    # 32x32 is also the tile of a pass that names none; mtlvk refuses one that names only that.
    size = dict(tile_size=(32, 32), threadgroup_memory_length=reserved) if reserved else {}
    return [target_pass(t, SIDE, SIDE, clear=codes(0, 51, 0, 255), **size),
            drawn(p, pos, draws[q], q, wire.set_bytes(wire.FRAGMENT, 0, f32(*codes(0, 100 + q, 0, 255))), slow),
            wire.pipeline(tp), wire.set_bytes(TILE_STAGE, 0, u32(q)), wire.buffer(TILE_STAGE, 1, *out),
            wire.threadgroup_memory(TILE_STAGE, 0, reserved) if reserved else [], wire.dispatch_tile(32, 32), wire.end()]


def exchange_checks(c, targets, value, color):
    want = []
    for q, t in enumerate(targets):
        img = Image(SIDE, SIDE, color(q, 51))
        for k, (x, y, m) in enumerate(quarters(32, q)):
            if m:
                ref.fill_rect(img, x, y, x + 32, y + 8 * m, color(q, 100 + q))
            for li in range(1023, -1, -1):
                want += value(q, k, li, 100 + q if li // 32 < 8 * m else 51)
        c.check(f"color{q}", t, FMT, img)
    return want


BARRIER = IB_COLOR + """
kernel void @FN@(imageblock<IB, imageblock_layout_implicit> img, ushort2 lid [[thread_position_in_threadgroup]],
                 ushort li [[thread_index_in_threadgroup]], uint2 tg [[threadgroup_position_in_grid]],
                 constant uint &pass [[buffer(0)]], device uint2 *out [[buffer(1)]]) {
    uint tile = tg.y * %du + tg.x;
    out[tile * 1024u + li].x = 0x10000u + (pass << 20) + (tile << 10) + li;
    threadgroup_barrier(mem_flags::mem_device);
    out[tile * 1024u + li].y = out[tile * 1024u + 1023u - li].x;
    IB o; o.color = float4(0.0, 1.0, float(pass) / 255.0, 1.0);
    img.write(o, lid);
}
""" % ACROSS


def load_barrier():
    word = lambda q, k, li: 0x10000 + (q << 20) + (k << 10) + li
    return exchanged("tile_load_barrier", BARRIER, 2, 0, lambda q, k, li, g: [word(q, k, 1023 - li), word(q, k, li)],
                     "tile_local_barrier's exchange through a device buffer", lambda q, g: codes(0, 255, q, 255))


FULL = IB_COLOR + """
kernel void @FN@(imageblock<IB, imageblock_layout_implicit> img, ushort2 lid [[thread_position_in_threadgroup]],
                 ushort li [[thread_index_in_threadgroup]], uint2 tg [[threadgroup_position_in_grid]],
                 constant uint &pass [[buffer(0)]], device uint *out [[buffer(1)]], threadgroup uint *part [[threadgroup(0)]]) {
    uint tile = tg.y * %du + tg.x;
    part[li] = 0x10000u + (pass << 20) + (tile << 10) + li;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    out[tile * 1024u + li] = part[1023u - li];
    IB o; o.color = float4(0.0, 1.0, float(pass) / 255.0, 1.0);
    img.write(o, lid);
}
""" % ACROSS


def load_full():
    return exchanged("tile_load_full", FULL, 1, 4096, lambda q, k, li, g: [0x10000 + (q << 20) + (k << 10) + li],
                     "tile_local_full's exchange through 4 KiB of threadgroup memory", lambda q, g: codes(0, 255, q, 255))


FILL = IB_COLOR + """
kernel void @FN@(imageblock<IB, imageblock_layout_implicit> img, ushort2 lid [[thread_position_in_threadgroup]],
                 ushort li [[thread_index_in_threadgroup]], uint2 tg [[threadgroup_position_in_grid]],
                 constant uint &pass [[buffer(0)]], device uint4 *out [[buffer(1)]], threadgroup uint4 *part [[threadgroup(0)]]) {
    uint tile = tg.y * %du + tg.x;
    float4 was = img.read(lid).color;
    part[li] = uint4(li, tile, pass, uint(was.g * 255.0 + 0.5));
    threadgroup_barrier(mem_flags::mem_threadgroup);
    out[tile * 1024u + li] = part[1023u - li];
    IB o; o.color = float4(was.g, 1.0, float(pass) / 255.0, 1.0);
    img.write(o, lid);
}
""" % ACROSS
filled = dict(value=lambda q, k, li, g: [li, k, q, g], color=lambda q, g: codes(g, 255, q, 255))


def load_fill():
    return exchanged("tile_load_fill", FILL, 4, 16384, about="tile_local_fill's 16 KiB of threadgroup memory beside a "
                     "drawn colour, which it rewrites", **filled)


STEPS = """
struct IB { float4 color [[color(0)]]; };
kernel void @FN@(imageblock<IB, imageblock_layout_implicit> img, ushort2 lid [[thread_position_in_threadgroup]],
                 ushort li [[thread_index_in_threadgroup]], constant uint &k [[buffer(0)]],
                 threadgroup uint *part [[threadgroup(0)]]) {
    uint before = k == 0u ? li : part[li];
    threadgroup_barrier(mem_flags::mem_threadgroup);
    part[1023u - li] = before + 1u;             // the words turn round, one more each time
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (uint(lid.x + 3 * lid.y) % 20u != k) return;
    uint v = part[li];
    IB o; o.color = float4(float(v & 255u) / 255.0, float(v >> 8) / 255.0, img.read(lid).color.b, 1.0);
    img.write(o, lid);
}
"""


def load_steps():
    c = Case("tile_load_steps", "modern", "20 dispatches in one pass, a draw before each: threadgroup memory goes from one "
             "to the next, and each writes every 20th pixel and keeps the others", w=SIDE, h=SIDE)
    p, pos, draws = scene(c, FS_COLOR, 32)
    tp = tile(c, STEPS)
    t, img, steps = c.texture(FMT, w=SIDE, h=SIDE), Image(SIDE, SIDE, codes(0, 0, 0, 255)), []
    part = list(range(1024))
    for q in range(PASSES):
        blue = codes(0, 0, 10 * q + 5, 255)
        steps += [drawn(p, pos, draws[q], q, wire.set_bytes(wire.FRAGMENT, 0, f32(*blue))), wire.pipeline(tp),
                  wire.set_bytes(TILE_STAGE, 0, u32(q)), wire.threadgroup_memory(TILE_STAGE, 0, 4096), wire.dispatch_tile(32, 32)]
        for x, y, m in quarters(32, q):
            if m:
                ref.fill_rect(img, x, y, x + 32, y + 8 * m, lambda x, y: (*blue[:3], spun(x, y, q)))
        part = [v + 1 for v in reversed(part)]

        def wrote(x, y):
            v = part[y % 32 * 32 + x % 32]
            return (*codes(v & 255, v >> 8, 0, 255)[:2], img[x, y][2], 1.0) if (x % 32 + 3 * (y % 32)) % 20 == q else img[x, y]
        ref.fill_rect(img, 0, 0, SIDE, SIDE, wrote)
    c.commit(target_pass(t, SIDE, SIDE, clear=codes(0, 0, 0, 255), tile_size=(32, 32), threadgroup_memory_length=4096),
             steps, wire.end())
    c.check("color", t, FMT, img)
    return c


TURN = IB_COLOR + """
kernel void @FN@(imageblock<IB, imageblock_layout_implicit> img, ushort2 lid [[thread_position_in_threadgroup]],
                 ushort li [[thread_index_in_threadgroup]], threadgroup uint *part [[threadgroup(0)]]) {
    uint4 v = uint4(img.read(lid).color * 255.0 + 0.5);
    part[li] = v.r | v.g << 8 | v.b << 16;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    uint w = part[1023u - li];                  // the pixels of a tile turn round, one more red each time
    IB o; o.color = float4(float((w + 1u) & 255u), float(w >> 8 & 255u), float(w >> 16 & 255u), 255.0) / 255.0;
    img.write(o, lid);
}
"""
KEPT = """
kernel void @FN@(ushort li [[thread_index_in_threadgroup]], uint2 tg [[threadgroup_position_in_grid]],
                 device uint *out [[buffer(1)]], threadgroup uint *part [[threadgroup(0)]]) {
    uint w = part[1023u - li];                  // what the last dispatch left
    threadgroup_barrier(mem_flags::mem_threadgroup);
    part[li] = w + 1u;
    out[(tg.y * %du + tg.x) * 1024u + li] = w;
}
""" % ACROSS
MARK = IB_COLOR + """
kernel void @FN@(imageblock<IB, imageblock_layout_implicit> img, ushort2 lid [[thread_position_in_threadgroup]],
                 ushort li [[thread_index_in_threadgroup]], uint2 tg [[threadgroup_position_in_grid]],
                 constant uint &k [[buffer(0)]], threadgroup uint *part [[threadgroup(1)]]) {
    part[li] = k * 11u + tg.y * %du + tg.x;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    uint w = part[1023u - li];
    if ((uint(lid.x) + 3u * uint(lid.y) + k) %% 5u != 0u) return;
    IB o; o.color = float4(float(w & 255u), float(li >> 2), float(k), 255.0) / 255.0;
    img.write(o, lid);
}
""" % ACROSS


def pixels(q, clear, color):
    """Pass q's drawn pixels as [red, green, blue codes] by tile and thread."""
    return [[list(color if li // 32 < 8 * m else clear) for li in range(1024)] for _, _, m in quarters(32, q)]


def turn(px):
    """TURN on every tile; what it leaves in its threadgroup memory."""
    part = [[r | g << 8 | b << 16 for r, g, b in tile] for tile in px]
    px[:] = [[[(r + 1) & 255, g, b] for r, g, b in reversed(tile)] for tile in px]
    return part


def picture(px):
    img = Image(SIDE, SIDE, None)
    ref.fill_rect(img, 0, 0, SIDE, SIDE, lambda x, y: codes(*px[y // 32 * ACROSS + x // 32][y % 32 * 32 + x % 32], 255))
    return img


def load_back():
    # T reads and writes the colours, K neither, M writes some and reads none: frames of three kinds take turns.
    order, passes, clear = "KTTMTKMTTKTMMTKKTMTK", 2, (0, 51, 7)
    c = Case("tile_load_back", "modern", "20 dispatches in one pass with nothing between them: one turns the tile's "
             "colours round, one writes every fifth pixel, one stores the threadgroup memory they left", w=SIDE, h=SIDE)
    p, pos, draws = scene(c, FS_COLOR, 32)
    pipelines = {name: tile(c, source) for name, source in (("T", TURN), ("K", KEPT), ("M", MARK))}
    size, stores = 4 * SIDE * SIDE, order.count("K")
    out = c.buffer(pack("<I", GUARD) * (size // 4 * stores * passes))
    want, cmds, images = [], [], []
    for q in range(passes):
        color, t = (30, 100 + q, 200), c.texture(FMT, w=SIDE, h=SIDE)
        cmds += [target_pass(t, SIDE, SIDE, clear=codes(*clear, 255), tile_size=(32, 32), threadgroup_memory_length=8192),
                 drawn(p, pos, draws[q], q, wire.set_bytes(wire.FRAGMENT, 0, f32(*codes(*color, 255)))),
                 wire.threadgroup_memory(TILE_STAGE, 0, 4096), wire.threadgroup_memory(TILE_STAGE, 1, 4096, 4096)]
        px, part = pixels(q, clear, color), [[0] * 1024 for _ in range(ACROSS * ACROSS)]
        for k, name in enumerate(order):
            cmds += [wire.pipeline(pipelines[name]), wire.set_bytes(TILE_STAGE, 0, u32(k)),
                     wire.buffer(TILE_STAGE, 1, out, 4 * len(want)) if name == "K" else [], wire.dispatch_tile(32, 32)]
            if name == "T":
                part = turn(px)
            elif name == "K":
                stored = [tile[::-1] for tile in part]
                want += [w for tile in stored for w in tile]
                part = [[w + 1 for w in tile] for tile in stored]
            else:
                for n, tile_px in enumerate(px):
                    for li in range(1024):
                        if (li % 32 + 3 * (li // 32) + k) % 5 == 0:
                            tile_px[li] = [(k * 11 + n) & 255, li >> 2, k]
        cmds.append(wire.end())
        images.append((t, picture(px)))
    c.commit(cmds)
    for q, (t, img) in enumerate(images):
        c.check(f"color{q}", t, FMT, img)
    c.check_buffer("kept", out, 0, pack(f"<{len(want)}I", *want), WORDS)
    return c


# The first pass of a command buffer takes so much longer that the next one is committed while it runs.
SLOW = 256


def load_inflight():
    c = Case("tile_load_inflight", "modern", "tile_load_fill's 20 passes in four command buffers, two at a time committed "
             "before the first wait: each has its own textures and buffer, so they may run at once", w=SIDE, h=SIDE)
    p, pos, draws = scene(c, FS_COLOR, 32)
    tp, size = tile(c, FILL), 16 * SIDE * SIDE
    outs = [c.buffer(pack("<I", GUARD) * (size // 4 * 5)) for _ in range(4)]
    targets = [c.texture(FMT, w=SIDE, h=SIDE) for _ in range(PASSES)]
    buffers = [[exchange_pass(q, targets[q], p, pos, draws, tp, 16384, (outs[n], size * (q % 5)), 1 if q % 5 else SLOW)
                for q in range(5 * n, 5 * n + 5)] for n in range(4)]
    c.commit_together(buffers[:2], timed="first")
    c.commit_together(buffers[2:], timed="second")
    want = exchange_checks(c, targets, **filled)
    each = len(want) // 4
    for n, out in enumerate(outs):
        c.check_buffer(f"exchanged{n}", out, 0, pack(f"<{each}I", *want[each * n:each * (n + 1)]), WORDS)
    return c


def load_chain():
    count, clear = 5, (0, 51, 7)
    c = Case("tile_load_chain", "modern", "two command buffers committed before the first wait, twice: the second loads "
             "the textures the first wrote, and every pass turns the colours of its tiles round", w=SIDE, h=SIDE)
    p, pos, draws = scene(c, FS_COLOR, 32)
    tp = tile(c, TURN)
    targets = [c.texture(FMT, w=SIDE, h=SIDE) for _ in range(count)]
    colors = [(30 * q, 100 + q, 200 - q) for q in range(count)]

    def buffer(first):
        return [[target_pass(t, SIDE, SIDE, clear=codes(*clear, 255), load=wire.CLEAR if first else wire.LOAD,
                             tile_size=(32, 32), threadgroup_memory_length=4096),
                 drawn(p, pos, draws[q], q, wire.set_bytes(wire.FRAGMENT, 0, f32(*codes(*colors[q], 255))),
                       1 if q else SLOW) if first else [],
                 wire.pipeline(tp), wire.threadgroup_memory(TILE_STAGE, 0, 4096), wire.dispatch_tile(32, 32), wire.end()]
                for q, t in enumerate(targets)]
    c.commit_together([buffer(True), buffer(False)], timed="first")
    c.commit_together([buffer(False)] * 2, timed="second")
    for q, t in enumerate(targets):
        px = pixels(q, clear, colors[q])
        for _ in range(4):
            turn(px)
        c.check(f"color{q}", t, FMT, picture(px))
    return c


CASES = [load_average, load_maximum, load_sum, load_barrier, load_full, load_fill, load_steps, load_back, load_inflight,
         load_chain]
