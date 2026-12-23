"""Occlusion queries (`visibilityResultBuffer`, `setVisibilityResultMode:offset:`). Each buffer starts as 0xcc bytes, what
an app's own buffer holds from the frame before: an offset a mode took is always written, every other word keeps them.

  visibility_counts       exact counts, of no draw, of several, past the depth test and a discard, and of both modes
  visibility_many         300 offsets in one pass, more than one query pool holds
  visibility_msaa_4x      samples, not pixels
  visibility_passes       several passes into one buffer, which the same command buffer then copies on the GPU
  visibility_tiles        a pass that a tile function splits
  visibility_adds         one offset counted by several queries: set again in the pass, and around a barrier
  visibility_accumulate   a pass that adds to what the buffer holds, in its low 32 bits, and ORs a boolean into it
  visibility_parallel     the encoders of a parallel encoder, which come as passes that go on from each other"""
from struct import pack

from cases.common import *  # noqa: F401,F403
from cases.depth import _depth_att
from cases.tile_kernel import tile
from formats import DEPTH
from wire import VIS_BOOLEAN, VIS_COUNTING, VIS_OFF

FMT = "BGRA8Unorm"
OLD = 0xcccccccccccccccc

FS_CHECKER = """
fragment float4 @FN@(float4 p [[position]], constant float4 &c [[buffer(0)]]) {
    if (((uint(p.x) ^ uint(p.y)) & 1u) != 0u) discard_fragment();
    return c;
}
"""
FS_WRITES = """
fragment float4 @FN@(float4 p [[position]], constant float4 &c [[buffer(0)]], device atomic_uint *n [[buffer(1)]]) {
    atomic_fetch_add_explicit(n, 1u, memory_order_relaxed);
    return c;
}
"""
TS_KEEP = """
struct IB { float4 color [[color(0)]]; };
kernel void @FN@(imageblock<IB, imageblock_layout_implicit> img, ushort2 lid [[thread_position_in_threadgroup]]) {
    IB v = img.read(lid);
    v.color.g = 1.0;
    img.write(v, lid);
}
"""


def results(c, words):
    return c.buffer(pack("<Q", OLD) * words)


def check_words(c, label, buf, want):
    c.check_buffer(label, buf, 0, pack(f"<{len(want)}Q", *want), wire.spec(wire.UNSIGNED, 4, 4, 256))


def counts():
    c = Case("visibility_counts", "modern", "counting and boolean queries at offsets out of order: whole and scissored "
             "draws, two draws in one, none, the depth test, a discard, draws between with no query, the same offset set twice "
             "in a row; the words between keep their bytes")
    t, dt = c.texture(FMT), c.texture("Depth32Float")
    depth = DEPTH["Depth32Float"]
    q = Quads(c, [FMT], depth=depth)
    less, always = c.depth_stencil("Less", False), c.depth_stencil("Always", True)
    checker = c.pipeline(q.vs, c.function(FS_CHECKER, "fragment"), [FMT], depth=depth)
    near = q.rect(0, 0, 32, 64, PALETTE[0], z=0.25)
    full = q.rect(0, 0, 64, 64, PALETTE[1], z=0.5)
    ten = q.rect(0, 0, 10, 10, PALETTE[2], z=0.1)
    part = q.rect(40, 8, 47, 11, PALETTE[3], z=0.1)
    one = q.rect(63, 63, 64, 64, PALETTE[4], z=0.1)
    vis = results(c, 12)
    on = lambda at, mode=VIS_COUNTING: wire.visibility(mode, 8 * at)
    c.commit(wire.visibility_buffer(vis), target_pass(t, 64, 64, depth=_depth_att(dt, 1.0)), q.bind(),
             wire.dss(always), on(0), q.draw(near),                  # 0: 2048
             wire.dss(less), on(5), q.draw(full),                    # 5: 2048, the half not behind it
             on(1), q.draw(ten), q.draw(part),                       # 1: 100 + 21
             on(3),                                                  # 3: no draw, 0
             on(4, VIS_BOOLEAN), q.draw(one),                        # 4: 1 in either way of writing a boolean
             on(6, VIS_BOOLEAN), wire.scissor(0, 0, 1, 1), q.draw(one), wire.scissor(0, 0, 64, 64),  # 6: 0
             wire.visibility(VIS_OFF), q.draw(full),
             on(8), q.draw(one), on(8), q.draw(ten),                 # 8: 101, set twice in a row
             on(9), wire.pipeline(checker), q.draw(ten),             # 9: 50
             on(10), wire.end())                                     # 10: the pass ends in it, 0
    check_words(c, "counts", vis, [2048, 121, OLD, 0, 1, 2048, 0, OLD, 101, 50, 0, OLD])
    return c


def many():
    c = Case("visibility_many", "modern", "300 counting queries at offsets one after the other, the k-th over k+1 pixels")
    t = c.texture(FMT)
    q = Quads(c, [FMT])
    hs = [q.rect(0, 0, 64, 64, PALETTE[k % 6]) for k in range(6)]
    vis = results(c, 304)
    cmds = [wire.visibility_buffer(vis), target_pass(t, 64, 64), q.bind()]
    want = []
    for k in range(300):
        w, h = k % 60 + 1, k // 60 + 1
        cmds += [wire.visibility(VIS_COUNTING, 8 * k), wire.scissor(1, 2, w, h), q.draw(hs[k % 6])]
        want.append(w * h)
    c.commit(cmds, wire.end())
    check_words(c, "counts", vis, want + [OLD] * 4)
    return c


def msaa():
    c = Case("visibility_msaa_4x", "modern", "4 samples: whole pixels count 4 each, half-covered ones their samples, and a "
             "depth test per sample")
    ms, rt, dt = c.texture(FMT, samples=4), c.texture(FMT), c.texture("Depth32Float", samples=4)
    q = Quads(c, [FMT], depth=DEPTH["Depth32Float"], samples=4)
    always, less = c.depth_stencil("Always", True), c.depth_stencil("Less", False)
    block = q.rect(8, 8, 24, 24, PALETTE[0], z=0.3)
    # Of the 4 standard sample places (x at 6, 14, 2 and 10 sixteenths) two are left of the pixel's middle.
    half = q.rect(32, 0, 40.5, 10, PALETTE[1], z=0.5)
    full = q.rect(0, 0, 64, 64, PALETTE[2], z=0.5)
    vis = results(c, 4)
    on = lambda at: wire.visibility(VIS_COUNTING, 8 * at)
    c.commit(wire.visibility_buffer(vis),
             wire.render_pass([Attachment(ms, clear=CLEAR, store=wire.RESOLVE, resolve=rt)], 64, 64,
                              depth=_depth_att(dt, 1.0), samples=4), q.bind(),
             wire.dss(always), on(0), q.draw(block), wire.dss(less), on(1), q.draw(half), on(2), q.draw(full), wire.end())
    check_words(c, "counts", vis, [4 * 256, 4 * 80 + 2 * 10, 4 * (4096 - 256), OLD])
    return c


def passes():
    c = Case("visibility_passes", "modern", "three passes of one command buffer and one of the next into one buffer: other "
             "offsets are kept, an offset taken again is replaced; copies on the GPU between them see each state")
    a, b = c.texture(FMT), c.texture(FMT)
    q = Quads(c, [FMT])
    full, ten = q.rect(0, 0, 64, 64, PALETTE[0]), q.rect(3, 3, 13, 13, PALETTE[1])
    vis, first, second = results(c, 4), results(c, 4), results(c, 4)
    on = lambda at: wire.visibility(VIS_COUNTING, 8 * at)
    begin = lambda t: [wire.visibility_buffer(vis), target_pass(t, 64, 64), q.bind()]
    c.commit(begin(a), on(0), q.draw(full), wire.end(),
             begin(b), on(1), q.draw(ten), wire.end(),
             wire.copy_buffer(vis, 0, first, 0, 32),
             begin(a), on(0), wire.end(),                            # no draw: 0 in place of 4096
             wire.copy_buffer(vis, 0, second, 0, 32))
    c.commit(target_pass(b, 64, 64), q.bind(), q.draw(full), wire.end(),   # a pass with no buffer writes none
             begin(b), on(2), q.draw(ten), q.draw(ten), wire.end())
    check_words(c, "first", first, [4096, 100, OLD, OLD])
    check_words(c, "second", second, [0, 100, OLD, OLD])
    check_words(c, "last", vis, [0, 100, 200, OLD])
    return c


def tiles():
    c = Case("visibility_tiles", "modern", "a pass a tile function splits: a query that ends before it, one that begins "
             "after it, and one around it, which counts the draws on both sides and nothing of the tile function")
    t = c.texture(FMT)
    q = Quads(c, [FMT])
    keep = tile(c, TS_KEEP)
    full, ten = q.rect(0, 0, 64, 64, PALETTE[0]), q.rect(0, 0, 10, 10, PALETTE[2])
    vis = results(c, 6)
    on = lambda at: wire.visibility(VIS_COUNTING, 8 * at)
    run = [wire.pipeline(keep), wire.dispatch_tile(32, 32)]
    c.commit(wire.visibility_buffer(vis), target_pass(t, 64, 64, tile_size=(32, 32)), q.bind(),
             on(0), q.draw(full), wire.visibility(VIS_OFF), run,
             q.bind(), on(1), q.draw(ten), wire.visibility(VIS_OFF), run,
             q.bind(), on(2), q.draw(ten), run, q.bind(), q.draw(ten),
             on(3), q.draw(ten), wire.end())
    check_words(c, "counts", vis, [4096, 100, 200, 100, OLD, OLD])
    img = Image(64, 64, (1.0, 1.0, 0.0, 1.0))
    ref.fill_rect(img, 0, 0, 10, 10, PALETTE[2])
    c.check("color", t, FMT, img)
    return c


def adds():
    c = Case("visibility_adds", "modern", "an offset set again later in the pass, in both modes and with no draw, and a "
             "barrier after a draw that wrote memory: the draws of one offset add up, and each is drawn once")
    t = c.texture(FMT)
    q = Quads(c, [FMT])
    writes = c.pipeline(q.vs, c.function(FS_WRITES, "fragment"), [FMT])
    full, ten = q.rect(0, 0, 64, 64, PALETTE[0]), q.rect(0, 0, 10, 10, PALETTE[2])
    vis, n = results(c, 8), c.buffer(bytes(16))
    on = lambda at, mode=VIS_COUNTING: wire.visibility(mode, 8 * at)
    c.commit(wire.visibility_buffer(vis), target_pass(t, 64, 64), q.bind(),
             on(0), q.draw(ten), on(1), q.draw(full), on(0), q.draw(ten),          # 0: 100 + 100
             on(2), q.draw(ten),
             on(3), wire.pipeline(writes), wire.buffer(FRAGMENT, 1, n), q.draw(ten),
             wire.re_barrier(wire.RS_FRAGMENT, wire.RS_FRAGMENT), q.draw(ten),     # 3: 100 on each side of the barrier
             on(4), q.draw(full),
             on(1), wire.visibility(VIS_OFF), q.draw(full),                        # 1: again with no draw, 4096 still
             on(5, VIS_BOOLEAN), on(5, VIS_BOOLEAN),                               # 5: none
             on(6), on(5, VIS_BOOLEAN), on(6), q.draw(ten), wire.end())            # 6: none, then 100
    check_words(c, "counts", vis, [200, 4096, 100, 200, 4096, 0, 100, OLD])
    c.check_buffer("draws", n, 0, pack("<4I", 200 + 4096 + 4096 + 100, 0, 0, 0), wire.spec(wire.UNSIGNED, 4, 4, 16))
    return c


# What an Apple M3 Max does (metal2vulkan's visibility-accumulate capture, macOS 27.0.1): a count adds to the word's low
# 32 bits and wraps there, a boolean ORs 1, and a mode with no draw leaves the word.
def accumulate():
    c = Case("visibility_accumulate", "modern", "two passes that accumulate: counts add to the low 32 bits of what the "
             "buffer holds, a boolean ORs 1 into it, a mode with no draw leaves it, and a pass that resets replaces it")
    t = c.texture(FMT)
    q = Quads(c, [FMT])
    ten = q.rect(0, 0, 10, 10, PALETTE[2])
    high = 0xffffffff << 32
    vis = c.buffer(pack("<8Q", 0, 7, high | 0xfffffff0, 2, 2, 9, 9, OLD))
    on = lambda at, mode=VIS_COUNTING: wire.visibility(mode, 8 * at)
    for _ in range(2):
        c.commit(wire.visibility_buffer(vis, accumulate=True), target_pass(t, 64, 64), q.bind(),
                 on(0), q.draw(ten), on(1), q.draw(ten), on(2), q.draw(ten),
                 on(3, VIS_BOOLEAN), q.draw(ten),
                 on(4, VIS_BOOLEAN), on(5), on(1), q.draw(ten), wire.end())        # 1: twice in each pass
    c.commit(wire.visibility_buffer(vis), target_pass(t, 64, 64), q.bind(), on(6), q.draw(ten), wire.end())
    check_words(c, "words", vis, [200, 407, high | (0xfffffff0 + 200) % 2**32, 3, 2, 9, 100, OLD])
    return c


def parallel():
    c = Case("visibility_parallel", "modern", "passes that go on from each other, as a parallel encoder's encoders do, add "
             "up at an offset two of them set; the pass after them that does not go on replaces it")
    t = c.texture(FMT)
    q = Quads(c, [FMT])
    full, ten = q.rect(0, 0, 64, 64, PALETTE[0]), q.rect(0, 0, 10, 10, PALETTE[2])
    vis, first = results(c, 6), results(c, 6)
    on = lambda at: wire.visibility(VIS_COUNTING, 8 * at)
    begin = lambda goes_on: [wire.visibility_buffer(vis, goes_on=goes_on), target_pass(t, 64, 64), q.bind()]
    c.commit(begin(False), on(0), q.draw(ten), on(1), q.draw(ten), on(4), q.draw(ten), wire.end(),
             begin(True), on(0), on(1), q.draw(ten), on(2), q.draw(full), wire.end(),   # 0: with no draw, 100 still
             target_pass(t, 64, 64), q.bind(), q.draw(full), wire.end(),                # one that counts nothing
             begin(True), on(2), q.draw(ten), on(3), q.draw(ten), wire.end(),
             wire.copy_buffer(vis, 0, first, 0, 48),
             begin(False), on(1), q.draw(ten), wire.end())
    check_words(c, "first", first, [100, 200, 4196, 100, 100, OLD])
    check_words(c, "last", vis, [100, 100, 4196, 100, 100, OLD])
    return c


CASES = [counts, many, msaa, passes, tiles, adds, accumulate, parallel]
