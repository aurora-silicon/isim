"""How a render pass may end, and that its attachments then hold what Metal requires (`tile.md`).

A tile function that waits for its tile runs as a kernel between two renderings. One that writes no imageblock member
leaves the second of them without a draw where nothing follows it. Each case here is one way to end a pass, once alone
and then in 20 passes of different content behind fragments that finish at very different times. The letters are the
pass's commands after its first draw:

  K  a tile function without an imageblock: threads exchange a word through threadgroup memory and store it
  R  one that reads the colours, exchanges and stores them, and writes none
  T  one that turns the colours of its tile round           M  one that writes every fifth pixel and reads none
  D  a draw           X  a draw wholly outside the view
  r, t  as R and T, but no thread waits for another and each keeps to its own pixel

thread_index_in_threadgroup need not count along the rows in a function without threadgroup memory (it does not on an
M5), so r places its words by thread_position_in_threadgroup.

Every tile function writes the threadgroup memory it reads, so nothing rests on what a pass finds there."""
from struct import pack

from cases.common import *  # noqa: F401,F403
from cases.modern_tile_dispatch import FMT, FS_IB_SET, IB_N, codes
from cases.tile_load import FS_COLOR, FS_WORD, GUARD, IB_COLOR, PASSES, SIDE, WORDS, drawn, quarters, scene, spun, tile
import case as C
import ref
import wire
from wire import TILE_STAGE

ARGUMENTS = """ushort2 lid [[thread_position_in_threadgroup]], ushort li [[thread_index_in_threadgroup]],
                 uint2 tg [[threadgroup_position_in_grid]], constant uint2 &at [[buffer(0)]]"""
IMAGE = "imageblock<IB, imageblock_layout_implicit> img, "


def sources(side):
    n, tiles = side * side, f"(tg.y * {SIDE // side}u + tg.x)"
    word = f"0x10000u + (at.y << 25) + (at.x << 20) + ({tiles} << 10) + li"
    packed = "uint4 v = uint4(img.read(lid).color * 255.0 + 0.5);\n    part[li] = v.r | v.g << 8 | v.b << 16 | v.a << 24;"
    meet = f"threadgroup_barrier(mem_flags::mem_threadgroup);\n    uint w = part[{n - 1}u - li];"
    store = f"out[{tiles} * {n}u + li] = w;"
    buffer, memory = "device uint *out [[buffer(1)]]", "threadgroup uint *part [[threadgroup(0)]]"
    return dict(
        K=f"""
kernel void @FN@({ARGUMENTS}, {buffer}, {memory}) {{
    part[li] = {word};
    {meet}
    {store}
}}
""", R=IB_COLOR + f"""
kernel void @FN@({IMAGE}{ARGUMENTS}, {buffer}, {memory}) {{
    {packed}
    {meet}
    {store}
}}
""", T=IB_COLOR + f"""
kernel void @FN@({IMAGE}{ARGUMENTS}, {memory}) {{
    {packed}
    {meet}
    IB o; o.color = float4(float((w + 1u + at.x) & 255u), float(w >> 8 & 255u), float(w >> 16 & 255u), 255.0) / 255.0;
    img.write(o, lid);
}}
""", M=IB_COLOR + f"""
kernel void @FN@({IMAGE}{ARGUMENTS}, threadgroup uint *part [[threadgroup(1)]]) {{
    part[li] = {word};
    {meet}
    if ((uint(lid.x) + 3u * uint(lid.y) + at.y) % 5u != 0u) return;
    IB o; o.color = float4(float(w & 255u), float(w >> 10 & 63u), float(at.y), 255.0) / 255.0;
    img.write(o, lid);
}}
""", r=IB_COLOR + f"""
kernel void @FN@({IMAGE}{ARGUMENTS}, {buffer}) {{
    uint4 v = uint4(img.read(lid).color * 255.0 + 0.5);
    uint w = v.r | v.g << 8 | v.b << 16 | v.a << 24;
    out[{tiles} * {n}u + uint(lid.y) * {side}u + lid.x] = w;
}}
""", t=IB_COLOR + f"""
kernel void @FN@({IMAGE}{ARGUMENTS}) {{
    uint4 v = uint4(img.read(lid).color * 255.0 + 0.5);
    IB o; o.color = float4(float((v.r + 1u + at.x) & 255u), float(v.g), float(v.b), 255.0) / 255.0;
    img.write(o, lid);
}}
""", W=IB_N + f"""
kernel void @FN@(imageblock<IB, imageblock_layout_explicit> img, {ARGUMENTS}, {buffer}, {memory}) {{
    part[li] = img.data(lid)->n;
    {meet}
    {store}
}}
""")


class Pass:
    """A pass's expected colours, by tile and thread as [red, green, blue, alpha codes]; `q` None: alone. No two passes
    clear or draw the same colour."""

    def __init__(self, side, q):
        self.side, self.q, self.number = side, q or 0, 0 if q is None else q + 1
        self.busy = q is not None
        self.clear = (0, 51, 7 + self.number)
        self.px = [[[*self.clear, 255] for _ in range(side * side)] for _ in range((SIDE // side) ** 2)]

    def place(self, n, li):
        across = SIDE // self.side
        return n % across * self.side + li % self.side, n // across * self.side + li // self.side

    def draw(self, cover, color):
        for n, (_, _, m) in enumerate(quarters(self.side, cover)):
            for li in range(self.side * self.side // 4 * m):
                self.px[n][li] = [*color, 255 if not self.busy or spun(*self.place(n, li), self.q) else 0]

    def words(self, k):
        return [[0x10000 + (self.number << 25) + (k << 20) + (n << 10) + li for li in range(self.side ** 2)][::-1]
                for n in range(len(self.px))]

    def colours(self):
        return [[r | g << 8 | b << 16 | a << 24 for r, g, b, a in reversed(tile)] for tile in self.px]

    def dispatch(self, letter, k):
        """The words the function stores, or None."""
        if letter == "K":
            return self.words(k)
        if letter == "R":
            return self.colours()
        if letter == "r":
            return [words[::-1] for words in self.colours()]
        if letter in "Tt":
            turn = reversed if letter == "T" else iter
            self.px = [[[(r + 1 + k) & 255, g, b, 255] for r, g, b, _ in turn(tile)] for tile in self.px]
        else:
            for tile, words in zip(self.px, self.words(k)):
                for li, w in enumerate(words):
                    if (li % self.side + 3 * (li // self.side) + self.number) % 5 == 0:
                        tile[li] = [w & 255, w >> 10 & 63, self.number, 255]
        return None

    def image(self):
        img = Image(SIDE, SIDE, None)
        for n, tile_px in enumerate(self.px):
            for li, px in enumerate(tile_px):
                img[self.place(n, li)] = codes(*px)
        return img


def color(q, k=0):
    return (30 + 40 * k, 100 + (-1 if q is None else q), 200 - 9 * (q or 0))


def ending(name, letters, about, side=32, first=True):
    c = Case(f"tile_end_{name}", "modern", about, w=SIDE, h=SIDE)
    slow, pos, draws = scene(c, FS_COLOR, side)
    plain = c.pipeline(c.function(C.VS_POS, "vertex"), c.function(C.FS_CONST, "fragment"), [FMT])
    outside = c.buffer(C.clip_positions(ref.rect_tris(2 * SIDE, 0, 3 * SIDE, SIDE), SIDE, SIDE))
    source, n = sources(side), 4 * side * side
    pipelines = {letter: tile(c, source[letter]) for letter in "KRTM" if letter in letters}
    stores = sum(letter in "KR" for letter in letters)
    for label, passes in (("alone", [None]), ("busy", list(range(PASSES)))):
        out = c.buffer(pack("<I", GUARD) * (SIDE * SIDE * stores * len(passes))) if stores else None
        want, cmds, images = [], [], []
        for q in passes:
            model, t = Pass(side, q), c.texture(FMT, w=SIDE, h=SIDE)

            def draw(cover, rgb):
                value = wire.set_bytes(wire.FRAGMENT, 0, f32(*codes(*rgb, 255)))
                model.draw(cover, rgb)
                return drawn(plain if q is None else slow, pos, draws[cover], q or 0, value)
            cmds += [target_pass(t, SIDE, SIDE, clear=codes(*model.clear, 255), tile_size=(side, side),
                                 threadgroup_memory_length=2 * n),
                     draw(model.q, color(q)) if first else [],
                     wire.threadgroup_memory(TILE_STAGE, 0, n), wire.threadgroup_memory(TILE_STAGE, 1, n, n)]
            for k, letter in enumerate(letters):
                if letter == "D":
                    cmds += draw((model.q + 1) % PASSES, color(q, k + 1))
                elif letter == "X":
                    cmds += drawn(plain, outside, (0, 6), 0, wire.set_bytes(wire.FRAGMENT, 0, f32(1.0, 1.0, 1.0, 1.0)))
                else:
                    cmds += [wire.pipeline(pipelines[letter]), wire.set_bytes(TILE_STAGE, 0, u32(k, model.number)),
                             wire.buffer(TILE_STAGE, 1, out, 4 * len(want)) if letter in "KR" else [],
                             wire.dispatch_tile(side, side)]
                    want += [w for words in model.dispatch(letter, k) or [] for w in words]
            cmds.append(wire.end())
            images.append((t, model.image()))
        c.commit(cmds)
        for q, (t, img) in enumerate(images):
            c.check(f"{label}_color{q}", t, FMT, img)
        if stores:
            c.check_buffer(f"{label}_words", out, 0, pack(f"<{len(want)}I", *want), WORDS)
    return c


def word(name, letters, about):
    """The private imageblock word: only where a draw wrote it is it anything Metal defines. No function of `letters`
    names it, so the last one finds what the draw left."""
    side, n, area = 32, 4096, SIDE * SIDE
    c = Case(f"tile_end_{name}", "modern", about, w=SIDE, h=SIDE)
    slow, pos, draws = scene(c, FS_WORD, side)
    plain = c.pipeline(c.function(C.VS_POS, "vertex"), c.function(FS_IB_SET, "fragment"), [FMT])
    tp, others = tile(c, sources(side)["W"]), {letter: tile(c, sources(side)[letter]) for letter in letters}
    stores = sum(letter in "Kr" for letter in letters)
    for label, passes in (("alone", [None]), ("busy", list(range(PASSES)))):
        out = c.buffer(pack("<I", GUARD) * (area * len(passes)))
        more = c.buffer(pack("<I", GUARD) * (area * len(passes) * stores)) if stores else None
        want, care, cmds, images, seen = [], [], [], [], []
        for at, q in enumerate(passes):
            model, t, cover = Pass(side, q), c.texture(FMT, w=SIDE, h=SIDE), quarters(side, q or 0)
            value = 77 if q is None else 1000003 * (q + 1) & ~255 | 51 + q
            # FS_IB_SET shows the word as red, FS_WORD its low byte as green.
            model.draw(model.q, (77, 0, 0) if q is None else (0, 51 + q, 0))
            cmds += [target_pass(t, SIDE, SIDE, clear=codes(*model.clear, 255), tile_size=(side, side),
                                 imageblock_sample_length=8, threadgroup_memory_length=n),
                     drawn(plain if q is None else slow, pos, draws[model.q], model.q, wire.set_bytes(wire.FRAGMENT, 0, u32(value))),
                     wire.threadgroup_memory(TILE_STAGE, 0, n)]
            for k, letter in enumerate(letters):
                cmds += [wire.pipeline(others[letter]), wire.set_bytes(TILE_STAGE, 0, u32(k, model.number)),
                         wire.buffer(TILE_STAGE, 1, more, 4 * len(seen)) if letter in "Kr" else [],
                         wire.dispatch_tile(side, side)]
                seen += [w for words in model.dispatch(letter, k) or [] for w in words]
            cmds += [wire.pipeline(tp), wire.set_bytes(TILE_STAGE, 0, u32(0, model.number)),
                     wire.buffer(TILE_STAGE, 1, out, 4 * area * at), wire.dispatch_tile(side, side), wire.end()]
            for _, _, m in cover:
                care += [li < 8 * m * side for li in range(side * side)][::-1]
            want += [value] * area
            images.append((t, model.image()))
        c.commit(cmds)
        for q, (t, img) in enumerate(images):
            c.check(f"{label}_color{q}", t, FMT, img)
        c.check_buffer(f"{label}_words", out, 0, pack(f"<{len(want)}I", *want), wire.spec(wire.UNSIGNED, 4, 4, 256, care=True),
                       care=care)
        if stores:
            c.check_buffer(f"{label}_seen", more, 0, pack(f"<{len(seen)}I", *seen), WORDS)
    return c


def load_store():
    """No tile function: the colours stay through a pass that loads and stores them and draws nothing, or nothing seen."""
    c = Case("tile_end_load_store", "modern", "render passes with load and store actions, one without a draw and one with "
             "a draw wholly outside the view, after the pass that drew the colours", w=SIDE, h=SIDE)
    slow, pos, draws = scene(c, FS_COLOR, 32)
    plain = c.pipeline(c.function(C.VS_POS, "vertex"), c.function(C.FS_CONST, "fragment"), [FMT])
    outside = c.buffer(C.clip_positions(ref.rect_tris(2 * SIDE, 0, 3 * SIDE, SIDE), SIDE, SIDE))
    white = wire.set_bytes(wire.FRAGMENT, 0, f32(1.0, 1.0, 1.0, 1.0))
    for label, passes in (("alone", [None]), ("busy", list(range(PASSES)))):
        cmds, images = [], []
        for q in passes:
            for k, kind in enumerate(("nothing", "outside")):
                model, t = Pass(32, q), c.texture(FMT, w=SIDE, h=SIDE)
                model.draw(model.q, color(q, k))
                cmds += [target_pass(t, SIDE, SIDE, clear=codes(*model.clear, 255)),
                         drawn(plain if q is None else slow, pos, draws[model.q], model.q,
                               wire.set_bytes(wire.FRAGMENT, 0, f32(*codes(*color(q, k), 255)))), wire.end(),
                         target_pass(t, SIDE, SIDE, load=wire.LOAD),
                         drawn(plain, outside, (0, 6), 0, white) if kind == "outside" else [], wire.end()]
                images.append((f"{label}_{kind}{q or 0}", t, model.image()))
        c.commit(cmds)
        for name, t, img in images:
            c.check(name, t, FMT, img)
    return c


def case_of(name, letters, about, more, kind=ending):
    def make():
        return kind(name, letters, about, **more)
    make.__name__ = name
    return make


CASES = [load_store] + [case_of(*shape) for shape in (
    ("draw", "KD", "a tile function without an imageblock, then a draw", {}),
    ("outside", "KX", "a tile function without an imageblock, then a draw wholly outside the view", {}),
    ("turn", "KT", "the last tile function reads and writes every pixel", {}),
    ("mark", "KM", "the last tile function writes some pixels and reads none", {}),
    ("read", "TR", "the last tile function reads the colours and writes none", {}),
    ("none", "TK", "the last tile function has no imageblock", {}),
    ("none_twice", "TKK", "the last two tile functions have no imageblock", {}),
    ("none_only", "K", "a draw, and a tile function without an imageblock as the only dispatch", {}),
    ("none_cleared", "K", "a cleared pass without a draw, whose only dispatch has no imageblock", dict(first=False)),
    ("none_16", "TK", "16x16 tiles: the last tile function has no imageblock", dict(side=16)),
    ("word", "", "a pass that ends in a tile function which reads the imageblock word, exchanges and stores it, and writes "
     "neither the word nor the colour", {}, word),
    ("word_beside", "tr", "the same after one tile function that changes the colours and one that stores them: neither "
     "names the word", {}, word),
    ("word_around", "TK", "the same after two tile functions that wait for their tile and do not name the word", {}, word))]
