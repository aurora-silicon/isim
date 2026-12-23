"""Tile functions that run as kernels between two passes (tile_air.py). CPU only.

airtext/ holds the AIR text Apple's front end makes of the functions. It is not in the tree: airtext/make_airtext.py makes
it with your own Metal toolchain, and the tests that read it are skipped without it. air_run.py runs it: each
function as it is, on tile memory with a threadgroup's barriers, and as its save, kernel and restore programs, and
every pixel, buffer and byte of threadgroup memory must come out the same."""
import json
import math
from pathlib import Path
import random
import re
from struct import pack, unpack_from
from tempfile import TemporaryDirectory
import unittest
from unittest import mock

import air_run
from air_run import CONSTANT, DEVICE, IMAGEBLOCK, THREADGROUP, Memory, Module, Thread, decode, encode
import tile
import tile_air
import tiles
from tile_air import EDGES, MATCHES, NO_SLOT, READS, RESTORES

TEXT = Path(__file__).resolve().with_name("airtext")
needs_text = unittest.skipUnless((TEXT / "plain.ll").is_file(), "no airtext/*.ll: run airtext/make_airtext.py")
ACCEPT = "ISR1 ISR2 01 03 10 11 12 13 14 20 21 30 31 38 39 L2 FZ FW TQ TQ3"
OLD = 0xAA          # what a frame holds before its first use


def source(name):
    """The AIR text alone, as metal prints it: not the Metal source on top."""
    return re.sub(r"\A(;.*\n)*\n", "", (TEXT / f"{name}.ll").read_text())


def shape(kind, x, y=0, z=0):
    n, s = air_run.lanes(kind)
    v = tuple(air_run.fit(s, i) for i in (x, y, z))
    return v[:n] if n else v[0]


# Attachment formats: channels, and what each keeps of a value (a pack function's name and its channels; "half").
KEEPS = {"RGBA8Unorm": (4, "unorm4x8", 4), "BGRA8Unorm": (4, "unorm4x8", 4), "BGRA8Unorm_sRGB": (4, "unorm4x8.srgb", 4),
         "RG8Snorm": (2, "snorm4x8", 4), "R8Unorm": (1, "unorm4x8", 4), "RGBA16Unorm": (4, "unorm2x16", 2),
         "RG16Snorm": (2, "snorm2x16", 2), "RGB10A2Unorm": (4, "unorm.rgb10a2", 4),
         "RGBA16Float": (4, "half", 1), "R16Float": (1, "half", 1), "RGBA32Float": (4, None, 1), "RG32Uint": (2, None, 1)}


def cut(x):
    """The half next to x toward zero."""
    if math.isnan(x) or math.isinf(x):
        return x
    n = min(int(abs(x) / 2 ** (e := max(math.frexp(x)[1] - 11, -24))) * 2.0 ** e, 65504.0)
    return math.copysign(n, x)


def keep(name, kind, v, nearest=False):
    """What an attachment of format `name` gives back of the value `v` of type `kind`; `nearest`: a clear value, not cut
    to a half but rounded."""
    n, scalar = air_run.lanes(kind)
    v = list(v if n else (v,))
    channels, how, width = KEEPS[name]
    want, v = len(v), v[:channels]
    if how == "half":
        v = [air_run.fit("half", x) if nearest else cut(x) for x in v]
    elif how:
        v = [x for i in range(0, len(v), width) for x in air_run.unpack_value(
            how, air_run.pack_value(how, (v[i:i + width] + [0.0] * width)[:width]))][:len(v)]
    v = tuple(air_run.fit(scalar, x) for x in v + [0, 0, 0, 1][len(v):want])
    return v if n else v[0]


class Pass:
    """A render pass's tile memory: the colours and the explicit struct (kinds[None], its AIR type or its bytes) of
    whole tiles. Past the edge of the pass they hold `clear` ({colour: its four channels}) or zero, whatever is
    stored there."""

    def __init__(self, width, height, side, kinds, value=None, formats=None, clear=None):
        self.clear = clear or {}
        self.width, self.height, self.side, self.kinds, self.formats = width, height, side, kinds, formats or {}
        self.tiles = -(-width // side), -(-height // side)
        self.memory = {(rt, tx, ty): Memory(bytes(side * side * self.size(rt)), IMAGEBLOCK, f"colour {rt}")
                       for rt, kind in kinds.items() for tx in range(self.tiles[0]) for ty in range(self.tiles[1])}
        for y in range(height):
            for x in range(width):
                for rt, kind in kinds.items():
                    if rt is None and isinstance(kind, int):
                        memory, at = self.place(rt, x, y)
                        memory.data[at:at + kind] = value(rt, x, y, kind)
                        continue
                    n, s = air_run.lanes(kind)
                    v = [value(rt, x, y, i) for i in range(n or 1)]
                    v = tuple(air_run.fit(s, i) for i in v)
                    self.set(rt, x, y, self.kept(rt, v if n else v[0]))

        self.past_the_edge()

    def outside(self, x, y):
        return x >= self.width or y >= self.height

    def past_the_edge(self):
        for x, y in grid((self.tiles[0] * self.side, self.tiles[1] * self.side)):
            for rt, kind in self.kinds.items():
                if self.outside(x, y):
                    memory, at = self.place(rt, x, y)
                    data = bytes(self.size(rt))
                    if rt in self.clear:
                        n, s = air_run.lanes(kind)
                        v = tuple(air_run.fit("float" if s in ("half", "float") else s, c) for c in self.clear[rt])
                        v = keep(self.formats[rt], f"<4 x {'float' if s in ('half', 'float') else s}>", v, nearest=True)
                        v = tuple(air_run.fit(s, c) for c in v[:n or 1])
                        data = encode(kind, v if n else v[0])
                    memory.data[at:at + len(data)] = data

    def kept(self, rt, v):
        return keep(self.formats[rt], self.kinds[rt], v) if rt in self.formats else v

    def size(self, rt):
        kind = self.kinds[rt]
        return kind if isinstance(kind, int) else air_run.size_of(kind)

    def place(self, rt, x, y):
        s = self.side
        return self.memory[rt, x // s, y // s], (y % s * s + x % s) * self.size(rt)

    def set(self, rt, x, y, v):
        memory, at = self.place(rt, x, y)
        data = encode(self.kinds[rt], v)
        memory.data[at:at + len(data)] = data

    def pixels(self):
        out = {}
        for rt, kind in self.kinds.items():
            for y in range(self.height):
                for x in range(self.width):
                    memory, at = self.place(rt, x, y)
                    out[rt, x, y] = bytes(memory.data[at:at + self.size(rt)])
        return out

    def special(self, tx, ty):
        """The imageblock functions of a thread of tile (tx, ty)."""
        def at(rt, coord):
            if not all(0 <= c < self.side for c in coord):
                raise AssertionError(f"imageblock access at {coord}")
            return self.memory[rt, tx, ty], (coord[1] * self.side + coord[0]) * self.size(rt)

        def part(kind, rt, coord):
            # A private attachment of the struct's, behind the one colour (helpers only).
            memory, start = at(None, coord)
            width = air_run.size_of(kind)
            offset = 16 * (rt - 1)
            assert width == tiles.block_slots(self.size(None))[rt - 1], (kind, rt)
            return memory, start + offset

        def load(thread, kind, rt, coord, *_):
            if None in self.kinds and rt:
                return decode(kind, thread.load(part(kind, rt, coord), air_run.size_of(kind)))
            assert kind == self.kinds[rt], (kind, self.kinds[rt])
            return decode(kind, thread.load(at(rt, coord), air_run.size_of(kind)))

        def store(thread, kinds, v, rt, coord, *__):
            if None in self.kinds and rt:
                kind = {1: "i32"}.get(1 if isinstance(v, int) else 0) or f"<{len(v)} x i32>"
                return thread.store(part(kind, rt, coord), encode(kind, v))
            if not self.outside(tx * self.side + coord[0], ty * self.side + coord[1]):
                thread.store(at(rt, coord), encode(self.kinds[rt], self.kept(rt, v)))

        def data(thread, _, coord, *__):
            if self.outside(tx * self.side + coord[0], ty * self.side + coord[1]):
                return Memory(bytes(self.size(None)), IMAGEBLOCK, "past the edge", drops=True), 0
            return at(None, coord)
        return {"air.load.implicit_imageblock": load, "air.store.implicit_imageblock": store, "air.imageblock_data": data,
                "air.get_imageblock_width": lambda *_: self.side, "air.get_imageblock_height": lambda *_: self.side}


def values(module, slots, lid, tile, tiles, group, side):
    """A thread's arguments. `slots`: (address space, slot) -> Memory."""
    out = []
    for kind, (name, slot, space) in zip(module.main.kinds, module.arguments):
        name = name.removeprefix("air.")
        if name == "imageblock":
            out.append(None)
        elif name == "buffer":
            out.append((slots[THREADGROUP if space == 3 else 0, slot], 0))
        else:
            out.append(shape(kind, *{
                "thread_position_in_threadgroup": lambda: lid,
                "thread_index_in_threadgroup": lambda: (lid[1] * group[0] + lid[0],),
                "threadgroup_position_in_grid": lambda: tile,
                "threadgroups_per_grid": lambda: (*tiles, 1),
                "threads_per_threadgroup": lambda: (*group, 1),
                # A kernel must not ask for these two: its grid is one of threadgroups, not of pixels.
                "thread_position_in_grid": lambda: (tile[0] * side + lid[0], tile[1] * side + lid[1]),
                "threads_per_grid": lambda: (tiles[0] * side, tiles[1] * side, 1)}[name]()))
    return out


def grid(size):
    return [(x, y) for y in range(size[1]) for x in range(size[0])]


class Run:
    """The dispatches of one pass, with its threadgroup memory: `arguments` maps a slot to (bytes, offset)."""

    def __init__(self, target, buffers, memory=0, seed=1):
        self.target, self.buffers, self.seed = target, buffers, random.Random(seed)
        self.per_tile = memory
        n = target.tiles[0] * target.tiles[1]
        self.kept = [bytearray(memory) for _ in range(n)]           # threadgroup memory starts as zero
        self.saved = Memory(bytes([OLD]) * (memory * n), DEVICE, "threadgroup memory's buffer")
        self.dispatches = 0

    def order(self):
        tiles = grid(self.target.tiles)
        self.seed.shuffle(tiles)
        return tiles

    def original(self, text, group, arguments):
        module, t = Module(text), self.target
        for tx, ty in self.order():
            kept = self.kept[ty * t.tiles[0] + tx]
            slots = {(0, k): m for k, m in self.buffers.items()}
            slots |= {(THREADGROUP, k): Memory(kept[at:at + size], THREADGROUP, f"threadgroup argument {k}")
                      for k, (size, at) in arguments.items()}
            threads = [(Thread(i, t.special(tx, ty)), values(module, slots, lid, (tx, ty), t.tiles, group, t.side))
                       for i, lid in enumerate(grid(group))]
            module.threadgroup(threads, self.seed.random())
            for k, (size, at) in arguments.items():
                kept[at:at + size] = slots[THREADGROUP, k].data
        t.past_the_edge()

    def helper(self, text, words, frame, outside):
        module, t = Module(text), self.target
        slots = {(0, 0): words, (0, 1): frame}
        for tx, ty in self.order():
            threads = []
            for lid in grid((t.side, t.side)):
                # Threads past the pass, as at the edges of a quad, must change nothing.
                if outside or (tx * t.side + lid[0] < t.width and ty * t.side + lid[1] < t.height):
                    threads.append((Thread(len(threads), t.special(tx, ty)),
                                    values(module, slots, lid, (tx, ty), t.tiles, (t.side, t.side), t.side)))
            module.threadgroup(threads, self.seed.random())

    def split(self, text, name, group, arguments):
        t = self.target
        tile_, save, kernel, restore, (at_words, at_frame, at_memory) = tile_air.programs(text, name, t.formats)
        used = [k for k in tile_.memory]
        words = [t.side, t.side, *t.tiles, t.width, t.height, *group, self.per_tile, int(self.dispatches > 0)]
        for k in used:
            words += arguments[k]
        for rt in range(8) if tile_.edges else ():
            v = t.clear.get(rt, (0, 0, 0, 0))
            words += [unpack_from("<I", pack("<f" if isinstance(x, float) else "<i", x))[0] for x in v]
        words = Memory(pack(f"<{len(words)}I", *words), CONSTANT, "words")
        pixels = t.tiles[0] * t.tiles[1] * t.side ** 2
        frame = Memory(bytes([OLD]) * (pixels * tile_.pixel_bytes), DEVICE, "frame")
        self.helper(save, words, frame, outside=True)
        module = Module(kernel)
        own = {(0, at_words): words, (0, at_frame): frame}
        if at_memory != NO_SLOT:
            own[0, at_memory] = self.saved
        theirs = {(0, slot) for _, slot, space in Module(text).arguments if slot is not None and space != 3}
        assert not set(own) & theirs, "a slot of the function's own"
        for tx, ty in self.order():
            slots = own | {k: self.buffers[k[1]] for k in theirs}
            # A kernel's threadgroup memory starts as anything.
            slots |= {(THREADGROUP, k): Memory(b"\xcc" * size, THREADGROUP, f"threadgroup argument {k}")
                      for k, (size, _) in arguments.items()}
            threads = [(Thread(i), values(module, slots, lid, (tx, ty), t.tiles, group, None))
                       for i, lid in enumerate(grid(group))]
            module.threadgroup(threads, self.seed.random())
        if restore:
            self.helper(restore, words, frame, outside=True)
        self.dispatches += 1
        return tile_


def colour(rt, x, y, i):
    return ((x * 7 + y * 13 + 5 * i + 3 * (rt or 0)) % 32) / 32 if rt in (0, 2) else (x * 31 + y * 1009 + i) * 65537


def member(name):
    """colour(), and the bytes of a pixel's struct: numbers its members can hold."""
    def value(rt, x, y, i):
        if rt is not None:
            return colour(rt, x, y, i)
        halves = [((x * 5 + y * 3 + 7 * k) % 16) / 16 for k in range(4)]
        words = [(x * 0x01030507 + y * 0x11070B0D + k * 0x3B9A47) & 0xffffffff for k in range(4)]
        return {"resolve_word": lambda: pack("<I", words[0]), "resolve_layers": lambda: pack("<4I4e", *words, *halves),
                "deferred": lambda: pack("<4eIfI4x", *halves, words[1], x - 2.5 * y, words[2]),
                "struct_copy": lambda: pack("<I6f4x", words[0], *halves, x, y)}[name]()
    return value


@needs_text
class SplitTests(unittest.TestCase):
    """Each function gives the same result split as it does whole."""

    def both(self, steps, kinds, size=(32, 32), side=16, group=None, buffers=(), memory=0, formats=None,
             edit=lambda text: text, data=None, value=None, clear=None):
        """`steps`: [(name, {threadgroup slot: (bytes, offset)})]. Returns the split run."""
        group = group or (side, side)
        runs = []
        for way in ("original", "split"):
            target = Pass(*size, side, kinds, value or colour, formats, clear)
            run = Run(target, {k: Memory(b"\x5a" * n, DEVICE, f"buffer {k}") for k, n in buffers}, memory)
            for k, d in (data or {}).items():
                run.buffers[k] = Memory(d, CONSTANT, f"buffer {k}")
            for name, arguments in steps:
                if way == "original":
                    run.original(edit(source(name)), group, arguments)
                else:
                    run.split(edit(source(name)), f"tile_{name}", group, arguments)
            runs.append(run)
        whole, parts = runs
        want, got = whole.target.pixels(), parts.target.pixels()
        wrong = [k for k in want if want[k] != got[k]]
        self.assertFalse(wrong, f"{len(wrong)} of {len(want)} pixels, (colour, x, y) {wrong[:4]}")
        for k, _ in buffers:
            self.assertEqual(whole.buffers[k].data, parts.buffers[k].data, f"buffer {k}")
        for i, kept in enumerate(whole.kept):
            for name, arguments in steps:
                for n, at in arguments.values():
                    self.assertEqual(kept[at:at + n], parts.saved.data[i * memory + at:i * memory + at + n],
                                     f"threadgroup memory of tile {i}")
        return parts

    def test_the_average_of_a_tile(self):
        run = self.both([("average", {0: (4096, 0)})], {0: "<4 x float>"}, memory=4096)
        # And it is the average.
        for tx, ty in grid((2, 2)):
            want = [sum(colour(0, 16 * tx + x, 16 * ty + y, i) for x, y in grid((16, 16))) / 256 for i in range(4)]
            self.assertEqual(list(unpack_from("<4f", run.target.pixels()[0, 16 * tx + 3, 16 * ty + 9])), want)

    def test_the_sum_of_the_explicit_word(self):
        run = self.both([("sum", {0: (1024, 0)})], {None: "i32"}, buffers=[(0, 64)], memory=1024)
        want = sum(colour(None, 16 + x, y, 0) for x, y in grid((16, 16))) & 0xffffffff
        self.assertEqual(unpack_from("<I", run.buffers[0].data, 4)[0], want)

    def test_the_maximum_of_a_32x32_tile(self):
        self.both([("maximum", {0: (4096, 0)})], {0: "<4 x float>"}, size=(64, 32), side=32, memory=4096)

    def test_three_colours(self):
        # Read and written, written alone, read alone, all under a condition.
        kinds = {0: "<4 x half>", 1: "<2 x i32>", 2: "float"}
        t = tile_air.analyse(source("colours"), "tile_colours")
        self.assertEqual((t.reads, t.writes), ({0, 2}, {0, 1, 2}))
        for size in ((32, 32), (29, 18), (16, 16)):
            with self.subTest(size=size):
                tiles = -(-size[0] // 16) * -(-size[1] // 16)
                self.both([("colours", {2: (1024, 64)})], kinds, size, buffers=[(3, 16 * 256 * tiles)], memory=2048)

    def test_threadgroup_memory_lasts_the_pass(self):
        # Three dispatches of two functions; `find` sees what `leave` left through an argument of another slot.
        leave = {0: (1024, 1024), 3: (256, 512)}
        run = self.both([("leave", leave), ("leave", leave), ("find", {1: (1024, 1024)})],
                        {0: "<4 x half>"}, buffers=[(30, 4 * 4096)], memory=2048)
        self.assertEqual(unpack_from("<3I", run.buffers[30].data), (12, 10, 16))

    def test_the_word_is_kept_where_it_is_not_written(self):
        for name in ("word_if", "word_read"):
            with self.subTest(name=name):
                self.both([(name, {})], {None: "i32"}, size=(32, 16), buffers=[(0, 4 * 64 * 16)])

    def test_the_struct_and_the_colour(self):
        colour0 = {0: "<4 x float>"}
        for name in ("resolve_word", "resolve_layers", "deferred"):
            size = 4 if name == "resolve_word" else 24
            for extent, group in (((32, 32), None), ((19, 30), None), ((16, 16), (8, 16))):
                if name == "deferred" and extent == (19, 30):
                    continue        # refused: test_reading_what_was_written_past_the_edge
                with self.subTest(name=name, extent=extent, group=group):
                    self.both([(name, {})], colour0 | {None: size}, extent, group=group,
                              buffers=[(2, 4 * 64 * 32)] if name == "deferred" else [], value=member(name))

    def test_the_whole_struct_at_once(self):
        rows = b"".join(member("struct_copy")(None, i, 77, 28)[:28] for i in range(16))
        # Its 28 bytes are in two attachments of 16.
        run = self.both([("struct_copy", {})], {None: 32}, (16, 16), buffers=[(0, 28 * 64 * 16)], data={1: rows},
                        value=member("struct_copy"))
        self.assertEqual(run.target.pixels()[None, 5, 5][:28], rows[140:168])

    def test_what_threads_past_the_edge_read(self):
        # The clear value as the attachment keeps it, before and after a dispatch that wrote there, and zero in a struct.
        wide = {0: (0.3, 0.7, 1.5, 0.1)}
        for name, arguments, kinds, formats, more in (
                ("average", {0: (4096, 0)}, {0: "<4 x float>"}, ("BGRA8Unorm", "RGBA16Float", "RGB10A2Unorm", "BGRA8Unorm_sRGB",
                                                              "RG16Snorm", "R8Unorm", "RGBA32Float"), dict(memory=4096)),
                ("swap", {}, {0: "<4 x half>"}, ("BGRA8Unorm", "RGBA16Float", "R16Float", "RGBA16Unorm"), {}),
                ("word_read", {}, {None: "i32"}, (None,), dict(buffers=[(0, 4 * 64 * 32)]))):
            for form in formats:
                for size in ((27, 19), (5, 16)):
                    with self.subTest(name=name, format=form, size=size):
                        t = tile_air.analyse(source(name), f"tile_{name}", {0: form} if form else {})
                        self.assertTrue(t.edges)
                        self.both([(name, arguments)] * 2, kinds, size, formats={0: form} if form else None,
                                  clear=wide if form else None, **more)

    def test_reading_what_was_written_past_the_edge(self):
        # Not measured, so such a pass is refused: the struct and a colour, in a line, past a branch and in a loop.
        for name, form, want in (("word_if", "BGRA8Unorm", False), ("deferred", "BGRA8Unorm", False), ("read_back", "BGRA8Unorm", False),
                                 ("read_back_loop", "RGBA16Float", False), ("word_read", "BGRA8Unorm", True),
                                 ("struct_copy", "BGRA8Unorm", True), ("swap", "BGRA8Unorm", True)):
            with self.subTest(name=name):
                t = tile_air.analyse(source(name), f"tile_{name}", {0: form})
                self.assertEqual(t.edges, want)
                self.assertTrue(t.reads)
        # The kernel would answer it wrongly there.
        with self.assertRaisesRegex(AssertionError, "buffer 0"):
            self.both([("word_if", {})], {None: "i32"}, (27, 19), buffers=[(0, 4 * 64 * 32)])

    def test_a_format_whose_start_is_not_known(self):
        for form in ("RG11B10Float", "RGB9E5Float", "BGR10_XR", "RGBA8Uint"):
            with self.subTest(format=form):
                self.assertFalse(tile_air.analyse(source("swap"), "tile_swap", {0: form}).edges)
                # It matters only to a function that reads.
                self.assertTrue(tile_air.analyse(source("find"), "tile_find", {0: form}).edges)

    def test_a_barrier_of_an_outlined_function_orders_tile_memory(self):
        self.both([("outlined", {0: (1024, 0)})], {None: "i32"}, size=(16, 16), buffers=[(0, 4 * 64 * 16)], memory=1024)

    def test_a_threadgroup_smaller_than_the_tile(self):
        # Pixels no thread stands on keep what they had; no old mark reaches one.
        self.both([("swap", {})], {0: "<4 x half>"}, group=(16, 8))
        self.both([("swap", {})], {0: "<4 x half>"}, group=(4, 4), size=(40, 20))

    def test_a_colour_read_after_it_is_written(self):
        # What comes back has the attachment's precision and range, and only its channels.
        for name in KEEPS:
            if name == "RG32Uint":
                continue
            for kind, air in (("<4 x half>", "v4f16"), ("<4 x float>", "v4f32")):
                if air == "v4f32":
                    edit = lambda text: re.sub(r"half 0xH(\w+)", lambda m: "float 0x" + pack(">d", unpack_from(
                        ">e", bytes.fromhex(m[1]))[0]).hex().upper(), text.replace("v4f16", "v4f32").replace("<4 x half>", "<4 x float>"))
                else:
                    edit = lambda text: text
                if (name, air) == ("RGBA32Float", "v4f16"):
                    continue  # refused: Metal drops the store
                with self.subTest(format=name, type=air):
                    run = self.both([("read_back", {})], {0: kind}, (16, 16), formats={0: name}, edit=edit)
                    got = decode(kind, run.target.pixels()[0, 3, 5])
                    self.assertEqual(got, keep(name, kind, tuple(air_run.fit("half", v) for v in (5.0, 0.3, -1.0, 0.5))))
        self.assertEqual(run.target.pixels()[0, 3, 5], encode("<4 x float>", (5.0, air_run.fit("half", 0.3), -1.0, 0.5)))

    def test_a_float_is_cut_to_a_half(self):
        code = tile_air.new_code()
        out = tile_air.toward_zero(code, "%value")
        text = code.function("define void @f(float %value)").replace("}\n", f"  ret float {out}\n}}\n")
        text += "!0 = !{void ()* @f, !1, !2}\n!1 = !{}\n!2 = !{}\n!air.kernel = !{!0}\n"
        f = Module(text).functions["f"]

        def run(v):
            try:
                next(f.run(Thread(0), [v]))
            except StopIteration as e:
                return e.value
        rng = random.Random(3)
        # What the M5 kept: a number between two halves, and three past the largest.
        for v, want in ((unpack_from("<f", pack("<I", a))[0], unpack_from("<f", pack("<I", b))[0]) for a, b in (
                (0xbea45ff0, 0xbea44000), (0x477fffff, 0x477fe000), (0x7f000000, 0x477fe000), (0xff000000, 0xc77fe000))):
            self.assertEqual(run(v), want)
        for v in [0.0, -0.0, 1.0, 65504.0, 65520.0, 1e-8, 5.9e-8, math.inf, -math.inf, *(
                rng.choice((-1, 1)) * 2 ** rng.uniform(-28, 18) for _ in range(4000))]:
            v = air_run.fit("float", v)
            self.assertEqual(pack("<f", run(v)), pack("<f", cut(v)), v)

    def test_a_colour_read_and_written_in_a_loop(self):
        for name in ("BGRA8Unorm", "BGRA8Unorm_sRGB", "RGBA16Float"):
            for rounds in (0, 1, 5):
                with self.subTest(format=name, rounds=rounds):
                    self.both([("read_back_loop", {})], {0: "<4 x half>"}, (13, 16), formats={0: name},
                              data={0: pack("<I", rounds)})

    def test_a_barrier_must_name_the_frame(self):
        # With the function's own flags, which name tile memory, the frame is not shared: the harness must see it.
        real = tile_air.BARRIER_CALL
        weak = mock.Mock(wraps=real)
        weak.sub = lambda f, text: text
        with mock.patch.object(tile_air, "BARRIER_CALL", weak), self.assertRaisesRegex(AssertionError, "buffer 0|pixels"):
            self.both([("outlined", {0: (1024, 0)})], {None: "i32"}, size=(16, 16), buffers=[(0, 4 * 64 * 16)], memory=1024)


@needs_text
class ProgramTests(unittest.TestCase):
    def programs(self, name, edit=lambda text: text):
        return tile_air.programs(edit(source(name)), f"tile_{name}")

    def test_which_functions_are_split(self):
        for path in sorted(TEXT.glob("*.ll")):
            # `own_memory` and `fence` have a barrier or an argument; `plain` has neither.
            with self.subTest(name=path.stem):
                waits = path.stem not in ("plain", "struct_alone", "resolve_word", "resolve_layers")
                self.assertEqual(tile_air.needs_threadgroup(source(path.stem)), waits)
                self.assertEqual(tile_air.needs_split(source(path.stem)), path.stem not in ("plain", "struct_alone"))
        # A struct alone is, too, once its code computes where a member is.
        self.assertTrue(tile_air.struct_indexed(source("resolve_layers")))
        self.assertFalse(tile_air.struct_indexed(source("deferred")))
        self.assertFalse(tile_air.struct_indexed(source("struct_alone")))
        # A SIMD group's barrier holds in a fragment as well.
        self.assertFalse(tile_air.needs_threadgroup(source("swap").replace("air.wg.barrier", "air.simdgroup.barrier")))

    def test_part(self):
        for name, slots, want in (("average", [0], (READS | RESTORES, 28, 1, 17)), ("sum", [0], (READS | RESTORES | EDGES, 28, 1, 4)),
                                  ("find", [1], (EDGES, 27, 1, 1)), ("word_read", [], (READS | EDGES, NO_SLOT, 0, 4)),
                                  ("swap", [], (READS | RESTORES, NO_SLOT, 0, 9)),
                                  ("colours", [2], (READS | RESTORES, 28, 1, 8 + 8 + 4 + 3)),
                                  ("leave", [0, 3], (READS | RESTORES, 28, 2, 9))):
            with self.subTest(name=name):
                t, _, _, restore, at = self.programs(name)
                flags, memory, count, size = want
                for matches in (False, True):
                    data = tile_air.part(t, at, matches)
                    self.assertEqual(data[:4], b"TILC")
                    self.assertEqual(unpack_from("<BBBBBBH", data, 4),
                                     (1, flags | (MATCHES if matches else 0), *at[:2], memory, count, size))
                    self.assertEqual(list(data[12:]), slots)
                self.assertEqual(restore is not None, bool(flags & RESTORES))

    def test_the_added_buffers_take_free_slots(self):
        # `find` has buffer 30, `colours` buffer 3.
        self.assertEqual(self.programs("find")[4], [29, 28, 27])
        self.assertEqual(self.programs("colours")[4], [30, 29, 28])
        full = lambda n: lambda text: re.sub(r'(!"air.location_index", i32) 30, i32 1(, !"air.read)', rf"\1 0, i32 {n}\2", text)
        self.assertEqual(self.programs("find", full(28))[4], [30, 29, 28])
        with self.assertRaisesRegex(ValueError, "29 buffer arguments, no room for the 3"):
            self.programs("find", full(29))

    def test_a_name_with_imageblock_in_it(self):
        # The module's source file, as of modern_tile_imageblock_sum; also another function's name.
        def edit(text):
            text, n = re.subn(r'^source_filename = .*$', 'source_filename = "modern_tile_imageblock_sum.metal"', text, flags=re.M)
            self.assertEqual(n, 1)
            return text
        self.assertEqual(self.programs("sum", edit)[3], self.programs("sum")[3])
        t = self.programs("outlined", lambda text: re.sub(r"@_ZL4meet\w*", "@_ZL16imageblock_meet", text))[0]
        self.assertEqual(t.writes, {None})

    def test_every_barrier_names_device_memory(self):
        for name in ("average", "outlined", "colours", "word_read"):
            kernel = self.programs(name)[2]
            flags = [int(f) for f in re.findall(r"@air\.wg\.barrier\(i32 (\d+), i32 1\)", kernel)]
            self.assertTrue(flags and all(f & 1 for f in flags), (name, flags))
            before = [int(f) for f in re.findall(r"@air\.wg\.barrier\(i32 (\d+), i32 1\)", source(name))]
            self.assertTrue(all(any(f & b == b for f in flags) for b in before))

    def test_helpers_are_whole_without_the_functions_own_globals(self):
        # Constant samplers are described in metadata that names a global.
        _, save, kernel, restore, _ = self.programs("sampler")
        self.assertIn("@__air_sampler_state", kernel)
        for text in (save, restore):
            code = re.sub(r'"[^"]*"', "", text)
            names = set(re.findall(r"@([\w.]+)", code))
            self.assertEqual(names, {n for n in re.findall(r"^(?:define|declare) [^@\n]*@([\w.]+)", code, re.M)})
            nodes = set(re.findall(r"^!(\d+) = ", code, re.M))
            self.assertLessEqual(set(re.findall(r"!(\d+)", code)), nodes)
            self.assertNotIn("barrier", text)

    def test_refusals(self):
        cases = [("read_back", None, "colour 0 read after it is written, of unknown format"),
                 ("constant", None, "function constants"),
                 ("own_memory", None, "threadgroup variables of its own"),
                 ("fence", None, "an atomic fence")]
        def replaced(old, new):
            def edit(text):
                self.assertIn(old, text)
                return text.replace(old, new)
            return edit
        cases += [
            ("swap", replaced("@air.wg.barrier(i32 8, i32 1)", "@air.wg.barrier(i32 %3, i32 1)"), "flags are not constant"),
            ("swap", replaced("i32 0, i16 0)", "i32 1, i16 0)"), "imageblock access air.load.implicit_imageblock.v4f16"),
            ("colours", replaced("store.implicit_imageblock.v4f16", "store.implicit_imageblock.v4f32"), "colour 0 accessed as"),
            ("colours", replaced("air.thread_position_in_grid", "air.render_target_array_index"),
             "argument air.render_target_array_index"),
            ("average", replaced('!"air.location_index", i32 0, i32 1', '!"air.location_index", i32 0, i32 2'),
             "an array of threadgroup arguments"),
            ("sum", replaced('imageblock_data_size", i32 4', 'imageblock_data_size", i32 68'),
             "explicit imageblock of 68 bytes a pixel: at most 64"),
            ("sum", replaced('align_size", i32 4, !"air.arg_type_name", !"imageblock', 'align_size", i32 32, !"air.arg_type_name", !"imageblock'),
             "32-byte aligned members"),
            ("outlined", lambda text: re.sub(r"(define internal [^\n]*meet[^\n]*\n)", r"\1  %z = call i8 addrspace(4)* "
             r"@air.imageblock_data(<2 x i16> zeroinitializer, i32 0, i16 0)\n", text), "imageblock accesses in an outlined"),
            ("average", replaced("@air.store.implicit_imageblock.v4f32(", "@air.other_imageblock("), "imageblock access air.other"),
        ]
        for name, edit, why in cases:
            with self.subTest(name=name, why=why), self.assertRaisesRegex(ValueError, why):
                self.programs(name, edit or (lambda text: text))


    def test_formats_of_a_colour_read_back(self):
        # Of these it is not known what a store keeps.
        for name in ("RG11B10Float", "RGB9E5Float", "RGBA8Uint", "RGBA16Uint", "RGB10A2Uint", "B5G6R5Unorm", "BGR5A1Unorm", "ABGR4Unorm",
                     "RGBA32Uint", "BGRA10_XR", "RGBA32Float", "R32Float"):
            with self.subTest(format=name), self.assertRaisesRegex(ValueError, f"read after it is written, as v4f16 in format {name}"):
                tile_air.programs(source("read_back"), "tile_read_back", {0: name})
        text = source("read_back").replace("v4f16", "v4i32").replace("<4 x half>", "<4 x i32>")
        for name in ("RGBA8Uint", "RGBA16Uint", "RGBA8Unorm", "RGBA32Float"):
            with self.subTest(format=name), self.assertRaisesRegex(ValueError, "as v4i32 in format"):
                tile_air.programs(text, "tile_read_back", {0: name})
        # Every function it calls is declared once; one that reads nothing back has no use for its formats.
        kernel = tile_air.programs(source("read_back"), "tile_read_back", {0: "BGRA8Unorm_sRGB"})[2]
        for f in ("pack", "unpack"):
            self.assertEqual(len(re.findall(rf"^declare .*@air\.{f}\.unorm4x8\.srgb\.v4f16\(", kernel, re.M)), 1)
        self.assertEqual(tile_air.programs(source("swap"), "tile_swap", {0: "RGB9E5Float"})[1:],
                         tile_air.programs(source("swap"), "tile_swap")[1:])


@needs_text
class ReplyTests(unittest.TestCase):
    """reply(): what is compiled, with which header, and how its parts are put together. No compiler runs."""
    HEAD = 'tile colors ["0:BGRA8Unorm"] samples 1 matches 1\n'

    def reply(self, name, accept=ACCEPT + " TC", head=HEAD, chip="g17s", files=(), state="STATE"):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        capture = Path(tmp.name) / "capture"
        capture.mkdir()
        (capture / "1.txt").write_text(f"{head}tile: tile_{name}\n")
        (capture / "1.state").write_text(state)
        (capture / "1.accept").write_text(accept)
        (capture / "1-vert.metallib").write_bytes(b"LIB")
        for f in files:
            (capture / f).write_bytes(b"MORE")
        before = {p.name: p.read_bytes() for p in capture.iterdir()}
        built = []

        def compile_pair(chip_, own, mesa, digest):
            self.assertEqual((chip_, mesa, digest), (chip, "MESA", b"D" * 32))
            built.append({p.name: p.read_bytes().decode() for p in own.iterdir()})
            return f"<{len(built)}>".encode()
        with mock.patch("batch.function_air", side_effect=lambda data, stage, name_: (data, stage, name_)) as read, \
                mock.patch.object(tile_air, "disassemble", return_value=source(name)) as text, \
                mock.patch.object(tile_air, "assemble", side_effect=lambda d, label, text, target: f"{label}:{target}".encode()), \
                mock.patch("meshcull.triple", return_value="TRIPLE"):
            data = tile_air.reply(chip, capture, "MESA", b"D" * 32, compile_pair)
        self.assertEqual({p.name: p.read_bytes() for p in capture.iterdir()}, before, "the request itself changed")
        self.disassembled = text.called
        if read.called:
            self.assertEqual(read.call_args[0], (b"LIB", "compute", f"tile_{name}"))
        return data, built

    def test_three_programs(self):
        for matches in (0, 1):
            head = self.HEAD.replace("matches 1", f"matches {matches}")
            data, built = self.reply("average", head=head)
            save, kernel, restore = built
            for made, label in ((save, "save"), (restore, "restore")):
                # The passes over the pixels cover whole tiles, whatever the function's threadgroup.
                self.assertEqual(made, {"1.txt": f"{self.HEAD}tile: isim_tile_{label}\n", "1.state": "STATE",
                                        "1.accept": ACCEPT + " TC", "1-vert.metallib": f"{label}:TRIPLE", "1.helper": ""})
            self.assertEqual(kernel["1.txt"], "compute 1024 multiple false stage_input None\ncompute: tile_average\n")
            self.assertEqual(kernel["1.state"], '{"constants":[]}')
            t, *_, slots = tile_air.programs(source("average"), "tile_average", {0: "BGRA8Unorm"})
            self.assertTrue(t.edges)
            first = tile_air.part(t, slots, bool(matches))
            self.assertEqual(data, b"<1>" + b"".join(pack("<I", len(p)) + p for p in (first, b"<2>", b"<3>")))

    def test_without_a_restore_program(self):
        state = "[Some(ColorAttachmentDescriptor { pixel_format: BGRA8Unorm })" + ", None" * 7 + "]\n"
        data, built = self.reply("word_read", ACCEPT + " TC IB", state=state)
        self.assertEqual(len(built), 2)
        self.assertTrue(data.endswith(pack("<I", 3) + b"<2>" + pack("<I", 0)))

    def test_every_other_request_is_left_alone(self):
        for kwargs in (dict(name="plain"),                                      # nothing to wait for
                       dict(name="average", accept=ACCEPT),                     # a driver without the form
                       *(dict(name="average", accept=ACCEPT.replace(" TQ3", "") + " TC", chip=chip)
                         for chip in ("g16g", "g17p", "g17s")),
                       dict(name="average", files=["1.helper"]), dict(name="average", files=["1-frag.metallib"]),
                       dict(name="average", head=self.HEAD.replace("samples 1", "samples 4"))):
            with self.subTest(**kwargs):
                self.assertEqual(self.reply(**kwargs), (None, []))
                self.assertEqual(self.disassembled, kwargs == {"name": "plain"})
        self.assertIsNotNone(self.reply("average", accept=ACCEPT.replace(" TQ3", "") + " TC", chip="g15s")[0])
        for chip in ("g15s", "g16g", "g17p", "g17s"):
            with self.subTest(chip=chip):
                self.assertIsNotNone(self.reply("average", chip=chip)[0])

    def test_a_format_the_attachment_cannot_keep(self):
        # Whatever the function reads or writes: the pass is split around it.
        for name in ("average", "swap"):
            for packed in ("B5G6R5Unorm", "A1BGR5Unorm", "ABGR4Unorm", "BGR5A1Unorm", "RGB10A2Uint"):
                with self.subTest(name=name, packed=packed), \
                     self.assertRaisesRegex(ValueError, f"colour 0 of format {packed}, of which tile memory holds more"):
                    self.reply(name, head=self.HEAD.replace("BGRA8Unorm", packed))

    def test_the_private_attachments(self):
        slot = lambda name: ("Some(ColorAttachmentDescriptor { pixel_format: %s, blending_enabled: false, "
                             "write_mask: MTLColorWriteMaskAll })" % name)
        state = lambda *names: "[" + ", ".join([slot(n) for n in names] + ["None"] * (8 - len(names))) + "]\nNone\nA\nB"
        for name, size, own in (("word_if", 4, ["R32Uint"]), ("resolve_layers", 24, ["RGBA32Uint", "RG32Uint"]),
                                ("struct_copy", 28, ["RGBA32Uint", "RGBA32Uint"])):
            _, (save, kernel, restore) = self.reply(name, ACCEPT + " TC IB", state=state("BGRA8Unorm"))
            for made in (save, restore):
                self.assertEqual(made["1.helper"], str(tiles.block_bytes(size)))
                self.assertEqual(made["1.state"], state("BGRA8Unorm", *own))
                self.assertTrue(made["1.txt"].startswith("tile colors " + json.dumps(
                    ["0:BGRA8Unorm"] + [f"{i + 1}:{n}" for i, n in enumerate(own)]) + " samples 1 matches 1\n"))
            self.assertFalse(kernel["1.helper"])
        with self.assertRaisesRegex(ValueError, "this driver takes none .IB."):
            self.reply("word_if")

    def test_the_private_attachments_beside_other_colours(self):
        slot = lambda name: ("None" if name is None else "Some(ColorAttachmentDescriptor { pixel_format: %s, "
                             "blending_enabled: false, write_mask: MTLColorWriteMaskAll })" % name)
        state = lambda *names: "[" + ", ".join(map(slot, [*names, *[None] * (8 - len(names))])) + "]\nNone\nA\nB"
        for names in (["BGRA8Unorm", "RGBA16Float"], ["BGRA8Unorm", None, "R8Unorm"], ["RGBA16Float"]):
            labels = [f"{i}:{n}" for i, n in enumerate(names) if n]
            head = f"tile colors {json.dumps(labels)} samples 1 matches 1\n"
            _, (save, kernel, restore) = self.reply("resolve_layers", ACCEPT + " TC IB IBC", head=head, state=state(*names))
            for made in (save, restore):
                self.assertEqual(made["1.state"], state(*names, "RGBA32Uint", "RG32Uint"))
                own = [f"{len(names)}:RGBA32Uint", f"{len(names) + 1}:RG32Uint"]
                self.assertTrue(made["1.txt"].startswith(f"tile colors {json.dumps(labels + own)} samples 1 matches 1\n"))
            self.assertFalse(kernel["1.helper"])
            with self.subTest(names=names), self.assertRaisesRegex(ValueError, "takes none .IBC."):
                self.reply("resolve_layers", ACCEPT + " TC IB", head=head, state=state(*names))

    def test_a_refusal_builds_nothing(self):
        with self.assertRaisesRegex(ValueError, "colour 0 read after it is written, as v4f16 in format RG11B10Float"):
            self.reply("read_back", head=self.HEAD.replace("BGRA8Unorm", "RG11B10Float"))
        # The request spells sRGB formats its own way.
        for label in ("BGRA8Unorm", "BGRA8UnormSRGB"):
            self.assertEqual(len(self.reply("read_back", head=self.HEAD.replace("BGRA8Unorm", label))[1]), 3)

    def test_a_program_over_a_megabyte(self):
        with mock.patch.object(tile_air, "part", return_value=bytes((1 << 20) + 1)), \
                self.assertRaisesRegex(ValueError, "over a megabyte"):
            self.reply("average")


class HelperTests(unittest.TestCase):
    """The marker of the save and restore programs, which no request can set."""

    def capture(self, helper, accept):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        capture = Path(tmp.name) / "capture"
        capture.mkdir()
        (capture / "1.txt").write_text(ReplyTests.HEAD + "tile: f\n")
        (capture / "1.accept").write_text(accept)
        (capture / "1-vert.metallib").write_bytes(b"TILE")
        if helper:
            (capture / "1.helper").touch()
        tile.capture(capture, vertex=lambda work, text="TRIANGLE": text.encode(), chip="g17s")
        return tile.options(capture / "1.tile"), sorted(p.name for p in capture.iterdir())

    def test_marker(self):
        for accept in (ACCEPT + " TC", ACCEPT + " TC TG1", ACCEPT + " TC TG2"):
            opts, _ = self.capture(True, accept)
            self.assertEqual(opts, {"matches": True, "strip": True, "helper": True})
            self.assertEqual(tile.dispatch_record(opts), b"\x02\x03")
            # Any other function has the options and files it has without TC.
            self.assertEqual(self.capture(False, accept), self.capture(False, accept.replace(" TC", "")))
        with TemporaryDirectory() as tmp:
            path = Path(tmp) / "1.tile"
            for bad in ('{"matches": false, "strip": true, "helper": true}', '{"matches": true, "helper": true}',
                        '{"matches": true, "strip": true, "helper": false}',
                        '{"matches": true, "strip": true, "local": 1, "helper": true}'):
                path.write_text(bad)
                with self.subTest(bad=bad), self.assertRaisesRegex(ValueError, "invalid tile marker"):
                    tile.options(path)

    def test_no_request_record_is_the_marker(self):
        import worker
        self.assertNotIn(".helper", [suffix for suffix, _ in worker.RECORDS])

    def test_program_fields(self):
        from test_bindings import flatbuffer
        def check(fields, **kwargs):
            return tile.check_program({"GPU_METADATA": flatbuffer({0: fields})}, "f", **kwargs)
        self.assertIsNone(check({32: 1}, helper=True))
        for local in (0, 1, 2):
            for fields in ({32: 1}, {32: 2}, {32: 3}, {33: 1}, {32: 1, 33: 1}, {18: 1}):
                for helper in (False, True):
                    if helper and (local or fields == {32: 1}):
                        continue                # a helper is never `local` (tile.options)
                    with self.subTest(fields=fields, helper=helper), self.assertRaisesRegex(ValueError, "program fields"):
                        check(fields, local=local, helper=helper)


if __name__ == "__main__":
    unittest.main()
