"""Fragment functions with threadgroup memory, rewritten to read it from the buffer the runtime keeps (tile_draw.py).
CPU only. The functions of airtext/ are run as Apple's front end made them, on a tile's threadgroup memory, and
rewritten, on the buffer of a whole pass: each fragment must come out the same, and so must every byte of the memory."""
from pathlib import Path
import re
from struct import pack
from tempfile import TemporaryDirectory
import unittest
from unittest import mock

from air_run import CONSTANT, DEVICE, THREADGROUP, Memory, Module, Thread, decode, encode, share
import tile_draw
from test_tile_air import TEXT, shape, source

needs_text = unittest.skipUnless((TEXT / "draw_list.ll").is_file(), "no airtext/draw_*.ll: run airtext/make_airtext.py")

# Written for these tests, no compiler output: a fragment function that counts itself in a word of its tile (slot 2) and
# returns the application's colour (slot 30), beside an input it never looks at. tile_draw.py finds its way by the function's
# attribute group and by numbered metadata, so those have the form AIR text gives them; the names are the test's own.
HAND = """\
!air.fragment = !{!40}
!40 = !{<4 x float> (<4 x float> addrspace(2)*, i32 addrspace(3)*, float)* @shade, !41, !42}
!41 = !{!43}
!42 = !{!44, !45, !46}
!43 = !{!"air.render_target", i32 0, i32 0}
!44 = !{i32 0, !"air.buffer", !"air.location_index", i32 30, i32 1, !"air.read", !"air.address_space", i32 2, !"air.arg_name", !"tint"}
!45 = !{i32 1, !"air.buffer", !"air.location_index", i32 2, i32 1, !"air.read_write", !"air.address_space", i32 3, !"air.arg_name", !"visits"}
!46 = !{i32 2, !"air.fragment_input", !"spare", !"air.arg_unused"}

attributes #7 = { nounwind argmemonly "frame-pointer"="all" "no-builtins" }

declare void @air.atomic.fence(i32, i32, i32)
declare i32 @air.atomic.local.add.u.i32(i32 addrspace(3)*, i32, i32, i32, i1)

define <4 x float> @shade(<4 x float> addrspace(2)* %tint, i32 addrspace(3)* %visits, float %spare) #7 {
count:
  %earlier = call i32 @air.atomic.local.add.u.i32(i32 addrspace(3)* %visits, i32 1, i32 0, i32 1, i1 true)
  call void @air.atomic.fence(i32 2, i32 5, i32 1)
  br label %colour

colour:
  %rgba = load <4 x float>, <4 x float> addrspace(2)* %tint, align 16
  ret <4 x float> %rgba
}
"""
BASE = 0x4000_0000_0000         # where the test's threadgroup buffer lies


def atomic(change, scope):
    def run(thread, kind, pointer, *args):
        assert kind == "i32" and args[-2:] == (scope, 1), args
        old = decode("i32", thread.load(pointer, 4))
        if change:
            thread.store(pointer, encode("i32", change(old, args[0]) & 0xFFFFFFFF))
        return old
    return run


SPECIAL = {f"air.atomic.{space}.{name}": atomic(change, scope) for space, scope in (("local", 1), ("global", 2)) for name, change in (
    ("load", None), ("add.u", lambda a, b: a + b), ("max.u", max), ("store", lambda a, b: b))}


def run(text, position, pointers, special=None):
    """The value one fragment returns, its writes done. `pointers`: (its AIR address space, slot) -> (memory, offset)."""
    module, thread = Module(text), Thread(0, SPECIAL | (special or {}))
    values = []
    for kind, (name, slot, space) in zip(module.main.kinds, module.arguments):
        values.append(pointers[space, slot] if name == "air.buffer" else position if name == "air.position" else shape(kind, 0))
    fragment = module.main.run(thread, values)
    try:
        next(fragment)
    except StopIteration as end:
        share([thread], ~0)
        return end.value
    raise AssertionError("a fragment that waits")


class Rewritten(unittest.TestCase):
    """The function on its tile's memory, against the rewritten one on the pass's buffer."""

    def compare(self, name, arguments, constants=(), tile=(32, 32), width=70, height=50, each=512):
        """`arguments`: slot -> (length, offset in the tile's memory); `constants`: slot -> bytes."""
        text = source(name)
        new, slot, order = tile_draw.rewrite(text, f"tile_{name}")
        self.assertLessEqual(set(order), set(arguments))
        across, down = -(-width // tile[0]), -(-height // tile[1])
        start = pack(f"<{each * across * down // 4}I", *(k * 2654435761 % 7 for k in range(each * across * down // 4)))
        tiles = [Memory(start[k * each:][:each], THREADGROUP, f"tile {k}") for k in range(across * down)]
        whole = Memory(start, DEVICE, "the pass's threadgroup memory")
        words = Memory(pack(f"<4I{len(order)}Q", tile[0].bit_length() - 1, across, each, tile[1].bit_length() - 1,
                            *(BASE + arguments[k][1] for k in order)),
                       CONSTANT, "the constant buffer")

        def buffers():
            return {(space, k): (Memory(data, space, f"buffer {k}"), 0) for k, (space, data) in dict(constants).items()}
        ours, theirs = buffers(), buffers()
        self.assertNotIn(slot, dict(constants))
        for x, y in [(0, 0), (31, 15), (32, 0), (16, 16), (69, 49), (69, 0), (5, 49), (32, 32), (31, 32), (0, 0)]:
            own = tiles[y // tile[1] * across + x // tile[0]]
            at = (x + 0.5, y + 0.5, 0.25, 1.0)
            was = run(text, at, theirs | {(THREADGROUP, k): (own, v[1]) for k, v in arguments.items()})
            now = run(new, at, ours | {(CONSTANT, slot): (words, 0)}, {"inttoptr": lambda a: (whole, a - BASE)})
            with self.subTest(x=x, y=y):
                self.assertEqual(was, now)
                self.assertEqual(b"".join(t.data for t in tiles), bytes(whole.data))
                self.assertEqual([m.data for m, _ in ours.values()], [m.data for m, _ in theirs.values()])
        return new, slot, order, start != bytes(whole.data)

    @needs_text
    def test_a_list_and_its_length(self):
        for tile in ((16, 16), (32, 32), (32, 16)):
            _, slot, order, wrote = self.compare("draw_list", {0: (16, 0), 1: (64, 16)}, tile=tile)
            self.assertEqual((slot, order, wrote), (30, [0, 1], False))
        self.compare("draw_list", {0: (16, 496), 1: (64, 32)})

    @needs_text
    def test_a_function_without_a_position(self):
        # The application's constant in slot 30, and the arguments in the order the function names them.
        _, slot, order, _ = self.compare("draw_bare", {0: (16, 0), 1: (64, 16)}, {30: (CONSTANT, pack("<4f", 1, 2, 3, 4))})
        self.assertEqual((slot, order), (29, [1, 0]))

    @needs_text
    def test_writes_and_atomics(self):
        _, slot, order, wrote = self.compare("draw_count", {0: (16, 32), 1: (64, 48)}, {0: (CONSTANT, pack("<I", 3))})
        self.assertEqual((slot, order, wrote), (30, [0, 1], True))

    @needs_text
    def test_a_helper_beside_device_memory(self):
        # A function that is not inlined, device and threadgroup atomics in one function, and an argument nothing uses.
        new, slot, order, wrote = self.compare("draw_helper", {0: (16, 0), 5: (64, 16), 7: (16, 128)}, {3: (DEVICE, bytes(64))})
        self.assertEqual((slot, order, wrote), (30, [0, 5], True))
        for name in ("load.i32", "add.u.i32"):
            self.assertLessEqual(len(re.findall(rf"^declare [^\n]*@air\.atomic\.global\.{re.escape(name)}\(", new, re.M)), 1, name)

    @needs_text
    def test_refused_functions(self):
        for name, why in [("draw_optional", "depends on a function constant"), ("draw_ordered", "raster order group")]:
            with self.subTest(name), self.assertRaisesRegex(ValueError, why):
                tile_draw.rewrite(source(name), f"tile_{name}")


class Text(unittest.TestCase):
    """What needs no text of Apple's front end."""

    def test_the_wrapper(self):
        new, slot, order = tile_draw.rewrite(HAND, "shade")
        self.assertEqual((slot, order), (29, [2]))
        module = Module(new)
        self.assertEqual([a for a in module.arguments], [
            ("air.buffer", 30, CONSTANT), ("air.fragment_input", None, None), ("air.buffer", 29, CONSTANT), ("air.position", None, None)])
        self.assertNotIn("addrspace(3)", new)
        self.assertRegex(new, r"define internal <4 x float> @__isim_fragment_body\([^\n]*\) #7 alwaysinline \{")
        self.assertRegex(new, r"@air\.atomic\.global\.add\.u\.i32\(i32 addrspace\(1\)\* %visits, i32 1, i32 0, i32 2, i1 true\)")
        self.assertIn("@air.atomic.fence(i32 3, i32 5, i32 1)", new, "a fence for threadgroup memory is one for device memory too")
        # The wrapper loads an address and goes through it, which argmemonly rules out; the body does not.
        own = re.search(r"^define <4 x float> @shade\([^\n]*\) local_unnamed_addr #(\d+) \{", new, re.M)[1]
        self.assertRegex(new, rf'(?m)^attributes #{own} = \{{ nounwind "frame-pointer"="all" "no-builtins" \}}$')

    def test_the_part(self):
        self.assertEqual(tile_draw.part(29, [2, 0]), b"TMEM\x01\x1d\x02\x02\x00")

    def test_refusals(self):
        def replaced(old, new):
            self.assertIn(old, HAND)
            return HAND.replace(old, new)
        word = '!"air.location_index", i32 2, i32 1'
        for text, why in [
                (replaced(word, word[:-1] + "2"), "is an array"),
                (replaced(word, '!"air.location_index_fc", !9'), "function constant"),
                (replaced('i32 3, !"air.arg_name"', 'i32 3, !"air.raster_order_group", i32 0, !"air.arg_name"'), "raster order group"),
                ("@shade.own = internal addrspace(3) global i32 undef, align 4\n" + HAND, "threadgroup memory of its own"),
                (replaced("!air.fragment = !{!40}", "!air.fragment = !{!40, !41}"), "its definition is not the one known"),
                (replaced("addrspace(3)", "addrspace(2)"), "no such argument found"),
                (replaced("i32 30, i32 1", "i32 0, i32 31"), "no buffer slot left"),
                (replaced("%visits, i32 1, i32 0, i32 1,", "%visits, i32 1, i32 0, i32 %scope,"), "a call of @air.atomic.local.add.u.i32"),
                (replaced("declare void @air.atomic.fence(i32, i32, i32)", "declare void @air.wg.other(i32, i32, i32)"),
                 "a call of @air.wg.other")]:
            with self.subTest(why), self.assertRaisesRegex(ValueError, "^fragment function with threadgroup memory: .*(" + why + ")"):
                tile_draw.rewrite(text, "shade")


class Reply(unittest.TestCase):
    def reply(self, head, extra=()):
        asked = []

        def again(directory):
            asked.append({f.name: f.read_bytes() for f in directory.iterdir()})
            return b"REPLY"
        with TemporaryDirectory() as tmp, \
                mock.patch("batch.stage_air", lambda data, stage, name: b"AIR of " + data), \
                mock.patch("meshcull.triple", lambda module: "air64"), \
                mock.patch.object(tile_draw, "disassemble", lambda work, module: work.mkdir() or HAND), \
                mock.patch.object(tile_draw, "assemble", lambda work, label, text, target: text.encode()):
            capture = Path(tmp) / "capture"
            capture.mkdir()
            for name, data in {"1.txt": head.encode(), "1-frag.metallib": b"its own", "1-vert.metallib": b"vertex", **dict(extra)}.items():
                (capture / name).write_bytes(data)
            data = tile_draw.reply(capture, again)
            self.assertEqual((capture / "1-frag.metallib").read_bytes(), b"its own")
        return data, asked

    def test_the_function_is_compiled_in_its_place(self):
        data, (asked,) = self.reply("render\nvert: v\nfrag: shade\n")
        last = tile_draw.part(29, [2])
        self.assertEqual(data, b"REPLY" + pack("<I", len(last)) + last)
        self.assertEqual(asked["1-frag.metallib"], tile_draw.rewrite(HAND, "shade")[0].encode())
        self.assertEqual((asked["1-vert.metallib"], asked["1.txt"]), (b"vertex", b"render\nvert: v\nfrag: shade\n"))

    def test_linked_functions_are_refused(self):
        for head, extra in (("render\nfrag: shade\nfrag_linked: f\n", {}), ("render\nfrag: shade\n", {"1-dylib.metallibs": b"x"})):
            with self.assertRaisesRegex(ValueError, "beside linked functions or dynamic libraries"):
                self.reply(head, extra)


if __name__ == "__main__":
    unittest.main()
