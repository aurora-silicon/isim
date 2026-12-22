"""meshcull.py: the bitcode triple reader and the [[primitive_culled]] rewrite of a mesh function's AIR text."""
import re
import struct
import tempfile
import unittest
from pathlib import Path

import meshcull

TRIPLE = "air64_v28-apple-ios26.0.0-simulator"


class Bits:
    """A little LLVM bitstream writer: enough to build the blocks and records triple() reads."""

    def __init__(self):
        self.bits = []

    def fixed(self, value, width):
        self.bits += [(value >> i) & 1 for i in range(width)]

    def vbr(self, value, width):
        while True:
            piece = value & ((1 << (width - 1)) - 1)
            value >>= width - 1
            self.fixed(piece | ((1 << (width - 1)) if value else 0), width)
            if not value:
                return

    def align32(self):
        while len(self.bits) % 32:
            self.bits.append(0)

    def block(self, abbrev_width, block_id, inner_width, body):
        """ENTER_SUBBLOCK, then body(writer) at inner_width, END_BLOCK."""
        self.fixed(1, abbrev_width)
        self.vbr(block_id, 8)
        self.vbr(inner_width, 4)
        self.align32()
        inner = Bits()
        body(inner)
        inner.fixed(0, inner_width)
        inner.align32()
        self.fixed(len(inner.bits) // 32, 32)
        self.bits += inner.bits

    def record(self, width, code, values):
        self.fixed(3, width)
        self.vbr(code, 6)
        self.vbr(len(values), 6)
        for v in values:
            self.vbr(v, 6)

    def data(self):
        out = bytearray()
        for i in range(0, len(self.bits), 8):
            out.append(sum(b << k for k, b in enumerate(self.bits[i:i + 8])))
        return bytes(out)


def bitcode(triple=TRIPLE, abbreviated=False, wrapper=True):
    """A module with an identification block, a version record, a skipped sub-block, a module abbreviation used by
    a source file name record, and the target triple (unabbreviated, or through an abbreviation of 8-bit fixed
    characters)."""
    top = Bits()
    top.fixed(ord("B"), 8)
    top.fixed(ord("C"), 8)
    top.fixed(0x0, 4)
    top.fixed(0xC, 4)
    top.fixed(0xE, 4)
    top.fixed(0xD, 4)
    top.block(2, 13, 5, lambda b: b.record(5, 1, [ord(c) for c in "LLVM"]))

    def module(b):
        b.record(3, 1, [2])
        b.block(3, 17, 4, lambda t: t.record(4, 1, [3]))
        # DEFINE_ABBREV [literal 16, array, char6]
        b.fixed(2, 3)
        b.vbr(3, 5)
        b.fixed(1, 1)
        b.vbr(16, 8)
        b.fixed(0, 1)
        b.fixed(3, 3)
        b.fixed(0, 1)
        b.fixed(4, 3)
        b.fixed(4, 3)  # abbreviated record with abbreviation 4
        b.vbr(len("ms.metal"), 6)
        for c in "ms.metal":
            b.fixed("abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789._".index(c), 6)
        if triple is None:
            return
        if abbreviated:
            # DEFINE_ABBREV [literal 2, array, fixed 8], then the triple through it (abbreviation 5)
            b.fixed(2, 3)
            b.vbr(3, 5)
            b.fixed(1, 1)
            b.vbr(2, 8)
            b.fixed(0, 1)
            b.fixed(3, 3)
            b.fixed(0, 1)
            b.fixed(1, 3)
            b.vbr(8, 5)
            b.fixed(5, 3)
            b.vbr(len(triple), 6)
            for c in triple:
                b.fixed(ord(c), 8)
        else:
            b.record(3, 2, [ord(c) for c in triple])

    top.block(2, 8, 3, module)
    code = top.data()
    if not wrapper:
        return code
    return struct.pack("<IIIII", 0x0B17C0DE, 0, 20, len(code), 0xFFFFFFFF) + code


# A mesh function as Apple's front end writes one (typed pointers, numbered values): 16 vertices, 8 triangles, each
# triangle's flag from a buffer word, primitive count 6. Compiler output is not in the tree: without the file, skipped.
CULLED = Path(__file__).resolve().parent / "airtext/mesh/culled.ll"
MODULE = CULLED.read_text() if CULLED.is_file() else ""
needs_text = unittest.skipUnless(MODULE, "no airtext/mesh/culled.ll (Apple's compiler output, not published)")


def function(text, name="ms"):
    lines = text.split("\n")
    start = next(i for i, l in enumerate(lines) if l.startswith(f"define void @{name}("))
    end = next(i for i in range(start, len(lines)) if lines[i] == "}")
    return lines[start:end + 1]


def check_ssa(lines):
    """Every value the function uses is a parameter or defined once, every branch target is a block, and no numbered
    value is left."""
    params = set(re.findall(r"(%[-\w.$]+)[,)]", lines[0]))
    defined, labels = set(), set()
    for line in lines[1:]:
        m = re.match(r"^\s*(%[-\w.$]+) = ", line)
        if m:
            assert m[1] not in defined, m[1]
            defined.add(m[1])
        m = re.match(r"^([-\w.$]+):", line)
        if m:
            labels.add(m[1])
    used = set()
    for line in lines[1:]:
        code = line.split(";")[0]
        used |= set(re.findall(r"%[-\w.$]+", code.split(" = ", 1)[-1])) - {"%struct._mesh_t"}
    targets = {t for line in lines for t in re.findall(r"label %([-\w.$]+)", line)}
    assert not re.search(r"%\d", "\n".join(lines)), "numbered value left"
    return used - params - defined - {f"%{l}" for l in labels}, targets - labels


class Triple(unittest.TestCase):
    def test_unabbreviated_triple_after_a_skipped_block_and_an_abbreviated_record(self):
        self.assertEqual(meshcull.triple(bitcode()), TRIPLE)

    def test_abbreviated_triple(self):
        self.assertEqual(meshcull.triple(bitcode(abbreviated=True)), TRIPLE)

    def test_bare_bitcode(self):
        self.assertEqual(meshcull.triple(bitcode(wrapper=False)), TRIPLE)

    def test_refusals(self):
        with self.assertRaisesRegex(ValueError, "without a target triple"):
            meshcull.triple(bitcode(triple=None))
        with self.assertRaisesRegex(ValueError, "not LLVM bitcode"):
            meshcull.triple(b"\xde\xc0\x17\x0b" + struct.pack("<IIII", 0, 20, 4, 0) + b"XXXX")
        with self.assertRaisesRegex(ValueError, "truncated"):
            meshcull.triple(bitcode()[:40])


@needs_text
class Rewrite(unittest.TestCase):
    def test_markers(self):
        self.assertTrue(meshcull.culls(MODULE.encode()))
        self.assertTrue(meshcull.culls(b"..air.primitive_culled.."))
        plain = MODULE.replace("air.set_primitive_culled_mesh", "x").replace("air.primitive_culled", "y")
        self.assertFalse(meshcull.culls(plain.encode()))

    def test_culled_triangles_become_degenerate(self):
        out = meshcull.rewrite(MODULE, "ms")
        fn = function(out)
        undefined, missing = check_ssa(fn)
        self.assertEqual((undefined, missing), (set(), set()))
        text = "\n".join(fn)
        # No cull is left for the compiler: no intrinsic, no declaration, no member.
        self.assertNotIn(meshcull.CULLED, out)
        self.assertIn("\n!7 = !{!8}\n", out)
        # The flag goes to the flag array, clamped to its spare slot.
        self.assertIn("%cull.0.in = icmp ult i32 %cull.v1, 8", text)
        self.assertIn("%cull.0.at = select i1 %cull.0.in, i32 %cull.v1, i32 8", text)
        self.assertIn("%cull.0.val = zext i1 %cull.v10 to i8", text)
        self.assertIn("@__mesh_culled_flags = internal unnamed_addr addrspace(3) global [9 x i8] undef", out)
        self.assertIn("@__mesh_written_indices = internal unnamed_addr addrspace(3) global [25 x i8] undef", out)
        # Every index write is kept and also stored to the index array.
        self.assertEqual(text.count("store i8 %cull.v12, i8 addrspace(3)*"), 2)
        self.assertEqual(text.count("store i8 %cull.v15, i8 addrspace(3)*"), 1)
        writes = [l for l in fn if "call void @air.set_index_mesh(" in l]
        self.assertEqual(len(writes), 6)
        # All three indices of a culled triangle become the first one written for it (0 when none was: the clear
        # loop zeroes the index array too), after a barrier at the one exit.
        self.assertEqual(text.count("call void @air.wg.barrier(i32 2, i32 1)"), 2)
        self.assertEqual([l.strip() for l in fn if l.strip().startswith("ret ")], ["ret void"])
        self.assertEqual(text.count("br label %cull.exit"), 2)
        self.assertIn("%cull.i0 = mul nuw nsw i32 %cull.p, 3", text)
        self.assertEqual([w.strip() for w in writes[3:]], [
            "tail call void @air.set_index_mesh(%struct._mesh_t addrspace(7)* nocapture %cull.v0, "
            f"i32 %cull.i{k}, i8 %cull.v) #2" for k in range(3)])
        self.assertIn("%cull.c.i0 = mul nuw nsw i32 %cull.c, 3", text)
        for k in range(3):
            self.assertIn(f"  %cull.c.w{k} = getelementptr inbounds [25 x i8], [25 x i8] addrspace(3)* "
                          f"@__mesh_written_indices, i32 0, i32 %cull.c.i{k}\n"
                          f"  store i8 0, i8 addrspace(3)* %cull.c.w{k}, align 1", text)
        # Clear loop and fix loop stride by threads_per_threadgroup, a new argument here.
        self.assertTrue(fn[0].startswith(
            "define void @ms(%struct._mesh_t addrspace(7)* %cull.v0, i32 noundef %cull.v1, "))
        self.assertIn(", i32 noundef %cull.tpg) local_unnamed_addr #3 {", fn[0])
        self.assertIn("%cull.c.next = add i32 %cull.c, %cull.tpg", text)
        self.assertIn("%cull.p.next = add i32 %cull.p, %cull.tpg", text)
        self.assertIn("!0 = !{void (%struct._mesh_t addrspace(7)*, i32, i32 addrspace(2)*, i32)* @ms, !1, !2}", out)
        self.assertIn("!2 = !{!3, !10, !11, !13}", out)
        self.assertIn('!13 = !{i32 3, !"air.threads_per_threadgroup", !"air.arg_type_name", !"uint", '
                      '!"air.arg_name", !"__tpg"}', out)
        # The function has barriers now: convergent, in a group of its own.
        self.assertIn('attributes #3 = { convergent mustprogress nounwind willreturn "frame-pointer"="all" }', out)
        self.assertIn("attributes #0 = { mustprogress nounwind willreturn", out)
        self.assertIn("declare void @air.wg.barrier(i32, i32) local_unnamed_addr #5", out)
        # The entry block now starts with the clear of the flags; the old one follows by its own name.
        self.assertEqual(fn[1], "cull.entry:")
        self.assertIn("  br label %cull.v3", fn)
        self.assertIn("cull.v3:", fn)

    def test_existing_builtins_are_used(self):
        # A ushort thread index (widened) and a uint3 threads_per_threadgroup, a named parameter (its x strides).
        # The rewrite is text-level: the body's own uses of the index keep their types here.
        module = MODULE.replace('"air-buffer-no-alias" %2) local_unnamed_addr',
                                '"air-buffer-no-alias" %2, <3 x i32> noundef %n) local_unnamed_addr')
        module = module.replace("i32 noundef %1, i32 addrspace(2)*", "i16 noundef %1, i32 addrspace(2)*")
        module = module.replace("i32 addrspace(2)*)* @ms", "i32 addrspace(2)*, <3 x i32>)* @ms")
        module = module.replace("(%struct._mesh_t addrspace(7)*, i32, i32 addrspace(2)*",
                                "(%struct._mesh_t addrspace(7)*, i16, i32 addrspace(2)*")
        module = module.replace("!2 = !{!3, !10, !11}", "!2 = !{!3, !10, !11, !13}")
        module = module.replace('!"uint", !"air.arg_name", !"t"}', '!"ushort", !"air.arg_name", !"t"}')
        module += ('!13 = !{i32 3, !"air.threads_per_threadgroup", !"air.arg_type_name", !"uint3", '
                   '!"air.arg_name", !"n"}\n')
        out = meshcull.rewrite(module, "ms")
        fn = function(out)
        text = "\n".join(fn)
        self.assertNotIn("__tpg", out)
        self.assertNotIn("__tid", out)
        self.assertEqual(fn[1:4], ["cull.entry:", "  %cull.tid = zext i16 %cull.v1 to i32",
                                   "  %cull.tpg.x = extractelement <3 x i32> %n, i32 0"])
        self.assertIn("%cull.c = phi i32 [ %cull.tid, %cull.entry ], [ %cull.c.next, %cull.clear.body ]", text)
        self.assertIn("%cull.p.next = add i32 %cull.p, %cull.tpg.x", text)
        self.assertIn("(%struct._mesh_t addrspace(7)*, i16, i32 addrspace(2)*, <3 x i32>)* @ms", out)
        self.assertIn("cull.v3:", fn)

    def test_debug_attachments_and_allocas(self):
        module = MODULE.replace("local_unnamed_addr #0 {", "local_unnamed_addr #0 !dbg !20 {")
        module = module.replace("  %4 = uitofp i32 %1 to float\n",
                                "  %4 = uitofp i32 %1 to float\n  %buf = alloca [4 x float], align 4\n")
        out = meshcull.rewrite(module, "ms")
        fn = function(out)
        self.assertTrue(fn[0].endswith("local_unnamed_addr #3 !dbg !20 {"))
        # The alloca moves to the new entry block; the old entry block keeps the rest.
        self.assertEqual(fn[1:3], ["cull.entry:", "  %buf = alloca [4 x float], align 4"])
        self.assertEqual(fn[fn.index("cull.v3:") + 1], "  %cull.v4 = uitofp i32 %cull.v1 to float")

    def test_refusals(self):
        cases = {
            "line topology": MODULE.replace('!"air.triangle"', '!"air.line"'),
            "point topology": MODULE.replace('!"air.triangle"', '!"air.point"'),
            "reaches something other": MODULE.replace(
                "  %11 = mul", "  call void @helper(%struct._mesh_t addrspace(7)* %0)\n  %11 = mul"),
            "unexpected index intrinsic": MODULE.replace(
                "  %11 = mul", "  call void @air.set_indices_mesh(%struct._mesh_t addrspace(7)* %0, i32 0)\n  %11 = mul"),
            "without an index write": re.sub(r"  tail call void @air\.set_index_mesh\(.*\n", "", MODULE),
            "opaque-pointer": MODULE.replace("define void @ms(%struct._mesh_t addrspace(7)* %0",
                                             "define void @ms(ptr addrspace(7) %0"),
            "no \\[\\[primitive_culled\\]\\] member": MODULE.replace("!7 = !{!8, !9}", "!7 = !{!8}"),
            "not found": MODULE.replace("@ms(", "@other("),
            "taken": MODULE.replace("%17 = icmp", "%cull.x = add i32 0, 0\n  %17 = icmp"),
        }
        for reason, module in cases.items():
            with self.subTest(reason=reason), self.assertRaisesRegex(ValueError, reason):
                meshcull.rewrite(module, "ms")

    def test_other_mesh_intrinsics_are_kept(self):
        module = MODULE.replace("  %11 = mul", "  tail call void @air.set_render_target_array_index_mesh("
                                "%struct._mesh_t addrspace(7)* nocapture %0, i32 %1, i32 0) #2\n  %11 = mul")
        out = meshcull.rewrite(module, "ms")
        self.assertIn("@air.set_render_target_array_index_mesh(%struct._mesh_t addrspace(7)* nocapture %cull.v0, "
                      "i32 %cull.v1, i32 0)", out)


@needs_text
class Degenerate(unittest.TestCase):
    def test_front_end_round_trip(self):
        calls = []

        def tool(directory, *args):
            calls.append(args)
            if "-S" in args:
                (directory / "culled.ll").write_text(MODULE)
            else:
                text = (directory / "degenerate.ll").read_text()
                assert meshcull.CULLED not in text
                (directory / "degenerate.air").write_bytes(bitcode())

        with tempfile.TemporaryDirectory() as tmp:
            out = meshcull.degenerate(Path(tmp) / "cull", bitcode(), "ms", tool)
        self.assertEqual(out, bitcode())
        common = ("metal", "-target", TRIPLE, "-Xclang", "-disable-llvm-passes", "-x", "ir")
        self.assertEqual(calls, [(*common, "-S", "-emit-llvm", "culled.air", "-o", "culled.ll"),
                                 (*common, "-c", "degenerate.ll", "-o", "degenerate.air")])

    def test_a_changed_triple_is_refused(self):
        def tool(directory, *args):
            if "-S" in args:
                (directory / "culled.ll").write_text(MODULE.replace(TRIPLE, "air64_v28-apple-macosx26.0.0"))

        with tempfile.TemporaryDirectory() as tmp, self.assertRaisesRegex(ValueError, "does not keep target"):
            meshcull.degenerate(Path(tmp) / "cull", bitcode(), "ms", tool)

    def test_a_module_that_still_culls_is_refused(self):
        def tool(directory, *args):
            if "-S" in args:
                (directory / "culled.ll").write_text(MODULE)
            else:
                (directory / "degenerate.air").write_bytes(bitcode() + b"air.primitive_culled")

        with tempfile.TemporaryDirectory() as tmp, self.assertRaisesRegex(ValueError, "unexpected rewritten module"):
            meshcull.degenerate(Path(tmp) / "cull", bitcode(), "ms", tool)


if __name__ == "__main__":
    unittest.main()
