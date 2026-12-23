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


# Written for these tests, no compiler output: a fan of 5 triangles around vertex 0, a thread for each of its 7 vertices;
# the first five threads write a triangle too, culled when its bit in the buffer's word is set. meshcull.py finds its way by
# the line of the target, attribute groups (the function's, and one behind each index call) and numbered metadata, so
# those have the form AIR text gives them; the names are the test's own. numbered() makes the form without names.
MODULE = """\
source_filename = "ms"
%fan = type opaque
target triple = "air64_v28-apple-ios26.0.0-simulator"

!air.mesh = !{!30}
!30 = !{void (%fan addrspace(7)*, i32, i32 addrspace(2)*)* @ms, !31, !32}
!31 = !{}
!32 = !{!33, !34, !35}
!33 = !{i32 0, !"air.mesh", !36, !"air.arg_name", !"out"}
!34 = !{i32 1, !"air.thread_index_in_threadgroup", !"air.arg_type_name", !"uint", !"air.arg_name", !"who"}
!35 = !{i32 2, !"air.buffer", !"air.location_index", i32 0, i32 1, !"air.read", !"air.address_space", i32 2, !"air.arg_name", !"hidden"}
!36 = !{!"air.mesh_type_info", !37, !38, i32 7, i32 5, !"air.triangle"}
!37 = !{!39}
!38 = !{!40, !41}
!39 = !{!"air.position", !"air.arg_name", !"corner"}
!40 = !{!"air.primitive_culled", !"air.arg_name", !"gone"}
!41 = !{!"air.mesh_primitive_data", i32 0, !"shade", !"air.arg_name", !"shade"}

attributes #4 = { nounwind "written-for"="test_meshcull" }
attributes #5 = { nounwind }

declare void @air.set_index_mesh(%fan addrspace(7)*, i32, i8)
declare void @air.set_primitive_culled_mesh(%fan addrspace(7)*, i32, i1)
declare void @air.set_primitive_data_mesh.f32(%fan addrspace(7)*, i32, i32, float)
declare void @air.set_primitive_count_mesh(%fan addrspace(7)*, i32)
declare void @air.set_position_mesh(%fan addrspace(7)*, i32, <4 x float>)

define void @ms(%fan addrspace(7)* %out, i32 %who, i32 addrspace(2)* "air-buffer-no-alias" %hidden) #4 {
begin:
  %x = uitofp i32 %who to float
  %corner = insertelement <4 x float> zeroinitializer, float %x, i32 0
  call void @air.set_position_mesh(%fan addrspace(7)* %out, i32 %who, <4 x float> %corner)
  %has_triangle = icmp ult i32 %who, 5
  br i1 %has_triangle, label %triangle, label %idle

idle:
  ret void

triangle:
  %word = load i32, i32 addrspace(2)* %hidden, align 4
  %bit = shl i32 1, %who
  %set = and i32 %word, %bit
  %gone = icmp ne i32 %set, 0
  call void @air.set_primitive_culled_mesh(%fan addrspace(7)* %out, i32 %who, i1 %gone)
  call void @air.set_primitive_data_mesh.f32(%fan addrspace(7)* %out, i32 0, i32 %who, float %x)
  %first = mul i32 %who, 3
  %second = add i32 %first, 1
  %third = add i32 %first, 2
  %rim = trunc i32 %second to i8
  %near = trunc i32 %who to i8
  %far = add i8 %near, 2
  call void @air.set_index_mesh(%fan addrspace(7)* %out, i32 %third, i8 %far) #5
  tail call void @air.set_index_mesh(%fan addrspace(7)* %out, i32 %second, i8 %near) #5
  call void @air.set_index_mesh(%fan addrspace(7)* %out, i32 %first, i8 0) #5
  call void @air.set_primitive_count_mesh(%fan addrspace(7)* %out, i32 5)
  ret void
}
"""


def numbered(text, keep=()):
    """(the module with its function's parameters, blocks and values called by number, as in AIR text where nothing has a
    name: counted in their order, the first block without its label; the name of each number). `keep`: parameters that
    keep their names and take no number."""
    fn = function(text)
    names = [n for n in re.findall(r"%([\w.]+)[,)]", fn[0]) if n not in keep]
    for line in fn[1:]:
        m = re.match(r"  %([\w.]+) = |([\w.]+):$", line)
        if m:
            names.append(m[1] or m[2])

    def number(m):
        return f"{m[1]}{names.index(m[2])}" if m[2] in names else m[0]
    plain = [re.sub(r"^()([\w.]+)(?=:$)", number, re.sub(r"(%)([\w.]+)", number, line)) for line in fn]
    del plain[1]
    return text.replace("\n".join(fn), "\n".join(plain)), names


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
        used |= set(re.findall(r"%[-\w.$]+", code.split(" = ", 1)[-1])) - {"%fan"}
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
        self.assertIn("\n!38 = !{!41}\n", out)
        # The flag goes to the flag array, clamped to its spare slot.
        self.assertIn("%cull.0.in = icmp ult i32 %who, 5", text)
        self.assertIn("%cull.0.at = select i1 %cull.0.in, i32 %who, i32 5", text)
        self.assertIn("%cull.0.val = zext i1 %gone to i8", text)
        self.assertIn("@__mesh_culled_flags = internal unnamed_addr addrspace(3) global [6 x i8] undef", out)
        self.assertIn("@__mesh_written_indices = internal unnamed_addr addrspace(3) global [16 x i8] undef", out)
        # Every index write is kept and also stored to the index array.
        for n, (at, value) in enumerate([("%third", "%far"), ("%second", "%near"), ("%first", "0")], 1):
            self.assertIn(f"%cull.{n}.at = select i1 %cull.{n}.in, i32 {at}, i32 15", text)
            self.assertEqual(text.count(f"store i8 {value}, i8 addrspace(3)* %cull.{n}.ptr, align 1"), 1)
        writes = [l for l in fn if "call void @air.set_index_mesh(" in l]
        self.assertEqual(len(writes), 6)
        self.assertEqual(writes[:3], [l for l in MODULE.split("\n") if "call void @air.set_index_mesh(" in l])
        # All three indices of a culled triangle become the first one written for it (0 when none was: the clear
        # loop zeroes the index array too), after a barrier at the one exit.
        self.assertEqual(text.count("call void @air.wg.barrier(i32 2, i32 1)"), 2)
        self.assertEqual([l.strip() for l in fn if l.strip().startswith("ret ")], ["ret void"])
        self.assertEqual(text.count("br label %cull.exit"), 2)
        self.assertIn("%cull.i0 = mul nuw nsw i32 %cull.p, 3", text)
        self.assertEqual([w.strip() for w in writes[3:]], [
            f"tail call void @air.set_index_mesh(%fan addrspace(7)* nocapture %out, i32 %cull.i{k}, i8 %cull.v) #5"
            for k in range(3)])
        self.assertIn("%cull.c.i0 = mul nuw nsw i32 %cull.c, 3", text)
        for k in range(3):
            self.assertIn(f"  %cull.c.w{k} = getelementptr inbounds [16 x i8], [16 x i8] addrspace(3)* "
                          f"@__mesh_written_indices, i32 0, i32 %cull.c.i{k}\n"
                          f"  store i8 0, i8 addrspace(3)* %cull.c.w{k}, align 1", text)
        # Clear loop and fix loop stride by threads_per_threadgroup, a new argument here.
        self.assertTrue(fn[0].startswith("define void @ms(%fan addrspace(7)* %out, i32 %who, "))
        self.assertTrue(fn[0].endswith(", i32 noundef %cull.tpg) #6 {"))
        self.assertIn("%cull.c.next = add i32 %cull.c, %cull.tpg", text)
        self.assertIn("%cull.p.next = add i32 %cull.p, %cull.tpg", text)
        self.assertIn("!30 = !{void (%fan addrspace(7)*, i32, i32 addrspace(2)*, i32)* @ms, !31, !32}", out)
        self.assertIn("!32 = !{!33, !34, !35, !42}", out)
        self.assertIn('!42 = !{i32 3, !"air.threads_per_threadgroup", !"air.arg_type_name", !"uint", '
                      '!"air.arg_name", !"__tpg"}', out)
        # The function has barriers now: convergent, in a group of its own.
        self.assertIn('attributes #6 = { convergent nounwind "written-for"="test_meshcull" }', out)
        self.assertIn('attributes #4 = { nounwind "written-for"', out)
        self.assertIn("declare void @air.wg.barrier(i32, i32) local_unnamed_addr #8", out)
        # The entry block now starts with the clear of the flags; the old one follows by its own name.
        self.assertEqual(fn[1], "cull.entry:")
        self.assertIn("  br label %begin", fn)
        self.assertIn("begin:", fn)

    # A ushort thread index (widened), a uint3 threads_per_threadgroup (its x strides) and a mesh with an attribute.
    # The rewrite is text-level: the body's own uses of the index keep their types here.
    BUILTINS = [(" %out, i32 %who, i32 addrspace(2)*", " noundef %out, i16 %who, i32 addrspace(2)*"),
                (" %hidden) #4", " %hidden, <3 x i32> %size) #4"),
                ("addrspace(7)*, i32, i32 addrspace(2)*)* @ms", "addrspace(7)*, i16, i32 addrspace(2)*, <3 x i32>)* @ms"),
                ("!32 = !{!33, !34, !35}", "!32 = !{!33, !34, !35, !42}"), ('!"uint", !"air.arg_name", !"who"}',
                 '!"ushort", !"air.arg_name", !"who"}\n!42 = !{i32 3, !"air.threads_per_threadgroup", !"air.arg_type_name", '
                 '!"uint3", !"air.arg_name", !"size"}')]
    DEBUG = [(") #4 {", ") #4 !dbg !50 {"), ("  %x = uitofp i32 %who to float\n",
                                            "  %x = uitofp i32 %who to float\n  %room = alloca [4 x float], align 4\n")]

    def changed(self, *changes):
        module = MODULE
        for old, new in changes:
            self.assertEqual(module.count(old), 1, old)
            module = module.replace(old, new)
        return module

    def test_existing_builtins_are_used(self):
        out = meshcull.rewrite(self.changed(*self.BUILTINS), "ms")
        fn = function(out)
        text = "\n".join(fn)
        self.assertNotIn("__tpg", out)
        self.assertNotIn("__tid", out)
        self.assertEqual(fn[1:4], ["cull.entry:", "  %cull.tid = zext i16 %who to i32",
                                   "  %cull.tpg.x = extractelement <3 x i32> %size, i32 0"])
        self.assertIn("%cull.c = phi i32 [ %cull.tid, %cull.entry ], [ %cull.c.next, %cull.clear.body ]", text)
        self.assertIn("%cull.p.next = add i32 %cull.p, %cull.tpg.x", text)
        self.assertIn("(%fan addrspace(7)*, i16, i32 addrspace(2)*, <3 x i32>)* @ms", out)
        self.assertIn("call void @air.set_index_mesh(%fan addrspace(7)* nocapture %out, i32 %cull.i0, i8 %cull.v) #5", text)
        self.assertIn("begin:", fn)

    def test_debug_attachments_and_allocas(self):
        fn = function(meshcull.rewrite(self.changed(*self.DEBUG), "ms"))
        self.assertTrue(fn[0].endswith(") #6 !dbg !50 {"))
        # The alloca moves to the new entry block; the old entry block keeps the rest.
        self.assertEqual(fn[1:3], ["cull.entry:", "  %room = alloca [4 x float], align 4"])
        self.assertEqual(fn[fn.index("begin:") + 1:][:2], [
            "  %x = uitofp i32 %who to float", "  %corner = insertelement <4 x float> zeroinitializer, float %x, i32 0"])

    def test_a_function_without_names(self):
        # Its numbers become names of the rewrite's own (LLVM wants numbers in order, and new blocks go before the old),
        # the first block gets the label it lacked, and all else is as with names.
        for module, keep in [(MODULE, ()), (self.changed(*self.BUILTINS), ("size",)), (self.changed(*self.DEBUG), ())]:
            plain, names = numbered(module, keep)
            self.assertRegex(plain, r"define void @ms\(%fan addrspace\(7\)\* (noundef )?%0, ")
            self.assertNotIn("begin", plain)
            out = meshcull.rewrite(plain, "ms")
            undefined, missing = check_ssa(function(out))
            self.assertEqual((undefined, missing), (set(), set()))
            self.assertIn("cull.v3:", function(out))
            out = re.sub(r"%cull\.v(\d+)\b", lambda m: f"%{names[int(m[1])]}", out)
            self.assertEqual(re.sub(r"(?m)^cull\.v(\d+):", lambda m: f"{names[int(m[1])]}:", out), meshcull.rewrite(module, "ms"))

    def test_refusals(self):
        def before(line):
            return self.changed(("  %first = mul", f"  {line}\n  %first = mul"))
        cases = {
            "line topology": self.changed(('!"air.triangle"', '!"air.line"')),
            "point topology": self.changed(('!"air.triangle"', '!"air.point"')),
            "reaches something other": before("call void @helper(%fan addrspace(7)* %out)"),
            "unexpected index intrinsic": before("call void @air.set_indices_mesh(%fan addrspace(7)* %out, i32 0)"),
            "without an index write": re.sub(r"  (tail )?call void @air\.set_index_mesh\(.*\n", "", MODULE),
            "opaque-pointer": self.changed(("define void @ms(%fan addrspace(7)*", "define void @ms(ptr addrspace(7)")),
            "no \\[\\[primitive_culled\\]\\] member": self.changed(("!38 = !{!40, !41}", "!38 = !{!41}")),
            "not found": self.changed(("@ms(", "@other(")),
            "taken": before("%cull.x = add i32 0, 0"),
        }
        for reason, module in cases.items():
            with self.subTest(reason=reason), self.assertRaisesRegex(ValueError, reason):
                meshcull.rewrite(module, "ms")

    def test_other_mesh_intrinsics_are_kept(self):
        line = "  call void @air.set_render_target_array_index_mesh(%fan addrspace(7)* %out, i32 %who, i32 0)"
        out = meshcull.rewrite(self.changed(("  %first = mul", f"{line}\n  %first = mul")), "ms")
        for kept in (line, "  call void @air.set_primitive_data_mesh.f32(%fan addrspace(7)* %out, i32 0, i32 %who, float %x)"):
            self.assertIn(kept, function(out))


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
