"""CPU-only tests of the runtime-library link of Shader ML tensor_ops kernels (runtimelib.py) and of the
compute pipeline paths it feeds (batch.runtime_link, compute.inspect, extract). All modules, archives,
objects and tables are synthetic."""
import os
from pathlib import Path
import plistlib
from struct import pack, pack_into
import tempfile
import unittest
from unittest.mock import Mock, patch

import batch
import compute
import dylib
import extract
import runtimelib
from test_compute import MODULE, flatbuffer, kernel, mtlb
from test_tensor import plan_of, tensor_kernel

IMPL = "__ops_impl_matmul_f16"
HELPER = "__ops_impl_helper"
TRIPLE = 'target triple = "air64_v29-apple-ios27.3.0-simulator"'


def module(version=(2, 8, 0), triple=TRIPLE, declares=()):
    lines = [TRIPLE if triple is None else triple, ""]
    lines += list(declares)
    lines += ["", "!air.version = !{!7}", f"!7 = !{{i32 {version[0]}, i32 {version[1]}, i32 {version[2]}}}", ""]
    return "\n".join(lines)


def external(name, rest=""):
    symbol = f'"{name}"' if " " in name else name
    return f"declare void @{symbol}(i8*){rest}{runtimelib.SECTION}"


class TextTests(unittest.TestCase):
    def test_externals(self):
        ll = module(declares=[external(IMPL), external("quoted name", " local_unnamed_addr #3"),
                              "declare i32 @air.get_simdgroup_size.i32() #1",
                              'declare void @other(i8*) section "elsewhere"', "declare void @plain(i8*)"])
        self.assertEqual(runtimelib.externals(ll), [IMPL, "quoted name"])
        self.assertEqual(runtimelib.unresolved(ll), [IMPL, "other", "plain", "quoted name"])
        many = module(declares=[external(f"f{i}") for i in range(runtimelib.MAX_FUNCTIONS + 1)])
        with self.assertRaisesRegex(ValueError, "runtime functions in one kernel"):
            runtimelib.externals(many)

    def test_expose(self):
        ll = module(declares=[external(IMPL), external(HELPER)])
        out = runtimelib.expose(ll, [IMPL])
        self.assertIn(f"declare void @{IMPL}(i8*)\n", out)
        self.assertIn(external(HELPER), out)
        with self.assertRaisesRegex(ValueError, "without their declarations"):
            runtimelib.expose(ll, [IMPL, "missing"])

    def test_retarget(self):
        out = runtimelib.retarget(module((2, 8, 0)))
        self.assertIn("!7 = !{i32 2, i32 9, i32 0}", out)
        self.assertEqual(runtimelib.retarget(module((2, 9, 0))), module((2, 9, 0)))
        with self.assertRaisesRegex(ValueError, r"kernel AIR 2\.10\.0 is newer than the runtime's 2\.9"):
            runtimelib.retarget(module((2, 10, 0)))
        with self.assertRaisesRegex(ValueError, "one triple and one version"):
            runtimelib.retarget(module(triple='target triple = "x86_64-apple-macosx"'))
        with self.assertRaisesRegex(ValueError, "unreadable AIR version"):
            runtimelib.retarget(module().replace("!7 = !{i32 2, i32 8, i32 0}", "!7 = !{!\"2.8\"}"))

    def test_inline_late(self):
        ll = "\n".join([
            f"attributes #1 = {{ convergent noinline nounwind {runtimelib.LATE_INLINE} }}",
            f"attributes #2 = {{ noinline {runtimelib.LATE_INLINE}=\"1\" }}",
            'attributes #3 = { noinline nounwind "x-noinline" }',
            "  call void @f() noinline"])
        out, n = runtimelib.inline_late(ll)
        self.assertEqual(n, 2)
        lines = out.split("\n")
        self.assertIn(" alwaysinline nounwind", lines[0])
        self.assertTrue(lines[1].startswith("attributes #2 = { alwaysinline "))
        self.assertEqual(lines[2:], ll.split("\n")[2:])

    def test_fold_simd_width(self):
        ll = "  %3 = tail call i32 @air.get_simdgroup_size.i32() #4\n  %4 = call i16 @air.get_simdgroup_size.i16()\n"
        out, n = runtimelib.fold_simd_width(ll)
        self.assertEqual((out, n), ("  %3 = add i32 32, 0\n  %4 = add i16 32, 0\n", 2))
        with self.assertRaisesRegex(ValueError, "unsupported air.get_simdgroup_size call"):
            runtimelib.fold_simd_width("  %3 = call i32 @air.get_simdgroup_size.i32(i32 1)\n")

    def test_fold_constants(self):
        ll = ("  %1 = tail call i64 @air.require_constant.i64(i64 -16) #9\n"
              "  %2 = call i1 @air.require_constant.i1(i1 true)\n")
        out, n = runtimelib.fold_constants(ll)
        self.assertEqual((out, n), ("  %1 = add i64 -16, 0\n  %2 = add i1 true, 0\n", 2))
        with self.assertRaisesRegex(ValueError, r"needs 1 compile-time constants that only fold on the device's "
                                                r"compiler \(air.require_constant of a non-literal\)"):
            runtimelib.fold_constants(ll + "  %3 = call i64 @air.require_constant.i64(i64 %2)\n")

    def test_drop_stack_saves(self):
        body = ("define void @{0}() {{\n  %s = tail call i8* @llvm.stacksave()\n  %s.1 = add i32 1, 0\n"
                "  br label %x\nx:\n  tail call void @llvm.stackrestore(i8* %s)\n  ret void\n}}\n")
        ll = body.format("k") + "\n" + body.format("h") + "\ndeclare i8* @llvm.stacksave()\n"
        out, n = runtimelib.drop_stack_saves(ll)
        self.assertEqual(n, 2)
        self.assertNotIn("call i8* @llvm.stacksave", out)
        self.assertNotIn("@llvm.stackrestore(", out)
        self.assertEqual(out.count("%s.1 = add i32 1, 0"), 2)
        self.assertIn("declare i8* @llvm.stacksave()", out)
        used = body.format("k").replace("  ret void", "  store i8* %s, i8** null\n  ret void")
        with self.assertRaisesRegex(ValueError, "saved stack pointer with uses besides its restores"):
            runtimelib.drop_stack_saves(used)
        self.assertEqual(runtimelib.drop_stack_saves(module()), (module(), 0))


def ar_member(name, data):
    """One BSD ar member; names past 16 bytes take the #1/<length> form."""
    if len(name) > 16 or " " in name:
        raw = name.encode() + bytes(-len(name) % 8)
        head, data = f"#1/{len(raw)}", raw + data
    else:
        head = name
    return (f"{head:<16}{0:<12}{0:<6}{0:<6}{644:<8}{len(data):<10}".encode() + b"`\n" + data
            + (b"\n" if len(data) % 2 else b""))


def symbol_index(names, wide):
    word = "<Q" if wide else "<I"
    size = 8 if wide else 4
    strings = b"".join(n.encode() + b"\0" for n in names)
    offsets = [strings.index(n.encode() + b"\0") for n in names]
    entries = b"".join(pack(word, at) + pack(word, 0) for at in offsets)
    return pack(word, len(entries)) + entries + pack(word, len(strings)) + strings


def archive(names, wide=True, name=None):
    name = name or ("__.SYMDEF_64 SORTED" if wide else "__.SYMDEF")
    return b"!<arch>\n" + ar_member(name, symbol_index(names, wide)) + ar_member("member.air", MODULE)


class ArchiveTests(unittest.TestCase):
    def test_symbols(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "lib.rtlib"
            for wide in (True, False):
                path.write_bytes(archive([IMPL, HELPER, "_x"], wide))
                self.assertEqual(runtimelib.archive_symbols(path), {IMPL, HELPER, "_x"})
            path.write_bytes(b"!<arch>\n" + ar_member("member.air", MODULE))
            with self.assertRaisesRegex(ValueError, "has no symbol index"):
                runtimelib.archive_symbols(path)
            path.write_bytes(MODULE * 32)
            with self.assertRaisesRegex(ValueError, "is not an ar archive"):
                runtimelib.archive_symbols(path)
            bad = bytearray(archive([IMPL]))
            pack_into("<Q", bad, 8 + 60 + 24, 7)    # the entries' byte count: not whole entries
            path.write_bytes(bytes(bad))
            with self.assertRaisesRegex(ValueError, "invalid symbol index"):
                runtimelib.archive_symbols(path)


def runtime(root, version="27.3", name="iPhone OS", libraries=None):
    plist = root / runtimelib.VERSION_PLIST
    plist.parent.mkdir(parents=True)
    plist.write_bytes(plistlib.dumps({"ProductName": name, "ProductVersion": version}))
    for path, names in (libraries or {}).items():
        (root / path).parent.mkdir(parents=True, exist_ok=True)
        (root / path).write_bytes(archive(names))
    return root


TENSOR_OPS = "System/Library/Frameworks/Ops.framework/Resources/libOps.rtlib"
PRIVATE = "System/Library/PrivateFrameworks/Low.framework/Resources/libLow.rtlib"


class RuntimeTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.tmp = Path(temp.name)

    def test_root_and_target(self):
        root = runtime(self.tmp / "runtimes/ios-27.3-X/RuntimeRoot")
        with patch.object(runtimelib, "RUNTIMES", self.tmp / "runtimes"), patch.dict(os.environ, clear=True):
            self.assertEqual(runtimelib.runtime_root(), root)
            self.assertEqual(runtimelib.target(root), "air64-apple-ios27.3-simulator")
            runtime(self.tmp / "runtimes/ios-28.0-Y/RuntimeRoot", "28.0")
            with self.assertRaisesRegex(ValueError, "2 iOS runtimes for the runtime libraries: set ISIM_RUNTIME_ROOT"):
                runtimelib.runtime_root()
            with patch.dict(os.environ, {"ISIM_RUNTIME_ROOT": str(root)}):
                self.assertEqual(runtimelib.runtime_root(), root)
            with self.assertRaisesRegex(ValueError, "is not a runtime root"):
                runtimelib.runtime_root(self.tmp)
        mac = runtime(self.tmp / "mac", name="macOS")
        with self.assertRaisesRegex(ValueError, "runtime is not an iOS runtime"):
            runtimelib.target(mac)

    def test_resolve(self):
        root = runtime(self.tmp / "root", libraries={TENSOR_OPS: [IMPL, HELPER], PRIVATE: ["low"]})
        self.assertEqual(runtimelib.archives(root), [root / TENSOR_OPS, root / PRIVATE])
        self.assertEqual(runtimelib.resolve([IMPL, "low"], root), {IMPL: root / TENSOR_OPS, "low": root / PRIVATE})
        with self.assertRaisesRegex(ValueError, "no runtime library defines absent, gone"):
            runtimelib.resolve([IMPL, "gone", "absent"], root)


def symbol(name, kind):
    return (name, kind, 0, 0)


UNDEFINED = dylib.N_UNDF | dylib.N_EXT
BRANCH = (dylib.RELOC_BRANCH, 1, 0, 1)


class CallsTests(unittest.TestCase):
    def calls(self, symbols, relocations, loads=()):
        sections = [(b"__TEXT", b"__text", 0, bytes(64), relocations)]
        with patch("extract.section", Mock(return_value=(b"inner",))), \
                patch("dylib.macho", Mock(return_value=(sections, symbols, list(loads), None))) as macho:
            out = runtimelib.calls(b"gpubin", "g15s")
        macho.assert_called_once_with(b"inner", extract.CHIPS["g15s"], dylib.OBJECT)
        return out

    def test_calls(self):
        symbols = [symbol(b"_agc.main", dylib.N_SECT | dylib.N_EXT), symbol(b"___ops_b", UNDEFINED),
                   symbol(b"___ops_a", UNDEFINED), symbol(b"_agc.const_sampler_heap_index_x", UNDEFINED)]
        relocations = [(16, 1, *BRANCH[1:4], BRANCH[0]), (32, 2, *BRANCH[1:4], BRANCH[0]),
                       (40, 3, 0, 2, 1, dylib.RELOC_SAMPLER_HEAP_INDEX)]
        self.assertEqual(self.calls(symbols, relocations), ["__ops_a", "__ops_b"])
        # A kernel with dynamic libraries calls them, not the runtime (dylib.imports).
        self.assertEqual(self.calls(symbols, relocations, [b"libd.metallib"]), [])
        self.assertEqual(self.calls(symbols[:1], []), [])
        with self.assertRaisesRegex(ValueError, "unexpected undefined call symbol"):
            self.calls([symbol(b"bare", UNDEFINED)], [(0, 0, *BRANCH[1:4], BRANCH[0])])


class LinkTests(unittest.TestCase):
    """runtimelib.link through a fake toolchain: the order of the steps, what each one is given and the
    files it leaves."""

    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.tmp = Path(temp.name)
        self.root = runtime(self.tmp / "root", libraries={TENSOR_OPS: [IMPL, HELPER]})
        self.out = self.tmp / "out"
        self.out.mkdir()
        self.kernel = module(declares=[external(IMPL), "declare i32 @air.get_simdgroup_size.i32()"]) + (
            "define void @k() {\n  %1 = call i32 @air.get_simdgroup_size.i32()\n  ret void\n}\n"
            f"attributes #1 = {{ noinline {runtimelib.LATE_INLINE} }}\n")
        self.linked = self.kernel.replace(external(IMPL) + "\n", "")
        self.optimized = "define void @k() {\n  %1 = call i64 @air.require_constant.i64(i64 2)\n  ret void\n}\n"
        self.steps = []

    def tool(self, directory, name, *args):
        self.assertEqual(directory, self.out)
        self.steps.append((name, args))
        out = directory / args[args.index("-o") + 1]
        source = args[args.index("-o") - 1]
        if name == "metallib":
            out.write_bytes(b"final library")
        elif "-S" in args and source in ("rt-kernel.air", "rt-declared.air"):
            out.write_text(self.kernel)
        elif "-S" in args and source == "rt-linked.air":
            out.write_text(self.linked)
        elif "-S" in args:
            self.inlined = (directory / source).read_text()
            out.write_text(self.optimized)
        elif "-c" in args and source == "rt-folded.ll":
            self.folded = (directory / source).read_text()
            out.write_bytes(b"final")
        elif "-c" in args:
            self.exposed = (directory / source).read_text()
            out.write_bytes(b"exposed")
        else:
            out.write_bytes(b"linked library")

    def function_air(self, data, stage, name):
        self.assertEqual((data, stage, name), (b"linked library", "compute", "k"))
        return b"linked module"

    def link(self):
        return runtimelib.link(self.out, b"kernel module", "k", self.tool, self.function_air, self.root)

    def test_link(self):
        summary = self.link()
        self.assertEqual(summary, dict(functions=[IMPL], target="air64-apple-ios27.3-simulator",
                                       libraries=[TENSOR_OPS], late_inlined=1, simd_width_folded=1,
                                       constants_folded=1, stack_saves_dropped=0))
        ir = ("-target", "air64-apple-ios27.3-simulator", "-x", "ir")
        keep = ("-Xclang", "-disable-llvm-passes")
        self.assertEqual(self.steps, [
            ("metal", (*ir, "-S", "-emit-llvm", *keep, "rt-kernel.air", "-o", "rt-kernel.ll")),
            ("metal", (*ir, "-c", *keep, "rt-exposed.ll", "-o", "rt-exposed.air")),
            ("metal", ("-target", "air64-apple-ios27.3-simulator", "rt-exposed.air", str(self.root / TENSOR_OPS),
                       "-o", "rt-linked.metallib")),
            ("metal", (*ir, "-S", "-emit-llvm", *keep, "rt-linked.air", "-o", "rt-linked.ll")),
            ("metal", (*ir, "-S", "-emit-llvm", "-O2", "rt-inline.ll", "-o", "rt-opt.ll")),
            ("metal", (*ir, "-c", "-O2", "rt-folded.ll", "-o", "rt-final.air")),
            ("metallib", ("rt-final.air", "-o", "pipeline.metallib"))])
        self.assertIn(f"declare void @{IMPL}(i8*)\n", self.exposed)
        self.assertIn("!7 = !{i32 2, i32 9, i32 0}", self.exposed)
        self.assertIn("  %1 = add i32 32, 0\n", self.inlined)
        self.assertIn("attributes #1 = { alwaysinline ", self.inlined)
        self.assertIn("  %1 = add i64 2, 0\n", self.folded)
        # The archive is only read in place: the directory keeps the library and nothing else.
        self.assertEqual(sorted(p.name for p in self.out.iterdir()), ["pipeline.metallib"])

    def test_declared(self):
        self.assertEqual(runtimelib.declared(self.out, b"kernel module", self.tool, self.root), [IMPL])
        self.assertEqual(self.steps, [("metal", ("-target", "air64-apple-ios27.3-simulator", "-x", "ir", "-S",
                                                 "-emit-llvm", "-Xclang", "-disable-llvm-passes", "rt-declared.air",
                                                 "-o", "rt-declared.ll"))])
        self.assertEqual(list(self.out.iterdir()), [])

    def test_refusals(self):
        self.kernel = module(declares=["declare void @plain(i8*)"])
        with self.assertRaisesRegex(ValueError, "kernel calls undefined functions its AIR does not leave to "
                                                "the runtime"):
            self.link()
        self.kernel = module(declares=[external("unknown")])
        with self.assertRaisesRegex(ValueError, "no runtime library defines unknown"):
            self.link()
        self.kernel = module(declares=[external(IMPL)])
        self.linked = module(declares=[f"declare void @{HELPER}(i8*)"])
        with self.assertRaisesRegex(ValueError, f"runtime link left {HELPER} undefined"):
            self.link()


class BatchTests(unittest.TestCase):
    """batch.runtime_link: when it relinks a kernel and what it refuses."""

    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        root = Path(temp.name)
        self.path = root / "7b.txt"
        self.module = MODULE + b"kernel k"
        self.library = mtlb([("other", 2, MODULE + b"kernel other"), ("k", 2, self.module)])
        self.path.with_name("7b-compute.metallib").write_bytes(self.library)
        self.out = root / "out"
        self.out.mkdir()
        self.native = ("applegpu-nt", "pipeline.metallib")

    def run_link(self, pipeline, calls, summary=None, failed=None, declared=()):
        info = {"function": "k"}
        self.row = {"linked": False, "stages": {"compute": info}}
        if not failed:
            (self.out / "pipeline.gpubin").write_bytes(b"first")
        tool = Mock(side_effect=lambda d, *a: (d / "pipeline.gpubin").write_bytes(b"relinked"))
        link = Mock(return_value=summary or dict(functions=["__ops_a"]))
        functions = Mock(return_value=list(declared))
        with patch.object(batch, "runtime_calls", Mock(side_effect=calls)), \
                patch.object(batch, "runtime_functions", functions), \
                patch.object(batch, "tool", tool), patch.object(batch.runtimelib, "link", link):
            data = batch.runtime_link(self.path, pipeline, "g15s", self.out, self.row, self.native, failed)
        return data, info, tool, link, functions

    def test_plain_kernel_is_unchanged(self):
        data, info, tool, link, functions = self.run_link({}, [[]])
        self.assertEqual((data, info), (b"first", {"function": "k"}))
        self.assertFalse(self.row["linked"])  # Apple's linker never ran
        tool.assert_not_called()
        link.assert_not_called()
        functions.assert_not_called()

    def test_relink(self):
        data, info, tool, link, _ = self.run_link({"constants": []}, [["__ops_a"], []])
        self.assertEqual(data, b"relinked")
        self.assertEqual(info["runtime_link"], dict(functions=["__ops_a"]))
        self.assertTrue(self.row["linked"])
        self.assertEqual(link.call_args.args[:3], (self.out, self.module, "k"))
        tool.assert_called_once_with(self.out, *self.native)

    def test_failed_first_compile(self):
        """A kernel whose runtime functions size its thread storage fails its first compile: its AIR
        names the functions to link. Any other failure stands as it was."""
        failed = ValueError("applegpu-nt: error: unsupported body")
        data, info, tool, link, functions = self.run_link({}, [[]], failed=failed, declared=["__ops_a", "__ops_b"])
        self.assertEqual((data, info["runtime_link"]), (b"relinked", dict(functions=["__ops_a"])))
        functions.assert_called_once_with(self.out, self.module)
        tool.assert_called_once_with(self.out, *self.native)
        with self.assertRaises(ValueError) as caught:
            self.run_link({}, [], failed=failed)
        self.assertIs(caught.exception, failed)
        with self.assertRaises(ValueError) as caught:
            self.run_link({"linked_functions": ["f"]}, [], failed=failed)
        self.assertIs(caught.exception, failed)
        row = {"stages": {"compute": {"function": "missing"}}}
        with patch.object(batch, "runtime_functions", Mock(return_value=["__ops_a"])), \
                self.assertRaises(ValueError) as caught:
            batch.runtime_link(self.path, {}, "g15s", self.out, row, self.native, failed)
        self.assertIs(caught.exception, failed)
        with self.assertRaisesRegex(ValueError, "Shader ML runtime calls beside linked functions are not carried"):
            self.run_link({"linked_functions": ["f"]}, [], failed=failed, declared=["__ops_a"])

    def test_refusals(self):
        cases = [({"linked_functions": ["f"]}, "beside linked functions"),
                 ({"private_functions": ["f"]}, "beside linked functions"),
                 ({"constants": [{"index": 0}]}, "with function constants")]
        for pipeline, error in cases:
            with self.subTest(error=error), self.assertRaisesRegex(ValueError, f"Shader ML runtime calls {error} "
                                                                               "are not carried"):
                self.run_link(pipeline, [["__ops_a"]])
        with self.assertRaisesRegex(ValueError, "kernel AIR and compiled object name different runtime functions"):
            self.run_link({}, [["__ops_a"]], dict(functions=["__ops_b"]))
        self.assertTrue(self.row["linked"])  # it ran, whatever came of it
        with self.assertRaisesRegex(ValueError, "runtime-linked kernel still calls undefined functions"):
            self.run_link({}, [["__ops_a"], ["__ops_a"]])
        self.path.with_name("7b-dylib.metallibs").write_bytes(b"")
        with self.assertRaisesRegex(ValueError, "Shader ML runtime calls beside dynamic libraries are not carried"):
            self.run_link({}, [["__ops_a"]])
        self.assertFalse(self.row["linked"])

    def test_compile_one_hands_a_failed_kernel_on(self):
        """compile_one passes a compute kernel's failed first compile to runtime_link, not up."""
        self.path.write_text("compute 0 multiple false stage_input None constants 0\ncompute: k\n")
        self.path.with_suffix(".state").write_text('{"constants": []}')
        failed = ValueError("applegpu-nt: error: unsupported body")
        stop = ValueError("runtime_link reached")
        link = Mock(side_effect=stop)
        with patch.object(batch, "tool", Mock(side_effect=failed)), patch.object(batch, "runtime_link", link), \
                self.assertRaises(ValueError) as caught:
            batch.compile_one(self.path, "g15s", self.out, {})
        self.assertIs(caught.exception, stop)
        self.assertIs(link.call_args.args[-1], failed)


class InspectTests(unittest.TestCase):
    def test_branching_constant_program(self):
        m, ld = tensor_kernel()
        base = plan_of(m, ld, {2: "tensor<float, dextents<int, 2>>"})
        m[26][0][0] = b"agc.main.constant_program.cfg"
        self.assertEqual(plan_of(m, ld, {2: "tensor<float, dextents<int, 2>>"}), base)
        m[26][0][0] = b"agc.main.constant_program.other"
        with self.assertRaisesRegex(ValueError, "unexpected constant program"):
            plan_of(m, ld, {2: "tensor<float, dextents<int, 2>>"})


class ExtractTests(unittest.TestCase):
    def extract(self, program, stage="compute", **kwargs):
        names = b"\0_agc.main\0" + b"_" + program + b"\0"
        table = pack("<IBBHQ", 1, 0x0F, 1, 0, 0x100 + 64) + pack("<IBBHQ", 11, 0x0F, 1, 0, 0x100)
        text = bytes(range(64)) + bytes(range(64, 80))
        section = Mock(side_effect=[(b"inner",), (text, 0x100, 1, (table, names))])
        with patch.object(extract, "section", section):
            return extract.extract(b"gpubin", "g15s", stage, **kwargs)

    def test_constant_program_names(self):
        for name in extract.CONSTANT_PROGRAMS:
            with self.subTest(name=name):
                self.assertEqual(self.extract(name, constant_program=True), bytes(range(64)))
                self.assertEqual(self.extract(name), bytes(range(64, 80)))
        self.assertEqual(self.extract(b"agc.main.constant_program.cfg", "vertex", constant_program=True),
                         bytes(range(64)))
        with self.assertRaisesRegex(ValueError, "missing constant program"):
            self.extract(b"agc.main.constant_program.x", constant_program=True)


if __name__ == "__main__":
    unittest.main()
