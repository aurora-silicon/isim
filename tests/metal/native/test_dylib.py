"""CPU-only tests of dynamic library linking (dylib.py). All code and tables are synthetic."""
from pathlib import Path
from struct import pack, pack_into
import tempfile
import unittest
from unittest.mock import Mock, patch

import batch
import dylib
from test_compute import MODULE, flatbuffer, mtlb
from test_relocate import WALKER, Decoder, RelocateTest, op, toy

MESA = Path("mesa")


def metallib(size=88):
    data = bytearray(b"MTLB" + bytes(size - 4))
    pack_into("<Q", data, 16, size)
    return bytes(data)


def library(functions, code, relocations=(), gprs=None, name=b"libd.metallib"):
    return dict(name=name, code=code, functions=functions, relocations=list(relocations),
                gprs=gprs or {f: 11 for f in functions})


class BundleTests(unittest.TestCase):
    def test_bundle(self):
        a, b = metallib(), metallib(96)
        self.assertEqual(dylib.bundle(pack("<I", 88) + a + pack("<I", 96) + b), [a, b])

    def test_refusals(self):
        a = metallib()
        cases = {
            "empty": b"",
            "truncated length": pack("<I", 88) + a + b"\0",
            "truncated library": pack("<I", 88) + a[:-1],
            "short library": pack("<I", 87) + a[:87],
            "wrong magic": pack("<I", 88) + b"MTLX" + a[4:],
            "wrong size": pack("<I", 96) + a + bytes(8),
            "too many": (pack("<I", 88) + a) * (dylib.MAX_LIBRARIES + 1),
        }
        for case, record in cases.items():
            with self.subTest(case), self.assertRaisesRegex(ValueError, "dynamic library"):
                dylib.bundle(record)


class MetadataTests(unittest.TestCase):
    def test_register_count(self):
        md = {0: {0: 11, 29: []}, 4: {0: 11, 12: []}}
        self.assertEqual(dylib.function_gprs(flatbuffer(md)), 11)
        # Absent vectors are empty ones.
        self.assertEqual(dylib.function_gprs(flatbuffer({0: {0: 12}, 4: {0: 12}})), 12)
        # A function with a loop.
        self.assertEqual(dylib.function_gprs(flatbuffer({0: {0: 14, 29: [], 33: 1},
                                                         4: {0: 14, 12: [], 15: 1}})), 14)

    def test_refusals(self):
        cases = [
            {0: {0: 11, 29: []}, 4: {0: 12, 12: []}},          # counts disagree
            {0: {0: 0}, 4: {0: 0}},                            # no registers
            {0: {0: 129}, 4: {0: 129}},                        # more than a thread has
            {0: {0: 11, 29: [{0: 1}]}, 4: {0: 11}},            # a resource
            {0: {0: 11}, 4: {0: 11, 12: [{0: 1}]}},
            {0: {0: 11, 31: 32}, 4: {0: 11}},                  # scratch
            {0: {0: 11}, 4: {0: 11, 19: 1}},                   # texture state
            {0: {0: 11}, 2: {0: 1}, 4: {0: 11}},
            {0: {0: 11, 33: 1}, 4: {0: 11}},                   # loop flags disagree
            {0: {0: 11, 33: 2}, 4: {0: 11, 15: 2}},
        ]
        for md in cases:
            with self.subTest(md=md), self.assertRaisesRegex(ValueError, "dylib function"):
                dylib.function_gprs(flatbuffer(md))


@patch("relocate.instructions", toy)
@patch("relocate.isa", lambda mesa, arch: (Decoder(), WALKER))
class LinkTests(unittest.TestCase):
    # A constant program, then main with two calls Apple left unresolved
    # (target 0) and a branch over the second.
    PROGRAM = op("N") * 2
    TEXT = PROGRAM + op("L", -4) + op("B", 20) + op("L", -24) + op("E")
    CALLS = [(4, b"g"), (24, b"f")]
    # f returns; g calls f, then returns; h is never called.
    CODE = op("R") + op("L", -4) + op("R") + op("N") + op("R")
    FUNCTIONS = {b"f": (0, 4), b"g": (4, 18), b"h": (18, 24)}

    def link(self, libraries, calls=CALLS):
        return dylib.link("g15s", self.TEXT, len(self.PROGRAM), calls, libraries, MESA)

    def test_link(self):
        gprs = {b"f": 11, b"g": 12, b"h": 40}
        linked, summary = self.link([library(self.FUNCTIONS, self.CODE, gprs=gprs)])
        self.assertEqual(linked[:4], self.PROGRAM)
        self.assertEqual(linked[38:64], op("N") * 13)
        self.assertEqual(linked[64:], self.CODE)
        self.assertEqual(RelocateTest.targets(None, linked),
                         [(4, "bl", 68), (14, "b", 34), (24, "bl", 64), (68, "bl", 64)])
        # Only the functions main can reach count: h never runs.
        self.assertEqual(summary, dict(gprs=24, libraries=["libd.metallib"], symbols=["f", "g"],
                                       kernel_bytes=38, linked_bytes=88))

    def test_only_called_libraries(self):
        # Each library a call names goes in once, in call order.
        f = library({b"f": (0, 4)}, op("R"), name=b"libf.metallib")
        g = library({b"g": (0, 4)}, op("R"), name=b"libg.metallib")
        unused = library({b"u": (0, 4)}, op("R"), name=b"libu.metallib")
        linked, summary = self.link([unused, f, g])
        self.assertEqual(summary["libraries"], ["libf.metallib", "libg.metallib"])
        self.assertEqual(RelocateTest.targets(None, linked), [(4, "bl", 64), (14, "b", 34), (24, "bl", 128)])

    def test_unreached_code_is_not_checked(self):
        # A relocation in a function nothing calls does not matter.
        linked, _ = self.link([library(self.FUNCTIONS, self.CODE, relocations=[20])])
        self.assertEqual(linked[64:], self.CODE)

    def test_refusals(self):
        fs = self.FUNCTIONS
        cases = {
            "no dynamic library exports x": ([library(fs, self.CODE)], [(4, b"x")]),
            "f is exported by two libraries": ([library(fs, self.CODE), library({b"f": (0, 4)}, op("R"))],
                                               self.CALLS),
            "dylib function f needs relocation": ([library(fs, self.CODE, relocations=[0])], self.CALLS),
            "dylib function g branches outside itself": (
                [library({b"f": (0, 4), b"g": (4, 18)}, op("R") + op("B", -4) + op("R"))], self.CALLS),
            "dylib function g branches outside itself ": (
                [library({b"f": (0, 4), b"g": (4, 18)}, op("R") + op("L", -2) + op("R"))], self.CALLS),
            "indirect call": ([library({b"f": (0, 4), b"g": (4, 14)}, op("R") + op("C") + op("R"))],
                              self.CALLS),
        }
        for message, (libraries, calls) in cases.items():
            with self.subTest(message), self.assertRaisesRegex(ValueError, message.strip()):
                self.link(libraries, calls)
        with patch.object(dylib, "CONTEXT", ("cndret",)), \
                self.assertRaisesRegex(ValueError, "uses the call context"):
            self.link([library(fs, self.CODE)])
        with self.assertRaisesRegex(ValueError, "instruction tables"):
            dylib.link("g15s", self.TEXT, 4, self.CALLS, [library(fs, self.CODE)], None)


# A toy encoding for main's flag test: icmp (its source and condition in bytes
# 1 and 2), bn with a 48-bit offset, stscs, end and nop.
PROLOGUE = {b"I": ("icmp", 4), b"N": ("bn", 10), b"S": ("stscs", 4), b"E": ("end", 4),
            b"\x06": ("nop", 2)}


class RenderStageTests(unittest.TestCase):
    def test_dylib_script(self):
        # Each stage compiles from its own library; the fragment through a path library.
        pipeline = {"vertex_function": "vs", "fragment_function": "fs", "raster_sample_count": 1}
        self.assertEqual(batch.dylib_script(pipeline), {
            "pipelines": {"render_pipelines": [dict(pipeline, fragment_function="alias:FL#fs")]},
            "libraries": {"paths": [{"label": "FL", "path": "fragment.metallib"}]}})
        self.assertEqual(pipeline["fragment_function"], "fs")
        vertex = {"vertex_function": "vs", "raster_sample_count": 1}
        self.assertEqual(batch.dylib_script(vertex), {"pipelines": {"render_pipelines": [vertex]}})

    def test_linked_stage_library(self):
        # metal -l keeps the dynamic library names after the module.
        library = bytearray(mtlb([("vs", 0, MODULE + b"vertex")]) + b"NAME\x05\0libd\0DYNL")
        pack_into("<Q", library, 16, len(library))
        with self.assertRaisesRegex(ValueError, "invalid vertex library"):
            batch.air(bytes(library), "vertex", "vs")
        self.assertEqual(batch.air(bytes(library), "vertex", "vs", linked=True), MODULE + b"vertex")
        short = bytearray(library)
        pack_into("<Q", short, 16, len(short) - 40)
        with self.assertRaisesRegex(ValueError, "invalid vertex library"):
            batch.air(bytes(short[:-40]), "vertex", "vs", linked=True)

    def test_one_dynamic_module(self):
        lib = bytearray(mtlb([("f", 3, MODULE)]))
        lib[10] = 2
        with patch.object(batch, "defined_symbols", return_value={"f"}):
            self.assertEqual(batch.render_module(bytes(lib), {b"_f"}), MODULE)
            for names in (set(), {b"f"}, {b"_missing"}, {b"_f", b"_other"}):
                with self.subTest(names), self.assertRaises(ValueError):
                    batch.render_module(bytes(lib), names)
            with self.assertRaisesRegex(ValueError, "invalid dynamic"):
                batch.render_module(mtlb([("f", 3, MODULE)]), {b"_f"})
        for symbols in (None, {"g"}, {"f", "g"}):
            with self.subTest(symbols), patch.object(batch, "defined_symbols", return_value=symbols), \
                    self.assertRaisesRegex(ValueError, "exactly the imported"):
                batch.render_module(bytes(lib), {b"_f"})

    @staticmethod
    def stage_library(name, stage, linked):
        data = bytearray(mtlb([(name, stage, MODULE + name.encode())]) + (b"NAME\x05\0libd\0DYNL" if linked else b""))
        pack_into("<Q", data, 16, len(data))
        return bytes(data)

    def test_both_stages_name_the_libraries(self):
        # Apple's compiler takes the same libraries for both stages: one that calls nothing is linked against them too.
        stages = dict(vertex=dict(function="vs"), fragment=dict(function="fs"))
        for calling, plain in ((("vertex",), "fragment"), (("fragment",), "vertex"), (("vertex", "fragment"), None), ((), None)):
            with self.subTest(calling=calling), tempfile.TemporaryDirectory() as tmp:
                out = Path(tmp)
                for i, (stage, info) in enumerate(stages.items()):
                    data = self.stage_library(info["function"], i, stage in calling)
                    self.assertEqual(batch.names_libraries(data), stage in calling)
                    (out / f"{stage}.metallib").write_bytes(data)
                before = {f.name: f.read_bytes() for f in out.iterdir()}
                (out / "7-dylib.metallibs").write_bytes(pack("<I", 88) + metallib() + pack("<I", 96) + metallib(96))
                tool = Mock()
                with patch.object(batch, "tool", tool):
                    batch.name_libraries(out / "7.txt", out, stages)
                if plain is None:
                    tool.assert_not_called()
                    self.assertEqual({k: (out / k).read_bytes() for k in before}, before)
                    continue
                tool.assert_called_once_with(out, "metal", f"{plain}.air", "dylib0.metallib", "dylib1.metallib",
                                             "-o", f"{plain}.metallib")
                self.assertEqual((out / f"{plain}.air").read_bytes(), MODULE + stages[plain]["function"].encode())
                self.assertEqual((out / "dylib1.metallib").read_bytes(), metallib(96))
                # The tool writes the library anew; the calling stage's stays.
                self.assertFalse((out / f"{plain}.metallib").exists())
                self.assertEqual((out / f"{calling[0]}.metallib").read_bytes(), before[f"{calling[0]}.metallib"])

    def test_a_stage_without_calls_is_linked_alone(self):
        stages = dict(vertex=dict(function="vs"), fragment=dict(function="fs"))
        lib = library({b"_f": (0, 8), b"_g": (8, 16)}, bytes(16))
        module = bytearray(mtlb([("f", 3, MODULE + b"dynamic")]))
        module[10] = 2
        def run(calls):
            with tempfile.TemporaryDirectory() as tmp:
                out = Path(tmp)
                (out / "pipeline.metallib").write_bytes(self.stage_library("vs", 0, True))
                (out / "fragment.metallib").write_bytes(self.stage_library("fs", 1, True))
                (out / "dylib0.metallib").write_bytes(bytes(module))
                (out / "pipeline.gpubin").write_bytes(b"result")
                tool, reach = Mock(), Mock()
                with patch.object(batch, "tool", tool), patch.object(dylib, "reach", reach), \
                        patch.object(dylib, "imports", side_effect=lambda data, chip, stage, sole_library: calls[stage]), \
                        patch.object(dylib, "check_inlined") as inlined, \
                        patch.object(batch, "defined_symbols", return_value={"f"}):
                    batch.inline_render(out, "g15s", stages, lib, b"", ["agx"], MESA)
                self.assertEqual(inlined.call_count, 2)
                self.assertEqual((out / "vertex.air").read_bytes(), MODULE + b"vs")
                self.assertEqual((out / "fragment.air").read_bytes(), MODULE + b"fs")
                return [c.args[1:] for c in tool.call_args_list], [c.args[2] for c in reach.call_args_list]
        alone, both = ("metallib", "vertex.air", "-o", "pipeline.metallib"), ("metallib", "vertex.air", "dynamic.air", "-o", "pipeline.metallib")
        fragment = ("metallib", "fragment.air", "dynamic.air", "-o", "fragment.metallib")
        self.assertEqual(run(dict(vertex=[], fragment=[(0, b"_f")])), ([alone, fragment, ("agx",)], [{b"_f"}]))
        self.assertEqual(run(dict(vertex=[(4, b"_f")], fragment=[(0, b"_f")])), ([both, fragment, ("agx",)], [{b"_f"}] * 2))
        with self.assertRaisesRegex(ValueError, "unresolved dynamic render imports in vertex"):
            run(dict(vertex=[(0, b"_h")], fragment=[(0, b"_f")]))
        with self.assertRaisesRegex(ValueError, "library or imports"):  # neither calls: no module to link
            run(dict(vertex=[], fragment=[]))

    @patch("extract.section", return_value=(b"obj",))
    def test_install_name(self, section):
        for loads in ([], [b"other"], [b"lib", b"other"], [b"lib", b"lib"]):
            with self.subTest(loads), patch.object(dylib, "macho", return_value=([], [], loads, None)), \
                    self.assertRaisesRegex(ValueError, "does not load exactly"):
                dylib.imports(b"", "g15s", "vertex", sole_library=b"lib")

    @patch("extract.section", return_value=(b"obj",))
    def test_direct_calls_check_install_name(self, section):
        text = (b"__TEXT", b"__text", 0, bytes(16), [(0, 0, 1, 0, 1, dylib.RELOC_BRANCH)])
        symbols = [(b"_f", dylib.N_EXT, 0, 0)]
        lib = library({b"_f": (0, 8)}, bytes(8))
        with patch.object(dylib, "macho", return_value=([text], symbols, [lib["name"]], None)):
            self.assertEqual(dylib.imports(b"", "g15s", libraries=[lib]), [(0, b"_f")])
            with self.assertRaisesRegex(ValueError, "does not load"):
                dylib.imports(b"", "g15s", libraries=[dict(lib, name=b"other")])

    @patch("extract.section", return_value=(b"obj",))
    @patch("relocate.isa", return_value=(None, None))
    def test_inlined_code(self, isa, section):
        def check(name, symbols=(), relocs=()):
            text = (b"__TEXT", b"__text", 0, b"body", relocs)
            with patch.object(dylib, "macho", return_value=([text], symbols, [], None)), \
                    patch("relocate.instructions", return_value=[(0, None, name, 4, [])]):
                dylib.check_inlined(b"", "g15s", "vertex", MESA)

        check("end")
        for name in ("bl", "cndcall", "ldscs", "stscs"):
            with self.subTest(name), self.assertRaisesRegex(ValueError, "still uses"):
                check(name)
        with self.assertRaisesRegex(ValueError, "unresolved"):
            check("end", [(b"_f", dylib.N_EXT, 0, 0)])
        with self.assertRaisesRegex(ValueError, "relocation"):
            check("end", relocs=[(0, 0, 0, 0, 0, 0)])

    def test_function_constants_refuse(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "7.txt"
            path.with_name("7-dylib.metallibs").write_bytes(b"libraries")
            pipeline = {"vertex_function": "vs", "function_constants": {"vertex": [{"index": 0}]}}
            tool = Mock()
            with patch.object(batch, "descriptor", return_value=("render", pipeline)), \
                    patch.object(batch, "tool", tool):
                with self.assertRaisesRegex(ValueError, "function constants with dynamic library calls"):
                    batch.compile_one(path, "g17p", Path(tmp), {})
            tool.assert_not_called()


def prologue_ops(code, decoder, buckets):
    pc = 0
    while pc < len(code):
        tag = bytes(code[pc:pc + 1])
        name, size = PROLOGUE[tag]
        fields = [0] * 48
        if tag == b"I":
            fields[dylib.ICMP_SOURCE], fields[dylib.ICMP_CONDITION] = code[pc + 1], code[pc + 2]
        elif tag == b"N":
            fields[0] = int.from_bytes(code[pc + 1:pc + 7], "little")
        yield pc, tag, name, size, fields
        pc += size


def icmp(flag=8, condition=dylib.ICMP_EQ):
    return b"I" + bytes([flag, condition, 0])


def bn(offset):
    return b"N" + (offset & ((1 << 48) - 1)).to_bytes(6, "little") + b"\0\0\0"


STSCS, END = b"S\0\0\0", b"E\0\0\0"


@patch("relocate.instructions", prologue_ops)
@patch("relocate.isa", lambda mesa, arch: (None, None))
class PrologueTests(unittest.TestCase):
    def check(self, main, tail=b""):
        image = END + main
        dylib.prologue("g15s", image + tail, 4, 4, 8, len(image), MESA)

    def test_prologue(self):
        self.check(icmp() + bn(18) + STSCS * 2 + END)
        # Library code after the kernel's own is not the kernel's.
        self.check(icmp() + bn(14) + STSCS + END, STSCS)

    def test_refusals(self):
        cases = {
            "does not start by testing": icmp(flag=10) + bn(14) + STSCS + END,
            "does not start by testing ": icmp(condition=5) + bn(14) + STSCS + END,
            "does not start by testing  ": bn(14) + STSCS + END,
            "does not skip": icmp() + STSCS + END,
            "outside its prologue": icmp() + bn(14) + STSCS + END + STSCS,
            "outside its prologue ": icmp() + bn(10) + STSCS + END,
        }
        for message, main in cases.items():
            with self.subTest(message), self.assertRaisesRegex(ValueError, message.strip()):
                self.check(main)


def ldimm_toy(code, decoder, buckets):
    """Toy ISA: b"I" is an 8-byte ldimm with its immediate (field 14) in bytes 4-7, else a 2-byte nop."""
    pc = 0
    while pc < len(code):
        fields = [0] * 15
        if code[pc:pc + 1] == b"I":
            fields[14] = int.from_bytes(code[pc + 4:pc + 8], "little")
            yield pc, b"I", "ldimm", 8, fields
            pc += 8
        else:
            yield pc, b"N", "nop", 2, fields
            pc += 2


class ImmComposer:
    @staticmethod
    def compose(form, fields):
        return form + b"\0\0\0" + fields[14].to_bytes(4, "little") if form == b"I" else b"N\0"


class ImmDecoder:
    C = ImmComposer


@patch("relocate.instructions", ldimm_toy)
@patch("relocate.isa", lambda mesa, arch: (ImmDecoder(), None))
class SamplerHeapTests(unittest.TestCase):
    W = [0x8000000000008000, 0x807bff0000002000, 0x807bff0000080a92]
    # A 4-byte constant program, then main: two nops, a zero ldimm, a nop, an ldimm of 2.
    IMAGE = b"PPPP" + b"N\0N\0" + b"I\0\0\0" + bytes(4) + b"N\0" + b"I\0\0\0" + (2).to_bytes(4, "little")

    def resolve(self, sites, mesa=Path("mesa")):
        return dylib.resolve_sampler_heap(self.IMAGE, sites, self.W, "g15s", mesa, 4)

    def test_resolve(self):
        # Index 0 is the compiler's zero: nothing to write, no tables needed.
        self.assertEqual(self.resolve([(8, self.W[0])], mesa=None), self.IMAGE)
        # The compiler's own position stays; a zero takes the word's position.
        self.assertEqual(self.resolve([(18, self.W[2])]), self.IMAGE)
        body = self.resolve([(8, self.W[1]), (18, self.W[2])])
        self.assertEqual(body[12:16], (1).to_bytes(4, "little"))
        self.assertEqual(body[:12] + body[16:], self.IMAGE[:12] + self.IMAGE[16:])

    def test_refusals(self):
        cases = {
            "does not list": [(8, 0x1234)],
            "invalid sampler heap index site": [(2, self.W[1])],
            "invalid sampler heap index site ": [(8, self.W[1]), (8, self.W[2])],
            "unexpected sampler heap index instruction": [(4, self.W[1])],
            "unexpected sampler heap index instruction ": [(18, self.W[1])],
        }
        for message, sites in cases.items():
            with self.subTest(message), self.assertRaisesRegex(ValueError, message.strip()):
                self.resolve(sites)
        with self.assertRaisesRegex(ValueError, "needs the ISA tables"):
            self.resolve([(8, self.W[1])], mesa=None)


if __name__ == "__main__":
    unittest.main()
