"""Exercise native-only preflight without a Metal installation."""
import errno
import json
from pathlib import Path
from struct import pack
import sys
import tempfile
import unittest
from unittest.mock import Mock, patch

import batch
from relocate import pixel_protocol
from test_compute import MODULE, mtlb


class BitWriter:
    """An LLVM bitstream writer: little-endian bit fields."""

    def __init__(self):
        self.value, self.count = 0, 0

    def emit(self, value, width):
        self.value |= value << self.count
        self.count += width

    def vbr(self, value, width):
        while value >> (width - 1):
            self.emit(value & ((1 << (width - 1)) - 1) | 1 << (width - 1), width)
            value >>= width - 1
        self.emit(value, width)

    def align32(self):
        self.count = (self.count + 31) & ~31

    def bytes(self):
        return self.value.to_bytes(self.count // 8, "little")


def blob_block(block, blob):
    """A top-level block as LLVM writes STRTAB and SYMTAB: an abbreviation [literal 1, blob], one record of it."""
    body = BitWriter()
    body.emit(2, 3)  # DEFINE_ABBREV, two operands: the literal record code 1 and a blob
    body.vbr(2, 5)
    body.emit(1, 1)
    body.vbr(1, 8)
    body.emit(0, 1)
    body.emit(5, 3)
    body.emit(4, 3)  # the record
    body.vbr(len(blob), 6)
    body.align32()
    body.emit(int.from_bytes(blob, "little"), 8 * len(blob))
    body.align32()
    body.emit(0, 3)  # END_BLOCK
    body.align32()
    head = BitWriter()
    head.emit(1, 2)  # ENTER_SUBBLOCK, abbreviation width 3
    head.vbr(block, 8)
    head.vbr(3, 4)
    head.align32()
    head.emit(body.count // 32, 32)
    return head.bytes() + body.bytes()


GLOBAL, UNDEFINED, WEAK, FORMAT = 1 << 10, 1 << 3, 1 << 4, 1 << 11


def air_module(defined=(), undefined=(), weak=(), local=(), version=3, special=()):
    """An AIR module (the bitcode wrapper, then bitcode): an empty module block and the symbol table LLVM writes
    beside it, an irsymtab (llvm/Object/IRSymtab.h) whose symbol names index the string table."""
    symbols = ([(n, GLOBAL) for n in defined] + [(n, GLOBAL | UNDEFINED) for n in undefined]
               + [(n, GLOBAL | WEAK) for n in weak] + [(n, 0) for n in local] + [(n, GLOBAL | FORMAT) for n in special])
    strtab, table = b"", b""
    for name, flags in symbols:
        table += pack("<IIIIiI", len(strtab), len(name), len(strtab), len(name), -1, flags)
        strtab += name.encode()
    # Version, Producer, Modules, Comdats, Symbols, Uncommons, TargetTriple, SourceFileName, COFFLinkerOpts,
    # DependentLibraries
    symtab = pack("<I", version) + pack("<II", 0, 0) * 3 + pack("<II", 76, len(symbols)) + pack("<II", 0, 0) * 5
    symtab += table
    module = BitWriter()
    module.emit(1, 2)  # an empty MODULE_BLOCK
    module.vbr(8, 8)
    module.vbr(3, 4)
    module.align32()
    module.emit(1, 32)
    module.emit(0, 3)
    module.align32()
    bitcode = b"BC\xc0\xde" + module.bytes() + blob_block(25, symtab) + blob_block(23, strtab)
    return MODULE + pack("<IIII", 0, 20, len(bitcode), 0) + bitcode


class AirSymbols(unittest.TestCase):
    def test_defined_symbols(self):
        module = air_module(["k", "v"], undefined=["air.get_function_pointer_visible_function_table"],
                            weak=["helper"], local=["inner"], special=["llvm.compiler.used"])
        self.assertEqual(batch.defined_symbols(module), {"k", "v"})
        self.assertEqual(batch.defined_symbols(module[20:]), {"k", "v"})  # bitcode without its wrapper
        self.assertEqual(batch.defined_symbols(air_module()), set())
        # No table this reads: None, never a guess.
        for bad in (MODULE + b"vertex", air_module(["k"], version=2), air_module(["k"])[:-8], b""):
            with self.subTest(bad=bad[-12:]):
                self.assertIsNone(batch.defined_symbols(bad))

    def test_a_function_alone(self):
        # What the simulator's modules of one function have beside it: Apple's built-ins, constants and helpers of
        # their own, LLVM's bookkeeping.
        beside = {"undefined": ["air.sample_texture_2d.v4f32"], "local": ["table", "__air_sampler_state"],
                  "special": ["llvm.global_ctors"]}
        self.assertTrue(batch.alone(air_module(["f"]), "f"))
        self.assertTrue(batch.alone(air_module(["f"], **beside), "f"))
        for module in (air_module(["f", "visible"], **beside),  # a function nothing here calls
                       air_module(["f"], weak=["inline_helper"]), air_module(["f"], undefined=["nowhere"]),
                       air_module(["f"], undefined=["airy"]), air_module(["g"]), air_module(undefined=["f"]),
                       air_module(weak=["f"], undefined=["f"]), air_module(local=["f"]), air_module(),
                       MODULE + b"no symbol table", b""):
            with self.subTest(module=batch.module_symbols(module)):
                self.assertFalse(batch.alone(module, "f"))

    def test_linked_modules(self):
        kernel = air_module(["k", "v", "w"])
        own, wider, other = air_module(["v"]), air_module(["v", "x"]), air_module(["a", "b"])
        # The kernel's own module defines v and w (one source): their modules add nothing.
        self.assertEqual(batch.linked_modules([kernel], [("v", own), ("w", kernel)]), [])
        # Also a module that defines more than the link has could only define v again.
        self.assertEqual(batch.linked_modules([kernel], [("v", wider), ("x", own)]), [("x", own)])
        # What a linked module defines counts after it, and the one that defines more of the functions stays.
        self.assertEqual(batch.linked_modules([kernel], [("a", other), ("b", other)]), [("a", other)])
        self.assertEqual(batch.linked_modules([kernel], [("a", air_module(["a"])), ("b", other)]), [("b", other)])
        clash = air_module(["b", "c", "k"])
        self.assertEqual(batch.linked_modules([kernel], [("c", clash), ("b", air_module(["b", "c"]))])[0][0], "b")
        # A module that does not define the function it is linked for, or has no table, is linked as before.
        self.assertEqual(batch.linked_modules([kernel], [("y", own)]), [("y", own)])
        blind = MODULE + b"visible v"
        self.assertEqual(batch.linked_modules([kernel], [("y", blind), ("w", air_module(["w"]))]), [("y", blind)])
        self.assertEqual(batch.linked_modules([kernel], [("v", blind)]), [])
        self.assertEqual(batch.linked_modules([MODULE + b"kernel"], [("v", own)]), [("v", own)])

    def test_linked_modules_of_a_stitched_library(self):
        # Coverage compute/stitched_library: the simulator has linked `combo` into its caller, and the module Apple's
        # stitcher made of it also marks its traits used.
        combo = air_module(["combo"], local=["load_argument"], special=["llvm.compiler.used"])
        self.assertEqual(batch.linked_modules([air_module(["combo", "st_call"])], [("combo", combo)]), [])
        self.assertEqual(batch.linked_modules([air_module(["st_call"])], [("combo", combo)]), [("combo", combo)])


class NativeBatch(unittest.TestCase):
    def test_driver_values_and_words(self):
        # modern-raster: mtlvk's "view K layered L" header suffix, and constant 108 from the vertex AIR.
        header = ("colors [\"0:BGRA8Unorm\"] depth 0 stencil 0 samples 1 topo 3 vd 0 layouts 0 attrs 0 "
                  "a2c 0 a2o 0 raster 1")
        with tempfile.TemporaryDirectory() as d:
            path = Path(d) / "1.txt"
            path.write_text(header + "\nvert: v\n")
            self.assertIsNone(batch.driver_values(path))
            path.write_text(header + " view 2 layered 1\nvert: v\n")
            self.assertEqual(batch.driver_values(path), {"view": 2, "layered": True})
        layered = {"view": 2, "layered": True}
        self.assertEqual(batch.driver_words(layered, b"air.render_target_array_index")["layer_viewport"], 0xffffffff)
        self.assertEqual(batch.driver_words(dict(layered, layered=False), b"air.render_target_array_index")
                         ["layer_viewport"], 0)
        self.assertEqual(batch.driver_words(layered, b"air.viewport_array_index")["layer_viewport"], 0)
        self.assertIsNone(batch.driver_words(layered, b"")["layer_viewport"])
        both = b"air.render_target_array_index air.viewport_array_index"
        with self.assertRaisesRegex(ValueError, "both .* in a layered pass"):
            batch.driver_words(layered, both)
        # Outside a layered pass one word serves both readings: the layer drops, the viewport index stays.
        self.assertEqual(batch.driver_words(dict(layered, layered=False), both)["layer_viewport"], 0)

    def test_preflight_requires_all_pipelines(self):
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            for ident in ("b", "12"):
                (root / (ident + ".txt")).touch()

            def make(path, chip, out, row, mesa=None):
                row.update(linked=True, compiled=True, stages={})
                return "vfx" if path.stem == "b" else None

            out = root / "compiled"
            with patch.object(batch, "compile_one", make), patch.object(batch, "export_pair") as export, \
                    patch.object(sys, "argv", ["batch", "g15s", str(root), str(out), "--runtime"]):
                self.assertEqual(batch.main(), 1)
                export.assert_called_once()
            report = json.loads((out / "report.json").read_text())
            self.assertEqual(report["compiled"], 2)
            self.assertEqual(report["exported"], 1)
            self.assertEqual(report["unavailable"], ["12"])

    def test_a_full_disk_refuses_no_pipeline(self):
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            (root / "1.txt").touch()
            for i, code in enumerate((errno.ENOSPC, errno.EDQUOT, errno.EMFILE, errno.ENOENT)):
                out = root / f"compiled{i}"
                with self.subTest(code=errno.errorcode[code]), \
                        patch.object(batch, "compile_one", side_effect=OSError(code, "why")):
                    if code == errno.ENOENT:  # a file the pipeline should have had
                        self.assertEqual(batch.main(["g15s", str(root), str(out)]), 1)
                        self.assertIn("why", json.loads((out / "report.json").read_text())["pipelines"][0]["error"])
                    else:
                        with self.assertRaises(OSError) as failed:
                            batch.main(["g15s", str(root), str(out)])
                        self.assertEqual(failed.exception.errno, code)

    def test_helper_kept_between_entries(self):
        image = b"constant" + b"outlined" + b"main"
        with patch.object(batch, "section", side_effect=[(b"obj",), (image,)]):
            self.assertEqual(batch.stage_image(b"", "g15s", "fragment", {"main_offset_bytes": 16},
                                               b"constant", b"main"), image)
        with patch.object(batch, "section", side_effect=[(b"obj",), (image,)]):
            with self.assertRaises(ValueError):
                batch.stage_image(b"", "g15s", "fragment", {"main_offset_bytes": 8}, b"constant", b"main")

    def test_loader_and_fragment_release_disjoint_classes(self):
        ops = [("pixwait", 512), ("pixwait", 7), ("pixrel", 2),
               ("pixrel", 1), ("pixwait", 8), ("pixrel", 524)]
        pixel_protocol(ops, 0x2f0)
        pixel_protocol([("pixwait", 512), ("pixwait", 48), ("pixrel", 560)], 0x2cf)
        # Without its early release, class 2 is released by the final one.
        pixel_protocol(ops[:2] + ops[3:], 0x2f0)
        # Missing gate, missing final release, a release without its wait
        # (class 8), and a duplicate release.
        for broken in [ops[1:], ops[:-1], ops[:4] + ops[5:], ops + ops[-1:]]:
            with self.subTest(ops=broken), self.assertRaises(ValueError):
                pixel_protocol(broken, 0x2f0)
        with self.assertRaises(ValueError):
            pixel_protocol(ops, 0x2f3)
        # Read-only [[color(1)]] (Apple 0x2e3): the fragment releases 0x10 after
        # its read without waiting for it, and 0x20 at the end with rt0.
        readonly = [("pixwait", 0x200), ("pixwait", 0x20), ("pixrel", 0x10),
                    ("pixwait", 0x0c), ("pixrel", 0x22c)]
        pixel_protocol(readonly, 0x2e3)
        with self.assertRaises(ValueError):
            pixel_protocol(readonly[:2] + readonly[3:], 0x2e3)
        # Raster order group 1 on attachment 0 (Apple 0x2cf).
        pixel_protocol([("pixwait", 0x200), ("pixwait", 0x20), ("pixwait", 0x10), ("pixrel", 0x230)], 0x2cf)

    @staticmethod
    def attachment(fmt, mask="MTLColorWriteMaskAll", blend=("false", "One", "Zero", "Add", "One", "Zero", "Add")):
        fields = [fmt, *blend, mask]
        state = ", ".join(f"{k}: {v}" for k, v in zip(batch.COLOR_FIELDS, fields))
        return "Some(ColorAttachmentDescriptor { " + state + " })"

    def test_color_masks(self):
        def colors(fmt, mask):
            return batch.colors(self.attachment(fmt, mask) + ", None" * 7, ["0:" + fmt])
        rg = colors("RG16Float", "MTLColorWriteMaskRed | MTLColorWriteMaskGreen")[0]
        self.assertEqual(rg["write_mask"], 12)
        self.assertEqual(batch.channels(rg), 3)
        self.assertEqual(colors("RGBA16Float", "MTLColorWriteMaskBlue | MTLColorWriteMaskAlpha")[0]["write_mask"], 3)
        self.assertEqual(colors("BGRA8Unorm", "MTLColorWriteMaskNone")[0]["write_mask"], 0)
        self.assertEqual(batch.channels({"pixel_format": "Invalid"}), 0)
        with self.assertRaises(ValueError):
            colors("RG16Float", "MTLColorWriteMaskPurple")
        with self.assertRaises(ValueError):
            batch.colors(self.attachment("RG16Float") + ", None" * 7, ["0:R8Unorm"])

    def test_color_gaps_and_blending(self):
        blend = ("true", "SourceAlpha", "OneMinusSourceAlpha", "Add", "BlendColor", "Zero", "Max")
        state = ", ".join(["None", self.attachment("RGBA16Float"), "None",
                           self.attachment("R8Unorm", blend=blend)] + ["None"] * 4)
        colors = batch.colors(state, ["1:RGBA16Float", "3:R8Unorm+blend"])
        self.assertEqual([a["pixel_format"] for a in colors], ["Invalid", "RGBA16Float", "Invalid", "R8Unorm"])
        self.assertEqual(colors[3]["destination_rgb_blend_factor"], "OneMinusSourceAlpha")
        self.assertEqual(colors[3]["source_alpha_blend_factor"], "BlendColor")
        self.assertEqual(colors[3]["alpha_blend_operation"], "Max")
        self.assertTrue(colors[3]["blending_enabled"])
        srgb = batch.colors(self.attachment("BGRA8UnormSRGB") + ", None" * 7, ["0:BGRA8UnormSRGB"])
        self.assertEqual(srgb[0]["pixel_format"], "BGRA8Unorm_sRGB")
        self.assertEqual(batch.colors(", ".join(["None"] * 8), []), [])

    def write_capture(self, d, header, colors, layout="None", fragment=True):
        path = Path(d) / "1a.txt"
        stages = "vert: v\n" + ("frag: f\n" if fragment else "")
        path.write_text(header + "\n" + stages)
        fc = f"Some({batch.EMPTY_CONSTANTS})" if fragment else "None"
        path.with_suffix(".state").write_text("\n".join([f"[{colors}]", layout, batch.EMPTY_CONSTANTS, fc]) + "\n")
        return path

    def test_depth_msaa_descriptor(self):
        colors = self.attachment("BGRA8Unorm") + ", None" * 7
        with tempfile.TemporaryDirectory() as d:
            header = ('colors ["0:BGRA8Unorm"] depth 250 stencil 0 samples 4 topo 0 vd 0 '
                      'layouts 0 attrs 0 a2c 0 a2o 0 raster 1')
            kind, p = batch.descriptor(self.write_capture(d, header, colors))
            self.assertEqual(kind, "render")
            self.assertEqual(p["depth_attachment_pixel_format"], "Depth16Unorm")
            self.assertNotIn("stencil_attachment_pixel_format", p)
            self.assertEqual(p["raster_sample_count"], 4)
            self.assertEqual(p["input_primitive_topology"], "Unspecified")
            header = ('colors ["0:BGRA8Unorm"] depth 260 stencil 260 samples 2 topo 2 vd 0 '
                      'layouts 0 attrs 0 a2c 1 a2o 0 raster 1')
            _, p = batch.descriptor(self.write_capture(d, header, colors))
            self.assertEqual(p["depth_attachment_pixel_format"], "Depth32Float_Stencil8")
            self.assertEqual(p["stencil_attachment_pixel_format"], "Depth32Float_Stencil8")
            self.assertEqual(p["input_primitive_topology"], "Line")
            self.assertTrue(p["alpha_to_coverage_enabled"])
            for bad in ("depth 9999 stencil 0 samples 1", "depth 0 stencil 0 samples 3"):
                header = f'colors ["0:BGRA8Unorm"] {bad} topo 0 vd 0 layouts 0 attrs 0'
                with self.assertRaises(ValueError):
                    batch.descriptor(self.write_capture(d, header, colors))

    def test_vertex_only_depth(self):
        with tempfile.TemporaryDirectory() as d:
            header = "colors [] depth 252 stencil 0 samples 1 topo 3 vd 0 layouts 0 attrs 0"
            _, p = batch.descriptor(self.write_capture(d, header, ", ".join(["None"] * 8), fragment=False))
            self.assertNotIn("fragment_function", p)
            self.assertEqual(p["depth_attachment_pixel_format"], "Depth32Float")
            self.assertEqual(p["color_attachments"], [])

    def test_vertex_descriptor(self):
        layout = ("Some(VertexDescriptor { layouts: {1: VertexBufferLayoutDescriptor { stride: Some(48), "
                  "step_function: PerVertex, step_rate: 1 }, 3: VertexBufferLayoutDescriptor { stride: Some(8), "
                  "step_function: PerInstance, step_rate: 2 }}, attributes: {0: VertexAttributeDescriptor "
                  "{ format: Float4, offset: 0, buffer_index: 1 }, 2: VertexAttributeDescriptor { format: "
                  "UChar4Normalized, offset: 4, buffer_index: 3 }} })")
        desc = batch.vertex_descriptor(layout, 2, 2)
        self.assertEqual([l["stride"] for l in desc["layouts"]], [0, 48, 0, 8])
        self.assertEqual(desc["layouts"][3]["step_function"], "PerInstance")
        self.assertEqual(desc["layouts"][3]["step_rate"], 2)
        self.assertEqual([a["format"] for a in desc["attributes"]], ["Float4", "Invalid", "UChar4Normalized"])
        self.assertEqual(desc["attributes"][2]["buffer_index"], 3)
        with self.assertRaises(ValueError):
            batch.vertex_descriptor(layout, 1, 2)
        with self.assertRaises(ValueError):
            batch.vertex_descriptor(layout.replace("Float4", "Float9"), 2, 2)
        # MTLBufferLayoutStrideDynamic: None (or an older runtime's u32 maximum) is Apple's NSUIntegerMax.
        for stride in ("None", "Some(4294967295)"):
            desc = batch.vertex_descriptor(layout.replace("Some(48)", stride), 2, 2)
            self.assertEqual([l["stride"] for l in desc["layouts"]], [0, (1 << 64) - 1, 0, 8])
        with self.assertRaises(ValueError):
            batch.vertex_descriptor(layout.replace("Some(48)", "Some(-1)"), 2, 2)

    VALUES = ("FunctionConstantValues { by_index: {0: FunctionConstantValue { ty: Float, bytes: [0, 0, 64, 64] }}, "
              "by_name: {} }")

    def named_capture(self, d, fragment="main0", constants=batch.EMPTY_CONSTANTS, linked="",
                      more=(("other", 0, MODULE + b"other"),)):
        """A render capture whose vertex function is main0, as SPIRV-Cross names every entry point. Each library lists
        the functions of ``more`` too: Apple's linker has to make one of the stage's function alone. Without any, the
        libraries are as the simulator sends them."""
        path = Path(d) / "2c.txt"
        path.write_text('colors ["0:BGRA8Unorm"] depth 0 stencil 0 samples 1 topo 3 vd 0 layouts 0 attrs 0\n'
                        f"vert: main0\nfrag: {fragment}\n{linked}")
        colors = self.attachment("BGRA8Unorm") + ", None" * 7
        path.with_suffix(".state").write_text("\n".join([f"[{colors}]", "None", constants, f"Some({constants})"]) + "\n")
        vert, frag = (MODULE + b"vertex", MODULE + b"fragment") if more else (
            air_module(["main0"], local=["vertex"]), air_module([fragment], local=["fragment"]))
        path.with_name("2c-vert.metallib").write_bytes(mtlb([("main0", 0, vert), *more]))
        path.with_name("2c-frag.metallib").write_bytes(mtlb([(fragment, 1, frag), *more]))
        return path

    def link(self, path, answers):
        """compile_one up to Apple's compiler, which answers each run with the next of ``answers`` (an error).
        Returns the libraries linked, as (output, {input: bytes}), and the pipeline scripts the compiler got."""
        links, scripts, self.row = [], [], {}

        def tool(directory, name, *args):
            if name == "metallib":
                self.assertEqual(args[-2], "-o")
                links.append((args[-1], {a: (directory / a).read_bytes() for a in args[:-2]}))
                (directory / args[-1]).write_bytes(b"MTLB " + args[-1].encode())
                return
            self.assertEqual(name, "applegpu-nt")
            for library in ("pipeline.metallib", "fragment.metallib"):
                if any(output == library for output, _ in links):
                    self.assertTrue((directory / library).exists())
            scripts.append(json.loads((directory / "pipeline.mtlp-json").read_text()))
            raise ValueError(answers.pop(0))

        out = path.parent / f"out{len(list(path.parent.glob('out*')))}"
        out.mkdir()
        with patch.object(batch, "tool", tool), self.assertRaisesRegex(ValueError, "^stop$"):
            batch.compile_one(path, "g17p", out, self.row)
        self.assertEqual(answers, [])
        return links, scripts

    def test_stages_with_one_name_link_apart(self):
        # Godot (SPIRV-Cross) names both entry points main0: one module cannot define both (air-lld: "multiple
        # symbols"). The vertex function is pipeline.metallib, the fragment function fragment.metallib (FL).
        vertex, fragment = MODULE + b"vertex", MODULE + b"fragment"
        apart = [("pipeline.metallib", {"vertex.air": vertex}), ("fragment.metallib", {"fragment.air": fragment})]
        with tempfile.TemporaryDirectory() as d:
            path = self.named_capture(d)
            _, pipeline = batch.descriptor(path)
            self.assertTrue(batch.shared_name(pipeline))
            links, scripts = self.link(path, ["stop"])
            self.assertEqual(links, apart)
            self.assertEqual(scripts, [batch.dylib_script(pipeline)])
            entry = scripts[0]["pipelines"]["render_pipelines"][0]
            self.assertEqual((entry["vertex_function"], entry["fragment_function"]), ("main0", "alias:FL#main0"))
            self.assertEqual(scripts[0]["libraries"], {"paths": [{"label": "FL", "path": "fragment.metallib"}]})
            # A stage that declares function constants: specialized again, each stage from its own library as
            # before (fragment.metallib is made once).
            links, scripts = self.link(path, ["error: unresolved function constants", "stop"])
            self.assertEqual(links, apart)
            self.assertEqual(scripts, [batch.dylib_script(pipeline), batch.render_script(pipeline, True)])
            functions = scripts[1]["libraries"]["specialized_functions"]
            self.assertEqual([(f["label"], f["function"]) for f in functions], [("V", "main0"), ("F", "alias:FL#main0")])
            # Function constants: specialized from the start.
            path = self.named_capture(d, constants=self.VALUES)
            _, pipeline = batch.descriptor(path)
            links, scripts = self.link(path, ["stop"])
            self.assertEqual(links, apart)
            self.assertEqual(scripts, [batch.render_script(pipeline, True)])
            self.assertEqual(scripts[0]["libraries"]["paths"], [{"label": "FL", "path": "fragment.metallib"}])

    def test_stages_with_two_names_share_one_library(self):
        with tempfile.TemporaryDirectory() as d:
            path = self.named_capture(d, fragment="frag0")
            _, pipeline = batch.descriptor(path)
            self.assertFalse(batch.shared_name(pipeline))
            links, scripts = self.link(path, ["stop"])
            self.assertEqual(links, [("pipeline.metallib", {"vertex.air": MODULE + b"vertex",
                                                            "fragment.air": MODULE + b"fragment"})])
            self.assertEqual(scripts, [batch.render_script(pipeline, False)])
            self.assertNotIn("libraries", scripts[0])
        self.assertFalse(batch.shared_name({"vertex_function": "main0"}))
        self.assertFalse(batch.shared_name({"compute_function": "main0"}))

    def test_libraries_of_one_function_need_no_linker(self):
        # The simulator sends each stage's function as a library of its own: Apple's compiler takes those bytes.
        with tempfile.TemporaryDirectory() as d:
            for i, fragment in enumerate(("main0", "frag0")):
                path = self.named_capture(d, fragment=fragment, more=())
                _, pipeline = batch.descriptor(path)
                self.assertTrue(batch.whole_libraries(path, pipeline))
                links, scripts = self.link(path, ["error: unresolved function constants", "stop"])
                self.assertEqual((links, self.row.get("linked")), ([], None))
                self.assertEqual(scripts, [batch.dylib_script(pipeline), batch.render_script(pipeline, True)])
                self.assertEqual(scripts[1]["libraries"]["paths"], [{"label": "FL", "path": "fragment.metallib"}])
                for ours, sent in (("pipeline", "vert"), ("fragment", "frag")):
                    self.assertEqual((Path(d) / f"out{i}/{ours}.metallib").read_bytes(),
                                     path.with_name(f"2c-{sent}.metallib").read_bytes())
                # Later steps read the stages' AIR (tiles.imageblock_struct), which is there with the linker too.
                for stage, sent in (("vertex", "vert"), ("fragment", "frag")):
                    self.assertEqual((Path(d) / f"out{i}/{stage}.air").read_bytes(), batch.air(
                        path.with_name(f"2c-{sent}.metallib").read_bytes(), stage, pipeline[f"{stage}_function"]))
            path = self.named_capture(d, constants=self.VALUES, more=())
            _, pipeline = batch.descriptor(path)
            self.assertEqual(self.link(path, ["stop"]), ([], [batch.render_script(pipeline, True)]))

    def test_libraries_apples_linker_must_make(self):
        with tempfile.TemporaryDirectory() as d:
            path = self.named_capture(d, more=())
            _, pipeline = batch.descriptor(path)
            vertex, fragment = path.with_name("2c-vert.metallib"), path.with_name("2c-frag.metallib")
            sent = fragment.read_bytes()
            self.assertTrue(batch.whole_libraries(path, pipeline))
            only = {k: v for k, v in pipeline.items() if k != "fragment_function"}
            own = air_module(["main0"])
            self.assertEqual(batch.function_count(mtlb([("main0", 1, own)])), 1)
            for wrong in (mtlb([("main0", 1, own), ("more", 1, own)]), mtlb([("else", 1, own)]),
                          mtlb([("else", 1, air_module(["else"]))]), mtlb([("main0", 0, own)]),
                          mtlb([("main0", 1, air_module(["main0", "visible"]))]),
                          mtlb([("main0", 1, air_module(["main0"], undefined=["nowhere"]))]),
                          mtlb([("main0", 1, MODULE + b"no symbol table")]),
                          sent + b"names", b"MTLB", b""):
                fragment.write_bytes(wrong)
                self.assertFalse(batch.whole_libraries(path, pipeline))
                self.assertTrue(batch.whole_libraries(path, only))
            # The linker then runs, for each stage: its library, or its refusal, is the one that counts.
            fragment.write_bytes(mtlb([("main0", 1, air_module(["main0"], undefined=["nowhere"]))]))
            links, _ = self.link(path, ["stop"])
            self.assertEqual([output for output, _ in links], ["pipeline.metallib", "fragment.metallib"])
            self.assertTrue(self.row["linked"])
            fragment.write_bytes(sent)
            self.assertFalse(batch.whole_libraries(path, {**pipeline, "fragment_linked_functions": {}}))
            path.with_name("2c-dylib.metallibs").write_bytes(b"")
            self.assertFalse(batch.whole_libraries(path, pipeline))

    def test_stages_with_one_name_refuse_fragment_linked_functions(self):
        with tempfile.TemporaryDirectory() as d:
            path = self.named_capture(d, linked="frag_linked: helper\n")
            tool = Mock()
            with patch.object(batch, "tool", tool), \
                    self.assertRaisesRegex(ValueError, "fragment linked functions beside a fragment function named"):
                batch.compile_one(path, "g17p", Path(d), {})
            tool.assert_not_called()

    def linked_capture(self, d, kernel, visible):
        """A compute capture of mtlprobe's feat_fp: a kernel that links the visible function v, each sent as a
        one-function library."""
        path = Path(d) / "15.txt"
        path.write_text(f"compute 0 multiple false stage_input None constants {batch.EMPTY_CONSTANTS}\n"
                        "compute: k\nlinked: v\n")
        path.with_name("15-compute.metallib").write_bytes(mtlb([("k", 2, kernel)]))
        path.with_name("15-linked.metallib").write_bytes(mtlb([("v", 4, visible)]))
        return path

    def test_linked_function_of_the_kernel_source(self):
        # mtlprobe feat_fp: the simulator's module of the kernel keeps feat_visible, the function it links; linking
        # the visible function's own module too made air-lld refuse "multiple symbols ('feat_visible')".
        kernel = air_module(["k", "v"], undefined=["air.get_function_pointer_visible_function_table"])
        with tempfile.TemporaryDirectory() as d:
            links, _ = self.link(self.linked_capture(d, kernel, air_module(["v"])), ["stop"])
            self.assertEqual(links, [("pipeline.metallib", {"compute.air": kernel})])
            # The same module for both functions (one library's module).
            links, _ = self.link(self.linked_capture(d, kernel, kernel), ["stop"])
            self.assertEqual(links, [("pipeline.metallib", {"compute.air": kernel})])
            # A visible function from another source is linked beside the kernel.
            other = air_module(["v"])
            kernel = air_module(["k"], undefined=["air.get_function_pointer_visible_function_table"])
            links, _ = self.link(self.linked_capture(d, kernel, other), ["stop"])
            self.assertEqual(links, [("pipeline.metallib", {"compute.air": kernel, "linked0.air": other})])

    def test_fragment_linked_function_of_the_fragment_source(self):
        vertex, fragment, own = air_module(["vs"]), air_module(["fs", "v"]), air_module(["v"])
        other = air_module(["w"])
        with tempfile.TemporaryDirectory() as d:
            path = Path(d) / "2d.txt"
            path.write_text('colors ["0:BGRA8Unorm"] depth 0 stencil 0 samples 1 topo 3 vd 0 layouts 0 attrs 0\n'
                            "vert: vs\nfrag: fs\nfrag_linked: v w\n")
            colors = self.attachment("BGRA8Unorm") + ", None" * 7
            constants = batch.EMPTY_CONSTANTS
            path.with_suffix(".state").write_text(
                "\n".join([f"[{colors}]", "None", constants, f"Some({constants})"]) + "\n")
            path.with_name("2d-vert.metallib").write_bytes(mtlb([("vs", 0, vertex)]))
            path.with_name("2d-frag.metallib").write_bytes(
                mtlb([("fs", 1, fragment)]) + mtlb([("v", 4, own)]) + mtlb([("w", 4, other)]))
            links, _ = self.link(path, ["stop"])
            self.assertEqual(links, [("pipeline.metallib", {"vertex.air": vertex, "fragment.air": fragment,
                                                            "linked0.air": other})])

    def test_refuse_compute_specialization(self):
        with tempfile.TemporaryDirectory() as d:
            path = Path(d) / "7b.txt"
            header = "compute 0 multiple false stage_input None constants "
            path.write_text(header + batch.EMPTY_CONSTANTS + "\ncompute: kernel\n")
            self.assertEqual(batch.descriptor(path), ("compute", {"compute_function": "kernel"}))
            path.write_text(header + "specialized\ncompute: kernel\n")
            with self.assertRaises(ValueError):
                batch.descriptor(path)


if __name__ == "__main__":
    unittest.main()
