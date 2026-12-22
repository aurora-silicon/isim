"""apicov (tests/metal/coverage/apicov.py): the static Metal API coverage check, and the parser of the live dump
libsimshim writes under X86SIM_METAL_COVERAGE (host/simshim/compat/simshim_coverage.m).
The full check runs when the iOS SDK, the iOS 27.3 runtime, ipsw and clang are all found (apicov.find_inputs), and
fails on a gap apicov-gaps.txt does not list, on a line there that is no longer a gap, and on a problem (a protocol's
class that no longer conforms or is no longer made where the check says, a no-object claim the runtime no longer
bears out, a feature entry point the SDK does not declare, a method that raises or aborts that libsimshim's
respondsToSelector: table does not hide, or an entry of that table the runtime does not bear out). The rest runs
anywhere: the gaps and features files, libsimshim's source scanner, the arm64 decoders, and the live dump's parser and
diff."""
import os
import sys
import tempfile
import unittest

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", ".."))
sys.path.insert(0, os.path.join(ROOT, "tests", "metal", "coverage"))
import apicov  # noqa: E402
import machobjc  # noqa: E402

INPUTS, WHY = apicov.find_inputs()


class Files(unittest.TestCase):
    def test_gaps_file(self):
        gaps = apicov.load_gaps()
        self.assertTrue(gaps)
        self.assertEqual(apicov.gaps_runtime(), ("27.3", "24C64"))
        for (p, sel), (tag, reason) in gaps.items():
            self.assertIn(tag, apicov.TAGS)
            self.assertTrue(reason.strip(), f"{p} {sel}: no reason")

    def test_fixes_in_flight_are_tagged(self):
        gaps = apicov.load_gaps()
        self.assertNotIn(("feature:lossy-compression", "supportsLossyCompression"), gaps)
        self.assertNotIn(("MTLDevice", "newRenderPipelineStateWithMeshDescriptor:options:reflection:error:"), gaps)

    def test_tile_is_carried_or_refused_by_name(self):
        """tile render pipelines, the tile stage's binds and dispatchThreadsPerTile: are carried (Phase B: no gap line);
        tile threadgroup memory and the two feature queries stay refused, each by its named reason"""
        gaps = apicov.load_gaps()
        tile = {k: v for k, v in gaps.items() if "imageblocks (Apple4" in v[1]}
        self.assertEqual(sorted(tile), [("MTLRenderCommandEncoder", "setThreadgroupMemoryLength:offset:atIndex:"),
                                        ("feature:imageblocks", "supportsImageBlocks"),
                                        ("feature:tile-shaders", "supportsTileShaders")])
        for (p, sel), (tag, reason) in tile.items():
            self.assertEqual(tag, "refuse", f"{p} {sel}")
            self.assertRegex(reason, r"C_RE_TGMEM|TILE_RPS_NEW", f"{p} {sel}: no named reason")
        for sel in ("newRenderPipelineStateWithTileDescriptor:options:reflection:error:",
                    "newRenderPipelineStateWithTileDescriptor:options:completionHandler:"):
            self.assertNotIn(("MTLDevice", sel), gaps)
        self.assertNotIn(("MTLRenderCommandEncoder", "dispatchThreadsPerTile:"), gaps)
        self.assertNotIn(("MTLRenderPipelineState", "requiredThreadsPerTileThreadgroup"), gaps)
        self.assertFalse([k for k in gaps if k[1].startswith("setTile") and "imageblocks (Apple4" in gaps[k][1]])

    def test_bad_gap_lines(self):
        with tempfile.TemporaryDirectory() as d:
            p = os.path.join(d, "g.txt")
            for text in ("MTLDevice foo: maybe some reason\n", "MTLDevice foo: later a\nMTLDevice foo: later b\n",
                         "MTLDevice foo: later\n"):
                with open(p, "w") as f:
                    f.write(text)
                with self.assertRaises(ValueError):
                    apicov.load_gaps(p)

    def test_features_file(self):
        modes, feats = apicov.load_features()
        names = [f["name"] for f in feats]
        self.assertEqual(len(names), len(set(names)))
        probes = [f["probe"] for f in feats if f["probe"]]
        self.assertEqual(len(probes), len(set(probes)))
        for f in feats:
            self.assertTrue(f["query"] or f["metal"] or f["calls"], f["name"])
        by = {m["name"]: m for m in modes}
        fam = apicov.FAMILIES
        self.assertEqual(by["native-10"]["profile"], 10)
        self.assertTrue({fam["Apple9"], fam["Metal3"]} <= by["native-10"]["families"])
        self.assertNotIn(fam["Apple10"], by["native-10"]["families"])
        self.assertIn(fam["Apple10"], by["native-12"]["families"])
        self.assertTrue({fam["Apple7"], fam["Mac2"], fam["Metal3"]} <= by["plain"]["families"])
        self.assertNotIn(fam["Apple8"], by["plain"]["families"])

    def test_no_lines(self):
        modes, feats = apicov.load_features()
        by = {f["name"]: f for f in feats}
        # raster order groups answer YES in every mode (translation orders them at one sample)
        self.assertEqual(by["raster-order-groups"]["no"], {})
        self.assertEqual(set(by["ray-tracing"]["no"]), {m["name"] for m in modes})
        for f in feats:
            for m, why in f["no"].items():
                self.assertTrue(why.strip(), f"{f['name']} {m}")
        with tempfile.TemporaryDirectory() as d:
            p = os.path.join(d, "f.txt")
            head = "mode a 10 x Apple1-9\nmode b 10001 x Apple1-7 Mac2\nfeature f Apple4\n  metal supportsF\n"
            with open(p, "w") as f:
                f.write(head + "  no a,b because\n")
            self.assertEqual(apicov.load_features(p)[1][0]["no"], {"a": "because", "b": "because"})
            for bad in ("  no c because\n", "  no a one\n  no a two\n", "  no every\n"):
                with open(p, "w") as f:
                    f.write(head + bad)
                with self.assertRaises(ValueError):
                    apicov.load_features(p)

    def test_claims(self):
        modes, _ = apicov.load_features()
        by = {m["name"]: m["families"] for m in modes}
        lossy, mesh, io = {"families": ["Apple8"]}, {"families": ["Apple7", "Mac2", "Metal3"]}, {"families": ["Metal3"]}
        self.assertTrue(apicov.claims(lossy, by["native-10"]))
        self.assertTrue(apicov.claims(lossy, by["native-12"]))
        self.assertFalse(apicov.claims(lossy, by["plain"]))
        self.assertTrue(all(apicov.claims(mesh, f) for f in by.values()))
        self.assertTrue(apicov.claims(io, by["native-10"]))
        self.assertTrue(apicov.claims(io, by["plain"]))


class SimshimSource(unittest.TestCase):
    def test_every_site_is_read(self):
        opaque = [s for s in apicov.simshim_sites() if s["kind"] == "opaque"]
        self.assertEqual(opaque, [], "class_addMethod calls whose class or selector apicov cannot read")

    def test_present_methods(self):
        adds = {}
        for s in apicov.simshim_sites():
            if s["kind"] == "adds":
                for c in s["cls"]:
                    adds.setdefault(c, set()).add(s["sel"])
        self.assertIn("presentDrawable:afterMinimumDuration:", adds.get("_MTLCommandBuffer", ()))
        for sel in ("presentAfterMinimumDuration:", "addPresentedHandler:", "presentedTime"):
            self.assertIn(sel, adds.get("CAMetalDrawable", ()))

    def test_tile_tables(self):
        # what simshim_tile.m carries (IMPL_TABLES) and what it answers only to be refused by name (TABLES)
        carried = apicov.simshim_impl_tables()
        tile = {c: {s for s, w in sels.items() if w.startswith("simshim_tile.m:")} for c, sels in carried.items()}
        self.assertEqual(sorted(tile["MTLSimDevice"]), ["newRenderPipelineStateWithTileDescriptor:options:completionHandler:",
                                                        "newRenderPipelineStateWithTileDescriptor:options:reflection:error:"])
        enc = tile["MTLSimRenderCommandEncoder"]
        self.assertEqual(len(enc), 11)
        self.assertIn("dispatchThreadsPerTile:", enc)
        self.assertEqual(sum(s.startswith("setTile") for s in enc), 10)
        self.assertEqual(sorted(tile["MTLSimRenderPipelineState"]), ["requiredThreadsPerTileThreadgroup"])
        refuses, problems = apicov.simshim_tables()
        self.assertEqual(problems, [])
        self.assertEqual(refuses, {"MTLSimRenderCommandEncoder": {
            "setThreadgroupMemoryLength:offset:atIndex:": "simshim_tile.m:tile_tgmem_hooks"}})
        sites = apicov.simshim_sites()
        self.assertEqual([(s["file"], s["func"]) for s in sites if s["kind"] == "table"], sorted(apicov.TABLE_SITES))
        # each row is one libsimshim adds to its class (what isim/truthful-respond's checks count as implemented)
        adds = {(c, s["sel"]) for s in sites if s["kind"] == "adds" for c in s["cls"]}
        self.assertEqual({(c, sel) for c, sels in refuses.items() for sel in sels} - adds, set())

    def test_tables_are_read_from_source(self):
        src = ('static const struct h t_hooks[] = {\n\t{ "a:b:", (IMP)f, "v@:@Q" },\n\t{ "c", (IMP) g, "{=QQQ}@:" },\n};\n'
               'static void go(void)\n{\n\tinstall(t_hooks);\n}\n')
        with tempfile.TemporaryDirectory() as d:
            with open(os.path.join(d, "x.m"), "w") as f:
                f.write(src)
            with open(os.path.join(d, "y.m"), "w") as f:
                f.write(src.replace("\tinstall(t_hooks);\n", ""))
            tables = apicov.TABLES
            try:
                apicov.TABLES = {("x.m", "t_hooks"): "A", ("y.m", "t_hooks"): "B", ("z.m", "t_hooks"): "C"}
                refuses, problems = apicov.simshim_tables(d)
            finally:
                apicov.TABLES = tables
        self.assertEqual(refuses["A"], {"a:b:": "x.m:t_hooks", "c": "x.m:t_hooks"})
        self.assertEqual(len(problems), 2)
        self.assertTrue(any("not installed" in p for p in problems) and any("z.m" in p for p in problems), problems)

    def test_made_classes(self):
        made = apicov.simshim_made_classes()
        self.assertEqual(made["X86SimResidencySet"], {"super": "NSObject", "protocols": ["MTLResidencySet"]})

    def test_feature_queries(self):
        # the rows themselves: test_feature_queries.py
        rows = apicov.simshim_feature_rows()
        self.assertEqual([r["sel"] for r in rows[:4]], ["supportsTextureCubeArray", "supportsTextureSwizzle",
                                                        "supportsTessellation", "supportsLossyCompression"])
        self.assertIn("areRasterOrderGroupsSupported", apicov.simshim_feature_queries())

    def test_feature_rows_parse(self):
        hdr = ('static const struct shim_feat_row shim_feat_rows[] = {\n'
               '\t{ "supportsA", "a-b", SHIM_FAM_APPLE(4) | SHIM_FAM_MAC2, SHIM_MODE_NATIVE,\n'
               '\t  "one, " /* a, } */ "two" },\n'
               '\t{ "supportsB", "b", SHIM_FAM_APPLE(9), SHIM_MODE_NATIVE | SHIM_MODE_TRANSLATION, "x",\n'
               '\t  SHIM_OFFERS_BC },\n};\n')
        with tempfile.TemporaryDirectory() as d:
            with open(os.path.join(d, "simshim_features.h"), "w") as f:
                f.write(hdr)
            rows = apicov.simshim_feature_rows(d)
        self.assertEqual(rows, [
            {"sel": "supportsA", "feature": "a-b", "families": {1004, 2002}, "modes": {"native"}, "why": "one, two",
             "offers": set()},
            {"sel": "supportsB", "feature": "b", "families": {1009}, "modes": {"native", "translation"}, "why": "x",
             "offers": {"BC"}}])
        self.assertTrue(apicov.simshim_feature_answer(rows, "supportsA", 10, {1001, 1004}))
        self.assertFalse(apicov.simshim_feature_answer(rows, "supportsA", 10001, {1004, 2002}))
        self.assertFalse(apicov.simshim_feature_answer(rows, "supportsA", 1, {1004, 2002}))
        self.assertTrue(apicov.simshim_feature_answer(rows, "supportsB", 10001, {1009}))

    def test_no_arc_sources(self):
        # the sources the shims build compiles without ARC, which the AST dump reads the same way
        self.assertIn("simshim_icb.m", apicov.no_arc_sources())
        self.assertNotIn("simshim_mtl4.m", apicov.no_arc_sources())

    def test_class_through_a_parameter(self):
        src = ('static void add(Class c, const char* n)\n{\n\tput(c, "foo", (IMP) f, "v16@0:8");\n}\n'
               'void go(void)\n{\n\tadd(objc_getClass("A"), "x");\n\tClass b = objc_getClass("B");\n\tadd(b, "y");\n}\n')
        with tempfile.TemporaryDirectory() as d:
            with open(os.path.join(d, "x.c"), "w") as f:
                f.write(src)
            sites = apicov.simshim_sites(d)
        self.assertEqual([(s["cls"], s["sel"], s["kind"]) for s in sites], [(["A", "B"], "foo", "adds")])

    def test_hidden_table(self):
        hidden = apicov.simshim_hidden()
        self.assertEqual(hidden[("_MTLCommandEncoder", "barrierAfterQueueStages:beforeStages:")], {"kind": "raises", "why": None})
        self.assertEqual(hidden[("MTLSimDevice", "newIndirectCommandBufferWithDescriptor:maxCommandCount:options:")],
                         {"kind": "aborts", "why": None})
        opt = hidden[("MTLSerializerBlitCommandEncoder", "resetTextureAccessCounters:region:mipLevel:slice:")]
        self.assertEqual(opt["kind"], "aborts")
        self.assertIn("optional", opt["why"])

    def test_hidden_table_parse(self):
        head = '#define WHY "a reason"\nstatic const struct shim_resp_stub shim_resp_stubs[] = {\n'
        good = head + ('\t// a comment { "X", "y", \'r\', NULL },\n\t{ "A", "foo:bar:", \'r\', NULL },\n'
                       '\t{ "B", "baz", \'a\', WHY },\n\t{ "C", "qux:", \'a\', "inline" },\n};\n')
        bad = {"kind": head + '\t{ "A", "foo:", \'x\', NULL },\n};\n',
               "twice": head + '\t{ "A", "foo:", \'r\', NULL },\n\t{ "A", "foo:", \'r\', NULL },\n};\n',
               "unread": head + '\t{ "A", "foo:", \'r\', NULL },\n\t{ "B", 7, \'r\', NULL },\n};\n',
               "none": "static int x;\n"}
        with tempfile.TemporaryDirectory() as d:
            path = os.path.join(d, "simshim_respond.h")
            with open(path, "w") as f:
                f.write(good)
            self.assertEqual(apicov.simshim_hidden(d), {("A", "foo:bar:"): {"kind": "raises", "why": None},
                                                        ("B", "baz"): {"kind": "aborts", "why": "a reason"},
                                                        ("C", "qux:"): {"kind": "aborts", "why": "inline"}})
            for name, text in bad.items():
                with open(path, "w") as f:
                    f.write(text)
                with self.assertRaises(ValueError, msg=name):
                    apicov.simshim_hidden(d)


class _Code:
    """an arm64 code buffer at 0x1000 for the decoders: u32(address)"""
    def __init__(self, words, base=0x1000):
        self.w = {base + 4 * i: v for i, v in enumerate(words)}

    def u32(self, a):
        return self.w[a]


def _b(frm, to, link=False):
    return (0x94000000 if link else 0x14000000) | (((to - frm) // 4) & 0x3FFFFFF)


def _cbz(frm, to):
    return 0x34000000 | ((((to - frm) // 4) & 0x7FFFF) << 5)


class Decoders(unittest.TestCase):
    STUB, STUB2 = 0x9000, 0x9020

    def test_const(self):
        self.assertEqual(machobjc.thin(_Code([0x52800020, 0xD65F03C0]), 0x1000, {}), ("const", 1))
        self.assertEqual(machobjc.thin(_Code([0xD2800000, 0xD65F03C0]), 0x1000, {}), ("const", 0))

    def test_forward_to_an_ivar(self):
        c = _Code([0xF9400000 | (0x250 // 8) << 10, _b(0x1004, self.STUB)])
        self.assertEqual(machobjc.thin(c, 0x1000, {self.STUB: "familySupportsX"}),
                         ("send", ("ivar", 0x250), "familySupportsX", None))

    def test_family_query(self):
        ldrsw = 0xB9800000 | (0x8F8 // 4) << 10 | 8 << 5 | 8
        c = _Code([0x90000008, ldrsw, 0xF8686800, 0xD2800002 | 1004 << 5, _b(0x1010, self.STUB)])
        self.assertEqual(machobjc.thin(c, 0x1000, {self.STUB: "supportsFamily:"}),
                         ("send", ("ivar", None), "supportsFamily:", 1004))

    def test_other_bodies_are_not_read(self):
        self.assertIsNone(machobjc.thin(_Code([0x8B000000, 0xD65F03C0]), 0x1000, {}))

    def test_conjunction(self):
        # stp; stp; add x29; mov x19, x0; bl a; cbz w0 -> no; mov x0, x19; ldp; ldp; b b; no: mov w0, #0; ...
        no = 0x1000 + 4 * 10
        words = [0xA9BE4FF4, 0xA9017BFD, 0x910043FD, 0xAA0003F3, _b(0x1010, self.STUB, True), _cbz(0x1014, no),
                 0xAA1303E0, 0xA9417BFD, 0xA8C24FF4, _b(0x1024, self.STUB2), 0x52800000, 0xD65F03C0]
        c = _Code(words)
        self.assertEqual(machobjc.conjunction(c, 0x1000, {self.STUB: "requiresX", self.STUB2: "supportsY"}),
                         ("and", ["requiresX", "supportsY"]))

    def test_adrp_add(self):
        self.assertEqual(machobjc._adrp(0x90000008, 0x1234), (8, 0x1000))
        self.assertEqual(machobjc._add_imm(0x91001108), (8, 8, 4))


LIVE = """# x86Sim apicov live: Godot pid 42, after the device's first command queue; device MTLSimDevice
# class MTLDevice MTLSimDevice
MTLDevice newSharedTextureWithDescriptor: missing MTLSimDevice
MTLDevice newCounterHeap optional MTLSimDevice
# class MTLCommandQueue MTLToolsCommandQueue
# none MTLAccelerationStructureCommandEncoder supportsRaytracing NO
# x86Sim apicov live: Godot pid 42, after the app's first present; device MTLSimDevice
# class CAMetalDrawable CAMetalDrawable
CAMetalDrawable presentedTime missing CAMetalDrawable
"""


class LiveDump(unittest.TestCase):
    RESULT = {"rows": [
        {"protocol": "MTLDevice", "sel": "newSharedTextureWithDescriptor:", "state": "missing", "optional": False},
        {"protocol": "MTLDevice", "sel": "newBufferWithLength:options:", "state": "impl", "optional": False},
        {"protocol": "MTLDevice", "sel": "supportsPlacementSparse", "state": "missing", "optional": False},
        {"protocol": "MTLCommandQueue", "sel": "commandBuffer", "state": "impl", "optional": False},
        {"protocol": "CAMetalDrawable", "sel": "presentedTime", "state": "simshim", "optional": False},
    ]}

    def test_parse(self):
        probes = apicov.load_live(LIVE)
        self.assertEqual(len(probes), 2)
        a, b = probes
        self.assertIn("first command queue", a["head"])
        self.assertEqual(a["classes"], {"MTLDevice": "MTLSimDevice", "MTLCommandQueue": "MTLToolsCommandQueue"})
        self.assertEqual(a["missing"], {("MTLDevice", "newSharedTextureWithDescriptor:"): "MTLSimDevice"})
        self.assertEqual(a["optional"], {("MTLDevice", "newCounterHeap"): "MTLSimDevice"})
        self.assertEqual(a["none"], {"MTLAccelerationStructureCommandEncoder": "supportsRaytracing NO"})
        self.assertEqual(b["missing"], {("CAMetalDrawable", "presentedTime"): "CAMetalDrawable"})

    def test_diff(self):
        a, b = apicov.load_live(LIVE)
        da = apicov.diff_live(self.RESULT, a)
        self.assertEqual(da["classes"], [("MTLCommandQueue", "MTLSimCommandQueue", "MTLToolsCommandQueue")])
        self.assertEqual(da["live_only"], [])
        self.assertEqual(da["static_only"], [("MTLDevice", "supportsPlacementSparse", "missing")])
        db = apicov.diff_live(self.RESULT, b)
        self.assertEqual(db, {"classes": [], "live_only": [("CAMetalDrawable", "presentedTime", "simshim")],
                              "static_only": []})

    def test_diff_hidden(self):
        # the dump runs in a user app, where a method libsimshim hides answers NO like a missing one
        result = {"rows": [
            {"protocol": "MTLDevice", "sel": "newIndirectCommandBufferWithDescriptor:maxCommandCount:options:",
             "state": "aborts", "hidden": True, "optional": False},
            {"protocol": "MTLDevice", "sel": "sparseTileSizeWithTextureType:pixelFormat:sampleCount:",
             "state": "aborts", "hidden": True, "optional": False},
            {"protocol": "MTLDevice", "sel": "newRenderPipelineStateWithTileDescriptor:options:reflection:error:",
             "state": "aborts", "hidden": False, "optional": False},
        ]}
        probe, = apicov.load_live(
            "# x86Sim apicov live: Godot pid 7, after the device's first command queue; device MTLSimDevice\n"
            "# class MTLDevice MTLSimDevice\n"
            "MTLDevice newIndirectCommandBufferWithDescriptor:maxCommandCount:options: missing MTLSimDevice\n"
            "MTLDevice newRenderPipelineStateWithTileDescriptor:options:reflection:error: missing MTLSimDevice\n")
        d = apicov.diff_live(result, probe)
        self.assertEqual(d["live_only"], [("MTLDevice", "newRenderPipelineStateWithTileDescriptor:options:reflection:error:",
                                           "aborts")])
        self.assertEqual(d["static_only"], [("MTLDevice", "sparseTileSizeWithTextureType:pixelFormat:sampleCount:",
                                             "hidden")])
        self.assertEqual(apicov.shown_state(result["rows"][0]), "hidden")
        self.assertEqual(apicov.shown_state(result["rows"][2]), "aborts")

    def test_bad_dump(self):
        with self.assertRaises(ValueError):
            apicov.load_live("MTLDevice foo missing X\n")
        with self.assertRaises(ValueError):
            apicov.load_live("# x86Sim apicov live: x\nMTLDevice foo gone X\n")


@unittest.skipUnless(INPUTS, f"apicov: {WHY}")
class StaticCheck(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.res = apicov.check(INPUTS)
        cls.gaps = apicov.load_gaps()

    def test_no_problems(self):
        self.assertEqual(self.res["problems"], [])

    def test_every_gap_is_listed(self):
        unlisted, _ = apicov.judge(self.res, self.gaps)
        self.assertEqual(unlisted, [], "gaps apicov-gaps.txt does not list (apicov.py prints them)")

    def test_no_stale_lines(self):
        _, stale = apicov.judge(self.res, self.gaps)
        self.assertEqual(stale, [], "lines in apicov-gaps.txt that are no longer gaps: drop them")

    def test_present_methods_answer(self):
        rows = {(r["protocol"], r["sel"]): r["state"] for r in self.res["rows"]}
        self.assertEqual(rows[("MTLCommandBuffer", "presentDrawable:afterMinimumDuration:")], "simshim")
        self.assertEqual(rows[("CAMetalDrawable", "presentAfterMinimumDuration:")], "simshim")

    def test_aborts_are_seen(self):
        rows = {(r["protocol"], r["sel"]): r for r in self.res["rows"]}
        mesh = rows[("MTLDevice", "newRenderPipelineStateWithMeshDescriptor:options:reflection:error:")]
        self.assertIn(mesh["state"], ("aborts", "simshim"))
        if mesh["state"] == "aborts":
            self.assertEqual(mesh.get("message"), "not supported in the simulator")

    def test_raising_methods_are_hidden(self):
        # every method that raises or aborts, required or optional, is hidden, and nothing else
        for r in self.res["rows"]:
            self.assertEqual(r["hidden"], r["state"] in ("raises", "aborts"), f'{r["protocol"]} {r["sel"]} {r["state"]}')
        hidden = apicov.simshim_hidden()
        seen = {(r["where"], r["sel"]) for r in self.res["rows"] if r["hidden"]}
        adds = {s["sel"] for s in self.res["sites"] if s["kind"] == "adds"}
        adds |= {sel for sels in apicov.simshim_impl_tables().values() for sel in sels}  # the tables it carries
        # an entry no checked row reaches is libsimshim's now (a lane implemented it) or optional in a protocol
        # apicov does not read
        self.assertEqual(sorted(k for k in hidden if k not in seen and k[1] not in adds and not hidden[k]["why"]), [])

    def test_family_answers_by_mode(self):
        # simshim_features.h's answers as apicov reads them per mode: YES where the stack implements the feature,
        # the public query's NO (with its "no" line) where it does not
        feats = {f["name"]: f for f in self.res["features"]}
        for name in ("nonuniform-threadgroups", "msaa-depth-resolve", "msaa-stencil-resolve", "layered-rendering",
                     "viewport-arrays", "stencil-feedback", "float-atomics", "simdgroup-matrix", "texture-cube-array",
                     "texture-swizzle", "raster-order-groups"):
            for m, v in feats[name]["modes"].items():
                self.assertEqual(v["verdict"], "ok", f"{name} {m}")
        a64 = feats["atomics-64bit"]["modes"]
        self.assertEqual((a64["native-10/10"]["verdict"], a64["plain/10001"]["verdict"]), ("ok", "-"))
        # translation answers YES so the host refuses tessellated pipelines by name (simshim_features.h)
        self.assertEqual({v["verdict"] for v in feats["tessellation"]["modes"].values()}, {"ok"})

    def test_lossy_by_mode(self):
        lossy = next(f for f in self.res["features"] if f["name"] == "lossy-compression")
        self.assertEqual(lossy["modes"]["plain/10001"]["verdict"], "-")
        self.assertIn(lossy["modes"]["native-10/10"]["verdict"], ("gap", "ok", "live"))


if __name__ == "__main__":
    unittest.main()
