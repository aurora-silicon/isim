"""libsimshim's feature query answers (host/simshim/compat/simshim_features.h): Metal's own feature queries (and the
public one a row names) that MTLSimDevice answers instead of Metal's NO. A row answers YES when the process's mode is
one its feature works in (native: a profile above 1 and below 10000; translation: 10000 and up) and the process has one
of the row's GPU families; profile 0 and 1 (system processes) answer NO to every row. YES below is every answer for
every profile the stack gives; apicov's reading of the header (tests/metal/coverage/apicov.py) must agree with the
compiled one, and each row must be its feature's in apicov-features.txt. The indirect command buffer rows answer so
only once simshim_icb.m's entry points are in (simshim.c asks shim_icb_ready), and the function pointer row once
simshim_link.m's are (shim_link_ready); before, NO. YES below is on a GPU that offers everything a row can name
(VKMTL_OFFERS_*); without its offer a row answers NO (test_offers)."""
import os
import re
import shutil
import subprocess
import sys
import tempfile
import tomllib
import unittest

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", ".."))
HDR = os.path.join(ROOT, "host", "simshim", "compat", "simshim_features.h")
MTLPROBE = os.path.join(ROOT, "tests", "metal", "mtlprobe.m")
COVERAGE = os.path.join(ROOT, "tests", "metal", "coverage")
if COVERAGE not in sys.path:  # last: the suite's modules (report, case) keep their names
    sys.path.append(COVERAGE)
import apicov  # noqa: E402

SELECTORS = [
    "supportsTextureCubeArray", "supportsTextureSwizzle", "supportsTessellation", "supportsLossyCompression",
    "supportsNonUniformThreadgroupSize", "supportsRasterOrderGroups", "areRasterOrderGroupsSupported",
    "supportsMSAADepthResolve", "supportsMSAADepthResolveFilter", "supportsMSAAStencilResolve",
    "supportsLayeredRendering", "supportsViewportAndScissorArray", "supportsStencilFeedback", "supportsAtomicFloat",
    "supportsSIMDGroupMatrix", "supportsAtomicUlongVoidMinMax",
    "supportsGFXIndirectCommandBuffers", "supportsCMPIndirectCommandBuffers", "supportsFunctionPointers",
    "supportsFunctionPointersFromRender"]


def apple(n):
    return {f"Apple{k}" for k in range(1, n + 1)}


APPLE3 = {"supportsTextureCubeArray", "supportsTextureSwizzle", "supportsTessellation", "supportsMSAADepthResolve",
          "supportsMSAADepthResolveFilter", "supportsGFXIndirectCommandBuffers", "supportsCMPIndirectCommandBuffers"}
APPLE4 = APPLE3 | {"supportsNonUniformThreadgroupSize", "supportsRasterOrderGroups", "areRasterOrderGroupsSupported"}
APPLE5 = APPLE4 | {"supportsMSAAStencilResolve", "supportsLayeredRendering", "supportsViewportAndScissorArray",
                   "supportsStencilFeedback"}
APPLE7 = APPLE5 | {"supportsAtomicFloat", "supportsSIMDGroupMatrix", "supportsFunctionPointers",
                   "supportsFunctionPointersFromRender"}
# translation with Mac2: every row of a feature metal2vulkan runs (raster order groups included: the sample interlock
# orders them at one sample, and a multisampled pipeline with one is refused by name), and tessellation, which the
# host refuses by name (Metal's validation would stop the process on a NO); indirect command buffers, whose GPU
# encoding kernel the host refuses by name; compute function pointers (render ones are native only); Apple1-7
# (simshim adds them for 10001) claim nothing more there
MAC2 = {"supportsTextureCubeArray", "supportsTextureSwizzle", "supportsTessellation",
        "supportsNonUniformThreadgroupSize", "supportsRasterOrderGroups", "areRasterOrderGroupsSupported",
        "supportsMSAADepthResolve", "supportsMSAADepthResolveFilter",
        "supportsMSAAStencilResolve", "supportsLayeredRendering", "supportsViewportAndScissorArray",
        "supportsStencilFeedback", "supportsAtomicFloat", "supportsSIMDGroupMatrix",
        "supportsGFXIndirectCommandBuffers", "supportsCMPIndirectCommandBuffers", "supportsFunctionPointers"}

# the queries that follow the host's GPU (the rows that name an offer), by the selector vkmtl_proto.h gives each offer:
# YES from Apple7 (where Apple's tables say it varies by GPU, or every GPU has it) and with Mac2
with open(os.path.join(ROOT, "host", "metalhostd", "vkmtl_proto.h")) as _f:
    OFFERS = {n: (int(v), sel) for n, v, sel in re.findall(r"#define VKMTL_OFFERS_(\w+) (\d+)u\s*// (\w+)", _f.read())}
OFFERED = {r["sel"] for r in apicov.simshim_feature_rows() if r["offers"]}

# (profile, the families -supportsFamily: answers there) -> the selectors that answer YES, OFFERED aside
CASES = [
    # system processes (profile 1: Apple1, Apple2), and a device before its connect reply: NO to every row, as
    # MTLSimDriver answers
    ((0, apple(1)), set()),
    ((1, apple(2)), set()),
    # native profiles: iOS profile n's families (A8 Apple2, A9 Apple3, A11 Apple4, A12 Apple5, A14 Apple7, A15 Apple8)
    ((3, apple(2)), set()),
    ((4, apple(3)), APPLE3),
    ((5, apple(4)), APPLE4),
    ((6, apple(5)), APPLE5),
    ((8, apple(7)), APPLE7),
    ((9, apple(8)), APPLE7 | {"supportsLossyCompression"}),
    # metalhostd's native AGX profiles in a user app: g15s, g16g, g17p (10: Apple1-9) and g17s (12: Apple1-10)
    ((10, apple(9)), set(SELECTORS)),
    ((12, apple(10)), set(SELECTORS)),
    # translation: 10001 (a user app on a translating host: Mac2, and simshim's Apple1-7), 10002, and 10000 (no Mac2)
    ((10001, apple(7) | {"Mac2"}), MAC2),
    ((10002, apple(2) | {"Mac2"}), MAC2),
    ((10000, apple(2)), set()),
]

DRIVER = r"""
#include <stdio.h>
#include <stdlib.h>
#include "simshim_features.h"
int main(int argc, char** argv)
{
	unsigned offers = (unsigned) strtoul(argv[1], NULL, 0);
	for (int i = 2; i + 1 < argc; i += 2) {
		uint64_t p = strtoull(argv[i], NULL, 0);
		unsigned fams = (unsigned) strtoul(argv[i + 1], NULL, 0);
		for (size_t f = 0; f < SHIM_FEAT_N; f++)
			printf("%s%d", f ? " " : "", shim_feat_supported(f, p, fams, offers));
		printf("\n");
	}
	for (size_t f = 0; f < SHIM_FEAT_N; f++)
		printf("%s%d", f ? " " : "", shim_feat_icb_row(f));
	printf("\n");
	for (size_t f = 0; f < SHIM_FEAT_N; f++)
		printf("%s%d", f ? " " : "", shim_feat_link_row(f));
	printf("\n");
	for (size_t f = 0; f < SHIM_FEAT_N; f++)
		printf("%s%s", f ? " " : "", shim_feat_rows[f].sel);
	printf("\n");
	for (unsigned b = 0; b < SHIM_FAM_BITS; b++)
		printf("%s%ld", b ? " " : "", shim_feat_family(b));
	printf("\n");
	return 0;
}
"""


def mask(fams):
    """SHIM_FAM_* bits of a family set"""
    return sum(1 << (int(f[5:]) - 1) for f in fams if f.startswith("Apple")) | (1 << 10 if "Mac2" in fams else 0)


def codes(fams):
    return {apicov.FAMILIES[f] for f in fams}


@unittest.skipUnless(shutil.which("cc"), "no host C compiler")
class FeatureQueries(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        with tempfile.TemporaryDirectory() as d:
            src, exe = os.path.join(d, "t.c"), os.path.join(d, "t")
            with open(src, "w") as f:
                f.write(DRIVER)
            subprocess.run(["cc", "-std=c11", "-Wall", "-Werror", "-I", os.path.dirname(HDR), "-o", exe, src],
                           check=True)
            args = []
            for (p, fams), _ in CASES:
                args += [str(p), str(mask(fams))]

            def run(offers):
                lines = subprocess.run([exe, str(offers)] + args, check=True, capture_output=True, text=True).stdout.splitlines()
                return lines, [[a == "1" for a in ln.split()] for ln in lines[:len(CASES)]]
            cls.offers = apicov.simshim_offers()
            out, cls.answers = run(sum(cls.offers.values()))
            # the answers on a GPU that offers nothing, and on one that lacks each offer
            cls.without = {name: run(sum(cls.offers.values()) & ~bit)[1] for name, bit in cls.offers.items()}
            cls.nothing = run(0)[1]
        cls.icb_rows = [g == "1" for g in out[len(CASES)].split()]
        cls.link_rows = [g == "1" for g in out[len(CASES) + 1].split()]
        cls.sels, cls.family_codes = out[-2].split(), [int(c) for c in out[-1].split()]
        cls.rows = apicov.simshim_feature_rows()

    def test_selectors(self):
        self.assertEqual([s for s in self.sels if s not in OFFERED], SELECTORS)
        self.assertEqual(apicov.simshim_feature_queries(), self.sels)

    def test_icb_rows(self):
        # the rows simshim_icb.m carries: simshim.c answers them NO until its entry points are in
        self.assertEqual([s for s, g in zip(self.sels, self.icb_rows) if g],
                         ["supportsGFXIndirectCommandBuffers", "supportsCMPIndirectCommandBuffers"])
        with open(os.path.join(ROOT, "host", "simshim", "compat", "simshim.c")) as fh:
            src = fh.read()
        self.assertRegex(src, r"!shim_feat_icb_row\(f\)\s*\|\|\s*shim_icb_ready\(\)")

    def test_link_row(self):
        # the rows simshim_link.m carries: simshim.c answers them NO until the link client is in
        self.assertEqual([s for s, g in zip(self.sels, self.link_rows) if g],
                         ["supportsFunctionPointers", "supportsFunctionPointersFromRender"])
        with open(os.path.join(ROOT, "host", "simshim", "compat", "simshim.c")) as fh:
            src = fh.read()
        self.assertRegex(src, r"!shim_feat_link_row\(f\)\s*\|\|\s*shim_link_ready\(\)")

    def test_family_bits(self):
        self.assertEqual(self.family_codes, [1000 + n for n in range(1, 11)] + [2002])

    def test_answers(self):
        for ((p, fams), yes), got in zip(CASES, self.answers):
            offered = OFFERED if p > 1 and fams & {"Apple7", "Mac2"} else set()
            self.assertEqual({s for s, a in zip(self.sels, got) if a}, yes | offered, f"profile {p}, {sorted(fams)}")

    def test_offers(self):
        # a row that names offers answers NO on a GPU without one of them, and every other row as before
        for lacking, answers in [*self.without.items(), (None, self.nothing)]:
            for ((p, _), _), full, got in zip(CASES, self.answers, answers):
                for r, f, g in zip(self.rows, full, got):
                    lacks = bool(r["offers"]) if lacking is None else lacking in r["offers"]
                    self.assertEqual(g, f and not lacks, f"{r['sel']} without {lacking or 'any offer'}, profile {p}")

    def test_offers_are_one_list(self):
        # libsimshim's, metalhostd's and mtlvk's names of the bits are the same, one bit each
        host = {n: v for n, (v, _) in OFFERS.items()}
        with open(os.path.join(ROOT, "linux", "mtlvk", "src", "proto.rs")) as fh:
            vk = {n: int(v) for n, v in re.findall(r"pub const OFFERS_(\w+): u32 = (\d+);", fh.read())}
        self.assertEqual(self.offers, host)
        self.assertEqual(self.offers, vk)
        self.assertEqual(sorted(self.offers.values()), [1 << k for k in range(len(self.offers))])
        # a row names the one offer its feature's public query is of (Metal's own query has a row beside it)
        query = {f["name"]: f["query"] for f in apicov.load_features()[1]}
        for r in self.rows:
            if r["offers"]:
                self.assertEqual([OFFERS[n][1] for n in r["offers"]], [query[r["feature"]]])
        with open(os.path.join(ROOT, "host", "simshim", "compat", "simshim.c")) as fh:
            self.assertRegex(fh.read(), r"shim_feat_rows\[f\]\.offers\s*\?\s*shim_carry_offers\(self\)")

    def test_apicov_reads_the_same(self):
        for ((p, fams), _), got in zip(CASES, self.answers):
            want = [apicov.simshim_feature_answer(self.rows, s, p, codes(fams)) for s in self.sels]
            self.assertEqual(got, want, f"profile {p}")

    def test_modes_in_the_features_file(self):
        # every mode apicov checks is one of the cases, with the same families
        modes, _ = apicov.load_features()
        cases = {p: codes(fams) for (p, fams), _ in CASES}
        for md in modes:
            self.assertIn(md["profile"], cases, md["name"])
            claimed = {f for f in md["families"] if 1001 <= f <= 1010 or f == 2002}
            self.assertEqual(claimed, cases[md["profile"]], md["name"])

    def test_system_processes_answer_no(self):
        # profile 0 and 1 whatever the families: the guard for system UI
        for p in (0, 1):
            for s in self.sels:
                self.assertFalse(apicov.simshim_feature_answer(self.rows, s, p, codes(apple(10) | {"Mac2"})), s)

    def test_rows_are_features(self):
        _, feats = apicov.load_features()
        by = {f["name"]: f for f in feats}
        # Metal's queries the features file does not name: the debug layer's resolve filter question
        extra = {"supportsMSAADepthResolveFilter": "msaa-depth-resolve"}
        for r in self.rows:
            self.assertIn(r["feature"], by, r["sel"])
            f = by[r["feature"]]
            self.assertTrue(r["sel"] in (f["metal"], f["query"]) or extra.get(r["sel"]) == f["name"], r["sel"])
            self.assertEqual(r["families"], {apicov.FAMILIES[w] for w in f["families"]}, r["sel"])
            self.assertTrue(r["modes"] and r["modes"] <= {"native", "translation"}, r["sel"])
            self.assertTrue(r["why"].strip(), r["sel"])

    def test_public_query_agrees(self):
        # a feature whose public query a row answers: the same answer as Metal's own query, in every case
        _, feats = apicov.load_features()
        for f in feats:
            if f["query"] in self.sels and f["metal"] in self.sels:
                q, m = self.sels.index(f["query"]), self.sels.index(f["metal"])
                for ((p, _), _), got in zip(CASES, self.answers):
                    self.assertEqual(got[q], got[m], f"{f['name']} on profile {p}")

    def test_metalhostd_answers_as_the_row(self):
        # metalhostd's VKMTLDevice answers -areRasterOrderGroupsSupported from the same row (vk_feat_row over
        # simshim_features.h), and every build of it has the header: the arm64 build script ships it, and the guest
        # binary group lists it among the sources
        with open(os.path.join(ROOT, "host", "metalhostd", "vkmtl.m")) as fh:
            vk = fh.read()
        self.assertIn('#include "simshim_features.h"\n', vk)
        self.assertIn('- (BOOL)areRasterOrderGroupsSupported { return vk_feat_row(self, "areRasterOrderGroupsSupported"); }',
                      vk)
        self.assertIn("shim_feat_supported(f, d->_profile, fams, g_vk_offers)", vk)
        with open(os.path.join(ROOT, "build", "mac-build-arm64-shims.sh")) as fh:
            ship = next(ln for ln in fh if "vkmtl.m vkmtl_proto.h" in ln)
        self.assertIn(" simshim_features.h", ship)
        with open(os.path.join(ROOT, "tests", "ci", "guest-binaries.toml"), "rb") as fh:
            group = next(g for g in tomllib.load(fh)["group"] if g["name"] == "metalhostd")
        self.assertIn("host/simshim/compat/simshim_features.h", group["sources"])

    def test_mtlprobe_checks(self):
        # each feature's probe is an mtlprobe features check that needs the feature's families
        with open(MTLPROBE) as fh:
            src = fh.read()
        checks = {n: {int(c) for c in fams.split(",")}
                  for n, fams in re.findall(r'\{\s*"([\w-]+)",\s*feat_\w+,\s*\{\s*([\d,\s]+)\}\s*\}', src)}
        _, feats = apicov.load_features()
        for f in feats:
            if f["probe"]:
                self.assertIn(f["probe"], checks, f["name"])
                self.assertEqual(checks[f["probe"]], {apicov.FAMILIES[w] for w in f["families"]}, f["name"])


@unittest.skipUnless(shutil.which("cc"), "no host C compiler")
class KeptCompressionType(unittest.TestCase):
    def test_lossy_kept_lossless(self):
        # MTLTextureCompressionType: Lossless 0, Lossy 1; anything else (a later type) is kept as it is
        src = r"""
#include <stdio.h>
#include "simshim_features.h"
int main(void)
{
	if (!shim_compression_setter("v24@0:8q16") || !shim_compression_setter("v24@0:8Q16") ||
	    !shim_compression_setter("v24@0:8q") || !shim_compression_setter("v24@0:8Q") ||
	    shim_compression_setter(NULL) || shim_compression_setter("v24@0:8i16") ||
	    shim_compression_setter("v24@0:8q24") || shim_compression_setter("v32@0:8q16q24"))
		return 1;
	for (long t = 0; t < 4; t++)
		printf("%ld ", shim_kept_compression_type(t));
	printf("\n");
	return 0;
}
"""
        with tempfile.TemporaryDirectory() as d:
            c, exe = os.path.join(d, "k.c"), os.path.join(d, "k")
            with open(c, "w") as f:
                f.write(src)
            subprocess.run(["cc", "-std=c11", "-Wall", "-Werror", "-I", os.path.dirname(HDR), "-o", exe, c], check=True)
            out = subprocess.run([exe], check=True, capture_output=True, text=True).stdout.split()
        self.assertEqual(out, ["0", "0", "2", "3"])

    def test_hook_installed_with_the_families(self):
        # simshim.c keeps the setter's own work (the original runs with the kept type) and installs it beside the
        # feature queries, once
        with open(os.path.join(ROOT, "host", "simshim", "compat", "simshim.c")) as f:
            src = f.read()
        self.assertIn("if (!shim_compression_setter(t))", src)
        self.assertIn("shim_lossless_orig(self, sel, kept);", src)
        self.assertEqual(src.count("\tshim_lossless_install();\n"), 1)
        self.assertIn("\tshim_feat_install(d);\n\tshim_lossless_install();\n", src)


if __name__ == "__main__":
    unittest.main()
