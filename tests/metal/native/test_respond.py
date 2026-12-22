"""libsimshim's truthful respondsToSelector: (host/simshim/compat/simshim_respond.h and simshim_respond.c): the table of
Metal methods whose live implementation is still Apple's raising or aborting stub, kept in step with
tests/metal/coverage/apicov-gaps.txt, and the SEL set a user app looks it up in. Each "raises on <class>" or
"aborts on <class>" line there is an entry of the table and the other way round, unless the entry says why it has no
line (an optional method) or libsimshim implements the method now (the lane that closes a gap drops its line and
needs no edit of the table). Methods that raise or abort only on some paths are implemented and stay out. The check
against the runtime itself (each entry is its class's own method and raises or aborts there) is test_apicov.py's."""
import os
import re
import shutil
import subprocess
import sys
import tempfile
import unittest

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", ".."))
COVERAGE = os.path.join(ROOT, "tests", "metal", "coverage")
if COVERAGE not in sys.path:  # appended: coverage/report.py is not suite/report.py (test_suite3d)
    sys.path.append(COVERAGE)
import apicov  # noqa: E402

HDR = os.path.join(apicov.SIMSHIM, "simshim_respond.h")
SRC = os.path.join(apicov.SIMSHIM, "simshim_respond.c")
STUB = re.compile(r"(raises|aborts) on (\w+):")

# implemented, raising or aborting only on some paths (apicov's "guarded" and "aborts-if"), iOS 27.3 (24C64)
SOME_PATHS = [
    "setVertexBuffer:offset:attributeStride:atIndex:", "setVertexBuffers:offsets:attributeStrides:withRange:",
    "setVertexBufferOffset:attributeStride:atIndex:", "setVertexBytes:length:attributeStride:atIndex:",
    "setBuffer:offset:attributeStride:atIndex:", "setBuffers:offsets:attributeStrides:withRange:",
    "setBufferOffset:attributeStride:atIndex:", "setBytes:length:attributeStride:atIndex:",
    "accelerationStructureSizesWithDescriptor:", "heapAccelerationStructureSizeAndAlignWithSize:",
    "accelerationStructureCommandEncoder", "accelerationStructureCommandEncoderWithDescriptor:",
    "setAccelerationStructure:atIndex:", "minimumLinearTextureAlignmentForPixelFormat:",
]


def gap_stubs():
    """{(class, sel): kind} from apicov-gaps.txt's raises and aborts lines"""
    out = {}
    for (proto, sel), (_tag, reason) in apicov.load_gaps().items():
        m = STUB.match(reason)
        if m and not proto.startswith("feature:"):
            kind, cls = m.groups()
            if out.setdefault((cls, sel), kind) != kind:
                raise AssertionError(f"apicov-gaps.txt: -[{cls} {sel}] both raises and aborts")
    return out


def simshim_adds():
    """the selectors libsimshim's source puts on some class: its sites and the tables it carries (IMPL_TABLES)"""
    adds = {s["sel"] for s in apicov.simshim_sites() if s["kind"] == "adds"}
    return adds | {sel for sels in apicov.simshim_impl_tables().values() for sel in sels}


class Table(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.table = apicov.simshim_hidden()
        cls.gaps = gap_stubs()

    def test_well_formed(self):
        self.assertGreater(len(self.table), 0)
        with open(HDR) as f:
            text = f.read()
        bound = int(re.search(r"#define\s+SHIM_RESP_CLASSES_MAX\s+(\d+)", text).group(1))
        classes = {c for c, _ in self.table}
        self.assertLessEqual(len(classes), bound, "more classes than simshim_respond.c has respondsToSelector: slots")
        for (c, sel), h in self.table.items():
            self.assertRegex(c, r"^_?MTL\w+$")
            self.assertEqual(sel.count(":"), len(re.findall(r"\w+:", sel)), f"-[{c} {sel}]")
            self.assertIn(h["kind"], ("raises", "aborts"))

    def test_every_gap_stub_is_hidden(self):
        missing = sorted(k for k in self.gaps if k not in self.table)
        self.assertEqual(missing, [], "raises/aborts lines of apicov-gaps.txt simshim_respond.h lacks: add them")
        kinds = sorted((c, s, k, self.table[(c, s)]["kind"]) for (c, s), k in self.gaps.items()
                       if self.table[(c, s)]["kind"] != k)
        self.assertEqual(kinds, [], "entries whose kind is not the gap line's")

    def test_every_entry_has_a_reason(self):
        adds = simshim_adds()
        stray = sorted(f"-[{c} {s}]" for (c, s), h in self.table.items()
                       if (c, s) not in self.gaps and not h["why"] and s not in adds)
        self.assertEqual(stray, [], "entries with no gap line, no why and no libsimshim implementation: drop them")
        # a why is only for an entry with no line: one with a line says nothing more
        both = sorted(f"-[{c} {s}]" for (c, s), h in self.table.items() if (c, s) in self.gaps and h["why"])
        self.assertEqual(both, [])

    def test_some_paths_stay_visible(self):
        sels = {s for _, s in self.table}
        self.assertEqual(sorted(sels & set(SOME_PATHS)), [])

    def test_placement_sparse(self):
        # -[MTLSimDevice supportsPlacementSparse]: no gap line. respond.c adds NO in every process; with Metal 4,
        # simshim_mtl4.m puts (replacing) what mtlvk offers (dev_sparse_offered: YES only with VKMTL_FEATURE_SPARSE)
        self.assertNotIn(("MTLDevice", "supportsPlacementSparse"), apicov.load_gaps())
        sites = [s for s in apicov.simshim_sites() if s["sel"] == "supportsPlacementSparse"]
        self.assertEqual([(s["file"], s["cls"], s["kind"]) for s in sites],
                         [("simshim_mtl4.m", ["MTLSimDevice"], "adds"), ("simshim_respond.c", ["MTLSimDevice"], "adds")])
        self.assertTrue(apicov.simshim_func_mentions("dev_sparse_offered", "sp_offered"))
        self.assertTrue(apicov.simshim_func_mentions("resp_no", "NO"))

    def test_classes_of_the_brief(self):
        # one class per stub image: Metal's abstract classes, MTLSimDriver's, MetalSerializer's
        self.assertEqual(sorted({c for c, _ in self.table}),
                         ["MTLSerializerBlitCommandEncoder", "MTLSerializerComputeCommandEncoder",
                          "MTLSerializerRenderCommandEncoder", "MTLSimArgumentEncoder", "MTLSimCommandBuffer",
                          "MTLSimDevice", "_MTLCommandEncoder", "_MTLComputePipelineState", "_MTLDevice", "_MTLHeap",
                          "_MTLRenderPipelineState"])


class Source(unittest.TestCase):
    """simshim_respond.c: the hide only in a user app, nothing slow on the way"""

    @classmethod
    def setUpClass(cls):
        with open(SRC) as f:
            cls.text = f.read()
        cls.bodies = {fn: cls.text[s:e] for fn, s, e in apicov.functions(cls.text, apicov._blank(cls.text))}

    def test_user_apps_only(self):
        body = self.bodies["resp_added"]
        gate = re.search(r"if\s*\(\s*!resp_user\s*\)\s*return\s*;", body)
        self.assertIsNotNone(gate, "resp_added installs nothing past an if (!resp_user) return;")
        sparse = body.index("supportsPlacementSparse")
        self.assertLess(sparse, gate.start(), "supportsPlacementSparse is put in every process")
        for fn in ("resp_install_metal", "resp_install_tools"):
            calls = [n for n, b in self.bodies.items() if re.search(r"\b" + fn + r"\s*\(", b)]
            self.assertEqual(calls, ["resp_added"], f"{fn} is called from resp_added only")
            self.assertGreater(body.index(fn + "("), gate.end(), f"{fn} runs past the user-app gate")
        self.assertRegex(self.text, r"resp_user\s*=[^;]*shim_user_app\(")
        self.assertEqual(len(re.findall(r"\bresp_user\s*=[^=]", self.text)), 1, "resp_user is set once, at load")

    def test_hot_path(self):
        slow = re.compile(r"\b(malloc|calloc|realloc|free|\w*lock\w*|\w*printf|NSLog|os_log\w*|pthread_\w+|"
                          r"dispatch_\w+|sel_registerName|objc_getClass|getenv)\s*\(")
        for fn in ("resp_hidden", "resp_inst", "resp_class", "resp_tools"):
            self.assertIsNone(slow.search(self.bodies[fn]), fn)
        # the one log line of a hidden method: once each, behind an atomic flag
        say = self.bodies["resp_say"]
        self.assertRegex(say, r"__atomic_exchange_n\(&resp_said\[e\]")
        self.assertEqual([n for n, b in self.bodies.items() if re.search(r"\bresp_say\s*\(", b)], ["resp_hidden"])

    def test_compares_the_installed_stub(self):
        # hidden only while the class runs the IMP recorded at install: a real one put later answers YES
        self.assertRegex(self.bodies["resp_hidden"], r"now\s*==\s*resp_stub\[e\]")
        self.assertIn("resp_same_image", self.bodies["resp_install_metal"])


DRIVER = r"""
#include <stdio.h>
#include <string.h>
#include "simshim_respond.h"
static struct shim_resp_set set;
static int16_t next[SHIM_RESP_N];
// one key per selector name, as sel_registerName gives one SEL: the string of its first entry
static size_t first_of(size_t e)
{
	size_t k = 0;
	while (k < e && strcmp(shim_resp_stubs[k].sel, shim_resp_stubs[e].sel) != 0)
		k++;
	return k;
}
static const void* key_of(size_t e)
{
	return shim_resp_stubs[first_of(e)].sel;
}
static unsigned probes(const void* key)
{
	unsigned h = shim_resp_hash(key), n = 1;
	while (set.key[h] && set.key[h] != key) {
		h = (h + 1) & (SHIM_RESP_SET_SIZE - 1);
		n++;
	}
	return n;
}
int main(void)
{
	for (size_t e = 0; e < SHIM_RESP_N; e++)
		if (!shim_resp_set_add(&set, next, key_of(e), (int) e))
			return 2;
	unsigned bad = 0, shared = 0, hmax = 0, hsum = 0, mmax = 0, msum = 0, nmiss = 0, classes = 0;
	for (size_t e = 0; e < SHIM_RESP_N; e++) {
		const void* k = key_of(e);
		int found = 0, len = 0;
		for (int i = shim_resp_set_find(&set, k); i >= 0; i = next[i], len++) {
			bad += strcmp(shim_resp_stubs[i].sel, shim_resp_stubs[e].sel) != 0;
			found |= (size_t) i == e;
		}
		bad += !found;
		shared += len > 1 && first_of(e) == e;
		unsigned p = probes(k);
		hsum += p;
		hmax = p > hmax ? p : hmax;
		size_t c = 0;
		while (c < e && strcmp(shim_resp_stubs[c].cls, shim_resp_stubs[e].cls) != 0)
			c++;
		classes += c == e;
	}
	// every other selector: a pointer that is not one of the table's
	static char other[1 << 14];
	for (size_t m = 0; m < sizeof other; m += 8, nmiss++) {
		bad += shim_resp_set_find(&set, other + m) != -1;
		unsigned p = probes(other + m);
		msum += p;
		mmax = p > mmax ? p : mmax;
	}
	printf("n %zu\nbad %u\nshared %u\nclasses %u\nhit %u %u\nmiss %u %u\n", (size_t) SHIM_RESP_N, bad, shared,
		classes, hmax, hsum * 100 / (unsigned) SHIM_RESP_N, mmax, msum * 100 / nmiss);
	return 0;
}
"""


@unittest.skipUnless(shutil.which("cc"), "no host C compiler")
class SelectorSet(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        with tempfile.TemporaryDirectory() as d:
            src, exe = os.path.join(d, "t.c"), os.path.join(d, "t")
            with open(src, "w") as f:
                f.write(DRIVER)
            subprocess.run(["cc", "-std=c11", "-O1", "-Wall", "-Wextra", "-Werror", "-I", os.path.dirname(HDR),
                            "-o", exe, src], check=True)
            out = subprocess.run([exe], check=True, capture_output=True, text=True).stdout
        cls.out = {ln.split()[0]: [int(w) for w in ln.split()[1:]] for ln in out.splitlines()}
        cls.table = apicov.simshim_hidden()

    def test_count(self):
        # the C table is the one apicov reads
        self.assertEqual(self.out["n"], [len(self.table)])
        self.assertEqual(self.out["classes"], [len({c for c, _ in self.table})])

    def test_lookup(self):
        # every entry found under its selector, nothing under another pointer
        self.assertEqual(self.out["bad"], [0])
        sels = [s for _, s in self.table]
        self.assertEqual(self.out["shared"], [len({s for s in sels if sels.count(s) > 1})])

    def test_probes(self):
        # at most half full: a hit or a miss is a probe or two (means are x100)
        hmax, hmean = self.out["hit"]
        mmax, mmean = self.out["miss"]
        self.assertLessEqual(hmean, 200)
        self.assertLessEqual(mmean, 300)
        self.assertLessEqual(max(hmax, mmax), 24)


if __name__ == "__main__":
    unittest.main()
