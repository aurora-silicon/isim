"""System processes keep the GPU answers int-3.4 (isim 226fc6de) gave them. backboardd, SpringBoard, the daemons and
the runtime's own apps answer profile 1 end to end (the plain glow fix, 3f3e4abf), and nothing libsimshim answers may
change that: its featureProfile, supportsFamily:, limit seed, argument buffer tier and feature query code
(host/simshim/compat/simshim.c, with simshim_userapp.h and simshim_features.h) is compiled here as it is, against a
stub MTLSimDevice and a stub Metal, and asked as a system process on each host profile. int-3.4's answers there:
featureProfile 1 (0 before the connect reply); exactly the families Metal gives profile 1 (Apple1, Apple2, Common1);
the driver's own limits (512 threads per dimension, 16 KiB of threadgroup memory); argument buffers tier 1; and NO
from every feature query libsimshim answers: int-3.4's own NO for cube arrays, swizzle, tessellation and lossy
compression, and Metal's for the rest, which MTLSimDevice inherited then. With apicov's inputs, StaticCheck reads
Metal's own code for those."""
import os
import re
import shutil
import subprocess
import sys
import tempfile
import unittest

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", ".."))
COMPAT = os.path.join(ROOT, "host", "simshim", "compat")
COVERAGE = os.path.join(ROOT, "tests", "metal", "coverage")
if COVERAGE not in sys.path:  # last: the suite's modules (report, case) keep their names
    sys.path.append(COVERAGE)
import apicov  # noqa: E402

# simshim.c's functions behind every answer a system process gets
FUNCS = ["shim_fam_profile_of", "shim_fam_mac", "shim_fam_supports", "shim_fam_profile", "shim_fam_seed",
         "shim_fam_iab", "shim_feat_answer", "shim_feat_imp", "shim_feat_install"]
# every family code -supportsFamily: is asked for (MTLGPUFamily), and the ones Metal gives profile 1
FAMILY_CODES = list(range(1001, 1012)) + [2001, 2002, 3001, 3002, 3003, 4001, 4002, 5001, 5002]
PROFILE1_FAMILIES = {1001, 1002, 3001}
# the host's profile in the connect reply: a translating host (1), metalhostd's native AGX profiles (10, 12), none yet
HOSTS = [0, 1, 10, 12]

PRELUDE = r"""
#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include "simshim_userapp.h"
#include "simshim_features.h"
struct stub_dev { uint64_t isa, prof, tg[3], mem; };
typedef struct stub_dev* id;
typedef const char* SEL;
typedef struct stub_class* Class;
typedef const char* Method;
typedef void (*IMP)(void);
static SEL stub_sels[64];
static SEL sel_registerName(const char* n)
{
	for (int i = 0; i < 64; i++) {
		if (!stub_sels[i]) { stub_sels[i] = strdup(n); return stub_sels[i]; }
		if (!strcmp(stub_sels[i], n)) return stub_sels[i];
	}
	abort();
}
// Metal: _MTLDevice's feature queries, and its family list for MTLSimDriver's featureProfile 1
static Method class_getInstanceMethod(Class c, SEL s) { (void) c; (void) s; return "B16@0:8"; }
static const char* method_getTypeEncoding(Method m) { return m; }
static struct { SEL sel; IMP imp; } stub_added[64];
static int stub_nadded;
static bool class_addMethod(Class c, SEL s, IMP imp, const char* types) { (void) c; (void) types;
	stub_added[stub_nadded].sel = s; stub_added[stub_nadded++].imp = imp; return true; }
static bool metal_supports(id self, SEL sel, long f) { (void) self; (void) sel;
	return f == 1001 || f == 1002 || f == 3001; }
static unsigned long metal_profile(id self, SEL sel) { (void) self; (void) sel; return 1; }
static uint32_t metal_iab(id self, SEL sel) { (void) self; (void) sel; return 0; }
static void metal_initfam(id self, SEL sel) { (void) self; (void) sel; }
static bool (*shim_fam_supports_orig)(id, SEL, long) = metal_supports;
static unsigned long (*shim_fam_profile_orig)(id, SEL) = metal_profile;
static uint32_t (*shim_fam_iab_orig)(id, SEL) = metal_iab;
static int shim_fam_mode = 1;
static bool shim_fam_user;
static ptrdiff_t shim_fam_off_prof = offsetof(struct stub_dev, prof), shim_fam_off_tg = offsetof(struct stub_dev, tg),
	shim_fam_off_mem = offsetof(struct stub_dev, mem);
static int shim_fam_key = 1, shim_fam_fkey = 2;
#define pthread_getspecific(k) ((void) (k), (void*) 0)
static SEL shim_fam_sel_fam, shim_fam_sel_initfam;
static SEL shim_feat_sels[SHIM_FEAT_N];
// simshim_icb.m in: the indirect command buffer rows still answer profile 1 NO
static int shim_icb_ready(void) { return 1; }
// simshim_link.m in: the function pointer rows still answer profile 1 NO
static int shim_link_ready(void) { return 1; }
// a host whose GPU offers everything: the rows that name an offer still answer profile 1 NO, and never ask
static int stub_offers_asked;
static uint32_t shim_carry_offers(id dev) { (void) dev; stub_offers_asked++; return ~0u; }
static bool shim_fam_supports(id self, SEL sel, long family);
// objc_msgSend as MTLSimDevice answers once libsimshim is in: supportsFamily: is shim_fam_supports
static long stub_msgSend(id self, SEL sel, long a)
{
	if (sel == shim_fam_sel_fam) return shim_fam_supports(self, sel, a);
	if (sel == shim_fam_sel_initfam) { metal_initfam(self, sel); return 0; }
	abort();
}
#define objc_msgSend stub_msgSend
"""

MAIN = r"""
int main(void)
{
	shim_fam_sel_fam = sel_registerName("supportsFamily:");
	shim_fam_sel_initfam = sel_registerName("initGPUFamilySupport");
	static const long codes[] = { CODES };
	static const uint64_t hosts[] = { HOSTS };
	shim_feat_install(NULL);
	for (size_t h = 0; h < sizeof hosts / sizeof *hosts; h++) {
		struct stub_dev d = { 0, hosts[h], { 512, 512, 512 }, 16384 };
		printf("host %llu profile %lu families", (unsigned long long) hosts[h], shim_fam_profile(&d, NULL));
		for (size_t i = 0; i < sizeof codes / sizeof *codes; i++)
			if (shim_fam_supports(&d, shim_fam_sel_fam, codes[i])) printf(" %ld", codes[i]);
		shim_fam_seed(&d);
		printf(" limits %llu %llu %llu %llu iab %u queries", (unsigned long long) d.tg[0], (unsigned long long) d.tg[1],
			(unsigned long long) d.tg[2], (unsigned long long) d.mem, shim_fam_iab(&d, NULL));
		for (int i = 0; i < stub_nadded; i++)
			printf(" %s=%d", stub_added[i].sel, ((bool (*)(id, SEL)) stub_added[i].imp)(&d, stub_added[i].sel));
		printf("\n");
	}
	return 0;
}
"""


def extract(path, names):
    """the source of each named top-level function in a C file, in the file's order"""
    with open(path) as f:
        text = f.read()
    code = apicov._blank(text)
    out = []
    for name, start, end in apicov.functions(text, code):
        if name in names:
            sig = list(re.finditer(r"^static\b[^;{}]*?\b" + name + r"\s*\(", code[:start], re.M))
            out.append((name, text[sig[-1].start():end + 1]))
    return out


@unittest.skipUnless(shutil.which("cc"), "no host C compiler")
class Profile1(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        funcs = extract(os.path.join(COMPAT, "simshim.c"), set(FUNCS))
        cls.found = [n for n, _ in funcs]
        src = PRELUDE + "\n".join(body for _, body in funcs) + MAIN.replace(
            "CODES", ", ".join(map(str, FAMILY_CODES))).replace("HOSTS", ", ".join(map(str, HOSTS)))
        with tempfile.TemporaryDirectory() as d:
            c, exe = os.path.join(d, "p1.c"), os.path.join(d, "p1")
            with open(c, "w") as f:
                f.write(src)
            subprocess.run(["cc", "-std=gnu11", "-w", "-I", COMPAT, "-o", exe, c], check=True)
            cls.out = subprocess.run([exe], check=True, capture_output=True, text=True).stdout.splitlines()

    def test_functions_found(self):
        self.assertEqual(sorted(self.found), sorted(FUNCS))

    def line(self, host):
        ln = next(x for x in self.out if x.startswith(f"host {host} "))
        m = re.fullmatch(r"host (\d+) profile (\d+) families([\d ]*) limits (\d+) (\d+) (\d+) (\d+) iab (\d+) "
                         r"queries(.*)", ln)
        self.assertTrue(m, ln)
        return {"profile": int(m.group(2)), "families": {int(x) for x in m.group(3).split()},
                "limits": tuple(int(m.group(k)) for k in range(4, 8)), "iab": int(m.group(8)),
                "queries": dict(q.split("=") for q in m.group(9).split())}

    def test_feature_profile(self):
        for host in HOSTS:
            self.assertEqual(self.line(host)["profile"], 0 if host == 0 else 1, f"host {host}")

    def test_families(self):
        for host in HOSTS:
            self.assertEqual(self.line(host)["families"], PROFILE1_FAMILIES, f"host {host}")

    def test_limits(self):
        for host in HOSTS:
            self.assertEqual(self.line(host)["limits"], (512, 512, 512, 16384), f"host {host}")

    def test_argument_buffer_tier(self):
        for host in HOSTS:
            self.assertEqual(self.line(host)["iab"], 0, f"host {host}")

    def test_every_feature_query_answers_no(self):
        sels = apicov.simshim_feature_queries()
        for host in HOSTS:
            q = self.line(host)["queries"]
            self.assertEqual(sorted(q), sorted(sels), f"host {host}")
            self.assertEqual({s for s, a in q.items() if a != "0"}, set(), f"host {host}")


INPUTS, WHY = apicov.find_inputs()


# the queries int-3.4's libsimshim answered itself (NO for profile 1): every other one MTLSimDevice inherited from Metal
INT34_ROWS = {"supportsTextureCubeArray", "supportsTextureSwizzle", "supportsTessellation", "supportsLossyCompression"}


@unittest.skipUnless(INPUTS, f"apicov: {WHY}")
class StaticCheck(unittest.TestCase):
    def test_answers_as_int34(self):
        # each query libsimshim answers now, for profile 1's families: NO, which is what int-3.4 answered there (its
        # own NO for its four, Metal's own code for the rest: read from Metal, None where apicov cannot read it)
        sim = apicov.simshim_model(INPUTS["clang"], INPUTS["sdk"])
        rt = apicov.Runtime(INPUTS, sim)
        for sel in apicov.simshim_feature_queries():
            int34 = False if sel in INT34_ROWS else rt.answer("_MTLDevice", sel, PROFILE1_FAMILIES)
            self.assertIs(rt.answer("MTLSimDevice", sel, PROFILE1_FAMILIES, profile=1), False, sel)
            self.assertIs(int34, False, f"{sel}: int-3.4 answered {int34} for profile 1")


if __name__ == "__main__":
    unittest.main()
