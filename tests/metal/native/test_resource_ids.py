"""Resource IDs in a system process (host/simshim/compat): a texture's gpuResourceID is MTLSimDriver's 0 in Apple's
client processes (SpringBoard, backboardd, the daemons and the runtime's own apps: profile 1, argument buffers tier 1),
on every path. shim_rid_install (simshim.c), which gives textures and sampler states their real IDs and with them tier 2,
and the Metal 4 layer's texture getter (simshim_mtl4.m hk_tex_rid), whose fallback answers a texture's uniqueIdentifier
where that hook is not in, both take shim_names_texture_ids(). int-3.5 cand3 named every process's texture IDs, and
Home drew its app icons without their foreground layers. The three functions are compiled here as they are, against
stubs (MTLSimDriver's getter answers 0, a texture's uniqueIdentifier is 0x5eed), and asked as a system process, a user
app and a user app with X86SIM_METAL_FAMILIES=0. mtlprobe checks the same on a device."""
import os
import re
import shutil
import subprocess
import tempfile
import unittest

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", ".."))
COMPAT = os.path.join(ROOT, "host", "simshim", "compat")

PRELUDE = r"""
#include <pthread.h>
#include <stdbool.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
typedef struct stub_obj* id;
typedef const char* SEL;
typedef struct { uint64_t _impl; } MTLResourceID;
static int shim_fam_mode;
static bool shim_fam_user;
static bool shim_fam_ready = 1;
static SEL shim_fam_sel_uid;
static int hooks, registered;
static SEL sel_registerName(const char* n) { return n; }
static void* objc_getClass(const char* n) { (void) n; return (void*) 1; }
// MTLSimTexture's and MTLSimSamplerState's -gpuResourceID now answer -uniqueIdentifier
static bool shim_fam_rid_hook(const char* cls) { (void) cls; hooks++; return true; }
// -[MTLSimTexture gpuResourceID] as MTLSimDriver answers it: "return 0"
static MTLResourceID driver_rid(id self, SEL cmd) { (void) self; (void) cmd; return (MTLResourceID){ 0 }; }
static MTLResourceID (*orig_tex_rid)(id, SEL) = driver_rid;
static uint64_t stub_uid(id self, SEL cmd) { (void) self; (void) cmd; return 0x5eed; }
#define objc_msgSend stub_uid
static int reg_tex;
static void reg_put(int* r, uint64_t a, uint64_t n, id o) { (void) r; (void) a; (void) n; (void) o; registered++; }
"""

MAIN = r"""
int main(int argc, char** argv)
{
	shim_fam_mode = atoi(argv[1]);
	shim_fam_user = atoi(argv[2]);
	bool rids = shim_rid_install();
	MTLResourceID r = hk_tex_rid((id) 0, "gpuResourceID");
	printf("names %d rids %d hooks %d texture %#llx registered %d\n", shim_names_texture_ids(), rids, hooks,
		(unsigned long long) r._impl, registered);
	return 0;
}
"""


def function(path, name):
    """a top-level function's source, from its declaration line to its closing brace"""
    with open(path) as f:
        text = f.read()
    m = re.search(r"^[^\n;]*\b%s\s*\([^;{]*\)\s*\{" % re.escape(name), text, re.M)
    if not m:
        return None
    depth = 0
    for j in range(m.end() - 1, len(text)):
        depth += {"{": 1, "}": -1}.get(text[j], 0)
        if depth == 0:
            return text[m.start():j + 1]
    return None


@unittest.skipUnless(shutil.which("cc"), "no host C compiler")
class ResourceIDs(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.funcs = [function(os.path.join(COMPAT, "simshim.c"), "shim_names_texture_ids"),
                     function(os.path.join(COMPAT, "simshim.c"), "shim_rid_install"),
                     function(os.path.join(COMPAT, "simshim_mtl4.m"), "hk_tex_rid")]
        cls.exe = None
        if None in cls.funcs:
            return
        cls.dir = tempfile.TemporaryDirectory()
        c, cls.exe = os.path.join(cls.dir.name, "rid.c"), os.path.join(cls.dir.name, "rid")
        with open(c, "w") as f:
            f.write(PRELUDE + "\n".join(cls.funcs) + MAIN)
        subprocess.run(["cc", "-std=gnu11", "-w", "-o", cls.exe, c], check=True)

    @classmethod
    def tearDownClass(cls):
        if cls.exe:
            cls.dir.cleanup()

    def ask(self, mode, user):
        out = subprocess.run([self.exe, str(mode), str(user)], check=True, capture_output=True, text=True).stdout
        m = re.fullmatch(r"names (\d) rids (\d) hooks (\d+) texture (\S+) registered (\d+)\n", out)
        self.assertTrue(m, out)
        return {"names": int(m.group(1)), "rids": int(m.group(2)), "hooks": int(m.group(3)),
                "texture": int(m.group(4), 16), "registered": int(m.group(5))}

    def test_functions_found(self):
        self.assertNotIn(None, self.funcs)

    def test_system_process(self):
        # profile 1, tier 1: no real IDs, and the Metal 4 getter reads MTLSimDriver's 0, which it does not register
        self.assertEqual(self.ask(1, 0), {"names": 0, "rids": 0, "hooks": 0, "texture": 0, "registered": 0})

    def test_user_app(self):
        # real IDs for textures and sampler states (tier 2), and the getter's fallback answers the uniqueIdentifier
        self.assertEqual(self.ask(1, 1), {"names": 1, "rids": 1, "hooks": 2, "texture": 0x5eed, "registered": 1})

    def test_user_app_without_families(self):
        # X86SIM_METAL_FAMILIES=0: Apple's client everywhere, so a user app too keeps MTLSim's IDs
        self.assertEqual(self.ask(0, 1), {"names": 0, "rids": 0, "hooks": 0, "texture": 0, "registered": 0})


if __name__ == "__main__":
    unittest.main()
