"""The linked-function client (host/simshim/compat/simshim_link.m) in a system process: none. Its setup, the
dlopen retry and the hooks-line query are compiled here as they are, against stubs for dyld and the hooks themselves,
and run as SpringBoard, backboardd, a runtime app, a daemon and a user-installed app. Apple's client processes keep
MTLSimDriver's and MetalSerializer's own methods (no add-image callback, nothing installed after a dlopen,
shim_link_on() false); a user app gets one callback and the retry. int-3.5 cand3 installed the client in every
process: metalhostd refused Core Animation's effect and glass pipelines ("linked function reference N names no function
of this device"), and Home drew its app icons without their foreground layers."""
import os
import re
import shutil
import subprocess
import tempfile
import unittest

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", ".."))
COMPAT = os.path.join(ROOT, "host", "simshim", "compat")
DATA = "/Volumes/SystemRoot/opt/isim/dev/data"
RT = "/Volumes/SystemRoot/opt/isim/iOS.simruntime/Contents/Resources/RuntimeRoot"
APP = DATA + "/Containers/Bundle/Application/35B19AF5-7E6B-44FD-B81B-E843D02CC2FB/Runner.app/Runner"
SYSTEM = [RT + "/System/Library/CoreServices/SpringBoard.app/SpringBoard", RT + "/usr/libexec/backboardd",
          RT + "/Applications/Preferences.app/Preferences", RT + "/usr/libexec/locationd"]

PRELUDE = r"""
#include <stdarg.h>
#include <stdbool.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include "simshim_userapp.h"
struct mach_header;
static int lk_on, lk_log;
static int registered, installs;
static void lk_say(const char* fmt, ...) { (void) fmt; }
// the hooks: what lk_added would install, counted
static void lk_added(const struct mach_header* mh, intptr_t slide) { (void) mh; (void) slide; installs++; }
static void _dyld_register_func_for_add_image(void (*f)(const struct mach_header*, intptr_t)) { (void) f; registered++; }
static int _NSGetExecutablePath(char* buf, uint32_t* n) { snprintf(buf, *n, "%s", getenv("STUB_EXE")); return 0; }
"""

MAIN = r"""
int main(void)
{
	shim_link_load();   // simshim.c's retry after Metal's dlopen of MTLSimDriver
	printf("registered %d installs %d on %d\n", registered, installs, (int) shim_link_on());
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
class LinkSystemProcess(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        src = os.path.join(COMPAT, "simshim_link.m")
        cls.funcs = [function(src, n) for n in ("shim_link_on", "shim_link_load", "shim_link_setup")]
        cls.exe = None
        if None in cls.funcs:
            return
        cls.dir = tempfile.TemporaryDirectory()
        c, cls.exe = os.path.join(cls.dir.name, "lk.c"), os.path.join(cls.dir.name, "lk")
        with open(c, "w") as f:
            f.write(PRELUDE + "\n".join(cls.funcs).replace("_Bool", "bool") + MAIN)
        subprocess.run(["cc", "-std=gnu11", "-w", "-I", COMPAT, "-o", cls.exe, c], check=True)

    @classmethod
    def tearDownClass(cls):
        if cls.exe:
            cls.dir.cleanup()

    def run_as(self, exe, link=None):
        env = {"STUB_EXE": exe, "SIMULATOR_SHARED_RESOURCES_DIRECTORY": DATA}
        if link is not None:
            env["X86SIM_LINK"] = link
        out = subprocess.run([self.exe], env=env, check=True, capture_output=True, text=True).stdout
        m = re.fullmatch(r"registered (\d+) installs (\d+) on (\d)\n", out)
        self.assertTrue(m, out)
        return tuple(int(x) for x in m.groups())

    def test_functions_found(self):
        self.assertNotIn(None, self.funcs)

    def test_system_processes_install_nothing(self):
        for exe in SYSTEM:
            self.assertEqual(self.run_as(exe), (0, 0, 0), exe)
            self.assertEqual(self.run_as(exe, "log"), (0, 0, 0), exe)

    def test_user_app_installs_the_client(self):
        self.assertEqual(self.run_as(APP), (1, 1, 1))

    def test_link_off(self):
        self.assertEqual(self.run_as(APP, "0"), (0, 0, 0))


if __name__ == "__main__":
    unittest.main()
