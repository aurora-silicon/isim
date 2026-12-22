"""libsimshim's per-process GPU families (host/simshim/compat/simshim_userapp.h): the host's feature profile only in a
user-installed app, an executable under the device data directory's Containers/Bundle/Application/; backboardd,
SpringBoard, the runtime's own apps under /Applications and every daemon answer 1 (mtlvk's hello_profile). A translating
build's host profile is 1, which a user app answers as 10001 (Mac2 and Apple1-7) and every other process as 1."""
import os
import shutil
import subprocess
import tempfile
import unittest

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", ".."))
HDR = os.path.join(ROOT, "host", "simshim", "compat", "simshim_userapp.h")
DATA = "/Volumes/SystemRoot/opt/isim/dev/data"
RT = "/Volumes/SystemRoot/opt/isim/iOS.simruntime/Contents/Resources/RuntimeRoot"
APP = DATA + "/Containers/Bundle/Application/35B19AF5-7E6B-44FD-B81B-E843D02CC2FB"

CASES = [
    # (executable, data directory, user app?)
    (APP + "/Runner.app/Runner", DATA, True),
    (APP + "/godot.app/godot", DATA, True),
    (APP + "/Runner.app/PlugIns/Widget.appex/Widget", DATA, True),
    (APP + "/Runner.app/Runner", DATA + "/", True),
    (RT + "/usr/libexec/backboardd", DATA, False),
    (RT + "/System/Library/CoreServices/SpringBoard.app/SpringBoard", DATA, False),
    (RT + "/Applications/MobileSafari.app/MobileSafari", DATA, False),
    (RT + "/Applications/Preferences.app/Preferences", DATA, False),
    (RT + "/Applications/Maps.app/Maps", DATA, False),
    (RT + "/usr/libexec/locationd", DATA, False),
    (RT + "/System/Library/Frameworks/WebKit.framework/XPCServices/com.apple.WebKit.WebContent.xpc/com.apple.WebKit.WebContent", DATA, False),
    # a prefix, not a substring: the same path segments elsewhere, a sibling directory, the app's data container
    ("/elsewhere/x/Containers/Bundle/Application/A/a.app/a", DATA, False),
    (DATA + "2/Containers/Bundle/Application/A/a.app/a", DATA, False),
    (DATA + "/Containers/Data/Application/A/a", DATA, False),
    (DATA + "/Containers/Bundle/Application/", DATA, False),
    (DATA + "/Containers/Bundle/Application//a", DATA, False),
    # no device directory: nothing is a user app
    (APP + "/Runner.app/Runner", None, False),
    (APP + "/Runner.app/Runner", "", False),
    (APP + "/Runner.app/Runner", "/", False),
    (APP + "/Runner.app/Runner", "opt/isim/dev/data", False),
]

DRIVER = r"""
#include <stdio.h>
#include <stdlib.h>
#include "simshim_userapp.h"
int main(int argc, char** argv)
{
	if (argc > 1 && argv[1][0] == 'p') {   // p host user ...: the profile each process answers
		for (int i = 2; i + 1 < argc; i += 2)
			printf("%llu\n", (unsigned long long) shim_process_profile(strtoull(argv[i], NULL, 0), atoi(argv[i + 1])));
		return 0;
	}
	for (int i = 1; i + 1 < argc; i += 2)
		printf("%d\n", shim_user_app(argv[i], argv[i + 1][0] == '-' ? NULL : argv[i + 1] + 1));
	return 0;
}
"""

# (host profile from HELLO, user app?) -> the profile the process answers
PROFILES = [
    # a translating build (HELLO 1): user apps answer 10001, system processes 1 (their _hostFeatureProfile stays 1)
    ((1, True), 10001),
    ((1, False), 1),
    # a native build: the GPU's profile in user apps (g15s, g16g, g17p: 10; g17s: 12), 1 everywhere else
    ((10, True), 10),
    ((12, True), 12),
    ((10, False), 1),
    ((12, False), 1),
    # metalhostd told a profile directly (X86SIM_METAL_PROFILE), and an older host with none
    ((10001, True), 10001),
    ((10001, False), 1),
    ((0, True), 0),
    ((0, False), 0),
]


@unittest.skipUnless(shutil.which("cc"), "no host C compiler")
class FamiliesUserApp(unittest.TestCase):
    def test_user_app_prefix(self):
        with tempfile.TemporaryDirectory() as d:
            src = os.path.join(d, "t.c")
            exe = os.path.join(d, "t")
            with open(src, "w") as f:
                f.write(DRIVER)
            subprocess.run(["cc", "-std=c11", "-Wall", "-Werror", "-I", os.path.dirname(HDR), "-o", exe, src], check=True)
            args = []
            for path, data, _ in CASES:
                args += [path, "-" if data is None else "+" + data]
            out = subprocess.run([exe] + args, check=True, capture_output=True, text=True).stdout.split()
        self.assertEqual(len(out), len(CASES))
        for (path, data, want), got in zip(CASES, out):
            self.assertEqual(got == "1", want, f"{path} with data {data!r}")

    def test_process_profile(self):
        with tempfile.TemporaryDirectory() as d:
            src = os.path.join(d, "t.c")
            exe = os.path.join(d, "t")
            with open(src, "w") as f:
                f.write(DRIVER)
            subprocess.run(["cc", "-std=c11", "-Wall", "-Werror", "-I", os.path.dirname(HDR), "-o", exe, src], check=True)
            args = ["p"]
            for (host, user), _ in PROFILES:
                args += [str(host), str(int(user))]
            out = subprocess.run([exe] + args, check=True, capture_output=True, text=True).stdout.split()
        self.assertEqual([int(x) for x in out], [want for _, want in PROFILES])


if __name__ == "__main__":
    unittest.main()
