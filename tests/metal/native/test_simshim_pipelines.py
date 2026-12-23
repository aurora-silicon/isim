"""Pipelines with a completion handler, made side by side (host/simshim/compat/simshim_pipelines.m). Two programs are built
and run here, so discover runs them. simshim_lane_test.c checks the order: steps run beside each other, and their answers
come one at a time, in the order the steps came. simshim_pipelines_test.m, here, runs simshim_pipelines.m itself against a stand-in
for Metal: every handler comes as without it. That Metal is as the stand-in has it shows on a phone: touchlat -stress
handlers (tests/metal/native/touchlat)."""
import pathlib
import re
import shutil
import subprocess
import tempfile
import unittest

ROOT = pathlib.Path(__file__).resolve().parents[3]
SHIM = ROOT / "host/simshim/compat"


class SimshimPipelines(unittest.TestCase):
    @unittest.skipUnless(shutil.which("cc"), "no host C compiler")
    def test_order(self):
        with tempfile.TemporaryDirectory() as d:
            exe = f"{d}/simshim_lane_test"
            subprocess.run(["cc", "-std=gnu11", "-O1", "-Wall", "-Wextra", "-Werror", "-pthread", "-o", exe,
                            SHIM / "simshim_lane_test.c"], check=True)
            r = subprocess.run([exe], capture_output=True, text=True, timeout=120)
        self.assertEqual(r.returncode, 0, r.stdout + r.stderr)
        self.assertEqual(r.stdout.strip().splitlines()[-1], "simshim_lane_test: PASS", r.stdout)

    @unittest.skipUnless(shutil.which("clang"), "no clang (Objective-C with ARC)")
    def test_handlers_come_as_metals_do(self):
        with tempfile.TemporaryDirectory() as d:
            for header in "Foundation/Foundation.h", "mach-o/dyld.h", "objc/runtime.h":  # what they declare is in the test
                pathlib.Path(d, header).parent.mkdir()
                pathlib.Path(d, header).touch()
            exe = f"{d}/simshim_pipelines_test"
            subprocess.run(["clang", "-fobjc-arc", "-fblocks", "-fobjc-runtime=macosx-10.15", "-std=gnu11", "-O1", "-g",
                            "-Wall", "-Wextra", "-Werror", "-Wno-cast-function-type", "-Wno-unknown-warning-option",
                            "-Wno-cast-of-sel-type", "-fsanitize=address,undefined", "-pthread", "-I", d, "-I", SHIM,
                            "-o", exe, pathlib.Path(__file__).with_name("simshim_pipelines_test.m")], check=True)
            r = subprocess.run([exe], capture_output=True, text=True, timeout=120)
        self.assertEqual(r.returncode, 0, r.stdout + r.stderr)
        self.assertEqual(r.stdout.strip().splitlines()[-1], "simshim_pipelines_test: PASS", r.stdout)

    def test_every_handler_waits_for_its_place(self):
        """A handler that Metal gets as the app gave it would run beside others."""
        text = (SHIM / "simshim_pipelines.m").read_text()
        calls = re.findall(r"\(\((?:render|compute)_fn\) \w+_orig\)\((.*)\);", text)
        self.assertEqual(len(calls), 3)
        for c in calls:
            self.assertTrue(c.endswith(", task, answers_in_order(h)"), c)

    def test_built_with_arc(self):
        """Its ownership is ARC's: built without, a handler would be freed before it is called."""
        self.assertIn("cc -fobjc-arc -c -o pipelines.o simshim_pipelines.m",
                      (ROOT / "build/mac-build-arm64-shims.sh").read_text())


if __name__ == "__main__":
    unittest.main()
