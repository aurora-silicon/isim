"""metalhostd's linked-function rule (host/metalhostd/vkmtl_link.h): vkmtl_link_test.c, built with the host's C
compiler and run here, so discover runs it. It covers libsimshim's references (reference 0 and "x" included) and what
a stage does with linked functions metalhostd could not make: refused where a function table could call them, else made
without them, a direct call to one then refused by name in the compile."""
import os
import shutil
import subprocess
import tempfile
import unittest

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", ".."))
SRC = os.path.join(ROOT, "host", "metalhostd", "vkmtl_link_test.c")


@unittest.skipUnless(shutil.which("cc"), "no host C compiler")
class VkmtlLink(unittest.TestCase):
    def test_vkmtl_link(self):
        with tempfile.TemporaryDirectory() as d:
            exe = os.path.join(d, "vkmtl_link_test")
            subprocess.run(["cc", "-std=c11", "-O1", "-Wall", "-Werror", "-o", exe, SRC], check=True)
            r = subprocess.run([exe], capture_output=True, text=True)
        self.assertEqual(r.returncode, 0, r.stdout + r.stderr)
        self.assertEqual(r.stdout.strip().splitlines()[-1], "vkmtl_link_test: PASS", r.stdout)


if __name__ == "__main__":
    unittest.main()
