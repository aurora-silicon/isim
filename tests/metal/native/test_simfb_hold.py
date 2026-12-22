"""Exercise the SimFramebuffer release gate on a host without an Apple SDK."""
from pathlib import Path
import shutil
import subprocess
from tempfile import TemporaryDirectory
import unittest


class SimfbHoldTests(unittest.TestCase):
    @unittest.skipUnless(shutil.which("cc"), "cc is unavailable")
    def test_release_gate(self):
        source = Path(__file__).resolve().parents[3] / "host/simfb/tests/hold_test.c"
        with TemporaryDirectory() as tmp:
            binary = Path(tmp) / "hold_test"
            subprocess.run(["cc", "-std=gnu11", "-Wall", "-Wextra", "-Werror",
                            "-pthread", source, "-o", binary], check=True)
            subprocess.run([binary], check=True, timeout=10)
