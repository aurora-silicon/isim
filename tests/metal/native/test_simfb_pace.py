"""Streams of frames through simfb's slot grid, and on to a display, on a host without an Apple SDK."""
from pathlib import Path
import shutil
import subprocess
from tempfile import TemporaryDirectory
import unittest


class SimfbPaceTests(unittest.TestCase):
    @unittest.skipUnless(shutil.which("cc"), "cc is unavailable")
    def test_streams(self):
        self.run_test("pace_test")

    @unittest.skipUnless(shutil.which("cc"), "cc is unavailable")
    def test_displays(self):
        self.run_test("glass_test")

    def run_test(self, name):
        source = Path(__file__).resolve().parents[3] / f"host/simfb/tests/{name}.c"
        with TemporaryDirectory() as tmp:
            binary = Path(tmp) / name
            subprocess.run(["cc", "-std=gnu11", "-O1", "-Wall", "-Wextra", "-Werror", source, "-o", binary, "-lm"], check=True)
            subprocess.run([binary], check=True, timeout=300, stdout=subprocess.DEVNULL)
