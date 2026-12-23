"""simfb.c itself on a host without an Apple SDK: frames whose GPU work finishes late or never, and what its viewers get."""
import os
from pathlib import Path
import shutil
import subprocess
from tempfile import TemporaryDirectory
import unittest

HEADERS = ("CoreFoundation/CoreFoundation.h", "CoreGraphics/CoreGraphics.h", "IOSurface/IOSurfaceRef.h", "dispatch/dispatch.h",
           "mach/mach_time.h", "objc/runtime.h", "objc/message.h", "Block.h")
# command buffers that are lost, a GPU that is slow, a GPU that hangs, a last frame without work of its own, a display that
# takes frames at a deadline, and random streams of frames, some 10 ms each: 60, or as many as SIMFB_TEST_STREAMS says
PARTS = (("lost",), ("slow",), ("hang",), ("alone",), ("screens",), ("any", "0", os.environ.get("SIMFB_TEST_STREAMS", "60")))


@unittest.skipUnless(shutil.which("clang"), "clang is unavailable (simfb.c uses blocks)")
class SimfbPresentTests(unittest.TestCase):
    def test_late_and_lost_gpu_work(self):
        host = Path(__file__).resolve().parents[3] / "host"
        with TemporaryDirectory() as tmp:
            tmp = Path(tmp)
            for header in HEADERS:   # tests/host.h stands in for all of them
                (tmp / "include" / header).parent.mkdir(parents=True, exist_ok=True)
                (tmp / "include" / header).touch()
            subprocess.run(["clang", "-std=gnu11", "-O1", "-fblocks", "-Wall", "-Wno-multichar", "-Wno-unused", "-Werror",
                            "-I", tmp / "include", "-I", host / "iosurfaced", "-include", host / "simfb/tests/host.h",
                            host / "simfb/tests/present_test.c", "-o", tmp / "present_test", "-pthread", "-lm"], check=True)
            env = {k: v for k, v in os.environ.items() if not k.startswith(("SIMFB_", "SIMULATOR_"))}
            for part in PARTS:   # on a clock of their own: every run is the same, and takes no time
                env.update(SIMFB_RING=str(tmp / (part[0] + ".ring")), SIMFB_DMABUF_SOCK=str(tmp / part[0]), SIMFB_OUT="none")
                run = subprocess.run([tmp / "present_test", *part], env=env, timeout=600, stdout=subprocess.PIPE,
                                     stderr=subprocess.DEVNULL, text=True)
                with self.subTest(part[0]):
                    self.assertEqual(run.returncode, 0, run.stdout)


if __name__ == "__main__":
    unittest.main()
