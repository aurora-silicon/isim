"""isim on an x86sim device: stop, suspend and resume go to its x86sim command and end as that does; prewarm refuses."""
import os
import subprocess
import tempfile
import unittest
from pathlib import Path

ISIM = Path(__file__).resolve().with_name("isim")


class X86simDevice(unittest.TestCase):
    def isim(self, *command, status=0, says=""):
        """what the x86sim command got from isim, and isim's exit status"""
        with tempfile.TemporaryDirectory(prefix="isim-x86sim-") as t:
            device = Path(t) / "data/var/device-a64-phone"
            device.mkdir(parents=True)
            (device / "name").write_text("phone\n")
            (device / "sim.env").write_text("")
            x86sim = Path(t) / "data/x86sim.AppImage"
            x86sim.write_text(f'#!/bin/sh\necho "$X86SIM_DATA: $*"\nexit {status}\n')
            x86sim.chmod(0o755)
            # apart from the services of the user who runs the test
            apart = {"ISIM_WORK": f"{t}/work", "XDG_CONFIG_HOME": f"{t}/config", "XDG_RUNTIME_DIR": f"{t}/run", "DBUS_SESSION_BUS_ADDRESS": "disabled:"}
            env = {k: v for k, v in os.environ.items() if not k.startswith(("ISIM_", "X86SIM_"))}
            r = subprocess.run([ISIM, "-d", device, *command], env=env | apart, capture_output=True, text=True, timeout=30)
            self.assertEqual(r.stderr, says)
            return r.stdout.replace(t, "T"), r.returncode

    def test_commands(self):
        for command, asked in ((("stop",), "stop"), (("stop", "--kill"), "stop"), (("suspend",), "pause"), (("resume",), "resume")):
            with self.subTest(command=command):
                self.assertEqual(self.isim(*command), (f"T/data: {asked} phone\n", 0))

    def test_a_failure(self):
        for command, asked in (("stop", "stop"), ("suspend", "pause"), ("resume", "resume")):
            with self.subTest(command=command):
                self.assertEqual(self.isim(command, status=3), (f"T/data: {asked} phone\n", 3))

    def test_prewarm_does_not_touch_the_phone(self):
        for option in ((), ("--at-login",)):
            with self.subTest(option=option):
                self.assertEqual(self.isim("prewarm", *option, says="isim: prewarm: not for an x86sim device (isim prewarm --no-login removes its login unit)\n"), ("", 1))


if __name__ == "__main__":
    unittest.main()
