"""The suite tools have no compile bridge: a native row uses the Mac's own oncc socket or is refused by name."""
import os
import re
import shutil
import subprocess
import tempfile
import unittest
from pathlib import Path

SUITE = Path(__file__).resolve().parent / "suite"


@unittest.skipUnless(shutil.which("bash") and shutil.which("sha256sum"), "bash, sha256sum")
class NoBridge(unittest.TestCase):
    def kit(self, tmp):
        k = Path(tmp)
        shutil.copy(SUITE / "run.sh", k / "run.sh")
        (k / "overlay-g16g.json").write_text("{}\n")
        subprocess.run("sha256sum overlay-g16g.json run.sh > SHA256SUMS", shell=True, cwd=k, check=True)
        return k

    def test_run_sh_refuses_native_without_the_macs_socket(self):
        with tempfile.TemporaryDirectory() as tmp:
            k = self.kit(tmp)
            sock = str(k / "no-such" / "compiler.sock")
            env = dict(os.environ, ISIM_AGX_SOCKET=sock)
            r = subprocess.run(["bash", str(k / "run.sh"), "g16g"], env=env, capture_output=True, text=True)
            self.assertEqual(r.returncode, 2, r.stdout + r.stderr)
            self.assertIn(f"no on-Mac compiler socket {sock}: native refused", r.stdout)

    def test_run_sh_defaults_to_the_macs_fixed_oncc_path(self):
        text = (SUITE / "run.sh").read_text()
        self.assertIn("oncc=${oncc:-/var/tmp/isim-oncc/$chip/compiler.sock}", text)
        self.assertNotIn("compiler.sock missing", text)

    def test_no_script_starts_or_forwards_a_bridge(self):
        for script in ("run.sh", "gdb-case.sh"):
            text = (SUITE / script).read_text()
            for banned in ("bridge.py\" serve", "bridge.py serve", "systemd-run", "$PWD/compiler.sock"):
                self.assertNotIn(banned, text, f"{script}: {banned}")
            # no ssh socket forward (a remote -R): Apple's compiler runs only on the Mac that runs the app
            self.assertIsNone(re.search(r"\bssh\b[^\n]*\s-R\s", text), f"{script}: ssh -R")


if __name__ == "__main__":
    unittest.main()
