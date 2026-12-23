"""build.sh shutdown: the links Darling left in /tmp for the stopped phone's sockets go, all others stay. Runs the real
script against a stand-in Darling, in namespaces where /tmp is a folder of the test and no other process is seen."""
import os
import shutil
import subprocess
import tempfile
import unittest
from pathlib import Path

HERE = Path(__file__).resolve().parent
APART = ["unshare", "-rmpf", "--mount-proc"]


@unittest.skipUnless(subprocess.run([*APART, "true"], capture_output=True).returncode == 0, "no namespaces here")
class Shutdown(unittest.TestCase):
    def setUp(self):
        self.tmp = Path(tempfile.mkdtemp(prefix="isim-shutdown-"))
        self.addCleanup(shutil.rmtree, self.tmp)
        scripts = self.tmp / "isim/tools/native"
        scripts.mkdir(parents=True)
        for f in HERE.glob("*.sh"):
            shutil.copy(f, scripts)
        darling = self.tmp / "work/bin/darling"
        darling.parent.mkdir(parents=True)
        darling.write_text('#!/bin/sh\necho "darling $*" >> /tmp/calls\n[ -e /tmp/stays ] || { sleep 0.5; kill "$(cat /tmp/server)"; } > /dev/null 2>&1 &\nexit 1\n')
        darling.chmod(0o755)
        self.phone = self.tmp / "work/dprefix"
        for d in (self.phone / "private/var/tmp/com.apple.launchd.a", self.tmp / "work/dprefix2/var/run", self.tmp / ".x86sim-afu"):
            d.mkdir(parents=True)
        (self.tmp / "named").symlink_to("work/dprefix")
        self.links = self.tmp / ".x86sim-afu"
        for name, to in {"1": "/tmp/work/dprefix/private/var/tmp/com.apple.launchd.a", "2 gone": "/tmp/work/dprefix/var/run",
                         "3 other": "/tmp/work/dprefix2/var/run", "4 gone": "/home/nobody/dprefix/var/run", "5": "/tmp/named/var/run"}.items():
            (self.links / name).symlink_to(to)
        (self.links / "6").write_text("no link")

    def stop(self, server=None, before="", **env):
        """the names left in the folder after a shutdown; SERVER: a prefix whose stand-in darlingserver runs meanwhile;
        BEFORE: a command to start in front of it"""
        run = f"{before}\nISIM_ANY_ARCH=1 ISIM_WORK=/tmp/work bash /tmp/isim/tools/native/build.sh shutdown"
        if server:
            (self.tmp / f"work/{server}/__main__.py").write_text("import time; time.sleep(30)")
            run = (f"(exec -a darlingserver python3 /tmp/work/{server}) > /dev/null 2>&1 & s=$!; echo $s > /tmp/server\n"
                   f"for i in {{1..100}}; do ! grep -qa '^darlingserver' /proc/$s/cmdline || break; sleep 0.05; done\n{run}; r=$?; kill $s 2> /dev/null; exit $r")
        # without the last two, systemctl --user would reach the slice of a real phone of this name
        ours = ("ISIM_", "DPREFIX", "XDG_RUNTIME_DIR", "DBUS_")
        r = subprocess.run([*APART, "bash", "-c", f'mount --bind "$1" /tmp && cd /tmp || exit 1\n{run}', "test", str(self.tmp)],
                           env={k: v for k, v in os.environ.items() if not k.startswith(ours)} | env,
                           capture_output=True, text=True, timeout=60)
        self.assertEqual(r.returncode, 0, r.stdout + r.stderr)
        self.err = r.stderr
        self.assertEqual((self.tmp / "calls").read_text(), "darling shutdown\n")
        return sorted(p.name for p in self.links.iterdir()) if self.links.exists() else []

    def test_its_own_links_go(self):
        self.assertEqual(self.stop(), ["3 other", "4 gone", "5", "6"])

    def test_a_prefix_named_by_a_link(self):
        self.assertEqual(self.stop(DPREFIX="/tmp/named/"), ["3 other", "4 gone", "6"])

    def test_a_server_that_ends_with_the_stop(self):
        self.assertEqual(self.stop("dprefix"), ["3 other", "4 gone", "5", "6"])

    def test_a_server_that_stays_keeps_its_links(self):
        (self.tmp / "stays").touch()
        self.assertEqual(self.stop("dprefix"), ["1", "2 gone", "3 other", "4 gone", "5", "6"])

    def test_a_phone_booted_again_keeps_its_file(self):
        """its server is there while the stop still waits, and it has written run/device"""
        (self.tmp / "stays").touch()
        (self.tmp / "work/run").mkdir()
        self.stop("dprefix", before="(sleep 3; echo new > /tmp/work/run/device) &")
        self.assertEqual((self.tmp / "work/run/device").read_text(), "new\n")

    def test_another_phone_runs(self):
        (self.tmp / "stays").touch()
        self.assertEqual(self.stop("dprefix2"), ["3 other", "4 gone", "5", "6"])

    def test_no_folder(self):
        shutil.rmtree(self.links)
        self.assertEqual(self.stop(), [])

    def test_a_link_in_place_of_the_folder_stays(self):
        shutil.rmtree(self.links)
        self.links.symlink_to("/tmp/work/dprefix/private/var/tmp")
        own = self.phone / "private/var/tmp/own"
        own.symlink_to("/tmp/work/dprefix/private/var/tmp/com.apple.launchd.a")
        self.stop()
        self.assertTrue(self.links.is_symlink())
        self.assertTrue(own.is_symlink(), "a link among the phone's own files")

    def stand_in(self, name, text):
        """a program or a Python start file that the stop finds first"""
        f = self.tmp / "first" / name
        f.parent.mkdir(exist_ok=True)
        f.write_text(text)
        f.chmod(0o755)
        return {"PATH": f"/tmp/first:{os.environ['PATH']}", "PYTHONPATH": "/tmp/first"}

    def test_only_the_folder_it_opened_loses_links(self):
        """whatever has the folder's name afterwards"""
        (self.tmp / "mine").mkdir()
        for name in ("1", "2 gone", "5"):
            (self.tmp / "mine" / name).write_text("keep")
        self.stand_in("swap", "#!/bin/sh\n[ -e /tmp/moved ] || { mv /tmp/.x86sim-afu /tmp/moved && ln -s mine /tmp/.x86sim-afu; }\n")
        self.stand_in("rm", f'#!/bin/sh\ncase "$*" in */.x86sim-afu/*) /tmp/first/swap ;; esac\nexec {shutil.which("rm")} "$@"\n')
        self.assertEqual(self.stop(**self.stand_in("sitecustomize.py", "import subprocess, sys\nsys.addaudithook(lambda event, args: "
                                                   "event == 'os.remove' and subprocess.run(['/tmp/first/swap']))\n")), ["1", "2 gone", "5"])
        self.assertEqual(sorted(p.name for p in (self.tmp / "moved").iterdir()), ["3 other", "4 gone", "5", "6"])

    def test_another_users_links_stay(self):
        """the test has one user, so the stop takes itself for another"""
        self.assertEqual(self.stop(**self.stand_in("sitecustomize.py", "import os\nos.geteuid = lambda: 12345\n")),
                         ["1", "2 gone", "3 other", "4 gone", "5", "6"])

    def test_a_failure_loads_nothing_from_the_users_folder(self):
        """the stop's Python program takes no module from there, not even when it fails"""
        (self.tmp / "traceback.py").write_text("open('/tmp/loaded', 'w')\n")
        self.stop(**self.stand_in("sitecustomize.py", "import os\ndef fail(folder):\n    raise RuntimeError\nos.listdir = fail\n"))
        self.assertIn("python3 failed", self.err)
        self.assertFalse((self.tmp / "loaded").exists())

    def test_no_python(self):
        """the links stay, and the stop says so"""
        self.assertEqual(self.stop(**self.stand_in("python3", "#!/bin/sh\nexit 127\n")), ["1", "2 gone", "3 other", "4 gone", "5", "6"])
        self.assertIn("python3 failed: the links of this phone in /tmp/.x86sim-afu stay", self.err)

    def test_no_prefix(self):
        shutil.rmtree(self.phone)
        self.assertEqual(self.stop(), ["1", "2 gone", "3 other", "4 gone", "5", "6"])


if __name__ == "__main__":
    unittest.main()
