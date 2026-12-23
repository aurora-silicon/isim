"""isim prewarm at login: it runs with the native settings a shell's start has, or fails. The real isim and build.sh's own
start against a stand-in systemctl, phone and compiler server; no unit is installed. python3 -B -m unittest test_login"""
import os, re, shutil, socket, subprocess, tempfile, threading, time, unittest
from pathlib import Path

HERE = Path(__file__).resolve().parent
NATIVE = re.compile(r"(ISIM_AGX_\w+|ISIM_MTLVK_BIN|VK_\w+|MESA_SHADER_CACHE_DISABLE)=")
# what isim calls of build.sh, which first reads the settings as the real one does
BUILD = """#!/bin/bash
set -euo pipefail
{head}
echo "$*" >> "$HOME/built"
case "$*" in *boot*) env > "$HOME/env.boot" ;; esac
"""


class Login(unittest.TestCase):
    def setUp(self):
        self.root = Path(tempfile.mkdtemp())
        self.addCleanup(shutil.rmtree, self.root)
        self.home, self.work = self.root / "home", self.root / "work"
        self.tools, self.bin, self.dev = self.root / "isim/tools/native", self.root / "bin", self.work / "devices/iphone"
        for d in self.home, self.tools, self.bin, self.dev / "data/var/isim", self.work / "agx":
            d.mkdir(parents=True)
        isim = (HERE / "isim").read_text().replace("native_answers 120", "native_answers 2")
        self.write(self.tools / "isim", isim)
        shutil.copy(HERE / "native-env.sh", self.tools)
        shutil.copy(HERE / "cores.sh", self.tools)
        real = (HERE / "build.sh").read_text()
        head = real[real.index("X=$(cd"):real.index("\nt0=$(date")] + "\n" + re.search(r'^die\(\).*\n\. .*\nnative_env$', real, re.M)[0]
        self.write(self.tools / "build.sh", BUILD.replace("{head}", head))
        self.write(self.bin / "systemctl", '#!/bin/sh\necho "$*" >> "$HOME/systemctl"\ncase "$*" in *is-enabled*) [ -e "$HOME/oncc" ] ;; esac\n')
        (self.tools / "prepare.py").write_text(
            "import os, sys\nopen(os.environ['HOME'] + '/prepared', 'a').write(sys.argv[2] + '\\n')\n"
            "sys.exit(int(open(os.environ['HOME'] + '/rc').read()) if os.path.exists(os.environ['HOME'] + '/rc') else 0)\n")
        (self.tools / "openurl.py").write_text("")
        (self.dev / "boot.sh").touch()
        self.sock = self.work / "agx/oncc.sock"
        self.settings = {"ISIM_AGX_ICD": str(self.work / "agx/a $driver's.so"), "ISIM_AGX_SOCKET": str(self.sock),
                         "ISIM_AGX_COMPILER": str(self.work / "agx/client.py"), "ISIM_MTLVK_BIN": str(self.work / "agx/mtlvk"),
                         "VK_DRIVER_FILES": str(self.work / "agx/overlay.json"), "VK_LOADER_LAYERS_DISABLE": "~all~"}
        for key in "ISIM_AGX_ICD", "ISIM_AGX_COMPILER", "ISIM_MTLVK_BIN":
            Path(self.settings[key]).touch()

    @staticmethod
    def write(path, text):
        path.write_text(text)
        path.chmod(0o755)

    def file(self, settings=None):
        lines = [f"{k}={v}" for k, v in (settings or self.settings).items()]
        (self.work / "native.env").write_text("# the native compiler\n\n" + "\n".join(lines))  # no newline at the end

    def server(self, after=0.0, cache="/the/cache"):
        """A compiler server that starts AFTER seconds, as at login."""
        listener = socket.socket(socket.AF_UNIX)
        self.addCleanup(listener.close)

        def start():
            time.sleep(after)
            listener.bind(str(self.sock))
            listener.listen()
            if cache:
                os.symlink(cache, str(self.sock) + ".cache")
        thread = threading.Thread(target=start)
        thread.start()
        self.addCleanup(thread.join)

    def run_it(self, command, **env):
        """COMMAND with nothing of this process's environment, as systemd's user manager starts it."""
        out = subprocess.run(command, text=True, capture_output=True, timeout=30, stdin=subprocess.DEVNULL, env={
            "HOME": str(self.home), "PATH": f"{self.bin}:{os.environ['PATH']}", "XDG_CONFIG_HOME": str(self.root / "config"),
            "XDG_RUNTIME_DIR": str(self.root), "ISIM_PREWARM_SETTLE": "0", "ISIM_ANY_ARCH": "1", **env})
        return out.returncode, out.stdout + out.stderr

    def isim(self, *args, **env):
        return self.run_it([str(self.tools / "isim"), *args], ISIM_WORK=str(self.work), **env)

    @property
    def unit(self):
        return self.root / "config/systemd/user/isim-prewarm-iphone.service"

    def login(self):
        """What the unit runs, with what the unit gives it."""
        text = self.unit.read_text()
        env = dict(line.split("=", 2)[1:] for line in text.splitlines() if line.startswith("Environment="))
        return self.run_it(re.search("^ExecStart=(.*)$", text, re.M)[1].split(), **env)

    def native(self):
        """The native settings that the last boot had."""
        return sorted(line for line in (self.home / "env.boot").read_text().splitlines() if NATIVE.match(line))

    def said(self, name):
        path = self.home / name
        return path.read_text().splitlines() if path.exists() else []

    def test_login_has_the_settings_of_a_start_by_hand(self):
        self.file()
        (self.home / "oncc").touch()
        code, out = self.isim("prewarm", "--at-login")
        self.assertEqual((code, "needs the compiler server" in out), (0, False), out)
        self.assertIn("--user enable isim-prewarm-iphone.service", self.said("systemctl"))
        self.assertIn("After=isim-oncc.service\n", self.unit.read_text())
        want = sorted(f"{k}={v}" for k, v in self.settings.items())
        self.assertEqual(self.isim("boot")[0], 0)
        self.assertEqual(self.native(), want)
        (self.home / "env.boot").unlink()
        self.server(after=1)  # the server comes up after the login prewarm
        code, out = self.login()
        self.assertEqual(code, 0, out)
        self.assertIn(f"waiting for the compiler server on {self.sock}", out)
        self.assertEqual(self.native(), want)
        self.assertEqual(self.said("prepared"), ["/the/cache"])
        # build.sh by itself, as docs/NATIVE.md starts it
        (self.home / "env.boot").unlink()
        self.run_it([str(self.tools / "build.sh"), "boot"], ISIM_WORK=str(self.work))
        self.assertEqual(self.native(), want)

    def test_an_update_changes_both(self):
        self.file()
        self.assertEqual(self.isim("prewarm", "--at-login")[0], 0)
        new = self.work / "agx/mtlvk.new"
        new.touch()
        self.file({**self.settings, "ISIM_MTLVK_BIN": str(new)})
        self.server()
        self.assertEqual(self.login()[0], 0)
        self.assertIn(f"ISIM_MTLVK_BIN={new}", self.native())

    def test_login_without_what_it_needs_fails_before_it_boots(self):
        self.file()
        self.assertEqual(self.isim("prewarm", "--at-login")[0], 0)
        code, out = self.login()
        self.assertEqual(code, 1)
        self.assertIn(f"no compiler server on {self.sock}", out)
        self.server()
        Path(self.settings["ISIM_AGX_ICD"]).unlink()
        code, out = self.login()
        self.assertEqual(code, 1)
        self.assertIn(f"ISIM_AGX_ICD: there is no {self.settings['ISIM_AGX_ICD']}", out)
        (self.work / "native.env").unlink()
        stamp = self.dev / "data/var/isim/icons.render"
        stamp.write_text("0123456789abcdef-native\n")
        code, out = self.login()
        self.assertEqual(code, 1)
        self.assertIn(f"put the settings in {self.work}/native.env", out)
        self.assertEqual(self.said("built"), [])
        # a phone that never had the native compiler, or was booted without it since, is only booted and parked
        stamp.write_text("0123456789abcdef-plain\n")
        self.assertEqual(self.login()[0], 0)
        self.assertEqual((self.said("built"), self.said("prepared"), self.native()), (["boot home"], [], []))

    def test_what_was_not_prepared_is_a_failure(self):
        self.file()
        self.server(cache=None)
        code, out = self.isim("prewarm")
        self.assertEqual(code, 1)
        self.assertIn("keeps no cache", out)
        os.symlink("/the/cache", str(self.sock) + ".cache")
        for status, want in (1, 1), (3, 0), (0, 0):  # 3: cut short, as the phone was asked for
            (self.home / "rc").write_text(str(status))
            code, out = self.isim("prewarm")
            self.assertEqual((code, "were not prepared" in out), (want, want == 1), out)

    def test_settings_that_only_a_shell_has_install_nothing(self):
        for lines in None, {**self.settings, "ISIM_MTLVK_BIN": "/old/mtlvk"}:
            if lines:
                self.file(lines)
            code, out = self.isim("prewarm", "--at-login", **self.settings)
            self.assertEqual(code, 1)
            self.assertIn(f"\nISIM_MTLVK_BIN={self.settings['ISIM_MTLVK_BIN']}\n", out)
            self.assertFalse(self.unit.exists())
        self.file()
        code, out = self.isim("prewarm", "--at-login", **self.settings)
        self.assertEqual((code, self.unit.exists()), (0, True))
        self.assertIn("no isim-oncc.service starts it at login", out)

    def test_a_callers_own_settings_are_not_mixed_with_the_file(self):
        self.file()
        self.assertEqual(self.isim("boot", ISIM_AGX_SOCKET="/other/oncc.sock")[0], 0)
        self.assertEqual(self.native(), ["ISIM_AGX_SOCKET=/other/oncc.sock"])
        with (self.work / "native.env").open("a") as f:
            f.write("\nPATH=/nowhere\n")
        code, out = self.isim("boot")
        self.assertEqual(code, 1)
        self.assertIn("native.env:9: not a native setting: PATH=/nowhere", out)


if __name__ == "__main__":
    unittest.main()
