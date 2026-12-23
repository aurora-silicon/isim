"""cores.sh: the minimum utilisation a phone's frames ask for. Core capacities are made up; the rest runs on this kernel
(skipped where it or util-linux has no uclamp)."""
import os
import shutil
import subprocess
import tempfile
import unittest
from pathlib import Path

HERE = Path(__file__).resolve().parent


def bash(script, *args, **env):
    return subprocess.run(["bash", "-euo", "pipefail", "-c", f'. "{HERE}/cores.sh"\n{script}', "test", *map(str, args)],
                          env={**os.environ, "LC_ALL": "C", **env}, capture_output=True, text=True, timeout=30)


def minimum(pid):
    out = subprocess.run(["uclampset", "-p", str(pid)], env={**os.environ, "LC_ALL": "C"}, capture_output=True, text=True).stdout
    return int(out.split("min:")[1].split()[0])


def uclamp():
    return shutil.which("uclampset") and subprocess.run(["uclampset", "-m", "300", "true"], capture_output=True).returncode == 0


class Cores(unittest.TestCase):
    def setUp(self):
        self.tmp = Path(tempfile.mkdtemp(prefix="isim-cores-"))
        self.addCleanup(shutil.rmtree, self.tmp)

    def least(self, *capacities):
        d = Path(tempfile.mkdtemp(dir=self.tmp))
        (d / "cpufreq").mkdir()
        for i, c in enumerate(capacities):
            (d / f"cpu{i}").mkdir()
            if c is not None:
                (d / f"cpu{i}/cpu_capacity").write_text(f"{c}\n")
        r = bash('cores_min "$1"', d)
        self.assertEqual((r.returncode, r.stderr), (0, ""))
        return r.stdout.strip()

    def test_just_above_the_smallest_core(self):
        self.assertEqual(self.least(1024, *[576] * 6, *[1024] * 5), "577", "an M3 Pro")
        self.assertEqual(self.least(320, 320, 700, 1024), "321", "three kinds: any but the smallest")
        self.assertEqual(self.least(None, 576, 1024), "577", "a core that says nothing")

    def test_nothing_to_ask(self):
        self.assertEqual(self.least(1024, 1024), "", "all equal")
        self.assertEqual(self.least(870, 1024), "", "nearly equal")
        self.assertEqual(self.least(None, None), "", "none readable")
        self.assertEqual(self.least(), "", "no cores")

    def test_a_refusal_is_one_line(self):
        (self.tmp / "uclampset").write_text("#!/bin/sh\necho 'uclampset: failed to set: Operation not supported' >&2\nexit 1\n")
        (self.tmp / "uclampset").chmod(0o755)
        for path in (f"{self.tmp}:{os.environ['PATH']}", str(self.tmp / "none")):  # the kernel's, and no uclampset at all
            r = bash("cores_min() { echo 300; }\ncores_ask\necho goes on", PATH=path) if "none" not in path else \
                bash(f"cores_min() {{ echo 300; }}\nPATH={path}\ncores_ask\necho goes on")
            self.assertEqual(r.returncode, 0, r.stderr)
            lines = r.stdout.splitlines()
            self.assertEqual((len(lines), lines[-1]), (2, "goes on"), r.stdout)
            self.assertIn("no minimum utilisation: frames may run on the small cores (", lines[0])

    def test_the_processes_of_a_frame(self):
        rt = "/opt/isim/RuntimeRoot"
        frame = [f"{rt}/System/Library/CoreServices/SpringBoard.app/SpringBoard", "/opt/isim/dev/Containers/Bundle/Application/1/My Game.app/Game",
                 f"{rt}/Applications/MobileSafari.app/PlugIns/W.appex/W", f"{rt}/usr/libexec/backboardd", "/sbin/launchd", "darlingserver",
                 f"{rt}/System/Library/Frameworks/WebKit.framework/XPCServices/com.apple.WebKit.GPU.xpc/com.apple.WebKit.GPU"]
        rest = [f"{rt}/usr/libexec/searchd", f"{rt}/x/MTLCompilerService.xpc/MTLCompilerService", "/usr/sbin/notifyd", "python3", ""]
        r = bash('for p; do cores_frame "$p" && echo yes || echo no; done', *frame, *rest)
        self.assertEqual(r.stdout.split(), ["yes"] * len(frame) + ["no"] * len(rest), r.stderr)

    @unittest.skipUnless(uclamp(), "no uclamp here")
    def test_what_the_shell_starts_inherits_it(self):
        r = bash('cores_min() { echo 300; }\ncores_ask\n(setsid -f sh -c "uclampset -p \\$\\$")\nsleep 0.5')
        self.assertIn("min: 300", r.stdout, r.stderr)

    @unittest.skipUnless(uclamp() and subprocess.run(["unshare", "-rm", "true"], capture_output=True).returncode == 0, "no uclamp or namespaces here")
    def test_the_rest_gives_it_back(self):
        """Two stand-in containers (a phone's and a compiler's), each in a mount namespace of its own as Darling's; python
        running the prefix is their darlingserver"""
        app, daemon = "/rt/SpringBoard.app/SpringBoard", "/rt/usr/libexec/searchd"
        prefixes = [self.tmp / "phone", self.tmp / "compiler"]
        for p in prefixes:
            p.mkdir()
            (p / "__main__.py").write_text("import time; time.sleep(20)")
        servers = [subprocess.Popen(["uclampset", "-m", "300", "unshare", "-rm", "bash", "-c",
                                     f'(exec -a {app} sleep 20) & (exec -a {daemon} sleep 20) & echo $(jobs -p); exec -a darlingserver python3 {p}'],
                                    stdout=subprocess.PIPE, text=True, start_new_session=True) for p in prefixes]
        other = subprocess.Popen(["uclampset", "-m", "300", "sleep", "20"])
        pids = []
        try:
            for server in servers:
                own = [int(p) for p in server.stdout.readline().split()]
                pids += own
                for _ in range(100):
                    if Path(f"/proc/{server.pid}/cmdline").read_bytes().startswith(b"darlingserver\0") and \
                            all(Path(f"/proc/{p}/cmdline").read_bytes().startswith(b"/rt/") for p in own):
                        break
                    subprocess.run(["sleep", "0.05"])
            r = bash('cores_min() { echo 300; }\ncores_rest "$1"', f"{prefixes[0]}/")
            self.assertEqual((r.returncode, r.stdout, r.stderr), (0, "", ""))
            self.assertEqual([minimum(p) for p in (servers[0].pid, *pids[:2])], [300, 300, 0], "server, app, daemon")
            self.assertEqual([minimum(p) for p in (servers[1].pid, *pids[2:])], [300] * 3, "the other container")
            self.assertEqual(minimum(other.pid), 300, "another program")
            self.assertEqual(bash('cores_min() { echo 300; }\ncores_rest "$1"', self.tmp / "gone").returncode, 0, "no phone")
        finally:
            for p in pids:
                os.kill(p, 9)
            for p in (*servers, other):
                p.kill()
                p.wait()
            for p in servers:
                p.stdout.close()


if __name__ == "__main__":
    unittest.main()
