#!/usr/bin/env python3
"""arch_lint.py's kill-by-pattern rule finds a pgrep -f whose result is signalled, and lets one that only looks stay.
  tests/ci/test_arch_lint.py        (tests/ci/fit.sh runs it; well under a second)"""
import os, shutil, subprocess, sys, tempfile, unittest

HERE = os.path.dirname(os.path.abspath(__file__))
P = 'pgrep -u "$(id -u)" -f'
# name -> (text, the lines that signal)
SIGNALS = {
    "direct.sh": (f'kill $({P} "x y")\n', [1]),
    "pipe.sh": (f"{P} server | xargs -r kill -9\n", [1]),
    "variable.sh": (f'P=$({P} "$1" | head -1)\n[ -n "$P" ] || exit 1\nkill -TERM "$P"\n', [3]),
    "oneline.sh": (f"p=$({P} x); kill $p\n", [1]),
    "loop.sh": (f"for p in $({P} x); do\n\tq=$p\n\tkill -0 $q\n\tkill ${{q}}\ndone\n", [4]),
    "read.sh": (f"{P} x | while read -r p; do kill $p; done\n", [1]),
    "array.sh": (f'mapfile -t a < <({P} x)\nkill "${{a[@]}}"\n', [2]),
    "function.sh": (f"found() {{\n\t{P} x\n}}\nkill $(found)\n", [4]),
    "long.sh": ("p=$(pgrep --newest --full x)\nkill $p\n", [2]),
    "remote.sh": (f'ssh h "p=\\$({P} x); kill \\$p"\n', [1]),
    "list.py": ('import os, subprocess\nout = subprocess.run(["pgrep", "-u", "me", "-f", "x"], capture_output=True).stdout\n'
                "for p in out.split():\n    os.kill(int(p), 15)\n", [4]),
}
LOOKS = {
    "attach.sh": f'P=$({P} "$1" | head -1)\ngdb -p "$P"\nkill -0 "$P"\n',
    "running.sh": f"running() {{ {P} x > /dev/null; }}\nrunning && echo up\nsleep 9 & f=$!\nkill $f\n",
    "again.sh": f'p=$({P} x)\necho "$p"\np=$(cat pidfile)\nkill "$p"\n',
    "exact.sh": "for p in $(pgrep -u me -x mldr); do kill $p; done\n",
    "file.sh": "kill $(pgrep -F pidfile)\n",
    "comment.sh": f"# kill $({P} x)\ntrue # kill $({P} x)\n",
}


class KillByPattern(unittest.TestCase):
    def test_signalled_lookups(self):
        with tempfile.TemporaryDirectory(prefix="arch-lint.") as d:
            os.makedirs(os.path.join(d, "tests/ci"))
            for f in ("fitlib.py", "arch_lint.py", "arch-rules.toml"):
                shutil.copy(os.path.join(HERE, f), os.path.join(d, "tests/ci", f))
            for name, body in {**{k: v[0] for k, v in SIGNALS.items()}, **LOOKS}.items():
                with open(os.path.join(d, name), "w") as f:
                    f.write(body)
            subprocess.run(["git", "init", "-q", d], check=True)
            subprocess.run(["git", "-C", d, "add", "."], check=True)
            env = {k: v for k, v in os.environ.items() if not k.startswith("GITHUB_")}
            r = subprocess.run([sys.executable, os.path.join(d, "tests/ci/arch_lint.py")], capture_output=True, text=True, env=env)
        got = {}
        for line in r.stdout.splitlines():
            if "[kill-by-pattern]" in line and not line.startswith("warning"):
                path, n = line.split(":")[:2]
                got.setdefault(path, []).append(int(n))
        self.assertEqual(got, {k: v[1] for k, v in SIGNALS.items()}, r.stderr)
        self.assertEqual(r.returncode, 1)


if __name__ == "__main__":
    unittest.main()
