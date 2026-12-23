"""The Python programs inside the shell scripts take no module from the folder the user is in. python3 -c and python3 - look
there first; -I turns that off."""
import os
import re
import subprocess
import tempfile
import unittest
from pathlib import Path

HERE = Path(__file__).resolve().parent
CALL = re.compile(r"python3((?: +-[A-Za-z]+)*?) +(?:-c\b|-m\b|-(?=[ \"]|$))")


def calls(text):
    """(line number, line, options) of each python3 -c, -m or - that is no comment"""
    for n, line in enumerate(text.split("\n"), 1):
        if not line.lstrip().startswith("#"):
            for m in CALL.finditer(line):
                yield n, line, m[1].split()


class Calls(unittest.TestCase):
    def test_all_are_isolated(self):
        scripts = [f for f in [*HERE.rglob("*"), HERE.parents[1] / "build/lavapipe.sh"]
                   if f.is_file() and f.suffix in ("", ".sh") and re.match(rb"#!.*sh\b", f.read_bytes()[:40])]
        found = [(f.name, n, line, options) for f in scripts for n, line, options in calls(f.read_text())]
        self.assertGreater(len(found), 25)
        self.assertEqual([c[:3] for c in found if "-I" not in c[3] and "cd / && python3" not in c[2]], [])

    def test_the_launchers_are_isolated(self):
        """its Rust code starts python with a list of arguments"""
        source = HERE.parents[1] / "tools/launcher/core/src"
        found = [m.group() for f in source.rglob("*.rs") for m in re.finditer(r"\[[^\[\]]*\"-(?:c\", \"import |m\", \"venv)", f.read_text())]
        self.assertGreater(len(found), 2)
        self.assertEqual([c for c in found if "\"-I\"" not in c], [])

    def run_in_a_folder_with_modules(self, script):
        """what SCRIPT prints, started in a folder with files named like the modules it imports"""
        with tempfile.TemporaryDirectory(prefix="isim-python-") as t:
            for name in ("plistlib", "json", "traceback", "mkdev"):
                (Path(t) / f"{name}.py").write_text(f"open({t + '/loaded'!r}, 'a').write('{name} ')\n")
            (Path(t) / "app").mkdir()
            for name, keys in (("app/Info.plist", "<key>CFBundleIdentifier</key><string>org.example</string>"),
                               ("app/com.x86sim.metalhostd.plist", "<key>EnvironmentVariables</key><dict><key>X86SIM_MTLVK_SOCKET</key>"
                                                                   "<string>/a/socket</string></dict>")):
                (Path(t) / name).write_text(f'<?xml version="1.0"?><plist version="1.0"><dict>{keys}</dict></plist>')
            env = {k: v for k, v in os.environ.items() if not k.startswith("PYTHON")}
            r = subprocess.run(["bash", "-c", script], cwd=t, env=env, capture_output=True, text=True, timeout=60)
            loaded = Path(t) / "loaded"
            self.assertEqual(loaded.read_text() if loaded.exists() else "", "", "loaded from the current folder")
            return r

    def part(self, script, first, last):
        """the lines of SCRIPT from the one that begins with FIRST to the next that ends with LAST"""
        lines = (HERE / script).read_text().split("\n")
        a = next(i for i, line in enumerate(lines) if line.strip().startswith(first))
        return "\n".join(lines[a:next(i for i in range(a, len(lines)) if lines[i].endswith(last)) + 1])

    def test_an_apps_name(self):
        r = self.run_in_a_folder_with_modules(self.part("isim", "plist_bid()", "}") + "\nplist_bid app")
        self.assertEqual((r.stdout, r.stderr), ("org.example\n", ""))

    def test_the_metal_servers_socket(self):
        function = self.part("build.sh", "mtlvk_sock()", "}").replace("/LaunchDaemons/", "/")
        r = self.run_in_a_folder_with_modules(f"DEV=app\n{function}\nmtlvk_sock")
        self.assertEqual((r.stdout, r.stderr), ("/a/socket\n", ""))

    def test_the_look_for_a_snapshot(self):
        r = self.run_in_a_folder_with_modules(f"N={HERE}\n{self.part('build.sh', 'golden_snapshot()', '}')}\ngolden_snapshot /nowhere")
        self.assertEqual((r.returncode, r.stderr), (1, ""))


if __name__ == "__main__":
    unittest.main()
