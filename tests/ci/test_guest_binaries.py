#!/usr/bin/env python3
"""guest_binaries.py finds a committed binary that its sources did not build, in a small repository of its own.
  tests/ci/test_guest_binaries.py        (tests/ci/fit.sh runs it; about a second)"""
import os, re, shutil, struct, subprocess, sys, tempfile, unittest

HERE = os.path.dirname(os.path.abspath(__file__))
TOML = """
[[group]]
name = "one"
build = "build/mac-build-arm64-shims.sh one (each X86SIM_PLATFORM)"
binaries = ["host/one/arm64*/one"]
sources = ["host/one/*.[ch]"]
"""
SHIMS = "case $w in\none)\n\t# how\n\tclang -O1 one.c ;;\n*) exit 1 ;;\nesac\n"


def macho(platform, body):
    return struct.pack("<4sIIIIIII", b"\xcf\xfa\xed\xfe", 0x0100000C, 0, 2, 1, 24, 0, 0) + \
        struct.pack("<IIIIII", 0x32, 24, platform, 0, 0, 0) + body


class GuestBinaries(unittest.TestCase):
    def setUp(self):
        self.d = tempfile.mkdtemp(prefix="guest-binaries.")
        self.addCleanup(shutil.rmtree, self.d)
        for d in ("host/xcrt", "host/simswt"):
            self.put(d + "/x.c", "")
        self.put("host/coremlc/coremlc.m", "")
        self.put("host/coremlc/arm64/coremlc.src", "e3b0c44298fc1c14\n")
        self.put("tests/ci/guest-binaries.toml", TOML)
        self.put("build/mac-build-arm64-shims.sh", SHIMS)
        self.put("host/one/one.c", '#include "one.h"\nint main(void) { return ONE; }\n')
        self.put("host/one/one.h", "#define ONE 1\n")
        for f in ("fitlib.py", "guest_binaries.py"):
            shutil.copy(os.path.join(HERE, f), os.path.join(self.d, "tests/ci", f))
        self.git("init", "-q", "-b", "main")
        self.build()
        self.commit("first")

    def put(self, path, data):
        p = os.path.join(self.d, path)
        os.makedirs(os.path.dirname(p), exist_ok=True)
        with open(p, "wb") as f:
            f.write(data.encode() if isinstance(data, str) else data)

    def git(self, *a):
        env = {k: v for k, v in os.environ.items() if not k.startswith("GIT_")}
        env.update(GIT_CONFIG_GLOBAL="/dev/null", GIT_CONFIG_SYSTEM="/dev/null")
        r = subprocess.run(["git", "-C", self.d, "-c", "user.name=t", "-c", "user.email=t@localhost", *a], env=env,
                           capture_output=True, text=True)
        self.assertEqual(r.returncode, 0, r.stdout + r.stderr)

    def commit(self, msg):
        self.git("add", "-A")
        self.git("commit", "-q", "-m", msg)

    def tool(self, *a):
        env = {k: v for k, v in os.environ.items() if not k.startswith(("GIT_", "GITHUB_"))}
        env["PYTHONDONTWRITEBYTECODE"] = "1"
        r = subprocess.run([sys.executable, "tests/ci/guest_binaries.py", *a], cwd=self.d, env=env, capture_output=True, text=True)
        return r.returncode, r.stdout + r.stderr

    def build(self, *platforms):
        """what the build script does: each platform's binary from the sources, then --built"""
        src = ""
        for f in ("one.c", "one.h"):
            with open(os.path.join(self.d, "host/one", f)) as h:
                src += h.read()
        for name, sub, n in (("ios", "arm64", 7), ("tvos", "arm64-tvos", 8)):
            if not platforms or name in platforms:
                self.put(f"host/one/{sub}/one", macho(n, src.encode()))
                rc, out = self.tool("--built", "mac-build-arm64-shims.sh", name, "one")
                self.assertEqual(rc, 0, out)
                self.assertIn(f"host/one/{sub}/one", out)

    def good(self):
        rc, out = self.tool()
        self.assertEqual(rc, 0, out)

    def bad(self, *says):
        rc, out = self.tool()
        self.assertEqual(rc, 1, out)
        for s in says:
            self.assertIn(s, out)

    def test_as_built(self):
        self.good()

    def test_source_without_rebuild(self):
        self.put("host/one/one.h", "#define ONE 2\n")
        self.commit("source only")
        self.bad("host/one/arm64-tvos/one, host/one/arm64/one: built from other sources")
        self.build("ios")
        self.commit("one platform")
        self.bad("host/one/arm64-tvos/one: host/one/arm64-tvos/one: built from other sources")
        self.build()
        self.commit("both")
        self.good()

    def test_merge_of_two_rebuilt_sides(self):
        # each side is right, and the merge takes one side's binaries: no diff against a base shows it
        self.git("checkout", "-q", "-b", "side")
        self.put("host/one/one.c", '#include "one.h"\nint main(void) { return ONE + 1; }\n')
        self.build()
        self.commit("side")
        self.good()
        self.git("checkout", "-q", "main")
        self.put("host/one/one.h", "#define ONE 3\n")
        self.build()
        self.commit("main")
        self.good()
        self.git("merge", "-q", "-X", "ours", "-m", "merge", "side")
        self.bad("built from other sources")

    def test_other_binary(self):
        self.put("host/one/arm64/one", macho(7, b"an older one"))
        self.bad("host/one/arm64/one: not the binary that was recorded")

    def test_never_recorded(self):
        self.put("tests/ci/guest-binaries.lock", "")
        self.bad("built from other sources")

    def test_build_commands(self):
        self.put("build/mac-build-arm64-shims.sh", SHIMS.replace("# how", "# why"))
        self.good()
        self.put("build/mac-build-arm64-shims.sh", SHIMS.replace("-O1", "-O2"))
        self.bad("built from other sources")

    def test_compile_and_link_apart(self):
        """each clang call of the shims script compiles, links or only preprocesses (-E): one that does both names its object at random, which
        reaches a -g binary's debug map (no two builds match), and ccache doesn't keep it"""
        with open(os.path.join(HERE, "../../build/mac-build-arm64-shims.sh")) as f:
            text = re.sub(r"(?m)^\s*#.*$", "", f.read()).replace("\\\n", " ")
        calls = [c for c in re.split(r"&&|[;|\n]", text) if re.search(r"(\$CC|\bclang|\bcc) ", c)]
        self.assertGreater(len(calls), 40)
        self.assertEqual([c.strip() for c in calls if re.search(r"[\w}/]\.[cm]\b", c) and " -c " not in c and " -E " not in c], [])

    def test_include_that_no_group_lists(self):
        self.put("host/two/two.h", "#define TWO 2\n")
        self.put("host/one/one.c", '#include "one.h"\n#include "two.h"\nint main(void) { return ONE; }\n')
        self.build()
        self.commit("include")
        self.bad("group one: host/one/one.c includes host/two/two.h")

    def test_accept(self):
        self.put("host/one/one.c", '// a comment\n#include "one.h"\nint main(void) { return ONE; }\n')
        self.assertNotEqual(self.tool("--accept", "one")[0], 0)
        self.assertNotEqual(self.tool("--accept", "none", "why")[0], 0)
        self.assertEqual(self.tool("--accept", "one", "a comment only")[0], 0)
        self.good()
        with open(os.path.join(self.d, "tests/ci/guest-binaries.lock")) as f:
            self.assertEqual(f.read().count(" a comment only\n"), 2)


if __name__ == "__main__":
    unittest.main()
