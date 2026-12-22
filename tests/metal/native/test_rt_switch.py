"""No switch turns ray tracing on in a shipping mtlvk. Ray tracing (the driver's acceleration structure and ray-query
state at device creation) is a test build's alone: linux/mtlvk's `ray-tracing-test` cargo feature, which the suite and
selftest kits build with, sets DeviceOptions::ray_tracing; nothing read at run time does, no environment variable
included. The source checks run here; `python3 test_rt_switch.py --shipping BIN` or `--test BIN` checks a built
mtlvk (a shipping build carries neither the old variable's name nor the test build's startup line; a test build
carries the line). The feature goes once simulator clients can use ray tracing, and ray tracing then follows the
device's capability alone. A shipping mtlvk in a suite kit refuses every modern_rt_ case by name, and the suite
(run.sh, report.py) reads that as the kit's fault, never as a pass or the plain path's expected ray tracing gap."""
import os
import re
import shutil
import subprocess
import sys
import tempfile
import unittest

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", ".."))
MTLVK = os.path.join(ROOT, "linux", "mtlvk")
OLD = "MTLVK" + "_RAY_TRACING"  # the run-time switch this replaced, spelled so this file does not name it
FEATURE = "ray-tracing-test"
MARK = b"mtlvk: ray-tracing-test build"
# the other test build: a device session's kit, where a variable leaves GPU features out of what an app is told
OFFERS_FEATURE = "offers-test"
OFFERS_MARK = b"mtlvk: offers-test build"
OFFERS_VAR = b"MTLVK_TEST_" + b"OFFERS_OFF"


def tracked(*paths):
    out = subprocess.run(["git", "-C", ROOT, "ls-files", "-z", "--", *paths], capture_output=True, check=True)
    return [p for p in out.stdout.decode().split("\0") if p]


def check_binary(path, shipping):
    """the problems of a built mtlvk at path: a shipping build or (shipping False) a ray-tracing-test one"""
    with open(path, "rb") as f:
        data = f.read()
    problems = []
    if OLD.encode() in data:
        problems.append(f"{path} names {OLD}, a run-time ray tracing switch")
    if shipping and MARK in data:
        problems.append(f"{path} is a {FEATURE} build: it enables ray tracing")
    if shipping and (OFFERS_MARK in data or OFFERS_VAR in data):
        problems.append(f"{path} is a {OFFERS_FEATURE} build: a variable changes what an app is told of the GPU")
    if not shipping and MARK not in data:
        problems.append(f"{path} is no {FEATURE} build: ray tracing rows would be refused")
    return problems


class Source(unittest.TestCase):
    def test_no_run_time_switch(self):
        hits = []
        for rel in tracked("linux", "host", "tests/metal", "build", "cli"):
            if rel.endswith((".so", ".dylib", ".s3d", ".agx")) or "/arm64" in rel:
                continue
            try:
                with open(os.path.join(ROOT, rel), errors="replace") as f:
                    if OLD in f.read():
                        hits.append(rel)
            except (IsADirectoryError, FileNotFoundError):
                continue
        self.assertEqual(hits, [], f"{OLD} is gone: ray tracing is the {FEATURE} build feature's alone")

    def test_only_the_feature_sets_ray_tracing(self):
        sets = []
        for rel in tracked("linux/mtlvk/src"):
            with open(os.path.join(ROOT, rel)) as f:
                for n, line in enumerate(f, 1):
                    if re.search(r"\.ray_tracing\s*=[^=]", line):
                        sets.append((rel, n, line.strip()))
        self.assertEqual([s[2] for s in sets], [f'o.ray_tracing = cfg!(feature = "{FEATURE}");'], sets)

    def test_the_feature_is_no_default(self):
        with open(os.path.join(MTLVK, "Cargo.toml")) as f:
            text = f.read()
        features = text.split("[features]", 1)[1].split("\n[", 1)[0]
        default = re.search(r"(?m)^default\s*=\s*\[([^\]]*)\]", features)
        for name in (FEATURE, OFFERS_FEATURE):
            self.assertRegex(features, rf"(?m)^{re.escape(name)}\s*=\s*\[\s*\]")
            self.assertFalse(default and name in default.group(1), f"a default feature would ship {name}")

    def test_the_startup_line_is_the_features(self):
        with open(os.path.join(MTLVK, "src", "main.rs")) as f:
            text = f.read()
        for mark, name in ((MARK, FEATURE), (OFFERS_MARK, OFFERS_FEATURE)):
            at = text.index(mark.decode())
            before = text[:at].rsplit("\n", 2)[-2]
            self.assertIn(f'#[cfg(feature = "{name}")]', before, "the test build's line must be the feature's alone")

    def test_only_a_test_build_leaves_offers_out(self):
        with open(os.path.join(MTLVK, "src", "offers.rs")) as f:
            text = f.read()
        reads = [m.start() for m in re.finditer(r"env::var|\boff\(\)", text)]
        self.assertEqual(len(reads), 3)  # off() itself, the variable, and word()'s use of it
        for at in reads:
            self.assertIn(f'#[cfg(feature = "{OFFERS_FEATURE}")]', "\n".join(text[:at].split("\n")[-3:]))


class Binary(unittest.TestCase):
    def test_checker(self):
        import tempfile
        with tempfile.TemporaryDirectory() as d:
            ship, test, old, off = (os.path.join(d, n) for n in ("ship", "test", "old", "off"))
            for p, data in ((ship, b"\0mtlvk\0"), (test, b"\0" + MARK + b"\0"), (old, OLD.encode()), (off, OFFERS_VAR)):
                with open(p, "wb") as f:
                    f.write(data)
            self.assertEqual(check_binary(ship, True), [])
            self.assertEqual(len(check_binary(test, True)), 1)
            self.assertEqual(check_binary(test, False), [])
            self.assertEqual(len(check_binary(ship, False)), 1)
            self.assertEqual(len(check_binary(old, True)), 1)
            self.assertEqual(len(check_binary(off, True)), 1)


# A stand-in mtlvk for run.sh: a test build (FAKE_RT=1) prints the feature's startup line and passes every case; a
# shipping build refuses modern_rt_ cases as mtlvk does and passes the rest.
FAKE = """#!/bin/sh
[ "$FAKE_RT" = 1 ] && echo 'mtlvk: ray-tracing-test build: ray tracing where the device offers it'
case "$MTLVK_TEST_SUITE" in
  *modern_rt_*) [ "$FAKE_RT" = 1 ] || {
    echo 'mtlvk: AS_NEW: acceleration structures unavailable: this mtlvk makes no ray tracing state: only a test build (the ray-tracing-test feature) does'
    echo 'mtlvk selftest: FAIL: case: step 4 op 0x24: refused'; exit 1; };;
esac
echo 'suite: case: 0 render pipelines'
echo 'mtlvk selftest: PASS'
"""


class Suite(unittest.TestCase):
    def run_suite(self, rt):
        """results.tsv rows and the suite dir of run.sh plain over a modern_rt_ case and another, with FAKE"""
        d = tempfile.mkdtemp()
        self.addCleanup(shutil.rmtree, d)
        shutil.copy(os.path.join(ROOT, "tests", "metal", "native", "suite", "run.sh"), d)
        os.mkdir(os.path.join(d, "cases"))
        names = ["modern_rt_intersect_closest", "clear_basic"]
        for n in names:
            open(os.path.join(d, "cases", n + ".s3d"), "wb").close()
        with open(os.path.join(d, "mtlvk-plain"), "w") as f:
            f.write(FAKE)
        os.chmod(os.path.join(d, "mtlvk-plain"), 0o755)
        sums = subprocess.run(["sha256sum", "mtlvk-plain", *[f"cases/{n}.s3d" for n in names]], cwd=d,
                              capture_output=True, text=True, check=True).stdout
        with open(os.path.join(d, "SHA256SUMS"), "w") as f:
            f.write(sums)
        env = dict(os.environ, FAKE_RT="1" if rt else "0")
        subprocess.run(["bash", "run.sh", "plain"], cwd=d, env=env, capture_output=True, timeout=120)
        with open(os.path.join(d, "out-plain", "results.tsv")) as f:
            rows = {r[0]: r for r in (line.rstrip("\n").split("\t") for line in f)}
        return rows, d

    def test_a_shipping_build_is_a_kit_fault(self):
        sys.path.insert(0, os.path.join(ROOT, "tests", "metal", "native", "suite"))
        import report
        rows, d = self.run_suite(rt=False)
        n = "modern_rt_intersect_closest"
        self.assertEqual(rows[n][1], "FAIL")
        self.assertIn("kit fault", rows[n][4])
        self.assertIn(FEATURE, rows[n][4])
        self.assertEqual(rows["clear_basic"][1], "PASS")
        with open(os.path.join(d, "out-plain", "logs", n + ".log")) as f:
            stage, reason, _ = report.parse_log(f.read(), [])
        self.assertEqual(stage, "kit")
        self.assertIn(FEATURE, reason)
        self.assertNotEqual(report.plain_cause(stage, reason, n), report.PLAIN_CAUSES[1], "never the expected gap")
        self.assertEqual(report.plain_cause(stage, reason, n), report.PLAIN_CAUSES[6])

    def test_a_test_build_runs_them(self):
        rows, _ = self.run_suite(rt=True)
        self.assertEqual(rows["modern_rt_intersect_closest"][1], "PASS")
        self.assertEqual(rows["clear_basic"][1], "PASS")


if __name__ == "__main__":
    if len(sys.argv) == 3 and sys.argv[1] in ("--shipping", "--test"):
        found = check_binary(sys.argv[2], sys.argv[1] == "--shipping")
        print("\n".join(found) or f"{sys.argv[2]}: ok ({sys.argv[1][2:]} build)")
        sys.exit(1 if found else 0)
    unittest.main()
