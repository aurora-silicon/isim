"""The launchd_sim environment mkdev.py writes for the lean ISIM_QUIET levels."""
from pathlib import Path
import importlib.util
import os
import unittest
from unittest import mock

MKDEV = Path(__file__).resolve().parents[3] / "tools/native/mkdev.py"


def load(quiet):
    with mock.patch.dict(os.environ, {"ISIM_QUIET": quiet, "ISIM_LOGJOBS": "backboardd"}):
        spec = importlib.util.spec_from_file_location("mkdev_q" + quiet, MKDEV)
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
    return mod


def job_env(mod, forced, defaults, label):
    # launchd_sim: ChildDefaults under the job's own EnvironmentVariables, Child over them
    return dict(defaults, **mod.dt_env(label), **forced)


class QuietEnvTests(unittest.TestCase):
    sim = {"HOME": "/h", "CFFIXED_USER_HOME": "/h", "TMPDIR": "/h/tmp/", "SIMULATOR_ROOT": "/rt"}
    child = {"HOME": "/h", "CFFIXED_USER_HOME": "/h", "TMPDIR": "/h/tmp/"}

    def test_quiet2_keeps_backboardd_logging(self):
        mod = load("2")
        sim = dict(self.sim, OS_ACTIVITY_MODE="disable")
        forced, defaults = mod.bootstrap_env(sim, self.child)
        self.assertNotIn("OS_ACTIVITY_MODE", forced)
        self.assertEqual(job_env(mod, forced, defaults, "com.apple.backboardd")["OS_ACTIVITY_MODE"], "info")
        self.assertEqual(job_env(mod, forced, defaults, "com.apple.backboardd")["OS_ACTIVITY_DT_MODE"], "1")
        self.assertEqual(job_env(mod, forced, defaults, "com.apple.SpringBoard")["OS_ACTIVITY_MODE"], "disable")
        self.assertNotIn("OS_ACTIVITY_DT_MODE", job_env(mod, forced, defaults, "com.apple.SpringBoard"))

    def test_quiet1_leaves_os_log_on(self):
        mod = load("1")
        forced, defaults = mod.bootstrap_env(self.sim, self.child)
        self.assertNotIn("OS_ACTIVITY_MODE", defaults)
        self.assertEqual(job_env(mod, forced, defaults, "com.apple.backboardd")["OS_ACTIVITY_DT_MODE"], "1")
        self.assertNotIn("OS_ACTIVITY_DT_MODE", job_env(mod, forced, defaults, "com.apple.SpringBoard"))

    def test_home_stays_a_default(self):
        mod = load("")
        forced, defaults = mod.bootstrap_env(self.sim, self.child)
        self.assertEqual(forced, {"SIMULATOR_ROOT": "/rt"})
        self.assertEqual(defaults, self.child)


if __name__ == "__main__":
    unittest.main()
