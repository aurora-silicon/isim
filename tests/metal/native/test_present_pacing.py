"""libsimshim's paced presents (host/simshim/compat/simshim_present.h): a present after a minimum duration is due that
long after its layer's previous present and never before now; a frame later than that presents at once, a duration
that is not a finite non-negative number asks for no minimum, and a drawable's presented time is not before it was due.
The runtime calls are host/simshim/compat/simshim_present.m."""
import os
import shutil
import subprocess
import tempfile
import unittest

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", ".."))
HDR = os.path.join(ROOT, "host", "simshim", "compat", "simshim_present.h")

# Each step on one layer: ("paced", now, duration) asks for a paced present and prints when it is due; ("plain", now)
# is a plain present asked for at now (due then); ("timed", now, due) prints a drawable's presented time.
DRIVER = r"""
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include "simshim_present.h"
int main(int argc, char** argv)
{
	struct shim_pace p = {0};
	for (int i = 1; i < argc;) {
		if (strcmp(argv[i], "paced") == 0) {
			double now = strtod(argv[i + 1], NULL), d = strtod(argv[i + 2], NULL), t = shim_pace_target(&p, now, d);
			shim_pace_presented(&p, t);
			printf("%.6f\n", t);
			i += 3;
		} else if (strcmp(argv[i], "plain") == 0) {
			shim_pace_presented(&p, strtod(argv[i + 1], NULL));
			i += 2;
		} else {
			printf("%.6f\n", shim_pace_presented_time(strtod(argv[i + 1], NULL), strtod(argv[i + 2], NULL)));
			i += 3;
		}
	}
	return 0;
}
"""


@unittest.skipUnless(shutil.which("cc"), "no host C compiler")
class PresentPacing(unittest.TestCase):
    exe = None

    @classmethod
    def setUpClass(cls):
        cls.tmp = tempfile.TemporaryDirectory()
        src = os.path.join(cls.tmp.name, "t.c")
        cls.exe = os.path.join(cls.tmp.name, "t")
        with open(src, "w") as f:
            f.write(DRIVER)
        subprocess.run(["cc", "-std=c11", "-Wall", "-Werror", "-I", os.path.dirname(HDR), "-o", cls.exe, src, "-lm"],
                       check=True)

    @classmethod
    def tearDownClass(cls):
        cls.tmp.cleanup()

    def run_steps(self, *steps):
        args = [str(a) for step in steps for a in step]
        out = subprocess.run([self.exe] + args, check=True, capture_output=True, text=True).stdout.split()
        return [float(x) for x in out]

    def test_first_present_is_due_now(self):
        self.assertEqual(self.run_steps(("paced", 100.0, 0.5)), [100.0])

    def test_frames_faster_than_the_duration_are_paced(self):
        # a 30 Hz minimum (1/30 s) asked for every 10 ms: each due 1/30 s after the one before it
        d = 1 / 30
        got = self.run_steps(*[("paced", 100.0 + 0.010 * i, d) for i in range(4)])
        for i, t in enumerate(got):
            self.assertAlmostEqual(t, 100.0 + d * i, places=6)

    def test_late_frame_presents_at_once(self):
        # the second frame comes 0.1 s after the first, later than its 1/60 s minimum: due at once, and the third
        # counts from it
        got = self.run_steps(("paced", 100.0, 1 / 60), ("paced", 100.1, 1 / 60), ("paced", 100.105, 1 / 60))
        self.assertAlmostEqual(got[0], 100.0, places=6)
        self.assertAlmostEqual(got[1], 100.1, places=6)
        self.assertAlmostEqual(got[2], 100.1 + 1 / 60, places=6)

    def test_plain_presents_count_as_the_previous_present(self):
        # a plain present between two paced ones: the next paced one counts from it
        got = self.run_steps(("paced", 100.0, 0.05), ("plain", 100.06), ("paced", 100.07, 0.05))
        self.assertAlmostEqual(got[1], 100.11, places=6)

    def test_plain_present_before_a_due_paced_one_does_not_move_the_clock_back(self):
        got = self.run_steps(("paced", 100.0, 0.5), ("paced", 100.0, 0.5), ("plain", 100.2), ("paced", 100.3, 0.5))
        self.assertAlmostEqual(got[1], 100.5, places=6)
        self.assertAlmostEqual(got[2], 101.0, places=6)

    def test_durations_that_ask_for_no_minimum(self):
        for d in ("0", "-1", "nan", "inf", "-inf"):
            got = self.run_steps(("paced", 100.0, 1.0), ("paced", 100.01, d))
            self.assertAlmostEqual(got[1], 100.01, places=6, msg=d)

    def test_presented_time_not_before_due(self):
        self.assertEqual(self.run_steps(("timed", 100.0, 100.5), ("timed", 100.7, 100.5), ("timed", 100.2, 0)),
                         [100.5, 100.7, 100.2])


if __name__ == "__main__":
    unittest.main()
