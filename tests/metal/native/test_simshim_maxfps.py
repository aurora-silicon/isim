"""UIScreen.maximumFramesPerSecond at the display's rate (host/simshim/compat/simshim.c, shim_maxfps): the rate from the
display's period, run here, and what the hook touches. CADisplay must stay as it is: a hook on its
hardwareRefreshRate was tried, and the 120 Hz display ran at 60. Whether an app sees the rate only a phone shows."""
import pathlib
import re
import shutil
import subprocess
import tempfile
import unittest

from test_simshim_hooks import body, sources

SRC = pathlib.Path(__file__).resolve().parents[3] / 'host/simshim/compat/simshim.c'
MAIN = '''
int main(void) {
	int hz[] = { 1, 24, 30, 48, 60, 75, 90, 100, 120, 144, 240 };
	for (unsigned i = 1; i < sizeof hz / sizeof *hz; i++)
		if (shim_fps_of(1.0 / hz[i]) != hz[i]) return printf("%d Hz gives %ld\\n", hz[i], shim_fps_of(1.0 / hz[i])), 1;
	if (shim_fps_of(1 / 59.94) != 60 || shim_fps_of(1 / 119.88) != 120) return puts("a broadcast rate"), 1;
	double none[] = { 0, -1, 1, 60, 1e-9, 0.0 / 0.0, 1 / 0.0 };
	for (unsigned i = 0; i < sizeof none / sizeof *none; i++)
		if (shim_fps_of(none[i])) return printf("period %g gives %ld\\n", none[i], shim_fps_of(none[i])), 1;
	return 0;
}
'''


class SimshimMaxFps(unittest.TestCase):
    @unittest.skipUnless(shutil.which('cc'), 'no cc')
    def test_the_rate_of_a_period(self):
        line = re.search(r'^static long shim_fps_of\(double period\).*$', SRC.read_text(), re.M)
        self.assertIsNotNone(line)
        with tempfile.TemporaryDirectory() as d:
            c, exe = pathlib.Path(d, 'fps.c'), pathlib.Path(d, 'fps')
            c.write_text('#include <stdio.h>\n' + line.group(0) + MAIN)
            subprocess.run(['cc', '-Wall', '-o', exe, c], check=True)
            r = subprocess.run([exe], capture_output=True, text=True)
        self.assertEqual((r.returncode, r.stdout), (0, ''))

    def test_only_the_screens_getter_is_hooked(self):
        src = sources()
        added = body(src, 'shim_maxfps_added')
        self.assertIn('objc_getClass("UIScreen")', added)
        self.assertEqual(re.findall(r'sel_registerName\("([^"]*)"\)', added), ['_maximumFramesPerSecond'])
        self.assertNotIn('CADisplay', added)
        self.assertNotIn('hardwareRefreshRate', ''.join(src.values()))

    def test_another_screen_and_no_rate_keep_uikits_answer(self):
        hook = body(sources(), 'shim_maxfps')
        self.assertIn('sel_registerName("mainScreen")', hook)
        self.assertTrue(hook.rstrip('} \n\t').endswith('return shim_maxfps_orig(self, cmd);'), hook)


if __name__ == '__main__':
    unittest.main()
