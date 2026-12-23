"""lean/bench.sh looks at the computer's sound only with --lab: the real script up to its boot, against a stand-in
build.sh and sound server, never the host's own sound.
python3 -B -m unittest test_bench"""
import os, shutil, subprocess, tempfile, unittest
from pathlib import Path

HERE = Path(__file__).resolve().parent
QUIET, LOUD = "0 yes", "40 no"  # volume, muted
# One output, its state in a file. Every call is noted
PACTL = """echo "$@" >> '{root}/calls'
read -r v m < '{root}/sound'
case $1 in
list) printf '1\\tspeakers\\tPipeWire\\n' ;;
get-sink-volume) echo "Volume: front-left: 1 / $v% / 0 dB,   front-right: 1 / $v% / 0 dB" ;;
get-sink-mute) echo "Mute: $m" ;;
esac"""
WPCTL = """echo "$@" >> '{root}/calls'
read -r v m < '{root}/sound'
[ "$m" = yes ] && m=' MUTED' || m=
printf 'Audio\\n Sinks:\\n  *  50. Speakers  [vol: 0.%02d%s]\\n Sources:\\n' "$v" "$m\""""
# A build.sh whose boot fails, or works and leaves the sound as {root}/after says: bench.sh goes no further than that here
BUILD = """echo "$@" >> '{root}/built'
case "$*" in 'boot home') [ -e '{root}/after' ] && cp '{root}/after' '{root}/sound' ;; esac"""


class Bench(unittest.TestCase):
    def setUp(self):
        self.root = Path(tempfile.mkdtemp())
        self.addCleanup(shutil.rmtree, self.root)
        self.bin, lean = self.root / "bin", self.root / "isim/tools/native/lean"
        for d in self.bin, lean, self.root / "work/runs", self.root / "dev/data/var/log":
            d.mkdir(parents=True)
        shutil.copy(HERE / "lean/bench.sh", lean)
        self.program(lean.parent / "build.sh", BUILD)
        for name in "sudo", "dmesg":
            self.program(self.bin / name, "exit 0")
        self.program(self.bin / "pactl", PACTL)
        self.program(self.bin / "wpctl", WPCTL)

    def program(self, path, script):
        path.write_text("#!/bin/sh\n" + script.replace("{root}", str(self.root)) + "\n")
        path.chmod(0o755)

    def bench(self, sound, *args):
        """(exit status, whether it came to the boot, its output) with the sound so."""
        (self.root / "sound").write_text(sound + "\n")
        for name in "calls", "built":
            (self.root / name).unlink(missing_ok=True)
        out = subprocess.run([str(self.root / "isim/tools/native/lean/bench.sh"), str(self.root / "out"), *args],
                             text=True, capture_output=True, timeout=60, env={
            "HOME": str(self.root), "PATH": f"{self.bin}:{os.environ['PATH']}", "ISIM_WORK": str(self.root / "work"),
            "ISIM_DEVICE": str(self.root / "dev")})
        built = self.root / "built"
        return out.returncode, built.exists() and "boot home" in built.read_text(), out.stdout

    def asked(self):
        return (self.root / "calls").exists()

    def test_without_lab_the_sound_is_the_users_own_business(self):
        for sound in LOUD, QUIET:
            status, booted, said = self.bench(sound)
            self.assertEqual((status, booted, self.asked()), (1, True, False))  # 1: the stand-in's boot fails
            self.assertNotIn("sink", said)

    def test_lab_stops_before_the_boot_unless_every_output_is_at_0_and_muted(self):
        for server in "pactl", "wpctl":
            for sound in LOUD, "0 no", "40 yes":
                with self.subTest(server=server, sound=sound):
                    status, booted, said = self.bench(sound, "--lab")
                    self.assertEqual((status, booted), (2, False))
                    self.assertIn("not muted at 0", said)
                    self.assertEqual((self.root / "sound").read_text(), sound + "\n")  # looked at, not changed
            self.assertEqual(self.bench(QUIET, "--lab")[:2], (1, True))
            self.assertTrue(self.asked())
            self.program(self.bin / "pactl", "exit 1")  # and once more without it

    def test_lab_looks_again_after_the_boot(self):
        (self.root / "after").write_text(LOUD + "\n")
        status, booted, said = self.bench(QUIET, "--lab")
        self.assertEqual((status, booted), (2, True))
        self.assertIn("not muted at 0", said)


if __name__ == "__main__":
    unittest.main()
