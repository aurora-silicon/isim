"""isim doctor's lines on the GPU and what --lab adds on the sound: the real isim against a stand-in vulkaninfo, gpuchip.py
and sound server, with no GPU and never the host's own sound.
python3 -B -m unittest test_doctor"""
import os, re, shutil, subprocess, tempfile, unittest
from pathlib import Path

HERE = Path(__file__).resolve().parent


def toolchain(data, isim):
    """Apple's Metal toolchain in the data folder DATA as `dev setup metal` leaves it, and the checkout ISIM's source of
    the libraries it builds. Which these are is read from the setup itself. Returns the toolchain and their names."""
    setup = (HERE / "../launcher/core/src/dev/setup/metal.rs").read_text()
    source = dict(re.findall(r'^const (\w+): &str = include_str!\("(?:\.\./)+(build/[\w.-]+)"\);', setup, re.M))
    made = re.findall(r'\("([\w.]+)", (\w+)\)', re.search(r"^const SHIMS:.*?;$", setup, re.M | re.S)[0].partition("=")[2])
    home = data / "omarchy-apple-dev/metal"
    tc = home / "metal-27B47"
    tc.mkdir(parents=True)
    (home / "current").symlink_to(tc.name)
    (isim / "build").mkdir()
    for library, const in made:
        shutil.copy(HERE / "../.." / source[const], isim / "build")
        (tc / library).write_text("dylib")
        shutil.copy(HERE / "../.." / source[const], tc / f"{library}.source")
    return tc, [library for library, _ in made]


# `vulkaninfo --summary` of one device, as version 1.4.363 prints it
DEVICE = """GPU{index}:
	apiVersion         = 1.4.370
	driverVersion      = 26.99.99
	vendorID           = 0x10005
	deviceID           = 0x6030
	deviceType         = PHYSICAL_DEVICE_TYPE_{type}
	deviceName         = {name}
	driverID           = {id}
	driverName         = {driver}
	driverInfo         = Mesa 27.0.0-devel (git-ff9b706016), Borealis
	conformanceVersion = 1.4.0.0
	deviceUUID         = 5377f89f-06c0-a2ec-9175-ad77db356f66
	driverUUID         = 8c649620-61f4-549e-ae48-f4aef67aa015
"""
SUMMARY = """==========
VULKANINFO
==========

Vulkan Instance Version: 1.4.363


Instance Extensions: count = 1
-------------------------------
VK_KHR_surface                         : extension revision 25

Instance Layers: count = 0
--------------------------

Devices:
========
"""
M3_PRO = ("INTEGRATED_GPU", "Apple M3 Pro (G15S B1)", "UNKNOWN_VkDriverId_value35", "Borealis")
OLD_DRIVER = ("INTEGRATED_GPU", "Apple M1 (G13G B1)", "DRIVER_ID_MESA_HONEYKRISP", "Honeykrisp")
# The sound server: a file for each output, "volume mute". Every call is noted
PACTL = """echo "$@" >> '{root}/calls'
cd '{root}/sinks'
case $1 in
info) ;;
list) for s in *; do printf '1\\t%s\\tPipeWire\\n' "$s"; done ;;
get-sink-volume) read -r v m < "$2"; echo "Volume: front-left: 1 / $v% / 0 dB,   front-right: 1 / $v% / 0 dB" ;;
get-sink-mute) read -r v m < "$2"; echo "Mute: $m" ;;
set-sink-volume) read -r v m < "$2"; echo "${{3%\\%}} $m" > "$2" ;;
set-sink-mute) read -r v m < "$2"; echo "$v yes" > "$2" ;;
esac"""
WPCTL = """echo "$@" >> '{root}/calls'
read -r v m < '{root}/default'
case $1 in
get-volume) if [ "$m" = yes ]; then echo "Volume: $v [MUTED]"; else echo "Volume: $v"; fi ;;
set-volume) echo "0.00 $m" > '{root}/default' ;;
set-mute) echo "$v yes" > '{root}/default' ;;
esac"""
LAVAPIPE = ("CPU", "llvmpipe (LLVM 23.1.7, 128 bits)", "DRIVER_ID_MESA_LLVMPIPE", "llvmpipe")
NVIDIA = ("DISCRETE_GPU", "NVIDIA GeForce RTX 5070", "DRIVER_ID_NVIDIA_PROPRIETARY", "NVIDIA")


class Doctor(unittest.TestCase):
    def setUp(self):
        self.root = Path(tempfile.mkdtemp())
        self.addCleanup(shutil.rmtree, self.root)
        self.tools, self.chip = self.root / "isim/tools/native", self.root / "isim/tests/metal/native/gpuchip.py"
        self.bin = self.root / "bin"
        for d in self.tools, self.chip.parent, self.bin, self.root / "home":
            d.mkdir(parents=True)
        shutil.copy(HERE / "isim", self.tools)
        shutil.copy(HERE / "native-env.sh", self.tools)
        shutil.copy(HERE / "cores.sh", self.tools)
        self.program("uname", "echo aarch64")
        self.program("pactl", "exit 1")  # no sound server: nothing here reads or sets the host's
        self.program("wpctl", "echo 'Volume: 0.00 [MUTED]'")
        self.says("g15s", 0)

    def program(self, name, script):
        (self.bin / name).write_text("#!/bin/sh\n" + script + "\n")
        (self.bin / name).chmod(0o755)

    def says(self, text, status, stream="stdout", compute=0):
        """What gpuchip.py answers, and its status with --compute."""
        self.chip.write_text(f"import sys\nif sys.argv[1:] == ['--compute']:\n    sys.exit({compute})\n"
                             f"if {text!r}:\n    print({text!r}, file=sys.{stream})\nsys.exit({status})\n")

    def sound(self, sinks):
        """A sound server with these outputs, each (volume, muted)."""
        shutil.rmtree(self.root / "sinks", ignore_errors=True)
        (self.root / "sinks").mkdir()
        for name, (volume, mute) in sinks.items():
            (self.root / "sinks" / name).write_text(f"{volume} {mute}\n")
        self.program("pactl", PACTL.format(root=self.root))

    def sinks(self):
        return {f.name: tuple(f.read_text().split()) for f in (self.root / "sinks").iterdir()}

    def calls(self):
        """What the sound server was asked since the last time."""
        calls = self.root / "calls"
        said = calls.read_text().splitlines() if calls.exists() else []
        calls.unlink(missing_ok=True)
        return said

    def doctor(self, *devices, arch="aarch64", args=(), **env):
        """The doctor's lines by their subject, each (word, text)."""
        self.program("uname", f"echo {arch}")
        text = SUMMARY + "".join(DEVICE.format(index=i, type=t, name=n, id=d, driver=v)
                                 for i, (t, n, d, v) in enumerate(devices))
        (self.root / "summary").write_text(text)
        self.program("vulkaninfo", f"cat '{self.root}/summary'")
        out = subprocess.run([str(self.tools / "isim"), "doctor", *args], text=True, capture_output=True, timeout=60, env={
            "HOME": str(self.root / "home"), "PATH": f"{self.bin}:{os.environ['PATH']}",
            "XDG_RUNTIME_DIR": str(self.root), "ISIM_WORK": str(self.root / "work"), "ISIM_ANY_ARCH": "1", **env})
        noise = [line for line in out.stderr.splitlines() if not line.startswith("isim: no compiler server on ")]
        useless = "--fix" in args and "--lab" not in args
        self.assertEqual(noise, ["isim: doctor --fix changes nothing without --lab"] if useless else [])
        self.said = out.stdout
        self.problems = sum(line.startswith("FAIL ") for line in out.stdout.splitlines())
        self.assertEqual(out.returncode, 1 if self.problems else 0)
        found = {}
        for line in out.stdout.splitlines():
            word, _, rest = line.partition(" ")
            subject, colon, said = rest.strip().partition(": ")
            if colon:
                found[subject] = word, said
        self.assertIn("render nodes", found)  # it went on after the GPU
        return found

    def test_the_macs_own_driver_is_recognised_whatever_it_is_called(self):
        self.assertEqual(self.doctor(M3_PRO)["vulkan devices"], ("ok", "Apple M3 Pro (G15S B1) (Borealis)"))
        self.assertEqual(self.doctor(OLD_DRIVER)["vulkan devices"], ("ok", "Apple M1 (G13G B1) (Honeykrisp)"))
        renamed = (*M3_PRO[:3], "Another Name")
        self.assertEqual(self.doctor(LAVAPIPE, renamed, NVIDIA)["vulkan devices"], (
            "ok", "llvmpipe (LLVM 23.1.7, 128 bits) (llvmpipe), Apple M3 Pro (G15S B1) (Another Name), "
                  "NVIDIA GeForce RTX 5070 (NVIDIA)"))

    def test_a_software_driver_is_not_a_gpu(self):
        word, said = self.doctor(LAVAPIPE)["vulkan devices"]
        self.assertEqual(word, "warn")
        self.assertIn("software only: Metal runs on the CPU", said)
        # the device's type decides, not its name
        self.assertEqual(self.doctor(("CPU", *M3_PRO[1:]))["vulkan devices"][0], "warn")

    def test_another_gpu_is_not_the_macs(self):
        word, said = self.doctor(NVIDIA, LAVAPIPE)["vulkan devices"]
        self.assertEqual(word, "warn")
        self.assertIn("none is the Mac's own GPU", said)

    def test_no_device_fails_and_other_hosts_need_no_apple_gpu(self):
        self.assertEqual(self.doctor()["vulkan"], ("FAIL", "vulkaninfo finds no device"))
        self.assertEqual(self.doctor(NVIDIA, arch="x86_64")["vulkan devices"],
                         ("ok", "NVIDIA GeForce RTX 5070 (NVIDIA)"))

    def test_it_says_when_the_gpus_firmware_is_too_old_for_the_native_build(self):
        self.assertNotIn("gpu firmware", self.doctor(M3_PRO))
        self.says("g15s", 0, compute=3)
        for env in {}, {"ISIM_AGX_SOCKET": str(self.root / "none.sock")}:
            found = self.doctor(M3_PRO, **env)
            self.assertEqual(found["native build"], ("ok", "supports this GPU, G15S"))
            word, said = found["gpu firmware"]
            self.assertEqual(word, "warn")
            for part in ("macOS 27.2", "refuses most native shaders, for drawing too", "the default build works",
                         "sudo aurora-stub upgrade-stub --version beta"):
                self.assertIn(part, said)
        self.says("g15s", 0, compute=5)  # the driver did not answer the second time: nothing is known
        self.assertNotIn("gpu firmware", self.doctor(M3_PRO))
        self.says("g13g", 3, compute=3)  # the chip is the reason there, not the firmware
        self.assertNotIn("gpu firmware", self.doctor(OLD_DRIVER))

    def test_it_says_whether_the_native_build_supports_the_chip(self):
        self.assertEqual(self.doctor(M3_PRO)["native build"], ("ok", "supports this GPU, G15S"))
        self.says("g17p g16s untested", 0)  # an M4 Pro, which goes by the A18 Pro's name
        self.assertEqual(self.doctor(M3_PRO)["native build"],
                         ("warn", "runs this GPU, G16S, as G17P, but is not tested on it yet"))
        self.says("g15s g15c untested", 0)  # an M3 Max, which runs the code of an M3 Pro
        self.assertEqual(self.doctor(M3_PRO)["native build"],
                         ("warn", "runs this GPU, G15C, as G15S, but is not tested on it yet"))
        self.says("g15s g15c", 0)  # the same once it has been tested
        self.assertEqual(self.doctor(M3_PRO)["native build"], ("ok", "runs this GPU, G15C, as G15S"))
        self.says("g15g untested", 0)
        self.assertEqual(self.doctor(M3_PRO)["native build"],
                         ("warn", "supports this GPU, G15G, but is not tested on it yet"))
        self.says("g13g", 3)
        self.assertEqual(self.doctor(OLD_DRIVER)["native build"],
                         ("warn", "does not support this GPU, G13G: use the default build"))
        word, said = self.doctor(OLD_DRIVER, ISIM_AGX_SOCKET=str(self.root / "none.sock"))["native build"]
        self.assertEqual(word, "FAIL")
        self.assertIn("G13G: go back to the default build", said)
        self.says("", 4)
        self.assertNotIn("native build", self.doctor(NVIDIA, arch="x86_64"))
        self.says("cannot ask the GPU's driver (/dev/dri/renderD128: Permission denied)", 5, "stderr")
        word, said = self.doctor(M3_PRO)["native build"]
        self.assertEqual(word, "warn")
        self.assertIn("renderD128: Permission denied", said)
        self.chip.write_text("import no_such_module\n")  # a broken install is not an unsupported chip
        word, said = self.doctor(M3_PRO)["native build"]
        self.assertEqual((word, "support" in said), ("warn", False))

    def test_it_says_when_the_compilers_libraries_are_not_this_versions(self):
        tc, libraries = toolchain(self.root / "data", self.root / "isim")
        self.assertEqual(len(libraries), 2)
        env = {"ISIM_AGX_SOCKET": str(self.root / "none.sock"), "XDG_DATA_HOME": str(self.root / "data")}

        def said(**more):
            return self.doctor(M3_PRO, **env | more).get("compiler libraries")
        self.assertIsNone(said())  # as this version makes them
        command = f"(cd {self.root}/isim && tools/native/build.sh launcher && cli/x86sim dev setup metal --native)"
        for library in libraries:
            mark, text = tc / f"{library}.source", (tc / f"{library}.source").read_text()
            for change, what in ((lambda: mark.write_text("// older\n" + text), "from another isim version"),
                                 (mark.unlink, "from another isim version"),  # v15 and before left no mark
                                 ((tc / library).unlink, "missing")):
                change()
                word, line = said()
                self.assertEqual(word, "warn")
                self.assertIn(f"its helper libraries are {what}. To renew them: {command}, then restart", line)
            (tc / library).write_text("dylib")
            mark.write_text(text)
            self.assertIsNone(said())
        (self.root / "none.sock.toolchain").symlink_to(tc.with_name("metal-gone"))  # of a server that was killed
        self.assertIsNone(said())

    def test_only_a_toolchain_that_the_setup_can_renew_is_looked_at(self):
        tc, (library, _) = toolchain(self.root / "data", self.root / "isim")
        (tc / library).unlink()
        env = {"ISIM_AGX_SOCKET": str(self.root / "s"), "XDG_DATA_HOME": str(self.root / "data")}
        self.assertIn("compiler libraries", self.doctor(M3_PRO, **env))
        self.assertNotIn("compiler libraries", self.doctor(M3_PRO, XDG_DATA_HOME=env["XDG_DATA_HOME"]))  # not native
        names = self.root / "s.toolchain"  # the server's word on what it uses
        names.symlink_to(tc)
        self.assertIn("compiler libraries", self.doctor(M3_PRO, **env))
        names.unlink()
        names.symlink_to(self.root / "another/toolchain")  # a killed server's, and gone: it says nothing about ours
        self.assertIn("compiler libraries", self.doctor(M3_PRO, **env))
        (self.root / "another/toolchain").mkdir(parents=True)
        self.assertNotIn("compiler libraries", self.doctor(M3_PRO, **env))
        names.unlink()
        self.assertNotIn("compiler libraries", self.doctor(M3_PRO, **env | {"XDG_DATA_HOME": str(self.root / "none")}))
        shutil.rmtree(self.root / "isim/build")  # nothing to compare with
        self.assertNotIn("compiler libraries", self.doctor(M3_PRO, **env))

    def test_the_sound_is_the_users_own_business(self):
        sinks = {"alsa_output.speakers": ("70", "no"), "raop_sink.kitchen": ("50", "no")}
        self.sound(sinks)
        for args in (), ("--fix",), ("--du", "--fix"):
            self.assertNotIn("audio", self.doctor(M3_PRO, args=args))
            self.assertNotIn("sink", self.said)
            self.assertEqual(self.calls(), [])  # not even asked
            self.assertEqual(self.sinks(), sinks)

    def test_the_lab_wants_every_output_at_0_and_muted(self):
        quiet = {"alsa_output.speakers": ("0", "yes"), "hdmi": ("0", "yes")}
        self.sound(quiet)
        self.assertEqual(self.doctor(M3_PRO, args=("--lab",))["audio"], ("ok", "2 sink(s), all 0 % and muted"))
        others = self.problems
        for loud in ("70", "no"), ("0", "no"), ("70", "yes"):
            self.sound(quiet | {"hdmi": loud})
            word, said = self.doctor(M3_PRO, args=("--lab",))["audio"]
            self.assertEqual((word, self.problems), ("FAIL", others + 1))
            self.assertIn(f"hdmi is at {loud[0]}% (mute {loud[1]})", said)
            self.assertIn("isim doctor --lab --fix", said)
            self.assertEqual(self.sinks(), quiet | {"hdmi": loud})  # looked at, not changed
            self.doctor(M3_PRO, args=("--lab", "--fix"))
            self.assertEqual((self.problems, self.sinks()), (others, quiet))
            self.assertIn(f"warn  audio: muted hdmi (was {loud[0]}%, mute {loud[1]})", self.said)

    def test_the_lab_never_sets_another_machines_output(self):
        for name in "raop_sink.kitchen", "tunnel.other":
            self.sound({name: ("50", "no")})
            word, said = self.doctor(M3_PRO, args=("--lab", "--fix"))["audio"]
            self.assertEqual((word, self.sinks()), ("FAIL", {name: ("50", "no")}))
            self.assertIn("belongs to another machine", said)

    def test_the_lab_without_pactl(self):
        default = self.root / "default"
        self.program("wpctl", WPCTL.format(root=self.root))
        default.write_text("0.40 no\n")
        self.assertNotIn("audio", self.doctor(M3_PRO, args=("--fix",)))
        self.assertEqual((self.calls(), default.read_text()), ([], "0.40 no\n"))
        self.assertEqual(self.doctor(M3_PRO, args=("--lab",))["audio"][0], "FAIL")
        self.assertEqual(default.read_text(), "0.40 no\n")
        self.assertEqual(self.doctor(M3_PRO, args=("--lab", "--fix"))["audio"][0], "warn")
        self.assertEqual(default.read_text(), "0.00 yes\n")
        self.assertEqual(self.doctor(M3_PRO, args=("--lab",))["audio"][0], "ok")


if __name__ == "__main__":
    unittest.main()
