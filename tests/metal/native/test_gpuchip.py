"""CPU tests of gpuchip.py and the compiler server's use of it: the kernel's answers for each chip, with no GPU."""
import contextlib
import ctypes
import errno
import io
import os
from pathlib import Path
from struct import pack_into, unpack, unpack_from
import subprocess
import sys
from tempfile import TemporaryDirectory
import unittest
import unittest.mock

from extract import CHIPS
import gpuchip
import oncc

# What the kernel reports for each GPU: generation, variant, chip id, USC generation and firmware interface, as Mesa's
# stand-in for the kernel driver and its tests have them (src/aurora/drm-shim, test-chip-admission.c).
REPORTS = {
    "M1": (13, "G", 0x8103, 2, 0),
    "M3": (15, "G", 0x8122, 3, 200),
    "M3 Pro": (15, "S", 0x6030, 3, 0),
    "M3 Max": (15, "C", 0x6031, 3, 0),
    "M4": (16, "G", 0x8132, 3, 200),
    "M4 Pro": (16, "S", 0x6040, 3, 200),
    "M4 Max": (16, "C", 0x6041, 3, 200),
    "A18 Pro": (17, "P", 0x8140, 3, 200),
    "M5": (17, "G", 0x8142, 3, 300),
    "M5 Pro": (17, "S", 0x6050, 3, 300),
    "M5 Max": (17, "C", 0x6050, 3, 300),
}
NAMES = {"M1": "g13g", "M3": "g15g", "M3 Pro": "g15s", "M3 Max": "g15s", "M4": "g16g", "M4 Pro": "g17p",
         "M4 Max": "g17p", "A18 Pro": "g17p", "M5": "g17g", "M5 Pro": "g17s", "M5 Max": "g17s"}


class Kernel:
    """Render nodes and the answers of their drivers: NODES is a list of (bus, driver, major version, report)."""

    def __init__(self, *nodes):
        self.nodes, self.opened, self.closed, self.denied, self.crashed = nodes, [], [], set(), False

    def patch(self):
        fake = unittest.mock.Mock(wraps=os, O_RDWR=os.O_RDWR, O_CLOEXEC=os.O_CLOEXEC)
        fake.path = os.path
        names = ["by-path", "card0", *(f"renderD{128 + i}" for i in range(len(self.nodes)))]
        fake.listdir.side_effect = lambda path: names
        fake.stat.side_effect = lambda path: unittest.mock.Mock(st_rdev=os.makedev(226, int(path[-3:])))
        fake.readlink.side_effect = lambda path: "../../../bus/" + self.nodes[int(path.split("/")[4][4:]) - 128][0]
        fake.open.side_effect = self.open
        fake.close.side_effect = self.closed.append
        ioctl = unittest.mock.Mock(ioctl=self.ioctl)
        return unittest.mock.patch.multiple(gpuchip, os=fake, fcntl=ioctl)

    def open(self, path, flags):
        node = int(path[-3:])
        if node in self.denied:
            raise PermissionError(errno.EACCES, "Permission denied", path)
        self.opened.append(node)
        return node

    def ioctl(self, fd, request, arg):
        _, driver, major, report = self.nodes[fd - 128]
        if request == gpuchip.VERSION:
            *_, size, text = unpack_from("3i4x2Q", arg)
            name = driver.encode()[:size]
            ctypes.memmove(text, name, len(name))
            pack_into("3i4xQ", arg, 0, major, 0, 0, len(driver))
            return
        generation, variant, chip_id, usc, hal, *spill = report
        spill = bool(spill and spill[0])
        if self.crashed:
            raise OSError(errno.ENODEV, "No such device")
        if driver == "aurora-agx":
            assert request == gpuchip.GET_INFO and len(arg) == request >> 16 & 0x3FFF
            if unpack_from("I", arg)[0]:
                raise OSError(errno.EINVAL, "Invalid argument")
            pack_into("8I", arg, 0, 680, 0, generation, ord(variant), 0x11, hal or 100, chip_id, 1)
            pack_into("Q", arg, 672, ~(1 << 14) & 2**64 - 1 | spill << 14)  # feat_compat: every bit but this one is set
        else:
            assert request == gpuchip.GET_PARAMS
            group, pad, pointer, size = unpack("IIQQ", arg)
            assert (group, pad) == (0, 0)
            reply = bytearray(616)
            features = ~(1 << 47) & 2**64 - 1 | spill << 47  # every bit but this one is set
            pack_into("Q4I", reply, 0, features, generation, ord(variant), 0x11, chip_id)
            pack_into("2I", reply, 592, usc, hal)
            ctypes.memmove(pointer, bytes(reply[:size]), min(size, len(reply)))


def mac(model, driver="aurora", major=1, spill=False):
    return "platform", driver, major, (*REPORTS[model], spill)


class GpuChipTests(unittest.TestCase):
    def test_every_chip_by_every_driver(self):
        for model, name in NAMES.items():
            for driver, major in (("aurora", 1), ("asahi", 0), ("aurora-agx", 3)):
                with self.subTest(model=model, driver=driver):
                    kernel = Kernel(mac(model, driver, major))
                    with kernel.patch():
                        self.assertEqual(gpuchip.machine(), name)
                    self.assertEqual(kernel.opened, kernel.closed)

    def test_m4_pro_and_max_are_g17p_only_on_the_a18_pros_firmware_interface(self):
        # agx_params_g17_runtime: the chip id, AGX3 shaders and HAL 200 together
        for changed in ({"hal": 0}, {"usc": 2}, {"chip_id": 0x6041}):
            gpu = gpuchip.Gpu(16, ord("S"), 0x6040, 3, 200)
            self.assertEqual(gpuchip.name(gpu), "g17p")
            self.assertEqual(gpuchip.name(gpu._replace(**changed)), "g16s")

    def test_only_the_max_goes_by_the_pros_name(self):
        # isim_target: Apple's compiler has no target for the M3 Max and the M5 Max. The other sizes keep their own name
        for generation, names in ((13, "gscd"), (14, "gscd"), (15, "gssd"), (16, "gscd"), (17, "gssd"), (18, "gscd")):
            for variant, letter in zip("GSCD", names):
                gpu = gpuchip.Gpu(generation, ord(variant), 0, 3, 0)
                self.assertEqual(gpuchip.name(gpu), f"g{generation}{letter}")
                self.assertEqual(gpuchip.hardware(gpu), f"g{generation}{variant.lower()}")

    def test_a_chip_nobody_knows_keeps_its_own_name(self):
        self.assertEqual(gpuchip.name(gpuchip.Gpu(18, ord("G"), 0x8152, 3, 300)), "g18g")
        self.assertEqual(gpuchip.name(gpuchip.Gpu(19, 0, 0, 0, 0)), "g19?")

    def test_no_apple_gpu(self):
        with Kernel().patch():
            self.assertIsNone(gpuchip.machine())
        with unittest.mock.patch.object(gpuchip, "DRI", "/nowhere"):
            self.assertIsNone(gpuchip.machine())
        # another system-on-chip's GPU is asked for its driver's name only
        with Kernel(("platform", "msm", 1, None)).patch():
            self.assertIsNone(gpuchip.machine())

    def test_an_external_gpu_is_not_opened(self):
        kernel = Kernel(("pci", "nvidia-drm", 0, None), mac("M4", "aurora-agx", 3))
        with kernel.patch():
            self.assertEqual(gpuchip.machine(), "g16g")
        self.assertEqual(kernel.opened, [129])

    def test_compute_needs_the_spill_launch_on_an_m3_only(self):
        # agx_dev_native_compute_preamble: the kernel reports it on the M3 generation, and later chips need no report
        def compute(*nodes):
            out = io.StringIO()
            with Kernel(*nodes).patch(), contextlib.redirect_stdout(out), contextlib.redirect_stderr(out):
                return gpuchip.main(["--compute"]), out.getvalue()
        for driver, major in (("aurora", 1), ("asahi", 0), ("aurora-agx", 3)):
            for model, name in NAMES.items():
                for spill in (False, True):
                    with self.subTest(model=model, driver=driver, spill=spill):
                        runs = name in CHIPS and (spill or not model.startswith("M3"))
                        self.assertEqual(compute(mac(model, driver, major, spill)), (0 if runs else 3, ""))
            with Kernel(mac("M3 Pro", driver, major)).patch():  # the chip is supported all the same
                self.assertEqual(gpuchip.machine(), "g15s")
        self.assertEqual(compute(), (4, ""))
        self.assertEqual(compute(mac("M3 Pro", "aurora-agx", 4))[0], 5)

    def test_a_driver_that_cannot_be_asked(self):
        kernel = Kernel(mac("M4"))
        kernel.denied.add(128)
        with kernel.patch(), self.assertRaisesRegex(gpuchip.Unreadable, r"/dev/dri/renderD128: Permission denied"):
            gpuchip.machine()
        kernel = Kernel(mac("M4"))
        kernel.crashed = True
        with kernel.patch(), self.assertRaisesRegex(gpuchip.Unreadable, r"/dev/dri/renderD128: No such device"):
            gpuchip.machine()
        self.assertEqual(kernel.closed, [128])
        with Kernel(mac("M4", "aurora-agx", 4)).patch(), self.assertRaisesRegex(gpuchip.Unreadable, "aurora-agx 4"):
            gpuchip.machine()

    def test_the_command_says_whether_the_chip_is_supported(self):
        for nodes, status, printed in (([mac("M3 Pro")], 0, "g15s\n"), ([mac("M1")], 3, "g13g\n"), ([], 4, ""),
                                       ([mac("M4", "aurora-agx", 4)], 5, ""),
                                       # the hardware's own name too, where the chip goes by another one
                                       ([mac("M4 Pro")], 0, "g17p g16s untested\n"),
                                       ([mac("M4 Max")], 0, "g17p g16c untested\n"),
                                       ([mac("M3 Max")], 0, "g15s g15c untested\n"),
                                       ([mac("M5 Max")], 0, "g17s g17c untested\n"),
                                       ([mac("A18 Pro")], 0, "g17p\n")):
            self.command(nodes, status, printed)

    def test_the_command_says_untested_only_of_a_supported_chip_that_has_run_nothing(self):
        for chips, status, printed in (({"g15s": 0}, 3, "g15g\n"), ({"g15g": 0}, 0, "g15g untested\n")):
            with unittest.mock.patch.dict(CHIPS, chips, clear=True):
                self.command([mac("M3")], status, printed)
        with unittest.mock.patch.object(gpuchip, "TESTED", {"g16s"}):
            self.command([mac("M4 Pro")], 0, "g17p g16s\n")

    def command(self, nodes, status, printed):
        out, err = io.StringIO(), io.StringIO()
        with Kernel(*nodes).patch(), contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
            self.assertEqual(gpuchip.main(), status)
        self.assertEqual(out.getvalue(), printed)
        self.assertEqual(err.getvalue().count("\n"), int(status == 5))


class ServeChipTests(unittest.TestCase):
    def ask(self, given, *nodes, chips=CHIPS, denied=()):
        kernel, err = Kernel(*nodes), io.StringIO()
        kernel.denied.update(denied)
        with kernel.patch(), contextlib.redirect_stderr(err):
            chip = oncc.serve_chip(given, chips)
        return chip, err.getvalue()

    def refused(self, *nodes, **more):
        with self.assertRaises(SystemExit) as stop:
            self.ask(None, *nodes, **more)
        self.assertNotIn("\n", stop.exception.code)
        return stop.exception.code

    def test_the_machines_chip_is_the_default(self):
        for model, name in NAMES.items():
            if name in CHIPS:
                self.assertEqual(self.ask(None, mac(model)), (name, ""))

    def test_a_chip_the_generator_does_not_support_stops_the_server(self):
        # with the names the generator has, whichever they are: a chip added there needs no change here
        self.assertEqual(self.refused(mac("M1")),
                         "oncc: the native compiler does not support this Mac's GPU, G13G: use the default build")
        self.assertIn("G15G", self.refused(mac("M3"), chips={"g15s": 0}))
        self.assertEqual(self.ask(None, mac("M3"), chips={"g15s": 0, "g15g": 0}), ("g15g", ""))

    def test_no_gpu_or_no_access_says_so_and_that_waiting_may_help(self):
        # a Mac that has just started: the driver is still loading, or the user has no access to the render node yet
        self.assertRegex(self.refused(), r"^oncc: no Apple GPU on this machine: .*try again in a moment.*--chip "
                         + r"\|".join(CHIPS))
        self.assertRegex(self.refused(mac("M4"), denied=[128]),
                         "renderD128: Permission denied.*try again in a moment")
        self.assertNotIn("again", self.refused(mac("M1")))  # waiting does not change the chip

    def test_a_given_chip_is_used_and_only_a_mismatch_is_said(self):
        self.assertEqual(self.ask("g15s", mac("M3 Pro")), ("g15s", ""))
        self.assertEqual(self.ask("g17s"), ("g17s", ""))  # a build host
        self.assertEqual(self.ask("g17s", mac("M4"), denied=[128]), ("g17s", ""))
        self.assertEqual(self.ask("g15s", mac("M3 Max")), ("g15s", ""))
        self.assertEqual(self.ask("g17s", mac("M4")), (
            "g17s", "oncc: warning: compiling for g17s as asked, but this machine's GPU is g16g\n"))

    def test_the_command_line(self):
        with TemporaryDirectory() as temp:
            root = Path(temp)
            (root / "tc").mkdir()
            (root / "gpuchip.py").write_text("class Unreadable(Exception): pass\ndef machine(): return 'g13g'\n")
            here = Path(oncc.__file__).resolve().parent
            (root / "extract.py").write_text((here / "extract.py").read_text())
            for given, status, said in (
                    ([], 1, "^oncc: the native compiler does not support this Mac's GPU, G13G: use the default "
                            "build\n$"),
                    (["--chip", "g99z"], 2, "error: unknown chip g99z\n$")):
                result = subprocess.run(
                    [sys.executable, "-B", oncc.__file__, "serve", str(root / "sock"), *given, "--toolchain",
                     str(root / "tc"), "--mesa", temp, "--darling", "false", "--tools", temp],
                    capture_output=True, text=True, timeout=60)
                self.assertEqual(result.returncode, status, result.stderr)
                self.assertRegex(result.stderr, said)
                self.assertFalse((root / "sock").exists())


if __name__ == "__main__":
    unittest.main()
