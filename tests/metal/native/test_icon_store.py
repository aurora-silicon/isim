"""The device's icon store follows the render stack (mkdev.py icons_fresh, build.sh render_id / boot), and the Darling
namespace holder does not pin its caller's cwd (darling-holder.sh --holder-body).

A device once kept a Safari icon that an older render stack had drawn as a plain blue circle; iconservicesagent keeps
GPU-drawn icons across boots, goldens and builds, so every later build showed the blue circle in both modes."""
from pathlib import Path
import importlib.util
import os
import shutil
import subprocess
import tempfile
import time
import unittest

ROOT = Path(__file__).resolve().parents[3]
MKDEV = ROOT / "tools/native/mkdev.py"
BUILD = ROOT / "tools/native/build.sh"
HOLDER = ROOT / "tools/native/darling-holder.sh"
GROUP = "Containers/Shared/SystemGroup/systemgroup.com.apple.lsd.iconscache/Library/Caches/com.apple.IconsCache"


def load():
    spec = importlib.util.spec_from_file_location("mkdev_icons", MKDEV)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def shell_function(path, name):
    """The text of a top-level shell function `name() {` ... `}`."""
    lines, out = Path(path).read_text().splitlines(), None
    for ln in lines:
        if out is None and ln == name + "() {":
            out = [ln]
        elif out is not None:
            out.append(ln)
            if ln == "}":
                return "\n".join(out) + "\n"
    raise AssertionError("no function %s in %s" % (name, path))


class IconsFreshTests(unittest.TestCase):
    def setUp(self):
        self.mod = load()
        self.tmp = tempfile.mkdtemp()
        self.data = os.path.join(self.tmp, "dev", "data")

    def tearDown(self):
        shutil.rmtree(self.tmp)

    def store(self, stamp=None):
        g = os.path.join(self.data, GROUP, "E7BC4339-0000")
        os.makedirs(os.path.join(g, "__METAL_CACHE__"))
        for rel in ("__cache_info__", "5a1f0c2e", "__METAL_CACHE__/libraries.list"):
            Path(g, rel).write_text("x")
        if stamp is not None:
            os.makedirs(os.path.join(self.data, "var/isim"), exist_ok=True)
            Path(self.data, self.mod.ICONS_STAMP).write_text(stamp + "\n")
        return g

    def stamp(self):
        return Path(self.data, self.mod.ICONS_STAMP).read_text().strip()

    def test_unstamped_store_goes(self):
        # a golden made before stamps (24C64-6bc8564fd65e was one) or a device seeded from one
        g = self.store()
        self.assertEqual(self.mod.icons_fresh(self.data, "kitA-native"), (False, 3, None))
        self.assertFalse(os.path.exists(os.path.dirname(g)))
        self.assertEqual(self.stamp(), "kitA-native")

    def test_same_stack_keeps_the_store(self):
        g = self.store("kitA-native")
        self.assertEqual(self.mod.icons_fresh(self.data, "kitA-native"), (True, 0, "kitA-native"))
        self.assertTrue(os.path.isfile(os.path.join(g, "5a1f0c2e")))

    def test_other_stack_or_mode_goes(self):
        self.store("kitA-native")
        self.assertEqual(self.mod.icons_fresh(self.data, "kitA-plain"), (False, 3, "kitA-native"))
        self.assertEqual(self.stamp(), "kitA-plain")

    def test_no_store_is_stamped(self):
        os.makedirs(self.data)
        self.assertEqual(self.mod.icons_fresh(self.data, "kitB-plain"), (False, 0, None))
        self.assertEqual(self.stamp(), "kitB-plain")

    def test_cli(self):
        self.store()
        dev = os.path.dirname(self.data)
        run = lambda: subprocess.run(["python3", "-B", str(MKDEV), "--icons", "kitC-native", dev],
                                     capture_output=True, text=True, check=True).stdout
        self.assertIn("unknown stack (no stamp), not kitC-native: dropped 3 files", run())
        self.assertIn("drawn by kitC-native, kept", run())

    def test_icd_library(self):
        js = Path(self.tmp, "kit", "overlay.json")
        js.parent.mkdir()
        js.write_text('{"file_format_version":"1.0.0","ICD":{"library_path":"./libvulkan_aurora.so"}}')
        self.assertEqual(self.mod.icd_library(str(js)), str(js.parent / "libvulkan_aurora.so"))
        js.write_text('{"ICD":{"library_path":"libvulkan_x.so"}}')   # a bare name: the loader's search path
        self.assertEqual(self.mod.icd_library(str(js)), "libvulkan_x.so")


class RenderIdTests(unittest.TestCase):
    """build.sh render_id: what decides whether the icon store stays."""

    def setUp(self):
        self.tmp = Path(tempfile.mkdtemp())
        self.x = self.tmp / "isim"
        for rel in ("host/simshim/arm64/compat/libsimshim.dylib", "host/metalhostd/arm64/metalhostd"):
            (self.x / rel).parent.mkdir(parents=True)
            (self.x / rel).write_text(rel)
        self.kit = self.tmp / "kit"
        self.kit.mkdir()
        (self.kit / "mtlvk").write_text("mtlvk 1")
        (self.kit / "libvulkan_aurora.so").write_text("driver 1")
        (self.kit / "overlay.json").write_text('{"ICD":{"library_path":"./libvulkan_aurora.so"}}')
        self.fn = shell_function(BUILD, "render_id")

    def tearDown(self):
        shutil.rmtree(self.tmp)

    def rid(self, **env):
        e = {k: v for k, v in os.environ.items() if k not in ("ISIM_RENDER_ID", "ISIM_AGX_ICD", "VK_DRIVER_FILES",
                                                              "VK_ICD_FILENAMES")}
        e.update(X=str(self.x), N=str(MKDEV.parent), MTLVK=str(self.kit / "mtlvk"), **env)
        script = 'set -euo pipefail\nmtlvk_bin() { echo "$MTLVK"; }\n' + self.fn + "render_id\n"
        return subprocess.run(["bash", "-c", script], env=e, capture_output=True, text=True, check=True).stdout.strip()

    def test_environment_cannot_name_the_stack(self):
        env = dict(VK_DRIVER_FILES=str(self.kit / "overlay.json"))
        self.assertEqual(self.rid(ISIM_RENDER_ID="0123456789abcdef-plain", **env), self.rid(**env))

    def test_mode_suffix(self):
        self.assertTrue(self.rid(VK_DRIVER_FILES=str(self.kit / "overlay.json")).endswith("-plain"))
        self.assertTrue(self.rid(ISIM_AGX_ICD=str(self.kit / "libvulkan_aurora.so")).endswith("-native"))

    def test_any_render_binary_changes_it(self):
        env = dict(VK_DRIVER_FILES=str(self.kit / "overlay.json"))
        a = self.rid(**env)
        self.assertEqual(a, self.rid(**env))
        (self.kit / "libvulkan_aurora.so").write_text("driver 2")   # reached only through overlay.json
        b = self.rid(**env)
        (self.kit / "mtlvk").write_text("mtlvk 2")
        c = self.rid(**env)
        (self.x / "host/simshim/arm64/compat/libsimshim.dylib").write_text("simshim 2")
        d = self.rid(**env)
        self.assertEqual(len({a, b, c, d}), 4)

    def test_boot_checks_icons_before_anything_runs(self):
        boot = shell_function(BUILD, "do_boot")
        i = boot.index('mkdev.py" --icons "$(render_id)"')
        self.assertLess(boot.index('"$W/bin/darling" shutdown'), i)   # the old container is gone
        self.assertLess(i, boot.index("start_mtlvk"))
        self.assertLess(i, boot.index("shell '/Volumes/SystemRoot$DEV/boot.sh'"))
        self.assertIn('\n\tpython3 "$N/mkdev.py" --icons "$(render_id)" "$DEV"\n', boot)   # unconditional
        for knob in ("ISIM_ICONS", "ISIM_RENDER_ID"):
            self.assertNotIn(knob, BUILD.read_text())


@unittest.skipUnless(shutil.which("unshare") and os.path.isdir("/opt")
                     and subprocess.run(["unshare", "-r", "-m", "true"], capture_output=True).returncode == 0,
                     "needs unprivileged user namespaces")
class HolderCwdTests(unittest.TestCase):
    def test_holder_does_not_pin_the_callers_cwd(self):
        tmp = Path(tempfile.mkdtemp())
        try:
            run, tree = tmp / "run-dir", tmp / "tree"
            run.mkdir(), tree.mkdir()
            pidf = tmp / "userns.pid"
            p = subprocess.Popen(["unshare", "-r", "-m", "bash", str(HOLDER), "--holder-body", str(tree), str(pidf)],
                                 cwd=run, stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
            try:
                for _ in range(100):
                    if pidf.exists() and pidf.read_text().strip():
                        break
                    time.sleep(0.05)
                pid = int(pidf.read_text())
                for _ in range(100):   # exec sleep
                    if Path("/proc/%d/cmdline" % pid).read_bytes().startswith(b"sleep\0"):
                        break
                    time.sleep(0.05)
                self.assertEqual(Path("/proc/%d/cmdline" % pid).read_bytes(), b"sleep\x002147483647\x00")
                self.assertEqual(os.readlink("/proc/%d/cwd" % pid), "/")
            finally:
                p.kill()
                p.wait()
        finally:
            shutil.rmtree(tmp)


if __name__ == "__main__":
    unittest.main()
