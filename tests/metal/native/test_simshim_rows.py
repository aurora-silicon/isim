"""libsimshim's gathering of a texture's rows (host/simshim/compat/simshim_rows.h): simshim_rows_test.c, built with the
host's C compiler and run here, so discover runs it: rows one replaceRegion: after another become one upload, and whatever
looks at a texture between two of them, on any thread, finds what it would have found without it. simshim_rows_driver_test.c does
the same with simshim_rows.c: which drivers it gathers with, and what it says. And simshim_rows.c's side of the order: every
message this process sends lets the gathered rows go first."""
import pathlib
import re
import shutil
import struct
import subprocess
import sys
import tempfile
import unittest

ROOT = pathlib.Path(__file__).resolve().parents[3]
SHIM = ROOT / "host/simshim/compat"
sys.path.insert(0, str(ROOT / "tests/metal/coverage"))
import machobjc  # noqa: E402

DRIVERS = sorted((pathlib.Path.home() / ".local/share/x86sim/runtimes").glob(
    "ios-27.3-*/RuntimeRoot/System/Library/PrivateFrameworks/MTLSimDriver.framework/MTLSimDriver"))


class SimshimRows(unittest.TestCase):
    @unittest.skipUnless(shutil.which("cc"), "no host C compiler")
    def test_simshim_rows(self):
        with tempfile.TemporaryDirectory() as d:
            self.run_c(d, "simshim_rows_test")

    @unittest.skipUnless(shutil.which("cc"), "no host C compiler")
    def test_simshim_rows_with_drivers(self):
        with tempfile.TemporaryDirectory() as d:
            for name in ("mach-o/dyld.h", "objc/message.h", "objc/runtime.h", "uuid/uuid.h", "xpc/xpc.h"):
                header = pathlib.Path(d, "apple", name)  # (the test has stand-ins for what they declare)
                header.parent.mkdir(parents=True, exist_ok=True)
                header.touch()
            self.run_c(d, "simshim_rows_driver_test", "-D_GNU_SOURCE", f"-I{d}/apple")

    def run_c(self, folder, name, *flags):
        exe = f"{folder}/{name}"
        subprocess.run(["cc", "-std=gnu11", "-O1", "-Wall", "-Werror", "-pthread", *flags, "-o", exe, SHIM / f"{name}.c"], check=True)
        r = subprocess.run([exe], capture_output=True, text=True, timeout=120)
        self.assertEqual(r.returncode, 0, r.stdout + r.stderr)
        self.assertEqual(r.stdout.strip().splitlines()[-1], f"{name}: PASS", r.stdout)

    def test_every_message_lets_the_rows_go_first(self):
        """MTLSimDriver's two ways to send are interposed; libsimshim's own sends on its connections are not (interposing
        leaves the interposing image alone), so each says so itself, right before it. But for simshim.c's
        question about a format: it is asked under a lock of its own, and its answer does not depend on a texture's rows."""
        rows = (SHIM / "simshim_rows.c").read_text()
        for name in ("xpc_connection_send_message", "xpc_connection_send_message_with_reply_sync"):
            self.assertRegex(rows, r"shim_rows_flush\(&rows\);\n\t(xpc_object_t answer = )?SHIM_REAL\(%s\)\(c, m\);" % name)
            self.assertRegex(rows, r"DYLD_INTERPOSE\(\w+, %s\)" % name)
        sends = 0
        for f in sorted(SHIM.glob("*.[cm]")):
            if f.name in ("simshim_rows.c", "simshim_rows_test.c", "simshim_rows_driver_test.c"):
                continue
            lines = f.read_text().splitlines()
            for i, line in enumerate(lines):
                if re.search(r"\bxpc_connection_send_message\w*\(", line) and not line.lstrip().startswith("//"):
                    if f.name == "simshim.c" and "_with_reply(c, m, shim_etc_queue, " in line:
                        continue
                    sends += 1
                    self.assertEqual(lines[i - 1].strip(), "shim_rows_before_message();", f"{f.name}:{i + 1}")
        self.assertGreaterEqual(sends, 4)

    def test_the_driver_is_known_by_its_own_file(self):
        """simshim.c wraps the same replaceRegion: for compressed textures, and before simshim_rows.c does: the image of the
        method's code is libsimshim, and no row would ever be gathered. So the image is the class's."""
        rows, shim = (SHIM / "simshim_rows.c").read_text(), (SHIM / "simshim.c").read_text()
        self.assertIn('"replaceRegion:mipmapLevel:slice:withBytes:bytesPerRow:bytesPerImage:" };', shim)
        load = shim[shim.index("static void* shim_metal_dlopen("):]
        self.assertLess(load.index("shim_etc_added(NULL, 0);"), load.index("shim_rows_load();"))
        self.assertIn("static const char* rows_driver(Class tex)", rows)
        self.assertIn("dladdr((const void*) tex, &at)", rows)
        self.assertEqual(re.findall(r"= rows_driver\(([^;]*)\);", rows), ["tex"])

    def test_the_first_row_is_looked_at(self):
        """The two interposed functions tell simshim_rows.h what the driver sends, and only an answer is one."""
        rows = (SHIM / "simshim_rows.c").read_text()
        self.assertIn("SHIM_REAL(xpc_connection_send_message)(c, m);\n\tshim_rows_saw(false);", rows)
        self.assertIn("answer = SHIM_REAL(xpc_connection_send_message_with_reply_sync)(c, m);\n"
                      "\tshim_rows_saw(answer && xpc_get_type(answer) == XPC_TYPE_DICTIONARY);", rows)
        self.assertEqual(re.findall(r"state, (SHIM_ROWS_\w+), __ATOMIC_RELEASE", rows), ["SHIM_ROWS_ASKED"])

    @unittest.skipUnless(DRIVERS, "no iOS 27.3 runtime installed")
    def test_the_installed_driver_was_read(self):
        """iOS 27.3's MTLSimDriver is one that simshim_rows.c knows, and sends with the two interposed functions only."""
        rows = (SHIM / "simshim_rows.c").read_text()
        table = rows[rows.index("drivers_read[][16] = {"):]
        table = table[:table.index("\n};")]
        known = [bytes(int(x, 16) for x in re.findall(r"0x(\w\w)", row)) for row in re.findall(r"\{ (0x[^}]*) \}", table)]
        self.assertTrue(known and all(len(k) == 16 for k in known), known)
        for path in DRIVERS:
            m = machobjc.MachO(path)
            off, ids = m.base + 32, []
            for _ in range(struct.unpack_from("<I", m.d, m.base + 16)[0]):
                cmd, size = struct.unpack_from("<II", m.d, off)
                if cmd == 0x1b:  # LC_UUID
                    ids.append(m.d[off + 8:off + 24])
                off += size
            self.assertEqual([i in known for i in ids], [True], f"{path}: {[i.hex() for i in ids]}")
            sends = {s for s in m.imports if re.match(r"_(mach_msg|dispatch_mach_|xpc_pipe_|xpc_\w*_send_(message|reply))", s)}
            self.assertEqual(sends, {"_xpc_connection_send_message", "_xpc_connection_send_message_with_reply_sync"}, path)


if __name__ == "__main__":
    unittest.main()
