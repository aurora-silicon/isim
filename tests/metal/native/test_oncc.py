"""CPU tests of the on-device compiler worker: the socket protocol, cache and refusals, with no Darling or Apple tools."""
import contextlib
import errno
from hashlib import sha256
import io
import os
from pathlib import Path
import plistlib
import queue
import shutil
from struct import pack
import subprocess
import sys
from tempfile import TemporaryDirectory
import threading
import time
import types
import unittest
import unittest.mock
import warnings

import oncc
from oncc_bench import ask
import worker


class OnccTests(unittest.TestCase):
    def setUp(self):
        temp = TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name).resolve()
        os.chmod(self.root, 0o700)
        self.request = b"".join(pack("<I", len(v)) + v for v in (b"txt", b"state", b"vs", b"fs"))

    def test_backend_overlap_excludes_linker_and_unwinds_errors(self):
        activity = oncc.BackendActivity()
        process = unittest.mock.Mock()
        process.run.return_value = 0
        self.assertEqual(activity.run("metallib", process, "link", 5), 0)
        self.assertEqual(activity.peak, 0)

        # Three overlapping calls with one failed inner invocation. There
        # is only one interval with at least two active, from 10 to 40.
        def run(depth, timeout):
            if depth == 3:
                raise oncc.Temporary("stopped")
            return activity.run("applegpu-nt", process, depth + 1, timeout)

        process.run.side_effect = run
        with unittest.mock.patch.object(time, "monotonic_ns", side_effect=[10, 40]):
            with self.assertRaises(oncc.Temporary):
                activity.run("applegpu-nt", process, 1, 5)
        self.assertEqual(activity.active, 0)
        self.assertEqual(activity.summary(), {"applegpu-nt peak": 3, "applegpu-nt overlap ns": 30})

    def test_backend_calls_can_overlap(self):
        from concurrent.futures import ThreadPoolExecutor
        activity = oncc.BackendActivity()
        both = threading.Barrier(2, timeout=3)
        process = unittest.mock.Mock()
        process.run.side_effect = lambda command, timeout: both.wait()
        with ThreadPoolExecutor(2) as pool:
            calls = [pool.submit(activity.run, "applegpu-nt", process, name, 5) for name in ("a", "b")]
            self.assertEqual(sorted(f.result() for f in calls), [0, 1])
        self.assertEqual(activity.peak, 2)
        self.assertEqual(activity.active, 0)
        self.assertGreater(activity.overlap_ns, 0)

    def test_dview_keeps_the_tool_name(self):
        (self.root / "tc/bin").mkdir(parents=True)
        (self.root / "tc/bin/air-lld").write_bytes(b"")
        (self.root / "tc/bin/metallib").symlink_to("air-lld")
        (self.root / "link").symlink_to(self.root / "tc")
        # air-lld acts as metallib only when run by that name: the last component is never resolved
        self.assertEqual(oncc.dview(self.root / "link/bin/metallib"),
                         f"/Volumes/SystemRoot{self.root}/tc/bin/metallib")

    def test_cache_is_private_salted_and_checked(self):
        cache = oncc.Cache(self.root / "cache", "a" * 16)
        key, data = sha256(b"k").digest(), b"AGX1reply"
        self.assertIsNone(cache.get(key))
        cache.put(key, data)
        self.assertEqual(cache.get(key), data)
        self.assertIsNone(oncc.Cache(self.root / "cache", "b" * 16).get(key))
        entry = cache.dir / key.hex()
        entry.write_bytes(entry.read_bytes() + b"x")
        with self.assertRaises(ValueError):
            cache.get(key)
        for damaged in (b"", b"short", entry.read_bytes()[:-2]):  # a partial entry is damaged too
            entry.write_bytes(damaged)
            self.assertRaises(ValueError, cache.get, key)
        cache.put(key, data)
        self.assertEqual(cache.get(key), data)
        shared = self.root / "shared"
        shared.mkdir(mode=0o755)
        os.chmod(shared, 0o755)
        with self.assertRaises(SystemExit):
            oncc.Cache(shared, "c" * 16)

    def test_rest_stops_the_container_and_the_next_compile_starts_it(self):
        tc = self.root / "tc"
        (tc / "bin").mkdir(parents=True)
        for name in ("libmetalshim.dylib", "bin/metallib", "bin/applegpu-nt"):
            (tc / name).write_bytes(b"")
        events = []

        class Shell:
            hung = False

            def __init__(self, darling, env, **_):
                self.up = True
                events.append("shell")

            def run(self, command, timeout):
                events.append("version" if command.endswith("--version") else "tool")
                return 0

            def alive(self):
                return self.up

            def close(self):
                self.up = False

        log = self.root / "darling.log"
        darling = [sys.executable, "-c", f"import sys; open({str(log)!r}, 'a').write(sys.argv[1] + '\\n')"]
        real, oncc.Shell = oncc.Shell, Shell
        self.addCleanup(setattr, oncc, "Shell", real)
        pool = oncc.Darling(darling, tc, 2, 5)
        pool.warm()
        self.assertTrue(pool.up)
        self.assertEqual(events, ["shell", "version", "version", "shell", "version"])
        pool.rest()
        self.assertFalse(pool.up)
        self.assertEqual(log.read_text(), "shutdown\n")
        events.clear()
        pool.tool(self.root, "metallib", "-o", "x")
        # the first shell after a rest starts the container alone, then runs the tool
        self.assertEqual(events, ["shell", "version", "tool"])
        self.assertTrue(pool.up)
        pool.close()

    def test_a_tool_that_lost_its_name_is_retried_and_a_bad_input_refused(self):
        tc = self.root / "tc"
        (tc / "bin").mkdir(parents=True)
        for name in ("libmetalshim.dylib", "bin/metallib", "bin/applegpu-nt"):
            (tc / name).write_bytes(b"")
        pool = oncc.Darling([sys.executable, "-c", ""], tc, 1, 5)
        self.addCleanup(pool.close)
        for said, kind in (("Cannot detect flavor -- invoke air-lld or metallib instead", oncc.Temporary),
                           ("error: unable to open output file 'a.air': 'No space left on device'", oncc.Temporary),
                           ("error: undefined symbol", ValueError),
                           # its words go to a file beside its output: a folder without any room takes neither
                           ("", oncc.Temporary), (None, oncc.Temporary)):
            words = self.root / ".metallib.err"
            words.unlink(missing_ok=True)
            if said is not None:
                words.write_text(said)
            with (self.subTest(said=said),
                  unittest.mock.patch.object(pool, "shell", unittest.mock.MagicMock()),
                  unittest.mock.patch.object(pool.backend, "run", return_value=1),
                  self.assertRaisesRegex(kind, said or r"metallib failed \(1\) and did not say why")):
                pool.run_tool(self.root, "metallib", "-o", "x")

    def test_metal_front_end_runs_where_the_toolchain_has_it(self):
        # tile.py compile_vertex runs `metal` (Apple's front end) through the server: a toolchain with bin/metal
        # offers it; one without refuses it by name, as any tool it lacks
        events = []

        class Shell:
            hung = False

            def __init__(self, darling, env, **_):
                self.up = True

            def run(self, command, timeout):
                events.append(command.split(" exec ")[-1].split()[0])
                return 0

            def alive(self):
                return self.up

            def close(self):
                self.up = False

        real, oncc.Shell = oncc.Shell, Shell
        self.addCleanup(setattr, oncc, "Shell", real)
        darling = [sys.executable, "-c", "pass"]
        for have in (False, True):
            tc = self.root / f"tc-{have}"
            (tc / "bin").mkdir(parents=True)
            for name in ("libmetalshim.dylib", "bin/metallib", "bin/applegpu-nt") + (("bin/metal",) if have else ()):
                (tc / name).write_bytes(b"")
            pool = oncc.Darling(darling, tc, 1, 5, park=False)
            events.clear()
            if have:
                pool.tool(self.root, "metal", "-c", "tile-vertex.metal", "-o", "tile-vertex.air")
                self.assertTrue(events[-1].endswith("/bin/metal"), events)
                archive = self.root / "lib.rtlib"
                with unittest.mock.patch.object(Shell, "run", return_value=0) as run:
                    pool.tool(self.root, "metal", "-target", "t", "a.air", str(archive), "-o", "b")
                    self.assertIn(f" a.air {oncc.dview(archive)} -o b", run.call_args.args[0])
            else:
                with self.assertRaisesRegex(ValueError, "^unknown tool metal$"):
                    pool.tool(self.root, "metal", "-c", "tile-vertex.metal", "-o", "tile-vertex.air")
            pool.close()

    def test_a_repeated_front_end_run_is_answered_from_memory(self):
        runs = []

        def run(pool, directory, *args):
            runs.append(args)
            if (directory / "in").read_text() == "bad":
                raise ValueError("no")
            (directory / args[-1]).write_bytes(b"%d " % len(runs) + (directory / "in").read_bytes())

        tc = self.root / "tc-kept"
        (tc / "bin").mkdir(parents=True)
        for name in ("libmetalshim.dylib", "bin/metallib", "bin/applegpu-nt", "bin/metal"):
            (tc / name).write_bytes(b"")
        pool = oncc.Darling([sys.executable, "-c", "pass"], tc, 1, 5, park=False)
        self.addCleanup(pool.close)
        dirs = [self.root / f"request{i}" for i in range(3)]
        for d in dirs:
            d.mkdir()
            (d / "in").write_text("source")

        def tool(i, *args):
            (dirs[i] / args[-1]).unlink(missing_ok=True)
            pool.tool(dirs[i], *args)
            return (dirs[i] / args[-1]).read_bytes()

        with unittest.mock.patch.object(oncc.Darling, "run_tool", run):
            self.assertEqual(tool(0, "metal", "-c", "in", "-o", "a"), b"1 source")
            self.assertEqual(tool(1, "metal", "-c", "in", "-o", "a"), b"1 source")  # another request, the same run
            self.assertEqual(len(runs), 1)
            # another option, tool, output name or input content is another run
            self.assertEqual(tool(1, "metal", "-S", "in", "-o", "a"), b"2 source")
            self.assertEqual(tool(1, "metallib", "in", "-o", "a"), b"3 source")
            self.assertEqual(tool(1, "metal", "-c", "in", "-o", "b"), b"4 source")
            (dirs[2] / "in").write_text("other")
            self.assertEqual(tool(2, "metal", "-c", "in", "-o", "a"), b"5 other")
            # never kept: the compiler's own runs, one with a host path, and a refusal
            for args in (("applegpu-nt", "in", "-o", "c"), ("metal", "in", "/lib.rtlib", "-o", "d")):
                before = len(runs)
                tool(0, *args), tool(0, *args)
                self.assertEqual(len(runs), before + 2, args)
            (dirs[2] / "in").write_text("bad")
            for _ in range(2):
                before = len(runs)
                self.assertRaises(ValueError, tool, 2, "metal", "-c", "in", "-o", "a")
                self.assertEqual(len(runs), before + 1)
            # nor one that reads a file its arguments don't name, by an option or an include
            (dirs[2] / "in").write_text("other")
            for option in ("-I.", "-include", "@args"):
                before = len(runs)
                tool(2, "metal", option, "in", "-o", "a"), tool(2, "metal", option, "in", "-o", "a")
                self.assertEqual(len(runs), before + 2, option)
            for source, more in (('#include "x.h"', 2), ("# import NAME", 2), ('__has_include("x.h")', 2),
                                 ("#include <metal_stdlib>", 1)):
                (dirs[2] / "in").write_text(source)
                before = len(runs)
                tool(2, "metal", "-c", "in", "-o", "a"), tool(2, "metal", "-c", "in", "-o", "a")
                self.assertEqual(len(runs), before + more, source)
            # an output that was there before the run may not be its own
            before = len(runs)
            (dirs[2] / "in").write_text("stale")
            (dirs[2] / "a").write_bytes(b"old")
            pool.tool(dirs[2], "metal", "-c", "in", "-o", "a")
            self.assertEqual(len(runs), before + 1)
            tool(2, "metal", "-c", "in", "-o", "a")
            self.assertEqual(len(runs), before + 2)
            # a changed tool runs again
            (tc / "bin/metal").write_bytes(b"new")
            tool(2, "metal", "-c", "in", "-o", "a")
            self.assertEqual(len(runs), before + 3)
            # bounded, and a large output is not kept
            for i in range(oncc.KEEP + 4):
                (dirs[2] / "in").write_text(str(i))
                tool(2, "metal", "-c", "in", "-o", "a")
            self.assertEqual(len(pool.kept), oncc.KEEP)
            (dirs[2] / "in").write_text("x" * oncc.KEEP_BYTES)
            before = len(runs)
            tool(2, "metal", "-c", "in", "-o", "a"), tool(2, "metal", "-c", "in", "-o", "a")
            self.assertEqual(len(runs), before + 2)
            # where only new processes may run a tool, what a fork may have written is not taken, and is replaced
            (dirs[2] / "in").write_text("again")
            first = tool(2, "metallib", "in", "-o", "a")
            with oncc.new_processes():
                second = tool(2, "metallib", "in", "-o", "a")
            self.assertNotEqual(first, second)
            self.assertEqual(tool(2, "metallib", "in", "-o", "a"), second)

    def test_the_cache_is_bounded_over_every_version(self):
        root, keys = self.root / "cache", [sha256(b"%d" % i).digest() for i in range(12)]
        old = oncc.Cache(root, "a" * 16, 8 * 4096)
        for i in range(4):
            old.put(keys[i], b"reply")
            os.utime(old.dir / keys[i].hex(), (1000 + i, 1000 + i))
        (root / "history").mkdir()
        (root / "history" / "accept").write_bytes(b"x" * 40000)  # not a reply
        self.assertEqual(old.get(keys[0]), b"reply")  # a hit renews the entry's time
        new = oncc.Cache(root, "b" * 16, 8 * 4096)
        for i in range(4, 12):
            new.put(keys[i], b"reply")
        left = [i for i in range(12) if (old.dir / keys[i].hex()).exists() or (new.dir / keys[i].hex()).exists()]
        self.assertLessEqual(len(left), 8)
        self.assertNotIn(1, left)
        self.assertIn(11, left)
        self.assertTrue((root / "history" / "accept").exists())

    def test_a_reply_that_cannot_be_cached_is_still_the_answer(self):
        compiler = object.__new__(oncc.Compiler)
        compiler.chip, compiler.lock, compiler.pending = "g15s", threading.Lock(), {}
        compiler.stats = dict.fromkeys(("requests", "cached", "compiled", "joined", "refused"), 0)
        compiler.forget()
        compiler.cache = oncc.Cache(self.root / "cache", "a" * 16)
        compiler.build = lambda request, digest: b"AGX1" + digest + b"reply"
        with unittest.mock.patch.object(compiler.cache, "put", side_effect=OSError(28, "No space left on device")):
            self.assertTrue(compiler.answer(b"request").endswith(b"reply"))
        self.assertEqual((compiler.stats["compiled"], compiler.refusals), (1, {}))

    def test_version_is_by_content(self):
        tools, mesa, tc, cache = (self.root / n for n in ("tools", "mesa", "tc", "cache"))
        for d in (tools, mesa, tc / "bin", tc / "lib/applegpu-nt"):
            d.mkdir(parents=True)
        names = ("asset.json", "bin/air-nt", "bin/air-lld", "lib/libapplegpu-nt.dylib", "lib/libMTLPasses.dylib",
                 "libmetalshim.dylib", "liboncczygote.dylib", "lib/applegpu-nt/a.metallib")
        for name in names:
            (tc / name).write_bytes(name.encode())

        def version():
            return oncc.version(tools, mesa, tc, "g15s", oncc.Contents(cache))
        first = version()
        with unittest.mock.patch.object(oncc.hashlib, "file_digest", side_effect=AssertionError("read again")):
            self.assertEqual(version(), first)
        for name in names:  # installed again: the same bytes in new files
            (tc / name).unlink()
            (tc / name).write_bytes(name.encode())
            os.utime(tc / name, (1, 1))
        self.assertEqual(version(), first)
        (cache / "contents").write_text("damaged")
        self.assertEqual(version(), first)
        for name in names:  # other bytes of the same size and time
            (tc / name).write_bytes(name.encode()[::-1])
            os.utime(tc / name, (1, 1))
            self.assertNotEqual(version(), first, name)
            (tc / name).write_bytes(name.encode())
        self.assertEqual(version(), first)

    def test_the_large_files_are_read_after_the_start(self):
        tools, mesa, tc, root = (self.root / n for n in ("tools", "mesa", "tc", "cache"))
        for d in (tools, mesa, tc / "bin", tc / "lib/applegpu-nt"):
            d.mkdir(parents=True)
        names = ["asset.json", "bin/air-nt", "bin/air-lld", "lib/libapplegpu-nt.dylib", "lib/libMTLPasses.dylib",
                 "libmetalshim.dylib", *(f"lib/applegpu-nt/{i}.metallib" for i in range(9))]
        for name in names:
            (tc / name).write_bytes(name.encode())
        go, digest = threading.Event(), oncc.Contents.digest

        def slow(contents, path):
            self.assertTrue(go.wait(10))
            return digest(contents, path)
        with unittest.mock.patch.object(oncc.Contents, "digest", slow):
            read, salt = oncc.version_later(tools, mesa, tc, "g15s", oncc.Contents(root)), oncc.Future()
            compiler = oncc.Compiler.__new__(oncc.Compiler)
            compiler.cache = cache = oncc.Cache(root, salt)
            naming = threading.Thread(target=compiler.name_cache, args=(read, salt))
            naming.start()
            got = []
            asking = threading.Thread(target=lambda: got.append((cache.get(b"k" * 32), cache.put(b"k" * 32, b"reply"),
                                                                 cache.get(b"k" * 32))))
            asking.start()  # a request that comes before the version is known waits for it
            asking.join(0.1)
            self.assertEqual((asking.is_alive(), got), (True, []))
            go.set()
            asking.join(10)
            naming.join(10)
        self.assertEqual(got, [(None, None, b"reply")])
        # the name is the one that reading everything first gives, and the entry is found under it
        name = oncc.version(tools, mesa, tc, "g15s")
        self.assertEqual(oncc.Cache(root, name).get(b"k" * 32), b"reply")
        (tc / names[-1]).unlink()
        (tc / "bin/air-nt").unlink()
        with self.assertRaises(FileNotFoundError):  # a toolchain with a file missing does not start
            oncc.version_later(tools, mesa, tc, "g15s")

    def test_without_a_version_nothing_is_kept(self):
        compiler, salt = oncc.Compiler.__new__(oncc.Compiler), oncc.Future()
        compiler.cache = oncc.Cache(self.root / "cache", salt)

        def read():
            raise PermissionError("no")
        with contextlib.redirect_stderr(io.StringIO()) as said:
            compiler.name_cache(read, salt)
        self.assertIn("no cache version: PermissionError", said.getvalue())
        # answer() compiles after the first and logs the second
        self.assertRaises(ValueError, compiler.cache.get, b"k" * 32)
        self.assertRaises(OSError, compiler.cache.put, b"k" * 32, b"reply")

    def test_version_covers_the_front_end(self):
        tools, mesa, tc = self.root / "tools", self.root / "mesa", self.root / "tc"
        for d in (tools, mesa, tc / "bin", tc / "lib/metalfe"):
            d.mkdir(parents=True)
        for name in ("asset.json", "bin/air-nt", "bin/air-lld", "lib/libapplegpu-nt.dylib", "lib/libMTLPasses.dylib",
                     "libmetalshim.dylib"):
            (tc / name).write_bytes(b"")
        (tools / "meshcull.py").write_text("one")
        before = oncc.version(tools, mesa, tc, "g16g")
        (tc / "bin/metal").write_bytes(b"front end")
        (tc / "lib/metalfe/libmetal.dylib").write_bytes(b"its library")
        with_metal = oncc.version(tools, mesa, tc, "g16g")
        (tools / "meshcull.py").write_text("two")
        self.assertEqual(len({before, with_metal, oncc.version(tools, mesa, tc, "g16g")}), 3)


    def test_version_covers_runtime_archives(self):
        import runtimelib
        tc = self.root / "tc"
        for name in ("asset.json", "bin/air-nt", "bin/air-lld", "lib/libapplegpu-nt.dylib",
                     "lib/libMTLPasses.dylib", "libmetalshim.dylib"):
            (tc / name).parent.mkdir(parents=True, exist_ok=True)
            (tc / name).touch()
        root = self.root / "RuntimeRoot"
        plist = root / runtimelib.VERSION_PLIST
        plist.parent.mkdir(parents=True)
        plist.touch()
        lib = root / "System/Library/Frameworks/Example.framework/Resources/lib.rtlib"
        lib.parent.mkdir(parents=True)
        with unittest.mock.patch.dict(os.environ, {"ISIM_RUNTIME_ROOT": str(root)}):
            def version():
                return oncc.version(self.root, self.root, tc, "g15s")
            missing = version()
            lib.write_bytes(b"old")
            old = version()
            lib.write_bytes(b"new implementation")
            self.assertEqual(len({missing, old, version()}), 3)

    def fake_darling(self):
        """A toolchain and a fake `darling` (and its log) for Darling: see test_tools_park_once_and_fork_per_request."""
        tc = self.root / "tc"
        (tc / "bin").mkdir(parents=True)
        for name in ("libmetalshim.dylib", "liboncczygote.dylib", "bin/metallib", "bin/applegpu-nt"):
            (tc / name).write_bytes(b"")
        log = self.root / "darling.log"
        # `darling shell /bin/bash --noprofile --norc -c CMD` with a fake tool: a parked one writes the output of its
        # run ahead, answers "rc -1", then writes its output in each request directory; a shell answers every line.
        fake = self.root / "darling.py"
        fake.write_text(f"ROOT = {str(self.root) + os.sep!r}\n" + r"""
import os, shlex, subprocess, sys, time
log = open(sys.argv[1], "a")
if sys.argv[2] == "shutdown":
    log.write("shutdown\n")
    sys.exit(0)
# as Darling's first boot of a missing prefix (only this test's own): it is set up, and launchctl opens its job
# overrides database with O_CREAT
prefix = os.environ.get("DPREFIX", "")
def told(name):  # what a test wrote for this fake: how a run ahead ends, a tool's exit status in a fork, or in a new process
    try:
        return open(os.path.join(ROOT, "told-" + name)).read()
    except FileNotFoundError:
        return ""
if prefix.startswith(ROOT) and not os.path.exists(prefix):
    os.makedirs(os.path.join(prefix, "private/var/db/launchd.db/com.apple.launchd"))
    open(os.path.join(prefix, "private/var/db/launchd.db/com.apple.launchd/overrides.plist"), "w").close()
cmd = sys.argv[-1]
if "ONCC_ZYGOTE_PARK=" in cmd:
    setup, tool = cmd.split(" exec ", 1)
    env = dict(w.split("=", 1) for w in shlex.split(setup.split("&&", 1)[1]) if "=" in w)
    words = shlex.split(tool)
    ahead, mode = env.get("ONCC_ZYGOTE_WARM", "").replace("/Volumes/SystemRoot", "", 1), told("ahead")
    log.write(f"park {os.path.basename(words[0])} {env['ONCC_ZYGOTE_PARK']} {env['ONCC_ZYGOTE_ERR']}{' warm' * bool(ahead)}\n")
    log.flush()
    if ahead and mode == "exits":
        sys.exit(254)
    if ahead and mode != "writes nothing":
        script, library = (open(os.path.join(ahead, n), "rb").read() for n in env["ONCC_ZYGOTE_PARK"].split(":"))
        assert b'"compute_function":"k"' in script and library.startswith(b"forked \xde\xc0\x17\x0b"), (script, library)
        open(os.path.join(ahead, words[words.index("-o") + 1]), "wb").write(b"object")
    print("rc -1", flush=True)
    for line in sys.stdin:
        where = line.rstrip("\n").replace("/Volumes/SystemRoot", "", 1)
        data = b"".join(open(os.path.join(where, n), "rb").read() for n in env["ONCC_ZYGOTE_PARK"].split(":"))
        open(os.path.join(where, words[words.index("-o") + 1]), "wb").write(b"forked " + data)
        log.write(f"fork {os.path.basename(where).split('.')[0]}\n")
        log.flush()
        rc = told(os.path.basename(words[0])) or "0"
        if rc == "hangs":  # in the container: out of reach of a signal to this process, whose pipes it has too
            subprocess.Popen([sys.executable, "-c", "import sys; sys.stdin.read(); open(sys.argv[1], 'a').write('ended\\n')",
                              sys.argv[1]], start_new_session=True)
            time.sleep(600)
        if rc == "1":
            open(os.path.join(where, env["ONCC_ZYGOTE_ERR"]), "w").write("error: no fork likes it")
        print("rc " + rc, flush=True)
else:
    for line in sys.stdin:
        rc = 0
        if line.startswith("[ -f /Volumes/SystemRoot/"):
            rc = int(not os.path.isfile(shlex.split(line)[2].replace("/Volumes/SystemRoot", "", 1)))
        else:
            tool = not line.rstrip().endswith("--version")
            log.write("spawn\n" if tool else "version\n")
            log.flush()
            if tool and (rc := int(told("new") or 0)):
                open(shlex.split(line)[-1].replace("2>/Volumes/SystemRoot", "", 1), "w").write("error: no tool likes it")
            elif tool and told("bad"):  # a linker that writes a library, and a compiler that does not take the one told
                words = [w.replace("/Volumes/SystemRoot", "", 1) for w in shlex.split(line)]
                output = os.path.join(words[1], "pipeline.metallib")
                if os.path.basename(words[words.index("exec") + 1]) == "metallib":
                    open(output, "w").write("linked")
                elif open(output).read() == told("bad"):
                    rc = 1
                    open(words[-1][2:], "w").write("error: bad library")
        print(f"rc {rc}", flush=True)
""")
        return tc, fake, log

    def test_tools_park_once_and_fork_per_request(self):
        tc, fake, log = self.fake_darling()
        pool = oncc.Darling([sys.executable, str(fake), str(log)], tc, 2, 10, self.root / "work", park=True)
        self.addCleanup(pool.close)
        (self.root / "work").mkdir(mode=0o700)
        dirs = []
        for name in ("a", "b"):
            d = self.root / name
            d.mkdir()
            (d / "pipeline.mtlp-json").write_bytes(b"script-" + name.encode())
            (d / "pipeline.metallib").write_bytes(b"lib")
            dirs.append(d)
        for d in dirs:
            pool.tool(d, "applegpu-nt", "-N", "pipeline.mtlp-json", "pipeline.metallib", "-o", "out.gpubin")
        self.assertEqual(pool.backend.summary(), {"applegpu-nt peak": 1, "applegpu-nt overlap ns": 0})
        # nothing to park at: a new process in a shell
        pool.tool(self.root, "metallib", "-o", "x")
        self.assertEqual((dirs[0] / "out.gpubin").read_bytes(), b"forked script-alib")
        self.assertEqual((dirs[1] / "out.gpubin").read_bytes(), b"forked script-blib")
        # applegpu-nt compiles an empty kernel before it parks, in a library this toolchain's metallib makes once
        self.assertEqual(log.read_text().splitlines(), [
            "version", "park metallib compute.air .metallib.err", "fork warm",
            "park applegpu-nt pipeline.mtlp-json:pipeline.metallib .applegpu-nt.err warm",
            "fork a", "fork b", "spawn"])
        self.assertEqual([p.name for p in (self.root / "work/parked").iterdir()], ["tmp"])
        pool.rest()
        pool.tool(dirs[0], "applegpu-nt", "-N", "pipeline.mtlp-json", "pipeline.metallib", "-o", "out.gpubin")
        # a rest stops the parked tool with the container; the next request parks it again
        self.assertEqual(log.read_text().splitlines()[7:], [
            "shutdown", "version", "park applegpu-nt pipeline.mtlp-json:pipeline.metallib .applegpu-nt.err warm",
            "fork a"])

    def forking(self):
        """A pool with fake tools: (pool, its log as a function, a compile in a directory of that name)."""
        tc, fake, log = self.fake_darling()
        (self.root / "work").mkdir(mode=0o700)
        pool = oncc.Darling([sys.executable, str(fake), str(log)], tc, 2, 10, self.root / "work", park=True)
        self.addCleanup(pool.close)

        def compile_in(name):
            d = self.root / name
            d.mkdir()
            (d / "pipeline.mtlp-json").write_bytes(b"script")
            (d / "pipeline.metallib").write_bytes(b"lib")
            pool.tool(d, "applegpu-nt", "-N", "pipeline.mtlp-json", "pipeline.metallib", "-o", "out.gpubin")
            return (d / "out.gpubin").read_bytes() if (d / "out.gpubin").exists() else None

        return pool, lambda: log.read_text().splitlines(), compile_in

    def test_a_tool_that_cannot_compile_ahead_parks_without(self):
        parks = "park applegpu-nt pipeline.mtlp-json:pipeline.metallib .applegpu-nt.err"
        for name, answer, warm in (("ahead", "exits", [parks + " warm"]), ("ahead", "writes nothing", [parks + " warm"]),
                                   ("metallib", "1", [])):
            with self.subTest(name=name, answer=answer), TemporaryDirectory(dir=self.root) as root, \
                    unittest.mock.patch.object(self, "root", Path(root)):
                (self.root / f"told-{name}").write_text(answer)
                pool, log, compile_in = self.forking()
                self.assertEqual(compile_in("a"), b"forked scriptlib")
                lines = ["version", "park metallib compute.air .metallib.err", "fork warm", *warm, parks, "fork a"]
                self.assertEqual(log(), lines)
                pool.unpark()  # it is not tried again for the next tool that parks
                self.assertEqual(compile_in("b"), b"forked scriptlib")
                lines += [parks, "fork b"]
                self.assertEqual(log(), lines)
                with unittest.mock.patch.object(oncc, "WARM_AGAIN", 0):  # but once more after a while
                    pool.unpark()
                    self.assertEqual(compile_in("c"), b"forked scriptlib")
                    lines += [*(warm or ["park metallib compute.air .metallib.err", "fork warm"]), parks, "fork c"]
                    self.assertEqual(log(), lines)
                    pool.unpark()
                    self.assertEqual(compile_in("d"), b"forked scriptlib")
                    self.assertEqual(log(), [*lines, parks, "fork d"])
                self.assertFalse(pool.unparked)
                pool.close()

    def test_a_compile_ahead_that_failed_once_is_made_later(self):
        parks = "park applegpu-nt pipeline.mtlp-json:pipeline.metallib .applegpu-nt.err"
        pool, log, compile_in = self.forking()
        (self.root / "told-ahead").write_text("exits")
        compile_in("a")
        (self.root / "told-ahead").unlink()
        with unittest.mock.patch.object(oncc, "WARM_AGAIN", 0):
            for name in ("b", "c"):
                pool.unpark()
                compile_in(name)
                self.assertEqual(log()[-2:], [parks + " warm", f"fork {name}"])
        # tools that park side by side and fail together have failed once
        pool.cold, begun = [], time.monotonic()
        pool.failed_warm(begun)
        pool.failed_warm(begun)
        self.assertEqual(len(pool.cold), 1)

    def test_tools_that_parked_without_a_compile_are_parked_again(self):
        # The compile fails when the server starts, and the tools that most pipelines use then all park without it.
        parks = "park applegpu-nt pipeline.mtlp-json:pipeline.metallib .applegpu-nt.err"
        args, inputs = ("-N", *oncc.WARM_INPUTS, "-o", "out.gpubin"), oncc.WARM_INPUTS

        def started():
            pool, log, compile_in = self.forking()
            (self.root / "told-ahead").write_text("exits")
            self.assertEqual(pool.prepark([("applegpu-nt", args, inputs, 2)]), 2)
            slots = pool.pool(("applegpu-nt", args))

            def after(name):
                """The tools' log of a compile, and of what follows it."""
                before = len(log())
                self.assertEqual(compile_in(name), b"forked scriptlib")
                for zygote in sorted([slots.get(timeout=20) for _ in range(2)], key=lambda z: z not in first):
                    slots.put(zygote)  # as when it is not waited for: a new tool is the next one used
                return log()[before:]

            first = [*slots.queue]
            return pool, slots, first, after

        with TemporaryDirectory(dir=self.root) as root, unittest.mock.patch.object(self, "root", Path(root)):
            pool, slots, first, after = started()
            (self.root / "told-ahead").unlink()
            self.assertEqual(after("a"), ["fork a"])  # WARM_AGAIN is not over
            with unittest.mock.patch.object(oncc, "WARM_AGAIN", 0):
                self.assertEqual(after("b"), ["fork b", parks + " warm"])  # once the request has its answer
                self.assertEqual(after("c"), ["fork c"])
                warm = slots.get()  # the other tool, which a request uses only beside another one
                self.assertNotIn(warm, first)
                failing = unittest.mock.patch.object(pool, "park", side_effect=oncc.Temporary("compiler shell exited"))
                with failing as park:
                    cold = slots.queue[-1]
                    failures = pool.cold[:]
                    self.assertIn(cold, first)
                    d = self.root / "d"
                    d.mkdir()
                    for name in inputs:
                        (d / name).write_bytes(b"x")
                    for _ in range(2):
                        pool.tool(d, "applegpu-nt", *args)
                        self.assertIs(slots.get(timeout=20), cold)  # none parks: this one works, and stays
                        slots.put(cold)
                    self.assertEqual((park.call_count, pool.cold), (1, failures))
                slots.put(warm)
            pool.close()

        # A second failure is the last one: nothing is parked again after it.
        with TemporaryDirectory(dir=self.root) as root, unittest.mock.patch.object(self, "root", Path(root)):
            pool, _, _, after = started()
            with unittest.mock.patch.object(oncc, "WARM_AGAIN", 0):
                self.assertEqual(after("a"), ["fork a", parks + " warm", parks])
                self.assertEqual(len(pool.cold), 2)
                self.assertEqual(after("b"), ["fork b"])
                self.assertEqual(after("c"), ["fork c"])
            pool.close()

    def test_one_tool_at_a_time_is_parked_again(self):
        # Parking may take long under load. The other tools serve the requests that come meanwhile.
        args = ("-N", *oncc.WARM_INPUTS, "-o", "out.gpubin")
        pool, log, compile_in = self.forking()
        (self.root / "told-ahead").write_text("exits")
        self.assertEqual(pool.prepark([("applegpu-nt", args, oncc.WARM_INPUTS, 2)]), 2)
        (self.root / "told-ahead").unlink()
        slots = pool.pool(("applegpu-nt", args))
        first, parking, go = [*slots.queue], [], threading.Event()

        def settled():
            """Both tools, once they are back. One that may be replaced is the next one used."""
            back = sorted([slots.get(timeout=20) for _ in range(2)], key=lambda z: bool(z.unwarmed))
            for zygote in back:
                slots.put(zygote)
            return back

        def slow(name, *_):
            parking.append(name)
            go.wait(60)
            raise oncc.Temporary("the tool did not park")

        def compile_all():
            for name in "abc":
                compile_in(name)

        with unittest.mock.patch.object(oncc, "WARM_AGAIN", 0):
            with unittest.mock.patch.object(pool, "park", slow):
                compiles = threading.Thread(target=compile_all, daemon=True)
                compiles.start()
                compiles.join(10)
                waits = compiles.is_alive()
                go.set()
                compiles.join(20)
                back = settled()
            self.assertFalse(waits)
            self.assertEqual((parking, {*back}), (["applegpu-nt"], {*first}))
            self.assertEqual([line for line in log() if line.startswith("fork ")][-3:], ["fork a", "fork b", "fork c"])
            # its turn comes after that one, also when that came to nothing
            compile_in("d")
            self.assertEqual(len({*settled()} & {*first}), 1)

    def test_a_fork_that_crashes_is_run_again_in_a_new_process(self):
        # A fork has the state of its parked tool, a new process has not: a crash says nothing about the pipeline yet.
        pool, log, compile_in = self.forking()
        (self.root / "told-applegpu-nt").write_text("139")
        compile_in("a")
        self.assertEqual(log()[-2:], ["fork a", "spawn"])
        (self.root / "told-applegpu-nt").write_text("254")  # no fork at all: as before, the request is tried again
        with self.assertRaises(oncc.Temporary):
            compile_in("b")
        (self.root / "told-applegpu-nt").write_text("1")
        with self.assertRaises(ValueError):
            compile_in("c")
        self.assertEqual(log()[-2:], ["fork b", "fork c"])

    def test_a_shell_that_owes_an_answer_is_not_used_again(self):
        # Reading its answer failed, though it has not ended. The next run in it would take that answer for its own.
        read, owing = os.read, []

        def fails_once(fd, size):
            if fd in owing:
                owing.remove(fd)
                raise OSError(errno.EIO, "not now")
            return read(fd, size)

        for park in (True, False):
            with self.subTest(park=park), TemporaryDirectory(dir=self.root) as root, \
                    unittest.mock.patch.object(self, "root", Path(root)):
                pool, log, compile_in = self.forking()
                if not park:
                    pool.zygote = None
                compile_in("a")
                slots = pool.pool(("applegpu-nt", ("-N", *oncc.WARM_INPUTS, "-o", "out.gpubin"))) if park else pool.idle
                process, = [shell for shell in (slots.get(), slots.get()) if shell]
                if park:
                    slots.put(None)
                slots.put(process)  # the next one to be used
                owing.append(process.proc.stdout.fileno())
                with unittest.mock.patch.object(os, "read", fails_once), self.assertRaises(oncc.TEMPORARY) as failed:
                    compile_in("b")
                self.assertEqual(owing, [])
                (self.root / ("told-applegpu-nt" if park else "told-new")).write_text("1")
                with self.assertRaisesRegex(ValueError, "error: no (fork|tool) likes it"):  # not the 0 that "b" got
                    compile_in("c")
                self.assertFalse(process.alive())
                self.assertRegex(str(failed.exception), "^compiler shell lost: .*not now")
                pool.close()

    def test_the_time_limit_ends_a_fork_that_hangs(self):
        pool, log, compile_in = self.forking()
        compile_in("a")
        (self.root / "told-applegpu-nt").write_text("hangs")
        pool.timeout, start = 1, time.monotonic()
        with self.assertRaisesRegex(oncc.Temporary, "timed out after 1 s"):
            compile_in("b")
        while log()[-1] != "ended":  # its stdin is closed
            self.assertLess(time.monotonic() - start, 60)
            time.sleep(0.01)
        (self.root / "told-applegpu-nt").unlink()
        pool.timeout = 10
        self.assertEqual(compile_in("c"), b"forked scriptlib")  # in a new parked tool

    def test_the_time_limit_ends_a_new_process_that_hangs(self):
        # The container's shell is out of reach of a signal to our end of it: here it has a session of its own.
        tc = self.root / "tc-hangs"
        (tc / "bin").mkdir(parents=True)
        for name in ("libmetalshim.dylib", "bin/metallib"):
            (tc / name).write_bytes(b"")
        (tc / "bin/applegpu-nt").write_text("""#!/bin/bash
[ "$1" != hangs ] || { sleep 600 & echo $$ $! > pids; mv pids told; wait; }
""")
        (tc / "bin/applegpu-nt").chmod(0o755)
        darling = [sys.executable, "-c", "import subprocess, sys; subprocess.run(sys.argv[2:], start_new_session=True)"]

        def running(pid):
            try:
                return Path(f"/proc/{pid}/stat").read_text().rpartition(")")[2].split()[0] != "Z"
            except OSError:
                return False

        with unittest.mock.patch.object(oncc, "DVIEW", ""), unittest.mock.patch.object(oncc, "log") as said:
            pool = oncc.Darling(darling, tc, 1, 20, park=False)
            self.addCleanup(pool.close)
            pool.tool(self.root, "applegpu-nt", "works")
            pool.timeout = 2
            with self.assertRaisesRegex(oncc.Temporary, "timed out after 2 s"):
                pool.tool(self.root, "applegpu-nt", "hangs")
            pids, end = (self.root / "told").read_text().split(), time.monotonic() + 20
            self.assertEqual(len(pids), 2)
            while any(map(running, pids)):
                self.assertLess(time.monotonic(), end)
                time.sleep(0.01)
            self.assertEqual(said.call_args.args, ("a tool that took too long was ended",))
            pool.timeout = 20
            pool.tool(self.root, "applegpu-nt", "works")  # in a new shell

    def test_only_new_processes_refuse_a_pipeline(self):
        # Every fork fails as for a bad pipeline. The state of its parked tool may be why.
        def compile_pair(capture, digest):
            for name in ("pipeline.mtlp-json", "pipeline.metallib"):
                (capture.parent / name).write_bytes(b"input")
            compiler.darling.tool(capture.parent, "applegpu-nt", "-N", "pipeline.mtlp-json", "pipeline.metallib",
                                  "-o", "out.gpubin")
            return b"AGX1" + digest + b"reply"

        def send(text, fork, new):
            (self.root / "told-applegpu-nt").write_text(fork)
            (self.root / "told-new").write_text(new)
            before = len(log.read_text().splitlines())
            reply = ask(path, b"".join(pack("<I", len(v)) + v for v in (text, b"state", b"vs", b"fs")))
            lines = [line.split()[0] for line in log.read_text().splitlines()[before:] if line != "fork warm"]
            return reply[-5:] if reply.startswith(b"AGX1") else reply, [w for w in lines if w in ("fork", "spawn")]

        compiler, folder, path, log = self.in_memory(compile_pair)
        with unittest.mock.patch.object(oncc, "BACKOFF", (0,)):
            self.assertEqual(send(b"good", "0", "0"), (b"reply", ["fork"]))
            self.assertEqual(compiler.memory, folder)
            self.assertEqual(send(b"in memory", "1", "0"), (b"reply", ["fork", "spawn"]))
            self.assertIsNone(compiler.memory)
            self.assertEqual(send(b"on disk", "1", "0"), (b"reply", ["fork", "spawn"]))
            self.assertEqual((compiler.stats["refused"], compiler.stats["retried"]), (0, 0))
            self.assertEqual(send(b"no fork at all", "254", "0"), (b"reply", ["fork", "spawn"]))
            self.assertEqual((compiler.stats["refused"], compiler.stats["retried"], compiler.refusals), (0, 1, {}))
            refused = oncc.REFUSAL + b"ValueError: error: no tool likes it"
            self.assertEqual(send(b"bad", "1", "1"), (refused, ["fork", "spawn"]))
            self.assertEqual(len(compiler.refusals), 1)
            self.assertEqual(send(b"good again", "0", "0"), (b"reply", ["fork"]))

    def test_a_library_from_memory_refuses_no_pipeline(self):
        # A fork wrote it, for another pipeline, and it may be why this one is refused. applegpu-nt does not park here:
        # no tool of this compile runs in a fork.
        args = ("-N", "pipeline.mtlp-json", "pipeline.metallib", "-o", "out.gpubin")

        def compile_pair(capture, digest):
            (capture.parent / "compute.air").write_bytes(b"air")
            (capture.parent / "pipeline.mtlp-json").write_bytes(b"script")
            compiler.darling.tool(capture.parent, "metallib", "compute.air", "-o", "pipeline.metallib")
            compiler.darling.tool(capture.parent, "applegpu-nt", *args)
            return b"AGX1" + digest + b"reply"

        def send(text):
            before = len(log.read_text().splitlines())
            reply = ask(path, b"".join(pack("<I", len(v)) + v for v in (text, b"state", b"vs", b"fs")))
            lines = [line.split()[0] for line in log.read_text().splitlines()[before:]]
            return reply[-5:] if reply.startswith(b"AGX1") else reply, [w for w in lines if w in ("fork", "spawn")]

        compiler, _, path, log = self.in_memory(compile_pair)
        compiler.leave_memory()
        compiler.darling.unparked.add(("applegpu-nt", args))
        with unittest.mock.patch.object(oncc, "BACKOFF", (0,)):
            self.assertEqual(send(b"one"), (b"reply", ["fork", "spawn"]))
            self.assertEqual([*compiler.darling.kept.values()], [b"forked air"])
            (self.root / "told-bad").write_text("forked air")
            # refused with that library, then made by two new processes
            self.assertEqual(send(b"two"), (b"reply", ["spawn"] * 3))
            self.assertEqual((compiler.stats["refused"], compiler.stats["retried"], compiler.refusals), (0, 0, {}))
            self.assertEqual(send(b"three"), (b"reply", ["spawn"]))  # the library in memory is the new process's now
            # a bad pipeline is compiled twice, no more, and then remembered
            (self.root / "told-new").write_text("1")
            refused = oncc.REFUSAL + b"ValueError: error: no tool likes it"
            self.assertEqual(send(b"bad"), (refused, ["spawn"] * 2))
            self.assertEqual(send(b"bad"), (refused, []))
            self.assertEqual(len(compiler.refusals), 1)

    def test_generators_overlap_their_python_and_the_server_runs_their_tools(self):
        tc = self.root / "tc"
        (tc / "bin").mkdir(parents=True)
        for name in ("libmetalshim.dylib", "bin/metallib", "bin/applegpu-nt"):
            (tc / name).write_bytes(b"")
        # `darling shell /bin/bash ... -c LOOP` with a fake tool: it writes the -o file, naming the tool and the
        # process that started the shell (the Darling pool's).
        fake = self.root / "darling.py"
        fake.write_text(r"""
import os, shlex, sys
if sys.argv[1] == "shutdown":
    sys.exit(0)
for line in sys.stdin:
    words = shlex.split(line)
    if words[-1] != "--version":
        where = words[1].replace("/Volumes/SystemRoot", "", 1)
        tool = os.path.basename(words[words.index("exec") + 1])
        open(os.path.join(where, words[words.index("-o") + 1]), "w").write(f"{tool} for {os.getppid()}")
    print("rc 0", flush=True)
""")
        darling = oncc.Darling([sys.executable, str(fake)], tc, 2, 10)
        self.addCleanup(darling.close)
        meet = self.root / "meet"
        meet.mkdir()
        batch = types.SimpleNamespace(tool=darling.tool)

        def generate(capture, digest):
            # Runs in a generator process. Two compiles' Python at once: each spins here (CPU, as the generator's
            # decoder does) until the other one is in its own Python too. One at a time, it gives up after 10 s.
            (meet / capture.name).touch()
            other = meet / ("b" if capture.name == "a" else "a")
            deadline = time.monotonic() + 10
            while not other.exists() and time.monotonic() < deadline:
                pass
            if capture.name == "lost":
                os._exit(3)
            if capture.name == "bad":
                raise ValueError("unsupported pipeline")
            batch.tool(capture, "metallib", "vertex.air", "-o", "pipeline.metallib")
            try:
                batch.tool(capture, "air-nt", "-o", "x")
                refused = "none"
            except ValueError as exc:  # the server's exception, raised here
                refused = str(exc)
            return b"|".join([str(os.getpid()).encode(), str(other.exists()).encode(),
                              (capture / "pipeline.metallib").read_bytes(), refused.encode()])

        compiler = types.SimpleNamespace(batch=batch, darling=darling, generate=generate)
        with warnings.catch_warnings():  # this test's process has threads; the spawner runs only the code above
            warnings.simplefilter("ignore", DeprecationWarning)
            # a table that does not load ahead leaves the spawner up
            generators = oncc.Generators(compiler, 2, 30, [lambda: 1 / 0])
        self.addCleanup(generators.close)
        for name in ("a", "b", "bad", "lost", "c"):
            (self.root / name).mkdir()
        replies, times = {}, {}

        def one(name):
            oncc.TIMES.reset()
            replies[name] = generators.compile(self.root / name, b"digest")
            times[name] = dict(oncc.TIMES.items)

        threads = [threading.Thread(target=one, args=(name,)) for name in ("a", "b")]
        for t in threads:
            t.start()
        for t in threads:
            t.join(60)
        pids = set()
        for name in ("a", "b"):
            pid, met, made, refused = replies[name].split(b"|")
            self.assertEqual(met, b"True", f"{name} ran its Python alone")
            # the tool ran in a shell this process started, and its failure reached the generator as itself
            self.assertEqual(made, f"metallib for {os.getpid()}".encode())
            self.assertEqual(refused, b"unknown tool air-nt")
            self.assertGreater(times[name]["python"], 0)
            self.assertIn("metallib", times[name])
            pids.add(int(pid))
        self.assertEqual(len(pids - {os.getpid()}), 2)
        # A refusal comes back as itself and the generator stays; a lost generator is a temporary failure.
        with self.assertRaisesRegex(ValueError, "^unsupported pipeline$"):
            generators.compile(self.root / "bad", b"digest")
        self.assertEqual(len(generators.idle), 2)
        with self.assertRaisesRegex(oncc.Temporary, "lost"):
            generators.compile(self.root / "lost", b"digest")
        self.assertEqual(len(generators.idle), 1)
        # a rest stops the idle ones; the next compile forks a new generator
        generators.stop()
        self.assertEqual(generators.idle, [])
        pid = int(generators.compile(self.root / "c", b"digest").split(b"|")[0])
        self.assertNotIn(pid, pids | {os.getpid()})

    def test_the_spawner_imports_what_a_compile_would_import_late(self):
        # In a process of its own: the modules stay unloaded here.
        code = ("import sys; from pathlib import Path; tools = Path(sys.argv[1]); sys.path.insert(0, str(tools))\n"
                "import batch, recipes, relocate, worker, oncc\n"
                "late = {n for f in tools.glob('*.py') for n in ('tiles', 'linkage', 'mesh') if n not in sys.modules}\n"
                "assert late == {'tiles', 'linkage', 'mesh'}, late\n"
                "oncc.import_lazy(tools)\n"
                "loaded = {n for n, m in sys.modules.items() if (tools / f'{n}.py').is_file()}\n"
                "named = {n for m in loaded for n in oncc.IMPORTS.findall((tools / f'{m}.py').read_text())}\n"
                "left = {n for n in named if (tools / f'{n}.py').is_file()} - loaded\n"
                "assert not left, left\n"
                "assert late <= loaded, late - loaded\n")
        done = subprocess.run([sys.executable, "-B", "-c", code, str(Path(oncc.__file__).resolve().parent)],
                              capture_output=True, text=True)
        self.assertEqual(done.returncode, 0, done.stderr)

    def test_idle_generators_exit_but_the_last_used(self):
        reap, oncc.REAP_AFTER = oncc.REAP_AFTER, 0.3
        self.addCleanup(setattr, oncc, "REAP_AFTER", reap)
        meet = self.root / "meet"
        meet.mkdir()

        def generate(capture, digest):  # three at once, so that three generators start
            (meet / capture.name).touch()
            deadline = time.monotonic() + 10
            while len(list(meet.iterdir())) < 3 and time.monotonic() < deadline:
                pass
            return str(os.getpid()).encode()

        compiler = types.SimpleNamespace(batch=types.SimpleNamespace(tool=None), generate=generate)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", DeprecationWarning)
            generators = oncc.Generators(compiler, 3, 30)
        self.addCleanup(generators.close)
        pids = []
        threads = [threading.Thread(target=lambda n=n: pids.append(int(generators.compile(self.root / n, b"d"))))
                   for n in ("a", "b", "c")]
        for t in threads:
            t.start()
        for t in threads:
            t.join(30)
        self.assertEqual(len(set(pids)), 3)
        last = generators.idle[-1][0]
        deadline = time.monotonic() + 10
        while len(generators.idle) > 1 and time.monotonic() < deadline:
            time.sleep(0.05)
        # the one used last stays, and serves the next compile
        self.assertEqual([p for p, _, _ in generators.idle], [last])
        self.assertEqual(int(generators.compile(self.root / "a", b"d")), last)

    def test_a_generator_past_its_size_exits_after_its_compile(self):
        if not oncc.private_mb():
            self.skipTest("no /proc/self/smaps_rollup")
        compiler = types.SimpleNamespace(batch=types.SimpleNamespace(tool=None),
                                         generate=lambda capture, digest: str(os.getpid()).encode())
        size = oncc.GENERATOR_MB
        self.addCleanup(setattr, oncc, "GENERATOR_MB", size)
        for bound, fresh in ((0, True), (10 ** 6, False)):  # the bound its generators fork with
            oncc.GENERATOR_MB = bound
            with warnings.catch_warnings():
                warnings.simplefilter("ignore", DeprecationWarning)
                generators = oncc.Generators(compiler, 1, 30)
            self.addCleanup(generators.close)
            first, second = (int(generators.compile(self.root / "a", b"d")) for _ in range(2))
            self.assertEqual(first != second, fresh)
            self.assertEqual(generators.retired, 2 if fresh else 0)
            self.assertEqual(len(generators.idle), 0 if fresh else 1)

    def test_generator_slots(self):
        gate = oncc.Generator(2)
        gate.acquire()
        gate.acquire()
        third = threading.Thread(target=gate.acquire)
        third.start()
        third.join(0.2)
        self.assertTrue(third.is_alive())
        gate.release()
        third.join(10)
        self.assertFalse(third.is_alive())

    def test_prepark_parks_ahead_and_a_request_only_forks(self):
        tc, fake, log = self.fake_darling()
        (self.root / "work").mkdir(mode=0o700)
        pool = oncc.Darling([sys.executable, str(fake), str(log)], tc, 2, 10, self.root / "work", park=True)
        self.addCleanup(pool.close)
        args = ("-N", "pipeline.mtlp-json", "pipeline.metallib", "-o", "out.gpubin")
        self.assertEqual(pool.prepark([("applegpu-nt", args, ("pipeline.mtlp-json", "pipeline.metallib"), 5)]), 2)
        lines = log.read_text().splitlines()
        self.assertEqual(lines, ["version", "park metallib compute.air .metallib.err", "fork warm"] +
                         ["park applegpu-nt pipeline.mtlp-json:pipeline.metallib .applegpu-nt.err warm"] * 2)
        # filled: a second prepark parks nothing
        self.assertEqual(pool.prepark([("applegpu-nt", args, ("pipeline.mtlp-json", "pipeline.metallib"), 2)]), 0)
        d = self.root / "a"
        d.mkdir()
        (d / "pipeline.mtlp-json").write_bytes(b"script")
        (d / "pipeline.metallib").write_bytes(b"lib")
        pool.tool(d, "applegpu-nt", *args)
        self.assertEqual((d / "out.gpubin").read_bytes(), b"forked scriptlib")
        self.assertEqual(log.read_text().splitlines()[5:], ["fork a"])

    def test_idle_jobs_are_disabled_in_the_own_prefix_and_it_boots_again(self):
        tc, fake, log = self.fake_darling()
        prefix = self.root / "dprefix"
        path = prefix / oncc.OVERRIDES
        pool = oncc.Darling([sys.executable, str(fake), str(log)], tc, 2, 10, dprefix=prefix)
        pool.env["DPREFIX"] = str(prefix)
        self.addCleanup(pool.close)

        def compile_once():  # a generator process asks the server for its tool runs (no lock since oncc/pargen)
            pool.tool(self.root, "metallib", "-o", "x")

        def disabled():
            jobs = plistlib.loads(path.read_bytes())
            return {label for label, job in jobs.items() if job.get("Disabled") is True}

        # a new prefix: Darling makes it at the first boot, as always; the jobs are disabled with the container
        # stopped, and it boots again
        pool.warm()
        self.assertEqual(log.read_text().splitlines(), ["version", "shutdown", "version", "version", "version"])
        self.assertEqual(disabled(), set(oncc.IDLE_JOBS))
        self.assertEqual(path.stat().st_mode & 0o777, 0o600)
        self.assertEqual(path.parent.stat().st_mode & 0o777, 0o755)
        self.assertEqual(path.parent.parent.stat().st_mode & 0o777, 0o755)
        self.assertEqual(sorted(p.name for p in path.parent.iterdir()), ["overrides.plist"])
        # idempotent: a boot after a rest finds them disabled, writes nothing and boots once
        written = path.stat()
        pool.rest()
        compile_once()
        self.assertEqual(log.read_text().splitlines()[5:], ["shutdown", "version", "spawn"])
        self.assertEqual((path.stat().st_ino, path.stat().st_mtime_ns), (written.st_ino, written.st_mtime_ns))
        # merged with the database's other jobs and keys
        pool.rest()
        path.write_bytes(plistlib.dumps({"com.example.kept": {"Disabled": False},
                                         "com.apple.usernoted": {"Disabled": False, "Note": "x"}}))
        compile_once()
        jobs = plistlib.loads(path.read_bytes())
        self.assertEqual(jobs["com.example.kept"], {"Disabled": False})
        self.assertEqual(jobs["com.apple.usernoted"], {"Disabled": True, "Note": "x"})
        self.assertEqual(disabled(), set(oncc.IDLE_JOBS))
        self.assertEqual(log.read_text().splitlines()[8:], ["shutdown", "version", "shutdown", "version", "spawn"])
        # a prefix made again (oncc-serve stop deletes it) gets them again at its first boot
        pool.rest()
        shutil.rmtree(prefix)
        compile_once()
        self.assertEqual(log.read_text().splitlines()[13:], ["shutdown", "version", "shutdown", "version", "spawn"])
        self.assertEqual(disabled(), set(oncc.IDLE_JOBS))

    def test_a_failed_start_is_logged_and_tried_once_more(self):
        tc, fake, log = self.fake_darling()
        # the first `fails` shells end as Darling's do when its container does not start
        fails = self.root / "fails"
        fake.write_text(f"FAILS = {str(fails)!r}\n" + r"""
import os, sys
if sys.argv[2] == "shell" and (left := int(open(FAILS).read())):
    open(FAILS, "w").write(str(left - 1))
    print("Cannot open mnt namespace file\nfailed", file=sys.stderr)
    sys.exit(1)
""" + fake.read_text())
        command = [sys.executable, str(fake), str(log)]

        def warm(count, **own):
            fails.write_text(str(count))
            log.write_text("")
            pool = oncc.Darling(command, tc, 1, 10, **own)
            pool.env["DPREFIX"] = ""
            self.addCleanup(pool.close)
            with contextlib.redirect_stderr(io.StringIO()) as said:
                try:
                    pool.warm()
                except oncc.Temporary as exc:
                    return str(exc), said.getvalue(), log.read_text().splitlines()
            return None, said.getvalue(), log.read_text().splitlines()

        error, said, ran = warm(1, dprefix=self.root / "own")
        self.assertIsNone(error)
        self.assertIn("(compiler shell exited; it said: Cannot open mnt namespace file | failed): trying once more", said)
        self.assertEqual(ran, ["shutdown", "version", "version"])
        # a container that others may use is not stopped
        self.assertEqual(warm(1)[2], ["version", "version"])
        error, said, ran = warm(2)
        self.assertEqual((error, ran, int(fails.read_text())), ("compiler shell exited", [], 0))
        self.assertIn("giving up", said)
        self.assertNotIn("did not start", warm(0)[1])

    def test_no_prefix_of_its_own_is_never_changed(self):
        tc, fake, log = self.fake_darling()
        # a prefix that Darling did not make (it booted another): nothing is created there, it boots once
        elsewhere = self.root / "elsewhere"
        pool = oncc.Darling([sys.executable, str(fake), str(log)], tc, 1, 10, dprefix=elsewhere)
        pool.env["DPREFIX"] = ""
        self.addCleanup(pool.close)
        pool.warm()
        self.assertFalse(elsewhere.exists())
        self.assertEqual(log.read_text().splitlines(), ["version", "version"])
        # only an absolute DPREFIX names the worker's own prefix; --keep-jobs keeps every job
        self.assertEqual(oncc.own_prefix({"DPREFIX": "/var/tmp/isim-oncc/g15s/oncc-dprefix"}),
                         Path("/var/tmp/isim-oncc/g15s/oncc-dprefix"))
        self.assertIsNone(oncc.own_prefix({"DPREFIX": "/var/tmp/isim-oncc/g15s/oncc-dprefix"}, keep_jobs=True))
        self.assertIsNone(oncc.own_prefix({"DPREFIX": "dprefix"}))
        self.assertIsNone(oncc.own_prefix({}))

    def test_payload_live_is_read_next_to_isim(self):
        here = self.root / "p" / "isim" / "tests" / "metal" / "native" / "oncc.py"
        here.parent.mkdir(parents=True)
        here.write_text("")
        self.assertIsNone(oncc.payload_live(here))
        live = "0123456789ab-dba3d235fc10-e2da4b6d36f4"
        (self.root / "p" / "LIVE").write_text(live + "\n")
        self.assertEqual(oncc.payload_live(here), live)
        (self.root / "p" / "LIVE").write_text("not a live id\n")
        self.assertIsNone(oncc.payload_live(here))

    def test_two_threads_stop_the_parked_tools(self):
        # A server at rest stops them (rest), and so does a compile that finds the folder in memory full (move).
        class Slow(queue.LifoQueue):
            def get(self, *args):
                time.sleep(0.02)  # the other thread's turn: each would have one slot of the two
                return super().get(*args)

        tc, fake, log = self.fake_darling()
        pool = oncc.Darling([sys.executable, str(fake), str(log)], tc, 2, 10, self.root, park=True)
        pool.pools["tool"] = slots = Slow()
        for _ in range(2):
            slots.put(None)
        threads = [threading.Thread(target=stop, daemon=True) for stop in (pool.rest, lambda: pool.move(self.root))]
        for t in threads:
            t.start()
        for t in threads:
            t.join(10)
        self.assertEqual([t.is_alive() for t in threads], [False, False])
        self.assertEqual(slots.qsize(), 2)

    def test_common_tools_are_the_runs_batch_makes(self):
        """A parked tool serves only its own argument list: these must stay batch.py's, word for word."""
        source = (Path(oncc.__file__).parent / "batch.py").read_text()
        squeeze = lambda s: " ".join(s.split())
        flat = squeeze(source)
        self.assertIn(squeeze('"-N", "pipeline.mtlp-json", "pipeline.metallib", "-o", "pipeline.gpubin"'), flat)
        self.assertIn(squeeze('"-platform_version", "macos", "27.3", "27.3"'), flat)
        self.assertIn('tool(out, "metallib", *args)', source)
        self.assertIn('link("fragment.air", "-o", "fragment.metallib")', source)
        self.assertIn('link("compute.air", "-o", "pipeline.metallib")', source)
        tools = oncc.common_tools("g16g", 3)
        self.assertEqual(tools[0][1][:2], ("-arch", "applegpu_g16g"))
        self.assertEqual([t[3] for t in tools], [3, 1, 1, 1, 1])
        for name, args, inputs, _ in tools:
            outputs = {b for a, b in zip(args, args[1:]) if a == "-o"}
            self.assertEqual(set(inputs), {a for a in args if a.endswith((".air", ".metallib", ".mtlp-json"))} - outputs)

    def test_serve_refuses_to_start_without_the_decoder_library(self):
        # The generator decodes with Mesa's C decoder (agx3walk.py): without its library on the library path the
        # server names it and exits, before it takes the socket or starts Darling.
        (self.root / "tc").mkdir()
        (self.root / "lib").mkdir()
        result = subprocess.run([sys.executable, "-B", oncc.__file__, "serve", str(self.root / "sock"), "--chip", "g15s",
                                 "--toolchain", str(self.root / "tc"), "--mesa", str(self.root), "--darling", "false"],
                                env=dict(os.environ, LD_LIBRARY_PATH=str(self.root / "lib")), capture_output=True,
                                text=True, timeout=60)
        self.assertEqual(result.returncode, 1)
        self.assertRegex(result.stderr, r"(?m)^oncc: libagx3walk.so not loaded \(.*\): build it with "
                                        r"tests/metal/native/agx3walk.py")
        self.assertFalse((self.root / "sock").exists())

    def server(self, compile_pair):
        compiler = object.__new__(oncc.Compiler)
        compiler.chip, compiler.worker, compiler.work = "g15s", worker, self.root / "work"
        compiler.work.mkdir()
        compiler.cache = oncc.Cache(self.root / "cache", "0" * 16)
        compiler.pending, compiler.lock = {}, threading.Lock()
        compiler.stats = {"requests": 0, "cached": 0, "compiled": 0, "joined": 0, "retried": 0, "refused": 0}
        compiler.forget()
        compiler.compile = compile_pair
        compiler.generators = unittest.mock.Mock(gate=oncc.Generator(2))
        path = self.root / "s.sock"
        server = oncc.Server(str(path), oncc.Handler)
        server.compiler, server.timeout_s = compiler, 30
        server.touch()
        thread = threading.Thread(target=server.serve_forever, kwargs={"poll_interval": 0.05}, daemon=True)
        thread.start()

        def stop():
            server.shutdown()
            server.server_close()
        self.addCleanup(stop)
        return str(path), compiler

    def test_memory_is_the_users_alone(self):
        top = self.root / "runtime"
        with unittest.mock.patch.dict(os.environ, XDG_RUNTIME_DIR=str(top)):
            self.assertIsNone(oncc.memory_top())  # not there
            top.mkdir(mode=0o700)
            self.assertEqual(oncc.memory_top(), top)
            top.chmod(0o750)
            self.assertIsNone(oncc.memory_top())
        with unittest.mock.patch.dict(os.environ, XDG_RUNTIME_DIR="."):
            self.assertIsNone(oncc.memory_top())

    def serve(self, name, blind=False):
        """A server process on the socket NAME with its folder in memory in self.root/"runtime", and no compiler. BLIND:
        Darling does not see its folder on disk. self.said is what it logged until it was ready."""
        code = """if True:
            import argparse, os, sys, threading
            from pathlib import Path
            from unittest.mock import Mock
            sys.path.insert(0, sys.argv[1])
            import oncc

            class Compiler(oncc.Compiler):
                cache = pool = None

                def __init__(self, args):
                    self.work, self.moving, self.stats = args.work, threading.Lock(), {}
                    self.darling, self.generators = Mock(), Mock(retired=0)
                    self.darling.backend.summary.return_value = {}
                    self.darling.sees = lambda folder: folder != args.work or sys.argv[3] == "False"

            oncc.Compiler = Compiler
            root = Path(sys.argv[2]).parent
            oncc.serve(argparse.Namespace(socket=Path(sys.argv[2]), work=root / "work", memory=oncc.memory_top(), jobs=1,
                                          chip="g17s", timeout=5, pidfile=None, idle=0, rest=0, toolchain=root))
        """
        process = subprocess.Popen(
            [sys.executable, "-B", "-c", code, str(Path(oncc.__file__).resolve().parent), str(self.root / name), str(blind)],
            env=dict(os.environ, XDG_RUNTIME_DIR=str(self.root / "runtime")), stderr=subprocess.PIPE, text=True)
        self.addCleanup(process.stderr.close)
        self.addCleanup(process.wait)
        self.addCleanup(process.kill)
        self.said = []
        for line in process.stderr:
            if "oncc: ready on" in line:
                return process
            self.said.append(line)
        self.fail("the server ended before it was ready")

    def test_servers_leave_nothing_in_memory(self):
        top = self.root / "runtime"
        top.mkdir(mode=0o700)
        (top / "isim-oncc-link").symlink_to(self.root)  # not a server's: neither it nor what it names is touched
        (top / "other").mkdir()

        def folders():
            return {p.name for p in top.iterdir()} - {"isim-oncc-link", "other"}

        killed = self.serve("a")
        left = folders()
        self.assertEqual(len(left), 1)
        self.assertRegex(*left, "^isim-oncc-")
        running = self.serve("b")  # the first one still runs: its folder stays
        both = folders()
        self.assertTrue(left < both)
        killed.kill()
        killed.wait()
        self.assertEqual(folders(), both)
        last = self.serve("c")  # on another socket
        self.assertFalse(left & folders())
        self.assertTrue(both - left < folders())
        self.assertEqual(len(folders()), 2)
        for process in (running, last):
            process.terminate()
            self.assertEqual(process.wait(10), 0)
        self.assertEqual(folders(), set())
        self.assertTrue((self.root / "work").is_dir())

    def test_a_server_names_its_toolchain(self):
        # tools/native/native-env.sh compares the libraries in it with this version's
        name = self.root / "a.toolchain"
        name.symlink_to("/left/by/a/killed/server")
        process = self.serve("a")
        self.assertEqual(os.readlink(name), str(self.root.resolve()))
        self.assertFalse(os.path.lexists(self.root / "a.cache"))  # this one has no cache
        process.terminate()
        self.assertEqual(process.wait(10), 0)
        self.assertFalse(os.path.lexists(name))

    def test_a_folder_in_memory_that_nobody_locks(self):
        # A server that ended or still is between making its folder and locking it, or one that takes no lock at all.
        top = self.root / "runtime"
        top.mkdir(mode=0o700)
        young, old, older, used = (top / f"isim-oncc-{name}" for name in ("young", "old", "older", "used"))
        for folder in (young, old, older, used):
            folder.mkdir()
            (folder / "file").touch()
        for folder in (old, older, used):
            os.utime(folder, (time.time() - oncc.DAY - 60,) * 2)
        lock = oncc.hold(used)
        self.addCleanup(os.close, lock)
        new, hold = [], oncc.hold

        def locked(folder):
            if folder in (old, older) and not new:  # another server removes the other one first
                shutil.rmtree(older if folder == old else old, ignore_errors=True)
            if not (folder / oncc.HELD).exists() and folder not in (young, old, older, used):  # its own, just made
                new.append(folder)
                other = oncc.memory_folder(top) if len(new) == 1 else None  # another server starts at this moment
                self.assertNotEqual(other, folder)
            self.assertNotEqual(folder, young)
            return hold(folder)

        with unittest.mock.patch.object(oncc, "hold", locked):
            made = oncc.memory_folder(top)
        self.assertEqual({p.name for p in top.iterdir()}, {young.name, used.name, *(p.name for p in new)})
        self.assertEqual((len(new), made), (2, new[0]))
        self.assertTrue((young / "file").exists() and (used / "file").exists())
        for folder in new:
            self.assertTrue((folder / oncc.HELD).exists())
            self.assertIsNone(hold(folder))

    def in_memory(self, compile_pair):
        """server() with a fake Darling, and its folder in memory: (compiler, folder, socket path, the tools' log)."""
        tc, fake, log = self.fake_darling()
        path, compiler = self.server(compile_pair)
        compiler.moving = threading.Lock()
        compiler.darling = oncc.Darling([sys.executable, str(fake), str(log)], tc, 1, 10, compiler.work, park=True)
        self.addCleanup(compiler.darling.close)
        top = self.root / "runtime"
        top.mkdir(mode=0o700)
        compiler.use_memory(top)
        self.addCleanup(compiler.remove_memory)
        return compiler, compiler.memory, path, log

    def test_compiles_keep_their_files_in_memory(self):
        seen = []

        def compile_pair(capture, digest):
            seen.append(capture.parents[1])
            return b"AGX1" + digest + b"reply"

        compiler, folder, path, _ = self.in_memory(compile_pair)
        self.assertEqual(folder.parent, self.root / "runtime")
        self.assertEqual([p.name for p in folder.iterdir()], [oncc.HELD])
        self.assertEqual(folder.stat().st_mode & 0o777, 0o700)
        self.assertEqual(compiler.darling.zdir, folder / "parked")
        ask(path, self.request)
        self.assertEqual(seen, [folder])
        self.assertEqual([p.name for p in folder.iterdir()], [oncc.HELD])

    def test_memory_that_darling_does_not_see_or_that_is_full_is_not_used(self):
        compiler, folder, *_ = self.in_memory(None)
        compiler.leave_memory()
        compiler.remove_memory()
        for target, name, answer in ((oncc.Darling, "sees", False), (oncc, "roomy", False), (oncc, "hold", None)):
            with unittest.mock.patch.object(target, name, return_value=answer):
                compiler.use_memory(folder.parent)
            self.assertIsNone(compiler.memory)
            self.assertEqual([*folder.parent.iterdir()], [])
            self.assertEqual(compiler.darling.zdir, compiler.work / "parked")
            self.assertEqual(compiler.folder(1), compiler.work)
        # Darling's own answer: a file that is there, and one the container has no such mount for.
        self.assertTrue(compiler.darling.sees(self.root))
        with unittest.mock.patch.object(oncc, "dview", return_value="/Volumes/SystemRoot/elsewhere"):
            self.assertFalse(compiler.darling.sees(self.root))
        for rc in (2, 254):  # a shell that cannot fork answers 254, and that says nothing about the folder
            with (unittest.mock.patch.object(oncc.Shell, "run", return_value=rc),
                  self.assertRaisesRegex(oncc.Temporary, f"could not look .{rc}.")):
                compiler.darling.sees(self.root)

    def test_a_folder_on_disk_that_darling_does_not_see_is_named_in_the_log(self):
        # Every compile then stays in memory.
        compiler, folder, path, _ = self.in_memory(lambda capture, digest: b"AGX1" + digest + b"reply")
        logged = []
        with unittest.mock.patch.object(oncc, "log", lambda *args: logged.append(" ".join(map(str, args)))):
            compiler.check_work()
            self.assertEqual(logged, [])
            with unittest.mock.patch.object(oncc, "dview", return_value="/Volumes/SystemRoot/elsewhere"):
                compiler.check_work()
            self.assertEqual(len(logged), 1)
            self.assertRegex(logged[0], f"^Darling does not see {compiler.work}: every compile stays in memory, ")
            # The server goes on, in memory.
            self.assertEqual(compiler.memory, folder)
            self.assertEqual(ask(path, self.request)[-5:], b"reply")
            logged.clear()
            # A shell that is lost says nothing about the folder.
            with unittest.mock.patch.object(oncc.Darling, "sees", side_effect=oncc.Temporary("compiler shell exited")):
                compiler.check_work()
            self.assertEqual(logged, [f"cannot tell whether Darling sees {compiler.work}: compiler shell exited"])
            # Without a folder in memory, every compile is there.
            compiler.leave_memory()
            logged.clear()
            with unittest.mock.patch.object(oncc, "dview", return_value="/Volumes/SystemRoot/elsewhere"):
                compiler.check_work()
            self.assertEqual(len(logged), 1)
            self.assertRegex(logged[0], f"^Darling does not see {compiler.work}: no pipeline can be compiled")

    def test_a_server_whose_folder_on_disk_darling_does_not_see_starts(self):
        (self.root / "runtime").mkdir(mode=0o700)
        self.serve("a")
        self.assertEqual(self.said, [])
        self.serve("b", blind=True)
        self.assertEqual(len(self.said), 1)
        self.assertRegex(self.said[0], f"^oncc: Darling does not see {self.root / 'work'}: every compile stays in ")

    def test_without_the_folder_on_disk_the_second_compile_is_in_memory(self):
        seen, folders, failures = [], [], {}

        def compile_pair(capture, digest):
            text, d = (capture / "1.txt").read_bytes(), capture.parent
            seen.append((text, d.parent == folder, getattr(oncc.FORKS, "off", False)))
            if d.parent != folder:
                raise oncc.Temporary("applegpu-nt failed (1) and did not say why")  # it cannot change to that directory
            # nothing of the compile before it is there
            self.assertEqual([p.name for p in d.iterdir()], ["capture"])
            self.assertFalse(folders and folders[-1].exists())
            self.assertNotIn(d, folders)
            folders.append(d)
            (d / "out.gpubin").write_bytes(b"left")
            fails = failures[text].pop(0) if failures[text] else None
            if fails == "tool":
                (self.root / "told-new").write_text("1")
                try:
                    compiler.darling.tool(d, "applegpu-nt", "-N")
                finally:
                    (self.root / "told-new").unlink()
            elif fails:
                raise fails
            return b"AGX1" + digest + b"reply"

        def send(text, *fails):
            seen.clear()
            failures[text] = [*fails]
            reply = ask(path, b"".join(pack("<I", len(v)) + v for v in (text, b"state", b"vs", b"fs")))
            self.assertLessEqual({t for t, *_ in seen}, {text})
            return reply[-5:] if reply.startswith(b"AGX1") else reply, [where for _, *where in seen]

        compiler, folder, path, _ = self.in_memory(compile_pair)
        logged = self.logs()
        with unittest.mock.patch.object(oncc, "dview", return_value="/Volumes/SystemRoot/elsewhere"):
            compiler.check_work()
        ours, fork, new = ValueError("cannot take it"), [True, False], [True, True]
        with (unittest.mock.patch.object(oncc, "BACKOFF", (0, 0)),
              unittest.mock.patch.object(oncc, "roomy", lambda folder, size=0: room)):
            # Memory that has no room for a moment is still the only folder there is.
            for count, room in enumerate((True, False), 1):
                with self.subTest(room=room):
                    name = b"%d " % room
                    self.assertEqual(send(name + b"good"), (b"reply", [fork]))
                    self.assertEqual(send(name + b"refused once", "tool"), (b"reply", [fork, new]))
                    self.assertIn("by new processes in memory, but was refused before: error: no tool likes it",
                                  "\n".join(logged))
                    self.assertEqual(send(name + b"refused by us once", ours), (b"reply", [fork, new]))
                    self.assertEqual(send(name + b"crashes once", oncc.Temporary("crashed")), (b"reply", [fork, new]))
                    self.assertEqual((compiler.memory, len(compiler.refusals)), (folder, count - 1))
                    # refused twice by a tool: at once, with the reason, but not for good
                    said = (oncc.REFUSAL + b"Exhausted: refused in memory alone, where there may have been no room: "
                            b"ValueError: error: no tool likes it")
                    self.assertEqual(send(name + b"bad", "tool", "tool"), (said, [fork, new]))
                    self.assertEqual(len(compiler.refusals), count - 1)
                    self.assertEqual(send(name + b"bad"), (b"reply", [fork]))
                    # by our own code the second time: for good, whatever the first compile ended with
                    said = oncc.REFUSAL + b"ValueError: cannot take it"
                    self.assertEqual(send(name + b"unsupported", "tool", ours), (said, [fork, new]))
                    self.assertEqual(send(name + b"unsupported"), (said, []))
                    self.assertEqual(len(compiler.refusals), count)
        self.assertEqual((compiler.stats["retried"], compiler.stats["refused"]), (2, 6))
        # the log says once that memory was short and is still used
        self.assertEqual([line for line in logged if "full" in line],
                         [f"{folder} is gone, or was full or nearly full, but Darling does not see {compiler.work}: "
                          "the compiles' files stay in memory"])

    def test_memory_that_goes_away_refuses_no_pipeline(self):
        # The runtime directory ends with the user's last session. The tool then fails as for a bad pipeline.
        args = ("-N", "pipeline.mtlp-json", "pipeline.metallib", "-o", "out.gpubin")
        seen = []

        def compile_pair(capture, digest):
            seen.append(capture.parents[1])
            d = capture.parent / "1"
            d.mkdir()
            for name in args[1:3]:
                (d / name).write_bytes(b"x")
            compiler.darling.tool(d, "applegpu-nt", *args)
            if len(seen) == 2:
                shutil.rmtree(folder)
                raise ValueError("cannot write its file")
            return b"AGX1" + digest + b"reply"

        compiler, folder, path, log = self.in_memory(compile_pair)
        with unittest.mock.patch.object(oncc, "BACKOFF", (0, 0)):
            for i in range(3):
                request = b"".join(pack("<I", len(v)) + v for v in (b"%d" % i, b"state", b"vs", b"fs"))
                self.assertTrue(ask(path, request).endswith(b"reply"))
        self.assertEqual(seen, [folder, folder, compiler.work, compiler.work])
        self.assertEqual(compiler.stats["refused"], 0)
        self.assertEqual(compiler.darling.zdir, compiler.work / "parked")
        # Darling starts (version) to say whether it sees the folder. One tool parks in memory (metallib before it, for
        # the library of its run ahead). The compile that failed there is repeated by a new process, the next one parks a
        # tool on disk.
        self.assertEqual([l.split()[0] for l in log.read_text().splitlines()],
                         ["version", "park", "fork", "park", "fork", "fork", "spawn", "park", "fork"])

    def test_room_for_a_compile(self):
        def statvfs(folder):
            return types.SimpleNamespace(f_bavail=free // 4096, f_frsize=4096)

        with unittest.mock.patch.object(os, "statvfs", statvfs):
            for free, size, answer in ((oncc.ROOM, 0, True), (oncc.ROOM - 4096, 0, False), (0, 0, False),
                                       (oncc.ROOM, 4096, False), (oncc.ROOM + (8 << 12), 4096, True)):
                with self.subTest(free=free, size=size):
                    self.assertIs(oncc.roomy(self.root, size), answer)
        self.assertFalse(oncc.roomy(self.root / "gone"))
        self.assertIs(oncc.roomy(self.root), shutil.disk_usage(self.root).free >= oncc.ROOM)

    def full_while(self, name):
        """oncc.roomy for a folder in memory that is full as long as a compile there has a file NAME."""
        return unittest.mock.patch.object(oncc, "roomy", lambda folder, size=0: not [*folder.glob(f"oncc-*/{name}")])

    def test_memory_that_a_compile_fills_refuses_no_pipeline(self):
        # The tool fails as for a bad pipeline, and the room is back as soon as the compile's files are deleted.
        seen = []

        def compile_pair(capture, digest):
            seen.append(capture.parents[1])
            if seen[-1] != compiler.work:
                (capture.parent / "big").write_bytes(b"x")
                raise ValueError("cannot write its file")
            return b"AGX1" + digest + b"reply"

        compiler, folder, path, _ = self.in_memory(compile_pair)
        with unittest.mock.patch.object(oncc, "BACKOFF", (0, 0)), self.full_while("big"):
            for _ in range(2):
                self.assertTrue(ask(path, self.request).endswith(b"reply"))
        self.assertEqual(seen, [folder, compiler.work])
        self.assertEqual((compiler.stats["refused"], compiler.refusals), (0, {}))

    def test_memory_that_has_room_again_refuses_no_pipeline(self):
        # The generator deletes the tool's files, and with them what filled the folder, before the server looks.
        seen, bad = [], set()

        def compile_pair(capture, digest):
            text, folder = (capture / "1.txt").read_bytes(), capture.parents[1]
            seen.append((text, folder))
            if text == b"bad" or folder in bad:
                raise ValueError(f"cannot take {text.decode()}")
            return b"AGX1" + digest + b"reply"

        def send(text):
            return ask(path, b"".join(pack("<I", len(v)) + v for v in (text, b"state", b"vs", b"fs")))

        compiler, folder, path, _ = self.in_memory(compile_pair)
        with unittest.mock.patch.object(oncc, "roomy", lambda folder, size=0: True):
            # a pipeline that both folders refuse is refused, at once, and memory stays in use
            self.assertIn(b"cannot take bad", send(b"bad"))
            self.assertEqual((seen, compiler.memory), ([(b"bad", folder), (b"bad", compiler.work)], folder))
            self.assertIn(b"cannot take bad", send(b"bad"))  # remembered
            bad.add(folder)
            logged = []
            with unittest.mock.patch.object(oncc, "log", logged.append):
                for text in (b"one", b"two"):
                    self.assertTrue(send(text).endswith(b"reply"))
        # what the tool said is on record: the server leaves memory for it
        self.assertEqual([line.split(" ", 1)[1] for line in logged if "refused" in line],
                         ["compiled by new processes on disk, but was refused before: cannot take one"])
        self.assertEqual(seen[2:], [(b"one", folder), (b"one", compiler.work), (b"two", compiler.work)])
        self.assertEqual((len(compiler.refusals), compiler.memory), (1, None))

    def test_a_tool_that_crashed_in_memory_is_asked_again_on_disk(self):
        # The room is back before the server looks, and would be gone again at every new try in memory.
        seen = []

        def compile_pair(capture, digest):
            seen.append(capture.parents[1])
            if seen[-1] == folder:
                raise oncc.Temporary("applegpu-nt crashed (134)")
            return b"AGX1" + digest + b"reply"

        compiler, folder, path, _ = self.in_memory(compile_pair)
        with (unittest.mock.patch.object(oncc, "BACKOFF", (0,)),
              unittest.mock.patch.object(oncc, "roomy", lambda folder, size=0: True)):
            for text in (b"one", b"two"):
                request = b"".join(pack("<I", len(v)) + v for v in (text, b"state", b"vs", b"fs"))
                self.assertTrue(ask(path, request).endswith(b"reply"))
        self.assertEqual((seen, compiler.memory), ([folder, compiler.work] * 2, folder))
        self.assertEqual((compiler.stats["retried"], compiler.stats["refused"]), (2, 0))

    def test_memory_that_another_compile_filled_refuses_no_pipeline(self):
        # One compile fills the folder. The other fails for it, and only ends when the first one's files are deleted.
        seen, both, first = [], threading.Barrier(2, timeout=10), threading.Event()

        def compile_pair(capture, digest):
            seen.append((capture / "1.txt").read_bytes() + (b" disk" if capture.parents[1] == compiler.work else b""))
            if seen[-1] == b"fills":
                both.wait()
                (capture.parent / "big").write_bytes(b"x")
            elif seen[-1] == b"fails":
                both.wait()
                first.wait(10)
                raise ValueError("cannot write its file")
            return b"AGX1" + digest + b"reply"

        def send(text, done=None):
            request = b"".join(pack("<I", len(v)) + v for v in (text, b"state", b"vs", b"fs"))
            replies[text] = ask(path, request)
            if done:
                done.set()

        compiler, folder, path, _ = self.in_memory(compile_pair)
        replies = {}
        with unittest.mock.patch.object(oncc, "BACKOFF", (0, 0)), self.full_while("big"):
            threads = [threading.Thread(target=send, args=a) for a in ((b"fills", first), (b"fails",))]
            for t in threads:
                t.start()
            for t in threads:
                t.join()
        self.assertEqual([replies[t][-5:] for t in (b"fills", b"fails")], [b"reply"] * 2)
        self.assertEqual((sorted(seen), compiler.refusals), ([b"fails", b"fails disk", b"fills"], {}))

    def test_fragments_made_for_two_runs_are_counted(self):
        from test_bindings import flatbuffer

        def compile_pair(capture, digest):
            made = capture.parent / "compiled" / "1"
            made.mkdir(parents=True)
            (made / "g15s.fragment.GPU_METADATA_2").write_bytes(flatbuffer(self.root_fields))
            return b"AGX1" + digest + b"payload"

        path, compiler = self.server(compile_pair)
        for self.root_fields, count in (({0: 1, 1: 0x2f2}, 1), ({1: 0x2f2}, 1)):
            compiler.cache = None
            with unittest.mock.patch.object(oncc, "log") as log:
                compiler.answer(self.request)
            self.assertEqual(compiler.stats["two_runs"], count)
            lines = [c.args[0] for c in log.call_args_list if "made for two runs" in c.args[0]]
            self.assertEqual(len(lines), 1 if 0 in self.root_fields else 0)

    def test_reply_is_bound_cached_and_compiled_once(self):
        calls = []
        release = threading.Event()

        def compile_pair(capture, digest):
            calls.append((capture / "1-vert.metallib").read_bytes())
            release.wait(60)
            return b"AGX1" + sha256(self.request).digest() + b"payload"

        path, compiler = self.server(compile_pair)
        replies, waiting, want = [], threading.Semaphore(0), compiler.want
        # want() is what a request calls that has found the same one being compiled: from there on it cannot end otherwise
        with unittest.mock.patch.object(compiler, "want", lambda job: (want(job), waiting.release())):
            threads = [threading.Thread(target=lambda: replies.append(ask(path, self.request))) for _ in range(3)]
            for t in threads:
                t.start()
            both = all([waiting.acquire(timeout=25) for _ in range(2)])
        release.set()
        for t in threads:
            t.join()
        self.assertTrue(both, "two requests join the first one's compile")
        self.assertEqual(calls, [b"vs"])
        self.assertEqual(set(replies), {b"AGX1" + sha256(self.request).digest() + b"payload"})
        self.assertEqual(ask(path, self.request), replies[0])
        self.assertEqual((compiler.stats["compiled"], compiler.stats["joined"], compiler.stats["cached"]), (1, 2, 1))
        # The client is a drop-in for ISIM_AGX_COMPILER with ISIM_AGX_SOCKET.
        env = dict(os.environ, ISIM_AGX_SOCKET=path)
        result = subprocess.run([sys.executable, "-I", oncc.__file__], input=self.request, capture_output=True,
                                env=env, timeout=30)
        self.assertEqual((result.returncode, result.stdout), (0, replies[0]))

    def test_refusals(self):
        def compile_pair(capture, digest):
            if (capture / "1.txt").read_bytes() == b"bad":
                raise ValueError("unsupported")
            return b"AGX1" + bytes(32) + b"wrong request"

        path, compiler = self.server(compile_pair)
        bad = b"".join(pack("<I", len(v)) + v for v in (b"bad", b"state", b"vs", b"fs"))
        for request, why in ((bad, "ValueError: unsupported"),
                             (self.request, "ValueError: invalid native compiler response"),
                             (self.request[:-1], "ValueError: truncated -frag.metallib"),
                             (b"\xff" * 8, "ValueError: invalid length for .txt")):
            with self.subTest(request=request[:8]):
                # a refusal says why; the client prints it and writes nothing
                self.assertEqual(ask(path, request), oncc.REFUSAL + why.encode())
                env = dict(os.environ, ISIM_AGX_SOCKET=path)
                result = subprocess.run([sys.executable, "-I", oncc.__file__], input=request, capture_output=True,
                                        env=env, timeout=30)
                self.assertNotEqual(result.returncode, 0)
                self.assertEqual(result.stdout, b"")
                self.assertEqual(result.stderr.decode(), f"native compiler refused request: {why}\n")
        self.assertEqual(compiler.stats["refused"], 8)
        self.assertEqual(list(compiler.cache.dir.iterdir()), [])

    def test_temporary_failures_are_retried_not_refused(self):
        backoff, oncc.BACKOFF = oncc.BACKOFF, (0, 0, 0, 0)
        self.addCleanup(setattr, oncc, "BACKOFF", backoff)
        failures = [oncc.Temporary("compiler shell exited"), OSError("libblake3.so")]
        captures = []

        def compile_pair(capture, digest):
            captures.append(capture)
            self.assertEqual(sorted(p.name for p in capture.iterdir())[0], "1-frag.metallib")
            if failures:
                raise failures.pop(0)
            return b"AGX1" + digest + b"payload"

        path, compiler = self.server(compile_pair)
        self.assertEqual(ask(path, self.request), b"AGX1" + sha256(self.request).digest() + b"payload")
        self.assertEqual((compiler.stats["retried"], compiler.stats["refused"]), (2, 0))
        self.assertEqual(len(set(captures)), 3)  # each attempt in a fresh capture

        def always(capture, digest):
            raise oncc.Temporary("Apple compiler timed out after 90 s")

        compiler.compile = always
        other = self.request[:-2] + b"FS"
        exhausted = oncc.REFUSAL + b"Exhausted: temporary failure 5 times: Temporary: Apple compiler timed out after 90 s"
        self.assertEqual(ask(path, other), exhausted)
        self.assertEqual((compiler.stats["retried"], compiler.stats["refused"]), (6, 1))
        # Load, not the pipeline: never remembered, the next request compiles again.
        self.assertEqual(ask(path, other), exhausted)
        self.assertEqual((compiler.stats["retried"], compiler.stats["refused"], compiler.stats["remembered"]),
                         (10, 2, 0))
        # The client says why, and exits EX_TEMPFAIL, not 1: mtlvk asks again, as for a server out of reach.
        env = dict(os.environ, ISIM_AGX_SOCKET=path)
        result = subprocess.run([sys.executable, "-I", oncc.__file__], input=other, capture_output=True, env=env,
                                timeout=60)
        self.assertEqual((result.returncode, result.stdout), (os.EX_TEMPFAIL, b""))
        self.assertEqual(result.stderr.decode(),
                         f"native compiler refused request: {exhausted[len(oncc.REFUSAL):].decode()}\n")

    def test_the_client_exits_tempfail_for_a_server_out_of_reach(self):
        env = dict(os.environ, ISIM_AGX_SOCKET=str(self.root / "gone.sock"))
        result = subprocess.run([sys.executable, "-I", oncc.__file__], input=self.request, capture_output=True,
                                env=env, timeout=60)
        self.assertEqual((result.returncode, result.stdout), (os.EX_TEMPFAIL, b""))
        self.assertEqual(result.stderr.decode(), "native compiler unreachable: FileNotFoundError: "
                                                 "[Errno 2] No such file or directory\n")

    def logs(self):
        lines = []
        real, oncc.log = oncc.log, lambda *args: lines.append(" ".join(map(str, args)))
        self.addCleanup(setattr, oncc, "log", real)
        return lines

    def test_refusals_are_remembered_and_each_one_logged(self):
        compiled = []

        def compile_pair(capture, digest):
            compiled.append(digest)
            raise ValueError("LLVM ERROR: multiple symbols ('main0')!")

        path, compiler = self.server(compile_pair)
        lines = self.logs()
        why = "ValueError: LLVM ERROR: multiple symbols ('main0')!"
        for _ in range(3):
            self.assertEqual(ask(path, self.request), oncc.REFUSAL + why.encode())
        # one compile; a line for every refusal, with its reason, the two from memory marked so
        self.assertEqual(compiled, [sha256(self.request).digest()])
        name, reason = sha256(self.request).hexdigest()[:16], "ValueError: LLVM ERROR: multiple symbols ('main0')!"
        self.assertEqual(lines, [f"refused {name}: {reason}"] + [f"refused {name} from memory: {reason}"] * 2)
        self.assertEqual((compiler.stats["requests"], compiler.stats["refused"], compiler.stats["remembered"]),
                         (3, 3, 2))
        # a refusal from memory is still a refusal for the client (mtlvk)
        env = dict(os.environ, ISIM_AGX_SOCKET=path)
        result = subprocess.run([sys.executable, "-I", oncc.__file__], input=self.request, capture_output=True,
                                env=env, timeout=30)
        self.assertEqual((result.returncode, result.stdout), (1, b""))
        self.assertEqual(result.stderr.decode(), f"native compiler refused request: {why}\n")
        self.assertEqual(compiler.stats["remembered"], 3)
        # keyed as the cache: another request, or the same one for another chip, compiles
        other = self.request[:-2] + b"FS"
        self.assertEqual(ask(path, other), oncc.REFUSAL + why.encode())
        compiler.chip = "g17p"
        self.assertEqual(ask(path, self.request), oncc.REFUSAL + why.encode())
        self.assertEqual(len(compiled), 3)
        # the client's refusal from memory has its line too; the other two compiled, each named with its reason
        self.assertEqual(lines[3:], [f"refused {name} from memory: {reason}",
                                     f"refused {sha256(other).hexdigest()[:16]}: {reason}", f"refused {name}: {reason}"])
        self.assertEqual(list(compiler.cache.dir.iterdir()), [])

    def test_requests_that_join_a_refused_compile_take_its_reason(self):
        compiled, release = [], threading.Event()

        def compile_pair(capture, digest):
            compiled.append(digest)
            release.wait(10)
            raise ValueError("unsupported")

        path, compiler = self.server(compile_pair)
        lines = self.logs()
        replies = []
        threads = [threading.Thread(target=lambda: replies.append(ask(path, self.request))) for _ in range(3)]
        for t in threads:
            t.start()
        while compiler.stats["requests"] < 3:
            threading.Event().wait(0.01)
        threading.Event().wait(0.2)  # the other two reach the compile under way
        release.set()
        for t in threads:
            t.join()
        self.assertEqual((replies, len(compiled)), ([oncc.REFUSAL + b"ValueError: unsupported"] * 3, 1))
        # the two that joined take its reason from memory, each with its line
        name = sha256(self.request).hexdigest()[:16]
        self.assertEqual(lines, [f"refused {name}: ValueError: unsupported"]
                         + [f"refused {name} from memory: ValueError: unsupported"] * 2)
        self.assertEqual((compiler.stats["refused"], compiler.stats["remembered"]), (3, 2))

    def test_requests_that_join_a_compile_that_failed_for_now_are_not_refused_for_good(self):
        compiled, release = [], threading.Event()

        def compile_pair(capture, digest):
            compiled.append(digest)
            if len(compiled) > 2:
                return b"AGX1" + digest + b"reply"
            release.wait(10)
            raise oncc.Temporary("compiler shell exited")

        path, compiler = self.server(compile_pair)
        replies = []
        with unittest.mock.patch.object(oncc, "BACKOFF", (0,)):
            threads = [threading.Thread(target=lambda: replies.append(ask(path, self.request))) for _ in range(3)]
            for t in threads:
                t.start()
            while compiler.stats["requests"] < 3:
                threading.Event().wait(0.01)
            threading.Event().wait(0.2)  # the other two reach the compile under way
            release.set()
            for t in threads:
                t.join()
            # all three alike: with these words mtlvk and the client ask again
            said = oncc.REFUSAL + b"Exhausted: temporary failure 2 times: Temporary: compiler shell exited"
            self.assertEqual((replies, len(compiled), compiler.refusals), ([said] * 3, 2, {}))
            self.assertEqual(ask(path, self.request)[-5:], b"reply")

    def test_a_refusal_says_why_on_one_line(self):
        reasons = [ValueError("unsupported compute imageblock\n  at slot 3"), ValueError("x" * 5000),
                   ValueError("caf\u00e9")]

        def compile_pair(capture, digest):
            raise reasons.pop(0)

        path, compiler = self.server(compile_pair)
        self.assertEqual(ask(path, self.request), oncc.REFUSAL + b"ValueError: unsupported compute imageblock at slot 3")
        long = ask(path, self.request[:-2] + b"FS")
        self.assertEqual(long, oncc.REFUSAL + b"ValueError: " + b"x" * (oncc.REASON_MAX - len("ValueError: ")))
        self.assertEqual(ask(path, self.request[:-2] + b"F2"), oncc.REFUSAL + "ValueError: caf\u00e9".encode())

    def test_refusal_memory_keeps_the_newest(self):
        compiler = object.__new__(oncc.Compiler)
        compiler.lock, compiler.stats = threading.Lock(), {}
        compiler.forget()
        kept, oncc.REFUSALS_KEPT = oncc.REFUSALS_KEPT, 2
        self.addCleanup(setattr, oncc, "REFUSALS_KEPT", kept)
        for key in (b"a", b"b", b"c"):
            compiler.remember(key, ValueError(key.decode()))
        compiler.remember(b"d", oncc.Exhausted("temporary failure 5 times"))
        self.assertEqual((compiler.refused(b"a"), compiler.refused(b"b"), compiler.refused(b"c")),
                         (None, "ValueError: b", "ValueError: c"))
        self.assertIsNone(compiler.refused(b"d"))

    def test_a_refusal_compiled_ahead_is_remembered(self):
        compiled = []

        def compile_pair(capture, digest):
            compiled.append(digest)
            raise ValueError("unsupported")

        path, compiler = self.server(compile_pair)
        compiler.ahead(oncc.History(self.root / "cache/history"), 1)
        lines = self.logs()
        live = self.request + oncc.frame(b"ISR1")
        compiler.history.add(live)
        message = oncc.PREFETCH + pack("<II", oncc.WAIT, 0) + sha256(b"vs").digest()
        self.assertEqual(ask(path, message), oncc.PREFETCH + pack("<II", 1, 1))
        # known and refused: not compiled ahead again, and the live request is refused from memory
        self.assertEqual(ask(path, message), oncc.PREFETCH + pack("<II", 0, 1))
        self.assertEqual(ask(path, live), oncc.REFUSAL + b"ValueError: unsupported")
        self.assertEqual(compiled, [sha256(live).digest()])
        self.assertEqual((compiler.stats["refused"], compiler.stats["remembered"]), (1, 1))
        self.assertEqual([l for l in lines if "refused" in l],
                         [f"ahead {sha256(live).hexdigest()[:16]} refused: ValueError: unsupported",
                          f"refused {sha256(live).hexdigest()[:16]} from memory: ValueError: unsupported"])

    def test_a_damaged_cache_entry_is_compiled_again(self):
        path, compiler = self.server(lambda capture, digest: b"AGX1" + digest + b"payload")
        reply = ask(path, self.request)
        entry, = compiler.cache.dir.iterdir()
        entry.write_bytes(entry.read_bytes()[:-1] + b"x")
        self.assertEqual(ask(path, self.request), reply)
        self.assertEqual((compiler.stats["compiled"], compiler.stats["refused"]), (2, 0))

    def test_history_keeps_pipelines_by_library_and_frames_them_for_the_driver(self):
        history = oncc.History(self.root / "cache/history")
        live = oncc.frame(b"txt", b"state", b"vs", b"fs") + oncc.frame(b"ISR1 ISR2") + oncc.frame(b"dylibs")
        self.assertTrue(history.add(live))
        self.assertFalse(history.add(live))
        plain = oncc.frame(b"txt2", b"state", b"vs", b"")
        self.assertTrue(history.add(plain))
        vs, fs = sha256(b"vs").digest(), sha256(b"fs").digest()
        # framed again exactly as mtlvk framed them, with the latest accept record
        self.assertEqual(list(history.requests(vs)), [live, plain + oncc.frame(b"ISR1 ISR2")])
        self.assertEqual(list(history.requests(fs)), [live])
        self.assertEqual(list(history.requests(fs, b"ISR1")),
                         [oncc.frame(b"txt", b"state", b"vs", b"fs", b"ISR1", b"dylibs")])
        self.assertEqual(list(history.requests(sha256(b"other").digest())), [])
        # it lasts: a new server reads the pipelines and the accept record back
        self.assertEqual(list(oncc.History(self.root / "cache/history").requests(fs)), [live])

    def test_prefetch_compiles_ahead_and_the_live_request_gets_the_same_bytes(self):
        seen = []

        def compile_pair(capture, digest):
            seen.append(digest)
            return b"AGX1" + digest + b"payload " + (capture / "1-vert.metallib").read_bytes()

        path, compiler = self.server(compile_pair)
        compiler.ahead(oncc.History(self.root / "cache/history"), 2)
        live = self.request + oncc.frame(b"ISR1 ISR2")
        reply = ask(path, live)
        self.assertEqual(reply, b"AGX1" + sha256(live).digest() + b"payload vs")
        # An update (a new cache version): the history compiles again ahead of the app's request.
        compiler.cache = oncc.Cache(self.root / "cache", "1" * 16)
        library = self.root / "App.app/default.metallib"
        library.parent.mkdir()
        library.write_bytes(b"vs")
        env = dict(os.environ, ISIM_AGX_SOCKET=path)
        result = subprocess.run([sys.executable, "-I", oncc.__file__, "prefetch", path, "--wait",
                                 str(library.parent)], capture_output=True, env=env, timeout=30, text=True)
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertIn("1 known pipelines, 1 compiled ahead", result.stdout)
        self.assertEqual(seen, [sha256(live).digest()] * 2)
        self.assertEqual(ask(path, live), reply)
        self.assertEqual((compiler.stats["ahead"], compiler.stats["cached"], compiler.stats["compiled"]), (1, 1, 1))
        # known and cached: nothing to compile; unknown libraries: nothing known
        message = oncc.PREFETCH + pack("<II", oncc.WAIT, 0)
        self.assertEqual(ask(path, message + sha256(b"vs").digest()), oncc.PREFETCH + pack("<II", 0, 1))
        self.assertEqual(ask(path, message + sha256(b"x").digest()), oncc.PREFETCH + pack("<II", 0, 0))
        self.assertEqual(ask(path, message + b"short"), b"")
        self.assertEqual(len(seen), 2)

    def test_the_first_prefetch_after_an_update_compiles_the_whole_history_in_its_order(self):
        seen = []

        def compile_pair(capture, digest):
            seen.append((capture / "1-vert.metallib").read_bytes())
            return b"AGX1" + digest + b"payload"

        def caught_up(count):
            for _ in range(1000):
                if len(seen) >= count and not compiler.running_ahead:
                    return
                threading.Event().wait(0.01)
            self.fail(f"{len(seen)} of {count} compiled")

        path, compiler = self.server(compile_pair)
        compiler.ahead(oncc.History(self.root / "cache/history"), 1)
        accept, names = oncc.frame(b"ISR1 ISR2"), [b"z", b"m", b"a", b"q", b"b"]
        live = [oncc.frame(b"txt", b"state", name, b"fs " + name) + accept for name in names]
        replies = [ask(path, request) for request in live]
        for at, name in enumerate(names):  # the order is the first requests', whatever the clock's step
            ident, = (compiler.history.root / "i" / sha256(name).hexdigest()).read_text().split()
            os.utime(compiler.history.root / "p" / ident, ns=(at, at))
        # an update: an empty cache, and a server that has not caught up
        compiler.cache = oncc.Cache(self.root / "cache", "1" * 16)
        compiler.ahead(oncc.History(self.root / "cache/history"), 1)
        seen.clear()

        def prefetch(record):
            return ask(path, oncc.PREFETCH + pack("<II", 0, len(record)) + record + sha256(b"a new function").digest())
        self.assertEqual(prefetch(b"ISR1 ISR2"), oncc.PREFETCH + pack("<II", 0, 0))
        caught_up(5)
        self.assertEqual(seen, names)
        self.assertEqual([ask(path, request) for request in live], replies)
        self.assertEqual((compiler.stats["ahead"], compiler.stats["cached"], compiler.stats["compiled"]), (5, 5, 5))
        # once per driver: the next prefetch has nothing to do, another accept record starts over
        prefetch(b"ISR1 ISR2")
        threading.Event().wait(0.2)
        self.assertEqual(len(seen), 5)
        prefetch(b"ISR1 ISR3")
        caught_up(10)
        self.assertEqual(seen, names * 2)
        # one past 256 bytes, once the limit, is a driver's like any other; one past the worker's limit is refused
        prefetch(b"ISR1 ISR2" + b" MP512" * 60)
        caught_up(15)
        self.assertEqual(seen, names * 3)
        self.assertEqual(compiler.history.accept, b"ISR1 ISR2" + b" MP512" * 60)
        self.assertEqual(prefetch(b"ISR1" + b" MP512" * 200), b"")

    def test_the_users_cache_is_one_per_runtime_build(self):
        import runtimelib
        plist = self.root / "rt" / runtimelib.VERSION_PLIST
        plist.parent.mkdir(parents=True)
        with unittest.mock.patch.dict(os.environ, ISIM_RUNTIME_ROOT=str(self.root / "rt")):
            for build in ("24C64", "24D5"):
                plist.write_bytes(plistlib.dumps({"ProductBuildVersion": build}))
                self.assertEqual(oncc.user_cache({"XDG_CACHE_HOME": "/c"}), Path("/c/isim/native") / build)
                self.assertEqual(oncc.user_cache({"XDG_CACHE_HOME": "relative"}),
                                 Path.home() / ".cache/isim/native" / build)
            plist.write_bytes(plistlib.dumps({"ProductBuildVersion": "../x"}))
            self.assertRaises(ValueError, oncc.user_cache, {})

    def test_live_requests_take_the_generator_first(self):
        lock, order = oncc.Generator(), []
        lock.acquire()

        def take(ahead, name):
            oncc.PRIORITY.ahead = ahead
            with lock:
                order.append(name)

        waiting = [threading.Thread(target=take, args=(True, "ahead"))]
        waiting[0].start()
        threading.Event().wait(0.1)
        waiting.append(threading.Thread(target=take, args=(False, "live")))
        waiting[1].start()
        threading.Event().wait(0.1)
        lock.release()
        for t in waiting:
            t.join(10)
        self.assertEqual(order, ["live", "ahead"])

    def test_a_job_ahead_that_a_live_request_joins_goes_with_the_live_ones(self):
        gate, order = oncc.Generator(), []
        gate.acquire()

        def take(name, job=None):
            oncc.PRIORITY.ahead, oncc.PRIORITY.job = job is not None, job
            with gate:
                order.append(name)

        jobs = [oncc.Job() for _ in range(9)]
        waiting = [threading.Thread(target=take, args=(n, job)) for n, job in enumerate(jobs)]
        waiting.append(threading.Thread(target=take, args=("live",)))
        for t in waiting:
            t.start()
        threading.Event().wait(0.2)
        gate.want(jobs[7])
        threading.Event().wait(0.1)
        gate.release()
        for t in waiting:
            t.join(10)
        self.assertEqual({*order[:2]}, {7, "live"}, order)
        self.assertEqual((len(order), gate.busy, gate.live), (10, 0, 0))

    def test_an_app_opened_while_the_history_compiles_goes_before_it(self):
        """The first start after an update: the history of 12 pipelines compiles in the background when an app is opened,
        which needs two of them and three new ones. None of its compiles waits for a background one to end, but for
        the ones that hold its own answers."""
        gate, order, going, hold = oncc.Generator(2), [], threading.Semaphore(0), {}

        def compile_pair(capture, digest):
            name = (capture / "1-vert.metallib").read_bytes().decode()
            with gate:
                order.append(name)
                going.release()
                hold.setdefault(name, threading.Event()).wait(20)
            return b"AGX1" + digest + b"payload"

        def request(name):
            return oncc.frame(b"txt", b"state", name.encode(), b"fs") + oncc.frame(b"ISR1")

        def go(name):
            hold.setdefault(name, threading.Event()).set()

        path, compiler = self.server(compile_pair)
        compiler.generators.gate = gate
        history = oncc.History(self.root / "cache/history")
        history.set_accept(oncc.frame(b"ISR1"))
        old = [f"old{n:02}" for n in range(12)]
        for at, name in enumerate(old):
            self.assertTrue(history.add(request(name)))
            ident, = (history.root / "i" / sha256(name.encode()).hexdigest()).read_text().split()
            os.utime(history.root / "p" / ident, ns=(at, at))
        compiler.ahead(history, 1)  # as serve() has it: one slot fewer than there are
        ask(path, oncc.PREFETCH + pack("<II", 0, 4) + b"ISR1" + sha256(b"new").digest())
        self.assertTrue(going.acquire(timeout=10))
        self.assertEqual(order, old[:1])
        replies = []

        def app(name):
            replies.append((name, ask(path, request(name))))

        opened = [threading.Thread(target=app, args=(name,)) for name in ("new0",)]
        opened[0].start()
        self.assertTrue(going.acquire(timeout=10), "the app's first request waited for a background compile")
        self.assertEqual(order, ["old00", "new0"])
        # both slots are busy; the app asks for more, one of them the background's fifth
        for name in ("new1", "old04", "new2"):
            opened.append(threading.Thread(target=app, args=(name,)))
            opened[-1].start()
        while gate.live < 3:
            threading.Event().wait(0.01)
        go("old00")
        for _ in range(3):
            self.assertTrue(going.acquire(timeout=10))
            go(order[-1])
        self.assertEqual({*order[2:5]}, {"new1", "old04", "new2"}, order)
        for name in ("new0", *old):
            go(name)
        for t in opened:
            t.join(20)
        self.assertEqual({name for name, reply in replies if reply.startswith(b"AGX1")}, {"new0", "new1", "new2", "old04"})
        for _ in range(1000):
            if not compiler.running_ahead and len(order) == 15:
                break
            threading.Event().wait(0.01)
        self.assertEqual(sorted(order), sorted([*old, "new0", "new1", "new2"]), "each compiled once")
        self.assertEqual([name for name in order if name in old and name != "old04"], [name for name in old if name != "old04"])

    def test_import_adds_captures_and_requests(self):
        captures = self.root / "run/capture"
        (captures / "failed/boot0").mkdir(parents=True)
        for d, name in ((captures, "1a"), (captures / "failed", "2b"), (captures / "failed/boot0", "3c")):
            for suffix, data in ((".txt", b"txt"), (".state", b"state"), ("-vert.metallib", b"vs"),
                                 ("-frag.metallib", b"fs"), ("-dylib.metallibs", b"dylibs")):
                (d / (name + suffix)).write_bytes(data)
        request = oncc.frame(b"txt3", b"state", b"vs", b"") + oncc.frame(b"ISR1")
        (self.root / "run" / sha256(request).hexdigest()).write_bytes(request)
        import argparse
        oncc.import_history(argparse.Namespace(cache=self.root / "cache", accept="ISR1 ISR2",
                                               roots=[self.root / "run"]))
        history = oncc.History(self.root / "cache/history")
        # the request file names the accept record last
        self.assertEqual(sorted(history.requests(sha256(b"vs").digest())), sorted([
            oncc.frame(b"txt", b"state", b"vs", b"fs", b"ISR1", b"dylibs"),
            oncc.frame(b"txt3", b"state", b"vs", b"", b"ISR1")]))

    def test_compare_checks_cached_replies_against_an_aot_byte_for_byte(self):
        import argparse
        import contextlib
        import io
        aot, chip = self.root / "aot", "g15s"
        aot.mkdir()
        cache = oncc.Cache(self.root / "cache", "a" * 16)
        digests = [sha256(bytes([n])).digest() for n in range(4)]
        key = lambda d: sha256(b"AGX1" + chip.encode() + d).digest()
        for d in digests[:3]:  # 0 same, 1 differs, 2 only in the AOT; 3 only in the cache
            (aot / d.hex()).write_bytes(b"AGX1" + d + b"code")
        (aot / ".tmp").write_bytes(b"")
        cache.put(key(digests[0]), b"AGX1" + digests[0] + b"code")
        cache.put(key(digests[1]), b"AGX1" + digests[1] + b"edoc")
        cache.put(key(digests[3]), b"AGX1" + digests[3] + b"code")
        (self.root / "cache/history").mkdir()
        args = argparse.Namespace(cache=self.root / "cache", chip=chip, aot=aot)
        out = io.StringIO()
        with contextlib.redirect_stdout(out):
            self.assertEqual(oncc.compare(args), 1)
        self.assertIn(f"DIFFERS {digests[1].hex()}", out.getvalue())
        self.assertIn("1 identical, 1 differ, 1 only in the AOT, 1 only in the cache", out.getvalue())
        cache.put(key(digests[1]), b"AGX1" + digests[1] + b"code")
        with contextlib.redirect_stdout(io.StringIO()):
            self.assertEqual(oncc.compare(args), 0)
        # the command line reaches it (not the client, which every other first argument is)
        env = {k: v for k, v in os.environ.items() if k != "ISIM_AGX_SOCKET"}
        run = subprocess.run([sys.executable, "-B", oncc.__file__, "compare", "--cache", str(self.root / "cache"),
                              "--chip", chip, str(aot)], capture_output=True, text=True, env=env, timeout=60)
        self.assertEqual((run.returncode, run.stdout.split("\n")[-2]),
                         (0, "oncc: compare: 2 identical, 0 differ, 1 only in the AOT, 1 only in the cache "
                             "(not comparable)"))


if __name__ == "__main__":
    unittest.main()
