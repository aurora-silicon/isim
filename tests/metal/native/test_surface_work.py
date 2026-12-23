"""The GPU work in flight on each IOSurface, for iosurfaced's Lock (host/iosurfaced/surf_work.h): tests/surf_work_test.c
beside it, built with the host's C compiler and run here, so discover runs it. A Lock waits for all work from before it that
is at the GPU, for what is not there yet a second at most, and for nothing after it; and what a program that was killed had
counted holds nobody. tests/lock_wait_test.c runs iosurfaced.m's own waiting, metalhostd/vkmtl_runs_test.c says which command
buffers count as at the GPU. And the files that take part agree."""
import pathlib
import re
import shutil
import subprocess
import tempfile
import tomllib
import unittest

ROOT = pathlib.Path(__file__).resolve().parents[3]
HOST = ROOT / "host"


def between(text, first, last):
    """from `first` up to `last`, each of which is there once"""
    assert text.count(first) == text.count(last) == 1, (first, last)
    return text[text.index(first):text.index(last)]


@unittest.skipUnless(shutil.which("cc"), "no host C compiler")
class Programs(unittest.TestCase):
    def run_c(self, source, *flags):
        with tempfile.TemporaryDirectory() as d:
            exe = f"{d}/test"
            subprocess.run(["cc", "-std=gnu11", "-O1", "-Wall", "-Werror", *flags, "-o", exe, HOST / source], check=True)
            r = subprocess.run([exe, d], capture_output=True, text=True, timeout=120)
        self.assertEqual((r.returncode, r.stdout.split("\n")[0]), (0, r.stdout.strip()), r.stdout + r.stderr)
        return r

    def test_surf_work(self):
        self.assertEqual(self.run_c("iosurfaced/tests/surf_work_test.c").stdout, "ok\n")

    def test_which_run_without_help(self):
        self.assertEqual(self.run_c("metalhostd/vkmtl_runs_test.c").stdout, "vkmtl_runs_test: PASS\n")

    def test_a_waiting_lock(self):
        """iosurfaced.m's own text: the waiting, the Lock request and what a peer's end does"""
        src = (HOST / "iosurfaced/iosurfaced.m").read_text()
        wait = between(src, "#define kIOSurfaceLockAvoidSync 2\n", "\nstatic void handle(")
        self.assertEqual(wait.count("^{ lockPoll(w); }"), 1)
        case = between(src, "\tcase 4:  // Lock\n", "\tcase 5:  // Unlock\n")
        gone = re.search(r"^\s*for \(lock_wait\* w = gWaits; .*w->peer == peer.*\n", src, re.M)[0]
        text = (wait.replace("typedef struct lock_wait {", "struct lock_wait {").replace("\n} lock_wait;", "\n};\ntypedef struct lock_wait lock_wait;")
                .replace("^{ lockPoll(w); }", "w") +
                "static void request(xpc_connection_t peer, xpc_object_t reply, uint32_t sid, xpc_object_t msg) {\n"
                "\tswitch (4) {\n" + case + "\t}\n\txpc_dictionary_set_uint64(reply, \"ErrorCode\", 0);\n"
                "\txpc_connection_send_message(peer, reply);\n\txpc_release(reply);\n}\n"
                "static void peer_gone(xpc_connection_t peer) {\n" + gone + "}\n")
        with tempfile.TemporaryDirectory() as d:
            pathlib.Path(d, "lock_wait.inc").write_text(text)
            r = self.run_c("iosurfaced/tests/lock_wait_test.c", f"-I{d}", "-fsanitize=address,undefined", "-fno-sanitize-recover")
        self.assertEqual(r.stdout, "ok\n")
        said = re.findall(r"answered after .*GPU", r.stderr)
        self.assertEqual(said, ["answered after 1.0 s, 1 command buffers have not reached the GPU"], r.stderr)


class Agree(unittest.TestCase):
    def test_metalhostd_says_where_each_command_buffer_is(self):
        """vkmtl.m, which only a phone runs: counted at the commit, moved with what vkmtl_runs.h says, taken back once done"""
        src = (HOST / "metalhostd/vkmtl.m").read_text()
        body = lambda name: re.search(r"^" + re.escape(name) + r".*?^\}\n", src, re.M | re.S)[0]
        self.assertLess(body("- (void)commit {").index("[self vkCountSurfaces];"), body("- (void)commit {").index("[_queue vkFlush];"))
        send = body("- (void)vkSend {")
        self.assertLess(send.index("runs_sent(&g_runs, &_runs);\n\tvk_surfaces_move();"), send.index("vk_send(VKMTL_CB_COMMIT"))
        done = body("- (void)finishWithStatus:")
        # what a failed one signalled is asked for before it leaves the list: what waits for that is at the GPU all along
        at = [done.index(line) for line in (
            "\tif (st != MTLCommandBufferStatusCompleted && !_refused) for (id o in [NSSet setWithArray:_keep])\n"
            "\t\tif ([o isKindOfClass:[VKMTLSharedEvent class]]) [o vkRunsValue:[o signaledValue]];\n",
            "\tpthread_mutex_lock(&g_runs_lock);\n",
            "\tfor (uint32_t i = 0; work && i < _nsurfs; i++) surf_work_done(work, SURF_WORK_METALHOSTD, _surfs[i]);\n",
            "\tif (runs_done(&g_runs, &_runs, st == MTLCommandBufferStatusCompleted)) vk_surfaces_move();\n",
            "\tfor (MTLCommandBufferHandler h in done) ",
            "\t[_keep removeAllObjects];\n")]
        self.assertEqual(at, sorted(at))
        # the rest, line by line: nothing here runs it
        for name, line in (
                ("- (void)setSignaledValue:", "\t[self vkRunsValue:v];\n"),
                ("- (void)vkRunsValue:", "\tif (runs_set(&g_runs, &_runs, v)) vk_surfaces_move();\n"),
                ("- (void)vkPoint:", "\t_runs.points[_runs.n++] = (runs_point){ &((VKMTLSharedEvent*)e)->_runs, v, signal };\n"),
                ("- (void)vkPoint:", "\t_runs.waits += !signal;\n"),
                ("static void vk_surfaces_move(void) {", "\tif (work) for (runs_cb* c = g_runs.first; c; c = c->next) {\n"),
                ("static void vk_surfaces_move(void) {", " cb->_surfs[i] = surf_work_move(work, cb->_surfs[i], c->runs);\n"),
                ("static void vk_surfaces_lost(void) {", "\tif (work) surf_work_clear(work, SURF_WORK_METALHOSTD);\n")):
            self.assertIn(line, body(name), name)
        self.assertRegex(src, r"\n\tvk_surfaces_lost\(\);\n")
        for name, signal in (("- (void)encodeSignalEvent:", "YES"), ("- (void)encodeWaitForEvent:(id<MTLEvent>)e value:(uint64_t)v {", "NO"),
                             ("- (void)encodeWaitForEvent:(id<MTLEvent>)e value:(uint64_t)v timeout:", "NO")):
            self.assertIn(f"[self vkPoint:e value:v signal:{signal}];", body(name))
        self.assertEqual(src.count("VKMTL_C_SIGNAL"), 1)
        self.assertEqual(len(re.findall(r"addCommand:VKMTL_C_WAIT\b", src)), 2)

    def test_a_move_counts_before_it_takes_back(self):
        """else a Lock that looks in between finds the work in neither place, which no test here can be sure to meet"""
        src = (HOST / "iosurfaced/surf_work.h").read_text()
        move = between(src, "static inline uint32_t surf_work_move(", "// For iosurfaced: how many command buffers")
        self.assertLess(move.index("atomic_fetch_add("), move.index("surf_work_done(t, SURF_WORK_METALHOSTD, added);"))

    def test_every_program_has_the_headers(self):
        script = (ROOT / "build/mac-build-arm64-shims.sh").read_text()
        with open(ROOT / "tests/ci/guest-binaries.toml", "rb") as fh:
            groups = {g["name"]: g for g in tomllib.load(fh)["group"]}
        for f, tar, group in (("simfb/simfb.c", "simfb.c simfb_hold.h", "simfb"),
                              ("metalhostd/vkmtl.m", "vkmtl.m vkmtl_proto.h", "metalhostd"),
                              ("iosurfaced/iosurfaced.m", "iosurfaced.m", None)):
            self.assertIn('#include "surf_work.h"\n', (HOST / f).read_text(), f)
            ship = next(ln for ln in script.splitlines() if "tar cf - " in ln and tar in ln)
            self.assertRegex(ship, r'-C "\$X/host/iosurfaced" (iosurfaced\.m )?surf_work\.h \|', f)
            if group:
                self.assertIn("host/iosurfaced/surf_work.h", groups[group]["sources"])
            if group == "metalhostd":
                self.assertIn(" vkmtl_runs.h ", ship)


if __name__ == "__main__":
    unittest.main()
