"""An app that is killed with GPU work on its way (host/metalhostd/vkmtl_client.h): its command buffers that have not reached
the GPU are dropped, so that no Lock of a surface they use waits for them, and other apps' work stays. vkmtl_client_test.c is
the bookkeeping alone. client_gone_test.c has real processes, killed with SIGKILL 200 times, and a real mtlvk ($MTLVK, or the
tree's debug build; skipped without one); the server between them stands in for metalhostd, which only a phone runs, so the
last tests compare what it does with vkmtl.m and metalhostd.m. The same on a phone: touchlat -stress killed."""
import os
import pathlib
import re
import shutil
import subprocess
import tempfile
import unittest

from mtlvk_case import MTLVK, MtlvkCase

HOST = pathlib.Path(__file__).resolve().parents[3] / "host"
ROUNDS = int(os.environ.get("CLIENT_GONE_ROUNDS", 200))


def build(source, exe, *flags):
    subprocess.run(["cc", "-std=gnu11", "-O1", "-g", "-Wall", "-Werror", *flags, "-o", exe, HOST / "metalhostd" / source, "-lpthread"], check=True)


@unittest.skipUnless(shutil.which("cc"), "no host C compiler")
class Bookkeeping(unittest.TestCase):
    def test_an_apps_queues(self):
        for sanitizer in ("address,undefined", "thread"):
            with self.subTest(sanitizer), tempfile.TemporaryDirectory() as d:
                build("vkmtl_client_test.c", f"{d}/test", f"-fsanitize={sanitizer}")
                r = subprocess.run([f"{d}/test"], capture_output=True, text=True, timeout=120)
                self.assertEqual((r.returncode, r.stdout), (0, "vkmtl_client_test: PASS\n"), r.stderr)


@unittest.skipUnless(shutil.which("cc") and MTLVK.is_file(), "no host C compiler, or no mtlvk")
class Killed(MtlvkCase):
    def killed(self, rounds, *how):
        build("client_gone_test.c", self.dir / "gone")
        return subprocess.run([self.dir / "gone", self.dir, self.dir / "s", str(rounds), *how], capture_output=True, text=True, timeout=60 + 2 * rounds)

    def test_no_lock_waits_for_it(self):
        r = self.killed(ROUNDS)
        self.assertEqual((r.returncode, r.stdout.splitlines()[-1]), (0, "ok"), r.stdout + r.stderr)
        self.assertRegex(r.stdout, rf"(?m)^{ROUNDS} kills; Locks after them: median ")
        self.assertNotIn(" FAILED after ", self.log.read_text(errors="replace"))  # dropped, not failed (hang.rs)

    def test_it_finds_a_server_that_forgets(self):
        """without the fix each Lock takes its second, and the counts stay"""
        r = self.killed(1, "forgets")
        self.assertEqual(r.returncode, 1)
        self.assertIn("FAILED round 1", r.stdout)


class Agree(unittest.TestCase):
    def setUp(self):
        self.vkmtl = (HOST / "metalhostd/vkmtl.m").read_text()
        self.main = (HOST / "metalhostd/metalhostd.m").read_text()

    def body(self, name, text=None):
        found = re.findall(r"^" + re.escape(name) + r".*?^\}\n", text or self.vkmtl, re.M | re.S)
        self.assertEqual(len(found), 1, name)
        return found[0]

    def order(self, text, *parts):
        at = -1
        for p in parts:
            self.assertEqual(text.count(p), 1, p)
            self.assertGreater(text.index(p), at, p)
            at = text.index(p)

    def test_vkmtl(self):
        self.order(self.body("- (void)vkFlush {"), "pthread_mutex_lock(&_order.lock);", "vkmtl_turn_next(&_order, &drop)",
                   "if (drop && !c->_refused) {", 'c->_refused = strdup("its app is gone");', "c->_refusedIn = VKMTL_CARRY_NO_ENCODER;",
                   "[c vkSend];", "pthread_mutex_unlock(&_order.lock);")
        # refused: it ends here, before anything of it could go to mtlvk
        self.order(self.body("- (void)vkSend {"), "if (_refused) {", "vk_cb_done(_vkid, MTLCommandBufferStatusError", "return;", "runs_sent(&g_runs", "vk_send(VKMTL_CB_COMMIT")
        self.order(self.body("- (void)commit {"), "[self vkCountSurfaces];", "[_queue vkEnqueue:self];", "_turn.ready = YES;", "[_queue vkFlush];", "vk_watch_clients();")
        self.order(self.body("static void vk_queue_drop("), "[q vkFlush];", "if (g_vk_abandon) vk_send(VKMTL_QUEUE_ABANDON, &q->_vkid, 8);")
        self.order(self.body("void VKMTLClientGone("), "vkmtl_client_end(client, vk_queue_drop)", "vk_event_waits_end(client);")
        self.assertIn("vkmtl_queue_begin(&_order, t_client, self);", self.vkmtl)
        self.assertIn("- (void)dealloc { vkmtl_queue_end(&_order); vk_send(VKMTL_OBJ_DEL, &_vkid, 8);", self.vkmtl)
        self.assertIn(".client = t_client }", self.vkmtl)
        self.assertIn("while (!w.status && g_sock >= 0 && !vkmtl_client_gone(w.client)) {", self.vkmtl)
        self.assertIn("g_vk_abandon = (features & VKMTL_FEATURE_QUEUE_ABANDON) != 0;", self.vkmtl)

    def test_only_a_dead_process_is_taken_for_gone(self):
        watch = self.body("static void vk_watch_clients(void) {")
        self.assertIn("kill(of[i]->pid, 0) != 0 && errno == ESRCH", watch)
        self.assertIn("if (c && c->found && ", watch)
        self.assertIn("client->found = client->pid > 0 && (kill(client->pid, 0) == 0 || errno != ESRCH);", self.body("static xpc_handler_t for_client(", self.main))
        self.assertEqual(self.vkmtl.count("VKMTLClientGone("), 2)  # there, and its definition

    def test_metalhostd(self):
        self.order(self.body("static xpc_handler_t for_client(", self.main), "e == XPC_ERROR_CONNECTION_INVALID", "if (ended) VKMTLClientGone(client);",
                   "VKMTLClientEnter(client);", "h(e);", "VKMTLClientEnter(before);", "vkmtl_client_release(client); client = NULL;")
        self.assertIn("xpc_handler_t hc = for_client(h);", self.body("static void guarded_set_event_handler(", self.main))
        self.assertIn('VKMTLRebind("MTLSimImplementation", real_handoff_reply, (void*)client_handoff_reply)', self.main)

    def test_the_protocol(self):
        header = (HOST / "metalhostd/vkmtl_proto.h").read_text()
        rust = (HOST.parent / "linux/mtlvk/src/proto.rs").read_text()
        self.assertIn("VKMTL_QUEUE_ABANDON = 133,", header)
        self.assertIn("pub const QUEUE_ABANDON: u32 = 133;", rust)
        self.assertIn("#define VKMTL_FEATURE_QUEUE_ABANDON 0x80u\n", header)
        self.assertIn("pub const FEATURE_QUEUE_ABANDON: u32 = 0x80;\n", rust)
        script = (HOST.parent / "build/mac-build-arm64-shims.sh").read_text()
        self.assertIn(" vkmtl_client.h ", next(ln for ln in script.splitlines() if "vkmtl.m vkmtl_proto.h" in ln))


if __name__ == "__main__":
    unittest.main()
