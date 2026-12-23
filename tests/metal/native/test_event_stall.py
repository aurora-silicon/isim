"""A command buffer that has to wait inside mtlvk (its commands read what the GPU wrote before them: an execution, reset or
copy of a GPU-encoded indirect command buffer; a sparse mapping) must hold up nobody else (linux/mtlvk/src/conn/hold.rs).
One mtlvk connection carries every app of a phone: here the queue WAITS is one app's and OTHER another's. $MTLVK, or the tree's
debug build; the CPU driver will do."""
import json
from pathlib import Path
import shutil
import socket
from struct import pack, unpack_from
import subprocess
import time
import unittest

from mtlvk_case import MTLVK, MtlvkCase
import wire

CB_DONE, QUEUE_ABANDON = 100, 133
COMPLETED, FAILED = 4, 5
INTERNAL, TIMEOUT = 1, 2  # MTLCommandBufferError
DISPATCH = 1 << 5  # MTLIndirectCommandTypeConcurrentDispatch
WAITS, OTHER, ICB, BUFFER = 0x11, 0x12, 0x31, 0x32
EVENT, SECOND, THIRD = 0x21, 0x22, 0x23
PATIENCE = 5  # s; what is asked for takes some ms


def wait(event, value, limit_ms=None):
    limit = b"" if limit_ms is None else pack("<Q", limit_ms * 1000000)
    return wire.cmd(wire.C_WAIT, pack("<QQ", event, value) + limit)


def signal(event, value):
    return wire.cmd(wire.C_SIGNAL, pack("<QQ", event, value))


def fill(offset, byte):
    return wire.cmd(wire.C_FILL, pack("<QQQII", BUFFER, offset, 64, byte, 0))


UNKNOWN = wire.cmd(9999)


class Stall(MtlvkCase):
    def setUp(self):
        super().setUp()
        for q in (WAITS, OTHER):
            self.queue(q)
        for e in (EVENT, SECOND, THIRD):
            self.send(wire.EVENT_NEW, pack("<QII", e, 1, 0))
        self.new_icb()
        self.ended, self.errors = {}, {}

    def new_icb(self):
        self.succeeds(wire.ICB_NEW, pack("<Q", ICB) + wire.icb_desc(DISPATCH, 4, max_kernel=2))
        self.succeeds(wire.ICB_GPU, pack("<Q", ICB))  # a kernel may encode it from now on: its commands are in GPU memory

    def succeeds(self, op, body):
        reply = self.ask(op, body)
        self.assertEqual(unpack_from("<i", reply)[0], 0, reply)
        return reply

    def queue(self, q):
        self.send(wire.QUEUE_NEW, pack("<Q", q))

    def commit(self, queue, cb, *commands):
        self.send(wire.CB_COMMIT, pack("<QQII", queue, cb, len(commands), 0) + b"".join(commands))

    def set(self, event, value):
        self.send(wire.EVENT_SET, pack("<QQ", event, value))

    def value(self, event):
        return unpack_from("<Q", self.ask(wire.EVENT_GET, pack("<Q", event)))[0]

    def receive(self, until):
        """Every end on the way counts, whatever is waited for."""
        def seen(op, seq):
            self.last = op
            return op == CB_DONE or until(op, seq)
        while True:
            body = super().receive(seen)
            if self.last == CB_DONE:
                cb, status, error = unpack_from("<QII", body)
                self.assertNotIn(cb, self.ended, "ended twice")
                self.ended[cb], self.errors[cb] = status, error
            if until(self.last, None):
                return body

    def ask(self, op, body, until=None):
        return super().ask(op, body, until or (lambda o, _: o == op | 0x80000000))

    def ends(self, *cbs, patience=PATIENCE):
        """Which of these command buffers end in time, with their status."""
        end = time.monotonic() + patience
        try:
            while not set(cbs) <= self.ended.keys() and time.monotonic() < end:
                self.sock.settimeout(max(end - time.monotonic(), .01))
                self.receive(lambda op, _: op == CB_DONE)
        except socket.timeout:
            pass
        self.sock.settimeout(60)
        return {cb: self.ended[cb] for cb in cbs if cb in self.ended}

    def stops(self):
        """A command that mtlvk can only carry out once all before it is done."""
        return wire.icb_blit_reset(ICB, 0, 4)

    def goes_on(self, cb=100):
        self.commit(OTHER, cb)
        self.assertEqual(self.ends(cb), {cb: COMPLETED}, "another queue's command buffer is held up")
        self.ask(wire.SYNC, b"")  # and so are requests with an answer


@unittest.skipUnless(MTLVK.is_file(), f"no mtlvk at {MTLVK}")
class EventStall(Stall):
    def test_an_event_alone(self):
        """nothing to read: this always worked"""
        self.commit(WAITS, 1, wait(EVENT, 1))
        self.goes_on()

    def test_signalled_by_the_cpu(self):
        self.commit(WAITS, 1, wait(EVENT, 1), self.stops())
        self.goes_on()
        self.assertEqual(self.ends(1, patience=.2), {}, "it did not wait for its event")
        self.set(EVENT, 1)
        self.assertEqual(self.ends(1), {1: COMPLETED})

    def test_signalled_by_a_later_commit(self):
        """legal in Metal, and everything of it is one app's own"""
        self.commit(WAITS, 1, wait(EVENT, 1), self.stops())
        self.commit(OTHER, 2, signal(EVENT, 1))
        self.assertEqual(self.ends(1, 2), {1: COMPLETED, 2: COMPLETED})

    def test_behind_one_that_waits(self):
        self.commit(WAITS, 1, wait(EVENT, 1))
        self.commit(WAITS, 2, self.stops())
        self.commit(WAITS, 3)
        self.goes_on()
        self.set(EVENT, 1)
        self.assertEqual(self.ends(1, 2, 3), {1: COMPLETED, 2: COMPLETED, 3: COMPLETED})
        self.assertEqual([cb for cb in self.ended if cb < 100], [1, 2, 3], "a queue's order")

    def test_its_app_is_gone(self):
        """what the queue had is dropped, also what waited here; what it is given afterwards is not"""
        self.commit(WAITS, 1, wait(EVENT, 1), self.stops(), signal(SECOND, 1))
        self.commit(WAITS, 2, signal(SECOND, 2))
        self.send(QUEUE_ABANDON, pack("<Q", WAITS))
        self.commit(WAITS, 3)
        self.assertEqual(self.ends(1, 2, 3), {1: FAILED, 2: FAILED, 3: COMPLETED})
        self.assertEqual([cb for cb in self.ended], [1, 2, 3], "a queue's order")
        self.assertEqual(self.value(SECOND), 0, "a dropped command buffer's signal landed")
        self.goes_on()

    def test_the_signal_is_refused(self):
        """the command buffer that would signal fails before the GPU has it, and nobody else signals for now"""
        self.commit(WAITS, 1, wait(EVENT, 1), self.stops())
        self.commit(OTHER, 2, signal(EVENT, 1), UNKNOWN)
        self.assertEqual(self.ends(2), {2: FAILED})
        self.goes_on()
        self.assertEqual(self.ends(1, patience=.2), {}, "it did not wait for its event")
        self.set(EVENT, 1)
        self.assertEqual(self.ends(1), {1: COMPLETED})

    def test_the_signal_gives_up(self):
        """the command buffer that would signal was committed, and fails after that: its own wait is over its limit"""
        self.commit(OTHER, 2, wait(SECOND, 1, limit_ms=300), signal(EVENT, 1))
        self.commit(WAITS, 1, wait(EVENT, 1), self.stops())
        self.queue(0x13)
        self.commit(0x13, 3)
        self.assertEqual(self.ends(3, 2), {3: COMPLETED, 2: FAILED})
        self.assertEqual(self.errors[2], TIMEOUT)
        self.goes_on()
        self.set(EVENT, 1)
        self.assertEqual(self.ends(1), {1: COMPLETED})

    def test_a_wait_with_a_limit(self):
        self.commit(WAITS, 1, wait(EVENT, 1, limit_ms=1000), self.stops(), signal(SECOND, 1))
        self.commit(WAITS, 2)
        self.goes_on()
        self.assertEqual(list(self.ended), [100], "the others waited for the limit")
        self.assertEqual(self.ends(1, 2), {1: FAILED, 2: COMPLETED})
        self.assertEqual((self.errors[1], self.value(SECOND)), (TIMEOUT, 0))

    def test_two_queues_hand_over(self):
        """each waits for what the other signals before its own stop"""
        self.commit(WAITS, 1, signal(EVENT, 1), wait(SECOND, 1), self.stops(), signal(THIRD, 1))
        self.commit(OTHER, 2, wait(EVENT, 1), self.stops(), signal(SECOND, 1), wait(THIRD, 1), self.stops())
        self.assertEqual(self.ends(1, 2), {1: COMPLETED, 2: COMPLETED})

    def test_a_busy_queue_signals(self):
        """the signal is committed, on a queue with work on the GPU, and that command buffer itself waits for more"""
        big = 64 << 20
        self.succeeds(wire.BUF_NEW, pack("<QQQQII", BUFFER, big, 0, 0, 0, 1))
        busy = range(10, 14)
        for cb in busy:
            self.commit(OTHER, cb, *(wire.cmd(wire.C_FILL, pack("<QQQII", BUFFER, 0, big, n, 0)) for n in range(12)))
        self.commit(OTHER, 2, signal(EVENT, 1), wait(SECOND, 1))
        self.commit(WAITS, 1, wait(EVENT, 1), self.stops())
        self.queue(0x13)
        self.commit(0x13, 3)
        self.assertEqual(self.ends(*busy, 1, 3, patience=15), dict.fromkeys((*busy, 1, 3), COMPLETED), "what can run stands still")
        self.assertNotIn(2, self.ended, "it did not wait for its event")
        self.set(SECOND, 1)
        self.assertEqual(self.ends(2), {2: COMPLETED})

    def test_all_of_it_runs(self):
        """the commands before the wait, between the wait and the stop, and after the stop, in this order"""
        self.succeeds(wire.BUF_NEW, pack("<QQQQII", BUFFER, 256, 0, 0, 0, 1))
        self.commit(WAITS, 1, fill(0, 1), fill(64, 1), fill(128, 1), wait(EVENT, 1), fill(64, 2), self.stops(), fill(128, 3), self.stops(), fill(192, 4),
                    signal(SECOND, 7))
        self.commit(WAITS, 2, fill(0, 5))
        self.goes_on()
        self.assertEqual(self.value(SECOND), 0)
        self.set(EVENT, 1)
        self.assertEqual(self.ends(1, 2), {1: COMPLETED, 2: COMPLETED})
        got = self.succeeds(wire.BUF_READ, pack("<QQQ", BUFFER, 0, 256))[8:]
        self.assertEqual([set(got[at:at + 64]) for at in range(0, 256, 64)], [{5}, {2}, {3}, {4}])
        self.assertEqual(self.value(SECOND), 7)

    def test_its_objects_are_gone(self):
        """metalhostd keeps what a command buffer uses until it ends; one that does not gets an error, and nobody else notices"""
        new = {ICB: self.new_icb, BUFFER: lambda: self.succeeds(wire.BUF_NEW, pack("<QQQQII", BUFFER, 256, 0, 0, 0, 1)), WAITS: lambda: self.queue(WAITS)}
        new[BUFFER]()
        # its queue: the command buffer put aside has it already, the one behind does not
        ends = {ICB: (COMPLETED if type(self) is SparseStall else FAILED, COMPLETED), BUFFER: (FAILED, COMPLETED), WAITS: (COMPLETED, FAILED)}
        for value, (lost, (first, second)) in enumerate(ends.items(), 1):
            with self.subTest(hex(lost)):
                self.ended = {}
                self.commit(WAITS, 1, wait(EVENT, value), fill(0, 1), self.stops(), self.stops(), fill(64, 1))
                self.commit(WAITS, 2)
                self.goes_on()
                self.send(wire.OBJ_DEL, pack("<Q", lost))
                self.goes_on(101)
                self.set(EVENT, value)
                self.assertEqual(self.ends(1, 2), {1: first, 2: second})
                new[lost]()
                self.goes_on(102)

    def test_many_at_once(self):
        """200 queues of three, each behind a value of its own; one signal lets half of them go, and the rest stay"""
        queues = range(200)
        for q in queues:
            self.queue(0x1000 + q)
            self.commit(0x1000 + q, 1000 + 3 * q, wait(EVENT, q + 1), self.stops())
            self.commit(0x1000 + q, 1001 + 3 * q)
            self.commit(0x1000 + q, 1002 + 3 * q, self.stops(), signal(SECOND, q + 1))
        self.goes_on()
        of = {q: [1000 + 3 * q + i for i in range(3)] for q in queues}
        self.set(EVENT, 100)
        first = [cb for q in queues[:100] for cb in of[q]]
        self.assertEqual(self.ends(*first, patience=30), dict.fromkeys(first, COMPLETED))
        self.goes_on(101)
        self.assertEqual(len(self.ended), len(first) + 2, "one ended before its event had its value")
        self.set(EVENT, 200)
        self.assertEqual(len(self.ends(*(cb for q in queues for cb in of[q]), patience=30)), 600)
        order = {cb: n for n, cb in enumerate(self.ended)}
        for q in queues:
            self.assertEqual(sorted(of[q], key=order.get), of[q], "a queue's order")
        self.assertEqual(self.value(SECOND), 200)

    def test_metalhostd_is_gone(self):
        """its connection ends with one held: the next one is served, and nothing of the old one comes"""
        self.commit(WAITS, 1, wait(EVENT, 1), self.stops())
        self.goes_on()
        self.sock.close()
        self.sock = socket.socket(socket.AF_UNIX)
        self.addCleanup(self.sock.close)
        self.sock.settimeout(60)
        self.sock.connect(str(self.dir / "s"))
        self.ended = {}
        self.ask(wire.HELLO, pack("<I", 2))
        self.queue(OTHER)
        self.goes_on()
        self.assertEqual(self.ends(1, patience=.2), {})


class SparseStall(EventStall):
    """The same with a sparse mapping for the stop, on a device that has them."""
    HEAP, SPARSE, PAGE = 0x41, 0x42, 16384

    def setUp(self):
        super().setUp()
        hello = self.ask(wire.HELLO, pack("<I", 2))
        if not unpack_from("<I", hello, 32 + unpack_from("<I", hello, 28)[0])[0] & wire.FEATURE_SPARSE:
            self.skipTest("this device has no sparse buffers")
        self.new_sparse()

    def new_sparse(self):
        self.succeeds(wire.SPARSE_POOL_NEW, wire.sparse_pool_new(self.HEAP, 1 << 20, self.PAGE, 2))
        self.succeeds(wire.SPARSE_BUF_NEW, wire.sparse_buf_new(self.SPARSE, 1 << 16, self.PAGE))

    def stops(self):
        return wire.cmd(wire.C_SPARSE_BUFFER, pack("<IIQQQQQQ", 1, 0, self.SPARSE, self.HEAP, 0, 0, 1, 0))

    def test_beside_one_that_waits(self):
        """a mapping of another app, which waits for no event: what waits for one is not in its way"""
        self.commit(WAITS, 1, wait(EVENT, 1))
        self.commit(OTHER, 2, self.stops())
        self.assertEqual(self.ends(2), {2: COMPLETED})
        self.goes_on()
        self.set(EVENT, 1)
        self.assertEqual(self.ends(1), {1: COMPLETED})

    def test_after_metalhostd_is_gone(self):
        """nor what a connection left behind that has ended"""
        third = 0x14
        self.queue(third)
        self.commit(third, 3, wait(SECOND, 1))
        self.test_metalhostd_is_gone()
        self.new_sparse()
        self.commit(OTHER, 4, self.stops())
        self.assertEqual(self.ends(4), {4: COMPLETED})


LAYER = Path(__file__).with_name("vk_fails.c")


@unittest.skipUnless(MTLVK.is_file() and shutil.which("cc") and Path("/usr/include/vulkan/vk_layer.h").is_file(), "no mtlvk, C compiler or Vulkan headers")
class VulkanFails(Stall):
    """A call of the driver fails while a command buffer is put aside (vk_fails.c)."""

    def env(self):
        lib = self.dir / "libvk_fails.so"
        subprocess.run(["cc", "-std=gnu11", "-O1", "-Wall", "-Werror", "-fvisibility=hidden", "-shared", "-fPIC", "-o", lib, LAYER], check=True)
        layer = {"name": "VK_LAYER_ISIM_fails", "type": "GLOBAL", "library_path": str(lib), "api_version": "1.4.0", "implementation_version": "1",
                 "description": "fails on request"}
        (self.dir / "fails.json").write_text(json.dumps({"file_format_version": "1.2.0", "layer": layer}))
        return {"VK_ADD_LAYER_PATH": str(self.dir), "VK_INSTANCE_LAYERS": layer["name"], "VK_FAILS": str(self.dir / "now"),
                "VK_LOADER_LAYERS_ALLOW": layer["name"]}  # also where VK_LOADER_LAYERS_DISABLE keeps out this machine's own

    def vulkan_fails(self, *what):
        """from now on; nothing: no more"""
        (self.dir / "now").unlink(missing_ok=True)
        if what:
            (self.dir / "then").write_text(*what)
            (self.dir / "then").rename(self.dir / "now")

    def test_a_commit_fails(self):
        """of the part before the stop, and of the rest after it: that command buffer fails, and its signal never comes"""
        self.succeeds(wire.BUF_NEW, pack("<QQQQII", BUFFER, 256, 0, 0, 0, 1))
        self.vulkan_fails("end")
        self.commit(OTHER, 1, fill(0, 1), self.stops(), signal(EVENT, 1))
        self.assertEqual(self.ends(1), {1: FAILED})
        self.vulkan_fails()
        self.commit(WAITS, 2, wait(EVENT, 1), self.stops(), fill(0, 1), signal(SECOND, 1))
        self.goes_on()
        self.vulkan_fails("end")
        self.set(EVENT, 1)
        self.assertEqual(self.ends(2), {2: FAILED})
        self.vulkan_fails()
        self.commit(WAITS, 3, wait(SECOND, 1), self.stops())
        self.goes_on(101)
        self.set(SECOND, 1)
        self.assertEqual(self.ends(3), {3: COMPLETED})

    def loses_the_device(self):
        """mtlvk says so and ends, as ever (hang.rs)"""
        self.succeeds(wire.BUF_NEW, pack("<QQQQII", BUFFER, 256, 0, 0, 0, 1))
        self.vulkan_fails("lost")
        self.commit(OTHER, 2, fill(0, 1), self.stops())
        self.assertEqual(self.process.wait(PATIENCE), 3)
        self.assertIn("DEVICE LOST", self.log.read_text(errors="replace"))

    def test_the_device_is_lost(self):
        """while the loop waits for the GPU"""
        self.loses_the_device()

    def test_the_device_is_lost_with_one_put_aside(self):
        self.commit(WAITS, 1, wait(EVENT, 1), self.stops())
        self.goes_on()
        self.loses_the_device()


if __name__ == "__main__":
    unittest.main()
