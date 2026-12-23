#!/usr/bin/env python3
"""Finds the Metal pipelines and commands that iSim's native path refuses, on a Linux PC with no Apple GPU.

A phone on a PC draws through the translating mtlvk, which takes shaders the native path refuses. `watch` puts itself
between that phone's metalhostd and mtlvk. The phone's mtlvk still draws and answers. A copy of every message also goes
to a native-agx mtlvk, which asks the compiler worker, imports the reply into an x86 build of Borealis and records the
command buffers, exactly as on a Mac. Its driver runs on Mesa's no-op DRM shim with the profile of an M5 Pro (G17S): it
stops at the submit, and no GPU is opened. So whatever an app or a test does on the phone is also asked of the native
path, and tests that are added later are covered with no change here or in the product.

  refusals.py watch OUT --socket SOCK --mtlvk NATIVE --icd DRIVER.so --shim SHIM.so --payload ONCC [--device-answers]
      SOCK: the socket the running phone's mtlvk listens on (X86SIM_MTLVK_SOCKET). It is renamed to SOCK.drawn while
      this runs and put back at the end (SIGTERM). Clients connected before keep their connection: restart metalhostd.
      --device-answers: metalhostd gets the native mtlvk's HELLO, so apps see the M5's features and take the paths they
      take there. A request the phone's mtlvk fails is then answered with the native one's reply. Without it apps see
      the PC's own answers, and nothing the phone draws or answers changes.
  refusals.py stamp OUT < CONSOLE        passes a console through and keeps its lines with their times (`report` then
                                         names the test that was running)
  refusals.py replay OUT NEW --mtlvk ... --payload ...
      the messages of an earlier watch again, with no phone: for a new worker or driver. Memory a phone shared is zeros.
  refusals.py report OUT [--json]        every distinct refusal, its count, its smallest shader, where it came from

OUT: messages.bin (every message, without texture and buffer contents), events.jsonl (each failed reply and command
buffer), native.log (the native mtlvk's log with times), requests.jsonl and requests/ (each compiler request and its
answer), libs/ (each metallib an app loaded).
"""
import argparse
import array
import collections
import hashlib
import json
import os
import queue
import re
import signal
import socket
import struct
import subprocess
import sys
import threading
import time
from pathlib import Path

REPLY = 0x80000000
HELLO, BUF_NEW, OBJ_DEL, TEX_NEW, TEX_REPLACE, CB_COMMIT, BUF_WRITE = 1, 2, 3, 4, 5, 8, 12
LIB_NEW, FUNC_NEW, CPS_NEW, RPS_NEW, TILE_RPS_NEW, MESH_RPS_NEW, CPS_LINK = 15, 16, 17, 19, 45, 60, 70
CPS_NEW_LINKED, EV_CB_DONE = 50, 100
OPS = {2: "BUF_NEW", 4: "TEX_NEW", 15: "LIB_NEW", 16: "FUNC_NEW", 17: "CPS_NEW", 18: "SAMPLER_NEW", 19: "RPS_NEW",
       20: "DSS_NEW", 21: "TEX_NEW_BUF", 22: "TEX_VIEW", 23: "ICB_NEW", 26: "ICB_GPU", 27: "PSO_RID", 36: "AS_NEW",
       38: "IFT_NEW", 39: "IFT_SET", 40: "IFT_SET_BUFFER", 45: "TILE_RPS_NEW", 50: "CPS_NEW_LINKED", 51: "VFT_NEW",
       52: "VFT_SET", 53: "RPS_LINKED", 54: "VFT_NEW_RENDER", 60: "MESH_RPS_NEW", 70: "CPS_LINK", 71: "RPS_LINK",
       72: "LINK_REACH", 73: "TS_INFO", 76: "SPARSE_POOL_NEW", 77: "SPARSE_TEX_NEW", 78: "SPARSE_BUF_NEW", 90: "RRM_NEW"}
# Where each pipeline's payload names its functions, after its u64 id: {op: number of u64 function ids}.
PIPELINES = {CPS_NEW: 1, CPS_LINK: 1, CPS_NEW_LINKED: 1, RPS_NEW: 2, TILE_RPS_NEW: 1, MESH_RPS_NEW: 3}
# These may overtake a pipeline that still compiles. Any other message waits for it: it may name the pipeline, which
# the phone's mtlvk made at once.
FREE = {HELLO, BUF_NEW, TEX_NEW, TEX_REPLACE, BUF_WRITE, LIB_NEW, FUNC_NEW, 18, 20, 21, 22, *PIPELINES}
STATUS_FIRST = set(OPS) - {72}
REFUSAL = b"AGXR"


def read_exact(sock, n):
    parts = []
    while n:
        part = sock.recv(min(n, 1 << 20))
        if not part:
            raise EOFError
        parts.append(part)
        n -= len(part)
    return b"".join(parts)


def read_message(sock):
    """(op, seq, payload, fds) of the next message. mtlvk's framing: u32 op, u32 size, u64 seq, then the payload."""
    head, fds = b"", array.array("i")
    while len(head) < 16:
        data, control, _, _ = sock.recvmsg(16 - len(head), socket.CMSG_LEN(16 * 4), socket.MSG_CMSG_CLOEXEC)
        if not data:
            raise EOFError
        for level, kind, value in control:
            if level == socket.SOL_SOCKET and kind == socket.SCM_RIGHTS:
                fds.frombytes(value[:len(value) - len(value) % 4])
        head += data
    op, size, seq = struct.unpack("<IIQ", head)
    return op, seq, read_exact(sock, size), list(fds)


def send_message(sock, op, seq, payload, fds=()):
    data = memoryview(struct.pack("<IIQ", op, len(payload), seq) + payload)
    if fds:
        sent = sock.sendmsg([data], [(socket.SOL_SOCKET, socket.SCM_RIGHTS, array.array("i", fds))])
        data = data[sent:]
    sock.sendall(data)


def error_text(reply):
    """The {u32 length, text} that ends a failed reply, or ''."""
    for at in range(4, len(reply) - 3, 4):
        if struct.unpack_from("<I", reply, at)[0] == len(reply) - at - 4 > 0:
            return reply[at + 4:].decode("utf-8", "replace")
    return ""


class Out:
    """The files of one run."""

    def __init__(self, root):
        self.root = Path(root).absolute()
        self.root.mkdir(mode=0o700, parents=True, exist_ok=True)
        for d in ("libs", "requests"):
            (self.root / d).mkdir(exist_ok=True)
        self.lock = threading.Lock()
        self.messages = open(self.root / "messages.bin", "ab")

    def add(self, name, **event):
        line = json.dumps(dict(t=round(time.time(), 3), **event)) + "\n"
        with self.lock, open(self.root / name, "a") as f:
            f.write(line)

    def message(self, conn, op, seq, payload, sizes):
        kept = payload[:128] if op in (TEX_REPLACE, BUF_WRITE) else payload
        with self.lock:
            self.messages.write(struct.pack("<dIIQIIB", time.time(), conn, op, seq, len(payload), len(kept), len(sizes))
                                + b"".join(struct.pack("<Q", s) for s in sizes) + kept)
            self.messages.flush()


def messages(path):
    """(time, conn, op, seq, payload, fd sizes) of each message kept in PATH. Contents that were left out are zeros."""
    head = struct.Struct("<dIIQIIB")
    with open(path, "rb") as f:
        while len(h := f.read(head.size)) == head.size:
            t, conn, op, seq, size, kept, fds = head.unpack(h)
            sizes = struct.unpack(f"<{fds}Q", f.read(8 * fds))
            data = f.read(kept)
            if len(data) != kept:
                return
            yield t, conn, op, seq, data + bytes(size - kept), sizes


class Worker:
    """The compiler's socket as oncc.py serves it: one request per connection to end of file, answered by the payload's
    worker.py, at most JOBS at a time. Each request and its answer are kept."""

    def __init__(self, out, args):
        self.out, self.payload, self.chip = out, args.payload, args.chip
        self.turn, self.lock, self.busy = threading.Semaphore(args.jobs), threading.Lock(), {}
        self.kept = [d / "replies" for d in (args.cache or out.root / "cache", *args.corpus)]
        self.kept[0].mkdir(parents=True, exist_ok=True)
        self.path = out.root / "oncc.sock"
        self.path.unlink(missing_ok=True)
        self.sock = socket.socket(socket.AF_UNIX)
        self.sock.bind(str(self.path))
        self.sock.listen(256)
        threading.Thread(target=self.accept, daemon=True).start()

    def accept(self):
        while True:
            conn, _ = self.sock.accept()
            threading.Thread(target=self.one, args=(conn,), daemon=True).start()

    def one(self, conn):
        with conn:
            parts = []
            while part := conn.recv(1 << 20):
                parts.append(part)
            request = b"".join(parts)
            if request and not request.startswith(b"PFT1"):
                try:
                    conn.sendall(self.answer(request))
                except OSError:
                    pass  # the native mtlvk ended first; the answer is kept

    def answer(self, request):
        key = hashlib.sha256(request).hexdigest()
        with self.lock:
            done = self.busy.get(key)
            if owner := done is None:
                done = self.busy[key] = [threading.Event(), None]
        if owner:
            try:
                done[1] = self.compile(key, request)
            finally:
                done[0].set()
        done[0].wait()
        return done[1] or REFUSAL + b"Exhausted: the refusal check's own worker failed"

    def compile(self, key, request):
        kept = self.out.root / "requests" / key
        kept.write_bytes(request)
        for d in self.kept:
            if (reply := d / f"{key}.agx1").exists():
                self.out.add("requests.jsonl", request=key, ok=True, kept=True)
                return reply.read_bytes()
        command = [sys.executable, "-B", str(self.payload / "isim/tests/metal/native/worker.py"), self.chip,
                   "--mesa", str(self.payload / "mesa")]
        why = ""
        with self.turn:
            start = time.monotonic()
            for _ in range(3):
                try:
                    r = subprocess.run(command, input=request, capture_output=True, timeout=300)
                except subprocess.TimeoutExpired:
                    why = "Exhausted: a compile took 300 s"
                    continue
                if not r.returncode and r.stdout.startswith(b"AGX1" + bytes.fromhex(key)):
                    self.out.add("requests.jsonl", request=key, ok=True, seconds=round(time.monotonic() - start, 2))
                    new = self.kept[0] / f"{key}.new"
                    new.write_bytes(r.stdout)
                    new.rename(self.kept[0] / f"{key}.agx1")
                    return r.stdout
                said = r.stderr.decode("utf-8", "replace").strip().splitlines() or ["no reason"]
                why = said[-1].removeprefix("native AGX worker: ")
                if r.returncode == 1:
                    break
                why = f"Exhausted: {why}"
        self.out.add("requests.jsonl", request=key, ok=False, why=why, seconds=round(time.monotonic() - start, 2),
                     said=r.stderr.decode("utf-8", "replace")[-4000:] if not why.startswith("Exhausted: a c") else "")
        return REFUSAL + " ".join(why.split()).encode()[:1024]


def gpu_open(pid):
    """A GPU device file PID has open, or None."""
    try:
        for fd in os.listdir(f"/proc/{pid}/fd"):
            try:
                target = os.readlink(f"/proc/{pid}/fd/{fd}")
            except OSError:
                continue
            if target.startswith(("/dev/nvidia", "/dev/dri")):
                return target
    except OSError:
        pass
    return None


class Native:
    """The native mtlvk under the no-op DRM shim."""

    def __init__(self, args, out, worker):
        self.out = out
        base = out.root / "native"
        for d in ("cache", "failed", "aot"):
            (base / d).mkdir(parents=True, exist_ok=True)
        overlay = base / "overlay.json"
        overlay.write_text(json.dumps(dict(file_format_version="1.0.0", ICD=dict(library_path=str(args.icd), api_version="1.4.0"))))
        self.path = out.root / "native.sock"
        self.path.unlink(missing_ok=True)
        env = {k: v for k, v in os.environ.items() if not k.startswith(("ISIM_", "MTLVK", "VK_", "ASAHI_", "MESA_", "X86SIM_", "DYLD_"))}
        env.update(XDG_CACHE_HOME=f"{base}/cache", MTLVK_CACHE_ROOT=f"{base}/cache", MTLVK_FAILED_DIR=f"{base}/failed", MTLVK_IDLE_EXIT="0",
                   VK_DRIVER_FILES=str(overlay), VK_LOADER_LAYERS_DISABLE="~all~", MESA_SHADER_CACHE_DISABLE="true", ISIM_AGX_ICD=str(args.icd),
                   ISIM_AGX_CACHE=f"{base}/aot", ISIM_AGX_SOCKET=str(worker.path), ASAHI_SHIM_CHIP=args.shim_chip, LD_PRELOAD=str(args.shim),
                   PULSE_SERVER="/dev/null", PULSE_SINK="null", SDL_AUDIODRIVER="dummy")
        self.process = subprocess.Popen([str(args.mtlvk), str(self.path)], env=env, cwd=base, stdin=subprocess.DEVNULL,
                                        stdout=subprocess.PIPE, stderr=subprocess.STDOUT)
        self.up = threading.Event()
        threading.Thread(target=self.read_log, daemon=True).start()
        threading.Thread(target=self.guard, daemon=True).start()
        if not self.up.wait(120) or self.process.poll() is not None:
            raise SystemExit(f"the native mtlvk did not start: see {out.root}/native.log")

    def read_log(self):
        with open(self.out.root / "native.log", "a", errors="replace") as log:
            for line in self.process.stdout:
                line = line.decode("utf-8", "replace")
                log.write(f"{time.time():.3f} {line}")
                log.flush()
                if "mtlvk: listening on" in line:
                    self.up.set()
            code = self.process.wait()
            log.write(f"{time.time():.3f} native mtlvk ended: {code}\n")
        self.out.add("events.jsonl", what="ended", code=code)
        self.up.set()

    def guard(self):
        """The rule of the PC this runs on: no process of ours opens a GPU."""
        while self.process.poll() is None:
            if device := gpu_open(self.process.pid):
                self.process.kill()
                self.out.add("events.jsonl", what="gpu", device=device)
                print(f"REFUSED: the native mtlvk opened {device} and was killed", file=sys.stderr)
            time.sleep(0.5)

    def stop(self):
        """mtlvk may take no notice of SIGTERM while it still has work: it must not outlive the run."""
        self.process.terminate()
        try:
            self.process.wait(5)
        except subprocess.TimeoutExpired:
            self.process.kill()
            self.process.wait()

    def connect(self):
        s = socket.socket(socket.AF_UNIX)
        s.connect(str(self.path))
        return s


class Asked:
    """One client's messages to the native mtlvk and what it answers."""
    patience = 600                                            # seconds for the last answers once the client is gone

    def __init__(self, native, out, conn):
        self.sock, self.out, self.conn = native.connect(), out, conn
        self.queue, self.open = queue.SimpleQueue(), {}       # seq -> (op, time, payload)
        self.idle, self.alive = threading.Condition(), True
        self.replies, self.wanted = {}, set()
        self.functions, self.libraries, self.commits = {}, {}, {}
        self.running = set()                                  # command buffers sent whose EV_CB_DONE has not come
        self.threads = [threading.Thread(target=f, daemon=True) for f in (self.write, self.read)]
        for t in self.threads:
            t.start()

    def put(self, op, seq, payload, fds):
        self.queue.put((op, seq, payload, fds, time.time()))

    def close(self):
        self.queue.put(None)

    def note(self, op, payload):
        if op == LIB_NEW:
            data = payload[16:]
            digest = hashlib.sha256(data).hexdigest()
            self.libraries[struct.unpack_from("<Q", payload)[0]] = digest
            if not (path := self.out.root / "libs" / f"{digest}.metallib").exists():
                path.write_bytes(data)
        elif op == FUNC_NEW:
            func, lib, length, constants = struct.unpack_from("<QQII", payload)
            self.functions[func] = dict(name=payload[24:24 + length].decode("utf-8", "replace"), lib=self.libraries.get(lib), constants=constants)

    def write(self):
        try:
            while item := self.queue.get():
                op, seq, payload, fds, when = item
                self.note(op, payload)
                with self.idle:
                    while self.alive and op not in FREE and any(o in PIPELINES for o, _, _ in self.open.values()):
                        self.idle.wait()
                    if seq:
                        self.open[seq] = (op, when, payload[:256] if op not in PIPELINES else payload)
                    if op == CB_COMMIT:                       # it has no reply, only its event
                        self.running.add(struct.unpack_from("<QQ", payload)[1])
                if op == CB_COMMIT:
                    self.commits[struct.unpack_from("<QQ", payload)[1]] = when
                    self.out.add("events.jsonl", what="commit", conn=self.conn, cb=struct.unpack_from("<QQ", payload)[1], at=round(when, 3))
                if self.alive:
                    send_message(self.sock, op, seq, payload, fds)
                for fd in fds:
                    os.close(fd)
            with self.idle:                                   # the client is gone: let what it asked for finish
                self.idle.wait_for(lambda: not self.alive or not self.open and not self.running, self.patience)
                if self.alive and (self.open or self.running):
                    self.out.add("events.jsonl", what="unfinished", conn=self.conn, requests=len(self.open), cbs=sorted(self.running))
            self.sock.shutdown(socket.SHUT_RDWR)
        except OSError as e:
            self.out.add("events.jsonl", what="lost", conn=self.conn, why=str(e))

    def read(self):
        try:
            while True:
                op, seq, payload, _ = read_message(self.sock)
                if op & REPLY:
                    self.reply(op & ~REPLY, seq, payload)
                elif op == EV_CB_DONE:
                    cb, status, error = struct.unpack_from("<QII", payload)
                    with self.idle:
                        self.running.discard(cb)
                        self.idle.notify_all()
                    if status != 4:
                        self.out.add("events.jsonl", what="command buffer", conn=self.conn, cb=cb, at=round(self.commits.get(cb, 0), 3), error=error)
        except (EOFError, OSError):
            pass
        with self.idle:
            self.alive = False
            self.idle.notify_all()

    def reply(self, op, seq, payload):
        with self.idle:
            asked = self.open.pop(seq, None)
            if seq in self.wanted:
                self.replies[seq] = payload
            self.idle.notify_all()
        if not asked or op not in STATUS_FIRST or len(payload) < 4:
            return
        _, when, request = asked
        failed = struct.unpack_from("<i", payload)[0] != 0
        if op in PIPELINES or failed:
            ids = struct.unpack_from(f"<{1 + PIPELINES.get(op, 0)}Q", request) if len(request) >= 8 * (1 + PIPELINES.get(op, 0)) else (0,)
            self.out.add("events.jsonl", what="failed" if failed else "made", op=OPS.get(op, op), conn=self.conn, id=ids[0], at=round(when, 3),
                         functions=[self.functions.get(f) for f in ids[1:] if f], why=error_text(payload) if failed else None)

    def wait_reply(self, seq, seconds):
        with self.idle:
            self.idle.wait_for(lambda: seq in self.replies or not self.alive, seconds)
            self.wanted.discard(seq)
            return self.replies.pop(seq, None)


class Tee:
    """One metalhostd connection: the phone's mtlvk answers it, the native one gets a copy."""

    def __init__(self, client, drawn, native, out, conn, args):
        self.client, self.drawn, self.out, self.conn = client, drawn, out, conn
        self.device, self.patience = args.device_answers, args.patience
        self.asked, self.lock = Asked(native, out, conn), threading.Lock()
        self.ops = {}
        threading.Thread(target=self.down, daemon=True).start()
        threading.Thread(target=self.up, daemon=True).start()

    def down(self):
        try:
            while True:
                op, seq, payload, fds = read_message(self.client)
                sizes = [os.fstat(fd).st_size for fd in fds]
                self.out.message(self.conn, op, seq, payload, sizes)
                if self.device and seq:
                    self.ops[seq] = op
                    with self.asked.idle:
                        self.asked.wanted.add(seq)
                self.asked.put(op, seq, payload, [os.dup(fd) for fd in fds])
                send_message(self.drawn, op, seq, payload, fds)
                for fd in fds:
                    os.close(fd)
        except (EOFError, OSError):
            pass
        for s in (self.drawn, self.client):
            try:
                s.shutdown(socket.SHUT_RDWR)
            except OSError:
                pass
        self.asked.close()

    def up(self):
        try:
            while True:
                op, seq, payload, _ = read_message(self.drawn)
                asked = self.ops.pop(seq, None) if op & REPLY else None
                if asked is not None:
                    failed = asked in STATUS_FIRST and len(payload) >= 4 and struct.unpack_from("<i", payload)[0] != 0
                    if asked == HELLO or failed:
                        # on a thread of its own: the native mtlvk may still compile it
                        threading.Thread(target=self.device_reply, args=(op, seq, payload, asked), daemon=True).start()
                        continue
                    with self.asked.idle:
                        self.asked.wanted.discard(seq)
                        self.asked.replies.pop(seq, None)
                with self.lock:
                    send_message(self.client, op, seq, payload)
        except (EOFError, OSError):
            pass
        try:
            self.client.shutdown(socket.SHUT_RDWR)
        except OSError:
            pass

    def device_reply(self, op, seq, drawn, asked):
        reply = self.asked.wait_reply(seq, 600 if asked == HELLO else self.patience)
        if asked != HELLO:
            self.out.add("events.jsonl", what="drawn mtlvk failed", op=OPS.get(asked, asked), why=error_text(drawn),
                         native="late" if reply is None else "failed too" if struct.unpack_from("<i", reply)[0] else "answered")
        try:
            with self.lock:
                send_message(self.client, op, seq, reply or drawn)
        except OSError:
            pass


def watch(args):
    out = Out(args.out)
    drawn = args.socket.with_name(args.socket.name + ".drawn")
    if drawn.exists():
        raise SystemExit(f"{drawn} is there: another watch runs, or one died; move it back to {args.socket} first")
    worker = Worker(out, args)
    native = Native(args, out, worker)
    listener = socket.socket(socket.AF_UNIX)
    os.rename(args.socket, drawn)

    def stop(*_):
        raise SystemExit(0)

    signal.signal(signal.SIGTERM, stop)
    signal.signal(signal.SIGINT, stop)
    tees = []
    try:
        listener.bind(str(args.socket))
        listener.listen(64)
        print(f"watching {args.socket}: native mtlvk {native.process.pid}", flush=True)
        while True:
            client, _ = listener.accept()
            s = socket.socket(socket.AF_UNIX)
            s.connect(str(drawn))
            tees.append(Tee(client, s, native, out, len(tees), args))
    finally:
        os.replace(drawn, args.socket)
        waiting = [t.asked for t in tees if t.asked.alive]
        if waiting:
            print(f"{sum(len(a.open) for a in waiting)} requests were still open", flush=True)
        native.stop()


def replay(args):
    source, out = Path(args.source), Out(args.out)
    worker = Worker(out, args)
    native = Native(args, out, worker)
    conns = {}
    for _, conn, op, seq, payload, sizes in messages(source / "messages.bin"):
        fds = []
        for size in sizes:
            fds.append(fd := os.memfd_create("isim-replay"))
            os.ftruncate(fd, size)
        if conn not in conns:
            conns[conn] = Asked(native, out, conn)
        while conns[conn].queue.qsize() > 256 and conns[conn].alive:
            time.sleep(0.01)
        conns[conn].put(op, seq, payload, fds)
    for a in conns.values():
        a.close()
    for a in conns.values():
        a.threads[0].join()
    native.stop()


def stamp(args):
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    with open(out / "console.tsv", "a", errors="replace") as f:
        for line in sys.stdin.buffer:
            sys.stdout.buffer.write(line)
            sys.stdout.buffer.flush()
            f.write(f"{time.time():.3f}\t{line.decode('utf-8', 'replace').rstrip()}\n")
            f.flush()


def request_records(data):
    """A compiler request's records: descriptor, state, then its libraries (worker.py)."""
    parts, at = [], 0
    while at + 4 <= len(data):
        n = struct.unpack_from("<I", data, at)[0]
        parts.append(data[at + 4:at + 4 + n])
        at += 4 + n
    return parts


def general(why):
    """A reason without what differs between two shaders that hit it."""
    why = re.sub(r"^.*?(the compiler refused it: |it refused the request: )", "worker: ", why)
    why = re.sub(r"^worker: (\w+Error: )?", "worker: ", why)
    why = re.sub(r"0x[0-9a-f]+", "#", why)
    why = re.sub(r"\b\d+(\.\d+)?\b", "N", why)
    return why[:300]


def silent(why, before):
    """How far a refusal got that names no reason, from what the log said since its command buffer was sent."""
    if "Requested feature is not available" not in why:
        return ""
    said = [l for l in before if "native AOT miss" not in l]
    if said:
        return " <- " + said[-1]
    return " <- after a compiler reply, no driver message" if before else " <- no compiler request, no driver message"


def console_tests(root):
    """What `stamp` kept: [(time, test)] where a test began (MetalCoverage), and [(time, check)] where one ended
    (mtlprobe names a check only in its result)."""
    lines, ended = [], []                                     # lines: [time, test begun or None, how long what it ends took]
    if (root / "console.tsv").exists():
        for line in (root / "console.tsv").read_text(errors="replace").splitlines():
            t, _, text = line.partition("\t")
            if m := re.match(r"MTLCOV BEGIN \d+ (\S+)", text):
                lines.append([float(t), m[1], 0])
            elif m := re.match(r"MTLCOV RESULT \d+ \S+ \S+ (\d+)", text):
                lines.append([float(t), None, int(m[1]) / 1000])
            elif text.startswith("MTLCOV DONE"):
                lines.append([float(t), "-", 0])
            elif m := re.match(r"(?:PASS|FAIL|FEATURE) (.{1,60})", text):
                ended.append((float(t), "mtlprobe: " + m[1]))
    # A phone's console comes in batches, so a line is stamped late. It was written no later than the line after it, less
    # the time that line says its test took.
    for this, after in zip(lines[-2::-1], lines[:0:-1]):
        this[0] = min(this[0], after[0] - after[2])
    return [(t, name) for t, name, _ in lines if name], ended


def collect(root):
    """{reason: dict(count, places, smallest, functions)} of a run."""
    root = Path(root)
    load = lambda name: [json.loads(l) for l in (root / name).read_text().splitlines()] if (root / name).exists() else []
    begun, ended = console_tests(root)

    def test(at):
        last = next((name for t, name in reversed(begun) if t <= at), "-")
        return last if last != "-" else next((name for t, name in ended if at <= t < at + 60), "-")

    found = {}

    def add(why, at, functions, size, what):
        r = found.setdefault(general(why), dict(count=0, places=collections.Counter(), smallest=None, example=why[:500], what=what))
        r["count"] += 1
        r["places"][test(at)] += 1
        if size and (r["smallest"] is None or size < r["smallest"][0]):
            r["smallest"] = (size, functions)

    def shaders(fs):
        """Names with their libraries, and the bytes of those libraries."""
        libs = {f["lib"] for f in fs if f.get("lib")}
        return ([(f["name"], f["lib"][:12] if f["lib"] else None) for f in fs],
                sum(p.stat().st_size for l in libs if (p := root / "libs" / f"{l}.metallib").exists()))

    events = load("events.jsonl")
    mesh = {}                                                 # "mesh/fragment" -> its functions: a native mesh state is made at its first draw
    for e in events:
        fs = [f for f in e.get("functions") or [] if f]
        if e["what"] == "failed":
            names, size = shaders(fs)
            add(e["why"] or f"{e['op']} failed without a reason", e["at"], names, size, e["op"])
        elif e["what"] == "made" and e["op"] == "MESH_RPS_NEW":
            mesh["/".join(f["name"] for f in fs[-2:])] = fs
    commits = {e["cb"]: (e["at"], e["t"]) for e in events if e["what"] == "commit"}
    if (root / "native.log").exists():
        before = []
        for line in (root / "native.log").read_text(errors="replace").splitlines():
            if m := re.search(r"NATIVE REFUSAL: native command buffer 0x([0-9a-f]+) (?:refused: )?(.*)", line):
                at, sent = commits.get(int(m[1], 16), (0, 0))
                of = re.search(r"(\w+/\w+): native mesh state", m[2])
                names, size = shaders(mesh.get(of[1], []) if of else [])
                add(m[2] + silent(m[2], [l for t, l in before if t >= sent]), at, names, size, "command buffer")
                before = []
            elif m := re.match(r"([\d.]+) (.*(?:MESA: error|import \w+ failed|native AOT miss).*)", line):
                before.append((float(m[1]), m[2]))
    requests = load("requests.jsonl")
    made = collections.Counter(e["op"] for e in events if e["what"] == "made")
    return dict(refusals=found, made=dict(made), requests=len(requests), refused=[r for r in requests if not r["ok"]])


def report(args):
    r = collect(args.out)
    if args.json:
        print(json.dumps(r, indent=1))
        return
    print(f"pipelines made: {r['made']}; compiler requests: {r['requests']}, refused {len(r['refused'])}")
    for why, e in sorted(r["refusals"].items(), key=lambda kv: -kv[1]["count"]):
        print(f"\n{e['count']:4}  [{e['what']}] {why}\n      in: {', '.join(f'{k} x{n}' for k, n in e['places'].most_common(12))}")
        if e["smallest"]:
            print(f"      smallest: {e['smallest'][0]} bytes {e['smallest'][1]}")
    print("\nwhat the compiler refused:")
    by = collections.defaultdict(list)
    for q in r["refused"]:
        by[general("worker: " + q["why"])].append((os.path.getsize(Path(args.out) / "requests" / q["request"]), q["request"][:16]))
    for why, sizes in sorted(by.items(), key=lambda kv: -len(kv[1])):
        print(f"{len(sizes):4}  {why}   smallest request {min(sizes)}")


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    s = p.add_subparsers(dest="command", required=True)

    def native_args(c):
        absolute = lambda x: Path(x).absolute()
        c.add_argument("--mtlvk", type=absolute, required=True, help="an x86 mtlvk built with --features native-agx")
        c.add_argument("--icd", type=absolute, required=True, help="libvulkan_aurora.so of an x86 build with the native import")
        c.add_argument("--shim", type=absolute, required=True, help="Mesa's no-op DRM shim with the chip's profile")
        c.add_argument("--shim-chip", default="g17s-kernel", help="its ASAHI_SHIM_CHIP")
        c.add_argument("--payload", type=absolute, required=True, help="the compiler worker's payload (isim/, mesa/)")
        c.add_argument("--chip", default="g17s")
        c.add_argument("--jobs", type=int, default=2, help="compiles at a time")
        c.add_argument("--cache", type=absolute, help="replies kept from run to run, one directory for each payload (default: OUT/cache)")
        c.add_argument("--corpus", type=absolute, action="append", default=[], help="a proof's corpus of the same payload: its replies are used as they are")

    c = s.add_parser("watch")
    c.add_argument("out", type=Path)
    c.add_argument("--socket", type=Path, required=True)
    c.add_argument("--device-answers", action="store_true")
    c.add_argument("--patience", type=float, default=100, help="seconds a request the phone's mtlvk failed waits for the native reply")
    native_args(c)
    c.set_defaults(run=watch)
    c = s.add_parser("replay")
    c.add_argument("source", type=Path)
    c.add_argument("out", type=Path)
    native_args(c)
    c.set_defaults(run=replay)
    c = s.add_parser("stamp")
    c.add_argument("out", type=Path)
    c.set_defaults(run=stamp)
    c = s.add_parser("report")
    c.add_argument("out", type=Path)
    c.add_argument("--json", action="store_true")
    c.set_defaults(run=report)
    args = p.parse_args()
    args.run(args)


if __name__ == "__main__":
    main()
