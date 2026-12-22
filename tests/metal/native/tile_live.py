#!/usr/bin/env python3
"""What an app's connection does while a tile pipeline compiles: a native mtlvk with a live compiler, no app.

A client plays a suite case's libraries, functions and TILE_RPS_NEW over mtlvk's socket and asks for a shared event's
value (EVENT_GET) all the while. mtlvk reaches the compiler server through a relay that notes when each compile starts
and ends, and can refuse it or drop its connection. Checks: the event is answered while the compile runs; so it is
when the compile is refused or the compiler goes away, and the pipeline then fails with an error; and a client that
disconnects during the compile leaves an mtlvk that serves the next one, with no descriptor or thread left behind.
    tile_live.py --mtlvk BIN --server SOCKET --case tile.s3d --other another_tile.s3d [--blocks]
SOCKET: `oncc.py serve`, with an empty --cache, or the compiles are over before the first question. OTHER: a case with
another tile function, for the client that disconnects. The environment is
the mtlvk's (ISIM_AGX_ICD, ISIM_AGX_PREFIX, ...; ISIM_AGX_CACHE unset). --blocks: an older mtlvk, which answers nothing
until the compile is over: only show it."""
import argparse, os, shutil, socket, struct, subprocess, sys, tempfile, threading, time
from pathlib import Path

REPLY, HELLO, EVENT_NEW, EVENT_GET, LIB_NEW, FUNC_NEW, TILE_RPS_NEW = 0x80000000, 1, 9, 11, 15, 16, 45
EVENT = 0xE0001


def setup(case):
    """The case's messages up to its first tile pipeline: (libraries and functions, TILE_RPS_NEW's body)."""
    b = Path(case).read_bytes()
    assert b[:4] == b"S3D1", case
    at, first = 12 + struct.unpack_from("<I", b, 8)[0], []
    while at < len(b):
        op, n = struct.unpack_from("<II", b, at)
        body = b[at + 8:at + 8 + n]
        at += 8 + n
        if op in (LIB_NEW, FUNC_NEW):
            first.append((op, body))
        elif op == TILE_RPS_NEW:
            return first, body
    raise SystemExit(f"{case}: no tile pipeline")


class Relay:
    """mtlvk's compiler server: passes each request on, or refuses or drops it after a second."""
    def __init__(self, path, server):
        self.server, self.mode, self.spans, self.started = server, "pass", [], threading.Event()
        self.listener = socket.socket(socket.AF_UNIX)
        self.listener.bind(path)
        self.listener.listen(64)
        threading.Thread(target=self.accept, daemon=True).start()

    def accept(self):
        while True:
            conn = self.listener.accept()[0]
            threading.Thread(target=self.one, args=(conn,), daemon=True).start()

    def one(self, conn):
        with conn:
            request = b"".join(iter(lambda: conn.recv(1 << 20), b""))
            if request[:4] == b"PFT1":  # a library's compiles ahead: none here
                return
            span = [time.monotonic(), None]
            self.spans.append(span)
            self.started.set()
            answer = b""
            if self.mode == "pass":
                with socket.socket(socket.AF_UNIX) as up:
                    up.connect(self.server)
                    up.sendall(request)
                    up.shutdown(socket.SHUT_WR)
                    answer = b"".join(iter(lambda: up.recv(1 << 20), b""))
            else:
                time.sleep(1)
                if self.mode == "refuse":
                    answer = b"AGXRtile_live refuses it"
                elif self.mode == "gone":
                    answer = b"AGXRExhausted: tile_live's compiler is gone"
            span[1] = time.monotonic()
            conn.sendall(answer)

    def again(self, mode):
        self.mode, self.spans = mode, []
        self.started.clear()


class Client:
    def __init__(self, path, first):
        self.sock, self.seq = socket.socket(socket.AF_UNIX), 0
        self.sock.settimeout(120)
        self.sock.connect(path)
        self.ask(HELLO, struct.pack("<I", 2))
        self.send(EVENT_NEW, struct.pack("<Q", EVENT), False)
        for op, body in first:
            assert struct.unpack_from("<i", self.ask(op, body))[0] == 0, op

    def send(self, op, body, wanted=True):
        self.seq += wanted
        self.sock.sendall(struct.pack("<IIQ", op, len(body), self.seq if wanted else 0) + body)
        return self.seq

    def exactly(self, n):
        b = b""
        while len(b) < n:
            more = self.sock.recv(n - len(b))
            if not more:
                raise SystemExit("mtlvk closed the connection")
            b += more
        return b

    def reply(self):
        op, n, seq = struct.unpack("<IIQ", self.exactly(16))
        return op, seq, self.exactly(n)

    def ask(self, op, body):
        want = self.send(op, body)
        while True:
            op, seq, body = self.reply()
            if op & REPLY and seq == want:
                return body

    def compile(self, tile):
        """TILE_RPS_NEW and EVENT_GETs, one after the other, until it is answered: (sent, answered, status, error,
        [(asked, answered)] of the EVENT_GETs)."""
        sent, made, asks = time.monotonic(), self.send(TILE_RPS_NEW, tile), []
        while True:
            asked, want = time.monotonic(), self.send(EVENT_GET, struct.pack("<Q", EVENT))
            done = None
            while True:
                op, seq, body = self.reply()
                if seq == made:
                    done = time.monotonic(), body
                elif seq == want:
                    asks.append((asked, time.monotonic()))
                    break
            if done:
                status = struct.unpack_from("<i", done[1])[0]
                return sent, done[0], status, done[1][12:].decode(errors="replace"), asks
            time.sleep(0.005)


def main():
    ap = argparse.ArgumentParser()
    for name in ("mtlvk", "server", "case", "other"):
        ap.add_argument("--" + name, required=True)
    ap.add_argument("--blocks", action="store_true")
    args = ap.parse_args()
    first, tile = setup(args.case)
    d = Path(tempfile.mkdtemp(prefix="tile-live-", dir=os.environ.get("XDG_RUNTIME_DIR")))
    relay = Relay(str(d / "c"), args.server)
    env = dict(os.environ, ISIM_AGX_SOCKET=str(d / "c"), XDG_CACHE_HOME=str(d / "cache"), MTLVK_CACHE_ROOT=str(d / "cache"),
               MTLVK_FAILED_DIR=str(d / "failed"))
    for sub in ("cache", "failed"):
        (d / sub).mkdir()
    path, bad = str(d / "m"), []

    def start():
        log = open(d / "log", "a+")
        p = subprocess.Popen([args.mtlvk, path], env=env, stdin=subprocess.DEVNULL, stdout=log, stderr=log)
        while p.poll() is None:
            try:
                with socket.socket(socket.AF_UNIX) as s:
                    s.connect(path)
                return p
            except OSError:
                time.sleep(0.05)
        raise SystemExit("mtlvk did not start:\n" + (d / "log").read_text()[-3000:])

    def check(ok, what):
        print(("ok    " if ok else "WRONG ") + what)
        if not ok:
            bad.append(what)

    def show(name, got):
        sent, answered, status, error, asks = got
        (began, ended), = relay.spans
        inside = [b - a for a, b in asks if a >= began and b <= ended]
        at, slowest = max(asks, key=lambda x: x[1] - x[0]), max(b - a for a, b in asks) * 1e3
        own = sorted((b - a) * 1e3 for a, b in asks)
        print(f"{name}: compile {(ended - began) * 1e3:.0f} ms, pipeline answered after {(answered - sent) * 1e3:.0f} ms "
              f"(status {status}{', ' + error if error else ''}); {len(inside)} event questions answered during the "
              f"compile; all {len(asks)}: median {own[len(own) // 2]:.2f} ms, slowest {slowest:.1f} ms, asked "
              f"{(at[0] - began) * 1e3:.0f} ms after the compile's start")
        # a share of the compile, not a time: the client and mtlvk wait for a CPU too on a busy machine
        return inside, slowest < (ended - began) * 1e3 / 4, ended

    def held(p):
        return len(os.listdir(f"/proc/{p.pid}/fd")), len(os.listdir(f"/proc/{p.pid}/task"))

    p = start()
    try:
        c = Client(path, first)
        inside, quick, ended = show("compile", got := c.compile(tile))
        check(got[2] == 0, "the pipeline was made")
        if args.blocks:
            check(not inside, "nothing was answered during the compile (an older mtlvk)")
            return bad
        check(len(inside) >= 3 and quick, "the connection was served during the compile")
        check(got[1] >= ended, "the pipeline's answer came after its compile")
        c.sock.close()
        for mode in ("refuse", "gone"):
            p.terminate(), p.wait()  # a new mtlvk: this one knows the compile's answer
            p = start()
            relay.again(mode)
            c = Client(path, first)
            inside, quick, _ = show(mode, got := c.compile(tile))
            # (a render or tile pipeline's error does not carry the compiler's reason, as a compute pipeline's does)
            check(got[2] == -1 and "isim_import_render" in got[3], f"{mode}: the pipeline failed with an error")
            check(len(inside) >= 3 and quick, f"{mode}: the connection was served meanwhile")
            check(len(c.ask(EVENT_GET, struct.pack("<Q", EVENT))) == 8, f"{mode}: and after")
            c.sock.close()
        # disconnected during the compile
        p.terminate(), p.wait()
        p = start()
        relay.again("pass")
        first, tile = setup(args.other)
        Client(path, first).sock.close()
        time.sleep(0.5)
        before = held(p)
        c = Client(path, first)
        c.send(TILE_RPS_NEW, tile)
        check(relay.started.wait(20), "closed: the compile had started")
        c.sock.close()
        time.sleep(0.1)
        check(relay.spans[0][1] is None, "closed: the client left during it")
        c = Client(path, first)
        got = c.compile(tile)
        check(got[2] == 0 and len(relay.spans) == 1, "closed: the next client got the pipeline from the same compile")
        c.sock.close()
        end = time.monotonic() + 5
        while (after := held(p)) != before and time.monotonic() < end:
            time.sleep(0.1)
        check(p.poll() is None and after[0] <= before[0] and after[1] <= before[1],
              f"closed: mtlvk runs on; descriptors, threads before {before}, after {after}")
        log = (d / "log").read_text()
        check("panicked" not in log, "no panic")
        return bad
    finally:
        p.kill()
        p.wait()
        if bad:
            print((d / "log").read_text()[-3000:])
        shutil.rmtree(d, ignore_errors=True)


if __name__ == "__main__":
    sys.exit(bool(main()))
