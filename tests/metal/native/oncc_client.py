#!/usr/bin/env python3
"""Private Unix stream transport for the native AGX compiler.

A refusal must be a property of the pipeline, never of load. The worker exits
1 for a refusal and anything else (75 for a timeout, 255 when ssh cannot reach
the compile host) for a failure that says nothing about the pipeline; the
server retries those with backoff and answers only a success or a refusal.

The client (any first argument but `serve`; set ISIM_AGX_COMPILER to it and
ISIM_AGX_SOCKET to the server's socket) keeps the same contract for mtlvk: it
exits 1 for a refusal, printing the server's reason (oncc.py's AGXR record),
and 75 (EX_TEMPFAIL) for a server out of reach, a broken or timed-out
connection, or oncc.py's answer that a temporary failure outlasted its retries
("Exhausted: ..."). mtlvk keeps a refusal and asks again after anything else."""
import os
from pathlib import Path
import signal
import socket
import socketserver
import subprocess
import sys
import threading
import time

REFUSED = 1
# oncc.py's refusal record (REFUSAL, then why), and how the reason of its Exhausted answer starts.
REFUSAL, EXHAUSTED = b"AGXR", "Exhausted: "
ATTEMPTS = 5
BACKOFF = (2, 5, 10, 20)
ATTEMPT_TIMEOUT = 330
CLIENT_TIMEOUT = 1800
PREFETCH = b"PFT1"
# At most this many workers at once: the compile host's sshd drops connection
# bursts past its MaxStartups, and each drop is a 255 that costs a retry.
WORKERS = threading.BoundedSemaphore(int(os.environ.get("BRIDGE_WORKERS", "8")))
# A boot sends mtlvk's deferred compiles in bursts. socketserver's default
# listen backlog of 5 refused them with EAGAIN, and each one became a refusal.
BACKLOG = 512


def run(command, request, log=print):
    """Run the worker until it succeeds or refuses; returns its stdout or None."""
    for attempt in range(ATTEMPTS):
        try:
            with WORKERS:
                answer = subprocess.run(command, input=request, stdout=subprocess.PIPE,
                                        timeout=ATTEMPT_TIMEOUT)
            code = answer.returncode
        except subprocess.TimeoutExpired:
            code = "timeout"
        log("compiler", code, len(request), len(answer.stdout) if code != "timeout" else 0,
            f"attempt {attempt + 1}")
        if code == 0:
            return answer.stdout
        if code == REFUSED:
            return None
        if attempt < len(BACKOFF):
            time.sleep(BACKOFF[attempt])
    return None


def answer(command, request, log=print):
    """The reply to one message. A prefetch message (oncc.py's PFT1, which mtlvk
    sends at LIB_NEW) wants none, and a bridge keeps no pipelines to compile
    ahead, so it starts no worker."""
    if request.startswith(PREFETCH):
        return None
    return run(command, request, log)


class Compile(socketserver.StreamRequestHandler):
    def handle(self):
        self.connection.settimeout(120)
        request = self.rfile.read(34 << 20)
        if not request or len(request) >= 34 << 20:
            return
        self.connection.settimeout(None)
        result = answer(sys.argv[3:], request, lambda *a: print(*a, flush=True))
        if result:
            self.wfile.write(result)


class Server(socketserver.ThreadingUnixStreamServer):
    daemon_threads = True
    request_queue_size = BACKLOG


if __name__ == "__main__":
    os.umask(0o077)
    if sys.argv[1:2] == ["serve"]:
        path = Path(sys.argv[2])
        if path.parent.stat().st_mode & 0o077 or path.parent.stat().st_uid != os.getuid():
            sys.exit("use a private socket directory")
        signal.signal(signal.SIGTERM, lambda *_: sys.exit(0))
        with Server(str(path), Compile) as server:
            try:
                server.serve_forever()
            finally:
                path.unlink(missing_ok=True)
    else:
        try:
            with socket.socket(socket.AF_UNIX) as conn:
                conn.settimeout(CLIENT_TIMEOUT)
                conn.connect(os.environ["ISIM_AGX_SOCKET"])
                conn.sendall(sys.stdin.buffer.read(34 << 20))
                conn.shutdown(socket.SHUT_WR)
                result = conn.makefile("rb").read((4 << 20) + 1)
        except OSError as exc:
            print(f"native compiler unreachable: {type(exc).__name__}: {exc}", file=sys.stderr)
            sys.exit(os.EX_TEMPFAIL)
        if not 36 < len(result) <= 4 << 20 or not result.startswith(b"AGX1"):
            why = result[len(REFUSAL):].decode("utf-8", "replace") if result.startswith(REFUSAL) else None
            print(f"native compiler refused request: {why}" if why else "native compiler refused request",
                  file=sys.stderr)
            sys.exit(os.EX_TEMPFAIL if why and why.startswith(EXHAUSTED) else REFUSED)
        sys.stdout.buffer.write(result)
