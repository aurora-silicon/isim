#!/usr/bin/env python3
"""Private Unix stream transport for the native AGX compiler."""
import os
from pathlib import Path
import signal
import socket
import socketserver
import subprocess
import sys

class Compile(socketserver.StreamRequestHandler):
    def handle(self):
        self.connection.settimeout(120)
        request = self.rfile.read(34 << 20)
        if not request or len(request) >= 34 << 20:
            return
        answer = subprocess.run(sys.argv[3:], input=request, stdout=subprocess.PIPE, timeout=110)
        print("compiler", answer.returncode, len(request), len(answer.stdout), flush=True)
        if answer.returncode == 0:
            self.wfile.write(answer.stdout)

class Server(socketserver.ThreadingUnixStreamServer):
    daemon_threads = True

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
        with socket.socket(socket.AF_UNIX) as conn:
            conn.settimeout(120)
            conn.connect(os.environ["ISIM_AGX_SOCKET"])
            conn.sendall(sys.stdin.buffer.read(34 << 20))
            conn.shutdown(socket.SHUT_WR)
            result = conn.makefile("rb").read((4 << 20) + 1)
            if not 36 < len(result) <= 4 << 20 or not result.startswith(b"AGX1"):
                sys.exit("native compiler refused request")
            sys.stdout.buffer.write(result)
