#!/usr/bin/env python3
"""Apple's Metal compiler on the machine that runs mtlvk: a warm AGX1 worker.

`oncc.py serve SOCKET --toolchain TC --mesa MESA --darling CMD --cache DIR`
keeps Apple's `metallib` and `applegpu-nt` (the slice for this host, made by
`x86sim dev setup metal --native [--arch arm64]`) ready in a private Darling
container. It answers the four length-prefixed records mtlvk sends with the same
AGX1 reply as worker.py, bound to the request by SHA-256. The recipe code is
this directory's (batch.py, recipes.py): it runs in the server's generator
processes, one per parallel compile (Generators), and only the two Apple tools
run under Darling, from the server. With the toolchain's liboncczygote.dylib
(build/oncc-zygote.c) each tool is started once and parked after dyld, its
plugins and its arguments; a request is a fork of it in the request's directory.
Without it, each tool run is a new process in a pool of persistent shells.
The toolchain's `metal` front end, when it has one, runs the same way unparked:
the worker takes a mesh function's [[primitive_culled]], layers and viewports out of
its AIR with it (meshcull.py, meshlayer.py), rarely enough that a new process per run
costs nothing.

The server compiles for the GPU of the machine it runs on (gpuchip.py) and stops
at start on a chip the generator does not support (extract.CHIPS). `--chip`
names another one, to compile for a Mac on a build host.

`oncc.py` with no arguments is the client: set ISIM_AGX_COMPILER to this file
and ISIM_AGX_SOCKET to the server's socket (the kit's oncc_client.py does the same).

Compiling ahead. With a cache, the server keeps every pipeline it compiled in
DIR/history, by the SHA-256 of the libraries it uses (a request's vertex and
fragment records are whole libraries, as mtlvk got them in LIB_NEW). A
prefetch message (PFT1, below) names libraries; the server compiles the known
pipelines that use them in the background and caches the replies, so the
requests that follow are cache hits or join the compile already running. mtlvk
sends one at LIB_NEW, the launcher one for every .metallib of an app it
installs (`oncc.py prefetch SOCKET APP`). A prefetched pipeline is framed as
mtlvk frames it, with the accept record of the latest live request (or of the
prefetch), so its reply is byte for byte the one a live request gets; one that
is never asked for costs only its compile. Live requests go first: a compile
ahead waits for every live one queued for the generator.
An update of the generator or the toolchain starts an empty cache, and nearly
every library mtlvk gets is one function that a pipeline asks for at once: a
prefetch then has no head start. So the first prefetch of a driver also starts
the whole history (Compiler.catch_up), in the order it was first asked for.
`oncc.py import --cache DIR ROOT...` adds captured pipelines (MTLVK_CAPTURE_PIPELINES
dirs, or requests named by their digest) to the history without compiling.
`oncc.py compare --cache DIR --chip CHIP AOT` checks the cached replies byte for
byte against another worker's aot.py output for the same requests.

Refusals. A refused pipeline is remembered for the life of the server, keyed as
its cache entry: the same request is refused again from memory, without a
compile. The log has a line for every refusal, with the request and the reason
("refused <request> from memory: ..." when it came from memory), so any window
of a shared server's log counts every refusal in it; the stats count the ones
answered from memory ("remembered"). A failure that
persists through every retry (a timeout under load) says nothing about the
pipeline and is not remembered, nor is a refusal by Apple's tools where Darling
does not see the folder on disk (Compiler.attempt). A refused request's reply is
REFUSAL and the reason, on one line (as the log names it): the client prints it,
and mtlvk carries it into the error of the pipeline it refuses. Every client
takes any reply but AGX1 as a refusal, so one that predates the record refuses
as before.
The client exits 1 only for a refusal. A server out of reach, a broken or
timed-out connection, or a refusal that is not remembered ("Exhausted: ...")
exits 75 (EX_TEMPFAIL, as worker.py), which says nothing about the pipeline:
mtlvk keeps a refusal, and asks again after anything else.

The container. The launchd jobs a compile never uses (IDLE_JOBS: usernoted,
mediaremoted, locationd, launchservicesd, settingsd, eventmonitor,
diskarbitrationd, aslmanager) are disabled in the worker's own prefix
(DPREFIX), in launchd's job overrides database, which launchd reads at every
boot. A new prefix boots once as Darling made it and then again without them;
a boot after --rest finds them disabled. --keep-jobs leaves them enabled.
Without DPREFIX nothing is changed.

`--cache user` is one cache per user and simulator runtime (user_cache): a new
device, or one after an update, starts with what the user's other devices
compiled. Several servers may use it at once: every file in it is put in place
whole, or appended to in one line.

Keep the socket and the cache private: requests carry application libraries.
A cache entry is keyed by the request, the chip, the toolchain and the
generator sources, so an update never serves an older answer.
"""
import os
import socket
import sys

MAX_REQUEST = 34 << 20
MAX_REPLY = 4 << 20
ROOM = 64 << 20  # free bytes the compiles' folder in memory must have
MEMORY = "isim-oncc-"  # its name begins so
HELD = "held"  # an empty file in it: its server locks it, so without the lock nobody uses it
DAY = 86400  # seconds after which a folder without that file is nobody's either
CLIENT_TIMEOUT = 1800  # as oncc_client.py: the server retries temporary failures before it answers
# A refusal's reply: REFUSAL, then why, in UTF-8 on one line, at most REASON_MAX bytes of it.
REFUSAL, REASON_MAX = b"AGXR", 1024
# How the reason of an Exhausted refusal (below) starts: a temporary failure, not a property of the pipeline.
EXHAUSTED = "Exhausted: "


def refusal(reason):
    """The reply that refuses a request, saying why."""
    return REFUSAL + " ".join(reason.split()).encode("utf-8", "replace")[:REASON_MAX]


def client():
    try:
        with socket.socket(socket.AF_UNIX) as conn:
            # A blocking connect waits for room in a busy server's backlog; a timed one would fail with EAGAIN.
            conn.connect(os.environ["ISIM_AGX_SOCKET"])
            conn.settimeout(CLIENT_TIMEOUT)
            conn.sendall(sys.stdin.buffer.read(MAX_REQUEST))
            conn.shutdown(socket.SHUT_WR)
            chunks, size = [], 0
            while size <= MAX_REPLY:
                chunk = conn.recv(1 << 20)
                if not chunk:
                    break
                chunks.append(chunk)
                size += len(chunk)
    except OSError as exc:
        print(f"native compiler unreachable: {type(exc).__name__}: {exc}", file=sys.stderr)
        return os.EX_TEMPFAIL
    result = b"".join(chunks)
    if not 36 < len(result) <= MAX_REPLY or not result.startswith(b"AGX1"):
        why = result[len(REFUSAL):].decode("utf-8", "replace") if result.startswith(REFUSAL) else None
        print(f"native compiler refused request: {why}" if why else "native compiler refused request", file=sys.stderr)
        return os.EX_TEMPFAIL if why and why.startswith(EXHAUSTED) else 1
    sys.stdout.buffer.write(result)
    return 0


# Prefetch message: PREFETCH, u32 flags (WAIT: answer once compiled), u32 accept length, the requesting driver's
# accept record (isim_recipe_accept; may be empty), then the SHA-256 of each library. Answer: PREFETCH, u32 pipelines
# queued to compile, u32 pipelines known for those libraries.
PREFETCH, WAIT = b"PFT1", 1


def prefetch_client(argv):
    """oncc.py prefetch SOCKET [--wait] [--accept TEXT] FILE|DIR...: ask a running server to compile ahead the
    pipelines it knows for these libraries (a directory: every .metallib under it, as an installed app)."""
    from hashlib import sha256
    from pathlib import Path
    import struct
    wait = "--wait" in argv
    argv = [a for a in argv if a != "--wait"]
    accept = b""
    if "--accept" in argv:
        at = argv.index("--accept")
        accept = argv[at + 1].encode()
        del argv[at:at + 2]
    if len(argv) < 2:
        sys.exit("usage: oncc.py prefetch SOCKET [--wait] [--accept TEXT] FILE|DIR...")
    files = []
    for name in argv[1:]:
        path = Path(name)
        files += sorted(p for p in path.rglob("*.metallib") if p.is_file()) if path.is_dir() else [path]
    digests = b"".join(sha256(p.read_bytes()).digest() for p in files)
    message = PREFETCH + struct.pack("<II", WAIT if wait else 0, len(accept)) + accept + digests
    with socket.socket(socket.AF_UNIX) as conn:
        conn.connect(argv[0])
        conn.settimeout(CLIENT_TIMEOUT)
        conn.sendall(message)
        conn.shutdown(socket.SHUT_WR)
        answer = conn.recv(64)
    if len(answer) != 12 or not answer.startswith(PREFETCH):
        sys.exit("oncc: the server refused the prefetch")
    queued, known = struct.unpack("<II", answer[4:])
    print(f"oncc: prefetch of {len(files)} libraries: {known} known pipelines, {queued} compiled ahead"
          f"{'' if wait else ' (in the background)'}")
    return 0


if __name__ == "__main__" and sys.argv[1:2] == ["prefetch"]:
    raise SystemExit(prefetch_client(sys.argv[2:]))
if __name__ == "__main__" and sys.argv[1:2] not in (["serve"], ["import"], ["compare"]):
    raise SystemExit(client())

# The server. Everything below runs only for `serve`.
import argparse
import base64
from collections import OrderedDict
from contextlib import contextmanager
import fcntl
import gc
import hashlib
from hashlib import sha256
import importlib
import inspect
import io
import json
from concurrent.futures import Future, ThreadPoolExecutor
from multiprocessing.connection import Connection
from pathlib import Path
import pickle
import plistlib
import queue
import re
import select
import shlex
import shutil
import signal
import socketserver
import stat
import struct
import subprocess
import tempfile
import threading
import time
import traceback
import zlib

DVIEW = "/Volumes/SystemRoot"
# What applegpu-nt compiles once before it parks, so that no fork has to set up what a process needs once: an empty
# kernel. llvm-as made it from this text, and the toolchain's own metallib makes it a library (Darling.warm_library):
#   target triple = "air64-apple-macosx27.3.0"
#   define void @k() { ret void }
#   !air.kernel = !{!0} !air.version = !{!2} !air.language_version = !{!3}  ; a line each
#   !0 = !{ptr @k, !1, !1} !1 = !{} !2 = !{i32 2, i32 9, i32 0} !3 = !{!"Metal", i32 4, i32 0, i32 0}
WARM_AIR = zlib.decompress(base64.b85decode(
    "c-oCsVN4t689sC1Gr@d!q_p7V?&1qHvNW1qO;&7dPquGi?wUzX7HL$<6igjTH<liTfuURH%Xu8>yvVJr$Uid4s8!WT`{7JX@(<KujyaBNA&ROBWf"
    "roFVM#?3mn2i9AZ_o#Hcgr)?WFtezE5}W_rA~bywA6>*w%!>)e5)YfMI`!%PTByd<zyDU~SOIcYg2Hk3amy(?9;Q>1^bT4%Rp$hCPLsraBI*gLwz"
    "sgw*k_Ctv@vp0e8C(?yNXHyBK8{jUcj#?y7)cRHe-ZPC0rXb~y?dTTI9y*qH*J7a8Vyk-kVeP6^|j{D9<j3(}ST`+HG>9o81W~fheR%_H}J?}qne"
    "m~>x3rR+kb%wnD4QsI7^fIyrm-|C;uA?vhJjL{m=V!0Qx$n%x>aC|R?5Y{V4na=Ghw7<6c(2^1&cP5LUGn=5HJ%W14PNUB!=WQOi$`C#ZCJ#xXVR"
    "jNm`dZl!?GA5!UIZZSe`H_qhV!gk+5g*o+REA!GA-|IFG#Ezjx_VU!d;vv)KQ4MY!iE!+$R5Fy9De**k_|@df}-4@*`yX*9K*iN_jGd^cAw47Mbe"
    "4Q>v@Znk3>1vqybBJ^^F9%|LOW(8YRjd>%)RG1h`jvBWy@+%5GilA<zmtD#-D|7S^-?0Cge6)zW@`5XdyNco1xJbNZAf|kZC=$~mJ`q+#vtlZ?pq"
    ")6X@Z@El+^nIRA9Yj9%mzoVbIekJ9pbM#7G%e&V4ugG3$incJBqc|i2>rRVWMXkU?O@ViWpbK0b;^JOgw3Tu#*wxB4F39gp$fsQtG;2L-)(*@gmy"
    "c@xlBYU7e$g`(r6U7dU!ZVhREM=W)TF7wpOXF{9cNf^8OeB-C%hrh8W$pW%+QYP|J^BK9jGQ63-GNE&Zf##4%E<p<<_jNJ93Y8-94$%+~6Kow>SQ"
    "_8YS9(IkROA=cu)71*|rH&nHKWj@1y*Fe>(ck&cLI#w{FcD6kJ@Y6|Y6!4DW(xuOF2`(SnYVSUmN3WE0{Zj6l5IuRkrrG4$lj8(DmZ3gs>c3&2r5"
    "-3As+)VZ6QKQ>B1(3b{5f=A3fwdvTGi;T4`IaFdLA7&*VtUu6g-rRJFwfdr@^}vi7_RH9CvF`B4J_S&agK{fg-?IkYoCepS}j%;XkNZkfry`O#$x"
    "ZSn}F56k*{WmNT}Cw#{jI{|u0V%95dI~=pkG0PkS4Bq9A4Vi!ISP)zp+@6r_#r_3gABvrZJblWfsF*(aD|*0_l`^{LChw(S7gdLkeMCSl7n2|r4d"
    "L-spi+u@>}3_8a{*ID_i~CU%rRvTyOE`bI$z^aMdO!*AX~h^$v<l+#(c`fl=AZk{ChK@bH-F>Lba_5y&$I|AZGM&&w2waq`H!2&PlC9XI|&g12g%"
    "ctbgDqA8Db`R$0GoCM&B@?E7wcVwjjRD5i5qGO7b~_<>+60*1IfE<2036TnQU#=hnpNEZ|}N53txyE@=8cT*1vggC%O_u-e?73lEkkBBJ?P?nwd*"
    "wVOTLACAGxfayk1mrecGBbB{ETESI0JF^+`+=F={U8{*xu`YELtd8TeWtV;LH}bGVmkTtvZpr#iOHI7Q$jCvAE>vg#$G`Mi78gvw&&=a#I9ACQl("
    "9U4$||mAhQBATI-mI9>-CY-<*>tEXsr^YZ`DXp(hRFK4KDd{wg!OpX%@Bqo2vJiyeZ`3%#qtw=+5?=qD-krhyv&&cJ~Z=qg8-b&O^?Q{ac4@O+Q;"
    "nT1)SsWBML-!@BNmVJGF&q&@>{Ojes!S0=j4Z5}OG~fUJrSZUs=IsWIzv8a%Fht>D>@d{7i1VtMzGYP1t=*J#w$*w#nL59;R=x0fp;{`e_cdO-pv"
    "`s))$O&7QeR{I18us#R9g9RX{GS-zt<0A*zdsKeh7Osy(2<9+la}2cMKW|w|9mAhf!otBj|#yf&H<JHvQ<J-~UuYyS1kKeiE9lDW-)AYZNyqntf#"
    "i7qHxAD}e)KnY>1*?i9I&fme_fP;9N~p_>HlRYbIvPMMVuxIqg3wFAyEa3S2)HM|m_??hODv=m_14oD1my3sbUMxk9ddITf<?k1bs!*M0FuMKD-F"
    "{OmeO2aLCOgIX*vo6@X(m9FIj5^y4?v#U30u9hP9aE6#1NA;f*WBbTg&w=fyXi>3GRiCC{WU-)BfAo^^TvTgLO03Iw0h;L29BmHu)BlA=9;&;V|P"
    "6Ch6L<?N*$arM9~S#ys=+SN_K+5##QYs4_L5+Gu%+8eTI#KR&ec1Le%jn_7wluvGpT3^PAy$7*7mo^PgC|Pri7vJMc#6rBg2iL~-QO3qK9K_U2gF"
    "+H<n|B!BtM;K<35k^epq{{d=)8W;"))
WARM_INPUTS = ("pipeline.mtlp-json", "pipeline.metallib")
WARM_AGAIN = 300  # seconds without it after it has failed
WARM_SCRIPT = b'{"pipelines":{"compute_pipelines":[{"compute_function":"k"}]}}'
# The Apple tools every request runs: parked when the toolchain can park them. OPTIONAL ones run only when the
# toolchain has them, each run a new process.
PARKED = ("metallib", "applegpu-nt")
OPTIONAL = ("metal",)
FORK_FAILED = 254  # a parked tool's answer when its fork did not get as far as the tool's code (FAILED, oncc-zygote.c)
# One persistent shell per job slot. Each line is one command; the shell answers
# with its exit status. Darling starts a process in a running container in about
# 10 ms, a new `darling shell` in about 90 ms. It first says its own process, which leads the group of all it runs.
LOOP = r'echo "pid $$"; while IFS= read -r line; do ( eval "$line" ) </dev/null >/dev/null 2>&1; echo "rc $?"; done'
# Launchd jobs of the container that a compile never uses. Darling's launchd starts them at every boot (RunAtLoad or
# KeepAlive) and they stay up: about a quarter of an idle server's memory and almost all of its wakeups (usernoted and
# mediaremoted each pump a D-Bus connection that is not there, every 50 ms). Nothing the Apple tools or the shells load
# looks them up, and a lookup of a disabled job fails at once. Kept: shellspawn (the shells), notifyd, syslogd,
# securityd, opendirectoryd and memberd (getpwuid), iokitd, darling-prefsd, the boot-time one-shots and the on-demand
# jobs, which start only when something asks for them.
IDLE_JOBS = (
    "com.apple.usernoted",  # user notifications, sent to the host's D-Bus
    "com.apple.mediaremoted",  # now playing and media keys, to MPRIS on the host's D-Bus
    "com.apple.locationd",  # Core Location, from GeoClue on the host's D-Bus
    "com.apple.coreservices.launchservicesd",  # the database of applications and URL handlers
    "com.darlinghq.settingsd",  # the host's appearance (dark mode, contrast, accent) into the global preferences
    "org.darlinghq.eventmonitor",  # launchd's WatchPaths monitor; only darling-prefsd watches, two preference files
    "com.apple.diskarbitrationd",  # disk arrivals and mounts
    "com.apple.aslmanager",  # ASL store rotation, started by syslogd; the worker's store goes with its prefix
)
# launchd's job overrides database in the prefix, which `launchctl load` reads when launchd boots the container.
OVERRIDES = Path("private/var/db/launchd.db/com.apple.launchd/overrides.plist")


def log(*args):
    print("oncc:", *args, file=sys.stderr, flush=True)


def dview(path):
    """A host path as Darling's processes see it. The last component stays as named: bin/metallib is a link to
    air-lld, which acts as metallib only when run by that name."""
    path = os.path.abspath(path)
    return DVIEW + os.path.join(os.path.realpath(os.path.dirname(path)), os.path.basename(path))


class Temporary(Exception):
    """A failure that says nothing about the pipeline (a tool timeout or crash, a lost shell): retried."""


# As oncc_client.py: a refusal is a property of the pipeline, never of load. These are retried with backoff.
TEMPORARY = (Temporary, OSError, subprocess.SubprocessError)
BACKOFF = (2, 5, 10, 20)
# What a tool says when it could not read its own name, which happens under load: the same request then compiles.
NAMELESS = "Cannot detect flavor"
# LLVM's words for a file that it could not write. Apple's back end and linker crash instead.
FULL = "No space left on device"


class Exhausted(ValueError):
    """A temporary failure that persisted through every retry, or a refusal that a lack of room may explain
    (Compiler.attempt): refused, and never remembered."""


class Remembered(ValueError):
    """A refusal answered from memory: this server refused the same pipeline before (Compiler.refusals)."""


# Refused pipelines remembered per server, the oldest dropped first.
REFUSALS_KEPT = 4096


class Shell:
    """A persistent shell in the Darling container: one command per line, answered with "rc N"."""

    leads = None  # its number in the container, once it has said it
    hung = False  # a command of it went on past its time

    def __init__(self, darling, env, script=LOOP, errors=subprocess.DEVNULL):
        self.proc = subprocess.Popen([*darling, "shell", "/bin/bash", "--noprofile", "--norc", "-c", script],
                                     stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=errors,
                                     env=env, start_new_session=True)
        self.heard = b""  # read from its stdout, not yet used

    def answer(self, timeout, line=None):
        """Send LINE (if any) and wait for the next "rc N", at most TIMEOUT seconds. A tool that hangs has the pipe
        open, and killing our end of the shell does not end it in the container: so this waits for the answer alone,
        never for the end of the output. close() closes the shell's stdin, at which a parked tool ends (oncc-zygote.c);
        what a LOOP runs is ended by Darling.back. A shell whose answer could not be read is closed: the next command
        would take that answer for its own."""
        if line is not None and "\n" in line:
            raise ValueError("invalid command")
        end, ready, why = time.monotonic() + timeout, select.poll(), "compiler shell exited"
        try:
            ready.register(self.proc.stdout, select.POLLIN)
            if line is not None:
                self.proc.stdin.write(line.encode() + b"\n")
                self.proc.stdin.flush()
            while b"\n" not in self.heard or self.heard.startswith(b"pid "):
                if b"\n" in self.heard:
                    said, _, self.heard = self.heard.partition(b"\n")
                    self.leads = int(said[4:])
                    continue
                if not ready.poll(max(0, end - time.monotonic()) * 1000):
                    why, self.hung = f"Apple compiler timed out after {timeout} s", True
                    break
                more = os.read(self.proc.stdout.fileno(), 4096)
                if not more:
                    break
                self.heard += more
        except (BrokenPipeError, ValueError):
            pass
        except OSError as exc:
            why = f"compiler shell lost: {exc}"
        answer, ended, self.heard = self.heard.partition(b"\n")
        if not ended or not answer.startswith(b"rc "):
            self.close()
            raise Temporary(why)
        return int(answer[3:])

    def run(self, command, timeout):
        return self.answer(timeout, command)

    def alive(self):
        return self.proc.poll() is None

    def kill(self):
        try:  # the session's own group: the Darling processes it started too
            os.killpg(self.proc.pid, signal.SIGKILL)
        except OSError:
            self.proc.kill()

    def close(self):
        if self.proc.poll() is None:
            self.kill()
        self.proc.wait()
        for pipe in (self.proc.stdin, self.proc.stdout):
            try:
                pipe.close()
            except OSError:
                pass


class Zygote(Shell):
    """One Apple tool parked by liboncczygote.dylib after start-up. Each line names a request directory; the tool
    forks, and the child carries on there as if it had been started in it."""

    unwarmed = None  # the inputs it parks at, if it should have compiled something before that and has not

    def __init__(self, darling, env, command, timeout):
        super().__init__(darling, env, command)
        if self.answer(timeout) != -1:  # "rc -1": parked
            self.close()
            raise Temporary("the tool did not park")


def payload_live(here=None):
    """The live worker id of the payload this server runs from: its LIVE file, next to the payload's isim/ (a payload is
    LIVE, isim/tests/metal/native/oncc.py, mesa/, toolchain/, lib/). None in a source tree, which has no LIVE."""
    path = Path(here or __file__).resolve().parents[4] / "LIVE"
    try:
        text = path.read_text().split()
    except OSError:
        return None
    return text[0] if text and re.fullmatch(r"[0-9a-f]{12}-[0-9a-f]{12}-[0-9a-f]{12}", text[0]) else None


def common_tools(chip, jobs):
    """The tool runs batch.py makes for most pipelines, exactly as it makes them, for Darling.prepark: Apple's
    compiler on every pipeline (`jobs` parked), and one each of the linker for the render pair's library, a
    fragment's or a vertex function's library of its own and a compute kernel's library. Most render pipelines need no
    linker (batch.whole_libraries)."""
    native = ("-arch", f"applegpu_{chip}", "-platform_version", "macos", "27.3", "27.3",
              "-N", "pipeline.mtlp-json", "pipeline.metallib", "-o", "pipeline.gpubin")
    return [
        ("applegpu-nt", native, ("pipeline.mtlp-json", "pipeline.metallib"), jobs),
        ("metallib", ("vertex.air", "fragment.air", "-o", "pipeline.metallib"), ("vertex.air", "fragment.air"), 1),
        ("metallib", ("fragment.air", "-o", "fragment.metallib"), ("fragment.air",), 1),
        ("metallib", ("vertex.air", "-o", "pipeline.metallib"), ("vertex.air",), 1),
        ("metallib", ("compute.air", "-o", "pipeline.metallib"), ("compute.air",), 1),
    ]


class BackendActivity:
    """Wall time with two or more applegpu-nt invocations in flight.

    Count after a shell or parked process is acquired. Exclude queue time,
    warmup, cache hits and the AIR linker. This measures overlapping tool
    invocations, not how the OS schedules their CPU time.
    """

    def __init__(self):
        self.lock = threading.Lock()
        self.active = self.peak = self.overlap_ns = self.start = 0

    def run(self, name, process, command, timeout):
        if name != "applegpu-nt":
            return process.run(command, timeout)
        with self.lock:
            self.active += 1
            self.peak = max(self.peak, self.active)
            if self.active == 2:
                self.start = time.monotonic_ns()
        try:
            return process.run(command, timeout)
        finally:
            with self.lock:
                if self.active == 2:
                    self.overlap_ns += time.monotonic_ns() - self.start
                self.active -= 1

    def summary(self):
        with self.lock:
            return {"applegpu-nt peak": self.peak, "applegpu-nt overlap ns": self.overlap_ns}


# Tool runs whose output Darling.tool keeps, and the largest output kept.
KEEP, KEEP_BYTES = 64, 256 << 10
# What a run of either tool depends on besides its arguments and the request's files.
FRONT_END = ("asset.json", "bin/metal", "bin/metallib", "libmetalshim.dylib", "lib/metalfe/libmetal.dylib")
# An option that names a file or a search path, and source that reads a file the arguments don't name.
READS = re.compile(r"@|-(I|F|L|l|i|include|fmodule|working-directory|config)")
INCLUDES = re.compile(rb'#\s*(include|import|include_next|embed)\b(?!\s*<[\w/.]+>)|__has_(include|embed)')


def repeat(directory, args, toolchain):
    """(key, output path) of a tool run in DIRECTORY that depends on its arguments, the files they name and TOOLCHAIN
    alone: a `metal` or `metallib` with one output and only inputs of the request. (None, None): any other run, one
    whose source includes more than the toolchain's own headers, or one whose output is already there."""
    if args[0] not in ("metal", "metallib") or args[-2:-1] != ("-o",) or args.count("-o") != 1:
        return None, None
    directory = Path(directory)
    if (directory / args[-1]).exists():
        return None, None
    digest, inputs = sha256(repr(args).encode()), 0
    for name in FRONT_END:
        try:
            info = (toolchain / name).stat()
        except FileNotFoundError:
            continue
        digest.update(f"{name}\0{info.st_ino}\0{info.st_size}\0{info.st_mtime_ns}\0".encode())
    for arg in args[1:-2]:
        if "/" in arg or READS.match(arg):
            return None, None
        if (directory / arg).is_file():
            data = (directory / arg).read_bytes()
            if not data.startswith((b"BC\xc0\xde", b"\xde\xc0\x17\x0b")) and INCLUDES.search(data):
                return None, None
            digest.update(sha256(data).digest())
            inputs += 1
    return (digest.digest(), directory / args[-1]) if inputs else (None, None)


class Darling:
    """A fixed pool of warm shells that run Apple's tools."""

    def __init__(self, darling, toolchain, jobs, timeout, work=None, park=True, dprefix=None):
        self.darling = darling
        self.timeout = timeout
        self.env = dict(os.environ)
        self.toolchain = toolchain
        self.bin = {name: dview(toolchain / "bin" / name) for name in PARKED}
        shim = toolchain / "libmetalshim.dylib"
        if not shim.is_file() or not all((toolchain / "bin" / n).exists() for n in self.bin):
            raise SystemExit(f"{toolchain} is not a native Metal toolchain (x86sim dev setup metal --native)")
        # Apple's front end, where the toolchain has it (an on-Mac payload's does, with its headers): tile.py compiles
        # its internal vertex function from source (compile_vertex), and the worker takes a mesh function's
        # [[primitive_culled]], layers and viewports out of its AIR with it (meshcull.py, meshlayer.py). Without it each is
        # refused by name.
        self.bin.update({name: dview(toolchain / "bin" / name) for name in OPTIONAL
                         if (toolchain / "bin" / name).exists()})
        self.prefix = f"DYLD_FORCE_FLAT_NAMESPACE=1 DYLD_INSERT_LIBRARIES={shlex.quote(dview(shim))}"
        self.jobs = jobs
        self.idle = queue.Queue()
        for _ in range(jobs):
            self.idle.put(None)
        self.starting = threading.Lock()
        self.up = False
        # Parked tools, per tool and argument list: a queue of `jobs` slots each.
        zygote = toolchain / "liboncczygote.dylib"
        self.zygote = zygote if park and work and zygote.is_file() else None
        self.zdir = work / "parked" if self.zygote else None
        self.pools = {}
        self.taking = threading.Lock()  # held to take several slots of a pool: two threads with some each would wait
        # for the rest forever
        self.backend = BackendActivity()
        self.keeping = threading.Lock()
        self.kept = OrderedDict()  # outputs by `repeat` key, the last used last
        self.unparked = set()  # argument lists whose tool would not park: new processes
        self.warming = threading.Lock()
        self.warmed = None  # the library that warm_library made
        self.cold = []  # when a compile before a tool parks has failed (failed_warm)
        self.replacing = threading.Lock()  # held while a tool is parked in another one's place (park_again)
        # The container's prefix when it is this worker's own (DPREFIX): IDLE_JOBS are disabled there (lean()).
        self.dprefix = Path(dprefix) if dprefix else None

    def overrides(self):
        """launchd's job overrides in the prefix ({} if none or unreadable) and the IDLE_JOBS they leave enabled."""
        try:
            jobs = plistlib.loads((self.dprefix / OVERRIDES).read_bytes())
        except Exception:  # missing, unreadable or not a property list: written anew
            jobs = {}
        if not isinstance(jobs, dict):
            jobs = {}
        return jobs, [j for j in IDLE_JOBS if not (isinstance(jobs.get(j), dict) and jobs[j].get("Disabled") is True)]

    def lean(self):
        """After the first boot: whether the container must boot again, with IDLE_JOBS disabled. Only in the worker's
        own prefix, as Darling made it at that boot (Darling alone sets up a new prefix, and refuses to boot a
        non-empty one it did not make), and only when launchd's job overrides database there lacks a job. Then the
        container is stopped (`darling shutdown`: no overlay is mounted on the prefix), the database is written,
        merged with what it holds, and the caller boots again; launchctl reads it at that boot. A boot after a rest
        finds it in place and costs nothing; a new prefix costs one boot more, once."""
        if not self.dprefix:
            return False
        if not (self.dprefix / "private/var/db").is_dir():  # not a prefix Darling made: nothing is written into it
            log(f"launchd: no Darling prefix at {self.dprefix}, every job stays enabled")
            return False
        if not self.overrides()[1]:
            return False
        try:
            subprocess.run([*self.darling, "shutdown"], stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL,
                           stderr=subprocess.DEVNULL, env=self.env, timeout=self.timeout, check=False)
        except (OSError, subprocess.SubprocessError) as exc:  # it may still run: its prefix is left alone
            log(f"launchd: darling shutdown failed ({exc}), every job stays enabled")
            return True
        path = self.dprefix / OVERRIDES
        jobs, missing = self.overrides()
        for label in missing:
            jobs[label] = {**jobs[label], "Disabled": True} if isinstance(jobs.get(label), dict) else {"Disabled": True}
        temp = None
        try:
            for directory in (path.parent.parent, path.parent):  # as launchd makes them
                directory.mkdir(exist_ok=True)
                os.chmod(directory, 0o755)
            with tempfile.NamedTemporaryFile(dir=path.parent, prefix=".overrides.", delete=False) as out:
                temp = out.name
                out.write(plistlib.dumps(jobs, sort_keys=True))
            os.chmod(temp, 0o600)
            os.replace(temp, path)
        except OSError as exc:
            if temp:
                Path(temp).unlink(missing_ok=True)
            log(f"launchd: cannot write {path} ({exc}), every job stays enabled")
            return True  # stopped all the same: booted again, as before
        log(f"launchd: {len(missing)} jobs a compile never uses disabled in {self.dprefix}, booting again")
        return True

    def boot(self):
        """The first shell, which starts the container: Apple's compiler must run in it. A start that fails (seen once,
        with a load of 120 on 24 threads) is logged with what Darling said and tried once more, a container of the
        worker's own stopped first: a server that ends here is an app's first launch without its pipelines."""
        for last in (False, True):
            with tempfile.TemporaryFile() as errors:  # Darling's own words: LOOP drops those of the commands
                start = time.monotonic()
                shell = Shell(self.darling, self.env, errors=errors)
                try:
                    if not shell.run(f"{self.prefix} exec {shlex.quote(self.bin['applegpu-nt'])} --version", self.timeout):
                        return shell
                    shell.close()
                    why = "Apple's applegpu-nt does not start in Darling"
                except Temporary as exc:
                    why = str(exc)
                errors.seek(max(0, errors.seek(0, os.SEEK_END) - 2000))
                said = " | ".join(errors.read().decode(errors="replace").splitlines()) or "nothing"
            log(f"Darling did not start after {time.monotonic() - start:.2f} s ({why}; it said: {said}): "
                f"{'giving up' if last else 'trying once more'}")
            if last:
                raise Temporary(why)
            if self.dprefix:
                try:
                    subprocess.run([*self.darling, "shutdown"], stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL,
                                   stderr=subprocess.DEVNULL, env=self.env, timeout=self.timeout, check=False)
                except (OSError, subprocess.SubprocessError) as exc:
                    log(f"darling shutdown failed ({exc})")
            time.sleep(1)

    def start(self):
        """A new shell. The first one starts the container alone: shells started together on a stopped container
        would each find a half-made prefix and refuse it."""
        with self.starting:
            if not self.up:
                start = time.monotonic()
                shell = self.boot()
                if self.lean():
                    shell.close()
                    shell = self.boot()
                self.up = True
                log(f"Darling up in {time.monotonic() - start:.2f} s")
                return shell
        return Shell(self.darling, self.env)

    @contextmanager
    def shell(self):
        shell = self.idle.get()
        try:
            if shell is None or not shell.alive():
                shell = None
                shell = self.start()
            yield shell
        finally:
            self.back(shell)

    def back(self, shell):
        """SHELL's slot is free again. A tool that hung in it is ended in the container, or one that needed longer than
        anyone waits for it: it would stay there for as long as the container, and every retry would add one."""
        try:
            if shell and shell.hung and shell.leads:
                left, other = "no shell", None
                try:
                    other = Shell(self.darling, self.env)
                    left = other.run(f"kill -9 -- -{shell.leads}", 10)
                except TEMPORARY as exc:
                    left = exc
                finally:
                    if other:
                        other.close()
                log(f"a tool that took too long {f'may still run in the container ({left})' if left else 'was ended'}")
        finally:
            self.idle.put(shell if shell and shell.alive() else None)

    def warm(self):
        """Start every shell and page in both tools."""
        shells = [self.idle.get() for _ in range(self.jobs)]
        try:
            for i in range(self.jobs):
                shells[i] = self.start()
                shells[i].run(f"{self.prefix} exec {shlex.quote(self.bin['applegpu-nt'])} --version", self.timeout)
        finally:
            for s in shells:
                self.back(s)

    def pool(self, key):
        with self.starting:
            pool = self.pools.get(key)
            if pool is None:
                # Last in, first out: sequential requests reuse one parked tool, concurrent ones park more.
                pool = self.pools[key] = queue.LifoQueue()
                for _ in range(self.jobs):
                    pool.put(None)
            return pool

    def park(self, name, args, directory, inputs=None):
        """A parked NAME with ARGS. It parks at its first access to one of the request's input files, which are
        named relative to the request directory like everything else in ARGS: INPUTS, or those of ARGS that are
        files in DIRECTORY."""
        if inputs is None:
            outputs = {b for a, b in zip(args, args[1:]) if a == "-o"}
            inputs = [a for a in args if not a.startswith("-") and a not in outputs
                      and (Path(directory) / a).is_file()]
        if not inputs or any(":" in a for a in inputs):
            raise Temporary("no input to park at")
        if not self.up:
            with self.shell():  # the container, started by its first shell alone
                pass
        self.zdir.mkdir(mode=0o700, exist_ok=True)
        (self.zdir / "tmp").mkdir(mode=0o700, exist_ok=True)
        where = shlex.quote(dview(self.zdir))

        def start(ahead=""):
            command = (f"cd {where} && TMPDIR={shlex.quote(dview(self.zdir / 'tmp'))} {self.prefix}:"
                       f"{shlex.quote(dview(self.zygote))} ONCC_ZYGOTE_PARK={shlex.quote(':'.join(inputs))} {ahead}"
                       f"ONCC_ZYGOTE_ERR=.{name}.err exec {shlex.quote(self.bin[name])} "
                       + " ".join(shlex.quote(a) for a in args))
            return Zygote(self.darling, self.env, command, self.timeout)

        def without():
            zygote = start()
            zygote.unwarmed = inputs
            return zygote

        if name != "applegpu-nt" or set(inputs) != set(WARM_INPUTS):
            return start()
        begun = time.monotonic()
        library = self.warm_library()
        if not library:
            return without()
        zygote = None
        with tempfile.TemporaryDirectory(prefix="warm.", dir=self.zdir, ignore_cleanup_errors=True) as ahead:
            for path, data in zip(WARM_INPUTS, (WARM_SCRIPT, library)):
                (Path(ahead) / path).write_bytes(data)
            try:
                zygote = start(f"ONCC_ZYGOTE_WARM={shlex.quote(dview(ahead))} ")
                output = Path(ahead) / args[args.index("-o") + 1]
                if output.is_file() and output.stat().st_size:
                    return zygote
                why = "it wrote nothing"
            except Temporary as exc:
                why = str(exc)
        if zygote:
            zygote.close()
        log(f"{name}: a compile before it parks failed ({why}), parked without")
        with self.warming:
            self.failed_warm(begun)
        return without()

    def failed_warm(self, begun):
        """A compile before a tool parks has failed, one that began at BEGUN. Load may have been the cause, so there is
        another try after WARM_AGAIN; the second failure is for good. Several that ran at once are one."""
        if not self.cold or begun > self.cold[-1]:
            self.cold.append(time.monotonic())

    def warms(self):
        """Whether a tool may compile something before it parks (failed_warm)."""
        return not self.cold or len(self.cold) == 1 and time.monotonic() - self.cold[0] >= WARM_AGAIN

    def park_again(self, pool, parked, name, args):
        """PARKED, back from a request, parked without a compile before it, and one may be tried again: put a tool that
        parks with it in its slot of POOL. The request does not wait for that. PARKED stays if none parks. One tool at a
        time (the caller has taken `replacing`), as parking may take long under load: the others serve the requests."""
        def replace():
            zygote = parked
            try:
                zygote = self.park(name, args, None, parked.unwarmed)
            except Exception as exc:  # the one that is there works
                parked.unwarmed = None
                log(f"{name}: not parked again ({exc})")
            else:
                log(f"{name}: parked again, {'without' if zygote.unwarmed else 'after'} a compile")
            finally:
                self.replacing.release()
                pool.put(zygote)
            if zygote is not parked:
                parked.close()

        try:
            threading.Thread(target=replace, name="park-again", daemon=True).start()
        except RuntimeError:  # no thread to be had now
            self.replacing.release()
            pool.put(parked)

    def warm_library(self):
        """WARM_AIR as a library, made once, or None: this toolchain's metallib does not take it, or applegpu-nt failed
        with it (failed_warm)."""
        with self.warming:
            if not self.warms():
                return None
            if self.warmed is None:
                begun = time.monotonic()
                try:
                    with tempfile.TemporaryDirectory(prefix="warm.", dir=self.zdir, ignore_cleanup_errors=True) as d:
                        (Path(d) / "compute.air").write_bytes(WARM_AIR)
                        self.run_tool(d, "metallib", "compute.air", "-o", "pipeline.metallib")
                        self.warmed = (Path(d) / "pipeline.metallib").read_bytes()
                except (*TEMPORARY, ValueError) as exc:
                    log(f"no library to compile before applegpu-nt parks ({exc})")
                    self.failed_warm(begun)
            return self.warmed

    def forked(self, name, args, directory):
        """NAME run by its parked process for ARGS in DIRECTORY: its exit status, or None for a new process."""
        key = (name, tuple(args))
        if key in self.unparked:
            return None
        pool = self.pool(key)
        zygote = pool.get()
        try:
            if zygote is None or not zygote.alive():
                zygote = None
                try:
                    zygote = self.park(name, args, directory)
                except Temporary as exc:
                    self.unparked.add(key)
                    log(f"{name} {' '.join(args)}: not parked ({exc}), new processes instead")
                    return None
            FORKS.ran = True
            return self.backend.run(name, zygote, dview(directory), self.timeout)
        finally:
            if not zygote or not zygote.alive():
                pool.put(None)
            elif zygote.unwarmed and self.warms() and self.replacing.acquire(blocking=False):
                self.park_again(pool, zygote, name, args)
            else:
                pool.put(zygote)

    def prepark(self, tools):
        """Park TOOLS before any request asks for them: (name, args, inputs, slots) each, `slots` of the tool's
        `jobs` pool slots, all at once. A first request then forks a parked tool instead of starting one in Darling
        (0.1-0.3 s each). A tool that will not park is left to its first request. The number parked."""
        if not self.zygote:
            return 0
        start = time.monotonic()
        parked = []

        def fill(name, args, inputs, slots):
            key = (name, tuple(args))
            if key in self.unparked:
                return
            pool = self.pool(key)
            with self.taking:
                held = [pool.get() for _ in range(max(1, min(slots, self.jobs)))]

            def one(i):
                if held[i] is not None and held[i].alive():
                    return
                held[i] = None
                try:
                    held[i] = self.park(name, args, None, list(inputs))
                    parked.append(name)
                except Temporary as exc:
                    self.unparked.add(key)
                    log(f"{name} {' '.join(args)}: not parked ahead ({exc}), new processes instead")
                except Exception as exc:  # a dead container: the first request parks it
                    log(f"{name} {' '.join(args)}: not parked ahead ({exc})")

            try:
                threads = [threading.Thread(target=one, args=(i,), daemon=True) for i in range(len(held))]
                for t in threads:
                    t.start()
                for t in threads:
                    t.join()
            finally:
                for z in held:
                    pool.put(z if z and z.alive() else None)

        threads = [threading.Thread(target=fill, args=tool, daemon=True) for tool in tools]
        for t in threads:
            t.start()
        for t in threads:
            t.join()
        log(f"parked {len(parked)} tools ahead in {time.monotonic() - start:.2f} s")
        return len(parked)

    def unpark(self):
        """Stop every parked tool."""
        with self.starting:
            pools = list(self.pools.values())
        with self.taking:
            for pool in pools:
                slots = [pool.get() for _ in range(self.jobs)]
                for z in slots:
                    if z:
                        z.close()
                for _ in slots:
                    pool.put(None)

    def sees(self, directory):
        """Whether Darling has DIRECTORY too: a container's mounts are those of when its holder started. Temporary if
        the shell could not look, as one that cannot fork."""
        with tempfile.NamedTemporaryFile(dir=directory) as probe, self.shell() as shell:
            rc = shell.run(f"[ -f {shlex.quote(dview(Path(probe.name)))} ]", self.timeout)
        if rc not in (0, 1):
            raise Temporary(f"the shell could not look ({rc})")
        return rc == 0

    def move(self, work):
        """Park the tools in WORK from now on. They keep files of their own there while they compile."""
        if self.zygote:
            self.zdir = work / "parked"
            self.unpark()

    def rest(self):
        """Stop every shell and the container (its prefix is the worker's own). The next compile starts them."""
        self.unpark()
        shells = [self.idle.get() for _ in range(self.jobs)]
        try:
            for s in shells:
                if s:
                    s.close()
            with self.starting:
                subprocess.run([*self.darling, "shutdown"], stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL,
                               stderr=subprocess.DEVNULL, timeout=self.timeout, check=False)
                self.up = False
        finally:
            for _ in shells:
                self.idle.put(None)

    def tool(self, directory, *args):
        """batch.tool: run a named Apple tool in DIRECTORY, ValueError on failure. A generator process asks the
        server for it (Generators), so every compile shares these shells and parked tools. A run it has made before
        (`repeat`) is answered from memory: every tile pipeline compiles the same internal vertex function. Where only
        new processes may run it does run again, as what is in memory may be a fork's, and is replaced."""
        key, output = repeat(directory, args, self.toolchain)
        with self.keeping:
            kept = None if getattr(FORKS, "off", False) else self.kept.get(key)
            if kept is not None:
                self.kept.move_to_end(key)
        if kept is not None:
            FORKS.ran = True  # a fork may have written it
            output.write_bytes(kept)
            return
        self.run_tool(directory, *args)
        if key and output.is_file() and output.stat().st_size <= KEEP_BYTES:
            with self.keeping:
                self.kept[key] = output.read_bytes()
                self.kept.move_to_end(key)
                while len(self.kept) > KEEP:
                    self.kept.popitem(last=False)

    def run_tool(self, directory, *args):
        name, rest = args[0], args[1:]
        if name not in self.bin:
            raise ValueError(f"unknown tool {name}")
        err = Path(directory) / f".{name}.err"
        # The front end links the runtime's archives in place. Only these inputs
        # are host paths. Other tool arguments are relative to the request.
        if name == "metal":
            rest = tuple(dview(a) if a.startswith("/") and a.endswith(".rtlib") else a for a in rest)
        quoted = " ".join(shlex.quote(a) for a in rest)
        where = shlex.quote(dview(directory))
        command = (f"cd {where} && TMPDIR={where} {self.prefix} exec {shlex.quote(self.bin[name])} {quoted}"
                   f" 2>{shlex.quote(dview(err))}")
        start = time.monotonic()
        try:
            forks = self.zygote and name in PARKED and not getattr(FORKS, "off", False)
            rc = self.forked(name, rest, directory) if forks else None
            if rc is not None and 128 <= rc < FORK_FAILED:  # a signal: the fork may be to blame, not the pipeline
                log(f"{name} crashed in a fork ({rc}), once more in a new process")
                rc = None
            if rc is None:
                with self.shell() as shell:
                    rc = self.backend.run(name, shell, command, self.timeout)
        finally:
            TIMES.add(name, time.monotonic() - start)
        if rc:
            text = err.read_text(errors="replace").strip() if err.exists() else ""
            if rc >= 128:  # killed by a signal
                raise Temporary(f"{name} crashed ({rc}) {text}".strip())
            if not text:  # a tool says what is wrong with its input: this one had no room for the words either
                raise Temporary(f"{name} failed ({rc}) and did not say why")
            if NAMELESS in text or FULL in text:
                raise Temporary(f"{name}: {text}")
            FORKS.refused = True
            raise ValueError(text)
        err.unlink(missing_ok=True)

    def close(self):
        self.unpark()
        while not self.idle.empty():
            shell = self.idle.get_nowait()
            if shell:
                shell.close()


class Times(threading.local):
    """Per-request tool times, for the log line."""

    def reset(self):
        self.items = {}

    def add(self, name, seconds):
        items = getattr(self, "items", {})
        items[name] = items.get(name, 0.0) + seconds
        self.items = items


TIMES = Times()
# `ahead` is set in a thread that compiles ahead of need (a prefetch), `job` to the compile it does (Job).
PRIORITY = threading.local()
# In a compile's thread: `ran` where a tool of it has run in a fork of a parked one, or its output came from memory
# (Darling.tool); `off` while neither may be. `refused` where one of Apple's tools has refused its input.
FORKS = threading.local()


@contextmanager
def new_processes():
    """The tools that this thread runs are new processes, not forks of parked ones."""
    FORKS.off = True
    try:
        yield
    finally:
        FORKS.off = False


class Job:
    """A compile on its way: its end, its reply (None: refused, and why), and whether a live request has joined it,
    which a compile ahead of need starts without."""

    def __init__(self):
        self.done, self.data, self.why, self.wanted = threading.Event(), None, None, False


class Generator:
    """The generator processes' slots (Generators). A thread compiling for a live request takes a free one before
    any thread compiling ahead. One compiling ahead counts as live from when a live request joins its job."""

    def __init__(self, slots=1):
        self.cond = threading.Condition()
        self.slots, self.busy, self.live = slots, 0, 0

    def acquire(self):
        ahead, job, live = getattr(PRIORITY, "ahead", False), getattr(PRIORITY, "job", None), False
        with self.cond:
            try:
                while True:
                    if not live and (not ahead or (job and job.wanted)):
                        live = True
                        self.live += 1
                    if self.busy < self.slots and (live or not self.live):
                        break
                    self.cond.wait()
            finally:
                if live:
                    self.live -= 1
            self.busy += 1

    def want(self, job):
        """A live request waits for JOB."""
        with self.cond:
            job.wanted = True
            self.cond.notify_all()

    def release(self):
        with self.cond:
            self.busy -= 1
            self.cond.notify_all()

    def __enter__(self):
        self.acquire()
        return self

    def __exit__(self, *exc):
        self.release()


# A generator larger than this (MiB private dirty) after a compile exits, and the next compile forks a fresh one: a bound
# for a pipeline that leaves a large heap behind. Over lean's g15s, the Godot and the c3, k9b and gon1 request sets in 4
# generators each, no generator passes 18.
GENERATOR_MB = 40
# Generators idle for this many seconds exit, all but the KEEP_GENERATORS used last: the memory a burst of compiles
# took goes back once it ends.
REAP_AFTER = 30
KEEP_GENERATORS = 1


def private_mb():
    """This process's private dirty memory in MiB, or 0 where the kernel does not say."""
    try:
        with open("/proc/self/smaps_rollup") as f:
            for line in f:
                if line.startswith("Private_Dirty:"):
                    return int(line.split()[1]) / 1024
    except OSError:
        pass
    return 0


def portable(exc):
    """EXC as it can go to another process: itself, or a Temporary or ValueError that names it."""
    try:
        pickle.loads(pickle.dumps(exc))
        return exc
    except Exception:
        return (Temporary if isinstance(exc, TEMPORARY) else ValueError)(f"{type(exc).__name__}: {exc}")


# The first module an import statement names, anywhere in a source file.
IMPORTS = re.compile(r"^[ \t]*(?:from|import)[ \t]+(\w+)", re.M)


def import_lazy(tools):
    """Import the modules in TOOLS that the loaded ones import only when a compile needs them (tiles, linkage, mesh and
    others). Without bytecode files, a generator that imports them itself compiles their source again at its first
    compile, 5 to 25 ms of it."""
    done = set()
    while True:
        files = {Path(m.__file__) for m in list(sys.modules.values()) if getattr(m, "__file__", None)}
        files = {f for f in files if f.parent == tools and f.suffix == ".py"} - done
        if not files:
            return
        done |= files
        for name in {n for f in files for n in IMPORTS.findall(f.read_text())}:
            if name not in sys.modules and name != "oncc" and (tools / f"{name}.py").is_file():
                importlib.import_module(name)


def fork_call(function, *args):
    """FUNCTION(*ARGS) in a forked child, which exits with its result and never returns into the caller. Returns the
    child's pid."""
    pid = os.fork()
    if pid:
        return pid
    code = 1
    try:
        code = function(*args) or 0
    except BaseException:
        traceback.print_exc()
    finally:
        os._exit(code)


class Generators:
    """The recipe generator in processes of its own, one per parallel compile. Its Python (batch.py and Mesa's
    instruction decoder in particular) keeps module state and is not thread safe, and threads would share one core
    under the GIL: in processes, the Python of every compile runs at once. A spawner, forked while the server has no
    threads yet, holds the generator with its instruction tables loaded and forks a generator whenever a compile finds
    none idle, so they share those pages and start in milliseconds. Apple's tools still run in the server's Darling
    pools: a generator sends each tool run over its socket and waits for the result, so all compiles share one set of
    shells and parked tools, and a tool's failure reaches the generator as the same exception."""

    def __init__(self, compiler, size, timeout, preload=()):
        self.compiler, self.timeout = compiler, timeout
        self.gate = Generator(size)
        # Idle generators (pid, socket, idle since), the one used last at the end.
        self.lock, self.idle, self.reaper, self.retired = threading.Lock(), [], None, 0
        self.cond = threading.Condition(self.lock)
        self.spawning = threading.Lock()
        ours, theirs = socket.socketpair()
        self.spawner_pid = fork_call(self.spawner, theirs, ours, preload)
        theirs.close()
        self.spawn_socket = ours

    def spawner(self, sock, other, preload):
        """The spawner: a generator for every byte read, sent back as its pid and socket; exits at end of file."""
        other.close()
        signal.signal(signal.SIGINT, signal.SIG_IGN)  # the server stops it
        signal.signal(signal.SIGCHLD, signal.SIG_IGN)  # its generators leave no zombies
        for load in preload:
            try:
                load()
            except Exception as exc:  # each generator loads it at its first compile (and refuses that, if it fails)
                log(f"recipe generator: not loaded ahead: {type(exc).__name__}: {exc}")
        gc.freeze()  # no collection writes to the loaded generator's pages, which its generators share
        while sock.recv(1):
            mine, theirs = socket.socketpair()
            pid = fork_call(self.generator, theirs, sock, mine)
            theirs.close()
            socket.send_fds(sock, [pid.to_bytes(4, "little")], [mine.fileno()])
            mine.close()
        return 0

    def generator(self, sock, *others):
        """A generator process: the compiler's generate() for one request at a time, until end of file."""
        for other in others:
            other.close()
        signal.signal(signal.SIGCHLD, signal.SIG_DFL)  # subprocess waits for its children
        conn = Connection(sock.detach())

        def tool(directory, *args):  # batch.tool: the server runs it
            try:
                conn.send(("tool", str(directory), args))
                failure = conn.recv()
            except (EOFError, OSError):
                os._exit(0)  # the server is gone
            if failure is not None:
                raise failure

        served = self.compiler.batch.tool
        for module in list(sys.modules.values()):  # and modules that imported it by name (mesh.py)
            if getattr(module, "tool", None) is served:
                module.tool = tool
        self.compiler.batch.tool = tool
        while True:
            try:
                capture, digest = conn.recv()
            except EOFError:
                return 0
            cpu = time.process_time()
            try:
                reply = ("done", self.compiler.generate(Path(capture), digest))
            except Exception as exc:
                reply = ("error", portable(exc))
            retire = private_mb() > GENERATOR_MB
            conn.send((*reply, time.process_time() - cpu, retire))
            if retire:
                return 0

    def spawn(self):
        with self.spawning:
            try:
                self.spawn_socket.sendall(b"g")
                data, fds, _, _ = socket.recv_fds(self.spawn_socket, 4, 1)
            except OSError as exc:
                raise Temporary(f"no recipe generator: {exc}") from exc
        if len(data) != 4 or len(fds) != 1:
            for fd in fds:
                os.close(fd)
            raise Temporary("no recipe generator: the spawner is gone")
        return int.from_bytes(data, "little"), Connection(fds[0])

    def exchange(self, conn, capture, digest):
        """One compile in a generator: ("done", reply) or ("error", exception), and whether the generator exits. OSError
        or EOFError: it is gone."""
        conn.send((str(capture), digest))
        while True:
            if not conn.poll(self.timeout):
                raise TimeoutError(f"no answer in {self.timeout} s")
            message = conn.recv()
            if message[0] != "tool":
                kind, result, cpu, retire = message
                TIMES.add("python", cpu)
                return kind, result, retire
            try:
                self.compiler.darling.tool(message[1], *message[2])
                failure = None
            except Exception as exc:
                failure = portable(exc)
            conn.send(failure)

    def compile(self, capture, digest):
        """The compiler's generate(CAPTURE, DIGEST) in an idle generator process, or a new one."""
        waited = time.monotonic()
        with self.gate:
            TIMES.add("wait", time.monotonic() - waited)
            with self.lock:
                pid, conn = self.idle.pop()[:2] if self.idle else (None, None)
            if conn is None:
                pid, conn = self.spawn()
            try:
                kind, result, retire = self.exchange(conn, capture, digest)
            except BaseException as exc:
                conn.close()
                # One that ended its socket has exited (and the spawner reaped it: its pid may be another's now).
                if not isinstance(exc, (EOFError, BrokenPipeError, ConnectionResetError)):
                    try:
                        os.kill(pid, signal.SIGKILL)
                    except OSError:
                        pass
                if isinstance(exc, (OSError, EOFError)):
                    raise Temporary(f"recipe generator {pid} lost: {type(exc).__name__}: {exc}") from exc
                raise
            with self.lock:
                if retire:
                    conn.close()
                    self.retired += 1
                else:
                    self.idle.append((pid, conn, time.monotonic()))
                if self.reaper is None:
                    self.reaper = threading.Thread(target=self.reap, name="generator-reaper", daemon=True)
                    self.reaper.start()
                self.cond.notify()
        if kind == "error":
            raise result
        return result

    def reap(self):
        """Stop the generators idle for REAP_AFTER seconds, all but the KEEP_GENERATORS used last. It sleeps until
        one is due."""
        with self.cond:
            while True:
                if len(self.idle) <= KEEP_GENERATORS:
                    self.cond.wait()
                    continue
                due = self.idle[0][2] + REAP_AFTER - time.monotonic()
                if due > 0:
                    self.cond.wait(due)
                    continue
                self.idle.pop(0)[1].close()  # end of file: it exits

    def stop(self):
        """Stop the idle generators. A compile forks new ones."""
        with self.lock:
            idle, self.idle = self.idle, []
        for _, conn, _ in idle:
            conn.close()  # end of file: it exits

    def close(self):
        self.stop()
        self.spawn_socket.close()
        try:
            os.waitpid(self.spawner_pid, 0)
        except ChildProcessError:
            pass


class Contents:
    """The SHA-256 of large files, kept in DIR/contents by path, inode, size and times: a file is read once, and one
    installed again with the same bytes has the same hash. Without a DIR every file is read."""

    READERS = 4  # files read at once: the largest is a third of the bytes

    def __init__(self, root=None):
        self.path, self.known, self.used = root and root / "contents", {}, {}
        if root:
            private_dir(root)
            try:
                known = json.loads(self.path.read_text())
                if isinstance(known, dict):
                    self.known = {k: v for k, v in known.items() if isinstance(v, str) and len(v) == 64}
            except (OSError, ValueError):
                pass  # none yet, or damaged: read the files

    def digest(self, path):
        with open(path, "rb") as file:
            info = os.fstat(file.fileno())
            key = f"{path}\0{info.st_ino}\0{info.st_size}\0{info.st_mtime_ns}\0{info.st_ctime_ns}"
            if key not in self.known:
                self.known[key] = hashlib.file_digest(file, "sha256").hexdigest()
        self.used[key] = self.known[key]
        return self.used[key]

    def digests(self, paths):
        """The hashes of PATHS, in their order."""
        with ThreadPoolExecutor(self.READERS, thread_name_prefix="contents") as pool:
            return list(pool.map(self.digest, paths))

    def save(self):
        """Keep the hashes this version used, for the next start."""
        if self.path:
            keep(self.path, json.dumps(self.used).encode())


def version(tools, mesa, toolchain, chip, contents=None):
    """What a cached reply depends on besides the request."""
    return version_later(tools, mesa, toolchain, chip, contents)()


def version_later(tools, mesa, toolchain, chip, contents=None):
    """version(), without reading the large files yet: a function that reads them and returns it. A file that is missing
    is an error here."""
    contents = contents or Contents()
    h, large = sha256(b"oncc1\0" + chip.encode()), []
    for path in sorted([*tools.glob("*.py"), *tools.glob("*.c")]):
        if not path.name.startswith("test_"):
            h.update(path.name.encode() + b"\0" + path.read_bytes())
    # agx3_table.py and the descriptions, and the C decoder libagx3walk.so is built from (agx3walk.py)
    for path in sorted((mesa / "src/aurora/compiler/agx3_compose").glob("agx3*")):
        if path.suffix in (".py", ".txt", ".c", ".h"):
            h.update(path.name.encode() + b"\0" + path.read_bytes())
    for name in ("asset.json", "bin/air-nt", "bin/air-lld", "lib/libapplegpu-nt.dylib", "lib/libMTLPasses.dylib",
                 "libmetalshim.dylib"):
        large.append((name, toolchain / name))
    # What parks the tools and leaves out a step of theirs, and the front end that rewrites mesh functions (meshcull.py,
    # meshlayer.py), when the toolchain has them.
    for name in ("liboncczygote.dylib", "bin/metal", "lib/metalfe/libmetal.dylib"):
        if (toolchain / name).is_file():
            large.append((name, toolchain / name))
    for path in sorted((toolchain / "lib/applegpu-nt").glob("*.metallib")):
        large.append((path.name, path))
    # A changed runtime can supply a different implementation for the same AIR.
    import runtimelib
    try:
        root = runtimelib.runtime_root()
    except ValueError:
        large.append(("no-runtime", None))
    else:
        large += [(path, path) for path in [root / runtimelib.VERSION_PLIST, *runtimelib.archives(root)]]
    for _, path in large:
        if path:
            path.stat()

    def read():
        digests = iter(contents.digests([path for _, path in large if path]))
        for name, path in large:
            h.update(f"{name}\0{next(digests)}\0".encode() if path else name.encode())
        contents.save()
        return h.hexdigest()[:16]
    return read


def private_dir(root):
    root.mkdir(mode=0o700, parents=True, exist_ok=True)
    info = root.lstat()
    if not stat.S_ISDIR(info.st_mode) or info.st_uid != os.getuid() or info.st_mode & 0o077:
        raise SystemExit("cache must be a private directory owned by this user")


def user_cache(environ=os.environ):
    """The user's cache of the runtime ISIM_RUNTIME_ROOT names, for every device of theirs: a request holds functions of
    that runtime, so another build's history is of no use to it."""
    import runtimelib
    build = plistlib.loads((runtimelib.runtime_root() / runtimelib.VERSION_PLIST).read_bytes())["ProductBuildVersion"]
    if not re.fullmatch(r"\w+", build):
        raise ValueError(f"the runtime's build is {build!r}")
    home = environ.get("XDG_CACHE_HOME", "")
    return (Path(home) if os.path.isabs(home) else Path.home() / ".cache") / "isim/native" / build


def frame(*records):
    return b"".join(len(r).to_bytes(4, "little") + r for r in records)


def records(data):
    """The length-prefixed records of a request."""
    out, at = [], 0
    while at < len(data):
        n = int.from_bytes(data[at:at + 4], "little")
        if at + 4 + n > len(data):
            raise ValueError("truncated record")
        out.append(data[at + 4:at + 4 + n])
        at += 4 + n
    return out


def write_once(path, data):
    if path.exists():
        return
    with tempfile.NamedTemporaryFile(dir=path.parent, delete=False) as entry:
        try:
            entry.write(data)
            entry.flush()
            os.replace(entry.name, path)
        finally:
            Path(entry.name).unlink(missing_ok=True)


class History:
    """The pipelines this device compiled, or was given (`import`), by the SHA-256 of the libraries they use:
    p/<id> a pipeline (descriptor, state, its libraries' digests, the records after the accept record), l/<sha256>
    a library, i/<sha256> the pipelines that use it. Kept apart from the cache, so an update of the generator or the
    toolchain compiles them again ahead of need."""

    def __init__(self, root):
        private_dir(root)
        for name in ("p", "l", "i"):
            (root / name).mkdir(mode=0o700, exist_ok=True)
        self.root, self.lock = root, threading.Lock()
        accept = root / "accept"
        self.accept = accept.read_bytes() if accept.exists() else b""

    def set_accept(self, accept):
        """The accept record mtlvk frames requests with on this device (its driver's)."""
        if accept and accept != self.accept:
            with self.lock:
                tmp = self.root / ".accept"
                tmp.write_bytes(accept)
                os.replace(tmp, self.root / "accept")
                self.accept = accept

    def add(self, request):
        """Keep a live request's pipeline. Returns whether it is new."""
        try:
            parts = records(request)
        except ValueError:
            return False
        if len(parts) < 4:
            return False
        if len(parts) > 4:
            self.set_accept(parts[4])
        return self.keep(parts[:4], parts[5:])

    def keep(self, body, extra=()):
        """Keep a pipeline: its four records and the records that follow the accept record (dynamic libraries)."""
        if not body[2]:
            return False
        libs = [sha256(data).digest() if data else b"" for data in body[2:4]]
        entry = frame(body[0], body[1], libs[0], libs[1], frame(*extra))
        ident = sha256(entry).hexdigest()
        path = self.root / "p" / ident
        if path.exists():
            return False
        for lib, data in zip(libs, body[2:4]):
            if lib:
                write_once(self.root / "l" / lib.hex(), data)
        write_once(path, entry)
        with self.lock:
            for lib in dict.fromkeys(lib for lib in libs if lib):
                with open(self.root / "i" / lib.hex(), "a") as index:
                    index.write(ident + "\n")
        return True

    def requests(self, lib, accept=b""):
        """The known pipelines that use library ``lib`` (its SHA-256), framed as mtlvk frames them for a driver whose
        accept record is ``accept`` (default: the latest one seen)."""
        try:
            idents = (self.root / "i" / lib.hex()).read_text().split()
        except (FileNotFoundError, ValueError):
            return
        yield from self.framed(dict.fromkeys(idents), accept)

    def everything(self, accept=b""):
        """Every known pipeline, framed the same way, in the order they were first asked for."""
        found = []
        for entry in os.scandir(self.root / "p"):
            try:
                found.append((entry.stat(follow_symlinks=False).st_mtime_ns, entry.name))
            except FileNotFoundError:
                continue
        yield from self.framed((name for _, name in sorted(found)), accept)

    def framed(self, idents, accept=b""):
        """The requests of the pipelines named IDENTS."""
        accept = accept or self.accept
        for ident in idents:
            try:
                txt, state, vertex, fragment, extra = records((self.root / "p" / ident).read_bytes())
                vs = (self.root / "l" / vertex.hex()).read_bytes()
                fs = (self.root / "l" / fragment.hex()).read_bytes() if fragment else b""
            except (OSError, ValueError):
                continue
            if extra and not accept:
                continue  # its dynamic libraries follow an accept record, and only that
            yield frame(txt, state, vs, fs) + (frame(accept) + extra if accept else b"")


def keep(path, data):
    """Write DATA to PATH in one step: a reader finds all of it or what was there before."""
    with tempfile.NamedTemporaryFile(dir=path.parent, delete=False) as entry:
        try:
            entry.write(data)
            entry.flush()
            os.replace(entry.name, path)
        finally:
            Path(entry.name).unlink(missing_ok=True)


# The disk the cached replies of every version may take, and how old an entry's time gets before a hit renews it.
CACHE_BYTES, RENEW = 256 << 20, 24 * 3600


class Cache:
    """worker.py's entry format, in a directory per generator and toolchain version. Together the versions take LIMIT
    bytes of disk at most: past it, the entries used longest ago go. SALT names the version's directory, or is a Future
    of the name: what needs the directory waits for it."""

    def __init__(self, root, salt, limit=CACHE_BYTES):
        private_dir(root)
        self.root, self.salt, self.limit, self.lock = root, salt, limit, threading.Lock()
        if not isinstance(salt, Future):
            self.dir.mkdir(mode=0o700, exist_ok=True)
        self.trim()

    @property
    def dir(self):
        return self.root / (self.salt.result() if isinstance(self.salt, Future) else self.salt)

    def entries(self):
        """(time, bytes on disk, path) of every version's entries, and of what a killed writer left."""
        found = []
        for version in self.root.iterdir():
            if version.name == "history" or version.is_symlink() or not version.is_dir():
                continue
            for entry in os.scandir(version):
                try:
                    info = entry.stat(follow_symlinks=False)
                except FileNotFoundError:
                    continue
                if stat.S_ISREG(info.st_mode):
                    found.append((info.st_mtime, info.st_blocks * 512, entry.path))
        return found

    def trim(self):
        """Count the entries; past the limit, remove the oldest down to three quarters of it."""
        with self.lock:
            found = self.entries()
            self.bytes = sum(size for _, size, _ in found)
            if self.bytes > self.limit:
                for _, size, path in sorted(found):
                    Path(path).unlink(missing_ok=True)
                    self.bytes -= size
                    if self.bytes <= self.limit * 3 // 4:
                        break

    def has(self, key):
        return (self.dir / key.hex()).exists()

    def get(self, key):
        try:
            with (self.dir / key.hex()).open("rb") as entry:
                checksum = entry.read(32)
                data = entry.read(MAX_REPLY + 1)
                if time.time() - os.fstat(entry.fileno()).st_mtime > RENEW:
                    os.utime(entry.fileno())
        except FileNotFoundError:
            return None
        except OSError as exc:
            raise ValueError(f"unreadable native shader cache entry: {exc}") from exc
        if sha256(key + data).digest() != checksum:
            raise ValueError("corrupt native shader cache entry")
        return data

    def put(self, key, data):
        path = self.dir / key.hex()
        keep(path, sha256(key + data).digest() + data)
        with self.lock:
            self.bytes += max(4096, len(data) + 4127 & ~4095)
            full = self.bytes > self.limit
        if full:
            self.trim()


class Compiler:
    memory = None  # the compiles' folder in memory, while they use one (use_memory)
    made = None  # the one this server made, to remove at its end
    unseen = False  # Darling does not see the folder on disk (check_work)
    stayed = False  # the log says that the compiles stay in memory for that reason (leave_memory)

    def __init__(self, args):
        import batch
        from extract import isa_of
        import recipes
        import relocate
        import worker
        self.batch, self.recipes, self.worker = batch, recipes, worker
        self.chip, self.mesa, self.work = args.chip, args.mesa, args.work
        self.darling = Darling(args.darling, args.toolchain, args.jobs, args.timeout, args.work,
                               getattr(args, "park", True), getattr(args, "dprefix", None))
        batch.tool = self.darling.tool
        self.argv = bool(inspect.signature(batch.main).parameters)
        # A worker whose compile_pair takes a batch hook decides the request kind (render pair, compute kernel)
        # itself; an older one compiles render pairs only.
        self.hook = "batch" in inspect.signature(worker.compile_pair).parameters
        self.cache = None
        if args.cache:
            read, salt = version_later(args.tools, args.mesa, args.toolchain, args.chip, Contents(args.cache)), Future()
            self.cache = Cache(args.cache, salt)
        self.pending = {}
        self.lock, self.moving = threading.Lock(), threading.Lock()
        self.stats = {"requests": 0, "cached": 0, "compiled": 0, "joined": 0, "retried": 0, "refused": 0}
        self.forget()
        self.ahead(History(args.cache / "history") if args.cache else None,
                   getattr(args, "ahead_jobs", 0) or max(1, args.jobs - 1))
        # Last, while this process has no other thread: the generators fork from a process forked here, with the
        # instruction tables and every module of the generator loaded.
        arch = isa_of(self.chip)
        tables = [lambda: relocate.isa(self.mesa, arch)]
        ftab = sys.modules.get("ftab")
        for fields in ("operand_fields", "uniform_fields"):
            if hasattr(ftab, fields):
                tables.append(lambda fields=fields: getattr(ftab, fields)(self.mesa, arch))
        self.generators = Generators(self, args.jobs, args.timeout, [*tables, lambda: import_lazy(args.tools)])
        if self.cache:
            # The first start after an install reads all of the toolchain, 0.2 s or more: not before the server is
            # ready, but beside what starts next. A request that comes sooner waits for it.
            threading.Thread(target=self.name_cache, args=(read, salt), name="contents", daemon=True).start()

    def name_cache(self, read, salt):
        """Give SALT, the cache's Future, the version that READ returns."""
        started = time.monotonic()
        try:
            name = read()
            (self.cache.root / name).mkdir(mode=0o700, exist_ok=True)
        except BaseException as exc:
            log(f"no cache version: {type(exc).__name__}: {exc}")
            salt.set_exception(exc)
        else:
            log(f"cache version {name} after {time.monotonic() - started:.2f} s")
            salt.set_result(name)

    def forget(self):
        """The refusal memory: the reason each refused pipeline was refused, by its cache key."""
        self.refusals = {}
        self.stats["remembered"] = 0

    def refused(self, key):
        """The reason this server refused the pipeline with cache key ``key`` before, or None."""
        with self.lock:
            return self.refusals.get(key)

    def recall(self, key):
        """Refuse from memory (Remembered) a pipeline this server refused before."""
        reason = self.refused(key)
        if reason is not None:
            with self.lock:
                self.stats["remembered"] += 1
            raise Remembered(reason)

    def remember(self, key, exc):
        """Keep a refusal (not a temporary failure that outlasted the retries)."""
        if isinstance(exc, Exhausted):
            return
        with self.lock:
            self.refusals[key] = f"{type(exc).__name__}: {exc}"
            while len(self.refusals) > REFUSALS_KEPT:
                del self.refusals[next(iter(self.refusals))]

    def ahead(self, history, jobs):
        """Compiling ahead (prefetch): the history and the threads that compile from it."""
        self.history, self.queued, self.running_ahead = history, set(), 0
        self.pool = ThreadPoolExecutor(jobs, thread_name_prefix="ahead") if history else None
        self.ahead_jobs, self.caught_up = jobs, None  # caught_up: the accept record of the last catch_up()
        self.stats.update(prefetches=0, queued=0, ahead=0)
        self.touch = lambda: None

    def prefetch(self, libs, accept=b"", wait=False):
        """Compile ahead the known pipelines that use these libraries. Returns (queued, known)."""
        if self.history is None:
            return 0, 0
        self.history.set_accept(accept)
        futures, known = [], 0
        if self.cache:
            self.cache.dir  # its name may still be on the way: wait here, not under the lock
        for lib in libs:
            for request in self.history.requests(lib, accept):
                known += 1
                future = self.enqueue(request)
                if future:
                    futures.append(future)
        with self.lock:
            self.stats["prefetches"] += 1
            self.stats["queued"] += len(futures)
            behind = self.caught_up != self.history.accept
            self.caught_up = self.history.accept
        if behind:
            threading.Thread(target=self.catch_up, args=(self.history.accept,), name="catch-up", daemon=True).start()
        for future in futures if wait else ():
            future.exception()
        return len(futures), known

    def enqueue(self, request):
        """Compile REQUEST ahead: the future of it, or None where it is compiled, refused or on its way."""
        key = sha256(b"AGX1" + self.chip.encode("ascii") + sha256(request).digest()).digest()
        with self.lock:
            if key in self.pending or key in self.queued or key in self.refusals or self.cache.has(key):
                return None
            self.queued.add(key)
            self.running_ahead += 1
        return self.pool.submit(self.compile_ahead, request, key)

    def catch_up(self, accept):
        """Compile ahead every known pipeline this version's cache lacks (after an update, all of them), for the driver
        whose accept record is ACCEPT, in the order the device first asked for them. Only a few are in the pool's queue
        at a time: a library's own prefetch does not wait behind the rest, and their requests are not all in memory."""
        started, known, ahead, few = time.monotonic(), 0, 0, 2 * self.ahead_jobs
        room = threading.Semaphore(few)
        for request in self.history.everything(accept):
            if self.caught_up != accept:
                return  # another driver asks now: its own catch-up runs
            known += 1
            room.acquire()
            try:
                future = self.enqueue(request)
            except RuntimeError:  # the pool is shut down: the server stops
                return
            if future is None:
                room.release()
                continue
            ahead += 1
            future.add_done_callback(lambda _: room.release())
        for _ in range(few):
            room.acquire()  # until the last ones are done
        if ahead:
            with self.lock:
                self.stats["queued"] += ahead
            log(f"caught up: {ahead} of {known} known pipelines compiled ahead in {time.monotonic() - started:.1f} s")

    def compile_ahead(self, request, key):
        PRIORITY.ahead = True
        try:
            self.answer(request, ahead=True)
        except Exception as exc:  # remembered: the live request, if one comes, is refused from memory
            log(f"ahead {sha256(request).hexdigest()[:16]} refused: {type(exc).__name__}: {exc}")
        finally:
            PRIORITY.ahead = False
            with self.lock:
                self.queued.discard(key)
                self.running_ahead -= 1
            self.touch()

    def run_batch(self, argv):
        """batch.py in this generator process: its exit status."""
        try:
            if self.argv:
                return self.batch.main(argv)
            # A generator whose main() reads sys.argv: the process runs one compile at a time.
            sys.argv = ["batch.py", *argv]
            return self.batch.main()
        except SystemExit as exc:  # argparse: refuse the request, keep serving
            return exc.code if isinstance(exc.code, int) else 1

    def generate(self, capture, digest):
        """worker.compile_pair, in this process: a generator process's (Generators), one at a time."""
        root = capture.parent / "compiled"
        if self.hook:
            return self.worker.compile_pair(self.chip, capture, self.mesa, digest, batch=self.run_batch)
        if self.run_batch([self.chip, str(capture), str(root), "--mesa", str(self.mesa)]):
            report = root / "report.json"
            reason = None
            if report.exists():
                reason = json.loads(report.read_text())["pipelines"][0].get("error")
            raise ValueError(reason or "batch failed")
        return self.recipes.dynamic_pair(self.chip, root, capture, "1", self.mesa)

    def compile(self, capture, digest):
        """generate() in a generator process."""
        return self.generators.compile(capture, digest)

    def want(self, job):
        """A live request waits for JOB: if that is a compile ahead of need, it goes on as a live one."""
        self.generators.gate.want(job)

    def rest(self):
        """Stop Darling and the idle generators until the next request."""
        self.darling.rest()
        self.generators.stop()

    def check_work(self):
        """Find out whether Darling sees the folder on disk, and say so in the log if not, as with a socket in /dev/shm,
        of which Darling has its own. Pipelines then compile in memory alone (attempt)."""
        self.unseen = False
        try:
            self.unseen = not self.darling.sees(self.work)
        except (OSError, Temporary) as exc:
            log(f"cannot tell whether Darling sees {self.work}: {exc}")
        if self.unseen:
            effect = ("every compile stays in memory, and a pipeline that Apple's tools refuse there is compiled again "
                      "whenever it is asked for" if self.memory else "no pipeline can be compiled")
            log(f"Darling does not see {self.work}: {effect}. Put the socket in another folder, or name one with --work")

    def use_memory(self, top):
        """Keep the compiles' files in a folder in TOP (memory_folder), if it has room and Darling sees it: a compile
        makes and removes some twenty small files, which cost more than our own code does when they are on a disk."""
        try:
            self.made = memory_folder(top)
            why = None if roomy(self.made) else "is nearly full"
            why = why or (None if self.darling.sees(self.made) else "is not visible in Darling")
        except (OSError, Temporary) as exc:
            why = f"cannot be used ({exc})"
        if why:
            log(f"{self.made or top} {why}: the compiles' files go to {self.work}")
            self.remove_memory()
            return
        self.darling.move(self.made)
        self.memory = self.made

    def remove_memory(self):
        """Remove the folder in memory, which nothing uses any more."""
        if self.made:
            shutil.rmtree(self.made, ignore_errors=True)
            self.made = None

    def folder(self, size):
        """The folder for the files of one compile, of a request of SIZE bytes: the one in memory until it is gone (the
        user's last session ended) or short of room, then the one on disk for good. An Apple tool that cannot write
        its files fails as it does for a bad pipeline, and the application would be told so."""
        memory = self.memory
        if memory and not roomy(memory, size):
            self.leave_memory()
        return self.memory or self.work

    def leave_memory(self):
        """The compiles' folder in memory is gone or nearly full: the next ones use the one on disk, unless Darling does
        not see that. Every compile would fail there, and in memory only those for which there is no room."""
        with self.moving:
            why = f"{self.memory} is gone, or was full or nearly full"
            if self.memory and self.unseen:
                if not self.stayed:
                    log(f"{why}, but Darling does not see {self.work}: the compiles' files stay in memory")
                self.stayed = True
            elif self.memory:
                log(f"{why}: the compiles' files go to {self.work}")
                self.memory = None
                self.darling.move(self.work)

    def attempt(self, request, digest, again=False):
        """One compile of the request. Only new processes with their files on disk refuse a pipeline, as two other things
        make a tool fail the way a bad pipeline does. The folder in memory may have no room: the files that took it may
        be deleted by the time anyone looks. And a fork has whatever state its parked tool is in, which an output of one
        that Darling.tool has kept may have too. What is then compiled after all was not the pipeline's fault, and the
        server leaves memory.
        Apple's back end and linker crash where they find no room, and a fork may hang: temporary failures, and AGAIN,
        the compile after one, is by new processes on disk too. The server stays in memory then, as a tool can crash for
        other reasons.
        Where Darling does not see the folder on disk, the new processes have their files in memory as well, in a
        folder of this compile's own. What they compile is right. What they refuse may still have had no room: that is
        not the last word on the pipeline (Exhausted), which is compiled again when it is asked for again. A refusal by
        the generator alone is: want of room is an OSError there, never a refusal (batch.MACHINE)."""
        if not again:
            folder, FORKS.ran = self.folder(len(request)), False
            try:
                return self.compile_in(folder, request, digest)
            except ValueError as exc:
                if folder == self.work and not FORKS.ran:
                    raise
                said = " ".join(str(exc).split())
        last, FORKS.refused = self.unseen and self.memory or self.work, False
        try:
            with new_processes():
                data = self.compile_in(last, request, digest)
        except ValueError as exc:
            if last == self.work or not FORKS.refused:
                raise
            why = f"{type(exc).__name__}: {exc}"
            raise Exhausted(f"refused in memory alone, where there may have been no room: {why}") from exc
        if not again:
            log(f"{digest.hex()[:16]} compiled by new processes {'on disk' if last == self.work else 'in memory'}, "
                f"but was refused before: {said}")
            if folder != self.work:
                self.leave_memory()
        return data

    def compile_in(self, folder, request, digest):
        """One compile of the request with its files in FOLDER, in a capture of its own."""
        from linkage import two_runs
        with tempfile.TemporaryDirectory(prefix="oncc-", dir=folder) as tmp:
            try:
                capture = Path(tmp) / "capture"
                capture.mkdir()
                if self.worker.receive(io.BytesIO(request), capture) != digest:
                    raise ValueError("invalid request records")
                data = self.compile(capture, digest)
                split = two_runs(Path(tmp) / "compiled" / "1", self.chip)
            finally:  # before this compile's files are deleted: with them goes what filled the folder
                if folder != self.work and not roomy(folder):
                    self.leave_memory()
        if split:
            with self.lock:
                self.stats["two_runs"] = count = self.stats.get("two_runs", 0) + 1
            log(f"{digest.hex()[:16]} fragment made for two runs, which the driver joins ({count} so far)")
        if not 36 < len(data) <= MAX_REPLY or not data.startswith(b"AGX1" + digest):
            raise ValueError("invalid native compiler response")
        return data

    def build(self, request, digest):
        """attempt(), again after a temporary failure; a refusal only if it persists."""
        for tries, pause in enumerate((*BACKOFF, None), 1):
            try:
                return self.attempt(request, digest, tries > 1)
            except TEMPORARY as exc:
                if pause is None:
                    raise Exhausted(f"temporary failure {tries} times: {type(exc).__name__}: {exc}") from exc
                with self.lock:
                    self.stats["retried"] += 1
                log(f"{digest.hex()[:16]} temporary failure, retry in {pause} s: {type(exc).__name__}: {exc}")
                time.sleep(pause)

    def answer(self, request, ahead=False):
        start = time.monotonic()
        TIMES.reset()
        with self.lock:
            self.stats["requests"] += 1
        # worker.receive digests every record of a valid request: the digest is the whole request's.
        digest = sha256(request).digest()
        key = sha256(b"AGX1" + self.chip.encode("ascii") + digest).digest()
        self.recall(key)
        try:
            data = self.cache.get(key) if self.cache else None
        except ValueError as exc:  # a damaged entry says nothing about the pipeline: compile it again
            log(f"{digest.hex()[:16]} {exc}, compiling again")
            data = None
        state = "cached"
        if data is None:
            with self.lock:
                job = self.pending.get(key)
                owner = job is None
                if owner:
                    self.pending[key] = job = Job()
            if owner:
                PRIORITY.job = job
                try:
                    data = self.build(request, digest)
                    if self.cache:
                        try:
                            self.cache.put(key, data)
                        except OSError as exc:  # a full disk says nothing about the pipeline
                            log(f"{digest.hex()[:16]} not cached: {type(exc).__name__}: {exc}")
                    job.data = data
                except Exception as exc:
                    job.why = str(exc)
                    self.remember(key, exc)
                    raise
                finally:
                    PRIORITY.job = None
                    with self.lock:
                        del self.pending[key]
                    job.done.set()
                state = "ahead" if ahead else "compiled"
            else:
                if not ahead:
                    self.want(job)
                job.done.wait()
                data, state = job.data, "joined"
                if data is None:
                    self.recall(key)  # the compile it joined was refused: its reason
                    # not for good, then, and no more so for this request
                    raise Exhausted(job.why or "the compile of the same request ended without an answer")
        with self.lock:
            self.stats[state] += 1
        if state in ("compiled", "joined") and getattr(self, "history", None) is not None:
            self.history.add(request)
        tools = " ".join(f"{k} {v:.3f}" for k, v in sorted(TIMES.items.items()))
        log(f"{digest.hex()[:16]} {state} {time.monotonic() - start:.3f} s{' (' + tools + ')' if tools else ''}"
            f" reply {len(data)} sha256 {sha256(data).hexdigest()}")
        return data


class Handler(socketserver.StreamRequestHandler):
    def handle(self):
        server = self.server
        with server.compiler.lock:
            server.active += 1
        try:
            self.answer(server)
        finally:
            with server.compiler.lock:
                server.active -= 1

    def answer(self, server):
        server.touch()
        self.connection.settimeout(server.timeout_s)
        request = self.rfile.read(MAX_REQUEST)
        if not request or len(request) >= MAX_REQUEST:
            return
        if request.startswith(PREFETCH):
            try:
                flags, size = struct.unpack_from("<II", request, 4)
                accept, digests = request[12:12 + size], request[12 + size:]
                if size > server.compiler.worker.ACCEPT_LIMIT:
                    raise ValueError(f"the driver's accept record has {size} bytes, and this server takes "
                                     f"{server.compiler.worker.ACCEPT_LIMIT}")
                if len(accept) != size or len(digests) % 32:
                    raise ValueError("invalid prefetch")
                libs = [digests[at:at + 32] for at in range(0, len(digests), 32)]
                queued, known = server.compiler.prefetch(libs, accept, bool(flags & WAIT))
            except Exception as exc:
                log(f"prefetch refused: {type(exc).__name__}: {exc}")
                return
            finally:
                server.touch()
            log(f"prefetch of {len(libs)} libraries: {known} known pipelines, {queued} to compile ahead")
            self.wfile.write(PREFETCH + struct.pack("<II", queued, known))
            return
        try:
            data = server.compiler.answer(request)
        except Exception as exc:  # refuse: the client exits nonzero and mtlvk stops
            with server.compiler.lock:
                server.compiler.stats["refused"] += 1
            # Every refusal has its line, the ones from memory too (counted "remembered"): a window of the log
            # (a row on a shared server) sees each one. The client gets the reason too.
            name = sha256(request).hexdigest()[:16]
            reason = str(exc) if isinstance(exc, Remembered) else f"{type(exc).__name__}: {exc}"
            if isinstance(exc, Remembered):
                log(f"refused {name} from memory: {reason}")
            else:
                log(f"refused {name}: {reason}")
            self.wfile.write(refusal(reason))
            return
        finally:
            server.touch()
        self.wfile.write(data)


class Server(socketserver.ThreadingUnixStreamServer):
    daemon_threads = True
    request_queue_size = 64  # mtlvk compiles pipelines from several threads
    active = 0

    def touch(self):
        self.last = time.monotonic()


def private_socket(path):
    parent = path.parent.stat()
    if parent.st_mode & 0o077 or parent.st_uid != os.getuid():
        raise SystemExit("use a private socket directory")
    if path.exists() or path.is_symlink():
        probe = socket.socket(socket.AF_UNIX)
        try:
            probe.connect(str(path))
        except OSError:
            path.unlink()
        else:
            raise SystemExit(f"a server already answers on {path}")
        finally:
            probe.close()


def memory_top():
    """Where a server makes its folder in memory: this user's runtime directory. None without one that is this user's
    alone. (Not /dev/shm: Darling has its own.)"""
    top = Path(os.environ.get("XDG_RUNTIME_DIR") or f"/run/user/{os.getuid()}")
    try:
        st = top.stat()
    except OSError:
        return None
    if not top.is_absolute() or not stat.S_ISDIR(st.st_mode) or st.st_uid != os.getuid() or st.st_mode & 0o077:
        return None
    return top


def hold(folder):
    """An open file with the lock that says FOLDER is in use, or None if another has it or it is no folder. The lock
    goes with the process that holds it, however that ends."""
    try:
        fd = os.open(folder, os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW)
    except OSError:
        return None
    try:
        fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except OSError:
        os.close(fd)
        return None
    return fd


def memory_folder(top):
    """A new folder in TOP (memory_top) for the files of this server's compiles, held until this process ends. The
    folders that nobody holds go first: a killed server cannot remove its own, and they are memory. One without HELD is
    not even tried before it is a DAY old: its server may be about to lock it, or be one that never does."""
    for left in top.glob(MEMORY + "*"):
        try:
            if not (left / HELD).exists() and time.time() - left.lstat().st_mtime < DAY:
                continue
        except OSError:  # another server has just removed it
            continue
        fd = hold(left)
        if fd is not None:
            log(f"{left}: left by a server that was killed, removed")
            shutil.rmtree(left, ignore_errors=True)
            os.close(fd)
    new = Path(tempfile.mkdtemp(prefix=MEMORY, dir=top))
    if hold(new) is None:
        new.rmdir()
        raise OSError(f"cannot lock a folder in {top}")
    (new / HELD).touch()
    return new


def roomy(folder, size=0):
    """Whether FOLDER is there with room for a compile of a request of SIZE bytes beside the others."""
    try:
        fs = os.statvfs(folder)
    except OSError:
        return False
    return fs.f_bavail * fs.f_frsize >= ROOM + 8 * size


def decoder_library(mesa):
    """Refuse to start without the generator's instruction decoder: libagx3walk.so (agx3walk.py), built from the
    generator's agx3walk.c and MESA's agx3_compose, on the library path."""
    import agx3walk
    try:
        agx3walk.library(mesa)
    except agx3walk.Unavailable as exc:
        raise SystemExit(f"oncc: {exc}") from None


def serve_chip(given, chips):
    """The chip to compile for: GIVEN (--chip), or this machine's when it is one of CHIPS. That is the target
    gpuchip.name() gives; the driver refuses every other."""
    import gpuchip
    try:
        machine = gpuchip.machine()
    except gpuchip.Unreadable as exc:
        if given:
            return given
        raise SystemExit(f"oncc: {exc}") from None
    if given:
        if machine and machine != given:
            log(f"warning: compiling for {given} as asked, but this machine's GPU is {machine}")
        return given
    if not machine:
        raise SystemExit("oncc: no Apple GPU on this machine: if it is a Mac that has just started, try again in a "
                         f"moment, or name the chip to compile for, --chip {'|'.join(chips)}")
    if machine not in chips:
        raise SystemExit(f"oncc: the native compiler does not support this Mac's GPU, {machine.upper()}: "
                         "use the default build")
    return machine


def serve(args):
    os.umask(0o077)
    # The server logs to stderr. The generator prints its batch summaries, which worker.py discards, to stdout.
    sys.stdout = open(os.devnull, "w")
    private_socket(args.socket)
    args.work.mkdir(mode=0o700, parents=True, exist_ok=True)
    started = time.monotonic()
    compiler = Compiler(args)
    compiler.darling.warm()
    if args.memory:
        compiler.use_memory(args.memory)
    compiler.check_work()
    compiler.darling.prepark(common_tools(args.chip, args.jobs))
    with Server(str(args.socket), Handler) as server:
        server.compiler, server.timeout_s = compiler, args.timeout + 30
        server.touch()
        compiler.touch = server.touch
        if args.pidfile:
            args.pidfile.write_text(f"{os.getpid()}\n")
        # where the cache and the toolchain are, for tools/native (isim, native-env.sh)
        names = {args.socket.with_name(args.socket.name + ".cache"): compiler.cache and compiler.cache.root,
                 args.socket.with_name(args.socket.name + ".toolchain"): args.toolchain}
        for name, folder in names.items():
            name.unlink(missing_ok=True)
            if folder:
                name.symlink_to(folder.resolve())
        live = payload_live()
        log(f"ready on {args.socket} for {args.chip} after {time.monotonic() - started:.2f} s "
            f"({f'payload {live}, ' if live else ''}{args.jobs} shells, tools {'parked' if compiler.darling.zygote else 'new processes'}, "
            f"cache {compiler.cache.root if compiler.cache else 'off'})")

        def finish(*_):
            raise SystemExit(0)

        # The main thread sleeps in select() with no timeout (no idle wakeups): a signal ends it.
        signal.signal(signal.SIGTERM, finish)
        signal.signal(signal.SIGINT, finish)
        if args.idle or args.rest:
            def idle():
                rested = None  # server.last when the container was last stopped
                while True:
                    quiet = time.monotonic() - server.last
                    waits = []
                    if args.idle:
                        waits.append(args.idle - quiet)
                    if args.rest and rested != server.last:
                        waits.append(args.rest - quiet)
                    time.sleep(max(1.0, min(waits) if waits else args.rest))
                    if server.active or compiler.running_ahead:
                        continue
                    quiet = time.monotonic() - server.last
                    if args.idle and quiet >= args.idle:
                        log(f"idle for {args.idle} s, exiting")
                        os.kill(os.getpid(), signal.SIGTERM)
                        return
                    if args.rest and rested != server.last and quiet >= args.rest:
                        rested = server.last
                        compiler.rest()
                        log(f"idle for {args.rest} s, Darling stopped until the next request")
            threading.Thread(target=idle, daemon=True).start()
        try:
            server.serve_forever(poll_interval=None)
        finally:
            for name in (args.socket, *names):
                name.unlink(missing_ok=True)
            if compiler.pool:
                compiler.pool.shutdown(wait=False, cancel_futures=True)
            compiler.darling.close()
            compiler.remove_memory()
            log("stats " + json.dumps({**compiler.stats, "generators retired": compiler.generators.retired,
                                       **compiler.darling.backend.summary()}))


def capture_records(txt):
    """The four records and the dynamic library bundle of an MTLVK_CAPTURE_PIPELINES capture (as aot.py)."""
    parts = []
    for suffix in (".txt", ".state", "-vert.metallib", "-frag.metallib"):
        part = txt.with_name(txt.stem + suffix)
        parts.append(part.read_bytes() if part.exists() else b"")
    bundle = txt.with_name(txt.stem + "-dylib.metallibs")
    return parts, [bundle.read_bytes()] if bundle.exists() and bundle.stat().st_size else []


def import_history(args):
    """Add captured pipelines and digest-named requests under the roots to the history."""
    history = History(args.cache / "history")
    history.set_accept(args.accept.encode())
    added = seen = 0
    for root in args.roots:
        for path in sorted(root.rglob("*")):
            if not path.is_file():
                continue
            if re.fullmatch("[0-9a-f]{64}", path.stem) and path.suffix in ("", ".req"):
                data = path.read_bytes()
                if sha256(data).hexdigest() != path.stem:
                    continue
                seen += 1
                added += history.add(data)
            # failed/ holds refused requests, directly or per mtlvk boot (failed/boot0/), as aot.py skips them
            elif (path.suffix == ".txt" and re.fullmatch("[0-9a-fA-F]+", path.stem)
                    and "failed" not in path.relative_to(root).parts[:-1]
                    and path.with_suffix(".state").exists() and path.with_name(path.stem + "-vert.metallib").exists()):
                body, extra = capture_records(path)
                seen += 1
                added += history.keep(body, extra)
    print(f"oncc: import: {seen} pipelines, {added} new in {history.root}")
    return 0


def compare(args):
    """The server's cached replies against an AOT directory (aot.py's OUT/<hex SHA-256 of the request>) built by
    another worker: every request both answered must have the same reply bytes. Exit status 1 if one differs."""
    caches = [Cache(args.cache, d.name) for d in sorted(args.cache.iterdir()) if d.is_dir() and d.name != "history"]
    chip, same, differ, aot_only, matched = args.chip.encode("ascii"), 0, [], 0, set()
    for path in sorted(args.aot.iterdir()):
        if not re.fullmatch("[0-9a-f]{64}", path.name):
            continue
        key = sha256(b"AGX1" + chip + bytes.fromhex(path.name)).digest()
        replies = []
        for c in caches:
            if c.has(key):
                try:
                    replies.append((c, c.get(key)))
                except ValueError:  # a damaged entry: reported as differing
                    replies.append((c, None))
        if not replies:
            aot_only += 1
            continue
        expected = path.read_bytes()
        for cache, data in replies:
            matched.add((cache.dir, key.hex()))
            if data == expected:
                same += 1
            else:
                differ.append(f"{path.name} ({cache.dir.name})")
    cache_only = sum(1 for c in caches for e in c.dir.iterdir()
                     if re.fullmatch("[0-9a-f]{64}", e.name) and (c.dir, e.name) not in matched)
    for name in differ:
        print(f"oncc: compare: DIFFERS {name}")
    print(f"oncc: compare: {same} identical, {len(differ)} differ, {aot_only} only in the AOT, "
          f"{cache_only} only in the cache (not comparable)")
    return 1 if differ else 0


def own_prefix(environ, keep_jobs=False):
    """The prefix whose idle launchd jobs the worker disables (Darling's dprefix): DPREFIX, an absolute path, which
    a runner makes for each server. Without it Darling's launcher picks a default (darling-holder.sh:
    the simulator's WORK prefix), which is never changed. None with --keep-jobs."""
    dprefix = environ.get("DPREFIX", "")
    return Path(dprefix) if os.path.isabs(dprefix) and not keep_jobs else None


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("import")
    p.add_argument("--cache", type=Path, required=True, help="the server's --cache")
    p.add_argument("--accept", default="", help="the driver's isim_recipe_accept, until a live request names it")
    p.add_argument("roots", type=Path, nargs="+")
    p = sub.add_parser("compare")
    p.add_argument("--cache", type=Path, required=True, help="the server's --cache")
    p.add_argument("--chip", required=True)
    p.add_argument("aot", type=Path, help="aot.py's output directory, from the worker to compare with")
    p = sub.add_parser("serve")
    p.add_argument("socket", type=Path)
    p.add_argument("--chip", help="the GPU to compile for (default: this machine's, from its kernel driver)")
    p.add_argument("--toolchain", type=Path, required=True, help="metal-<build> install of this host's slice")
    p.add_argument("--mesa", type=Path, required=True, help="tree with src/aurora/compiler/agx3_compose")
    p.add_argument("--darling", required=True, help="Darling launcher command (tools/native/darling-holder.sh)")
    p.add_argument("--cache", type=Path, help="private reply cache; user: the user's own for the runtime, which all of "
                                              "their devices share (<cache home>/isim/native/<runtime build>)")
    p.add_argument("--work", type=Path,
                   help="private scratch (default: in memory, in XDG_RUNTIME_DIR, or else next to the socket)")
    p.add_argument("--tools", type=Path, default=Path(__file__).resolve().parent, help="the recipe generator")
    p.add_argument("--jobs", type=int, default=len(os.sched_getaffinity(0)),
                   help="parallel compiles (default: every CPU this process may use)")
    p.add_argument("--timeout", type=int, default=90, help="seconds per Apple tool run")
    p.add_argument("--idle", type=int, default=0, help="exit after this many idle seconds (0: never)")
    p.add_argument("--rest", type=int, default=0,
                   help="stop the shells and the worker's own Darling container after this many idle seconds; "
                        "the next request starts them (0: never)")
    p.add_argument("--no-park", dest="park", action="store_false",
                   help="start each Apple tool run as a new process, even with liboncczygote.dylib")
    p.add_argument("--keep-jobs", action="store_true",
                   help="leave every launchd job of the Darling container enabled (default: the jobs a compile never "
                        "uses are disabled in the worker's own prefix, DPREFIX)")
    p.add_argument("--pidfile", type=Path)
    p.add_argument("--ahead-jobs", type=int, default=0,
                   help="compiles ahead of need at a time (default: --jobs - 1, at least 1)")
    args = parser.parse_args()
    if args.cmd == "import":
        return import_history(args)
    if args.cmd == "compare":
        return compare(args)
    args.tools = args.tools.resolve(strict=True)
    sys.path.insert(0, str(args.tools))
    from extract import CHIPS  # the generator's chip list
    if args.chip is not None and args.chip not in CHIPS:
        parser.error(f"unknown chip {args.chip}")
    args.chip = serve_chip(args.chip, CHIPS)
    if args.cache == Path("user"):
        try:
            args.cache = user_cache()
        except (OSError, ValueError, KeyError) as exc:
            parser.error(f"--cache user: no simulator runtime in ISIM_RUNTIME_ROOT ({exc})")
    args.darling = shlex.split(args.darling)
    args.dprefix = own_prefix(os.environ, args.keep_jobs)
    if not args.dprefix and not args.keep_jobs:
        log("launchd: no prefix of the worker's own (DPREFIX), every job stays enabled")
    args.socket = args.socket.absolute()
    args.memory = None if args.work else memory_top()
    args.work = (args.work or args.socket.parent / "oncc-work").absolute()
    args.mesa, args.toolchain = args.mesa.resolve(strict=True), args.toolchain.resolve(strict=True)
    decoder_library(args.mesa)
    serve(args)
    return 0


if __name__ == "__main__":
    sys.dont_write_bytecode = True
    raise SystemExit(main())
