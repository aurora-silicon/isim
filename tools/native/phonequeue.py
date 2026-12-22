"""phonequeue.py: the client side of a device's request queue (host/openurl, com.x86sim.openurl), for openurl.py,
devloop.sh and lean/spawnprof.py. As core openurl.rs, whose clients share the queue with these.

A request is one line, staged in a file of its own and renamed to DATA/tmp/x86sim-openurl under <queue>.lock once the
queue is empty, however long that takes: the phone reads the file and then removes whatever has its name, so a request
put over another loses that one. The answer comes in DATA/var/log/x86sim-openurl.log.
"""
import fcntl, glob, os, secrets, sys, time

# How long an install and an uninstall may take in the phone (host/openurl/bridge.m: INSTALL_S, UNINSTALL_S), and 30 s
# more, so that the answer is the phone's; as core apps.rs.
INSTALL, UNINSTALL, TICK = 300 + 30, 120 + 30, 15
# Ends a request whose client waits for the answer and holds the file's flock meanwhile (the phone skips blank lines)
OWNED = " \n"


def try_flock(f, how):
    try:
        fcntl.flock(f, how | fcntl.LOCK_NB)
        return True
    except BlockingIOError:
        return False


def abandoned(path):
    """The request file at path, open, when its client is gone (killed, say): the kernel then let go of its lock. Opened
    for reading: each close of a file that was open for writing here wakes the phone's job (its inotify watch)."""
    try:
        f = open(path, "rb")
    except FileNotFoundError:
        return None
    if f.read().endswith(b"\n" + OWNED.encode()) and try_flock(f, fcntl.LOCK_SH):
        return f
    f.close()
    return None


class Request:
    """A request in the queue: its file, still open, and where the log ended as it went in"""
    def __init__(self, f, pos):
        self.f, self.pos = f, pos

    def taken(self):                             # the phone removes the file as it takes it
        return os.fstat(self.f.fileno()).st_nlink == 0

    def progress(self):
        return "taken by the phone, not finished" if self.taken() else "not taken by the phone yet"

    def withdraw(self):                          # emptied, not removed: by now the next client's may have the name
        os.ftruncate(self.f.fileno(), 0)
        return self.taken()                      # the phone took it after all, just before


class Queue:
    def __init__(self, data):
        self.q = os.path.join(data, "tmp/x86sim-openurl")
        self.logp = os.path.join(data, "var/log/x86sim-openurl.log")

    def end_of_log(self):
        try:
            return os.path.getsize(self.logp)
        except FileNotFoundError:
            return 0

    def clear_abandoned(self):
        """Empties the request in the queue when its client is gone: that very file, whatever has its name by now."""
        f = abandoned(self.q)
        if f:
            with f:
                os.truncate("/proc/self/fd/%d" % f.fileno(), 0)

    def sweep_staged(self):
        """Removes the files that killed clients staged and never put in the queue (the caller holds <queue>.lock)."""
        for p in glob.glob(glob.escape(self.q) + ".new.*"):
            f = abandoned(p)
            if f:
                f.close()
                os.unlink(p)

    def put(self, line, turn, what, owned=True):
        """Queues line once every earlier request was taken; exits when the queue has not moved for turn s."""
        staging = "%s.new.%d.%s" % (self.q, os.getpid(), secrets.token_hex(6))
        f = open(staging, "w")
        if owned:
            fcntl.flock(f, fcntl.LOCK_EX)
        f.write(line + "\n" + (OWNED if owned else ""))
        f.flush()
        start = moved = time.monotonic()
        tick, front, ours = start + TICK, None, False
        try:
            with open(self.q + ".lock", "a") as lk:
                while True:
                    if not ours and try_flock(lk, fcntl.LOCK_EX):
                        ours = True
                        self.sweep_staged()
                    try:
                        st = os.stat(self.q)
                        now = (st.st_ino, st.st_mtime_ns)
                    except FileNotFoundError:
                        now = None
                    if ours and now is None:
                        r = Request(f, self.end_of_log())
                        os.rename(staging, self.q)
                        return r
                    if ours:
                        self.clear_abandoned()
                    if now != front:
                        front, moved = now, time.monotonic()
                    if time.monotonic() - moved >= turn:
                        sys.exit("%s: the phone has not taken an earlier request for %g s: this one was not sent (see %s; if this goes "
                                 "on with the phone up, delete %s)" % (what, turn, self.logp, self.q))
                    if time.monotonic() >= tick:
                        print("%s: waiting for an earlier request that the phone has not taken yet, %d s so far"
                              % (what, time.monotonic() - start), file=sys.stderr, flush=True)
                        tick += TICK
                    time.sleep(0.01)
        except BaseException:
            f.close()
            raise
        finally:
            try:
                os.unlink(staging)               # not there any more when it went in
            except FileNotFoundError:
                pass

    def ask(self, line, match, timeout, what, each_step=False):
        """Queues line and waits for the log line that match() makes an answer of; None (and the request withdrawn, if
        the phone has not taken it) when none came in time. each_step: the timeout is for the phone to take it, and
        again for the answer, as the phone does one request at a time. Every 15 s it says how far it got."""
        r = self.put(line, timeout if each_step else max(timeout, 10), what)
        a = None
        try:
            a = self.wait(r, match, timeout, what, each_step)
        finally:
            if a is None:                        # also on Ctrl-C, or SIGTERM made an exception
                r.withdraw()
            r.f.close()
        return a

    def wait(self, r, match, timeout, what, each_step):
        start, pos, buf = time.monotonic(), r.pos, b""
        end, tick, late = start + timeout, start + TICK, not each_step
        while True:
            now = time.monotonic()
            if not late and (r.taken() or (now >= end and r.withdraw())):
                end, late = now + timeout, True
            if now >= end:
                break
            if now >= tick:
                print("%s: %s, %d s so far" % (what, r.progress(), now - start), file=sys.stderr, flush=True)
                tick += TICK
            try:
                with open(self.logp, "rb") as f:
                    f.seek(0, 2)
                    if f.tell() < pos:
                        pos = 0
                    f.seek(pos)
                    b = f.read()
            except FileNotFoundError:
                b = b""
            if b:
                pos += len(b)
                buf += b
                *lines, buf = buf.split(b"\n")
                for l in lines:
                    a = match(l.decode("utf-8", "replace").rstrip("\r"))
                    if a is not None:
                        return a
            time.sleep(0.02)
        r.withdraw()
        print("%s: no answer in %g s (%s; see %s)" % (what, timeout, r.progress(), self.logp), file=sys.stderr)
        return None
