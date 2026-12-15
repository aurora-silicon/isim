#!/usr/bin/env python3
"""openurl.py: one request to a device's openurl job (host/openurl, com.x86sim.openurl), for tools/native/isim.

  openurl.py DATA ping [TIMEOUT]          does the job answer? (any request answers; an unknown one at once)
  openurl.py DATA install REL             install the .app at DATA/REL (installcoordinationd -> installd)
  openurl.py DATA uninstall BUNDLEID
  openurl.py DATA launch BUNDLEID         launch it, terminating a running copy (FrontBoard)
  openurl.py DATA pbpaste                 the device's general pasteboard string (UIPasteboard) on stdout
  openurl.py DATA pbcopy                  stdin into the device's pasteboard
  openurl.py DATA req JSON [TIMEOUT]      any devctl request (host/openurl/devctl.m), its answer as JSON

DATA is the device's data dir (<device>/data). The protocol is x86sim's (core openurl.rs; docs/protocols/BRIDGE.md),
the same tools/native/devloop.sh speaks: a request is one line staged in a file of its own and renamed to
DATA/tmp/x86sim-openurl under <queue>.lock once the queue is empty; the job answers in DATA/var/log/x86sim-openurl.log
("result <id> {json}" for "req <id> {json}", "install <rel> (<bundle id>): ok" for "install <rel>").
"""
import fcntl, json, os, secrets, sys, time

if len(sys.argv) < 3:
    sys.exit(__doc__.strip())
data, cmd, args = sys.argv[1], sys.argv[2], sys.argv[3:]
q = os.path.join(data, "tmp/x86sim-openurl")
logp = os.path.join(data, "var/log/x86sim-openurl.log")


def put(line):
    staging = "%s.new.isim.%d.%s" % (q, os.getpid(), secrets.token_hex(4))
    with open(staging, "w") as f:
        f.write(line + "\n")
    with open(q + ".lock", "a") as lk:
        fcntl.flock(lk, fcntl.LOCK_EX)
        for _ in range(100):                     # up to 10 s for an earlier request to be taken
            if not os.path.exists(q):
                break
            time.sleep(0.1)
        os.rename(staging, q)


def unqueue(line):                               # nobody took it: don't leave it for the next boot
    try:
        if open(q).read() == line + "\n":
            os.unlink(q)
    except FileNotFoundError:
        pass


def end_of_log():
    try:
        return os.path.getsize(logp)
    except FileNotFoundError:
        return 0


def wait(pos, match, timeout):
    end, buf = time.time() + timeout, b""
    while time.time() < end:
        try:
            with open(logp, "rb") as f:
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
                r = match(l.decode("utf-8", "replace").rstrip("\r"))
                if r is not None:
                    return r
        time.sleep(0.02)
    return None


def line_request(line, match, timeout, what):
    pos = end_of_log()
    put(line)
    r = wait(pos, match, timeout)
    if r is None:
        unqueue(line)
        sys.exit("%s: no answer in %g s (see %s)" % (what, timeout, logp))
    return r


def request(obj, timeout=30):
    rid = secrets.token_hex(6)
    key = "result %s " % rid
    return line_request("req %s %s" % (rid, json.dumps(obj)),
                        lambda l: json.loads(l[len(key):]) if l.startswith(key) else None, timeout, obj.get("cmd"))


def ok(r):
    if not r.get("ok"):
        sys.exit("%s" % (r.get("error") or json.dumps(r)))
    return r


if not os.path.isdir(os.path.join(data, "tmp")):
    sys.exit("%s: no device data dir" % data)
if cmd == "ping":
    request({"cmd": "isim-ping"}, float(args[0]) if args else 5)
    print("openurl answers")
elif cmd == "install":
    rel = args[0]
    l = line_request("install " + rel, lambda l: l if l.startswith("install ") and rel in l else None, 150, "install")
    print(l)
    if not l.endswith(": ok"):
        sys.exit(1)
elif cmd == "uninstall":
    bid = args[0]
    print(line_request("uninstall " + bid, lambda l: l if l.startswith("uninstall %s:" % bid) else None, 60,
                       "uninstall"))
elif cmd == "launch":
    print(json.dumps(ok(request({"cmd": "launch", "bundle": args[0], "terminate": True}, 130))))
elif cmd == "pbpaste":
    s = ok(request({"cmd": "pasteboard", "action": "get"})).get("string")
    sys.stdout.write(s or "")
elif cmd == "pbcopy":
    r = ok(request({"cmd": "pasteboard", "action": "set", "string": sys.stdin.read()}))
    print("pasteboard set (changeCount %s)" % r.get("changeCount"))
elif cmd == "req":
    print(json.dumps(request(json.loads(args[0]), float(args[1]) if len(args) > 1 else 30)))
else:
    sys.exit(__doc__.strip())
