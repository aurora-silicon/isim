#!/usr/bin/env python3
"""openurl.py: one request to a device's openurl job (host/openurl, com.x86sim.openurl), for tools/native/isim.

  openurl.py DATA ping [TIMEOUT]          does the job answer? (any request answers; an unknown one at once)
  openurl.py DATA install REL             install the .app at DATA/REL (installcoordinationd -> installd)
  openurl.py DATA uninstall BUNDLEID
  openurl.py DATA launch BUNDLEID [--keep] [--suspended]   launch it (FrontBoard), terminating a running copy
                                          (--keep: bring a running copy to the front; --suspended: in the background)
  openurl.py DATA pbpaste                 the device's general pasteboard string (UIPasteboard) on stdout
  openurl.py DATA pbcopy                  stdin into the device's pasteboard
  openurl.py DATA req JSON [TIMEOUT]      any devctl request (host/openurl/devctl.m), its answer as JSON
  openurl.py DATA line LINE               a URL to open or "app BUNDLEID" as a bare line: no answer is waited for

DATA is the device's data dir (<device>/data). The protocol is x86sim's (core openurl.rs; docs/protocols/BRIDGE.md);
phonequeue.py speaks it, for tools/native/devloop.sh too. The job answers "result <id> {json}" for "req <id> {json}",
"install <rel> (<bundle id>): ok" for "install <rel>".
"""
import json, os, secrets, signal, sys

import phonequeue

if len(sys.argv) < 3:
    sys.exit(__doc__.strip())
data, cmd, args = sys.argv[1], sys.argv[2], sys.argv[3:]
queue = phonequeue.Queue(data)
signal.signal(signal.SIGTERM, lambda *_: sys.exit(143))     # `timeout`: the request is withdrawn on the way out


def line_request(*a):
    r = queue.ask(*a)
    if r is None:
        sys.exit(1)                              # ask has said why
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
    l = line_request("install " + rel, lambda l: l if l.startswith("install ") and rel in l else None,
                     phonequeue.INSTALL, "install", True)
    print(l)
    if not l.endswith(": ok"):
        sys.exit(1)
elif cmd == "uninstall":
    bid = args[0]
    print(line_request("uninstall " + bid, lambda l: l if l.startswith("uninstall %s:" % bid) else None,
                       phonequeue.UNINSTALL, "uninstall", True))
elif cmd == "launch":
    # --keep: activate a running copy instead of terminating it first; --suspended: launch in the background
    # (FrontBoard's ActivateSuspended), so a later launch only brings it to the front
    print(json.dumps(ok(request({"cmd": "launch", "bundle": args[0], "terminate": "--keep" not in args[1:],
                                 "suspended": "--suspended" in args[1:]}, 130))))
elif cmd == "pbpaste":
    s = ok(request({"cmd": "pasteboard", "action": "get"})).get("string")
    sys.stdout.write(s or "")
elif cmd == "pbcopy":
    r = ok(request({"cmd": "pasteboard", "action": "set", "string": sys.stdin.read()}))
    print("pasteboard set (changeCount %s)" % r.get("changeCount"))
elif cmd == "req":
    print(json.dumps(request(json.loads(args[0]), float(args[1]) if len(args) > 1 else 30)))
elif cmd == "line":
    queue.put(args[0], phonequeue.INSTALL, "line", owned=False)
else:
    sys.exit(__doc__.strip())
