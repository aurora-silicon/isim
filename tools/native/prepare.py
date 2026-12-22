#!/usr/bin/env python3
"""prepare.py DEVICE CACHE [--wanted FILE [--since NS]] [--steps NAME,...] [--quiet]: a new phone's shaders, compiled before someone waits for them.

The phone makes its shaders itself, from the simulator runtime, when a screen first needs them, and that screen stands
still while they compile. This walks the phone through its system apps and screens once, with no window open, so they
compile now. Nothing of Apple's is shipped for it: the phone asks, the compiler server (tests/metal/native/oncc.py)
answers and keeps the answers in CACHE, its --cache, for every later phone of this user. It walks each step once per
CACHE: CACHE/prepared lists the ones done, so a walk that was cut short goes on where it stopped.

It ends early, at Home, on SIGINT or SIGTERM or once FILE is written after NS (default: after the start; tools/native/isim
writes it when the phone is asked for): at most one gesture or one app's launch later. A step waits until the phone
shows no new frame and asks for no new pipeline, not for a fixed time.
Exit status: 0 all steps are done, 3 it was cut short, 1 the phone does not answer.
"""
import argparse, contextlib, json, os, signal, socket, struct, sys, time
from pathlib import Path

import phonequeue

# (name, what is said, app to open, gestures). A gesture is (x0, y0, x1, y1, ms), in parts of the screen.
UP, DOWN = (.5, .75, .5, .3, 220), (.5, .3, .5, .75, 220)
LEFT, RIGHT = (.85, .5, .15, .5, 200), (.15, .5, .85, .5, 200)
HOME = (.5, .995, .5, .55, 160)
STEPS = [
    ("home", "Home", None, [LEFT, LEFT, RIGHT, RIGHT]),
    ("search", "Search", None, [(.5, .4, .5, .75, 220)]),
    ("control", "Control Centre", None, [(.93, .005, .93, .5, 220), (.5, .95, .5, .3, 200)]),
    ("notifications", "Notifications", None, [(.3, .005, .3, .7, 220)]),
    ("switcher", "App switcher", None, [(.5, .995, .5, .6, 700)]),
    ("settings", "Settings", "com.apple.Preferences", [UP, UP, DOWN]),
    ("safari", "Safari", "com.apple.mobilesafari", [UP, DOWN]),
    ("maps", "Maps", "com.apple.Maps", [LEFT, UP, DOWN]),
    ("photos", "Photos", "com.apple.mobileslideshow", [UP, DOWN]),
    ("messages", "Messages", "com.apple.MobileSMS", [UP, DOWN]),
    ("calendar", "Calendar", "com.apple.mobilecal", [UP, DOWN]),
    ("contacts", "Contacts", "com.apple.MobileAddressBook", [UP, DOWN]),
    ("reminders", "Reminders", "com.apple.reminders", [UP, DOWN]),
    ("files", "Files", "com.apple.DocumentsApp", [UP, DOWN]),
    ("health", "Health", "com.apple.Health", [UP, DOWN]),
]
# A gesture is over once no new frame and no new pipeline came for QUIET s: after LEAST s at least (OPEN s when an app was
# opened, which shows nothing new while it starts) and MOST s at most (some screens never stand still).
LEAST, OPEN, QUIET, MOST = .6, 1.5, .6, 10
LAUNCH = 90


class Cut(Exception):
    """The phone is asked for."""


class Walk:
    def __init__(self, data, cache, wanted=None, since=0):
        self.queue, self.pipelines, self.ring = phonequeue.Queue(str(data)), cache / "history/p", data.parent / "simfb.ring"
        self.wanted, self.since, self.cut = wanted, since, False
        self.hid = socket.socket(socket.AF_UNIX)
        self.hid.connect(str(data / "simhid.sock"))

    def look(self):
        try:
            asked = self.wanted and os.stat(self.wanted).st_mtime_ns > self.since
        except OSError:
            asked = False
        if self.cut or asked:
            raise Cut

    def wait(self, seconds):
        end = time.monotonic() + seconds
        while (left := end - time.monotonic()) > 0:
            self.look()
            time.sleep(min(left, .05))

    def swipe(self, x0, y0, x1, y1, ms):
        """One finger, a move every 1/60 s. It is never left on the screen."""
        n = max(2, ms * 60 // 1000)
        for k in range(n + 1):
            at = f"{x0 + (x1 - x0) * k / n:.4f} {y0 + (y1 - y0) * k / n:.4f}"
            self.hid.sendall(f"touch {'move' if k else 'down'} {at}\n".encode())
            time.sleep(1 / 60)
        self.hid.sendall(f"touch up {at}\n".encode())

    def compiled(self):
        """How many pipelines the compiler server knows."""
        return len(os.listdir(self.pipelines))

    def shown(self):
        """How many frames the phone has drawn: `submits` of host/simfb's ring, which counts without a viewer too
        (docs/protocols/SIMFB.md). 0 without a ring."""
        try:
            with open(self.ring, "rb") as ring:
                return struct.unpack_from("<Q", ring.read(200), 192)[0]
        except (OSError, struct.error):
            return 0

    def settle(self, least=None):
        least = LEAST if least is None else least
        begun = last = time.monotonic()
        known = self.compiled(), self.shown()
        while (now := time.monotonic()) - begun < MOST and (now - begun < least or now - last < QUIET):
            self.wait(.1)
            if (count := (self.compiled(), self.shown())) != known:
                known, last = count, time.monotonic()

    def launch(self, bundle):
        ident = os.urandom(6).hex()
        key = f"result {ident} "
        ask = json.dumps({"cmd": "launch", "bundle": bundle, "terminate": False, "suspended": False})
        said = self.queue.ask(f"req {ident} {ask}", lambda l: l if l.startswith(key) else None, LAUNCH, "launch")
        return bool(said) and json.loads(said[len(key):]).get("ok")

    def home(self):
        self.swipe(*HOME)

    def step(self, app, gestures):
        if app and not self.launch(app):
            return False
        self.settle(OPEN if app else 0)
        for gesture in gestures:
            self.look()
            self.swipe(*gesture)
            self.settle()
        self.home()
        self.settle()
        return True


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("device", type=Path)
    parser.add_argument("cache", type=Path)
    parser.add_argument("--wanted", type=Path)
    parser.add_argument("--since", type=int, default=time.time_ns(), help="nanoseconds since 1970")
    parser.add_argument("--steps", help="only these, done before or not: " + ",".join(s[0] for s in STEPS))
    parser.add_argument("--quiet", action="store_true", help="say nothing until the end")
    args = parser.parse_args()
    done_file = args.cache / "prepared"
    done = done_file.read_text().split() if done_file.exists() else []
    only = args.steps.split(",") if args.steps else None
    if only and (unknown := set(only) - {s[0] for s in STEPS}):
        parser.error(f"no such step: {', '.join(sorted(unknown))}")
    todo = [s for s in STEPS if (s[0] in only if only else s[0] not in done)]
    if not todo:
        return 0
    try:
        walk = Walk(args.device / "data", args.cache, args.wanted, args.since)
        begun, first = time.monotonic(), walk.compiled()
    except OSError as exc:
        print(f"prepare: {exc}", file=sys.stderr)
        return 1
    for sig in signal.SIGINT, signal.SIGTERM:
        signal.signal(sig, lambda *_: setattr(walk, "cut", True))
    if sys.stdout.isatty():
        print("Preparing the phone: its system apps compile their shaders now, once, and not while you use them. "
              "Ctrl-C skips this.", flush=True)
    status, known = 0, first
    try:
        walk.look()
        walk.home()  # an app may be in front: the first steps are Home's
        walk.settle()
        for at, (name, title, app, gestures) in enumerate(todo, 1):
            if not args.quiet:
                print(f"Preparing {title} ({at} of {len(todo)})", flush=True)
            started = time.monotonic()
            went = walk.step(app, gestures)
            now = walk.compiled()
            if not args.quiet:
                print(f"  {now - known} shaders in {time.monotonic() - started:.1f} s"
                      f"{'' if went else ', it did not open'}", flush=True)
            known = now
            if went and name not in done:
                done.append(name)
                done_file.write_text("\n".join(done) + "\n")
    except Cut:
        with contextlib.suppress(OSError):
            walk.home()
        status = 3
    except OSError as exc:  # its input socket or its folder is gone
        print(f"prepare: the phone went away ({exc})", file=sys.stderr)
        status = 1
    finally:
        walk.hid.close()
    print(f"prepare: {known - first} shaders in {time.monotonic() - begun:.1f} s"
          f"{', cut short: the rest comes later' if status == 3 else ''}", flush=True)
    return status


if __name__ == "__main__":
    sys.exit(main())
