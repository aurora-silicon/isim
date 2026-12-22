#!/usr/bin/env python3
"""revisit.py DEVICE CACHE [LOG] [--hz 60] [--steps NAME,...]: opens a phone's system apps and screens twice, by
tools/native/prepare.py's steps, and fails if the second visit to any of them compiles anything.

DEVICE is a running phone with the native compiler, CACHE its server's --cache (oncc.py), best an empty one: the first
visit then compiles all. With LOG, the server's output, it also counts the refreshes a compile cost on the first visit:
refreshes of a --hz display that passed with no new frame while a pipeline was being compiled. It is an upper bound: an
app may have had nothing new to show just then.
"""
import argparse, mmap, re, struct, sys, threading, time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[3] / "tools/native"))
import prepare

COMPILED = re.compile(r"oncc: \w+ compiled ([\d.]+) s ")


class Watch:
    """When the phone drew its frames (`submits` of host/simfb's ring, docs/protocols/SIMFB.md) and when its pipelines
    compiled (the server's lines, each written as its compile ends), both within a millisecond."""

    def __init__(self, ring, log):
        self.frames, self.compiles, self.over = [], [], threading.Event()
        self.threads = [threading.Thread(target=self.follow, args=(log,), daemon=True),
                        threading.Thread(target=self.draw, args=(ring,), daemon=True)]
        for thread in self.threads:
            thread.start()

    def follow(self, path):
        with open(path) as log:
            log.seek(0, 2)
            line = ""
            while not self.over.is_set():
                if part := log.readline():
                    line += part
                    if line.endswith("\n"):
                        if m := COMPILED.match(line):
                            end = time.monotonic()
                            self.compiles.append((end - float(m[1]), end))
                        line = ""
                else:
                    time.sleep(.001)

    def draw(self, path):
        with open(path, "rb") as ring, mmap.mmap(ring.fileno(), 4096, prot=mmap.PROT_READ) as head:
            known = 0
            while not self.over.is_set():
                if (count := struct.unpack_from("<Q", head, 192)[0]) != known:
                    known = count
                    self.frames.append(time.monotonic())
                time.sleep(.001)

    def stop(self):
        self.over.set()
        for thread in self.threads:
            thread.join()


def missed(frames, compiles, hz):
    """Refreshes without a new frame while something compiled. frames: times; compiles: (begin, end), in any order."""
    spans = []
    for begin, end in sorted(compiles):  # several at once count once
        if spans and begin <= spans[-1][1]:
            spans[-1][1] = max(spans[-1][1], end)
        else:
            spans.append([begin, end])
    count = 0
    for before, after in zip(frames, frames[1:]):
        if (after - before) * hz > 1.5:
            still = sum(max(0, min(after, end) - max(before, begin)) for begin, end in spans)
            count += min(int(still * hz + .5), int((after - before) * hz + .5) - 1)
    return count


def visit(walk):
    """New pipelines by step, the steps an app did not open in, and the times each began."""
    new, shut, begun = {}, [], []
    for name, _, app, gestures in prepare.STEPS:
        before = walk.compiled()
        begun.append((time.monotonic(), name))
        if not walk.step(app, gestures):
            shut.append(name)
        new[name] = walk.compiled() - before
    return new, shut, begun


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("device", type=Path)
    parser.add_argument("cache", type=Path)
    parser.add_argument("log", type=Path, nargs="?")
    parser.add_argument("--hz", type=float, default=60)
    parser.add_argument("--steps", help="only these: " + ",".join(s[0] for s in prepare.STEPS))
    args = parser.parse_args()
    if args.steps:
        prepare.STEPS = [s for s in prepare.STEPS if s[0] in args.steps.split(",")]
    walk = prepare.Walk(args.device / "data", args.cache)
    watch = Watch(args.device / "simfb.ring", args.log) if args.log else None
    walk.home()
    walk.settle()
    first, shut, begun = visit(walk)
    if watch:
        watch.stop()
    second, shut_again, _ = visit(walk)
    walk.hid.close()
    for name, new in first.items():
        print(f"{name:14} first visit {new:4} pipelines, second {second[name]:4}{'  FAILED' if second[name] else ''}")
    if watch:
        cost = {name: missed([f for f in watch.frames if t <= f < until], watch.compiles, args.hz)
                for (t, name), (until, _) in zip(begun, begun[1:] + [(float("inf"), "")])}
        worst = sorted(cost, key=cost.get, reverse=True)[:5]
        print(f"refreshes missed while a pipeline compiled, first visit: {sum(cost.values())} "
              f"({', '.join(f'{n} {cost[n]}' for n in worst if cost[n])}); {len(watch.frames)} frames, {len(watch.compiles)} compiles")
    late = sum(second.values())
    for name in dict.fromkeys(shut + shut_again):
        print(f"{name}: the app did not open")
    print(f"revisit: {'FAILED: ' if late or shut or shut_again else 'ok: '}{sum(first.values())} pipelines on the first visit, {late} on the second")
    return 1 if late or shut or shut_again else 0


if __name__ == "__main__":
    sys.exit(main())
