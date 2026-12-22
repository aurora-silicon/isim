#!/usr/bin/env python3
"""Where a simulator process's spawn goes, phase by phase, on a booted device.

    spawnprof.py DEVICE OUT [-n N] [--print-n M]

Spawns tools/native/lean/arm64/spawnprobe (libSystem only) and spawnprobe-objc (Foundation) in the device through its
openurl job (devctl "spawn": posix_spawn from a launchd job, as simctl spawn), N times each, interleaved, with and
without the inserted libraries (DYLD_INSERT_LIBRARIES: libsimshim, libsimaudio, as every job has them), and M times
with dyld's DYLD_PRINT_LIBRARIES / DYLD_PRINT_INITIALIZERS. The probe's stdout and stderr go to a FIFO this script
reads, so:
  req->open     the request's rename -> the child opening the FIFO (posix_spawn's file action, after the fork, before
                the exec): the openurl job's pickup (inotify), its posix_spawn up to the fork, the fork
  req->answer   ... -> the job's answer (logged once its posix_spawn returned): near req->open, posix_spawn returns at
                the exec; near open->ctor's end, the parent waits for the child's start (launchd_sim spawns one job at
                a time, so that wait is serial)
  open->ctor    the exec up to the probe's own constructor (mach time = the host's CLOCK_MONOTONIC): mldr, Darling's
                dyld, dyld_sim, the shared cache, binding, every dylib's initializer (libSystem, libobjc, the inserted
                libs). The print runs split it by when dyld's lines arrive: open->first dyld line, loading (the
                library lines), the initializers (per library, the slowest named)
  main->end     the probe's own work (objc: NSProcessInfo, NSString)
  end->eof      exit: the FIFO closes when the process is gone
and, read from /proc while the probe holds 300 ms after main: the child's CPU time, run-queue wait and the rest
(blocked: darlingserver RPCs, page faults on files, I/O) of its life so far (schedstat), its page faults, and
darlingserver's CPU time over the spawn (all its threads' schedstat). Writes OUT/spawnprof.txt and .json and prints
the summary.
"""
import argparse
import json
import os
import re
import secrets
import shutil
import statistics
import subprocess
import sys
import threading
import time

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))
import phonequeue
PROBES = os.path.join(HERE, "arm64")


def mono():
    return time.monotonic_ns()


class Client:
    """The openurl queue (tools/native/openurl.py's protocol), timed: rename -> the answer line in the job's log."""

    def __init__(self, data):
        self.queue = phonequeue.Queue(data)
        self.logp = self.queue.logp

    def request(self, obj, timeout=30):
        rid = secrets.token_hex(4)
        sent = self.queue.put("req %s %s" % (rid, json.dumps(obj)), max(timeout, 10), obj.get("cmd"))
        t_req, pos = mono(), sent.pos
        end, buf = time.time() + timeout, b""
        while time.time() < end:
            try:
                with open(self.logp, "rb") as f:
                    f.seek(pos)
                    b = f.read()
            except FileNotFoundError:
                b = b""
            if b:
                pos += len(b)
                buf += b
                *lines, buf = buf.split(b"\n")
                for l in lines:
                    s = l.decode("utf-8", "replace")
                    if s.startswith("result %s " % rid):
                        return t_req, mono(), json.loads(s.split(" ", 2)[2])
            time.sleep(0.001)
        sent.withdraw()
        return t_req, None, None


def schedstat(path):
    try:
        with open(path) as f:
            a = f.read().split()
        return int(a[0]), int(a[1])
    except (OSError, ValueError, IndexError):
        return None


def tasks_cpu(pid):
    cpu = wait = 0
    try:
        for t in os.listdir("/proc/%d/task" % pid):
            s = schedstat("/proc/%d/task/%s/schedstat" % (pid, t))
            if s:
                cpu += s[0]
                wait += s[1]
    except OSError:
        return None
    return cpu, wait


def find_comm(name, after_pid_set=None):
    out = []
    for d in os.listdir("/proc"):
        if not d.isdigit():
            continue
        try:
            with open("/proc/%s/comm" % d) as f:
                c = f.read().strip()
        except OSError:
            continue
        if c == name[:15]:
            out.append(int(d))
    return out


def proc_stat(pid):
    """utime+stime (ticks), minflt, majflt, starttime (ticks), threads"""
    try:
        with open("/proc/%d/stat" % pid) as f:
            s = f.read()
    except OSError:
        return None
    f = s[s.rindex(")") + 2:].split()
    return {"minflt": int(f[7]), "majflt": int(f[9]), "threads": int(f[17]), "start_ticks": int(f[19])}


def one(client, data, rel_fifo, probe, env, hold_ms=300):
    fifo = os.path.join(data, rel_fifo)
    try:
        os.unlink(fifo)
    except FileNotFoundError:
        pass
    os.mkfifo(fifo, 0o600)
    r = {"lines": [], "t_open": None, "t_eof": None, "child": None}

    def reader():
        fd = os.open(fifo, os.O_RDONLY)
        r["t_open"] = mono()
        buf = b""
        while True:
            b = os.read(fd, 65536)
            t = mono()
            if not b:
                break
            buf += b
            *lines, buf = buf.split(b"\n")
            for l in lines:
                s = l.decode("utf-8", "replace")
                r["lines"].append((t, s))
                if s.startswith("spawnprobe pid ") and r["child"] is None:
                    pid = int(s.split()[2])
                    try:
                        with open("/proc/%d/comm" % pid) as f:
                            ok = f.read().startswith("spawnprobe")
                    except OSError:
                        ok = False
                    if not ok:   # a Darwin pid that is not the Linux one: the newest spawnprobe process
                        c = find_comm("spawnprobe-objc" if "objc" in probe else "spawnprobe")
                        pid = max(c) if c else pid
                    # the probe holds hold_ms after main: its /proc entry (Darling pid = Linux pid)
                    st = proc_stat(pid)
                    ss = schedstat("/proc/%d/schedstat" % pid)
                    r["child"] = {"pid": pid, "stat": st, "schedstat": ss, "t": t}
        r["t_eof"] = mono()
        os.close(fd)

    th = threading.Thread(target=reader, daemon=True)
    th.start()
    ds = DS[0]
    ds0 = tasks_cpu(ds) if ds else None
    t_req, t_res, ans = client.request({"cmd": "spawn", "path": probe, "args": [str(hold_ms)], "env": env,
                                        "stdout": rel_fifo})
    th.join(30)
    ds1 = tasks_cpu(ds) if ds else None
    try:
        os.unlink(fifo)
    except FileNotFoundError:
        pass
    r.update(t_req=t_req, t_res=t_res, answer=ans,
             ds_cpu_ns=(ds1[0] - ds0[0]) if ds0 and ds1 else None)
    return r


DS = [None]
DYLD = re.compile(r"^dyld\[\d+\]: (.*)$")


def analyse(r):
    """phases in ms"""
    out = {}
    probe = next((s for _, s in r["lines"] if s.startswith("spawnprobe pid ")), None)
    if not probe or r["t_open"] is None:
        out["error"] = "no probe line" + ("" if r["t_open"] else " (FIFO never opened)") + ": " + \
            " | ".join(s for _, s in r["lines"][-3:]) + " answer=" + json.dumps(r.get("answer"))
        return out
    kv = dict(zip(probe.split()[1::2], probe.split()[2::2]))
    ctor, main, objc, end = (int(kv[k]) for k in ("ctor_ns", "main_ns", "objc_ns", "end_ns"))
    ms = lambda a, b: (b - a) / 1e6
    out["req_open"] = ms(r["t_req"], r["t_open"])
    out["open_ctor"] = ms(r["t_open"], ctor)
    out["ctor_main"] = ms(ctor, main)
    out["main_end"] = ms(main, end)
    if objc:
        out["objc"] = ms(main, objc)
    hold = 300
    out["end_eof"] = ms(end, r["t_eof"]) - hold
    out["total"] = ms(r["t_req"], r["t_eof"]) - hold
    if r.get("t_res"):
        out["req_answer"] = ms(r["t_req"], r["t_res"])
    c = r.get("child")
    if c and c["schedstat"]:
        cpu, wait = c["schedstat"]
        out["child_cpu"] = cpu / 1e6
        out["child_runq"] = wait / 1e6
        out["child_blocked"] = ms(r["t_open"], main) - cpu / 1e6 - wait / 1e6
    if c and c["stat"]:
        out["minflt"] = c["stat"]["minflt"]
        out["majflt"] = c["stat"]["majflt"]
        out["threads"] = c["stat"]["threads"]
    if r.get("ds_cpu_ns") is not None:
        out["ds_cpu"] = r["ds_cpu_ns"] / 1e6
    # dyld's lines (print runs)
    dl = [(t, m.group(1)) for t, s in r["lines"] if (m := DYLD.match(s))]
    if dl:
        first = dl[0][0]
        inits = [(t, s) for t, s in dl if "initializer" in s]
        libs = [(t, s) for t, s in dl if "initializer" not in s]
        out["open_first_dyld"] = ms(r["t_open"], first)
        out["libs"] = len(libs)
        if libs:
            out["loading"] = ms(first, libs[-1][0])
        if inits:
            out["inits"] = len(inits)
            out["first_init"] = ms(r["t_open"], inits[0][0])
            out["init_to_ctor"] = ms(inits[0][0], ctor)
            # each initializer's time: up to the next dyld line (or the ctor)
            ts = [t for t, _ in inits] + [ctor]
            per = []
            for i, (t, s) in enumerate(inits):
                per.append((ms(t, ts[i + 1]), s))
            per.sort(reverse=True)
            out["slow_inits"] = ["%.1f ms %s" % (d, re.sub(r".*initializer \S+ in ", "", s)[:90]) for d, s in per[:6]]
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("device")
    ap.add_argument("out")
    ap.add_argument("-n", type=int, default=8)
    ap.add_argument("--print-n", type=int, default=3)
    a = ap.parse_args()
    data = os.path.join(a.device, "data")
    os.makedirs(a.out, exist_ok=True)
    tmp = os.path.join(data, "tmp/spawnprof")
    os.makedirs(tmp, exist_ok=True)
    for p in ("spawnprobe", "spawnprobe-objc"):
        shutil.copy(os.path.join(PROBES, p), os.path.join(tmp, p))
        os.chmod(os.path.join(tmp, p), 0o755)
    ds = find_comm("darlingserver")
    DS[0] = ds[0] if len(ds) == 1 else None
    client = Client(data)
    noins = {"DYLD_INSERT_LIBRARIES": ""}
    pr = {"DYLD_PRINT_LIBRARIES": "1", "DYLD_PRINT_INITIALIZERS": "1"}
    variants = [("c", "spawnprobe", {}, a.n), ("c-noinsert", "spawnprobe", noins, a.n),
                ("objc", "spawnprobe-objc", {}, a.n), ("objc-noinsert", "spawnprobe-objc", noins, a.n),
                ("c-print", "spawnprobe", pr, a.print_n), ("objc-print", "spawnprobe-objc", pr, a.print_n)]
    # one warm-up spawn (page cache, dyld_sim's first map of the probe)
    one(client, data, "tmp/spawnprof/out.fifo", "tmp/spawnprof/spawnprobe", {})
    res = {v[0]: [] for v in variants}
    raw = {v[0]: [] for v in variants}
    for i in range(max(a.n, a.print_n)):
        for name, probe, env, n in variants:
            if i >= n:
                continue
            r = one(client, data, "tmp/spawnprof/out.fifo", "tmp/spawnprof/" + probe, env)
            res[name].append(analyse(r))
            raw[name].append({k: v for k, v in r.items() if k != "lines"} | {"lines": r["lines"][:4000]})
    shutil.rmtree(tmp, ignore_errors=True)
    lines = ["spawnprof: %d runs per variant (%d with dyld prints); darlingserver %s; times in ms, medians" %
             (a.n, a.print_n, DS[0] or "not found (no ds_cpu)")]
    keys = ["total", "req_open", "req_answer", "open_ctor", "child_cpu", "child_runq", "child_blocked", "ds_cpu", "ctor_main",
            "objc", "main_end", "end_eof", "minflt", "majflt", "threads"]
    pkeys = ["open_first_dyld", "loading", "libs", "first_init", "init_to_ctor", "inits"]
    for name, *_ in variants:
        rs = [r for r in res[name] if "error" not in r]
        errs = [r["error"] for r in res[name] if "error" in r]
        if not rs:
            lines.append("%-14s FAILED: %s" % (name, errs[:1]))
            continue
        ks = keys + (pkeys if name.endswith("print") else [])
        parts = []
        for k in ks:
            v = [r[k] for r in rs if r.get(k) is not None]
            if v:
                m = statistics.median(v)
                parts.append("%s %s" % (k, ("%.1f" % m) if isinstance(m, float) else m))
        lines.append("%-14s n=%d%s  %s" % (name, len(rs), (" (%d failed)" % len(errs)) if errs else "", ", ".join(parts)))
        if name.endswith("print"):
            si = rs[len(rs) // 2].get("slow_inits") or []
            for s in si:
                lines.append("%-14s   slowest init: %s" % ("", s))
    txt = "\n".join(lines)
    print(txt)
    with open(os.path.join(a.out, "spawnprof.txt"), "w") as f:
        f.write(txt + "\n")
    with open(os.path.join(a.out, "spawnprof.json"), "w") as f:
        json.dump({"results": res, "raw": raw}, f)


if __name__ == "__main__":
    main()
