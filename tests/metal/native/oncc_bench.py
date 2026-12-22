#!/usr/bin/env python3
"""Measure a native AGX compiler socket, and the memory and CPU of its processes.

`bench SOCKET REQUESTS` sends every framed request in REQUESTS (files named by
the SHA-256 of their content; aot.py's captures() makes them) and reports the
latency of each reply. With --expected (lines of "<reply sha256>  <request
sha256>", from another worker's replies) every reply must match byte for byte.

`usage PID... [--userns PID]` reports PSS, RSS and CPU time over --seconds for
the given processes plus every process in the user namespace of --userns (the
Darling holder, which owns the compiler's container).
"""
import argparse
from concurrent.futures import ThreadPoolExecutor
from hashlib import sha256
import json
import os
from pathlib import Path
import socket
import statistics
import sys
import time

MAX_REPLY = 4 << 20


def ask(path, data, timeout=1800):
    with socket.socket(socket.AF_UNIX) as conn:
        conn.connect(path)  # blocking: waits for room in the server's backlog
        conn.settimeout(timeout)
        conn.sendall(data)
        conn.shutdown(socket.SHUT_WR)
        chunks = []
        while sum(map(len, chunks)) <= MAX_REPLY:
            chunk = conn.recv(1 << 20)
            if not chunk:
                break
            chunks.append(chunk)
    return b"".join(chunks)


def percentile(values, q):
    values = sorted(values)
    return values[min(len(values) - 1, int(q * len(values)))] if values else None


def bench(args):
    requests = {}
    for path in sorted(args.requests.iterdir()):
        data = path.read_bytes()
        if sha256(data).hexdigest() != path.stem:
            sys.exit(f"{path.name} is not named by its digest")
        requests[path.stem] = data
    expected = {}
    if args.expected:
        for line in args.expected.read_text().splitlines():
            reply, request = line.split()
            expected[request] = reply

    def one(item):
        key, data = item
        start = time.monotonic()
        try:
            reply = ask(args.socket, data)
        except OSError as exc:
            return key, time.monotonic() - start, None, str(exc)
        took = time.monotonic() - start
        if not 36 < len(reply) <= MAX_REPLY or not reply.startswith(b"AGX1" + bytes.fromhex(key)):
            return key, took, None, "refused"
        return key, took, sha256(reply).hexdigest(), None

    started = time.monotonic()
    with ThreadPoolExecutor(args.jobs) as pool:
        rows = list(pool.map(one, requests.items()))
    wall = time.monotonic() - started
    latencies = [t for _, t, r, _ in rows if r]
    report = {
        "label": args.label, "requests": len(rows), "jobs": args.jobs, "wall_s": round(wall, 3),
        "replies": len(latencies), "refused": {k: e for k, _, _, e in rows if e},
        "latency_s": {
            "mean": round(statistics.fmean(latencies), 4) if latencies else None,
            "p50": round(percentile(latencies, 0.5), 4) if latencies else None,
            "p90": round(percentile(latencies, 0.9), 4) if latencies else None,
            "max": round(max(latencies), 4) if latencies else None,
            "min": round(min(latencies), 4) if latencies else None,
        },
    }
    if expected:
        checked = [(k, r) for k, _, r, _ in rows if r and k in expected]
        report["identical"] = sum(r == expected[k] for k, r in checked)
        report["different"] = sorted(k for k, r in checked if r != expected[k])
        report["unchecked"] = sum(1 for k, _, r, _ in rows if r and k not in expected)
    if args.replies:
        with args.replies.open("w") as out:
            for key, took, reply, error in rows:
                out.write(f"{key} {took:.4f} {reply or error}\n")
    if args.out:
        args.out.write_text(json.dumps(report, indent=1) + "\n")
    print(f"{args.label}: {report['replies']}/{report['requests']} replies in {report['wall_s']} s "
          f"(jobs {args.jobs}), refused {len(report['refused'])}, identical {report.get('identical')}, "
          f"different {len(report.get('different', []))}, latency {report['latency_s']}")
    return 1 if report["refused"] or report.get("different") else 0


def ticks(pid):
    with open(f"/proc/{pid}/stat") as f:
        fields = f.read().rsplit(")", 1)[1].split()
    return int(fields[11]) + int(fields[12])


def memory(pid):
    pss = rss = 0
    with open(f"/proc/{pid}/smaps_rollup") as f:
        for line in f:
            if line.startswith("Pss:"):
                pss = int(line.split()[1])
            elif line.startswith("Rss:"):
                rss = int(line.split()[1])
    return pss, rss


def processes(pids, userns):
    found = {int(p) for p in pids}
    if userns:
        ns = os.readlink(f"/proc/{userns}/ns/user")
        for entry in os.listdir("/proc"):
            if entry.isdigit():
                try:
                    if os.readlink(f"/proc/{entry}/ns/user") == ns:
                        found.add(int(entry))
                except OSError:
                    pass
    return found


def comm(pid):
    try:
        return Path(f"/proc/{pid}/comm").read_text().strip()
    except OSError:
        return "?"


def usage(args):
    pids = processes(args.pids, args.userns)
    first = {}
    for pid in pids:
        try:
            first[pid] = ticks(pid)
        except OSError:
            pass
    time.sleep(args.seconds)
    hz = os.sysconf("SC_CLK_TCK")
    rows = []
    for pid in sorted(first):
        try:
            pss, rss = memory(pid)
            cpu = (ticks(pid) - first[pid]) / hz
        except OSError:
            continue
        rows.append({"pid": pid, "comm": comm(pid), "pss_kb": pss, "rss_kb": rss, "cpu_s": round(cpu, 3)})
    report = {
        "label": args.label, "seconds": args.seconds, "processes": len(rows),
        "pss_mb": round(sum(r["pss_kb"] for r in rows) / 1024, 1),
        "rss_mb": round(sum(r["rss_kb"] for r in rows) / 1024, 1),
        "cpu_s": round(sum(r["cpu_s"] for r in rows), 3),
        "cpu_percent_of_one_core": round(100 * sum(r["cpu_s"] for r in rows) / args.seconds, 3),
        "rows": rows,
    }
    if args.out:
        args.out.write_text(json.dumps(report, indent=1) + "\n")
    print(f"{args.label}: {report['processes']} processes, PSS {report['pss_mb']} MB, RSS {report['rss_mb']} MB, "
          f"CPU {report['cpu_s']} s in {args.seconds} s ({report['cpu_percent_of_one_core']}% of one core)")
    return 0


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="cmd", required=True)
    b = sub.add_parser("bench")
    b.add_argument("socket")
    b.add_argument("requests", type=Path)
    b.add_argument("--expected", type=Path)
    b.add_argument("--jobs", type=int, default=1)
    b.add_argument("--label", default="")
    b.add_argument("--out", type=Path)
    b.add_argument("--replies", type=Path, help="per-request latency and reply digest")
    u = sub.add_parser("usage")
    u.add_argument("pids", nargs="*")
    u.add_argument("--userns", type=int)
    u.add_argument("--seconds", type=float, default=20)
    u.add_argument("--label", default="")
    u.add_argument("--out", type=Path)
    args = parser.parse_args()
    return bench(args) if args.cmd == "bench" else usage(args)


if __name__ == "__main__":
    raise SystemExit(main())
