#!/usr/bin/env python3
"""Build a private ahead-of-time cache of native render and compute replies.

Every captured render or compute pipeline (a .txt descriptor with its .state
dump and stage libraries) is replayed through a worker command, exactly as
mtlvk would send it. Each reply is stored as OUT/<hex sha256(request)>, which
is the key the runtime looks up through ISIM_AGX_CACHE. A reply names the
digest of its request, so an entry cannot answer another pipeline. Keep the
cache private.
"""
import argparse
from concurrent.futures import ThreadPoolExecutor
from hashlib import sha256
import json
import os
from pathlib import Path
import re
from struct import pack
import subprocess
import sys

MAX_REPLY = 4 << 20


ACCEPT = b""


def request(path):
    """The framed request mtlvk sends for one captured render or compute
    pipeline, with the driver's accept record when the kit's driver names one
    (--accept). A compute request's fourth record bundles the kernel's dynamic
    or linked libraries, which a capture does not hold: empty here, so such a
    kernel stays a logged AOT miss for the live compiler."""
    parts = []
    compute = path.with_name(path.stem + "-compute.metallib").exists()
    stages = ("-compute.metallib", None) if compute else ("-vert.metallib", "-frag.metallib")
    for suffix in (".txt", ".state") + stages:
        part = path.with_name(path.stem + suffix) if suffix else None
        data = part.read_bytes() if part and part.exists() else b""
        if not data and suffix not in ("-frag.metallib", None):
            raise ValueError(f"missing {suffix}")
        parts.append(pack("<I", len(data)) + data)
    if ACCEPT:
        parts.append(pack("<I", len(ACCEPT)) + ACCEPT)
        # The runtime frames the dynamic libraries after the accept record, and
        # only after it (ISR2.md, version handshake).
        bundle = path.with_name(path.stem + "-dylib.metallibs")
        data = bundle.read_bytes() if bundle.exists() else b""
        if data:
            parts.append(pack("<I", len(data)) + data)
    return b"".join(parts)


def captures(roots, skip=()):
    """Unique requests by digest, from every render capture under the roots, but the captures `skip`
    names (their .txt paths): a stale capture, one whose libraries belong to another pipeline, is left
    out of the cache rather than counted as a refusal."""
    skip = {Path(p).resolve() for p in skip}
    found = {}
    for root in roots:
        for path in sorted(root.rglob("*.txt")):
            # failed/ holds a run's refused requests with the refusal on line 1,
            # directly or per boot (failed/boot0/).
            if (not re.fullmatch("[0-9a-fA-F]+", path.stem) or not path.with_suffix(".state").exists()
                    or "failed" in path.relative_to(root).parts[:-1] or path.resolve() in skip):
                continue
            try:
                data = request(path)
            except (OSError, ValueError):
                continue
            found.setdefault(sha256(data).hexdigest(), (path, data))
    return found


def store(out, key, data, reply):
    if not 36 < len(reply) <= MAX_REPLY or not reply.startswith(b"AGX1" + bytes.fromhex(key)):
        raise ValueError("invalid reply")
    tmp = out / f".{key}.tmp"
    tmp.write_bytes(reply)
    os.replace(tmp, out / key)


def main():
    os.umask(0o077)
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--jobs", type=int, default=8)
    parser.add_argument("--worker", required=True, help="worker executable for one chip")
    parser.add_argument("--accept", default="",
                        help="the kit driver's isim_recipe_accept string; empty for an ISR1-only driver")
    parser.add_argument("--skip", type=Path, action="append", default=[],
                        help="a capture's .txt to leave out (stale); repeatable")
    parser.add_argument("roots", type=Path, nargs="+")
    args = parser.parse_args()
    global ACCEPT
    ACCEPT = args.accept.encode("ascii")
    args.out.mkdir(mode=0o700, parents=True, exist_ok=True)
    found = captures(args.roots, args.skip)

    def one(item):
        key, (path, data) = item
        if (args.out / key).exists():
            return key, path, "cached"
        result = subprocess.run([args.worker], input=data, capture_output=True, timeout=300)
        if result.returncode:
            return key, path, result.stderr.decode(errors="replace").strip().splitlines()[-1:] or ["failed"]
        try:
            store(args.out, key, data, result.stdout)
        except ValueError as exc:
            return key, path, [str(exc)]
        return key, path, "ok"

    report = {"requests": len(found), "ok": 0, "cached": 0, "refused": {}}
    with ThreadPoolExecutor(args.jobs) as pool:
        for key, path, status in pool.map(one, found.items()):
            if isinstance(status, str):
                report[status] += 1
            else:
                report["refused"][f"{path.parent.parent.name}/{path.stem}"] = status[0]
    json.dump(report, sys.stdout, indent=1)
    print()
    return 1 if report["refused"] else 0


if __name__ == "__main__":
    raise SystemExit(main())
