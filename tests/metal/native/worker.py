#!/usr/bin/env python3
"""Compile one native render pair from stdin. Put the x86sim wrapper on PATH.

The four little-endian u32 length-prefixed capture records are followed by EOF.
Only a complete AGX1 reply goes to stdout. Use a private cache per toolchain.
"""
import argparse
from contextlib import redirect_stdout
from hashlib import sha256
import json
import os
from pathlib import Path
import stat
import subprocess
import sys
import tempfile

sys.dont_write_bytecode = True
from extract import CHIPS
from recipes import dynamic_pair

RECORDS = ((".txt", 65536), (".state", 65536),
           ("-vert.metallib", 16 << 20), ("-frag.metallib", 16 << 20))
MAX_REPLY = 4 << 20


def receive(stream, capture):
    digest = sha256()
    for suffix, limit in RECORDS:
        header = stream.read(4)
        length = int.from_bytes(header, "little")
        if len(header) != 4 or not 0 < length <= limit:
            raise ValueError(f"invalid length for {suffix}")
        data = stream.read(length)
        if len(data) != length:
            raise ValueError(f"truncated {suffix}")
        digest.update(header)
        digest.update(data)
        (capture / f"1{suffix}").write_bytes(data)
    if stream.read(1):
        raise ValueError("trailing request bytes")
    return digest.digest()


def compile_pair(chip, capture, mesa):
    root = capture.parent / "compiled"
    command = [sys.executable, "-B", Path(__file__).resolve().with_name("batch.py"),
               chip, capture, root, "--mesa", mesa]
    result = subprocess.run(command, cwd=capture.parent, stdin=subprocess.DEVNULL,
                            stdout=subprocess.DEVNULL, timeout=90)
    if result.returncode:
        report = root / "report.json"
        if report.exists():
            reason = json.loads(report.read_text())["pipelines"][0].get("error")
            if reason:
                raise ValueError(reason)
        result.check_returncode()
    return dynamic_pair(chip, root, capture, "1", mesa)


def reply(args):
    with tempfile.TemporaryDirectory(prefix="isim-agx-") as tmp:
        capture = Path(tmp).resolve() / "capture"
        capture.mkdir()
        digest = receive(sys.stdin.buffer, capture)
        data = None
        if args.cache:
            args.cache.mkdir(mode=0o700, parents=True, exist_ok=True)
            info = args.cache.lstat()
            if (not stat.S_ISDIR(info.st_mode) or info.st_uid != os.getuid()
                    or info.st_mode & 0o077):
                raise ValueError("cache must be a private directory owned by this user")
            key = sha256(b"AGX1" + args.chip.encode("ascii") + digest).digest()
            path = args.cache / key.hex()
            try:
                with path.open("rb") as cached:
                    checksum = cached.read(32)
                    data = cached.read(MAX_REPLY + 1)
            except FileNotFoundError:
                pass
            else:
                if sha256(key + data).digest() != checksum:
                    raise ValueError("corrupt native shader cache entry")
        cold = data is None
        if cold:
            data = compile_pair(args.chip, capture, args.mesa.resolve(strict=True))
        if not 36 < len(data) <= MAX_REPLY or not data.startswith(b"AGX1" + digest):
            raise ValueError("invalid native compiler response")
        if cold and args.cache:
            with tempfile.NamedTemporaryFile(dir=args.cache, delete=False) as entry:
                try:
                    entry.write(sha256(key + data).digest())
                    entry.write(data)
                    entry.flush()
                    os.replace(entry.name, path)
                finally:
                    Path(entry.name).unlink(missing_ok=True)
        return data


def main():
    os.umask(0o077)
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("chip", choices=CHIPS)
    parser.add_argument("--mesa", type=Path, required=True)
    parser.add_argument("--cache", type=Path)
    args = parser.parse_args()
    try:
        with redirect_stdout(sys.stderr):
            data = reply(args)
        sys.stdout.buffer.write(data)
        sys.stdout.buffer.flush()
    except Exception as exc:
        print(f"native AGX worker: {exc}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
