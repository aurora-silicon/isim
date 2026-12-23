#!/usr/bin/env python3
"""Compile one native render pair or kernel from stdin. Put the x86sim wrapper on PATH.

The four little-endian u32 length-prefixed capture records are followed by EOF.
A kernel request has its descriptor, its function constants as JSON, its
library and a fourth record that is empty or holds the dynamic libraries its
pipeline preloads, each a u32 length and a metallib (dylib.py). A mesh request
carries its mesh function's library in the third record (mesh.py), a tile
request its tile function's (tile.py).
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
from bindings import FRAGMENT_MEMORY
import compute
import dylib
from extract import CHIPS
from dynamic import accepted
from recipes import dynamic_pair

RECORDS = ((".txt", 65536), (".state", 65536),
           ("-vert.metallib", 16 << 20), ("-frag.metallib", 16 << 20))
MAX_REPLY = 4 << 20
# The optional sixth record of a render request, after the accept record and
# only after it: the dynamic libraries its stage libraries were linked against
# (dylib.bundle, as a kernel request's fourth record).
BUNDLE_LIMIT = 16 << 20
# Exit codes: 0 answers, REFUSED is a property of the pipeline, TEMPORARY says
# nothing about it (load, timeouts, a crashed tool) and the bridge retries it.
REFUSED, TEMPORARY = 1, 75
COMPILE_TIMEOUT = 300
# Optional fifth record: the recipe forms the requesting driver takes
# (isim_recipe_accept). A request without it comes from a driver that takes ISR1.
# The runtime leaves out a longer one (ACCEPT_LIMIT in metal2vulkan's agx_compiler.rs).
ACCEPT_LIMIT = 1024


def receive(stream, capture):
    digest = sha256()
    for suffix, limit in RECORDS:
        header = stream.read(4)
        length = int.from_bytes(header, "little")
        if len(header) != 4 or length > limit or (not length and suffix != "-frag.metallib"):
            raise ValueError(f"invalid length for {suffix}")
        data = stream.read(length)
        if len(data) != length:
            raise ValueError(f"truncated {suffix}")
        digest.update(header)
        digest.update(data)
        if length:
            (capture / f"1{suffix}").write_bytes(data)
    header = stream.read(4)
    if header:
        length = int.from_bytes(header, "little")
        if len(header) != 4 or not length:
            raise ValueError("invalid accept record")
        if length > ACCEPT_LIMIT:
            raise ValueError(f"the driver's accept record has {length} bytes, and this worker takes {ACCEPT_LIMIT}")
        data = stream.read(length)
        if len(data) != length:
            raise ValueError("truncated accept record")
        digest.update(header)
        digest.update(data)
        (capture / "1.accept").write_bytes(data)
        header = stream.read(4)
        if header:
            length = int.from_bytes(header, "little")
            if len(header) != 4 or not 0 < length <= BUNDLE_LIMIT:
                raise ValueError("invalid dynamic library record")
            data = stream.read(length)
            if len(data) != length:
                raise ValueError("truncated dynamic library record")
            digest.update(header)
            digest.update(data)
            (capture / "1-dylib.metallibs").write_bytes(data)
        if stream.read(1):
            raise ValueError("trailing request bytes")
    return digest.digest()


def compile_pair(chip, capture, mesa, digest, batch=None):
    """The AGX1 reply for one received request. batch(argv), when given, runs batch.py's main in the caller's
    process (oncc.py) and returns its exit status; by default batch.py runs as a child."""
    # A kernel request carries its library in the first stage record.
    head = (capture / "1.txt").read_bytes()
    bundle = capture / "1-dylib.metallibs"
    if head.startswith(b"mesh "):
        if bundle.exists():
            raise ValueError("a mesh request carries no dynamic libraries")
        import mesh
        try:
            return mesh.reply(chip, capture, mesa, digest)
        except ValueError as exc:
            if str(exc) != FRAGMENT_MEMORY:
                raise
        import tile_draw
        return tile_draw.reply(capture, lambda own: mesh.reply(chip, own, mesa, digest))
    # A tile request (tile.py) compiles as a render pair in its render form; its reply names the
    # request as received.
    tiled = head.startswith(b"tile ")
    if tiled:
        if bundle.exists():
            raise ValueError("a tile request carries no dynamic libraries")
        import tile
        import tile_air
        data = tile_air.reply(chip, capture, mesa, digest,
                              lambda *args: compile_pair(*args, batch=batch))
        if data is not None:
            return data
        tile.capture(capture, chip=chip)
    kernel = head.startswith(b"compute ")
    if kernel and bundle.exists():
        raise ValueError("a kernel request carries its dynamic libraries in its fourth record")
    if bundle.exists():
        dylib.bundle(bundle.read_bytes())
    if kernel:
        # A kernel's second stage record: beside a linked:/private: line the
        # bundle of its linked functions' libraries (batch.libraries), else
        # its dynamic libraries (dylib.bundle). Both together are refused.
        libraries = capture / "1-frag.metallib"
        if libraries.exists():
            text = (capture / "1.txt").read_bytes()
            if b"\nlinked: " in text or b"\nprivate: " in text:
                libraries.rename(capture / "1-linked.metallib")
            else:
                dylib.bundle(libraries.read_bytes())
                libraries.rename(capture / "1-dylib.metallibs")
        (capture / "1-vert.metallib").rename(capture / "1-compute.metallib")
    root = capture.parent / "compiled"
    if batch is None:
        command = [sys.executable, "-B", Path(__file__).resolve().with_name("batch.py"),
                   chip, capture, root, "--mesa", mesa]
        result = subprocess.run(command, cwd=capture.parent, stdin=subprocess.DEVNULL,
                                stdout=subprocess.DEVNULL, timeout=COMPILE_TIMEOUT)
        status = result.returncode
    else:
        status = batch([chip, str(capture), str(root), "--mesa", str(mesa)])
    if status:
        report = root / "report.json"
        if report.exists():
            reason = json.loads(report.read_text())["pipelines"][0].get("error")
            if reason == FRAGMENT_MEMORY and not tiled:
                import tile_draw
                data = tile_draw.reply(capture, lambda own: compile_pair(chip, own, mesa, digest, batch=batch))
                return b"AGX1" + digest + data[36:]
            if reason:
                raise ValueError(reason)
        if batch is None:
            result.check_returncode()
        raise ValueError(f"batch.py failed ({status})")
    if kernel:
        return compute.reply(chip, root, "1", digest, mesa, accepted(capture / "1.accept"))
    data = dynamic_pair(chip, root, capture, "1", mesa)
    return b"AGX1" + digest + data[36:] if tiled else data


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
                # A torn entry (an unclean reset after the rename reached the disk and before its data did) is never
                # used: it is compiled again and replaced, so one reset cannot refuse a pipeline for good.
                if sha256(key + data).digest() != checksum:
                    print(f"native AGX worker: corrupt cache entry {path.name} ({len(checksum) + len(data)} bytes): "
                          "compiling again", file=sys.stderr)
                    data = None
        cold = data is None
        if cold:
            data = compile_pair(args.chip, capture, args.mesa.resolve(strict=True), digest)
        if not 36 < len(data) <= MAX_REPLY or not data.startswith(b"AGX1" + digest):
            raise ValueError("invalid native compiler response")
        if cold and args.cache:
            with tempfile.NamedTemporaryFile(dir=args.cache, delete=False) as entry:
                try:
                    entry.write(sha256(key + data).digest())
                    entry.write(data)
                    entry.flush()
                    os.fsync(entry.fileno())   # the data reaches the disk before the name does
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
    except (subprocess.TimeoutExpired, subprocess.CalledProcessError, OSError) as exc:
        print(f"native AGX worker: temporary failure: {exc}", file=sys.stderr)
        return TEMPORARY
    except Exception as exc:
        print(f"native AGX worker: {exc}", file=sys.stderr)
        return REFUSED
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
