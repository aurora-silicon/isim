#!/usr/bin/env python3
"""Merge native compiler captures by full stage and pipeline identity.

Pipeline numbers are local to a boot. Use stable IDs for later appearances,
and reserve new IDs for changed libraries or changed Metal state. No shader
is substituted by function name. Only new pairs need another compiler run.
"""
import argparse
import hashlib
import json
from pathlib import Path
import re
import shutil

from batch import descriptor


def inputs(path):
    kind, pipeline = descriptor(path)
    parts = ["-compute.metallib"] if kind == "compute" else ["-vert.metallib", "-frag.metallib"]
    if kind == "render" and "fragment_function" not in pipeline:
        parts = ["-vert.metallib"]
    libs = tuple(path.with_name(path.stem + suffix) for suffix in parts)
    key = (kind, json.dumps(pipeline, sort_keys=True),
           *(hashlib.sha256(lib.read_bytes()).digest() for lib in libs))
    return key, [path, *libs] + ([path.with_suffix(".state")] if kind == "render" else [])


def merge(previous, fresh, output):
    known = {}
    for path in previous.glob("*.txt"):
        if re.fullmatch("[a-f0-9]+", path.stem):
            key, _ = inputs(path)
            known[key] = int(path.stem, 16)
    next_id = max(known.values(), default=0) + 1
    output.mkdir(mode=0o700)
    for path in sorted(fresh.glob("*.txt")):
        if not re.fullmatch("[a-f0-9]+", path.stem):
            continue
        key, files = inputs(path)
        if key in known:
            continue
        print(f"{path.stem} -> {next_id:x} {key[1]}")
        for part in files:
            dest = output / (f"{next_id:x}" + part.name[len(path.stem):])
            shutil.copyfile(part, dest)
        known[key] = next_id
        next_id += 1


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("previous", type=Path)
    parser.add_argument("fresh", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    merge(args.previous, args.fresh, args.output)
