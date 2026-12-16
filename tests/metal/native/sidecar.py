#!/usr/bin/env python3
"""Compile one Metal pipeline to a new directory of standalone AGX stages."""
import argparse
import hashlib
import json
from pathlib import Path
from struct import error as StructError
import subprocess
import tempfile

from extract import CHIPS, METADATA, extract


def compile_pipeline(args, out):
    script = args.script.read_bytes()
    pipelines = json.loads(script)["pipelines"]
    stages = {"render_pipelines": ("vertex", "fragment"), "compute_pipelines": ("compute",)}
    if not isinstance(pipelines, dict) or len(pipelines) != 1:
        raise ValueError("supply one render or compute pipeline")
    kind, entries = next(iter(pipelines.items()))
    if kind not in stages or not isinstance(entries, list) or len(entries) != 1:
        raise ValueError("supply one render or compute pipeline")
    functions = {stage: entries[0][f"{stage}_function"] for stage in stages[kind]}
    target = args.version
    binary = out / "pipeline.gpubin"
    subprocess.run([
        "x86sim", "tool", "applegpu-nt", "-arch", f"applegpu_{args.chip}",
        "-platform_version", "macos", target, target, "-N", args.script.resolve(),
        args.metallib.resolve(), "-o", binary.resolve(),
    ], check=True)
    data = binary.read_bytes()
    binary.unlink()

    manifest = {
        "chip": args.chip, "platform_version": target,
        "metallib_sha256": hashlib.sha256(args.metallib.read_bytes()).hexdigest(),
        "script_sha256": hashlib.sha256(script).hexdigest(), "stages": {},
    }
    for stage, function in functions.items():
        code = extract(data, args.chip, stage, standalone=True)
        prefix = f"{args.chip}.{stage}"
        (out / f"{prefix}.agx").write_bytes(code)
        manifest["stages"][stage] = {
            "function": function,
            "sha256": hashlib.sha256(code).hexdigest(),
        }
        if args.metadata:
            for name in METADATA:
                if name == "GPU_METADATA_2" and stage != "fragment":
                    continue
                (out / f"{prefix}.{name}").write_bytes(extract(data, args.chip, stage, name))
    (out / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("chip", choices=CHIPS)
    parser.add_argument("metallib", type=Path)
    parser.add_argument("script", type=Path, help="single .mtlp-json pipeline")
    parser.add_argument("output", type=Path, help="new sidecar directory")
    parser.add_argument("--version", default="27.3", help="macOS platform and SDK version")
    parser.add_argument("--metadata", action="store_true", help="retain raw per-stage metadata")
    args = parser.parse_args()
    if args.output.exists():
        parser.error(f"output already exists: {args.output}")
    try:
        with tempfile.TemporaryDirectory(dir=args.output.parent) as tmp:
            compile_pipeline(args, Path(tmp))
            Path(tmp).rename(args.output)
    except (OSError, ValueError, KeyError, TypeError, StructError, subprocess.CalledProcessError) as e:
        parser.error(str(e))
