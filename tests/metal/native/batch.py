#!/usr/bin/env python3
"""Compile a local mtlvk capture for one GPU and report standalone eligibility.

Each hex ID has a .txt descriptor and a single-function .metallib per stage.
Render pipelines also require the complete .state dump. Preserve the linked
GPU binary, including outlined functions, even for unsupported preambles.
The report measures offline compilation only. Binding and executing shaders
requires a compatible driver ABI. Keep the generated files private.
"""
import argparse
import hashlib
import json
from pathlib import Path
import re
from struct import error as StructError, unpack_from
import subprocess
import tempfile
import time

from bindings import decode, launch_layout
from extract import CHIPS, METADATA, extract, section
from relocate import pixel_loader, relocate

EMPTY_CONSTANTS = "FunctionConstantValues { by_index: {}, by_name: {} }"
COLOR_FIELDS = (
    "pixel_format blending_enabled source_rgb_blend_factor destination_rgb_blend_factor "
    "rgb_blend_operation source_alpha_blend_factor destination_alpha_blend_factor "
    "alpha_blend_operation write_mask"
).split()


def colors(state, expected):
    """Match the complete eight-slot Rust dump to the concise format list."""
    if not isinstance(expected, list) or not 1 <= len(expected) <= 8:
        raise ValueError("invalid attachment count")
    result = []
    for index, label in enumerate(expected):
        match = re.match(r"Some\(ColorAttachmentDescriptor \{ ([^{}]+) \}\)", state)
        if not match:
            raise ValueError("expected contiguous color attachments")
        fields = match[1].split(", ")
        entry = dict(field.split(": ") for field in fields)
        if list(entry) != COLOR_FIELDS or len(fields) != len(entry):
            raise ValueError("invalid attachment fields")
        if entry["blending_enabled"] not in ("true", "false"):
            raise ValueError("invalid blend enable")
        entry["blending_enabled"] = entry["blending_enabled"] == "true"
        suffix = "+blend" if entry["blending_enabled"] else ""
        if label != f"{index}:{entry['pixel_format']}{suffix}":
            raise ValueError("color descriptor mismatch")
        if not entry["write_mask"].startswith("MTLColorWriteMask"):
            raise ValueError("invalid write mask")
        entry["write_mask"] = entry["write_mask"].removeprefix("MTLColorWriteMask")
        if (entry["pixel_format"] == "RG16Float" and
                entry["write_mask"] == "Red | MTLColorWriteMaskGreen"):
            entry["write_mask"] = "RG"
        elif entry["write_mask"] not in ("None", "All", "Red", "Green"):
            raise ValueError("unsupported color write mask")
        result.append(entry)
        state = state[match.end():]
        if index < 7:
            if not state.startswith(", "):
                raise ValueError("truncated attachment list")
            state = state[2:]
    if state != ", ".join(["None"] * (8 - len(result))):
        raise ValueError("unexpected attachment")
    return result


def packed_vertex(state):
    """The captured stream is the Vfx layout bound at Metal slot 1."""
    template = json.loads(Path(__file__).with_name("vfx.mtlp-json").read_text())
    desc = template["pipelines"]["render_pipelines"][0]["vertex_descriptor"]
    attrs = []
    for i, attr in enumerate(desc["attributes"]):
        attr["buffer_index"] = 1
        attrs.append(f"{i}: VertexAttributeDescriptor {{ format: {attr['format']}, "
                     f"offset: {attr['offset']}, buffer_index: 1 }}")
    expected = ("Some(VertexDescriptor { layouts: {1: VertexBufferLayoutDescriptor { "
                "stride: Some(48), step_function: PerVertex, step_rate: 1 }}, attributes: {"
                + ", ".join(attrs) + "} })")
    if state != expected:
        raise ValueError("unknown vertex layout")
    desc["layouts"].insert(0, {"stride": 0, "step_function": "PerVertex", "step_rate": 1})
    return desc


def descriptor(path):
    lines = path.read_text().splitlines()
    compute = "compute 0 multiple false stage_input None"
    if len(lines) == 2 and lines[0] in (compute, f"{compute} constants {EMPTY_CONSTANTS}"):
        if not lines[1].startswith("compute: ") or path.with_suffix(".state").exists():
            raise ValueError("unsupported compute descriptor")
        return "compute", {"compute_function": lines[1][9:]}
    header, vs, fs = lines
    match = re.fullmatch(r"colors (\[.*\]) depth 0 stencil (0|253) samples (1|4) "
                         r"topo (0|3) (vd 0 layouts 0 attrs 0|vd 1 layouts 1 attrs 4)"
                         r"(?: a2c 0 a2o 0 raster 1)?", header)
    if not match or not vs.startswith("vert: ") or not fs.startswith("frag: "):
        raise ValueError("unsupported render descriptor")
    attachments, layout, vc, fc = path.with_suffix(".state").read_text().splitlines()
    if vc != EMPTY_CONSTANTS or fc != f"Some({EMPTY_CONSTANTS})":
        raise ValueError("unsupported function constants")
    if not attachments.startswith("[") or not attachments.endswith("]"):
        raise ValueError("invalid color state")
    pipeline = {
        "vertex_function": vs[6:], "fragment_function": fs[6:],
        "input_primitive_topology": "Triangle" if match[4] == "3" else "Unspecified",
        "raster_sample_count": int(match[3]),
        "color_attachments": colors(attachments[1:-1], json.loads(match[1])),
    }
    if match[2] == "253":
        pipeline["stencil_attachment_pixel_format"] = "Stencil8"
    if match[5].startswith("vd 1"):
        pipeline["vertex_descriptor"] = packed_vertex(layout)
    elif layout != "None":
        raise ValueError("unexpected vertex layout")
    return "render", pipeline


def air(data, stage, name):
    """Only accept the one-entry MTLB wire format with a single AIR module."""
    size, table = unpack_from("<QQ", data, 16)
    offset, length = unpack_from("<QQ", data, 72)
    encoded = name.encode() + b"\0"
    if not name or len(encoded) > 65535 or "\0" in name:
        raise ValueError("invalid function name")
    tags = b"NAME" + len(encoded).to_bytes(2, "little") + encoded + b"TYPE\1\0"
    tags += bytes([("vertex", "fragment", "compute").index(stage)])
    if (data[:4] != b"MTLB" or size != len(data) or table != 88 or
            data[88:92] != b"\1\0\0\0" or not data.startswith(tags, 96) or
            offset + length != size or data[offset:offset + 4] != b"\xde\xc0\x17\x0b"):
        raise ValueError(f"invalid {stage} library for {name}")
    return data[offset:]


def tool(directory, *args):
    result = subprocess.run(["x86sim", "tool", *args], cwd=directory, capture_output=True, text=True)
    if result.returncode:
        raise ValueError((result.stderr or result.stdout).strip() or f"{args[0]} failed")


# The private importer supports just these captured library pairs and layouts.
RUNTIME = {
    "Xc": ("Vfx", "BGRA8Unorm", "f5a95840b69d24b64a246f6dfe89ba673055bc005c803fe3843fd5ce91a6b27d"),
    "fca15dheba4": ("plane__vertex", "RGBA16Float", "41115c63d332c19db42878364b1ea57adac7d911e286efd6c81e2f09182d6c56"),
    "fca16feba4": ("plane__vertex", "BGRA8Unorm", "1b78692f81d90c33a5b3886e0e6f36cb094b6aa776daee0c7b9a3466a0752952"),
}
VERTEX = {
    "Vfx": "f085abc8e40a05ff0c0af570c2a62127d2346947f44c16aecfcea9f772936c7b",
    "plane__vertex": "5a6cf9d9a27dca56b88b6f2826fc7569cb05758a5f8c1d2824aeab5be72232d3",
}


def runtime_pair(pipeline, stages):
    fragment = pipeline.get("fragment_function")
    if fragment not in RUNTIME or pipeline["raster_sample_count"] != 1:
        return None
    vertex, color, digest = RUNTIME[fragment]
    vfx = vertex == "Vfx"
    if (pipeline["vertex_function"] != vertex or stages["vertex"]["library_sha256"] != VERTEX[vertex]
            or stages["fragment"]["library_sha256"] != digest
            or stages["fragment"]["layout"]["pixel_release_mask"] != "0x2f3"
            or stages["vertex"]["layout"]["vertex_output_words"] != (8 if vfx else 4)
            or "blocked" in stages["fragment"] or (vfx and "blocked" in stages["vertex"])
            or ("vertex_descriptor" in pipeline) != vfx
            or ("stencil_attachment_pixel_format" in pipeline) == vfx):
        return None
    wanted = [(color, "All")] if vfx else [(color, "All"), ("RG16Float", "None")]
    actual = pipeline["color_attachments"]
    if [(a["pixel_format"], a["write_mask"]) for a in actual] != wanted:
        return None
    defaults = [False, "One", "Zero", "Add", "One", "Zero", "Add"]
    if any([a[k] for k in COLOR_FIELDS[1:-1]] != defaults for a in actual):
        return None
    return "vfx" if vfx else fragment


def stage_image(data, chip, stage, bindings, program, main):
    """Retain every callable at the compiler's offsets, including Xgc's helper."""
    obj = section(data, CHIPS[chip], 13, f"__{stage}".encode())[0]
    image = section(obj, CHIPS[chip], 1, b"__text")[0]
    entry = bindings["main_offset_bytes"]
    if (entry < len(program) or image[:len(program)] != program
            or image[entry:entry + len(main)] != main):
        raise ValueError("inconsistent constant program or main entry")
    return image


def compiler_pipeline(pipeline):
    # The JSON reader accepts a single enum. Both physical channels of RG16Float
    # are enabled by All. Retain the exact Metal mask for the wire and driver.
    if "color_attachments" not in pipeline:
        return pipeline
    targets = [dict(a, write_mask="All") if a["write_mask"] == "RG" else a
               for a in pipeline["color_attachments"]]
    return dict(pipeline, color_attachments=targets)


def compile_one(path, chip, out, row):
    kind, pipeline = descriptor(path)
    script = {"pipelines": {f"{kind}_pipelines": [compiler_pipeline(pipeline)]}}
    (out / "pipeline.mtlp-json").write_text(json.dumps(script, indent=2) + "\n")
    stages = ("compute",) if kind == "compute" else ("vertex", "fragment")
    row["stages"] = {}
    for stage in stages:
        name = pipeline[f"{stage}_function"]
        suffix = {"vertex": "vert", "fragment": "frag", "compute": "compute"}[stage]
        data = path.with_name(f"{path.stem}-{suffix}.metallib").read_bytes()
        (out / f"{stage}.air").write_bytes(air(data, stage, name))
        row["stages"][stage] = {"function": name, "library_sha256": hashlib.sha256(data).hexdigest()}
    tool(out, "metallib", *(f"{s}.air" for s in stages), "-o", "pipeline.metallib")
    row["linked"] = True
    tool(out, "applegpu-nt", "-arch", f"applegpu_{chip}", "-platform_version", "macos", "27.3", "27.3",
         "-N", "pipeline.mtlp-json", "pipeline.metallib", "-o", "pipeline.gpubin")
    data = (out / "pipeline.gpubin").read_bytes()
    row["compiled"] = True
    for stage, info in row["stages"].items():
        prefix = f"{chip}.{stage}"
        code = extract(data, chip, stage)
        program = extract(data, chip, stage, constant_program=True)
        (out / f"{prefix}.agx").write_bytes(code)
        (out / f"{prefix}.pre").write_bytes(program)
        info.update(main_bytes=len(code), constant_bytes=len(program), sha256=hashlib.sha256(code).hexdigest())
        metadata = {}
        for key in METADATA:
            if key != "GPU_METADATA_2" or stage == "fragment":
                metadata[key] = extract(data, chip, stage, key)
                (out / f"{prefix}.{key}").write_bytes(metadata[key])
        info["bindings"] = decode(metadata["GPU_METADATA"], metadata["GPU_LD_MD"], stage, info["function"])
        info["layout"] = launch_layout(metadata, stage, pipeline)
        image = stage_image(data, chip, stage, info["bindings"], program, code)
        (out / f"{prefix}.text").write_bytes(image)
        info.update(text_bytes=len(image), text_sha256=hashlib.sha256(image).hexdigest(),
                    auxiliary_bytes=len(image) - len(program) - len(code))
        try:
            extract(data, chip, stage, standalone=True)
        except ValueError as exc:
            info["blocked"] = str(exc)
    row["standalone"] = all("blocked" not in s for s in row["stages"].values())
    # Never concatenate a preamble and main across an intervening helper.
    if any(s["auxiliary_bytes"] for s in row["stages"].values()):
        return None
    return runtime_pair(pipeline, row["stages"])


def export_pair(directory, chip, pair, capture, stages):
    """Borealis expects the plane's VS constant program before main."""
    for stage in ("vertex", "fragment"):
        source = directory / f"{chip}.{stage}.agx"
        data = source.read_bytes()
        if stage == "vertex" and pair != "vfx":
            data = source.with_suffix(".pre").read_bytes() + data
        target = directory.parent / f"{chip}-{pair}.{stage}.agx"
        if target.exists() and target.read_bytes() != data:
            raise ValueError(f"conflicting runtime exports for {pair}")
        target.write_bytes(data)
        # Only use fixed filenames from the audited runtime list.
        name = stages[stage]["function"]
        if name not in RUNTIME and name not in VERTEX:
            raise ValueError("unknown selftest input")
        inputs = directory.parent / "inputs"
        inputs.mkdir(mode=0o700, exist_ok=True)
        original = capture.with_name(f"{capture.stem}-{stage[:4]}.metallib").read_bytes()
        if hashlib.sha256(original).hexdigest() != stages[stage]["library_sha256"]:
            raise ValueError("library changed during compilation")
        (inputs / f"{name}.metallib").write_bytes(original)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("chip", choices=CHIPS)
    parser.add_argument("capture", type=Path)
    parser.add_argument("output", type=Path, help="new directory for this chip")
    parser.add_argument("--runtime", action="store_true",
                        help="export pairs and fail if any captured pipeline lacks a native import")
    parser.add_argument("--mesa", type=Path,
                        help="check pixel releases and relocate Xgc calls with the Borealis instruction tables")
    args = parser.parse_args()
    paths = sorted(p for p in args.capture.glob("*.txt") if re.fullmatch("[0-9a-fA-F]+", p.stem))
    if not paths or args.output.exists():
        parser.error("expected captured pipelines and a new output directory")
    args.output.mkdir(mode=0o700)
    rows = []
    start = time.monotonic()
    for path in paths:
        row = {"id": path.stem, "linked": False, "compiled": False, "standalone": False}
        try:
            with tempfile.TemporaryDirectory(dir=args.output) as tmp:
                pair = compile_one(path, args.chip, Path(tmp), row)
                fs = row["stages"].get("fragment")
                if args.mesa and fs:
                    main = (Path(tmp) / f"{args.chip}.fragment.agx").read_bytes()
                    layout = fs["layout"]
                    layout["loader_pixrel_hex"] = pixel_loader(args.chip, main, layout, args.mesa).hex()
                if args.mesa and fs and fs["function"] == "Xgc" and fs["auxiliary_bytes"]:
                    body = relocate(args.chip, Path(tmp) / f"{args.chip}.fragment.text", args.mesa)
                    (Path(tmp) / f"{args.chip}.fragment.body").write_bytes(body)
                    fs.update(body_bytes=len(body), body_sha256=hashlib.sha256(body).hexdigest())
                directory = Path(tmp).rename(args.output / path.stem)
            if args.runtime and pair:
                export_pair(directory, args.chip, pair, path, row["stages"])
                row["runtime"] = pair
        except (ValueError, OSError, StructError, ImportError) as exc:
            row["error"] = str(exc)
        rows.append(row)
    counts = {key: sum(r[key] for r in rows) for key in ("linked", "compiled", "standalone")}
    report = dict(chip=args.chip, total=len(rows), **counts, seconds=time.monotonic() - start)
    if args.runtime:
        report["exported"] = sum("runtime" in row for row in rows)
        report["unavailable"] = [row["id"] for row in rows if "runtime" not in row]
    print(json.dumps(report))
    report["pipelines"] = rows
    (args.output / "report.json").write_text(json.dumps(report, indent=2) + "\n")
    if args.runtime and report["unavailable"]:
        return 1
    return int(any("error" in r for r in rows))


if __name__ == "__main__":
    raise SystemExit(main())
