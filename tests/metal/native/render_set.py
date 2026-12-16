#!/usr/bin/env python3
"""Encode local Home captures for the mtlvk native wire creation test."""
import argparse
from pathlib import Path
from struct import pack

from batch import descriptor

PIXEL = {"BGRA8Unorm": 80, "RGBA16Float": 115, "RG16Float": 65,
         "R8Unorm": 10, "R16Float": 25, "RGB10A2Unorm": 90}
BLEND = {"Zero": 0, "One": 1, "OneMinusSourceColor": 3, "SourceAlpha": 4,
         "OneMinusSourceAlpha": 5, "DestinationColor": 6, "DestinationAlpha": 8}
MASK = {"All": 15, "Red": 8, "Green": 4, "RG": 12, "None": 0}


def record(data):
    return pack("<I", len(data)) + data


def render(path, base):
    kind, p = descriptor(path)
    if kind != "render":
        raise ValueError("expected render descriptor")
    result = bytearray()
    for i, stage in enumerate(("vertex", "fragment")):
        lib = (path.parent / f"{path.stem}-{stage[:4]}.metallib").read_bytes()
        name = p[f"{stage}_function"].encode()
        result += record(pack("<QQ", base + i, len(lib)) + lib)
        result += record(pack("<QQII", base + 2 + i, base + i, len(name), 0) + name)
    desc = bytearray(pack("<QQQ", int(path.stem, 16), base + 2, base + 3))
    for a in p["color_attachments"]:
        if any(a[k + "_blend_operation"] != "Add" for k in ("rgb", "alpha")):
            raise ValueError("unsupported blend operation")
        desc += pack("<10I", PIXEL[a["pixel_format"]], a["blending_enabled"],
                     BLEND[a["source_rgb_blend_factor"]], BLEND[a["destination_rgb_blend_factor"]], 0,
                     BLEND[a["source_alpha_blend_factor"]], BLEND[a["destination_alpha_blend_factor"]], 0,
                     MASK[a["write_mask"]], 0)
    desc += bytes(40 * (8 - len(p["color_attachments"])))
    vd = int("vertex_descriptor" in p)
    desc += pack("<10I", 0, 253 if "stencil_attachment_pixel_format" in p else 0,
                 p["raster_sample_count"], 0, 0, 1,
                 3 if p["input_primitive_topology"] == "Triangle" else 0, vd, vd, 4 * vd)
    if vd:
        desc += pack("<4I", 1, 48, 1, 1)
        for i, (fmt, off) in enumerate(((31, 0), (29, 16), (29, 24), (27, 32))):
            desc += pack("<4I", i, fmt, off, 1)
    return result + record(desc)


def encode(root):
    paths = sorted(root.glob("*.state"), key=lambda p: int(p.stem, 16))
    if not paths or len(paths) > 4096 or int(paths[-1].stem, 16) >= 2**32:
        raise ValueError("invalid render capture")
    return pack("<I", len(paths)) + b"".join(
        render(path.with_suffix(".txt"), 2**32 + 4 * i) for i, path in enumerate(paths))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("capture", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    args.output.write_bytes(encode(args.capture))
