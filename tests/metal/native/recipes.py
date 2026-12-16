#!/usr/bin/env python3
"""Build matching private runtime and driver tables from an inspected capture.

The input is the local batch.py --mesa output for one chip. Only metadata,
hashes and layout choices go into the generated tables. Stage binaries remain
in the chip-specific sidecar directory. Both builds must use the same tables.
"""
import argparse
import ctypes
from hashlib import sha256
import json
from pathlib import Path
import struct

from batch import compiler_pipeline, descriptor
from bindings import Table
from extract import CHIPS, check_preamble

FORMATS = {
    "BGRA8Unorm": "B8G8R8A8_UNORM",
    "RGBA16Float": "R16G16B16A16_FLOAT",
    "RG16Float": "R16G16_FLOAT",
    "R8Unorm": "R8_UNORM",
    "R16Float": "R16_FLOAT",
    "RGB10A2Unorm": "R10G10B10A2_UNORM",
}
SLOTS = {"vertex": 0, "fragment": 1}


def blake3(data):
    # libblake3's public streaming API, with space for the 54-level CV stack.
    lib = ctypes.CDLL("libblake3.so")
    state = ctypes.create_string_buffer(4096)
    digest = ctypes.create_string_buffer(32)
    lib.blake3_hasher_init(state)
    lib.blake3_hasher_update(state, data, ctypes.c_size_t(len(data)))
    lib.blake3_hasher_finalize(state, digest, ctypes.c_size_t(32))
    return digest.raw.hex()


def rust_bytes(digest):
    return "[" + ",".join(map(str, bytes.fromhex(digest))) + "]"


def initializer(values):
    return "{" + ", ".join(f".{k} = {v}" for k, v in values.items()) + "}"


def sequence(values):
    return "{" + ", ".join(map(str, values)) + "}" if values else "{0}"


def stage(directory, chip, name, info, first, resource_first, remap, mesa, pipeline):
    prefix = directory / f"{chip}.{name}.text"
    data = prefix.read_bytes()
    if sha256(data).hexdigest() != info["text_sha256"]:
        raise ValueError("shader image changed")
    b = info["bindings"]
    pre = data[:info["constant_bytes"]]
    if info["auxiliary_bytes"]:
        body = prefix.with_suffix(".body").read_bytes()
        if sha256(body).hexdigest() != info["body_sha256"]:
            raise ValueError("relocated shader changed")
    else:
        body = data[b["main_offset_bytes"]:]
        if sha256(body).hexdigest() != info["sha256"]:
            raise ValueError("entry point changed")
    if name == "fragment":
        from tiles import relocate_tiles
        body = relocate_tiles(chip, body, pipeline, mesa)
    if name == "vertex" and remap:
        from linkage import relocate_vertex
        body = relocate_vertex(chip, body, remap, mesa)
    try:
        check_preamble(chip, name, pre)
        pre = b""
    except ValueError:
        pass
    pre_size = len(pre)
    while pre_size and pre[pre_size - 2:pre_size] == b"\x06\x00":
        pre_size -= 2
    if pre_size and pre[pre_size - 4:pre_size] != b"\x0e\x00\x00\x00":
        raise ValueError("unterminated constant program")
    image = pre + body
    pointers = b["pointers"]
    ranges = b["ranges"]
    slots = sorted({e["slot"] for e in pointers + ranges
                    if "slot" in e and e["slot"] < 31})
    if first + len(slots) > 16 or len(pointers) > 16 or len(ranges) > 12:
        raise ValueError("layout exceeds private binding limits")
    def binding(slot):
        if slot in (49, 53) or (slot == 45 and name == "vertex"):
            return slot
        if slot not in slots:
            raise ValueError(f"unsupported {name} binding slot {slot}")
        return first + slots.index(slot)

    base = pointers[0]["start_halfs"] if pointers else 0
    addresses = []
    for e in pointers:
        delta = e["start_halfs"] - base
        if delta % 4 or delta // 4 >= 16 or delta // 4 < len(addresses) or e["flags"]:
            raise ValueError("unexpected graphics pointer")
        addresses.extend([255] * (delta // 4 - len(addresses)))
        addresses.append(binding(e["slot"]))
    loads = []
    for r in ranges:
        op = dict(start=r["start_halfs"], count=r["size_halfs"])
        if "literal_hex" in r:
            value = bytes.fromhex(r["literal_hex"])
            if len(value) > 128 or len(value) != 2 * op["count"]:
                raise ValueError("unexpected literal size")
            op.update(binding=255, literal=sequence(value))
        elif r["slot"] == 45 and name == "vertex" and r["size_halfs"] == 2 and not r["offset_bytes"]:
            op.update(binding=45)
        else:
            op.update(binding=binding(r["slot"]), offset=r["offset_bytes"])
        loads.append(initializer(op))
    textures = int(b["texture_read_mask"], 16)
    samplers = int(b["sampler_mask"], 16)
    if textures >> 32 or samplers >> 16 or int(b["texture_write_mask"], 16):
        raise ValueError("unsupported graphics resources")
    ld = Table(prefix.with_suffix(".GPU_LD_MD").read_bytes()).table(0)
    constants = [f"UINT64_C({struct.unpack_from('<Q', ld.data, pos)[0]:#x})" for pos in ld.vector(4, 8)]
    live = b["constant_live_in_halfs"]
    if len(constants) > 16 or any(x >= 64 for x in live) or (live and not pre_size):
        raise ValueError("unexpected constant input")
    spec = dict(digest=json.dumps(blake3(image)), size=len(image), entry=len(pre), pre_size=pre_size,
                uniforms=b["uniform_halfs"], live=f"UINT64_C({sum(1 << i for i in live):#x})",
                ptr_base=base, ptr_count=len(addresses), pointers=sequence(addresses),
                load_count=len(loads), loads=sequence(loads) if loads else "{{0}}",
                textures=textures, samplers=samplers, first=resource_first,
                constant_count=len(constants), constants=sequence(constants))
    return spec, image, slots, (textures, samplers)


def generate(chip, root, capture, selected, out, mesa=None, *, dynamic=False):
    from linkage import linkage
    report = json.loads((root / "report.json").read_text())
    if report["chip"] != chip:
        raise ValueError("chip mismatch")
    c, rust, links = [], [], []
    for row in report["pipelines"]:
        ident = row["id"]
        if ident not in selected:
            continue
        directory = root / ident
        kind, pipeline = descriptor(capture / f"{ident}.txt")
        saved = json.loads((directory / "pipeline.mtlp-json").read_text())
        if kind != "render" or saved["pipelines"]["render_pipelines"] != [compiler_pipeline(pipeline)]:
            raise ValueError("pipeline changed")
        linkage_info = linkage(directory, chip)
        slots, resources, stages = [], [], []
        specs, images = [], []
        for name, key in (("vertex", "vs"), ("fragment", "fs")):
            info = row["stages"][name]
            if sha256((capture / f"{ident}-{name[:4]}.metallib").read_bytes()).hexdigest() != info["library_sha256"]:
                raise ValueError("input library changed")
            spec, image, bindings, masks = stage(directory, chip, name, info, len(slots),
                                                sum(x.bit_count() + y.bit_count() for x, y in resources),
                                                linkage_info["remap"], mesa, pipeline)
            for field in ("gprs", "staging", "pre_gprs", "pre_staging", "scratch", "pre_scratch"):
                spec[field] = int(linkage_info[key].get(field, 0))
            stages.append(initializer(spec))
            resources.append(masks)
            slots.extend((SLOTS[name], i) for i in bindings)
            specs.append(spec)
            images.append(image)
            if not dynamic:
                (out / f"{chip}-p{ident}.{name}.agx").write_bytes(image)
        fs = row["stages"]["fragment"]
        targets = pipeline["color_attachments"]
        formats = ["PIPE_FORMAT_" + FORMATS[a["pixel_format"]] for a in targets]
        masks = [{"All": 15, "Red": 1, "Green": 2, "RG": 3, "None": 0}[a["write_mask"]] for a in targets]
        if len(formats) > 2 or not any(masks):
            raise ValueError("unexpected attachment layout")
        size = sum({"BGRA8Unorm":4,"RGBA16Float":8,"RG16Float":4,"R8Unorm":1,"R16Float":2,"RGB10A2Unorm":4}[a["pixel_format"]] for a in targets)
        samples = pipeline["raster_sample_count"]
        release = int(fs["layout"]["pixel_release_mask"], 16)
        if release not in (0x2f3, 0x2f2, 0x2cf, 0x2f0, 0x2c3) or "loader_pixrel_hex" not in fs["layout"]:
            raise ValueError("unsupported pixel protocol")
        if dynamic:
            from dynamic import encode
            from linkage import linkage_blob
            abi = encode(specs, formats, masks, samples, len(slots), fs["layout"]["color_classes"],
                         release, int("vertex_descriptor" in pipeline))
            linkage_data = linkage_blob(directory, chip)
            driver = chip.encode("ascii") + struct.pack("<I", len(abi)) + abi + linkage_data
            request = bytearray()
            for suffix in (".txt", ".state", "-vert.metallib", "-frag.metallib"):
                data = (capture / f"{ident}{suffix}").read_bytes()
                request += struct.pack("<I", len(data)) + data
            payload = bytearray(b"AGX1" + sha256(request).digest())
            for textures, samplers in resources:
                payload += struct.pack("<II", textures, samplers)
            payload += bytes([size, len(slots)])
            for table, index in slots:
                payload += bytes([table, index])
            for part in [driver, *images]:
                payload += struct.pack("<I", len(part)) + part
            return bytes(payload)
        c.append(initializer(dict(stages=sequence(stages), formats=sequence(formats),
                                  masks=sequence(masks), samples=samples, buffers=len(slots),
                                  classes=fs["layout"]["color_classes"], release=hex(release),
                                  packed=int("vertex_descriptor" in pipeline))))
        links.append("case " + str(len(c)) + ": { if (fs) {\n" + linkage_info["fs_init"] +
                     "\n} else {\n" + linkage_info["vs_init"] + "\n} break; }")
        state = (capture / f"{ident}.state").read_text().splitlines()
        vs_hash, fs_hash = [rust_bytes(row["stages"][s]["library_sha256"]) for s in SLOTS]
        rust.append("Recipe {" + f'suffix:"p{ident}", vs:{vs_hash}, fs:{fs_hash}, '
                    + f'vs_name:{json.dumps(pipeline["vertex_function"])}, fs_name:{json.dumps(pipeline["fragment_function"])}, '
                    + f'colors:{json.dumps(state[0])}, layout:{json.dumps(state[1])}, samples:{samples}, '
                    + f'stencil:{str("stencil_attachment_pixel_format" in pipeline).lower()}, '
                    + f'triangle:{str(pipeline["input_primitive_topology"] == "Triangle").lower()}, '
                    + f'buffers:&{slots!r}, masks:{resources!r}, bytes:{size}' + "}")
    if len(c) != len(selected):
        raise ValueError("requested pipeline missing")
    (out / "recipes.rs").write_text("&[\n" + ",\n".join(rust) + "\n]\n")
    (out / "hk_isim_generated.h").write_text(
        f"#define ISIM_CHIP AGX_CHIP_{chip.upper()}\n"
        "static const struct isim_recipe recipes[] = {\n" + ",\n".join(c) +
        "\n};\nstatic void isim_linkage(struct hk_shader *s, unsigned id, bool fs) {\nswitch (id) {\n" +
        "\n".join(links) + '\ndefault: UNREACHABLE("invalid native recipe");\n}\n}\n')


def dynamic_pair(chip, compiled_root, capture_root, ident, mesa):
    return generate(chip, compiled_root, capture_root, {ident}, None, mesa, dynamic=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("chip", choices=CHIPS)
    parser.add_argument("compiled", type=Path)
    parser.add_argument("capture", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("ids", nargs="+")
    parser.add_argument("--mesa", type=Path, help="Borealis source for mixed-interpolation UVSW relocation")
    args = parser.parse_args()
    args.output.mkdir(mode=0o700, parents=True, exist_ok=True)
    generate(args.chip, args.compiled, args.capture, set(args.ids), args.output, args.mesa)
