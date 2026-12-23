#!/usr/bin/env python3
"""Compile a local mtlvk capture for one GPU and report standalone eligibility.

Each hex ID has a .txt descriptor and a single-function .metallib per stage.
Render pipelines also require the complete .state dump. Preserve the linked
GPU binary, including outlined functions, even for unsupported preambles.
The report measures offline compilation only. Binding and executing shaders
requires a compatible driver ABI. Keep the generated files private.
"""
import argparse
import errno
import hashlib
import json
from pathlib import Path
import re
from struct import error as StructError, unpack_from
import subprocess
import tempfile
import time

from bindings import Table, decode, launch_layout
import compute
import ftab
import tensor
import dylib
import runtimelib
from extract import CHIPS, METADATA, extract, isa_of, section
from relocate import pixel_loader, pixel_scan, relocate
from metalenum import (BLENDFACTOR, BLENDOPERATION, PIXELFORMAT, PRIMITIVETOPOLOGYCLASS,
                       VERTEXFORMAT, VERTEXSTEPFUNCTION)

EMPTY_CONSTANTS = "FunctionConstantValues { by_index: {}, by_name: {} }"
COLOR_FIELDS = (
    "pixel_format blending_enabled source_rgb_blend_factor destination_rgb_blend_factor "
    "rgb_blend_operation source_alpha_blend_factor destination_alpha_blend_factor "
    "alpha_blend_operation write_mask"
).split()
BLEND_FIELDS = COLOR_FIELDS[2:8]
# MTLColorWriteMask bits as Metal defines them. Apple's compiler takes the raw byte.
WRITE_BITS = {"Red": 8, "Green": 4, "Blue": 2, "Alpha": 1, "All": 15, "None": 0}
HEADER = re.compile(r"colors (\[.*\]) depth (\d+) stencil (\d+) samples (\d+) topo (\d+) "
                    r"vd ([01]) layouts (\d+) attrs (\d+)(?: a2c ([01]) a2o ([01]) raster ([01]))?"
                    r"(?: tess (\d) (\d) (\d) (\d+) (\d) (\d) (\d))?"
                    r"(?: view ([1-8]) layered ([01]))?")
# The tessellation suffix mtlvk appends to a render header when any MTLRenderPipelineDescriptor
# tessellation field differs from Metal's defaults: partition, factor step, factor format, maximum
# factor, winding, control-point index type and factor scale enable, as Metal enum values
# (mesh_tess.md). Apple's compiler takes them as pipeline-script keys.
TESS_PARTITION = ("Pow2", "Integer", "FractionalOdd", "FractionalEven")
TESS_STEP = ("Constant", "PerPatch", "PerInstance", "PerPatchAndPerInstance")
TESS_FORMAT = ("Half",)
TESS_WINDING = ("Clockwise", "CounterClockwise")
TESS_INDEX = ("None", "UInt16", "UInt32")
TESS_DEFAULTS = (0, 0, 0, 16, 0, 0, 0)
# What the machine lacked, room on the disk first of all: no pipeline is refused for it.
MACHINE = (errno.ENOSPC, errno.EDQUOT, errno.EIO, errno.ENOMEM, errno.EMFILE, errno.ENFILE, errno.EAGAIN)


def tessellation(values):
    """Pipeline-script keys for the seven integers of a header tess suffix."""
    v = tuple(int(x) for x in values)
    partition, step, fmt, factor, winding, index, scale = v
    if (partition >= len(TESS_PARTITION) or step >= len(TESS_STEP) or fmt >= len(TESS_FORMAT)
            or not 1 <= factor <= 64 or winding >= len(TESS_WINDING) or index >= len(TESS_INDEX)
            or scale > 1 or v == TESS_DEFAULTS):
        raise ValueError("unsupported tessellation state")
    return {"max_tessellation_factor": factor,
            "tessellation_partition_mode": TESS_PARTITION[partition],
            "tessellation_factor_step_function": TESS_STEP[step],
            "tessellation_output_winding_order": TESS_WINDING[winding],
            "tessellation_control_point_index_type": TESS_INDEX[index],
            "tessellation_factor_format": TESS_FORMAT[fmt],
            "tessellation_factor_scale_enabled": bool(scale)}
PIXEL_BY_VALUE = {v: m for v, m in PIXELFORMAT.values()}
# mtlvk writes each render stage's FunctionConstantValues with Rust's Debug: maps
# from index or name to FunctionConstantValue { ty: <MTLDataType variant>, bytes }.
FC_MAPS = re.compile(r"FunctionConstantValues \{ by_index: \{(.*)\}, by_name: \{(.*)\} \}")
FC_VALUE = r"FunctionConstantValue \{ ty: ([A-Za-z0-9]+), bytes: \[((?:\d{1,3}, )*\d{1,3})?\] \}"
FC_ENTRY = {"index": re.compile(r"(\d{1,5}): " + FC_VALUE),
            "name": re.compile(r'"([A-Za-z_][A-Za-z0-9_]{0,254})": ' + FC_VALUE)}
# The Debug names of the MTLDataType values a function constant can have.
FC_TYPES = {name.removeprefix("Constant"): raw for raw, (name, _, _) in compute.TYPES.items()}
TOPOLOGY_BY_VALUE = {v: m for v, m in PRIMITIVETOPOLOGYCLASS.values()}


def write_mask(text):
    """Decode the runtime's bitflags Debug form into the MTLColorWriteMask byte."""
    mask = 0
    for part in text.split(" | "):
        part = part.removeprefix("MTLColorWriteMask")
        if part not in WRITE_BITS:
            raise ValueError("invalid write mask")
        mask |= WRITE_BITS[part]
    return mask


def channels(attachment):
    """Physical channel mask (R=1, G=2, B=4, A=8) of a Metal write mask."""
    mask = attachment.get("write_mask", 0)
    return sum(1 << i for i, bit in enumerate((8, 4, 2, 1)) if mask & bit)


def _enum(table, name, what):
    if name not in table:
        raise ValueError(f"unknown {what} {name}")
    return table[name][1]


def colors(state, expected):
    """Match the complete eight-slot Rust dump to the concise format list.

    Returns Apple's attachment list up to the last present slot. Absent slots
    in between are Invalid. Each entry keeps the numeric Metal write mask.
    """
    if not isinstance(expected, list) or len(expected) > 8:
        raise ValueError("invalid attachment count")
    labels = dict(label.split(":", 1) for label in expected)
    result = []
    for index in range(8):
        if state.startswith("None"):
            state = state[4:]
            result.append(None)
        else:
            match = re.match(r"Some\(ColorAttachmentDescriptor \{ ([^{}]+) \}\)", state)
            if not match:
                raise ValueError("invalid color attachment")
            fields = match[1].split(", ")
            entry = dict(field.split(": ") for field in fields)
            if list(entry) != COLOR_FIELDS or len(fields) != len(entry):
                raise ValueError("invalid attachment fields")
            if entry["blending_enabled"] not in ("true", "false"):
                raise ValueError("invalid blend enable")
            blend = entry["blending_enabled"] == "true"
            if labels.pop(str(index), None) != entry["pixel_format"] + ("+blend" if blend else ""):
                raise ValueError("color descriptor mismatch")
            out = {"pixel_format": _enum(PIXELFORMAT, entry["pixel_format"], "pixel format"),
                   "write_mask": write_mask(entry["write_mask"]), "blending_enabled": blend}
            for key in BLEND_FIELDS:
                table = BLENDOPERATION if key.endswith("operation") else BLENDFACTOR
                out[key] = _enum(table, entry[key], key)
            result.append(out)
            state = state[match.end():]
        if index < 7:
            if not state.startswith(", "):
                raise ValueError("truncated attachment list")
            state = state[2:]
    if state or labels:
        raise ValueError("unexpected attachment")
    while result and result[-1] is None:
        result.pop()
    return [a or {"pixel_format": "Invalid"} for a in result]


def _braced(text, start):
    """Return the index just past the brace group opening at text[start]."""
    depth = 0
    for i in range(start, len(text)):
        depth += {"{": 1, "}": -1}.get(text[i], 0)
        if not depth:
            return i + 1
    raise ValueError("unbalanced descriptor")


def _entries(body, record):
    """Parse '{n: Record { k: v, ... }, ...}' into {n: {k: v}}."""
    if body == "{}":
        return {}
    items = {}
    pattern = re.compile(r"(\d+): " + record + r" \{ ([^{}]*) \}(?:, |\}$)")
    pos = 1
    while pos < len(body):
        match = pattern.match(body, pos)
        if not match:
            raise ValueError("invalid vertex descriptor entry")
        fields = dict(f.split(": ") for f in match[2].split(", "))
        if int(match[1]) in items:
            raise ValueError("duplicate vertex descriptor entry")
        items[int(match[1])] = fields
        pos = match.end()
    return items


def vertex_descriptor(state, layouts, attrs):
    """Translate the runtime's VertexDescriptor Debug dump to Apple's script form."""
    prefix, suffix = "Some(VertexDescriptor { layouts: ", " })"
    if not state.startswith(prefix) or not state.endswith(suffix):
        raise ValueError("invalid vertex descriptor")
    body = state[len(prefix):-len(suffix)]
    end = _braced(body, 0)
    if not body.startswith(", attributes: ", end):
        raise ValueError("invalid vertex descriptor")
    lay = _entries(body[:end], "VertexBufferLayoutDescriptor")
    att = _entries(body[end + len(", attributes: "):], "VertexAttributeDescriptor")
    if len(lay) != layouts or len(att) != attrs or any(k > 30 for k in lay) or any(k > 30 for k in att):
        raise ValueError("vertex descriptor counts disagree")
    # Apple's script lists layouts and attributes by position. Unused slots
    # are explicit defaults, exactly as MTLVertexDescriptor reports them.
    out_layouts = []
    for i in range(max(lay, default=-1) + 1):
        f = lay.get(i)
        if f is None:
            out_layouts.append({"stride": 0, "step_rate": 1, "step_function": "PerVertex"})
            continue
        stride = re.fullmatch(r"Some\((\d+)\)|None", f["stride"])
        if set(f) != {"stride", "step_function", "step_rate"} or not stride:
            raise ValueError("unsupported vertex buffer layout")
        # MTLBufferLayoutStrideDynamic: None, or the wire's u32 maximum from an older runtime. Apple's
        # script takes it as NSUIntegerMax (vertex.DYNAMIC); the program reads the bind's stride.
        stride = compute.DYNAMIC_STRIDE if stride[1] is None or int(stride[1]) == 0xFFFFFFFF else int(stride[1])
        out_layouts.append({"stride": stride, "step_rate": int(f["step_rate"]),
                            "step_function": _enum(VERTEXSTEPFUNCTION, f["step_function"], "step function")})
    out_attrs = []
    for i in range(max(att, default=-1) + 1):
        f = att.get(i)
        if f is None:
            out_attrs.append({"format": "Invalid", "offset": 0, "buffer_index": 0})
            continue
        if set(f) != {"format", "offset", "buffer_index"} or int(f["buffer_index"]) > 30:
            raise ValueError("unsupported vertex attribute")
        out_attrs.append({"format": _enum(VERTEXFORMAT, f["format"], "vertex format"),
                          "offset": int(f["offset"]), "buffer_index": int(f["buffer_index"])})
    return {"layouts": out_layouts, "attributes": out_attrs}


def compute_descriptor(path, lines):
    """A kernel descriptor. Function constants arrive as JSON in the .state record."""
    match = re.fullmatch(r"compute (\d{1,4}) multiple (?:true|false) stage_input (None|Some)(?: constants (.*))?",
                         lines[0])
    extra = [line.split(" ", 1)[0] for line in lines[2:]]
    if (not match or len(lines) not in (2, 3, 4) or not lines[1].startswith("compute: ") or not lines[1][9:]
            or extra not in ([], ["linked:"], ["private:"], ["linked:", "private:"])):
        raise ValueError("unsupported compute descriptor")
    pipeline = {"compute_function": lines[1][9:]}
    seen = set()
    for line in lines[2:]:
        # linked: MTLLinkedFunctions.functions (or MTL4 staticLinkingDescriptor.functionDescriptors),
        # private: privateFunctions (privateFunctionDescriptors), by name. Their libraries are the
        # kernel's or the request's bundle.
        names = line.split(" ")
        if (not 1 < len(names) <= ftab.MAX_FUNCTIONS + 1 or seen & set(names[1:])
                or len(set(names)) != len(names) or not all(compute.NAME.fullmatch(n) for n in names[1:])):
            raise ValueError("unsupported linked functions")
        seen |= set(names[1:])
        pipeline["linked_functions" if names[0] == "linked:" else "private_functions"] = names[1:]
    if not 0 <= int(match[1]) <= 1024:
        raise ValueError("invalid maximum threadgroup size")
    if int(match[1]):
        pipeline["max_total_threads"] = int(match[1])
    state = path.with_suffix(".state")
    stage_input = None
    if state.exists():
        constants = compute.specialization(state.read_text())
        if constants:
            pipeline["constants"] = constants
        stage_input = compute.stage_input(state.read_text())
    elif match[3] not in (None, EMPTY_CONSTANTS):
        raise ValueError("unsupported function constants")
    # The header names a stage input descriptor exactly when the state has one.
    if (match[2] == "Some") != (stage_input is not None):
        raise ValueError("unsupported compute descriptor")
    if stage_input:
        pipeline["stage_input"] = stage_input
    return "compute", pipeline


def descriptor(path):
    lines = path.read_text().splitlines()
    if lines and lines[0].startswith("compute "):
        return compute_descriptor(path, lines)
    linked = None
    if len(lines) == 4 and lines[3].startswith("frag_linked: "):
        # MTLRenderPipelineDescriptor.fragmentLinkedFunctions.functions, by
        # name. Their libraries follow the fragment's in its stage record.
        linked = lines.pop().split(" ")[1:]
        if (not 0 < len(linked) <= ftab.RENDER_MAX_FUNCTIONS or len(set(linked)) != len(linked)
                or not all(compute.NAME.fullmatch(n) for n in linked)):
            raise ValueError("unsupported fragment linked functions")
    if len(lines) not in (2, 3) or (linked and len(lines) != 3):
        raise ValueError("invalid render stage count")
    header, vs = lines[:2]
    fs = lines[2] if len(lines) == 3 else None
    match = HEADER.fullmatch(header)
    if not match or not vs.startswith("vert: ") or (fs is not None and not fs.startswith("frag: ")):
        raise ValueError("unsupported render descriptor")
    depth, stencil, samples, topo = (int(match[i]) for i in range(2, 6))
    attachments, layout, vc, fc = path.with_suffix(".state").read_text().splitlines()
    constants = {"vertex": stage_constants(vc)}
    if fs and fc.startswith("Some(") and fc.endswith(")"):
        constants["fragment"] = stage_constants(fc[5:-1])
    elif fs or fc != "None":
        raise ValueError("invalid function constants")
    if not attachments.startswith("[") or not attachments.endswith("]"):
        raise ValueError("invalid color state")
    if samples not in (1, 2, 4, 8) or topo not in TOPOLOGY_BY_VALUE:
        raise ValueError("unsupported raster state")
    pipeline = {
        "vertex_function": vs[6:],
        "input_primitive_topology": TOPOLOGY_BY_VALUE[topo],
        "raster_sample_count": samples,
        "color_attachments": colors(attachments[1:-1], json.loads(match[1])),
    }
    if fs:
        pipeline["fragment_function"] = fs[6:]
        if linked:
            pipeline["fragment_linked_functions"] = {"functions": linked}
    elif path.with_name(path.stem + "-frag.metallib").exists():
        raise ValueError("unexpected fragment library")
    for key, value in (("depth", depth), ("stencil", stencil)):
        if value:
            if value not in PIXEL_BY_VALUE:
                raise ValueError(f"unknown {key} format")
            pipeline[f"{key}_attachment_pixel_format"] = PIXEL_BY_VALUE[value]
    if match[9] is not None:
        a2c, a2o, raster = (match[i] == "1" for i in (9, 10, 11))
        if a2c:
            pipeline["alpha_to_coverage_enabled"] = True
        if a2o:
            pipeline["alpha_to_one_enabled"] = True
        if not raster:
            pipeline["rasterization_enabled"] = False
    if match[12] is not None:
        pipeline.update(tessellation(match.groups()[11:18]))
    if match[6] == "1":
        pipeline["vertex_descriptor"] = vertex_descriptor(layout, int(match[7]), int(match[8]))
    elif layout != "None" or match[7] != "0" or match[8] != "0":
        raise ValueError("unexpected vertex layout")
    if any(constants.values()):
        pipeline["function_constants"] = constants
    return "render", pipeline


def stage_constants(text):
    """One render stage's function constant values, in applegpu-nt's script form."""
    maps = FC_MAPS.fullmatch(text)
    if not maps:
        raise ValueError("invalid function constants")
    items = []
    for key, body in zip(FC_ENTRY, maps.groups()):
        pos = 0
        while pos < len(body):
            if pos and not body.startswith(", ", pos):
                raise ValueError("invalid function constants")
            entry = FC_ENTRY[key].match(body, pos + 2 if pos else 0)
            if not entry:
                raise ValueError("invalid function constants")
            if entry[2] not in FC_TYPES:
                raise ValueError("unsupported function constant type")
            raw = [int(b) for b in entry[3].split(", ")] if entry[3] else []
            if any(b > 255 for b in raw):
                raise ValueError("invalid function constants")
            ident = int(entry[1]) if key == "index" else entry[1]
            items.append({key: ident, "type": FC_TYPES[entry[2]], "value": bytes(raw).hex()})
            pos = entry.end()
    return compute.specialization(json.dumps({"constants": items}))


def render_script(pipeline, specialize):
    """Apple's render pipeline script, every stage specialized when asked.

    Apple's specializer only finds the first function of a library. The
    vertex function is the first module of pipeline.metallib; the fragment
    function compiles from fragment.metallib, its own path library. A stage
    without values is specialized with none, which leaves its constants
    undefined, as Metal does."""
    entry = {k: v for k, v in pipeline.items() if k != "function_constants"}
    script = {"pipelines": {"render_pipelines": [entry]}}
    if not specialize:
        return script
    constants = pipeline.get("function_constants", {})
    functions = []
    for stage, label in (("vertex", "V"), ("fragment", "F")):
        name = pipeline.get(f"{stage}_function")
        if name is None:
            continue
        special = compute.SPECIALIZED.format(name)
        functions.append({"label": label, "function": f"alias:FL#{name}" if stage == "fragment" else name,
                          "specialized_name": special, "constant_values": constants.get(stage, [])})
        entry[f"{stage}_function"] = f"alias:{label}#{special}"
    script["libraries"] = {"specialized_functions": functions}
    if "fragment_function" in pipeline:
        script["libraries"]["paths"] = [{"label": "FL", "path": "fragment.metallib"}]
    return script


def driver_values(path):
    """The optional "view K layered L" header suffix: driver words mtlvk varies per draw (vertex amplification
    replays and layered passes, modern-raster). They never reach Apple's pipeline script."""
    lines = path.read_text().splitlines()
    match = HEADER.fullmatch(lines[0]) if lines and not lines[0].startswith("compute ") else None
    if not match or match[19] is None:
        return None
    return {"view": int(match[19]), "layered": match[20] == "1"}


def driver_words(driver, vertex_library):
    """Fill driver constant 108 for this vertex program (see bindings.driver_word). The library is the
    one-entry MTLB of this function, so its AIR names exactly this function's built-in outputs."""
    layer = b"air.render_target_array_index" in vertex_library
    viewport = b"air.viewport_array_index" in vertex_library
    # Layer: AND mask, all ones keeps it in a layered pass, zero drops it otherwise. Viewport: shift, zero keeps it.
    # A program writing both reads the one word both ways. Outside a layered pass both want 0: the layer drops
    # (the target has one) and the viewport index stays (RealityKit's instanced viewports, flame f93). In a
    # layered pass the layer wants all ones and the viewport 0: no single word serves both, so that stays refused.
    if layer and viewport and driver["layered"]:
        raise ValueError("unverified driver constant 108: both [[render_target_array_index]] and "
                         "[[viewport_array_index]] written in a layered pass")
    value = (0xffffffff if driver["layered"] else 0) if layer else 0 if viewport else None
    return dict(driver, layer_viewport=value)


def air(data, stage, name, linked=False):
    """Only accept the one-entry MTLB wire format with a single AIR module.

    A library linked against dynamic libraries (`metal -l`, `linked`) keeps
    their names after its module."""
    size, table = unpack_from("<QQ", data, 16)
    offset, length = unpack_from("<QQ", data, 72)
    encoded = name.encode() + b"\0"
    if not name or len(encoded) > 65535 or "\0" in name:
        raise ValueError("invalid function name")
    tags = b"NAME" + len(encoded).to_bytes(2, "little") + encoded + b"TYPE\1\0"
    tags += bytes([("vertex", "fragment", "compute").index(stage)])
    if (data[:4] != b"MTLB" or size != len(data) or table != 88 or
            data[88:92] != b"\1\0\0\0" or not data.startswith(tags, 96) or
            not (offset + length == size or linked and offset + length < size)
            or data[offset:offset + 4] != b"\xde\xc0\x17\x0b"):
        raise ValueError(f"invalid {stage} library for {name}")
    return data[offset:offset + length]


def function_count(data):
    """The number of functions an MTLB library lists (0 if it is no MTLB)."""
    try:
        if data[:4] != b"MTLB":
            return 0
        return unpack_from("<I", data, unpack_from("<Q", data, 24)[0])[0]
    except StructError:
        return 0


def stage_air(data, stage, name):
    """A render stage's AIR module. The simulator sends each stage's function as a one-entry MTLB (air());
    a macOS application's library holds all of its functions, and function_air() takes the named one."""
    if function_count(data) > 1:
        return function_air(data, stage, name)
    return air(data, stage, name)


def alone(module, name):
    """Whether the AIR module holds the function NAME and nothing a linker has work with: its symbol table is one this
    reads, NAME is the only name it defines for others, and all it asks of others is Apple's built-ins (air.*)."""
    names = [(n, flags) for n, flags in module_symbols(module) or () if flags & FB_GLOBAL and not flags & FB_FORMAT]
    return ([n for n, flags in names if not flags & FB_UNDEFINED] == [name]
            and all(n.startswith("air.") for n, flags in names if flags & FB_UNDEFINED))


def whole_libraries(path, pipeline):
    """Whether Apple's compiler can take the libraries of the render request at ``path`` as the application sent them:
    each has one entry, its stage's function (air()), nothing after its module, and nothing else in it (alone()).
    Apple's linker would only wrap each module in such a library again, in a tool run for every pipeline. It has work
    to do with all others. A library lists one function and its module defines a [[visible]] one too that nothing
    calls: the compiler refuses that library, and takes the linker's. A function that is defined nowhere: the linker
    refuses it by name, the compiler only says that something is missing. Linked functions and dynamic libraries need
    the linker in any case."""
    if "fragment_linked_functions" in pipeline or path.with_name(f"{path.stem}-dylib.metallibs").exists():
        return False
    try:
        for stage in ("vertex", "fragment"):
            if f"{stage}_function" in pipeline:
                data = path.with_name(f"{path.stem}-{stage[:4]}.metallib").read_bytes()
                name = pipeline[f"{stage}_function"]
                if not alone(air(data, stage, name), name):
                    return False
    except (ValueError, StructError):
        return False
    return True


# MTLB TYPE of each function kind function_air() takes.
FUNCTION_TYPES = {"vertex": 0, "fragment": 1, "compute": 2, "extern": 3, "visible": 4, "intersection": 6}


def libraries(data, limit=64):
    """The MTLB libraries of a bundle: whole libraries back to back."""
    out, at = [], 0
    while at < len(data):
        if len(out) == limit or at + 24 > len(data) or data[at:at + 4] != b"MTLB":
            raise ValueError("invalid library bundle")
        size = unpack_from("<Q", data, at + 16)[0]
        if size < 88 or at + size > len(data):
            raise ValueError("invalid library bundle")
        out.append(data[at:at + size])
        at += size
    return out


def intersection_function(sources, name):
    """Whether a linked function is an [[intersection(...)]] function (MTLB type 6), whose leaf programs
    intersection.py lays out, rather than a visible one."""
    for data in sources:
        try:
            function_air(data, "intersection", name)
        except ValueError:
            continue
        return True
    return False


def find_air(sources, stage, name):
    """function_air() of the one library in sources that has the function."""
    found = []
    for data in sources:
        try:
            found.append(function_air(data, stage, name))
        except ValueError as exc:
            if not str(exc).startswith(f"no {stage} function"):
                raise
    if len(found) != 1:
        raise ValueError(f"{stage} function {name} is in {len(found)} libraries")
    return found[0]


def function_air(data, stage, name):
    """One function's own AIR module from an MTLB library of any number of functions."""
    if data[:4] != b"MTLB" or len(data) < 88 or unpack_from("<Q", data, 16)[0] != len(data):
        raise ValueError(f"invalid {stage} library")
    table, table_size = unpack_from("<QQ", data, 24)
    code, code_size = unpack_from("<QQ", data, 72)
    # The size of the function list excludes its leading count.
    if table + 4 + table_size > len(data) or code + code_size > len(data):
        raise ValueError(f"invalid {stage} library")
    pos, end = table + 4, table + 4 + table_size
    found = None
    for _ in range(unpack_from("<I", data, table)[0]):
        if pos + 4 > end:
            raise ValueError(f"invalid {stage} library")
        size = unpack_from("<I", data, pos)[0]
        if size < 8 or pos + size > end:
            raise ValueError(f"invalid {stage} library")
        tags, at = {}, pos + 4
        while True:
            tag = data[at:at + 4]
            at += 4
            if tag == b"ENDT" or at + 2 > pos + size:
                break
            length = unpack_from("<H", data, at)[0]
            tags[tag] = data[at + 2:at + 2 + length]
            at += 2 + length
        if tag != b"ENDT" or at > pos + size:
            raise ValueError(f"invalid {stage} library")
        if tags.get(b"NAME") == name.encode() + b"\0":
            if found:
                raise ValueError(f"duplicate {stage} function {name}")
            found = tags
        pos += size
    if (not found or found.get(b"TYPE") != bytes([FUNCTION_TYPES[stage]])
            or len(found.get(b"OFFT", b"")) != 24 or len(found.get(b"MDSZ", b"")) != 8):
        raise ValueError(f"no {stage} function {name} in its library")
    offset = code + unpack_from("<Q", found[b"OFFT"], 16)[0]
    length = unpack_from("<Q", found[b"MDSZ"])[0]
    if offset + length > code + code_size or data[offset:offset + 4] != b"\xde\xc0\x17\x0b":
        raise ValueError(f"invalid {stage} module for {name}")
    return data[offset:offset + length]


# LLVM's bitcode wrapper magic, the bitcode magic, and the ids of the top-level blocks that hold a module's symbol
# table and string table (llvm/Bitcode/LLVMBitCodes.h: SYMTAB_BLOCK_ID, STRTAB_BLOCK_ID).
WRAPPER, BITCODE = b"\xde\xc0\x17\x0b", b"BC\xc0\xde"
SYMTAB_BLOCK, STRTAB_BLOCK = 25, 23
# llvm/Object/IRSymtab.h: the storage::Header version this reads, the offset of its Symbols range, the size of one
# storage::Symbol (Name, IRName, ComdatIndex, Flags) and its flag bits.
IRSYMTAB_VERSION, IRSYMTAB_SYMBOLS, IRSYMTAB_SYMBOL = 3, 28, 24
FB_UNDEFINED, FB_WEAK, FB_COMMON, FB_GLOBAL, FB_FORMAT = 1 << 3, 1 << 4, 1 << 5, 1 << 10, 1 << 11


class _Bits:
    """A cursor over an LLVM bitstream: little-endian bit fields."""

    def __init__(self, data, start, end):
        self.data, self.pos, self.end = data, start * 8, end * 8

    def read(self, width):
        if self.pos + width > self.end:
            raise ValueError("bitcode past its end")
        at, bit = divmod(self.pos, 8)
        value = int.from_bytes(self.data[at:at + (bit + width + 7) // 8], "little") >> bit
        self.pos += width
        return value & ((1 << width) - 1)

    def vbr(self, width):
        value, shift = 0, 0
        while True:
            chunk = self.read(width)
            value |= (chunk & ((1 << (width - 1)) - 1)) << shift
            if not chunk >> (width - 1):
                return value
            shift += width - 1
            if shift > 64:
                raise ValueError("invalid bitcode number")

    def align32(self):
        self.pos = (self.pos + 31) & ~31


def _block_blob(bitcode, start, width, length):
    """The blob of the record LLVM writes alone in a STRTAB or SYMTAB block (an abbreviation of a literal code and
    a blob, then one record of it)."""
    bits, abbreviations = _Bits(bitcode, start, start + length), []
    while True:
        abbreviation = bits.read(width)
        if abbreviation in (0, 1):  # END_BLOCK or a nested block: no blob record
            raise ValueError("no blob record")
        if abbreviation == 2:  # DEFINE_ABBREV
            operands = []
            for _ in range(bits.vbr(5)):
                if bits.read(1):
                    operands.append(("literal", bits.vbr(8)))
                else:
                    encoding = bits.read(3)
                    operands.append((encoding, bits.vbr(5) if encoding in (1, 2) else None))
            abbreviations.append(operands)
            continue
        if abbreviation == 3:  # UNABBREV_RECORD
            bits.vbr(6)
            for _ in range(bits.vbr(6)):
                bits.vbr(6)
            continue
        if abbreviation - 4 >= len(abbreviations):
            raise ValueError("undefined bitcode abbreviation")
        operands = abbreviations[abbreviation - 4]
        for encoding, width_ in operands:
            if encoding == "literal":
                continue
            if encoding == 1:
                bits.read(width_)
            elif encoding == 2:
                bits.vbr(width_)
            elif encoding == 4:
                bits.read(6)
            elif encoding == 5:
                size = bits.vbr(6)
                bits.align32()
                at = bits.pos // 8
                if at + size > start + length:
                    raise ValueError("bitcode blob past its block")
                return bitcode[at:at + size]
            else:  # arrays: no STRTAB or SYMTAB abbreviation has one
                raise ValueError("unexpected bitcode operand")


def module_symbols(module):
    """The (name, FB_ flags) pairs of an AIR module's symbols, from the symbol table LLVM writes beside the module (its
    irsymtab: the SYMTAB block, whose names index the STRTAB block), or None for a module without one this reads."""
    try:
        if module[:4] == WRAPPER:
            offset, size = unpack_from("<II", module, 8)
            module = module[offset:offset + size]
        if module[:4] != BITCODE:
            return None
        bits, blocks = _Bits(module, 4, len(module)), {}
        while bits.end - bits.pos >= 32 and bits.read(2) == 1:  # top-level ENTER_SUBBLOCK
            block, width = bits.vbr(8), bits.vbr(4)
            bits.align32()
            length = bits.read(32) * 4
            if bits.pos // 8 + length > len(module):
                return None
            blocks.setdefault(block, (bits.pos // 8, width, length))
            bits.pos += length * 8
        if SYMTAB_BLOCK not in blocks or STRTAB_BLOCK not in blocks:
            return None
        symtab = _block_blob(module, *blocks[SYMTAB_BLOCK])
        strtab = _block_blob(module, *blocks[STRTAB_BLOCK])
        if unpack_from("<I", symtab)[0] != IRSYMTAB_VERSION:
            return None
        at, count = unpack_from("<II", symtab, IRSYMTAB_SYMBOLS)
        if at + count * IRSYMTAB_SYMBOL > len(symtab):
            return None
        symbols = []
        for i in range(count):
            offset, size, _, _, _, flags = unpack_from("<IIIIiI", symtab, at + i * IRSYMTAB_SYMBOL)
            if offset + size > len(strtab):
                return None
            symbols.append((strtab[offset:offset + size].decode(errors="surrogateescape"), flags))
        return symbols
    except (StructError, ValueError):
        return None


def defined_symbols(module):
    """The names an AIR module defines as strong global symbols, or None without a symbol table (module_symbols).
    LLVM's own bookkeeping (llvm.compiler.used, in every module of Apple's stitcher, is marked specific to the object
    format) is no name a linker resolves."""
    symbols = module_symbols(module)
    if symbols is None:
        return None
    return frozenset(name for name, flags in symbols if flags & FB_GLOBAL
                     and not flags & (FB_UNDEFINED | FB_WEAK | FB_COMMON | FB_FORMAT))


def linked_modules(link, linked):
    """The (name, AIR module) pairs of `linked` functions to link beside the `link` modules.

    Linked again, a function the link already defines is defined twice, and air-lld refuses it ("multiple
    symbols"). Two things put it there. The simulator's module of a function keeps every [[visible]] function of its
    source: mtlprobe's kernel and the visible function it links from the same library. And the simulator links a
    pipeline's functions into the caller's own module before it asks for the pipeline, whatever library they come
    from: a kernel that calls a stitched function defines it. So a linked function the link defines
    (defined_symbols) is left out, and of two linked modules that define the same function, the one with more of
    the functions asked for stays. find_air() has refused a name two libraries hold. Every module of the link needs
    a symbol table for that (else all of `linked` is linked)."""
    defined = set()
    for module in link:
        names = defined_symbols(module)
        if names is None:
            return list(linked)
        defined |= names
    wanted = {name for name, _ in linked} - defined
    symbols = [defined_symbols(module) or frozenset() for _, module in linked]
    kept = []
    for i in sorted(range(len(linked)), key=lambda i: (-len(symbols[i] & wanted), len(symbols[i] & defined))):
        if linked[i][0] in wanted:
            kept.append(i)
            wanted -= symbols[i] | {linked[i][0]}
    return [linked[i] for i in sorted(kept)]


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
    wanted = [(color, 15)] if vfx else [(color, 15), ("RG16Float", 0)]
    actual = pipeline["color_attachments"]
    if [(a["pixel_format"], a.get("write_mask")) for a in actual] != wanted:
        return None
    defaults = [False, "One", "Zero", "Add", "One", "Zero", "Add"]
    if any([a[k] for k in COLOR_FIELDS[1:-1]] != defaults for a in actual):
        return None
    return "vfx" if vfx else fragment


def stage_image(data, chip, stage, bindings, program, main):
    """Retain every callable at the compiler's offsets, including outlined helpers."""
    obj = section(data, CHIPS[chip], 13, f"__{stage}".encode())[0]
    image = section(obj, CHIPS[chip], 1, b"__text")[0]
    entry = bindings["main_offset_bytes"]
    if (entry < len(program) or image[:len(program)] != program
            or image[entry:entry + len(main)] != main):
        raise ValueError("inconsistent constant program or main entry")
    return image


def render_linked(chip, directory, info, mesa):
    """A fragment with linked functions (ftab.render_layout, render_context).
    Writes its image, {chip}.fragment.linked: the constant program, main, then
    every function. Returns what recipes.stage needs for record FUNCTIONS."""
    from relocate import isa
    data = (directory / "pipeline.gpubin").read_bytes()
    obj = ftab.stage_object(data, chip, "fragment")
    text, names, relocs = ftab.text_symbols(obj)
    b = info["bindings"]
    entry = info["constant_bytes"]
    if text != (directory / f"{chip}.fragment.text").read_bytes():
        raise ValueError("unexpected linked fragment image")
    if (int(b["texture_read_mask"], 16) or int(b["texture_write_mask"], 16) or int(b["sampler_mask"], 16)
            or any("image_heap_index" in r for r in b["ranges"])):
        raise ValueError("textures or samplers beside linked functions")
    image, functions, patches = ftab.render_layout(chip, text, names, relocs, mesa, info["fragment_linked"])
    arch = isa_of(chip)
    decoder, buckets = isa(mesa, arch)
    operands = ftab.uniform_fields(mesa, arch)
    tps = ftab.tps_inputs(b["constant_live_in_halfs"])
    main_reads = ftab.uniform_reads(image[entry:], decoder, buckets, operands)
    reads = ftab.uniform_reads(image[:entry], decoder, buckets, operands, tps) | main_reads
    indexed = ftab.indexed_words(image[:entry], decoder, buckets, tps)
    entries = [(p["kind"], p["slot"], p["relative_halfs"]) for p in b["pointers"]]
    tables = ftab.fragment_tables(data, info["function"])
    pointers, words = ftab.render_context(entries, b["table_start_halfs"], tables, reads, indexed, main_reads)
    if words:
        image = ftab.own_directories(image[:entry], decoder, buckets, ftab.operand_fields(mesa, arch), tps,
                                     words) + image[entry:]
    if not patches:
        image, patches = ftab.address_carrier(image, functions, decoder, buckets)
    stack = ftab.indirect_stack(obj, text, names, info["fragment_linked"], decoder, buckets,
                                (directory / f"{chip}.fragment.GPU_METADATA").read_bytes())
    (directory / f"{chip}.fragment.linked").write_bytes(image)
    return dict(image_bytes=len(image), image_sha256=hashlib.sha256(image).hexdigest(), tables=tables, stack=stack,
                function_pointers=dict(base=b["table_start_halfs"], bindings=pointers),
                functions=functions, patches=[[at, int(high), index, bits] for at, high, index, bits in patches])


def compiler_pipeline(pipeline):
    """Apple's pipeline script takes the descriptor as parsed: numeric write
    masks, Metal enum names and Invalid for absent attachments."""
    return pipeline


def dynamic_libraries(path, chip, out):
    """Compile the kernel request's dynamic libraries (dylib.bundle) for `chip`."""
    record = path.with_name(f"{path.stem}-dylib.metallibs")
    if not record.exists():
        return []
    libraries = []
    for i, data in enumerate(dylib.bundle(record.read_bytes())):
        (out / f"dylib{i}.metallib").write_bytes(data)
        tool(out, "applegpu-nt", "-arch", f"applegpu_{chip}", "-platform_version", "macos", "27.3",
             "27.3", f"dylib{i}.metallib", "-o", f"dylib{i}.gpubin")
        libraries.append(dylib.library((out / f"dylib{i}.gpubin").read_bytes(), chip))
    return libraries


def shared_name(pipeline):
    """A render pipeline whose vertex and fragment functions have one name:
    SPIRV-Cross names every entry point main0. As in Metal, the two come from
    two libraries; one module cannot define both (air-lld: "multiple
    symbols"), so the fragment function compiles from a library of its own
    (dylib_script)."""
    return "fragment_function" in pipeline and pipeline["fragment_function"] == pipeline.get("vertex_function")


def dylib_script(pipeline):
    """Apple's render pipeline script for stages that cannot share one
    library: the vertex library is pipeline.metallib and the fragment function
    compiles from fragment.metallib, its own path library. Stages linked
    against dynamic libraries each define their dynamic library table
    (air.dyld_lib_table); stages with one name (shared_name) would each
    define that symbol."""
    script = render_script(compiler_pipeline(pipeline), False)
    entry = script["pipelines"]["render_pipelines"][0]
    if "fragment_function" in entry:
        entry["fragment_function"] = "alias:FL#" + entry["fragment_function"]
        script["libraries"] = {"paths": [{"label": "FL", "path": "fragment.metallib"}]}
    return script


def names_libraries(data):
    """Whether a stage's one-entry library (air()) names dynamic libraries after its module."""
    size, (offset, length) = unpack_from("<Q", data, 16)[0], unpack_from("<QQ", data, 72)
    return offset + length < size


def name_libraries(path, out, stages):
    """Apple's compiler takes a vertex and a fragment library that name the same dynamic libraries, or none of either
    ("unexpected dynamic libraries"). Beside a function that calls some, one that was linked against none is linked
    against them here: it calls nothing of theirs, and stays as it is."""
    plain = [s for s in stages if not names_libraries((out / f"{s}.metallib").read_bytes())]
    if not plain or len(plain) == len(stages):
        return
    names = []
    for i, data in enumerate(dylib.bundle(path.with_name(f"{path.stem}-dylib.metallibs").read_bytes())):
        names.append(f"dylib{i}.metallib")
        (out / names[-1]).write_bytes(data)
    for stage in plain:
        library = out / f"{stage}.metallib"
        (out / f"{stage}.air").write_bytes(air(library.read_bytes(), stage, stages[stage]["function"]))
        library.unlink()
        tool(out, "metal", f"{stage}.air", *names, "-o", library.name)


def render_module(data, symbols):
    """One dynamic AIR module defining exactly the called exports (Mach-O adds an underscore)."""
    if data[10] != 2 or not symbols or any(not s.startswith(b"_") for s in symbols):
        raise ValueError("invalid dynamic render library or imports")
    names = {s[1:].decode() for s in symbols}
    module = function_air(data, "extern", min(names))
    if (len(module) != unpack_from("<Q", data, 80)[0] or function_count(data) != len(names)
            or defined_symbols(module) != names
            or any(function_air(data, "extern", n) != module for n in names)):
        raise ValueError("dynamic render library must define exactly the imported functions in one module")
    return module


def inline_render(out, chip, stages, library, data, native, mesa):
    """Resolve one bound dynamic library with Apple's AIR linker before compiling the pipeline.

    Both stages keep their own dyld tables. Check each original object's install name and
    direct calls before linking. A stage without calls is linked alone. Only accept a final pipeline with no calls or stack access.
    """
    inputs, symbols = {}, set()
    for stage, info in stages.items():
        sites = dylib.imports(data, chip, stage, sole_library=library["name"])
        names = {name for _, name in sites}
        if not names <= library["functions"].keys():
            raise ValueError(f"unresolved dynamic render imports in {stage}")
        if names:
            dylib.reach(chip, library, names, mesa)
        symbols.update(names)
        target = "pipeline.metallib" if stage == "vertex" else "fragment.metallib"
        source = air((out / target).read_bytes(), stage, info["function"], linked=True)
        inputs[stage] = target, source, ("dynamic.air",) if names else ()
    module = render_module((out / "dylib0.metallib").read_bytes(), symbols)
    (out / "dynamic.air").write_bytes(module)
    for stage, (target, source, called) in inputs.items():
        (out / f"{stage}.air").write_bytes(source)
        tool(out, "metallib", f"{stage}.air", *called, "-o", target)
    tool(out, *native)
    result = (out / "pipeline.gpubin").read_bytes()
    for stage in stages:
        dylib.check_inlined(result, chip, stage, mesa)
    return result


def link_calls(data, chip, program, libraries, mesa, stage="compute"):
    """(linked __text, dylib.link summary) of a stage that imports functions, or None."""
    sites = dylib.imports(data, chip, stage, libraries=libraries)
    if not sites:
        return None
    obj = section(data, CHIPS[chip], 13, f"__{stage}".encode())[0]
    text = section(obj, CHIPS[chip], 1, b"__text")[0]
    return dylib.link(chip, text, len(program), sites, libraries, mesa)


def sampler_sites(data, chip, stage):
    """The stage's constexpr sampler heap index relocations (dylib.sampler_heap_sites)."""
    return dylib.sampler_heap_sites(data, chip, stage)


def runtime_calls(data, chip):
    """The undefined functions the compiled kernel calls for the runtime to define (runtimelib.calls)."""
    return runtimelib.calls(data, chip)


def runtime_functions(directory, module):
    """The functions a kernel's own AIR module leaves to the runtime (runtimelib.declared)."""
    return runtimelib.declared(directory, module, tool)


def runtime_link(path, pipeline, chip, out, row, native, failed=None):
    """The compiled pipeline (pipeline.gpubin) of a kernel request. A kernel that calls functions
    only the runtime defines (runtimelib: Metal Shader ML tensor_ops) is recompiled from its module
    linked against them. Its first compile left those calls undefined, or it failed (`failed`)
    because they also size the kernel's thread storage: then the kernel's AIR must leave functions
    to the runtime, or that error stands."""
    info = row["stages"]["compute"]
    library = path.with_name(f"{path.stem}-compute.metallib")
    called = None
    if failed:
        try:
            if not runtime_functions(out, function_air(library.read_bytes(), "compute", info["function"])):
                raise failed
        except ValueError as exc:
            if exc is failed:
                raise
            raise failed from exc
    else:
        data = (out / "pipeline.gpubin").read_bytes()
        called = runtime_calls(data, chip)
        if not called:
            return data
    if path.with_name(f"{path.stem}-dylib.metallibs").exists():
        raise ValueError("Shader ML runtime calls beside dynamic libraries are not carried")
    if pipeline.get("linked_functions") or pipeline.get("private_functions"):
        raise ValueError("Shader ML runtime calls beside linked functions are not carried")
    if pipeline.get("constants"):
        raise ValueError("Shader ML runtime calls with function constants are not carried")
    module = function_air(library.read_bytes(), "compute", info["function"])
    summary = runtimelib.link(out, module, info["function"], tool, function_air)
    row["linked"] = True
    if called is not None and summary["functions"] != called:
        raise ValueError("kernel AIR and compiled object name different runtime functions")
    tool(out, *native)
    data = (out / "pipeline.gpubin").read_bytes()
    if runtime_calls(data, chip):
        raise ValueError("runtime-linked kernel still calls undefined functions")
    info["runtime_link"] = summary
    return data


def kernel_tensors(data, metadata):
    """A kernel's tensor arguments (tensor.py) from the pipeline's reflection, read when its
    GPU_METADATA names the tensor table (driver source 64, also a dylib call context's)."""
    return tensor.arguments(data) if compute.names_tensor_table(metadata) else {}


def compile_one(path, chip, out, row, mesa=None):
    if path.with_suffix(".tile").exists():
        # A tile request in its render form (tile.capture): two compiles of its own.
        import tile
        return tile.compile_one(path, chip, out, row, mesa)
    kind, pipeline = descriptor(path)
    specialize = "function_constants" in pipeline
    # A render request with dynamic libraries (worker.receive's sixth record).
    calling = kind == "render" and path.with_name(f"{path.stem}-dylib.metallibs").exists()
    if calling and specialize:
        raise ValueError("function constants with dynamic library calls")
    if calling and "fragment_linked_functions" in pipeline:
        raise ValueError("fragment linked functions with dynamic library calls")
    # Stages with one name: the fragment function compiles from fragment.metallib (dylib_script).
    apart = kind == "render" and not calling and shared_name(pipeline)
    if apart and "fragment_linked_functions" in pipeline:
        raise ValueError("fragment linked functions beside a fragment function named as the vertex function")
    # Stages whose libraries hold nothing else compile from those, without Apple's linker.
    whole = kind == "render" and whole_libraries(path, pipeline)
    apart = apart or whole

    def link(*args):
        tool(out, "metallib", *args)
        row["linked"] = True  # by Apple's linker, not only compiled

    driver = driver_values(path)
    if driver:
        row["driver"] = dict(driver)
    driver = driver or {"view": 1, "layered": False}
    if kind == "compute":
        script = compute.script(pipeline)
    elif apart and not specialize:
        script = dylib_script(pipeline)
    else:
        script = render_script(compiler_pipeline(pipeline), specialize)
    (out / "pipeline.mtlp-json").write_text(json.dumps(script, indent=2) + "\n")
    stages = ("compute",) if kind == "compute" else ("vertex", "fragment")
    if kind == "render" and "fragment_function" not in pipeline:
        stages = ("vertex",)
    row["stages"] = {}
    fragment_linked = []  # the fragment's linked functions' modules to link (linked_modules)
    ift, launch = False, None  # the kernel's linked functions are intersection functions; their launch entry
    for stage in stages:
        name = pipeline[f"{stage}_function"]
        suffix = {"vertex": "vert", "fragment": "frag", "compute": "compute"}[stage]
        data = path.with_name(f"{path.stem}-{suffix}.metallib").read_bytes()
        own = data
        row["stages"][stage] = {"function": name, "library_sha256": hashlib.sha256(data).hexdigest()}
        if kind == "compute":
            # An application library holds many functions. The script names one.
            # Apple's specializer only finds the first function of a library:
            # a specialized kernel compiles from a library of its own module.
            if pipeline.get("linked_functions") or pipeline.get("private_functions"):
                # Linked functions may come from other libraries (the request's
                # bundle): one library of the kernel's and their AIR modules.
                bundle = path.with_name(f"{path.stem}-linked.metallib")
                sources = [data] + (libraries(bundle.read_bytes()) if bundle.exists() else [])
                kernel = function_air(data, stage, name)
                (out / "compute.air").write_bytes(kernel)
                modules, found = ["compute.air"], []
                requested = pipeline.get("linked_functions", []) + pipeline.get("private_functions", [])
                leaves = [intersection_function(sources, linked) for linked in requested]
                ift = any(leaves)
                if ift and (not all(leaves) or pipeline.get("private_functions")):
                    raise ValueError("unsupported mixed or private linked intersection functions")
                for linked in requested:
                    found.append((linked, find_air(sources, "intersection" if ift else "visible", linked)))
                # A linked function the kernel's own module defines is linked with it (linked_modules).
                kept = linked_modules([kernel], found)
                if ift and len(kept) != len(found):
                    raise ValueError("unsupported intersection functions that share an AIR module")
                for i, (_, module) in enumerate(kept):
                    (out / f"linked{i}.air").write_bytes(module)
                    modules.append(f"linked{i}.air")
                if ift:
                    import intersection_air
                    launch = intersection_air.link(out, requested, tool)
                    if launch:
                        entry, = script["pipelines"]["compute_pipelines"]
                        entry["linked_functions"] = {"functions": [*requested, launch]}
                        modules.append(f"{launch}.air")
                        (out / "pipeline.mtlp-json").write_text(json.dumps(script, indent=2) + "\n")
                link(*modules, "-o", "pipeline.metallib")
            elif pipeline.get("constants"):
                (out / "compute.air").write_bytes(function_air(data, stage, name))
                link("compute.air", "-o", "pipeline.metallib")
            elif data[:4] != b"MTLB" or len(data) < 88 or unpack_from("<Q", data, 16)[0] != len(data):
                raise ValueError("invalid compute library")
            else:
                (out / "pipeline.metallib").write_bytes(data)
        elif whole:
            (out / ("pipeline.metallib" if stage == "vertex" else "fragment.metallib")).write_bytes(data)
            # As beside a linked library: tiles.imageblock_struct() looks for an explicit imageblock in the fragment's.
            (out / f"{stage}.air").write_bytes(air(data, stage, name))
        elif calling:
            air(data, stage, name, linked=True)
            (out / f"{stage}.metallib").write_bytes(data)
        elif stage == "fragment" and "fragment_linked_functions" in pipeline:
            sources = libraries(data)
            fragment = air(sources[0], stage, name)
            (out / f"{stage}.air").write_bytes(fragment)
            found = [(linked, find_air(sources, "visible", linked))
                     for linked in pipeline["fragment_linked_functions"]["functions"]]
            for i, (_, module) in enumerate(linked_modules([(out / "vertex.air").read_bytes(), fragment], found)):
                (out / f"linked{i}.air").write_bytes(module)
                fragment_linked.append(f"linked{i}.air")
        else:
            module = stage_air(data, stage, name)
            (out / f"{stage}.air").write_bytes(module)
            # The built-ins the checks below look for are the function's own: in a library of many
            # functions, only its module has them.
            if function_count(data) > 1:
                own = module
        # A replayed view K > 1 runs the count-1 program with loop bound K: exact for [[amplification_id]],
        # wrong for [[amplification_count]], which reads the same word.
        if stage == "vertex":
            driver = driver_words(driver, own)
        if stage == "vertex" and driver["view"] > 1 and b"air.amplification_count" in own:
            raise ValueError("vertex amplification replay refuses [[amplification_count]]: "
                             "the replayed view count would read the view index")
    if calling:
        name_libraries(path, out, row["stages"])
        (out / "vertex.metallib").rename(out / "pipeline.metallib")
        (out / "pipeline.mtlp-json").write_text(json.dumps(dylib_script(pipeline), indent=2) + "\n")
    elif kind != "compute" and not whole:
        link(*(f"{s}.air" for s in (("vertex",) if apart else stages)),
             *fragment_linked, "-o", "pipeline.metallib")
        if apart:
            link("fragment.air", "-o", "fragment.metallib")
    native = ("applegpu-nt", "-arch", f"applegpu_{chip}", "-platform_version", "macos", "27.3", "27.3",
              "-N", "pipeline.mtlp-json", "pipeline.metallib", "-o", "pipeline.gpubin")
    failed = None
    try:
        if specialize and "fragment" in stages and not apart:
            link("fragment.air", "-o", "fragment.metallib")
        tool(out, *native)
    except ValueError as exc:
        if kind == "compute":
            # Linked kernels already have a different symbol resolver. Preserve
            # its refusal even when the source also declares an external symbol.
            if pipeline.get("linked_functions") or pipeline.get("private_functions"):
                raise
            # A kernel whose runtime functions size its thread storage (runtime_link).
            failed = exc
        # Apple's compiler names a stage that declares function constants and
        # needs specializing even when the request sets none of them.
        elif specialize or calling or "unresolved function constants" not in str(exc):
            raise
        else:
            specialize = True
            if "fragment" in stages and not apart:
                link("fragment.air", "-o", "fragment.metallib")
            (out / "pipeline.mtlp-json").write_text(json.dumps(render_script(compiler_pipeline(pipeline), True), indent=2) + "\n")
            tool(out, *native)
    if specialize and kind != "compute":
        for info in row["stages"].values():
            info["linked"] = compute.SPECIALIZED.format(info["function"])
    if kind == "compute" and not (pipeline.get("linked_functions") or pipeline.get("private_functions")):
        data = runtime_link(path, pipeline, chip, out, row, native, failed)
    else:
        data = (out / "pipeline.gpubin").read_bytes()
    row["compiled"] = True
    if ift:
        import intersection
        names = pipeline["linked_functions"]
        obj, _ = intersection.pipeline(data, chip, names, bool(launch))
        info = row["stages"]["compute"]
        info.update(linked=info["function"], linked_functions=names, intersection=True, intersection_launch=launch)
        for key in METADATA[:3]:
            (out / f"{chip}.compute.{key}").write_bytes(ftab.metadata(obj, key))
        row["standalone"] = False
        return None
    dylibs = dynamic_libraries(path, chip, out) if kind == "compute" or calling else []
    if calling:
        original = {stage: dict(info) for stage, info in row["stages"].items()}
    try:
        return finish_stages(data, chip, out, row, mesa, kind, pipeline, driver, calling, dylibs)
    except dylib.StackRequired:
        if not calling or len(dylibs) != 1:
            raise
    data = inline_render(out, chip, original, dylibs[0], data, native, mesa)
    row["linked"], row["stages"] = True, original
    row["inlined_library"] = dylibs[0]["name"].decode()
    return finish_stages(data, chip, out, row, mesa, kind, pipeline, driver, False, [])


def finish_stages(data, chip, out, row, mesa, kind, pipeline, driver, calling, dylibs):
    for stage, info in row["stages"].items():
        prefix = f"{chip}.{stage}"
        code = extract(data, chip, stage)
        program = extract(data, chip, stage, constant_program=True)
        # A request with linked functions carries no dynamic libraries (worker.py):
        # its relocations are the linked functions' (ftab.py), never dylib calls.
        calls_dylibs = calling or (kind == "compute" and not (pipeline.get("linked_functions")
                                                            or pipeline.get("private_functions")))
        linked = link_calls(data, chip, program, dylibs, mesa, stage) if calls_dylibs else None
        calls = linked[1] if linked else None
        if linked:
            # Main as linked: its calls reach the library code after it.
            metadata = [extract(data, chip, stage, k) for k in METADATA[:2]]
            if kind == "compute":
                plan = compute.inspect(*metadata, compute.linked_name(pipeline), calls,
                                       arch=extract(data, chip, stage, "GPU_ARCH_LD_MD"),
                                       tensors=kernel_tensors(data, metadata[0]))
            else:
                plan = decode(*metadata, stage, info.get("linked", info["function"]), driver, calls=calls)
            entry = plan["main_offset_bytes"]
            if len(linked[0]) < entry + len(code):
                raise ValueError("inconsistent main entry")
            dylib.prologue(chip, linked[0], len(program), entry, plan["call_flag"],
                           calls["kernel_bytes"], mesa)
            code = linked[0][entry:entry + len(code)]
        (out / f"{prefix}.agx").write_bytes(code)
        (out / f"{prefix}.pre").write_bytes(program)
        info.update(main_bytes=len(code), constant_bytes=len(program), sha256=hashlib.sha256(code).hexdigest())
        metadata = {}
        functions = kind == "compute" and bool(pipeline.get("linked_functions"))
        fragment_linked = stage == "fragment" and "fragment_linked_functions" in pipeline
        for key in METADATA:
            if key != "GPU_METADATA_2" or stage == "fragment":
                # Apple can name a kernel's linker metadata __helpers when it
                # has linked functions; a fragment keeps GPU_METADATA(_2) in
                # __fragment and names the linker's __helpers.
                if functions or (fragment_linked and key not in ("GPU_METADATA", "GPU_METADATA_2")):
                    metadata[key] = ftab.metadata(ftab.stage_object(data, chip, stage), key)
                else:
                    metadata[key] = extract(data, chip, stage, key)
                (out / f"{prefix}.{key}").write_bytes(metadata[key])
        sites = sampler_sites(data, chip, stage)
        if calls:
            info["calls"] = calls
        if kind == "compute":
            tensors = kernel_tensors(data, metadata["GPU_METADATA"])
            if tensors:
                info["tensors"] = {str(slot): name for slot, name in sorted(tensors.items())}
            plan = compute.inspect(metadata["GPU_METADATA"], metadata["GPU_LD_MD"],
                                   compute.linked_name(pipeline), calls, context=functions,
                                   arch=metadata.get("GPU_ARCH_LD_MD"), tensors=tensors)
            words = plan["words"]
            if functions:
                info["linked_functions"] = pipeline["linked_functions"]
                plan = dict(plan, context=[list(c) for c in plan["context"]])
            info["bindings"] = {"main_offset_bytes": plan["main_offset_bytes"]}
            info["compute"] = compute.summary(plan)
            info["linked"] = compute.linked_name(pipeline)
        else:
            info["bindings"] = decode(metadata["GPU_METADATA"], metadata["GPU_LD_MD"], stage,
                                      info.get("linked", info["function"]), driver,
                                      linked=fragment_linked, calls=calls)
            if fragment_linked:
                info["fragment_linked"] = pipeline["fragment_linked_functions"]["functions"]
            # A render stage's sampler words: its constexpr AIR words (recipes.py).
            ld = Table(metadata["GPU_LD_MD"]).table(0)
            words = [unpack_from("<Q", metadata["GPU_LD_MD"], p)[0] for p in ld.vector(4, 8)]
        info["layout"] = launch_layout(metadata, stage, pipeline)
        if linked:
            # Check the compiler's own image, then keep it linked.
            stage_image(data, chip, stage, info["bindings"], program, extract(data, chip, stage))
            image = linked[0]
        else:
            image = stage_image(data, chip, stage, info["bindings"], program, code)
        if sites:
            image = dylib.resolve_sampler_heap(image, sites, words, chip, mesa, len(program))
            entry = info["bindings"]["main_offset_bytes"]
            code = image[entry:entry + len(code)]
            (out / f"{prefix}.agx").write_bytes(code)
            info.update(sha256=hashlib.sha256(code).hexdigest(), sampler_heap_sites=len(sites))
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


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("chip", choices=CHIPS)
    parser.add_argument("capture", type=Path)
    parser.add_argument("output", type=Path, help="new directory for this chip")
    parser.add_argument("--runtime", action="store_true",
                        help="export pairs and fail if any captured pipeline lacks a native import")
    parser.add_argument("--mesa", type=Path,
                        help="check pixel releases and relocate outlined helpers with the Borealis instruction tables")
    args = parser.parse_args(argv)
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
                pair = compile_one(path, args.chip, Path(tmp), row, args.mesa)
                fs = row["stages"].get("fragment")
                if args.mesa and fs:
                    main = (Path(tmp) / f"{args.chip}.fragment.agx").read_bytes()
                    layout = fs["layout"]
                    layout["loader_pixrel_hex"] = pixel_loader(args.chip, main, layout, args.mesa).hex()
                    layout["pixel_writes"] = sorted(pixel_scan(args.chip, main, args.mesa)[2])
                for stage, info in row.get("stages", {}).items():
                    if info.get("fragment_linked"):
                        if not args.mesa:
                            raise ValueError("linked functions need the instruction tables")
                        info.update(render_linked(args.chip, Path(tmp), info, args.mesa))
                    elif info.get("linked_functions"):
                        if not args.mesa:
                            raise ValueError("linked functions need the instruction tables")
                        info["functions"] = compute.linked(args.chip, Path(tmp), info, args.mesa)
                    elif args.mesa and info.get("auxiliary_bytes"):
                        text = Path(tmp) / f"{args.chip}.{stage}.text"
                        body = relocate(args.chip, text, args.mesa, stage, info.get("linked", info["function"]),
                                        info.get("bindings", {}).get("main_offset_bytes"))
                        text.with_suffix(".body").write_bytes(body)
                        info.update(body_bytes=len(body), body_sha256=hashlib.sha256(body).hexdigest())
                directory = Path(tmp).rename(args.output / path.stem)
            if args.runtime and pair:
                export_pair(directory, args.chip, pair, path, row["stages"])
                row["runtime"] = pair
        except (ValueError, OSError, StructError, ImportError) as exc:
            if getattr(exc, "errno", None) in MACHINE:
                raise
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
