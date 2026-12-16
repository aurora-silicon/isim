"""Portable binary encoding of the two inspected stages from recipes.stage.

ISR1 uses little-endian integers, a format ID independent of Gallium numbering,
and counted lists without padding. It carries no code, references or addresses.
"""
import json
import re
from struct import pack


FORMATS = (
    None, "PIPE_FORMAT_B8G8R8A8_UNORM", "PIPE_FORMAT_R16G16B16A16_FLOAT",
    "PIPE_FORMAT_R16G16_FLOAT", "PIPE_FORMAT_R8_UNORM", "PIPE_FORMAT_R10G10B10A2_UNORM",
    "PIPE_FORMAT_R16_FLOAT",
)


def _u64(value):
    match = re.fullmatch(r"UINT64_C\((0x[0-9a-f]{1,16})\)", value)
    if not match:
        raise ValueError("invalid 64-bit constant")
    return int(match[1], 16)


def _values(text, count, convert=int):
    if not count and text == "{0}":
        return []
    if not count or not text.startswith("{") or not text.endswith("}"):
        raise ValueError("invalid native array")
    items = text[1:-1].split(", ")
    if len(items) != count:
        raise ValueError("native array length mismatch")
    return [convert(x) for x in items]


def _loads(text, count):
    if not count and text == "{{0}}":
        return
    if not count or not text.startswith("{{") or not text.endswith("}}"):
        raise ValueError("invalid load list")
    items = text[2:-2].split("}, {")
    if len(items) != count:
        raise ValueError("load count mismatch")
    for item in items:
        # Parse only the exact designated initializers emitted by recipes.stage.
        m = re.fullmatch(r"\.start = (\d+), \.count = (\d+), \.binding = (\d+)"
                         r"(?:, \.offset = (\d+)|, \.literal = (\{[\d, ]+\}))?", item)
        if not m:
            raise ValueError("invalid uniform load")
        start, size, binding = map(int, m.groups()[:3])
        literal = b""
        if binding == 255 and m[5] and size <= 64:
            literal = bytes(_values(m[5], 2 * size))
        elif not (binding == 45 and not m[4] and not m[5] or binding < 16 and m[4]):
            raise ValueError("invalid load source")
        yield start, size, binding, int(m[4] or 0), literal


def _stage(s, buffers, first, vertex, packed):
    digest = json.loads(s["digest"])
    if not re.fullmatch("[0-9a-f]{64}", digest):
        raise ValueError("invalid stage digest")
    size, entry, pre = s["size"], s["entry"], s["pre_size"]
    live = _u64(s["live"])
    uniforms = s["uniforms"]
    nt, ns = s["textures"].bit_count(), s["samplers"].bit_count()
    if (not 0 <= pre <= entry < size or (size | entry | pre | uniforms) & 1
            or bool(entry) != bool(pre) or (live and not pre)
            or not 0 < s["gprs"] <= 256 or not int(bool(pre)) <= s["pre_gprs"] <= 256
            or max(s["scratch"], s["pre_scratch"]) > 4096 or uniforms > 512
            or s["samplers"] >> 16 or first != s["first"] or first + nt + ns > 16
            or s["ptr_count"] > 16 or s["load_count"] > 12 or ns + s["constant_count"] > 16):
        raise ValueError("invalid native stage limits")
    pointers = _values(s["pointers"], s["ptr_count"])
    constants = _values(s["constants"], s["constant_count"], _u64)
    if (any(b >= buffers and b not in (49, 53, 255) and not (vertex and b == 45) for b in pointers)
            or (49 in pointers and not nt) or (53 in pointers and not (ns or constants))
            or (not pointers and s["ptr_base"])):
        raise ValueError("invalid pointer table")
    result = bytearray(pack("<32s5I5HQII5B", bytes.fromhex(digest), size, entry, pre,
                            s["scratch"], s["pre_scratch"], s["gprs"], s["staging"],
                            s["pre_gprs"], s["pre_staging"], uniforms, live, s["textures"],
                            s["samplers"], first, len(constants), s["ptr_base"], len(pointers),
                            s["load_count"]))
    result.extend(pointers)
    result.extend(pack(f"<{len(constants)}Q", *constants))
    used = 0

    def reserve(start, count):
        nonlocal used
        if start < 0 or count <= 0 or (start | count) & 1 or start + count > uniforms:
            raise ValueError("invalid uniform range")
        mask = ((1 << count) - 1) << start
        if used & mask:
            raise ValueError("overlapping uniform ranges")
        used |= mask

    if pointers:
        reserve(s["ptr_base"], len(pointers) * 4)
    if packed and vertex:
        if pointers != [0] or s["ptr_base"] or entry:
            raise ValueError("invalid packed vertex table")
        reserve(4, 2)
    for start, count, binding, offset, literal in _loads(s["loads"], s["load_count"]):
        if (offset & 3 or (binding == 45 and (not vertex or count != 2))
                or (binding < 16 and binding >= buffers)):
            raise ValueError("invalid uniform binding")
        reserve(start, count)
        result.extend(pack("<HHBI", start, count, binding, offset))
        result.extend(literal)
    if live & ~used:
        raise ValueError("unbound preamble input")
    return result


def encode(specs, formats, masks, samples, buffers, classes, release, packed):
    """Encode a single vertex/fragment pair for isim_decode_recipe."""
    if (len(specs) != 2 or len(formats) not in (1, 2) or len(masks) != len(formats)
            or any(f not in FORMATS[1:] for f in formats)
            or any(m not in (0, 1, 2, 15) and not (m == 3 and f == FORMATS[3])
                   for m, f in zip(masks, formats)) or not any(masks)
            or samples not in (1, 4) or not 0 <= buffers <= 16 or packed not in (0, 1)
            or classes != sum(1 << i for i, mask in enumerate(masks) if mask)
            or (classes, release) not in ((1, 0x2f3), (1, 0x2f2), (1, 0x2f0), (2, 0x2cf), (3, 0x2c3))):
        raise ValueError("invalid native recipe")
    fmt = [FORMATS.index(f) for f in formats] + [0]
    mask = [*masks, 0]
    blob = bytearray(pack("<4s8BH", b"ISR1", fmt[0], fmt[1], mask[0], mask[1],
                          samples, buffers, classes, packed, release))
    first = 0
    for i, spec in enumerate(specs):
        blob.extend(_stage(spec, buffers, first, i == 0, packed))
        first += spec["textures"].bit_count() + spec["samplers"].bit_count()
    return bytes(blob)
