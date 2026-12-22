"""ISR2 record TARGETS (see ISR2.md) and the per-format facts behind it.

Colour formats travel as MTLPixelFormat values; the driver maps them in
isim_pipe_format(). Apple's fragment code converts in the shader (fltnorm,
including the sRGB curve) and stores raw lanes: LSTCOL field 10 is the lane
width, field 26 the lane mask and field 57 the byte offset. Borealis' AGX3 tile
stores use the same widths (agx3_tile_format_width() of
ail_pixel_format[].renderable), so a single target needs no relocation.
"""
import re
from struct import pack

from metalenum import PIXELFORMAT

VALUE = {metal: value for value, metal in PIXELFORMAT.values()}

# Packed memory words: (texel bytes, (log2 lane bytes, lanes) in the tile).
# 32-bit words stay packed in one lane; the 16-bit packed formats and
# RGB10A2Uint are unpacked into 16-bit lanes, one per channel.
_PACKED = {
    "RGB10A2Unorm": (4, (2, 1)), "BGR10A2Unorm": (4, (2, 1)),
    "RG11B10Float": (4, (2, 1)), "RGB9E5Float": (4, (2, 1)),
    "RGB10A2Uint": (4, (1, 4)),
    "B5G6R5Unorm": (2, (1, 3)), "A1BGR5Unorm": (2, (1, 4)),
    "ABGR4Unorm": (2, (1, 4)), "BGR5A1Unorm": (2, (1, 4)),
}
_PLAIN = re.compile(r"(R|RG|RGBA|BGRA)(8|16|32)(Unorm|Snorm|Uint|Sint|Float)(_sRGB)?")


def _shape(name):
    """(texel bytes, texel alignment, (log2 lane bytes, lanes))."""
    if "_XR" in name:
        # Apple's tile holds F16 lanes and its PBE writes the extended-range
        # codes; the Vulkan image is an integer container of those codes.
        raise ValueError(f"extended-range colour target {name} has no native tile mapping")
    if name in _PACKED:
        size, tile = _PACKED[name]
        return size, size, tile
    m = _PLAIN.fullmatch(name)
    if (not m or (m[4] and (m[2], m[3]) != ("8", "Unorm"))
            or (m[2] == "32" and m[3] in ("Unorm", "Snorm"))
            or (m[2] == "8" and m[3] == "Float")):
        raise ValueError(f"unsupported colour target format {name}")
    lane = int(m[2]) // 8
    return lane * len(m[1]), lane, (lane.bit_length() - 1, len(m[1]))


def tile_format(name):
    """Apple's tile lane shape of a colour format: (log2 lane bytes, lanes)."""
    return _shape(name)[2]


def tile_bytes(name):
    width, lanes = tile_format(name)
    return lanes << width


def lanes_of(name, mask):
    """Tile lanes a physical write mask covers. A packed word is one lane,
    stored whole (Apple merges a partial mask in the shader)."""
    lanes = tile_format(name)[1]
    if name in _PACKED and lanes == 1:
        return int(bool(mask & 15))
    return mask & ((1 << lanes) - 1)


def imageblock_sample_length(targets):
    """Metal's imageblockSampleLength, as metal2vulkan's color_record() counts
    it: each set format's texel in index order at its component's alignment."""
    end = 0
    for t in targets:
        if t["pixel_format"] == "Invalid":
            continue
        size, align, _ = _shape(t["pixel_format"])
        end = -(-end // align) * align + size
    return end


def apple_tile_offsets(targets):
    """Apple's tile offsets: present targets in attachment order, each at its
    lane alignment. Nil slots take no room."""
    result, end = [], 0
    for t in targets:
        if t["pixel_format"] == "Invalid":
            result.append(0)
            continue
        width, lanes = tile_format(t["pixel_format"])
        offset = -(-end >> width) << width
        result.append(offset)
        end = offset + (lanes << width)
    return result


def _supported(name):
    try:
        _shape(name)
    except ValueError:
        return False
    return True


# MTLPixelFormat value and Apple tile bytes per sample of every colour format
# with a native tile mapping.
METAL = {name: (value, tile_bytes(name)) for name, value in VALUE.items() if _supported(name)}


def targets_record(targets, masks, offsets=None):
    """TARGETS payload: u8 n, then per slot u16 MTLPixelFormat (0 = nil),
    u8 physical write mask, u16 Apple tile offset, u8 Apple tile bytes.

    ``targets`` is the descriptor's color_attachments list and ``masks`` their
    physical write masks (batch.channels); ``offsets`` defaults to Apple's
    layout (apple_tile_offsets)."""
    if not targets:
        raise ValueError("pipeline without a colour target")
    if len(targets) > 8 or len(masks) != len(targets):
        raise ValueError("invalid colour target count")
    offsets = apple_tile_offsets(targets) if offsets is None else offsets
    if len(offsets) != len(targets):
        raise ValueError("invalid colour target offsets")
    payload = bytearray([len(targets)])
    for t, mask, offset in zip(targets, masks, offsets):
        name = t["pixel_format"]
        if name == "Invalid":
            if mask:
                raise ValueError("write mask on a nil colour target")
            payload += pack("<HBHB", 0, 0, 0, 0)
            continue
        _shape(name)
        if name not in METAL:
            raise ValueError(f"unknown colour target format {name}")
        if mask & ~15 or not 0 <= offset < 1 << 16:
            raise ValueError("invalid colour target")
        metal, size = METAL[name]
        payload += pack("<HBHB", metal, mask, offset, size)
    return bytes(payload)
