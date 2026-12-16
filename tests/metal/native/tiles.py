"""Relocate Apple fragment tile accesses to the Borealis attachment layout."""

from extract import CHIPS
from relocate import instructions, isa


# agx_tilebuffer.c uses the physical channel size for alignment. Packed
# RGB10A2 is one 32-bit lane, including when all four channels are written.
# The values are log2(bytes per lane) and physical lane count.
FORMATS = {
    "BGRA8Unorm": (0, 4),
    "R8Unorm": (0, 1),
    "R16Float": (1, 1),
    "RGB10A2Unorm": (2, 1),
    "RGBA16Float": (1, 4),
    "RG16Float": (1, 2),
}


def offsets(formats, order):
    result = [0] * len(formats)
    end = 0
    for i in order:
        width, count = formats[i]
        align = 1 << width
        result[i] = (end + align - 1) & -align
        end = result[i] + count * align
    return result


def relocate_tiles(chip, code, pipeline, mesa):
    """Re-encode LLDCOL and LSTCOL byte offsets in a verified fragment body."""
    targets = pipeline["color_attachments"]
    if chip not in CHIPS:
        raise ValueError("unsupported AGX target")
    if len(targets) == 1:
        return code
    if mesa is None:
        raise ValueError("native MRT relocation requires --mesa")
    if (len(targets) != 2 or pipeline["raster_sample_count"] != 1 or
            targets[1]["pixel_format"] != "RG16Float" or
            targets[0]["pixel_format"] not in FORMATS):
        raise ValueError("unsupported native MRT layout")

    # Apple lays out these targets in attachment order. Borealis stably
    # sorts by descending alignment. Masked attachments still occupy space.
    formats = [FORMATS[t["pixel_format"]] for t in targets]
    indices = range(len(targets))
    source = offsets(formats, indices)
    dest = offsets(formats, sorted(indices, key=lambda i: -formats[i][0]))
    masks = []
    for target, (_, count) in zip(targets, formats):
        mask = {"None": 0, "All": (1 << count) - 1, "Red": 1, "Green": 2, "RG": 3}.get(target["write_mask"])
        if mask is None or (target["pixel_format"] == "RGB10A2Unorm" and
                            target["write_mask"] == "Red"):
            raise ValueError("unsupported native MRT write mask")
        masks.append(mask)

    decoder, buckets = isa(mesa, "agx3c" if chip == "g17s" else "agx3b")
    output = bytearray(code)
    stored = [0] * len(targets)
    for pc, form, name, size, fields in instructions(code, decoder, buckets):
        if name not in ("lldcol", "lstcol"):
            continue
        if fields[57] not in source:
            raise ValueError(f"unknown {name} tile offset at {pc:#x}")
        rt = source.index(fields[57])
        width, count = formats[rt]
        channels = fields[26]
        if fields[10] != width or not 0 < channels < 1 << count:
            raise ValueError(f"invalid {name} tile format at {pc:#x}")
        if name == "lstcol":
            stored[rt] |= channels
        if source[rt] == dest[rt]:
            continue
        fields[57] = dest[rt]
        encoded = decoder.C.compose(form, fields)
        if (not encoded or len(encoded) != size or
                decoder.decode(encoded, [form]) != (form, fields)):
            raise ValueError(f"cannot relocate {name} at {pc:#x}")
        output[pc:pc + size] = encoded
    if stored != masks or not any(stored):
        raise ValueError("native MRT stores disagree with attachment masks")
    return bytes(output)
