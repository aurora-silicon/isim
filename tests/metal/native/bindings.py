"""Read applegpu-nt binding metadata for inspection, never for shader admission.

The two Mach-O sections are independent FlatBuffers. GPU_METADATA uses DWORD
units for promotion requests. Convert destination ranges to AGX half registers
and source offsets to bytes. Unlisted registers may be populated by a constant
program, other driver state, or unused padding. Do not initialize them by guess.
"""
from struct import unpack_from


class Table:
    """Small checked reader for the fields used by the captured toolchain."""
    def __init__(self, data, pos=None):
        self.data = data
        if pos is None:
            pos = self.pointer(0)
        self.pos = pos
        vtable = pos - unpack_from("<i", data, pos)[0]
        if vtable < 0:
            raise ValueError("invalid vtable offset")
        size, length = unpack_from("<HH", data, vtable)
        if size < 4 or size % 2 or length < 4 or pos + length > len(data):
            raise ValueError("invalid table size")
        self.fields = unpack_from(f"<{size // 2 - 2}H", data, vtable + 4)
        if any(x and not 4 <= x < length for x in self.fields):
            raise ValueError("invalid field offset")
        self.length = length

    def pointer(self, pos):
        offset = unpack_from("<I", self.data, pos)[0]
        if offset < 4 or offset % 4 or pos + offset + 4 > len(self.data):
            raise ValueError("invalid metadata pointer")
        return pos + offset

    def field(self, index, size=4):
        if index >= len(self.fields) or not self.fields[index]:
            return None
        offset = self.fields[index]
        if offset + size > self.length or any(offset < x < offset + size for x in self.fields):
            raise ValueError("invalid metadata field width")
        return self.pos + offset

    def scalar(self, index, size=4):
        pos = self.field(index, size)
        return 0 if pos is None else int.from_bytes(self.data[pos:pos + size], "little")

    def table(self, index):
        pos = self.field(index)
        if pos is None:
            raise ValueError("missing metadata table")
        return Table(self.data, self.pointer(pos))

    def vector(self, index, stride=4):
        pos = self.field(index)
        if pos is None:
            return range(0)
        pos = self.pointer(pos)
        count = unpack_from("<I", self.data, pos)[0]
        end = pos + 4 + count * stride
        if end > len(self.data):
            raise ValueError("truncated metadata vector")
        return range(pos + 4, end, stride)

    def tables(self, index):
        return [Table(self.data, self.pointer(p)) for p in self.vector(index)]

    def blob(self, index):
        span = self.vector(index, 1)
        return self.data[span.start:span.stop]


def decode(metadata, linker, stage, function):
    m = Table(metadata).table(0)
    ld = Table(linker).table(0)
    if ld.blob(2) != stage.encode() or ld.blob(7) != function.encode():
        raise ValueError("unexpected linked shader")
    limit = 2 * m.scalar(1)
    if limit > 512 or any(m.vector(i) for i in (6, 8, 10, 12)):
        raise ValueError("unsupported uniform layout")
    literal = m.blob(13)
    table_bytes = m.scalar(3)
    used = set()
    ranges = []
    table_start = None
    for entry in m.tables(2):
        kind, slot = entry.scalar(0, 1), entry.scalar(1)
        count, dest, source = 2 * entry.scalar(2), 2 * entry.scalar(3), 4 * entry.scalar(4)
        if not count or dest + count > limit or used.intersection(range(dest, dest + count)):
            raise ValueError("overlapping or invalid uniform range")
        used.update(range(dest, dest + count))
        span = {"start_halfs": dest, "size_halfs": count}
        if kind == 5:
            span.update(slot=slot, offset_bytes=source)
        elif kind == 6 and not slot and source + 2 * count <= len(literal):
            span["literal_hex"] = literal[source:source + 2 * count].hex()
        elif kind == 3 and not slot and not source and table_start is None and count * 2 == table_bytes:
            table_start = dest
            continue
        else:
            raise ValueError("unsupported uniform source")
        ranges.append(span)

    # Pointer locations are relative to the kind-3 span, not to u0.
    pointers = []
    for entry in m.tables(4):
        relative = 2 * entry.scalar(2)
        if (entry.scalar(0, 1) != 5 or table_start is None or relative % 4
                or 2 * relative + 8 > table_bytes):
            raise ValueError("invalid pointer table entry")
        pointers.append({"slot": entry.scalar(1), "start_halfs": table_start + relative,
                         "flags": entry.scalar(3, 1)})
    if bool(table_bytes) != bool(pointers) or len({p["start_halfs"] for p in pointers}) != len(pointers):
        raise ValueError("missing or duplicate pointer")

    program, = m.tables(26)
    if program.blob(0) != b"agc.main.constant_program":
        raise ValueError("unexpected constant program")
    live = [unpack_from("<I", metadata, p)[0] for p in program.vector(3)]
    if not used.issuperset(live):
        raise ValueError("constant program input outside uniform ranges")

    return {
        "uniform_halfs": limit,
        "ranges": sorted(ranges, key=lambda r: r["start_halfs"]),
        "pointers": sorted(pointers, key=lambda p: p["start_halfs"]),
        "constant_live_in_halfs": live,
        "main_offset_bytes": ld.scalar(6),
        "texture_read_mask": hex(ld.scalar(9, 8) | ld.scalar(10, 8) << 64),
        "texture_write_mask": hex(ld.scalar(11, 8) | ld.scalar(12, 8) << 64),
        "sampler_mask": hex(ld.scalar(13)),
    }


def launch_layout(metadata, stage, pipeline):
    """Check the compiled stage against Borealis' graphics launch conventions."""
    m = Table(metadata["GPU_METADATA"]).table(0)
    layout = {"staging_bytes": m.scalar(38)}
    if layout["staging_bytes"] % 2:
        raise ValueError("unaligned staging requirement")
    if stage == "vertex":
        words = Table(metadata["GPU_LD_MD"]).table(1).scalar(3)
        if not 4 <= words <= 128:
            raise ValueError("unexpected vertex output size")
        layout["vertex_output_words"] = words
    elif stage == "fragment":
        # See agx_ioto_program_core.c. Each of three colour partitions
        # occupies two bits, starting at bit 2. Bits 0 and 1 are separate.
        release = Table(metadata["GPU_METADATA_2"]).scalar(1, 2)
        active = 0
        for i, attachment in enumerate(pipeline["color_attachments"]):
            if attachment["write_mask"] != "None":
                active |= 1 << (i % 3)
        colours = sum(12 << (2 * i) for i in range(3) if active & (1 << i))
        if (release | 3) != (0x2ff ^ colours):
            raise ValueError("pixel release mask disagrees with color writes")
        layout.update(pixel_release_mask=hex(release), color_classes=active)
    return layout
