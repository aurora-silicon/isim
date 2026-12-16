"""Recover AGX graphics launch sizes and varyings from paired pipeline metadata."""
from pathlib import Path
from struct import unpack_from

from bindings import Table


def launch(info):
    program, = info.tables(26)
    if program.blob(0) != b"agc.main.constant_program":
        raise ValueError("unexpected constant program")
    # Register counts are dwords. IPR sizes and spill footprints are bytes.
    sizes = dict(gprs=2 * info.scalar(0), pre_gprs=2 * program.scalar(2),
                 staging=info.scalar(38) // 2, pre_staging=info.scalar(37) // 2,
                 scratch=info.scalar(14), pre_scratch=info.scalar(31))
    # CProg imports are packed from TPS half 8 and padded to 16 bytes.
    # The current launch path admits no additional constant-program spills.
    live = len(program.vector(3))
    frame = (16 + 2 * live + 15) & ~15 if live else 0
    if (not 0 < sizes["gprs"] <= 256 or not 0 < sizes["pre_gprs"] <= 256
            or sizes["pre_scratch"] != frame
            or any(info.scalar(i) % 2 or info.scalar(i) > 0x1fffe for i in (37, 38))
            or info.scalar(42) > info.scalar(38) or info.scalar(41) > info.scalar(14)):
        raise ValueError("invalid launch sizes")
    return sizes


def locations(records):
    # User entries follow the reserved built-ins. The second offset names the
    # linked, unpacked UVS location in 16-bit units.
    return [(e.blob(4), e.scalar(2), e.scalar(3, 1)) for e in records if e.blob(4)]


def coefficients(cf):
    return [(e.scalar(0, 1), e.scalar(1), e.scalar(2), e.scalar(3)) for e in cf.tables(2)]


def _varyings(vertex, fragment, cf):
    outputs = locations(vertex.tables(9))
    inputs = locations(fragment.tables(3))
    if outputs != inputs or len(inputs) > 32 or len(set(n for n, _, _ in inputs)) != len(inputs):
        raise ValueError("inconsistent stage interface")
    # Each CF index addresses an argument through this linker permutation.
    # The exported Home data uses identity indices. Reject another convention
    # before inadvertently connecting the wrong varying to a fragment input.
    ordinals = [unpack_from("<I", fragment.data, p)[0] for p in fragment.vector(2)]
    if ordinals != list(range(len(inputs))):
        raise ValueError("unsupported fragment input permutation")
    point = vertex.scalar(2, 1)
    size = vertex.scalar(3)
    if point > 1 or not 4 <= size <= 128:
        raise ValueError("invalid vertex output size")
    order = sorted(range(len(inputs)), key=lambda i: inputs[i][1])
    physical = {i: j for j, i in enumerate(order)}
    slots = {i: f"VARYING_SLOT_VAR0 + {j}" for i, j in physical.items()}
    # Version 1 uses a five-byte header followed by a pair of bytes per
    # argument in coefficient order. No C ABI layouts cross this boundary.
    flags = point
    entries = bytearray()
    widths = {}
    count = 0
    bindings = []
    has_w = False
    # The metadata vector can enumerate Z before W. The register base,
    # independently checked in the linked table, determines hardware order.
    for kind, index, width, base in sorted(coefficients(cf), key=lambda item: item[3]):
        if not 1 <= width <= 4 or base != count:
            raise ValueError("invalid coefficient range")
        count += width
        if (kind, index, width) == (0, 0, 1) and base == 0:
            has_w = True
            flags |= 2
            fields = ".slot = VARYING_SLOT_POS, .offset = 3, .smooth = true"
        elif (kind, index, width) == (6, 0, 1) and base == int(has_w):
            flags |= 8
            fields = ".slot = VARYING_SLOT_POS, .offset = 2, .smooth = true"
        elif (kind, index, width) == (5, 0, 2) and point and has_w and base == 1:
            flags |= 4
            fields = ".slot = VARYING_SLOT_PNTC, .smooth = true"
        elif kind == 1 and index in slots and index not in widths:
            widths[index] = width
            mode = inputs[index][2]
            if mode not in (0, 1, 2) or (mode == 0 and not has_w):
                raise ValueError("unsupported interpolation")
            entries.extend((physical[index], mode * 4 + width - 1))
            fields = f".slot = {slots[index]}, .smooth = {int(mode != 1)}, .perspective = {int(mode == 0)}"
        else:
            raise ValueError("unsupported coefficient binding")
        bindings.append(f"{{.cf_base = {base}, .count = {width}, {fields}}},")
    if count != cf.scalar(0) or len(widths) != len(inputs):
        raise ValueError("incomplete coefficient interface")
    fs = [f"s->b.info.varyings.fs = (struct agx_varyings_fs){{.nr_cf = {count}, "
          f".nr_bindings = {len(bindings)}, .reads_z = {int(bool(flags & 8))}, .bindings = {{", *bindings, "}};"] if bindings else []
    vs = ["struct agx_unlinked_uvs_layout *uvs = &s->info.uvs;",
          "uvs->components[VARYING_SLOT_POS] = 4;",
          "s->b.info.outputs = VARYING_BIT_POS;"]
    words = 0
    for i in order:
        _, offset, mode = inputs[i]
        if offset != 2 * words:
            raise ValueError("non-contiguous UVS layout")
        vs.append(f"uvs->components[{slots[i]}] = {widths[i]};")
        vs.append(f"uvs->written |= BITFIELD64_BIT({slots[i]});")
        if mode:
            mask = "linear" if mode == 2 else "flat"
            fs.append(f"s->info.fs.interp.{mask} |= BITFIELD64_BIT({slots[i]});")
        words += widths[i]
    if size != 4 + words + point:
        raise ValueError("vertex size disagrees with linked outputs")
    if point:
        vs.extend(["uvs->components[VARYING_SLOT_PSIZ] = 1;", "s->b.info.outputs |= VARYING_BIT_PSIZ;"])
    vs.extend(["s->b.info.outputs |= uvs->written;", f"uvs->size = {size};",
               f"uvs->user_size = {words};", "uvs->group_offs[UVS_VARYINGS] = 4;",
               f"uvs->group_offs[UVS_PSIZ] = {4 + words};",
               "uvs->group_offs[UVS_LAYER_VIEWPORT] = uvs->group_offs[UVS_CLIP_DIST] = uvs->size;",
               f"agx_pack(&uvs->osel, OUTPUT_SELECT, cfg) {{ cfg.point_size = {point}; }}",
               "agx_pack(&uvs->vdm, VDM_STATE_VERTEX_OUTPUTS, cfg) {",
               "   cfg.output_count_1 = cfg.output_count_2 = uvs->size;", "}"])
    # LD offsets are Metal's word order. For mixed interpolation (e.g.
    # siriChipVert), Borealis partitions the same slots by shade model.
    linked = sorted(order, key=lambda i: inputs[i][2])
    remap = {}
    if order != linked:
        remap = {j: j for j in range(size)}
        dest = 4
        for i in linked:
            for k in range(widths[i]):
                remap[4 + inputs[i][1] // 2 + k] = dest
                dest += 1
    header = bytes((1, flags, size, count, len(inputs)))
    return "\n".join(vs), "\n".join(fs), remap, header + entries


def varyings(vertex, fragment, cf):
    return _varyings(vertex, fragment, cf)[:3]


def _linkage(directory: Path, chip: str):
    def section(stage, name):
        return Table((directory / f"{chip}.{stage}.{name}").read_bytes())

    vs = section("vertex", "GPU_METADATA")
    fs = section("fragment", "GPU_METADATA")
    vertex = section("vertex", "GPU_LD_MD").table(1)
    fragment = section("fragment", "GPU_LD_MD").table(5)
    cf = fs.table(2)
    # The linked metadata carries an independent copy of the coefficient
    # allocation after the loader release mask, outside that table's root.
    linked = Table(section("fragment", "GPU_METADATA_2").data, 32)
    if cf.scalar(0) != linked.scalar(1) or coefficients(cf) != coefficients(linked):
        raise ValueError("linked coefficient allocation changed")
    vs_init, fs_init, remap, blob = _varyings(vertex, fragment, cf)
    return dict(vs=launch(vs.table(0)), fs=launch(fs.table(0)),
                vs_init=vs_init, fs_init=fs_init, remap=remap), blob


def linkage(directory: Path, chip: str):
    return _linkage(directory, chip)[0]


def linkage_blob(directory: Path, chip: str) -> bytes:
    """Return the checked VS/FS interface for hk_isim_dynamic_link.h.

    The vertex body must use the same UVSW relocation as static recipes.
    """
    return _linkage(directory, chip)[1]


def relocate_vertex(chip, body, locations_map, mesa):
    """Put UVSW indices into the smooth/flat/linear order agx_assign_uvs uses."""
    if not locations_map:
        return body
    from relocate import instructions, isa
    indices = set(range(len(locations_map)))
    if set(locations_map) != indices or set(locations_map.values()) != indices:
        raise ValueError("invalid UVSW permutation")
    if mesa is None:
        raise ValueError("mixed interpolation requires --mesa for UVSW relocation")
    decoder, buckets = isa(mesa, "agx3c" if chip == "g17s" else "agx3b")
    result = bytearray(body)
    seen = set()
    for pc, form, name, size, fields in instructions(body, decoder, buckets):
        if name != "uvsw":
            continue
        old = fields[15]
        if fields[23] != 1 or old in seen or old not in locations_map:
            raise ValueError("unexpected vertex output index")
        seen.add(old)
        if locations_map[old] == old:
            continue
        fields[15] = locations_map[old]
        encoded = decoder.C.compose(form, fields)
        if not encoded or len(encoded) != size or decoder.decode(encoded, [form]) != (form, fields):
            raise ValueError("UVSW relocation failed to round trip")
        result[pc:pc + size] = encoded
    if seen != set(locations_map):
        raise ValueError("incomplete vertex output writes")
    return bytes(result)
