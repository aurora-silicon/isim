"""Recover AGX graphics launch sizes and varyings from paired pipeline metadata."""
from pathlib import Path
from struct import unpack_from

from bindings import Table
from extract import CONSTANT_PROGRAMS, isa_of


# Bytes a constant program's frame may have in a driver that accepts CSP: Mesa's
# AGX3_CPROG_{FS_,MESH_,}STATIC_SPILL_MAX_B. An object stage has none: its
# frame holds the inputs and nothing else.
CONSTANT_FRAME, VERTEX_CONSTANT_FRAME, OBJECT_CONSTANT_FRAME = 4096, 360, 0


def input_frame(live):
    """Bytes of a constant program's frame that LIVE input halves take."""
    return (16 + 2 * live + 15) & ~15 if live else 0


def launch(info, frame_limit=CONSTANT_FRAME):
    program, = info.tables(26)
    if program.blob(0) not in CONSTANT_PROGRAMS:
        raise ValueError("unexpected constant program")
    # Register counts are dwords. IPR sizes and spill footprints are bytes.
    sizes = dict(gprs=2 * info.scalar(0), pre_gprs=2 * program.scalar(2),
                 staging=info.scalar(38) // 2, pre_staging=info.scalar(37) // 2,
                 scratch=info.scalar(14), pre_scratch=info.scalar(31))
    # CProg imports are packed from TPS half 8, what the program spills lies
    # behind them, and the whole is padded to 16 bytes.
    frame = input_frame(len(program.vector(3)))
    most = max(frame, frame_limit if frame else 0)
    if sizes["pre_scratch"] > most:
        raise ValueError(f"constant program spills {sizes['pre_scratch'] - frame} bytes behind {frame} of inputs, "
                         f"the driver takes a frame of {most}")
    if (not 0 < sizes["gprs"] <= 256 or not 0 < sizes["pre_gprs"] <= 256
            or sizes["pre_scratch"] < frame or sizes["pre_scratch"] % 16
            or any(info.scalar(i) % 2 or info.scalar(i) > 0x1fffe for i in (37, 38))
            or info.scalar(42) > info.scalar(38) or info.scalar(41) > info.scalar(14)):
        raise ValueError("invalid launch sizes")
    return sizes


# A fragment argument with no interface record in the linker permutation.
NO_RECORD = 0xFFFFFFFF
# Interpolation modes of Apple's linkage records, in Borealis' UVS order.
PERSPECTIVE, FLAT, LINEAR = 0, 1, 2
# Coefficient sources (kind, index, width) that the rasterizer generates.
W, Z, COORD, PRIMITIVE = (0, 0, 1), (6, 0, 1), (5, 0, 2), (7, 0, 1)
# [[barycentric_coord]]: the weights of vertices 0 and 1; the function takes the third from 1. The perspective-correct ones
# are over w. Apple's code multiplies them by w where the fragment reads 1/W for something else too, and else does not.
BARY, BARY_LINEAR = (8, 0, 2), (8, 1, 2)
# Linkage blob version 2: binding codes and fixed specs of those sources.
# User varyings use their physical slot (0..31) as the code.
CODES = {W: 0xF0, Z: 0xF1, COORD: 0xF2, PRIMITIVE: 0xF3, BARY: 0xF4, BARY_LINEAR: 0xF5}
SPECS = {W: 0, Z: 0, COORD: 1, PRIMITIVE: FLAT << 2, BARY: 1, BARY_LINEAR: LINEAR << 2 | 1}
# Version 2 header flags.
POINT_SIZE, LAYER, VIEWPORT = 1, 2, 4


def locations(records):
    """Named interface entries as (name, unpacked, mode, half, packed).

    Both locations are in 16-bit units from the first user varying. The
    unpacked one gives each component its own coefficient slot, all 32-bit
    varyings first. The packed one is the same order with the 16-bit
    components packed in pairs. User entries follow the reserved built-ins,
    which carry no name.
    """
    return [(e.blob(4), e.scalar(2), e.scalar(3, 1), e.scalar(0, 1), e.scalar(1))
            for e in records if e.blob(4)]


def coefficients(cf):
    return [(e.scalar(0, 1), e.scalar(1), e.scalar(2), e.scalar(3)) for e in cf.tables(2)]


def interface(vertex, fragment, cf, arch=None):
    """Check the linked VS/FS interface and describe it as Borealis sees it.

    UVS words: position, 32-bit smooth/flat/linear, then the 16-bit classes
    in the same order, each packed in pairs and padded to a word, then point
    size, the layer/viewport word and the clip distances. The coefficient
    slots number the 16-bit components one each after the 32-bit ones.
    """
    outputs = locations(vertex.tables(9))
    records = locations(fragment.tables(3))
    # CF indices name the fragment's arguments in declaration order, built-in
    # inputs included, and the linker permutation gives each argument its
    # interface record: ordinals[k] is argument k's record, ~0 for a built-in
    # input, which has no record and reads no user coefficient. Apple may list
    # the records in another order (a glass background's lists texcoord1
    # first). A video fragment of RealityKit proves the direction: with
    # [1, 2, 3, 0, ...] (fam5 0x1579) its CF widths 2, 2, 2, 3 are those of
    # records[ordinals[k]], not of the inverse's; with its one record at
    # argument 3 of 8 (0x157e) it reads that record at CF index 3. SceneKit's
    # material fragment lists its built-in after the varyings ([0, 1, ~0]).
    ordinals = [unpack_from("<I", fragment.data, p)[0] for p in fragment.vector(2)]
    arguments = [k for k, o in enumerate(ordinals) if o != NO_RECORD]
    if sorted(ordinals[k] for k in arguments) != list(range(len(records))):
        raise ValueError("unsupported fragment input permutation")
    inputs = [records[ordinals[k]] for k in arguments]
    argument = {k: i for i, k in enumerate(arguments)}
    # Metal links the stages by name: the vertex lists its outputs in its own
    # order, with the same locations.
    if (sorted(outputs) != sorted(inputs) or len(inputs) > 32
            or len(set(e[0] for e in inputs)) != len(inputs)):
        raise ValueError("inconsistent stage interface")
    point, size, clip = vertex.scalar(2, 1), vertex.scalar(3), vertex.scalar(5)
    # GPU_ARCH_LD_MD names the viewport (0) and render target array (1)
    # indices, which share one word: layer low, viewport high.
    viewport = arch.scalar(0, 1) if arch else 0
    layer = arch.scalar(1, 1) if arch else 0
    if point > 1 or clip > 8 or viewport > 1 or layer > 1 or not 4 <= size <= 128:
        raise ValueError("invalid vertex output size")
    if any(mode > LINEAR or half > 1 for _, _, mode, half, _ in inputs):
        raise ValueError("unsupported interpolation")

    # The metadata vector can enumerate Z before W. The register base,
    # independently checked in the linked table, determines hardware order.
    sources, widths, count = [], {}, 0
    for kind, index, width, base in sorted(coefficients(cf), key=lambda item: item[3]):
        if not 1 <= width <= 4 or base != count:
            raise ValueError("invalid coefficient range")
        count += width
        source = (kind, index, width)
        # 1/W leads. Z follows it, except in a long fragment that discards or
        # writes a sample mask: Apple makes that one for two runs, coverage
        # and shading, and gives the first registers to what the coverage run
        # reads. Maps' ground fragment tests a tile coordinate there and reads
        # Z only for its fog, so Z stands behind that varying.
        if source == W and not sources:
            pass
        elif source in (Z, COORD, PRIMITIVE, BARY, BARY_LINEAR) and source not in sources:
            pass
        elif kind == 1 and index in argument and argument[index] not in widths:
            source = argument[index]
            if inputs[source][2] == PERSPECTIVE and W not in sources:
                raise ValueError("unsupported interpolation")
            widths[source] = width
        else:
            raise ValueError("unsupported coefficient binding")
        sources.append(source)
    if count != cf.scalar(0) or len(widths) != len(inputs):
        raise ValueError("incomplete coefficient interface")

    # Physical slots follow the unpacked locations, which must be dense.
    order = sorted(range(len(inputs)), key=lambda i: inputs[i][1])
    halves, words, slots, last = [0, 0, 0], [0, 0, 0], 0, PERSPECTIVE
    for i in order:
        _, unpacked, mode, half, packed = inputs[i]
        if unpacked != 2 * slots:
            raise ValueError("non-contiguous UVS layout")
        if half:
            # Packed 16-bit components cannot be relocated by UVSW index.
            if mode < last:
                raise ValueError("unpartitioned 16-bit varyings")
            last = mode
            if packed != 2 * sum(words) + sum(halves):
                raise ValueError("unexpected 16-bit varying location")
            halves[mode] += widths[i]
        else:
            if any(halves):
                raise ValueError("16-bit varyings precede 32-bit ones")
            if packed != unpacked:
                raise ValueError("non-contiguous UVS layout")
            words[mode] += widths[i]
        slots += widths[i]
    user = sum(words) + sum((h + 1) // 2 for h in halves)
    layer_word = int(bool(layer or viewport))
    if size != 4 + user + point + layer_word + clip:
        raise ValueError("vertex size disagrees with linked outputs")
    if [vertex.table(6).scalar(k) for k in range(6)] != halves + words:
        raise ValueError("varying class counts disagree")
    physical = {i: j for j, i in enumerate(order)}
    return dict(inputs=inputs, widths=widths, physical=physical, order=order,
                sources=sources, count=count, point=point, size=size, clip=clip,
                layer=layer, viewport=viewport, layer_word=layer_word, user=user)


def _blob(f):
    """Version 2: version, flags, UVS words, CF registers, user varyings,
    clip distances, binding count, then (code, spec) per binding in
    coefficient order. spec is width - 1 | mode << 2 | 16-bit << 4.
    """
    flags = f["point"] * POINT_SIZE | f["layer"] * LAYER | f["viewport"] * VIEWPORT
    entries = bytearray()
    for source in f["sources"]:
        if source in CODES:
            entries.extend((CODES[source], SPECS[source]))
        else:
            _, _, mode, half, _ = f["inputs"][source]
            entries.extend((f["physical"][source], f["widths"][source] - 1 | mode << 2 | half << 4))
    header = bytes((2, flags, f["size"], f["count"], len(f["inputs"]), f["clip"], len(f["sources"])))
    return header + entries


def _initializers(f):
    """The same interface as C initializers for static recipe rows."""
    inputs, widths, physical = f["inputs"], f["widths"], f["physical"]
    slot = {i: f"VARYING_SLOT_VAR0 + {j}" for i, j in physical.items()}
    bindings, base, reads_z = [], 0, 0
    for source in f["sources"]:
        if source == W:
            fields = ".slot = VARYING_SLOT_POS, .offset = 3, .smooth = true"
        elif source == Z:
            reads_z = 1
            fields = ".slot = VARYING_SLOT_POS, .offset = 2, .smooth = true"
        elif source == COORD:
            fields = ".slot = VARYING_SLOT_PNTC, .smooth = true"
        elif source == PRIMITIVE:
            fields = ".slot = VARYING_SLOT_PRIMITIVE_ID"
        elif source in (BARY, BARY_LINEAR):
            slot_name, persp = ("LINEAR", 0) if source == BARY_LINEAR else ("PERSP", 1)
            fields = f".slot = AGX_BARYCENTRIC_{slot_name}_SLOT, .smooth = true, .perspective = {persp}, .barycentric = 1"
        else:
            mode = inputs[source][2]
            fields = f".slot = {slot[source]}, .smooth = {int(mode != FLAT)}, .perspective = {int(mode == PERSPECTIVE)}"
        width = source[2] if source in CODES else widths[source]
        bindings.append(f"{{.cf_base = {base}, .count = {width}, {fields}}},")
        base += width
    fs = [f"s->b.info.varyings.fs = (struct agx_varyings_fs){{.nr_cf = {f['count']}, "
          f".nr_bindings = {len(bindings)}, .reads_z = {reads_z}, "
          f".reads_barycentrics = {int(BARY in f['sources'] or BARY_LINEAR in f['sources'])}, .bindings = {{",
          *bindings, "}};"] if bindings else []
    vs = ["struct agx_unlinked_uvs_layout *uvs = &s->info.uvs;",
          "uvs->components[VARYING_SLOT_POS] = 4;",
          "s->b.info.outputs = VARYING_BIT_POS;"]
    for i in f["order"]:
        _, _, mode, half, _ = inputs[i]
        vs.append(f"uvs->components[{slot[i]}] = {widths[i]};")
        vs.append(f"uvs->written |= BITFIELD64_BIT({slot[i]});")
        if half:
            vs.append(f"uvs->written_16 |= BITFIELD64_BIT({slot[i]});")
        if mode != PERSPECTIVE:
            mask = "linear" if mode == LINEAR else "flat"
            fs.append(f"s->info.fs.interp.{mask} |= BITFIELD64_BIT({slot[i]});")
    point, user, size, clip = f["point"], f["user"], f["size"], f["clip"]
    if point:
        vs.extend(["uvs->components[VARYING_SLOT_PSIZ] = 1;", "s->b.info.outputs |= VARYING_BIT_PSIZ;"])
    if f["layer"]:
        vs.append("s->b.info.outputs |= VARYING_BIT_LAYER;")
    if f["viewport"]:
        vs.append("s->b.info.outputs |= VARYING_BIT_VIEWPORT;")
    if clip:
        vs.append(f"s->info.clip_distance_array_size = {clip};")
        vs.append("s->b.info.outputs |= VARYING_BIT_CLIP_DIST0" + (" | VARYING_BIT_CLIP_DIST1;" if clip > 4 else ";"))
    planes = "".join(f" cfg.clip_distance_plane_{k} = true;" for k in range(clip))
    lv = 4 + user + point
    vs.extend(["s->b.info.outputs |= uvs->written;", f"uvs->size = {size};",
               f"uvs->user_size = {user};", "uvs->group_offs[UVS_VARYINGS] = 4;",
               f"uvs->group_offs[UVS_PSIZ] = {4 + user};",
               f"uvs->group_offs[UVS_LAYER_VIEWPORT] = {lv};",
               f"uvs->group_offs[UVS_CLIP_DIST] = {lv + f['layer_word']};",
               f"agx_pack(&uvs->osel, OUTPUT_SELECT, cfg) {{ cfg.point_size = {point};"
               f" cfg.viewport_target = cfg.render_target = {f['layer_word']};{planes} }}",
               "agx_pack(&uvs->vdm, VDM_STATE_VERTEX_OUTPUTS, cfg) {",
               "   cfg.output_count_1 = cfg.output_count_2 = uvs->size;", "}"])
    return "\n".join(vs), "\n".join(fs)


def _remap(f):
    """UVSW relocation for 32-bit varyings Metal did not partition by mode.

    LD offsets are Metal's word order. For mixed interpolation (e.g.
    siriChipVert), Borealis partitions the same slots by shade model. 16-bit
    words follow the 32-bit ones and keep their place.
    """
    inputs, widths = f["inputs"], f["widths"]
    order = [i for i in f["order"] if not inputs[i][3]]
    linked = sorted(order, key=lambda i: inputs[i][2])
    if order == linked:
        return {}
    remap = {j: j for j in range(f["size"])}
    dest = 4
    for i in linked:
        for k in range(widths[i]):
            remap[4 + inputs[i][1] // 2 + k] = dest
            dest += 1
    return remap


def _varyings(vertex, fragment, cf, arch=None):
    f = interface(vertex, fragment, cf, arch)
    vs, fs = _initializers(f)
    return vs, fs, _remap(f), _blob(f)


def varyings(vertex, fragment, cf, arch=None):
    return _varyings(vertex, fragment, cf, arch)[:3]


def after_root(root):
    """The unreferenced table whose vtable starts where the root table ends.
    It sits at byte 32 behind a root that holds the release mask, and at
    byte 24 behind the empty root of a fragment whose loader releases nothing
    (release 0 is the default, so Apple omits field 1: RealityKit's PBR)."""
    vtable = root.pos + root.length
    if vtable + 2 > len(root.data):
        raise ValueError("missing linked coefficient table")
    size = int.from_bytes(root.data[vtable:vtable + 2], "little")
    start = vtable + size + (-(vtable + size) % 4)
    for pos in range(start, min(start + 16, len(root.data) - 3), 4):
        if int.from_bytes(root.data[pos:pos + 4], "little", signed=True) == pos - vtable:
            return Table(root.data, pos)
    raise ValueError("missing linked coefficient table")


def two_runs(directory: Path, chip: str):
    """Whether Apple made the fragment for two runs, coverage and then shading (tiles.split_else): GPU_METADATA_2's
    root then has field 0, the coefficient table of the shading run."""
    path = directory / f"{chip}.fragment.GPU_METADATA_2"
    return path.exists() and Table(path.read_bytes()).field(0) is not None


def _linkage(directory: Path, chip: str):
    def section(stage, name):
        return Table((directory / f"{chip}.{stage}.{name}").read_bytes())

    vs = section("vertex", "GPU_METADATA")
    fs = section("fragment", "GPU_METADATA")
    vertex = section("vertex", "GPU_LD_MD").table(1)
    fragment = section("fragment", "GPU_LD_MD").table(5)
    arch = section("vertex", "GPU_ARCH_LD_MD").table(0)
    cf = fs.table(2)
    # The linked metadata carries an independent copy of the coefficient
    # allocation after the loader release mask: the table root field 0
    # references when Apple sets that field (a glass background's at Home),
    # otherwise an unreferenced table after the root (after_root).
    md2 = section("fragment", "GPU_METADATA_2")
    linked = md2.table(0) if md2.field(0) is not None else after_root(md2)
    if cf.scalar(0) != linked.scalar(1) or coefficients(cf) != coefficients(linked):
        raise ValueError("linked coefficient allocation changed")
    vs_init, fs_init, remap, blob = _varyings(vertex, fragment, cf, arch)
    return dict(vs=launch(vs.table(0), VERTEX_CONSTANT_FRAME), fs=launch(fs.table(0)),
                vs_init=vs_init, fs_init=fs_init, remap=remap), blob


def stencil_vertex(directory, chip):
    """The launch sizes and linkage blob of a vertex-only pipeline.

    With no fragment nothing reads a varying, and Apple's linker drops them:
    RealityKit's occlusion query writes its flat query index only when it is
    linked with its fragment (6 UVS words), and 5 words without it. What
    the rasterizer itself reads stays: the point size, the layer/viewport
    word (GPU_ARCH_LD_MD; its stencil grid and occlusion query write the
    viewport index) and the clip distances, in interface()'s UVS order.
    Depth, stencil and visibility then come from rasterization alone.
    Position and point size keep linkage version 1, which every driver
    decodes; a layer/viewport word or clip distances take version 2, with no
    coefficients and no bindings.
    """
    def section(name):
        return Table((directory / f"{chip}.vertex.{name}").read_bytes())

    vertex = section("GPU_LD_MD").table(1)
    classes = vertex.table(6) if vertex.field(6) is not None else None
    if locations(vertex.tables(9)) or (classes and any(classes.scalar(k) for k in range(6))):
        raise ValueError("vertex-only stage writes varyings")
    arch = section("GPU_ARCH_LD_MD").table(0)
    point, size, clip = vertex.scalar(2, 1), vertex.scalar(3), vertex.scalar(5)
    viewport, layer = arch.scalar(0, 1), arch.scalar(1, 1)
    if point > 1 or clip > 8 or viewport > 1 or layer > 1:
        raise ValueError("invalid vertex output size")
    layer_word = int(bool(layer or viewport))
    if size != 4 + point + layer_word + clip:
        raise ValueError("vertex size disagrees with its outputs")
    if layer_word or clip:
        blob = _blob(dict(point=point, layer=layer, viewport=viewport, size=size, count=0,
                          inputs=[], clip=clip, sources=[]))
    else:
        blob = bytes((1, point, size, 0, 0))
    vs = section("GPU_METADATA")
    return dict(vs=launch(vs.table(0), VERTEX_CONSTANT_FRAME), remap={}), blob


def tile_linkage(directory: Path, chip: str, layered=False):
    """The launch sizes and linkage blob of a tile pair (tile.py): the worker's vertex function
    writes the position alone, or with the layer (`layered`), and the tile program, run as the fragment stage, reads no
    coefficient. Apple's tile object has no fragment interface (GPU_LD_MD table 5); a coefficient
    table, where it has one, is empty. Linkage version 2 with no coefficients and no bindings, as
    a pair whose fragment reads no varying."""
    def section(stage, name):
        return Table((directory / f"{chip}.{stage}.{name}").read_bytes())

    vertex = section("vertex", "GPU_LD_MD").table(1)
    fs = section("fragment", "GPU_METADATA")
    cf = fs.table(2) if fs.field(2) is not None else None
    if section("fragment", "GPU_LD_MD").field(5) is not None or (cf and (cf.scalar(0) or coefficients(cf))):
        raise ValueError("tile program reads varyings")
    arch = section("vertex", "GPU_ARCH_LD_MD").table(0)
    if (locations(vertex.tables(9)) or vertex.scalar(2, 1) or vertex.scalar(5) or arch.scalar(0, 1)
            or arch.scalar(1, 1) != layered or vertex.scalar(3) != 4 + layered):
        raise ValueError("unexpected tile vertex outputs")
    blob = _blob(dict(point=0, layer=int(layered), viewport=0, size=4 + layered, count=0, inputs=[], clip=0, sources=[]))
    return dict(vs=launch(section("vertex", "GPU_METADATA").table(0), VERTEX_CONSTANT_FRAME), fs=launch(fs.table(0)), remap={}), blob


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
    decoder, buckets = isa(mesa, isa_of(chip))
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
