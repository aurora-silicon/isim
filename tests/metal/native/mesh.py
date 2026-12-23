"""Native AGX mesh render pipelines: Apple-compiled mesh + fragment programs for Borealis.

A mesh request has the same four records as a render request (render pair, worker.py): its
descriptor starts with ``mesh `` and names ``mesh:`` and ``frag:`` functions; the third record is
the mesh function's library, the fourth the fragment function's. A pipeline without a fragment
function (a depth-only pass) has no ``frag:`` line and an empty fourth record. A pipeline with an object
function names it on an ``obj:`` line, followed by its draw limits (OBJECT_LIMITS), and its
third record holds both libraries (LIBRARIES). Its object function runs in the hardware's object stage on G17S, and as a
compute kernel ahead of the render on the gen1 chips, for a driver that takes KERNEL_OBJECT_FORM (check_object();
meshobject.py, mesh_tess.md). The rest of the pipeline is a render pipeline's: its recipe is
made by recipes.pixel_state() and recipes.recipe(), with their colour formats, blending and refusals.

Apple compiles a ``[[mesh]]`` function as a compute-class program (``__mesh`` section, compute
metadata) with an outlined ``agc.mesh.write_uvb`` helper that exports the threadgroup's mesh
object to the UVB with ``allocate_uvb``/``uvst``. Its GPU_LD_MD has a mesh table (root field 9):

    1 max vertices, 2 max primitives, 3 topology (0 point, 1 line, 2 triangle),
    4 output words per vertex (position, user varyings, the primitive address word),
    6 bytes of the threadgroup mesh object, 8 per-primitive record bytes,
    13 output list (as the vertex output list: name, offset in halfs, mode 0 smooth/1 flat/
       2 linear/3 per-primitive record field, read from memory by the fragment program).

The uniform block's driver constant ``ComputeLocalArgumentOffset`` of index 35 is the
threadgroup address of the mesh object; ``threadgroup`` variables of the function itself are
GPU_METADATA field 28 bytes. Per-primitive data lives in hardware per-primitive storage (SR 64/65);
the exported ``agc.per_prim.primitive_address`` word reaches the fragment program flat, which
loads its per-primitive inputs from there.

The reply is an AGX1 render reply (dynamic.py ISR1 recipe for the mesh and fragment stages and
the linkage blob) whose driver blob carries a MSH1 trailer after the linkage, for
isim_import_mesh (hk_isim_mesh.h), or a MSH2 trailer for a program with [[primitive_culled]]
(trailer()). An object pipeline's driver blob ends with an OBJ1 section
(object_section(), kernel_section()): the object stage's own recipe and program, for isim_import_object_mesh. Behind it are the
places of the offsets of its threadgroup memory arguments, whose lengths only a draw's encoder knows
(OBJECT_MEMORY_MAGIC).
Its buffers take slot table 2 (the runtime's object table).
"""
from hashlib import sha256
import json
from pathlib import Path
import re
import struct
from struct import unpack_from

from batch import EMPTY_CONSTANTS, PIXEL_BY_VALUE, channels, colors, tool
from bindings import IMAGE_HEAP_INDEX, SAMPLER_HEAP, SAMPLER_HEAP_INDEX, TEXTURE_HEAP, Table, launch_layout
from linkage import coefficients
from extract import AGX3C, CHIPS, CONSTANT_PROGRAMS, METADATA, isa_of, section

MESH_TYPE, FRAGMENT_TYPE, OBJECT_TYPE = 7, 1, 8
# Alpha to coverage and alpha to one are named only when one is set, and the last word only for a pass of one layer (layered()).
HEADER = re.compile(r"mesh colors (\[.*\]) depth (\d+) stencil (\d+) samples (\d+)(?: a2c ([01]) a2o ([01]))?(?: layered 0)?")
OBJECT_LIMITS = re.compile(r"object threads (\d+) payload (\d+) grid (\d+)")
# The third record of an object pipeline: LIBRARIES, u32 mesh library bytes, the mesh library,
# then the object function's library.
LIBRARIES = b"MOL1"
OBJECT_MAGIC = b"OBJ1"
# Behind the OBJ1 section of an object function with [[threadgroup(n)]] arguments: for each, in order, u32 n and the u32
# distance from the section's end back to the four bytes of its offset in the recipe, zero here; then their u32 count and
# this. The runtime cuts it off, and makes a stage for the encoder's lengths: it writes each offset, behind the function's
# own memory, and the sum into the section's threadgroup bytes (render/agx/mesh.rs object_memory()).
OBJECT_MEMORY_MAGIC = b"OBJM"
# The object row's link blob: version 2 with no varyings (hk_isim_mesh.h isim_object_link).
OBJECT_LINK = bytes([2, 0, 4, 0, 0])
# Object LD table 8: 0 and 1 are tables of their own, empty in every function seen, 2 payload bytes (absent: none), 3 the payload's alignment, 4 the pipeline's
# maxTotalThreadsPerObjectThreadgroup (absent: not set). The object stores the payload at the start of its slot. For a mesh
# that reads [[threadgroups_per_grid]] it stores the grid there and the payload GRID_RECORD_B on, and field 2 counts both: that
# is Borealis' M5 task record (AGX_M5_TASK_RECORD_PAYLOAD_BYTES), so the slot is always GRID_RECORD_B and the payload.
OBJECT_FIELDS = frozenset({0, 1, 2, 3, 4})
OBJECT_NEEDS = frozenset({0, 1, 3})
# The pipeline script's keys of an object function.
OBJECT_KEYS = frozenset({"object_function", "max_total_threads_per_object_threadgroup", "payload_memory_length",
                         "max_total_threadgroups_per_mesh_grid"})
GRID_RECORD_B = 16
# _agc.object.write_childcount publishes the child grid from lanes 0, 1 and 2, a count each. Apple's driver runs a
# threadgroup of fewer threads as it is. A driver that does so too takes this form (isim_recipe_accept).
GRID_LANES = 3
FEW_THREADS_FORM = "OT1"
# The driver slots of an object program's pointer table for [[threadgroups_per_grid]] and [[threads_per_grid]], and the offset of
# the load that fills each (dynamic.LOAD_MESH_GRID): the address of the draw's grid, and that of the threads per threadgroup.
# A driver with the loads takes this form.
OBJECT_GRID_SLOTS = {35: 0, 36: 8}
OBJECT_GRID_FORM = "OGS"
# Metal's most payload bytes and object threads. The task mesh storage backs that payload (hk_m5_task_payload_limit).
MAX_PAYLOAD_B = 16384
MAX_OBJECT_THREADS = 1024
# Gen1 runs Borealis' own task stages in software, which Apple's object program cannot join as it is. There the worker
# makes the object function a kernel that writes Borealis' task record, and has the mesh function read it (meshobject.py),
# for a driver that runs such a kernel as the draw's task stage (isim_recipe_accept).
KERNEL_OBJECT_FORM = "OBS"
# The form of a driver whose mesh import takes a pipeline that writes no colour, with a fragment function (depth, discard
# or stores alone) or without one (hk_isim_mesh.h isim_import_mesh).
COLOURLESS_FORM = "MZ"
# The form of a driver whose mesh import takes points: the size word of a mesh function that writes [[point_size]], and
# [[point_coord]] behind it (hk_isim_mesh_link.h).
POINT_FORM = "MPS"
# The form of a driver whose mesh import takes [[clip_distance]], the last words of a vertex.
CLIP_FORM = "MCD"
# The form of a driver whose mesh import takes a layer/viewport word before the clip distances (meshlayer.py).
LAYER_FORM = "MLV"
# The form of a driver whose mesh import takes more than PLAIN_PRIMITIVES primitives.
PRIMITIVES_FORM = "MP512"
MAX_CLIP = 8
LOCAL_ARGUMENT_OFFSET = 43
# ISIM_LOAD_LITERAL: a recipe's load of the bytes behind it.
LITERAL = 255
MESH_OBJECT = 35
# Pointer slots of the dense texture and sampler tables (recipes.stage, hk_isim_ranges.h).
TEXTURE_TABLE, SAMPLER_TABLE = 49, 53
PRIMITIVE_ADDRESS = b"agc.per_prim.primitive_address"
TOPOLOGIES = {0: "point", 1: "line", 2: "triangle"}
POINT = 0
# Fields of the mesh table this importer models. Anything else is refused.
# 22: the mesh threadgroup size; 23: the program reads threadgroups_per_grid from +0 of the object
# payload (SR 62/63).
# 14: the mesh function writes [[point_size]], a word behind the user words; 15: the number of its [[clip_distance]]
# words, the last ones (field 4 counts both).
MESH_FIELDS = frozenset({0, 1, 2, 3, 4, 6, 8, 10, 11, 13, 14, 15, 22, 23, 25, 28})
# Fields 18 and 24 come with a [[primitive_culled]] member of the primitive output: the program
# keeps a cull mask in its mesh object (+48 in modern_mesh_primitive_cull, one word per primitive
# in 16-byte rows, so field 6 grows by 16 bytes up to 4 primitives and by 32 at 8) and write_uvb
# hands it to the hardware with one more uvst, of kind 2 (field 25), after the index store.
# allocate_uvb is unchanged: its field 13 is operand 0's last-use hint, clear when write_uvb reads
# the primitive count again. No driver state tried so far makes the hardware drop the marked
# primitives: G17P (kit mesh-2) drew the culled primitives without a cull state, and G16G (kit
# cullprobe1) drew them exactly as without one with the state a driver that takes MSH2 sets
# (hk_cmd_draw.c) and with every variant of it the kit tried. So the mask is imported on CULL_CHIPS
# only, the chips with a hardware row whose suite3d cull cases are exact, and there are none yet.
# On DEGENERATE_CHIPS the worker rewrites the mesh function's AIR instead, before Apple compiles it
# (meshcull.py): a culled triangle's indices all become the first one written for it, so it covers
# no sample, and the program has no cull fields. A function the rewrite does not cover, and any on another chip, is
# refused by name (mesh_tess.md).
CULL_FIELDS = frozenset({18, 24})
CULL_CHIPS = frozenset()
DEGENERATE_CHIPS = frozenset(CHIPS)
CULL_REFUSAL = ("mesh primitive_culled is not imported on this chip: its cull state is unproven here, and "
                "without it the culled primitives are drawn (mesh_tess.md)")
# Fields of the built-in outputs that Apple's program hands to the hardware as a word per primitive (field 24, as with the
# cull mask), behind a state no driver here knows. The worker rewrites a function's AIR so that its vertices carry them
# (indexed(), meshlayer.py) and no program that gets here has them.
OUTPUT_FIELDS = {16: "[[viewport_array_index]]", 17: "[[render_target_array_index]]"}
# The accept-record form of a driver that sets that cull state (isim_recipe_accept).
CULL_FORM = "MSH2"
# The accept-record forms of a driver whose loaders run a kept constant program: of a mesh stage on the gen1 chips, and of
# a mesh or an object stage on G17S (hk_isim_mesh.h). On gen1 an object stage runs none.
CPROG_FORM = "MCP"
CPROG_M5_FORM = "MC5"
CPROG_CHIPS = frozenset(CHIPS) - AGX3C
# Largest per-threadgroup primitive storage the VDM mesh state expresses (13-bit words).
MAX_STORAGE_B = 4 * 0x1FFF
MAGIC = b"MSH1"
# MSH1 and two more words: flags (MESH_CULL) and the mesh object bytes (hk_isim_mesh.h).
CULL_MAGIC = b"MSH2"
MESH_CULL = 1


def _value(table, index, limit=4):
    pos = table.field(index, 1)
    if pos is None:
        return 0
    rel = pos - table.pos
    width = min(min([x for x in table.fields if x > rel] + [table.length]) - rel, limit)
    return int.from_bytes(table.data[pos:pos + width], "little")


def _present(table):
    return {i for i, offset in enumerate(table.fields) if offset}


def descriptor(path):
    """The Apple mesh_render_pipelines entry of a mesh request."""
    lines = path.read_text().splitlines()
    if len(lines) not in (2, 3, 4, 5):
        raise ValueError("invalid mesh descriptor")
    match = HEADER.fullmatch(lines[0])
    if not match or not lines[1].startswith("mesh: "):
        raise ValueError("unsupported mesh descriptor")
    rest = lines[2:]
    fragment = rest.pop(0)[6:] if rest and rest[0].startswith("frag: ") else None
    limits = None
    if rest:
        limits = OBJECT_LIMITS.fullmatch(rest[-1])
        if len(rest) != 2 or not rest[0].startswith("obj: ") or not limits:
            raise ValueError("unsupported mesh descriptor")
    if fragment is None and path.with_name(path.stem + "-frag.metallib").exists():
        raise ValueError("unexpected fragment library")
    depth, stencil, samples = (int(match[i]) for i in (2, 3, 4))
    state = path.with_suffix(".state").read_text().splitlines()
    if (len(state) != 3 + bool(limits) or state[1] != EMPTY_CONSTANTS
            or state[2] != ("None" if fragment is None else f"Some({EMPTY_CONSTANTS})")
            or state[3:] not in ([], [EMPTY_CONSTANTS])):
        raise ValueError("unsupported mesh function constants")
    if not state[0].startswith("[") or not state[0].endswith("]"):
        raise ValueError("invalid color state")
    if samples not in (1, 2, 4, 8):
        raise ValueError("unsupported raster state")
    pipeline = {
        "mesh_function": lines[1][6:],
        "raster_sample_count": samples,
        "color_attachments": colors(state[0][1:-1], json.loads(match[1])),
    }
    if fragment is not None:
        pipeline["fragment_function"] = fragment
    if match[5] is not None:
        a2c, a2o = match[5] == "1", match[6] == "1"
        if not a2c and not a2o:
            raise ValueError("invalid mesh descriptor")
        if a2c:
            pipeline["alpha_to_coverage_enabled"] = True
        if a2o:
            pipeline["alpha_to_one_enabled"] = True
    for key, value in (("depth", depth), ("stencil", stencil)):
        if value:
            if value not in PIXEL_BY_VALUE:
                raise ValueError(f"unknown {key} format")
            pipeline[f"{key}_attachment_pixel_format"] = PIXEL_BY_VALUE[value]
    if limits:
        pipeline["object_function"] = rest[0][5:]
        for key, value in zip(("max_total_threads_per_object_threadgroup", "payload_memory_length",
                               "max_total_threadgroups_per_mesh_grid"), map(int, limits.groups())):
            if value:
                pipeline[key] = value
    return pipeline


def layered(path):
    """Whether the program is for passes of any number of layers, and not for those of one (conn/mesh.rs one_layer())."""
    return not path.read_text().split("\n", 1)[0].endswith(" layered 0")


def function_air(data, kind, name):
    """One function's AIR module from an MTLB library, its function type checked."""
    if data[:4] != b"MTLB" or len(data) < 88 or unpack_from("<Q", data, 16)[0] != len(data):
        raise ValueError("invalid library")
    table, table_size = unpack_from("<QQ", data, 24)
    code, code_size = unpack_from("<QQ", data, 72)
    if table + 4 + table_size > len(data) or code + code_size > len(data):
        raise ValueError("invalid library")
    pos, end = table + 4, table + 4 + table_size
    found = None
    for _ in range(unpack_from("<I", data, table)[0]):
        if pos + 4 > end:
            raise ValueError("invalid library")
        size = unpack_from("<I", data, pos)[0]
        if size < 8 or pos + size > end:
            raise ValueError("invalid library")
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
            raise ValueError("invalid library")
        if tags.get(b"NAME") == name.encode() + b"\0":
            if found:
                raise ValueError(f"duplicate function {name}")
            found = tags
        pos += size
    if (not found or found.get(b"TYPE") != bytes([kind])
            or len(found.get(b"OFFT", b"")) != 24 or len(found.get(b"MDSZ", b"")) != 8):
        raise ValueError(f"no function {name} of type {kind} in its library")
    offset = code + unpack_from("<Q", found[b"OFFT"], 16)[0]
    length = unpack_from("<Q", found[b"MDSZ"])[0]
    if offset + length > code + code_size or data[offset:offset + 4] != b"\xde\xc0\x17\x0b":
        raise ValueError(f"invalid module for {name}")
    return data[offset:offset + length]


def constant_program(text, entry):
    """The constant program at the start of a stage's text: through its END, then the NOP padding
    Apple puts before the next 64-byte aligned callable."""
    end = text.find(b"\x0e\x00\x00\x00")
    if not 0 <= end or end + 4 > entry or end % 2:
        raise ValueError("unterminated constant program")
    size = end + 4
    while size < entry and size % 64 and text[size:size + 2] == b"\x06\x00":
        size += 2
    if size % 64:
        raise ValueError("unexpected constant program padding")
    return text[:size]


def stage_sections(data, chip, stage):
    """(text, {metadata name: bytes}) of one stage of a gpubin. Mesh metadata is compute-class."""
    inner = section(data, CHIPS[chip], 13, f"__{stage}".encode())[0]
    text, _, _, symbols = section(inner, CHIPS[chip], 1, b"__text")
    kind = b"__compute" if stage in ("mesh", "object") else f"__{stage}".encode()
    metadata = {}
    for key in METADATA:
        if key == "GPU_METADATA_2" and stage != "fragment":
            continue
        metadata[key] = section(inner, CHIPS[chip], 1, kind, f"__{key}".encode())[0]
    return text, metadata


def object_offset(metadata):
    """Threadgroup address of the mesh object: after the function's own threadgroup memory."""
    return (_value(Table(metadata).table(0), 28) + 15) & ~15


def mesh_bindings(metadata, linker, function):
    """bindings.decode() for a mesh program. The driver block holds the mesh object's threadgroup
    address, which becomes a literal of the address the importer chooses (object_offset()), and
    behind it the heap indices of bound textures and samplers: for is_null_texture(), and for all of
    them in a function that reads an argument buffer's (heap mode, bindings.TEXTURE_HEAP)."""
    m = Table(metadata).table(0)
    ld = Table(linker).table(0)
    if ld.blob(2) != b"mesh" or ld.blob(7) != function.encode():
        raise ValueError("unexpected linked mesh program")
    limit = 2 * _value(m, 1)
    if limit > 512 or any(m.vector(i) for i in (6, 8, 12)):
        raise ValueError("unsupported mesh uniform layout")
    block = _value(m, 9)
    words = [None] * (block // 4)  # of the driver block; one that no constant names is zero, as a handle's high half
    for e in m.tables(10):
        kind, index, at = _value(e, 0), _value(e, 1), _value(e, 2)
        if (not (kind == LOCAL_ARGUMENT_OFFSET and index == MESH_OBJECT or kind in (IMAGE_HEAP_INDEX, SAMPLER_HEAP_INDEX))
                or at >= len(words) or words[at]):
            raise ValueError(f"unsupported mesh driver constant {kind} index {index}")
        words[at] = (kind, index)
    if [w[0] for w in words if w].count(LOCAL_ARGUMENT_OFFSET) != 1:
        raise ValueError("mesh program without its mesh object constant")
    literal = m.blob(13)
    table_bytes = _value(m, 3)
    used = set()
    ranges, table_start, block_start = [], None, None
    for e in m.tables(2):
        kind, slot = _value(e, 0), _value(e, 1)
        count, dest, source = 2 * _value(e, 2), 2 * _value(e, 3), 4 * _value(e, 4)
        if not count or dest + count > limit or used.intersection(range(dest, dest + count)):
            raise ValueError("overlapping or invalid uniform range")
        used.update(range(dest, dest + count))
        span = {"start_halfs": dest, "size_halfs": count}
        if kind == 5 and slot < 31:
            span.update(slot=slot, offset_bytes=source)
        elif kind == 6 and not slot and source + 2 * count <= len(literal):
            span["literal_hex"] = literal[source:source + 2 * count].hex()
        elif kind == 0 and not slot and block_start is None and source == 0 and 2 * count == block:
            block_start = dest
            at = next(i for i, w in enumerate(words) if w and w[0] == LOCAL_ARGUMENT_OFFSET)
            ranges.append({"start_halfs": dest + 2 * at, "size_halfs": 2,
                           "literal_hex": struct.pack("<I", object_offset(metadata)).hex()})
            ranges += [{"start_halfs": dest + 2 * first, "size_halfs": 2 * len(part),
                        "heap_index": [list(w) if w else None for w in part]}
                       for first, part in ((0, words[:at]), (at + 1, words[at + 1:])) if part]
            continue
        elif kind == 3 and not slot and not source and table_start is None and count * 2 == table_bytes:
            table_start = dest
            continue
        else:
            raise ValueError(f"unsupported mesh uniform source {kind}")
        ranges.append(span)
    if block_start is None:
        raise ValueError("mesh object constant without its uniform range")
    reads = ld.scalar(9, 8) | ld.scalar(10, 8) << 64
    writes = ld.scalar(11, 8) | ld.scalar(12, 8) << 64
    samplers = ld.scalar(13)
    if writes:
        raise ValueError("mesh texture writes are not imported yet")
    # Bound textures and samplers: the dense tables (pointers 49 and 53) the driver builds for the
    # first stage from the resource IDs the draw publishes, as a vertex function's. The sampler table
    # also holds the function's constexpr samplers (LD vector 4) after the bound ones, so a mesh
    # function with only constexpr samplers still reads it.
    constants = len(ld.vector(4, 8))
    # Heap mode reads the driver's heaps instead: the constexpr samplers stand in front of the sampler heap.
    tables = {TEXTURE_TABLE: reads, SAMPLER_TABLE: samplers or constants, TEXTURE_HEAP: 1, SAMPLER_HEAP: 1}
    pointers = []
    for e in m.tables(4):
        relative = 2 * _value(e, 2)
        slot = _value(e, 1)
        if _value(e, 0) != 5 or table_start is None or relative % 4 or 2 * relative + 8 > table_bytes:
            raise ValueError("invalid mesh pointer table entry")
        if slot >= 31 and not tables.get(slot):
            raise ValueError(f"unsupported mesh binding slot {slot}")
        pointers.append({"slot": _value(e, 1), "start_halfs": table_start + relative,
                         "flags": _value(e, 3)})
    if bool(table_bytes) != bool(pointers) or len({p["start_halfs"] for p in pointers}) != len(pointers):
        raise ValueError("missing or duplicate pointer")
    program, = m.tables(26)
    if program.blob(0) not in CONSTANT_PROGRAMS:
        raise ValueError("unexpected constant program")
    live = [unpack_from("<I", metadata, p)[0] for p in program.vector(3)]
    if not used.issuperset(live):
        raise ValueError("constant program input outside uniform ranges")
    named = {p["slot"] for p in pointers}
    if (reads and TEXTURE_TABLE not in named or samplers and SAMPLER_TABLE not in named
            or constants and not named & {SAMPLER_TABLE, SAMPLER_HEAP}
            or any(w and w[0] == SAMPLER_HEAP_INDEX for w in words) and SAMPLER_HEAP not in named):
        raise ValueError("mesh textures or samplers without their table")
    return {
        "uniform_halfs": limit,
        "ranges": sorted(ranges, key=lambda r: r["start_halfs"]),
        "pointers": sorted(pointers, key=lambda p: p["start_halfs"]),
        "constant_live_in_halfs": live,
        "main_offset_bytes": ld.scalar(6),
        "texture_read_mask": hex(reads),
        "texture_write_mask": "0x0",
        "sampler_mask": hex(samplers),
    }


def check_constant_program(stage, spec, chip, forms):
    """Refuse, by name, a mesh or object stage whose constant program the recipe kept (spec pre_size) when
    the requesting driver would refuse it at import: without the chip's form, for an object stage on gen1, and
    for a staging footprint, which the draw's mesh state has no known place for."""
    if not spec["pre_size"]:
        return
    kept = f"{stage} program with a constant program the recipe keeps ({spec['pre_size']} bytes)"
    gen1 = chip in CPROG_CHIPS
    if stage != "mesh" and gen1:
        raise ValueError(f"{kept}: the {stage} stage imports without one on this chip (mesh_tess.md)")
    if spec.get("pre_staging"):
        raise ValueError(f"{kept} and {spec['pre_staging']} staging halves: a mesh draw imports none (mesh_tess.md)")
    form = CPROG_FORM if gen1 else CPROG_M5_FORM
    if form not in forms:
        raise ValueError(f"{kept} needs a driver that takes {form} (mesh_tess.md)")


def cull_fields(present, chip):
    """The [[primitive_culled]] fields of a mesh table with fields ``present``: both or none, and
    only on CULL_CHIPS."""
    cull = present & CULL_FIELDS
    if cull and (cull != CULL_FIELDS or chip not in CULL_CHIPS):
        raise ValueError(CULL_REFUSAL)
    return cull


def degenerate(out, air, chip, name):
    """The AIR of mesh function ``name`` with [[primitive_culled]] made degenerate triangles
    (meshcull.py), the function unchanged when it has no cull. Refused by name on any chip but
    DEGENERATE_CHIPS, and where the rewrite does not apply."""
    import meshcull
    if not meshcull.culls(air):
        return air
    if chip not in DEGENERATE_CHIPS:
        raise ValueError(CULL_REFUSAL)
    try:
        return meshcull.degenerate(out / "cull", air, name, tool)
    except ValueError as exc:
        raise ValueError(f"{CULL_REFUSAL}; its AIR rewrite does not apply: {exc}") from None


def indexed(out, air, name, layered=True):
    """(AIR, whether its vertices carry a layer/viewport word) of mesh function ``name``: the function unchanged when it sets
    no layer and no viewport of a primitive, else rewritten (meshlayer.py), for a pass of one layer when not ``layered``. Refused
    by name where that does not apply."""
    import meshlayer
    if not meshlayer.indexes(air):
        return air, False
    try:
        return meshlayer.vertex_words(out / "layer", air, name, tool, layered), True
    except ValueError as exc:
        raise ValueError("mesh outputs that are not imported: [[render_target_array_index]] or [[viewport_array_index]] "
                         f"here (mesh_tess.md): {exc}") from None


# The most vertices and primitives of Metal and of the mesh state (agx_vdm_m5_mesh_set_output_limits); the most primitives of a
# driver without PRIMITIVES_FORM.
MAX_VERTICES, MAX_PRIMITIVES, PLAIN_PRIMITIVES = 256, 512, 256
# Output words of a vertex: the position's four, which every mesh function writes, then the user words its fragment
# function reads (Apple's linker drops the others) and the per-primitive record's address word.
POSITION_WORDS, MAX_WORDS = 4, 128
MAX_THREADGROUP_B = 32768


def check_limits(info):
    """Refuse, by name, a mesh program outside what the hardware's mesh state holds."""
    for what, value, least, most, step in (
            ("max vertices", info["max_vertices"], 1, MAX_VERTICES, 1),
            ("max primitives", info["max_primitives"], 1, MAX_PRIMITIVES, 1),
            ("output words a vertex", info["words"], POSITION_WORDS, MAX_WORDS, 1),
            ("clip distances", info["clip"], 0, MAX_CLIP, 1),
            ("bytes of the mesh object", info["object_bytes"], 16, MAX_THREADGROUP_B, 16),
            ("bytes past the mesh object", info["field28"], 0, MAX_THREADGROUP_B, 4),
            ("bytes of a primitive's record", info["primitive_bytes"], 0, MAX_STORAGE_B, 4),
            ("bytes of threadgroup memory", info["shared"], 0, MAX_THREADGROUP_B, 4)):
        if not least <= value <= most or value % step:
            raise ValueError(f"unsupported mesh limits: {value} {what} ({least} to {most}"
                             + (f" in steps of {step})" if step > 1 else ")"))
    # The driver draws no point without a [[point_size]] output (agx_ppp_hal300_graphics_core_pack), whose size Metal leaves
    # undefined, and such a draw would fail its whole command buffer.
    if info["topology"] not in TOPOLOGIES:
        raise ValueError(f"unsupported mesh topology {info['topology']}")
    if info["topology"] == POINT and not info["point_size"]:
        raise ValueError("unsupported mesh topology point: without [[point_size]] a point has no size (mesh_tess.md)")
    if info["topology"] != POINT and info["point_size"]:
        raise ValueError(f"unsupported mesh topology {TOPOLOGIES[info['topology']]} with [[point_size]]")


def mesh_info(metadata, linker, chip=None, layer=False):
    """The mesh table and launch sizes of a mesh program, checked. ``layer``: the first of its clip distances is the
    layer/viewport word of its vertices (indexed())."""
    m = Table(metadata).table(0)
    root = Table(linker)
    if _present(root) != {0, 9}:
        raise ValueError("unexpected mesh linker tables")
    t = root.table(9)
    unsupported = sorted(_present(t) & set(OUTPUT_FIELDS))
    if unsupported:
        raise ValueError("mesh outputs that are not imported: " + ", ".join(OUTPUT_FIELDS[f] for f in unsupported)
                         + " (mesh_tess.md)")
    cull = cull_fields(_present(t), chip)
    extra = _present(t) - MESH_FIELDS - cull
    if extra:
        raise ValueError(f"unsupported mesh table fields {sorted(extra)}")
    info = dict(max_vertices=_value(t, 1), max_primitives=_value(t, 2), topology=_value(t, 3),
                words=_value(t, 4), object_bytes=_value(t, 6), primitive_bytes=_value(t, 8),
                field10=_value(t, 10), field11=_value(t, 11), field25=_value(t, 25),
                field28=_value(t, 28), shared=_value(m, 28), reads_grid=23 in _present(t), point_size=bool(_value(t, 14)),
                clip=_value(t, 15) - layer, layer=layer,
                culls=bool(cull))
    check_limits(info)
    outputs = [(e.blob(4), _value(e, 2), _value(e, 3)) for e in t.tables(13) if e.blob(4)]
    return info, outputs


def _named(entries):
    return [(e.blob(4), _value(e, 2), _value(e, 3)) for e in entries if e.blob(4)]


def check_outputs(info, forms):
    """Refuse, by name, the built-in outputs of a mesh function that the requesting driver's mesh link has no place for."""
    if info["max_primitives"] > PLAIN_PRIMITIVES and PRIMITIVES_FORM not in forms:
        raise ValueError(f"unsupported mesh limits: {info['max_primitives']} max primitives (1 to {PLAIN_PRIMITIVES} for a driver "
                         f"without {PRIMITIVES_FORM}, mesh_tess.md)")
    if info["point_size"] and POINT_FORM not in forms:
        raise ValueError(f"mesh points need a driver that takes {POINT_FORM}: [[point_size]] (mesh_tess.md)")
    if info["clip"] and CLIP_FORM not in forms:
        raise ValueError(f"mesh clip distances need a driver that takes {CLIP_FORM}: [[clip_distance]] (mesh_tess.md)")
    if info["layer"] and LAYER_FORM not in forms:
        raise ValueError(f"mesh layers and viewports need a driver that takes {LAYER_FORM}: [[render_target_array_index]] or "
                         "[[viewport_array_index]] (mesh_tess.md)")


PRIMITIVE_ID = 0xFF
# The slot of [[point_coord]] (linkage.COORD), and its spec.
COORD, POINT_COORD = (5, 0, 2), (0xFC, 1)
# The slots of the rasterizer's barycentric weights (linkage.BARY and BARY_LINEAR), and the specs that go with them.
WEIGHTS = {(8, 0, 2): (0xFE, 1), (8, 1, 2): (0xFD, 9)}


def mesh_varyings(outputs, inputs, ordinals, cf, words, point=False, clip=0, layer=False):
    """The mesh/fragment interface as a version-2 link blob (hk_isim_mesh.h).

    ``outputs`` and ``inputs`` are (name, offset in halfs, mode) of the mesh output list and the
    fragment input list (``cf`` None: there is no fragment function). Mode-3 entries are per-primitive record fields the fragment program loads
    from memory: they take no output word and no coefficient, but both sides must agree on them.
    Every other input is a UVS word read through a coefficient register: CF kind 1 index k is the
    input ``ordinals[k]``. CF kind 0 is W, kind 6 Z and kind 7 the rasterizer-generated primitive
    coefficient, which with the PPP mesh primitive address enabled holds the primitive's record
    word offset in its storage page (agx_nir_gen1_mesh.c load_primitive_record()).

    ``point``: the word behind the user words is the point size; ``clip``: the clip distances behind both;
    ``layer``: the layer/viewport word before them. The linker's lists name none of these.

    Version 2: version, flags (1 point size, 2 W, 4 layer/viewport word, 8 Z, 16 clip distances), UVS words, CF registers, binding count, then bindings
    in CF order as (physical slot or 0xFF for the primitive coefficient, mode * 4 + width - 1),
    then the number of clip distances with flag 16.
    Physical slots rank the user words by their UVS offset (agx_assign_uvs() order), so the
    Apple-written output layout needs no relocation.
    """
    records = sorted((e for e in outputs if e[2] == 3), key=lambda e: e[1])
    words_out = sorted((e for e in outputs if e[2] != 3), key=lambda e: e[1])
    if not {e for e in inputs if e[2] == 3} <= set(records):
        raise ValueError("per-primitive record layout disagrees")
    used = [e for e in inputs if e[2] != 3]
    if (len({n for n, _, _ in outputs}) != len(outputs)
            or len({n for n, _, _ in inputs}) != len(inputs)
            or not set(used) <= set(words_out) or len(words_out) > 32):
        raise ValueError("inconsistent stage interface")
    if any(mode not in (0, 1, 2) for _, _, mode in words_out):
        raise ValueError("unsupported interpolation")
    # Borealis lays the UVS out smooth, flat, then linear (agx_assign_uvs()), the order of the
    # hardware varying counts; Apple's mesh programs write the same partition.
    modes = [mode for _, _, mode in words_out]
    if modes != sorted(modes):
        raise ValueError("mesh outputs not partitioned by interpolation")
    physical = {e: j for j, e in enumerate(words_out)}
    flags = int(point) | 4 * layer | 16 * bool(clip)
    count = 0
    entries = bytearray()
    widths, weights = {}, set()
    has_w = False
    for kind, index, width, base in sorted(coefficients(cf) if cf else [], key=lambda item: item[3]):
        if not 1 <= width <= 4 or base != count:
            raise ValueError("invalid coefficient range")
        count += width
        if (kind, index, width) == (0, 0, 1) and base == 0:
            has_w = True
            flags |= 2
        elif (kind, index, width) == (6, 0, 1) and base == int(has_w):
            flags |= 8
        elif (kind, index, width) == (7, 0, 1) and PRIMITIVE_ID not in widths:
            widths[PRIMITIVE_ID] = 1
            entries.extend((PRIMITIVE_ID, 4))
        elif (kind, index, width) == COORD and (kind, index) not in weights:
            if not point:
                raise ValueError("[[point_coord]] behind a mesh function that draws no points")
            weights.add((kind, index))
            entries.extend(POINT_COORD)
        elif (kind, index, width) in WEIGHTS and (kind, index) not in weights:
            weights.add((kind, index))
            entries.extend(WEIGHTS[kind, index, width])
        elif kind == 1 and index < len(ordinals) and ordinals[index] < len(inputs):
            e = inputs[ordinals[index]]
            if e[2] == 3 or e in widths:
                raise ValueError("unsupported coefficient binding")
            widths[e] = width
            if e[2] == 0 and not has_w:
                raise ValueError("unsupported interpolation")
            entries.extend((physical[e], e[2] * 4 + width - 1))
        else:
            raise ValueError("unsupported coefficient binding")
    if cf and count != cf.scalar(0) or set(widths) - {PRIMITIVE_ID} != set(used):
        raise ValueError("incomplete coefficient interface")
    # The mesh writes every output word; a word the fragment does not read still takes its UVS
    # place, so its width comes from the next offset.
    user, end = 0, words - POSITION_WORDS - point - layer - clip
    for j, (name, offset, mode) in enumerate(words_out):
        if offset != 2 * user:
            raise ValueError("non-contiguous UVS layout")
        nxt = words_out[j + 1][1] // 2 if j + 1 < len(words_out) else end
        width = nxt - user
        if not 1 <= width <= 4 or widths.get((name, offset, mode), width) != width:
            raise ValueError("unsupported output width")
        if (name, offset, mode) not in widths:
            raise ValueError("mesh output not read by the fragment program")
        user += width
    if user != end:
        raise ValueError("mesh vertex size disagrees with linked outputs")
    header = bytes((2, flags, words, count, len(entries) // 2))
    return header + bytes(entries) + bytes([clip] * bool(clip))


def mesh_linkage(directory, chip, info):
    """Launch sizes, the version-2 link blob and whether the primitive address is linked.

    Without a fragment function nothing reads an output, and Apple's linker leaves the position, the point size,
    the layer/viewport word and the clip distances."""
    from linkage import coefficients as _c, launch
    root = Table((directory / f"{chip}.mesh.GPU_LD_MD").read_bytes())
    mesh_table = root.table(9)
    ms = Table((directory / f"{chip}.mesh.GPU_METADATA").read_bytes()).table(0)
    builtins = info["point_size"], info["clip"], info["layer"]
    if not (directory / f"{chip}.fragment.GPU_METADATA").exists():
        if _named(mesh_table.tables(13)) or info["primitive_bytes"] or info["words"] != POSITION_WORDS + sum(builtins):
            raise ValueError("mesh outputs without a fragment function to read them")
        return dict(ms=launch(ms), remap={}), mesh_varyings([], [], [], None, info["words"], *builtins), 0
    fs = Table((directory / f"{chip}.fragment.GPU_METADATA").read_bytes())
    fragment = Table((directory / f"{chip}.fragment.GPU_LD_MD").read_bytes()).table(5)
    cf = fs.table(2)
    linked = Table((directory / f"{chip}.fragment.GPU_METADATA_2").read_bytes(), 32)
    if cf.scalar(0) != linked.scalar(1) or _c(cf) != _c(linked):
        raise ValueError("linked coefficient allocation changed")
    outputs = _named(mesh_table.tables(13))
    inputs = _named(fragment.tables(3))
    ordinals = [unpack_from("<I", fragment.data, q)[0] for q in fragment.vector(2)]
    blob = mesh_varyings(outputs, inputs, ordinals, cf, info["words"], *builtins)
    names = [n for n, _, _ in outputs]
    address = PRIMITIVE_ADDRESS in names
    if address != bool(info["primitive_bytes"]):
        raise ValueError("per-primitive records without their address word")
    return dict(ms=launch(ms), fs=launch(fs.table(0)), remap={}), blob, int(address)


def allocation(info):
    """(object address, threadgroup total) of a mesh program: the mesh object goes after the function's own
    threadgroup memory, 16-aligned, and the total covers that address, the mesh object (mesh table field 6) and
    mesh table field 28 past the object, which the program uses too (16 bytes in every suite mesh up to 4
    primitives, 32 at 8, with or without [[primitive_culled]]).

    The gen1 chips take the total as threadgroup memory exactly (hk_isim_mesh.h), so no part of it may rest on
    rounding. Kit gen9-4 on G16G showed the cost: two 8-primitive meshes whose total (48 + 336 = 384) left field 28
    out drew primitives 4 and up with all-zero per-primitive records, where every mesh of up to 4 primitives, whose
    total rounded up by 16 bytes or more, drew exactly."""
    shared = (info["shared"] + 15) & ~15
    return shared, shared + info["object_bytes"] + info["field28"]


def trailer(info, address, threads):
    """MSH1: the mesh limits the driver sets in the VDM mesh state, in u32 words, with the
    threadgroup memory of allocation(). A program with [[primitive_culled]] gets MSH2: MSH1, then
    MESH_CULL and the mesh object bytes, which the driver sizes the object's VDM state from."""
    shared, total = allocation(info)
    culls = info.get("culls", False)
    # Borealis sizes G17P per-primitive storage as records * max primitives (hk_shader.c,
    # g17p_storage_B); Apple writes records only below the primitive count at that stride.
    # Mesh table fields 10 and 11 are not storage sizes (mesh_tess.md).
    storage = info["primitive_bytes"] * info["max_primitives"]
    if total > 32768 or storage > MAX_STORAGE_B or not 1 <= threads <= 1024:
        raise ValueError("mesh threadgroup or primitive storage past the hardware limits")
    words = (info["max_vertices"], info["max_primitives"], info["topology"], info["words"],
             shared, total, info["primitive_bytes"], storage, address, threads)
    if culls:
        words += (MESH_CULL, info["object_bytes"])
        return CULL_MAGIC + struct.pack(f"<{len(words)}I", *words)
    return MAGIC + struct.pack(f"<{len(words)}I", *words)


def libraries(capture, pipeline):
    """{stage: library bytes} of a mesh request, the object's first (LIBRARIES)."""
    sources = {"mesh": (capture / "1-vert.metallib").read_bytes()}
    if "fragment_function" in pipeline:
        sources["fragment"] = (capture / "1-frag.metallib").read_bytes()
    if "object_function" not in pipeline:
        return sources
    both = sources["mesh"]
    n = unpack_from("<I", both, 4)[0] if len(both) >= 8 else 0
    if both[:4] != LIBRARIES or not n or 8 + n >= len(both):
        raise ValueError("object pipeline request without both libraries")
    return {"object": both[8 + n:], **sources, "mesh": both[8:8 + n]}


def launches_objects(chip):
    """Whether the chip launches Apple's object program itself, ahead of the mesh program. Its code then leaves the grid and
    the payload in the record that the hardware launches from, which only the AGX3C code does in a form the driver can set up
    (hk_m5_task_record()). On the other chips the function runs as a kernel (meshobject.py)."""
    return isa_of(chip) == "agx3c"


def check_object(chip, forms, threads=MAX_OBJECT_THREADS):
    """Refuse, by name, an object function the requesting driver would not import (hk_isim_mesh.h
    isim_import_object_mesh): on a gen1 chip for a driver without KERNEL_OBJECT_FORM, and on G17S with a maximum of fewer
    ``threads`` than GRID_LANES for a driver without FEW_THREADS_FORM."""
    if not launches_objects(chip):
        if KERNEL_OBJECT_FORM not in forms:
            raise ValueError(f"object functions on this chip need a driver that takes {KERNEL_OBJECT_FORM} "
                             "(it runs them as kernels, mesh_tess.md)")
    elif threads < GRID_LANES and FEW_THREADS_FORM not in forms:
        raise ValueError(f"object threadgroups of fewer than {GRID_LANES} threads need a driver that takes "
                         f"{FEW_THREADS_FORM} (mesh_tess.md)")


def check_runs_once(info):
    """Refuse, by name, a function of the hardware's object stage that stores to memory. That stage was measured to run each
    threadgroup twice on an M5 (mesh_tess.md): a counter would count double, a list have each entry twice. ``info`` is what
    recipes.stage() saw, whose "stores" the code and the AIR decide. An object function that runs as a kernel (kernel_section())
    does not come here: each of its threadgroups runs once."""
    if info.get("stores", any(e["flags"] for e in info["bindings"]["pointers"])):
        raise ValueError("object function that stores to memory: the hardware's object stage may run a threadgroup twice "
                         "(mesh_tess.md)")


def object_slot(payload):
    """The payload slot of a G17S object program with ``payload`` bytes: the child-grid record and the payload."""
    if payload > MAX_PAYLOAD_B:
        raise ValueError(f"object payload of {payload} bytes past Metal's {MAX_PAYLOAD_B}")
    return GRID_RECORD_B + (payload + 3 & ~3)


def object_info(metadata, linker, pipeline, reads_grid=False):
    """Payload bytes, threads and threadgroup bytes of a G17S object program, checked. ``reads_grid``: its mesh function takes
    [[threadgroups_per_grid]]. The threadgroup bytes are
    GPU_METADATA field 28, 16-aligned: all the threadgroup memory the program uses, the store of the child grid
    that write_childcount publishes included (16 bytes in the suite's objects, whose functions declare none).
    No object table field lies past it, as mesh table field 28 does past a mesh object (allocation())."""
    root = Table(linker)
    if _present(root) != {0, 8}:
        raise ValueError("unexpected object linker tables")
    t = root.table(8)
    v = {f: sorted(_present(t.table(f))) if f in (0, 1) else _value(t, f) for f in _present(t)}
    if not OBJECT_NEEDS <= set(v) <= OBJECT_FIELDS or v[0] or v[1] or v[3] not in (1, 2, 4, 8, 16):
        raise ValueError(f"unsupported object table {v}")
    info = dict(payload=v.get(2, 0) - GRID_RECORD_B * reads_grid, threads=v.get(4, MAX_OBJECT_THREADS),
                shared=(_value(Table(metadata).table(0), 28) + 15) & ~15)
    declared = pipeline.get("payload_memory_length", info["payload"])
    if info["payload"] < 0 or declared != info["payload"]:
        raise ValueError(f"object payload of {info['payload']} bytes in a pipeline that names {declared}")
    object_slot(info["payload"])
    if not 1 <= info["threads"] <= MAX_OBJECT_THREADS or info["shared"] > MAX_THREADGROUP_B:
        raise ValueError(f"object threadgroup of {info['threads']} threads and {info['shared']} bytes: 1 to "
                         f"{MAX_OBJECT_THREADS} threads and {MAX_THREADGROUP_B} bytes are imported")
    return info


def compile_mesh(chip, capture, out, mesa):
    """Compile request ``1`` of ``capture`` into ``out``; returns (pipeline, row)."""
    from dynamic import accepted
    from relocate import isa, move, pixel_loader, pixel_scan
    path = capture / "1.txt"
    pipeline = descriptor(path)
    if "object_function" in pipeline:
        check_object(chip, accepted(capture / "1.accept")[0],
                     pipeline.get("max_total_threads_per_object_threadgroup", MAX_OBJECT_THREADS))
    sources = libraries(capture, pipeline)
    kinds = {"object": OBJECT_TYPE, "mesh": MESH_TYPE, "fragment": FRAGMENT_TYPE}
    row = {"id": "1", "stages": {}, "layer": False}
    airs = {}
    for stage, data in sources.items():
        name = pipeline[f"{stage}_function"]
        airs[stage] = function_air(data, kinds[stage], name)
        if stage == "mesh":
            # (the layers first: the object rewrite hands the mesh on to another function, which indexed() does not follow)
            airs[stage], row["layer"] = indexed(out, degenerate(out, airs[stage], chip, name), name, layered(path))
        row["stages"][stage] = {"function": name, "library_sha256": sha256(data).hexdigest(), "air": out / f"{stage}.air"}
    if "object" in sources and not launches_objects(chip):
        airs["mesh"], row["kernel"] = object_kernel(chip, out, airs, pipeline, mesa, accepted(capture / "1.accept"))
        # What is left is a pipeline of a mesh function that reads its threadgroups_per_grid.
        del sources["object"], airs["object"], row["stages"]["object"]
        pipeline = {k: v for k, v in pipeline.items() if k not in OBJECT_KEYS}
    for stage, air in airs.items():
        (out / f"{stage}.air").write_bytes(air)
    script = {"pipelines": {"mesh_render_pipelines": [pipeline]}}
    (out / "pipeline.mtlp-json").write_text(json.dumps(script, indent=2) + "\n")
    tool(out, "metallib", *(f"{stage}.air" for stage in sources), "-o", "pipeline.metallib")
    tool(out, "applegpu-nt", "-arch", f"applegpu_{chip}", "-platform_version", "macos", "27.3", "27.3",
         "-N", "pipeline.mtlp-json", "pipeline.metallib", "-o", "pipeline.gpubin")
    data = (out / "pipeline.gpubin").read_bytes()
    try:
        section(data, CHIPS[chip], 13, b"__object")
    except ValueError:
        if "object" in sources:
            raise ValueError("object pipeline without its object program") from None
    else:
        if "object" not in sources:
            raise ValueError("unexpected object program")
    arch = isa_of(chip)
    decoder, buckets = isa(mesa, arch)
    grid = 23 in _present(Table(stage_sections(data, chip, "mesh")[1]["GPU_LD_MD"]).table(9))
    for stage, info in row["stages"].items():
        text, metadata = stage_sections(data, chip, stage)
        prefix = out / f"{chip}.{stage}"
        for key, blob in metadata.items():
            Path(f"{prefix}.{key}").write_bytes(blob)
        if stage == "mesh":
            bindings = mesh_bindings(metadata["GPU_METADATA"], metadata["GPU_LD_MD"], info["function"])
            if grid and "object" not in sources:
                # threadgroups_per_grid: with an object function Apple's reads the record the object wrote before its
                # payload. Without one the payload address reads take the grid's address from
                # four uniform halves after Apple's (agx3_patch.grid_patch, LOAD_MESH_GRID).
                from agx3_patch import grid_patch
                start = (bindings["uniform_halfs"] + 3) & ~3
                if start + 4 > 512:
                    raise ValueError("no uniform room for the mesh grid address")
                text = grid_patch(chip, text, bindings["main_offset_bytes"], start, mesa)
                bindings["ranges"].append({"start_halfs": start, "size_halfs": 4, "mesh_grid": True})
                bindings["uniform_halfs"] = start + 4
            m = Table(metadata["GPU_METADATA"]).table(0)
            layout = {"staging_bytes": m.scalar(38)}
        elif stage == "object":
            from bindings import decode
            bindings = decode(metadata["GPU_METADATA"], metadata["GPU_LD_MD"], stage, info["function"])
            if int(bindings["texture_read_mask"], 16) or int(bindings["sampler_mask"], 16):
                from meshobject import BOUND
                raise ValueError(BOUND)
            layout = {"staging_bytes": Table(metadata["GPU_METADATA"]).table(0).scalar(38),
                      **object_info(metadata["GPU_METADATA"], metadata["GPU_LD_MD"], pipeline, grid)}
        else:
            from bindings import decode
            bindings = decode(metadata["GPU_METADATA"], metadata["GPU_LD_MD"], stage, info["function"])
            layout = launch_layout(metadata, stage, pipeline)
        entry = bindings["main_offset_bytes"]
        program = constant_program(text, entry)
        main = text[entry:]
        Path(f"{prefix}.text").write_bytes(text)
        Path(f"{prefix}.pre").write_bytes(program)
        Path(f"{prefix}.agx").write_bytes(main)
        info.update(bindings=bindings, layout=layout, constant_bytes=len(program),
                    main_bytes=len(main), sha256=sha256(main).hexdigest(),
                    text_bytes=len(text), text_sha256=sha256(text).hexdigest(),
                    auxiliary_bytes=len(text) - len(program) - len(main))
        if info["auxiliary_bytes"]:
            body = move(text, len(program), entry, decoder, buckets)
            Path(f"{prefix}.body").write_bytes(body)
            info.update(body_bytes=len(body), body_sha256=sha256(body).hexdigest())
        if stage == "fragment":
            layout["loader_pixrel_hex"] = pixel_loader(chip, main, layout, mesa).hex()
            layout["pixel_writes"] = sorted(pixel_scan(chip, main, mesa)[2])
    return pipeline, row


def object_kernel(chip, out, airs, pipeline, mesa, accept):
    """(mesh function's AIR module, kernel) of an object pipeline on a gen1 chip (meshobject.py): the object function as a
    kernel, for kernel_section(). ``stores``: the function stores to device memory (recipes.vertex_writes()). Its AIR as the
    app compiled it tells, as the kernel stores the grid and the payload to the task record too."""
    import meshobject
    from air_stores import stores
    names = [pipeline[f"{stage}_function"] for stage in ("object", "mesh")]
    module, mesh, record, payload = meshobject.pair(
        out / "object", airs["object"], names[0], airs["mesh"], names[1], pipeline.get("payload_memory_length"), tool)
    blob, code, counts = meshobject.compiled(chip, out / "object", module, names[0], pipeline.get(
        "max_total_threads_per_object_threadgroup", 0), mesa, accept, tool)
    if counts["shared"] > MAX_THREADGROUP_B:
        raise ValueError(f"object threadgroup of {counts['shared']} bytes: {MAX_THREADGROUP_B} bytes are imported")
    return mesh, dict(counts, recipe=blob, code=code, record=record, slot=meshobject.stride(payload),
                      stores=stores((out / "object" / "object.ll").read_text()))


def kernel_section(chip, kernel, first):
    """(OBJ1 section, buffer slots) of object_kernel()'s kernel, whose buffers start at binding ``first``: as
    object_section()'s, with meshobject.region() for the recipe and a task record's entry for the payload."""
    from meshobject import region
    recipe, slots = region(kernel["recipe"], kernel["buffers"], kernel["record"], kernel["arguments"], first)
    section = object_frame(chip, recipe, kernel["code"], kernel["slot"], kernel["threads"], (kernel["shared"] + 15) & ~15)
    if kernel["arguments"]:
        # The offsets are the region's last words. object_memory() says what follows the section.
        last = len(section) - (len(chip) + 4 + len(recipe))
        count = len(kernel["arguments"])
        for k, index in enumerate(kernel["arguments"]):
            section += struct.pack("<2I", index, last + 4 * (count - k))
        section += struct.pack("<I", count) + OBJECT_MEMORY_MAGIC
    return section, slots


def object_frame(chip, recipe, image, *words):
    """An OBJ1 section: ``recipe`` and ``image`` as a driver blob and an image, then the five u32 words of its end."""
    words += (len(recipe), len(image))
    return (chip.encode("ascii") + struct.pack("<I", len(recipe)) + recipe + OBJECT_LINK + image
            + OBJECT_MAGIC + struct.pack(f"<{len(words)}I", *words))


def object_memory(section, arguments):
    """What stands behind the OBJ1 ``section`` of an object function whose threadgroup ``arguments`` are (index, uniform
    half) pairs: nothing without one, else where the recipe loads each one's offset (OBJECT_MEMORY_MAGIC)."""
    if not arguments:
        return b""
    out = b""
    for index, start in arguments:
        load = struct.pack("<HHBI", start, 2, LITERAL, 0) + bytes(4)
        if section.count(load) != 1:
            raise ValueError(f"object threadgroup argument {index}: no single load of its offset in the recipe")
        out += struct.pack("<2I", index, len(section) - section.index(load) - len(load) + 4)
    return out + struct.pack("<I", len(arguments)) + OBJECT_MEMORY_MAGIC


def object_grid(bindings, forms):
    """``bindings`` of an object program, with what it reads of OBJECT_GRID_SLOTS as loads instead of pointers: a driver
    without OBJECT_GRID_FORM refuses both. Apple puts those pointers first in the table."""
    pointers = bindings["pointers"]
    grid = [e for e in pointers if e.get("slot") in OBJECT_GRID_SLOTS]
    if not grid and not any(r.get("slot") in OBJECT_GRID_SLOTS for r in bindings["ranges"]):
        return bindings
    if OBJECT_GRID_FORM not in forms:
        raise ValueError(f"an object function that reads the size of its grid needs a driver that takes {OBJECT_GRID_FORM} "
                         "(mesh_tess.md)")
    if grid != pointers[:len(grid)] or any(e["flags"] for e in grid) or any(
            r.get("slot") in OBJECT_GRID_SLOTS for r in bindings["ranges"]):
        raise ValueError("unsupported object grid layout")
    loads = [dict(start_halfs=e["start_halfs"], size_halfs=4, mesh_grid=True, offset_bytes=OBJECT_GRID_SLOTS[e["slot"]])
             for e in grid]
    return bindings | {"pointers": pointers[len(grid):], "ranges": loads + bindings["ranges"]}


def object_section(out, chip, info, first, mesa, pipeline, forms):
    """(OBJ1 section, buffer slots) of an object stage whose buffers start at binding ``first``.

    The section is the object stage's own vertex-only ISR1 recipe framed as a driver blob (chip,
    u32 bytes, recipe, OBJECT_LINK), its program image, then OBJECT_MAGIC and u32 payload bytes
    (the child-grid record and the payload), object threads, threadgroup bytes, recipe bytes and
    image bytes; object_memory() follows them."""
    from dynamic import arguments as heap_record, encode, preamble
    from linkage import OBJECT_CONSTANT_FRAME, launch
    from recipes import stage as recipe_stage
    # In place: what recipe_stage() finds out about the function has to reach the row (recipes.vertex_writes()).
    info["bindings"] = object_grid(info["bindings"], forms)
    # The recipe loads the offset of a threadgroup argument as a literal zero, which the runtime writes.
    ranges = info["bindings"]["ranges"]
    arguments = [(r["threadgroup_offset"], r["start_halfs"]) for r in ranges if "threadgroup_offset" in r]
    plain = [dict(start_halfs=r["start_halfs"], size_halfs=2, literal_hex=bytes(4).hex()) if "threadgroup_offset" in r else r
             for r in ranges]
    info["bindings"] = info["bindings"] | {"ranges": plain}
    spec, image, bindings, masks, _ = recipe_stage(out, chip, "object", info, first, 0, {}, mesa, pipeline)
    check_runs_once(info)
    if masks != (0, 0):
        from meshobject import BOUND
        raise ValueError(BOUND)
    sizes = launch(Table((out / f"{chip}.object.GPU_METADATA").read_bytes()).table(0), OBJECT_CONSTANT_FRAME)
    for field in ("gprs", "staging", "pre_gprs", "pre_staging", "scratch", "pre_scratch"):
        spec[field] = int(sizes.get(field, 0))
    check_constant_program("object", spec, chip, forms)
    abi = encode([spec], [], [], 1, first + len(bindings), 0, 0, 0, [*heap_record([spec]), *preamble([spec])])
    layout = info["layout"]
    section = object_frame(chip, abi, image, object_slot(layout["payload"]), layout["threads"], layout["shared"])
    return section + object_memory(section, arguments), bindings


def core_colours(pipeline, layout):
    """Whether the recipe's CORE record alone can name the colours, as a render pair's for a driver without record TILES:
    the fragment's colour tile accesses are then moved here (tiles.relocate_tiles), and else by the driver."""
    from dynamic import isr1_colours
    from recipes import FORMATS
    targets = pipeline["color_attachments"]
    names = ["PIPE_FORMAT_" + FORMATS.get(a["pixel_format"], "") for a in targets]
    return (isr1_colours(names, [channels(a) for a in targets], layout["color_classes"])
            and pipeline["raster_sample_count"] in (1, 4))


def check_colours(classes, forms):
    """Refuse, by name, a mesh pipeline that stores no colour (``classes`` 0: recipes.Pixels) for a driver without
    COLOURLESS_FORM, whose mesh import takes none."""
    if not classes and COLOURLESS_FORM not in forms:
        raise ValueError(f"a mesh pipeline that writes no colour needs a driver that takes {COLOURLESS_FORM} (mesh_tess.md)")


def reply(chip, capture, mesa, digest):
    """The AGX1 reply to a mesh request (worker.py)."""
    import tempfile
    from dynamic import TILES, accepted, check_barycentric
    from recipes import pixel_state, recipe, stage as recipe_stage
    from tiles import imageblock_struct
    accept = accepted(capture / "1.accept")
    with tempfile.TemporaryDirectory(dir=capture.parent) as tmp:
        out = Path(tmp)
        pipeline, row = compile_mesh(chip, capture, out, mesa)
        text, metadata = stage_sections((out / "pipeline.gpubin").read_bytes(), chip, "mesh")
        info, _ = mesh_info(metadata["GPU_METADATA"], metadata["GPU_LD_MD"], chip, row["layer"])
        if info["culls"] and CULL_FORM not in accept[0]:
            raise ValueError(f"mesh primitive_culled needs a driver that takes {CULL_FORM} "
                             "(its cull state)")
        check_outputs(info, accept[0])
        sizes, link, address = mesh_linkage(out, chip, info)
        if {0xFE, 0xFD} & set(link[5:5 + 2 * link[4]:2]):
            check_barycentric(accept)
        fragment = "fragment_function" in pipeline
        threads = _value(Table(metadata["GPU_LD_MD"]).table(0), 31) or 1024
        if fragment and imageblock_struct(out, chip, pipeline, False, accept) != (0, 0):
            raise ValueError("an explicit imageblock in the fragment function of a mesh pipeline is not imported "
                             "(mesh_tess.md)")
        tiles = TILES in accept[1] and not (fragment and core_colours(pipeline, row["stages"]["fragment"]["layout"]))
        slots, resources, specs, images = [], [], [], []
        stored = None
        objects = b""
        for index, (name, key) in enumerate((("mesh", "ms"), ("fragment", "fs"))):
            if name == "fragment" and not fragment:
                resources.append((0, 0))
                images.append(b"")
                continue
            spec, image, bindings, masks, lanes = recipe_stage(
                out, chip, name, row["stages"][name], len(slots),
                sum(x.bit_count() + y.bit_count() for x, y in resources), {}, mesa, pipeline, tiles=tiles)
            for field in ("gprs", "staging", "pre_gprs", "pre_staging", "scratch", "pre_scratch"):
                spec[field] = int(sizes[key].get(field, 0))
            if name == "mesh":
                check_constant_program(name, spec, chip, accept[0])
            else:
                stored = lanes
            specs.append(spec)
            images.append(image)
            resources.append(masks)
            slots.extend((index, i) for i in bindings)
        pixels = pixel_state(out, chip, row, pipeline, stored, dynamic=True, tiles=tiles)
        check_colours(pixels.classes, accept[0])
        if "object" in row["stages"]:
            objects, bindings = object_section(out, chip, row["stages"]["object"], len(slots), mesa, pipeline, accept[0])
            slots.extend((2, i) for i in bindings)
        elif "kernel" in row:
            objects, bindings = kernel_section(chip, row["kernel"], len(slots))
            slots.extend((2, i) for i in bindings)
        abi = recipe(chip, accept, row, pipeline, specs, slots, pixels, [], tiles=tiles)
        driver = (chip.encode("ascii") + struct.pack("<I", len(abi)) + abi + link
                  + trailer(info, address, threads) + objects)
        # For the offline precheck (suite/precheck.py), which checks the reply's trailer against it. stdout is
        # the worker's stderr here, and nowhere in the oncc server.
        print(f"mesh layout: shared {info['shared']} object {info['object_bytes']} past {info['field28']} "
              f"total {allocation(info)[1]}")
        payload = bytearray(b"AGX1" + digest)
        for textures, samplers in resources:
            payload += struct.pack("<II", textures, samplers)
        payload += bytes([pixels.size, len(slots)])
        for table, index in slots:
            payload += bytes([table, index])
        for part in [driver, *images]:
            payload += struct.pack("<I", len(part)) + part
        return bytes(payload)
