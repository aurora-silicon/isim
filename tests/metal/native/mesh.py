"""Native AGX mesh render pipelines: Apple-compiled mesh + fragment programs for Borealis.

A mesh request has the same four records as a render request (render pair, worker.py): its
descriptor starts with ``mesh `` and names ``mesh:`` and ``frag:`` functions; the third record is
the mesh function's library, the fourth the fragment function's. A pipeline with an object
function names it on an ``obj:`` line, followed by its draw limits (OBJECT_LIMITS), and its
third record holds both libraries (LIBRARIES). Objects import on G17S, and on G15S for a driver that
takes OBJECT_FORM (check_object(); see mesh_tess.md). The rest of the pipeline is a render pipeline's: its recipe is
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
(object_section()): the object stage's own ISR1 recipe and program, for isim_import_object_mesh. Behind it are the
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
from bindings import IMAGE_HEAP_INDEX, Table, launch_layout
from linkage import coefficients
from extract import CHIPS, CONSTANT_PROGRAMS, METADATA, section

MESH_TYPE, FRAGMENT_TYPE, OBJECT_TYPE = 7, 1, 8
# Alpha to coverage and alpha to one are named only when one is set.
HEADER = re.compile(r"mesh colors (\[.*\]) depth (\d+) stencil (\d+) samples (\d+)(?: a2c ([01]) a2o ([01]))?")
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
# Object LD table 8: 0 and 1 (always 8), 2 payload bytes (absent: none), 3 the payload's alignment, 4 the pipeline's
# maxTotalThreadsPerObjectThreadgroup (absent: not set). The object stores the payload at the start of its slot. For a mesh
# that reads [[threadgroups_per_grid]] it stores the grid there and the payload GRID_RECORD_B on, and field 2 counts both: that
# is Borealis' M5 task record (AGX_M5_TASK_RECORD_PAYLOAD_BYTES), so the slot is always GRID_RECORD_B and the payload.
OBJECT_FIELDS = frozenset({0, 1, 2, 3, 4})
OBJECT_NEEDS = frozenset({0, 1, 3})
GRID_RECORD_B = 16
# _agc.object.write_childcount publishes the child grid from lanes 0, 1 and 2, a count each. Apple's driver runs a
# threadgroup of fewer threads as it is. A driver that does so too takes this form (isim_recipe_accept).
GRID_LANES = 3
FEW_THREADS_FORM = "OT1"
# Metal's most payload bytes and object threads. The task mesh storage backs that payload (hk_m5_task_payload_limit).
MAX_PAYLOAD_B = 16384
MAX_OBJECT_THREADS = 1024
# Gen1 runs Borealis' own task stages in software, which Apple's object program cannot join. There the program
# runs as the render's hardware object stage instead, as on G17S (hk_cmd_draw.c hk_draw_mesh_gen1_object), for a
# driver that takes OBJECT_FORM (isim_recipe_accept). Whether the kernel binds the storage behind it is the
# driver's to check, which refuses the import by name otherwise. The payload slot, the child-grid record and the
# payload, fits GEN1_OBJECT_SLOT_B, the one slot size measured (AGX_VDM_GEN1_OBJECT_MAX_PAYLOAD_BYTES; an M3 Pro).
OBJECT_FORM = "OBJ1"
GEN1_OBJECT_SLOT_B = 1024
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
MESH_FIELDS = frozenset({0, 1, 2, 3, 4, 6, 8, 10, 11, 13, 22, 23, 25, 28})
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
DEGENERATE_CHIPS = frozenset({"g15s", "g16g", "g17p", "g17s"})
CULL_REFUSAL = ("mesh primitive_culled is not imported on this chip: its cull state is unproven here, and "
                "without it the culled primitives are drawn (mesh_tess.md)")
# Fields of the built-in outputs the driver's mesh link has no place for (hk_isim_mesh_link.h). Field 24, the per-primitive
# word write_uvb hands to the hardware, comes with the layer and the viewport as well as with the cull mask.
OUTPUT_FIELDS = {14: "[[point_size]]", 15: "[[clip_distance]]", 16: "[[viewport_array_index]]",
                 17: "[[render_target_array_index]]"}
# The accept-record form of a driver that sets that cull state (isim_recipe_accept).
CULL_FORM = "MSH2"
# A retained mesh constant program requires the gen1 loader and CPROG_FORM.
# G17S imports only stages with no remaining preamble (including the exact
# identity copy in extract.check_preamble). Object stages never run one.
CPROG_FORM = "MCP"
CPROG_CHIPS = frozenset({"g15s", "g16g", "g17p"})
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
    if len(lines) not in (3, 5):
        raise ValueError("invalid mesh descriptor")
    match = HEADER.fullmatch(lines[0])
    if not match or not lines[1].startswith("mesh: ") or not lines[2].startswith("frag: "):
        raise ValueError("unsupported mesh descriptor")
    limits = None
    if len(lines) == 5:
        limits = OBJECT_LIMITS.fullmatch(lines[4])
        if not lines[3].startswith("obj: ") or not limits:
            raise ValueError("unsupported mesh descriptor")
    depth, stencil, samples = (int(match[i]) for i in (2, 3, 4))
    state = path.with_suffix(".state").read_text().splitlines()
    if (len(state) != 3 + bool(limits) or state[1] != EMPTY_CONSTANTS
            or state[2] != f"Some({EMPTY_CONSTANTS})" or state[3:] not in ([], [EMPTY_CONSTANTS])):
        raise ValueError("unsupported mesh function constants")
    if not state[0].startswith("[") or not state[0].endswith("]"):
        raise ValueError("invalid color state")
    if samples not in (1, 2, 4, 8):
        raise ValueError("unsupported raster state")
    pipeline = {
        "mesh_function": lines[1][6:],
        "fragment_function": lines[2][6:],
        "raster_sample_count": samples,
        "color_attachments": colors(state[0][1:-1], json.loads(match[1])),
    }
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
        pipeline["object_function"] = lines[3][5:]
        for key, value in zip(("max_total_threads_per_object_threadgroup", "payload_memory_length",
                               "max_total_threadgroups_per_mesh_grid"), map(int, limits.groups())):
            if value:
                pipeline[key] = value
    return pipeline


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
    """bindings.decode() for a mesh program: the driver block's one constant, the mesh object's
    threadgroup address, becomes a literal of the address the importer chooses
    (object_offset())."""
    m = Table(metadata).table(0)
    ld = Table(linker).table(0)
    if ld.blob(2) != b"mesh" or ld.blob(7) != function.encode():
        raise ValueError("unexpected linked mesh program")
    limit = 2 * _value(m, 1)
    if limit > 512 or any(m.vector(i) for i in (6, 8, 12)):
        raise ValueError("unsupported mesh uniform layout")
    block = _value(m, 9)
    constants = {}
    heap = {}
    for e in m.tables(10):
        kind, index, offset = _value(e, 0), _value(e, 1), 4 * _value(e, 2)
        if kind == LOCAL_ARGUMENT_OFFSET and index == MESH_OBJECT and offset + 4 <= block:
            constants[offset] = "mesh_object"
        elif kind == IMAGE_HEAP_INDEX and index not in heap:
            heap[index] = offset
        else:
            raise ValueError(f"unsupported mesh driver constant {kind} index {index}")
    if list(constants.values()) != ["mesh_object"]:
        raise ValueError("mesh program without its mesh object constant")
    if heap:
        raise ValueError("mesh image heap indices are not imported yet")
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
        elif kind == 0 and not slot and block_start is None and source == 0 and 2 * count == block == 4:
            block_start = dest
            span["literal_hex"] = struct.pack("<I", object_offset(metadata)).hex()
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
    tables = {TEXTURE_TABLE: reads, SAMPLER_TABLE: samplers or constants}
    pointers = []
    for e in m.tables(4):
        relative = 2 * _value(e, 2)
        slot = _value(e, 1)
        if (_value(e, 0) != 5 or table_start is None or relative % 4 or 2 * relative + 8 > table_bytes
                or (slot >= 31 and not tables.get(slot))):
            raise ValueError("invalid mesh pointer table entry")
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
    if any(mask and slot not in named for slot, mask in tables.items()):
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
    the requesting driver would refuse it at import: a mesh stage off CPROG_CHIPS or for a driver without
    CPROG_FORM, and any object stage (isim_object_stage)."""
    if not spec["pre_size"]:
        return
    kept = f"{stage} program with a constant program the recipe keeps ({spec['pre_size']} bytes)"
    if stage != "mesh":
        raise ValueError(f"{kept}: the {stage} stage imports without one (mesh_tess.md)")
    if chip not in CPROG_CHIPS:
        raise ValueError(f"{kept}: not imported on this chip (mesh_tess.md)")
    if CPROG_FORM not in forms:
        raise ValueError(f"{kept} needs a driver that takes {CPROG_FORM} (mesh_tess.md)")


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


# The most vertices of Metal, and of both the mesh state (agx_vdm_m5_mesh_set_output_limits). Metal allows 512 primitives.
MAX_VERTICES = MAX_PRIMITIVES = 256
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
            ("bytes of the mesh object", info["object_bytes"], 16, MAX_THREADGROUP_B, 16),
            ("bytes past the mesh object", info["field28"], 0, MAX_THREADGROUP_B, 4),
            ("bytes of a primitive's record", info["primitive_bytes"], 0, MAX_STORAGE_B, 4),
            ("bytes of threadgroup memory", info["shared"], 0, MAX_THREADGROUP_B, 4)):
        if not least <= value <= most or value % step:
            raise ValueError(f"unsupported mesh limits: {value} {what} ({least} to {most}"
                             + (f" in steps of {step})" if step > 1 else ")"))
    # The driver draws no point without a [[point_size]] output (agx_ppp_hal300_graphics_core_pack), whose size Metal leaves
    # undefined, and such a draw would fail its whole command buffer.
    if info["topology"] not in TOPOLOGIES or info["topology"] == POINT:
        raise ValueError(f"unsupported mesh topology {TOPOLOGIES.get(info['topology'], info['topology'])}"
                         + (": without [[point_size]] a point has no size (mesh_tess.md)" if info["topology"] == POINT else ""))


def mesh_info(metadata, linker, chip=None):
    """The mesh table and launch sizes of a mesh program, checked."""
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
                field28=_value(t, 28), shared=_value(m, 28), reads_grid=23 in _present(t),
                culls=bool(cull))
    check_limits(info)
    outputs = [(e.blob(4), _value(e, 2), _value(e, 3)) for e in t.tables(13) if e.blob(4)]
    return info, outputs


def _named(entries):
    return [(e.blob(4), _value(e, 2), _value(e, 3)) for e in entries if e.blob(4)]


PRIMITIVE_ID = 0xFF
# The slots of the rasterizer's barycentric weights (linkage.BARY and BARY_LINEAR), and the specs that go with them.
WEIGHTS = {(8, 0, 2): (0xFE, 1), (8, 1, 2): (0xFD, 9)}


def mesh_varyings(outputs, inputs, ordinals, cf, words):
    """The mesh/fragment interface as a version-2 link blob (hk_isim_mesh.h).

    ``outputs`` and ``inputs`` are (name, offset in halfs, mode) of the mesh output list and the
    fragment input list. Mode-3 entries are per-primitive record fields the fragment program loads
    from memory: they take no output word and no coefficient, but both sides must agree on them.
    Every other input is a UVS word read through a coefficient register: CF kind 1 index k is the
    input ``ordinals[k]``. CF kind 0 is W, kind 6 Z and kind 7 the rasterizer-generated primitive
    coefficient, which with the PPP mesh primitive address enabled holds the primitive's record
    word offset in its storage page (agx_nir_gen1_mesh.c load_primitive_record()).

    Version 2: version, flags (2 W, 8 Z), UVS words, CF registers, binding count, then bindings
    in CF order as (physical slot or 0xFF for the primitive coefficient, mode * 4 + width - 1).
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
    flags = 0
    count = 0
    entries = bytearray()
    widths, weights = {}, set()
    has_w = False
    for kind, index, width, base in sorted(coefficients(cf), key=lambda item: item[3]):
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
    if count != cf.scalar(0) or set(widths) - {PRIMITIVE_ID} != set(used):
        raise ValueError("incomplete coefficient interface")
    # The mesh writes every output word; a word the fragment does not read still takes its UVS
    # place, so its width comes from the next offset.
    user = 0
    for j, (name, offset, mode) in enumerate(words_out):
        if offset != 2 * user:
            raise ValueError("non-contiguous UVS layout")
        nxt = words_out[j + 1][1] // 2 if j + 1 < len(words_out) else words - 4
        width = nxt - user
        if not 1 <= width <= 4 or widths.get((name, offset, mode), width) != width:
            raise ValueError("unsupported output width")
        if (name, offset, mode) not in widths:
            raise ValueError("mesh output not read by the fragment program")
        user += width
    if words != 4 + user:
        raise ValueError("mesh vertex size disagrees with linked outputs")
    header = bytes((2, flags, words, count, len(entries) // 2))
    return header + bytes(entries)


def mesh_linkage(directory, chip, info):
    """Launch sizes, the version-2 link blob and whether the primitive address is linked."""
    from linkage import coefficients as _c, launch
    root = Table((directory / f"{chip}.mesh.GPU_LD_MD").read_bytes())
    mesh_table = root.table(9)
    fs = Table((directory / f"{chip}.fragment.GPU_METADATA").read_bytes())
    fragment = Table((directory / f"{chip}.fragment.GPU_LD_MD").read_bytes()).table(5)
    cf = fs.table(2)
    linked = Table((directory / f"{chip}.fragment.GPU_METADATA_2").read_bytes(), 32)
    if cf.scalar(0) != linked.scalar(1) or _c(cf) != _c(linked):
        raise ValueError("linked coefficient allocation changed")
    outputs = _named(mesh_table.tables(13))
    inputs = _named(fragment.tables(3))
    ordinals = [unpack_from("<I", fragment.data, q)[0] for q in fragment.vector(2)]
    blob = mesh_varyings(outputs, inputs, ordinals, cf, info["words"])
    names = [n for n, _, _ in outputs]
    address = PRIMITIVE_ADDRESS in names
    if address != bool(info["primitive_bytes"]):
        raise ValueError("per-primitive records without their address word")
    ms = Table((directory / f"{chip}.mesh.GPU_METADATA").read_bytes()).table(0)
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
    sources = {"mesh": (capture / "1-vert.metallib").read_bytes(),
               "fragment": (capture / "1-frag.metallib").read_bytes()}
    if "object_function" not in pipeline:
        return sources
    both = sources["mesh"]
    n = unpack_from("<I", both, 4)[0] if len(both) >= 8 else 0
    if both[:4] != LIBRARIES or not n or 8 + n >= len(both):
        raise ValueError("object pipeline request without both libraries")
    return {"object": both[8 + n:], "mesh": both[8:8 + n], "fragment": sources["fragment"]}


def check_object(chip, forms, threads=MAX_OBJECT_THREADS):
    """Refuse, by name, an object function the requesting driver would not import: with a maximum of fewer ``threads``
    than GRID_LANES for a driver without FEW_THREADS_FORM, and on a gen1 chip for a driver
    without OBJECT_FORM (hk_isim_mesh.h isim_import_object_mesh)."""
    if threads < GRID_LANES and FEW_THREADS_FORM not in forms:
        raise ValueError(f"object threadgroups of fewer than {GRID_LANES} threads need a driver that takes "
                         f"{FEW_THREADS_FORM} (mesh_tess.md)")
    if chip == "g17s":
        return
    if OBJECT_FORM not in forms:
        raise ValueError(f"object functions on this chip need a driver that takes {OBJECT_FORM} "
                         "(its hardware object stage, mesh_tess.md)")


def object_slot(chip, payload):
    """The payload slot of an object program with ``payload`` bytes, the child-grid record and the payload,
    checked against the storage behind it on ``chip``: M5's task mesh storage, or on gen1 the one slot size
    measured (GEN1_OBJECT_SLOT_B)."""
    if payload > MAX_PAYLOAD_B:
        raise ValueError(f"object payload of {payload} bytes past Metal's {MAX_PAYLOAD_B}")
    slot = GRID_RECORD_B + (payload + 3 & ~3)
    if chip != "g17s" and slot > GEN1_OBJECT_SLOT_B:
        raise ValueError(f"object payload slot of {slot} bytes past the {GEN1_OBJECT_SLOT_B} measured (mesh_tess.md)")
    return slot


def object_info(metadata, linker, pipeline, chip, reads_grid=False):
    """Payload bytes, threads and threadgroup bytes of an object program, checked. ``reads_grid``: its mesh function takes
    [[threadgroups_per_grid]]. The threadgroup bytes are
    GPU_METADATA field 28, 16-aligned: all the threadgroup memory the program uses, the store of the child grid
    that write_childcount publishes included (16 bytes in the suite's objects, whose functions declare none).
    No object table field lies past it, as mesh table field 28 does past a mesh object (allocation())."""
    root = Table(linker)
    if _present(root) != {0, 8}:
        raise ValueError("unexpected object linker tables")
    t = root.table(8)
    v = {f: _value(t, f) for f in _present(t)}
    if not OBJECT_NEEDS <= set(v) <= OBJECT_FIELDS or v[0] != 8 or v[1] != 8 or v[3] not in (1, 2, 4, 8, 16):
        raise ValueError(f"unsupported object table {v}")
    info = dict(payload=v.get(2, 0) - GRID_RECORD_B * reads_grid, threads=v.get(4, MAX_OBJECT_THREADS),
                shared=(_value(Table(metadata).table(0), 28) + 15) & ~15)
    declared = pipeline.get("payload_memory_length", info["payload"])
    if info["payload"] < 0 or declared != info["payload"]:
        raise ValueError(f"object payload of {info['payload']} bytes in a pipeline that names {declared}")
    object_slot(chip, info["payload"])
    if not 1 <= info["threads"] <= MAX_OBJECT_THREADS or info["shared"] > MAX_THREADGROUP_B:
        raise ValueError(f"object threadgroup of {info['threads']} threads and {info['shared']} bytes: 1 to "
                         f"{MAX_OBJECT_THREADS} threads and {MAX_THREADGROUP_B} bytes are imported")
    return info


def compile_mesh(chip, capture, out, mesa):
    """Compile request ``1`` of ``capture`` into ``out``; returns (pipeline, row)."""
    from relocate import isa, move, pixel_loader, pixel_scan
    path = capture / "1.txt"
    pipeline = descriptor(path)
    if "object_function" in pipeline:
        from dynamic import accepted
        check_object(chip, accepted(capture / "1.accept")[0],
                     pipeline.get("max_total_threads_per_object_threadgroup", MAX_OBJECT_THREADS))
    sources = libraries(capture, pipeline)
    kinds = {"object": OBJECT_TYPE, "mesh": MESH_TYPE, "fragment": FRAGMENT_TYPE}
    row = {"id": "1", "stages": {}}
    for stage, data in sources.items():
        name = pipeline[f"{stage}_function"]
        air = function_air(data, kinds[stage], name)
        if stage == "mesh":
            air = degenerate(out, air, chip, name)
        (out / f"{stage}.air").write_bytes(air)
        row["stages"][stage] = {"function": name, "library_sha256": sha256(data).hexdigest()}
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
    arch = "agx3c" if chip == "g17s" else "agx3b"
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
                raise ValueError("object textures and samplers are not imported yet")
            layout = {"staging_bytes": Table(metadata["GPU_METADATA"]).table(0).scalar(38),
                      **object_info(metadata["GPU_METADATA"], metadata["GPU_LD_MD"], pipeline, chip, grid)}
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


def object_section(out, chip, info, first, mesa, pipeline):
    """(OBJ1 section, buffer slots) of an object stage whose buffers start at binding ``first``.

    The section is the object stage's own vertex-only ISR1 recipe framed as a driver blob (chip,
    u32 bytes, recipe, OBJECT_LINK), its program image, then OBJECT_MAGIC and u32 payload bytes
    (the child-grid record and the payload), object threads, threadgroup bytes, recipe bytes and
    image bytes; object_memory() follows them."""
    from dynamic import encode
    from linkage import launch
    from recipes import stage as recipe_stage
    # The recipe loads the offset of a threadgroup argument as a literal zero, which the runtime writes.
    ranges = info["bindings"]["ranges"]
    arguments = [(r["threadgroup_offset"], r["start_halfs"]) for r in ranges if "threadgroup_offset" in r]
    plain = [dict(start_halfs=r["start_halfs"], size_halfs=2, literal_hex=bytes(4).hex()) if "threadgroup_offset" in r else r
             for r in ranges]
    info = info | {"bindings": info["bindings"] | {"ranges": plain}}
    spec, image, bindings, masks, _ = recipe_stage(out, chip, "object", info, first, 0, {}, mesa, pipeline)
    if masks != (0, 0):
        raise ValueError("object textures and samplers are not imported yet")
    check_constant_program("object", spec, chip, frozenset())
    sizes = launch(Table((out / f"{chip}.object.GPU_METADATA").read_bytes()).table(0))
    for field in ("gprs", "staging", "pre_gprs", "pre_staging", "scratch", "pre_scratch"):
        spec[field] = int(sizes.get(field, 0))
    abi = encode([spec], [], [], 1, first + len(bindings), 0, 0, 0)
    layout = info["layout"]
    words = (object_slot(chip, layout["payload"]), layout["threads"], layout["shared"], len(abi), len(image))
    section = (chip.encode("ascii") + struct.pack("<I", len(abi)) + abi + OBJECT_LINK + image
               + OBJECT_MAGIC + struct.pack(f"<{len(words)}I", *words))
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
        info, _ = mesh_info(metadata["GPU_METADATA"], metadata["GPU_LD_MD"], chip)
        if info["culls"] and CULL_FORM not in accept[0]:
            raise ValueError(f"mesh primitive_culled needs a driver that takes {CULL_FORM} "
                             "(its cull state)")
        sizes, link, address = mesh_linkage(out, chip, info)
        if {0xFE, 0xFD} & set(link[5::2]):
            check_barycentric(accept)
        threads = _value(Table(metadata["GPU_LD_MD"]).table(0), 31) or 1024
        if imageblock_struct(out, chip, pipeline, False, accept) != (0, 0):
            raise ValueError("an explicit imageblock in the fragment function of a mesh pipeline is not imported "
                             "(mesh_tess.md)")
        tiles = TILES in accept[1] and not core_colours(pipeline, row["stages"]["fragment"]["layout"])
        slots, resources, specs, images = [], [], [], []
        stored = None
        objects = b""
        for index, (name, key) in enumerate((("mesh", "ms"), ("fragment", "fs"))):
            spec, image, bindings, masks, lanes = recipe_stage(
                out, chip, name, row["stages"][name], len(slots),
                sum(x.bit_count() + y.bit_count() for x, y in resources), {}, mesa, pipeline, tiles=tiles)
            if name == "mesh":
                check_constant_program(name, spec, chip, accept[0])
            else:
                stored = lanes
            for field in ("gprs", "staging", "pre_gprs", "pre_staging", "scratch", "pre_scratch"):
                spec[field] = int(sizes[key].get(field, 0))
            specs.append(spec)
            images.append(image)
            resources.append(masks)
            slots.extend((index, i) for i in bindings)
        pixels = pixel_state(out, chip, row, pipeline, stored, dynamic=True, tiles=tiles)
        if "object" in row["stages"]:
            objects, bindings = object_section(out, chip, row["stages"]["object"], len(slots), mesa, pipeline)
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
