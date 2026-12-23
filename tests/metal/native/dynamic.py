"""Portable binary encoding of the two inspected stages from recipes.stage.

ISR2 (see ISR2.md) wraps the ISR1 body as record CORE and adds typed records.
Little-endian integers, format IDs independent of Gallium numbering, counted
lists without padding. It carries no code, references or addresses.
"""
import json
import re

from bindings import loader_partitions
from struct import pack

# ISR2 record tags. Each owner encodes its own payload; see ISR2.md.
CORE, TARGETS, DEPTH, PIXEL, VERTEX, ARGUMENTS = 0x01, 0x10, 0x11, 0x12, 0x20, 0x30
# Record TILES (no payload): the fragment's colour tile accesses sit at
# TARGETS' tile offsets, Apple's layout; the driver moves them at link.
TILES = 0x13
# Record DISPATCH (tile.py, owner mtl4n-tile): the fragment stage is a tile
# function and the vertex stage the worker's own isim_tile_vertex; the driver
# draws the pair only through isim_cmd_dispatch_tile (hk_isim_tile.h).
# u8 version 1, u8 flags (1: threadgroupSizeMatchesTileSize).
DISPATCH = 0x14
# A private, cleared R32Uint tile slot for an explicit imageblock word.
IMAGEBLOCK = 0x15
# Load binding of the four blend-colour floats (ISIM_LOAD_BLEND_CONSTANT) and
# the PIXEL flag of a recipe that reads them (ISIM_RECIPE_BLEND_CONSTANT).
BLEND_CONSTANT = 253
RECIPE_BLEND_CONSTANT = 1 << 7
SAMPLING = 0x31
# TESS: the vertex stage is a post-tessellation vertex program (mesh_tess.md); u8 domain, 0 triangle,
# 1 quad. Its draws go through isim_cmd_draw_patches (hk_isim_tess.h) and nothing else.
# Then, for [[stage_in]] control points or per-patch data, u8 count and (u8 binding, u32 bytes per
# patch) per layout, which the patch draw checks against the bound buffers.
TESS = 0x21
FUNCTIONS = 0x39
# Record IMAGES (owner render, images.py): the fragment writes textures with
# imgwci through pointer code IMAGE_TABLE, Apple's slot 50: one PBE descriptor
# per position of its texture table (slot 49), every texture the stage reads
# or writes in Metal slot order. u8 version 1, then u32 the written textures
# as Metal slots, a subset of the fragment's textures. Version 2, where one is
# not written as a 2D (or 1D) texture: then u32 those written as an array, as a
# cube, as a 3D texture (accept form IMT). The driver fills a
# written position from the texture's storage descriptor and every other one
# with a null PBE. Present exactly when the fragment's pointer table has
# IMAGE_TABLE; needs PIXEL flag WRITES_MEMORY (FW).
IMAGES, IMAGE_TABLE = 0x32, 50
# Record PREAMBLE (owner compute-dylib): constant program inputs past u63, seven
# u64 words per stage (halves 64..511), which CORE's 64-bit live mask cannot name.
PREAMBLE, PREAMBLE_WORDS = 0x38, 7
# Load bindings 248..252 belong to owner (f): 248 is the vertex element count
# that bounds the vertex ID (vertex.py). 249 fills Apple's AttributeStride
# words (vertex.py, bindings.ATTRIBUTE_STRIDE): one literal byte per 32-bit
# word, the dense vertex binding whose bind stride (the Vulkan binding stride
# the runtime binds as dynamic state) fills it, or 255 for zero. Vertex stage
# only; a driver takes it, and record VERTEX's BIND_STRIDE, with form VA, and
# record TESS's PATCH_BIND_STRIDE (a post-tessellation vertex function) with TA.
LOAD_VERTEX_COUNT = 248
LOAD_ATTRIBUTE_STRIDE = 249
# Load binding 239 (mesh.py, mesh_tess.md): the mesh stage's 4 uniform halves take the address of
# the draw's {x, y, z} threadgroup grid, where a mesh program that reads threadgroups_per_grid
# finds it (agx3_patch.grid_patch). In the object stage of G17S (form OGS) offset 0 is the same, and offset
# MESH_GRID_THREADS the address of the {x, y, z} threads of the object threadgroups (mesh.object_grid).
LOAD_MESH_GRID, MESH_GRID_THREADS = 239, 8
# Load binding 238 (tile.py): 2 uniform halves of a tile function take the byte offset the
# application gave its [[threadgroup(n)]] argument, the argument record DISPATCH v4 names.
LOAD_THREADGROUP_OFFSET = 238
# Dense buffer slots of both stages, bound as Vulkan vertex bindings
# (AGX_MAX_VBUFS), and entries of one stage's pointer table. Load binding
# codes below MAX_BUFFERS name dense buffers.
MAX_BUFFERS = MAX_POINTERS = 32
# Record BUFFERS (owner l): Metal allows 31 buffers per stage, 62 dense
# buffers in all. Those past the MAX_BUFFERS vertex bindings are pushed: the
# draw writes each one's address word (metal2vulkan's FieldValue::BufferAddress,
# the address less 2^31) into the push window after the resource IDs, 8 bytes
# each from the next multiple of 8 (pushed_offset()). Pointer code
# PUSHED_BUFFER + k names pushed buffer k; no load reads one.
BUFFERS, PUSHED_BUFFER, STAGE_BUFFERS = 0x03, 128, 31
MAX_PUSHED = 2 * STAGE_BUFFERS - MAX_BUFFERS
# Uniform loads of one stage (ISIM_MAX_LOADS in hk_isim.h): the driver's
# launch holds the pointer table, the packed vertex clamp and one range per
# load, bounded by its loader patch plan. A driver that does not accept UL
# takes LEGACY_LOADS.
MAX_LOADS, LEGACY_LOADS = 26, 12
# Bytes a literal load (binding 255) or a CONSTANT_DATA load carries
# (ISIM_MAX_LOAD_DATA in hk_isim.h): a literal up to the stage's 512 uniform
# halves, constant data up to MAX_LOAD_DATA. Past LEGACY_LOAD_DATA (the
# driver's isim_load.literal) only for a driver that accepts LD.
MAX_LOAD_DATA, LEGACY_LOAD_DATA, MAX_UNIFORMS = 64 * 1024, 128, 512
# Pointer code of the dynamic library call record (owner compute-dylib,
# ISIM_POINTER_CALL_RECORD): 64 zero bytes, for drivers that accept RC.
CALL_RECORD = 254

# PIXEL.flags, the ISIM_RECIPE_* bits of hk_isim.h.
WRITES_DEPTH, WRITES_STENCIL, WRITES_SAMPLE_MASK = 1 << 0, 1 << 1, 1 << 2
ALPHA_TO_COVERAGE, ALPHA_TO_ONE, PER_SAMPLE, DISCARD = 1 << 3, 1 << 4, 1 << 5, 1 << 6
# The fragment stores to device buffers (ISIM_RECIPE_WRITES_MEMORY, accept
# form FW) and tests late, or with ISIM_RECIPE_EARLY_TESTS before the stores
# (Apple's depth mode UNCHANGED). Early tests, or a depth or stencil
# attachment under either, take accept form FD.
WRITES_MEMORY, EARLY_TESTS = 1 << 8, 1 << 9
# The fragment owns the gate and every pixel class: Apple's loader releases
# none (GPU_METADATA_2 root field 1 absent, release 0), so the driver's loader
# has no PIXREL. For drivers that accept PO (check_owned), and with EARLY_TESTS
# OE (recipes.owned_writes).
OWNS_PIXEL = 1 << 10
# A vertex, mesh or object function stores to device buffers
# (ISIM_RECIPE_VERTEX_WRITES_MEMORY). For drivers that accept VW
# (check_vertex_writes).
VERTEX_WRITES_MEMORY = 1 << 11
# Fragment pointer to the viewport depth-range table (Apple slot 35), one of
# the depth/stencil/sample load bindings reserved for owner (d).
DEPTH_RANGE = 244
SAMPLES = (1, 2, 4, 8)

# Argument buffers (owner g, load bindings 240..243). HEAP_INDEX words are
# heap indices of bound resources (heap mode); CONSTANT_DATA writes the
# address of its inline bytes. Pointer slots 47 and 52 are the texture and
# sampler heaps that heap-mode stages index with gpuResourceID low words.
HEAP_INDEX, CONSTANT_DATA = 240, 241
TEXTURE_HEAP, SAMPLER_HEAP = 47, 52
# IH: read-only bound fragment textures use the same resource ID in the
# texture heap and the set's 64-bit per-texture information heap.
INFO_HEAP = 51
# Resource IDs pushed per draw, both stages together, in dense order (vertex
# textures, vertex samplers, fragment textures, fragment samplers): 8 bytes
# each while there are at most WIDE_RESOURCES, else a texture's 4-byte low
# word and a sampler's whole ID, whose high word is its Metal state; at most
# RESOURCE_WORDS of them, in the driver's 256-byte push window
# (metal2vulkan render/agx/resources.rs, isim_push_offset()).
WIDE_RESOURCES, RESOURCE_WORDS, PUSH_WINDOW = 16, 64, 256


def push_bytes(specs, pushed=0):
    """The push bytes the draw's resource IDs take, the last written whole,
    then its ``pushed`` buffer addresses (pushed_offset())."""
    counts = [(s["textures"].bit_count(), s["samplers"].bit_count()) for s in specs]
    step = 8 if sum(t + s for t, s in counts) <= WIDE_RESOURCES else 4
    at = end = 0
    for textures, samplers in counts:
        for size in [step] * textures + [8] * samplers:
            at, end = at + size, at + 8
    return -(-end // 8) * 8 + 8 * pushed if pushed else end


def pushed_offset(specs, k):
    """The push offset of pushed buffer k's 8-byte address word: after the
    resource IDs, from the next multiple of 8 (isim_pushed_buffer_offset())."""
    return push_bytes(specs, k + 1) - 8


def dense_code(position):
    """The pointer or load code of dense buffer ``position``: a vertex
    binding below MAX_BUFFERS, else the pushed buffer code."""
    if not 0 <= position < 2 * STAGE_BUFFERS:
        raise ValueError("more dense buffers than Metal binds")
    return position if position < MAX_BUFFERS else PUSHED_BUFFER + position - MAX_BUFFERS


def buffers_record(dense):
    """Record BUFFERS: u8 count of the ``dense`` buffers past the vertex
    bindings, which the draw pushes. Present exactly when there are any."""
    pushed = dense - MAX_BUFFERS
    if pushed > MAX_PUSHED:
        raise ValueError("more dense buffers than Metal binds")
    return [(BUFFERS, bytes([pushed]))] if pushed > 0 else []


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
                         r"(?:, \.offset = (\d+))?(?:, \.literal = (\{[\d, ]+\}))?", item)
        if not m:
            raise ValueError("invalid uniform load")
        start, size, binding = map(int, m.groups()[:3])
        offset = int(m[4] or 0)
        literal = b""
        if binding == 255 and m[5] and not m[4] and size <= MAX_UNIFORMS:
            literal = bytes(_values(m[5], 2 * size))
        elif binding in (254, HEAP_INDEX, LOAD_ATTRIBUTE_STRIDE) and m[5] and not m[4] and size % 2 == 0 and size <= 64:
            # Texture resource indices: one dense-table position per word.
            literal = bytes(_values(m[5], size // 2))
        elif (binding == CONSTANT_DATA and m[4] and m[5] and size == 4
              and 0 < offset <= MAX_LOAD_DATA and not offset % 4):
            # A pointer to `offset` inline bytes.
            literal = bytes(_values(m[5], offset))
        elif not (binding in (45, LOAD_VERTEX_COUNT, BLEND_CONSTANT, LOAD_MESH_GRID,
                              LOAD_THREADGROUP_OFFSET) and not m[4] and not m[5]
                  or binding == LOAD_MESH_GRID and offset == MESH_GRID_THREADS and not m[5]
                  or binding < MAX_BUFFERS and m[4]):
            raise ValueError("invalid load source")
        yield start, size, binding, offset, literal


def _stage(s, buffers, first, vertex, packed, pushed=0):
    digest = json.loads(s["digest"])
    if not re.fullmatch("[0-9a-f]{64}", digest):
        raise ValueError("invalid stage digest")
    size, entry, pre = s["size"], s["entry"], s["pre_size"]
    live = _u64(s["live"])
    high = s.get("live_high", [0] * PREAMBLE_WORDS)
    if len(high) != PREAMBLE_WORDS or any(not 0 <= w < 1 << 64 for w in high):
        raise ValueError("invalid preamble inputs")
    full = live | sum(w << 64 * (i + 1) for i, w in enumerate(high))
    uniforms = s["uniforms"]
    nt, ns = s["textures"].bit_count(), s["samplers"].bit_count()
    if (not 0 <= pre <= entry < size or (size | entry | pre | uniforms) & 1
            or bool(entry) != bool(pre) or (full and not pre)
            or not 0 < s["gprs"] <= 256 or not int(bool(pre)) <= s["pre_gprs"] <= 256
            or max(s["scratch"], s["pre_scratch"]) > 4096 or uniforms > 512
            or s["samplers"] >> 16 or first != s["first"] or first + nt + ns > RESOURCE_WORDS
            or s["ptr_count"] > MAX_POINTERS or s["load_count"] > MAX_LOADS or s["constant_count"] > 16):
        raise ValueError("invalid native stage limits")
    pointers = _values(s["pointers"], s["ptr_count"])
    constants = _values(s["constants"], s["constant_count"], _u64)
    images = s.get("images", 0)
    if INFO_HEAP in pointers:
        named = set()
        for _, _, binding, _, literal in _loads(s["loads"], s["load_count"]):
            if binding == HEAP_INDEX:
                raise ValueError("indirect indices with fragment info heap")
            if binding == 254:
                named.update(c for c in literal if c != 255)
        if (vertex or not nt or TEXTURE_HEAP not in pointers or named != set(range(nt))
                or set(pointers) - {TEXTURE_HEAP, INFO_HEAP, 53, 255}):
            raise ValueError("invalid fragment info heap")
    if (any(b >= buffers and b not in (TEXTURE_HEAP, 49, SAMPLER_HEAP, 53, CALL_RECORD, 255)
            and not (vertex and b == 45) and not (not vertex and b in (DEPTH_RANGE, IMAGE_TABLE, INFO_HEAP))
            and not PUSHED_BUFFER <= b < PUSHED_BUFFER + pushed
            for b in pointers)
            or (49 in pointers and not nt) or (53 in pointers and not (ns or constants))
            or (IMAGE_TABLE in pointers) != bool(images) or images & ~s["textures"]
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
    if s.get("record_pointers"):
        # Record FUNCTIONS carries this stage's pointer table instead.
        base, count = s["record_pointers"]
        if pointers or vertex or not 0 < count <= 32:
            raise ValueError("invalid function table pointers")
        reserve(base, count * 4)
    if packed and vertex:
        if pointers != [0] or s["ptr_base"] or entry:
            raise ValueError("invalid packed vertex table")
        reserve(4, 2)
    for start, count, binding, offset, literal in _loads(s["loads"], s["load_count"]):
        if ((binding != CONSTANT_DATA and offset & 3)
                or (binding in (45, LOAD_VERTEX_COUNT) and (not vertex or count != 2))
                or (binding == BLEND_CONSTANT and (vertex or count != 8))
                or (binding == LOAD_MESH_GRID and (not vertex or count != 4))
                or (binding == LOAD_THREADGROUP_OFFSET and (vertex or count != 2))
                or (binding < MAX_BUFFERS and binding >= buffers)
                or (binding == 254 and any(c != 255 and c >= nt for c in literal))
                or (binding == LOAD_ATTRIBUTE_STRIDE and (not vertex or any(c != 255 and c >= buffers
                                                                            for c in literal)))
                or (binding == HEAP_INDEX and any(c != 255 and not (c < nt or 0x40 <= c < 0x40 + ns)
                                                  for c in literal))):
            raise ValueError("invalid uniform binding")
        reserve(start, count)
        result.extend(pack("<HHBI", start, count, binding, offset))
        result.extend(literal)
    if full & ~used:
        raise ValueError("unbound preamble input")
    return result


def tess_record(tessellation, layouts=()):
    """u8 domain (0 triangle, 1 quad); with per-patch stage_in layouts (vertex.patch_layouts) then
    u8 count and per layout u8 dense buffer binding, u32 bytes per patch."""
    if not layouts:
        return bytes([int(tessellation["quads"])])
    if len(layouts) > 31 or any(not 0 <= b < 32 or not 0 < n < 1 << 32 for b, n in layouts):
        raise ValueError("invalid tessellation layouts")
    return bytes([int(tessellation["quads"]), len(layouts)]) + b"".join(pack("<BI", b, n) for b, n in layouts)


def images_record(specs):
    """Record IMAGES: u8 version 1, u32 the fragment's written textures
    (Metal slots); or version 2 and three masks more, images.Types. Present
    exactly when the fragment writes textures."""
    if specs and specs[0].get("images"):
        raise ValueError("unsupported vertex texture writes")
    written = specs[1].get("images", 0) if len(specs) > 1 else 0
    if not written:
        return []
    types = specs[1].get("image_types", (0, 0, 0))
    layered, cube, volume = types
    if (layered | cube | volume) & ~written or (layered | cube) & volume:
        raise ValueError("invalid types of the written textures")
    return [(IMAGES, pack("<B4I", 2, written, *types) if any(types) else pack("<BI", 1, written))]


def heaps(spec):
    """Bit 0: texture heap, bit 1: sampler heap, bit 2: fragment info heap."""
    pointers = _values(spec["pointers"], spec["ptr_count"])
    return (int(TEXTURE_HEAP in pointers) | int(SAMPLER_HEAP in pointers) << 1
            | int(INFO_HEAP in pointers) << 2)


def arguments(specs):
    """Record ARGUMENTS: u8 version 1, then the heap bits of the vertex and the
    fragment stage. Present exactly when a stage reads a heap."""
    flags = [heaps(s) for s in specs] + [0] * (2 - len(specs))
    return [(ARGUMENTS, bytes([1, *flags]))] if any(flags) else []


def preamble(specs):
    """Record PREAMBLE: per stage (vertex, fragment), the constant program's
    input halves 64..511 as seven u64 words (bit i of word w is half
    64 * (w + 1) + i). Present exactly when a stage reads such a half."""
    words = [s.get("live_high", [0] * PREAMBLE_WORDS) for s in specs]
    words += [[0] * PREAMBLE_WORDS] * (2 - len(words))
    if any(len(w) != PREAMBLE_WORDS or not all(0 <= x < 1 << 64 for x in w) for w in words):
        raise ValueError("invalid preamble inputs")
    if not any(map(any, words)):
        return []
    return [(PREAMBLE, pack(f"<{2 * PREAMBLE_WORDS}Q", *words[0], *words[1]))]


def record(tag, payload):
    if not 0 < tag < 64 or len(payload) > 0xffff:
        raise ValueError("invalid ISR2 record")
    return pack("<BH", tag, len(payload)) + bytes(payload)


def container(core, records=()):
    """ISR2: u8 record count, CORE first, then at most one record per tag.

    A recipe without extra records keeps the ISR1 form, which every deployed
    driver decodes; ISR2 appears only when a record needs it."""
    if not records:
        return b"ISR1" + bytes(core)
    tags = [tag for tag, _ in records]
    if CORE in tags or len(set(tags)) != len(tags) or len(records) > 254:
        raise ValueError("invalid ISR2 records")
    body = record(CORE, core) + b"".join(record(tag, payload) for tag, payload in records)
    return b"ISR2" + bytes([1 + len(records)]) + body


def colour_partitions(written):
    """The colour partitions (pixel class pairs) of the written slots: slot
    s < 3 in partition s, every later slot in partition 0
    (agx3_g17p_mrt_class_pair; Apple's gap-0-3-7 releases 0x2f3 and gap-2-5
    0x233, not slot mod 3). isim_colour_partitions in hk_isim.h."""
    return (written & 7) | (1 if written & ~7 else 0)


def release_ok(written, release):
    """Apple's pixel release for a fragment that stores the colour slots in
    ``written``: gate bit 9; from bit 2, two bits per colour partition, which
    the loader releases unless the fragment orders that partition itself
    (bindings.loader_mask); bits 0-1 for coverage (clear bit 0: sample mask;
    both clear: the fragment keeps class 1 too, and orders a colour). 0 is a pipeline with no fragment
    stage. The ordered partitions need not be the written slots: a read-only
    [[color(n)]] and raster_order_group(n) order other partitions."""
    if not release:
        return not written
    try:
        partitions = loader_partitions(release)
    except ValueError:
        return False
    if not written:
        return not release & ~0x2ff and release & 0xfc == 0xfc and (release & 3) in (2, 3)
    return bool(partitions)


def isr1_colours(formats, masks, classes):
    """Whether CORE alone describes the colour slots, as a driver without record
    TARGETS reads them: one or two FORMATS, the masks it knows, and every
    masked slot written."""
    return bool(len(formats) in (1, 2) and len(masks) == len(formats)
                and all(f in FORMATS[1:] for f in formats)
                and all(m in (0, 1, 2, 15) or (m == 3 and f == FORMATS[3]) for m, f in zip(masks, formats))
                and classes == sum(1 << i for i, mask in enumerate(masks) if mask))


def accepted(path):
    """The recipe forms a requesting driver takes, from its accept record
    (isim_recipe_accept: container magics, then ISR2 record tags in hex).
    A request without one comes from a driver that takes ISR1 alone."""
    if not path.exists():
        return frozenset({"ISR1"}), frozenset()
    tokens = path.read_bytes().decode("ascii").split()
    tag = re.compile("[0-9a-f]{2}").fullmatch
    forms = frozenset(t for t in tokens if not tag(t))
    return forms, frozenset(int(t, 16) for t in tokens if tag(t))


def tile_strip(chip, accept):
    """Whether a driver draws a tile function as a strip (DISPATCH v2): form TQ, which drivers from before one build
    for all chips also name where they lack the passes behind it. A driver that has them on every chip adds TQ3."""
    forms, tags = accept
    return DISPATCH in tags and "TQ" in forms and (chip == "g15s" or "TQ3" in forms)


def tile_compute(chip, accept):
    """Whether a driver resumes a pass around a tile function that runs as a kernel (tile_air.py): form
    TC, DISPATCH flag 2 beside the strip."""
    return tile_strip(chip, accept) and "TC" in accept[0]


def tile_plain(chip, accept):
    """Whether a tile function that tile_air.py does not split is known to have no barrier and no
    threadgroup memory, and the driver (form TR) takes one that stores no colour, or the explicit
    imageblock word."""
    return tile_compute(chip, accept) and "TR" in accept[0]


def tile_samples(chip, accept):
    """Whether a driver draws a tile function in a pass with several samples a pixel: form TMS, DISPATCH v1. Such a
    driver has tile_plain() too, so tile_air.py has seen every function that needs its threads together."""
    return tile_plain(chip, accept) and "TMS" in accept[0]


def tile_samples_once(chip, accept):
    """Whether that draw runs the function once for each pixel: form TM1. With an older driver the hardware cuts the
    triangle inside the pass, and the function runs twice in some pixels (tile.md, "Several samples a pixel")."""
    return tile_samples(chip, accept) and "TM1" in accept[0]


def tile_layers(chip, accept):
    """Whether a driver draws a tile function in every layer of a layered pass: form TLA, DISPATCH flag 4. Such a driver
    has tile_plain() too, so tile_air.py has seen every function that needs its threads together."""
    return tile_plain(chip, accept) and "TLA" in accept[0]


def tile_local(chip, accept):
    """How a driver wants a tile function with barriers drawn (DISPATCH v4), or 0 for one that
    takes none: 1 the triangle, 2 the strip. A driver of a chip with the strip names one of them,
    as TG1 or TG2."""
    forms = [n for n in (1, 2) if f"TG{n}" in accept[0]]
    return forms[0] if tile_strip(chip, accept) and len(forms) == 1 else 0


def check_linkage(blob, accept):
    """Refuse, by name, a linkage blob version the requesting driver cannot
    decode. Every driver takes version 1; later versions are named L<n>."""
    version = blob[0] if blob else 1
    if version != 1 and f"L{version}" not in accept[0]:
        raise ValueError(f"driver accepts linkage 1, worker emits linkage {version}")
    if version == 2 and {0xF4, 0xF5} & set(blob[7::2]):
        check_barycentric(accept)
    codes = blob[7::2] if version == 2 else b""
    # Z has its place behind 1/W, or first without it. Behind anything else it needs a driver that says CO.
    if 0xF1 in codes and codes.index(0xF1) != int(codes[0] == 0xF0) and "CO" not in accept[0]:
        raise ValueError("driver accepts no depth coefficient behind other bindings (CO)")


def check_barycentric(accept):
    """Refuse, by name, a fragment that reads [[barycentric_coord]] for a driver whose linkage blobs have no code for the
    rasterizer's weights."""
    if "BC" not in accept[0]:
        raise ValueError("driver accepts no barycentric coordinates (BC)")


def check_colourless(accept):
    """Refuse, by name, a fragment without colour (CORE classes 0 with a
    loader release) for a driver that reads such a CORE as vertex-only."""
    if "FZ" not in accept[0]:
        raise ValueError("driver accepts no fragment without colour (FZ)")


def check_fragment_writes(accept, flags=WRITES_MEMORY, attachment=False):
    """Refuse, by name, a fragment that stores to device memory for a driver
    that would not know the draw writes memory (FW), or that would not test
    it where Apple's depth mode does: before the stores (EARLY_TESTS), or
    against a depth or stencil attachment (FD)."""
    if "FW" not in accept[0]:
        raise ValueError("driver accepts no fragment memory writes (FW)")
    if (flags & EARLY_TESTS or attachment) and "FD" not in accept[0]:
        raise ValueError("driver accepts no fragment memory writes under Apple's depth mode (FD)")


def check_vertex_writes(accept):
    """Refuse, by name, a vertex, mesh or object function that stores to device
    memory for a driver that would not know the draw writes memory (VW)."""
    if "VW" not in accept[0]:
        raise ValueError("driver accepts no vertex, mesh or object memory writes (VW)")


def check_texture_writes(accept, types=(0, 0, 0)):
    """Refuse, by name, a fragment that writes textures (record IMAGES,
    pointer code IMAGE_TABLE) for a driver that cannot fill its image table,
    or not for the ``types`` of its textures (images.Types)."""
    if IMAGES not in accept[1]:
        raise ValueError(f"driver accepts no fragment texture writes (record IMAGES, {IMAGES:02x})")
    if any(types) and "IMT" not in accept[0]:
        raise ValueError("driver accepts no fragment writes to array, cube or 3D textures (IMT)")


def check_owned(accept):
    """Refuse, by name, a fragment that owns every pixel class (PIXEL flag
    OWNS_PIXEL, release 0) for a driver whose loader always releases some."""
    if "PO" not in accept[0]:
        raise ValueError("driver accepts no fragment that owns every pixel class (PO)")


def check_kept_classes(accept, release):
    """Refuse, by name, a fragment that keeps pixel classes 0 and 1 and orders
    another colour partition than the first, or several, for a driver whose
    loader knows only the form with the first (0x2f0)."""
    if release and not release & 3 and release != 0x2f0 and "PC1" not in accept[0]:
        raise ValueError("driver accepts no fragment that keeps pixel class 1 beside several colours (PC1)")


def check_table_inputs(accept, records):
    """Refuse, by name, a fragment with function tables that reads the viewport
    depth ranges (code DEPTH_RANGE in record FUNCTIONS' pointer table) for a
    driver whose table holds buffers alone."""
    if "FTZ" not in accept[0] and any(tag == FUNCTIONS and DEPTH_RANGE in p[13:13 + p[12]] for tag, p in records):
        raise ValueError("driver accepts no depth ranges beside a fragment's function tables (FTZ)")


def check_constant_spills(accept, specs, records=()):
    """Refuse, by name, a stage whose constant program spills registers behind its
    inputs for a driver that takes only a frame of inputs. Record FUNCTIONS
    carries the inputs from half 64 on of the stage with function tables."""
    from linkage import input_frame
    linked = sum(int.from_bytes(p[4:12], "little").bit_count() for tag, p in records if tag == FUNCTIONS)
    for s in specs:
        live = _u64(s["live"]).bit_count() + sum(w.bit_count() for w in s.get("live_high", ()))
        if s.get("record_pointers"):
            live += linked
        if s["pre_scratch"] > input_frame(live) and "CSP" not in accept[0]:
            raise ValueError(f"driver accepts no constant program that spills ({s['pre_scratch']} bytes) (CSP)")


def check_calls(accept):
    """Refuse, by name, a stage that calls dynamic library functions (pointer
    code CALL_RECORD) for a driver that cannot fill its call record."""
    if "RC" not in accept[0]:
        raise ValueError("driver accepts no render dynamic library calls (RC)")


def check_attribute_strides(specs, records, accept):
    """Refuse, by name, a vertex stage that reads attribute strides (load LOAD_ATTRIBUTE_STRIDE, record VERTEX's
    BIND_STRIDE) for a driver that cannot fill them (one that does not accept VA), and a post-tessellation one
    whose record TESS bounds a layout by its bind stride (PATCH_BIND_STRIDE) for a driver that does not accept
    TA."""
    from vertex import BIND_STRIDE, PATCH_BIND_STRIDE
    loads = any(binding == LOAD_ATTRIBUTE_STRIDE for s in specs[:1] for _, _, binding, _, _ in
                _loads(s["loads"], s["load_count"]))
    bind = any(tag == VERTEX and len(p) >= 8 and any(
        int.from_bytes(p[9 + 5 * i:13 + 5 * i], "little") == BIND_STRIDE for i in range(p[7]))
        for tag, p in records)
    patches = any(tag == TESS and len(p) >= 2 and any(
        int.from_bytes(p[3 + 5 * i:7 + 5 * i], "little") >= PATCH_BIND_STRIDE for i in range(p[1]))
        for tag, p in records)
    if (loads or bind or patches) and "VA" not in accept[0]:
        raise ValueError("driver accepts no vertex attribute strides (VA): MTLBufferLayoutStrideDynamic")
    if patches and "TA" not in accept[0]:
        raise ValueError("driver accepts no post-tessellation attribute strides (TA): MTLBufferLayoutStrideDynamic "
                         "in a post-tessellation vertex function's layouts")


def check_loads(specs, accept):
    """Refuse, by name, a stage with more than LEGACY_LOADS uniform loads for
    a driver that holds no more (one that does not accept UL)."""
    most = max((s["load_count"] for s in specs), default=0)
    if most > LEGACY_LOADS and "UL" not in accept[0]:
        raise ValueError(f"driver accepts {LEGACY_LOADS} uniform loads a stage, worker emits {most} (UL)")


def load_data(spec):
    """The most bytes one literal or constant data load of a stage carries."""
    return max((len(literal) for _, _, binding, _, literal in _loads(spec["loads"], spec["load_count"])
                if binding in (255, CONSTANT_DATA)), default=0)


def check_load_data(specs, accept):
    """Refuse, by name, a literal or constant data load past LEGACY_LOAD_DATA
    bytes for a driver that holds no more (one that does not accept LD)."""
    most = max((load_data(s) for s in specs), default=0)
    if most > LEGACY_LOAD_DATA and "LD" not in accept[0]:
        raise ValueError(f"driver accepts {LEGACY_LOAD_DATA} bytes of load data, worker emits {most} (LD)")


def check_accepted(blob, accept):
    """Refuse, by name, a recipe the requesting driver cannot decode."""
    forms, tags = accept
    magic = blob[:4].decode("ascii")
    if magic not in forms:
        raise ValueError(f"driver accepts {' '.join(sorted(forms)) or 'no recipe'}, worker emits {magic}")
    if magic == "ISR2":
        used, at = set(), 5
        for _ in range(blob[4]):
            used.add(blob[at])
            size = int.from_bytes(blob[at + 1:at + 3], "little")
            if blob[at] == ARGUMENTS and size == 3 and blob[at + 5] & 4 and "IH" not in forms:
                raise ValueError("driver accepts no fragment information heap (IH)")
            at += 3 + size
        missing = sorted(used - tags)
        if missing:
            raise ValueError("driver accepts ISR2 records " + " ".join(f"{t:02x}" for t in sorted(tags))
                             + ", worker emits " + " ".join(f"{t:02x}" for t in missing))


def depth(depth_format, stencil_format):
    """Record DEPTH: the Metal depth and stencil attachment formats, 0 when absent."""
    if not (0 <= depth_format <= 0xffff and 0 <= stencil_format <= 0xffff):
        raise ValueError("invalid depth record")
    return pack("<HH", depth_format, stencil_format)


def pixel(samples, classes, release, flags):
    """Record PIXEL: u8 samples, u8 written colour slots, u16 release, u32 flags."""
    if samples not in SAMPLES or not 0 <= classes <= 0xff or release >> 16 or flags >> 32:
        raise ValueError("invalid pixel record")
    return pack("<BBHI", samples, classes, release, flags)


def encode(specs, formats, masks, samples, buffers, classes, release, packed, records=()):
    """Encode a single vertex/fragment pair for isim_decode_recipe.

    ``records`` holds extra (tag, payload) pairs. A record that describes a
    field overrides the CORE value in the driver, so callers that emit one
    relax the matching CORE check below. With record TARGETS the CORE colour
    slots stay empty (pass no formats or masks), and ``classes``, the slots
    Apple's fragment stores, may omit a masked slot whose blend is a no-op.
    The fragment stage is present exactly when ``release`` is nonzero or
    record PIXEL has flag OWNS_PIXEL, which needs release 0 and a written
    slot: CORE decodes a fragment stage only for classes or a release. A
    vertex-only pass may have no colour slot at all; record PIXEL carries 2
    and 8 samples, which CORE cannot."""
    tags = {tag for tag, _ in records}
    if (FUNCTIONS in tags) != any(s.get("record_pointers") for s in specs):
        raise ValueError("function table pointers without record FUNCTIONS")
    pix = dict(records).get(PIXEL)
    pix_flags = int.from_bytes(pix[4:], "little") if pix and len(pix) == 8 else 0
    owned = bool(pix_flags & OWNS_PIXEL)
    word = IMAGEBLOCK in tags
    block = dict(records).get(IMAGEBLOCK, b"")
    if word and (len(block) != 1 or not 0 < block[0] <= 64 or block[0] % 16 not in (0, 4, 8)
                 or TILES not in tags or samples != 1):
        raise ValueError("invalid explicit imageblock record")
    # DISPATCH flag 2: a helper that may only copy tile memory out (tile_air.py).
    # So may, under form TR, any tile function (tile_plain).
    reader = DISPATCH in tags and pix_flags & WRITES_MEMORY
    targets = dict(records).get(TARGETS)
    # Record BUFFERS: the dense buffers past the vertex bindings, which fill.
    extra = dict(records).get(BUFFERS)
    pushed = extra[0] if extra is not None and len(extra) == 1 else 0
    if extra is not None and not (0 < pushed <= MAX_PUSHED and buffers == MAX_BUFFERS):
        raise ValueError("invalid native recipe")
    # Record TILES: the fragment keeps Apple's tile offsets for up to eight
    # slots, which TARGETS records and the driver moves at link. A vertex-only
    # pass has no code that would reach one, and as many slots without it.
    if TILES in tags and targets is None:
        raise ValueError("invalid native recipe")
    if targets is not None:
        n = targets[0] if targets else 0
        if len(targets) != 1 + 6 * n or formats or masks or not 0 < n <= (8 if TILES in tags or len(specs) == 1 else 2):
            raise ValueError("invalid native recipe")
        masked = sum(1 << i for i in range(n) if targets[3 + 6 * i])
        if classes & ~masked:
            raise ValueError("invalid native recipe")
    # (d) no colour slot at all: a vertex-only pass or a fragment without colour (FZ).
    elif not (isr1_colours(formats, masks, classes) or (not formats and not masks and not classes)):
        raise ValueError("invalid native recipe")
    if (len(specs) != (2 if release or owned else 1) or samples not in (SAMPLES if PIXEL in tags else (1, 4))
            or not 0 <= buffers <= MAX_BUFFERS or packed not in (0, 1)
            or not (not release and (classes or reader) and not (DISPATCH in tags and pix_flags & EARLY_TESTS) if owned
                    else release_ok(classes, release))):
        raise ValueError("invalid native recipe")
    if dict(records).get(ARGUMENTS) != dict(arguments(specs)).get(ARGUMENTS):
        raise ValueError("argument heaps disagree with record ARGUMENTS")
    if dict(records).get(PREAMBLE) != dict(preamble(specs)).get(PREAMBLE):
        raise ValueError("preamble inputs disagree with record PREAMBLE")
    if dict(records).get(IMAGES) != dict(images_record(specs)).get(IMAGES):
        raise ValueError("texture writes disagree with record IMAGES")
    if IMAGES in tags and not pix_flags & WRITES_MEMORY:
        raise ValueError("texture writes without PIXEL flag WRITES_MEMORY")
    if push_bytes(specs) > PUSH_WINDOW:
        raise ValueError("resource IDs exceed the 256-byte push window")
    if push_bytes(specs, pushed) > PUSH_WINDOW:
        raise ValueError("resource IDs and pushed buffer addresses exceed the 256-byte push window")
    fmt = [FORMATS.index(f) for f in formats] + [0, 0]
    mask = [*masks, 0, 0]
    blob = bytearray(pack("<8BH", fmt[0], fmt[1], mask[0], mask[1],
                          samples, buffers, classes, packed, release))
    first = 0
    for i, spec in enumerate(specs):
        blob.extend(_stage(spec, buffers, first, i == 0, packed, pushed))
        first += spec["textures"].bit_count() + spec["samplers"].bit_count()
    return container(bytes(blob), records)
