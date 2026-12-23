"""Read applegpu-nt binding metadata for inspection, never for shader admission.

The two Mach-O sections are independent FlatBuffers. GPU_METADATA uses DWORD
units for promotion requests. Convert destination ranges to AGX half registers
and source offsets to bytes. Unlisted registers may be populated by a constant
program, other driver state, or unused padding. Do not initialize them by guess.
"""
from struct import unpack_from

from extract import CONSTANT_PROGRAMS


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


# GPU_METADATA field 10 lists driver constants by type number, each
# filling dwords of the kind-0 uniform range from dword ``index`` on.
# ConstantTypeImageHeapIndex (one dword) takes a Metal texture index, or
# NULL_TEXTURE for the null-texture sentinel that is_null_texture() compares
# against. ConstantTypeFragmentBlendColor (four floats) is the render command
# encoder's blend colour.
# Constant 108 (ConstantTypeLayeredVRREnabled) is the vertex stage's layer /
# viewport word: see REFUSED_CONSTANTS and driver_word() below.
IMAGE_HEAP_INDEX = 93
FRAGMENT_BLEND_COLOR = 27
# ConstantTypeAttributeStride: the bind stride of a vertex layout of
# MTLBufferLayoutStrideDynamic whose buffer index is the constant's value, a
# 64-bit word whose low 32 bits the fetch multiplies the element index by
# (vertex.py; g15s, g16g, g17p and g17s alike). Apple's range ends after the
# low word of the last such constant: two constants at dwords 0 and 2 come in
# a range of three dwords. Vertex stages only.
ATTRIBUTE_STRIDE = 131
# ComputeLocalArgumentOffset, also emitted for tile and object functions. The argument
# number is not the destination: field 2 indexes the kind-0 block in dwords.
LOCAL_ARGUMENT_OFFSET = 43
# Of a fragment function it is the place of [[threadgroup(n)]] memory in tile memory, which no driver reserves there:
# worker.py answers this refusal with the function rewritten to reach that memory elsewhere (tile_draw.py).
FRAGMENT_MEMORY = "fragment function with threadgroup memory, which this path does not take"
DRIVER_CONSTANT_DWORDS = {IMAGE_HEAP_INDEX: 1, FRAGMENT_BLEND_COLOR: 4, ATTRIBUTE_STRIDE: 2}
NULL_TEXTURE = 0x400000
# A post-tessellation vertex program (linker stage "post-tessellation-vertex-hw", mesh_tess.md) reads
# [[patch_id]] as SR 47 unless its constant program sees a nonzero ConstantTypePatchID (enum 60): then
# the main program loads the id from the patch index buffer, pointer source 39, indexed by SR 47.
# Witnessed (g15s/g16g/g17p/g17s, applegpu-nt 27.3): the constant program is
#   r0 = PatchID; h = (r0 == 0) ? 0 : 48; u[block + 2] = h
# and the main program guards one lddev from source 39 with it. Without a patch index buffer both stay
# zero: PatchID is a zero literal and source 39 a null pointer the program never dereferences.
# A post-tessellation program with [[stage_in]] layouts of MTLBufferLayoutStrideDynamic also lists one
# AttributeStride constant per such layout beside PatchID (witnessed g15s and g17s, applegpu-nt 27.3: PatchID
# at dword 0, the strides of buffers 0 and 1 at dwords 2 and 4, a range of five dwords); dword 1, which no
# constant names, is a zero hole the constant program must not read.
PATCH_ID = 60
PATCH_ID_ARGUMENT = 3
PATCH_INDEX_BUFFER = 39
POST_TESSELLATION = b"post-tessellation-vertex-hw"
# GPU_LD_MD root table 6 of a post-tessellation program (FlatBuffer: a field equal to 0 is omitted):
# field 0 is 1 for a quad patch, field 1 the partition mode and field 2 the factor step function (their
# Metal enum values), field 5 held 2 in every witnessed program. Winding, maxTessellationFactor, the
# control-point index type and factor scaling leave the table unchanged (applegpu-nt 27.3, one field
# varied at a time).
TESS_TABLE = 6
TESS_FIELDS = {0: (0, 1), 1: (0, 1, 2, 3), 2: (0, 1, 2, 3), 5: (2,)}


def tessellation(linker):
    """{'quads': bool, 'partition': int, 'step': int} of a post-tessellation program's linker metadata;
    refuses unwitnessed fields."""
    root = Table(linker)
    t = root.table(TESS_TABLE)
    fields = {i for i, offset in enumerate(t.fields) if offset}
    for i in fields:
        if i not in TESS_FIELDS or t.scalar(i, 1) not in TESS_FIELDS[i]:
            raise ValueError(f"post-tessellation vertex function: unknown tessellation linker field {i}")
    if 5 not in fields:
        raise ValueError("post-tessellation vertex function: missing tessellation linker fields")
    return {"quads": bool(t.scalar(0, 1)), "partition": t.scalar(1, 1), "step": t.scalar(2, 1)}


# A stage that reads an argument buffer (tier 2) is compiled in heap mode:
# every texture and sampler is a 64-bit handle into the texture heap (pointer
# slot 47) or the sampler heap (pointer slot 52), the low word a heap index.
# Handles in an argument buffer are the guest's gpuResourceIDs. Bound textures
# and samplers take ImageHeapIndex and SamplerHeapIndex constants: the heap
# index of the resource bound at that Metal slot. The high word of a handle
# is not listed and is zero.
SAMPLER_HEAP_INDEX = 113
TEXTURE_HEAP, SAMPLER_HEAP = 47, 52
# A program-scope constant table the shader indexes dynamically: a 64-bit
# pointer to the constant literal data (field 13) from the source offset on.
CONSTANT_DATA = 9
# Driver constants named so a refusal says which feature it is (modern-raster, measured with applegpu-nt on
# g15s): 84 appears in every vertex program that reads [[amplification_id]] or [[amplification_count]] (with
# maxVertexAmplificationCount 1 the program loops over the amplification ids up to it); 108 in every vertex
# program that writes [[render_target_array_index]] or [[viewport_array_index]]. With maxVertexAmplificationCount
# above 1 both appear with pointer-table slot 58 and the program writes one vertex record per view.
REFUSED_CONSTANTS = {84: "vertex amplification (amplification count)",
                     108: "layer / viewport index output ([[render_target_array_index]], [[viewport_array_index]])"}
# With driver values (vertex stage) both become literal words. 84 is the loop bound of the count-1 program's
# amplification loop, so view K leaves amplification id K-1 in the vertex record. 108 is read two ways
# (measured, g15s): a program writing [[render_target_array_index]] ANDs the 16-bit layer with it, one writing
# [[viewport_array_index]] shifts the viewport index left by it. batch.driver_words() picks the value.
# 108 is ConstantTypeLayeredVRREnabled: whether the pass rasterizes through a layered rasterization rate map. A
# vertex program that names neither output still reads it (SceneKit's depth-only one, M4 fam5 RPS 0x15a1); isim binds
# no rate map on the native path, so there it is a literal 0. A fragment stage's 108 stays refused.
# A dword no constant names among them (the count-1 amplification program skips word 1) is a zero HOLE that the
# constant program must not read.
AMPLIFICATION_COUNT, LAYER_VIEWPORT, HOLE = 84, 108, -1


def driver_word(kind, driver):
    if kind == AMPLIFICATION_COUNT:
        return driver["view"]
    if driver.get("layer_viewport") is None:
        # No layer or viewport output named in the AIR: only the rate map reads it, and isim binds none.
        return 0
    return driver["layer_viewport"]


# Dynamic library calls (dylib.py, owner compute-dylib). A stage that calls
# Metal dynamic library functions has Apple's call context at the start of its
# pointer table: driver pointers (kind 5) by table byte, then the stage's own
# pointers, plus four kind-0 driver words from byte 88. Byte 120 is absent on
# g17s. Main tests the 32-bit flag loaded from source 65 against zero and
# skips the call stack prologue when it is zero. The constant program reads
# the word at byte 20 of the record that the last context word (source 64)
# points to. dylib.py links only functions that need no context, so the flag
# is a literal zero, the record is zero (pointer code 254) and every other
# context word stays zero. A pointer to the flag's own source past the context
# (a fragment whose constant program loads a buffer has one) gets the zero
# record too, so the flag reads zero through it as well.
CALL_CONTEXT = {"vertex": {0: 59, 8: 47, 16: 48, 24: 51, 32: 52, 40: 56, 48: 55, 56: 57, 64: 54,
                           72: 61, 80: 66, 120: 69, 128: 68, 136: 62, 144: 62, 152: 64}}
CALL_CONTEXT["fragment"] = {**CALL_CONTEXT["vertex"], 144: 63, 152: 62, 160: 64}
# g15s places one more driver word, 0x84000004, past the context and the
# pointers after it (a vertex stage: byte 168, after the flag's pointer at
# 160). It is a gap as these are.
CALL_WORD = 0x84000000
CALL_WORDS = {88 + 8 * n: CALL_WORD | n for n in range(4)}
CALL_OPTIONAL, CALL_FLAG, CALL_RECORD = 120, 65, 64


def driver_constants(m, stage, driver=None, patch=False):
    """Group the driver constants into dword spans of one kind: (first, dwords, kind, values).

    `patch`: a post-tessellation vertex program whose PatchID (dword 0, a zero literal: no patch index
    buffer) sits beside attribute strides; the dwords between them are zero holes."""
    constants = {}
    for entry in m.tables(10):
        kind, value, index = entry.scalar(0, 1), entry.scalar(1), entry.scalar(2)
        if patch and kind == PATCH_ID:
            if value != PATCH_ID_ARGUMENT or index or index in constants:
                raise ValueError("post-tessellation vertex function: unsupported PatchID constant")
            constants[index] = (kind, 0)
            continue
        if patch and kind != ATTRIBUTE_STRIDE:
            raise ValueError("post-tessellation vertex function: PatchID beside other driver constants")
        if kind in REFUSED_CONSTANTS:
            if driver is None or stage != "vertex":
                raise ValueError(f"unsupported driver constant {kind}: {REFUSED_CONSTANTS[kind]}")
            if value or index in constants:
                raise ValueError("unsupported driver constant")
            constants[index] = (kind, driver_word(kind, driver))
            continue
        if kind == ATTRIBUTE_STRIDE and (stage != "vertex" or value >= 31):
            raise ValueError(f"unsupported driver constant {kind}: attribute stride outside a vertex stage")
        if kind == LOCAL_ARGUMENT_OFFSET and stage == "fragment":
            raise ValueError(FRAGMENT_MEMORY)
        if (kind not in DRIVER_CONSTANT_DWORDS or index in constants
                or (kind == FRAGMENT_BLEND_COLOR and (value or stage != "fragment"))):
            raise ValueError("unsupported driver constant")
        constants[index] = (kind, value)
    spans, end = [], 0
    words = patch or any(k in REFUSED_CONSTANTS for k, _ in constants.values())
    for index in sorted(constants):
        kind, value = constants[index]
        while words and end < index:
            spans.append([end, 1, HOLE, [0]])
            end += 1
        if index != end:
            raise ValueError("unsupported driver constant layout")
        if spans and kind == IMAGE_HEAP_INDEX == spans[-1][2]:
            spans[-1][1] += 1
            spans[-1][3].append(value)
        else:
            spans.append([index, DRIVER_CONSTANT_DWORDS.get(kind, 1), kind, [value]])
        end = index + DRIVER_CONSTANT_DWORDS.get(kind, 1)
    return spans, end


def trimmed(spans):
    """1 when the last driver constant is an attribute stride, whose range may end after its low dword."""
    return int(spans[-1][2] == ATTRIBUTE_STRIDE)


def constant_part(dest, count, first, dwords, constant, values):
    """The uniform range part of one driver constant span (driver_constants) in the kind-0 range of `count`
    halves at `dest`. An attribute stride names the Metal buffer whose bind stride fills its low dword; its
    high dword (zero) is part of the range unless Apple's range ends before it."""
    start = dest + 2 * first
    part = {"start_halfs": start, "size_halfs": min(2 * dwords, dest + count - start)}
    if constant == IMAGE_HEAP_INDEX:
        part["image_heap_index"] = values
    elif constant == ATTRIBUTE_STRIDE:
        part["attribute_stride"] = values[0]
    elif constant in REFUSED_CONSTANTS or constant in (HOLE, PATCH_ID):
        part["literal_hex"] = values[0].to_bytes(4, "little").hex()
    else:
        part["blend_constant"] = True
    return part


def heap_constants(m, bindless):
    """A heap-mode stage's ImageHeapIndex and SamplerHeapIndex dwords by index,
    as (kind, value), unless they are one ImageHeapIndex run from dword 0,
    which driver_constants() spans as outside heap mode; {} then and outside
    heap mode. Unlisted dwords are the zero high halves of handles."""
    heap = {}
    for entry in m.tables(10):
        kind, value, index = entry.scalar(0, 1), entry.scalar(1), entry.scalar(2)
        if not bindless or kind not in (IMAGE_HEAP_INDEX, SAMPLER_HEAP_INDEX) or index in heap:
            return {}
        heap[index] = (kind, value)
    if all(k == IMAGE_HEAP_INDEX for k, _ in heap.values()) and sorted(heap) == list(range(len(heap))):
        return {}
    return heap


def local_constants(entries, what):
    """Map driver dwords to [[threadgroup(n)]] slots, leaving padding unnamed (``what``: a tile or an object
    function's).

    applegpu-nt 27.3 uses dwords 0 and 2 for two local pointers, in argument
    order, even when the Metal slots count down. Only the low word is named.
    """
    words = {}
    for entry in entries:
        slot, word = entry.scalar(1), entry.scalar(2)
        if (entry.scalar(0, 1) != LOCAL_ARGUMENT_OFFSET or any(entry.fields[3:])
                or slot >= 31 or word in words or slot in words.values()):
            raise ValueError(f"invalid or duplicate {what} threadgroup argument")
        words[word] = slot
    if sorted(words) != list(range(0, 2 * len(words), 2)):
        raise ValueError(f"unsupported {what} threadgroup argument layout")
    return words


def call_context(m, stage, table_start, table_bytes):
    """Check Apple's call context words of a stage that calls dynamic library
    functions. Returns its pointer-table bytes and its driver pointers, each
    marked `call`: "record" for the call record, else "zero"."""
    if stage not in CALL_CONTEXT:
        raise ValueError(f"no call context for {stage} stages")
    context = CALL_CONTEXT[stage]
    size = max(context) + 8
    if table_start is None or table_bytes < size:
        raise ValueError("invalid call context table")
    found = {}
    for entry in m.tables(4):
        offset = 4 * entry.scalar(2)
        if offset >= size:
            continue
        if offset in found or entry.scalar(3, 1):
            raise ValueError("invalid call context word")
        found[offset] = (entry.scalar(0, 1), entry.scalar(1))
    want = {o: (5, s) for o, s in context.items()} | {o: (0, w) for o, w in CALL_WORDS.items()}
    if found != want and found != {o: w for o, w in want.items() if o != CALL_OPTIONAL}:
        raise ValueError("unsupported call context layout")
    record = max(context)
    # The kind-0 words and an absent byte 120 are gaps, which stay zero.
    return size, [{"slot": source, "start_halfs": table_start + offset // 2, "flags": 0,
                   "call": "record" if offset == record else "zero"}
                  for offset, (kind, source) in sorted(found.items()) if kind == 5]


def decode(metadata, linker, stage, function, driver=None, linked=False, calls=None, tile=False):
    """The uniform layout of one compiled render stage, or ValueError.

    `calls` is dylib.link()'s summary for a stage that calls dynamic library
    functions linked after main. Its call context words then become pointers
    marked `call`, its flag a literal zero and `call_flag` its first half; a
    pointer to the flag's source is marked `call`: "flag". `tile`: a tile
    function run as the fragment stage (tile.py), whose linker names it "tile"."""
    m = Table(metadata).table(0)
    ld = Table(linker).table(0)
    post = stage == "vertex" and ld.blob(2) == POST_TESSELLATION
    if tile and stage != "fragment":
        raise ValueError("a tile function runs as the fragment stage")
    kind = b"tile" if tile else stage.encode()
    if (not post and ld.blob(2) != kind) or ld.blob(7) != function.encode():
        raise ValueError("unexpected linked shader")
    limit = 2 * m.scalar(1)
    if limit > 512 or any(m.vector(i) for i in (6, 8, 12)):
        raise ValueError("unsupported uniform layout")
    # The call context's own words name the heaps' sources too.
    context_bytes = max(CALL_CONTEXT.get(stage, {0: 0})) + 8 if calls else 0
    bindless = any(e.scalar(1) in (TEXTURE_HEAP, SAMPLER_HEAP) for e in m.tables(4)
                   if 4 * e.scalar(2) >= context_bytes)
    entries = m.tables(10)
    holes = []
    patch = {e.scalar(2) for e in entries
             if post and e.scalar(0, 1) == PATCH_ID and e.scalar(1) == PATCH_ID_ARGUMENT}
    locals_by_word = {}
    if (tile or stage == "object") and any(e.scalar(0, 1) == LOCAL_ARGUMENT_OFFSET for e in entries):
        locals_by_word = local_constants(entries, "tile" if tile else stage)
        heap, constants, constant_dwords = {}, [], 0
    elif patch:
        if patch != {0}:
            raise ValueError("post-tessellation vertex function: PatchID beside other driver constants")
        heap, constants, constant_dwords = {}, [], 0
        if len(entries) != 1:
            # Attribute strides beside PatchID (see PATCH_ID).
            constants, constant_dwords = driver_constants(m, stage, driver, patch=True)
    else:
        heap = heap_constants(m, bindless)
        constants, constant_dwords = ([], 0) if heap else driver_constants(m, stage, driver)
    driver_start = None
    literal = m.blob(13)
    table_bytes = m.scalar(3)
    used = set()
    ranges = []
    table_start = flag = None
    for entry in m.tables(2):
        kind, slot = entry.scalar(0, 1), entry.scalar(1)
        count, dest, source = 2 * entry.scalar(2), 2 * entry.scalar(3), 4 * entry.scalar(4)
        if not count or dest + count > limit or used.intersection(range(dest, dest + count)):
            raise ValueError("overlapping or invalid uniform range")
        used.update(range(dest, dest + count))
        span = {"start_halfs": dest, "size_halfs": count}
        if kind == 5 and calls and slot == CALL_FLAG:
            if source or count != 2 or flag is not None:
                raise ValueError("invalid call context flag")
            # Zero: main skips the call context prologue.
            flag = dest
            span["literal_hex"] = bytes(4).hex()
        elif kind == 5:
            span.update(slot=slot, offset_bytes=source)
        elif kind == 6 and not slot and source + 2 * count <= len(literal):
            span["literal_hex"] = literal[source:source + 2 * count].hex()
        elif kind == 0 and locals_by_word:
            if slot or source or driver_start is not None or count != 2 * (max(locals_by_word) + 1):
                raise ValueError(f"invalid {'tile' if tile else stage} threadgroup uniform range")
            driver_start = dest
            for word in range(count // 2):
                start = dest + 2 * word
                if word in locals_by_word:
                    ranges.append(dict(start_halfs=start, size_halfs=2, threadgroup_offset=locals_by_word[word]))
                else:
                    holes.extend((start, start + 1))
            continue
        elif kind == 0 and not slot and not source and driver_start is None and patch and not constants and count == 2:
            # The patch index buffer is absent: PatchID reads zero (see PATCH_ID).
            driver_start = dest
            span["literal_hex"] = "00000000"
        elif (kind == 0 and not slot and not source and driver_start is None and constants
              and any(c[2] in REFUSED_CONSTANTS for c in constants)
              and count >= 2 * constant_dwords - 2 * trimmed(constants)):
            # modern-raster driver words, one load per word; dwords past the last constant are holes too.
            constants += [[d, 1, HOLE, [0]] for d in range(constant_dwords, count // 2)]
            driver_start = dest
            for first, dwords, constant, values in constants:
                part = constant_part(dest, count, first, dwords, constant, values)
                if constant == HOLE:
                    holes.extend((dest + 2 * first, dest + 2 * first + 1))
                ranges.append(part)
            continue
        elif (kind == 0 and not slot and not source and driver_start is None
              and constants and count in (2 * constant_dwords, 2 * constant_dwords - 2 * trimmed(constants))):
            driver_start = dest
            for first, dwords, constant, values in constants:
                if constant == HOLE:
                    holes.extend((dest + 2 * first, dest + 2 * first + 1))
                ranges.append(constant_part(dest, count, first, dwords, constant, values))
            continue
        elif (kind == 0 and not slot and not source and driver_start is None
              and heap and max(heap) < count // 2):
            # Heap mode: unlisted words are the zero high halves of handles.
            driver_start = dest
            span["heap_index"] = [list(heap[i]) if i in heap else None for i in range(count // 2)]
        elif kind == CONSTANT_DATA and not slot and count == 4 and source < len(literal):
            span["constant_data_hex"] = literal[source:].hex()
        elif kind == 3 and not slot and not source and table_start is None and count * 2 == table_bytes:
            table_start = dest
            continue
        else:
            raise ValueError("unsupported uniform source")
        ranges.append(span)

    if (constants or heap or patch or locals_by_word) and driver_start is None:
        raise ValueError("driver constants without a uniform range")
    if calls and flag is None:
        raise ValueError("missing call context flag")

    # Pointer locations are relative to the kind-3 span, not to u0.
    pointers = []
    if calls:
        context_bytes, pointers = call_context(m, stage, table_start, table_bytes)
    for entry in m.tables(4):
        relative = 2 * entry.scalar(2)
        if 2 * relative < context_bytes:
            continue  # checked by call_context
        kind = entry.scalar(0, 1)
        if (calls and kind == 0 and entry.scalar(1) & ~0xff == CALL_WORD and not entry.scalar(3, 1)
                and table_start is not None and not relative % 4 and 2 * relative + 8 <= table_bytes):
            continue  # a call context driver word past the context: a gap, as CALL_WORDS
        if (kind not in ((5, 0) if linked else (5,)) or table_start is None or relative % 4
                or 2 * relative + 8 > table_bytes):
            raise ValueError("invalid pointer table entry")
        if entry.scalar(1) == PATCH_INDEX_BUFFER and not post:
            raise ValueError("patch index buffer pointer outside a post-tessellation vertex function")
        pointer = {"slot": entry.scalar(1), "start_halfs": table_start + relative,
                   "flags": entry.scalar(3, 1)}
        if calls and pointer["slot"] == CALL_FLAG:
            pointer["call"] = "flag"
        if linked:
            pointer.update(kind=kind, relative_halfs=relative)
        pointers.append(pointer)
    if bool(table_bytes) != bool(pointers) or len({p["start_halfs"] for p in pointers}) != len(pointers):
        raise ValueError("missing or duplicate pointer")

    program, = m.tables(26)
    if program.blob(0) not in CONSTANT_PROGRAMS:
        raise ValueError("unexpected constant program")
    live = [unpack_from("<I", metadata, p)[0] for p in program.vector(3)]
    if not used.issuperset(live):
        raise ValueError("constant program input outside uniform ranges")
    if set(holes) & set(live):
        raise ValueError("constant program reads an unnamed driver word")

    if post and bool(patch) != any(p["slot"] == PATCH_INDEX_BUFFER for p in pointers):
        raise ValueError("post-tessellation vertex function: PatchID without the patch index buffer")
    out = {}
    if post:
        out["tessellation"] = tessellation(linker)
    if linked:
        out["table_start_halfs"] = table_start
    result = out | {
        "uniform_halfs": limit,
        "ranges": sorted(ranges, key=lambda r: r["start_halfs"]),
        "pointers": sorted(pointers, key=lambda p: p["start_halfs"]),
        "constant_live_in_halfs": live,
        "main_offset_bytes": ld.scalar(6),
        "texture_read_mask": hex(ld.scalar(9, 8) | ld.scalar(10, 8) << 64),
        "texture_write_mask": hex(ld.scalar(11, 8) | ld.scalar(12, 8) << 64),
        "sampler_mask": hex(ld.scalar(13)),
    }
    if calls:
        result["call_flag"] = flag
    return result


PIXEL_CLASSES = 0x2ff
COLOUR_PARTITIONS = 3


def loader_mask(release):
    """The pixel classes Borealis' fragment loader releases for Apple's release mask.

    Fragment __GPU_METADATA_2 root field 1 lists the classes Apple's loader releases
    before the fragment runs; the fragment releases the rest itself (PIXREL). Borealis'
    loader (agx_ioto_program_core.c fragment_pixrel_descriptor) releases whole colour
    partitions (12 << 2c), bit 0 unless the program owns coverage/ordered memory, and
    bit 1 unless it owns both: a fragment with calls keeps the two, and Xgc (0x2f0). A partition of which Apple's loader keeps
    any class stays wholly with the fragment: the loader then releases a subset of
    Apple's mask and relocate.pixel_protocol proves the fragment releases the rest.
    Framebuffer reads (read-only attachments keep one class of their partition) and
    raster order groups (group n uses partition n) produce such masks."""
    if release & ~PIXEL_CLASSES or not release & 0x200:
        raise ValueError("invalid pixel release mask")
    if release & 3 == 1 or not release & 3 and release & 0xfc == 0xfc:
        raise ValueError("unsupported pixel class 1 ownership")
    mask = release
    for c in range(COLOUR_PARTITIONS):
        part = 12 << (2 * c)
        if release & part != part:
            mask &= ~part
    return mask


def loader_partitions(release):
    """Colour partitions the fragment owns (Borealis agx3_colour_link.colour_classes)."""
    mask = loader_mask(release)
    return sum(1 << c for c in range(COLOUR_PARTITIONS) if not mask & (12 << (2 * c)))


# Apple's loader release of a tile program (GPU_METADATA_2 root field 1, all four chips): class 8.
TILE_RELEASE = 0x100


def launch_layout(metadata, stage, pipeline, tile=False):
    """Check the compiled stage against Borealis' graphics launch conventions.

    `tile`: a tile function run as the fragment stage, whose program tile.own_pixels gave the
    gate and every pixel class: release 0, as a fragment that owns them all."""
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
        # See loader_mask(). The slots the fragment stores (color_classes, at
        # most the masked ones; recipes narrows them to the actual stores) and
        # the partitions it orders are separate: Apple may order an
        # attachment in another partition (raster_order_group) and a read-only
        # attachment keeps one class of its partition.
        # Slots 0-2 own partitions 0-2 and every later slot shares
        # partition 0 (dynamic.colour_partitions).
        release = Table(metadata["GPU_METADATA_2"]).scalar(1, 2)
        if tile:
            if release != TILE_RELEASE:
                raise ValueError(f"unexpected tile program pixel release {release:#x}")
            release = 0
        masked = 0
        for i, attachment in enumerate(pipeline["color_attachments"]):
            if attachment.get("write_mask", 0):
                masked |= 1 << (i if i < 3 else 0)
        if not release:
            # Root field 1 absent: the loader releases nothing. The fragment
            # owns the gate and every class, waiting for them up front and
            # releasing them at its end (RealityKit's PBR fragment opens with
            # pixwait 0x3ff and ends with pixrel 0x3ff;
            # relocate.pixel_protocol checks it). The release names no
            # partition, so the masked ones bound the written ones and the
            # recipe takes them from the fragment's colour stores.
            layout.update(pixel_release_mask=hex(release), color_classes=masked)
            return layout
        try:
            ordered = loader_partitions(release)
        except ValueError:
            raise ValueError("pixel release mask disagrees with color writes") from None
        if ordered and not masked:
            raise ValueError("pixel release mask disagrees with color writes")
        active = masked if ordered else 0
        layout.update(pixel_release_mask=hex(release), color_classes=active)
    return layout
