"""Native AGX compute recipes (ISC1) derived from Apple's compute metadata.

GPU_METADATA tells the loader how to fill the uniform registers before main:
DMA ranges (one pointer table, buffer loads, literals and a driver constant
block), the pointer table's entries, the constant program's live inputs and
the register, staging, scratch and threadgroup memory sizes. GPU_LD_MD names
the entry point, its texture and sampler masks and the constexpr sampler
words. Derive the whole launch contract here. Refuse every field this
encoder does not model, never guess. The driver decodes the same blob
(hk_isim_compute.h) and checks it again before it allocates anything.

Push words: the runtime pushes one 64-bit word per resource, in this order:
each buffer's biased address, the bounds of each buffer a range loads from,
each texture's resource ID and each bound sampler's resource ID.

Ray tracing (rtmeta.py, rt_layout.md): a GEN1 kernel (G15S, G16G, G17P) that
calls the hardware intersector has the ray-query runtime words at the head
of its pointer table and loads a scalar plus, for intersector<>, a request.
The recipe says so with FLAG_RAY_TRACING and the SCS driver bytes per thread
the kernel needs; the driver writes those words itself
(hk_gen1_rq_apple_words) and hands an acceleration structure bound in a
buffer slot to the kernel as its GEN1 id. A primitive intersection_query<>
uses the 304-byte SCS allocation and builds the request in registers.
A static instance intersector uses the same allocation with a uniform
request. G17S (AGX3C) intersector<> kernels have the same driver interface
without slot 66 and need 40 (primitive) or 72 (static instance) SCS driver bytes per thread. Their recipe
carries the same flag, and the driver runs them with leaf programs that
write Apple's RIA3 hit layout (rt_layout.md, "g17s"). G17S primitive queries
require a separate 244-byte layout and the driver's RQ3 token. Fragment
queries and linked intersections are refused.

Stage input: a [[stage_in]] kernel compiles under the pipeline's stage input
descriptor (MTLComputePipelineDescriptor.stageInputDescriptor), which the
request's state carries. Its layouts' buffers and the index buffer are plain
buffer slots. Apple's fetch reads the encoder's stage-in region from source
40: six 32-bit words, the origin then the size (setStageInRegion:), loaded
into uniforms and read by the constant program. The runtime pushes the region
after the resource words, as its 32-byte StageInRegion field (origin and size,
each a uvec4 with a zero w), and the driver repacks it into the six words. An
indirect region (setStageInRegionWithIndirectBuffer:) is the same field with
the buffer's address in place of the origin and a w of 1: the driver points
source 40 at it, and the GPU reads the six words at launch. A layout of dynamic
stride (MTLBufferLayoutStrideDynamic) fetches at its buffer's bind stride
(setBuffer:offset:attributeStride:atIndex:), which Apple's kernel reads from
the driver constant block: one AttributeStride constant (ConstantType 131)
per such layout, its index the layout's buffer index. That buffer takes
ACCESS_STRIDE, and the runtime pushes its stride after the region, one 64-bit
word (the low 32 bits) per such buffer, in buffer order.

Metal heaps: kernels read textures through arrays indexed by a texture's heap
index: source 42, the 32-byte texture descriptors (atomics compute their
texel addresses from it, and other textures of such a kernel sample through
it), source 43, the PBE descriptors of the textures it writes, source 46, one
64-bit word per texture (a buffer texture's element count, a 2D atomic
texture's level offset in 128-byte units), and source 47, the samplers. A
bindless kernel (argument buffers tier 2) takes the index from an argument
buffer, the texture's MTLResourceID. A kernel with texture atomics or buffer
textures names each bound slot's index with an ImageHeapIndex driver
constant (ConstantType 93, one block word per texture slot). Both are one
index space: the driver points the sources at the Metal heaps of set 1, which
mirror its texture and sampler arrays, and writes each bound texture's
resource index as its ImageHeapIndex (Borealis hk_isim_heaps.h). A kernel
that stores a bound texture's handle into memory (an argument buffer of tier
2: `ab.tex = t;`, mtlprobe's ab_write) names it with an ImageHeapIndex word
too, and reads no heap or texture table through it: the index is data, the
MTLResourceID a kernel reading that buffer finds the texture by. Such a
kernel needs form HD; any other ImageHeapIndex word without a heap that names
it is refused.

Writes: Apple flags a pointer-table entry writable only where the kernel
stores through that slot. A store through a GPU address the kernel reads from
memory (an argument buffer's pointers, loaded into uniforms by a range or by
main) appears nowhere in the metadata. Any buffer can hold such an address, so
a kernel that reads one may write memory: FLAG_WRITES. The runtime and the
driver apply the same rule to recipes made before it.

Dynamic library calls (dylib.py): a kernel that imports functions from a
Metal dynamic library has Apple's call context interface. Its pointer table
starts with 168 bytes of runtime words (CALL_CONTEXT: driver pointers and
four driver words) that main's prologue copies into the shader call stack
for functions that need them, the Metal buffers follow, and a 32-bit load
of driver source 62 is the context flag: main tests it against zero
(`icmp u == 0`, inverted `cndst`) and skips the whole prologue when it is
zero. The constant program reads the word at byte 20 of the record
source 61 points to (the SCS parameters) on every launch. dylib.py links
only functions that need no context, so the recipe writes the flag as a
literal zero, points source 61 at a zero record (CALL_RECORD) and leaves
every other runtime word zero. The kernel's own texture heap would share
those words: such a kernel is refused.

Tensors (tensor.py; measured behaviour of Apple-compiled kernels): a kernel
with tensor arguments reads driver source 64 (TENSORS), the address of a table
of 256-byte tensor descriptors, and reads each tensor argument's slot word as
an index into it. The reflection names the tensor arguments
(tensor.arguments). Their buffers take ACCESS_TENSOR and ACCESS_BOUNDS: the
runtime pushes the bind offset beside the address, and the driver derives
the table (address less offset) and the index (offset / 256) from them. A
kernel that reads source 64 with no bound tensor argument (a tensor taken
from an argument buffer) is refused. Such kernels also read their data-type
width table through a uniform range of kind 9 (LITERAL_ADDRESS): a 64-bit
pointer to the kernel's literal blob plus 4 * the range's offset. The recipe
carries the literal from that offset on and puts its byte count in the
range's offset field; the driver uploads those bytes and loads their address.
"""
import json
import re
from pathlib import Path
from struct import pack, unpack_from

from bindings import Table
from extract import AGX3C, CHIPS, CONSTANT_PROGRAMS, check_preamble, isa_of
import rtmeta
import ftab
from metalenum import ATTRIBUTEFORMAT, INDEXTYPE, STEPFUNCTION
import tensor

# Pointer-table sources the driver fills, besides Metal buffer slots 0..30.
GRID_A, GRID_B, DIVIDE, TEXTURES, IMAGES, SAMPLERS = 35, 36, 37, 44, 45, 48
# The Metal heaps of set 1 (Borealis hk_isim_heaps.h): texture descriptors, PBE descriptors of
# written textures, one 64-bit word per texture, and samplers. A bindless kernel names a resource
# by its MTLResourceID, a heap index from an argument buffer; a kernel with texture atomics or
# buffer textures names each bound slot's index with an ImageHeapIndex constant.
HEAP_TEXTURES, HEAP_IMAGES, HEAP_INFO, HEAP_SAMPLERS = 42, 43, 46, 47
STAGE_IN = 40
DRIVER_SOURCES = (GRID_A, GRID_B, DIVIDE, STAGE_IN, HEAP_TEXTURES, HEAP_IMAGES, TEXTURES, IMAGES, HEAP_INFO,
                  HEAP_SAMPLERS, SAMPLERS)
# The stage-in region's bytes (source 40) and its push words (StageInRegion).
STAGE_IN_BYTES, STAGE_IN_WORDS = 24, 4
# ConstantType: a local argument's offset and ImageHeapIndex.
LOCAL_ARGUMENT_OFFSET, IMAGE_HEAP_INDEX = 43, 93
# ConstantType 131: the bind stride of the stage-in layout whose buffer index is
# the constant's index (MTLBufferLayoutStrideDynamic), in bytes. Apple's fetch
# multiplies the element index by it (g15s, g16g, g17p and g17s alike).
ATTRIBUTE_STRIDE = 131
# MTLBufferLayoutStrideDynamic, as Apple's stage_input_descriptor takes it.
DYNAMIC_STRIDE = (1 << 64) - 1
# The one ImageHeapIndex constant no texture slot names, encoded as slot 255.
# No constant program input or main instruction seen reads its word: the
# driver writes zero.
HEAP_EXTRA, HEAP_EXTRA_SLOT = 0x400000, 255
# Dynamic library calls: Apple's runtime words at each table byte (kind 5
# driver pointers; byte 120 is absent on g17s), the four kind-0 driver words
# from byte 88, the context flag load and the record the driver points
# source 61 at (64 zero bytes, hk_isim_compute_ranges.h).
CALL_CONTEXT = {0: 56, 8: 42, 16: 43, 24: 46, 32: 47, 40: 49, 48: 50, 56: 51, 64: 59, 72: 63,
                80: 64, 120: 66, 128: 65, 136: 67, 144: 61, 160: 67}
CALL_WORDS = {88 + 8 * n: 0x83D00000 | n for n in range(4)}
CALL_CONTEXT_BYTES, CALL_OPTIONAL = 168, 120
CALL_FLAG, CALL_RECORD = 62, 61
# Apple's driver slot of a kernel that encodes indirect command buffers (icb_layout.md section 2): the table of
# per-kind object tables that `command_buffer` and `*_pipeline_state` IDs index. The recipe carries it as a free
# Metal buffer slot (the driver takes slots 0..30 only) that the runtime binds to its own table, named by the
# reply's third part. A kernel whose constant program encodes nothing itself gets the bases it needs preloaded, by a
# uniform range from the same source: ICB_TABLE_BYTES is all the table's head holds (the runtime's bounds for it).
ICB_TABLE, ICB_TABLE_BYTES = 49, 16  # 49 is also CALL_CONTEXT byte 40: a kernel with dynamic library calls has no ICB table
# Tensors (tensor.py): the descriptor table's driver source, also CALL_CONTEXT byte 80, which
# carries the table when the kernel binds tensors (zero otherwise), and the uniform range kind
# that loads the address of the kernel's literal blob (plus 4 * the range's offset).
TENSORS, CALL_TENSORS = 64, 80
LITERAL_ADDRESS = 9
# Literal bytes (kinds 6 and 9) that a driver without LS holds: its fixed isim_compute.literals. An LS
# driver sizes that storage from the recipe, whose own length is the only bound (MTLSim's internal
# "astc" blit kernel carries 9236 bytes: a 9120-byte table behind a literal address and 116 inline).
MAX_LITERAL_BYTES = 1024
METADATA_FIELDS = frozenset({0, 1, 2, 3, 4, 6, 8, 9, 10, 12, 13, 14, 15, 16, 17, 18, 26, 27, 28, 29,
                             30, 31, 32, 33, 37, 38, 41, 42})
# Field 1 numbers the programs one process of the compiler has made, from 0, which a FlatBuffer omits (measured: a script
# with three kernels gives 2, 1, 0; a kernel's intersection functions follow it, intersection.numbered; a render
# pipeline's stages count too). In a fork of a parked tool a kernel has 1: the tool made one before it parked (oncc.py).
LINKER_FIELDS = frozenset({1, 2, 3, 4, 5, 6, 7, 9, 10, 11, 12, 13, 14, 18, 23, 29, 30, 31, 38,
                           39, 40, 43, 44})
# The matrix unit (16x16x16 products; only the AGX3C targets have it: Apple's compiler emits none
# for the others). Measured on compiled kernels with a known number of products and inputs
# (test_compute.MATRIX_KERNELS):
#   MATRIX_UNIT (44)     1: the kernel uses the unit.
#   MATRIX_RESULTS (56)  the most bytes of accumulators one thread holds at once: 32 per 16x16 result, 16
#                        while half of one is live.
#   MATRIX_LIVE (57)     the same with the products' inputs counted too: 16 per half or bfloat A or B, 8 per
#                        int8 one, once for an input both sides share.
# Other live registers move neither, and an accumulator the compiler spills leaves both: they count registers
# field 0 already allocates. So the launch needs those registers and FLAG_MATRIX, nothing more.
MATRIX_UNIT, MATRIX_RESULTS, MATRIX_LIVE = 44, 56, 57
GEMM_FIELDS = frozenset({MATRIX_UNIT, MATRIX_RESULTS, MATRIX_LIVE})
# The threads one threadgroup may hold, whatever the kernel's register count: every chip in CHIPS
# allocates registers as threads use them, with no split of the register file by register count.
# Apple's compiler gives a kernel the same registers for every requested group size (64 to 1024,
# measured), and the compute suite's occupancy case runs 1024-thread groups of 138 and 140 half
# registers exact. A driver says it takes such a group by naming THREADS_ANY_REGISTERS in its
# accept record (hk_isim_compute_abi.h); then the request alone bounds the group.
MAX_THREADS = 1024
THREADS_ANY_REGISTERS = "T1"
# A driver that does not name THREADS_ANY_REGISTERS (or sends no accept record) refuses a recipe
# whose max_threads passes agx_occupancy_for_register_count(gprs) (agx_performance.c: half registers
# per thread against threads per core, G13's static split): such a driver gets this bound.
OCCUPANCY = ((104, 1024), (112, 896), (128, 832), (136, 768), (144, 704), (160, 640),
             (184, 576), (208, 512), (232, 448), (256, 384))
MAX_PUSH_WORDS = 32
# The uniform ranges of a kernel's layout, its pointer table included: as many as any
# layout can have and still fit Borealis' patch plan for the 512-half uniform file
# (HK_G17P_PATCH_MAX_RANGES, hk_agx3b_patch.h). A driver that does not name CU in its
# accept record holds LEGACY_RANGES.
MAX_RANGES = 28
LEGACY_RANGES = 16
MAX_SHARED = 32768
HEADER = "<4s4s32s6I7H3H10B"
FLAG_WRITES, FLAG_MATRIX, FLAG_WRITES_IMAGES, FLAG_READS_IMAGES = 1, 2, 4, 8
# Reads the stage-in region: the runtime pushes it after the resource words.
FLAG_STAGE_IN = 16
# A kernel with linked functions: an ISF1 trailer follows the recipe (ftab.encode).
FLAG_LINKED = 64
# Ray tracing (ACCEPT_FORMS "RT"): bit 32, past FLAG_STAGE_IN.
FLAG_RAY_TRACING = 32
# A kernel with an imageblock (ACCEPT_FORMS "CI"; past FLAG_LINKED):
# GPU_METADATA field 19 is 1, GPU_ARCH_LD_MD field 0 the bytes of one sample. Apple's code
# addresses the block with lstcol/lldcol at explicit coordinates, the form Borealis emits
# for its own imageblock kernels and launches with agx_shader_info.imageblock_stride: one
# sample per thread in a 32x32 layout, 32 KiB at most. The recipe carries the sample bytes
# after the threadgroup list. Threadgroup memory beside the block (ACCEPT_FORMS "CT") keeps
# its usual layout: Apple's code addresses it with or without a block alike (static memory
# from 0 by sttg/ldtg, arguments by LOCAL_ARGUMENT_OFFSET), and the block has storage of its
# own.
FLAG_IMAGEBLOCK = 128
IMAGEBLOCK_FIELD = 19
MAX_IMAGEBLOCK_SAMPLE = 32
# Ray tracing: GEN1 chips, the runtime words' bytes, the driver loads (Apple's
# slots: 8 bytes of the request word, 4 bytes of the scalar, in halves) and
# the GEN1 allocation sizes. GPU_LD_MD field 27 is the compiler's requirement,
# independent of the capacity of the allocation the driver selects.
# G17S: two RIA3 intersector payloads. A 72-byte GEN1 primitive kernel
# has the same size as a G17S static instance kernel but a different layout.
RT_GEN1_CHIPS = tuple(chip for chip in CHIPS if chip not in AGX3C)
RT_M5_CHIPS = tuple(sorted(AGX3C))
RT_M5_COMPACT_BYTES = 40
RT_M5_DRIVER_BYTES = 72
RT_M5_QUERY_BYTES = 244
RT_CHIPS = RT_GEN1_CHIPS + RT_M5_CHIPS
RT_TABLE_BYTES = 168
RT_REQUEST, RT_SCALAR = 50, 62
RT_LOADS = {RT_REQUEST: 4, RT_SCALAR: 2}
RT_COMPACT_BYTES = 88
RT_DRIVER_BYTES = 304
RT_INSTANCE_BYTES = 92
# Exact compiler requirements for GEN1 profiles 0, 1 and 5.
RT_PRIMITIVE_BYTES = 72
RT_QUERY_BYTES = 276
RT_GEN1_DRIVER_BYTES = (RT_PRIMITIVE_BYTES, RT_INSTANCE_BYTES, RT_QUERY_BYTES)
# ShaderInfo has_intersect_ray, and the GPU_LD_MD fields only RT stages carry
# (27: SCS driver bytes per thread; 32: profile discriminator, 35: instancing).
# Kernels that take an intersection function table: (instancing, driver bytes, LD_MD 29, LD_MD 32) to
# the (RIA3, RIA1) chips whose runtime has that payload (rt_layout.md, "Native wire and launch").
RT_IFT_PROFILES = {(0, RT_M5_COMPACT_BYTES, 1, 112): (RT_M5_CHIPS, ()), (1, RT_M5_DRIVER_BYTES, 1, 232): (RT_M5_CHIPS, ()),
                   (0, RT_PRIMITIVE_BYTES, 1, 112): ((), RT_GEN1_CHIPS), (1, RT_INSTANCE_BYTES, 1, 232): ((), RT_GEN1_CHIPS)}
# The driver token of the IFT3 record (Mesa hk_isim_compute_abi.h).
RT_IFT_ACCEPT = "IF3"
# The same on G16G and G17P, whose kernels link another version of the ray-tracing runtime.
RT_IFT_HAL200_ACCEPT = "IF3H"
RT_HAL200_CHIPS = ("g16g", "g17p")
# Bounding-box functions behind an instance, on G17S and on the GEN1 chips: such a driver also writes the
# structure's table offsets.
RT_INSTANCE_BOX_ACCEPT = "IB3"
RT_INSTANCE_BOX_GEN1_ACCEPT = "IB3G"
RT_TRIALS = (RT_IFT_ACCEPT, RT_IFT_HAL200_ACCEPT, RT_INSTANCE_BOX_ACCEPT, RT_INSTANCE_BOX_GEN1_ACCEPT)
RT_METADATA_FIELDS = frozenset({40})
IMAGEBLOCK_FIELD = 19
RT_LINKER_FIELDS = frozenset({27, 32, 35})
ACCESS_READ, ACCESS_WRITE, ACCESS_BOUNDS = 1, 2, 4
# Buffers: a stage-in layout of dynamic stride fetches from it (ATTRIBUTE_STRIDE).
ACCESS_STRIDE = 8
# Buffers: a tensor argument (tensor.py), always with ACCESS_BOUNDS. Its word in the pointer
# table is the tensor's index in the table at source 64, not an address.
ACCESS_TENSOR = 16
# A texture the kernel writes through the texture heap: atomics or heap PBE
# writes, which Apple's masks do not tell apart (GPU_LD_MD field 14 only).
ACCESS_HEAP_WRITE = 4
SPECIALIZED = "{}__isim_specialized"

# MTLDataType of each function constant value type the pipeline script names.
TYPES = {}
for base, name, fmt in ((3, "Float", "f"), (16, "Half", "e"), (29, "Int", "i"), (33, "UInt", "I"),
                        (37, "Short", "h"), (41, "UShort", "H"), (45, "Char", "b"),
                        (49, "UChar", "B"), (53, "Bool", "?"), (81, "Long", "q"),
                        (85, "ULong", "Q")):
    for n in range(4):
        TYPES[base + n] = (f"Constant{name}{n + 1 if n else ''}", fmt, n + 1)
NAME = re.compile(r"[A-Za-z_][A-Za-z0-9_]{0,254}")


def present(table):
    return {i for i, offset in enumerate(table.fields) if offset}


def value(table, index, limit=4):
    """A scalar at its natural width. FlatBuffers pads with zeros."""
    pos = table.field(index, 1)
    if pos is None:
        return 0
    rel = pos - table.pos
    width = min(min([x for x in table.fields if x > rel] + [table.length]) - rel, limit)
    return int.from_bytes(table.data[pos:pos + width], "little")


def only(table, fields, what):
    extra = present(table) - set(fields)
    if extra:
        raise ValueError(f"unsupported {what} fields {sorted(extra)}")


def matrix_unit(m):
    """Whether a kernel uses the matrix unit, or ValueError where fields 44, 56 and 57 are not what
    GEMM_FIELDS' comment explains."""
    found = present(m) & GEMM_FIELDS
    if not found:
        return False
    unit, results, live = value(m, MATRIX_UNIT), value(m, MATRIX_RESULTS), value(m, MATRIX_LIVE)
    if (found != GEMM_FIELDS or unit != 1 or results % 16 or live % 8
            or not 0 < results <= live <= 4 * value(m, 0)):
        raise ValueError(f"unsupported matrix-unit kernel (compute metadata fields {sorted(found)}: use {unit}, "
                         f"{results} result bytes, {live} live bytes, {4 * value(m, 0)} register bytes)")
    return True


def max_threads(gprs):
    """agx_occupancy_for_register_count(gprs).max_threads: the threads a driver without
    THREADS_ANY_REGISTERS lets a kernel of `gprs` half registers hold."""
    return next(threads for limit, threads in OCCUPANCY if gprs <= limit)


def group_threads(limit, gprs, accept=None):
    """A recipe's max_threads: the request (`limit`, GPU_LD_MD field 31) up to MAX_THREADS where
    the driver's accept record (dynamic.accepted) names THREADS_ANY_REGISTERS, else up to the
    bound every other driver checks (max_threads), as with no accept record at all."""
    if accept is not None and THREADS_ANY_REGISTERS in accept[0]:
        return min(limit, MAX_THREADS)
    return min(limit, max_threads(gprs))


def sampler_words(ld, linker):
    """Constexpr sampler words, then the implicit samplers only GPU_LD_MD field 3 lists.

    Field 3 has one entry per compiled sampler state: the AIR words of field 4
    in order, then states the compiler adds itself (one for texture writes).
    Its field 12 holds the low word of the AIR sampler word and field 10 the
    maximum LOD as a float. Rebuild an added state's word only for the default
    LOD range, where the high word is 0x807bff00.
    """
    words = [unpack_from("<Q", linker, p)[0] for p in ld.vector(4, 8)]
    states = ld.tables(3)
    if len(states) < len(words):
        raise ValueError("sampler states disagree with constexpr samplers")
    for i, state in enumerate(states):
        # Fields 3 and 4 are a constexpr state's linear magnify and minify
        # filters, both also in its AIR word.
        only(state, {0, 1, 2, 5, 6, 7, 8, 10, 12} | ({3, 4} if i < len(words) else set()),
             "sampler state")
        low = value(state, 12)
        if i < len(words):
            if (words[i] & 0xffffffff != low or value(state, 3) != (low >> 9) & 3
                    or value(state, 4) != (low >> 11) & 3):
                raise ValueError("sampler state disagrees with its constexpr word")
        elif value(state, 10) != 0x477fe000 or low >> 24:
            raise ValueError("unsupported implicit sampler")
        else:
            words.append(0x807bff0000000000 | low)
    return words


def call_context(m, table_start, table_bytes, tensors=False):
    """Check Apple's call context words of a dylib-calling kernel. Returns the
    pointer entries that stay: the zero record at source 61 and, for a kernel
    with tensor arguments, the tensor table at byte 80 (source 64)."""
    if table_start is None or table_bytes < CALL_CONTEXT_BYTES:
        raise ValueError("invalid call context table")
    found = {}
    for e in m.tables(4):
        only(e, range(4), "pointer")
        kind, source, offset, flags = value(e, 0), value(e, 1), 4 * value(e, 2), value(e, 3)
        if offset >= CALL_CONTEXT_BYTES:
            continue
        if offset in found or flags:
            raise ValueError("invalid call context word")
        found[offset] = (kind, source)
    want = {o: (5, s) for o, s in CALL_CONTEXT.items()} | {o: (0, s) for o, s in CALL_WORDS.items()}
    if found != want and found != {o: w for o, w in want.items() if o != CALL_OPTIONAL}:
        raise ValueError("unsupported call context layout")
    return [(CALL_RECORD, 144, 0)] + ([(TENSORS, CALL_TENSORS, 0)] if tensors else [])


def names_tensor_table(metadata):
    """Whether a kernel's GPU_METADATA has a pointer-table entry of source 64 (TENSORS)."""
    return any(value(e, 0) == 5 and value(e, 1) == TENSORS for e in Table(metadata).table(0).tables(4))


def inspect(metadata, linker, function, calls=None, context=False, arch=None, tensors=None, accept=None,
            ift=False):
    """The complete launch contract of one compiled kernel, or ValueError.

    `accept` is dynamic.accepted's record of the driver the recipe is for: it bounds max_threads
    (group_threads). None (no driver named) takes the bound of a driver without an accept record.

    `arch` is the kernel's GPU_ARCH_LD_MD: an imageblock kernel's sample size.

    `tensors` is tensor.arguments() of the kernel's reflection: {slot: type name}.

    `ift` marks a kernel that takes an intersection function table (intersection.py).

    `calls` is dylib.link()'s summary for a kernel that calls dynamic library
    functions linked after main: its register count covers theirs.
    With context (a kernel with linked functions, ftab.py) the function call
    context pointers come back apart, for ftab.context() to admit. A kernel
    takes one or the other until the two have one combined form.
    """
    m = Table(metadata).table(0)
    ld = Table(linker).table(0)
    if ld.blob(2) != b"compute" or ld.blob(7) != function.encode():
        raise ValueError("unexpected linked kernel")
    # A dynamic library call context also fills the head of the pointer table
    # with relocated words: only has_intersect_ray makes them ray-tracing words.
    # Any other relocated entry fails the pointer checks below.
    rt = rtmeta.decode(metadata, linker, "compute") if rtmeta.has_intersect_ray(metadata) else None
    if rt is not None and calls:
        raise ValueError("unsupported ray-tracing kernel: dynamic library calls")
    if rt is not None:
        size = rt["ld27_rt_bytes"]
        profile = (rt["ld35_instancing"], size, rt["ld29_rt"], value(ld, 32))
        m5_query = (profile == (0, RT_M5_QUERY_BYTES, 1, 112) and 120 not in rt["roles"]
                    and rt["entry_ipr_bytes"] == rt["largest_ipr_bytes"] == 20
                    and rt["request_load"] is None and not ift)
        if size == RT_M5_QUERY_BYTES and not m5_query:
            raise ValueError("unsupported ray-tracing kernel on M5: intersection_query "
                             "needs the 244-byte RIA3 candidate queue layout")
        compact = not rt["ld35_instancing"] and 0 < size <= RT_COMPACT_BYTES
        m5_instance = (profile == (1, RT_M5_DRIVER_BYTES, 1, 232) and 120 not in rt["roles"]
                       and rt["entry_ipr_bytes"] == rt["largest_ipr_bytes"] == 20)
        if not rt["admitted"] or size > RT_DRIVER_BYTES or not (compact or m5_instance or m5_query or profile in (
                (0, RT_QUERY_BYTES, 1, 112), (1, RT_INSTANCE_BYTES, 1, 232))):
            raise ValueError("unsupported ray-tracing kernel")
    imageblock = 0
    if IMAGEBLOCK_FIELD in present(m):
        if value(m, IMAGEBLOCK_FIELD, 1) != 1 or arch is None:
            raise ValueError("unsupported compute imageblock layout")
        a = Table(arch).table(0)
        only(a, {0}, "compute imageblock layout")
        imageblock = value(a, 0)
        if not 0 < imageblock <= MAX_IMAGEBLOCK_SAMPLE:
            raise ValueError(f"unsupported compute imageblock of {imageblock}-byte samples")
        if rt or calls or context:
            raise ValueError("unsupported compute imageblock with ray tracing, dynamic library calls"
                             " or linked functions")
    matrix = matrix_unit(m)
    if matrix and (rt or calls or context):
        raise ValueError("unsupported matrix-unit kernel with ray tracing, dynamic library calls or linked functions")
    only(m, METADATA_FIELDS | ({IMAGEBLOCK_FIELD} if imageblock else set()) | (GEMM_FIELDS if matrix else set())
         | (RT_METADATA_FIELDS if rt else set()), "compute metadata")
    only(ld, LINKER_FIELDS | (RT_LINKER_FIELDS if rt else set()), "compute linker")
    if any(m.vector(i) for i in (6, 8, 12)):
        raise ValueError("unsupported uniform layout")

    uniforms = 2 * value(m, 1)
    literal = m.blob(13)
    table_bytes, block_bytes = value(m, 3), value(m, 9)
    if uniforms > 512 or table_bytes % 8 or block_bytes % 4 or block_bytes > 1024:
        raise ValueError("invalid uniform layout")
    used = bytearray(uniforms)

    def reserve(start, count):
        if (count <= 0 or (start | count) & 1 or start + count > uniforms
                or any(used[start:start + count])):
            raise ValueError("overlapping or invalid uniform range")
        used[start:start + count] = b"\1" * count

    table_start = flag = None
    ranges = []
    for e in m.tables(2):
        only(e, range(5), "uniform range")
        kind, source = value(e, 0), value(e, 1)
        count, start, offset = 2 * value(e, 2), 2 * value(e, 3), 4 * value(e, 4)
        reserve(start, count)
        if kind == 3:
            if source or offset or table_start is not None or 2 * count != table_bytes:
                raise ValueError("invalid pointer table range")
            table_start = start
        elif kind == 5 and rt and source in RT_LOADS:
            if offset or count != RT_LOADS[source] or any(r[1] == source for r in ranges):
                raise ValueError("invalid ray-tracing driver load")
            ranges.append((5, source, start, count, 0, b""))
        elif kind == 5 and calls and source == CALL_FLAG:
            if offset or count != 2 or flag is not None:
                raise ValueError("invalid call context flag")
            # Zero: main skips the call context prologue.
            flag = start
            ranges.append((6, 0, start, count, 0, bytes(4)))
        elif kind == 5:
            icb = source == ICB_TABLE and not calls and not context
            if not (source < 31 or source in (GRID_A, GRID_B, STAGE_IN) or icb):
                raise ValueError(f"unsupported uniform load source {source}")
            if icb and offset + 2 * count > ICB_TABLE_BYTES:
                raise ValueError("invalid indirect command buffer table range")
            if source == STAGE_IN and offset + 2 * count > STAGE_IN_BYTES:
                raise ValueError("invalid stage-in region range")
            ranges.append((5, source, start, count, offset, b""))
        elif kind == 6:
            if source or offset + 2 * count > len(literal):
                raise ValueError("invalid literal range")
            ranges.append((6, 0, start, count, 0, literal[offset:offset + 2 * count]))
        elif kind == LITERAL_ADDRESS:
            # A 64-bit pointer into the literal blob (measured): the recipe carries the literal
            # from that offset on, its byte count in the offset field.
            if source or count != 4 or offset >= len(literal):
                raise ValueError("invalid literal address range")
            ranges.append((LITERAL_ADDRESS, 0, start, count, len(literal) - offset, literal[offset:]))
        elif kind == 0:
            if source or offset + 2 * count > block_bytes:
                raise ValueError("invalid driver constant range")
            ranges.append((0, 0, start, count, offset, b""))
        else:
            raise ValueError(f"unsupported uniform range kind {kind}")
    if bool(table_bytes) != (table_start is not None):
        raise ValueError("missing pointer table range")
    if calls and flag is None:
        raise ValueError("missing call context flag")
    if bool(block_bytes) != any(r[0] == 0 for r in ranges):
        raise ValueError("unbound driver constant block")
    if len(ranges) + (table_start is not None) > MAX_RANGES:
        raise ValueError("too many uniform ranges")

    if rt and (RT_SCALAR not in {r[1] for r in ranges if r[0] == 5} or table_bytes < RT_TABLE_BYTES
               or rt["table_start"] != table_start):
        raise ValueError("invalid ray-tracing runtime layout")
    # A primitive intersection_query builds the request in registers. A
    # missing request DMA on an intersector can mean an intersection function
    # table, whose kernel indexes the request record in its constant program.
    if ift:
        if not rt or profile not in RT_IFT_PROFILES or rt["request_load"] is not None:
            raise ValueError("unsupported intersection function table profile")
    elif rt and rt["ld27_rt_bytes"] in (RT_QUERY_BYTES, RT_M5_QUERY_BYTES):
        if rt["request_load"] is not None:
            raise ValueError("unsupported ray-tracing kernel: mixed query requests")
    elif rt and rt["request_load"] is None:
        raise ValueError("unsupported ray-tracing kernel: intersection function table")
    if calls and context:
        raise ValueError("linked functions with dynamic library calls")
    if rt and context:
        raise ValueError("ray tracing with linked functions")
    pointers = call_context(m, table_start, table_bytes, bool(tensors)) if calls else []
    contexts = []
    for e in m.tables(4):
        only(e, range(4), "pointer")
        kind, source, offset, flags = value(e, 0), value(e, 1), 4 * value(e, 2), value(e, 3)
        if calls and offset < CALL_CONTEXT_BYTES:
            continue  # checked by call_context
        if rt and offset < RT_TABLE_BYTES:
            continue  # the runtime words, checked by rtmeta.decode
        if context and (kind == ftab.DRIVER or (kind == ftab.USER and source in ftab.CONTEXT)):
            if table_start is None or offset % 8 or offset + 8 > table_bytes or flags:
                raise ValueError("invalid function call context pointer")
            contexts.append((kind, source, offset))
            continue
        if kind != 5 or table_start is None or offset % 8 or offset + 8 > table_bytes or flags & ~1:
            raise ValueError("invalid pointer table entry")
        if not (source < 31 or source in DRIVER_SOURCES or source in (ICB_TABLE, TENSORS)):
            raise ValueError(f"unsupported pointer source {source}")
        if flags and source >= 31 and source not in (IMAGES, HEAP_IMAGES):
            raise ValueError("writable driver pointer")
        pointers.append((source, offset, flags))
    if (len({p[1] for p in pointers}) != len(pointers)
            or len({p[0] for p in pointers}) != len(pointers)
            or len({p[1] for p in pointers} | {c[2] for c in contexts}) != len(pointers) + len(contexts)
            or bool(table_bytes) != bool(pointers or contexts)):
        raise ValueError("missing or duplicate pointer")

    constants = []
    for e in m.tables(10):
        only(e, range(3), "driver constant")
        kind, index, offset = value(e, 0), value(e, 1), 4 * value(e, 2)
        if kind == IMAGE_HEAP_INDEX:
            if not (index < 128 or index == HEAP_EXTRA) or offset + 4 > block_bytes:
                raise ValueError("invalid image heap index")
            index = HEAP_EXTRA_SLOT if index == HEAP_EXTRA else index
        elif kind == ATTRIBUTE_STRIDE:
            if index >= 31 or offset + 4 > block_bytes:
                raise ValueError("invalid attribute stride")
        elif kind != LOCAL_ARGUMENT_OFFSET:
            raise ValueError(f"unsupported driver constant {kind}")
        elif index >= 31 or offset + 4 > block_bytes:
            raise ValueError("invalid threadgroup argument")
        constants.append((kind, index, offset))
    if (len({c[:2] for c in constants}) != len(constants)
            or len({c[2] for c in constants}) != len(constants)):
        raise ValueError("duplicate driver constant")
    heap = {c[1] for c in constants if c[0] == IMAGE_HEAP_INDEX and c[1] != HEAP_EXTRA_SLOT}

    program, = m.tables(26)
    only(program, range(4), "constant program")
    if program.blob(0) not in CONSTANT_PROGRAMS:
        raise ValueError("unexpected constant program")
    live = [unpack_from("<I", metadata, p)[0] for p in program.vector(3)]
    if len(set(live)) != len(live) or any(x >= uniforms or not used[x] for x in live):
        raise ValueError("constant program input outside uniform ranges")

    callee = calls["gprs"] if calls else 0
    if callee % 2 or callee > 256:
        raise ValueError("invalid callee registers")
    sizes = dict(gprs=max(2 * value(m, 0), callee), pre_gprs=2 * value(program, 2),
                 staging=value(m, 38) // 2, pre_staging=value(m, 37) // 2,
                 scratch=value(m, 14), pre_scratch=value(m, 31), shared=value(m, 28))
    if (not 0 < sizes["gprs"] <= 256 or sizes["pre_gprs"] > 256
            or any(value(m, i) % 2 or value(m, i) > 0x1fffe for i in (37, 38))
            or value(m, 42) > value(m, 38) or value(m, 41) > sizes["scratch"]
            or sizes["scratch"] % 4 or sizes["scratch"] > 262140 or sizes["pre_scratch"] > 4096
            or sizes["shared"] > MAX_SHARED):
        raise ValueError("invalid launch sizes")

    reads = ld.scalar(9, 8) | ld.scalar(10, 8) << 64
    writes = ld.scalar(11, 8) | ld.scalar(12, 8) << 64
    samplers = value(ld, 13, 8)
    words = sampler_words(ld, linker)
    sources = {p[0] for p in pointers}
    # Field 14 has the low word of every written texture: PBE writes and atomics.
    # Those 11 does not list are written through the heap.
    heap_writes = value(ld, 14) & ~writes
    if (value(ld, 14) & writes != writes & 0xffffffff
            or (heap_writes and HEAP_TEXTURES not in sources)):
        raise ValueError("inconsistent texture write masks")
    if samplers >> 16 or len(words) > 16:
        raise ValueError("unsupported sampler layout")
    # Heap indices as data (HD): the kernel stores the textures' handles and touches neither a
    # heap nor a texture table nor any texture's texels.
    heap_data = bool(heap) and not (reads | writes | heap_writes) and not sources & {
        TEXTURES, IMAGES, HEAP_TEXTURES, HEAP_IMAGES, HEAP_INFO}
    if heap and not heap_data and not sources & {HEAP_TEXTURES, HEAP_INFO}:
        raise ValueError("image heap indices disagree with the texture heap")
    masked = reads | writes | heap_writes
    if any(slot >= 32 and not masked >> slot & 1 for slot in heap):
        # Field 14 holds the atomic textures of slots 0..31 only.
        raise ValueError("unsupported texture heap slot")
    if heap and (masked & ~sum(1 << s for s in heap)
                 or (sources & {TEXTURES, IMAGES} and sum(1 << s for s in heap) != masked)):
        # The texture and image tables stay dense over the masks: refuse a
        # heap texture they would not list.
        raise ValueError("texture heap disagrees with texture masks")
    textures = [(slot, (ACCESS_READ if reads >> slot & 1 or not masked >> slot & 1 else 0)
                 | (ACCESS_WRITE if (writes | heap_writes) >> slot & 1 else 0)
                 | (ACCESS_HEAP_WRITE if heap_writes >> slot & 1 else 0))
                for slot in range(128) if (masked >> slot & 1) or slot in heap]
    bound = [slot for slot in range(16) if samplers >> slot & 1]
    if ((TEXTURES in sources and not textures)
            or (textures and not heap_data and not sources & {TEXTURES, IMAGES, HEAP_TEXTURES, HEAP_INFO})):
        raise ValueError("texture table disagrees with texture masks")
    if (IMAGES in sources) != bool(writes):
        raise ValueError("image table disagrees with write mask")
    if HEAP_SAMPLERS in sources:
        # A bindless kernel names its own sampler states (the words, in GPU_LD_MD
        # order) as sampler-heap indices 0..n-1; Borealis puts them in the heap
        # entries reserved in front of the Metal samplers (hk_isim_heaps.h).
        if bound or SAMPLERS in sources:
            raise ValueError("bound samplers in a bindless kernel")
    elif (SAMPLERS in sources) != bool(bound or words):
        raise ValueError("sampler table disagrees with samplers")

    writable = {p[0] for p in pointers if p[2] and p[0] < 31}
    loaded = {r[1] for r in ranges if r[0] == 5 and r[1] < 31}
    icb_table = None
    icb_loads = any(r[0] == 5 and r[1] == ICB_TABLE for r in ranges)
    if (ICB_TABLE in sources and not calls) or icb_loads:  # with calls, 49 is CALL_CONTEXT's
        # The kernel writes command words through the table: it has effects even with no writable buffer.
        free = sorted(set(range(31)) - {x for x in sources | loaded if x < 31})
        if not free:
            raise ValueError("no free buffer slot for the indirect command buffer table")
        icb_table = free[-1]
        pointers = [(icb_table if p[0] == ICB_TABLE else p[0], p[1], p[2]) for p in pointers]
        ranges = [(5, icb_table, *r[2:]) if r[:2] == (5, ICB_TABLE) else r for r in ranges]
        sources = (sources - {ICB_TABLE}) | {icb_table}
        loaded |= {icb_table} if icb_loads else set()
    # Tensor arguments (tensor.py): every one the kernel reads through the table at source 64.
    named = {int(slot): tensor.admit(name) for slot, name in (tensors or {}).items()}
    bound_tensors = {slot for slot in named if slot in sources}
    if named and (rt or calls or context):
        raise ValueError("tensor arguments with ray tracing, linked functions or dynamic library "
                         "calls are not carried yet")
    if bound_tensors and TENSORS not in sources:
        raise ValueError("tensor argument without the tensor table")
    if TENSORS in sources and not bound_tensors:
        raise ValueError("tensor table without a bound tensor argument (tensors from argument "
                         "buffers are not carried)")
    if loaded & set(named):
        raise ValueError("uniform load from a tensor argument")
    buffers = [(slot, ACCESS_READ | (ACCESS_WRITE if slot in writable else 0)
                | (ACCESS_BOUNDS if slot in loaded | bound_tensors else 0)
                | (ACCESS_TENSOR if slot in bound_tensors else 0))
               for slot in sorted((sources | loaded) - set(DRIVER_SOURCES) - {CALL_RECORD, TENSORS})]
    stage_in = STAGE_IN in sources or any(r[0] == 5 and r[1] == STAGE_IN for r in ranges)
    strides = {c[1] for c in constants if c[0] == ATTRIBUTE_STRIDE}
    if strides and (not stage_in or not strides <= {b[0] for b in buffers}):
        raise ValueError("attribute stride without its stage-in buffer")
    buffers = [(slot, access | (ACCESS_STRIDE if slot in strides else 0)) for slot, access in buffers]
    push = (len(buffers) + len(loaded | bound_tensors) + len(textures) + len(bound)
            + (STAGE_IN_WORDS if stage_in else 0) + len(strides))
    if push > MAX_PUSH_WORDS:
        raise ValueError(f"{push} resource words exceed the push window")
    limit = value(ld, 31) or 1024
    # Bindless textures are in no mask: the heaps a kernel reads say what it does with images.
    heap_images = HEAP_IMAGES in sources
    # A buffer may hold addresses the kernel stores through, which no metadata field records:
    # only a kernel that reads no buffer is known not to write memory outside its images.
    flags = ((FLAG_WRITES if writable or writes or heap_writes or heap_images or buffers
                 or icb_table is not None else 0)
             | (FLAG_MATRIX if matrix or 44 in present(ld) else 0)
             | (FLAG_WRITES_IMAGES if writes or heap_writes or heap_images else 0)
             | (FLAG_READS_IMAGES if any(t[1] & ACCESS_READ for t in textures)
                or HEAP_TEXTURES in sources else 0)
             | (FLAG_RAY_TRACING if rt else 0)
             | (FLAG_STAGE_IN if stage_in else 0)
             | (FLAG_IMAGEBLOCK if imageblock else 0))
    plan = dict(
        sizes, uniforms=uniforms, live=sorted(live), table_start=table_start or 0,
        table_bytes=table_bytes, block_bytes=block_bytes,
        ranges=sorted(ranges, key=lambda r: r[2]), pointers=sorted(pointers, key=lambda p: p[1]),
        constants=sorted(constants, key=lambda c: c[2]),
        threadgroups=sorted({c[1] for c in constants if c[0] == LOCAL_ARGUMENT_OFFSET}),
        buffers=buffers, textures=textures,
        samplers=bound, words=words, flags=flags, main_offset_bytes=value(ld, 6),
        max_threads=group_threads(limit, sizes["gprs"], accept),
        **({} if icb_table is None else {"icb_table": icb_table}),
        **({"imageblock": imageblock} if imageblock else {}),
        **({"context": contexts} if context else {}))
    if calls:
        plan["call_flag"] = flag  # dylib.prologue() checks main tests it
    if ift:
        ria3 = 120 not in rt["roles"] and rt["entry_ipr_bytes"] == rt["largest_ipr_bytes"] == 20
        plan["intersection"] = (RT_IFT_PROFILES[profile][0 if ria3 else 1], bool(rt["ld35_instancing"]))
    if rt:
        plan.update(rt_driver_bytes=rt["ld27_rt_bytes"], rt_ld32=value(ld, 32), rt_m5_instance=m5_instance,
                    rt_m5_query=m5_query)
    return plan


def image(chip, text, info, main, program, body=None):
    """(code, entry, constant program bytes) for the compiler's text: the constant program
    (`program`, padded up to the next symbol) at 0 and main right after it. hk links only the
    bytes from main on, so functions Apple places between the constant program and main must
    follow it: `body` is main with every such function after it and each call that crosses
    re-encoded (relocate.move, run by batch.py). An empty constant program is dropped."""
    entry = info["main_offset_bytes"]
    if (entry > len(text) or text[entry:entry + len(main)] != main
            or len(program) > entry or text[:len(program)] != program):
        raise ValueError("inconsistent compute image")
    if len(program) + len(main) != len(text):
        # relocate.move keeps main's length and re-encodes only the calls that cross.
        tail, head = len(text) - entry, entry - len(program)
        if body is None or len(body) != tail + (head and head + -tail % 64):
            raise ValueError("outlined functions without a relocated body")
        main = body
    try:
        check_preamble(chip, "compute", program)
    except ValueError:
        pass
    else:
        if info["live"]:
            raise ValueError("empty constant program with live inputs")
        return main, 0, 0
    size = program_size(program, len(program))
    if not info["pre_gprs"]:
        raise ValueError("constant program without registers")
    return program + main, len(program), size


def contained(chip, program, mesa):
    """Refuse a constant program that branches out of itself: the functions after it move."""
    if mesa is None:
        raise ValueError("outlined functions need the instruction tables")
    from relocate import branches, isa
    decoder, buckets = isa(Path(mesa), isa_of(chip))
    starts, moves, _ = branches(program, decoder, buckets, 0)
    if any(target not in starts for *_, target in moves):
        raise ValueError("constant program branches out of itself")


def program_size(text, entry):
    """The constant program's length: up to its END, before the NOP padding."""
    size = entry
    while size and text[size - 2:size] == b"\x06\x00":
        size -= 2
    if not size or text[size - 4:size] != b"\x0e\x00\x00\x00":
        raise ValueError("unterminated constant program")
    return size


def linked(chip, directory, stage, mesa):
    """Lay out a kernel with linked functions and finish its plan (ftab.py).

    Writes {chip}.compute.linked (constant program, then main, then every callee
    and helper) and {chip}.compute.isf (the ISF1 trailer). Returns what the
    reply needs: their digests, the table slots and the context pointers the
    driver fills."""
    from hashlib import sha256
    from relocate import isa
    data = (directory / "pipeline.gpubin").read_bytes()
    if stage.get("intersection"):
        import intersection
        metadata = [(directory / f"{chip}.compute.{k}").read_bytes() for k in ("GPU_METADATA", "GPU_LD_MD")]
        plan = inspect(*metadata, stage["linked"], ift=True)
        code, entry, functions, tables, trailer = intersection.layout(data, chip, stage, plan, mesa)
        (directory / f"{chip}.compute.linked").write_bytes(code)
        (directory / f"{chip}.compute.isf").write_bytes(trailer)
        return dict(body_sha256=sha256(code).hexdigest(), isf_sha256=sha256(trailer).hexdigest(),
                    body_entry=entry, tables=tables, context=[], functions=functions, patches=0)
    obj = ftab.stage_object(data, chip)
    text, names, relocs = ftab.text_symbols(obj)
    plan = inspect(ftab.metadata(obj, "GPU_METADATA"), ftab.metadata(obj, "GPU_LD_MD"),
                   stage["linked"], context=True)
    # 51 and the table words are the function call context here: no texture,
    # sampler or heap source (owned by modern-argbuf) may be live beside it.
    if (plan["textures"] or plan["samplers"] or plan["words"]
            or any(c[0] != LOCAL_ARGUMENT_OFFSET for c in plan["constants"])
            or any(p[0] >= 31 for p in plan["pointers"])):
        raise ValueError("textures or samplers beside linked functions")
    tables = ftab.reflection_tables(data)
    if not tables:
        raise ValueError("linked functions without a visible function table")
    code, entry, functions, patches = ftab.layout(chip, text, names, relocs, mesa, stage["linked_functions"])
    if entry > plan["main_offset_bytes"] or not plan["pre_gprs"]:
        raise ValueError("unexpected constant program")
    arch = isa_of(chip)
    decoder, buckets = isa(mesa, arch)
    operands = ftab.uniform_fields(mesa, arch)
    tps = ftab.tps_inputs(plan["live"])
    main_reads = ftab.uniform_reads(code[entry:], decoder, buckets, operands)
    reads = ftab.uniform_reads(code[:entry], decoder, buckets, operands, tps) | main_reads
    indexed = ftab.indexed_words(code[:entry], decoder, buckets, tps)
    buffers = {source: offset for source, offset, _ in plan["pointers"] if source < 31}
    tables = ftab.called_tables(tables, buffers)
    if len(tables) == 1 and tables[0] not in buffers:
        names_used = {name for _, _, name, _, _ in ftab.instructions(code, decoder, buckets)}
        pointers = ftab.folded_context(plan["context"], buffers, tables, plan["table_start"], reads,
                                       patches, names_used)
    else:
        pointers = ftab.context(plan["context"], buffers, tables, plan["table_start"], reads, indexed, main_reads)
    trailer = ftab.encode(tables, functions, patches)
    stack = ftab.indirect_stack(obj, text, names, stage["linked_functions"], decoder, buckets,
                                ftab.metadata(obj, "GPU_METADATA"))
    (directory / f"{chip}.compute.linked").write_bytes(code)
    (directory / f"{chip}.compute.isf").write_bytes(trailer)
    return dict(body_sha256=sha256(code).hexdigest(), isf_sha256=sha256(trailer).hexdigest(),
                body_entry=entry, tables=tables, context=pointers, functions=functions,
                patches=len(patches), program_patches=ftab.program_patches(patches), stack=stack)


def encode(chip, info, code, entry, pre_size, digest, functions=b"", *, accept=None):
    """Pack the ISC1 blob. Keep in sync with isim_decode_compute. functions
    is the ISF1 trailer of a kernel with linked functions (ftab.encode)."""
    if chip not in CHIPS or len(digest) != 32:
        raise ValueError("invalid compute recipe identity")
    if info["flags"] & FLAG_RAY_TRACING and chip not in RT_CHIPS:
        raise ValueError(f"ray tracing is not supported on {chip}")
    if info.get("intersection"):
        if chip not in info["intersection"][0] or not info["flags"] & FLAG_RAY_TRACING:
            raise ValueError(f"unsupported linked intersection function table on {chip}")
        if not functions.startswith(b"ISF1"):
            raise ValueError("intersection function table without its linked programs")
        form = RT_IFT_HAL200_ACCEPT if chip in RT_HAL200_CHIPS else RT_IFT_ACCEPT
        if accept is None or not {"ISC1", "RT", "CF", form} <= accept[0]:
            raise ValueError(f"driver lacks linked intersection functions ({form})")
    elif functions and info["flags"] & FLAG_RAY_TRACING:
        raise ValueError("linked functions with ray tracing")
    # GEN1's 72-byte primitive profile cannot run a RIA3 instance program.
    if info.get("rt_m5_instance") and chip not in AGX3C:
        raise ValueError(f"unsupported RIA3 instance intersector on {chip}")
    if info.get("rt_m5_query"):
        if chip not in AGX3C or info.get("rt_m5_instance") or not info["flags"] & FLAG_RAY_TRACING:
            raise ValueError(f"unsupported RIA3 primitive query on {chip}")
        if accept is None or not {"ISC1", "RT", "RQ3"} <= accept[0]:
            raise ValueError("M5 intersection_query requires the 244-byte RIA3 candidate queue (RQ3)")
    expected = (RT_M5_QUERY_BYTES if info.get("rt_m5_query") else
                RT_M5_DRIVER_BYTES if info.get("rt_m5_instance") else RT_M5_COMPACT_BYTES)
    if (info["flags"] & FLAG_RAY_TRACING and chip not in RT_GEN1_CHIPS
            and info["rt_driver_bytes"] != expected):
        raise ValueError(f"unsupported ray-tracing kernel on {chip}: "
                         f"{info['rt_driver_bytes']} SCS driver bytes per thread")
    if (info["flags"] & FLAG_RAY_TRACING and chip in RT_GEN1_CHIPS
            and info["rt_driver_bytes"] not in RT_GEN1_DRIVER_BYTES):
        raise ValueError(f"ray-tracing kernel refused on {chip}: triangle-leaf hit protocol "
                         f"unverified (rt_layout.md), {info['rt_driver_bytes']} SCS driver bytes per thread")
    # rt_layout.md "G15S dispatch and missed rays".
    if (info["flags"] & FLAG_RAY_TRACING and chip in RT_GEN1_CHIPS and chip not in RT_HAL200_CHIPS
            and info["rt_driver_bytes"] == RT_INSTANCE_BYTES
            and (accept is None or "RI92" not in accept[0])):
        raise ValueError(f"ray-tracing kernel refused on {chip}: driver lacks corrected static "
                         "instance traversal (RI92, rt_layout.md)")
    counts = [len(info[k]) for k in ("buffers", "textures", "samplers", "words", "live",
                                     "pointers", "ranges", "constants", "threadgroups")]
    # A dropped constant program takes its launch sizes with it.
    pre = (info["pre_scratch"], info["pre_gprs"], info["pre_staging"]) if pre_size else (0, 0, 0)
    blob = bytearray(pack(HEADER, b"ISC1", chip.encode(), digest, len(code), entry, pre_size,
                          info["scratch"], pre[0], info["shared"], info["gprs"],
                          info["staging"], pre[1], pre[2], info["uniforms"],
                          info["max_threads"], info["table_start"], info["table_bytes"],
                          info["block_bytes"],
                          # header bytes 82..84: a ray-tracing kernel's SCS driver bytes (FLAG_LINKED marks
                          # linked functions, including intersection functions)
                          info.get("rt_driver_bytes", 0),
                          info["flags"] | (FLAG_LINKED if functions else 0), *counts))
    for slot, access in info["buffers"] + info["textures"]:
        blob += pack("<BB", slot, access)
    blob += bytes(info["samplers"])
    blob += pack(f"<{len(info['words'])}Q", *info["words"])
    blob += pack(f"<{len(info['live'])}H", *info["live"])
    for source, offset, flags in info["pointers"]:
        blob += pack("<BHB", source, offset, flags)
    for kind, source, start, count, offset, literal in info["ranges"]:
        blob += pack("<BBHHI", kind, source, start, count, offset) + literal
    for kind, index, offset in info["constants"]:
        blob += pack("<BBH", kind, index, offset)
    blob += bytes(info["threadgroups"])
    if info["flags"] & FLAG_IMAGEBLOCK:
        blob += bytes([info["imageblock"]])
    return bytes(blob + functions)


def _state(state):
    data = json.loads(state)
    if (not isinstance(data, dict) or set(data) - {"stage_input"} != {"constants"}
            or not isinstance(data["constants"], list)):
        raise ValueError("invalid compute state")
    return data


def _natural(value, limit):
    if type(value) is not int or not 0 <= value < limit:
        raise ValueError("invalid stage input value")
    return value


def _metal(table, raw):
    """Metal's name of the raw value `raw` of a metalenum table."""
    names = [m for v, m in table.values() if v == raw and type(raw) is int]
    if len(names) != 1:
        raise ValueError("unknown stage input enumeration")
    return names[0]


# The step functions a kernel's fetch takes: a thread position in the grid,
# directly or through the index buffer, or one element for every thread.
STAGE_IN_STEPS = ("Constant", "ThreadPositionInGridX", "ThreadPositionInGridY",
                  "ThreadPositionInGridXIndexed", "ThreadPositionInGridYIndexed")


def stage_input(state):
    """Apple's stage_input_descriptor for the request state's stage input, or None.

    mtlvk writes MTLStageInputOutputDescriptor's raw values: the index type and
    buffer, each layout an attribute reads (by buffer index) and each attribute
    (by attribute index). Apple's script lists both by position: the slots in
    between take Metal's defaults (stride 0, PerVertex, rate 1, and an Invalid
    attribute), which Apple refuses wherever an attribute reads them. A
    dynamic stride (MTLBufferLayoutStrideDynamic, null here) is Apple's
    DYNAMIC_STRIDE: the kernel reads the bind stride (ATTRIBUTE_STRIDE).
    Apple's compiler refuses every vertex step function (PerVertex,
    PerInstance, PerPatch, PerPatchControlPoint) on a layout an attribute
    reads, on every chip: so does this.
    """
    data = _state(state)
    if "stage_input" not in data:
        return None
    data = data["stage_input"]
    if (not isinstance(data, dict)
            or set(data) != {"index_type", "index_buffer_index", "layouts", "attributes"}
            or not isinstance(data["layouts"], list) or not isinstance(data["attributes"], list)
            or not data["attributes"]):
        raise ValueError("invalid stage input")
    by_buffer, by_index = {}, {}
    for layout in data["layouts"]:
        if not isinstance(layout, dict) or set(layout) != {"index", "stride", "step_function", "step_rate"}:
            raise ValueError("invalid stage input layout")
        index = _natural(layout["index"], 31)
        stride = layout["stride"]
        stride = DYNAMIC_STRIDE if stride is None else _natural(stride, 1 << 31)
        step = _metal(STEPFUNCTION, layout["step_function"])
        if step not in STAGE_IN_STEPS:
            raise ValueError(f"unsupported stage input step function {step}")
        if index in by_buffer:
            raise ValueError("duplicate stage input layout")
        by_buffer[index] = {"stride": stride,
                            "step_rate": _natural(layout["step_rate"], 1 << 31),
                            "step_function": step}
    for attribute in data["attributes"]:
        if not isinstance(attribute, dict) or set(attribute) != {"index", "format", "offset", "buffer_index"}:
            raise ValueError("invalid stage input attribute")
        index = _natural(attribute["index"], 31)
        fmt = _metal(ATTRIBUTEFORMAT, attribute["format"])
        if fmt == "Invalid" or index in by_index:
            raise ValueError("invalid stage input attribute")
        by_index[index] = {"format": fmt, "offset": _natural(attribute["offset"], 1 << 31),
                           "buffer_index": _natural(attribute["buffer_index"], 31)}
    if {a["buffer_index"] for a in by_index.values()} != set(by_buffer):
        raise ValueError("stage input layouts disagree with attributes")
    default = {"stride": 0, "step_rate": 1, "step_function": "PerVertex"}
    invalid = {"format": "Invalid", "offset": 0, "buffer_index": 0}
    return {
        "index_type": _metal(INDEXTYPE, data["index_type"]),
        "index_buffer_index": _natural(data["index_buffer_index"], 31),
        "layouts": [by_buffer.get(i, default) for i in range(max(by_buffer) + 1)],
        "attributes": [by_index.get(i, invalid) for i in range(max(by_index) + 1)],
    }


def specialization(state):
    """Function constant values from the compute request's JSON state."""
    data = _state(state)
    values = []
    for c in data["constants"]:
        if not isinstance(c, dict) or set(c) not in ({"index", "type", "value"}, {"name", "type", "value"}):
            raise ValueError("invalid function constant")
        # JSON bools are ints and lists are unhashable: compare the exact type first.
        if type(c["type"]) is not int or c["type"] not in TYPES or not isinstance(c["value"], str):
            raise ValueError("unsupported function constant type")
        name, fmt, n = TYPES[c["type"]]
        raw = bytes.fromhex(c["value"])
        size = len(pack(f"<{fmt}", 0))
        if len(raw) == n * size + (size if n == 3 else 0):
            raw = raw[:n * size]
        if len(raw) != n * size:
            raise ValueError("function constant size")
        items = list(unpack_from(f"<{n}{fmt}", raw))
        if fmt in "fe" and any(x != x or x in (float("inf"), float("-inf")) for x in items):
            raise ValueError("non-finite function constant")
        if "index" in c:
            if type(c["index"]) is not int or not 0 <= c["index"] < 65536:
                raise ValueError("invalid function constant index")
            ident = {"id_type": "FunctionConstantIndex", "id": {"data": c["index"]}}
        else:
            if not isinstance(c["name"], str) or not NAME.fullmatch(c["name"]):
                raise ValueError("invalid function constant name")
            ident = {"id_type": "FunctionConstantName", "id": c["name"]}
        values.append(dict(ident, value_type=name, value={"data": items if n > 1 else items[0]}))
    return values


def script(pipeline):
    """The applegpu-nt pipeline script, specialized where the request has constants."""
    name = pipeline["compute_function"]
    entry = {"compute_function": name}
    if pipeline.get("linked_functions") or pipeline.get("private_functions"):
        if pipeline.get("constants"):
            raise ValueError("function constants with linked functions")
        entry["linked_functions"] = {}
        if pipeline.get("linked_functions"):
            entry["linked_functions"]["functions"] = list(pipeline["linked_functions"])
        if pipeline.get("private_functions"):
            # Static linking: Apple inlines or calls them inside the kernel's
            # own text, so the kernel takes the ordinary path.
            entry["linked_functions"]["private_functions"] = list(pipeline["private_functions"])
    if pipeline.get("max_total_threads"):
        entry["max_total_threads_per_threadgroup"] = pipeline["max_total_threads"]
    if pipeline.get("stage_input"):
        entry["stage_input_descriptor"] = pipeline["stage_input"]
    result = {"pipelines": {"compute_pipelines": [entry]}}
    if pipeline.get("constants"):
        special = SPECIALIZED.format(name)
        result["libraries"] = {"specialized_functions": [{
            "label": "S", "function": name, "specialized_name": special,
            "constant_values": pipeline["constants"]}]}
        entry["compute_function"] = f"alias:S#{special}"
    return result


def linked_name(pipeline):
    name = pipeline["compute_function"]
    return SPECIALIZED.format(name) if pipeline.get("constants") else name


def summary(plan):
    """The inspected plan for report.json: literals as hex."""
    return dict(plan, ranges=[dict(kind=k, source=s, start=a, count=n, offset=o, literal=l.hex())
                              for k, s, a, n, o, l in plan["ranges"]])


def check_m5_query_trace(code, mesa):
    """Static primitive query with P15 at 832 and ten P16 records per lane."""
    from relocate import instructions, isa
    if mesa is None:
        raise ValueError("M5 intersection_query requires the instruction tables")
    ops = list(instructions(code, *isa(Path(mesa), "agx3c")))
    control = set()
    fields = set()
    traces = waits = 0
    stride = False
    for _, _, op, _, f in ops:
        if op == "intersect_ray":
            if f[85] != 1 or f[63] != 92 or f[70] != 2:
                raise ValueError("unsupported M5 intersection_query request")
            traces += 1
        elif op in ("ldscs", "stscs") and f[71] == 832 and f[70] == 2:
            control.add(op)
        elif op == "ldscs":
            waits += bool(f[67] and f[71] == 51)
            if f[70] == 0:
                fields.add(f[71])
        elif op == "imadd32" and f[38] == 1 and f[30] == 200:
            stride = True
    if (not traces or waits < traces or control != {"ldscs", "stscs"} or not stride
            or not {960, 966, 968, 976} <= fields):
        raise ValueError("unsupported M5 intersection_query 244-byte RIA3 candidate queue")


def check_m5_instance_trace(code, mesa):
    """Require the static RIA3 result and level records, including a six-byte committed pointer."""
    if mesa is None:
        raise ValueError("G17S instance intersector needs the instruction tables")
    from relocate import instructions, isa
    trace = flags = hit = wait = False
    parts = set()
    for _, _, name, _, f in instructions(code, *isa(Path(mesa), "agx3c")):
        if name == "intersect_ray":
            if not f[28]:
                raise ValueError("unsupported G17S instance request")
            trace = True
        elif name == "stscs" and f[70] == 3 and f[68] == 3:
            flags |= f[71] == 0
            hit |= f[71] == 256
        elif name == "ldscs":
            wait |= f[70] == 3 and f[71] == 263 and f[67] == 1
            if f[10] == 1 and f[68] == 1 and f[70] in (0, 1):
                parts.add(f[71])
    if not (trace and flags and hit and wait and {2112, 2114, 2116} <= parts):
        raise ValueError("unsupported G17S static instance payload")


def check_trace(code, ranges, mesa, *, driver_bytes, request=None):
    """Check the profile and request of every GEN1 trace.

    Field 92 selects a literal halfword (possibly odd). Intersectors use
    the slot-50 DMA uniform, or the `request` uniform an intersection function
    table was loaded to, and queries use a register request. Only
    profiles 1 and 5 use +1920, with different SCS modes.
    """
    profile, mode, label = {
        RT_PRIMITIVE_BYTES: (0, 3, "primitive intersector"),
        RT_INSTANCE_BYTES: (1, 3, "instance intersector"),
        RT_QUERY_BYTES: (5, 2, "intersection query"),
    }[driver_bytes]
    if mesa is None:
        raise ValueError(f"{label} needs the instruction tables")
    from relocate import instructions, isa
    literals = {start + i: unpack_from("<H", data, 2 * i)[0]
                for kind, _, start, count, _, data in ranges if kind == 6 for i in range(count)}
    if request is None:
        request = next((start for kind, source, start, *_ in ranges
                        if kind == 5 and source == RT_REQUEST), None)
    trace = load = store = record = False
    for _, _, name, _, fields in instructions(code, *isa(Path(mesa), "agx3b")):
        if name == "intersect_ray":
            if (fields[84] != mode or literals.get(fields[92]) != profile or
                    (mode == 3 and fields[78] != request)):
                raise ValueError(f"unsupported {label} profile or request")
            trace = True
        elif name in ("ldscs", "stscs") and fields[70] == mode and fields[71] == 1920:
            load |= name == "ldscs"
            store |= name == "stscs"
        elif name == "ldscs" and fields[71] in (2048, 2054, 2056, 2060, 2064):
            record = True
    if not trace or (profile != 0 and not (load and store)):
        raise ValueError(f"missing {label} control")
    if profile == 5 and not record:
        raise ValueError("missing intersection query candidate record")


# The ISC1 forms past the container that a driver names in its accept record
# (isim_recipe_accept: ISIM_COMPUTE_ACCEPT in hk_isim_compute_abi.h; ISR2.md, "Version
# handshake"), and what of a launch contract needs each. Add a form with its decoder.
ACCEPT_FORMS = (
    ("CH", "the texture heap", lambda sources, plan: bool(
        sources & {HEAP_TEXTURES, HEAP_IMAGES, HEAP_INFO}
        or any(c[0] == IMAGE_HEAP_INDEX for c in plan["constants"]))),
    # The Metal heaps of set 1 as one index space (Borealis hk_isim_heaps.h): a bindless kernel
    # names textures by resource IDs from argument buffers, which a recipe does not show apart
    # from ImageHeapIndex words, so any heap source needs it. A CH driver's heap tables list
    # only the bound textures, in recipe order.
    ("CB", "the Metal heaps", lambda sources, plan: bool(
        sources & {HEAP_TEXTURES, HEAP_IMAGES, HEAP_INFO, HEAP_SAMPLERS})),
    ("CS", "the stage-in region", lambda sources, plan: bool(plan["flags"] & FLAG_STAGE_IN)),
    ("CA", "the stage-in bind stride", lambda sources, plan: any(
        c[0] == ATTRIBUTE_STRIDE for c in plan["constants"])),
    ("CR", "the dynamic library call record", lambda sources, plan: CALL_RECORD in sources),
    ("RT", "ray tracing", lambda sources, plan: bool(plan["flags"] & FLAG_RAY_TRACING)),
    ("RQ3", "the 244-byte RIA3 candidate queue", lambda sources, plan: plan.get("rt_m5_query")),
    (RT_IFT_ACCEPT, "linked intersection functions", lambda sources, plan: (
        bool(plan.get("intersection")) and plan.get("chip") not in RT_HAL200_CHIPS)),
    (RT_IFT_HAL200_ACCEPT, "linked intersection functions on G16G and G17P", lambda sources, plan: (
        bool(plan.get("intersection")) and plan.get("chip") in RT_HAL200_CHIPS)),
    (RT_INSTANCE_BOX_ACCEPT, "linked bounding-box functions behind an instance", lambda sources, plan: (
        bool(plan.get("instance_boxes")) and plan.get("chip") not in RT_GEN1_CHIPS)),
    (RT_INSTANCE_BOX_GEN1_ACCEPT, "linked bounding-box functions behind an instance on G15S, G16G and G17P",
     lambda sources, plan: bool(plan.get("instance_boxes")) and plan.get("chip") in RT_GEN1_CHIPS),
    ("CI", "the compute imageblock", lambda sources, plan: bool(plan["flags"] & FLAG_IMAGEBLOCK)),
    ("CT", "the compute imageblock beside threadgroup memory", lambda sources, plan: bool(
        plan["flags"] & FLAG_IMAGEBLOCK and (plan.get("shared") or plan.get("threadgroups")))),
    ("CU", f"more than {LEGACY_RANGES} uniform ranges", lambda sources, plan: uniform_ranges(plan) > LEGACY_RANGES),
    ("TS", "tensors", lambda sources, plan: TENSORS in sources or any(
        b[1] & ACCESS_TENSOR for b in plan.get("buffers", ()))),
    ("CL", "the literal address range", lambda sources, plan: any(
        r[0] == LITERAL_ADDRESS for r in plan["ranges"])),
    ("LS", f"literal ranges past {MAX_LITERAL_BYTES} bytes", lambda sources, plan: (
        literal_bytes(plan) > MAX_LITERAL_BYTES)),
    # A kernel that stores textures' handles: ImageHeapIndex words with no heap or texture table.
    ("HD", "image heap indices as data", lambda sources, plan: (
        any(c[0] == IMAGE_HEAP_INDEX for c in plan["constants"])
        and not sources & {TEXTURES, IMAGES, HEAP_TEXTURES, HEAP_IMAGES, HEAP_INFO})),
)


# The compute part of the contract between this worker and a driver: every accept token a recipe
# can need and what the worker sends a driver that does not name it. A form of ACCEPT_FORMS, CF or CP
# is refused by name (check_accepted, reply); ISC1 refuses every kernel; without
# THREADS_ANY_REGISTERS a kernel's max_threads keeps the occupancy bound (group_threads), so a
# dispatch past it is refused by the runtime. A "trial" form is refused as well, but only test
# drivers name it until hardware has run it, so a kit may do without. suite/contract.py checks a kit's drivers against it
# before the kit is sealed. Add a token here with the code that sends it.
LINKED_PROGRAM = "CP"
CONTRACT = (
    ("ISC1", "the compute recipe container", "refused"),
    *((form, what, "trial" if form in RT_TRIALS else "refused") for form, what, _ in ACCEPT_FORMS),
    ("CF", "linked functions", "refused"),
    # Apple compares a table entry with the functions' addresses in the constant program when every
    # thread uses the same index: an ISF1 patch there (ftab.PROGRAM_PATCH).
    (LINKED_PROGRAM, "a linked function's address in the constant program", "trial"),
    ("RI92", "G15S static instance traversal", "refused"),
    (THREADS_ANY_REGISTERS, f"{MAX_THREADS} threads per threadgroup at any register count",
     "occupancy bound"),
)


def literal_bytes(plan):
    """The literal bytes a recipe for `plan` carries (uniform range kinds 6 and 9)."""
    return sum(len(r[5]) for r in plan["ranges"] if r[0] in (6, LITERAL_ADDRESS))


def check_literals(plan, accept):
    """Refuse literal ranges past MAX_LITERAL_BYTES unless the driver sizes its literal storage
    from the recipe (LS). Without an accept record the driver is one with the fixed storage."""
    if literal_bytes(plan) > MAX_LITERAL_BYTES and (accept is None or "LS" not in accept[0]):
        raise ValueError(f"driver lacks literal ranges past {MAX_LITERAL_BYTES} bytes (LS)")


def uniform_ranges(plan):
    """The uniform ranges a launch of `plan` carries: its ranges and the pointer table."""
    return len(plan["ranges"]) + bool(plan.get("table_bytes"))


def check_accepted(plan, accept):
    """Refuse, by name, a launch contract the requesting driver cannot decode. `accept` is
    dynamic.accepted's (forms, ISR2 tags): a request without the record comes from a driver
    that takes ISR1 alone."""
    forms, _ = accept
    if "ISC1" not in forms:
        raise ValueError(f"driver accepts {' '.join(sorted(forms)) or 'no recipe'}, worker emits ISC1")
    sources = {p[0] for p in plan["pointers"]} | {r[1] for r in plan["ranges"] if r[0] == 5}
    for form, what, needs in ACCEPT_FORMS:
        if form not in forms and needs(sources, plan):
            raise ValueError(f"driver lacks {what} ({form})")


def reply(chip, root, ident, digest, mesa=None, accept=None):
    """The AGX1 reply to one kernel request: the ISC1 recipe and the executable image, in a
    form the requesting driver takes where `accept` (dynamic.accepted) names its forms."""
    from hashlib import sha256
    from recipes import blake3
    report = json.loads((root / "report.json").read_text())
    if report["chip"] != chip:
        raise ValueError("chip mismatch")
    row, = [r for r in report["pipelines"] if r["id"] == ident]
    if "error" in row:
        raise ValueError(row["error"])
    stage = row["stages"]["compute"]
    if len(digest) != 32:
        raise ValueError("invalid request digest")
    prefix = root / ident / f"{chip}.compute"
    metadata = [prefix.with_name(f"{prefix.name}.{key}").read_bytes() for key in ("GPU_METADATA", "GPU_LD_MD")]
    arch = prefix.with_name(f"{prefix.name}.GPU_ARCH_LD_MD")
    arch = arch.read_bytes() if arch.exists() else None
    if stage.get("linked_functions"):
        # A kernel with linked functions: batch.py laid it out with the
        # instruction tables (linked()); the reply only checks and packs.
        info = stage.get("functions")
        if not info:
            raise ValueError("kernel with linked functions was not laid out")
        if accept is not None and "CF" not in accept[0]:
            raise ValueError("driver lacks linked functions (CF)")
        if info.get("program_patches") and (accept is None or LINKED_PROGRAM not in accept[0]):
            raise ValueError(f"driver lacks a linked function's address in the constant program ({LINKED_PROGRAM})")
        code = prefix.with_name(prefix.name + ".linked").read_bytes()
        trailer = prefix.with_name(prefix.name + ".isf").read_bytes()
        if sha256(code).hexdigest() != info["body_sha256"] or sha256(trailer).hexdigest() != info["isf_sha256"]:
            raise ValueError("compiled kernel changed")
        if stage.get("intersection"):
            from intersection_air import INSTANCE_BOX_LAUNCH
            plan = inspect(*metadata, stage["linked"], arch=arch, accept=accept, ift=True)
            plan.update(chip=chip, instance_boxes=stage.get("intersection_launch") == INSTANCE_BOX_LAUNCH)
            if accept is not None:
                check_accepted(plan, accept)
            check_literals(plan, accept)
            entry = info["body_entry"]
            blob = encode(chip, plan, code, entry, program_size(code, entry), bytes.fromhex(blake3(code)), trailer,
                          accept=accept)
            return b"AGX1" + digest + pack("<I", len(blob)) + blob + pack("<I", len(code)) + code
        plan = inspect(*metadata, stage["linked"], context=True, arch=arch, accept=accept)
        if accept is not None and "CU" not in accept[0] and uniform_ranges(plan) > LEGACY_RANGES:
            raise ValueError(f"driver lacks more than {LEGACY_RANGES} uniform ranges (CU)")
        check_literals(plan, accept)
        plan["scratch"] += info["stack"]
        # The directory word keeps its source; each table's buffer word
        # becomes that table's index slot (ftab.context).
        context = [tuple(p) for p in info["context"]]
        words = {o: s for s, o, _ in plan["pointers"]}
        index = dict(zip(ftab.TABLE_SLOTS, info["tables"]))
        if len(index) == 1 and info["tables"][0] not in words.values():
            # The compiler can fold every call through the table. Check the
            # original metadata again before assigning its unused index slot.
            if info["patches"] or context != ftab.folded_slots(plan["context"], words):
                raise ValueError("folded context pointers disagree with the kernel")
        elif (not set(c for c in context if c[0] == ftab.DIRECTORY) <= {(s, o, 0) for _, s, o in plan["context"]}
              or any(s != ftab.DIRECTORY and (s not in index or words.get(o) != index[s] or f)
                     for s, o, f in context)):
            raise ValueError("context pointers disagree with the kernel")
        offsets = {o for _, o, _ in context}
        plan["pointers"] = sorted([p for p in plan["pointers"] if p[1] not in offsets] + context,
                                  key=lambda p: p[1])
        # The driver reads each table's address from its buffer's push word.
        known = {b[0] for b in plan["buffers"]}
        plan["buffers"] = sorted(plan["buffers"] + [(t, ACCESS_READ) for t in info["tables"] if t not in known])
        if len(plan["buffers"]) + len(plan["textures"]) + len(plan["samplers"]) + sum(
                r[0] == 5 and r[1] < 31 for r in plan["ranges"]) > MAX_PUSH_WORDS:
            raise ValueError("resource words exceed the push window")
        entry = info["body_entry"]
        blob = encode(chip, plan, code, entry, program_size(code, entry), bytes.fromhex(blake3(code)), trailer)
        return b"AGX1" + digest + pack("<I", len(blob)) + blob + pack("<I", len(code)) + code
    text = prefix.with_name(prefix.name + ".text").read_bytes()
    main = prefix.with_name(prefix.name + ".agx").read_bytes()
    program = prefix.with_name(prefix.name + ".pre").read_bytes()
    if sha256(text).hexdigest() != stage["text_sha256"] or sha256(main).hexdigest() != stage["sha256"]:
        raise ValueError("compiled kernel changed")
    body = None
    if "body_sha256" in stage:
        body = prefix.with_name(prefix.name + ".body").read_bytes()
        if sha256(body).hexdigest() != stage["body_sha256"]:
            raise ValueError("compiled kernel changed")
        contained(chip, program, mesa)
    metadata = [prefix.with_name(f"{prefix.name}.{key}").read_bytes() for key in ("GPU_METADATA", "GPU_LD_MD")]
    plan = inspect(*metadata, stage["linked"], stage.get("calls"), arch=arch, tensors=stage.get("tensors"),
                   accept=accept)
    if accept is not None:
        check_accepted(plan, accept)
    check_literals(plan, accept)
    code, entry, pre_size = image(chip, text, plan, main, program, body)
    if chip in AGX3C and plan.get("rt_m5_query"):
        check_m5_query_trace(code[entry:], mesa)
    if chip in AGX3C and plan.get("rt_m5_instance"):
        check_m5_instance_trace(code[entry:], mesa)
    if chip in RT_GEN1_CHIPS and plan.get("rt_driver_bytes") in (
            RT_PRIMITIVE_BYTES, RT_INSTANCE_BYTES, RT_QUERY_BYTES):
        check_trace(code[entry:], plan["ranges"], mesa, driver_bytes=plan["rt_driver_bytes"])
    blob = encode(chip, plan, code, entry, pre_size, bytes.fromhex(blake3(code)), accept=accept)
    if len(digest) != 32:
        raise ValueError("invalid request digest")
    out = b"AGX1" + digest + pack("<I", len(blob)) + blob + pack("<I", len(code)) + code
    if plan.get("icb_table") is not None:
        # Third part, read only by the runtime: the buffer slot that takes its indirect command buffer table.
        out += pack("<I", 5) + b"ICBT" + bytes([plan["icb_table"]])
    return out
