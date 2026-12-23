"""Vertex descriptor imports: ISR2 record VERTEX (owner f, see ISR2.md).

Apple's compiler builds the whole stage_in fetch into the vertex function.
Strides, attribute offsets and formats are immediates, PerInstance step rates
are literal reciprocals, base instance comes from the draw-parameter range
(binding 45), and Constant-step attributes become promoted uniform ranges of
their buffer. So the driver only supplies buffer addresses, exactly as for any
other buffer binding.

A layout of MTLBufferLayoutStrideDynamic fetches at the stride its buffer was
bound with (setVertexBuffer:offset:attributeStride:atIndex:). Apple's program
multiplies the element index by a driver constant word: ConstantType 131
(AttributeStride, bindings.ATTRIBUTE_STRIDE), its value the layout's buffer
index, a 64-bit word of which the program reads the low 32 bits (measured with
applegpu-nt 27.3 on g15s, g16g, g17p and g17s alike: `imadd vid * u`, the same
constant compute stage_in reads). The worker turns it into load binding
LOAD_ATTRIBUTE_STRIDE (249, recipes.py): the driver fills each word with the
Vulkan binding stride the runtime binds for that dense buffer (dynamic state
VERTEX_INPUT_BINDING_STRIDE), and a driver that does not accept form VA is
refused by name (dynamic.check_attribute_strides). A post-tessellation vertex
function reads its PerPatch and PerPatchControlPoint layouts of dynamic stride
the same way. The AttributeStride words follow the PatchID word, and record
TESS carries PATCH_BIND_STRIDE plus the elements per patch for each such layout
(accept form TA, patch_layouts).

Apple's fetch is unchecked. The driver bounds it the way it bounded the one
captured layout before: it clamps the vertex ID right after the shader reads
it, against the number of elements every bound PerVertex buffer that the
shader fetches from holds. That count is a driver-filled uniform, load
binding ISIM_LOAD_VERTEX_COUNT (248), appended after Apple's uniforms.

Record VERTEX, little-endian:
    u8  version (1)
    u16 guard   byte offset from the main entry just past the 32-bit vertex
                ID read, or past the padding of its wait (arrival), where the
                driver inserts the bound; 0 = no bound
    u8  reg     destination register half of that read
    u8  slot    its scoreboard slot
    u16 clamp   uniform half of the element count (the load-248 range)
    u8  count   PerVertex layouts the shader fetches from, then per layout
                u8 dense buffer binding, u32 stride in bytes, or BIND_STRIDE
                for a layout of dynamic stride: the stride the draw binds
                (accept form VA)
"""
from struct import pack, unpack_from

from dynamic import LOAD_VERTEX_COUNT
from extract import isa_of
from relocate import BRANCHES, INDIRECT, isa, instructions

VERSION = 1
VERTEX_ID = 51  # special register: 32-bit vertex index, base vertex included
STEPS = ("Constant", "PerVertex", "PerInstance", "PerPatch", "PerPatchControlPoint")
# MTLBufferLayoutStrideDynamic (NSUIntegerMax), and as the wire's u32 carries it
DYNAMIC = ((1 << 64) - 1, 0xFFFFFFFF)
# Record VERTEX's stride of a dynamic-stride layout: the element count divides by
# the stride bound at the draw (ISIM_VERTEX_BIND_STRIDE in hk_isim.h).
BIND_STRIDE = 0xFFFFFFFF
# Record TESS's bytes per patch of a dynamic-stride layout (accept form TA): this
# base plus the elements per patch (1 for PerPatch, the control point count for
# PerPatchControlPoint), which the driver multiplies by the stride bound at the
# draw (ISIM_TESS_BIND_STRIDE in hk_isim.h). No static layout reaches it.
PATCH_BIND_STRIDE = 0xFFFFFF00


# The NOP fields that wait for scoreboard slots 1 to 8, and the empty NOPs Apple's compiler puts after such a NOP.
NOP_WAITS, PADDING = slice(2, 10), 3
# Instructions that read no register.
READS_NOTHING = frozenset({"nop", "ldimm", "rld", "clr"})


def spares(name, fields, register):
    """Whether one of READS_NOTHING surely leaves the 32-bit register alone that starts at half REGISTER.

    Field 9 is the kind of its destination: 2 a register, whose half and width are fields 2 and 10, and 5 an
    output of the stage, which has a number of its own (field 5).
    """
    kind, half, width, count = fields[9], fields[2], fields[10], 0 if name == "rld" else fields[12]
    return name == "nop" or kind == 5 or (kind == 2 and width in (1, 2) and not count
                                          and (half + width <= register or register + 2 <= half))


def arrival(ops, read):
    """The offset past the padding that follows the wait for the result of ops[read], or None without one.

    For g15g Apple's compiler puts the wait into a NOP and three empty ones
    after it, and only then the use. An instruction we add keeps that distance
    too. The other targets have no such group.
    None too when an instruction before the padding could read a register or
    write the one of the result: the bound must come before the first use of
    the vertex ID, and must find it there.
    """
    register, slot = ops[read][4][2], ops[read][4][12]
    for at in range(read + 1, len(ops) - PADDING):
        if ops[at][2] not in READS_NOTHING or not spares(ops[at][2], ops[at][4], register):
            return None
        if ops[at][2] == "nop" and ops[at][4][NOP_WAITS][slot - 1]:
            pad = ops[at + 1:at + 1 + PADDING]
            if any(name != "nop" or any(fields[NOP_WAITS]) for _, _, name, _, fields in pad):
                return None
            return pad[-1][0] + pad[-1][3]
    return None


def guard_site(chip, image, entry, mesa):
    """(offset of the vertex ID bound relative to entry, register half, slot), or None.

    The bound goes in as one instruction after the only 32-bit vertex ID read
    of the body: right after it, or where the ID has arrived in a body that
    pads its waits. No PC-relative transfer may cross that point, so every
    branch keeps its offset. A body with no vertex ID read needs no bound.
    """
    decoder, buckets = isa(mesa, isa_of(chip))
    body = image[entry:]
    reads, transfers = [], []
    ops = list(instructions(body, decoder, buckets))
    for index, (pc, form, name, size, fields) in enumerate(ops):
        if name in INDIRECT:
            raise ValueError("indirect call in a vertex fetch shader")
        if name in BRANCHES:
            if size != 10 or fields[11]:
                raise ValueError("unexpected branch mode in a vertex fetch shader")
            transfers.append((pc, pc + (fields[0] ^ (1 << 47)) - (1 << 47)))
        elif name == "rld" and fields[21] == VERTEX_ID:
            if fields[10] != 2 or fields[2] & 1 or not 1 <= fields[12] <= 8:
                raise ValueError("unexpected vertex ID read")
            reads.append((pc + size, fields[2], fields[12], index))
    if not reads:
        return None
    if len(reads) != 1:
        raise ValueError("vertex ID read more than once")
    after, register, slot, index = reads[0]
    for at in (arrival(ops, index), after):
        if at is not None and not any((pc < at) != (target < at) for pc, target in transfers):
            return at, register, slot
    raise ValueError("branch across the vertex ID bound")


def layouts(pipeline, slots, pointers):
    """(dense binding, stride) of each PerVertex layout the vertex stage fetches from.

    ``slots`` lists the stage's Metal buffer slots by dense binding and
    ``pointers`` the Metal slots in its pointer table. A layout whose buffer
    is not addressed through the table is not fetched with the vertex ID. A
    layout of dynamic stride (DYNAMIC) has BIND_STRIDE: the driver bounds its
    elements with the stride the draw binds.
    """
    vd = pipeline["vertex_descriptor"]
    out = []
    for index, layout in enumerate(vd["layouts"]):
        step = layout["step_function"]
        if step not in STEPS[:3]:
            raise ValueError(f"unsupported vertex step function {step}")
        dynamic = layout["stride"] in DYNAMIC
        if (layout["step_rate"] < 0 or layout["stride"] < 0
                or (layout["stride"] % 4 and step != "Constant" and not dynamic)):
            raise ValueError("invalid vertex buffer layout")
        if step != "PerVertex" or index not in pointers:
            continue
        if index not in slots:
            raise ValueError("vertex layout buffer has no binding")
        out.append((slots.index(index), BIND_STRIDE if dynamic else layout["stride"]))
    return out


def patch_tag(library, function):
    """(quads, control points or None) from the metallib function list's TESS tag of `function`: bits 0-1
    the patch type (1 triangle, 2 quad), bits 2-7 the control point count (63: none declared). None for a
    function without the tag."""
    if library[:4] != b"MTLB":
        raise ValueError("not a metallib")
    flist = unpack_from("<Q", library, 0x18)[0]
    (count,) = unpack_from("<I", library, flist)
    at = flist + 4
    for _ in range(count):
        (size,) = unpack_from("<I", library, at)
        end, t, tags = at + size, at + 4, {}
        while t < end and library[t:t + 4] != b"ENDT":
            (n,) = unpack_from("<H", library, t + 4)
            tags.setdefault(library[t:t + 4], library[t + 6:t + 6 + n])
            t += 6 + n
        at = end
        if tags.get(b"NAME", b"").rstrip(b"\0") != function.encode():
            continue
        tess = tags.get(b"TESS")
        if tess is None:
            return None
        if len(tess) != 1 or tess[0] & 3 not in (1, 2) or not (tess[0] >> 2 == 63 or 1 <= tess[0] >> 2 <= 32):
            raise ValueError("unknown metallib TESS tag")
        return tess[0] & 3 == 2, None if tess[0] >> 2 == 63 else tess[0] >> 2
    raise ValueError(f"function {function} not in its library")


def patch_layouts(pipeline, slots, pointers, control_points):
    """(dense binding, bytes per patch) of each PerPatch and PerPatchControlPoint layout a
    post-tessellation vertex stage fetches from.

    Apple's fetch indexes them with the patch ID (SR 47): a PerPatchControlPoint element is
    patch * control points + i, a PerPatch one the patch. Unchecked like the vertex fetch, so the
    driver checks the bound buffers against the drawn patches (record TESS, isim_cmd_draw_patches).
    The stage has no vertex ID, so a PerVertex layout it fetches from is refused.

    A layout of MTLBufferLayoutStrideDynamic fetches at its bind stride, which Apple's program reads
    from an AttributeStride constant beside PatchID (bindings.PATCH_ID): its bytes per patch are
    PATCH_BIND_STRIDE plus the elements per patch, which the driver multiplies by the stride bound
    at the draw (accept form TA).
    """
    out = []
    for index, layout in enumerate(pipeline["vertex_descriptor"]["layouts"]):
        step = layout["step_function"]
        if step not in STEPS:
            raise ValueError(f"unsupported vertex step function {step}")
        dynamic = layout["stride"] in DYNAMIC
        if (layout["step_rate"] < 0 or layout["stride"] < 0
                or (layout["stride"] % 4 and step != "Constant" and not dynamic)):
            raise ValueError("invalid vertex buffer layout")
        if index not in pointers:
            continue
        if step == "PerVertex" and layout["stride"]:
            raise ValueError("a post-tessellation vertex function has no vertex ID for a PerVertex layout")
        if step not in ("PerPatch", "PerPatchControlPoint"):
            continue
        if index not in slots:
            raise ValueError("vertex layout buffer has no binding")
        elements = 1
        if step == "PerPatchControlPoint":
            if not control_points:
                raise ValueError("control-point fetch without a declared control point count")
            elements = control_points
        if dynamic:
            out.append((slots.index(index), PATCH_BIND_STRIDE + elements))
            continue
        per = layout["stride"] * elements
        if not 0 < per < PATCH_BIND_STRIDE:
            raise ValueError("invalid per-patch layout")
        out.append((slots.index(index), per))
    return out


def record(guard, clamp, per_vertex):
    """Encode the VERTEX payload."""
    offset, reg, slot = guard or (0, 0, 0)
    if (not 0 <= offset < 1 << 16 or not 0 <= reg < 256 or not 0 <= slot <= 8
            or (guard and (not offset or reg & 1 or not slot))
            or clamp & 1 or not 0 <= clamp <= 508 or len(per_vertex) > 31
            or any(not 0 <= b < 32 or not 0 <= s < 1 << 32 for b, s in per_vertex)):
        raise ValueError("invalid vertex record")
    payload = pack("<BHBBHB", VERSION, offset, reg, slot, clamp, len(per_vertex))
    payload += b"".join(pack("<BI", b, s) for b, s in per_vertex)
    if len(payload) > 255:
        raise ValueError("vertex record too large")
    return payload


def bound(chip, pipeline, spec, image, slots, pointers, mesa):
    """Add the element-count load to ``spec`` and return the VERTEX payload.

    The count lives just past Apple's uniforms, so it never overlaps a range
    the compiler assigned. Without a vertex ID read or a PerVertex layout the
    record still says so, and no load is added.
    """
    from recipes import initializer

    per_vertex = layouts(pipeline, slots, pointers)
    guard = guard_site(chip, image, spec["entry"], mesa) if per_vertex else None
    if not guard:
        return record(None, 0, per_vertex)
    clamp = spec["uniforms"]
    if clamp + 2 > 510:
        raise ValueError("no uniform left for the vertex bound")
    op = initializer(dict(start=clamp, count=2, binding=LOAD_VERTEX_COUNT))
    spec["loads"] = "{" + op + "}" if not spec["load_count"] else spec["loads"][:-1] + ", " + op + "}"
    spec["load_count"] += 1
    spec["uniforms"] = clamp + 2
    return record(guard, clamp, per_vertex)
