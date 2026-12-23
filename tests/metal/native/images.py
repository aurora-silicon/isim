"""Fragment texture writes (ISR2 record IMAGES).

A fragment that writes a texture (Metal access::write or access::read_write,
with or without raster_order_group) gets a writable pointer at Apple's slot 50,
the dense image table: one PBE descriptor per texture position. Its positions
are those of the texture table at slot 49: every texture the stage reads or
writes (GPU_LD_MD texture read and write masks together), in Metal slot order.
Apple's imgwci names the table by its uniform half (f79) and the texture by
immediate position (f91, f99 = 1); a GPR index is f92 with f99 = 2, a uniform
index f93 with f99 = 3. f72 is the texture type (1 for 2D and 1D, which is row
0 of a 2D image, 3 for 3D, 4 for a cube), f73 says that the write has a layer:
1 names a constant or a uniform one, 2 one that pack_imgwir put in the staging
registers beside the coordinates (agx3_tex_core.c). A level is an operand of
its own.

The driver fills a written position with the PBE of the texture's storage
descriptor and every other position with a null PBE. The PBE depends on the
texture's type, which the write names, and has every level and layer. So the
worker imports immediate positions of written textures through the table, and
tells the driver which are not 2D. Every other form refuses by name. So does a
write that names a cube or cube array: on an M3 Pro none of its texels arrived,
without an error (suite cases image_writes_cube and image_writes_cube_array).
The cause is not known yet. Texture atomics are not of this form: Apple's
fragment then takes heap mode (image heap slot 48), which the worker refuses as
a writable pointer.
"""
from collections import namedtuple

from extract import isa_of
from relocate import instructions, isa

IMAGE_SLOT = 50
IMGWCI = "imgwci"
# imgwci fields (agx3_tex_core.c).
TYPE, LAYER, TABLE, KIND = 72, 73, 79, 99
IMMEDIATE, REGISTER, UNIFORM = 1, 2, 3
INDEX = 90 + IMMEDIATE
# Types and whether they are written with a layer: as an array, a cube (none: check() refuses it), a 3D texture (Types).
TYPE_2D, TYPE_3D, TYPE_CUBE = 1, 3, 4
KINDS = {(TYPE_2D, False): (0, 0, 0), (TYPE_2D, True): (1, 0, 0), (TYPE_3D, False): (0, 0, 1)}
# An imageblock write to a texture.
OTHER = ("imgwblk",)

# The written textures (Metal slots) that are written as an array, as a cube (both: a cube array) and as a 3D texture.
Types = namedtuple("Types", "layered cube volume")


def positions(textures, writes):
    """The dense positions of the written textures among the stage's textures."""
    return {(textures & ((1 << s) - 1)).bit_count() for s in range(32) if writes >> s & 1}


def check(ops, table, textures, writes):
    """The Types of the written textures. Refuses, by name, an image write the
    driver's table does not serve. ``ops`` are (pc, name, fields) of the
    stage's code, ``table`` the uniform half of the slot 50 pointer,
    ``textures`` and ``writes`` the stage's texture and written-texture masks
    (Metal slots)."""
    if not writes or writes & ~textures:
        raise ValueError("fragment texture writes outside the stage's textures")
    allowed = positions(textures, writes)
    slots = [s for s in range(32) if textures >> s & 1]
    seen = {}
    for pc, name, f in ops:
        if name in OTHER:
            raise ValueError(f"unsupported fragment image instruction {name} at {pc:#x}")
        if name != IMGWCI:
            continue
        if f[TABLE] != table:
            raise ValueError(f"fragment image write through u{f[TABLE]}, not the image table u{table}, at {pc:#x}")
        if f[KIND] != IMMEDIATE:
            kind = {REGISTER: "register", UNIFORM: "uniform"}.get(f[KIND], f"kind {f[KIND]}")
            raise ValueError(f"unsupported fragment texture write with a {kind} index at {pc:#x}")
        if f[TYPE] == TYPE_CUBE:
            raise ValueError(f"unsupported fragment cube texture write at {pc:#x}: its texels do not arrive")
        kind = KINDS.get((f[TYPE], f[LAYER] > 0)) if f[LAYER] < 3 else None
        if kind is None:
            raise ValueError(f"unsupported fragment texture write of type {f[TYPE]} with layer field {f[LAYER]} at {pc:#x}")
        if f[INDEX] not in allowed:
            raise ValueError(f"fragment image write to texture position {f[INDEX]}, "
                             f"which the stage does not write, at {pc:#x}")
        if seen.setdefault(f[INDEX], kind) != kind:
            raise ValueError(f"fragment texture (position {f[INDEX]}) written as two types, at {pc:#x}")
    if allowed - set(seen):
        raise ValueError("fragment texture written without an image write (position "
                         + ", ".join(map(str, sorted(allowed - set(seen)))) + ")")
    return Types(*(sum(1 << slots[at] for at, kind in seen.items() if kind[i]) for i in range(3)))


def scan(chip, code, table, textures, writes, mesa):
    """check() over Apple's code, decoded with Borealis' tables."""
    if mesa is None:
        raise ValueError("fragment texture writes require the live compiler")
    decoder, buckets = isa(mesa, isa_of(chip))
    return check(((pc, name, f) for pc, _, name, _, f in instructions(code, decoder, buckets)), table, textures, writes)
