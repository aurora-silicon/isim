"""Fragment texture writes (ISR2 record IMAGES).

A fragment that writes a texture (Metal access::write or access::read_write,
with or without raster_order_group) gets a writable pointer at Apple's slot 50,
the dense image table: one PBE descriptor per texture position. Its positions
are those of the texture table at slot 49: every texture the stage reads or
writes (GPU_LD_MD texture read and write masks together), in Metal slot order.
Apple's imgwci names the table by its uniform half (f79) and the texture by
immediate position (f91, f99 = 1); a GPR index is f92 with f99 = 2, a uniform
index f93 with f99 = 3. f72 is the texture type (1 for 2D and 1D, which is row
0 of a 2D image), f73 marks a layered write (agx3_tex_core.c).

The driver fills a written position with the PBE of the texture's storage
descriptor and every other position with a null PBE, so the worker imports only
the writes it can name: immediate positions of written textures through the
table, of a 2D (or 1D) texture without a layer. Every other form refuses by
name. Texture atomics are not of this form: Apple's fragment then takes heap
mode (image heap slot 48), which the worker refuses as a writable pointer.
"""
from relocate import instructions, isa

IMAGE_SLOT = 50
IMGWCI = "imgwci"
# imgwci fields (agx3_tex_core.c).
TYPE, LAYER, TABLE, KIND = 72, 73, 79, 99
IMMEDIATE, REGISTER, UNIFORM = 1, 2, 3
INDEX = 90 + IMMEDIATE
TYPE_2D = 1
TYPES = {3: "3D", 4: "cube"}
# Other image instructions: an imageblock write to a texture, and the layer
# staging of an array write.
OTHER = ("imgwblk", "pack_imgwir")


def positions(textures, writes):
    """The dense positions of the written textures among the stage's textures."""
    return {(textures & ((1 << s) - 1)).bit_count() for s in range(32) if writes >> s & 1}


def check(ops, table, textures, writes):
    """Refuse, by name, an image write the driver's table does not serve.
    ``ops`` are (pc, name, fields) of the stage's code, ``table`` the uniform
    half of the slot 50 pointer, ``textures`` and ``writes`` the stage's
    texture and written-texture masks (Metal slots)."""
    if not writes or writes & ~textures:
        raise ValueError("fragment texture writes outside the stage's textures")
    allowed = positions(textures, writes)
    seen = set()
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
        if f[TYPE] != TYPE_2D:
            raise ValueError(f"unsupported fragment {TYPES.get(f[TYPE], f'type {f[TYPE]}')} texture write at {pc:#x}")
        if f[LAYER]:
            raise ValueError(f"unsupported fragment array texture write at {pc:#x}")
        if f[INDEX] not in allowed:
            raise ValueError(f"fragment image write to texture position {f[INDEX]}, "
                             f"which the stage does not write, at {pc:#x}")
        seen.add(f[INDEX])
    if allowed - seen:
        raise ValueError("fragment texture written without an image write (position "
                         + ", ".join(map(str, sorted(allowed - seen))) + ")")


def scan(chip, code, table, textures, writes, mesa):
    """check() over Apple's code, decoded with Borealis' tables."""
    if mesa is None:
        raise ValueError("fragment texture writes require the live compiler")
    decoder, buckets = isa(mesa, "agx3c" if chip == "g17s" else "agx3b")
    check(((pc, name, f) for pc, _, name, _, f in instructions(code, decoder, buckets)), table, textures, writes)
