"""What Apple's sample instructions ask of the descriptors the driver binds (ISR2 SAMPLING).

Apple's smp names its texture and its sampler by immediate position in the
stage's dense tables: bound textures in Metal slot order; bound samplers in
slot order, then the GPU_LD_MD constexpr samplers. Field 76 is the dimension
it reads (0 1D, 1 2D, 3 3D, 4 cube), field 77 the layer operand (0 for no
array), and field 143 a depth comparison (sample_compare, gather_compare).

A Metal sampler state does not say whether a function compares with it, and
Borealis' Vulkan sampler compares only where it was created to. A 1D texture
is stored as row 0 of a 2D image, so the driver's view says 2D. The record
tells the driver which descriptors to set up as Apple's code reads them.
"""
from struct import pack

from extract import isa_of
from relocate import instructions, isa

SMP = "smp"
DIMENSION, LAYER, COMPARE = 76, 77, 143
TEXTURE_KIND, SAMPLER_KIND = 103, 132
IMMEDIATE = 1
# The immediate operand sits at the kind's offset from these bases.
TEXTURE_VALUE, SAMPLER_VALUE = 94 + IMMEDIATE, 123 + IMMEDIATE
ONE_D = 0


def masks(chip, code, textures, samplers, constants, mesa):
    """(compare, one_d, one_d_array): the dense sampler positions a comparison
    reads, and the dense texture positions read as 1D and as 1D arrays."""
    decoder, walker = isa(mesa, isa_of(chip))
    nt, ns = textures.bit_count(), samplers.bit_count() + constants
    compare = one_d = one_d_array = other = 0
    for pc, _, name, _, f in instructions(code, decoder, walker, (SMP,)):
        if f[COMPARE]:
            if f[SAMPLER_KIND] != IMMEDIATE:
                raise ValueError(f"indirect comparison sampler at {pc:#x}")
            if f[SAMPLER_VALUE] >= ns:
                raise ValueError(f"comparison sampler {f[SAMPLER_VALUE]} is not bound at {pc:#x}")
            compare |= 1 << f[SAMPLER_VALUE]
        if f[TEXTURE_KIND] != IMMEDIATE:
            if f[DIMENSION] == ONE_D:
                raise ValueError(f"indirect 1D texture at {pc:#x}")
            continue
        if f[TEXTURE_VALUE] >= nt:
            raise ValueError(f"texture {f[TEXTURE_VALUE]} is not bound at {pc:#x}")
        bit = 1 << f[TEXTURE_VALUE]
        if f[DIMENSION] != ONE_D:
            other |= bit
        elif f[LAYER]:
            one_d_array |= bit
        else:
            one_d |= bit
    if one_d & one_d_array or (one_d | one_d_array) & other:
        raise ValueError("a texture read with two dimensions")
    return compare, one_d, one_d_array


def record(stages, wide=False):
    """ISR2 SAMPLING: per stage, vertex then fragment, u16 compare, u16 one_d
    and u16 one_d_array. None when every mask is 0: the recipe keeps its form.
    A stage's dense tables hold 32 textures and 32 samplers (ISIM_STAGE_*), so
    a mask past bit 15 takes the u32 form (24 bytes) for a driver that accepts
    SW (``wide``); RealityKit's PBR fragment reads 1D textures 15-19."""
    stages = list(stages)
    stages += [(0, 0, 0)] * (2 - len(stages))
    if len(stages) != 2 or any(len(s) != 3 or any(not 0 <= m < 1 << 32 for m in s) for s in stages):
        raise ValueError("invalid sampling masks")
    if not any(any(s) for s in stages):
        return None
    if all(m < 1 << 16 for s in stages for m in s):
        return b"".join(pack("<3H", *s) for s in stages)
    if not wide:
        raise ValueError("driver accepts no sampling masks past bit 15 (SW)")
    return b"".join(pack("<3I", *s) for s in stages)
