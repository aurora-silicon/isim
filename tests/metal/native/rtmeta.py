#!/usr/bin/env python3
"""Strict decoder of the ray-tracing parts of applegpu-nt stage metadata.

Apple's compiled Metal ray-tracing code (intersector<>, intersection_query<>,
intersection function tables) runs on the hardware intersector through the
AGX3 intersect_ray / continue_ray instructions and the ray-query runtime the
Metal driver installs. The compiled stage asks the driver for that runtime
through extra pointer-table entries (buffer_bindings,
GPU_METADATA field 4, source type user buffer with an index past the 31 Metal
buffer slots) and four relocated words whose source index has bit 31 set.

The fields of GPU_METADATA that matter here: 2 the DMA list, 3 the size of
the buffer bindings,
4 buffer_bindings, 14 spill_buffer_bytes, 31 thread_invariant_spill_buffer_bytes,
38 largest_ipr_bytes, 40 has_intersect_ray, 41 entry_spill_buffer_bytes,
42 entry_ipr_bytes. GPU_LD_MD's RT-only fields
(27, 29, 35) are reported by number with what tests/metal/native/rt_layout.md
established about them.

ROLES maps each driver entry to its position in the GEN1 (G15S, G16G, G17P)
ray-query uniform image. Borealis' generated runtime carries a captured Apple
image of exactly this pointer-table layout (compiler/agx3_rt_gen1_runtime_tables.c
uniform_table, rebased by vulkan/hk_gen1_query_state.c), so a role says
which Borealis value fills the entry. The decoder refuses any layout that is
not that one: a different slot, position or DMA source ends the import.
G17S (AGX3C, RIA3) kernels request the same entries at the same positions
except slot 66 (OPTIONAL); what the M5 driver puts in each is in
rt_layout.md, section g17s. This module reads metadata only. It never
authorizes execution by itself.
"""
import sys
from pathlib import Path

from bindings import Table

USER_SLOTS = 31
RELOCATION = 0x80000000
# Stage-specific relocation prefixes of the four runtime words (R0..R3).
RELOCATION_BASE = {"compute": 0x83D00000, "fragment": 0x84000000}

# ShaderInfo fields a ray-tracing stage adds to an ordinary compute kernel.
HAS_INTERSECT_RAY = 40
SHADER_INFO = {14: "spill_buffer_bytes", 31: "thread_invariant_spill_buffer_bytes",
               38: "largest_ipr_bytes", 40: "has_intersect_ray",
               41: "entry_spill_buffer_bytes", 42: "entry_ipr_bytes"}
# GPU_LD_MD fields seen only on ray-tracing stages (no schema; see rt_layout.md).
LINKER_RT = {27: "ld27_rt_bytes", 29: "ld29_rt", 35: "ld35_instancing"}

# Roles, by byte offset in the pointer table. Values in brackets are the words
# the captured GEN1 image holds there (uniform_table); STATE is the per-kick
# ray-query state image (hk_gen1_query_state()).
ROLES = {
    0: "zero",            # [0]
    8: "zero",            # [0]
    16: "zero",           # [0]
    24: "const",          # [0x0000004000000000]
    32: "const",          # [0x0000000100000001]
    40: "const",          # [0x7fff000500400040]
    48: "request",        # STATE + 0x40000: first 8 bytes DMA'd to the intersect_ray request operand
    56: "const",          # [0x0000000100000001]
    64: "as_table",       # STATE + 0x50000, or hk_gen1_upload_as_table() with instances
    72: "zero",           # [0]
    80: "zero",           # [0]
    88: "r0",             # [0x0000006f00000000]
    96: "scs_ends",       # {end[6], end[11]} of the kick's SCS layout
    104: "scs_packed",    # packed ScsLayoutGen1 of the kick
    112: "r3",            # [0x00000000002f8000]
    120: "zero",          # [0]
    128: "zero",          # [0]
    136: "zero",          # [0]
    144: "scs_parameters",  # STATE + 0x4000: agx_scs_layout_gen1_parameters()
    160: "zero",          # [0]
}
# Driver slot (UserBuffer index) at each role offset, per stage, as Apple's
# compiler assigns them. Relocated words are named "R0".."R3".
SLOTS = {
    "compute": {0: 56, 8: 42, 16: 43, 24: 46, 32: 47, 40: 49, 48: 50, 56: 51, 64: 59, 72: 63,
                80: 64, 88: "R0", 96: "R1", 104: "R2", 112: "R3", 120: 66, 128: 65, 136: 67,
                144: 61, 160: 67},
    "fragment": {0: 59, 8: 47, 16: 48, 24: 51, 32: 52, 40: 56, 48: 55, 56: 57, 64: 54, 72: 61,
                 80: 66, 88: "R0", 96: "R1", 104: "R2", 112: "R3", 120: 69, 128: 68, 136: 62,
                 144: 63, 152: 62, 160: 64, 168: 65},
}
# The fragment entries at 152 and 168 have no compute counterpart, so the
# captured compute image says nothing about them.
FRAGMENT_ONLY = {152: "fragment_152", 168: "fragment_168"}
# Only the compute layout is backed by Borealis' captured image.
ADMITTED = {"compute"}
# Slots that may be missing: G17S (AGX3C) does not request slot 66 / 69.
OPTIONAL = {"compute": {120}, "fragment": {120}}
# DMA loads of driver buffers: (slot, bytes) per stage. The request slot's
# first 8 bytes feed the intersect_ray request operand when the request is a
# uniform (intersector<> with a uniform ray flags word); intersection queries
# and function-table kernels build it in registers and omit the load. The
# second load, always present, reads 4 bytes of a slot that has no
# pointer-table entry.
DRIVER_LOADS = {"compute": {50: 8, 62: 4}, "fragment": {55: 8, 65: 4}}
FIRST_USER = {"compute": 168, "fragment": 176}


def _value(table, index, limit=4):
    pos = table.field(index, 1)
    if pos is None:
        return 0
    rel = pos - table.pos
    width = min(min([x for x in table.fields if x > rel] + [table.length]) - rel, limit)
    return int.from_bytes(table.data[pos:pos + width], "little")


def _present(table):
    return {i for i, offset in enumerate(table.fields) if offset}


def has_intersect_ray(metadata):
    """ShaderInfo has_intersect_ray of one compiled stage."""
    return bool(_value(Table(metadata).table(0), HAS_INTERSECT_RAY, 1))


def decode(metadata, linker, stage):
    """The RT contract of one compiled stage, or None for a stage without RT.

    Raises ValueError for an RT stage whose driver interface is not the one
    ROLES describes."""
    if stage not in SLOTS:
        raise ValueError(f"unsupported stage {stage}")
    m = Table(metadata).table(0)
    ld = Table(linker).table(0)
    relocs = [e for e in m.tables(4) if _value(e, 1) & RELOCATION]
    rt = bool(_value(m, HAS_INTERSECT_RAY, 1))
    if not rt:
        if relocs:
            raise ValueError("ray-tracing runtime words without has_intersect_ray")
        return None

    info = {name: _value(m, i) for i, name in SHADER_INFO.items()}
    info.update({name: _value(ld, i) for i, name in LINKER_RT.items()})

    table_start = table_bytes = None
    loads = {}
    for e in m.tables(2):
        kind, slot = _value(e, 0), _value(e, 1)
        count, start, offset = 4 * _value(e, 2), 2 * _value(e, 3), 4 * _value(e, 4)
        if kind == 3:
            if table_start is not None or slot or offset:
                raise ValueError("invalid pointer table range")
            table_start, table_bytes = start, count
        elif kind == 5 and slot >= USER_SLOTS:
            if slot in loads or offset or DRIVER_LOADS[stage].get(slot) != count:
                raise ValueError(f"unexpected driver buffer load from slot {slot}")
            loads[slot] = start
    if table_start is None or table_bytes != _value(m, 3):
        raise ValueError("ray-tracing stage without a pointer table")
    scalar_slot = max(DRIVER_LOADS[stage])
    if scalar_slot not in loads:
        raise ValueError("missing driver buffer load")

    want = SLOTS[stage]
    roles, users = {}, {}
    base = RELOCATION_BASE[stage]
    for e in m.tables(4):
        kind, slot, offset, flags = _value(e, 0, 1), _value(e, 1), 4 * _value(e, 2), _value(e, 3, 1)
        # Metal and driver buffers are UserBuffer (5); the relocated words are Driver (0).
        if kind != (0 if slot & RELOCATION else 5):
            raise ValueError("unexpected pointer entry source type")
        if offset % 8 or offset + 8 > table_bytes:
            raise ValueError("invalid pointer table entry")
        if slot & RELOCATION:
            if slot & ~3 != base:
                raise ValueError(f"unknown relocation {slot:#x}")
            slot = f"R{slot & 3}"
        elif slot < USER_SLOTS:
            if offset < FIRST_USER[stage] or offset in users.values():
                raise ValueError(f"user buffer {slot} inside the runtime words")
            users[slot] = offset
            continue
        if want.get(offset) != slot or flags or offset in roles:
            raise ValueError(f"driver entry {slot} at table byte {offset} is not the GEN1 layout")
        roles[offset] = FRAGMENT_ONLY[offset] if stage == "fragment" and offset in FRAGMENT_ONLY \
            else ROLES[offset]
    missing = set(want) - set(roles) - OPTIONAL[stage]
    if missing:
        raise ValueError(f"missing runtime entries at table bytes {sorted(missing)}")
    info.update(stage=stage, admitted=stage in ADMITTED, table_start=table_start, table_bytes=table_bytes,
                roles=dict(sorted(roles.items())), users=dict(sorted(users.items())),
                request_load=loads.get(min(DRIVER_LOADS[stage])),
                scalar_load=loads[scalar_slot])
    return info


def main(argv):
    import extract
    if len(argv) != 4:
        print("usage: rtmeta.py <chip> <gpubin> <compute|fragment>", file=sys.stderr)
        return 2
    chip, path, stage = argv[1], Path(argv[2]), argv[3]
    data = path.read_bytes()
    md = extract.extract(data, chip, stage, "GPU_METADATA")
    ld = extract.extract(data, chip, stage, "GPU_LD_MD")
    print(decode(md, ld, stage))
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))
