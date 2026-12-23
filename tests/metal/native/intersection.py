"""Import the separate traversal programs of a linked Metal intersector.

A user intersection function has a family of complete leaf programs. They
must keep their own uniforms and entry points. The launch convention, its
evidence and what stays refused are in rt_layout.md ("Native wire and launch").
"""
from collections import Counter, namedtuple
from pathlib import Path
from struct import pack, unpack_from

import ftab
from bindings import Table
from extract import AGX3C, CHIPS, check_preamble, checked
from relocate import instructions, isa
from rtmeta import _value as value

LEAF_ENTRY = 64  # a leaf's main program, after its empty constant program
# What a driver's launch program gives a leaf (Mesa hk_isim_compute_abi.h ISIM_CS_MAX_LEAF_*): half
# registers, buffer addresses and literal bytes.
MAX_LEAF_GPRS, MAX_LEAF_BUFFERS, MAX_LEAF_LITERALS = 112, 4, 96
# The launch flags of agx.intersect.ray (runtime IR): bits 0-1 force opacity,
# bit 4 culls boxes. Apple's intersection_query ORs 33 into every launch and is
# the only launch without a table that sees boxes. An intersector without a
# table launches with 17, and every triangle runs the default leaf.
QUERY_FLAGS, TRIANGLE_FLAGS = 33, 17

# One chip's code for a halfword select of two immediates on "the table is null": its
# forms and name, the fields of the tested register, of the "null" and the other immediate and of
# the second form's marker, and every other field but the destination. Then all SCS stores
# (selector, displacement) of the runtime's leaf for a box and for a static pair in an instance. A
# box behind an instance stores what the pair does. The targets of an encoding share a row: Apple's
# compiler gives them the same leaves (rt_layout.md, "Linked intersection functions").
Target = namedtuple("Target", "arch forms name test null other marker fields boxes triangles")
TARGETS = {
    "g15s": Target(
        "agx3b", (188, 189), "isel", 35, 64, 81, 100,
        {12: 1, 42: 2, 43: 2, 44: 1, 57: 1, 58: 1, 72: 1, 73: 1, 89: 1, 90: 1, 106: 4},
        {(0, 24), (2, 0), (2, 896), (2, 1792), (3, 256), (3, 260), (3, 512), (3, 1024), (3, 1028)},
        {(1, 2560), (1, 2564), (2, 0), (2, 896), (2, 1792), (3, 0), (3, 256), (3, 260), (3, 512),
         (3, 1024), (3, 1028)}),
    "g17s": Target(
        "agx3c", (214, 215), "iseli16", 16, 45, 59, None,
        {23: 2, 24: 2, 25: 1, 38: 1, 39: 1, 53: 1, 54: 1, 67: 1, 68: 1, 72: 3, 73: 96, 82: 4},
        {(0, 24), (0, 44), (0, 48), (0, 52), (2, 0), (2, 704), (3, 128), (3, 132)},
        {(0, 24), (0, 2112), (0, 2116), (2, 0), (2, 896), (2, 1600), (3, 0), (3, 256), (3, 260), (3, 512),
         (3, 1024), (3, 1028)}),
}
TARGETS = {chip: TARGETS["g17s" if chip in AGX3C else "g15s"] for chip in CHIPS}

# A G17S box behind an instance writes the instance pointer through selector 1 or 0, whichever the compiler
# picks, as kernels read it through either. M5 has run such boxes with 1, and the triangle filter with 0.
INSTANCE_POINTER = {(1, 2112), (1, 2116)}, {(0, 2112), (0, 2116)}


def objects(data, chip):
    """Nested __DATA,__data objects, in section order (names repeat)."""
    magic, cpu, subtype, kind, count, size, _, _ = unpack_from("<8I", data)
    if (magic, cpu, subtype, kind) != (0xFEEDFACF, 0x1000013, CHIPS[chip], 1):
        raise ValueError("invalid intersection pipeline container")
    cmds = checked(data, 32, size)
    at, result = 0, []
    for _ in range(count):
        op, length = unpack_from("<II", cmds, at)
        if length < 8 or length % 8:
            raise ValueError("invalid intersection load command")
        cmd = checked(cmds, at, length)
        at += length
        if op != 25:
            continue
        for i in range(unpack_from("<I", cmd, 64)[0]):
            sect, seg, _, n, pos = unpack_from("<16s16sQQI", cmd, 72 + 80 * i)
            if (sect.rstrip(b"\0"), seg.rstrip(b"\0")) != (b"__data", b"__DATA") or pos < 32 + size:
                raise ValueError("unexpected intersection pipeline section")
            result.append(checked(data, pos, n))
    if at != size or not result:
        raise ValueError("empty or malformed intersection pipeline")
    return result


def pipeline(data, chip, functions, launch=False):
    """The kernel's object and the leaf programs of each linked function, of a private launch entry last."""
    children = objects(ftab.stage_object(data, chip), chip)
    if len(children) != len(functions) + launch + 1:
        raise ValueError("unexpected number of intersection program groups")
    # The final object is the kernel. Check its name in compute.inspect and
    # those of the preceding objects against the request in leaf().
    groups = [objects(group, chip) for group in children[:-1]]
    if len({len(group) for group in groups}) != 1 or len(groups[0]) not in (2, 6):
        raise ValueError(f"unsupported intersection function variants on {chip}")
    return children[-1], groups


def numbered(kernel, after):
    """What the program AFTER that many others behind the KERNEL has in field 1 of its linker table: the compiler numbers
    the programs one process makes, the kernel before its leaf programs. A parked tool's fork does not start at 0
    (compute.LINKER_FIELDS)."""
    return value(Table(ftab.metadata(kernel, "GPU_LD_MD")).table(0), 1) + after


def leaf(obj, chip, name, number, decoder, triangle=False, instancing=False):
    """A scratch-free static leaf with a pointer table followed by literals."""
    md = Table(ftab.metadata(obj, "GPU_METADATA")).table(0)
    ld = Table(ftab.metadata(obj, "GPU_LD_MD")).table(0)
    text, names, relocs = ftab.text_symbols(obj)
    if (ld.blob(2) != b"intersection-(user)" or ld.blob(7) != name.encode()
            or value(ld, 1) != number or value(ld, 6) != LEAF_ENTRY or value(ld, 29) != 1
            or relocs or names != {0: "_agc.main.constant_program", LEAF_ENTRY: "_agc.main"}):
        raise ValueError("unsupported intersection leaf identity")
    check_preamble(chip, "compute", text[:LEAF_ENTRY])
    body = text[LEAF_ENTRY:]
    gprs, literal = 2 * value(md, 0), md.blob(13)
    pointers = sorted((4 * value(p, 2), value(p, 0), value(p, 1), value(p, 3)) for p in md.tables(4))
    buffers = [p[2] for p in pointers[1:]]
    size = 8 * (1 + len(buffers))
    if (not 0 < gprs <= MAX_LEAF_GPRS or any(value(md, i) for i in (9, 14, 28, 31, 38, 41, 42))
            or any(md.vector(i) for i in (6, 8, 12)) or value(md, 3) != size
            or size + len(literal) != 4 * value(md, 1) or len(literal) > MAX_LEAF_LITERALS
            or not literal or len(literal) % 4 or len(buffers) > MAX_LEAF_BUFFERS or any(b >= 31 for b in buffers)
            or len(set(buffers)) != len(buffers)
            or pointers != [(0, 0, 0x90000a, 0)] + [(8 * (i + 1), 5, b, 0) for i, b in enumerate(buffers)]
            or sorted(tuple(value(r, i) for i in range(5)) for r in md.tables(2)) != [
                (3, 0, size // 4, 0, 0), (6, 0, len(literal) // 4, size // 4, 0)]):
        raise ValueError("unsupported intersection leaf uniforms or resources")
    stores = set()
    op = None
    for _, _, op, _, f in instructions(body, *decoder):
        if op == "stscs":
            stores.add((f[70], f[71]))
        if op in ("cndcall", "bl", "stdev", "intersect_ray", "continue_ray"):
            raise ValueError(f"unsupported intersection leaf instruction {op}")
    if chip in AGX3C and instancing and not triangle and stores & INSTANCE_POINTER[0] == INSTANCE_POINTER[0]:
        stores = stores - INSTANCE_POINTER[0] | INSTANCE_POINTER[1]
    if stores != (TARGETS[chip].triangles if triangle or instancing else TARGETS[chip].boxes) or op != "end":
        raise ValueError(f"unsupported intersection leaf result on {chip}")
    record = pack("<IHHHBB", len(body), gprs, len(buffers), len(literal), triangle, 0) + bytes(buffers) + literal
    return body, record


def table_test(pre):
    """(uniform of the table's request quadword, register of its null test) in a constant program.

    A 64-bit indexed device load, its null test and two promotions (agx.intersect.ray %51..56)."""
    found = []
    for pc, _, name, _, load in pre:
        if name != "lddev" or load[73] != 3 or load[76] or load[75]:
            continue
        lo = load[2]
        copies = {f[16]: f[3] for at, _, op, _, f in reversed(pre) if at > pc and op == "copy"
                  and f[9] == 3 and f[10] == 2 and f[23] == 2 and f[24] == 2}
        tests = [f[2] for at, _, op, _, f in pre if at > pc and op == "bit_or" and f[9] == f[10] == 2
                 and f[16] == lo and f[30] == lo + 2 and f[23] == f[37] == f[24] == f[38] == 2]
        if len(tests) == 1 and lo in copies and copies.get(lo + 2) == copies[lo] + 2:
            found.append((copies[lo], tests[0]))
    if len(found) != 1:
        raise ValueError("unsupported intersection table request promotion")
    return found[0]


def set_launch_flags(code, entry, decoder, chip, triangle):
    """Launch with the flags Apple gives a launch without a table that must reach the same leaves.

    The constant program selects each launch halfword on the null test: 16 | opacity for a null
    table, else the opacity. No other kernel option may add a bit. Replace the second
    immediate; the opacity the leaf reads comes from the control word, which is not touched."""
    target = TARGETS[chip]
    pre = list(instructions(code[:entry], *decoder))
    _, test = table_test(pre)
    selects, pairs = [], Counter()
    for pc, form, name, size, f in pre:
        if name != target.name or form not in target.forms:
            continue
        # Fields 2, 3 and 9-11 are the destination.
        operands = (2, 3, 9, 10, 11, target.test, target.null, target.other, target.marker)
        rest = {i: v for i, v in enumerate(f) if v and i not in operands}
        if f[target.test] != test or rest != target.fields:
            continue
        pair = (f[target.null], f[target.other])
        pairs[pair] += 1
        if pair[0] >= 16:
            selects.append((pc, form, size, f))
    # The last pair is the opacity bit of a null table alone.
    want = [(16, 0), (17, 1), (18, 2), (1, 0)] if triangle else [(16, 0), (1, 0)]
    if pairs != Counter(want):
        raise ValueError("unsupported intersection launch options")
    out = bytearray(code)
    for pc, form, size, f in selects:
        fields = list(f)
        fields[target.other] = TRIANGLE_FLAGS if triangle else QUERY_FLAGS
        encoded = decoder[0].C.compose(form, fields)
        result = decoder[0].decode(encoded) if encoded else None
        if not encoded or len(encoded) != size or not result or list(result[1]) != fields:
            raise ValueError("invalid intersection launch flags")
        out[pc:pc + size] = encoded
    return bytes(out)


def bind_default_pool(code, entry, decoder):
    """Keep a non-null table for AIR's presence test, request the kick's own pool on RIA3.

    The slot-50 request is a pointer in the constant program and a pair of
    dwords in main. Restrict rewriting to the two moves into the hardware
    request registers. The AIR null test and its opacity flags must still
    see the pointer. See agx.intersect.ray %51..56.
    """
    pre = list(instructions(code[:entry], *decoder))
    ops = list(instructions(code[entry:], *decoder))
    pairs = {f[17] for _, _, op, _, f in ops if op == "intersect_ray"}
    if len(pairs) != 1:
        raise ValueError("unsupported RIA3 table request operands")
    start = pairs.pop()
    uniform, _ = table_test(pre)

    def fields(f):
        return {i: v for i, v in enumerate(f) if v}

    clear = next(((form, f) for _, form, op, size, f in ops
                  if op == "clr" and size == 4 and f[2] and
                  fields(f) == {2: f[2], 9: 2, 10: 2, 14: 3, 15: 25}), None)
    if not clear:
        raise ValueError("missing RIA3 request clear form")
    form, template = clear
    out = bytearray(code)
    last = max(at for at, _, op, _, _ in ops if op == "intersect_ray")
    for delta in (0, 2):
        move = {2: start + delta, 9: 2, 10: 2, 17: uniform + delta, 23: 3, 24: 2, 28: 3, 29: 35}
        pcs = [at for at, _, op, size, f in ops if op == "copy" and size == 4 and fields(f) == move]
        if len(pcs) != 1 or any(at <= pcs[0] for at, _, op, _, _ in ops if op == "intersect_ray"):
            raise ValueError("unsupported RIA3 table request copy")
        if any(pcs[0] < at < last and f[9] == 2 and start + delta <= f[2] < start + delta + 2
               for at, _, _, _, f in ops):
            raise ValueError("overwritten RIA3 table request operand")
        dst = template.copy()
        dst[2] = start + delta
        encoded = decoder[0].C.compose(form, dst)
        result = decoder[0].decode(encoded, [form])
        if len(encoded) != 4 or not result or result[1] != dst:
            raise ValueError("invalid RIA3 table request clear")
        pos = entry + pcs[0]
        out[pos:pos + 4] = encoded
    return bytes(out)


def check_request(code, entry, plan, mesa, decoder):
    """RIA1 traces with the low dword of the request quadword and reads the other only to test for null.

    So a request of 1 << 32 is a table that is present and still the launch of a null one."""
    from compute import check_trace
    uniform, _ = table_test(list(instructions(code[:entry], *decoder)))
    check_trace(code[entry:], plan["ranges"], mesa, driver_bytes=plan["rt_driver_bytes"], request=uniform)
    operands = ftab.operand_fields(Path(mesa), TARGETS["g15s"].arch)
    pair = set(range(uniform, uniform + 4))
    for pc, form, name, _, f in instructions(code[entry:], *decoder):
        kinds, deposited = operands[form]
        read = set()
        for k in kinds:
            if k >= 6 and k - 6 in deposited and f[k] == ftab.UNIFORM and 1 <= f[k + 1] <= 3:
                read |= set(range(f[k - 6], f[k - 6] + ftab.HALVES[f[k + 1]]))
        if read & {uniform + 2, uniform + 3} and not (name == "bit_or" and pair <= read):
            raise ValueError(f"unsupported use of the intersection table at {pc:#x}")


def layout(data, chip, stage, plan, mesa):
    """(code, entry, function offsets, table slots, trailer) of a kernel with one intersection table."""
    import intersection_air
    functions = stage["linked_functions"]
    if chip not in TARGETS or chip not in plan["intersection"][0]:
        raise ValueError(f"unsupported intersection function table on {chip}")
    instancing = plan["intersection"][1]
    # The functions' own kind, which their AIR annotations gave the launch entry (intersection_air.launch).
    launch = stage.get("intersection_launch")
    triangle = launch == intersection_air.TRIANGLE_LAUNCH
    boxes = launch == intersection_air.INSTANCE_BOX_LAUNCH
    if (instancing != (triangle or boxes) or boxes and not 1 <= len(functions) <= intersection_air.MAX_INSTANCE_BOXES
            or not boxes and (len(functions), launch) not in (
                (1, None), (1, intersection_air.TRIANGLE_LAUNCH), (2, intersection_air.BOX_LAUNCH))):
        raise ValueError("unsupported multi-slot intersection function table")
    obj, groups = pipeline(data, chip, functions, bool(launch))
    text, names, relocs = ftab.text_symbols(obj)
    code, entry, _, patches = ftab.layout(chip, text, names, relocs, mesa, [])
    args = Table(ftab._reflection(data)).tables(1)
    # Kind 10 is also an intersection function's geometry table offset, which names no table type.
    ifts = [t for t in (a.table(1) for a in args if a.scalar(0, 1) == 10) if t.blob(5)]
    ift_type = (b"intersection_function_table<instancing, triangle_data>" if triangle
                else b"intersection_function_table<instancing>" if boxes
                else b"intersection_function_table<>")
    tables = [t.scalar(1) for t in ifts]
    if any(t.blob(5) != ift_type for t in ifts):
        raise ValueError("unsupported intersection function table signature")
    if (tables != [1] or len(groups[0]) != (6 if triangle else 2)
            or plan["table_start"] or plan["scratch"]
            or (1, 176, 0) not in plan["pointers"] or entry != plan["main_offset_bytes"]
            or patches or not plan["pre_gprs"] or plan["textures"] or plan["samplers"]):
        raise ValueError("unsupported intersection table profile")
    decoder = isa(Path(mesa), TARGETS[chip].arch)
    ops = list(instructions(code[entry:], *decoder))
    traces = [f for _, _, op, _, f in ops if op == "intersect_ray"]
    waits = Counter(f[71] for _, _, op, _, f in ops if op == "ldscs" and f[67 if chip in AGX3C else 65])
    pointer = {2112, 2114, 2116} if chip in AGX3C else {2560, 2562, 2564}
    parts = {f[71] for _, _, op, _, f in ops
             if op == "ldscs" and f[10] == 1 and f[68] == 1 and f[70] in (0, 1)}
    if (len(traces) != (2 if triangle else 1) or instancing and not pointer <= parts
            or waits[51 if chip in AGX3C and not instancing else 263] != len(traces)):
        raise ValueError(f"unsupported intersector completion on {chip}")
    if chip in AGX3C:
        if triangle and [f[28] for f in traces] != [0, 1]:
            raise ValueError("unsupported RIA3 triangle filter launch")
        code = bind_default_pool(code, entry, decoder)
    else:
        check_request(code, entry, plan, mesa, decoder)
    # RIA3 already runs the default leaf for every opacity of a launch on its default pool.
    if chip not in AGX3C or not triangle:
        code = set_launch_flags(code, entry, decoder, chip, triangle)
    offsets = []
    # The launch entry is last and never a public function handle.
    variant = 3 if triangle else 1
    for i, (group, name) in enumerate(zip(groups, [*functions, launch])):
        body, record = leaf(group[variant - 1], chip, name, numbered(obj, len(group) * i + variant), decoder, triangle,
                            instancing)
        code += bytes(-len(code) % 64)
        offsets.append(len(code) - entry)
        code += body
    trailer = ftab.encode(tables, offsets[:len(functions)], []) + b"IFT3" + record
    return code, entry, offsets[:len(functions)], tables, trailer
