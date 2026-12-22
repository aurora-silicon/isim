"""Do all threads of a tile reach every barrier of a tile function?

A tile function runs as the fragment program of a draw, so a threadgroup_barrier in it is met by
the lanes the draw launched for the tile. The barrier only returns when every one of them arrives.
A lane that branches past it, or a loop that runs a different number of times in two lanes, would
hold the tile for ever, so the worker follows the program and refuses every one it cannot prove.

What is accepted is what Apple's compiler emits for uniform barriers:

* `if`: cndst (push 1), optionally cndef, cndend (pop 1). bn jumps forward when no lane is left,
  no further than the cndef or cndend that ends its arm.
* `do ... while`: cndlt, a backward b, cndend (pop 2).

A barrier may sit in neither arm of an `if`. It may sit in a loop when the loop's trip count is the
same in every lane: its condition compares a register with an immediate, the register starts as an
immediate and only a shift by an immediate changes it (a threadgroup reduction halving its stride).

Field numbers are those of Mesa's encoders (compiler/agx3_cf_core.c, agx3_alu_core.c, agx3_pack.c)
and of compiled tile functions.
"""
# threadgroup_barrier(mem_threadgroup) and threadgroup_barrier(mem_device) of agx3b (G15S) and
# agx3c (G17S), Mesa's agx3_pack_scoped_barrier(): f29 is the rendezvous.
BARRIERS = {bytes.fromhex(code) for code in ("070454610900", "070454850800", "275100060000", "0f6900060000")}
# Control flow this module follows.
CONTROL = {"cndst", "cndef", "cndend", "cndlt", "b", "bn", "end", "barrier"}
# Everything else a lane may execute between two barriers: arithmetic, loads and stores, and the
# pixel protocol. Not here, so refused: calls and returns, discards (movmsk), quad and simd
# operations (a lane waits for others), atomics, and every name not known to Mesa's table.
PLAIN = {"bit_and", "bit_or", "bit_xor", "clr", "copy", "extract", "f16add", "f16mul", "f16fma", "f32add",
         "f32mul", "f32fma", "f32rcp", "f32rsqrt", "f32rint", "f32exp2", "f32log2", "fcmp", "flt2int",
         "fltnorm", "fsel", "iadd", "icmp", "imadd", "imsub", "int2flt", "inv", "isel", "isub", "ldimm",
         "normflt", "nop", "pack", "unpack", "rev", "sel", "sll", "sllu", "sra", "srau", "srl", "srlu",
         "lddev", "stdev", "ldtg", "sttg", "lldcol", "lstcol", "pixwait", "pixrel", "rld",
         # The same operations on agx3c, which names them by width: those Mesa's encoders emit.
         "iadd32", "isub32", "imadd32", "imadd64", "fself32", "fseli16", "fseli32", "iseli16", "iseli32"}
# Instructions whose field 2 is a source or nothing, and no register is written.
NO_RESULT = {"icmp", "fcmp", "stdev", "sttg", "lstcol", "pixwait", "pixrel", "nop"} | CONTROL
# The widest result assumed for any instruction, in halves: a four-word load or lldcol.
WIDEST = 8
# icmp of a 32-bit register with an 8-bit immediate, agx3_cf_icmp_imm() (form 152).
COMPARE_IMMEDIATE = {9: 2, 10: 2, 24: 1, 25: 1}
# srl of a 32-bit register by an immediate, agx3_alu_shift_imm32().
SHIFT_IMMEDIATE = {9: 2, 10: 2, 23: 2, 24: 2, 38: 1, 39: 2, 52: 1, 53: 2}
# ldimm of a 32-bit register.
IMMEDIATE = {9: 2, 10: 2}


def _is(fields, pinned):
    return all(fields[i] == value for i, value in pinned.items())


def _displacement(fields):
    """b and bn: a signed 48-bit byte offset from the branch (relocate.py)."""
    value = fields[0]
    return value - (1 << 48) if value >> 47 else value


def _writes(op, register):
    """Whether op may change the 32-bit register whose first half is `register`."""
    _, _, name, _, fields = op
    return name not in NO_RESULT and fields[2] < register + 2 and register < fields[2] + WIDEST


def _uniform_loop(ops, first, last):
    """The loop ops[first:last + 1], whose cndlt is ops[last], runs equally often in every lane."""
    slot = ops[last][4][1]
    compares = [i for i in range(first, last) if ops[i][2] in ("icmp", "fcmp")]
    if not compares or ops[compares[-1]][2] != "icmp":
        return False
    compare = ops[compares[-1]][4]
    # Its last compare: a later one of another form could write the same flag.
    if not _is(compare, COMPARE_IMMEDIATE) or compare[31] != slot or compare[2] & 1:
        return False
    counter = compare[2]
    changes = [i for i in range(first, last + 1) if _writes(ops[i], counter)]
    if len(changes) != 1:
        return False
    step = ops[changes[0]]
    if (step[2] != "srl" or not _is(step[4], SHIFT_IMMEDIATE) or step[4][2] != counter or step[4][16] != counter
            or not step[4][30]):
        return False
    start = next((op for op in reversed(ops[:first]) if _writes(op, counter)), None)
    if start is None or start[2] != "ldimm" or not _is(start[4], IMMEDIATE) or start[4][2] != counter:
        return False
    # All three run in every lane.
    return {compares[-1], changes[0], ops.index(start)}


def rendezvous(ops, code):
    """Check a tile function with barriers, relocate.instructions() of `code`; returns their count.

    ValueError names the first thing that could keep a lane from a barrier."""
    index = {op[0]: i for i, op in enumerate(ops)}

    def refuse(what, i):
        raise ValueError(f"tile function with a threadgroup barrier: {what} at {ops[i][0]:#x}")

    if not ops or ops[-1][2] != "end" or ops[-1][0] + ops[-1][3] != len(code):
        raise ValueError("tile function with a threadgroup barrier: it does not finish at its end")
    # The conditional structure: depth before each instruction, and where each arm finishes.
    depth, arm, stack, loops = [], {}, [], []
    i = 0
    while i < len(ops):
        pc, _, name, size, fields = ops[i]
        depth.append(len(stack))
        if name not in PLAIN and name not in CONTROL:
            refuse(f"unsupported instruction {name}", i)
        if name == "cndst":
            if fields[12] != 1:
                refuse("unsupported condition", i)
            stack.append([i, False])
        elif name == "cndef":
            if not stack or stack[-1][1] or fields[12] != 1:
                refuse("unsupported else", i)
            arm[stack[-1][0]] = i
            stack[-1] = [i, True]
        elif name == "cndend":
            if not stack or fields[10] != 1:
                refuse("unsupported end of a condition", i)
            arm[stack.pop()[0]] = i
        elif name == "cndlt":
            branch, pop = ops[i + 1:i + 3] if i + 2 < len(ops) else (None, None)
            if (stack or fields[12] != 2 or not branch or branch[2] != "b" or branch[4][11]
                    or pop[2] != "cndend" or pop[4][10] != 2):
                refuse("unsupported loop", i)
            first = index.get(branch[0] + _displacement(branch[4]))
            if first is None or first >= i or depth[first] or (loops and first <= loops[-1][1] + 2):
                refuse("unsupported loop", i)
            loops.append((first, i))
            depth += [0, 0]
            i += 2
        elif name == "b":
            refuse("unsupported branch", i)
        elif name == "bn" and (not stack or fields[11]):
            refuse("unsupported branch", i)
        elif name == "end" and (stack or i != len(ops) - 1):
            refuse("an early end", i)
        i += 1
    # bn stays in its arm.
    open_arms = []
    for i, (pc, _, name, _, fields) in enumerate(ops):
        if name == "cndst":
            open_arms.append(i)
        elif name == "cndef":
            open_arms[-1] = i
        elif name == "cndend" and fields[10] == 1:
            open_arms.pop()
        elif name == "bn":
            to = index.get(pc + _displacement(fields))
            if to is None or not i < to <= arm[open_arms[-1]]:
                refuse("a branch out of its condition", i)
    count = 0
    for i, (pc, _, name, size, _) in enumerate(ops):
        if name != "barrier":
            continue
        count += 1
        if code[pc:pc + size] not in BARRIERS:
            refuse("unsupported barrier", i)
        if depth[i]:
            refuse("a barrier only some threads reach", i)
        for first, last in loops:
            if first <= i <= last:
                steps = _uniform_loop(ops, first, last)
                if not steps or any(depth[s] for s in steps):
                    refuse("a barrier in a loop whose count may differ between threads", i)
    return count
