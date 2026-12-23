"""Native visible function tables: a kernel with linked functions (function_tables.md).

Apple compiles the linked functions into the kernel's own object. This module
lays the callees out after main for Borealis' single body, turns Apple's
address relocations into exact bit patches, finds the kernel's table arguments
in its reflection, and proves that no instruction reads a context slot the
driver does not fill. Anything it cannot prove refuses the pipeline.
"""
from functools import lru_cache
from importlib.util import module_from_spec, spec_from_file_location
from struct import pack, unpack_from

from bindings import Table
from extract import CONSTANT_PROGRAMS, isa_of
from relocate import isa, instructions, move, placement

# Pointer-table sources (BufferType.UserBuffer indices) every kernel with a
# visible_function_table argument asks for, plus Driver-kind entries.
CONTEXT = frozenset({42, 43, 46, 47, 49, 50, 51, 56, 59, 63, 64, 65, 66, 67})
USER, DRIVER = 5, 0
# The call context (function_tables.md). The constant program reads its
# inputs from TPS: Apple's live uniform halves, compacted in ascending order
# from TPS half 8 (agx3_cprog_input.h). It loads table k's base from the
# directory, the pointer word at byte 56 (source 51 in a kernel, 57 in a
# fragment), at 8 times the index the table's own buffer word holds. On the
# ISF1 wire the directory keeps source 51 and each table's buffer word
# becomes TABLE_SLOTS[k]: the driver writes the index k there.
DIRECTORY = 51
FRAGMENT_DIRECTORY = 57
DIRECTORY_AT = 56
TPS_BASE = 8
TABLE_SLOTS = (46, 47, 49)
# Main reads entry i of table k at directory[index_k] + 256 + 8 * i.
ENTRY_BIAS = 256
MAX_FUNCTIONS = 64
MAX_PATCHES = 64
# Mach-O GPU relocations against __text: low and high 32 bits of an address.
RELOC_LO, RELOC_HI = 3, 4
# Flag in an ISF1 patch's half byte: the patch lies in the constant program.
PROGRAM_PATCH = 2
# Mnemonics whose uniform operands the encoding tables select with a kind
# field (value 3, or 4 for rld). Any other instruction refuses the kernel.
# Fragment tile and pixel ops: fltnorm sources follow the convention
# (agx3_fltnorm_core.c: kind 23/40, uniform 17/34); pixwait and pixrel take
# immediates only; lldcol/lstcol colour and mask operands are registers.
# movmsk moves thread masks and depthf updates depth and stencil, both from
# immediates and registers alone: a fragment that stores to a buffer takes its
# helper threads out with the first and its depth test with the second.
# iself16/iself32 (agx3c): selects with the four generic source operand
# groups of iseli32 (agx3c_tables.txt), no other uniform operand.
AUDITED = frozenset("""
    b bn bl cndst cndend cndcall cndret cndlt cndcf cndef end nop barrier stop
    rld lddev stdev ldimm copy clr
    sll sllu srl sra iadd iadd32 iadd64 isub isub32 imadd imadd32 imsub imsub32 icmp isel iself16 iself32
    bit_and bit_or bit_xor bit_andc inv
    f32add f32mul f32fma f32min f32max fsel fseli32 iseli32 fcmp
    f16add f16mul f16fma i2f u2f f2i f2u int2flt
    fltnorm lldcol lstcol pixwait pixrel movmsk depthf
""".split())
# Register arithmetic: every operand of every form is an immediate, a register
# or a uniform half named the usual way (operand_fields), in the tables of both
# encodings. unconventional() proves it from the tables and test_ftab.py checks
# each name. Selects and compares of every width and condition type; 64-bit and
# rarer integer operations; float functions and derivatives; conversions and
# packing; varyings. No memory, image or sampler access is among them.
REGISTER_OPS = frozenset("""
    sel self16 self32 seli16 seli32 selp16 selp32
    fself16 fself32 fseli16 fselp16 fselp32 iseli16 iselp16 iselp32
    imadd64 imsub64 isub64 srlu srau cmsk extract cbs rev ft1
    bit_nand bit_nor bit_xnor bit_orc bit_norc bit_nandc
    f32rcp f32rint f32rsqrt f32exp2 f32log2 f32sinc f32sqrtstep f32powr f32div f32fastdivstep1
    f32dfdx f32dfdy flt2int normflt pack unpack
    ldcfr itrcoords f32interp
""".split())
# A linked function that calls a helper keeps its return state and live
# registers on the thread's stack: srsave, copies to it (destination kind 4),
# incStk around the call, rld from it (RLD_STACK) and srrestore. Stack offsets
# and incStk's step are immediates.
STACK_OPS = frozenset("srsave srrestore incStk".split())
AUDITED |= REGISTER_OPS | STACK_OPS


def sections(data):
    """(segment, section) -> (addr, size, offset, reloff, nreloc, index), symbols, strings."""
    magic, _, _, _, count, size, _, _ = unpack_from("<8I", data)
    if magic != 0xFEEDFACF:
        raise ValueError("not a Mach-O object")
    found, symbols, offset, index = {}, None, 32, 0
    for _ in range(count):
        op, length = unpack_from("<II", data, offset)
        if length < 8 or offset + length > 32 + size:
            raise ValueError("invalid load command")
        if op == 25:
            for i in range(unpack_from("<I", data, offset + 64)[0]):
                sect, seg, addr, n, pos, _, reloff, nreloc, _ = unpack_from("<16s16sQQIIIII", data,
                                                                            offset + 72 + 80 * i)
                index += 1
                key = (seg.rstrip(b"\0").decode(), sect.rstrip(b"\0").decode())
                if key in found or pos + n > len(data):
                    raise ValueError("duplicate or truncated section")
                found[key] = (addr, n, pos, reloff, nreloc, index)
        elif op == 2:
            if symbols:
                raise ValueError("multiple symbol tables")
            symbols = unpack_from("<4I", data, offset + 8)
        offset += length
    return found, symbols


def stage_object(data, chip, stage="compute"):
    from extract import CHIPS, section
    return section(data, CHIPS[chip], 13, f"__{stage}".encode())[0]


def metadata(obj, key):
    """A kernel metadata section. With linked functions Apple can name the
    kernel's GPU_LD_MD and GPU_ARCH_LD_MD __helpers; GPU_METADATA,__helpers
    holds the callees' own blobs."""
    found, _ = sections(obj)
    seg = f"__{key}"
    if (seg, "__compute") in found:
        addr, n, pos, *_ = found[(seg, "__compute")]
    else:
        candidates = [v for (s, _), v in found.items() if s == seg and v[1]]
        if key == "GPU_METADATA" or len(candidates) != 1:
            raise ValueError(f"no kernel {key}")
        addr, n, pos, *_ = candidates[0]
    return obj[pos:pos + n]


def program_offset(by_name):
    """The text offset of the constant program's symbol (either name, extract.CONSTANT_PROGRAMS), or None."""
    found = [by_name[s] for s in (f"_{n.decode()}" for n in CONSTANT_PROGRAMS) if s in by_name]
    if len(found) > 1:
        raise ValueError("ambiguous constant program")
    return found[0] if found else None


def text_symbols(obj):
    """__text, its section index, {offset: name} and its relocations."""
    found, symtab = sections(obj)
    if ("__TEXT", "__text") not in found or not symtab:
        raise ValueError("missing shader text or symbols")
    addr, n, pos, reloff, nreloc, index = found[("__TEXT", "__text")]
    text = obj[pos:pos + n]
    symoff, nsyms, stroff, strsize = symtab
    names = {}
    for i in range(nsyms):
        strx, kind, sect, _, value = unpack_from("<IBBHQ", obj, symoff + 16 * i)
        if sect != index:
            continue
        end = obj.index(b"\0", stroff + strx)
        name = obj[stroff + strx:end].decode()
        if not addr <= value < addr + n or (value - addr) in names:
            raise ValueError("invalid or shared text symbol")
        names[value - addr] = name
    relocs = []
    for i in range(nreloc):
        at, info = unpack_from("<iI", obj, reloff + 8 * i)
        symbol, pcrel, length, extern, kind = info & 0xFFFFFF, info >> 24 & 1, info >> 25 & 3, info >> 27 & 1, info >> 28
        if extern or pcrel or length != 2 or symbol != index or not 0 <= at < n:
            raise ValueError("unsupported text relocation")
        relocs.append((at, kind))
    return text, names, sorted(relocs)


def _reflection(data):
    found, _ = sections(data)
    if ("__TEXT", "__reflection") not in found:
        raise ValueError("missing reflection")
    _, n, pos, *_ = found[("__TEXT", "__reflection")]
    blob = data[pos:pos + n]
    if blob[4:8] != b"AIRR":
        raise ValueError("unexpected reflection")
    return blob


def reflection_tables(data):
    """Buffer indices of the kernel's visible_function_table arguments (AIRR)."""
    return _airr_tables(_reflection(data))


def fragment_tables(data, function):
    """Buffer indices of a render pipeline's fragment visible_function_table
    arguments. Its __reflection is the vertex function's AIRR with the
    fragment function's AIRR nested after it: take the one AIRR past the
    first whose bytes name the fragment function and the first's do not."""
    blob = _reflection(data)
    name = function.encode() + b"\0"
    starts = [i - 4 for i in range(8, len(blob)) if blob.startswith(b"AIRR", i)]
    if len(starts) != 1 or name in blob[:starts[0]] or name not in blob[starts[0]:]:
        raise ValueError("unexpected render reflection")
    return _airr_tables(blob[starts[0]:])


def _airr_tables(blob):
    root = Table(blob)
    tables, other = [], 0
    for arg in root.tables(1):
        try:
            sub = arg.table(1)
            kind = sub.blob(5)
        except (ValueError, IndexError):
            continue
        if kind == b"visible_function_table":
            tables.append(sub.scalar(1))
        elif kind.endswith(b"function_table"):
            other += 1
    if other or len(set(tables)) != len(tables) or any(t >= 31 for t in tables):
        raise ValueError("unsupported function table argument")
    return sorted(tables)


# AGX3 operand slots (agx3_iadd_core.c, agx3_alu_core.c, agx3_mem_core.c and
# every Apple text decoded so far): an operand whose register is field V
# takes an immediate in V - 1, a uniform half in V + 1, its kind in V + 7
# (1 immediate, 2 register, 3 uniform) and its width in V + 8. rld reads
# half f18 of the thread's private storage when f23 is 4: the inputs of a
# constant program (tps_inputs), its own stack anywhere else.
#
# The tables say which: a form names a uniform half in field K - 6 exactly
# where it requires kind 3 of field K (uniform_fields). operand_fields() is
# the over-approximation for any instruction, audited or not: any field that
# the form tests or deposits may be such a K.
UNIFORM = 3
# Kind of a register pair destination; the field after it is its width, where
# a value of 3 is no kind.
PAIR = 4
# A field that can hold this much can name a uniform half (0..511) no smaller
# field can.
WIDE = 256
# Halves an operand of each width covers: 16, 32 and 64 bits.
HALVES = {1: 1, 2: 2, 3: 4}
RLD_STACK = (23, 4, 18)


def form_alternatives(mesa, arch):
    """[(form name, alternatives)] of a form table. An alternative is one way
    to encode part of the form: ({field: value} it requires, {field: largest
    value} it can hold)."""
    source = mesa / "src/aurora/compiler/agx3_compose"
    spec = spec_from_file_location("agx3_table_parse", source / "agx3_table.py")
    module = module_from_spec(spec)
    spec.loader.exec_module(module)
    _, groups, forms = module.parse(source / f"{arch}_tables.txt")
    result = []
    for name, _, _, node in forms:
        found = []

        def walk(n, required, limits):
            preds, _, cmds, gs = n
            required = required | {p[0]: p[4] for p in preds if p[1] == 0}
            limits = limits | {p[0]: p[5] for p in preds if p[1] == 2}
            held = {}
            for field, _, _, width, shift, lut in cmds:
                # A lookup table takes only the values it lists an encoding for.
                most = len(lut) - 1 if lut else ((1 << width) - 1) << shift
                held[field] = held.get(field, 0) | most
            found.append((required, {f: min(v, limits.get(f, v)) for f, v in held.items()},
                          {p[0] for p in preds if p[1] in (0, 2)}))
            for g in gs:
                for alt in groups[g]:
                    walk(alt, required, limits)
        walk(node, {}, {})
        result.append((name, found))
    return result


@lru_cache(maxsize=4)
def operand_fields(mesa, arch):
    """Per form: (possible kind fields, fields it deposits)."""
    result = []
    for _, found in form_alternatives(mesa, arch):
        tested = frozenset().union(*(t for *_, t in found))
        deposited = frozenset().union(*(held for _, held, _ in found))
        result.append((tested | deposited, deposited))
    return tuple(result)


@lru_cache(maxsize=4)
def uniform_fields(mesa, arch):
    """Per form: the kind fields K whose value UNIFORM makes it encode a
    uniform half in field K - 6."""
    return tuple(frozenset(k for required, held, _ in found for k, v in required.items()
                           if v == UNIFORM and held.get(k - 6, 0) >= WIDE and required.get(k - 1) != PAIR)
                 for _, found in form_alternatives(mesa, arch))


def unconventional(mesa, arch, names):
    """[(form name, field)] of the forms called names that can hold a uniform
    half's number where uniform_reads() would not look for one.

    A form names halves 0..511, so any field that can hold WIDE or more might be
    a uniform. Each one must stand behind a kind that says what it is: a uniform
    (K = field + 6 is 3), a register (K = field + 7 is 2), an immediate
    (K = field + 8 is 1), or a register pair or uniform destination (kind 4 one
    field and 5 two fields past the destination's own kind).
    Conditions, rounding modes and widths are smaller."""
    left = []
    for name, found in form_alternatives(mesa, arch):
        if name not in names:
            continue
        for required, held, _ in found:
            for field, most in held.items():
                if most >= WIDE and not (
                        required.get(field + 6) == UNIFORM or required.get(field + 7) == 2
                        or required.get(field + 8) == 1
                        or required.get(field + 5) == PAIR or required.get(field + 4) == 5):
                    left.append((name, field))
    return sorted(set(left))


def tps_inputs(live):
    """{TPS half: uniform half} of a constant program's inputs."""
    return {TPS_BASE + i: h for i, h in enumerate(sorted(live))}


def uniform_reads(code, decoder, buckets, operands, tps=None):
    """Every uniform half any instruction may read (or write), from the
    form's uniform_fields(). Refuses an instruction outside AUDITED, whose
    other fields nobody has looked at, and an operand of an unknown width.
    With tps (a constant program, tps_inputs()) an rld of the thread's
    storage reads the uniform half that was imported there; without, it reads
    back what the same thread put there."""
    halves = set()
    for pc, form, name, size, fields in instructions(code, decoder, buckets):
        if name not in AUDITED:
            raise ValueError(f"unaudited instruction {name} at {pc:#x} in a function table kernel")
        index = [(fields[k - 6], fields[k + 1]) for k in operands[form] if fields[k] == UNIFORM]
        if any(width not in HALVES for _, width in index):
            raise ValueError(f"uniform operand of unknown width in {name} at {pc:#x}")
        if name == "rld":
            kind, value, at = RLD_STACK
            if fields[kind] not in (value, 7) or not 1 <= fields[kind + 1] <= 3:
                raise ValueError(f"unexpected rld source at {pc:#x}")
            if fields[kind] == value and tps is not None:
                for t in range(fields[at], fields[at] + HALVES[fields[kind + 1]]):
                    if t not in tps:
                        raise ValueError(f"constant program reads TPS half {t} beyond its inputs")
                    halves.add(tps[t])
        for v, width in index:
            halves.update(range(v, v + HALVES[width]))
    return halves


def indexed_words(program, decoder, buckets, tps):
    """Uniform words (first half) whose value the constant program loads
    and shifts left by 3: a table index into the directory."""
    words, loaded = set(), {}
    for pc, form, name, size, fields in instructions(program, decoder, buckets):
        if name in ("sll", "sllu") and fields[30] == 3 and fields[16] in loaded:
            words.add(loaded[fields[16]])
        if name == "rld" and fields[RLD_STACK[0]] == RLD_STACK[1]:
            t = fields[RLD_STACK[2]]
            if t not in tps:
                raise ValueError(f"constant program reads TPS half {t} beyond its inputs")
            loaded[fields[2]] = tps[t] & ~3
        elif fields[2] in loaded:
            del loaded[fields[2]]
    return words


def imm_bits(decoder, form, fields, field=14):
    """Bit positions of a 32-bit immediate field, by composing one bit at a time."""
    base = list(fields)
    base[field] = 0
    zero = decoder.C.compose(form, base)
    if not zero:
        raise ValueError("relocated immediate does not compose")
    bits = []
    for k in range(32):
        trial = list(base)
        trial[field] = 1 << k
        one = decoder.C.compose(form, trial)
        if not one or len(one) != len(zero):
            raise ValueError("relocated immediate does not compose")
        diff = int.from_bytes(one, "little") ^ int.from_bytes(zero, "little")
        if diff.bit_count() != 1:
            raise ValueError("relocated immediate is not one bit per bit")
        bits.append(diff.bit_length() - 1)
    if len(set(bits)) != 32:
        raise ValueError("relocated immediate bits overlap")
    return bits


def layout(chip, text, names, relocs, mesa, linked):
    """Return (code, entry, function offsets, patches).

    code is the constant program as compiled, then the body relocate.move()
    builds: main and what follows it, then the blocks that preceded main.
    Function offsets count from main. A patch is (instruction offset, half,
    function index, bits): half is 1 for the high half of an address, 0 for a
    low one, and the offset counts from main, or from the start of the constant
    program with PROGRAM_PATCH in half. Apple compares a table entry with the
    functions' addresses there when every thread uses the same index."""
    arch = isa_of(chip)
    decoder, buckets = isa(mesa, arch)
    by_name = {v: k for k, v in names.items()}
    if "_agc.main" not in by_name or program_offset(by_name) not in (None, 0):
        raise ValueError("unexpected linked kernel symbols")
    program_end, entry = min(o for o in names if o > 0), by_name["_agc.main"]
    program = bytearray(text[:program_end])
    body = bytearray(move(text, program_end, entry, decoder, buckets, indirect=True))
    new = placement(len(text), program_end, entry)

    functions = []
    for name in linked:
        if f"_{name}" not in by_name:
            raise ValueError(f"linked function {name} was not compiled")
        functions.append(new(by_name[f"_{name}"]))
    if len(functions) > MAX_FUNCTIONS:
        raise ValueError("too many linked functions")
    entries = {by_name[f"_{n}"]: i for i, n in enumerate(linked)}

    patches = []
    decoded = {(part, pc): (form, name, size, fields)
               for part, code in ((PROGRAM_PATCH, program), (0, body))
               for pc, form, name, size, fields in instructions(bytes(code), decoder, buckets)}
    for at, kind in relocs:
        if kind not in (RELOC_LO, RELOC_HI):
            raise ValueError(f"unsupported relocation type {kind}")
        part, where = (PROGRAM_PATCH, at) if at < program_end else (0, new(at))
        if (part, where) not in decoded or decoded[part, where][1] != "ldimm":
            raise ValueError("relocation outside an ldimm")
        form, _, size, fields = decoded[part, where]
        bits = imm_bits(decoder, form, fields)
        if kind == RELOC_LO:
            if fields[14] not in entries:
                raise ValueError("relocation to something other than a linked function")
            index = entries[fields[14]]
            value = functions[index]
        else:
            if fields[14]:
                raise ValueError("high relocation with an addend")
            index, value = 0xFF, 0
        fields = list(fields)
        fields[14] = value
        encoded = decoder.C.compose(form, fields)
        if not encoded or len(encoded) != size:
            raise ValueError("cannot re-encode a relocated immediate")
        (program if part else body)[where:where + size] = encoded
        patches.append((where, part | (kind == RELOC_HI), index, bits))
    if len(patches) > MAX_PATCHES:
        raise ValueError("too many relocations")

    # move() checked every transfer; patched ldimms keep their size.
    return bytes(program + body), program_end, functions, sorted(patches)


def program_patches(patches):
    """Whether any patch lies in the constant program (accept token CP)."""
    return any(half & PROGRAM_PATCH for _, half, _, _ in patches)


def indirect_stack(obj, text, names, linked, decoder, buckets, metadata):
    """Bytes of stack per thread the launch needs beyond what `metadata`, the
    entry's own GPU_METADATA, says, when main calls through a table.

    Apple counts the stack of the functions main calls directly in main's
    field 14 and leaves out the ones it calls through a table, which its
    runtime adds from their own blobs (`_<name>@md`: field 14 is a function's
    stack with everything it calls, field 41 its own frame of that, field 0
    its registers). A function that runs without its stack would write over
    memory of others."""
    from compute import value
    ends = sorted(names)[1:] + [len(text)]
    callers = {names[start] for start, end in zip(sorted(names), ends)
               for _, _, name, _, _ in instructions(text[start:end], decoder, buckets) if name == "cndcall"}
    if not callers:
        return 0
    found, (symoff, nsyms, stroff, _) = sections(obj)
    base, size, pos, _, _, index = found.get(("__GPU_METADATA", "__helpers"), (0,) * 6)
    blobs = {}
    for i in range(nsyms):
        name, _, section, _, address = unpack_from("<IBBHQ", obj, symoff + 16 * i)
        if section == index and base <= address < base + size:
            blobs[obj[stroff + name:obj.index(b"\0", stroff + name)].decode()] = pos + address - base
    stack, main = 0, Table(metadata).table(0)
    for name in linked:
        if f"_{name}@md" not in blobs:
            raise ValueError(f"linked function {name} without metadata")
        own = Table(obj[blobs[f"_{name}@md"]:pos + size]).table(0)
        if value(own, 0) > value(main, 0) or value(own, 37) or value(own, 38):
            raise ValueError(f"linked function {name} needs more than its caller's launch has")
        stack = max(stack, value(own, 14))
    if stack and callers != {"_agc.main"}:
        raise ValueError("a function that calls through a table beside linked functions with a stack")
    return stack


def called_tables(tables, words):
    """The tables a kernel can call through: those whose word is in its pointer
    table. Apple leaves out the word of a table it folded: the one linked
    function inlined or called directly, or a table no call uses. Nothing else
    can name such a table, so the dispatch need not carry it. A kernel with no
    table word left keeps its first table, which the recipe needs one of
    (folded_context)."""
    return [t for t in tables if t in words] or tables[:1]


def folded_context(plan_context, buffers, tables, table_start, reads, patches, instructions_used):
    """Every table folded into main: no indirect call, no function address and
    no read of any context word, so a table's contents cannot matter.
    Reflection and the caller still need a table. ISF1 can use the unused
    source 46 context word for its zero index when Apple eliminated the table
    argument's own word."""
    if len(tables) != 1 or tables[0] in buffers or patches or "cndcall" in instructions_used:
        raise ValueError("missing function table index word without a folded call")
    for _, source, offset in plan_context:
        first = table_start + offset // 2
        if not reads.isdisjoint(range(first, first + 4)):
            raise ValueError(f"folded kernel reads context slot {source:#x}")
    return folded_slots(plan_context, buffers.values())


def folded_slots(plan_context, buffer_offsets):
    # Use only the context slots declared by this object. Never extend the
    # pointer table or overwrite an ordinary buffer.
    result = []
    for source in (DIRECTORY, TABLE_SLOTS[0]):
        offsets = [o for kind, s, o in plan_context if kind == USER and s == source]
        if len(offsets) != 1 or offsets[0] % 8 or offsets[0] in buffer_offsets:
            raise ValueError("missing or aliased folded function table slot")
        result.append((source, offsets[0], 0))
    if result[0][1] != DIRECTORY_AT or result[1][1] == DIRECTORY_AT:
        raise ValueError("unexpected folded function table directory")
    return result


def context(plan_context, buffers, tables, table_start, reads, indexed, main_reads):
    """ISF1 pointers: (DIRECTORY, 56, 0) and (TABLE_SLOTS[k], table k's buffer
    word, 0), after proving every other context word unread.

    plan_context: (kind, source, byte offset) of the context words; buffers:
    {Metal buffer index: byte offset of its word}; tables ascending; reads,
    indexed (indexed_words) and main_reads in uniform halves."""
    if not tables:
        raise ValueError("linked functions without a visible function table")
    if len(tables) > len(TABLE_SLOTS):
        raise ValueError("more visible function tables than known slots")

    def word(offset):
        start = table_start + offset // 2
        return start, set(range(start, start + 4))

    pointers = []
    for kind, source, offset in plan_context:
        start, halves = word(offset)
        if kind == USER and source == DIRECTORY and offset == DIRECTORY_AT:
            if not halves & reads or start in indexed or halves & main_reads:
                raise ValueError("unexpected use of the function table directory")
            pointers.append((DIRECTORY, offset, 0))
        elif halves & reads:
            raise ValueError(f"kernel reads context slot {source:#x}")
    if not pointers:
        raise ValueError("missing function table directory")
    for k, t in enumerate(tables):
        if t not in buffers:
            raise ValueError("missing function table index word")
        start, halves = word(buffers[t])
        if start not in indexed or halves & main_reads:
            raise ValueError("function table word is not only an index")
        pointers.append((TABLE_SLOTS[k], buffers[t], 0))
    return pointers


def encode(tables, functions, patches):
    """The ISF1 trailer of an ISC1 recipe. Keep in sync with isim_decode_functions."""
    blob = bytearray(pack("<4sBBH", b"ISF1", len(tables), len(patches), len(functions)))
    blob += bytes(tables)
    blob += pack(f"<{len(functions)}I", *functions)
    for at, high, index, bits in patches:
        blob += pack("<IBB", at, high, index) + bytes(bits)
    return bytes(blob)


# A fragment's pointer table (render function_tables.md): the directory at
# relative half 8, then one context slot per 4 halves from half 12, given in
# ascending Metal buffer index order to the table and to every buffer the
# constant program reaches through the context instead of its own slot.
RENDER_MAX_POINTERS = 32
RENDER_MAX_FUNCTIONS = 16
RENDER_MAX_PATCHES = 32
RENDER_MAX_BITS = 4
ZERO = 255
FUNCTIONS_VERSION = 1


def render_layout(chip, text, names, relocs, mesa, linked):
    """(image, functions, patches) of a fragment with linked functions.

    The image is the constant program, then main and what follows it, then the
    functions Apple put before main (relocate.move(); it does so from five
    functions on). Offsets count from its start, and each low relocation holds
    its function's offset, as Apple left it where nothing moved."""
    arch = isa_of(chip)
    decoder, buckets = isa(mesa, arch)
    by_name = {v: k for k, v in names.items()}
    if "_agc.main" not in by_name or program_offset(by_name) != 0:
        raise ValueError("unexpected linked fragment symbols")
    program_end, entry = min(o for o in names if o > 0), by_name["_agc.main"]
    body = move(text, program_end, entry, decoder, buckets, indirect=True)
    image = bytearray(text[:program_end] + body)
    placed = placement(len(text), program_end, entry)

    def new(offset):
        return offset if offset < program_end else program_end + placed(offset)

    functions = []
    for name in linked:
        if f"_{name}" not in by_name or by_name[f"_{name}"] < program_end:
            raise ValueError(f"linked function {name} was not compiled")
        functions.append(new(by_name[f"_{name}"]))
    if len(functions) > RENDER_MAX_FUNCTIONS:
        raise ValueError("too many linked functions")
    entries = {by_name[f"_{name}"]: i for i, name in enumerate(linked)}
    decoded = {}
    for start, code in ((0, image[:program_end]), (program_end, body)):
        for pc, form, name, size, fields in instructions(bytes(code), decoder, buckets):
            decoded[start + pc] = (form, name, size, fields)
    patches = []
    for at, kind in relocs:
        if kind not in (RELOC_LO, RELOC_HI):
            raise ValueError(f"unsupported relocation type {kind}")
        where = new(at)
        if where not in decoded or decoded[where][1] != "ldimm":
            raise ValueError("relocation outside an ldimm")
        form, _, size, fields = decoded[where]
        if kind == RELOC_LO:
            if fields[14] not in entries:
                raise ValueError("relocation to something other than a linked function")
            index = entries[fields[14]]
            fields = list(fields)
            fields[14] = functions[index]
            encoded = decoder.C.compose(form, fields)
            if not encoded or len(encoded) != size:
                raise ValueError("cannot re-encode a relocated immediate")
            image[where:where + size] = encoded
        elif fields[14]:
            raise ValueError("high relocation with an addend")
        else:
            index = ZERO
        patches.append((where, kind == RELOC_HI, index, imm_bits(decoder, form, fields)))
    if len(patches) > RENDER_MAX_PATCHES:
        raise ValueError("too many relocations")
    return bytes(image), functions, sorted(patches)


# `ldimm r0, #0x400` in the 8 bytes Apple's relocated immediates take.
LDIMM = bytes.fromhex("0c80020010000000")


def address_carrier(image, functions, decoder, buckets):
    """(image, patches) of a fragment whose code names no function address: it
    calls through the table alone (six functions) or not at all (one, inlined).
    Record FUNCTIONS takes one patch at least, so an `ldimm` that nothing
    reaches follows the last instruction and carries the first function's
    address."""
    (_, form, name, size, fields), = instructions(LDIMM, decoder, buckets)
    fields = list(fields)
    fields[14] = functions[0]
    encoded = decoder.C.compose(form, fields)
    if name != "ldimm" or not encoded or len(encoded) != size:
        raise ValueError("cannot encode a function address")
    image += b"\x06\x00" * (-len(image) % 64 // 2)
    return image + bytes(encoded), [(len(image), False, 0, imm_bits(decoder, form, fields))]


# Audited instructions that do not write the register field 2 names.
NO_RESULT = frozenset("""
    b bn bl cndst cndend cndcall cndret cndlt cndcf cndef end nop barrier stop stdev lstcol pixwait pixrel
""".split())


def own_directories(program, decoder, buckets, operands, tps, words):
    """The constant program of a fragment with several tables, reading each
    table's pointer through the table's own word.

    Apple adds 8 times the table's word to the directory's address and loads
    the pointer from there. A record has buffer addresses and zeroes for the
    words, not a directory shared by the tables. So the directory word reads
    zero, the table's word is its buffer's address, whose word 0 holds the
    pointer (render_context), and the shift by 3 goes: `sll` by 0, without
    the bits `sllu` carries from the low word into the high one. Each step from
    the words to the load is followed register by register; anything else that
    reads one of these values refuses the fragment.

    words: {first uniform half: True for a table's word, False for the
    directory's}."""
    out, held, loaded = bytearray(program), {}, set()

    def value(at, width):
        return tuple(held.get(at + 2 * i) for i in range(width))

    for pc, form, name, size, f in instructions(program, decoder, buckets):
        kinds, deposited = operands[form]
        a, b = value(f[16], 2), value(f[31], 2)
        result, new = None, None
        if name == "rld" and f[23] == RLD_STACK[1] and f[24] == 2:
            half = tps[f[RLD_STACK[2]]]
            if half & ~3 in words and half % 2 == 0:
                result = (("word", half & ~3, half % 4 // 2),)
        elif name == "sllu" and f[23] == f[24] == 2 and f[38] == 1 and f[30] == 3 and a[0] and a[0][::2] == ("word", 0):
            result = (("carry", a[0][1]),)
        elif name == "sll" and f[23] == f[24] == 2 and f[38] == 1 and f[30] == 3 and a[0] and a[0][0] == "word":
            _, word, high = a[0]
            carry = value(f[45], 1)[0] if f[52] == 2 else None
            if (carry == ("carry", word)) if high else (f[52] == 1 and not f[45]):
                new = list(f)
                new[30] = new[45] = new[56] = 0
                new[52] = 1
                result = (("byte", word, high),)
        elif name in ("iadd", "iadd64") and f[23] == f[38] == 2 and f[24] == f[39] == f[10] == 3:
            for x, y in ((a, b), (b, a)):
                if x[0] and y[0] and y[0][0] == "byte" and words[y[0][1]] and not words[x[0][1]]:
                    word, directory = y[0][1], x[0][1]
                    if (x == (("word", directory, 0), ("word", directory, 1))
                            and y == (("byte", word, 0), ("byte", word, 1))):
                        result = (("entry", word), ("entry", word))
        elif name == "lddev" and f[38] == 2 and f[39] == 3 and b[0] and b == (("entry", b[0][1]),) * 2:
            if f[73] != 3 or f[76] or f[23] != 1 or f[16] or f[15]:
                raise ValueError("unexpected function table pointer load")
            loaded.add(b[0][1])
            result = (None, None)
        if result is None:
            for k in kinds:
                if (k > 9 or k == 9 and name in NO_RESULT) and f[k] == 2 and k - 7 in deposited \
                        and any(value(f[k - 7] & ~1, HALVES.get(f[k + 1], 4) + 1 >> 1)):
                    raise ValueError(f"unexpected use of a function table word in {name} at {pc:#x}")
        # What the instruction writes no longer holds a tracked value. Only the
        # instructions of the pattern write a known number of registers.
        if f[9] == 2 and name in ("rld", "sll", "sllu", "iadd", "iadd64", "ldimm", "copy", "lddev"):
            count = f[73] + 1 if name == "lddev" else HALVES.get(f[10], 4)
            for i in range(f[2] & ~1, f[2] + count, 2):
                held.pop(i, None)
        elif f[9] == 2 or f[9] == 4:
            held.clear()
        for i, v in enumerate(result or ()):
            if v:
                held[f[2] + 2 * i] = v
        if new:
            encoded = decoder.C.compose(form, new)
            if not encoded or len(encoded) != size:
                raise ValueError("cannot re-encode a function table index")
            out[pc:pc + size] = encoded
    if loaded != {w for w, table in words.items() if table}:
        raise ValueError("function table word is not only an index")
    return bytes(out)


def render_context(entries, table_start, tables, reads, indexed, main_reads):
    """(bindings, words): one binding per pointer-table word, a Metal buffer
    index or ZERO, and the words own_directories() needs ({} when it has
    nothing to do).

    entries: (kind, source, relative half) of the GPU_METADATA pointer table.
    A table's buffer holds its own address + 8 - 256 in word 0 and entry i at
    byte 8 + 8 i, so word 0 is what Apple's directory would hold for it. With
    one table the directory word takes the table's buffer and the table's own
    word reads ZERO (index 0). With several the directory word reads ZERO and
    each table's word takes its buffer. A table without a word was folded
    (called_tables); with none left nothing may read the directory. The
    viewport depth ranges take DEPTH_RANGE where the fragment reads them: one
    that stores to a buffer does its own depth test. Refuses a read of any
    other context word."""
    from dynamic import DEPTH_RANGE
    from recipes import DEPTH_RANGE_SLOT
    if not tables:
        raise ValueError("linked functions without a visible function table")
    if any(rel % 4 for _, _, rel in entries) or len({rel for _, _, rel in entries}) != len(entries):
        raise ValueError("invalid pointer table entry")
    count = max(rel for _, _, rel in entries) // 4 + 1
    if count > RENDER_MAX_POINTERS:
        raise ValueError("pointer table too large")
    called = {s for k, s, _ in entries if k == USER and s in tables}
    binding = [ZERO] * count
    directory, words = False, {}
    for kind, source, rel in entries:
        start = table_start + rel
        halves = set(range(start, start + 4))
        if kind == USER and source < 31:
            if source in tables:
                if start not in indexed or halves & main_reads:
                    raise ValueError("function table word is not only an index")
                words[start] = True
            if source not in tables or len(called) > 1:
                binding[rel // 4] = source
        elif kind == USER and source == FRAGMENT_DIRECTORY and 2 * rel == DIRECTORY_AT and called:
            if not halves & reads or start in indexed or halves & main_reads:
                raise ValueError("unexpected use of the function table directory")
            if len(called) == 1:
                binding[rel // 4], = called
            words[start], directory = False, True
        elif kind == USER and source == DEPTH_RANGE_SLOT and halves & reads:
            if start in indexed:
                raise ValueError("unexpected use of the viewport depth ranges")
            binding[rel // 4] = DEPTH_RANGE
        elif halves & reads:
            raise ValueError(f"fragment reads context slot {source:#x}")
    if called and not directory:
        raise ValueError("missing fragment function table context")
    return binding, words if len(called) > 1 else {}


def render_record(stage, ptr_base, bindings, functions, patches, live_high=0):
    """Payload of ISR2 record FUNCTIONS (ISR2.md). bindings are private
    binding indices or ZERO; function and patch offsets count from the start
    of the stage image. Keep in sync with isim_decode_functions_record."""
    bitmaps = []
    for _, _, _, bits in patches:
        if bits not in bitmaps:
            bitmaps.append(bits)
    if (len(bindings) > RENDER_MAX_POINTERS or len(functions) > RENDER_MAX_FUNCTIONS
            or len(patches) > RENDER_MAX_PATCHES or len(bitmaps) > RENDER_MAX_BITS
            or not 0 <= ptr_base < 512 or ptr_base % 2):
        raise ValueError("invalid function table record")
    if not 0 <= live_high < 1 << 64:
        raise ValueError("invalid function table record")
    blob = bytearray(pack("<BBHQB", FUNCTIONS_VERSION, stage, ptr_base, live_high, len(bindings)))
    blob += bytes(bindings)
    blob += bytes([len(functions)]) + pack(f"<{len(functions)}I", *functions)
    blob += bytes([len(bitmaps)]) + b"".join(bytes(b) for b in bitmaps)
    blob += bytes([len(patches)])
    for at, high, index, bits in patches:
        blob += pack("<IBBB", at, high, index, bitmaps.index(bits))
    return bytes(blob)
