"""[[primitive_culled]] as degenerate triangles: a mesh function's AIR rewritten before Apple compiles it.

On G15S, G16G and G17P the hardware draws the primitives a mesh program marks culled exactly as it draws the others
(mesh.py CULL_FIELDS, mesh_tess.md). So the worker takes the cull out of the program instead: rewrite() changes the
mesh function so that each primitive whose ``[[primitive_culled]]`` member is true ends with all three of its indices
equal to the first one the function wrote for it (0 when it wrote none, a vertex every mesh has). A zero-area
triangle covers no sample, so it draws nothing, as a culled primitive draws nothing; its per-primitive data is never
read. The compiled program then has no cull fields and imports as a plain
MSH1 mesh.

The function, in Metal terms, becomes:

    threadgroup uchar culled[NP + 1];         // a flag per primitive, then a slot for out-of-range writes
    threadgroup index_t written[NP * 3 + 1];  // each index written, then a slot for out-of-range writes
    for (uint p = tid; p < NP; p += tpg) { culled[p] = 0; written[3 * p] = written[3 * p + 1] = written[3 * p + 2] = 0; }
    threadgroup_barrier(mem_threadgroup);     // all clear before any thread writes
    ... the function, where m.set_primitive(p, P) stores P.culled to culled[p] instead of to the mesh, and each
        m.set_index(i, v) also stores v to written[i] ...
    threadgroup_barrier(mem_threadgroup);     // at its every return: all flags and indices written
    for (uint p = tid; p < NP; p += tpg)
        if (culled[p]) { index_t v = written[3 * p]; m.set_index(3 * p, v); m.set_index(3 * p + 1, v); m.set_index(3 * p + 2, v); }

NP is the mesh type's maximum primitive count. A flag past NP or an index past NP * 3 (out of range for the mesh, so
undefined in Metal) lands in the spare slot. The index writes of a culled primitive come after the function's own,
past a threadgroup barrier, so they win. The function gains [[thread_index_in_threadgroup]] and
[[threads_per_threadgroup]] arguments when it has none.

Only triangle meshes are rewritten: a point or a line has no zero-area form. Anything else the rewrite does not know
(the mesh reaching anything but an AIR mesh intrinsic, another index intrinsic, no index write, opaque pointers) is
refused, and the worker then refuses the function by name as before (mesh.py).

The AIR goes through Apple's own `metal` front end, which the toolchain ships beside metallib and applegpu-nt (and
the payload with it): as text out (``-S -emit-llvm -x ir``) and back to AIR (``-c -x ir``), both with LLVM passes off
and the module's own target triple (triple(), read from the bitcode here), so that the rewrite is the only change.
"""
import re
from struct import unpack_from

CULLED = "air.set_primitive_culled_mesh"
INDEX = "air.set_index_mesh"
BARRIER = "air.wg.barrier"
# The rewrite runs only for modules that name one of these: the cull intrinsic, or the primitive member's metadata.
MARKERS = (CULLED.encode(), b"air.primitive_culled")
# AIR mesh intrinsics a rewritten function may hand its mesh to (they write vertices, primitive data and the
# primitive count). Anything else that takes the mesh is refused, as is any index intrinsic but INDEX.
MESH_INTRINSICS = re.compile(r"air\.set_\w+_mesh(\.[\w.]+)?")
INDEX_LIKE = re.compile(r"air\.set_ind(ex|ices)_mesh")
TOPOLOGY_CORNERS = {"air.triangle": 3}
PREFIX = "cull."
FLAGS, INDICES = "@__mesh_culled_flags", "@__mesh_written_indices"
# threadgroup_barrier(mem_flags::mem_threadgroup), as the front end calls it.
BARRIER_CALL = f"tail call void @{BARRIER}(i32 2, i32 1)"
METADATA = re.compile(r"^(![\w.]+) = (distinct )?!\{(.*)\}$")
VALUE = re.compile(r"^(%[-\w.$]+|-?\d+|true|false)$")
LABEL = re.compile(r"^([-\w.$]+):")


def culls(air):
    """Whether an AIR module uses [[primitive_culled]] (the cull intrinsic or the member's metadata)."""
    return any(m in air for m in MARKERS)


class _Bits:
    def __init__(self, data):
        self.data, self.pos = data, 0

    def read(self, n):
        value = got = 0
        while got < n:
            if self.pos >> 3 >= len(self.data):
                raise ValueError("truncated bitcode")
            off = self.pos & 7
            take = min(8 - off, n - got)
            value |= ((self.data[self.pos >> 3] >> off) & ((1 << take) - 1)) << got
            got += take
            self.pos += take
        return value

    def vbr(self, n):
        value = shift = 0
        while True:
            piece = self.read(n)
            value |= (piece & ((1 << (n - 1)) - 1)) << shift
            if not piece >> (n - 1):
                return value
            shift += n - 1
            if shift > 64:
                raise ValueError("invalid bitcode")

    def align32(self):
        self.pos = (self.pos + 31) & ~31


def _abbrev(bits):
    ops = []
    for _ in range(bits.vbr(5)):
        if bits.read(1):
            ops.append(("literal", bits.vbr(8)))
            continue
        kind = bits.read(3)
        if kind in (1, 2):
            ops.append(("fixed" if kind == 1 else "vbr", bits.vbr(5)))
        elif kind in (3, 4, 5):
            ops.append(({3: "array", 4: "char6", 5: "blob"}[kind], 0))
        else:
            raise ValueError("invalid bitcode abbreviation")
    return ops


def _scalar(bits, op):
    kind, width = op
    if kind == "literal":
        return width
    if kind == "fixed":
        return bits.read(width)
    if kind == "vbr":
        return bits.vbr(width)
    if kind == "char6":
        return ord("abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789._"[bits.read(6)])
    raise ValueError("invalid bitcode abbreviation")


def _abbreviated(bits, ops):
    values, i = [], 0
    while i < len(ops):
        kind = ops[i][0]
        if kind == "array":
            if i + 2 != len(ops):
                raise ValueError("invalid bitcode abbreviation")
            values += [_scalar(bits, ops[i + 1]) for _ in range(bits.vbr(6))]
            break
        if kind == "blob":
            n = bits.vbr(6)
            bits.align32()
            values += list(bits.data[bits.pos >> 3:(bits.pos >> 3) + n])
            bits.pos += 8 * n
            bits.align32()
        else:
            values.append(_scalar(bits, ops[i]))
        i += 1
    return values


def triple(air):
    """The target triple of an AIR module: its bitcode's module triple record."""
    code = air
    if air[:4] == b"\xde\xc0\x17\x0b":
        if len(air) < 20:
            raise ValueError("invalid bitcode wrapper")
        offset, size = unpack_from("<II", air, 8)
        if offset + size > len(air):
            raise ValueError("truncated bitcode")
        code = air[offset:offset + size]
    if code[:4] != b"BC\xc0\xde":
        raise ValueError("not LLVM bitcode")
    bits = _Bits(code)
    bits.pos = 32
    while (bits.pos >> 3) < len(code):
        if bits.read(2) != 1:
            raise ValueError("unexpected top-level bitcode entry")
        block, width = bits.vbr(8), bits.vbr(4)
        bits.align32()
        words = bits.read(32)
        if block != 8:  # not the module block
            bits.pos += 32 * words
            if bits.pos > 8 * len(code):
                raise ValueError("truncated bitcode")
            continue
        abbrevs = []
        while True:
            entry = bits.read(width)
            if entry == 0:
                raise ValueError("module without a target triple")
            if entry == 1:
                bits.vbr(8)
                bits.vbr(4)
                bits.align32()
                skip = 32 * bits.read(32)  # read before pos is: += would add to the old position
                bits.pos += skip
                continue
            if entry == 2:
                abbrevs.append(_abbrev(bits))
                continue
            if entry == 3:
                record = bits.vbr(6)
                values = [bits.vbr(6) for _ in range(bits.vbr(6))]
            elif entry - 4 < len(abbrevs):
                record, *values = _abbreviated(bits, abbrevs[entry - 4])
            else:
                raise ValueError("bitcode abbreviation from a block info record")
            if record == 2:
                return bytes(values).decode("ascii")
    raise ValueError("bitcode without a module")


def _split(text):
    """The comma-separated items of IR text at bracket depth 0, outside quotes."""
    items, depth, quote, start = [], 0, False, 0
    for i, ch in enumerate(text):
        if ch == '"':
            quote = not quote
        elif quote:
            continue
        elif ch in "([{<":
            depth += 1
        elif ch in ")]}>":
            depth -= 1
        elif ch == "," and not depth:
            items.append(text[start:i].strip())
            start = i + 1
    if text[start:].strip():
        items.append(text[start:].strip())
    return items


def _closing(text, at):
    """The index of the bracket that closes the one at ``at``."""
    depth, quote = 0, False
    for i in range(at, len(text)):
        ch = text[i]
        if ch == '"':
            quote = not quote
        elif quote:
            continue
        elif ch in "([{<":
            depth += 1
        elif ch in ")]}>":
            depth -= 1
            if not depth:
                return i
    raise ValueError("unbalanced IR")


def _opening(text, at):
    """The index of the parenthesis that opens the one closing at ``at``."""
    depth = 0
    for i in range(at, -1, -1):
        if text[i] == ")":
            depth += 1
        elif text[i] == "(":
            depth -= 1
            if not depth:
                return i
    raise ValueError("unbalanced IR")


def _outside_quotes(line, pattern, repl):
    parts = line.split('"')
    parts[::2] = [re.sub(pattern, repl, p) for p in parts[::2]]
    return '"'.join(parts)


def _call(line, callee):
    """The arguments of a void call statement to ``callee``, or None if ``line`` is not one."""
    m = re.match(r"^\s*(?:(?:tail|notail|musttail) )?call void @" + re.escape(callee) + r"\(", line)
    if not m:
        return None
    end = _closing(line, m.end() - 1)
    if not re.fullmatch(r"\s*(#\d+)?\s*(,\s*!.*)?", line[end + 1:]):
        raise ValueError(f"unexpected call to {callee}")
    return _split(line[m.end():end])


def _value(arg):
    value = arg.split()[-1] if arg.split() else ""
    if not VALUE.match(value):
        raise ValueError("unsupported operand of a mesh intrinsic")
    return value


def _uses(line, value):
    return re.search(re.escape(value) + r"(?![-\w.$])", line.split(";")[0]) is not None


def rewrite(text, name):
    """The AIR text of a module with mesh function ``name``'s [[primitive_culled]] turned into degenerate triangles
    (module docstring). ValueError for a module this rewrite does not cover."""
    lines = text.split("\n")
    head = re.compile(r"^define (.*)@(" + re.escape(name) + r'|"' + re.escape(name) + r'")\(')
    starts = [i for i, line in enumerate(lines) if head.match(line)]
    if len(starts) != 1:
        raise ValueError("mesh function not found in its module")
    start = starts[0]
    define = lines[start]
    if not re.match(r"^define (\w+ )*void @", define):
        raise ValueError("mesh function does not return void")
    open_at = head.match(define).end() - 1
    close_at = _closing(define, open_at)
    attrs_at = re.search(r"#(\d+)((?: ![\w.]+ ![\w.]+)*) \{$", define)
    if not attrs_at or "(" in define[close_at + 1:attrs_at.start()]:
        raise ValueError("mesh function without its attribute group")
    end = next((i for i in range(start, len(lines)) if lines[i] == "}"), None)
    if end is None:
        raise ValueError("unterminated mesh function")
    if (any(re.search(r"%cull\.|^cull\.", line) for line in lines[start:end]) or FLAGS in text
            or INDICES in text):
        raise ValueError("names the rewrite uses are taken")
    for line in lines[:start] + lines[end + 1:]:
        if re.search(r"call [^@]*@(" + re.escape(CULLED) + "|" + re.escape(INDEX) + r")\(", line):
            raise ValueError("mesh intrinsics outside the mesh function")

    # Numbered values and blocks become named ones, so blocks can go before the entry block.
    numbered = re.compile(r"%(\d+)\b")
    params = _split(define[open_at + 1:close_at])
    unnamed = sum(bool(re.fullmatch(r"%\d+", p.split()[-1])) for p in params)
    params = [_outside_quotes(p, numbered, rf"%{PREFIX}v\1") for p in params]
    body = [_outside_quotes(line, numbered, rf"%{PREFIX}v\1") for line in lines[start + 1:end]]
    body = [re.sub(r"^(\d+):", rf"{PREFIX}v\1:", line) for line in body]
    if body and LABEL.match(body[0]):
        entry_label = LABEL.match(body[0])[1]
    else:
        entry_label = f"{PREFIX}v{unnamed}"
        body.insert(0, f"{entry_label}:")

    # Metadata: the function's air.mesh entry, its argument list and the mesh type.
    meta = {}
    for i, line in enumerate(lines):
        m = METADATA.match(line)
        if m:
            meta[m[1]] = (i, _split(m[3]))
    numbers = [int(k[1:]) for k in meta if k[1:].isdigit()]
    next_node = max(numbers, default=-1) + 1
    roots = [r for r in meta.get("!air.mesh", (None, []))[1]
             if r in meta and meta[r][1] and meta[r][1][0].split()[-1] in (f"@{name}", f'@"{name}"')]
    if len(roots) != 1:
        raise ValueError("mesh function without its air.mesh metadata")
    arg_lists = [op for op in meta[roots[0]][1][1:] if op in meta and meta[op][1]
                 and all(a in meta and meta[a][1] and meta[a][1][0].startswith("i32 ") for a in meta[op][1])]
    if len(arg_lists) != 1:
        raise ValueError("mesh function without its argument metadata")
    arg_list = arg_lists[0]
    args = {}
    for a in meta[arg_list][1]:
        ops = meta[a][1]
        if len(ops) < 2:
            raise ValueError("unexpected argument metadata")
        args.setdefault(ops[1], []).append((int(ops[0].split()[1]), ops))
    for attr in ("air.mesh", "air.thread_index_in_threadgroup", "air.threads_per_threadgroup"):
        if len(args.get(f'!"{attr}"', ())) > 1:
            raise ValueError(f"more than one {attr} argument")
    if '!"air.mesh"' not in args:
        raise ValueError("mesh function without a mesh argument")
    (mesh_index, mesh_ops), = args['!"air.mesh"']
    info = meta.get(mesh_ops[2], (None, []))[1] if len(mesh_ops) > 2 else []
    if len(info) != 6 or info[0] != '!"air.mesh_type_info"':
        raise ValueError("unexpected mesh type metadata")
    topology = info[5].strip('!"')
    if topology not in TOPOLOGY_CORNERS:
        raise ValueError(f"[[primitive_culled]] with {topology.removeprefix('air.')} topology has no zero-area form")
    corners = TOPOLOGY_CORNERS[topology]
    primitives = int(info[4].split()[1])
    if not 1 <= primitives <= 256:
        raise ValueError("unexpected mesh primitive count")
    if info[2] not in meta:
        raise ValueError("unexpected mesh primitive metadata")
    members = meta[info[2]][1]
    kept = [m for m in members if not (m in meta and meta[m][1] and meta[m][1][0] == '!"air.primitive_culled"')]
    if len(kept) == len(members):
        raise ValueError("no [[primitive_culled]] member")

    def param(index):
        if not 0 <= index < len(params):
            raise ValueError("mesh argument metadata past the parameters")
        return params[index]

    mesh_param = param(mesh_index)
    if mesh_param.startswith("ptr"):
        raise ValueError("opaque-pointer AIR is not rewritten")
    mesh = mesh_param.split()[-1]
    mesh_type = re.sub(r"\s+(nocapture|noundef|readonly|readnone|writeonly|nonnull)\b", "",
                       mesh_param.rsplit(None, 1)[0])

    # The builtin arguments: an existing one's value (a ushort one widened), else a new argument.
    new_nodes, new_types, prologue = [], [], []

    def builtin(attr, short):
        """The argument's value as i32: its first component (x) when it is a vector, widened from ushort."""
        nonlocal next_node
        if f'!"{attr}"' in args:
            p = param(args[f'!"{attr}"'][0][0])
            value = p.split()[-1]
            m = re.match(r"^(?:<(\d) x (i16|i32)>|(i16|i32)) ", p)
            if not m:
                raise ValueError(f"unsupported {attr} type")
            if m[1]:
                prologue.append(f"  %{PREFIX}{short}.x = extractelement <{m[1]} x {m[2]}> {value}, i32 0")
                value = f"%{PREFIX}{short}.x"
            if (m[2] or m[3]) == "i16":
                prologue.append(f"  %{PREFIX}{short} = zext i16 {value} to i32")
                value = f"%{PREFIX}{short}"
            return value
        node = f"!{next_node}"
        next_node += 1
        new_nodes.append(f'{node} = !{{i32 {len(params)}, !"{attr}", !"air.arg_type_name", !"uint", '
                         f'!"air.arg_name", !"__{short}"}}')
        meta[arg_list][1].append(node)
        params.append(f"i32 noundef %{PREFIX}{short}")
        new_types.append("i32")
        return f"%{PREFIX}{short}"

    tid = builtin("air.thread_index_in_threadgroup", "tid")
    tpg = builtin("air.threads_per_threadgroup", "tpg")

    # The entry block keeps its allocas only in the new entry block.
    allocas, i = [], 1
    while i < len(body) and body[i].strip() and not LABEL.match(body[i]):
        if re.match(r"^\s*%[-\w.$]+ = alloca ", body[i]):
            allocas.append(body.pop(i))
        else:
            i += 1

    def slot(array, elem, length, at, n):
        """Lines computing %cull.<n>.ptr, the address of element ``at`` of ``array`` (its last when out of range)."""
        arr = f"[{length + 1} x {elem}]"
        return [f"  %{PREFIX}{n}.in = icmp ult i32 {at}, {length}",
                f"  %{PREFIX}{n}.at = select i1 %{PREFIX}{n}.in, i32 {at}, i32 {length}",
                f"  %{PREFIX}{n}.ptr = getelementptr inbounds {arr}, {arr} addrspace(3)* {array}, i32 0, "
                f"i32 %{PREFIX}{n}.at"]

    index_type, index_group = None, None
    out, n = [], 0
    for line in body:
        culled, index = _call(line, CULLED), _call(line, INDEX)
        if culled is not None:
            if len(culled) != 3 or _value(culled[0]) != mesh or not culled[2].startswith("i1 "):
                raise ValueError("unexpected primitive_culled intrinsic")
            out += slot(FLAGS, "i8", primitives, _value(culled[1]), n)
            out += [f"  %{PREFIX}{n}.val = zext i1 {_value(culled[2])} to i8",
                    f"  store i8 %{PREFIX}{n}.val, i8 addrspace(3)* %{PREFIX}{n}.ptr, align 1"]
            n += 1
            continue
        if index is not None:
            if len(index) != 3 or _value(index[0]) != mesh:
                raise ValueError("unexpected index intrinsic")
            ty = index[2].split()[0]
            group = re.search(r"\)\s*#(\d+)", line[line.index(INDEX):])
            if ty not in ("i8", "i16") or index_type not in (None, ty) or not group:
                raise ValueError("unexpected mesh index type")
            index_type, index_group = ty, group[1]
            out += slot(INDICES, ty, primitives * corners, _value(index[1]), n)
            out += [f"  store {ty} {_value(index[2])}, {ty} addrspace(3)* %{PREFIX}{n}.ptr, align 1", line]
            n += 1
            continue
        if re.match(r"^\s*ret void\b", line):
            out.append(f"  br label %{PREFIX}exit")
            continue
        if re.match(r"^\s*ret\b", line):
            raise ValueError("unexpected return")
        callees = re.findall(r"call [^@]*@([-\w.$]+)\(", line)
        if any(INDEX_LIKE.match(c) for c in callees):
            raise ValueError("unexpected index intrinsic")
        if _uses(line, mesh) and (not callees or not all(MESH_INTRINSICS.fullmatch(c) for c in callees)):
            raise ValueError("the mesh reaches something other than an AIR mesh intrinsic")
        out.append(line)
    if index_type is None:
        raise ValueError("mesh function without an index write")

    # Attribute groups: the function becomes convergent (it has barriers now); the barrier gets a declaration.
    groups = {int(m[1]): m[2] for m in (re.match(r"^attributes #(\d+) = \{ (.*) \}$", l) for l in lines) if m}
    new_groups = []

    def group(attrs):
        for k, v in list(groups.items()) + new_groups:
            if v == attrs:
                return k
        number = max([*groups, *(k for k, _ in new_groups)], default=-1) + 1
        new_groups.append((number, attrs))
        return number

    old = groups.get(int(attrs_at[1]))
    if old is None:
        raise ValueError("mesh function without its attribute group")
    fn_group = group(old if re.search(r"(^| )convergent( |$)", old) else "convergent " + old)
    barrier = f"  {BARRIER_CALL} #{group('convergent nounwind willreturn')}"
    declares = []
    if not re.search(r"^declare void @" + re.escape(BARRIER) + r"\(", text, re.M):
        declares.append(f"declare void @{BARRIER}(i32, i32) local_unnamed_addr "
                        f"#{group('convergent mustprogress nounwind willreturn')}")

    flags = f"[{primitives + 1} x i8]"
    indices = f"[{primitives * corners + 1} x {index_type}]"
    entry = [f"{PREFIX}entry:", *allocas, *prologue,
             f"  br label %{PREFIX}clear",
             f"{PREFIX}clear:",
             f"  %{PREFIX}c = phi i32 [ {tid}, %{PREFIX}entry ], [ %{PREFIX}c.next, %{PREFIX}clear.body ]",
             f"  %{PREFIX}c.more = icmp ult i32 %{PREFIX}c, {primitives}",
             f"  br i1 %{PREFIX}c.more, label %{PREFIX}clear.body, label %{PREFIX}start",
             f"{PREFIX}clear.body:",
             f"  %{PREFIX}c.ptr = getelementptr inbounds {flags}, {flags} addrspace(3)* {FLAGS}, i32 0, i32 %{PREFIX}c",
             f"  store i8 0, i8 addrspace(3)* %{PREFIX}c.ptr, align 1",
             f"  %{PREFIX}c.i0 = mul nuw nsw i32 %{PREFIX}c, {corners}"]
    for k in range(corners):
        if k:
            entry.append(f"  %{PREFIX}c.i{k} = add nuw nsw i32 %{PREFIX}c.i0, {k}")
        entry += [f"  %{PREFIX}c.w{k} = getelementptr inbounds {indices}, {indices} addrspace(3)* {INDICES}, i32 0, "
                  f"i32 %{PREFIX}c.i{k}",
                  f"  store {index_type} 0, {index_type} addrspace(3)* %{PREFIX}c.w{k}, align 1"]
    entry += [f"  %{PREFIX}c.next = add i32 %{PREFIX}c, {tpg}",
              f"  br label %{PREFIX}clear",
              f"{PREFIX}start:",
              barrier,
              f"  br label %{entry_label}",
              ""]
    exit_ = ["",
             f"{PREFIX}exit:",
             barrier,
             f"  br label %{PREFIX}loop",
             f"{PREFIX}loop:",
             f"  %{PREFIX}p = phi i32 [ {tid}, %{PREFIX}exit ], [ %{PREFIX}p.next, %{PREFIX}next ]",
             f"  %{PREFIX}p.more = icmp ult i32 %{PREFIX}p, {primitives}",
             f"  br i1 %{PREFIX}p.more, label %{PREFIX}check, label %{PREFIX}done",
             f"{PREFIX}check:",
             f"  %{PREFIX}f.ptr = getelementptr inbounds {flags}, {flags} addrspace(3)* {FLAGS}, i32 0, i32 %{PREFIX}p",
             f"  %{PREFIX}f = load i8, i8 addrspace(3)* %{PREFIX}f.ptr, align 1",
             f"  %{PREFIX}f.set = icmp ne i8 %{PREFIX}f, 0",
             f"  br i1 %{PREFIX}f.set, label %{PREFIX}fix, label %{PREFIX}next",
             f"{PREFIX}fix:",
             f"  %{PREFIX}i0 = mul nuw nsw i32 %{PREFIX}p, {corners}",
             f"  %{PREFIX}v.ptr = getelementptr inbounds {indices}, {indices} addrspace(3)* {INDICES}, i32 0, "
             f"i32 %{PREFIX}i0",
             f"  %{PREFIX}v = load {index_type}, {index_type} addrspace(3)* %{PREFIX}v.ptr, align 1"]
    for k in range(corners):
        if k:
            exit_.append(f"  %{PREFIX}i{k} = add nuw nsw i32 %{PREFIX}i0, {k}")
        exit_ += [f"  tail call void @{INDEX}({mesh_type} nocapture {mesh}, i32 %{PREFIX}i{k}, "
                  f"{index_type} %{PREFIX}v) #{index_group}"]
    exit_ += [f"  br label %{PREFIX}next",
              f"{PREFIX}next:",
              f"  %{PREFIX}p.next = add i32 %{PREFIX}p, {tpg}",
              f"  br label %{PREFIX}loop",
              f"{PREFIX}done:",
              "  ret void"]

    # Metadata: the primitive member list loses [[primitive_culled]]; the argument list and every reference to the
    # function's type take any added arguments.
    edits = {meta[info[2]][0]: re.sub(r"!\{.*\}$", "!{" + ", ".join(kept) + "}", lines[meta[info[2]][0]]),
             meta[arg_list][0]: re.sub(r"!\{.*\}$", "!{" + ", ".join(meta[arg_list][1]) + "}",
                                       lines[meta[arg_list][0]])}
    result = []
    for i, line in enumerate(lines):
        if re.match(r"^declare void @" + re.escape(CULLED) + r"\(", line):
            if result and result[-1].startswith("; Function Attrs"):
                result.pop()
            continue
        if i == start:
            result.append(define[:open_at + 1] + ", ".join(params) + define[close_at:attrs_at.start()]
                          + f"#{fn_group}{attrs_at[2]} {{")
            result += entry + out + exit_
            continue
        if start < i < end:
            continue
        line = edits.get(i, line)
        if new_types and re.search(r"@" + re.escape(name) + r"\b", line):
            at = line.find(f")* @{name}")
            if not line.startswith("!") or at < 0:
                raise ValueError("unexpected reference to the mesh function")
            opening = _opening(line, at)
            line = line[:opening + 1] + ", ".join(filter(None, [line[opening + 1:at]] + new_types)) + line[at:]
        result.append(line)
    first = next(i for i, l in enumerate(result) if l.startswith(("define ", "declare ", "; Function Attrs")))
    result[first:first] = [f"{FLAGS} = internal unnamed_addr addrspace(3) global {flags} undef, align 4",
                           f"{INDICES} = internal unnamed_addr addrspace(3) global {indices} undef, align 4", ""]
    if declares:
        last = max(i for i, l in enumerate(result) if l.startswith(("declare ", "}")))
        result[last + 1:last + 1] = [""] + declares
    last = max((i for i, l in enumerate(result) if l.startswith("attributes #")), default=None)
    if last is None:
        raise ValueError("module without attribute groups")
    result[last + 1:last + 1] = [f"attributes #{k} = {{ {v} }}" for k, v in new_groups]
    while result and not result[-1]:
        result.pop()
    return "\n".join(result + new_nodes) + "\n"


def degenerate(directory, air, name, tool):
    """The AIR of mesh function ``name`` with its [[primitive_culled]] rewritten (rewrite()), through Apple's front
    end run by ``tool`` (batch.tool) in ``directory``. ValueError when the rewrite does not apply."""
    target = triple(air)
    directory.mkdir(exist_ok=True)
    (directory / "culled.air").write_bytes(air)
    common = ("-target", target, "-Xclang", "-disable-llvm-passes", "-x", "ir")
    tool(directory, "metal", *common, "-S", "-emit-llvm", "culled.air", "-o", "culled.ll")
    text = (directory / "culled.ll").read_text()
    if f'\ntarget triple = "{target}"\n' not in text:
        raise ValueError(f"the front end does not keep target {target}")
    (directory / "degenerate.ll").write_text(rewrite(text, name))
    tool(directory, "metal", *common, "-c", "degenerate.ll", "-o", "degenerate.air")
    data = (directory / "degenerate.air").read_bytes()
    if data[:4] != b"\xde\xc0\x17\x0b" or triple(data) != target or culls(data):
        raise ValueError("unexpected rewritten module")
    return data
