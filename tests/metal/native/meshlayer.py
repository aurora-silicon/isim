"""[[render_target_array_index]] and [[viewport_array_index]] of a mesh function: its AIR rewritten before Apple compiles it.

Metal gives a primitive its layer and viewport. Apple's compiler hands them to the hardware as a word per primitive, behind
a state that no driver here knows. The rasterizer also takes them from a word of each vertex, the layer in the low half and
the viewport in the high half, which is where a vertex function writes them and where Aurora's own mesh shaders put them
(agx_nir_agx3c_mesh.c, agx_nir_gen1_mesh.c). So rewrite() makes the mesh function write that word for its vertices.

The word travels as a clip distance. Apple puts the clip distances behind every other output word, in their order, and
stores each unchanged; the hardware's layer/viewport word stands right before the clip distances. The function therefore
gets one more [[clip_distance]], ahead of its own, whose bits are that word, and the worker tells the driver that the first
"clip distance" is the layer/viewport word (mesh.py mesh_varyings()). Metal has eight clip distances, so a function that
writes all eight has no room.

A vertex can carry one word, and primitives of different layers may share vertices. Two forms cover that:

- **One word for the threadgroup** (uniform()), when every primitive provably gets the same layer and the same viewport:
  each stored value is one and the same expression of constants, the threadgroup's position, the payload and memory that
  the function does not write. The function stores them in threadgroup memory where it had set them, and behind a barrier at its end the
  threads write the word for every vertex.
- **Vertices of its own for each primitive**, else: the function's vertex outputs and indices go to threadgroup memory, and
  behind a barrier at its end the threads write each primitive's vertices, copies with the primitive's word, and its
  indices. That takes corners x maximum primitives vertices, and the hardware holds 256 a threadgroup.

What fits neither is refused by name.

A pass of one layer has no other to draw into. Apple's vertex programs drop their layer there by a driver constant; its mesh
programs read none, and what the hardware does with a layer past the last is not known. So a pipeline has a second program for
such passes (``layered`` False, conn/mesh.rs), whose word has the viewport alone. The primitive's own index stays as it was set.

The primitive's own index stays readable: a fragment function's [[render_target_array_index]] is a field of the primitive's
record, which the linker finds by name, so the index is written there as primitive data of that name. The linker drops it
when no fragment function reads it.

The AIR goes through Apple's own front end as in meshcull.py, whose text helpers this uses.
"""
import re

from meshcull import (BARRIER, BARRIER_CALL, INDEX, INDEX_LIKE, LABEL, MESH_INTRINSICS, METADATA, _call, _closing, _opening,
                      _outside_quotes, _split, _uses, _value, triple)

OUTPUTS = {"layer": ("air.set_render_target_array_index_mesh", "air.render_target_array_index"),
           "viewport": ("air.set_viewport_array_index_mesh", "air.viewport_array_index")}
MARKERS = tuple(name.encode() + b"_mesh" for name in ("air.set_render_target_array_index", "air.set_viewport_array_index"))
POSITION, DATA, SIZE, CLIP = ("air.set_position_mesh", "air.set_vertex_data_mesh", "air.set_point_size_mesh",
                              "air.set_clip_distance_mesh")
COUNT, PRIMITIVE_DATA = "air.set_primitive_count_mesh", "air.set_primitive_data_mesh"
CORNERS = {"air.point": 1, "air.line": 2, "air.triangle": 3}
PREFIX, GLOBAL = "layer.", "@__mesh_layer_"
MAX_VERTICES, MAX_CLIP = 256, 8
ATTRIBUTES = "argmemonly mustprogress nounwind willreturn"
# Arguments that are one value for a threadgroup, and operations whose result is one value when their operands are.
UNIFORM_ARGUMENTS = frozenset(f'!"air.{name}"' for name in (
    "threadgroup_position_in_grid", "threadgroups_per_grid", "threads_per_threadgroup", "threads_per_grid"))
# Of a buffer, an argument buffer or the payload the argument is the address; _expression() decides about what a load reads there.
ADDRESSES = ('!"air.buffer"', '!"air.indirect_buffer"', '!"air.payload"')
UNIFORM_OPERATIONS = re.compile(
    r"(?:add|sub|mul|udiv|sdiv|urem|srem|shl|lshr|ashr|and|or|xor|icmp|fcmp|select|zext|sext|trunc|bitcast|fptoui|fptosi|"
    r"uitofp|sitofp|fpext|fptrunc|fadd|fsub|fmul|fdiv|fneg|freeze|getelementptr|extractelement|insertelement|"
    r"shufflevector|extractvalue|insertvalue)\b")
PURE_CALL = re.compile(r"(?:tail |notail )?call [^@]*@(air\.(?:min|max|clamp|convert|abs|mad|select|floor|round|rint)\b[\w.]*)\(")


def indexes(air):
    """Whether an AIR module sets a primitive's layer or viewport."""
    return any(m in air for m in MARKERS)


def _writes_buffers(line):
    """Whether a statement may write memory that a buffer shows: a store or an atomic operation on device memory, a texture write
    (a buffer can lie behind a texture), or a call of anything but an intrinsic, which writes through its arguments alone."""
    line = line.split(" ;")[0]
    device = lambda operand: re.search(r"addrspace\(1\)\*(?: \w+)* \S+$", operand) is not None
    if re.search(r"= (?:atomicrmw|cmpxchg) ", line):
        return True
    m = re.match(r"^\s*store (.*)$", line)
    if m:
        return device(_split(m[1])[1])
    if not re.search(r"\bcall ", line):
        return False
    m = re.search(r"@((?:air|llvm)\.[\w.$]+)\(", line)
    if not m or "write" in m[1]:
        return True
    args = _split(line[m.end():_closing(line, m.end() - 1)])
    return any(map(device, args[:1] if m[1].startswith("llvm.memcpy.") else args))


class _Function:
    """The mesh function ``name`` of an AIR module's text: its lines with numbered values named, its parameters and metadata."""

    def __init__(self, text, name):
        self.name, self.lines = name, text.split("\n")
        head = re.compile(r"^define (.*)@(" + re.escape(name) + r'|"' + re.escape(name) + r'")\(')
        starts = [i for i, line in enumerate(self.lines) if head.match(line)]
        if len(starts) != 1:
            raise ValueError("mesh function not found in its module")
        self.start = starts[0]
        self.define = self.lines[self.start]
        if not re.match(r"^define (\w+ )*void @", self.define):
            raise ValueError("mesh function does not return void")
        self.open = head.match(self.define).end() - 1
        self.close = _closing(self.define, self.open)
        self.attrs = re.search(r"#(\d+)((?: ![\w.]+ ![\w.]+)*) \{$", self.define)
        if not self.attrs or "(" in self.define[self.close + 1:self.attrs.start()]:
            raise ValueError("mesh function without its attribute group")
        self.end = next((i for i in range(self.start, len(self.lines)) if self.lines[i] == "}"), None)
        if self.end is None:
            raise ValueError("unterminated mesh function")
        if f"%{PREFIX}" in text or GLOBAL in text:
            raise ValueError("names the rewrite uses are taken")
        numbered = re.compile(r"%(\d+)\b")
        rename = lambda line: _outside_quotes(line, numbered, rf"%{PREFIX}v\1")
        params = _split(self.define[self.open + 1:self.close])
        unnamed = sum(bool(re.fullmatch(r"%\d+", p.split()[-1])) for p in params)
        self.params = [rename(p) for p in params]
        body = [re.sub(r"^(\d+):", rf"{PREFIX}v\1:", rename(line)) for line in self.lines[self.start + 1:self.end]]
        if not (body and LABEL.match(body[0])):
            body.insert(0, f"{PREFIX}v{unnamed}:")
        self.entry, self.body = LABEL.match(body[0])[1], body
        self._metadata()

    def _metadata(self):
        meta = self.meta = {}
        for i, line in enumerate(self.lines):
            m = METADATA.match(line)
            if m:
                meta[m[1]] = (i, _split(m[3]))
        self.next_node = max((int(k[1:]) for k in meta if k[1:].isdigit()), default=-1) + 1
        self.nodes, self.new_types, self.prologue, self.changed = [], [], [], set()
        roots = [r for r in meta.get("!air.mesh", (None, []))[1]
                 if r in meta and meta[r][1] and meta[r][1][0].split()[-1] in (f"@{self.name}", f'@"{self.name}"')]
        if len(roots) != 1:
            raise ValueError("mesh function without its air.mesh metadata")
        lists = [op for op in meta[roots[0]][1][1:] if op in meta and meta[op][1]
                 and all(a in meta and meta[a][1] and meta[a][1][0].startswith("i32 ") for a in meta[op][1])]
        if len(lists) != 1:
            raise ValueError("mesh function without its argument metadata")
        self.arguments = lists[0]
        self.by_kind, self.of_value = {}, {}
        for a in meta[self.arguments][1]:
            ops = meta[a][1]
            at = int(ops[0].split()[1])
            if len(ops) < 2 or not 0 <= at < len(self.params):
                raise ValueError("unexpected argument metadata")
            self.by_kind.setdefault(ops[1], []).append((at, ops))
            self.of_value[self.params[at].split()[-1]] = ops
        if len(self.by_kind.get('!"air.mesh"', ())) != 1:
            raise ValueError("mesh function without a mesh argument")
        (at, ops), = self.by_kind['!"air.mesh"']
        self.type_node = ops[2] if len(ops) > 2 else ""
        info = meta.get(self.type_node, (None, []))[1]
        if len(info) != 6 or info[0] != '!"air.mesh_type_info"' or info[1] not in meta or info[2] not in meta:
            raise ValueError("unexpected mesh type metadata")
        self.vertex_node, self.primitive_node = info[1], info[2]
        self.vertices, self.primitives = (int(info[k].split()[1]) for k in (3, 4))
        self.topology = info[5].strip('!"')
        if self.topology not in CORNERS or not 1 <= self.vertices <= MAX_VERTICES or not 1 <= self.primitives <= 512:
            raise ValueError("unexpected mesh type")
        if self.params[at].startswith("ptr"):
            raise ValueError("opaque-pointer AIR is not rewritten")
        self.mesh = self.params[at].split()[-1]
        self.mesh_type = re.sub(r"\s+(nocapture|noundef|readonly|readnone|writeonly|nonnull)\b", "", self.params[at].rsplit(None, 1)[0])

    def members(self, node):
        """The member entries of an output struct's metadata node, as (node, operands)."""
        return [(m, self.meta[m][1]) for m in self.meta[node][1]]

    def edit(self, node, operands):
        self.meta[node] = (self.meta[node][0], operands)
        self.changed.add(node)

    def node(self, operands):
        """A new metadata node."""
        n = f"!{self.next_node}"
        self.next_node += 1
        self.nodes.append(f"{n} = !{{{', '.join(operands)}}}")
        return n

    def builtin(self, kind, short):
        """A thread argument's value as i32, a new argument when the function has none."""
        key = f'!"air.{kind}"'
        if len(self.by_kind.get(key, ())) > 1:
            raise ValueError(f"more than one {kind} argument")
        if key in self.by_kind:
            p = self.params[self.by_kind[key][0][0]]
            value = p.split()[-1]
            m = re.match(r"^(?:<(\d) x (i16|i32)>|(i16|i32)) ", p)
            if not m:
                raise ValueError(f"unsupported {kind} type")
            if m[1]:
                self.prologue.append(f"  %{PREFIX}{short}.x = extractelement <{m[1]} x {m[2]}> {value}, i32 0")
                value = f"%{PREFIX}{short}.x"
            if (m[2] or m[3]) == "i16":
                self.prologue.append(f"  %{PREFIX}{short} = zext i16 {value} to i32")
                value = f"%{PREFIX}{short}"
            return value
        node = self.node([f"i32 {len(self.params)}", key, '!"air.arg_type_name"', '!"uint"', '!"air.arg_name"', f'!"__{short}"'])
        self.edit(self.arguments, self.meta[self.arguments][1] + [node])
        self.params.append(f"i32 noundef %{PREFIX}{short}")
        self.new_types.append("i32")
        return f"%{PREFIX}{short}"

    def uniform(self, value):
        """The expression of a value that is one for the threadgroup, as text to compare, or None."""
        if not hasattr(self, "defs"):
            self.defs, self.known, self.writes = {}, {}, any(map(_writes_buffers, self.body))
            for line in self.body:
                m = re.match(r"^\s*(%[-\w.$]+) = (.*)$", line)
                if m:
                    self.defs[m[1]] = re.sub(r"(, ![\w.]+ ![\w.]+)+$|\s*#\d+$", "", m[2].split(" ;")[0])
        if not value.startswith("%"):
            return value
        if value not in self.known:
            self.known[value] = None   # a cycle (a loop's phi) is not one value
            self.known[value] = self._expression(value)
        return self.known[value]

    def _expression(self, value):
        if value in self.of_value:
            ops = self.of_value[value]
            return value if ops[1] in UNIFORM_ARGUMENTS or ops[1] in ADDRESSES else None
        text = self.defs.get(value)
        if text is None:
            return None
        if text.startswith("load "):
            # From the payload, constant memory, or device memory that this function does not write: any, when it writes none.
            m = re.match(r"load (?!volatile|atomic)[^,]*, [^,]* addrspace\(([126])\)\* (%[-\w.$]+)", text)
            if not m or (m[1] == "1" and self.writes and '!"air.read"' not in self.of_value.get(self.base(m[2]), ())):
                return None
        elif text.startswith("phi "):
            values = {self.uniform(v.split(",")[0].strip()) for v in re.findall(r"\[ ([^\]]*) \]", text)}
            return values.pop() if len(values) == 1 else None
        elif not UNIFORM_OPERATIONS.match(text) and not PURE_CALL.match(text):
            return None
        whole = True

        def operand(m):
            nonlocal whole
            if m[0].startswith("%struct.") or m[0].startswith("%union.") or m[0].startswith("%class."):
                return m[0]
            e = self.uniform(m[0])
            whole = whole and e is not None
            return f"({e})"
        text = _outside_quotes(text, r"%[-\w.$]+", operand)
        return text if whole else None

    def base(self, value):
        """What a pointer is an offset of: the value behind its getelementptr and bitcast instructions."""
        while True:
            m = re.match(r"(?:getelementptr (?:inbounds )?[^*]*\*+|bitcast [^%]*(?:%(?:struct|union|class)\.[^%]*)?\*+) (%[-\w.$]+)",
                         self.defs.get(value, ""))
            if not m:
                return value
            value = m[1]

    def intrinsic(self, line):
        """(name, arguments) of a statement that hands the mesh to an AIR mesh intrinsic, else None."""
        callees = re.findall(r"call [^@]*@([-\w.$]+)\(", line)
        if len(callees) == 1 and MESH_INTRINSICS.fullmatch(callees[0]):
            args = _call(line, callees[0])
            if args is None or not args or _value(args[0]) != self.mesh:
                raise ValueError(f"unexpected call to {callees[0]}")
            return callees[0], args[1:]
        if _uses(line, self.mesh):
            raise ValueError("the mesh reaches something other than an AIR mesh intrinsic")
        return None


def rewrite(text, name, layered=True):
    """The AIR text of a module with mesh function ``name``'s primitive layers and viewports written as a word of its
    vertices, ahead of its clip distances (module docstring), without the layers when not ``layered``. ValueError for a module
    this does not cover."""
    f = _Function(text, name)
    corners = CORNERS[f.topology]
    for line in f.lines[:f.start] + f.lines[f.end + 1:]:
        if re.search(r"call [^@]*@air\.set_\w+_mesh", line):
            raise ValueError("mesh intrinsics outside the mesh function")

    # What the function writes: the layer and viewport of a primitive, and every output of a vertex.
    calls = [f.intrinsic(line) for line in f.body]
    kind = lambda callee: next((k for k, (n, _) in OUTPUTS.items() if re.fullmatch(re.escape(n) + r"\.i(16|32)", callee)), None)
    sites = {k: [args for c in calls if c and kind(c[0]) == k for args in [c[1]]] for k in OUTPUTS}
    if not any(sites.values()):
        raise ValueError("no layer or viewport of a primitive")
    in_word = [k for k in OUTPUTS if sites[k] and (layered or k != "layer")]
    one = {}
    for k in in_word:
        found = sites[k]
        values = {f.uniform(_value(args[1])) for args in found}
        one[k] = len(values) <= 1 and None not in values
    shared = all(one.values())
    if not shared and corners * f.primitives > MAX_VERTICES:
        raise ValueError(f"{' and '.join(f'{k}s' for k in in_word if not one[k])} that may differ between the primitives of a threadgroup "
                         f"take {corners} x {f.primitives} vertices, and the hardware holds {MAX_VERTICES}")

    clips = [(n, ops) for n, ops in f.members(f.vertex_node) if ops[0] == '!"air.clip_distance"']
    if len(clips) > 1 or (clips and clips[0][1][1] != '!"air.clip_distance_array_size"'):
        raise ValueError("unexpected clip distance metadata")
    clip = int(clips[0][1][2].split()[1]) if clips else 0
    if clip >= MAX_CLIP:
        raise ValueError(f"no output word is left beside {clip} clip distances")
    word = ['!"air.clip_distance"', '!"air.clip_distance_array_size"', f"i32 {clip + 1}"]
    if clips:
        f.edit(clips[0][0], word + clips[0][1][3:])
    else:
        new = f.node(word + ['!"air.arg_type_name"', '!"float"', '!"air.arg_name"', '!"__layer"'])
        f.edit(f.vertex_node, f.meta[f.vertex_node][1] + [new])
    # The indices as primitive data of the name the fragment function's input has (the linker matches names).
    members = f.members(f.primitive_node)
    data = 1 + max((int(ops[1].split()[1]) for _, ops in members if ops[0] == '!"air.mesh_primitive_data"'), default=-1)
    named = {}
    for n, ops in members:
        for k, (_, attribute) in OUTPUTS.items():
            if ops[0] == f'!"{attribute}"':
                named[k] = data
                f.edit(n, ['!"air.mesh_primitive_data"', f"i32 {data}", f'!"{attribute}"', '!"air.arg_type_name"', '!"uint"',
                           '!"air.arg_name"', f'!"__{k}"'])
                data += 1
    if any(sites[k] and k not in named for k in OUTPUTS):
        raise ValueError("primitive index without its metadata")
    if not shared:
        info = f.meta[f.type_node][1]
        f.edit(f.type_node, info[:3] + [f"i32 {corners * f.primitives}"] + info[4:])

    tid, tpg = f.builtin("thread_index_in_threadgroup", "tid"), f.builtin("threads_per_threadgroup", "tpg")
    allocas, i = [], 1
    while i < len(f.body) and f.body[i].strip() and not LABEL.match(f.body[i]):
        if re.match(r"^\s*%[-\w.$]+ = alloca ", f.body[i]):
            allocas.append(f.body.pop(i))
            calls.pop(i)
        else:
            i += 1

    globals_ = {}
    count = 0

    def fresh():
        nonlocal count
        count += 1
        return f"%{PREFIX}{count}"

    def array(short, ty, length):
        """A threadgroup array of ``length`` elements and a spare one, which out-of-range places use."""
        g = f"{GLOBAL}{short}"
        if globals_.setdefault(g, (ty, length)) != (ty, length):
            raise ValueError("a vertex output of two types")
        return g, ty, length

    def element(arr, at):
        g, ty, length = arr
        inside, place, pointer = fresh(), fresh(), fresh()
        whole = f"[{length + 1} x {ty}]"
        return pointer, [f"  {inside} = icmp ult i32 {at}, {length}",
                         f"  {place} = select i1 {inside}, i32 {at}, i32 {length}",
                         f"  {pointer} = getelementptr inbounds {whole}, {whole} addrspace(3)* {g}, i32 0, i32 {place}"]

    def store(arr, at, value):
        pointer, lines = element(arr, at)
        return lines + [f"  store {arr[1]} {value}, {arr[1]} addrspace(3)* {pointer}, align {align(arr[1])}"]

    def load(arr, at):
        pointer, lines = element(arr, at)
        value = fresh()
        return value, lines + [f"  {value} = load {arr[1]}, {arr[1]} addrspace(3)* {pointer}, align {align(arr[1])}"]

    def align(ty):
        m = re.fullmatch(r"(?:<(\d) x )?(i8|i16|i32|half|float)>?", ty)
        if not m:
            raise ValueError(f"unexpected vertex output type {ty}")
        n = int(m[1] or 1)
        return {"i8": 1, "i16": 2, "half": 2, "i32": 4, "float": 4}[m[2]] * (4 if n == 3 else n)

    def typed(arg):
        m = re.match(r"^(<\d x \w+>|\w+)\s", arg)
        if not m:
            raise ValueError("unexpected vertex output")
        return m[1]

    def operand(arg, ty):
        """The value of an argument of type ``ty``, constants too."""
        return arg[len(ty):].strip()

    group_of = {}
    outputs = {}    # private form: a vertex output's intrinsic, its leading arguments, and the array that holds it
    words = {k: array(k, "i32", 1 if shared else f.primitives) for k in in_word}
    index_type = None
    out = []
    for line, call in zip(f.body, calls):
        if re.match(r"^\s*ret void\b", line):
            out.append(f"  br label %{PREFIX}exit")
            continue
        if re.match(r"^\s*ret\b", line):
            raise ValueError("unexpected return")
        if call is None:
            out.append(line)
            continue
        callee, args = call
        attributes = re.search(r"\)\s*#(\d+)", line)
        if not attributes:
            raise ValueError("mesh intrinsic without its attribute group")
        group_of[callee] = attributes[1]
        k = kind(callee)
        if k:
            ty = typed(args[1])
            value = _value(args[1])
            if ty == "i16":
                wide = fresh()
                out.append(f"  {wide} = zext i16 {value} to i32")
                value = wide
            out.append(f"  tail call void @{PRIMITIVE_DATA}.i32({f.mesh_type} nocapture {f.mesh}, i32 {named[k]}, {args[0]}, i32 {value}) "
                       f"#{attributes[1]}")
            if k not in words:
                continue
            low, clamped = fresh(), fresh()
            out += [f"  {low} = icmp ult i32 {value}, 65535", f"  {clamped} = select i1 {low}, i32 {value}, i32 65535"]
            out += store(words[k], "0" if shared else _value(args[0]), clamped)
        elif callee == CLIP:
            moved = fresh()
            out.append(f"  {moved} = add i32 {_value(args[0])}, 1")
            if shared:
                out.append(f"  tail call void @{CLIP}({f.mesh_type} nocapture {f.mesh}, i32 {moved}, {', '.join(args[1:])}) #{attributes[1]}")
            elif re.fullmatch(r"\d+", _value(args[0])):
                n = int(_value(args[0])) + 1
                out.pop()
                arr = outputs.setdefault((CLIP, f"i32 {n}"), array(f"clip{n}", "float", f.vertices))
                out += store(arr, _value(args[1]), operand(args[2], "float"))
            else:
                raise ValueError("a clip distance whose number is not constant")
        elif shared or callee == COUNT or callee.startswith(PRIMITIVE_DATA + "."):
            out.append(line)
        elif callee == INDEX:
            ty = typed(args[1])
            if ty != "i8" or index_type not in (None, ty):
                raise ValueError("unexpected mesh index type")
            index_type = ty
            out += store(array("index", ty, corners * f.primitives), _value(args[0]), _value(args[1]))
        elif INDEX_LIKE.match(callee):
            raise ValueError("unexpected index intrinsic")
        elif callee in (POSITION, SIZE):
            ty = typed(args[1])
            arr = outputs.setdefault((callee, None), array("position" if callee == POSITION else "size", ty, f.vertices))
            out += store(arr, _value(args[0]), operand(args[1], ty))
        elif callee.startswith(DATA + "."):
            ty, which = typed(args[2]), _value(args[0])
            if not re.fullmatch(r"\d+", which):
                raise ValueError("a vertex output whose number is not constant")
            arr = outputs.setdefault((callee, args[0]), array(f"data{which}", ty, f.vertices))
            out += store(arr, _value(args[1]), operand(args[2], ty))
        else:
            raise ValueError(f"{callee} in a mesh function whose layers may differ within a threadgroup")
    if not shared and index_type is None:
        raise ValueError("mesh function without an index write")

    # Attribute groups: the function becomes convergent, since it has a barrier now.
    groups = {int(m[1]): m[2] for m in (re.match(r"^attributes #(\d+) = \{ (.*) \}$", l) for l in f.lines) if m}
    new_groups = []

    def group(attrs):
        for number, v in list(groups.items()) + new_groups:
            if v == attrs:
                return number
        number = max([*groups, *(n for n, _ in new_groups)], default=-1) + 1
        new_groups.append((number, attrs))
        return number

    old = groups.get(int(f.attrs[1]))
    if old is None:
        raise ValueError("mesh function without its attribute group")
    fn_group = group(old if re.search(r"(^| )convergent( |$)", old) else "convergent " + old)
    any_group = next(iter(group_of.values()))
    declares = []

    def declare(callee, types, attrs=ATTRIBUTES):
        if not re.search(r"^declare void @" + re.escape(callee) + r"\(", text, re.M):
            declares.append(f"declare void @{callee}({types}) local_unnamed_addr #{group(attrs)}")
    declare(BARRIER, "i32, i32", "convergent mustprogress nounwind willreturn")
    declare(CLIP, f"{f.mesh_type} nocapture, i32, i32, float")
    declare(f"{PRIMITIVE_DATA}.i32", f"{f.mesh_type} nocapture, i32, i32, i32")

    def combined(at):
        """The word: the layer in the low half, the viewport in the high half, either 0 without one."""
        lines, parts = [], {}
        for k, arr in words.items():
            parts[k], more = load(arr, at)
            lines += more
        value = parts.get("layer", "0")
        if "viewport" in parts:
            high, both = fresh(), fresh()
            lines += [f"  {high} = shl i32 {parts['viewport']}, 16", f"  {both} = or i32 {high}, {value}"]
            value = both
        bits = fresh()
        return bits, lines + [f"  {bits} = bitcast i32 {value} to float"]

    def emit(callee, args):
        return f"  tail call void @{callee}({f.mesh_type} nocapture {f.mesh}, {args}) #{group_of.get(callee, any_group)}"

    p, end = f"%{PREFIX}p", f.vertices if shared else f.primitives
    exit_ = ["", f"{PREFIX}exit:", f"  {BARRIER_CALL} #{group('convergent nounwind willreturn')}"]
    if shared:
        bits, more = combined("0")
        exit_ += more
    exit_ += [f"  br label %{PREFIX}loop",
              f"{PREFIX}loop:",
              f"  {p} = phi i32 [ {tid}, %{PREFIX}exit ], [ {p}.next, %{PREFIX}body ]",
              f"  {p}.more = icmp ult i32 {p}, {end}",
              f"  br i1 {p}.more, label %{PREFIX}body, label %{PREFIX}done",
              f"{PREFIX}body:"]
    if shared:
        exit_.append(emit(CLIP, f"i32 0, i32 {p}, float {bits}"))
    else:
        bits, more = combined(p)
        first = fresh()
        exit_ += more + [f"  {first} = mul nuw nsw i32 {p}, {corners}"]
        for corner in range(corners):
            at, short, vertex = fresh(), fresh(), fresh()
            exit_.append(f"  {at} = add nuw nsw i32 {first}, {corner}")
            index, more = load(array("index", index_type, corners * f.primitives), at)
            exit_ += more + [f"  {vertex} = zext {index_type} {index} to i32", f"  {short} = trunc i32 {at} to {index_type}"]
            for (callee, leading), arr in outputs.items():
                value, more = load(arr, vertex)
                exit_ += more + [emit(callee, ", ".join(filter(None, [leading, f"i32 {at}", f"{arr[1]} {value}"])))]
            exit_ += [emit(CLIP, f"i32 0, i32 {at}, float {bits}"), emit(INDEX, f"i32 {at}, {index_type} {short}")]
    exit_ += [f"  {p}.next = add i32 {p}, {tpg}", f"  br label %{PREFIX}loop", f"{PREFIX}done:", "  ret void"]
    entry = [f"{PREFIX}entry:", *allocas, *f.prologue, f"  br label %{f.entry}", ""]

    result = []
    dropped = re.compile(r"^declare void @(" + "|".join(re.escape(n) + r"\.i(?:16|32)" for n, _ in OUTPUTS.values()) + r")\(")
    edits = {f.meta[n][0]: "!{" + ", ".join(f.meta[n][1]) + "}" for n in f.changed}
    for i, line in enumerate(f.lines):
        if dropped.match(line):
            if result and result[-1].startswith("; Function Attrs"):
                result.pop()
            continue
        if i == f.start:
            result.append(f.define[:f.open + 1] + ", ".join(f.params) + f.define[f.close:f.attrs.start()] + f"#{fn_group}{f.attrs[2]} {{")
            result += entry + out + exit_
            continue
        if f.start < i < f.end:
            continue
        if i in edits:
            line = line[:line.index("!{")] + edits[i]
        if f.new_types and re.search(r"@" + re.escape(name) + r"\b", line):
            at = line.find(f")* @{name}")
            if not line.startswith("!") or at < 0:
                raise ValueError("unexpected reference to the mesh function")
            opening = _opening(line, at)
            line = line[:opening + 1] + ", ".join(filter(None, [line[opening + 1:at]] + f.new_types)) + line[at:]
        result.append(line)
    first = next(i for i, l in enumerate(result) if l.startswith(("define ", "declare ", "; Function Attrs")))
    result[first:first] = [f"{g} = internal unnamed_addr addrspace(3) global [{length + 1} x {ty}] undef, align {max(4, align(ty))}"
                           for g, (ty, length) in globals_.items()] + [""]
    if declares:
        last = max(i for i, l in enumerate(result) if l.startswith(("declare ", "}")))
        result[last + 1:last + 1] = [""] + declares
    last = max((i for i, l in enumerate(result) if l.startswith("attributes #")), default=None)
    if last is None:
        raise ValueError("module without attribute groups")
    result[last + 1:last + 1] = [f"attributes #{n} = {{ {v} }}" for n, v in new_groups]
    while result and not result[-1]:
        result.pop()
    return "\n".join(result + f.nodes) + "\n"


def vertex_words(directory, air, name, tool, layered=True):
    """The AIR of mesh function ``name`` with its layers and viewports as a word of its vertices (rewrite()), through Apple's
    front end run by ``tool`` (batch.tool) in ``directory``; for a pass of one layer when not ``layered``. ValueError when the
    rewrite does not apply."""
    target = triple(air)
    directory.mkdir(exist_ok=True)
    (directory / "indexed.air").write_bytes(air)
    common = ("-target", target, "-Xclang", "-disable-llvm-passes", "-x", "ir")
    tool(directory, "metal", *common, "-S", "-emit-llvm", "indexed.air", "-o", "indexed.ll")
    text = (directory / "indexed.ll").read_text()
    if f'\ntarget triple = "{target}"\n' not in text:
        raise ValueError(f"the front end does not keep target {target}")
    (directory / "words.ll").write_text(rewrite(text, name, layered))
    tool(directory, "metal", *common, "-c", "words.ll", "-o", "words.air")
    data = (directory / "words.air").read_bytes()
    if data[:4] != b"\xde\xc0\x17\x0b" or triple(data) != target or indexes(data):
        raise ValueError("unexpected rewritten module")
    return data
