"""An object function run as a compute kernel, and its mesh function reading what that left: both functions' AIR rewritten
before Apple compiles them.

On G15S, G16G and G17P the hardware's object stage needs storage that only some kernels bind (mesh_tess.md), and Borealis
runs its own task shaders there without it: a compute kernel ahead of the render writes each object threadgroup's mesh
grid and payload into an entry of a task record (struct libagx_task_record), and a small object program of the driver's
launches the mesh threadgroups of every entry, a row or more for each. An Apple program can't join that as it is, since
its object code hands its grid to the hardware and its mesh code takes its threadgroup's position from it. So the
worker changes the two functions, and Apple's compiler then makes an ordinary kernel and an ordinary mesh program.

The object function ``o(payload, grid, ...)`` becomes, in Metal terms:

    kernel void o(..., device uint *record [[buffer(free)]]) {
        threadgroup uint4 asked;                          // where set_threadgroups_per_grid() now stores
        if (tid == 0) asked = 0;
        threadgroup_barrier(mem_threadgroup);
        device uchar *entry = record->entries + STRIDE * (the threadgroup's index in the grid);
        o_body(*(device Payload *)(entry + 16), asked, ...);
        threadgroup_barrier(mem_threadgroup);
        if (tid == 0) {
            uint n = asked is a grid Metal draws ? asked.x * asked.y * asked.z : 0;
            *(device uint4 *)entry = n ? asked : 0;
            atomic_fetch_max(&record->max_children, n);
        }
    }

and the mesh function ``m(mesh, payload, ...)``, whose [[threadgroups_per_grid]] the driver fills with the record's
address and the number of the launch (the grid patch, mesh.py):

    [[mesh]] void m(M mesh, ..., uint3 words [[threadgroups_per_grid]], uint3 at [[threadgroup_position_in_grid]]) {
        (task, child) = the threadgroup's object threadgroup and number in its grid, from at and words.z (decode());
        entry = record->entries + STRIDE * task;
        if (child is in the entry's grid) m_body(mesh, *(constant Payload *)(entry + 16), ...);   // its own position and grid
        else mesh.set_primitive_count(0);
    }

The payload is device memory then, which every thread of an object threadgroup sees after a barrier on object data: that
barrier becomes one on device memory. The object's threadgroup memory and buffers stay as they are. A function this does
not cover is refused by name. Both go through Apple's own front end, as text and back, as meshcull.py's.
"""
from contextlib import redirect_stdout
import io
import json
import re
import struct

from meshcull import METADATA, _closing, _opening, _outside_quotes, _split, triple

# struct libagx_task_record: u32 max_children, task_count, stride, mesh_threads; u64 entries. An entry is the mesh grid
# (GRID_B bytes) and the payload.
RECORD_ENTRIES_WORD, GRID_B = 4, 16
# How the driver launches the entries (hk_task_whole(), hk_task_rows() and hk_mesh_launch_shape(), hk_shader.c): the most
# mesh threadgroups of a launch, rows of a slice, and children of a row. Form OBS (ISIM_ACCEPT) stands for these.
LAUNCH_GROUPS, LAUNCH_ROWS, CHILD_ROW = (1 << 19) - 1, 65535, 32768
# The largest mesh grid Metal draws: threadgroups along an axis and in all (METAL_MESH_GRID_AXIS and _TOTAL).
GRID_AXIS, GRID_TOTAL = 65535, (1 << 20) - 1
MAX_PAYLOAD_B = 16384
# The recipe region of an OBJ1 section (mesh.py) whose object function is a kernel: this, the u32 bytes of its ISC1 recipe,
# the recipe, a byte per buffer of the recipe, the graphics binding that holds it or RECORD_BINDING for the task record,
# and a u32 per [[threadgroup(n)]] argument, its offset, which the runtime writes (mesh.OBJECT_MEMORY_MAGIC).
# Keep in sync with isim_object_kernel_decode() (hk_isim_object_kernel.h).
KERNEL_MAGIC, RECORD_BINDING = b"OBS1", 0xFF
# The driver sources such a kernel may read beside its buffers (compute.py): grid and threadgroup sizes and their dividers, and
# the Metal heaps of textures, their information and samplers, which hold what argument buffers name and constexpr samplers.
KERNEL_SOURCES = frozenset(range(31)) | {35, 36, 37, 42, 46, 47}

# What a texture or sampler bound to the object function itself is refused with, on every chip.
BOUND = "object textures and samplers are not imported yet, except those of argument buffers (mesh_tess.md)"

PREFIX = "ob."
SET_GRID, SETTER, ASKED = "air.set_threadgroups_per_grid_mesh_properties", "__object_set_grid", "@__object_asked"
SET_COUNT, MAX_ATOMIC, BARRIER = "air.set_primitive_count_mesh", "air.atomic.global.max.u.i32", "air.wg.barrier"
OBJECT_DATA, DEVICE_MEMORY = 16, 1  # mem_flags
# Positions and sizes: the new function takes each as a uint3 and hands the old one the type it had.
VECTORS = ("air.threadgroup_position_in_grid", "air.threadgroups_per_grid", "air.thread_position_in_grid",
           "air.thread_position_in_threadgroup", "air.threads_per_grid", "air.threads_per_threadgroup",
           "air.dispatch_threads_per_threadgroup")
AT, GRID, THREAD_AT, LOCAL, THREADS, SIZE, _ = VECTORS
INDEX = "air.thread_index_in_threadgroup"
# What an object function may take besides: the arguments a kernel has too.
SCALARS = {INDEX, "air.thread_index_in_simdgroup", "air.simdgroup_index_in_threadgroup", "air.simdgroups_per_threadgroup",
           "air.dispatch_simdgroups_per_threadgroup", "air.threads_per_simdgroup", "air.thread_index_in_quadgroup",
           "air.quadgroup_index_in_threadgroup", "air.quadgroups_per_threadgroup"}
RESOURCES = {"air.buffer", "air.indirect_buffer", "air.texture", "air.sampler"}
MEMORY = {"argmemonly", "readnone", "readonly", "writeonly", "inaccessiblememonly", "inaccessiblemem_or_argmemonly",
          "nosync", "nofree", "norecurse", "speculatable", "alwaysinline", "noinline", "optnone"}


class Function:
    """Entry function ``name`` of an AIR module's text, of kind ``air.object`` or ``air.mesh``: its lines, parameters
    and argument metadata. ValueError for a module that isn't as Apple's front end prints one."""

    def __init__(self, text, name, kind):
        self.lines, self.name, self.kind = text.split("\n"), name, kind
        if PREFIX in re.sub(r'"[^"]*"', "", text) or "__object_" in text:
            raise ValueError("names the rewrite uses are taken")
        head = re.compile(r"^define (.*)@(" + re.escape(name) + r'|"' + re.escape(name) + r'")\(')
        starts = [i for i, line in enumerate(self.lines) if head.match(line)]
        if len(starts) != 1:
            raise ValueError("function not found in its module")
        self.start = starts[0]
        define = self.lines[self.start]
        if not re.match(r"^define (\w+ )*void @", define):
            raise ValueError("function does not return void")
        self.symbol = "@" + head.match(define)[2]
        opening = head.match(define).end() - 1
        closing = _closing(define, opening)
        tail = re.fullmatch(r"(.*)#(\d+)((?: ![\w.]+ ![\w.]+)*) \{", define[closing + 1:])
        if not tail or "(" in tail[1]:
            raise ValueError("function without its attribute group")
        self.params, self.tail = _split(define[opening + 1:closing]), (tail[1], int(tail[2]), tail[3])
        self.end = next((i for i in range(self.start, len(self.lines)) if self.lines[i] == "}"), None)
        if self.end is None:
            raise ValueError("unterminated function")
        self.groups = {int(m[1]): m[2] for m in (re.match(r"^attributes #(\d+) = \{ (.*) \}$", l) for l in self.lines) if m}
        if self.tail[1] not in self.groups:
            raise ValueError("function without its attribute group")
        self.new_groups, self.new_nodes = [], []
        self._metadata()

    def _metadata(self):
        self.meta = {}
        for i, line in enumerate(self.lines):
            m = METADATA.match(line)
            if m:
                self.meta[m[1]] = (i, _split(m[3]))
        self.next = max((int(k[1:]) for k in self.meta if k[1:].isdigit()), default=-1) + 1
        roots = [r for r in self.meta.get(f"!{self.kind}", (None, []))[1]
                 if r in self.meta and self.meta[r][1] and self.meta[r][1][0].split()[-1] == self.symbol]
        if len(roots) != 1:
            raise ValueError(f"function without its {self.kind} metadata")
        self.root = roots[0]
        reference, *rest = self.meta[self.root][1]
        at = reference.rfind(f")* {self.symbol}")
        if at < 0 or len(rest) < 2:
            raise ValueError("unexpected function metadata")
        self.returns = reference[:_opening(reference, at)]
        self.types = _split(reference[_opening(reference, at) + 1:at])
        self.outputs, self.arguments, self.extra = rest[0], rest[1], rest[2:]
        if any(re.search(re.escape(self.symbol) + r"(?![-\w.$])", l) for i, l in enumerate(self.lines)
               if i not in (self.start, self.meta[self.root][0])):
            raise ValueError("unexpected reference to the function")
        # (name, metadata operands) of every parameter, in order.
        self.args = []
        for index, node in enumerate(self.meta.get(self.arguments, (None, []))[1]):
            ops = self.meta.get(node, (None, []))[1]
            if len(ops) < 2 or ops[0] != f"i32 {index}" or not re.fullmatch(r'!"[^"]+"', ops[1]):
                raise ValueError("unexpected argument metadata")
            self.args.append((ops[1][2:-1], ops))
        if not len(self.args) == len(self.params) == len(self.types):
            raise ValueError("parameters without their argument metadata")

    def group(self, attributes):
        """The number of the attribute group ``attributes``, a new one where there is none."""
        for number, held in [*self.groups.items(), *self.new_groups]:
            if held == attributes:
                return number
        number = max([*self.groups, *(k for k, _ in self.new_groups)], default=-1) + 1
        self.new_groups.append((number, attributes))
        return number

    def attributes(self, drop, add):
        """The function's attribute group without the words ``drop`` and with ``add``."""
        words = re.findall(r'"[^"]*"(?:="[^"]*")?|[^\s"]+(?:\([^)]*\))?', self.groups[self.tail[1]])
        return " ".join([w for w in add if w not in words] + [w for w in words if w not in drop])

    def node(self, operands):
        self.new_nodes.append(f"!{self.next} = !{{{operands}}}")
        self.next += 1
        return f"!{self.next - 1}"

    def declare(self, symbol, line, attributes):
        """The declaration ``line`` of ``symbol``, [] where the module has one."""
        if any(re.match(r"^declare .*@" + re.escape(symbol) + r"\(", l) for l in self.lines):
            return []
        return [f"declare {line} local_unnamed_addr #{self.group(attributes)}"]


def _barriers(line):
    """``line`` with a barrier or fence on object data made one on device memory."""
    def flags(m):
        if not m[2].isdigit():
            raise ValueError("a barrier whose memory flags are no constant")
        held = int(m[2])
        return m[1] + str(held & ~OBJECT_DATA | DEVICE_MEMORY if held & OBJECT_DATA else held)
    return re.sub(r"(call [^@]*@air\.[\w.]*(?:barrier|fence)[\w.]*\(i32 )([^,)\s]+)", flags, line)


def _payload(lines, space):
    """``lines`` with the object data address space made ``space``, in types and in the names of LLVM's intrinsics."""
    out, declared = [], set()
    for line in lines:
        line = _outside_quotes(line, r"addrspace\(6\)", f"addrspace({space})")
        while re.search(r"@llvm\.[\w.]*?\.p6(?=[a-z])", line):
            line = re.sub(r"(@llvm\.[\w.]*?)\.p6(?=[a-z])", rf"\1.p{space}", line)
        if re.search(r"@air\.[\w.]*\.p6(?=[a-z.])", line):
            raise ValueError("an AIR intrinsic on object data that the rewrite does not know")
        m = re.match(r"^declare .*?@([-\w.$]+)\(", line)
        if m:
            if m[1] in declared:
                if out and out[-1].startswith("; Function Attrs"):
                    out.pop()
                continue
            declared.add(m[1])
        out.append(line)
    return out


def payload_bytes(text, name, kind):
    """The size of the payload argument of function ``name`` of module ``text`` (0: it has none). For a payload taken by
    pointer that is one element, and the pipeline states the rest (payloadMemoryLength)."""
    found = [ops for what, ops in Function(text, name, kind).args if what == "air.payload"]
    if len(found) > 1:
        raise ValueError("more than one air.payload argument")
    return _number(found[0], "air.arg_type_size") if found else 0


def _number(ops, key):
    at = ops.index(f'!"{key}"') + 1 if f'!"{key}"' in ops else len(ops)
    if at >= len(ops) or not re.fullmatch(r"i32 \d+", ops[at]):
        raise ValueError(f"argument without its {key}")
    return int(ops[at][4:])


def stride(payload):
    """The bytes of a task record's entry with a payload of ``payload`` bytes."""
    if not 0 <= payload <= MAX_PAYLOAD_B:
        raise ValueError(f"object payload of {payload} bytes past Metal's {MAX_PAYLOAD_B}")
    return GRID_B + (payload + 15 & ~15)


class Wrapper:
    """The new entry function: its parameters, their metadata, and the call of the old one, now a body to inline."""

    def __init__(self, f):
        self.f, self.params, self.types, self.nodes, self.code = f, [], [], [], []
        self.vectors, self.taken = {}, 0

    def add(self, param, type_, operands):
        """A parameter of ``type_`` (``param``: with its attributes); its name."""
        value = f"%{PREFIX}a{len(self.params)}"
        self.params.append(f"{param} {value}")
        self.types.append(type_)
        self.nodes.append(self.f.node(f"i32 {len(self.nodes)}, {operands}"))
        return value

    def keep(self, index):
        """The old function's parameter ``index`` as it is."""
        ops = self.f.args[index][1]
        return self.add(self.f.params[index].rsplit(None, 1)[0], self.f.types[index], ", ".join(ops[1:]))

    def vector(self, what):
        """The position or size ``what`` as a uint3."""
        if what not in self.vectors:
            self.vectors[what] = self.add("<3 x i32> noundef", "<3 x i32>",
                                          f'!"{what}", !"air.arg_type_name", !"uint3", !"air.arg_name", !"{PREFIX}{what[4:]}"')
        return self.vectors[what]

    def scalar(self, what):
        """The uint ``what``: the old function's argument, widened, or a new one."""
        for index, (held, _) in enumerate(self.f.args):
            if held == what:
                value = self.kept[index]
                if self.f.types[index] == "i32":
                    return value
                if self.f.types[index] != "i16":
                    raise ValueError(f"unsupported {what} type")
                self.code.append(f"  {value}.w = zext i16 {value} to i32")
                return f"{value}.w"
        return self.add("i32 noundef", "i32", f'!"{what}", !"air.arg_type_name", !"uint", !"air.arg_name", !"{PREFIX}{what[4:]}"')

    def narrow(self, value, type_, name):
        """Code that makes ``type_`` (a uint, ushort or a vector of them) of the uint3 ``value``: (lines, its name)."""
        m = re.fullmatch(r"<([23]) x (i16|i32)>|(i16|i32)", type_)
        if not m:
            raise ValueError(f"unsupported position type {type_}")
        lines, wide = [], f"%{PREFIX}{name}"
        if m[3]:
            lines.append(f"  {wide} = extractelement <3 x i32> {value}, i64 0")
            wide_type = "i32"
        elif m[1] == "2":
            lines.append(f"  {wide} = shufflevector <3 x i32> {value}, <3 x i32> undef, <2 x i32> <i32 0, i32 1>")
            wide_type = "<2 x i32>"
        else:
            wide, wide_type = value, "<3 x i32>"
        if "i16" in type_:
            lines.append(f"  %{PREFIX}{name}.s = trunc {wide_type} {wide} to {type_}")
            wide = f"%{PREFIX}{name}.s"
        return lines, wide

    def call(self, values):
        """The call of the body with ``values``, the old function's arguments."""
        return "  call void @__object_body(" + ", ".join(f"{t} {v}" for t, v in zip(self.f.types, values)) + ")"

    def text(self, kind, extra, globals_=(), functions=(), declares=()):
        """The module's text with this function as entry point ``kind``, whose metadata takes the operands ``extra``."""
        f = self.f
        linkage, number, attached = f.tail
        body = f"define internal void @__object_body({', '.join(f.params)}) {linkage.replace('local_unnamed_addr', 'unnamed_addr')}" \
               f"#{f.group(f.attributes({'noinline', 'optnone'}, ['alwaysinline']))}{attached} {{"
        entry = f"define void {f.symbol}({', '.join(self.params)}) local_unnamed_addr " \
                f"#{f.group(f.attributes(MEMORY, ['convergent']))} {{"
        arguments = f.node(", ".join(self.nodes))
        root = f.node(", ".join([f"{f.returns}({', '.join(self.types)})* {f.symbol}", f.outputs, arguments, *extra]))
        named = f.meta[f"!{f.kind}"][0]
        others = [r for r in f.meta[f"!{f.kind}"][1] if r != f.root]
        if others:
            raise ValueError("a module with more entry points of its kind")
        lines = []
        for i, line in enumerate(f.lines):
            if i == f.start:
                line = body
            elif i == named:
                line = f"!{kind} = !{{{root}}}"
            elif i == f.meta[f.root][0]:
                line = f"{f.root} = !{{}}"
            elif kind != f.kind and line.startswith(f"!{kind} = "):
                raise ValueError("a module with a kernel beside the object function")
            lines.append(line)
            if i == f.end:
                lines += ["", *functions, entry, *self.code, "}"]
        first = next(i for i, l in enumerate(lines) if l.startswith(("define ", "declare ", "; Function Attrs")))
        lines[first:first] = [*globals_, ""] if globals_ else []
        if declares:
            last = max(i for i, l in enumerate(lines) if l.startswith(("declare ", "}")))
            lines[last + 1:last + 1] = ["", *declares]
        last = max(i for i, l in enumerate(lines) if l.startswith("attributes #"))
        lines[last + 1:last + 1] = [f"attributes #{k} = {{ {v} }}" for k, v in f.new_groups]
        while lines and not lines[-1]:
            lines.pop()
        return "\n".join(lines + f.new_nodes) + "\n"


def kernel(text, name, payload):
    """(AIR text, record slot): object function ``name`` of module ``text`` as a kernel (module docstring), for a payload
    of ``payload`` bytes. The task record's address goes in the buffer slot returned, one the function leaves free."""
    f = Function(text, name, "air.object")
    f.lines = _payload(f.lines, 1)
    if len(f.lines) != len(text.split("\n")):  # a declaration went: read the places anew
        f = Function("\n".join(f.lines), name, "air.object")
    f.lines = [_barriers(line) for line in f.lines]
    f.params, f.types = _payload(f.params, 1), _payload(f.types, 1)
    w, kept = Wrapper(f), []
    w.kept = {}
    roles = [what for what, _ in f.args]
    for what in ("air.payload", "air.mesh_grid_properties", INDEX, *VECTORS):
        if roles.count(what) > 1:
            raise ValueError(f"more than one {what} argument")
    used = set()
    for index, (what, ops) in enumerate(f.args):
        if what in ("air.payload", "air.mesh_grid_properties"):
            continue
        if what in VECTORS:
            continue
        if what not in SCALARS | RESOURCES:
            raise ValueError(f"object function argument [[{what.removeprefix('air.')}]] is not imported on this chip (mesh_tess.md)")
        w.kept[index] = w.keep(index)
        if what in ("air.buffer", "air.indirect_buffer") and _number(ops, "air.address_space") != 3:
            at = ops.index('!"air.location_index"')
            first, count = (int(o.split()[1]) for o in ops[at + 1:at + 3])
            used |= set(range(first, first + max(count, 1)))
    free = [slot for slot in range(30, -1, -1) if slot not in used]
    if not free:
        raise ValueError("an object function that takes all 31 buffers leaves none for the task record")
    at, grid, tid = w.vector(AT), w.vector(GRID), w.scalar(INDEX)
    record = w.add("i32 addrspace(1)* noundef", "i32 addrspace(1)*",
                   f'!"air.buffer", !"air.location_index", i32 {free[0]}, i32 1, !"air.read_write", !"air.address_space", i32 1, '
                   f'!"air.arg_type_size", i32 4, !"air.arg_type_align_size", i32 4, !"air.arg_type_name", !"uint", '
                   f'!"air.arg_name", !"{PREFIX}record"')
    p = PREFIX
    barrier = f"  call void @{BARRIER}(i32 2, i32 1) #{f.group('convergent nounwind willreturn')}"
    size = stride(payload)
    w.code += [f"  %{p}first = icmp eq i32 {tid}, 0",
               f"  br i1 %{p}first, label %{p}clear, label %{p}start", "",
               f"{p}clear:",
               f"  store <4 x i32> zeroinitializer, <4 x i32> addrspace(3)* {ASKED}, align 16",
               f"  br label %{p}start", "",
               f"{p}start:", barrier]
    for axis, k in zip("xyz", range(3)):
        w.code += [f"  %{p}at.{axis} = extractelement <3 x i32> {at}, i64 {k}",
                   f"  %{p}n.{axis} = extractelement <3 x i32> {grid}, i64 {k}"]
    w.code += [f"  %{p}t0 = mul i32 %{p}at.z, %{p}n.y",
               f"  %{p}t1 = add i32 %{p}t0, %{p}at.y",
               f"  %{p}t2 = mul i32 %{p}t1, %{p}n.x",
               f"  %{p}task = add i32 %{p}t2, %{p}at.x",
               f"  %{p}task.l = zext i32 %{p}task to i64",
               f"  %{p}offset = mul i64 %{p}task.l, {size}",
               f"  %{p}held = getelementptr inbounds i32, i32 addrspace(1)* {record}, i64 {RECORD_ENTRIES_WORD}",
               f"  %{p}held.p = bitcast i32 addrspace(1)* %{p}held to i8 addrspace(1)* addrspace(1)*",
               f"  %{p}entries = load i8 addrspace(1)*, i8 addrspace(1)* addrspace(1)* %{p}held.p, align 8",
               f"  %{p}entry = getelementptr inbounds i8, i8 addrspace(1)* %{p}entries, i64 %{p}offset"]
    values = []
    for index, (what, _) in enumerate(f.args):
        type_ = f.types[index]
        if what == "air.payload":
            w.code += [f"  %{p}payload.b = getelementptr inbounds i8, i8 addrspace(1)* %{p}entry, i64 {GRID_B}",
                       f"  %{p}payload = bitcast i8 addrspace(1)* %{p}payload.b to {type_}"]
            values.append(f"%{p}payload")
        elif what == "air.mesh_grid_properties":
            if not type_.endswith(" addrspace(3)*"):
                raise ValueError("unexpected mesh grid properties")
            values.append(f"bitcast (<4 x i32> addrspace(3)* {ASKED} to {type_})")
        elif what in VECTORS:
            lines, value = w.narrow(w.vector(what), type_, f"v{index}")
            w.code += lines
            values.append(value)
        else:
            values.append(w.kept[index])
    w.code += [w.call(values), barrier,
               f"  br i1 %{p}first, label %{p}hand, label %{p}done", "",
               f"{p}hand:",
               f"  %{p}asked = load <4 x i32>, <4 x i32> addrspace(3)* {ASKED}, align 16"]
    for axis, k in zip("xyz", range(3)):
        w.code += [f"  %{p}g.{axis} = extractelement <4 x i32> %{p}asked, i64 {k}",
                   f"  %{p}g.{axis}l = zext i32 %{p}g.{axis} to i64",
                   f"  %{p}in.{axis} = icmp ule i32 %{p}g.{axis}, {GRID_AXIS}"]
    w.code += [f"  %{p}xy = mul i64 %{p}g.xl, %{p}g.yl",
               f"  %{p}xyz = mul i64 %{p}xy, %{p}g.zl",
               f"  %{p}in.n = icmp ule i64 %{p}xyz, {GRID_TOTAL}",
               f"  %{p}in.xy = and i1 %{p}in.x, %{p}in.y",
               f"  %{p}in.zn = and i1 %{p}in.z, %{p}in.n",
               f"  %{p}in = and i1 %{p}in.xy, %{p}in.zn",
               f"  %{p}many = icmp ne i64 %{p}xyz, 0",
               f"  %{p}some = and i1 %{p}in, %{p}many",
               f"  %{p}xyz.s = trunc i64 %{p}xyz to i32",
               f"  %{p}children = select i1 %{p}some, i32 %{p}xyz.s, i32 0",
               f"  %{p}grid = select i1 %{p}some, <4 x i32> %{p}asked, <4 x i32> zeroinitializer",
               f"  %{p}entry.g = bitcast i8 addrspace(1)* %{p}entry to <4 x i32> addrspace(1)*",
               f"  store <4 x i32> %{p}grid, <4 x i32> addrspace(1)* %{p}entry.g, align 16",
               f"  %{p}most = call i32 @{MAX_ATOMIC}(i32 addrspace(1)* nocapture {record}, i32 %{p}children, i32 0, i32 2, i1 true) "
               f"#{f.group('nounwind willreturn')}",
               f"  br label %{p}done", "",
               f"{p}done:", "  ret void"]
    # The setter: a store where the intrinsic stood, on the pointer the function was given.
    setter = [f"define internal void @{SETTER}(%struct._mesh_grid_properties_t addrspace(3)* nocapture %0, <3 x i32> %1) unnamed_addr "
              f"#{f.group('alwaysinline argmemonly nounwind willreturn')} {{",
              "  %3 = bitcast %struct._mesh_grid_properties_t addrspace(3)* %0 to <3 x i32> addrspace(3)*",
              "  store <3 x i32> %1, <3 x i32> addrspace(3)* %3, align 16", "  ret void", "}", ""]
    sets = False
    for i, line in enumerate(f.lines):
        if line.startswith("declare ") and f"@{SET_GRID}(" in line:
            f.lines[i], sets = "", True
            if i and f.lines[i - 1].startswith("; Function Attrs"):
                f.lines[i - 1] = ""
        elif re.search(r"call [^@]*@air\.[^(]*\([^)]*_mesh_grid_properties_t", line):
            if f"@{SET_GRID}(" not in line:
                raise ValueError("an AIR intrinsic on mesh grid properties that the rewrite does not know")
            f.lines[i] = line.replace(f"@{SET_GRID}(", f"@{SETTER}(")
    declares = f.declare(BARRIER, f"void @{BARRIER}(i32, i32)", "convergent mustprogress nounwind willreturn") + f.declare(
        MAX_ATOMIC, f"i32 @{MAX_ATOMIC}(i32 addrspace(1)* nocapture, i32, i32, i32, i1)", "mustprogress nounwind willreturn")
    extra = []
    for op in f.extra:
        what = f.meta.get(op, (None, [""]))[1][:1]
        if what == ['!"air.max_work_group_size"']:
            extra.append(op)
        elif what != ['!"air.max_mesh_work_groups"']:
            raise ValueError(f"object function attribute {what} is not imported on this chip (mesh_tess.md)")
    return w.text("air.kernel", extra, [f"{ASKED} = internal unnamed_addr addrspace(3) global <4 x i32> undef, align 16"],
                  setter if sets else [], declares), free[0]


def decode(words, at, size, p=PREFIX):
    """AIR lines that find a mesh threadgroup's object threadgroup in the task record: from the uint3 ``words`` (the
    record's address and the launch) and ``at`` (its position in the launch), entries of ``size`` bytes. They end in
    block ``ob.found`` with %ob.entry, its grid %ob.grid (uint3), %ob.child, and %ob.valid: whether that is one of the grid's.
    The driver launches (most children, object threadgroups, 1) where one launch holds that, and else rows of at most
    CHILD_ROW children, object threadgroup after object threadgroup, y rows by z slices a launch (hk_task_rows()). Only
    the last launch has places past its rows, which are those of an object threadgroup there is none of."""
    u32, space = "i32 addrspace(2)*", "addrspace(2)"
    code = [f"  %{p}lo = extractelement <3 x i32> {words}, i64 0",
            f"  %{p}hi = extractelement <3 x i32> {words}, i64 1",
            f"  %{p}launch = extractelement <3 x i32> {words}, i64 2",
            f"  %{p}lo.l = zext i32 %{p}lo to i64",
            f"  %{p}hi.l = zext i32 %{p}hi to i64",
            f"  %{p}hi.s = shl nuw i64 %{p}hi.l, 32",
            f"  %{p}address = or i64 %{p}hi.s, %{p}lo.l",
            f"  %{p}record = inttoptr i64 %{p}address to {u32}",
            f"  %{p}most = load i32, {u32} %{p}record, align 8",
            f"  %{p}tasks.p = getelementptr inbounds i32, {u32} %{p}record, i64 1",
            f"  %{p}tasks = load i32, {u32} %{p}tasks.p, align 4",
            f"  %{p}held = getelementptr inbounds i32, {u32} %{p}record, i64 {RECORD_ENTRIES_WORD}",
            f"  %{p}held.p = bitcast {u32} %{p}held to i8 {space}* {space}*",
            f"  %{p}entries = load i8 {space}*, i8 {space}* {space}* %{p}held.p, align 8",
            f"  %{p}w.x = extractelement <3 x i32> {at}, i64 0",
            f"  %{p}w.y = extractelement <3 x i32> {at}, i64 1",
            f"  %{p}w.z = extractelement <3 x i32> {at}, i64 2",
            f"  %{p}most.l = zext i32 %{p}most to i64",
            f"  %{p}tasks.l = zext i32 %{p}tasks to i64",
            f"  %{p}all = mul nuw i64 %{p}most.l, %{p}tasks.l",
            f"  %{p}one.a = icmp ule i64 %{p}all, {LAUNCH_GROUPS}",
            f"  %{p}one.b = icmp ule i32 %{p}most, {CHILD_ROW}",
            f"  %{p}one.c = icmp ule i32 %{p}tasks, {LAUNCH_ROWS}",
            f"  %{p}one.d = and i1 %{p}one.a, %{p}one.b",
            f"  %{p}one = and i1 %{p}one.d, %{p}one.c",
            f"  br i1 %{p}one, label %{p}whole, label %{p}rows", "",
            f"{p}whole:",
            f"  br label %{p}task", "",
            f"{p}rows:",
            f"  %{p}wide = icmp ugt i32 %{p}most, {CHILD_ROW}",
            f"  %{p}x = select i1 %{p}wide, i32 {CHILD_ROW}, i32 %{p}most",
            f"  %{p}up = add i32 %{p}most, {CHILD_ROW - 1}",
            f"  %{p}up.s = lshr i32 %{p}up, {CHILD_ROW.bit_length() - 1}",
            f"  %{p}each = select i1 %{p}wide, i32 %{p}up.s, i32 1",
            f"  %{p}none.x = icmp eq i32 %{p}x, 0",
            f"  %{p}x.1 = select i1 %{p}none.x, i32 1, i32 %{p}x",
            f"  %{p}per = udiv i32 {LAUNCH_GROUPS}, %{p}x.1",
            f"  %{p}per.up = add i32 %{p}per, {LAUNCH_ROWS - 1}",
            f"  %{p}slices = udiv i32 %{p}per.up, {LAUNCH_ROWS}",
            f"  %{p}slice = udiv i32 %{p}per, %{p}slices",
            f"  %{p}step = mul i32 %{p}slice, %{p}slices",
            f"  %{p}begin = mul i32 %{p}launch, %{p}step",
            f"  %{p}l0 = mul i32 %{p}w.z, %{p}slice",
            f"  %{p}line = add i32 %{p}l0, %{p}w.y",
            f"  %{p}line.g = add i32 %{p}begin, %{p}line",
            f"  %{p}r.task = udiv i32 %{p}line.g, %{p}each",
            f"  %{p}r0 = mul i32 %{p}r.task, %{p}each",
            f"  %{p}r1 = sub i32 %{p}line.g, %{p}r0",
            f"  %{p}r2 = mul i32 %{p}r1, %{p}x",
            f"  %{p}r.child = add i32 %{p}r2, %{p}w.x",
            f"  br label %{p}task", "",
            f"{p}task:",
            f"  %{p}task.i = phi i32 [ %{p}w.y, %{p}whole ], [ %{p}r.task, %{p}rows ]",
            f"  %{p}child = phi i32 [ %{p}w.x, %{p}whole ], [ %{p}r.child, %{p}rows ]",
            f"  %{p}real = icmp ult i32 %{p}task.i, %{p}tasks",
            f"  %{p}task.r = select i1 %{p}real, i32 %{p}task.i, i32 0",
            f"  %{p}task.l = zext i32 %{p}task.r to i64",
            f"  %{p}offset = mul i64 %{p}task.l, {size}",
            f"  %{p}entry = getelementptr inbounds i8, i8 {space}* %{p}entries, i64 %{p}offset",
            f"  %{p}entry.g = bitcast i8 {space}* %{p}entry to <4 x i32> {space}*",
            f"  %{p}grid.4 = load <4 x i32>, <4 x i32> {space}* %{p}entry.g, align 16",
            f"  %{p}grid = shufflevector <4 x i32> %{p}grid.4, <4 x i32> undef, <3 x i32> <i32 0, i32 1, i32 2>",
            f"  %{p}g.x = extractelement <4 x i32> %{p}grid.4, i64 0",
            f"  %{p}g.y = extractelement <4 x i32> %{p}grid.4, i64 1",
            f"  %{p}g.z = extractelement <4 x i32> %{p}grid.4, i64 2",
            f"  %{p}g.xy = mul i32 %{p}g.x, %{p}g.y",
            f"  %{p}g.n = mul i32 %{p}g.xy, %{p}g.z",
            f"  %{p}has = icmp ult i32 %{p}child, %{p}g.n",
            f"  %{p}valid = and i1 %{p}has, %{p}real"]
    return code


def mesh(text, name, payload):
    """The AIR text of module ``text`` with mesh function ``name`` made one that finds its object threadgroup in the task
    record (module docstring), for a payload of ``payload`` bytes."""
    f = Function(text, name, "air.mesh")
    f.lines = _payload(f.lines, 2)
    if len(f.lines) != len(text.split("\n")):
        f = Function("\n".join(f.lines), name, "air.mesh")
    f.params, f.types = _payload(f.params, 2), _payload(f.types, 2)
    w = Wrapper(f)
    w.kept = {}
    roles = [what for what, _ in f.args]
    for what in ("air.payload", "air.mesh", *VECTORS):
        if roles.count(what) > 1:
            raise ValueError(f"more than one {what} argument")
    if "air.mesh" not in roles:
        raise ValueError("mesh function without a mesh argument")
    for index, (what, _) in enumerate(f.args):
        if what != "air.payload" and what not in VECTORS:
            w.kept[index] = w.keep(index)
    # The threads' positions and counts in the grid are of the grid the object asked for, and the launch has another.
    if THREAD_AT in roles:
        w.vector(LOCAL)
    if THREAD_AT in roles or THREADS in roles:
        w.vector(SIZE)
    words, at, p = w.vector(GRID), w.vector(AT), PREFIX
    held = roles.index("air.mesh")
    pointer, handle = f.types[held], w.kept[held]
    w.code += decode(words, at, stride(payload))
    w.code += [f"  br i1 %{p}valid, label %{p}place, label %{p}none", "",
               f"{p}place:",
               f"  %{p}flat.y = icmp ule i32 %{p}g.y, 1",
               f"  %{p}flat.z = icmp ule i32 %{p}g.z, 1",
               f"  %{p}flat = and i1 %{p}flat.y, %{p}flat.z",
               f"  br i1 %{p}flat, label %{p}line.1, label %{p}divide", "",
               f"{p}line.1:",
               f"  br label %{p}run", "",
               f"{p}divide:",
               f"  %{p}q = udiv i32 %{p}child, %{p}g.x",
               f"  %{p}q0 = mul i32 %{p}q, %{p}g.x",
               f"  %{p}d.x = sub i32 %{p}child, %{p}q0",
               f"  %{p}d.z = udiv i32 %{p}q, %{p}g.y",
               f"  %{p}q1 = mul i32 %{p}d.z, %{p}g.y",
               f"  %{p}d.y = sub i32 %{p}q, %{p}q1",
               f"  br label %{p}run", "",
               f"{p}run:",
               f"  %{p}m.x = phi i32 [ %{p}child, %{p}line.1 ], [ %{p}d.x, %{p}divide ]",
               f"  %{p}m.y = phi i32 [ 0, %{p}line.1 ], [ %{p}d.y, %{p}divide ]",
               f"  %{p}m.z = phi i32 [ 0, %{p}line.1 ], [ %{p}d.z, %{p}divide ]",
               f"  %{p}m.0 = insertelement <3 x i32> undef, i32 %{p}m.x, i64 0",
               f"  %{p}m.1 = insertelement <3 x i32> %{p}m.0, i32 %{p}m.y, i64 1",
               f"  %{p}at = insertelement <3 x i32> %{p}m.1, i32 %{p}m.z, i64 2"]
    vectors = {AT: f"%{p}at", GRID: f"%{p}grid"}
    if THREAD_AT in roles:
        w.code += [f"  %{p}th.0 = mul <3 x i32> %{p}at, {w.vector(SIZE)}",
                   f"  %{p}th = add <3 x i32> %{p}th.0, {w.vector(LOCAL)}"]
        vectors[THREAD_AT] = f"%{p}th"
    if THREADS in roles:
        w.code.append(f"  %{p}ths = mul <3 x i32> %{p}grid, {w.vector(SIZE)}")
        vectors[THREADS] = f"%{p}ths"
    values = []
    for index, (what, _) in enumerate(f.args):
        type_ = f.types[index]
        if what == "air.payload":
            w.code += [f"  %{p}payload.b = getelementptr inbounds i8, i8 addrspace(2)* %{p}entry, i64 {GRID_B}",
                       f"  %{p}payload = bitcast i8 addrspace(2)* %{p}payload.b to {type_}"]
            values.append(f"%{p}payload")
        elif what in VECTORS:
            lines, value = w.narrow(vectors.get(what) or w.vector(what), type_, f"v{index}")
            w.code += lines
            values.append(value)
        else:
            values.append(w.kept[index])
    w.code += [w.call(values), "  ret void", "",
               f"{p}none:",
               f"  call void @{SET_COUNT}({pointer} nocapture {handle}, i32 0) #{f.group('argmemonly nounwind willreturn')}",
               "  ret void"]
    declares = f.declare(SET_COUNT, f"void @{SET_COUNT}({pointer} nocapture, i32)", "argmemonly mustprogress nounwind willreturn")
    return w.text("air.mesh", f.extra, declares=declares)


def disassemble(directory, air, stem, tool):
    """(text, target triple) of the AIR module ``air``, by Apple's front end run by ``tool`` (batch.tool) in ``directory``."""
    target = triple(air)
    directory.mkdir(exist_ok=True)
    (directory / f"{stem}.air").write_bytes(air)
    tool(directory, "metal", *_front(target), "-S", "-emit-llvm", f"{stem}.air", "-o", f"{stem}.ll")
    text = (directory / f"{stem}.ll").read_text()
    if f'\ntarget triple = "{target}"\n' not in text:
        raise ValueError(f"the front end does not keep target {target}")
    return text, target


def assemble(directory, text, target, stem, tool):
    """The AIR module of disassemble()'s text, changed."""
    (directory / f"{stem}.new.ll").write_text(text)
    tool(directory, "metal", *_front(target), "-c", f"{stem}.new.ll", "-o", f"{stem}.new.air")
    data = (directory / f"{stem}.new.air").read_bytes()
    if data[:4] != b"\xde\xc0\x17\x0b" or triple(data) != target:
        raise ValueError("unexpected rewritten module")
    return data


def _front(target):
    return "-target", target, "-Xclang", "-disable-llvm-passes", "-x", "ir"


def pair(directory, object_air, object_name, mesh_air, mesh_name, declared, tool):
    """The two functions of an object pipeline rewritten: (kernel's AIR module, mesh function's, the kernel's record slot,
    payload bytes). ``declared``: the pipeline's payloadMemoryLength, None where it names none."""
    texts = {}
    for stage, air, name in ("object", object_air, object_name), ("mesh", mesh_air, mesh_name):
        texts[stage] = (*disassemble(directory, air, stage, tool), name)
    need = max(payload_bytes(text, name, f"air.{stage}") for stage, (text, _, name) in texts.items())
    if declared is not None and need > declared:
        raise ValueError(f"object payload of {need} bytes in a pipeline that names {declared}")
    payload = declared or need
    text, target, name = texts["object"]
    text, slot = kernel(text, name, payload)
    module = assemble(directory, text, target, "object", tool)
    text, target, name = texts["mesh"]
    return module, assemble(directory, mesh(text, name, payload), target, "mesh", tool), slot, payload


def compiled(chip, directory, module, name, threads, mesa, accept, tool):
    """(ISC1 recipe, code, its counts) of kernel ``name`` in AIR ``module``, by the path every kernel takes (batch.py and
    compute.reply()). ``threads``: the pipeline's maxTotalThreadsPerObjectThreadgroup, 0 for none. The counts: threads,
    threadgroup bytes, buffer slots, and the [[threadgroup(n)]] arguments."""
    import batch
    import compute
    capture, root = directory / "kernel", directory / "compiled"
    capture.mkdir()
    (capture / "object.air").write_bytes(module)
    tool(capture, "metallib", "object.air", "-o", "1-compute.metallib")
    (capture / "1.txt").write_text(f"compute {threads} multiple false stage_input None\ncompute: {name}\n")
    with redirect_stdout(io.StringIO()):
        failed = batch.main([chip, str(capture), str(root), "--mesa", str(mesa)])
    if failed:
        row, = json.loads((root / "report.json").read_text())["pipelines"]
        raise ValueError(row.get("error", "object function does not compile"))
    data = compute.reply(chip, root, "1", bytes(32), mesa, accept)[36:]
    parts = []
    while data:
        size = struct.unpack_from("<I", data)[0]
        parts.append(data[4:4 + size])
        data = data[4 + size:]
    if len(parts) != 2:
        raise ValueError("object functions with indirect command buffers are not imported on this chip (mesh_tess.md)")
    blob, code = parts
    head = struct.unpack_from(compute.HEADER, blob)
    shared, most, flags = head[8], head[14], head[19]
    buffers, textures, samplers, words = head[20:24]
    constants, arguments = head[27:29]
    at = struct.calcsize(compute.HEADER)
    slots = list(blob[at:at + 2 * buffers:2])
    plan = json.loads((root / "report.json").read_text())["pipelines"][0]["stages"]["compute"]["compute"]
    sources = {p[0] for p in plan["pointers"]} | {r["source"] for r in plan["ranges"] if r["kind"] == 5}
    check_kernel(textures or samplers, words, flags, sources, plan["constants"])
    return blob, code, dict(threads=min(most, threads or most), shared=shared, buffers=slots,
                            arguments=list(blob[len(blob) - arguments:]) if arguments else [])


def check_kernel(bound, words, flags, sources, constants):
    """Refuse, by name, a kernel that needs what a draw doesn't give it (isim_object_kernel_takes(), hk_isim_object_kernel.h).
    ``bound``: it has textures or samplers of its own; ``words``: its constexpr samplers; ``constants``: (type, index, ...)."""
    import compute
    if bound:
        raise ValueError(BOUND)
    if flags & compute.FLAG_WRITES_IMAGES:
        raise ValueError("an object function that writes textures is not imported on this chip (mesh_tess.md)")
    if (flags & ~(compute.FLAG_WRITES | compute.FLAG_READS_IMAGES) or sources - KERNEL_SOURCES
            or words and compute.HEAP_SAMPLERS not in sources
            or any(c[0] == compute.ATTRIBUTE_STRIDE or c[0] == compute.IMAGE_HEAP_INDEX and c[1] != compute.HEAP_EXTRA_SLOT
                   for c in constants)):
        raise ValueError("an object function that needs more than buffers, threadgroup memory, and textures and samplers of "
                         "argument buffers is not imported on this chip (mesh_tess.md)")


def region(blob, buffers, record, arguments, first):
    """(recipe region, buffer slots) of an OBJ1 section (KERNEL_MAGIC) for ISC1 recipe ``blob`` with ``buffers``, of which
    ``record`` is the task record, and ``arguments`` threadgroup arguments. Its buffers' bindings start at ``first``."""
    slots = [slot for slot in buffers if slot != record]
    if len(slots) + 1 != len(buffers) or first + len(slots) > RECORD_BINDING:
        raise ValueError("object kernel without its task record, or with too many buffers")
    bindings = bytes(RECORD_BINDING if slot == record else first + slots.index(slot) for slot in buffers)
    return KERNEL_MAGIC + struct.pack("<I", len(blob)) + blob + bindings + bytes(4 * len(arguments)), slots
