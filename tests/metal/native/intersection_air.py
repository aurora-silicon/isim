"""Private launch entries for linked intersection functions, as AIR.

Borealis runs one leaf program for every box or triangle of a launch
(rt_layout.md, "Native wire and launch"). Two facts that Metal's table
lookup takes care of must therefore be part of that program:

* a static two-entry bounding-box table selects its function by geometry;
* behind an instance the function is the instance's table offset plus the
  geometry's, whatever the number of functions;
* a triangle filter does not run on an opaque primitive.

Each entry calls the original functions, which Apple's compiler inlines.
The originals keep their own entry points for the pipeline's function
handles. The table and geometry order are checked at dispatch.
"""
import re

BOX_LAUNCH = "__isim_box_dispatch"
INSTANCE_BOX_LAUNCH = "__isim_instance_box_dispatch"
LAUNCHES = (BOX_LAUNCH, INSTANCE_BOX_LAUNCH, "__isim_opaque_filter")
MAX_INSTANCE_BOXES = 4  # functions of one table behind instances (Mesa ISIM_CS_MAX_LEAF_FUNCTIONS)
TRIANGLE_LAUNCH = "__isim_opaque_filter"
BOX_RESULT = "<{ i1, float }>"
PREFIX = ("origin", "direction", "min_distance", "max_distance", "primitive_id")
COMMON = ("<3 x float>", "<3 x float>", "float", "float", "i32")
STRUCT = r'%(?:"[^"]+"|[\w.$-]+)'
BOX_TAGS, INSTANCE_BOX_TAGS = '!"air.bounding_box"', '!"air.bounding_box", !"air.instancing"'
# What a box function behind an instance may ask for, each by its AIR type. The launch takes the union.
SCALARS = {"origin": "<3 x float>", "direction": "<3 x float>", "min_distance": "float", "max_distance": "float",
           "primitive_id": "i32", "geometry_id": "i32", "instance_id": "i32", "user_instance_id": "i32",
           "geometry_intersection_function_table_offset": "i32",
           "instance_intersection_function_table_offset": "i32"}
OFFSETS = ("instance_intersection_function_table_offset", "geometry_intersection_function_table_offset")
TRIANGLE_TAGS = '!"air.triangle", !"air.instancing", !"air.triangle_data"'


class Signature:
    """The typed signature and AIR argument attributes of one intersection function, never its body."""

    def __init__(self, text, name):
        self.name = name
        nodes = dict(re.findall(r"^!(\d+) = !\{(.*)\}$", text, re.M))
        roots = re.findall(r"^!air.intersection = !\{!(\d+)\}$", text, re.M)
        self.require(re.fullmatch(r"[a-zA-Z_]\w{0,254}", name, re.ASCII)
                     and name not in LAUNCHES and len(roots) == 1)
        attrs = re.fullmatch(r'(.+) \((.*)\)\* @' + name + r', !(\d+), !(\d+), (!"air\.\w+"(?:, !"air\.\w+")*)',
                             nodes.get(roots[0], ""))
        self.require(attrs)
        self.returns, self.tags = attrs[1], attrs[5]
        self.types = re.findall(r'(?:"[^"]*"|<[^>]*>|[^,<"])+', attrs[2])
        self.types = [t.strip() for t in self.types if t.strip()]
        self.structs = dict(re.findall(rf"^({STRUCT}) = type (.*)$", text, re.M))
        self.result, self.params = ([nodes.get(n, "") for n in re.findall(r"!(\d+)", nodes.get(attrs[i], ""))]
                                    for i in (3, 4))
        self.require(all(p.startswith(f"i32 {i}, ") for i, p in enumerate(self.params)))
        self.params = [p.split(", ", 1)[1] for p in self.params]
        self.triangle = self.tags == TRIANGLE_TAGS
        self.instance_box = self.tags == INSTANCE_BOX_TAGS
        self.require(self.triangle or self.instance_box or self.tags == BOX_TAGS)
        self.buffers = []

    def require(self, ok):
        if not ok:
            raise ValueError(f"unsupported signature of intersection function {self.name}")

    def filter(self):
        """Require a triangle filter of the two IDs, without buffers or barycentrics."""
        self.require(self.triangle and self.returns == "i1" and len(self.result) == 1
                     and self.result[0].startswith('!"air.accept_intersection",'))
        kinds = [p.split(",")[0] for p in self.params]
        self.require(len(set(kinds)) == len(kinds) and set(kinds) <= {'!"air.primitive_id"', '!"air.instance_id"'})
        self.require(self.types == ["i32"] * len(kinds))

    def box(self):
        """Require a bounding-box function of the whole ray and typed read-only buffers."""
        self.box_result()
        self.require(not self.instance_box and 5 <= len(self.params) <= 13 and len(self.types) == len(self.params))
        for attr, param in zip(PREFIX, self.params):
            self.require(param.startswith(f'!"air.{attr}",'))
        self.require(tuple(self.types[:5]) == COMMON)
        self.buffers = [self.buffer(*b) for b in zip(self.params[5:], self.types[5:])]

    def box_result(self):
        self.require(not self.triangle and self.returns == BOX_RESULT)
        self.require(len(self.result) == 2 and self.result[0].startswith('!"air.accept_intersection",')
                     and self.result[1].startswith('!"air.distance",'))

    def buffer(self, param, kind):
        """(index, AIR type, attributes) of a read-only device or constant buffer argument.

        The leaf gets the buffer's address, so what it points at matters to the function alone."""
        slot = re.fullmatch(r'!"air.buffer", (?:!"air.buffer_size", i32 \d+, )?!"air.location_index", i32 (\d+), i32 1, '
                            r'!"air.(\w+)", !"air.address_space", i32 ([12]), .*', param)
        self.require(slot and int(slot[1]) < 31 and kind.endswith(f" addrspace({slot[3]})*"))
        if slot[2] != "read":
            raise ValueError(f"intersection function {self.name} writes table buffer {slot[1]}: unsupported")
        # Reflection of the struct's members, a node of the function's own module.
        param = re.sub(r'!"air.struct_type_info", !\d+, ', "", param)
        self.require(not re.search(r"!\d", param))
        return int(slot[1]), kind, param

    def behind_instance(self):
        """The arguments of a bounding-box function behind an instance: [(scalar or buffer index, type, attributes)]."""
        self.box_result()
        self.require(self.instance_box and len(self.types) == len(self.params))
        args = []
        for param, kind in zip(self.params, self.types):
            name = re.match(r'!"air\.(\w+)"', param)
            self.require(name)
            if name[1] not in SCALARS and name[1] != "buffer":
                raise ValueError(f"unsupported {name[1]} argument of intersection function {self.name}")
            args.append((name[1], kind, param) if name[1] in SCALARS else self.buffer(param, kind))
            self.require(SCALARS.get(name[1], kind) == kind)
        self.require(len({a[0] for a in args}) == len(args))
        return args


def structs(signatures, types):
    """The definitions of every named struct that the types mention, themselves or through another."""
    known, todo = {}, list(types)
    while todo:
        for name in re.findall(STRUCT, todo.pop()):
            bodies = {s.structs[name] for s in signatures if name in s.structs}
            if len(bodies) != 1:
                raise ValueError(f"intersection functions define {name[1:]} differently")
            if name not in known:
                known[name], = bodies
                todo.append(known[name])
    return [f"{name} = type {body}" for name, body in known.items()]


def header(text):
    """The compiler's own target, ABI and version lines of a module."""
    prefix, _, tail = text.partition("!llvm.module.flags = ")
    settings, _, _ = tail.partition("!air.intersection = ")
    values = dict(re.findall(r"^!(\d+) = !\{(.*)\}$", tail, re.M))
    ids = sorted(set(re.findall(r"!(\d+)", settings)), key=int)
    if not ids or any(n not in values or int(n) >= 100 for n in ids):
        raise ValueError("unsupported intersection AIR module flags")
    return (re.findall("^target .*$", prefix, re.M) + ["!llvm.module.flags = " + settings]
            + ["!" + n + " = !{" + values[n] + "}" for n in ids])


def annotate(entry, returns, types, result, attributes, tags):
    """The intersection annotation of a generated entry."""
    first = 102 + len(result)
    params = first + 1
    nodes = [f"!{first} = !{{" + ", ".join(f"!{params + i}" for i in range(len(attributes))) + "}"]
    nodes += [f"!{params + i} = !{{i32 {i}, {a}}}" for i, a in enumerate(attributes)]
    return (["!air.intersection = !{!100}",
             f"!100 = !{{{returns} ({', '.join(types)})* @{entry}, !101, !{first}, {tags}}}",
             "!101 = !{" + ", ".join(f"!{102 + i}" for i in range(len(result))) + "}"]
            + [f"!{102 + i} = !{{{r}}}" for i, r in enumerate(result)] + nodes)


def dispatcher(signatures, sources):
    """The launch entry of a static two-entry bounding-box table."""
    if len(signatures) != 2 or len({s.name for s in signatures}) != 2:
        raise ValueError("unsupported multi-slot intersection function table")
    for s in signatures:
        s.box()
    buffers = [b for s in signatures for b in s.buffers]
    if len(buffers) > 8 or len({b[0] for b in buffers}) != len(buffers):
        raise ValueError("overlapping or excessive intersection table buffers")
    module = header(sources[0])
    if module != header(sources[1]):
        raise ValueError("incompatible intersection AIR modules")
    types = [*COMMON, *(b[1] for b in buffers), "i32"]
    params = [f"{t} %{i}" for i, t in enumerate(types)]
    lines, blocks = structs(signatures, types), []
    start = len(COMMON)
    for i, s in enumerate(signatures):
        indices = [*range(len(COMMON)), *range(start, start + len(s.buffers))]
        start += len(s.buffers)
        lines.append(f"declare {BOX_RESULT} @{s.name}({', '.join(types[j] for j in indices)})")
        blocks += [f"entry{i}:", f"  %r{i} = call {BOX_RESULT} @{s.name}({', '.join(params[j] for j in indices)})",
                   f"  ret {BOX_RESULT} %r{i}"]
    lines += [f"define {BOX_RESULT} @{BOX_LAUNCH}({', '.join(params)}) {{",
              f"  %first = icmp eq i32 %{len(types) - 1}, 0",
              "  br i1 %first, label %entry0, label %entry1", *blocks, "}"]
    attributes = [*signatures[0].params[:5], *(b[2] for b in buffers),
                  '!"air.geometry_id", !"air.arg_type_name", !"uint", !"air.arg_name", !"geometry"']
    lines += annotate(BOX_LAUNCH, BOX_RESULT, types, signatures[0].result, attributes, '!"air.bounding_box"')
    return "\n".join(module + lines) + "\n"


def instance_dispatcher(signatures, sources):
    """The launch entry of bounding-box functions behind instances.

    Metal calls the function at the instance's table offset plus the geometry's. Both come from the
    structure's records (rt_layout.md, "Boxes behind an instance"). An index past the table accepts
    nothing: Metal leaves it undefined."""
    if not 1 <= len(signatures) <= MAX_INSTANCE_BOXES or len({s.name for s in signatures}) != len(signatures):
        raise ValueError(f"unsupported intersection function table: 1 to {MAX_INSTANCE_BOXES} distinct "
                         "bounding-box functions behind an instance")
    module = header(sources[0])
    if any(header(s) != module for s in sources[1:]):
        raise ValueError("incompatible intersection AIR modules")
    args = {}  # the union, in order: scalar or buffer index -> (position, type, attributes)
    calls = []
    for s in signatures:
        call = s.behind_instance()
        for key, kind, attributes in call:
            at, known, _ = args.setdefault(key, (len(args), kind, attributes))
            if known != kind:
                raise ValueError(f"intersection functions read table buffer {key} as different types")
        calls.append(call)
    if sum(isinstance(k, int) for k in args) > 8:
        raise ValueError("overlapping or excessive intersection table buffers")
    for name in OFFSETS:
        args.setdefault(name, (len(args), "i32", f'!"air.{name}", !"air.arg_type_name", !"uint", '
                                                 f'!"air.arg_name", !"{name.split("_")[0]}_offset"'))
    types = [t for _, t, _ in args.values()]
    lines, cases, blocks = structs(signatures, types), [], []
    for i, (s, call) in enumerate(zip(signatures, calls)):
        lines.append(f"declare {BOX_RESULT} @{s.name}({', '.join(kind for _, kind, _ in call)})")
        values = ", ".join(f"{kind} %{args[key][0]}" for key, kind, _ in call)
        cases.append(f"i32 {i}, label %entry{i}")
        blocks += [f"entry{i}:", f"  %r{i} = call {BOX_RESULT} @{s.name}({values})", f"  ret {BOX_RESULT} %r{i}"]
    lines += [f"define {BOX_RESULT} @{INSTANCE_BOX_LAUNCH}({', '.join(f'{t} %{i}' for i, t in enumerate(types))}) {{",
              f"  %index = add i32 %{args[OFFSETS[0]][0]}, %{args[OFFSETS[1]][0]}",
              f"  switch i32 %index, label %none [{' '.join(cases)}]", *blocks,
              "none:", f"  ret {BOX_RESULT} zeroinitializer", "}"]
    lines += annotate(INSTANCE_BOX_LAUNCH, BOX_RESULT, types, signatures[0].result,
                      [a for _, _, a in args.values()], INSTANCE_BOX_TAGS)
    return "\n".join(module + lines) + "\n"


def opaque_filter(signature, source):
    """The launch entry of a triangle filter: accept an opaque primitive, else ask the function.

    air.opaque_primitive is the opacity Apple's leaf computes from the forced
    opacity, the instance options and the geometry. The filter has no side effects, so
    evaluating it on an opaque primitive is invisible."""
    signature.filter()
    types = [*["i32"] * len(signature.params), "i1"]
    args = ", ".join(f"i32 %{i}" for i in range(len(signature.params)))
    params = args + (", " if args else "") + "i1 %opaque"
    lines = [f"declare i1 @{signature.name}({', '.join(types[:-1])})",
             f"define i1 @{TRIANGLE_LAUNCH}({params}) {{",
             f"  %accept = call i1 @{signature.name}({args})",
             "  %result = or i1 %accept, %opaque", "  ret i1 %result", "}"]
    attributes = [*signature.params,
                  '!"air.opaque_primitive", !"air.arg_type_name", !"bool", !"air.arg_name", !"opaque"']
    lines += annotate(TRIANGLE_LAUNCH, "i1", types, signature.result, attributes, TRIANGLE_TAGS)
    return "\n".join(header(source) + lines) + "\n"


def launch(names, sources):
    """(entry name, AIR text) of the private launch entry, or None where the sole function is its own."""
    if not names or len(sources) != len(names):
        raise ValueError("unsupported multi-slot intersection function table")
    signatures = [Signature(text, name) for text, name in zip(sources, names)]
    if len({s.tags for s in signatures}) != 1:
        raise ValueError("unsupported intersection function table of functions of different kinds")
    if signatures[0].instance_box:
        return INSTANCE_BOX_LAUNCH, instance_dispatcher(signatures, sources)
    if len(names) > 2:
        raise ValueError("unsupported multi-slot intersection function table")
    if len(names) == 2:
        return BOX_LAUNCH, dispatcher(signatures, sources)
    if signatures[0].triangle:
        return TRIANGLE_LAUNCH, opaque_filter(signatures[0], sources[0])
    return None


def link(out, names, tool):
    """Write {entry}.air beside the linked modules and return the entry's name, if one is needed."""
    metal = ("metal", "-x", "ir", "-target", "air64-apple-ios26.0-simulator")
    sources = []
    for i in range(len(names)):
        tool(out, *metal, "-S", "-emit-llvm", f"linked{i}.air", "-o", f"linked{i}.ll")
        sources.append((out / f"linked{i}.ll").read_text())
    entry = launch(names, sources)
    if entry is None:
        return None
    name, text = entry
    (out / f"{name}.ll").write_text(text)
    tool(out, *metal, "-c", f"{name}.ll", "-o", f"{name}.air")
    return name
