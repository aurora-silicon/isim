"""A fragment function with [[threadgroup(n)]] arguments, which are the memory of its own tile (tile.md, "Threadgroup
memory in a draw").

The runtime keeps the threadgroup memory of every tile of a pass in one buffer, because tile functions with such memory
run as kernels between two renderings (tile_air.py). So the fragment function reads and writes that buffer: its AIR is
rewritten to take device pointers, and a wrapper of the same name works out the place of the fragment's tile from its
position. The wrapper takes one constant buffer more, WORDS below, which the runtime fills for the pass and the
arguments' places at the draw. What is not known here is refused by name.
"""
import re
from struct import pack

from tile_air import BARRIER_CALL, MAX_BUFFERS, Code, assemble, buffer_node, disassemble, nodes_of, split

MAGIC, VERSION = b"TMEM", 1
BODY = "__isim_fragment_body"
# The constant buffer: u32 log2 of the tile's width, u32 tiles across the pass, u32 bytes from one tile's memory to the
# next one's, u32 log2 of the tile's height, then for each argument the u64 address of its place in the first tile's
# memory. A tile is not square in a pass with four samples a pixel: 32x16.
SHIFT_X, ACROSS, EACH, SHIFT_Y, ADDRESSES = range(5)
WORDS_T = "i32 addrspace(2)*"
POSITION = ('!"air.position", !"air.center", !"air.no_perspective", !"air.arg_type_name", !"float4", '
            '!"air.arg_name", !"isim_position"')
MEMORY_NODE = re.compile(r'!"air\.buffer", !"air\.location_index", i32 (\d+), i32 1, !"air\.\w+", '
                         r'!"air\.address_space", i32 3, (?!!"air\.raster_order_group")')
FENCE_CALL = re.compile(r"(call void @air\.atomic\.fence\(i32 )(\d+)(, i32 \d+, i32 \d+\))")
# An access with a scope: 1 is the threadgroup's, 2 the device's (metal_atomic).
LOCAL_ATOMIC = re.compile(r"(@air\.atomic)\.local(\.[\w.]+\([^\n]*, i32 )1(, i1 (?:true|false)\))")


def refuse(what):
    raise ValueError(f"fragment function with threadgroup memory: {what}")


def rewrite(text, name):
    """(AIR text, the constant buffer's slot, [threadgroup argument slots]) of a fragment function's AIR text."""
    nodes = nodes_of(text)
    roots = [(n, m) for n, m in ((n, re.fullmatch(r"(.*)\* @" + re.escape(name) + r", !(\d+), !(\d+)", node))
                                 for n, node in nodes.items()) if m]
    listed = re.findall(r"^!air\.fragment = !\{(.*)\}$", text, re.M)
    found = list(re.finditer(r"^define ([^@\n]*)@" + re.escape(name) + r"\(([^\n]*)\)([^()\n]*)\{\n(.*?)^\}\n", text,
                             re.M | re.S))
    if len(roots) != 1 or len(found) != 1 or listed != [f"!{roots[0][0]}"]:
        refuse("its definition is not the one known")
    (root, m), define = roots[0], found[0]
    returns, types = _signature(m[1])
    params, kinds = split(define[2]), split(types)
    inputs = [nodes[n] for n in re.findall(r"!(\d+)", nodes[m[3]])]
    if len(params) != len(kinds) or len(inputs) != len(kinds) or not all(
            node.startswith(f"i32 {i}, ") for i, node in enumerate(inputs)):
        refuse("its annotation is not the one known")
    if re.search(r"^@[^\n]* addrspace\(3\) ", text, re.M):
        refuse("threadgroup memory of its own")
    memory, wrapper, passed, used, position = [], [], [], set(), None
    for i, (kind, param, node) in enumerate(zip(kinds, params, inputs)):
        node = node.split(", ", 1)[1]
        plain = re.fullmatch(r"(.*) %[\w.]+", param)
        if not plain:
            refuse("its definition is not the one known")
        if kind.endswith("addrspace(3)*"):
            slot = MEMORY_NODE.match(node)
            if not slot:
                refuse("a threadgroup argument that is an array, has a raster order group or depends on a function "
                       "constant")
            passed.append((kind.replace("addrspace(3)", "addrspace(1)"), None))
            memory.append((int(slot[1]), i, node))
            continue
        if '"air.location_index"' in node and not re.search(r'!"air\.(?:texture|sampler)"', node):
            slots = re.search(r'!"air\.location_index", i32 (\d+), i32 (\d+)', node)
            if not slots:
                refuse("a buffer argument of unknown slot")
            used |= set(range(int(slots[1]), int(slots[1]) + int(slots[2])))
        if node.startswith('!"air.position"'):
            if kind != "<4 x float>":
                refuse(f"a position of type {kind}")
            position, node = f"%a{i}", node.replace(', !"air.arg_unused"', "")
        wrapper.append((kind, node, f"{plain[1]} %a{i}"))
        passed.append((kind, f"%a{i}"))
    if not memory:
        refuse("no such argument found")
    free = [i for i in reversed(range(MAX_BUFFERS)) if i not in used]
    if not free:
        refuse("no buffer slot left beside its own")
    wrapper.append((WORDS_T, buffer_node(free[0], 2, "read", 4, "uint", "isim_tile"), f"{WORDS_T} nocapture readonly %words"))
    if position is None:
        wrapper.append(("<4 x float>", POSITION, "<4 x float> %position"))
        position = "%position"

    code = Code()
    x, y = (code.let(f"call i32 @air.convert.u.i32.f.f32(float {lane}) nounwind readnone willreturn")
            for lane in [code.let(f"extractelement <4 x float> {position}, i64 {i}") for i in (0, 1)])
    x, y = code.let(f"lshr i32 {x}, {code.word(SHIFT_X)}"), code.let(f"lshr i32 {y}, {code.word(SHIFT_Y)}")
    tile = code.let(f"add i32 {code.let(f'mul i32 {y}, {code.word(ACROSS)}')}, {x}")
    offset = code.wide(code.let(f"mul i32 {tile}, {code.word(EACH)}"))
    # An argument the function never touches needs no memory (the runtime asks for none).
    arguments, given = [], {}
    for slot, i, node in memory:
        kind = passed[i][0]
        if '!"air.arg_unused"' in node:
            given[i] = "undef"
            continue
        at = code.let(f"getelementptr inbounds i32, {WORDS_T} %words, i64 {ADDRESSES + 2 * len(arguments)}")
        at = code.let(f"load i64, i64 addrspace(2)* {code.let(f'bitcast {WORDS_T} {at} to i64 addrspace(2)*')}, align 8")
        given[i] = code.let(f"inttoptr i64 {code.let(f'add i64 {at}, {offset}')} to {kind}")
        arguments.append(slot)
    call = f"call {returns} @{BODY}({', '.join(f'{kind} {given.get(i, value)}' for i, (kind, value) in enumerate(passed))})"
    if returns == "void":
        code.put(call)
        code.put("ret void")
    else:
        code.put(f"ret {returns} {code.let(call)}")

    group = re.search(r"#(\d+)", define[3])
    attributes = re.search(rf"^attributes #{group[1]} = \{{(.*)\}}$", text, re.M) if group else None
    if not attributes:
        refuse("its definition is not the one known")
    # The body reaches memory through its arguments alone, the wrapper through an address it loads.
    own = 1 + max(map(int, re.findall(r"^attributes #(\d+) = ", text, re.M)))
    kept = "nounwind" + "".join(re.findall(r' "[^"]*"="[^"]*"| "no-builtins"', attributes[1]))
    outer = code.function(f"define {returns} @{name}({', '.join(p for *_, p in wrapper)}) local_unnamed_addr #{own}")
    text = (text[:define.start()] + f"define internal {define[1]}@{BODY}({define[2]}){define[3]}alwaysinline {{\n{define[4]}}}\n\n"
            + outer + "\n" + text[define.end():] + f"\nattributes #{own} = {{ {kept} }}\n")
    if not re.search(r"^declare i32 @air\.convert\.u\.i32\.f\.f32\(", text, re.M):
        text = text.replace(outer, outer + "\ndeclare i32 @air.convert.u.i32.f.f32(float) nounwind readnone willreturn\n", 1)
    text = _device(text)

    first = 1 + max(map(int, nodes))
    lines = [f"!{first} = !{{" + ", ".join(f"!{first + 1 + i}" for i in range(len(wrapper))) + "}"]
    lines += [f"!{first + 1 + i} = !{{i32 {i}, {node}}}" for i, (_, node, _) in enumerate(wrapper)]
    line = f"!{root} = !{{{returns} ({', '.join(kind for kind, *_ in wrapper)})* @{name}, !{m[2]}, !{first}}}"
    text = re.sub(rf"^!{root} = .*$", lambda _: line, text, count=1, flags=re.M)
    return text.rstrip("\n") + "\n" + "\n".join(lines) + "\n", free[0], arguments


def _signature(kind):
    """(return type, the parameter types' text) of an AIR function type."""
    depth = 0
    for i in reversed(range(len(kind))):
        depth += (kind[i] in ")]}>") - (kind[i] in "([{<")
        if not depth:
            if kind[-1:] == ")" and kind[i] == "(" and kind[i - 1:i] == " ":
                return kind[:i - 1], kind[i + 1:-1]
            break
    refuse("its annotation is not the one known")


def _device(text):
    """The module with its threadgroup pointers as device pointers: accesses, atomics, copies, fences and barriers."""
    text = LOCAL_ATOMIC.sub(r"\1.global\g<2>2\3", text)
    text = re.sub(r"^(declare [^\n]*@air\.atomic)\.local\.", r"\1.global.", text, flags=re.M)
    text = re.sub(r"@llvm\.[\w.]+", lambda m: m[0].replace("p3i8", "p1i8"), text).replace("addrspace(3)", "addrspace(1)")
    for call in (BARRIER_CALL, FENCE_CALL):
        text = call.sub(lambda m: f"{m[1]}{int(m[2]) | 1 if int(m[2]) & 2 else m[2]}{m[3]}", text)
    # A function declared for both kinds of memory is one function now.
    seen = set()

    def once(m):
        fresh = m[1] not in seen
        seen.add(m[1])
        return m[0] if fresh else ""
    text = re.sub(r"^declare [^@\n]*(@[\w.]+)\([^\n]*\n", once, text, flags=re.M)
    left = re.search(r"@air\.(?:atomic\.local|wg)\.[\w.]*|@llvm\.[\w.]*p3[\w.]*", text)
    if left:
        refuse(f"a call of {left[0]}")
    return text


def part(slot, arguments):
    """The reply's last part: "TMEM", u8 version, u8 fragment buffer slot of the constant buffer, u8 count of
    threadgroup arguments, then the u8 slot of each, in the order of their addresses."""
    return MAGIC + pack("<BBB", VERSION, slot, len(arguments)) + bytes(arguments)


def reply(capture, compile_again):
    """The reply to a render or mesh request whose fragment function has threadgroup memory: compile_again()'s, for the
    request in the directory it is given with the rewritten function, then a u32 length and part()."""
    from batch import stage_air
    from meshcull import triple
    text = (capture / "1.txt").read_text()
    if "\nfrag_linked: " in text or (capture / "1-dylib.metallibs").exists():
        refuse("beside linked functions or dynamic libraries")
    name, = re.findall(r"^frag: (.+)$", text, re.M)
    module = stage_air((capture / "1-frag.metallib").read_bytes(), "fragment", name)
    work = capture.parent / "tile-draw"
    text, slot, arguments = rewrite(disassemble(work, module), name)
    own = work / "capture"
    own.mkdir(mode=0o700)
    for file in capture.iterdir():
        (own / file.name).write_bytes(file.read_bytes())
    (own / "1-frag.metallib").write_bytes(assemble(work, "fragment", text, triple(module)))
    data, last = compile_again(own), part(slot, arguments)
    return data + pack("<I", len(last)) + last
