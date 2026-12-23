"""meshlayer.py: a mesh function's layers and viewports as a word of its vertices.

The rewritten function is not compared as text but by what it draws: a small interpreter runs a threadgroup of the function
before and after, its threads in more than one order between barriers, and drawn() reduces both to the corners, records, layers
and viewports of the primitives."""
import re
import struct
import unittest

import meshlayer
from meshcull import BARRIER_CALL, METADATA, _split

BITS = {"i1": 1, "i8": 8, "i16": 16, "i32": 32, "i64": 64}
NAME = r"%[-\w.$]+"


class Array(dict):
    """A threadgroup array of ``length`` elements by path (0, place). A pointer outside it is an error, read or written."""
    def __init__(self, length):
        self.length = length


def inside(pointer):
    root, path = pointer
    if isinstance(root, Array) and None not in path:
        assert len(path) == 2 and path[0] == 0 and 0 <= path[1] < root.length, f"element {path} of an array of {root.length}"
    return pointer


class Threadgroup:
    """One threadgroup of mesh function ``name`` of an AIR module's text. ``buffers``: a list of values by buffer index; ``group``:
    the threadgroup's position. A value nobody wrote is None, and what is computed from it is None."""

    def __init__(self, text, name, threads, buffers=(), group=0, reverse=False):
        lines = text.split("\n")
        at = next(i for i, l in enumerate(lines) if re.match(r"^define .*@" + re.escape(name) + r"\(", l))
        end = next(i for i in range(at, len(lines)) if lines[i] == "}")
        params = _split(lines[at][lines[at].index("(") + 1:lines[at].rindex(") ")])
        meta = {m[1]: _split(m[3]) for m in map(METADATA.match, lines) if m}
        root = next(meta[r] for r in meta["!air.mesh"] if f"@{name}" in meta[r][0])
        kinds = {int(meta[a][0].split()[1]): meta[a] for a in meta[root[2]]}
        self.outputs, self.memory, self.threads = {}, {}, threads
        for m in filter(None, (re.match(r"^(@[-\w.$]+) = .*addrspace\(3\) global \[(\d+) x ", l) for l in lines)):
            self.memory[m[1]] = Array(int(m[2]))
        self.blocks, label = {}, f"%{sum(bool(re.fullmatch(r'%\d+', p.split()[-1])) for p in params)}"
        self.entry = None
        for line in lines[at + 1:end]:
            line = line.split(" ;")[0].rstrip()
            m = re.match(r"^([-\w.$]+):", line)
            if m:
                label = f"%{m[1]}"
            elif line.strip():
                self.entry = self.entry or label
                self.blocks.setdefault(label, []).append(line.strip())
        running = []
        for t in range(threads):
            values = {}
            for k, p in enumerate(params):
                kind = kinds[k][1].strip('!"')
                if kind == "air.mesh":
                    v = "mesh"
                elif kind == "air.buffer":
                    v = (tuple(buffers[int(kinds[k][3].split()[1])]), (0,))
                else:
                    v = {"air.thread_index_in_threadgroup": t, "air.threads_per_threadgroup": threads,
                         "air.threadgroup_position_in_grid": group}[kind]
                values[p.split()[-1]] = v
            running.append(self.thread(values))
        while running:
            order = list(reversed(running)) if reverse else running
            going = [t for t in order if next(t, None) == "barrier"]
            if going and len(going) != len(running):
                raise AssertionError("a barrier that some threads do not reach")
            running = [t for t in running if t in going]

    def value(self, values, ty, text):
        text = text.strip()
        if text.startswith("%"):
            return values[text]
        if text in ("undef", "poison"):
            return None
        if text in ("true", "false"):
            return int(text == "true")
        if text.startswith("@"):
            return (self.memory[text], (0,))
        if text == "zeroinitializer":
            return (0,) * int(re.match(r"<(\d+)", ty)[1])
        if text.startswith("<"):
            return tuple(self.value(values, *i.split(None, 1)) for i in _split(text[1:-1]))
        return int(text) & (1 << BITS[ty]) - 1 if ty in BITS else float(text)

    def typed(self, values, text):
        """The value of "type value"."""
        m = re.match(r"^(<[^>]*>(?: addrspace\(\d+\)\*)?|\[.*?\] addrspace\(\d+\)\*|[^\s(\[]+(?: addrspace\(\d+\)\*+)?)\s+(?:nocapture |noundef )*(.*)$", text)
        return self.value(values, m[1], m[2])

    def thread(self, values):
        before, block = None, self.entry
        while True:
            fresh = {}
            for line in self.blocks[block]:
                m = re.match(rf"^({NAME}) = phi (\w+) (.*)$", line)
                if not m:
                    break
                for v, source in re.findall(r"\[ ([^,]+), (%[-\w.$]+) \]", m[3]):
                    if source == before:
                        fresh[m[1]] = self.value(values, m[2], v)
                assert m[1] in fresh, line
            values.update(fresh)
            for line in self.blocks[block]:
                if " = phi " in line:
                    continue
                if line == "ret void":
                    return
                m = re.match(rf"^br (?:label ({NAME})|i1 (\S+), label ({NAME}), label ({NAME}))$", line)
                if m:
                    taken = 1 if m[1] else self.value(values, "i1", m[2])
                    assert taken is not None, "a branch on a value nobody wrote"
                    before, block = block, m[1] or (m[3] if taken else m[4])
                    break
                if "@air.wg.barrier(" in line:
                    yield "barrier"
                    continue
                m = re.match(rf"^({NAME}) = (.*)$", line)
                if m:
                    values[m[1]] = self.operation(values, m[2])
                else:
                    self.effect(values, line)

    def effect(self, values, line):
        m = re.match(r"^store (.*), align \d+", line)
        if m:
            what, where = _split(m[1])
            pointer = inside(self.typed(values, where))
            if None not in pointer[1]:
                pointer[0][pointer[1]] = self.typed(values, what)
            return
        m = re.match(r"^(?:tail )?call void @air\.set_(\w+)_mesh[\w.]*\((.*)\) #\d+$", line)
        assert m, line
        _, *args = [self.typed(values, a) for a in _split(m[2])]
        self.outputs.setdefault(m[1], {})[tuple(args[:-1])] = args[-1]

    def operation(self, values, text):
        v = lambda ty, t: self.value(values, ty, t)
        m = re.match(r"^getelementptr (?:inbounds )?(.*)$", text)
        if m:
            _, pointer, *steps = _split(m[1])
            root, path = self.typed(values, pointer)
            steps = [self.typed(values, s) for s in steps]
            return root, (None,) if None in steps else (path[0] + steps[0], *path[1:], *steps[1:])
        m = re.match(r"^load .*?, (.*), align \d+", text)
        if m:
            root, path = inside(self.typed(values, m[1]))
            return None if None in path else root.get(path) if isinstance(root, dict) else root[path[0]]
        m = re.match(r"^icmp (\w+) (\w+) (\S+), (\S+)$", text)
        if m:
            a, b = v(m[2], m[3]), v(m[2], m[4])
            if None in (a, b):
                return None
            return int({"ult": a < b, "ule": a <= b, "ugt": a > b, "eq": a == b, "ne": a != b}[m[1]])
        m = re.match(r"^(add|sub|mul|and|or|xor|shl|lshr|udiv|urem) (?:nuw |nsw |exact )*(\w+) (\S+), (\S+)$", text)
        if m:
            a, b = v(m[2], m[3]), v(m[2], m[4])
            if None in (a, b):
                return None
            r = {"add": a + b, "sub": a - b, "mul": a * b, "and": a & b, "or": a | b, "xor": a ^ b, "shl": a << b, "lshr": a >> b,
                 "udiv": a // max(b, 1), "urem": a % max(b, 1)}[m[1]]
            return r & (1 << BITS[m[2]]) - 1
        m = re.match(r"^(zext|trunc|bitcast) (\w+) (\S+) to (\w+)$", text)
        if m:
            a = v(m[2], m[3])
            return a if a is None or m[1] == "zext" else ("bits", a) if m[1] == "bitcast" else a & (1 << BITS[m[4]]) - 1
        m = re.match(r"^select i1 (\S+), (.*)$", text)
        if m:
            cond, arms = v("i1", m[1]), _split(m[2])
            return None if cond is None else self.typed(values, arms[0 if cond else 1])
        m = re.match(r"^insertelement (.*)$", text)
        if m:
            vector, item, place = _split(m[1])
            whole = self.typed(values, vector) or (None,) * int(re.match(r"<(\d+)", vector)[1])
            at = self.typed(values, place)
            return whole[:at] + (self.typed(values, item),) + whole[at + 1:]
        m = re.match(r"^(?:tail )?call (?:fast )?float @air\.convert\.f\.f32\.u\.i32\((.*)\) #\d+$", text)
        if m:
            a = self.typed(values, m[1])
            return None if a is None else float(a)
        raise AssertionError(f"the interpreter does not know: {text}")


def drawn(group, corners, words=False, data=None, layered=True):
    """What a threadgroup draws: for each primitive its corners (every vertex output), its record, its layer and its viewport.
    ``words``: they are in the first clip distance of the vertices, and in the primitive data named ``data`` too, where a layer
    may differ from the word when not ``layered``."""
    out = group.outputs
    primitives = []
    for p in range(out["primitive_count"][()]):
        vertices, found = [], set()
        for corner in range(corners):
            at = out["index"][(corners * p + corner,)]
            vertex = {"position": out["position"][(at,)]}
            for kind in ("vertex_data", "clip_distance", "point_size"):
                for key, value in out.get(kind, {}).items():
                    if key[-1] == at:
                        vertex[kind, *key[:-1]] = value
            if words:
                bits = vertex.pop(("clip_distance", 0))
                found.add(bits[1])
                clips = {k: x for k, x in vertex.items() if k[0] == "clip_distance"}
                for k in clips:
                    del vertex[k]
                vertex.update({(k[0], k[1] - 1): x for k, x in clips.items()})
            vertices.append(sorted(vertex.items(), key=str))
        record = {k: x for (k, q), x in out.get("primitive_data", {}).items() if q == p}
        if words:
            assert len(found) == 1, f"primitive {p} has corners with different words {found}"
            word, = found
            index = word & 0xFFFF, word >> 16
            for k, place in (data or {}).items():
                own = min(record.pop(place), 0xFFFF)
                assert own == index[k] or (k == 0 and not layered), "the primitive's own index differs from its word"
        else:
            index = tuple(min(out.get(k, {}).get((p,), 0), 0xFFFF) for k in ("render_target_array_index", "viewport_array_index"))
        primitives.append((vertices, record, *index))
    return primitives


# The module is written by hand for this test and has only what meshlayer.py reads: it is no compiler's output, and no compiler
# would take it. Thread t sets corner t of a fan of triangles (0, t + 1, t + 2), then triangle t.
MESH = "%mesh addrspace(7)*"
LAYER, VIEWPORT = "air.set_render_target_array_index_mesh", "air.set_viewport_array_index_mesh"
ARGUMENTS = ((MESH, "%m", '!"air.mesh", !3'), ("i32", "%t", '!"air.thread_index_in_threadgroup"'),
             ("i32", "%g", '!"air.threadgroup_position_in_grid"'),
             ("i32 addrspace(2)*", "%few", '!"air.@FEW@", !"air.location_index", i32 0, i32 1, !"air.read"'),
             ("i32 addrspace(1)*", "%many", '!"air.buffer", !"air.location_index", i32 1, i32 1, !"@ACCESS@"'))
EDGES = '!{!"air.clip_distance", !"air.clip_distance_array_size", i32 %d, !"air.arg_name", !"edge"}'


def call(output, *args):
    return f"  call void @air.set_{output}({', '.join((MESH + ' %m', *args))}) #1"


def module(statements, count=2, clips=0, access="air.read", few="buffer", reach=None):
    """An AIR module with mesh function ms, whose triangles run ``statements`` (they choose the layer and the viewport). ``count``:
    the most triangles of its type, and how many it draws; ``clips``: the clip distances of a corner; ``access``: of the device
    buffer %many; ``few``: the kind of the constant buffer %few; ``reach``: how many threads set corners and triangles."""
    signature = ", ".join(f"{ty} {name}" for ty, name, _ in ARGUMENTS)
    body = ["start:", call("primitive_count_mesh", f"i32 {count}"),
            f"  %draws.corner = icmp ult i32 %t, {reach or 4}", "  br i1 %draws.corner, label %corner, label %more",
            "corner:", "  %x = call float @air.convert.f.f32.u.i32(i32 %t) #1",
            "  %place = insertelement <4 x float> <float 0.0, float -2.0, float 0.25, float 1.0>, float %x, i32 0",
            call("position_mesh", "i32 %t", "<4 x float> %place"), call("vertex_data_mesh.f32", "i32 0", "i32 %t", "float %x"),
            *(call("clip_distance_mesh", f"i32 {k}", "i32 %t", f"float {k}.5" if k else "float %x") for k in range(clips)),
            "  br label %more",
            "more:", "  %way = phi i32 [ 1, %start ], [ 2, %corner ]", "  %either.way = phi i32 [ %g, %start ], [ %g, %corner ]",
            f"  %draws.triangle = icmp ult i32 %t, {reach or count}", "  br i1 %draws.triangle, label %triangle, label %idle",
            "triangle:", "  %hub = mul i32 %t, 3", "  %left = add i32 %hub, 1", "  %right = add i32 %hub, 2",
            "  %corner.left = add i32 %t, 1", "  %corner.right = add i32 %t, 2",
            "  %left.index = trunc i32 %corner.left to i8", "  %right.index = trunc i32 %corner.right to i8",
            call("index_mesh", "i32 %hub", "i8 0"), call("index_mesh", "i32 %left", "i8 %left.index"),
            call("index_mesh", "i32 %right", "i8 %right.index"), call("primitive_data_mesh.f32", "i32 0", "i32 %t", "float 0.75"),
            statements, "  ret void",
            "idle:", "  ret void"]
    text = "\n".join([
        "%mesh = type opaque", f"define void @ms({signature}) #0 {{", *body, "}",
        f"declare void @{LAYER}.i32({MESH}, i32, i32) #1", f"declare void @{VIEWPORT}.i16({MESH}, i32, i16) #1",
        "attributes #0 = { nounwind }", "attributes #1 = { willreturn }",
        "!air.mesh = !{!0}", f"!0 = !{{void ({', '.join(ty for ty, _, _ in ARGUMENTS)})* @ms, !1, !2}}", "!1 = !{}",
        f"!2 = !{{{', '.join(f'!{20 + i}' for i in range(len(ARGUMENTS)))}}}",
        f'!3 = !{{!"air.mesh_type_info", !4, !5, i32 4, i32 {count}, !"air.triangle"}}',
        f"!4 = !{{!40, !41{', !42' if clips else ''}}}", "!5 = !{!50, !51, !52}",
        *(f"!{20 + i} = !{{i32 {i}, {what}}}" for i, (_, _, what) in enumerate(ARGUMENTS)),
        '!40 = !{!"air.position"}', '!41 = !{!"air.mesh_vertex_data", i32 0}', *([f"!42 = {EDGES % clips}"] if clips else []),
        '!50 = !{!"air.mesh_primitive_data", i32 0}', '!51 = !{!"air.render_target_array_index"}', '!52 = !{!"air.viewport_array_index"}', ""])
    return text.replace("@FEW@", few).replace("@ACCESS@", access)


def numbered(text):
    """A module() with numbers for the names of its values and blocks: in their order, the first block's not written."""
    head, rest = text.split("@ms(", 1)
    function, tail = rest.split("\n}\n", 1)
    parameters, body = function.split(") #0 {\nstart:\n", 1)
    names = [p.split("%")[-1] for p in parameters.split(", ")] + ["start"]
    names += [value or block for value, block in re.findall(r"^(?:  %([\w.]+) = |([\w.]+):)", body, re.M)]
    number = lambda part: re.sub(r"%([\w.]+)", lambda m: f"%{names.index(m[1])}" if m[1] in names else m[0], part)
    body = re.sub(r"^([\w.]+):$", lambda m: f"{names.index(m[1])}:  ; {m[1]}", number(body), flags=re.M)
    return f"{head}@ms({number(parameters)}) #0 {{\n{body}\n}}\n{tail}"


def lines(*statements):
    return "\n".join(statements)


def layer(value):
    return call("render_target_array_index_mesh.i32", "i32 %t", f"i32 {value}")


def viewport(value):
    return call("viewport_array_index_mesh.i16", "i32 %t", f"i16 {value}")


def load(to, at, base="%few", space=2):
    """``to`` = element ``at`` of a buffer."""
    return lines(f"  {to}.place = getelementptr i32, i32 addrspace({space})* {base}, i32 {at}",
                 f"  {to} = load i32, i32 addrspace({space})* {to}.place, align 4")


GROUP = lines(load("%slice", "%g"), layer("%slice"))     # the layer of the threadgroup, from constant memory
EACH = lines(load("%slice", "%t"), layer("%slice"))      # one for each triangle
SCREEN = lines("  %screen = trunc i32 %t to i16", viewport("%screen"))      # a viewport for each triangle
TYPE = re.compile(r'!"air.mesh_type_info", !\d+, !\d+, i32 (\d+), i32 (\d+), !"air.triangle"')


class Rewrite(unittest.TestCase):
    TO = [[6, 9, 0x12345, 2], [4, 1, 3, 8]]

    def same(self, text, shared, data=None, threads=(4, 5, 7)):
        """The module and its rewritten form draw the same, in the form expected; the rewritten text."""
        out = meshlayer.rewrite(text, "ms")
        self.assertFalse(meshlayer.indexes(out.encode()))
        count = int(TYPE.search(text)[2])
        self.assertEqual(tuple(map(int, TYPE.search(out).groups())), (4 if shared else 3 * count, count))
        for n in threads:
            for group in (0, 2, 3):
                before = drawn(Threadgroup(text, "ms", n, self.TO, group), 3)
                self.assertEqual(len(before), count)
                for reverse in (False, True):
                    after = drawn(Threadgroup(out, "ms", n, self.TO, group, reverse), 3, True, data or {0: 1})
                    self.assertEqual(after, before, (n, group, reverse))
        return out

    def test_a_layer_for_the_threadgroup(self):
        out = self.same(module(GROUP), shared=True)
        self.assertIn('!{!"air.clip_distance", !"air.clip_distance_array_size", i32 1, !"air.arg_type_name", !"float", !"air.arg_name", '
                      '!"__layer"}', out)
        self.assertIn('!51 = !{!"air.mesh_primitive_data", i32 1, !"air.render_target_array_index", !"air.arg_type_name", !"uint"', out)

    def test_a_layer_for_each_primitive(self):
        self.same(module(EACH), shared=False)

    def test_what_the_module_draws(self):
        """The interpreter by itself: the fan's corners, the layers and the viewports, as its source has them."""
        found = drawn(Threadgroup(module(lines(EACH, SCREEN), clips=2), "ms", 4, self.TO), 3)
        x = [[dict(corner)["position"][0] for corner in corners] for corners, _, _, _ in found]
        self.assertEqual(x, [[0, 1, 2], [0, 2, 3]])
        self.assertEqual([place for _, _, *place in found], [[6, 0], [9, 1]])
        self.assertEqual([dict(corner)["clip_distance", k] for corner in found[1][0] for k in (0, 1)], [0, 1.5, 2, 1.5, 3, 1.5])

    def test_values_without_names(self):
        for statements, shared, data in ((GROUP, True, {0: 1}), (layer("%way"), False, {0: 1}), (lines(EACH, SCREEN), False, {0: 1, 1: 2})):
            text = numbered(module(statements, clips=2))
            self.assertIsNone(re.search(r"%(?!mesh\b)[a-z]", text))
            self.same(text, shared, data)

    def test_the_interpreter_sees_a_wrong_word(self):
        to = [[65534, 70000, 0, 0], []]
        text = module(EACH)
        before, out = drawn(Threadgroup(text, "ms", 4, to), 3), meshlayer.rewrite(text, "ms")

        def check(form):
            for reverse in (False, True):
                self.assertEqual(drawn(Threadgroup(form, "ms", 4, to, 0, reverse), 3, True, {0: 1}), before)
        check(out)
        for old, new in ((", 65535\n", ", 65534\n"), (BARRIER_CALL, "%layer.none = add i32 0, 0 ;")):
            broken = out.replace(old, new)
            self.assertNotEqual(broken, out)
            with self.subTest(new), self.assertRaises((AssertionError, TypeError)):
                check(broken)

    def test_a_viewport(self):
        # A viewport of its own for each triangle beside a layer of the threadgroup: the pair may differ.
        out = self.same(module(lines(GROUP, SCREEN)), shared=False, data={0: 1, 1: 2})
        self.assertRegex(out, r" = zext i16 %screen to i32\n")
        self.same(module(viewport("3")), shared=True, data={1: 2})
        self.same(module(lines(GROUP, viewport("3"))), shared=True, data={0: 1, 1: 2})

    def test_a_pass_of_one_layer(self):
        """The word without the layer: every layer 0, all else as before, the primitive's own index too."""
        for name, text, vertices, data in (
                ("one layer", module(GROUP), 4, {0: 1}), ("layers that differ", module(EACH), 4, {0: 1}),
                ("clip distances", module(EACH, clips=2), 4, {0: 1}),
                ("a viewport of each", module(lines(EACH, SCREEN)), 6, {0: 1, 1: 2}),
                ("a viewport of all", module(lines(EACH, viewport("3"))), 4, {0: 1, 1: 2})):
            out = meshlayer.rewrite(text, "ms", layered=False)
            self.assertEqual(int(TYPE.search(out)[1]), vertices)
            for group in (0, 2, 3):
                before = drawn(Threadgroup(text, "ms", 4, self.TO, group), 3)
                for reverse in (False, True):
                    with self.subTest(name, group=group, reverse=reverse):
                        after = drawn(Threadgroup(out, "ms", 4, self.TO, group, reverse), 3, True, data, False)
                        self.assertEqual(after, [(corners, record, 0, at) for corners, record, _, at in before])
                        self.assertTrue(any(layer for _, _, layer, _ in before))
        # No primitive needs vertices of its own for a layer that is left out.
        self.assertEqual(TYPE.search(meshlayer.rewrite(module(EACH, count=86), "ms", layered=False)).groups(), ("4", "86"))

    def test_beside_clip_distances(self):
        for statements, shared in ((GROUP, True), (EACH, False)):
            for clips in (2, 7):
                out = self.same(module(statements, clips=clips), shared)
                self.assertIn(f"\n!42 = {EDGES % (clips + 1)}\n", out)
        with self.assertRaisesRegex(ValueError, "^no output word is left beside 8 clip distances$"):
            meshlayer.rewrite(module(GROUP, clips=8), "ms")

    def test_what_is_one_value_for_a_threadgroup(self):
        same = {"constant": layer("4"), "position": layer("%g"), "constant memory": GROUP,
                "read-only buffer": lines(load("%slice", "%g", "%many", 1), layer("%slice")),
                "arithmetic": lines(load("%slice", "%g"), "  %above = add i32 %slice, 1", "  %low = icmp ult i32 %above, 3",
                                    "  %pick = select i1 %low, i32 %above, i32 %g", layer("%pick")),
                "twice the same": lines(GROUP, layer("%slice")), "the same from both blocks": layer("%either.way")}
        for name, statements in same.items():
            with self.subTest(name):
                self.same(module(statements), shared=True)
        other = {"thread": layer("%t"), "a thread's element": EACH, "two values": lines(GROUP, layer("%g")),
                 "one from each block": layer("%way"),
                 "a choice by thread": lines("  %first = icmp ult i32 %t, 1", "  %pick = select i1 %first, i32 1, i32 %g", layer("%pick"))}
        for name, statements in other.items():
            with self.subTest(name):
                self.same(module(statements), shared=False)

    def test_memory_the_function_writes(self):
        """The form (shared or not) by whether the function writes device memory; the interpreter has no part in it."""
        def shared(statements, access="air.read_write"):
            # The constant buffer as a plain one and as one with a pointer in it.
            texts = [module(statements, access=access, few=few) for few in ("buffer", 'indirect_buffer", !"air.buffer_size')]
            found = {"@__mesh_layer_index" not in meshlayer.rewrite(text, "ms") for text in texts}
            self.assertEqual(len(found), 1)
            return found.pop()

        def behind(at):
            """A pointer from constant memory, as from an argument buffer: nothing says what it may be used for."""
            return lines("  %table = bitcast i32 addrspace(2)* %few to i32 addrspace(1)* addrspace(2)*",
                         "  %list = load i32 addrspace(1)*, i32 addrspace(1)* addrspace(2)* %table, align 8",
                         load("%slice", at, "%list", 1), layer("%slice"))
        named = lines(load("%slice", "%g", "%many", 1), layer("%slice"))
        self.assertTrue(shared(named))
        self.assertTrue(shared(behind("%g")))
        self.assertFalse(shared(behind("%t")))
        for what, line in (("a store", "  store i32 1, i32 addrspace(1)* %many, align 4"),
                           ("an atomic", "  %old = call i32 @air.atomic.global.add.i32(i32 addrspace(1)* %many, i32 1) #1"),
                           ("a texture", "  call void @air.write_texture_2d.f32(%image addrspace(1)* %many, float 0.5) #1"),
                           ("a function", "  call void @helper(i32 1) #1"),
                           ("a copy", "  call void @llvm.memcpy.to.device(i8 addrspace(1)* align 4 %many, i8 addrspace(2)* %few, i64 4) #1")):
            with self.subTest(what):
                self.assertFalse(shared(lines(named, line)))
                self.assertFalse(shared(lines(behind("%g"), line), "air.read"))
                # A buffer that the function says it only reads stays one value.
                self.assertTrue(shared(lines(named, line), "air.read"))
        for line in ("  store i32 1, i32 addrspace(3)* @scratch, align 4", "  store i32 addrspace(1)* %many, i32 addrspace(1)** %own, align 8",
                     "  call void @llvm.memcpy.from.device(i8* align 4 %own, i8 addrspace(1)* align 4 %many, i64 4) #1"):
            self.assertTrue(shared(lines(named, line)), line)

    def test_places_past_the_maximum(self):
        """Vertices, indices and layers set past the mesh's maximum reach the arrays' spare element and nothing behind it."""
        text = module(lines(EACH, SCREEN), clips=2, reach=9)
        to = [[5, 7, 1, 3, 2, 8, 6, 9, 4], []]
        out = meshlayer.rewrite(text, "ms")
        before = drawn(Threadgroup(text, "ms", 9, to), 3)
        for reverse in (False, True):
            self.assertEqual(drawn(Threadgroup(out, "ms", 9, to, 0, reverse), 3, True, {0: 1, 1: 2}), before)
        bound = r"(%layer\.\d+) = icmp ult i32 \S+, \d+\n(  %layer\.\d+ = select i1 \1, i32 \S+, i32 \d+\n  %layer\.\d+ = getelementptr)"
        places = len(re.findall(bound, out))
        self.assertEqual(places, out.count("getelementptr inbounds ["))
        with self.assertRaisesRegex(AssertionError, r"^element \(0, \d+\) of an array of \d+$"):
            Threadgroup(re.sub(bound, r"\1 = icmp ult i32 0, 1\n\2", out), "ms", 9, to)

    def test_primitives_past_the_vertices_of_their_own(self):
        # 85 triangles take 255 vertices. A layer of the threadgroup needs none.
        self.assertEqual(TYPE.search(meshlayer.rewrite(module(EACH, count=85), "ms")).groups(), ("255", "85"))
        self.assertEqual(TYPE.search(meshlayer.rewrite(module(GROUP, count=256), "ms")).groups(), ("4", "256"))
        with self.assertRaisesRegex(ValueError, "^layers that may differ between the primitives of a threadgroup take 3 x 86 vertices, "
                                                "and the hardware holds 256$"):
            meshlayer.rewrite(module(EACH, count=86), "ms")

    def test_refusals(self):
        plain = module(GROUP)
        for name, text, why in (
                ("no layer", module("  %nothing = add i32 %t, 0"), "no layer or viewport of a primitive"),
                ("another function", plain.replace("@ms(", "@other("), "mesh function not found"),
                ("names taken", plain.replace("%hub", "%layer.hub"), "names the rewrite uses are taken"),
                ("the mesh elsewhere", module(lines(GROUP, f"  call void @helper({MESH} %m) #1")),
                 "the mesh reaches something other than an AIR mesh intrinsic"),
                ("another output", module(lines(EACH, call("new_mesh", "i32 0"))), "air.set_new_mesh in a mesh function"),
                ("opaque pointers", plain.replace(f"@ms({MESH} ", "@ms(ptr addrspace(7) "), "opaque-pointer AIR")):
            with self.subTest(name), self.assertRaisesRegex(ValueError, why):
                meshlayer.rewrite(text, "ms")

    def test_markers(self):
        self.assertTrue(meshlayer.indexes(module(GROUP).encode()))
        self.assertTrue(meshlayer.indexes(call("viewport_array_index_mesh.i16", "i32 0", "i16 1").encode()))
        self.assertTrue(meshlayer.indexes(call("render_target_array_index_mesh.i32", "i32 0", "i32 1").encode()))
        # A fragment function's own input has the attribute's name alone.
        self.assertFalse(meshlayer.indexes(b'..air.render_target_array_index..'))


if __name__ == "__main__":
    unittest.main()
