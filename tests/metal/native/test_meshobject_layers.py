"""A mesh function that chooses layers and viewports, behind an object function: rewritten for its word (meshlayer.py), then to
find its task in the record (meshobject.py). Both rewritten functions run here from the object kernel on, and every mesh
threadgroup has to draw what the function drew as it was, with the payload and at the place the object function gave it."""
from itertools import product
import re
import unittest

from meshcull import METADATA, _split
import meshlayer
import meshobject
import test_meshlayer as layers
import test_meshobject as objects

PLACE = '!"air.buffer", !"air.location_index", i32 0, i32 1, !"air.read"}'
SIZE = 16


def behind_an_object(text):
    """test_meshlayer.py's module with its constant buffer made the payload."""
    out = text.replace("addrspace(2)*", "addrspace(6)*").replace(PLACE, f'!"air.payload", !"air.arg_type_size", i32 {SIZE}}}')
    assert out.count("air.payload") == 1
    return out


def parameters(text, name):
    """(type, name, what) of every parameter of a module's mesh function."""
    line = next(l for l in text.split("\n") if re.match(rf"^define .*@{name}\(", l))
    meta = {m[1]: _split(m[3]) for m in map(METADATA.match, text.split("\n")) if m}
    root = meta[meta["!air.mesh"][0]]
    held = [meta[a][1].strip('!"') for a in meta[root[2]]]
    params = _split(line[line.index("(") + 1:line.rindex(") ")])
    assert len(params) == len(held)
    return [(p.split(" ")[0], p.split()[-1], what) for p, what in zip(params, held)]


class Body(layers.Threadgroup):
    """The old function inside the rewritten module, a thread at a time."""

    def __init__(self, text, name):
        super().__init__(text.replace(f")* @{name},", ")* @__object_body,"), "__object_body", 0)
        line = next(l for l in text.split("\n") if l.startswith("define internal void @__object_body("))
        self.params = _split(line[line.index("(") + 1:line.rindex(") ")])

    def start(self, memory, device, values):
        held = {}
        for p, v in zip(self.params, values, strict=True):
            if "addrspace(7)*" in p:
                v = "mesh"
            elif "addrspace(2)*" in p:  # the payload, in the record
                v = memory.load("<4I", v, 16), (0,)
            elif "addrspace(1)*" in p:
                v = tuple(device), (0,)
            held[p.split()[-1]] = v
        for _ in self.thread(held):
            yield


class Layers(objects.Record):
    """The object function is Record's own."""
    DEVICE = [1, 2, 3, 4]
    GRID, ASKS = (3, 2, 1), [(4, 1, 1), (0, 1, 1), (2, 3, 1), None, (1, 1, 2), (3, 1, 1)]

    def drawn(self, text, threads, data=None):
        """The primitives of each (task, place), by the rewritten functions, and what the function itself draws there."""
        payload = lambda task: [task + 1, 2 * task, 70000 + task, 5 * task + 3]
        memory, base = self.record(self.GRID, self.ASKS, held=lambda task, at: payload(task))
        once = meshlayer.rewrite(behind_an_object(text), "ms")
        twice = meshobject.mesh(once, "ms", SIZE)
        self.assertFalse(meshlayer.indexes(twice.encode()))
        run, wanted = objects.translate(twice, "ms"), parameters(twice, "ms")
        out, idle = {}, 0
        for launch, shape in objects.launches(*memory.load("<2I", base, 8), meshobject.LAUNCH_GROUPS, meshobject.LAUNCH_ROWS,
                                              meshobject.CHILD_ROW):
            for at in product(*(range(n) for n in shape)):
                body, none, ran = Body(twice, "ms"), [], []

                def start(*values):
                    ran.append(values)
                    return body.start(memory, self.DEVICE, values)
                given = {"air.mesh": 99, "air.buffer": 7, "air.threadgroup_position_in_grid": at,
                         "air.threadgroups_per_grid": (base & 0xFFFFFFFF, base >> 32, launch),
                         "air.threads_per_threadgroup": (threads, 1, 1)}
                objects.threadgroup(run, memory, {"__object_body": start, meshobject.SET_COUNT: lambda *a: none.append(a)},
                                    [[t if what == "air.thread_index_in_threadgroup" else given[what] for _, _, what in wanted]
                                     for t in range(threads)])
                if none:
                    self.assertEqual((none, ran), ([(99, 0)] * threads, []))
                    idle += 1
                    continue
                self.assertEqual(len(ran), threads)
                # The payload's address tells the task, the other arguments the place's x.
                _, _, x, held, *_ = ran[0]
                task = (held - base - 32 - 16) // meshobject.stride(SIZE)
                out.setdefault((task, x), []).append(layers.drawn(body, 3, True, data or {0: 1}))
        expected = {}
        for task, asked in enumerate(self.ASKS):
            for z, y, x in product(*(range(n) for n in reversed(asked or (0, 0, 0)))):
                before = layers.Threadgroup(text, "ms", threads, [payload(task), self.DEVICE], x)
                expected.setdefault((task, x), []).append(layers.drawn(before, 3))
        self.assertGreater(idle, 0)
        return out, expected

    def same(self, text, **more):
        for threads in (4, 5, 7):  # the module's thread k sets vertex and primitive k
            with self.subTest(threads=threads):
                out, expected = self.drawn(text, threads, **more)
                self.assertEqual(sum(map(len, expected.values())), 15)
                self.assertEqual(out, expected)

    def test_a_layer_for_the_threadgroup(self):
        self.same(layers.module(layers.GROUP))

    def test_a_layer_for_each_primitive(self):
        self.same(layers.module(layers.EACH))

    def test_a_viewport_and_a_layer(self):
        self.same(layers.module(layers.lines(layers.GROUP, layers.SCREEN)), data={0: 1, 1: 2})

    def test_beside_clip_distances(self):
        for set_ in (layers.GROUP, layers.EACH):
            self.same(layers.module(set_, clips=2))

    def test_the_other_order(self):
        """The layer step decides by the payload and the position, which the object step replaces."""
        for set_ in (layers.GROUP, layers.EACH):
            text = meshobject.mesh(behind_an_object(layers.module(set_)), "ms", SIZE)
            with self.assertRaises(ValueError):
                meshlayer.rewrite(text, "ms")


if __name__ == "__main__":
    unittest.main()
