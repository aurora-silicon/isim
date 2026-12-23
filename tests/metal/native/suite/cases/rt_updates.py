"""Structures that are updated: in place and into another one, triangles and instances, alone and several in one encoder.

Metal's refit takes the shape of a built structure and new places for what it holds. With a destination it leaves the source as it was,
so both are traced afterwards: the new places in one, the old ones in the other."""
from cases.common import *  # noqa: F401,F403
from cases.modern_geometry import instance_desc, translate
from cases.modern_rt import AS_BYTES, SCRATCH_BYTES
from cases.rt_pairs import DEEP, TRIS, TURNED, kernel_source, look, placed, vertices
import wire

REFIT = 1       # MTLAccelerationStructureUsageRefit


def moved(tris, dz, slide=0):
    """TRIS with every plane DZ farther and, for SLIDE, the corners SLIDE pixels to the right."""
    return [[(x + slide, y, z + dz) for x, y, z in t] for t in tris]


def numbered(tris):
    return [(0, k, t) for k, t in enumerate(tris)]


def other():
    c = Case("rt_updates_other", "modern", "a triangle structure updated into another one, which leaves the first as it was, then the "
             "second in place")
    states = [TRIS, moved(TRIS, 1), moved(TRIS, 0.5, slide=1)]
    vbuf, scratch = c.buffer(vertices(TRIS)), c.buffer(length=SCRATCH_BYTES)
    desc = wire.desc_triangles(vbuf, len(TRIS), usage=REFIT)
    first, second = c.accel(AS_BYTES), c.accel(AS_BYTES)
    pid = c.compute_pipeline(c.function(kernel_source(False, False), "kernel"))
    c.commit(wire.as_begin(), wire.as_build(first, scratch, 0, desc), wire.as_end())
    look(c, "built", pid, first, numbered(states[0]), DEEP)
    c.write(vbuf, 0, vertices(states[1]))
    c.commit(wire.as_begin(), wire.as_refit(first, second, scratch, 0, desc), wire.as_end())
    look(c, "updated", pid, second, numbered(states[1]), DEEP)
    look(c, "source", pid, first, numbered(states[0]), DEEP)
    c.write(vbuf, 0, vertices(states[2]))
    c.commit(wire.as_begin(), wire.as_refit(second, 0, scratch, 0, desc), wire.as_end())
    look(c, "in_place", pid, second, numbered(states[2]), DEEP)
    look(c, "source_again", pid, first, numbered(states[0]), DEEP)
    return c


def instances():
    c = Case("rt_updates_instances", "modern", "an instance structure whose two instances move: updated into another one, then in place")
    ways = [[translate(0, 0, 1), translate(0, 16, 20, TURNED)], [translate(0, 0, 2), translate(0, 16, 21, TURNED)],
            [translate(0, 16, 9, TURNED), translate(0, 0, 11)]]
    deep, seen = 24.0, lambda way: [t for i, m in enumerate(way) for t in placed(TRIS, i, m)]
    records = lambda way: b"".join(instance_desc(m) for m in way)
    vbuf, scratch, buf = c.buffer(vertices(TRIS)), c.buffer(length=SCRATCH_BYTES), c.buffer(records(ways[0]))
    blas, first, second = (c.accel(AS_BYTES) for _ in range(3))
    desc = wire.desc_instances(buf, 2, [blas], usage=REFIT)
    pid = c.compute_pipeline(c.function(kernel_source(False, True), "kernel"))
    c.commit(wire.as_begin(), wire.as_build(blas, scratch, 0, wire.desc_triangles(vbuf, len(TRIS))), wire.as_end())
    c.commit(wire.as_begin(), wire.as_build(first, scratch, 0, desc), wire.as_end())
    look(c, "built", pid, first, seen(ways[0]), deep)
    c.write(buf, 0, records(ways[1]))
    c.commit(wire.as_begin(), wire.as_refit(first, second, scratch, 0, desc), wire.as_end())
    look(c, "updated", pid, second, seen(ways[1]), deep)
    look(c, "source", pid, first, seen(ways[0]), deep)
    c.write(buf, 0, records(ways[2]))
    c.commit(wire.as_begin(), wire.as_refit(first, 0, scratch, 0, desc), wire.as_end())
    look(c, "in_place", pid, first, seen(ways[2]), deep)
    return c


def together():
    """Each structure has scratch memory of its own, so nothing orders them inside the encoder."""
    c = Case("rt_updates_together", "modern", "four triangle structures built in one encoder, then all updated in one encoder, two of "
             "them into another structure")
    pid = c.compute_pipeline(c.function(kernel_source(False, False), "kernel"))
    count = 4
    now = [moved(TRIS, 0.25 * i) for i in range(count)]
    later = [moved(TRIS, 0.25 * i + 1, slide=i & 1) for i in range(count)]
    vbufs, scratch = [c.buffer(vertices(t)) for t in now], [c.buffer(length=SCRATCH_BYTES) for _ in now]
    descs = [wire.desc_triangles(b, len(TRIS), usage=REFIT) for b in vbufs]
    built = [c.accel(AS_BYTES) for _ in now]
    into = [c.accel(AS_BYTES) if i >= 2 else 0 for i in range(count)]
    c.commit(wire.as_begin(), [wire.as_build(a, s, 0, d) for a, s, d in zip(built, scratch, descs)], wire.as_end())
    for i in range(count):
        look(c, f"built{i}", pid, built[i], numbered(now[i]), DEEP + 1)
        c.write(vbufs[i], 0, vertices(later[i]))
    c.commit(wire.as_begin(), [wire.as_refit(a, b, s, 0, d) for a, b, s, d in zip(built, into, scratch, descs)], wire.as_end())
    for i in range(count):
        look(c, f"updated{i}", pid, into[i] or built[i], numbered(later[i]), DEEP + 1)
    return c


CASES = [other, instances, together]
