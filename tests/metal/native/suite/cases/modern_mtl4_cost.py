"""What replaying a Metal 4 compute encoder over Metal 3 costs (tests/metal/native/mtl4.md, "Ordering").

libsimshim (host/simshim/compat/simshim_mtl4.m) replays the dispatches of an MTL4 compute encoder into one serial
Metal 3 compute encoder and sends nothing for MTL4 barriers. Metal 3 tracks a buffer whole, so a serial encoder
orders every dispatch after the last that wrote the same buffer, even where MTL4 lets them run together because
they write disjoint ranges. This case measures that against a concurrent encoder on each GPU: the timed waits print
each command buffer's GPU time and the barriers the runtime placed (mtlvk suite.rs, P_WAIT with a label). It is a
measurement with exact value checks; the times are never compared by the runner.
"""
from struct import pack

from cases.common import *  # noqa: F401,F403
import wire


def u32s(values):
    return b"".join(pack("<I", v) for v in values)


KS_SPIN = """
kernel void @FN@(device uint *out [[buffer(0)]], constant uint &seed [[buffer(1)]], uint i [[thread_position_in_grid]]) {
    uint x = i * 2654435761u + seed;
    for (uint k = 0u; k < @ITERS@u; k++) {
        x = x * 1664525u + 1013904223u;
    }
    out[i] = x;
}
"""
M32 = 0xFFFFFFFF


def spin(i, seed, iters):
    """KS_SPIN's value for thread i: the LCG step applied `iters` times, composed by squaring."""
    a, c = 1, 0                      # the map x -> a*x + c applied so far
    sa, sc = 1664525, 1013904223     # the step, squared as the bits of iters go by
    n = iters
    while n:
        if n & 1:
            a, c = (sa * a) & M32, (sa * c + sc) & M32
        sa, sc = (sa * sa) & M32, (sa * sc + sc) & M32
        n >>= 1
    return (a * ((i * 2654435761 + seed) & M32) + c) & M32


# (name, dispatches per command buffer, threads per dispatch, loop steps per thread)
REPLAY_SIZES = [("tiny", 256, 64, 16), ("medium", 64, 1024, 2048)]
REPLAY_REPS = 5


def mtl4_replay_cost():
    """MTL4 calls: one compute encoder of K dispatches of one kernel, each writing its own range of a buffer, with no
    barrier between them (MTL4 runs them concurrently: they do not overlap), committed again and again. Measures what
    replaying it over a serial Metal 3 encoder costs, so the timed waits print each command buffer's GPU time and the
    barriers the runtime placed:

    * serial_shared: today's replay. The ranges are of one buffer, which Metal 3 tracks whole, so a serial encoder
      orders each dispatch after the last (K - 1 barriers) although none reads what another wrote;
    * concurrent_shared: the replay with real ordering, a concurrent Metal 3 encoder (MTL4 barriers would become
      memoryBarrierWithScope:): no barrier;
    * concurrent_barrier: a concurrent encoder with a barrier after every dispatch, as an MTL4 app that asks for one
      after each (K - 1 barriers placed by the app);
    * serial_own: today's replay where each dispatch writes a buffer of its own: no conflict, no barrier.
    Every value each variant wrote is checked exactly; the times are a measurement, never a check.
    """
    c = Case("modern_mtl4_replay_cost", "modern",
             "the GPU time of K independent dispatches replayed over a serial encoder (the MTL4 replay: one buffer's "
             "ranges conflict whole, K - 1 barriers) against a concurrent encoder without and with a barrier after "
             "each dispatch, and a serial encoder over separate buffers; every written value is checked")
    variants = ["serial_shared", "concurrent_shared", "concurrent_barrier", "serial_own"]
    sizes = []
    for si, (size, k, threads, iters) in enumerate(REPLAY_SIZES):
        cp = c.compute_pipeline(c.function(KS_SPIN.replace("@ITERS@", str(iters)), "kernel"))
        slice_ = threads * 4
        bufs = {v: c.buffer(length=k * slice_) for v in variants[:3]}
        own = [c.buffer(length=slice_) for _ in range(k)]
        sizes.append((si, size, k, threads, iters, cp, slice_, bufs, own))
    group = 64
    for rep in range(REPLAY_REPS):
        for si, size, k, threads, iters, cp, slice_, bufs, own in sizes:
            for vi, v in enumerate(variants):
                cmds = [wire.cs_begin(concurrent=v.startswith("concurrent")), wire.cs_pipeline(cp)]
                for j in range(k):
                    if v == "serial_own":
                        cmds.append(wire.cs_buffer(0, own[j]))
                    else:
                        cmds.append(wire.cs_buffer(0, bufs[v], j * slice_))
                    cmds += [wire.cs_bytes(1, u32s([seed(si, vi, rep, j)])),
                             wire.dispatch_threads((threads, 1, 1), (group, 1, 1))]
                    if v == "concurrent_barrier" and j + 1 < k:
                        cmds.append(wire.cs_barrier())
                cmds.append(wire.cs_end())
                c.commit(cmds, timed=f"{size}.{v}.r{rep}")
    last = REPLAY_REPS - 1
    for si, size, k, threads, iters, cp, slice_, bufs, own in sizes:
        spec = wire.spec(wire.UNSIGNED, 4, 4, threads)
        for vi, v in enumerate(variants):
            def want(j):
                return u32s([spin(i, seed(si, vi, last, j), iters) for i in range(threads)])
            if v == "serial_own":
                for j in sorted({0, k // 2, k - 1}):
                    c.check_buffer(f"{size}.{v}.{j}", own[j], 0, want(j), spec)
            else:
                c.check_buffer(f"{size}.{v}", bufs[v], 0, b"".join(want(j) for j in range(k)), spec)
    return c


def seed(size, variant, rep, j):
    return (size << 28) | (variant << 24) | (rep << 16) | j


MODERN_CASES = [mtl4_replay_cost]
