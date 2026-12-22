"""barrierAfterQueueStages:beforeStages: (`C_QUEUE_BARRIER`): a slow dispatch writes X, a quick one after it copies X.

  queue_barrier_encoders   what Metal promises: the copy is in a later encoder, which begins with the barrier
  queue_barrier_dispatches both dispatches in one concurrent encoder, first without the barrier and then with it

Metal's barrier waits for earlier encoders only (MTLCommandEncoder.h: "not for the current encoder"). metal2vulkan orders
those without it: an encoder that wrote ends with a barrier of its own. So the first case passes with a queue barrier that
does nothing, on every GPU. The second shows the barrier at work: metal2vulkan also orders the dispatches before it in its
own encoder, and nothing else does. That is more than Metal promises, and an app must not count on it.

A barrier that does nothing fails the second case twice over:

  barriers   the command buffer with it has one barrier more in each round than the one without. This holds on every
             driver, also a CPU's, which runs dispatches in order and so copies the right words either way
  ordered    the words copied, on a GPU that runs the two dispatches at once

Whether the GPU did run them at once is in the first word of dumps/queue_barrier_dispatches.unordered.bin: the words copied
too early without the barrier. It is not checked, as Metal leaves it open. 0 means that `ordered` shows nothing in this run."""
from struct import pack

from cases.common import *  # noqa: F401,F403

N, ROUNDS = 1024, 8
STEPS, A, C = 20000, 1664525, 1013904223
DISPATCH = 1 << 27  # MTLStageDispatch

KS_SLOW = """
kernel void @FN@(device uint *x [[buffer(0)]], constant uint *k [[buffer(1)]], uint i [[thread_position_in_grid]]) {
    uint v = k[0] + i;
    for (uint n = 0; n < k[1]; n++) v = v * k[2] + k[3];
    x[i] = v;
}
"""
KS_COPY = """
kernel void @FN@(device const uint *x [[buffer(0)]], device uint *y [[buffer(1)]], uint i [[thread_position_in_grid]]) {
    y[i] = x[i];
}
"""
KS_STALE = """
kernel void @FN@(device const uint *x [[buffer(0)]], device const uint *y [[buffer(1)]], device atomic_uint *n [[buffer(2)]],
                 uint i [[thread_position_in_grid]]) {
    if (x[i] != y[i]) atomic_fetch_add_explicit(n, 1u, memory_order_relaxed);
}
"""


def slow(v):
    """KS_SLOW's loop in one step: v * A^STEPS + C * (A^STEPS - 1) / (A - 1), modulo 2^32."""
    power = pow(A, STEPS, (A - 1) << 32)
    return (v * power + C * ((power - 1) // (A - 1))) & 0xffffffff


class Race:
    def __init__(self, c):
        self.c = c
        self.slow, self.copy, self.stale = (c.compute_pipeline(c.function(s, "kernel")) for s in (KS_SLOW, KS_COPY, KS_STALE))

    def part(self, label, between, checked=True):
        """ROUNDS times: KS_SLOW into X, `between`, KS_COPY of X into Y; then the words of Y that are not X's."""
        c, size = self.c, 4 * N * ROUNDS
        x, y, n = c.buffer(b"\xcc" * size), c.buffer(b"\xcc" * size), c.buffer(bytes(16))
        grid, cmds = ((N, 1, 1), (32, 1, 1)), []
        for r in range(ROUNDS):
            at = 4 * N * r
            cmds += [wire.cs_begin(concurrent=True), wire.cs_pipeline(self.slow), wire.cs_buffer(0, x, at),
                     wire.cs_bytes(1, pack("<4I", N * r, STEPS, A, C)), wire.dispatch_threads(*grid), *between,
                     wire.cs_pipeline(self.copy), wire.cs_buffer(0, x, at), wire.cs_buffer(1, y, at),
                     wire.dispatch_threads(*grid), wire.cs_end()]
        c.commit(cmds, timed=label)
        c.commit(wire.cs_begin(), wire.cs_pipeline(self.stale), wire.cs_buffer(0, x), wire.cs_buffer(1, y),
                 wire.cs_buffer(2, n), wire.dispatch_threads((N * ROUNDS, 1, 1), (32, 1, 1)), wire.cs_end())
        want = pack(f"<{N * ROUNDS}I", *(slow(v) for v in range(N * ROUNDS)))
        c.check_buffer(f"{label}-written", x, 0, want, wire.spec(wire.UNSIGNED, 4, 4, N * ROUNDS))
        if checked:
            c.check_buffer(f"{label}-copied", y, 0, want, wire.spec(wire.UNSIGNED, 4, 4, N * ROUNDS))
        # the count, then a word that stays 0: the one checked where the count is open
        c.check_buffer(label, n, 0, bytes(8), wire.spec(wire.UNSIGNED, 4, 4, 2, care=not checked),
                       None if checked else [False, True])


def encoders():
    c = Case("queue_barrier_encoders", "modern", "a slow dispatch writes X; the next encoder begins with a queue barrier "
             "(dispatch -> dispatch) and copies X: every word is the written one")
    Race(c).part("ordered", [wire.cs_end(), wire.cs_begin(concurrent=True), wire.queue_barrier(DISPATCH, DISPATCH)])
    return c


def dispatches():
    c = Case("queue_barrier_dispatches", "modern", "a slow dispatch writes X and a quick one of the same concurrent encoder "
             "copies it: with a queue barrier between them every word is the written one; without one the number of words "
             "copied too early is kept in the dump, not checked")
    race = Race(c)
    race.part("unordered", [], checked=False)
    race.part("ordered", [wire.queue_barrier(DISPATCH, DISPATCH)])
    c.check_barriers("barriers", ROUNDS)
    return c


CASES = [encoders, dispatches]
