"""Residency sets (MTLResidencySet, Metal 3.2) as the simulator carries them (tests/metal/native/mtl4.md): the shaders
reach buffers only through GPU addresses held in an argument buffer, and the residency set is what declares them.
libsimshim (on by default, host/simshim/compat/simshim_residency.c) turns the sets into calls metalhostd
already forwards, so each case replays exactly that wire:

* a command buffer's or queue's set: one compute encoder appended at commit that only calls useResources
  (CS_BEGIN, CS_USE..., CS_END after the work that reaches them);
* an encoder's set: useResources on that encoder, before its dispatch;
* a heap in a set: useHeaps, which metalhostd reports as C_TOUCH of the heap's resources at the end.

Expected values are exact (integer arithmetic, palette colours)."""
from struct import pack

from cases.common import *  # noqa: F401,F403
import case as C
import wire

FMT = "BGRA8Unorm"
N = 64

KS_CHASE = """
struct Args { device const uint *src; device uint *dst; };
kernel void @FN@(constant Args &a [[buffer(0)]], uint i [[thread_position_in_grid]]) {
    a.dst[i] = a.src[i] * 3u + 1u;
}
"""

RW = 3   # MTLResourceUsageRead | MTLResourceUsageWrite: what simshim declares for a buffer


def _chase(c):
    """src (N words), dst (N words, 0xdeadbeef), the argument buffer holding both addresses and the pipeline."""
    vals = [(i * 2654435761) & 0x0FFFFFFF for i in range(N)]
    src = c.buffer(b"".join(pack("<I", v) for v in vals))
    dst = c.buffer(pack("<I", 0xDEADBEEF) * N)
    args = c.buffer(bytes(16))
    c.patch(args, 0, src)
    c.patch(args, 8, dst)
    pid = c.compute_pipeline(c.function(KS_CHASE, "kernel"))
    want = b"".join(pack("<I", (v * 3 + 1) & 0xFFFFFFFF) for v in vals)
    return src, dst, args, pid, want


def _dispatch(pid, args):
    return [wire.cs_pipeline(pid), wire.cs_buffer(0, args), wire.dispatch_threads((N, 1, 1), (32, 1, 1))]


def command_buffer_set():
    """useResidencySet: on the command buffer (or addResidencySet: on its queue): the allocations are declared by a
    compute encoder of their own appended at commit, after the dispatch that reaches them."""
    c = Case("modern_residency_command_buffer", "modern", "residency set on the command buffer / queue: src and dst "
             "reached only through GPU addresses, declared by a trailing useResources-only compute encoder")
    src, dst, args, pid, want = _chase(c)
    c.commit(wire.cs_begin(), _dispatch(pid, args), wire.cs_end(),
             wire.cs_begin(), wire.cs_use(src, RW), wire.cs_use(dst, RW), wire.cs_end())
    c.check_buffer("dst", dst, 0, want, wire.spec(wire.UNSIGNED, 4, 4, N))
    return c


def encoder_set():
    """useResidencySet: on the compute encoder: useResources on that encoder before its dispatch."""
    c = Case("modern_residency_encoder", "modern", "residency set on the compute encoder: useResources of the set's "
             "allocations in the encoder, then the dispatch reaching them through GPU addresses")
    src, dst, args, pid, want = _chase(c)
    c.commit(wire.cs_begin(), wire.cs_use(src, RW), wire.cs_use(dst, RW), _dispatch(pid, args), wire.cs_end())
    c.check_buffer("dst", dst, 0, want, wire.spec(wire.UNSIGNED, 4, 4, N))
    return c


def heap_set():
    """A heap in the set: useHeaps on the appended encoder, which metalhostd reports as C_TOUCH of the heap's
    resources (it keeps which resources each heap made) at the end of the command buffer."""
    c = Case("modern_residency_heap", "modern", "residency set holding a heap: src and dst reported through C_TOUCH "
             "(useHeaps), the appended compute encoder otherwise empty")
    src, dst, args, pid, want = _chase(c)
    c.commit(wire.cs_begin(), _dispatch(pid, args), wire.cs_end(), wire.cs_begin(), wire.cs_end(),
             wire.touch(src, dst))
    c.check_buffer("dst", dst, 0, want, wire.spec(wire.UNSIGNED, 4, 4, N))
    return c


FS_CHASE = """
struct A { device const float4 *colors; };
fragment float4 @FN@(float4 pos [[position]], constant A &a [[buffer(0)]]) {
    return a.colors[min(uint(pos.x) / 16u, 3u)];
}
"""


def render_set():
    """A render pass whose fragment shader reads its colours through a GPU address; the colour buffer is in the
    queue's residency set, so the only command naming it is the compute encoder appended at commit."""
    c = Case("modern_residency_render", "modern", "residency set on the queue, render pass: the fragment stage reads "
             "four colours through a GPU address, declared only by the trailing compute encoder")
    t = c.texture(FMT)
    pid = c.pipeline(c.function(C.VS_POS, "vertex"), c.function(FS_CHASE, "fragment"), [FMT])
    cols = [PALETTE[6], PALETTE[7], PALETTE[8], PALETTE[9]]
    colors = c.buffer(float4s(cols))
    args = c.buffer(bytes(16))
    c.patch(args, 0, colors)
    pos = c.buffer(clip_positions(ref.rect_tris(0, 8, 64, 56), 64, 64))
    c.commit(target_pass(t, 64, 64), wire.pipeline(pid), wire.buffer(VERTEX, 0, pos), wire.buffer(FRAGMENT, 0, args),
             wire.draw(TRIANGLE, 0, 6), wire.end(),
             wire.cs_begin(), wire.cs_use(colors, RW), wire.cs_end())
    img = Image(64, 64, CLEAR)
    for i, col in enumerate(cols):
        ref.fill_rect(img, 16 * i, 8, 16 * i + 16, 56, col)
    c.check("color", t, FMT, img)
    return c


MODERN_CASES = [command_buffer_set, encoder_set, heap_set, render_set]
