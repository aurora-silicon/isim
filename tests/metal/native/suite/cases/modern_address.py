"""Compute kernels that store through GPU addresses they read from memory. Apple's metadata marks only the buffer
slots a kernel stores through, so none of these kernels looks like it writes anything: a native dispatch has to be
recorded and ordered anyway (compute.py, FLAG_WRITES; metal2vulkan-runtime pipeline/agx.rs). The bound-slot
kernel is the control, which Apple's metadata does describe.

Expected values are exact (integer arithmetic)."""
from struct import pack

from cases.common import *  # noqa: F401,F403
import wire

N = 64
RW = 3

KS_DEVICE_ARGS = """
struct Args { device const uint *src; device uint *dst; };
kernel void @FN@(device const Args *a [[buffer(0)]], uint i [[thread_position_in_grid]]) {
    a->dst[i] = a->src[i] * 5u + 7u;
}
"""

KS_TWO_HOPS = """
struct Out { device uint *dst; };
struct Args { device const uint *src; constant Out *out; };
kernel void @FN@(constant Args &a [[buffer(0)]], uint i [[thread_position_in_grid]]) {
    a.out->dst[i] = a.src[i] ^ 0x5a5a5a5au;
}
"""

KS_BOUND = """
kernel void @FN@(device const uint *src [[buffer(0)]], device uint *dst [[buffer(1)]],
                 uint i [[thread_position_in_grid]]) {
    dst[i] = src[i] * 3u + 1u;
}
"""


def _values():
    return [(i * 2654435761) & 0x0FFFFFFF for i in range(N)]


def _words(vals):
    return b"".join(pack("<I", v & 0xFFFFFFFF) for v in vals)


def device_args():
    """The pointers in device memory: main loads them through a read-only buffer slot, then stores through one."""
    c = Case("modern_address_device_args", "modern", "kernel reads src/dst addresses from a device Args * (read-only "
             "slot) and stores through dst: no metadata field marks the write")
    vals = _values()
    src = c.buffer(_words(vals))
    dst = c.buffer(pack("<I", 0xDEADBEEF) * N)
    args = c.buffer(bytes(16))
    c.patch(args, 0, src)
    c.patch(args, 8, dst)
    pid = c.compute_pipeline(c.function(KS_DEVICE_ARGS, "kernel"))
    c.commit(wire.cs_begin(), wire.cs_use(src, RW), wire.cs_use(dst, RW), wire.cs_pipeline(pid),
             wire.cs_buffer(0, args), wire.dispatch_threads((N, 1, 1), (32, 1, 1)), wire.cs_end())
    c.check_buffer("dst", dst, 0, _words(v * 5 + 7 for v in vals), wire.spec(wire.UNSIGNED, 4, 4, N))
    return c


def two_hops():
    """The store address is two loads away: constant Args -> constant Out -> dst."""
    c = Case("modern_address_two_hops", "modern", "kernel stores through an address read through an address "
             "read from its constant argument buffer")
    vals = _values()
    src = c.buffer(_words(vals))
    dst = c.buffer(pack("<I", 0xDEADBEEF) * N)
    out = c.buffer(bytes(8))
    c.patch(out, 0, dst)
    args = c.buffer(bytes(16))
    c.patch(args, 0, src)
    c.patch(args, 8, out)
    pid = c.compute_pipeline(c.function(KS_TWO_HOPS, "kernel"))
    c.commit(wire.cs_begin(), wire.cs_use(src, RW), wire.cs_use(dst, RW), wire.cs_use(out, RW),
             wire.cs_pipeline(pid), wire.cs_buffer(0, args), wire.dispatch_threads((N, 1, 1), (32, 1, 1)),
             wire.cs_end())
    c.check_buffer("dst", dst, 0, _words(v ^ 0x5A5A5A5A for v in vals), wire.spec(wire.UNSIGNED, 4, 4, N))
    return c


def bound_control():
    """Control: the same arithmetic through bound slots, which Apple's pointer table marks written."""
    c = Case("modern_address_bound_control", "modern", "control: src and dst bound at slots 0 and 1, dst marked "
             "written by the pointer table")
    vals = _values()
    src = c.buffer(_words(vals))
    dst = c.buffer(pack("<I", 0xDEADBEEF) * N)
    pid = c.compute_pipeline(c.function(KS_BOUND, "kernel"))
    c.commit(wire.cs_begin(), wire.cs_pipeline(pid), wire.cs_buffer(0, src), wire.cs_buffer(1, dst),
             wire.dispatch_threads((N, 1, 1), (32, 1, 1)), wire.cs_end())
    c.check_buffer("dst", dst, 0, _words(v * 3 + 1 for v in vals), wire.spec(wire.UNSIGNED, 4, 4, N))
    return c


MODERN_CASES = [device_args, two_hops, bound_control]
