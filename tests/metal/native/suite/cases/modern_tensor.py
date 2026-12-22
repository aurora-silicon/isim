"""Metal 4 tensors (MTLTensor) in Apple-compiled kernels: tensor arguments bound through a table of 256-byte
descriptors, as libsimshim binds an MTLTensor's gpuResourceID (setBuffer: table offset: 256 * index), with each
tensor's data made resident through useResource.

The descriptor bytes are the measured behaviour of Apple-compiled kernels (tests/metal/native/tensor.py, the
reference this file must agree with): data GPU address at +0, extents (u32) at +16 + 4i (i < 4) and
+64 + 4(i - 4), byte strides (u32) of dimensions 1.. at +32 + 4(i - 1) (i <= 3) and +112 + 4(i - 4), the rank at
+54 and the data-type code at +56. Dimension 0 is the innermost; a[x, y] is x in dimension 0. Entry 0 of a table
is unused (libsimshim never gives index 0).

Every expected value is computed here exactly. Kernels compile with -std=metal4.0."""
from struct import pack

from cases.common import *  # noqa: F401,F403
import wire

STD = ("-std=metal4.0",)
READ_WRITE = 3                      # MTLResourceUsageRead | MTLResourceUsageWrite
# Element type: (data-type code, bytes). Codes are verified by bit width only (tensor.py CODES).
CODES = {"float": (1, 4), "half": (3, 2), "bfloat": (4, 2), "char": (16, 1), "uchar": (17, 1),
         "short": (18, 2), "ushort": (19, 2), "int": (20, 4), "uint": (21, 4)}
HEAD = "#include <metal_tensor>\n"


def descriptor(dims, strides, element):
    """The 256 descriptor bytes, data address 0 (patched in by tensor_table)."""
    code, size = CODES[element]
    out = bytearray(256)
    for i, d in enumerate(dims):
        at = 16 + 4 * i if i < 4 else 64 + 4 * (i - 4)
        out[at:at + 4] = pack("<I", d)
    for i in range(1, len(dims)):
        at = 32 + 4 * (i - 1) if i <= 3 else 112 + 4 * (i - 4)
        out[at:at + 4] = pack("<I", strides[i] * size)
    out[54] = len(dims)
    out[56:64] = pack("<Q", code)
    return bytes(out)


def packed(dims):
    strides, step = [], 1
    for d in dims:
        strides.append(step)
        step *= d
    return strides


def tensor_table(c, tensors):
    """tensors: [(data buffer, byte offset, dims, element strides, element)]. Tensor k takes entry k + 1.
    Returns the table and each tensor's bind offset."""
    table = c.buffer(bytes(256) + b"".join(descriptor(d, s, e) for _, _, d, s, e in tensors))
    for k, (buf, offset, *_) in enumerate(tensors):
        c.patch(table, 256 * (k + 1), buf, add=offset)
    return table, [256 * (k + 1) for k in range(len(tensors))]


def element_offset(index, strides):
    return sum(i * s for i, s in zip(index, strides))


def f32s(v):
    return pack(f"<{len(v)}f", *v)


def i32s(v):
    return pack(f"<{len(v)}i", *v)


def check_f32(c, label, buf, values):
    c.check_buffer(label, buf, 0, f32s(values), wire.spec(wire.FLOAT, 4, 4, 4))


def check_i32(c, label, buf, values):
    c.check_buffer(label, buf, 0, i32s(values), wire.spec(wire.UNSIGNED, 4, 4, 4))


KS_READ_2D = HEAD + """
kernel void @FN@(tensor<device float, dextents<int, 2>> a [[buffer(0)]], device float *o [[buffer(1)]],
                 device int *q [[buffer(2)]], uint i [[thread_position_in_grid]]) {
    int x = int(i % 3u), y = int(i / 3u);
    o[i] = a[x, y];
    if (i == 0) {
        q[0] = a.get_extent(0); q[1] = a.get_extent(1); q[2] = a.get_stride(0); q[3] = a.get_stride(1);
    }
}
"""


def tensor_read_padded():
    """A 3x4 float tensor with padded strides (1, 6), 64 bytes into its buffer: every element, both extents and
    both strides."""
    c = Case("modern_tensor_read_padded", "modern",
             "tensor<device float, dextents<int, 2>> 3x4 at strides (1, 6), bound at a nonzero buffer offset: "
             "a[x, y], get_extent(0..1), get_stride(0..1)")
    dims, strides = [3, 4], [1, 6]
    data = [-7.0] * 24
    for y in range(4):
        for x in range(3):
            data[element_offset((x, y), strides)] = x + 0.5 + 10 * y
    buf = c.buffer(f32s([-1.0] * 16 + data))
    table, (bind,) = tensor_table(c, [(buf, 64, dims, strides, "float")])
    out, q = c.buffer(bytes(48)), c.buffer(bytes(16))
    pid = c.compute_pipeline(c.function(KS_READ_2D, "kernel", extra=STD))
    c.commit(wire.cs_begin(), wire.cs_pipeline(pid), wire.cs_buffer(0, table, bind), wire.cs_buffer(1, out),
             wire.cs_buffer(2, q), wire.cs_use(buf, READ_WRITE), wire.dispatch_threads((12, 1, 1), (12, 1, 1)),
             wire.cs_end())
    check_f32(c, "elements", out, [i % 3 + 0.5 + 10 * (i // 3) for i in range(12)])
    check_i32(c, "extents-strides", q, [3, 4, 1, 6])
    return c


KS_WRITE_3D = HEAD + """
kernel void @FN@(tensor<device int, dextents<int, 3>> b [[buffer(3)]], uint3 g [[thread_position_in_grid]]) {
    b[int(g.x), int(g.y), int(g.z)] = int(g.x) + 10 * int(g.y) + 100 * int(g.z);
}
"""


def tensor_write_packed():
    """A packed 2x3x4 int tensor written by a 3D grid; 8 words after it stay untouched."""
    c = Case("modern_tensor_write_packed", "modern",
             "tensor<device int, dextents<int, 3>> 2x3x4 packed, at buffer slot 3: b[x, y, z] = x + 10y + 100z "
             "from a 2x3x4 grid; the words after the tensor stay -1")
    dims = [2, 3, 4]
    strides = packed(dims)
    buf = c.buffer(i32s([-1] * 32))
    table, (bind,) = tensor_table(c, [(buf, 0, dims, strides, "int")])
    pid = c.compute_pipeline(c.function(KS_WRITE_3D, "kernel", extra=STD))
    c.commit(wire.cs_begin(), wire.cs_pipeline(pid), wire.cs_buffer(3, table, bind), wire.cs_use(buf, READ_WRITE),
             wire.dispatch_threads((2, 3, 4), (2, 3, 4)), wire.cs_end())
    want = [-1] * 32
    for z in range(4):
        for y in range(3):
            for x in range(2):
                want[element_offset((x, y, z), strides)] = x + 10 * y + 100 * z
    check_i32(c, "tensor-and-tail", buf, want)
    return c


KS_TYPES = HEAD + """
kernel void @FN@(tensor<device half, dextents<int, 2>> h [[buffer(0)]],
                 tensor<device bfloat, dextents<int, 1>> bf [[buffer(1)]],
                 tensor<device char, dextents<uint, 2>> c8 [[buffer(2)]],
                 tensor<device ushort, dextents<short, 1>> u16 [[buffer(3)]],
                 device float *o [[buffer(4)]], device int *q [[buffer(5)]], device int *r [[buffer(6)]],
                 uint i [[thread_position_in_grid]]) {
    o[i] = float(h[int(i % 4u), int(i / 4u)]);
    o[8 + i] = float(bf[int(i)]);
    q[i] = int(c8[i % 4u, i / 4u]);
    q[8 + i] = int(u16[short(i)]);
    if (i == 0) {
        r[0] = h.get_stride(1); r[1] = int(c8.get_stride(1)); r[2] = int(c8.get_extent(0));
        r[3] = int(u16.get_extent(0)); r[4] = bf.get_extent(0); r[5] = h.get_extent(1);
    }
}
"""


def tensor_types():
    """half, bfloat, char and ushort tensors (int, uint and short indices) from one table: every element and
    the strides, which get_stride divides by each type's width."""
    c = Case("modern_tensor_types", "modern",
             "four tensors in one table, entries 1..4: half 4x2 at strides (1, 5), bfloat 8, char 4x2 (uint "
             "index) at strides (1, 7), ushort 8 (short index); elements, get_stride(1) of half and char, extents")
    hd, hs = [4, 2], [1, 5]
    half_data = [99.0] * 10
    for y in range(2):
        for x in range(4):
            half_data[element_offset((x, y), hs)] = x * 0.25 + 8 * y
    bf_values = [(i - 3) * 0.5 for i in range(8)]
    bf_raw = b"".join(pack("<f", v)[2:] for v in bf_values)   # exact in bfloat
    cd, cs = [4, 2], [1, 7]
    char_data = [99] * 14
    for y in range(2):
        for x in range(4):
            char_data[element_offset((x, y), cs)] = (x - 2) * 30 + 5 * y
    u16_values = [60000 + 7 * i for i in range(8)]
    bh = c.buffer(pack("<10e", *half_data))
    bb = c.buffer(bf_raw)
    bc = c.buffer(pack("<14b", *char_data))
    bu = c.buffer(pack("<8H", *u16_values))
    table, binds = tensor_table(c, [(bh, 0, hd, hs, "half"), (bb, 0, [8], [1], "bfloat"),
                                    (bc, 0, cd, cs, "char"), (bu, 0, [8], [1], "ushort")])
    o, q, r = c.buffer(bytes(64)), c.buffer(bytes(64)), c.buffer(bytes(32))
    pid = c.compute_pipeline(c.function(KS_TYPES, "kernel", extra=STD))
    c.commit(wire.cs_begin(), wire.cs_pipeline(pid), [wire.cs_buffer(k, table, b) for k, b in enumerate(binds)],
             wire.cs_buffer(4, o), wire.cs_buffer(5, q), wire.cs_buffer(6, r),
             [wire.cs_use(b, READ_WRITE) for b in (bh, bb, bc, bu)],
             wire.dispatch_threads((8, 1, 1), (8, 1, 1)), wire.cs_end())
    check_f32(c, "half-then-bfloat", o, [i % 4 * 0.25 + 8 * (i // 4) for i in range(8)] + bf_values)
    check_i32(c, "char-then-ushort", q, [(i % 4 - 2) * 30 + 5 * (i // 4) for i in range(8)] + u16_values)
    check_i32(c, "strides-extents", r, [5, 7, 4, 8, 8, 2, 0, 0])
    return c


KS_COPY = HEAD + """
kernel void @FN@(tensor<device float, dextents<int, 2>> a [[buffer(0)]],
                 tensor<device float, dextents<int, 2>> b [[buffer(1)]], uint2 g [[thread_position_in_grid]]) {
    b[int(g.x), int(g.y)] = a[int(g.x), int(g.y)] * 2.0f + 1.0f;
}
"""


def tensor_copy():
    """Two tensors of one table, read and written in one dispatch: a 5x3 at strides (1, 8) into a packed 5x3."""
    c = Case("modern_tensor_copy", "modern",
             "two float tensors from table entries 1 and 2: b[x, y] = 2 a[x, y] + 1, a 5x3 at strides (1, 8), "
             "b packed 5x3 with 4 trailing words that stay -1")
    dims, sa = [5, 3], [1, 8]
    sb = packed(dims)
    a_data = [-9.0] * 24
    for y in range(3):
        for x in range(5):
            a_data[element_offset((x, y), sa)] = x - 2.5 * y
    ba, bb = c.buffer(f32s(a_data)), c.buffer(f32s([-1.0] * 19))
    table, (bind_a, bind_b) = tensor_table(c, [(ba, 0, dims, sa, "float"), (bb, 0, dims, sb, "float")])
    pid = c.compute_pipeline(c.function(KS_COPY, "kernel", extra=STD))
    c.commit(wire.cs_begin(), wire.cs_pipeline(pid), wire.cs_buffer(0, table, bind_a), wire.cs_buffer(1, table, bind_b),
             wire.cs_use(ba, READ_WRITE), wire.cs_use(bb, READ_WRITE), wire.dispatch_threads((5, 3, 1), (5, 3, 1)),
             wire.cs_end())
    want = [-1.0] * 19
    for y in range(3):
        for x in range(5):
            want[element_offset((x, y), sb)] = 2 * (x - 2.5 * y) + 1
    check_f32(c, "b-and-tail", bb, want)
    return c


KS_HIGH_RANK = HEAD + """
kernel void @FN@(tensor<device float, dextents<int, 5>> a [[buffer(0)]],
                 tensor<device float, dextents<int, 12>> t [[buffer(1)]],
                 device float *o [[buffer(2)]], device int *q [[buffer(3)]]) {
    o[0] = a[1, 0, 2, 0, 1];
    o[1] = t[1, 0, 0, 0, 0, 2, 0, 0, 0, 0, 0, 1];
    q[0] = a.get_extent(2); q[1] = a.get_extent(4); q[2] = a.get_stride(3); q[3] = a.get_stride(4);
    q[4] = t.get_extent(5); q[5] = t.get_extent(11); q[6] = t.get_stride(5); q[7] = t.get_stride(6);
    q[8] = t.get_stride(11); q[9] = t.get_extent(7);
}
"""


def tensor_high_rank():
    """Extents and strides past dimension 3 (their second block of descriptor fields): rank 5 and rank 12."""
    c = Case("modern_tensor_high_rank", "modern",
             "a rank-5 tensor 2x1x3x1x2 and a rank-12 tensor 2x1x1x1x1x3x1x1x1x1x1x2, both packed: one element "
             "each, extents and strides of dimensions 2..11")
    da = [2, 1, 3, 1, 2]
    dt = [2, 1, 1, 1, 1, 3, 1, 1, 1, 1, 1, 2]
    sa, st = packed(da), packed(dt)
    ba = c.buffer(f32s([1.5 * k for k in range(12)]))
    bt = c.buffer(f32s([100 + 0.25 * k for k in range(12)]))
    table, (bind_a, bind_t) = tensor_table(c, [(ba, 0, da, sa, "float"), (bt, 0, dt, st, "float")])
    o, q = c.buffer(bytes(16)), c.buffer(bytes(48))
    pid = c.compute_pipeline(c.function(KS_HIGH_RANK, "kernel", extra=STD))
    c.commit(wire.cs_begin(), wire.cs_pipeline(pid), wire.cs_buffer(0, table, bind_a), wire.cs_buffer(1, table, bind_t),
             wire.cs_buffer(2, o), wire.cs_buffer(3, q), wire.cs_use(ba, READ_WRITE), wire.cs_use(bt, READ_WRITE),
             wire.dispatch_threads((1, 1, 1), (1, 1, 1)), wire.cs_end())
    ka = element_offset((1, 0, 2, 0, 1), sa)
    kt = element_offset((1, 0, 0, 0, 0, 2, 0, 0, 0, 0, 0, 1), st)
    check_f32(c, "elements", o, [1.5 * ka, 100 + 0.25 * kt, 0.0, 0.0])
    check_i32(c, "extents-strides", q, [da[2], da[4], sa[3], sa[4], dt[5], dt[11], st[5], st[6], st[11], dt[7],
                                            0, 0])
    return c


KS_LONG = HEAD + """
kernel void @FN@(tensor<device float, dextents<long, 3>> a [[buffer(0)]], device float *o [[buffer(1)]],
                 device int *q [[buffer(2)]], uint i [[thread_position_in_grid]]) {
    o[i] = a[long(i % 3u), long((i / 3u) % 2u), long(i / 6u)];
    if (i == 0) { q[0] = int(a.get_stride(1)); q[1] = int(a.get_stride(2)); q[2] = int(a.get_extent(2)); }
}
"""

KS_STATIC = HEAD + """
kernel void @FN@(tensor<device float, extents<int, 4, 2>> a [[buffer(0)]], device float *o [[buffer(1)]],
                 uint i [[thread_position_in_grid]]) {
    o[i] = a[int(i % 4u), int(i / 4u)];
}
"""


def tensor_index_kinds():
    """A 64-bit-index tensor (3x2x2 at strides (1, 4, 9)) and static extents (4x2 at strides (1, 6))."""
    c = Case("modern_tensor_index_kinds", "modern",
             "dextents<long, 3> 3x2x2 at strides (1, 4, 9): every element, get_stride(1..2), get_extent(2); "
             "extents<int, 4, 2> at strides (1, 6): every element")
    dl, sl = [3, 2, 2], [1, 4, 9]
    long_data = [-5.0] * 18
    for z in range(2):
        for y in range(2):
            for x in range(3):
                long_data[element_offset((x, y, z), sl)] = x + 3 * y + 6 * z + 0.125
    ds, ss = [4, 2], [1, 6]
    static_data = [-6.0] * 10
    for y in range(2):
        for x in range(4):
            static_data[element_offset((x, y), ss)] = 20 + x - 4 * y
    bl, bs = c.buffer(f32s(long_data)), c.buffer(f32s(static_data))
    table, (bind_l, bind_s) = tensor_table(c, [(bl, 0, dl, sl, "float"), (bs, 0, ds, ss, "float")])
    o1, q, o2 = c.buffer(bytes(48)), c.buffer(bytes(16)), c.buffer(bytes(32))
    p_long = c.compute_pipeline(c.function(KS_LONG, "kernel", extra=STD))
    p_static = c.compute_pipeline(c.function(KS_STATIC, "kernel", extra=STD))
    c.commit(wire.cs_begin(), wire.cs_pipeline(p_long), wire.cs_buffer(0, table, bind_l), wire.cs_buffer(1, o1),
             wire.cs_buffer(2, q), wire.cs_use(bl, READ_WRITE), wire.dispatch_threads((12, 1, 1), (12, 1, 1)),
             wire.cs_pipeline(p_static), wire.cs_buffer(0, table, bind_s), wire.cs_buffer(1, o2),
             wire.cs_use(bs, READ_WRITE), wire.dispatch_threads((8, 1, 1), (8, 1, 1)), wire.cs_end())
    check_f32(c, "long-index-elements", o1, [i % 3 + 3 * (i // 3 % 2) + 6 * (i // 6) + 0.125 for i in range(12)])
    check_i32(c, "long-index-strides", q, [4, 9, 2, 0])
    check_f32(c, "static-extents-elements", o2, [20 + i % 4 - 4 * (i // 4) for i in range(8)])
    return c


MODERN_CASES = [tensor_read_padded, tensor_write_packed, tensor_types, tensor_copy, tensor_high_rank,
                 tensor_index_kinds]
