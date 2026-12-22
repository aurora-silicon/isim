"""Metal Shader ML tensor operations (Metal Performance Primitives, mpp::tensor_ops) in Apple-compiled kernels.

A kernel that calls a tensor operation leaves its implementation to the runtime. The native worker links it from
the simulator runtime at pipeline build (tests/metal/native/runtimelib.py in a worker that carries tensor_ops
linking; a native row needs such a worker); the linked kernel then binds its tensors as every tensor kernel does
(modern_tensor.py, whose helpers these cases use).

matmul2d, as the Metal Performance Primitives header documents it: with dimension 0 innermost, the left operand A
has extents (K, M), the right operand B (N, K) and the destination C (N, M), so

    C[n, m] = sum over k of A[k, m] * B[n, k]                      (mode::multiply)
    C[n, m] = C[n, m] + sum over k of A[k, m] * B[n, k]           (mode::multiply_accumulate)

With transpose_right, B has extents (K, N) and B[k, n] replaces B[n, k]. A threadgroup of execution_simdgroups<4>
(128 threads) computes one 64 x 32 (M x N) tile from slices of A, B and C; matmul2d checks every tile against the
extents of the unsliced tensors. Each mode::multiply case starts its destination at zero, the state the header's
example assumes, and keeps sentinel words after it that no tile may write. The cooperative case runs matmul2d into
a cooperative destination tensor instead: get_multidimensional_index(i) gives element i's (column, row) within the
tile, as the header documents it, and store() writes the tile to C.

Every input is a small integer, so every product and partial sum is an integer below 2048 in magnitude: exact in
half and float in any order, and the expected outputs below are exact.

The kernels include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>, which the toolchain does not carry: it
is the iOS simulator SDK's MetalPerformancePrimitives framework (Xcode 27.3). headers() finds it: $S3D_MPP_HEADERS (a
directory holding MetalPerformancePrimitives/), else the SDK the native toolchain setup keeps ($SDK_IOS, else
sdks/iPhoneSimulator.sdk of this checkout or of the main checkout this worktree belongs to: `make sdks`, gitignored).
build.py prints which one it used. With none of them these builders raise by name, so build.py counts them as build
errors (never skipped)."""
import os
from pathlib import Path
from struct import pack

import case

from cases.common import *  # noqa: F401,F403
from cases.modern_tensor import READ_WRITE, STD, check_f32, element_offset, f32s, packed, tensor_table
import wire

HEAD = ("#include <metal_tensor>\n#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>\n"
        "using namespace mpp::tensor_ops;\n")
TILE_M, TILE_N, THREADS = 64, 32, 128


MPP = "MetalPerformancePrimitives/MetalPerformancePrimitives.h"
FRAMEWORKS = "System/Library/Frameworks"


def checkouts():
    """This isim checkout, then (for a worktree) the main checkout it belongs to: where `make sdks` puts sdks/."""
    root = Path(__file__).resolve().parents[5]
    yield root
    git = root / ".git"
    if git.is_file():
        gitdir = git.read_text().partition("gitdir:")[2].strip()
        if "/.git/worktrees/" in gitdir:
            yield Path(gitdir.split("/.git/worktrees/")[0])


def headers():
    """(front-end flags, where): the Metal Performance Primitives headers this build compiles against."""
    inc = os.environ.get("S3D_MPP_HEADERS")
    if inc:
        if not (Path(inc) / MPP).is_file():
            raise FileNotFoundError(f"S3D_MPP_HEADERS={inc} holds no {MPP}")
        return ("-I", str(Path(inc).resolve())), f"S3D_MPP_HEADERS {Path(inc).resolve()}"
    sdks = [Path(os.environ["SDK_IOS"])] if os.environ.get("SDK_IOS") else \
        [c / "sdks/iPhoneSimulator.sdk" for c in checkouts()]
    for sdk in sdks:
        fw = sdk / FRAMEWORKS
        if (fw / "MetalPerformancePrimitives.framework/Headers/MetalPerformancePrimitives.h").is_file():
            return ("-F", str(fw.resolve())), f"SDK {sdk.resolve()}"
    raise FileNotFoundError(f"no {MPP}: set S3D_MPP_HEADERS, or SDK_IOS, or run `make sdks` (docs/DEVELOPMENT.md); "
                            f"looked in {', '.join(str(s) for s in sdks)}")


def flags():
    """The front-end flags of a tensor_ops kernel: Metal 4 and the Metal Performance Primitives headers."""
    inc, where = headers()
    case.BUILD_INPUTS["MetalPerformancePrimitives headers"] = where
    return STD + inc


def a_value(k, m):
    return (3 * k + 5 * m) % 7 - 3


def b_value(n, k):
    return (2 * n + 3 * k + 1) % 5 - 2


def c_value(n, m):
    return (n - 2 * m) % 11 - 5


def product(n, m, depth):
    return sum(a_value(k, m) * b_value(n, k) for k in range(depth))


def fill(dims, strides, value, pad):
    """The elements of a 2D tensor at `strides`, every other word `pad`."""
    out = [pad] * (strides[1] * (dims[1] - 1) + dims[0])
    for y in range(dims[1]):
        for x in range(dims[0]):
            out[element_offset((x, y), strides)] = value(x, y)
    return out


def halves(values):
    return pack(f"<{len(values)}e", *values)


def check_f16(c, label, buf, values):
    c.check_buffer(label, buf, 0, halves(values), wire.spec(wire.HALF, 2, 2, 2))


KS_MATMUL = HEAD + """
kernel void @FN@(tensor<device @A@, dextents<int32_t, 2>> A [[buffer(0)]],
                 tensor<device @B@, dextents<int32_t, 2>> B [[buffer(1)]],
                 tensor<device @C@, dextents<int32_t, 2>> C [[buffer(2)]],
                 uint2 tgid [[threadgroup_position_in_grid]]) {
    constexpr auto desc = matmul2d_descriptor(64, 32, static_cast<int>(dynamic_extent), false, @TR@, false,
                                              matmul2d_descriptor::mode::@MODE@);
    matmul2d<desc, execution_simdgroups<4>> op;
    auto mA = A.slice(0, tgid.y * 64);
    auto mB = B.slice(@BSLICE@);
    auto mC = C.slice(tgid.x * 32, tgid.y * 64);
    op.run(mA, mB, mC);
}
"""


def matmul_kernel(a, b, out, transpose_right=False, accumulate=False):
    return (KS_MATMUL.replace("@A@", a).replace("@B@", b).replace("@C@", out)
            .replace("@TR@", "true" if transpose_right else "false")
            .replace("@MODE@", "multiply_accumulate" if accumulate else "multiply")
            .replace("@BSLICE@", "0, tgid.x * 32" if transpose_right else "tgid.x * 32, 0"))


def matmul_case(name, about, *, m, n, k, a_type, b_type, c_type, a_strides=None, transpose_right=False,
                accumulate=False, tail=8):
    """One matmul2d dispatch over ceil(N / 32) x ceil(M / 64) threadgroups from tensors of one table: A at
    `a_strides` (packed by default, padding words 1000), B packed, C packed with `tail` sentinel words after it."""
    c = Case(name, "modern", about)
    a_dims = [k, m]
    a_strides = a_strides or packed(a_dims)
    b_dims = [k, n] if transpose_right else [n, k]
    b_at = (lambda x, y: b_value(y, x)) if transpose_right else b_value
    c_dims = [n, m]
    a_words = fill(a_dims, a_strides, a_value, 1000)
    b_words = fill(b_dims, packed(b_dims), b_at, 0)
    start = c_value if accumulate else (lambda x, y: 0)
    c_words = fill(c_dims, packed(c_dims), start, 0) + [-1] * tail
    encode = {"half": halves, "float": f32s}
    ba, bb, bc = (c.buffer(encode[t](v)) for t, v in ((a_type, a_words), (b_type, b_words), (c_type, c_words)))
    table, binds = tensor_table(c, [(ba, 0, a_dims, a_strides, a_type), (bb, 0, b_dims, packed(b_dims), b_type),
                                    (bc, 0, c_dims, packed(c_dims), c_type)])
    pid = c.compute_pipeline(c.function(matmul_kernel(a_type, b_type, c_type, transpose_right, accumulate),
                                        "kernel", extra=flags()))
    groups = (-(-n // TILE_N), -(-m // TILE_M), 1)
    c.commit(wire.cs_begin(), wire.cs_pipeline(pid), [wire.cs_buffer(i, table, b) for i, b in enumerate(binds)],
             [wire.cs_use(x, READ_WRITE) for x in (ba, bb, bc)],
             wire.dispatch_threadgroups(groups, (THREADS, 1, 1)), wire.cs_end())
    want = fill(c_dims, packed(c_dims), lambda x, y: start(x, y) + product(x, y, k), 0) + [-1] * tail
    (check_f16 if c_type == "half" else check_f32)(c, "c-and-tail", bc, want)
    return c


def tensor_ops_matmul_half_float():
    """half x half -> float, one 64 x 32 tile, K = 16."""
    return matmul_case(
        "modern_tensor_ops_matmul_half_float",
        "matmul2d<(64, 32, dynamic K), execution_simdgroups<4>> half A 16x64 times half B 32x16 into float C 32x64 "
        "(dimension 0 innermost), one threadgroup of 128 threads; C starts at zero, 8 words after it stay -1",
        m=64, n=32, k=16, a_type="half", b_type="half", c_type="float")


def tensor_ops_matmul_float_edges():
    """float x float -> float over 2 x 2 threadgroups with partial edge tiles, A at padded strides."""
    return matmul_case(
        "modern_tensor_ops_matmul_float_edges",
        "matmul2d float A 20x96 at strides (1, 24) (padding words 1000) times float B 40x20 into float C 40x96: "
        "2x2 threadgroups, the second tile partial in M (32 of 64 rows) and in N (8 of 32 columns); C starts at "
        "zero, 8 words after it stay -1",
        m=96, n=40, k=20, a_type="float", b_type="float", c_type="float", a_strides=[1, 24])


def tensor_ops_matmul_transpose_half():
    """half x half -> half with transpose_right (B is K x N)."""
    return matmul_case(
        "modern_tensor_ops_matmul_transpose_half",
        "matmul2d transpose_right: half A 24x64 times half B 24x32 (B[k, n]) into half C 32x64, one threadgroup; "
        "C starts at zero, 8 halves after it stay -1",
        m=64, n=32, k=24, a_type="half", b_type="half", c_type="half", transpose_right=True)


def tensor_ops_matmul_accumulate():
    """mode::multiply_accumulate: C += A B on a nonzero C."""
    return matmul_case(
        "modern_tensor_ops_matmul_accumulate",
        "matmul2d mode::multiply_accumulate: float C 32x64 starting at (n - 2m) mod 11 - 5 plus half A 8x64 "
        "times half B 32x8, one threadgroup; 8 words after C stay -1",
        m=64, n=32, k=8, a_type="half", b_type="half", c_type="float", accumulate=True)


KS_INLINE = HEAD + """
kernel void @FN@(device half *pa [[buffer(0)]], device half *pb [[buffer(1)]], device float *pc [[buffer(2)]],
                 constant int4 &dims [[buffer(3)]]) {
    auto A = tensor<device half, dextents<int32_t, 2>, tensor_inline>(pa, dextents<int32_t, 2>(dims.x, dims.y));
    auto B = tensor<device half, dextents<int32_t, 2>, tensor_inline>(pb, dextents<int32_t, 2>(dims.z, dims.x));
    auto C = tensor<device float, dextents<int32_t, 2>, tensor_inline>(pc, dextents<int32_t, 2>(dims.z, dims.y));
    constexpr auto desc = matmul2d_descriptor(64, 32, static_cast<int>(dynamic_extent), false, false, false,
                                              matmul2d_descriptor::mode::multiply);
    matmul2d<desc, execution_simdgroups<4>> op;
    op.run(A, B, C);
}
"""


def tensor_ops_matmul_inline():
    """Tensors built in the kernel from plain buffers (tensor_inline): no tensor table at all."""
    c = Case("modern_tensor_ops_matmul_inline", "modern",
             "matmul2d on tensor_inline tensors over plain device buffers, extents from a constant int4 "
             "(K, M, N) = (16, 48, 24): half A 16x48 times half B 24x16 into float C 24x48, one threadgroup "
             "(a partial tile); C starts at zero, 8 words after it stay -1")
    m, n, k = 48, 24, 16
    a_words = fill([k, m], packed([k, m]), a_value, 0)
    b_words = fill([n, k], packed([n, k]), b_value, 0)
    ba, bb = c.buffer(halves(a_words)), c.buffer(halves(b_words))
    bc = c.buffer(f32s([0.0] * (n * m) + [-1.0] * 8))
    pid = c.compute_pipeline(c.function(KS_INLINE, "kernel", extra=flags()))
    c.commit(wire.cs_begin(), wire.cs_pipeline(pid), wire.cs_buffer(0, ba), wire.cs_buffer(1, bb),
             wire.cs_buffer(2, bc), wire.cs_bytes(3, pack("<4i", k, m, n, 0)),
             wire.dispatch_threadgroups((1, 1, 1), (THREADS, 1, 1)), wire.cs_end())
    check_f32(c, "c-and-tail", bc, fill([n, m], packed([n, m]), lambda x, y: product(x, y, k), 0) + [-1] * 8)
    return c


KS_COOPERATIVE = HEAD + """
kernel void @FN@(tensor<device half, dextents<int32_t, 2>> A [[buffer(0)]],
                 tensor<device half, dextents<int32_t, 2>> B [[buffer(1)]],
                 tensor<device float, dextents<int32_t, 2>> C [[buffer(2)]],
                 tensor<device float, dextents<int32_t, 2>> bias [[buffer(3)]],
                 uint2 tgid [[threadgroup_position_in_grid]]) {
    constexpr auto desc = matmul2d_descriptor(64, 32, static_cast<int>(dynamic_extent));
    matmul2d<desc, execution_simdgroups<4>> op;
    auto mA = A.slice(0, tgid.y * 64);
    auto mB = B.slice(tgid.x * 32, 0);
    auto mC = C.slice(tgid.x * 32, tgid.y * 64);
    auto mBias = bias.slice(tgid.x * 32, tgid.y * 64);
    auto cT = op.get_destination_cooperative_tensor<
        __tensor_ops_detail::__remove_addrspace_t<decltype(mA)>,
        __tensor_ops_detail::__remove_addrspace_t<decltype(mB)>, float>();
    #pragma clang loop unroll(full)
    for (uint16_t i = 0; i < cT.get_capacity(); ++i) {
        if (cT.is_valid_element(i))
            cT[i] = 0;
    }
    op.run(mA, mB, cT);
    auto bT = op.get_destination_cooperative_tensor<
        __tensor_ops_detail::__remove_addrspace_t<decltype(mA)>,
        __tensor_ops_detail::__remove_addrspace_t<decltype(mB)>, float>();
    bT.load(mBias);
    #pragma clang loop unroll(full)
    for (uint16_t i = 0; i < cT.get_capacity(); ++i) {
        if (cT.is_valid_element(i)) {
            auto idx = cT.get_multidimensional_index(i);
            cT[i] = 2.0f * cT[i] + bT[i] + float(idx[0]) - 2.0f * float(idx[1]);
        }
    }
    cT.store(mC);
}
"""


def tensor_ops_matmul_cooperative():
    """matmul2d into a cooperative destination tensor, a bias loaded in its layout, an epilogue on each element's
    tile coordinate, then a store: the header's cooperative_tensor example."""
    c = Case("modern_tensor_ops_matmul_cooperative", "modern",
             "matmul2d into get_destination_cooperative_tensor (zeroed), half A 16x128 times half B 64x16 over 2x2 "
             "threadgroups; a float bias 64x128 loaded into a second cooperative tensor; each valid element becomes "
             "2 (A B) + bias + n_local - 2 m_local (get_multidimensional_index: column, row within the 32x64 "
             "tile) and is stored to float C 64x128; 8 words after C stay -1")
    m, n, k = 128, 64, 16
    a_dims, b_dims, c_dims = [k, m], [n, k], [n, m]
    ba = c.buffer(halves(fill(a_dims, packed(a_dims), a_value, 0)))
    bb = c.buffer(halves(fill(b_dims, packed(b_dims), b_value, 0)))
    bc = c.buffer(f32s([-1.0] * (n * m + 8)))
    bias = c.buffer(f32s(fill(c_dims, packed(c_dims), c_value, 0)))
    table, binds = tensor_table(c, [(ba, 0, a_dims, packed(a_dims), "half"), (bb, 0, b_dims, packed(b_dims), "half"),
                                    (bc, 0, c_dims, packed(c_dims), "float"),
                                    (bias, 0, c_dims, packed(c_dims), "float")])
    pid = c.compute_pipeline(c.function(KS_COOPERATIVE, "kernel", extra=flags()))
    c.commit(wire.cs_begin(), wire.cs_pipeline(pid), [wire.cs_buffer(i, table, b) for i, b in enumerate(binds)],
             [wire.cs_use(x, READ_WRITE) for x in (ba, bb, bc, bias)],
             wire.dispatch_threadgroups((n // TILE_N, m // TILE_M, 1), (THREADS, 1, 1)), wire.cs_end())
    want = fill(c_dims, packed(c_dims), lambda x, y: 2 * product(x, y, k) + c_value(x, y) + x % TILE_N
                - 2 * (y % TILE_M), 0) + [-1] * 8
    check_f32(c, "c-and-tail", bc, want)
    return c


MODERN_CASES = [tensor_ops_matmul_half_float, tensor_ops_matmul_float_edges, tensor_ops_matmul_transpose_half,
                tensor_ops_matmul_accumulate, tensor_ops_matmul_inline, tensor_ops_matmul_cooperative]
