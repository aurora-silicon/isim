// The native compute suite's dynamic library test (conn/compute.rs `dylib`): a kernel of one
// library calls two functions of a Metal dynamic library, one of which calls the other.
// Integer arithmetic only, so the host computes the same bytes. Built twice:
//   x86sim tool metal -target air64-apple-ios26.0-simulator -DCOMPUTE_DYLIB -dynamiclib \
//       -install_name libcompute_dy.metallib compute_dylib.metal -o libcompute_dy.metallib
//   x86sim tool metal -target air64-apple-ios26.0-simulator compute_dylib.metal \
//       -L. -lcompute_dy -o compute_dylib.metallib
#include <metal_stdlib>
using namespace metal;

uint dy_hash(uint x, uint k);
int dy_sum(device const int *a, uint n, int bias);

#ifdef COMPUTE_DYLIB
uint dy_hash(uint x, uint k) {
    x ^= x >> 16;
    x *= 0x7feb352du;
    x ^= x >> 15;
    x *= k | 1u;
    return x ^ (x >> 16);
}

// A loop, a pointer argument and a call to the library's other function.
int dy_sum(device const int *a, uint n, int bias) {
    int s = bias;
    for (uint i = 0; i < n; i++)
        s += a[i] * int(i + 1);
    return s ^ int(dy_hash(uint(s), 3u) & 0xffu);
}
#else
struct Dylib {
    uint n;
    uint k;
};

kernel void c_dylib(device const uint *in [[buffer(0)]], device const int *rows [[buffer(1)]],
                    device uint *out [[buffer(2)]], constant Dylib &p [[buffer(3)]],
                    uint i [[thread_position_in_grid]]) {
    if (i >= p.n)
        return;
    out[2 * i + 0] = dy_hash(in[i], p.k);
    out[2 * i + 1] = uint(dy_sum(rows + 8 * i, i % 9, int(i)));
}
#endif
