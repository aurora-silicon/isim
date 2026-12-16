#include <metal_stdlib>
using namespace metal;
kernel void write_values(device uint *dst [[buffer(0)]], uint i [[thread_position_in_grid]]) {
    dst[i] = i;
}
