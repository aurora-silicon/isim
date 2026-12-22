#include <metal_stdlib>
using namespace metal;

vertex float4 fullscreen(uint id [[vertex_id]]) {
    float x = (id == 1) ? 3.0f : -1.0f;
    float y = (id == 2) ? 3.0f : -1.0f;
    return float4(x, y, 0.0f, 1.0f);
}

fragment half4 solid(constant half4 &color [[buffer(0)]]) {
    return color;
}
