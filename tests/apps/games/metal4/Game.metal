#include <metal_stdlib>
using namespace metal;

struct Uniforms { float4 motion, gate, marker; };
struct Raster { float4 position [[position]]; float3 color; };

vertex Raster track(uint v [[vertex_id]], uint i [[instance_id]], constant Uniforms& u [[buffer(0)]]) {
    const float2 corners[] = {{0,0}, {1,0}, {0,1}, {0,1}, {1,0}, {1,1}};
    float2 uv = corners[v % 6];
    // The last instance draws a single unlit quad at the near plane.
    if (i == 102) {
        float2 xy = mix(u.marker.xy, u.marker.zw, uv);
        if (v >= 6) xy = u.marker.xy;
        return {float4(xy, 0, 1), float3(u.gate.w)};
    }
    float3 center, extent, material;
    if (i < 100) {
        int lane = int(i % 5) - 2;
        float z = 3.0 - float(i / 5) * 1.5 + fmod(u.motion.x, 1.5f);
        float rise = abs(lane) == 2 ? 0.65 + 0.46 * sin(1.1 * (z - u.motion.x)) : 0;
        center = float3(1.5 * lane, rise * 0.5 - 0.19, z);
        extent = float3(1.45, 0.38 + rise, 1.44);
        material = abs(lane) == 2 ? float3(0.21, 0.64, 0.95) :
                   (lane == 0 ? float3(0.29, 0.28, 0.57) : float3(0.16, 0.19, 0.39));
    } else if (i == 100) {
        center = float3(u.gate.x, 0.36, u.gate.y);
        extent = float3(1.34, 0.72, 0.55);
        material = float3(1, 0.19, 0.37);
    } else {
        center = float3(u.motion.y, 0.38 + u.motion.z, 0);
        extent = float3(0.71, 0.75, 0.81);
        material = mix(float3(1, 0.84, 0.23), float3(1, 0.12, 0.2), u.gate.z);
    }
    uint axis = v / 12;
    float3 normal = float3(0), local = float3(0);
    normal[axis] = v % 12 < 6 ? 1 : -1;
    local[axis] = normal[axis] * 0.5;
    local[(axis + 1) % 3] = uv.x - 0.5;
    local[(axis + 2) % 3] = uv.y - 0.5;
    float3 eye = center + local * extent - float3(u.motion.y * 0.34, 4.7, 6.6);
    float depth = -dot(eye, float3(0, 0.48, 0.87727));
    float y = dot(eye, float3(0, 0.87727, -0.48));
    float4 clip = float4(eye.x * 1.78 / u.motion.w, y * 1.78, depth * 1.0025 - 0.15, depth);
    float light = 0.38 + 0.78 * max(0.0f, dot(normal, normalize(float3(-0.45, 1, 0.65))));
    float fog = smoothstep(8.0f, 30.0f, depth);
    return {clip, mix(material * light, float3(0.035, 0.055, 0.15), fog)};
}

fragment float4 shade(Raster in [[stage_in]]) {
    return float4(in.color, 1);
}
