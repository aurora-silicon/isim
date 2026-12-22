#include <metal_stdlib>
using namespace metal;

struct Uniforms { float4 motion, play, marker; };
struct Surface { float4 position [[position]]; float3 color; float2 uv; };
struct Flat { float4 position [[position]]; float4 color; };
struct Screen { float4 position [[position]]; float2 uv; };
constant float2 corners[] = {{0,0}, {1,0}, {0,1}, {0,1}, {1,0}, {1,1}};

float4 project(float3 p, float4 motion) {
    float2 orbit = float2(sin(motion.y), cos(motion.y));
    float x = dot(p.xz, float2(orbit.y, -orbit.x));
    float z = dot(p.xz, orbit);
    float y = p.y * 0.8 - z * 0.6;
    float depth = 20 - (p.y * 0.6 + z * 0.8);
    return float4(1.75 * x / motion.z, 1.75 * y, depth * 1.002 - 0.1, depth);
}

vertex Surface cube(uint v [[vertex_id]], uint i [[instance_id]], constant Uniforms& u [[buffer(0)]]) {
    float2 uv = corners[v % 6];
    uint axis = v / 12;
    float3 normal = 0, q = 0;
    normal[axis] = v % 12 < 6 ? 1 : -1;
    q[axis] = normal[axis] * 0.5;
    q[(axis + 1) % 3] = uv.x - 0.5;
    q[(axis + 2) % 3] = uv.y - 0.5;
    float3 world, tint;
    if (i < 361) {
        float2 grid = float2(i % 19, i / 19) - 9;
        float r = length(grid);
        float ripple = max(0.0f, 1.0f - abs(r - u.motion.w * 10));
        float h = 1.5 + 0.55 * sin(r - u.motion.x * 1.7) + ripple;
        world = float3(grid.x, h * 0.5 - 2.5, grid.y) + q * float3(0.93, h, 0.93);
        tint = mix(float3(0.035, 0.19, 0.39), float3(0.38, 0.07, 0.68), h * 0.38);
        tint += ripple * mix(float3(0.85, 0.15, 0.42), float3(0.08, 0.86, 0.72), u.play.y);
    } else {
        bool player = i == 361;
        float a = player ? u.motion.y : u.play.x;
        float r = player ? 5.6 : 3.5;
        world = float3(sin(a) * r, 0.85 + sin(u.motion.x * 3) * 0.24, cos(a) * r) + q * 1.16;
        tint = player ? float3(0.02, 1, 0.76) : float3(1, 0.57, 0.035);
    }
    float diffuse = max(0.0f, dot(normal, normalize(float3(0.46, 1, 0.34))));
    return {project(world, u.motion), tint * (0.38 + 1.1 * diffuse), uv};
}

fragment float4 lit(Surface in [[stage_in]], texture2d<float> tile [[texture(0)]]) {
    constexpr sampler s(coord::normalized, address::clamp_to_edge, filter::linear);
    return float4(in.color * tile.sample(s, in.uv).rgb, 1);
}

// Evaluate the same orbit at the same elapsed time regardless of frame rate.
kernel void advance(constant Uniforms& u [[buffer(0)]], device float4 *particles [[buffer(1)]],
                    uint i [[thread_position_in_grid]]) {
    float seed = fract(float(i) * 0.618034f);
    float age = fract(float(i) * 0.0281f + u.motion.x * 0.16f);
    float a = seed * 6.283185 + u.motion.x * (0.15 + 0.04 * float(i % 6));
    float r = 1.0 + 8.5 * fract(float(i) * 0.17623f);
    particles[i] = float4(r * sin(a), age * 9 - 1, r * cos(a), 1 - age);
}

vertex Flat spark(uint v [[vertex_id]], uint i [[instance_id]], constant Uniforms& u [[buffer(0)]],
                  const device float4 *particles [[buffer(1)]]) {
    float4 p = particles[i];
    float4 pos = project(p.xyz, u.motion);
    pos.xy += (corners[v] - 0.5) * float2(1 / u.motion.z, 1) * (0.04 + 0.09 * p.w);
    return {pos, float4(float3(0.35, 0.83, 1) * p.w, 1)};
}

vertex Screen screen(uint v [[vertex_id]]) {
    float2 uv = float2(v == 2 ? 2 : 0, v == 1 ? 2 : 0);
    return {float4(uv * float2(2,-2) + float2(-1,1), 0, 1), uv};
}

fragment float4 composite(Screen in [[stage_in]], texture2d<float> scene [[texture(0)]]) {
    constexpr sampler s(coord::normalized, filter::linear, address::clamp_to_edge);
    float2 delta = in.uv - 0.5;
    float3 rgb = scene.sample(s, in.uv).rgb;
    rgb.r = scene.sample(s, in.uv + 0.003 * delta).r;
    rgb.b = scene.sample(s, in.uv - 0.003 * delta).b;
    return float4(rgb * (1.14 - dot(delta, delta)), 1);
}

vertex Flat indicators(uint v [[vertex_id]], uint i [[instance_id]], constant Uniforms& u [[buffer(0)]]) {
    float4 rect, color;
    if (i < 8) {
        float x = -0.78 + float(i) * 0.197;
        rect = float4(x, -0.78, x + 0.165, -0.75);
        color = float(i) < u.play.z ? float4(0.05, 1, 0.78, 0.93) : float4(0.48, 0.63, 0.91, 0.44);
    } else if (i == 8) {
        rect = float4(-0.72, -0.68, 0.72, -0.672);
        color = float4(0.38, 0.62, 1, 0.48);
    } else if (i == 9) {
        float relative = u.play.x - u.motion.y;
        float x = atan2(sin(relative), cos(relative)) * 0.22;
        rect = float4(x - 0.02, -0.70, x + 0.02, -0.65);
        color = cos(relative) > 0.94 ? float4(0.1, 1, 0.8, 0.96) : float4(1, 0.62, 0.07, 0.92);
    } else {
        rect = u.marker;
        color = float4(float3(u.play.w), 1);
    }
    return {float4(mix(rect.xy, rect.zw, corners[v]), 0, 1), color};
}

fragment float4 solid(Flat in [[stage_in]]) { return in.color; }
