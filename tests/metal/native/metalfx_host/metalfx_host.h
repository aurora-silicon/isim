// x86Sim: just enough of the Metal Shading Language, in C++, to compile host/metalfx/mfx_kernels.metal and
// host/metalfx/mfx_fsr2.metal on the build host and run their kernels on the CPU (tests/metal/native/test_metalfx.py
// checks them against suite/metalfx_ref.py and suite/fsr2_ref.py). Only what those files use: float4/int2/uint2 with
// .x .y .z .w, component-wise arithmetic, the scalar functions below, buffers as plain arrays (an atomic is a plain
// read-modify-write: one thread at a time), and textures as handles to float images (read clamps nothing: an
// out-of-range read aborts; the test stores each written texel in its format after the dispatch).
#pragma once
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

typedef unsigned int uint;

struct float4 {
    float x, y, z, w;
    float4() : x(0), y(0), z(0), w(0) {}
    explicit float4(float v) : x(v), y(v), z(v), w(v) {}
    float4(float a, float b, float c, float d) : x(a), y(b), z(c), w(d) {}
};
struct int2 {
    int x, y;
    int2() : x(0), y(0) {}
    int2(int a, int b) : x(a), y(b) {}
};
struct uint2 {
    uint x, y;
    uint2() : x(0), y(0) {}
    uint2(uint a, uint b) : x(a), y(b) {}
};

static inline float4 operator+(float4 a, float4 b) { return float4(a.x + b.x, a.y + b.y, a.z + b.z, a.w + b.w); }
static inline float4 operator-(float4 a, float4 b) { return float4(a.x - b.x, a.y - b.y, a.z - b.z, a.w - b.w); }
static inline float4 operator*(float4 a, float s) { return float4(a.x * s, a.y * s, a.z * s, a.w * s); }
static inline float4 operator*(float4 a, float4 b) { return float4(a.x * b.x, a.y * b.y, a.z * b.z, a.w * b.w); }
static inline float4 operator/(float4 a, float s) { return float4(a.x / s, a.y / s, a.z / s, a.w / s); }
static inline float4 min(float4 a, float4 b)
{
    return float4(std::min(a.x, b.x), std::min(a.y, b.y), std::min(a.z, b.z), std::min(a.w, b.w));
}
static inline float4 max(float4 a, float4 b)
{
    return float4(std::max(a.x, b.x), std::max(a.y, b.y), std::max(a.z, b.z), std::max(a.w, b.w));
}
static inline float4 clamp(float4 v, float4 lo, float4 hi) { return min(max(v, lo), hi); }
static inline float min(float a, float b) { return std::min(a, b); }
static inline float max(float a, float b) { return std::max(a, b); }
static inline float clamp(float v, float lo, float hi) { return std::min(std::max(v, lo), hi); }
static inline int min(int a, int b) { return std::min(a, b); }
static inline int max(int a, int b) { return std::max(a, b); }
static inline int clamp(int v, int lo, int hi) { return std::min(std::max(v, lo), hi); }
static inline float floor(float v) { return std::floor(v); }
static inline float abs(float v) { return std::fabs(v); }
static inline int abs(int v) { return v < 0 ? -v : v; }
static inline float saturate(float v) { return std::min(std::max(v, 0.0f), 1.0f); }
static inline float sqrt(float v) { return std::sqrt(v); }
static inline float exp(float v) { return std::exp(v); }
static inline float exp2(float v) { return std::exp2(v); }
static inline float log(float v) { return std::log(v); }
static inline float log2(float v) { return std::log2(v); }
static inline float pow(float x, float y) { return std::pow(x, y); }
static inline float rint(float v) { return std::nearbyint(v); }
static inline float sign(float v) { return v > 0.0f ? 1.0f : v < 0.0f ? -1.0f : 0.0f; }
static inline uint msl_asuint(float v)
{
    uint u;
    std::memcpy(&u, &v, 4);
    return u;
}
static inline float msl_asfloat(uint u)
{
    float v;
    std::memcpy(&v, &u, 4);
    return v;
}
#define FSR2_DEVICE
#define FSR2_ATOMIC_UINT uint
#define FSR2_ASUINT(x) msl_asuint(x)
#define FSR2_ASFLOAT(x) msl_asfloat(x)
#define FSR2_ATOMIC_MIN(a, v) (*(a) = std::min(*(a), (v)))
#define FSR2_ATOMIC_MAX(a, v) (*(a) = std::max(*(a), (v)))

// An image of float4 texels (a depth image keeps its value in .x).
struct HostImage {
    uint w = 0, h = 0;
    std::vector<float4> px;
    float4& at(uint2 c)
    {
        if (c.x >= w || c.y >= h) {
            std::fprintf(stderr, "metalfx_host: access (%u,%u) outside %ux%u\n", c.x, c.y, w, h);
            std::abort();
        }
        return px[size_t(c.y) * w + c.x];
    }
};

struct HostTex {
    HostImage* img = nullptr;
    float4 read(uint2 c) const { return img->at(c); }
    void write(float4 v, uint2 c) const { img->at(c) = v; }
};
struct HostDepth {
    HostImage* img = nullptr;
    float read(uint2 c) const { return img->at(c).x; }
};

#define MFX_KERNEL void
#define MFX_TEX HostTex
#define MFX_DEPTH HostDepth
#define MFX_OUT HostTex
#define MFX_AT(x)
#define MFX_CONSTANT const
