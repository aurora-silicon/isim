// x86Sim: MetalFX's temporal scaler as AMD FidelityFX Super Resolution 2.2.1 (host/metalfx/README.md).
//
// The framework (MetalFX.m) compiles this file at run time with the app's own device in the safe math mode, one
// "// @kernel NAME" block per library, as it does mfx_kernels.metal, and encodes the passes of one frame in FSR 2's
// order: the luminance pyramid (one dispatch per level), reconstruct and dilate, depth clip, lock, accumulate. The
// suite3d cases (tests/metal/native/suite/cases/modern_metalfx_fsr2.py) run the same kernels against the interval
// reference tests/metal/native/suite/fsr2_ref.py, which follows this file operation for operation. Keep them in step.
//
// Derived from FidelityFX Super Resolution 2.2.1 (https://github.com/GPUOpen-Effects/FidelityFX-FSR2, commit
// 1680d1edd5c034f88ebbbb793d8b88f8842cf804), src/ffx-fsr2-api/shaders/: ffx_fsr2_common.h, ffx_fsr2_sample.h,
// ffx_fsr2_compute_luminance_pyramid.h, ffx_fsr2_reconstruct_dilated_velocity_and_previous_depth.h,
// ffx_fsr2_depth_clip.h, ffx_fsr2_lock.h, ffx_fsr2_postprocess_lock_status.h, ffx_fsr2_upsample.h,
// ffx_fsr2_reproject.h, ffx_fsr2_accumulate.h, and the constants ffx_fsr2.cpp computes. The functions keep FSR 2's
// names. Their notice:
//
//   Copyright (c) 2022-2023 Advanced Micro Devices, Inc. All rights reserved.
//
//   Permission is hereby granted, free of charge, to any person obtaining a copy
//   of this software and associated documentation files (the "Software"), to deal
//   in the Software without restriction, including without limitation the rights
//   to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
//   copies of the Software, and to permit persons to whom the Software is
//   furnished to do so, subject to the following conditions:
//   The above copyright notice and this permission notice shall be included in
//   all copies or substantial portions of the Software.
//
//   THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
//   IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
//   FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
//   AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
//   LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
//   OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN
//   THE SOFTWARE.
//
// Where this port differs from FSR 2 (the README lists the same):
//   * the luminance pyramid is one dispatch per level, each texel the mean of its 2x2 children in float32; FSR 2 uses
//     AMD's single-pass downsampler (ffx_spd.h), which is not used here;
//   * the hardware bilinear samples are computed here (fsr2_bilinear: texel position uv * size - 0.5, base and
//     fraction, coordinates clamped to the texture, FSR 2's own Linear/Bilinear lerps);
//   * the history is reprojected with FSR 2's approximate Lanczos (FFX_FSR2_OPTION_REPROJECT_USE_LANCZOS_TYPE 2);
//   * a load outside a texture returns 0, as in D3D (fsr2_load0);
//   * the luma instability test keeps the 8-bit luma history as integer codes (FSR 2 compares k/255 differences in
//     float with 1/255, a rounding tie whenever two codes differ by one);
//   * no transparency-and-composition mask (MetalFX has none): its terms drop out;
//   * no RCAS: the accumulate pass writes the output;
//   * the history colour is RGBA32Float (FSR 2: RGBA16Float): AGX narrows a float written to a half texture toward
//     zero, which in the history's feedback loop would pull the accumulated colour down by up to a half step per
//     frame; a 32-bit store is exact;
//   * every lerp is written x + (y - x) * t, every length and dot product as its sums of products;
//   * every ffxPow(x, y) but pow(2, x) is written exp2(y * log2(x)) (fsr2_pow), which the reference bounds.
//
// Rules for this file (the host cross-check compiles it as C++ with tests/metal/native/metalfx_host/):
//   * vector members only through .x .y .z .w, no swizzles; scalar types float, int, uint; float4 for colours;
//   * one entry point per "// @kernel NAME" block, ending at "// @end"; shared code above the first block;
//   * compiled with the safe math mode: the reference bounds every operation, contraction included.
#ifdef __METAL_VERSION__
#include <metal_stdlib>
using namespace metal;
#define MFX_KERNEL kernel void
#define MFX_TEX texture2d<float, access::read>
#define MFX_DEPTH depth2d<float, access::read>
#define MFX_OUT texture2d<float, access::write>
#define MFX_AT(x) [[x]]
#define MFX_CONSTANT constant
#define FSR2_DEVICE device
#define FSR2_ATOMIC_UINT atomic_uint
#define FSR2_ASUINT(x) as_type<uint>(x)
#define FSR2_ASFLOAT(x) as_type<float>(x)
#define FSR2_ATOMIC_MIN(a, v) atomic_fetch_min_explicit((a), (v), memory_order_relaxed)
#define FSR2_ATOMIC_MAX(a, v) atomic_fetch_max_explicit((a), (v), memory_order_relaxed)
#else
#include "metalfx_host.h"
#endif

// ---- parameters (4-byte fields only: MetalFX.m fills the same layout) ----------------------------------------------

#define FSR2_F_REVERSED 1u          // FFX_FSR2_ENABLE_DEPTH_INVERTED (MetalFX depthReversed)
#define FSR2_F_DISPLAY_MV 2u        // motion vectors at output resolution (no FFX_FSR2_ENABLE_DISPLAY_RESOLUTION... off)
#define FSR2_F_JITTERED_MV 4u       // FFX_FSR2_ENABLE_MOTION_VECTORS_JITTER_CANCELLATION
#define FSR2_F_HDR 8u               // FFX_FSR2_ENABLE_HIGH_DYNAMIC_RANGE (float colour formats)
#define FSR2_F_AUTO_EXPOSURE 16u    // FFX_FSR2_ENABLE_AUTO_EXPOSURE: the exposure texture is the pyramid's
#define FSR2_F_EXPOSURE 32u         // an exposure texture is bound (auto, or the app's)
#define FSR2_F_REACTIVE 64u         // a reactive mask is bound
#define FSR2_F_RESET 128u           // FrameIndex() == 0

struct MFXFsr2Params {
    int renderW, renderH, maxRenderW, maxRenderH;   // RenderSize (this frame's content), MaxRenderSize
    int displayW, displayH, lumaMipW, lumaMipH;     // DisplaySize, LumaMipDimensions (MaxRenderSize / 32)
    uint colorX, colorY, depthX, depthY;            // MetalFX content offsets of the inputs
    uint motionX, motionY, reactX, reactY;
    uint outX, outY, flags, pad0;                   // output offset, FSR2_F_*
    int level, levelW, levelH, mipCount;            // pyramid dispatch: its level, the level's size; MipCount
    float jitterX, jitterY;                         // Jitter(): minus MetalFX's jitter offset (input pixels)
    float mvScaleX, mvScaleY;                       // MotionVectorScale (to UV)
    float mvCancelX, mvCancelY;                     // MotionVectorJitterCancellation (UV)
    float preExposure, prevPreExposure;
    float d2v0, d2v1, d2v2, d2v3;                   // DeviceToViewSpaceTransformFactors
    float downscaleX, downscaleY;                   // DownscaleFactor: render / display
    float deltaTime, jitterPhaseCount;              // DeltaTime, JitterSequenceLength
    float clear0, clear1, clear2, clear3;           // fsr2_clear: the value
};

// ---- ffx_fsr2_common.h ---------------------------------------------------------------------------------------------

#define FSR2_FP16_MAX 65504.0f
#define FSR2_EPSILON 1e-03f
#define FSR2_TONEMAP_EPSILON (1.0f / FSR2_FP16_MAX)
#define FSR2_FLT_MAX 3.402823466e+38f
#define fReconstructedDepthBilinearWeightThreshold 0.01f
#define fUpsampleLanczosWeightScale (1.0f / 12.0f)
#define fMaxAccumulationLanczosWeight 1.0f
#define fAverageLanczosWeightPerFrame (0.74f * fUpsampleLanczosWeightScale)
#define resetAutoExposureAverageSmoothing 1e8f
#define LUMA_MIP_LEVEL 4

static inline float fsr2_lerp(float x, float y, float t) { return x + (y - x) * t; }
static inline float fsr2_len2(float x, float y) { return sqrt(x * x + y * y); }
static inline float fsr2_len3(float x, float y, float z) { return sqrt(x * x + y * y + z * z); }

static inline float4 RGBToYCoCg(float4 c)
{
    return float4(0.25f * c.x + 0.5f * c.y + 0.25f * c.z, 0.5f * c.x - 0.5f * c.z, -0.25f * c.x + 0.5f * c.y - 0.25f * c.z,
                  0.0f);
}

static inline float4 YCoCgToRGB(float4 c) { return float4(c.x + c.y - c.z, c.x + c.z, c.x - c.y - c.z, 0.0f); }

// FSR 2's ffxPow(x, y), written exp2(y * log2(x)): every call has x >= 0 and y > 0, where the two agree (x = 0 gives
// exp2(-inf) = 0). Kept because the reference bounds it: fsr2_ref.py bounds exp2 and log2 one call at a time and has
// no bound for a general pow. (Apple's compiler lowers a general pow to a routine that reads a constant table; the
// int-3.5 native compute path takes it.) pow(2, x) (the auto exposure) stays.
static inline float fsr2_pow(float x, float y) { return exp2(y * log2(x)); }

static inline float RGBToLuma(float4 c) { return c.x * 0.2126f + c.y * 0.7152f + c.z * 0.0722f; }

static inline float RGBToPerceivedLuma(float4 c)
{
    float l = RGBToLuma(c);
    float p;
    if (l <= 216.0f / 24389.0f) p = l * (24389.0f / 27.0f);
    else p = fsr2_pow(l, 1.0f / 3.0f) * 116.0f - 16.0f;
    return p * 0.01f;
}

static inline float4 Tonemap(float4 c)
{
    float d = max(max(0.0f, c.x), max(c.y, c.z)) + 1.0f;
    return float4(c.x / d, c.y / d, c.z / d, 0.0f);
}

static inline float4 InverseTonemap(float4 c)
{
    float d = max(FSR2_TONEMAP_EPSILON, 1.0f - max(c.x, max(c.y, c.z)));
    return float4(c.x / d, c.y / d, c.z / d, 0.0f);
}

// ClampLoad / ClampCoord: clamped only in the direction of the offset
static inline int fsr2_clamp_load(int v, int o, int size)
{
    int r = v + o;
    if (o < 0) r = max(r, 0);
    if (o > 0) r = min(r, size - 1);
    return r;
}

static inline float ClampUv(float u, int tw, int rw)
{
    float l = u * float(tw);
    float c = max(0.5f, min(l, float(tw) - 0.5f));
    return c / float(rw);
}

static inline bool IsOnScreen(int x, int y, int w, int h) { return x >= 0 && y >= 0 && x < w && y < h; }

static inline float ComputeAutoExposureFromLavg(float Lavg)
{
    Lavg = exp(Lavg);
    const float S = 100.0f;
    const float K = 12.5f;
    float ExposureISO100 = log2((Lavg * S) / K);
    const float q = 0.65f;
    float Lmax = (78.0f / (q * S)) * pow(2.0f, ExposureISO100);
    return 1.0f / Lmax;
}

static inline float GetViewSpaceDepth(MFX_CONSTANT MFXFsr2Params& p, float d) { return p.d2v1 / (d - p.d2v0); }

static inline float GetMaxDistanceInMeters(MFX_CONSTANT MFXFsr2Params& p)
{
    return GetViewSpaceDepth(p, (p.flags & FSR2_F_REVERSED) != 0u ? 0.0f : 1.0f) * 1.0f;
}

static inline float4 PrepareRgb(float4 c, float e, float pre)
{
    return float4(clamp(c.x / pre * e, 0.0f, FSR2_FP16_MAX), clamp(c.y / pre * e, 0.0f, FSR2_FP16_MAX),
                  clamp(c.z / pre * e, 0.0f, FSR2_FP16_MAX), 0.0f);
}

static inline float4 UnprepareRgb(MFX_CONSTANT MFXFsr2Params& p, float4 c, float e)
{
    return float4(c.x / e * p.preExposure, c.y / e * p.preExposure, c.z / e * p.preExposure, 0.0f);
}

static inline float MinDividedByMax(float v0, float v1)
{
    float m = max(v0, v1);
    return m != 0.0f ? min(v0, v1) / m : 0.0f;
}

// ComputeHrPosFromLrPos
static inline int2 fsr2_hr_pos(MFX_CONSTANT MFXFsr2Params& p, int x, int y)
{
    float fx = ((float(x) + 0.5f - p.jitterX) / float(p.renderW)) * float(p.displayW);
    float fy = ((float(y) + 0.5f - p.jitterY) / float(p.renderH)) * float(p.displayH);
    return int2(int(floor(fx)), int(floor(fy)));
}

// ---- texture access ------------------------------------------------------------------------------------------------

static inline float4 fsr2_read(MFX_TEX t, int x, int y, uint ox, uint oy) { return t.read(uint2(ox + uint(x), oy + uint(y))); }

// a load that returns 0 outside [0, w) x [0, h), as D3D does
static inline float4 fsr2_load0(MFX_TEX t, int x, int y, int w, int h)
{
    if (x < 0 || y < 0 || x >= w || y >= h) return float4(0.0f);
    return t.read(uint2(uint(x), uint(y)));
}

static inline float fsr2_depth(MFX_DEPTH t, uint2 c) { return t.read(c); }
static inline float fsr2_depth(MFX_TEX t, uint2 c) { return t.read(c).x; }

// a hardware bilinear sample with clamp-to-edge, of the w x h texels at (ox, oy)
static inline float4 fsr2_bilinear(MFX_TEX t, float u, float v, int w, int h, uint ox, uint oy)
{
    float fx = u * float(w) - 0.5f, fy = v * float(h) - 0.5f;
    float bx = floor(fx), by = floor(fy);
    float tx = fx - bx, ty = fy - by;
    int x0 = clamp(int(bx), 0, w - 1), x1 = clamp(int(bx) + 1, 0, w - 1);
    int y0 = clamp(int(by), 0, h - 1), y1 = clamp(int(by) + 1, 0, h - 1);
    float4 c00 = fsr2_read(t, x0, y0, ox, oy), c10 = fsr2_read(t, x1, y0, ox, oy);
    float4 c01 = fsr2_read(t, x0, y1, ox, oy), c11 = fsr2_read(t, x1, y1, ox, oy);
    float4 a = float4(fsr2_lerp(c00.x, c10.x, tx), fsr2_lerp(c00.y, c10.y, tx), fsr2_lerp(c00.z, c10.z, tx),
                      fsr2_lerp(c00.w, c10.w, tx));
    float4 b = float4(fsr2_lerp(c01.x, c11.x, tx), fsr2_lerp(c01.y, c11.y, tx), fsr2_lerp(c01.z, c11.z, tx),
                      fsr2_lerp(c01.w, c11.w, tx));
    return float4(fsr2_lerp(a.x, b.x, ty), fsr2_lerp(a.y, b.y, ty), fsr2_lerp(a.z, b.z, ty), fsr2_lerp(a.w, b.w, ty));
}

// Exposure(): the auto exposure, the app's exposure texture, or none; 0 reads as 1
static inline float Exposure(MFX_CONSTANT MFXFsr2Params& p, MFX_TEX exposure)
{
    if ((p.flags & FSR2_F_EXPOSURE) == 0u) return 1.0f;
    float e = exposure.read(uint2(0u, 0u)).x;
    return e == 0.0f ? 1.0f : e;
}

// ---- ffx_fsr2_sample.h ---------------------------------------------------------------------------------------------

static inline float Lanczos2ApproxSqNoClamp(float x2)
{
    float a = (2.0f / 5.0f) * x2 - 1.0f;
    float b = (1.0f / 4.0f) * x2 - 1.0f;
    return ((25.0f / 16.0f) * a * a - (25.0f / 16.0f - 1.0f)) * (b * b);
}

static inline float Lanczos2ApproxSq(float x2) { return Lanczos2ApproxSqNoClamp(min(x2, 4.0f)); }

static inline float Lanczos2ApproxNoClamp(float x) { return Lanczos2ApproxSqNoClamp(x * x); }

static inline float4 Lanczos2Approx(float4 c0, float4 c1, float4 c2, float4 c3, float t)
{
    float w0 = Lanczos2ApproxNoClamp(-1.0f - t);
    float w1 = Lanczos2ApproxNoClamp(-0.0f - t);
    float w2 = Lanczos2ApproxNoClamp(1.0f - t);
    float w3 = Lanczos2ApproxNoClamp(2.0f - t);
    float s = w0 + w1 + w2 + w3;
    return float4((w0 * c0.x + w1 * c1.x + w2 * c2.x + w3 * c3.x) / s, (w0 * c0.y + w1 * c1.y + w2 * c2.y + w3 * c3.y) / s,
                  (w0 * c0.z + w1 * c1.z + w2 * c2.z + w3 * c3.z) / s, (w0 * c0.w + w1 * c1.w + w2 * c2.w + w3 * c3.w) / s);
}

static inline float4 fsr2_lanczos_tap(MFX_TEX t, int bx, int by, int ox, int oy, int w, int h)
{
    return fsr2_load0(t, fsr2_clamp_load(bx, ox, w), fsr2_clamp_load(by, oy, h), w, h);
}

// DeclareCustomTextureSample(HistorySample, Lanczos2Approx, FetchHistorySamples): 4x4 texels, separable, deringing
static inline float4 HistorySample(MFX_TEX t, float u, float v, int w, int h)
{
    float fx = max(0.0f, min(float(w), u * float(w) - 0.5f));
    float fy = max(0.0f, min(float(h), v * float(h) - 0.5f));
    float bxf = floor(fx), byf = floor(fy);
    float tx = fx - bxf, ty = fy - byf;
    int bx = int(bxf), by = int(byf);
    float4 r[4];
    for (int j = 0; j < 4; j++) {
        int oy = j - 1;
        r[j] = Lanczos2Approx(fsr2_lanczos_tap(t, bx, by, -1, oy, w, h), fsr2_lanczos_tap(t, bx, by, 0, oy, w, h),
                              fsr2_lanczos_tap(t, bx, by, 1, oy, w, h), fsr2_lanczos_tap(t, bx, by, 2, oy, w, h), tx);
    }
    float4 c = Lanczos2Approx(r[0], r[1], r[2], r[3], ty);
    float4 c11 = fsr2_lanczos_tap(t, bx, by, 0, 0, w, h), c21 = fsr2_lanczos_tap(t, bx, by, 1, 0, w, h);
    float4 c12 = fsr2_lanczos_tap(t, bx, by, 0, 1, w, h), c22 = fsr2_lanczos_tap(t, bx, by, 1, 1, w, h);
    float4 lo = min(min(min(c11, c21), c12), c22), hi = max(max(max(c11, c21), c12), c22);
    return clamp(c, lo, hi);
}

// ---- reconstruct and dilate (ffx_fsr2_reconstruct_dilated_velocity_and_previous_depth.h) --------------------------

static inline float4 LoadInputMotionVector(MFX_CONSTANT MFXFsr2Params& p, MFX_TEX motion, int x, int y)
{
    float4 m = fsr2_read(motion, x, y, p.motionX, p.motionY);
    float u = m.x * p.mvScaleX, v = m.y * p.mvScaleY;
    if ((p.flags & FSR2_F_JITTERED_MV) != 0u) {
        u = u - p.mvCancelX;
        v = v - p.mvCancelY;
    }
    return float4(u, v, 0.0f, 0.0f);
}

static inline float ComputeLockInputLuma(MFX_CONSTANT MFXFsr2Params& p, MFX_TEX color, MFX_TEX exposure, int x, int y)
{
    float4 c = fsr2_read(color, x, y, p.colorX, p.colorY);
    float e = Exposure(p, exposure);
    float4 rgb = float4(max(0.0f, c.x) / p.preExposure * e, max(0.0f, c.y) / p.preExposure * e,
                        max(0.0f, c.z) / p.preExposure * e, 0.0f);
    if ((p.flags & FSR2_F_HDR) != 0u) rgb = Tonemap(rgb);
    return fsr2_pow(RGBToPerceivedLuma(rgb), 1.0f / 6.0f);
}

// FindNearestDepth, the dilated motion vector, ReconstructPrevDepth (InterlockedMin of asuint(depth), Max when
// reversed: the depths are not negative, so the bits order as the values), ComputeLockInputLuma
template <typename DT>
static inline void fsr2_reconstruct_body(MFX_TEX color, DT depth, MFX_TEX motion, MFX_TEX exposure, MFX_OUT dilated_depth,
                                         MFX_OUT dilated_mv, MFX_OUT lock_luma, FSR2_DEVICE FSR2_ATOMIC_UINT* recon,
                                         MFX_CONSTANT MFXFsr2Params& p, uint2 gid)
{
    int x = int(gid.x), y = int(gid.y), rw = p.renderW, rh = p.renderH;
    if (x >= rw || y >= rh) return;
    bool reversed = (p.flags & FSR2_F_REVERSED) != 0u;
    const int ox9[9] = {0, 1, 0, 0, -1, -1, 1, -1, 1};
    const int oy9[9] = {0, 0, 1, -1, 0, 1, 1, -1, -1};
    float nd = fsr2_depth(depth, uint2(p.depthX + uint(x), p.depthY + uint(y)));
    int nx = x, ny = y;
    for (int i = 1; i < 9; i++) {
        int sx = x + ox9[i], sy = y + oy9[i];
        if (IsOnScreen(sx, sy, rw, rh)) {
            float d = fsr2_depth(depth, uint2(p.depthX + uint(sx), p.depthY + uint(sy)));
            if (reversed ? d > nd : d < nd) {
                nd = d;
                nx = sx;
                ny = sy;
            }
        }
    }
    int2 mp = (p.flags & FSR2_F_DISPLAY_MV) != 0u ? fsr2_hr_pos(p, nx, ny) : int2(nx, ny);
    float4 mv = LoadInputMotionVector(p, motion, mp.x, mp.y);
    dilated_depth.write(float4(nd, 0.0f, 0.0f, 0.0f), gid);
    dilated_mv.write(float4(mv.x, mv.y, 0.0f, 0.0f), gid);
    float k = float(fsr2_len2(mv.x * float(p.displayW), mv.y * float(p.displayH)) > 0.1f);
    float mx = mv.x * k, my = mv.y * k;
    float u = (float(x) + 0.5f) / float(rw) + mx;
    float v = (float(y) + 0.5f) / float(rh) + my;
    float fx = u * float(rw) - 0.5f, fy = v * float(rh) - 0.5f;
    float bxf = floor(fx), byf = floor(fy);
    float tx = fx - bxf, ty = fy - byf;
    int bx = int(bxf), by = int(byf);
    float w[4] = {(1.0f - tx) * (1.0f - ty), tx * (1.0f - ty), (1.0f - tx) * ty, tx * ty};
    uint bits = FSR2_ASUINT(nd);
    for (int i = 0; i < 4; i++) {
        if (w[i] > fReconstructedDepthBilinearWeightThreshold) {
            int sx = bx + (i & 1), sy = by + (i >> 1);
            if (IsOnScreen(sx, sy, rw, rh)) {
                if (reversed) FSR2_ATOMIC_MAX(&recon[sy * p.maxRenderW + sx], bits);
                else FSR2_ATOMIC_MIN(&recon[sy * p.maxRenderW + sx], bits);
            }
        }
    }
    lock_luma.write(float4(ComputeLockInputLuma(p, color, exposure, x, y), 0.0f, 0.0f, 0.0f), gid);
}

// ---- depth clip (ffx_fsr2_depth_clip.h) ----------------------------------------------------------------------------

static inline float fsr2_recon_load(FSR2_DEVICE const uint* recon, MFX_CONSTANT MFXFsr2Params& p, int x, int y)
{
    if (x < 0 || y < 0 || x >= p.maxRenderW || y >= p.maxRenderH) return 0.0f;
    return FSR2_ASFLOAT(recon[y * p.maxRenderW + x]);
}

static inline float ComputeDepthClip(MFX_CONSTANT MFXFsr2Params& p, FSR2_DEVICE const uint* recon, float u, float v,
                                     float fCurrentDepthSample)
{
    int rw = p.renderW, rh = p.renderH;
    bool reversed = (p.flags & FSR2_F_REVERSED) != 0u;
    float fCurrentDepthViewSpace = GetViewSpaceDepth(p, fCurrentDepthSample);
    float fx = u * float(rw) - 0.5f, fy = v * float(rh) - 0.5f;
    float bxf = floor(fx), byf = floor(fy);
    float tx = fx - bxf, ty = fy - byf;
    int bx = int(bxf), by = int(byf);
    float w[4] = {(1.0f - tx) * (1.0f - ty), tx * (1.0f - ty), (1.0f - tx) * ty, tx * ty};
    float fDepth = 0.0f, fWeightSum = 0.0f;
    for (int i = 0; i < 4; i++) {
        int sx = bx + (i & 1), sy = by + (i >> 1);
        if (IsOnScreen(sx, sy, rw, rh)) {
            float fWeight = w[i];
            if (fWeight > fReconstructedDepthBilinearWeightThreshold) {
                float fPrevDepthSample = fsr2_recon_load(recon, p, sx, sy);
                float fPrevNearestDepthViewSpace = GetViewSpaceDepth(p, fPrevDepthSample);
                float fDepthDiff = fCurrentDepthViewSpace - fPrevNearestDepthViewSpace;
                if (fDepthDiff > 0.0f) {
                    float fPlaneDepth = reversed ? min(fPrevDepthSample, fCurrentDepthSample)
                                                 : max(fPrevDepthSample, fCurrentDepthSample);
                    int cx = int(float(rw) * 0.5f), cy = int(float(rh) * 0.5f);
                    float zc = GetViewSpaceDepth(p, fPlaneDepth);
                    float ncx = float(cx) / float(rw) * 2.0f + -1.0f, ncy = float(cy) / float(rh) * -2.0f + 1.0f;
                    float fCenterX = p.d2v2 * ncx * zc, fCenterY = p.d2v3 * ncy * zc;
                    float zk = GetViewSpaceDepth(p, fPlaneDepth);
                    float nkx = 0.0f / float(rw) * 2.0f + -1.0f, nky = 0.0f / float(rh) * -2.0f + 1.0f;
                    float fCornerX = p.d2v2 * nkx * zk, fCornerY = p.d2v3 * nky * zk;
                    float fHalfViewportWidth = fsr2_len2(float(rw), float(rh));
                    float fDepthThreshold = max(fCurrentDepthViewSpace, fPrevNearestDepthViewSpace);
                    const float Ksep = 1.37e-05f;
                    float Kfov = fsr2_len3(fCornerX, fCornerY, zk) / fsr2_len3(fCenterX, fCenterY, zc);
                    float fRequiredDepthSeparation = Ksep * Kfov * fHalfViewportWidth * fDepthThreshold;
                    float fResolutionFactor = saturate(fsr2_len2(float(rw), float(rh)) / fsr2_len2(1920.0f, 1080.0f));
                    float fPower = fsr2_lerp(1.0f, 3.0f, fResolutionFactor);
                    fDepth = fDepth + fsr2_pow(saturate(fRequiredDepthSeparation / fDepthDiff), fPower) * fWeight;
                    fWeightSum = fWeightSum + fWeight;
                }
            }
        }
    }
    return fWeightSum > 0.0f ? saturate(1.0f - fDepth / fWeightSum) : 0.0f;
}

static inline float EvaluateSurface(MFX_CONSTANT MFXFsr2Params& p, FSR2_DEVICE const uint* recon, int x, int y)
{
    float d0 = GetViewSpaceDepth(p, fsr2_recon_load(recon, p, x, y - 1));
    float d1 = GetViewSpaceDepth(p, fsr2_recon_load(recon, p, x, y));
    float d2 = GetViewSpaceDepth(p, fsr2_recon_load(recon, p, x, y + 1));
    return 1.0f - float(((d0 - d1) > (d1 * 0.01f)) && ((d1 - d2) > (d2 * 0.01f)));
}

static inline float ComputeMotionDivergence(MFX_CONSTANT MFXFsr2Params& p, MFX_TEX motion, int px, int py, int sx, int sy)
{
    float minconvergence = 1.0f;
    float4 n = LoadInputMotionVector(p, motion, px, py);
    float fNucleusVelocityLr = fsr2_len2(n.x * float(p.renderW), n.y * float(p.renderH));
    float fMaxVelocityUv = fsr2_len2(n.x, n.y);
    if (fNucleusVelocityLr > 1e-02f) {
        for (int oy = -1; oy <= 1; oy++) {
            for (int ox = -1; ox <= 1; ox++) {
                int qx = fsr2_clamp_load(px, ox, sx), qy = fsr2_clamp_load(py, oy, sy);
                float4 m = LoadInputMotionVector(p, motion, qx, qy);
                float fVelocityUv = fsr2_len2(m.x, m.y);
                fMaxVelocityUv = max(fVelocityUv, fMaxVelocityUv);
                fVelocityUv = max(fVelocityUv, fMaxVelocityUv);
                minconvergence = min(minconvergence, (m.x / fVelocityUv) * (n.x / fVelocityUv) +
                                                         (m.y / fVelocityUv) * (n.y / fVelocityUv));
            }
        }
    }
    return saturate(1.0f - minconvergence) * saturate(fMaxVelocityUv / 0.01f);
}

static inline float ComputeDepthDivergence(MFX_CONSTANT MFXFsr2Params& p, MFX_TEX dilated_depth, int x, int y)
{
    float fMaxDistInMeters = GetMaxDistanceInMeters(p);
    float fDepthMax = 0.0f, fDepthMin = fMaxDistInMeters;
    int iMaxDistFound = 0;
    for (int oy = -1; oy < 2; oy++) {
        for (int ox = -1; ox < 2; ox++) {
            int sx = x + ox, sy = y + oy;
            float fOnScreenFactor = IsOnScreen(sx, sy, p.renderW, p.renderH) ? 1.0f : 0.0f;
            float raw = fsr2_load0(dilated_depth, sx, sy, p.maxRenderW, p.maxRenderH).x;
            float fDepth = (GetViewSpaceDepth(p, raw) * 1.0f) * fOnScreenFactor;
            iMaxDistFound |= int(fMaxDistInMeters == fDepth);
            fDepthMin = min(fDepthMin, fDepth);
            fDepthMax = max(fDepthMax, fDepth);
        }
    }
    return (1.0f - fDepthMin / fDepthMax) * (iMaxDistFound != 0 ? 0.0f : 1.0f);
}

static inline float ComputeTemporalMotionDivergence(MFX_CONSTANT MFXFsr2Params& p, MFX_TEX mv_cur, MFX_TEX mv_prev, int x, int y)
{
    float u = (float(x) + 0.5f) / float(p.renderW), v = (float(y) + 0.5f) / float(p.renderH);
    float4 mv = mv_cur.read(uint2(uint(x), uint(y)));
    float ru = ClampUv(u + mv.x, p.renderW, p.maxRenderW), rv = ClampUv(v + mv.y, p.renderH, p.maxRenderH);
    float4 pmv = fsr2_bilinear(mv_prev, ru, rv, p.maxRenderW, p.maxRenderH, 0u, 0u);
    float fPxDistance = fsr2_len2(mv.x * float(p.displayW), mv.y * float(p.displayH));
    return fPxDistance > 1.0f ? fsr2_lerp(0.0f, 1.0f - saturate(fsr2_len2(pmv.x, pmv.y) / fsr2_len2(mv.x, mv.y)),
                                          saturate(fsr2_pow(fPxDistance / 20.0f, 3.0f)))
                              : 0.0f;
}

// PreProcessReactiveMasks without the transparency-and-composition mask: (reactive, motion divergence)
static inline float PreProcessReactiveMask(MFX_CONSTANT MFXFsr2Params& p, MFX_TEX color, MFX_TEX reactive, int x, int y)
{
    float4 ref = fsr2_read(color, x, y, p.colorX, p.colorY);
    float f = 0.0f;
    float fMasksSum = 0.0f;
    float4 cs[9];
    float rs[9];
    int n = 0;
    for (int oy = -1; oy < 2; oy++) {
        for (int ox = -1; ox < 2; ox++) {
            int qx = fsr2_clamp_load(x, ox, p.renderW), qy = fsr2_clamp_load(y, oy, p.renderH);
            cs[n] = fsr2_read(color, qx, qy, p.colorX, p.colorY);
            rs[n] = (p.flags & FSR2_F_REACTIVE) != 0u ? fsr2_read(reactive, qx, qy, p.reactX, p.reactY).x : 0.0f;
            fMasksSum = fMasksSum + rs[n];
            n++;
        }
    }
    if (fMasksSum > 0.0f) {
        for (int i = 0; i < 9; i++) {
            float4 c = cs[i];
            float fMaxLenSq = max(ref.x * ref.x + ref.y * ref.y + ref.z * ref.z, c.x * c.x + c.y * c.y + c.z * c.z);
            float fSimilarity = (ref.x * c.x + ref.y * c.y + ref.z * c.z) / fMaxLenSq;
            float fSimilarityPower = 1.0f + (6.0f - fSimilarity * 6.0f);
            f = max(f, fsr2_pow(rs[i], fSimilarityPower));
        }
    }
    return f;
}

// ---- accumulate (ffx_fsr2_accumulate.h, ffx_fsr2_upsample.h, ffx_fsr2_reproject.h, ffx_fsr2_postprocess_lock_status.h)

static inline float GetShadingChangeLuma(MFX_CONSTANT MFXFsr2Params& p, MFX_TEX shading, float u, float v, float e)
{
    int iw = int(float(p.renderW) / 32.0f), ih = int(float(p.renderH) / 32.0f);
    float su = ClampUv(u, iw, p.lumaMipW), sv = ClampUv(v, ih, p.lumaMipH);
    float s = fsr2_bilinear(shading, su, sv, p.lumaMipW, p.lumaMipH, 0u, 0u).x;
    return fsr2_pow(e * exp(s), 1.0f / 6.0f);
}

static inline float ComputeMaxKernelWeight(MFX_CONSTANT MFXFsr2Params& p)
{
    float fKernelWeight = 1.0f + (1.0f / p.downscaleX - 1.0f) * 1.0f;
    return min(1.99f, fKernelWeight);
}

// a bilinear sample of the 8-bit luma history, as codes (rint(v * 255) per texel)
static inline float4 fsr2_bilinear_codes(MFX_TEX t, float u, float v, int w, int h)
{
    float fx = u * float(w) - 0.5f, fy = v * float(h) - 0.5f;
    float bx = floor(fx), by = floor(fy);
    float tx = fx - bx, ty = fy - by;
    int x0 = clamp(int(bx), 0, w - 1), x1 = clamp(int(bx) + 1, 0, w - 1);
    int y0 = clamp(int(by), 0, h - 1), y1 = clamp(int(by) + 1, 0, h - 1);
    float4 c00 = t.read(uint2(uint(x0), uint(y0))), c10 = t.read(uint2(uint(x1), uint(y0)));
    float4 c01 = t.read(uint2(uint(x0), uint(y1))), c11 = t.read(uint2(uint(x1), uint(y1)));
    c00 = float4(rint(c00.x * 255.0f), rint(c00.y * 255.0f), rint(c00.z * 255.0f), rint(c00.w * 255.0f));
    c10 = float4(rint(c10.x * 255.0f), rint(c10.y * 255.0f), rint(c10.z * 255.0f), rint(c10.w * 255.0f));
    c01 = float4(rint(c01.x * 255.0f), rint(c01.y * 255.0f), rint(c01.z * 255.0f), rint(c01.w * 255.0f));
    c11 = float4(rint(c11.x * 255.0f), rint(c11.y * 255.0f), rint(c11.z * 255.0f), rint(c11.w * 255.0f));
    float4 a = float4(fsr2_lerp(c00.x, c10.x, tx), fsr2_lerp(c00.y, c10.y, tx), fsr2_lerp(c00.z, c10.z, tx),
                      fsr2_lerp(c00.w, c10.w, tx));
    float4 b = float4(fsr2_lerp(c01.x, c11.x, tx), fsr2_lerp(c01.y, c11.y, tx), fsr2_lerp(c01.z, c11.z, tx),
                      fsr2_lerp(c01.w, c11.w, tx));
    return float4(fsr2_lerp(a.x, b.x, ty), fsr2_lerp(a.y, b.y, ty), fsr2_lerp(a.z, b.z, ty), fsr2_lerp(a.w, b.w, ty));
}

static inline void fsr2_accumulate_body(MFX_TEX motion, MFX_TEX exposure, MFX_TEX prepared, MFX_TEX dilated_reactive,
                                        MFX_TEX dilated_mv, MFX_TEX shading, MFX_TEX new_locks, MFX_OUT new_locks_next,
                                        MFX_TEX lock_in, MFX_OUT lock_out, MFX_TEX up_in, MFX_OUT up_out,
                                        MFX_TEX luma_in, MFX_OUT luma_out, MFX_OUT dst,
                                        MFX_CONSTANT MFXFsr2Params& p, uint2 gid)
{
    int x = int(gid.x), y = int(gid.y), dw = p.displayW, dh = p.displayH, rw = p.renderW, rh = p.renderH;
    if (x >= dw || y >= dh) return;
    bool hdr = (p.flags & FSR2_F_HDR) != 0u;
    float e = Exposure(p, exposure);
    // InitParams
    float u = (float(x) + 0.5f) / float(dw), v = (float(y) + 0.5f) / float(dh);
    float lu = u + p.jitterX / float(rw), lv = v + p.jitterY / float(rh);
    lu = ClampUv(lu, rw, p.maxRenderW);
    lv = ClampUv(lv, rh, p.maxRenderH);
    float4 mv;
    if ((p.flags & FSR2_F_DISPLAY_MV) != 0u) mv = LoadInputMotionVector(p, motion, x, y);
    else mv = dilated_mv.read(uint2(uint(int(u * float(rw))), uint(int(v * float(rh)))));
    float mx = mv.x, my = mv.y;
    float vel = fsr2_len2(mx * float(dw), my * float(dh));
    float ru = u + mx, rv = v + my;
    bool existing = (ru >= 0.0f && ru <= 1.0f) && (rv >= 0.0f && rv <= 1.0f);
    float dc = saturate(fsr2_bilinear(prepared, lu, lv, p.maxRenderW, p.maxRenderH, 0u, 0u).w);
    float4 masks = fsr2_bilinear(dilated_reactive, lu, lv, p.maxRenderW, p.maxRenderH, 0u, 0u);
    bool reset = (p.flags & FSR2_F_RESET) != 0u;
    bool newSample = !existing || reset;
    // ReprojectHistoryColor, ReprojectHistoryLockStatus
    float4 hist = float4(0.0f);
    float life = 0.0f, ly = 0.0f, fTemporalReactiveFactor = 0.0f;
    bool inMotion = false, newLock = false;
    if (existing && !reset) {
        float4 h = HistorySample(up_in, ru, rv, dw, dh);
        hist = RGBToYCoCg(PrepareRgb(h, e, p.prevPreExposure));
        fTemporalReactiveFactor = saturate(abs(h.w));
        inMotion = h.w < 0.0f;
        newLock = new_locks.read(gid).x > (127.0f / 255.0f);
        float4 ls = fsr2_bilinear(lock_in, ru, rv, dw, dh, 0u, 0u);
        life = ls.x;
        ly = ls.y;
    }
    float fThis = max(masks.x, fTemporalReactiveFactor);
    // UpdateLockStatus
    float fShading = GetShadingChangeLuma(p, shading, u, v, e);
    ly = ly == 0.0f ? fShading : ly;
    float fLuminanceDiff = 1.0f - MinDividedByMax(ly, fShading);
    if (newLock) {
        ly = fShading;
        life = life != 0.0f ? 2.0f : 1.0f;
    } else if (life <= 1.0f) {
        ly = fsr2_lerp(ly, fShading, 0.5f);
    } else if (fLuminanceDiff > 0.1f) {
        life = 0.0f;
    }
    fThis = max(fThis, saturate((fLuminanceDiff - 0.1f) * 10.0f));
    life = life * (1.0f - fThis);
    life = life * saturate(1.0f - masks.y);
    life = life * float(dc < 0.1f);
    float fLifetimeContribution = saturate(life - 1.0f);
    float fShadingChangeContribution = saturate(MinDividedByMax(ly, fShading));
    float fLockContribution = saturate(saturate(fLifetimeContribution * 4.0f) * fShadingChangeContribution);
    // ComputeUpsampledColorAndWeight
    float sx = (float(x) + 0.5f) * p.downscaleX, sy = (float(y) + 0.5f) * p.downscaleY;
    int ix = int(floor(sx)), iy = int(floor(sy));
    float ux = (float(ix) + 0.5f) - p.jitterX, uy = (float(iy) + 0.5f) - p.jitterY;
    bool flipCol = ux > sx, flipRow = uy > sy;
    int otx = flipCol ? -2 : -1, oty = flipRow ? -2 : -1;
    float bx = ux - sx, by = uy - sy;
    float fKernelReactiveFactor = max(fThis, newSample ? 1.0f : 0.0f);
    float fKernelBiasMax = ComputeMaxKernelWeight(p) * (1.0f - fKernelReactiveFactor);
    float fKernelBiasMin = max(1.0f, (1.0f + fKernelBiasMax) * 0.3f);
    float fKernelBiasFactor = max(0.0f, max(0.25f * dc, fKernelReactiveFactor));
    float fKernelBias = fsr2_lerp(fKernelBiasMax, fKernelBiasMin, fKernelBiasFactor);
    float fRectificationCurveBias = fsr2_lerp(-2.0f, -3.0f, saturate(vel / 50.0f));
    float4 acc = float4(0.0f);
    float accW = 0.0f;
    float4 mn = float4(0.0f), mxb = float4(0.0f), center = float4(0.0f), vec = float4(0.0f);
    float boxW = 0.0f;
    for (int row = 0; row < 3; row++) {
        for (int col = 0; col < 3; col++) {
            int cc = flipCol ? 3 - col : col, cr = flipRow ? 3 - row : row;
            float offx = bx + (float(otx) + float(cc)), offy = by + (float(oty) + float(cr));
            int qx = ix + otx + cc, qy = iy + oty + cr;
            float4 s = fsr2_load0(prepared, qx, qy, p.maxRenderW, p.maxRenderH);
            s = float4(s.x, s.y, s.z, 0.0f);
            float on = IsOnScreen(qx, qy, rw, rh) ? 1.0f : 0.0f;
            float bsx = offx * fKernelBias, bsy = offy * fKernelBias;
            float w = on * Lanczos2ApproxSq(bsx * bsx + bsy * bsy);
            acc = float4(acc.x + s.x * w, acc.y + s.y * w, acc.z + s.z * w, 0.0f);
            accW = accW + w;
            float fBoxSampleWeight = exp(fRectificationCurveBias * (offx * offx + offy * offy));
            float4 ws = s * fBoxSampleWeight;
            if (row == 0 && col == 0) {
                mn = s;
                mxb = s;
                center = ws;
                vec = s * ws;
                boxW = fBoxSampleWeight;
            } else {
                mn = min(mn, s);
                mxb = max(mxb, s);
                center = center + ws;
                vec = vec + s * ws;
                boxW = boxW + fBoxSampleWeight;
            }
        }
    }
    boxW = abs(boxW) > FSR2_EPSILON ? boxW : 1.0f;
    center = center / boxW;
    vec = vec / boxW;
    vec = float4(sqrt(abs(vec.x - center.x * center.x)), sqrt(abs(vec.y - center.y * center.y)),
                 sqrt(abs(vec.z - center.z * center.z)), 0.0f);
    float upW = accW * float(accW > FSR2_EPSILON);
    float4 up = acc;
    if (upW > FSR2_EPSILON) {
        up = float4(acc.x / upW, acc.y / upW, acc.z / upW, 0.0f);
        upW = upW * fUpsampleLanczosWeightScale;
        up = clamp(up, mn, mxb);
    }
    // ComputeLumaInstabilityFactor, in 8-bit codes
    float cur = center.x;
    if (hdr) cur = cur / (1.0f + max(0.0f, cur));
    cur = rint(cur * 255.0f);
    bool sampleHist = (max(max(dc, masks.y), fLuminanceDiff) < 0.1f) && !newSample;
    float4 lh = float4(0.0f);
    if (sampleHist) lh = fsr2_bilinear_codes(luma_in, ru, rv, dw, dh);
    float inst = 0.0f;
    float d0 = cur - lh.x;
    float fMin = abs(d0);
    if (fMin >= 1.0f) {
        float d1 = cur - lh.y;
        if (sign(d0) == sign(d1)) fMin = min(fMin, abs(d1) * 1.0f);
        d1 = cur - lh.z;
        if (sign(d0) == sign(d1)) fMin = min(fMin, abs(d1) * 1.0f);
        d1 = cur - lh.w;
        if (sign(d0) == sign(d1)) fMin = min(fMin, abs(d1) * 1.0f);
        float fBoxSizeFactor = fsr2_pow(saturate(vec.x / 0.1f), 6.0f);
        inst = float(fMin != abs(d0)) * fBoxSizeFactor;
        inst = float(inst > 1.0f / 255.0f);
        inst = inst * (1.0f - max(masks.y, fsr2_pow(fThis, 1.0f / 6.0f)));
    }
    luma_out.write(float4(cur, lh.x, lh.y, lh.z) / 255.0f, gid);
    inst = inst * float(lh.z != 0.0f);
    // ComputeBaseAccumulationWeight
    float accum = fMaxAccumulationLanczosWeight * (existing ? 1.0f : 0.0f) * (1.0f - fThis) * (1.0f - dc);
    accum = min(accum, fsr2_lerp(accum, upW * 10.0f, max(inMotion ? 1.0f : 0.0f, saturate(vel * 10.0f))));
    accum = min(accum, fsr2_lerp(accum, upW, saturate(vel / 20.0f)));
    float4 color;
    if (newSample) {
        color = YCoCgToRGB(up);
    } else {
        // RectifyHistory
        float fScaleFactorInfluence = min(20.0f, fsr2_pow(1.0f / abs(p.downscaleX * p.downscaleY), 3.0f));
        float fVecolityFactor = saturate(vel / 20.0f);
        float fBoxScaleT = max(dc, max(masks.y, fVecolityFactor));
        float fBoxScale = fsr2_lerp(fScaleFactorInfluence, 1.0f, fBoxScaleT);
        float4 sv = vec * fBoxScale;
        float4 bmin = center - sv, bmax = center + sv;
        bmin = max(mn, bmin);
        bmax = min(mxb, bmax);
        if (bmin.x > hist.x || bmin.y > hist.y || bmin.z > hist.z || hist.x > bmax.x || hist.y > bmax.y || hist.z > bmax.z) {
            float4 clamped = clamp(hist, bmin, bmax);
            float contrib = max(inst, fLockContribution);
            float fReactiveContribution = 1.0f - fsr2_pow(masks.x, 1.0f / 2.0f);
            contrib = contrib * fReactiveContribution;
            float t = saturate(contrib);
            hist = float4(fsr2_lerp(clamped.x, hist.x, t), fsr2_lerp(clamped.y, hist.y, t), fsr2_lerp(clamped.z, hist.z, t),
                          0.0f);
            accum = fsr2_lerp(min(accum, 0.1f), accum, t);
        }
        // Accumulate
        accum = max(FSR2_EPSILON, accum + upW);
        float4 upc = up;
        if (hdr) {
            upc = RGBToYCoCg(Tonemap(YCoCgToRGB(upc)));
            hist = RGBToYCoCg(Tonemap(YCoCgToRGB(hist)));
        }
        float alpha = upW / accum;
        hist = float4(fsr2_lerp(hist.x, upc.x, alpha), fsr2_lerp(hist.y, upc.y, alpha), fsr2_lerp(hist.z, upc.z, alpha), 0.0f);
        color = YCoCgToRGB(hist);
        if (hdr) color = InverseTonemap(color);
    }
    color = UnprepareRgb(p, color, e);
    // FinalizeLockStatus
    float eu = u - mx, ev = v - my;
    bool inside = (eu >= 0.0f && eu <= 1.0f) && (ev >= 0.0f && ev <= 1.0f);
    float fLifetimeDecreaseLanczosMax = p.jitterPhaseCount * fAverageLanczosWeightPerFrame;
    life = inside ? max(0.0f, life - upW / fLifetimeDecreaseLanczosMax) : 0.0f;
    // ComputeTemporalReactiveFactor
    float f = min(0.99f, fThis);
    f = max(f, fsr2_lerp(f, 0.4f, saturate(vel)));
    f = max(f * f, max(dc * 0.1f, masks.x));
    f = newSample ? 1.0f : f;
    if (saturate(vel * 10.0f) >= 1.0f) f = max(FSR2_EPSILON, f) * -1.0f;
    lock_out.write(float4(life, ly, 0.0f, 0.0f), gid);
    up_out.write(float4(color.x, color.y, color.z, f), gid);
    dst.write(float4(color.x, color.y, color.z, 1.0f), uint2(p.outX + gid.x, p.outY + gid.y));
    new_locks_next.write(float4(0.0f), gid);
}

// ---- entry points --------------------------------------------------------------------------------------------------

// @kernel fsr2_clear
// The scaler's own textures start known: dst (levelW x levelH) set to (clear0..3).
MFX_KERNEL fsr2_clear(MFX_OUT dst MFX_AT(texture(0)), MFX_CONSTANT MFXFsr2Params& p MFX_AT(buffer(0)),
                      uint2 gid MFX_AT(thread_position_in_grid))
{
    if (int(gid.x) >= p.levelW || int(gid.y) >= p.levelH) return;
    dst.write(float4(p.clear0, p.clear1, p.clear2, p.clear3), gid);
}
// @end

// @kernel fsr2_clear_depth
// The reconstructed depth to farZ (the scaler's creation, and a change of depthReversed)
MFX_KERNEL fsr2_clear_depth(FSR2_DEVICE uint* recon MFX_AT(buffer(1)), MFX_CONSTANT MFXFsr2Params& p MFX_AT(buffer(0)),
                            uint2 gid MFX_AT(thread_position_in_grid))
{
    if (int(gid.x) >= p.maxRenderW || int(gid.y) >= p.maxRenderH) return;
    recon[int(gid.y) * p.maxRenderW + int(gid.x)] = (p.flags & FSR2_F_REVERSED) != 0u ? 0u : 0x3f800000u;
}
// @end

// @kernel fsr2_pyramid
// One level of the luminance pyramid: level 0 from the input colour (log luma of the jittered bilinear sample), each
// next level the mean of the 2x2 below it (0 outside the level below). Level 4 is the shading-change luma; the last
// level's texel (0,0) is the scene's mean log luma, smoothed over time into the auto exposure.
MFX_KERNEL fsr2_pyramid(MFX_TEX color MFX_AT(texture(0)), MFX_TEX src MFX_AT(texture(1)), MFX_OUT dst MFX_AT(texture(2)),
                        MFX_OUT shading MFX_AT(texture(3)), MFX_TEX ae_prev MFX_AT(texture(4)),
                        MFX_OUT ae_cur MFX_AT(texture(5)), MFX_CONSTANT MFXFsr2Params& p MFX_AT(buffer(0)),
                        uint2 gid MFX_AT(thread_position_in_grid))
{
    int x = int(gid.x), y = int(gid.y);
    if (x >= p.levelW || y >= p.levelH) return;
    float t[4];
    if (p.level == 0) {
        for (int i = 0; i < 4; i++) {
            int tx = 2 * x + (i & 1), ty = 2 * y + (i >> 1);
            t[i] = 0.0f;
            if (tx < p.renderW && ty < p.renderH) {
                // SpdLoadSourceImage
                float u = (float(tx) + 0.5f + p.jitterX) / float(p.renderW);
                float v = (float(ty) + 0.5f + p.jitterY) / float(p.renderH);
                u = ClampUv(u, p.renderW, p.maxRenderW);
                v = ClampUv(v, p.renderH, p.maxRenderH);
                float4 c = fsr2_bilinear(color, u, v, p.maxRenderW, p.maxRenderH, p.colorX, p.colorY);
                float4 rgb = float4(c.x / p.preExposure, c.y / p.preExposure, c.z / p.preExposure, 0.0f);
                t[i] = log(max(FSR2_EPSILON, RGBToLuma(rgb)));
            }
        }
    } else {
        int pw = (p.renderW + (1 << p.level) - 1) >> p.level, ph = (p.renderH + (1 << p.level) - 1) >> p.level;
        for (int i = 0; i < 4; i++) {
            int sx = 2 * x + (i & 1), sy = 2 * y + (i >> 1);
            t[i] = sx < pw && sy < ph ? src.read(uint2(uint(sx), uint(sy))).x : 0.0f;
        }
    }
    float v = (t[0] + t[1] + t[2] + t[3]) * 0.25f;
    dst.write(float4(v, 0.0f, 0.0f, 0.0f), gid);
    if (p.level == LUMA_MIP_LEVEL && x < p.lumaMipW && y < p.lumaMipH) shading.write(float4(v, 0.0f, 0.0f, 0.0f), gid);
    if (p.level == p.mipCount - 1 && x == 0 && y == 0) {
        float prv = ae_prev.read(uint2(0u, 0u)).y;
        float result = v;
        if (prv < resetAutoExposureAverageSmoothing) result = fsr2_lerp(prv, result, 1.0f - exp(-p.deltaTime * 1.0f));
        ae_cur.write(float4(ComputeAutoExposureFromLavg(result), result, 0.0f, 0.0f), uint2(0u, 0u));
    }
}
// @end

// @kernel fsr2_reconstruct
MFX_KERNEL fsr2_reconstruct(MFX_TEX color MFX_AT(texture(0)), MFX_DEPTH depth MFX_AT(texture(1)),
                            MFX_TEX motion MFX_AT(texture(2)), MFX_TEX exposure MFX_AT(texture(3)),
                            MFX_OUT dilated_depth MFX_AT(texture(4)), MFX_OUT dilated_mv MFX_AT(texture(5)),
                            MFX_OUT lock_luma MFX_AT(texture(6)), FSR2_DEVICE FSR2_ATOMIC_UINT* recon MFX_AT(buffer(1)),
                            MFX_CONSTANT MFXFsr2Params& p MFX_AT(buffer(0)), uint2 gid MFX_AT(thread_position_in_grid))
{
    fsr2_reconstruct_body(color, depth, motion, exposure, dilated_depth, dilated_mv, lock_luma, recon, p, gid);
}
// @end

// @kernel fsr2_reconstruct_cdepth
// the same with depth in a colour format (R32Float, R16Float)
MFX_KERNEL fsr2_reconstruct_cdepth(MFX_TEX color MFX_AT(texture(0)), MFX_TEX depth MFX_AT(texture(1)),
                                   MFX_TEX motion MFX_AT(texture(2)), MFX_TEX exposure MFX_AT(texture(3)),
                                   MFX_OUT dilated_depth MFX_AT(texture(4)), MFX_OUT dilated_mv MFX_AT(texture(5)),
                                   MFX_OUT lock_luma MFX_AT(texture(6)),
                                   FSR2_DEVICE FSR2_ATOMIC_UINT* recon MFX_AT(buffer(1)),
                                   MFX_CONSTANT MFXFsr2Params& p MFX_AT(buffer(0)),
                                   uint2 gid MFX_AT(thread_position_in_grid))
{
    fsr2_reconstruct_body(color, depth, motion, exposure, dilated_depth, dilated_mv, lock_luma, recon, p, gid);
}
// @end

// @kernel fsr2_depth_clip
// The depth clip and the prepared colour (YCoCg, exposure applied), the dilated reactive masks
MFX_KERNEL fsr2_depth_clip(MFX_TEX color MFX_AT(texture(0)), MFX_TEX motion MFX_AT(texture(1)),
                           MFX_TEX reactive MFX_AT(texture(2)), MFX_TEX exposure MFX_AT(texture(3)),
                           MFX_TEX dilated_depth MFX_AT(texture(4)), MFX_TEX mv_cur MFX_AT(texture(5)),
                           MFX_TEX mv_prev MFX_AT(texture(6)), MFX_OUT prepared MFX_AT(texture(7)),
                           MFX_OUT dilated_reactive MFX_AT(texture(8)), FSR2_DEVICE const uint* recon MFX_AT(buffer(1)),
                           MFX_CONSTANT MFXFsr2Params& p MFX_AT(buffer(0)), uint2 gid MFX_AT(thread_position_in_grid))
{
    int x = int(gid.x), y = int(gid.y);
    if (x >= p.renderW || y >= p.renderH) return;
    float u = (float(x) + 0.5f) / float(p.renderW), v = (float(y) + 0.5f) / float(p.renderH);
    float4 mv = mv_cur.read(gid);
    float k = float(fsr2_len2(mv.x * float(p.displayW), mv.y * float(p.displayH)) > 0.01f);
    float mx = mv.x * k, my = mv.y * k;
    float fDilatedDepth = dilated_depth.read(gid).x;
    float dc = ComputeDepthClip(p, recon, u + mx, v + my, fDilatedDepth) * EvaluateSurface(p, recon, x, y);
    float4 c = fsr2_read(color, x, y, p.colorX, p.colorY);
    float4 rgb = PrepareRgb(float4(max(0.0f, c.x), max(0.0f, c.y), max(0.0f, c.z), 0.0f), Exposure(p, exposure),
                            p.preExposure);
    float4 ycocg = RGBToYCoCg(rgb);
    prepared.write(float4(ycocg.x, ycocg.y, ycocg.z, dc), gid);
    float md;
    if ((p.flags & FSR2_F_DISPLAY_MV) != 0u) {
        int2 hp = fsr2_hr_pos(p, x, y);
        md = ComputeMotionDivergence(p, motion, hp.x, hp.y, p.renderW, p.renderH);
    } else {
        md = ComputeMotionDivergence(p, motion, x, y, p.renderW, p.renderH);
    }
    float tmd = saturate(ComputeTemporalMotionDivergence(p, mv_cur, mv_prev, x, y) - ComputeDepthDivergence(p, dilated_depth, x, y));
    float r = PreProcessReactiveMask(p, color, reactive, x, y);
    dilated_reactive.write(float4(r, max(tmd, md), 0.0f, 0.0f), gid);
}
// @end

// @kernel fsr2_lock
// New locks on thin features (at the output pixel of each input pixel), and the reconstructed depth back to farZ
MFX_KERNEL fsr2_lock(MFX_TEX lock_luma MFX_AT(texture(0)), MFX_OUT new_locks MFX_AT(texture(1)),
                     FSR2_DEVICE uint* recon MFX_AT(buffer(1)), MFX_CONSTANT MFXFsr2Params& p MFX_AT(buffer(0)),
                     uint2 gid MFX_AT(thread_position_in_grid))
{
    int x = int(gid.x), y = int(gid.y), rw = p.renderW, rh = p.renderH;
    if (x >= rw || y >= rh) return;
    // ComputeThinFeatureConfidence
    float fNucleus = lock_luma.read(gid).x;
    float similar_threshold = 1.05f;
    float dissimilarLumaMin = FSR2_FLT_MAX, dissimilarLumaMax = 0.0f;
    uint mask = 1u << 4;
    int idx = 0;
    for (int oy = -1; oy <= 1; oy++) {
        for (int ox = -1; ox <= 1; ox++, idx++) {
            if (ox == 0 && oy == 0) continue;
            int qx = fsr2_clamp_load(x, ox, rw), qy = fsr2_clamp_load(y, oy, rh);
            float sampleLuma = lock_luma.read(uint2(uint(qx), uint(qy))).x;
            float difference = max(sampleLuma, fNucleus) / min(sampleLuma, fNucleus);
            if (difference > 0.0f && (difference < similar_threshold)) {
                mask |= 1u << uint(idx);
            } else {
                dissimilarLumaMin = min(dissimilarLumaMin, sampleLuma);
                dissimilarLumaMax = max(dissimilarLumaMax, sampleLuma);
            }
        }
    }
    bool lock = fNucleus > dissimilarLumaMax || fNucleus < dissimilarLumaMin;
    const uint rejection[4] = {(1u << 0) | (1u << 1) | (1u << 3) | (1u << 4), (1u << 1) | (1u << 2) | (1u << 4) | (1u << 5),
                               (1u << 3) | (1u << 4) | (1u << 6) | (1u << 7), (1u << 4) | (1u << 5) | (1u << 7) | (1u << 8)};
    for (int i = 0; i < 4; i++)
        if ((mask & rejection[i]) == rejection[i]) lock = false;
    if (lock) {
        int2 hp = fsr2_hr_pos(p, x, y);
        if (hp.x >= 0 && hp.y >= 0 && hp.x < p.displayW && hp.y < p.displayH)
            new_locks.write(float4(1.0f, 0.0f, 0.0f, 0.0f), uint2(uint(hp.x), uint(hp.y)));
    }
    // ClearResourcesForNextFrame
    recon[y * p.maxRenderW + x] = (p.flags & FSR2_F_REVERSED) != 0u ? 0u : 0x3f800000u;
}
// @end

// @kernel fsr2_accumulate
// Upsample this frame (Lanczos 2 over the 3x3 nearest samples), reproject and rectify the history, update the locks,
// blend, write the history (two, ping-pong), the luma history, the lock status and the output
MFX_KERNEL fsr2_accumulate(MFX_TEX motion MFX_AT(texture(0)), MFX_TEX exposure MFX_AT(texture(1)),
                           MFX_TEX prepared MFX_AT(texture(2)), MFX_TEX dilated_reactive MFX_AT(texture(3)),
                           MFX_TEX dilated_mv MFX_AT(texture(4)), MFX_TEX shading MFX_AT(texture(5)),
                           MFX_TEX new_locks MFX_AT(texture(6)), MFX_OUT new_locks_next MFX_AT(texture(7)),
                           MFX_TEX lock_in MFX_AT(texture(8)), MFX_OUT lock_out MFX_AT(texture(9)),
                           MFX_TEX up_in MFX_AT(texture(10)), MFX_OUT up_out MFX_AT(texture(11)),
                           MFX_TEX luma_in MFX_AT(texture(12)), MFX_OUT luma_out MFX_AT(texture(13)),
                           MFX_OUT dst MFX_AT(texture(14)), MFX_CONSTANT MFXFsr2Params& p MFX_AT(buffer(0)),
                           uint2 gid MFX_AT(thread_position_in_grid))
{
    fsr2_accumulate_body(motion, exposure, prepared, dilated_reactive, dilated_mv, shading, new_locks, new_locks_next,
                         lock_in, lock_out, up_in, up_out, luma_in, luma_out, dst, p, gid);
}
// @end
