// x86Sim: MetalFX for the iOS simulator, the compute kernels of every effect (host/metalfx/README.md).
//
// The framework (MetalFX.m) compiles this file at run time with the app's own device (newLibraryWithSource:), so the
// kernels reach the GPU through the simulator's Metal path like any app shader. The suite3d cases
// (tests/metal/native/suite/cases/modern_metalfx.py) run the same kernels, one entry point per library, against an
// exact rational reference (tests/metal/native/suite/metalfx_ref.py). Keep the three in step.
//
// The algorithms are our own, with two published pieces of AMD FidelityFX Super Resolution 1.0
// (https://github.com/GPUOpen-Effects/FidelityFX-FSR, MIT license: its notice follows):
//   * mfx_lanczos2: the polynomial Lanczos-2 approximation of FSR 1.0's EASU,
//     ((25/16)(2/5 x^2 - 1)^2 - 9/16)(x^2/4 - 1)^2, written here in its factored form (x^2 - 1)(x^2 - 4)^3 / 64.
//   * the sharpening lobe of mfx_spatial_sharpen: FSR 1.0's RCAS lobe and limit.
// tests/metal/native/suite/metalfx_ref.py repeats both in its exact reference. No Apple code, network or weights.
//
// FidelityFX FSR 1.0 notice, for the two pieces above:
//
//   Copyright (c) 2021 Advanced Micro Devices, Inc. All rights reserved.
//
//   Permission is hereby granted, free of charge, to any person obtaining a copy
//   of this software and associated documentation files (the "Software"), to deal
//   in the Software without restriction, including without limitation the rights
//   to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
//   copies of the Software, and to permit persons to whom the Software is
//   furnished to do so, subject to the following conditions:
//
//   The above copyright notice and this permission notice shall be included in
//   all copies or substantial portions of the Software.
//
//   THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
//   IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
//   FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT.  IN NO EVENT SHALL THE
//   AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
//   LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
//   OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN
//   THE SOFTWARE.
//
// Rules for this file (the host cross-check compiles it as C++ with tests/metal/native/metalfx_host/):
//   * vector members only through .x .y .z .w, no swizzles; scalar types float, int, uint;
//   * every texture read clamps its coordinate; nothing reads outside a texture;
//   * one entry point per "// @kernel NAME" block, ending at "// @end"; shared code above the first block;
//   * compiled with the safe math mode (no fast math): the reference is exact, the GPU must stay within the quantization
//     margins the cases check.
#ifdef __METAL_VERSION__
#include <metal_stdlib>
using namespace metal;
#define MFX_KERNEL kernel void
#define MFX_TEX texture2d<float, access::read>
#define MFX_DEPTH depth2d<float, access::read>
#define MFX_OUT texture2d<float, access::write>
#define MFX_AT(x) [[x]]
#define MFX_CONSTANT constant
#else
#include "metalfx_host.h"
#endif

// ---- parameters (4-byte fields only: the framework fills them with the same layout, MetalFX.m) ---------------------

struct MFXSpatialParams {
    uint inW, inH;       // input content size (inputContentWidth/Height)
    uint outW, outH;     // output size
    uint mode;           // MTLFXSpatialScalerColorProcessingMode: 0 perceptual, 1 linear, 2 HDR
    float sharpness;     // RCAS lobe scale, 0 (off) .. 1
    uint pad0, pad1;
};

// flags of MFXTemporalParams
#define MFX_T_RESET 1u          // no history: output is this frame alone
#define MFX_T_DEPTH_REVERSED 2u // larger depth is closer
#define MFX_T_MOTION_OUTPUT 4u  // motion vectors at output resolution, in output pixels
#define MFX_T_REACTIVE 8u       // reactive mask bound
#define MFX_T_EXPOSURE 16u      // exposure texture bound (R channel of texel (0,0))
#define MFX_T_JITTERED_MOTION 32u // motion vectors include the jitter difference of the two frames (added back)

struct MFXTemporalParams {
    uint inW, inH, outW, outH;              // input content size of this frame, output size
    uint colorX, colorY, depthX, depthY;    // content offsets of each input
    uint motionX, motionY, reactX, reactY;
    uint outX, outY, flags, pad0;           // output offset, MFX_T_* flags
    float jitterX, jitterY;                 // this frame's sample offset, input pixels
    float prevJitterX, prevJitterY;         // the previous frame's (MFX_T_JITTERED_MOTION)
    float mvScaleX, mvScaleY;               // motion vector scale to pixels
    float preExposure, pad1;
};

// flags of MFXInterpParams
#define MFX_I_NO_PREV 1u        // shouldResetHistory, or no previous frame: output is the current frame
#define MFX_I_DEPTH_REVERSED 2u
#define MFX_I_UI 4u             // UI texture bound (premultiplied, output size)
#define MFX_I_UI_COMPOSITED 8u  // the colour textures already contain the UI
#define MFX_I_DISTORTION 16u    // distortion field bound

struct MFXInterpParams {
    uint inW, inH, outW, outH;              // content size of the inputs, output size
    uint depthX, depthY, motionX, motionY;  // content offsets
    uint outX, outY, distX, distY;          // output offset, distortion region offset
    uint distW, distH, flags, pad0;         // distortion region size, MFX_I_* flags
    float mvScaleX, mvScaleY;               // motion vector scale to input pixels
    float jitterX, jitterY;                 // this frame's sample offset of depth and motion, input pixels
    float pad1, pad2, pad3, pad4;
};

// flags of MFXDenoiseParams
#define MFX_D_HIT_DISTANCE 1u   // specular hit distance texture bound
#define MFX_D_STRENGTH 2u       // denoise strength mask bound (1 = leave the pixel alone)
#define MFX_D_OVERLAY 4u        // transparency overlay bound (linear RGB, alpha = opacity)
#define MFX_D_NORMAL_UNORM 8u   // normals stored as unorm: n = 2v - 1

struct MFXDenoiseParams {
    uint inW, inH, flags, pad0;
};

struct MFXExposureParams {
    uint inW, inH, colorX, colorY;
    float preExposure, pad0, pad1, pad2;
};

// ---- shared helpers ------------------------------------------------------------------------------------------------

static inline float mfx_luma(float4 c) { return (c.x + 2.0f * c.y + c.z) * 0.25f; }

static inline float mfx_max3(float4 c) { return max(c.x, max(c.y, c.z)); }

// HDR mode of the spatial scaler: a reversible tone map by the largest channel (Reinhard), [0, inf) -> [0, 1)
static inline float4 mfx_tm(float4 c)
{
    float s = 1.0f / (1.0f + max(mfx_max3(c), 0.0f));
    return float4(c.x * s, c.y * s, c.z * s, c.w);
}

static inline float4 mfx_itm(float4 c)
{
    float s = 1.0f / max(1.0f - max(mfx_max3(c), 0.0f), 1.0f / 65536.0f);
    return float4(c.x * s, c.y * s, c.z * s, c.w);
}

// temporal blending space: exposure-scaled colour tone mapped by its luma (alpha unchanged)
static inline float4 mfx_tm_e(float4 c, float e)
{
    float4 v = float4(c.x * e, c.y * e, c.z * e, c.w);
    float s = 1.0f / (1.0f + max(mfx_luma(v), 0.0f));
    return float4(v.x * s, v.y * s, v.z * s, c.w);
}

static inline float4 mfx_itm_e(float4 t, float e)
{
    float s = 1.0f / (e * max(1.0f - max(mfx_luma(t), 0.0f), 1.0f / 65536.0f));
    return float4(t.x * s, t.y * s, t.z * s, t.w);
}

// Lanczos-2 as a polynomial in x^2 (FSR 1.0 EASU): 1 at 0, 0 at 1 and from 2 on, negative lobe between
static inline float mfx_lanczos2(float x2)
{
    if (x2 >= 4.0f) return 0.0f;
    float b = x2 - 4.0f;
    return (x2 - 1.0f) * b * b * b * (1.0f / 64.0f);
}

// the temporal reconstruction window: positive, radius 1.5 input pixels
static inline float mfx_window(float x2)
{
    float t = max(1.0f - x2 * (4.0f / 9.0f), 0.0f);
    return t * t;
}

static inline float mfx_depth(MFX_DEPTH t, uint2 c) { return t.read(c); }
static inline float mfx_depth(MFX_TEX t, uint2 c) { return t.read(c).x; }

static inline uint2 mfx_at(int x, int y, uint ox, uint oy) { return uint2(ox + uint(x), oy + uint(y)); }

// bilinear read at texel coordinate (u, v) (texel centres at integers), clamped to [0, w-1] x [0, h-1]
static inline float4 mfx_bilinear(MFX_TEX t, float u, float v, int w, int h, uint ox, uint oy)
{
    float fu = floor(u), fv = floor(v);
    float a = u - fu, b = v - fv;
    int x0 = int(fu), y0 = int(fv);
    int xa = clamp(x0, 0, w - 1), xb = clamp(x0 + 1, 0, w - 1);
    int ya = clamp(y0, 0, h - 1), yb = clamp(y0 + 1, 0, h - 1);
    float4 c00 = t.read(mfx_at(xa, ya, ox, oy)), c10 = t.read(mfx_at(xb, ya, ox, oy));
    float4 c01 = t.read(mfx_at(xa, yb, ox, oy)), c11 = t.read(mfx_at(xb, yb, ox, oy));
    return (c00 * (1.0f - a) + c10 * a) * (1.0f - b) + (c01 * (1.0f - a) + c11 * a) * b;
}

// The input texel (in [0,w-1] x [0,h-1]) of the 3x3 around (kx, ky) with the closest depth; the first in row order on
// a tie. Motion is read there (depth dilation of the motion vectors).
template <typename DT>
static inline int2 mfx_closest(DT depth, int kx, int ky, int w, int h, uint ox, uint oy, bool reversed)
{
    int2 best = int2(clamp(kx, 0, w - 1), clamp(ky, 0, h - 1));
    float bz = 0.0f;
    bool first = true;
    for (int j = -1; j <= 1; j++) {
        for (int i = -1; i <= 1; i++) {
            int x = clamp(kx + i, 0, w - 1), y = clamp(ky + j, 0, h - 1);
            float z = mfx_depth(depth, mfx_at(x, y, ox, oy));
            if (first || (reversed ? z > bz : z < bz)) {
                bz = z;
                best = int2(x, y);
                first = false;
            }
        }
    }
    return best;
}

// ---- temporal scaler (and the last pass of the denoised scaler) ----------------------------------------------------
// TAAU: this frame's jittered samples reconstructed at the output pixel with a positive 3x3 window, the history
// reprojected by the depth-dilated motion vector and read bilinearly, clamped to the samples' range, then blended
// (1/8 of this frame, more where the reactive mask says, all of it on a reset or a history position off screen). The
// blend runs in an exposure-scaled luma tone map; history keeps linear colour divided by the pre-exposure.
template <typename DT>
static inline void mfx_temporal_body(MFX_TEX color, DT depth, MFX_TEX motion, MFX_TEX reactive, MFX_TEX exposure,
                                     MFX_TEX hist_in, MFX_OUT hist_out, MFX_OUT dst,
                                     MFX_CONSTANT MFXTemporalParams& p, uint2 gid)
{
    if (gid.x >= p.outW || gid.y >= p.outH) return;
    int iw = int(p.inW), ih = int(p.inH), ow = int(p.outW), oh = int(p.outH);
    float sx = float(p.inW) / float(p.outW), sy = float(p.inH) / float(p.outH);
    float qx = (float(gid.x) + 0.5f) * sx, qy = (float(gid.y) + 0.5f) * sy;
    // texel i was sampled at i + 0.5 + jitter: the nearest sample to q is floor(q - jitter)
    int kx = int(floor(qx - p.jitterX)), ky = int(floor(qy - p.jitterY));
    float e = (p.flags & MFX_T_EXPOSURE) != 0u ? max(exposure.read(uint2(0u, 0u)).x, 1.0f / 65536.0f) : 1.0f;
    float pre = p.preExposure;
    float4 cur = float4(0.0f), lo = float4(0.0f), hi = float4(0.0f);
    float sw = 0.0f;
    for (int j = -1; j <= 1; j++) {
        for (int i = -1; i <= 1; i++) {
            int x = clamp(kx + i, 0, iw - 1), y = clamp(ky + j, 0, ih - 1);
            float4 c = color.read(mfx_at(x, y, p.colorX, p.colorY));
            float4 t = mfx_tm_e(float4(c.x / pre, c.y / pre, c.z / pre, c.w), e);
            float dx = float(kx + i) + 0.5f + p.jitterX - qx, dy = float(ky + j) + 0.5f + p.jitterY - qy;
            float w = mfx_window(dx * dx + dy * dy);
            cur = cur + t * w;
            sw += w;
            lo = (i == -1 && j == -1) ? t : min(lo, t);
            hi = (i == -1 && j == -1) ? t : max(hi, t);
        }
    }
    cur = cur / sw;
    // motion, in output pixels. Jittered motion vectors come from each frame's jittered projection: a point at x
    // (input pixels, unjittered) is sampled by the texel at x - jitter, so its vector holds (x' - prevJitter) -
    // (x - jitter) = (x' - x) - (prevJitter - jitter), and adding prevJitter - jitter back leaves the motion.
    float mx, my;
    float jdx = (p.flags & MFX_T_JITTERED_MOTION) != 0u ? p.prevJitterX - p.jitterX : 0.0f;
    float jdy = (p.flags & MFX_T_JITTERED_MOTION) != 0u ? p.prevJitterY - p.jitterY : 0.0f;
    if ((p.flags & MFX_T_MOTION_OUTPUT) != 0u) {
        float4 m = motion.read(uint2(p.motionX + gid.x, p.motionY + gid.y));
        mx = m.x * p.mvScaleX + jdx / sx;
        my = m.y * p.mvScaleY + jdy / sy;
    } else {
        int2 b = mfx_closest(depth, kx, ky, iw, ih, p.depthX, p.depthY, (p.flags & MFX_T_DEPTH_REVERSED) != 0u);
        float4 m = motion.read(mfx_at(b.x, b.y, p.motionX, p.motionY));
        mx = (m.x * p.mvScaleX + jdx) / sx;
        my = (m.y * p.mvScaleY + jdy) / sy;
    }
    float alpha = 1.0f / 8.0f;
    if ((p.flags & MFX_T_REACTIVE) != 0u) {
        int x = clamp(kx, 0, iw - 1), y = clamp(ky, 0, ih - 1);
        alpha = max(alpha, clamp(reactive.read(mfx_at(x, y, p.reactX, p.reactY)).x, 0.0f, 1.0f));
    }
    // the history position of this pixel's centre, in output pixels
    float hx = float(gid.x) + 0.5f + mx, hy = float(gid.y) + 0.5f + my;
    bool valid = (p.flags & MFX_T_RESET) == 0u && hx >= 0.0f && hy >= 0.0f && hx <= float(ow) && hy <= float(oh);
    float4 res = cur;
    if (valid) {
        float4 h = mfx_tm_e(mfx_bilinear(hist_in, hx - 0.5f, hy - 0.5f, ow, oh, 0u, 0u), e);
        h = clamp(h, lo, hi);
        res = h + (cur - h) * alpha;
    }
    float4 lin = mfx_itm_e(res, e);
    hist_out.write(lin, gid);
    dst.write(float4(lin.x * pre, lin.y * pre, lin.z * pre, lin.w), uint2(p.outX + gid.x, p.outY + gid.y));
}

// ---- frame interpolator --------------------------------------------------------------------------------------------
// The frame halfway between the previous and the current one. Colour (current, previous, UI) is at output resolution,
// depth and motion at input resolution (the scaler's input). A point at x in the current frame was at x + mv in the
// previous one, so at the midpoint y it is read from the current frame at y - mv/2 and from the previous at y + mv/2,
// both bilinear; mv is the depth-dilated motion at y (input pixels, the depth/motion texel nearest y once this frame's
// jitter is taken out), in output pixels. The two are averaged. The distortion field moves where each output pixel
// reads (output pixels). The UI (premultiplied) goes on top; with uiComposited the colour frames contain it and it is
// taken out first.
template <typename DT>
static inline void mfx_interp_body(MFX_TEX color, MFX_TEX prev, DT depth, MFX_TEX motion, MFX_TEX ui,
                                   MFX_TEX distortion, MFX_OUT dst, MFX_CONSTANT MFXInterpParams& p, uint2 gid)
{
    if (gid.x >= p.outW || gid.y >= p.outH) return;
    int iw = int(p.inW), ih = int(p.inH), ow = int(p.outW), oh = int(p.outH);
    float sx = float(p.inW) / float(p.outW), sy = float(p.inH) / float(p.outH);
    float rx = float(p.outW) / float(p.inW), ry = float(p.outH) / float(p.inH);
    float px = float(gid.x) + 0.5f, py = float(gid.y) + 0.5f;
    if ((p.flags & MFX_I_DISTORTION) != 0u) {
        uint dx = p.distX + (gid.x * p.distW) / p.outW, dy = p.distY + (gid.y * p.distH) / p.outH;
        float4 d = distortion.read(uint2(dx, dy));
        px += d.x;
        py += d.y;
    }
    int kx = int(floor(px * sx - p.jitterX)), ky = int(floor(py * sy - p.jitterY));
    int2 b = mfx_closest(depth, kx, ky, iw, ih, p.depthX, p.depthY, (p.flags & MFX_I_DEPTH_REVERSED) != 0u);
    float4 m = motion.read(mfx_at(b.x, b.y, p.motionX, p.motionY));
    float mx = m.x * p.mvScaleX * rx * 0.5f, my = m.y * p.mvScaleY * ry * 0.5f;
    float4 c = mfx_bilinear(color, px - mx - 0.5f, py - my - 0.5f, ow, oh, 0u, 0u);
    float4 r = c;
    if ((p.flags & MFX_I_NO_PREV) == 0u) {
        float4 o = mfx_bilinear(prev, px + mx - 0.5f, py + my - 0.5f, ow, oh, 0u, 0u);
        r = (c + o) * 0.5f;
    }
    if ((p.flags & MFX_I_UI) != 0u) {
        float4 u = ui.read(gid);
        if ((p.flags & MFX_I_UI_COMPOSITED) != 0u) {
            if (u.w < 1.0f) {
                float s = 1.0f / (1.0f - u.w);
                r = float4((r.x - u.x) * s, (r.y - u.y) * s, (r.z - u.z) * s, r.w);
            }
        }
        float k = 1.0f - u.w;
        r = float4(u.x + r.x * k, u.y + r.y * k, u.z + r.z * k, u.w + r.w * k);
    }
    dst.write(r, uint2(p.outX + gid.x, p.outY + gid.y));
}

// ---- temporal denoised scaler, first pass (input resolution) -------------------------------------------------------
// Demodulate by the albedo, filter 5x5 with a [1 2 3 2 1]^2 kernel weighted by normal agreement (max(0, n.n')^8) and
// relative depth difference, narrowed on glossy specular pixels (less where the reflection hit is far) and where the
// strength mask asks, remodulate, then composite the transparency overlay. The temporal pass follows (mfx_temporal).
template <typename DT>
static inline void mfx_denoise_body(MFX_TEX color, DT depth, MFX_TEX dalb, MFX_TEX salb, MFX_TEX normal,
                                    MFX_TEX rough, MFX_TEX hit, MFX_TEX strength, MFX_TEX overlay, MFX_OUT dst,
                                    MFX_CONSTANT MFXDenoiseParams& p, uint2 gid)
{
    if (gid.x >= p.inW || gid.y >= p.inH) return;
    int w = int(p.inW), h = int(p.inH), x0 = int(gid.x), y0 = int(gid.y);
    float floorA = 1.0f / 256.0f;
    float4 da = dalb.read(gid), sa = salb.read(gid);
    float4 ai = float4(max(da.x + sa.x, floorA), max(da.y + sa.y, floorA), max(da.z + sa.z, floorA), 1.0f);
    float4 ci = color.read(gid);
    float4 ni = normal.read(gid);
    if ((p.flags & MFX_D_NORMAL_UNORM) != 0u) ni = float4(ni.x * 2.0f - 1.0f, ni.y * 2.0f - 1.0f, ni.z * 2.0f - 1.0f, 0.0f);
    float zi = mfx_depth(depth, gid);
    float fs = min(mfx_luma(sa) / max(mfx_luma(float4(da.x + sa.x, da.y + sa.y, da.z + sa.z, 0.0f)), floorA), 1.0f);
    float gloss = fs * (1.0f - clamp(rough.read(gid).x, 0.0f, 1.0f));
    if ((p.flags & MFX_D_HIT_DISTANCE) != 0u) gloss = gloss / (1.0f + max(hit.read(gid).x, 0.0f));
    float s = 1.0f - gloss;
    if ((p.flags & MFX_D_STRENGTH) != 0u) s = s * (1.0f - clamp(strength.read(gid).x, 0.0f, 1.0f));
    float4 sum = float4(ci.x / ai.x, ci.y / ai.y, ci.z / ai.z, 0.0f) * 9.0f;
    float sw = 9.0f;
    for (int j = -2; j <= 2; j++) {
        for (int i = -2; i <= 2; i++) {
            if (i == 0 && j == 0) continue;
            int x = clamp(x0 + i, 0, w - 1), y = clamp(y0 + j, 0, h - 1);
            uint2 c = uint2(uint(x), uint(y));
            float4 nj = normal.read(c);
            if ((p.flags & MFX_D_NORMAL_UNORM) != 0u) nj = float4(nj.x * 2.0f - 1.0f, nj.y * 2.0f - 1.0f, nj.z * 2.0f - 1.0f, 0.0f);
            float d = max(ni.x * nj.x + ni.y * nj.y + ni.z * nj.z, 0.0f);
            d = d * d;
            d = d * d;
            d = d * d;
            float zj = mfx_depth(depth, c);
            float wz = max(1.0f - 32.0f * abs(zi - zj) / max(max(zi, zj), 1.0f / 1024.0f), 0.0f);
            float k = float((3 - abs(i)) * (3 - abs(j)));
            float wt = k * d * wz * s;
            float4 a = dalb.read(c), b = salb.read(c), cj = color.read(c);
            float4 aj = float4(max(a.x + b.x, floorA), max(a.y + b.y, floorA), max(a.z + b.z, floorA), 1.0f);
            sum = sum + float4(cj.x / aj.x, cj.y / aj.y, cj.z / aj.z, 0.0f) * wt;
            sw += wt;
        }
    }
    float4 r = float4(sum.x / sw * ai.x, sum.y / sw * ai.y, sum.z / sw * ai.z, ci.w);
    if ((p.flags & MFX_D_OVERLAY) != 0u) {
        float4 o = overlay.read(gid);
        float k = 1.0f - o.w;
        r = float4(r.x * k + o.x * o.w, r.y * k + o.y * o.w, r.z * k + o.z * o.w, r.w);
    }
    dst.write(r, gid);
}

// ---- entry points --------------------------------------------------------------------------------------------------

// @kernel mfx_spatial_upscale
// Edge-adaptive Lanczos-2 (EASU-style): a 4x4 neighbourhood, the kernel squeezed across the local luma gradient and
// stretched along it as the gradient grows, normalized, clamped to the 2x2 around the sample (no ringing). HDR mode
// works in the reversible tone map. Output: the intermediate (RGBA32Float) the sharpen pass reads.
MFX_KERNEL mfx_spatial_upscale(MFX_TEX src MFX_AT(texture(0)), MFX_OUT dst MFX_AT(texture(1)),
                               MFX_CONSTANT MFXSpatialParams& p MFX_AT(buffer(0)),
                               uint2 gid MFX_AT(thread_position_in_grid))
{
    if (gid.x >= p.outW || gid.y >= p.outH) return;
    float sx = float(2u * gid.x + 1u) * float(p.inW) / float(2u * p.outW) - 0.5f;
    float sy = float(2u * gid.y + 1u) * float(p.inH) / float(2u * p.outH) - 0.5f;
    float bxf = floor(sx), byf = floor(sy);
    float fx = sx - bxf, fy = sy - byf;
    int bx = int(bxf), by = int(byf), mxi = int(p.inW) - 1, myi = int(p.inH) - 1;
    float4 c[4][4];
    float l[4][4];
    for (int j = 0; j < 4; j++) {
        for (int i = 0; i < 4; i++) {
            int x = clamp(bx - 1 + i, 0, mxi), y = clamp(by - 1 + j, 0, myi);
            float4 v = src.read(uint2(uint(x), uint(y)));
            if (p.mode == 2u) v = mfx_tm(v);
            c[j][i] = v;
            l[j][i] = mfx_luma(v);
        }
    }
    // the luma gradient at the sample: central differences at the 2x2, bilinear
    float gx = 0.0f, gy = 0.0f;
    for (int j = 1; j <= 2; j++) {
        for (int i = 1; i <= 2; i++) {
            float w = (i == 1 ? 1.0f - fx : fx) * (j == 1 ? 1.0f - fy : fy);
            gx += w * (l[j][i + 1] - l[j][i - 1]) * 0.5f;
            gy += w * (l[j + 1][i] - l[j - 1][i]) * 0.5f;
        }
    }
    // x^2 = |d|^2 (1 - a/2) + 1.5 (d.g)^2 / (|g|^2 + T), a = |g|^2 / (|g|^2 + T): isotropic on flat areas; on a strong
    // edge 2x across the gradient and 1/2 along it
    float e2 = gx * gx + gy * gy;
    float t = 1.0f / 64.0f;
    float a = e2 / (e2 + t), k = 1.5f / (e2 + t);
    float4 sum = float4(0.0f);
    float sw = 0.0f;
    for (int j = 0; j < 4; j++) {
        for (int i = 0; i < 4; i++) {
            float dx = float(bx - 1 + i) - sx, dy = float(by - 1 + j) - sy;
            float dg = dx * gx + dy * gy;
            float w = mfx_lanczos2((dx * dx + dy * dy) * (1.0f - 0.5f * a) + dg * dg * k);
            sum = sum + c[j][i] * w;
            sw += w;
        }
    }
    float4 lo = min(min(c[1][1], c[1][2]), min(c[2][1], c[2][2]));
    float4 hi = max(max(c[1][1], c[1][2]), max(c[2][1], c[2][2]));
    float4 r = sw > 1.0f / 256.0f ? clamp(sum / sw, lo, hi) : c[fy < 0.5f ? 1 : 2][fx < 0.5f ? 1 : 2];
    if (p.mode == 2u) r = mfx_itm(r);
    dst.write(r, gid);
}
// @end

// @kernel mfx_spatial_sharpen
// RCAS-style sharpening (FSR 1.0 lobe) of the upscaled image: one negative lobe for the cross neighbours, limited so it
// never pushes a channel out of [0, 1], scaled by the sharpness. HDR mode works in the reversible tone map.
MFX_KERNEL mfx_spatial_sharpen(MFX_TEX src MFX_AT(texture(0)), MFX_OUT dst MFX_AT(texture(1)),
                               MFX_CONSTANT MFXSpatialParams& p MFX_AT(buffer(0)),
                               uint2 gid MFX_AT(thread_position_in_grid))
{
    if (gid.x >= p.outW || gid.y >= p.outH) return;
    int x = int(gid.x), y = int(gid.y), mxi = int(p.outW) - 1, myi = int(p.outH) - 1;
    float4 e = src.read(gid);
    float4 n = src.read(uint2(uint(x), uint(max(y - 1, 0))));
    float4 s = src.read(uint2(uint(x), uint(min(y + 1, myi))));
    float4 w = src.read(uint2(uint(max(x - 1, 0)), uint(y)));
    float4 f = src.read(uint2(uint(min(x + 1, mxi)), uint(y)));
    if (p.mode == 2u) {
        e = mfx_tm(e);
        n = mfx_tm(n);
        s = mfx_tm(s);
        w = mfx_tm(w);
        f = mfx_tm(f);
    }
    float4 mn = min(min(n, s), min(w, f)), mx = max(max(n, s), max(w, f));
    float eps = 1.0f / 65536.0f;
    float lr = max(-min(mn.x, e.x) / max(4.0f * mx.x, eps), (1.0f - max(mx.x, e.x)) / min(4.0f * mn.x - 4.0f, -eps));
    float lg = max(-min(mn.y, e.y) / max(4.0f * mx.y, eps), (1.0f - max(mx.y, e.y)) / min(4.0f * mn.y - 4.0f, -eps));
    float lb = max(-min(mn.z, e.z) / max(4.0f * mx.z, eps), (1.0f - max(mx.z, e.z)) / min(4.0f * mn.z - 4.0f, -eps));
    float lobe = max(-0.1875f, min(max(lr, max(lg, lb)), 0.0f)) * p.sharpness;
    float4 r = (e + (n + s + w + f) * lobe) / (4.0f * lobe + 1.0f);
    r = float4(r.x, r.y, r.z, e.w);
    if (p.mode == 2u) r = mfx_itm(r);
    dst.write(r, gid);
}
// @end

// @kernel mfx_temporal
MFX_KERNEL mfx_temporal(MFX_TEX color MFX_AT(texture(0)), MFX_DEPTH depth MFX_AT(texture(1)),
                        MFX_TEX motion MFX_AT(texture(2)), MFX_TEX reactive MFX_AT(texture(3)),
                        MFX_TEX exposure MFX_AT(texture(4)), MFX_TEX hist_in MFX_AT(texture(5)),
                        MFX_OUT hist_out MFX_AT(texture(6)), MFX_OUT dst MFX_AT(texture(7)),
                        MFX_CONSTANT MFXTemporalParams& p MFX_AT(buffer(0)),
                        uint2 gid MFX_AT(thread_position_in_grid))
{
    mfx_temporal_body(color, depth, motion, reactive, exposure, hist_in, hist_out, dst, p, gid);
}
// @end

// @kernel mfx_temporal_cdepth
// the same with depth in a colour format (R32Float, R16Float)
MFX_KERNEL mfx_temporal_cdepth(MFX_TEX color MFX_AT(texture(0)), MFX_TEX depth MFX_AT(texture(1)),
                               MFX_TEX motion MFX_AT(texture(2)), MFX_TEX reactive MFX_AT(texture(3)),
                               MFX_TEX exposure MFX_AT(texture(4)), MFX_TEX hist_in MFX_AT(texture(5)),
                               MFX_OUT hist_out MFX_AT(texture(6)), MFX_OUT dst MFX_AT(texture(7)),
                               MFX_CONSTANT MFXTemporalParams& p MFX_AT(buffer(0)),
                               uint2 gid MFX_AT(thread_position_in_grid))
{
    mfx_temporal_body(color, depth, motion, reactive, exposure, hist_in, hist_out, dst, p, gid);
}
// @end

// @kernel mfx_interpolate
MFX_KERNEL mfx_interpolate(MFX_TEX color MFX_AT(texture(0)), MFX_TEX prev MFX_AT(texture(1)),
                           MFX_DEPTH depth MFX_AT(texture(2)), MFX_TEX motion MFX_AT(texture(3)),
                           MFX_TEX ui MFX_AT(texture(4)), MFX_TEX distortion MFX_AT(texture(5)),
                           MFX_OUT dst MFX_AT(texture(6)), MFX_CONSTANT MFXInterpParams& p MFX_AT(buffer(0)),
                           uint2 gid MFX_AT(thread_position_in_grid))
{
    mfx_interp_body(color, prev, depth, motion, ui, distortion, dst, p, gid);
}
// @end

// @kernel mfx_interpolate_cdepth
MFX_KERNEL mfx_interpolate_cdepth(MFX_TEX color MFX_AT(texture(0)), MFX_TEX prev MFX_AT(texture(1)),
                                  MFX_TEX depth MFX_AT(texture(2)), MFX_TEX motion MFX_AT(texture(3)),
                                  MFX_TEX ui MFX_AT(texture(4)), MFX_TEX distortion MFX_AT(texture(5)),
                                  MFX_OUT dst MFX_AT(texture(6)), MFX_CONSTANT MFXInterpParams& p MFX_AT(buffer(0)),
                                  uint2 gid MFX_AT(thread_position_in_grid))
{
    mfx_interp_body(color, prev, depth, motion, ui, distortion, dst, p, gid);
}
// @end

// @kernel mfx_denoise
MFX_KERNEL mfx_denoise(MFX_TEX color MFX_AT(texture(0)), MFX_DEPTH depth MFX_AT(texture(1)),
                       MFX_TEX dalb MFX_AT(texture(2)), MFX_TEX salb MFX_AT(texture(3)),
                       MFX_TEX normal MFX_AT(texture(4)), MFX_TEX rough MFX_AT(texture(5)),
                       MFX_TEX hit MFX_AT(texture(6)), MFX_TEX strength MFX_AT(texture(7)),
                       MFX_TEX overlay MFX_AT(texture(8)), MFX_OUT dst MFX_AT(texture(9)),
                       MFX_CONSTANT MFXDenoiseParams& p MFX_AT(buffer(0)),
                       uint2 gid MFX_AT(thread_position_in_grid))
{
    mfx_denoise_body(color, depth, dalb, salb, normal, rough, hit, strength, overlay, dst, p, gid);
}
// @end

// @kernel mfx_denoise_cdepth
MFX_KERNEL mfx_denoise_cdepth(MFX_TEX color MFX_AT(texture(0)), MFX_TEX depth MFX_AT(texture(1)),
                              MFX_TEX dalb MFX_AT(texture(2)), MFX_TEX salb MFX_AT(texture(3)),
                              MFX_TEX normal MFX_AT(texture(4)), MFX_TEX rough MFX_AT(texture(5)),
                              MFX_TEX hit MFX_AT(texture(6)), MFX_TEX strength MFX_AT(texture(7)),
                              MFX_TEX overlay MFX_AT(texture(8)), MFX_OUT dst MFX_AT(texture(9)),
                              MFX_CONSTANT MFXDenoiseParams& p MFX_AT(buffer(0)),
                              uint2 gid MFX_AT(thread_position_in_grid))
{
    mfx_denoise_body(color, depth, dalb, salb, normal, rough, hit, strength, overlay, dst, p, gid);
}
// @end

#ifdef __METAL_VERSION__
// @kernel mfx_auto_exposure
// Auto exposure: one threadgroup of 256 threads sums the luma of the input content (pre-exposure removed) in a fixed
// order, then exposure = 1/4 / mean luma (mid grey at 1/4), written to texel (0,0) of an R32Float texture.
MFX_KERNEL mfx_auto_exposure(MFX_TEX color MFX_AT(texture(0)), MFX_OUT dst MFX_AT(texture(1)),
                             MFX_CONSTANT MFXExposureParams& p MFX_AT(buffer(0)),
                             uint tid MFX_AT(thread_index_in_threadgroup))
{
    threadgroup float part[256];
    float acc = 0.0f;
    uint n = p.inW * p.inH;
    for (uint k = tid; k < n; k += 256u) {
        float4 c = color.read(uint2(p.colorX + k % p.inW, p.colorY + k / p.inW));
        acc += max(mfx_luma(c) / p.preExposure, 0.0f);
    }
    part[tid] = acc;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint s = 128u; s > 0u; s >>= 1) {
        if (tid < s) part[tid] += part[tid + s];
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    if (tid == 0u) dst.write(float4(0.25f / max(part[0] / float(n), 1.0f / 4096.0f), 0.0f, 0.0f, 1.0f), uint2(0u, 0u));
}
// @end
#endif
