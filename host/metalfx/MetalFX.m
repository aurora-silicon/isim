// x86Sim: MetalFX.framework for the iOS simulator (host/metalfx/README.md).
//
// The simulator runtime has no MetalFX. This is our own implementation of its public API (the iPhoneOS SDK's
// MetalFX headers): the descriptors with their documented defaults, and the spatial scaler, temporal scaler, frame
// interpolator and temporal denoised scaler, each for Metal 3 command buffers and for Metal 4 (MTL4FX: an
// MTL4CommandBuffer and pipelines built by an MTL4Compiler). Every effect runs our own compute kernels
// (mfx_kernels.metal, and mfx_fsr2.metal for the temporal scaler, embedded at build time), compiled with the app's own
// device in the safe math mode, one entry point per library, so they reach the GPU through the simulator's Metal path
// like any app shader. The suite3d cases (tests/metal/native/suite/cases/modern_metalfx.py and
// modern_metalfx_fsr2.py) run the same kernels with the same parameter blocks and texture indices against an exact
// reference.
//
// What is not implemented is refused, loudly: creating an effect returns nil and prints "refused: MetalFX: <why>";
// an encode that cannot run prints it and encodes nothing (Metal 4: the command buffer is refused, so its commit
// reports an error). No Apple code, network or weights. The embedded kernel sources carry their own notices
// (mfx_kernels.metal: two pieces of AMD FidelityFX FSR 1.0, MIT; mfx_fsr2.metal: a port of AMD FidelityFX FSR 2.2.1's
// temporal upscaler, MIT).
//
// The temporal scaler's frame setup (fsr2_encode) follows FSR 2.2.1's ffx_fsr2.cpp
// (https://github.com/GPUOpen-Effects/FidelityFX-FSR2, commit 1680d1edd5c034f88ebbbb793d8b88f8842cf804,
// src/ffx-fsr2-api/ffx_fsr2.cpp): the jitter phase count (ffxFsr2GetJitterPhaseCount, approached one step a frame),
// the device-to-view-depth factors (setupDeviceDepthToViewSpaceDepthParams), the frame index and what a reset clears,
// and FSR 2's internal resources and formats. That file's notice:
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
// The rest of this file is our own.
#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#import <MetalFX/MetalFX.h>
#import <objc/runtime.h>
#include <float.h>
#include <stdarg.h>
#include <stdio.h>
#include <string.h>

#include "mfx_source.h"   // build.sh: mfx_kernels.metal and mfx_fsr2.metal as the C strings mfx_kernels_metal and
                          // mfx_fsr2_metal

#define MFX_SPATIAL_SHARPNESS 0.5f  // the RCAS lobe scale of the spatial scaler (MFX_SPATIAL_SHARPNESS in the cases)
#define MFX_MIN_SCALE 1.0f          // input content scale (output / input) the scalers take
#define MFX_MAX_SCALE 3.0f
#define MFX_RING_SLOTS 256          // Metal 4: parameter blocks in flight (a few per encode)
#define MFX_RING_SLOT 256

// ---- parameter blocks: the layouts of mfx_kernels.metal ------------------------------------------------------------

typedef struct {
    uint32_t inW, inH, outW, outH, mode;
    float sharpness;
    uint32_t pad0, pad1;
} MFXSpatialParams;

enum { MFX_T_RESET = 1, MFX_T_DEPTH_REVERSED = 2, MFX_T_MOTION_OUTPUT = 4, MFX_T_REACTIVE = 8, MFX_T_EXPOSURE = 16,
       MFX_T_JITTERED_MOTION = 32 };
typedef struct {
    uint32_t inW, inH, outW, outH, colorX, colorY, depthX, depthY, motionX, motionY, reactX, reactY, outX, outY, flags,
        pad0;
    float jitterX, jitterY, prevJitterX, prevJitterY, mvScaleX, mvScaleY, preExposure, pad1;
} MFXTemporalParams;

enum { MFX_I_NO_PREV = 1, MFX_I_DEPTH_REVERSED = 2, MFX_I_UI = 4, MFX_I_UI_COMPOSITED = 8, MFX_I_DISTORTION = 16 };
typedef struct {
    uint32_t inW, inH, outW, outH, depthX, depthY, motionX, motionY, outX, outY, distX, distY, distW, distH, flags, pad0;
    float mvScaleX, mvScaleY, jitterX, jitterY, pad1, pad2, pad3, pad4;
} MFXInterpParams;

enum { MFX_D_HIT_DISTANCE = 1, MFX_D_STRENGTH = 2, MFX_D_OVERLAY = 4, MFX_D_NORMAL_UNORM = 8 };
typedef struct {
    uint32_t inW, inH, flags, pad0;
} MFXDenoiseParams;

typedef struct {
    uint32_t inW, inH, colorX, colorY;
    float preExposure, pad0, pad1, pad2;
} MFXExposureParams;

_Static_assert(sizeof(MFXSpatialParams) == 32, "MFXSpatialParams");
_Static_assert(sizeof(MFXTemporalParams) == 96, "MFXTemporalParams");
_Static_assert(sizeof(MFXInterpParams) == 96, "MFXInterpParams");
_Static_assert(sizeof(MFXDenoiseParams) == 16, "MFXDenoiseParams");
_Static_assert(sizeof(MFXExposureParams) == 32, "MFXExposureParams");

// FSR 2 (mfx_fsr2.metal): the parameter block of every pass (MFXFsr2Params), and its flags
enum { FSR2_F_REVERSED = 1, FSR2_F_DISPLAY_MV = 2, FSR2_F_JITTERED_MV = 4, FSR2_F_HDR = 8, FSR2_F_AUTO_EXPOSURE = 16,
       FSR2_F_EXPOSURE = 32, FSR2_F_REACTIVE = 64, FSR2_F_RESET = 128 };
typedef struct {
    int32_t renderW, renderH, maxRenderW, maxRenderH, displayW, displayH, lumaMipW, lumaMipH;
    uint32_t colorX, colorY, depthX, depthY, motionX, motionY, reactX, reactY, outX, outY, flags, pad0;
    int32_t level, levelW, levelH, mipCount;
    float jitterX, jitterY, mvScaleX, mvScaleY, mvCancelX, mvCancelY, preExposure, prevPreExposure;
    float d2v0, d2v1, d2v2, d2v3, downscaleX, downscaleY, deltaTime, jitterPhaseCount;
    float clear0, clear1, clear2, clear3;
} MFXFsr2Params;

_Static_assert(sizeof(MFXFsr2Params) == 176, "MFXFsr2Params");

// ---- messages -------------------------------------------------------------------------------------------------------

static void mfx_say(const char* fmt, ...) __attribute__((format(printf, 1, 2)));
static void mfx_say(const char* fmt, ...)
{
    char buf[1024];
    va_list ap;
    va_start(ap, fmt);
    vsnprintf(buf, sizeof buf, fmt, ap);
    va_end(ap);
    fprintf(stderr, "%s\n", buf);
}

static NSString* mfx_str(const char* fmt, ...) __attribute__((format(printf, 1, 2)));
static NSString* mfx_str(const char* fmt, ...)
{
    char buf[1024];
    va_list ap;
    va_start(ap, fmt);
    vsnprintf(buf, sizeof buf, fmt, ap);
    va_end(ap);
    return [NSString stringWithUTF8String:buf];
}

// creation: nil, with the reason on stderr
static id mfx_refuse(NSString* why)
{
    mfx_say("refused: MetalFX: %s", [why UTF8String]);
    return nil;
}

// ---- formats --------------------------------------------------------------------------------------------------------

static const char* fmt_name(MTLPixelFormat f)
{
    switch (f) {
    case MTLPixelFormatInvalid: return "Invalid";
    case MTLPixelFormatR8Unorm: return "R8Unorm";
    case MTLPixelFormatR16Unorm: return "R16Unorm";
    case MTLPixelFormatR16Float: return "R16Float";
    case MTLPixelFormatR32Float: return "R32Float";
    case MTLPixelFormatRG8Unorm: return "RG8Unorm";
    case MTLPixelFormatRG16Float: return "RG16Float";
    case MTLPixelFormatRG32Float: return "RG32Float";
    case MTLPixelFormatRGBA8Unorm: return "RGBA8Unorm";
    case MTLPixelFormatRGBA8Unorm_sRGB: return "RGBA8Unorm_sRGB";
    case MTLPixelFormatBGRA8Unorm: return "BGRA8Unorm";
    case MTLPixelFormatBGRA8Unorm_sRGB: return "BGRA8Unorm_sRGB";
    case MTLPixelFormatRGB10A2Unorm: return "RGB10A2Unorm";
    case MTLPixelFormatBGR10A2Unorm: return "BGR10A2Unorm";
    case MTLPixelFormatRG11B10Float: return "RG11B10Float";
    case MTLPixelFormatRGBA16Unorm: return "RGBA16Unorm";
    case MTLPixelFormatRGBA16Float: return "RGBA16Float";
    case MTLPixelFormatRGBA32Float: return "RGBA32Float";
    case MTLPixelFormatDepth16Unorm: return "Depth16Unorm";
    case MTLPixelFormatDepth32Float: return "Depth32Float";
    case MTLPixelFormatDepth32Float_Stencil8: return "Depth32Float_Stencil8";
    default: return "(unlisted format)";
    }
}

// colour a kernel reads as float4 (texture2d<float, access::read>)
static BOOL fmt_color_in(MTLPixelFormat f)
{
    switch (f) {
    case MTLPixelFormatRGBA8Unorm: case MTLPixelFormatRGBA8Unorm_sRGB: case MTLPixelFormatBGRA8Unorm:
    case MTLPixelFormatBGRA8Unorm_sRGB: case MTLPixelFormatRGB10A2Unorm: case MTLPixelFormatBGR10A2Unorm:
    case MTLPixelFormatRG11B10Float: case MTLPixelFormatRGBA16Unorm: case MTLPixelFormatRGBA16Float:
    case MTLPixelFormatRGBA32Float:
        return YES;
    default:
        return NO;
    }
}

// colour a kernel writes (texture2d<float, access::write>): the formats the suite's cases cover
static BOOL fmt_color_out(MTLPixelFormat f)
{
    switch (f) {
    case MTLPixelFormatRGBA8Unorm: case MTLPixelFormatBGRA8Unorm: case MTLPixelFormatRGB10A2Unorm:
    case MTLPixelFormatRGBA16Float: case MTLPixelFormatRGBA32Float:
        return YES;
    default:
        return NO;
    }
}

// one value per texel, read from .x
static BOOL fmt_scalar(MTLPixelFormat f)
{
    switch (f) {
    case MTLPixelFormatR8Unorm: case MTLPixelFormatR16Unorm: case MTLPixelFormatR16Float: case MTLPixelFormatR32Float:
        return YES;
    default:
        return NO;
    }
}

// two values per texel, read from .x .y
static BOOL fmt_vec2(MTLPixelFormat f)
{
    switch (f) {
    case MTLPixelFormatRG16Float: case MTLPixelFormatRG32Float: case MTLPixelFormatRGBA16Float:
    case MTLPixelFormatRGBA32Float:
        return YES;
    default:
        return NO;
    }
}

// 1: a depth texture (depth2d kernels), 2: depth in a colour format (the _cdepth kernels), 0: refused
static int fmt_depth(MTLPixelFormat f)
{
    switch (f) {
    case MTLPixelFormatDepth32Float: case MTLPixelFormatDepth16Unorm:
        return 1;
    case MTLPixelFormatR32Float: case MTLPixelFormatR16Float:
        return 2;
    default:
        return 0;
    }
}

static BOOL fmt_unorm(MTLPixelFormat f)
{
    switch (f) {
    case MTLPixelFormatRGBA8Unorm: case MTLPixelFormatBGRA8Unorm: case MTLPixelFormatRGB10A2Unorm:
    case MTLPixelFormatBGR10A2Unorm: case MTLPixelFormatRGBA16Unorm:
        return YES;
    default:
        return NO;
    }
}

// ---- the kernels ----------------------------------------------------------------------------------------------------

// The shared part of the kernel file plus one "// @kernel NAME" block (as the cases compile it); fsr2_* kernels are in
// mfx_fsr2.metal
static NSString* mfx_kernel_source(NSString* name)
{
    const char* file = [name hasPrefix:@"fsr2_"] ? mfx_fsr2_metal : mfx_kernels_metal;
    NSArray<NSString*>* lines = [@(file) componentsSeparatedByString:@"\n"];
    NSString* want = [@"// @kernel " stringByAppendingString:name];
    NSInteger first = -1, start = -1, end = -1;
    for (NSUInteger i = 0; i < lines.count; i++) {
        NSString* t = [lines[i] stringByTrimmingCharactersInSet:NSCharacterSet.whitespaceCharacterSet];
        if (first < 0 && [lines[i] hasPrefix:@"// @kernel "]) first = (NSInteger)i;
        if (start < 0 && [t isEqualToString:want]) start = (NSInteger)i;
        if (start >= 0 && [t isEqualToString:@"// @end"]) {
            end = (NSInteger)i;
            break;
        }
    }
    if (first < 0 || start < 0 || end < 0) return nil;
    NSArray* shared = [lines subarrayWithRange:NSMakeRange(0, (NSUInteger)first)];
    NSArray* block = [lines subarrayWithRange:NSMakeRange((NSUInteger)start, (NSUInteger)(end - start + 1))];
    return [[[shared componentsJoinedByString:@"\n"] stringByAppendingString:@"\n"]
        stringByAppendingString:[[block componentsJoinedByString:@"\n"] stringByAppendingString:@"\n"]];
}

// One per device: libraries and pipelines, made once. Metal 4 pipelines come from the effect's compiler.
@interface MFXEngine : NSObject {
@public
    id<MTLDevice> dev;
    NSMutableDictionary<NSString*, id<MTLLibrary>>* libs;
    NSMutableDictionary<NSString*, id<MTLComputePipelineState>>* pipes;
    NSMapTable* pipes4;   // compiler -> name -> pipeline
}
@end

@implementation MFXEngine
@end

static const void* k_engine = &k_engine;

static MFXEngine* mfx_engine(id<MTLDevice> dev)
{
    @synchronized(dev)
    {
        MFXEngine* e = objc_getAssociatedObject(dev, k_engine);
        if (!e) {
            e = [MFXEngine new];
            e->dev = dev;
            e->libs = [NSMutableDictionary new];
            e->pipes = [NSMutableDictionary new];
            e->pipes4 = [NSMapTable weakToStrongObjectsMapTable];
            objc_setAssociatedObject(dev, k_engine, e, OBJC_ASSOCIATION_RETAIN);
        }
        return e;
    }
}

static id<MTLLibrary> mfx_library(MFXEngine* e, NSString* name)
{
    @synchronized(e)
    {
        id<MTLLibrary> l = e->libs[name];
        if (l) return l;
        NSString* src = mfx_kernel_source(name);
        if (!src) return mfx_refuse(mfx_str("kernel %s is not in the kernel source", name.UTF8String));
        MTLCompileOptions* o = [MTLCompileOptions new];
        o.mathMode = MTLMathModeSafe;
        NSError* err = nil;
        l = [e->dev newLibraryWithSource:src options:o error:&err];
        if (!l) {
            return mfx_refuse(mfx_str("kernel %s did not compile: %s", name.UTF8String,
                                      err.localizedDescription.UTF8String ?: "no error"));
        }
        l.label = [@"MetalFX " stringByAppendingString:name];
        e->libs[name] = l;
        return l;
    }
}

// compiler nil: a Metal 3 pipeline of the device; else one the MTL4Compiler builds
static id<MTLComputePipelineState> mfx_pipeline(MFXEngine* e, NSString* name, id compiler)
{
    id<MTLLibrary> lib = mfx_library(e, name);
    if (!lib) return nil;
    @synchronized(e)
    {
        NSMutableDictionary* d = e->pipes;
        if (compiler) {
            d = [e->pipes4 objectForKey:compiler];
            if (!d) {
                d = [NSMutableDictionary new];
                [e->pipes4 setObject:d forKey:compiler];
            }
        }
        id<MTLComputePipelineState> p = d[name];
        if (p) return p;
        NSError* err = nil;
        if (!compiler) {
            id<MTLFunction> fn = [lib newFunctionWithName:name];
            if (!fn) return mfx_refuse(mfx_str("kernel %s has no function", name.UTF8String));
            p = [e->dev newComputePipelineStateWithFunction:fn error:&err];
        } else {
            Class FD = NSClassFromString(@"MTL4LibraryFunctionDescriptor");
            Class PD = NSClassFromString(@"MTL4ComputePipelineDescriptor");
            if (!FD || !PD) return mfx_refuse(@"Metal 4 pipeline descriptors are missing (no libsimshim?)");
            MTL4LibraryFunctionDescriptor* fd = [FD new];
            fd.name = name;
            fd.library = lib;
            MTL4ComputePipelineDescriptor* pd = [PD new];
            pd.computeFunctionDescriptor = fd;
            pd.label = [@"MetalFX " stringByAppendingString:name];
            p = [(id<MTL4Compiler>)compiler newComputePipelineStateWithDescriptor:pd compilerTaskOptions:nil error:&err];
        }
        if (!p) {
            return mfx_refuse(mfx_str("kernel %s: no pipeline: %s", name.UTF8String,
                                      err.localizedDescription.UTF8String ?: "no error"));
        }
        d[name] = p;
        return p;
    }
}

static simd_float4x4 mfx_identity(void)
{
    simd_float4x4 m;
    memset(&m, 0, sizeof m);
    m.columns[0].x = m.columns[1].y = m.columns[2].z = m.columns[3].w = 1.0f;
    return m;
}

static id<MTLTexture> mfx_texture(id<MTLDevice> dev, MTLPixelFormat f, NSUInteger w, NSUInteger h, NSString* label)
{
    MTLTextureDescriptor* d = [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:f width:w height:h mipmapped:NO];
    d.usage = MTLTextureUsageShaderRead | MTLTextureUsageShaderWrite;
    d.storageMode = MTLStorageModePrivate;
    id<MTLTexture> t = [dev newTextureWithDescriptor:d];
    t.label = label;
    return t;
}

// ---- encoding: one interface over a Metal 3 command buffer and a Metal 4 one ----------------------------------------

#define MFX_SLOTS 16

@interface MFXEnc : NSObject {
@public
    id<MTLTexture> slot[MFX_SLOTS];
    id<MTLBuffer> buf1;   // [[buffer(1)]] of the next dispatch (FSR 2's reconstructed depth), or nil
    NSString* refusal;
}
- (BOOL)begin;
- (void)pipeline:(id<MTLComputePipelineState>)p;
- (void)params:(const void*)p length:(NSUInteger)n;
- (void)dispatch:(MTLSize)grid group:(MTLSize)group threads:(BOOL)threads;
- (void)copy:(id<MTLTexture>)src to:(id<MTLTexture>)dst;
- (void)end;
@end

@implementation MFXEnc
- (BOOL)begin { return NO; }
- (void)pipeline:(id<MTLComputePipelineState>)p {}
- (void)params:(const void*)p length:(NSUInteger)n {}
- (void)dispatch:(MTLSize)grid group:(MTLSize)group threads:(BOOL)threads {}
- (void)copy:(id<MTLTexture>)src to:(id<MTLTexture>)dst {}
- (void)end {}
@end

static void enc_textures(MFXEnc* e, id<MTLTexture> const* t, int n)
{
    for (int i = 0; i < MFX_SLOTS; i++) e->slot[i] = i < n ? t[i] : nil;
    e->buf1 = nil;
}

static void enc_threads(MFXEnc* e, NSUInteger w, NSUInteger h)
{
    [e dispatch:MTLSizeMake(w, h, 1) group:MTLSizeMake(8, 8, 1) threads:YES];
}

// Metal 3: serial compute encoders (and a blit encoder for a copy); the fence is waited on by the first and updated by
// the last
@interface MFXEnc3 : MFXEnc {
@public
    id<MTLCommandBuffer> cb;
    id<MTLFence> fence;
    id<MTLComputeCommandEncoder> ce;
    id<MTLBlitCommandEncoder> be;
    BOOL waited;
}
@end

@implementation MFXEnc3
- (BOOL)begin { return YES; }
- (void)wait:(id<MTLCommandEncoder>)e
{
    if (fence && !waited) {
        if (e == (id)ce) [ce waitForFence:fence];
        else [be waitForFence:fence];
    }
    waited = YES;
}
- (id<MTLComputeCommandEncoder>)compute
{
    if (!ce) {
        if (be) [be endEncoding];
        be = nil;
        ce = [cb computeCommandEncoder];
        ce.label = @"MetalFX";
        [self wait:ce];
    }
    return ce;
}
- (void)pipeline:(id<MTLComputePipelineState>)p { [[self compute] setComputePipelineState:p]; }
- (void)params:(const void*)p length:(NSUInteger)n { [[self compute] setBytes:p length:n atIndex:0]; }
- (void)dispatch:(MTLSize)grid group:(MTLSize)group threads:(BOOL)threads
{
    id<MTLComputeCommandEncoder> e = [self compute];
    for (int i = 0; i < MFX_SLOTS; i++)
        if (slot[i]) [e setTexture:slot[i] atIndex:(NSUInteger)i];
    if (buf1) [e setBuffer:buf1 offset:0 atIndex:1];
    if (threads) [e dispatchThreads:grid threadsPerThreadgroup:group];
    else [e dispatchThreadgroups:grid threadsPerThreadgroup:group];
}
- (void)copy:(id<MTLTexture>)src to:(id<MTLTexture>)dst
{
    if (ce) [ce endEncoding];
    ce = nil;
    if (!be) {
        be = [cb blitCommandEncoder];
        be.label = @"MetalFX";
        [self wait:be];
    }
    [be copyFromTexture:src toTexture:dst];
}
- (void)end
{
    if (ce) {
        if (fence) [ce updateFence:fence];
        [ce endEncoding];
    }
    if (be) {
        if (fence) [be updateFence:fence];
        [be endEncoding];
    }
    ce = nil;
    be = nil;
}
@end

// Metal 4: one MTL4ComputeCommandEncoder; textures and the parameter block (a slot of the effect's ring buffer) go
// through the effect's argument table; a barrier between dependent dispatches; the effect's own resources in its
// residency set
@interface MFXRes4 : NSObject {
@public
    id<MTL4ArgumentTable> table;
    id<MTLBuffer> ring;
    uint64_t ringAddr;
    NSUInteger next;
    id<MTLResidencySet> set;
}
@end

@implementation MFXRes4
@end

static MFXRes4* mfx_res4(id<MTLDevice> dev, NSArray<id<MTLAllocation>>* own)
{
    Class TD = NSClassFromString(@"MTL4ArgumentTableDescriptor");
    if (!TD) return mfx_refuse(@"MTL4ArgumentTableDescriptor is missing (no libsimshim?)");
    MTL4ArgumentTableDescriptor* td = [TD new];
    td.maxTextureBindCount = MFX_SLOTS;
    td.maxBufferBindCount = 2;
    td.label = @"MetalFX";
    NSError* err = nil;
    MFXRes4* r = [MFXRes4 new];
    r->table = [dev newArgumentTableWithDescriptor:td error:&err];
    if (!r->table) {
        return mfx_refuse(mfx_str("no argument table: %s", err.localizedDescription.UTF8String ?: "no error"));
    }
    r->ring = [dev newBufferWithLength:MFX_RING_SLOTS * MFX_RING_SLOT options:MTLResourceStorageModeShared];
    if (!r->ring) return mfx_refuse(@"no parameter buffer");
    r->ring.label = @"MetalFX parameters";
    r->ringAddr = r->ring.gpuAddress;
    Class SD = NSClassFromString(@"MTLResidencySetDescriptor");
    if (SD) {
        MTLResidencySetDescriptor* sd = [SD new];
        sd.label = @"MetalFX";
        r->set = [dev newResidencySetWithDescriptor:sd error:&err];
        if (r->set) {
            [r->set addAllocation:r->ring];
            for (id<MTLAllocation> a in own) [r->set addAllocation:a];
            [r->set commit];
        }
    }
    return r;
}

@interface MFXEnc4 : MFXEnc {
@public
    id<MTL4CommandBuffer> cb;
    id<MTLFence> fence;
    MFXRes4* res;
    id<MTL4ComputeCommandEncoder> ce;
    BOOL dispatched;
}
@end

@implementation MFXEnc4
- (BOOL)begin
{
    if (res->set) [cb useResidencySet:res->set];
    ce = [cb computeCommandEncoder];
    if (!ce) {
        refusal = @"the MTL4 command buffer made no compute encoder (is another encoder open, or is it not begun?)";
        return NO;
    }
    ce.label = @"MetalFX";
    if (fence) [ce waitForFence:fence beforeEncoderStages:MTLStageDispatch | MTLStageBlit];
    [ce setArgumentTable:res->table];
    return YES;
}
- (void)barrier
{
    if (dispatched)
        [ce barrierAfterEncoderStages:MTLStageDispatch | MTLStageBlit beforeEncoderStages:MTLStageDispatch | MTLStageBlit
                    visibilityOptions:MTL4VisibilityOptionDevice];
}
- (void)pipeline:(id<MTLComputePipelineState>)p { [ce setComputePipelineState:p]; }
- (void)params:(const void*)p length:(NSUInteger)n
{
    NSUInteger off = (res->next++ % MFX_RING_SLOTS) * MFX_RING_SLOT;
    memcpy((char*)res->ring.contents + off, p, n);
    [res->table setAddress:res->ringAddr + off atIndex:0];
}
- (void)dispatch:(MTLSize)grid group:(MTLSize)group threads:(BOOL)threads
{
    for (int i = 0; i < MFX_SLOTS; i++)
        if (slot[i]) [res->table setTexture:slot[i].gpuResourceID atIndex:(NSUInteger)i];
    if (buf1) [res->table setAddress:buf1.gpuAddress atIndex:1];
    [self barrier];
    if (threads) [ce dispatchThreads:grid threadsPerThreadgroup:group];
    else [ce dispatchThreadgroups:grid threadsPerThreadgroup:group];
    dispatched = YES;
}
- (void)copy:(id<MTLTexture>)src to:(id<MTLTexture>)dst
{
    [self barrier];
    [ce copyFromTexture:src toTexture:dst];
    dispatched = YES;
}
- (void)end
{
    if (!ce) return;
    if (fence) [ce updateFence:fence afterEncoderStages:MTLStageDispatch | MTLStageBlit];
    [ce endEncoding];
    ce = nil;
}
@end

// An encode that cannot run: said once per effect and reason; a Metal 4 command buffer is refused (its commit fails)
static void mfx_encode_refused(NSMutableSet* said, id cb, NSString* why)
{
    if (![said containsObject:why]) {
        [said addObject:why];
        mfx_say("refused: MetalFX: %s", why.UTF8String);
    }
    if ([cb respondsToSelector:@selector(x86sim_refuse:)])
        [cb performSelector:@selector(x86sim_refuse:) withObject:[@"MetalFX: " stringByAppendingString:why]];
}

// A texture an effect is given: present, at least w x h, with the format and usage it needs
static NSString* tex_problem(const char* what, id<MTLTexture> t, MTLPixelFormat f, NSUInteger w, NSUInteger h,
                             MTLTextureUsage usage)
{
    if (!t) return mfx_str("no %s", what);
    if (t.textureType != MTLTextureType2D) return mfx_str("%s is not a 2D texture (type %lu)", what, (unsigned long)t.textureType);
    if (f != MTLPixelFormatInvalid && t.pixelFormat != f)
        return mfx_str("%s is %s, the descriptor said %s", what, fmt_name(t.pixelFormat), fmt_name(f));
    if (t.width < w || t.height < h)
        return mfx_str("%s is %lux%lu, smaller than the %lux%lu it must hold", what, (unsigned long)t.width,
                       (unsigned long)t.height, (unsigned long)w, (unsigned long)h);
    if ((t.usage & usage) != usage)
        return mfx_str("%s lacks usage %s", what, usage == MTLTextureUsageShaderWrite ? "ShaderWrite" : "ShaderRead");
    return nil;
}

#define CHECK_TEX(what, t, f, w, h, u)                                                                                 \
    do {                                                                                                               \
        NSString* p_ = tex_problem(what, t, f, w, h, u);                                                               \
        if (p_) return p_;                                                                                             \
    } while (0)

// ---- effect base classes --------------------------------------------------------------------------------------------

@interface _MTLFXEffectBase : NSObject {
@protected
    BOOL _dumpTensors;
    NSString* _dumpTensorsDir;
    NSUInteger _effectID;
    NSUInteger _encodeID;
    BOOL _useRefTensors;
}
@end

static NSUInteger mfx_effects;

@implementation _MTLFXEffectBase
- (instancetype)init
{
    if ((self = [super init])) _effectID = __atomic_add_fetch(&mfx_effects, 1, __ATOMIC_RELAXED);
    return self;
}
@end

@interface _MTLFXEffect : _MTLFXEffectBase {
@protected
    id _tracingDelegate;
}
@end
@implementation _MTLFXEffect
@end

@interface _MTL4FXEffect : _MTLFXEffectBase {
@protected
    id _tracingDelegate;
}
@end
@implementation _MTL4FXEffect
@end

// What every effect keeps besides its API properties
@interface MFXCore : NSObject {
@public
    id<MTLDevice> dev;
    id compiler;          // MTL4Compiler, or nil for Metal 3
    MFXEngine* eng;
    MFXRes4* res;         // Metal 4 only
    NSMutableSet* said;   // encode refusals already printed
    id<MTLTexture> hist[2];
    id<MTLTexture> mid, exposure, prev;
    id fsr2;              // MFXFsr2: the temporal scaler's own resources and state
    NSUInteger frames;    // encodes so far
    float lastJitterX, lastJitterY;
    BOOL prevValid;
}
@end

@implementation MFXCore
@end

static MFXCore* mfx_core(id<MTLDevice> dev, id compiler)
{
    MFXCore* c = [MFXCore new];
    c->dev = dev;
    c->compiler = compiler;
    c->eng = mfx_engine(dev);
    c->said = [NSMutableSet new];
    return c;
}

// ---- FSR 2: the temporal scaler's own resources -------------------------------------------------------------------

#define FSR2_MIN_INPUT 32     // FSR 2's shading-change luma is level 4 of its luminance pyramid: the input at 1/32
#define FSR2_MAX_LEVELS 12

@interface MFXFsr2 : NSObject {
@public
    // FSR 2's internal resources in FSR 2's formats (two of each history resource, used in turn), except the history
    // colour: RGBA32Float, as AGX narrows a float written to a half texture toward zero, which in the history's
    // feedback loop would pull the colour down (FSR 2: RGBA16Float)
    id<MTLTexture> lock[2], up[2], dmv[2], luma[2], ae[2], nl[2];
    id<MTLTexture> ddepth, lluma, prep, drea, shading, level[FSR2_MAX_LEVELS];
    int levels;
    id<MTLBuffer> recon;      // the reconstructed previous depth, asuint per input pixel
    NSUInteger maxW, maxH;
    NSUInteger frames;        // frames encoded
    uint32_t frameIndex;      // FSR 2's FrameIndex: 0 on a reset
    float prevJitterX, prevJitterY, prevPre, phases;
    BOOL cleared, reversed;
}
@end

@implementation MFXFsr2
@end

// floor(log2(max(w, h))), at most FSR2_MAX_LEVELS: the luminance pyramid's levels
static int fsr2_mips(NSUInteger w, NSUInteger h)
{
    NSUInteger m = w > h ? w : h;
    int n = 0;
    while ((m >> (n + 1)) != 0) n++;
    return n < FSR2_MAX_LEVELS ? n : FSR2_MAX_LEVELS;
}

static NSUInteger fsr2_level_size(NSUInteger r, int k) { return (r + ((NSUInteger)2 << k) - 1) >> (k + 1); }

static NSArray* fsr2_allocations(MFXFsr2* f)
{
    NSMutableArray* a = [NSMutableArray new];
    for (int i = 0; i < 2; i++) [a addObjectsFromArray:@[ f->lock[i], f->up[i], f->dmv[i], f->luma[i], f->ae[i], f->nl[i] ]];
    [a addObjectsFromArray:@[ f->ddepth, f->lluma, f->prep, f->drea, f->shading, f->recon ]];
    for (int k = 0; k < f->levels; k++) [a addObject:f->level[k]];
    return a;
}

static MFXFsr2* fsr2_make(id<MTLDevice> dev, NSUInteger iw, NSUInteger ih, NSUInteger ow, NSUInteger oh)
{
    MFXFsr2* f = [MFXFsr2 new];
    f->maxW = iw;
    f->maxH = ih;
#define FSR2_TEX(dst, fmt, w, h, name)                                                                                 \
    if (!(dst = mfx_texture(dev, MTLPixelFormat##fmt, w, h, @"MetalFX FSR 2 " name))) return mfx_refuse(@"no FSR 2 " name " texture")
    for (int i = 0; i < 2; i++) {
        FSR2_TEX(f->lock[i], RG16Float, ow, oh, "lock status");
        FSR2_TEX(f->up[i], RGBA32Float, ow, oh, "history");
        FSR2_TEX(f->dmv[i], RG16Float, iw, ih, "dilated motion");
        FSR2_TEX(f->luma[i], RGBA8Unorm, ow, oh, "luma history");
        FSR2_TEX(f->ae[i], RG32Float, 1, 1, "auto exposure");
        FSR2_TEX(f->nl[i], R8Unorm, ow, oh, "new locks");
    }
    FSR2_TEX(f->ddepth, R32Float, iw, ih, "dilated depth");
    FSR2_TEX(f->lluma, R16Float, iw, ih, "lock luma");
    FSR2_TEX(f->prep, RGBA16Float, iw, ih, "prepared colour");
    FSR2_TEX(f->drea, RG8Unorm, iw, ih, "dilated reactive");
    FSR2_TEX(f->shading, R16Float, iw / FSR2_MIN_INPUT, ih / FSR2_MIN_INPUT, "shading-change luma");
    f->levels = fsr2_mips(iw, ih);
    for (int k = 0; k < f->levels; k++) FSR2_TEX(f->level[k], R32Float, fsr2_level_size(iw, k), fsr2_level_size(ih, k), "luminance");
#undef FSR2_TEX
    f->recon = [dev newBufferWithLength:iw * ih * 4 options:MTLResourceStorageModePrivate];
    if (!f->recon) return mfx_refuse(@"no FSR 2 reconstructed depth buffer");
    f->recon.label = @"MetalFX FSR 2 reconstructed depth";
    return f;
}

// The pipelines an effect uses, built now (requiresSynchronousInitialization or not: there is no faster later build)
static BOOL mfx_pipelines(MFXCore* c, NSArray<NSString*>* names)
{
    for (NSString* n in names)
        if (!mfx_pipeline(c->eng, n, c->compiler)) return NO;
    return YES;
}

// Metal 4: the argument table, parameter ring and residency set, once the effect's own textures exist
static BOOL mfx_finish4(MFXCore* c)
{
    if (!c->compiler) return YES;
    NSMutableArray* own = [NSMutableArray new];
    for (int i = 0; i < 2; i++)
        if (c->hist[i]) [own addObject:c->hist[i]];
    if (c->mid) [own addObject:c->mid];
    if (c->exposure) [own addObject:c->exposure];
    if (c->prev) [own addObject:c->prev];
    if (c->fsr2) [own addObjectsFromArray:fsr2_allocations(c->fsr2)];
    c->res = mfx_res4(c->dev, own);
    return c->res != nil;
}

static MFXEnc* mfx_encoder(MFXCore* c, id cb, id<MTLFence> fence)
{
    if (c->compiler) {
        MFXEnc4* e = [MFXEnc4 new];
        e->cb = cb;
        e->fence = fence;
        e->res = c->res;
        return e;
    }
    MFXEnc3* e = [MFXEnc3 new];
    e->cb = cb;
    e->fence = fence;
    return e;
}

static id<MTLComputePipelineState> P(MFXCore* c, NSString* name) { return mfx_pipeline(c->eng, name, c->compiler); }

// ---- spatial scaler -------------------------------------------------------------------------------------------------

#define MFX_SPATIAL_SYNTH                                                                                              \
    @synthesize colorTextureUsage = _colorTextureUsage, outputTextureUsage = _outputTextureUsage,                     \
                inputContentWidth = _inputContentWidth, inputContentHeight = _inputContentHeight,                     \
                colorTexture = _colorTexture, outputTexture = _outputTexture,                                         \
                colorTextureFormat = _colorTextureFormat, outputTextureFormat = _outputTextureFormat,                 \
                inputWidth = _inputWidth, inputHeight = _inputHeight, outputWidth = _outputWidth,                     \
                outputHeight = _outputHeight, colorProcessingMode = _colorProcessingMode, fence = _fence;

static NSString* spatial_check(MTLFXSpatialScalerDescriptor* d, id<MTLDevice> dev)
{
    if (!dev) return @"no device";
    if (!fmt_color_in(d.colorTextureFormat))
        return mfx_str("spatial scaler colorTextureFormat %s (%lu)", fmt_name(d.colorTextureFormat), (unsigned long)d.colorTextureFormat);
    if (!fmt_color_out(d.outputTextureFormat))
        return mfx_str("spatial scaler outputTextureFormat %s (%lu)", fmt_name(d.outputTextureFormat), (unsigned long)d.outputTextureFormat);
    if (!d.inputWidth || !d.inputHeight || !d.outputWidth || !d.outputHeight)
        return @"spatial scaler with a zero input or output size";
    if (d.outputWidth < d.inputWidth || d.outputHeight < d.inputHeight)
        return mfx_str("spatial scaler output %lux%lu smaller than its input %lux%lu", (unsigned long)d.outputWidth,
                       (unsigned long)d.outputHeight, (unsigned long)d.inputWidth, (unsigned long)d.inputHeight);
    if ((unsigned long)d.colorProcessingMode > 2) return mfx_str("spatial scaler colorProcessingMode %ld", (long)d.colorProcessingMode);
    return nil;
}

static MFXCore* spatial_core(MTLFXSpatialScalerDescriptor* d, id<MTLDevice> dev, id compiler)
{
    NSString* why = spatial_check(d, dev);
    if (why) return mfx_refuse(why);
    MFXCore* c = mfx_core(dev, compiler);
    c->mid = mfx_texture(dev, MTLPixelFormatRGBA32Float, d.outputWidth, d.outputHeight, @"MetalFX spatial upscale");
    if (!c->mid) return mfx_refuse(@"no intermediate texture");
    if (!mfx_pipelines(c, @[ @"mfx_spatial_upscale", @"mfx_spatial_sharpen" ]) || !mfx_finish4(c)) return nil;
    return c;
}

static NSString* spatial_encode(MFXCore* c, id<MTLFXSpatialScalerBase> s, MFXEnc* e)
{
    NSUInteger cw = s.inputContentWidth ?: s.inputWidth, ch = s.inputContentHeight ?: s.inputHeight;
    if (cw > s.inputWidth || ch > s.inputHeight)
        return mfx_str("spatial scaler input content %lux%lu larger than its input %lux%lu", (unsigned long)cw,
                       (unsigned long)ch, (unsigned long)s.inputWidth, (unsigned long)s.inputHeight);
    CHECK_TEX("colorTexture", s.colorTexture, s.colorTextureFormat, cw, ch, MTLTextureUsageShaderRead);
    CHECK_TEX("outputTexture", s.outputTexture, s.outputTextureFormat, s.outputWidth, s.outputHeight, MTLTextureUsageShaderWrite);
    if (s.colorTexture == s.outputTexture) return @"spatial scaler colorTexture is its outputTexture";
    if (![e begin]) return e->refusal;
    MFXSpatialParams p = {(uint32_t)cw, (uint32_t)ch, (uint32_t)s.outputWidth, (uint32_t)s.outputHeight,
                          (uint32_t)s.colorProcessingMode, MFX_SPATIAL_SHARPNESS, 0, 0};
    [e pipeline:P(c, @"mfx_spatial_upscale")];
    id<MTLTexture> a[] = {s.colorTexture, c->mid};
    enc_textures(e, a, 2);
    [e params:&p length:sizeof p];
    enc_threads(e, s.outputWidth, s.outputHeight);
    [e pipeline:P(c, @"mfx_spatial_sharpen")];
    id<MTLTexture> b[] = {c->mid, s.outputTexture};
    enc_textures(e, b, 2);
    [e params:&p length:sizeof p];
    enc_threads(e, s.outputWidth, s.outputHeight);
    [e end];
    return nil;
}

#define MFX_SPATIAL_INIT                                                                                               \
    _colorTextureUsage = MTLTextureUsageShaderRead;                                                                    \
    _outputTextureUsage = MTLTextureUsageShaderWrite;                                                                  \
    _colorTextureFormat = d.colorTextureFormat;                                                                        \
    _outputTextureFormat = d.outputTextureFormat;                                                                      \
    _inputWidth = d.inputWidth;                                                                                        \
    _inputHeight = d.inputHeight;                                                                                      \
    _outputWidth = d.outputWidth;                                                                                      \
    _outputHeight = d.outputHeight;                                                                                    \
    _colorProcessingMode = d.colorProcessingMode;                                                                      \
    _inputContentWidth = d.inputWidth;                                                                                 \
    _inputContentHeight = d.inputHeight;

@interface _MTLFXSpatialScaler : _MTLFXEffect <MTLFXSpatialScaler> {
    MFXCore* _core;
}
- (instancetype)initWithDescriptor:(MTLFXSpatialScalerDescriptor*)d device:(id<MTLDevice>)dev compiler:(id)compiler;
@end

@implementation _MTLFXSpatialScaler
MFX_SPATIAL_SYNTH
- (instancetype)initWithDescriptor:(MTLFXSpatialScalerDescriptor*)d device:(id<MTLDevice>)dev compiler:(id)compiler
{
    if (!(self = [super init])) return nil;
    if (!(_core = spatial_core(d, dev, nil))) return nil;
    MFX_SPATIAL_INIT
    return self;
}
- (void)encodeToCommandBuffer:(id<MTLCommandBuffer>)cb
{
    _encodeID++;
    NSString* why = spatial_encode(_core, self, mfx_encoder(_core, cb, _fence));
    if (why) mfx_encode_refused(_core->said, cb, why);
}
@end

@interface _MTL4FXSpatialScaler : _MTL4FXEffect <MTL4FXSpatialScaler> {
    MFXCore* _core;
}
- (instancetype)initWithDescriptor:(MTLFXSpatialScalerDescriptor*)d device:(id<MTLDevice>)dev compiler:(id)compiler;
@end

@implementation _MTL4FXSpatialScaler
MFX_SPATIAL_SYNTH
- (instancetype)initWithDescriptor:(MTLFXSpatialScalerDescriptor*)d device:(id<MTLDevice>)dev compiler:(id)compiler
{
    if (!(self = [super init])) return nil;
    if (!(_core = spatial_core(d, dev, compiler))) return nil;
    MFX_SPATIAL_INIT
    return self;
}
- (void)encodeToCommandBuffer:(id<MTL4CommandBuffer>)cb
{
    _encodeID++;
    NSString* why = spatial_encode(_core, self, mfx_encoder(_core, cb, _fence));
    if (why) mfx_encode_refused(_core->said, cb, why);
}
@end

// ---- temporal scaler ------------------------------------------------------------------------------------------------

#define MFX_TEMPORAL_SYNTH                                                                                             \
    @synthesize colorTextureUsage = _colorTextureUsage, depthTextureUsage = _depthTextureUsage,                       \
                motionTextureUsage = _motionTextureUsage, reactiveMaskTextureUsage = _reactiveMaskTextureUsage,       \
                outputTextureUsage = _outputTextureUsage, inputContentWidth = _inputContentWidth,                     \
                inputContentHeight = _inputContentHeight, colorContentOffsetX = _colorContentOffsetX,                 \
                colorContentOffsetY = _colorContentOffsetY, depthContentOffsetX = _depthContentOffsetX,               \
                depthContentOffsetY = _depthContentOffsetY, motionContentOffsetX = _motionContentOffsetX,             \
                motionContentOffsetY = _motionContentOffsetY,                                                         \
                reactiveMaskContentOffsetX = _reactiveMaskContentOffsetX,                                             \
                reactiveMaskContentOffsetY = _reactiveMaskContentOffsetY, outputOffsetX = _outputOffsetX,             \
                outputOffsetY = _outputOffsetY, colorTexture = _colorTexture, depthTexture = _depthTexture,           \
                motionTexture = _motionTexture, outputTexture = _outputTexture, exposureTexture = _exposureTexture,   \
                reactiveMaskTexture = _reactiveMaskTexture, preExposure = _preExposure,                               \
                jitterOffsetX = _jitterOffsetX, jitterOffsetY = _jitterOffsetY,                                       \
                motionVectorScaleX = _motionVectorScaleX, motionVectorScaleY = _motionVectorScaleY, reset = _reset,   \
                depthReversed = _depthReversed, colorTextureFormat = _colorTextureFormat,                             \
                depthTextureFormat = _depthTextureFormat, motionTextureFormat = _motionTextureFormat,                 \
                reactiveMaskTextureFormat = _reactiveMaskTextureFormat, outputTextureFormat = _outputTextureFormat,   \
                inputWidth = _inputWidth, inputHeight = _inputHeight, outputWidth = _outputWidth,                     \
                outputHeight = _outputHeight, inputContentMinScale = _inputContentMinScale,                           \
                inputContentMaxScale = _inputContentMaxScale, fence = _fence;                                         \
    -(MTLTextureUsage)reactiveTextureUsage { return _reactiveMaskTextureUsage; }

typedef struct {
    BOOL autoExposure, outputMotion, jitteredMotion, reactive;
    int depthKind;
} MFXTemporalCfg;

static NSString* temporal_check(MTLFXTemporalScalerDescriptor* d, id<MTLDevice> dev)
{
    if (!dev) return @"no device";
    if (!fmt_color_in(d.colorTextureFormat)) return mfx_str("temporal scaler colorTextureFormat %s (%lu)", fmt_name(d.colorTextureFormat), (unsigned long)d.colorTextureFormat);
    if (!fmt_depth(d.depthTextureFormat)) return mfx_str("temporal scaler depthTextureFormat %s (%lu)", fmt_name(d.depthTextureFormat), (unsigned long)d.depthTextureFormat);
    if (!fmt_vec2(d.motionTextureFormat)) return mfx_str("temporal scaler motionTextureFormat %s (%lu)", fmt_name(d.motionTextureFormat), (unsigned long)d.motionTextureFormat);
    if (!fmt_color_out(d.outputTextureFormat)) return mfx_str("temporal scaler outputTextureFormat %s (%lu)", fmt_name(d.outputTextureFormat), (unsigned long)d.outputTextureFormat);
    if (d.reactiveMaskTextureEnabled && !fmt_scalar(d.reactiveMaskTextureFormat))
        return mfx_str("temporal scaler reactiveMaskTextureFormat %s (%lu)", fmt_name(d.reactiveMaskTextureFormat), (unsigned long)d.reactiveMaskTextureFormat);
    if (!d.inputWidth || !d.inputHeight || !d.outputWidth || !d.outputHeight) return @"temporal scaler with a zero input or output size";
    float sx = (float)d.outputWidth / (float)d.inputWidth, sy = (float)d.outputHeight / (float)d.inputHeight;
    if (sx < MFX_MIN_SCALE || sy < MFX_MIN_SCALE || sx > MFX_MAX_SCALE || sy > MFX_MAX_SCALE)
        return mfx_str("temporal scaler scale %gx%g outside %g..%g", sx, sy, MFX_MIN_SCALE, MFX_MAX_SCALE);
    if (d.inputContentPropertiesEnabled &&
        (d.inputContentMinScale < MFX_MIN_SCALE || d.inputContentMaxScale > MFX_MAX_SCALE || d.inputContentMinScale > d.inputContentMaxScale))
        return mfx_str("temporal scaler input content scales %g..%g outside %g..%g", d.inputContentMinScale,
                       d.inputContentMaxScale, MFX_MIN_SCALE, MFX_MAX_SCALE);
    return nil;
}

// history (two, ping-pong), auto exposure; the pipelines
static BOOL temporal_resources(MFXCore* c, NSUInteger ow, NSUInteger oh, BOOL autoExposure, int depthKind)
{
    for (int i = 0; i < 2; i++) {
        c->hist[i] = mfx_texture(c->dev, MTLPixelFormatRGBA32Float, ow, oh, @"MetalFX history");
        if (!c->hist[i]) {
            mfx_refuse(@"no history texture");
            return NO;
        }
    }
    NSMutableArray* names = [NSMutableArray arrayWithObject:depthKind == 1 ? @"mfx_temporal" : @"mfx_temporal_cdepth"];
    if (autoExposure) {
        c->exposure = mfx_texture(c->dev, MTLPixelFormatR32Float, 1, 1, @"MetalFX exposure");
        if (!c->exposure) {
            mfx_refuse(@"no exposure texture");
            return NO;
        }
        [names addObject:@"mfx_auto_exposure"];
    }
    return mfx_pipelines(c, names);
}

static MFXCore* temporal_core(MTLFXTemporalScalerDescriptor* d, id<MTLDevice> dev, id compiler, MFXTemporalCfg* cfg)
{
    NSString* why = temporal_check(d, dev);
    if (why) return mfx_refuse(why);
    if (d.inputWidth < FSR2_MIN_INPUT || d.inputHeight < FSR2_MIN_INPUT)
        return mfx_refuse(mfx_str("temporal scaler input %lux%lu is smaller than 32x32 (FSR 2 takes its shading-change "
                                  "luma from the input at 1/32)", (unsigned long)d.inputWidth, (unsigned long)d.inputHeight));
    MFXCore* c = mfx_core(dev, compiler);
    *cfg = (MFXTemporalCfg){d.autoExposureEnabled, d.outputResolutionMotionVectorsEnabled, d.jitteredMotionVectorsEnabled,
                            d.reactiveMaskTextureEnabled, fmt_depth(d.depthTextureFormat)};
    MFXFsr2* f = fsr2_make(dev, d.inputWidth, d.inputHeight, d.outputWidth, d.outputHeight);
    if (!f) return nil;
    c->fsr2 = f;
    NSArray* names = @[ @"fsr2_clear", @"fsr2_clear_depth", @"fsr2_pyramid",
                        cfg->depthKind == 1 ? @"fsr2_reconstruct" : @"fsr2_reconstruct_cdepth", @"fsr2_depth_clip",
                        @"fsr2_lock", @"fsr2_accumulate" ];
    if (!mfx_pipelines(c, names) || !mfx_finish4(c)) return nil;
    mfx_say("MetalFX: temporal scaler %lux%lu to %lux%lu is FSR 2.2.1's upscaler; it assumes an infinite perspective "
            "camera (near 1, vertical FOV 90 degrees) and 1/60 s frames, does no RCAS sharpening, and refuses inputs "
            "below 32x32", (unsigned long)d.inputWidth, (unsigned long)d.inputHeight, (unsigned long)d.outputWidth,
            (unsigned long)d.outputHeight);
    return c;
}

// the auto exposure pass: exposure of the content region into c->exposure
static void temporal_auto_exposure(MFXCore* c, MFXEnc* e, id<MTLTexture> color, NSUInteger x, NSUInteger y,
                                   NSUInteger w, NSUInteger h, float pre)
{
    MFXExposureParams p = {(uint32_t)w, (uint32_t)h, (uint32_t)x, (uint32_t)y, pre, 0, 0, 0};
    [e pipeline:P(c, @"mfx_auto_exposure")];
    id<MTLTexture> t[] = {color, c->exposure};
    enc_textures(e, t, 2);
    [e params:&p length:sizeof p];
    [e dispatch:MTLSizeMake(1, 1, 1) group:MTLSizeMake(256, 1, 1) threads:NO];
}

// One FSR 2 pass: its kernel, textures, the reconstructed depth (or nil) and parameters, over w x h threads
static void fsr2_pass(MFXCore* c, MFXEnc* e, NSString* k, const MFXFsr2Params* p, id<MTLTexture> const* t, int n,
                      id<MTLBuffer> b, NSUInteger w, NSUInteger h)
{
    [e pipeline:P(c, k)];
    enc_textures(e, t, n);
    e->buf1 = b;
    [e params:p length:sizeof *p];
    enc_threads(e, w, h);
}

static void fsr2_clear(MFXCore* c, MFXEnc* e, MFXFsr2Params p, id<MTLTexture> t, float v0, float v1)
{
    p.levelW = (int32_t)t.width;
    p.levelH = (int32_t)t.height;
    p.clear0 = v0;
    p.clear1 = v1;
    p.clear2 = p.clear3 = 0.0f;
    id<MTLTexture> a[] = {t};
    fsr2_pass(c, e, @"fsr2_clear", &p, a, 1, nil, t.width, t.height);
}

// The passes of one frame, as FSR 2 dispatches them (the suite cases encode the same: modern_metalfx_fsr2.py)
static void fsr2_encode(MFXCore* c, MFXTemporalCfg cfg, id<MTLFXTemporalScalerBase> s, MFXEnc* e, NSUInteger cw,
                        NSUInteger ch, BOOL reactive, id<MTLTexture> exposure, float pre)
{
    MFXFsr2* f = c->fsr2;
    NSUInteger ow = s.outputWidth, oh = s.outputHeight;
    NSUInteger mw = cfg.outputMotion ? ow : cw, mh = cfg.outputMotion ? oh : ch;
    BOOL reset = s.reset || f->frames == 0, rev = s.depthReversed;
    NSUInteger cur = f->frames & 1, prv = (f->frames + 1) & 1;
    float jx = s.jitterOffsetX, jy = s.jitterOffsetY;
    // FSR 2's ffxFsr2GetJitterPhaseCount, approached one step a frame after a change of scale
    float ratio = (float)ow / (float)cw, target = (float)(int32_t)(8.0f * ratio * ratio);
    if (reset || f->phases == 0.0f) f->phases = target;
    else if (target > f->phases) f->phases += 1.0f;
    else if (target < f->phases) f->phases -= 1.0f;
    f->frameIndex = reset ? 0 : f->frameIndex + 1;
    MTLPixelFormat cf = s.colorTextureFormat;
    BOOL hdr = cf == MTLPixelFormatRGBA16Float || cf == MTLPixelFormatRGBA32Float || cf == MTLPixelFormatRG11B10Float;
    float a = 1.0f / ((float)cw / (float)ch);   // cot(45 degrees) / aspect
    MFXFsr2Params p;
    memset(&p, 0, sizeof p);
    p.renderW = (int32_t)cw;
    p.renderH = (int32_t)ch;
    p.maxRenderW = (int32_t)f->maxW;
    p.maxRenderH = (int32_t)f->maxH;
    p.displayW = (int32_t)ow;
    p.displayH = (int32_t)oh;
    p.lumaMipW = (int32_t)(f->maxW / FSR2_MIN_INPUT);
    p.lumaMipH = (int32_t)(f->maxH / FSR2_MIN_INPUT);
    p.colorX = (uint32_t)s.colorContentOffsetX;
    p.colorY = (uint32_t)s.colorContentOffsetY;
    p.depthX = (uint32_t)s.depthContentOffsetX;
    p.depthY = (uint32_t)s.depthContentOffsetY;
    p.motionX = (uint32_t)s.motionContentOffsetX;
    p.motionY = (uint32_t)s.motionContentOffsetY;
    p.reactX = (uint32_t)s.reactiveMaskContentOffsetX;
    p.reactY = (uint32_t)s.reactiveMaskContentOffsetY;
    p.outX = (uint32_t)s.outputOffsetX;
    p.outY = (uint32_t)s.outputOffsetY;
    p.flags = (rev ? FSR2_F_REVERSED : 0) | (cfg.outputMotion ? FSR2_F_DISPLAY_MV : 0) |
              (cfg.jitteredMotion ? FSR2_F_JITTERED_MV : 0) | (hdr ? FSR2_F_HDR : 0) |
              (cfg.autoExposure ? FSR2_F_AUTO_EXPOSURE : 0) | (cfg.autoExposure || exposure ? FSR2_F_EXPOSURE : 0) |
              (reactive ? FSR2_F_REACTIVE : 0) | (f->frameIndex == 0 ? FSR2_F_RESET : 0);
    p.mipCount = fsr2_mips(cw, ch);
    p.jitterX = -jx;   // FSR 2's Jitter() is minus where MetalFX says the sample was taken
    p.jitterY = -jy;
    p.mvScaleX = s.motionVectorScaleX / (float)mw;
    p.mvScaleY = s.motionVectorScaleY / (float)mh;
    p.mvCancelX = (jx - f->prevJitterX) / (float)cw;   // a jittered motion vector holds this frame's jitter minus the last
    p.mvCancelY = (jy - f->prevJitterY) / (float)ch;
    p.preExposure = pre;
    p.prevPreExposure = f->frames ? f->prevPre : pre;
    p.d2v0 = rev ? -FLT_EPSILON : 1.0f + FLT_EPSILON;   // infinite perspective, near 1 (FSR 2's
    p.d2v1 = rev ? 1.0f : -1.0f - FLT_EPSILON;          // setupDeviceDepthToViewSpaceDepthParams)
    p.d2v2 = 1.0f / a;
    p.d2v3 = 1.0f;
    p.downscaleX = (float)cw / (float)ow;
    p.downscaleY = (float)ch / (float)oh;
    p.deltaTime = 1.0f / 60.0f;
    p.jitterPhaseCount = f->phases;
    id<MTLTexture> expo = cfg.autoExposure ? f->ae[cur] : exposure ?: f->ae[cur];
    id<MTLTexture> react = reactive ? s.reactiveMaskTexture : s.colorTexture;

    if (!f->cleared) {   // the scaler's own textures start known
        for (int i = 0; i < 2; i++) {
            id<MTLTexture> t[] = {f->lock[i], f->up[i], f->dmv[i], f->luma[i], f->ae[i], f->nl[i]};
            for (int k = 0; k < 6; k++) fsr2_clear(c, e, p, t[k], 0.0f, 0.0f);
        }
        id<MTLTexture> t[] = {f->ddepth, f->lluma, f->prep, f->drea, f->shading};
        for (int k = 0; k < 5; k++) fsr2_clear(c, e, p, t[k], 0.0f, 0.0f);
        for (int k = 0; k < f->levels; k++) fsr2_clear(c, e, p, f->level[k], 0.0f, 0.0f);
    }
    if (!f->cleared || rev != f->reversed)   // the reconstructed depth to farZ
        fsr2_pass(c, e, @"fsr2_clear_depth", &p, NULL, 0, f->recon, f->maxW, f->maxH);
    f->cleared = YES;
    f->reversed = rev;
    if (f->frameIndex == 0) {   // FSR 2's reset: lock status, history and auto exposure
        fsr2_clear(c, e, p, f->lock[prv], 0.0f, 0.0f);
        fsr2_clear(c, e, p, f->up[prv], 0.0f, 0.0f);
        fsr2_clear(c, e, p, f->ae[prv], -1.0f, 1e8f);
    }
    for (int k = 0; k < p.mipCount; k++) {
        MFXFsr2Params q = p;
        q.level = k;
        q.levelW = (int32_t)fsr2_level_size(cw, k);
        q.levelH = (int32_t)fsr2_level_size(ch, k);
        id<MTLTexture> t[] = {s.colorTexture, k ? f->level[k - 1] : s.colorTexture, f->level[k], f->shading, f->ae[prv],
                              f->ae[cur]};
        fsr2_pass(c, e, @"fsr2_pyramid", &q, t, 6, nil, (NSUInteger)q.levelW, (NSUInteger)q.levelH);
    }
    {
        id<MTLTexture> t[] = {s.colorTexture, s.depthTexture, s.motionTexture, expo, f->ddepth, f->dmv[cur], f->lluma};
        fsr2_pass(c, e, cfg.depthKind == 1 ? @"fsr2_reconstruct" : @"fsr2_reconstruct_cdepth", &p, t, 7, f->recon, cw, ch);
    }
    {
        id<MTLTexture> t[] = {s.colorTexture, s.motionTexture, react, expo, f->ddepth, f->dmv[cur], f->dmv[prv], f->prep,
                              f->drea};
        fsr2_pass(c, e, @"fsr2_depth_clip", &p, t, 9, f->recon, cw, ch);
    }
    {
        id<MTLTexture> t[] = {f->lluma, f->nl[cur]};
        fsr2_pass(c, e, @"fsr2_lock", &p, t, 2, f->recon, cw, ch);
    }
    {
        id<MTLTexture> t[] = {s.motionTexture, expo, f->prep, f->drea, f->dmv[cur], f->shading, f->nl[cur], f->nl[prv],
                              f->lock[prv], f->lock[cur], f->up[prv], f->up[cur], f->luma[prv], f->luma[cur],
                              s.outputTexture};
        fsr2_pass(c, e, @"fsr2_accumulate", &p, t, 15, nil, ow, oh);
    }
    f->frames++;
    f->prevJitterX = jx;
    f->prevJitterY = jy;
    f->prevPre = pre;
}

static NSString* temporal_encode(MFXCore* c, MFXTemporalCfg cfg, id<MTLFXTemporalScalerBase> s, MFXEnc* e)
{
    NSUInteger cw = s.inputContentWidth ?: s.inputWidth, ch = s.inputContentHeight ?: s.inputHeight;
    NSUInteger ow = s.outputWidth, oh = s.outputHeight;
    if (cw > s.inputWidth || ch > s.inputHeight)
        return mfx_str("temporal scaler input content %lux%lu larger than its input %lux%lu", (unsigned long)cw,
                       (unsigned long)ch, (unsigned long)s.inputWidth, (unsigned long)s.inputHeight);
    float sx = (float)ow / (float)cw, sy = (float)oh / (float)ch;
    if (sx < s.inputContentMinScale - 1e-4f || sy < s.inputContentMinScale - 1e-4f || sx > s.inputContentMaxScale + 1e-4f ||
        sy > s.inputContentMaxScale + 1e-4f)
        return mfx_str("temporal scaler content %lux%lu to %lux%lu: scale outside %g..%g", (unsigned long)cw,
                       (unsigned long)ch, (unsigned long)ow, (unsigned long)oh, s.inputContentMinScale, s.inputContentMaxScale);
    CHECK_TEX("colorTexture", s.colorTexture, s.colorTextureFormat, s.colorContentOffsetX + cw, s.colorContentOffsetY + ch, MTLTextureUsageShaderRead);
    CHECK_TEX("depthTexture", s.depthTexture, s.depthTextureFormat, s.depthContentOffsetX + cw, s.depthContentOffsetY + ch, MTLTextureUsageShaderRead);
    NSUInteger mw = cfg.outputMotion ? ow : cw, mh = cfg.outputMotion ? oh : ch;
    CHECK_TEX("motionTexture", s.motionTexture, s.motionTextureFormat, s.motionContentOffsetX + mw, s.motionContentOffsetY + mh, MTLTextureUsageShaderRead);
    CHECK_TEX("outputTexture", s.outputTexture, s.outputTextureFormat, s.outputOffsetX + ow, s.outputOffsetY + oh, MTLTextureUsageShaderWrite);
    BOOL reactive = cfg.reactive && s.reactiveMaskTexture;
    if (reactive)
        CHECK_TEX("reactiveMaskTexture", s.reactiveMaskTexture, s.reactiveMaskTextureFormat, s.reactiveMaskContentOffsetX + cw,
                  s.reactiveMaskContentOffsetY + ch, MTLTextureUsageShaderRead);
    id<MTLTexture> exposure = cfg.autoExposure ? nil : s.exposureTexture;   // auto exposure: FSR 2's own
    if (exposure) CHECK_TEX("exposureTexture", exposure, MTLPixelFormatInvalid, 1, 1, MTLTextureUsageShaderRead);
    if (cw < FSR2_MIN_INPUT || ch < FSR2_MIN_INPUT)
        return mfx_str("temporal scaler input content %lux%lu is smaller than 32x32 (FSR 2 takes its shading-change luma "
                       "from the input at 1/32)", (unsigned long)cw, (unsigned long)ch);
    float pre = s.preExposure > 0 ? s.preExposure : 1.0f;
    if (![e begin]) return e->refusal;
    fsr2_encode(c, cfg, s, e, cw, ch, reactive, exposure, pre);
    [e end];
    return nil;
}

#define MFX_TEMPORAL_INIT                                                                                              \
    _colorTextureUsage = _depthTextureUsage = _motionTextureUsage = _reactiveMaskTextureUsage = MTLTextureUsageShaderRead; \
    _outputTextureUsage = MTLTextureUsageShaderWrite;                                                                  \
    _colorTextureFormat = d.colorTextureFormat;                                                                        \
    _depthTextureFormat = d.depthTextureFormat;                                                                        \
    _motionTextureFormat = d.motionTextureFormat;                                                                      \
    _reactiveMaskTextureFormat = d.reactiveMaskTextureFormat;                                                          \
    _outputTextureFormat = d.outputTextureFormat;                                                                      \
    _inputWidth = d.inputWidth;                                                                                        \
    _inputHeight = d.inputHeight;                                                                                      \
    _outputWidth = d.outputWidth;                                                                                      \
    _outputHeight = d.outputHeight;                                                                                    \
    _inputContentWidth = d.inputWidth;                                                                                 \
    _inputContentHeight = d.inputHeight;                                                                               \
    _preExposure = 1.0f;                                                                                               \
    _motionVectorScaleX = _motionVectorScaleY = 1.0f;                                                                  \
    if (d.inputContentPropertiesEnabled) {                                                                             \
        _inputContentMinScale = d.inputContentMinScale;                                                                \
        _inputContentMaxScale = d.inputContentMaxScale;                                                                \
    } else {                                                                                                           \
        float sx_ = (float)d.outputWidth / (float)d.inputWidth, sy_ = (float)d.outputHeight / (float)d.inputHeight;    \
        _inputContentMinScale = sx_ < sy_ ? sx_ : sy_;                                                                 \
        _inputContentMaxScale = sx_ < sy_ ? sy_ : sx_;                                                                 \
    }

@interface _MTLFXTemporalScaler : _MTLFXEffect <MTLFXTemporalScaler> {
    MFXCore* _core;
    MFXTemporalCfg _cfg;
}
- (instancetype)initWithDescriptor:(MTLFXTemporalScalerDescriptor*)d device:(id<MTLDevice>)dev compiler:(id)compiler;
@end

@implementation _MTLFXTemporalScaler
MFX_TEMPORAL_SYNTH
- (instancetype)initWithDescriptor:(MTLFXTemporalScalerDescriptor*)d device:(id<MTLDevice>)dev compiler:(id)compiler
{
    if (!(self = [super init])) return nil;
    if (!(_core = temporal_core(d, dev, nil, &_cfg))) return nil;
    MFX_TEMPORAL_INIT
    return self;
}
- (void)encodeToCommandBuffer:(id<MTLCommandBuffer>)cb
{
    _encodeID++;
    NSString* why = temporal_encode(_core, _cfg, self, mfx_encoder(_core, cb, _fence));
    if (why) mfx_encode_refused(_core->said, cb, why);
}
@end

@interface _MTL4FXTemporalScaler : _MTL4FXEffect <MTL4FXTemporalScaler> {
    MFXCore* _core;
    MFXTemporalCfg _cfg;
}
- (instancetype)initWithDescriptor:(MTLFXTemporalScalerDescriptor*)d device:(id<MTLDevice>)dev compiler:(id)compiler;
@end

@implementation _MTL4FXTemporalScaler
MFX_TEMPORAL_SYNTH
- (instancetype)initWithDescriptor:(MTLFXTemporalScalerDescriptor*)d device:(id<MTLDevice>)dev compiler:(id)compiler
{
    if (!(self = [super init])) return nil;
    if (!(_core = temporal_core(d, dev, compiler, &_cfg))) return nil;
    MFX_TEMPORAL_INIT
    return self;
}
- (void)encodeToCommandBuffer:(id<MTL4CommandBuffer>)cb
{
    _encodeID++;
    NSString* why = temporal_encode(_core, _cfg, self, mfx_encoder(_core, cb, _fence));
    if (why) mfx_encode_refused(_core->said, cb, why);
}
@end

// ---- frame interpolator ---------------------------------------------------------------------------------------------

#define MFX_INTERP_SYNTH                                                                                               \
    @synthesize colorTextureUsage = _colorTextureUsage, outputTextureUsage = _outputTextureUsage,                     \
                depthTextureUsage = _depthTextureUsage, motionTextureUsage = _motionTextureUsage,                     \
                uiTextureUsage = _uiTextureUsage, colorTextureFormat = _colorTextureFormat,                           \
                depthTextureFormat = _depthTextureFormat, motionTextureFormat = _motionTextureFormat,                 \
                outputTextureFormat = _outputTextureFormat, inputWidth = _inputWidth, inputHeight = _inputHeight,     \
                outputWidth = _outputWidth, outputHeight = _outputHeight, uiTextureFormat = _uiTextureFormat,         \
                contentWidth = _contentWidth, contentHeight = _contentHeight,                                         \
                depthContentOffsetX = _depthContentOffsetX, depthContentOffsetY = _depthContentOffsetY,               \
                motionContentOffsetX = _motionContentOffsetX, motionContentOffsetY = _motionContentOffsetY,           \
                outputOffsetX = _outputOffsetX, outputOffsetY = _outputOffsetY,                                       \
                distortionOffsetX = _distortionOffsetX, distortionOffsetY = _distortionOffsetY,                       \
                distortionWidth = _distortionWidth, distortionHeight = _distortionHeight,                             \
                colorTexture = _colorTexture, prevColorTexture = _prevColorTexture, depthTexture = _depthTexture,     \
                motionTexture = _motionTexture, motionVectorScaleX = _motionVectorScaleX,                             \
                motionVectorScaleY = _motionVectorScaleY, deltaTime = _deltaTime, nearPlane = _nearPlane,             \
                farPlane = _farPlane, fieldOfView = _fieldOfView, aspectRatio = _aspectRatio,                         \
                worldToViewMatrix = _worldToViewMatrix, viewToClipMatrix = _viewToClipMatrix,                         \
                uiTexture = _uiTexture, jitterOffsetX = _jitterOffsetX, jitterOffsetY = _jitterOffsetY,               \
                uiTextureComposited = _uiTextureComposited, shouldResetHistory = _shouldResetHistory,                 \
                outputTexture = _outputTexture, distortionTexture = _distortionTexture, fence = _fence,               \
                depthReversed = _depthReversed;

typedef struct {
    BOOL distortion, ownPrev;
    int depthKind;
} MFXInterpCfg;

static NSString* interp_check(MTLFXFrameInterpolatorDescriptor* d, id<MTLDevice> dev)
{
    if (!dev) return @"no device";
    if (!fmt_color_in(d.colorTextureFormat)) return mfx_str("frame interpolator colorTextureFormat %s (%lu)", fmt_name(d.colorTextureFormat), (unsigned long)d.colorTextureFormat);
    if (!fmt_color_out(d.outputTextureFormat)) return mfx_str("frame interpolator outputTextureFormat %s (%lu)", fmt_name(d.outputTextureFormat), (unsigned long)d.outputTextureFormat);
    if (!fmt_depth(d.depthTextureFormat)) return mfx_str("frame interpolator depthTextureFormat %s (%lu)", fmt_name(d.depthTextureFormat), (unsigned long)d.depthTextureFormat);
    if (!fmt_vec2(d.motionTextureFormat)) return mfx_str("frame interpolator motionTextureFormat %s (%lu)", fmt_name(d.motionTextureFormat), (unsigned long)d.motionTextureFormat);
    if (d.uiTextureFormat != MTLPixelFormatInvalid && !fmt_color_in(d.uiTextureFormat))
        return mfx_str("frame interpolator uiTextureFormat %s (%lu)", fmt_name(d.uiTextureFormat), (unsigned long)d.uiTextureFormat);
    if (!d.inputWidth || !d.inputHeight || !d.outputWidth || !d.outputHeight) return @"frame interpolator with a zero input or output size";
    return nil;
}

static MFXCore* interp_core(MTLFXFrameInterpolatorDescriptor* d, id<MTLDevice> dev, id compiler, MFXInterpCfg* cfg)
{
    NSString* why = interp_check(d, dev);
    if (why) return mfx_refuse(why);
    MFXCore* c = mfx_core(dev, compiler);
    *cfg = (MFXInterpCfg){d.distortionTextureEnabled, !d.requiresPrevColorTexture, fmt_depth(d.depthTextureFormat)};
    if (cfg->ownPrev) {
        // the previous colour, kept by a copy at the end of each encode
        MTLTextureDescriptor* td = [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:d.colorTextureFormat
                                                                                      width:d.outputWidth
                                                                                     height:d.outputHeight
                                                                                  mipmapped:NO];
        td.usage = MTLTextureUsageShaderRead;
        td.storageMode = MTLStorageModePrivate;
        c->prev = [dev newTextureWithDescriptor:td];
        if (!c->prev) return mfx_refuse(@"no previous-colour texture");
        c->prev.label = @"MetalFX previous colour";
    }
    if (!mfx_pipelines(c, @[ cfg->depthKind == 1 ? @"mfx_interpolate" : @"mfx_interpolate_cdepth" ]) || !mfx_finish4(c)) return nil;
    return c;
}

static NSString* interp_encode(MFXCore* c, MFXInterpCfg cfg, id<MTLFXFrameInterpolatorBase> s, MFXEnc* e)
{
    NSUInteger cw = s.contentWidth ?: s.inputWidth, ch = s.contentHeight ?: s.inputHeight;
    NSUInteger ow = s.outputWidth, oh = s.outputHeight;
    if (cw > s.inputWidth || ch > s.inputHeight)
        return mfx_str("frame interpolator content %lux%lu larger than its input %lux%lu", (unsigned long)cw,
                       (unsigned long)ch, (unsigned long)s.inputWidth, (unsigned long)s.inputHeight);
    CHECK_TEX("colorTexture", s.colorTexture, s.colorTextureFormat, ow, oh, MTLTextureUsageShaderRead);
    CHECK_TEX("depthTexture", s.depthTexture, s.depthTextureFormat, s.depthContentOffsetX + cw, s.depthContentOffsetY + ch, MTLTextureUsageShaderRead);
    CHECK_TEX("motionTexture", s.motionTexture, s.motionTextureFormat, s.motionContentOffsetX + cw, s.motionContentOffsetY + ch, MTLTextureUsageShaderRead);
    CHECK_TEX("outputTexture", s.outputTexture, s.outputTextureFormat, s.outputOffsetX + ow, s.outputOffsetY + oh, MTLTextureUsageShaderWrite);
    id<MTLTexture> prev = cfg.ownPrev ? (c->prevValid ? c->prev : nil) : s.prevColorTexture;
    BOOL noPrev = s.shouldResetHistory || !prev;
    if (!cfg.ownPrev && !s.shouldResetHistory && !prev) return @"frame interpolator: no prevColorTexture (requiresPrevColorTexture is YES)";
    if (!noPrev && !cfg.ownPrev) CHECK_TEX("prevColorTexture", prev, s.colorTextureFormat, ow, oh, MTLTextureUsageShaderRead);
    BOOL ui = s.uiTexture != nil;
    if (ui) CHECK_TEX("uiTexture", s.uiTexture, s.uiTextureFormat, ow, oh, MTLTextureUsageShaderRead);
    BOOL dist = cfg.distortion && s.distortionTexture;
    NSUInteger dw = s.distortionWidth ?: cw, dh = s.distortionHeight ?: ch;
    if (dist) {
        if (!fmt_vec2(s.distortionTexture.pixelFormat))
            return mfx_str("frame interpolator distortionTexture format %s (%lu)", fmt_name(s.distortionTexture.pixelFormat), (unsigned long)s.distortionTexture.pixelFormat);
        CHECK_TEX("distortionTexture", s.distortionTexture, MTLPixelFormatInvalid, s.distortionOffsetX + dw, s.distortionOffsetY + dh, MTLTextureUsageShaderRead);
    }
    if (s.outputTexture == s.colorTexture || s.outputTexture == prev) return @"frame interpolator outputTexture is one of its inputs";
    if (![e begin]) return e->refusal;
    uint32_t flags = (noPrev ? MFX_I_NO_PREV : 0) | (s.depthReversed ? MFX_I_DEPTH_REVERSED : 0) | (ui ? MFX_I_UI : 0) |
                     (ui && s.uiTextureComposited ? MFX_I_UI_COMPOSITED : 0) | (dist ? MFX_I_DISTORTION : 0);
    MFXInterpParams p = {(uint32_t)cw, (uint32_t)ch, (uint32_t)ow, (uint32_t)oh,
                         (uint32_t)s.depthContentOffsetX, (uint32_t)s.depthContentOffsetY,
                         (uint32_t)s.motionContentOffsetX, (uint32_t)s.motionContentOffsetY,
                         (uint32_t)s.outputOffsetX, (uint32_t)s.outputOffsetY,
                         (uint32_t)s.distortionOffsetX, (uint32_t)s.distortionOffsetY, (uint32_t)dw, (uint32_t)dh, flags, 0,
                         s.motionVectorScaleX, s.motionVectorScaleY, s.jitterOffsetX, s.jitterOffsetY, 0, 0, 0, 0};
    [e pipeline:P(c, cfg.depthKind == 1 ? @"mfx_interpolate" : @"mfx_interpolate_cdepth")];
    id<MTLTexture> t[] = {s.colorTexture, noPrev ? s.colorTexture : prev, s.depthTexture, s.motionTexture,
                          ui ? s.uiTexture : s.colorTexture, dist ? s.distortionTexture : s.motionTexture, s.outputTexture};
    enc_textures(e, t, 7);
    [e params:&p length:sizeof p];
    enc_threads(e, ow, oh);
    if (cfg.ownPrev) {
        if (s.colorTexture.width == c->prev.width && s.colorTexture.height == c->prev.height) {
            [e copy:s.colorTexture to:c->prev];
            c->prevValid = YES;
        } else {
            c->prevValid = NO;   // a larger colour texture than the output: the next encode interpolates without history
        }
    }
    [e end];
    c->frames++;
    return nil;
}

#define MFX_INTERP_INIT                                                                                                \
    _colorTextureUsage = _depthTextureUsage = _motionTextureUsage = _uiTextureUsage = MTLTextureUsageShaderRead;      \
    _outputTextureUsage = MTLTextureUsageShaderWrite;                                                                  \
    _colorTextureFormat = d.colorTextureFormat;                                                                        \
    _depthTextureFormat = d.depthTextureFormat;                                                                        \
    _motionTextureFormat = d.motionTextureFormat;                                                                      \
    _outputTextureFormat = d.outputTextureFormat;                                                                      \
    _uiTextureFormat = d.uiTextureFormat;                                                                              \
    _inputWidth = d.inputWidth;                                                                                        \
    _inputHeight = d.inputHeight;                                                                                      \
    _outputWidth = d.outputWidth;                                                                                      \
    _outputHeight = d.outputHeight;                                                                                    \
    _contentWidth = d.inputWidth;                                                                                      \
    _contentHeight = d.inputHeight;                                                                                    \
    _motionVectorScaleX = _motionVectorScaleY = 1.0f;                                                                  \
    _depthReversed = YES;                                                                                              \
    _worldToViewMatrix = _viewToClipMatrix = mfx_identity();

@interface _MTLFXFrameInterpolator : _MTLFXEffect <MTLFXFrameInterpolator> {
    MFXCore* _core;
    MFXInterpCfg _cfg;
}
- (instancetype)initWithDescriptor:(MTLFXFrameInterpolatorDescriptor*)d device:(id<MTLDevice>)dev compiler:(id)compiler;
@end

@implementation _MTLFXFrameInterpolator
MFX_INTERP_SYNTH
- (instancetype)initWithDescriptor:(MTLFXFrameInterpolatorDescriptor*)d device:(id<MTLDevice>)dev compiler:(id)compiler
{
    if (!(self = [super init])) return nil;
    if (!(_core = interp_core(d, dev, nil, &_cfg))) return nil;
    MFX_INTERP_INIT
    return self;
}
- (void)encodeToCommandBuffer:(id<MTLCommandBuffer>)cb
{
    _encodeID++;
    NSString* why = interp_encode(_core, _cfg, self, mfx_encoder(_core, cb, _fence));
    if (why) mfx_encode_refused(_core->said, cb, why);
}
@end

@interface _MTL4FXFrameInterpolator : _MTL4FXEffect <MTL4FXFrameInterpolator> {
    MFXCore* _core;
    MFXInterpCfg _cfg;
}
- (instancetype)initWithDescriptor:(MTLFXFrameInterpolatorDescriptor*)d device:(id<MTLDevice>)dev compiler:(id)compiler;
@end

@implementation _MTL4FXFrameInterpolator
MFX_INTERP_SYNTH
- (instancetype)initWithDescriptor:(MTLFXFrameInterpolatorDescriptor*)d device:(id<MTLDevice>)dev compiler:(id)compiler
{
    if (!(self = [super init])) return nil;
    if (!(_core = interp_core(d, dev, compiler, &_cfg))) return nil;
    MFX_INTERP_INIT
    return self;
}
- (void)encodeToCommandBuffer:(id<MTL4CommandBuffer>)cb
{
    _encodeID++;
    NSString* why = interp_encode(_core, _cfg, self, mfx_encoder(_core, cb, _fence));
    if (why) mfx_encode_refused(_core->said, cb, why);
}
@end

// ---- temporal denoised scaler ----------------------------------------------------------------------------------------

#define MFX_DENOISED_SYNTH                                                                                             \
    @synthesize colorTextureUsage = _colorTextureUsage, depthTextureUsage = _depthTextureUsage,                       \
                motionTextureUsage = _motionTextureUsage, reactiveMaskTextureUsage = _reactiveMaskTextureUsage,       \
                diffuseAlbedoTextureUsage = _diffuseAlbedoTextureUsage,                                               \
                specularAlbedoTextureUsage = _specularAlbedoTextureUsage, normalTextureUsage = _normalTextureUsage,   \
                roughnessTextureUsage = _roughnessTextureUsage,                                                       \
                specularHitDistanceTextureUsage = _specularHitDistanceTextureUsage,                                   \
                denoiseStrengthMaskTextureUsage = _denoiseStrengthMaskTextureUsage,                                   \
                transparencyOverlayTextureUsage = _transparencyOverlayTextureUsage,                                   \
                outputTextureUsage = _outputTextureUsage, colorTexture = _colorTexture, depthTexture = _depthTexture, \
                motionTexture = _motionTexture, diffuseAlbedoTexture = _diffuseAlbedoTexture,                         \
                specularAlbedoTexture = _specularAlbedoTexture, normalTexture = _normalTexture,                       \
                roughnessTexture = _roughnessTexture, specularHitDistanceTexture = _specularHitDistanceTexture,       \
                denoiseStrengthMaskTexture = _denoiseStrengthMaskTexture,                                             \
                transparencyOverlayTexture = _transparencyOverlayTexture, outputTexture = _outputTexture,             \
                exposureTexture = _exposureTexture, preExposure = _preExposure,                                       \
                reactiveMaskTexture = _reactiveMaskTexture, jitterOffsetX = _jitterOffsetX,                           \
                jitterOffsetY = _jitterOffsetY, motionVectorScaleX = _motionVectorScaleX,                             \
                motionVectorScaleY = _motionVectorScaleY, shouldResetHistory = _shouldResetHistory,                   \
                depthReversed = _depthReversed, colorTextureFormat = _colorTextureFormat,                             \
                depthTextureFormat = _depthTextureFormat, motionTextureFormat = _motionTextureFormat,                 \
                diffuseAlbedoTextureFormat = _diffuseAlbedoTextureFormat,                                             \
                specularAlbedoTextureFormat = _specularAlbedoTextureFormat,                                           \
                normalTextureFormat = _normalTextureFormat, roughnessTextureFormat = _roughnessTextureFormat,         \
                specularHitDistanceTextureFormat = _specularHitDistanceTextureFormat,                                 \
                denoiseStrengthMaskTextureFormat = _denoiseStrengthMaskTextureFormat,                                 \
                transparencyOverlayTextureFormat = _transparencyOverlayTextureFormat,                                 \
                reactiveMaskTextureFormat = _reactiveMaskTextureFormat, outputTextureFormat = _outputTextureFormat,   \
                inputWidth = _inputWidth, inputHeight = _inputHeight, outputWidth = _outputWidth,                     \
                outputHeight = _outputHeight, inputContentMinScale = _inputContentMinScale,                           \
                inputContentMaxScale = _inputContentMaxScale, worldToViewMatrix = _worldToViewMatrix,                 \
                viewToClipMatrix = _viewToClipMatrix, fence = _fence;                                                 \
    -(MTLTextureUsage)reactiveTextureUsage { return _reactiveMaskTextureUsage; }

typedef struct {
    BOOL autoExposure, reactive, hit, strength, overlay, normalUnorm;
    int depthKind;
} MFXDenoisedCfg;

static NSString* denoised_check(MTLFXTemporalDenoisedScalerDescriptor* d, id<MTLDevice> dev)
{
    if (!dev) return @"no device";
#define DFMT(ok, prop)                                                                                                 \
    if (!(ok)) return mfx_str("temporal denoised scaler " #prop " %s (%lu)", fmt_name(d.prop), (unsigned long)d.prop);
    DFMT(fmt_color_in(d.colorTextureFormat), colorTextureFormat)
    DFMT(fmt_depth(d.depthTextureFormat), depthTextureFormat)
    DFMT(fmt_vec2(d.motionTextureFormat), motionTextureFormat)
    DFMT(fmt_color_in(d.diffuseAlbedoTextureFormat), diffuseAlbedoTextureFormat)
    DFMT(fmt_color_in(d.specularAlbedoTextureFormat), specularAlbedoTextureFormat)
    DFMT(fmt_color_in(d.normalTextureFormat) && d.normalTextureFormat != MTLPixelFormatRG11B10Float, normalTextureFormat)
    DFMT(fmt_scalar(d.roughnessTextureFormat) || fmt_color_in(d.roughnessTextureFormat), roughnessTextureFormat)
    DFMT(fmt_color_out(d.outputTextureFormat), outputTextureFormat)
    if (d.specularHitDistanceTextureEnabled) DFMT(fmt_scalar(d.specularHitDistanceTextureFormat), specularHitDistanceTextureFormat)
    if (d.denoiseStrengthMaskTextureEnabled) DFMT(fmt_scalar(d.denoiseStrengthMaskTextureFormat), denoiseStrengthMaskTextureFormat)
    if (d.transparencyOverlayTextureEnabled) DFMT(fmt_color_in(d.transparencyOverlayTextureFormat), transparencyOverlayTextureFormat)
    if (d.reactiveMaskTextureEnabled) DFMT(fmt_scalar(d.reactiveMaskTextureFormat), reactiveMaskTextureFormat)
#undef DFMT
    if (!d.inputWidth || !d.inputHeight || !d.outputWidth || !d.outputHeight) return @"temporal denoised scaler with a zero input or output size";
    float sx = (float)d.outputWidth / (float)d.inputWidth, sy = (float)d.outputHeight / (float)d.inputHeight;
    if (sx < MFX_MIN_SCALE || sy < MFX_MIN_SCALE || sx > MFX_MAX_SCALE || sy > MFX_MAX_SCALE)
        return mfx_str("temporal denoised scaler scale %gx%g outside %g..%g", sx, sy, MFX_MIN_SCALE, MFX_MAX_SCALE);
    return nil;
}

static MFXCore* denoised_core(MTLFXTemporalDenoisedScalerDescriptor* d, id<MTLDevice> dev, id compiler, MFXDenoisedCfg* cfg)
{
    NSString* why = denoised_check(d, dev);
    if (why) return mfx_refuse(why);
    MFXCore* c = mfx_core(dev, compiler);
    *cfg = (MFXDenoisedCfg){d.autoExposureEnabled, d.reactiveMaskTextureEnabled, d.specularHitDistanceTextureEnabled,
                            d.denoiseStrengthMaskTextureEnabled, d.transparencyOverlayTextureEnabled,
                            fmt_unorm(d.normalTextureFormat), fmt_depth(d.depthTextureFormat)};
    c->mid = mfx_texture(dev, MTLPixelFormatRGBA32Float, d.inputWidth, d.inputHeight, @"MetalFX denoised");
    if (!c->mid) return mfx_refuse(@"no intermediate texture");
    if (!temporal_resources(c, d.outputWidth, d.outputHeight, cfg->autoExposure, cfg->depthKind)) return nil;
    if (!mfx_pipelines(c, @[ cfg->depthKind == 1 ? @"mfx_denoise" : @"mfx_denoise_cdepth" ]) || !mfx_finish4(c)) return nil;
    return c;
}

static NSString* denoised_encode(MFXCore* c, MFXDenoisedCfg cfg, id<MTLFXTemporalDenoisedScalerBase> s, MFXEnc* e)
{
    NSUInteger iw = s.inputWidth, ih = s.inputHeight, ow = s.outputWidth, oh = s.outputHeight;
    MTLTextureUsage R = MTLTextureUsageShaderRead;
    CHECK_TEX("colorTexture", s.colorTexture, s.colorTextureFormat, iw, ih, R);
    CHECK_TEX("depthTexture", s.depthTexture, s.depthTextureFormat, iw, ih, R);
    CHECK_TEX("motionTexture", s.motionTexture, s.motionTextureFormat, iw, ih, R);
    CHECK_TEX("diffuseAlbedoTexture", s.diffuseAlbedoTexture, s.diffuseAlbedoTextureFormat, iw, ih, R);
    CHECK_TEX("specularAlbedoTexture", s.specularAlbedoTexture, s.specularAlbedoTextureFormat, iw, ih, R);
    CHECK_TEX("normalTexture", s.normalTexture, s.normalTextureFormat, iw, ih, R);
    CHECK_TEX("roughnessTexture", s.roughnessTexture, s.roughnessTextureFormat, iw, ih, R);
    CHECK_TEX("outputTexture", s.outputTexture, s.outputTextureFormat, ow, oh, MTLTextureUsageShaderWrite);
    BOOL hit = cfg.hit && s.specularHitDistanceTexture, strength = cfg.strength && s.denoiseStrengthMaskTexture;
    BOOL overlay = cfg.overlay && s.transparencyOverlayTexture, reactive = cfg.reactive && s.reactiveMaskTexture;
    if (hit) CHECK_TEX("specularHitDistanceTexture", s.specularHitDistanceTexture, s.specularHitDistanceTextureFormat, iw, ih, R);
    if (strength) CHECK_TEX("denoiseStrengthMaskTexture", s.denoiseStrengthMaskTexture, s.denoiseStrengthMaskTextureFormat, iw, ih, R);
    if (overlay) CHECK_TEX("transparencyOverlayTexture", s.transparencyOverlayTexture, s.transparencyOverlayTextureFormat, iw, ih, R);
    if (reactive) CHECK_TEX("reactiveMaskTexture", s.reactiveMaskTexture, s.reactiveMaskTextureFormat, iw, ih, R);
    id<MTLTexture> exposure = cfg.autoExposure ? c->exposure : s.exposureTexture;
    if (exposure && !cfg.autoExposure) CHECK_TEX("exposureTexture", exposure, MTLPixelFormatInvalid, 1, 1, R);
    float pre = s.preExposure > 0 ? s.preExposure : 1.0f;
    if (![e begin]) return e->refusal;
    if (cfg.autoExposure) temporal_auto_exposure(c, e, s.colorTexture, 0, 0, iw, ih, pre);
    // 1. denoise at input resolution into the intermediate
    MFXDenoiseParams dp = {(uint32_t)iw, (uint32_t)ih,
                           (hit ? MFX_D_HIT_DISTANCE : 0) | (strength ? MFX_D_STRENGTH : 0) | (overlay ? MFX_D_OVERLAY : 0) |
                               (cfg.normalUnorm ? MFX_D_NORMAL_UNORM : 0),
                           0};
    [e pipeline:P(c, cfg.depthKind == 1 ? @"mfx_denoise" : @"mfx_denoise_cdepth")];
    id<MTLTexture> t[] = {s.colorTexture, s.depthTexture, s.diffuseAlbedoTexture, s.specularAlbedoTexture, s.normalTexture,
                          s.roughnessTexture, hit ? s.specularHitDistanceTexture : s.roughnessTexture,
                          strength ? s.denoiseStrengthMaskTexture : s.roughnessTexture,
                          overlay ? s.transparencyOverlayTexture : s.colorTexture, c->mid};
    enc_textures(e, t, 10);
    [e params:&dp length:sizeof dp];
    enc_threads(e, iw, ih);
    // 2. the temporal pass over it to the output
    uint32_t flags = (s.shouldResetHistory || c->frames == 0 ? MFX_T_RESET : 0) | (s.depthReversed ? MFX_T_DEPTH_REVERSED : 0) |
                     (reactive ? MFX_T_REACTIVE : 0) | (exposure ? MFX_T_EXPOSURE : 0);
    MFXTemporalParams p = {(uint32_t)iw, (uint32_t)ih, (uint32_t)ow, (uint32_t)oh, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, flags, 0,
                           s.jitterOffsetX, s.jitterOffsetY, 0, 0, s.motionVectorScaleX, s.motionVectorScaleY, pre, 0};
    id<MTLTexture> hin = c->hist[c->frames & 1], hout = c->hist[(c->frames + 1) & 1];
    [e pipeline:P(c, cfg.depthKind == 1 ? @"mfx_temporal" : @"mfx_temporal_cdepth")];
    id<MTLTexture> u[] = {c->mid, s.depthTexture, s.motionTexture, reactive ? s.reactiveMaskTexture : c->mid,
                          exposure ?: c->mid, hin, hout, s.outputTexture};
    enc_textures(e, u, 8);
    [e params:&p length:sizeof p];
    enc_threads(e, ow, oh);
    [e end];
    c->frames++;
    return nil;
}

#define MFX_DENOISED_INIT                                                                                              \
    _colorTextureUsage = _depthTextureUsage = _motionTextureUsage = _reactiveMaskTextureUsage =                       \
        _diffuseAlbedoTextureUsage = _specularAlbedoTextureUsage = _normalTextureUsage = _roughnessTextureUsage =     \
            _specularHitDistanceTextureUsage = _denoiseStrengthMaskTextureUsage = _transparencyOverlayTextureUsage =   \
                MTLTextureUsageShaderRead;                                                                             \
    _outputTextureUsage = MTLTextureUsageShaderWrite;                                                                  \
    _colorTextureFormat = d.colorTextureFormat;                                                                        \
    _depthTextureFormat = d.depthTextureFormat;                                                                        \
    _motionTextureFormat = d.motionTextureFormat;                                                                      \
    _diffuseAlbedoTextureFormat = d.diffuseAlbedoTextureFormat;                                                        \
    _specularAlbedoTextureFormat = d.specularAlbedoTextureFormat;                                                      \
    _normalTextureFormat = d.normalTextureFormat;                                                                      \
    _roughnessTextureFormat = d.roughnessTextureFormat;                                                                \
    _specularHitDistanceTextureFormat = d.specularHitDistanceTextureFormat;                                            \
    _denoiseStrengthMaskTextureFormat = d.denoiseStrengthMaskTextureFormat;                                            \
    _transparencyOverlayTextureFormat = d.transparencyOverlayTextureFormat;                                            \
    _reactiveMaskTextureFormat = d.reactiveMaskTextureFormat;                                                          \
    _outputTextureFormat = d.outputTextureFormat;                                                                      \
    _inputWidth = d.inputWidth;                                                                                        \
    _inputHeight = d.inputHeight;                                                                                      \
    _outputWidth = d.outputWidth;                                                                                      \
    _outputHeight = d.outputHeight;                                                                                    \
    {                                                                                                                  \
        float sx_ = (float)d.outputWidth / (float)d.inputWidth, sy_ = (float)d.outputHeight / (float)d.inputHeight;    \
        _inputContentMinScale = sx_ < sy_ ? sx_ : sy_;                                                                 \
        _inputContentMaxScale = sx_ < sy_ ? sy_ : sx_;                                                                 \
    }                                                                                                                  \
    _preExposure = 1.0f;                                                                                               \
    _motionVectorScaleX = _motionVectorScaleY = 1.0f;                                                                  \
    _depthReversed = YES;                                                                                              \
    _worldToViewMatrix = _viewToClipMatrix = mfx_identity();

@interface _MTLFXTemporalDenoisedScaler : _MTLFXEffect <MTLFXTemporalDenoisedScaler> {
    MFXCore* _core;
    MFXDenoisedCfg _cfg;
}
- (instancetype)initWithDescriptor:(MTLFXTemporalDenoisedScalerDescriptor*)d device:(id<MTLDevice>)dev compiler:(id)compiler;
@end

@implementation _MTLFXTemporalDenoisedScaler
MFX_DENOISED_SYNTH
- (instancetype)initWithDescriptor:(MTLFXTemporalDenoisedScalerDescriptor*)d device:(id<MTLDevice>)dev compiler:(id)compiler
{
    if (!(self = [super init])) return nil;
    if (!(_core = denoised_core(d, dev, nil, &_cfg))) return nil;
    MFX_DENOISED_INIT
    return self;
}
- (void)encodeToCommandBuffer:(id<MTLCommandBuffer>)cb
{
    _encodeID++;
    NSString* why = denoised_encode(_core, _cfg, self, mfx_encoder(_core, cb, _fence));
    if (why) mfx_encode_refused(_core->said, cb, why);
}
@end

@interface _MTL4FXTemporalDenoisedScaler : _MTL4FXEffect <MTL4FXTemporalDenoisedScaler> {
    MFXCore* _core;
    MFXDenoisedCfg _cfg;
}
- (instancetype)initWithDescriptor:(MTLFXTemporalDenoisedScalerDescriptor*)d device:(id<MTLDevice>)dev compiler:(id)compiler;
@end

@implementation _MTL4FXTemporalDenoisedScaler
MFX_DENOISED_SYNTH
- (instancetype)initWithDescriptor:(MTLFXTemporalDenoisedScalerDescriptor*)d device:(id<MTLDevice>)dev compiler:(id)compiler
{
    if (!(self = [super init])) return nil;
    if (!(_core = denoised_core(d, dev, compiler, &_cfg))) return nil;
    MFX_DENOISED_INIT
    return self;
}
- (void)encodeToCommandBuffer:(id<MTL4CommandBuffer>)cb
{
    _encodeID++;
    NSString* why = denoised_encode(_core, _cfg, self, mfx_encoder(_core, cb, _fence));
    if (why) mfx_encode_refused(_core->said, cb, why);
}
@end

// ---- descriptors ------------------------------------------------------------------------------------------------------

#define CP(x) c.x = self.x

@implementation MTLFXSpatialScalerDescriptor
- (id)copyWithZone:(NSZone*)zone
{
    MTLFXSpatialScalerDescriptor* c = [[[self class] allocWithZone:zone] init];
    CP(colorTextureFormat); CP(outputTextureFormat); CP(inputWidth); CP(inputHeight); CP(outputWidth);
    CP(outputHeight); CP(colorProcessingMode);
    return c;
}
- (id<MTLFXSpatialScaler>)newSpatialScalerWithDevice:(id<MTLDevice>)device;
{
    return [[_MTLFXSpatialScaler alloc] initWithDescriptor:self device:device compiler:nil];
}
- (id<MTL4FXSpatialScaler>)newSpatialScalerWithDevice:(id<MTLDevice>)device compiler:(id<MTL4Compiler>)compiler
{
    if (!compiler) return mfx_refuse(@"newSpatialScalerWithDevice:compiler: without a compiler");
    return [[_MTL4FXSpatialScaler alloc] initWithDescriptor:self device:device compiler:compiler];
}
+ (BOOL)supportsMetal4FX:(id<MTLDevice>)device { return device && [device supportsFamily:MTLGPUFamilyMetal4]; }
+ (BOOL)supportsDevice:(id<MTLDevice>)device { return device != nil; }
@end

@implementation MTLFXTemporalScalerDescriptor
- (id)copyWithZone:(NSZone*)zone
{
    MTLFXTemporalScalerDescriptor* c = [[[self class] allocWithZone:zone] init];
    CP(colorTextureFormat); CP(depthTextureFormat); CP(motionTextureFormat); CP(outputTextureFormat); CP(inputWidth);
    CP(inputHeight); CP(outputWidth); CP(outputHeight); CP(autoExposureEnabled); CP(requiresSynchronousInitialization);
    CP(inputContentPropertiesEnabled); CP(inputContentMinScale); CP(inputContentMaxScale);
    CP(outputResolutionMotionVectorsEnabled); CP(jitteredMotionVectorsEnabled); CP(reactiveMaskTextureEnabled);
    CP(reactiveMaskTextureFormat);
    return c;
}
- (id<MTLFXTemporalScaler>)newTemporalScalerWithDevice:(id<MTLDevice>)device
{
    return [[_MTLFXTemporalScaler alloc] initWithDescriptor:self device:device compiler:nil];
}
- (id<MTL4FXTemporalScaler>)newTemporalScalerWithDevice:(id<MTLDevice>)device compiler:(id<MTL4Compiler>)compiler
{
    if (!compiler) return mfx_refuse(@"newTemporalScalerWithDevice:compiler: without a compiler");
    return [[_MTL4FXTemporalScaler alloc] initWithDescriptor:self device:device compiler:compiler];
}
+ (float)supportedInputContentMinScaleForDevice:(id<MTLDevice>)device { return MFX_MIN_SCALE; }
+ (float)supportedInputContentMaxScaleForDevice:(id<MTLDevice>)device { return MFX_MAX_SCALE; }
+ (BOOL)supportsDevice:(id<MTLDevice>)device { return device != nil; }
+ (BOOL)supportsMetal4FX:(id<MTLDevice>)device { return device && [device supportsFamily:MTLGPUFamilyMetal4]; }
@end

@implementation MTLFXFrameInterpolatorDescriptor
- (instancetype)init
{
    if ((self = [super init])) _requiresPrevColorTexture = YES;
    return self;
}
- (id)copyWithZone:(NSZone*)zone
{
    MTLFXFrameInterpolatorDescriptor* c = [[[self class] allocWithZone:zone] init];
    CP(colorTextureFormat); CP(outputTextureFormat); CP(depthTextureFormat); CP(motionTextureFormat);
    CP(uiTextureFormat); CP(scaler); CP(inputWidth); CP(inputHeight); CP(outputWidth); CP(outputHeight);
    CP(distortionTextureEnabled); CP(requiresPrevColorTexture);
    return c;
}
- (id<MTLFXFrameInterpolator>)newFrameInterpolatorWithDevice:(id<MTLDevice>)device
{
    return [[_MTLFXFrameInterpolator alloc] initWithDescriptor:self device:device compiler:nil];
}
- (id<MTL4FXFrameInterpolator>)newFrameInterpolatorWithDevice:(id<MTLDevice>)device compiler:(id<MTL4Compiler>)compiler
{
    if (!compiler) return mfx_refuse(@"newFrameInterpolatorWithDevice:compiler: without a compiler");
    return [[_MTL4FXFrameInterpolator alloc] initWithDescriptor:self device:device compiler:compiler];
}
+ (BOOL)supportsMetal4FX:(id<MTLDevice>)device { return device && [device supportsFamily:MTLGPUFamilyMetal4]; }
+ (BOOL)supportsDevice:(id<MTLDevice>)device { return device != nil; }
@end

@implementation MTLFXTemporalDenoisedScalerDescriptor
- (id)copyWithZone:(NSZone*)zone
{
    MTLFXTemporalDenoisedScalerDescriptor* c = [[[self class] allocWithZone:zone] init];
    CP(colorTextureFormat); CP(depthTextureFormat); CP(motionTextureFormat); CP(diffuseAlbedoTextureFormat);
    CP(specularAlbedoTextureFormat); CP(normalTextureFormat); CP(roughnessTextureFormat);
    CP(specularHitDistanceTextureFormat); CP(denoiseStrengthMaskTextureFormat); CP(transparencyOverlayTextureFormat);
    CP(outputTextureFormat); CP(inputWidth); CP(inputHeight); CP(outputWidth); CP(outputHeight);
    CP(requiresSynchronousInitialization); CP(autoExposureEnabled); CP(reactiveMaskTextureEnabled);
    CP(reactiveMaskTextureFormat); CP(specularHitDistanceTextureEnabled); CP(denoiseStrengthMaskTextureEnabled);
    CP(transparencyOverlayTextureEnabled);
    return c;
}
- (id<MTLFXTemporalDenoisedScaler>)newTemporalDenoisedScalerWithDevice:(id<MTLDevice>)device
{
    return [[_MTLFXTemporalDenoisedScaler alloc] initWithDescriptor:self device:device compiler:nil];
}
- (id<MTL4FXTemporalDenoisedScaler>)newTemporalDenoisedScalerWithDevice:(id<MTLDevice>)device compiler:(id<MTL4Compiler>)compiler
{
    if (!compiler) return mfx_refuse(@"newTemporalDenoisedScalerWithDevice:compiler: without a compiler");
    return [[_MTL4FXTemporalDenoisedScaler alloc] initWithDescriptor:self device:device compiler:compiler];
}
+ (float)supportedInputContentMinScaleForDevice:(id<MTLDevice>)device { return MFX_MIN_SCALE; }
+ (float)supportedInputContentMaxScaleForDevice:(id<MTLDevice>)device { return MFX_MAX_SCALE; }
+ (BOOL)supportsMetal4FX:(id<MTLDevice>)device { return device && [device supportsFamily:MTLGPUFamilyMetal4]; }
+ (BOOL)supportsDevice:(id<MTLDevice>)device { return device != nil; }
@end

// The descriptors' names from MetalFX's first release, kept as subclasses
@interface MFXSpatialScalingEffectDescriptor : MTLFXSpatialScalerDescriptor
@end
@implementation MFXSpatialScalingEffectDescriptor
@end
@interface MFXTemporalScalingEffectDescriptor : MTLFXTemporalScalerDescriptor
@end
@implementation MFXTemporalScalingEffectDescriptor
@end
@interface MFXTemporalDenoisingScalingEffectDescriptor : MTLFXTemporalDenoisedScalerDescriptor
@end
@implementation MFXTemporalDenoisingScalingEffectDescriptor
@end
