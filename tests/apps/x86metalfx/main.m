// x86metalfx: MetalFX on x86Sim (host/metalfx), driven through its public API by a device-built app.
//
// At launch it runs every effect once for Metal 3 command buffers and once for Metal 4 (MTL4FX, an MTL4 queue and
// compiler): the spatial scaler, the temporal scaler (FSR 2, three frames), the frame interpolator and the temporal
// denoised scaler. Each is set up so that the framework encodes what a suite3d case encodes
// (tests/metal/native/suite/cases/modern_metalfx.py, and modern_metalfx_fsr2.py for the temporal scaler), on the
// case's own inputs. Each output is read back and compared, pixel by pixel, with the expected values build.sh
// generates from the suite's references (expected.h, not committed). A pixel within the rounding margin of the output
// format is not compared.
//
// Every check prints "X86TEST x86metalfx <check> PASS|FAIL <detail>" on stdout and stderr and appends it to
// Documents/x86test-results.txt; the summary also goes to Documents/gamestats.txt. The detail
// gives how many pixels were compared and how many were wrong. It also has three FNV-1a 64 checksums: of the compared
// bytes, of the same bytes expected, and of the whole region. Metal 3 and Metal 4 must give the same bytes. Then the
// eight outputs are shown on screen, scaled up, on green when every check passed and on red otherwise.
#import <Metal/Metal.h>
#import <MetalFX/MetalFX.h>
#import <QuartzCore/QuartzCore.h>
#import <UIKit/UIKit.h>
#include <stdio.h>
#include <string.h>

#include "expected.h"

static id<MTLDevice> gDev;
static id<MTLCommandQueue> gQ3;
static id<MTL4CommandQueue> gQ4;
static id<MTL4CommandAllocator> gAlloc;
static id<MTL4CommandBuffer> gCB4;
static id<MTL4Compiler> gCompiler;
static id<MTLResidencySet> gResident;
static int gPass, gFail;
static NSMutableString* gLog;
static NSMutableArray<id<MTLTexture>>* gShown;   // the outputs on screen, in order
static NSMutableDictionary<NSString*, NSString*>* gSums;

static void say(NSString* line)
{
    fprintf(stdout, "%s\n", line.UTF8String);
    fprintf(stderr, "%s\n", line.UTF8String);
    fflush(stdout);
    [gLog appendFormat:@"%@\n", line];
}

static void result(NSString* check, BOOL ok, NSString* detail)
{
    ok ? gPass++ : gFail++;
    say([NSString stringWithFormat:@"X86TEST x86metalfx %@ %@ %@", check, ok ? @"PASS" : @"FAIL", detail]);
}

static uint64_t fnv(uint64_t h, const uint8_t* p, size_t n)
{
    for (size_t i = 0; i < n; i++) h = (h ^ p[i]) * 0x100000001b3ull;
    return h;
}

// ---- resources ------------------------------------------------------------------------------------------------------

static id<MTLTexture> texture(MTLPixelFormat f, NSUInteger w, NSUInteger h, BOOL writable, const uint8_t* data, size_t bpp)
{
    MTLTextureDescriptor* d = [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:f width:w height:h mipmapped:NO];
    d.usage = MTLTextureUsageShaderRead | (writable ? MTLTextureUsageShaderWrite : 0);
    d.storageMode = MTLStorageModeShared;
    id<MTLTexture> t = [gDev newTextureWithDescriptor:d];
    if (data) [t replaceRegion:MTLRegionMake2D(0, 0, w, h) mipmapLevel:0 withBytes:data bytesPerRow:w * bpp];
    if (gResident) [gResident addAllocation:t];
    return t;
}

// Depth32Float, private: filled by a blit from a buffer
static id<MTLTexture> depth_texture(NSUInteger w, NSUInteger h, const uint8_t* data)
{
    MTLTextureDescriptor* d = [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:MTLPixelFormatDepth32Float
                                                                                 width:w height:h mipmapped:NO];
    d.usage = MTLTextureUsageShaderRead;
    d.storageMode = MTLStorageModePrivate;
    id<MTLTexture> t = [gDev newTextureWithDescriptor:d];
    id<MTLBuffer> b = [gDev newBufferWithBytes:data length:w * h * 4 options:MTLResourceStorageModeShared];
    id<MTLCommandBuffer> cb = [gQ3 commandBuffer];
    id<MTLBlitCommandEncoder> e = [cb blitCommandEncoder];
    [e copyFromBuffer:b sourceOffset:0 sourceBytesPerRow:w * 4 sourceBytesPerImage:w * h * 4 sourceSize:MTLSizeMake(w, h, 1)
            toTexture:t destinationSlice:0 destinationLevel:0 destinationOrigin:MTLOriginMake(0, 0, 0)];
    [e endEncoding];
    [cb commit];
    [cb waitUntilCompleted];
    if (gResident) [gResident addAllocation:t];
    return t;
}

// ---- submission -----------------------------------------------------------------------------------------------------

// One command buffer of the given API with what `encode` puts in it, committed and waited for. Returns an error
// description, or nil.
static NSString* submit(BOOL mtl4, void (^encode)(id cb))
{
    if (!mtl4) {
        id<MTLCommandBuffer> cb = [gQ3 commandBuffer];
        encode(cb);
        [cb commit];
        [cb waitUntilCompleted];
        return cb.status == MTLCommandBufferStatusCompleted ? nil
                                                            : [NSString stringWithFormat:@"command buffer status %ld: %@",
                                                                (long)cb.status, cb.error.localizedDescription];
    }
    [gResident commit];
    [gAlloc reset];
    [gCB4 beginCommandBufferWithAllocator:gAlloc];
    encode(gCB4);
    [gCB4 endCommandBuffer];
    // the commit's feedback comes once its work has completed (or failed): wait for it
    __block NSString* err = nil;
    dispatch_semaphore_t done = dispatch_semaphore_create(0);
    MTL4CommitOptions* o = [MTL4CommitOptions new];
    [o addFeedbackHandler:^(id<MTL4CommitFeedback> fb) {
        if (fb.error) err = fb.error.localizedDescription;
        dispatch_semaphore_signal(done);
    }];
    id<MTL4CommandBuffer> list[] = {gCB4};
    [gQ4 commit:list count:1 options:o];
    if (dispatch_semaphore_wait(done, dispatch_time(DISPATCH_TIME_NOW, 20 * NSEC_PER_SEC)))
        return @"no commit feedback in 20 s";
    return err ? [NSString stringWithFormat:@"commit feedback: %@", err] : nil;
}

// Compares region (x, y, w, h) of t with the expected bytes where care is set
static NSString* compare(NSString* check, id<MTLTexture> t, NSUInteger x, NSUInteger y, NSUInteger w, NSUInteger h,
                         size_t bpp, const uint8_t* want, const uint8_t* care, int checked)
{
    NSMutableData* got = [NSMutableData dataWithLength:w * h * bpp];
    [t getBytes:got.mutableBytes bytesPerRow:w * bpp fromRegion:MTLRegionMake2D(x, y, w, h) mipmapLevel:0];
    const uint8_t* g = got.bytes;
    uint64_t hg = 0xcbf29ce484222325ull, hw = hg, all = fnv(hg, g, w * h * bpp);
    int wrong = 0, n = 0, first = -1;
    for (NSUInteger i = 0; i < w * h; i++) {
        if (!care[i]) continue;
        n++;
        hg = fnv(hg, g + i * bpp, bpp);
        hw = fnv(hw, want + i * bpp, bpp);
        if (memcmp(g + i * bpp, want + i * bpp, bpp)) {
            if (first < 0) first = (int)i;
            wrong++;
        }
    }
    NSString* d = [NSString stringWithFormat:@"compared=%d/%lu wrong=%d fnv=%016llx want=%016llx all=%016llx", n,
                                             (unsigned long)(w * h), wrong, hg, hw, all];
    if (first >= 0)
        d = [d stringByAppendingFormat:@" first_wrong=(%d,%d)", first % (int)w, first / (int)w];
    result(check, wrong == 0 && n == checked, d);
    return [NSString stringWithFormat:@"%016llx", all];
}

static void submitted(NSString* check, NSString* err)
{
    if (err) result([check stringByAppendingString:@"_submit"], NO, err);
}

// ---- the effects ----------------------------------------------------------------------------------------------------

static void spatial(BOOL m4)
{
    NSString* api = m4 ? @"mtl4" : @"metal3";
    MTLFXSpatialScalerDescriptor* d = [MTLFXSpatialScalerDescriptor new];
    d.colorTextureFormat = d.outputTextureFormat = MTLPixelFormatRGBA8Unorm;
    d.inputWidth = d.inputHeight = 8;
    d.outputWidth = d.outputHeight = 16;
    d.colorProcessingMode = MTLFXSpatialScalerColorProcessingModeLinear;
    id<MTLFXSpatialScalerBase> fx = m4 ? (id)[d newSpatialScalerWithDevice:gDev compiler:gCompiler]
                                       : (id)[d newSpatialScalerWithDevice:gDev];
    NSString* check = [@"spatial_" stringByAppendingString:api];
    if (!fx) return result(check, NO, @"refused: no effect (see the refusal above)");
    id<MTLTexture> out = texture(MTLPixelFormatRGBA8Unorm, 16, 16, YES, NULL, 4);
    fx.colorTexture = texture(MTLPixelFormatRGBA8Unorm, 8, 8, NO, sp_color, 4);
    fx.outputTexture = out;
    fx.inputContentWidth = fx.inputContentHeight = 8;
    submitted(check, submit(m4, ^(id cb) {
        m4 ? [(id<MTL4FXSpatialScaler>)fx encodeToCommandBuffer:cb] : [(id<MTLFXSpatialScaler>)fx encodeToCommandBuffer:cb];
    }));
    gSums[check] = compare(check, out, 0, 0, 16, 16, 4, sp_out, sp_out_care, SP_OUT_CHECKED);
    [gShown addObject:out];
}

// The suite's modern_metalfx_fsr2_disocclusion: 32x32 RGBA8Unorm to 64x64, Depth32Float depth, RG16Float motion at
// render resolution with the jitter in it, three frames (the first one resets)
static void temporal(BOOL m4)
{
    NSString* api = m4 ? @"mtl4" : @"metal3";
    MTLFXTemporalScalerDescriptor* d = [MTLFXTemporalScalerDescriptor new];
    d.colorTextureFormat = d.outputTextureFormat = MTLPixelFormatRGBA8Unorm;
    d.depthTextureFormat = MTLPixelFormatDepth32Float;
    d.motionTextureFormat = MTLPixelFormatRG16Float;
    d.inputWidth = d.inputHeight = 32;
    d.outputWidth = d.outputHeight = 64;
    d.jitteredMotionVectorsEnabled = YES;
    id<MTLFXTemporalScalerBase> fx = m4 ? (id)[d newTemporalScalerWithDevice:gDev compiler:gCompiler]
                                        : (id)[d newTemporalScalerWithDevice:gDev];
    NSString* check = [@"temporal_" stringByAppendingString:api];
    if (!fx) return result(check, NO, @"refused: no effect (see the refusal above)");
    id<MTLTexture> out = texture(MTLPixelFormatRGBA8Unorm, 64, 64, YES, NULL, 4);
    fx.outputTexture = out;
    fx.inputContentWidth = fx.inputContentHeight = 32;
    fx.motionVectorScaleX = fx.motionVectorScaleY = 1;
    fx.preExposure = 1;
    fx.depthReversed = NO;
    void (^enc)(id) = ^(id cb) {
        m4 ? [(id<MTL4FXTemporalScaler>)fx encodeToCommandBuffer:cb] : [(id<MTLFXTemporalScaler>)fx encodeToCommandBuffer:cb];
    };
    const uint8_t* color[] = {tf_color1, tf_color2, tf_color3};
    const uint8_t* depth[] = {tf_depth1, tf_depth2, tf_depth3};
    const uint8_t* motion[] = {tf_motion1, tf_motion2, tf_motion3};
    const uint8_t* want[] = {tf_out1, tf_out2, tf_out3};
    const uint8_t* care[] = {tf_out1_care, tf_out2_care, tf_out3_care};
    const int checked[] = {TF_OUT1_CHECKED, TF_OUT2_CHECKED, TF_OUT3_CHECKED};
    for (int f = 0; f < 3; f++) {
        fx.colorTexture = texture(MTLPixelFormatRGBA8Unorm, 32, 32, NO, color[f], 4);
        fx.depthTexture = depth_texture(32, 32, depth[f]);
        fx.motionTexture = texture(MTLPixelFormatRG16Float, 32, 32, NO, motion[f], 4);
        fx.reset = f == 0;
        fx.jitterOffsetX = tf_jitter[f][0];
        fx.jitterOffsetY = tf_jitter[f][1];
        NSString* cf = [check stringByAppendingFormat:@"_frame%d", f + 1];
        submitted(cf, submit(m4, enc));
        NSString* sum = compare(cf, out, 0, 0, 64, 64, 4, want[f], care[f], checked[f]);
        if (f == 2) gSums[check] = sum;
    }
    [gShown addObject:out];
}

static void interpolate(BOOL m4)
{
    NSString* api = m4 ? @"mtl4" : @"metal3";
    MTLFXFrameInterpolatorDescriptor* d = [MTLFXFrameInterpolatorDescriptor new];
    d.colorTextureFormat = d.outputTextureFormat = MTLPixelFormatRGBA16Float;
    d.depthTextureFormat = MTLPixelFormatDepth32Float;
    d.motionTextureFormat = MTLPixelFormatRG16Float;
    d.inputWidth = d.inputHeight = 8;
    d.outputWidth = d.outputHeight = 16;
    id<MTLFXFrameInterpolatorBase> fx = m4 ? (id)[d newFrameInterpolatorWithDevice:gDev compiler:gCompiler]
                                           : (id)[d newFrameInterpolatorWithDevice:gDev];
    NSString* check = [@"interpolate_" stringByAppendingString:api];
    if (!fx) return result(check, NO, @"refused: no effect (see the refusal above)");
    id<MTLTexture> out = texture(MTLPixelFormatRGBA16Float, 16, 16, YES, NULL, 8);
    fx.colorTexture = texture(MTLPixelFormatRGBA16Float, 16, 16, NO, fi_color, 8);
    fx.prevColorTexture = texture(MTLPixelFormatRGBA16Float, 16, 16, NO, fi_prev, 8);
    fx.depthTexture = depth_texture(8, 8, fi_depth);
    fx.motionTexture = texture(MTLPixelFormatRG16Float, 8, 8, NO, fi_motion, 4);
    fx.outputTexture = out;
    fx.depthReversed = NO;
    fx.jitterOffsetX = 9.0f / 32;
    fx.jitterOffsetY = -11.0f / 32;
    submitted(check, submit(m4, ^(id cb) {
        m4 ? [(id<MTL4FXFrameInterpolator>)fx encodeToCommandBuffer:cb]
           : [(id<MTLFXFrameInterpolator>)fx encodeToCommandBuffer:cb];
    }));
    gSums[check] = compare(check, out, 0, 0, 16, 16, 8, fi_out, fi_out_care, FI_OUT_CHECKED);
    [gShown addObject:out];
}

static void denoise(BOOL m4)
{
    NSString* api = m4 ? @"mtl4" : @"metal3";
    MTLFXTemporalDenoisedScalerDescriptor* d = [MTLFXTemporalDenoisedScalerDescriptor new];
    d.colorTextureFormat = d.normalTextureFormat = d.transparencyOverlayTextureFormat = MTLPixelFormatRGBA16Float;
    d.depthTextureFormat = MTLPixelFormatDepth32Float;
    d.motionTextureFormat = MTLPixelFormatRG16Float;
    d.diffuseAlbedoTextureFormat = d.specularAlbedoTextureFormat = d.outputTextureFormat = MTLPixelFormatRGBA8Unorm;
    d.roughnessTextureFormat = d.denoiseStrengthMaskTextureFormat = MTLPixelFormatR8Unorm;
    d.specularHitDistanceTextureFormat = MTLPixelFormatR16Float;
    d.specularHitDistanceTextureEnabled = d.denoiseStrengthMaskTextureEnabled = d.transparencyOverlayTextureEnabled = YES;
    d.inputWidth = d.inputHeight = 8;
    d.outputWidth = d.outputHeight = 16;
    id<MTLFXTemporalDenoisedScalerBase> fx = m4 ? (id)[d newTemporalDenoisedScalerWithDevice:gDev compiler:gCompiler]
                                                : (id)[d newTemporalDenoisedScalerWithDevice:gDev];
    NSString* check = [@"denoise_" stringByAppendingString:api];
    if (!fx) return result(check, NO, @"refused: no effect (see the refusal above)");
    id<MTLTexture> out = texture(MTLPixelFormatRGBA8Unorm, 16, 16, YES, NULL, 4);
    fx.colorTexture = texture(MTLPixelFormatRGBA16Float, 8, 8, NO, dn_color, 8);
    fx.depthTexture = depth_texture(8, 8, dn_depth);
    fx.motionTexture = texture(MTLPixelFormatRG16Float, 8, 8, NO, dn_motion, 4);
    fx.diffuseAlbedoTexture = texture(MTLPixelFormatRGBA8Unorm, 8, 8, NO, dn_diffuse, 4);
    fx.specularAlbedoTexture = texture(MTLPixelFormatRGBA8Unorm, 8, 8, NO, dn_specular, 4);
    fx.normalTexture = texture(MTLPixelFormatRGBA16Float, 8, 8, NO, dn_normal, 8);
    fx.roughnessTexture = texture(MTLPixelFormatR8Unorm, 8, 8, NO, dn_roughness, 1);
    fx.specularHitDistanceTexture = texture(MTLPixelFormatR16Float, 8, 8, NO, dn_hit, 2);
    fx.denoiseStrengthMaskTexture = texture(MTLPixelFormatR8Unorm, 8, 8, NO, dn_strength, 1);
    fx.transparencyOverlayTexture = texture(MTLPixelFormatRGBA16Float, 8, 8, NO, dn_overlay, 8);
    fx.outputTexture = out;
    fx.jitterOffsetX = -1.0f / 8;
    fx.jitterOffsetY = 1.0f / 16;
    submitted(check, submit(m4, ^(id cb) {
        m4 ? [(id<MTL4FXTemporalDenoisedScaler>)fx encodeToCommandBuffer:cb]
           : [(id<MTLFXTemporalDenoisedScaler>)fx encodeToCommandBuffer:cb];
    }));
    gSums[check] = compare(check, out, 0, 0, 16, 16, 4, dn_out, dn_out_care, DN_OUT_CHECKED);
    [gShown addObject:out];
}

static void write_documents(NSString* name, NSString* text)
{
    NSURL* docs = [NSFileManager.defaultManager URLsForDirectory:NSDocumentDirectory inDomains:NSUserDomainMask].firstObject;
    [text writeToURL:[docs URLByAppendingPathComponent:name] atomically:YES encoding:NSUTF8StringEncoding error:nil];
}

static void run_all(void)
{
    gLog = [NSMutableString string];
    gShown = [NSMutableArray array];
    gSums = [NSMutableDictionary dictionary];
    gDev = MTLCreateSystemDefaultDevice();
    if (!gDev) {
        result(@"device", NO, @"no Metal device");
        return;
    }
    gQ3 = [gDev newCommandQueue];
    say([NSString stringWithFormat:@"x86metalfx: device %@", gDev.name]);
    BOOL m4ok = [MTLFXSpatialScalerDescriptor supportsMetal4FX:gDev];
    result(@"supports", [MTLFXSpatialScalerDescriptor supportsDevice:gDev] && [MTLFXTemporalScalerDescriptor supportsDevice:gDev] &&
                            [MTLFXFrameInterpolatorDescriptor supportsDevice:gDev] &&
                            [MTLFXTemporalDenoisedScalerDescriptor supportsDevice:gDev] && m4ok,
           [NSString stringWithFormat:@"supportsDevice all, supportsMetal4FX %d, temporal scale %g..%g", m4ok,
                                      [MTLFXTemporalScalerDescriptor supportedInputContentMinScaleForDevice:gDev],
                                      [MTLFXTemporalScalerDescriptor supportedInputContentMaxScaleForDevice:gDev]]);
    spatial(NO);
    temporal(NO);
    interpolate(NO);
    denoise(NO);
    if (m4ok) {
        NSError* err = nil;
        gQ4 = [gDev newMTL4CommandQueue];
        gAlloc = [gDev newCommandAllocator];
        gCB4 = [gDev newCommandBuffer];
        gCompiler = [gDev newCompilerWithDescriptor:[MTL4CompilerDescriptor new] error:&err];
        gResident = [gDev newResidencySetWithDescriptor:[MTLResidencySetDescriptor new] error:&err];
        if (!gQ4 || !gAlloc || !gCB4 || !gCompiler || !gResident) {
            result(@"mtl4_setup", NO, [NSString stringWithFormat:@"%@", err.localizedDescription]);
        } else {
            [gQ4 addResidencySet:gResident];
            spatial(YES);
            temporal(YES);
            interpolate(YES);
            denoise(YES);
            for (NSString* e in @[ @"spatial", @"temporal", @"interpolate", @"denoise" ]) {
                NSString *a = gSums[[e stringByAppendingString:@"_metal3"]], *b = gSums[[e stringByAppendingString:@"_mtl4"]];
                result([e stringByAppendingString:@"_same_bytes"], a && b && [a isEqualToString:b],
                       [NSString stringWithFormat:@"metal3=%@ mtl4=%@", a, b]);
            }
        }
    }
    NSString* summary = [NSString stringWithFormat:@"X86TEST x86metalfx done %@ passed=%d failed=%d", gFail ? @"FAIL" : @"PASS",
                                                   gPass, gFail];
    say(summary);
    write_documents(@"x86test-results.txt", gLog);
    write_documents(@"gamestats.txt", [NSString stringWithFormat:@"MetalFX %@\n%@", summary, gLog]);
}

// ---- on screen ------------------------------------------------------------------------------------------------------

static NSString* const kShow = @"#include <metal_stdlib>\n"
                                "using namespace metal;\n"
                                "struct VO { float4 pos [[position]]; float2 uv; };\n"
                                "vertex VO show_vs(uint vid [[vertex_id]], constant float4& r [[buffer(0)]]) {\n"
                                "  float2 c = float2(float(vid & 1), float(vid >> 1));\n"
                                "  VO o; o.pos = float4(r.x + c.x * r.z, r.y + c.y * r.w, 0, 1); o.uv = float2(c.x, 1 - c.y);\n"
                                "  return o; }\n"
                                "fragment float4 show_fs(VO i [[stage_in]], texture2d<float> t [[texture(0)]]) {\n"
                                "  constexpr sampler s(filter::nearest, address::clamp_to_edge);\n"
                                "  return float4(saturate(t.sample(s, i.uv).xyz), 1); }\n";

@interface FXView : UIView
@end
@implementation FXView
+ (Class)layerClass { return [CAMetalLayer class]; }
@end

@interface FXViewController : UIViewController
@end
@implementation FXViewController {
    CADisplayLink* _link;
    id<MTLRenderPipelineState> _pipe;
    id<MTLCommandQueue> _queue;
    BOOL _done;
}
- (void)loadView { self.view = [FXView new]; }
- (void)viewDidLoad
{
    [super viewDidLoad];
    dispatch_async(dispatch_get_global_queue(QOS_CLASS_USER_INITIATED, 0), ^{
        run_all();
        dispatch_async(dispatch_get_main_queue(), ^{ [self startShowing]; });
    });
}
- (void)startShowing
{
    if (!gDev) return;
    CAMetalLayer* l = (CAMetalLayer*)self.view.layer;
    l.device = gDev;
    l.pixelFormat = MTLPixelFormatBGRA8Unorm;
    l.contentsScale = self.view.window.screen.scale ?: 1;
    NSError* err = nil;
    id<MTLLibrary> lib = [gDev newLibraryWithSource:kShow options:nil error:&err];
    MTLRenderPipelineDescriptor* d = [MTLRenderPipelineDescriptor new];
    d.vertexFunction = [lib newFunctionWithName:@"show_vs"];
    d.fragmentFunction = [lib newFunctionWithName:@"show_fs"];
    d.colorAttachments[0].pixelFormat = MTLPixelFormatBGRA8Unorm;
    _pipe = d.vertexFunction ? [gDev newRenderPipelineStateWithDescriptor:d error:&err] : nil;
    if (!_pipe) say([NSString stringWithFormat:@"x86metalfx: no display pipeline: %@", err.localizedDescription]);
    _queue = [gDev newCommandQueue];
    _link = [CADisplayLink displayLinkWithTarget:self selector:@selector(frame)];
    [_link addToRunLoop:NSRunLoop.mainRunLoop forMode:NSRunLoopCommonModes];
}
- (void)viewDidLayoutSubviews
{
    [super viewDidLayoutSubviews];
    CAMetalLayer* l = (CAMetalLayer*)self.view.layer;
    CGFloat s = self.view.window.screen.scale ?: 1;
    l.drawableSize = CGSizeMake(self.view.bounds.size.width * s, self.view.bounds.size.height * s);
}
- (void)frame
{
    CAMetalLayer* l = (CAMetalLayer*)self.view.layer;
    id<CAMetalDrawable> dr = [l nextDrawable];
    if (!dr) return;
    MTLRenderPassDescriptor* rp = [MTLRenderPassDescriptor renderPassDescriptor];
    rp.colorAttachments[0].texture = dr.texture;
    rp.colorAttachments[0].loadAction = MTLLoadActionClear;
    rp.colorAttachments[0].storeAction = MTLStoreActionStore;
    rp.colorAttachments[0].clearColor = gFail ? MTLClearColorMake(0.6, 0.05, 0.05, 1) : MTLClearColorMake(0.05, 0.45, 0.1, 1);
    id<MTLCommandBuffer> cb = [_queue commandBuffer];
    id<MTLRenderCommandEncoder> e = [cb renderCommandEncoderWithDescriptor:rp];
    if (_pipe) {
        [e setRenderPipelineState:_pipe];
        // two columns (Metal 3, Metal 4), four rows (spatial, temporal, interpolate, denoise); square tiles
        float aspect = (float)(dr.texture.width / (double)dr.texture.height);
        float tw = 0.8f, th = tw * aspect;   // NDC size of a tile: square on screen
        if (th > 0.42f) { th = 0.42f; tw = th / aspect; }
        for (NSUInteger i = 0; i < gShown.count; i++) {
            NSUInteger col = i / 4, row = i % 4;
            float r[4] = {-0.9f + col * (tw + 0.1f), 0.95f - (row + 1) * (th + 0.04f), tw, th};
            [e setVertexBytes:r length:sizeof r atIndex:0];
            [e setFragmentTexture:gShown[i] atIndex:0];
            [e drawPrimitives:MTLPrimitiveTypeTriangleStrip vertexStart:0 vertexCount:4];
        }
    }
    [e endEncoding];
    [cb presentDrawable:dr];
    [cb commit];
}
@end

@interface FXSceneDelegate : UIResponder <UIWindowSceneDelegate>
@property (strong, nonatomic) UIWindow* window;
@end
@implementation FXSceneDelegate
- (void)scene:(UIScene*)scene willConnectToSession:(UISceneSession*)session options:(UISceneConnectionOptions*)options
{
    self.window = [[UIWindow alloc] initWithWindowScene:(UIWindowScene*)scene];
    self.window.rootViewController = [FXViewController new];
    [self.window makeKeyAndVisible];
}
@end

@interface FXAppDelegate : UIResponder <UIApplicationDelegate>
@end
@implementation FXAppDelegate
- (BOOL)application:(UIApplication*)app didFinishLaunchingWithOptions:(NSDictionary*)options { return YES; }
- (UISceneConfiguration*)application:(UIApplication*)app
    configurationForConnectingSceneSession:(UISceneSession*)session
                                   options:(UISceneConnectionOptions*)options
{
    UISceneConfiguration* c = [[UISceneConfiguration alloc] initWithName:@"Default" sessionRole:session.role];
    c.delegateClass = [FXSceneDelegate class];
    return c;
}
@end

int main(int argc, char* argv[])
{
    @autoreleasepool {
        return UIApplicationMain(argc, argv, nil, NSStringFromClass([FXAppDelegate class]));
    }
}
