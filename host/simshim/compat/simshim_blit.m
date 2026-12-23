// x86Sim: what a blit encoder must refuse: the simulator's own helper kernels, by name instead of an abort, and memoryless
// textures (tests/metal/native/test_simshim_blit.py).
//
// The helper kernels
//
// MTLSimDriver (iOS 27.3) keeps PVRTC, EAC, ETC2, ASTC and extended range (XR10) textures decompressed
// (+[MTLSimTexture getDecompressedFormat:]). -[MTLSimBlitCommandEncoder copyFromBuffer:sourceOffset:sourceBytesPerRow:
// sourceBytesPerImage:sourceSize:toTexture:destinationSlice:destinationLevel:destinationOrigin:options:] copies an
// app's blocks into such a texture's backing buffer and decodes them with a kernel of MTLSimDriver's own
// default.metallib (bundle com.apple.MTLSimDriver), chosen by the texture's pixel format:
//   pvrtc2 (PVRTC 2 bpp), pvrtc4 (PVRTC 4 bpp), DecodeEAC_R11Unorm, DecodeEAC_R11Snorm, DecodeEAC_RG11Unorm,
//   DecodeEAC_RG11Snorm, DecodeEAC_RGBA8 (and _sRGB), DecodeETC2_RGB8 (and _sRGB), DecodeETC2_RGB8A1 (and _sRGB),
//   DecodeBGRA_XR10 (BGRA10_XR and _sRGB), DecodeBGR_XR10 (BGR10_XR and _sRGB), astc (every other format).
// Each kernel's pipeline is made once per process, in a dispatch_once of that copy's (_block_invoke_2), with
// -newFunctionWithName:constantValues:error: and the texture's device's -newComputePipelineStateWithFunction:error:.
// Either failing fails an assertion ("Error creating kernel" at line 626, "Error creating pipeline state %@ from %@"
// at line 630): where native AGX refuses the kernel, the app got SIGABRT on its first ETC2 upload. No other path
// makes these kernels (replaceRegion: decodes on the CPU).
//
// Here, before MTLSimDriver's copy runs for such a texture, its kernel's pipeline is made the same way, once per
// kernel and process:
// - made: the copy runs, and MTLSimDriver's own make of that kernel in it (the texture's device's
//   -newComputePipelineStateWithFunction:error: with a function of that name, on this thread inside the copy) is
//   handed the same pipeline: nothing is compiled twice, and MTLSimDriver never sees a refusal;
// - refused: one line on stderr, "isim: blit helper <kernel> refused: <reason>" (the reason: the refusal's own
//   text), and the copy is not encoded. Its command buffer completes with MTLCommandBufferStatusError and an NSError
//   of MTLCommandBufferErrorDomain, MTLCommandBufferErrorInternal, whose description is that line's text and whose
//   NSUnderlyingErrorKey is the refusal (CompilerError, as the device gave it). A later copy that needs that kernel
//   fails its command buffer the same way without asking again: a refusal is a property of the kernel.
// The command buffer's error is set where it completes, -[MTLSimCommandBuffer didCompleteWithStartTime:endTime:error:]
// (the _MTLCommandBuffer method MTLSimDriver's reply handler reaches through its queue's
// own completion method); its other work runs as encoded.
// The three are replaced together or not at all, and only where the runtime has what is described here: the copy as
// MTLSimBlitCommandEncoder's own method, the device's and the command buffer's methods (theirs or inherited), the
// texture's decompressedPixelFormat and the encoder's commandBuffer, each of the type encoding written for
// (blit_added). Otherwise a line says so and the runtime keeps its own. Nothing reads an environment switch.
//
// Memoryless textures
//
// Metal allows no blit of one (MTLResource.h: "Blit operations are disallowed"). A device records nothing for the call, a
// copy from or to one or mipmaps of more than one level, runs the command buffer's other work and ends it with
// MTLCommandBufferErrorInvalidResource where nothing else failed (metal2vulkan's probes memoryless_uses.m and
// memoryless_more.m on an Apple M3 Max). mtlvk does the same, but MTLSimDriver tells metalhostd of a Private texture: the
// copy ran, and its command buffer completed. Only the app's side knows, so the call ends here (ml_refused), and with
// errorOptions EncoderExecutionStatus its encoder is the one at fault (simshim_carry.m shim_carry_fault).
#import <Metal/Metal.h>
#include <mach-o/dyld.h>
#include <objc/message.h>
#include <objc/runtime.h>
#include <pthread.h>
#include <stdarg.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#pragma clang diagnostic ignored "-Wunguarded-availability"
#pragma clang diagnostic ignored "-Wunguarded-availability-new"
#pragma clang diagnostic ignored "-Wdeprecated-declarations"

#if __has_feature(objc_arc)
#error "simshim_blit.m is built without ARC (-fno-objc-arc): it hands retained pipelines across method replacements"
#endif

// libsimshim links no Foundation: its classes are looked up at run time (every Metal client has it)
#define CLS(n) ((Class)objc_getClass(#n))

static void bh_say(const char* fmt, ...) __attribute__((format(printf, 1, 2)));
static void bh_say(const char* fmt, ...)
{
	va_list ap;
	va_start(ap, fmt);
	fputs("simshim blit: ", stderr);
	vfprintf(stderr, fmt, ap);
	fputc('\n', stderr);
	va_end(ap);
}

// ---------------------------------------------------------------------------------------------------------------
// MTLSimDriver's helper kernels, by the destination pixel formats it decodes with each (its copy's switch)

enum {
	BH_PVRTC2, BH_PVRTC4, BH_EAC_R11_UNORM, BH_EAC_R11_SNORM, BH_EAC_RG11_UNORM, BH_EAC_RG11_SNORM, BH_EAC_RGBA8,
	BH_ETC2_RGB8, BH_ETC2_RGB8A1, BH_BGRA_XR10, BH_BGR_XR10, BH_ASTC, BH_KERNELS
};
static const char* const bh_names[BH_KERNELS] = {
	[BH_PVRTC2] = "pvrtc2",
	[BH_PVRTC4] = "pvrtc4",
	[BH_EAC_R11_UNORM] = "DecodeEAC_R11Unorm",
	[BH_EAC_R11_SNORM] = "DecodeEAC_R11Snorm",
	[BH_EAC_RG11_UNORM] = "DecodeEAC_RG11Unorm",
	[BH_EAC_RG11_SNORM] = "DecodeEAC_RG11Snorm",
	[BH_EAC_RGBA8] = "DecodeEAC_RGBA8",
	[BH_ETC2_RGB8] = "DecodeETC2_RGB8",
	[BH_ETC2_RGB8A1] = "DecodeETC2_RGB8A1",
	[BH_BGRA_XR10] = "DecodeBGRA_XR10",
	[BH_BGR_XR10] = "DecodeBGR_XR10",
	[BH_ASTC] = "astc",
};

static int bh_kernel(MTLPixelFormat f)
{
	switch (f) {
	case MTLPixelFormatPVRTC_RGB_2BPP: case MTLPixelFormatPVRTC_RGB_2BPP_sRGB:
	case MTLPixelFormatPVRTC_RGBA_2BPP: case MTLPixelFormatPVRTC_RGBA_2BPP_sRGB:
		return BH_PVRTC2;
	case MTLPixelFormatPVRTC_RGB_4BPP: case MTLPixelFormatPVRTC_RGB_4BPP_sRGB:
	case MTLPixelFormatPVRTC_RGBA_4BPP: case MTLPixelFormatPVRTC_RGBA_4BPP_sRGB:
		return BH_PVRTC4;
	case MTLPixelFormatEAC_R11Unorm: return BH_EAC_R11_UNORM;
	case MTLPixelFormatEAC_R11Snorm: return BH_EAC_R11_SNORM;
	case MTLPixelFormatEAC_RG11Unorm: return BH_EAC_RG11_UNORM;
	case MTLPixelFormatEAC_RG11Snorm: return BH_EAC_RG11_SNORM;
	case MTLPixelFormatEAC_RGBA8: case MTLPixelFormatEAC_RGBA8_sRGB: return BH_EAC_RGBA8;
	case MTLPixelFormatETC2_RGB8: case MTLPixelFormatETC2_RGB8_sRGB: return BH_ETC2_RGB8;
	case MTLPixelFormatETC2_RGB8A1: case MTLPixelFormatETC2_RGB8A1_sRGB: return BH_ETC2_RGB8A1;
	case MTLPixelFormatBGRA10_XR: case MTLPixelFormatBGRA10_XR_sRGB: return BH_BGRA_XR10;
	case MTLPixelFormatBGR10_XR: case MTLPixelFormatBGR10_XR_sRGB: return BH_BGR_XR10;
	default: return BH_ASTC;
	}
}

// ---------------------------------------------------------------------------------------------------------------
// Making a kernel's pipeline, once per kernel and process

static pthread_mutex_t bh_lock = PTHREAD_MUTEX_INITIALIZER;
static id bh_library;                  // MTLSimDriver's default.metallib, as its copy makes it
static id bh_made[BH_KERNELS];         // the kernel's pipeline (retained): the one MTLSimDriver's make is handed
static id bh_refused[BH_KERNELS];      // the command buffer error of a refused kernel (retained)
static __thread int bh_copying;        // kernel + 1 while this thread runs MTLSimDriver's copy for that kernel
static char bh_key;                    // the associated object of a command buffer to fail: its error

// The refusal's own text, on one line
static void bh_reason(id err, char* out, size_t cap)
{
	const char* s = err ? [[err localizedDescription] UTF8String] : NULL;
	snprintf(out, cap, "%s", s && *s ? s : "no error given");
	for (char* p = out; *p; p++)
		if (*p == '\n' || *p == '\r') *p = ' ';
}

static void bh_refuse(int k, id err)
{
	char reason[2048], text[2200];
	bh_reason(err, reason, sizeof reason);
	snprintf(text, sizeof text, "isim: blit helper %s refused: %s", bh_names[k], reason);
	fprintf(stderr, "%s\n", text);
	id info = [CLS(NSMutableDictionary) dictionary];
	[info setObject:[CLS(NSString) stringWithUTF8String:text] forKey:@"NSLocalizedDescription"];
	if (err) [info setObject:err forKey:@"NSUnderlyingError"];
	bh_refused[k] = [[CLS(NSError) alloc] initWithDomain:@"MTLCommandBufferErrorDomain" code:MTLCommandBufferErrorInternal
	                                            userInfo:info];
}

// bh_lock held
static void bh_make(id<MTLDevice> dev, int k)
{
	@autoreleasepool {
		NSError* err = nil;
		if (!bh_library) {
			id bundle = [CLS(NSBundle) bundleWithIdentifier:@"com.apple.MTLSimDriver"];
			bh_library = bundle ? [dev newDefaultLibraryWithBundle:bundle error:&err] : nil;
			if (!bh_library) {
				bh_refuse(k, err);
				return;
			}
		}
		MTLFunctionConstantValues* values = [[CLS(MTLFunctionConstantValues) alloc] init];
		id<MTLFunction> fn = [(id<MTLLibrary>)bh_library newFunctionWithName:[CLS(NSString) stringWithUTF8String:bh_names[k]]
		                                                      constantValues:values
		                                                               error:&err];
		[values release];
		id pso = fn ? [dev newComputePipelineStateWithFunction:fn error:&err] : nil;
		[fn release];
		if (pso)
			bh_made[k] = pso;
		else
			bh_refuse(k, err);
	}
}

// nil once kernel k's pipeline is made, else the error its copies fail their command buffer with
static id bh_ready(id<MTLDevice> dev, int k)
{
	pthread_mutex_lock(&bh_lock);
	if (!bh_made[k] && !bh_refused[k]) bh_make(dev, k);
	id refused = bh_refused[k];
	pthread_mutex_unlock(&bh_lock);
	return refused;
}

// ---------------------------------------------------------------------------------------------------------------
// The calls with a texture

static SEL s_decompressed;  // -[MTLSimTexture decompressedPixelFormat]
static SEL s_command_buffer;  // -[_MTLCommandEncoder commandBuffer] (no protocol has it)

void shim_carry_fault(id cb);         // simshim_carry.m
void shim_carry_fault_forget(id cb);  // simshim_carry.m

// Whether a blit of `a` and `b` (either may be nil) ends here, as one of them is memoryless
static BOOL ml_refused(id enc, id<MTLTexture> a, id<MTLTexture> b)
{
	if ([a storageMode] != MTLStorageModeMemoryless && [b storageMode] != MTLStorageModeMemoryless) return NO;
	id cb = ((id (*)(id, SEL))objc_msgSend)(enc, s_command_buffer);
	if (!cb) return NO;
	if (!objc_getAssociatedObject(cb, &bh_key)) {
		id info = [CLS(NSDictionary) dictionaryWithObject:@"Invalid Resource (isim: a blit uses a memoryless texture)"
		                                           forKey:@"NSLocalizedDescription"];
		id err = [CLS(NSError) errorWithDomain:@"MTLCommandBufferErrorDomain" code:MTLCommandBufferErrorInvalidResource userInfo:info];
		objc_setAssociatedObject(cb, &bh_key, err, OBJC_ASSOCIATION_RETAIN);
		shim_carry_fault(cb);
	}
	return YES;
}

static void (*ml_tt_orig)(id, SEL, id, id);
static void ml_tt(id self, SEL _cmd, id a, id b)
{
	if (!ml_refused(self, a, b)) ml_tt_orig(self, _cmd, a, b);
}
static void (*ml_levels_orig)(id, SEL, id, NSUInteger, NSUInteger, id, NSUInteger, NSUInteger, NSUInteger, NSUInteger);
static void ml_levels(id self, SEL _cmd, id a, NSUInteger as, NSUInteger al, id b, NSUInteger bs, NSUInteger bl, NSUInteger slices, NSUInteger levels)
{
	if (!ml_refused(self, a, b)) ml_levels_orig(self, _cmd, a, as, al, b, bs, bl, slices, levels);
}
static void (*ml_region_orig)(id, SEL, id, NSUInteger, NSUInteger, MTLOrigin, MTLSize, id, NSUInteger, NSUInteger, MTLOrigin);
static void ml_region(id self, SEL _cmd, id a, NSUInteger as, NSUInteger al, MTLOrigin ao, MTLSize size, id b, NSUInteger bs, NSUInteger bl, MTLOrigin bo)
{
	if (!ml_refused(self, a, b)) ml_region_orig(self, _cmd, a, as, al, ao, size, b, bs, bl, bo);
}
static void (*ml_region_opt_orig)(id, SEL, id, NSUInteger, NSUInteger, MTLOrigin, MTLSize, id, NSUInteger, NSUInteger, MTLOrigin, MTLBlitOption);
static void ml_region_opt(id self, SEL _cmd, id a, NSUInteger as, NSUInteger al, MTLOrigin ao, MTLSize size, id b, NSUInteger bs, NSUInteger bl,
                          MTLOrigin bo, MTLBlitOption options)
{
	if (!ml_refused(self, a, b)) ml_region_opt_orig(self, _cmd, a, as, al, ao, size, b, bs, bl, bo, options);
}
static void (*ml_to_buffer_orig)(id, SEL, id, NSUInteger, NSUInteger, MTLOrigin, MTLSize, id, NSUInteger, NSUInteger, NSUInteger);
static void ml_to_buffer(id self, SEL _cmd, id a, NSUInteger as, NSUInteger al, MTLOrigin ao, MTLSize size, id b, NSUInteger offset, NSUInteger bpr,
                         NSUInteger bpi)
{
	if (!ml_refused(self, a, nil)) ml_to_buffer_orig(self, _cmd, a, as, al, ao, size, b, offset, bpr, bpi);
}
static void (*ml_to_buffer_opt_orig)(id, SEL, id, NSUInteger, NSUInteger, MTLOrigin, MTLSize, id, NSUInteger, NSUInteger, NSUInteger, MTLBlitOption);
static void ml_to_buffer_opt(id self, SEL _cmd, id a, NSUInteger as, NSUInteger al, MTLOrigin ao, MTLSize size, id b, NSUInteger offset, NSUInteger bpr,
                             NSUInteger bpi, MTLBlitOption options)
{
	if (!ml_refused(self, a, nil)) ml_to_buffer_opt_orig(self, _cmd, a, as, al, ao, size, b, offset, bpr, bpi, options);
}
static void (*ml_from_buffer_orig)(id, SEL, id, NSUInteger, NSUInteger, NSUInteger, MTLSize, id, NSUInteger, NSUInteger, MTLOrigin);
static void ml_from_buffer(id self, SEL _cmd, id a, NSUInteger offset, NSUInteger bpr, NSUInteger bpi, MTLSize size, id b, NSUInteger bs, NSUInteger bl,
                           MTLOrigin bo)
{
	if (!ml_refused(self, b, nil)) ml_from_buffer_orig(self, _cmd, a, offset, bpr, bpi, size, b, bs, bl, bo);
}
static void (*ml_mipmaps_orig)(id, SEL, id);
static void ml_mipmaps(id self, SEL _cmd, id t)
{
	if ([t mipmapLevelCount] < 2 || !ml_refused(self, t, nil)) ml_mipmaps_orig(self, _cmd, t);
}

typedef void (*bh_copy_fn)(id, SEL, id, NSUInteger, NSUInteger, NSUInteger, MTLSize, id, NSUInteger, NSUInteger, MTLOrigin,
                           MTLBlitOption);
static bh_copy_fn bh_copy_orig;
static void bh_copy(id self, SEL _cmd, id buffer, NSUInteger offset, NSUInteger bpr, NSUInteger bpi, MTLSize size,
                    id<MTLTexture> texture, NSUInteger slice, NSUInteger level, MTLOrigin origin, MTLBlitOption options)
{
	if (ml_refused(self, texture, nil)) return;
	int k = -1;
	if (texture && [texture respondsToSelector:s_decompressed]) {
		MTLPixelFormat f = [texture pixelFormat];
		if (f != ((MTLPixelFormat (*)(id, SEL))objc_msgSend)(texture, s_decompressed)) k = bh_kernel(f);
	}
	if (k >= 0) {
		id refused = bh_ready([texture device], k);
		if (refused) {
			// not encoded: its command buffer fails with the refusal (bh_done), the first one it met. A memoryless texture
			// before it is no reason to keep: it is told where nothing else failed.
			id cb = ((id (*)(id, SEL))objc_msgSend)(self, s_command_buffer);
			id before = cb ? objc_getAssociatedObject(cb, &bh_key) : nil;
			if (cb && (!before || [before code] == MTLCommandBufferErrorInvalidResource)) {
				objc_setAssociatedObject(cb, &bh_key, refused, OBJC_ASSOCIATION_RETAIN);
				shim_carry_fault_forget(cb);
			}
			return;
		}
	}
	int outer = bh_copying;
	bh_copying = k + 1;
	bh_copy_orig(self, _cmd, buffer, offset, bpr, bpi, size, texture, slice, level, origin, options);
	bh_copying = outer;
}

// MTLSimDriver's own make of the kernel its copy runs for: the pipeline bh_ready made
static id (*bh_cps_orig)(id, SEL, id, NSError**);
static id bh_cps(id self, SEL _cmd, id<MTLFunction> fn, NSError** error)
{
	int k = bh_copying - 1;
	if (k >= 0 && bh_made[k] && fn) {
		const char* name = [[fn name] UTF8String];
		if (name && strcmp(name, bh_names[k]) == 0) {
			if (error) *error = nil;
			return [bh_made[k] retain];
		}
	}
	return bh_cps_orig(self, _cmd, fn, error);
}

// A command buffer one of whose copies was refused completes with that refusal. A memoryless texture is the reason only
// where nothing else failed.
static void (*bh_done_orig)(id, SEL, uint64_t, uint64_t, id);
static void bh_done(id self, SEL _cmd, uint64_t start, uint64_t end, id error)
{
	id refused = objc_getAssociatedObject(self, &bh_key);
	if (error && [refused code] == MTLCommandBufferErrorInvalidResource) {
		refused = nil;
		shim_carry_fault_forget(self);
	}
	bh_done_orig(self, _cmd, start, end, refused ? refused : error);
}

// ---------------------------------------------------------------------------------------------------------------
// Installation

// A type encoding without frame offsets, const qualifiers or struct names ("v40@0:8Q16Q24@32" -> "v@:QQ@"; MTLSize
// is an anonymous struct in Metal's encodings, a named one in ours)
static void bh_norm(const char* in, char* out, size_t cap)
{
	size_t o = 0;
	for (const char* p = in; *p && o + 1 < cap; p++) {
		if (*p >= '0' && *p <= '9') continue;
		if (*p == 'r' && (p[1] == '^' || p[1] == '*')) continue;
		out[o++] = *p;
		if (*p == '{')
			while (p[1] && p[1] != '=' && p[1] != '}') p++;
	}
	out[o] = 0;
}

// `c`'s method `sel` (its own where `own`), if its types are `want`; else NULL and a line saying why
static Method bh_method(Class c, const char* sel, const char* want, int own)
{
	SEL s = sel_registerName(sel);
	Method m = NULL;
	if (own) {
		unsigned n = 0;
		Method* ms = class_copyMethodList(c, &n);
		for (unsigned i = 0; i < n && !m; i++)
			if (method_getName(ms[i]) == s) m = ms[i];
		free(ms);
	} else {
		m = class_getInstanceMethod(c, s);
	}
	if (!m) {
		bh_say("%s has no -%s%s", class_getName(c), sel, own ? " of its own" : "");
		return NULL;
	}
	char got[256];
	bh_norm(method_getTypeEncoding(m), got, sizeof got);
	if (strcmp(got, want) != 0) {
		bh_say("-[%s %s] is %s, not the %s this was written for", class_getName(c), sel, method_getTypeEncoding(m), want);
		return NULL;
	}
	return m;
}

// `imp` in place of `c`'s method `sel` (added to `c` when it inherits it); `*orig` the method it replaces
static void put(Class c, const char* sel, IMP imp, IMP* orig)
{
	Method m = class_getInstanceMethod(c, sel_registerName(sel));
	*orig = method_getImplementation(m);
	if (!class_addMethod(c, method_getName(m), imp, method_getTypeEncoding(m))) method_setImplementation(m, imp);
}

static const char k_copy[] = "copyFromBuffer:sourceOffset:sourceBytesPerRow:sourceBytesPerImage:sourceSize:toTexture:"
                             "destinationSlice:destinationLevel:destinationOrigin:options:";

// The other calls with a texture. Each is replaced alone, where the class has it with these types.
#define REGION_SEL "copyFromTexture:sourceSlice:sourceLevel:sourceOrigin:sourceSize:"
#define REGION "v@:@QQ{=QQQ}{=QQQ}@"
static const struct {
	const char *sel, *types;
	IMP imp;
	IMP* orig;
} ml_calls[] = {
	{ "copyFromTexture:toTexture:", "v@:@@", (IMP)ml_tt, (IMP*)&ml_tt_orig },
	{ "copyFromTexture:sourceSlice:sourceLevel:toTexture:destinationSlice:destinationLevel:sliceCount:levelCount:", "v@:@QQ@QQQQ",
	  (IMP)ml_levels, (IMP*)&ml_levels_orig },
	{ REGION_SEL "toTexture:destinationSlice:destinationLevel:destinationOrigin:", REGION "QQ{=QQQ}", (IMP)ml_region, (IMP*)&ml_region_orig },
	{ REGION_SEL "toTexture:destinationSlice:destinationLevel:destinationOrigin:options:", REGION "QQ{=QQQ}Q",
	  (IMP)ml_region_opt, (IMP*)&ml_region_opt_orig },
	{ REGION_SEL "toBuffer:destinationOffset:destinationBytesPerRow:destinationBytesPerImage:", REGION "QQQ",
	  (IMP)ml_to_buffer, (IMP*)&ml_to_buffer_orig },
	{ REGION_SEL "toBuffer:destinationOffset:destinationBytesPerRow:destinationBytesPerImage:options:", REGION "QQQQ",
	  (IMP)ml_to_buffer_opt, (IMP*)&ml_to_buffer_opt_orig },
	{ "copyFromBuffer:sourceOffset:sourceBytesPerRow:sourceBytesPerImage:sourceSize:toTexture:destinationSlice:destinationLevel:"
	  "destinationOrigin:", "v@:@QQQ{=QQQ}@QQ{=QQQ}", (IMP)ml_from_buffer, (IMP*)&ml_from_buffer_orig },
	{ "generateMipmapsForTexture:", "v@:@", (IMP)ml_mipmaps, (IMP*)&ml_mipmaps_orig },
};
static void ml_install(Class enc)
{
	for (size_t i = 0; i < sizeof ml_calls / sizeof *ml_calls; i++)
		if (bh_method(enc, ml_calls[i].sel, ml_calls[i].types, 0)) put(enc, ml_calls[i].sel, ml_calls[i].imp, ml_calls[i].orig);
}

// Called for every image dyld adds, and again by shim_blit_load after each dlopen (simshim.c): dyld calls a dlopen's
// add-image callbacks before the image's classes are registered, and Metal dlopens MTLSimDriver when the first device
// is made (tests/metal/native/test_simshim_hooks.py)
static void blit_added(const struct mach_header* mh, intptr_t slide)
{
	static int done;
	(void)mh, (void)slide;
	if (__atomic_load_n(&done, __ATOMIC_ACQUIRE)) return;
	Class enc = objc_getClass("MTLSimBlitCommandEncoder"), dev = objc_getClass("MTLSimDevice"),
	      cb = objc_getClass("MTLSimCommandBuffer"), tex = objc_getClass("MTLSimTexture");
	if (!enc || !dev || !cb || !tex) return;
	if (__atomic_exchange_n(&done, 1, __ATOMIC_ACQ_REL)) return;
	s_decompressed = sel_registerName("decompressedPixelFormat");
	s_command_buffer = sel_registerName("commandBuffer");
	Method copy = bh_method(enc, k_copy, "v@:@QQQ{=QQQ}@QQ{=QQQ}Q", 1);
	Method cps = bh_method(dev, "newComputePipelineStateWithFunction:error:", "@@:@^@", 0);
	Method done_m = bh_method(cb, "didCompleteWithStartTime:endTime:error:", "v@:QQ@", 0);
	Method dpf = bh_method(tex, "decompressedPixelFormat", "Q@:", 0);
	Method ecb = bh_method(enc, "commandBuffer", "@@:", 0);
	if (!copy || !cps || !done_m || !dpf || !ecb) {
		bh_say("blit helper refusals are not installed: a refused helper kernel stays MTLSimDriver's assertion");
		return;
	}
	put(dev, "newComputePipelineStateWithFunction:error:", (IMP)bh_cps, (IMP*)&bh_cps_orig);
	put(cb, "didCompleteWithStartTime:endTime:error:", (IMP)bh_done, (IMP*)&bh_done_orig);
	bh_copy_orig = (bh_copy_fn)method_getImplementation(copy);
	method_setImplementation(copy, (IMP)bh_copy);
	ml_install(enc);
}

// after each dlopen (simshim.c shim_metal_dlopen): MTLSimDriver's classes are registered by then
__attribute__((visibility("hidden"))) void shim_blit_load(void)
{
	blit_added(NULL, 0);
}

__attribute__((constructor)) static void shim_blit_setup(void)
{
	_dyld_register_func_for_add_image(blit_added);
}
