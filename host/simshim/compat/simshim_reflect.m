// x86Sim: the shader reflection Metal has and the simulator's client does not hand out.
//
// Metal itself makes the reflection of vertex, fragment, mesh and compute pipelines in the app's process, from what the
// simulator's shader compiler says of each function: MTLRenderPipelineReflection and MTLComputePipelineReflection need
// nothing of metalhostd. What is left out, and is here:
// - a tile render pipeline's (simshim_tile.m makes the state without Metal's own pipeline flow): the compiler is asked
//   for the tile function's reflection as -[MTLFunction newArgumentEncoderWithBufferIndex:reflection:] asks for a
//   function's, and Metal's own initializer for tile pipelines reads it;
// - a pipeline state's own -reflection (iOS 26): nil for a pipeline from an MTLDevice, as Apple documents it, and for
//   one from an MTL4Compiler what its descriptor's options.shaderReflection asks for. Metal's states only have the
//   getter, so the object is kept beside the state (simshim_mtl4.m gives it: shim_state_keep_reflection);
// - -[MTLLibrary reflectionForFunctionWithName:] (iOS 26), which this runtime's library class does not have: an app
//   that called it died on an unrecognized selector. Metal's own reader of the reflection a library file holds for each
//   function makes the object. nil, as documented, for a name the library does not have and for a library built
//   without reflection (a deployment target before iOS 16);
// - the alignment of a buffer in the constant address space. Metal's readers give the shader's or the device's smallest
//   offset alignment, whichever is larger. The simulator's device says 256, as a Mac with an Intel GPU does, where an
//   Apple GPU has 4 (Metal feature set tables): an app that lays out its buffers by the reflection got other sizes than on
//   an iPhone. metal2vulkan takes a buffer at every multiple of its argument's own alignment (docs/API.md there), so the
//   device says 4. Nothing else in Metal's framework asks for it.
// The last three only in a user-installed app (simshim_userapp.h): Apple's client processes keep the runtime's classes.
#import <Metal/Metal.h>
#include <dispatch/dispatch.h>
#include <mach-o/dyld.h>
#include <objc/message.h>
#include <objc/runtime.h>
#include <stdarg.h>
#include <stdbool.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include "simshim_reflect.h"
#include "simshim_userapp.h"

#pragma clang diagnostic ignored "-Wunguarded-availability"
#pragma clang diagnostic ignored "-Wunguarded-availability-new"
#pragma clang diagnostic ignored "-Wdeprecated-declarations"
#pragma clang diagnostic ignored "-Wobjc-method-access"

#if __has_feature(objc_arc)
#error "simshim_reflect.m is built without ARC (-fno-objc-arc)"
#endif

static int rf_on;

static void rf_say(const char* fmt, ...) __attribute__((format(printf, 1, 2)));
static void rf_say(const char* fmt, ...)
{
	va_list ap;
	va_start(ap, fmt);
	fputs("simshim reflection: ", stderr);
	vfprintf(stderr, fmt, ap);
	fputc('\n', stderr);
	va_end(ap);
}

// ---------------------------------------------------------------------------------------------------------------
// Tile render pipelines

__attribute__((visibility("hidden"))) id shim_tile_reflection(id dev, id function, NSUInteger options)
{
	if (!shim_reflection_asked(options) || !function) return nil;
	static int said;
	Class c = objc_getClass("MTLRenderPipelineReflectionInternal");
	SEL init = sel_registerName("initWithTileData:functionType:device:options:flags:");
	SEL ask = sel_registerName("reflectionWithFunction:options:sync:completionHandler:");
	SEL comp = sel_registerName("compiler");
	id compiler = [dev respondsToSelector:comp] ? ((id(*)(id, SEL))objc_msgSend)(dev, comp) : nil;
	MTLFunctionType type = [(id<MTLFunction>)function functionType];
	const char* why = NULL;
	if (!c || !class_getInstanceMethod(c, init) || ![compiler respondsToSelector:ask])
		why = "this runtime's Metal has no reader of it";
	else if (type != MTLFunctionTypeKernel && type != MTLFunctionTypeFragment)  // Metal's reader aborts on any other
		why = "the tile function is neither a kernel nor a fragment function";
	__block dispatch_data_t data = NULL;
	if (!why) {
		// answered before it returns (sync)
		((void (*)(id, SEL, id, NSUInteger, BOOL, void (^)(id, dispatch_data_t)))objc_msgSend)(compiler, ask, function, options, YES,
			^(id program, dispatch_data_t d) {
				(void)program;
				if (d) dispatch_retain(d);
				data = d;
			});
		if (!data) why = "the shader compiler gave none";
	}
	if (why) {
		if (__atomic_fetch_add(&said, 1, __ATOMIC_RELAXED) < 8)
			rf_say("no reflection of tile function %s: %s", [[(id<MTLFunction>)function name] UTF8String], why);
		return nil;
	}
	id r = ((id(*)(id, SEL, dispatch_data_t, NSUInteger, id, NSUInteger, NSUInteger))objc_msgSend)([c alloc], init, data, type, dev,
		options, 0);
	dispatch_release(data);
	return [r autorelease];
}

// ---------------------------------------------------------------------------------------------------------------
// -[MTLRenderPipelineState reflection], -[MTLComputePipelineState reflection]

static const void* k_reflection = &k_reflection;
static id (*rps_was)(id, SEL);
static id (*cps_was)(id, SEL);

__attribute__((visibility("hidden"))) void shim_state_keep_reflection(id state, id reflection)
{
	if (state && reflection) objc_setAssociatedObject(state, k_reflection, reflection, OBJC_ASSOCIATION_RETAIN);
}

static id rps_reflection(id self, SEL _cmd)
{
	id r = objc_getAssociatedObject(self, k_reflection);
	return r ?: rps_was ? rps_was(self, _cmd) : nil;
}

static id cps_reflection(id self, SEL _cmd)
{
	id r = objc_getAssociatedObject(self, k_reflection);
	return r ?: cps_was ? cps_was(self, _cmd) : nil;
}

// ---------------------------------------------------------------------------------------------------------------
// -[MTLLibrary reflectionForFunctionWithName:]

static id lib_reflection(id self, SEL _cmd, NSString* name)
{
	(void)_cmd;
	Class c = objc_getClass("MTLFunctionReflectionInternal");
	SEL init = sel_registerName("initWithDevice:libReflectionData:functionType:");
	SEL data = sel_registerName("reflectionData");
	// the lookup under -newFunctionWithName:, without its assertion on functions no app can make by name
	SEL find = sel_registerName("newFunctionWithNameInternal:");
	if (!name || !c || !class_getInstanceMethod(c, init)) return nil;
	if (![self respondsToSelector:find]) find = @selector(newFunctionWithName:);
	id f = ((id(*)(id, SEL, NSString*))objc_msgSend)(self, find, name);  // +1
	dispatch_data_t d = [f respondsToSelector:data] ? ((dispatch_data_t(*)(id, SEL))objc_msgSend)(f, data) : NULL;
	id r = nil;
	if (d)
		r = ((id(*)(id, SEL, id, dispatch_data_t, NSUInteger))objc_msgSend)([c alloc], init, [(id<MTLLibrary>)self device], d,
			[(id<MTLFunction>)f functionType]);
	[f release];
	return [r autorelease];
}

static NSUInteger dev_constant_alignment(id self, SEL _cmd)
{
	(void)self, (void)_cmd;
	return 4;
}

// ---------------------------------------------------------------------------------------------------------------
// Setup: once Metal's library class and MTLSimDriver's device and pipeline states are there

static void rf_added(const struct mach_header* mh, intptr_t slide)
{
	static int done;
	(void)mh, (void)slide;
	if (__atomic_load_n(&done, __ATOMIC_ACQUIRE)) return;
	Class rps = objc_getClass("MTLSimRenderPipelineState"), cps = objc_getClass("MTLSimComputePipelineState"),
	      lib = objc_getClass("_MTLLibrary"), dev = objc_getClass("MTLSimDevice");
	if (!rps || !cps || !lib || !dev) return;
	if (__atomic_exchange_n(&done, 1, __ATOMIC_ACQ_REL)) return;
	SEL s = sel_registerName("reflection");
	Method r = class_getInstanceMethod(rps, s), q = class_getInstanceMethod(cps, s);
	if (r) rps_was = (id(*)(id, SEL))method_getImplementation(r);
	if (q) cps_was = (id(*)(id, SEL))method_getImplementation(q);
	// the driver's classes inherit Metal's getter: theirs goes in front of it
	class_addMethod(objc_getClass("MTLSimRenderPipelineState"), sel_registerName("reflection"), (IMP)rps_reflection, "@16@0:8");
	class_addMethod(objc_getClass("MTLSimComputePipelineState"), sel_registerName("reflection"), (IMP)cps_reflection, "@16@0:8");
	class_addMethod(objc_getClass("_MTLLibrary"), sel_registerName("reflectionForFunctionWithName:"), (IMP)lib_reflection, "@24@0:8@16");
	// the driver's device inherits it in this runtime; one of its own would be replaced
	if (class_getInstanceMethod(dev, sel_registerName("minConstantBufferAlignmentBytes")))
		class_replaceMethod(objc_getClass("MTLSimDevice"), sel_registerName("minConstantBufferAlignmentBytes"), (IMP)dev_constant_alignment, "Q16@0:8");
	else
		rf_say("no -[MTLSimDevice minConstantBufferAlignmentBytes]: a constant buffer's alignment may be 256, not an iPhone's");
}

// whether this process installs them (simshim.c shim_hooks_report)
__attribute__((visibility("hidden"))) bool shim_reflect_on(void)
{
	return rf_on;
}

// after each dlopen (simshim.c shim_metal_dlopen): MTLSimDriver's classes are registered by then
__attribute__((visibility("hidden"))) void shim_reflect_load(void)
{
	if (rf_on) rf_added(NULL, 0);
}

__attribute__((constructor)) static void shim_reflect_setup(void)
{
	char exe[1024];
	uint32_t n = sizeof exe;
	const char* data = getenv("SIMULATOR_SHARED_RESOURCES_DIRECTORY");
	if (!data || !*data) data = getenv("IPHONE_SHARED_RESOURCES_DIRECTORY");
	if (_NSGetExecutablePath(exe, &n) != 0 || !shim_user_app(exe, data)) return;
	rf_on = 1;
	_dyld_register_func_for_add_image(rf_added);
}
