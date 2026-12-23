// A test's library for metalhostd (DYLD_INSERT_LIBRARIES): its device throws when it is to make a render pipeline whose
// fragment function is called `thrown`. touchlat -stress thrown asks for one: METAL.md's "fatalError" reply must come,
// and metalhostd must go on.
#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#import <objc/runtime.h>

static id<MTLRenderPipelineState> (*made)(id, SEL, MTLRenderPipelineDescriptor*, MTLPipelineOption, void*, NSError**);

static id<MTLRenderPipelineState> throwing(id self, SEL how, MTLRenderPipelineDescriptor* d, MTLPipelineOption options, void* reflection, NSError** error)
	__attribute__((ns_returns_retained)) {
	if ([d.fragmentFunction.name isEqual:@"thrown"]) [NSException raise:@"TouchlatTest" format:@"thrown by throws.m"];
	return made(self, how, d, options, reflection, error);
}

__attribute__((constructor)) static void put(void) {
	Class device = objc_getClass("VKMTLDevice");
	Method m = device ? class_getInstanceMethod(device, @selector(newRenderPipelineStateWithDescriptor:options:reflection:error:)) : NULL;
	fprintf(stderr, "throws: %s\n", m ? "in place" : "no VKMTLDevice");
	if (m) made = (void*)method_setImplementation(m, (IMP)throwing);
}
