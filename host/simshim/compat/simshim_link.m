// x86Sim: linked functions, function handles and visible function tables for simulator clients (Metal 3 and the
// pipelines simshim_mtl4.m makes for Metal 4).
//
// The simulator runtime carries none of them: MetalSerializer serializes no MTLLinkedFunctions (Apple's pipeline
// descriptor deserializer sets none), MTLSimDevice answers nil for visible function tables and "not supported in the
// simulator" for function handles, and MTLSimComputePipelineState / MTLSimRenderPipelineState have neither.
//
// - Linked functions: -[MTLSimDevice serializeComputePipelineDescriptor:] / serializeRenderPipelineDescriptor: (the
//   descriptor a new pipeline sends to metalhostd) serialize a copy whose label carries every list of the
//   descriptor's MTLLinkedFunctions as function references (a linked function is first sent to metalhostd as a
//   function variant of its library: "Linked functions as simulator functions"), and a token naming the pipeline;
//   metalhostd takes them out again (host/metalhostd/vkmtl.m vk_link_take; the tag's grammar is there) and sends them
//   whole to mtlvk (VKMTL_CPS_LINK / VKMTL_RPS_LINK). The app's label is untouched everywhere it can see it.
// - Function handles are client objects of the pipeline state: the index of their function among what its tables
//   hold (linkedFunctions.functions, then binaryFunctions; render: fragment only, as the native path links). A
//   pipeline-independent handle (-[MTLDevice functionHandleWithFunction:] / functionHandleWithBinaryFunction:) names
//   its function instead, and a table finds it among what the table's own pipeline state holds.
// - A visible function table lives in the client. Binding it (setVisibleFunctionTable:atBufferIndex:,
//   setFragmentVisibleFunctionTable:atBufferIndex:, and an MTL4 argument table's setResource: of its gpuResourceID)
//   sends setBytes / setFragmentBytes of an x86sim_vft record at that index: magic, the table's token, the pipeline's
//   token, the stage, the entry count, a version, and each entry (an index into what the pipeline's tables hold, -1
//   for nil). metalhostd turns it into mtlvk's table (VKMTL_VFT_NEW / _SET, C_CS_VFT / C_RE_VFT; vkmtl.m vk_vft_bind),
//   so the entries are those at the bind.
// What is not carried is refused by name on stderr ("simshim link: refused: ..."), never dropped: a table on another
// stage, a table in an argument buffer, a handle's gpuResourceID (GPU-written tables), more entries than one setBytes
// holds. useResource(s) of a table declares nothing: mtlvk binds the table's words with it.
// Only in a user-installed app (simshim_userapp.h), as simshim_respond.c's answers: Apple's client processes
// (SpringBoard, backboardd, the daemons and the apps the runtime ships under /Applications: profile 1, function
// pointers NO) keep MTLSimDriver's and MetalSerializer's own methods, which carry no linked functions, so the host
// makes Core Animation's effect and glass pipelines without them, as Apple's simulator does. Installed in every
// process, it sent those pipelines' fragment linked functions by references that name no host function, metalhostd
// refused each pipeline (in its own log only), and Home's app icons lost their foreground layers in both modes on
// every chip (int-3.5 cand3; mtlprobe checks a launchd job keeps MTLSimDriver's methods).
#import <Metal/Metal.h>
#include <CoreFoundation/CoreFoundation.h>
#include <mach-o/dyld.h>
#include "simshim_userapp.h"
#include <objc/message.h>
#include <objc/runtime.h>
#include <pthread.h>
#include <stdarg.h>
#include <stdatomic.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>
#include "simshim_mtl4_archive.h"

#pragma clang diagnostic ignored "-Wprotocol"
#pragma clang diagnostic ignored "-Wunguarded-availability"
#pragma clang diagnostic ignored "-Wunguarded-availability-new"
#pragma clang diagnostic ignored "-Wobjc-property-implementation"
#pragma clang diagnostic ignored "-Wincomplete-implementation"
#pragma clang diagnostic ignored "-Wdeprecated-declarations"

// libsimshim links no Foundation: its classes are looked up at run time
#define CLS(n) ((Class)objc_getClass(#n))

static int lk_on, lk_log, lk_ready;

static void lk_say(const char* fmt, ...) __attribute__((format(printf, 1, 2)));
static void lk_say(const char* fmt, ...)
{
	va_list ap;
	va_start(ap, fmt);
	fputs("simshim link: ", stderr);
	vfprintf(stderr, fmt, ap);
	fputc('\n', stderr);
	va_end(ap);
}

// A token no other client process gives: pid, then a counter
static uint64_t lk_new_token(void)
{
	static _Atomic uint32_t next;
	return ((uint64_t)(uint32_t)getpid() << 32) | (uint64_t)(atomic_fetch_add(&next, 1) + 1);
}

// ---------------------------------------------------------------------------------------------------------------
// The tag (vkmtl.m VK_LINK_TAG and its grammar)

#define LK_TAG "\x1bx86sim-link1;"

typedef struct {
	char* p;
	size_t n, cap;
} sbuf;

static void sb_put(sbuf* b, const char* fmt, ...) __attribute__((format(printf, 2, 3)));
static void sb_put(sbuf* b, const char* fmt, ...)
{
	va_list ap;
	va_start(ap, fmt);
	int k = vsnprintf(NULL, 0, fmt, ap);
	va_end(ap);
	if (k < 0) return;
	if (b->n + (size_t)k + 1 > b->cap) {
		b->cap = (b->n + (size_t)k + 1) * 2 + 64;
		b->p = realloc(b->p, b->cap);
	}
	va_start(ap, fmt);
	vsnprintf(b->p + b->n, (size_t)k + 1, fmt, ap);
	va_end(ap);
	b->n += (size_t)k;
}

static BOOL lk_any(MTLLinkedFunctions* lf)
{
	return lf && ([[lf functions] count] || [[lf privateFunctions] count] || [[lf binaryFunctions] count] ||
	              [[lf groups] count]);
}

// ---------------------------------------------------------------------------------------------------------------
// Linked functions as simulator functions
//
// metalhostd knows a function by a reference. A pipeline's stage functions get theirs as Metal builds the pipeline:
// Metal compiles each, and MTLSimDevice's newFunctionVariantWithCompilerOutput:functionType: sends the compiled
// metallib with a new reference (MetalSerializer newFunctionWithIR:); the host's deserializer makes a library of the
// metallib, registers its first function under that reference (_MTLDeserializer newFunctionWithSerializedMetallib:
// ...), and the client's MTLSimFunction holds it. A linked function gets none: it is its library's own function (an
// _MTLFunction, whose functionRef is always 0), and Metal compiles no linked functions in the simulator. So the first
// time a pipeline links one, lk_ref sends it the same way: its library's metallib, made to list only that function
// (m4_metallib_one: the host's deserializer makes a function only of a metallib that lists one), as a variant of its
// function type, and metalhostd's mtlvk builds it as it does any function. The variant stays with the app's function:
// one send each, and the host lets the reference go when the function goes.
// Refused by name (on stderr, and "x" in the tag, which metalhostd refuses): a function with function constants (its
// library holds the bitcode without their values), and one whose library cannot be read or does not list it.

static const void* k_lk_variant = &k_lk_variant;  // app function -> the MTLSimFunctionVariant sent for it
static pthread_mutex_t lk_send_mu = PTHREAD_MUTEX_INITIALIZER;

// The metallib of the library `f` came from: what -[_MTLLibrary libraryDataContents] gives for the MTLLibraryData the
// function shares with it (-[_MTLFunction libraryData]); the library object itself is not reachable from the function.
// That method reads nothing of its object but _libraryData (iOS 27.3: the ivar, then a call through the
// MTLLibraryData), so it runs here on a zeroed stand-in holding only that pointer. nil: other runtime classes.
static id lk_library_metallib(id f)
{
	Class lc = CLS(_MTLLibrary);
	SEL sc = sel_registerName("libraryDataContents"), sd = sel_registerName("libraryData");
	Ivar iv = lc ? class_getInstanceVariable(lc, "_libraryData") : NULL;
	if (!iv || !class_respondsToSelector(lc, sc) || ![f respondsToSelector:sd]) return nil;
	void* ld = ((void* (*)(id, SEL))objc_msgSend)(f, sd);
	size_t size = class_getInstanceSize(lc);
	ptrdiff_t off = ivar_getOffset(iv);
	if (!ld || off < (ptrdiff_t)sizeof(void*) || (size_t)off + sizeof ld > size) return nil;
	char* standin = calloc(1, size);
	if (!standin) return nil;
	memcpy(standin + off, &ld, sizeof ld);
	id data = ((id (*)(void*, SEL))class_getMethodImplementation(lc, sc))(standin, sc);
	free(standin);
	return data;
}

// The bytes of `data` (an NSData or a dispatch_data); *keep holds what keeps them
static const uint8_t* lk_bytes(id data, size_t* len, id* keep)
{
	*len = 0;
	*keep = data;
	if (!data) return NULL;
	if ([data respondsToSelector:@selector(bytes)]) {
		*len = [(NSData*)data length];
		return [(NSData*)data bytes];
	}
	const void* p = NULL;
	*keep = dispatch_data_create_map((dispatch_data_t)data, &p, len);
	return p;
}

// Sends `f` to metalhostd as a function variant (above): the MTLSimFunctionVariant, or nil and `why`
static id lk_send(id<MTLFunction> f, char* why, size_t wn)
{
	if ([[f functionConstantsDictionary] count]) {
		snprintf(why, wn, "it has function constants (its library holds the bitcode without their values)");
		return nil;
	}
	id dev = [f device];
	SEL sv = sel_registerName("newFunctionVariantWithCompilerOutput:functionType:");
	if (![dev respondsToSelector:sv]) {
		snprintf(why, wn, "its device (%s) sends no function variants", dev ? class_getName([dev class]) : "none");
		return nil;
	}
	id keep = nil;
	size_t len = 0;
	const uint8_t* bytes = lk_bytes(lk_library_metallib(f), &len, &keep);
	if (!bytes) {
		snprintf(why, wn, "its library's metallib cannot be read");
		return nil;
	}
	long index = -1;
	char err[160];
	uint8_t* one = m4_metallib_one(bytes, len, [[f name] UTF8String] ?: "", &index, err, sizeof err);
	if (!one) {
		snprintf(why, wn, "%s", err);
		return nil;
	}
	dispatch_data_t out = dispatch_data_create(one, len, NULL, DISPATCH_DATA_DESTRUCTOR_FREE);
	id v = ((id __attribute__((ns_returns_retained)) (*)(id, SEL, dispatch_data_t, NSUInteger))objc_msgSend)(
		dev, sv, out, (NSUInteger)[f functionType]);
	if (!v) snprintf(why, wn, "metalhostd made no function of it");
	else if (lk_log)
		lk_say("linked function %s: sent in its library (%zu bytes) listing it alone (it was function %ld)",
		       [[f name] UTF8String], len, index);
	return v;
}

// The reference metalhostd knows `f` by: its own (an MTLSimFunction: a pipeline's stage function), else that of the
// variant sent for it. 0 and `why`: none.
static unsigned lk_ref(id f, char* why, size_t wn)
{
	SEL ref = sel_registerName("functionRef");
	if (![f respondsToSelector:ref]) {
		snprintf(why, wn, "a %s is not a Metal function", class_getName([f class]));
		return 0;
	}
	unsigned r = ((unsigned (*)(id, SEL))objc_msgSend)(f, ref);
	if (r) return r;
	pthread_mutex_lock(&lk_send_mu);
	id v = objc_getAssociatedObject(f, k_lk_variant);
	if (!v) {
		v = lk_send(f, why, wn);
		if (v) objc_setAssociatedObject(f, k_lk_variant, v, OBJC_ASSOCIATION_RETAIN);
	}
	pthread_mutex_unlock(&lk_send_mu);
	SEL sf = sel_registerName("function");
	id g = v && [v respondsToSelector:sf] ? ((id (*)(id, SEL))objc_msgSend)(v, sf) : nil;
	r = g && [g respondsToSelector:ref] ? ((unsigned (*)(id, SEL))objc_msgSend)(g, ref) : 0;
	if (v && !r) snprintf(why, wn, "its function variant has no reference");
	return r;
}

// lk_ref for libsimshim's other layers: simshim_tile.m sends a tile render pipeline's tile function by it (Metal
// builds no tile pipeline in the simulator, so the app's tile function is its library's own, with no reference)
__attribute__((visibility("hidden"))) unsigned shim_function_ref(id f, char* why, size_t wn)
{
	return lk_ref(f, why, wn);
}

// "12,13": each function's reference (lk_ref; "x" for one with none: metalhostd refuses it)
static void lk_refs(sbuf* b, NSArray* fs)
{
	NSUInteger n = [fs count];
	for (NSUInteger i = 0; i < n; i++) {
		id f = [fs objectAtIndex:i];
		char why[256] = "";
		unsigned r = lk_ref(f, why, sizeof why);
		if (r) {
			sb_put(b, "%s%u", i ? "," : "", r);
			continue;
		}
		lk_say("refused: linked function %s: %s",
		       [f respondsToSelector:@selector(name)] ? [[(id<MTLFunction>)f name] UTF8String] : "?", why);
		sb_put(b, "%sx", i ? "," : "");
	}
}

static void lk_stage(sbuf* b, char stage, MTLLinkedFunctions* lf)
{
	if (!lk_any(lf)) return;
	NSArray* lists[3] = { [lf functions], [lf privateFunctions], [lf binaryFunctions] };
	const char kinds[3] = { 'F', 'P', 'B' };
	for (int i = 0; i < 3; i++) {
		if (![lists[i] count]) continue;
		sb_put(b, "%c%c=", stage, kinds[i]);
		lk_refs(b, lists[i]);
		sb_put(b, ";");
	}
	NSDictionary* g = [lf groups];
	for (NSString* k in [g allKeys]) {
		sb_put(b, "%cG=", stage);
		for (const unsigned char* c = (const unsigned char*)[k UTF8String]; c && *c; c++) sb_put(b, "%02x", *c);
		sb_put(b, ":");
		lk_refs(b, [g objectForKey:k]);
		sb_put(b, ";");
	}
}

static NSString* lk_tag(uint64_t token, char s1, MTLLinkedFunctions* l1, char s2, MTLLinkedFunctions* l2, NSString* label)
{
	sbuf b = { 0 };
	sb_put(&b, LK_TAG "T=%llx;", (unsigned long long)token);
	lk_stage(&b, s1, l1);
	if (s2) lk_stage(&b, s2, l2);
	if (label) sb_put(&b, "\x1bL%s", [label UTF8String] ?: "");
	else sb_put(&b, "\x1bN");
	NSString* s = (__bridge_transfer NSString*)CFStringCreateWithCString(NULL, b.p, kCFStringEncodingUTF8);
	free(b.p);
	return s;
}

// The token the last tagged serialization on this thread gave (taken by the pipeline creation around it)
static __thread uint64_t lk_tls_token;

static void* (*orig_ser_compute)(id, SEL, id);
static void* hk_ser_compute(id self, SEL _cmd, id d)
{
	MTLLinkedFunctions* lf = [d linkedFunctions];
	if (!lk_any(lf)) return orig_ser_compute(self, _cmd, d);
	uint64_t token = lk_new_token();
	id c = [d copy];
	[c setLabel:lk_tag(token, 'c', lf, 0, nil, [d label])];
	lk_tls_token = token;
	if (lk_log) lk_say("compute pipeline %llx: %lu linked, %lu private, %lu binary functions", (unsigned long long)token,
	                   (unsigned long)[[lf functions] count], (unsigned long)[[lf privateFunctions] count],
	                   (unsigned long)[[lf binaryFunctions] count]);
	return orig_ser_compute(self, _cmd, c);
}

static void* (*orig_ser_render)(id, SEL, id);
static void* hk_ser_render(id self, SEL _cmd, id d)
{
	MTLLinkedFunctions *v = [d vertexLinkedFunctions], *f = [d fragmentLinkedFunctions];
	if (!lk_any(v) && !lk_any(f)) return orig_ser_render(self, _cmd, d);
	uint64_t token = lk_new_token();
	id c = [d copy];
	[c setLabel:lk_tag(token, 'v', v, 'f', f, [d label])];
	lk_tls_token = token;
	return orig_ser_render(self, _cmd, c);
}

// ---------------------------------------------------------------------------------------------------------------
// Pipeline states: their token and what their tables hold

static const void* k_token = &k_token;          // NSNumber
static const void* k_held = &k_held;            // NSArray: functions, then binaryFunctions (render: fragment)
static const void* k_handles = &k_handles;      // NSMutableDictionary: index -> handle
static const void* k_compute_desc = &k_compute_desc;  // its descriptor (newComputePipelineStateWithAdditionalBinaryFunctions:)
static const void* k_render_desc = &k_render_desc;    // its descriptor (newRenderPipelineStateWithAdditionalBinaryFunctions:)

static NSArray* lk_held(MTLLinkedFunctions* lf)
{
	CFMutableArrayRef a = CFArrayCreateMutable(NULL, 0, &kCFTypeArrayCallBacks);
	for (id f in [lf functions]) CFArrayAppendValue(a, (__bridge const void*)f);
	for (id f in [lf binaryFunctions]) CFArrayAppendValue(a, (__bridge const void*)f);
	return (__bridge_transfer NSArray*)a;
}

static id lk_num(uint64_t v)
{
	return (__bridge_transfer id)CFNumberCreate(NULL, kCFNumberSInt64Type, &v);
}

static void lk_adopt(id p, uint64_t token, NSArray* held)
{
	objc_setAssociatedObject(p, k_token, lk_num(token), OBJC_ASSOCIATION_RETAIN);
	objc_setAssociatedObject(p, k_held, held, OBJC_ASSOCIATION_RETAIN);
}

static void* (*orig_new_cps)(id, SEL, id, id, void*);
static void* hk_new_cps(id self, SEL _cmd, id d, id variant, void* msg)
{
	uint64_t outer = lk_tls_token;
	lk_tls_token = 0;
	void* p = orig_new_cps(self, _cmd, d, variant, msg);  // new*: +1, passed on as it came
	uint64_t token = lk_tls_token;
	lk_tls_token = outer;
	if (p && token) {
		lk_adopt((__bridge id)p, token, lk_held([d linkedFunctions]));
		if (lk_log) lk_say("compute pipeline %llx: state %p", (unsigned long long)token, p);
		if ([d supportAddingBinaryFunctions])
			objc_setAssociatedObject((__bridge id)p, k_compute_desc, [d copy], OBJC_ASSOCIATION_RETAIN);
	}
	return p;
}

static void* (*orig_new_rps)(id, SEL, id, id, id, void*);
static void* hk_new_rps(id self, SEL _cmd, id d, id vv, id fv, void* msg)
{
	uint64_t outer = lk_tls_token;
	lk_tls_token = 0;
	void* p = orig_new_rps(self, _cmd, d, vv, fv, msg);
	uint64_t token = lk_tls_token;
	lk_tls_token = outer;
	if (p && token) {
		lk_adopt((__bridge id)p, token, lk_held([d fragmentLinkedFunctions]));
		if ([d supportAddingFragmentBinaryFunctions])
			objc_setAssociatedObject((__bridge id)p, k_render_desc, [d copy], OBJC_ASSOCIATION_RETAIN);
	}
	return p;
}

// ---------------------------------------------------------------------------------------------------------------
// Common base: a method the class does not carry is refused loudly (zero / nil result), never a crash.

@interface X86SimLinkObject : NSObject
@end

@implementation X86SimLinkObject
- (id)methodSignatureForSelector:(SEL)sel
{
	id sig = [super methodSignatureForSelector:sel];
	if (sig) return sig;
	unsigned n = 0;
	Protocol* __unsafe_unretained* ps = class_copyProtocolList([self class], &n);
	const char* types = NULL;
	for (unsigned i = 0; i < n && !types; i++) {
		for (int req = 1; req >= 0 && !types; req--) {
			struct objc_method_description d = protocol_getMethodDescription(ps[i], sel, req, YES);
			if (d.types) types = d.types;
		}
	}
	free(ps);
	return types ? [CLS(NSMethodSignature) signatureWithObjCTypes:types] : nil;
}
- (void)forwardInvocation:(id)inv
{
	lk_say("refused: -[%s %s] is not carried", class_getName([self class]), sel_getName([inv selector]));
	NSUInteger len = [[inv methodSignature] methodReturnLength];
	if (len) {
		void* z = calloc(1, len);
		[inv setReturnValue:z];
		free(z);
	}
}
@end

@interface X86SimFunctionHandle : X86SimLinkObject <MTLFunctionHandle> {
@public
	id<MTLFunction> _function;
	id<MTLDevice> _device;
	uint64_t _pipeline;  // its pipeline state's token; 0: pipeline-independent (it names _function)
	uint32_t _stage;     // 0 compute, 1 fragment
	int32_t _index;      // among what the pipeline's tables hold
}
@end

@implementation X86SimFunctionHandle
- (MTLFunctionType)functionType { return [_function functionType]; }
- (NSString*)name { return [_function name]; }
- (id<MTLDevice>)device { return _device; }
- (MTLResourceID)gpuResourceID
{
	lk_say("refused: gpuResourceID of a function handle (intersection function buffers written on the GPU are not carried)");
	MTLResourceID r = { 0 };
	return r;
}
@end

// Where `f` is among what a pipeline state's tables hold (`held`): the same object, else a function named `name` (or
// `f`'s name); NSNotFound when it holds none.
static NSUInteger lk_find(NSArray* held, id f, NSString* name)
{
	NSUInteger at = f ? [held indexOfObjectIdenticalTo:f] : NSNotFound;
	NSString* want = at == NSNotFound ? (name ?: [f name]) : nil;
	for (NSUInteger i = 0; want && i < [held count]; i++)
		if ([[[held objectAtIndex:i] name] isEqualToString:want]) return i;
	return at;
}

// The handle of `f` (an MTLFunction, or an MTL4 binary function: its x86sim_function) on pipeline state `p`, for
// `stage`; nil when its tables hold no such function.
static id lk_handle(id p, id f, NSString* name, uint32_t stage)
{
	NSArray* held = objc_getAssociatedObject(p, k_held);
	NSNumber* token = objc_getAssociatedObject(p, k_token);
	if (!held || !token) return nil;
	SEL fn = sel_registerName("x86sim_function");
	if (f && [f respondsToSelector:fn]) f = ((id (*)(id, SEL))objc_msgSend)(f, fn);
	NSUInteger at = lk_find(held, f, name);
	if (at == NSNotFound) return nil;
	@synchronized(p) {
		NSMutableDictionary* hs = objc_getAssociatedObject(p, k_handles);
		if (!hs) {
			hs = (__bridge_transfer NSMutableDictionary*)CFDictionaryCreateMutable(NULL, 0, &kCFTypeDictionaryKeyCallBacks,
			                                                                       &kCFTypeDictionaryValueCallBacks);
			objc_setAssociatedObject(p, k_handles, hs, OBJC_ASSOCIATION_RETAIN);
		}
		id key = lk_num(at);
		X86SimFunctionHandle* h = [hs objectForKey:key];
		if (!h) {
			h = [X86SimFunctionHandle new];
			h->_function = [held objectAtIndex:at];
			h->_device = [p device];
			h->_pipeline = [token unsignedLongLongValue];
			h->_stage = stage;
			h->_index = (int32_t)at;
			[hs setObject:h forKey:key];
		}
		return h;
	}
}

static id cps_fh_function(id self, SEL _cmd, id f) { return lk_handle(self, f, nil, 0); }
static id cps_fh_name(id self, SEL _cmd, NSString* n) { return lk_handle(self, nil, n, 0); }
static id cps_fh_binary(id self, SEL _cmd, id f) { return lk_handle(self, f, nil, 0); }

static id lk_render_stage(MTLRenderStages stage, const char* what)
{
	if (stage == MTLRenderStageFragment) return nil;
	lk_say("refused: %s for render stage %lu (only fragment functions link visible functions)", what, (unsigned long)stage);
	return (__bridge id)kCFNull;
}
static id rps_fh_function(id self, SEL _cmd, id f, MTLRenderStages s)
{
	return lk_render_stage(s, "functionHandleWithFunction:stage:") ? nil : lk_handle(self, f, nil, 1);
}
static id rps_fh_name(id self, SEL _cmd, NSString* n, MTLRenderStages s)
{
	return lk_render_stage(s, "functionHandleWithName:stage:") ? nil : lk_handle(self, nil, n, 1);
}
static id rps_fh_binary(id self, SEL _cmd, id f, MTLRenderStages s)
{
	return lk_render_stage(s, "functionHandleWithBinaryFunction:stage:") ? nil : lk_handle(self, f, nil, 1);
}

// A pipeline-independent handle: -[MTLDevice functionHandleWithFunction:] of a function made with
// MTLFunctionOptionPipelineIndependent, or functionHandleWithBinaryFunction: of an MTL4 binary function made with
// MTL4BinaryFunctionOptionPipelineIndependent (simshim_mtl4.m). Metal makes such a function's handle the same for every
// pipeline state that links it. Here the handle names the function, and a table's setFunction:atIndex: finds it among
// what the table's pipeline state holds, as lk_handle does. A new handle each call: one kept with the function would
// keep the function alive through its own handle.
id x86sim_link_device_handle(id dev, id f, const char* what);
id x86sim_link_device_handle(id dev, id f, const char* what)
{
	if (!lk_on) {
		lk_say("refused: -[MTLDevice %s] (linked functions are off in this process)", what);
		return nil;
	}
	if ([f functionType] != MTLFunctionTypeVisible) {
		lk_say("refused: -[MTLDevice %s] of %s, which is not a [[visible]] function (only visible function tables are "
		       "carried)", what, [[f name] UTF8String]);
		return nil;
	}
	X86SimFunctionHandle* h = [X86SimFunctionHandle new];
	h->_function = f;
	h->_device = dev;
	h->_index = -1;
	return h;
}

static id dev_fh_function(id self, SEL _cmd, id f)
{
	if (!([(id<MTLFunction>)f options] & MTLFunctionOptionPipelineIndependent)) {
		lk_say("note: functionHandleWithFunction: of %s, a function made without MTLFunctionOptionPipelineIndependent: "
		       "nil, as Metal answers", [[f name] UTF8String]);
		return nil;
	}
	return x86sim_link_device_handle(self, f, "functionHandleWithFunction:");
}

// ---------------------------------------------------------------------------------------------------------------
// Visible function tables

#define LK_VFT_MAGIC 0x3174667673363878ull  // "x86svft1"
typedef struct {
	uint64_t magic, table, pipeline;
	uint32_t stage, count;
	uint64_t version;
} lk_vft_hdr;  // then count x int32 entries
// one setBytes record (Metal's setBytes limit is 4 KiB)
#define LK_VFT_MAX ((4096 - sizeof(lk_vft_hdr)) / 4)
// gpuResourceID of a table: this tag over the low 16 bits of its process id and its counter (an MTL4 argument table's
// setResource: finds the table by it)
#define LK_VFT_RID_TAG 0x7866000000000000ull
#define LK_VFT_RID_MASK 0xffff000000000000ull

@interface X86SimVisibleFunctionTable : X86SimLinkObject <MTLVisibleFunctionTable> {
@public
	id<MTLDevice> _device;
	NSString* _label;
	NSArray* _held;  // what its pipeline state's tables hold (pipeline-independent handles are found there)
	uint64_t _token, _pipeline, _version;
	uint32_t _stage, _count;
	int32_t* _entries;
	pthread_mutex_t _mu;
}
@end

static pthread_mutex_t lk_tables_mu = PTHREAD_MUTEX_INITIALIZER;
static CFMutableDictionaryRef lk_tables;  // gpuResourceID -> table (not retained; removed at dealloc)

@implementation X86SimVisibleFunctionTable
- (void)dealloc
{
	pthread_mutex_lock(&lk_tables_mu);
	if (lk_tables) CFDictionaryRemoveValue(lk_tables, (const void*)(uintptr_t)[self gpuResourceID]._impl);
	pthread_mutex_unlock(&lk_tables_mu);
	free(_entries);
	pthread_mutex_destroy(&_mu);
}
- (id<MTLDevice>)device { return _device; }
- (NSString*)label { return _label; }
- (void)setLabel:(NSString*)l { _label = [l copy]; }
- (MTLResourceID)gpuResourceID
{
	MTLResourceID r = { LK_VFT_RID_TAG | (_token & 0xffffffffffffull) };
	return r;
}
- (MTLStorageMode)storageMode { return MTLStorageModePrivate; }
- (MTLCPUCacheMode)cpuCacheMode { return MTLCPUCacheModeDefaultCache; }
- (MTLHazardTrackingMode)hazardTrackingMode { return MTLHazardTrackingModeTracked; }
- (MTLResourceOptions)resourceOptions { return MTLResourceStorageModePrivate; }
- (NSUInteger)allocatedSize { return 8 * (NSUInteger)_count; }
- (id<MTLHeap>)heap { return nil; }
- (NSUInteger)heapOffset { return 0; }
- (BOOL)isAliasable { return NO; }
- (void)makeAliasable {}
- (MTLPurgeableState)setPurgeableState:(MTLPurgeableState)s { return MTLPurgeableStateNonVolatile; }
// memory attribution only: the table is libsimshim memory, and nothing here accounts memory per task
- (kern_return_t)setOwnerWithIdentity:(task_id_token_t)t { (void)t; return KERN_SUCCESS; }
- (void)setFunction:(id<MTLFunctionHandle>)h atIndex:(NSUInteger)i
{
	if (i >= _count) {
		lk_say("refused: setFunction:atIndex:%lu of a table of %u functions", (unsigned long)i, _count);
		return;
	}
	int32_t e = -1;
	if (h) {
		X86SimFunctionHandle* x = (X86SimFunctionHandle*)h;
		if (![(id)h isKindOfClass:[X86SimFunctionHandle class]]) {
			lk_say("refused: setFunction:atIndex:%lu with a %s, a handle libsimshim did not make", (unsigned long)i,
			       class_getName([(id)h class]));
			return;
		}
		if (!x->_pipeline) {
			NSUInteger at = lk_find(_held, x->_function, nil);
			if (at == NSNotFound) {
				lk_say("refused: setFunction:atIndex:%lu with the pipeline-independent handle of %s, which the table's "
				       "pipeline state does not link", (unsigned long)i, [[x->_function name] UTF8String]);
				return;
			}
			e = (int32_t)at;
		} else if (x->_pipeline != _pipeline || x->_stage != _stage) {
			lk_say("refused: setFunction:atIndex:%lu with a handle of another pipeline state or stage",
			       (unsigned long)i);
			return;
		} else
			e = x->_index;
	}
	pthread_mutex_lock(&_mu);
	_entries[i] = e;
	_version++;
	pthread_mutex_unlock(&_mu);
}
- (void)setFunctions:(const id<MTLFunctionHandle> __unsafe_unretained*)hs withRange:(NSRange)r
{
	for (NSUInteger k = 0; k < r.length; k++) [self setFunction:hs[k] atIndex:r.location + k];
}
// The x86sim_vft record of its entries now (malloc'd)
- (void*)x86sim_record:(NSUInteger*)len
{
	pthread_mutex_lock(&_mu);
	size_t n = sizeof(lk_vft_hdr) + 4 * (size_t)_count;
	char* r = malloc(n);
	lk_vft_hdr h = { LK_VFT_MAGIC, _token, _pipeline, _stage, _count, _version };
	memcpy(r, &h, sizeof h);
	memcpy(r + sizeof h, _entries, 4 * (size_t)_count);
	pthread_mutex_unlock(&_mu);
	*len = n;
	return r;
}
@end

// The table of a gpuResourceID (an MTL4 argument table's setResource:); nil if none.
id x86sim_link_table_for_resource_id(uint64_t rid);
id x86sim_link_table_for_resource_id(uint64_t rid)
{
	if ((rid & LK_VFT_RID_MASK) != LK_VFT_RID_TAG) return nil;
	pthread_mutex_lock(&lk_tables_mu);
	id t = lk_tables ? (__bridge id)CFDictionaryGetValue(lk_tables, (const void*)(uintptr_t)rid) : nil;
	pthread_mutex_unlock(&lk_tables_mu);
	return t;
}

static id lk_new_table(id p, MTLVisibleFunctionTableDescriptor* d, uint32_t stage)
{
	NSNumber* token = objc_getAssociatedObject(p, k_token);
	NSUInteger n = [d functionCount];
	if (!token) {
		lk_say("refused: newVisibleFunctionTableWithDescriptor: on a pipeline state without linked functions");
		return nil;
	}
	if (n > LK_VFT_MAX) {
		lk_say("refused: a visible function table of %lu functions (at most %lu: one setBytes record)", (unsigned long)n,
		       (unsigned long)LK_VFT_MAX);
		return nil;
	}
	X86SimVisibleFunctionTable* t = [X86SimVisibleFunctionTable new];
	t->_device = [p device];
	t->_held = objc_getAssociatedObject(p, k_held);
	t->_token = lk_new_token();
	t->_pipeline = [token unsignedLongLongValue];
	t->_stage = stage;
	t->_count = (uint32_t)n;
	t->_entries = malloc(4 * (n + 1));
	for (NSUInteger i = 0; i < n; i++) t->_entries[i] = -1;
	pthread_mutex_init(&t->_mu, NULL);
	pthread_mutex_lock(&lk_tables_mu);
	if (!lk_tables) lk_tables = CFDictionaryCreateMutable(NULL, 0, NULL, NULL);
	CFDictionarySetValue(lk_tables, (const void*)(uintptr_t)[t gpuResourceID]._impl, (__bridge const void*)t);
	pthread_mutex_unlock(&lk_tables_mu);
	return t;
}

static void* cps_new_table(id self, SEL _cmd, MTLVisibleFunctionTableDescriptor* d)
{
	id t = lk_new_table(self, d, 0);
	return t ? (__bridge_retained void*)t : NULL;  // new*: +1
}
static void* rps_new_table(id self, SEL _cmd, MTLVisibleFunctionTableDescriptor* d, MTLRenderStages s)
{
	if (lk_render_stage(s, "newVisibleFunctionTableWithDescriptor:stage:")) return NULL;
	id t = lk_new_table(self, d, 1);
	return t ? (__bridge_retained void*)t : NULL;
}
static void* dev_new_table(id self, SEL _cmd, MTLVisibleFunctionTableDescriptor* d)
{
	lk_say("refused: -[MTLDevice newVisibleFunctionTableWithDescriptor:] (a table belongs to a pipeline state here)");
	return NULL;
}

// newComputePipelineStateWithAdditionalBinaryFunctions: (and MTL4's newComputePipelineStateWithBinaryFunctions:):
// the state's descriptor again with these binaryFunctions added
static void* cps_add_binary(id self, SEL _cmd, NSArray* fs, NSError** error)
{
	MTLComputePipelineDescriptor* d = [objc_getAssociatedObject(self, k_compute_desc) copy];
	if (!d) {
		lk_say("refused: %s on a pipeline state made without supportAddingBinaryFunctions or linked functions",
		       sel_getName(_cmd));
		if (error) *error = nil;
		return NULL;
	}
	MTLLinkedFunctions* lf = [[d linkedFunctions] copy] ?: [CLS(MTLLinkedFunctions) linkedFunctions];
	CFMutableArrayRef all = CFArrayCreateMutable(NULL, 0, &kCFTypeArrayCallBacks);
	for (id f in [lf binaryFunctions]) CFArrayAppendValue(all, (__bridge const void*)f);
	SEL fn = sel_registerName("x86sim_function");
	for (id f in fs) CFArrayAppendValue(all, (__bridge const void*)([f respondsToSelector:fn] ? ((id (*)(id, SEL))objc_msgSend)(f, fn) : f));
	[lf setBinaryFunctions:(__bridge_transfer NSArray*)all];
	[d setLinkedFunctions:lf];
	id p = [[self device] newComputePipelineStateWithDescriptor:d options:MTLPipelineOptionNone reflection:nil error:error];
	return p ? (__bridge_retained void*)p : NULL;
}

// Whether fs (an MTLRenderPipelineFunctionsDescriptor or an MTL4RenderPipelineBinaryFunctionsDescriptor) adds binary
// functions to a stage other than the fragment stage
static bool rps_other_stage_binary(id fs)
{
	static const char* const getters[] = { "vertexAdditionalBinaryFunctions", "tileAdditionalBinaryFunctions",
		"objectAdditionalBinaryFunctions", "meshAdditionalBinaryFunctions" };
	for (size_t i = 0; i < sizeof getters / sizeof getters[0]; i++) {
		SEL g = sel_registerName(getters[i]);
		if ([fs respondsToSelector:g] && [((id (*)(id, SEL))objc_msgSend)(fs, g) count]) return true;
	}
	return false;
}

// The render pipeline again, with the fragment's additional binary functions linked after its own. Vertex, tile,
// object and mesh functions link nothing: refused by name.
static void* rps_add_binary(id self, SEL _cmd, MTLRenderPipelineFunctionsDescriptor* fs, NSError** error)
{
	if (rps_other_stage_binary(fs)) {
		lk_say("refused: %s with vertex, tile, object or mesh binary functions (only fragment functions link "
		       "visible functions)", sel_getName(_cmd));
		if (error) *error = nil;
		return NULL;
	}
	MTLRenderPipelineDescriptor* d = [objc_getAssociatedObject(self, k_render_desc) copy];
	if (!d) {
		lk_say("refused: %s on a pipeline state made without supportAddingFragmentBinaryFunctions or fragment linked "
		       "functions", sel_getName(_cmd));
		if (error) *error = nil;
		return NULL;
	}
	MTLLinkedFunctions* lf = [[d fragmentLinkedFunctions] copy] ?: [CLS(MTLLinkedFunctions) linkedFunctions];
	CFMutableArrayRef all = CFArrayCreateMutable(NULL, 0, &kCFTypeArrayCallBacks);
	for (id f in [lf binaryFunctions]) CFArrayAppendValue(all, (__bridge const void*)f);
	SEL fn = sel_registerName("x86sim_function");
	for (id f in [fs fragmentAdditionalBinaryFunctions])
		CFArrayAppendValue(all, (__bridge const void*)([f respondsToSelector:fn] ? ((id (*)(id, SEL))objc_msgSend)(f, fn) : f));
	[lf setBinaryFunctions:(__bridge_transfer NSArray*)all];
	[d setFragmentLinkedFunctions:lf];
	id p = [[self device] newRenderPipelineStateWithDescriptor:d error:error];
	return p ? (__bridge_retained void*)p : NULL;
}

// ---------------------------------------------------------------------------------------------------------------
// Binding a table: setBytes of its record at the index (vkmtl.m vk_vft_bind)

static void lk_bind(id e, id t, NSUInteger i, uint32_t stage)
{
	SEL bytes = stage ? @selector(setFragmentBytes:length:atIndex:) : @selector(setBytes:length:atIndex:);
	SEL buf = stage ? @selector(setFragmentBuffer:offset:atIndex:) : @selector(setBuffer:offset:atIndex:);
	if (!t) {
		((void (*)(id, SEL, id, NSUInteger, NSUInteger))objc_msgSend)(e, buf, nil, 0, i);
		return;
	}
	if (![t isKindOfClass:[X86SimVisibleFunctionTable class]]) {
		lk_say("refused: binding a visible function table of class %s", class_getName([t class]));
		return;
	}
	X86SimVisibleFunctionTable* v = t;
	NSUInteger n;
	void* r = [v x86sim_record:&n];
	if (v->_stage != stage) {
		// the record still goes: metalhostd refuses its stage, failing the command buffer
		lk_say("refused: a %s table bound on the %s stage", v->_stage ? "fragment" : "compute", stage ? "fragment" : "compute");
	}
	if (lk_log) {
		const lk_vft_hdr* h = r;
		lk_say("table %llx of pipeline %llx bound at %lu (%s): %u entries, version %u, entry 0 %d",
		       (unsigned long long)h->table, (unsigned long long)h->pipeline, (unsigned long)i, class_getName([e class]),
		       (unsigned)h->count, (unsigned)h->version, h->count ? ((const int32_t*)(h + 1))[0] : -2);
	}
	((void (*)(id, SEL, const void*, NSUInteger, NSUInteger))objc_msgSend)(e, bytes, r, n, i);
	free(r);
}

static void ce_vft(id self, SEL _cmd, id t, NSUInteger i) { lk_bind(self, t, i, 0); }
static void ce_vfts(id self, SEL _cmd, const id __unsafe_unretained* ts, NSRange r)
{
	for (NSUInteger k = 0; k < r.length; k++) lk_bind(self, ts[k], r.location + k, 0);
}
static void re_fvft(id self, SEL _cmd, id t, NSUInteger i) { lk_bind(self, t, i, 1); }
static void re_fvfts(id self, SEL _cmd, const id __unsafe_unretained* ts, NSRange r)
{
	for (NSUInteger k = 0; k < r.length; k++) lk_bind(self, ts[k], r.location + k, 1);
}
static void re_other_vft(id self, SEL _cmd, id t, NSUInteger i)
{
	if (t) lk_say("refused: %s (only fragment functions link visible functions)", sel_getName(_cmd));
}
static void re_other_vfts(id self, SEL _cmd, const id __unsafe_unretained* ts, NSRange r)
{
	for (NSUInteger k = 0; k < r.length; k++) re_other_vft(self, _cmd, ts[k], r.location + k);
}

// useResource(s) of a table (an app's, or a residency set's at commit: simshim_residency.c): the table is a client
// record, and mtlvk binds its words with the table, so it is left out of what the encoder declares
static BOOL lk_is_table(id o) { return [o isKindOfClass:[X86SimVisibleFunctionTable class]]; }
static void (*orig_ce_use1)(id, SEL, id, NSUInteger);
static void (*orig_ce_usen)(id, SEL, const id __unsafe_unretained*, NSUInteger, NSUInteger);
static void (*orig_re_use1)(id, SEL, id, NSUInteger, NSUInteger);
static void (*orig_re_usen)(id, SEL, const id __unsafe_unretained*, NSUInteger, NSUInteger, NSUInteger);
static void ce_use1(id self, SEL _cmd, id r, NSUInteger u)
{
	if (!lk_is_table(r)) orig_ce_use1(self, _cmd, r, u);
}
static void re_use1(id self, SEL _cmd, id r, NSUInteger u, NSUInteger st)
{
	if (!lk_is_table(r)) orig_re_use1(self, _cmd, r, u, st);
}
// the resources of `rs` that are not tables (malloc'd; *m their count)
static __unsafe_unretained id* lk_untabled(const id __unsafe_unretained* rs, NSUInteger n, NSUInteger* m)
{
	__unsafe_unretained id* out = (__unsafe_unretained id*)calloc(n ? n : 1, sizeof(id));
	*m = 0;
	for (NSUInteger i = 0; rs && i < n; i++)
		if (!lk_is_table(rs[i])) out[(*m)++] = rs[i];
	return out;
}
static void ce_usen(id self, SEL _cmd, const id __unsafe_unretained* rs, NSUInteger n, NSUInteger u)
{
	NSUInteger m;
	__unsafe_unretained id* v = lk_untabled(rs, n, &m);
	if (m) orig_ce_usen(self, _cmd, v, m, u);
	free(v);
}
static void re_usen(id self, SEL _cmd, const id __unsafe_unretained* rs, NSUInteger n, NSUInteger u, NSUInteger st)
{
	NSUInteger m;
	__unsafe_unretained id* v = lk_untabled(rs, n, &m);
	if (m) orig_re_usen(self, _cmd, v, m, u, st);
	free(v);
}

// a table in an argument buffer (MTLSimArgumentEncoder): its entries would have to live in GPU memory
static void (*orig_ae_vft)(id, SEL, id, NSUInteger);
static void (*orig_ae_vfts)(id, SEL, const id __unsafe_unretained*, NSRange);
static void ae_vft(id self, SEL _cmd, id t, NSUInteger i)
{
	if (lk_is_table(t)) lk_say("refused: -[MTLArgumentEncoder setVisibleFunctionTable:atIndex:%lu] (visible function "
	                           "tables in argument buffers)", (unsigned long)i);
	else orig_ae_vft(self, _cmd, t, i);
}
static void ae_vfts(id self, SEL _cmd, const id __unsafe_unretained* ts, NSRange r)
{
	for (NSUInteger k = 0; ts && k < r.length; k++)
		if (lk_is_table(ts[k])) {
			lk_say("refused: -[MTLArgumentEncoder setVisibleFunctionTables:withRange:] (visible function tables in "
			       "argument buffers)");
			return;
		}
	orig_ae_vfts(self, _cmd, ts, r);
}

// ---------------------------------------------------------------------------------------------------------------
// Setup: once MTLSimDriver's and MetalSerializer's classes are there

static void lk_put(Class c, const char* sel, IMP imp, const char* types)
{
	SEL s = sel_registerName(sel);
	if (!class_addMethod(c, s, imp, types)) method_setImplementation(class_getInstanceMethod(c, s), imp);
}

static BOOL lk_hook(Class c, const char* sel, IMP imp, IMP* orig)
{
	Method m = class_getInstanceMethod(c, sel_registerName(sel));
	if (!m) {
		lk_say("no -[%s %s]: linked functions are not carried", class_getName(c), sel);
		return NO;
	}
	*orig = method_getImplementation(m);
	if (!class_addMethod(c, sel_registerName(sel), imp, method_getTypeEncoding(m))) method_setImplementation(m, imp);
	return YES;
}

// Called for every image dyld adds, and again by shim_link_load after each dlopen (simshim.c): dyld calls a dlopen's
// add-image callbacks before the image's classes are registered, and Metal dlopens MTLSimDriver only when the first
// device is made.
static void lk_added(const struct mach_header* mh, intptr_t slide)
{
	static int done;
	(void)mh, (void)slide;
	if (__atomic_load_n(&done, __ATOMIC_ACQUIRE)) return;
	Class dev = objc_getClass("MTLSimDevice"), cps = objc_getClass("MTLSimComputePipelineState"),
	      rps = objc_getClass("MTLSimRenderPipelineState"), ce = objc_getClass("MTLSerializerComputeCommandEncoder"),
	      re = objc_getClass("MTLSerializerRenderCommandEncoder");
	if (!dev || !cps || !rps || !ce || !re) return;
	// once: lk_hook keeps the method it replaces as the original, and a second pass would keep its own hook
	if (__atomic_exchange_n(&done, 1, __ATOMIC_ACQ_REL)) return;
	lk_hook(dev, "serializeComputePipelineDescriptor:", (IMP)hk_ser_compute, (IMP*)&orig_ser_compute);
	lk_hook(dev, "serializeRenderPipelineDescriptor:", (IMP)hk_ser_render, (IMP*)&orig_ser_render);
	lk_hook(dev, "newComputePipelineWithDescriptor:variant:errorMessage:", (IMP)hk_new_cps, (IMP*)&orig_new_cps);
	lk_hook(dev, "newRenderPipelineWithDescriptor:vertexVariant:fragmentVariant:errorMessage:", (IMP)hk_new_rps,
	        (IMP*)&orig_new_rps);
	lk_put(dev, "newVisibleFunctionTableWithDescriptor:", (IMP)dev_new_table, "@24@0:8@16");
	lk_put(dev, "functionHandleWithFunction:", (IMP)dev_fh_function, "@24@0:8@16");

	lk_put(cps, "functionHandleWithFunction:", (IMP)cps_fh_function, "@24@0:8@16");
	lk_put(cps, "functionHandleWithName:", (IMP)cps_fh_name, "@24@0:8@16");
	lk_put(cps, "functionHandleWithBinaryFunction:", (IMP)cps_fh_binary, "@24@0:8@16");
	lk_put(cps, "newVisibleFunctionTableWithDescriptor:", (IMP)cps_new_table, "@24@0:8@16");
	lk_put(cps, "newComputePipelineStateWithAdditionalBinaryFunctions:error:", (IMP)cps_add_binary, "@32@0:8@16^@24");
	lk_put(cps, "newComputePipelineStateWithBinaryFunctions:error:", (IMP)cps_add_binary, "@32@0:8@16^@24");
	lk_put(rps, "functionHandleWithFunction:stage:", (IMP)rps_fh_function, "@32@0:8@16Q24");
	lk_put(rps, "functionHandleWithName:stage:", (IMP)rps_fh_name, "@32@0:8@16Q24");
	lk_put(rps, "functionHandleWithBinaryFunction:stage:", (IMP)rps_fh_binary, "@32@0:8@16Q24");
	lk_put(rps, "newVisibleFunctionTableWithDescriptor:stage:", (IMP)rps_new_table, "@32@0:8@16Q24");
	lk_put(rps, "newRenderPipelineStateWithAdditionalBinaryFunctions:error:", (IMP)rps_add_binary, "@32@0:8@16^@24");
	lk_put(rps, "newRenderPipelineStateWithBinaryFunctions:error:", (IMP)rps_add_binary, "@32@0:8@16^@24");

	lk_put(ce, "setVisibleFunctionTable:atBufferIndex:", (IMP)ce_vft, "v32@0:8@16Q24");
	lk_put(ce, "setVisibleFunctionTables:withBufferRange:", (IMP)ce_vfts, "v40@0:8^@16{_NSRange=QQ}24");
	lk_put(re, "setFragmentVisibleFunctionTable:atBufferIndex:", (IMP)re_fvft, "v32@0:8@16Q24");
	lk_put(re, "setFragmentVisibleFunctionTables:withBufferRange:", (IMP)re_fvfts, "v40@0:8^@16{_NSRange=QQ}24");
	lk_put(re, "setVertexVisibleFunctionTable:atBufferIndex:", (IMP)re_other_vft, "v32@0:8@16Q24");
	lk_put(re, "setVertexVisibleFunctionTables:withBufferRange:", (IMP)re_other_vfts, "v40@0:8^@16{_NSRange=QQ}24");
	lk_put(re, "setTileVisibleFunctionTable:atBufferIndex:", (IMP)re_other_vft, "v32@0:8@16Q24");
	lk_put(re, "setTileVisibleFunctionTables:withBufferRange:", (IMP)re_other_vfts, "v40@0:8^@16{_NSRange=QQ}24");
	lk_put(re, "setObjectVisibleFunctionTable:atBufferIndex:", (IMP)re_other_vft, "v32@0:8@16Q24");
	lk_put(re, "setObjectVisibleFunctionTables:withBufferRange:", (IMP)re_other_vfts, "v40@0:8^@16{_NSRange=QQ}24");
	lk_put(re, "setMeshVisibleFunctionTable:atBufferIndex:", (IMP)re_other_vft, "v32@0:8@16Q24");
	lk_put(re, "setMeshVisibleFunctionTables:withBufferRange:", (IMP)re_other_vfts, "v40@0:8^@16{_NSRange=QQ}24");
	lk_hook(ce, "useResource:usage:", (IMP)ce_use1, (IMP*)&orig_ce_use1);
	lk_hook(ce, "useResources:count:usage:", (IMP)ce_usen, (IMP*)&orig_ce_usen);
	lk_hook(re, "useResource:usage:stages:", (IMP)re_use1, (IMP*)&orig_re_use1);
	lk_hook(re, "useResources:count:usage:stages:", (IMP)re_usen, (IMP*)&orig_re_usen);
	Class ae = objc_getClass("MTLSimArgumentEncoder");
	if (ae) {
		lk_hook(ae, "setVisibleFunctionTable:atIndex:", (IMP)ae_vft, (IMP*)&orig_ae_vft);
		lk_hook(ae, "setVisibleFunctionTables:withRange:", (IMP)ae_vfts, (IMP*)&orig_ae_vfts);
	}
	__atomic_store_n(&lk_ready, 1, __ATOMIC_RELEASE);
	if (lk_log) lk_say("linked functions and visible function tables on");
}

// whether this process installs the client (simshim.c shim_hooks_report)
__attribute__((visibility("hidden"))) _Bool shim_link_on(void)
{
	return lk_on;
}

// simshim.c: -supportsFunctionPointers and -supportsFunctionPointersFromRender answer YES only once all of the above
// is in
__attribute__((visibility("hidden"))) int shim_link_ready(void)
{
	return __atomic_load_n(&lk_ready, __ATOMIC_ACQUIRE);
}

// after each dlopen (simshim.c shim_metal_dlopen): MTLSimDriver's classes are registered by then
__attribute__((visibility("hidden"))) void shim_link_load(void)
{
	if (lk_on) lk_added(NULL, 0);
}

__attribute__((constructor)) static void shim_link_setup(void)
{
	const char* e = getenv("X86SIM_LINK");
	if (e && strcmp(e, "0") == 0) return;
	lk_log = e && strcmp(e, "log") == 0;
	char exe[1024];
	uint32_t n = sizeof exe;
	const char* data = getenv("SIMULATOR_SHARED_RESOURCES_DIRECTORY");
	if (!data || !*data) data = getenv("IPHONE_SHARED_RESOURCES_DIRECTORY");
	if (_NSGetExecutablePath(exe, &n) != 0 || !shim_user_app(exe, data)) {
		if (lk_log) lk_say("not a user app: MTLSimDriver's own methods stay (no linked functions or tables)");
		return;
	}
	lk_on = 1;
	_dyld_register_func_for_add_image(lk_added);
}
