// x86Sim: Metal 3 tile shading (tile render pipelines, the tile stage of render encoders) for simulator clients.
//
// The simulator runtime (iOS 27.3) has none. MTLSimDevice's two newRenderPipelineStateWithTileDescriptor: entry points
// abort ("not supported in the simulator"); the render encoder MetalSerializer gives the client
// (MTLSimRenderCommandEncoder) raises on the tile stage's binds, on setThreadgroupMemoryLength:offset:atIndex: and on
// dispatchThreadsPerTile:; MTLSimRenderPipelineState has no requiredThreadsPerTileThreadgroup and answers 0 for its
// imageblock lengths. Every mode claims Apple4, where all of these are part of the family, so an engine that goes by
// the family calls them.
//
// Here, each answers the way the API allows, never with an abort or an exception:
// - the two entry points send the descriptor to metalhostd through MetalSerializer's render pipeline operation
//   (XT_TILE_RPD_MARKER, simshim_tilestream.h), with the tile function as MetalSerializer's reference of it (an
//   app's library function has none until it is sent: simshim_link.m's shim_function_ref sends it as a function
//   variant, as Metal sends a pipeline's stage functions). metalhostd's deserializer turns that back into its function and its VKMTL device asks mtlvk for the
//   pipeline (TILE_RPS_NEW). The reference in the reply becomes an MTLSimRenderPipelineState made the way MTLSimDevice
//   makes its render pipeline states (initWithDevice:pipelineRef:descriptor:): Metal's own initializer for the
//   descriptor (_MTLRenderPipelineState's initWithDeviceAndTileDesc:tilePipelineStateDescriptor:, which keeps the label
//   and threadgroupSizeMatchesTileSize), then the device and the reference. setRenderPipelineState: binds it as any
//   other, and its dealloc releases metalhostd's. A refusal (mtlvk's plain build; a tile feature native AGX has not)
//   is nil and an NSError naming it; the completion handler form answers the same, on a global queue. Metal's own
//   supportsTileShaders and supportsImageBlocks still answer NO;
// - MTLSimRenderPipelineState answers, for a tile state: requiredThreadsPerTileThreadgroup, the descriptor's ({0, 0, 0}:
//   this runtime's descriptor has no requiredThreadsPerThreadgroup); imageblockSampleLength, its colour formats' texels
//   packed as Apple's driver packs them, then its function's explicit imageblock struct, which metalhostd is asked for
//   once the state is made (xt_tile_sample_length, XT_ASK_SAMPLE); imageblockMemoryLengthForDimensions:, that times
//   the width, the height and the raster sample count. Any other state keeps the runtime's answers ({0, 0, 0}, Metal's
//   for a pipeline with no tile function, where it has no method at all);
// - MTLSimRenderCommandEncoder gets the tile stage's binds and setThreadgroupMemoryLength:offset:atIndex:, each
//   written into its command stream as a command of simshim_tilestream.h. metalhostd records them on its render
//   encoder; at a dispatchThreadsPerTile: with a tile render pipeline bound it sends mtlvk the ones changed since the
//   last dispatch, then the dispatch. With none bound, the dispatch fails the command buffer by name
//   (VKMTL_C_RE_REFUSE, 94) and none of its work runs. What cannot be carried (an object that is not the simulator's,
//   a size past 32 bits) is refused there the same way (XT_REFUSE);
// - the encoder's tileWidth and tileHeight answer the pass's tile size (xt_tile_size): MetalSerializer's encoder
//   declares both, answers them, and never sets them. They are set as MTLSimCommandBuffer makes the encoder, which it
//   does for a parallel render encoder's too. The usual dispatchThreadsPerTile:{enc.tileWidth, enc.tileHeight, 1}
//   covers each tile so. What the pass itself names (its tile size, imageblockSampleLength and threadgroupMemoryLength)
//   goes in front of the encoder's first tile dispatch (XT_PASS): MetalSerializer's copy of the descriptor leaves all
//   four out, and nothing but a tile dispatch depends on them;
// - that copy also leaves out defaultRasterSampleCount, without which a pass that has no attachment has no sample count
//   and is refused, and visibilityResultType, without which a pass that adds to its results writes over them. Both go as
//   the encoder's first command, where the pass names one (XT_PASS_COUNTS).
// A method is replaced or added only where the runtime's is the one described above (its own aborting entry point,
// MetalSerializer's raising method, its own 0 answer, none at all) and its type encoding is the one written for (for
// one it has none of, the protocol's where this runtime's Metal declares it, else the SDK's: iOS 27.3's
// MTLRenderPipelineState protocol has no requiredThreadsPerTileThreadgroup);
// otherwise a line says so and the runtime keeps its own. tests/metal/native/tile_client.md has the whole path.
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
#include <xpc/xpc.h>
#include "simshim_features.h"
#include "simshim_reflect.h"
#include "simshim_tilestream.h"
void shim_rows_before_message(void);   // simshim_rows.c

#pragma clang diagnostic ignored "-Wunguarded-availability"
#pragma clang diagnostic ignored "-Wunguarded-availability-new"
#pragma clang diagnostic ignored "-Wdeprecated-declarations"
#pragma clang diagnostic ignored "-Wobjc-method-access"

// libsimshim links no Foundation: its classes are looked up at run time (every Metal client has it)
#define CLS(n) ((Class)objc_getClass(#n))

static void xt_say(const char* fmt, ...) __attribute__((format(printf, 1, 2)));
static void xt_say(const char* fmt, ...)
{
	va_list ap;
	va_start(ap, fmt);
	fputs("simshim tile: ", stderr);
	vfprintf(stderr, fmt, ap);
	fputc('\n', stderr);
	va_end(ap);
}

// A type encoding without frame offsets, const qualifiers or struct names ("v40@0:8r^@16{_NSRange=QQ}24" ->
// "v@:^@{=QQ}"): MTLSize is an anonymous struct in Metal's encodings, a named one in ours
static void xt_norm(const char* in, char* out, size_t cap)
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

// A table's types as an encoding to add a method with: each struct anonymous ("{=QQQ}@:" -> "{?=QQQ}@:"), as Metal's
// MTLSize is. Made once per added method and kept for the life of the process (class_addMethod keeps the pointer).
static const char* xt_anon(const char* in)
{
	size_t o = 0;
	char* out = malloc(2 * strlen(in) + 1);
	if (!out) return NULL;
	for (const char* p = in; *p; p++) {
		out[o++] = *p;
		if (*p == '{' && p[1] == '=') out[o++] = '?';
	}
	out[o] = 0;
	return out;
}

static int xt_types_are(Method m, const char* want, const char* cls)
{
	char got[256];
	xt_norm(method_getTypeEncoding(m), got, sizeof got);
	if (strcmp(got, want) == 0) return 1;
	xt_say("Metal's -[%s %s] is %s, not the %s this was written for: the runtime keeps its own", cls,
	       sel_getName(method_getName(m)), method_getTypeEncoding(m), want);
	return 0;
}

// The method of `c`'s own method list (not inherited), or NULL
static Method xt_own(Class c, SEL s)
{
	unsigned n = 0;
	Method* ms = class_copyMethodList(c, &n);
	Method r = NULL;
	for (unsigned i = 0; i < n && !r; i++)
		if (method_getName(ms[i]) == s) r = ms[i];
	free(ms);
	return r;
}

static Ivar xt_own_ivar(Class c, const char* name)
{
	unsigned n = 0;
	Ivar* vs = class_copyIvarList(c, &n);
	Ivar r = NULL;
	for (unsigned i = 0; i < n && !r; i++)
		if (strcmp(ivar_getName(vs[i]), name) == 0) r = vs[i];
	free(vs);
	return r;
}

static int xt_responds(Class c, const char* cls, SEL s)
{
	if (c && class_getInstanceMethod(c, s)) return 1;
	xt_say("%s has no -%s: tile calls stay the runtime's", cls, sel_getName(s));
	return 0;
}

// ---------------------------------------------------------------------------------------------------------------
// Tile render pipelines (metalhostd's TILE_RPS_NEW)

static Class c_op, c_pso;  // MTLSimOperation, MTLSimRenderPipelineState
static SEL s_ser_new, s_ser_reply, s_ser_release, s_tile_init, s_function_ref, s_required, s_linked, s_preloaded;
static ptrdiff_t off_pso_device, off_pso_ref;  // MTLSimRenderPipelineState's _device and _pipelineRef

// MTLLibraryErrorDomain / MTLLibraryErrorCompileFailure, as metalhostd's VKMTL device reports a pipeline mtlvk refused
static NSError* xt_error(const char* text)
{
	id what = [CLS(NSString) stringWithUTF8String:text];
	id info = [CLS(NSDictionary) dictionaryWithObject:what forKey:@"NSLocalizedDescription"];
	return [CLS(NSError) errorWithDomain:@"MTLLibraryErrorDomain" code:3 userInfo:info];
}

// What a tile state answers that MTLSimRenderPipelineState keeps nowhere, on the state (an associated NSData)
struct xt_answers {
	uint64_t width, height, depth;  // requiredThreadsPerTileThreadgroup
	uint64_t sample_length, samples;  // imageblockSampleLength, rasterSampleCount
};
static char k_answers;

static int xt_answers_of(id pso, struct xt_answers* a)
{
	id d = objc_getAssociatedObject(pso, &k_answers);
	if (!d || [d length] != sizeof *a) return 0;
	memcpy(a, [d bytes], sizeof *a);
	return 1;
}

// struct xt_tile_rpd and its strings after the marker: what metalhostd builds the descriptor from
static dispatch_data_t xt_tile_rpd_data(MTLTileRenderPipelineDescriptor* d, uint32_t function_ref, uint64_t ask)
{
	NSString* label = [d label];
	NSString* fname = [[d tileFunction] name];
	const char* l = label ? [label UTF8String] : NULL;
	const char* f = fname ? [fname UTF8String] : NULL;
	struct xt_tile_rpd r = { .version = XT_TILE_RPD_VERSION, .functionRef = function_ref,
	                         .ask = { (uint32_t)ask, (uint32_t)(ask >> 32) } };
	r.rasterSampleCount = (uint32_t)[d rasterSampleCount];
	r.threadgroupSizeMatchesTileSize = [d threadgroupSizeMatchesTileSize] ? 1 : 0;
	r.maxTotalThreadsPerThreadgroup = (uint32_t)[d maxTotalThreadsPerThreadgroup];
	for (uint32_t i = 0; i < XT_TILE_RPD_COLORS; i++)
		r.colorPixelFormats[i] = (uint32_t)[[[d colorAttachments] objectAtIndexedSubscript:i] pixelFormat];
	r.labelLength = l ? (uint32_t)strnlen(l, 1024) : 0;
	r.functionLength = f ? (uint32_t)strnlen(f, 1024) : 0;
	size_t n = XT_TILE_RPD_MARKER_LEN + sizeof r + r.labelLength + r.functionLength;
	uint8_t* p = malloc(n);
	if (!p) return NULL;
	memcpy(p, XT_TILE_RPD_MARKER, XT_TILE_RPD_MARKER_LEN);
	memcpy(p + XT_TILE_RPD_MARKER_LEN, &r, sizeof r);
	if (r.labelLength) memcpy(p + XT_TILE_RPD_MARKER_LEN + sizeof r, l, r.labelLength);
	if (r.functionLength) memcpy(p + XT_TILE_RPD_MARKER_LEN + sizeof r + r.labelLength, f, r.functionLength);
	return dispatch_data_create(p, n, NULL, DISPATCH_DATA_DESTRUCTOR_FREE);
}

// MetalSerializer's operation with reply (message type 12) on the compiler connection, as MTLSimDriver
// sends one; the reply dictionary (+1), or NULL with the reason in why
static xpc_object_t xt_send(id dev, id op, char* why, size_t cap)
{
	xpc_connection_t conn = ((xpc_connection_t(*)(id, SEL))objc_msgSend)(dev, @selector(compilerConnection));
	dispatch_data_t body = ((dispatch_data_t(*)(id, SEL))objc_msgSend)(op, @selector(data));
	if (!conn || !body) {
		snprintf(why, cap, "the simulator device has no compiler connection");
		return NULL;
	}
	xpc_object_t msg = xpc_dictionary_create(NULL, NULL, 0);
	xpc_dictionary_set_uint64(msg, "messageType", 12);
	xpc_object_t x = xpc_data_create_with_dispatch_data(body);
	xpc_dictionary_set_value(msg, "command", x);
	xpc_release(x);
	shim_rows_before_message();
	xpc_object_t reply = xpc_connection_send_message_with_reply_sync(conn, msg);
	xpc_release(msg);
	if (!reply || xpc_get_type(reply) != XPC_TYPE_DICTIONARY) {
		if (reply) xpc_release(reply);
		snprintf(why, cap, "metalhostd did not answer (XPC error)");
		return NULL;
	}
	xpc_object_t fatal = xpc_dictionary_get_value(reply, "fatalError");
	if (fatal && xpc_get_type(fatal) == XPC_TYPE_STRING) {
		snprintf(why, cap, "metalhostd failed on it: %s", xpc_string_get_string_ptr(fatal));
		xpc_release(reply);
		return NULL;
	}
	return reply;
}

// MTLSimRenderPipelineState's initWithDevice:pipelineRef:descriptor: for a tile descriptor: Metal's tile state
// initializer (the label, threadgroupSizeMatchesTileSize), then the device and the reference; and the tile answers
static id xt_state(id dev, uint32_t ref, MTLTileRenderPipelineDescriptor* d, const struct xt_answers* a)
{
	id p = [c_pso alloc];
	struct objc_super sup = { .receiver = p, .super_class = class_getSuperclass(c_pso) };
	p = ((id(*)(struct objc_super*, SEL, id, id))objc_msgSendSuper)(&sup, s_tile_init, dev, d);
	if (!p) return nil;
	*(id*)((char*)p + off_pso_device) = [dev retain];
	*(uint32_t*)((char*)p + off_pso_ref) = ref;
	objc_setAssociatedObject(p, &k_answers, [CLS(NSData) dataWithBytes:a length:sizeof *a], OBJC_ASSOCIATION_RETAIN_NONATOMIC);
	return p;
}

// What the descriptor asks that the tile descriptor metalhostd builds cannot hold, or NULL
static const char* xt_not_carried(MTLTileRenderPipelineDescriptor* d, struct xt_answers* a, char* why, size_t cap)
{
	if ([d respondsToSelector:s_required]) {
		MTLSize r = ((MTLSize(*)(id, SEL))objc_msgSend)(d, s_required);
		if (r.width || r.height || r.depth) {
			snprintf(why, cap, "requiredThreadsPerThreadgroup {%lu, %lu, %lu} (metalhostd's tile descriptor carries none)",
			         (unsigned long)r.width, (unsigned long)r.height, (unsigned long)r.depth);
			return why;
		}
	}
	if ([d respondsToSelector:s_linked]) {
		id lf = ((id(*)(id, SEL))objc_msgSend)(d, s_linked);
		static const char* const lists[] = { "functions", "binaryFunctions", "privateFunctions" };
		for (int i = 0; lf && i < 3; i++) {
			SEL s = sel_registerName(lists[i]);
			if ([lf respondsToSelector:s] && [((id(*)(id, SEL))objc_msgSend)(lf, s) count]) {
				snprintf(why, cap, "linked functions (%s) on a tile render pipeline", lists[i]);
				return why;
			}
		}
	}
	if ([d respondsToSelector:s_preloaded] && [((id(*)(id, SEL))objc_msgSend)(d, s_preloaded) count]) {
		snprintf(why, cap, "preloaded libraries on a tile render pipeline");
		return why;
	}
	uint32_t f[XT_TILE_RPD_COLORS];
	for (uint32_t i = 0; i < XT_TILE_RPD_COLORS; i++) f[i] = (uint32_t)[[[d colorAttachments] objectAtIndexedSubscript:i] pixelFormat];
	int64_t n = xt_imageblock_sample_length(f);
	if (n < 0) {
		snprintf(why, cap, "colour attachment %d: MTLPixelFormat %u has no imageblock texel on the native tile path",
		         (int)(-1 - n), f[-1 - n]);
		return why;
	}
	*a = (struct xt_answers){ 0, 0, 0, (uint64_t)n, [d rasterSampleCount] ? [d rasterSampleCount] : 1 };
	return NULL;
}

unsigned shim_function_ref(id f, char* why, size_t wn);   // simshim_link.m
bool shim_host_ask(const char* key, uint64_t number, uint64_t* answer, char* why, size_t cap);   // simshim.c

// imageblockSampleLength of the state metalhostd just made under the number: it counts an explicit imageblock's struct,
// which only the tile function's code names. Without an answer the state keeps the colours' own length, with a line.
static void xt_ask_sample(uint64_t ask, struct xt_answers* a)
{
	char why[256] = "";
	static int said;
	if (shim_host_ask(XT_ASK_SAMPLE, ask, &a->sample_length, why, sizeof why)) return;
	if (!__atomic_exchange_n(&said, 1, __ATOMIC_RELAXED))
		xt_say("imageblockSampleLength counts a tile pipeline's colours only, no explicit imageblock: metalhostd did "
		       "not answer (%s)", why);
}

// The tile pipeline round trip: a +1 MTLSimRenderPipelineState for the pipeline metalhostd made, or nil and the
// reason (why): metalhostd's, or what kept the descriptor from going or the answer from coming
static id xt_tile_request(id dev, MTLTileRenderPipelineDescriptor* d, char* why, size_t cap)
{
	if (!d) {
		snprintf(why, cap, "no tile render pipeline descriptor");
		return nil;
	}
	id tf = [d tileFunction];
	if (!tf) {
		snprintf(why, cap, "no tile function");
		return nil;
	}
	if (![tf respondsToSelector:s_function_ref]) {
		snprintf(why, cap, "a tile function of class %s, not the simulator's", object_getClassName(tf));
		return nil;
	}
	// the reference metalhostd knows the function by: a library's own function (an _MTLFunction, the app's tile
	// function) has none (functionRef 0) until it is sent, which Metal does for a pipeline's stage functions as it
	// builds the pipeline and never for a tile function here; simshim_link.m sends it the same way, once, as a function
	// variant of its library's metallib listing it alone
	char fwhy[256] = "";
	uint32_t fref = shim_function_ref(tf, fwhy, sizeof fwhy);
	struct xt_answers a;
	if (!fref) {
		snprintf(why, cap, "the tile function has no MetalSerializer reference: %s", fwhy);
		return nil;
	}
	if (xt_not_carried(d, &a, why, cap)) return nil;
	// any process may ask metalhostd: a number no other can guess, and never 0
	uint64_t ask = 0;
	while (!ask) arc4random_buf(&ask, sizeof ask);
	dispatch_data_t data = xt_tile_rpd_data(d, fref, ask);
	if (!data) {
		snprintf(why, cap, "out of memory for the tile render pipeline descriptor");
		return nil;
	}
	id ser = ((id(*)(id, SEL))objc_msgSend)(dev, @selector(serializer));
	id op = [c_op new];
	// 0 where metalhostd gives the reference in its reply (MetalSerializer then makes none), as here
	uint32_t ref = ((uint32_t(*)(id, SEL, dispatch_data_t, id))objc_msgSend)(ser, s_ser_new, data, op);
	dispatch_release(data);
	xpc_object_t reply = xt_send(dev, op, why, cap);
	[op release];
	id state = nil;
	if (reply) {
		size_t n = 0;
		const void* p = xpc_dictionary_get_data(reply, "replyData", &n);
		NSString* msg = nil;
		uint32_t r = p && n ? ((uint32_t(*)(id, SEL, const void*, size_t, NSString**))objc_msgSend)(ser, s_ser_reply, p, n, &msg) : 0;
		if (r) {
			xt_ask_sample(ask, &a);
			state = xt_state(dev, r, d, &a);
			if (!state) snprintf(why, cap, "Metal's tile state initializer made no state of the descriptor");
		} else {
			snprintf(why, cap, "%s", msg ? [msg UTF8String] : !p || !n ? "metalhostd sent no reply data" : "metalhostd gave no reason");
		}
		xpc_release(reply);
	}
	if (!state) ((void (*)(id, SEL, uint32_t))objc_msgSend)(ser, s_ser_release, ref);
	return state;
}

static int pipeline_refusals;

// -newRenderPipelineStateWithTileDescriptor:options:reflection:error:: the state, or nil and the NSError naming the
// refusal. The reflection its options ask for is Metal's own of the tile function (simshim_reflect.m).
static id dev_tile_pipeline(id self, SEL _cmd, MTLTileRenderPipelineDescriptor* d, MTLPipelineOption options,
                            MTLAutoreleasedRenderPipelineReflection* reflection, NSError** error)
{
	(void)_cmd;
	if (reflection) *reflection = nil;
	char why[400], text[480];
	id state = xt_tile_request(self, d, why, sizeof why);
	if (state) {
		if (reflection) *reflection = shim_tile_reflection(self, [d tileFunction], options);
		return state;
	}
	snprintf(text, sizeof text, "x86Sim: tile render pipeline refused: %s", why);
	if (__atomic_fetch_add(&pipeline_refusals, 1, __ATOMIC_RELAXED) < 8) xt_say("%s", text);
	if (error) *error = xt_error(text);
	return nil;
}

// -newRenderPipelineStateWithTileDescriptor:options:completionHandler:: the handler gets the state or nil and that
// NSError, on a global queue as Metal's compiler calls it, never on the caller's stack
static void dev_tile_pipeline_async(id self, SEL _cmd, MTLTileRenderPipelineDescriptor* d, MTLPipelineOption options,
                                    MTLNewRenderPipelineStateWithReflectionCompletionHandler handler)
{
	if (!handler) return;
	MTLTileRenderPipelineDescriptor* copy = [d copy];
	MTLNewRenderPipelineStateWithReflectionCompletionHandler h = [handler copy];
	[self retain];
	dispatch_async(dispatch_get_global_queue(QOS_CLASS_USER_INITIATED, 0), ^{
		@autoreleasepool {
			NSError* e = nil;
			MTLRenderPipelineReflection* reflection = nil;
			id state = dev_tile_pipeline(self, _cmd, copy, options, &reflection, &e);
			h(state, reflection, e);
			[state release];
		}
		[copy release];
		[h release];
		[self release];
	});
}

// -[MTLSimRenderPipelineState requiredThreadsPerTileThreadgroup]: a tile state's descriptor's; {0, 0, 0} for any other
// (no tile function)
static MTLSize pso_required_threads(id self, SEL _cmd)
{
	(void)_cmd;
	struct xt_answers a;
	if (!xt_answers_of(self, &a)) return (MTLSize){ 0, 0, 0 };
	return (MTLSize){ a.width, a.height, a.depth };
}

static IMP pso_sample_length_was, pso_memory_length_was;  // MTLSimRenderPipelineState's own

// -[MTLSimRenderPipelineState imageblockSampleLength]: a tile state's; the runtime's answer for any other
static NSUInteger pso_sample_length(id self, SEL _cmd)
{
	struct xt_answers a;
	if (xt_answers_of(self, &a)) return (NSUInteger)a.sample_length;
	return ((NSUInteger(*)(id, SEL))pso_sample_length_was)(self, _cmd);
}

// -[MTLSimRenderPipelineState imageblockMemoryLengthForDimensions:]: a tile state's sample length times the width, the
// height and the raster sample count, the depth not counted (metal2vulkan's rule, measured on an M3 Max and an M4);
// the runtime's answer for any other
static NSUInteger pso_memory_length(id self, SEL _cmd, MTLSize s)
{
	struct xt_answers a;
	if (xt_answers_of(self, &a)) return (NSUInteger)(a.sample_length * s.width * s.height * a.samples);
	return ((NSUInteger(*)(id, SEL, MTLSize))pso_memory_length_was)(self, _cmd, s);
}

// ---------------------------------------------------------------------------------------------------------------
// The render encoder's tile stage

static ptrdiff_t off_stream;  // MTLSerializerCommandEncoder.stream (MTLSimCommandBuffer); 0: no command can be written
static SEL s_bytes, s_bytes_retry, s_splits, s_add_resource, s_add_state, s_buffer_ref, s_texture_ref, s_sampler_ref;
static int refusals;

static id xt_stream(id enc) { return *(id*)((char*)enc + off_stream); }

// n bytes of a command's payload in the encoder's stream (MetalSerializer's getCommandBytesRetry:forCommand:: one
// more try after a split), zeroed
static void* xt_cmd(id enc, uint32_t type, uint32_t n)
{
	void* p = ((void* (*)(id, SEL, uint64_t, uint32_t))objc_msgSend)(enc, s_bytes_retry, n, type);
	if (p) memset(p, 0, n);
	else xt_say("no room for a %u-byte command in the command stream: dropped", n);
	return p;
}

// What cannot be carried: XT_REFUSE with the reason, so metalhostd fails the command buffer
static void xt_refuse(id enc, const char* fmt, ...) __attribute__((format(printf, 2, 3)));
static void xt_refuse(id enc, const char* fmt, ...)
{
	char text[480];
	va_list ap;
	va_start(ap, fmt);
	vsnprintf(text, sizeof text, fmt, ap);
	va_end(ap);
	if (__atomic_fetch_add(&refusals, 1, __ATOMIC_RELAXED) < 8) xt_say("refused: %s", text);
	uint32_t n = (uint32_t)strlen(text);
	uint8_t* p = xt_cmd(enc, XT_REFUSE, (uint32_t)sizeof(struct xt_refuse) + n);
	if (!p) return;
	memcpy(p, &n, 4);
	memcpy(p + sizeof(struct xt_refuse), text, n);
}

// The simulator's reference of a resource (0 for nil); 0 when it is not the simulator's (*ok cleared)
static uint32_t xt_ref(id o, SEL getter, int* ok)
{
	if (!o) return 0;
	if (![o respondsToSelector:getter]) {
		*ok = 0;
		return 0;
	}
	return ((uint32_t(*)(id, SEL))objc_msgSend)(o, getter);
}

static int xt_index_fits(id enc, SEL cmd, NSUInteger index)
{
	if (index <= UINT32_MAX) return 1;
	xt_refuse(enc, "%s: index %lu", sel_getName(cmd), (unsigned long)index);
	return 0;
}

static void xt_buffer(id enc, SEL cmd, id b, NSUInteger offset, NSUInteger index)
{
	int ok = 1;
	uint32_t ref = xt_ref(b, s_buffer_ref, &ok);
	if (!ok) {
		xt_refuse(enc, "%s: a buffer of class %s, not the simulator's", sel_getName(cmd), object_getClassName(b));
		return;
	}
	if (!xt_index_fits(enc, cmd, index)) return;
	if (b) ((BOOL(*)(id, SEL, id, BOOL))objc_msgSend)(xt_stream(enc), s_add_resource, b, NO);
	struct xt_buffer* c = xt_cmd(enc, XT_BUFFER, sizeof *c);
	if (c) *c = (struct xt_buffer){ (uint32_t)index, ref, offset };
}

static void xt_texture(id enc, SEL cmd, id t, NSUInteger index)
{
	int ok = 1;
	uint32_t ref = xt_ref(t, s_texture_ref, &ok);
	if (!ok) {
		xt_refuse(enc, "%s: a texture of class %s, not the simulator's", sel_getName(cmd), object_getClassName(t));
		return;
	}
	if (!xt_index_fits(enc, cmd, index)) return;
	if (t) ((BOOL(*)(id, SEL, id, BOOL))objc_msgSend)(xt_stream(enc), s_add_resource, t, NO);
	struct xt_texture* c = xt_cmd(enc, XT_TEXTURE, sizeof *c);
	if (c) *c = (struct xt_texture){ (uint32_t)index, ref };
}

static void xt_sampler(id enc, SEL cmd, id s, int lod, float mn, float mx, NSUInteger index)
{
	int ok = 1;
	uint32_t ref = xt_ref(s, s_sampler_ref, &ok);
	if (!ok) {
		xt_refuse(enc, "%s: a sampler of class %s, not the simulator's", sel_getName(cmd), object_getClassName(s));
		return;
	}
	if (!xt_index_fits(enc, cmd, index)) return;
	if (s) ((BOOL(*)(id, SEL, id))objc_msgSend)(xt_stream(enc), s_add_state, s);
	struct xt_sampler* c = xt_cmd(enc, XT_SAMPLER, sizeof *c);
	if (c) *c = (struct xt_sampler){ (uint32_t)index, ref, (uint32_t)lod, mn, mx };
}

static void enc_buffer(id self, SEL _cmd, id b, NSUInteger offset, NSUInteger index) { xt_buffer(self, _cmd, b, offset, index); }

static void enc_buffers(id self, SEL _cmd, const id* bs, const NSUInteger* offsets, NSRange r)
{
	for (NSUInteger k = 0; k < r.length; k++) xt_buffer(self, _cmd, bs[k], offsets ? offsets[k] : 0, r.location + k);
}

static void enc_buffer_offset(id self, SEL _cmd, NSUInteger offset, NSUInteger index)
{
	if (!xt_index_fits(self, _cmd, index)) return;
	struct xt_buffer_offset* c = xt_cmd(self, XT_BUFFER_OFFSET, sizeof *c);
	if (c) *c = (struct xt_buffer_offset){ (uint32_t)index, 0, offset };
}

static void enc_bytes(id self, SEL _cmd, const void* bytes, NSUInteger length, NSUInteger index)
{
	if (length > (1u << 24)) {
		xt_refuse(self, "%s: %lu bytes", sel_getName(_cmd), (unsigned long)length);
		return;
	}
	if (!xt_index_fits(self, _cmd, index)) return;
	uint8_t* p = xt_cmd(self, XT_BYTES, (uint32_t)(sizeof(struct xt_bytes) + length));
	if (!p) return;
	struct xt_bytes h = { (uint32_t)index, (uint32_t)length };
	memcpy(p, &h, sizeof h);
	if (length) memcpy(p + sizeof h, bytes, length);
}

static void enc_texture(id self, SEL _cmd, id t, NSUInteger index) { xt_texture(self, _cmd, t, index); }

static void enc_textures(id self, SEL _cmd, const id* ts, NSRange r)
{
	for (NSUInteger k = 0; k < r.length; k++) xt_texture(self, _cmd, ts[k], r.location + k);
}

static void enc_sampler(id self, SEL _cmd, id s, NSUInteger index) { xt_sampler(self, _cmd, s, 0, 0, 0, index); }

static void enc_samplers(id self, SEL _cmd, const id* ss, NSRange r)
{
	for (NSUInteger k = 0; k < r.length; k++) xt_sampler(self, _cmd, ss[k], 0, 0, 0, r.location + k);
}

static void enc_sampler_lod(id self, SEL _cmd, id s, float mn, float mx, NSUInteger index)
{
	xt_sampler(self, _cmd, s, 1, mn, mx, index);
}

static void enc_samplers_lod(id self, SEL _cmd, const id* ss, const float* mn, const float* mx, NSRange r)
{
	for (NSUInteger k = 0; k < r.length; k++) xt_sampler(self, _cmd, ss[k], 1, mn[k], mx[k], r.location + k);
}

static char k_pass;  // on an encoder: the struct xt_pass its first use of tile memory sends (cb_render_encoder), as NSData

static void xt_send_pass(id enc)
{
	NSData* pass = objc_getAssociatedObject(enc, &k_pass);
	if (!pass) return;
	struct xt_pass* c = xt_cmd(enc, XT_PASS, sizeof *c);
	if (c) memcpy(c, [pass bytes], sizeof *c);
	objc_setAssociatedObject(enc, &k_pass, nil, OBJC_ASSOCIATION_RETAIN_NONATOMIC);
}

// setThreadgroupMemoryLength:offset:atIndex:: threadgroup memory of the tile and fragment functions. A pass may have
// draws that use it and no tile dispatch, so what the pass reserves goes in front of it too.
static void enc_tgmem(id self, SEL _cmd, NSUInteger length, NSUInteger offset, NSUInteger index)
{
	if (!xt_fits(length, offset, index)) {
		xt_refuse(self, "%s %lu offset %lu at index %lu: past 32 bits", sel_getName(_cmd), (unsigned long)length,
		          (unsigned long)offset, (unsigned long)index);
		return;
	}
	xt_send_pass(self);
	struct xt_tgmem* c = xt_cmd(self, XT_TGMEM, sizeof *c);
	if (c) *c = (struct xt_tgmem){ (uint32_t)index, (uint32_t)length, (uint32_t)offset };
}

// dispatchThreadsPerTile:, written as MetalSerializer writes a draw: handleSplits (the encoder's state again after its
// stream split) then the command, twice
static void enc_dispatch(id self, SEL _cmd, MTLSize s)
{
	if (!xt_fits(s.width, s.height, s.depth)) {
		xt_refuse(self, "%s: a size past 32 bits", sel_getName(_cmd));
		return;
	}
	xt_send_pass(self);
	for (int i = 0; i < 2; i++) {
		if (!((BOOL(*)(id, SEL))objc_msgSend)(self, s_splits)) continue;
		struct xt_dispatch* c = ((void* (*)(id, SEL, uint64_t, uint32_t))objc_msgSend)(self, s_bytes, sizeof *c, XT_DISPATCH);
		if (c) {
			*c = (struct xt_dispatch){ (uint32_t)s.width, (uint32_t)s.height, (uint32_t)s.depth };
			return;
		}
	}
	xt_say("no room for dispatchThreadsPerTile: in the command stream: dropped");
}

// ---------------------------------------------------------------------------------------------------------------
// The render encoder's tile size

// What the host's GPU offers (simshim_carry.m): asked of metalhostd once, as the device answers its first feature query
uint32_t shim_carry_offers(id dev);

// The tile size of the pass on `dev` that `d` describes, for the encoders of Metal 4 (simshim_mtl4.m) and Metal 3. YES where
// the pass has several samples a pixel, in which case the size can depend on the tile memory
__attribute__((visibility("hidden"))) BOOL shim_tile_size(id<MTLDevice> dev, MTLRenderPassDescriptor* d, NSUInteger* width, NSUInteger* height)
{
	uint32_t formats[XT_TILE_RPD_COLORS] = { 0 };
	id<MTLTexture> any = nil;
	for (uint32_t i = 0; i < XT_TILE_RPD_COLORS; i++) {
		id<MTLTexture> t = [[[d colorAttachments] objectAtIndexedSubscript:i] texture];
		if (!t) continue;
		formats[i] = (uint32_t)[t pixelFormat];
		if (!any) any = t;
	}
	if (!any) any = [[d depthAttachment] texture];
	if (!any) any = [[d stencilAttachment] texture];
	NSUInteger samples = any ? [any sampleCount] : [d defaultRasterSampleCount];
	uint64_t w = [d tileWidth], h = [d tileHeight];
	uint32_t memory = samples > 1 ? shim_tile_memory(shim_carry_offers(dev)) : 0;
	xt_tile_size(formats, (uint32_t)samples, memory, [d imageblockSampleLength], &w, &h);
	*width = (NSUInteger)w;
	*height = (NSUInteger)h;
	return samples > 1;
}

static char k_visibility;  // on a render pass descriptor: the type shim_pass_visibility gave it, as NSNumber

// Gives `d` a visibilityResultType its class has no property for: iOS 27.3's MTLRenderPassDescriptor has none, and the
// Metal 4 pass that `d` is made from does (simshim_mtl4.m)
__attribute__((visibility("hidden"))) void shim_pass_visibility(MTLRenderPassDescriptor* d, NSUInteger type)
{
	objc_setAssociatedObject(d, &k_visibility, type ? [CLS(NSNumber) numberWithUnsignedInteger:type] : nil,
	                         OBJC_ASSOCIATION_RETAIN_NONATOMIC);
}

static uint32_t xt_visibility_type(MTLRenderPassDescriptor* d)
{
	SEL type = sel_registerName("visibilityResultType");
	if ([d respondsToSelector:type]) return (uint32_t)((NSInteger(*)(id, SEL))objc_msgSend)(d, type);
	return (uint32_t)[objc_getAssociatedObject(d, &k_visibility) unsignedIntegerValue];
}

static IMP cb_render_was;  // MTLSimCommandBuffer's own renderCommandEncoderWithDescriptor:
static ptrdiff_t off_tile_width, off_tile_height;  // MTLSerializerRenderCommandEncoder's tileWidth and tileHeight

static id cb_render_encoder(id self, SEL _cmd, MTLRenderPassDescriptor* d)
{
	id enc = ((id(*)(id, SEL, id))cb_render_was)(self, _cmd, d);
	if (!enc || !d) return enc;
	NSUInteger w, h;
	BOOL by_memory = shim_tile_size([(id<MTLCommandBuffer>)self device], d, &w, &h);
	*(NSUInteger*)((char*)enc + off_tile_width) = w;
	*(NSUInteger*)((char*)enc + off_tile_height) = h;
	struct xt_pass c = { [d tileWidth], [d tileHeight], [d imageblockSampleLength], [d threadgroupMemoryLength] };
	// mtlvk cannot know which tile memory this answer went by, so the pass names the size as if the app had
	if (by_memory) c.tile_width = w, c.tile_height = h;
	if (c.tile_width || c.tile_height || c.sample_length || c.threadgroup_length)
		objc_setAssociatedObject(enc, &k_pass, [CLS(NSData) dataWithBytes:&c length:sizeof c],
		                         OBJC_ASSOCIATION_RETAIN_NONATOMIC);
	struct xt_pass_counts n = { (uint32_t)[d defaultRasterSampleCount], xt_visibility_type(d) };
	if (off_stream && (n.raster_samples || n.visibility_type)) {
		struct xt_pass_counts* p = xt_cmd(enc, XT_PASS_COUNTS, sizeof *p);
		if (p) *p = n;
	}
	return enc;
}

// ---------------------------------------------------------------------------------------------------------------
// Setup: once MTLSimDriver's classes are there. tests/metal/coverage/apicov.py reads the hook tables: its IMPL_TABLES
// (tile_device_hooks, tile_encoder_hooks, tile_pso_hooks: what libsimshim carries) and its TABLES (tile_tgmem_hooks:
// what it answers only for metalhostd and mtlvk to refuse by name).

struct xt_hook { const char* sel; IMP imp; const char* types; };

// MTLSimDevice's own entry points, which abort
static const struct xt_hook tile_device_hooks[] = {
	{ "newRenderPipelineStateWithTileDescriptor:options:reflection:error:", (IMP)dev_tile_pipeline, "@@:@Q^@^@" },
	{ "newRenderPipelineStateWithTileDescriptor:options:completionHandler:", (IMP)dev_tile_pipeline_async, "v@:@Q@?" },
};

// MTLSimRenderCommandEncoder: MetalSerializer's raising methods (MTLSerializerRenderCommandEncoder), or Metal's default
static const struct xt_hook tile_encoder_hooks[] = {
	{ "setTileBuffer:offset:atIndex:", (IMP)enc_buffer, "v@:@QQ" },
	{ "setTileBufferOffset:atIndex:", (IMP)enc_buffer_offset, "v@:QQ" },
	{ "setTileBuffers:offsets:withRange:", (IMP)enc_buffers, "v@:^@^Q{=QQ}" },
	{ "setTileBytes:length:atIndex:", (IMP)enc_bytes, "v@:^vQQ" },
	{ "setTileTexture:atIndex:", (IMP)enc_texture, "v@:@Q" },
	{ "setTileTextures:withRange:", (IMP)enc_textures, "v@:^@{=QQ}" },
	{ "setTileSamplerState:atIndex:", (IMP)enc_sampler, "v@:@Q" },
	{ "setTileSamplerStates:withRange:", (IMP)enc_samplers, "v@:^@{=QQ}" },
	{ "setTileSamplerState:lodMinClamp:lodMaxClamp:atIndex:", (IMP)enc_sampler_lod, "v@:@ffQ" },
	{ "setTileSamplerStates:lodMinClamps:lodMaxClamps:withRange:", (IMP)enc_samplers_lod, "v@:^@^f^f{=QQ}" },
	{ "dispatchThreadsPerTile:", (IMP)enc_dispatch, "v@:{=QQQ}" },
};

// MTLSimRenderCommandEncoder, as tile_encoder_hooks: threadgroup memory of tile and fragment functions, which a plain
// mtlvk refuses by name (C_RE_TGMEM, tests/metal/native/tile.md)
static const struct xt_hook tile_tgmem_hooks[] = {
	{ "setThreadgroupMemoryLength:offset:atIndex:", (IMP)enc_tgmem, "v@:QQQ" },
};

// MTLSimRenderPipelineState: methods it lacks
static const struct xt_hook tile_pso_hooks[] = {
	{ "requiredThreadsPerTileThreadgroup", (IMP)pso_required_threads, "{=QQQ}@:" },
};

// MTLSimRenderPipelineState's own methods that answer 0 for every state: a tile state answers its own, any other the
// runtime's (each kept: pso_sample_length_was, pso_memory_length_was)
static const struct xt_hook tile_pso_own[] = {
	{ "imageblockSampleLength", (IMP)pso_sample_length, "Q@:" },
	{ "imageblockMemoryLengthForDimensions:", (IMP)pso_memory_length, "Q@:{=QQQ}" },
};

// Adds a table's methods to `cls` where the runtime's answer is the one written for: MetalSerializer's own method
// (`from`, which raises), Metal's default (`base`'s), or, with neither, none at all (the types then are the protocol
// `proto`'s). The entry's types are checked against the method it replaces, or the protocol's; an own method of `cls`
// is a newer runtime's: kept.
static int xt_add_table(Class cls, const char* name, Class from, Class base, const char* proto, const struct xt_hook* t,
                        size_t n)
{
	int added = 0;
	Protocol* p = proto ? objc_getProtocol(proto) : NULL;
	for (size_t i = 0; i < n; i++) {
		SEL s = sel_registerName(t[i].sel);
		if (xt_own(cls, s)) {
			xt_say("%s answers -%s itself: kept", name, t[i].sel);
			continue;
		}
		IMP cur = class_getMethodImplementation(cls, s);
		Method was = from ? xt_own(from, s) : NULL, dflt = base ? class_getInstanceMethod(base, s) : NULL;
		const char* types = NULL;
		if (was && cur == method_getImplementation(was)) {
			if (xt_types_are(was, t[i].types, class_getName(from))) types = method_getTypeEncoding(was);
		} else if (dflt && cur == method_getImplementation(dflt)) {
			if (xt_types_are(dflt, t[i].types, class_getName(base))) types = method_getTypeEncoding(dflt);
		} else if (proto && !class_respondsToSelector(cls, s)) {
			// none at all: the protocol's types where this runtime's Metal declares the method; where it does not
			// (iOS 27.3's MTLRenderPipelineState has no requiredThreadsPerTileThreadgroup, which the SDK an app is
			// built with declares), the ones written for, each struct anonymous as in Metal's encodings
			struct objc_method_description d = { NULL, NULL };
			if (p) d = protocol_getMethodDescription(p, s, YES, YES);
			if (p && !d.types) d = protocol_getMethodDescription(p, s, NO, YES);
			char got[256] = "";
			if (d.types) xt_norm(d.types, got, sizeof got);
			if (!d.types) types = xt_anon(t[i].types);
			else if (strcmp(got, t[i].types) == 0) types = d.types;
			else xt_say("%s's -%s is %s, not the %s this was written for: left out", proto, t[i].sel, d.types,
			            t[i].types);
		} else {
			xt_say("%s's -%s is not the runtime's this was written for: kept", name, t[i].sel);
		}
		if (types && class_addMethod(cls, s, t[i].imp, types)) added++;
	}
	return added;
}

// MTLSimRenderPipelineState as written for: Metal's tile state initializer on its superclass, MTLSimFunction's
// functionRef, and the _device and _pipelineRef its own initializer sets
static int xt_pso_ok(void)
{
	Class rps = c_pso ? class_getSuperclass(c_pso) : Nil, fn = CLS(MTLSimFunction);
	if (!xt_responds(rps, "_MTLRenderPipelineState", s_tile_init) || !xt_responds(fn, "MTLSimFunction", s_function_ref))
		return 0;
	Method init = class_getInstanceMethod(rps, s_tile_init), ref = class_getInstanceMethod(fn, s_function_ref);
	if (!xt_types_are(init, "@@:@@", "_MTLRenderPipelineState") || !xt_types_are(ref, "I@:", "MTLSimFunction")) return 0;
	Ivar dv = xt_own_ivar(c_pso, "_device"), rv = xt_own_ivar(c_pso, "_pipelineRef");
	if (!dv || !rv || ivar_getTypeEncoding(dv)[0] != '@' || strcmp(ivar_getTypeEncoding(rv), "I") != 0) {
		xt_say("MTLSimRenderPipelineState has no _device / _pipelineRef as written for");
		return 0;
	}
	off_pso_device = ivar_getOffset(dv);
	off_pso_ref = ivar_getOffset(rv);
	return 1;
}

static void xt_install_device(Class dev)
{
	Class ser = CLS(MTLSerializer);
	if (!ser || !c_op) {
		xt_say("no MTLSerializer or MTLSimOperation: tile render pipelines stay the runtime's");
		return;
	}
	s_ser_new = sel_registerName("newRenderPipelineStateWithSerializedDescriptor:allocator:");
	s_ser_reply = sel_registerName("handleNewObjectReplyData:replyDataSize:errorMessage:");
	s_ser_release = sel_registerName("releaseRenderPipelineStateRef:");
	s_tile_init = sel_registerName("initWithDeviceAndTileDesc:tilePipelineStateDescriptor:");
	s_function_ref = sel_registerName("functionRef");
	s_required = sel_registerName("requiredThreadsPerThreadgroup");
	s_linked = sel_registerName("linkedFunctions");
	s_preloaded = sel_registerName("preloadedLibraries");
	if (!xt_responds(dev, "MTLSimDevice", @selector(serializer)) || !xt_responds(dev, "MTLSimDevice", @selector(compilerConnection)) ||
	    !xt_responds(ser, "MTLSerializer", s_ser_new) || !xt_responds(ser, "MTLSerializer", s_ser_reply) ||
	    !xt_responds(ser, "MTLSerializer", s_ser_release))
		return;
	// no state can be made for a pipeline metalhostd makes: the entry points stay the runtime's (they abort)
	if (!xt_pso_ok()) {
		xt_say("MTLSimRenderPipelineState or MTLSimFunction is not the one written for: tile render pipelines stay the runtime's");
		return;
	}
	// MTLSimDevice's own entry points (they abort): replaced in place, like the runtime's would be
	for (size_t i = 0; i < sizeof tile_device_hooks / sizeof *tile_device_hooks; i++) {
		Method own = xt_own(dev, sel_registerName(tile_device_hooks[i].sel));
		if (!own) {
			xt_say("MTLSimDevice has no -%s of its own: kept", tile_device_hooks[i].sel);
			continue;
		}
		if (xt_types_are(own, tile_device_hooks[i].types, "MTLSimDevice"))
			method_setImplementation(own, tile_device_hooks[i].imp);
	}
}

// Replaces MTLSimRenderPipelineState's own methods of tile_pso_own, keeping each for the states that are not tile
// states; one the class does not have, or of other types, stays as it is (a tile state then answers it so too)
static void xt_install_pso(Class pso)
{
	IMP* was[] = { &pso_sample_length_was, &pso_memory_length_was };
	for (size_t i = 0; i < sizeof tile_pso_own / sizeof *tile_pso_own; i++) {
		Method own = xt_own(pso, sel_registerName(tile_pso_own[i].sel));
		if (!own) {
			xt_say("MTLSimRenderPipelineState has no -%s of its own: kept", tile_pso_own[i].sel);
			continue;
		}
		if (!xt_types_are(own, tile_pso_own[i].types, "MTLSimRenderPipelineState")) continue;
		*was[i] = method_getImplementation(own);
		method_setImplementation(own, tile_pso_own[i].imp);
	}
}

static void xt_install_encoder(Class enc)
{
	Class base = CLS(_MTLCommandEncoder), ser = CLS(MTLSerializerCommandEncoder), rser = CLS(MTLSerializerRenderCommandEncoder);
	s_bytes = sel_registerName("getCommandBytes:forCommand:");
	s_bytes_retry = sel_registerName("getCommandBytesRetry:forCommand:");
	s_splits = sel_registerName("handleSplits");
	s_add_resource = sel_registerName("addResourceReference:isWrite:");
	s_add_state = sel_registerName("addStateReference:");
	s_buffer_ref = sel_registerName("bufferRef");
	s_texture_ref = sel_registerName("textureRef");
	s_sampler_ref = sel_registerName("samplerRef");
	Ivar st = ser ? xt_own_ivar(ser, "stream") : NULL;
	Class cb = CLS(MTLSimCommandBuffer);
	if (!base || !rser || !st || ivar_getTypeEncoding(st)[0] != '@' || !xt_responds(ser, "MTLSerializerCommandEncoder", s_bytes) ||
	    !xt_responds(ser, "MTLSerializerCommandEncoder", s_bytes_retry) || !xt_responds(rser, "MTLSerializerRenderCommandEncoder", s_splits) ||
	    !xt_responds(cb, "MTLSimCommandBuffer", s_add_resource) || !xt_responds(cb, "MTLSimCommandBuffer", s_add_state)) {
		xt_say("MetalSerializer's render encoder is not the one written for: tile encoder calls stay the runtime's");
		return;
	}
	off_stream = ivar_getOffset(st);
	xt_add_table(enc, "MTLSimRenderCommandEncoder", rser, base, NULL, tile_encoder_hooks,
	             sizeof tile_encoder_hooks / sizeof *tile_encoder_hooks);
	xt_add_table(enc, "MTLSimRenderCommandEncoder", rser, base, NULL, tile_tgmem_hooks,
	             sizeof tile_tgmem_hooks / sizeof *tile_tgmem_hooks);
}

// The encoder's tile size: where MetalSerializer's encoder keeps it as written for, and MTLSimCommandBuffer makes the
// encoders itself (Metal's parallel encoder asks it for each of its own)
static void xt_install_tile_size(void)
{
	Class cb = CLS(MTLSimCommandBuffer), rser = CLS(MTLSerializerRenderCommandEncoder);
	Method make = cb ? xt_own(cb, sel_registerName("renderCommandEncoderWithDescriptor:")) : NULL;
	Ivar w = rser ? xt_own_ivar(rser, "tileWidth") : NULL, h = rser ? xt_own_ivar(rser, "tileHeight") : NULL;
	if (!make || !w || !h || strcmp(ivar_getTypeEncoding(w), "Q") != 0 || strcmp(ivar_getTypeEncoding(h), "Q") != 0) {
		xt_say("MetalSerializer's render encoder keeps no tile size as written for: its tileWidth and tileHeight stay the runtime's");
		return;
	}
	if (!xt_types_are(make, "@@:@", "MTLSimCommandBuffer")) return;
	off_tile_width = ivar_getOffset(w);
	off_tile_height = ivar_getOffset(h);
	cb_render_was = method_getImplementation(make);
	method_setImplementation(make, (IMP)cb_render_encoder);
}

// Called for every image dyld adds, and again by shim_tile_load after each dlopen (simshim.c): dyld calls a dlopen's
// add-image callbacks before the image's classes are registered, and Metal dlopens MTLSimDriver when the first device
// is made (tests/metal/native/test_simshim_hooks.py)
static void tile_added(const struct mach_header* mh, intptr_t slide)
{
	static int done;
	(void)mh, (void)slide;
	if (__atomic_load_n(&done, __ATOMIC_ACQUIRE)) return;
	Class dev = objc_getClass("MTLSimDevice"), enc = objc_getClass("MTLSimRenderCommandEncoder"),
	      pso = objc_getClass("MTLSimRenderPipelineState"), op = objc_getClass("MTLSimOperation");
	if (!dev || !enc || !pso || !op) return;
	if (__atomic_exchange_n(&done, 1, __ATOMIC_ACQ_REL)) return;
	c_op = op;
	c_pso = pso;
	xt_install_pso(pso);
	xt_install_device(dev);
	xt_install_encoder(enc);
	xt_install_tile_size();
	xt_add_table(pso, "MTLSimRenderPipelineState", Nil, Nil, "MTLRenderPipelineState", tile_pso_hooks,
	             sizeof tile_pso_hooks / sizeof *tile_pso_hooks);
}

// after each dlopen (simshim.c shim_metal_dlopen): MTLSimDriver's classes are registered by then
__attribute__((visibility("hidden"))) void shim_tile_load(void)
{
	tile_added(NULL, 0);
}

__attribute__((constructor)) static void shim_tile_setup(void)
{
	_dyld_register_func_for_add_image(tile_added);
}
