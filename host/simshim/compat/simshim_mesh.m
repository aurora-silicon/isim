// x86Sim: Metal 3 mesh shading (object and mesh stages) for simulator clients.
//
// The simulator runtime (iOS 27.3) has none. MTLSimDevice's four newRenderPipelineStateWithMeshDescriptor: entry
// points abort ("not supported in the simulator"); the render encoder MetalSerializer gives the client
// (MTLSimRenderCommandEncoder) has no object or mesh binds and no mesh draws, so Metal's defaults answer them
// (doesNotRecognizeSelector, and a drawMesh* that calls itself). metalhostd's VKMTL device and encoder already carry
// mesh pipelines and mesh draws to mtlvk (vkmtl.m "Mesh and tessellation").
//
// The simulator's compiler (MTLCompilerService) aborts on object and mesh functions too: its function type check is
// patched to give them a kernel's checks (simshim_meshcc.h).
//
// Here, as the runtime does for vertex pipelines:
// - the four entry points run Metal's own (_MTLDevice) mesh pipeline flow, which compiles each stage with the
//   simulator's compiler and calls the device back for the rest. The device hooks it needs are added the way
//   MTLSimDevice has them for the vertex and fragment stages: no function keys, a function variant made on metalhostd
//   from each stage's compiled IR (MTLSimDevice's newFunctionVariantWithCompilerOutput:functionType:), and the
//   pipeline: Metal's serialized MTLMeshRenderPipelineDescriptor (made again from the render pipeline descriptor
//   Metal's flow hands the device, with the variants' functions), after XMS_MESH_RPD_MARKER, through
//   MetalSerializer's render pipeline operation on the compiler connection (what
//   newRenderPipelineWithDescriptor:vertexVariant:fragmentVariant:errorMessage: sends). metalhostd builds it on its
//   VKMTL device; the reply becomes an MTLSimRenderPipelineState. A pipeline metalhostd or mtlvk refuses comes back
//   as nil and the host's reason (an NSError from the sync entry points, the completion handler's error from the
//   async ones);
// - MTLSimRenderCommandEncoder gets the object and mesh stage binds and the mesh draws, each written into its
//   command stream as a command of simshim_meshstream.h; metalhostd applies them to its VKMTL render encoder. What
//   cannot be carried (acceleration structures and function tables in these stages, sizes past 32 bits) is refused
//   there: the encoder writes XMS_REFUSE with the reason, and mtlvk fails the command buffer with it (none of its work
//   runs), never drawing without it. MetalSerializer's own acceleration structure and function table binds of these
//   stages (MTLReportFailure "Not implemented") are replaced by that refusal;
// - MTLSimRenderPipelineState answers requiredThreadsPerObjectThreadgroup and requiredThreadsPerMeshThreadgroup, which
//   it lacks: 0 in every dimension, as no descriptor of this runtime can require a size.
// tests/metal/coverage/apicov.py reads these tables (IMPL_TABLES) as what libsimshim carries.
// Every method is replaced or added only where the runtime's is the one described above (its own aborting entry
// point, Metal's default on the encoder) and its type encoding is the one written for; otherwise a line says so and
// the runtime keeps its own. X86SIM_METAL_MESH=0 leaves the runtime alone; X86SIM_METAL_MESH=log also says what went
// in. tests/metal/native/mesh_tess.md has what mtlvk then draws and refuses.
#import <Metal/Metal.h>
#include <dispatch/dispatch.h>
#include <errno.h>
#include <stdbool.h>
#include <mach-o/dyld.h>
#include <objc/message.h>
#include <objc/runtime.h>
#include <stdarg.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <xpc/xpc.h>
#include <libkern/OSCacheControl.h>
#include <mach-o/getsect.h>
#include "simshim_meshstream.h"
#include "simshim_meshcc.h"
void shim_rows_before_message(void);   // simshim_rows.c

#pragma clang diagnostic ignored "-Wunguarded-availability"
#pragma clang diagnostic ignored "-Wunguarded-availability-new"
#pragma clang diagnostic ignored "-Wdeprecated-declarations"
#pragma clang diagnostic ignored "-Wobjc-method-access"

// libsimshim links no Foundation: its classes are looked up at run time (every Metal client has it)
#define CLS(n) ((Class)objc_getClass(#n))

static int mesh_on, mesh_log;

static void ms_say(const char* fmt, ...) __attribute__((format(printf, 1, 2)));
static void ms_say(const char* fmt, ...)
{
	va_list ap;
	va_start(ap, fmt);
	fputs("simshim mesh: ", stderr);
	vfprintf(stderr, fmt, ap);
	fputc('\n', stderr);
	va_end(ap);
}

// A type encoding without frame offsets, const qualifiers or struct names ("v40@0:8r^@16{_NSRange=QQ}24" ->
// "v@:^@{=QQ}"): MTLSize is an anonymous struct in Metal's encodings, a named one in ours
static void ms_norm(const char* in, char* out, size_t cap)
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

static int ms_types_are(Method m, const char* want, const char* cls)
{
	char got[256];
	ms_norm(method_getTypeEncoding(m), got, sizeof got);
	if (strcmp(got, want) == 0) return 1;
	ms_say("Metal's -[%s %s] is %s, not the %s this was written for: the runtime keeps its own", cls,
	       sel_getName(method_getName(m)), method_getTypeEncoding(m), want);
	return 0;
}

// The method of `c`'s own method list (not inherited), or NULL
static Method ms_own(Class c, SEL s)
{
	unsigned n = 0;
	Method* ms = class_copyMethodList(c, &n);
	Method r = NULL;
	for (unsigned i = 0; i < n && !r; i++)
		if (method_getName(ms[i]) == s) r = ms[i];
	free(ms);
	return r;
}

static Ivar ms_own_ivar(Class c, const char* name)
{
	unsigned n = 0;
	Ivar* vs = class_copyIvarList(c, &n);
	Ivar r = NULL;
	for (unsigned i = 0; i < n && !r; i++)
		if (strcmp(ivar_getName(vs[i]), name) == 0) r = vs[i];
	free(vs);
	return r;
}

// ---------------------------------------------------------------------------------------------------------------
// Pipelines

static Class c_op, c_pso;           // MTLSimOperation, MTLSimRenderPipelineState
static ptrdiff_t off_pso_device, off_pso_ref;
static SEL s_mesh_init, s_variant, s_ser_new, s_ser_reply, s_ser_release, s_serialize;

static void* dev_function_key(id self, SEL _cmd, id desc, NSUInteger options, id next, unsigned long long* size)
{
	(void)self, (void)_cmd, (void)desc, (void)options, (void)next;
	if (size) *size = 0;
	return NULL;
}

static void dev_function_key_free(id self, SEL _cmd, void* key, unsigned long long size)
{
	(void)self, (void)_cmd, (void)key, (void)size;
}

static id dev_variant(id self, SEL _cmd, id output, id stats, MTLFunctionType type)
{
	(void)_cmd, (void)stats;
	id v = ((id(*)(id, SEL, id, NSUInteger))objc_msgSend)(self, s_variant, output, type);
	if (mesh_log)
		ms_say("variant of type %lu: %s %p (output %s)", (unsigned long)type, v ? object_getClassName(v) : "nil", v,
		       output ? object_getClassName(output) : "nil");
	return v;
}

static id dev_object_variant(id self, SEL _cmd, id output, id stats)
{
	return dev_variant(self, _cmd, output, stats, MTLFunctionTypeObject);
}

static id dev_mesh_variant(id self, SEL _cmd, id output, id stats)
{
	return dev_variant(self, _cmd, output, stats, MTLFunctionTypeMesh);
}

static id ms_no_pipeline(NSString** errorMessage, const char* why)
{
	ms_say("mesh render pipeline refused: %s", why);
	if (errorMessage) *errorMessage = [CLS(NSString) stringWithUTF8String:why];
	return nil;
}

// MetalSerializer's operation with reply (message type 12) on the compiler connection, as MTLSimDriver
// sends one; the reply dictionary (+1), or NULL with the reason
static xpc_object_t ms_send(id dev, id op, const char** why)
{
	xpc_connection_t conn = ((xpc_connection_t(*)(id, SEL))objc_msgSend)(dev, @selector(compilerConnection));
	dispatch_data_t body = ((dispatch_data_t(*)(id, SEL))objc_msgSend)(op, @selector(data));
	if (!conn || !body) {
		*why = "the simulator device has no compiler connection";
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
		*why = "metalhostd did not answer the mesh render pipeline (XPC error)";
		return NULL;
	}
	xpc_object_t fatal = xpc_dictionary_get_value(reply, "fatalError");
	if (fatal && xpc_get_type(fatal) == XPC_TYPE_STRING) {
		ms_say("metalhostd: %s", xpc_string_get_string_ptr(fatal));
		xpc_release(reply);
		*why = "metalhostd failed on the mesh render pipeline";
		return NULL;
	}
	return reply;
}

// MTLSimRenderPipelineState's initWithDevice:pipelineRef:descriptor: for a mesh descriptor: Metal's mesh state
// initializer, then the device and the reference. Apple GPUs' SIMD width (32) for both stages' thread execution width.
static id ms_state(id dev, uint32_t ref, id desc)
{
	id p = [c_pso alloc];
	struct objc_super sup = { .receiver = p, .super_class = class_getSuperclass(c_pso) };
	p = ((id(*)(struct objc_super*, SEL, id, id, NSUInteger, NSUInteger))objc_msgSendSuper)(&sup, s_mesh_init, dev, desc, 32, 32);
	if (!p) return nil;
	*(id*)((char*)p + off_pso_device) = [dev retain];
	*(uint32_t*)((char*)p + off_pso_ref) = ref;
	return p;
}

// Metal's mesh flow hands the device the MTLRenderPipelineDescriptorInternal it made from the app's mesh descriptor,
// whose serializer (serializeRenderPipelineDescriptor:) writes no object or mesh function. The mesh descriptor is
// made again from it: these fields, the color attachments and the stage buffers. maxTotalThreadgroupsPerMeshGrid has
// no field there and stays 0 (no limit given), as the hint it is. Each getter and setter is checked for the type
// written for when the hooks go in (ms_install_device).
static const struct ms_field {
	const char *get, *set, *type;  // the render descriptor's getter, the mesh descriptor's setter, the value's type
} mesh_fields[] = {
	{ "label", "setLabel:", "@" },
	{ "maxTotalThreadsPerObjectThreadgroup", "setMaxTotalThreadsPerObjectThreadgroup:", "Q" },
	{ "maxTotalThreadsPerMeshThreadgroup", "setMaxTotalThreadsPerMeshThreadgroup:", "Q" },
	{ "objectThreadgroupSizeIsMultipleOfThreadExecutionWidth", "setObjectThreadgroupSizeIsMultipleOfThreadExecutionWidth:", "B" },
	{ "meshThreadgroupSizeIsMultipleOfThreadExecutionWidth", "setMeshThreadgroupSizeIsMultipleOfThreadExecutionWidth:", "B" },
	{ "pipelineMemoryLength", "setPayloadMemoryLength:", "Q" },  // the mesh descriptor's field has this name too
	{ "rasterSampleCount", "setRasterSampleCount:", "Q" },
	{ "colorSampleCount", "setColorSampleCount:", "Q" },
	{ "sampleMask", "setSampleMask:", "Q" },
	{ "isAlphaToCoverageEnabled", "setAlphaToCoverageEnabled:", "B" },
	{ "isAlphaToOneEnabled", "setAlphaToOneEnabled:", "B" },
	{ "isRasterizationEnabled", "setRasterizationEnabled:", "B" },
	{ "isAlphaTestEnabled", "setAlphaTestEnabled:", "B" },
	{ "alphaTestFunction", "setAlphaTestFunction:", "Q" },
	{ "maxVertexAmplificationCount", "setMaxVertexAmplificationCount:", "Q" },
	{ "depthAttachmentPixelFormat", "setDepthAttachmentPixelFormat:", "Q" },
	{ "stencilAttachmentPixelFormat", "setStencilAttachmentPixelFormat:", "Q" },
	{ "supportIndirectCommandBuffers", "setSupportIndirectCommandBuffers:", "B" },
};
static const char* const mesh_arrays[] = { "colorAttachments", "objectBuffers", "meshBuffers", "fragmentBuffers" };
static Class c_render_desc, c_mesh_desc;  // MTLRenderPipelineDescriptorInternal, MTLMeshRenderPipelineDescriptor

static void ms_copy_field(id from, id to, const struct ms_field* f)
{
	SEL get = sel_registerName(f->get), set = sel_registerName(f->set);
	switch (f->type[0]) {
	case '@': ((void (*)(id, SEL, id))objc_msgSend)(to, set, ((id(*)(id, SEL))objc_msgSend)(from, get)); break;
	case 'B': ((void (*)(id, SEL, BOOL))objc_msgSend)(to, set, ((BOOL(*)(id, SEL))objc_msgSend)(from, get)); break;
	default: ((void (*)(id, SEL, NSUInteger))objc_msgSend)(to, set, ((NSUInteger(*)(id, SEL))objc_msgSend)(from, get)); break;
	}
}

// A +1 MTLMeshRenderPipelineDescriptor for `desc` with each stage's function from its variant, or nil and *why
static id ms_mesh_desc(id desc, id ov, id mv, id fv, const char** why)
{
	if (!mv) {
		*why = "Metal gave the device no mesh function variant";
		return nil;
	}
	id d;
	if ([desc isKindOfClass:c_mesh_desc]) d = [desc copy];
	else if ([desc isKindOfClass:c_render_desc]) {
		d = [c_mesh_desc new];
		for (size_t i = 0; i < sizeof mesh_fields / sizeof *mesh_fields; i++) ms_copy_field(desc, d, &mesh_fields[i]);
		for (size_t a = 0; a < sizeof mesh_arrays / sizeof *mesh_arrays; a++) {
			SEL s = sel_registerName(mesh_arrays[a]);
			id from = ((id(*)(id, SEL))objc_msgSend)(desc, s), to = ((id(*)(id, SEL))objc_msgSend)(d, s);
			NSUInteger n = a == 0 ? 8 : 31;  // color attachments, buffer indices
			for (NSUInteger i = 0; i < n; i++)
				((void (*)(id, SEL, id, NSUInteger))objc_msgSend)(to, @selector(setObject:atIndexedSubscript:),
					((id(*)(id, SEL, NSUInteger))objc_msgSend)(from, @selector(objectAtIndexedSubscript:), i), i);
		}
	} else {
		*why = "Metal gave the device a descriptor of a class this was not written for";
		return nil;
	}
	MTLMeshRenderPipelineDescriptor* m = d;
	m.objectFunction = ov ? ((id(*)(id, SEL))objc_msgSend)(ov, @selector(function)) : nil;
	m.meshFunction = ((id(*)(id, SEL))objc_msgSend)(mv, @selector(function));
	m.fragmentFunction = fv ? ((id(*)(id, SEL))objc_msgSend)(fv, @selector(function)) : nil;
	return d;
}

// -newRenderPipelineWithDescriptor:objectVariant:meshVariant:fragmentVariant:errorMessage:, the mesh counterpart of
// MTLSimDevice's vertex one: a +1 pipeline state, or nil and *errorMessage
static id dev_mesh_pipeline(id self, SEL _cmd, id desc, id ov, id mv, id fv, NSString** errorMessage)
{
	(void)_cmd;
	if (mesh_log)
		ms_say("pipeline: descriptor %s, object %s %p, mesh %s %p, fragment %s %p", object_getClassName(desc),
		       ov ? object_getClassName(ov) : "nil", ov, mv ? object_getClassName(mv) : "nil", mv,
		       fv ? object_getClassName(fv) : "nil", fv);
	const char* why = NULL;
	id d = ms_mesh_desc(desc, ov, mv, fv, &why);
	if (!d) return ms_no_pipeline(errorMessage, why);
	dispatch_data_t body = ((dispatch_data_t(*)(id, SEL, id))objc_msgSend)(self, s_serialize, d);  // +1, as the vertex one
	if (!body) {
		[d release];
		return ms_no_pipeline(errorMessage, "Metal serialized no mesh render pipeline descriptor");
	}
	dispatch_data_t marker = dispatch_data_create(XMS_MESH_RPD_MARKER, XMS_MESH_RPD_MARKER_LEN, NULL, DISPATCH_DATA_DESTRUCTOR_DEFAULT);
	dispatch_data_t data = dispatch_data_create_concat(marker, body);
	dispatch_release(marker);
	dispatch_release(body);
	id ser = ((id(*)(id, SEL))objc_msgSend)(self, @selector(serializer));
	id op = [c_op new];
	// 0 where metalhostd gives the reference in its reply (MetalSerializer then makes none), as here
	uint32_t ref = ((uint32_t(*)(id, SEL, dispatch_data_t, id))objc_msgSend)(ser, s_ser_new, data, op);
	dispatch_release(data);
	xpc_object_t reply = ms_send(self, op, &why);
	[op release];
	id state = nil;
	if (reply) {
		size_t n = 0;
		const void* p = xpc_dictionary_get_data(reply, "replyData", &n);
		uint32_t r = p && n ? ((uint32_t(*)(id, SEL, const void*, size_t, NSString**))objc_msgSend)(ser, s_ser_reply, p, n, errorMessage) : 0;
		if (r) state = ms_state(self, r, d);
		else if (!p || !n) why = "metalhostd sent no reply data";
		xpc_release(reply);
	}
	[d release];
	if (!state) {
		((void (*)(id, SEL, uint32_t))objc_msgSend)(ser, s_ser_release, ref);
		if (why) return ms_no_pipeline(errorMessage, why);
		if (mesh_log) ms_say("mesh render pipeline refused by metalhostd: %s",
		                     errorMessage && *errorMessage ? [*errorMessage UTF8String] : "(no reason)");
	}
	return state;
}

// ---------------------------------------------------------------------------------------------------------------
// The render encoder

static ptrdiff_t off_stream;  // MTLSerializerCommandEncoder.stream (MTLSimCommandBuffer)
static SEL s_bytes, s_bytes_retry, s_splits, s_add_resource, s_add_state, s_buffer_ref, s_texture_ref, s_sampler_ref;
static SEL s_draw_threads;
static int refusals;

static id ms_stream(id enc) { return *(id*)((char*)enc + off_stream); }

static uint32_t ms_stage(SEL s) { return strncmp(sel_getName(s), "setObject", 9) == 0 ? XMS_STAGE_OBJECT : XMS_STAGE_MESH; }

// n bytes of a command's payload in the encoder's stream (MetalSerializer's getCommandBytesRetry:forCommand:: one
// more try after a split), zeroed
static void* ms_cmd(id enc, uint32_t type, uint32_t n)
{
	void* p = ((void* (*)(id, SEL, uint64_t, uint32_t))objc_msgSend)(enc, s_bytes_retry, n, type);
	if (p) memset(p, 0, n);
	else ms_say("no room for a %u-byte command in the command stream: dropped", n);
	return p;
}

// What cannot be carried: XMS_REFUSE with the reason, so metalhostd fails the command buffer
static void ms_refuse(id enc, const char* fmt, ...) __attribute__((format(printf, 2, 3)));
static void ms_refuse(id enc, const char* fmt, ...)
{
	char text[480];
	va_list ap;
	va_start(ap, fmt);
	vsnprintf(text, sizeof text, fmt, ap);
	va_end(ap);
	if (__atomic_fetch_add(&refusals, 1, __ATOMIC_RELAXED) < 8 || mesh_log) ms_say("refused: %s", text);
	uint32_t n = (uint32_t)strlen(text);
	uint8_t* p = ms_cmd(enc, XMS_REFUSE, (uint32_t)sizeof(struct xms_refuse) + n);
	if (!p) return;
	memcpy(p, &n, 4);
	memcpy(p + sizeof(struct xms_refuse), text, n);
}

// The simulator's reference of a resource (0 for nil); 0 when it is not the simulator's (*ok cleared)
static uint32_t ms_ref(id o, SEL getter, int* ok)
{
	if (!o) return 0;
	if (![o respondsToSelector:getter]) {
		*ok = 0;
		return 0;
	}
	return ((uint32_t(*)(id, SEL))objc_msgSend)(o, getter);
}

static void ms_use(id enc, id resource)
{
	if (resource) ((BOOL(*)(id, SEL, id, BOOL))objc_msgSend)(ms_stream(enc), s_add_resource, resource, NO);
}

static void ms_buffer(id enc, SEL cmd, id b, NSUInteger offset, NSUInteger index)
{
	int ok = 1;
	uint32_t ref = ms_ref(b, s_buffer_ref, &ok);
	if (!ok) {
		ms_refuse(enc, "%s: a buffer of class %s, not the simulator's", sel_getName(cmd), object_getClassName(b));
		return;
	}
	ms_use(enc, b);
	struct xms_buffer* c = ms_cmd(enc, XMS_BUFFER, sizeof *c);
	if (c) *c = (struct xms_buffer){ ms_stage(cmd), (uint32_t)index, ref, 0, offset };
}

static void ms_texture(id enc, SEL cmd, id t, NSUInteger index)
{
	int ok = 1;
	uint32_t ref = ms_ref(t, s_texture_ref, &ok);
	if (!ok) {
		ms_refuse(enc, "%s: a texture of class %s, not the simulator's", sel_getName(cmd), object_getClassName(t));
		return;
	}
	ms_use(enc, t);
	struct xms_texture* c = ms_cmd(enc, XMS_TEXTURE, sizeof *c);
	if (c) *c = (struct xms_texture){ ms_stage(cmd), (uint32_t)index, ref, 0 };
}

static void ms_sampler(id enc, SEL cmd, id s, int lod, float mn, float mx, NSUInteger index)
{
	int ok = 1;
	uint32_t ref = ms_ref(s, s_sampler_ref, &ok);
	if (!ok) {
		ms_refuse(enc, "%s: a sampler of class %s, not the simulator's", sel_getName(cmd), object_getClassName(s));
		return;
	}
	if (s) ((BOOL(*)(id, SEL, id))objc_msgSend)(ms_stream(enc), s_add_state, s);
	struct xms_sampler* c = ms_cmd(enc, XMS_SAMPLER, sizeof *c);
	if (c) *c = (struct xms_sampler){ ms_stage(cmd), (uint32_t)index, ref, (uint32_t)lod, mn, mx };
}

static void enc_buffer(id self, SEL _cmd, id b, NSUInteger offset, NSUInteger index) { ms_buffer(self, _cmd, b, offset, index); }

static void enc_buffers(id self, SEL _cmd, const id* bs, const NSUInteger* offsets, NSRange r)
{
	for (NSUInteger k = 0; k < r.length; k++) ms_buffer(self, _cmd, bs[k], offsets ? offsets[k] : 0, r.location + k);
}

static void enc_buffer_offset(id self, SEL _cmd, NSUInteger offset, NSUInteger index)
{
	struct xms_buffer_offset* c = ms_cmd(self, XMS_BUFFER_OFFSET, sizeof *c);
	if (c) *c = (struct xms_buffer_offset){ ms_stage(_cmd), (uint32_t)index, offset };
}

static void enc_bytes(id self, SEL _cmd, const void* bytes, NSUInteger length, NSUInteger index)
{
	if (length > (1u << 24)) {
		ms_refuse(self, "%s: %lu bytes", sel_getName(_cmd), (unsigned long)length);
		return;
	}
	uint8_t* p = ms_cmd(self, XMS_BYTES, (uint32_t)(sizeof(struct xms_bytes) + length));
	if (!p) return;
	struct xms_bytes h = { ms_stage(_cmd), (uint32_t)index, (uint32_t)length, 0 };
	memcpy(p, &h, sizeof h);
	if (length) memcpy(p + sizeof h, bytes, length);
}

static void enc_texture(id self, SEL _cmd, id t, NSUInteger index) { ms_texture(self, _cmd, t, index); }

static void enc_textures(id self, SEL _cmd, const id* ts, NSRange r)
{
	for (NSUInteger k = 0; k < r.length; k++) ms_texture(self, _cmd, ts[k], r.location + k);
}

static void enc_sampler(id self, SEL _cmd, id s, NSUInteger index) { ms_sampler(self, _cmd, s, 0, 0, 0, index); }

static void enc_samplers(id self, SEL _cmd, const id* ss, NSRange r)
{
	for (NSUInteger k = 0; k < r.length; k++) ms_sampler(self, _cmd, ss[k], 0, 0, 0, r.location + k);
}

static void enc_sampler_lod(id self, SEL _cmd, id s, float mn, float mx, NSUInteger index)
{
	ms_sampler(self, _cmd, s, 1, mn, mx, index);
}

static void enc_samplers_lod(id self, SEL _cmd, const id* ss, const float* mn, const float* mx, NSRange r)
{
	for (NSUInteger k = 0; k < r.length; k++) ms_sampler(self, _cmd, ss[k], 1, mn[k], mx[k], r.location + k);
}

// Threadgroup memory of an object function's argument: mtlvk refuses more than Metal has
static void enc_object_tgmem(id self, SEL _cmd, NSUInteger length, NSUInteger index)
{
	if (length > UINT32_MAX || index > UINT32_MAX) {
		ms_refuse(self, "%s: %lu bytes at index %lu", sel_getName(_cmd), (unsigned long)length, (unsigned long)index);
		return;
	}
	struct xms_object_memory* c = ms_cmd(self, XMS_OBJECT_MEMORY, sizeof *c);
	if (c) *c = (struct xms_object_memory){ (uint32_t)index, (uint32_t)length };
}

static void enc_not_carried(id self, SEL _cmd)
{
	ms_refuse(self, "%s (acceleration structures and function tables in object and mesh functions are not carried)",
	          sel_getName(_cmd));
}

static int ms_fits(MTLSize s) { return xms_size_fits(s.width, s.height, s.depth); }

// MetalSerializer's draws: handleSplits (the encoder's state again after its stream split) then the command, twice
static void* ms_draw_bytes(id enc, uint32_t type, uint32_t n)
{
	for (int i = 0; i < 2; i++) {
		if (!((BOOL(*)(id, SEL))objc_msgSend)(enc, s_splits)) continue;
		void* p = ((void* (*)(id, SEL, uint64_t, uint32_t))objc_msgSend)(enc, s_bytes, n, type);
		if (p) {
			memset(p, 0, n);
			return p;
		}
	}
	ms_say("no room for a mesh draw in the command stream: dropped");
	return NULL;
}

static void enc_draw(id self, SEL _cmd, MTLSize grid, MTLSize object, MTLSize mesh)
{
	if (!ms_fits(grid) || !ms_fits(object) || !ms_fits(mesh)) {
		ms_refuse(self, "%s: a size past 32 bits", sel_getName(_cmd));
		return;
	}
	struct xms_draw* c = ms_draw_bytes(self, XMS_DRAW, sizeof *c);
	if (!c) return;
	*c = (struct xms_draw){ _cmd == s_draw_threads ? XMS_DRAW_THREADS : XMS_DRAW_THREADGROUPS,
		{ (uint32_t)grid.width, (uint32_t)grid.height, (uint32_t)grid.depth },
		{ (uint32_t)object.width, (uint32_t)object.height, (uint32_t)object.depth },
		{ (uint32_t)mesh.width, (uint32_t)mesh.height, (uint32_t)mesh.depth } };
}

static void enc_draw_indirect(id self, SEL _cmd, id b, NSUInteger offset, MTLSize object, MTLSize mesh)
{
	int ok = 1;
	uint32_t ref = ms_ref(b, s_buffer_ref, &ok);
	if (!ok || !b) {
		ms_refuse(self, "%s: indirect buffer %s", sel_getName(_cmd), b ? object_getClassName(b) : "nil");
		return;
	}
	if (!ms_fits(object) || !ms_fits(mesh)) {
		ms_refuse(self, "%s: a size past 32 bits", sel_getName(_cmd));
		return;
	}
	ms_use(self, b);
	struct xms_draw_indirect* c = ms_draw_bytes(self, XMS_DRAW_INDIRECT, sizeof *c);
	if (!c) return;
	*c = (struct xms_draw_indirect){ ref, 0, offset, { (uint32_t)object.width, (uint32_t)object.height, (uint32_t)object.depth },
		{ (uint32_t)mesh.width, (uint32_t)mesh.height, (uint32_t)mesh.depth } };
}

// ---------------------------------------------------------------------------------------------------------------
// The simulator's compiler (MTLCompilerService, and any process that loads MTLCompiler): its function type check calls
// abort() for object and mesh functions; they get a kernel's checks instead (simshim_meshcc.h)

bool shim_patch_bytes(void* at, const void* bytes, size_t n);  // simshim.c
const char* shim_image_name(const struct mach_header* mh);
bool shim_name_ends(const char* n, const char* suffix);

static void mesh_compiler_added(const struct mach_header* mh, intptr_t slide)
{
	static int done;
	(void)slide;
	if (done || !shim_name_ends(shim_image_name(mh), "/MTLCompiler.framework/MTLCompiler")) return;
	done = 1;
	unsigned long size = 0;
	uint32_t* text = (uint32_t*)getsectiondata((const struct mach_header_64*)mh, "__TEXT", "__text", &size);
	size_t at = 0;
	uint32_t w[3];
	int hits = text ? xmc_find(text, size / 4, &at, w) : 0;
	if (hits != 1) {
		ms_say("MTLCompiler's function type check: %d matches, not patched (object and mesh functions abort the compiler)", hits);
		return;
	}
	if (!shim_patch_bytes(&text[at], w, sizeof w)) {
		ms_say("MTLCompiler's function type check: mprotect %d, not patched", errno);
		return;
	}
	// as simshim.c's MTLCompiler patch: the translator drops an ahead-of-time block only by its first instruction, so
	// from up to 4 KB before the patch
	size_t back = at * 4 > 4096 ? 4096 : at * 4;
	sys_icache_invalidate((char*)&text[at] - back, back + sizeof w);
	if (mesh_log) ms_say("MTLCompiler builds object and mesh functions");
}

// ---------------------------------------------------------------------------------------------------------------
// Setup: once MTLSimDriver's classes are there

struct ms_hook { const char* sel; IMP imp; const char* types; };

#define STAGE_HOOKS(S) \
	{ "set" S "Buffer:offset:atIndex:", (IMP)enc_buffer, "v@:@QQ" }, \
	{ "set" S "Buffers:offsets:withRange:", (IMP)enc_buffers, "v@:^@^Q{=QQ}" }, \
	{ "set" S "BufferOffset:atIndex:", (IMP)enc_buffer_offset, "v@:QQ" }, \
	{ "set" S "Bytes:length:atIndex:", (IMP)enc_bytes, "v@:^vQQ" }, \
	{ "set" S "Texture:atIndex:", (IMP)enc_texture, "v@:@Q" }, \
	{ "set" S "Textures:withRange:", (IMP)enc_textures, "v@:^@{=QQ}" }, \
	{ "set" S "SamplerState:atIndex:", (IMP)enc_sampler, "v@:@Q" }, \
	{ "set" S "SamplerStates:withRange:", (IMP)enc_samplers, "v@:^@{=QQ}" }, \
	{ "set" S "SamplerState:lodMinClamp:lodMaxClamp:atIndex:", (IMP)enc_sampler_lod, "v@:@ffQ" }, \
	{ "set" S "SamplerStates:lodMinClamps:lodMaxClamps:withRange:", (IMP)enc_samplers_lod, "v@:^@^f^f{=QQ}" }, \
	{ "set" S "AccelerationStructure:atBufferIndex:", (IMP)enc_not_carried, "v@:@Q" }, \
	{ "set" S "IntersectionFunctionTable:atBufferIndex:", (IMP)enc_not_carried, "v@:@Q" }, \
	{ "set" S "IntersectionFunctionTables:withBufferRange:", (IMP)enc_not_carried, "v@:^@{=QQ}" }, \
	{ "set" S "VisibleFunctionTable:atBufferIndex:", (IMP)enc_not_carried, "v@:@Q" }, \
	{ "set" S "VisibleFunctionTables:withBufferRange:", (IMP)enc_not_carried, "v@:^@{=QQ}" }

static const struct ms_hook encoder_hooks[] = {
	STAGE_HOOKS("Object"),
	STAGE_HOOKS("Mesh"),
	{ "setObjectThreadgroupMemoryLength:atIndex:", (IMP)enc_object_tgmem, "v@:QQ" },
	{ "drawMeshThreadgroups:threadsPerObjectThreadgroup:threadsPerMeshThreadgroup:", (IMP)enc_draw, "v@:{=QQQ}{=QQQ}{=QQQ}" },
	{ "drawMeshThreads:threadsPerObjectThreadgroup:threadsPerMeshThreadgroup:", (IMP)enc_draw, "v@:{=QQQ}{=QQQ}{=QQQ}" },
	{ "drawMeshThreadgroupsWithIndirectBuffer:indirectBufferOffset:threadsPerObjectThreadgroup:threadsPerMeshThreadgroup:",
	  (IMP)enc_draw_indirect, "v@:@Q{=QQQ}{=QQQ}" },
};

// The four entry points (MTLSimDevice's own abort) and the device hooks Metal's mesh flow calls
static const char* const entry_points[][2] = {
	{ "newRenderPipelineStateWithMeshDescriptor:options:reflection:error:", "@@:@Q^@^@" },
	{ "newRenderPipelineStateWithMeshDescriptor:options:completionHandler:", "v@:@Q@?" },
	{ "newRenderPipelineStateWithMeshDescriptor:completionHandler:", "v@:@@?" },
	{ "newRenderPipelineStateWithMeshDescriptor:error:", "@@:@^@" },
};
static const struct ms_hook device_hooks[] = {
	{ "objectFunctionKeyWithRenderPipelineDescriptor:options:nextStageVariant:objectKeySize:", (IMP)dev_function_key, "^v@:@Q@^Q" },
	{ "meshFunctionKeyWithRenderPipelineDescriptor:options:nextStageVariant:meshKeySize:", (IMP)dev_function_key, "^v@:@Q@^Q" },
	{ "freeObjectFunctionKey:objectKeySize:", (IMP)dev_function_key_free, "v@:^vQ" },
	{ "freeMeshFunctionKey:meshKeySize:", (IMP)dev_function_key_free, "v@:^vQ" },
	{ "newObjectVariantWithCompilerOutput:pipelineStatisticsOutput:", (IMP)dev_object_variant, "@@:@@" },
	{ "newMeshVariantWithCompilerOutput:pipelineStatisticsOutput:", (IMP)dev_mesh_variant, "@@:@@" },
	{ "newRenderPipelineWithDescriptor:objectVariant:meshVariant:fragmentVariant:errorMessage:", (IMP)dev_mesh_pipeline, "@@:@@@@^@" },
};

static int ms_responds(Class c, const char* cls, SEL s)
{
	if (c && class_getInstanceMethod(c, s)) return 1;
	ms_say("%s has no -%s: mesh render pipelines stay the runtime's", cls, sel_getName(s));
	return 0;
}

// `sel` of `c` with the type `ret` `args` (as ms_types_are), or a line saying why not
static int ms_typed(Class c, const char* cls, const char* sel, const char* ret, const char* args)
{
	Method m = c ? class_getInstanceMethod(c, sel_registerName(sel)) : NULL;
	if (!m) {
		ms_say("%s has no -%s: mesh render pipelines stay the runtime's", cls, sel);
		return 0;
	}
	char want[16];
	snprintf(want, sizeof want, "%s@:%s", ret, args);
	return ms_types_are(m, want, cls);
}

// What ms_mesh_desc reads and writes (mesh_fields, mesh_arrays)
static int ms_desc_fields(void)
{
	static const char *rd = "MTLRenderPipelineDescriptorInternal", *md = "MTLMeshRenderPipelineDescriptor";
	c_render_desc = objc_getClass(rd);
	c_mesh_desc = objc_getClass(md);
	for (size_t i = 0; i < sizeof mesh_fields / sizeof *mesh_fields; i++)
		if (!ms_typed(c_render_desc, rd, mesh_fields[i].get, mesh_fields[i].type, "") ||
		    !ms_typed(c_mesh_desc, md, mesh_fields[i].set, "v", mesh_fields[i].type))
			return 0;
	for (size_t a = 0; a < sizeof mesh_arrays / sizeof *mesh_arrays; a++)
		if (!ms_typed(c_render_desc, rd, mesh_arrays[a], "@", "") || !ms_typed(c_mesh_desc, md, mesh_arrays[a], "@", ""))
			return 0;
	return ms_typed(c_mesh_desc, md, "setObjectFunction:", "v", "@") && ms_typed(c_mesh_desc, md, "setMeshFunction:", "v", "@") &&
	       ms_typed(c_mesh_desc, md, "setFragmentFunction:", "v", "@");
}

static void ms_install_device(Class dev)
{
	Class gen = CLS(_MTLDevice), ser = CLS(MTLSerializer), rps = class_getSuperclass(c_pso);
	if (!gen || !ser || !c_op || !rps) {
		ms_say("no _MTLDevice, MTLSerializer or MTLSimOperation: mesh render pipelines stay the runtime's");
		return;
	}
	// a runtime that carries mesh pipelines itself keeps them
	for (size_t i = 0; i < sizeof device_hooks / sizeof *device_hooks; i++)
		if (ms_own(dev, sel_registerName(device_hooks[i].sel))) {
			ms_say("MTLSimDevice has its own -%s: mesh render pipelines stay the runtime's", device_hooks[i].sel);
			return;
		}
	Method own[4], generic[4];
	for (int i = 0; i < 4; i++) {
		SEL s = sel_registerName(entry_points[i][0]);
		own[i] = ms_own(dev, s);
		generic[i] = class_getInstanceMethod(gen, s);
		if (!own[i] || !generic[i]) {
			ms_say("MTLSimDevice or _MTLDevice has no -%s: mesh render pipelines stay the runtime's", entry_points[i][0]);
			return;
		}
		if (!ms_types_are(own[i], entry_points[i][1], "MTLSimDevice") || !ms_types_are(generic[i], entry_points[i][1], "_MTLDevice"))
			return;
	}
	Method hooks[sizeof device_hooks / sizeof *device_hooks];
	for (size_t i = 0; i < sizeof device_hooks / sizeof *device_hooks; i++) {
		hooks[i] = class_getInstanceMethod(gen, sel_registerName(device_hooks[i].sel));
		if (!hooks[i]) {
			ms_say("_MTLDevice has no -%s: mesh render pipelines stay the runtime's", device_hooks[i].sel);
			return;
		}
		if (!ms_types_are(hooks[i], device_hooks[i].types, "_MTLDevice")) return;
	}
	s_mesh_init = sel_registerName("initWithDevice:meshRenderPipelineStateDescriptor:objectThreadExecutionWidth:meshThreadExecutionWidth:");
	s_variant = sel_registerName("newFunctionVariantWithCompilerOutput:functionType:");
	s_serialize = sel_registerName("serializeMeshRenderPipelineDescriptor:");
	s_ser_new = sel_registerName("newRenderPipelineStateWithSerializedDescriptor:allocator:");
	s_ser_reply = sel_registerName("handleNewObjectReplyData:replyDataSize:errorMessage:");
	s_ser_release = sel_registerName("releaseRenderPipelineStateRef:");
	Ivar dv = ms_own_ivar(c_pso, "_device"), rv = ms_own_ivar(c_pso, "_pipelineRef");
	if (!ms_responds(rps, "_MTLRenderPipelineState", s_mesh_init) || !ms_responds(dev, "MTLSimDevice", s_variant) ||
	    !ms_responds(dev, "MTLSimDevice", @selector(serializer)) || !ms_responds(dev, "MTLSimDevice", @selector(compilerConnection)) ||
	    !ms_responds(gen, "_MTLDevice", s_serialize) || !ms_responds(ser, "MTLSerializer", s_ser_new) ||
	    !ms_responds(ser, "MTLSerializer", s_ser_reply) || !ms_responds(ser, "MTLSerializer", s_ser_release) ||
	    !ms_desc_fields())
		return;
	if (!dv || !rv || ivar_getTypeEncoding(dv)[0] != '@' || strcmp(ivar_getTypeEncoding(rv), "I") != 0) {
		ms_say("MTLSimRenderPipelineState has no _device / _pipelineRef as written for: mesh render pipelines stay the runtime's");
		return;
	}
	off_pso_device = ivar_getOffset(dv);
	off_pso_ref = ivar_getOffset(rv);
	for (size_t i = 0; i < sizeof device_hooks / sizeof *device_hooks; i++)
		class_addMethod(dev, method_getName(hooks[i]), device_hooks[i].imp, method_getTypeEncoding(hooks[i]));
	for (int i = 0; i < 4; i++) method_setImplementation(own[i], method_getImplementation(generic[i]));
	if (mesh_log) ms_say("on: MTLSimDevice mesh render pipelines through Metal's own flow");
}

static void ms_install_encoder(Class enc)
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
	s_draw_threads = sel_registerName("drawMeshThreads:threadsPerObjectThreadgroup:threadsPerMeshThreadgroup:");
	Ivar st = ser ? ms_own_ivar(ser, "stream") : NULL;
	Class cb = CLS(MTLSimCommandBuffer);
	if (!base || !rser || !st || ivar_getTypeEncoding(st)[0] != '@' || !ms_responds(ser, "MTLSerializerCommandEncoder", s_bytes) ||
	    !ms_responds(ser, "MTLSerializerCommandEncoder", s_bytes_retry) || !ms_responds(rser, "MTLSerializerRenderCommandEncoder", s_splits) ||
	    !ms_responds(cb, "MTLSimCommandBuffer", s_add_resource) || !ms_responds(cb, "MTLSimCommandBuffer", s_add_state)) {
		ms_say("MetalSerializer's render encoder is not the one written for: mesh encoder calls stay the runtime's");
		return;
	}
	off_stream = ivar_getOffset(st);
	int n = 0;
	for (size_t i = 0; i < sizeof encoder_hooks / sizeof *encoder_hooks; i++) {
		SEL s = sel_registerName(encoder_hooks[i].sel);
		Method m = class_getInstanceMethod(base, s), own = ms_own(rser, s);
		IMP cur = class_getMethodImplementation(enc, s);
		// only where Metal's default answers (doesNotRecognizeSelector, or a draw calling itself), or for what is
		// refused anyway, MetalSerializer's own (this runtime's acceleration structure and function table binds of
		// these stages are MTLReportFailure "Not implemented")
		int metal_default = m && cur == method_getImplementation(m);
		int serializer_own = own && encoder_hooks[i].imp == (IMP)enc_not_carried && cur == method_getImplementation(own);
		if (!metal_default && !serializer_own) {
			if (!m && !own) ms_say("_MTLCommandEncoder has no -%s: left out", encoder_hooks[i].sel);
			else if (mesh_log) ms_say("MTLSimRenderCommandEncoder answers -%s itself: kept", encoder_hooks[i].sel);
			continue;
		}
		Method was = metal_default ? m : own;
		if (!ms_types_are(was, encoder_hooks[i].types, metal_default ? "_MTLCommandEncoder" : "MTLSerializerRenderCommandEncoder"))
			continue;
		class_addMethod(enc, s, encoder_hooks[i].imp, method_getTypeEncoding(was));
		n++;
	}
	if (mesh_log) ms_say("on: MTLSimRenderCommandEncoder, %d object and mesh methods", n);
}

// -requiredThreadsPerObjectThreadgroup and -requiredThreadsPerMeshThreadgroup (MTLRenderPipelineState): the threadgroup
// size the pipeline's descriptor requires, 0 in every dimension for none. This runtime's descriptors have no such
// field, so no pipeline here requires one. Neither class has the methods; one that comes to have them keeps its own
static MTLSize pso_no_required_threads(id self, SEL _cmd)
{
	(void)self, (void)_cmd;
	return (MTLSize){ 0, 0, 0 };
}

static void ms_install_pso(Class pso)
{
	if (!class_getInstanceMethod(pso, @selector(requiredThreadsPerObjectThreadgroup)))
		class_addMethod(pso, @selector(requiredThreadsPerObjectThreadgroup), (IMP)pso_no_required_threads, "{?=QQQ}16@0:8");
	if (!class_getInstanceMethod(pso, @selector(requiredThreadsPerMeshThreadgroup)))
		class_addMethod(pso, @selector(requiredThreadsPerMeshThreadgroup), (IMP)pso_no_required_threads, "{?=QQQ}16@0:8");
}

// Called for every image dyld adds, and again by shim_mesh_load after each dlopen (simshim.c): dyld calls a dlopen's
// add-image callbacks before the image's classes are registered, and Metal dlopens MTLSimDriver when the first device
// is made (tests/metal/native/test_simshim_hooks.py)
static void mesh_added(const struct mach_header* mh, intptr_t slide)
{
	static int done;
	(void)mh, (void)slide;
	if (__atomic_load_n(&done, __ATOMIC_ACQUIRE)) return;
	Class dev = objc_getClass("MTLSimDevice"), enc = objc_getClass("MTLSimRenderCommandEncoder"),
	      pso = objc_getClass("MTLSimRenderPipelineState"), op = objc_getClass("MTLSimOperation");
	if (!dev || !enc || !pso || !op) return;
	if (__atomic_exchange_n(&done, 1, __ATOMIC_ACQ_REL)) return;
	c_pso = pso;
	c_op = op;
	ms_install_device(dev);
	ms_install_encoder(enc);
	ms_install_pso(pso);
}

// after each dlopen (simshim.c shim_metal_dlopen): MTLSimDriver's classes are registered by then
__attribute__((visibility("hidden"))) void shim_mesh_load(void)
{
	if (mesh_on) mesh_added(NULL, 0);
}

__attribute__((constructor)) static void shim_mesh_setup(void)
{
	const char* e = getenv("X86SIM_METAL_MESH");
	if (e && strcmp(e, "0") == 0) return;
	mesh_log = e && strcmp(e, "log") == 0;
	mesh_on = 1;
	_dyld_register_func_for_add_image(mesh_added);
	_dyld_register_func_for_add_image(mesh_compiler_added);
}
