// x86Sim: Metal 3 indirect command buffers (MTLIndirectCommandBuffer) for simulator clients.
//
// The simulator runtime (iOS 27.3) has none (simshim_icbwire.h says where each of its entry points stops), while
// metalhostd's VKMTL device carries CPU- and GPU-encoded indirect command buffers to mtlvk. Here the client's side:
// - MTLSimDevice's newIndirectCommandBufferWithDescriptor:maxCommandCount:options: (and the older ...maxCount:options:)
//   asks metalhostd for the buffer (XI_OP_NEW) and answers an X86SimIndirectCommandBuffer, an MTLSimResource whose
//   reference is the one metalhostd's deserializer keeps the buffer by: useResource:, MetalSerializer's render
//   executes and its blit copy, optimize and reset name it as they name a buffer, and MetalSerializer's buffer delete
//   releases it. A buffer mtlvk refuses (patch, mesh or ray tracing commands, dynamic attribute strides, color
//   attachment mapping; linux/mtlvk/src/conn/icb.rs) is nil, with a line naming why (the call has no error out-param);
// - its commands (X86SimIndirectRenderCommand, X86SimIndirectComputeCommand) queue each encoding call; a buffer's
//   queue goes to metalhostd as one XI_OP_ENCODE before any command buffer is submitted (MTLSimCommandQueue's
//   submitCommandBuffers:count:), so a commit that executes a buffer always follows its encodings. A call that is not
//   carried (patches, mesh draws, attribute strides, imageblocks, render barriers) is encoded as a refusal: executing
//   that command fails the command buffer, never skips it;
// - MetalSerializer's compute encoder (every compute encoder here is one; its executes abort) executes them with
//   simshim_icbwire.h's commands; its render encoder writes its own, which metalhostd now reads. A range read from a
//   buffer (executeCommandsInBuffer:indirectBuffer:indirectBufferOffset:) is refused by mtlvk;
// - for kernels that encode them on the GPU (native AGX build only, into a buffer no CPU encoding touched): the
//   buffer's and its pipelines' gpuResourceID (mtlvk's resource IDs) and MTLSimArgumentEncoder's indirect command
//   buffer and pipeline state setters (they raise on their own);
// - a command buffer that fails on a refusal named here has that reason as its error's NSLocalizedDescription
//   (MTLSimCommandBuffer's own error has the code only).
// Each method is replaced or added only where the runtime's is the one described (its own aborting or raising method,
// or Metal's) and its type encoding is the one written for; otherwise a line says so and the runtime keeps its own,
// and the feature queries stay NO (shim_icb_ready, simshim.c). X86SIM_METAL_ICB=log says what went in.
#import <Metal/Metal.h>
#include <dispatch/dispatch.h>
#include <mach-o/dyld.h>
#include <objc/message.h>
#include <objc/runtime.h>
#include <pthread.h>
#include <stdarg.h>
#include <stdbool.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <xpc/xpc.h>
#include "simshim_icbwire.h"

#pragma clang diagnostic ignored "-Wunguarded-availability"
#pragma clang diagnostic ignored "-Wunguarded-availability-new"
#pragma clang diagnostic ignored "-Wdeprecated-declarations"
#pragma clang diagnostic ignored "-Wobjc-method-access"

// libsimshim links no Foundation: its classes are looked up at run time (every Metal client has it)
#define CLS(n) ((Class)objc_getClass(#n))

static int icb_log, icb_ready;
static unsigned icb_refusals;

static void ic_say(const char* fmt, ...) __attribute__((format(printf, 1, 2)));
static void ic_say(const char* fmt, ...)
{
	va_list ap;
	va_start(ap, fmt);
	fputs("simshim icb: ", stderr);
	vfprintf(stderr, fmt, ap);
	fputc('\n', stderr);
	va_end(ap);
}

// A refusal: one line each, the first 16 of a process (every one with X86SIM_METAL_ICB=log)
static void ic_refused(const char* fmt, ...) __attribute__((format(printf, 1, 2)));
static void ic_refused(const char* fmt, ...)
{
	if (__atomic_fetch_add(&icb_refusals, 1, __ATOMIC_RELAXED) >= 16 && !icb_log) return;
	char t[640];
	va_list ap;
	va_start(ap, fmt);
	vsnprintf(t, sizeof t, fmt, ap);
	va_end(ap);
	ic_say("refused: %s", t);
}

static Class c_icb, c_op, c_resource;
static ptrdiff_t off_icb = -1, off_stream = -1, off_ae_device = -1, off_ae_ref = -1, off_rps_device = -1,
	off_rps_ref = -1, off_cps_device = -1, off_cps_ref = -1;
static SEL s_resource_conn, s_serializer, s_new_ref, s_delete_ref, s_data, s_init_resource, s_buffer_ref, s_pipeline_ref,
	s_dss_ref, s_splits, s_bytes, s_add_resource;

// ---------------------------------------------------------------------------------------------------------------
// Operations (simshim_icbwire.h): MetalSerializer's operation with reply (message type 12) on the resource connection

// 0 and *r, or -1 and why (metalhostd's reason, or why it did not answer)
static int ic_call(id dev, const void* op, size_t n, struct xi_reply* r, char* why, size_t cap)
{
	memset(r, 0, sizeof *r);
	xpc_connection_t conn = dev ? ((xpc_connection_t(*)(id, SEL))objc_msgSend)(dev, s_resource_conn) : NULL;
	if (!conn) {
		snprintf(why, cap, "the simulator device has no resource connection");
		return -1;
	}
	xpc_object_t msg = xpc_dictionary_create(NULL, NULL, 0);
	xpc_dictionary_set_uint64(msg, "messageType", 12);
	xpc_dictionary_set_data(msg, "command", op, n);
	xpc_object_t reply = xpc_connection_send_message_with_reply_sync(conn, msg);
	xpc_release(msg);
	if (!reply || xpc_get_type(reply) != XPC_TYPE_DICTIONARY) {
		if (reply) xpc_release(reply);
		snprintf(why, cap, "metalhostd did not answer (XPC error)");
		return -1;
	}
	int rc = -1;
	xpc_object_t fatal = xpc_dictionary_get_value(reply, "fatalError");
	size_t got = 0;
	const uint8_t* p = xpc_dictionary_get_data(reply, "replyData", &got);
	if (fatal && xpc_get_type(fatal) == XPC_TYPE_STRING)
		snprintf(why, cap, "metalhostd failed: %s", xpc_string_get_string_ptr(fatal));
	else if (!p || got < sizeof *r)
		snprintf(why, cap, "metalhostd does not take indirect command buffers from the simulator client (an older metalhostd)");
	else {
		memcpy(r, p, sizeof *r);
		if (r->status == XI_OK)
			rc = 0;
		else {
			size_t len = r->len <= got - sizeof *r ? r->len : got - sizeof *r;
			snprintf(why, cap, "%.*s", (int)len, (const char*)p + sizeof *r);
		}
	}
	xpc_release(reply);
	return rc;
}

static id ic_ivar(id o, ptrdiff_t off) { return o && off >= 0 ? *(id*)((char*)o + off) : nil; }

// The simulator's reference of `o` by `getter` (0 for nil); -1 when `o` is not the simulator's
static int64_t ic_ref(id o, SEL getter)
{
	if (!o) return 0;
	if (![o respondsToSelector:getter]) return -1;
	return ((uint32_t(*)(id, SEL))objc_msgSend)(o, getter);
}

// ---------------------------------------------------------------------------------------------------------------
// The buffer (X86SimIndirectCommandBuffer, made at run time: an MTLSimResource) and its queued encodings

struct ic_icb {
	pthread_mutex_t lock;
	id dev;                // the device (MTLSimResource holds it)
	uint32_t ref, types;
	uint64_t count;
	uint8_t* pend;         // the XI_OP_ENCODE not sent yet: struct xi_encode (filled when sent), then the entries
	size_t npend, cap;
	uint32_t nentries;
	id* held;              // what the queued calls name, held until they are sent
	size_t nheld, capheld;
	int dirty;             // on ic_dirty
	struct ic_icb* next;
	int gpu;               // gpuResourceID: 1 rid, -1 refused, 0 not asked
	uint64_t rid;
	char** refused;        // refused[i]: why command i is refused (until it is reset); NULL until one is
	char* broken;          // metalhostd did not take an encoding: every execution fails, with this
};

static struct ic_icb* ic_of(id o)
{
	return o && c_icb && off_icb >= 0 && [o isKindOfClass:c_icb] ? *(struct ic_icb**)((char*)o + off_icb) : NULL;
}

// Buffers with encodings not sent: sent by ic_flush_all, which holds ic_flush_lock while it sends (a submit waits
// for a flush under way, and a buffer is freed only outside one)
static pthread_mutex_t ic_flush_lock = PTHREAD_MUTEX_INITIALIZER, ic_dirty_lock = PTHREAD_MUTEX_INITIALIZER;
static struct ic_icb* ic_dirty;

static void ic_break(struct ic_icb* b, const char* why)
{
	pthread_mutex_lock(&b->lock);
	if (!b->broken) b->broken = strdup(why);
	pthread_mutex_unlock(&b->lock);
}

// One buffer's queued encodings to metalhostd (ic_flush_lock held)
static void ic_send(struct ic_icb* b)
{
	pthread_mutex_lock(&b->lock);
	uint8_t* p = b->pend;
	size_t n = b->npend, nh = b->nheld;
	uint32_t k = b->nentries;
	id* held = b->held;
	b->pend = NULL, b->npend = b->cap = 0, b->nentries = 0;
	b->held = NULL, b->nheld = b->capheld = 0;
	b->dirty = 0;
	pthread_mutex_unlock(&b->lock);
	if (k && p) {
		struct xi_encode h = { { XI_OP_ENCODE, (uint32_t)n }, b->ref, k };
		memcpy(p, &h, sizeof h);
		struct xi_reply r;
		char why[512], t[640];
		if (ic_call(b->dev, p, n, &r, why, sizeof why) != 0) {
			snprintf(t, sizeof t, "metalhostd did not take the encoding of an indirect command buffer: %s", why);
			ic_refused("%s (executing the buffer fails)", t);
			ic_break(b, t);
		}
	}
	free(p);
	for (size_t i = 0; i < nh; i++) [held[i] release];
	free(held);
}

static void ic_flush_all(void)
{
	if (!__atomic_load_n(&ic_dirty, __ATOMIC_ACQUIRE)) return;
	pthread_mutex_lock(&ic_flush_lock);
	pthread_mutex_lock(&ic_dirty_lock);
	struct ic_icb* l = ic_dirty;
	__atomic_store_n(&ic_dirty, NULL, __ATOMIC_RELEASE);
	pthread_mutex_unlock(&ic_dirty_lock);
	while (l) {
		struct ic_icb* nx = l->next;
		l->next = NULL;
		ic_send(l);
		l = nx;
	}
	pthread_mutex_unlock(&ic_flush_lock);
}

// Queues one encoding call of command `index` (n payload bytes); `hold` is kept until it is sent
static void ic_put(struct ic_icb* b, uint64_t index, uint32_t call, const void* d, uint32_t n, id hold)
{
	if (!b) return;
	uint32_t padded = (n + 3u) & ~3u;
	size_t need = sizeof(struct xi_entry) + padded;
	pthread_mutex_lock(&b->lock);
	if (b->npend + need > b->cap) {
		size_t cap = b->cap ? b->cap : 4096;
		while (cap < (b->npend ? b->npend : sizeof(struct xi_encode)) + need) cap *= 2;
		uint8_t* p = realloc(b->pend, cap);
		if (!p) {
			pthread_mutex_unlock(&b->lock);
			ic_break(b, "out of memory for the encoding of an indirect command buffer");
			return;
		}
		if (!b->pend) b->npend = sizeof(struct xi_encode);
		b->pend = p, b->cap = cap;
	}
	struct xi_entry e = { (uint32_t)index, (uint16_t)call, (uint16_t)padded };
	memcpy(b->pend + b->npend, &e, sizeof e);
	if (n) memcpy(b->pend + b->npend + sizeof e, d, n);
	memset(b->pend + b->npend + sizeof e + n, 0, padded - n);
	b->npend += need;
	b->nentries++;
	if (hold) {
		if (b->nheld == b->capheld) {
			size_t cap = b->capheld ? b->capheld * 2 : 16;
			id* h = realloc(b->held, cap * sizeof(id));
			if (h) b->held = h, b->capheld = cap;
		}
		if (b->nheld < b->capheld) b->held[b->nheld++] = [hold retain];
	}
	int push = !b->dirty;
	b->dirty = 1;
	size_t queued = b->npend;
	pthread_mutex_unlock(&b->lock);
	if (push) {
		pthread_mutex_lock(&ic_dirty_lock);
		b->next = ic_dirty;
		__atomic_store_n(&ic_dirty, b, __ATOMIC_RELEASE);
		pthread_mutex_unlock(&ic_dirty_lock);
	}
	if (queued >= (1u << 20)) ic_flush_all();
}

// A call of command `index` that is not carried: queued as XI_REFUSE (executing the command fails the command
// buffer) and remembered, to name the command buffer's error
static void ic_refuse(struct ic_icb* b, uint64_t index, const char* fmt, ...) __attribute__((format(printf, 3, 4)));
static void ic_refuse(struct ic_icb* b, uint64_t index, const char* fmt, ...)
{
	if (!b) return;
	char t[480];
	va_list ap;
	va_start(ap, fmt);
	vsnprintf(t, sizeof t, fmt, ap);
	va_end(ap);
	ic_refused("indirect command %llu: %s", (unsigned long long)index, t);
	pthread_mutex_lock(&b->lock);
	if (index < b->count) {
		if (!b->refused) b->refused = calloc(b->count, sizeof(char*));
		if (b->refused && !b->refused[index]) b->refused[index] = strdup(t);
	}
	pthread_mutex_unlock(&b->lock);
	uint8_t c[sizeof(struct xi_refuse) + sizeof t];
	uint32_t len = (uint32_t)strlen(t);
	memcpy(c, &len, 4);
	memcpy(c + sizeof(struct xi_refuse), t, len);
	ic_put(b, index, XI_REFUSE, c, (uint32_t)sizeof(struct xi_refuse) + len, nil);
}

// The refusals of commands [location, location + length) are gone (reset)
static void ic_clear(struct ic_icb* b, uint64_t location, uint64_t length)
{
	pthread_mutex_lock(&b->lock);
	if (b->refused)
		for (uint64_t i = location; i < b->count && i - location < length; i++) {
			free(b->refused[i]);
			b->refused[i] = NULL;
		}
	pthread_mutex_unlock(&b->lock);
}

// A command encoded on the CPU into a buffer kernels encode: mtlvk refuses it (icb.rs), named here
static int ic_cpu_ok(struct ic_icb* b, uint64_t index)
{
	if (!b || __atomic_load_n(&b->gpu, __ATOMIC_ACQUIRE) != 1) return b != NULL;
	ic_refuse(b, index, "CPU encoding into an indirect command buffer encoded on the GPU (its gpuResourceID was taken) is not implemented");
	return 0;
}

// MetalSerializer's buffer delete, as -[MTLSimBuffer dealloc] sends it (message type 14 on the
// resource connection); with no connection, only the client's reference is released
static void ic_delete(id dev, uint32_t ref, int send)
{
	id ser = ((id(*)(id, SEL))objc_msgSend)(dev, s_serializer);
	id op = [(id)c_op new];
	((void (*)(id, SEL, uint32_t, id))objc_msgSend)(ser, s_delete_ref, ref, op);
	xpc_connection_t conn = send ? ((xpc_connection_t(*)(id, SEL))objc_msgSend)(dev, s_resource_conn) : NULL;
	dispatch_data_t data = conn ? ((dispatch_data_t(*)(id, SEL))objc_msgSend)(op, s_data) : NULL;
	if (data) {
		xpc_object_t msg = xpc_dictionary_create(NULL, NULL, 0);
		xpc_dictionary_set_uint64(msg, "messageType", 14);
		xpc_object_t x = xpc_data_create_with_dispatch_data(data);
		xpc_dictionary_set_value(msg, "command", x);
		xpc_release(x);
		xpc_connection_send_message(conn, msg);
		xpc_release(msg);
	}
	[op release];
}

static NSUInteger icb_size(id self, SEL _cmd)
{
	(void)_cmd;
	struct ic_icb* b = ic_of(self);
	return b ? (NSUInteger)b->count : 0;
}

// MetalSerializer's reference of the buffer in its commands (render execute, blit copy, optimize, reset; ours): 0,
// which metalhostd fails, once metalhostd did not take one of its encodings
static uint32_t icb_ref(id self, SEL _cmd)
{
	(void)_cmd;
	struct ic_icb* b = ic_of(self);
	if (!b) return 0;
	pthread_mutex_lock(&b->lock);
	uint32_t r = b->broken ? 0 : b->ref;
	pthread_mutex_unlock(&b->lock);
	return r;
}

// For kernels that encode into the buffer: mtlvk's resource ID, once (XI_OP_GPU_ID). Refused where kernels cannot
// encode it (the plain build, a buffer encoded on the CPU): 0, a line, and executing it fails with the reason
static MTLResourceID icb_gpu_id(id self, SEL _cmd)
{
	(void)_cmd;
	MTLResourceID r = { 0 };
	struct ic_icb* b = ic_of(self);
	if (!b) return r;
	int g = __atomic_load_n(&b->gpu, __ATOMIC_ACQUIRE);
	if (!g) {
		ic_flush_all();  // its CPU encodings first: mtlvk refuses mixing them
		struct xi_ref op = { { XI_OP_GPU_ID, sizeof op }, b->ref, 0 };
		struct xi_reply rep;
		char why[512], t[640];
		if (ic_call(b->dev, &op, sizeof op, &rep, why, sizeof why) == 0) {
			b->rid = rep.value;
			g = 1;
		} else {
			snprintf(t, sizeof t, "gpuResourceID of an indirect command buffer (for a kernel to encode it): %s", why);
			ic_refused("%s", t);
			ic_break(b, t);
			g = -1;
		}
		__atomic_store_n(&b->gpu, g, __ATOMIC_RELEASE);
	}
	if (g == 1) r._impl = b->rid;
	return r;
}

static void icb_reset(id self, SEL _cmd, NSRange range)
{
	(void)_cmd;
	struct ic_icb* b = ic_of(self);
	if (!b) return;
	ic_clear(b, range.location, range.length);
	struct xi_range c = { range.location, range.length };
	ic_put(b, 0, XI_RESET_RANGE, &c, sizeof c, nil);
}

static void icb_dealloc(id self, SEL _cmd)
{
	struct ic_icb* b = ic_of(self);
	if (b) {
		// off the list of buffers to send, outside any flush (its queued encodings go nowhere: nothing can execute it)
		pthread_mutex_lock(&ic_flush_lock);
		pthread_mutex_lock(&ic_dirty_lock);
		for (struct ic_icb** p = &ic_dirty; *p; p = &(*p)->next)
			if (*p == b) {
				*p = b->next;
				break;
			}
		pthread_mutex_unlock(&ic_dirty_lock);
		pthread_mutex_unlock(&ic_flush_lock);
		ic_delete(b->dev, b->ref, 1);
		for (size_t i = 0; i < b->nheld; i++) [b->held[i] release];
		if (b->refused)
			for (uint64_t i = 0; i < b->count; i++) free(b->refused[i]);
		free(b->refused);
		free(b->held);
		free(b->pend);
		free(b->broken);
		pthread_mutex_destroy(&b->lock);
		free(b);
		*(struct ic_icb**)((char*)self + off_icb) = NULL;
	}
	struct objc_super sup = { .receiver = self, .super_class = c_resource };
	((void (*)(struct objc_super*, SEL))objc_msgSendSuper)(&sup, _cmd);
}

// ---------------------------------------------------------------------------------------------------------------
// Its commands

@interface X86SimIndirectRenderCommand : NSObject <MTLIndirectRenderCommand> {
@public
	id _icb;  // retained
	struct ic_icb* _b;
	uint64_t _index;
}
@end

@interface X86SimIndirectComputeCommand : NSObject <MTLIndirectComputeCommand> {
@public
	id _icb;  // retained
	struct ic_icb* _b;
	uint64_t _index;
}
@end

static void ic_obj(struct ic_icb* b, uint64_t index, uint32_t call, id o, SEL getter, const char* what)
{
	if (!ic_cpu_ok(b, index)) return;
	int64_t r = ic_ref(o, getter);
	if (r < 0) {
		ic_refuse(b, index, "%s: an object of class %s, not the simulator's", what, object_getClassName(o));
		return;
	}
	struct xi_obj c = { (uint32_t)r, 0 };
	ic_put(b, index, call, &c, sizeof c, o);
}

static void ic_buffer(struct ic_icb* b, uint64_t index, uint32_t call, id buf, NSUInteger offset, NSUInteger slot, const char* what)
{
	if (!ic_cpu_ok(b, index)) return;
	int64_t r = ic_ref(buf, s_buffer_ref);
	if (r < 0) {
		ic_refuse(b, index, "%s: a buffer of class %s, not the simulator's", what, object_getClassName(buf));
		return;
	}
	struct xi_buffer c = { (uint32_t)r, 0, offset, slot };
	ic_put(b, index, call, &c, sizeof c, buf);
}

static void ic_value(struct ic_icb* b, uint64_t index, uint32_t call, NSUInteger v)
{
	if (!ic_cpu_ok(b, index)) return;
	struct xi_value c = { (uint32_t)v, 0 };
	ic_put(b, index, call, &c, sizeof c, nil);
}

static void ic_empty(struct ic_icb* b, uint64_t index, uint32_t call)
{
	if (ic_cpu_ok(b, index)) ic_put(b, index, call, NULL, 0, nil);
}

static void ic_cmd_reset(struct ic_icb* b, uint64_t index)
{
	if (!b) return;
	ic_clear(b, index, 1);
	ic_put(b, index, XI_RESET, NULL, 0, nil);
}

@implementation X86SimIndirectRenderCommand
- (void)dealloc
{
	[_icb release];
	[super dealloc];
}
- (void)setRenderPipelineState:(id<MTLRenderPipelineState>)p
{
	ic_obj(_b, _index, XI_RENDER_PIPELINE, p, s_pipeline_ref, "setRenderPipelineState:");
}
- (void)setVertexBuffer:(id<MTLBuffer>)buffer offset:(NSUInteger)offset atIndex:(NSUInteger)index
{
	ic_buffer(_b, _index, XI_VERTEX_BUFFER, buffer, offset, index, "setVertexBuffer:offset:atIndex:");
}
- (void)setFragmentBuffer:(id<MTLBuffer>)buffer offset:(NSUInteger)offset atIndex:(NSUInteger)index
{
	ic_buffer(_b, _index, XI_FRAGMENT_BUFFER, buffer, offset, index, "setFragmentBuffer:offset:atIndex:");
}
- (void)setVertexBuffer:(id<MTLBuffer>)buffer offset:(NSUInteger)offset attributeStride:(NSUInteger)stride atIndex:(NSUInteger)index
{
	(void)buffer, (void)offset, (void)stride, (void)index;
	ic_refuse(_b, _index, "setVertexBuffer:offset:attributeStride:atIndex: (a dynamic attribute stride) is not implemented");
}
- (void)drawPatches:(NSUInteger)controlPoints patchStart:(NSUInteger)start patchCount:(NSUInteger)count
         patchIndexBuffer:(id<MTLBuffer>)indexBuffer patchIndexBufferOffset:(NSUInteger)indexOffset
            instanceCount:(NSUInteger)instances baseInstance:(NSUInteger)baseInstance
 tessellationFactorBuffer:(id<MTLBuffer>)factors tessellationFactorBufferOffset:(NSUInteger)factorOffset
tessellationFactorBufferInstanceStride:(NSUInteger)factorStride
{
	(void)controlPoints, (void)start, (void)count, (void)indexBuffer, (void)indexOffset, (void)instances, (void)baseInstance;
	(void)factors, (void)factorOffset, (void)factorStride;
	ic_refuse(_b, _index, "drawPatches: in an indirect command buffer is not implemented");
}
- (void)drawIndexedPatches:(NSUInteger)controlPoints patchStart:(NSUInteger)start patchCount:(NSUInteger)count
            patchIndexBuffer:(id<MTLBuffer>)indexBuffer patchIndexBufferOffset:(NSUInteger)indexOffset
     controlPointIndexBuffer:(id<MTLBuffer>)cpBuffer controlPointIndexBufferOffset:(NSUInteger)cpOffset
               instanceCount:(NSUInteger)instances baseInstance:(NSUInteger)baseInstance
    tessellationFactorBuffer:(id<MTLBuffer>)factors tessellationFactorBufferOffset:(NSUInteger)factorOffset
tessellationFactorBufferInstanceStride:(NSUInteger)factorStride
{
	(void)controlPoints, (void)start, (void)count, (void)indexBuffer, (void)indexOffset, (void)cpBuffer, (void)cpOffset;
	(void)instances, (void)baseInstance, (void)factors, (void)factorOffset, (void)factorStride;
	ic_refuse(_b, _index, "drawIndexedPatches: in an indirect command buffer is not implemented");
}
- (void)drawPrimitives:(MTLPrimitiveType)primitiveType vertexStart:(NSUInteger)vertexStart vertexCount:(NSUInteger)vertexCount
         instanceCount:(NSUInteger)instanceCount baseInstance:(NSUInteger)baseInstance
{
	if (!ic_cpu_ok(_b, _index)) return;
	struct xi_draw c = { primitiveType, vertexStart, vertexCount, instanceCount, baseInstance };
	ic_put(_b, _index, XI_DRAW, &c, sizeof c, nil);
}
- (void)drawIndexedPrimitives:(MTLPrimitiveType)primitiveType indexCount:(NSUInteger)indexCount indexType:(MTLIndexType)indexType
                  indexBuffer:(id<MTLBuffer>)indexBuffer indexBufferOffset:(NSUInteger)indexBufferOffset
                instanceCount:(NSUInteger)instanceCount baseVertex:(NSInteger)baseVertex baseInstance:(NSUInteger)baseInstance
{
	if (!ic_cpu_ok(_b, _index)) return;
	int64_t r = ic_ref(indexBuffer, s_buffer_ref);
	if (r < 0) {
		ic_refuse(_b, _index, "drawIndexedPrimitives: an index buffer of class %s, not the simulator's", object_getClassName(indexBuffer));
		return;
	}
	struct xi_draw_indexed c = { (uint32_t)primitiveType, (uint32_t)indexType, (uint32_t)r, 0, indexCount, indexBufferOffset,
		instanceCount, baseVertex, baseInstance };
	ic_put(_b, _index, XI_DRAW_INDEXED, &c, sizeof c, indexBuffer);
}
- (void)setObjectThreadgroupMemoryLength:(NSUInteger)length atIndex:(NSUInteger)index
{
	(void)length, (void)index;
	ic_refuse(_b, _index, "setObjectThreadgroupMemoryLength:atIndex: (mesh shading) in an indirect command buffer is not implemented");
}
- (void)setObjectBuffer:(id<MTLBuffer>)buffer offset:(NSUInteger)offset atIndex:(NSUInteger)index
{
	(void)buffer, (void)offset, (void)index;
	ic_refuse(_b, _index, "setObjectBuffer:offset:atIndex: (mesh shading) in an indirect command buffer is not implemented");
}
- (void)setMeshBuffer:(id<MTLBuffer>)buffer offset:(NSUInteger)offset atIndex:(NSUInteger)index
{
	(void)buffer, (void)offset, (void)index;
	ic_refuse(_b, _index, "setMeshBuffer:offset:atIndex: (mesh shading) in an indirect command buffer is not implemented");
}
- (void)drawMeshThreadgroups:(MTLSize)threadgroupsPerGrid threadsPerObjectThreadgroup:(MTLSize)objectThreads
   threadsPerMeshThreadgroup:(MTLSize)meshThreads
{
	(void)threadgroupsPerGrid, (void)objectThreads, (void)meshThreads;
	ic_refuse(_b, _index, "drawMeshThreadgroups: in an indirect command buffer is not implemented");
}
- (void)drawMeshThreads:(MTLSize)threadsPerGrid threadsPerObjectThreadgroup:(MTLSize)objectThreads
  threadsPerMeshThreadgroup:(MTLSize)meshThreads
{
	(void)threadsPerGrid, (void)objectThreads, (void)meshThreads;
	ic_refuse(_b, _index, "drawMeshThreads: in an indirect command buffer is not implemented");
}
- (void)setBarrier
{
	ic_refuse(_b, _index, "setBarrier of a render command in an indirect command buffer is not implemented");
}
- (void)clearBarrier
{
	ic_refuse(_b, _index, "clearBarrier of a render command in an indirect command buffer is not implemented");
}
- (void)setDepthStencilState:(id<MTLDepthStencilState>)state
{
	ic_obj(_b, _index, XI_DEPTH_STENCIL, state, s_dss_ref, "setDepthStencilState:");
}
- (void)setDepthBias:(float)depthBias slopeScale:(float)slopeScale clamp:(float)clamp
{
	if (!ic_cpu_ok(_b, _index)) return;
	struct xi_depth_bias c = { depthBias, slopeScale, clamp, 0 };
	ic_put(_b, _index, XI_DEPTH_BIAS, &c, sizeof c, nil);
}
- (void)setDepthClipMode:(MTLDepthClipMode)mode
{
	ic_value(_b, _index, XI_DEPTH_CLIP, mode);
}
- (void)setCullMode:(MTLCullMode)mode
{
	ic_value(_b, _index, XI_CULL, mode);
}
- (void)setFrontFacingWinding:(MTLWinding)winding
{
	ic_value(_b, _index, XI_WINDING, winding);
}
- (void)setTriangleFillMode:(MTLTriangleFillMode)mode
{
	ic_value(_b, _index, XI_FILL, mode);
}
- (void)reset
{
	ic_cmd_reset(_b, _index);
}
@end

@implementation X86SimIndirectComputeCommand
- (void)dealloc
{
	[_icb release];
	[super dealloc];
}
- (void)setComputePipelineState:(id<MTLComputePipelineState>)p
{
	ic_obj(_b, _index, XI_COMPUTE_PIPELINE, p, s_pipeline_ref, "setComputePipelineState:");
}
- (void)setKernelBuffer:(id<MTLBuffer>)buffer offset:(NSUInteger)offset atIndex:(NSUInteger)index
{
	ic_buffer(_b, _index, XI_KERNEL_BUFFER, buffer, offset, index, "setKernelBuffer:offset:atIndex:");
}
- (void)setKernelBuffer:(id<MTLBuffer>)buffer offset:(NSUInteger)offset attributeStride:(NSUInteger)stride atIndex:(NSUInteger)index
{
	(void)buffer, (void)offset, (void)stride, (void)index;
	ic_refuse(_b, _index, "setKernelBuffer:offset:attributeStride:atIndex: (a dynamic attribute stride) is not implemented");
}
- (void)concurrentDispatchThreadgroups:(MTLSize)threadgroupsPerGrid threadsPerThreadgroup:(MTLSize)threadsPerThreadgroup
{
	if (!ic_cpu_ok(_b, _index)) return;
	struct xi_dispatch c = { { threadgroupsPerGrid.width, threadgroupsPerGrid.height, threadgroupsPerGrid.depth },
		{ threadsPerThreadgroup.width, threadsPerThreadgroup.height, threadsPerThreadgroup.depth } };
	ic_put(_b, _index, XI_DISPATCH_THREADGROUPS, &c, sizeof c, nil);
}
- (void)concurrentDispatchThreads:(MTLSize)threadsPerGrid threadsPerThreadgroup:(MTLSize)threadsPerThreadgroup
{
	if (!ic_cpu_ok(_b, _index)) return;
	struct xi_dispatch c = { { threadsPerGrid.width, threadsPerGrid.height, threadsPerGrid.depth },
		{ threadsPerThreadgroup.width, threadsPerThreadgroup.height, threadsPerThreadgroup.depth } };
	ic_put(_b, _index, XI_DISPATCH_THREADS, &c, sizeof c, nil);
}
- (void)setBarrier
{
	ic_empty(_b, _index, XI_BARRIER);
}
- (void)clearBarrier
{
	ic_empty(_b, _index, XI_CLEAR_BARRIER);
}
- (void)setImageblockWidth:(NSUInteger)width height:(NSUInteger)height
{
	(void)width, (void)height;
	ic_refuse(_b, _index, "setImageblockWidth:height: in an indirect command buffer is not implemented");
}
- (void)reset
{
	ic_cmd_reset(_b, _index);
}
- (void)setThreadgroupMemoryLength:(NSUInteger)length atIndex:(NSUInteger)index
{
	if (!ic_cpu_ok(_b, _index)) return;
	struct xi_tg_memory c = { length, index };
	ic_put(_b, _index, XI_TG_MEMORY, &c, sizeof c, nil);
}
- (void)setStageInRegion:(MTLRegion)region
{
	if (!ic_cpu_ok(_b, _index)) return;
	struct xi_region c = { { region.origin.x, region.origin.y, region.origin.z },
		{ region.size.width, region.size.height, region.size.depth } };
	ic_put(_b, _index, XI_STAGE_IN, &c, sizeof c, nil);
}
@end

static id icb_render_command(id self, SEL _cmd, NSUInteger index)
{
	(void)_cmd;
	X86SimIndirectRenderCommand* c = [[X86SimIndirectRenderCommand alloc] init];
	c->_icb = [self retain];
	c->_b = ic_of(self);
	c->_index = index;
	return [c autorelease];
}

static id icb_compute_command(id self, SEL _cmd, NSUInteger index)
{
	(void)_cmd;
	X86SimIndirectComputeCommand* c = [[X86SimIndirectComputeCommand alloc] init];
	c->_icb = [self retain];
	c->_b = ic_of(self);
	c->_index = index;
	return [c autorelease];
}

// ---------------------------------------------------------------------------------------------------------------
// The device's entry points

// MetalSerializer's buffer reference for a new object: 0 where metalhostd's deserializer makes them
static uint32_t ic_new_ref(id dev)
{
	id ser = ((id(*)(id, SEL))objc_msgSend)(dev, s_serializer);
	return ser ? ((uint32_t(*)(id, SEL))objc_msgSend)(ser, s_new_ref) : 0;
}

static id ic_new(id dev, id d, NSUInteger n, MTLResourceOptions o, char* why, size_t cap)
{
	if (!d) {
		snprintf(why, cap, "no descriptor");
		return nil;
	}
	struct xi_new x;
	memset(&x, 0, sizeof x);
	x.op = (struct xi_op){ XI_OP_NEW, sizeof x };
	x.commandTypes = (uint32_t)((NSUInteger(*)(id, SEL))objc_msgSend)(d, @selector(commandTypes));
	// properties a descriptor of an older runtime lacks: inherited where no command can set them
#define IC_BOOL(sel, dflt) ([d respondsToSelector:@selector(sel)] ? ((BOOL(*)(id, SEL))objc_msgSend)(d, @selector(sel)) : (dflt))
#define IC_COUNT(sel) ([d respondsToSelector:@selector(sel)] ? ((NSUInteger(*)(id, SEL))objc_msgSend)(d, @selector(sel)) : 0)
	if (IC_BOOL(inheritPipelineState, NO)) x.inherit |= XI_INHERIT_PIPELINE;
	if (IC_BOOL(inheritBuffers, NO)) x.inherit |= XI_INHERIT_BUFFERS;
	if (IC_BOOL(inheritDepthStencilState, YES)) x.inherit |= XI_INHERIT_DEPTH_STENCIL;
	if (IC_BOOL(inheritDepthBias, YES)) x.inherit |= XI_INHERIT_DEPTH_BIAS;
	if (IC_BOOL(inheritCullMode, YES)) x.inherit |= XI_INHERIT_CULL;
	if (IC_BOOL(inheritDepthClipMode, YES)) x.inherit |= XI_INHERIT_DEPTH_CLIP;
	if (IC_BOOL(inheritFrontFacingWinding, YES)) x.inherit |= XI_INHERIT_WINDING;
	if (IC_BOOL(inheritTriangleFillMode, YES)) x.inherit |= XI_INHERIT_FILL;
	if (IC_BOOL(supportRayTracing, NO)) x.flags |= XI_FLAG_RAY_TRACING;
	if (IC_BOOL(supportDynamicAttributeStride, NO)) x.flags |= XI_FLAG_DYNAMIC_STRIDE;
	if (IC_BOOL(supportColorAttachmentMapping, NO)) x.flags |= XI_FLAG_COLOR_MAP;
	if (IC_COUNT(maxObjectBufferBindCount) || IC_COUNT(maxMeshBufferBindCount) || IC_COUNT(maxObjectThreadgroupMemoryBindCount))
		x.flags |= XI_FLAG_MESH_BINDS;
	x.maxVertexBufferBindCount = (uint32_t)IC_COUNT(maxVertexBufferBindCount);
	x.maxFragmentBufferBindCount = (uint32_t)IC_COUNT(maxFragmentBufferBindCount);
	x.maxKernelBufferBindCount = (uint32_t)IC_COUNT(maxKernelBufferBindCount);
	x.maxKernelThreadgroupMemoryBindCount = (uint32_t)IC_COUNT(maxKernelThreadgroupMemoryBindCount);
#undef IC_BOOL
#undef IC_COUNT
	x.maxCommandCount = n;
	x.options = o;
	x.ref = ic_new_ref(dev);
	struct xi_reply r;
	if (ic_call(dev, &x, sizeof x, &r, why, cap) != 0) {
		if (x.ref) ic_delete(dev, x.ref, 0);
		return nil;
	}
	struct ic_icb* b = calloc(1, sizeof *b);
	id icb = b ? ((id(*)(id, SEL, uint32_t, NSUInteger, id, id))objc_msgSend)([(id)c_icb alloc], s_init_resource, r.ref, o, dev, nil) : nil;
	if (!icb) {
		free(b);
		ic_delete(dev, r.ref, 1);
		snprintf(why, cap, "MTLSimResource made no object");
		return nil;
	}
	pthread_mutex_init(&b->lock, NULL);
	b->dev = dev;
	b->ref = r.ref;
	b->types = x.commandTypes;
	b->count = n;
	*(struct ic_icb**)((char*)icb + off_icb) = b;
	if (icb_log) ic_say("indirect command buffer %u: types %#x inherit %#x, %lu commands", r.ref, x.commandTypes, x.inherit, (unsigned long)n);
	return icb;
}

static id dev_new_icb(id self, SEL _cmd, MTLIndirectCommandBufferDescriptor* d, NSUInteger n, MTLResourceOptions o)
{
	char why[512];
	id icb = ic_new(self, d, n, o, why, sizeof why);
	if (!icb)
		ic_refused("-[MTLDevice %s] (command types %#lx, %lu commands) answers nil: %s", sel_getName(_cmd),
			d ? (unsigned long)d.commandTypes : 0ul, (unsigned long)n, why);
	return icb;
}

// For kernels that encode indirect command buffers: the pipeline's resource ID in mtlvk, once (XI_OP_PSO_ID)
static const char ic_rid_key = 0;
static MTLResourceID pso_rid(id self, uint32_t kind, ptrdiff_t off_dev, ptrdiff_t off_ref)
{
	MTLResourceID r = { 0 };
	id had = objc_getAssociatedObject(self, &ic_rid_key);
	if (had) {
		r._impl = ((unsigned long long (*)(id, SEL))objc_msgSend)(had, @selector(unsignedLongLongValue));
		return r;
	}
	struct xi_pso op = { { XI_OP_PSO_ID, sizeof op }, *(uint32_t*)((char*)self + off_ref), kind };
	struct xi_reply rep;
	char why[512];
	if (ic_call(ic_ivar(self, off_dev), &op, sizeof op, &rep, why, sizeof why) != 0) {
		ic_refused("gpuResourceID of a %s pipeline state (for a kernel that encodes indirect command buffers): %s",
			kind == XI_PSO_RENDER ? "render" : "compute", why);
		return r;
	}
	r._impl = rep.value;
	objc_setAssociatedObject(self, &ic_rid_key, [CLS(NSNumber) numberWithUnsignedLongLong:rep.value], OBJC_ASSOCIATION_RETAIN);
	return r;
}
static MTLResourceID rps_gpu_id(id self, SEL _cmd)
{
	(void)_cmd;
	return pso_rid(self, XI_PSO_RENDER, off_rps_device, off_rps_ref);
}
static MTLResourceID cps_gpu_id(id self, SEL _cmd)
{
	(void)_cmd;
	return pso_rid(self, XI_PSO_COMPUTE, off_cps_device, off_cps_ref);
}

// MTLSimArgumentEncoder's indirect command buffer and pipeline state setters: XI_OP_ARGS, which metalhostd applies to
// its encoder (the resource IDs above, in the argument buffer it encodes into)
static void ae_send(id self, uint32_t kind, NSUInteger first, const id* objs, NSUInteger count, SEL cmd)
{
	if (!count) return;
	size_t n = sizeof(struct xi_args) + 4 * (size_t)count;
	uint8_t* p = calloc(1, n);
	if (!p) return;
	struct xi_args a = { { XI_OP_ARGS, (uint32_t)n }, *(uint32_t*)((char*)self + off_ae_ref), kind, first, (uint32_t)count, 0 };
	memcpy(p, &a, sizeof a);
	for (NSUInteger i = 0; i < count; i++) {
		int64_t r;
		if (kind == XI_ARGS_ICB) {
			// its resource ID first (as gpuResourceID: its CPU encodings sent, and refused by name where kernels cannot
			// encode it), which metalhostd's encoder then writes
			r = !objs[i] ? 0 : ic_of(objs[i]) ? (icb_gpu_id(objs[i], NULL), icb_ref(objs[i], NULL)) : -1;
		} else
			r = ic_ref(objs[i], s_pipeline_ref);
		if (r < 0) {
			ic_refused("-[MTLArgumentEncoder %s]: an object of class %s, not the simulator's: index %lu left 0", sel_getName(cmd),
				object_getClassName(objs[i]), (unsigned long)(first + i));
			r = 0;
		}
		uint32_t v = (uint32_t)r;
		memcpy(p + sizeof a + 4 * i, &v, 4);
	}
	struct xi_reply rep;
	char why[512], t[640];
	if (ic_call(ic_ivar(self, off_ae_device), p, n, &rep, why, sizeof why) != 0) {
		snprintf(t, sizeof t, "-[MTLArgumentEncoder %s]: %s", sel_getName(cmd), why);
		ic_refused("%s", t);
		if (kind == XI_ARGS_ICB)
			for (NSUInteger i = 0; i < count; i++) {
				struct ic_icb* b = ic_of(objs[i]);
				if (b) ic_break(b, t);
			}
	}
	free(p);
}
static void ae_icb(id self, SEL _cmd, id icb, NSUInteger index) { ae_send(self, XI_ARGS_ICB, index, &icb, 1, _cmd); }
static void ae_icbs(id self, SEL _cmd, const id* icbs, NSRange r) { ae_send(self, XI_ARGS_ICB, r.location, icbs, r.length, _cmd); }
static void ae_rps(id self, SEL _cmd, id p, NSUInteger index) { ae_send(self, XI_ARGS_RENDER, index, &p, 1, _cmd); }
static void ae_rpss(id self, SEL _cmd, const id* ps, NSRange r) { ae_send(self, XI_ARGS_RENDER, r.location, ps, r.length, _cmd); }
static void ae_cps(id self, SEL _cmd, id p, NSUInteger index) { ae_send(self, XI_ARGS_COMPUTE, index, &p, 1, _cmd); }
static void ae_cpss(id self, SEL _cmd, const id* ps, NSRange r) { ae_send(self, XI_ARGS_COMPUTE, r.location, ps, r.length, _cmd); }

// ---------------------------------------------------------------------------------------------------------------
// Executing them, and naming what fails

// What makes a command buffer fail here, for its error (the first one names it)
static const char ic_why_key = 0, ic_error_key = 0;
static void ic_note(id enc, const char* fmt, ...) __attribute__((format(printf, 2, 3)));
static void ic_note(id enc, const char* fmt, ...)
{
	id cb = ic_ivar(enc, off_stream);
	if (!cb || objc_getAssociatedObject(cb, &ic_why_key)) return;
	char t[640];
	va_list ap;
	va_start(ap, fmt);
	vsnprintf(t, sizeof t, fmt, ap);
	va_end(ap);
	id s = [CLS(NSString) stringWithUTF8String:t];
	if (s) objc_setAssociatedObject(cb, &ic_why_key, s, OBJC_ASSOCIATION_RETAIN);
}

// An execute of `icb` by encoder `enc`: whatever in it is refused, for the command buffer's error
static void ic_execute_note(id enc, id icb, uint64_t location, uint64_t length, int indirect, SEL cmd)
{
	struct ic_icb* b = ic_of(icb);
	if (!b) {
		ic_note(enc, "-[%s %s]: an indirect command buffer of class %s, not the simulator's", object_getClassName(enc),
			sel_getName(cmd), icb ? object_getClassName(icb) : "nil");
		return;
	}
	if (indirect) {
		ic_note(enc, "executeCommandsInBuffer:indirectBuffer:indirectBufferOffset: (a range read on the GPU) is not implemented");
		return;
	}
	char t[640] = "";
	pthread_mutex_lock(&b->lock);
	int64_t i = b->broken ? -1 : xi_first_refused((const char* const*)b->refused, b->count, location, length);
	if (b->broken)
		snprintf(t, sizeof t, "%s", b->broken);
	else if (i >= 0)
		snprintf(t, sizeof t, "indirect command %lld: %s", (long long)i, b->refused[i]);
	pthread_mutex_unlock(&b->lock);
	if (*t) ic_note(enc, "%s", t);
}

// n bytes of a command in a MetalSerializer encoder's stream, after its splits (one more try after one), with
// `use` (and `use2`) in the command buffer's resource list; zeroed, or NULL
static void* ic_stream_cmd(id enc, id use, id use2, uint32_t type, uint32_t n)
{
	id stream = ic_ivar(enc, off_stream);
	for (int tries = 0; tries < 2; tries++) {
		if (!((BOOL(*)(id, SEL))objc_msgSend)(enc, s_splits)) continue;
		if (use && !((BOOL(*)(id, SEL, id, BOOL))objc_msgSend)(stream, s_add_resource, use, NO)) continue;
		if (use2 && !((BOOL(*)(id, SEL, id, BOOL))objc_msgSend)(stream, s_add_resource, use2, NO)) continue;
		void* p = ((void* (*)(id, SEL, uint64_t, uint32_t))objc_msgSend)(enc, s_bytes, n, type);
		if (p) {
			memset(p, 0, n);
			return p;
		}
	}
	ic_say("no room for a %u-byte command in the command stream: the execute is dropped", n);
	return NULL;
}

// MetalSerializer's compute encoder (its own: MTLReportFailure "Not supported")
static void ce_execute(id self, SEL _cmd, id icb, NSRange range)
{
	ic_execute_note(self, icb, range.location, range.length, 0, _cmd);
	uint32_t ref = ic_of(icb) ? icb_ref(icb, NULL) : 0;
	struct xi_execute* c = ic_stream_cmd(self, icb, nil, XI_CS_EXECUTE, sizeof *c);
	if (c) *c = (struct xi_execute){ ref, 0, range.location, range.length };
}

static void ce_execute_indirect(id self, SEL _cmd, id icb, id buffer, NSUInteger offset)
{
	ic_execute_note(self, icb, 0, 0, 1, _cmd);
	uint32_t ref = ic_of(icb) ? icb_ref(icb, NULL) : 0;
	int64_t bref = ic_ref(buffer, s_buffer_ref);
	struct xi_execute_indirect* c = ic_stream_cmd(self, icb, buffer, XI_CS_EXECUTE_INDIRECT, sizeof *c);
	if (c) *c = (struct xi_execute_indirect){ ref, bref > 0 ? (uint32_t)bref : 0, offset };
}

// MetalSerializer's render encoder writes its own executes (metalhostd reads them): what they hit is noted first
static void (*re_execute_orig)(id, SEL, id, NSRange);
static void re_execute(id self, SEL _cmd, id icb, NSRange range)
{
	ic_execute_note(self, icb, range.location, range.length, 0, _cmd);
	re_execute_orig(self, _cmd, icb, range);
}
static void (*re_execute_indirect_orig)(id, SEL, id, id, NSUInteger);
static void re_execute_indirect(id self, SEL _cmd, id icb, id buffer, NSUInteger offset)
{
	ic_execute_note(self, icb, 0, 0, 1, _cmd);
	re_execute_indirect_orig(self, _cmd, icb, buffer, offset);
}

// Every submit sends the encodings queued so far first
static void (*q_submit_orig)(id, SEL, const id*, NSUInteger);
static void q_submit(id self, SEL _cmd, const id* cbs, NSUInteger n)
{
	ic_flush_all();
	q_submit_orig(self, _cmd, cbs, n);
}

// A command buffer that failed on a refusal noted above: its error names it (MTLSimDriver's has only the code)
static id (*cb_error_orig)(id, SEL);
static id cb_error(id self, SEL _cmd)
{
	id e = cb_error_orig(self, _cmd);
	id why = e ? objc_getAssociatedObject(self, &ic_why_key) : nil;
	if (!why) return e;
	id named = objc_getAssociatedObject(self, &ic_error_key);
	if (named) return named;
	id domain = ((id(*)(id, SEL))objc_msgSend)(e, @selector(domain));
	NSInteger code = ((NSInteger(*)(id, SEL))objc_msgSend)(e, @selector(code));
	// the counted form: dictionaryWithObjectsAndKeys: is variadic, and on arm64 a variadic method reads its arguments
	// from the stack, so through a non-variadic objc_msgSend cast it read garbage (the app died with SIGSEGV)
	id objs[2] = { why, e }, keys[2] = { @"NSLocalizedDescription", @"NSUnderlyingError" };
	id info = ((id(*)(id, SEL, const id*, const id*, NSUInteger))objc_msgSend)(CLS(NSDictionary),
		@selector(dictionaryWithObjects:forKeys:count:), objs, keys, (NSUInteger)2);
	named = info ? ((id(*)(id, SEL, id, NSInteger, id))objc_msgSend)(CLS(NSError), @selector(errorWithDomain:code:userInfo:), domain, code, info) : nil;
	if (!named) return e;
	objc_setAssociatedObject(self, &ic_error_key, named, OBJC_ASSOCIATION_RETAIN);
	return named;
}

// ---------------------------------------------------------------------------------------------------------------
// Setup: once MTLSimDriver's classes are there

static int ic_responds(Class c, const char* cls, SEL s)
{
	if (c && class_getInstanceMethod(c, s)) return 1;
	ic_say("%s has no -%s: indirect command buffers stay the runtime's", cls, sel_getName(s));
	return 0;
}

static ptrdiff_t ic_own_ivar(Class c, const char* name, const char* type)
{
	Ivar v = c ? class_getInstanceVariable(c, name) : NULL;
	return v && strcmp(ivar_getTypeEncoding(v), type) == 0 ? ivar_getOffset(v) : -1;
}

// The method of `c`'s own method list (not inherited), or NULL
static Method ic_own(Class c, SEL s)
{
	unsigned n = 0;
	Method* ms = class_copyMethodList(c, &n);
	Method r = NULL;
	for (unsigned i = 0; i < n && !r; i++)
		if (method_getName(ms[i]) == s) r = ms[i];
	free(ms);
	return r;
}

// `c`'s own method for `s` is the runtime's own (MTLReportFailure, or doesNotRecognizeSelector) with this encoding:
// replaced; otherwise left, with a line
static int ic_is_own(Class c, const char* cls, const char* sel, const char* types)
{
	Method m = ic_own(c, sel_registerName(sel));
	if (!m) {
		ic_say("%s has no -%s of its own: left as it is", cls, sel);
		return 0;
	}
	if (strcmp(method_getTypeEncoding(m), types) != 0) {
		ic_say("-[%s %s] is %s, not the %s this was written for: the runtime keeps its own", cls, sel,
			method_getTypeEncoding(m), types);
		return 0;
	}
	return 1;
}

// X86SimIndirectCommandBuffer: an MTLSimResource (its reference, options, device, label) that is an
// MTLIndirectCommandBuffer, with its state behind _x86icb
static Class ic_make_class(void)
{
	Class c = objc_allocateClassPair(objc_getClass("MTLSimResource"), "X86SimIndirectCommandBuffer", 0);
	if (!c) return Nil;
	Protocol* p = objc_getProtocol("MTLIndirectCommandBuffer");
	class_addProtocol(c, p ? p : @protocol(MTLIndirectCommandBuffer));
	class_addIvar(c, "_x86icb", sizeof(void*), 3, "^v");
	class_addMethod(c, sel_registerName("size"), (IMP)icb_size, "Q16@0:8");
	class_addMethod(c, sel_registerName("gpuResourceID"), (IMP)icb_gpu_id, "{MTLResourceID=Q}16@0:8");
	class_addMethod(c, sel_registerName("resetWithRange:"), (IMP)icb_reset, "v32@0:8{_NSRange=QQ}16");
	class_addMethod(c, sel_registerName("indirectRenderCommandAtIndex:"), (IMP)icb_render_command, "@24@0:8Q16");
	class_addMethod(c, sel_registerName("indirectComputeCommandAtIndex:"), (IMP)icb_compute_command, "@24@0:8Q16");
	class_addMethod(c, sel_registerName("indirectCommandBufferRef"), (IMP)icb_ref, "I16@0:8");
	class_addMethod(c, sel_registerName("dealloc"), (IMP)icb_dealloc, "v16@0:8");
	objc_registerClassPair(c);
	return c;
}

static int ic_install(void)
{
	Class dev = objc_getClass("MTLSimDevice"), res = objc_getClass("MTLSimResource"), ser = objc_getClass("MTLSerializer"),
	      enc = objc_getClass("MTLSerializerCommandEncoder"), cenc = objc_getClass("MTLSerializerComputeCommandEncoder"),
	      renc = objc_getClass("MTLSerializerRenderCommandEncoder"), srenc = objc_getClass("MTLSimRenderCommandEncoder"),
	      cb = objc_getClass("MTLSimCommandBuffer"), q = objc_getClass("MTLSimCommandQueue"), ae = objc_getClass("MTLSimArgumentEncoder"),
	      rps = objc_getClass("MTLSimRenderPipelineState"), cps = objc_getClass("MTLSimComputePipelineState"),
	      mcb = objc_getClass("_MTLCommandBuffer");
	c_op = objc_getClass("MTLSimOperation");
	if (!dev || !res || !ser || !enc || !cenc || !renc || !srenc || !cb || !q || !ae || !rps || !cps || !mcb || !c_op) {
		ic_say("MTLSimDriver or MetalSerializer lacks a class this was written for: indirect command buffers stay the runtime's");
		return 0;
	}
	s_resource_conn = sel_registerName("resourceConnection");
	s_serializer = sel_registerName("serializer");
	s_new_ref = sel_registerName("newBufferRef");
	s_delete_ref = sel_registerName("deleteBufferRef:allocator:");
	s_data = sel_registerName("data");
	s_init_resource = sel_registerName("initWithResourceRef:options:device:heap:");
	s_buffer_ref = sel_registerName("bufferRef");
	s_pipeline_ref = sel_registerName("pipelineRef");
	s_dss_ref = sel_registerName("depthStencilRef");
	s_splits = sel_registerName("handleSplits");
	s_bytes = sel_registerName("getCommandBytes:forCommand:");
	s_add_resource = sel_registerName("addResourceReference:isWrite:");
	SEL submit = sel_registerName("submitCommandBuffers:count:"), error = sel_registerName("error");
	if (!ic_responds(dev, "MTLSimDevice", s_resource_conn) || !ic_responds(dev, "MTLSimDevice", s_serializer) ||
	    !ic_responds(ser, "MTLSerializer", s_new_ref) || !ic_responds(ser, "MTLSerializer", s_delete_ref) ||
	    !ic_responds(c_op, "MTLSimOperation", s_data) || !ic_responds(res, "MTLSimResource", s_init_resource) ||
	    !ic_responds(cenc, "MTLSerializerComputeCommandEncoder", s_splits) || !ic_responds(enc, "MTLSerializerCommandEncoder", s_bytes) ||
	    !ic_responds(cb, "MTLSimCommandBuffer", s_add_resource) || !ic_responds(mcb, "_MTLCommandBuffer", error))
		return 0;
	off_stream = ic_own_ivar(enc, "stream", "@\"<MTLSerializerCommandStream>\"");
	off_ae_device = ic_own_ivar(ae, "_device", "@\"MTLSimDevice\"");
	off_ae_ref = ic_own_ivar(ae, "_reference", "I");
	off_rps_device = ic_own_ivar(rps, "_device", "@\"MTLSimDevice\"");
	off_rps_ref = ic_own_ivar(rps, "_pipelineRef", "I");
	off_cps_device = ic_own_ivar(cps, "_device", "@\"MTLSimDevice\"");
	off_cps_ref = ic_own_ivar(cps, "_pipelineRef", "I");
	if (off_stream < 0 || off_ae_device < 0 || off_ae_ref < 0 || off_rps_device < 0 || off_rps_ref < 0 || off_cps_device < 0 ||
	    off_cps_ref < 0) {
		ic_say("MetalSerializer's encoders or MTLSimDriver's argument encoder and pipeline states are not the ones written for: "
		       "indirect command buffers stay the runtime's");
		return 0;
	}
	// the runtime's own aborting maker, compute executes and raising argument encoder setters, with these encodings
	static const char* const dev_types = "@40@0:8@16Q24Q32";
	if (!ic_is_own(dev, "MTLSimDevice", "newIndirectCommandBufferWithDescriptor:maxCommandCount:options:", dev_types) ||
	    !ic_is_own(cenc, "MTLSerializerComputeCommandEncoder", "executeCommandsInBuffer:withRange:", "v40@0:8@16{_NSRange=QQ}24") ||
	    !ic_is_own(cenc, "MTLSerializerComputeCommandEncoder", "executeCommandsInBuffer:indirectBuffer:indirectBufferOffset:", "v40@0:8@16@24Q32") ||
	    !ic_is_own(ae, "MTLSimArgumentEncoder", "setIndirectCommandBuffer:atIndex:", "v32@0:8@16Q24") ||
	    !ic_is_own(ae, "MTLSimArgumentEncoder", "setIndirectCommandBuffers:withRange:", "v40@0:8r^@16{_NSRange=QQ}24") ||
	    !ic_is_own(ae, "MTLSimArgumentEncoder", "setRenderPipelineState:atIndex:", "v32@0:8@16Q24") ||
	    !ic_is_own(ae, "MTLSimArgumentEncoder", "setRenderPipelineStates:withRange:", "v40@0:8r^@16{_NSRange=QQ}24") ||
	    !ic_is_own(ae, "MTLSimArgumentEncoder", "setComputePipelineState:atIndex:", "v32@0:8@16Q24") ||
	    !ic_is_own(ae, "MTLSimArgumentEncoder", "setComputePipelineStates:withRange:", "v40@0:8r^@16{_NSRange=QQ}24"))
		return 0;
	Method rex = class_getInstanceMethod(renc, sel_registerName("executeCommandsInBuffer:withRange:")),
	       rexi = class_getInstanceMethod(renc, sel_registerName("executeCommandsInBuffer:indirectBuffer:indirectBufferOffset:")),
	       sub = ic_own(q, submit), err = class_getInstanceMethod(mcb, error);
	if (!rex || !rexi || !sub || strcmp(method_getTypeEncoding(sub), "v32@0:8r^@16Q24") != 0 || ic_own(srenc, method_getName(rex)) ||
	    ic_own(srenc, method_getName(rexi)) || ic_own(cb, error)) {
		ic_say("MetalSerializer's render encoder, MTLSimCommandQueue or MTLSimCommandBuffer is not the one written for: "
		       "indirect command buffers stay the runtime's");
		return 0;
	}
	c_resource = res;
	c_icb = ic_make_class();
	Ivar iv = c_icb ? class_getInstanceVariable(c_icb, "_x86icb") : NULL;
	if (!iv) {
		ic_say("X86SimIndirectCommandBuffer could not be made: indirect command buffers stay the runtime's");
		return 0;
	}
	off_icb = ivar_getOffset(iv);
	// the originals first: once a hook is visible another thread may call it
	re_execute_orig = (void (*)(id, SEL, id, NSRange))method_getImplementation(rex);
	re_execute_indirect_orig = (void (*)(id, SEL, id, id, NSUInteger))method_getImplementation(rexi);
	cb_error_orig = (id(*)(id, SEL))method_getImplementation(err);
	q_submit_orig = (void (*)(id, SEL, const id*, NSUInteger))method_getImplementation(sub);
	method_setImplementation(sub, (IMP)q_submit);
	class_addMethod(objc_getClass("MTLSimCommandBuffer"), sel_registerName("error"), (IMP)cb_error, method_getTypeEncoding(err));
	class_addMethod(objc_getClass("MTLSimRenderCommandEncoder"), sel_registerName("executeCommandsInBuffer:withRange:"),
		(IMP)re_execute, method_getTypeEncoding(rex));
	class_addMethod(objc_getClass("MTLSimRenderCommandEncoder"), sel_registerName("executeCommandsInBuffer:indirectBuffer:indirectBufferOffset:"),
		(IMP)re_execute_indirect, method_getTypeEncoding(rexi));
	class_replaceMethod(objc_getClass("MTLSerializerComputeCommandEncoder"), sel_registerName("executeCommandsInBuffer:withRange:"),
		(IMP)ce_execute, "v40@0:8@16{_NSRange=QQ}24");
	class_replaceMethod(objc_getClass("MTLSerializerComputeCommandEncoder"),
		sel_registerName("executeCommandsInBuffer:indirectBuffer:indirectBufferOffset:"), (IMP)ce_execute_indirect, "v40@0:8@16@24Q32");
	class_replaceMethod(objc_getClass("MTLSimArgumentEncoder"), sel_registerName("setIndirectCommandBuffer:atIndex:"), (IMP)ae_icb, "v32@0:8@16Q24");
	class_replaceMethod(objc_getClass("MTLSimArgumentEncoder"), sel_registerName("setIndirectCommandBuffers:withRange:"), (IMP)ae_icbs,
		"v40@0:8r^@16{_NSRange=QQ}24");
	class_replaceMethod(objc_getClass("MTLSimArgumentEncoder"), sel_registerName("setRenderPipelineState:atIndex:"), (IMP)ae_rps, "v32@0:8@16Q24");
	class_replaceMethod(objc_getClass("MTLSimArgumentEncoder"), sel_registerName("setRenderPipelineStates:withRange:"), (IMP)ae_rpss,
		"v40@0:8r^@16{_NSRange=QQ}24");
	class_replaceMethod(objc_getClass("MTLSimArgumentEncoder"), sel_registerName("setComputePipelineState:atIndex:"), (IMP)ae_cps, "v32@0:8@16Q24");
	class_replaceMethod(objc_getClass("MTLSimArgumentEncoder"), sel_registerName("setComputePipelineStates:withRange:"), (IMP)ae_cpss,
		"v40@0:8r^@16{_NSRange=QQ}24");
	// MTLSimRenderPipelineState and MTLSimComputePipelineState inherit Metal's (a table index with no meaning here)
	class_addMethod(objc_getClass("MTLSimRenderPipelineState"), sel_registerName("gpuResourceID"), (IMP)rps_gpu_id, "{MTLResourceID=Q}16@0:8");
	class_addMethod(objc_getClass("MTLSimComputePipelineState"), sel_registerName("gpuResourceID"), (IMP)cps_gpu_id, "{MTLResourceID=Q}16@0:8");
	// the maker last: nothing makes one of these before everything that takes one is in
	class_replaceMethod(objc_getClass("MTLSimDevice"), sel_registerName("newIndirectCommandBufferWithDescriptor:maxCommandCount:options:"),
		(IMP)dev_new_icb, dev_types);
	Method older = ic_own(dev, sel_registerName("newIndirectCommandBufferWithDescriptor:maxCount:options:"));
	if (older && strcmp(method_getTypeEncoding(older), dev_types) == 0)
		class_replaceMethod(objc_getClass("MTLSimDevice"), sel_registerName("newIndirectCommandBufferWithDescriptor:maxCount:options:"),
			(IMP)dev_new_icb, dev_types);
	if (icb_log) ic_say("on: MTLSimDevice makes indirect command buffers through metalhostd");
	return 1;
}

// Called for every image dyld adds, and again by shim_icb_load after each dlopen (simshim.c): dyld calls a dlopen's
// add-image callbacks before the image's classes are registered, and Metal dlopens MTLSimDriver when the first device
// is made (tests/metal/native/test_simshim_hooks.py)
static void icb_added(const struct mach_header* mh, intptr_t slide)
{
	static int done;
	(void)mh, (void)slide;
	if (__atomic_load_n(&done, __ATOMIC_ACQUIRE)) return;
	if (!objc_getClass("MTLSimDevice") || !objc_getClass("MTLSimArgumentEncoder") || !objc_getClass("MTLSerializerComputeCommandEncoder") ||
	    !objc_getClass("MTLSimOperation"))
		return;
	if (__atomic_exchange_n(&done, 1, __ATOMIC_ACQ_REL)) return;
	if (ic_install()) __atomic_store_n(&icb_ready, 1, __ATOMIC_RELEASE);
}

// after each dlopen (simshim.c shim_metal_dlopen): MTLSimDriver's classes are registered by then
__attribute__((visibility("hidden"))) void shim_icb_load(void)
{
	icb_added(NULL, 0);
}

// simshim.c: the feature queries answer YES only once all of the above is in
__attribute__((visibility("hidden"))) int shim_icb_ready(void)
{
	return __atomic_load_n(&icb_ready, __ATOMIC_ACQUIRE);
}

__attribute__((constructor)) static void shim_icb_setup(void)
{
	const char* e = getenv("X86SIM_METAL_ICB");
	icb_log = e && strcmp(e, "log") == 0;
	_dyld_register_func_for_add_image(icb_added);
}
