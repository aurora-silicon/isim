// x86Sim: carry what Apple's MetalSerializer drops between a simulator app and metalhostd
// (host/metalhostd/vkmtl_proto.h "Serializer carriers"; tests/metal/native/test_simshim_carry.py).
//
// MTLSimDriver's command encoders are MetalSerializer's: MTLSimRenderCommandEncoder is an
// MTLSerializerRenderCommandEncoder, MTLSimBlitCommandEncoder an MTLSerializerBlitCommandEncoder, and a compute encoder
// is an MTLSerializerComputeCommandEncoder. Three things never reach metalhostd through them (iOS 27.3 runtime):
// * A compute encoder's dispatch type. The client's encoder keeps it (-dispatchType), but a segment header holds only
//   the encoder type, and metalhostd's deserializer
//   opens every compute encoder with -computeCommandEncoder: a concurrent encoder ran serial.
// * Attribute strides. -setVertexBuffer:offset:attributeStride:atIndex: and the seven other stride setters of the
//   render and compute serializers bind without a stride for MTLAttributeStrideStatic and call
//   -doesNotRecognizeSelector: for any other stride (iOS 27.3, render and
//   compute alike): an app with an MTLBufferLayoutStrideDynamic layout, and the Metal 4 replay of
//   setAddress:attributeStride:, raised.
// * barrierAfterQueueStages:beforeStages: (iOS 26), which _MTLCommandEncoder raises and
//   MTLSerializerParallelRenderCommandEncoder does not have.
// * A render encoder's memory barriers. The serializer writes memoryBarrierWithScope:afterStages:beforeStages: and
//   memoryBarrierWithResources:count:afterStages:beforeStages: (iOS has no textureBarrier), but metalhostd's
//   deserializer reads each and calls nothing: a draw after a barrier ran before the
//   draws it waits for had written, on a tiler from the vertex stage on.
// * setVertexAmplificationCount:viewMappings:. metalhostd's encoder is never called: a draw for 2 views drew one, and one
//   for 3 was not refused.
// * A sampler descriptor's lodBias and reductionMode (iOS 26): metalhostd's descriptor has neither.
// * Which render encoders are one parallel render encoder's. metalhostd gets each as an encoder of its own, and two that
//   counted visibility at one offset overwrote each other's result, where Metal adds them up.
// Once metalhostd answers the handshake below, they go in calls the stream does hold:
// * a concurrent compute encoder's first command is memoryBarrierWithScope: of VKMTL_CARRY_SCOPE_TAG |
//   MTLDispatchTypeConcurrent (the stream holds a scope's low 16 bits; Metal's scopes are bits 0-2), which metalhostd
//   takes as the encoder's dispatch type, not as a barrier;
// * a bind with a stride is the same bind without one at offset VKMTL_CARRY_OFFSET(offset, stride) (bit 63, the
//   stride in bits 40-62, the offset in bits 0-39; the serializer writes an offset as it is given), which metalhostd
//   sends as the stride form. Bytes hold no offset: they go in a Shared buffer of their own, bound at offset 0. The
//   device then answers YES to -supportsDynamicAttributeStride, without which Metal's pipeline descriptor validation
//   refuses a layout of MTLBufferLayoutStrideDynamic.
// * a queue barrier is two memory barriers of scopes VKMTL_CARRY_QBAR_TAG | its after stages and VKMTL_CARRY_QBAR_TAG |
//   VKMTL_CARRY_QBAR_BEFORE | its before stages (10 bits each: qbar_pack) on a compute encoder, a fill of the
//   handshake's buffer on a blit encoder, and an update of the carrier fence with stages VKMTL_CARRY_FENCE_QBAR | both
//   on a render encoder (the serializer and deserializer pass updateFence:afterStages:'s 32 stage bits as they are);
//   metalhostd sends VKMTL_C_QUEUE_BARRIER for them, and only answers that it carries them where mtlvk takes it. A
//   parallel render encoder's goes in the render encoder it makes next, or in one made for it at its end.
// * a render encoder's memory barrier is an update of the carrier fence with stages VKMTL_CARRY_FENCE_RBAR | its scope
//   and stages, which metalhostd sends as VKMTL_C_RE_BARRIER among the pass's commands.
// * a vertex amplification count is an update of the carrier fence with stages VKMTL_CARRY_FENCE_AMPLIFY | the count, after
//   one VKMTL_CARRY_FENCE_AMPMAP for each view mapping.
// * a sampler's lodBias and reductionMode are in a slot of the handshake's buffer, which its descriptor's lodMaxClamp names
//   (VKMTL_CARRY_SAMPLER_TAG).
// * the second render encoder of a parallel one, and each later one, begins with an update of the carrier fence with
//   stages VKMTL_CARRY_FENCE_PARALLEL.
// * Why a command buffer failed. The app's NSError was made of a domain and a code that is always Internal or Timeout:
//   no reason, and none of its encoders was ever said to be at fault.
// * metalhostd writes Metal's own code, the encoder and the reason into the handshake's buffer before the command buffer
//   completes, and the error is made of them here ("Failures" below).
// A metalhostd that does not answer gets none: compute encoders stay serial, a stride bind binds without its stride
// and says why here (mtlvk refuses by name a draw that fetches a dynamic layout through a plain bind), a queue
// barrier is refused by name, and a render memory barrier, a vertex amplification count or a
// sampler's bias and reduction are dropped as before, said once.
#import <Metal/Metal.h>
#include <float.h>
#include <mach-o/dyld.h>
#include <objc/message.h>
#include <objc/runtime.h>
#include <pthread.h>
#include <stdarg.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include "vkmtl_failtime.h"  // host/metalhostd (the build puts it beside this file)
#include "vkmtl_fault.h"     // host/metalhostd, too

#if !__has_feature(objc_arc)
#error "simshim_carry.m is built with ARC (-fobjc-arc): its init hook is annotated for it"
#endif

#pragma clang diagnostic ignored "-Wdeprecated-declarations"
#pragma clang diagnostic ignored "-Wunguarded-availability"
#pragma clang diagnostic ignored "-Wunguarded-availability-new"

enum { CARRY_VERSION = 1, CARRY_DISPATCH_TYPE = 1, CARRY_STRIDE = 2, CARRY_QUEUE_BARRIER = 4, CARRY_RENDER_BARRIER = 8,
       CARRY_WORKING_SET = 16, CARRY_AMPLIFY = 32, CARRY_SAMPLER = 64, CARRY_OFFERS = 128,
       CARRY_MAX_BUFFER = 256, CARRY_PARALLEL = 512, CARRY_FAILURES = 1024 };
static const char k_carry_magic[16] = "x86Sim carry\0\0\0\1";            // VKMTL_CARRY_MAGIC
typedef struct {
	char magic[16];      // VKMTL_CARRY_MAGIC (client)
	uint32_t version;    // VKMTL_CARRY_VERSION (client)
	uint32_t answered;   // 1 once metalhostd answered (metalhostd)
	uint32_t carried;    // VKMTL_CARRY_* it decodes (metalhostd)
	uint32_t id;         // of this buffer (metalhostd)
	uint64_t workingSet; // recommendedMaxWorkingSetSize, where carried has CARRY_WORKING_SET (metalhostd)
	uint32_t offers;     // VKMTL_OFFERS_*, where carried has CARRY_OFFERS (metalhostd)
	uint32_t pad;
	uint64_t maxBuffer;  // maxBufferLength, where carried has CARRY_MAX_BUFFER (metalhostd)
} carry_header;  // vkmtl_carry_header
_Static_assert(sizeof(carry_header) == 56, "vkmtl_carry_header is 56 bytes");
static const uint64_t kCarryTag = 1ull << 63;              // VKMTL_CARRY_TAG
enum { kCarryStrideShift = 40 };                             // VKMTL_CARRY_STRIDE_SHIFT
static const uint64_t kCarryStrideMax = 0x7fffffull;         // VKMTL_CARRY_STRIDE_MAX
static const uint64_t kCarryOffsetMax = (1ull << 40) - 1;    // VKMTL_CARRY_OFFSET_MAX
static const NSUInteger kCarryScopeTag = 0xc000;             // VKMTL_CARRY_SCOPE_TAG
static const NSUInteger kCarryBufferLength = 8192;           // VKMTL_CARRY_BUFFER_LENGTH
static const NSUInteger kQbarTag = 0xa000;                   // VKMTL_CARRY_QBAR_TAG
static const NSUInteger kQbarBefore = 0x1000;                // VKMTL_CARRY_QBAR_BEFORE
static const NSUInteger kQbarFillAt = 64;                    // VKMTL_CARRY_QBAR_FILL_AT
static const uint8_t kQbarFillValue = 0xb7;                  // VKMTL_CARRY_QBAR_FILL_VALUE
static const NSUInteger kFenceQbar = 0xa5b00000;             // VKMTL_CARRY_FENCE_QBAR
static const NSUInteger kFenceRbar = 0xa5c00000;             // VKMTL_CARRY_FENCE_RBAR
static const NSUInteger kFenceAmplify = 0xa5d00000;          // VKMTL_CARRY_FENCE_AMPLIFY
static const NSUInteger kFenceAmpmap = 0xa5e00000;           // VKMTL_CARRY_FENCE_AMPMAP
static const NSUInteger kFenceParallel = 0xa5f00000;         // VKMTL_CARRY_FENCE_PARALLEL
static const uint32_t kSamplerTag = 0x7e000000;              // VKMTL_CARRY_SAMPLER_TAG
static const uint32_t kSamplerMask = 0xff800000;             // VKMTL_CARRY_SAMPLER_MASK
static const NSUInteger kSamplerAt = 2560;                   // VKMTL_CARRY_SAMPLER_AT
enum { kSamplers = 96 };                                     // VKMTL_CARRY_SAMPLERS
typedef struct { uint32_t filled, reductionMode; float lodBias, lodMaxClamp; } carry_sampler;  // vkmtl_carry_sampler
static const NSUInteger kFailureAt = 4096;                   // VKMTL_CARRY_FAILURE_AT
enum { kFailures = 8 };                                      // VKMTL_CARRY_FAILURE_SLOTS
static const uint32_t kNoEncoder = 0xffffffff;               // VKMTL_CARRY_NO_ENCODER
typedef struct {
	uint64_t seq, start, end;
	uint32_t code, encoder, encoders, pad;
	char text[472];
} carry_failure;  // vkmtl_carry_failure
_Static_assert(sizeof(carry_failure) == 512, "vkmtl_carry_failure is 512 bytes");
static const NSUInteger kStrideStatic = (NSUInteger)-1;      // MTLAttributeStrideStatic

static int carry_on;
static int carry_said;  // refusals said so far (the first 16 are)

static void carry_say(const char* fmt, ...) __attribute__((format(printf, 1, 2)));
static void carry_say(const char* fmt, ...)
{
	va_list ap;
	va_start(ap, fmt);
	fputs("simshim carry: ", stderr);
	vfprintf(stderr, fmt, ap);
	fputc('\n', stderr);
	va_end(ap);
}

// ---------------------------------------------------------------------------------------------------------------
// The handshake: what this process's metalhostd decodes, asked once through a Shared buffer of the device (as the
// Metal 4 counter heaps ask, simshim_mtl4.m): the client writes the magic and version, then reads the buffer's
// gpuAddress, a synchronous call that reaches -[VKMTLBuffer gpuAddress], where metalhostd answers in the header.
static pthread_mutex_t carry_lock = PTHREAD_MUTEX_INITIALIZER;
static int carry_asked;
static uint32_t carry_bits;
static uint64_t carry_working_set;
static uint32_t carry_gpu_offers;
static uint64_t carry_max_buffer;
static id<MTLBuffer> carry_buf;  // the handshake's buffer, kept where queue barriers (a blit's fill names it), samplers or failures are carried
static __thread int carry_asking;  // this thread runs the handshake: what the device calls meanwhile is not carried

static uint32_t carry_carried(id<MTLDevice> dev)
{
	if (__atomic_load_n(&carry_asked, __ATOMIC_ACQUIRE)) return carry_bits;
	if (!dev || carry_asking) return 0;
	pthread_mutex_lock(&carry_lock);
	if (!carry_asked) {
		carry_asking = 1;
		id<MTLBuffer> b = [dev newBufferWithLength:kCarryBufferLength options:MTLResourceStorageModeShared];
		carry_header* h = b ? (carry_header*)[b contents] : NULL;
		uint32_t bits = 0;
		if (h) {
			memset(h, 0, sizeof *h);
			memcpy(h->magic, k_carry_magic, sizeof h->magic);
			h->version = CARRY_VERSION;
			__atomic_thread_fence(__ATOMIC_SEQ_CST);
			(void)[b gpuAddress];  // metalhostd answers in the header before this returns
			if (__atomic_load_n(&h->answered, __ATOMIC_ACQUIRE))
				bits = h->carried & (CARRY_DISPATCH_TYPE | CARRY_STRIDE | CARRY_QUEUE_BARRIER | CARRY_RENDER_BARRIER |
				                     CARRY_WORKING_SET | CARRY_AMPLIFY | CARRY_SAMPLER | CARRY_OFFERS | CARRY_MAX_BUFFER |
				                     CARRY_PARALLEL | CARRY_FAILURES);
			if (bits & CARRY_WORKING_SET) carry_working_set = h->workingSet;
			if (bits & CARRY_OFFERS) carry_gpu_offers = h->offers;
			if (bits & CARRY_MAX_BUFFER) carry_max_buffer = h->maxBuffer;
		}
		if (bits & (CARRY_QUEUE_BARRIER | CARRY_SAMPLER | CARRY_FAILURES)) carry_buf = b;
		b = nil;
		carry_asking = 0;
		carry_bits = bits;
		carry_say("metalhostd carries compute dispatch types: %s, attribute strides: %s, queue barriers: %s, "
		          "render barriers: %s, working set: %llu MB, largest buffer: %llu MB, the GPU offers %#x%s",
		          bits & CARRY_DISPATCH_TYPE ? "yes" : "no", bits & CARRY_STRIDE ? "yes" : "no",
		          bits & CARRY_QUEUE_BARRIER ? "yes" : "no", bits & CARRY_RENDER_BARRIER ? "yes" : "no",
		          (unsigned long long)carry_working_set >> 20, (unsigned long long)carry_max_buffer >> 20, carry_gpu_offers,
		          h ? "" : " (no Shared buffer for the handshake)");
		__atomic_store_n(&carry_asked, 1, __ATOMIC_RELEASE);
	}
	pthread_mutex_unlock(&carry_lock);
	return carry_bits;
}

static id<MTLDevice> carry_device(id o)
{
	return [o respondsToSelector:@selector(device)] ? [(id<MTLCommandEncoder>)o device] : nil;
}

// ---------------------------------------------------------------------------------------------------------------
// Attribute strides

// The offset that carries `stride` (VKMTL_CARRY_OFFSET) in *offset, or NO and why not.
static BOOL carry_offset(id e, NSUInteger* offset, NSUInteger stride, const char* what)
{
	const char* why = NULL;
	if (!(carry_carried(carry_device(e)) & CARRY_STRIDE)) why = "this metalhostd does not carry attribute strides";
	else if (stride > kCarryStrideMax) why = "the stride is past the carrier's 23 bits";
	else if (*offset > kCarryOffsetMax) why = "the offset is past the carrier's 40 bits";
	if (why) {
		if (__atomic_fetch_add(&carry_said, 1, __ATOMIC_RELAXED) < 16)
			carry_say("refused: %s attributeStride:%lu: %s; bound without it", what, (unsigned long)stride, why);
		return NO;
	}
	*offset = (NSUInteger)(kCarryTag | ((uint64_t)stride << kCarryStrideShift) | *offset);
	return YES;
}

typedef void (*buffer_fn)(id, SEL, id, NSUInteger, NSUInteger);
typedef void (*offset_fn)(id, SEL, NSUInteger, NSUInteger);
typedef void (*bytes_fn)(id, SEL, const void*, NSUInteger, NSUInteger);

static void bind_buffer(id e, SEL plain, id b, NSUInteger o, NSUInteger s, NSUInteger i, const char* what)
{
	if (s != kStrideStatic) carry_offset(e, &o, s, what);
	((buffer_fn)objc_msgSend)(e, plain, b, o, i);
}

static void bind_offset(id e, SEL plain, NSUInteger o, NSUInteger s, NSUInteger i, const char* what)
{
	if (s != kStrideStatic) carry_offset(e, &o, s, what);
	((offset_fn)objc_msgSend)(e, plain, o, i);
}

// Bytes with a stride: a Shared buffer of the bytes, bound at offset 0. The command buffer holds it until it completes
// (MTLSimCommandBuffer -addResourceReference:isWrite: keeps every resource a retained-references command buffer
// binds), and the encoder holds it until it is freed.
static void bind_bytes(id e, SEL plain_bytes, SEL plain_buffer, const void* p, NSUInteger n, NSUInteger s, NSUInteger i,
                       const char* what)
{
	id<MTLDevice> dev = carry_device(e);
	if (s == kStrideStatic || !(carry_carried(dev) & CARRY_STRIDE)) {
		if (s != kStrideStatic) {
			NSUInteger o = 0;
			carry_offset(e, &o, s, what);  // says why
		}
		((bytes_fn)objc_msgSend)(e, plain_bytes, p, n, i);
		return;
	}
	id<MTLBuffer> b = n ? [dev newBufferWithBytes:p length:n options:MTLResourceStorageModeShared] : nil;
	if (!b) {
		if (__atomic_fetch_add(&carry_said, 1, __ATOMIC_RELAXED) < 16)
			carry_say("refused: %s attributeStride:%lu: no Shared buffer of %lu bytes for the bytes; bound without it",
			          what, (unsigned long)s, (unsigned long)n);
		((bytes_fn)objc_msgSend)(e, plain_bytes, p, n, i);
		return;
	}
	objc_setAssociatedObject(e, (__bridge const void*)b, b, OBJC_ASSOCIATION_RETAIN);
	bind_buffer(e, plain_buffer, b, 0, s, i, what);
}

// MTLSerializerRenderCommandEncoder: the vertex stage's stride setters
static void rv_buffer(id e, SEL _cmd, id b, NSUInteger o, NSUInteger s, NSUInteger i)
{
	bind_buffer(e, @selector(setVertexBuffer:offset:atIndex:), b, o, s, i, "setVertexBuffer:offset:attributeStride:atIndex:");
}
static void rv_offset(id e, SEL _cmd, NSUInteger o, NSUInteger s, NSUInteger i)
{
	bind_offset(e, @selector(setVertexBufferOffset:atIndex:), o, s, i, "setVertexBufferOffset:attributeStride:atIndex:");
}
static void rv_bytes(id e, SEL _cmd, const void* p, NSUInteger n, NSUInteger s, NSUInteger i)
{
	bind_bytes(e, @selector(setVertexBytes:length:atIndex:), @selector(setVertexBuffer:offset:atIndex:), p, n, s, i,
	           "setVertexBytes:length:attributeStride:atIndex:");
}
static void rv_buffers(id e, SEL _cmd, const id* bs, const NSUInteger* os, const NSUInteger* ss, NSRange r)
{
	for (NSUInteger k = 0; k < r.length; k++)
		rv_buffer(e, _cmd, bs ? bs[k] : nil, os ? os[k] : 0, ss ? ss[k] : kStrideStatic, r.location + k);
}

// MTLSerializerComputeCommandEncoder: the same for compute stage_in
static void cs_buffer(id e, SEL _cmd, id b, NSUInteger o, NSUInteger s, NSUInteger i)
{
	bind_buffer(e, @selector(setBuffer:offset:atIndex:), b, o, s, i, "setBuffer:offset:attributeStride:atIndex:");
}
static void cs_offset(id e, SEL _cmd, NSUInteger o, NSUInteger s, NSUInteger i)
{
	bind_offset(e, @selector(setBufferOffset:atIndex:), o, s, i, "setBufferOffset:attributeStride:atIndex:");
}
static void cs_bytes(id e, SEL _cmd, const void* p, NSUInteger n, NSUInteger s, NSUInteger i)
{
	bind_bytes(e, @selector(setBytes:length:atIndex:), @selector(setBuffer:offset:atIndex:), p, n, s, i,
	           "setBytes:length:attributeStride:atIndex:");
}
static void cs_buffers(id e, SEL _cmd, const id* bs, const NSUInteger* os, const NSUInteger* ss, NSRange r)
{
	for (NSUInteger k = 0; k < r.length; k++)
		cs_buffer(e, _cmd, bs ? bs[k] : nil, os ? os[k] : 0, ss ? ss[k] : kStrideStatic, r.location + k);
}

// ---------------------------------------------------------------------------------------------------------------
// A compute encoder's dispatch type: -initWithCommandBuffer:dispatchType: and the descriptor forms of
// MTLSimCommandBuffer all end in -initWithCommandBuffer:descriptor:serializer:, which writes the first segment's
// header; the carrier is the command right after it. An init consumes its receiver and returns its result retained:
// both pass through here as plain pointers, which ARC leaves alone.
typedef void* (*ce_init_fn)(void*, SEL, id, id, id);
static ce_init_fn orig_ce_init;

static void* ce_init(void* self, SEL _cmd, id cb, id desc, id ser)
{
	void* made = orig_ce_init(self, _cmd, cb, desc, ser);
	__unsafe_unretained id e = (__bridge id)made;
	if (e && [e respondsToSelector:@selector(dispatchType)] &&
	    [(id<MTLComputeCommandEncoder>)e dispatchType] == MTLDispatchTypeConcurrent &&
	    (carry_carried(carry_device(cb)) & CARRY_DISPATCH_TYPE))
		[(id<MTLComputeCommandEncoder>)e memoryBarrierWithScope:(MTLBarrierScope)(kCarryScopeTag | MTLDispatchTypeConcurrent)];
	return made;
}

// ---------------------------------------------------------------------------------------------------------------
// barrierAfterQueueStages:beforeStages: (VKMTL_CARRY_QUEUE_BARRIER): the work of `before` encoded after it, in its
// encoder and later ones, waits for the work of `after` that earlier encoders encoded.

// MTLStages in 10 bits (vkmtl_qbar_pack): Vertex..Mesh at 0-4, ResourceState..MachineLearning at 5-9; a set with any
// other bit (MTLStageAll) is every stage
static NSUInteger qbar_pack(MTLStages s)
{
	if (s & ~(MTLStages)(0x1full | 0x1full << 26)) return 0x3ff;
	return (NSUInteger)(s & 0x1f) | (NSUInteger)(s >> 26 & 0x1f) << 5;
}

static BOOL qbar_carried(id e, const char* what)
{
	if (carry_carried(carry_device(e)) & CARRY_QUEUE_BARRIER) return YES;
	if (__atomic_fetch_add(&carry_said, 1, __ATOMIC_RELAXED) < 16)
		carry_say("refused: -[%s barrierAfterQueueStages:beforeStages:]: this metalhostd does not carry queue barriers", what);
	return NO;
}

static void ce_qbar(id self, SEL _cmd, MTLStages a, MTLStages b)
{
	if (!qbar_carried(self, "MTLComputeCommandEncoder")) return;
	id<MTLComputeCommandEncoder> e = self;
	[e memoryBarrierWithScope:(MTLBarrierScope)(kQbarTag | qbar_pack(a))];
	[e memoryBarrierWithScope:(MTLBarrierScope)(kQbarTag | kQbarBefore | qbar_pack(b))];
}

// The render encoders' carrier: an update of a fence of the device's own, made once for it (the deserializer drops
// every render memory barrier, but passes updateFence:afterStages:'s 32 stage bits as they are)
static pthread_mutex_t fence_lock = PTHREAD_MUTEX_INITIALIZER;
static char fence_key;

static id<MTLFence> carry_fence(id<MTLDevice> dev)
{
	if (!dev) return nil;
	pthread_mutex_lock(&fence_lock);
	id<MTLFence> f = objc_getAssociatedObject(dev, &fence_key);
	if (!f && (f = [dev newFence])) objc_setAssociatedObject(dev, &fence_key, f, OBJC_ASSOCIATION_RETAIN);
	pthread_mutex_unlock(&fence_lock);
	return f;
}

static BOOL fence_carry(id e, NSUInteger stages, const char* what)
{
	id<MTLFence> f = carry_fence(carry_device(e));
	if (!f) {
		if (__atomic_fetch_add(&carry_said, 1, __ATOMIC_RELAXED) < 16)
			carry_say("refused: -[MTLRenderCommandEncoder %s]: no fence for its carrier", what);
		return NO;
	}
	[(id<MTLRenderCommandEncoder>)e updateFence:f afterStages:(MTLRenderStages)stages];
	return YES;
}

static void re_qbar(id self, SEL _cmd, MTLStages a, MTLStages b)
{
	if (!qbar_carried(self, "MTLRenderCommandEncoder")) return;
	fence_carry(self, kFenceQbar | qbar_pack(a) | qbar_pack(b) << 10, "barrierAfterQueueStages:beforeStages:");
}

static void be_qbar(id self, SEL _cmd, MTLStages a, MTLStages b)
{
	if (!qbar_carried(self, "MTLBlitCommandEncoder")) return;
	[(id<MTLBlitCommandEncoder>)self fillBuffer:carry_buf range:NSMakeRange(kQbarFillAt + qbar_pack(a), 1 + qbar_pack(b))
	                                      value:kQbarFillValue];
}

// A parallel render encoder's barrier: kept until it makes its next render encoder, which takes it (a barrier in any
// of the pass's encoders orders the pass), or, where it makes none after it, in one made for it at its endEncoding.
// Two kept before one is made join (each set the union).
static pthread_mutex_t qbar_lock = PTHREAD_MUTEX_INITIALIZER;
static char qbar_key;
typedef id (*sub_fn)(id, SEL);
typedef void (*end_fn)(id, SEL);
static sub_fn orig_pe_sub;
static end_fn orig_pe_end;

static BOOL pe_take(id pe, MTLStages* a, MTLStages* b)
{
	pthread_mutex_lock(&qbar_lock);
	NSData* kept = objc_getAssociatedObject(pe, &qbar_key);
	if (kept) {
		const uint64_t* v = kept.bytes;
		*a = (MTLStages)v[0];
		*b = (MTLStages)v[1];
		objc_setAssociatedObject(pe, &qbar_key, nil, OBJC_ASSOCIATION_RETAIN);
	}
	pthread_mutex_unlock(&qbar_lock);
	return kept != nil;
}

static void pe_qbar(id self, SEL _cmd, MTLStages a, MTLStages b)
{
	if (!qbar_carried(self, "MTLParallelRenderCommandEncoder")) return;
	pthread_mutex_lock(&qbar_lock);
	NSData* kept = objc_getAssociatedObject(self, &qbar_key);
	uint64_t v[2] = { a, b };
	if (kept) {
		v[0] |= ((const uint64_t*)kept.bytes)[0];
		v[1] |= ((const uint64_t*)kept.bytes)[1];
	}
	objc_setAssociatedObject(self, &qbar_key, [NSData dataWithBytes:v length:sizeof v], OBJC_ASSOCIATION_RETAIN);
	pthread_mutex_unlock(&qbar_lock);
}

// The render encoders of a parallel one after its first say so (VKMTL_CARRY_PARALLEL). The first is noted on the
// parallel encoder, which one thread makes encoders of.
static void pe_goes_on(id pe, id sub)
{
	static char first_key;
	if (!objc_getAssociatedObject(pe, &first_key))
		objc_setAssociatedObject(pe, &first_key, @YES, OBJC_ASSOCIATION_RETAIN);
	else if (carry_carried(carry_device(sub)) & CARRY_PARALLEL)
		fence_carry(sub, kFenceParallel, "(a later one of a parallel encoder)");
}

// `enc` begins the rest of a Metal 4 pass that was suspended (simshim_mtl4.m): one pass with the encoder before it
__attribute__((visibility("hidden"))) void shim_pass_resumes(id enc)
{
	if (carry_carried(carry_device(enc)) & CARRY_PARALLEL) fence_carry(enc, kFenceParallel, "(a resumed pass)");
}

static id pe_sub(id self, SEL _cmd)
{
	id sub = orig_pe_sub(self, _cmd);
	MTLStages a, b;
	if (sub) pe_goes_on(self, sub);
	if (sub && pe_take(self, &a, &b)) [(id<MTLRenderCommandEncoder>)sub barrierAfterQueueStages:a beforeStages:b];
	return sub;
}

static void pe_end(id self, SEL _cmd)
{
	MTLStages a, b;
	if (pe_take(self, &a, &b)) {
		id<MTLRenderCommandEncoder> sub = orig_pe_sub(self, @selector(renderCommandEncoder));
		if (sub) pe_goes_on(self, sub);
		[sub barrierAfterQueueStages:a beforeStages:b];
		[sub endEncoding];
	}
	orig_pe_end(self, _cmd);
}

// ---------------------------------------------------------------------------------------------------------------
// A render encoder's memory barriers (VKMTL_CARRY_RENDER_BARRIER): the carrier fence's update with the scope and the
// render stages (5 bits each side), which metalhostd sends as the render barrier among the pass's commands
typedef void (*rbar_fn)(id, SEL, MTLBarrierScope, MTLRenderStages, MTLRenderStages);
typedef void (*rres_fn)(id, SEL, const id __unsafe_unretained*, NSUInteger, MTLRenderStages, MTLRenderStages);
static rbar_fn orig_rbar;
static rres_fn orig_rres;

static BOOL rbar_carry(id e, NSUInteger scope, MTLRenderStages a, MTLRenderStages b, const char* what)
{
	if (!(carry_carried(carry_device(e)) & CARRY_RENDER_BARRIER)) {
		static int said;
		if (!__atomic_exchange_n(&said, 1, __ATOMIC_RELAXED))
			carry_say("not carried: -[MTLRenderCommandEncoder %s]: this metalhostd does not carry render barriers, "
			          "and its deserializer drops them", what);
		return NO;
	}
	return fence_carry(e, kFenceRbar | (scope & 7) << 10 | (a & 0x1f) | (b & 0x1f) << 5, what);
}

static void re_bar(id self, SEL _cmd, MTLBarrierScope s, MTLRenderStages a, MTLRenderStages b)
{
	if (!rbar_carry(self, s, a, b, "memoryBarrierWithScope:afterStages:beforeStages:")) orig_rbar(self, _cmd, s, a, b);
}

static void re_bar_res(id self, SEL _cmd, const id __unsafe_unretained* r, NSUInteger n, MTLRenderStages a, MTLRenderStages b)
{
	// every scope its resources can be in (mtlvk's render barrier covers all of them)
	if (!rbar_carry(self, MTLBarrierScopeBuffers | MTLBarrierScopeTextures, a, b,
	                "memoryBarrierWithResources:count:afterStages:beforeStages:"))
		orig_rres(self, _cmd, r, n, a, b);
}

// ---------------------------------------------------------------------------------------------------------------
// A render encoder's vertex amplification (VKMTL_CARRY_AMPLIFY): each view mapping, then the count. A count above 2, which
// Apple GPUs do not have, goes as it is, and metalhostd fails the command buffer by name.
typedef void (*amp_fn)(id, SEL, NSUInteger, const MTLVertexAmplificationViewMapping*);
static amp_fn orig_amp;

static void re_amplify(id self, SEL _cmd, NSUInteger n, const MTLVertexAmplificationViewMapping* m)
{
	static const char what[] = "setVertexAmplificationCount:viewMappings:";
	if (!(carry_carried(carry_device(self)) & CARRY_AMPLIFY)) {
		static int said;
		if (n > 1 && !__atomic_exchange_n(&said, 1, __ATOMIC_RELAXED))
			carry_say("not carried: -[MTLRenderCommandEncoder %s]: this metalhostd does not carry it: one view is drawn", what);
		orig_amp(self, _cmd, n, m);
		return;
	}
	for (NSUInteger i = 0; m && i < n && i < 2; i++)
		if (!fence_carry(self, kFenceAmpmap | i << 17 | (NSUInteger)MIN(m[i].viewportArrayIndexOffset, 31u) << 12 |
		                       MIN(m[i].renderTargetArrayIndexOffset, 4095u), what)) return;
	fence_carry(self, kFenceAmplify | MIN(n, (NSUInteger)255) | (m ? 0x100 : 0), what);
}

// ---------------------------------------------------------------------------------------------------------------
// The device: Metal's pipeline descriptor validation refuses a layout of MTLBufferLayoutStrideDynamic unless
// -supportsDynamicAttributeStride says YES, which the simulator's device does not. It does once metalhostd carries the
// strides (every chip's mtlvk fetches them; one that cannot refuses the draw by name).
typedef id (*smp_fn)(id, SEL, MTLSamplerDescriptor*) __attribute__((ns_returns_retained));
static smp_fn orig_smp;

static id dev_sampler(id self, SEL _cmd, MTLSamplerDescriptor* d) __attribute__((ns_returns_retained));
static BOOL sampler_tagged(float f)
{
	uint32_t v;
	memcpy(&v, &f, 4);
	return (v & kSamplerMask) == kSamplerTag;
}

// A slot's `filled`: 0 free, kSlotClaimed while its values are written, then a number no other fill has
enum { kSlotClaimed = 1 };  // VKMTL_CARRY_SAMPLER_CLAIMED
static uint32_t sampler_fills;
static int sampler_slot(carry_sampler* slots)
{
	for (int i = 0; i < kSamplers; i++) {
		uint32_t none = 0;
		if (__atomic_compare_exchange_n(&slots[i].filled, &none, kSlotClaimed, 0, __ATOMIC_ACQ_REL, __ATOMIC_RELAXED)) return i;
	}
	return -1;
}

static id dev_sampler(id self, SEL _cmd, MTLSamplerDescriptor* d)
{
	if (![d respondsToSelector:@selector(lodBias)] || ![d respondsToSelector:@selector(reductionMode)] ||
	    (d.lodBias == 0 && d.reductionMode == MTLSamplerReductionModeWeightedAverage)) {
		if (!sampler_tagged(d.lodMaxClamp)) return orig_smp(self, _cmd, d);
		MTLSamplerDescriptor* c = [d copy];
		c.lodMaxClamp = FLT_MAX;  // the app's own value looks like a slot's: any other past every texture's levels
		return orig_smp(self, _cmd, c);
	}
	if (!(carry_carried(self) & CARRY_SAMPLER)) {
		static int said;
		if (!__atomic_exchange_n(&said, 1, __ATOMIC_RELAXED))
			carry_say("not carried: a sampler's lodBias and reductionMode: this metalhostd does not carry them");
		return orig_smp(self, _cmd, d);
	}
	carry_header* h = (carry_header*)[carry_buf contents];
	carry_sampler* slots = (carry_sampler*)((char*)h + kSamplerAt);
	int slot = sampler_slot(slots);
	// metalhostd frees a slot when it makes its sampler, and the client's sampler calls do not wait for that: none is
	// free where that many are on their way. A call that waits for its answer (the handshake's) has them all made.
	for (int tries = 0; slot < 0 && tries < 100; tries++) {
		id<MTLBuffer> b = [(id<MTLDevice>)self newBufferWithLength:16 options:MTLResourceStorageModeShared];
		(void)[b gpuAddress];
		slot = sampler_slot(slots);
	}
	if (slot < 0) {
		carry_say("refused: a sampler with a lodBias or reductionMode: metalhostd takes none");
		return nil;
	}
	carry_sampler* mine = slots + slot;
	mine->reductionMode = (uint32_t)d.reductionMode;
	mine->lodBias = d.lodBias;
	mine->lodMaxClamp = d.lodMaxClamp;
	uint32_t fill = (__atomic_add_fetch(&sampler_fills, 1, __ATOMIC_RELAXED) & 0x7fffffff) + kSlotClaimed + 1;
	__atomic_store_n(&mine->filled, fill, __ATOMIC_RELEASE);
	uint32_t bits = kSamplerTag | h->id << 7 | (uint32_t)slot;
	float tag;
	memcpy(&tag, &bits, 4);
	MTLSamplerDescriptor* c = [d copy];
	c.lodMaxClamp = tag;
	id s = orig_smp(self, _cmd, c);
	// no sampler: the slot is freed here, unless metalhostd has read it, and another thread may have it by now
	if (!s) __atomic_compare_exchange_n(&mine->filled, &fill, 0, 0, __ATOMIC_ACQ_REL, __ATOMIC_RELAXED);
	return s;
}

typedef BOOL (*bool_fn)(id, SEL);
static bool_fn orig_dyn_stride;

static BOOL dev_dyn_stride(id self, SEL _cmd)
{
	if (carry_carried(self) & CARRY_STRIDE) return YES;
	return orig_dyn_stride ? orig_dyn_stride(self, _cmd) : NO;
}

// -recommendedMaxWorkingSetSize: MTLSimDevice answers 0, which an engine that sizes its texture budget by it takes for
// no memory at all. The answer is mtlvk's (HELLO), and 0 as before where metalhostd does not send it.
typedef uint64_t (*u64_fn)(id, SEL);
static u64_fn orig_working_set;

static uint64_t dev_working_set(id self, SEL _cmd)
{
	uint64_t own = orig_working_set ? orig_working_set(self, _cmd) : 0;
	if (own) return own;
	return carry_carried(self) & CARRY_WORKING_SET ? carry_working_set : 0;
}

// -maxBufferLength: MTLSimDevice answers 256 MB whatever the host, and an app that splits or refuses its data by it loses
// what the GPU has. The answer is mtlvk's (HELLO); its own where metalhostd does not send one, or is being asked.
static u64_fn orig_max_buffer;

static uint64_t dev_max_buffer(id self, SEL _cmd)
{
	return carry_carried(self) & CARRY_MAX_BUFFER ? carry_max_buffer : orig_max_buffer(self, _cmd);
}

// What the GPU offers (VKMTL_OFFERS_*), for the feature queries simshim.c answers by it; 0 where nothing says. Metal asks
// them while it sets the device up, as it does -supportsDynamicAttributeStride above.
__attribute__((visibility("hidden"))) uint32_t shim_carry_offers(id dev)
{
	return carry_on && (carry_carried(dev) & CARRY_OFFERS) ? carry_gpu_offers : 0;
}

// ---------------------------------------------------------------------------------------------------------------
// Failures (VKMTL_CARRY_FAILURES)
//
// A command buffer completes here with its GPU times in mach ticks and an NSError of a domain and a code alone. The record
// with the same times (vkmtl_failtime.h) is this command buffer's; the error then has Metal's code, and its description says
// why. With errorOptions EncoderExecutionStatus Metal follows the encoders itself, by blits around them, and works out each
// one's state: completed, affected (begun, not ended) or pending. It never says which one is at fault. metalhostd does where
// it knows, and that one is Faulted.

// libsimshim links no Foundation: its classes are looked up at run time (every Metal client has it)
#define CLS(n) ((Class)objc_getClass(#n))

// Metal's names of its codes, as far as this stack gives them
static const char* failure_name(uint32_t code)
{
	switch (code) {
	case MTLCommandBufferErrorTimeout: return "Timeout";
	case MTLCommandBufferErrorOutOfMemory: return "Insufficient Memory";
	case MTLCommandBufferErrorInvalidResource: return "Invalid Resource";
	default: return "Internal Error";
	}
}

// the record of the command buffer that ran from `start` to `end`
static BOOL failure_find(uint64_t start, uint64_t end, carry_failure* f)
{
	if (!__atomic_load_n(&carry_asked, __ATOMIC_ACQUIRE) || !(carry_bits & CARRY_FAILURES)) return NO;
	if (!vkmtl_failtime_find((const char*)[carry_buf contents] + kFailureAt, kFailures, sizeof *f, start, end, f)) return NO;
	f->text[sizeof f->text - 1] = 0;
	return YES;
}

static NSError* failure_error(NSError* plain, const carry_failure* f)
{
	char text[600];
	snprintf(text, sizeof text, "%s%s%s%s", failure_name(f->code), f->text[0] ? " (isim: " : "", f->text, f->text[0] ? ")" : "");
	NSMutableDictionary* info = [CLS(NSMutableDictionary) dictionaryWithDictionary:[plain userInfo]];
	NSString* s = [CLS(NSString) stringWithUTF8String:text];
	if (s) [info setObject:s forKey:@"NSLocalizedDescription"];
	return [CLS(NSError) errorWithDomain:[plain domain] code:(NSInteger)f->code userInfo:info];
}

static char fault_key;      // NSData: which encoder of how many the command buffer's record says is at fault
static char own_fault_key;  // the same, for what this side refused (shim_carry_fault)
static void (*orig_done)(id, SEL, uint64_t, uint64_t, id);
static void cb_done(id self, SEL _cmd, uint64_t start, uint64_t end, NSError* error)
{
	carry_failure f;
	if (error && failure_find(start, end, &f)) {
		error = failure_error(error, &f) ?: error;
		uint32_t v[2] = { f.encoder, f.encoders };
		if (f.encoder != kNoEncoder)
			objc_setAssociatedObject(self, &fault_key, [NSData dataWithBytes:v length:sizeof v], OBJC_ASSOCIATION_RETAIN);
	}
	orig_done(self, _cmd, start, end, error);
}

static Class infos_class;  // the command buffer's class
static Ivar infos_ivar;    // the command buffer's list of MTLCommandBufferEncoderInfo, in the encoders' order
static void (*orig_infos)(id, SEL);
static void cb_infos(id self, SEL _cmd)
{
	orig_infos(self, _cmd);
	NSData* d = objc_getAssociatedObject(self, &fault_key) ?: objc_getAssociatedObject(self, &own_fault_key);
	NSArray* infos = d ? object_getIvar(self, infos_ivar) : nil;
	uint32_t v[2];
	if (!d) return;
	memcpy(v, [d bytes], sizeof v);
	uint32_t at = vkmtl_fault_pick(v[0], v[1], (uint32_t)[infos count]);
	if (at == VKMTL_FAULT_NONE) {
		carry_say("a failed command buffer: metalhostd counts %u encoders, Metal %lu: which one failed is not said", v[1], (unsigned long)[infos count]);
		return;
	}
	((void (*)(id, SEL, NSInteger))objc_msgSend)([infos objectAtIndex:at], @selector(setErrorState:), MTLCommandEncoderErrorStateFaulted);
}

// The encoder of `cb` that takes commands now is at fault for something this side alone sees (simshim_blit.m). Metal lists an
// encoder as it ends (-[_MTLCommandEncoder endEncoding] adds it, read in iOS 27.3), so the count is the open one's number.
__attribute__((visibility("hidden"))) void shim_carry_fault(id cb)
{
	if (!infos_ivar || ![cb isKindOfClass:infos_class] || objc_getAssociatedObject(cb, &own_fault_key)) return;
	uint32_t v[2] = { (uint32_t)[(NSArray*)object_getIvar(cb, infos_ivar) count], 0 };
	objc_setAssociatedObject(cb, &own_fault_key, [NSData dataWithBytes:v length:sizeof v], OBJC_ASSOCIATION_RETAIN);
}
// `cb` fails with another error than that: only its record may name an encoder now
__attribute__((visibility("hidden"))) void shim_carry_fault_forget(id cb)
{
	objc_setAssociatedObject(cb, &own_fault_key, nil, OBJC_ASSOCIATION_RETAIN);
}

// The records go to a process that asked: one that commits has, before its first command buffer can fail.
static void (*orig_commit)(id, SEL);
static void cb_commit(id self, SEL _cmd)
{
	carry_carried(carry_device(self));
	orig_commit(self, _cmd);
}

// ---------------------------------------------------------------------------------------------------------------

// `imp` for -[c sel], on c alone (a method c inherits gets an override); the IMP it had in *orig (apicov reads the
// class and selector of each call: tests/metal/coverage/apicov.py HELPERS)
static BOOL put(Class c, const char* sel, IMP imp, IMP* orig)
{
	Method m = class_getInstanceMethod(c, sel_registerName(sel));
	if (!m) {
		carry_say("no -[%s %s]: not carried", class_getName(c), sel);
		return NO;
	}
	if (orig) *orig = method_getImplementation(m);
	if (!class_addMethod(c, method_getName(m), imp, method_getTypeEncoding(m))) method_setImplementation(m, imp);
	return YES;
}

// Called for every image dyld adds, and again by shim_carry_load after each dlopen (simshim.c): MetalSerializer comes
// with MTLSimDriver, which Metal dlopens when the first device is made, and dyld calls a dlopen's add-image callbacks
// before the image's classes are registered.
static void carry_added(const struct mach_header* mh, intptr_t slide)
{
	static int done;
	(void)mh, (void)slide;
	if (__atomic_load_n(&done, __ATOMIC_ACQUIRE)) return;
	Class rc = objc_getClass("MTLSerializerRenderCommandEncoder"), cc = objc_getClass("MTLSerializerComputeCommandEncoder");
	Class dc = objc_getClass("MTLSimDevice");
	if (!rc || !cc || !dc) return;
	if (__atomic_exchange_n(&done, 1, __ATOMIC_ACQ_REL)) return;

	put(rc, "setVertexBuffer:offset:attributeStride:atIndex:", (IMP)rv_buffer, NULL);
	put(rc, "setVertexBufferOffset:attributeStride:atIndex:", (IMP)rv_offset, NULL);
	put(rc, "setVertexBytes:length:attributeStride:atIndex:", (IMP)rv_bytes, NULL);
	put(rc, "setVertexBuffers:offsets:attributeStrides:withRange:", (IMP)rv_buffers, NULL);
	put(cc, "setBuffer:offset:attributeStride:atIndex:", (IMP)cs_buffer, NULL);
	put(cc, "setBufferOffset:attributeStride:atIndex:", (IMP)cs_offset, NULL);
	put(cc, "setBytes:length:attributeStride:atIndex:", (IMP)cs_bytes, NULL);
	put(cc, "setBuffers:offsets:attributeStrides:withRange:", (IMP)cs_buffers, NULL);
	put(cc, "initWithCommandBuffer:descriptor:serializer:", (IMP)ce_init, (IMP*)&orig_ce_init);
	put(dc, "newSamplerStateWithDescriptor:", (IMP)dev_sampler, (IMP*)&orig_smp);
	put(dc, "supportsDynamicAttributeStride", (IMP)dev_dyn_stride, (IMP*)&orig_dyn_stride);
	put(dc, "recommendedMaxWorkingSetSize", (IMP)dev_working_set, (IMP*)&orig_working_set);
	put(dc, "maxBufferLength", (IMP)dev_max_buffer, (IMP*)&orig_max_buffer);

	put(rc, "barrierAfterQueueStages:beforeStages:", (IMP)re_qbar, NULL);
	put(rc, "memoryBarrierWithScope:afterStages:beforeStages:", (IMP)re_bar, (IMP*)&orig_rbar);
	put(rc, "memoryBarrierWithResources:count:afterStages:beforeStages:", (IMP)re_bar_res, (IMP*)&orig_rres);
	put(rc, "setVertexAmplificationCount:viewMappings:", (IMP)re_amplify, (IMP*)&orig_amp);
	put(cc, "barrierAfterQueueStages:beforeStages:", (IMP)ce_qbar, NULL);
	Class cb = objc_getClass("MTLSimCommandBuffer"), info = objc_getClass("_MTLCommandBufferEncoderInfo");
	if (cb && put(cb, "didCompleteWithStartTime:endTime:error:", (IMP)cb_done, (IMP*)&orig_done)) {
		put(cb, "commit", (IMP)cb_commit, (IMP*)&orig_commit);
		infos_class = cb;
		infos_ivar = class_getInstanceVariable(cb, "_encoderInfos");
		if (infos_ivar && info && class_getInstanceMethod(info, @selector(setErrorState:)))
			put(cb, "processEncoderInfos", (IMP)cb_infos, (IMP*)&orig_infos);
		else
			carry_say("no encoder infos to mark: which encoder of a command buffer failed is not said");
	}
	Class bc = objc_getClass("MTLSerializerBlitCommandEncoder"), pc = objc_getClass("MTLSerializerParallelRenderCommandEncoder");
	if (bc) put(bc, "barrierAfterQueueStages:beforeStages:", (IMP)be_qbar, NULL);
	// the parallel encoder has no barrierAfterQueueStages:beforeStages: of its own or inherited
	if (pc && put(pc, "renderCommandEncoder", (IMP)pe_sub, (IMP*)&orig_pe_sub) &&
	    put(pc, "endEncoding", (IMP)pe_end, (IMP*)&orig_pe_end))
		class_addMethod(pc, @selector(barrierAfterQueueStages:beforeStages:), (IMP)pe_qbar, "v32@0:8Q16Q24");
}

// whether this process installs the carry (simshim.c shim_hooks_report)
__attribute__((visibility("hidden"))) _Bool shim_carry_on(void)
{
	return carry_on;
}

// after each dlopen (simshim.c shim_metal_dlopen): MetalSerializer's classes are registered by then
__attribute__((visibility("hidden"))) void shim_carry_load(void)
{
	if (carry_on) carry_added(NULL, 0);
}

__attribute__((constructor)) static void shim_carry_setup(void)
{
	const char* e = getenv("X86SIM_CARRY");
	if (e && strcmp(e, "0") == 0) return;
	carry_on = 1;
	_dyld_register_func_for_add_image(carry_added);
}
