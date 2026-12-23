// x86Sim: Metal 4 (MTL4) for simulator clients: command queues, allocators, command buffers, the unified compute
// encoder, the render encoder, argument tables, barriers, the MTL4Compiler and the Swift overlay's synchronous calls.
//
// The simulator runtime (iOS 27.3) has no Metal 4: Metal.framework has no MTL4 classes, MTLSimDevice none of the
// MTL4 methods, libswiftMetal none of the MTL4 overlay, and MTLSimDriver / MetalSerializer carry only Metal 3
// commands to metalhostd (tests/metal/native/mtl4.md). The descriptor classes are simshim_mtl4_types.m; the app's
// imports of them bind to libsimshim through the install-time flat lookup (tools/launcher devapp.rs).
//
// Here every MTL4 object lives in the client and turns into the Metal 3 calls the simulator already carries, on the
// same native GPU path (metalhostd -> VKMTL -> mtlvk -> the Apple-compiled shaders):
// - an MTL4CommandBuffer records its encoders' commands; MTL4CommandQueue commit replays every command buffer of the
//   commit, in order, into one Metal 3 command buffer of the queue's own Metal 3 queue, with the queue's and the
//   command buffers' residency sets (simshim_residency.c) used on it;
// - MTL4ArgumentTable bindings are taken at each dispatch / draw (as Metal 4 does) and become setBuffer / setTexture
//   / setSamplerState for the stages the table is set on: an address is the buffer whose gpuAddress range holds it
//   (plus the offset), a resource ID the texture or sampler that answered it (every gpuAddress / gpuResourceID a
//   client reads is recorded);
// - barriers and fences: an MTL4 compute encoder's dispatches go to a concurrent Metal 3 compute encoder, as MTL4 runs
//   them, and Metal 3 orders encoders and command buffers; so a barrier between the dispatches of one encoder or the
//   draws of one render pass becomes a Metal 3 memory barrier there, and the rest need nothing (rp_barrier);
// - sparse resources (Metal 3 sparse heaps and the resource state encoder, Metal 4 placement sparse textures and
//   buffers and the queue's mapping updates) go to metalhostd and mtlvk where its mtlvk offers them ("Sparse
//   resources" below);
// - the MTL4Compiler builds Metal 3 pipeline descriptors (compute, render, mesh render, tile render) from function
//   descriptors (library, specialized; static linking) and the Apple compiler builds them as for any Metal 3
//   pipeline; a render or mesh render pipeline gets the depth and stencil formats of the pass it is used in (Metal 4
//   pipelines have none), built once per format pair.
// - an MTL4CounterHeap of timestamps is a Shared buffer the GPU writes its timestamps into (counter heaps, below).
// What cannot be carried yet is refused, never dropped: methods returning objects answer nil and an NSError; a
// command that cannot be carried marks its command buffer, whose commit then runs none of its work and reports the
// error to the commit's feedback handlers (and stderr). X86SIM_METAL4=0 turns Metal 4 off (the runtime's own nil /
// NO); X86SIM_METAL4=log also prints each commit.
#if __has_include(<Metal/MTL4CommandQueue.h>)
#import <Metal/Metal.h>
#include <dispatch/dispatch.h>
#include <dlfcn.h>
#include <errno.h>
#include <mach-o/dyld.h>
#include <objc/message.h>
#include <objc/runtime.h>
#include <pthread.h>
#include <stdarg.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include "vkmtl_sparse_carrier.h"  // host/metalhostd (the build puts it beside this file)
#include "vkmtl_sparse_shim.h"

#include "simshim_mtl4_archive.h"
#include "simshim_reflect.h"

#pragma clang diagnostic ignored "-Wprotocol"
#pragma clang diagnostic ignored "-Wunguarded-availability"
#pragma clang diagnostic ignored "-Wunguarded-availability-new"
#pragma clang diagnostic ignored "-Wobjc-property-implementation"
#pragma clang diagnostic ignored "-Wincomplete-implementation"
#pragma clang diagnostic ignored "-Wdeprecated-declarations"

// libsimshim links no Foundation: Foundation's classes are looked up at run time (every Metal client has it)
#define CLS(n) ((Class)objc_getClass(#n))

static int m4_on, m4_log;
static const NSUInteger kStrideStatic = (NSUInteger)-1;  // MTLAttributeStrideStatic

bool shim_rid_install(void);  // simshim.c: textures' and sampler states' real resource IDs

static void m4_say(const char* fmt, ...) __attribute__((format(printf, 1, 2)));
static void m4_say(const char* fmt, ...)
{
	va_list ap;
	va_start(ap, fmt);
	fputs("simshim mtl4: ", stderr);
	vfprintf(stderr, fmt, ap);
	fputc('\n', stderr);
	va_end(ap);
}

static NSString* m4_str(const char* fmt, ...) __attribute__((format(printf, 1, 2)));
static NSString* m4_str(const char* fmt, ...)
{
	char buf[1024];
	va_list ap;
	va_start(ap, fmt);
	vsnprintf(buf, sizeof buf, fmt, ap);
	va_end(ap);
	return (__bridge_transfer NSString*)CFStringCreateWithCString(NULL, buf, kCFStringEncodingUTF8);
}

static NSError* m4_error(NSInteger code, NSString* what)
{
	NSString* domain = @"MTL4CommandQueueErrorDomain";
	id info = [CLS(NSDictionary) dictionaryWithObject:what forKey:@"NSLocalizedDescription"];
	return [CLS(NSError) errorWithDomain:domain code:code userInfo:info];
}

// The error of a commit's feedback, from that of the MTLCommandBuffer that ran it: Metal 4 has a domain and codes of its
// own (MTL4CommandQueueError)
static NSError* m4_commit_error(NSError* e)
{
	if (!e) return nil;
	NSInteger code = 6;  // Internal
	switch ([e code]) {
	case MTLCommandBufferErrorTimeout: code = 1; break;
	case MTLCommandBufferErrorNotPermitted: code = 2; break;
	case MTLCommandBufferErrorOutOfMemory: code = 3; break;
	case MTLCommandBufferErrorAccessRevoked: code = 5; break;
	}
	NSMutableDictionary* info = [CLS(NSMutableDictionary) dictionaryWithDictionary:[e userInfo]];
	[info setObject:e forKey:@"NSUnderlyingError"];
	return [CLS(NSError) errorWithDomain:@"MTL4CommandQueueErrorDomain" code:code userInfo:info];
}

// A refusal of a call that returns an object: nil, the error, and a line on stderr
static id m4_refuse(NSError** error, NSString* what)
{
	m4_say("refused: %s", [what UTF8String]);
	if (error) *error = m4_error(2 /* MTL4CommandQueueErrorNotPermitted */, m4_str("x86Sim Metal 4: %s", [what UTF8String]));
	return nil;
}

static NSMutableArray* m4_array(void)
{
	return (__bridge_transfer NSMutableArray*)CFArrayCreateMutable(NULL, 0, &kCFTypeArrayCallBacks);
}

static NSMutableDictionary* m4_dict(void)
{
	return (__bridge_transfer NSMutableDictionary*)CFDictionaryCreateMutable(NULL, 0, &kCFTypeDictionaryKeyCallBacks,
	                                                                          &kCFTypeDictionaryValueCallBacks);
}

static id m4_num(uint64_t v)
{
	return (__bridge_transfer id)CFNumberCreate(NULL, kCFNumberSInt64Type, &v);
}

// ---------------------------------------------------------------------------------------------------------------
// What the client's addresses and resource IDs name: every gpuAddress (buffers) and gpuResourceID (textures,
// samplers) a client reads is recorded with a weak reference, so an argument table's value finds its object again.

// libobjc's weak references (objc-internal.h), on slots that never move
extern void* objc_initWeak(void** location, void* val);
extern void* objc_loadWeakRetained(void** location);
extern void objc_destroyWeak(void** location);

typedef struct {
	uint64_t addr, len;
	void* weak_slot;
} reg_entry;

typedef struct {
	pthread_mutex_t mu;
	reg_entry** v;  // sorted by addr
	size_t n, cap;
} registry;

static registry reg_buf = {PTHREAD_MUTEX_INITIALIZER, NULL, 0, 0};
static registry reg_tex = {PTHREAD_MUTEX_INITIALIZER, NULL, 0, 0};
static registry reg_smp = {PTHREAD_MUTEX_INITIALIZER, NULL, 0, 0};

static size_t reg_upper(registry* r, uint64_t a)  // first index with addr > a
{
	size_t lo = 0, hi = r->n;
	while (lo < hi) {
		size_t m = (lo + hi) / 2;
		if (r->v[m]->addr <= a) lo = m + 1;
		else hi = m;
	}
	return lo;
}

static void reg_drop(registry* r, size_t i)
{
	objc_destroyWeak(&r->v[i]->weak_slot);
	free(r->v[i]);
	memmove(&r->v[i], &r->v[i + 1], (r->n - i - 1) * sizeof r->v[0]);
	r->n--;
}

static void reg_put(registry* r, uint64_t addr, uint64_t len, id obj)
{
	if (!obj || !addr) return;
	pthread_mutex_lock(&r->mu);
	size_t i = reg_upper(r, addr);
	// the same object at the same place: nothing to do; a dead entry at the same place: replace it
	for (size_t j = i; j > 0 && r->v[j - 1]->addr == addr; j--) {
		id o = (__bridge_transfer id)objc_loadWeakRetained(&r->v[j - 1]->weak_slot);
		if (o == obj) {
			r->v[j - 1]->len = len;
			pthread_mutex_unlock(&r->mu);
			return;
		}
		if (!o) {
			reg_drop(r, j - 1);
			i--;
		}
	}
	if (r->n == r->cap) {
		r->cap = r->cap ? r->cap * 2 : 256;
		r->v = realloc(r->v, r->cap * sizeof r->v[0]);
	}
	reg_entry* e = calloc(1, sizeof *e);
	e->addr = addr;
	e->len = len ? len : 1;
	objc_initWeak(&e->weak_slot, (__bridge void*)obj);
	memmove(&r->v[i + 1], &r->v[i], (r->n - i) * sizeof r->v[0]);
	r->v[i] = e;
	r->n++;
	pthread_mutex_unlock(&r->mu);
}

// The live object whose [addr, addr + len) holds a (the most recently recorded one if several alias it)
static id reg_find(registry* r, uint64_t a, uint64_t* base)
{
	id found = nil;
	pthread_mutex_lock(&r->mu);
	size_t i = reg_upper(r, a);
	for (size_t k = 0; i > 0 && k < 64; k++) {
		reg_entry* e = r->v[i - 1];
		if (a - e->addr < e->len) {
			id o = (__bridge_transfer id)objc_loadWeakRetained(&e->weak_slot);
			if (o) {
				found = o;
				if (base) *base = e->addr;
				break;
			}
			reg_drop(r, i - 1);
		}
		i--;
	}
	pthread_mutex_unlock(&r->mu);
	return found;
}

static uint64_t (*orig_buf_addr)(id, SEL);
static MTLResourceID (*orig_tex_rid)(id, SEL);
_Bool shim_names_texture_ids(void);  // simshim.c: a user app, whose Metal 4 tables resolve texture IDs
static MTLResourceID (*orig_smp_rid)(id, SEL);

static uint64_t hk_buf_addr(id self, SEL _cmd)
{
	uint64_t a = orig_buf_addr(self, _cmd);
	reg_put(&reg_buf, a, [(id<MTLBuffer>)self length], self);
	return a;
}

// MTLSimDriver answers 0 for every texture's gpuResourceID: an argument table's
// setTexture: would name no texture and the replay would bind none. simshim.c's shim_rid_install (called before these
// hooks go in) makes a texture's and a sampler state's answer their uniqueIdentifier, the ID mtlvk gave the host object
// (never 0, and no two live objects share one), which tier 2 argument buffers carry to the GPU too (simshim.c, "GPU
// families and limits"). Where that hook is not in, a texture still answers its uniqueIdentifier here, under the same
// test (shim_names_texture_ids: a user app). In Apple's client processes MTLSimDriver's 0 stands on every path, as their
// renderers expect, and a 0 ID is not registered.
static MTLResourceID hk_tex_rid(id self, SEL _cmd)
{
	MTLResourceID r = orig_tex_rid(self, _cmd);
	if (!r._impl && shim_names_texture_ids())
		r._impl = ((uint64_t(*)(id, SEL))objc_msgSend)(self, sel_registerName("uniqueIdentifier"));
	if (r._impl) reg_put(&reg_tex, r._impl, 1, self);
	return r;
}

static MTLResourceID hk_smp_rid(id self, SEL _cmd)
{
	MTLResourceID r = orig_smp_rid(self, _cmd);
	reg_put(&reg_smp, r._impl, 1, self);
	return r;
}

// ---------------------------------------------------------------------------------------------------------------
// Common base: an MTL4 method the class does not carry is refused loudly (zero / nil result), never a crash.

@interface X86SimMTL4Object : NSObject
- (void)x86sim_refusedSelector:(SEL)sel;
@end

@implementation X86SimMTL4Object
+ (NSArray*)x86sim_protocols
{
	return nil;
}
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
	SEL sel = [inv selector];
	[self x86sim_refusedSelector:sel];
	NSUInteger len = [[inv methodSignature] methodReturnLength];
	if (len) {
		void* z = calloc(1, len);
		[inv setReturnValue:z];
		free(z);
	}
}
- (void)x86sim_refusedSelector:(SEL)sel
{
	m4_say("refused: -[%s %s] is not carried", class_getName([self class]), sel_getName(sel));
}
@end

// ---------------------------------------------------------------------------------------------------------------
// Argument tables and the snapshots draws and dispatches take of them

enum { SLOT_NONE = 0, SLOT_ADDR = 1, SLOT_RESOURCE = 2 };

@interface X86SimMTL4TableSnap : NSObject {
@public
	uint32_t nb, nt, ns;
	uint8_t* kind;
	uint64_t *addr, *stride, *tex, *smp;
}
@end

@implementation X86SimMTL4TableSnap
- (void)dealloc
{
	free(kind);
	free(addr);
	free(stride);
	free(tex);
	free(smp);
}
@end

@interface X86SimMTL4ArgumentTable : X86SimMTL4Object <MTL4ArgumentTable> {
@public
	id<MTLDevice> _device;
	NSString* _label;
	BOOL _strides;
	uint32_t nb, nt, ns;
	uint8_t* kind;
	uint64_t *addr, *stride, *tex, *smp;
	uint64_t version, snapVersion;
	X86SimMTL4TableSnap* snap;
	pthread_mutex_t mu;
}
- (X86SimMTL4TableSnap*)x86sim_snapshot;
@end

@implementation X86SimMTL4ArgumentTable
- (instancetype)initWithDevice:(id<MTLDevice>)dev descriptor:(MTL4ArgumentTableDescriptor*)d
{
	if (!(self = [super init])) return nil;
	_device = dev;
	_label = [[d label] copy];
	_strides = [d supportAttributeStrides];
	nb = (uint32_t)[d maxBufferBindCount];
	nt = (uint32_t)[d maxTextureBindCount];
	ns = (uint32_t)[d maxSamplerStateBindCount];
	kind = calloc(nb + 1, 1);
	addr = calloc(nb + 1, 8);
	stride = calloc(nb + 1, 8);
	tex = calloc(nt + 1, 8);
	smp = calloc(ns + 1, 8);
	for (uint32_t i = 0; i < nb; i++) stride[i] = kStrideStatic;
	pthread_mutex_init(&mu, NULL);
	version = 1;
	return self;
}
- (void)dealloc
{
	free(kind);
	free(addr);
	free(stride);
	free(tex);
	free(smp);
	pthread_mutex_destroy(&mu);
}
- (id<MTLDevice>)device { return _device; }
- (NSString*)label { return _label; }
static void tbl_bad(X86SimMTL4ArgumentTable* t, const char* what, NSUInteger i, uint32_t n)
{
	m4_say("refused: MTL4ArgumentTable %s index %lu is past the table's %u bindings", what, (unsigned long)i, n);
}
- (void)setAddress:(MTLGPUAddress)a atIndex:(NSUInteger)i
{
	[self setAddress:a attributeStride:kStrideStatic atIndex:i];
}
- (void)setAddress:(MTLGPUAddress)a attributeStride:(NSUInteger)s atIndex:(NSUInteger)i
{
	if (i >= nb) return tbl_bad(self, "buffer", i, nb);
	pthread_mutex_lock(&mu);
	kind[i] = SLOT_ADDR;
	addr[i] = a;
	stride[i] = s;
	version++;
	pthread_mutex_unlock(&mu);
}
- (void)setResource:(MTLResourceID)r atBufferIndex:(NSUInteger)i
{
	if (i >= nb) return tbl_bad(self, "resource", i, nb);
	pthread_mutex_lock(&mu);
	kind[i] = r._impl ? SLOT_RESOURCE : SLOT_NONE;
	addr[i] = r._impl;
	stride[i] = kStrideStatic;
	version++;
	pthread_mutex_unlock(&mu);
}
- (void)setTexture:(MTLResourceID)r atIndex:(NSUInteger)i
{
	if (i >= nt) return tbl_bad(self, "texture", i, nt);
	pthread_mutex_lock(&mu);
	tex[i] = r._impl;
	version++;
	pthread_mutex_unlock(&mu);
}
- (void)setSamplerState:(MTLResourceID)r atIndex:(NSUInteger)i
{
	if (i >= ns) return tbl_bad(self, "sampler", i, ns);
	pthread_mutex_lock(&mu);
	smp[i] = r._impl;
	version++;
	pthread_mutex_unlock(&mu);
}
- (X86SimMTL4TableSnap*)x86sim_snapshot
{
	pthread_mutex_lock(&mu);
	if (!snap || snapVersion != version) {
		X86SimMTL4TableSnap* s = [X86SimMTL4TableSnap new];
		s->nb = nb, s->nt = nt, s->ns = ns;
		s->kind = malloc(nb + 1), memcpy(s->kind, kind, nb);
		s->addr = malloc((nb + 1) * 8), memcpy(s->addr, addr, nb * 8);
		s->stride = malloc((nb + 1) * 8), memcpy(s->stride, stride, nb * 8);
		s->tex = malloc((nt + 1) * 8), memcpy(s->tex, tex, nt * 8);
		s->smp = malloc((ns + 1) * 8), memcpy(s->smp, smp, ns * 8);
		snap = s;
		snapVersion = version;
	}
	X86SimMTL4TableSnap* s = snap;
	pthread_mutex_unlock(&mu);
	return s;
}
@end

// ---------------------------------------------------------------------------------------------------------------
// Replay: a commit's command buffers become one Metal 3 command buffer

enum { ENC_NONE = 0, ENC_COMPUTE, ENC_BLIT, ENC_RENDER };
enum { ST_VERTEX = 0, ST_FRAGMENT, ST_TILE, ST_OBJECT, ST_MESH, ST_COUNT };

static const void* k_rp_desc = &k_rp_desc;      // a Metal 4 render pipeline's Metal 3 descriptor
static const void* k_rp_variants = &k_rp_variants;  // its builds for other depth / stencil formats

@interface X86SimMTL4Replay : NSObject {
@public
	id<MTLDevice> dev;
	id<MTLCommandBuffer> cb;
	id enc;
	int kind;
	// the MTL4 compute encoder's state (kept across its Metal 3 compute / blit encoders)
	id<MTLComputePipelineState> cpipe;
	BOOL cpipeApplied;
	X86SimMTL4TableSnap* capplied;
	NSUInteger tgmem[32];
	uint32_t tgmemSet;
	NSUInteger ibw, ibh;
	// the render encoder's
	MTLRenderPassDescriptor* pass;
	id<MTLRenderPipelineState> rpipe;
	X86SimMTL4TableSnap* rapplied[ST_COUNT];
	BOOL rdrew;        // the render encoder drew since it began or since its last barrier
	BOOL cdispatched;  // the compute encoder dispatched since it began or since its last barrier
	NSString* err;
}
@end

@implementation X86SimMTL4Replay
@end

static void rp_fail(X86SimMTL4Replay* r, NSString* why)
{
	if (!r->err) r->err = why;
}

static void rp_end(X86SimMTL4Replay* r)
{
	if (r->enc) [r->enc endEncoding];
	r->enc = nil;
	r->kind = ENC_NONE;
}

static id<MTLComputeCommandEncoder> rp_compute(X86SimMTL4Replay* r)
{
	if (r->kind != ENC_COMPUTE) {
		rp_end(r);
		// concurrent, as an MTL4 compute encoder's dispatches are: its barriers order them (rp_barrier). A serial
		// encoder ordered every dispatch after the last one that wrote the same buffer, even a disjoint range of it
		// (modern_mtl4_replay_cost).
		r->enc = [r->cb computeCommandEncoderWithDispatchType:MTLDispatchTypeConcurrent];
		r->kind = ENC_COMPUTE;
		r->cdispatched = NO;
		r->cpipeApplied = NO;
		r->capplied = nil;
		if (!r->enc) rp_fail(r, @"the Metal 3 command buffer made no compute encoder");
	}
	id<MTLComputeCommandEncoder> e = r->enc;
	if (!r->cpipeApplied && r->cpipe) {
		[e setComputePipelineState:r->cpipe];
		for (uint32_t i = 0; i < 32; i++)
			if (r->tgmemSet & (1u << i)) [e setThreadgroupMemoryLength:r->tgmem[i] atIndex:i];
		if (r->ibw) [e setImageblockWidth:r->ibw height:r->ibh];
		r->cpipeApplied = YES;
	}
	return e;
}

// The render stages among `s` (MTLStages), 0 where it names none.
static MTLRenderStages render_stages(MTLStages s)
{
	MTLRenderStages r = 0;
	if (s & MTLStageVertex) r |= MTLRenderStageVertex;
	if (s & MTLStageFragment) r |= MTLRenderStageFragment;
	if (s & MTLStageTile) r |= MTLRenderStageTile;
	if (s & MTLStageObject) r |= MTLRenderStageObject;
	if (s & MTLStageMesh) r |= MTLRenderStageMesh;
	return r;
}

// An MTL4 barrier (encoder or queue) where the replay is. Encoders replay in order and Metal 3 orders them (an
// encoder that wrote owes the next one a barrier, a concurrent compute encoder begins after what came before, a blit
// records its own, a render pass begins after what it depends on), so only a barrier inside an encoder needs a
// command: after a dispatch, one from dispatch to dispatch becomes memoryBarrierWithScope: on the concurrent compute
// encoder; after a draw, one from render stages to render stages becomes memoryBarrierWithScope:afterStages:
// beforeStages: on the Metal 3 render encoder (mtlvk ends the rendering, records one barrier and begins it again,
// loading what it stored; on a tiler a later draw's vertex stage otherwise runs before an earlier draw's fragments).
static void rp_barrier(X86SimMTL4Replay* r, MTLStages after, MTLStages before)
{
	if (!r->err && r->kind == ENC_COMPUTE && r->enc && r->cdispatched && (after & MTLStageDispatch) &&
	    (before & MTLStageDispatch)) {
		r->cdispatched = NO;
		[(id<MTLComputeCommandEncoder>)r->enc memoryBarrierWithScope:MTLBarrierScopeBuffers | MTLBarrierScopeTextures];
		return;
	}
	if (r->err || r->kind != ENC_RENDER || !r->enc || !r->rdrew) return;
	MTLRenderStages a = render_stages(after), b = render_stages(before);
	if (!a || !b) return;
	r->rdrew = NO;
	// (iOS has no MTLBarrierScopeRenderTargets; mtlvk's barrier covers every scope)
	[(id<MTLRenderCommandEncoder>)r->enc memoryBarrierWithScope:MTLBarrierScopeBuffers | MTLBarrierScopeTextures
	                                               afterStages:a
	                                              beforeStages:b];
}

static id<MTLBlitCommandEncoder> rp_blit(X86SimMTL4Replay* r)
{
	if (r->kind != ENC_BLIT) {
		rp_end(r);
		r->enc = [r->cb blitCommandEncoder];
		r->kind = ENC_BLIT;
		if (!r->enc) rp_fail(r, @"the Metal 3 command buffer made no blit encoder");
	}
	return r->enc;
}

static id<MTLBuffer> rp_buffer(X86SimMTL4Replay* r, uint64_t a, NSUInteger* off, const char* what)
{
	uint64_t base = 0;
	id<MTLBuffer> b = reg_find(&reg_buf, a, &base);
	if (!b) {
		rp_fail(r, m4_str("%s: GPU address 0x%llx is in no live MTLBuffer the client took a gpuAddress of", what,
		                  (unsigned long long)a));
		return nil;
	}
	*off = (NSUInteger)(a - base);
	return b;
}

static id rp_object(X86SimMTL4Replay* r, registry* reg, uint64_t id_, const char* what)
{
	id o = reg_find(reg, id_, NULL);
	if (!o) rp_fail(r, m4_str("%s: resource ID 0x%llx names no live object the client took a gpuResourceID of", what,
	                          (unsigned long long)id_));
	return o;
}

// Why setResource:atBufferIndex: binds nothing here. A buffer slot takes an acceleration structure, an intersection or
// visible function table or an indirect command buffer by resource ID, and the simulator's client makes none of them:
// MTLSimDevice inherits -[_MTLDevice newAccelerationStructureWithSize:], which raises doesNotRecognizeSelector (and
// supportsRaytracing answers NO), its newIntersectionFunctionTableWithDescriptor: and newVisibleFunctionTableWithDescriptor:
// answer nil, and newIndirectCommandBufferWithDescriptor:maxCommandCount:options: reports a failure and answers nil;
// MetalSerializer's encoders stop on setAccelerationStructure:, set*FunctionTable: and executeCommandsInBuffer:
// (tests/metal/native/mtl4.md "Resource IDs in buffer slots"). So the ID names one of the client's textures or
// samplers, or nothing it made.
static const char* rp_resource_why(uint64_t id_)
{
	if (reg_find(&reg_tex, id_, NULL)) return "the ID is a texture's (gpuResourceID), which a buffer slot does not take";
	if (reg_find(&reg_smp, id_, NULL)) return "the ID is a sampler state's (gpuResourceID), which a buffer slot does not take";
	return "the ID is no visible function table's of this process (simshim_link.m), and the simulator's client makes no "
	       "acceleration structure, intersection function table or indirect command buffer (MTLSimDevice has none, "
	       "MetalSerializer carries no binding of one), so no other resource ID it answers can name one";
}

// The stage's Metal 3 setters
typedef struct {
	SEL buf, tex, smp;
} stage_sels;

static stage_sels stage_sel[ST_COUNT];
static stage_sels compute_sel;
id x86sim_link_table_for_resource_id(uint64_t rid);  // simshim_link.m

static BOOL rp_bind(X86SimMTL4Replay* r, id e, stage_sels s, X86SimMTL4TableSnap* t, int stage)
{
	for (uint32_t i = 0; i < t->nb; i++) {
		if (t->kind[i] == SLOT_NONE) continue;
		if (t->kind[i] == SLOT_RESOURCE) {
			// a visible function table (simshim_link.m): the Metal 3 encoder's own binding of it
			id vft = x86sim_link_table_for_resource_id(t->addr[i]);
			if (vft && (stage < 0 || stage == ST_FRAGMENT)) {
				SEL sel = stage < 0 ? @selector(setVisibleFunctionTable:atBufferIndex:)
				                    : @selector(setFragmentVisibleFunctionTable:atBufferIndex:);
				((void (*)(id, SEL, id, NSUInteger))objc_msgSend)(e, sel, vft, i);
				continue;
			}
			rp_fail(r, m4_str("MTL4ArgumentTable setResource:0x%llx atBufferIndex:%u: %s", (unsigned long long)t->addr[i], i,
			                  rp_resource_why(t->addr[i])));
			return NO;
		}
		NSUInteger off = 0;
		id<MTLBuffer> b = rp_buffer(r, t->addr[i], &off, "MTL4ArgumentTable setAddress");
		if (!b) return NO;
		// setAddress:attributeStride: is the stride a layout of MTLBufferLayoutStrideDynamic fetches at (vertex stage_in,
		// compute stage_in): Metal 3.1's attributeStride binds carry it (wire C_RE_* / C_CS_*_STRIDE)
		if (t->stride[i] != kStrideStatic && (stage == ST_VERTEX || stage < 0)) {
			SEL sel = stage < 0 ? @selector(setBuffer:offset:attributeStride:atIndex:)
			                    : @selector(setVertexBuffer:offset:attributeStride:atIndex:);
			((void (*)(id, SEL, id, NSUInteger, NSUInteger, NSUInteger))objc_msgSend)(e, sel, b, off, t->stride[i], i);
			continue;
		}
		((void (*)(id, SEL, id, NSUInteger, NSUInteger))objc_msgSend)(e, s.buf, b, off, i);
	}
	for (uint32_t i = 0; i < t->nt; i++) {
		if (!t->tex[i]) continue;
		id x = rp_object(r, &reg_tex, t->tex[i], "MTL4ArgumentTable setTexture");
		if (!x) return NO;
		((void (*)(id, SEL, id, NSUInteger))objc_msgSend)(e, s.tex, x, i);
	}
	for (uint32_t i = 0; i < t->ns; i++) {
		if (!t->smp[i]) continue;
		id x = rp_object(r, &reg_smp, t->smp[i], "MTL4ArgumentTable setSamplerState");
		if (!x) return NO;
		((void (*)(id, SEL, id, NSUInteger))objc_msgSend)(e, s.smp, x, i);
	}
	return YES;
}

// The compute encoder ready for a dispatch with these bindings
static id<MTLComputeCommandEncoder> rp_dispatch(X86SimMTL4Replay* r, X86SimMTL4TableSnap* t)
{
	if (r->err) return nil;
	if (!r->cpipe) {
		rp_fail(r, @"MTL4ComputeCommandEncoder dispatch without a compute pipeline");
		return nil;
	}
	id<MTLComputeCommandEncoder> e = rp_compute(r);
	if (!e) return nil;
	if (t && t != r->capplied) {
		if (!rp_bind(r, e, compute_sel, t, -1)) return nil;
		r->capplied = t;
	}
	r->cdispatched = YES;
	return e;
}

// The options of a Metal 3 pipeline that make the reflection an MTL4 pipeline descriptor asks for
static MTLPipelineOption m4_reflection(MTL4PipelineDescriptor* d)
{
	return (MTLPipelineOption)([[d options] shaderReflection] & SHIM_REFLECTION_OPTIONS);
}

// A Metal 3 render or mesh render pipeline descriptor (k_rp_desc) built; its state keeps the reflection `o` asks for
static id<MTLRenderPipelineState> rp_build(id<MTLDevice> dev, id d, MTLPipelineOption o, NSError** e)
{
	Class mesh = CLS(MTLMeshRenderPipelineDescriptor);
	MTLRenderPipelineReflection* __autoreleasing refl = nil;
	id<MTLRenderPipelineState> p;
	if (mesh && [d isKindOfClass:mesh])
		p = [dev newRenderPipelineStateWithMeshDescriptor:d options:o reflection:o ? &refl : nil error:e];
	else if (o)
		p = [dev newRenderPipelineStateWithDescriptor:d options:o reflection:&refl error:e];
	else
		p = [dev newRenderPipelineStateWithDescriptor:d error:e];
	shim_state_keep_reflection(p, refl);
	return p;
}

// A Metal 4 render (or mesh render) pipeline built for the pass's depth / stencil formats. Tile pipelines have no
// depth or stencil format and keep no k_rp_desc.
static id<MTLRenderPipelineState> rp_variant(X86SimMTL4Replay* r, id<MTLRenderPipelineState> p)
{
	MTLRenderPipelineDescriptor* d = objc_getAssociatedObject(p, k_rp_desc);
	if (!d || !r->pass) return p;
	MTLPixelFormat df = [[[r->pass depthAttachment] texture] pixelFormat];
	MTLPixelFormat sf = [[[r->pass stencilAttachment] texture] pixelFormat];
	if ([d depthAttachmentPixelFormat] == df && [d stencilAttachmentPixelFormat] == sf) return p;
	NSMutableDictionary* v;
	@synchronized(p)
	{
		v = objc_getAssociatedObject(p, k_rp_variants);
		if (!v) {
			v = m4_dict();
			objc_setAssociatedObject(p, k_rp_variants, v, OBJC_ASSOCIATION_RETAIN);
		}
	}
	id key = m4_num(((uint64_t)df << 32) | (uint64_t)sf);
	id<MTLRenderPipelineState> q;
	@synchronized(v)
	{
		q = [v objectForKey:key];
		if (!q) {
			MTLRenderPipelineDescriptor* c = [d copy];
			[c setDepthAttachmentPixelFormat:df];
			[c setStencilAttachmentPixelFormat:sf];
			NSError* e = nil;
			q = rp_build(r->dev, c, MTLPipelineOptionNone, &e);
			if (!q) {
				rp_fail(r, m4_str("the render pipeline for depth format %lu / stencil format %lu did not build: %s",
				                  (unsigned long)df, (unsigned long)sf, [[e description] UTF8String] ?: "no error"));
				return nil;
			}
			objc_setAssociatedObject(q, k_rp_desc, c, OBJC_ASSOCIATION_RETAIN);
			[v setObject:q forKey:key];
		}
	}
	return q;
}

// The render encoder ready for a draw with these per-stage bindings
static id<MTLRenderCommandEncoder> rp_draw(X86SimMTL4Replay* r, NSArray* snaps)
{
	if (r->err) return nil;
	if (r->kind != ENC_RENDER || !r->enc) {
		rp_fail(r, @"MTL4 render command outside a render pass");
		return nil;
	}
	id<MTLRenderCommandEncoder> e = r->enc;
	for (int s = 0; s < ST_COUNT; s++) {
		id t = [snaps objectAtIndex:s];
		if (t == (id)kCFNull || t == r->rapplied[s]) continue;
		if (!rp_bind(r, e, stage_sel[s], t, s)) return nil;
		r->rapplied[s] = t;
	}
	r->rdrew = YES;
	return e;
}

typedef void (^m4_op)(X86SimMTL4Replay* r);

// ---------------------------------------------------------------------------------------------------------------
// Command buffers, allocators

@class X86SimMTL4CommandQueue;

@interface X86SimMTL4CommandAllocator : X86SimMTL4Object <MTL4CommandAllocator> {
@public
	id<MTLDevice> _device;
	NSString* _label;
}
@end

@implementation X86SimMTL4CommandAllocator
- (id<MTLDevice>)device { return _device; }
- (NSString*)label { return _label; }
- (uint64_t)allocatedSize {
	static int said;
	if (!__atomic_exchange_n(&said, 1, __ATOMIC_RELAXED))
		m4_say("known gap: a command allocator's allocatedSize: answered 0 (its commands are in the process's own memory)");
	return 0;
}
- (void)reset {}
@end

@interface X86SimMTL4CommandBuffer : X86SimMTL4Object <MTL4CommandBuffer> {
@public
	id<MTLDevice> _device;
	NSString* _label;
	NSMutableArray* ops;
	NSMutableArray* sets;
	NSString* refusal;
	id openEncoder;
	BOOL open;
}
- (void)x86sim_add:(m4_op)op;
- (void)x86sim_insert:(m4_op)op at:(NSUInteger)i;
- (void)x86sim_refuse:(NSString*)why;
@end

// ---------------------------------------------------------------------------------------------------------------
// Counter heaps: GPU timestamps (host/metalhostd/vkmtl_proto.h vkmtl_ts_header, linux/mtlvk/src/conn/timestamp.rs)
//
// An MTL4CounterHeap of timestamps is a Shared MTLBuffer of the device (its store): a 128-byte header, then one
// 8-byte MTL4TimestampHeapEntry per entry. The heap writes the header's magic, count and version, then reads the store's
// gpuAddress: that synchronous call reaches metalhostd's -[VKMTLBuffer gpuAddress], which answers in the header with the
// GPU's timestamp frequency (mtlvk TS_INFO) and CARRIED, or REFUSED and why. Each timestamp the replay writes is an
// 8-byte fillBuffer of value 0 over its entry, which metalhostd sends as VKMTL_C_TIMESTAMP: mtlvk writes the GPU's
// timestamp there once every command before it has completed (a metalhostd that does not know the header would leave
// the 0, Metal 4's "no timestamp", but such a heap is refused at its making). A resolve into a buffer is a blit copy of
// the entries; a CPU resolve reads them.
enum { TS_HEADER = 128, TS_ASKED = 0, TS_CARRIED = 1, TS_REFUSED = 2, TS_VERSION = 1 };
static const char k_ts_magic[16] = "x86Sim MTL4 ts\0\1";  // VKMTL_TS_MAGIC
typedef struct {
	char magic[16];
	uint64_t count, frequency;
	uint32_t state, version;
	char why[88];
} ts_header;  // vkmtl_ts_header
_Static_assert(sizeof(ts_header) == TS_HEADER, "vkmtl_ts_header is 128 bytes");

@interface X86SimMTL4CounterHeap : X86SimMTL4Object <MTL4CounterHeap> {
@public
	id<MTLBuffer> store;
	NSUInteger _count;
	uint64_t frequency;
	NSString* _label;
}
@end

@implementation X86SimMTL4CounterHeap
- (NSString*)label { return _label; }
- (void)setLabel:(NSString*)l
{
	_label = [l copy];
	[store setLabel:l];
}
- (NSUInteger)count { return _count; }
- (MTL4CounterHeapType)type { return MTL4CounterHeapTypeTimestamp; }
static BOOL ts_range_ok(X86SimMTL4CounterHeap* h, NSRange r) { return r.location <= h->_count && r.length <= h->_count - r.location; }
- (NSData*)resolveCounterRange:(NSRange)range
{
	if (!ts_range_ok(self, range)) {
		m4_say("refused: resolveCounterRange: entries %lu+%lu past the heap's %lu", (unsigned long)range.location,
		       (unsigned long)range.length, (unsigned long)_count);
		return nil;
	}
	return [CLS(NSData) dataWithBytes:(const char*)[store contents] + TS_HEADER + 8 * range.location length:8 * range.length];
}
- (void)invalidateCounterRange:(NSRange)range
{
	if (!ts_range_ok(self, range)) {
		m4_say("refused: invalidateCounterRange: entries %lu+%lu past the heap's %lu", (unsigned long)range.location,
		       (unsigned long)range.length, (unsigned long)_count);
		return;
	}
	memset((char*)[store contents] + TS_HEADER + 8 * range.location, 0, 8 * range.length);
}
@end

// A heap of `count` timestamps on `dev`, or nil and why.
static X86SimMTL4CounterHeap* ts_heap_new(id<MTLDevice> dev, NSUInteger count, NSString** why)
{
	id<MTLBuffer> b = [dev newBufferWithLength:TS_HEADER + 8 * count options:MTLResourceStorageModeShared];
	ts_header* h = b ? (ts_header*)[b contents] : NULL;
	if (!h) {
		*why = m4_str("the device made no Shared buffer of %lu bytes for the heap", (unsigned long)(TS_HEADER + 8 * count));
		return nil;
	}
	memset(h, 0, TS_HEADER);
	memcpy(h->magic, k_ts_magic, sizeof h->magic);
	h->count = count;
	h->version = TS_VERSION;
	__atomic_thread_fence(__ATOMIC_SEQ_CST);
	(void)[b gpuAddress];  // the handshake: metalhostd answers in the header before this returns
	uint32_t state = __atomic_load_n(&h->state, __ATOMIC_ACQUIRE);
	if (state != TS_CARRIED || !h->frequency) {
		*why = state == TS_REFUSED ? m4_str("GPU timestamps are not carried: %.*s", (int)sizeof h->why, h->why)
		                           : @"GPU timestamps need a metalhostd that carries them (it did not answer the counter "
		                             @"heap's handshake)";
		return nil;
	}
	X86SimMTL4CounterHeap* heap = [X86SimMTL4CounterHeap new];
	heap->store = b;
	heap->_count = count;
	heap->frequency = h->frequency;
	return heap;
}

// The heap a command names, with entries [loc, loc + len) in it, or nil and the command buffer refused.
static X86SimMTL4CounterHeap* ts_heap_of(X86SimMTL4CommandBuffer* cb, id h, NSUInteger loc, NSUInteger len, const char* what)
{
	NSString* why = nil;
	if (![h isKindOfClass:[X86SimMTL4CounterHeap class]]) why = m4_str("%s: not a counter heap of this device", what);
	else if (!ts_range_ok(h, NSMakeRange(loc, len)))
		why = m4_str("%s: entries %lu+%lu past the heap's %lu", what, (unsigned long)loc, (unsigned long)len,
		             (unsigned long)((X86SimMTL4CounterHeap*)h)->_count);
	if (!why) return h;
	m4_say("refused: %s", [why UTF8String]);
	[cb x86sim_refuse:why];
	return nil;
}

// The replay's write of a timestamp into entry i (VKMTL_C_TIMESTAMP on the wire)
static m4_op ts_write_op(X86SimMTL4CounterHeap* heap, NSUInteger i)
{
	return ^(X86SimMTL4Replay* r) {
		if (!r->err) [rp_blit(r) fillBuffer:heap->store range:NSMakeRange(TS_HEADER + 8 * i, 8) value:0];
	};
}

@interface X86SimMTL4Encoder : X86SimMTL4Object {
@public
	X86SimMTL4CommandBuffer* _cb;
	NSString* _label;
	BOOL ended;
}
@end

@implementation X86SimMTL4Encoder
- (id<MTL4CommandBuffer>)commandBuffer { return _cb; }
- (NSString*)label { return _label; }
- (void)setLabel:(NSString*)l { _label = [l copy]; }
- (void)x86sim_refusedSelector:(SEL)sel
{
	[super x86sim_refusedSelector:sel];
	[_cb x86sim_refuse:m4_str("-[%s %s] is not carried", class_getName([self class]), sel_getName(sel))];
}
- (void)add:(m4_op)op
{
	if (ended) return [_cb x86sim_refuse:@"a command encoded after endEncoding"];
	[_cb x86sim_add:op];
}
- (void)refuse:(NSString*)why
{
	m4_say("refused: %s", [why UTF8String]);
	[_cb x86sim_refuse:why];
}
// Barriers: rp_barrier. Fences order encoders, which the replay orders already (header comment).
- (void)barrierAfterQueueStages:(MTLStages)a beforeStages:(MTLStages)b visibilityOptions:(MTL4VisibilityOptions)v
{
	[self add:^(X86SimMTL4Replay* r) { rp_barrier(r, a, b); }];
}
// a producer barrier orders this encoder before later ones, which the replay does already
- (void)barrierAfterStages:(MTLStages)a beforeQueueStages:(MTLStages)b visibilityOptions:(MTL4VisibilityOptions)v {}
- (void)barrierAfterEncoderStages:(MTLStages)a beforeEncoderStages:(MTLStages)b visibilityOptions:(MTL4VisibilityOptions)v
{
	[self add:^(X86SimMTL4Replay* r) { rp_barrier(r, a, b); }];
}
- (void)updateFence:(id<MTLFence>)f afterEncoderStages:(MTLStages)s {}
- (void)waitForFence:(id<MTLFence>)f beforeEncoderStages:(MTLStages)s {}
- (void)insertDebugSignpost:(NSString*)s {}
- (void)pushDebugGroup:(NSString*)s {}
- (void)popDebugGroup {}
- (void)endEncoding
{
	if (ended) return;
	[self add:^(X86SimMTL4Replay* r) {
		rp_end(r);
		r->cpipe = nil, r->cpipeApplied = NO, r->capplied = nil, r->tgmemSet = 0, r->ibw = r->ibh = 0;
		r->pass = nil, r->rpipe = nil;
		for (int s = 0; s < ST_COUNT; s++) r->rapplied[s] = nil;
	}];
	ended = YES;
	if (_cb->openEncoder == self) _cb->openEncoder = nil;
}
@end

// ---------------------------------------------------------------------------------------------------------------
// The unified compute encoder: dispatches, blits

@interface X86SimMTL4ComputeEncoder : X86SimMTL4Encoder <MTL4ComputeCommandEncoder> {
@public
	X86SimMTL4ArgumentTable* table;
}
@end

@implementation X86SimMTL4ComputeEncoder
- (MTLStages)stages { return MTLStageDispatch | MTLStageBlit; }
- (void)setComputePipelineState:(id<MTLComputePipelineState>)p
{
	[self add:^(X86SimMTL4Replay* r) {
		r->cpipe = p;
		r->cpipeApplied = NO;
	}];
}
- (void)setThreadgroupMemoryLength:(NSUInteger)len atIndex:(NSUInteger)i
{
	if (i >= 32) return [self refuse:m4_str("setThreadgroupMemoryLength atIndex:%lu", (unsigned long)i)];
	[self add:^(X86SimMTL4Replay* r) {
		r->tgmem[i] = len;
		r->tgmemSet |= 1u << i;
		if (r->kind == ENC_COMPUTE && r->cpipeApplied) [(id<MTLComputeCommandEncoder>)r->enc setThreadgroupMemoryLength:len atIndex:i];
	}];
}
- (void)setImageblockWidth:(NSUInteger)w height:(NSUInteger)h
{
	[self add:^(X86SimMTL4Replay* r) {
		r->ibw = w, r->ibh = h;
		if (r->kind == ENC_COMPUTE && r->cpipeApplied) [(id<MTLComputeCommandEncoder>)r->enc setImageblockWidth:w height:h];
	}];
}
- (void)setArgumentTable:(id<MTL4ArgumentTable>)t
{
	if (t && ![(id)t isKindOfClass:[X86SimMTL4ArgumentTable class]]) return [self refuse:@"an argument table from another device"];
	table = (X86SimMTL4ArgumentTable*)t;
}
- (X86SimMTL4TableSnap*)snap { return table ? [table x86sim_snapshot] : nil; }
- (void)dispatchThreads:(MTLSize)g threadsPerThreadgroup:(MTLSize)tg
{
	X86SimMTL4TableSnap* t = [self snap];
	[self add:^(X86SimMTL4Replay* r) { [rp_dispatch(r, t) dispatchThreads:g threadsPerThreadgroup:tg]; }];
}
- (void)dispatchThreadgroups:(MTLSize)g threadsPerThreadgroup:(MTLSize)tg
{
	X86SimMTL4TableSnap* t = [self snap];
	[self add:^(X86SimMTL4Replay* r) { [rp_dispatch(r, t) dispatchThreadgroups:g threadsPerThreadgroup:tg]; }];
}
- (void)dispatchThreadgroupsWithIndirectBuffer:(MTLGPUAddress)a threadsPerThreadgroup:(MTLSize)tg
{
	X86SimMTL4TableSnap* t = [self snap];
	[self add:^(X86SimMTL4Replay* r) {
		NSUInteger off = 0;
		id<MTLBuffer> b = rp_buffer(r, a, &off, "dispatchThreadgroupsWithIndirectBuffer");
		id<MTLComputeCommandEncoder> e = b ? rp_dispatch(r, t) : nil;
		[e dispatchThreadgroupsWithIndirectBuffer:b indirectBufferOffset:off threadsPerThreadgroup:tg];
	}];
}
- (void)dispatchThreadsWithIndirectBuffer:(MTLGPUAddress)a
{
	[self refuse:@"dispatchThreadsWithIndirectBuffer: (Metal 3 has no indirect dispatchThreads)"];
}
- (void)executeCommandsInBuffer:(id<MTLIndirectCommandBuffer>)icb withRange:(NSRange)range
{
	X86SimMTL4TableSnap* t = [self snap];
	[self add:^(X86SimMTL4Replay* r) {
		id<MTLComputeCommandEncoder> e = r->err ? nil : rp_compute(r);
		if (e && t && t != r->capplied && rp_bind(r, e, compute_sel, t, -1)) r->capplied = t;
		if (!r->err) [e executeCommandsInBuffer:icb withRange:range];
		r->cdispatched = YES;
	}];
}
- (void)executeCommandsInBuffer:(id<MTLIndirectCommandBuffer>)icb indirectBuffer:(MTLGPUAddress)a
{
	X86SimMTL4TableSnap* t = [self snap];
	[self add:^(X86SimMTL4Replay* r) {
		NSUInteger off = 0;
		id<MTLBuffer> b = rp_buffer(r, a, &off, "executeCommandsInBuffer indirectBuffer");
		id<MTLComputeCommandEncoder> e = b && !r->err ? rp_compute(r) : nil;
		if (e && t && t != r->capplied && rp_bind(r, e, compute_sel, t, -1)) r->capplied = t;
		if (!r->err && e) [e executeCommandsInBuffer:icb indirectBuffer:b indirectBufferOffset:off];
	}];
}
- (void)copyFromTexture:(id<MTLTexture>)s toTexture:(id<MTLTexture>)d
{
	[self add:^(X86SimMTL4Replay* r) { if (!r->err) [rp_blit(r) copyFromTexture:s toTexture:d]; }];
}
- (void)copyFromTexture:(id<MTLTexture>)s sourceSlice:(NSUInteger)ss sourceLevel:(NSUInteger)sl toTexture:(id<MTLTexture>)d
       destinationSlice:(NSUInteger)ds destinationLevel:(NSUInteger)dl sliceCount:(NSUInteger)sc levelCount:(NSUInteger)lc
{
	[self add:^(X86SimMTL4Replay* r) {
		if (!r->err) [rp_blit(r) copyFromTexture:s sourceSlice:ss sourceLevel:sl toTexture:d destinationSlice:ds destinationLevel:dl sliceCount:sc levelCount:lc];
	}];
}
- (void)copyFromTexture:(id<MTLTexture>)s sourceSlice:(NSUInteger)ss sourceLevel:(NSUInteger)sl sourceOrigin:(MTLOrigin)so
             sourceSize:(MTLSize)sz toTexture:(id<MTLTexture>)d destinationSlice:(NSUInteger)ds destinationLevel:(NSUInteger)dl
      destinationOrigin:(MTLOrigin)dor
{
	[self add:^(X86SimMTL4Replay* r) {
		if (!r->err) [rp_blit(r) copyFromTexture:s sourceSlice:ss sourceLevel:sl sourceOrigin:so sourceSize:sz toTexture:d destinationSlice:ds destinationLevel:dl destinationOrigin:dor];
	}];
}
- (void)copyFromTexture:(id<MTLTexture>)s sourceSlice:(NSUInteger)ss sourceLevel:(NSUInteger)sl sourceOrigin:(MTLOrigin)so
             sourceSize:(MTLSize)sz toBuffer:(id<MTLBuffer>)b destinationOffset:(NSUInteger)o destinationBytesPerRow:(NSUInteger)bpr
destinationBytesPerImage:(NSUInteger)bpi
{
	[self copyFromTexture:s sourceSlice:ss sourceLevel:sl sourceOrigin:so sourceSize:sz toBuffer:b destinationOffset:o destinationBytesPerRow:bpr destinationBytesPerImage:bpi options:MTLBlitOptionNone];
}
- (void)copyFromTexture:(id<MTLTexture>)s sourceSlice:(NSUInteger)ss sourceLevel:(NSUInteger)sl sourceOrigin:(MTLOrigin)so
             sourceSize:(MTLSize)sz toBuffer:(id<MTLBuffer>)b destinationOffset:(NSUInteger)o destinationBytesPerRow:(NSUInteger)bpr
destinationBytesPerImage:(NSUInteger)bpi options:(MTLBlitOption)opt
{
	[self add:^(X86SimMTL4Replay* r) {
		if (!r->err) [rp_blit(r) copyFromTexture:s sourceSlice:ss sourceLevel:sl sourceOrigin:so sourceSize:sz toBuffer:b destinationOffset:o destinationBytesPerRow:bpr destinationBytesPerImage:bpi options:opt];
	}];
}
- (void)copyFromBuffer:(id<MTLBuffer>)s sourceOffset:(NSUInteger)so toBuffer:(id<MTLBuffer>)d destinationOffset:(NSUInteger)dof size:(NSUInteger)n
{
	[self add:^(X86SimMTL4Replay* r) { if (!r->err) [rp_blit(r) copyFromBuffer:s sourceOffset:so toBuffer:d destinationOffset:dof size:n]; }];
}
- (void)copyFromBuffer:(id<MTLBuffer>)s sourceOffset:(NSUInteger)so sourceBytesPerRow:(NSUInteger)bpr sourceBytesPerImage:(NSUInteger)bpi
            sourceSize:(MTLSize)sz toTexture:(id<MTLTexture>)d destinationSlice:(NSUInteger)ds destinationLevel:(NSUInteger)dl
     destinationOrigin:(MTLOrigin)dor
{
	[self copyFromBuffer:s sourceOffset:so sourceBytesPerRow:bpr sourceBytesPerImage:bpi sourceSize:sz toTexture:d destinationSlice:ds destinationLevel:dl destinationOrigin:dor options:MTLBlitOptionNone];
}
- (void)copyFromBuffer:(id<MTLBuffer>)s sourceOffset:(NSUInteger)so sourceBytesPerRow:(NSUInteger)bpr sourceBytesPerImage:(NSUInteger)bpi
            sourceSize:(MTLSize)sz toTexture:(id<MTLTexture>)d destinationSlice:(NSUInteger)ds destinationLevel:(NSUInteger)dl
     destinationOrigin:(MTLOrigin)dor options:(MTLBlitOption)opt
{
	[self add:^(X86SimMTL4Replay* r) {
		if (!r->err) [rp_blit(r) copyFromBuffer:s sourceOffset:so sourceBytesPerRow:bpr sourceBytesPerImage:bpi sourceSize:sz toTexture:d destinationSlice:ds destinationLevel:dl destinationOrigin:dor options:opt];
	}];
}
- (void)generateMipmapsForTexture:(id<MTLTexture>)t
{
	[self add:^(X86SimMTL4Replay* r) { if (!r->err) [rp_blit(r) generateMipmapsForTexture:t]; }];
}
- (void)fillBuffer:(id<MTLBuffer>)b range:(NSRange)range value:(uint8_t)v
{
	[self add:^(X86SimMTL4Replay* r) { if (!r->err) [rp_blit(r) fillBuffer:b range:range value:v]; }];
}
- (void)optimizeContentsForGPUAccess:(id<MTLTexture>)t {}
- (void)optimizeContentsForGPUAccess:(id<MTLTexture>)t slice:(NSUInteger)s level:(NSUInteger)l {}
- (void)optimizeContentsForCPUAccess:(id<MTLTexture>)t {}
- (void)optimizeContentsForCPUAccess:(id<MTLTexture>)t slice:(NSUInteger)s level:(NSUInteger)l {}
- (void)resetCommandsInBuffer:(id<MTLIndirectCommandBuffer>)icb withRange:(NSRange)range
{
	[self add:^(X86SimMTL4Replay* r) { if (!r->err) [rp_blit(r) resetCommandsInBuffer:icb withRange:range]; }];
}
- (void)copyIndirectCommandBuffer:(id<MTLIndirectCommandBuffer>)s sourceRange:(NSRange)sr destination:(id<MTLIndirectCommandBuffer>)d
                 destinationIndex:(NSUInteger)di
{
	[self add:^(X86SimMTL4Replay* r) { if (!r->err) [rp_blit(r) copyIndirectCommandBuffer:s sourceRange:sr destination:d destinationIndex:di]; }];
}
- (void)optimizeIndirectCommandBuffer:(id<MTLIndirectCommandBuffer>)icb withRange:(NSRange)range {}
// After the work encoded before it (a blit encoder between the replay's compute encoders: the compute state is set
// again on the next dispatch)
- (void)writeTimestampWithGranularity:(MTL4TimestampGranularity)g intoHeap:(id<MTL4CounterHeap>)h atIndex:(NSUInteger)i
{
	X86SimMTL4CounterHeap* heap = ts_heap_of(_cb, h, i, 1, "writeTimestampWithGranularity:intoHeap:atIndex:");
	if (heap) [self add:ts_write_op(heap, i)];
}
@end

// ---------------------------------------------------------------------------------------------------------------
// The render encoder

// A type `d` answers where the Metal 3 class has no such property (simshim_tile.m)
void shim_pass_visibility(MTLRenderPassDescriptor* d, NSUInteger type);

static MTLRenderPassDescriptor* m3_pass(MTL4RenderPassDescriptor* d)
{
	if ([(id)d respondsToSelector:@selector(x86sim_metal3Descriptor)]) {
		MTLRenderPassDescriptor* p = [((id(*)(id, SEL))objc_msgSend)(d, @selector(x86sim_metal3Descriptor)) copy];
		shim_pass_visibility(p, (NSUInteger)[d visibilityResultType]);
		return p;
	}
	MTLRenderPassDescriptor* p = [CLS(MTLRenderPassDescriptor) renderPassDescriptor];
	for (NSUInteger i = 0; i < 8; i++) {
		MTLRenderPassColorAttachmentDescriptor* a = [d colorAttachments][i];
		if (a) [p colorAttachments][i] = [a copy];
	}
	[p setDepthAttachment:[[d depthAttachment] copy]];
	[p setStencilAttachment:[[d stencilAttachment] copy]];
	[p setRenderTargetArrayLength:[d renderTargetArrayLength]];
	[p setImageblockSampleLength:[d imageblockSampleLength]];
	[p setThreadgroupMemoryLength:[d threadgroupMemoryLength]];
	[p setTileWidth:[d tileWidth]];
	[p setTileHeight:[d tileHeight]];
	[p setDefaultRasterSampleCount:[d defaultRasterSampleCount]];
	[p setRenderTargetWidth:[d renderTargetWidth]];
	[p setRenderTargetHeight:[d renderTargetHeight]];
	[p setRasterizationRateMap:[d rasterizationRateMap]];
	[p setVisibilityResultBuffer:[d visibilityResultBuffer]];
	if ([p respondsToSelector:@selector(setVisibilityResultType:)]) [p setVisibilityResultType:[d visibilityResultType]];
	NSUInteger n = [d getSamplePositions:NULL count:0];
	if (n) {
		MTLSamplePosition* sp = calloc(n, sizeof *sp);
		[d getSamplePositions:sp count:n];
		[p setSamplePositions:sp count:n];
		free(sp);
	}
	return p;
}

// The tile size of a pass, as a Metal 3 encoder answers it (simshim_tile.m)
BOOL shim_tile_size(id<MTLDevice> dev, MTLRenderPassDescriptor* d, NSUInteger* width, NSUInteger* height);

// The Metal 3 encoder of a resumed pass is one pass with the encoder before it (simshim_carry.m)
void shim_pass_resumes(id enc);

static MTLStoreAction keep_store(MTLStoreAction a)
{
	if (a == MTLStoreActionMultisampleResolve) return MTLStoreActionStoreAndMultisampleResolve;
	if (a == MTLStoreActionDontCare || a == MTLStoreActionUnknown) return MTLStoreActionStore;
	return a;
}

@interface X86SimMTL4RenderEncoder : X86SimMTL4Encoder <MTL4RenderCommandEncoder> {
@public
	X86SimMTL4ArgumentTable* tables[ST_COUNT];
	NSUInteger _tileWidth, _tileHeight;
	BOOL _drew;               // a draw was encoded
	NSUInteger _beginAt;      // where the op that begins the Metal 3 pass is in the command buffer's ops
	NSMutableArray* _after;   // timestamps after draws: written after the pass ends
}
@end

@implementation X86SimMTL4RenderEncoder
- (instancetype)initWithCommandBuffer:(X86SimMTL4CommandBuffer*)cb pass:(MTL4RenderPassDescriptor*)d options:(MTL4RenderEncoderOptions)o
{
	if (!(self = [super init])) return nil;
	_cb = cb;
	MTLRenderPassDescriptor* p = m3_pass(d);
	if ([d supportColorAttachmentMapping]) m4_say("note: supportColorAttachmentMapping (identity map only)");
	// a suspended pass continues in the next resuming encoder: keep what this one draws, load it there
	for (NSUInteger i = 0; i < 8; i++) {
		MTLRenderPassColorAttachmentDescriptor* a = [p colorAttachments][i];
		if (![a texture]) continue;
		if (o & MTL4RenderEncoderOptionSuspending) [a setStoreAction:keep_store([a storeAction])];
		if (o & MTL4RenderEncoderOptionResuming) [a setLoadAction:MTLLoadActionLoad];
	}
	MTLRenderPassAttachmentDescriptor* ds[2] = {[p depthAttachment], [p stencilAttachment]};
	for (int k = 0; k < 2; k++) {
		if (![ds[k] texture]) continue;
		if (o & MTL4RenderEncoderOptionSuspending) [ds[k] setStoreAction:keep_store([ds[k] storeAction])];
		if (o & MTL4RenderEncoderOptionResuming) [ds[k] setLoadAction:MTLLoadActionLoad];
	}
	shim_tile_size([cb device], p, &_tileWidth, &_tileHeight);
	_beginAt = [cb->ops count];
	[cb x86sim_add:^(X86SimMTL4Replay* r) {
		if (r->err) return;
		rp_end(r);
		r->pass = p;
		r->enc = [r->cb renderCommandEncoderWithDescriptor:p];
		r->kind = ENC_RENDER;
		r->rpipe = nil;
		r->rdrew = NO;
		for (int s = 0; s < ST_COUNT; s++) r->rapplied[s] = nil;
		if (!r->enc) rp_fail(r, @"the Metal 3 command buffer made no render encoder for the pass");
		else if (o & MTL4RenderEncoderOptionResuming) shim_pass_resumes(r->enc);
	}];
	return self;
}
- (NSUInteger)tileWidth { return _tileWidth; }
- (NSUInteger)tileHeight { return _tileHeight; }
#define R_SET(...)                                                               \
	[self add:^(X86SimMTL4Replay* r) {                                          \
		if (r->err || r->kind != ENC_RENDER) return;                            \
		id<MTLRenderCommandEncoder> e = r->enc;                                 \
		__VA_ARGS__;                                                            \
	}]
- (void)setColorAttachmentMap:(MTLLogicalToPhysicalColorAttachmentMap*)m
{
	if (m) [self refuse:@"setColorAttachmentMap: with a map (logical-to-physical colour attachment remapping)"];
}
- (void)setRenderPipelineState:(id<MTLRenderPipelineState>)p
{
	R_SET({
		id<MTLRenderPipelineState> q = rp_variant(r, p);
		if (!q) return;
		r->rpipe = q;
		r->rapplied[ST_VERTEX] = nil;  // the vertex layout's strides may differ
		[e setRenderPipelineState:q];
	});
}
- (void)setViewport:(MTLViewport)v { R_SET([e setViewport:v]); }
- (void)setViewports:(const MTLViewport*)vs count:(NSUInteger)n
{
	MTLViewport* c = malloc(n * sizeof *c);
	memcpy(c, vs, n * sizeof *c);
	id keep = (__bridge_transfer id)CFDataCreateWithBytesNoCopy(NULL, (const UInt8*)c, n * sizeof *c, kCFAllocatorMalloc);
	R_SET({ (void)keep; [e setViewports:c count:n]; });
}
- (void)setVertexAmplificationCount:(NSUInteger)n viewMappings:(const MTLVertexAmplificationViewMapping*)m
{
	MTLVertexAmplificationViewMapping* c = NULL;
	id keep = nil;
	if (m && n) {
		c = malloc(n * sizeof *c);
		memcpy(c, m, n * sizeof *c);
		keep = (__bridge_transfer id)CFDataCreateWithBytesNoCopy(NULL, (const UInt8*)c, n * sizeof *c, kCFAllocatorMalloc);
	}
	R_SET({ (void)keep; [e setVertexAmplificationCount:n viewMappings:c]; });
}
- (void)setCullMode:(MTLCullMode)m { R_SET([e setCullMode:m]); }
- (void)setDepthClipMode:(MTLDepthClipMode)m { R_SET([e setDepthClipMode:m]); }
- (void)setDepthBias:(float)b slopeScale:(float)s clamp:(float)c { R_SET([e setDepthBias:b slopeScale:s clamp:c]); }
- (void)setDepthTestMinBound:(float)lo maxBound:(float)hi
{
	R_SET({
		if ([(id)e respondsToSelector:@selector(setDepthTestMinBound:maxBound:)]) [e setDepthTestMinBound:lo maxBound:hi];
		else rp_fail(r, @"setDepthTestMinBound:maxBound: is not carried");
	});
}
- (void)setScissorRect:(MTLScissorRect)s { R_SET([e setScissorRect:s]); }
- (void)setScissorRects:(const MTLScissorRect*)ss count:(NSUInteger)n
{
	MTLScissorRect* c = malloc(n * sizeof *c);
	memcpy(c, ss, n * sizeof *c);
	id keep = (__bridge_transfer id)CFDataCreateWithBytesNoCopy(NULL, (const UInt8*)c, n * sizeof *c, kCFAllocatorMalloc);
	R_SET({ (void)keep; [e setScissorRects:c count:n]; });
}
- (void)setTriangleFillMode:(MTLTriangleFillMode)m { R_SET([e setTriangleFillMode:m]); }
- (void)setBlendColorRed:(float)rr green:(float)g blue:(float)b alpha:(float)a { R_SET([e setBlendColorRed:rr green:g blue:b alpha:a]); }
- (void)setDepthStencilState:(id<MTLDepthStencilState>)s { R_SET([e setDepthStencilState:s]); }
- (void)setStencilReferenceValue:(uint32_t)v { R_SET([e setStencilReferenceValue:v]); }
- (void)setStencilFrontReferenceValue:(uint32_t)f backReferenceValue:(uint32_t)b { R_SET([e setStencilFrontReferenceValue:f backReferenceValue:b]); }
- (void)setVisibilityResultMode:(MTLVisibilityResultMode)m offset:(NSUInteger)o { R_SET([e setVisibilityResultMode:m offset:o]); }
- (void)setColorStoreAction:(MTLStoreAction)a atIndex:(NSUInteger)i { R_SET([e setColorStoreAction:a atIndex:i]); }
- (void)setDepthStoreAction:(MTLStoreAction)a { R_SET([e setDepthStoreAction:a]); }
- (void)setStencilStoreAction:(MTLStoreAction)a { R_SET([e setStencilStoreAction:a]); }
- (void)setFrontFacingWinding:(MTLWinding)w { R_SET([e setFrontFacingWinding:w]); }
- (void)setObjectThreadgroupMemoryLength:(NSUInteger)len atIndex:(NSUInteger)i { R_SET([e setObjectThreadgroupMemoryLength:len atIndex:i]); }
- (void)setThreadgroupMemoryLength:(NSUInteger)len offset:(NSUInteger)o atIndex:(NSUInteger)i { R_SET([e setThreadgroupMemoryLength:len offset:o atIndex:i]); }
- (void)setArgumentTable:(id<MTL4ArgumentTable>)t atStages:(MTLRenderStages)stages
{
	if (t && ![(id)t isKindOfClass:[X86SimMTL4ArgumentTable class]]) return [self refuse:@"an argument table from another device"];
	for (int s = 0; s < ST_COUNT; s++)
		if (stages & (1u << s)) tables[s] = (X86SimMTL4ArgumentTable*)t;
}
- (NSArray*)snaps
{
	NSMutableArray* a = m4_array();
	for (int s = 0; s < ST_COUNT; s++) [a addObject:tables[s] ? (id)[tables[s] x86sim_snapshot] : (id)kCFNull];
	return a;
}
#define R_DRAW(...)                                                              \
	do {                                                                         \
		NSArray* snaps = [self snaps];                                           \
		_drew = YES;                                                             \
		[self add:^(X86SimMTL4Replay* r) {                                       \
			id<MTLRenderCommandEncoder> e = rp_draw(r, snaps);                   \
			if (!e) return;                                                      \
			__VA_ARGS__;                                                         \
		}];                                                                      \
	} while (0)
- (void)drawPrimitives:(MTLPrimitiveType)t vertexStart:(NSUInteger)s vertexCount:(NSUInteger)n
{
	R_DRAW([e drawPrimitives:t vertexStart:s vertexCount:n]);
}
- (void)drawPrimitives:(MTLPrimitiveType)t vertexStart:(NSUInteger)s vertexCount:(NSUInteger)n instanceCount:(NSUInteger)ic
{
	R_DRAW([e drawPrimitives:t vertexStart:s vertexCount:n instanceCount:ic]);
}
- (void)drawPrimitives:(MTLPrimitiveType)t vertexStart:(NSUInteger)s vertexCount:(NSUInteger)n instanceCount:(NSUInteger)ic
          baseInstance:(NSUInteger)bi
{
	R_DRAW([e drawPrimitives:t vertexStart:s vertexCount:n instanceCount:ic baseInstance:bi]);
}
- (void)drawIndexedPrimitives:(MTLPrimitiveType)t indexCount:(NSUInteger)n indexType:(MTLIndexType)it indexBuffer:(MTLGPUAddress)ib
            indexBufferLength:(NSUInteger)len
{
	[self drawIndexedPrimitives:t indexCount:n indexType:it indexBuffer:ib indexBufferLength:len instanceCount:1 baseVertex:0 baseInstance:0];
}
- (void)drawIndexedPrimitives:(MTLPrimitiveType)t indexCount:(NSUInteger)n indexType:(MTLIndexType)it indexBuffer:(MTLGPUAddress)ib
            indexBufferLength:(NSUInteger)len instanceCount:(NSUInteger)ic
{
	[self drawIndexedPrimitives:t indexCount:n indexType:it indexBuffer:ib indexBufferLength:len instanceCount:ic baseVertex:0 baseInstance:0];
}
- (void)drawIndexedPrimitives:(MTLPrimitiveType)t indexCount:(NSUInteger)n indexType:(MTLIndexType)it indexBuffer:(MTLGPUAddress)ib
            indexBufferLength:(NSUInteger)len instanceCount:(NSUInteger)ic baseVertex:(NSInteger)bv baseInstance:(NSUInteger)bi
{
	R_DRAW({
		NSUInteger off = 0;
		id<MTLBuffer> b = rp_buffer(r, ib, &off, "drawIndexedPrimitives indexBuffer");
		if (!b) return;
		[e drawIndexedPrimitives:t indexCount:n indexType:it indexBuffer:b indexBufferOffset:off instanceCount:ic baseVertex:bv baseInstance:bi];
	});
}
- (void)drawPrimitives:(MTLPrimitiveType)t indirectBuffer:(MTLGPUAddress)a
{
	R_DRAW({
		NSUInteger off = 0;
		id<MTLBuffer> b = rp_buffer(r, a, &off, "drawPrimitives indirectBuffer");
		if (!b) return;
		[e drawPrimitives:t indirectBuffer:b indirectBufferOffset:off];
	});
}
- (void)drawIndexedPrimitives:(MTLPrimitiveType)t indexType:(MTLIndexType)it indexBuffer:(MTLGPUAddress)ib
            indexBufferLength:(NSUInteger)len indirectBuffer:(MTLGPUAddress)a
{
	R_DRAW({
		NSUInteger ioff = 0, aoff = 0;
		id<MTLBuffer> b = rp_buffer(r, ib, &ioff, "drawIndexedPrimitives indexBuffer");
		id<MTLBuffer> ab = b ? rp_buffer(r, a, &aoff, "drawIndexedPrimitives indirectBuffer") : nil;
		if (!ab) return;
		[e drawIndexedPrimitives:t indexType:it indexBuffer:b indexBufferOffset:ioff indirectBuffer:ab indirectBufferOffset:aoff];
	});
}
- (void)executeCommandsInBuffer:(id<MTLIndirectCommandBuffer>)icb withRange:(NSRange)range
{
	R_DRAW([e executeCommandsInBuffer:icb withRange:range]);
}
- (void)executeCommandsInBuffer:(id<MTLIndirectCommandBuffer>)icb indirectBuffer:(MTLGPUAddress)a
{
	R_DRAW({
		NSUInteger off = 0;
		id<MTLBuffer> b = rp_buffer(r, a, &off, "executeCommandsInBuffer indirectBuffer");
		if (!b) return;
		[e executeCommandsInBuffer:icb indirectBuffer:b indirectBufferOffset:off];
	});
}
- (void)drawMeshThreadgroups:(MTLSize)g threadsPerObjectThreadgroup:(MTLSize)o threadsPerMeshThreadgroup:(MTLSize)m
{
	R_DRAW([e drawMeshThreadgroups:g threadsPerObjectThreadgroup:o threadsPerMeshThreadgroup:m]);
}
- (void)drawMeshThreads:(MTLSize)g threadsPerObjectThreadgroup:(MTLSize)o threadsPerMeshThreadgroup:(MTLSize)m
{
	R_DRAW([e drawMeshThreads:g threadsPerObjectThreadgroup:o threadsPerMeshThreadgroup:m]);
}
- (void)drawMeshThreadgroupsWithIndirectBuffer:(MTLGPUAddress)a threadsPerObjectThreadgroup:(MTLSize)o threadsPerMeshThreadgroup:(MTLSize)m
{
	R_DRAW({
		NSUInteger off = 0;
		id<MTLBuffer> b = rp_buffer(r, a, &off, "drawMeshThreadgroupsWithIndirectBuffer");
		if (!b) return;
		[e drawMeshThreadgroupsWithIndirectBuffer:b indirectBufferOffset:off threadsPerObjectThreadgroup:o threadsPerMeshThreadgroup:m];
	});
}
- (void)dispatchThreadsPerTile:(MTLSize)s
{
	R_DRAW([e dispatchThreadsPerTile:s]);
}
// Metal writes it once the draws before it are done, before `stage` begins where none was encoded, and lets it include
// later work ("Relaxed ... may sample at command encoder boundaries"). The replay writes it at the pass's edges: before
// the Metal 3 pass begins where the encoder has drawn nothing yet, else after the pass ends. Both granularities.
- (void)writeTimestampWithGranularity:(MTL4TimestampGranularity)g afterStage:(MTLRenderStages)stage
                             intoHeap:(id<MTL4CounterHeap>)h atIndex:(NSUInteger)i
{
	X86SimMTL4CounterHeap* heap = ts_heap_of(_cb, h, i, 1, "writeTimestampWithGranularity:afterStage:intoHeap:atIndex:");
	if (!heap) return;
	if (ended) return [_cb x86sim_refuse:@"a command encoded after endEncoding"];
	if (!_drew) return [_cb x86sim_insert:ts_write_op(heap, i) at:_beginAt++];
	if (!_after) _after = m4_array();
	[_after addObject:ts_write_op(heap, i)];
}
- (void)endEncoding
{
	if (ended) return;
	[super endEncoding];
	for (m4_op op in _after) [_cb x86sim_add:op];
	_after = nil;
}
@end

// ---------------------------------------------------------------------------------------------------------------

@implementation X86SimMTL4CommandBuffer
- (id<MTLDevice>)device { return _device; }
- (NSString*)label { return _label; }
- (void)setLabel:(NSString*)l { _label = [l copy]; }
- (void)x86sim_add:(m4_op)op
{
	if (!open) return [self x86sim_refuse:@"a command encoded outside beginCommandBufferWithAllocator / endCommandBuffer"];
	[ops addObject:[op copy]];
}
- (void)x86sim_insert:(m4_op)op at:(NSUInteger)i
{
	if (!open || i > [ops count]) return [self x86sim_refuse:@"a command encoded outside beginCommandBufferWithAllocator / endCommandBuffer"];
	[ops insertObject:[op copy] atIndex:i];
}
- (void)x86sim_refuse:(NSString*)why
{
	@synchronized(self)
	{
		if (!refusal) refusal = why;
	}
}
- (void)beginCommandBufferWithAllocator:(id<MTL4CommandAllocator>)a
{
	[self beginCommandBufferWithAllocator:a options:nil];
}
- (void)beginCommandBufferWithAllocator:(id<MTL4CommandAllocator>)a options:(MTL4CommandBufferOptions*)o
{
	ops = m4_array();
	sets = m4_array();
	refusal = nil;
	openEncoder = nil;
	open = YES;
	if (o && [o logState]) m4_say("note: MTL4CommandBufferOptions logState is ignored (no shader logging)");
}
- (void)endCommandBuffer
{
	if (openEncoder) [self x86sim_refuse:@"endCommandBuffer with an encoder that was not ended"];
	open = NO;
}
- (BOOL)startEncoder
{
	if (openEncoder) {
		[self x86sim_refuse:@"a new encoder while another is open"];
		return NO;
	}
	return YES;
}
- (id<MTL4RenderCommandEncoder>)renderCommandEncoderWithDescriptor:(MTL4RenderPassDescriptor*)d
{
	return [self renderCommandEncoderWithDescriptor:d options:MTL4RenderEncoderOptionNone];
}
- (id<MTL4RenderCommandEncoder>)renderCommandEncoderWithDescriptor:(MTL4RenderPassDescriptor*)d options:(MTL4RenderEncoderOptions)o
{
	if (!open || !d || ![self startEncoder]) return nil;
	X86SimMTL4RenderEncoder* e = [[X86SimMTL4RenderEncoder alloc] initWithCommandBuffer:self pass:d options:o];
	openEncoder = e;
	return e;
}
- (id<MTL4ComputeCommandEncoder>)computeCommandEncoder
{
	if (!open || ![self startEncoder]) return nil;
	X86SimMTL4ComputeEncoder* e = [X86SimMTL4ComputeEncoder new];
	e->_cb = self;
	openEncoder = e;
	return e;
}
- (id<MTL4MachineLearningCommandEncoder>)machineLearningCommandEncoder
{
	m4_say("refused: machineLearningCommandEncoder (MTLTensor and machine-learning pipelines are not carried yet)");
	return nil;
}
- (void)useResidencySet:(id<MTLResidencySet>)s
{
	if (s) [sets addObject:s];
}
- (void)useResidencySets:(const id<MTLResidencySet> __unsafe_unretained*)s count:(NSUInteger)n
{
	for (NSUInteger i = 0; i < n; i++)
		if (s[i]) [sets addObject:s[i]];
}
- (void)pushDebugGroup:(NSString*)s {}
- (void)popDebugGroup {}
// After the work encoded before it in the command buffer (counter heaps, above)
- (void)writeTimestampIntoHeap:(id<MTL4CounterHeap>)h atIndex:(NSUInteger)i
{
	X86SimMTL4CounterHeap* heap = ts_heap_of(self, h, i, 1, "writeTimestampIntoHeap:atIndex:");
	if (!heap) return;
	if (openEncoder) return [self x86sim_refuse:@"writeTimestampIntoHeap:atIndex: while an encoder is open"];
	[self x86sim_add:ts_write_op(heap, i)];
}
// A blit copy of the entries, in order, to the range's buffer (the fences order encoders, which the replay does already)
- (void)resolveCounterHeap:(id<MTL4CounterHeap>)h withRange:(NSRange)range intoBuffer:(MTL4BufferRange)b
                 waitFence:(id<MTLFence>)w updateFence:(id<MTLFence>)u
{
	X86SimMTL4CounterHeap* heap = ts_heap_of(self, h, range.location, range.length, "resolveCounterHeap:withRange:");
	if (!heap) return;
	if (openEncoder) return [self x86sim_refuse:@"resolveCounterHeap: while an encoder is open"];
	NSUInteger n = 8 * range.length, src = TS_HEADER + 8 * range.location;
	if (b.length < n) {
		m4_say("refused: resolveCounterHeap: %lu entries into a range of %llu bytes", (unsigned long)range.length, (unsigned long long)b.length);
		return [self x86sim_refuse:m4_str("resolveCounterHeap: %lu entries into a range of %llu bytes", (unsigned long)range.length,
		                                  (unsigned long long)b.length)];
	}
	if (!n) return;
	uint64_t a = b.bufferAddress;
	[self x86sim_add:^(X86SimMTL4Replay* r) {
		if (r->err) return;
		NSUInteger off = 0;
		id<MTLBuffer> d = rp_buffer(r, a, &off, "resolveCounterHeap intoBuffer");
		if (!d) return;
		if (off + n > [d length]) {
			rp_fail(r, m4_str("resolveCounterHeap: %lu bytes at offset %lu past the buffer's %lu", (unsigned long)n,
			                  (unsigned long)off, (unsigned long)[d length]));
			return;
		}
		[rp_blit(r) copyFromBuffer:heap->store sourceOffset:src toBuffer:d destinationOffset:off size:n];
	}];
}
@end

// ---------------------------------------------------------------------------------------------------------------
// Sparse resources: Metal 3 sparse heaps and their textures, the resource state encoder, and Metal 4's placement
// sparse textures and buffers with the MTL4 queue's mapping updates. MTLSimDriver carries none of it (its resource
// state encoder is nil, its tile sizes zero); they go to metalhostd (vkmtl.m) and mtlvk where its mtlvk offers sparse
// resources (VKMTL_FEATURE_SPARSE; wire requests 76-79, commands 95-96):
// - MetalSerializer sends a heap descriptor's size, options and type only: a sparse heap's page size rides on its
//   size (vkmtl_sparse_heap_tag, vkmtl_sparse_shim.h);
// - a mapping change is an op of a carrier (vkmtl_sparse_carrier.h) that a compute encoder of the same command buffer
//   sends with setBytes at VKMTL_SPARSE_CARRIER_INDEX, after naming its objects with useResource / useHeap (an op
//   names them by that order); the encoder never dispatches;
// - a placement sparse texture or buffer is a sparse resource of a one-page sparse heap of its page size (a "carrier
//   heap" of the device; the app sees no heap): sparse with no memory of its own, its tiles take pages of the placement
//   heap an MTL4 mapping names;
// - tiles and mip tails are vkmtl_sparse_layout_of's from Apple's pixel format table (MTLPixelFormatGetInfoForDevice,
//   as MTLSimDriver reads it), as metalhostd sends them to mtlvk, which confirms them or refuses the texture.
// MTLSimDriver says nothing of the server's features: the first question makes the device's 16 KiB carrier heap, and
// sparse resources are offered when metalhostd made it.

static const void* k_sp_page = &k_sp_page;            // a sparse heap: its page size (bytes)
static const void* k_sp_placement = &k_sp_placement;  // a placement sparse texture or buffer: its page size (bytes)
static const void* k_sp_td_page = &k_sp_td_page;      // MTLTextureDescriptor.placementSparsePageSize (added here)
static const void* k_sp_hd_max = &k_sp_hd_max;        // MTLHeapDescriptor.maxCompatiblePlacementSparsePageSize (added)
static char k_sp_carrier[3];                          // a device's carrier heaps: 16, 64, 256 KiB pages

static uint64_t sp_num(id o, const void* key)
{
	CFNumberRef n = o ? (__bridge CFNumberRef)objc_getAssociatedObject(o, key) : NULL;
	int64_t v = 0;
	if (n && CFGetTypeID(n) == CFNumberGetTypeID()) CFNumberGetValue(n, kCFNumberSInt64Type, &v);
	return (uint64_t)v;
}

static void sp_set(id o, const void* key, uint64_t v)
{
	if (o) objc_setAssociatedObject(o, key, v ? m4_num(v) : nil, OBJC_ASSOCIATION_RETAIN);
}

static NSInteger sp_msg_q(id o, const char* sel)
{
	SEL s = sel_registerName(sel);
	return o && [o respondsToSelector:s] ? ((NSInteger(*)(id, SEL))objc_msgSend)(o, s) : 0;
}

// A pixel format's block from Apple's own table: bytes per block (+0x18), and for a block format (flags bit 10:
// compressed, or 4:2:2) the texels a block covers (+0x20, +0x28); other formats are one texel a block (metalhostd reads
// the same, vkmtl.m vk_format_block).
typedef struct {
	const char* name;
	uint32_t flags, pad;
	uint64_t q10, bytes, blockW, blockH, blockD;
} sp_pf_info;

static const char* sp_format_block(MTLPixelFormat f, uint32_t* bytes, uint32_t* bw, uint32_t* bh, int* block)
{
	static sp_pf_info (*info)(id, MTLPixelFormat);
	static dispatch_once_t once;
	dispatch_once(&once, ^{
		info = (sp_pf_info(*)(id, MTLPixelFormat))dlsym(RTLD_DEFAULT, "MTLPixelFormatGetInfoForDevice");
	});
	if (!info) return "Metal has no MTLPixelFormatGetInfoForDevice";
	sp_pf_info i = info(nil, f);
	*block = (i.flags & 0x400) != 0;
	*bytes = (uint32_t)i.bytes;
	*bw = *block ? (uint32_t)i.blockW : 1;
	*bh = *block ? (uint32_t)i.blockH : 1;
	if (!*bytes || !*bw || !*bh || *bytes > 256 || *bw > 16 || *bh > 16)
		return "a pixel format Metal's pixel format table gives no block size";
	return NULL;
}

static const char* sp_layout(MTLPixelFormat f, MTLTextureType type, NSUInteger w, NSUInteger h, NSUInteger mips,
                             NSUInteger samples, uint32_t page, vkmtl_sparse_layout* L)
{
	uint32_t bytes, bw, bh;
	int block;
	const char* why = sp_format_block(f, &bytes, &bw, &bh, &block);
	if (why) return why;
	return vkmtl_sparse_layout_of(bytes * (uint32_t)(samples ? samples : 1), bw, bh, w, h, (uint32_t)(mips ? mips : 1), page,
	                              block, type == MTLTextureType3D, L);
}

// MTLSimDriver gives metalhostd an uncompressed texture for a format the simulator decompresses (ASTC, ETC / EAC,
// PVRTC, ...: +[MTLSimTexture getDecompressedFormat:]): its tiles would not be the app's
static BOOL sp_decompressed(MTLPixelFormat f)
{
	Class c = CLS(MTLSimTexture);
	SEL s = sel_registerName("getDecompressedFormat:");
	if (!c || !class_respondsToSelector(object_getClass(c), s)) return NO;
	return ((NSUInteger(*)(id, SEL, NSUInteger))objc_msgSend)(c, s, f) != f;
}

// Why a sparse texture of descriptor d cannot be carried (NULL: it can), its layout in *L
static const char* sp_texture_refusal(MTLTextureDescriptor* d, uint32_t page, vkmtl_sparse_layout* L)
{
	if ([d storageMode] != MTLStorageModePrivate) return "a sparse texture that is not MTLStorageModePrivate";
	if (sp_decompressed([d pixelFormat]))
		return "a sparse texture of a pixel format the simulator decompresses (ASTC, ETC / EAC, PVRTC: metalhostd would "
		       "hold other tiles than the app's)";
	return sp_layout([d pixelFormat], [d textureType], [d width], [d height], [d mipmapLevelCount], [d sampleCount], page, L);
}

static void* (*orig_new_heap)(id, SEL, id);  // -[MTLSimDevice newHeapWithDescriptor:] (+1)

// The device's carrier heap of `page`-byte pages (nil: metalhostd makes no sparse heap); the 16 KiB one answers
// whether sparse resources are offered at all
static id sp_carrier(id dev, uint32_t page)
{
	int i = page == 16384 ? 0 : page == 65536 ? 1 : page == 262144 ? 2 : -1;
	if (i < 0 || !dev || !orig_new_heap) return nil;
	if (i > 0 && !sp_carrier(dev, 16384)) return nil;
	@synchronized(dev)
	{
		id h = objc_getAssociatedObject(dev, &k_sp_carrier[i]);
		if (h) return h == (__bridge id)kCFNull ? nil : h;
		MTLHeapDescriptor* d = [CLS(MTLHeapDescriptor) new];
		[d setType:MTLHeapTypeSparse];
		[d setStorageMode:MTLStorageModePrivate];
		[d setSparsePageSize:(MTLSparsePageSize)vkmtl_sparse_page_enum(page)];
		[d setSize:(NSUInteger)vkmtl_sparse_heap_tag(page, page)];
		h = (__bridge_transfer id)orig_new_heap(dev, @selector(newHeapWithDescriptor:), d);
		if (h) sp_set(h, k_sp_page, page);
		else if (i == 0)
			m4_say("note: metalhostd made no sparse heap (its mtlvk offers no sparse resources): sparse heaps, resource "
			       "state encoders and placement sparse resources are refused");
		objc_setAssociatedObject(dev, &k_sp_carrier[i], h ?: (__bridge id)kCFNull, OBJC_ASSOCIATION_RETAIN);
		return h;
	}
}

static BOOL sp_offered(id dev) { return sp_carrier(dev, 16384) != nil; }

// A texture's sparse page size (bytes): a placement sparse texture's, or its sparse heap's; 0 for other textures
static uint32_t sp_texture_page(id t)
{
	uint64_t p = sp_num(t, k_sp_placement);
	if (p) return (uint32_t)p;
	id h = t && [t respondsToSelector:@selector(heap)] ? [(id<MTLResource>)t heap] : nil;
	return h ? (uint32_t)sp_num(h, k_sp_page) : 0;
}

// ---------------------------------------------------------------------------------------------------------------
// The resource state encoder: a compute encoder of the command buffer that carries mapping changes and never dispatches

@interface X86SimResourceStateEncoder : X86SimMTL4Object <MTLResourceStateCommandEncoder> {
@public
	id<MTLComputeCommandEncoder> enc;
	id<MTLDevice> dev;
	NSString* _label;
	CFMutableDictionaryRef uses;  // object -> its use index + 1 (keys retained)
	uint32_t nuse;
	vkmtl_sparse_carrier car;
	BOOL ended;
}
@end

@implementation X86SimResourceStateEncoder
- (instancetype)initWithEncoder:(id<MTLComputeCommandEncoder>)e device:(id<MTLDevice>)d
{
	if (!(self = [super init])) return nil;
	enc = e;
	dev = d;
	uses = CFDictionaryCreateMutable(NULL, 0, &kCFTypeDictionaryKeyCallBacks, NULL);
	vkmtl_sparse_carrier_reset(&car);
	return self;
}
- (void)dealloc
{
	if (uses) CFRelease(uses);
}
- (id<MTLDevice>)device { return dev; }
- (NSString*)label { return _label; }
- (void)setLabel:(NSString*)l
{
	_label = [l copy];
	[enc setLabel:l];
}
- (void)pushDebugGroup:(NSString*)s { [enc pushDebugGroup:s]; }
- (void)popDebugGroup { [enc popDebugGroup]; }
- (void)insertDebugSignpost:(NSString*)s { [enc insertDebugSignpost:s]; }
// the use index of o, named once per encoder (useHeap: for a heap, useResource:usage: otherwise)
- (uint32_t)use:(id)o heap:(BOOL)heap
{
	if (!o || ended) return VKMTL_SPARSE_CARRIER_NONE;
	uintptr_t v = (uintptr_t)CFDictionaryGetValue(uses, (__bridge const void*)o);
	if (v) return (uint32_t)(v - 1);
	if (heap) [enc useHeap:o];
	else [enc useResource:o usage:MTLResourceUsageRead | MTLResourceUsageWrite];
	CFDictionarySetValue(uses, (__bridge const void*)o, (const void*)(uintptr_t)(nuse + 1));
	return nuse++;
}
- (void)flush
{
	if (!car.head.count) return;
	[enc setBytes:&car length:vkmtl_sparse_carrier_bytes(&car) atIndex:VKMTL_SPARSE_CARRIER_INDEX];
	vkmtl_sparse_carrier_reset(&car);
}
// the next op of the carrier (NULL once the encoder ended)
- (vkmtl_sparse_carrier_op*)op:(uint32_t)kind mode:(NSUInteger)mode
{
	if (ended) return NULL;
	vkmtl_sparse_carrier_op* o = vkmtl_sparse_carrier_add(&car, kind, (uint32_t)mode);
	if (!o) {
		[self flush];
		o = vkmtl_sparse_carrier_add(&car, kind, (uint32_t)mode);
	}
	return o;
}
// A change that cannot be carried: a line on stderr, and an op metalhostd refuses, which fails the command buffer
// (its work would read other memory than the app's)
- (void)refuse:(const char*)what why:(const char*)why
{
	m4_say("refused: %s: %s (its command buffer fails)", what, why);
	[self op:VKMTL_SPARSE_OP_REFUSED mode:0];
}
// A Metal 3 mapping names textures of sparse heaps (a placement sparse texture maps through an MTL4 queue)
- (BOOL)metal3:(id<MTLTexture>)t what:(const char*)what
{
	if (sp_num(t, k_sp_placement))
		[self refuse:what why:"a placement sparse texture (an MTL4 queue's updateTextureMappings:heap:operations:count: maps it)"];
	else if (t && !sp_texture_page(t)) [self refuse:what why:"a texture that is not sparse"];
	else return t != nil;
	return NO;
}
- (void)texture:(id<MTLTexture>)t mode:(MTLSparseTextureMappingMode)m region:(MTLRegion)r level:(NSUInteger)l slice:(NSUInteger)s
{
	if (![self metal3:t what:"updateTextureMapping"]) return;
	uint32_t target = [self use:t heap:NO];
	vkmtl_sparse_carrier_op* o = [self op:VKMTL_SPARSE_OP_TEXTURE_UPDATE mode:m];
	if (!o) return;
	o->target = target;
	o->level = (uint32_t)l;
	o->slice = (uint32_t)s;
	uint64_t reg[6] = {r.origin.x, r.origin.y, r.origin.z, r.size.width, r.size.height, r.size.depth};
	memcpy(o->region, reg, sizeof reg);
}
- (void)updateTextureMappings:(id<MTLTexture>)t
                         mode:(const MTLSparseTextureMappingMode)m
                      regions:(const MTLRegion*)regions
                    mipLevels:(const NSUInteger*)levels
                       slices:(const NSUInteger*)slices
                   numRegions:(NSUInteger)n
{
	for (NSUInteger i = 0; i < n; i++) [self texture:t mode:m region:regions[i] level:levels[i] slice:slices[i]];
}
- (void)updateTextureMapping:(id<MTLTexture>)t
                        mode:(const MTLSparseTextureMappingMode)m
                      region:(const MTLRegion)r
                    mipLevel:(const NSUInteger)l
                       slice:(const NSUInteger)s
{
	[self texture:t mode:m region:r level:l slice:s];
}
// the indirect buffer is Apple's (a mapping count, then that many MTLMapIndirectArguments), read by mtlvk on the GPU
// timeline
- (void)updateTextureMapping:(id<MTLTexture>)t
                        mode:(const MTLSparseTextureMappingMode)m
              indirectBuffer:(id<MTLBuffer>)b
        indirectBufferOffset:(NSUInteger)off
{
	if (![self metal3:t what:"updateTextureMapping:mode:indirectBuffer:indirectBufferOffset:"]) return;
	if (!b) {
		[self refuse:"updateTextureMapping:mode:indirectBuffer:indirectBufferOffset:" why:"no indirect buffer"];
		return;
	}
	uint32_t target = [self use:t heap:NO], source = [self use:b heap:NO];
	vkmtl_sparse_carrier_op* o = [self op:VKMTL_SPARSE_OP_TEXTURE_INDIRECT mode:m];
	if (!o) return;
	o->target = target;
	o->source = source;
	o->indirectOffset = off;
}
- (void)moveTextureMappingsFromTexture:(id<MTLTexture>)src
                           sourceSlice:(NSUInteger)ss
                           sourceLevel:(NSUInteger)sl
                          sourceOrigin:(MTLOrigin)so
                            sourceSize:(MTLSize)sz
                             toTexture:(id<MTLTexture>)dst
                      destinationSlice:(NSUInteger)ds
                      destinationLevel:(NSUInteger)dl
                     destinationOrigin:(MTLOrigin)dorg
{
	const char* what = "moveTextureMappingsFromTexture:...toTexture:...";
	if (![self metal3:src what:what] || ![self metal3:dst what:what]) return;
	uint32_t source = [self use:src heap:NO], target = [self use:dst heap:NO];
	vkmtl_sparse_carrier_op* o = [self op:VKMTL_SPARSE_OP_TEXTURE_MOVE mode:0];
	if (!o) return;
	o->target = target;
	o->source = source;
	o->level = (uint32_t)dl;
	o->slice = (uint32_t)ds;
	o->srcLevel = (uint32_t)sl;
	o->srcSlice = (uint32_t)ss;
	uint64_t reg[6] = {so.x, so.y, so.z, sz.width, sz.height, sz.depth};
	memcpy(o->region, reg, sizeof reg);
	o->origin[0] = dorg.x;
	o->origin[1] = dorg.y;
	o->origin[2] = dorg.z;
}
// fences stay in order with the mapping changes around them
- (void)updateFence:(id<MTLFence>)f
{
	[self flush];
	[enc updateFence:f];
}
- (void)waitForFence:(id<MTLFence>)f
{
	[self flush];
	[enc waitForFence:f];
}
// iOS 26's stage barrier, in order with the mapping changes around it: the compute encoder carries it to mtlvk
- (void)barrierAfterQueueStages:(MTLStages)after beforeStages:(MTLStages)before
{
	if (ended) return;
	[self flush];
	if ([enc respondsToSelector:_cmd]) [enc barrierAfterQueueStages:after beforeStages:before];
	else [self refuse:"barrierAfterQueueStages:beforeStages:" why:"its compute encoder has no queue barrier to carry it"];
}
- (void)endEncoding
{
	if (ended) return;
	[self flush];
	ended = YES;
	[enc endEncoding];
}
@end

// A compute encoder of cb wrapped to carry mapping changes (nil: cb made none)
static X86SimResourceStateEncoder* sp_encoder_of(id<MTLCommandBuffer> cb)
{
	id<MTLComputeCommandEncoder> e = [cb computeCommandEncoder];
	return e ? [[X86SimResourceStateEncoder alloc] initWithEncoder:e device:[cb device]] : nil;
}

// Why an MTL4 mapping update cannot name r (a placement sparse `kind`) or h (a placement heap, or none); nil: it can
static NSString* sp_placement_refusal(id r, const char* kind)
{
	if (!r) return m4_str("no %s", kind);
	if (!sp_num(r, k_sp_placement))
		return m4_str("a %s that is not a placement sparse %s (made with a placementSparsePageSize)", kind, kind);
	return nil;
}

static NSString* sp_heap_refusal(id<MTLHeap> h)
{
	return h && [h type] != MTLHeapTypePlacement ? @"a heap that is not an MTLHeapTypePlacement heap" : nil;
}

// A resource state encoder over a compute encoder of cb (nil and a line on stderr where sparse is not offered)
static id sp_state_encoder(id<MTLCommandBuffer> cb, const char* what)
{
	id<MTLDevice> dev = [cb device];
	if (!sp_offered(dev)) {
		m4_say("refused: %s: metalhostd's mtlvk offers no sparse resources", what);
		return nil;
	}
	X86SimResourceStateEncoder* e = sp_encoder_of(cb);
	if (!e) m4_say("refused: %s: the command buffer made no compute encoder to carry it", what);
	return e;
}

static id cb_state_encoder(id self, SEL _cmd)
{
	(void)_cmd;
	return sp_state_encoder(self, "resourceStateCommandEncoder");
}

static id cb_state_encoder_d(id self, SEL _cmd, MTLResourceStatePassDescriptor* d)
{
	(void)_cmd;
	MTLResourceStatePassSampleBufferAttachmentDescriptorArray* a = d ? [d sampleBufferAttachments] : nil;
	for (NSUInteger i = 0; a && i < 4; i++) {
		if ([[a objectAtIndexedSubscript:i] sampleBuffer]) {
			m4_say("refused: resourceStateCommandEncoderWithDescriptor: with counter sample buffers (counter sampling is "
			       "not carried)");
			return nil;
		}
	}
	return sp_state_encoder(self, "resourceStateCommandEncoderWithDescriptor:");
}

// -[MTLSimDevice newHeapWithDescriptor:]: a sparse heap's page size rides on its size
static void* sp_new_heap(id self, SEL _cmd, MTLHeapDescriptor* d)
{
	if (!d || [d type] != MTLHeapTypeSparse) return orig_new_heap(self, _cmd, d);
	NSInteger e = [d sparsePageSize];
	uint32_t page = e ? vkmtl_sparse_page_bytes(e) : 16384;
	if (!page) {
		m4_say("refused: a sparse heap of sparsePageSize %ld (not MTLSparsePageSize16, 64 or 256)", (long)e);
		return NULL;
	}
	if (!sp_offered(self)) {
		m4_say("refused: a sparse heap (newHeapWithDescriptor: MTLHeapTypeSparse): metalhostd's mtlvk offers no sparse "
		       "resources");
		return NULL;
	}
	MTLHeapDescriptor* t = [d copy];
	[t setSize:(NSUInteger)vkmtl_sparse_heap_tag([d size], page)];
	void* h = orig_new_heap(self, _cmd, t);
	if (h) sp_set((__bridge id)h, k_sp_page, page);
	return h;
}

// -[MTLSimHeap newTextureWithDescriptor:] of a sparse heap: refused where metalhostd would hold other tiles
static void* (*orig_heap_tex)(id, SEL, id);
static void* sp_heap_tex(id self, SEL _cmd, MTLTextureDescriptor* d)
{
	if (d && sp_msg_q(d, "placementSparsePageSize")) {
		m4_say("refused: a texture of placementSparsePageSize from a heap (-[MTLDevice newTextureWithDescriptor:] makes "
		       "placement sparse textures)");
		return NULL;
	}
	uint32_t page = (uint32_t)sp_num(self, k_sp_page);
	if (d && page) {
		vkmtl_sparse_layout L;
		const char* why = sp_texture_refusal(d, page, &L);
		if (why) {
			m4_say("refused: sparse heap texture (format %lu %lux%lu, %lu levels, %u KiB pages): %s", (unsigned long)[d pixelFormat],
			       (unsigned long)[d width], (unsigned long)[d height], (unsigned long)[d mipmapLevelCount], page / 1024, why);
			return NULL;
		}
	}
	return orig_heap_tex(self, _cmd, d);
}

// MTLSimTexture / MTLSimBuffer: a placement sparse one has no heap the app sees; sparse textures' tails and tiers
static id (*orig_res_heap)(id, SEL);
static id sp_res_heap(id self, SEL _cmd)
{
	if (sp_num(self, k_sp_placement)) return nil;
	return orig_res_heap(self, _cmd);
}

static BOOL (*orig_tex_sparse)(id, SEL);
static BOOL sp_tex_sparse(id self, SEL _cmd)
{
	if (sp_num(self, k_sp_placement)) return YES;
	return orig_tex_sparse ? orig_tex_sparse(self, _cmd) : NO;
}

static BOOL sp_tex_layout(id t, vkmtl_sparse_layout* L)
{
	uint32_t page = sp_texture_page(t);
	if (!page) return NO;
	id<MTLTexture> x = t;
	return sp_layout([x pixelFormat], [x textureType], [x width], [x height], [x mipmapLevelCount], [x sampleCount], page, L) == NULL;
}

static NSUInteger (*orig_first_tail)(id, SEL);
static NSUInteger sp_first_tail(id self, SEL _cmd)
{
	vkmtl_sparse_layout L;
	if (sp_tex_layout(self, &L)) return L.firstMipmapInTail;
	return orig_first_tail ? orig_first_tail(self, _cmd) : [(id<MTLTexture>)self mipmapLevelCount];
}

static NSUInteger (*orig_tail_size)(id, SEL);
static NSUInteger sp_tail_size(id self, SEL _cmd)
{
	vkmtl_sparse_layout L;
	if (sp_tex_layout(self, &L)) return (NSUInteger)L.tailBytes;
	return orig_tail_size ? orig_tail_size(self, _cmd) : 0;
}

static NSInteger sp_tex_tier(id self, SEL _cmd)
{
	(void)_cmd;
	return sp_texture_page(self) ? 1 /* MTLTextureSparseTier1 */ : 0;
}

static NSInteger sp_buf_tier(id self, SEL _cmd)
{
	(void)_cmd;
	return sp_num(self, k_sp_placement) ? 1 /* MTLBufferSparseTier1 */ : 0;
}

// MTLSimDevice's sparse queries
static MTLSize sp_tile(id dev, MTLTextureType t, MTLPixelFormat f, NSUInteger n, uint32_t page)
{
	vkmtl_sparse_layout L;
	if (!page || !sp_offered(dev) || sp_layout(f, t, 1 << 15, 1 << 15, 1, n, page, &L)) return MTLSizeMake(0, 0, 0);
	return MTLSizeMake(L.tileW, L.tileH, 1);
}

static MTLSize dev_tile(id self, SEL _cmd, MTLTextureType t, MTLPixelFormat f, NSUInteger n)
{
	(void)_cmd;
	return sp_tile(self, t, f, n, 16384);
}

static MTLSize dev_tile_p(id self, SEL _cmd, MTLTextureType t, MTLPixelFormat f, NSUInteger n, MTLSparsePageSize p)
{
	(void)_cmd;
	return sp_tile(self, t, f, n, vkmtl_sparse_page_bytes(p));
}

static NSUInteger dev_tile_bytes(id self, SEL _cmd)
{
	(void)_cmd;
	return sp_offered(self) ? 16384 : 0;
}

static NSUInteger dev_tile_bytes_p(id self, SEL _cmd, MTLSparsePageSize p)
{
	(void)_cmd;
	return sp_offered(self) ? vkmtl_sparse_page_bytes(p) : 0;
}

static BOOL dev_sparse_offered(id self, SEL _cmd)
{
	(void)_cmd;
	return sp_offered(self);
}

// tile regions from pixel regions (outward: every tile a pixel touches; inward: the tiles wholly inside), and back
static void dev_pixel_to_tile(id self, SEL _cmd, const MTLRegion* px, MTLRegion* tiles, MTLSize ts,
                              MTLSparseTextureRegionAlignmentMode mode, NSUInteger n)
{
	(void)self, (void)_cmd;
	NSUInteger t[3] = {ts.width ? ts.width : 1, ts.height ? ts.height : 1, ts.depth ? ts.depth : 1};
	for (NSUInteger i = 0; i < n; i++) {
		NSUInteger o[3] = {px[i].origin.x, px[i].origin.y, px[i].origin.z};
		NSUInteger s[3] = {px[i].size.width, px[i].size.height, px[i].size.depth};
		NSUInteger lo[3], hi[3];
		for (int k = 0; k < 3; k++) {
			if (mode == MTLSparseTextureRegionAlignmentModeInward) {
				lo[k] = (o[k] + t[k] - 1) / t[k];
				hi[k] = (o[k] + s[k]) / t[k];
			} else {
				lo[k] = o[k] / t[k];
				hi[k] = (o[k] + s[k] + t[k] - 1) / t[k];
			}
			if (hi[k] < lo[k]) hi[k] = lo[k];
		}
		tiles[i] = MTLRegionMake3D(lo[0], lo[1], lo[2], hi[0] - lo[0], hi[1] - lo[1], hi[2] - lo[2]);
	}
}

static void dev_tile_to_pixel(id self, SEL _cmd, const MTLRegion* tiles, MTLRegion* px, MTLSize ts, NSUInteger n)
{
	(void)self, (void)_cmd;
	for (NSUInteger i = 0; i < n; i++)
		px[i] = MTLRegionMake3D(tiles[i].origin.x * ts.width, tiles[i].origin.y * ts.height, tiles[i].origin.z * ts.depth,
		                        tiles[i].size.width * ts.width, tiles[i].size.height * ts.height, tiles[i].size.depth * ts.depth);
}

// Metal 4's placement sparse resources: MTLTextureDescriptor.placementSparsePageSize and
// MTLHeapDescriptor.maxCompatiblePlacementSparsePageSize, which the runtime's Metal lacks (kept with the descriptor
// and its copies)
static NSInteger td_page(id self, SEL _cmd)
{
	(void)_cmd;
	return (NSInteger)sp_num(self, k_sp_td_page);
}

static void td_set_page(id self, SEL _cmd, NSInteger p)
{
	(void)_cmd;
	sp_set(self, k_sp_td_page, (uint64_t)p);
}

static NSInteger hd_max(id self, SEL _cmd)
{
	(void)_cmd;
	return (NSInteger)sp_num(self, k_sp_hd_max);
}

static void hd_set_max(id self, SEL _cmd, NSInteger p)
{
	(void)_cmd;
	sp_set(self, k_sp_hd_max, (uint64_t)p);
}

static void* (*orig_td_copy)(id, SEL, void*);
static void* td_copy(id self, SEL _cmd, void* zone)
{
	void* c = orig_td_copy(self, _cmd, zone);
	if (c) sp_set((__bridge id)c, k_sp_td_page, sp_num(self, k_sp_td_page));
	return c;
}

static void* (*orig_hd_copy)(id, SEL, void*);
static void* hd_copy(id self, SEL _cmd, void* zone)
{
	void* c = orig_hd_copy(self, _cmd, zone);
	if (c) sp_set((__bridge id)c, k_sp_hd_max, sp_num(self, k_sp_hd_max));
	return c;
}

// A placement sparse texture (-[MTLSimDevice newTextureWithDescriptor:] of a placementSparsePageSize): a sparse
// texture of the device's carrier heap of that page size
static void* (*orig_dev_tex)(id, SEL, id);
static void* sp_dev_tex(id self, SEL _cmd, MTLTextureDescriptor* d)
{
	NSInteger e = d ? sp_msg_q(d, "placementSparsePageSize") : 0;
	if (!e) return orig_dev_tex(self, _cmd, d);
	uint32_t page = vkmtl_sparse_page_bytes(e);
	vkmtl_sparse_layout L;
	const char* why = !page ? "placementSparsePageSize is not MTLSparsePageSize16, 64 or 256" : sp_texture_refusal(d, page, &L);
	id heap = why ? nil : sp_carrier(self, page);
	if (!why && !heap) why = "metalhostd's mtlvk offers no sparse resources";
	if (why) {
		m4_say("refused: placement sparse texture (format %lu %lux%lu, %lu levels, placementSparsePageSize %ld): %s",
		       (unsigned long)[d pixelFormat], (unsigned long)[d width], (unsigned long)[d height],
		       (unsigned long)[d mipmapLevelCount], (long)e, why);
		return NULL;
	}
	MTLTextureDescriptor* c = [d copy];
	((void (*)(id, SEL, NSInteger))objc_msgSend)(c, sel_registerName("setPlacementSparsePageSize:"), 0);
	[c setCpuCacheMode:[heap cpuCacheMode]];
	[c setHazardTrackingMode:[heap hazardTrackingMode]];
	id<MTLTexture> t = [heap newTextureWithDescriptor:c];
	if (!t) {
		m4_say("refused: placement sparse texture (format %lu %lux%lu, %lu levels, placementSparsePageSize %ld): metalhostd "
		       "made none (its log says why)",
		       (unsigned long)[d pixelFormat], (unsigned long)[d width], (unsigned long)[d height],
		       (unsigned long)[d mipmapLevelCount], (long)e);
		return NULL;
	}
	sp_set(t, k_sp_placement, page);
	return (__bridge_retained void*)t;
}

// ---------------------------------------------------------------------------------------------------------------
// Commit feedback, the queue

@interface X86SimMTL4Feedback : NSObject <MTL4CommitFeedback> {
@public
	NSError* _error;
	CFTimeInterval _start, _end;
}
@end

@implementation X86SimMTL4Feedback
- (NSError*)error { return _error; }
- (CFTimeInterval)GPUStartTime { return _start; }
- (CFTimeInterval)GPUEndTime { return _end; }
@end

static const void* k_drawable_cb = &k_drawable_cb;
static void (*orig_present)(id, SEL);

@interface X86SimMTL4CommandQueue : X86SimMTL4Object <MTL4CommandQueue> {
@public
	id<MTLDevice> _device;
	NSString* _label;
	dispatch_queue_t feedback;
	id<MTLCommandQueue> q3;
	NSMutableArray* sets;
	pthread_mutex_t mu;
	uint64_t commits;
	NSString* sparseRefusal;  // a refused mapping update: the queue's later commits are refused
}
@end

static void hook_present_of(id drawable);

@implementation X86SimMTL4CommandQueue
- (instancetype)initWithDevice:(id<MTLDevice>)dev descriptor:(MTL4CommandQueueDescriptor*)d
{
	if (!(self = [super init])) return nil;
	_device = dev;
	_label = [[d label] copy];
	feedback = d ? [d feedbackQueue] : nil;
	q3 = [dev newCommandQueue];
	if (!q3) return nil;
	if (_label) [q3 setLabel:_label];
	sets = m4_array();
	pthread_mutex_init(&mu, NULL);
	return self;
}
- (id<MTLDevice>)device { return _device; }
- (NSString*)label { return _label; }
- (void)commit:(const id<MTL4CommandBuffer> __unsafe_unretained*)cbs count:(NSUInteger)n
{
	[self commit:cbs count:n options:nil];
}
- (void)commit:(const id<MTL4CommandBuffer> __unsafe_unretained*)cbs count:(NSUInteger)n options:(MTL4CommitOptions*)o
{
	NSArray* handlers = nil;
	if (o && [(id)o respondsToSelector:@selector(x86sim_feedbackHandlers)])
		handlers = ((id(*)(id, SEL))objc_msgSend)(o, @selector(x86sim_feedbackHandlers));
	pthread_mutex_lock(&mu);
	uint64_t no = ++commits;
	id<MTLCommandBuffer> cb = [q3 commandBuffer];
	X86SimMTL4Replay* r = [X86SimMTL4Replay new];
	r->dev = _device;
	r->cb = cb;
	if (sparseRefusal) rp_fail(r, m4_str("an earlier sparse mapping update of the queue was refused (%s)", [sparseRefusal UTF8String]));
	NSMutableArray* all = [sets mutableCopy];
	for (NSUInteger i = 0; i < n; i++) {
		X86SimMTL4CommandBuffer* c = (X86SimMTL4CommandBuffer*)cbs[i];
		if (![(id)c isKindOfClass:[X86SimMTL4CommandBuffer class]]) {
			rp_fail(r, @"a command buffer from another device");
			break;
		}
		if (c->open) {
			rp_fail(r, @"commit of a command buffer before its endCommandBuffer");
			break;
		}
		if (c->refusal) {
			rp_fail(r, c->refusal);
			break;
		}
		[all addObjectsFromArray:c->sets];
	}
	if (!r->err && [all count]) {
		NSUInteger k = [all count];
		__unsafe_unretained id* v = (__unsafe_unretained id*)calloc(k, sizeof(id));
		for (NSUInteger i = 0; i < k; i++) v[i] = [all objectAtIndex:i];
		if ([(id)cb respondsToSelector:@selector(useResidencySets:count:)]) [cb useResidencySets:v count:k];
		else rp_fail(r, @"residency sets are off (X86SIM_METAL_RESIDENCY=0): Metal 4 needs them");
		free(v);
	}
	for (NSUInteger i = 0; i < n && !r->err; i++) {
		X86SimMTL4CommandBuffer* c = (X86SimMTL4CommandBuffer*)cbs[i];
		if (c->_label && !cb.label) [cb setLabel:c->_label];
		for (m4_op op in c->ops) {
			op(r);
			if (r->err) break;
		}
		if (!r->err && r->kind != ENC_NONE) rp_end(r);
	}
	NSString* err = r->err;
	if (err && r->enc) rp_end(r);
	dispatch_queue_t fq = feedback ?: dispatch_get_global_queue(QOS_CLASS_DEFAULT, 0);
	if (m4_log) m4_say("commit %llu: %lu command buffer(s)%s%s", (unsigned long long)no, (unsigned long)n, err ? ", refused: " : "", err ? [err UTF8String] : "");
	if (err) {
		pthread_mutex_unlock(&mu);
		m4_say("refused: commit %llu runs none of its %lu command buffer(s): %s", (unsigned long long)no, (unsigned long)n, [err UTF8String]);
		X86SimMTL4Feedback* f = [X86SimMTL4Feedback new];
		f->_error = m4_error(2, m4_str("x86Sim Metal 4: %s", [err UTF8String]));
		for (id h in handlers) dispatch_async(fq, ^{ ((MTL4CommitFeedbackHandler)h)(f); });
		return;
	}
	if ([handlers count]) {
		[cb addCompletedHandler:^(id<MTLCommandBuffer> c) {
			X86SimMTL4Feedback* f = [X86SimMTL4Feedback new];
			f->_error = m4_commit_error([c error]);
			f->_start = [c GPUStartTime];
			f->_end = [c GPUEndTime];
			for (id h in handlers) dispatch_async(fq, ^{ ((MTL4CommitFeedbackHandler)h)(f); });
		}];
	}
	[cb commit];
	pthread_mutex_unlock(&mu);
}
- (void)signalEvent:(id<MTLEvent>)ev value:(uint64_t)v
{
	pthread_mutex_lock(&mu);
	id<MTLCommandBuffer> cb = [q3 commandBuffer];
	[cb encodeSignalEvent:ev value:v];
	[cb commit];
	pthread_mutex_unlock(&mu);
}
- (void)waitForEvent:(id<MTLEvent>)ev value:(uint64_t)v
{
	pthread_mutex_lock(&mu);
	id<MTLCommandBuffer> cb = [q3 commandBuffer];
	[cb encodeWaitForEvent:ev value:v];
	[cb commit];
	pthread_mutex_unlock(&mu);
}
// The drawable is presented after the work committed before signalDrawable: its -present (from the app) commits a
// Metal 3 command buffer of this queue that presents it.
- (void)signalDrawable:(id<MTLDrawable>)d
{
	if (!d) return;
	hook_present_of(d);
	pthread_mutex_lock(&mu);
	id<MTLCommandBuffer> cb = [q3 commandBuffer];
	pthread_mutex_unlock(&mu);
	objc_setAssociatedObject(d, k_drawable_cb, cb, OBJC_ASSOCIATION_RETAIN);
	(void)self;
}
- (void)waitForDrawable:(id<MTLDrawable>)d {}
- (void)addResidencySet:(id<MTLResidencySet>)s
{
	pthread_mutex_lock(&mu);
	if (s && ![sets containsObject:s]) [sets addObject:s];
	pthread_mutex_unlock(&mu);
}
- (void)addResidencySets:(const id<MTLResidencySet> __unsafe_unretained*)s count:(NSUInteger)n
{
	for (NSUInteger i = 0; i < n; i++) [self addResidencySet:s[i]];
}
- (void)removeResidencySet:(id<MTLResidencySet>)s
{
	pthread_mutex_lock(&mu);
	if (s) [sets removeObject:s];
	pthread_mutex_unlock(&mu);
}
- (void)removeResidencySets:(const id<MTLResidencySet> __unsafe_unretained*)s count:(NSUInteger)n
{
	for (NSUInteger i = 0; i < n; i++) [self removeResidencySet:s[i]];
}
// Mapping updates of placement sparse textures and buffers: a Metal 3 command buffer of the queue's own Metal 3 queue,
// committed in queue order, whose compute encoder carries them (X86SimResourceStateEncoder). Their tiles and heap
// offsets are in the resource's placementSparsePageSize; metalhostd checks the heap pages against the heap and what it
// placed. An update that cannot be carried sends none of its operations (its command buffer carries a refused op, so
// metalhostd logs and fails it too), and the queue refuses its later commits (their work would read other memory than
// the app's); so does one metalhostd refuses, once its command buffer is done.
- (void)sparse:(const char*)what count:(NSUInteger)n ops:(NSString* (^)(X86SimResourceStateEncoder*))ops
{
	if (!n) return;
	pthread_mutex_lock(&mu);
	NSString* why = nil;
	id<MTLCommandBuffer> cb = nil;
	X86SimResourceStateEncoder* e = nil;
	if (!sp_offered(_device)) why = @"metalhostd's mtlvk offers no sparse resources";
	else if (!(cb = [q3 commandBuffer])) why = @"the queue made no Metal 3 command buffer";
	else if (!(e = sp_encoder_of(cb))) why = @"the command buffer made no compute encoder to carry it";
	else why = ops(e);
	if (why) {
		if (e) {
			[e op:VKMTL_SPARSE_OP_REFUSED mode:0];
			[e endEncoding];
			[cb commit];
		}
		if (!sparseRefusal) sparseRefusal = m4_str("%s: %s", what, [why UTF8String]);
		pthread_mutex_unlock(&mu);
		m4_say("refused: %s: %s (none of its %lu operations is sent; the queue refuses its later commits)", what,
		       [why UTF8String], (unsigned long)n);
		return;
	}
	[e endEncoding];
	if (_label) [cb setLabel:_label];
	__weak X86SimMTL4CommandQueue* wq = self;
	[cb addCompletedHandler:^(id<MTLCommandBuffer> c) {
		NSError* err = [c error];
		X86SimMTL4CommandQueue* q = wq;
		if (!err || !q) return;
		NSString* s = m4_str("%s: metalhostd refused it (%s)", what, [[err localizedDescription] UTF8String]);
		m4_say("refused: %s (the queue refuses its later commits)", [s UTF8String]);
		pthread_mutex_lock(&q->mu);
		if (!q->sparseRefusal) q->sparseRefusal = s;
		pthread_mutex_unlock(&q->mu);
	}];
	[cb commit];
	pthread_mutex_unlock(&mu);
}
- (void)updateTextureMappings:(id<MTLTexture>)t heap:(id<MTLHeap>)h operations:(const MTL4UpdateSparseTextureMappingOperation*)o count:(NSUInteger)n
{
	[self sparse:"updateTextureMappings:heap:operations:count:" count:n ops:^NSString*(X86SimResourceStateEncoder* e) {
		NSString* why = sp_placement_refusal(t, "texture") ?: sp_heap_refusal(h);
		for (NSUInteger i = 0; i < n && !why; i++) {
			if ((NSUInteger)o[i].mode > MTLSparseTextureMappingModeUnmap) why = m4_str("operation %lu: mapping mode %ld", (unsigned long)i, (long)o[i].mode);
			else if (o[i].mode == MTLSparseTextureMappingModeMap && !h) why = m4_str("operation %lu maps tiles of no heap", (unsigned long)i);
		}
		if (why) return why;
		uint32_t ti = [e use:t heap:NO], hi = [e use:h heap:YES];
		for (NSUInteger i = 0; i < n; i++) {
			vkmtl_sparse_carrier_op* p = [e op:VKMTL_SPARSE_OP_TEXTURE_UPDATE mode:o[i].mode];
			p->target = ti;
			if (o[i].mode == MTLSparseTextureMappingModeMap) {
				p->heap = hi;
				p->page = o[i].heapOffset;
			}
			p->level = (uint32_t)o[i].textureLevel;
			p->slice = (uint32_t)o[i].textureSlice;
			MTLRegion r = o[i].textureRegion;
			uint64_t reg[6] = {r.origin.x, r.origin.y, r.origin.z, r.size.width, r.size.height, r.size.depth};
			memcpy(p->region, reg, sizeof reg);
		}
		return nil;
	}];
}
- (void)copyTextureMappingsFromTexture:(id<MTLTexture>)s toTexture:(id<MTLTexture>)d operations:(const MTL4CopySparseTextureMappingOperation*)o count:(NSUInteger)n
{
	[self sparse:"copyTextureMappingsFromTexture:toTexture:operations:count:" count:n ops:^NSString*(X86SimResourceStateEncoder* e) {
		NSString* why = sp_placement_refusal(s, "texture") ?: sp_placement_refusal(d, "texture");
		if (!why && sp_num(s, k_sp_placement) != sp_num(d, k_sp_placement)) why = @"textures of different placementSparsePageSize";
		if (why) return why;
		uint32_t si = [e use:s heap:NO], di = [e use:d heap:NO];
		for (NSUInteger i = 0; i < n; i++) {
			vkmtl_sparse_carrier_op* p = [e op:VKMTL_SPARSE_OP_TEXTURE_COPY mode:0];
			p->source = si;
			p->target = di;
			p->srcLevel = (uint32_t)o[i].sourceLevel;
			p->srcSlice = (uint32_t)o[i].sourceSlice;
			p->level = (uint32_t)o[i].destinationLevel;
			p->slice = (uint32_t)o[i].destinationSlice;
			MTLRegion r = o[i].sourceRegion;
			uint64_t reg[6] = {r.origin.x, r.origin.y, r.origin.z, r.size.width, r.size.height, r.size.depth};
			memcpy(p->region, reg, sizeof reg);
			p->origin[0] = o[i].destinationOrigin.x;
			p->origin[1] = o[i].destinationOrigin.y;
			p->origin[2] = o[i].destinationOrigin.z;
		}
		return nil;
	}];
}
- (void)updateBufferMappings:(id<MTLBuffer>)b heap:(id<MTLHeap>)h operations:(const MTL4UpdateSparseBufferMappingOperation*)o count:(NSUInteger)n
{
	[self sparse:"updateBufferMappings:heap:operations:count:" count:n ops:^NSString*(X86SimResourceStateEncoder* e) {
		NSString* why = sp_placement_refusal(b, "buffer") ?: sp_heap_refusal(h);
		for (NSUInteger i = 0; i < n && !why; i++) {
			if ((NSUInteger)o[i].mode > MTLSparseTextureMappingModeUnmap) why = m4_str("operation %lu: mapping mode %ld", (unsigned long)i, (long)o[i].mode);
			else if (o[i].mode == MTLSparseTextureMappingModeMap && !h) why = m4_str("operation %lu maps tiles of no heap", (unsigned long)i);
		}
		if (why) return why;
		uint32_t bi = [e use:b heap:NO], hi = [e use:h heap:YES];
		for (NSUInteger i = 0; i < n; i++) {
			vkmtl_sparse_carrier_op* p = [e op:VKMTL_SPARSE_OP_BUFFER_UPDATE mode:o[i].mode];
			p->target = bi;
			if (o[i].mode == MTLSparseTextureMappingModeMap) {
				p->heap = hi;
				p->page = o[i].heapOffset;
			}
			p->region[0] = o[i].bufferRange.location;
			p->region[1] = o[i].bufferRange.length;
		}
		return nil;
	}];
}
- (void)copyBufferMappingsFromBuffer:(id<MTLBuffer>)s toBuffer:(id<MTLBuffer>)d operations:(const MTL4CopySparseBufferMappingOperation*)o count:(NSUInteger)n
{
	[self sparse:"copyBufferMappingsFromBuffer:toBuffer:operations:count:" count:n ops:^NSString*(X86SimResourceStateEncoder* e) {
		NSString* why = sp_placement_refusal(s, "buffer") ?: sp_placement_refusal(d, "buffer");
		if (!why && sp_num(s, k_sp_placement) != sp_num(d, k_sp_placement)) why = @"buffers of different placementSparsePageSize";
		if (why) return why;
		uint32_t si = [e use:s heap:NO], di = [e use:d heap:NO];
		for (NSUInteger i = 0; i < n; i++) {
			vkmtl_sparse_carrier_op* p = [e op:VKMTL_SPARSE_OP_BUFFER_COPY mode:0];
			p->source = si;
			p->target = di;
			p->region[0] = o[i].sourceRange.location;
			p->region[1] = o[i].sourceRange.length;
			p->origin[0] = o[i].destinationOffset;
		}
		return nil;
	}];
}
- (void)dealloc
{
	pthread_mutex_destroy(&mu);
}
@end

static void hk_present(id self, SEL _cmd)
{
	id<MTLCommandBuffer> cb = objc_getAssociatedObject(self, k_drawable_cb);
	if (!cb) return orig_present(self, _cmd);
	objc_setAssociatedObject(self, k_drawable_cb, nil, OBJC_ASSOCIATION_RETAIN);
	[cb presentDrawable:self];
	[cb commit];
}

static void hook_present_of(id drawable)
{
	static pthread_mutex_t mu = PTHREAD_MUTEX_INITIALIZER;
	static Class hooked;
	Class c = object_getClass(drawable);
	pthread_mutex_lock(&mu);
	if (!hooked) {
		Method m = class_getInstanceMethod(c, @selector(present));
		if (m) {
			orig_present = (void (*)(id, SEL))method_getImplementation(m);
			if (!class_addMethod(c, @selector(present), (IMP)hk_present, method_getTypeEncoding(m)))
				method_setImplementation(m, (IMP)hk_present);
			hooked = c;
		}
	} else if (hooked != c && ![drawable isKindOfClass:hooked]) {
		m4_say("note: drawables of class %s present at -present (only %s is ordered after signalDrawable)",
		       class_getName(c), class_getName(hooked));
	}
	pthread_mutex_unlock(&mu);
}

// ---------------------------------------------------------------------------------------------------------------
// The compiler

static NSArray* m4_functions(NSArray* fds, NSError** error, BOOL* ok);

// A stitched function: its graph over the functions of its descriptors, stitched as Metal 3's
// newLibraryWithStitchedDescriptor: stitches (MTLSimDriver has no stitching of its own: _MTLDevice builds the library
// through the client's compiler connection, as every library), and that library's function of the graph's name. A
// pipeline links it as any library function (simshim_link.m sends it to metalhostd with its library).
static id<MTLFunction> m4_stitched_function(MTL4StitchedFunctionDescriptor* d, NSError** error)
{
	MTLFunctionStitchingGraph* g = [d functionGraph];
	NSString* name = [g functionName];
	if (!g || !name) return m4_refuse(error, @"an MTL4StitchedFunctionDescriptor without a function graph or its name");
	BOOL ok = YES;
	NSArray* fs = m4_functions([d functionDescriptors], error, &ok);
	if (!ok) return nil;
	if (![fs count]) return m4_refuse(error, @"an MTL4StitchedFunctionDescriptor without function descriptors");
	MTLStitchedLibraryDescriptor* sd = [CLS(MTLStitchedLibraryDescriptor) new];
	NSMutableArray* graphs = m4_array();
	[graphs addObject:g];
	[sd setFunctions:fs];
	[sd setFunctionGraphs:graphs];
	NSError* e = nil;
	id<MTLLibrary> sl = [[[fs objectAtIndex:0] device] newLibraryWithStitchedDescriptor:sd error:&e];
	if (!sl) {
		if (!e) return m4_refuse(error, m4_str("the device stitched no library of %s", [name UTF8String]));
		m4_say("stitched function %s: %s", [name UTF8String], [[e localizedDescription] UTF8String]);
		if (error) *error = e;
		return nil;
	}
	id<MTLFunction> f = [sl newFunctionWithName:name];
	if (!f) return m4_refuse(error, m4_str("the stitched library has no function %s", [name UTF8String]));
	return f;
}

static id<MTLFunction> m4_function(MTL4FunctionDescriptor* fd, NSError** error)
{
	if (!fd) return nil;
	Class lib = CLS(MTL4LibraryFunctionDescriptor), spec = CLS(MTL4SpecializedFunctionDescriptor);
	Class stitched = CLS(MTL4StitchedFunctionDescriptor);
	if (stitched && [fd isKindOfClass:stitched]) return m4_stitched_function((MTL4StitchedFunctionDescriptor*)fd, error);
	if (lib && [fd isKindOfClass:lib]) {
		MTL4LibraryFunctionDescriptor* d = (id)fd;
		id<MTLLibrary> l = [d library];
		NSString* name = [d name];
		if (!l || !name) return m4_refuse(error, @"an MTL4LibraryFunctionDescriptor without a library or a name");
		id<MTLFunction> f = [l newFunctionWithName:name];
		if (!f) return m4_refuse(error, m4_str("the library has no function %s", [name UTF8String]));
		return f;
	}
	if (spec && [fd isKindOfClass:spec]) {
		MTL4SpecializedFunctionDescriptor* d = (id)fd;
		MTL4FunctionDescriptor* inner = [d functionDescriptor];
		if (!lib || ![inner isKindOfClass:lib])
			return m4_refuse(error, @"an MTL4SpecializedFunctionDescriptor of anything but a library function");
		MTL4LibraryFunctionDescriptor* li = (id)inner;
		id<MTLLibrary> l = [li library];
		NSString* name = [li name];
		if (!l || !name) return m4_refuse(error, @"an MTL4SpecializedFunctionDescriptor without a library or a name");
		MTLFunctionConstantValues* cv = [d constantValues];
		if (!cv) return [l newFunctionWithName:name];
		NSError* e = nil;
		id<MTLFunction> f = [l newFunctionWithName:name constantValues:cv error:&e];
		if (!f && error) *error = e;
		return f;
	}
	return m4_refuse(error, m4_str("function descriptors of class %s are not carried yet", class_getName([fd class])));
}

static NSArray* m4_functions(NSArray* fds, NSError** error, BOOL* ok)
{
	NSMutableArray* out = m4_array();
	for (MTL4FunctionDescriptor* fd in fds) {
		id<MTLFunction> f = m4_function(fd, error);
		if (!f) {
			*ok = NO;
			return nil;
		}
		[out addObject:f];
	}
	return out;
}

// MTL4StaticLinkingDescriptor -> MTLLinkedFunctions (nil: nothing to link)
static MTLLinkedFunctions* m4_linked(MTL4StaticLinkingDescriptor* s, NSError** error, BOOL* ok)
{
	*ok = YES;
	if (!s) return nil;
	NSArray *fs = [s functionDescriptors], *ps = [s privateFunctionDescriptors];
	NSDictionary* gs = [s groups];
	if (![fs count] && ![ps count] && ![gs count]) return nil;
	MTLLinkedFunctions* lf = [CLS(MTLLinkedFunctions) linkedFunctions];
	if ([fs count]) {
		NSArray* a = m4_functions(fs, error, ok);
		if (!*ok) return nil;
		[lf setFunctions:a];
	}
	if ([ps count]) {
		NSArray* a = m4_functions(ps, error, ok);
		if (!*ok) return nil;
		[lf setPrivateFunctions:a];
	}
	if ([gs count]) {
		NSMutableDictionary* g = m4_dict();
		for (NSString* k in gs) {
			NSArray* a = m4_functions([gs objectForKey:k], error, ok);
			if (!*ok) return nil;
			[g setObject:a forKey:k];
		}
		[lf setGroups:g];
	}
	return lf;
}

// An MTL4 binary function: the Metal 3 function of its descriptor, which a pipeline links as one of its
// MTLLinkedFunctions.binaryFunctions (a visible function table can hold it; nothing calls it by name), carried with
// the pipeline's other linked functions (simshim_link.m, VKMTL_CPS_LINK / VKMTL_RPS_LINK).
@interface X86SimMTL4BinaryFunction : X86SimMTL4Object <MTL4BinaryFunction> {
@public
	id<MTLFunction> _function;
	NSString* _name;
	NSUInteger _options;  // its descriptor's MTL4BinaryFunctionOptions
}
- (id<MTLFunction>)x86sim_function;
@end

@implementation X86SimMTL4BinaryFunction
- (NSString*)name { return _name; }
- (MTLFunctionType)functionType { return [_function functionType]; }
- (id<MTLFunction>)x86sim_function { return _function; }
@end

static id<MTL4BinaryFunction> m4_binary_function(MTL4BinaryFunctionDescriptor* d, NSError** error)
{
	if (!d || ![d functionDescriptor]) return m4_refuse(error, @"an MTL4BinaryFunctionDescriptor without a function descriptor");
	id<MTLFunction> f = m4_function([d functionDescriptor], error);
	if (!f) return nil;
	if ([f functionType] != MTLFunctionTypeVisible)
		return m4_refuse(error, m4_str("a binary function of %s, which is not a [[visible]] function", [[f name] UTF8String]));
	X86SimMTL4BinaryFunction* b = [X86SimMTL4BinaryFunction new];
	b->_function = f;
	b->_name = [[d name] copy] ?: [f name];
	b->_options = [d options];
	return b;
}

// binaryLinkedFunctions -> the Metal 3 functions of MTLLinkedFunctions.binaryFunctions (*binary; nil: none)
static BOOL m4_dynamic(MTL4PipelineStageDynamicLinkingDescriptor* d, NSError** error, NSUInteger* depth, NSArray** preload,
                       NSArray** binary)
{
	*depth = 0;
	*preload = nil;
	*binary = nil;
	if (!d) return YES;
	NSArray* bs = [d binaryLinkedFunctions];
	if ([bs count]) {
		NSMutableArray* out = m4_array();
		for (id b in bs) {
			if (![b isKindOfClass:[X86SimMTL4BinaryFunction class]]) {
				m4_refuse(error, m4_str("binaryLinkedFunctions holds a %s, not an MTL4Compiler binary function",
				                        class_getName([b class])));
				return NO;
			}
			[out addObject:((X86SimMTL4BinaryFunction*)b)->_function];
		}
		*binary = out;
	}
	*depth = [d maxCallStackDepth];
	*preload = [d preloadedLibraries];
	return YES;
}

// `lf` (nil: none) with `binary` as its binaryFunctions
static MTLLinkedFunctions* m4_with_binary(MTLLinkedFunctions* lf, NSArray* binary)
{
	if (![binary count]) return lf;
	if (!lf) lf = [CLS(MTLLinkedFunctions) linkedFunctions];
	[lf setBinaryFunctions:binary];
	return lf;
}

static id<MTLComputePipelineState> m4_compute_pipeline(id<MTLDevice> dev, MTL4ComputePipelineDescriptor* d,
                                                       MTL4PipelineStageDynamicLinkingDescriptor* dyn, NSError** error)
{
	if (!d || ![d isKindOfClass:CLS(MTL4ComputePipelineDescriptor)])
		return m4_refuse(error, @"newComputePipelineState with a descriptor that is not an MTL4ComputePipelineDescriptor");
	id<MTLFunction> f = m4_function([d computeFunctionDescriptor], error);
	if (!f) return nil;
	MTLComputePipelineDescriptor* c = [CLS(MTLComputePipelineDescriptor) new];
	[c setComputeFunction:f];
	// (Metal asserts on a nil label: "label must not be nil")
	if ([d label]) [c setLabel:[d label]];
	[c setThreadGroupSizeIsMultipleOfThreadExecutionWidth:[d threadGroupSizeIsMultipleOfThreadExecutionWidth]];
	if ([d maxTotalThreadsPerThreadgroup]) [c setMaxTotalThreadsPerThreadgroup:[d maxTotalThreadsPerThreadgroup]];
	MTLSize req = [d requiredThreadsPerThreadgroup];
	if (req.width && [c respondsToSelector:@selector(setRequiredThreadsPerThreadgroup:)]) [c setRequiredThreadsPerThreadgroup:req];
	[c setSupportAddingBinaryFunctions:[d supportBinaryLinking]];
	[c setSupportIndirectCommandBuffers:[d supportIndirectCommandBuffers] == MTL4IndirectCommandBufferSupportStateEnabled];
	BOOL ok;
	MTLLinkedFunctions* lf = m4_linked([d staticLinkingDescriptor], error, &ok);
	if (!ok) return nil;
	NSUInteger depth;
	NSArray *pre, *binary;
	if (!m4_dynamic(dyn, error, &depth, &pre, &binary)) return nil;
	lf = m4_with_binary(lf, binary);
	if (lf) [c setLinkedFunctions:lf];
	if (depth) [c setMaxCallStackDepth:depth];
	if ([pre count]) [c setPreloadedLibraries:pre];
	MTLPipelineOption o = m4_reflection(d);
	MTLComputePipelineReflection* __autoreleasing refl = nil;
	id<MTLComputePipelineState> p = [dev newComputePipelineStateWithDescriptor:c options:o reflection:o ? &refl : nil error:error];
	shim_state_keep_reflection(p, refl);
	return p;
}

// MTL4RenderPipelineColorAttachmentDescriptorArray -> a Metal 3 render or mesh pipeline's colour attachments
static void m4_colors(MTL4RenderPipelineColorAttachmentDescriptorArray* in, MTLRenderPipelineColorAttachmentDescriptorArray* out)
{
	for (NSUInteger i = 0; i < 8; i++) {
		MTL4RenderPipelineColorAttachmentDescriptor* a = in[i];
		MTLRenderPipelineColorAttachmentDescriptor* b = out[i];
		if (!a || [a pixelFormat] == MTLPixelFormatInvalid) continue;
		[b setPixelFormat:[a pixelFormat]];
		[b setWriteMask:[a writeMask]];
		if ([a blendingState] == MTL4BlendStateUnspecialized)
			m4_say("note: blendingState Unspecialized builds with blending off until newRenderPipelineStateBySpecialization");
		[b setBlendingEnabled:[a blendingState] == MTL4BlendStateEnabled];
		[b setSourceRGBBlendFactor:[a sourceRGBBlendFactor]];
		[b setDestinationRGBBlendFactor:[a destinationRGBBlendFactor]];
		[b setRgbBlendOperation:[a rgbBlendOperation]];
		[b setSourceAlphaBlendFactor:[a sourceAlphaBlendFactor]];
		[b setDestinationAlphaBlendFactor:[a destinationAlphaBlendFactor]];
		[b setAlphaBlendOperation:[a alphaBlendOperation]];
	}
}

// A stage's MTL4FunctionDescriptor (nil: none) -> *out; NO on a refusal
static BOOL m4_stage(MTL4FunctionDescriptor* fd, id<MTLFunction>* out, NSError** error)
{
	*out = nil;
	if (!fd) return YES;
	*out = m4_function(fd, error);
	return *out != nil;
}

// A stage Metal 3's mesh descriptor gives no call stack depth or preloaded libraries: only the defaults pass
static BOOL m4_no_dynamic(MTL4PipelineStageDynamicLinkingDescriptor* d, const char* stage, NSError** error)
{
	NSUInteger depth;
	NSArray *pre, *binary;
	if (!m4_dynamic(d, error, &depth, &pre, &binary)) return NO;
	if ([binary count]) {
		m4_refuse(error, m4_str("a mesh render pipeline's %s binaryLinkedFunctions (libsimshim carries the linked "
		                        "functions of compute and render pipelines only)", stage));
		return NO;
	}
	if (depth || [pre count]) {
		m4_refuse(error, m4_str("a mesh render pipeline's %s maxCallStackDepth / preloadedLibraries (Metal's mesh "
		                        "render pipelines have no dynamic linking)", stage));
		return NO;
	}
	return YES;
}

// MTL4MeshRenderPipelineDescriptor -> MTLMeshRenderPipelineDescriptor: newRenderPipelineStateWithMeshDescriptor, which
// metalhostd sends as MESH_RPS_NEW (tests/metal/native/mesh_tess.md); the pass's depth and stencil formats are
// filled in at its first draw, as for a render pipeline (rp_variant)
static id<MTLRenderPipelineState> m4_mesh_pipeline(id<MTLDevice> dev, MTL4MeshRenderPipelineDescriptor* d,
                                                   MTL4RenderPipelineDynamicLinkingDescriptor* dyn, NSError** error)
{
	Class mc = CLS(MTLMeshRenderPipelineDescriptor);
	if (!mc) return m4_refuse(error, @"mesh render pipelines: the runtime's Metal has no MTLMeshRenderPipelineDescriptor");
	if (![d meshFunctionDescriptor]) return m4_refuse(error, @"an MTL4MeshRenderPipelineDescriptor without a meshFunctionDescriptor");
	if ([d supportObjectBinaryLinking] || [d supportMeshBinaryLinking] || [d supportFragmentBinaryLinking])
		return m4_refuse(error, @"supportObject/Mesh/FragmentBinaryLinking on a mesh render pipeline (MTL4 binary functions "
		                        @"are not carried yet)");
	id<MTLFunction> of, mf, ff;
	if (!m4_stage([d objectFunctionDescriptor], &of, error) || !m4_stage([d meshFunctionDescriptor], &mf, error) ||
	    !m4_stage([d fragmentFunctionDescriptor], &ff, error))
		return nil;
	MTLMeshRenderPipelineDescriptor* c = [mc new];
	if ([d label]) [c setLabel:[d label]];  // Metal asserts on a nil label
	[c setObjectFunction:of];
	[c setMeshFunction:mf];
	[c setFragmentFunction:ff];
	[c setMaxTotalThreadsPerObjectThreadgroup:[d maxTotalThreadsPerObjectThreadgroup]];
	[c setMaxTotalThreadsPerMeshThreadgroup:[d maxTotalThreadsPerMeshThreadgroup]];
	[c setObjectThreadgroupSizeIsMultipleOfThreadExecutionWidth:[d objectThreadgroupSizeIsMultipleOfThreadExecutionWidth]];
	[c setMeshThreadgroupSizeIsMultipleOfThreadExecutionWidth:[d meshThreadgroupSizeIsMultipleOfThreadExecutionWidth]];
	MTLSize ro = [d requiredThreadsPerObjectThreadgroup], rm = [d requiredThreadsPerMeshThreadgroup];
	if ((ro.width && ![c respondsToSelector:@selector(setRequiredThreadsPerObjectThreadgroup:)]) ||
	    (rm.width && ![c respondsToSelector:@selector(setRequiredThreadsPerMeshThreadgroup:)]))
		return m4_refuse(error, @"requiredThreadsPerObject/MeshThreadgroup: the runtime's MTLMeshRenderPipelineDescriptor has none");
	if (ro.width) [c setRequiredThreadsPerObjectThreadgroup:ro];
	if (rm.width) [c setRequiredThreadsPerMeshThreadgroup:rm];
	[c setPayloadMemoryLength:[d payloadMemoryLength]];
	[c setMaxTotalThreadgroupsPerMeshGrid:[d maxTotalThreadgroupsPerMeshGrid]];
	[c setRasterSampleCount:[d rasterSampleCount] ?: 1];
	[c setAlphaToCoverageEnabled:[d alphaToCoverageState] == MTL4AlphaToCoverageStateEnabled];
	[c setAlphaToOneEnabled:[d alphaToOneState] == MTL4AlphaToOneStateEnabled];
	[c setRasterizationEnabled:[d isRasterizationEnabled]];
	if ([d maxVertexAmplificationCount] > 1) [c setMaxVertexAmplificationCount:[d maxVertexAmplificationCount]];
	[c setSupportIndirectCommandBuffers:[d supportIndirectCommandBuffers] == MTL4IndirectCommandBufferSupportStateEnabled];
	m4_colors([d colorAttachments], [c colorAttachments]);
	BOOL ok;
	MTLLinkedFunctions* lf = m4_linked([d objectStaticLinkingDescriptor], error, &ok);
	if (!ok) return nil;
	if (lf) [c setObjectLinkedFunctions:lf];
	lf = m4_linked([d meshStaticLinkingDescriptor], error, &ok);
	if (!ok) return nil;
	if (lf) [c setMeshLinkedFunctions:lf];
	lf = m4_linked([d fragmentStaticLinkingDescriptor], error, &ok);
	if (!ok) return nil;
	if (lf) [c setFragmentLinkedFunctions:lf];
	if (dyn && (!m4_no_dynamic([dyn objectLinkingDescriptor], "object", error) ||
	            !m4_no_dynamic([dyn meshLinkingDescriptor], "mesh", error) ||
	            !m4_no_dynamic([dyn fragmentLinkingDescriptor], "fragment", error)))
		return nil;
	id<MTLRenderPipelineState> p = rp_build(dev, c, m4_reflection(d), error);
	if (p) objc_setAssociatedObject(p, k_rp_desc, c, OBJC_ASSOCIATION_RETAIN);
	return p;
}

// MTL4TileRenderPipelineDescriptor -> its wrapped MTLTileRenderPipelineDescriptor (simshim_mtl4_types.m) with the
// tile function, linked functions and dynamic linking resolved: newRenderPipelineStateWithTileDescriptor, which
// metalhostd sends as TILE_RPS_NEW. Tile pipelines name no depth or stencil format, so they have no variants.
static id<MTLRenderPipelineState> m4_tile_pipeline(id<MTLDevice> dev, MTL4TileRenderPipelineDescriptor* d,
                                                   MTL4RenderPipelineDynamicLinkingDescriptor* dyn, NSError** error)
{
	if (![(id)d respondsToSelector:@selector(x86sim_metal3Descriptor)])
		return m4_refuse(error, @"an MTL4TileRenderPipelineDescriptor that wraps no Metal 3 descriptor");
	if (![d tileFunctionDescriptor]) return m4_refuse(error, @"an MTL4TileRenderPipelineDescriptor without a tileFunctionDescriptor");
	if ([d supportBinaryLinking])
		return m4_refuse(error, @"supportBinaryLinking on a tile render pipeline (MTL4 binary functions are not carried yet)");
	MTLTileRenderPipelineDescriptor* m3 = ((id(*)(id, SEL))objc_msgSend)(d, @selector(x86sim_metal3Descriptor));
	// the wrapper keeps requiredThreadsPerThreadgroup on m3 only when the runtime's class has it
	if ([d requiredThreadsPerThreadgroup].width && ![m3 respondsToSelector:@selector(setRequiredThreadsPerThreadgroup:)])
		return m4_refuse(error, @"requiredThreadsPerThreadgroup: the runtime's MTLTileRenderPipelineDescriptor has none");
	id<MTLFunction> tf;
	if (!m4_stage([d tileFunctionDescriptor], &tf, error)) return nil;
	MTLTileRenderPipelineDescriptor* c = [m3 copy];
	if ([d label]) [c setLabel:[d label]];  // Metal asserts on a nil label
	[c setTileFunction:tf];
	BOOL ok;
	MTLLinkedFunctions* lf = m4_linked([d staticLinkingDescriptor], error, &ok);
	if (!ok) return nil;
	if (lf) [c setLinkedFunctions:lf];
	if (dyn) {
		NSUInteger depth;
		NSArray *pre, *binary;
		if (!m4_dynamic([dyn tileLinkingDescriptor], error, &depth, &pre, &binary)) return nil;
		if ([binary count])
			return m4_refuse(error, @"a tile render pipeline's binaryLinkedFunctions (libsimshim carries the linked "
			                        "functions of compute and render pipelines only)");
		if (depth) [c setMaxCallStackDepth:depth];
		if ([pre count]) [c setPreloadedLibraries:pre];
	}
	MTLPipelineOption o = m4_reflection(d);
	MTLRenderPipelineReflection* __autoreleasing refl = nil;
	id<MTLRenderPipelineState> p = [dev newRenderPipelineStateWithTileDescriptor:c options:o reflection:o ? &refl : nil error:error];
	shim_state_keep_reflection(p, refl);
	return p;
}

static id<MTLRenderPipelineState> m4_render_pipeline(id<MTLDevice> dev, MTL4PipelineDescriptor* pd,
                                                     MTL4RenderPipelineDynamicLinkingDescriptor* dyn, NSError** error)
{
	if (pd && [pd isKindOfClass:CLS(MTL4MeshRenderPipelineDescriptor)])
		return m4_mesh_pipeline(dev, (MTL4MeshRenderPipelineDescriptor*)pd, dyn, error);
	if (pd && [pd isKindOfClass:CLS(MTL4TileRenderPipelineDescriptor)])
		return m4_tile_pipeline(dev, (MTL4TileRenderPipelineDescriptor*)pd, dyn, error);
	if (!pd || ![pd isKindOfClass:CLS(MTL4RenderPipelineDescriptor)])
		return m4_refuse(error, m4_str("render pipelines from %s are not carried", pd ? class_getName([pd class]) : "nil"));
	MTL4RenderPipelineDescriptor* d = (id)pd;
	MTLRenderPipelineDescriptor* c = [CLS(MTLRenderPipelineDescriptor) new];
	if ([d label]) [c setLabel:[d label]];  // Metal asserts on a nil label
	id<MTLFunction> vf, ff;
	if (!m4_stage([d vertexFunctionDescriptor], &vf, error) || !m4_stage([d fragmentFunctionDescriptor], &ff, error))
		return nil;
	if (vf) [c setVertexFunction:vf];
	if (ff) [c setFragmentFunction:ff];
	if ([d vertexDescriptor]) [c setVertexDescriptor:[d vertexDescriptor]];
	[c setRasterSampleCount:[d rasterSampleCount] ?: 1];
	[c setAlphaToCoverageEnabled:[d alphaToCoverageState] == MTL4AlphaToCoverageStateEnabled];
	[c setAlphaToOneEnabled:[d alphaToOneState] == MTL4AlphaToOneStateEnabled];
	[c setRasterizationEnabled:[d isRasterizationEnabled]];
	if ([d maxVertexAmplificationCount] > 1) [c setMaxVertexAmplificationCount:[d maxVertexAmplificationCount]];
	[c setInputPrimitiveTopology:[d inputPrimitiveTopology]];
	[c setSupportIndirectCommandBuffers:[d supportIndirectCommandBuffers] == MTL4IndirectCommandBufferSupportStateEnabled];
	[c setSupportAddingVertexBinaryFunctions:[d supportVertexBinaryLinking]];
	[c setSupportAddingFragmentBinaryFunctions:[d supportFragmentBinaryLinking]];
	m4_colors([d colorAttachments], [c colorAttachments]);
	BOOL ok;
	MTLLinkedFunctions* vlf = m4_linked([d vertexStaticLinkingDescriptor], error, &ok);
	if (!ok) return nil;
	MTLLinkedFunctions* flf = m4_linked([d fragmentStaticLinkingDescriptor], error, &ok);
	if (!ok) return nil;
	if (dyn) {
		NSUInteger depth;
		NSArray *pre, *binary;
		if (!m4_dynamic([dyn vertexLinkingDescriptor], error, &depth, &pre, &binary)) return nil;
		vlf = m4_with_binary(vlf, binary);
		if (depth) [c setMaxVertexCallStackDepth:depth];
		if ([pre count]) [c setVertexPreloadedLibraries:pre];
		if (!m4_dynamic([dyn fragmentLinkingDescriptor], error, &depth, &pre, &binary)) return nil;
		flf = m4_with_binary(flf, binary);
		if (depth) [c setMaxFragmentCallStackDepth:depth];
		if ([pre count]) [c setFragmentPreloadedLibraries:pre];
	}
	if (vlf) [c setVertexLinkedFunctions:vlf];
	if (flf) [c setFragmentLinkedFunctions:flf];
	id<MTLRenderPipelineState> p = rp_build(dev, c, m4_reflection(d), error);
	if (p) objc_setAssociatedObject(p, k_rp_desc, c, OBJC_ASSOCIATION_RETAIN);
	return p;
}

@interface X86SimMTL4CompilerTask : NSObject <MTL4CompilerTask> {
@public
	id<MTL4Compiler> _compiler;
	dispatch_group_t group;
	volatile long status;
}
@end

@implementation X86SimMTL4CompilerTask
- (id<MTL4Compiler>)compiler { return _compiler; }
- (MTL4CompilerTaskStatus)status { return (MTL4CompilerTaskStatus)__atomic_load_n(&status, __ATOMIC_ACQUIRE); }
- (void)waitUntilCompleted { dispatch_group_wait(group, DISPATCH_TIME_FOREVER); }
@end

// ---------------------------------------------------------------------------------------------------------------
// Pipeline data sets (simshim_mtl4_archive.c): MTL4 pipeline descriptors as Apple's MTL4 pipelines script has
// them. The serializer records each pipeline its compilers build; an MTL4Archive answers the pipelines its
// descriptors name, built natively from the descriptor's own libraries (no GPU code is read from an archive).

static const void* k_lib_path = &k_lib_path;  // the file a library was loaded from (NSString)

static void m4_lib_path(void* lib, id path)
{
	if (lib && path) objc_setAssociatedObject((__bridge id)lib, k_lib_path, path, OBJC_ASSOCIATION_COPY);
}

// MTLSimDevice's library loaders, which note the file (new*: the +1 result passes through as it is)
static void* (*orig_lib_default)(id, SEL);
static void* (*orig_lib_bundle)(id, SEL, id, void*);
static void* (*orig_lib_url)(id, SEL, NSURL*, void*);
static void* (*orig_lib_file)(id, SEL, NSString*, void*);
static id bundle_metallib(id bundle) { return bundle ? [bundle pathForResource:@"default" ofType:@"metallib"] : nil; }
static void* hk_lib_default(id self, SEL _cmd)
{
	void* l = orig_lib_default(self, _cmd);
	m4_lib_path(l, bundle_metallib([CLS(NSBundle) mainBundle]));
	return l;
}
static void* hk_lib_bundle(id self, SEL _cmd, id bundle, void* error)
{
	void* l = orig_lib_bundle(self, _cmd, bundle, error);
	m4_lib_path(l, bundle_metallib(bundle));
	return l;
}
static void* hk_lib_url(id self, SEL _cmd, NSURL* url, void* error)
{
	void* l = orig_lib_url(self, _cmd, url, error);
	m4_lib_path(l, [url path]);
	return l;
}
static void* hk_lib_file(id self, SEL _cmd, NSString* path, void* error)
{
	void* l = orig_lib_file(self, _cmd, path, error);
	m4_lib_path(l, path);
	return l;
}

typedef struct {
	m4set* set;
	NSMutableArray* hold;  // the libraries the set names (their addresses are its keys), nil: the caller's
	char why[256];
} m4conv;

static const char* m4c_library(m4conv* c, id<MTLLibrary> l)
{
	if (c->hold && [c->hold indexOfObjectIdenticalTo:l] == (NSUInteger)-1) [c->hold addObject:l];
	NSString* path = objc_getAssociatedObject(l, k_lib_path);
	SEL sd = sel_registerName("libraryDataContents");
	id data = [(id)l respondsToSelector:sd] ? ((id(*)(id, SEL))objc_msgSend)(l, sd) : nil;
	const uint8_t* bytes = NULL;
	size_t len = 0;
	dispatch_data_t map = nil;
	if (data && [data respondsToSelector:@selector(bytes)]) {
		bytes = [data bytes];
		len = [data length];
	} else if (data) {
		const void* p = NULL;
		map = dispatch_data_create_map((dispatch_data_t)data, &p, &len);
		bytes = p;
	}
	char hint[128] = "";
	NSString* h = path ? [[path lastPathComponent] stringByDeletingPathExtension] : [l label];
	if (h) snprintf(hint, sizeof hint, "%s", [h UTF8String]);
	const char* label = m4set_library(c->set, (__bridge const void*)l, path ? [path UTF8String] : NULL, hint, bytes, len);
	(void)map;
	return label;
}

static m4v* m4c_constants(m4conv* c, MTLFunctionConstantValues* cv)
{
	m4v* a = m4v_arr();
	if (!cv) return a;
	SEL si = sel_registerName("newIndexedConstantArray"), sn = sel_registerName("newNamedConstantArray");
	if (![cv respondsToSelector:si] || ![cv respondsToSelector:sn]) {
		snprintf(c->why, sizeof c->why, "function constants (the runtime's MTLFunctionConstantValues lists none)");
		m4v_free(a);
		return NULL;
	}
	for (int named = 0; named < 2; named++) {
		NSArray* vals = (__bridge_transfer NSArray*)((void* (*)(id, SEL))objc_msgSend)(cv, named ? sn : si);  // new: +1
		for (id v in vals) {
			NSUInteger t = ((NSUInteger(*)(id, SEL))objc_msgSend)(v, sel_registerName("dataType"));
			const void* p = ((const void* (*)(id, SEL))objc_msgSend)(v, sel_registerName("data"));
			m4v* e = m4v_obj();
			if (named) {
				NSString* n = ((id(*)(id, SEL))objc_msgSend)(v, sel_registerName("name"));
				m4v_set(e, "id_type", m4v_str("FunctionConstantName"));
				m4v_set(e, "id", m4v_str([n UTF8String]));
			} else {
				NSUInteger i = ((NSUInteger(*)(id, SEL))objc_msgSend)(v, sel_registerName("index"));
				m4v_set(e, "id_type", m4v_str("FunctionConstantIndex"));
				m4v_set(m4v_set(e, "id", m4v_obj()), "data", m4v_int((int64_t)i));
			}
			if (m4_constant(e, (uint32_t)t, p)) {
				snprintf(c->why, sizeof c->why, "a function constant of MTLDataType %lu", (unsigned long)t);
				m4v_free(e);
				m4v_free(a);
				return NULL;
			}
			m4v_push(a, e);
		}
	}
	return a;
}

// A function descriptor's label in the set, or NULL (c->why)
static const char* m4c_function(m4conv* c, MTL4FunctionDescriptor* fd, int depth)
{
	Class lib = CLS(MTL4LibraryFunctionDescriptor), spec = CLS(MTL4SpecializedFunctionDescriptor);
	if (fd && lib && [fd isKindOfClass:lib]) {
		MTL4LibraryFunctionDescriptor* d = (id)fd;
		if (![d library] || ![d name]) {
			snprintf(c->why, sizeof c->why, "an MTL4LibraryFunctionDescriptor without a library or a name");
			return NULL;
		}
		m4v* o = m4v_obj();
		m4v_set(o, "name", m4v_str([[d name] UTF8String]));
		m4v_set(o, "library", m4v_str(m4c_library(c, [d library])));
		return m4set_function(c->set, o);
	}
	if (fd && spec && [fd isKindOfClass:spec] && depth < 4) {
		MTL4SpecializedFunctionDescriptor* d = (id)fd;
		const char* inner = m4c_function(c, [d functionDescriptor], depth + 1);
		if (!inner) return NULL;
		m4v* o = m4v_obj();
		m4v_set(o, "function_descriptor", m4v_str(inner));
		if ([d specializedName]) m4v_set(o, "specialized_name", m4v_str([[d specializedName] UTF8String]));
		m4v* cv = m4c_constants(c, [d constantValues]);
		if (!cv) {
			m4v_free(o);
			return NULL;
		}
		if (cv->n)
			m4v_set(o, "constant_values", cv);
		else
			m4v_free(cv);
		return m4set_function(c->set, o);
	}
	snprintf(c->why, sizeof c->why, "function descriptors of class %s (stitched functions)",
	         fd ? class_getName([fd class]) : "nil");
	return NULL;
}

static int m4c_fn(m4conv* c, m4v* o, const char* key, MTL4FunctionDescriptor* fd)
{
	if (!fd) return 0;
	const char* label = m4c_function(c, fd, 0);
	if (!label) return -1;
	m4v_set(o, key, m4v_str(label));
	return 0;
}

static int m4c_fns(m4conv* c, m4v* o, const char* key, NSArray* fds, int names)
{
	if (![fds count]) return 0;
	m4v* a = m4v_set(o, key, m4v_arr());
	for (MTL4FunctionDescriptor* fd in fds) {
		const char* label = m4c_function(c, fd, 0);
		if (!label) return -1;
		m4v_push(a, m4v_str(names ? m4set_function_name(c->set, label) : label));
	}
	return 0;
}

static int m4c_linking(m4conv* c, m4v* dst, const char* key, MTL4StaticLinkingDescriptor* sl)
{
	NSDictionary* gs = [sl groups];
	if (!sl || (![[sl functionDescriptors] count] && ![[sl privateFunctionDescriptors] count] && ![gs count])) return 0;
	m4v* o = m4v_set(dst, key, m4v_obj());
	if (m4c_fns(c, o, "function_descriptors", [sl functionDescriptors], 0) ||
	    m4c_fns(c, o, "private_function_descriptors", [sl privateFunctionDescriptors], 0))
		return -1;
	if ([gs count]) {  // a group lists its functions by name, as the script's parser wants
		m4v* g = m4v_set(o, "groups", m4v_arr());
		for (NSString* k in [[gs allKeys] sortedArrayUsingSelector:@selector(compare:)]) {
			m4v* e = m4v_push(g, m4v_obj());
			m4v_set(e, "name", m4v_str([k UTF8String]));
			if (m4c_fns(c, e, "functions", [gs objectForKey:k], 1)) return -1;
		}
	}
	return 0;
}

static void m4c_options(m4v* dst, MTL4PipelineOptions* o)
{
	if (!o) return;
	m4v* v = m4v_obj();
	MTLShaderValidation sv = [o shaderValidation];  // the script's ShaderValidation: Default 0, Disabled 1, Enabled 2
	if (sv == MTLShaderValidationEnabled) m4v_set(v, "shader_validation", m4v_int(2));
	if (sv == MTLShaderValidationDisabled) m4v_set(v, "shader_validation", m4v_int(1));
	if ([o shaderReflection]) m4v_set(v, "shader_reflection", m4v_int((int64_t)[o shaderReflection]));
	if (v->n)
		m4v_set(dst, "options", v);
	else
		m4v_free(v);
}

static void m4c_uint(m4v* o, const char* key, uint64_t v, uint64_t def)
{
	if (v != def) m4v_set(o, key, m4v_int((int64_t)v));
}
static void m4c_bool(m4v* o, const char* key, BOOL v, BOOL def)
{
	if (v != def) m4v_set(o, key, m4v_bool(v));
}
static void m4c_size(m4v* o, const char* key, MTLSize s)
{
	if (!s.width && !s.height && !s.depth) return;
	m4v* a = m4v_set(o, key, m4v_arr());
	m4v_push(a, m4v_int((int64_t)s.width));
	m4v_push(a, m4v_int((int64_t)s.height));
	m4v_push(a, m4v_int((int64_t)s.depth));
}

static void m4c_colors(m4v* dst, MTL4RenderPipelineColorAttachmentDescriptorArray* cas)
{
	int last = -1;
	for (int i = 0; i < 8; i++)
		if ([cas[i] pixelFormat] != MTLPixelFormatInvalid) last = i;
	if (last < 0) return;
	m4v* a = m4v_set(dst, "color_attachments", m4v_arr());
	for (int i = 0; i <= last; i++) {
		MTL4RenderPipelineColorAttachmentDescriptor* ca = cas[i];
		m4v* e = m4v_push(a, m4v_obj());
		if ([ca pixelFormat] == MTLPixelFormatInvalid) continue;
		m4c_uint(e, "pixel_format", [ca pixelFormat], 0);
		m4c_uint(e, "write_mask", [ca writeMask], MTLColorWriteMaskAll);
		m4c_uint(e, "blending_state", (uint64_t)[ca blendingState], MTL4BlendStateDisabled);
		m4c_uint(e, "alpha_blend_operation", [ca alphaBlendOperation], MTLBlendOperationAdd);
		m4c_uint(e, "rgb_blend_operation", [ca rgbBlendOperation], MTLBlendOperationAdd);
		m4c_uint(e, "destination_alpha_blend_factor", [ca destinationAlphaBlendFactor], MTLBlendFactorZero);
		m4c_uint(e, "destination_rgb_blend_factor", [ca destinationRGBBlendFactor], MTLBlendFactorZero);
		m4c_uint(e, "source_alpha_blend_factor", [ca sourceAlphaBlendFactor], MTLBlendFactorOne);
		m4c_uint(e, "source_rgb_blend_factor", [ca sourceRGBBlendFactor], MTLBlendFactorOne);
	}
}

static void m4c_vertex_descriptor(m4v* dst, MTLVertexDescriptor* vd)
{
	if (!vd) return;
	int la = -1, ll = -1;
	for (int i = 0; i < 31; i++) {
		if ([vd.attributes[i] format] != MTLVertexFormatInvalid) la = i;
		MTLVertexBufferLayoutDescriptor* l = vd.layouts[i];
		if ([l stride] || [l stepFunction] != MTLVertexStepFunctionPerVertex || [l stepRate] != 1) ll = i;
	}
	if (la < 0 && ll < 0) return;
	m4v* v = m4v_set(dst, "vertex_descriptor", m4v_obj());
	if (la >= 0) {  // positional: an unused slot is {}
		m4v* a = m4v_set(v, "attributes", m4v_arr());
		for (int i = 0; i <= la; i++) {
			MTLVertexAttributeDescriptor* at = vd.attributes[i];
			m4v* e = m4v_push(a, m4v_obj());
			if ([at format] == MTLVertexFormatInvalid) continue;
			m4c_uint(e, "format", [at format], 0);
			m4c_uint(e, "offset", [at offset], 0);
			m4c_uint(e, "buffer_index", [at bufferIndex], 0);
		}
	}
	if (ll >= 0) {
		m4v* a = m4v_set(v, "layouts", m4v_arr());
		for (int i = 0; i <= ll; i++) {
			MTLVertexBufferLayoutDescriptor* l = vd.layouts[i];
			m4v* e = m4v_push(a, m4v_obj());
			m4c_uint(e, "step_function", [l stepFunction], MTLVertexStepFunctionPerVertex);
			m4c_uint(e, "step_rate", [l stepRate], 1);
			m4c_uint(e, "stride", [l stride], 0);  // MTLBufferLayoutStrideDynamic: all ones, as the schema's Dynamic
		}
	}
}

static NSInteger m4c_get(id o, const char* sel)
{
	SEL s = sel_registerName(sel);
	return [o respondsToSelector:s] ? ((NSInteger(*)(id, SEL))objc_msgSend)(o, s) : 0;
}

static m4v* m4c_compute(m4conv* c, MTL4ComputePipelineDescriptor* d)
{
	m4v* o = m4v_obj();
	if (m4c_fn(c, o, "compute_function_descriptor", [d computeFunctionDescriptor])) goto bad;
	m4c_bool(o, "threadgroup_size_is_multiple_of_thread_execution_width", [d threadGroupSizeIsMultipleOfThreadExecutionWidth], NO);
	m4c_uint(o, "max_total_threads_per_threadgroup", [d maxTotalThreadsPerThreadgroup], 0);
	m4c_size(o, "required_threads_per_threadgroup", [d requiredThreadsPerThreadgroup]);
	if (m4c_linking(c, o, "static_linking_descriptor", [d staticLinkingDescriptor])) goto bad;
	m4c_bool(o, "support_binary_linking", [d supportBinaryLinking], NO);
	m4c_uint(o, "support_indirect_command_buffers", (uint64_t)[d supportIndirectCommandBuffers], 0);
	m4c_options(o, [d options]);
	m4c_bool(o, "optimize_for_persistent_kernel", m4c_get(d, "optimizeForPersistentKernel") != 0, NO);
	m4c_uint(o, "forward_progress_usage", (uint64_t)m4c_get(d, "forwardProgressUsage"), 0);
	m4c_uint(o, "contention_relief", (uint64_t)m4c_get(d, "contentionRelief"), 0);
	return o;
bad:
	m4v_free(o);
	return NULL;
}

// The rasterization state render and mesh pipelines share
static void m4c_raster(m4v* o, MTL4PipelineDescriptor* pd)
{
	MTL4RenderPipelineDescriptor* d = (id)pd;  // the selectors are the mesh descriptor's too
	m4c_uint(o, "max_vertex_amplification_count", [d maxVertexAmplificationCount], 1);
	m4c_bool(o, "rasterization_enabled", [d isRasterizationEnabled], YES);
	m4c_uint(o, "alpha_to_coverage_state", (uint64_t)[d alphaToCoverageState], 0);
	m4c_uint(o, "alpha_to_one_state", (uint64_t)[d alphaToOneState], 0);
	m4c_uint(o, "raster_sample_count", [d rasterSampleCount], 1);
	m4c_colors(o, [d colorAttachments]);
	m4c_uint(o, "color_attachment_mapping_state", (uint64_t)[d colorAttachmentMappingState], 0);
	m4c_uint(o, "support_indirect_command_buffers", (uint64_t)[d supportIndirectCommandBuffers], 0);
	m4c_options(o, [d options]);
}

static m4v* m4c_render(m4conv* c, MTL4RenderPipelineDescriptor* d)
{
	m4v* o = m4v_obj();
	if (m4c_fn(c, o, "vertex_function_descriptor", [d vertexFunctionDescriptor]) ||
	    m4c_fn(c, o, "fragment_function_descriptor", [d fragmentFunctionDescriptor]) ||
	    m4c_linking(c, o, "vertex_static_linking_descriptor", [d vertexStaticLinkingDescriptor]) ||
	    m4c_linking(c, o, "fragment_static_linking_descriptor", [d fragmentStaticLinkingDescriptor])) {
		m4v_free(o);
		return NULL;
	}
	m4c_bool(o, "support_vertex_binary_linking", [d supportVertexBinaryLinking], NO);
	m4c_bool(o, "support_fragment_binary_linking", [d supportFragmentBinaryLinking], NO);
	m4c_vertex_descriptor(o, [d vertexDescriptor]);
	m4c_uint(o, "input_primitive_topology", [d inputPrimitiveTopology], 0);
	m4c_raster(o, d);
	return o;
}

static m4v* m4c_tile(m4conv* c, MTL4TileRenderPipelineDescriptor* d)
{
	m4v* o = m4v_obj();
	if (m4c_fn(c, o, "tile_function_descriptor", [d tileFunctionDescriptor]) ||
	    m4c_linking(c, o, "static_linking_descriptor", [d staticLinkingDescriptor])) {
		m4v_free(o);
		return NULL;
	}
	m4c_bool(o, "threadgroup_size_matches_tile_size", [d threadgroupSizeMatchesTileSize], NO);
	m4c_uint(o, "max_total_threads_per_threadgroup", [d maxTotalThreadsPerThreadgroup], 0);
	m4c_size(o, "required_threads_per_threadgroup", [d requiredThreadsPerThreadgroup]);
	m4c_bool(o, "support_binary_linking", [d supportBinaryLinking], NO);
	m4c_uint(o, "raster_sample_count", [d rasterSampleCount], 1);
	int last = -1;
	for (int i = 0; i < 8; i++)
		if ([[d colorAttachments][i] pixelFormat] != MTLPixelFormatInvalid) last = i;
	if (last >= 0) {
		m4v* a = m4v_set(o, "color_attachments", m4v_arr());
		for (int i = 0; i <= last; i++) m4c_uint(m4v_push(a, m4v_obj()), "pixel_format", [[d colorAttachments][i] pixelFormat], 0);
	}
	m4c_options(o, [d options]);
	return o;
}

static m4v* m4c_mesh(m4conv* c, MTL4MeshRenderPipelineDescriptor* d)
{
	m4v* o = m4v_obj();
	if (m4c_fn(c, o, "object_function_descriptor", [d objectFunctionDescriptor]) ||
	    m4c_fn(c, o, "mesh_function_descriptor", [d meshFunctionDescriptor]) ||
	    m4c_fn(c, o, "fragment_function_descriptor", [d fragmentFunctionDescriptor]) ||
	    m4c_linking(c, o, "object_static_linking_descriptor", [d objectStaticLinkingDescriptor]) ||
	    m4c_linking(c, o, "mesh_static_linking_descriptor", [d meshStaticLinkingDescriptor]) ||
	    m4c_linking(c, o, "fragment_static_linking_descriptor", [d fragmentStaticLinkingDescriptor])) {
		m4v_free(o);
		return NULL;
	}
	m4c_bool(o, "object_threadgroup_size_is_multiple_of_thread_execution_width",
	         [d objectThreadgroupSizeIsMultipleOfThreadExecutionWidth], NO);
	m4c_bool(o, "mesh_threadgroup_size_is_multiple_of_thread_execution_width",
	         [d meshThreadgroupSizeIsMultipleOfThreadExecutionWidth], NO);
	m4c_uint(o, "max_total_threads_per_object_threadgroup", [d maxTotalThreadsPerObjectThreadgroup], 0);
	m4c_uint(o, "max_total_threads_per_mesh_threadgroup", [d maxTotalThreadsPerMeshThreadgroup], 0);
	m4c_size(o, "required_threads_per_object_threadgroup", [d requiredThreadsPerObjectThreadgroup]);
	m4c_size(o, "required_threads_per_mesh_threadgroup", [d requiredThreadsPerMeshThreadgroup]);
	m4c_uint(o, "payload_memory_length", [d payloadMemoryLength], 0);
	m4c_uint(o, "max_total_threadgroups_per_mesh_grid", [d maxTotalThreadgroupsPerMeshGrid], 0);
	m4c_bool(o, "support_object_binary_linking", [d supportObjectBinaryLinking], NO);
	m4c_bool(o, "support_mesh_binary_linking", [d supportMeshBinaryLinking], NO);
	m4c_bool(o, "support_fragment_binary_linking", [d supportFragmentBinaryLinking], NO);
	m4c_raster(o, (id)d);
	return o;
}

// A pipeline descriptor as the script has it, and its kind; NULL: c->why
static m4v* m4c_pipeline(m4conv* c, MTL4PipelineDescriptor* d, const char** kind)
{
	if (d && [d isKindOfClass:CLS(MTL4ComputePipelineDescriptor)]) return *kind = "compute", m4c_compute(c, (id)d);
	if (d && [d isKindOfClass:CLS(MTL4RenderPipelineDescriptor)]) return *kind = "render", m4c_render(c, (id)d);
	if (d && [d isKindOfClass:CLS(MTL4TileRenderPipelineDescriptor)]) return *kind = "tile_render", m4c_tile(c, (id)d);
	if (d && [d isKindOfClass:CLS(MTL4MeshRenderPipelineDescriptor)]) return *kind = "mesh_render", m4c_mesh(c, (id)d);
	snprintf(c->why, sizeof c->why, "pipeline descriptors of class %s", d ? class_getName([d class]) : "nil");
	return NULL;
}

static NSError* m4_archive_error(NSInteger code, NSString* what)
{
	id info = [CLS(NSDictionary) dictionaryWithObject:what forKey:@"NSLocalizedDescription"];
	return [CLS(NSError) errorWithDomain:@"MTLBinaryArchiveDomain" code:code userInfo:info];
}

// The GPU an archive is written for (its Mach-O cpusubtype, as applegpu-nt writes it), 0 when not one of these
static uint32_t m4_gpu_subtype(id dev)
{
	static const struct {
		const char* name;
		uint32_t sub;
	} gpus[] = {{"applegpu_g15g", 275}, {"applegpu_g15s", 419}, {"applegpu_g16g", 403},
	            {"applegpu_g17p", 323}, {"applegpu_g17g", 339}, {"applegpu_g17s", 355}};
	if (![dev respondsToSelector:@selector(architecture)]) return 0;
	const char* n = [[[dev architecture] name] UTF8String];
	for (size_t i = 0; n && i < sizeof gpus / sizeof *gpus; i++)
		if (!strcmp(n, gpus[i].name)) return gpus[i].sub;
	return 0;
}

static uint32_t m4_os_version(void)
{
	NSOperatingSystemVersion v = [[CLS(NSProcessInfo) processInfo] operatingSystemVersion];
	return (uint32_t)(v.majorVersion << 16 | (v.minorVersion & 0xff) << 8 | (v.patchVersion & 0xff));
}

@interface X86SimMTL4Serializer : X86SimMTL4Object <MTL4PipelineDataSetSerializer> {
@public
	id<MTLDevice> _device;
	MTL4PipelineDataSetSerializerConfiguration _config;
	pthread_mutex_t _mu;
	m4set* _set;
	NSMutableArray* _hold;
}
@end

@implementation X86SimMTL4Serializer
- (void)dealloc
{
	m4set_free(_set);
	pthread_mutex_destroy(&_mu);
}
// A pipeline a compiler of this serializer built
- (void)capture:(MTL4PipelineDescriptor*)d
{
	pthread_mutex_lock(&_mu);
	m4conv c = {_set, _hold, ""};
	const char* kind = NULL;
	m4v* t = m4c_pipeline(&c, d, &kind);
	if (t)
		m4set_pipeline(_set, kind, t);
	else
		m4_say("note: the pipeline data set serializer cannot record %s", c.why);
	pthread_mutex_unlock(&_mu);
}
// A binary function a compiler of this serializer built: the script keeps its function descriptor only
- (void)captureFunction:(MTL4BinaryFunctionDescriptor*)d
{
	pthread_mutex_lock(&_mu);
	m4conv c = {_set, _hold, ""};
	const char* label = m4c_function(&c, [d functionDescriptor], 0);
	if (label) {
		m4v* o = m4v_obj();
		m4v_set(o, "function_descriptor", m4v_str(label));
		m4set_binary_function(_set, o);
	} else
		m4_say("note: the pipeline data set serializer cannot record a binary function of %s", c.why);
	pthread_mutex_unlock(&_mu);
}
- (NSData*)serializeAsPipelinesScriptWithError:(NSError**)error
{
	if (!(_config & MTL4PipelineDataSetSerializerConfigurationCaptureDescriptors)) {
		if (error)
			*error = m4_archive_error(2, @"Serialization options not compatible with this binary archive");
		return nil;
	}
	pthread_mutex_lock(&_mu);
	char* json = m4set_script(_set);
	pthread_mutex_unlock(&_mu);
	NSData* out = (__bridge_transfer NSData*)CFDataCreate(NULL, (const UInt8*)json, (CFIndex)strlen(json));
	free(json);
	if (error) *error = nil;
	return out;
}
- (BOOL)serializeAsArchiveAndFlushToURL:(NSURL*)url error:(NSError**)error
{
	char path[4096];
	if (!(_config & MTL4PipelineDataSetSerializerConfigurationCaptureBinaries)) {
		if (error)
			*error = m4_archive_error(2, @"Serialization options not compatible with this binary archive");
		return NO;
	}
	if (!url || !CFURLGetFileSystemRepresentation((__bridge CFURLRef)url, true, (UInt8*)path, sizeof path)) {
		if (error) *error = m4_archive_error(1, @"serializeAsArchiveAndFlushToURL: needs a file URL");
		return NO;
	}
	uint8_t* bytes = NULL;
	size_t len = 0;
	char err[256] = "";
	pthread_mutex_lock(&_mu);
	size_t np = m4set_count(_set), nb = m4set_binary_function_count(_set), n = np + nb;
	int rc = n ? m4set_archive(_set, m4_gpu_subtype(_device), 7 /* PLATFORM_IOSSIMULATOR */, m4_os_version(), &bytes,
	                           &len, err, sizeof err)
	           : -1;
	pthread_mutex_unlock(&_mu);
	if (!n) {
		if (error) *error = m4_archive_error(1, @"The binary archive contains no items eligible to be serialized");
		return NO;
	}
	if (rc) {
		if (error) *error = m4_archive_error(4, m4_str("the archive could not be written: %s", err));
		return NO;
	}
	FILE* f = fopen(path, "wb");
	int ok = f && fwrite(bytes, 1, len, f) == len;
	if (f && fclose(f)) ok = 0;
	free(bytes);
	if (!ok) {
		if (error) *error = m4_archive_error(4, m4_str("cannot write %s: %s", path, strerror(errno)));
		return NO;
	}
	if (m4_log) m4_say("archive %s: %zu pipelines, %zu binary functions", path, np, nb);
	if (error) *error = nil;
	return YES;
}
@end

static id m4_captured(id serializer, MTL4PipelineDescriptor* d, id built)
{
	if (built && serializer && [serializer isKindOfClass:[X86SimMTL4Serializer class]]) [(X86SimMTL4Serializer*)serializer capture:d];
	return built;
}

static id m4_captured_function(id serializer, MTL4BinaryFunctionDescriptor* d, id built)
{
	if (built && serializer && [serializer isKindOfClass:[X86SimMTL4Serializer class]])
		[(X86SimMTL4Serializer*)serializer captureFunction:d];
	return built;
}

static NSError* m4_miss(NSString* what)
{
	id info = [CLS(NSDictionary) dictionaryWithObject:what forKey:@"NSLocalizedDescription"];
	return [CLS(NSError) errorWithDomain:@"CompilerError" code:1 userInfo:info];
}

@interface X86SimMTL4Archive : X86SimMTL4Object <MTL4Archive> {
@public
	id<MTLDevice> _device;
	m4arch* _arch;
	NSString* _path;
}
@end

@implementation X86SimMTL4Archive
@synthesize label;
- (void)dealloc
{
	m4arch_free(_arch);
}
// Whether the archive holds the pipeline the descriptor names: its Air.PipelineScript and its stage functions'
// bitcode are an archived pipeline's
- (BOOL)holds:(MTL4PipelineDescriptor*)d error:(NSError**)error
{
	m4set* s = m4set_new();
	m4set_hashes_only(s);
	m4conv c = {s, nil, ""};
	const char* kind = NULL;
	m4v* t = m4c_pipeline(&c, d, &kind);
	if (!t) {
		m4set_free(s);
		m4_refuse(error, m4_str("an MTL4Archive lookup with %s is not carried yet", c.why));
		return NO;
	}
	char err[256] = "";
	m4v* air = m4set_air(s, kind, t, err, sizeof err);
	uint8_t h[3][32];
	int nh = air ? m4set_stage_hashes(s, kind, t, h, 3) : 0;
	long hit = air ? m4arch_find(_arch, air, (const uint8_t(*)[32])h, nh) : -1;
	m4v_free(air);
	m4v_free(t);
	m4set_free(s);
	if (hit >= 0) return YES;
	if (m4_log) m4_say("archive %s: no %s pipeline for this descriptor", [_path UTF8String], kind);
	if (error) *error = m4_miss(@"failed to find compiled pipeline functions in the MTL4Archive");
	return NO;
}
- (id<MTLComputePipelineState>)newComputePipelineStateWithDescriptor:(MTL4ComputePipelineDescriptor*)d
                                                                error:(NSError**)error
{
	if (![self holds:d error:error]) return nil;
	return m4_compute_pipeline(_device, d, nil, error);
}
- (id<MTLComputePipelineState>)newComputePipelineStateWithDescriptor:(MTL4ComputePipelineDescriptor*)d
                                             dynamicLinkingDescriptor:(MTL4PipelineStageDynamicLinkingDescriptor*)dyn
                                                                error:(NSError**)error
{
	if (![self holds:d error:error]) return nil;
	return m4_compute_pipeline(_device, d, dyn, error);
}
- (id<MTLRenderPipelineState>)newRenderPipelineStateWithDescriptor:(MTL4PipelineDescriptor*)d error:(NSError**)error
{
	if (![self holds:d error:error]) return nil;
	return m4_render_pipeline(_device, d, nil, error);
}
- (id<MTLRenderPipelineState>)newRenderPipelineStateWithDescriptor:(MTL4PipelineDescriptor*)d
                                           dynamicLinkingDescriptor:(MTL4RenderPipelineDynamicLinkingDescriptor*)dyn
                                                              error:(NSError**)error
{
	if (![self holds:d error:error]) return nil;
	return m4_render_pipeline(_device, d, dyn, error);
}
// The archive keys a binary function by its function's bitcode hash (its Air.FunctionScript names nothing): found when
// an archived binary function's module is the function's, then built the way the MTL4 compiler does
- (id<MTL4BinaryFunction>)newBinaryFunctionWithDescriptor:(MTL4BinaryFunctionDescriptor*)d error:(NSError**)error
{
	MTL4FunctionDescriptor* fd = [d functionDescriptor];
	if (!fd) return m4_refuse(error, @"an MTL4BinaryFunctionDescriptor without a function descriptor");
	Class lib = CLS(MTL4LibraryFunctionDescriptor);
	if (!lib || ![fd isKindOfClass:lib])
		return m4_refuse(error, m4_str("an MTL4Archive binary function of a %s (the archive keys it by bitcode only Apple's "
		                               "compiler makes)",
		                               class_getName([fd class])));
	m4set* s = m4set_new();
	m4set_hashes_only(s);
	m4conv c = {s, nil, ""};
	const char* fdl = m4c_function(&c, fd, 0);
	uint8_t h[32];
	int known = fdl && !m4set_function_hash(s, fdl, h);
	long hit = known ? m4arch_find_function(_arch, h) : -1;
	m4set_free(s);
	if (!fdl) return m4_refuse(error, m4_str("an MTL4Archive lookup with %s is not carried yet", c.why));
	if (!known)
		return m4_refuse(error, m4_str("an MTL4Archive binary function of %s, whose bitcode hash its library does not list",
		                               [[(MTL4LibraryFunctionDescriptor*)fd name] UTF8String]));
	if (hit >= 0) return m4_binary_function(d, error);
	if (m4_log) m4_say("archive %s: no binary function for this descriptor", [_path UTF8String]);
	if (error) *error = m4_miss(@"failed to find compiled binary function in the MTL4Archive");
	return nil;
}
@end

@interface X86SimMTL4Compiler : X86SimMTL4Object <MTL4Compiler> {
@public
	id<MTLDevice> _device;
	NSString* _label;
	id<MTL4PipelineDataSetSerializer> _serializer;
}
@end

@implementation X86SimMTL4Compiler
- (id<MTLDevice>)device { return _device; }
- (NSString*)label { return _label; }
- (id<MTL4PipelineDataSetSerializer>)pipelineDataSetSerializer { return _serializer; }
- (id<MTL4CompilerTask>)task:(void (^)(void))work
{
	X86SimMTL4CompilerTask* t = [X86SimMTL4CompilerTask new];
	t->_compiler = self;
	t->group = dispatch_group_create();
	t->status = MTL4CompilerTaskStatusScheduled;
	dispatch_group_async(t->group, dispatch_get_global_queue(QOS_CLASS_USER_INITIATED, 0), ^{
		__atomic_store_n(&t->status, MTL4CompilerTaskStatusCompiling, __ATOMIC_RELEASE);
		work();
		__atomic_store_n(&t->status, MTL4CompilerTaskStatusFinished, __ATOMIC_RELEASE);
	});
	return t;
}
- (id<MTLLibrary>)newLibraryWithDescriptor:(MTL4LibraryDescriptor*)d error:(NSError**)error
{
	if (![d source]) return m4_refuse(error, @"an MTL4LibraryDescriptor without source");
	id<MTLLibrary> l = [_device newLibraryWithSource:[d source] options:[d options] error:error];
	if (l && [d name]) [l setLabel:[d name]];
	return l;
}
- (id<MTLDynamicLibrary>)newDynamicLibrary:(id<MTLLibrary>)l error:(NSError**)error
{
	return [_device newDynamicLibrary:l error:error];
}
- (id<MTLDynamicLibrary>)newDynamicLibraryWithURL:(NSURL*)url error:(NSError**)error
{
	return [_device newDynamicLibraryWithURL:url error:error];
}
- (id<MTLComputePipelineState>)newComputePipelineStateWithDescriptor:(MTL4ComputePipelineDescriptor*)d
                                                  compilerTaskOptions:(MTL4CompilerTaskOptions*)o error:(NSError**)error
{
	return m4_captured(_serializer, d, m4_compute_pipeline(_device, d, nil, error));
}
- (id<MTLComputePipelineState>)newComputePipelineStateWithDescriptor:(MTL4ComputePipelineDescriptor*)d
                                             dynamicLinkingDescriptor:(MTL4PipelineStageDynamicLinkingDescriptor*)dyn
                                                  compilerTaskOptions:(MTL4CompilerTaskOptions*)o error:(NSError**)error
{
	return m4_captured(_serializer, d, m4_compute_pipeline(_device, d, dyn, error));
}
- (id<MTLRenderPipelineState>)newRenderPipelineStateWithDescriptor:(MTL4PipelineDescriptor*)d
                                                compilerTaskOptions:(MTL4CompilerTaskOptions*)o error:(NSError**)error
{
	return m4_captured(_serializer, d, m4_render_pipeline(_device, d, nil, error));
}
- (id<MTLRenderPipelineState>)newRenderPipelineStateWithDescriptor:(MTL4PipelineDescriptor*)d
                                           dynamicLinkingDescriptor:(MTL4RenderPipelineDynamicLinkingDescriptor*)dyn
                                                compilerTaskOptions:(MTL4CompilerTaskOptions*)o error:(NSError**)error
{
	return m4_captured(_serializer, d, m4_render_pipeline(_device, d, dyn, error));
}
- (id<MTLRenderPipelineState>)newRenderPipelineStateBySpecializationWithDescriptor:(MTL4PipelineDescriptor*)d
                                                                          pipeline:(id<MTLRenderPipelineState>)p error:(NSError**)error
{
	// a specialization descriptor carries every final value (blending among them): build it whole
	return m4_captured(_serializer, d, m4_render_pipeline(_device, d, nil, error));
}
- (id<MTL4BinaryFunction>)newBinaryFunctionWithDescriptor:(MTL4BinaryFunctionDescriptor*)d
                                     compilerTaskOptions:(MTL4CompilerTaskOptions*)o error:(NSError**)error
{
	return m4_captured_function(_serializer, d, m4_binary_function(d, error));
}
- (id<MTL4MachineLearningPipelineState>)newMachineLearningPipelineStateWithDescriptor:(MTL4MachineLearningPipelineDescriptor*)d
                                                                                error:(NSError**)error
{
	return m4_refuse(error, @"machine-learning pipelines are not carried yet");
}
#define ASYNC(T, call)                                                           \
	T (^h)(id, NSError*) = (id)handler;                                          \
	(void)h;                                                                     \
	return [self task:^{                                                         \
		NSError* e = nil;                                                        \
		id r = call;                                                             \
		handler(r, r ? nil : e);                                                 \
	}]
- (id<MTL4CompilerTask>)newLibraryWithDescriptor:(MTL4LibraryDescriptor*)d completionHandler:(MTLNewLibraryCompletionHandler)handler
{
	ASYNC(void, [self newLibraryWithDescriptor:d error:&e]);
}
- (id<MTL4CompilerTask>)newDynamicLibrary:(id<MTLLibrary>)l completionHandler:(MTLNewDynamicLibraryCompletionHandler)handler
{
	ASYNC(void, [self newDynamicLibrary:l error:&e]);
}
- (id<MTL4CompilerTask>)newDynamicLibraryWithURL:(NSURL*)u completionHandler:(MTLNewDynamicLibraryCompletionHandler)handler
{
	ASYNC(void, [self newDynamicLibraryWithURL:u error:&e]);
}
- (id<MTL4CompilerTask>)newComputePipelineStateWithDescriptor:(MTL4ComputePipelineDescriptor*)d
                                          compilerTaskOptions:(MTL4CompilerTaskOptions*)o
                                            completionHandler:(MTLNewComputePipelineStateCompletionHandler)handler
{
	ASYNC(void, m4_captured(_serializer, d, m4_compute_pipeline(_device, d, nil, &e)));
}
- (id<MTL4CompilerTask>)newComputePipelineStateWithDescriptor:(MTL4ComputePipelineDescriptor*)d
                                     dynamicLinkingDescriptor:(MTL4PipelineStageDynamicLinkingDescriptor*)dyn
                                          compilerTaskOptions:(MTL4CompilerTaskOptions*)o
                                            completionHandler:(MTLNewComputePipelineStateCompletionHandler)handler
{
	ASYNC(void, m4_captured(_serializer, d, m4_compute_pipeline(_device, d, dyn, &e)));
}
- (id<MTL4CompilerTask>)newRenderPipelineStateWithDescriptor:(MTL4PipelineDescriptor*)d
                                         compilerTaskOptions:(MTL4CompilerTaskOptions*)o
                                           completionHandler:(MTLNewRenderPipelineStateCompletionHandler)handler
{
	ASYNC(void, m4_captured(_serializer, d, m4_render_pipeline(_device, d, nil, &e)));
}
- (id<MTL4CompilerTask>)newRenderPipelineStateWithDescriptor:(MTL4PipelineDescriptor*)d
                                    dynamicLinkingDescriptor:(MTL4RenderPipelineDynamicLinkingDescriptor*)dyn
                                         compilerTaskOptions:(MTL4CompilerTaskOptions*)o
                                           completionHandler:(MTLNewRenderPipelineStateCompletionHandler)handler
{
	ASYNC(void, m4_captured(_serializer, d, m4_render_pipeline(_device, d, dyn, &e)));
}
- (id<MTL4CompilerTask>)newRenderPipelineStateBySpecializationWithDescriptor:(MTL4PipelineDescriptor*)d
                                                                    pipeline:(id<MTLRenderPipelineState>)p
                                                           completionHandler:(MTLNewRenderPipelineStateCompletionHandler)handler
{
	ASYNC(void, m4_captured(_serializer, d, m4_render_pipeline(_device, d, nil, &e)));
}
- (id<MTL4CompilerTask>)newBinaryFunctionWithDescriptor:(MTL4BinaryFunctionDescriptor*)d
                                    compilerTaskOptions:(MTL4CompilerTaskOptions*)o
                                      completionHandler:(MTL4NewBinaryFunctionCompletionHandler)handler
{
	ASYNC(void, m4_captured_function(_serializer, d, m4_binary_function(d, &e)));
}
- (id<MTL4CompilerTask>)newMachineLearningPipelineStateWithDescriptor:(MTL4MachineLearningPipelineDescriptor*)d
                                                    completionHandler:(MTL4NewMachineLearningPipelineStateCompletionHandler)handler
{
	ASYNC(void, m4_refuse(&e, @"machine-learning pipelines are not carried yet"));
}
@end

// ---------------------------------------------------------------------------------------------------------------
// MTLSimDevice's Metal 4 methods

static id dev_queue_d(id self, SEL _cmd, MTL4CommandQueueDescriptor* d, NSError** error)
{
	X86SimMTL4CommandQueue* q = [[X86SimMTL4CommandQueue alloc] initWithDevice:self descriptor:d];
	if (!q) return m4_refuse(error, @"the device made no Metal 3 command queue for the Metal 4 queue");
	return (__bridge id)(__bridge_retained void*)q;  // new*: +1
}
static id dev_queue(id self, SEL _cmd) { return dev_queue_d(self, _cmd, nil, NULL); }

static id dev_alloc_d(id self, SEL _cmd, MTL4CommandAllocatorDescriptor* d, NSError** error)
{
	X86SimMTL4CommandAllocator* a = [X86SimMTL4CommandAllocator new];
	a->_device = self;
	a->_label = [[d label] copy];
	if (error) *error = nil;
	return (__bridge id)(__bridge_retained void*)a;
}
static id dev_alloc(id self, SEL _cmd) { return dev_alloc_d(self, _cmd, nil, NULL); }

static id dev_cb(id self, SEL _cmd)
{
	X86SimMTL4CommandBuffer* c = [X86SimMTL4CommandBuffer new];
	c->_device = self;
	c->ops = m4_array();
	c->sets = m4_array();
	return (__bridge id)(__bridge_retained void*)c;
}

static id dev_table(id self, SEL _cmd, MTL4ArgumentTableDescriptor* d, NSError** error)
{
	if (!d) return m4_refuse(error, @"newArgumentTableWithDescriptor: nil");
	if ([d maxBufferBindCount] > 31 || [d maxTextureBindCount] > 128 || [d maxSamplerStateBindCount] > 16)
		return m4_refuse(error, m4_str("an argument table of %lu buffers, %lu textures, %lu samplers (limits 31, 128, 16)",
		                               (unsigned long)[d maxBufferBindCount], (unsigned long)[d maxTextureBindCount],
		                               (unsigned long)[d maxSamplerStateBindCount]));
	X86SimMTL4ArgumentTable* t = [[X86SimMTL4ArgumentTable alloc] initWithDevice:self descriptor:d];
	if (error) *error = nil;
	return (__bridge id)(__bridge_retained void*)t;
}

static id dev_compiler(id self, SEL _cmd, MTL4CompilerDescriptor* d, NSError** error)
{
	X86SimMTL4Compiler* c = [X86SimMTL4Compiler new];
	c->_device = self;
	c->_label = [[d label] copy];
	c->_serializer = [d pipelineDataSetSerializer];
	if (error) *error = nil;
	return (__bridge id)(__bridge_retained void*)c;
}

// An MTL4Archive: the pipelines an AIR-NT archive's descriptors name, of every GPU slice it has (x86Sim builds
// them natively, so no slice is the device's own)
static id dev_archive(id self, SEL _cmd, NSURL* url, NSError** error)
{
	char path[4096];
	if (!url || !CFURLGetFileSystemRepresentation((__bridge CFURLRef)url, true, (UInt8*)path, sizeof path)) {
		if (error) *error = m4_archive_error(1, @"newArchiveWithURL: needs a file URL");
		return nil;
	}
	FILE* f = fopen(path, "rb");
	if (!f) {
		if (error) *error = m4_archive_error(1, m4_str("cannot open %s: %s", path, strerror(errno)));
		return nil;
	}
	uint8_t* d = NULL;
	size_t n = 0, cap = 0;
	for (;;) {
		if (n == cap) {
			uint8_t* g = cap < (1u << 30) ? realloc(d, cap = cap ? cap * 2 : 1 << 16) : NULL;
			if (!g) {
				free(d);
				fclose(f);
				if (error) *error = m4_archive_error(1, m4_str("%s is too large", path));
				return nil;
			}
			d = g;
		}
		size_t r = fread(d + n, 1, cap - n, f);
		if (!r) break;
		n += r;
	}
	fclose(f);
	char err[256] = "";
	m4arch* a = m4arch_read(d, n, err, sizeof err);
	free(d);
	if (!a) {
		if (error) *error = m4_archive_error(1, m4_str("%s is not an archive x86Sim reads: %s", path, err));
		return nil;
	}
	X86SimMTL4Archive* ar = [X86SimMTL4Archive new];
	ar->_device = self;
	ar->_arch = a;
	ar->_path = m4_str("%s", path);
	if (m4_log) m4_say("archive %s: %zu pipelines in %zu GPU slices", path, m4arch_count(a), m4arch_slices(a));
	if (error) *error = nil;
	return (__bridge id)(__bridge_retained void*)ar;  // new*: +1
}

static id dev_serializer(id self, SEL _cmd, MTL4PipelineDataSetSerializerDescriptor* d)
{
	X86SimMTL4Serializer* s = [X86SimMTL4Serializer new];
	s->_device = self;
	s->_config = d ? [d configuration] : MTL4PipelineDataSetSerializerConfigurationCaptureDescriptors;
	pthread_mutex_init(&s->_mu, NULL);
	s->_set = m4set_new();
	s->_hold = m4_array();
	return (__bridge id)(__bridge_retained void*)s;  // new*: +1
}

static id dev_counter_heap(id self, SEL _cmd, MTL4CounterHeapDescriptor* d, NSError** error)
{
	if (!d || [d type] != MTL4CounterHeapTypeTimestamp)
		return m4_refuse(error, m4_str("newCounterHeapWithDescriptor: type %ld (only timestamp heaps hold anything)", d ? (long)[d type] : -1L));
	NSUInteger n = [d count];
	if (!n || n > (1u << 20)) return m4_refuse(error, m4_str("newCounterHeapWithDescriptor: count %lu", (unsigned long)n));
	NSString* why = nil;
	X86SimMTL4CounterHeap* h = ts_heap_new(self, n, &why);
	if (!h) return m4_refuse(error, why);
	if (m4_log) m4_say("counter heap of %lu timestamps at %llu ticks a second", (unsigned long)n, (unsigned long long)h->frequency);
	return (__bridge id)(__bridge_retained void*)h;
}

static NSUInteger dev_counter_size(id self, SEL _cmd, MTL4CounterHeapType t)
{
	return t == MTL4CounterHeapTypeTimestamp ? sizeof(MTL4TimestampHeapEntry) : 0;
}

// The frequency a heap's handshake answers (a one-entry heap made once). Where the host carries no timestamps no heap is
// made, so no timestamp is ever converted with it: 10^9 then (a line says why).
static uint64_t dev_ts_freq(id self, SEL _cmd)
{
	static dispatch_once_t once;
	static uint64_t freq;
	dispatch_once(&once, ^{
		NSString* why = nil;
		X86SimMTL4CounterHeap* h = ts_heap_new(self, 1, &why);
		freq = h ? h->frequency : 0;
		if (!h) m4_say("refused: queryTimestampFrequency answers 10^9: %s", [why UTF8String]);
	});
	return freq ? freq : 1000000000ull;
}

id x86sim_link_device_handle(id dev, id f, const char* what);  // simshim_link.m

// -[MTLDevice functionHandleWithBinaryFunction:]: the pipeline-independent handle of the binary function's Metal 3
// function (simshim_link.m), which the table of every pipeline state that links the binary function takes
static id dev_fh_binary(id self, SEL _cmd, id f)
{
	if (![f isKindOfClass:[X86SimMTL4BinaryFunction class]]) {
		m4_say("refused: functionHandleWithBinaryFunction: of a %s, not an MTL4Compiler binary function",
		       class_getName([f class]));
		return nil;
	}
	X86SimMTL4BinaryFunction* b = f;
	if (!(b->_options & MTL4BinaryFunctionOptionPipelineIndependent)) {
		m4_say("note: functionHandleWithBinaryFunction: of %s, made without "
		       "MTL4BinaryFunctionOptionPipelineIndependent: nil, as Metal answers", [b->_name UTF8String]);
		return nil;
	}
	return x86sim_link_device_handle(self, b->_function, "functionHandleWithBinaryFunction:");
}

static id dev_tensor(id self, SEL _cmd, id d, NSError** error)
{
	return m4_refuse(error, @"MTLTensor is not carried yet");
}

static id dev_tensor_att(id self, SEL _cmd, id d, id att, NSError** error)
{
	return m4_refuse(error, @"MTLTensor is not carried yet");
}

static MTLSizeAndAlign dev_tensor_size(id self, SEL _cmd, id d)
{
	m4_say("refused: tensorSizeAndAlignWithDescriptor: (MTLTensor is not carried yet)");
	return (MTLSizeAndAlign){0, 0};
}

// A placement sparse buffer: a sparse buffer of the device's carrier heap of its page size (see "Sparse resources")
static void* dev_sparse_buffer(id self, SEL _cmd, NSUInteger len, MTLResourceOptions o, MTLSparsePageSize ps)
{
	(void)_cmd;
	uint32_t page = vkmtl_sparse_page_bytes(ps);
	const MTLResourceOptions heapBits = MTLResourceCPUCacheModeMask | MTLResourceStorageModeMask | MTLResourceHazardTrackingModeMask;
	const char* why = NULL;
	if (!page) why = "placementSparsePageSize is not MTLSparsePageSize16, 64 or 256";
	else if (((o & MTLResourceStorageModeMask) >> MTLResourceStorageModeShift) != MTLStorageModePrivate)
		why = "a sparse buffer that is not MTLResourceStorageModePrivate";
	id<MTLHeap> heap = why ? nil : sp_carrier(self, page);
	if (!why && !heap) why = "metalhostd's mtlvk offers no sparse resources";
	id<MTLBuffer> b = why ? nil : [heap newBufferWithLength:len options:(o & ~heapBits) | ([heap resourceOptions] & heapBits)];
	if (!why && !b) why = "metalhostd made none (its log says why)";
	if (why) {
		m4_say("refused: newBufferWithLength:%lu options:%#lx placementSparsePageSize:%ld: %s", (unsigned long)len,
		       (unsigned long)o, (long)ps, why);
		return NULL;
	}
	sp_set(b, k_sp_placement, page);
	return (__bridge_retained void*)b;  // new*: +1
}

static BOOL (*orig_supports_family)(id, SEL, MTLGPUFamily);
static BOOL dev_supports_family(id self, SEL _cmd, MTLGPUFamily f)
{
	if ((NSInteger)f == 5002 /* MTLGPUFamilyMetal4 */) return YES;
	return orig_supports_family ? orig_supports_family(self, _cmd, f) : NO;
}

// ---------------------------------------------------------------------------------------------------------------
// The Swift overlay's synchronous MTL4 calls (libswiftMetal's in a device SDK; the runtime's has none). Swift's
// calling convention: formal arguments, then Self's metadata (unused), self in swift_self; [T] of class or @objc
// protocol type is one word (native storage: count at +16, elements at +32; or an NSArray tagged with bit 62).

#define SWIFT __attribute__((swiftcall, used, visibility("default")))
#define SELF __attribute__((swift_context))  // clang's swift_context is the swiftself register (x20)

static NSUInteger swift_array(void* raw, id __unsafe_unretained** out, NSMutableArray** hold)
{
	uintptr_t v = (uintptr_t)raw;
	*hold = nil;
	if (!v) return 0;
	if (v & 0x8000000000000000ull) return 0;
	if (v & 0x4000000000000000ull) {
		id a = (__bridge id)(void*)(v & ~0x4000000000000000ull);
		NSMutableArray* m = m4_array();
		[m addObjectsFromArray:a];
		*hold = m;
		NSUInteger n = [m count];
		id __unsafe_unretained* c = (id __unsafe_unretained*)calloc(n + 1, sizeof(id));
		for (NSUInteger i = 0; i < n; i++) c[i] = [m objectAtIndex:i];
		*out = c;
		return n;
	}
	uintptr_t s = v & 0x0ffffffffffffff8ull;
	NSUInteger n = *(const NSUInteger*)(s + 16);
	*out = (id __unsafe_unretained*)(void*)(s + 32);
	return n;
}

static const void* swift_pod_array(void* raw, NSUInteger* n)
{
	uintptr_t v = (uintptr_t)raw;
	*n = 0;
	if (!v || (v & 0xc000000000000000ull)) return NULL;
	uintptr_t s = v & 0x0ffffffffffffff8ull;
	*n = *(const NSUInteger*)(s + 16);
	return (const void*)(s + 32);
}

#define WITH_ARRAY(arr, body)                                                          \
	do {                                                                               \
		id __unsafe_unretained* v_ = NULL;                                             \
		NSMutableArray* hold_ = nil;                                                   \
		NSUInteger n_ = swift_array(arr, &v_, &hold_);                                 \
		body;                                                                          \
		if (hold_) free(v_);                                                           \
	} while (0)

// MTL4CommandQueue.commit(_:options:)
SWIFT void m4s_commit(void* cbs, id options, const void* selfType, SELF id q)
	__asm__("_$sSo16MTL4CommandQueueP5MetalE6commit_7optionsySaySo0aB6Buffer_pG_So0A13CommitOptionsCSgtF");
SWIFT void m4s_commit(void* cbs, id options, const void* selfType, SELF id q)
{
	WITH_ARRAY(cbs, {
		if (options) [(id<MTL4CommandQueue>)q commit:v_ count:n_ options:options];
		else [(id<MTL4CommandQueue>)q commit:v_ count:n_];
	});
}

SWIFT void m4s_q_add_sets(void* sets, const void* selfType, SELF id q)
	__asm__("_$sSo16MTL4CommandQueueP5MetalE16addResidencySetsyySaySo15MTLResidencySet_pGF");
SWIFT void m4s_q_add_sets(void* sets, const void* selfType, SELF id q)
{
	WITH_ARRAY(sets, [(id<MTL4CommandQueue>)q addResidencySets:v_ count:n_]);
}

SWIFT void m4s_q_remove_sets(void* sets, const void* selfType, SELF id q)
	__asm__("_$sSo16MTL4CommandQueueP5MetalE19removeResidencySetsyySaySo15MTLResidencySet_pGF");
SWIFT void m4s_q_remove_sets(void* sets, const void* selfType, SELF id q)
{
	WITH_ARRAY(sets, [(id<MTL4CommandQueue>)q removeResidencySets:v_ count:n_]);
}

SWIFT void m4s_cb_use_sets(void* sets, const void* selfType, SELF id cb)
	__asm__("_$sSo17MTL4CommandBufferP5MetalE16useResidencySetsyySaySo15MTLResidencySet_pGF");
SWIFT void m4s_cb_use_sets(void* sets, const void* selfType, SELF id cb)
{
	WITH_ARRAY(sets, [(id<MTL4CommandBuffer>)cb useResidencySets:v_ count:n_]);
}

SWIFT void m4s_barrier_q(NSUInteger after, NSUInteger before, NSUInteger vis, const void* selfType, SELF id e)
	__asm__("_$sSo18MTL4CommandEncoderP5MetalE7barrier16afterQueueStages06beforeH017visibilityOptionsySo9MTLStagesV_AISo0a10VisibilityK0VtF");
SWIFT void m4s_barrier_q(NSUInteger after, NSUInteger before, NSUInteger vis, const void* selfType, SELF id e)
{
	[(id<MTL4CommandEncoder>)e barrierAfterQueueStages:after beforeStages:before visibilityOptions:vis];
}

SWIFT void m4s_barrier_bq(NSUInteger after, NSUInteger before, NSUInteger vis, const void* selfType, SELF id e)
	__asm__("_$sSo18MTL4CommandEncoderP5MetalE7barrier11afterStages011beforeQueueG017visibilityOptionsySo9MTLStagesV_AISo0a10VisibilityK0VtF");
SWIFT void m4s_barrier_bq(NSUInteger after, NSUInteger before, NSUInteger vis, const void* selfType, SELF id e)
{
	[(id<MTL4CommandEncoder>)e barrierAfterStages:after beforeQueueStages:before visibilityOptions:vis];
}

SWIFT void m4s_barrier_e(NSUInteger after, NSUInteger before, NSUInteger vis, const void* selfType, SELF id e)
	__asm__("_$sSo18MTL4CommandEncoderP5MetalE7barrier05afterC6Stages06beforecG017visibilityOptionsySo9MTLStagesV_AISo0a10VisibilityJ0VtF");
SWIFT void m4s_barrier_e(NSUInteger after, NSUInteger before, NSUInteger vis, const void* selfType, SELF id e)
{
	[(id<MTL4CommandEncoder>)e barrierAfterEncoderStages:after beforeEncoderStages:before visibilityOptions:vis];
}

SWIFT void m4s_viewports(void* arr, const void* selfType, SELF id e)
	__asm__("_$sSo24MTL4RenderCommandEncoderP5MetalE12setViewportsyySaySo11MTLViewportaGF");
SWIFT void m4s_viewports(void* arr, const void* selfType, SELF id e)
{
	NSUInteger n;
	const MTLViewport* v = swift_pod_array(arr, &n);
	if (n) [(id<MTL4RenderCommandEncoder>)e setViewports:v count:n];
}

SWIFT void m4s_scissors(void* arr, const void* selfType, SELF id e)
	__asm__("_$sSo24MTL4RenderCommandEncoderP5MetalE15setScissorRectsyySaySo14MTLScissorRectaGF");
SWIFT void m4s_scissors(void* arr, const void* selfType, SELF id e)
{
	NSUInteger n;
	const MTLScissorRect* v = swift_pod_array(arr, &n);
	if (n) [(id<MTL4RenderCommandEncoder>)e setScissorRects:v count:n];
}

SWIFT void m4s_amp_count(NSInteger count, const void* selfType, SELF id e)
	__asm__("_$sSo24MTL4RenderCommandEncoderP5MetalE27setVertexAmplificationCountyySiF");
SWIFT void m4s_amp_count(NSInteger count, const void* selfType, SELF id e)
{
	[(id<MTL4RenderCommandEncoder>)e setVertexAmplificationCount:(NSUInteger)count viewMappings:NULL];
}

// throwing calls: the error goes back in swift_error_result (an NSError is a valid Swift error box on Darwin)
#define SERR __attribute__((swift_error_result))

SWIFT void* m4s_make_rps(id desc, id dyn, id opts, const void* selfType, SELF id compiler, SERR void** error)
	__asm__("_$sSo12MTL4CompilerP5MetalE23makeRenderPipelineState10descriptor24dynamicLinkingDescriptor19compilerTaskOptionsSo09MTLRenderfG0_pSo0afK0C_So0aef7DynamicjK0CSgSo0abmN0CSgtKF");
SWIFT void* m4s_make_rps(id desc, id dyn, id opts, const void* selfType, SELF id compiler, SERR void** error)
{
	NSError* e = nil;
	id p = [(id<MTL4Compiler>)compiler newRenderPipelineStateWithDescriptor:desc dynamicLinkingDescriptor:dyn compilerTaskOptions:opts error:&e];
	if (!p) {
		*error = (__bridge_retained void*)(e ?: m4_error(6, @"x86Sim Metal 4: the render pipeline did not build"));
		return NULL;
	}
	return (__bridge_retained void*)p;
}

SWIFT void* m4s_make_cps(id desc, id dyn, id opts, const void* selfType, SELF id compiler, SERR void** error)
	__asm__("_$sSo12MTL4CompilerP5MetalE24makeComputePipelineState10descriptor24dynamicLinkingDescriptor19compilerTaskOptionsSo010MTLComputefG0_pSo0aefK0C_So0af12StageDynamicjK0CSgSo0abmN0CSgtKF");
SWIFT void* m4s_make_cps(id desc, id dyn, id opts, const void* selfType, SELF id compiler, SERR void** error)
{
	NSError* e = nil;
	id p = [(id<MTL4Compiler>)compiler newComputePipelineStateWithDescriptor:desc dynamicLinkingDescriptor:dyn compilerTaskOptions:opts error:&e];
	if (!p) {
		*error = (__bridge_retained void*)(e ?: m4_error(6, @"x86Sim Metal 4: the compute pipeline did not build"));
		return NULL;
	}
	return (__bridge_retained void*)p;
}

SWIFT void* m4s_make_rps_spec(id desc, id pipeline, const void* selfType, SELF id compiler, SERR void** error)
	__asm__("_$sSo12MTL4CompilerP5MetalE39makeRenderPipelineStateBySpecialization10descriptor8pipelineSo09MTLRenderfG0_pSo0aF10DescriptorC_SoAG_ptKF");
SWIFT void* m4s_make_rps_spec(id desc, id pipeline, const void* selfType, SELF id compiler, SERR void** error)
{
	NSError* e = nil;
	id p = [(id<MTL4Compiler>)compiler newRenderPipelineStateBySpecializationWithDescriptor:desc pipeline:pipeline error:&e];
	if (!p) {
		*error = (__bridge_retained void*)(e ?: m4_error(6, @"x86Sim Metal 4: the render pipeline did not build"));
		return NULL;
	}
	return (__bridge_retained void*)p;
}

// ---------------------------------------------------------------------------------------------------------------
// -[CAMetalLayer residencySet] (iOS 26): the set a Metal 4 app adds to its queue for the layer's drawables. The
// simulator's QuartzCore has none. A drawable's texture is bound by the render pass that draws into it, so the layer's
// set is an empty residency set of the layer's device (simshim_residency.c), made once per layer.

static const void* k_layer_set = &k_layer_set;

static id layer_residency_set(id self, SEL _cmd)
{
	(void)_cmd;
	id set = objc_getAssociatedObject(self, k_layer_set);
	if (set) return set;
	id dev = ((id(*)(id, SEL))objc_msgSend)(self, @selector(device));
	if (!dev) {
		id (*sysdev)(void) = (id(*)(void))dlsym(RTLD_DEFAULT, "MTLCreateSystemDefaultDevice");
		dev = sysdev ? sysdev() : nil;
	}
	NSError* e = nil;
	id desc = [CLS(MTLResidencySetDescriptor) new];
	set = dev && desc ? [dev newResidencySetWithDescriptor:desc error:&e] : nil;
	if (!set) {
		m4_say("refused: -[CAMetalLayer residencySet]: %s", e ? [[e description] UTF8String] : "no Metal device");
		return nil;
	}
	@synchronized(self)
	{
		id had = objc_getAssociatedObject(self, k_layer_set);
		if (had) return had;
		objc_setAssociatedObject(self, k_layer_set, set, OBJC_ASSOCIATION_RETAIN);
	}
	return set;
}

static void m4_layer(void)
{
	static int done;
	Class layer = done ? Nil : objc_getClass("CAMetalLayer");
	if (!layer) return;
	done = 1;
	if (!class_getInstanceMethod(layer, @selector(residencySet)))
		class_addMethod(layer, @selector(residencySet), (IMP)layer_residency_set, "@16@0:8");
}

// ---------------------------------------------------------------------------------------------------------------
// Setup: once MTLSimDriver's classes are there

static void put(Class c, const char* sel, IMP imp, const char* types)
{
	SEL s = sel_registerName(sel);
	if (!class_addMethod(c, s, imp, types)) method_setImplementation(class_getInstanceMethod(c, s), imp);
}

static void hook_getter(Class c, SEL s, IMP imp, IMP* orig)
{
	Method m = class_getInstanceMethod(c, s);
	if (!m) return;
	*orig = method_getImplementation(m);
	if (!class_addMethod(c, s, imp, method_getTypeEncoding(m))) method_setImplementation(m, imp);
}

// A method of MTLDevice on MTLSimDevice, typed as the protocol declares it (or as the class has it); replace: also
// where the class has one
static void put_dev(Class c, const char* sel, IMP imp, BOOL replace)
{
	SEL s = sel_registerName(sel);
	Method m = class_getInstanceMethod(c, s);
	if (m && !replace) return;
	Protocol* p = objc_getProtocol("MTLDevice");
	struct objc_method_description d = {NULL, NULL};
	if (p) d = protocol_getMethodDescription(p, s, YES, YES);
	if (p && !d.types) d = protocol_getMethodDescription(p, s, NO, YES);
	const char* types = d.types ? d.types : m ? method_getTypeEncoding(m) : NULL;
	if (types) put(c, sel, imp, types);
	else m4_say("note: -[MTLDevice %s] has no type encoding here: not added", sel);
}

// Metal 4's descriptor properties for placement sparse resources, kept with each descriptor and its copies
static void sp_descriptors(void)
{
	Class td = objc_getClass("MTLTextureDescriptor"), tdi = objc_getClass("MTLTextureDescriptorInternal");
	Class hd = objc_getClass("MTLHeapDescriptor"), hdi = objc_getClass("MTLHeapDescriptorInternal");
	SEL tp = sel_registerName("placementSparsePageSize"), hp = sel_registerName("maxCompatiblePlacementSparsePageSize");
	if (td && !class_respondsToSelector(tdi ?: td, tp)) {
		class_addMethod(td, tp, (IMP)td_page, "q16@0:8");
		class_addMethod(td, sel_registerName("setPlacementSparsePageSize:"), (IMP)td_set_page, "v24@0:8q16");
		hook_getter(tdi ?: td, @selector(copyWithZone:), (IMP)td_copy, (IMP*)&orig_td_copy);
	}
	if (hd && !class_respondsToSelector(hdi ?: hd, hp)) {
		class_addMethod(hd, hp, (IMP)hd_max, "q16@0:8");
		class_addMethod(hd, sel_registerName("setMaxCompatiblePlacementSparsePageSize:"), (IMP)hd_set_max, "v24@0:8q16");
		hook_getter(hdi ?: hd, @selector(copyWithZone:), (IMP)hd_copy, (IMP*)&orig_hd_copy);
	}
}

// Metal 3's sparse heaps, their textures, the resource state encoder and the device's sparse queries, with or without
// Metal 4 (X86SIM_METAL4=0). Like m4_added: for every image dyld adds, and again by shim_mtl4_load after each dlopen.
static void sp_added(const struct mach_header* mh, intptr_t slide)
{
	static int sp_done;
	(void)mh, (void)slide;
	if (__atomic_load_n(&sp_done, __ATOMIC_ACQUIRE)) return;
	Class dev = objc_getClass("MTLSimDevice"), heap = objc_getClass("MTLSimHeap"), res = objc_getClass("MTLSimResource"),
	      tex = objc_getClass("MTLSimTexture"), buf = objc_getClass("MTLSimBuffer"), cb = objc_getClass("MTLSimCommandBuffer");
	if (!dev || !heap || !res || !tex || !buf || !cb) return;
	// once: hook_getter keeps the original, and a second pass would keep its own hook as the original
	if (__atomic_exchange_n(&sp_done, 1, __ATOMIC_ACQ_REL)) return;

	hook_getter(dev, @selector(newHeapWithDescriptor:), (IMP)sp_new_heap, (IMP*)&orig_new_heap);
	hook_getter(heap, @selector(newTextureWithDescriptor:), (IMP)sp_heap_tex, (IMP*)&orig_heap_tex);
	hook_getter(res, @selector(heap), (IMP)sp_res_heap, (IMP*)&orig_res_heap);
	hook_getter(tex, @selector(isSparse), (IMP)sp_tex_sparse, (IMP*)&orig_tex_sparse);
	hook_getter(tex, @selector(firstMipmapInTail), (IMP)sp_first_tail, (IMP*)&orig_first_tail);
	hook_getter(tex, @selector(tailSizeInBytes), (IMP)sp_tail_size, (IMP*)&orig_tail_size);
	put(tex, "sparseTextureTier", (IMP)sp_tex_tier, "q16@0:8");
	put(buf, "sparseBufferTier", (IMP)sp_buf_tier, "q16@0:8");
	put(cb, "resourceStateCommandEncoder", (IMP)cb_state_encoder, "@16@0:8");
	put(cb, "resourceStateCommandEncoderWithDescriptor:", (IMP)cb_state_encoder_d, "@24@0:8@16");
	put_dev(dev, "sparseTileSizeWithTextureType:pixelFormat:sampleCount:", (IMP)dev_tile, YES);
	put_dev(dev, "sparseTileSizeWithTextureType:pixelFormat:sampleCount:sparsePageSize:", (IMP)dev_tile_p, YES);
	put_dev(dev, "sparseTileSizeInBytes", (IMP)dev_tile_bytes, YES);
	put_dev(dev, "sparseTileSizeInBytesForSparsePageSize:", (IMP)dev_tile_bytes_p, YES);
	// Metal's own (_MTLDevice) where MTLSimDevice has them: they need no device
	put_dev(dev, "convertSparsePixelRegions:toTileRegions:withTileSize:alignmentMode:numRegions:", (IMP)dev_pixel_to_tile, NO);
	put_dev(dev, "convertSparseTileRegions:toPixelRegions:withTileSize:numRegions:", (IMP)dev_tile_to_pixel, NO);
	if (m4_log) m4_say("sparse resources hooked (MTLSimDevice)");
}

// Called for every image dyld adds, and again by shim_mtl4_load after each dlopen (simshim.c): dyld calls a dlopen's
// add-image callbacks before the image's classes are registered, and Metal dlopens MTLSimDriver only when the first
// device is made. A process that loads no image after that (a game whose next step is newMTL4CommandQueue) had no
// Metal 4: "-[MTLSimDevice newMTL4CommandQueue]: unrecognized selector".
static void m4_added(const struct mach_header* mh, intptr_t slide)
{
	static int done;
	(void)mh, (void)slide;
	m4_layer();
	if (__atomic_load_n(&done, __ATOMIC_ACQUIRE)) return;
	Class dev = objc_getClass("MTLSimDevice"), buf = objc_getClass("MTLSimBuffer"), tex = objc_getClass("MTLSimTexture"),
	      smp = objc_getClass("MTLSimSamplerState");
	if (!dev || !buf || !tex || !smp) return;
	// once: hook_getter keeps the original, and a second pass would keep its own hook as the original
	if (__atomic_exchange_n(&done, 1, __ATOMIC_ACQ_REL)) return;

	// simshim.c's real resource IDs first, so the hooks below wrap them (and are never replaced by them)
	shim_rid_install();
	hook_getter(buf, @selector(gpuAddress), (IMP)hk_buf_addr, (IMP*)&orig_buf_addr);
	hook_getter(tex, @selector(gpuResourceID), (IMP)hk_tex_rid, (IMP*)&orig_tex_rid);
	hook_getter(smp, @selector(gpuResourceID), (IMP)hk_smp_rid, (IMP*)&orig_smp_rid);

	stage_sel[ST_VERTEX] = (stage_sels){@selector(setVertexBuffer:offset:atIndex:), @selector(setVertexTexture:atIndex:), @selector(setVertexSamplerState:atIndex:)};
	stage_sel[ST_FRAGMENT] = (stage_sels){@selector(setFragmentBuffer:offset:atIndex:), @selector(setFragmentTexture:atIndex:), @selector(setFragmentSamplerState:atIndex:)};
	stage_sel[ST_TILE] = (stage_sels){@selector(setTileBuffer:offset:atIndex:), @selector(setTileTexture:atIndex:), @selector(setTileSamplerState:atIndex:)};
	stage_sel[ST_OBJECT] = (stage_sels){@selector(setObjectBuffer:offset:atIndex:), @selector(setObjectTexture:atIndex:), @selector(setObjectSamplerState:atIndex:)};
	stage_sel[ST_MESH] = (stage_sels){@selector(setMeshBuffer:offset:atIndex:), @selector(setMeshTexture:atIndex:), @selector(setMeshSamplerState:atIndex:)};
	compute_sel = (stage_sels){@selector(setBuffer:offset:atIndex:), @selector(setTexture:atIndex:), @selector(setSamplerState:atIndex:)};

	hook_getter(dev, @selector(newDefaultLibrary), (IMP)hk_lib_default, (IMP*)&orig_lib_default);
	hook_getter(dev, @selector(newDefaultLibraryWithBundle:error:), (IMP)hk_lib_bundle, (IMP*)&orig_lib_bundle);
	hook_getter(dev, @selector(newLibraryWithURL:error:), (IMP)hk_lib_url, (IMP*)&orig_lib_url);
	hook_getter(dev, @selector(newLibraryWithFile:error:), (IMP)hk_lib_file, (IMP*)&orig_lib_file);

	put(dev, "newMTL4CommandQueue", (IMP)dev_queue, "@16@0:8");
	put(dev, "newMTL4CommandQueueWithDescriptor:error:", (IMP)dev_queue_d, "@32@0:8@16^@24");
	put(dev, "newCommandAllocator", (IMP)dev_alloc, "@16@0:8");
	put(dev, "newCommandAllocatorWithDescriptor:error:", (IMP)dev_alloc_d, "@32@0:8@16^@24");
	put(dev, "newCommandBuffer", (IMP)dev_cb, "@16@0:8");
	put(dev, "newArgumentTableWithDescriptor:error:", (IMP)dev_table, "@32@0:8@16^@24");
	put(dev, "newCompilerWithDescriptor:error:", (IMP)dev_compiler, "@32@0:8@16^@24");
	put(dev, "newArchiveWithURL:error:", (IMP)dev_archive, "@32@0:8@16^@24");
	put(dev, "newPipelineDataSetSerializerWithDescriptor:", (IMP)dev_serializer, "@24@0:8@16");
	put(dev, "newCounterHeapWithDescriptor:error:", (IMP)dev_counter_heap, "@32@0:8@16^@24");
	put(dev, "sizeOfCounterHeapEntry:", (IMP)dev_counter_size, "Q24@0:8q16");
	put(dev, "queryTimestampFrequency", (IMP)dev_ts_freq, "Q16@0:8");
	put(dev, "functionHandleWithBinaryFunction:", (IMP)dev_fh_binary, "@24@0:8@16");
	put(dev, "newTensorWithDescriptor:error:", (IMP)dev_tensor, "@32@0:8@16^@24");
	put(dev, "newTensorWithDescriptor:attachments:error:", (IMP)dev_tensor_att, "@40@0:8@16@24^@32");
	put(dev, "tensorSizeAndAlignWithDescriptor:", (IMP)dev_tensor_size, "{?=QQ}24@0:8@16");
	// Metal 4's placement sparse resources (see "Sparse resources")
	put(dev, "newBufferWithLength:options:placementSparsePageSize:", (IMP)dev_sparse_buffer, "@40@0:8Q16Q24q32");
	hook_getter(dev, @selector(newTextureWithDescriptor:), (IMP)sp_dev_tex, (IMP*)&orig_dev_tex);
	put(dev, "supportsPlacementSparse", (IMP)dev_sparse_offered, "B16@0:8");
	sp_descriptors();
	Method sf = class_getInstanceMethod(dev, @selector(supportsFamily:));
	if (sf) {
		orig_supports_family = (BOOL(*)(id, SEL, MTLGPUFamily))method_getImplementation(sf);
		put(dev, "supportsFamily:", (IMP)dev_supports_family, method_getTypeEncoding(sf));
	}
	if (m4_log) m4_say("Metal 4 on (MTLSimDevice)");
}

// whether this process installs the Metal 4 layer (simshim.c shim_hooks_report)
__attribute__((visibility("hidden"))) _Bool shim_mtl4_on(void)
{
	return m4_on;
}

// after each dlopen (simshim.c shim_metal_dlopen): MTLSimDriver's classes are registered by then
__attribute__((visibility("hidden"))) void shim_mtl4_load(void)
{
	sp_added(NULL, 0);
	if (m4_on) m4_added(NULL, 0);
}

__attribute__((constructor)) static void shim_mtl4_setup(void)
{
	_dyld_register_func_for_add_image(sp_added);  // Metal 3's sparse resources: not Metal 4's switch
	const char* e = getenv("X86SIM_METAL4");
	if (e && strcmp(e, "0") == 0) return;
	m4_log = e && strcmp(e, "log") == 0;
	m4_on = 1;
	_dyld_register_func_for_add_image(m4_added);
}
#else
__attribute__((visibility("hidden"))) void shim_mtl4_load(void) {}
__attribute__((visibility("hidden"))) _Bool shim_mtl4_on(void) { return 0; }
#endif  // the SDK declares Metal 4
