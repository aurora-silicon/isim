// x86Sim: libvkmtl.dylib -- our MTLDevice for the Metal simulator service (metalhostd).
//
// Apple's MTLSimImplementation (the server half of the iOS simulator's Metal transport) replays every app's
// Metal calls on the device MTLCreateSystemDefaultDevice() returns in its process. In metalhostd that is
// VKMTLDevice: Metal objects that forward to mtlvk, a native Linux process running them on Vulkan, over a
// Unix socket in the VKMTL protocol (vkmtl_proto.h). Buffer memory goes over without copies: the memfd
// behind the pages (Darling syscall 599) is passed with SCM_RIGHTS and mtlvk imports the same pages.
//
// Stages 1-3 of PLAN.md: device info, buffers, textures (replaceRegion/getBytes), blit encoders, render
// passes that only clear, command buffers with handlers, shared events, fences. Stage 4: libraries
// (metallibs, translated to SPIR-V by mtlvk), functions with constants, compute pipeline states, samplers,
// compute encoders, GPU addresses of buffers (the runtime's: shaders read pointers through them). Stage 5:
// render pipeline states (vertex descriptors, blending, attachment formats), depth-stencil states, render
// encoders (state, bindings, draws), textures over buffers and IOSurfaces (the surface's pages from
// iosurfaced, imported without copies). Anything else is logged ("vkmtl: unimplemented") and answers zero/nil.
#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#import <IOSurface/IOSurfaceRef.h>
#import <objc/runtime.h>
#import <objc/message.h>
#import <objc/objc-exception.h>
// The iOS / tvOS / watchOS simulator SDKs' Metal headers leave MTLSharedTextureHandle out (the visionOS one has it);
// the class is in every runtime's Metal and only used here as a pointer type.
@class MTLSharedTextureHandle;
#import <mach/mach.h>
#import <mach/mach_time.h>
#import <dlfcn.h>
#import <mach-o/dyld.h>
#import <mach-o/loader.h>
#import <sys/mman.h>
#import <sys/socket.h>
#import <sys/un.h>
#import <pthread.h>
#import <stdatomic.h>
#import <fcntl.h>
#import <errno.h>
#import <string.h>
#import <unistd.h>
#import <signal.h>
#include "simshim_tilestream.h"
#include "vkmtl_proto.h"
#include "vkmtl_reach.h"
#include "vkmtl_link.h"
#include "vkmtl_runs.h"
#include "vkmtl_client.h"
#include "vkmtl_carry.h"
#include "vkmtl_failtime.h"
#include "vkmtl_fault.h"
#include "simshim_icbwire.h"
#include "simshim_meshstream.h"
#include "vkmtl_ibcarry.h"
#include "vkmtl_sparse_carrier.h"
#include "vkmtl_sparse_shim.h"
#include "simshim_features.h"
#include "surf_work.h"

// The command buffers mtlvk has, and which of them run with no more help from a program: where vk_work counts them
static runs_list g_runs;
static pthread_mutex_t g_runs_lock = PTHREAD_MUTEX_INITIALIZER;
static void vk_surfaces_move(void);
static void vk_surfaces_lost(void);

#define VKLOG(...) do { fprintf(stderr, "vkmtl: " __VA_ARGS__); fputc('\n', stderr); fflush(stderr); } while (0)
static int g_verbose;
// A known gap an app has met (docs/METAL.md, "Known gaps in what an app is told"): said once a process, always
#define VK_GAP_ONCE(...) do { static int said; if (!__atomic_exchange_n(&said, 1, __ATOMIC_RELAXED)) VKLOG("known gap: " __VA_ARGS__); } while (0)
// mtlvk takes VKMTL_C_TOUCH (its HELLO reply offered VKMTL_FEATURE_TOUCH): command buffers report what they reach
// without naming it (vkmtl_reach.h)
static BOOL g_vk_touch, g_vk_as;
// mtlvk takes VKMTL_C_RE_BARRIER (its HELLO reply offered VKMTL_FEATURE_RE_BARRIER)
static BOOL g_vk_re_barrier;
static BOOL g_vk_visibility;  // VKMTL_FEATURE_VISIBILITY: mtlvk counts occlusion queries
static uint32_t g_vk_offers;  // VKMTL_OFFERS_*: what the GPU offers
// mtlvk takes VKMTL_C_QUEUE_BARRIER (its HELLO reply offered VKMTL_FEATURE_QUEUE_BARRIER)
static BOOL g_vk_qbar;
// mtlvk takes VKMTL_TS_INFO and VKMTL_C_TIMESTAMP (its HELLO reply offered VKMTL_FEATURE_TIMESTAMPS)
static BOOL g_vk_ts;
// mtlvk answers VKMTL_LINK_REACH (its HELLO reply offered VKMTL_FEATURE_LINK_REACH)
static BOOL g_vk_link_reach;
// mtlvk takes indirect command buffers (VKMTL_FEATURE_ICB; see the "Indirect command buffers" section)
static BOOL g_vk_icb;
static void vk_icb_flush(void);
static BOOL vk_is_icb(id r);
// mtlvk runs Metal natively on Apple's GPU (its HELLO reply offered VKMTL_FEATURE_NATIVE_AGX): the device answers
// what Apple's GPUs answer where that differs from what any Vulkan device takes
static BOOL g_vk_native;
// mtlvk takes sparse resources (VKMTL_FEATURE_SPARSE: requests 76-79, commands 95-96; see the "Sparse resources"
// notes at VKMTLHeap). Without it sparse heaps are refused as before.
static BOOL g_vk_sparse;
static BOOL g_vk_event_wait;  // HELLO offered VKMTL_FEATURE_EVENT_WAIT: waits for event values are mtlvk's, not polled
static BOOL g_vk_fmt_holds;   // HELLO offered VKMTL_FEATURE_FMT_HOLDS
static BOOL g_vk_abandon;     // HELLO offered VKMTL_FEATURE_QUEUE_ABANDON
static __thread vkmtl_client* t_client;  // the app this thread works for (vkmtl_client.h), NULL: none, or not known
#define VKTRACE(...) do { if (g_verbose) VKLOG(__VA_ARGS__); } while (0)

// Platforms 1: the same libSystem symbol under another name (tvOS/watchOS headers mark syscall() unavailable)
extern int x86sim_syscall(int, ...) __asm("_syscall");
#define SYS_X86SIM_MEMFD_FOR_REGION 599

// ---------------------------------------------------------------------------------------------------------
// Connection to mtlvk

static int g_sock = -1;
static pthread_mutex_t g_send_lock = PTHREAD_MUTEX_INITIALIZER;
static _Atomic uint64_t g_seq = 1;
static _Atomic uint64_t g_next_id = 1;

typedef struct pending { uint64_t seq; void* data; uint32_t size; int done; struct pending* next; } pending;
static pending* g_pending;
static pthread_mutex_t g_plock = PTHREAD_MUTEX_INITIALIZER;
static pthread_cond_t g_pcond = PTHREAD_COND_INITIALIZER;

static uint64_t vk_new_id(void) { return atomic_fetch_add(&g_next_id, 1); }

static int write_all(int fd, const void* p, size_t n) {
	const char* c = p;
	while (n) {
		ssize_t w = write(fd, c, n);
		if (w < 0) { if (errno == EINTR) continue; return -1; }
		c += w; n -= w;
	}
	return 0;
}
static int read_all(int fd, void* p, size_t n) {
	char* c = p;
	while (n) {
		ssize_t r = read(fd, c, n);
		if (r < 0) { if (errno == EINTR) continue; return -1; }
		if (r == 0) return -1;
		c += r; n -= r;
	}
	return 0;
}

// Sends one message (with an fd as SCM_RIGHTS when fd >= 0).
static void vk_send_seq(uint32_t op, uint64_t seq, const void* payload, uint32_t size, int fd) {
	// queued indirect command encodings go first: everything after them observes them
	if (op != VKMTL_ICB_ENCODE) vk_icb_flush();
	vkmtl_hdr h = { op, size, seq };
	pthread_mutex_lock(&g_send_lock);
	if (g_sock < 0) { pthread_mutex_unlock(&g_send_lock); return; }
	if (fd >= 0) {
		struct iovec iov = { &h, sizeof(h) };
		union { struct cmsghdr c; char buf[CMSG_SPACE(sizeof(int))]; } u;
		memset(&u, 0, sizeof(u));
		struct msghdr m = { 0 };
		m.msg_iov = &iov; m.msg_iovlen = 1;
		m.msg_control = u.buf; m.msg_controllen = sizeof(u.buf);
		struct cmsghdr* c = CMSG_FIRSTHDR(&m);
		c->cmsg_level = SOL_SOCKET; c->cmsg_type = SCM_RIGHTS; c->cmsg_len = CMSG_LEN(sizeof(int));
		memcpy(CMSG_DATA(c), &fd, sizeof(int));
		ssize_t n;
		do { n = sendmsg(g_sock, &m, 0); } while (n < 0 && errno == EINTR);
		if (n != sizeof(h)) VKLOG("sendmsg with fd: %zd errno %d", n, errno);
	} else {
		write_all(g_sock, &h, sizeof(h));
	}
	if (size) write_all(g_sock, payload, size);
	pthread_mutex_unlock(&g_send_lock);
}
static void vk_send(uint32_t op, const void* payload, uint32_t size) { vk_send_seq(op, 0, payload, size, -1); }

// Sends a request and waits for its reply. Returns the reply payload (malloc'd; caller frees) or NULL.
static void* vk_call_fd(uint32_t op, const void* payload, uint32_t size, int fd, uint32_t* out_size) {
	pending p = { atomic_fetch_add(&g_seq, 1), NULL, 0, 0, NULL };
	pthread_mutex_lock(&g_plock);
	p.next = g_pending; g_pending = &p;
	pthread_mutex_unlock(&g_plock);
	vk_send_seq(op, p.seq, payload, size, fd);
	pthread_mutex_lock(&g_plock);
	while (!p.done && g_sock >= 0) pthread_cond_wait(&g_pcond, &g_plock);
	for (pending** pp = &g_pending; *pp; pp = &(*pp)->next) if (*pp == &p) { *pp = p.next; break; }
	pthread_mutex_unlock(&g_plock);
	if (out_size) *out_size = p.size;
	return p.data;
}
static void* vk_call(uint32_t op, const void* payload, uint32_t size, uint32_t* out_size) { return vk_call_fd(op, payload, size, -1, out_size); }

@class VKMTLCommandBuffer;
// what is known of a failed command buffer besides Internal or Timeout: Metal's own code (0: not known), the command that
// failed (VK_NO_COMMAND: not known) and why (malloc'd, or NULL)
typedef struct { uint32_t code, command; char* why; } vk_failure;
#define VK_NO_COMMAND 0xffffffffu
static void vk_cb_done(uint64_t cb, uint32_t status, uint32_t error, double start, double end, vk_failure f);
static void vk_event_answer(uint64_t wait, uint32_t status);
static void vk_event_waits_lost(void);

static void* vk_reader(void* arg) {
	(void)arg;
	pthread_setname_np("vkmtl.reader");
	for (;;) {
		vkmtl_hdr h;
		if (read_all(g_sock, &h, sizeof(h)) < 0) break;
		void* data = h.size ? malloc(h.size) : NULL;
		if (h.size && read_all(g_sock, data, h.size) < 0) { free(data); break; }
		if (h.op & VKMTL_REPLY) {
			pthread_mutex_lock(&g_plock);
			for (pending* p = g_pending; p; p = p->next) if (p->seq == h.seq) { p->data = data; p->size = h.size; p->done = 1; data = NULL; break; }
			pthread_cond_broadcast(&g_pcond);
			pthread_mutex_unlock(&g_plock);
			free(data);
		} else if (h.op == VKMTL_EV_CB_DONE && h.size >= 32) {
			uint64_t cb; uint32_t st, er; double t0, t1;
			memcpy(&cb, data, 8); memcpy(&st, (char*)data + 8, 4); memcpy(&er, (char*)data + 12, 4);
			memcpy(&t0, (char*)data + 16, 8); memcpy(&t1, (char*)data + 24, 8);
			vk_failure f = { 0, VK_NO_COMMAND, NULL };
			if (h.size >= 48) {
				uint32_t len;
				memcpy(&f.code, (char*)data + 32, 4); memcpy(&f.command, (char*)data + 36, 4); memcpy(&len, (char*)data + 40, 4);
				if (len <= h.size - 48) f.why = strndup((char*)data + 48, len);
			}
			free(data);
			vk_cb_done(cb, st, er, t0, t1, f);
		} else if (h.op == VKMTL_EV_EVENT && h.size >= 24) {
			uint64_t wait; uint32_t st;
			memcpy(&wait, data, 8); memcpy(&st, (char*)data + 16, 4);
			free(data);
			vk_event_answer(wait, st);
		} else {
			free(data);
		}
	}
	VKLOG("connection to mtlvk lost");
	// x86Sim: without mtlvk every object fails (a black screen in CA). Exit, so the clients' connections end and
	// launchd's next metalhostd (started on demand) refuses new clients until mtlvk is back: they then get no
	// device and fall back to software rendering (see metalhostd.m).
	// (exit on the main queue: an _exit() from this thread while others were inside darlingserver calls made
	// darlingserver abort in Thread::setPendingCall and took the whole simulator down)
	if (!getenv("X86SIM_VKMTL_KEEP_ON_LOSS")) dispatch_async(dispatch_get_main_queue(), ^{ exit(2); });
	pthread_mutex_lock(&g_plock);
	g_sock = -1;
	pthread_cond_broadcast(&g_pcond);
	pthread_mutex_unlock(&g_plock);
	vk_event_waits_lost();
	vk_surfaces_lost();
	return NULL;
}

// mtlvk's socket ($X86SIM_MTLVK_SOCKET, a Linux path) as seen from Darling.
void VKMTLSocketAddress(struct sockaddr_un* a) {
	const char* path = getenv("X86SIM_MTLVK_SOCKET");
	memset(a, 0, sizeof(*a));
	a->sun_family = AF_UNIX;
	snprintf(a->sun_path, sizeof(a->sun_path), "/Volumes/SystemRoot%s", path ? path : VKMTL_SOCKET_DEFAULT);
}

static int vk_connect(void) {
	struct sockaddr_un a;
	VKMTLSocketAddress(&a);
	const char* full = a.sun_path;
	for (int attempt = 0; attempt < 50; attempt++) {
		int s = socket(AF_UNIX, SOCK_STREAM, 0);
		if (connect(s, (struct sockaddr*)&a, sizeof(a)) == 0) {
			g_sock = s;
			pthread_t t;
			pthread_create(&t, NULL, vk_reader, NULL);
			return 0;
		}
		if (attempt == 0) VKLOG("connect %s: errno %d (retrying)", full, errno);
		close(s);
		usleep(100000);
	}
	VKLOG("no mtlvk at %s", full);
	return -1;
}

// little-endian payload builder
typedef struct { char* p; size_t n, cap; } wbuf;
static void wb_put(wbuf* b, const void* v, size_t n) {
	if (b->n + n > b->cap) { b->cap = (b->n + n) * 2 + 64; b->p = realloc(b->p, b->cap); }
	memcpy(b->p + b->n, v, n); b->n += n;
}
static void wb_u32(wbuf* b, uint32_t v) { wb_put(b, &v, 4); }
static void wb_u64(wbuf* b, uint64_t v) { wb_put(b, &v, 8); }

// ---------------------------------------------------------------------------------------------------------
// Forwarding base: logs selectors we don't implement (answering zero) instead of raising

static const char* const kProtocols[] = { "MTLDevice", "MTLBuffer", "MTLTexture", "MTLResource", "MTLAllocation",
	"MTLCommandQueue", "MTLCommandBuffer", "MTLBlitCommandEncoder", "MTLRenderCommandEncoder", "MTLCommandEncoder",
	"MTLSharedEvent", "MTLEvent", "MTLFence", "MTLComputeCommandEncoder", "MTLLibrary", "MTLFunction",
	"MTLAccelerationStructure", "MTLAccelerationStructureCommandEncoder",
	"MTLComputePipelineState", "MTLSamplerState", "MTLRenderPipelineState", "MTLDepthStencilState",
	"MTLIndirectCommandBuffer", "MTLIndirectRenderCommand", "MTLIndirectComputeCommand", NULL };

@interface VKMTLObject : NSObject {
@public
	uint64_t _vkid;
	NSString* _label;
}
@property (copy) NSString* label;
@end

// Platforms 2: every resource mtlvk makes is hazard-tracked. Fences (updateFence/waitForFence) and render encoders'
// memory barriers are not carried to mtlvk, so an untracked resource had nothing ordering its uses: RealityKit renders
// its environment into an untracked texture and composes it into the frame in a later pass ordered only by a fence,
// and the compose read the texture while it was still being drawn (each visionOS frame showed a room part-drawn at a
// different point: black walls, missing furniture). Metal's automatic tracking orders at least as much as the
// program's fences would. The client still sees the options it asked for.
static inline MTLResourceOptions vk_tracked(MTLResourceOptions o) {
	return (o & ~(MTLResourceOptions)MTLResourceHazardTrackingModeMask) | MTLResourceHazardTrackingModeTracked;
}

@implementation VKMTLObject
@synthesize label = _label;
- (void)dealloc { [_label release]; [super dealloc]; }
- (NSMethodSignature*)methodSignatureForSelector:(SEL)sel {
	NSMethodSignature* s = [super methodSignatureForSelector:sel];
	if (s) return s;
	for (int i = 0; kProtocols[i]; i++) {
		Protocol* p = objc_getProtocol(kProtocols[i]);
		if (!p) continue;
		for (int req = 1; req >= 0; req--) {
			struct objc_method_description d = protocol_getMethodDescription(p, sel, req, YES);
			if (d.types) return [NSMethodSignature signatureWithObjCTypes:d.types];
		}
	}
	// unknown: guess object-sized arguments and return
	const char* n = sel_getName(sel);
	char types[64] = "@@:";
	for (const char* c = n; *c && strlen(types) < sizeof(types) - 2; c++) if (*c == ':') strcat(types, "@");
	return [NSMethodSignature signatureWithObjCTypes:types];
}
- (void)forwardInvocation:(NSInvocation*)inv {
	VKLOG("unimplemented -[%s %s]", class_getName([self class]), sel_getName(inv.selector));
	NSUInteger n = inv.methodSignature.methodReturnLength;
	if (n) {
		void* z = calloc(1, n);
		[inv setReturnValue:z];
		free(z);
	}
}
@end

// ---------------------------------------------------------------------------------------------------------
// Device

@interface VKMTLDevice : VKMTLObject {
@public
	NSString* _name;
	uint64_t _registryID, _workingSet, _maxBufferLength;
	BOOL _unified;
	NSUInteger _profile;
}
@end

static VKMTLDevice* g_device;

@interface VKMTLResource : VKMTLObject {
@public
	MTLResourceOptions _options;
	uint64_t _heapKey;         // made from a VKMTLHeap: its key (vkmtl_reach.h), 0 otherwise
	NSUInteger _heapBytes;     // what it holds of that heap's usedSize; 0 once aliasable
	BOOL _aliasable;
}
@end

// The bytes of each heap its resources hold (VKMTLHeap -usedSize), by the heap's key: a resource does not keep its heap,
// and gives its bytes back when it is freed or made aliasable.
static pthread_mutex_t g_heap_used_lock = PTHREAD_MUTEX_INITIALIZER;
static CFMutableDictionaryRef g_heap_used;
static NSUInteger vk_heap_used(uint64_t key, NSInteger add) {
	pthread_mutex_lock(&g_heap_used_lock);
	if (!g_heap_used) g_heap_used = CFDictionaryCreateMutable(NULL, 0, NULL, NULL);
	NSUInteger n = (NSUInteger)CFDictionaryGetValue(g_heap_used, (const void*)(uintptr_t)key) + (NSUInteger)add;
	if (n) CFDictionarySetValue(g_heap_used, (const void*)(uintptr_t)key, (const void*)n);
	else CFDictionaryRemoveValue(g_heap_used, (const void*)(uintptr_t)key);
	pthread_mutex_unlock(&g_heap_used_lock);
	return n;
}
static void vk_heap_give_back(VKMTLResource* r) {
	NSUInteger n = __atomic_exchange_n(&r->_heapBytes, 0, __ATOMIC_RELAXED);
	if (n) vk_heap_used(r->_heapKey, -(NSInteger)n);
}

@implementation VKMTLResource
- (id<MTLDevice>)device { return (id<MTLDevice>)g_device; }
- (MTLResourceOptions)resourceOptions { return _options; }
- (MTLCPUCacheMode)cpuCacheMode { return (MTLCPUCacheMode)(_options & 0xf); }
- (MTLStorageMode)storageMode { return (MTLStorageMode)((_options >> 4) & 0xf); }
- (MTLHazardTrackingMode)hazardTrackingMode { return (MTLHazardTrackingMode)((_options >> 8) & 0x3); }
- (MTLPurgeableState)setPurgeableState:(MTLPurgeableState)state {
	if (state == MTLPurgeableStateVolatile || state == MTLPurgeableStateEmpty)
		VK_GAP_ONCE("setPurgeableState:%lu: nothing is purged, the memory stays taken", (unsigned long)state);
	return MTLPurgeableStateNonVolatile;
}
// Its heap may hand its bytes out again. Each resource has memory of its own here (a placement heap's overlaps are
// ordered, vkmtl_place), so what it holds stays as it was: Metal calls it undefined.
- (void)makeAliasable { if (_heapKey) { _aliasable = YES; vk_heap_give_back(self); } }
- (BOOL)isAliasable { return _aliasable; }
- (id<MTLHeap>)heap { return nil; }
- (NSUInteger)heapOffset { return 0; }
- (NSUInteger)unfilteredResourceOptions { return _options; }
- (uint64_t)uniqueIdentifier { return _vkid; }
- (BOOL)isPurgeable { return NO; }
- (void)dealloc {
	if (_heapKey) vk_heap_give_back(self);
	if (_heapKey && _vkid) { vkr_heap_remove(_heapKey, _vkid); vkmtl_place_remove(_heapKey, _vkid); }
	if (_vkid) vk_send(VKMTL_OBJ_DEL, &_vkid, 8);  // VKMTLBuffer/VKMTLTexture sent it already (and cleared _vkid)
	[super dealloc];
}
@end

// ---------------------------------------------------------------------------------------------------------
// Buffers

@interface VKMTLBuffer : VKMTLResource {
@public
	void* _contents;
	NSUInteger _length;
	size_t _ownedLen;          // our own mmap (newBufferWithLength/Bytes)
	void (^_deallocator)(void*, NSUInteger);
	BOOL _copied;              // mtlvk holds a copy: BUF_WRITE before commits, BUF_READ after
	uint64_t _gpuAddress;      // the buffer's address in mtlvk's (the runtime's) GPU address space
	BOOL _hasArgs;             // an argument encoder wrote into it: its slots are in vkmtl_reach.h
	BOOL _tsHeap;              // a Metal 4 counter heap's (vkmtl_ts_header, CARRIED): its entry fills are timestamps
	uint64_t _tsCount;         // its entries, as its header said then
	bool _carryBuf;            // the serializer carriers' handshake buffer: a blit encoder's fill of it is a queue barrier
	uint32_t _sparsePage;      // a sparse buffer's page size (bytes; 0: not sparse): no memory of its own
}
@end

// x86Sim Metal 4 counter heaps (vkmtl_proto.h vkmtl_ts_header): what mtlvk answered VKMTL_TS_INFO, asked once
static pthread_once_t g_ts_once = PTHREAD_ONCE_INIT;
static uint64_t g_ts_frequency;  // 0: refused
static char g_ts_why[88];
static void vk_ts_ask(void)
{
	if (!g_vk_ts) {
		snprintf(g_ts_why, sizeof g_ts_why, "mtlvk does not carry GPU timestamps (no VKMTL_FEATURE_TIMESTAMPS)");
		return;
	}
	uint32_t rs = 0;
	char* r = vk_call(VKMTL_TS_INFO, NULL, 0, &rs);
	int32_t status = -1;
	uint32_t bits = 0, len = 0;
	if (r && rs >= 16) memcpy(&status, r, 4), memcpy(&bits, r + 4, 4), memcpy(&g_ts_frequency, r + 8, 8);
	if (status != 0 || !g_ts_frequency) {
		g_ts_frequency = 0;
		if (r && rs >= 20) memcpy(&len, r + 16, 4);
		if (r && rs >= 20 && len && len <= rs - 20) snprintf(g_ts_why, sizeof g_ts_why, "%.*s", (int)len, r + 20);
		else snprintf(g_ts_why, sizeof g_ts_why, "mtlvk answered no timestamp frequency");
		VKLOG("Metal 4 counter heaps refused: %s", g_ts_why);
	} else {
		VKTRACE("GPU timestamps: %llu ticks per second, %u valid bits", (unsigned long long)g_ts_frequency, bits);
	}
	free(r);
}

// The client's handshake: a buffer whose contents begin with a counter heap's header the client just wrote (state
// ASKED) is answered once, with the frequency and CARRIED, or REFUSED and why.
static void vk_ts_handshake(VKMTLBuffer* b)
{
	if (b->_tsHeap || b->_length < VKMTL_TS_HEADER || !b->_contents) return;
	vkmtl_ts_header asked, *h = (vkmtl_ts_header*)b->_contents;
	vkmtl_copy_in(&asked, h, sizeof asked);  // h is the app's: written here, not read
	if (memcmp(asked.magic, VKMTL_TS_MAGIC, sizeof asked.magic) != 0 || asked.state != VKMTL_TS_ASKED) return;
	if (asked.version != VKMTL_TS_VERSION || asked.count > (b->_length - VKMTL_TS_HEADER) / 8) {
		snprintf(h->why, sizeof h->why, "counter heap header version %u, %llu entries in %lu bytes", asked.version,
		         (unsigned long long)asked.count, (unsigned long)b->_length);
		__atomic_store_n(&h->state, VKMTL_TS_REFUSED, __ATOMIC_RELEASE);
		return;
	}
	pthread_once(&g_ts_once, vk_ts_ask);
	if (!g_ts_frequency) {
		snprintf(h->why, sizeof h->why, "%s", g_ts_why);
		__atomic_store_n(&h->state, VKMTL_TS_REFUSED, __ATOMIC_RELEASE);
		return;
	}
	h->frequency = g_ts_frequency;
	b->_tsCount = asked.count;
	b->_tsHeap = YES;
	VKTRACE("buffer %llu: a Metal 4 counter heap of %llu timestamps", b->_vkid, (unsigned long long)asked.count);
	__atomic_store_n(&h->state, VKMTL_TS_CARRIED, __ATOMIC_RELEASE);
}

// The handshake buffers of the clients there are, by the id in their header: not retained, vkmtl_carry_drop
static vkmtl_carry_table g_carry = { .lock = PTHREAD_MUTEX_INITIALIZER };
// A sampler whose lodMaxClamp names a slot (VKMTL_CARRY_SAMPLER) takes its three values; NO where it names none that is filled.
static BOOL vk_carry_sampler(vkmtl_samplerdesc* sd)
{
	uint32_t v;
	memcpy(&v, &sd->lodMaxClamp, 4);
	if ((v & VKMTL_CARRY_SAMPLER_MASK) != VKMTL_CARRY_SAMPLER_TAG) return YES;
	uint32_t id_ = v >> 7 & 0xffff, slot = v & 0x7f;
	vkmtl_carry_sampler s;
	BOOL ok = vkmtl_carry_take_sampler(&g_carry, id_, slot, &s);
	if (ok) {
		sd->reductionMode = s.reductionMode;
		sd->lodBias = s.lodBias;
		sd->lodMaxClamp = s.lodMaxClamp;
	}
	if (!ok) VKLOG("REFUSED sampler: its carried lodBias and reductionMode are not in slot %u of client %u", slot, id_);
	return ok;
}

// mach ticks a second (vkmtl_failtime.h)
static double vk_tick_rate(void)
{
	mach_timebase_info_data_t tb = { 0, 0 };  // the system keeps the answer
	return mach_timebase_info(&tb) == KERN_SUCCESS && tb.numer && tb.denom ? vkmtl_failtime_rate(tb.numer, tb.denom) : 1e9;
}

// A failed command buffer's record, to the app it is of and to no other (VKMTL_CARRY_FAILURES): the reason has names from
// the app's shaders. Where the app is not known (vkmtl_client.h: a runtime whose connections are not seen here), nobody is told.
_Static_assert(VKMTL_FAILTIME_KEPT == VKMTL_CARRY_FAILURE_SLOTS, "as many times are kept apart as there are records");
_Static_assert(VKMTL_FAULT_NONE == VKMTL_CARRY_NO_ENCODER, "no encoder is the same number in both headers");
static void vk_carry_failure_tell(vkmtl_client* client, double start, double end, uint32_t code, uint32_t encoder, uint32_t encoders, const char* why)
{
	if (!client) {
		static atomic_flag said = ATOMIC_FLAG_INIT;
		if (!atomic_flag_test_and_set(&said)) VKLOG("whose command buffers fail is not known here: no app is told why its own did");
		return;
	}
	double rate = vk_tick_rate();
	vkmtl_carry_failure f = { .start = vkmtl_failtime_ticks(start, rate), .end = vkmtl_failtime_ticks(end, rate),
		.code = code, .encoder = encoder, .encoders = encoders };
	size_t n = strlen(why), cap = sizeof f.text - 1;
	if (n > cap) for (n = cap; n && ((uint8_t)why[n] & 0xc0) == 0x80; n--) {}  // not in the middle of a character
	memcpy(f.text, why, n);
	uint32_t asked;
	if (vkmtl_carry_tell(&g_carry, client, &f, &asked)) return;
	// Its app then has Metal's plain error, as with a record that it does not find: this line tells the two apart.
	static _Atomic int said;
	if (atomic_fetch_add(&said, 1) < 16) VKLOG("pid %d is not told why its command buffer failed: it has no handshake's buffer here (%u there are, "
		"of all apps)", atomic_load(&client->pid), asked);
}

// The client's serializer carriers (vkmtl_proto.h "x86Sim serializer carriers"): a buffer whose contents begin with
// the carriers' header (answered 0) is answered once, with what this metalhostd decodes.
static void vk_carry_handshake(VKMTLBuffer* b)
{
	const vkmtl_carry_gpu gpu = { .queueBarrier = g_vk_qbar, .renderBarrier = g_vk_re_barrier, .offers = g_vk_offers,
		.workingSet = g_device ? g_device->_workingSet : 0, .maxBuffer = g_device ? g_device->_maxBufferLength : 0 };
	uint32_t carried = vkmtl_carry_answer(&g_carry, b, b->_contents, b->_length, t_client, &gpu, &b->_carryBuf);
	if (carried) VKTRACE("buffer %llu: serializer carriers %u", b->_vkid, carried);
}

// A bind's offset that carries an attribute stride (VKMTL_CARRY_OFFSET): the offset and the stride in *o and *s.
static inline BOOL vk_carried_stride(NSUInteger* o, NSUInteger* s)
{
	if (!(*o & VKMTL_CARRY_TAG)) return NO;
	*s = (NSUInteger)((*o >> VKMTL_CARRY_STRIDE_SHIFT) & VKMTL_CARRY_STRIDE_MAX);
	*o &= VKMTL_CARRY_OFFSET_MAX;
	return YES;
}

// The {u32 len, text} error at `off` of a reply, as a C string in buf (for a log line)
static const char* vk_reply_text(const void* r, uint32_t rs, uint32_t off, char* buf, size_t cap) {
	uint32_t len = 0;
	if (r && rs >= off + 4) { memcpy(&len, (const char*)r + off, 4); if (off + 4 + len > rs) len = rs - off - 4; }
	if (len >= cap) len = (uint32_t)cap - 1;
	if (len) memcpy(buf, (const char*)r + off + 4, len);
	buf[len] = 0;
	return len ? buf : "no reason given";
}

static NSMutableSet* g_copiedBuffers;     // VKMTLBuffer with _copied
static pthread_mutex_t g_copied_lock = PTHREAD_MUTEX_INITIALIZER;

@implementation VKMTLBuffer
- (instancetype)initWithPointer:(void*)p length:(NSUInteger)len options:(MTLResourceOptions)opts owned:(size_t)owned {
	self = [super init];
	_vkid = vk_new_id();
	_contents = p; _length = len; _options = opts; _ownedLen = owned;
	uint64_t off = 0; uint32_t shared = 0;
	int fd = x86sim_syscall(SYS_X86SIM_MEMFD_FOR_REGION, (uint64_t)(uintptr_t)p, (uint64_t)(len ? len : 1), &off, &shared);
	if (fd < 0) VKLOG("buffer %llu: no memfd for %p+%lu (errno %d): mtlvk keeps a copy", _vkid, p, (unsigned long)len, errno);
	wbuf b = { 0 };
	wb_u64(&b, _vkid); wb_u64(&b, len); wb_u64(&b, vk_tracked(opts)); wb_u64(&b, off);
	wb_u32(&b, fd >= 0); wb_u32(&b, shared);
	uint32_t rs = 0;
	int32_t* r = vk_call_fd(VKMTL_BUF_NEW, b.p, (uint32_t)b.n, fd, &rs);
	free(b.p);
	if (fd >= 0) close(fd);
	if (!r || rs < 8 || r[0] != 0) {
		VKLOG("buffer %llu (%lu bytes): mtlvk refused", _vkid, (unsigned long)len);
		free(r);
		[self release];
		return nil;
	}
	_copied = r[1] != 0 || fd < 0;
	if (rs >= 16) memcpy(&_gpuAddress, (char*)r + 8, 8);
	free(r);
	VKTRACE("buffer %llu: %p %lu bytes options %#lx fd-offset %llu shared %u%s", _vkid, p, (unsigned long)len, (unsigned long)opts, off, shared, _copied ? " (copied)" : "");
	if (_copied) {
		pthread_mutex_lock(&g_copied_lock);
		if (!g_copiedBuffers) g_copiedBuffers = [[NSMutableSet alloc] init];
		[g_copiedBuffers addObject:[NSValue valueWithNonretainedObject:self]];
		pthread_mutex_unlock(&g_copied_lock);
		[self pushToGPU];
	}
	return self;
}
// A sparse buffer (a sparse heap's: libsimshim's placement sparse buffers), all of it unmapped (VKMTL_SPARSE_BUF_NEW):
// no memory, no contents; mapping changes (VKMTL_C_SPARSE_BUFFER) give its tiles pages.
- (instancetype)initSparseWithLength:(NSUInteger)len options:(MTLResourceOptions)opts pageSize:(uint32_t)page {
	self = [super init];
	_vkid = vk_new_id();
	_length = len; _options = opts; _sparsePage = page;
	if (((opts & MTLResourceStorageModeMask) >> MTLResourceStorageModeShift) != MTLStorageModePrivate) {
		VKLOG("REFUSED: sparse buffer %llu (%lu bytes): storage mode %lu (Metal's sparse buffers are MTLStorageModePrivate)",
			_vkid, (unsigned long)len, (unsigned long)((opts & MTLResourceStorageModeMask) >> MTLResourceStorageModeShift));
		[self release];
		return nil;
	}
	struct { uint64_t id, length, options; uint32_t page, pad; } q = { _vkid, len, vk_tracked(opts), page, 0 };
	uint32_t rs = 0;
	int32_t* r = vk_call(VKMTL_SPARSE_BUF_NEW, &q, sizeof(q), &rs);
	if (!r || rs < 16 || r[0] != 0) {
		char why[256];
		VKLOG("REFUSED: sparse buffer %llu (%lu bytes, %u KiB pages): mtlvk: %s", _vkid, (unsigned long)len, page / 1024,
			r ? vk_reply_text(r, rs, 16, why, sizeof(why)) : "no reply");
		free(r);
		[self release];
		return nil;
	}
	memcpy(&_gpuAddress, (char*)r + 8, 8);
	free(r);
	VKTRACE("buffer %llu: sparse, %lu bytes, %u KiB pages, gpuAddress %#llx", _vkid, (unsigned long)len, page / 1024, _gpuAddress);
	return self;
}
// (Not the carriers' handshake buffer: its bytes are for the two processes, and an old copy would undo a sampler's slot.)
- (void)pushToGPU {
	if (_carryBuf) return;
	wbuf b = { 0 };
	wb_u64(&b, _vkid); wb_u64(&b, 0); wb_u64(&b, _length); wb_put(&b, _contents, _length);
	vk_send(VKMTL_BUF_WRITE, b.p, (uint32_t)b.n);
	free(b.p);
}
- (void)pullFromGPU {
	if (_carryBuf) return;
	uint64_t q[3] = { _vkid, 0, _length };
	uint32_t rs = 0;
	char* r = vk_call(VKMTL_BUF_READ, q, sizeof(q), &rs);
	if (r && rs >= 8 + _length && *(int32_t*)r == 0) memcpy(_contents, r + 8, _length);
	free(r);
}
- (void)dealloc {
	if (_copied) {
		pthread_mutex_lock(&g_copied_lock);
		[g_copiedBuffers removeObject:[NSValue valueWithNonretainedObject:self]];
		pthread_mutex_unlock(&g_copied_lock);
	}
	if (_carryBuf) vkmtl_carry_drop(&g_carry, self);
	if (_hasArgs) vkr_arg_forget(_vkid);
	if (_heapKey) { vkr_heap_remove(_heapKey, _vkid); vkmtl_place_remove(_heapKey, _vkid); }
	vk_send(VKMTL_OBJ_DEL, &_vkid, 8);
	_vkid = 0;
	if (_ownedLen) munmap(_contents, _ownedLen);
	if (_deallocator) { _deallocator(_contents, _length); [_deallocator release]; }
	[super dealloc];
}
- (void*)contents { return _contents; }
- (NSUInteger)length { return _length; }
- (NSUInteger)allocatedSize { return (_length + 4095) & ~(NSUInteger)4095; }
- (void)didModifyRange:(NSRange)range { if (_copied) [self pushToGPU]; (void)range; }
- (uint64_t)gpuAddress
{
	vk_ts_handshake(self);
	vk_carry_handshake(self);
	return _gpuAddress;
}
- (id<MTLBuffer>)remoteStorageBuffer { return nil; }
- (void)addDebugMarker:(NSString*)m range:(NSRange)r { (void)m; (void)r; }
- (void)removeAllDebugMarkers {}
- (BOOL)isSparse { return _sparsePage != 0; }
- (MTLBufferSparseTier)sparseBufferTier { return _sparsePage ? MTLBufferSparseTier1 : MTLBufferSparseTierNone; }
@end

static void vk_push_copied(void) {
	pthread_mutex_lock(&g_copied_lock);
	for (NSValue* v in g_copiedBuffers) [(VKMTLBuffer*)v.nonretainedObjectValue pushToGPU];
	pthread_mutex_unlock(&g_copied_lock);
}
static void vk_pull_copied(void) {
	pthread_mutex_lock(&g_copied_lock);
	for (NSValue* v in g_copiedBuffers) [(VKMTLBuffer*)v.nonretainedObjectValue pullFromGPU];
	pthread_mutex_unlock(&g_copied_lock);
}

// ---------------------------------------------------------------------------------------------------------
// Textures

static NSUInteger vk_bytes_per_pixel(MTLPixelFormat f) {
	switch (f) {
	case MTLPixelFormatA8Unorm: case MTLPixelFormatR8Unorm: case MTLPixelFormatR8Unorm_sRGB: case MTLPixelFormatR8Snorm:
	case MTLPixelFormatR8Uint: case MTLPixelFormatR8Sint: case MTLPixelFormatStencil8: return 1;
	case MTLPixelFormatR16Unorm: case MTLPixelFormatR16Snorm: case MTLPixelFormatR16Uint: case MTLPixelFormatR16Sint:
	case MTLPixelFormatR16Float: case MTLPixelFormatRG8Unorm: case MTLPixelFormatRG8Unorm_sRGB: case MTLPixelFormatRG8Snorm:
	case MTLPixelFormatRG8Uint: case MTLPixelFormatRG8Sint: case MTLPixelFormatB5G6R5Unorm: case MTLPixelFormatA1BGR5Unorm:
	case MTLPixelFormatABGR4Unorm: case MTLPixelFormatBGR5A1Unorm: case MTLPixelFormatDepth16Unorm: return 2;
	case MTLPixelFormatR32Uint: case MTLPixelFormatR32Sint: case MTLPixelFormatR32Float: case MTLPixelFormatRG16Unorm:
	case MTLPixelFormatRG16Snorm: case MTLPixelFormatRG16Uint: case MTLPixelFormatRG16Sint: case MTLPixelFormatRG16Float:
	case MTLPixelFormatRGBA8Unorm: case MTLPixelFormatRGBA8Unorm_sRGB: case MTLPixelFormatRGBA8Snorm: case MTLPixelFormatRGBA8Uint:
	case MTLPixelFormatRGBA8Sint: case MTLPixelFormatBGRA8Unorm: case MTLPixelFormatBGRA8Unorm_sRGB: case MTLPixelFormatRGB10A2Unorm:
	case MTLPixelFormatRGB10A2Uint: case MTLPixelFormatRG11B10Float: case MTLPixelFormatRGB9E5Float: case MTLPixelFormatBGR10A2Unorm:
	case MTLPixelFormatDepth32Float: case (MTLPixelFormat)255 /* Depth24Unorm_Stencil8 */: return 4;
	case MTLPixelFormatRG32Uint: case MTLPixelFormatRG32Sint: case MTLPixelFormatRG32Float: case MTLPixelFormatRGBA16Unorm:
	case MTLPixelFormatRGBA16Snorm: case MTLPixelFormatRGBA16Uint: case MTLPixelFormatRGBA16Sint: case MTLPixelFormatRGBA16Float:
	case MTLPixelFormatDepth32Float_Stencil8: return 8;
	case MTLPixelFormatRGBA32Uint: case MTLPixelFormatRGBA32Sint: case MTLPixelFormatRGBA32Float: return 16;
	default: return 0;
	}
}

// Bytes a region of rows/images covers in the caller's memory.
static size_t vk_region_bytes(MTLPixelFormat f, MTLRegion r, NSUInteger bpr, NSUInteger bpi) {
	NSUInteger bpp = vk_bytes_per_pixel(f);
	NSUInteger rows = r.size.height ? r.size.height : 1, images = r.size.depth ? r.size.depth : 1;
	if (!bpp) return (size_t)bpr * rows * images; // block-compressed etc.: whole rows (over-estimate)
	size_t last_row = (size_t)r.size.width * bpp;
	if (images > 1 && !bpi) bpi = bpr * rows;
	return (images - 1) * (size_t)bpi + (rows - 1) * (size_t)bpr + last_row;
}

@interface VKMTLTexture : VKMTLResource {
@public
	MTLTextureType _type;
	MTLPixelFormat _format;
	NSUInteger _width, _height, _depth, _mips, _array, _samples;
	MTLTextureUsage _usage;
	BOOL _allowOpt;
	MTLTextureSwizzleChannels _swizzle;
	// x86Sim: stage 5: a texture over a buffer's bytes (IOSurface plane or newTextureWithDescriptor:offset:bytesPerRow:)
	id _buffer;              // VKMTLBuffer (retained)
	NSUInteger _bufOffset, _bufBPR;
	IOSurfaceRef _iosurface; // retained
	NSUInteger _plane;
	IOSurfaceRef _shareToken; // Platforms 2: newSharedTextureWithDescriptor:'s handle identity (retained), see there
	// x86Sim: texture views: the parent (retained) and where the view starts in it
	id _parent;
	NSUInteger _parentLevel, _parentSlice;
	// gpuResourceID: mtlvk's (the runtime's set-1 index and its format word), what a shader reads of a texture
	// written into an argument buffer; the object id is not one
	uint64_t _rid;
	// a sparse texture: its page size (bytes; 0: not sparse), its sparse heap's pool (mtlvk's kind 1 pool: Metal 3
	// mappings take its pages), the heap (retained), and its mip tail (vkmtl_sparse_layout_of, as mtlvk confirmed it)
	uint32_t _sparsePage, _firstTail;
	uint64_t _sparsePool, _tailBytes;
	id _sparseHeap;
}
@end

// A pixel format's block from Apple's own table (Metal's MTLPixelFormatGetInfoForDevice, which MTLSimDriver reads
// too, and libsimshim with it for the same layout): bytes per block (+0x18), and for a block format (flags bit 10:
// compressed, or 4:2:2) the texels a block covers (+0x20, +0x28). Other formats are one texel a block.
typedef struct { const char* name; uint32_t flags, pad; uint64_t q10, bytes, blockW, blockH, blockD; } vk_pf_info;
static const char* vk_format_block(MTLPixelFormat f, uint32_t* bytes, uint32_t* bw, uint32_t* bh, int* block) {
	static vk_pf_info (*info)(id, MTLPixelFormat);
	static dispatch_once_t once;
	dispatch_once(&once, ^{ info = (vk_pf_info (*)(id, MTLPixelFormat))dlsym(RTLD_DEFAULT, "MTLPixelFormatGetInfoForDevice"); });
	if (!info) return "Metal has no MTLPixelFormatGetInfoForDevice";
	vk_pf_info i = info(nil, f);
	*block = (i.flags & 0x400) != 0;
	*bytes = (uint32_t)i.bytes;
	*bw = *block ? (uint32_t)i.blockW : 1;
	*bh = *block ? (uint32_t)i.blockH : 1;
	if (!*bytes || !*bw || !*bh || *bytes > 256 || *bw > 16 || *bh > 16) return "a pixel format Metal's pixel format table gives no block size";
	return NULL;
}
// The bytes a texture takes, in whole pages: every level, slice and sample in its format's blocks (libsimshim's
// simshim_sizes.c answers an app the same). A format without a block size counts as 16 bytes a texel, the most any has.
static NSUInteger vk_texture_bytes(MTLPixelFormat f, MTLTextureType type, NSUInteger w, NSUInteger h, NSUInteger d,
	NSUInteger layers, NSUInteger mips, NSUInteger samples) {
	uint32_t bytes, bw, bh; int block;
	if (vk_format_block(f, &bytes, &bw, &bh, &block)) { bytes = 16; bw = bh = 1; }
	NSUInteger n = 0;
	for (NSUInteger l = 0; l < MIN(MAX(mips, (NSUInteger)1), (NSUInteger)32); l++)
		n += (MAX(w >> l, (NSUInteger)1) + bw - 1) / bw * ((MAX(h >> l, (NSUInteger)1) + bh - 1) / bh) * MAX(d >> l, (NSUInteger)1);
	if (type == MTLTextureTypeCube || type == MTLTextureTypeCubeArray) layers = MAX(layers, (NSUInteger)1) * 6;
	return (n * bytes * MAX(layers, (NSUInteger)1) * MAX(samples, (NSUInteger)1) + 4095) & ~(NSUInteger)4095;
}
// The tiles and mip tail Metal gives a sparse texture of descriptor fields (vkmtl_sparse_layout_of), or why none.
static const char* vk_sparse_layout(MTLPixelFormat f, MTLTextureType type, NSUInteger w, NSUInteger h, NSUInteger mips,
	NSUInteger samples, uint32_t page, vkmtl_sparse_layout* L) {
	uint32_t bytes, bw, bh; int block;
	const char* why = vk_format_block(f, &bytes, &bw, &bh, &block);
	if (why) return why;
	return vkmtl_sparse_layout_of(bytes * (uint32_t)MAX(samples, (NSUInteger)1), bw, bh, w, h, (uint32_t)MAX(mips, (NSUInteger)1),
		page, block, type == MTLTextureType3D, L);
}

static uint32_t vk_swizzle_bits(MTLTextureSwizzleChannels s) {
	return (uint32_t)s.red | (uint32_t)s.green << 8 | (uint32_t)s.blue << 16 | (uint32_t)s.alpha << 24;
}

// x86Sim: whether mtlvk holds a texture of d in its pixel format's own Vulkan format (VKMTL_FMT_HOLDS), for simshim's
// ETC2 and EAC textures (metalhostd.m answers its ask). 0 where mtlvk did not offer the request, or gave no answer.
uint32_t VKMTLFormatHolds(MTLTextureDescriptor* d) {
	if (!g_vk_fmt_holds) return 0;
	vkmtl_texdesc td = { (uint32_t)d.textureType, (uint32_t)d.pixelFormat, d.width, d.height, d.depth, (uint32_t)d.mipmapLevelCount,
		(uint32_t)d.sampleCount, d.arrayLength, vk_tracked(d.resourceOptions), d.usage, vk_swizzle_bits(d.swizzle),
		d.allowGPUOptimizedContents };
	uint32_t rs = 0;
	uint32_t* r = vk_call(VKMTL_FMT_HOLDS, &td, sizeof(td), &rs);
	uint32_t holds = r && rs >= 4 && r[0] == 1;
	free(r);
	return holds;
}

@implementation VKMTLTexture
// A new texture's fields from its descriptor, and the descriptor as TEX_NEW / TEX_NEW_BUF send it.
- (vkmtl_texdesc)vk_takeDescriptor:(MTLTextureDescriptor*)d {
	_vkid = vk_new_id();
	_type = d.textureType; _format = d.pixelFormat;
	_width = d.width; _height = d.height; _depth = d.depth; _mips = d.mipmapLevelCount;
	_array = d.arrayLength; _samples = d.sampleCount; _usage = d.usage;
	_options = d.resourceOptions;
	_allowOpt = d.allowGPUOptimizedContents;
	_swizzle = d.swizzle;
	return (vkmtl_texdesc){ (uint32_t)_type, (uint32_t)_format, _width, _height, _depth, (uint32_t)_mips, (uint32_t)_samples, _array,
		vk_tracked(_options), _usage, vk_swizzle_bits(_swizzle), _allowOpt };
}
- (instancetype)initWithDescriptor:(MTLTextureDescriptor*)d {
	self = [super init];
	vkmtl_texdesc td = [self vk_takeDescriptor:d];
	wbuf b = { 0 };
	wb_u64(&b, _vkid); wb_put(&b, &td, sizeof(td));
	uint32_t rs = 0;
	int32_t* r = vk_call(VKMTL_TEX_NEW, b.p, (uint32_t)b.n, &rs);
	free(b.p);
	if (!r || rs < 4 || r[0] != 0) {
		VKLOG("texture %llu: mtlvk refused (format %lu %lux%lux%lu type %lu usage %#lx options %#lx)", _vkid,
			(unsigned long)_format, (unsigned long)_width, (unsigned long)_height, (unsigned long)_depth, (unsigned long)_type,
			(unsigned long)_usage, (unsigned long)_options);
		free(r);
		[self release];
		return nil;
	}
	if (rs >= 16) memcpy(&_rid, (char*)r + 8, 8);
	free(r);
	VKTRACE("texture %llu: format %lu %lux%lux%lu mips %lu usage %#lx options %#lx", _vkid, (unsigned long)_format,
		(unsigned long)_width, (unsigned long)_height, (unsigned long)_depth, (unsigned long)_mips, (unsigned long)_usage, (unsigned long)_options);
	return self;
}
// A sparse texture of a sparse heap (an app's Metal 3 one, pool: its kind 1 pool; or one of libsimshim's carrier
// heaps of placement sparse textures), all of it unmapped (VKMTL_SPARSE_TEX_NEW). Its tiles and mip tail are
// vkmtl_sparse_layout_of's from Apple's pixel format table, as libsimshim answers them to the app; mtlvk's reply must
// be the same, or the texture is refused (a mapping would land on other texels than the app's).
- (instancetype)initSparseWithDescriptor:(MTLTextureDescriptor*)d pageSize:(uint32_t)page pool:(uint64_t)pool heap:(id)heap {
	self = [super init];
	vkmtl_texdesc td = [self vk_takeDescriptor:d];
	_sparsePage = page; _sparsePool = pool; _sparseHeap = [heap retain];
	char what[160], why[256];
	snprintf(what, sizeof(what), "sparse texture %llu (format %lu type %lu %lux%lux%lu, %lu levels, %lu samples, %u KiB pages)", _vkid,
		(unsigned long)_format, (unsigned long)_type, (unsigned long)_width, (unsigned long)_height, (unsigned long)_depth,
		(unsigned long)_mips, (unsigned long)_samples, page / 1024);
	if (((_options & MTLResourceStorageModeMask) >> MTLResourceStorageModeShift) != MTLStorageModePrivate) {
		VKLOG("REFUSED: %s: not MTLStorageModePrivate (Metal's sparse textures are)", what);
		[self release];
		return nil;
	}
	vkmtl_sparse_layout L;
	const char* no = vk_sparse_layout(_format, _type, _width, _height, _mips, _samples, page, &L);
	if (no) {
		VKLOG("REFUSED: %s: %s", what, no);
		[self release];
		return nil;
	}
	wbuf b = { 0 };
	wb_u64(&b, _vkid); wb_u32(&b, page); wb_u32(&b, 0); wb_put(&b, &td, sizeof(td));
	uint32_t rs = 0;
	char* r = vk_call(VKMTL_SPARSE_TEX_NEW, b.p, (uint32_t)b.n, &rs);
	free(b.p);
	// {i32 status, u32 firstMipmapInTail, u64 gpuResourceID, u64 tailSizeInBytes, u32 tileW, tileH, tileD, pad, err}
	struct { int32_t status; uint32_t first; uint64_t rid, tail; uint32_t tw, th, tdp, pad; } rep = { -1, 0, 0, 0, 0, 0, 0, 0 };
	if (r && rs >= sizeof(rep)) memcpy(&rep, r, sizeof(rep));
	if (!r || rs < sizeof(rep) || rep.status != 0) {
		VKLOG("REFUSED: %s: mtlvk: %s", what, r ? vk_reply_text(r, rs, sizeof(rep), why, sizeof(why)) : "no reply");
		free(r);
		[self release];
		return nil;
	}
	free(r);
	if (rep.first != L.firstMipmapInTail || rep.tail != L.tailBytes || rep.tw != L.tileW || rep.th != L.tileH || rep.tdp != 1) {
		VKLOG("REFUSED: %s: mtlvk lays it out otherwise (tile %ux%ux%u, first tail level %u, tail %llu bytes; Metal: "
			"%ux%ux1, %u, %llu)", what, rep.tw, rep.th, rep.tdp, rep.first, rep.tail, L.tileW, L.tileH, L.firstMipmapInTail, L.tailBytes);
		[self release];
		return nil;
	}
	_rid = rep.rid;
	_firstTail = L.firstMipmapInTail;
	_tailBytes = L.tailBytes;
	VKTRACE("%s: tile %ux%u, tail from level %u, %llu bytes", what, L.tileW, L.tileH, _firstTail, _tailBytes);
	return self;
}
- (MTLTextureType)textureType { return _type; }
- (MTLPixelFormat)pixelFormat { return _format; }
- (NSUInteger)width { return _width; }
- (NSUInteger)height { return _height; }
- (NSUInteger)depth { return _depth; }
- (NSUInteger)mipmapLevelCount { return _mips; }
- (NSUInteger)arrayLength { return _array; }
- (NSUInteger)sampleCount { return _samples; }
- (MTLTextureUsage)usage { return _usage; }
- (BOOL)isFramebufferOnly { return NO; }
- (BOOL)allowGPUOptimizedContents { return _allowOpt; }
- (MTLTextureSwizzleChannels)swizzle { return _swizzle; }
- (BOOL)isShareable { return _iosurface != NULL || _shareToken != NULL; }  // Platforms 2
- (NSUInteger)protectionOptions { return 0; }
- (BOOL)isSparse { return _sparsePage != 0; }
- (MTLTextureSparseTier)sparseTextureTier { return _sparsePage ? MTLTextureSparseTier1 : MTLTextureSparseTierNone; }
- (IOSurfaceRef)iosurface { return _iosurface ?: _shareToken; }  // Platforms 2: MTLSimDriver rebuilds a shared texture from it
// Platforms 2: a shared texture's handle is its IOSurface (Metal's MTLSharedTextureHandle sends the surface's port)
- (MTLSharedTextureHandle*)newSharedTextureHandle {
	IOSurfaceRef s = _shareToken ?: _iosurface;
	if (!s) return nil;
	// Metal's -initWithIOSurface:label: checks the surface's kMetalRegistryID against its own device lookup, which here
	// answers nil; its _priv ({surface, device, label}) is filled in directly (its encodeWithCoder: sends the surface's
	// port; the receiving process's Metal reads kMetalRegistryID, set in newSharedTextureWithDescriptor:)
	Class hc = objc_getClass("MTLSharedTextureHandle");
	Ivar iv = class_getInstanceVariable(hc, "_priv");
	if (!hc || !iv) return nil;
	id h = class_createInstance(hc, 0);
	struct { IOSurfaceRef surface; id device; id label; }* pv = calloc(1, 3 * sizeof(void*));
	pv->surface = (IOSurfaceRef)CFRetain(s);
	pv->device = [g_device retain];
	pv->label = [_label copy];
	*(void**)((char*)h + ivar_getOffset(iv)) = pv;
	return (MTLSharedTextureHandle*)h;
}
- (NSUInteger)iosurfacePlane { return _plane; }
- (id<MTLTexture>)parentTexture { return _parent; }
- (id<MTLTexture>)rootResource { return _parent ? [_parent rootResource] ?: _parent : nil; }
- (NSUInteger)parentRelativeLevel { return _parentLevel; }
- (NSUInteger)parentRelativeSlice { return _parentSlice; }
// x86Sim: texture views (MercuryPoster's wallpaper uses newTextureViewWithPixelFormat:textureType:levels:slices:)
- (id<MTLTexture>)vk_viewWithFormat:(MTLPixelFormat)pf type:(MTLTextureType)tt levels:(NSRange)levels slices:(NSRange)slices
	swizzle:(const MTLTextureSwizzleChannels*)swz {
	VKMTLTexture* v = [[VKMTLTexture alloc] init];
	v->_vkid = vk_new_id();
	v->_type = tt; v->_format = pf;
	v->_width = MAX(_width >> levels.location, 1); v->_height = MAX(_height >> levels.location, 1);
	v->_depth = tt == MTLTextureType3D ? MAX(_depth >> levels.location, 1) : 1;
	v->_mips = levels.length;
	v->_samples = _samples; v->_usage = _usage; v->_options = _options; v->_allowOpt = _allowOpt;
	v->_array = (tt == MTLTextureTypeCube || tt == MTLTextureTypeCubeArray) ? MAX(slices.length / 6, 1) :
		(tt == MTLTextureType2DArray || tt == MTLTextureType1DArray || tt == MTLTextureType2DMultisampleArray) ? slices.length : 1;
	v->_swizzle = swz ? *swz : _swizzle;
	v->_parent = [self retain]; v->_parentLevel = levels.location; v->_parentSlice = slices.location;
	v->_buffer = [_buffer retain]; v->_bufOffset = _bufOffset; v->_bufBPR = _bufBPR;
	if (_iosurface) { v->_iosurface = (IOSurfaceRef)CFRetain(_iosurface); v->_plane = _plane; }
	wbuf b = { 0 };
	wb_u64(&b, v->_vkid); wb_u64(&b, _vkid); wb_u32(&b, (uint32_t)pf); wb_u32(&b, (uint32_t)tt);
	wb_u64(&b, levels.location); wb_u64(&b, levels.length); wb_u64(&b, slices.location); wb_u64(&b, slices.length);
	wb_u32(&b, swz != NULL);
	wb_u32(&b, swz ? vk_swizzle_bits(*swz) : 0);
	uint32_t rs = 0;
	int32_t* r = vk_call(VKMTL_TEX_VIEW, b.p, (uint32_t)b.n, &rs);
	free(b.p);
	if (!r || rs < 4 || r[0] != 0) {
		VKLOG("texture view of %llu: mtlvk refused (format %lu type %lu levels %lu+%lu slices %lu+%lu)", _vkid, (unsigned long)pf,
			(unsigned long)tt, (unsigned long)levels.location, (unsigned long)levels.length, (unsigned long)slices.location,
			(unsigned long)slices.length);
		free(r);
		[v release];
		return nil;
	}
	if (rs >= 16) memcpy(&v->_rid, (char*)r + 8, 8);
	free(r);
	VKTRACE("texture %llu: view of %llu format %lu", v->_vkid, _vkid, (unsigned long)pf);
	return (id<MTLTexture>)v;
}
- (id<MTLTexture>)newTextureViewWithPixelFormat:(MTLPixelFormat)pf {
	NSUInteger slices = (_type == MTLTextureTypeCube || _type == MTLTextureTypeCubeArray) ? _array * 6 : _array;
	return [self vk_viewWithFormat:pf type:_type levels:NSMakeRange(0, _mips) slices:NSMakeRange(0, MAX(slices, 1)) swizzle:NULL];
}
- (id<MTLTexture>)newTextureViewWithPixelFormat:(MTLPixelFormat)pf textureType:(MTLTextureType)tt levels:(NSRange)levels slices:(NSRange)slices {
	return [self vk_viewWithFormat:pf type:tt levels:levels slices:slices swizzle:NULL];
}
- (id<MTLTexture>)newTextureViewWithPixelFormat:(MTLPixelFormat)pf textureType:(MTLTextureType)tt levels:(NSRange)levels slices:(NSRange)slices
	swizzle:(MTLTextureSwizzleChannels)swizzle {
	return [self vk_viewWithFormat:pf type:tt levels:levels slices:slices swizzle:&swizzle];
}
- (id<MTLBuffer>)buffer { return _iosurface ? nil : (id<MTLBuffer>)_buffer; }
- (NSUInteger)bufferOffset { return _iosurface ? 0 : _bufOffset; }
- (NSUInteger)bufferBytesPerRow { return _iosurface ? 0 : _bufBPR; }
- (void)dealloc {
	if (_heapKey) { vkr_heap_remove(_heapKey, _vkid); vkmtl_place_remove(_heapKey, _vkid); }
	vk_send(VKMTL_OBJ_DEL, &_vkid, 8);  // before the buffer it lives in
	_vkid = 0;
	[_buffer release];
	[_parent release];
	[_sparseHeap release];
	if (_iosurface) CFRelease(_iosurface);
	if (_shareToken) CFRelease(_shareToken);
	[super dealloc];
}
// x86Sim: a texture over `buffer`'s bytes from `offset` (rows `bpr` apart); an IOSurface's plane when `surface` is set.
- (instancetype)initWithDescriptor:(MTLTextureDescriptor*)d buffer:(id)buffer offset:(NSUInteger)offset bytesPerRow:(NSUInteger)bpr
	iosurface:(IOSurfaceRef)surface plane:(NSUInteger)plane planar:(BOOL)planar {
	self = [super init];
	vkmtl_texdesc td = [self vk_takeDescriptor:d];
	_buffer = [buffer retain]; _bufOffset = offset; _bufBPR = bpr; _plane = plane;
	if (surface) _iosurface = (IOSurfaceRef)CFRetain(surface);
	wbuf b = { 0 };
	wb_u64(&b, _vkid); wb_u64(&b, ((VKMTLObject*)buffer)->_vkid); wb_put(&b, &td, sizeof(td));
	wb_u64(&b, offset); wb_u64(&b, bpr); wb_u32(&b, surface != NULL); wb_u32(&b, planar);
	uint32_t rs = 0;
	int32_t* r = vk_call(VKMTL_TEX_NEW_BUF, b.p, (uint32_t)b.n, &rs);
	free(b.p);
	if (!r || rs < 4 || r[0] != 0) {
		VKLOG("texture %llu over buffer %llu: mtlvk refused (format %lu %lux%lu usage %#lx%s)", _vkid, ((VKMTLObject*)buffer)->_vkid,
			(unsigned long)_format, (unsigned long)_width, (unsigned long)_height, (unsigned long)_usage, surface ? ", IOSurface" : "");
		free(r);
		[self release];
		return nil;
	}
	if (rs >= 16) memcpy(&_rid, (char*)r + 8, 8);
	free(r);
	VKTRACE("texture %llu: format %lu %lux%lu over buffer %llu +%lu row %lu%s", _vkid, (unsigned long)_format, (unsigned long)_width,
		(unsigned long)_height, ((VKMTLObject*)buffer)->_vkid, (unsigned long)offset, (unsigned long)bpr, surface ? " (IOSurface)" : "");
	return self;
}
- (NSUInteger)firstMipmapInTail { return _sparsePage ? _firstTail : _mips; }
- (NSUInteger)tailSizeInBytes { return _sparsePage ? _tailBytes : 0; }
- (MTLTextureCompressionType)compressionType { return MTLTextureCompressionTypeLossless; }
// x86Sim: iOS 27 MTLSimTexture compressionMetadata (lossy/compressed layouts); none of ours are compressed.
- (id)compressionMetadata { return nil; }
- (MTLResourceID)gpuResourceID { MTLResourceID r; r._impl = _rid; return r; }
// The app's -[MTLSimTexture gpuResourceID] (libsimshim) is its -uniqueIdentifier, which MTLSimDriver asks of us
// once per texture (_MTLDeserializer uniqueIdentifier:..., operation with reply): the resource ID an app writes into
// its argument buffers is the one this side writes, as on a device, where a texture's uniqueIdentifier is its ID.
- (uint64_t)uniqueIdentifier { return _rid; }
- (NSUInteger)allocatedSize {
	return vk_texture_bytes(_format, _type, _width, _height, _depth, _array, _mips, _samples);
}
- (void)replaceRegion:(MTLRegion)region mipmapLevel:(NSUInteger)level slice:(NSUInteger)slice withBytes:(const void*)bytes
	bytesPerRow:(NSUInteger)bpr bytesPerImage:(NSUInteger)bpi {
	size_t n = vk_region_bytes(_format, region, bpr, bpi);
	vkmtl_region r = { region.origin.x, region.origin.y, region.origin.z, region.size.width, region.size.height, region.size.depth };
	wbuf b = { 0 };
	wb_u64(&b, _vkid); wb_put(&b, &r, sizeof(r)); wb_u32(&b, (uint32_t)level); wb_u32(&b, (uint32_t)slice);
	wb_u64(&b, bpr); wb_u64(&b, bpi); wb_u64(&b, n); wb_put(&b, bytes, n);
	vk_send(VKMTL_TEX_REPLACE, b.p, (uint32_t)b.n);
	free(b.p);
}
- (void)replaceRegion:(MTLRegion)region mipmapLevel:(NSUInteger)level withBytes:(const void*)bytes bytesPerRow:(NSUInteger)bpr {
	[self replaceRegion:region mipmapLevel:level slice:0 withBytes:bytes bytesPerRow:bpr bytesPerImage:0];
}
- (void)getBytes:(void*)bytes bytesPerRow:(NSUInteger)bpr bytesPerImage:(NSUInteger)bpi fromRegion:(MTLRegion)region
	mipmapLevel:(NSUInteger)level slice:(NSUInteger)slice {
	size_t n = vk_region_bytes(_format, region, bpr, bpi);
	vkmtl_region r = { region.origin.x, region.origin.y, region.origin.z, region.size.width, region.size.height, region.size.depth };
	wbuf b = { 0 };
	wb_u64(&b, _vkid); wb_put(&b, &r, sizeof(r)); wb_u32(&b, (uint32_t)level); wb_u32(&b, (uint32_t)slice);
	wb_u64(&b, bpr); wb_u64(&b, bpi); wb_u64(&b, n);
	uint32_t rs = 0;
	char* rep = vk_call(VKMTL_TEX_GETBYTES, b.p, (uint32_t)b.n, &rs);
	free(b.p);
	if (rep && rs >= 16 && *(int32_t*)rep == 0) {
		uint64_t got; memcpy(&got, rep + 8, 8);
		memcpy(bytes, rep + 16, got < n ? got : n);
	} else {
		VKLOG("texture %llu: getBytes failed", _vkid);
	}
	free(rep);
}
- (void)getBytes:(void*)bytes bytesPerRow:(NSUInteger)bpr fromRegion:(MTLRegion)region mipmapLevel:(NSUInteger)level {
	[self getBytes:bytes bytesPerRow:bpr bytesPerImage:0 fromRegion:region mipmapLevel:level slice:0];
}
@end

// ---------------------------------------------------------------------------------------------------------
// Events and fences

@interface VKMTLSharedEvent : VKMTLObject {
@public
	NSMutableArray* _listeners; // [value, block, listener]
	_Atomic BOOL _waited;       // notifyListener: made a wait of mtlvk's (vk_event_wait)
	mach_port_t _port;          // Platforms 2: what newSharedEventHandle hands out (see vk_event_for_port)
	runs_event _runs;           // its value as far as metalhostd knows (vkmtl_runs.h), under g_runs_lock
}
- (void)checkListeners;
@end

static NSHashTable* g_events; // weak VKMTLSharedEvent with listeners
static pthread_mutex_t g_events_lock = PTHREAD_MUTEX_INITIALIZER;

// Platforms 2 (visionOS): events and textures shared between processes (the compositor, wakeboardd, and its clients:
// backboardd's RealityKit renderer asked for both and its compositor layer failed, -1000, so nothing was presented).
// Every client's Metal goes through this process (MTLSimDriver -> metalhostd), so a handle only has to mean something
// here: an event's handle carries a port this process holds the receive right of (a port keeps its name in a task, so
// the handle that comes back through another process names the same event); a texture's carries its IOSurface.
static NSMapTable* g_event_ports;   // port name -> weak VKMTLSharedEvent
static NSMapTable* g_shared_tex;   // IOSurface ID of a shared texture's handle token -> weak VKMTLTexture
static pthread_mutex_t g_shared_lock = PTHREAD_MUTEX_INITIALIZER;

// Waits for an event's value (VKMTL_EVENT_WAIT), each with its own number: a thread in waitUntilSignaledValue (on its
// stack) or a listener (malloc'd). One leaves the list with its answer, its timeout, its event or the connection, so an
// answer that crosses a cancel finds none. Under g_plock.
typedef struct vk_event_wait {
	struct vk_event_wait* next;
	uint64_t id, event;
	uint32_t status;                          // a thread's: 0 waiting, else the answer's
	vkmtl_client* client;                     // a thread's: the app it waits for
	pthread_cond_t cond;                      // a thread's
	MTLSharedEventNotificationBlock block;    // a listener's, nil for a thread
	id listener;
	uint64_t value;
	id weak;                                  // the listener's event: one that is being released is not called back
} vk_event_wait;
static vk_event_wait* g_event_waits;
extern id objc_initWeak(id* location, id object);
extern id objc_loadWeakRetained(id* location);
extern void objc_destroyWeak(id* location);

struct vk_event_handle_priv { uint32_t port; id label; uint64_t trace; };   // MTLSharedEventHandle's _priv

static void vk_event_wait_begin(vk_event_wait* w) {
	w->id = vk_new_id();
	uint64_t p[3] = { w->id, w->event, w->value };
	pthread_mutex_lock(&g_plock);
	w->next = g_event_waits; g_event_waits = w;
	pthread_mutex_unlock(&g_plock);
	vk_send(VKMTL_EVENT_WAIT, p, sizeof(p));
}
static void vk_event_listener_free(vk_event_wait* w) {
	objc_destroyWeak(&w->weak);
	[w->block release];
	[w->listener release];
	free(w);
}
// Runs a listener's block on its queue. Takes over the caller's reference to the event.
static void vk_event_call(VKMTLSharedEvent* event, id listener, uint64_t value, MTLSharedEventNotificationBlock block) {
	dispatch_queue_t q = [listener isKindOfClass:[MTLSharedEventListener class]] ? [(MTLSharedEventListener*)listener dispatchQueue] : nil;
	dispatch_async(q ?: dispatch_get_global_queue(0, 0), ^{ block((id<MTLSharedEvent>)event, value); [event release]; });
}
static void vk_event_answer(uint64_t wait, uint32_t status) {
	pthread_mutex_lock(&g_plock);
	vk_event_wait** at = &g_event_waits;
	while (*at && (*at)->id != wait) at = &(*at)->next;
	vk_event_wait* w = *at;
	if (w) *at = w->next;
	if (w && !w->block) {   // its thread sees this once it has the lock, and w is gone after that
		w->status = status;
		pthread_cond_signal(&w->cond);
		w = NULL;
	}
	pthread_mutex_unlock(&g_plock);
	if (!w) return;
	@autoreleasepool {
		id event = status == 1 ? objc_loadWeakRetained(&w->weak) : nil;
		if (event) vk_event_call(event, w->listener, w->value, w->block);
		vk_event_listener_free(w);
	}
}
// Takes out the listeners of EVENT, or every wait (0: the connection is lost; threads then stop waiting).
static void vk_event_waits_drop(uint64_t event) {
	vk_event_wait* gone = NULL;
	pthread_mutex_lock(&g_plock);
	for (vk_event_wait** at = &g_event_waits; *at;) {
		vk_event_wait* w = *at;
		if (event && (w->event != event || !w->block)) { at = &w->next; continue; }
		*at = w->next;
		if (w->block) { w->next = gone; gone = w; }
		else { w->status = 2; pthread_cond_signal(&w->cond); }
	}
	pthread_mutex_unlock(&g_plock);
	// what the blocks hold goes with no lock held
	while (gone) { vk_event_wait* next = gone->next; vk_event_listener_free(gone); gone = next; }
}
static void vk_event_waits_lost(void) { @autoreleasepool { vk_event_waits_drop(0); } }
// An app is gone: the threads that wait for it stop. MTLSimImplementation keeps all the app had until they have.
static void vk_event_waits_end(vkmtl_client* client) {
	pthread_mutex_lock(&g_plock);
	for (vk_event_wait* w = g_event_waits; w; w = w->next) if (!w->block && w->client == client) pthread_cond_signal(&w->cond);
	pthread_mutex_unlock(&g_plock);
}

@implementation VKMTLSharedEvent
- (instancetype)initShared:(BOOL)shared {
	self = [super init];
	_vkid = vk_new_id();
	uint64_t p[2] = { _vkid, shared };
	vk_send(VKMTL_EVENT_NEW, p, sizeof(p));
	return self;
}
- (void)dealloc {
	pthread_mutex_lock(&g_events_lock);
	[g_events removeObject:self];
	pthread_mutex_unlock(&g_events_lock);
	if (_waited) vk_event_waits_drop(_vkid);   // mtlvk's side of them goes with OBJ_DEL
	if (_port) {
		pthread_mutex_lock(&g_shared_lock);
		[g_event_ports removeObjectForKey:(id)(uintptr_t)_port];
		pthread_mutex_unlock(&g_shared_lock);
		mach_port_mod_refs(mach_task_self(), _port, MACH_PORT_RIGHT_RECEIVE, -1);
	}
	vk_send(VKMTL_OBJ_DEL, &_vkid, 8);
	[_listeners release];
	[super dealloc];
}
- (id<MTLDevice>)device { return (id<MTLDevice>)g_device; }
- (MTLSharedEventHandle*)newSharedEventHandle {
	pthread_mutex_lock(&g_shared_lock);
	if (!_port) {
		mach_port_t p = MACH_PORT_NULL;
		if (mach_port_allocate(mach_task_self(), MACH_PORT_RIGHT_RECEIVE, &p) == KERN_SUCCESS &&
		    mach_port_insert_right(mach_task_self(), p, p, MACH_MSG_TYPE_MAKE_SEND) == KERN_SUCCESS) {
			_port = p;
			if (!g_event_ports) g_event_ports = [[NSMapTable mapTableWithKeyOptions:NSPointerFunctionsOpaqueMemory | NSPointerFunctionsOpaquePersonality
				valueOptions:NSPointerFunctionsWeakMemory] retain];
			[g_event_ports setObject:self forKey:(id)(uintptr_t)p];
		}
	}
	pthread_mutex_unlock(&g_shared_lock);
	if (!_port) return nil;
	// Metal's own handle class (its encodeWithCoder: sends the port), its _priv filled in as Metal would
	Class hc = objc_getClass("MTLSharedEventHandle");
	Ivar iv = class_getInstanceVariable(hc, "_priv");
	if (!hc || !iv) return nil;
	id h = class_createInstance(hc, 0);
	struct vk_event_handle_priv* pv = calloc(1, sizeof(*pv));
	pv->port = _port;
	pv->label = [_label copy];
	mach_port_mod_refs(mach_task_self(), _port, MACH_PORT_RIGHT_SEND, 1);   // the handle's own send right
	*(void**)((char*)h + ivar_getOffset(iv)) = pv;
	VKLOG("event %llu: shared handle with port %#x", _vkid, _port);
	return (MTLSharedEventHandle*)h;
}
- (uint64_t)signaledValue {
	uint32_t rs = 0;
	uint64_t* r = vk_call(VKMTL_EVENT_GET, &_vkid, 8, &rs);
	uint64_t v = (r && rs >= 8) ? *r : 0;
	free(r);
	return v;
}
- (void)setSignaledValue:(uint64_t)v {
	uint64_t p[2] = { _vkid, v };
	vk_send(VKMTL_EVENT_SET, p, sizeof(p));
	[self vkRunsValue:v];
	[self checkListeners];
}
// it has this value now: what waits for it may run
- (void)vkRunsValue:(uint64_t)v {
	pthread_mutex_lock(&g_runs_lock);
	if (runs_set(&g_runs, &_runs, v)) vk_surfaces_move();
	pthread_mutex_unlock(&g_runs_lock);
}
- (BOOL)waitUntilSignaledValue:(uint64_t)v timeoutMS:(uint64_t)ms {
	if (g_vk_event_wait) {
		if (!ms) return self.signaledValue >= v;
		vk_event_wait w = { .event = _vkid, .value = v, .cond = PTHREAD_COND_INITIALIZER, .client = t_client };
		uint64_t begun = clock_gettime_nsec_np(CLOCK_UPTIME_RAW), limit = ms > UINT64_MAX / 1000000 ? UINT64_MAX : ms * 1000000;
		[self retain];
		vk_event_wait_begin(&w);
		pthread_mutex_lock(&g_plock);
		while (!w.status && g_sock >= 0 && !vkmtl_client_gone(w.client)) {
			uint64_t spent = clock_gettime_nsec_np(CLOCK_UPTIME_RAW) - begun;
			if (spent >= limit) break;
			uint64_t left = MIN(limit - spent, 3600 * NSEC_PER_SEC);
			struct timespec ts = { (time_t)(left / NSEC_PER_SEC), (long)(left % NSEC_PER_SEC) };
			pthread_cond_timedwait_relative_np(&w.cond, &g_plock, &ts);
		}
		uint32_t status = w.status;
		if (!status) {
			vk_event_wait** at = &g_event_waits;
			while (*at != &w) at = &(*at)->next;
			*at = w.next;
		}
		pthread_mutex_unlock(&g_plock);
		pthread_cond_destroy(&w.cond);
		if (!status) vk_send(VKMTL_EVENT_WAIT_CANCEL, &w.id, 8);
		[self release];
		return status == 1;
	}
	for (uint64_t t = 0; t <= ms; t++) { if (self.signaledValue >= v) return YES; usleep(1000); }
	return NO;
}
- (void)notifyListener:(MTLSharedEventListener*)listener atValue:(uint64_t)value block:(MTLSharedEventNotificationBlock)block {
	if (g_vk_event_wait) {
		if (!block) return;
		vk_event_wait* w = calloc(1, sizeof(*w));
		w->event = _vkid; w->value = value;
		w->block = [block copy]; w->listener = [listener retain];
		objc_initWeak(&w->weak, self);
		_waited = YES;
		vk_event_wait_begin(w);
		return;
	}
	@synchronized (self) {
		if (!_listeners) _listeners = [[NSMutableArray alloc] init];
		[_listeners addObject:@[ @(value), [[block copy] autorelease], listener ?: (id)[NSNull null] ]];
	}
	pthread_mutex_lock(&g_events_lock);
	if (!g_events) g_events = [[NSHashTable weakObjectsHashTable] retain];
	[g_events addObject:self];
	pthread_mutex_unlock(&g_events_lock);
	[self checkListeners];
}
- (void)checkListeners {
	NSArray* fire = nil;
	@synchronized (self) {
		if (!_listeners.count) return;
		uint64_t v = self.signaledValue;
		NSIndexSet* idx = [_listeners indexesOfObjectsPassingTest:^BOOL(NSArray* l, NSUInteger i, BOOL* stop) {
			(void)i; (void)stop; return [l[0] unsignedLongLongValue] <= v; }];
		fire = [[_listeners objectsAtIndexes:idx] retain];
		[_listeners removeObjectsAtIndexes:idx];
	}
	for (NSArray* l in fire) {
		vk_event_call([self retain], l[2], [l[0] unsignedLongLongValue], l[1]);
	}
	[fire release];
}
@end

static void vk_check_all_listeners(void) {
	pthread_mutex_lock(&g_events_lock);
	NSArray* all = [g_events allObjects];
	pthread_mutex_unlock(&g_events_lock);
	for (VKMTLSharedEvent* e in all) [e checkListeners];
}

@interface VKMTLFence : VKMTLObject
@end
@implementation VKMTLFence
- (id<MTLDevice>)device { return (id<MTLDevice>)g_device; }
@end

@implementation VKMTLBuffer (VKTextures)
- (id<MTLTexture>)newTextureWithDescriptor:(MTLTextureDescriptor*)d offset:(NSUInteger)o bytesPerRow:(NSUInteger)bpr {
	return (id<MTLTexture>)[[VKMTLTexture alloc] initWithDescriptor:d buffer:self offset:o bytesPerRow:bpr iosurface:NULL plane:0 planar:NO];
}
@end

// ---------------------------------------------------------------------------------------------------------
// Command queues, buffers, encoders

@class VKMTLCommandBuffer;
@interface VKMTLCommandQueue : VKMTLObject {
@public
	NSUInteger _max;
	// x86Sim: command buffers run in the order they were enqueued (Metal: -enqueue reserves the place, -commit may come
	// later and from another thread). Enqueued, not yet sent to mtlvk, oldest first; not retained (see -dealloc). And the
	// app it is of: once that is gone they are dropped (vkmtl_client.h).
	vkmtl_queue _order;
	runs_queue _runs;                     // under g_runs_lock
}
- (void)vkEnqueue:(VKMTLCommandBuffer*)cb;
- (void)vkRemove:(VKMTLCommandBuffer*)cb;
- (void)vkFlush;
@end

typedef NS_ENUM(int, VKCBState) { VKCBRecording, VKCBCommitted, VKCBDone };

// A heap hands out ordinary buffers and textures (mtlvk allocates each on its own); its sizes are bookkeeping only.
// Which resources it made is kept (vkmtl_reach.h, under _key): useHeap: reaches them all.
// Sparse resources (VKMTL_FEATURE_SPARSE): a sparse heap (MTLHeapTypeSparse, its page size through libsimshim's tag
// on its size: vkmtl_sparse_shim.h) is an mtlvk pool of kind 1 under the heap's _vkid, made with the heap; its
// textures and buffers are sparse (no memory of their own) and Metal 3 mappings give their tiles the pool's free pages.
// A placement heap is a pool of kind 2, made the first time an MTL4 mapping names it; its placed resources' ranges are
// kept (vkmtl_place_*) and a mapping over one is refused. The mappings come in a compute encoder's carrier
// (vkmtl_sparse_carrier.h; VKMTLComputeCommandEncoder vkSparse:length:).
@interface VKMTLHeap : VKMTLObject {
@public
	MTLHeapDescriptor* _desc;
	uint64_t _key;
	uint32_t _sparsePage;   // a sparse heap's page size (bytes), 0 for other heaps
	BOOL _pool, _poolRefused;  // mtlvk has a pool for it (id _vkid) / refused one
}
- (uint64_t)vkPlacementPool;
@end

@interface VKMTLCommandBuffer : VKMTLObject {
@public
	VKMTLCommandQueue* _queue;
	wbuf _cmds;
	uint32_t _count;
	NSMutableArray* _scheduled;
	NSMutableArray* _completed;
	MTLCommandBufferStatus _status;
	NSError* _error;
	double _start, _end;
	BOOL _retained;
	pthread_mutex_t _lock;
	pthread_cond_t _cond;
	NSMutableArray* _keep;     // resources used (retained until completion, like retainedReferences)
	uint32_t* _surfs; uint32_t _nsurfs;  // IOSurfaces under textures in _keep: where each is counted (see vk_work), under g_runs_lock
	runs_cb _runs;                        // its signals and waits, and whether it runs without help (vkmtl_runs.h), under g_runs_lock
	vkmtl_turn _turn;                     // in the queue's enqueue order (VKMTLCommandQueue _order), under its lock
	char* _refused;                       // why none of its work runs (vkRefuse:): it completes with an error at commit
	struct vk_enc { uint32_t first, end; } *_encs;  // the app's encoders: their commands' numbers, end VK_NO_COMMAND while open
	uint32_t _nencs, _refusedIn;          // how many, and the one vkRefuse: was called in (VKMTL_CARRY_NO_ENCODER: none)
	BOOL _cut;                            // an exception ended the replay (vk_segments): the app may have more encoders
	uint32_t _waitms, _waitasked;         // its shortest wait with a limit: the ms used and the number the app gave
	BOOL _visBegun;                       // the last pass, or an encoder before it of its parallel one, counted visibility
	BOOL _tileMemory;                     // the same, and set a length of threadgroup memory of its tiles
}
- (void)vkSend;
- (void)vkRefuse:(const char*)why;
- (void)vkRefuse:(const char*)why in:(uint32_t)encoder;
- (uint32_t)vkOpenEncoder;
- (void)vkEncoderBegins;
- (void)vkEncoderEnds;
- (void)vkEncoderIsNone;
- (void)vkEncoderGoesOn;
- (void)vkCountSurfaces;
- (void)addCommand:(uint32_t)kind data:(const void*)d size:(uint32_t)n;
- (void)appendCommands:(const void*)d size:(size_t)n count:(uint32_t)count;
- (size_t)vkCommandsLength;
- (void)vkPatchCommandsAt:(size_t)at data:(const void*)d size:(size_t)n;
- (void)keep:(id)o;
- (void)useHeap:(id<MTLHeap>)h;
@end

static NSMutableDictionary* g_inflight; // @(cb id) -> VKMTLCommandBuffer
static pthread_mutex_t g_inflight_lock = PTHREAD_MUTEX_INITIALIZER;
static dispatch_queue_t g_completion_queue;
static void vk_watch_clients(void);

@interface VKMTLEncoder : VKMTLObject {
@public
	VKMTLCommandBuffer* _cb;
	uint64_t _qbarAfter;  // a carried queue barrier's first half (VKMTL_CARRY_QUEUE_BARRIER), until its second
	BOOL _qbarHalf;
}
- (BOOL)vkQueueBarrierHalf:(uint64_t)scope;
- (void)vkEncode:(uint32_t)kind data:(const void*)d size:(uint32_t)n;  // a command among this encoder's
@end
@implementation VKMTLEncoder
- (id<MTLDevice>)device { return (id<MTLDevice>)g_device; }
- (void)insertDebugSignpost:(NSString*)s { (void)s; }
- (void)pushDebugGroup:(NSString*)s { (void)s; }
- (void)popDebugGroup {}
- (void)updateFence:(id<MTLFence>)f { (void)f; }
- (void)waitForFence:(id<MTLFence>)f { (void)f; }
- (void)updateFence:(id<MTLFence>)f afterStages:(MTLRenderStages)s { (void)f; (void)s; }
- (void)waitForFence:(id<MTLFence>)f beforeStages:(MTLRenderStages)s { (void)f; (void)s; }
// VKMTL_C_QUEUE_BARRIER, among this encoder's commands
- (void)barrierAfterQueueStages:(NSUInteger)a beforeStages:(NSUInteger)b {
	if (!g_vk_qbar) {
		static int once;
		if (!once++) VKLOG("barrierAfterQueueStages: not sent: this mtlvk does not take VKMTL_C_QUEUE_BARRIER");
		return;
	}
	uint64_t c[2] = { a, b };
	VKTRACE("queue barrier after stages %#llx, before stages %#llx", (unsigned long long)a, (unsigned long long)b);
	[self vkEncode:VKMTL_C_QUEUE_BARRIER data:c size:sizeof(c)];
}
- (void)vkEncode:(uint32_t)kind data:(const void*)d size:(uint32_t)n { [_cb addCommand:kind data:d size:n]; }
// A memory barrier's scope that is half of a carried queue barrier (VKMTL_CARRY_QBAR_TAG): its after stages, kept,
// then its before stages, which send it. A second half with no first waits for every stage.
- (BOOL)vkQueueBarrierHalf:(uint64_t)s {
	if ((s & VKMTL_CARRY_QBAR_MASK) != VKMTL_CARRY_QBAR_TAG) return NO;
	uint64_t stages = vkmtl_qbar_unpack((uint32_t)(s & VKMTL_CARRY_QBAR_STAGES));
	if (!(s & VKMTL_CARRY_QBAR_BEFORE)) {
		_qbarAfter = stages;
		_qbarHalf = YES;
		return YES;
	}
	if (!_qbarHalf) VKLOG("queue barrier: its before stages came with no after stages: it waits for every stage");
	[self barrierAfterQueueStages:_qbarHalf ? _qbarAfter : vkmtl_qbar_unpack(VKMTL_CARRY_QBAR_STAGES) beforeStages:stages];
	_qbarHalf = NO;
	return YES;
}
- (void)dealloc { [_cb release]; [super dealloc]; }
@end

@interface VKMTLBlitCommandEncoder : VKMTLEncoder {
@public
	uint32_t _firstAt;  // the number of its first command
	BOOL _mark;         // it filled 4 bytes with 0xff, as Metal's progress blits do
}
@end

@implementation VKMTLBlitCommandEncoder
static uint64_t vid(id o) { return o ? ((VKMTLObject*)o)->_vkid : 0; }
// Metal follows a command buffer with errorOptions by blits of its own before and after each encoder, which fill 4 bytes
// with 0xff and do nothing else: they are none of the app's encoders.
- (void)endEncoding {
	[_cb vkEncoderEnds];
	if (_mark && _cb->_count == _firstAt + 1) [_cb vkEncoderIsNone];
}
- (void)copyFromBuffer:(id<MTLBuffer>)src sourceOffset:(NSUInteger)so toBuffer:(id<MTLBuffer>)dst destinationOffset:(NSUInteger)dof size:(NSUInteger)n {
	uint64_t c[5] = { vid(src), so, vid(dst), dof, n };
	[_cb keep:src]; [_cb keep:dst];
	[_cb addCommand:VKMTL_C_COPY_BB data:c size:sizeof(c)];
}
- (void)copyFromBuffer:(id<MTLBuffer>)src sourceOffset:(NSUInteger)so sourceBytesPerRow:(NSUInteger)bpr sourceBytesPerImage:(NSUInteger)bpi
	sourceSize:(MTLSize)size toTexture:(id<MTLTexture>)dst destinationSlice:(NSUInteger)slice destinationLevel:(NSUInteger)level
	destinationOrigin:(MTLOrigin)o options:(MTLBlitOption)opt {
	wbuf b = { 0 };
	wb_u64(&b, vid(src)); wb_u64(&b, so); wb_u64(&b, bpr); wb_u64(&b, bpi);
	wb_u64(&b, size.width); wb_u64(&b, size.height); wb_u64(&b, size.depth);
	wb_u64(&b, vid(dst)); wb_u32(&b, (uint32_t)slice); wb_u32(&b, (uint32_t)level);
	wb_u64(&b, o.x); wb_u64(&b, o.y); wb_u64(&b, o.z); wb_u64(&b, opt);
	[_cb keep:src]; [_cb keep:dst];
	[_cb addCommand:VKMTL_C_COPY_BT data:b.p size:(uint32_t)b.n];
	free(b.p);
}
- (void)copyFromBuffer:(id<MTLBuffer>)src sourceOffset:(NSUInteger)so sourceBytesPerRow:(NSUInteger)bpr sourceBytesPerImage:(NSUInteger)bpi
	sourceSize:(MTLSize)size toTexture:(id<MTLTexture>)dst destinationSlice:(NSUInteger)slice destinationLevel:(NSUInteger)level
	destinationOrigin:(MTLOrigin)o {
	[self copyFromBuffer:src sourceOffset:so sourceBytesPerRow:bpr sourceBytesPerImage:bpi sourceSize:size toTexture:dst
		destinationSlice:slice destinationLevel:level destinationOrigin:o options:MTLBlitOptionNone];
}
- (void)copyFromTexture:(id<MTLTexture>)src sourceSlice:(NSUInteger)slice sourceLevel:(NSUInteger)level sourceOrigin:(MTLOrigin)o
	sourceSize:(MTLSize)size toBuffer:(id<MTLBuffer>)dst destinationOffset:(NSUInteger)dof destinationBytesPerRow:(NSUInteger)bpr
	destinationBytesPerImage:(NSUInteger)bpi options:(MTLBlitOption)opt {
	wbuf b = { 0 };
	wb_u64(&b, vid(src)); wb_u32(&b, (uint32_t)slice); wb_u32(&b, (uint32_t)level);
	wb_u64(&b, o.x); wb_u64(&b, o.y); wb_u64(&b, o.z);
	wb_u64(&b, size.width); wb_u64(&b, size.height); wb_u64(&b, size.depth);
	wb_u64(&b, vid(dst)); wb_u64(&b, dof); wb_u64(&b, bpr); wb_u64(&b, bpi); wb_u64(&b, opt);
	[_cb keep:src]; [_cb keep:dst];
	[_cb addCommand:VKMTL_C_COPY_TB data:b.p size:(uint32_t)b.n];
	free(b.p);
}
- (void)copyFromTexture:(id<MTLTexture>)src sourceSlice:(NSUInteger)slice sourceLevel:(NSUInteger)level sourceOrigin:(MTLOrigin)o
	sourceSize:(MTLSize)size toBuffer:(id<MTLBuffer>)dst destinationOffset:(NSUInteger)dof destinationBytesPerRow:(NSUInteger)bpr
	destinationBytesPerImage:(NSUInteger)bpi {
	[self copyFromTexture:src sourceSlice:slice sourceLevel:level sourceOrigin:o sourceSize:size toBuffer:dst destinationOffset:dof
		destinationBytesPerRow:bpr destinationBytesPerImage:bpi options:MTLBlitOptionNone];
}
- (void)copyFromTexture:(id<MTLTexture>)src sourceSlice:(NSUInteger)ss sourceLevel:(NSUInteger)sl sourceOrigin:(MTLOrigin)so
	sourceSize:(MTLSize)size toTexture:(id<MTLTexture>)dst destinationSlice:(NSUInteger)ds destinationLevel:(NSUInteger)dl
	destinationOrigin:(MTLOrigin)dor {
	wbuf b = { 0 };
	wb_u64(&b, vid(src)); wb_u32(&b, (uint32_t)ss); wb_u32(&b, (uint32_t)sl);
	wb_u64(&b, so.x); wb_u64(&b, so.y); wb_u64(&b, so.z);
	wb_u64(&b, size.width); wb_u64(&b, size.height); wb_u64(&b, size.depth);
	wb_u64(&b, vid(dst)); wb_u32(&b, (uint32_t)ds); wb_u32(&b, (uint32_t)dl);
	wb_u64(&b, dor.x); wb_u64(&b, dor.y); wb_u64(&b, dor.z);
	[_cb keep:src]; [_cb keep:dst];
	[_cb addCommand:VKMTL_C_COPY_TT data:b.p size:(uint32_t)b.n];
	free(b.p);
}
- (void)copyFromTexture:(id<MTLTexture>)src sourceSlice:(NSUInteger)ss sourceLevel:(NSUInteger)sl toTexture:(id<MTLTexture>)dst
	destinationSlice:(NSUInteger)ds destinationLevel:(NSUInteger)dl sliceCount:(NSUInteger)sc levelCount:(NSUInteger)lc {
	for (NSUInteger s = 0; s < sc; s++)
		for (NSUInteger l = 0; l < lc; l++) {
			NSUInteger w = MAX(src.width >> (sl + l), 1), h = MAX(src.height >> (sl + l), 1), d = MAX(src.depth >> (sl + l), 1);
			[self copyFromTexture:src sourceSlice:ss + s sourceLevel:sl + l sourceOrigin:MTLOriginMake(0, 0, 0) sourceSize:MTLSizeMake(w, h, d)
				toTexture:dst destinationSlice:ds + s destinationLevel:dl + l destinationOrigin:MTLOriginMake(0, 0, 0)];
		}
}
- (void)copyFromTexture:(id<MTLTexture>)src toTexture:(id<MTLTexture>)dst {
	NSUInteger slices = src.textureType == MTLTextureTypeCube || src.textureType == MTLTextureTypeCubeArray ? src.arrayLength * 6 : src.arrayLength;
	[self copyFromTexture:src sourceSlice:0 sourceLevel:0 toTexture:dst destinationSlice:0 destinationLevel:0 sliceCount:slices
		levelCount:MIN(src.mipmapLevelCount, dst.mipmapLevelCount)];
}
- (void)fillBuffer:(id<MTLBuffer>)buffer range:(NSRange)range value:(uint8_t)value {
	// the client's queue barrier (VKMTL_CARRY_QUEUE_BARRIER): a fill of the carriers' handshake buffer
	if ([(id)buffer isKindOfClass:[VKMTLBuffer class]] && ((VKMTLBuffer*)buffer)->_carryBuf && value == VKMTL_CARRY_QBAR_FILL_VALUE
	    && range.location >= VKMTL_CARRY_QBAR_FILL_AT && range.location - VKMTL_CARRY_QBAR_FILL_AT <= VKMTL_CARRY_QBAR_STAGES
	    && range.length >= 1 && range.length - 1 <= VKMTL_CARRY_QBAR_STAGES) {
		[self barrierAfterQueueStages:vkmtl_qbar_unpack((uint32_t)(range.location - VKMTL_CARRY_QBAR_FILL_AT))
		                 beforeStages:vkmtl_qbar_unpack((uint32_t)(range.length - 1))];
		return;
	}
	// a counter heap's entry (vkmtl_proto.h vkmtl_ts_header): the client's timestamp
	if ([(id)buffer isKindOfClass:[VKMTLBuffer class]] && ((VKMTLBuffer*)buffer)->_tsHeap && value == 0 && range.length == 8
	    && range.location >= VKMTL_TS_HEADER && (range.location - VKMTL_TS_HEADER) % 8 == 0
	    && (range.location - VKMTL_TS_HEADER) / 8 < ((VKMTLBuffer*)buffer)->_tsCount) {
		uint64_t t[2] = { vid(buffer), range.location };
		[_cb keep:buffer];
		[_cb addCommand:VKMTL_C_TIMESTAMP data:t size:sizeof(t)];
		return;
	}
	_mark = range.length == 4 && value == 0xff;
	uint64_t c[4] = { vid(buffer), range.location, range.length, value };
	[_cb keep:buffer];
	[_cb addCommand:VKMTL_C_FILL data:c size:sizeof(c)];
}
- (void)generateMipmapsForTexture:(id<MTLTexture>)t {
	uint64_t c = vid(t);
	[_cb keep:t];
	[_cb addCommand:VKMTL_C_MIPMAPS data:&c size:8];
}
- (void)synchronizeResource:(id<MTLResource>)r { (void)r; }
- (void)synchronizeTexture:(id<MTLTexture>)t slice:(NSUInteger)s level:(NSUInteger)l { (void)t; (void)s; (void)l; }
- (void)optimizeContentsForGPUAccess:(id<MTLTexture>)t { (void)t; }
- (void)optimizeContentsForGPUAccess:(id<MTLTexture>)t slice:(NSUInteger)s level:(NSUInteger)l { (void)t; (void)s; (void)l; }
- (void)optimizeContentsForCPUAccess:(id<MTLTexture>)t { (void)t; }
- (void)optimizeContentsForCPUAccess:(id<MTLTexture>)t slice:(NSUInteger)s level:(NSUInteger)l { (void)t; (void)s; (void)l; }
@end


// ---------------------------------------------------------------------------------------------------------
/* ---- ray tracing (acceleration structures) ---- */

@interface VKMTLAccelerationStructure : VKMTLResource {
@public
	NSUInteger _size;
}
@end
@implementation VKMTLAccelerationStructure
- (NSUInteger)size { return _size; }
- (NSUInteger)allocatedSize { return _size; }
- (MTLResourceID)gpuResourceID {
	uint32_t n = 0;
	uint64_t* reply = vk_call(VKMTL_AS_RESOURCE_ID, &_vkid, 8, &n);
	MTLResourceID rid = { 0 };
	if (reply && n == 8) rid._impl = *reply;
	free(reply);
	return rid;
}
@end

// A size query has no command buffer. For a build, retain every input until completion.
static void vk_as_desc(wbuf* b, MTLAccelerationStructureDescriptor* d, VKMTLCommandBuffer* cb) {
	if ([d isKindOfClass:[MTLInstanceAccelerationStructureDescriptor class]]) {
		MTLInstanceAccelerationStructureDescriptor* t = (id)d;
		NSArray* blases = t.instancedAccelerationStructures;
		NSUInteger type = t.instanceDescriptorType;
		BOOL valid = type <= MTLAccelerationStructureInstanceDescriptorTypeUserID &&
			!t.motionTransformBuffer && !t.motionTransformCount && t.instanceCount <= UINT32_MAX &&
			t.usage <= UINT32_MAX && blases.count <= (UINT32_MAX - 80) / 8;
		if ([t respondsToSelector:@selector(instanceTransformationMatrixLayout)] &&
			t.instanceTransformationMatrixLayout != MTLMatrixLayoutColumnMajor) valid = NO;
		wb_u32(b, valid ? 3 : 0); wb_u32(b, t.usage); wb_u32(b, t.instanceCount); wb_u32(b, 0);
		if (!valid) return;
		[cb keep:t.instanceDescriptorBuffer];
		wb_u64(b, vid(t.instanceDescriptorBuffer)); wb_u64(b, t.instanceDescriptorBufferOffset);
		wb_u64(b, t.instanceDescriptorStride ?: (type ? sizeof(MTLAccelerationStructureUserIDInstanceDescriptor)
			: sizeof(MTLAccelerationStructureInstanceDescriptor)));
		wb_u32(b, type); wb_u32(b, blases.count);
		for (id blas in blases) { [cb keep:blas]; wb_u64(b, vid(blas)); }
		return;
	}
	MTLPrimitiveAccelerationStructureDescriptor* p =
		[d isKindOfClass:[MTLPrimitiveAccelerationStructureDescriptor class]] ? (id)d : nil;
	Class tri = [MTLAccelerationStructureTriangleGeometryDescriptor class];
	Class box = [MTLAccelerationStructureBoundingBoxGeometryDescriptor class];
	uint32_t kind = p ? 1 : 0;
	if (p.motionKeyframeCount > 1 || p.geometryDescriptors.count > UINT32_MAX || d.usage > UINT32_MAX) kind = 0;
	// One geometry type per primitive structure: 1 triangles, 2 bounding boxes.
	if (kind == 1 && [p.geometryDescriptors.firstObject isKindOfClass:box]) kind = 2;
	for (MTLAccelerationStructureGeometryDescriptor* g in p.geometryDescriptors) {
		if (g.primitiveDataBuffer || g.intersectionFunctionTableOffset > UINT32_MAX) kind = 0;
		if (kind == 1 && [g isKindOfClass:tri]) {
			MTLAccelerationStructureTriangleGeometryDescriptor* t = (id)g;
			if (t.transformationMatrixBuffer || t.triangleCount > UINT32_MAX) kind = 0;
		} else if (kind == 2 && [g isKindOfClass:box]) {
			if (((MTLAccelerationStructureBoundingBoxGeometryDescriptor*)g).boundingBoxCount > UINT32_MAX) kind = 0;
		} else {
			kind = 0;
		}
	}
	wb_u32(b, kind); wb_u32(b, d.usage); wb_u32(b, p.geometryDescriptors.count); wb_u32(b, 0);
	if (kind == 2) {
		for (MTLAccelerationStructureBoundingBoxGeometryDescriptor* g in p.geometryDescriptors) {
			[cb keep:g.boundingBoxBuffer];
			wb_u64(b, vid(g.boundingBoxBuffer)); wb_u64(b, g.boundingBoxBufferOffset);
			wb_u64(b, g.boundingBoxStride ?: 24); wb_u32(b, g.boundingBoxCount);
			wb_u32(b, (g.opaque ? 1 : 0) | (g.allowDuplicateIntersectionFunctionInvocation ? 2 : 0));
			wb_u32(b, g.intersectionFunctionTableOffset); wb_u32(b, 0);
		}
		return;
	}
	if (kind != 1) return;
	for (MTLAccelerationStructureTriangleGeometryDescriptor* g in p.geometryDescriptors) {
		[cb keep:g.vertexBuffer]; [cb keep:g.indexBuffer];
		wb_u64(b, vid(g.vertexBuffer)); wb_u64(b, g.vertexBufferOffset); wb_u64(b, g.vertexStride ?: 12);
		wb_u32(b, g.vertexFormat); wb_u32(b, g.indexBuffer ? (uint32_t)g.indexType : UINT32_MAX);
		wb_u64(b, vid(g.indexBuffer)); wb_u64(b, g.indexBufferOffset); wb_u32(b, g.triangleCount);
		wb_u32(b, (g.opaque ? 1 : 0) | (g.allowDuplicateIntersectionFunctionInvocation ? 2 : 0));
		wb_u32(b, g.intersectionFunctionTableOffset); wb_u32(b, 0);
	}
}

@interface VKMTLAccelerationStructureCommandEncoder : VKMTLEncoder
@end
@implementation VKMTLAccelerationStructureCommandEncoder
- (void)endEncoding { [_cb addCommand:VKMTL_C_AS_END data:NULL size:0]; [_cb vkEncoderEnds]; }
- (void)buildAccelerationStructure:(id<MTLAccelerationStructure>)dst descriptor:(MTLAccelerationStructureDescriptor*)d
	scratchBuffer:(id<MTLBuffer>)scratch scratchBufferOffset:(NSUInteger)off {
	[_cb keep:dst]; [_cb keep:scratch];
	wbuf b = { 0 };
	wb_u64(&b, vid(dst)); wb_u64(&b, vid(scratch)); wb_u64(&b, off); vk_as_desc(&b, d, _cb);
	[_cb addCommand:VKMTL_C_AS_BUILD data:b.p size:(uint32_t)b.n];
	free(b.p);
}
- (void)refitAccelerationStructure:(id<MTLAccelerationStructure>)src descriptor:(MTLAccelerationStructureDescriptor*)d
	destination:(id<MTLAccelerationStructure>)dst scratchBuffer:(id<MTLBuffer>)scratch scratchBufferOffset:(NSUInteger)off {
	[_cb keep:src]; [_cb keep:dst]; [_cb keep:scratch];
	wbuf b = { 0 };
	wb_u64(&b, vid(src)); wb_u64(&b, vid(dst)); wb_u64(&b, vid(scratch)); wb_u64(&b, off); vk_as_desc(&b, d, _cb);
	[_cb addCommand:VKMTL_C_AS_REFIT data:b.p size:(uint32_t)b.n];
	free(b.p);
}
- (void)refitAccelerationStructure:(id<MTLAccelerationStructure>)src descriptor:(MTLAccelerationStructureDescriptor*)d
	destination:(id<MTLAccelerationStructure>)dst scratchBuffer:(id<MTLBuffer>)scratch scratchBufferOffset:(NSUInteger)off
	options:(MTLAccelerationStructureRefitOptions)options {
	[self refitAccelerationStructure:src descriptor:(options & ~MTLAccelerationStructureRefitOptionVertexData) ? nil : d
		destination:dst scratchBuffer:scratch scratchBufferOffset:off];
}
- (void)copyAccelerationStructure:(id<MTLAccelerationStructure>)src toAccelerationStructure:(id<MTLAccelerationStructure>)dst {
	uint64_t c[] = { vid(src), vid(dst) };
	[_cb keep:src]; [_cb keep:dst];
	[_cb addCommand:VKMTL_C_AS_COPY data:c size:sizeof(c)];
}
@end

// Stage 4: libraries, functions, compute pipeline states, samplers, compute encoders

static NSError* vk_error(NSString* domain, NSInteger code, const char* text, uint32_t len) {
	NSString* msg = text ? [[[NSString alloc] initWithBytes:text length:len encoding:NSUTF8StringEncoding] autorelease] : @"mtlvk refused";
	return [NSError errorWithDomain:domain code:code userInfo:@{ NSLocalizedDescriptionKey: msg ?: @"mtlvk refused" }];
}
// The {u32 len, text} error at `off` of a reply.
static NSError* vk_reply_error(NSString* domain, NSInteger code, const char* r, uint32_t rs, uint32_t off) {
	uint32_t len = 0;
	if (r && rs >= off + 4) { memcpy(&len, r + off, 4); if (off + 4 + len > rs) len = rs - off - 4; }
	return vk_error(domain, code, r && len ? r + off + 4 : NULL, len);
}

@interface VKMTLLibrary : VKMTLObject {
@public
	NSArray<NSString*>* _names;
	NSMutableDictionary<NSString*, NSNumber*>* _types;
	NSString* _overrideTriple;
}
@end
@interface VKMTLFunction : VKMTLObject {
@public
	VKMTLLibrary* _library;
	NSString* _name;
	MTLFunctionType _type;
	MTLFunctionOptions _fnOptions;
}
@end

@implementation VKMTLFunction
- (id<MTLDevice>)device { return (id<MTLDevice>)g_device; }
- (NSString*)name { return _name; }
- (MTLFunctionType)functionType { return _type; }
- (MTLFunctionOptions)options { return _fnOptions; }
- (MTLPatchType)patchType { return MTLPatchTypeNone; }
- (NSInteger)patchControlPointCount { return -1; }
- (NSArray*)vertexAttributes { VK_GAP_ONCE("a function's vertexAttributes: answered nil"); return nil; }
- (NSArray*)stageInputAttributes { VK_GAP_ONCE("a function's stageInputAttributes: answered nil"); return nil; }
- (NSDictionary*)functionConstantsDictionary { VK_GAP_ONCE("a function's functionConstantsDictionary: answered empty"); return @{}; }
- (NSString*)description { return [NSString stringWithFormat:@"<VKMTLFunction %@ type %lu>", _name, (unsigned long)_type]; }
- (void)dealloc { vk_send(VKMTL_OBJ_DEL, &_vkid, 8); [_library release]; [_name release]; [super dealloc]; }
@end

static int g_dump_libs;
static _Atomic int g_dump_n;

@implementation VKMTLLibrary
- (instancetype)initWithBytes:(const void*)p length:(size_t)n error:(NSError**)error {
	self = [super init];
	_vkid = vk_new_id();
	if (g_dump_libs) {
		// x86Sim: into $X86SIM_VKMTL_DUMP_DIR (a Darling path), default $HOME/tmp (the device's data/tmp for metalhostd)
		char path[1024], dflt[900];
		const char* dir = getenv("X86SIM_VKMTL_DUMP_DIR");
		if (!dir) { snprintf(dflt, sizeof(dflt), "%s/tmp", getenv("HOME") ?: "/private/tmp"); dir = dflt; }
		snprintf(path, sizeof(path), "%s/lib-%d-%d.metallib", dir, getpid(), atomic_fetch_add(&g_dump_n, 1));
		FILE* f = fopen(path, "wb");
		if (f) { fwrite(p, 1, n, f); fclose(f); VKLOG("library %llu (%zu bytes) saved to %s", _vkid, n, path); }
	}
	wbuf b = { 0 };
	wb_u64(&b, _vkid); wb_u64(&b, n); wb_put(&b, p, n);
	uint32_t rs = 0;
	char* r = vk_call(VKMTL_LIB_NEW, b.p, (uint32_t)b.n, &rs);
	free(b.p);
	int32_t st = -1; uint32_t count = 0;
	if (r && rs >= 8) { memcpy(&st, r, 4); memcpy(&count, r + 4, 4); }
	if (st != 0) {
		NSError* e = vk_reply_error(MTLLibraryErrorDomain, MTLLibraryErrorInternal, r, rs, 8);
		VKLOG("library %llu (%zu bytes): mtlvk refused: %s", _vkid, n, e.localizedDescription.UTF8String);
		if (error) *error = e;
		free(r);
		[self release];
		return nil;
	}
	NSMutableArray* names = [NSMutableArray array];
	_types = [[NSMutableDictionary alloc] init];
	uint32_t off = 8;
	for (uint32_t i = 0; i < count && off + 8 <= rs; i++) {
		uint32_t ty, nl; memcpy(&ty, r + off, 4); memcpy(&nl, r + off + 4, 4); off += 8;
		if (off + nl > rs) break;
		NSString* name = [[[NSString alloc] initWithBytes:r + off length:nl encoding:NSUTF8StringEncoding] autorelease];
		off += nl;
		[names addObject:name];
		_types[name] = @(ty);
	}
	_names = [names copy];
	free(r);
	VKTRACE("library %llu: %zu bytes, functions %s", _vkid, n, [_names componentsJoinedByString:@","].UTF8String);
	return self;
}
- (void)dealloc { vk_send(VKMTL_OBJ_DEL, &_vkid, 8); [_names release]; [_types release]; [_overrideTriple release]; [super dealloc]; }
- (id<MTLDevice>)device { return (id<MTLDevice>)g_device; }
- (NSArray<NSString*>*)functionNames { return _names; }
- (MTLLibraryType)type { return MTLLibraryTypeExecutable; }
// MTLSimImplementation sets "air64-apple-macosx10.14.0" (for the Mac's compiler); metal2vulkan takes the
// simulator's triple as it is, so it is only remembered.
- (NSString*)overrideTriple { return _overrideTriple; }
- (void)setOverrideTriple:(NSString*)t { [_overrideTriple release]; _overrideTriple = [t copy]; VKTRACE("library %llu: overrideTriple %s", _vkid, t.UTF8String); }
- (NSString*)installName { return nil; }
- (id<MTLFunction>)newFunctionWithName:(NSString*)name constants:(MTLFunctionConstantValues*)cv error:(NSError**)error {
	if (!name) return nil;
	wbuf b = { 0 };
	uint64_t fid = vk_new_id();
	const char* nm = name.UTF8String;
	uint32_t nl = (uint32_t)strlen(nm), nconst = 0;
	wbuf cb = { 0 };
	if (cv) {
		// MTLFunctionConstantValues has no public getters: vk_constant_values() reads what its setters recorded
		extern uint32_t vk_constant_values(MTLFunctionConstantValues* cv, wbuf* out);
		nconst = vk_constant_values(cv, &cb);
	}
	wb_u64(&b, fid); wb_u64(&b, _vkid); wb_u32(&b, nl); wb_u32(&b, nconst); wb_put(&b, nm, nl);
	if (cb.n) wb_put(&b, cb.p, cb.n);
	free(cb.p);
	uint32_t rs = 0;
	char* r = vk_call(VKMTL_FUNC_NEW, b.p, (uint32_t)b.n, &rs);
	free(b.p);
	int32_t st = -1; uint32_t ty = 0;
	if (r && rs >= 8) { memcpy(&st, r, 4); memcpy(&ty, r + 4, 4); }
	if (st != 0) {
		NSError* e = vk_reply_error(MTLLibraryErrorDomain, MTLLibraryErrorFunctionNotFound, r, rs, 8);
		VKLOG("function %s: mtlvk refused: %s", nm, e.localizedDescription.UTF8String);
		if (error) *error = e;
		free(r);
		return nil;
	}
	free(r);
	VKMTLFunction* f = [[VKMTLFunction alloc] init];
	f->_vkid = fid;
	f->_library = [self retain];
	f->_name = [name copy];
	f->_type = (MTLFunctionType)ty;
	VKTRACE("function %llu: %s type %u, %u constants", fid, nm, ty, nconst);
	return (id<MTLFunction>)f;
}
- (id<MTLFunction>)newFunctionWithName:(NSString*)name { return [self newFunctionWithName:name constants:nil error:NULL]; }
- (id<MTLFunction>)newFunctionWithName:(NSString*)name constantValues:(MTLFunctionConstantValues*)cv error:(NSError**)error {
	return [self newFunctionWithName:name constants:cv error:error];
}
- (void)newFunctionWithName:(NSString*)name constantValues:(MTLFunctionConstantValues*)cv
	completionHandler:(void (^)(id<MTLFunction>, NSError*))handler {
	NSError* e = nil;
	id<MTLFunction> f = [self newFunctionWithName:name constants:cv error:&e];
	handler(f, e);
	[f release];
}
- (id<MTLFunction>)newFunctionWithDescriptor:(MTLFunctionDescriptor*)d error:(NSError**)error {
	VKMTLFunction* f = (VKMTLFunction*)[self newFunctionWithName:d.name constants:d.constantValues error:error];
	if (f) f->_fnOptions = d.options;
	return (id<MTLFunction>)f;
}
- (void)newFunctionWithDescriptor:(MTLFunctionDescriptor*)d completionHandler:(void (^)(id<MTLFunction>, NSError*))handler {
	NSError* e = nil;
	id<MTLFunction> f = [self newFunctionWithDescriptor:d error:&e];
	handler(f, e);
	[f release];
}
@end

// Function constant values: MTLFunctionConstantValues keeps them in a private MTLFunctionConstantValuesInternal
// whose layout we don't know and has no getters, so its three setters are swizzled (in metalhostd only) to
// record what is set, keyed by the object.
static NSMapTable* g_cv_records; // MTLFunctionConstantValues -> NSMutableArray of @[index or name, type, NSData]
static pthread_mutex_t g_cv_lock = PTHREAD_MUTEX_INITIALIZER;

static size_t vk_data_type_size(MTLDataType t) {
	switch (t) {
	case MTLDataTypeBool: case MTLDataTypeChar: case MTLDataTypeUChar: return 1;
	case MTLDataTypeBool2: case MTLDataTypeChar2: case MTLDataTypeUChar2: case MTLDataTypeShort: case MTLDataTypeUShort: case MTLDataTypeHalf: return 2;
	case MTLDataTypeBool3: case MTLDataTypeChar3: case MTLDataTypeUChar3: return 3;
	case MTLDataTypeBool4: case MTLDataTypeChar4: case MTLDataTypeUChar4: case MTLDataTypeShort2: case MTLDataTypeUShort2: case MTLDataTypeHalf2:
	case MTLDataTypeInt: case MTLDataTypeUInt: case MTLDataTypeFloat: return 4;
	case MTLDataTypeShort3: case MTLDataTypeUShort3: case MTLDataTypeHalf3: return 6;
	case MTLDataTypeShort4: case MTLDataTypeUShort4: case MTLDataTypeHalf4: case MTLDataTypeInt2: case MTLDataTypeUInt2: case MTLDataTypeFloat2:
	case MTLDataTypeLong: case MTLDataTypeULong: return 8;
	case MTLDataTypeInt3: case MTLDataTypeUInt3: case MTLDataTypeFloat3: return 12;
	case MTLDataTypeInt4: case MTLDataTypeUInt4: case MTLDataTypeFloat4: return 16;
	default: return 0;
	}
}

static void (*real_setIndex)(id, SEL, const void*, MTLDataType, NSUInteger);
static void (*real_setName)(id, SEL, const void*, MTLDataType, NSString*);
static void (*real_setRange)(id, SEL, const void*, MTLDataType, NSRange);
static void vk_cv_record(id cv, id key, MTLDataType t, const void* v) {
	size_t n = vk_data_type_size(t);
	if (!n || !v) return;
	pthread_mutex_lock(&g_cv_lock);
	if (!g_cv_records) g_cv_records = [[NSMapTable weakToStrongObjectsMapTable] retain];
	NSMutableArray* a = [g_cv_records objectForKey:cv];
	if (!a) { a = [NSMutableArray array]; [g_cv_records setObject:a forKey:cv]; }
	[a addObject:@[ key, @(t), [NSData dataWithBytes:v length:n] ]];
	pthread_mutex_unlock(&g_cv_lock);
}
static void my_setIndex(id self, SEL sel, const void* v, MTLDataType t, NSUInteger i) { vk_cv_record(self, @(i), t, v); real_setIndex(self, sel, v, t, i); }
static void my_setName(id self, SEL sel, const void* v, MTLDataType t, NSString* n) { vk_cv_record(self, [[n copy] autorelease], t, v); real_setName(self, sel, v, t, n); }
static void my_setRange(id self, SEL sel, const void* v, MTLDataType t, NSRange r) {
	size_t n = vk_data_type_size(t);
	for (NSUInteger i = 0; i < r.length && n; i++) vk_cv_record(self, @(r.location + i), t, (const char*)v + i * n);
	real_setRange(self, sel, v, t, r);
}
static void vk_hook_constant_values(void) {
	Class c = [MTLFunctionConstantValues class];
	Method m;
	if ((m = class_getInstanceMethod(c, @selector(setConstantValue:type:atIndex:)))) real_setIndex = (void*)method_setImplementation(m, (IMP)my_setIndex);
	if ((m = class_getInstanceMethod(c, @selector(setConstantValue:type:withName:)))) real_setName = (void*)method_setImplementation(m, (IMP)my_setName);
	if ((m = class_getInstanceMethod(c, @selector(setConstantValues:type:withRange:)))) real_setRange = (void*)method_setImplementation(m, (IMP)my_setRange);
}
uint32_t vk_constant_values(MTLFunctionConstantValues* cv, wbuf* out) {
	pthread_mutex_lock(&g_cv_lock);
	NSArray* a = [[[g_cv_records objectForKey:cv] copy] autorelease];
	pthread_mutex_unlock(&g_cv_lock);
	uint32_t n = 0;
	for (NSArray* e in a) {
		id key = e[0];
		NSData* d = e[2];
		vkmtl_fconst fc = { 0, (uint32_t)[e[1] unsignedIntValue], (uint32_t)d.length, 0 };
		const char* name = NULL;
		if ([key isKindOfClass:[NSString class]]) { fc.index = ~0u; name = [key UTF8String]; fc.nameLen = (uint32_t)strlen(name); }
		else fc.index = [key unsignedIntValue];
		wb_put(out, &fc, sizeof(fc));
		if (name) wb_put(out, name, fc.nameLen);
		wb_put(out, d.bytes, d.length);
		n++;
	}
	if (cv && !a.count) VKLOG("function constant values %p: none recorded", cv);
	return n;
}

// ---------------------------------------------------------------------------------------------------------
// x86Sim Metal 4 link (requests 70-72; linux/mtlvk/src/conn/ftab.rs): MTLLinkedFunctions of pipeline descriptors.
//
// MetalSerializer carries no linked functions: Apple's reader of pipeline descriptors sets none of
// linkedFunctions / vertexLinkedFunctions / fragmentLinkedFunctions, and the client's serializer writes none. It
// does carry the label (property 2). So libsimshim (host/simshim/compat/simshim_link.m) serializes a copy of the
// descriptor whose label is VK_LINK_TAG, then `;`-separated fields, then ESC and the app's label ("N": nil, or "L"
// and the label):
//   T=<hex>             the pipeline's token (the client names the pipeline by it: visible function tables)
//   <s>F=<refs>         stage s (c compute, v vertex, f fragment) functions, as their references (a linked
//                       function's is that of the variant libsimshim sends for it: simshim_link.m lk_ref)
//   <s>P=<refs> <s>B=<refs>   privateFunctions, binaryFunctions
//   <s>G=<hex name>:<refs>    one group of groups
// (refs: decimal, comma-separated; "x" for a function that is not a simulator function; vkmtl_link.h).
// vk_link_take (on the borrowed deserializers) turns them back into MTLLinkedFunctions of this process's functions
// (the deserializer's functionWithFunctionRef:) and restores the label; the pipeline state methods send them whole.
// A reference that names no function ("x", or the reference 0 an older libsimshim sends for a function the simulator
// compiled for no stage) fails only a stage whose function takes a visible or intersection function table (mtlvk's
// VKMTL_LINK_REACH). vk_link_drop_unused makes any other stage without its linked functions, as before they reached
// metalhostd: its function calls them by name only, and the compiler fails by name a call that survives specialization
// and that none resolves (RenderBox's icon fragments call custom_fn and custom_blend only under some constants).
#define VK_LINK_TAG "\x1bx86sim-link1;"
static const void* k_link_token = &k_link_token;  // descriptor -> NSNumber token
static const void* k_link_error = &k_link_error;  // descriptor -> NSString: why its linked functions cannot be made
// descriptor -> NSDictionary {stage ("c", "v", "f"): NSString}: why that stage's linked functions cannot be made
static const void* k_link_stage_error = &k_link_stage_error;
static const void* k_link_nolabel = &k_link_nolabel;  // descriptor -> YES: the app set no label (the tag stays on it)

// A deserialized pipeline descriptor's label as the app set it (Metal asserts on setLabel:nil: "label must not be nil",
// so a descriptor whose app set none keeps libsimshim's tag, marked)
static NSString* vk_desc_label(id d) { return objc_getAssociatedObject(d, k_link_nolabel) ? nil : [d label]; }

static BOOL vk_linked_any(MTLLinkedFunctions* lf) {
	return lf && (lf.functions.count || lf.privateFunctions.count || lf.binaryFunctions.count || lf.groups.count);
}

static NSString* vk_hex_name(const char* p, size_t n) {
	if (n % 2) return nil;
	NSMutableData* d = [NSMutableData dataWithLength:n / 2];
	uint8_t* o = d.mutableBytes;
	for (size_t i = 0; i < n / 2; i++) {
		unsigned v;
		char two[3] = { p[2 * i], p[2 * i + 1], 0 };
		if (sscanf(two, "%2x", &v) != 1) return nil;
		o[i] = (uint8_t)v;
	}
	return [[[NSString alloc] initWithData:d encoding:NSUTF8StringEncoding] autorelease];
}

// The functions of `refs` (n bytes; "12,13") through the deserializer; nil with *why on a reference it has none for.
static NSArray* vk_link_refs(id ctx, const char* refs, size_t n, NSString** why) {
	NSMutableArray* out = [NSMutableArray array];
	SEL sel = sel_registerName("functionWithFunctionRef:");
	if (![ctx respondsToSelector:sel]) { *why = @"the deserializer resolves no function references"; return nil; }
	const char* end = refs + n;
	while (refs < end) {
		const char* comma = memchr(refs, ',', (size_t)(end - refs));
		if (!comma) comma = end;
		unsigned long ref = 0;
		const char* bad = NULL;
		if (!vkmtl_link_ref(refs, (size_t)(comma - refs), &ref, &bad)) { *why = @(bad); return nil; }
		id f = ((id (*)(id, SEL, unsigned))objc_msgSend)(ctx, sel, (unsigned)ref);
		if (![f isKindOfClass:objc_getClass("VKMTLFunction")]) {
			*why = [NSString stringWithFormat:@"linked function reference %lu names no function of this device", ref];
			return nil;
		}
		[out addObject:f];
		refs = comma + 1;
	}
	return out;
}

// Takes libsimshim's tag out of a deserialized descriptor's label: its linked functions (stages: "c" compute, "vf"
// render) set on it, its token and any refusal kept on it (a stage's: k_link_stage_error; the tag's: k_link_error),
// the app's label restored.
static void vk_link_take(id d, id ctx, const char* stages) {
	NSString* label = [d label];
	const char* s = label.UTF8String;
	size_t pre = strlen(VK_LINK_TAG);
	if (!s || strncmp(s, VK_LINK_TAG, pre) != 0) return;
	const char* fields = s + pre;
	const char* esc = strchr(fields, '\x1b');
	NSString* why = nil;
	NSMutableDictionary* lists = [NSMutableDictionary dictionary];  // "cF" -> functions, "cG" -> {name: functions}
	NSMutableDictionary* stage_why = [NSMutableDictionary dictionary];  // "c" -> the stage's first refusal
	uint64_t token = 0;
	for (const char* f = fields; esc && f < esc && !why;) {
		const char* semi = memchr(f, ';', (size_t)(esc - f));
		if (!semi) { why = @"a malformed linked function tag"; break; }
		const char* eq = memchr(f, '=', (size_t)(semi - f));
		if (!eq) { why = @"a malformed linked function tag"; break; }
		NSString* key = [[[NSString alloc] initWithBytes:f length:(NSUInteger)(eq - f) encoding:NSUTF8StringEncoding] autorelease];
		const char* v = eq + 1;
		size_t vn = (size_t)(semi - v);
		if ([key isEqualToString:@"T"]) {
			char hex[20] = { 0 };
			if (vn && vn < sizeof(hex)) { memcpy(hex, v, vn); token = strtoull(hex, NULL, 16); }
		} else if (key.length == 2 && strchr(stages, [key characterAtIndex:0]) && strchr("FPB", [key characterAtIndex:1])) {
			NSString* swhy = nil;
			NSArray* fs = vk_link_refs(ctx, v, vn, &swhy);
			if (fs) lists[key] = fs;
			NSString* st = [key substringToIndex:1];
			if (swhy && !stage_why[st]) stage_why[st] = swhy;
		} else if (key.length == 2 && strchr(stages, [key characterAtIndex:0]) && [key characterAtIndex:1] == 'G') {
			const char* colon = memchr(v, ':', vn);
			NSString* name = colon ? vk_hex_name(v, (size_t)(colon - v)) : nil;
			if (!name) { why = @"a malformed linked function group"; break; }
			NSString* swhy = nil;
			NSArray* fs = vk_link_refs(ctx, colon + 1, (size_t)(semi - colon - 1), &swhy);
			NSMutableDictionary* g = lists[key] ?: [NSMutableDictionary dictionary];
			if (fs) g[name] = fs;
			lists[key] = g;
			NSString* st = [key substringToIndex:1];
			if (swhy && !stage_why[st]) stage_why[st] = swhy;
		} else {
			why = [NSString stringWithFormat:@"linked functions of a stage this descriptor has not (%@)", key];
		}
		f = semi + 1;
	}
	if (!esc) why = @"a malformed linked function tag";
	// the app's label
	if (esc && esc[1] == 'L') [d setLabel:[NSString stringWithUTF8String:esc + 2]];
	else objc_setAssociatedObject(d, k_link_nolabel, (id)kCFBooleanTrue, OBJC_ASSOCIATION_RETAIN);
	for (const char* st = stages; *st && !why; st++) {
		NSString* (^k)(char) = ^(char c) { return [NSString stringWithFormat:@"%c%c", *st, c]; };
		if (!lists[k('F')] && !lists[k('P')] && !lists[k('B')] && !lists[k('G')]) continue;
		if (stage_why[[NSString stringWithFormat:@"%c", *st]]) continue;  // fails the stage if its function can call them
		MTLLinkedFunctions* lf = [MTLLinkedFunctions linkedFunctions];
		if (lists[k('F')]) lf.functions = lists[k('F')];
		if (lists[k('P')]) lf.privateFunctions = lists[k('P')];
		if (lists[k('B')]) lf.binaryFunctions = lists[k('B')];
		if (lists[k('G')]) lf.groups = lists[k('G')];
		if (*st == 'c') [d setLinkedFunctions:lf];
		else if (*st == 'v') [d setVertexLinkedFunctions:lf];
		else [d setFragmentLinkedFunctions:lf];
	}
	if (why) {
		VKLOG("REFUSED pipeline %s: %s", [vk_desc_label(d) UTF8String] ?: "-", why.UTF8String);
		objc_setAssociatedObject(d, k_link_error, why, OBJC_ASSOCIATION_RETAIN);
	} else if (stage_why.count) {
		objc_setAssociatedObject(d, k_link_stage_error, stage_why, OBJC_ASSOCIATION_RETAIN);
	}
	if (token) objc_setAssociatedObject(d, k_link_token, @(token), OBJC_ASSOCIATION_RETAIN);
}

// VKMTL_LINK_REACH: bit i set when fs[i] takes a function table (every bit where mtlvk does not answer it).
static uint32_t vk_link_reach(id const* fs, uint32_t n) {
	if (!g_vk_link_reach || !n || n > 32) return ~0u;
	wbuf b = { 0 };
	wb_u32(&b, n); wb_u32(&b, 0);
	for (uint32_t i = 0; i < n; i++) wb_u64(&b, vid(fs[i]));
	uint32_t rs = 0;
	char* r = vk_call(VKMTL_LINK_REACH, b.p, (uint32_t)b.n, &rs);
	free(b.p);
	uint32_t reach = vkmtl_link_reach_reply(r, rs);
	free(r);
	return reach;
}

static MTLLinkedFunctions* vk_link_stage(id d, char st) {
	return st == 'c' ? [d linkedFunctions] : st == 'v' ? [d vertexLinkedFunctions] : [d fragmentLinkedFunctions];
}

// The stages (`stages`, their functions `fs`, nil for none) of a deserialized descriptor with a linked function that
// could not be made, whose functions take no function table, lose their refusal (vkmtl_link_use): the pipeline is made
// without their linked functions, as before linked functions reached metalhostd. One that takes a table keeps it.
static void vk_link_drop_unused(id d, const char* stages, id const* fs) {
	NSDictionary* errs = objc_getAssociatedObject(d, k_link_stage_error);
	if (objc_getAssociatedObject(d, k_link_error)) return;
	id ask[3];
	char which[3];
	uint32_t n = 0;
	Class fc = objc_getClass("VKMTLFunction");
	for (const char* st = stages; *st && n < 3; st++) {
		if (!errs[[NSString stringWithFormat:@"%c", *st]]) continue;
		id f = fs[st - stages];
		if (![f isKindOfClass:fc]) continue;  // no function to ask about: refused as before
		ask[n] = f;
		which[n++] = *st;
	}
	if (!n) return;
	uint32_t reach = vk_link_reach(ask, n);
	NSMutableDictionary* left = [[errs mutableCopy] autorelease];
	for (uint32_t i = 0; i < n; i++) {
		NSString* st = [NSString stringWithFormat:@"%c", which[i]];
		MTLLinkedFunctions* lf = vk_link_stage(d, which[i]);
		enum vkmtl_link_use use = vkmtl_link_use(vk_linked_any(lf), errs[st] != nil, (reach >> i) & 1);
		if (use != VKMTL_LINK_DROP) continue;
		VKLOG("pipeline %s: %s function %s takes no function table: made without its linked functions (%s)",
			[vk_desc_label(d) UTF8String] ?: "-", which[i] == 'c' ? "kernel" : which[i] == 'v' ? "vertex" : "fragment",
			[ask[i] name].UTF8String, [errs[st] UTF8String]);
		MTLLinkedFunctions* none = [MTLLinkedFunctions linkedFunctions];
		if (which[i] == 'c') [d setLinkedFunctions:none];
		else if (which[i] == 'v') [d setVertexLinkedFunctions:none];
		else [d setFragmentLinkedFunctions:none];
		[left removeObjectForKey:st];
	}
	objc_setAssociatedObject(d, k_link_stage_error, left.count ? left : nil, OBJC_ASSOCIATION_RETAIN);
}

// Why a deserialized descriptor's linked functions cannot be made (after vk_link_drop_unused): the tag's refusal, else
// the first refused stage's (in `stages` order); nil for none.
static NSString* vk_link_refusal(id d, const char* stages) {
	NSString* why = objc_getAssociatedObject(d, k_link_error);
	NSDictionary* errs = objc_getAssociatedObject(d, k_link_stage_error);
	for (const char* st = stages; *st && !why; st++) why = errs[[NSString stringWithFormat:@"%c", *st]];
	return why;
}

// Pipeline states by libsimshim's token (weak): a visible function table binding names its pipeline by it. A state whose last
// release has begun is still here until its dealloc has the lock. So it is retained through a weak reference, which gives nil
// then; `is` tells which state the place is of, for the dealloc.
typedef struct { id weak; const void* is; } vk_link_place;
static pthread_mutex_t g_link_lock = PTHREAD_MUTEX_INITIALIZER;
static NSMapTable* g_link_states;  // token -> vk_link_place
static vk_link_place* vk_link_at(uint64_t token) {  // g_link_lock held
	return g_link_states ? NSMapGet(g_link_states, (const void*)(uintptr_t)token) : NULL;
}
static void vk_link_register(uint64_t token, id pso) {
	if (!token) return;
	pthread_mutex_lock(&g_link_lock);
	if (!g_link_states) g_link_states = [[NSMapTable alloc] initWithKeyOptions:NSPointerFunctionsOpaqueMemory | NSPointerFunctionsOpaquePersonality
		valueOptions:NSPointerFunctionsOpaqueMemory | NSPointerFunctionsOpaquePersonality capacity:16];
	vk_link_place* at = vk_link_at(token);
	if (at) objc_destroyWeak(&at->weak);
	else NSMapInsert(g_link_states, (const void*)(uintptr_t)token, at = calloc(1, sizeof(*at)));
	objc_initWeak(&at->weak, pso);
	at->is = pso;
	pthread_mutex_unlock(&g_link_lock);
}
// x86Sim link tables mtlvk holds for libsimshim's tables (vk_vft_bind): table token -> vk_vft, under g_link_lock
typedef struct {
	uint64_t vkid, pipeline, version;
	uint32_t stage, count;
} vk_vft;
static NSMutableDictionary* g_vfts;
// A dying pipeline state leaves the registry (its dealloc), and its tables go first.
static void vk_link_forget(uint64_t token, id pso) {
	if (!token) return;
	NSMutableArray* gone = [NSMutableArray array];
	pthread_mutex_lock(&g_link_lock);
	vk_link_place* at = vk_link_at(token);
	if (at && at->is == (const void*)pso) {
		NSMapRemove(g_link_states, (const void*)(uintptr_t)token);
		objc_destroyWeak(&at->weak);
		free(at);
		for (NSNumber* k in g_vfts.allKeys) {
			const vk_vft* v = [g_vfts[k] bytes];
			if (v->pipeline != token) continue;
			[gone addObject:@(v->vkid)];
			[g_vfts removeObjectForKey:k];
		}
	}
	pthread_mutex_unlock(&g_link_lock);
	for (NSNumber* id_ in gone) {
		uint64_t t = id_.unsignedLongLongValue;
		vk_send(VKMTL_OBJ_DEL, &t, 8);
	}
}
// Whether `pso` is still the token's state (g_link_lock held).
static BOOL vk_link_state_live(uint64_t token, id pso) {
	vk_link_place* at = vk_link_at(token);
	return at && at->is == (const void*)pso;
}
// The live pipeline state of a token, retained (nil: none, or it is being freed).
static id vk_link_state(uint64_t token) {
	pthread_mutex_lock(&g_link_lock);
	vk_link_place* at = vk_link_at(token);
	id p = at ? objc_loadWeakRetained(&at->weak) : nil;
	pthread_mutex_unlock(&g_link_lock);
	return p;
}

// vkmtl_linked {u32 nFunctions, nPrivate, nBinary, nGroups, function ids, groups} of `lf`; NO with *why when a function
// is not this device's. *table: what a visible function table of the stage holds (functions, then binaryFunctions).
static BOOL vk_put_linked(wbuf* b, MTLLinkedFunctions* lf, NSArray** table, const char** why) {
	NSArray* lists[3] = { lf.functions ?: @[], lf.privateFunctions ?: @[], lf.binaryFunctions ?: @[] };
	NSArray* names = [lf.groups.allKeys sortedArrayUsingSelector:@selector(compare:)] ?: @[];
	Class fc = objc_getClass("VKMTLFunction");
	for (int i = 0; i < 3; i++)
		for (id f in lists[i])
			if (![f isKindOfClass:fc]) { *why = "a linked function that is not this device's"; return NO; }
	for (NSString* n in names)
		for (id f in lf.groups[n])
			if (![f isKindOfClass:fc]) { *why = "a linked function group member that is not this device's"; return NO; }
	wb_u32(b, (uint32_t)lists[0].count); wb_u32(b, (uint32_t)lists[1].count); wb_u32(b, (uint32_t)lists[2].count);
	wb_u32(b, (uint32_t)names.count);
	for (int i = 0; i < 3; i++)
		for (id f in lists[i]) wb_u64(b, vid(f));
	for (NSString* n in names) {
		NSArray* m = lf.groups[n];
		const char* u = n.UTF8String;
		wb_u32(b, (uint32_t)m.count); wb_u32(b, (uint32_t)strlen(u)); wb_put(b, u, strlen(u));
		for (id f in m) wb_u64(b, vid(f));
	}
	if (table) *table = [lists[0] arrayByAddingObjectsFromArray:lists[2]];
	return YES;
}

@interface VKMTLComputePipelineState : VKMTLObject {
@public
	NSUInteger _tew, _maxTotal, _staticTG;
	BOOL _icb;
	uint64_t _icbRid;   // mtlvk's resource ID for an indirect command buffer's commands (VKMTL_PSO_RID), once asked
	NSArray* _table;      // x86Sim link: what its visible function tables hold (functions, then binaryFunctions)
	uint64_t _linkToken;  // libsimshim's name for it (0: none)
}
@end
@implementation VKMTLComputePipelineState
- (id<MTLDevice>)device { return (id<MTLDevice>)g_device; }
- (NSUInteger)threadExecutionWidth { return _tew; }
- (NSUInteger)maxTotalThreadsPerThreadgroup { return _maxTotal; }
- (NSUInteger)staticThreadgroupMemoryLength { return _staticTG; }
- (BOOL)supportIndirectCommandBuffers { return _icb; }
- (MTLResourceID)gpuResourceID { MTLResourceID r; r._impl = _vkid; return r; }
- (NSUInteger)imageblockMemoryLengthForDimensions:(MTLSize)d { (void)d; return 0; }
- (MTLShaderValidation)shaderValidation { return MTLShaderValidationDefault; }
- (MTLSize)requiredThreadsPerThreadgroup { return MTLSizeMake(0, 0, 0); }
- (uint64_t)uniqueIdentifier { return _vkid; }
// x86Sim: iOS 27 persistent-kernel / forward-progress queries on compute pipelines.
- (NSInteger)forwardProgressUsage { return 0; }
- (MTLSize)recommendedPersistentThreadgroupsPerGridForThreadsPerThreadgroup:(MTLSize)tpt {
	(void)tpt; return MTLSizeMake(0, 0, 0);
}
- (void)dealloc { vk_link_forget(_linkToken, self); vk_send(VKMTL_OBJ_DEL, &_vkid, 8); [_table release]; [super dealloc]; }
@end

@interface VKMTLSamplerState : VKMTLObject {
@public
	uint64_t _rid;
}
@end
@implementation VKMTLSamplerState
- (id<MTLDevice>)device { return (id<MTLDevice>)g_device; }
- (MTLResourceID)gpuResourceID { MTLResourceID r; r._impl = _rid; return r; }
// the app's -[MTLSimSamplerState gpuResourceID] (libsimshim), as for textures
- (uint64_t)uniqueIdentifier { return _rid; }
- (void)dealloc { vk_send(VKMTL_OBJ_DEL, &_vkid, 8); [super dealloc]; }
@end

static BOOL vk_vft_bind(const void* p, NSUInteger n, uint32_t stage, VKMTLCommandBuffer* cb, uint64_t* out);
static BOOL vk_vft_bind_staged(id b, NSUInteger o, uint32_t stage, VKMTLCommandBuffer* cb, uint64_t* out);

@interface VKMTLComputeCommandEncoder : VKMTLEncoder {
@public
	MTLDispatchType _dispatchType;
	size_t _beginAt;  // where its VKMTL_C_CS_BEGIN is in the command buffer's commands
	// what useResource(s):usage: / useHeap(s): named, in order (nil entries too): a sparse carrier names objects by
	// their place here (vkmtl_sparse_carrier.h). Not retained: the command buffer keeps them.
	id* _uses;
	uint32_t _nuses, _capuses;
}
@end

// a C_SPARSE_TEXTURE / C_SPARSE_BUFFER record (vkmtl_proto.h, commands 95-96)
typedef struct {
	uint32_t op, mode;
	uint64_t texture, pool, source;
	uint32_t level, slice, srcLevel, srcSlice;
	uint64_t region[6], origin[3], page, indirectOffset;
} vk_sparse_tex_cmd;
typedef struct {
	uint32_t op, mode;
	uint64_t buffer, pool, source, start, count, offset;
} vk_sparse_buf_cmd;
_Static_assert(sizeof(vk_sparse_tex_cmd) == 136 && sizeof(vk_sparse_buf_cmd) == 56, "commands 95-96 as vkmtl_proto.h has them");

@implementation VKMTLComputeCommandEncoder
- (instancetype)initWithCB:(VKMTLCommandBuffer*)cb type:(MTLDispatchType)t {
	self = [super init];
	_cb = [cb retain];
	_dispatchType = t;
	uint32_t c[2] = { (uint32_t)t, 0 };
	_beginAt = [_cb vkCommandsLength];
	[_cb vkEncoderBegins];
	[_cb addCommand:VKMTL_C_CS_BEGIN data:c size:sizeof(c)];
	return self;
}
- (void)dealloc { free(_uses); [super dealloc]; }
- (void)vkUse:(id)o {
	if (_nuses == _capuses) {
		_capuses = _capuses ? _capuses * 2 : 16;
		_uses = realloc(_uses, _capuses * sizeof(id));
	}
	_uses[_nuses++] = o;
}
// Sparse mapping changes (libsimshim's carrier: vkmtl_sparse_carrier.h, only where mtlvk offered VKMTL_FEATURE_SPARSE):
// the encoder ends on the wire, each op goes as VKMTL_C_SPARSE_TEXTURE / _BUFFER, and the encoder begins again. An op
// that cannot be carried fails the command buffer (vkRefuse:), never runs without it.
// NO: the n bytes at p are no carrier.
- (BOOL)vkSparse:(const void*)p length:(NSUInteger)len {
	vkmtl_sparse_carrier c;
	int n = vkmtl_sparse_carrier_read(p, len, &c);
	if (n == -1) return NO;
	if (n < 0) {
		[_cb vkRefuse:"a sparse carrier this metalhostd does not read (its version, count or length: vkmtl_sparse_carrier.h)"];
		return YES;
	}
	[_cb addCommand:VKMTL_C_CS_END data:NULL size:0];
	char why[384];
	for (int k = 0; k < n; k++) {
		if ([self vkSparseOp:&c.op[k] why:why]) continue;
		[_cb vkRefuse:why];
		break;
	}
	uint32_t begin[2] = { (uint32_t)_dispatchType, 0 };
	[_cb addCommand:VKMTL_C_CS_BEGIN data:begin size:sizeof(begin)];
	return YES;
}
// the object of use index i (NONE: nil); NO for an index past what the encoder named
- (BOOL)vkUseAt:(uint32_t)i out:(id*)o {
	*o = nil;
	if (i == VKMTL_SPARSE_CARRIER_NONE) return YES;
	if (i >= _nuses) return NO;
	*o = _uses[i];
	return YES;
}
// An MTL4 map of `pages` pages (of `pageSize`) from heap page `page` on: within the heap, over none of its placed
// resources; the heap's pool (0: refused, *why says so)
- (uint64_t)vkPlacementPool:(VKMTLHeap*)h page:(uint64_t)page pages:(uint64_t)pages pageSize:(uint32_t)pageSize
	what:(const char*)what why:(char*)why {
	if (![(id)h isKindOfClass:[VKMTLHeap class]] || h->_desc.type != MTLHeapTypePlacement) {
		snprintf(why, 384, "an MTL4 sparse %s mapping onto a heap that is not an MTLHeapTypePlacement heap", what);
		return 0;
	}
	uint64_t size = h->_desc.size;
	if (page == ~0ull || !pageSize || page > size / pageSize || pages > size / pageSize - page) {
		snprintf(why, 384, "an MTL4 sparse %s mapping of %llu pages of %u KiB from heap page %llu: past the end of its %llu-byte heap",
			what, pages, pageSize / 1024, page, size);
		return 0;
	}
	uint64_t lo = page * pageSize, hi = (page + pages) * pageSize, rlo = 0, rhi = 0;
	uint64_t res = vkmtl_place_overlap(h->_key, lo, hi, &rlo, &rhi);
	if (res) {
		snprintf(why, 384, "an MTL4 sparse %s mapping of heap bytes [%llu, %llu) over resource %llu the heap placed at [%llu, %llu)",
			what, lo, hi, res, rlo, rhi);
		return 0;
	}
	uint64_t pool = [h vkPlacementPool];
	if (!pool) snprintf(why, 384, "an MTL4 sparse %s mapping onto placement heap %llu: mtlvk made no pool for it", what, h->_key);
	return pool;
}
- (BOOL)vkSparseOp:(const vkmtl_sparse_carrier_op*)o why:(char*)why {
	id target, source, heap;
	if (![self vkUseAt:o->target out:&target] || ![self vkUseAt:o->source out:&source] || ![self vkUseAt:o->heap out:&heap]) {
		snprintf(why, 384, "a sparse mapping op naming an object the encoder did not use (use indices %u, %u, %u of %u)",
			o->target, o->source, o->heap, _nuses);
		return NO;
	}
	if (o->mode > MTLSparseTextureMappingModeUnmap) { snprintf(why, 384, "sparse mapping mode %u", o->mode); return NO; }
	BOOL map = o->mode == MTLSparseTextureMappingModeMap;
	switch (o->kind) {
	case VKMTL_SPARSE_OP_TEXTURE_UPDATE:
	case VKMTL_SPARSE_OP_TEXTURE_INDIRECT: {
		VKMTLTexture* t = target;
		if (![(id)t isKindOfClass:[VKMTLTexture class]] || !t->_sparsePage) {
			snprintf(why, 384, "a sparse texture mapping of %s", t ? "a texture that is not sparse" : "no texture");
			return NO;
		}
		BOOL indirect = o->kind == VKMTL_SPARSE_OP_TEXTURE_INDIRECT;
		if (indirect && ![source isKindOfClass:[VKMTLBuffer class]]) {
			snprintf(why, 384, "an indirect sparse texture mapping with no indirect buffer");
			return NO;
		}
		vk_sparse_tex_cmd c = { indirect ? 4 : 1, o->mode, t->_vkid, 0, indirect ? vid(source) : 0, o->level, o->slice, 0, 0,
			{ o->region[0], o->region[1], o->region[2], o->region[3], o->region[4], o->region[5] }, { 0, 0, 0 }, ~0ull,
			indirect ? o->indirectOffset : 0 };
		if (map && heap) {
			// MTL4: the placement heap's pages from o->page on (in the texture's page size)
			if (indirect) { snprintf(why, 384, "an indirect sparse texture mapping onto a placement heap"); return NO; }
			uint64_t pages = vkmtl_sparse_op_pages(o, t->_firstTail, t->_tailBytes, t->_sparsePage);
			if (!(c.pool = [self vkPlacementPool:heap page:o->page pages:pages pageSize:t->_sparsePage what:"texture" why:why])) return NO;
			c.page = o->page;
		} else if (map) {
			// Metal 3: the texture's own sparse heap hands out free pages (libsimshim refuses this of its placement
			// sparse textures, which live in a one-page carrier heap)
			if (o->page != ~0ull) { snprintf(why, 384, "a Metal 3 sparse texture mapping naming a heap page"); return NO; }
			c.pool = t->_sparsePool;
		}
		[_cb keep:t]; [_cb keep:source]; [_cb keep:heap];
		[_cb addCommand:VKMTL_C_SPARSE_TEXTURE data:&c size:sizeof(c)];
		return YES;
	}
	case VKMTL_SPARSE_OP_TEXTURE_COPY:
	case VKMTL_SPARSE_OP_TEXTURE_MOVE: {
		VKMTLTexture *t = target, *src = source;
		if (![(id)t isKindOfClass:[VKMTLTexture class]] || !t->_sparsePage || ![(id)src isKindOfClass:[VKMTLTexture class]] ||
			!src->_sparsePage) {
			snprintf(why, 384, "a sparse texture mapping %s between textures that are not both sparse",
				o->kind == VKMTL_SPARSE_OP_TEXTURE_COPY ? "copy" : "move");
			return NO;
		}
		vk_sparse_tex_cmd c = { o->kind == VKMTL_SPARSE_OP_TEXTURE_COPY ? 2 : 3, 0, t->_vkid, 0, src->_vkid, o->level, o->slice,
			o->srcLevel, o->srcSlice, { o->region[0], o->region[1], o->region[2], o->region[3], o->region[4], o->region[5] },
			{ o->origin[0], o->origin[1], o->origin[2] }, ~0ull, 0 };
		[_cb keep:t]; [_cb keep:src];
		[_cb addCommand:VKMTL_C_SPARSE_TEXTURE data:&c size:sizeof(c)];
		return YES;
	}
	case VKMTL_SPARSE_OP_BUFFER_UPDATE: {
		VKMTLBuffer* b = target;
		if (![(id)b isKindOfClass:[VKMTLBuffer class]] || !b->_sparsePage) {
			snprintf(why, 384, "a sparse buffer mapping of %s", b ? "a buffer that is not sparse" : "no buffer");
			return NO;
		}
		vk_sparse_buf_cmd c = { 1, o->mode, b->_vkid, 0, 0, o->region[0], o->region[1], 0 };
		if (map) {
			if (!heap) { snprintf(why, 384, "an MTL4 sparse buffer map with no heap"); return NO; }
			uint64_t pages = vkmtl_sparse_op_pages(o, 0, 0, b->_sparsePage);
			if (!(c.pool = [self vkPlacementPool:heap page:o->page pages:pages pageSize:b->_sparsePage what:"buffer" why:why])) return NO;
			c.offset = o->page;
		}
		[_cb keep:b]; [_cb keep:heap];
		[_cb addCommand:VKMTL_C_SPARSE_BUFFER data:&c size:sizeof(c)];
		return YES;
	}
	case VKMTL_SPARSE_OP_BUFFER_COPY: {
		VKMTLBuffer *b = target, *src = source;
		if (![(id)b isKindOfClass:[VKMTLBuffer class]] || !b->_sparsePage || ![(id)src isKindOfClass:[VKMTLBuffer class]] ||
			!src->_sparsePage) {
			snprintf(why, 384, "a sparse buffer mapping copy between buffers that are not both sparse");
			return NO;
		}
		vk_sparse_buf_cmd c = { 2, 0, b->_vkid, 0, src->_vkid, o->region[0], o->region[1], o->origin[0] };
		[_cb keep:b]; [_cb keep:src];
		[_cb addCommand:VKMTL_C_SPARSE_BUFFER data:&c size:sizeof(c)];
		return YES;
	}
	case VKMTL_SPARSE_OP_REFUSED:
		snprintf(why, 384, "a sparse mapping change libsimshim refused (the app's stderr says why)");
		return NO;
	default:
		snprintf(why, 384, "sparse carrier op kind %u", o->kind);
		return NO;
	}
}
- (MTLDispatchType)dispatchType { return _dispatchType; }
- (void)setAccelerationStructure:(id<MTLAccelerationStructure>)a atBufferIndex:(NSUInteger)i {
	uint64_t c[] = { vid(a), i };
	[_cb keep:a];
	[_cb addCommand:VKMTL_C_CS_AS data:c size:12];
}
- (void)setIntersectionFunctionTable:(id<MTLIntersectionFunctionTable>)t atBufferIndex:(NSUInteger)i {
	uint64_t c[] = { vid(t), i };
	[_cb keep:t];
	[_cb addCommand:VKMTL_C_CS_IFT data:c size:12];
}
- (void)endEncoding { [_cb addCommand:VKMTL_C_CS_END data:NULL size:0]; [_cb vkEncoderEnds]; }
- (void)setComputePipelineState:(id<MTLComputePipelineState>)p {
	uint64_t c = vid(p);
	[_cb keep:p];
	[_cb addCommand:VKMTL_C_CS_PIPELINE data:&c size:8];
}
- (void)setBuffer:(id<MTLBuffer>)b offset:(NSUInteger)o atIndex:(NSUInteger)i {
	// libsimshim's setBytes of a sparse carrier: MetalSerializer copies the bytes into its staging buffer and binds that
	if (i == VKMTL_SPARSE_CARRIER_INDEX && g_vk_sparse && [(id)b isKindOfClass:[VKMTLBuffer class]]) {
		VKMTLBuffer* vb = (VKMTLBuffer*)b;
		if (vb->_contents && o < vb->_length && [self vkSparse:(char*)vb->_contents + o length:vb->_length - o]) return;
	}
	uint64_t t;
	if (vk_vft_bind_staged(b, o, 0, _cb, &t)) {  // x86Sim link: setVisibleFunctionTable:atBufferIndex:, staged
		uint64_t c[2] = { t, (uint32_t)i };
		[_cb addCommand:VKMTL_C_CS_VFT data:c size:12];
		return;
	}
	NSUInteger s;
	if (vk_carried_stride(&o, &s)) {  // VKMTL_CARRY_STRIDE
		[self setBuffer:b offset:o attributeStride:s atIndex:i];
		return;
	}
	uint64_t c[3] = { vid(b), o, (uint32_t)i };
	[_cb keep:b];
	[_cb addCommand:VKMTL_C_CS_BUFFER data:c size:sizeof(c)];
}
- (void)setBuffers:(const id<MTLBuffer> __unsafe_unretained*)bs offsets:(const NSUInteger*)os withRange:(NSRange)r {
	for (NSUInteger k = 0; k < r.length; k++) [self setBuffer:bs[k] offset:os ? os[k] : 0 atIndex:r.location + k];
}
// the stride is what a layout of MTLBufferLayoutStrideDynamic fetches at: it travels with the bind
- (void)setBuffer:(id<MTLBuffer>)b offset:(NSUInteger)o attributeStride:(NSUInteger)s atIndex:(NSUInteger)i {
	struct { uint64_t b, o, s; uint32_t i, pad; } c = { vid(b), o, s, (uint32_t)i, 0 };
	[_cb keep:b];
	[_cb addCommand:VKMTL_C_CS_BUFFER_STRIDE data:&c size:sizeof(c)];
}
- (void)setBuffers:(const id<MTLBuffer> __unsafe_unretained*)bs offsets:(const NSUInteger*)os attributeStrides:(const NSUInteger*)ss withRange:(NSRange)r {
	for (NSUInteger k = 0; k < r.length; k++)
		[self setBuffer:bs[k] offset:os ? os[k] : 0 attributeStride:ss ? ss[k] : 0 atIndex:r.location + k];
}
- (void)setBufferOffset:(NSUInteger)o attributeStride:(NSUInteger)s atIndex:(NSUInteger)i {
	struct { uint64_t o, s; uint32_t i, pad; } c = { o, s, (uint32_t)i, 0 };
	[_cb addCommand:VKMTL_C_CS_BUFFER_OFFSET_STRIDE data:&c size:sizeof(c)];
}
- (void)setBytes:(const void*)p length:(NSUInteger)n attributeStride:(NSUInteger)s atIndex:(NSUInteger)i {
	wbuf b = { 0 };
	wb_u64(&b, s); wb_u32(&b, (uint32_t)i); wb_u32(&b, (uint32_t)n); wb_put(&b, p, n);
	[_cb addCommand:VKMTL_C_CS_BYTES_STRIDE data:b.p size:(uint32_t)b.n];
	free(b.p);
}
- (void)setBufferOffset:(NSUInteger)o atIndex:(NSUInteger)i {
	NSUInteger s;
	if (vk_carried_stride(&o, &s)) {  // VKMTL_CARRY_STRIDE
		[self setBufferOffset:o attributeStride:s atIndex:i];
		return;
	}
	uint64_t c[2] = { o, (uint32_t)i };
	[_cb addCommand:VKMTL_C_CS_BUFFER_OFFSET data:c size:sizeof(c)];
}
- (void)setBytes:(const void*)p length:(NSUInteger)n atIndex:(NSUInteger)i {
	if (i == VKMTL_SPARSE_CARRIER_INDEX && g_vk_sparse && [self vkSparse:p length:n]) return;
	uint64_t t;
	if (vk_vft_bind(p, n, 0, _cb, &t)) {  // x86Sim link: setVisibleFunctionTable:atBufferIndex: (simshim_link.m)
		uint64_t c[2] = { t, (uint32_t)i };
		[_cb addCommand:VKMTL_C_CS_VFT data:c size:12];
		return;
	}
	wbuf b = { 0 };
	wb_u32(&b, (uint32_t)i); wb_u32(&b, (uint32_t)n); wb_put(&b, p, n);
	[_cb addCommand:VKMTL_C_CS_BYTES data:b.p size:(uint32_t)b.n];
	free(b.p);
}
- (void)setTexture:(id<MTLTexture>)t atIndex:(NSUInteger)i {
	uint64_t c[2] = { vid(t), (uint32_t)i };
	[_cb keep:t];
	[_cb addCommand:VKMTL_C_CS_TEXTURE data:c size:sizeof(c)];
}
- (void)setTextures:(const id<MTLTexture> __unsafe_unretained*)ts withRange:(NSRange)r {
	for (NSUInteger k = 0; k < r.length; k++) [self setTexture:ts[k] atIndex:r.location + k];
}
- (void)vkSampler:(id<MTLSamplerState>)s index:(NSUInteger)i lod:(BOOL)lod min:(float)mn max:(float)mx {
	struct { uint64_t s; uint32_t index, hasLod; float mn, mx; } c = { vid(s), (uint32_t)i, lod, mn, mx };
	[_cb keep:s];
	[_cb addCommand:VKMTL_C_CS_SAMPLER data:&c size:sizeof(c)];
}
- (void)setSamplerState:(id<MTLSamplerState>)s atIndex:(NSUInteger)i { [self vkSampler:s index:i lod:NO min:0 max:0]; }
- (void)setSamplerState:(id<MTLSamplerState>)s lodMinClamp:(float)mn lodMaxClamp:(float)mx atIndex:(NSUInteger)i {
	[self vkSampler:s index:i lod:YES min:mn max:mx];
}
- (void)setSamplerStates:(const id<MTLSamplerState> __unsafe_unretained*)ss withRange:(NSRange)r {
	for (NSUInteger k = 0; k < r.length; k++) [self setSamplerState:ss[k] atIndex:r.location + k];
}
- (void)setSamplerStates:(const id<MTLSamplerState> __unsafe_unretained*)ss lodMinClamps:(const float*)mn lodMaxClamps:(const float*)mx withRange:(NSRange)r {
	for (NSUInteger k = 0; k < r.length; k++) [self setSamplerState:ss[k] lodMinClamp:mn[k] lodMaxClamp:mx[k] atIndex:r.location + k];
}
// x86Sim: an app's setImageblockWidth:height:, which the simulator's serializer drops, comes as
// setThreadgroupMemoryLength:atIndex: at index 31 with a tagged length (vkmtl_ibcarry.h): taken as the size, never
// forwarded as a length. An app's own call at index 31 (simshim cleared any tag) goes on as one, which mtlvk refuses
// by name as Metal's validation refuses the index.
- (void)setThreadgroupMemoryLength:(NSUInteger)n atIndex:(NSUInteger)i {
	uint32_t w, h;
	if (vkmtl_ib_decode(i, n, &w, &h)) {
		[self setImageblockWidth:w height:h];
		return;
	}
	if (i == VKMTL_IB_INDEX)
		VKLOG("setThreadgroupMemoryLength:%lu atIndex:%lu: an index Metal does not take (mtlvk refuses the command buffer)",
			(unsigned long)n, (unsigned long)i);
	uint32_t c[2] = { (uint32_t)n, (uint32_t)i };
	[_cb addCommand:VKMTL_C_CS_TGMEM data:c size:sizeof(c)];
}
// x86Sim: the region a [[stage_in]] kernel's thread-position fetch is offset by and clamped to
- (void)setStageInRegion:(MTLRegion)r {
	uint64_t c[6] = { r.origin.x, r.origin.y, r.origin.z, r.size.width, r.size.height, r.size.depth };
	[_cb addCommand:VKMTL_C_CS_STAGE_IN_REGION data:c size:sizeof(c)];
}
// the six words stay in the buffer for the GPU to read at each later dispatch (MTLStageInRegionIndirectArguments)
- (void)setStageInRegionWithIndirectBuffer:(id<MTLBuffer>)b indirectBufferOffset:(NSUInteger)o {
	uint64_t c[2] = { vid(b), o };
	[_cb keep:b];
	[_cb addCommand:VKMTL_C_CS_STAGE_IN_REGION_INDIRECT data:c size:sizeof(c)];
}
- (void)vkDispatch:(uint32_t)kind grid:(MTLSize)g group:(MTLSize)t {
	struct { uint32_t kind, pad; uint64_t g[3], t[3]; } c = { kind, 0, { g.width, g.height, g.depth }, { t.width, t.height, t.depth } };
	[_cb addCommand:VKMTL_C_CS_DISPATCH data:&c size:sizeof(c)];
}
- (void)dispatchThreads:(MTLSize)g threadsPerThreadgroup:(MTLSize)t { [self vkDispatch:0 grid:g group:t]; }
- (void)dispatchThreadgroups:(MTLSize)g threadsPerThreadgroup:(MTLSize)t { [self vkDispatch:1 grid:g group:t]; }
// the threadgroup counts stay in the buffer for mtlvk to read (MetalCoverage compute/indirect_dispatch: unimplemented,
// it ran no thread)
- (void)dispatchThreadgroupsWithIndirectBuffer:(id<MTLBuffer>)ib indirectBufferOffset:(NSUInteger)io threadsPerThreadgroup:(MTLSize)t {
	struct { uint64_t ib, io, t[3]; } c = { vid(ib), io, { t.width, t.height, t.depth } };
	[_cb keep:ib];
	[_cb addCommand:VKMTL_C_CS_DISPATCH_INDIRECT data:&c size:sizeof(c)];
}
- (void)memoryBarrierWithScope:(MTLBarrierScope)s {
	if ([self vkQueueBarrierHalf:s]) return;
	if ((s & 0xff00u) == VKMTL_CARRY_SCOPE_TAG) {
		// the client's dispatch type (VKMTL_CARRY_DISPATCH_TYPE): the deserializer opened this encoder serial
		MTLDispatchType t = (MTLDispatchType)(s & 0xffu);
		if (t != MTLDispatchTypeSerial && t != MTLDispatchTypeConcurrent) {
			VKLOG("compute encoder: carried dispatch type %lu is none of Metal's: kept %lu", (unsigned long)t,
			      (unsigned long)_dispatchType);
			return;
		}
		uint32_t v = (uint32_t)t;
		[_cb vkPatchCommandsAt:_beginAt + 8 data:&v size:4];  // past the command's {u32 kind, u32 size}
		_dispatchType = t;
		return;
	}
	uint64_t c = s;
	[_cb addCommand:VKMTL_C_CS_BARRIER data:&c size:8];
}
- (void)memoryBarrierWithResources:(const id<MTLResource> __unsafe_unretained*)r count:(NSUInteger)n {
	(void)r; (void)n;
	[self memoryBarrierWithScope:MTLBarrierScopeBuffers | MTLBarrierScopeTextures];
}
- (void)useResource:(id<MTLResource>)r usage:(MTLResourceUsage)u {
	[self vkUse:r];   // (nil too: a carrier counts each object named)
	if (!r) return;
	if (vk_is_icb(r)) { [_cb keep:r]; return; }  // mtlvk's commands name what an executed ICB uses
	struct { uint64_t id; uint32_t usage, isTex; } c = { vid(r), (uint32_t)u, [(id)r isKindOfClass:[VKMTLTexture class]] };
	[_cb keep:r];
	[_cb addCommand:VKMTL_C_CS_USE data:&c size:sizeof(c)];
}
- (void)useResource:(id<MTLResource>)r usage:(MTLResourceUsage)u stages:(MTLRenderStages)s { (void)s; [self useResource:r usage:u]; }
- (void)useResources:(const id<MTLResource> __unsafe_unretained*)rs count:(NSUInteger)n usage:(MTLResourceUsage)u {
	for (NSUInteger k = 0; k < n; k++) [self useResource:rs[k] usage:u];
}
// the command buffer keeps the heap: at commit its resources go to mtlvk as reached (VKMTL_C_TOUCH)
- (void)useHeap:(id<MTLHeap>)h { [self vkUse:h]; [_cb useHeap:h]; }
- (void)useHeaps:(const id<MTLHeap> __unsafe_unretained*)h count:(NSUInteger)n {
	for (NSUInteger k = 0; k < n; k++) [self useHeap:h[k]];
}
// the imageblock size of later dispatches: Apple-compiled imageblock kernels take up to 32 on a side
- (void)setImageblockWidth:(NSUInteger)w height:(NSUInteger)h {
	uint32_t c[2] = { (uint32_t)MIN(w, (NSUInteger)UINT32_MAX), (uint32_t)MIN(h, (NSUInteger)UINT32_MAX) };
	[_cb addCommand:VKMTL_C_CS_IMAGEBLOCK data:c size:sizeof(c)];
}
@end

// ---------------------------------------------------------------------------------------------------------
// Stage 5: render pipeline states, depth-stencil states, render encoders

@interface VKMTLRenderPipelineState : VKMTLObject {
@public
	BOOL _icb;   // made with supportIndirectCommandBuffers
	uint64_t _icbRid;   // as VKMTLComputePipelineState's
	NSArray* _table;      // x86Sim link: what its fragment visible function tables hold
	uint64_t _linkToken;  // libsimshim's name for it (0: none)
	BOOL _tile;           // a tile render pipeline (TILE_RPS_NEW): it runs dispatchThreadsPerTile: only
	BOOL _tileMatches;    // its threadgroupSizeMatchesTileSize
	uint32_t _tileSample, _tileSamples;  // its imageblockSampleLength and rasterSampleCount
}
@end
@implementation VKMTLRenderPipelineState
- (id<MTLDevice>)device { return (id<MTLDevice>)g_device; }
- (MTLResourceID)gpuResourceID { MTLResourceID r; r._impl = _vkid; return r; }
- (NSUInteger)maxTotalThreadsPerThreadgroup { return 0; }
- (BOOL)threadgroupSizeMatchesTileSize { return _tileMatches; }
- (NSUInteger)imageblockSampleLength { return _tileSample; }
- (BOOL)supportIndirectCommandBuffers { return _icb; }
- (MTLShaderValidation)shaderValidation { return MTLShaderValidationDefault; }
- (uint64_t)uniqueIdentifier { return _vkid; }
// the tile state's sample length times the width, the height and the raster sample count (simshim_tile.m's rule)
- (NSUInteger)imageblockMemoryLengthForDimensions:(MTLSize)d { return (NSUInteger)_tileSample * d.width * d.height * _tileSamples; }
- (void)dealloc { vk_link_forget(_linkToken, self); vk_send(VKMTL_OBJ_DEL, &_vkid, 8); [_table release]; [super dealloc]; }
@end

// x86Sim link: visible function tables. MTLSimDevice makes none, so libsimshim keeps them and binds one as setBytes of
// a record (simshim_link.m lk_bind), which MetalSerializer copies into its staging buffer and binds as that buffer
// (vk_vft_bind_staged, from setBuffer / setFragmentBuffer; a setBytes that arrives as bytes is taken too): {u64 magic
// "x86svft1", u64 table token, u64 pipeline token, u32 stage (0 compute, 1 fragment), u32 count, u64 version, count x
// i32 entry (an index into the pipeline state's _table; -1: nil)}. The first bind makes mtlvk's table (VFT_NEW,
// VFT_NEW_RENDER), a bind of another version sets its entries (VFT_SET), and the bind is C_CS_VFT / C_RE_VFT: a table
// holds the functions it held at its bind. YES with *out the table to bind; on a record it refuses, an id mtlvk never
// made (the command buffer fails). NO: not a record.
#define VK_VFT_MAGIC 0x3174667673363878ull
typedef struct {
	uint64_t magic, table, pipeline;
	uint32_t stage, count;
	uint64_t version;
} vk_vft_hdr;
static BOOL vk_vft_bind(const void* p, NSUInteger n, uint32_t stage, VKMTLCommandBuffer* cb, uint64_t* out) {
	vk_vft_hdr h;
	if (!p || n < sizeof(h)) return NO;
	memcpy(&h, p, sizeof(h));
	if (h.magic != VK_VFT_MAGIC) return NO;
	*out = vk_new_id();  // (the refusal's)
	const char* why = NULL;
	id pso = nil;
	Class want = stage ? [VKMTLRenderPipelineState class] : [VKMTLComputePipelineState class];
	if (n != sizeof(h) + 4 * (NSUInteger)h.count) why = "a malformed table record";
	else if (h.stage != stage) why = h.stage ? "a fragment table bound to a compute encoder" : "a compute table bound to a fragment stage";
	else if (!(pso = vk_link_state(h.pipeline))) why = "its pipeline state is gone";
	else if (![pso isKindOfClass:want]) why = "its pipeline state is not of its stage";
	// Only of a `pso` that is right: read of a nil one, it ended metalhostd, and the compiler took the read for proof that `pso`
	// is never nil and left out the checks above.
	NSArray* table = why ? nil : stage ? ((VKMTLRenderPipelineState*)pso)->_table : ((VKMTLComputePipelineState*)pso)->_table;
	uint64_t* ids = why ? NULL : calloc(h.count ? h.count : 1, 8);
	for (uint32_t i = 0; !why && i < h.count; i++) {
		int32_t e;
		memcpy(&e, (const char*)p + sizeof(h) + 4 * i, 4);
		if (e < -1 || (e >= 0 && (NSUInteger)e >= table.count)) why = "an entry its pipeline state does not link";
		else ids[i] = e < 0 ? 0 : vid(table[(NSUInteger)e]);
	}
	pthread_mutex_lock(&g_link_lock);
	if (!g_vfts) g_vfts = [[NSMutableDictionary alloc] init];
	NSMutableData* known = why ? nil : g_vfts[@(h.table)];
	vk_vft v = { 0 };
	if (known) memcpy(&v, known.bytes, sizeof(v));
	pthread_mutex_unlock(&g_link_lock);
	if (known && (v.pipeline != h.pipeline || v.stage != stage || v.count != h.count)) why = "a table record that changed its pipeline state";
	uint64_t made = 0;  // a table this bind made
	if (!why && !known) {
		// a new table: mtlvk's of `count` null entries
		uint64_t vkid = vk_new_id();
		wbuf b = { 0 };
		wb_u64(&b, vkid); wb_u64(&b, vid(pso));
		if (stage) wb_u32(&b, 1);
		wb_u32(&b, h.count);
		uint32_t rn = 0;
		int32_t* r = vk_call(stage ? VKMTL_VFT_NEW_RENDER : VKMTL_VFT_NEW, b.p, (uint32_t)b.n, &rn);
		free(b.p);
		if (!r || rn < 4 || r[0] != 0) why = "mtlvk made no table for it (see mtlvk's log)";
		else made = vkid;
		free(r);
		v = (vk_vft){ vkid, h.pipeline, h.version + 1, stage, h.count };  // (a version it has not: the entries go)
	}
	if (!why && v.version != h.version) {
		wbuf b = { 0 };
		wb_u64(&b, v.vkid); wb_u32(&b, 0); wb_u32(&b, h.count);
		for (uint32_t i = 0; i < h.count; i++) wb_u64(&b, ids[i]);
		uint32_t rn = 0;
		int32_t* r = vk_call(VKMTL_VFT_SET, b.p, (uint32_t)b.n, &rn);
		free(b.p);
		if (!r || rn < 4 || r[0] != 0) why = "mtlvk set none of its functions (see mtlvk's log)";
		free(r);
		v.version = h.version;
	}
	if (!why) {
		pthread_mutex_lock(&g_link_lock);
		if (vk_link_state_live(h.pipeline, pso)) g_vfts[@(h.table)] = [NSMutableData dataWithBytes:&v length:sizeof(v)];
		pthread_mutex_unlock(&g_link_lock);
		[cb keep:pso];
		*out = v.vkid;
	} else {
		VKLOG("REFUSED visible function table %#llx: %s", (unsigned long long)h.table, why);
		if (made) vk_send(VKMTL_OBJ_DEL, &made, 8);
	}
	free(ids);
	[pso release];
	return YES;
}
// A buffer bind of `b` at `o` that is MetalSerializer's staged copy of a table record: vk_vft_bind of the record, as
// far as the buffer holds it (vk_vft_bind refuses one it cuts short). NO: the bytes there are no record.
static BOOL vk_vft_bind_staged(id b, NSUInteger o, uint32_t stage, VKMTLCommandBuffer* cb, uint64_t* out) {
	if (![b isKindOfClass:[VKMTLBuffer class]]) return NO;
	VKMTLBuffer* vb = (VKMTLBuffer*)b;
	vk_vft_hdr h;
	if (!vb->_contents || o > vb->_length || vb->_length - o < sizeof(h)) return NO;
	const char* p = (const char*)vb->_contents + o;
	memcpy(&h, p, sizeof(h));
	if (h.magic != VK_VFT_MAGIC) return NO;
	uint64_t want = sizeof(h) + 4 * (uint64_t)h.count;
	return vk_vft_bind(p, want <= vb->_length - o ? (NSUInteger)want : vb->_length - o, stage, cb, out);
}

@interface VKMTLDepthStencilState : VKMTLObject
@end
@implementation VKMTLDepthStencilState
- (id<MTLDevice>)device { return (id<MTLDevice>)g_device; }
- (MTLResourceID)gpuResourceID { MTLResourceID r; r._impl = _vkid; return r; }
- (void)dealloc { vk_send(VKMTL_OBJ_DEL, &_vkid, 8); [super dealloc]; }
@end

// The encoder records into its own list; endEncoding sends the pass (with the store actions known by then), the
// list, and RE_END to the command buffer.
// ---------------------------------------------------------------------------------------------------------
// x86Sim modern-raster: rasterization rate maps (VKMTL_RRM_NEW, VKMTL_C_RE_RATE_MAP; mtlvk conn/raster.rs).
// One layer of equal zones per axis whose physical sizes are whole pixels; mtlvk refuses anything else (nil map).
// The zones' screen -> physical mapping is affine per zone; the map answers it here from the zone table.
// Not carried: copyParameterDataToBuffer (Apple's rasterization_rate_map_data layout is private; shaders that read
// it through rasterization_rate_map_decoder are refused at the copy, loudly).

@interface VKMTLRasterizationRateMap : VKMTLObject {
@public
	id<MTLDevice> _device;
	MTLSize _screen, _physical;
	uint32_t _nx, _ny;
	float* _rx;
	float* _ry;
}
@end

@implementation VKMTLRasterizationRateMap
- (void)dealloc { if (_vkid) vk_send(VKMTL_OBJ_DEL, &_vkid, 8); free(_rx); free(_ry); [super dealloc]; }
- (id<MTLDevice>)device { return _device; }
- (MTLSize)screenSize { return _screen; }
- (MTLSize)physicalGranularity { return MTLSizeMake(1, 1, 1); }
- (NSUInteger)layerCount { return 1; }
- (MTLSize)physicalSizeForLayer:(NSUInteger)layer { return layer == 0 ? _physical : MTLSizeMake(0, 0, 0); }
- (MTLSizeAndAlign)parameterBufferSizeAndAlign { MTLSizeAndAlign s = { 0, 16 }; return s; }
- (void)copyParameterDataToBuffer:(id<MTLBuffer>)b offset:(NSUInteger)o {
	(void)b; (void)o;
	VKLOG("REFUSED: rasterization rate map parameter data (Apple's rasterization_rate_map_data layout is not carried)");
}
static double vk_rrm_axis(const float* r, uint32_t n, NSUInteger screen, double v, BOOL toPhysical) {
	double w = (double)screen / n, p0 = 0;
	for (uint32_t i = 0; i < n; i++) {
		double s0 = i * w, pw = w * r[i];
		if (toPhysical ? (v < s0 + w || i + 1 == n) : (v < p0 + pw || i + 1 == n))
			return toPhysical ? p0 + (v - s0) * r[i] : s0 + (v - p0) / r[i];
		p0 += pw;
	}
	return v;
}
- (MTLCoordinate2D)mapScreenToPhysicalCoordinates:(MTLCoordinate2D)c forLayer:(NSUInteger)layer {
	(void)layer;
	MTLCoordinate2D o = { (float)vk_rrm_axis(_rx, _nx, _screen.width, c.x, YES), (float)vk_rrm_axis(_ry, _ny, _screen.height, c.y, YES) };
	return o;
}
- (MTLCoordinate2D)mapPhysicalToScreenCoordinates:(MTLCoordinate2D)c forLayer:(NSUInteger)layer {
	(void)layer;
	MTLCoordinate2D o = { (float)vk_rrm_axis(_rx, _nx, _screen.width, c.x, NO), (float)vk_rrm_axis(_ry, _ny, _screen.height, c.y, NO) };
	return o;
}
@end

static id vk_rate_map_new(id<MTLDevice> dev, MTLRasterizationRateMapDescriptor* d) {
	if (!d || d.layerCount != 1) { VKLOG("REFUSED: rasterization rate map with %lu layers (one only)", (unsigned long)(d ? d.layerCount : 0)); return nil; }
	MTLRasterizationRateLayerDescriptor* l = [d layerAtIndex:0];
	MTLSize n = l.sampleCount;
	if (!l || !n.width || !n.height || n.width > 1024 || n.height > 1024) { VKLOG("REFUSED: rasterization rate map layer"); return nil; }
	VKMTLRasterizationRateMap* m = [[VKMTLRasterizationRateMap alloc] init];
	m->_vkid = vk_new_id();
	m->_device = dev;
	m.label = d.label;
	m->_screen = d.screenSize;
	m->_nx = (uint32_t)n.width; m->_ny = (uint32_t)n.height;
	m->_rx = malloc(sizeof(float) * n.width); m->_ry = malloc(sizeof(float) * n.height);
	memcpy(m->_rx, l.horizontalSampleStorage, sizeof(float) * n.width);
	memcpy(m->_ry, l.verticalSampleStorage, sizeof(float) * n.height);
	wbuf w = { 0 };
	uint64_t head[3] = { m->_vkid, d.screenSize.width, d.screenSize.height };
	uint32_t counts[4] = { 1, 0, m->_nx, m->_ny };
	wb_put(&w, head, sizeof(head)); wb_put(&w, counts, sizeof(counts));
	wb_put(&w, m->_rx, sizeof(float) * n.width); wb_put(&w, m->_ry, sizeof(float) * n.height);
	uint32_t rn = 0;
	uint8_t* r = vk_call(VKMTL_RRM_NEW, w.p, (uint32_t)w.n, &rn);
	free(w.p);
	int32_t status = -1;
	if (r && rn >= 4) memcpy(&status, r, 4);
	if (status != 0 || rn < 24) {
		if (r && rn > 12) VKLOG("REFUSED: %.*s", (int)(rn - 12), (char*)r + 12);
		free(r);
		m->_vkid = 0;
		[m release];
		return nil;
	}
	uint64_t ps[2];
	memcpy(ps, r + 8, 16);
	free(r);
	m->_physical = MTLSizeMake(ps[0], ps[1], 1);
	return m;
}

@interface VKMTLRenderCommandEncoder : VKMTLEncoder {
@public
	vkmtl_pass _pass;
	uint64_t _tileWidth, _tileHeight, _imageblockSampleLength, _threadgroupMemoryLength;
	struct xt_pass _asked;        // what XT_PASS named, for a plain mtlvk: put into the pass at its first tile dispatch
	BOOL _tileMemory;             // it set a length of threadgroup memory of the pass's tiles
	wbuf _rc;
	MTLVertexAmplificationViewMapping _ampMap[2];  // carried view mappings (VKMTL_CARRY_FENCE_AMPMAP), until their count
	uint32_t _ampCount;  // the count last sent to mtlvk (0: none, one view)
	uint32_t _rcount;
	BOOL _ended;
	id<MTLBuffer> _vis;           // Platforms 2: the pass's visibilityResultBuffer
	uint32_t _visType;            // its visibilityResultType
	BOOL _visSent;                // a VKMTL_C_RE_VISIBILITY is among the pass's commands
	BOOL _goesOn;                 // not the first encoder of its parallel encoder (VKMTL_CARRY_FENCE_PARALLEL)
	NSMutableIndexSet* _visOffsets;  // offsets a draw's visibility query writes (an mtlvk that does not count)
	VKMTLRenderPipelineState* _bound;  // the last setRenderPipelineState:'s (kept by the command buffer), or nil
}
@end
@interface VKMTLRenderCommandEncoder (Refuse)
- (void)vkRefuse:(const char*)text;
@end

@implementation VKMTLRenderCommandEncoder
static void vk_att(vkmtl_attachment* a, MTLRenderPassAttachmentDescriptor* d, VKMTLCommandBuffer* cb) {
	a->texture = vid(d.texture);
	if (d.texture) [cb keep:d.texture];
	a->level = (uint32_t)d.level; a->slice = (uint32_t)d.slice; a->depthPlane = (uint32_t)d.depthPlane;
	a->loadAction = (uint32_t)d.loadAction; a->storeAction = (uint32_t)d.storeAction;
	a->resolveTexture = vid(d.resolveTexture);
	if (d.resolveTexture) [cb keep:d.resolveTexture];
	a->resolveLevel = (uint32_t)d.resolveLevel; a->resolveSlice = (uint32_t)d.resolveSlice;
}
- (instancetype)initWithPass:(MTLRenderPassDescriptor*)p cb:(VKMTLCommandBuffer*)cb {
	self = [super init];
	_cb = [cb retain];
	[_cb vkEncoderBegins];
	memset(&_pass, 0, sizeof(_pass));
	for (int i = 0; i < VKMTL_MAX_COLOR; i++) {
		MTLRenderPassColorAttachmentDescriptor* c = p.colorAttachments[i];
		if (!c.texture) continue;
		vk_att(&_pass.color[i], c, cb);
		MTLClearColor cc = c.clearColor;
		_pass.color[i].clear[0] = cc.red; _pass.color[i].clear[1] = cc.green; _pass.color[i].clear[2] = cc.blue; _pass.color[i].clear[3] = cc.alpha;
	}
	// MSAA depth resolve (Apple3, Mac2): the filters Apple's serializer carries; mtlvk resolves by them
	if (p.depthAttachment.texture) {
		vk_att(&_pass.depth, p.depthAttachment, cb);
		_pass.depth.clear[0] = p.depthAttachment.clearDepth;
		_pass.depth.resolveFilter = (uint32_t)p.depthAttachment.depthResolveFilter;
	}
	if (p.stencilAttachment.texture) {
		vk_att(&_pass.stencil, p.stencilAttachment, cb);
		_pass.stencil.clear[1] = p.stencilAttachment.clearStencil;
		_pass.stencil.resolveFilter = (uint32_t)p.stencilAttachment.stencilResolveFilter;
	}
	_pass.renderTargetWidth = p.renderTargetWidth; _pass.renderTargetHeight = p.renderTargetHeight;
	_pass.renderTargetArrayLength = p.renderTargetArrayLength; _pass.defaultRasterSampleCount = p.defaultRasterSampleCount;
	_tileWidth = p.tileWidth;
	_tileHeight = p.tileHeight;
	_imageblockSampleLength = p.imageblockSampleLength;
	_threadgroupMemoryLength = p.threadgroupMemoryLength;
	_vis = [p.visibilityResultBuffer retain];
	if (_vis && [p respondsToSelector:@selector(visibilityResultType)]) _visType = (uint32_t)p.visibilityResultType;
	// x86Sim modern-raster: the pass's rate map goes first (mtlvk replays each draw per zone)
	if ([(id)p.rasterizationRateMap isKindOfClass:[VKMTLRasterizationRateMap class]]) {
		uint64_t rm = vid((id)p.rasterizationRateMap);
		[cb keep:(id)p.rasterizationRateMap];
		[self cmd:VKMTL_C_RE_RATE_MAP data:&rm size:sizeof(rm)];
	} else if (p.rasterizationRateMap) {
		VKLOG("REFUSED: render pass rate map %s (not ours)", object_getClassName((id)p.rasterizationRateMap));
	}
	return self;
}
- (void)dealloc { free(_rc.p); [_vis release]; [_visOffsets release]; [super dealloc]; }
- (void)cmd:(uint32_t)kind data:(const void*)d size:(uint32_t)n {
	wb_u32(&_rc, kind); wb_u32(&_rc, n); wb_put(&_rc, d, n);
	_rcount++;
}
// the pass's list, which endEncoding sends after the pass
- (void)vkEncode:(uint32_t)kind data:(const void*)d size:(uint32_t)n { [self cmd:kind data:d size:n]; }
// The client's render carriers (VKMTL_CARRY_FENCE_*): the fence update of a queue barrier, a memory barrier, a vertex
// amplification count or a parallel encoder's later encoder, which Apple's deserializer would drop; every other fence
// update is ordered already (encoders are, Platforms 2)
- (void)updateFence:(id<MTLFence>)f afterStages:(MTLRenderStages)s {
	(void)f;
	uint32_t v = (uint32_t)s;
	if (s >> 32) return;
	if ((v & VKMTL_CARRY_FENCE_MASK) == VKMTL_CARRY_FENCE_QBAR)
		[self barrierAfterQueueStages:vkmtl_qbar_unpack(v & VKMTL_CARRY_QBAR_STAGES)
		                 beforeStages:vkmtl_qbar_unpack(v >> 10 & VKMTL_CARRY_QBAR_STAGES)];
	else if ((v & VKMTL_CARRY_FENCE_MASK) == VKMTL_CARRY_FENCE_RBAR)
		[self memoryBarrierWithScope:(MTLBarrierScope)(v >> 10 & 7) afterStages:(MTLRenderStages)(v & 0x1f)
		                beforeStages:(MTLRenderStages)(v >> 5 & 0x1f)];
	else if ((v & VKMTL_CARRY_FENCE_MASK) == VKMTL_CARRY_FENCE_AMPMAP)
		_ampMap[v >> 17 & 1] = (MTLVertexAmplificationViewMapping){ v >> 12 & 0x1f, v & 0xfff };
	else if ((v & VKMTL_CARRY_FENCE_MASK) == VKMTL_CARRY_FENCE_AMPLIFY)
		[self setVertexAmplificationCount:v & 0xff viewMappings:v & 0x100 ? _ampMap : NULL];
	else if (v == VKMTL_CARRY_FENCE_PARALLEL && !_goesOn) {
		_goesOn = YES;
		[_cb vkEncoderGoesOn];
	}
}
- (void)endEncoding {
	if (_ended) return;
	_ended = YES;
	// unknown store actions (the app never set them): store; a multisample attachment with a resolve texture resolves
	vkmtl_attachment* all[VKMTL_MAX_COLOR + 2];
	for (int i = 0; i < VKMTL_MAX_COLOR; i++) all[i] = &_pass.color[i];
	all[VKMTL_MAX_COLOR] = &_pass.depth; all[VKMTL_MAX_COLOR + 1] = &_pass.stencil;
	for (int i = 0; i < VKMTL_MAX_COLOR + 2; i++)
		if (all[i]->storeAction == MTLStoreActionUnknown) all[i]->storeAction = all[i]->resolveTexture ? MTLStoreActionMultisampleResolve : MTLStoreActionStore;
	// one pass's results add up over the encoders of a parallel encoder: the first of them that sets a mode begins them
	if (!_goesOn) _cb->_visBegun = NO;
	if (_visSent) {
		struct { uint64_t buffer; uint32_t type, goesOn; } vc = { vid(_vis), _visType, _cb->_visBegun };
		_cb->_visBegun = YES;
		[_cb keep:_vis];
		[_cb addCommand:VKMTL_C_VISIBILITY_BUFFER data:&vc size:sizeof(vc)];
	}
	// for the encoders of the pass that come after this one (setThreadgroupMemoryLength:offset:atIndex:)
	if (!_goesOn) _cb->_tileMemory = NO;
	if (_tileMemory) _cb->_tileMemory = YES;
	if (_tileWidth || _tileHeight || _imageblockSampleLength || _threadgroupMemoryLength) {
		vkmtl_tile_pass tile = { _pass, _tileWidth, _tileHeight, _imageblockSampleLength, _threadgroupMemoryLength };
		[_cb addCommand:VKMTL_C_RENDER_PASS_TILE data:&tile size:sizeof(tile)];
	} else {
		[_cb addCommand:VKMTL_C_RENDER_PASS data:&_pass size:sizeof(_pass)];
	}
	[_cb appendCommands:_rc.p size:_rc.n count:_rcount];
	[_cb addCommand:VKMTL_C_RE_END data:NULL size:0];
	[_cb vkEncoderEnds];
	// Platforms 2: an mtlvk that does not count (no VKMTL_FEATURE_VISIBILITY) leaves the buffer as it was, and
	// RealityKit's occlusion culling read those stale results and dropped whole meshes at random each frame (visionOS's
	// room flickered: no walls in one frame, no furniture in the next). There every queried draw answers "visible",
	// written as the command buffer completes, which culls nothing.
	if (_vis && _visOffsets.count) {
		id<MTLBuffer> vb = [_vis retain];
		NSIndexSet* offs = [_visOffsets copy];
		[(id<MTLCommandBuffer>)_cb addCompletedHandler:^(id<MTLCommandBuffer> c) {
			(void)c;
			uint8_t* base = (uint8_t*)[vb contents];
			NSUInteger len = [vb length];
			if (base)
				[offs enumerateIndexesUsingBlock:^(NSUInteger o, BOOL* stop) {
					(void)stop;
					if (o + 8 <= len) { uint64_t v = 0x10000; memcpy(base + o, &v, 8); }
				}];
			[vb release];
			[offs release];
		}];
	}
}
- (void)setColorStoreAction:(MTLStoreAction)a atIndex:(NSUInteger)i { if (i < VKMTL_MAX_COLOR) _pass.color[i].storeAction = (uint32_t)a; }
- (void)setDepthStoreAction:(MTLStoreAction)a { _pass.depth.storeAction = (uint32_t)a; }
- (void)setStencilStoreAction:(MTLStoreAction)a { _pass.stencil.storeAction = (uint32_t)a; }
- (void)setColorStoreActionOptions:(MTLStoreActionOptions)o atIndex:(NSUInteger)i { (void)o; (void)i; }
- (void)setDepthStoreActionOptions:(MTLStoreActionOptions)o { (void)o; }
- (void)setStencilStoreActionOptions:(MTLStoreActionOptions)o { (void)o; }

- (void)setRenderPipelineState:(id<MTLRenderPipelineState>)p {
	uint64_t c = vid(p);
	[_cb keep:p];
	_bound = [(id)p isKindOfClass:[VKMTLRenderPipelineState class]] ? (VKMTLRenderPipelineState*)p : nil;
	[self cmd:VKMTL_C_RE_PIPELINE data:&c size:8];
}
- (void)vkBuffer:(id<MTLBuffer>)b offset:(NSUInteger)o stage:(uint32_t)st index:(NSUInteger)i {
	NSUInteger s;
	if (vk_carried_stride(&o, &s)) {  // VKMTL_CARRY_STRIDE: the client tags vertex binds only
		if (st == 0) {
			[self setVertexBuffer:b offset:o attributeStride:s atIndex:i];
			return;
		}
		VKLOG("render stage %u buffer %lu: a carried attribute stride outside the vertex stage: bound without it", st,
		      (unsigned long)i);
	}
	struct { uint64_t b, o; uint32_t st, i; } c = { vid(b), o, st, (uint32_t)i };
	[_cb keep:b];
	[self cmd:VKMTL_C_RE_BUFFER data:&c size:sizeof(c)];
}
- (void)vkBufferOffset:(NSUInteger)o stage:(uint32_t)st index:(NSUInteger)i {
	NSUInteger s;
	if (vk_carried_stride(&o, &s)) {  // VKMTL_CARRY_STRIDE
		if (st == 0) {
			[self setVertexBufferOffset:o attributeStride:s atIndex:i];
			return;
		}
		VKLOG("render stage %u buffer offset %lu: a carried attribute stride outside the vertex stage: set without it",
		      st, (unsigned long)i);
	}
	struct { uint64_t o; uint32_t st, i; } c = { o, st, (uint32_t)i };
	[self cmd:VKMTL_C_RE_BUFFER_OFFSET data:&c size:sizeof(c)];
}
- (void)vkBytes:(const void*)p length:(NSUInteger)n stage:(uint32_t)st index:(NSUInteger)i {
	wbuf b = { 0 };
	wb_u32(&b, st); wb_u32(&b, (uint32_t)i); wb_u32(&b, (uint32_t)n); wb_u32(&b, 0); wb_put(&b, p, n);
	[self cmd:VKMTL_C_RE_BYTES data:b.p size:(uint32_t)b.n];
	free(b.p);
}
- (void)vkTexture:(id<MTLTexture>)t stage:(uint32_t)st index:(NSUInteger)i {
	struct { uint64_t t; uint32_t st, i; } c = { vid(t), st, (uint32_t)i };
	[_cb keep:t];
	[self cmd:VKMTL_C_RE_TEXTURE data:&c size:sizeof(c)];
}
- (void)vkSampler:(id<MTLSamplerState>)s stage:(uint32_t)st index:(NSUInteger)i lod:(BOOL)lod min:(float)mn max:(float)mx {
	struct { uint64_t s; uint32_t st, i, lod; float mn, mx; uint32_t pad; } c = { vid(s), st, (uint32_t)i, lod, mn, mx, 0 };
	[_cb keep:s];
	[self cmd:VKMTL_C_RE_SAMPLER data:&c size:sizeof(c)];
}
// vertex stage
- (void)setVertexBuffer:(id<MTLBuffer>)b offset:(NSUInteger)o atIndex:(NSUInteger)i { [self vkBuffer:b offset:o stage:0 index:i]; }
- (void)setVertexBuffer:(id<MTLBuffer>)b offset:(NSUInteger)o attributeStride:(NSUInteger)s atIndex:(NSUInteger)i {
	struct { uint64_t b, o, s; uint32_t i, pad; } c = { vid(b), o, s, (uint32_t)i, 0 };
	[_cb keep:b];
	[self cmd:VKMTL_C_RE_BUFFER_STRIDE data:&c size:sizeof(c)];
}
- (void)setVertexBuffers:(const id<MTLBuffer> __unsafe_unretained*)bs offsets:(const NSUInteger*)os withRange:(NSRange)r {
	for (NSUInteger k = 0; k < r.length; k++) [self vkBuffer:bs[k] offset:os ? os[k] : 0 stage:0 index:r.location + k];
}
- (void)setVertexBufferOffset:(NSUInteger)o atIndex:(NSUInteger)i { [self vkBufferOffset:o stage:0 index:i]; }
- (void)setVertexBufferOffset:(NSUInteger)o attributeStride:(NSUInteger)s atIndex:(NSUInteger)i {
	struct { uint64_t o, s; uint32_t i, pad; } c = { o, s, (uint32_t)i, 0 };
	[self cmd:VKMTL_C_RE_BUFFER_OFFSET_STRIDE data:&c size:sizeof(c)];
}
- (void)setVertexBytes:(const void*)p length:(NSUInteger)n atIndex:(NSUInteger)i { [self vkBytes:p length:n stage:0 index:i]; }
- (void)setVertexBytes:(const void*)p length:(NSUInteger)n attributeStride:(NSUInteger)s atIndex:(NSUInteger)i {
	wbuf b = { 0 };
	wb_u64(&b, s); wb_u32(&b, (uint32_t)i); wb_u32(&b, (uint32_t)n); wb_put(&b, p, n);
	[self cmd:VKMTL_C_RE_BYTES_STRIDE data:b.p size:(uint32_t)b.n];
	free(b.p);
}
- (void)setVertexTexture:(id<MTLTexture>)t atIndex:(NSUInteger)i { [self vkTexture:t stage:0 index:i]; }
- (void)setVertexTextures:(const id<MTLTexture> __unsafe_unretained*)ts withRange:(NSRange)r {
	for (NSUInteger k = 0; k < r.length; k++) [self vkTexture:ts[k] stage:0 index:r.location + k];
}
- (void)setVertexSamplerState:(id<MTLSamplerState>)s atIndex:(NSUInteger)i { [self vkSampler:s stage:0 index:i lod:NO min:0 max:0]; }
- (void)setVertexSamplerState:(id<MTLSamplerState>)s lodMinClamp:(float)mn lodMaxClamp:(float)mx atIndex:(NSUInteger)i {
	[self vkSampler:s stage:0 index:i lod:YES min:mn max:mx];
}
- (void)setVertexSamplerStates:(const id<MTLSamplerState> __unsafe_unretained*)ss withRange:(NSRange)r {
	for (NSUInteger k = 0; k < r.length; k++) [self vkSampler:ss[k] stage:0 index:r.location + k lod:NO min:0 max:0];
}
- (void)setVertexSamplerStates:(const id<MTLSamplerState> __unsafe_unretained*)ss lodMinClamps:(const float*)mn lodMaxClamps:(const float*)mx withRange:(NSRange)r {
	for (NSUInteger k = 0; k < r.length; k++) [self vkSampler:ss[k] stage:0 index:r.location + k lod:YES min:mn[k] max:mx[k]];
}
// fragment stage
- (void)setFragmentBuffer:(id<MTLBuffer>)b offset:(NSUInteger)o atIndex:(NSUInteger)i {
	uint64_t t;
	if (vk_vft_bind_staged(b, o, 1, _cb, &t)) {  // x86Sim link: setFragmentVisibleFunctionTable:atBufferIndex:, staged
		struct { uint64_t t; uint32_t st, i; } c = { t, 1, (uint32_t)i };
		[self cmd:VKMTL_C_RE_VFT data:&c size:sizeof(c)];
		return;
	}
	[self vkBuffer:b offset:o stage:1 index:i];
}
- (void)setFragmentBuffers:(const id<MTLBuffer> __unsafe_unretained*)bs offsets:(const NSUInteger*)os withRange:(NSRange)r {
	for (NSUInteger k = 0; k < r.length; k++) [self setFragmentBuffer:bs[k] offset:os ? os[k] : 0 atIndex:r.location + k];
}
- (void)setFragmentBufferOffset:(NSUInteger)o atIndex:(NSUInteger)i { [self vkBufferOffset:o stage:1 index:i]; }
- (void)setFragmentBytes:(const void*)p length:(NSUInteger)n atIndex:(NSUInteger)i {
	uint64_t t;
	if (vk_vft_bind(p, n, 1, _cb, &t)) {  // x86Sim link: setFragmentVisibleFunctionTable:atBufferIndex: (simshim_link.m)
		struct { uint64_t t; uint32_t st, i; } c = { t, 1, (uint32_t)i };
		[self cmd:VKMTL_C_RE_VFT data:&c size:sizeof(c)];
		return;
	}
	[self vkBytes:p length:n stage:1 index:i];
}
- (void)setFragmentTexture:(id<MTLTexture>)t atIndex:(NSUInteger)i { [self vkTexture:t stage:1 index:i]; }
- (void)setFragmentTextures:(const id<MTLTexture> __unsafe_unretained*)ts withRange:(NSRange)r {
	for (NSUInteger k = 0; k < r.length; k++) [self vkTexture:ts[k] stage:1 index:r.location + k];
}
- (void)setFragmentSamplerState:(id<MTLSamplerState>)s atIndex:(NSUInteger)i { [self vkSampler:s stage:1 index:i lod:NO min:0 max:0]; }
- (void)setFragmentSamplerState:(id<MTLSamplerState>)s lodMinClamp:(float)mn lodMaxClamp:(float)mx atIndex:(NSUInteger)i {
	[self vkSampler:s stage:1 index:i lod:YES min:mn max:mx];
}
- (void)setFragmentSamplerStates:(const id<MTLSamplerState> __unsafe_unretained*)ss withRange:(NSRange)r {
	for (NSUInteger k = 0; k < r.length; k++) [self vkSampler:ss[k] stage:1 index:r.location + k lod:NO min:0 max:0];
}
- (void)setFragmentSamplerStates:(const id<MTLSamplerState> __unsafe_unretained*)ss lodMinClamps:(const float*)mn lodMaxClamps:(const float*)mx withRange:(NSRange)r {
	for (NSUInteger k = 0; k < r.length; k++) [self vkSampler:ss[k] stage:1 index:r.location + k lod:YES min:mn[k] max:mx[k]];
}
// fixed-function state
- (void)setViewport:(MTLViewport)v {
	double c[6] = { v.originX, v.originY, v.width, v.height, v.znear, v.zfar };
	[self cmd:VKMTL_C_RE_VIEWPORT data:c size:sizeof(c)];
}
// MetalCoverage render/multiple_viewports: only the first was sent, [[viewport_array_index]] > 0 drew nothing
- (void)setViewports:(const MTLViewport*)v count:(NSUInteger)n {
	if (n == 1) { [self setViewport:v[0]]; return; }
	if (!n || n > 16) return;
	struct { uint32_t n, pad; double v[16][6]; } c = { (uint32_t)n, 0 };
	for (NSUInteger k = 0; k < n; k++) {
		double* d = c.v[k];
		d[0] = v[k].originX; d[1] = v[k].originY; d[2] = v[k].width; d[3] = v[k].height; d[4] = v[k].znear; d[5] = v[k].zfar;
	}
	[self cmd:VKMTL_C_RE_VIEWPORTS data:&c size:8 + n * 48];
}
- (void)setScissorRect:(MTLScissorRect)r {
	uint64_t c[4] = { r.x, r.y, r.width, r.height };
	[self cmd:VKMTL_C_RE_SCISSOR data:c size:sizeof(c)];
}
- (void)setScissorRects:(const MTLScissorRect*)r count:(NSUInteger)n {
	if (n == 1) { [self setScissorRect:r[0]]; return; }
	if (!n || n > 16) return;
	struct { uint32_t n, pad; uint64_t r[16][4]; } c = { (uint32_t)n, 0 };
	for (NSUInteger k = 0; k < n; k++) { c.r[k][0] = r[k].x; c.r[k][1] = r[k].y; c.r[k][2] = r[k].width; c.r[k][3] = r[k].height; }
	[self cmd:VKMTL_C_RE_SCISSORS data:&c size:8 + n * 32];
}
- (void)setCullMode:(MTLCullMode)m { uint32_t c[2] = { (uint32_t)m, 0 }; [self cmd:VKMTL_C_RE_CULL data:c size:8]; }
- (void)setFrontFacingWinding:(MTLWinding)w { uint32_t c[2] = { (uint32_t)w, 0 }; [self cmd:VKMTL_C_RE_WINDING data:c size:8]; }
- (void)setTriangleFillMode:(MTLTriangleFillMode)m { uint32_t c[2] = { (uint32_t)m, 0 }; [self cmd:VKMTL_C_RE_FILL data:c size:8]; }
- (void)setDepthClipMode:(MTLDepthClipMode)m { uint32_t c[2] = { (uint32_t)m, 0 }; [self cmd:VKMTL_C_RE_DEPTH_CLIP data:c size:8]; }
// The client's setDepthClipMode: reaches the server as setDepthClipModeSPI: (the render stream's deserializer calls it on
// every pipeline bind); without it the mode was dropped and every primitive was clipped
- (void)setDepthClipModeSPI:(MTLDepthClipMode)m { [self setDepthClipMode:m]; }
- (void)setDepthBias:(float)b slopeScale:(float)s clamp:(float)cl {
	struct { float b, s, cl; uint32_t pad; } c = { b, s, cl, 0 };
	[self cmd:VKMTL_C_RE_DEPTH_BIAS data:&c size:sizeof(c)];
}
- (void)setStencilFrontReferenceValue:(uint32_t)f backReferenceValue:(uint32_t)b {
	uint32_t c[2] = { f, b };
	[self cmd:VKMTL_C_RE_STENCIL_REF data:c size:8];
}
- (void)setStencilReferenceValue:(uint32_t)v { [self setStencilFrontReferenceValue:v backReferenceValue:v]; }
- (void)setBlendColorRed:(float)r green:(float)g blue:(float)b alpha:(float)a {
	float c[4] = { r, g, b, a };
	[self cmd:VKMTL_C_RE_BLEND_COLOR data:c size:sizeof(c)];
}
- (void)setDepthStencilState:(id<MTLDepthStencilState>)d {
	uint64_t c = vid(d);
	[_cb keep:d];
	[self cmd:VKMTL_C_RE_DSS data:&c size:8];
}
- (void)setVisibilityResultMode:(MTLVisibilityResultMode)m offset:(NSUInteger)o {
	if (!_vis) return;
	if (g_vk_visibility) {
		if (m == MTLVisibilityResultModeDisabled && !_visSent) return;
		struct { uint64_t offset; uint32_t mode, pad; } c = { o, (uint32_t)m, 0 };
		[self cmd:VKMTL_C_RE_VISIBILITY data:&c size:sizeof(c)];
		_visSent = YES;
		return;
	}
	if (m == MTLVisibilityResultModeDisabled) return;
	static int once;
	if (!once++) VKLOG("occlusion queries answer visible: this mtlvk does not count them (no VKMTL_FEATURE_VISIBILITY)");
	if (!_visOffsets) _visOffsets = [[NSMutableIndexSet alloc] init];
	[_visOffsets addIndex:o];
}
// x86Sim modern-raster: mtlvk replays each later draw once per view (conn/amplify.rs; it refuses mapping offsets)
- (void)setVertexAmplificationCount:(NSUInteger)n viewMappings:(const MTLVertexAmplificationViewMapping*)v {
	struct { uint32_t count, mappings, map[2][2]; } c;
	memset(&c, 0, sizeof(c));
	if (n > 2) {
		char t[96];
		snprintf(t, sizeof t, "setVertexAmplificationCount:%lu viewMappings: (Apple GPUs amplify at most 2 views)", (unsigned long)n);
		[self vkRefuse:t];
		return;
	}
	// one view, as before: an mtlvk older than this count refuses any in a rate-mapped pass
	if (n == 1 && _ampCount < 2 && (!v || (!v[0].viewportArrayIndexOffset && !v[0].renderTargetArrayIndexOffset))) return;
	_ampCount = (uint32_t)n;
	c.count = (uint32_t)n;
	c.mappings = v ? (uint32_t)n : 0;
	for (NSUInteger i = 0; v && i < n; i++) {
		c.map[i][0] = v[i].viewportArrayIndexOffset;
		c.map[i][1] = v[i].renderTargetArrayIndexOffset;
	}
	[self cmd:VKMTL_C_RE_AMPLIFY data:&c size:8 + 8 * c.mappings];
}
- (void)setTriangleFillMode:(MTLTriangleFillMode)m stages:(NSUInteger)s { (void)s; [self setTriangleFillMode:m]; }
// What draws before it wrote (buffers, textures, attachments: mtlvk takes every scope, and iOS has no
// MTLBarrierScopeRenderTargets) is seen by draws after it: mtlvk ends the rendering,
// records one global barrier and begins it again (on a tiler, a later draw's vertex stage otherwise runs before an
// earlier draw's fragments).
// Apple's deserializer calls none of the three render barriers: libsimshim's carrier fence update does
// (VKMTL_CARRY_RENDER_BARRIER, -updateFence:afterStages: above). Among the pass's commands, between the draws it orders.
- (void)memoryBarrierWithScope:(MTLBarrierScope)s afterStages:(MTLRenderStages)a beforeStages:(MTLRenderStages)b {
	if (!g_vk_re_barrier) {
		static int once;
		if (!once++) VKLOG("render memoryBarrierWithScope: not sent: this mtlvk does not take VKMTL_C_RE_BARRIER");
		return;
	}
	struct { uint64_t scope; uint32_t after, before; } c = { s, (uint32_t)a, (uint32_t)b };
	VKTRACE("render barrier scope %#llx, stages %#x -> %#x", (unsigned long long)s, (unsigned)a, (unsigned)b);
	[self cmd:VKMTL_C_RE_BARRIER data:&c size:sizeof(c)];
}
- (void)textureBarrier {
	[self memoryBarrierWithScope:MTLBarrierScopeTextures afterStages:MTLRenderStageFragment
	                beforeStages:MTLRenderStageFragment];
}
- (void)memoryBarrierWithResources:(const id<MTLResource> __unsafe_unretained*)r count:(NSUInteger)n afterStages:(MTLRenderStages)a beforeStages:(MTLRenderStages)b {
	(void)r; (void)n;
	[self memoryBarrierWithScope:MTLBarrierScopeBuffers | MTLBarrierScopeTextures afterStages:a
	                beforeStages:b];
}
- (void)useResource:(id<MTLResource>)r usage:(MTLResourceUsage)u {
	if (!r) return;
	if (vk_is_icb(r)) { [_cb keep:r]; return; }  // mtlvk's commands name what an executed ICB uses
	struct { uint64_t id; uint32_t usage, isTex; } c = { vid(r), (uint32_t)u, [(id)r isKindOfClass:[VKMTLTexture class]] };
	[_cb keep:r];
	[self cmd:VKMTL_C_RE_USE data:&c size:sizeof(c)];
}
- (void)useResource:(id<MTLResource>)r usage:(MTLResourceUsage)u stages:(MTLRenderStages)s { (void)s; [self useResource:r usage:u]; }
- (void)useResources:(const id<MTLResource> __unsafe_unretained*)rs count:(NSUInteger)n usage:(MTLResourceUsage)u {
	for (NSUInteger k = 0; k < n; k++) [self useResource:rs[k] usage:u];
}
- (void)useResources:(const id<MTLResource> __unsafe_unretained*)rs count:(NSUInteger)n usage:(MTLResourceUsage)u stages:(MTLRenderStages)s {
	(void)s; [self useResources:rs count:n usage:u];
}
// as the compute encoder's
- (void)useHeap:(id<MTLHeap>)h { [_cb useHeap:h]; }
- (void)useHeap:(id<MTLHeap>)h stages:(MTLRenderStages)s { (void)s; [_cb useHeap:h]; }
- (void)useHeaps:(const id<MTLHeap> __unsafe_unretained*)h count:(NSUInteger)n {
	for (NSUInteger k = 0; k < n; k++) [_cb useHeap:h[k]];
}
- (void)useHeaps:(const id<MTLHeap> __unsafe_unretained*)h count:(NSUInteger)n stages:(MTLRenderStages)s {
	(void)s; [self useHeaps:h count:n];
}
// draws
- (void)drawPrimitives:(MTLPrimitiveType)t vertexStart:(NSUInteger)s vertexCount:(NSUInteger)n instanceCount:(NSUInteger)i baseInstance:(NSUInteger)bi {
	uint32_t c[6] = { (uint32_t)t, (uint32_t)s, (uint32_t)n, (uint32_t)i, (uint32_t)bi, 0 };
	[self cmd:VKMTL_C_RE_DRAW data:c size:sizeof(c)];
}
- (void)drawPrimitives:(MTLPrimitiveType)t vertexStart:(NSUInteger)s vertexCount:(NSUInteger)n instanceCount:(NSUInteger)i {
	[self drawPrimitives:t vertexStart:s vertexCount:n instanceCount:i baseInstance:0];
}
- (void)drawPrimitives:(MTLPrimitiveType)t vertexStart:(NSUInteger)s vertexCount:(NSUInteger)n {
	[self drawPrimitives:t vertexStart:s vertexCount:n instanceCount:1 baseInstance:0];
}
- (void)drawIndexedPrimitives:(MTLPrimitiveType)t indexCount:(NSUInteger)n indexType:(MTLIndexType)it indexBuffer:(id<MTLBuffer>)b
	indexBufferOffset:(NSUInteger)o instanceCount:(NSUInteger)i baseVertex:(NSInteger)bv baseInstance:(NSUInteger)bi {
	struct { uint32_t t, n, it, i; uint64_t b, o; int32_t bv; uint32_t bi; } c = { (uint32_t)t, (uint32_t)n, (uint32_t)it, (uint32_t)i, vid(b), o, (int32_t)bv, (uint32_t)bi };
	[_cb keep:b];
	[self cmd:VKMTL_C_RE_DRAW_INDEXED data:&c size:sizeof(c)];
}
- (void)drawIndexedPrimitives:(MTLPrimitiveType)t indexCount:(NSUInteger)n indexType:(MTLIndexType)it indexBuffer:(id<MTLBuffer>)b
	indexBufferOffset:(NSUInteger)o instanceCount:(NSUInteger)i {
	[self drawIndexedPrimitives:t indexCount:n indexType:it indexBuffer:b indexBufferOffset:o instanceCount:i baseVertex:0 baseInstance:0];
}
- (void)drawIndexedPrimitives:(MTLPrimitiveType)t indexCount:(NSUInteger)n indexType:(MTLIndexType)it indexBuffer:(id<MTLBuffer>)b indexBufferOffset:(NSUInteger)o {
	[self drawIndexedPrimitives:t indexCount:n indexType:it indexBuffer:b indexBufferOffset:o instanceCount:1 baseVertex:0 baseInstance:0];
}
// Platforms 1: indirect draws (watchOS face rendering uses both); the arguments stay in the buffer for mtlvk to read
- (void)drawPrimitives:(MTLPrimitiveType)t indirectBuffer:(id<MTLBuffer>)ib indirectBufferOffset:(NSUInteger)io {
	struct { uint32_t t, pad; uint64_t ib, io; } c = { (uint32_t)t, 0, vid(ib), io };
	[_cb keep:ib];
	[self cmd:VKMTL_C_RE_DRAW_INDIRECT data:&c size:sizeof(c)];
}
- (void)drawIndexedPrimitives:(MTLPrimitiveType)t indexType:(MTLIndexType)it indexBuffer:(id<MTLBuffer>)b indexBufferOffset:(NSUInteger)o
	indirectBuffer:(id<MTLBuffer>)ib indirectBufferOffset:(NSUInteger)io {
	struct { uint32_t t, it; uint64_t b, o, ib, io; } c = { (uint32_t)t, (uint32_t)it, vid(b), o, vid(ib), io };
	[_cb keep:b];
	[_cb keep:ib];
	[self cmd:VKMTL_C_RE_DRAW_INDEXED_INDIRECT data:&c size:sizeof(c)];
}
@end

// x86Sim: implicit IOSurface GPU sync (host/iosurfaced: surf_work.h). Every committed command buffer counts once for each
// IOSurface whose texture it uses, until mtlvk reports it done: then a CPU reader in any process sees what the GPU wrote,
// as with Apple's driver. A Lock waits to the end for those that run with no more help from a program (g_runs), and a second
// at most for the others: one enqueued before it is not committed, or an event it waits for has no signal under way.
static surf_work* vk_work(void) {
	static surf_work* work;
	static dispatch_once_t once;
	dispatch_once(&once, ^{
		surf_work* t = surf_work_map(SURF_WORK_PATH);
		if (t && surf_work_begin(t, SURF_WORK_PATH, SURF_WORK_METALHOSTD)) work = t;
		else VKLOG("%s: %s: no implicit IOSurface sync", SURF_WORK_PATH, strerror(errno));
	});
	return work;
}
// g_runs_lock held: every command buffer sent and not done is counted where it belongs now
static void vk_surfaces_move(void) {
	surf_work* work = g_sock >= 0 ? vk_work() : NULL;
	if (work) for (runs_cb* c = g_runs.first; c; c = c->next) {
		VKMTLCommandBuffer* cb = c->of;
		for (uint32_t i = 0; i < cb->_nsurfs; i++) cb->_surfs[i] = surf_work_move(work, cb->_surfs[i], c->runs);
	}
}
// without mtlvk nothing is done any more (this process ends then, unless X86SIM_VKMTL_KEEP_ON_LOSS keeps it): no Lock waits for it
static void vk_surfaces_lost(void) {
	pthread_mutex_lock(&g_runs_lock);
	surf_work* work = vk_work();
	if (work) surf_work_clear(work, SURF_WORK_METALHOSTD);
	pthread_mutex_unlock(&g_runs_lock);
}

@implementation VKMTLCommandBuffer
- (instancetype)initWithQueue:(VKMTLCommandQueue*)q retained:(BOOL)retained {
	self = [super init];
	_vkid = vk_new_id();
	_queue = [q retain];
	_retained = retained;
	_status = MTLCommandBufferStatusNotEnqueued;
	_scheduled = [[NSMutableArray alloc] init];
	_completed = [[NSMutableArray alloc] init];
	_keep = [[NSMutableArray alloc] init];
	pthread_mutex_init(&_lock, NULL);
	pthread_cond_init(&_cond, NULL);
	return self;
}
- (void)dealloc {
	if (_turn.in) [_queue vkRemove:self];   // enqueued and never committed: don't hold up the ones after it
	free(_cmds.p); free(_surfs); free(_refused); free(_encs); free(_runs.points);
	[_queue release]; [_scheduled release]; [_completed release]; [_keep release]; [_error release];
	pthread_mutex_destroy(&_lock); pthread_cond_destroy(&_cond);
	[super dealloc];
}
- (void)keep:(id)o { if (o) [_keep addObject:o]; }
- (void)useHeap:(id<MTLHeap>)h { if ([(id)h isKindOfClass:[VKMTLHeap class]]) [self keep:h]; }
// Something in it cannot be carried: none of its work runs and it completes with an error (never runs without it)
- (void)vkRefuse:(const char*)why { [self vkRefuse:why in:[self vkOpenEncoder]]; }
- (void)vkRefuse:(const char*)why in:(uint32_t)encoder {
	VKLOG("REFUSED: %s (command buffer %llu fails: none of its work runs)", why, _vkid);
	@synchronized (self) {
		if (_refused) return;
		_refused = strdup(why);
		_refusedIn = encoder;
	}
}
// the number of the encoder that takes commands now, or VKMTL_CARRY_NO_ENCODER
- (uint32_t)vkOpenEncoder { return _nencs && _encs[_nencs - 1].end == VK_NO_COMMAND ? _nencs - 1 : VKMTL_CARRY_NO_ENCODER; }
// Which commands are whose: one encoder is open at a time, and its commands follow each other.
- (void)vkEncoderBegins {
	if (!(_nencs & 15)) _encs = realloc(_encs, (_nencs + 16) * sizeof *_encs);
	_encs[_nencs++] = (struct vk_enc){ _count, VK_NO_COMMAND };
}
- (void)vkEncoderEnds { if (_nencs) _encs[_nencs - 1].end = _count; }
- (void)vkEncoderIsNone { if (_nencs) _nencs--; }  // the last one is not the app's
- (void)vkEncoderGoesOn {  // the last one is a part of the one before it
	if (_nencs < 2) return;
	_nencs--;
	_encs[_nencs - 1].end = VK_NO_COMMAND;
}
- (uint32_t)vkEncoderOf:(uint32_t)command {
	for (uint32_t i = 0; command != VK_NO_COMMAND && i < _nencs; i++)
		if (command >= _encs[i].first && command < _encs[i].end) return i;
	return VKMTL_CARRY_NO_ENCODER;
}
// What the command buffer reaches without naming it (vkmtl_reach.h): the slots of the argument buffers it binds (and
// of those they hold) and the resources of the heaps it used. *out malloc'd.
- (size_t)vkReach:(uint64_t**)out {
	uint64_t *bufs = NULL, *heaps = NULL;
	size_t nb = 0, nh = 0, n = 0;
	*out = NULL;
	for (id o in _keep) {
		if ([o isKindOfClass:[VKMTLBuffer class]] && ((VKMTLBuffer*)o)->_hasArgs) {
			bufs = realloc(bufs, (nb + 1) * 8);
			bufs[nb++] = ((VKMTLBuffer*)o)->_vkid;
		} else if ([o isKindOfClass:[VKMTLHeap class]]) {
			heaps = realloc(heaps, (nh + 1) * 8);
			heaps[nh++] = ((VKMTLHeap*)o)->_key;
		}
	}
	if (nb || nh) n = vkr_reach(bufs, nb, heaps, nh, out);
	free(bufs); free(heaps);
	return n;
}
- (void)addCommand:(uint32_t)kind data:(const void*)d size:(uint32_t)n {
	wb_u32(&_cmds, kind); wb_u32(&_cmds, n); wb_put(&_cmds, d, n);
	_count++;
}
- (void)appendCommands:(const void*)d size:(size_t)n count:(uint32_t)count {
	if (n) wb_put(&_cmds, d, n);
	_count += count;
}
// where the next command goes, and a rewrite of bytes of a command already added (before the commit sends them)
- (size_t)vkCommandsLength { return _cmds.n; }
- (void)vkPatchCommandsAt:(size_t)at data:(const void*)d size:(size_t)n {
	if (at <= _cmds.n && n <= _cmds.n - at) memcpy(_cmds.p + at, d, n);
}
- (id<MTLDevice>)device { return (id<MTLDevice>)g_device; }
- (id<MTLCommandQueue>)commandQueue { return (id<MTLCommandQueue>)_queue; }
- (BOOL)retainedReferences { return _retained; }
// the client's own command buffer has the app's errorOptions, and Metal there follows its encoders (docs/METAL.md "What a
// failed command buffer says")
- (MTLCommandBufferErrorOption)errorOptions { return MTLCommandBufferErrorOptionNone; }
- (MTLCommandBufferStatus)status { return _status; }
- (NSError*)error { return _error; }
- (CFTimeInterval)GPUStartTime { return _start; }
- (CFTimeInterval)GPUEndTime { return _end; }
- (CFTimeInterval)kernelStartTime { return _start; }
- (CFTimeInterval)kernelEndTime { return _end; }
- (id<MTLLogContainer>)logs { return nil; }
- (void)pushDebugGroup:(NSString*)s { (void)s; }
- (void)popDebugGroup {}
- (id<MTLAccelerationStructureCommandEncoder>)accelerationStructureCommandEncoder {
	if (!g_vk_as) return nil;
	VKMTLAccelerationStructureCommandEncoder* e = [[VKMTLAccelerationStructureCommandEncoder alloc] init];
	e->_cb = [self retain];
	[self vkEncoderBegins];
	[self addCommand:VKMTL_C_AS_BEGIN data:NULL size:0];
	return [(id<MTLAccelerationStructureCommandEncoder>)e autorelease];
}
- (id<MTLAccelerationStructureCommandEncoder>)accelerationStructureCommandEncoderWithDescriptor:(MTLAccelerationStructurePassDescriptor*)d {
	(void)d; return [self accelerationStructureCommandEncoder];
}
- (id<MTLBlitCommandEncoder>)blitCommandEncoder {
	VKMTLBlitCommandEncoder* e = [[VKMTLBlitCommandEncoder alloc] init];
	e->_cb = [self retain];
	e->_firstAt = _count;
	[self vkEncoderBegins];
	return [(id<MTLBlitCommandEncoder>)e autorelease];
}
- (id<MTLBlitCommandEncoder>)blitCommandEncoderWithDescriptor:(MTLBlitPassDescriptor*)d { (void)d; return [self blitCommandEncoder]; }
- (id<MTLRenderCommandEncoder>)renderCommandEncoderWithDescriptor:(MTLRenderPassDescriptor*)d {
	return [(id<MTLRenderCommandEncoder>)[[VKMTLRenderCommandEncoder alloc] initWithPass:d cb:self] autorelease];
}
- (id<MTLComputeCommandEncoder>)computeCommandEncoderWithDispatchType:(MTLDispatchType)t {
	return [(id<MTLComputeCommandEncoder>)[[VKMTLComputeCommandEncoder alloc] initWithCB:self type:t] autorelease];
}
- (id<MTLComputeCommandEncoder>)computeCommandEncoder { return [self computeCommandEncoderWithDispatchType:MTLDispatchTypeSerial]; }
- (id<MTLComputeCommandEncoder>)computeCommandEncoderWithDescriptor:(MTLComputePassDescriptor*)d {
	return [self computeCommandEncoderWithDispatchType:d ? d.dispatchType : MTLDispatchTypeSerial];
}
// (an event that is not ours is not counted: mtlvk fails the command buffer)
- (void)vkPoint:(id)e value:(uint64_t)v signal:(BOOL)signal {
	if (![e isKindOfClass:[VKMTLSharedEvent class]]) return;
	_runs.points = realloc(_runs.points, (_runs.n + 1) * sizeof(*_runs.points));
	_runs.points[_runs.n++] = (runs_point){ &((VKMTLSharedEvent*)e)->_runs, v, signal };
	_runs.waits += !signal;
}
- (void)encodeSignalEvent:(id<MTLEvent>)e value:(uint64_t)v {
	// newSharedEventWithMachPort: answers nil for an event whose owner is gone: nobody can hear the signal, and sending it
	// would fail the command buffer, with work that is shown. (A wait on nil does fail it: its value never comes.)
	if (!e) { VKLOG("command buffer %llu: a signal of %llu dropped: its event is nil (unknown, or its owner is gone)", _vkid, v); return; }
	uint64_t c[2] = { vid(e), v };
	[self keep:e];
	[self vkPoint:e value:v signal:YES];
	[self addCommand:VKMTL_C_SIGNAL data:c size:sizeof(c)];
}
- (void)encodeWaitForEvent:(id<MTLEvent>)e value:(uint64_t)v {
	uint64_t c[2] = { vid(e), v };
	[self keep:e];
	[self vkPoint:e value:v signal:NO];
	[self addCommand:VKMTL_C_WAIT data:c size:sizeof(c)];
}
// The selector is not in Apple's headers: that its 32-bit number is ms, like every other timeout of Metal, is an
// assumption (docs/METAL.md). So that a wrong unit never hangs, no such wait lasts longer than 5 minutes, 0 and ~0 (which
// may stand for no limit) included; the first number is logged as it came, and so is every wait that gives up.
#define WAIT_LIMIT_MS (5 * 60 * 1000u)
- (void)encodeWaitForEvent:(id<MTLEvent>)e value:(uint64_t)v timeout:(uint32_t)t {
	static dispatch_once_t once;
	dispatch_once(&once, ^{ VKLOG("encodeWaitForEvent: first timeout %u, taken as ms", t); });
	const uint32_t ms = t && t < WAIT_LIMIT_MS ? t : WAIT_LIMIT_MS;
	uint64_t c[3] = { vid(e), v, ms * 1000000ull };
	[self keep:e];
	[self vkPoint:e value:v signal:NO];
	[self addCommand:VKMTL_C_WAIT data:c size:sizeof(c)];
	if (!_waitms || ms < _waitms) { _waitms = ms; _waitasked = t; }
}
- (void)presentDrawable:(id<MTLDrawable>)d { (void)d; }
- (void)addScheduledHandler:(MTLCommandBufferHandler)b { @synchronized (self) { [_scheduled addObject:[[b copy] autorelease]]; } }
- (void)addCompletedHandler:(MTLCommandBufferHandler)b {
	BOOL now = NO;
	@synchronized (self) {
		if (_status >= MTLCommandBufferStatusCompleted) now = YES;
		else [_completed addObject:[[b copy] autorelease]];
	}
	if (now) b((id<MTLCommandBuffer>)self);
}
- (void)enqueue {
	[_queue vkEnqueue:self];
	if (_status < MTLCommandBufferStatusEnqueued) _status = MTLCommandBufferStatusEnqueued;
}
- (void)commit {
	if (_status >= MTLCommandBufferStatusCommitted) { VKLOG("command buffer committed twice"); return; }
	_status = MTLCommandBufferStatusCommitted;
	pthread_mutex_lock(&g_inflight_lock);
	if (!g_inflight) g_inflight = [[NSMutableDictionary alloc] init];
	g_inflight[@(_vkid)] = self;
	pthread_mutex_unlock(&g_inflight_lock);
	// GitHub #309: the surfaces count from the commit, before "scheduled" goes back to the client and before the
	// command buffer waits its turn in the enqueue order (vkFlush). Counted in vkSend, a Lock could come between: the
	// client had heard "scheduled", or a command buffer enqueued before this one was not committed yet, and the
	// reader got the surface before the GPU wrote it.
	[self vkCountSurfaces];
	// x86Sim: scheduled handlers run before the command buffer goes to mtlvk. Run after it, a fast completion (on the
	// completion queue) could call the completed handlers first: MTLSimImplementation then sent the client "completed"
	// (message 101, the client drops the command buffer's ref) before "scheduled" (100), and the client crashed looking
	// the ref up (SpringBoard SIGSEGV in -[MTLSimDevice commandBufferForReference:]). Metal always
	// reports scheduled before completed.
	NSArray* sched;
	@synchronized (self) {
		if (_status < MTLCommandBufferStatusScheduled) _status = MTLCommandBufferStatusScheduled;
		sched = [_scheduled copy];
		[_scheduled removeAllObjects];
	}
	for (MTLCommandBufferHandler h in sched) h((id<MTLCommandBuffer>)self);
	[sched release];
	// x86Sim: to mtlvk in enqueue order, not commit order. MetalSerializer (MTLSimImplementation's replay) enqueues each
	// command buffer as the app makes / enqueues it and commits it when the app does, from its own threads: two commits
	// could reach us swapped. SceneKit's first frame commits its resource command buffer (the blit filling the private
	// vertex buffer) and then the frame's: run the other way round, the frame drew from an empty buffer (snapshot all 0).
	[_queue vkEnqueue:self];
	pthread_mutex_lock(&_queue->_order.lock);
	_turn.ready = YES;
	pthread_mutex_unlock(&_queue->_order.lock);
	[_queue vkFlush];
	vk_watch_clients();
}
// implicit IOSurface sync: counts once for each IOSurface under a texture this command buffer uses, until
// finishWithStatus (at commit: everything is encoded)
- (void)vkCountSurfaces {
	pthread_mutex_lock(&g_runs_lock);
	surf_work* work = g_sock >= 0 ? vk_work() : NULL;
	if (work) for (id o in _keep) {
		if (![o isKindOfClass:[VKMTLTexture class]]) continue;
		IOSurfaceRef sf = ((VKMTLTexture*)o)->_iosurface;
		if (!sf) continue;
		uint32_t sid = IOSurfaceGetID(sf), i;
		for (i = 0; i < _nsurfs && !surf_work_is(_surfs[i], sid); i++) {}
		if (i < _nsurfs) continue;
		_surfs = realloc(_surfs, (_nsurfs + 1) * sizeof(uint32_t));
		_surfs[_nsurfs++] = surf_work_add(work, SURF_WORK_METALHOSTD, sid);
	}
	pthread_mutex_unlock(&g_runs_lock);
}
// to mtlvk (the queue's _order.lock held: in enqueue order)
- (void)vkSend {
	if (_refused) {
		// never to mtlvk: it completes now, with the error (in its turn: the ones before it went first)
		pthread_mutex_lock(&_lock);
		pthread_cond_broadcast(&_cond);
		pthread_mutex_unlock(&_lock);
		vk_cb_done(_vkid, MTLCommandBufferStatusError, MTLCommandBufferErrorInternal, 0, 0, (vk_failure){ 0, VK_NO_COMMAND, NULL });
		return;
	}
	pthread_mutex_lock(&g_runs_lock);
	_runs.queue = &_queue->_runs; _runs.of = self;
	runs_sent(&g_runs, &_runs);
	vk_surfaces_move();
	pthread_mutex_unlock(&g_runs_lock);
	vk_push_copied();
	// x86Sim: what its shaders reach without a command naming it, last: mtlvk copies the mirrors of all of it (on a
	// device that imports no guest memory) around the whole command buffer
	uint64_t* reach = NULL;
	size_t nreach = g_vk_touch ? [self vkReach:&reach] : 0;
	wbuf b = { 0 };
	wb_u64(&b, _queue->_vkid); wb_u64(&b, _vkid); wb_u32(&b, _count + (nreach != 0)); wb_u32(&b, 0);
	wb_put(&b, _cmds.p, _cmds.n);
	if (nreach) {
		wb_u32(&b, VKMTL_C_TOUCH); wb_u32(&b, (uint32_t)(8 + nreach * 8));
		wb_u32(&b, (uint32_t)nreach); wb_u32(&b, 0);
		wb_put(&b, reach, nreach * 8);
	}
	free(reach);
	VKTRACE("commit cb %llu: %u commands, %zu bytes, %zu reached unnamed", _vkid, _count, _cmds.n, nreach);
	vk_send(VKMTL_CB_COMMIT, b.p, (uint32_t)b.n);
	free(b.p);
	pthread_mutex_lock(&_lock);
	pthread_cond_broadcast(&_cond);
	pthread_mutex_unlock(&_lock);
}
// The error codes a command buffer may fail with on this side of the wire, whoever says it failed (vkSend, mtlvk's
// VKMTL_EV_CB_DONE): this is the only place that makes its NSError. The client puts Metal's own code in the app's error
// (VKMTL_CARRY_FAILURES). MTLSimImplementation takes others for a fault of the simulator and aborts this
// process, and Metal ends for every app: seen with InvalidResource ("encountered GPU execution error 9"). Internal and
// Timeout were seen to reach the app alone. Another code goes here only once a phone has shown that it does as well.
static MTLCommandBufferError vk_cb_error(uint32_t er) {
	switch (er) {
		case MTLCommandBufferErrorInternal:
		case MTLCommandBufferErrorTimeout: return (MTLCommandBufferError)er;
	}
	if (er) VKLOG("command buffer error %u reported as Internal: Apple's code may abort on it", er);
	return MTLCommandBufferErrorInternal;
}
// The time a command buffer that never reached the GPU failed at, in seconds: a device's failed ones have times too, and
// the client knows this one by it, so no two are the same.
static double vk_failed_at(void) {
	static uint64_t last;
	static pthread_mutex_t lock = PTHREAD_MUTEX_INITIALIZER;
	pthread_mutex_lock(&lock);
	uint64_t now = clock_gettime_nsec_np(CLOCK_UPTIME_RAW);
	last = now = now < last + 1000 ? last + 1000 : now;  // 1 us apart: seconds in a double hold that
	pthread_mutex_unlock(&lock);
	return now / 1e9;
}
// Two failed command buffers with the same times would be told the same: the later one's end moves by some ticks
static double vk_failed_apart(double t0, double t1) {
	static vkmtl_failtimes last;
	static pthread_mutex_t lock = PTHREAD_MUTEX_INITIALIZER;
	pthread_mutex_lock(&lock);
	t1 = vkmtl_failtime_apart(&last, vk_tick_rate(), t0, t1);
	pthread_mutex_unlock(&lock);
	return t1;
}
- (void)finishWithStatus:(uint32_t)st error:(uint32_t)er start:(double)t0 end:(double)t1 failure:(vk_failure)f {
	vk_pull_copied();
	NSArray* done;
	@synchronized (self) {
		if (st != MTLCommandBufferStatusCompleted && !(t0 > 0 && t1 >= t0)) t0 = t1 = vk_failed_at();
		if (st != MTLCommandBufferStatusCompleted) t1 = vk_failed_apart(t0, t1);
		_start = t0; _end = t1;
		if (st != MTLCommandBufferStatusCompleted) {
			const char* why = _refused ?: f.why ?: "";
			uint32_t code = f.code ?: er ?: MTLCommandBufferErrorInternal, in = _refused ? _refusedIn : [self vkEncoderOf:f.command];
			NSDictionary* info = _refused ? @{ NSLocalizedDescriptionKey: [NSString stringWithFormat:@"x86Sim: refused: %s", _refused] } : nil;
			_error = [[NSError alloc] initWithDomain:MTLCommandBufferErrorDomain code:vk_cb_error(er) userInfo:info];
			VKLOG("command buffer %llu failed (status %u error %u code %u, encoder %d of %u%s)", _vkid, st, er, code, (int)in, _nencs,
				_cut ? " replayed" : "");
			if (!vkmtl_client_gone(_queue->_order.client)) vk_carry_failure_tell(_queue->_order.client, t0, t1, code, in,
				vkmtl_fault_count(_nencs, _cut), why);
			if (_waitms && er == MTLCommandBufferErrorTimeout) VKLOG("command buffer %llu: a wait for an event gave up "
				"(its shortest limit: %u ms, asked for as %u)", _vkid, _waitms, _waitasked);
		}
		_status = st;
		done = [_completed copy];
		[_completed removeAllObjects];
	}
	// which of its signals came before it failed: what waits for those runs on, and a Lock has to wait for it
	if (st != MTLCommandBufferStatusCompleted && !_refused) for (id o in [NSSet setWithArray:_keep])
		if ([o isKindOfClass:[VKMTLSharedEvent class]]) [o vkRunsValue:[o signaledValue]];
	// the GPU is done with the surfaces: CPU locks may go ahead (before the handlers: they may read them too)
	pthread_mutex_lock(&g_runs_lock);
	surf_work* work = _nsurfs && g_sock >= 0 ? vk_work() : NULL;
	for (uint32_t i = 0; work && i < _nsurfs; i++) surf_work_done(work, SURF_WORK_METALHOSTD, _surfs[i]);
	free(_surfs); _surfs = NULL; _nsurfs = 0;
	if (runs_done(&g_runs, &_runs, st == MTLCommandBufferStatusCompleted)) vk_surfaces_move();
	pthread_mutex_unlock(&g_runs_lock);
	for (MTLCommandBufferHandler h in done) h((id<MTLCommandBuffer>)self);
	[done release];
	[_keep removeAllObjects];
	pthread_mutex_lock(&_lock);
	pthread_cond_broadcast(&_cond);
	pthread_mutex_unlock(&_lock);
	vk_check_all_listeners();
}
- (void)waitUntilScheduled {
	pthread_mutex_lock(&_lock);
	while (_status < MTLCommandBufferStatusScheduled) pthread_cond_wait(&_cond, &_lock);
	pthread_mutex_unlock(&_lock);
}
- (void)waitUntilCompleted {
	pthread_mutex_lock(&_lock);
	while (_status < MTLCommandBufferStatusCompleted && g_sock >= 0) pthread_cond_wait(&_cond, &_lock);
	pthread_mutex_unlock(&_lock);
}
@end

static void vk_cb_done(uint64_t cbid, uint32_t status, uint32_t error, double start, double end, vk_failure f) {
	pthread_mutex_lock(&g_inflight_lock);
	VKMTLCommandBuffer* cb = [g_inflight[@(cbid)] retain];
	[g_inflight removeObjectForKey:@(cbid)];
	pthread_mutex_unlock(&g_inflight_lock);
	if (!cb) { VKLOG("completion for unknown command buffer %llu", cbid); free(f.why); return; }
	VKTRACE("cb %llu done: status %u", cbid, status);
	dispatch_async(g_completion_queue, ^{
		@autoreleasepool { [cb finishWithStatus:status error:error start:start end:end failure:f]; }
		free(f.why);
		[cb release];
	});
}

@implementation VKMTLCommandQueue
- (id<MTLDevice>)device { return (id<MTLDevice>)g_device; }
- (id<MTLCommandBuffer>)commandBuffer {
	return [(id<MTLCommandBuffer>)[[VKMTLCommandBuffer alloc] initWithQueue:self retained:YES] autorelease];
}
- (id<MTLCommandBuffer>)commandBufferWithUnretainedReferences {
	return [(id<MTLCommandBuffer>)[[VKMTLCommandBuffer alloc] initWithQueue:self retained:NO] autorelease];
}
- (id<MTLCommandBuffer>)commandBufferWithDescriptor:(MTLCommandBufferDescriptor*)d {
	return [(id<MTLCommandBuffer>)[[VKMTLCommandBuffer alloc] initWithQueue:self retained:d.retainedReferences] autorelease];
}
- (instancetype)init {
	self = [super init];
	vkmtl_queue_begin(&_order, t_client, self);
	return self;
}
- (void)vkEnqueue:(VKMTLCommandBuffer*)cb {
	pthread_mutex_lock(&_order.lock);
	cb->_turn.of = cb;
	if (vkmtl_turn_take(&_order, &cb->_turn)) VKTRACE("enqueue cb %llu on queue %llu", cb->_vkid, _vkid);
	pthread_mutex_unlock(&_order.lock);
}
- (void)vkRemove:(VKMTLCommandBuffer*)cb {
	pthread_mutex_lock(&_order.lock);
	vkmtl_turn_leave(&_order, &cb->_turn);
	pthread_mutex_unlock(&_order.lock);
	[self vkFlush];
}
// send the committed command buffers at the head of the enqueue order; once the app is gone, end every committed one
- (void)vkFlush {
	pthread_mutex_lock(&_order.lock);
	bool drop;
	for (vkmtl_turn* t; (t = vkmtl_turn_next(&_order, &drop));) {
		VKMTLCommandBuffer* c = t->of;
		if (drop && !c->_refused) {
			c->_refused = strdup("its app is gone");
			c->_refusedIn = VKMTL_CARRY_NO_ENCODER;
		}
		[c vkSend];
	}
	if (_order.first) VKTRACE("queue %llu: cb %llu waits for cb %llu (enqueued before it, not committed)", _vkid,
		((VKMTLCommandBuffer*)_order.last->of)->_vkid, ((VKMTLCommandBuffer*)_order.first->of)->_vkid);
	pthread_mutex_unlock(&_order.lock);
}
- (void)insertDebugCaptureBoundary {}
- (void)setMaxCommandBufferCount:(NSUInteger)n { _max = n; }
- (NSUInteger)maxCommandBufferCount { return _max; }
- (void)dealloc { vkmtl_queue_end(&_order); vk_send(VKMTL_OBJ_DEL, &_vkid, 8); [super dealloc]; }
@end

// The apps (vkmtl_client.h). metalhostd.m says whose events and work a thread is handling, and when an app is gone.
vkmtl_client* VKMTLClientEnter(vkmtl_client* client) {
	vkmtl_client* before = t_client;
	t_client = client;
	return before;
}
static void vk_queue_drop(void* queue) {
	VKMTLCommandQueue* q = queue;
	[q vkFlush];
	if (g_vk_abandon) vk_send(VKMTL_QUEUE_ABANDON, &q->_vkid, 8);
}
void VKMTLClientGone(vkmtl_client* client) {
	if (!client || vkmtl_client_gone(client)) return;
	uint32_t n = 0;
	pthread_mutex_lock(&g_inflight_lock);
	for (NSNumber* k in g_inflight) n += ((VKMTLCommandBuffer*)g_inflight[k])->_queue->_order.client == client;
	pthread_mutex_unlock(&g_inflight_lock);
	if (!vkmtl_client_end(client, vk_queue_drop)) return;
	vk_event_waits_end(client);
	if (n) VKLOG("pid %d is gone with %u command buffers not done: those that are not at the GPU are dropped", client->pid, n);
}
// Should a connection's end not reach us, its app's does: while command buffers are on their way, the processes they are of
// are looked at every 2 s. This never ends work of a process that lives (one that could not be found when it sent its first
// message is not looked at: vkmtl_client.found), nor work at the GPU. It misses an app whose pid is in use again, or that
// nobody has reaped yet, and with more than MOST apps at work at once some of them.
static _Atomic BOOL g_watching;
static void vk_watch_clients(void) {
	if (atomic_load_explicit(&g_watching, memory_order_relaxed) || atomic_exchange(&g_watching, YES)) return;
	dispatch_after(dispatch_time(DISPATCH_TIME_NOW, 2 * NSEC_PER_SEC), dispatch_get_global_queue(0, 0), ^{
		enum { MOST = 64 };
		vkmtl_client* of[MOST];
		int n = 0;
		atomic_store(&g_watching, NO);
		pthread_mutex_lock(&g_inflight_lock);
		const BOOL any = g_inflight.count != 0;
		for (NSNumber* k in g_inflight) {
			vkmtl_client* c = ((VKMTLCommandBuffer*)g_inflight[k])->_queue->_order.client;
			int i = 0;
			while (i < n && of[i] != c) i++;
			if (c && c->found && i == n && n < MOST) of[n++] = vkmtl_client_retain(c);
		}
		pthread_mutex_unlock(&g_inflight_lock);
		for (int i = 0; i < n; i++) {
			if (!vkmtl_client_gone(of[i]) && kill(of[i]->pid, 0) != 0 && errno == ESRCH) {
				VKLOG("pid %d is gone and its connection's end did not come", of[i]->pid);
				VKMTLClientGone(of[i]);
			}
			vkmtl_client_release(of[i]);
		}
		if (any) vk_watch_clients();
	});
}

// ---------------------------------------------------------------------------------------------------------
// Device

// ---------------------------------------------------------------------------------------------------------
// Platforms 2 (visionOS): heaps and argument buffers. RealityKit's compositor (and other visionOS system code) makes
// MTLHeaps and argument encoders from shader reflection; iOS / tvOS / watchOS never did. Without them the device answered
// nil and the client's MTLSimDriver crashed (backboardd, restarted in a loop). VKMTLHeap's
// interface is above VKMTLCommandBuffer's (useHeap: keeps it).

@implementation VKMTLHeap
- (void)dealloc {
	vkr_heap_forget(_key);
	vkmtl_place_forget(_key);
	if (_pool) vk_send(VKMTL_OBJ_DEL, &_vkid, 8);  // the pool ends; mapped tiles keep its memory (vkmtl_proto.h)
	[_desc release];
	[super dealloc];
}
// `bytes`: what r holds of the heap's usedSize (a sparse heap's is its pool's to say: 0)
- (id)vkMade:(id)r bytes:(NSUInteger)bytes {
	if (!r) return nil;
	VKMTLResource* m = r;
	m->_heapKey = _key;
	m->_heapBytes = bytes;
	if (bytes) vk_heap_used(_key, (NSInteger)bytes);
	vkr_heap_add(_key, m->_vkid);
	return r;
}
// a resource placed at `off`: what it holds of the heap's bytes (the sizes the app placed it by, from this device)
- (id)vkPlaced:(id)r offset:(NSUInteger)off size:(NSUInteger)size {
	if (r && _desc.type == MTLHeapTypePlacement) vkmtl_place_add(_key, ((VKMTLResource*)r)->_vkid, off, size);
	return r;
}
// A placement heap's pool (mtlvk's kind 2, pages of 16 KiB; a mapping counts them in the mapped resource's page
// size): made the first time an MTL4 mapping names the heap, before the command buffer with the mapping is sent.
// 0 when mtlvk refuses it.
- (uint64_t)vkPlacementPool {
	@synchronized (self) {
		if (_pool) return _vkid;
		if (_poolRefused) return 0;
		_vkid = vk_new_id();
		struct { uint64_t id, size; uint32_t page, kind; } q = { _vkid, _desc.size, 16384, 2 };
		uint32_t rs = 0;
		int32_t* r = vk_call(VKMTL_SPARSE_POOL_NEW, &q, sizeof(q), &rs);
		if (!r || rs < 8 || r[0] != 0) {
			char why[256];
			VKLOG("REFUSED: the pool of placement heap %llu (%lu bytes): mtlvk: %s", _key, (unsigned long)_desc.size,
				r ? vk_reply_text(r, rs, 8, why, sizeof(why)) : "no reply");
			free(r);
			_vkid = 0;
			_poolRefused = YES;
			return 0;
		}
		free(r);
		_pool = YES;
		VKTRACE("placement heap %llu: pool %llu (%lu bytes)", _key, _vkid, (unsigned long)_desc.size);
		return _vkid;
	}
}
- (id<MTLDevice>)device { return (id<MTLDevice>)g_device; }
- (MTLStorageMode)storageMode { return _desc.storageMode; }
- (MTLCPUCacheMode)cpuCacheMode { return _desc.cpuCacheMode; }
- (MTLHazardTrackingMode)hazardTrackingMode { return _desc.hazardTrackingMode; }
- (MTLResourceOptions)resourceOptions { return _desc.resourceOptions; }
- (MTLHeapType)type { return _desc.type; }
- (NSUInteger)size { return _desc.size; }
// a sparse heap: the bytes of the pages its pool's mappings hold, as of the commands mtlvk has run
- (NSUInteger)usedSize {
	if (!_sparsePage) return vk_heap_used(_key, 0);
	uint32_t rs = 0;
	int32_t* r = vk_call(VKMTL_SPARSE_POOL_USED, &_vkid, 8, &rs);
	uint64_t used = 0;
	if (r && rs >= 16 && r[0] == 0) memcpy(&used, (char*)r + 8, 8);
	else VKLOG("sparse heap %llu: mtlvk answered no usedSize", _vkid);
	free(r);
	return (NSUInteger)used;
}
- (NSUInteger)currentAllocatedSize { return _desc.size; }
- (NSUInteger)maxAvailableSizeWithAlignment:(NSUInteger)a {
	(void)a;
	NSUInteger used = [self usedSize];
	return used < _desc.size ? _desc.size - used : 0;
}
- (MTLPurgeableState)setPurgeableState:(MTLPurgeableState)s {
	if (s == MTLPurgeableStateVolatile || s == MTLPurgeableStateEmpty)
		VK_GAP_ONCE("a heap's setPurgeableState:%lu: nothing is purged, the memory stays taken", (unsigned long)s);
	return MTLPurgeableStateNonVolatile;
}
- (id<MTLBuffer>)newBufferWithLength:(NSUInteger)len options:(MTLResourceOptions)o {
	if (_sparsePage) return [self vkMade:[[VKMTLBuffer alloc] initSparseWithLength:len options:o pageSize:_sparsePage] bytes:0];
	return [self vkMade:[(id<MTLDevice>)g_device newBufferWithLength:len options:o]
		bytes:[(id<MTLDevice>)g_device heapBufferSizeAndAlignWithLength:len options:o].size];
}
- (id<MTLBuffer>)newBufferWithLength:(NSUInteger)len options:(MTLResourceOptions)o offset:(NSUInteger)off {
	id<MTLBuffer> b = [self newBufferWithLength:len options:o];
	return [self vkPlaced:b offset:off size:[(id<MTLDevice>)g_device heapBufferSizeAndAlignWithLength:len options:o].size];
}
- (id<MTLTexture>)newTextureWithDescriptor:(MTLTextureDescriptor*)d {
	if (_sparsePage)
		return [self vkMade:[[VKMTLTexture alloc] initSparseWithDescriptor:d pageSize:_sparsePage pool:_vkid heap:self] bytes:0];
	static int n;
	if (n++ < 200 && d.width >= 1024) VKLOG("heap %p texture %lux%lu f%lu (type %ld heap)", (void*)self, (unsigned long)d.width, (unsigned long)d.height, (unsigned long)d.pixelFormat, (long)_desc.type);
	return [self vkMade:[(id<MTLDevice>)g_device newTextureWithDescriptor:d]
		bytes:[(id<MTLDevice>)g_device heapTextureSizeAndAlignWithDescriptor:d].size];
}
- (id<MTLTexture>)newTextureWithDescriptor:(MTLTextureDescriptor*)d offset:(NSUInteger)off {
	id<MTLTexture> t = [self newTextureWithDescriptor:d];
	static int n;
	if (n++ < 400) VKLOG("heap %p placement texture +%lu %lux%lu f%lu type %lu usage %#lx -> %#llx", (void*)self, (unsigned long)off,
		(unsigned long)d.width, (unsigned long)d.height, (unsigned long)d.pixelFormat, (unsigned long)d.textureType, (unsigned long)d.usage,
		t ? ((VKMTLTexture*)t)->_vkid : 0);
	return [self vkPlaced:t offset:off size:[(id<MTLDevice>)g_device heapTextureSizeAndAlignWithDescriptor:d].size];
}
@end

// Argument buffers are laid out as the shader's struct (air.struct_type_info, which metal2vulkan reads): each member at
// its own offset, a buffer as its 8-byte GPU address, a texture or sampler as its 8-byte resource ID. Metal's own
// MTLEmulationIndirectArgumentBufferLayout groups buffers, then textures, then samplers instead, which is not what
// the translated shaders read.
static NSUInteger vk_data_size(MTLDataType t) {
	switch (t) {
	case MTLDataTypeBool: case MTLDataTypeChar: case MTLDataTypeUChar: return 1;
	case MTLDataTypeBool2: case MTLDataTypeChar2: case MTLDataTypeUChar2: case MTLDataTypeShort: case MTLDataTypeUShort: case MTLDataTypeHalf: return 2;
	case MTLDataTypeBool3: case MTLDataTypeChar3: case MTLDataTypeUChar3: case MTLDataTypeBool4: case MTLDataTypeChar4: case MTLDataTypeUChar4:
	case MTLDataTypeShort2: case MTLDataTypeUShort2: case MTLDataTypeHalf2: case MTLDataTypeFloat: case MTLDataTypeInt: case MTLDataTypeUInt: return 4;
	case MTLDataTypeShort3: case MTLDataTypeUShort3: case MTLDataTypeHalf3: case MTLDataTypeShort4: case MTLDataTypeUShort4: case MTLDataTypeHalf4:
	case MTLDataTypeFloat2: case MTLDataTypeInt2: case MTLDataTypeUInt2: case MTLDataTypeLong: case MTLDataTypeULong: return 8;
	case MTLDataTypeFloat3: case MTLDataTypeInt3: case MTLDataTypeUInt3: case MTLDataTypeFloat4: case MTLDataTypeInt4: case MTLDataTypeUInt4:
	case MTLDataTypeLong2: case MTLDataTypeULong2: case MTLDataTypeFloat2x2: return 16;
	case MTLDataTypeLong3: case MTLDataTypeULong3: case MTLDataTypeLong4: case MTLDataTypeULong4: case MTLDataTypeFloat2x3: case MTLDataTypeFloat2x4: return 32;
	case MTLDataTypeFloat3x3: case MTLDataTypeFloat3x4: return 48;
	case MTLDataTypeFloat4x4: return 64;
	default: return 8;  // pointers, textures, samplers, pipelines, tables: 8-byte handles
	}
}

static NSUInteger vk_struct_size(MTLStructType* st);
static NSUInteger vk_member_size(MTLStructMember* m) {
	MTLArrayType* a = m.arrayType;
	if (a) return a.arrayLength * (a.stride ?: vk_data_size(a.elementType));
	if (m.dataType == MTLDataTypeStruct && m.structType) return vk_struct_size(m.structType);
	return vk_data_size(m.dataType);
}
static NSUInteger vk_struct_size(MTLStructType* st) {
	NSUInteger end = 0;
	for (MTLStructMember* m in st.members) end = MAX(end, m.offset + vk_member_size(m));
	return (end + 7) & ~(NSUInteger)7;
}

// The byte offset of argument [[id(idx)]] in a struct at `base`, or NSNotFound; *member gets the member found.
static NSUInteger vk_arg_offset(MTLStructType* st, NSUInteger idx, NSUInteger base, MTLStructMember** member) {
	for (MTLStructMember* m in st.members) {
		NSUInteger ai = m.argumentIndex;
		MTLArrayType* a = m.arrayType;
		if (a) {
			NSUInteger step = a.argumentIndexStride ?: 1, n = a.arrayLength;
			if (idx >= ai && idx < ai + n * step && (idx - ai) % step == 0) {
				if (member) *member = m;
				return base + m.offset + ((idx - ai) / step) * (a.stride ?: vk_data_size(a.elementType));
			}
			continue;
		}
		if (m.dataType == MTLDataTypeStruct && m.structType) {
			NSUInteger r = vk_arg_offset(m.structType, idx, base + m.offset, member);
			if (r != NSNotFound) return r;
			continue;
		}
		if (ai == idx) {
			if (member) *member = m;
			return base + m.offset;
		}
	}
	return NSNotFound;
}

// `n` bytes at `at` of the struct that starts at `off` of an argument buffer, or NULL where they are not all in it: `off` is
// the app's word.
static uint8_t* vk_arg_place(id<MTLBuffer> b, NSUInteger off, NSUInteger at, NSUInteger n) {
	uint8_t* p = (uint8_t*)[b contents];
	NSUInteger len = [b length];
	return p && off <= len && at <= len - off && n <= len - off - at ? p + off + at : NULL;
}

// Also Metal's own view of a layout (_MTLIndirectArgumentBufferLayout: the bridge runs in its client's process, where
// Metal.framework asks the layout itself); a VKMTLObject, so anything not answered here is logged, not an abort.
@interface VKMTLArgumentLayout : VKMTLObject {
@public
	MTLStructType* _st;
	NSUInteger _length;
}
@end

@implementation VKMTLArgumentLayout
- (instancetype)initWithStructType:(MTLStructType*)st {
	self = [super init];
	_st = [st retain];
	_length = vk_struct_size(st);
	return self;
}
- (void)dealloc { [_st release]; [super dealloc]; }
- (MTLStructType*)structType { return _st; }
- (NSUInteger)encodedLength { return _length; }
- (NSUInteger)stride { return _length; }
- (NSUInteger)alignment { return 8; }
- (id)device { return g_device; }
- (BOOL)bufferLayoutMatchesFrontEndLayout { return YES; }  // the struct's own offsets, as the shaders read them
- (uint32_t)hashValue { return 0; }
- (uint32_t)hashOffset { return 0; }
- (uint32_t)hashMask { return 0; }
- (uint32_t)hashSignature { return 0; }
- (NSUInteger)offsetAt:(NSUInteger)i { NSUInteger o = vk_arg_offset(_st, i, 0, NULL); return o == NSNotFound ? 0 : o; }
- (NSUInteger)constantOffsetAtIndex:(NSUInteger)i { return [self offsetAt:i]; }
- (NSUInteger)offsetForBuffer:(NSUInteger)i { return [self offsetAt:i]; }
- (NSUInteger)offsetForTexture:(NSUInteger)i { return [self offsetAt:i]; }
- (NSUInteger)offsetForSampler:(NSUInteger)i { return [self offsetAt:i]; }
- (NSUInteger)offsetForConstant:(NSUInteger)i { return [self offsetAt:i]; }
// what an argument buffer holds at an index: the 8-byte address / resource ID written there
- (uint64_t)valueAt:(NSUInteger)i in:(id<MTLBuffer>)b offset:(NSUInteger)o {
	NSUInteger at = vk_arg_offset(_st, i, 0, NULL);
	uint8_t* p = at == NSNotFound ? NULL : vk_arg_place(b, o, at, 8);
	uint64_t v = 0;
	if (p) memcpy(&v, p, 8);
	return v;
}
- (uint64_t)virtualAddressForBufferAtIndex:(NSUInteger)i inIndirectArgumentBuffer:(id<MTLBuffer>)b atOffset:(NSUInteger)o { return [self valueAt:i in:b offset:o]; }
- (uint64_t)uniqueIdentifierForTextureAtIndex:(NSUInteger)i inIndirectArgumentBuffer:(id<MTLBuffer>)b atOffset:(NSUInteger)o { return [self valueAt:i in:b offset:o]; }
- (uint64_t)uniqueIdentifierForSamplerAtIndex:(NSUInteger)i inIndirectArgumentBuffer:(id<MTLBuffer>)b atOffset:(NSUInteger)o { return [self valueAt:i in:b offset:o]; }
- (uint64_t)uniqueIdentifierForRenderPipelineAtIndex:(NSUInteger)i inIndirectArgumentBuffer:(id<MTLBuffer>)b atOffset:(NSUInteger)o { return [self valueAt:i in:b offset:o]; }
- (uint64_t)uniqueIdentifierForComputePipelineAtIndex:(NSUInteger)i inIndirectArgumentBuffer:(id<MTLBuffer>)b atOffset:(NSUInteger)o { return [self valueAt:i in:b offset:o]; }
@end

@interface VKMTLArgumentEncoder : VKMTLObject {
@public
	VKMTLArgumentLayout* _layout;
	id _buffer;                // the argument buffer, weak: it may go before the encoder does (objc_storeWeak)
	NSUInteger _argOff;        // where the encoder's struct starts in it
	uint8_t* _aside;           // where a constant goes that is in no buffer
}
@end

@implementation VKMTLArgumentEncoder
- (instancetype)initWithLayout:(VKMTLArgumentLayout*)l {
	self = [super init];
	_layout = [l retain];
	return self;
}
- (void)dealloc { objc_storeWeak(&_buffer, nil); free(_aside); [_layout release]; [super dealloc]; }
- (id<MTLDevice>)device { return (id<MTLDevice>)g_device; }
- (id)layout { return _layout; }
- (NSUInteger)encodedLength { return _layout->_length; }
- (NSUInteger)alignment { return 8; }
- (void)setArgumentBuffer:(id<MTLBuffer>)b offset:(NSUInteger)off {
	objc_storeWeak(&_buffer, b);
	_argOff = off;
	if ([(id)b isKindOfClass:[VKMTLBuffer class]]) ((VKMTLBuffer*)b)->_hasArgs = YES;
}
- (void)setArgumentBuffer:(id<MTLBuffer>)b startOffset:(NSUInteger)start arrayElement:(NSUInteger)e {
	[self setArgumentBuffer:b offset:start + e * _layout->_length];
}
// Writes `v` into slot `i`. `r`: which resource the slot now reaches (nil: none), for mtlvk's mirrors (vkmtl_reach.h): an
// argument buffer that a command buffer binds reaches it.
- (void)put:(uint64_t)v reaching:(id)r atIndex:(NSUInteger)i {
	NSUInteger o = vk_arg_offset(_layout->_st, i, 0, NULL);
	id b = objc_loadWeakRetained(&_buffer);
	uint8_t* p = o == NSNotFound || o + 8 > _layout->_length ? NULL : vk_arg_place(b, _argOff, o, 8);
	if (p) {
		memcpy(p, &v, 8);
		if ([b isKindOfClass:[VKMTLBuffer class]])
			vkr_arg_set(((VKMTLBuffer*)b)->_vkid, _argOff + o, [r isKindOfClass:[VKMTLResource class]] ? ((VKMTLResource*)r)->_vkid : 0);
	} else VKLOG("argument encoder: no slot for index %lu%s", (unsigned long)i, b ? "" : ": it has no buffer, or that is gone");
	[b release];
}
- (void)setBuffer:(id<MTLBuffer>)b offset:(NSUInteger)off atIndex:(NSUInteger)i {
	[self put:(b ? [b gpuAddress] + off : 0) reaching:b atIndex:i];
}
- (void)setBuffers:(const id<MTLBuffer> __unsafe_unretained*)b offsets:(const NSUInteger*)o withRange:(NSRange)r {
	for (NSUInteger k = 0; k < r.length; k++) [self setBuffer:b[k] offset:o[k] atIndex:r.location + k];
}
- (void)setTexture:(id<MTLTexture>)t atIndex:(NSUInteger)i {
	[self put:(t ? [t gpuResourceID]._impl : 0) reaching:t atIndex:i];
}
- (void)setTextures:(const id<MTLTexture> __unsafe_unretained*)t withRange:(NSRange)r {
	for (NSUInteger k = 0; k < r.length; k++) [self setTexture:t[k] atIndex:r.location + k];
}
- (void)setSamplerState:(id<MTLSamplerState>)s atIndex:(NSUInteger)i {
	[self put:(s ? [s gpuResourceID]._impl : 0) reaching:nil atIndex:i];
}
- (void)setSamplerStates:(const id<MTLSamplerState> __unsafe_unretained*)s withRange:(NSRange)r {
	for (NSUInteger k = 0; k < r.length; k++) [self setSamplerState:s[k] atIndex:r.location + k];
}
- (void*)constantDataAtIndex:(NSUInteger)i {
	MTLStructMember* m = nil;
	NSUInteger o = vk_arg_offset(_layout->_st, i, 0, &m);
	if (o == NSNotFound) return NULL;
	MTLArrayType* a = m.arrayType;
	NSUInteger n = vk_member_size(m);  // of an array: from this element on
	if (a) n -= (i - m.argumentIndex) / (a.argumentIndexStride ?: 1) * (a.stride ?: vk_data_size(a.elementType));
	id b = objc_loadWeakRetained(&_buffer);
	uint8_t* p = vk_arg_place(b, _argOff, o, n);
	[b release];
	if (p) return p;
	VKLOG("argument encoder: the constant at index %lu is in no buffer: lost", (unsigned long)i);
	if (!_aside) _aside = calloc(1, _layout->_length);
	return _aside ? _aside + o : NULL;
}
- (id<MTLArgumentEncoder>)newArgumentEncoderForBufferAtIndex:(NSUInteger)i {
	MTLStructMember* m = nil;
	if (vk_arg_offset(_layout->_st, i, 0, &m) == NSNotFound || !m) return nil;
	MTLStructType* inner = m.pointerType.elementStructType ?: m.structType;
	if (!inner) return nil;
	VKMTLArgumentLayout* l = [[VKMTLArgumentLayout alloc] initWithStructType:inner];
	VKMTLArgumentEncoder* e = [[VKMTLArgumentEncoder alloc] initWithLayout:l];
	[l release];
	return (id<MTLArgumentEncoder>)e;
}
@end


@interface VKMTLDevice (VKMeshDecl)
- (id<MTLRenderPipelineState>)vkMeshWithDescriptor:(MTLMeshRenderPipelineDescriptor*)d error:(NSError**)error;
@end

// The texture format of a one-plane surface's pixels; Invalid: not one this makes a texture of.
static MTLPixelFormat vk_surface_format(OSType code) {
	switch (code) {
	case 'BGRA': return MTLPixelFormatBGRA8Unorm;
	case 'RGBA': return MTLPixelFormatRGBA8Unorm;
	case 'RGhA': return MTLPixelFormatRGBA16Float;
	case 'RGfA': return MTLPixelFormatRGBA32Float;
	case 'l10r': return MTLPixelFormatBGR10A2Unorm;
	case 'L008': return MTLPixelFormatR8Unorm;
	case 'l64r': return MTLPixelFormatRGBA16Unorm;
	case 'L016': return MTLPixelFormatR16Unorm;
	case '2C16': return MTLPixelFormatRG16Unorm;
	case 'L00h': return MTLPixelFormatR16Float;
	case 'L00f': return MTLPixelFormatR32Float;
	case '2C08': return MTLPixelFormatRG8Unorm;
	case '2C0h': return MTLPixelFormatRG16Float;
	case '2C0f': return MTLPixelFormatRG32Float;
	default: return MTLPixelFormatInvalid;
	}
}
static char vk_printable(OSType c) { c &= 0xff; return c >= 0x20 && c < 0x7f ? (char)c : '.'; }

@implementation VKMTLDevice
- (NSString*)name { return _name; }
- (uint64_t)registryID { return _registryID; }
- (NSUInteger)featureProfile { return _profile; }
- (BOOL)isLowPower { return NO; }
- (BOOL)isHeadless { return YES; }
- (BOOL)isRemovable { return NO; }
- (BOOL)hasUnifiedMemory { return _unified; }
- (uint64_t)recommendedMaxWorkingSetSize { return _workingSet; }
- (NSUInteger)maxBufferLength { return _maxBufferLength; }
- (NSUInteger)currentAllocatedSize { return 0; }
- (NSUInteger)location { return 1; /* MTLDeviceLocationSlot */ }
- (NSUInteger)locationNumber { return 0; }
- (uint64_t)maxTransferRate { return 0; }
- (uint64_t)peerGroupID { return 0; }
- (uint32_t)peerIndex { return 0; }
- (uint32_t)peerCount { return 0; }
- (MTLSize)maxThreadsPerThreadgroup { return MTLSizeMake(1024, 1024, 64); }
- (NSUInteger)maxThreadgroupMemoryLength { return 32768; }
// per-stage binding-table sizes (MetalSerializer checks encoder ranges against them)
- (NSUInteger)maxComputeBuffers { return 31; }
- (NSUInteger)maxComputeTextures { return 128; }
- (NSUInteger)maxComputeSamplers { return 16; }
- (NSUInteger)maxVertexBuffers { return 31; }
- (NSUInteger)maxVertexTextures { return 128; }
- (NSUInteger)maxVertexSamplers { return 16; }
- (NSUInteger)maxFragmentBuffers { return 31; }
- (NSUInteger)maxFragmentTextures { return 128; }
- (NSUInteger)maxFragmentSamplers { return 16; }
- (NSUInteger)maxViewportCount { return 16; }
// one entry per threadgroup-memory index (the deserializer checks setThreadgroupMemoryLength's index < count), and one
// for index 31, which carries an imageblock size (vkmtl_ibcarry.h)
- (NSArray*)maxComputeLocalMemorySizes {
	static NSArray* a;
	static dispatch_once_t once;
	dispatch_once(&once, ^{
		NSMutableArray* m = [NSMutableArray array];
		for (unsigned i = 0; i <= VKMTL_IB_INDEX; i++) [m addObject:@32768];
		a = [m copy];
	});
	return a;
}
- (NSUInteger)maxArgumentBufferSamplerCount { return 1024; }
- (MTLArgumentBuffersTier)argumentBuffersSupport { return MTLArgumentBuffersTier2; }
// Platforms 2: heaps and argument encoders from reflection (see VKMTLHeap / VKMTLArgumentEncoder)
- (id<MTLHeap>)newHeapWithDescriptor:(MTLHeapDescriptor*)d {
	// x86Sim modern-raster: a sparse heap is an mtlvk pool (VKMTLHeap); an mtlvk without sparse resources refuses it
	// (a plain texture would answer resident everywhere)
	if (d.type == MTLHeapTypeSparse) {
		if (!g_vk_sparse) { VKLOG("REFUSED: sparse heap (this mtlvk offers no sparse resources: no VKMTL_FEATURE_SPARSE)"); return nil; }
		uint64_t size = 0;
		uint32_t page = vkmtl_sparse_heap_untag(d.size, &size);
		VKMTLHeap* h = [[VKMTLHeap alloc] init];
		h->_desc = [d copy];
		h->_desc.size = size;
		h->_key = vk_new_id();
		h->_vkid = vk_new_id();
		h->_sparsePage = page;
		struct { uint64_t id, size; uint32_t page, kind; } q = { h->_vkid, size, page, 1 };
		uint32_t rs = 0;
		int32_t* r = vk_call(VKMTL_SPARSE_POOL_NEW, &q, sizeof(q), &rs);
		if (!r || rs < 8 || r[0] != 0) {
			char why[256];
			VKLOG("REFUSED: sparse heap of %llu bytes, %u KiB pages: mtlvk: %s", size, page / 1024,
				r ? vk_reply_text(r, rs, 8, why, sizeof(why)) : "no reply");
			free(r);
			[h release];
			return nil;
		}
		free(r);
		h->_pool = YES;
		VKTRACE("sparse heap: pool %llu, %llu bytes, %u KiB pages", h->_vkid, size, page / 1024);
		return (id<MTLHeap>)h;
	}
	VKMTLHeap* h = [[VKMTLHeap alloc] init];
	h->_desc = [d copy];
	h->_key = vk_new_id();  // a key of its own (never sent: mtlvk has no heap object)
	return (id<MTLHeap>)h;
}
// Metal.framework's own (_MTLDevice: it only parses the reflection data)
- (MTLStructType*)newStructTypeWithSerializedData:(NSData*)data {
	static IMP imp;
	if (!imp) imp = class_getMethodImplementation(objc_getClass("_MTLDevice"), @selector(newStructTypeWithSerializedData:));
	return imp ? ((MTLStructType* (*)(id, SEL, NSData*))imp)(self, _cmd, data) : nil;
}
- (id)newIndirectArgumentBufferLayoutWithStructType:(MTLStructType*)st {
	return st ? [[VKMTLArgumentLayout alloc] initWithStructType:st] : nil;
}
- (id<MTLArgumentEncoder>)newArgumentEncoderWithLayout:(id)layout {
	if (![layout isKindOfClass:[VKMTLArgumentLayout class]]) { VKLOG("newArgumentEncoderWithLayout: not our layout (%s)", object_getClassName(layout)); return nil; }
	return (id<MTLArgumentEncoder>)[[VKMTLArgumentEncoder alloc] initWithLayout:layout];
}
- (MTLReadWriteTextureTier)readWriteTextureSupport { return MTLReadWriteTextureTier2; }
- (BOOL)areProgrammableSamplePositionsSupported { return NO; }
// x86Sim: what libsimshim answers for selector sel (its simshim_features.h row), from this device's profile and the
// families -supportsFamily: answers, so the host and the client agree; NO for a selector no row answers
static BOOL vk_feat_row(VKMTLDevice* d, const char* sel)
{
	unsigned fams = 0;
	for (unsigned bit = 0; bit < SHIM_FAM_BITS; bit++)
		if ([d supportsFamily:(MTLGPUFamily)shim_feat_family(bit)]) fams |= 1u << bit;
	for (size_t f = 0; f < SHIM_FEAT_N; f++)
		if (strcmp(shim_feat_rows[f].sel, sel) == 0) return shim_feat_supported(f, d->_profile, fams, g_vk_offers);
	return NO;
}
// native and translation alike (Apple4 or Mac2): see the row
- (BOOL)areRasterOrderGroupsSupported { return vk_feat_row(self, "areRasterOrderGroupsSupported"); }
// x86Sim modern-raster: rate maps of one layer (VKMTLRasterizationRateMap)
- (BOOL)supportsRasterizationRateMapWithLayerCount:(NSUInteger)n { return n == 1; }
- (BOOL)supportsVertexAmplificationCount:(NSUInteger)n { return n <= 2; }
// sparse resources (VKMTL_FEATURE_SPARSE): Apple's 16 KiB tile, and a page's tile (vkmtl_sparse_layout_of: the
// layout libsimshim answers the app and mtlvk confirms)
- (NSUInteger)sparseTileSizeInBytes { return g_vk_sparse ? 16384 : 0; }
- (NSUInteger)sparseTileSizeInBytesForSparsePageSize:(MTLSparsePageSize)p { return g_vk_sparse ? vkmtl_sparse_page_bytes(p) : 0; }
- (BOOL)supportsSparseTextures { return g_vk_sparse; }
- (BOOL)supportsSparseHeaps { return g_vk_sparse; }
- (BOOL)supportsPlacementSparse { return g_vk_sparse; }
- (MTLSize)sparseTileSizeWithTextureType:(MTLTextureType)t pixelFormat:(MTLPixelFormat)f sampleCount:(NSUInteger)n
	sparsePageSize:(MTLSparsePageSize)p {
	vkmtl_sparse_layout L;
	uint32_t page = vkmtl_sparse_page_bytes(p);
	if (!g_vk_sparse || !page || vk_sparse_layout(f, t, 1 << 15, 1 << 15, 1, n, page, &L)) return MTLSizeMake(0, 0, 0);  // (one whole-tile level)
	return MTLSizeMake(L.tileW, L.tileH, 1);
}
- (MTLSize)sparseTileSizeWithTextureType:(MTLTextureType)t pixelFormat:(MTLPixelFormat)f sampleCount:(NSUInteger)n {
	return [self sparseTileSizeWithTextureType:t pixelFormat:f sampleCount:n sparsePageSize:MTLSparsePageSize16];
}
- (id<MTLRasterizationRateMap>)newRasterizationRateMapWithDescriptor:(MTLRasterizationRateMapDescriptor*)d {
	return (id<MTLRasterizationRateMap>)vk_rate_map_new((id<MTLDevice>)self, d);
}
// what the GPU offers (VKMTL_OFFERS_*)
- (BOOL)supports32BitFloatFiltering { return (g_vk_offers & VKMTL_OFFERS_FLOAT32_FILTER) != 0; }
- (BOOL)supports32BitMSAA { return (g_vk_offers & VKMTL_OFFERS_MSAA32) != 0; }
- (BOOL)supportsBCTextureCompression { return (g_vk_offers & VKMTL_OFFERS_BC) != 0; }
- (BOOL)isDepth24Stencil8PixelFormatSupported { return NO; }
- (BOOL)supportsQueryTextureLOD { return (g_vk_offers & VKMTL_OFFERS_QUERY_LOD) != 0; }
- (BOOL)supportsPullModelInterpolation { return (g_vk_offers & VKMTL_OFFERS_PULL_MODEL) != 0; }
- (BOOL)supportsShaderBarycentricCoordinates { return (g_vk_offers & VKMTL_OFFERS_BARYCENTRIC) != 0; }
- (BOOL)supportsFunctionPointers { return NO; }
- (BOOL)supportsRaytracing { return g_vk_as; }
- (MTLAccelerationStructureSizes)accelerationStructureSizesWithDescriptor:(MTLAccelerationStructureDescriptor*)d {
	MTLAccelerationStructureSizes sizes = { 0 };
	if (!g_vk_as) return sizes;
	wbuf b = { 0 };
	vk_as_desc(&b, d, nil);
	uint32_t n = 0;
	void* reply = vk_call(VKMTL_AS_SIZES, b.p, (uint32_t)b.n, &n);
	if (reply && n == sizeof(sizes)) memcpy(&sizes, reply, sizeof(sizes));
	free(reply); free(b.p);
	return sizes;
}
- (id<MTLAccelerationStructure>)newAccelerationStructureWithSize:(NSUInteger)size {
	if (!g_vk_as) return nil;
	uint64_t q[] = { vk_new_id(), size };
	uint32_t n = 0;
	int32_t* reply = vk_call(VKMTL_AS_NEW, q, sizeof(q), &n);
	BOOL ok = reply && n == 16 && reply[0] == 0;
	free(reply);
	if (!ok) return nil;
	VKMTLAccelerationStructure* a = [[VKMTLAccelerationStructure alloc] init];
	a->_vkid = q[0]; a->_size = size; a->_options = vk_tracked(MTLResourceStorageModePrivate);
	return (id<MTLAccelerationStructure>)a;
}
- (BOOL)supportsDynamicLibraries { return NO; }
// x86Sim: iOS 27 Metal sim device queries (MTLSimDriver / MTLSimImplementation 24A434). supportsFP8 and
// set*GlobalConstantsBase/Size: were removed; getters for *GlobalConstants* still exist on the client and
// fall through forwardInvocation (nil/0). These stubs avoid unimplemented spam and match Common3/Mac2.
- (BOOL)supportsPVRTC { return NO; }
- (BOOL)supportsRGBTextureBuffers { return YES; }
- (BOOL)supportsTextureMultifetch { return NO; }
- (BOOL)supportsMXUNarrowTileSizes { return NO; }
- (BOOL)supportsMXU { return NO; }
- (BOOL)supportsSIMDGroupParallelForwardProgress { return NO; }
- (void)useInternalResidencySet:(id)set { (void)set; }
- (void)useInternalResidencySets:(const id*)sets count:(NSUInteger)count { (void)sets; (void)count; }
- (id)genericAddressSpaceDispatchInfo { return nil; }
- (BOOL)supportsTextureSampleCount:(NSUInteger)n { return n == 1 || n == 2 || n == 4 || n == 8; }
- (BOOL)supportsFamily:(MTLGPUFamily)f {
	// x86Sim: the families the client derives from the same profile (Metal's getSupportedFamilies): the iOS profiles
	// 8-13 give Apple1..Apple7-11 + Common1-3 + Metal3, the Mac ones Mac2 + Common1-3 (+ Metal3 from 10002)
	const NSInteger apple = _profile == 8 ? 7 : _profile == 9 ? 8 : _profile == 10 || _profile == 11 ? 9 : _profile == 12 ? 10 : _profile == 13 ? 11 : 0;
	if (f == MTLGPUFamilyCommon1 || f == MTLGPUFamilyCommon2 || f == MTLGPUFamilyCommon3) return YES;
	if (apple) return (f >= MTLGPUFamilyApple1 && f < MTLGPUFamilyApple1 + apple) || f == MTLGPUFamilyMetal3;
	return f == MTLGPUFamilyMac2 || (f == MTLGPUFamilyMetal3 && _profile == 10002);
}
- (BOOL)supportsFeatureSet:(MTLFeatureSet)fs { (void)fs; return NO; }
// x86Sim: 256 covers every Vulkan device's texel-buffer and linear-image alignment. Natively, Apple's: 16 bytes, the
// unit Apple's GPUs address a texture buffer in and the alignment Metal answers on an M3 Max and an M4 (mtlvk's
// runtime answers the same under native AGX and refuses a texture buffer off it)
- (NSUInteger)minimumLinearTextureAlignmentForPixelFormat:(MTLPixelFormat)f { (void)f; return g_vk_native ? 16 : 256; }
// x86Sim: MetalSerializer's validateIOSurfaceDescriptor requires bytesPerRow % this == 0 (0 fails everything);
// mtlvk's runtime takes any row pitch (it copies where Vulkan's linear images can't alias the rows)
- (NSUInteger)iosurfaceTextureAlignmentBytes { return 16; }
- (NSUInteger)iosurfaceReadOnlyTextureAlignmentBytes { return 16; }
- (NSUInteger)minimumTextureBufferAlignmentForPixelFormat:(MTLPixelFormat)f { (void)f; return g_vk_native ? 16 : 256; }
- (MTLSizeAndAlign)heapBufferSizeAndAlignWithLength:(NSUInteger)len options:(MTLResourceOptions)o {
	(void)o; MTLSizeAndAlign r = { (len + 4095) & ~(NSUInteger)4095, 4096 }; return r; }
- (MTLSizeAndAlign)heapTextureSizeAndAlignWithDescriptor:(MTLTextureDescriptor*)d {
	MTLSizeAndAlign r = { vk_texture_bytes(d.pixelFormat, d.textureType, d.width, d.height, d.depth, d.arrayLength,
		d.mipmapLevelCount, d.sampleCount), 4096 };
	return r;
}
- (BOOL)allowLibrariesFromOtherPlatforms { return YES; }
- (void)setAllowLibrariesFromOtherPlatforms:(BOOL)b { (void)b; }
- (BOOL)shouldMaximizeConcurrentCompilation { return NO; }
- (void)setShouldMaximizeConcurrentCompilation:(BOOL)b { (void)b; }
- (NSUInteger)maximumConcurrentCompilationTaskCount { return 1; }

- (id<MTLBuffer>)newBufferWithLength:(NSUInteger)len options:(MTLResourceOptions)opts {
	size_t map = (MAX(len, 1) + 4095) & ~(size_t)4095;
	void* p = mmap(NULL, map, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANON, -1, 0);
	if (p == MAP_FAILED) return nil;
	VKMTLBuffer* b = [[VKMTLBuffer alloc] initWithPointer:p length:len options:opts owned:map];
	if (!b) munmap(p, map);
	return (id<MTLBuffer>)b;
}
- (id<MTLBuffer>)newBufferWithBytes:(const void*)bytes length:(NSUInteger)len options:(MTLResourceOptions)opts {
	size_t map = (MAX(len, 1) + 4095) & ~(size_t)4095;
	void* p = mmap(NULL, map, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANON, -1, 0);
	if (p == MAP_FAILED) return nil;
	memcpy(p, bytes, len);
	VKMTLBuffer* b = [[VKMTLBuffer alloc] initWithPointer:p length:len options:opts owned:map];
	if (!b) munmap(p, map);
	return (id<MTLBuffer>)b;
}
- (id<MTLBuffer>)newBufferWithBytesNoCopy:(void*)p length:(NSUInteger)len options:(MTLResourceOptions)opts deallocator:(void (^)(void*, NSUInteger))d {
	VKMTLBuffer* b = [[VKMTLBuffer alloc] initWithPointer:p length:len options:opts owned:0];
	if (b && d) b->_deallocator = [d copy];
	return (id<MTLBuffer>)b;
}
- (id<MTLTexture>)newTextureWithDescriptor:(MTLTextureDescriptor*)d {
	return (id<MTLTexture>)[[VKMTLTexture alloc] initWithDescriptor:d];
}
- (id<MTLCommandQueue>)newCommandQueue { return [self newCommandQueueWithMaxCommandBufferCount:64]; }
- (id<MTLCommandQueue>)newCommandQueueWithMaxCommandBufferCount:(NSUInteger)n {
	VKMTLCommandQueue* q = [[VKMTLCommandQueue alloc] init];
	q->_vkid = vk_new_id();
	q->_max = n;
	vk_send(VKMTL_QUEUE_NEW, &q->_vkid, 8);
	return (id<MTLCommandQueue>)q;
}
- (id<MTLCommandQueue>)newCommandQueueWithDescriptor:(MTLCommandQueueDescriptor*)d {
	return [self newCommandQueueWithMaxCommandBufferCount:d.maxCommandBufferCount];
}
- (id<MTLSharedEvent>)newSharedEvent { return (id<MTLSharedEvent>)[[VKMTLSharedEvent alloc] initShared:YES]; }
- (id<MTLSharedEvent>)newSharedEventWithOptions:(NSUInteger)o { (void)o; return [self newSharedEvent]; }
// Platforms 2: the event a handle from newSharedEventHandle names (see g_event_ports); an unknown one names none
- (id<MTLSharedEvent>)newSharedEventWithHandle:(MTLSharedEventHandle*)h {
	mach_port_t p = h ? (mach_port_t)((uint32_t (*)(id, SEL))objc_msgSend)(h, sel_registerName("eventPort")) : 0;
	return [self newSharedEventWithMachPort:p];
}
// MTLSimDriver sends the handle's port itself: a send right to a port this process made lands under the same name
- (id<MTLSharedEvent>)newSharedEventWithMachPort:(mach_port_t)p {
	// Platforms 2: no port is no event, as Metal answers newSharedEventWithHandle:nil. visionOS's swapchains carry
	// optional events (CP_OBJECT_cp_swapchain encodes two, one may be nil); a stand-in event here was one that no
	// other process signals or waits on, and the compositor showed backboardd's frames before they were drawn
	if (!p) return nil;
	pthread_mutex_lock(&g_shared_lock);
	VKMTLSharedEvent* e = [[g_event_ports objectForKey:(id)(uintptr_t)p] retain];
	pthread_mutex_unlock(&g_shared_lock);
	// a new event in its place would be one that nobody signals: a wait on it would never end
	if (!e) VKLOG("newSharedEventWithMachPort: port %#x is not an event of ours: refused", p);
	else VKLOG("newSharedEventWithMachPort: port %#x is event %llu", p, e->_vkid);
	return (id<MTLSharedEvent>)e;
}
// Platforms 2: a texture other processes can open (newSharedTextureHandle). Every process's Metal is this process, so it is
// an ordinary texture (any type: the compositor's per-eye 2D arrays, which metal2vulkan can't put over an IOSurface's
// pages: "can't create Layered Color texture"), and its handle carries a small IOSurface as an identity token:
// newSharedTextureWithHandle: in any process answers with this same texture.
- (id<MTLTexture>)newSharedTextureWithDescriptor:(MTLTextureDescriptor*)d {
	if (d.storageMode == MTLStorageModeMemoryless) {
		VKLOG("memoryless textures cannot be shared");
		return nil;
	}
	VKMTLTexture* t = (VKMTLTexture*)[self newTextureWithDescriptor:d];
	VKLOG("newSharedTextureWithDescriptor: type %lu format %lu %lux%lu array %lu storage %lu usage %#lx -> %s",
		(unsigned long)d.textureType, (unsigned long)d.pixelFormat, (unsigned long)d.width, (unsigned long)d.height,
		(unsigned long)d.arrayLength, (unsigned long)d.storageMode, (unsigned long)d.usage, t ? "ok" : "nil");
	if (!t) return nil;
	// the token has the texture's size (MTLSimDriver's client side builds its texture from the surface)
	NSUInteger bpr = (d.width * 4 + 63) & ~(NSUInteger)63;
	NSDictionary* props = @{ (id)kIOSurfaceWidth: @(d.width), (id)kIOSurfaceHeight: @(d.height), (id)kIOSurfaceBytesPerElement: @4,
		(id)kIOSurfaceBytesPerRow: @(bpr), (id)kIOSurfaceAllocSize: @(bpr * d.height),
		@"kMetalRegistryID": @(_registryID) };  // read back from the surface's "CreationProperties" (see below)
	t->_shareToken = IOSurfaceCreate((CFDictionaryRef)props);
	if (!t->_shareToken) { VKLOG("newSharedTextureWithDescriptor: no IOSurface for the handle"); return (id<MTLTexture>)t; }
	// Metal's MTLSharedTextureHandle (in every process: the client side builds its own from the surface) takes the
	// device from kMetalRegistryID in the surface's "CreationProperties" value (the dictionary it was created with) and
	// answers nil when that is missing or another device's; also set as a plain value for older readers
	IOSurfaceSetValue(t->_shareToken, CFSTR("kMetalRegistryID"), (CFTypeRef)@(_registryID));
	pthread_mutex_lock(&g_shared_lock);
	if (!g_shared_tex) g_shared_tex = [[NSMapTable mapTableWithKeyOptions:NSPointerFunctionsOpaqueMemory | NSPointerFunctionsOpaquePersonality
		valueOptions:NSPointerFunctionsWeakMemory] retain];
	[g_shared_tex setObject:t forKey:(id)(uintptr_t)IOSurfaceGetID(t->_shareToken)];
	VKLOG("shared texture %#llx: token surface %u", t->_vkid, IOSurfaceGetID(t->_shareToken));
	pthread_mutex_unlock(&g_shared_lock);
	return (id<MTLTexture>)t;
}
- (id<MTLTexture>)newSharedTextureWithHandle:(MTLSharedTextureHandle*)h {
	IOSurfaceRef s = h ? ((IOSurfaceRef (*)(id, SEL))objc_msgSend)(h, sel_registerName("ioSurface")) : NULL;
	if (!s) return nil;
	pthread_mutex_lock(&g_shared_lock);
	VKMTLTexture* t = [[g_shared_tex objectForKey:(id)(uintptr_t)IOSurfaceGetID(s)] retain];
	pthread_mutex_unlock(&g_shared_lock);
	VKLOG("newSharedTextureWithHandle: surface %u -> %s %#llx", IOSurfaceGetID(s), t ? "texture" : "no texture", t ? t->_vkid : 0);
	if (t) return (id<MTLTexture>)t;
	// a handle around another process's own IOSurface. That of another process's newSharedTextureWithDescriptor: has no
	// format, and not the texture's pixels
	OSType code = IOSurfaceGetPixelFormat(s);
	MTLPixelFormat f = vk_surface_format(code);
	if (f == MTLPixelFormatInvalid) {
		VKLOG("REFUSED newSharedTextureWithHandle: surface %u of pixel format '%c%c%c%c' (%#x)", IOSurfaceGetID(s),
			vk_printable(code >> 24), vk_printable(code >> 16), vk_printable(code >> 8), vk_printable(code), code);
		return nil;
	}
	MTLTextureDescriptor* d = [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:f
		width:IOSurfaceGetWidth(s) height:IOSurfaceGetHeight(s) mipmapped:NO];
	return [self newTextureWithDescriptor:d iosurface:s plane:0];
}
- (id<MTLEvent>)newEvent { return (id<MTLEvent>)[[VKMTLSharedEvent alloc] initShared:NO]; }
- (id<MTLFence>)newFence { VKMTLFence* f = [[VKMTLFence alloc] init]; f->_vkid = vk_new_id(); return (id<MTLFence>)f; }
- (id<MTLLibrary>)newLibraryWithData:(dispatch_data_t)data error:(NSError**)error {
	const void* p = NULL; size_t n = 0;
	dispatch_data_t map = dispatch_data_create_map(data, &p, &n);
	VKMTLLibrary* l = [[VKMTLLibrary alloc] initWithBytes:p length:n error:error];
	[map release];
	return (id<MTLLibrary>)l;
}
- (id<MTLLibrary>)newLibraryWithURL:(NSURL*)url error:(NSError**)error {
	NSData* d = [NSData dataWithContentsOfURL:url options:0 error:error];
	return d ? (id<MTLLibrary>)[[VKMTLLibrary alloc] initWithBytes:d.bytes length:d.length error:error] : nil;
}
- (id<MTLLibrary>)newLibraryWithFile:(NSString*)path error:(NSError**)error { return [self newLibraryWithURL:[NSURL fileURLWithPath:path] error:error]; }
- (id<MTLComputePipelineState>)vkComputeWithFunction:(id<MTLFunction>)f maxTotal:(NSUInteger)maxTotal multiple:(BOOL)multiple icb:(BOOL)icb
	label:(NSString*)label error:(NSError**)error {
	return [self vkComputeWithFunction:f maxTotal:maxTotal multiple:multiple icb:icb stageInput:nil linked:nil token:0 label:label
		error:error];
}
// x86Sim: the stage input descriptor of a [[stage_in]] kernel (MTLComputePipelineDescriptor.stageInputDescriptor) follows
// VKMTL_CPS_NEW's fields: without it mtlvk's kernel fetched nothing (its attributes read 0)
static void vk_put_stage_input(wbuf* b, MTLStageInputOutputDescriptor* sd) {
	wbuf lay = { 0 }, att = { 0 };
	uint32_t nl = 0, na = 0, used = 0;
	for (uint32_t i = 0; sd && i < 31; i++) {
		MTLAttributeDescriptor* a = sd.attributes[i];
		if (!a || a.format == MTLAttributeFormatInvalid) continue;
		vkmtl_vattr va = { i, (uint32_t)a.format, (uint32_t)a.offset, (uint32_t)a.bufferIndex };
		wb_put(&att, &va, sizeof(va)); na++;
		if (a.bufferIndex < 32) used |= 1u << a.bufferIndex;
	}
	for (uint32_t i = 0; sd && i < 31; i++) {
		MTLBufferLayoutDescriptor* l = sd.layouts[i];
		if (!l || !(used & (1u << i))) continue;
		// MTLBufferLayoutStrideDynamic (NSUIntegerMax) travels as ~0
		uint32_t stride = l.stride > UINT32_MAX ? UINT32_MAX : (uint32_t)l.stride;
		vkmtl_vlayout vl = { i, stride, (uint32_t)l.stepFunction, (uint32_t)l.stepRate };
		wb_put(&lay, &vl, sizeof(vl)); nl++;
	}
	// a descriptor's stageInputDescriptor is never nil: one without attributes is sent as none (pipelines as before)
	wb_u32(b, na != 0); wb_u32(b, sd ? (uint32_t)sd.indexType : 0); wb_u32(b, sd ? (uint32_t)sd.indexBufferIndex : 0);
	wb_u32(b, nl); wb_u32(b, na); wb_u32(b, 0);
	if (lay.n) wb_put(b, lay.p, lay.n);
	if (att.n) wb_put(b, att.p, att.n);
	free(lay.p); free(att.p);
}
// x86Sim link: with linked functions (`lf`, any list) the request is CPS_LINK, the linked block before the stage input.
- (id<MTLComputePipelineState>)vkComputeWithFunction:(id<MTLFunction>)f maxTotal:(NSUInteger)maxTotal multiple:(BOOL)multiple icb:(BOOL)icb
	stageInput:(MTLStageInputOutputDescriptor*)stageInput linked:(MTLLinkedFunctions*)lf token:(uint64_t)token label:(NSString*)label
	error:(NSError**)error {
	if (![(id)f isKindOfClass:[VKMTLFunction class]]) {
		VKLOG("compute pipeline: function %s is not ours", f ? class_getName([(id)f class]) : "nil");
		if (error) *error = vk_error(MTLLibraryErrorDomain, MTLLibraryErrorInternal, "no function", 11);
		return nil;
	}
	uint64_t id_ = vk_new_id();
	wbuf b = { 0 };
	wb_u64(&b, id_); wb_u64(&b, vid(f)); wb_u32(&b, (uint32_t)maxTotal); wb_u32(&b, multiple);
	NSArray* table = nil;
	BOOL link = vk_linked_any(lf);
	if (link) {
		const char* why = NULL;
		if (!vk_put_linked(&b, lf, &table, &why)) {
			VKLOG("REFUSED compute pipeline %s: %s", f.name.UTF8String, why);
			if (error) *error = vk_error(MTLLibraryErrorDomain, MTLLibraryErrorCompileFailure, why, (uint32_t)strlen(why));
			free(b.p);
			return nil;
		}
	}
	if (stageInput) vk_put_stage_input(&b, stageInput);
	uint32_t rs = 0;
	char* r = vk_call(link ? VKMTL_CPS_LINK : VKMTL_CPS_NEW, b.p, (uint32_t)b.n, &rs);
	free(b.p);
	int32_t st = -1;
	if (r && rs >= 16) memcpy(&st, r, 4);
	if (st != 0) {
		NSError* e = vk_reply_error(MTLLibraryErrorDomain, MTLLibraryErrorCompileFailure, r, rs, 16);
		VKLOG("compute pipeline %s: mtlvk refused: %s", f.name.UTF8String, e.localizedDescription.UTF8String);
		if (error) *error = e;
		free(r);
		return nil;
	}
	VKMTLComputePipelineState* p = [[VKMTLComputePipelineState alloc] init];
	p->_vkid = id_;
	uint32_t v[3]; memcpy(v, r + 4, 12);
	p->_tew = v[0]; p->_maxTotal = v[1]; p->_staticTG = v[2]; p->_icb = icb;
	p->_table = [table retain];
	p->_linkToken = token;
	vk_link_register(token, p);
	p.label = label;
	free(r);
	VKTRACE("compute pipeline %llu: %s width %lu max %lu", id_, f.name.UTF8String, (unsigned long)p->_tew, (unsigned long)p->_maxTotal);
	return (id<MTLComputePipelineState>)p;
}
- (id<MTLComputePipelineState>)newComputePipelineStateWithFunction:(id<MTLFunction>)f error:(NSError**)error {
	return [self vkComputeWithFunction:f maxTotal:0 multiple:NO icb:NO label:nil error:error];
}
- (id<MTLComputePipelineState>)newComputePipelineStateWithFunction:(id<MTLFunction>)f options:(MTLPipelineOption)o
	reflection:(MTLAutoreleasedComputePipelineReflection*)refl error:(NSError**)error {
	(void)o;
	if (refl) *refl = nil;
	return [self vkComputeWithFunction:f maxTotal:0 multiple:NO icb:NO label:nil error:error];
}
- (id<MTLComputePipelineState>)newComputePipelineStateWithDescriptor:(MTLComputePipelineDescriptor*)d options:(MTLPipelineOption)o
	reflection:(MTLAutoreleasedComputePipelineReflection*)refl error:(NSError**)error {
	(void)o;
	if (refl) *refl = nil;
	// x86Sim link: a refusal of its linked functions (vk_link_take) fails it, as Metal fails a link it cannot make,
	// unless its kernel takes no function table (vk_link_drop_unused)
	vk_link_drop_unused(d, "c", (id[]){ d.computeFunction });
	NSString* why = vk_link_refusal(d, "c");
	if (why) {
		VKLOG("REFUSED compute pipeline %s: %s", [d.computeFunction name].UTF8String ?: "-", why.UTF8String);
		if (error) *error = vk_error(MTLLibraryErrorDomain, MTLLibraryErrorCompileFailure, why.UTF8String, (uint32_t)strlen(why.UTF8String));
		return nil;
	}
	return [self vkComputeWithFunction:d.computeFunction maxTotal:d.maxTotalThreadsPerThreadgroup
		multiple:d.threadGroupSizeIsMultipleOfThreadExecutionWidth icb:d.supportIndirectCommandBuffers stageInput:d.stageInputDescriptor
		linked:d.linkedFunctions token:[objc_getAssociatedObject(d, k_link_token) unsignedLongLongValue] label:vk_desc_label(d) error:error];
}
- (id<MTLSamplerState>)newSamplerStateWithDescriptor:(MTLSamplerDescriptor*)d {
	BOOL ios26 = [d respondsToSelector:@selector(lodBias)] && [d respondsToSelector:@selector(reductionMode)];
	vkmtl_samplerdesc sd = { (uint32_t)d.minFilter, (uint32_t)d.magFilter, (uint32_t)d.mipFilter, (uint32_t)d.sAddressMode,
		(uint32_t)d.tAddressMode, (uint32_t)d.rAddressMode, (uint32_t)d.borderColor, d.normalizedCoordinates, d.lodMinClamp, d.lodMaxClamp,
		d.lodAverage, (uint32_t)d.maxAnisotropy, (uint32_t)d.compareFunction, d.supportArgumentBuffers,
		ios26 ? (uint32_t)d.reductionMode : 0, ios26 ? d.lodBias : 0 };
	if (!vk_carry_sampler(&sd)) return nil;
	uint64_t id_ = vk_new_id();
	wbuf b = { 0 };
	wb_u64(&b, id_); wb_put(&b, &sd, sizeof(sd));
	uint32_t rs = 0;
	char* r = vk_call(VKMTL_SAMPLER_NEW, b.p, (uint32_t)b.n, &rs);
	free(b.p);
	int32_t st = -1;
	if (r && rs >= 16) memcpy(&st, r, 4);
	if (st != 0) {
		VKLOG("sampler: mtlvk refused: %s", vk_reply_error(MTLLibraryErrorDomain, MTLLibraryErrorInternal, r, rs, 16).localizedDescription.UTF8String);
		free(r);
		return nil;
	}
	VKMTLSamplerState* s = [[VKMTLSamplerState alloc] init];
	s->_vkid = id_;
	memcpy(&s->_rid, r + 8, 8);
	s.label = d.label;
	free(r);
	return (id<MTLSamplerState>)s;
}
// x86Sim: stage 5
- (id<MTLTexture>)newTextureWithDescriptor:(MTLTextureDescriptor*)d iosurface:(IOSurfaceRef)s plane:(NSUInteger)plane {
	if (!s) return nil;
	// Platforms 2: MTLSimDriver opens a shared texture (newSharedTextureWithHandle: in the client) by sending its
	// handle's surface here: a share token of newSharedTextureWithDescriptor: is that texture itself, not its pages
	pthread_mutex_lock(&g_shared_lock);
	VKMTLTexture* shared = g_shared_tex ? [[g_shared_tex objectForKey:(id)(uintptr_t)IOSurfaceGetID(s)] retain] : nil;
	pthread_mutex_unlock(&g_shared_lock);
	if (shared) { VKLOG("IOSurface %u is a shared texture's token: that texture", IOSurfaceGetID(s)); return (id<MTLTexture>)shared; }
	// the surface's memory in this process (mapped from iosurfaced's MemoryObject): a buffer over it (memfd, syscall
	// 599) and the plane's texture over that buffer -- the GPU renders into the same pages every process maps
	void* base = IOSurfaceGetBaseAddress(s);
	size_t alloc = IOSurfaceGetAllocSize(s);
	size_t planes = IOSurfaceGetPlaneCount(s);
	size_t off = planes ? (size_t)((char*)IOSurfaceGetBaseAddressOfPlane(s, plane) - (char*)base) : 0;
	size_t bpr = planes ? IOSurfaceGetBytesPerRowOfPlane(s, plane) : IOSurfaceGetBytesPerRow(s);
	if (!base || !alloc) { VKLOG("IOSurface %u: no memory (emulated IOSurfaces are per-process: is iosurfaced running?)", IOSurfaceGetID(s)); return nil; }
	VKMTLBuffer* b = [[VKMTLBuffer alloc] initWithPointer:base length:alloc options:MTLResourceStorageModeShared owned:0];
	if (!b) return nil;
	if (b->_copied) VKLOG("IOSurface %u: mtlvk could not import its pages: the texture is a copy", IOSurfaceGetID(s));
	VKMTLTexture* t = [[VKMTLTexture alloc] initWithDescriptor:d buffer:b offset:off bytesPerRow:bpr iosurface:s plane:plane planar:planes > 0];
	VKTRACE("IOSurface %u '%.4s' %zux%zu plane %lu -> texture %llu", IOSurfaceGetID(s), (char*)&(OSType){ IOSurfaceGetPixelFormat(s) },
		IOSurfaceGetWidth(s), IOSurfaceGetHeight(s), (unsigned long)plane, t ? t->_vkid : 0);
	[b release];
	return (id<MTLTexture>)t;
}
- (id<MTLDepthStencilState>)newDepthStencilStateWithDescriptor:(MTLDepthStencilDescriptor*)d {
	vkmtl_dssdesc dd = { (uint32_t)d.depthCompareFunction, d.depthWriteEnabled };
	MTLStencilDescriptor* faces[2] = { d.frontFaceStencil, d.backFaceStencil };
	vkmtl_stencil* out[2] = { &dd.front, &dd.back };
	for (int i = 0; i < 2; i++) {
		MTLStencilDescriptor* f = faces[i];
		if (!f) continue;
		*out[i] = (vkmtl_stencil){ 1, (uint32_t)f.stencilCompareFunction, (uint32_t)f.stencilFailureOperation, (uint32_t)f.depthFailureOperation,
			(uint32_t)f.depthStencilPassOperation, f.readMask, f.writeMask, 0 };
	}
	uint64_t id_ = vk_new_id();
	wbuf b = { 0 };
	wb_u64(&b, id_); wb_put(&b, &dd, sizeof(dd));
	uint32_t rs = 0;
	int32_t* r = vk_call(VKMTL_DSS_NEW, b.p, (uint32_t)b.n, &rs);
	free(b.p);
	if (!r || rs < 4 || r[0] != 0) { VKLOG("depth-stencil state: mtlvk refused"); free(r); return nil; }
	free(r);
	VKMTLDepthStencilState* s = [[VKMTLDepthStencilState alloc] init];
	s->_vkid = id_;
	s.label = d.label;
	return (id<MTLDepthStencilState>)s;
}
- (id<MTLRenderPipelineState>)vkRenderWithDescriptor:(MTLRenderPipelineDescriptor*)d error:(NSError**)error {
	// a mesh render pipeline of the simulator client: MetalSerializer's render pipeline operation carries it (VKMesh's
	// newRenderPipelineDescriptorWithSerializedData:deserializationContext: made the mesh descriptor)
	if ([d isKindOfClass:objc_getClass("MTLMeshRenderPipelineDescriptor")])
		return [self vkMeshWithDescriptor:(MTLMeshRenderPipelineDescriptor*)d error:error];
	if (!d) {
		static const char t[] = "no render pipeline descriptor (Metal read none from the serialized one)";
		VKLOG("render pipeline: %s", t);
		if (error) *error = vk_error(MTLLibraryErrorDomain, MTLLibraryErrorInternal, t, sizeof(t) - 1);
		return nil;
	}
	id vf = d.vertexFunction, ff = d.fragmentFunction;
	if (![vf isKindOfClass:[VKMTLFunction class]] || (ff && ![ff isKindOfClass:[VKMTLFunction class]])) {
		VKLOG("render pipeline: functions %s/%s are not ours", vf ? class_getName([vf class]) : "nil", ff ? class_getName([ff class]) : "nil");
		if (error) *error = vk_error(MTLLibraryErrorDomain, MTLLibraryErrorInternal, "no function", 11);
		return nil;
	}
	// x86Sim link: a refusal of its linked functions (vk_link_take) fails it, unless the stage's function takes no
	// function table (vk_link_drop_unused); vertex functions link none on the native path (mtlvk conn/ftab.rs: fragment
	// functions only)
	vk_link_drop_unused(d, "vf", (id[]){ vf, ff });
	NSString* lwhy = vk_link_refusal(d, "vf");
	if (!lwhy && vk_linked_any(d.vertexLinkedFunctions)) lwhy = @"vertexLinkedFunctions (only fragment functions take linked functions)";
	if (lwhy) {
		VKLOG("REFUSED render pipeline %s: %s", [vf name].UTF8String, lwhy.UTF8String);
		if (error) *error = vk_error(MTLLibraryErrorDomain, MTLLibraryErrorCompileFailure, lwhy.UTF8String, (uint32_t)strlen(lwhy.UTF8String));
		return nil;
	}
	// x86Sim modern-raster: up to 2 views, each a replay of Apple's count-1 program (mtlvk conn/amplify.rs), so the
	// maximum is not sent; above 2 refused loudly
	if (d.maxVertexAmplificationCount > 2) {
		static const char t[] = "vertex amplification above 2 views (Apple GPUs' maximum)";
		VKLOG("REFUSED render pipeline: maxVertexAmplificationCount %lu: %s", (unsigned long)d.maxVertexAmplificationCount, t);
		if (error) *error = vk_error(MTLLibraryErrorDomain, MTLLibraryErrorCompileFailure, t, sizeof(t) - 1);
		return nil;
	}
	vkmtl_rpsdesc rd;
	memset(&rd, 0, sizeof(rd));
	rd.vertexFunction = vid(vf); rd.fragmentFunction = vid(ff);
	for (int i = 0; i < 8; i++) {
		MTLRenderPipelineColorAttachmentDescriptor* c = d.colorAttachments[i];
		if (!c || c.pixelFormat == MTLPixelFormatInvalid) continue;
		rd.color[i] = (vkmtl_colorattachment){ (uint32_t)c.pixelFormat, c.blendingEnabled, (uint32_t)c.sourceRGBBlendFactor,
			(uint32_t)c.destinationRGBBlendFactor, (uint32_t)c.rgbBlendOperation, (uint32_t)c.sourceAlphaBlendFactor,
			(uint32_t)c.destinationAlphaBlendFactor, (uint32_t)c.alphaBlendOperation, (uint32_t)c.writeMask, 0 };
	}
	rd.depthFormat = (uint32_t)d.depthAttachmentPixelFormat; rd.stencilFormat = (uint32_t)d.stencilAttachmentPixelFormat;
	rd.rasterSampleCount = (uint32_t)(d.rasterSampleCount ?: 1);
	rd.alphaToCoverage = d.alphaToCoverageEnabled; rd.alphaToOne = d.alphaToOneEnabled;
	rd.rasterizationEnabled = d.rasterizationEnabled;
	rd.inputPrimitiveTopology = (uint32_t)d.inputPrimitiveTopology;
	wbuf lay = { 0 }, att = { 0 };
	MTLVertexDescriptor* vd = d.vertexDescriptor;
	uint32_t used = 0;  // layouts the attributes use
	for (uint32_t i = 0; vd && i < 31; i++) {
		MTLVertexAttributeDescriptor* a = vd.attributes[i];
		if (!a || a.format == MTLVertexFormatInvalid) continue;
		vkmtl_vattr va = { i, (uint32_t)a.format, (uint32_t)a.offset, (uint32_t)a.bufferIndex };
		wb_put(&att, &va, sizeof(va));
		rd.nattrs++;
		if (a.bufferIndex < 32) used |= 1u << a.bufferIndex;
	}
	for (uint32_t i = 0; vd && i < 31; i++) {
		MTLVertexBufferLayoutDescriptor* l = vd.layouts[i];
		if (!l || !(used & (1u << i))) continue;
		vkmtl_vlayout vl = { i, (uint32_t)l.stride, (uint32_t)l.stepFunction, (uint32_t)l.stepRate };
		wb_put(&lay, &vl, sizeof(vl));
		rd.nlayouts++;
	}
	rd.hasVertexDescriptor = rd.nattrs > 0;
	uint64_t id_ = vk_new_id();
	// x86Sim link: the fragment function's linked functions go first, for the RPS_NEW of this id (RPS_LINK)
	NSArray* table = nil;
	if (vk_linked_any(d.fragmentLinkedFunctions)) {
		wbuf lb = { 0 };
		const char* why = NULL;
		wb_u64(&lb, id_); wb_u32(&lb, 1 /* fragment */); wb_u32(&lb, 0);
		if (!vk_put_linked(&lb, d.fragmentLinkedFunctions, &table, &why)) {
			free(lb.p);
			free(lay.p); free(att.p);
			VKLOG("REFUSED render pipeline %s: %s", [vf name].UTF8String, why);
			if (error) *error = vk_error(MTLLibraryErrorDomain, MTLLibraryErrorCompileFailure, why, (uint32_t)strlen(why));
			return nil;
		}
		uint32_t ls = 0;
		char* lr = vk_call(VKMTL_RPS_LINK, lb.p, (uint32_t)lb.n, &ls);
		free(lb.p);
		int32_t lst = -1;
		if (lr && ls >= 8) memcpy(&lst, lr, 4);
		if (lst != 0) {
			NSError* e = vk_reply_error(MTLLibraryErrorDomain, MTLLibraryErrorCompileFailure, lr, ls, 8);
			VKLOG("render pipeline %s: mtlvk refused its fragment linked functions: %s", [vf name].UTF8String, e.localizedDescription.UTF8String);
			if (error) *error = e;
			free(lr);
			free(lay.p); free(att.p);
			return nil;
		}
		free(lr);
	}
	wbuf b = { 0 };
	wb_u64(&b, id_); wb_put(&b, &rd, sizeof(rd));
	if (lay.n) wb_put(&b, lay.p, lay.n);
	if (att.n) wb_put(&b, att.p, att.n);
	free(lay.p); free(att.p);
	// the tessellation block (mesh and tessellation lane): always sent, mtlvk reads Metal's defaults where it is absent
	vkmtl_tessdesc td = { VKMTL_TESS_TAG, (uint32_t)d.tessellationPartitionMode, (uint32_t)d.tessellationFactorStepFunction,
		(uint32_t)d.tessellationFactorFormat, (uint32_t)d.maxTessellationFactor, (uint32_t)d.tessellationOutputWindingOrder,
		(uint32_t)d.tessellationControlPointIndexType, d.tessellationFactorScaleEnabled ? 1u : 0u };
	wb_put(&b, &td, sizeof(td));
	uint32_t rs = 0;
	char* r = vk_call(VKMTL_RPS_NEW, b.p, (uint32_t)b.n, &rs);
	free(b.p);
	int32_t st = -1;
	if (r && rs >= 8) memcpy(&st, r, 4);
	if (st != 0) {
		NSError* e = vk_reply_error(MTLLibraryErrorDomain, MTLLibraryErrorCompileFailure, r, rs, 8);
		VKLOG("render pipeline %s/%s: mtlvk refused: %s", [vf name].UTF8String, ff ? [ff name].UTF8String : "-", e.localizedDescription.UTF8String);
		if (error) *error = e;
		free(r);
		return nil;
	}
	free(r);
	VKMTLRenderPipelineState* p = [[VKMTLRenderPipelineState alloc] init];
	p->_vkid = id_;
	p->_icb = d.supportIndirectCommandBuffers;
	p->_table = [table retain];
	p->_linkToken = [objc_getAssociatedObject(d, k_link_token) unsignedLongLongValue];
	vk_link_register(p->_linkToken, p);
	p.label = vk_desc_label(d);
	VKTRACE("render pipeline %llu: %s/%s", id_, [vf name].UTF8String, ff ? [ff name].UTF8String : "-");
	return (id<MTLRenderPipelineState>)p;
}
- (id<MTLRenderPipelineState>)newRenderPipelineStateWithDescriptor:(MTLRenderPipelineDescriptor*)d error:(NSError**)error {
	return [self vkRenderWithDescriptor:d error:error];
}
- (id<MTLRenderPipelineState>)newRenderPipelineStateWithDescriptor:(MTLRenderPipelineDescriptor*)d options:(MTLPipelineOption)o
	reflection:(MTLAutoreleasedRenderPipelineReflection*)refl error:(NSError**)error {
	(void)o;
	if (refl) *refl = nil;
	return [self vkRenderWithDescriptor:d error:error];
}
- (void)newRenderPipelineStateWithDescriptor:(MTLRenderPipelineDescriptor*)d completionHandler:(MTLNewRenderPipelineStateCompletionHandler)h {
	NSError* e = nil;
	id<MTLRenderPipelineState> p = [self vkRenderWithDescriptor:d error:&e];
	h(p, e);
	[p release];
}
- (void)newRenderPipelineStateWithDescriptor:(MTLRenderPipelineDescriptor*)d options:(MTLPipelineOption)o
	completionHandler:(MTLNewRenderPipelineStateWithReflectionCompletionHandler)h {
	(void)o;
	NSError* e = nil;
	id<MTLRenderPipelineState> p = [self vkRenderWithDescriptor:d error:&e];
	h(p, nil, e);
	[p release];
}
// The imageblockSampleLength of the simulator client's last tile pipelines, by the number each was sent with, until the
// client asks for it (metalhostd.m answers it: XT_ASK_SAMPLE). A client that never asks loses its number to later ones.
static const void* k_tile_ask = &k_tile_ask;  // tile descriptor -> that number (an NSNumber)
static struct { uint64_t ask, sample; } g_tile_samples[256];
static unsigned g_tile_samples_at;
static pthread_mutex_t g_tile_samples_mu = PTHREAD_MUTEX_INITIALIZER;
static void vk_tile_sample_keep(NSNumber* ask, uint32_t sample) {
	if (!ask) return;
	pthread_mutex_lock(&g_tile_samples_mu);
	unsigned i = g_tile_samples_at++ % (sizeof g_tile_samples / sizeof *g_tile_samples);
	g_tile_samples[i].ask = ask.unsignedLongLongValue;
	g_tile_samples[i].sample = sample;
	pthread_mutex_unlock(&g_tile_samples_mu);
}
// Whether a tile pipeline was made under that number, with its length; it is asked for once
int VKMTLTileSample(uint64_t ask, uint64_t* sample) {
	int found = 0;
	pthread_mutex_lock(&g_tile_samples_mu);
	for (unsigned i = 0; ask && !found && i < sizeof g_tile_samples / sizeof *g_tile_samples; i++)
		if (g_tile_samples[i].ask == ask) {
			*sample = g_tile_samples[i].sample;
			g_tile_samples[i].ask = 0;
			found = 1;
		}
	pthread_mutex_unlock(&g_tile_samples_mu);
	return found;
}
// Tile render pipelines (mtlvk conn/tile.rs): TILE_RPS_NEW {u64 id, u64 tile function, 8 x u32 colour pixel formats
// (0: none), u32 rasterSampleCount, u32 threadgroupSizeMatchesTileSize} -> {i32 status, u32 0, u32 size, u32 alignment of
// its explicit imageblock struct (0: none)}. A native mtlvk runs the tile function
// (tile.md); the plain build, and tile features native AGX has not, refuse by name.
- (id<MTLRenderPipelineState>)newRenderPipelineStateWithTileDescriptor:(MTLTileRenderPipelineDescriptor*)d
	options:(MTLPipelineOption)o reflection:(MTLAutoreleasedRenderPipelineReflection*)refl error:(NSError**)error {
	(void)o;
	if (refl) *refl = nil;
	id tf = d.tileFunction;
	NSString* why = objc_getAssociatedObject(d, k_link_error);
	if (!why && ![tf isKindOfClass:[VKMTLFunction class]]) why = @"no tile function of this device";
	if (!why && vk_linked_any(d.linkedFunctions)) why = @"linked functions on a tile render pipeline";
	if (!why && d.preloadedLibraries.count) why = @"preloaded libraries on a tile render pipeline";
	if (why) {
		VKLOG("REFUSED tile render pipeline %s: %s", tf ? [tf name].UTF8String : "-", why.UTF8String);
		if (error) *error = vk_error(MTLLibraryErrorDomain, MTLLibraryErrorCompileFailure, why.UTF8String, (uint32_t)strlen(why.UTF8String));
		return nil;
	}
	uint64_t id_ = vk_new_id();
	wbuf b = { 0 };
	wb_u64(&b, id_); wb_u64(&b, vid(tf));
	for (int i = 0; i < 8; i++) {
		MTLTileRenderPipelineColorAttachmentDescriptor* c = d.colorAttachments[i];
		wb_u32(&b, c ? (uint32_t)c.pixelFormat : 0);
	}
	wb_u32(&b, (uint32_t)(d.rasterSampleCount ?: 1));
	wb_u32(&b, d.threadgroupSizeMatchesTileSize ? 1u : 0u);
	uint32_t rs = 0, layout[2] = { 0, 0 };  // the function's explicit imageblock struct: size, alignment
	char* r = vk_call(VKMTL_TILE_RPS_NEW, b.p, (uint32_t)b.n, &rs);
	free(b.p);
	int32_t st = -1;
	if (r && rs >= 8) memcpy(&st, r, 4);
	if (st != 0) {
		NSError* e = vk_reply_error(MTLLibraryErrorDomain, MTLLibraryErrorCompileFailure, r, rs, 8);
		VKLOG("tile render pipeline %s: mtlvk refused: %s", [tf name].UTF8String, e.localizedDescription.UTF8String);
		if (error) *error = e;
		free(r);
		return nil;
	}
	if (rs >= 16) memcpy(layout, r + 8, sizeof layout);
	free(r);
	VKMTLRenderPipelineState* p = [[VKMTLRenderPipelineState alloc] init];
	p->_vkid = id_;
	p->_tile = YES;
	p->_tileMatches = d.threadgroupSizeMatchesTileSize;
	uint32_t formats[XT_TILE_RPD_COLORS];
	for (int i = 0; i < XT_TILE_RPD_COLORS; i++) formats[i] = (uint32_t)d.colorAttachments[i].pixelFormat;
	int64_t sample = xt_tile_sample_length(formats, layout[0], layout[1]);
	p->_tileSample = sample > 0 ? (uint32_t)sample : 0;
	vk_tile_sample_keep(objc_getAssociatedObject(d, k_tile_ask), p->_tileSample);
	p->_tileSamples = (uint32_t)(d.rasterSampleCount ?: 1);
	p.label = vk_desc_label(d);
	VKTRACE("tile render pipeline %llu: %s", id_, [tf name].UTF8String);
	return (id<MTLRenderPipelineState>)p;
}
- (void)newRenderPipelineStateWithTileDescriptor:(MTLTileRenderPipelineDescriptor*)d options:(MTLPipelineOption)o
	completionHandler:(MTLNewRenderPipelineStateWithReflectionCompletionHandler)h {
	NSError* e = nil;
	id<MTLRenderPipelineState> p = [self newRenderPipelineStateWithTileDescriptor:d options:o reflection:NULL error:&e];
	h(p, nil, e);
	[p release];
}

- (void)getDefaultSamplePositions:(MTLSamplePosition*)p count:(NSUInteger)n {
	for (NSUInteger i = 0; i < n; i++) p[i] = MTLSamplePositionMake(0.5f, 0.5f);
}
@end

// ---------------------------------------------------------------------------------------------------------
// Indirect command buffers (MTLIndirectCommandBuffer), encoded on the CPU
//
// mtlvk keeps each buffer's commands (VKMTL_ICB_NEW / _ENCODE / _RESET) and replays them as ordinary encoder commands
// where an encoder executes them (VKMTL_C_RE_EXECUTE_ICB / VKMTL_C_CS_EXECUTE_ICB; linux/mtlvk/src/conn/icb.rs), so a
// replayed draw takes the same path as a direct one. Each encoding call is queued here and goes to mtlvk as one
// VKMTL_ICB_ENCODE batch before the next message of any kind (vk_icb_flush from vk_send_seq): a commit that executes
// the buffer always follows its encodings. Calls this shim does not carry (patches, mesh, attribute strides,
// imageblocks, unknown selectors) are sent as VKMTL_C_ICB_REFUSE: executing that command fails the command buffer,
// it is never skipped. GPU encoding (a kernel writing a command_buffer: the native build) goes through gpuResourceID
// (VKMTL_ICB_GPU) and the argument encoder's pipeline state and buffer setters (VKICB below); mtlvk refuses it at
// pipeline creation where it cannot, and the plain build for a buffer with commands encoded on the CPU.

static pthread_mutex_t g_icb_lock = PTHREAD_MUTEX_INITIALIZER;
static wbuf g_icb_pending;       // {u64 icb, u32 index, u32 kind, u32 size, body} entries
static uint32_t g_icb_npending;

static void vk_icb_flush(void) {
	pthread_mutex_lock(&g_icb_lock);
	if (g_icb_npending) {
		wbuf b = { 0 };
		wb_u32(&b, g_icb_npending); wb_u32(&b, 0);
		wb_put(&b, g_icb_pending.p, g_icb_pending.n);
		g_icb_pending.n = 0; g_icb_npending = 0;
		// under g_icb_lock: batches reach mtlvk in the order they were queued
		vk_send_seq(VKMTL_ICB_ENCODE, 0, b.p, (uint32_t)b.n, -1);
		free(b.p);
	}
	pthread_mutex_unlock(&g_icb_lock);
}

static void vk_icb_queue(uint64_t icb, NSUInteger index, uint32_t kind, const void* d, uint32_t n) {
	pthread_mutex_lock(&g_icb_lock);
	wb_u64(&g_icb_pending, icb); wb_u32(&g_icb_pending, (uint32_t)index); wb_u32(&g_icb_pending, kind);
	wb_u32(&g_icb_pending, n); if (n) wb_put(&g_icb_pending, d, n);
	g_icb_npending++;
	BOOL big = g_icb_pending.n >= (1u << 20);
	pthread_mutex_unlock(&g_icb_lock);
	if (big) vk_icb_flush();
}

@interface VKMTLIndirectCommandBuffer : VKMTLResource {
@public
	MTLIndirectCommandType _types;
	NSUInteger _count;
	NSMutableSet* _held;          // what its commands name (pipeline states, buffers): alive while it is
	pthread_mutex_t _hlock;
	uint64_t _gpuRid;             // gpuResourceID (VKMTL_ICB_GPU), once asked
}
@end

static BOOL vk_is_icb(id r) { return [r isKindOfClass:[VKMTLIndirectCommandBuffer class]]; }

// One command of a buffer (Metal hands out such objects; each call here is one queued encoding)
@interface VKMTLIndirectCommand : NSObject {
@public
	VKMTLIndirectCommandBuffer* _icb;
	NSUInteger _index;
}
- (void)vkRefuse:(const char*)what;
- (void)setBarrier;
- (void)clearBarrier;
@end

@implementation VKMTLIndirectCommandBuffer
- (void)dealloc {
	// OBJ_DEL (VKMTLResource) must not overtake queued encodings of this buffer: vk_send_seq flushes them first
	[_held release];
	pthread_mutex_destroy(&_hlock);
	[super dealloc];
}
- (NSUInteger)size { return _count; }
- (NSUInteger)allocatedSize { return _count * 64; }
- (void)vkHold:(id)o {
	if (!o) return;
	pthread_mutex_lock(&_hlock);
	[_held addObject:o];
	pthread_mutex_unlock(&_hlock);
}
// keeps everything its commands name for the command buffer that executes it (and its argument buffers' reach)
- (void)vkKeepIn:(VKMTLCommandBuffer*)cb {
	[cb keep:self];
	pthread_mutex_lock(&_hlock);
	for (id o in _held) [cb keep:o];
	pthread_mutex_unlock(&_hlock);
}
- (void)resetWithRange:(NSRange)r {
	uint64_t c[3] = { _vkid, r.location, r.length };
	vk_send(VKMTL_ICB_RESET, c, sizeof(c));
}
- (id)vkCommandAt:(NSUInteger)i class:(Class)k {
	if (i >= _count) VKLOG("indirect command %lu of a buffer of %lu: refused on execution", (unsigned long)i, (unsigned long)_count);
	VKMTLIndirectCommand* c = [[k alloc] init];
	c->_icb = [self retain];
	c->_index = i;
	return [c autorelease];
}
- (id<MTLIndirectRenderCommand>)indirectRenderCommandAtIndex:(NSUInteger)i {
	return [self vkCommandAt:i class:objc_getClass("VKMTLIndirectRenderCommand")];
}
- (id<MTLIndirectComputeCommand>)indirectComputeCommandAtIndex:(NSUInteger)i {
	return [self vkCommandAt:i class:objc_getClass("VKMTLIndirectComputeCommand")];
}
@end

@implementation VKMTLIndirectCommand
- (void)dealloc { [_icb release]; [super dealloc]; }
- (void)vkPut:(uint32_t)kind data:(const void*)d size:(uint32_t)n { vk_icb_queue(_icb->_vkid, _index, kind, d, n); }
- (void)vkRefuse:(const char*)what {
	VKLOG("indirect command %lu: %s: not carried (executing it fails)", (unsigned long)_index, what);
	wbuf b = { 0 };
	uint32_t n = (uint32_t)strlen(what);
	wb_u32(&b, n); wb_put(&b, what, n);
	[self vkPut:VKMTL_C_ICB_REFUSE data:b.p size:(uint32_t)b.n];
	free(b.p);
}
- (void)reset { [self vkPut:VKMTL_C_ICB_RESET_CMD data:NULL size:0]; }
- (void)setBarrier { [self vkPut:VKMTL_C_CS_BARRIER data:NULL size:0]; }
- (void)clearBarrier { [self vkPut:VKMTL_C_ICB_CLEAR_BARRIER data:NULL size:0]; }
// anything else Metal's command protocols have: refused, never a silent no-op
- (NSMethodSignature*)methodSignatureForSelector:(SEL)sel {
	NSMethodSignature* s = [super methodSignatureForSelector:sel];
	if (s) return s;
	const char* protos[] = { "MTLIndirectRenderCommand", "MTLIndirectComputeCommand" };
	for (int i = 0; i < 2; i++) {
		Protocol* p = objc_getProtocol(protos[i]);
		struct objc_method_description d = p ? protocol_getMethodDescription(p, sel, YES, YES) : (struct objc_method_description){ 0 };
		if (!d.types && p) d = protocol_getMethodDescription(p, sel, NO, YES);
		if (d.types) return [NSMethodSignature signatureWithObjCTypes:d.types];
	}
	return [NSMethodSignature signatureWithObjCTypes:"v@:"];
}
- (void)forwardInvocation:(NSInvocation*)inv {
	char what[160];
	snprintf(what, sizeof(what), "-[MTLIndirect*Command %s]", sel_getName(inv.selector));
	[self vkRefuse:what];
	NSUInteger n = inv.methodSignature.methodReturnLength;
	if (n) { void* z = calloc(1, n); [inv setReturnValue:z]; free(z); }
}
@end

@interface VKMTLIndirectRenderCommand : VKMTLIndirectCommand
@end
@implementation VKMTLIndirectRenderCommand
- (void)setRenderPipelineState:(id<MTLRenderPipelineState>)p {
	uint64_t c = vid(p);
	[_icb vkHold:p];
	[self vkPut:VKMTL_C_RE_PIPELINE data:&c size:8];
}
- (void)vkBuffer:(id<MTLBuffer>)b offset:(NSUInteger)o stage:(uint32_t)st index:(NSUInteger)i {
	struct { uint64_t b, o; uint32_t st, i; } c = { vid(b), o, st, (uint32_t)i };
	[_icb vkHold:b];
	[self vkPut:VKMTL_C_RE_BUFFER data:&c size:sizeof(c)];
}
- (void)setVertexBuffer:(id<MTLBuffer>)b offset:(NSUInteger)o atIndex:(NSUInteger)i { [self vkBuffer:b offset:o stage:0 index:i]; }
- (void)setFragmentBuffer:(id<MTLBuffer>)b offset:(NSUInteger)o atIndex:(NSUInteger)i { [self vkBuffer:b offset:o stage:1 index:i]; }
- (void)setVertexBuffer:(id<MTLBuffer>)b offset:(NSUInteger)o attributeStride:(NSUInteger)s atIndex:(NSUInteger)i {
	(void)b; (void)o; (void)s; (void)i; [self vkRefuse:"setVertexBuffer:offset:attributeStride:atIndex: (dynamic attribute stride)"];
}
- (void)drawPrimitives:(MTLPrimitiveType)t vertexStart:(NSUInteger)s vertexCount:(NSUInteger)n instanceCount:(NSUInteger)ic
	baseInstance:(NSUInteger)bi {
	uint32_t c[6] = { (uint32_t)t, (uint32_t)s, (uint32_t)n, (uint32_t)ic, (uint32_t)bi, 0 };
	[self vkPut:VKMTL_C_RE_DRAW data:c size:sizeof(c)];
}
- (void)drawIndexedPrimitives:(MTLPrimitiveType)t indexCount:(NSUInteger)n indexType:(MTLIndexType)it indexBuffer:(id<MTLBuffer>)b
	indexBufferOffset:(NSUInteger)o instanceCount:(NSUInteger)ic baseVertex:(NSInteger)bv baseInstance:(NSUInteger)bi {
	struct { uint32_t t, n, it, i; uint64_t b, o; int32_t bv; uint32_t bi; } c =
		{ (uint32_t)t, (uint32_t)n, (uint32_t)it, (uint32_t)ic, vid(b), o, (int32_t)bv, (uint32_t)bi };
	[_icb vkHold:b];
	[self vkPut:VKMTL_C_RE_DRAW_INDEXED data:&c size:sizeof(c)];
}
- (void)setCullMode:(MTLCullMode)m { uint32_t c[2] = { (uint32_t)m, 0 }; [self vkPut:VKMTL_C_RE_CULL data:c size:8]; }
- (void)setFrontFacingWinding:(MTLWinding)w { uint32_t c[2] = { (uint32_t)w, 0 }; [self vkPut:VKMTL_C_RE_WINDING data:c size:8]; }
- (void)setTriangleFillMode:(MTLTriangleFillMode)m { uint32_t c[2] = { (uint32_t)m, 0 }; [self vkPut:VKMTL_C_RE_FILL data:c size:8]; }
- (void)setDepthClipMode:(MTLDepthClipMode)m { uint32_t c[2] = { (uint32_t)m, 0 }; [self vkPut:VKMTL_C_RE_DEPTH_CLIP data:c size:8]; }
- (void)setDepthBias:(float)b slopeScale:(float)s clamp:(float)cl {
	struct { float b, s, cl; uint32_t pad; } c = { b, s, cl, 0 };
	[self vkPut:VKMTL_C_RE_DEPTH_BIAS data:&c size:sizeof(c)];
}
- (void)setDepthStencilState:(id<MTLDepthStencilState>)d {
	uint64_t c = vid(d);
	[_icb vkHold:d];
	[self vkPut:VKMTL_C_RE_DSS data:&c size:8];
}
@end

@interface VKMTLIndirectComputeCommand : VKMTLIndirectCommand
@end
@implementation VKMTLIndirectComputeCommand
- (void)setComputePipelineState:(id<MTLComputePipelineState>)p {
	uint64_t c = vid(p);
	[_icb vkHold:p];
	[self vkPut:VKMTL_C_CS_PIPELINE data:&c size:8];
}
- (void)setKernelBuffer:(id<MTLBuffer>)b offset:(NSUInteger)o atIndex:(NSUInteger)i {
	uint64_t c[3] = { vid(b), o, (uint32_t)i };
	[_icb vkHold:b];
	[self vkPut:VKMTL_C_CS_BUFFER data:c size:sizeof(c)];
}
- (void)setKernelBuffer:(id<MTLBuffer>)b offset:(NSUInteger)o attributeStride:(NSUInteger)s atIndex:(NSUInteger)i {
	(void)b; (void)o; (void)s; (void)i; [self vkRefuse:"setKernelBuffer:offset:attributeStride:atIndex: (dynamic attribute stride)"];
}
- (void)setThreadgroupMemoryLength:(NSUInteger)n atIndex:(NSUInteger)i {
	uint32_t c[2] = { (uint32_t)n, (uint32_t)i };
	[self vkPut:VKMTL_C_CS_TGMEM data:c size:sizeof(c)];
}
- (void)setStageInRegion:(MTLRegion)r {
	uint64_t c[6] = { r.origin.x, r.origin.y, r.origin.z, r.size.width, r.size.height, r.size.depth };
	[self vkPut:VKMTL_C_CS_STAGE_IN_REGION data:c size:sizeof(c)];
}
- (void)setImageblockWidth:(NSUInteger)w height:(NSUInteger)h { (void)w; (void)h; [self vkRefuse:"setImageblockWidth:height:"]; }
- (void)vkDispatch:(uint32_t)kind grid:(MTLSize)g group:(MTLSize)t {
	struct { uint32_t kind, pad; uint64_t g[3], t[3]; } c = { kind, 0, { g.width, g.height, g.depth }, { t.width, t.height, t.depth } };
	[self vkPut:VKMTL_C_CS_DISPATCH data:&c size:sizeof(c)];
}
- (void)concurrentDispatchThreadgroups:(MTLSize)g threadsPerThreadgroup:(MTLSize)t { [self vkDispatch:1 grid:g group:t]; }
- (void)concurrentDispatchThreads:(MTLSize)g threadsPerThreadgroup:(MTLSize)t { [self vkDispatch:0 grid:g group:t]; }
@end

// A buffer of `n` commands as `ds` describes (+1), or nil and mtlvk's reason in *err
static VKMTLIndirectCommandBuffer* vk_icb_make(const vkmtl_icbdesc* ds, NSUInteger n, MTLResourceOptions o, NSError** err) {
	if (!g_vk_icb) {
		static const char m[] = "mtlvk takes no indirect command buffers";
		if (err) *err = vk_error(@"MTLIndirectCommandBuffer", 1, m, sizeof(m) - 1);
		return nil;
	}
	uint64_t id_ = vk_new_id();
	wbuf b = { 0 };
	wb_u64(&b, id_); wb_put(&b, ds, sizeof(*ds));
	uint32_t rs = 0;
	char* r = vk_call(VKMTL_ICB_NEW, b.p, (uint32_t)b.n, &rs);
	free(b.p);
	int32_t st = -1;
	if (r && rs >= 16) memcpy(&st, r, 4);
	if (st != 0) {
		NSError* e = vk_reply_error(@"MTLIndirectCommandBuffer", 1, r, rs, 16);
		free(r);
		if (err) *err = e;
		return nil;
	}
	free(r);
	VKMTLIndirectCommandBuffer* icb = [[VKMTLIndirectCommandBuffer alloc] init];
	icb->_vkid = id_;
	icb->_options = o;
	icb->_types = ds->commandTypes;
	icb->_count = n;
	icb->_held = [[NSMutableSet alloc] init];
	pthread_mutex_init(&icb->_hlock, NULL);
	VKTRACE("indirect command buffer %llu: types %#x inherit %#x, %lu commands", id_, ds->commandTypes, ds->inherit, (unsigned long)n);
	return icb;
}

@implementation VKMTLDevice (VKICB)
- (id<MTLIndirectCommandBuffer>)newIndirectCommandBufferWithDescriptor:(MTLIndirectCommandBufferDescriptor*)d
	maxCommandCount:(NSUInteger)n options:(MTLResourceOptions)o {
	if (!g_vk_icb) { VKLOG("newIndirectCommandBufferWithDescriptor: mtlvk takes no indirect command buffers"); return nil; }
	vkmtl_icbdesc ds;
	memset(&ds, 0, sizeof(ds));
	ds.commandTypes = (uint32_t)d.commandTypes;
	// properties a descriptor of an older SDK lacks: inherited (no command can set them)
#define VK_ICB_FLAG(sel, bit, dflt) \
	if ([d respondsToSelector:@selector(sel)] ? ((BOOL (*)(id, SEL))objc_msgSend)(d, @selector(sel)) : (dflt)) ds.inherit |= (bit)
	VK_ICB_FLAG(inheritPipelineState, VKMTL_ICB_INHERIT_PIPELINE, NO);
	VK_ICB_FLAG(inheritBuffers, VKMTL_ICB_INHERIT_BUFFERS, NO);
	VK_ICB_FLAG(inheritDepthStencilState, VKMTL_ICB_INHERIT_DEPTH_STENCIL, YES);
	VK_ICB_FLAG(inheritDepthBias, VKMTL_ICB_INHERIT_DEPTH_BIAS, YES);
	VK_ICB_FLAG(inheritCullMode, VKMTL_ICB_INHERIT_CULL, YES);
	VK_ICB_FLAG(inheritDepthClipMode, VKMTL_ICB_INHERIT_DEPTH_CLIP, YES);
	VK_ICB_FLAG(inheritFrontFacingWinding, VKMTL_ICB_INHERIT_WINDING, YES);
	VK_ICB_FLAG(inheritTriangleFillMode, VKMTL_ICB_INHERIT_FILL, YES);
#undef VK_ICB_FLAG
#define VK_ICB_COUNT(sel) ([d respondsToSelector:@selector(sel)] ? (uint32_t)((NSUInteger (*)(id, SEL))objc_msgSend)(d, @selector(sel)) : 0)
#define VK_ICB_BOOL(sel) ([d respondsToSelector:@selector(sel)] && ((BOOL (*)(id, SEL))objc_msgSend)(d, @selector(sel)))
	ds.maxVertexBufferBindCount = VK_ICB_COUNT(maxVertexBufferBindCount);
	ds.maxFragmentBufferBindCount = VK_ICB_COUNT(maxFragmentBufferBindCount);
	ds.maxKernelBufferBindCount = VK_ICB_COUNT(maxKernelBufferBindCount);
	ds.maxKernelThreadgroupMemoryBindCount = VK_ICB_COUNT(maxKernelThreadgroupMemoryBindCount);
	if (VK_ICB_BOOL(supportRayTracing)) ds.flags |= VKMTL_ICB_FLAG_RAY_TRACING;
	if (VK_ICB_BOOL(supportDynamicAttributeStride)) ds.flags |= VKMTL_ICB_FLAG_DYNAMIC_STRIDE;
	if (VK_ICB_BOOL(supportColorAttachmentMapping)) ds.flags |= VKMTL_ICB_FLAG_COLOR_MAP;
	if (VK_ICB_COUNT(maxObjectBufferBindCount) || VK_ICB_COUNT(maxMeshBufferBindCount) || VK_ICB_COUNT(maxObjectThreadgroupMemoryBindCount))
		ds.flags |= VKMTL_ICB_FLAG_MESH_BINDS;
#undef VK_ICB_COUNT
#undef VK_ICB_BOOL
	ds.maxCommandCount = n > UINT32_MAX ? UINT32_MAX : (uint32_t)n;
	ds.resourceOptions = o;
	NSError* e = nil;
	VKMTLIndirectCommandBuffer* icb = vk_icb_make(&ds, n, o, &e);
	if (!icb)
		VKLOG("indirect command buffer (types %#x, %lu commands): mtlvk refused: %s", ds.commandTypes, (unsigned long)n,
			e.localizedDescription.UTF8String);
	return (id<MTLIndirectCommandBuffer>)icb;
}
@end

@interface VKMTLRenderCommandEncoder (VKICBPrivate)
- (void)cmd:(uint32_t)kind data:(const void*)d size:(uint32_t)n;
- (void)vkTexture:(id<MTLTexture>)t stage:(uint32_t)st index:(NSUInteger)i;
- (void)vkSampler:(id<MTLSamplerState>)s stage:(uint32_t)st index:(NSUInteger)i lod:(BOOL)lod min:(float)mn max:(float)mx;
// VKMesh's, for the simulator client's mesh stream
- (void)vkMeshBuffer:(id<MTLBuffer>)b offset:(NSUInteger)o stage:(uint32_t)st index:(NSUInteger)i;
- (void)vkMeshBufferOffset:(NSUInteger)o stage:(uint32_t)st index:(NSUInteger)i;
- (void)vkMeshBytes:(const void*)p length:(NSUInteger)n stage:(uint32_t)st index:(NSUInteger)i;
- (void)vkRefuse:(const char*)text;
- (void)drawMeshThreadgroups:(MTLSize)g threadsPerObjectThreadgroup:(MTLSize)o threadsPerMeshThreadgroup:(MTLSize)m;
- (void)drawMeshThreads:(MTLSize)t threadsPerObjectThreadgroup:(MTLSize)o threadsPerMeshThreadgroup:(MTLSize)m;
- (void)drawMeshThreadgroupsWithIndirectBuffer:(id<MTLBuffer>)ib indirectBufferOffset:(NSUInteger)io
	threadsPerObjectThreadgroup:(MTLSize)o threadsPerMeshThreadgroup:(MTLSize)m;
@end

@implementation VKMTLRenderCommandEncoder (VKICB)
- (void)executeCommandsInBuffer:(id<MTLIndirectCommandBuffer>)icb withRange:(NSRange)r {
	if (!vk_is_icb(icb)) { VKLOG("executeCommandsInBuffer: not our indirect command buffer"); return; }
	[(VKMTLIndirectCommandBuffer*)icb vkKeepIn:_cb];
	uint64_t c[3] = { vid(icb), r.location, r.length };
	[self cmd:VKMTL_C_RE_EXECUTE_ICB data:c size:sizeof(c)];
}
- (void)executeCommandsInBuffer:(id<MTLIndirectCommandBuffer>)icb indirectBuffer:(id<MTLBuffer>)ib indirectBufferOffset:(NSUInteger)o {
	if (!vk_is_icb(icb)) { VKLOG("executeCommandsInBuffer: not our indirect command buffer"); return; }
	[(VKMTLIndirectCommandBuffer*)icb vkKeepIn:_cb];
	[_cb keep:ib];
	uint64_t c[3] = { vid(icb), vid(ib), o };
	[self cmd:VKMTL_C_RE_EXECUTE_ICB_INDIRECT data:c size:sizeof(c)];
}
@end

@implementation VKMTLComputeCommandEncoder (VKICB)
- (void)executeCommandsInBuffer:(id<MTLIndirectCommandBuffer>)icb withRange:(NSRange)r {
	if (!vk_is_icb(icb)) { VKLOG("executeCommandsInBuffer: not our indirect command buffer"); return; }
	[(VKMTLIndirectCommandBuffer*)icb vkKeepIn:_cb];
	uint64_t c[3] = { vid(icb), r.location, r.length };
	[_cb addCommand:VKMTL_C_CS_EXECUTE_ICB data:c size:sizeof(c)];
}
- (void)executeCommandsInBuffer:(id<MTLIndirectCommandBuffer>)icb indirectBuffer:(id<MTLBuffer>)ib indirectBufferOffset:(NSUInteger)o {
	if (!vk_is_icb(icb)) { VKLOG("executeCommandsInBuffer: not our indirect command buffer"); return; }
	[(VKMTLIndirectCommandBuffer*)icb vkKeepIn:_cb];
	[_cb keep:ib];
	uint64_t c[3] = { vid(icb), vid(ib), o };
	[_cb addCommand:VKMTL_C_CS_EXECUTE_ICB_INDIRECT data:c size:sizeof(c)];
}
@end

@implementation VKMTLBlitCommandEncoder (VKICB)
- (void)resetCommandsInBuffer:(id<MTLIndirectCommandBuffer>)icb withRange:(NSRange)r {
	if (!vk_is_icb(icb)) return;
	[_cb keep:icb];
	uint64_t c[3] = { vid(icb), r.location, r.length };
	[_cb addCommand:VKMTL_C_ICB_BLIT_RESET data:c size:sizeof(c)];
}
- (void)copyIndirectCommandBuffer:(id<MTLIndirectCommandBuffer>)src sourceRange:(NSRange)r
	destination:(id<MTLIndirectCommandBuffer>)dst destinationIndex:(NSUInteger)di {
	if (!vk_is_icb(src) || !vk_is_icb(dst)) return;
	[(VKMTLIndirectCommandBuffer*)src vkKeepIn:_cb];
	[_cb keep:dst];
	// the copies' references live as long as the destination too
	pthread_mutex_lock(&((VKMTLIndirectCommandBuffer*)src)->_hlock);
	NSArray* held = [((VKMTLIndirectCommandBuffer*)src)->_held allObjects];
	pthread_mutex_unlock(&((VKMTLIndirectCommandBuffer*)src)->_hlock);
	for (id o in held) [(VKMTLIndirectCommandBuffer*)dst vkHold:o];
	uint64_t c[5] = { vid(src), r.location, r.length, vid(dst), di };
	[_cb addCommand:VKMTL_C_ICB_BLIT_COPY data:c size:sizeof(c)];
}
// Metal: the optimized range executes as before (only redundant state goes): nothing for mtlvk to change
- (void)optimizeIndirectCommandBuffer:(id<MTLIndirectCommandBuffer>)icb withRange:(NSRange)r { (void)icb; (void)r; }
@end

// Resource IDs for kernels that encode indirect command buffers (native AGX build: linux/mtlvk/src/conn/icbgpu.rs).
// mtlvk's, asked once each (VKMTL_ICB_GPU, VKMTL_PSO_RID); 0 and the reason where it refuses (a buffer with commands
// encoded on the CPU, the plain build).
static pthread_mutex_t g_icb_rid_lock = PTHREAD_MUTEX_INITIALIZER;
static uint64_t vk_icb_rid_call(uint32_t op, const void* req, uint32_t n, uint64_t* cache, NSString** why) {
	pthread_mutex_lock(&g_icb_rid_lock);
	uint64_t had = *cache;
	pthread_mutex_unlock(&g_icb_rid_lock);
	if (had) return had;
	if (!g_vk_icb) { if (why) *why = @"mtlvk takes no indirect command buffers"; return 0; }
	uint32_t rs = 0;
	char* r = vk_call(op, req, n, &rs);
	int32_t st = -1;
	uint64_t rid = 0;
	if (r && rs >= 16) { memcpy(&st, r, 4); memcpy(&rid, r + 8, 8); }
	if (st != 0 || !rid) {
		if (why) *why = vk_reply_error(@"MTLIndirectCommandBuffer", 1, r, rs, 16).localizedDescription;
		free(r);
		return 0;
	}
	free(r);
	pthread_mutex_lock(&g_icb_rid_lock);
	*cache = rid;
	pthread_mutex_unlock(&g_icb_rid_lock);
	return rid;
}

@implementation VKMTLIndirectCommandBuffer (VKICBGPU)
- (uint64_t)vkGpuID:(NSString**)why { return vk_icb_rid_call(VKMTL_ICB_GPU, &_vkid, 8, &_gpuRid, why); }
- (MTLResourceID)gpuResourceID {
	NSString* why = nil;
	MTLResourceID r;
	r._impl = [self vkGpuID:&why];
	if (why) VKLOG("gpuResourceID of indirect command buffer %llu: %s", _vkid, why.UTF8String);
	return r;
}
@end

@implementation VKMTLComputePipelineState (VKICB)
- (uint64_t)vkIcbID:(NSString**)why {
	struct { uint64_t id; uint32_t kind, pad; } c = { _vkid, 0, 0 };
	return vk_icb_rid_call(VKMTL_PSO_RID, &c, sizeof(c), &_icbRid, why);
}
@end

@implementation VKMTLRenderPipelineState (VKICB)
- (uint64_t)vkIcbID:(NSString**)why {
	struct { uint64_t id; uint32_t kind, pad; } c = { _vkid, 1, 0 };
	return vk_icb_rid_call(VKMTL_PSO_RID, &c, sizeof(c), &_icbRid, why);
}
@end

@interface VKMTLArgumentEncoder (VKICBPrivate)
- (void)put:(uint64_t)v reaching:(id)r atIndex:(NSUInteger)i;
@end

// An argument buffer's indirect command buffer or pipeline state: its resource ID (as above), which the encoding
// kernel reads. 0 where there is none; the reason in *why where mtlvk refuses one.
static void vk_arg_icb_put(VKMTLArgumentEncoder* e, NSUInteger i, id o, BOOL icb, NSString** why) {
	uint64_t rid = 0;
	if (icb && vk_is_icb(o)) rid = [(VKMTLIndirectCommandBuffer*)o vkGpuID:why];
	else if (!icb && [o respondsToSelector:@selector(vkIcbID:)]) rid = ((uint64_t (*)(id, SEL, NSString**))objc_msgSend)(o, @selector(vkIcbID:), why);
	else if (o && why) *why = [NSString stringWithFormat:@"a %s, not one of metalhostd's", object_getClassName(o)];
	[e put:rid reaching:nil atIndex:i];
}

@implementation VKMTLArgumentEncoder (VKICB)
- (void)vkICBPut:(id)o atIndex:(NSUInteger)i icb:(BOOL)icb {
	NSString* why = nil;
	vk_arg_icb_put(self, i, o, icb, &why);
	if (why) VKLOG("argument encoder: index %lu: %s", (unsigned long)i, why.UTF8String);
}
- (void)setIndirectCommandBuffer:(id<MTLIndirectCommandBuffer>)b atIndex:(NSUInteger)i { [self vkICBPut:b atIndex:i icb:YES]; }
- (void)setIndirectCommandBuffers:(const id<MTLIndirectCommandBuffer> __unsafe_unretained*)b withRange:(NSRange)r {
	for (NSUInteger k = 0; k < r.length; k++) [self vkICBPut:b[k] atIndex:r.location + k icb:YES];
}
- (void)setRenderPipelineState:(id<MTLRenderPipelineState>)p atIndex:(NSUInteger)i { [self vkICBPut:p atIndex:i icb:NO]; }
- (void)setRenderPipelineStates:(const id<MTLRenderPipelineState> __unsafe_unretained*)p withRange:(NSRange)r {
	for (NSUInteger k = 0; k < r.length; k++) [self vkICBPut:p[k] atIndex:r.location + k icb:NO];
}
- (void)setComputePipelineState:(id<MTLComputePipelineState>)p atIndex:(NSUInteger)i { [self vkICBPut:p atIndex:i icb:NO]; }
- (void)setComputePipelineStates:(const id<MTLComputePipelineState> __unsafe_unretained*)p withRange:(NSRange)r {
	for (NSUInteger k = 0; k < r.length; k++) [self vkICBPut:p[k] atIndex:r.location + k icb:NO];
}
@end

// ---------------------------------------------------------------------------------------------------------
// Indirect command buffers from the simulator client (host/simshim/compat/simshim_icbwire.h, simshim_icb.m)
//
// The simulator runtime makes none and MetalSerializer's host side reads none of their commands. libsimshim makes them
// through operations of its own (XI_OP_*) on the resource connection, taken here before MetalSerializer's
// deserializer (which has no such type): each buffer is one of the VKMTL buffers above, kept in the deserializer's
// object map as a buffer, under the reference the client then names it by. Its executes and blit commands are read
// here: the render decoder's two execute handlers (MetalSerializer's are empty and leave their payload in the stream),
// and the compute and blit decoders' segments in pieces around the commands they do not know (libsimshim's compute
// executes, MetalSerializer's blit copy, optimize and reset). A reference that names no buffer here is executed as
// buffer 0, which mtlvk fails the command buffer on: never skipped.

static SEL g_xi_get_buffer, g_xi_get_rps, g_xi_get_cps, g_xi_get_dss, g_xi_get_ae, g_xi_register_buffer, g_xi_read_command;
static ptrdiff_t g_xi_it_buffer = -1, g_xi_it_offset = -1, g_xi_it_length = -1;
static ptrdiff_t g_xi_re_deser = -1, g_xi_re_enc = -1, g_xi_ce_deser = -1, g_xi_ce_enc = -1, g_xi_be_deser = -1, g_xi_be_enc = -1;

// The deserializer's object for a reference: nil for 0 and for one it does not have (its hash delegate raises then)
static __thread vkmtl_fault_note t_raised;  // what this thread's replay raised last (vk_segments)
static id vk_xi_obj(id deser, SEL get, uint32_t ref) {
	if (!ref) return nil;
	@try {
		return ((id (*)(id, SEL, uint32_t))objc_msgSend)(deser, get, ref);
	} @catch (NSException* e) {
		vkmtl_fault_forget(&t_raised);
		return nil;
	}
}

static VKMTLIndirectCommandBuffer* vk_xi_icb(id deser, uint32_t ref) {
	id o = vk_xi_obj(deser, g_xi_get_buffer, ref);
	return vk_is_icb(o) ? (VKMTLIndirectCommandBuffer*)o : nil;
}

static int vk_xi_fail(char* why, size_t cap, const char* fmt, ...) __attribute__((format(printf, 3, 4)));
static int vk_xi_fail(char* why, size_t cap, const char* fmt, ...) {
	va_list ap;
	va_start(ap, fmt);
	vsnprintf(why, cap, fmt, ap);
	va_end(ap);
	return -1;
}

static int vk_xi_new(id deser, const uint8_t* p, uint64_t n, struct xi_reply* r, char* why, size_t cap) {
	struct xi_new x;
	if (n < sizeof(x)) return vk_xi_fail(why, cap, "a truncated indirect command buffer descriptor");
	memcpy(&x, p, sizeof(x));
	vkmtl_icbdesc ds;
	memset(&ds, 0, sizeof(ds));
	ds.commandTypes = x.commandTypes;
	ds.inherit = x.inherit;
	ds.flags = x.flags;
	ds.maxVertexBufferBindCount = x.maxVertexBufferBindCount;
	ds.maxFragmentBufferBindCount = x.maxFragmentBufferBindCount;
	ds.maxKernelBufferBindCount = x.maxKernelBufferBindCount;
	ds.maxKernelThreadgroupMemoryBindCount = x.maxKernelThreadgroupMemoryBindCount;
	ds.maxCommandCount = x.maxCommandCount > UINT32_MAX ? UINT32_MAX : (uint32_t)x.maxCommandCount;
	ds.resourceOptions = x.options;
	NSError* e = nil;
	VKMTLIndirectCommandBuffer* icb = vk_icb_make(&ds, (NSUInteger)x.maxCommandCount, (MTLResourceOptions)x.options, &e);
	if (!icb) return vk_xi_fail(why, cap, "%s", e.localizedDescription.UTF8String ?: "mtlvk refused it");
	r->ref = ((uint32_t (*)(id, SEL, uint32_t, id))objc_msgSend)(deser, g_xi_register_buffer, x.ref, icb);
	r->value = icb->_count;
	[icb release];  // the object map holds it
	if (!r->ref) return vk_xi_fail(why, cap, "MetalSerializer's deserializer kept no reference to it");
	return 0;
}

// One encoding call (simshim_icbwire.h, checked whole) of command `index`, through the VKMTL command above
static void vk_xi_call(VKMTLIndirectCommandBuffer* icb, id deser, uint32_t index, uint32_t call, const uint8_t* d) {
	if (call == XI_RESET_RANGE) {
		struct xi_range c;
		memcpy(&c, d, sizeof(c));
		[icb resetWithRange:NSMakeRange(c.location, c.length)];
		return;
	}
	BOOL compute = call >= XI_COMPUTE_PIPELINE && call <= XI_CLEAR_BARRIER;
	VKMTLIndirectCommand* cmd = compute ? (VKMTLIndirectCommand*)[icb indirectComputeCommandAtIndex:index]
	                                    : (VKMTLIndirectCommand*)[icb indirectRenderCommandAtIndex:index];
	VKMTLIndirectRenderCommand* re = (VKMTLIndirectRenderCommand*)cmd;
	VKMTLIndirectComputeCommand* ce = (VKMTLIndirectComputeCommand*)cmd;
	struct xi_obj o;
	struct xi_buffer b;
	struct xi_value v;
	id x = nil;
	const char* missing = NULL;
	switch (call) {
	case XI_RENDER_PIPELINE:
	case XI_DEPTH_STENCIL:
	case XI_COMPUTE_PIPELINE:
		memcpy(&o, d, sizeof(o));
		x = vk_xi_obj(deser, call == XI_RENDER_PIPELINE ? g_xi_get_rps : call == XI_COMPUTE_PIPELINE ? g_xi_get_cps : g_xi_get_dss, o.ref);
		if (o.ref && !x) { missing = call == XI_DEPTH_STENCIL ? "depth stencil state" : "pipeline state"; break; }
		if (call == XI_RENDER_PIPELINE) [re setRenderPipelineState:x];
		else if (call == XI_COMPUTE_PIPELINE) [ce setComputePipelineState:x];
		else [re setDepthStencilState:x];
		return;
	case XI_VERTEX_BUFFER:
	case XI_FRAGMENT_BUFFER:
	case XI_KERNEL_BUFFER:
		memcpy(&b, d, sizeof(b));
		x = vk_xi_obj(deser, g_xi_get_buffer, b.ref);
		if (b.ref && !x) { missing = "buffer"; break; }
		if (call == XI_VERTEX_BUFFER) [re setVertexBuffer:x offset:b.offset atIndex:b.index];
		else if (call == XI_FRAGMENT_BUFFER) [re setFragmentBuffer:x offset:b.offset atIndex:b.index];
		else [ce setKernelBuffer:x offset:b.offset atIndex:b.index];
		return;
	case XI_DRAW: {
		struct xi_draw c;
		memcpy(&c, d, sizeof(c));
		[re drawPrimitives:c.primitive vertexStart:c.start vertexCount:c.count instanceCount:c.instances baseInstance:c.baseInstance];
		return;
	}
	case XI_DRAW_INDEXED: {
		struct xi_draw_indexed c;
		memcpy(&c, d, sizeof(c));
		x = vk_xi_obj(deser, g_xi_get_buffer, c.ref);
		if (!x) { missing = "index buffer"; break; }
		[re drawIndexedPrimitives:c.primitive indexCount:c.count indexType:c.indexType indexBuffer:x indexBufferOffset:c.offset
			instanceCount:c.instances baseVertex:c.baseVertex baseInstance:c.baseInstance];
		return;
	}
	case XI_CULL: memcpy(&v, d, sizeof(v)); [re setCullMode:v.value]; return;
	case XI_WINDING: memcpy(&v, d, sizeof(v)); [re setFrontFacingWinding:v.value]; return;
	case XI_FILL: memcpy(&v, d, sizeof(v)); [re setTriangleFillMode:v.value]; return;
	case XI_DEPTH_CLIP: memcpy(&v, d, sizeof(v)); [re setDepthClipMode:v.value]; return;
	case XI_DEPTH_BIAS: {
		struct xi_depth_bias c;
		memcpy(&c, d, sizeof(c));
		[re setDepthBias:c.bias slopeScale:c.slope clamp:c.clamp];
		return;
	}
	case XI_TG_MEMORY: {
		struct xi_tg_memory c;
		memcpy(&c, d, sizeof(c));
		[ce setThreadgroupMemoryLength:c.length atIndex:c.index];
		return;
	}
	case XI_STAGE_IN: {
		struct xi_region c;
		memcpy(&c, d, sizeof(c));
		[ce setStageInRegion:MTLRegionMake3D(c.origin[0], c.origin[1], c.origin[2], c.size[0], c.size[1], c.size[2])];
		return;
	}
	case XI_DISPATCH_THREADGROUPS:
	case XI_DISPATCH_THREADS: {
		struct xi_dispatch c;
		memcpy(&c, d, sizeof(c));
		MTLSize g = MTLSizeMake(c.grid[0], c.grid[1], c.grid[2]), t = MTLSizeMake(c.group[0], c.group[1], c.group[2]);
		if (call == XI_DISPATCH_THREADS) [ce concurrentDispatchThreads:g threadsPerThreadgroup:t];
		else [ce concurrentDispatchThreadgroups:g threadsPerThreadgroup:t];
		return;
	}
	case XI_BARRIER: [cmd setBarrier]; return;  // of either kind of command
	case XI_CLEAR_BARRIER: [cmd clearBarrier]; return;
	case XI_RESET: [cmd reset]; return;
	case XI_REFUSE: {
		uint32_t len;
		memcpy(&len, d, 4);
		char t[512];
		snprintf(t, sizeof(t), "%.*s", (int)len, (const char*)d + sizeof(struct xi_refuse));
		[cmd vkRefuse:t];
		return;
	}
	}
	char t[160];
	snprintf(t, sizeof(t), "an encoding of the simulator client that names a %s metalhostd does not have", missing ? missing : "call");
	[cmd vkRefuse:t];
}

static int vk_xi_encode(id deser, const uint8_t* p, uint64_t n, char* why, size_t cap) {
	struct xi_encode h;
	if (n < sizeof(h)) return vk_xi_fail(why, cap, "a truncated indirect command buffer encoding");
	memcpy(&h, p, sizeof(h));
	const uint8_t* q = p + sizeof(h);
	uint64_t m = n - sizeof(h);
	if (!xi_entries_ok(q, m, h.count)) return vk_xi_fail(why, cap, "an encoding of indirect command buffer %u that does not hold together", h.ref);
	VKMTLIndirectCommandBuffer* icb = vk_xi_icb(deser, h.ref);
	if (!icb) return vk_xi_fail(why, cap, "metalhostd has no indirect command buffer %u", h.ref);
	uint64_t at = 0;
	for (uint32_t i = 0; i < h.count; i++) {
		struct xi_entry e;
		memcpy(&e, q + at, sizeof(e));
		@autoreleasepool { vk_xi_call(icb, deser, e.index, e.call, q + at + sizeof(e)); }
		at += sizeof(e) + e.size;
	}
	return 0;
}

static int vk_xi_args(id deser, const uint8_t* p, uint64_t n, char* why, size_t cap) {
	struct xi_args a;
	if (n < sizeof(a)) return vk_xi_fail(why, cap, "a truncated argument encoder call");
	memcpy(&a, p, sizeof(a));
	if (a.kind > XI_ARGS_COMPUTE || n - sizeof(a) < 4ull * a.count) return vk_xi_fail(why, cap, "an argument encoder call that does not hold together");
	id e = vk_xi_obj(deser, g_xi_get_ae, a.encoder);
	if (![e isKindOfClass:[VKMTLArgumentEncoder class]]) return vk_xi_fail(why, cap, "metalhostd has no argument encoder %u", a.encoder);
	SEL get = a.kind == XI_ARGS_ICB ? g_xi_get_buffer : a.kind == XI_ARGS_RENDER ? g_xi_get_rps : g_xi_get_cps;
	NSString* first = nil;
	for (uint32_t i = 0; i < a.count; i++) {
		uint32_t ref;
		memcpy(&ref, p + sizeof(a) + 4 * i, 4);
		id o = vk_xi_obj(deser, get, ref);
		NSString* w = nil;
		if (ref && !o) w = [NSString stringWithFormat:@"reference %u names nothing metalhostd has", ref];
		vk_arg_icb_put((VKMTLArgumentEncoder*)e, a.first + i, o, a.kind == XI_ARGS_ICB, &w);
		if (w && !first) first = [NSString stringWithFormat:@"index %llu: %@", (unsigned long long)(a.first + i), w];
	}
	return first ? vk_xi_fail(why, cap, "%s", first.UTF8String) : 0;
}

static int vk_xi_handle(id deser, uint32_t type, const uint8_t* p, uint64_t n, struct xi_reply* r, char* why, size_t cap) {
	switch (type) {
	case XI_OP_NEW: return vk_xi_new(deser, p, n, r, why, cap);
	case XI_OP_ENCODE: return vk_xi_encode(deser, p, n, why, cap);
	case XI_OP_GPU_ID: {
		struct xi_ref c;
		if (n < sizeof(c)) return vk_xi_fail(why, cap, "a truncated gpuResourceID request");
		memcpy(&c, p, sizeof(c));
		VKMTLIndirectCommandBuffer* icb = vk_xi_icb(deser, c.ref);
		if (!icb) return vk_xi_fail(why, cap, "metalhostd has no indirect command buffer %u", c.ref);
		NSString* w = nil;
		r->value = [icb vkGpuID:&w];
		return w ? vk_xi_fail(why, cap, "%s", w.UTF8String) : 0;
	}
	case XI_OP_PSO_ID: {
		struct xi_pso c;
		if (n < sizeof(c)) return vk_xi_fail(why, cap, "a truncated gpuResourceID request");
		memcpy(&c, p, sizeof(c));
		id o = vk_xi_obj(deser, c.kind == XI_PSO_RENDER ? g_xi_get_rps : g_xi_get_cps, c.ref);
		if (![o respondsToSelector:@selector(vkIcbID:)]) return vk_xi_fail(why, cap, "metalhostd has no pipeline state %u", c.ref);
		NSString* w = nil;
		r->value = ((uint64_t (*)(id, SEL, NSString**))objc_msgSend)(o, @selector(vkIcbID:), &w);
		return w ? vk_xi_fail(why, cap, "%s", w.UTF8String) : 0;
	}
	case XI_OP_ARGS: return vk_xi_args(deser, p, n, why, cap);
	}
	return vk_xi_fail(why, cap, "operation %#x is not one metalhostd knows", type);
}

// -[_MTLDeserializer operationWithSerializedData:serializedDataSize:allocator:] (every operation with reply): ours
// here, every other one MetalSerializer's. Every one of ours answers struct xi_reply.
static BOOL (*g_xi_op_orig)(id, SEL, const char*, uint64_t, id);
static BOOL vk_xi_op(id self, SEL _cmd, const char* data, uint64_t size, id alloc) {
	uint32_t type = 0;
	if (data && size >= sizeof(struct xi_op)) memcpy(&type, data, 4);
	if (type < XI_OP_FIRST || type > XI_OP_LAST) return g_xi_op_orig(self, _cmd, data, size, alloc);
	struct xi_reply r;
	memset(&r, 0, sizeof(r));
	char why[600] = "";
	int rc;
	@autoreleasepool {
		@try {
			rc = vk_xi_handle(self, type, (const uint8_t*)data, size, &r, why, sizeof(why));
		} @catch (NSException* e) {
			rc = vk_xi_fail(why, sizeof(why), "%s", e.reason.UTF8String ?: "an exception");
		}
	}
	if (rc != 0) {
		VKLOG("simulator client indirect command buffer operation %#x refused: %s", type, why);
		r.status = XI_REFUSED;
		r.len = (uint32_t)strlen(why);
	}
	uint8_t* out = ((uint8_t* (*)(id, SEL, uint64_t))objc_msgSend)(alloc, sel_registerName("allocateOperationBytes:"), sizeof(r) + r.len);
	if (out) {
		memcpy(out, &r, sizeof(r));
		memcpy(out + sizeof(r), why, r.len);
	}
	return YES;
}

// An execute of the client's buffer `c->icb` in encoder `e`; a reference to no buffer executes buffer 0, which mtlvk
// fails the command buffer on
static void vk_xi_execute(VKMTLEncoder* e, BOOL render, BOOL indirect, const struct xi_cmd* c, id deser) {
	id<MTLIndirectCommandBuffer> icb = (id<MTLIndirectCommandBuffer>)vk_xi_icb(deser, c->icb);
	id b = indirect ? vk_xi_obj(deser, g_xi_get_buffer, c->other) : nil;
	if (!icb || (indirect && !b)) {
		VKLOG("simulator client: execute of indirect command buffer %u (indirect buffer %u), which metalhostd does not have: the "
			"command buffer fails", c->icb, c->other);
		uint64_t z[3] = { 0, c->location, c->length };
		if (render) [(VKMTLRenderCommandEncoder*)e cmd:VKMTL_C_RE_EXECUTE_ICB data:z size:sizeof(z)];
		else [e->_cb addCommand:VKMTL_C_CS_EXECUTE_ICB data:z size:sizeof(z)];
		return;
	}
	if (indirect) {
		if (render) [(VKMTLRenderCommandEncoder*)e executeCommandsInBuffer:icb indirectBuffer:b indirectBufferOffset:c->location];
		else [(VKMTLComputeCommandEncoder*)e executeCommandsInBuffer:icb indirectBuffer:b indirectBufferOffset:c->location];
	} else if (render)
		[(VKMTLRenderCommandEncoder*)e executeCommandsInBuffer:icb withRange:NSMakeRange(c->location, c->length)];
	else
		[(VKMTLComputeCommandEncoder*)e executeCommandsInBuffer:icb withRange:NSMakeRange(c->location, c->length)];
}

static id vk_xi_ivar(id o, ptrdiff_t off) { return *(id*)((char*)o + off); }

// MetalSerializer's render decoder's decodeExecuteCommandsInBuffer: / ...Ranged: (its own read nothing)
static void vk_xi_render_execute(id self, SEL _cmd, const uint32_t* header, id it) {
	(void)_cmd;
	uint8_t p[20];
	memset(p, 0, sizeof(p));
	uint32_t type = header[0];
	uint64_t want = type == XI_APPLE_RE_EXECUTE ? 20 : 16;
	((void (*)(id, SEL, const uint32_t*, id, uint64_t, void*))objc_msgSend)(self, g_xi_read_command, header, it, want, p);
	struct xi_cmd c;
	id e = vk_xi_ivar(self, g_xi_re_enc);
	if (!xi_read_cmd(type, p, want, &c) || ![e isKindOfClass:[VKMTLRenderCommandEncoder class]]) {
		VKLOG("simulator client: render command %#x for an encoder of class %s: not carried", type, e ? object_getClassName(e) : "nil");
		return;
	}
	vk_xi_execute((VKMTLEncoder*)e, YES, type == XI_APPLE_RE_EXECUTE_INDIRECT, &c, vk_xi_ivar(self, g_xi_re_deser));
}

static void vk_xi_compute_apply(id self, uint32_t type, const uint8_t* p, uint64_t n) {
	struct xi_cmd c;
	id e = vk_xi_ivar(self, g_xi_ce_enc);
	if (![e isKindOfClass:[VKMTLComputeCommandEncoder class]]) {
		VKLOG("simulator client: compute command %#x for an encoder of class %s: not carried", type, e ? object_getClassName(e) : "nil");
		return;
	}
	if (!xi_read_cmd(type, p, n, &c)) {
		VKLOG("simulator client: compute command %#x of %llu bytes metalhostd cannot read: the command buffer fails", type, (unsigned long long)n);
		memset(&c, 0, sizeof(c));
	}
	vk_xi_execute((VKMTLEncoder*)e, NO, type == XI_CS_EXECUTE_INDIRECT, &c, vk_xi_ivar(self, g_xi_ce_deser));
}

static void vk_xi_blit_apply(id self, uint32_t type, const uint8_t* p, uint64_t n) {
	struct xi_cmd c;
	id e = vk_xi_ivar(self, g_xi_be_enc), deser = vk_xi_ivar(self, g_xi_be_deser);
	if (![e isKindOfClass:[VKMTLBlitCommandEncoder class]]) {
		VKLOG("simulator client: blit command %#x for an encoder of class %s: not carried", type, e ? object_getClassName(e) : "nil");
		return;
	}
	if (!xi_read_cmd(type, p, n, &c)) memset(&c, 0, sizeof(c));
	id<MTLIndirectCommandBuffer> icb = (id<MTLIndirectCommandBuffer>)vk_xi_icb(deser, c.icb);
	id<MTLIndirectCommandBuffer> dst = type == XI_APPLE_BLIT_COPY ? (id<MTLIndirectCommandBuffer>)vk_xi_icb(deser, c.other) : nil;
	NSRange r = NSMakeRange(c.location, c.length);
	if (type == XI_APPLE_BLIT_OPTIMIZE) {
		if (icb) [(VKMTLBlitCommandEncoder*)e optimizeIndirectCommandBuffer:icb withRange:r];
		return;  // nothing for mtlvk to do either way
	}
	if (icb && (type == XI_APPLE_BLIT_RESET || dst)) {
		if (type == XI_APPLE_BLIT_RESET) [(VKMTLBlitCommandEncoder*)e resetCommandsInBuffer:icb withRange:r];
		else [(VKMTLBlitCommandEncoder*)e copyIndirectCommandBuffer:icb sourceRange:r destination:dst destinationIndex:c.index];
		return;
	}
	VKLOG("simulator client: blit command %#x names an indirect command buffer metalhostd does not have: the command buffer fails", type);
	uint64_t z[3] = { 0, c.location, c.length };
	[((VKMTLEncoder*)e)->_cb addCommand:VKMTL_C_ICB_BLIT_RESET data:z size:sizeof(z)];
}

// A compute or blit segment with commands the decoder does not know is decoded in pieces: the decoder takes the
// commands up to the next of them (its iterator cut there), then that one is applied to its encoder, and so on. Every
// piece but the last leaves the encoder open (the segment header's "more" byte), so it ends once, where the segment
// says. A segment with none of them goes to the decoder as it is.
typedef void (*vk_xi_decode_fn)(id, SEL, const uint8_t*, id);
static void vk_xi_split(id self, SEL _cmd, const uint8_t* header, id it, vk_xi_decode_fn orig, int (*ours)(uint32_t),
	void (*apply)(id, uint32_t, const uint8_t*, uint64_t)) {
	char* itp = (char*)it;
	const uint8_t* buf = *(const uint8_t**)(itp + g_xi_it_buffer);
	uint64_t* off = (uint64_t*)(itp + g_xi_it_offset);
	uint64_t* len = (uint64_t*)(itp + g_xi_it_length);
	uint64_t end = *len;
	if (xi_find(buf, *off, end, ours) >= end) {
		orig(self, _cmd, header, it);
		return;
	}
	uint8_t h[8];  // the segment header: u32 length, u8 encoder type, u8 continuation, u8 more, u8 pad
	memcpy(h, header, sizeof(h));
	for (;;) {
		uint64_t at = xi_find(buf, *off, end, ours);
		h[6] = at < end ? 1 : header[6];
		*len = at;
		@try {
			orig(self, _cmd, h, it);
		} @finally {
			*len = end;
		}
		if (at >= end) return;
		if (*off != at)
			VKLOG("simulator client: the decoder stopped at %llu, before the command at %llu", (unsigned long long)*off, (unsigned long long)at);
		uint32_t type, size;
		memcpy(&type, buf + at, 4);
		memcpy(&size, buf + at + 4, 4);
		apply(self, type, buf + at + 8, size - 8);
		*off = at + size;
	}
}

static vk_xi_decode_fn g_xi_compute_decode, g_xi_blit_decode;
static void vk_xi_compute_decode(id self, SEL _cmd, const uint8_t* header, id it) {
	vk_xi_split(self, _cmd, header, it, g_xi_compute_decode, xi_is_cs, vk_xi_compute_apply);
}
static void vk_xi_blit_decode(id self, SEL _cmd, const uint8_t* header, id it) {
	vk_xi_split(self, _cmd, header, it, g_xi_blit_decode, xi_is_apple_blit, vk_xi_blit_apply);
}

static ptrdiff_t vk_xi_ivar_of(Class c, const char* name, char type) {
	Ivar v = c ? class_getInstanceVariable(c, name) : NULL;
	return v && ivar_getTypeEncoding(v)[0] == type ? ivar_getOffset(v) : -1;
}

static Method vk_xi_method(Class c, const char* sel, const char* types) {
	Method m = c ? class_getInstanceMethod(c, sel_registerName(sel)) : NULL;
	return m && strcmp(method_getTypeEncoding(m), types) == 0 ? m : NULL;
}

static void vk_icb_client_hook(void) {
	Class des = objc_getClass("_MTLDeserializer"), rdec = objc_getClass("MTLDeserializerRenderDecoder"),
	      cdec = objc_getClass("MTLDeserializerComputeDecoder"), bdec = objc_getClass("MTLDeserializerBlitDecoder"),
	      itc = objc_getClass("MTLByteIterator");
	Method op = vk_xi_method(des, "operationWithSerializedData:serializedDataSize:allocator:", "B40@0:8r*16Q24@32"),
	       rex = vk_xi_method(rdec, "decodeExecuteCommandsInBuffer:withIterator:", "v32@0:8^{?=II}16@24"),
	       rexr = vk_xi_method(rdec, "decodeExecuteCommandsInBufferRanged:withIterator:", "v32@0:8^{?=II}16@24"),
	       rread = vk_xi_method(rdec, "readCommand:withIterator:expectedSize:into:", "v48@0:8^{?=II}16@24Q32^v40"),
	       cdecode = vk_xi_method(cdec, "decodeWithHeader:withIterator:", "v32@0:8^{?=ICCC}16@24"),
	       bdecode = vk_xi_method(bdec, "decodeWithHeader:withIterator:", "v32@0:8^{?=ICCC}16@24");
	g_xi_it_buffer = vk_xi_ivar_of(itc, "buffer", '^');
	g_xi_it_offset = vk_xi_ivar_of(itc, "currentOffset", 'Q');
	g_xi_it_length = vk_xi_ivar_of(itc, "length", 'Q');
	g_xi_re_deser = vk_xi_ivar_of(rdec, "deserializer", '@');
	g_xi_re_enc = vk_xi_ivar_of(rdec, "renderEncoder", '@');
	g_xi_ce_deser = vk_xi_ivar_of(cdec, "deserializer", '@');
	g_xi_ce_enc = vk_xi_ivar_of(cdec, "computeEncoder", '@');
	g_xi_be_deser = vk_xi_ivar_of(bdec, "deserializer", '@');
	g_xi_be_enc = vk_xi_ivar_of(bdec, "blitEncoder", '@');
	g_xi_get_buffer = sel_registerName("getBufferForReference:");
	g_xi_get_rps = sel_registerName("getRenderPipelineStateForReference:");
	g_xi_get_cps = sel_registerName("getComputePipelineStateForReference:");
	g_xi_get_dss = sel_registerName("getDepthStencilStateForReference:");
	g_xi_get_ae = sel_registerName("getArgumentEncoderForReference:");
	g_xi_register_buffer = sel_registerName("registerBufferForReference:buffer:");
	g_xi_read_command = sel_registerName("readCommand:withIterator:expectedSize:into:");
	SEL need[] = { g_xi_get_buffer, g_xi_get_rps, g_xi_get_cps, g_xi_get_dss, g_xi_get_ae, g_xi_register_buffer };
	BOOL ok = op && rex && rexr && rread && cdecode && bdecode && g_xi_it_buffer >= 0 && g_xi_it_offset >= 0 && g_xi_it_length >= 0 &&
		g_xi_re_deser >= 0 && g_xi_re_enc >= 0 && g_xi_ce_deser >= 0 && g_xi_ce_enc >= 0 && g_xi_be_deser >= 0 && g_xi_be_enc >= 0;
	for (size_t i = 0; ok && i < sizeof(need) / sizeof(need[0]); i++) ok = class_getInstanceMethod(des, need[i]) != NULL;
	if (!ok) {
		VKLOG("MetalSerializer is not the one written for: the simulator client's indirect command buffers are not carried");
		return;
	}
	// the originals before the hooks (once one is in another thread may call it), the decoders before the operation
	// (nothing names a buffer before the operation that makes it is in)
	g_xi_compute_decode = (vk_xi_decode_fn)method_getImplementation(cdecode);
	g_xi_blit_decode = (vk_xi_decode_fn)method_getImplementation(bdecode);
	g_xi_op_orig = (BOOL (*)(id, SEL, const char*, uint64_t, id))method_getImplementation(op);
	method_setImplementation(rex, (IMP)vk_xi_render_execute);
	method_setImplementation(rexr, (IMP)vk_xi_render_execute);
	method_setImplementation(cdecode, (IMP)vk_xi_compute_decode);
	method_setImplementation(bdecode, (IMP)vk_xi_blit_decode);
	method_setImplementation(op, (IMP)vk_xi_op);
}

// ---------------------------------------------------------------------------------------------------------
// A command buffer Apple's deserializer cannot replay fails alone.
//
// MetalSerializer raises on what an app must not encode: a draw or a dispatch with a nil pipeline state ("Attempting to
// draw with nil pipeline state": an app that ignored a refused pipeline), a nil depth stencil state. The exception leaves
// -[_MTLDeserializer decodeSegments:lengths:count:into:], and MTLSimImplementation aborts for it: this process, which
// serves every app. A device ends that app at most. Here the exception stops at that method: its command buffer completes
// with an error that names it (vkRefuse: none of its work runs), and everything else goes on.
//
// The encoder at fault is the one open when the exception is first raised: on its way here MetalSerializer ends that encoder
// and throws the exception on (vkmtl_fault.h). vk_raised, which the runtime calls at each throw, notes it.
static __thread VKMTLCommandBuffer* t_replayed;  // the command buffer this thread replays an app's stream into, or nil
static objc_exception_preprocessor g_raised_next;
static id vk_raised(id e) {
	if (g_raised_next) e = g_raised_next(e);
	if (t_replayed) vkmtl_fault_raised(&t_raised, (const void*)e, [t_replayed vkOpenEncoder]);
	return e;
}
typedef void (*vk_segments_fn)(id, SEL, void*, void*, uint64_t, id);
static vk_segments_fn g_segments;
static void vk_segments(id self, SEL _cmd, void* segments, void* lengths, uint64_t count, id into) {
	VKMTLCommandBuffer* outer = t_replayed;
	VKMTLCommandBuffer* cb = [into isKindOfClass:[VKMTLCommandBuffer class]] ? into : nil;
	t_replayed = cb;
	vkmtl_fault_forget(&t_raised);
	@try {
		g_segments(self, _cmd, segments, lengths, count, into);
	} @catch (NSException* e) {
		t_replayed = outer;
		if (!cb) @throw;
		cb->_cut = YES;  // also where something before it was refused: that is what it fails with, but the count is short
		[cb vkRefuse:[NSString stringWithFormat:@"%@ (%@)", e.reason, e.name].UTF8String ?: "an exception"
		          in:vkmtl_fault_caught(&t_raised, (const void*)e)];
	}
	t_replayed = outer;
}

// It raises for a nil pipeline or depth stencil state as it is set, too. That is no error yet: a device draws on with the
// next one set, and a nil depth stencil state is the default one. The encoder gets the nil here (id 0: mtlvk fails a
// draw or dispatch while the pipeline is nil), once the decoder has read the command; one it has not read fails as above.
static struct { const char *cls, *sel; SEL set; BOOL compute; void (*orig)(id, SEL, void*, id); } g_nil_sets[] = {
	{ "MTLDeserializerRenderDecoder", "decodeSetRenderPipelineState:withIterator:", NULL, NO, NULL },
	{ "MTLDeserializerRenderDecoder", "decodeSetDepthStencilState:withIterator:", NULL, NO, NULL },
	{ "MTLDeserializerComputeDecoder", "decodeSetPipelineState:withIterator:", NULL, YES, NULL },
};
static void vk_nil_set(int i, id self, SEL _cmd, void* header, id it) {
	uint64_t at = *(uint64_t*)((char*)it + g_xi_it_offset);
	@try {
		g_nil_sets[i].orig(self, _cmd, header, it);
	} @catch (NSException* e) {
		id enc = vk_xi_ivar(self, g_nil_sets[i].compute ? g_xi_ce_enc : g_xi_re_enc);
		if (*(uint64_t*)((char*)it + g_xi_it_offset) <= at ||
		    ![enc isKindOfClass:g_nil_sets[i].compute ? [VKMTLComputeCommandEncoder class] : [VKMTLRenderCommandEncoder class]])
			@throw;
		vkmtl_fault_forget(&t_raised);
		((void (*)(id, SEL, id))objc_msgSend)(enc, g_nil_sets[i].set, nil);
	}
}
static void vk_nil_rps(id self, SEL _cmd, void* h, id it) { vk_nil_set(0, self, _cmd, h, it); }
static void vk_nil_dss(id self, SEL _cmd, void* h, id it) { vk_nil_set(1, self, _cmd, h, it); }
static void vk_nil_cps(id self, SEL _cmd, void* h, id it) { vk_nil_set(2, self, _cmd, h, it); }

static void vk_segments_hook(void) {
	Class des = objc_getClass("_MTLDeserializer");
	Method m = des ? class_getInstanceMethod(des, sel_registerName("decodeSegments:lengths:count:into:")) : NULL;
	char ret[8] = "", last[8] = "";
	if (m && method_getNumberOfArguments(m) == 6) {
		method_getReturnType(m, ret, sizeof(ret));
		method_getArgumentType(m, 5, last, sizeof(last));
	}
	if (ret[0] != 'v' || last[0] != '@') {
		VKLOG("MetalSerializer is not the one written for (decodeSegments: %s): an app's invalid command buffer ends this process",
			m ? method_getTypeEncoding(m) : "none");
		return;
	}
	g_segments = (vk_segments_fn)method_getImplementation(m);
	method_setImplementation(m, (IMP)vk_segments);
	g_raised_next = objc_setExceptionPreprocessor(vk_raised);
	g_nil_sets[0].set = @selector(setRenderPipelineState:);
	g_nil_sets[1].set = @selector(setDepthStencilState:);
	g_nil_sets[2].set = @selector(setComputePipelineState:);
	IMP nils[] = { (IMP)vk_nil_rps, (IMP)vk_nil_dss, (IMP)vk_nil_cps };
	for (int i = 0; i < 3; i++) {
		Method n = vk_xi_method(objc_getClass(g_nil_sets[i].cls), g_nil_sets[i].sel, "v32@0:8^{?=II}16@24");
		if (!n || g_xi_it_offset < 0 || (g_nil_sets[i].compute ? g_xi_ce_enc : g_xi_re_enc) < 0) {
			VKLOG("MetalSerializer is not the one written for (%s): nil there fails the command buffer", g_nil_sets[i].sel);
			continue;
		}
		g_nil_sets[i].orig = (void (*)(id, SEL, void*, id))method_getImplementation(n);
		method_setImplementation(n, nils[i]);
	}
}

// ---------------------------------------------------------------------------------------------------------
// MTLCreateSystemDefaultDevice / MTLCopyAllDevices in this process

// x86Sim link: Apple's compute and render descriptor deserializers, then libsimshim's linked functions out of the
// label (vk_link_take). The first argument is passed through as it came (MetalSerializer's serialized data).
static IMP g_deser_compute, g_deser_render;
static id vk_deser_compute(id self, SEL _cmd, void* data, id ctx) {
	id d = ((id (*)(id, SEL, void*, id))g_deser_compute)(self, _cmd, data, ctx);
	if (d) vk_link_take(d, ctx, "c");
	return d;
}
static id vk_deser_render(id self, SEL _cmd, void* data, id ctx) {
	id d = ((id (*)(id, SEL, void*, id))g_deser_render)(self, _cmd, data, ctx);
	if (d) vk_link_take(d, ctx, "vf");
	return d;
}

// Methods of Metal.framework's _MTLDevice that don't depend on the device (the pipeline-descriptor
// deserializers MetalSerializer calls on its device): added to VKMTLDevice with Apple's implementation (the compute
// and render ones wrapped: vk_deser_compute / vk_deser_render). VKMTLDevice has its own render one (VKMesh: the
// simulator client's mesh pipelines come through it), which hands every other descriptor to vk_deser_render.
static void vk_borrow_device_methods(void) {
	Class from = objc_getClass("_MTLDevice"), to = objc_getClass("VKMTLDevice");
	const char* sels[] = { "newComputePipelineDescriptorWithSerializedData:deserializationContext:",
		"newRenderPipelineDescriptorWithSerializedData:deserializationContext:",
		"newTileRenderPipelineDescriptorWithSerializedData:deserializationContext:",
		"newMeshRenderPipelineDescriptorWithSerializedData:deserializationContext:", NULL };
	IMP* wrapped[] = { &g_deser_compute, &g_deser_render, NULL, NULL };
	IMP wrappers[] = { (IMP)vk_deser_compute, (IMP)vk_deser_render, NULL, NULL };
	for (int i = 0; sels[i]; i++) {
		Method m = from ? class_getInstanceMethod(from, sel_registerName(sels[i])) : NULL;
		if (!m) { VKLOG("_MTLDevice has no %s", sels[i]); continue; }
		IMP imp = method_getImplementation(m);
		if (wrapped[i]) { *wrapped[i] = imp; imp = wrappers[i]; }
		class_addMethod(to, method_getName(m), imp, method_getTypeEncoding(m));
	}
}

// ---------------------------------------------------------------------------------------------------------
// Tile shading from the simulator client (host/simshim/compat/simshim_tile.m, simshim_tilestream.h)
//
// Its tile render pipelines come through MetalSerializer's render pipeline operation: XT_TILE_RPD_MARKER, then
// struct xt_tile_rpd. VKMTLDevice's render descriptor deserializer makes an MTLTileRenderPipelineDescriptor of it,
// with the tile function the deserialization context has under the client's reference (functionWithFunctionRef:),
// and the state the operation then asks for comes from newRenderPipelineStateWithTileDescriptor: (TILE_RPS_NEW). Its
// reference goes back to the client, which makes its pipeline state for it (simshim_tile.m); mtlvk's refusal, by
// name, is the client's error, and so is a descriptor metalhostd cannot read or whose function it does not have (the
// reason rides on the descriptor, k_link_error). Both are wrapped here at run time around whatever VKMTLDevice has
// (Apple's deserializer borrowed above, or a newer one of its own), so a tile descriptor never reaches the vertex and
// fragment path.
// Its render encoder writes the tile stage's binds, threadgroup memory and dispatchThreadsPerTile: into
// MetalSerializer's render stream as command types past Apple's last (0x98), where MetalSerializer's render decoder
// stops ("Unrecognized command"). A render segment holding any is decoded in pieces: the decoder takes the commands up
// to the next of these (its iterator cut there), then that one is applied to the decoder's render encoder
// (vk_tile_apply), and so on. Every piece but the first is a continuation of the encoder and every piece but the last
// leaves it open (the segment header's continuation and "more" bytes), so the encoder begins and ends once, where the
// segment says. A segment with none of these goes to the decoder as it is. The hook wraps whatever decoder is there
// when it is made, so other client streams cut the same way (their hooks made earlier) still see their commands.
// A bind is recorded on the encoder (vk_tile_record). At dispatchThreadsPerTile: with a tile render pipeline bound
// (setRenderPipelineState: keeps it), the slots set since the last such dispatch go to mtlvk's tile stage through the
// encoder's own setTile* calls (vk_tile_send), then the dispatch. So an encoder that only binds sends mtlvk nothing, and
// a dispatch with no tile render pipeline bound fails the command buffer by name (VKMTL_C_RE_REFUSE). A threadgroup
// memory length goes to a native mtlvk at once, as fragment functions read it too; for a plain one, which refuses it by
// name, it is recorded like a bind, so an encoder that only sets it completes there.

static IMP g_tile_rpd, g_tile_render;
static void (*g_tile_decode)(id, SEL, const uint8_t*, id);
static ptrdiff_t g_tile_it_buffer = -1, g_tile_it_offset = -1, g_tile_it_length = -1, g_tile_dec_deserializer = -1,
	g_tile_dec_encoder = -1;
static SEL g_tile_get_buffer, g_tile_get_texture, g_tile_get_sampler;

// The client's tile function, by its MetalSerializer reference: the deserialization context's own
// (functionWithFunctionRef:), or nil
static id vk_tile_function(id ctx, uint32_t ref) {
	SEL s = sel_registerName("functionWithFunctionRef:");
	Method m = ctx && ref ? class_getInstanceMethod(object_getClass(ctx), s) : NULL;
	char t[8] = "";
	if (m && method_getNumberOfArguments(m) == 3) method_getArgumentType(m, 2, t, sizeof t);
	if (t[0] == 'I' || t[0] == 'i') return ((id(*)(id, SEL, uint32_t))objc_msgSend)(ctx, s, ref);
	if (t[0] == 'Q' || t[0] == 'q') return ((id(*)(id, SEL, uint64_t))objc_msgSend)(ctx, s, ref);
	return nil;
}

// newRenderPipelineDescriptorWithSerializedData:deserializationContext:: the client's tile render pipeline (a +1
// MTLTileRenderPipelineDescriptor; what keeps metalhostd from making it rides on it as k_link_error, for the tile
// maker to refuse by name), or whatever VKMTLDevice made before
static id vk_tile_rpd(id self, SEL _cmd, dispatch_data_t data, id ctx) {
	size_t n = dispatch_data_get_size(data);
	int tile = 0;
	if (n >= XT_TILE_RPD_MARKER_LEN) {
		dispatch_data_t head = dispatch_data_create_subrange(data, 0, XT_TILE_RPD_MARKER_LEN);
		const void* p = NULL;
		size_t hn = 0;
		dispatch_data_t flat = dispatch_data_create_map(head, &p, &hn);
		tile = xt_has_marker(p, hn);
		dispatch_release(flat);
		dispatch_release(head);
	}
	if (!tile) return ((id(*)(id, SEL, dispatch_data_t, id))g_tile_rpd)(self, _cmd, data, ctx);
	const uint8_t* p = NULL;
	size_t fn = 0;
	dispatch_data_t flat = dispatch_data_create_map(data, (const void**)&p, &fn);
	const uint8_t* body = p + XT_TILE_RPD_MARKER_LEN;
	uint64_t bn = fn - XT_TILE_RPD_MARKER_LEN;
	MTLTileRenderPipelineDescriptor* d = [[MTLTileRenderPipelineDescriptor alloc] init];
	NSString* why = nil;
	uint32_t version = xt_tile_rpd_version(body, bn);
	if (!xt_tile_rpd_ok(body, bn)) {
		why = version && version != XT_TILE_RPD_VERSION
			? [NSString stringWithFormat:@"a tile render pipeline descriptor of version %u from the simulator client, where "
				"metalhostd reads version %u (libsimshim and metalhostd of different builds)", version, XT_TILE_RPD_VERSION]
			: [NSString stringWithFormat:@"%zu bytes of tile render pipeline descriptor from the simulator client that "
				"metalhostd cannot read", n];
	} else {
		struct xt_tile_rpd r;
		memcpy(&r, body, sizeof r);
		if (r.labelLength)
			d.label = [[[NSString alloc] initWithBytes:body + sizeof r length:r.labelLength encoding:NSUTF8StringEncoding] autorelease];
		if (r.rasterSampleCount) d.rasterSampleCount = r.rasterSampleCount;
		d.threadgroupSizeMatchesTileSize = r.threadgroupSizeMatchesTileSize != 0;
		d.maxTotalThreadsPerThreadgroup = r.maxTotalThreadsPerThreadgroup;
		for (uint32_t i = 0; i < XT_TILE_RPD_COLORS; i++) d.colorAttachments[i].pixelFormat = (MTLPixelFormat)r.colorPixelFormats[i];
		uint64_t ask = (uint64_t)r.ask[1] << 32 | r.ask[0];
		if (ask) objc_setAssociatedObject(d, k_tile_ask, [NSNumber numberWithUnsignedLongLong:ask], OBJC_ASSOCIATION_RETAIN);
		const char* name = (const char*)body + sizeof r + r.labelLength;
		id f = vk_tile_function(ctx, r.functionRef);
		if (f) d.tileFunction = f;
		else
			why = [NSString stringWithFormat:@"the simulator client's tile function %.*s (MetalSerializer reference %u) is "
				"not one metalhostd's deserializer has", (int)r.functionLength, name, r.functionRef];
		VKTRACE("tile render pipeline %s from the simulator client: tile function %.*s (reference %u): %s",
			d.label ? d.label.UTF8String : "-", (int)r.functionLength, name, r.functionRef, f ? class_getName([f class]) : "none");
	}
	if (why) {
		VKLOG("tile render pipeline from the simulator client: %s", why.UTF8String);
		objc_setAssociatedObject(d, k_link_error, why, OBJC_ASSOCIATION_RETAIN);
	}
	dispatch_release(flat);
	return d;
}

// vkRenderWithDescriptor:error:, every render pipeline's way in: a tile descriptor goes to the tile entry point
static id vk_tile_render(id self, SEL _cmd, id d, NSError** error) {
	if ([d isKindOfClass:[MTLTileRenderPipelineDescriptor class]])
		return [self newRenderPipelineStateWithTileDescriptor:d options:MTLPipelineOptionNone reflection:NULL error:error];
	return ((id(*)(id, SEL, id, NSError**))g_tile_render)(self, _cmd, d, error);
}

static ptrdiff_t vk_tile_ivar(Class c, const char* name, char type) {
	Ivar v = c ? class_getInstanceVariable(c, name) : NULL;
	return v && ivar_getTypeEncoding(v)[0] == type ? ivar_getOffset(v) : -1;
}

static id vk_tile_ref(id deser, SEL get, uint32_t ref) {
	return ref ? ((id(*)(id, SEL, uint32_t))objc_msgSend)(deser, get, ref) : nil;
}

// what the encoder cannot carry: the command buffer fails with the reason (VKMTL_C_RE_REFUSE), none of its work runs
static void vk_tile_refuse(VKMTLRenderCommandEncoder* e, const char* text) {
	VKLOG("REFUSED render encoder: %s", text);
	uint32_t n = (uint32_t)strlen(text);
	wbuf b = { 0 };
	wb_u32(&b, n); wb_put(&b, text, n);
	[e cmd:VKMTL_C_RE_REFUSE data:b.p size:(uint32_t)b.n];
	free(b.p);
}

// the tile stage's arguments the client set on this encoder, one per slot ("buffer 0", "buffer offset 1", "texture 2",
// "threadgroup 1"): the last bind of each, with the objects it names kept alive for the encoder's life; and the slots
// set since the last dispatch sent them (vk_tile_send)
static char g_tile_record_key, g_tile_dirty_key;

static NSString* vk_tile_key(const char* kind, uint32_t index) { return [NSString stringWithFormat:@"%s %u", kind, index]; }

static void vk_tile_record(VKMTLRenderCommandEncoder* e, const char* kind, uint32_t index, id value) {
	NSMutableDictionary* r = objc_getAssociatedObject(e, &g_tile_record_key);
	NSMutableOrderedSet* dirty = objc_getAssociatedObject(e, &g_tile_dirty_key);
	if (!r) {
		r = [NSMutableDictionary dictionary];
		dirty = [NSMutableOrderedSet orderedSet];
		objc_setAssociatedObject(e, &g_tile_record_key, r, OBJC_ASSOCIATION_RETAIN_NONATOMIC);
		objc_setAssociatedObject(e, &g_tile_dirty_key, dirty, OBJC_ASSOCIATION_RETAIN_NONATOMIC);
	}
	NSString* k = vk_tile_key(kind, index);
	r[k] = value ?: [NSNull null];
	[dirty addObject:k];
	if (!strcmp(kind, "buffer")) {  // a buffer or bytes there replaces an offset set with none recorded
		NSString* o = vk_tile_key("buffer offset", index);
		[r removeObjectForKey:o];
		[dirty removeObject:o];
	}
	VKTRACE("tile stage %s %u recorded", kind, index);
}

// At a dispatch with a tile render pipeline bound: the slots set since the last such dispatch, to mtlvk's tile stage
// (stage 4) through the encoder's own calls. Threadgroup memory is among them for a plain mtlvk only (XT_TGMEM below).
static void vk_tile_send(VKMTLRenderCommandEncoder* e) {
	id<MTLRenderCommandEncoder> re = (id<MTLRenderCommandEncoder>)e;
	NSDictionary* r = objc_getAssociatedObject(e, &g_tile_record_key);
	NSMutableOrderedSet* dirty = objc_getAssociatedObject(e, &g_tile_dirty_key);
	for (NSString* k in dirty) {
		NSRange sp = [k rangeOfString:@" " options:NSBackwardsSearch];
		NSString* kind = [k substringToIndex:sp.location];
		NSUInteger i = (NSUInteger)[[k substringFromIndex:sp.location + 1] longLongValue];
		id v = r[k];
		if (v == [NSNull null]) v = nil;
		NSArray* a = [v isKindOfClass:[NSArray class]] ? v : nil;
		id first = a.count && a[0] != [NSNull null] ? a[0] : nil;
		if ([kind isEqualToString:@"buffer"] && [v isKindOfClass:[NSData class]])
			[re setTileBytes:[v bytes] length:[v length] atIndex:i];
		else if ([kind isEqualToString:@"buffer"] && a.count == 2)
			[re setTileBuffer:first offset:(NSUInteger)[a[1] unsignedLongLongValue] atIndex:i];
		else if ([kind isEqualToString:@"buffer offset"])
			[re setTileBufferOffset:(NSUInteger)[v unsignedLongLongValue] atIndex:i];
		else if ([kind isEqualToString:@"texture"])
			[re setTileTexture:v atIndex:i];
		else if ([kind isEqualToString:@"sampler"] && a.count == 3)
			[re setTileSamplerState:first lodMinClamp:[a[1] floatValue] lodMaxClamp:[a[2] floatValue] atIndex:i];
		else if ([kind isEqualToString:@"sampler"])
			[re setTileSamplerState:v atIndex:i];
		else if ([kind isEqualToString:@"threadgroup"] && a.count == 2)
			[re setThreadgroupMemoryLength:(NSUInteger)[a[0] unsignedLongLongValue] offset:(NSUInteger)[a[1] unsignedLongLongValue]
			                      atIndex:i];
		else
			VKLOG("tile stage %s: a record metalhostd did not write", k.UTF8String);
	}
	[dirty removeAllObjects];
}

// What the app's descriptor names of its tiles, into the pass, which goes to mtlvk as the encoder ends (vkmtl_tile_pass)
static void vk_tile_pass(VKMTLRenderCommandEncoder* e, const struct xt_pass* c) {
	e->_tileWidth = c->tile_width;
	e->_tileHeight = c->tile_height;
	e->_imageblockSampleLength = c->sample_length;
	e->_threadgroupMemoryLength = c->threadgroup_length;
}

static void vk_tile_apply(VKMTLRenderCommandEncoder* e, id deser, uint32_t type, const uint8_t* p, uint64_t n) {
	char t[512];
	if (!xt_payload_ok(type, p, n)) {
		snprintf(t, sizeof t, "tile command %#x of %llu bytes from the simulator client that metalhostd cannot read", type,
			(unsigned long long)n);
		vk_tile_refuse(e, t);
		return;
	}
	switch (type) {
	case XT_BUFFER: {
		struct xt_buffer c;
		memcpy(&c, p, sizeof c);
		id b = vk_tile_ref(deser, g_tile_get_buffer, c.ref);
		if (c.ref && !b) break;
		vk_tile_record(e, "buffer", c.index, @[ b ?: [NSNull null], @(c.offset) ]);
		return;
	}
	case XT_BUFFER_OFFSET: {
		struct xt_buffer_offset c;
		memcpy(&c, p, sizeof c);
		// setTileBufferOffset:atIndex: moves the buffer recorded there; with none (or bytes) recorded there, the offset
		// alone goes, for what mtlvk has at the slot
		NSArray* was = [(NSDictionary*)objc_getAssociatedObject(e, &g_tile_record_key) objectForKey:vk_tile_key("buffer", c.index)];
		if ([was isKindOfClass:[NSArray class]] && was.count == 2) vk_tile_record(e, "buffer", c.index, @[ was[0], @(c.offset) ]);
		else vk_tile_record(e, "buffer offset", c.index, @(c.offset));
		return;
	}
	case XT_BYTES: {
		struct xt_bytes c;
		memcpy(&c, p, sizeof c);
		vk_tile_record(e, "buffer", c.index, [NSData dataWithBytes:p + sizeof c length:c.length]);
		return;
	}
	case XT_TEXTURE: {
		struct xt_texture c;
		memcpy(&c, p, sizeof c);
		id x = vk_tile_ref(deser, g_tile_get_texture, c.ref);
		if (c.ref && !x) break;
		vk_tile_record(e, "texture", c.index, x);
		return;
	}
	case XT_SAMPLER: {
		struct xt_sampler c;
		memcpy(&c, p, sizeof c);
		id s = vk_tile_ref(deser, g_tile_get_sampler, c.ref);
		if (c.ref && !s) break;
		vk_tile_record(e, "sampler", c.index, c.lod ? @[ s ?: [NSNull null], @(c.min), @(c.max) ] : s);
		return;
	}
	case XT_TGMEM: {
		struct xt_tgmem c;
		memcpy(&c, p, sizeof c);
		if (g_vk_native)
			[(id<MTLRenderCommandEncoder>)e setThreadgroupMemoryLength:c.length offset:c.offset atIndex:c.index];
		else
			vk_tile_record(e, "threadgroup", c.index, @[ @(c.length), @(c.offset) ]);
		return;
	}
	case XT_DISPATCH: {
		struct xt_dispatch c;
		memcpy(&c, p, sizeof c);
		if (!e->_bound || !e->_bound->_tile)
			snprintf(t, sizeof t, "dispatchThreadsPerTile:{%u, %u, %u}: no tile render pipeline is bound", c.width, c.height,
				c.depth);
		else if (c.depth != 1)
			snprintf(t, sizeof t, "dispatchThreadsPerTile:{%u, %u, %u}: a depth other than 1", c.width, c.height, c.depth);
		else {
			if (!g_vk_native) vk_tile_pass(e, &e->_asked);
			vk_tile_send(e);
			[(id<MTLRenderCommandEncoder>)e dispatchThreadsPerTile:MTLSizeMake(c.width, c.height, 1)];
			return;
		}
		vk_tile_refuse(e, t);
		return;
	}
	case XT_PASS: {
		struct xt_pass c;
		memcpy(&c, p, sizeof c);
		// A plain mtlvk refuses a pass that has any of the four, and an encoder that only sets a threadgroup memory
		// length draws the same without them: there they wait for a tile dispatch
		if (g_vk_native) vk_tile_pass(e, &c);
		else e->_asked = c;
		return;
	}
	case XT_PASS_COUNTS: {
		struct xt_pass_counts c;
		memcpy(&c, p, sizeof c);
		e->_pass.defaultRasterSampleCount = c.raster_samples;
		e->_visType = c.visibility_type;
		return;
	}
	case XT_REFUSE: {
		uint32_t len;
		memcpy(&len, p, 4);
		snprintf(t, sizeof t, "%.*s", (int)len, (const char*)p + sizeof(struct xt_refuse));
		vk_tile_refuse(e, t);
		return;
	}
	}
	snprintf(t, sizeof t, "tile command %#x from the simulator client names an object metalhostd does not have", type);
	vk_tile_refuse(e, t);
}

static void vk_tile_decode(id self, SEL _cmd, const uint8_t* header, id it) {
	char* itp = (char*)it;
	const uint8_t* buf = *(const uint8_t**)(itp + g_tile_it_buffer);
	uint64_t* off = (uint64_t*)(itp + g_tile_it_offset);
	uint64_t* len = (uint64_t*)(itp + g_tile_it_length);
	uint64_t end = *len;
	if (xt_find(buf, *off, end) >= end) {
		g_tile_decode(self, _cmd, header, it);
		return;
	}
	uint8_t h[8];  // the segment header: u32 length, u8 encoder type, u8 continuation, u8 more, u8 pad
	memcpy(h, header, sizeof h);
	for (int first = 1;; first = 0) {
		uint64_t at = xt_find(buf, *off, end);
		h[5] = first ? header[5] : 1;
		h[6] = at < end ? 1 : header[6];
		*len = at;
		@try {
			g_tile_decode(self, _cmd, h, it);
		} @finally {
			*len = end;
		}
		if (at >= end) return;
		if (*off != at)
			VKLOG("tile stream: the render decoder stopped at %llu, before the tile command at %llu", (unsigned long long)*off,
				(unsigned long long)at);
		uint32_t type, size;
		memcpy(&type, buf + at, 4);
		memcpy(&size, buf + at + 4, 4);
		id e = *(id*)((char*)self + g_tile_dec_encoder), deser = *(id*)((char*)self + g_tile_dec_deserializer);
		if ([e isKindOfClass:[VKMTLRenderCommandEncoder class]]) vk_tile_apply(e, deser, type, buf + at + 8, size - 8);
		else VKLOG("tile stream: command %#x for a render encoder of class %s: not carried", type, e ? class_getName([e class]) : "nil");
		*off = at + size;
	}
}

static void vk_tile_hooks(void) {
	Class dev = objc_getClass("VKMTLDevice");
	SEL rs = @selector(newRenderPipelineDescriptorWithSerializedData:deserializationContext:), vs = @selector(vkRenderWithDescriptor:error:);
	Method rm = class_getInstanceMethod(dev, rs), vm = class_getInstanceMethod(dev, vs);
	if (rm && vm) {
		g_tile_rpd = class_getMethodImplementation(dev, rs);
		g_tile_render = class_getMethodImplementation(dev, vs);
		class_replaceMethod(dev, rs, (IMP)vk_tile_rpd, method_getTypeEncoding(rm));
		class_replaceMethod(dev, vs, (IMP)vk_tile_render, method_getTypeEncoding(vm));
	} else {
		VKLOG("VKMTLDevice has no render pipeline descriptor deserializer: the simulator client's tile render pipelines are not carried");
	}
	Class dec = objc_getClass("MTLDeserializerRenderDecoder"), itc = objc_getClass("MTLByteIterator");
	Method m = dec ? class_getInstanceMethod(dec, sel_registerName("decodeWithHeader:withIterator:")) : NULL;
	g_tile_it_buffer = vk_tile_ivar(itc, "buffer", '^');
	g_tile_it_offset = vk_tile_ivar(itc, "currentOffset", 'Q');
	g_tile_it_length = vk_tile_ivar(itc, "length", 'Q');
	g_tile_dec_deserializer = vk_tile_ivar(dec, "deserializer", '@');
	g_tile_dec_encoder = vk_tile_ivar(dec, "renderEncoder", '@');
	if (!m || method_getNumberOfArguments(m) != 4 || method_getTypeEncoding(m)[0] != 'v' || g_tile_it_buffer < 0 ||
	    g_tile_it_offset < 0 || g_tile_it_length < 0 || g_tile_dec_deserializer < 0 || g_tile_dec_encoder < 0) {
		VKLOG("MetalSerializer's render decoder is not the one written for: the simulator client's tile commands are not carried");
		return;
	}
	g_tile_get_buffer = sel_registerName("getBufferForReference:");
	g_tile_get_texture = sel_registerName("getTextureForReference:");
	g_tile_get_sampler = sel_registerName("getSamplerStateForReference:");
	g_tile_decode = (void (*)(id, SEL, const uint8_t*, id))method_setImplementation(m, (IMP)vk_tile_decode);
}

// Platforms 2 debug: SIGUSR2 writes slice 0 of every live shared texture (4-byte formats) to
// /Volumes/SystemRoot/tmp/vkshared-<surface id>-<format>-<w>x<h>.raw
static void vk_dump_shared(void) {
	pthread_mutex_lock(&g_shared_lock);
	NSMutableArray* texs = [NSMutableArray array];
	if (g_shared_tex) {
		NSMapEnumerator e = NSEnumerateMapTable(g_shared_tex);
		void *k, *v;
		while (NSNextMapEnumeratorPair(&e, &k, &v)) if (v) [texs addObject:@[ @((uintptr_t)k), (id)v ]];
		NSEndMapTableEnumeration(&e);
	}
	pthread_mutex_unlock(&g_shared_lock);
	for (NSArray* kt in texs) {
		VKMTLTexture* t = kt[1];
		NSUInteger w = t.width, h = t.height, f = t.pixelFormat;
		if (f != 70 && f != 71 && f != 80 && f != 81 && f != 90 && f != 94 && f != 252 && f != 55) continue;  // 4-byte texels
		size_t n = w * 4 * h;
		void* buf = malloc(n);
		if (!buf) continue;
		[t getBytes:buf bytesPerRow:w * 4 bytesPerImage:n fromRegion:MTLRegionMake2D(0, 0, w, h) mipmapLevel:0 slice:0];
		char path[200];
		snprintf(path, sizeof path, "/Volumes/SystemRoot/tmp/vkshared-%lu-%lu-%lux%lu.raw", [kt[0] unsignedLongValue], (unsigned long)f, (unsigned long)w, (unsigned long)h);
		FILE* fp = fopen(path, "wb");
		if (fp) { fwrite(buf, 1, n, fp); fclose(fp); }
		free(buf);
		VKLOG("dumped shared texture %s", path);
	}
}

static void vk_mesh_stream_hook(void);
static pthread_once_t g_once = PTHREAD_ONCE_INIT;
static void vk_make_device(void) {
	{
		signal(SIGUSR2, SIG_IGN);
		static dispatch_source_t src;
		src = dispatch_source_create(DISPATCH_SOURCE_TYPE_SIGNAL, SIGUSR2, 0, dispatch_get_global_queue(0, 0));
		dispatch_source_set_event_handler(src, ^{ @autoreleasepool { vk_dump_shared(); } });
		dispatch_resume(src);
	}
	vk_work();  // before any client has a device: what a metalhostd before this one counted is dead
	g_verbose = getenv("X86SIM_VKMTL_LOG") != NULL;
	g_dump_libs = getenv("X86SIM_VKMTL_DUMP") != NULL;
	vk_hook_constant_values();
	vk_borrow_device_methods();
	vk_icb_client_hook();
	vk_segments_hook();
	vk_mesh_stream_hook();
	g_completion_queue = dispatch_queue_create("vkmtl.completion", DISPATCH_QUEUE_SERIAL);
	vk_tile_hooks();
	if (vk_connect() < 0) return;
	uint32_t hello[2] = { VKMTL_VERSION, (uint32_t)getpid() };
	uint32_t rs = 0;
	char* r = vk_call(VKMTL_HELLO, hello, sizeof(hello), &rs);
	if (!r || rs < 32) { VKLOG("mtlvk did not answer HELLO"); free(r); return; }
	VKMTLDevice* d = [[VKMTLDevice alloc] init];
	memcpy(&d->_registryID, r, 8); memcpy(&d->_workingSet, r + 8, 8); memcpy(&d->_maxBufferLength, r + 16, 8);
	uint32_t unified, nl; memcpy(&unified, r + 24, 4); memcpy(&nl, r + 28, 4);
	d->_unified = unified != 0;
	d->_name = [[NSString alloc] initWithBytes:r + 32 length:MIN(nl, rs - 32) encoding:NSUTF8StringEncoding];
	// x86Sim: what mtlvk takes beyond version 1 (an older mtlvk sends nothing here)
	uint32_t features = 0, gpu_profile = 0;
	if (nl <= rs - 32 && rs - 32 - nl >= 4) memcpy(&features, r + 32 + nl, 4);
	// then the feature profile a real device with this GPU reports (native AGX only; an older mtlvk, or 0: none)
	if (nl <= rs - 32 && rs - 32 - nl >= 8) memcpy(&gpu_profile, r + 32 + nl + 4, 4);
	if (nl <= rs - 32 && rs - 32 - nl >= 12) memcpy(&g_vk_offers, r + 32 + nl + 8, 4);
	g_vk_touch = (features & VKMTL_FEATURE_TOUCH) != 0;
	g_vk_icb = (features & VKMTL_FEATURE_ICB) != 0;
	g_vk_as = (features & VKMTL_FEATURE_AS) != 0;
	g_vk_native = (features & VKMTL_FEATURE_NATIVE_AGX) != 0;
	g_vk_re_barrier = (features & VKMTL_FEATURE_RE_BARRIER) != 0;
	g_vk_qbar = (features & VKMTL_FEATURE_QUEUE_BARRIER) != 0;
	g_vk_ts = (features & VKMTL_FEATURE_TIMESTAMPS) != 0;
	g_vk_link_reach = (features & VKMTL_FEATURE_LINK_REACH) != 0;
	g_vk_sparse = (features & VKMTL_FEATURE_SPARSE) != 0;
	g_vk_fmt_holds = (features & VKMTL_FEATURE_FMT_HOLDS) != 0;
	g_vk_event_wait = (features & VKMTL_FEATURE_EVENT_WAIT) != 0;
	g_vk_visibility = (features & VKMTL_FEATURE_VISIBILITY) != 0;
	g_vk_abandon = (features & VKMTL_FEATURE_QUEUE_ABANDON) != 0;
	free(r);
	// MTLDeviceFeatureProfile: 10001 = Mac2 + Common3 (a non-Apple GPU Mac: no tile shaders/imageblocks).
	// The client derives its GPU families and limits from this value alone (docs/protocols/METAL.md section 1).
	// On the native AGX path Apple's own compiled shaders run on the GPU, so the device reports what a real device
	// with that GPU does (the iOS profile mtlvk names: 10 = Apple9 + Metal3, 12 = Apple10); translation keeps 10001.
	const char* prof = getenv("X86SIM_METAL_PROFILE");
	d->_profile = prof && *prof ? strtoul(prof, NULL, 0) : gpu_profile ? gpu_profile : 10001;
	d->_vkid = vk_new_id();
	g_device = d;
	VKLOG("device \"%s\" registryID %#llx featureProfile %lu offers %#x%s", d->_name.UTF8String, d->_registryID, (unsigned long)d->_profile, g_vk_offers,
		g_vk_touch ? "" : " (mtlvk takes no reach reports: it copies every mirror)");
}

id<MTLDevice> VKMTLCreateSystemDefaultDevice(void) {
	pthread_once(&g_once, vk_make_device);
	return [(id<MTLDevice>)g_device retain];
}
NSArray* VKMTLCopyAllDevices(void) {
	pthread_once(&g_once, vk_make_device);
	return g_device ? [[NSArray alloc] initWithObjects:g_device, nil] : [[NSArray alloc] init];
}

// Points every GOT entry of `image_name_part` images that holds `real` at `ours` (the images bind
// MTLCreateSystemDefaultDevice from Metal.framework; chained fixups are resolved at load, so a scan for the
// bound value finds them).
int VKMTLRebind(const char* image_name_part, void* real, void* ours) {
	int patched = 0;
	for (uint32_t i = 0; i < _dyld_image_count(); i++) {
		const char* name = _dyld_get_image_name(i);
		if (!name || !strstr(name, image_name_part)) continue;
		const struct mach_header_64* mh = (const struct mach_header_64*)_dyld_get_image_header(i);
		intptr_t slide = _dyld_get_image_vmaddr_slide(i);
		const struct load_command* lc = (const struct load_command*)(mh + 1);
		for (uint32_t c = 0; c < mh->ncmds; c++, lc = (const struct load_command*)((const char*)lc + lc->cmdsize)) {
			if (lc->cmd != LC_SEGMENT_64) continue;
			const struct segment_command_64* seg = (const struct segment_command_64*)lc;
			if (strncmp(seg->segname, "__DATA", 6) != 0 && strcmp(seg->segname, "__AUTH_CONST") != 0) continue;
			const struct section_64* sect = (const struct section_64*)(seg + 1);
			for (uint32_t s = 0; s < seg->nsects; s++) {
				uint32_t type = sect[s].flags & SECTION_TYPE;
				if (type != S_NON_LAZY_SYMBOL_POINTERS && type != S_LAZY_SYMBOL_POINTERS && strcmp(sect[s].sectname, "__got") != 0 &&
					strcmp(sect[s].sectname, "__auth_got") != 0) continue;
				void** p = (void**)(sect[s].addr + slide);
				size_t n = sect[s].size / sizeof(void*);
				for (size_t k = 0; k < n; k++) {
					if (p[k] != real) continue;
					// a 16 KiB page (cache regions and arm64 segments are 16 KiB-aligned): on a native arm64 Linux host (Apple
					// silicon) a 4 KiB-aligned mprotect is EINVAL, and the store below would fault
					uintptr_t page = (uintptr_t)&p[k] & ~(uintptr_t)16383;
					mprotect((void*)page, 16384, PROT_READ | PROT_WRITE);
					p[k] = ours;
					patched++;
				}
			}
		}
	}
	return patched;
}

// =========================================================================================================
// Mesh and tessellation (wire request VKMTL_MESH_RPS_NEW, render commands 75..84, RPS_NEW's tessellation block;
// linux/mtlvk/src/conn/mesh.rs, conn/tess.rs, tests/metal/native/mesh_tess.md). mtlvk imports mesh-only pipelines
// and direct patch draws exactly and refuses the rest by name: object functions, indirect mesh draws, patch and
// control-point index buffers.

@implementation VKMTLDevice (VKMesh)
- (id<MTLRenderPipelineState>)vkMeshWithDescriptor:(MTLMeshRenderPipelineDescriptor*)d error:(NSError**)error {
	id of = d.objectFunction, mf = d.meshFunction, ff = d.fragmentFunction;
	if (![mf isKindOfClass:[VKMTLFunction class]] || (of && ![of isKindOfClass:[VKMTLFunction class]]) ||
	    (ff && ![ff isKindOfClass:[VKMTLFunction class]])) {
		VKLOG("mesh render pipeline: functions are not ours");
		if (error) *error = vk_error(MTLLibraryErrorDomain, MTLLibraryErrorInternal, "no function", 11);
		return nil;
	}
	// up to 2 views, as an ordinary pipeline: mtlvk repeats a mesh draw for the second (conn/amplify.rs). A pipeline
	// for more is refused here, not by the command buffer of its draws
	if (d.maxVertexAmplificationCount > 2) {
		char t[160];
		int n = snprintf(t, sizeof(t), "a mesh pipeline for %lu views (maxVertexAmplificationCount): Apple GPUs amplify at most 2 views",
		                 (unsigned long)d.maxVertexAmplificationCount);
		VKLOG("REFUSED mesh render pipeline %s: %s", [mf name].UTF8String, t);
		if (error) *error = vk_error(MTLLibraryErrorDomain, MTLLibraryErrorCompileFailure, t, (uint32_t)n);
		return nil;
	}
	vkmtl_meshdesc md;
	memset(&md, 0, sizeof(md));
	md.objectFunction = vid(of); md.meshFunction = vid(mf); md.fragmentFunction = vid(ff);
	for (int i = 0; i < 8; i++) {
		MTLRenderPipelineColorAttachmentDescriptor* c = d.colorAttachments[i];
		if (!c || c.pixelFormat == MTLPixelFormatInvalid) continue;
		md.color[i] = (vkmtl_colorattachment){ (uint32_t)c.pixelFormat, c.blendingEnabled, (uint32_t)c.sourceRGBBlendFactor,
			(uint32_t)c.destinationRGBBlendFactor, (uint32_t)c.rgbBlendOperation, (uint32_t)c.sourceAlphaBlendFactor,
			(uint32_t)c.destinationAlphaBlendFactor, (uint32_t)c.alphaBlendOperation, (uint32_t)c.writeMask, 0 };
	}
	md.depthFormat = (uint32_t)d.depthAttachmentPixelFormat; md.stencilFormat = (uint32_t)d.stencilAttachmentPixelFormat;
	md.rasterSampleCount = (uint32_t)(d.rasterSampleCount ?: 1);
	md.alphaToCoverage = d.alphaToCoverageEnabled; md.alphaToOne = d.alphaToOneEnabled;
	md.rasterizationEnabled = d.rasterizationEnabled;
	md.maxTotalThreadsPerObjectThreadgroup = (uint32_t)d.maxTotalThreadsPerObjectThreadgroup;
	md.maxTotalThreadsPerMeshThreadgroup = (uint32_t)d.maxTotalThreadsPerMeshThreadgroup;
	md.maxTotalThreadgroupsPerMeshGrid = (uint32_t)d.maxTotalThreadgroupsPerMeshGrid;
	md.payloadMemoryLength = (uint32_t)d.payloadMemoryLength;
	uint64_t id_ = vk_new_id();
	wbuf b = { 0 };
	wb_u64(&b, id_); wb_put(&b, &md, sizeof(md));
	uint32_t rs = 0;
	char* r = vk_call(VKMTL_MESH_RPS_NEW, b.p, (uint32_t)b.n, &rs);
	free(b.p);
	int32_t st = -1;
	if (r && rs >= 8) memcpy(&st, r, 4);
	if (st != 0) {
		NSError* e = vk_reply_error(MTLLibraryErrorDomain, MTLLibraryErrorCompileFailure, r, rs, 8);
		VKLOG("mesh render pipeline %s/%s: mtlvk refused: %s", [mf name].UTF8String, ff ? [ff name].UTF8String : "-",
		      e.localizedDescription.UTF8String);
		if (error) *error = e;
		free(r);
		return nil;
	}
	free(r);
	VKMTLRenderPipelineState* p = [[VKMTLRenderPipelineState alloc] init];
	p->_vkid = id_;
	p.label = d.label;
	VKTRACE("mesh render pipeline %llu: %s/%s", id_, [mf name].UTF8String, ff ? [ff name].UTF8String : "-");
	return (id<MTLRenderPipelineState>)p;
}
- (id<MTLRenderPipelineState>)newRenderPipelineStateWithMeshDescriptor:(MTLMeshRenderPipelineDescriptor*)d
	options:(MTLPipelineOption)o reflection:(MTLAutoreleasedRenderPipelineReflection*)refl error:(NSError**)error {
	(void)o;
	if (refl) *refl = nil;
	return [self vkMeshWithDescriptor:d error:error];
}
- (void)newRenderPipelineStateWithMeshDescriptor:(MTLMeshRenderPipelineDescriptor*)d options:(MTLPipelineOption)o
	completionHandler:(MTLNewRenderPipelineStateWithReflectionCompletionHandler)h {
	(void)o;
	NSError* e = nil;
	id<MTLRenderPipelineState> p = [self vkMeshWithDescriptor:d error:&e];
	h(p, nil, e);
	[p release];
}
// MetalSerializer's render pipeline operation reads its descriptor here. The simulator client sends mesh pipelines
// through it too: Metal's serialized MTLMeshRenderPipelineDescriptor after XMS_MESH_RPD_MARKER (simshim_mesh.m).
// The operation then asks newRenderPipelineStateWithDescriptor:options:reflection:error: for the state, and
// vkRenderWithDescriptor:error: sends a mesh descriptor to vkMeshWithDescriptor:error:.
- (id)newRenderPipelineDescriptorWithSerializedData:(dispatch_data_t)data deserializationContext:(id)ctx {
	size_t n = dispatch_data_get_size(data);
	int mesh = 0;
	if (n >= XMS_MESH_RPD_MARKER_LEN) {
		dispatch_data_t head = dispatch_data_create_subrange(data, 0, XMS_MESH_RPD_MARKER_LEN);
		const void* p = NULL;
		size_t hn = 0;
		dispatch_data_t flat = dispatch_data_create_map(head, &p, &hn);
		mesh = xms_has_marker(p, hn);
		dispatch_release(flat);
		dispatch_release(head);
	}
	if (mesh) {
		dispatch_data_t rest = dispatch_data_create_subrange(data, XMS_MESH_RPD_MARKER_LEN, n - XMS_MESH_RPD_MARKER_LEN);
		id d = ((id(*)(id, SEL, dispatch_data_t, id))objc_msgSend)(self,
			sel_registerName("newMeshRenderPipelineDescriptorWithSerializedData:deserializationContext:"), rest, ctx);
		dispatch_release(rest);
		if (!d) VKLOG("mesh render pipeline: Metal read no MTLMeshRenderPipelineDescriptor from %zu bytes", n);
		return d;
	}
	if (!g_deser_render) {
		VKLOG("render pipeline: _MTLDevice has no newRenderPipelineDescriptorWithSerializedData:deserializationContext:");
		return nil;
	}
	return vk_deser_render(self, _cmd, (void*)data, ctx);   // x86Sim link: its linked functions, as for every render pipeline
}
@end

@interface VKMTLRenderCommandEncoder (VKMeshPrivate)
- (void)vkBuffer:(id<MTLBuffer>)b offset:(NSUInteger)o stage:(uint32_t)st index:(NSUInteger)i;
- (void)vkBufferOffset:(NSUInteger)o stage:(uint32_t)st index:(NSUInteger)i;
- (void)vkBytes:(const void*)p length:(NSUInteger)n stage:(uint32_t)st index:(NSUInteger)i;
- (void)vkTexture:(id<MTLTexture>)t stage:(uint32_t)st index:(NSUInteger)i;
- (void)vkSampler:(id<MTLSamplerState>)s stage:(uint32_t)st index:(NSUInteger)i lod:(BOOL)lod min:(float)mn max:(float)mx;
@end

@implementation VKMTLRenderCommandEncoder (VKMesh)
- (void)vkMeshBuffer:(id<MTLBuffer>)b offset:(NSUInteger)o stage:(uint32_t)st index:(NSUInteger)i {
	struct { uint64_t b, o; uint32_t st, i; } c = { vid(b), o, st, (uint32_t)i };
	[_cb keep:b];
	[self cmd:VKMTL_C_RE_MESH_BUFFER data:&c size:sizeof(c)];
}
- (void)vkMeshBufferOffset:(NSUInteger)o stage:(uint32_t)st index:(NSUInteger)i {
	struct { uint64_t o; uint32_t st, i; } c = { o, st, (uint32_t)i };
	[self cmd:VKMTL_C_RE_MESH_BUFFER_OFFSET data:&c size:sizeof(c)];
}
- (void)vkMeshBytes:(const void*)p length:(NSUInteger)n stage:(uint32_t)st index:(NSUInteger)i {
	wbuf b = { 0 };
	wb_u32(&b, st); wb_u32(&b, (uint32_t)i); wb_u32(&b, (uint32_t)n); wb_u32(&b, 0); wb_put(&b, p, n);
	[self cmd:VKMTL_C_RE_MESH_BYTES data:b.p size:(uint32_t)b.n];
	free(b.p);
}
// object stage
- (void)setObjectBuffer:(id<MTLBuffer>)b offset:(NSUInteger)o atIndex:(NSUInteger)i {
	[self vkMeshBuffer:b offset:o stage:VKMTL_MESH_STAGE_OBJECT index:i];
}
- (void)setObjectBuffers:(const id<MTLBuffer> __unsafe_unretained*)bs offsets:(const NSUInteger*)os withRange:(NSRange)r {
	for (NSUInteger k = 0; k < r.length; k++) [self vkMeshBuffer:bs[k] offset:os ? os[k] : 0 stage:VKMTL_MESH_STAGE_OBJECT index:r.location + k];
}
- (void)setObjectBufferOffset:(NSUInteger)o atIndex:(NSUInteger)i { [self vkMeshBufferOffset:o stage:VKMTL_MESH_STAGE_OBJECT index:i]; }
- (void)setObjectBytes:(const void*)p length:(NSUInteger)n atIndex:(NSUInteger)i {
	[self vkMeshBytes:p length:n stage:VKMTL_MESH_STAGE_OBJECT index:i];
}
// mesh stage
- (void)setMeshBuffer:(id<MTLBuffer>)b offset:(NSUInteger)o atIndex:(NSUInteger)i {
	[self vkMeshBuffer:b offset:o stage:VKMTL_MESH_STAGE_MESH index:i];
}
- (void)setMeshBuffers:(const id<MTLBuffer> __unsafe_unretained*)bs offsets:(const NSUInteger*)os withRange:(NSRange)r {
	for (NSUInteger k = 0; k < r.length; k++) [self vkMeshBuffer:bs[k] offset:os ? os[k] : 0 stage:VKMTL_MESH_STAGE_MESH index:r.location + k];
}
- (void)setMeshBufferOffset:(NSUInteger)o atIndex:(NSUInteger)i { [self vkMeshBufferOffset:o stage:VKMTL_MESH_STAGE_MESH index:i]; }
- (void)setMeshBytes:(const void*)p length:(NSUInteger)n atIndex:(NSUInteger)i {
	[self vkMeshBytes:p length:n stage:VKMTL_MESH_STAGE_MESH index:i];
}
// textures and samplers of the object and mesh stages: C_RE_TEXTURE / C_RE_SAMPLER with the mesh commands' stage
// numbers (mtlvk binds them on the stage; MTL4 argument tables at the object and mesh stages arrive here too)
#define VK_STAGE_TEXTURES(Stage, ST)                                                                                       \
	-(void)set##Stage##Texture : (id<MTLTexture>)t atIndex : (NSUInteger)i { [self vkTexture:t stage:ST index:i]; }         \
	-(void)set##Stage##Textures : (const id<MTLTexture> __unsafe_unretained*)ts withRange : (NSRange)r {                    \
		for (NSUInteger k = 0; k < r.length; k++) [self vkTexture:ts[k] stage:ST index:r.location + k];                    \
	}                                                                                                                      \
	-(void)set##Stage##SamplerState : (id<MTLSamplerState>)s atIndex : (NSUInteger)i {                                     \
		[self vkSampler:s stage:ST index:i lod:NO min:0 max:0];                                                            \
	}                                                                                                                      \
	-(void)set##Stage##SamplerState : (id<MTLSamplerState>)s lodMinClamp : (float)mn lodMaxClamp : (float)mx              \
		atIndex : (NSUInteger)i { [self vkSampler:s stage:ST index:i lod:YES min:mn max:mx]; }                             \
	-(void)set##Stage##SamplerStates : (const id<MTLSamplerState> __unsafe_unretained*)ss withRange : (NSRange)r {         \
		for (NSUInteger k = 0; k < r.length; k++) [self vkSampler:ss[k] stage:ST index:r.location + k lod:NO min:0 max:0]; \
	}                                                                                                                      \
	-(void)set##Stage##SamplerStates : (const id<MTLSamplerState> __unsafe_unretained*)ss                                  \
		lodMinClamps : (const float*)mn lodMaxClamps : (const float*)mx withRange : (NSRange)r {                           \
		for (NSUInteger k = 0; k < r.length; k++)                                                                          \
			[self vkSampler:ss[k] stage:ST index:r.location + k lod:YES min:mn[k] max:mx[k]];                              \
	}
VK_STAGE_TEXTURES(Object, VKMTL_MESH_STAGE_OBJECT)
VK_STAGE_TEXTURES(Mesh, VKMTL_MESH_STAGE_MESH)
// draws
- (void)drawMeshThreadgroups:(MTLSize)g threadsPerObjectThreadgroup:(MTLSize)o threadsPerMeshThreadgroup:(MTLSize)m {
	uint32_t c[9] = { (uint32_t)g.width, (uint32_t)g.height, (uint32_t)g.depth, (uint32_t)o.width, (uint32_t)o.height,
		(uint32_t)o.depth, (uint32_t)m.width, (uint32_t)m.height, (uint32_t)m.depth };
	[self cmd:VKMTL_C_RE_DRAW_MESH_THREADGROUPS data:c size:sizeof(c)];
}
- (void)drawMeshThreads:(MTLSize)t threadsPerObjectThreadgroup:(MTLSize)o threadsPerMeshThreadgroup:(MTLSize)m {
	uint32_t c[9] = { (uint32_t)t.width, (uint32_t)t.height, (uint32_t)t.depth, (uint32_t)o.width, (uint32_t)o.height,
		(uint32_t)o.depth, (uint32_t)m.width, (uint32_t)m.height, (uint32_t)m.depth };
	[self cmd:VKMTL_C_RE_DRAW_MESH_THREADS data:c size:sizeof(c)];
}
- (void)drawMeshThreadgroupsWithIndirectBuffer:(id<MTLBuffer>)ib indirectBufferOffset:(NSUInteger)io
	threadsPerObjectThreadgroup:(MTLSize)o threadsPerMeshThreadgroup:(MTLSize)m {
	struct { uint64_t ib, io; uint32_t s[6]; } c = { vid(ib), io, { (uint32_t)o.width, (uint32_t)o.height, (uint32_t)o.depth,
		(uint32_t)m.width, (uint32_t)m.height, (uint32_t)m.depth } };
	[_cb keep:ib];
	[self cmd:VKMTL_C_RE_DRAW_MESH_INDIRECT data:&c size:sizeof(c)];
}
- (void)setObjectThreadgroupMemoryLength:(NSUInteger)n atIndex:(NSUInteger)i {
	uint32_t c[4] = { VKMTL_MESH_STAGE_OBJECT, (uint32_t)i, (uint32_t)MIN(n, UINT32_MAX), 0 };
	[self cmd:VKMTL_C_RE_TGMEM data:c size:sizeof(c)];
}
// what the encoder cannot carry: the command buffer fails with the reason (VKMTL_C_RE_REFUSE), never draws without it
- (void)vkRefuse:(const char*)text {
	VKLOG("REFUSED render encoder: %s", text);
	uint32_t n = (uint32_t)strlen(text);
	wbuf b = { 0 };
	wb_u32(&b, n); wb_put(&b, text, n);
	[self cmd:VKMTL_C_RE_REFUSE data:b.p size:(uint32_t)b.n];
	free(b.p);
}
// tessellation: mtlvk draws direct patch draws natively and refuses the rest by name (mesh_tess.md), never drops a draw
- (void)setTessellationFactorBuffer:(id<MTLBuffer>)b offset:(NSUInteger)o instanceStride:(NSUInteger)s {
	struct { uint64_t b, o; uint32_t s, pad; } c = { vid(b), o, (uint32_t)s, 0 };
	if (b) [_cb keep:b];
	[self cmd:VKMTL_C_RE_TESS_FACTOR_BUFFER data:&c size:sizeof(c)];
}
- (void)setTessellationFactorScale:(float)scale {
	struct { float scale; uint32_t pad; } c = { scale, 0 };
	[self cmd:VKMTL_C_RE_TESS_FACTOR_SCALE data:&c size:sizeof(c)];
}
- (void)drawPatches:(NSUInteger)n patchStart:(NSUInteger)s patchCount:(NSUInteger)count patchIndexBuffer:(id<MTLBuffer>)pib
	patchIndexBufferOffset:(NSUInteger)pio instanceCount:(NSUInteger)i baseInstance:(NSUInteger)bi {
	struct { uint32_t n, s, count, i, bi, pad; uint64_t pib, pio; } c = { (uint32_t)n, (uint32_t)s, (uint32_t)count, (uint32_t)i,
		(uint32_t)bi, 0, vid(pib), pio };
	if (pib) [_cb keep:pib];
	[self cmd:VKMTL_C_RE_DRAW_PATCHES data:&c size:sizeof(c)];
}
- (void)drawPatches:(NSUInteger)n patchStart:(NSUInteger)s patchCount:(NSUInteger)count patchIndexBuffer:(id<MTLBuffer>)pib
	patchIndexBufferOffset:(NSUInteger)pio {
	[self drawPatches:n patchStart:s patchCount:count patchIndexBuffer:pib patchIndexBufferOffset:pio instanceCount:1 baseInstance:0];
}
- (void)drawIndexedPatches:(NSUInteger)n patchStart:(NSUInteger)s patchCount:(NSUInteger)count patchIndexBuffer:(id<MTLBuffer>)pib
	patchIndexBufferOffset:(NSUInteger)pio controlPointIndexBuffer:(id<MTLBuffer>)cib controlPointIndexBufferOffset:(NSUInteger)cio
	instanceCount:(NSUInteger)i baseInstance:(NSUInteger)bi {
	struct { uint32_t n, s, count, i, bi, pad; uint64_t pib, pio, cib, cio; } c = { (uint32_t)n, (uint32_t)s, (uint32_t)count,
		(uint32_t)i, (uint32_t)bi, 0, vid(pib), pio, vid(cib), cio };
	if (pib) [_cb keep:pib];
	if (cib) [_cb keep:cib];
	[self cmd:VKMTL_C_RE_DRAW_INDEXED_PATCHES data:&c size:sizeof(c)];
}
- (void)drawIndexedPatches:(NSUInteger)n patchStart:(NSUInteger)s patchCount:(NSUInteger)count patchIndexBuffer:(id<MTLBuffer>)pib
	patchIndexBufferOffset:(NSUInteger)pio controlPointIndexBuffer:(id<MTLBuffer>)cib controlPointIndexBufferOffset:(NSUInteger)cio {
	[self drawIndexedPatches:n patchStart:s patchCount:count patchIndexBuffer:pib patchIndexBufferOffset:pio controlPointIndexBuffer:cib
		controlPointIndexBufferOffset:cio instanceCount:1 baseInstance:0];
}
@end

// The tile stage of a render encoder (MTL4 render encoders replay theirs here too, and the simulator client's reach it
// through vk_tile_send): every call reaches mtlvk's tile stage (conn/tile.rs: a native build runs the tile function, the
// plain build refuses tile pipelines and tile threadgroup memory by name); none is dropped as an unknown selector.
@implementation VKMTLRenderCommandEncoder (VKTile)
- (void)setTileBuffer:(id<MTLBuffer>)b offset:(NSUInteger)o atIndex:(NSUInteger)i { [self vkBuffer:b offset:o stage:VKMTL_TILE_STAGE index:i]; }
- (void)setTileBuffers:(const id<MTLBuffer> __unsafe_unretained*)bs offsets:(const NSUInteger*)os withRange:(NSRange)r {
	for (NSUInteger k = 0; k < r.length; k++) [self vkBuffer:bs[k] offset:os ? os[k] : 0 stage:VKMTL_TILE_STAGE index:r.location + k];
}
- (void)setTileBufferOffset:(NSUInteger)o atIndex:(NSUInteger)i { [self vkBufferOffset:o stage:VKMTL_TILE_STAGE index:i]; }
- (void)setTileBytes:(const void*)p length:(NSUInteger)n atIndex:(NSUInteger)i { [self vkBytes:p length:n stage:VKMTL_TILE_STAGE index:i]; }
VK_STAGE_TEXTURES(Tile, VKMTL_TILE_STAGE)
#undef VK_STAGE_TEXTURES
- (void)dispatchThreadsPerTile:(MTLSize)s {
	uint32_t c[2] = { (uint32_t)s.width, (uint32_t)s.height };
	[self cmd:VKMTL_C_RE_DISPATCH_TILE data:c size:sizeof(c)];
}
- (void)setThreadgroupMemoryLength:(NSUInteger)n offset:(NSUInteger)o atIndex:(NSUInteger)i {
	if (n) _tileMemory = YES;
	// Each encoder of a parallel one, or of a pass that was suspended, is a pass of its own to mtlvk, whose tiles' memory
	// begins at zero. Where an earlier encoder of the pass had some, this one's length goes as 0: mtlvk then refuses the
	// tile functions and the draws that take the argument, and an encoder that only sets it runs.
	if (n && _goesOn && _cb->_tileMemory) {
		VK_GAP_ONCE("setThreadgroupMemoryLength:offset:atIndex: in a later encoder of a parallel render encoder or in a resumed "
		            "pass, where an earlier encoder of the pass set one: the tiles' threadgroup memory is not carried across, so "
		            "what takes the argument is refused as having no memory");
		n = o = 0;
	}
	uint32_t c[4] = { VKMTL_TILE_STAGE, (uint32_t)i, (uint32_t)n, (uint32_t)o };
	[self cmd:VKMTL_C_RE_TGMEM data:c size:sizeof(c)];
}
@end

// ---------------------------------------------------------------------------------------------------------
// Mesh commands from the simulator client (host/simshim/compat/simshim_meshstream.h, simshim_mesh.m). Its render
// encoder writes object and mesh stage binds, mesh draws and refusals into MetalSerializer's render stream as command
// types past Apple's last (0x98), where MetalSerializer's render decoder stops ("Unrecognized command"). A render
// segment holding any is decoded in pieces: the decoder takes the commands up to the next of ours (its iterator cut
// there), then ours goes to the decoder's render encoder (the VKMesh methods above), and so on. Every piece but the
// first is a continuation of the encoder and every piece but the last leaves it open (the segment header's
// continuation and "more" bytes), so the encoder begins and ends once, where the segment says. A segment with none of
// ours goes to the decoder as it is.

static void (*g_render_decode)(id, SEL, const uint8_t*, id);
static ptrdiff_t g_it_buffer = -1, g_it_offset = -1, g_it_length = -1, g_dec_deserializer = -1, g_dec_encoder = -1;
static SEL g_get_buffer, g_get_texture, g_get_sampler;

static ptrdiff_t vk_ivar(Class c, const char* name, char type) {
	Ivar v = c ? class_getInstanceVariable(c, name) : NULL;
	return v && ivar_getTypeEncoding(v)[0] == type ? ivar_getOffset(v) : -1;
}

static id vk_ref(id deser, SEL get, uint32_t ref) {
	return ref ? ((id(*)(id, SEL, uint32_t))objc_msgSend)(deser, get, ref) : nil;
}

static void vk_mesh_apply(VKMTLRenderCommandEncoder* e, id deser, uint32_t type, const uint8_t* p, uint64_t n) {
	char t[512];
	if (!xms_payload_ok(type, p, n)) {
		snprintf(t, sizeof t, "mesh command %#x of %llu bytes from the simulator client that metalhostd cannot read", type,
			(unsigned long long)n);
		[e vkRefuse:t];
		return;
	}
	switch (type) {
	case XMS_BUFFER: {
		struct xms_buffer c;
		memcpy(&c, p, sizeof c);
		id b = vk_ref(deser, g_get_buffer, c.ref);
		if (c.ref && !b) break;
		[e vkMeshBuffer:b offset:c.offset stage:c.stage index:c.index];
		return;
	}
	case XMS_BUFFER_OFFSET: {
		struct xms_buffer_offset c;
		memcpy(&c, p, sizeof c);
		[e vkMeshBufferOffset:c.offset stage:c.stage index:c.index];
		return;
	}
	case XMS_BYTES: {
		struct xms_bytes c;
		memcpy(&c, p, sizeof c);
		[e vkMeshBytes:p + sizeof c length:c.length stage:c.stage index:c.index];
		return;
	}
	case XMS_TEXTURE: {
		struct xms_texture c;
		memcpy(&c, p, sizeof c);
		id x = vk_ref(deser, g_get_texture, c.ref);
		if (c.ref && !x) break;
		[e vkTexture:x stage:c.stage index:c.index];
		return;
	}
	case XMS_SAMPLER: {
		struct xms_sampler c;
		memcpy(&c, p, sizeof c);
		id s = vk_ref(deser, g_get_sampler, c.ref);
		if (c.ref && !s) break;
		[e vkSampler:s stage:c.stage index:c.index lod:c.lod != 0 min:c.min max:c.max];
		return;
	}
	case XMS_DRAW: {
		struct xms_draw c;
		memcpy(&c, p, sizeof c);
		MTLSize g = MTLSizeMake(c.grid[0], c.grid[1], c.grid[2]), o = MTLSizeMake(c.object[0], c.object[1], c.object[2]),
			m = MTLSizeMake(c.mesh[0], c.mesh[1], c.mesh[2]);
		if (c.kind == XMS_DRAW_THREADS) [e drawMeshThreads:g threadsPerObjectThreadgroup:o threadsPerMeshThreadgroup:m];
		else [e drawMeshThreadgroups:g threadsPerObjectThreadgroup:o threadsPerMeshThreadgroup:m];
		return;
	}
	case XMS_DRAW_INDIRECT: {
		struct xms_draw_indirect c;
		memcpy(&c, p, sizeof c);
		id b = vk_ref(deser, g_get_buffer, c.ref);
		if (!b) break;
		[e drawMeshThreadgroupsWithIndirectBuffer:b indirectBufferOffset:c.offset
			threadsPerObjectThreadgroup:MTLSizeMake(c.object[0], c.object[1], c.object[2])
			threadsPerMeshThreadgroup:MTLSizeMake(c.mesh[0], c.mesh[1], c.mesh[2])];
		return;
	}
	case XMS_OBJECT_MEMORY: {
		struct xms_object_memory c;
		memcpy(&c, p, sizeof c);
		[e setObjectThreadgroupMemoryLength:c.length atIndex:c.index];
		return;
	}
	case XMS_REFUSE: {
		uint32_t len;
		memcpy(&len, p, 4);
		snprintf(t, sizeof t, "%.*s", (int)len, (const char*)p + sizeof(struct xms_refuse));
		[e vkRefuse:t];
		return;
	}
	}
	snprintf(t, sizeof t, "mesh command %#x from the simulator client names an object metalhostd does not have", type);
	[e vkRefuse:t];
}

static void vk_render_decode(id self, SEL _cmd, const uint8_t* header, id it) {
	char* itp = (char*)it;
	const uint8_t* buf = *(const uint8_t**)(itp + g_it_buffer);
	uint64_t* off = (uint64_t*)(itp + g_it_offset);
	uint64_t* len = (uint64_t*)(itp + g_it_length);
	uint64_t end = *len;
	if (xms_find(buf, *off, end) >= end) {
		g_render_decode(self, _cmd, header, it);
		return;
	}
	uint8_t h[8];  // the segment header: u32 length, u8 encoder type, u8 continuation, u8 more, u8 pad
	memcpy(h, header, sizeof h);
	for (int first = 1;; first = 0) {
		uint64_t at = xms_find(buf, *off, end);
		h[5] = first ? header[5] : 1;
		h[6] = at < end ? 1 : header[6];
		*len = at;
		@try {
			g_render_decode(self, _cmd, h, it);
		} @finally {
			*len = end;
		}
		if (at >= end) return;
		if (*off != at)
			VKLOG("mesh stream: the render decoder stopped at %llu, before the mesh command at %llu", (unsigned long long)*off,
				(unsigned long long)at);
		uint32_t type, size;
		memcpy(&type, buf + at, 4);
		memcpy(&size, buf + at + 4, 4);
		id e = *(id*)((char*)self + g_dec_encoder), deser = *(id*)((char*)self + g_dec_deserializer);
		if ([e isKindOfClass:[VKMTLRenderCommandEncoder class]]) vk_mesh_apply(e, deser, type, buf + at + 8, size - 8);
		else VKLOG("mesh stream: command %#x for a render encoder of class %s: not carried", type, e ? class_getName([e class]) : "nil");
		*off = at + size;
	}
}

static void vk_mesh_stream_hook(void) {
	Class dec = objc_getClass("MTLDeserializerRenderDecoder"), itc = objc_getClass("MTLByteIterator");
	Method m = dec ? class_getInstanceMethod(dec, sel_registerName("decodeWithHeader:withIterator:")) : NULL;
	g_it_buffer = vk_ivar(itc, "buffer", '^');
	g_it_offset = vk_ivar(itc, "currentOffset", 'Q');
	g_it_length = vk_ivar(itc, "length", 'Q');
	g_dec_deserializer = vk_ivar(dec, "deserializer", '@');
	g_dec_encoder = vk_ivar(dec, "renderEncoder", '@');
	if (!m || method_getNumberOfArguments(m) != 4 || method_getTypeEncoding(m)[0] != 'v' || g_it_buffer < 0 || g_it_offset < 0 ||
	    g_it_length < 0 || g_dec_deserializer < 0 || g_dec_encoder < 0) {
		VKLOG("MetalSerializer's render decoder is not the one written for: the simulator client's mesh commands are not carried");
		return;
	}
	g_get_buffer = sel_registerName("getBufferForReference:");
	g_get_texture = sel_registerName("getTextureForReference:");
	g_get_sampler = sel_registerName("getSamplerStateForReference:");
	g_render_decode = (void (*)(id, SEL, const uint8_t*, id))method_setImplementation(m, (IMP)vk_render_decode);
}
