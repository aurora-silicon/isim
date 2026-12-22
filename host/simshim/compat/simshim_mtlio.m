// x86Sim: MTLIO (fast resource loading) for simulator clients: MTLDevice's IO file handles and IO command queues, and
// the MTLIOCompressionContext functions that write the pack files compressed handles read.
//
// The simulator runtime (iOS 27.3) has no MTLIO: its Metal has no MTLIO class, function or selector, and MTLSimDevice
// none of the device methods (an app that asks gets "unrecognized selector"). It all lives here, in the client, and the
// GPU sees only Metal 3 calls the simulator already carries:
// - a file handle is an open file descriptor; a compressed one also holds the pack file's chunk table
//   (simshim_mtlio_codec.c, which describes the format and where each codec comes from);
// - an IO command buffer's loads run on worker threads, at most maxCommandsInFlight at a time for the queue: they read
//   (and decode) straight into the destination's memory (loadBytes, shared buffers), or into a buffer the texture's
//   replaceRegion copies from (shared textures), or into a shared staging buffer that a blit on the queue's own Metal
//   command queue copies into the resource (private buffers and textures). Staging comes from the queue's scratch
//   buffer allocator when it has one (nil: the command buffer is cancelled, as the header says);
// - ordering is Metal's: loads between two barriers run concurrently; addBarrier and signalEvent wait for every load
//   before them and for their copies to finish on the GPU; signalEvent then sets the event's signaled value;
//   waitForEvent holds the commands after it until the event reaches the value. A serial queue runs its command
//   buffers one at a time in commit order; a concurrent one runs them at once except across enqueueBarrier;
// - a load that fails (a short read, a chunk that does not decode, a failed GPU copy) ends the command buffer: no new
//   command starts, and it completes with MTLIOStatusError and an NSError that names the command and the reason.
//   tryCancel stops it the same way with MTLIOStatusCancelled.
// What cannot be carried is refused by name, never written wrong: a handle with a refused compression method (LZBitmap:
// simshim_mtlio_codec.c) is nil and an NSError; a load into a texture whose format, type or storage cannot be loaded
// exactly (depth and stencil, PVRTC, 4:2:2, multisample, memoryless, framebuffer-only), or with a region, stride or
// range outside its destination, marks its command buffer, which then runs none of its commands and completes with
// MTLIOStatusError and that error. Errors use MTLIOErrorDomain ("MTLIOError", as Metal's).
// X86SIM_MTLIO=log prints each command buffer's commands and result.
#import <Metal/Metal.h>
#include <dispatch/dispatch.h>
#include <errno.h>
#include <fcntl.h>
#include <mach-o/dyld.h>
#include <objc/runtime.h>
#include <pthread.h>
#include <stdarg.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/stat.h>
#include <unistd.h>

#include "simshim_mtlio_codec.h"

#pragma clang diagnostic ignored "-Wunguarded-availability"
#pragma clang diagnostic ignored "-Wunguarded-availability-new"
#pragma clang diagnostic ignored "-Wdeprecated-declarations"

// libsimshim links no Foundation or Metal: their classes are looked up at run time (every Metal client has both)
#define CLS(n) ((Class)objc_getClass(#n))
#define X86_EXPORT __attribute__((visibility("default")))

static int io_log;

static void io_say(const char* fmt, ...) __attribute__((format(printf, 1, 2)));
static void io_say(const char* fmt, ...)
{
	va_list ap;
	va_start(ap, fmt);
	fputs("simshim mtlio: ", stderr);
	vfprintf(stderr, fmt, ap);
	fputc('\n', stderr);
	va_end(ap);
}

static NSString* io_str(const char* fmt, ...) __attribute__((format(printf, 1, 2)));
static NSString* io_str(const char* fmt, ...)
{
	char buf[1024];
	va_list ap;
	va_start(ap, fmt);
	int n = vsnprintf(buf, sizeof buf, fmt, ap);
	va_end(ap);
	if (n >= (int)sizeof buf) {  // cut short: drop a character the cut split
		size_t e = sizeof buf - 1, s = e;
		while (s && (buf[s - 1] & 0xc0) == 0x80) s--;
		if (s && (unsigned char)buf[s - 1] >= 0xc0) {
			unsigned char lead = (unsigned char)buf[s - 1];
			size_t want = lead >= 0xf0 ? 4 : lead >= 0xe0 ? 3 : 2;
			if (e - (s - 1) < want) buf[s - 1] = 0;
		}
	}
	// a path that is not UTF-8, or a reason cut in the middle of a character before it got here: Latin-1 takes any bytes
	CFStringRef s = CFStringCreateWithCString(NULL, buf, kCFStringEncodingUTF8);
	if (!s) s = CFStringCreateWithCString(NULL, buf, kCFStringEncodingISOLatin1);
	return (__bridge_transfer NSString*)s;
}

static NSMutableArray* io_array(void)
{
	return (__bridge_transfer NSMutableArray*)CFArrayCreateMutable(NULL, 0, &kCFTypeArrayCallBacks);
}

// An NSError in MTLIOErrorDomain: what is its description, why (if any) its failure reason
static NSError* io_error(NSInteger code, NSString* what, NSString* why)
{
	id keys[2] = {@"NSLocalizedDescription", @"NSLocalizedFailureReason"};
	id objs[2] = {what ? what : @"x86Sim MTLIO error", why};
	id info = [CLS(NSDictionary) dictionaryWithObjects:objs forKeys:keys count:why ? 2 : 1];
	return [CLS(NSError) errorWithDomain:MTLIOErrorDomain code:code userInfo:info];
}

static const char* io_cstr(NSString* s) { return s ? [s UTF8String] : "(null)"; }

// ---------------------------------------------------------------------------------------------------------------------
// File handles

@interface X86SimMTLIOFileHandle : NSObject <MTLIOFileHandle> {
@public
	int fd, packed;
	mtlio_pack pack;
	NSString* path;
}
@property (nullable, copy, atomic) NSString* label;
@end

@implementation X86SimMTLIOFileHandle
- (void)dealloc
{
	if (packed) mtlio_pack_close(&pack);
	if (fd >= 0) close(fd);
}
@end

// [off, off + n) of the handle's data into dst: 0, or -1 with why. A compressed read of more than a few chunks decodes
// its chunks on several threads.
static int handle_read(X86SimMTLIOFileHandle* h, uint64_t off, void* dst, uint64_t n, char* why, size_t len)
{
	if (h->packed) {
		uint64_t piece = h->pack.chunk * 4, first = off / piece * piece;
		size_t count = n ? (size_t)((off + n - first + piece - 1) / piece) : 0;
		if (count <= 1) return mtlio_pack_read(&h->pack, off, dst, n, why, len);
		if (off > h->pack.length || n > h->pack.length - off) return mtlio_pack_read(&h->pack, off, dst, n, why, len);
		__block int failed = 0;
		dispatch_apply(count, DISPATCH_APPLY_AUTO, ^(size_t i) {
			uint64_t a = first + i * piece, b = a + piece;
			if (a < off) a = off;
			if (b > off + n) b = off + n;
			char w[512];
			if (mtlio_pack_read(&h->pack, a, (uint8_t*)dst + (a - off), b - a, w, sizeof w) &&
				!__atomic_exchange_n(&failed, 1, __ATOMIC_ACQ_REL))
				snprintf(why, len, "%s", w);  // the first failure's reason
		});
		return failed ? -1 : 0;
	}
	uint64_t got = 0;
	while (got < n) {
		size_t want = n - got > ((uint64_t)1 << 30) ? ((size_t)1 << 30) : (size_t)(n - got);
		ssize_t r = pread(h->fd, (char*)dst + got, want, (off_t)(off + got));
		if (r < 0 && errno == EINTR) continue;
		if (r < 0) return snprintf(why, len, "reading %s failed: %s", io_cstr(h->path), strerror(errno)), -1;
		if (r == 0) {
			struct stat st;
			unsigned long long size = fstat(h->fd, &st) == 0 ? (unsigned long long)st.st_size : 0;
			return snprintf(why, len, "it reads %llu bytes at %llu, past the end of %s (%llu bytes)",
				(unsigned long long)n, (unsigned long long)off, io_cstr(h->path), size), -1;
		}
		got += (uint64_t)r;
	}
	return 0;
}

// newIOFileHandleWithURL:(compressionMethod:)error: (method -1: not compressed). Metal's own errors: a URL that is not
// a file, Foundation's error for one that is not reachable, open's errno, a file that is not regular, and a compressed
// handle whose file has no pack header. A method that is refused here is nil and an NSError too, never an abort.
static id io_handle(NSURL* url, NSInteger method, NSError** error) __attribute__((ns_returns_retained));
static id io_handle(NSURL* url, NSInteger method, NSError** error)
{
	if (error) *error = nil;
	if (!url || ![url isFileURL]) {
		if (error) *error = io_error(MTLIOErrorURLInvalid, @"URL is not a file", nil);
		return nil;
	}
	NSError* e = nil;
	if (![url checkResourceIsReachableAndReturnError:&e]) {
		if (error) *error = e;
		return nil;
	}
	if (method >= 0) {
		const char* no = method < MTLIO_METHODS ? mtlio_method_refusal((int)method) : "not an MTLIOCompressionMethod";
		if (no) {
			io_say("refused: a handle compressed with method %ld: %s", (long)method, no);
			if (error)
				*error = io_error(MTLIOErrorInternal, io_str("x86Sim MTLIO: compression method %ld is not carried", (long)method),
					io_str("%s", no));
			return nil;
		}
	}
	const char* path = [url fileSystemRepresentation];
	int fd = path ? open(path, O_RDONLY | O_CLOEXEC) : -1;
	if (fd < 0) {
		int en = path ? errno : ENOENT;
		if (error) *error = io_error(en, io_str("%s", strerror(en)), nil);
		return nil;
	}
	struct stat st;
	NSString* bad = fstat(fd, &st) != 0 ? @"Internal Error" : !S_ISREG(st.st_mode) ? @"Not a regular file" : nil;
	if (bad) {
		close(fd);
		if (error) *error = io_error(MTLIOErrorInternal, bad, nil);
		return nil;
	}
	X86SimMTLIOFileHandle* h = [X86SimMTLIOFileHandle new];
	h->fd = fd;
	h->path = [url path];
	if (method >= 0) {
		char why[512];
		if (mtlio_pack_open(&h->pack, fd, (int)method, why, sizeof why)) {
			if (io_log) io_say("%s is not a %s pack file: %s", path, mtlio_method_name((int)method), why);
			if (error)
				*error = io_error(EINVAL,
					@"Failed to create compression context because file was not compressed with MTLIOCompressionContext",
					io_str("x86Sim MTLIO: %s: %s", path, why));
			return nil;  // its dealloc closes fd
		}
		h->packed = 1;
	}
	return h;  // new*: +1, with no autorelease (ns_returns_retained), as the selector's family says
}

// the IMPs of newIO*: they return +1 (ns_returns_retained, or ARC adds an autorelease at -O0)
static id dev_io_handle(id self, SEL _cmd, NSURL* url, NSError** error) __attribute__((ns_returns_retained));
static id dev_io_handle(id self, SEL _cmd, NSURL* url, NSError** error) { return io_handle(url, -1, error); }
static id dev_io_handle_m(id self, SEL _cmd, NSURL* url, MTLIOCompressionMethod m, NSError** error)
	__attribute__((ns_returns_retained));
static id dev_io_handle_m(id self, SEL _cmd, NSURL* url, MTLIOCompressionMethod m, NSError** error)
{
	return io_handle(url, m < 0 ? MTLIO_METHODS : m, error);
}

// ---------------------------------------------------------------------------------------------------------------------
// Pixel formats a load can write: bytes per block and the block's size (1x1 for ordinary formats). NULL, or why not.

static const char* io_fmt(MTLPixelFormat f, unsigned* bpb, unsigned* bw, unsigned* bh)
{
	static const unsigned char astc[15][2] = {{4, 4}, {5, 4}, {5, 5}, {6, 5}, {6, 6}, {0, 0}, {8, 5}, {8, 6}, {8, 8},
		{10, 5}, {10, 6}, {10, 8}, {10, 10}, {12, 10}, {12, 12}};
	unsigned v = (unsigned)f, b = 0;
	*bw = *bh = 1;
	if (v == 1 || (v >= 10 && v <= 14)) b = 1;  // A8, R8
	else if ((v >= 20 && v <= 25) || (v >= 30 && v <= 34) || (v >= 40 && v <= 43)) b = 2;  // R16, RG8, 16-bit packed
	else if ((v >= 53 && v <= 55) || (v >= 60 && v <= 65) || (v >= 70 && v <= 74) || v == 80 || v == 81 ||
		(v >= 90 && v <= 94) || v == 554 || v == 555)
		b = 4;  // R32, RG16, RGBA8, BGRA8, 10-bit, RG11B10, RGB9E5, BGR10_XR
	else if ((v >= 103 && v <= 105) || (v >= 110 && v <= 115) || v == 552 || v == 553) b = 8;  // RG32, RGBA16, BGRA10_XR
	else if (v >= 123 && v <= 125) b = 16;  // RGBA32
	else if (v == 130 || v == 131 || v == 140 || v == 141 || (v >= 170 && v <= 173) || (v >= 180 && v <= 183))
		b = 8, *bw = *bh = 4;  // BC1, BC4, EAC R11, ETC2 RGB8 and RGB8A1
	else if ((v >= 132 && v <= 135) || (v >= 142 && v <= 143) || (v >= 150 && v <= 153) || (v >= 174 && v <= 179))
		b = 16, *bw = *bh = 4;  // BC2, BC3, BC5, BC6H, BC7, EAC RG11 and RGBA8
	else {
		unsigned base = v >= 222 ? 222 : v >= 204 ? 204 : 186;
		if (v >= 186 && v <= 236 && v - base < 15 && astc[v - base][0]) {
			*bw = astc[v - base][0], *bh = astc[v - base][1];
			b = 16;  // ASTC
		}
	}
	*bpb = b;
	if (b) return NULL;
	if (v >= 160 && v <= 167) return "PVRTC";
	if (v == 240 || v == 241) return "a 4:2:2 format";
	if (v >= 250 && v <= 262) return "a depth or stencil format";
	return "not a format a load can write";
}

// ---------------------------------------------------------------------------------------------------------------------
// Queues and command buffers

enum { IO_LOAD_BYTES, IO_LOAD_BUFFER, IO_LOAD_TEXTURE, IO_BARRIER, IO_SIGNAL, IO_WAIT, IO_STATUS };
static const char* const io_kind[] = {"loadBytes", "loadBuffer", "loadTexture", "addBarrier", "signalEvent", "waitForEvent",
	"copyStatusToBuffer"};

@interface X86SimMTLIOCommand : NSObject {
@public
	int kind, priv;
	NSUInteger index;
	X86SimMTLIOFileHandle* handle;
	uint64_t off, span;  // the source range
	void* bytes;
	id<MTLBuffer> buffer;
	NSUInteger boff;
	id<MTLTexture> tex;
	NSUInteger slice, level, bpr, bpi;
	MTLSize size;
	MTLOrigin origin;
	id<MTLSharedEvent> event;
	uint64_t value;
}
@end
@implementation X86SimMTLIOCommand
@end

@class X86SimMTLIOCommandBuffer;

@interface X86SimMTLIOCommandQueue : NSObject <MTLIOCommandQueue> {
@public
	id<MTLDevice> device;
	MTLIOCommandQueueType type;
	dispatch_qos_class_t qos;
	dispatch_semaphore_t cb_slots, cmd_slots;
	id<MTLIOScratchBufferAllocator> allocator;
	pthread_mutex_t mu;
	NSMutableArray* items;  // committed or enqueued command buffers not started yet, and barriers (kCFNull)
	NSUInteger running;
	id<MTLCommandQueue> gpu;  // the copies into private resources
	id listener;              // MTLSharedEventListener, for waitForEvent
}
@property (nullable, copy, atomic) NSString* label;
@end

@interface X86SimMTLIOCommandBuffer : NSObject <MTLIOCommandBuffer> {
@public
	X86SimMTLIOCommandQueue* queue;
	NSMutableArray *cmds, *handlers, *groups, *scratches;
	NSError* refusal;  // a command that cannot be carried: commit runs none and completes with this
	pthread_mutex_t mu;
	pthread_cond_t cv;
	int committed, enqueued, slot;
	int final, done;     // its status is set (its completed handlers run after); and they have run
	pthread_t finisher;  // the thread that runs its completed handlers, once final
	int stop;         // atomic: 1 failed, 2 cancelled
	MTLIOStatus st;
	NSError* err;
	// while it runs
	id<MTLCommandBuffer> blit_cb;
	id<MTLBlitCommandEncoder> blit;
	NSMutableArray* keep;  // the staging buffers of the copies in blit_cb
	id<MTLIOScratchBuffer> scratch;
	NSUInteger scratch_used;
}
@property (nullable, copy, atomic) NSString* label;
@end

static void q_schedule(X86SimMTLIOCommandQueue* q);
static void cb_run(X86SimMTLIOCommandBuffer* cb);

static id q_gpu(X86SimMTLIOCommandQueue* q)
{
	pthread_mutex_lock(&q->mu);
	if (!q->gpu) q->gpu = [q->device newCommandQueue];
	id g = q->gpu;
	pthread_mutex_unlock(&q->mu);
	return g;
}

static void q_add(X86SimMTLIOCommandQueue* q, X86SimMTLIOCommandBuffer* cb)
{
	pthread_mutex_lock(&q->mu);
	[q->items addObject:cb];
	if (q->type == MTLIOCommandQueueTypeSerial) [q->items addObject:(__bridge id)kCFNull];
	q_schedule(q);
	pthread_mutex_unlock(&q->mu);
}

static void* cb_thread(void* p)
{
	X86SimMTLIOCommandBuffer* cb = (__bridge_transfer X86SimMTLIOCommandBuffer*)p;
	pthread_set_qos_class_self_np(cb->queue->qos, 0);
	@autoreleasepool {
		cb_run(cb);
	}
	return NULL;
}

// A running command buffer blocks its thread for as long as it runs (a command slot, an event, its loads, the GPU
// copies), so each gets a thread of its own: on GCD's pool, 64 of them, or one waiting for an event another one
// signals, would leave no thread for the loads they wait for.
static void cb_start(X86SimMTLIOCommandBuffer* cb)
{
	pthread_attr_t a;
	pthread_t t;
	pthread_attr_init(&a);
	pthread_attr_setdetachstate(&a, PTHREAD_CREATE_DETACHED);
	void* p = (__bridge_retained void*)cb;
	int r = pthread_create(&t, &a, cb_thread, p);
	pthread_attr_destroy(&a);
	if (!r) return;
	(void)(__bridge_transfer X86SimMTLIOCommandBuffer*)p;
	io_say("no thread for a command buffer (%s): it runs on a serial queue", strerror(r));
	dispatch_queue_t sq = dispatch_queue_create("x86sim.mtlio.commandbuffer",
		dispatch_queue_attr_make_with_qos_class(DISPATCH_QUEUE_SERIAL, cb->queue->qos, 0));
	dispatch_async(sq, ^{
		@autoreleasepool {
			cb_run(cb);
		}
	});
}

// q->mu held: start every committed command buffer before the first barrier; a barrier goes once everything before
// it has completed
static void q_schedule(X86SimMTLIOCommandQueue* q)
{
	NSUInteger i = 0;
	while (i < [q->items count]) {
		id it = [q->items objectAtIndex:i];
		if (it == (__bridge id)kCFNull) {
			if (i || q->running) break;
			[q->items removeObjectAtIndex:0];
			continue;
		}
		X86SimMTLIOCommandBuffer* cb = it;
		if (!__atomic_load_n(&cb->committed, __ATOMIC_ACQUIRE)) {  // enqueued only: its place is kept
			i++;
			continue;
		}
		[q->items removeObjectAtIndex:i];
		q->running++;
		cb_start(cb);
	}
}

@implementation X86SimMTLIOCommandQueue
- (void)dealloc { pthread_mutex_destroy(&mu); }
- (id<MTLIOCommandBuffer>)x86sim_commandBuffer
{
	dispatch_semaphore_wait(cb_slots, DISPATCH_TIME_FOREVER);  // maxCommandBufferCount
	X86SimMTLIOCommandBuffer* cb = [X86SimMTLIOCommandBuffer new];
	cb->queue = self;
	cb->slot = 1;
	cb->cmds = io_array();
	cb->handlers = io_array();
	cb->groups = io_array();
	cb->scratches = io_array();
	cb->keep = io_array();
	pthread_mutex_init(&cb->mu, NULL);
	pthread_cond_init(&cb->cv, NULL);
	return cb;
}
- (id<MTLIOCommandBuffer>)commandBuffer { return [self x86sim_commandBuffer]; }
// it retains what its commands use all the same: unretained references are the app's promise, not a requirement
- (id<MTLIOCommandBuffer>)commandBufferWithUnretainedReferences { return [self x86sim_commandBuffer]; }
- (void)enqueueBarrier
{
	pthread_mutex_lock(&mu);
	[items addObject:(__bridge id)kCFNull];
	q_schedule(self);
	pthread_mutex_unlock(&mu);
}
@end

static id dev_io_queue(id self, SEL _cmd, MTLIOCommandQueueDescriptor* d, NSError** error)
	__attribute__((ns_returns_retained));
static id dev_io_queue(id self, SEL _cmd, MTLIOCommandQueueDescriptor* d, NSError** error)
{
	if (error) *error = nil;
	X86SimMTLIOCommandQueue* q = [X86SimMTLIOCommandQueue new];
	q->device = self;
	NSUInteger maxcb = d ? [d maxCommandBufferCount] : 64, maxcmd = d ? [d maxCommandsInFlight] : 0;
	MTLIOPriority prio = d ? [d priority] : MTLIOPriorityNormal;
	q->type = d && [d type] == MTLIOCommandQueueTypeSerial ? MTLIOCommandQueueTypeSerial : MTLIOCommandQueueTypeConcurrent;
	q->qos = prio == MTLIOPriorityHigh ? QOS_CLASS_USER_INTERACTIVE : prio == MTLIOPriorityLow ? QOS_CLASS_BACKGROUND
	                                                                                            : QOS_CLASS_UTILITY;
	q->cb_slots = dispatch_semaphore_create((long)(maxcb ? maxcb : 64));
	q->cmd_slots = dispatch_semaphore_create((long)(maxcmd ? maxcmd : 8));
	q->allocator = d ? [d scratchBufferAllocator] : nil;
	q->items = io_array();
	pthread_mutex_init(&q->mu, NULL);
	if (io_log)
		io_say("queue: %s, %lu command buffers, %lu commands in flight, %s allocator",
			q->type == MTLIOCommandQueueTypeSerial ? "serial" : "concurrent", (unsigned long)(maxcb ? maxcb : 64),
			(unsigned long)(maxcmd ? maxcmd : 8), q->allocator ? "the app's" : "no");
	return q;  // new*: +1 (ns_returns_retained)
}

// ---------------------------------------------------------------------------------------------------------------------
// Running a command buffer

static void cb_fail(X86SimMTLIOCommandBuffer* cb, int how, NSError* e)
{
	pthread_mutex_lock(&cb->mu);
	if (!cb->stop || (how == 1 && cb->stop == 2)) {  // the first failure wins, and a failure over a cancel
		__atomic_store_n(&cb->stop, how, __ATOMIC_RELEASE);
		if (e) cb->err = e;
	}
	pthread_mutex_unlock(&cb->mu);
	if (e) io_say("command buffer %s: %s", io_cstr(cb.label), io_cstr([e localizedDescription]));
}

static void cmd_fail(X86SimMTLIOCommandBuffer* cb, X86SimMTLIOCommand* c, const char* why)
{
	cb_fail(cb, 1, io_error(MTLIOErrorInternal, io_str("x86Sim MTLIO: command %lu (%s) failed: %s", (unsigned long)c->index,
		io_kind[c->kind], why), nil));
}

// commit the copies into private resources, and wait for them
static void cb_flush(X86SimMTLIOCommandBuffer* cb)
{
	pthread_mutex_lock(&cb->mu);
	id<MTLCommandBuffer> b = cb->blit_cb;
	id<MTLBlitCommandEncoder> enc = cb->blit;
	NSMutableArray* keep = cb->keep;
	cb->blit_cb = nil, cb->blit = nil, cb->keep = io_array();
	pthread_mutex_unlock(&cb->mu);
	if (!b) return;
	[enc endEncoding];
	[b commit];
	[b waitUntilCompleted];
	[keep removeAllObjects];  // the staging buffers live until their copies are done
	if ([b status] != MTLCommandBufferStatusCompleted)
		cb_fail(cb, 1, io_error(MTLIOErrorInternal, @"x86Sim MTLIO: the GPU copy into a private resource failed",
			[[b error] description]));
}

static void cb_drain(X86SimMTLIOCommandBuffer* cb, dispatch_group_t g)
{
	dispatch_group_wait(g, DISPATCH_TIME_FOREVER);
	cb_flush(cb);
}

// the encoder the loads' copies go into, or nil: the device gave no queue, command buffer or encoder (cb->mu held)
static id<MTLBlitCommandEncoder> cb_blit(X86SimMTLIOCommandBuffer* cb)
{
	if (!cb->blit) {
		cb->blit_cb = [q_gpu(cb->queue) commandBuffer];
		cb->blit = [cb->blit_cb blitCommandEncoder];
		if (!cb->blit) cb->blit_cb = nil;
	}
	return cb->blit;
}

// CPU-visible memory for a copy into a private resource: the allocator's scratch buffers, shared among the command
// buffer's loads, or a buffer of its own
static id<MTLBuffer> cb_staging(X86SimMTLIOCommandBuffer* cb, uint64_t need, NSUInteger* at)
{
	X86SimMTLIOCommandQueue* q = cb->queue;
	*at = 0;
	if (!q->allocator) return [q->device newBufferWithLength:(NSUInteger)need options:MTLResourceStorageModeShared];
	NSUInteger o = (cb->scratch_used + 255) & ~(NSUInteger)255;
	if (!cb->scratch || o > [[cb->scratch buffer] length] || need > [[cb->scratch buffer] length] - o) {
		id<MTLIOScratchBuffer> s = [q->allocator newScratchBufferWithMinimumSize:(NSUInteger)need];
		if (!s || [[s buffer] length] < need) return nil;
		[cb->scratches addObject:s];
		cb->scratch = s;
		o = 0;
	}
	cb->scratch_used = o + (NSUInteger)need;
	*at = o;
	return [cb->scratch buffer];
}

static void cmd_load(X86SimMTLIOCommandBuffer* cb, X86SimMTLIOCommand* c, id<MTLBuffer> staging, NSUInteger at)
{
	char why[768];
	void* tmp = NULL;
	uint8_t* dst = staging ? (uint8_t*)[staging contents] + at
	             : c->kind == IO_LOAD_BYTES ? c->bytes
	             : c->kind == IO_LOAD_BUFFER ? (uint8_t*)[c->buffer contents] + c->boff
	             : (tmp = malloc((size_t)c->span ? (size_t)c->span : 1));
	if (!dst) {
		cmd_fail(cb, c, "no memory for the load");
		return;
	}
	if (handle_read(c->handle, c->off, dst, c->span, why, sizeof why)) {
		free(tmp);
		cmd_fail(cb, c, why);
		return;
	}
	id<MTLBlitCommandEncoder> enc = nil;
	if (c->kind == IO_LOAD_TEXTURE) {
		unsigned bpb, bw, bh;
		io_fmt([c->tex pixelFormat], &bpb, &bw, &bh);
		// sourceBytesPerImage is read only when there is more than one image: with one it is a whole image here
		NSUInteger rows = (c->size.height + bh - 1) / bh, bpi = c->size.depth > 1 ? c->bpi : rows * c->bpr;
		if (!staging) {
			int is3d = [c->tex textureType] == MTLTextureType3D;
			[c->tex replaceRegion:(MTLRegion){c->origin, c->size} mipmapLevel:c->level slice:c->slice withBytes:dst
			          bytesPerRow:c->bpr bytesPerImage:is3d ? bpi : 0];
		} else {
			pthread_mutex_lock(&cb->mu);
			if ((enc = cb_blit(cb))) {
				[cb->keep addObject:staging];
				[enc copyFromBuffer:staging sourceOffset:at sourceBytesPerRow:c->bpr sourceBytesPerImage:bpi
				         sourceSize:c->size toTexture:c->tex destinationSlice:c->slice destinationLevel:c->level
				  destinationOrigin:c->origin];
			}
			pthread_mutex_unlock(&cb->mu);
		}
	} else if (staging) {
		pthread_mutex_lock(&cb->mu);
		if ((enc = cb_blit(cb))) {
			[cb->keep addObject:staging];
			[enc copyFromBuffer:staging sourceOffset:at toBuffer:c->buffer destinationOffset:c->boff size:(NSUInteger)c->span];
		}
		pthread_mutex_unlock(&cb->mu);
	}
	free(tmp);
	if (staging && !enc) cmd_fail(cb, c, "the device gave no GPU command buffer for the copy into a private resource");
}

static void cmd_wait(X86SimMTLIOCommandBuffer* cb, X86SimMTLIOCommand* c)
{
	id<MTLSharedEvent> e = c->event;
	if ([e signaledValue] >= c->value) return;
	X86SimMTLIOCommandQueue* q = cb->queue;
	dispatch_semaphore_t s = dispatch_semaphore_create(0);
	pthread_mutex_lock(&q->mu);
	if (!q->listener && CLS(MTLSharedEventListener))
		q->listener = [[CLS(MTLSharedEventListener) alloc] initWithDispatchQueue:dispatch_get_global_queue(q->qos, 0)];
	id l = q->listener;
	pthread_mutex_unlock(&q->mu);
	if (l && [(id)e respondsToSelector:@selector(notifyListener:atValue:block:)])
		[e notifyListener:l atValue:c->value block:^(id<MTLSharedEvent> ev, uint64_t v) { dispatch_semaphore_signal(s); }];
	// the listener wakes it; the timeout looks again (tryCancel, a failure, an event whose listener never fires)
	while ([e signaledValue] < c->value && !__atomic_load_n(&cb->stop, __ATOMIC_ACQUIRE))
		dispatch_semaphore_wait(s, dispatch_time(DISPATCH_TIME_NOW, 20 * NSEC_PER_MSEC));
}

static void cb_release_slot(X86SimMTLIOCommandBuffer* cb)
{
	if (__atomic_exchange_n(&cb->slot, 0, __ATOMIC_ACQ_REL)) dispatch_semaphore_signal(cb->queue->cb_slots);
}

// Its status is set, then its slot goes back and what waits behind it starts, then its completed handlers run: a
// handler may make or wait for another command buffer of the queue, or call waitUntilCompleted on this one.
static void cb_finish(X86SimMTLIOCommandBuffer* cb)
{
	pthread_mutex_lock(&cb->mu);
	int stop = cb->stop;
	cb->st = stop == 1 ? MTLIOStatusError : stop == 2 ? MTLIOStatusCancelled : MTLIOStatusComplete;
	cb->final = 1;  // the handlers read status and error
	cb->finisher = pthread_self();
	NSArray* hs = cb->handlers;
	cb->handlers = nil;
	pthread_mutex_unlock(&cb->mu);
	if (io_log)
		io_say("command buffer %s: %lu commands, %s", io_cstr(cb.label), (unsigned long)[cb->cmds count],
			stop == 1 ? "error" : stop == 2 ? "cancelled" : "complete");
	X86SimMTLIOCommandQueue* q = cb->queue;
	cb_release_slot(cb);
	pthread_mutex_lock(&q->mu);
	q->running--;
	q_schedule(q);
	pthread_mutex_unlock(&q->mu);
	for (MTLIOCommandBufferHandler h in hs) h(cb);  // in the order they were added
	pthread_mutex_lock(&cb->mu);
	cb->done = 1;
	cb->cmds = nil;
	cb->scratches = nil;  // the allocator's scratch buffers go back to it
	cb->scratch = nil;
	pthread_cond_broadcast(&cb->cv);
	pthread_mutex_unlock(&cb->mu);
}

static void cb_run(X86SimMTLIOCommandBuffer* cb)
{
	X86SimMTLIOCommandQueue* q = cb->queue;
	dispatch_group_t g = dispatch_group_create();
	dispatch_queue_t wq = dispatch_get_global_queue(q->qos, 0);
	if (cb->refusal) cb_fail(cb, 1, cb->refusal);
	for (X86SimMTLIOCommand* c in cb->cmds) {
		if (__atomic_load_n(&cb->stop, __ATOMIC_ACQUIRE)) break;  // after a failure or tryCancel no command starts
		if (io_log)
			io_say("  %lu %s %llu bytes at %llu", (unsigned long)c->index, io_kind[c->kind], (unsigned long long)c->span,
				(unsigned long long)c->off);
		switch (c->kind) {
		case IO_BARRIER: cb_drain(cb, g); continue;
		case IO_SIGNAL:
			cb_drain(cb, g);
			if (!__atomic_load_n(&cb->stop, __ATOMIC_ACQUIRE)) [c->event setSignaledValue:c->value];
			continue;
		case IO_WAIT: cmd_wait(cb, c); continue;
		}
		if (!c->span) continue;
		id<MTLBuffer> staging = nil;
		NSUInteger at = 0;
		if (c->priv) {
			staging = cb_staging(cb, c->span, &at);
			if (!staging && !q->allocator) {
				cmd_fail(cb, c, "no staging buffer for the copy (out of memory)");
				break;
			}
			if (!staging) {  // the header: "the load command being skipped and the commandBuffer getting cancelled"
				cb_fail(cb, 2, io_error(MTLIOErrorInternal, io_str("x86Sim MTLIO: command %lu (%s): the scratch buffer "
					"allocator gave no buffer of %llu bytes: the command buffer is cancelled", (unsigned long)c->index,
					io_kind[c->kind], (unsigned long long)c->span), nil));
				break;
			}
			if (![staging contents]) {
				cmd_fail(cb, c, "the scratch buffer has no CPU-visible memory (private storage)");
				break;
			}
		}
		dispatch_semaphore_wait(q->cmd_slots, DISPATCH_TIME_FOREVER);  // maxCommandsInFlight
		dispatch_group_async(g, wq, ^{
			@autoreleasepool {
				if (!__atomic_load_n(&cb->stop, __ATOMIC_ACQUIRE)) cmd_load(cb, c, staging, at);
			}
			dispatch_semaphore_signal(q->cmd_slots);
		});
	}
	cb_drain(cb, g);
	cb_finish(cb);
}

// ---------------------------------------------------------------------------------------------------------------------
// Encoding

// why a load into t cannot be carried (nil: it can), the bytes it reads and whether it goes through a copy
static NSString* tex_check(id<MTLTexture> t, NSUInteger slice, NSUInteger level, MTLSize s, NSUInteger bpr,
	NSUInteger bpi, MTLOrigin o, uint64_t* span, int* priv)
{
	if (!t) return @"no texture";
	unsigned bpb, bw, bh;
	const char* fno = io_fmt([t pixelFormat], &bpb, &bw, &bh);
	if (fno) return io_str("its pixel format (%lu) is %s", (unsigned long)[t pixelFormat], fno);
	MTLTextureType ty = [t textureType];
	if (ty == MTLTextureType2DMultisample || ty == MTLTextureType2DMultisampleArray) return @"it is a multisample texture";
	MTLStorageMode sm = [t storageMode];
	if (sm == MTLStorageModeMemoryless) return @"its storage is memoryless";
	if ([t isFramebufferOnly]) return @"it is framebuffer-only";
	if (level >= [t mipmapLevelCount])
		return io_str("level %lu: it has %lu", (unsigned long)level, (unsigned long)[t mipmapLevelCount]);
	NSUInteger al = [t arrayLength];
	NSUInteger slices = ty == MTLTextureType1DArray || ty == MTLTextureType2DArray ? al
	                  : ty == MTLTextureTypeCube ? 6 : ty == MTLTextureTypeCubeArray ? 6 * al : 1;
	if (slice >= slices) return io_str("slice %lu: it has %lu", (unsigned long)slice, (unsigned long)slices);
	int flat = ty == MTLTextureType1D || ty == MTLTextureType1DArray || ty == MTLTextureTypeTextureBuffer;
	NSUInteger w = MAX((NSUInteger)1, [t width] >> level), h = flat ? 1 : MAX((NSUInteger)1, [t height] >> level),
	           d = ty == MTLTextureType3D ? MAX((NSUInteger)1, [t depth] >> level) : 1;
	if (!s.width || !s.height || !s.depth) return @"the size is empty";
	if (o.x > w || s.width > w - o.x || o.y > h || s.height > h - o.y || o.z > d || s.depth > d - o.z)
		return io_str("the region at (%lu, %lu, %lu) of %lux%lux%lu is outside level %lu (%lux%lux%lu)", (unsigned long)o.x,
			(unsigned long)o.y, (unsigned long)o.z, (unsigned long)s.width, (unsigned long)s.height, (unsigned long)s.depth,
			(unsigned long)level, (unsigned long)w, (unsigned long)h, (unsigned long)d);
	if (o.x % bw || o.y % bh) return io_str("the origin is not on a %ux%u block boundary", bw, bh);
	if ((s.width % bw && o.x + s.width != w) || (s.height % bh && o.y + s.height != h))
		return io_str("the size is not whole %ux%u blocks", bw, bh);
	uint64_t rows = (s.height + bh - 1) / bh, row = (uint64_t)((s.width + bw - 1) / bw) * bpb;
	if (bpr < row) return io_str("sourceBytesPerRow %lu is less than a row (%llu)", (unsigned long)bpr, (unsigned long long)row);
	if (bpr % bpb)
		return io_str("sourceBytesPerRow %lu is not a multiple of the format's %u bytes per %s", (unsigned long)bpr, bpb,
			bw > 1 ? "block" : "pixel");
	if (s.depth > 1 && bpi < rows * bpr)
		return io_str("sourceBytesPerImage %lu is less than an image (%llu)", (unsigned long)bpi,
			(unsigned long long)(rows * bpr));
	// the copy into a private texture states the image stride in rows (Vulkan's bufferImageHeight)
	if (s.depth > 1 && sm == MTLStorageModePrivate && bpi % bpr)
		return io_str("sourceBytesPerImage %lu is not whole rows of %lu bytes, which a copy into a private texture needs",
			(unsigned long)bpi, (unsigned long)bpr);
	uint64_t a, b;
	if (__builtin_mul_overflow((uint64_t)(s.depth - 1), (uint64_t)bpi, &a) ||
		__builtin_mul_overflow(rows - 1, (uint64_t)bpr, &b) || __builtin_add_overflow(a, b, &a) ||
		__builtin_add_overflow(a, row, span))
		return @"its source range overflows";
	*priv = sm == MTLStorageModePrivate;
	return nil;
}

@implementation X86SimMTLIOCommandBuffer
- (void)dealloc
{
	if (slot) cb_release_slot(self);  // never committed
	pthread_mutex_destroy(&mu);
	pthread_cond_destroy(&cv);
}

// a command, or nil when it comes after commit (refused: it would never run)
- (X86SimMTLIOCommand*)x86sim_add:(int)kind
{
	pthread_mutex_lock(&mu);
	int late = committed;
	pthread_mutex_unlock(&mu);
	if (late) {
		io_say("refused: %s on a command buffer that is already committed", io_kind[kind]);
		return nil;
	}
	X86SimMTLIOCommand* c = [X86SimMTLIOCommand new];
	c->kind = kind;
	c->index = [cmds count];
	return c;
}

// the command buffer will run none of its commands and complete with this error
- (void)x86sim_refuse:(X86SimMTLIOCommand*)c why:(NSString*)why
{
	NSError* e = io_error(MTLIOErrorInternal, io_str("x86Sim MTLIO: command %lu (%s) is refused: %s",
		(unsigned long)c->index, io_kind[c->kind], io_cstr(why)), nil);
	io_say("refused: %s", io_cstr([e localizedDescription]));
	if (!refusal) refusal = e;
}

// the source of a load: one of these handles, and its range
- (BOOL)x86sim_source:(X86SimMTLIOCommand*)c handle:(id<MTLIOFileHandle>)h offset:(NSUInteger)off size:(uint64_t)n
{
	if (![(id)h isKindOfClass:[X86SimMTLIOFileHandle class]]) {
		[self x86sim_refuse:c why:@"its source is not a handle from newIOFileHandleWithURL:"];
		return NO;
	}
	c->handle = (X86SimMTLIOFileHandle*)h;
	c->off = off;
	c->span = n;
	if (n && (uint64_t)off + n < off) {
		[self x86sim_refuse:c why:@"its source range overflows"];
		return NO;
	}
	return YES;
}

- (void)loadBytes:(void*)pointer size:(NSUInteger)size sourceHandle:(id<MTLIOFileHandle>)h sourceHandleOffset:(NSUInteger)off
{
	X86SimMTLIOCommand* c = [self x86sim_add:IO_LOAD_BYTES];
	if (!c || ![self x86sim_source:c handle:h offset:off size:size]) return;
	if (!pointer && size) return [self x86sim_refuse:c why:@"pointer is NULL"];
	c->bytes = pointer;
	[cmds addObject:c];
}

- (void)loadBuffer:(id<MTLBuffer>)buffer offset:(NSUInteger)offset size:(NSUInteger)size
      sourceHandle:(id<MTLIOFileHandle>)h sourceHandleOffset:(NSUInteger)off
{
	X86SimMTLIOCommand* c = [self x86sim_add:IO_LOAD_BUFFER];
	if (!c || ![self x86sim_source:c handle:h offset:off size:size]) return;
	if (!buffer) return [self x86sim_refuse:c why:@"no buffer"];
	NSUInteger len = [buffer length];
	if (offset > len || size > len - offset)
		return [self x86sim_refuse:c why:io_str("%lu bytes at %lu are outside the buffer (%lu bytes)", (unsigned long)size,
			(unsigned long)offset, (unsigned long)len)];
	c->buffer = buffer;
	c->boff = offset;
	c->priv = [buffer storageMode] == MTLStorageModePrivate;
	if (!c->priv && ![buffer contents]) return [self x86sim_refuse:c why:@"the buffer has no CPU-visible memory"];
	[cmds addObject:c];
}

- (void)loadTexture:(id<MTLTexture>)texture slice:(NSUInteger)slice level:(NSUInteger)level size:(MTLSize)size
    sourceBytesPerRow:(NSUInteger)bpr sourceBytesPerImage:(NSUInteger)bpi destinationOrigin:(MTLOrigin)origin
         sourceHandle:(id<MTLIOFileHandle>)h sourceHandleOffset:(NSUInteger)off
{
	X86SimMTLIOCommand* c = [self x86sim_add:IO_LOAD_TEXTURE];
	if (!c) return;
	uint64_t span = 0;
	int priv = 0;
	NSString* no = tex_check(texture, slice, level, size, bpr, bpi, origin, &span, &priv);
	if (no) return [self x86sim_refuse:c why:no];
	if (![self x86sim_source:c handle:h offset:off size:span]) return;
	c->tex = texture;
	c->slice = slice, c->level = level, c->size = size, c->origin = origin, c->bpr = bpr, c->bpi = bpi;
	c->priv = priv;
	[cmds addObject:c];
}

- (void)addBarrier
{
	X86SimMTLIOCommand* c = [self x86sim_add:IO_BARRIER];
	if (c) [cmds addObject:c];
}

- (void)x86sim_event:(int)kind event:(id<MTLSharedEvent>)event value:(uint64_t)value
{
	X86SimMTLIOCommand* c = [self x86sim_add:kind];
	if (!c) return;
	if (![(id)event respondsToSelector:@selector(signaledValue)]) return [self x86sim_refuse:c why:@"it is not a shared event"];
	c->event = event;
	c->value = value;
	[cmds addObject:c];
}
- (void)signalEvent:(id<MTLSharedEvent>)event value:(uint64_t)value { [self x86sim_event:IO_SIGNAL event:event value:value]; }
- (void)waitForEvent:(id<MTLSharedEvent>)event value:(uint64_t)value { [self x86sim_event:IO_WAIT event:event value:value]; }

// Metal's: a completed handler, added now, that writes the status (an NSInteger) where offset is
- (void)copyStatusToBuffer:(id<MTLBuffer>)buffer offset:(NSUInteger)offset
{
	if (!buffer || offset > [buffer length] || [buffer length] - offset < sizeof(NSInteger)) {
		X86SimMTLIOCommand* c = [self x86sim_add:IO_STATUS];  // named, never run
		if (c) [self x86sim_refuse:c why:io_str("offset %lu leaves no room for the status", (unsigned long)offset)];
		return;
	}
	int priv = [buffer storageMode] == MTLStorageModePrivate;
	uint8_t* p = priv ? NULL : (uint8_t*)[buffer contents] + offset;
	X86SimMTLIOCommandQueue* q = queue;
	[self addCompletedHandler:^(id<MTLIOCommandBuffer> cb) {
		NSInteger s = [cb status];
		if (p) {
			memcpy(p, &s, sizeof s);
			return;
		}
		id<MTLBuffer> from = [q->device newBufferWithBytes:&s length:sizeof s options:MTLResourceStorageModeShared];
		id<MTLCommandBuffer> b = [q_gpu(q) commandBuffer];
		id<MTLBlitCommandEncoder> e = [b blitCommandEncoder];
		if (!from || !e) {  // the status is final: there is nothing left to fail, so say it
			io_say("copyStatusToBuffer: the device gave no %s for the copy of the status into a private buffer",
				from ? "GPU command buffer" : "buffer");
			return;
		}
		[e copyFromBuffer:from sourceOffset:0 toBuffer:buffer destinationOffset:offset size:sizeof s];
		[e endEncoding];
		[b commit];
		[b waitUntilCompleted];
	}];
}

- (void)addCompletedHandler:(MTLIOCommandBufferHandler)block
{
	if (!block) return;
	pthread_mutex_lock(&mu);
	int now = final;  // completed, or its handlers are running: this one runs now
	if (!now) [handlers addObject:[block copy]];
	pthread_mutex_unlock(&mu);
	if (now) block(self);
}

- (void)enqueue
{
	pthread_mutex_lock(&mu);
	int first = !enqueued && !committed;
	enqueued = 1;
	pthread_mutex_unlock(&mu);
	if (first) q_add(queue, self);
}

- (void)commit
{
	pthread_mutex_lock(&mu);
	int twice = committed, was = enqueued;
	__atomic_store_n(&committed, 1, __ATOMIC_RELEASE);
	pthread_mutex_unlock(&mu);
	if (twice) {
		io_say("refused: commit of a command buffer that is already committed");
		return;
	}
	if (!was) return q_add(queue, self);
	pthread_mutex_lock(&queue->mu);  // enqueued: it starts in its place
	q_schedule(queue);
	pthread_mutex_unlock(&queue->mu);
}

- (void)waitUntilCompleted
{
	pthread_mutex_lock(&mu);
	if (!committed) {
		pthread_mutex_unlock(&mu);
		io_say("waitUntilCompleted on a command buffer that is not committed: it would never return");
		return;
	}
	// from one of its own completed handlers it is complete already: waiting for the handlers to end would never return
	while (!done && !(final && pthread_equal(finisher, pthread_self()))) pthread_cond_wait(&cv, &mu);
	pthread_mutex_unlock(&mu);
}

- (void)tryCancel { cb_fail(self, 2, nil); }

- (void)pushDebugGroup:(NSString*)string
{
	pthread_mutex_lock(&mu);
	if (string) [groups addObject:[string copy]];
	pthread_mutex_unlock(&mu);
}
- (void)popDebugGroup
{
	pthread_mutex_lock(&mu);
	if ([groups count]) [groups removeLastObject];
	pthread_mutex_unlock(&mu);
}

- (MTLIOStatus)status
{
	pthread_mutex_lock(&mu);
	MTLIOStatus s = final ? st : MTLIOStatusPending;
	pthread_mutex_unlock(&mu);
	return s;
}
- (NSError*)error
{
	pthread_mutex_lock(&mu);
	NSError* e = final ? err : nil;
	pthread_mutex_unlock(&mu);
	return e;
}
@end

// ---------------------------------------------------------------------------------------------------------------------
// MTLIOCompressionContext (MTLIOCompressor.h): pack files, simshim_mtlio_codec.c. Metal takes no copy of what is
// appended (the app keeps it until the flush); here each chunk is compressed as soon as it is full.

X86_EXPORT size_t MTLIOCompressionContextDefaultChunkSize(void) { return MTLIO_DEFAULT_CHUNK; }

X86_EXPORT MTLIOCompressionContext MTLIOCreateCompressionContext(const char* path, MTLIOCompressionMethod type,
	size_t chunkSize)
{
	if (type < 0 || type >= MTLIO_METHODS) {
		io_say("refused: MTLIOCreateCompressionContext: %ld is not an MTLIOCompressionMethod", (long)type);
		errno = EINVAL;
		return NULL;
	}
	const char* no = mtlio_method_refusal((int)type);
	if (no) io_say("refused: MTLIOCreateCompressionContext with %s: %s", mtlio_method_name((int)type), no);
	mtlio_writer* w = mtlio_writer_open(path, (int)type, chunkSize);
	if (io_log && w) io_say("compression context %s: %s, %zu-byte chunks", path, mtlio_method_name((int)type), chunkSize);
	return w;
}

X86_EXPORT void MTLIOCompressionContextAppendData(MTLIOCompressionContext context, const void* data, size_t size)
{
	mtlio_writer_append(context, data, size);
}

X86_EXPORT MTLIOCompressionStatus MTLIOFlushAndDestroyCompressionContext(MTLIOCompressionContext context)
{
	return mtlio_writer_finish(context) ? MTLIOCompressionStatusError : MTLIOCompressionStatusComplete;
}

// ---------------------------------------------------------------------------------------------------------------------
// Setup: once MTLSimDriver's device class is there (the same hook as simshim_mtl4.m)

static void put(Class c, const char* sel, IMP imp, const char* types)
{
	SEL s = sel_registerName(sel);
	if (!class_addMethod(c, s, imp, types)) method_setImplementation(class_getInstanceMethod(c, s), imp);
}

static void io_added(const struct mach_header* mh, intptr_t slide)
{
	static int done;
	(void)mh, (void)slide;
	if (__atomic_load_n(&done, __ATOMIC_ACQUIRE)) return;
	Class dev = objc_getClass("MTLSimDevice");
	if (!dev || __atomic_exchange_n(&done, 1, __ATOMIC_ACQ_REL)) return;
	put(dev, "newIOCommandQueueWithDescriptor:error:", (IMP)dev_io_queue, "@32@0:8@16^@24");
	put(dev, "newIOFileHandleWithURL:error:", (IMP)dev_io_handle, "@32@0:8@16^@24");
	put(dev, "newIOHandleWithURL:error:", (IMP)dev_io_handle, "@32@0:8@16^@24");
	put(dev, "newIOFileHandleWithURL:compressionMethod:error:", (IMP)dev_io_handle_m, "@40@0:8@16q24^@32");
	put(dev, "newIOHandleWithURL:compressionMethod:error:", (IMP)dev_io_handle_m, "@40@0:8@16q24^@32");
	if (io_log) io_say("MTLIO on (MTLSimDevice)");
}

// after each dlopen (simshim.c shim_metal_dlopen): MTLSimDriver's classes are registered by then
__attribute__((visibility("hidden"))) void shim_mtlio_load(void) { io_added(NULL, 0); }

__attribute__((constructor)) static void shim_mtlio_setup(void)
{
	const char* e = getenv("X86SIM_MTLIO");
	io_log = e && strcmp(e, "log") == 0;
	_dyld_register_func_for_add_image(io_added);
}
