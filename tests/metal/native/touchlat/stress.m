// touchlat -stress CASE [N]: what an app may do while its pipelines are still being made. No UIKit: it can also be
// spawned (tools/native/openurl.py req '{"cmd":"spawn", ...}'). The last line is "stress CASE: ok" or "stress CASE: BAD".
// One that ends of a signal says why in lines with "reason:" (reason.h).
//
// rounds N   8 threads make N pipelines in turns (render and compute, waited for and through the completion handler),
//            draw or dispatch with each and compare the result with the constant that pipeline was made with, while 3
//            others make and drop functions, libraries, buffers, textures, samplers and depth states.
// refused    a pipeline whose fragment function is called `refused`, both ways: prints the errors. The renderer decides
//            whether it refuses; without one that does, the pipelines are made.
// thrown     the same with a function called `thrown` (throws.m makes metalhostd throw at it).
// freed N    N times in a process of its own: 12 pipelines through the completion handler, then every reference to the
//            device, library, functions and descriptors dropped at once. All 12 answers must come, all with a pipeline.
// killed N   processes with work that waits for an event are gone, and their surfaces are locked (killed.m; default 20).
// waits N    N threads wait for a shared event (default 50), then 12 pipelines through the completion handler and 12 from as
//            many threads at once: they must be made while all still wait, and the event is signalled by a pass drawn
//            with one of them, as an app may order it.
// crowd N    N threads (default 80: more than the 64 worker threads a process has on a translated phone) ask for a pipeline
//            each at the same moment, while another one draws. All must be made, and the drawing must go on meanwhile. It
//            says something only with a renderer that takes seconds for a pipeline, so that they are all on the way at once.
// handlers N N rounds (default 5) of bursts through the completion handler, new pipelines each time. Each handler runs once, none
//            beside another, all come; one that is refused or cannot be linked gives its error; a handler makes a pipeline
//            itself, waiting for it, and asks for the next; while a handler takes its time, other threads get pipelines they
//            wait for, and no other handler runs. Only told, since Metal promises neither: how many ran after one that was
//            asked for later, and how many while something an earlier one held was still there. To judge a change, compare
//            these two with a phone without it.
// locks      a surface the GPU writes, locked by the CPU meanwhile (locks.m).
// locks-loop the same over and over for two minutes, for a test that stops or ends another program meanwhile.
// exit N     N processes that end with 12 pipelines on the way, after 0 to 300 ms; after each a new process must draw.
#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#include <crt_externs.h>
#include <spawn.h>
#include <sys/wait.h>
#include "reason.h"

int stress(const char* self, NSString* what, unsigned n);
int killed(const char* self, unsigned n);
int holding(id<MTLDevice> dev, unsigned how);
int locks(id<MTLDevice> dev);
int locks_loop(id<MTLDevice> dev);

static NSString* const SOURCE =
	@"#include <metal_stdlib>\nusing namespace metal;\nconstant uint k [[function_constant(0)]];\n"
	 "vertex float4 v(uint i [[vertex_id]]) { return float4(float(i & 1) * 4 - 1, float(i >> 1) * 4 - 1, 0, 1); }\n"
	 "fragment float4 f() { return float4(k & 255, k >> 8 & 255, k >> 16 & 255, 255) / 255; }\n"
	 "fragment float4 refused() { return float4(k & 255, 0, 0, 1); }\n"
	 "fragment float4 thrown() { return float4(k & 255, 0, 0, 1); }\n"
	 "kernel void c(device uint* out [[buffer(0)]]) { out[0] = k * 3 + 1; }\n"
	 "kernel void refused_kernel(device uint* out [[buffer(0)]]) { out[0] = k; }\n"
	 "struct nobody { float4 at [[user(written_by_no_vertex_function)]]; };\n"
	 "fragment float4 unlinked(nobody in [[stage_in]]) { return in.at * k; }\n";

static id<MTLFunction> constant(id<MTLLibrary> lib, NSString* name, uint32_t k) {
	MTLFunctionConstantValues* c = [MTLFunctionConstantValues new];
	[c setConstantValue:&k type:MTLDataTypeUInt atIndex:0];
	return [lib newFunctionWithName:name constantValues:c error:NULL];
}

static MTLRenderPipelineDescriptor* description_of(id<MTLLibrary> lib, NSString* fragment, uint32_t k) {
	MTLRenderPipelineDescriptor* d = [MTLRenderPipelineDescriptor new];
	d.vertexFunction = [lib newFunctionWithName:@"v"];
	d.fragmentFunction = constant(lib, fragment, k);
	d.colorAttachments[0].pixelFormat = MTLPixelFormatRGBA8Unorm;
	return d;
}

// What drawing 4 x 4 pixels with `p` gives: all of one colour, or ~0.
static uint32_t drawn_with(id<MTLDevice> dev, id<MTLCommandQueue> q, id<MTLRenderPipelineState> p) {
	MTLTextureDescriptor* t = [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:MTLPixelFormatRGBA8Unorm width:4 height:4 mipmapped:NO];
	t.usage = MTLTextureUsageRenderTarget;
	t.storageMode = MTLStorageModePrivate;
	id<MTLTexture> target = [dev newTextureWithDescriptor:t];
	id<MTLBuffer> out = [dev newBufferWithLength:4 * 256 options:MTLResourceStorageModeShared];
	MTLRenderPassDescriptor* pass = [MTLRenderPassDescriptor renderPassDescriptor];
	pass.colorAttachments[0].texture = target;
	pass.colorAttachments[0].loadAction = MTLLoadActionClear;
	pass.colorAttachments[0].storeAction = MTLStoreActionStore;
	id<MTLCommandBuffer> b = [q commandBuffer];
	id<MTLRenderCommandEncoder> e = [b renderCommandEncoderWithDescriptor:pass];
	[e setRenderPipelineState:p];
	[e drawPrimitives:MTLPrimitiveTypeTriangleStrip vertexStart:0 vertexCount:3];
	[e endEncoding];
	id<MTLBlitCommandEncoder> c = [b blitCommandEncoder];
	[c copyFromTexture:target sourceSlice:0 sourceLevel:0 sourceOrigin:MTLOriginMake(0, 0, 0) sourceSize:MTLSizeMake(4, 4, 1)
		toBuffer:out destinationOffset:0 destinationBytesPerRow:256 destinationBytesPerImage:1024];
	[c endEncoding];
	[b commit];
	[b waitUntilCompleted];
	uint32_t first = *(uint32_t*)out.contents;
	for (int y = 0; y < 4; y++) for (int x = 0; x < 4; x++) if (((uint32_t*)((char*)out.contents + 256 * y))[x] != first) return ~0u;
	return first;
}

static uint32_t computed_with(id<MTLDevice> dev, id<MTLCommandQueue> q, id<MTLComputePipelineState> p) {
	id<MTLBuffer> out = [dev newBufferWithLength:64 options:MTLResourceStorageModeShared];
	id<MTLCommandBuffer> b = [q commandBuffer];
	id<MTLComputeCommandEncoder> e = [b computeCommandEncoder];
	[e setComputePipelineState:p];
	[e setBuffer:out offset:0 atIndex:0];
	[e dispatchThreadgroups:MTLSizeMake(1, 1, 1) threadsPerThreadgroup:MTLSizeMake(1, 1, 1)];
	[e endEncoding];
	[b commit];
	[b waitUntilCompleted];
	return *(uint32_t*)out.contents;
}

static _Atomic unsigned next_round, wrong, failed, made[3], bad_bytes;
static _Atomic int over;

static void round_of(id<MTLDevice> dev, id<MTLCommandQueue> q, id<MTLLibrary> lib, unsigned i) {
	uint32_t k = (i * 2654435761u >> 7) % 97 * 2621 + 1;   // 97 constants, so most pipelines are cached ones
	bool compute = i & 1, wait = i & 2;
	__block id state = nil;
	__block NSError* why = nil;
	dispatch_semaphore_t done = dispatch_semaphore_create(0);
	if (compute) {
		id<MTLFunction> f = constant(lib, @"c", k);
		if (wait) {
			NSError* e = nil;
			state = [dev newComputePipelineStateWithFunction:f error:&e];
			why = e;
		} else
			[dev newComputePipelineStateWithFunction:f completionHandler:^(id<MTLComputePipelineState> p, NSError* e) {
				state = p, why = e;
				dispatch_semaphore_signal(done);
			}];
	} else {
		MTLRenderPipelineDescriptor* d = description_of(lib, @"f", k);
		if (wait) {
			NSError* e = nil;
			state = [dev newRenderPipelineStateWithDescriptor:d error:&e];
			why = e;
		} else
			[dev newRenderPipelineStateWithDescriptor:d completionHandler:^(id<MTLRenderPipelineState> p, NSError* e) {
				state = p, why = e;
				dispatch_semaphore_signal(done);
			}];
	}
	if (!wait && dispatch_semaphore_wait(done, dispatch_time(DISPATCH_TIME_NOW, 60 * NSEC_PER_SEC))) {
		printf("stress rounds: round %u: no answer after 60 s\n", i);
		failed++;
		return;
	}
	if (!state) {
		if (failed++ < 5) printf("stress rounds: round %u: no pipeline: %s\n", i, why.localizedDescription.UTF8String);
		return;
	}
	uint32_t want = compute ? k * 3 + 1 : (k & 0xffffff) | 0xff000000, got = compute ? computed_with(dev, q, state) : drawn_with(dev, q, state);
	if (got != want && wrong++ < 5) printf("stress rounds: round %u: %s with constant %u gave %#x, not %#x\n", i, compute ? "compute" : "render", k, got, want);
}

static void churn(id<MTLDevice> dev, id<MTLLibrary> lib, int kind) {
	for (uint32_t i = 0; !over; i++) @autoreleasepool {
		if (kind == 0) {
			if (constant(lib, i & 1 ? @"f" : @"c", i % 97 * 2621 + 1)) made[0]++;
			[dev newSamplerStateWithDescriptor:[MTLSamplerDescriptor new]];
			[dev newDepthStencilStateWithDescriptor:[MTLDepthStencilDescriptor new]];
		} else if (kind == 1) {
			uint32_t bytes[64], back[64] = { 0 };
			for (int j = 0; j < 64; j++) bytes[j] = i * 64 + (uint32_t)j;
			id<MTLBuffer> b = [dev newBufferWithBytes:bytes length:sizeof bytes options:MTLResourceStorageModeShared];
			MTLTextureDescriptor* t = [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:MTLPixelFormatRGBA8Unorm width:8 height:8 mipmapped:NO];
			id<MTLTexture> x = [dev newTextureWithDescriptor:t];
			[x replaceRegion:MTLRegionMake2D(0, 0, 8, 8) mipmapLevel:0 withBytes:bytes bytesPerRow:32];
			[x getBytes:back bytesPerRow:32 fromRegion:MTLRegionMake2D(0, 0, 8, 8) mipmapLevel:0];
			if (memcmp(bytes, back, sizeof bytes) || memcmp(bytes, b.contents, sizeof bytes)) bad_bytes++;
			made[1]++;
		} else {
			NSString* s = [NSString stringWithFormat:@"kernel void n%u(device uint* o [[buffer(0)]]) { o[0] = %u; }", i % 16, i % 16];
			if ([[dev newLibraryWithSource:s options:nil error:NULL] newFunctionWithName:[NSString stringWithFormat:@"n%u", i % 16]]) made[2]++;
			usleep(5000);
		}
	}
}

static int rounds(id<MTLDevice> dev, id<MTLLibrary> lib, unsigned n) {
	dispatch_group_t makers = dispatch_group_create(), others = dispatch_group_create();
	for (int c = 0; c < 3; c++) {
		dispatch_group_enter(others);
		[NSThread detachNewThreadWithBlock:^{ churn(dev, lib, c); dispatch_group_leave(others); }];
	}
	CFAbsoluteTime begun = CFAbsoluteTimeGetCurrent();
	for (int t = 0; t < 8; t++) {
		dispatch_group_enter(makers);
		[NSThread detachNewThreadWithBlock:^{
			id<MTLCommandQueue> q = [dev newCommandQueue];
			for (unsigned i; (i = next_round++) < n && failed < 50;) {
				@autoreleasepool { round_of(dev, q, lib, i); }
				if (i && i % 500 == 0) printf("stress rounds: %u after %.1f s\n", i, CFAbsoluteTimeGetCurrent() - begun);
			}
			dispatch_group_leave(makers);
		}];
	}
	dispatch_group_wait(makers, DISPATCH_TIME_FOREVER);
	over = 1;
	dispatch_group_wait(others, DISPATCH_TIME_FOREVER);
	printf("stress rounds: %u pipelines in %.1f s: %u wrong, %u failed; beside them %u functions, %u buffers and textures (%u wrong), %u libraries\n",
		n, CFAbsoluteTimeGetCurrent() - begun, wrong, failed, made[0], made[1], bad_bytes, made[2]);
	return wrong || failed || bad_bytes || !made[0] || !made[1] || !made[2];
}

static void say(const char* how, id state, NSError* e) {
	printf("stress error, %s: %s%s %ld \"%s\"\n", how, state ? "MADE " : "", e.domain.UTF8String, (long)e.code, e.localizedDescription.UTF8String);
}

static int refused(id<MTLDevice> dev, id<MTLLibrary> lib, NSString* name) {
	NSError* e = nil;
	id<MTLRenderPipelineState> p = [dev newRenderPipelineStateWithDescriptor:description_of(lib, name, 7) error:&e];
	say("waited for", p, e);
	__block bool none = !p;
	dispatch_semaphore_t done = dispatch_semaphore_create(0);
	[dev newRenderPipelineStateWithDescriptor:description_of(lib, name, 8) completionHandler:^(id<MTLRenderPipelineState> q, NSError* why) {
		say("completion handler", q, why);
		none = none && !q;
		dispatch_semaphore_signal(done);
	}];
	if (dispatch_semaphore_wait(done, dispatch_time(DISPATCH_TIME_NOW, 30 * NSEC_PER_SEC))) return 1;
	// the connection goes on
	id<MTLRenderPipelineState> good = [dev newRenderPipelineStateWithDescriptor:description_of(lib, @"f", 9) error:&e];
	return !none || !good || drawn_with(dev, [dev newCommandQueue], good) != (9 | 0xff000000);
}

// 12 pipelines on the way; the answers go to `counts`: with a pipeline, without. New constants each time: none is cached.
static void twelve(id<MTLDevice> dev, id<MTLLibrary> lib, _Atomic unsigned* counts) {
	uint32_t k = arc4random() >> 8;
	for (uint32_t i = 0; i < 12; i++) {
		if (i % 3 == 2)
			[dev newComputePipelineStateWithFunction:constant(lib, @"c", k + i) completionHandler:^(id<MTLComputePipelineState> p, NSError* e) {
				if (!p) printf("stress child: %s\n", e.localizedDescription.UTF8String);
				counts[p ? 0 : 1]++;
			}];
		else
			[dev newRenderPipelineStateWithDescriptor:description_of(lib, @"f", k + i) completionHandler:^(id<MTLRenderPipelineState> p, NSError* e) {
				if (!p) printf("stress child: %s\n", e.localizedDescription.UTF8String);
				counts[p ? 0 : 1]++;
			}];
	}
}

// A burst of pipelines through the completion handler and what their handlers saw.
typedef struct {
	const char* name;
	CFAbsoluteTime begun, first, last;
	_Atomic int inside;
	_Atomic unsigned beside, answers, without;
	_Atomic unsigned kept;  // handlers that ran while the object of one that had run was still there
	int lost;             // the last one without a pipeline, or -1
	unsigned order[256];  // by answer: which one it was. Plain: only one handler at a time writes it
} burst;

static void answered(burst* b, unsigned which, id state, NSError* e) {
	if (b->inside++) b->beside++;
	b->last = CFAbsoluteTimeGetCurrent();
	if (!b->answers) b->first = b->last;
	if (!state) b->lost = (int)which;
	if (!state && (!b->without++ || !e)) printf("stress handlers: %s: %u of the burst: %s\n", b->name, which, e ? e.localizedDescription.UTF8String : "neither a pipeline nor an error");
	b->order[b->answers % 256] = which;
	usleep(arc4random_uniform(1500));
	b->inside--;
	b->answers++;
}

// Waits for the burst's `n` answers: all with a pipeline but `lost` (-1: all), each once.
static bool all_answered(burst* b, unsigned n, int lost) {
	for (int i = 0; i < 6000 && b->answers < n; i++) usleep(10000);
	usleep(20000);
	unsigned back = 0, twice = 0;
	for (unsigned i = 1; i < n && i < b->answers; i++) {
		back += b->order[i] < b->order[i - 1];
		for (unsigned j = 0; j < i; j++) twice += b->order[j] == b->order[i];
	}
	bool good = b->answers == n && !twice && !b->beside && b->without == (lost >= 0) && b->lost == lost;
	printf("stress handlers: %-28s %2u of %2u answers (%u without a pipeline), first after %.2f s, last after %.2f s; %u twice, %u beside another%s; told only: %u after a later one, %u while an earlier one's object was there; order",
		b->name, b->answers, n, b->without, b->first - b->begun, b->last - b->begun, twice, b->beside, good ? "" : "  BAD", back, b->kept);
	for (unsigned i = 0; i < n && i < b->answers; i++) printf(" %u", b->order[i]);
	printf("\n");
	return good;
}

static void ask(id<MTLDevice> dev, id<MTLLibrary> lib, burst* b, unsigned which, NSString* name, uint32_t k) {
	if ([name isEqual:@"c"] || [name isEqual:@"refused_kernel"])
		[dev newComputePipelineStateWithFunction:constant(lib, name, k) completionHandler:^(id<MTLComputePipelineState> p, NSError* e) { answered(b, which, p, e); }];
	else
		[dev newRenderPipelineStateWithDescriptor:description_of(lib, name, k) completionHandler:^(id<MTLRenderPipelineState> p, NSError* e) { answered(b, which, p, e); }];
}

static _Atomic bool alive[256];
@interface held : NSObject { @public unsigned number; } @end
@implementation held
- (void)dealloc { alive[number] = false; }
@end
// The handler is all that holds the object. `kept` counts the handlers that find one of a handler before them still there.
static void ask_holding(id<MTLDevice> dev, id<MTLLibrary> lib, burst* b, unsigned which, uint32_t k) {
	@autoreleasepool {
		held* object = [held new];
		object->number = which;
		alive[which] = true;
		[dev newComputePipelineStateWithFunction:constant(lib, @"c", k) completionHandler:^(id<MTLComputePipelineState> p, NSError* e) {
			for (unsigned i = 0; i < b->answers; i++) if (alive[b->order[i]]) { b->kept++; break; }
			(void)object;
			answered(b, which, p, e);
		}];
	}
}

// A handler that makes a pipeline and waits for it, and asks for the next `left`.
static void chain(id<MTLDevice> dev, id<MTLLibrary> lib, burst* b, unsigned which, unsigned left, uint32_t k) {
	[dev newComputePipelineStateWithFunction:constant(lib, @"c", k) completionHandler:^(id<MTLComputePipelineState> p, NSError* e) {
		id<MTLRenderPipelineState> q = [dev newRenderPipelineStateWithDescriptor:description_of(lib, @"f", k) error:NULL];
		if (left) chain(dev, lib, b, which + 100, left - 1, k + 1);
		answered(b, which, q ? p : nil, e);
	}];
}

static int handlers(id<MTLDevice> dev, id<MTLLibrary> lib, unsigned n) {
	unsigned bad = 0;
	for (unsigned round = 0; round < n; round++) {
		uint32_t k = arc4random() >> 9;
		burst* b = calloc(8, sizeof *b);   // never freed: a late answer still finds it
		const char* names[] = { "24 compute", "24 render", "compute, one refused", "both kinds, one not linked", "from two threads", "handlers that make more", "one that takes its time", "handlers that hold something" };
		for (int i = 0; i < 8; i++) b[i].name = names[i], b[i].lost = -1;
#define BEGIN(i) (b[i].begun = CFAbsoluteTimeGetCurrent(), &b[i])
		BEGIN(0); for (unsigned i = 0; i < 24; i++) ask(dev, lib, &b[0], i, @"c", k++);
		bad += !all_answered(&b[0], 24, -1);
		BEGIN(1); for (unsigned i = 0; i < 24; i++) ask(dev, lib, &b[1], i, @"f", k++);
		bad += !all_answered(&b[1], 24, -1);
		// without a renderer that refuses the kernel all 12 are made
		id probe = [dev newComputePipelineStateWithFunction:constant(lib, @"refused_kernel", k) error:NULL];
		BEGIN(2); for (unsigned i = 0; i < 12; i++) ask(dev, lib, &b[2], i, i == 5 ? @"refused_kernel" : @"c", k++);
		bad += !all_answered(&b[2], 12, probe ? -1 : 5);
		BEGIN(3); for (unsigned i = 0; i < 16; i++) ask(dev, lib, &b[3], i, i == 6 ? @"unlinked" : i & 1 ? @"c" : @"f", k++);
		bad += !all_answered(&b[3], 16, 6);
		BEGIN(4);
		for (unsigned t = 0; t < 2; t++) {
			uint32_t from = k + t * 12;
			[NSThread detachNewThreadWithBlock:^{ for (unsigned i = 0; i < 12; i++) ask(dev, lib, &b[4], i * 2 + t, @"c", from + i); }];
		}
		k += 24;
		bad += !all_answered(&b[4], 24, -1);
		BEGIN(5); for (unsigned i = 0; i < 6; i++) chain(dev, lib, &b[5], i, 3, k += 4);
		bad += !all_answered(&b[5], 24, -1);
		uint32_t from = k += 24;
		k += 24;
		BEGIN(6);
		[dev newComputePipelineStateWithFunction:constant(lib, @"c", from) completionHandler:^(id<MTLComputePipelineState> p, NSError* e) {
			dispatch_group_t others = dispatch_group_create();
			__block _Atomic unsigned got = 0;
			b[6].inside++;   // until this one is through
			for (uint32_t t = 0; t < 8; t++) {
				dispatch_group_enter(others);
				[NSThread detachNewThreadWithBlock:^{
					for (uint32_t i = 0; i < 2; i++) got += !![dev newRenderPipelineStateWithDescriptor:description_of(lib, @"f", from + 8 + t * 2 + i) error:NULL];
					dispatch_group_leave(others);
				}];
			}
			for (uint32_t i = 1; i < 8; i++) ask(dev, lib, &b[6], i, @"c", from + i);
			bool late = dispatch_group_wait(others, dispatch_time(DISPATCH_TIME_NOW, 60 * NSEC_PER_SEC));
			printf("stress handlers: while a handler ran, 8 threads got %u of 16 pipelines in %.2f s\n", got, CFAbsoluteTimeGetCurrent() - b[6].begun);
			sleep(1);
			b[6].inside--;
			answered(&b[6], 0, late || got != 16 ? nil : p, e);
		}];
		bad += !all_answered(&b[6], 8, -1);
		BEGIN(7); for (unsigned i = 0; i < 24; i++) ask_holding(dev, lib, &b[7], i, k++);
		bad += !all_answered(&b[7], 24, -1);
		if (!round)
			[dev newComputePipelineStateWithFunction:constant(lib, @"c", k + 9) completionHandler:^(id<MTLComputePipelineState> p, NSError* e) {
				printf("stress handlers: a handler's queue is \"%s\"%s\n", dispatch_queue_get_label(DISPATCH_CURRENT_QUEUE_LABEL), p && !e ? "" : " BAD");
			}];
		sleep(round ? 0 : 1);
	}
	return bad != 0;
}

static int waits(id<MTLDevice> dev, id<MTLLibrary> lib, unsigned n) {
	static _Atomic unsigned begun, returned, seen, answered, made;
	id<MTLSharedEvent> event = [dev newSharedEvent];
	for (unsigned i = 0; i < n; i++) {
		NSThread* t = [[NSThread alloc] initWithBlock:^{
			begun++;
			seen += [event waitUntilSignaledValue:1 timeoutMS:90000];
			returned++;
		}];
		t.stackSize = 128 << 10;
		[t start];
	}
	for (int i = 0; i < 1000 && begun < n; i++) usleep(10000);
	sleep(3);   // so that each has asked
	CFAbsoluteTime at = CFAbsoluteTimeGetCurrent();
	static _Atomic unsigned counts[2];
	static id<MTLRenderPipelineState> p;   // the first thread's
	uint32_t k = arc4random() >> 8 | 1;
	twelve(dev, lib, counts);
	for (uint32_t i = 0; i < 12; i++)
		[NSThread detachNewThreadWithBlock:^{
			id<MTLRenderPipelineState> q = [dev newRenderPipelineStateWithDescriptor:description_of(lib, @"f", k + i) error:NULL];
			if (!i) p = q;
			made += !!q;
			answered++;
		}];
	for (int i = 0; i < 3000 && (answered < 12 || counts[0] + counts[1] < 12); i++) usleep(10000);
	unsigned meanwhile = returned;
	printf("stress waits: %u of 12 and %u of 12 pipelines after %.2f s with %u of %u threads waiting\n",
		counts[0], made, CFAbsoluteTimeGetCurrent() - at, begun - meanwhile, n);
	bool drew = answered == 12 && p && drawn_with(dev, [dev newCommandQueue], p) == ((k & 0xffffff) | 0xff000000);
	id<MTLCommandBuffer> b = [[dev newCommandQueue] commandBuffer];
	[b encodeSignalEvent:event value:1];
	[b commit];
	for (int i = 0; i < 2000 && returned < n; i++) usleep(10000);
	printf("stress waits: signalled; %u of %u returned, %u saw it, %.2f s\n", returned, n, seen, CFAbsoluteTimeGetCurrent() - at);
	return !drew || counts[0] != 12 || made != 12 || meanwhile || returned != n || seen != n;
}

static int crowd(id<MTLDevice> dev, id<MTLLibrary> lib, unsigned n) {
	static _Atomic unsigned answered, made, frames;
	static _Atomic double last, longest;  // when the last frame was done, and the longest time without one
	// everything but the pipelines is made before: their requests come close together
	uint32_t k = arc4random() >> 8;
	NSMutableArray* all = [NSMutableArray array];
	for (uint32_t i = 0; i < n; i++) [all addObject:description_of(lib, @"f", k + i)];
	dispatch_semaphore_t go = dispatch_semaphore_create(0);
	for (MTLRenderPipelineDescriptor* d in all) {
		NSThread* t = [[NSThread alloc] initWithBlock:^{
			dispatch_semaphore_wait(go, DISPATCH_TIME_FOREVER);
			NSError* e = nil;
			if ([dev newRenderPipelineStateWithDescriptor:d error:&e]) made++;
			else printf("stress crowd: no pipeline: %s\n", e.localizedDescription.UTF8String);
			answered++;
		}];
		t.stackSize = 512 << 10;
		[t start];
	}
	last = CFAbsoluteTimeGetCurrent();
	[NSThread detachNewThreadWithBlock:^{
		id<MTLCommandQueue> q = [dev newCommandQueue];
		id<MTLBuffer> bytes = [dev newBufferWithLength:4096 options:MTLResourceStorageModePrivate];
		while (!over) @autoreleasepool {
			id<MTLCommandBuffer> b = [q commandBuffer];
			id<MTLBlitCommandEncoder> e = [b blitCommandEncoder];
			[e fillBuffer:bytes range:NSMakeRange(0, 4096) value:(uint8_t)frames];
			[e endEncoding];
			[b commit];
			[b waitUntilCompleted];
			double now = CFAbsoluteTimeGetCurrent();
			if (now - last > longest) longest = now - last;
			last = now;
			frames++;
			usleep(4000);
		}
	}];
	printf("stress crowd: %u threads wait\n", n);
	sleep(1);
	unsigned before = frames;
	longest = 0;
	printf("stress crowd: %u frames; all ask now\n", before);
	CFAbsoluteTime begun = CFAbsoluteTimeGetCurrent();
	for (unsigned i = 0; i < n; i++) dispatch_semaphore_signal(go);
	for (int i = 0; i < 18000 && answered < n; i++) {
		if (i && !(i % 50)) printf("stress crowd: %u of %u answered, %u frames\n", answered, n, frames - before);
		usleep(10000);
	}
	double now = CFAbsoluteTimeGetCurrent(), pause = now - last;
	if (pause < longest) pause = longest;
	printf("stress crowd: %u of %u pipelines after %.2f s; %u frames meanwhile, longest pause %.2f s\n", made, n, now - begun, frames - before, pause);
	over = 1;
	return made != n || frames == before || pause > 5;
}

static int child(const char* self, const char* what) {
	const char* args[] = { self, "-stress", what, NULL };
	pid_t pid;
	int status = 0, r = posix_spawn(&pid, self, NULL, NULL, (char**)args, *_NSGetEnviron());
	if (r) { printf("stress: posix_spawn: %s\n", strerror(r)); return -1; }
	while (waitpid(pid, &status, 0) < 0 && errno == EINTR) {}
	return WIFEXITED(status) ? WEXITSTATUS(status) : 1000 + WTERMSIG(status);
}

static int children(const char* self, const char* what, unsigned n) {
	unsigned bad = 0, blank = 0;
	CFAbsoluteTime begun = CFAbsoluteTimeGetCurrent();
	for (unsigned i = 0; i < n; i++) {
		int r = child(self, what);
		if (r && bad++ < 5) printf("stress: %s %u ended with %d\n", what, i, r);
		if (!strcmp(what, "exiting") && (r = child(self, "one")) && blank++ < 5) printf("stress: after %s %u, one ended with %d\n", what, i, r);
	}
	printf("stress: %u of %s in %.1f s: %u ended badly, %u times the next one did not draw\n", n, what, CFAbsoluteTimeGetCurrent() - begun, bad, blank);
	return bad || blank;
}

int stress(const char* self, NSString* what, unsigned n) {
	int r = 1;
	setvbuf(stdout, NULL, _IOLBF, 0);   // what was said before a crash is there
	reason_wanted();
	if ([what isEqual:@"exit"]) r = children(self, "exiting", n ?: 50);
	else if ([what isEqual:@"freed"]) r = children(self, "freeing", n ?: 10);
	else if ([what isEqual:@"killed"]) r = killed(self, n ?: 20);
	else {
		static _Atomic unsigned counts[2];
		@autoreleasepool {
			id<MTLDevice> dev = MTLCreateSystemDefaultDevice();
			NSError* e = nil;
			id<MTLLibrary> lib = [dev newLibraryWithSource:SOURCE options:nil error:&e];
			if (!lib) { printf("stress: no library: %s\n", dev ? e.localizedDescription.UTF8String : "no device"); return 3; }
			if ([what isEqual:@"rounds"]) r = rounds(dev, lib, n ?: 4000);
			else if ([what isEqual:@"handlers"]) r = handlers(dev, lib, n ?: 5);
			else if ([what isEqual:@"waits"]) r = waits(dev, lib, n ?: 50);
			else if ([what isEqual:@"crowd"]) r = crowd(dev, lib, n ?: 80);
			else if ([what isEqual:@"locks"]) r = locks(dev);
			else if ([what isEqual:@"locks-loop"]) r = locks_loop(dev);
			else if ([what isEqual:@"refused"] || [what isEqual:@"thrown"]) r = refused(dev, lib, what);
			else if ([what isEqual:@"holding"]) return holding(dev, n);
			else if ([what isEqual:@"one"]) {
				uint32_t k = arc4random() >> 8 | 1;
				id<MTLRenderPipelineState> p = [dev newRenderPipelineStateWithDescriptor:description_of(lib, @"f", k) error:&e];
				return !p || drawn_with(dev, [dev newCommandQueue], p) != ((k & 0xffffff) | 0xff000000);
			} else if ([what isEqual:@"exiting"]) {
				twelve(dev, lib, counts);
				usleep(arc4random_uniform(300000));
				_exit(0);
			} else if ([what isEqual:@"freeing"]) twelve(dev, lib, counts);
			else { printf("stress: no case %s\n", what.UTF8String); return 2; }
		}
		if ([what isEqual:@"freeing"]) {   // nothing of ours holds the device any more
			for (int i = 0; i < 3000 && counts[0] + counts[1] < 12; i++) usleep(10000);
			if (counts[0] != 12) printf("stress child: %u of 12 pipelines, %u errors\n", counts[0], counts[1]);
			return counts[0] != 12;
		}
	}
	printf("stress %s: %s\n", what.UTF8String, r ? "BAD" : "ok");
	fflush(stdout);
	return r;
}
