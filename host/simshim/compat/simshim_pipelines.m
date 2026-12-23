// x86Sim: pipelines an app asks for with a completion handler are made side by side (docs/protocols/METAL.md). ARC.
//
// Metal's last step of making such a pipeline runs on one serial queue of the device (-[_MTLDevice serialQueue]): it asks
// MTLSimDriver for the pipeline, which asks metalhostd and waits for the answer, and then calls the handler. So twelve
// pipelines asked for at once came one after the other, each after the compile times of all before it. Without a handler
// the very same step runs on the thread that asks, on as many threads at once as the app likes.
//
// Here the serial queue passes the steps on to a few threads (simshim_lane.h). When a step calls the handler, the call is
// kept, and goes back to the serial queue once all earlier steps are done. So handlers run as they did: on that queue,
// never two at a time, in its order, and each with the pipeline or the error of its own step, which it gets only when the
// step is over. What a handler holds is let go of there too, before the next one runs. The errors Metal reports from its
// own compile, before that step, still come from the thread that found them.
//
// A compute or a tile pipeline comes to the serial queue twice: a short step that only sends the second one there. It stays
// on the queue (in place), or the second steps, and with them the handlers, could change places.
//
// Metal.framework (iOS 27.3) uses the serial queue in MTLCompiler's three methods below and what they call, and nowhere
// else but in -[_MTLDevice architecture], which makes its value there once. It hands every step over with
// dispatch_group_notify. The four methods are replaced together or not at all, and only if each is there with the types
// written for.
#import <Foundation/Foundation.h>
#include "simshim_lane.h"
#include "simshim_real.h"
#include <mach-o/dyld.h>
#include <objc/runtime.h>
#include <stdatomic.h>
#include <stdlib.h>
#include <unistd.h>

#define DYLD_INTERPOSE(_replacement, _replacee) \
	__attribute__((used)) static struct { const void* replacement; const void* replacee; } _interpose_##_replacee \
	__attribute__((section("__DATA,__interpose"))) = { (const void*) (unsigned long) &_replacement, (const void*) (unsigned long) &_replacee };

typedef struct {
	shim_piece piece;     // first: the lane knows the step by it
	const void* metals;   // Metal's block, until it runs
	const void* answer;   // the handler's call, or NULL if the step made none
	const void* serial;   // the queue the step came on
} step;
static __thread step* step_now;   // the one this thread does
static __thread bool asks_twice;  // this thread is in a method whose pipeline comes to the serial queue twice
static const char of_a_device;    // set on a device's serial queue
static atomic_bool any_device;    // once one has it

static void step_does(shim_piece* p)
{
	step *s = (step*) p, *outer = step_now;
	step_now = s;
	@autoreleasepool {
		dispatch_block_t metals = CFBridgingRelease(s->metals);
		metals();
	}
	step_now = outer;
}
static void step_says(shim_piece* p)
{
	step* s = (step*) p;
	dispatch_queue_t serial = CFBridgingRelease(s->serial);
	const void* answer = s->answer;
	if (answer)
		dispatch_async(serial, ^{
			// the only reference to it, and with it to the app's handler, ends here on the queue
			dispatch_block_t call = CFBridgingRelease(answer);
			call();
		});
	free(s);
}
static void lane_thread(shim_lane* l)
{
	static dispatch_queue_t workers;
	static dispatch_once_t once;
	dispatch_once(&once, ^{ workers = dispatch_queue_create("x86sim.pipelines", DISPATCH_QUEUE_CONCURRENT); });
	dispatch_async(workers, ^{ shim_lane_work(l); });  // with the priority of the step that came
}
// One for all devices of the process. limit: pipelines_install
static shim_lane lane = { .thread = lane_thread, .does = step_does, .says = step_says, .lock = PTHREAD_MUTEX_INITIALIZER };

// Every dispatch_group_notify of every process comes here, for queues and groups Metal knows nothing of. ARC must not retain
// those: a queue whose owner has let go of it still runs its last block, which may well ask with it, and libdispatch ends a
// process that retains such an object ("Resurrection of an object"). The real function never does, so this one doesn't. And
// in a process that has made no pipeline, as most, it does not even look at the queue.
static void lane_group_notify(__unsafe_unretained dispatch_group_t g, __unsafe_unretained dispatch_queue_t q, __unsafe_unretained dispatch_block_t metals)
{
	if (!any_device || !dispatch_queue_get_specific(q, &of_a_device)) {
		SHIM_REAL(dispatch_group_notify)(g, q, metals);
		return;
	}
	dispatch_block_t whole = metals;  // these two the step keeps. The device has its queue
	dispatch_queue_t serial = q;
	bool in_place = asks_twice;
	SHIM_REAL(dispatch_group_notify)(g, q, ^{
		step* s = calloc(1, sizeof *s);
		if (!s)
			abort();
		s->metals = CFBridgingRetain(whole);
		s->serial = CFBridgingRetain(serial);
		(in_place ? shim_lane_in_place : shim_lane_beside)(&lane, &s->piece);
	});
}
DYLD_INTERPOSE(lane_group_notify, dispatch_group_notify)

typedef void (^handler)(id state, id reflection, id error);
// What Metal gets in place of the app's handler. Its call takes the app's handler along: whatever Metal still holds of this
// one afterwards, on whichever thread, holds nothing of the app's.
static handler answers_in_order(handler apps)
{
	if (!apps)
		return nil;
	__block handler once = apps;
	return ^(id state, id reflection, id error) {
		handler h = once;
		once = nil;
		if (!h)
			return;
		if (!step_now || step_now->answer) {  // an error of Metal's own, before any step
			h(state, reflection, error);
			return;
		}
		dispatch_block_t answer = ^{ h(state, reflection, error); };
		step_now->answer = CFBridgingRetain(answer);
	};
}

static dispatch_queue_t (*serial_orig)(id, SEL);
static dispatch_queue_t device_serial(id self, SEL sel)
{
	dispatch_queue_t q = serial_orig(self, sel);
	if (q && !dispatch_queue_get_specific(q, &of_a_device)) {
		// in this order: a thread that finds the queue marked goes on to lane_group_notify
		any_device = true;
		dispatch_queue_set_specific(q, &of_a_device, (void*) &of_a_device, NULL);
	}
	return q;
}

// MTLCompiler's methods begin with "new": what they return is the caller's
typedef id (*render_fn)(id, SEL, id, unsigned long, void*, id, void*, id, handler) NS_RETURNS_RETAINED;
typedef id (*compute_fn)(id, SEL, id, unsigned long, id, id, void*, void*, id, handler) NS_RETURNS_RETAINED;
static IMP render_orig, tile_orig, compute_orig;

NS_RETURNS_RETAINED static id render_pipeline(id self, SEL sel, id d, unsigned long options, void* refl, id archive, void* err, id task, handler h)
{
	bool outer = asks_twice;  // a handler may ask for the next pipeline
	asks_twice = false;
	id p = ((render_fn) render_orig)(self, sel, d, options, refl, archive, err, task, answers_in_order(h));
	asks_twice = outer;
	return p;
}
NS_RETURNS_RETAINED static id tile_pipeline(id self, SEL sel, id d, unsigned long options, void* refl, id archive, void* err, id task, handler h)
{
	bool outer = asks_twice;
	asks_twice = true;
	id p = ((render_fn) tile_orig)(self, sel, d, options, refl, archive, err, task, answers_in_order(h));
	asks_twice = outer;
	return p;
}
NS_RETURNS_RETAINED static id compute_pipeline(id self, SEL sel, id d, unsigned long options, id cache, id archive, void* refl, void* err, id task, handler h)
{
	bool outer = asks_twice;
	asks_twice = true;
	id p = ((compute_fn) compute_orig)(self, sel, d, options, cache, archive, refl, err, task, answers_in_order(h));
	asks_twice = outer;
	return p;
}

// Whether two type encodings are the same but for the offsets in the first.
static bool same_types(const char* a, const char* b)
{
	for (;; a++) {
		if (*a >= '0' && *a <= '9')
			continue;
		if (*a != *b++)
			return false;
		if (!*a)
			return true;
	}
}

// NULL, or what of this runtime's Metal is not as it was written for
static const char* pipelines_install(Class dev)
{
	Class compiler = objc_getClass("MTLCompiler");
	struct { Class __unsafe_unretained c; const char *name, *types; IMP mine; IMP* orig; Method m; } h[] = {
		{ compiler, "newRenderPipelineStateWithDescriptorInternal:options:reflection:destinationBinaryArchive:error:compilerTask:"
			"completionHandler:", "@@:@Q^@@^@@@?", (IMP) render_pipeline, &render_orig, NULL },
		{ compiler, "newRenderPipelineStateWithTileDescriptorInternal:options:reflection:destinationBinaryArchive:error:compilerTask:"
			"completionHandler:", "@@:@Q^@@^@@@?", (IMP) tile_pipeline, &tile_orig, NULL },
		{ compiler, "newComputePipelineStateWithDescriptorInternal:options:pipelineCache:destinationBinaryArchive:reflection:error:"
			"compilerTask:completionHandler:", "@@:@Q@@^@^@@@?", (IMP) compute_pipeline, &compute_orig, NULL },
		{ dev, "serialQueue", "@@:", (IMP) device_serial, (IMP*) &serial_orig, NULL },
	};
	size_t n = sizeof h / sizeof *h;
	for (size_t i = 0; i < n; i++) {
		h[i].m = h[i].c ? class_getInstanceMethod(h[i].c, sel_registerName(h[i].name)) : NULL;
		if (!h[i].m || !same_types(method_getTypeEncoding(h[i].m), h[i].types))
			return h[i].name;
	}
	// half the processors: the app and its frames need some while pipelines are made
	long cpus = sysconf(_SC_NPROCESSORS_ONLN) / 2;
	lane.limit = cpus < 2 ? 2 : cpus > 8 ? 8 : (unsigned) cpus;
	for (size_t i = 0; i < n; i++) {
		*h[i].orig = method_getImplementation(h[i].m);
		if (!class_addMethod(h[i].c, method_getName(h[i].m), h[i].mine, method_getTypeEncoding(h[i].m)))
			method_setImplementation(h[i].m, h[i].mine);
	}
	return NULL;
}
static bool pipelines_done;
static void pipelines_added(const struct mach_header* mh, intptr_t slide)
{
	(void) mh; (void) slide;
	if (__atomic_load_n(&pipelines_done, __ATOMIC_ACQUIRE))
		return;
	Class dev = objc_getClass("MTLSimDevice");
	if (!dev || __atomic_exchange_n(&pipelines_done, true, __ATOMIC_ACQ_REL))
		return;
	const char* other = pipelines_install(dev);
	if (other)
		fprintf(stderr, "simshim: Metal's %s is not the one written for: pipelines with a completion handler are made one after the other\n", other);
}
__attribute__((constructor)) static void shim_pipelines_setup(void)
{
	_dyld_register_func_for_add_image(pipelines_added);
}

// after each dlopen (simshim.c shim_metal_dlopen): MTLSimDriver's classes are registered by then
__attribute__((visibility("hidden"))) void shim_pipelines_load(void)
{
	if (!__atomic_load_n(&pipelines_done, __ATOMIC_ACQUIRE))
		pipelines_added(NULL, 0);
}
