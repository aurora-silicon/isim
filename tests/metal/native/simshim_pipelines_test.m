// simshim_pipelines.m itself, with ARC, run on Linux (test_simshim_pipelines.py builds and runs it; no phone, no Metal). What
// it is linked with on a phone is stood in for here, as far as it uses it: ARC's and the blocks' runtime, dispatch queues,
// Metal's three methods and the device's serial queue.
//
// The same requests are made twice, with Metal as it is and with libsimshim's methods in place, and every handler must
// come the same way: on the serial queue, never two at a time, in the same order, once, with the result of its own request,
// and what it holds is let go of there before the next one runs. With libsimshim several pipelines are made at once, on no
// more threads than it allows itself. What a request says reaches Metal as it is, one without a handler too.
#include <pthread.h>
#include <stdatomic.h>
#include <stdbool.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>

static atomic_int bad;
#define CHECK(c, ...) do { if (!(c) && bad++ < 10) { printf("line %d: ", __LINE__); printf(__VA_ARGS__); printf("\n"); } } while (0)

// --- objects and blocks. An object is freed with its last reference; `live` counts both kinds.
typedef struct object { void* isa; atomic_int refs; int number; void (*freed)(struct object*); } object;
typedef struct block {
	void* isa;
	int flags;
	atomic_int refs;  // the ABI's `reserved`
	void* invoke;
	struct { unsigned long reserved, size; void (*copy)(void* to, const void* from); void (*dispose)(const void*); }* about;
} block;
typedef struct byref { void* isa; struct byref* forwarding; int flags, size; void (*copy)(void* to, void* from); void (*dispose)(void*); } byref;
void *_NSConcreteStackBlock[32], *_NSConcreteGlobalBlock[32], *_NSConcreteMallocBlock[32];
static void* an_object[1];
static atomic_int live;
enum { HAS_COPY = 1 << 25, ON_HEAP = 1 << 24, IS_BYREF = 8, IS_BLOCK = 7, OF_BYREF = 128 };

void* _Block_copy(const void* p)
{
	block* b = (block*) p;
	if (!b || b->isa == _NSConcreteGlobalBlock)
		return b;
	if (b->isa == _NSConcreteMallocBlock) {
		b->refs++;
		return b;
	}
	block* c = malloc(b->about->size);
	memcpy((void*) c, (void*) b, b->about->size);
	c->isa = _NSConcreteMallocBlock;
	c->refs = 1;
	live++;
	if (c->flags & HAS_COPY)
		c->about->copy(c, b);
	return c;
}
void _Block_release(const void* p)
{
	block* b = (block*) p;
	if (!b || b->isa != _NSConcreteMallocBlock || --b->refs)
		return;
	if (b->flags & HAS_COPY)
		b->about->dispose(b);
	free(b);
	live--;
}
void* objc_retain(void* p)
{
	object* o = p;
	if (o && o->isa == an_object && o->refs <= 0)
		CHECK(false, "an object is retained after its owner let go of it: libdispatch ends the process there");
	else if (o && o->isa == an_object)
		o->refs++;
	else if (o && o->isa == _NSConcreteMallocBlock)
		_Block_copy(o);
	return o;
}
void objc_release(void* p)
{
	object* o = p;
	if (!o || o->isa != an_object) {
		_Block_release(o);
	} else if (!--o->refs) {
		if (o->freed)
			o->freed(o);
		free(o);
		live--;
	}
}
void* objc_retainBlock(void* p) { return _Block_copy(p); }
void objc_storeStrong(void** at, void* p)
{
	void* was = *at;
	*at = objc_retain(p);
	objc_release(was);
}
void _Block_object_assign(void* to, const void* p, const int kind)
{
	if (kind == IS_BYREF) {
		byref* from = ((byref*) p)->forwarding;
		if (!(from->flags & ON_HEAP)) {
			byref* c = malloc((size_t) from->size);
			memcpy(c, from, (size_t) from->size);
			c->flags |= ON_HEAP;
			c->isa = calloc(1, sizeof(atomic_int));  // its count: one for the variable's scope
			*(atomic_int*) c->isa = 1;
			c->forwarding = from->forwarding = c;
			if (from->flags & HAS_COPY)
				from->copy(c, from);
			live++;
			from = c;
		}
		++*(atomic_int*) from->isa;
		*(void**) to = from;
	} else {
		CHECK(!(kind & ~IS_BLOCK), "a capture of kind %d, which this does not know", kind);
		*(void**) to = kind == IS_BLOCK ? _Block_copy(p) : objc_retain((void*) p);
	}
}
void _Block_object_dispose(const void* p, const int kind)
{
	if (kind != IS_BYREF) {
		objc_release((void*) p);
		return;
	}
	byref* b = ((byref*) p)->forwarding;
	if (!(b->flags & ON_HEAP) || --*(atomic_int*) b->isa)
		return;
	if (b->flags & HAS_COPY)
		b->dispose(b);
	free(b->isa);
	free(b);
	live--;
}
static __thread struct { void* p[256]; int n; } pool;
void* objc_autorelease(void* p) { CHECK(pool.n < 256, "the pool is full"); return pool.p[pool.n++] = p; }
void* objc_autoreleasePoolPush(void) { return (void*) (intptr_t) (pool.n + 1); }
void objc_autoreleasePoolPop(void* mark) { while (pool.n >= (intptr_t) mark) objc_release(pool.p[--pool.n]); }
void* objc_autoreleaseReturnValue(void* p) { return objc_autorelease(p); }
void* objc_retainAutorelease(void* p) { return objc_autorelease(objc_retain(p)); }
void* objc_retainAutoreleaseReturnValue(void* p) { return objc_autorelease(objc_retain(p)); }
void* objc_retainAutoreleasedReturnValue(void* p) { return objc_retain(p); }
void* objc_unsafeClaimAutoreleasedReturnValue(void* p) { return p; }

// --- what the code reads from Apple's headers (the headers themselves are empty files)
#define nil ((id) 0)
#define NS_RETURNS_RETAINED __attribute__((ns_returns_retained))
typedef id (*IMP)(void);
typedef struct method { const char *name, *types; IMP imp; }* Method;
@class queue;
typedef queue* dispatch_queue_t;
typedef id dispatch_group_t;
typedef void (^dispatch_block_t)(void);
typedef long dispatch_once_t;
#define DISPATCH_QUEUE_CONCURRENT ((void*) 1)
static inline const void* CFBridgingRetain(id x) { return (__bridge_retained const void*) x; }
static inline id CFBridgingRelease(const void* x) { return (__bridge_transfer id) x; }
#define NEW(type, ...) ({ type* _o = malloc(sizeof(type)); *_o = (type) { .o = { .isa = an_object, .refs = 1 }, __VA_ARGS__ }; live++; _o; })

// --- queues: a thread for the serial one, and one for each block of the others
typedef struct item { struct item* after; const void* block; } item;
typedef struct { object o; bool serial; pthread_t thread; pthread_mutex_t lock; pthread_cond_t more; item *first, **last; const void *key, *value; } a_queue;
static __thread a_queue* on;  // the serial queue whose thread this is
static void run(const void* block)
{
	void* mark = objc_autoreleasePoolPush();
	((__bridge dispatch_block_t) block)();
	_Block_release(block);
	objc_autoreleasePoolPop(mark);
}
static void* serial_thread(void* p)
{
	a_queue* q = on = p;
	for (;;) {
		pthread_mutex_lock(&q->lock);
		while (!q->first)
			pthread_cond_wait(&q->more, &q->lock);
		item* i = q->first;
		if (!(q->first = i->after))
			q->last = &q->first;
		pthread_mutex_unlock(&q->lock);
		const void* b = i->block;
		free(i);
		if (!b)
			return NULL;
		run(b);
	}
}
static void put(a_queue* q, const void* block)
{
	item* i = malloc(sizeof *i);
	*i = (item) { NULL, block };
	pthread_mutex_lock(&q->lock);
	*q->last = i;
	q->last = &i->after;
	pthread_cond_signal(&q->more);
	pthread_mutex_unlock(&q->lock);
}
static void* one_block(void* b) { run(b); return NULL; }
static dispatch_queue_t dispatch_queue_create(const char* name, void* kind)
{
	(void) name;
	a_queue* q = NEW(a_queue, .serial = !kind);
	pthread_mutex_init(&q->lock, NULL);
	pthread_cond_init(&q->more, NULL);
	q->last = &q->first;
	if (q->serial)
		pthread_create(&q->thread, NULL, serial_thread, q);
	return (__bridge_transfer dispatch_queue_t) (void*) q;
}
// Like libdispatch's own, these three retain nothing the way ARC does
static void dispatch_async(__unsafe_unretained dispatch_queue_t to, __unsafe_unretained dispatch_block_t b)
{
	a_queue* q = (__bridge void*) to;
	void* kept = _Block_copy((__bridge void*) b);
	pthread_t t;
	if (q->serial)
		put(q, kept);
	else if (!pthread_create(&t, NULL, one_block, kept))
		pthread_detach(t);
}
static void dispatch_group_notify(__unsafe_unretained dispatch_group_t g, __unsafe_unretained dispatch_queue_t q, __unsafe_unretained dispatch_block_t b) { (void) g; dispatch_async(q, b); }  // all in it is done
static void dispatch_once(dispatch_once_t* once, dispatch_block_t b)
{
	static pthread_mutex_t lock = PTHREAD_MUTEX_INITIALIZER;
	pthread_mutex_lock(&lock);
	if (!*once)
		b();
	*once = 1;
	pthread_mutex_unlock(&lock);
}
static atomic_int looks;
static void* dispatch_queue_get_specific(__unsafe_unretained dispatch_queue_t q, const void* key) { a_queue* a = (__bridge void*) q; looks++; return a->key == key ? (void*) a->value : NULL; }
static void (*marked)(a_queue* q);  // what another thread does at the moment a queue is marked, once
static void dispatch_queue_set_specific(dispatch_queue_t q, const void* key, void* value, void* end)
{
	(void) end;
	a_queue* a = (__bridge void*) q;
	a->key = key;
	a->value = value;
	void (*then)(a_queue*) = marked;
	marked = NULL;
	if (then)
		then(a);
}

// --- Metal: its classes, and what each method does with a request
typedef void (^handler_t)(id state, id reflection, id error);
static a_queue* serial;
static dispatch_queue_t metal_serial_queue(id self, SEL sel) { (void) self; (void) sel; return (__bridge dispatch_queue_t) (void*) serial; }
static id metal_render(id, SEL, id, unsigned long, void*, id, void*, id, handler_t) NS_RETURNS_RETAINED;
static id metal_tile(id, SEL, id, unsigned long, void*, id, void*, id, handler_t) NS_RETURNS_RETAINED;
static id metal_compute(id, SEL, id, unsigned long, id, id, void*, void*, id, handler_t) NS_RETURNS_RETAINED;
enum { RENDER, TILE, COMPUTE, SERIAL };
static struct method methods[] = {
	{ "newRenderPipelineStateWithDescriptorInternal:options:reflection:destinationBinaryArchive:error:compilerTask:completionHandler:", "@72@0:8@16Q24^@32@40^@48@56@?64", (IMP) metal_render },
	{ "newRenderPipelineStateWithTileDescriptorInternal:options:reflection:destinationBinaryArchive:error:compilerTask:completionHandler:", "@72@0:8@16Q24^@32@40^@48@56@?64", (IMP) metal_tile },
	{ "newComputePipelineStateWithDescriptorInternal:options:pipelineCache:destinationBinaryArchive:reflection:error:compilerTask:completionHandler:", "@80@0:8@16Q24@32@40^@48^@56@64@?72", (IMP) metal_compute },
	{ "serialQueue", "@16@0:8", (IMP) metal_serial_queue },
};
static Class objc_getClass(const char* n) { return (__bridge Class) (void*) (!strcmp(n, "MTLCompiler") || !strcmp(n, "MTLSimDevice") ? n : NULL); }
static SEL sel_registerName(const char* n) { return (SEL) n; }
static Method class_getInstanceMethod(Class c, SEL s)
{
	(void) c;
	for (int i = 0; i < 4; i++)
		if (!strcmp(methods[i].name, (const char*) s))
			return &methods[i];
	return NULL;
}
static const char* method_getTypeEncoding(Method m) { return m->types; }
static IMP method_getImplementation(Method m) { return m->imp; }
static SEL method_getName(Method m) { return (SEL) m->name; }
static IMP method_setImplementation(Method m, IMP i) { IMP was = m->imp; m->imp = i; return was; }
static bool class_addMethod(Class c, SEL s, IMP i, const char* t) { (void) c; (void) s; (void) i; (void) t; return false; }  // each has it
struct mach_header;
static void (*image_added)(const struct mach_header*, intptr_t);
static void _dyld_register_func_for_add_image(void (*f)(const struct mach_header*, intptr_t)) { image_added = f; }

#include "simshim_pipelines.m"

enum { REQUESTS = 60, MORE = 6, ALL = REQUESTS + MORE };
static bool installed;
static atomic_int making, most;
static dispatch_queue_t elsewhere;
typedef struct { object o; } number;
static object* a_number(int n) { number* x = NEW(number); x->o.number = n; return &x->o; }
static int number_of(id x) { return ((object*) (__bridge void*) x)->number; }
// what every request is made with: no real objects, only to be found again
enum { SELF, DESCRIPTOR, ARCHIVE, TASK, CACHE, REFLECTION, ERROR };
static object given[7];
#define GIVEN(i) ((__bridge id) (void*) &given[i])
static void came(id self, SEL sel, int method, id d, void* refl, id archive, void* err, id task)
{
	CHECK(self == GIVEN(SELF) && !strcmp((const char*) sel, methods[method].name) && d == GIVEN(DESCRIPTOR) && refl == &given[REFLECTION] &&
	      archive == GIVEN(ARCHIVE) && err == &given[ERROR] && task == GIVEN(TASK), "%s gets something else than the app gave", methods[method].name);
}
// Requests from EARLY on fail in Metal's own compile, before any step. REFLECTED + n is the reflection of request n.
enum { EARLY = 1000, REFLECTED = 5000 };
// Whether the request ends in the method itself: `p` is then what it returns
static bool here(int n, handler_t h, const void** p)
{
	*p = h ? NULL : a_number(n);
	if (h && n >= EARLY)
		h(nil, nil, CFBridgingRelease(a_number(n)));
	return !h || n >= EARLY;
}
// dyld has Metal call libsimshim's function
static void notify(dispatch_block_t b)
{
	dispatch_queue_t q = ((dispatch_queue_t (*)(id, SEL)) methods[SERIAL].imp)(nil, NULL);
	(installed ? lane_group_notify : dispatch_group_notify)(nil, q, b);
}
static void make(int n, handler_t h)
{
	int now = ++making, m = most;
	while (now > m && !atomic_compare_exchange_weak(&most, &m, now)) {}
	usleep(n % 5 ? 500 : 6000);  // the ones after it are done first
	making--;
	id result = CFBridgingRelease(a_number(n));
	h(n % 7 ? result : nil, n % 7 ? CFBridgingRelease(a_number(REFLECTED + n)) : nil, n % 7 ? nil : result);  // some are refused
	if (installed)  // Metal may keep what it was given for a while, on any thread: nothing of the app's may hang on that
		dispatch_async(elsewhere, ^{
			usleep(20000);
			(void) h;
		});
}
static id metal_render(id self, SEL sel, id d, unsigned long n, void* refl, id archive, void* err, id task, handler_t h)
{
	const void* p;
	came(self, sel, RENDER, d, refl, archive, err, task);
	if (!here((int) n, h, &p))
		notify(^{ make((int) n, h); });
	return CFBridgingRelease(p);
}
static void twice(int n, handler_t h)
{
	notify(^{
		usleep(n % 4 ? 0 : 3000);
		notify(^{ make(n, h); });
	});
}
static id metal_tile(id self, SEL sel, id d, unsigned long n, void* refl, id archive, void* err, id task, handler_t h)
{
	const void* p;
	came(self, sel, TILE, d, refl, archive, err, task);
	if (!here((int) n, h, &p))
		twice((int) n, h);
	return CFBridgingRelease(p);
}
static id metal_compute(id self, SEL sel, id d, unsigned long n, id cache, id archive, void* refl, void* err, id task, handler_t h)
{
	const void* p;
	came(self, sel, COMPUTE, d, refl, archive, err, task);
	CHECK(cache == GIVEN(CACHE), "the pipeline cache is lost");
	if (!here((int) n, h, &p))
		twice((int) n, h);
	return CFBridgingRelease(p);
}

// --- the app
// plain on purpose: only the serial queue's thread touches them
static int order[2][REQUESTS], first[2], handled[2], last, freed, inside;
static int pass;
static void held_is_freed(object* o)
{
	CHECK(on == serial, "what handler %d holds is let go of on another thread", o->number);
	CHECK(last == o->number, "what handler %d holds outlives the next one", o->number);
	freed++;
}
static id request(int n, handler_t h)
{
	struct method* m = &methods[n % 3];
	SEL s = sel_registerName(m->name);
	return n % 3 == COMPUTE ? ((compute_fn) m->imp)(GIVEN(SELF), s, GIVEN(DESCRIPTOR), (unsigned long) n, GIVEN(CACHE), GIVEN(ARCHIVE), &given[REFLECTION], &given[ERROR], GIVEN(TASK), h)
	                        : ((render_fn) m->imp)(GIVEN(SELF), s, GIVEN(DESCRIPTOR), (unsigned long) n, &given[REFLECTION], GIVEN(ARCHIVE), &given[ERROR], GIVEN(TASK), h);
}
// The requests that never see the serial queue
static void at_once(void)
{
	static int told;
	for (int n = EARLY; n < EARLY + 3; n++) {
		void* mark = objc_autoreleasePoolPush();
		told = 0;
		id p = request(n, ^(id state, id reflection, id error) { told += !state && !reflection && error ? number_of(error) : -1; });
		CHECK(told == n && !p, "method %d: the handler of a request that fails before any step got %d", n % 3, told);
		p = request(n, nil);
		CHECK(p && number_of(p) == n, "method %d: a request without a handler returns no pipeline", n % 3);
		p = nil;
		objc_autoreleasePoolPop(mark);
	}
}
static void ask(int n)
{
	object* o = a_number(n);
	o->freed = held_is_freed;
	id held = CFBridgingRelease(o);
	handler_t h = ^(id state, id reflection, id error) {
		CHECK(n % 7 ? reflection && number_of(reflection) == REFLECTED + n : !reflection, "handler %d has another reflection", n);
		CHECK(on == serial, "handler %d on another thread", n);
		CHECK(!inside++, "handler %d beside another one", n);
		CHECK(number_of(held) == n && (n % 7 ? state && !error : !state && error) && number_of(n % 7 ? state : error) == n, "handler %d has another result", n);
		if (n < REQUESTS && first[pass] < REQUESTS)
			order[pass][first[pass]++] = n;
		handled[pass]++;
		last = n;
		if (n < MORE)
			ask(REQUESTS + n);  // when these come depends on when the first ones did
		usleep(100);
		inside--;
	};
	CHECK(!request(n, h), "a request with a handler returns something");
}
static a_queue* a_serial_queue(void)
{
	a_queue* q = NEW(a_queue, .serial = true);
	pthread_mutex_init(&q->lock, NULL);
	pthread_cond_init(&q->more, NULL);
	q->last = &q->first;
	return q;
}
// A queue that is no device's serial one keeps its blocks, also when nobody but its running block has it or the group any more.
static int ran;
static void another_queue(void)
{
	a_queue* q = a_serial_queue();
	object* group = a_number(0);
	int before = ran;
	for (int i = 0; i < 3; i++) {
		q->o.refs = group->refs = i != 1;
		lane_group_notify((__bridge id) (void*) group, (__bridge dispatch_queue_t) (void*) q, ^{ ran += on == q; });
	}
	objc_release(group);
	put(q, NULL);
	pthread_create(&q->thread, NULL, serial_thread, q);
	pthread_join(q->thread, NULL);
	CHECK(ran == before + 3, "%d of 3 blocks ran on the queue they were for", ran - before);
	objc_release(q);
}
// A step that another thread hands over as soon as the device's queue is marked, by the first pipeline of the process, goes
// to the lane like all that follow.
static atomic_int in_the_lane, on_the_queue;
static void a_step(a_queue* q)
{
	object* group = a_number(0);
	lane_group_notify((__bridge id) (void*) group, (__bridge dispatch_queue_t) (void*) q, ^{ ++*(on == q ? &on_the_queue : &in_the_lane); });
	objc_release(group);
}
static void the_first_step(void)
{
	serial = a_serial_queue();
	marked = a_step;
	void* mark = objc_autoreleasePoolPush();
	((dispatch_queue_t (*)(id, SEL)) methods[SERIAL].imp)(nil, NULL);
	objc_autoreleasePoolPop(mark);
	CHECK(!marked, "the device's queue is not marked");
	put(serial, NULL);
	pthread_create(&serial->thread, NULL, serial_thread, serial);
	pthread_join(serial->thread, NULL);
	for (int i = 0; i < 2000 && !in_the_lane && !on_the_queue; i++)
		usleep(2500);
	CHECK(in_the_lane == 1 && !on_the_queue, "a step that comes while the device's queue is being marked is done on the queue");
	objc_release(serial);
}
static void all_requests(void)
{
	freed = 0;
	serial = a_serial_queue();
	for (int n = 0; n < REQUESTS; n++) {  // before the queue starts: its order is then the same each time
		void* mark = objc_autoreleasePoolPush();
		ask(n);
		objc_autoreleasePoolPop(mark);
	}
	pthread_create(&serial->thread, NULL, serial_thread, serial);
	atomic_int* done = calloc(1, sizeof *done);
	for (int i = 0; i < 2000 && *done < ALL; i++) {
		usleep(2500);
		dispatch_async((__bridge dispatch_queue_t) (void*) serial, ^{ *done = freed; });
	}
	put(serial, NULL);
	pthread_join(serial->thread, NULL);
	CHECK(handled[pass] == ALL && freed == ALL, "%d of %d handlers were called, what %d hold is let go of", handled[pass], ALL, freed);
	free(done);
	objc_release(serial);
}

int main(void)
{
	IMP metals[4];
	for (int i = 0; i < 4; i++)
		metals[i] = methods[i].imp;
	another_queue();
	CHECK(!looks, "a process without pipelines has its queues looked at");
	all_requests();
	at_once();
	CHECK(most == 1, "Metal makes %d at once", most);
	CHECK(image_added, "libsimshim does not wait for Metal");
	if (image_added)
		image_added(NULL, 0);
	for (int i = 0; i < 4; i++)
		CHECK(methods[i].imp != metals[i], "%s is not replaced", methods[i].name);
	the_first_step();
	installed = true;
	elsewhere = dispatch_queue_create("elsewhere", DISPATCH_QUEUE_CONCURRENT);
	pass = 1;
	all_requests();
	at_once();
	another_queue();
	CHECK(most > 1, "no two pipelines are made at once");
	CHECK(most <= 8, "%d pipelines are made at once", most);
	CHECK(!memcmp(order[0], order[1], sizeof order[0]), "the handlers come in another order than Metal's");
	for (int i = 0; i < 400 && live > 2; i++)
		usleep(2500);
	CHECK(live == 2, "%d objects are left", live - 2);  // the queues of libsimshim's threads and of `elsewhere` stay
	printf("%d at once\nsimshim_pipelines_test: %s\n", most, bad ? "FAIL" : "PASS");
	return bad != 0;
}
