// What simfb.c needs of Apple's libraries, for present_test.c on a Linux host: just enough of CoreFoundation, dispatch, the
// block and Objective-C runtimes and IOSurface, and a clock of its own. Put in front of simfb.c with -include; the headers it
// names are empty.
#define _GNU_SOURCE
#include <assert.h>
#include <errno.h>
#include <poll.h>
#include <pthread.h>
#include <stdatomic.h>
#include <stdbool.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/mman.h>
#include <time.h>
#include <ucontext.h>
#include <unistd.h>

// --- time and threads: the render server, the GPU, the viewers and simfb's queues are tasks in one thread of the host. One runs
// until it has to wait; when all of them wait, the clock goes on to the first that is due. So every run is the same, however
// busy the host is, and a second of it takes a few milliseconds. (What two threads do at the very same time isn't covered.)

#define NEVER UINT64_MAX
static uint64_t host_now = 1000000000000;
static uint64_t mach_absolute_time(void) { return host_now += 100; }   // no two are the same
static struct host_task { ucontext_t at; void (*run)(void*); void* arg; uint64_t (*due)(void*); void* on; bool over; } host_tasks[32];
static unsigned host_ntasks = 1, host_current;   // the first is main
// Until `due` names a time that has come (0: now, NEVER: something else has to happen first). The others run.
static void host_wait(uint64_t (*due)(void*), void* on) {
	unsigned me = host_current;
	host_tasks[me].due = due, host_tasks[me].on = on;
	for (;;) {
		uint64_t first = NEVER;
		for (unsigned i = 1; i <= host_ntasks; i++) {
			struct host_task* t = &host_tasks[(me + i) % host_ntasks];
			uint64_t at = t->over ? NEVER : t->due ? t->due(t->on) : 0;
			if (at <= host_now) {
				host_current = (unsigned)(t - host_tasks);
				if (host_current != me) swapcontext(&host_tasks[me].at, &t->at);
				return;
			}
			if (at < first) first = at;
		}
		if (first > 1000000000000 + 120000000000) { printf("  WRONG: it stands still\n"); fflush(stdout); _exit(1); }
		host_now = first;
	}
}
static void host_begin(void) {
	struct host_task* me = &host_tasks[host_current];
	me->run(me->arg);
	me->over = true;
	host_wait(NULL, NULL);
}
static struct host_task* host_start(void (*run)(void*), void* arg) {
	assert(host_ntasks < 32);
	struct host_task* t = &host_tasks[host_ntasks++];
	*t = (struct host_task) { .run = run, .arg = arg };
	getcontext(&t->at);
	t->at.uc_stack.ss_sp = malloc(1 << 18), t->at.uc_stack.ss_size = 1 << 18;
	makecontext(&t->at, host_begin, 0);
	return t;
}
static uint64_t host_at(void* t) { return *(uint64_t*)t; }
static uint64_t host_end(void* t) { return ((struct host_task*)t)->over ? 0 : NEVER; }
static bool host_readable(int fd) { struct pollfd p = { fd, POLLIN, 0 }; return poll(&p, 1, 0) > 0; }   // or closed at its other end

static int host_time(struct timespec* ts) { uint64_t t = mach_absolute_time(); *ts = (struct timespec) { (time_t)(t / 1000000000), (long)(t % 1000000000) }; return 0; }
static uint64_t host_try_lock(void* m) { return pthread_mutex_trylock(m) ? NEVER : 0; }
static int host_lock(pthread_mutex_t* m) { if (host_try_lock(m)) host_wait(host_try_lock, m); return 0; }
static unsigned host_signals;   // of all conditions: who waits looks again
struct host_waiter { unsigned seen; uint64_t until; };
static uint64_t host_signalled(void* arg) { struct host_waiter* w = arg; return w->seen != host_signals ? 0 : w->until; }
static int host_cond_timedwait(pthread_mutex_t* m, const struct timespec* until) {
	struct host_waiter w = { host_signals, (uint64_t)until->tv_sec * 1000000000 + (uint64_t)until->tv_nsec };
	pthread_mutex_unlock(m);
	host_wait(host_signalled, &w);
	int r = w.seen == host_signals ? ETIMEDOUT : 0;
	host_lock(m);
	return r;
}
#define clock_gettime(clock, ts) host_time(ts)
#define pthread_mutex_lock(m) host_lock(m)
#define pthread_cond_timedwait(c, m, until) host_cond_timedwait(m, until)
#define pthread_cond_broadcast(c) ((void)(c), (void)host_signals++)

typedef struct { uint32_t numer, denom; } mach_timebase_info_data_t;
static int mach_timebase_info(mach_timebase_info_data_t* tb) { *tb = (mach_timebase_info_data_t) { 1, 1 }; return 0; }

// --- blocks: the compiler calls these

struct host_block {
	void* isa;
	int flags, refs;
	void (*invoke)(void*, ...);
	struct { unsigned long reserved, size; void (*copy)(void*, const void*); void (*dispose)(void*); }* d;
};
enum { BLOCK_ON_HEAP = 1 << 24, BLOCK_HAS_COPY = 1 << 25, BLOCK_GLOBAL = 1 << 28 };
__asm(".comm _NSConcreteStackBlock,256,16\n.comm _NSConcreteGlobalBlock,256,16");   // (in C, clang 23 crashes on them)
void* _Block_copy(const void* arg) {
	struct host_block* b = (struct host_block*)arg;
	if (b->flags & BLOCK_GLOBAL) return b;
	if (b->flags & BLOCK_ON_HEAP) { __atomic_add_fetch(&b->refs, 1, __ATOMIC_SEQ_CST); return b; }
	struct host_block* c = malloc(b->d->size);
	memcpy(c, b, b->d->size);
	c->flags |= BLOCK_ON_HEAP;
	c->refs = 1;
	if (c->flags & BLOCK_HAS_COPY) c->d->copy(c, b);
	return c;
}
void _Block_release(const void* arg) {
	struct host_block* b = (struct host_block*)arg;
	if (!(b->flags & BLOCK_ON_HEAP) || __atomic_sub_fetch(&b->refs, 1, __ATOMIC_SEQ_CST)) return;
	if (b->flags & BLOCK_HAS_COPY) b->d->dispose(b);
	free(b);
}
void _Block_object_assign(void* to, const void* from, int kind) { assert(kind == 7); *(void**)to = _Block_copy(from); }   // a block
void _Block_object_dispose(const void* o, int kind) { assert(kind == 7); _Block_release(o); }
#define Block_copy(b) ((__typeof__(b))_Block_copy((const void*)(b)))
#define Block_release(b) _Block_release((const void*)(b))

// --- dispatch: a queue is a task that runs what is due, the oldest first

typedef void (^dispatch_block_t)(void);
typedef long dispatch_once_t;
typedef uint64_t dispatch_time_t;   // mach_absolute_time's clock
typedef struct dispatch_source_s* dispatch_source_t;
typedef struct dispatch_queue_s {
	struct host_item { struct host_item* next; uint64_t at; dispatch_block_t run; }* items;   // by time
	struct dispatch_source_s* sources;
}* dispatch_queue_t;
struct dispatch_source_s {
	struct dispatch_source_s* next;
	dispatch_queue_t q;
	int fd;   // -1: a timer
	uint64_t at, every;
	dispatch_block_t event, cancelled;
	bool on, cancel;
};
enum { DISPATCH_SOURCE_TYPE_TIMER, DISPATCH_SOURCE_TYPE_READ, QOS_CLASS_USER_INTERACTIVE };
#define DISPATCH_QUEUE_SERIAL NULL
#define DISPATCH_TIME_NOW 0ull
#define NSEC_PER_SEC 1000000000ull
#define NSEC_PER_MSEC 1000000ull

static uint64_t host_source_due(struct dispatch_source_s* s) { return s->cancel ? 0 : !s->on ? NEVER : s->fd < 0 ? s->at : host_readable(s->fd) ? 0 : NEVER; }
static uint64_t host_queue_due(void* arg) {
	dispatch_queue_t q = arg;
	uint64_t first = q->items ? q->items->at : NEVER;
	for (struct dispatch_source_s* s = q->sources; s; s = s->next) if (host_source_due(s) < first) first = host_source_due(s);
	return first;
}
static void host_queue(void* arg) {
	dispatch_queue_t q = arg;
	for (;;) {
		host_wait(host_queue_due, q);
		struct dispatch_source_s** p = &q->sources;
		while (*p && host_source_due(*p) > host_now) p = &(*p)->next;
		struct dispatch_source_s* s = *p;
		struct host_item* i = q->items;
		dispatch_block_t run = NULL;
		if (s && s->cancel) {
			run = s->cancelled, *p = s->next;
			if (s->event) Block_release(s->event);
			free(s);
		} else if (i && i->at <= host_now && !(s && s->fd < 0)) {
			run = i->run, q->items = i->next;
			free(i);
		} else if (s) run = Block_copy(s->event), s->at = host_now + s->every;
		if (run) run(), Block_release(run);
	}
}
static dispatch_queue_t dispatch_queue_create(const char* name, void* kind) {
	(void)name, (void)kind;
	dispatch_queue_t q = calloc(1, sizeof(*q));
	host_start(host_queue, q);
	return q;
}
static void dispatch_once(dispatch_once_t* once, dispatch_block_t run) { if (!*once) run(), *once = 1; }
static void dispatch_after(dispatch_time_t at, dispatch_queue_t q, dispatch_block_t run) {
	struct host_item* i = malloc(sizeof(*i));
	*i = (struct host_item) { NULL, at, Block_copy(run) };
	struct host_item** p = &q->items;
	while (*p && (*p)->at <= at) p = &(*p)->next;
	i->next = *p, *p = i;
}
static void dispatch_async(dispatch_queue_t q, dispatch_block_t run) { dispatch_after(mach_absolute_time(), q, run); }
static dispatch_time_t dispatch_time(dispatch_time_t from, int64_t ns) { return (from ? from : mach_absolute_time()) + (uint64_t)ns; }
static dispatch_queue_t dispatch_get_global_queue(long kind, unsigned long flags) {
	(void)kind, (void)flags;
	static dispatch_once_t once;
	static dispatch_queue_t q;
	dispatch_once(&once, ^{ q = dispatch_queue_create("global", NULL); });
	return q;
}
static dispatch_source_t dispatch_source_create(int type, uintptr_t fd, unsigned long mask, dispatch_queue_t q) {
	(void)mask;
	dispatch_source_t s = calloc(1, sizeof(*s));
	s->q = q, s->fd = type == DISPATCH_SOURCE_TYPE_READ ? (int)fd : -1;
	s->next = q->sources, q->sources = s;
	return s;
}
static void dispatch_source_set_event_handler(dispatch_source_t s, dispatch_block_t run) { s->event = Block_copy(run); }
static void dispatch_source_set_cancel_handler(dispatch_source_t s, dispatch_block_t run) { s->cancelled = Block_copy(run); }
static void dispatch_source_set_timer(dispatch_source_t s, dispatch_time_t at, uint64_t every, uint64_t leeway) { (void)leeway; s->at = at, s->every = every; }
static void dispatch_resume(dispatch_source_t s) { s->on = true; }
static void dispatch_source_cancel(dispatch_source_t s) { s->cancel = true; }
static void dispatch_release(dispatch_source_t s) { (void)s; }   // simfb releases what it has cancelled: freed there

// --- CoreFoundation: an object is its class's number, its count and what follows

typedef const void* CFTypeRef;
typedef const void *CFAllocatorRef, *CFStringRef, *CFArrayRef, *CFDictionaryRef, *CFNumberRef, *CFErrorRef, *CFURLRef, *CFPropertyListRef;
typedef void *CFMutableArrayRef, *CFReadStreamRef;
typedef long CFIndex;
typedef unsigned long CFTypeID, CFHashCode;
typedef unsigned char Boolean, UInt8;
struct host_cf { uintptr_t type; _Atomic uint64_t refs; };
typedef struct host_data { struct host_cf cf; CFIndex n; UInt8 bytes[256]; }* CFMutableDataRef;
typedef const struct host_data* CFDataRef;
static struct { CFIndex version; const char* name; void (*init)(CFTypeRef); void* copy; void (*finalize)(CFTypeRef); } const* host_classes[8];
static CFTypeID host_nclasses = 1;
CFTypeID host_register(const void* c) __asm("_CFRuntimeRegisterClass");   // (its argument's type is simfb.c's own)
CFTypeID host_register(const void* c) { host_classes[host_nclasses] = c; return host_nclasses++; }
CFTypeRef _CFRuntimeCreateInstance(CFAllocatorRef a, CFTypeID type, CFIndex more, unsigned char* category) {
	(void)a, (void)category;
	struct host_cf* o = calloc(1, sizeof(*o) + (size_t)more);
	o->type = type, o->refs = 1;
	return o;
}
static CFTypeRef CFRetain(CFTypeRef o) { atomic_fetch_add(&((struct host_cf*)o)->refs, 1); return o; }
static void CFRelease(CFTypeRef o) {
	struct host_cf* c = (struct host_cf*)o;
	uint64_t was = atomic_fetch_sub(&c->refs, 1);
	assert(was);
	if (was > 1) return;
	if (c->type && host_classes[c->type]->finalize) host_classes[c->type]->finalize(o);
	free(c);
}
static CFMutableDataRef CFDataCreateMutable(CFAllocatorRef a, CFIndex most) { (void)most; return (CFMutableDataRef)_CFRuntimeCreateInstance(a, 0, sizeof(struct host_data), NULL); }
static CFMutableDataRef CFDataCreateMutableCopy(CFAllocatorRef a, CFIndex most, CFDataRef d) {
	CFMutableDataRef c = CFDataCreateMutable(a, most);
	c->n = d->n;
	memcpy(c->bytes, d->bytes, sizeof(c->bytes));
	return c;
}
static void CFDataAppendBytes(CFMutableDataRef d, const UInt8* b, CFIndex n) { assert(d->n + n <= (CFIndex)sizeof(d->bytes)); memcpy(d->bytes + d->n, b, (size_t)n); d->n += n; }
static const UInt8* CFDataGetBytePtr(CFDataRef d) { return d->bytes; }
static UInt8* CFDataGetMutableBytePtr(CFMutableDataRef d) { return d->bytes; }
static CFIndex CFDataGetLength(CFDataRef d) { return d->n; }
#define CFSTR(s) ((CFStringRef)(s))
// for displays from a capabilities.plist: no test has one
#define HOST_NEVER(type, name, ...) static type name(__VA_ARGS__) { fprintf(stderr, #name " has no stand-in\n"); abort(); }
#define HOST_NO_TYPE(name) static CFTypeID name(void) { return 99; }
HOST_NO_TYPE(CFArrayGetTypeID) HOST_NO_TYPE(CFDictionaryGetTypeID) HOST_NO_TYPE(CFNumberGetTypeID) HOST_NO_TYPE(CFStringGetTypeID)
HOST_NEVER(CFTypeID, CFGetTypeID, CFTypeRef o) HOST_NEVER(bool, CFEqual, CFTypeRef a, CFTypeRef b)
HOST_NEVER(void*, CFArrayCreate, CFAllocatorRef a, ...) HOST_NEVER(void*, CFArrayCreateMutable, CFAllocatorRef a, ...)
HOST_NEVER(CFIndex, CFArrayGetCount, CFArrayRef o) HOST_NEVER(void*, CFArrayGetValueAtIndex, CFArrayRef o, CFIndex i)
HOST_NEVER(void, CFArrayAppendValue, CFMutableArrayRef o, CFTypeRef v) HOST_NEVER(void*, CFDictionaryGetValue, CFDictionaryRef o, CFTypeRef k)
HOST_NEVER(bool, CFNumberGetValue, CFNumberRef o, ...) HOST_NEVER(bool, CFStringGetCString, CFStringRef o, ...)
HOST_NEVER(void*, CFStringCreateCopy, CFAllocatorRef a, ...) HOST_NEVER(void*, CFStringCreateWithCString, CFAllocatorRef a, ...)
HOST_NEVER(void*, CFStringCreateWithFormat, CFAllocatorRef a, ...) HOST_NEVER(void*, CFURLCreateFromFileSystemRepresentation, CFAllocatorRef a, ...)
HOST_NEVER(void*, CFReadStreamCreateWithFile, CFAllocatorRef a, ...) HOST_NEVER(bool, CFReadStreamOpen, CFReadStreamRef o)
HOST_NEVER(void, CFReadStreamClose, CFReadStreamRef o) HOST_NEVER(void*, CFPropertyListCreateWithStream, CFAllocatorRef a, ...)
enum { kCFStringEncodingUTF8, kCFNumberLongType, kCFPropertyListImmutable };
static const int kCFTypeArrayCallBacks;
typedef struct { double width, height; } CGSize;
typedef struct { double x, y; CGSize size; } CGRect;
static const CGSize CGSizeZero;
static CGSize CGSizeMake(double w, double h) { return (CGSize) { w, h }; }

// --- IOSurface: shared memory, and the GPU work on it that has not finished. As the real one, a Lock waits for that work,
// however long it takes, unless it is told not to.

typedef struct host_surface { struct host_cf cf; uint32_t id, w, h; int fd; uint32_t* px; int work; uint64_t since; }* IOSurfaceRef;
enum { kIOSurfaceLockReadOnly = 1, kIOSurfaceLockAvoidSync = 2 };
static uint64_t host_youngest_ns = UINT64_MAX;   // how old the work was, at least, that a Lock did not wait for
static struct host_surface* host_surfaces[8];
static uint32_t host_nsurfaces;
static IOSurfaceRef host_surface(uint32_t w, uint32_t h) {
	IOSurfaceRef s = (IOSurfaceRef)_CFRuntimeCreateInstance(NULL, 0, sizeof(*s), NULL);
	s->id = ++host_nsurfaces, s->w = w, s->h = h, s->fd = memfd_create("surface", 0);
	assert(s->fd >= 0 && ftruncate(s->fd, w * h * 4) == 0);
	s->px = mmap(NULL, w * h * 4, PROT_READ | PROT_WRITE, MAP_SHARED, s->fd, 0);
	assert(s->px != MAP_FAILED);
	return host_surfaces[s->id - 1] = s;
}
static uint64_t host_worked(void* s) { return ((IOSurfaceRef)s)->work ? NEVER : 0; }
static int IOSurfaceLock(IOSurfaceRef s, uint32_t options, uint32_t* seed) {
	(void)seed;
	while (s->work && !(options & kIOSurfaceLockAvoidSync)) host_wait(host_worked, s);
	if (s->work && mach_absolute_time() - s->since < host_youngest_ns) host_youngest_ns = mach_absolute_time() - s->since;
	return 0;
}
static int IOSurfaceUnlock(IOSurfaceRef s, uint32_t options, uint32_t* seed) { (void)s, (void)options, (void)seed; return 0; }
static void* IOSurfaceGetBaseAddress(IOSurfaceRef s) { return s->px; }
static size_t IOSurfaceGetAllocSize(IOSurfaceRef s) { return (size_t)s->w * s->h * 4; }
static size_t IOSurfaceGetBytesPerRow(IOSurfaceRef s) { return s->w * 4; }
static size_t IOSurfaceGetWidth(IOSurfaceRef s) { return s->w; }
static size_t IOSurfaceGetHeight(IOSurfaceRef s) { return s->h; }
static uint32_t IOSurfaceGetID(IOSurfaceRef s) { return s->id; }
// the Darling system call that finds the file behind a surface's memory
int host_memfd(int nr, void* base, uint64_t len, uint64_t* off, uint32_t* shared) __asm("_syscall");
int host_memfd(int nr, void* base, uint64_t len, uint64_t* off, uint32_t* shared) {
	(void)nr, (void)len;
	for (uint32_t i = 0; i < host_nsurfaces; i++)
		if (host_surfaces[i]->px == base) return *off = 0, *shared = 1, dup(host_surfaces[i]->fd);
	return -1;
}

// --- Objective-C: one class, a Metal command buffer whose methods simfb replaces. A render pass answers for its attachments,
// their texture and its surface as well.

typedef struct objc_class { const char* name; }* Class;
typedef struct objc_object { Class isa; IOSurfaceRef target; void (^done[4])(struct objc_object*); int ndone; CFTypeRef noted; }* id;
typedef const char* SEL;
typedef void (*IMP)(void);
typedef struct host_method { const char* name; IMP imp; }* Method;
#define nil NULL
#define Nil NULL
#define OBJC_ASSOCIATION_RETAIN 0
static struct objc_class host_command_buffer = { "MTLSimCommandBuffer" }, host_pass = { "pass" };
static void host_commit(id cb, SEL sel) {
	(void)sel;
	if (!cb->target->work++) cb->target->since = mach_absolute_time();
}
static id host_encoder(id cb, SEL sel, id pass) { (void)sel; cb->target = pass->target; return cb; }
static struct host_method host_methods[] = { { "commit", (IMP)host_commit }, { "renderCommandEncoderWithDescriptor:", (IMP)host_encoder } };
static Class objc_getClass(const char* name) { return strcmp(name, host_command_buffer.name) ? NULL : &host_command_buffer; }
static Class object_getClass(id o) { return o->isa; }
static SEL sel_registerName(const char* name) { return name; }
static Method class_getInstanceMethod(Class c, SEL sel) {
	for (size_t i = 0; c == &host_command_buffer && i < sizeof(host_methods) / sizeof(host_methods[0]); i++)
		if (!strcmp(host_methods[i].name, sel)) return &host_methods[i];
	return NULL;
}
static IMP method_getImplementation(Method m) { return m->imp; }
static const char* method_getTypeEncoding(Method m) { (void)m; return ""; }
static IMP method_setImplementation(Method m, IMP imp) { IMP was = m->imp; m->imp = imp; return was; }
static bool class_addMethod(Class c, SEL sel, IMP imp, const char* types) { (void)types; class_getInstanceMethod(c, sel)->imp = imp; return true; }
static bool class_respondsToSelector(Class c, SEL sel) {
	return c == &host_pass && (!strcmp(sel, "colorAttachments") || !strcmp(sel, "texture") || !strcmp(sel, "iosurface"));
}
static id objc_msgSend(id o, SEL sel, void* arg) {
	if (!strcmp(sel, "addCompletedHandler:")) { assert(o->ndone < 4); o->done[o->ndone++] = _Block_copy(arg); return NULL; }
	if (!strcmp(sel, "objectAtIndexedSubscript:")) return arg ? NULL : o;
	if (!strcmp(sel, "iosurface")) return (id)o->target;
	return o;
}
static CFTypeRef objc_getAssociatedObject(id o, const void* key) { (void)key; return o->noted; }
static void objc_setAssociatedObject(id o, const void* key, id value, int how) { (void)key, (void)how; o->noted = CFRetain(value); }

static id host_new_command_buffer(void) { id cb = calloc(1, sizeof(*cb)); cb->isa = &host_command_buffer; return cb; }
// the GPU is done with a command buffer: its handlers run, as MTLSimDriver runs them
static void host_finish(id cb) {
	cb->target->work--;
	for (int i = 0; i < cb->ndone; i++) cb->done[i](cb), _Block_release((void*)cb->done[i]);
	if (cb->noted) CFRelease(cb->noted);
	free(cb);
}
