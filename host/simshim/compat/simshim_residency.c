// x86Sim: Metal residency sets (MTLResidencySet, Metal 3.2; Metal 4 requires them) for simulator clients. On by default;
// X86SIM_METAL_RESIDENCY=0 turns them off, =log also prints each set, commit and command buffer.
//
// The iOS 27.3 simulator runtime has the API but not the objects (tests/metal/native/mtl4.md):
// MTLSimDevice inherits -[_MTLDevice newResidencySetWithDescriptor:error:], whose -allocResidencySet answers nil, so
// every client gets nil (and no error); -[MTLSimCommandQueue addResidencySet:] and the other queue calls are empty;
// -[MTLSimCommandBuffer useResidencySet(s):] and -[_MTLCommandEncoder useResidencySet(s):] raise
// doesNotRecognizeSelector. A Metal 3.2 app (or a device build that makes a set and uses it) gets nil or crashes.
//
// A client's device makes a residency set that lives in the client: the allocations added since
// the last commit (what allAllocations / containsAllocation / allocationCount answer) and those of the last commit
// (what the GPU may reach). Residency itself is always there: every buffer and texture lives in mtlvk's Vulkan memory
// from creation to release, so requestResidency / endResidency have nothing to do. What a set does carry is reach:
// shaders may read and write its allocations through GPU addresses and resource IDs with no command naming them, which
// mtlvk must know to order the work and to refresh any buffer it keeps a copy of (VKMTL_C_CS_USE, VKMTL_C_TOUCH). So:
// - an encoder's useResidencySet(s): becomes useResources / useHeaps on that encoder for the set's committed
//   allocations (a blit encoder names everything it touches: nothing to add);
// - the sets of a command buffer (useResidencySet(s):) and of its queue (addResidencySet(s):, at commit) become one
//   compute encoder appended at commit that only calls useResources / useHeaps. mtlvk takes what a command buffer
//   reaches for the whole command buffer (its copies are refreshed around all of it), so the position is free.
// metalhostd turns those into VKMTL_C_CS_USE commands and, for heaps, VKMTL_C_TOUCH of the heap's resources: no new
// wire operation. tests/metal/native/suite/cases/modern_residency.py replays exactly that against mtlvk.
//
// On by default (Metal 4 has no other way to declare reach). System frameworks (RealityKit, MPSGraph, ComputeGraph,
// WeatherMaps, Contacts' monogram poster, SetupAssistantSupportUI, WatchFacesWallpaperSupport, SeymourUI,
// WorkflowEditor, ImmersiveMediaSupport) ask for residency sets; with X86SIM_METAL_RESIDENCY=0 they get nil and take
// their other path, as on Apple's simulator.
#include "simshim_real.h"
#include <mach-o/dyld.h>
#include <objc/message.h>
#include <objc/runtime.h>
#include <pthread.h>
#include <stdbool.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define MSG(ret, ...) ((ret (*)(__VA_ARGS__)) objc_msgSend)
#define SEL_(s) sel_registerName(s)

enum { USAGE_READ = 1, USAGE_WRITE = 2, TEXUSAGE_SHADER_WRITE = 2, STAGES_VF = 1 | 2 };

static bool rs_log;
static Class rs_class;
static Protocol *p_resource, *p_texture, *p_heap;

// ---------------------------------------------------------------------------------------------------------------------
// The set

typedef struct {
	id* v;
	size_t n, cap;
} idvec;

typedef struct {
	pthread_mutex_t mu;
	id device, label;
	idvec staged, committed;  // retained
} rs_state;

static rs_state* rs_st(id self) { return (rs_state*) object_getIndexedIvars(self); }

static void vec_clear(idvec* a)
{
	for (size_t i = 0; i < a->n; i++) MSG(void, id, SEL)(a->v[i], SEL_("release"));
	a->n = 0;
}
static ssize_t vec_find(const idvec* a, id o)
{
	for (size_t i = 0; i < a->n; i++)
		if (a->v[i] == o) return (ssize_t) i;
	return -1;
}
static void vec_add(idvec* a, id o)
{
	if (!o || vec_find(a, o) >= 0) return;
	if (a->n == a->cap) {
		size_t cap = a->cap ? a->cap * 2 : 16;
		id* v = realloc(a->v, cap * sizeof(id));
		if (!v) abort();
		a->v = v, a->cap = cap;
	}
	a->v[a->n++] = MSG(id, id, SEL)(o, SEL_("retain"));
}
static void vec_remove(idvec* a, id o)
{
	ssize_t i = vec_find(a, o);
	if (i < 0) return;
	MSG(void, id, SEL)(a->v[i], SEL_("release"));
	memmove(&a->v[i], &a->v[i + 1], (a->n - (size_t) i - 1) * sizeof(id));
	a->n--;
}

static id rs_device(id self, SEL s) { (void) s; return rs_st(self)->device; }
static id rs_label(id self, SEL s) { (void) s; return rs_st(self)->label; }
static void rs_set_label(id self, SEL s, id l)
{
	(void) s;
	rs_state* st = rs_st(self);
	id c = l ? MSG(id, id, SEL)(l, SEL_("copy")) : nil;
	pthread_mutex_lock(&st->mu);
	id old = st->label;
	st->label = c;
	pthread_mutex_unlock(&st->mu);
	if (old) MSG(void, id, SEL)(old, SEL_("release"));
}
static void rs_nop(id self, SEL s) { (void) self; (void) s; }
static void rs_add(id self, SEL s, id a)
{
	(void) s;
	rs_state* st = rs_st(self);
	pthread_mutex_lock(&st->mu);
	vec_add(&st->staged, a);
	pthread_mutex_unlock(&st->mu);
}
static void rs_add_n(id self, SEL s, const id* a, unsigned long n)
{
	(void) s;
	rs_state* st = rs_st(self);
	pthread_mutex_lock(&st->mu);
	for (unsigned long i = 0; a && i < n; i++) vec_add(&st->staged, a[i]);
	pthread_mutex_unlock(&st->mu);
}
static void rs_remove(id self, SEL s, id a)
{
	(void) s;
	rs_state* st = rs_st(self);
	pthread_mutex_lock(&st->mu);
	vec_remove(&st->staged, a);
	pthread_mutex_unlock(&st->mu);
}
static void rs_remove_n(id self, SEL s, const id* a, unsigned long n)
{
	(void) s;
	rs_state* st = rs_st(self);
	pthread_mutex_lock(&st->mu);
	for (unsigned long i = 0; a && i < n; i++) vec_remove(&st->staged, a[i]);
	pthread_mutex_unlock(&st->mu);
}
static void rs_remove_all(id self, SEL s)
{
	(void) s;
	rs_state* st = rs_st(self);
	pthread_mutex_lock(&st->mu);
	vec_clear(&st->staged);
	pthread_mutex_unlock(&st->mu);
}
static bool rs_contains(id self, SEL s, id a)
{
	(void) s;
	rs_state* st = rs_st(self);
	pthread_mutex_lock(&st->mu);
	bool r = vec_find(&st->staged, a) >= 0;
	pthread_mutex_unlock(&st->mu);
	return r;
}
static unsigned long rs_count(id self, SEL s)
{
	(void) s;
	rs_state* st = rs_st(self);
	pthread_mutex_lock(&st->mu);
	unsigned long r = st->staged.n;
	pthread_mutex_unlock(&st->mu);
	return r;
}
// a new autoreleased NSArray of `n` objects
static id ns_array(const id* v, size_t n)
{
	return MSG(id, id, SEL, const id*, unsigned long)((id) objc_getClass("NSArray"), SEL_("arrayWithObjects:count:"), v, n);
}
static id rs_all(id self, SEL s)
{
	(void) s;
	rs_state* st = rs_st(self);
	pthread_mutex_lock(&st->mu);
	id r = ns_array(st->staged.v, st->staged.n);
	pthread_mutex_unlock(&st->mu);
	return r;
}
static void rs_commit(id self, SEL s)
{
	(void) s;
	rs_state* st = rs_st(self);
	pthread_mutex_lock(&st->mu);
	vec_clear(&st->committed);
	for (size_t i = 0; i < st->staged.n; i++) vec_add(&st->committed, st->staged.v[i]);
	pthread_mutex_unlock(&st->mu);
	if (rs_log) fprintf(stderr, "simshim: residency set %p commit: %zu allocations\n", (void*) self, st->committed.n);
}
static unsigned long rs_allocated_size(id self, SEL s)
{
	(void) s;
	rs_state* st = rs_st(self);
	unsigned long r = 0;
	pthread_mutex_lock(&st->mu);
	for (size_t i = 0; i < st->committed.n; i++) r += MSG(unsigned long, id, SEL)(st->committed.v[i], SEL_("allocatedSize"));
	pthread_mutex_unlock(&st->mu);
	return r;
}
static void rs_dealloc(id self, SEL s)
{
	rs_state* st = rs_st(self);
	vec_clear(&st->staged);
	vec_clear(&st->committed);
	free(st->staged.v);
	free(st->committed.v);
	if (st->label) MSG(void, id, SEL)(st->label, SEL_("release"));
	if (st->device) MSG(void, id, SEL)(st->device, SEL_("release"));
	pthread_mutex_destroy(&st->mu);
	struct objc_super sup = { self, class_getSuperclass(rs_class) };
	((void (*)(struct objc_super*, SEL)) objc_msgSendSuper)(&sup, s);
}

// The committed allocations of `set` (one of ours), retained, appended to `out` (no duplicates).
static void rs_committed_into(id set, idvec* out)
{
	if (!set || object_getClass(set) != rs_class) return;
	rs_state* st = rs_st(set);
	pthread_mutex_lock(&st->mu);
	for (size_t i = 0; i < st->committed.n; i++) vec_add(out, st->committed.v[i]);
	pthread_mutex_unlock(&st->mu);
}

// -[MTLSimDevice newResidencySetWithDescriptor:error:] (MTLSimDevice inherits _MTLDevice's, which makes nothing)
static id dev_new_rs(id self, SEL s, id desc, id* error)
{
	(void) s;
	id o = class_createInstance(rs_class, sizeof(rs_state));
	o = MSG(id, id, SEL)(o, SEL_("init"));
	if (!o) return nil;
	rs_state* st = rs_st(o);
	pthread_mutex_init(&st->mu, NULL);
	st->device = MSG(id, id, SEL)(self, SEL_("retain"));
	id l = desc ? MSG(id, id, SEL)(desc, SEL_("label")) : nil;
	st->label = l ? MSG(id, id, SEL)(l, SEL_("copy")) : nil;
	unsigned long cap = desc ? MSG(unsigned long, id, SEL)(desc, SEL_("initialCapacity")) : 0;
	if (cap > 0 && cap < (1u << 20)) {
		st->staged.v = malloc(cap * sizeof(id));
		st->staged.cap = st->staged.v ? cap : 0;
	}
	if (error) *error = nil;
	if (rs_log) fprintf(stderr, "simshim: residency set %p (initial capacity %lu)\n", (void*) o, cap);
	return o;
}

// ---------------------------------------------------------------------------------------------------------------------
// Queues and command buffers: the sets they hold (an associated NSMutableArray)

static char k_sets, k_applied;
// guards every queue's and command buffer's list (taken before a set's own lock, never after it)
static pthread_mutex_t sets_mu = PTHREAD_MUTEX_INITIALIZER;

static id sets_of(id owner, bool make)
{
	id a = objc_getAssociatedObject(owner, &k_sets);
	if (!a && make) {
		a = MSG(id, id, SEL)((id) objc_getClass("NSMutableArray"), SEL_("array"));
		objc_setAssociatedObject(owner, &k_sets, a, OBJC_ASSOCIATION_RETAIN);
	}
	return a;
}
static void sets_add(id owner, const id* sets, unsigned long n)
{
	pthread_mutex_lock(&sets_mu);
	id a = sets_of(owner, true);
	for (unsigned long i = 0; sets && i < n; i++)
		if (sets[i] && !MSG(bool, id, SEL, id)(a, SEL_("containsObject:"), sets[i])) MSG(void, id, SEL, id)(a, SEL_("addObject:"), sets[i]);
	pthread_mutex_unlock(&sets_mu);
}
static void sets_remove(id owner, const id* sets, unsigned long n)
{
	pthread_mutex_lock(&sets_mu);
	id a = sets_of(owner, false);
	for (unsigned long i = 0; a && sets && i < n; i++) MSG(void, id, SEL, id)(a, SEL_("removeObject:"), sets[i]);
	pthread_mutex_unlock(&sets_mu);
}
// the committed allocations of every set `owner` holds, into `out`
static void sets_committed(id owner, idvec* out)
{
	if (!owner) return;
	pthread_mutex_lock(&sets_mu);
	id a = sets_of(owner, false);
	unsigned long n = a ? MSG(unsigned long, id, SEL)(a, SEL_("count")) : 0;
	for (unsigned long i = 0; i < n; i++) rs_committed_into(MSG(id, id, SEL, unsigned long)(a, SEL_("objectAtIndex:"), i), out);
	pthread_mutex_unlock(&sets_mu);
}

static void q_add1(id self, SEL s, id set) { (void) s; sets_add(self, &set, 1); }
static void q_add_n(id self, SEL s, const id* sets, unsigned long n) { (void) s; sets_add(self, sets, n); }
static void q_remove1(id self, SEL s, id set) { (void) s; sets_remove(self, &set, 1); }
static void q_remove_n(id self, SEL s, const id* sets, unsigned long n) { (void) s; sets_remove(self, sets, n); }

static bool conforms(id o, Protocol* p) { return MSG(bool, id, SEL, Protocol*)(o, SEL_("conformsToProtocol:"), p); }

// What an encoder declares for `allocs`: heaps; textures read (and written when the texture allows shader writes);
// every other resource (buffers, and anything else a set may hold, such as an acceleration structure: metalhostd and
// mtlvk refuse what they don't carry, loudly) read and written. `render`: the encoder takes stages
// (MTLRenderStageVertex | MTLRenderStageFragment).
static void declare(id enc, const idvec* allocs, bool render)
{
	idvec rw = { 0 }, ro = { 0 }, heaps = { 0 };
	for (size_t i = 0; i < allocs->n; i++) {
		id a = allocs->v[i];
		if (conforms(a, p_heap)) vec_add(&heaps, a);
		else if (conforms(a, p_texture)) vec_add((MSG(unsigned long, id, SEL)(a, SEL_("usage")) & TEXUSAGE_SHADER_WRITE) ? &rw : &ro, a);
		else if (conforms(a, p_resource)) vec_add(&rw, a);
		else fprintf(stderr, "simshim: residency set allocation %p (%s) is no Metal resource or heap: not declared\n",
				(void*) a, class_getName(object_getClass(a)));
	}
	if (render) {
		if (rw.n) MSG(void, id, SEL, const id*, unsigned long, unsigned long, unsigned long)(enc, SEL_("useResources:count:usage:stages:"), rw.v, rw.n, USAGE_READ | USAGE_WRITE, STAGES_VF);
		if (ro.n) MSG(void, id, SEL, const id*, unsigned long, unsigned long, unsigned long)(enc, SEL_("useResources:count:usage:stages:"), ro.v, ro.n, USAGE_READ, STAGES_VF);
		if (heaps.n) MSG(void, id, SEL, const id*, unsigned long, unsigned long)(enc, SEL_("useHeaps:count:stages:"), heaps.v, heaps.n, STAGES_VF);
	} else {
		if (rw.n) MSG(void, id, SEL, const id*, unsigned long, unsigned long)(enc, SEL_("useResources:count:usage:"), rw.v, rw.n, USAGE_READ | USAGE_WRITE);
		if (ro.n) MSG(void, id, SEL, const id*, unsigned long, unsigned long)(enc, SEL_("useResources:count:usage:"), ro.v, ro.n, USAGE_READ);
		if (heaps.n) MSG(void, id, SEL, const id*, unsigned long)(enc, SEL_("useHeaps:count:"), heaps.v, heaps.n);
	}
	vec_clear(&rw), vec_clear(&ro), vec_clear(&heaps);
	free(rw.v), free(ro.v), free(heaps.v);
}

// -[_MTLCommandEncoder useResidencySet(s):]: declared on this encoder at once when it is a render or compute encoder;
// any other (parallel render, blit, ...) hands the sets to its command buffer, declared at commit
static void enc_use(id self, const id* sets, unsigned long n)
{
	bool render = MSG(bool, id, SEL, SEL)(self, SEL_("respondsToSelector:"), SEL_("useResources:count:usage:stages:"));
	bool compute = !render && MSG(bool, id, SEL, SEL)(self, SEL_("respondsToSelector:"), SEL_("useResources:count:usage:"));
	if (!render && !compute) {
		id cb = MSG(bool, id, SEL, SEL)(self, SEL_("respondsToSelector:"), SEL_("commandBuffer")) ? MSG(id, id, SEL)(self, SEL_("commandBuffer")) : nil;
		if (!cb) {
			fprintf(stderr, "simshim: useResidencySet on %s: no command buffer to declare the set on\n", class_getName(object_getClass(self)));
			abort();
		}
		sets_add(cb, sets, n);
		return;
	}
	idvec all = { 0 };
	for (unsigned long i = 0; sets && i < n; i++) rs_committed_into(sets[i], &all);
	if (all.n) declare(self, &all, render);
	vec_clear(&all);
	free(all.v);
}
static void enc_use1(id self, SEL s, id set) { (void) s; enc_use(self, &set, 1); }
static void enc_use_n(id self, SEL s, const id* sets, unsigned long n) { (void) s; enc_use(self, sets, n); }

static void cb_use1(id self, SEL s, id set) { (void) s; sets_add(self, &set, 1); }
static void cb_use_n(id self, SEL s, const id* sets, unsigned long n) { (void) s; sets_add(self, sets, n); }

// Before a command buffer goes: its sets' and its queue's sets' committed allocations, declared by one compute encoder.
static void cb_apply(id cb)
{
	if (objc_getAssociatedObject(cb, &k_applied)) return;
	objc_setAssociatedObject(cb, &k_applied, (id) (uintptr_t) 1, OBJC_ASSOCIATION_ASSIGN);  // a marker, never sent a message
	idvec all = { 0 };
	sets_committed(MSG(id, id, SEL)(cb, SEL_("commandQueue")), &all);
	sets_committed(cb, &all);
	if (all.n) {
		id enc = MSG(id, id, SEL)(cb, SEL_("computeCommandEncoder"));
		if (!enc) {
			// the allocations would not be declared: say so rather than let a shader read stale memory unnoticed
			fprintf(stderr, "simshim: residency sets of command buffer %p: no compute encoder for %zu allocations\n", (void*) cb, all.n);
			abort();
		}
		declare(enc, &all, false);
		MSG(void, id, SEL)(enc, SEL_("endEncoding"));
		if (rs_log) fprintf(stderr, "simshim: command buffer %p: %zu residency-set allocations declared\n", (void*) cb, all.n);
	}
	vec_clear(&all);
	free(all.v);
}
static IMP cb_commit_orig, cb_commit_wait_orig;
static void cb_commit(id self, SEL s) { cb_apply(self); ((void (*)(id, SEL)) cb_commit_orig)(self, s); }
static void cb_commit_wait(id self, SEL s) { cb_apply(self); ((void (*)(id, SEL)) cb_commit_wait_orig)(self, s); }

// ---------------------------------------------------------------------------------------------------------------------
// Installation (when MTLSimDriver is loaded)

// `cls`'s own implementation of `sel` becomes `imp` (added when it only inherits one); the one it had, or NULL.
static IMP put(Class cls, const char* sel, IMP imp, const char* types)
{
	SEL s = SEL_(sel);
	Method m = class_getInstanceMethod(cls, s);
	IMP before = m ? method_getImplementation(m) : NULL;
	if (!class_addMethod(cls, s, imp, m ? method_getTypeEncoding(m) : types)) method_setImplementation(class_getInstanceMethod(cls, s), imp);
	return before;
}

static Class make_set_class(void)
{
	Class c = objc_allocateClassPair(objc_getClass("NSObject"), "X86SimResidencySet", 0);
	if (!c) return objc_getClass("X86SimResidencySet");
	class_addMethod(c, SEL_("device"), (IMP) rs_device, "@16@0:8");
	class_addMethod(c, SEL_("label"), (IMP) rs_label, "@16@0:8");
	class_addMethod(c, SEL_("setLabel:"), (IMP) rs_set_label, "v24@0:8@16");
	class_addMethod(c, SEL_("allocatedSize"), (IMP) rs_allocated_size, "Q16@0:8");
	class_addMethod(c, SEL_("requestResidency"), (IMP) rs_nop, "v16@0:8");
	class_addMethod(c, SEL_("endResidency"), (IMP) rs_nop, "v16@0:8");
	class_addMethod(c, SEL_("addAllocation:"), (IMP) rs_add, "v24@0:8@16");
	class_addMethod(c, SEL_("addAllocations:count:"), (IMP) rs_add_n, "v32@0:8^@16Q24");
	class_addMethod(c, SEL_("removeAllocation:"), (IMP) rs_remove, "v24@0:8@16");
	class_addMethod(c, SEL_("removeAllocations:count:"), (IMP) rs_remove_n, "v32@0:8^@16Q24");
	class_addMethod(c, SEL_("removeAllAllocations"), (IMP) rs_remove_all, "v16@0:8");
	class_addMethod(c, SEL_("containsAllocation:"), (IMP) rs_contains, "B24@0:8@16");
	class_addMethod(c, SEL_("allAllocations"), (IMP) rs_all, "@16@0:8");
	class_addMethod(c, SEL_("allocationCount"), (IMP) rs_count, "Q16@0:8");
	class_addMethod(c, SEL_("commit"), (IMP) rs_commit, "v16@0:8");
	class_addMethod(c, SEL_("dealloc"), (IMP) rs_dealloc, "v16@0:8");
	Protocol* p = objc_getProtocol("MTLResidencySet");
	if (p) class_addProtocol(c, p);
	objc_registerClassPair(c);
	return c;
}

// For every image dyld adds, and again by shim_residency_load after each dlopen (simshim.c): dyld calls a dlopen's
// add-image callbacks before its classes are registered, and Metal dlopens MTLSimDriver when the first device is made.
static bool rs_on, rs_done;
static void rs_added(const struct mach_header* mh, intptr_t slide)
{
	(void) mh; (void) slide;
	Class dev = objc_getClass("MTLSimDevice"), q = objc_getClass("MTLSimCommandQueue"), cb = objc_getClass("MTLSimCommandBuffer"),
	      enc = objc_getClass("_MTLCommandEncoder");
	if (!dev || !q || !cb || !enc) return;
	if (__atomic_exchange_n(&rs_done, true, __ATOMIC_ACQ_REL)) return;
	p_resource = objc_getProtocol("MTLResource"), p_texture = objc_getProtocol("MTLTexture"), p_heap = objc_getProtocol("MTLHeap");
	if (!p_resource || !p_texture || !p_heap) {
		fprintf(stderr, "simshim: residency sets: Metal protocols missing (%p %p %p): left off\n", (void*) p_resource, (void*) p_texture, (void*) p_heap);
		return;
	}
	rs_class = make_set_class();
	// the originals first: once a hook is visible another thread may call it
	cb_commit_orig = class_getMethodImplementation(cb, SEL_("commit"));
	cb_commit_wait_orig = class_getMethodImplementation(cb, SEL_("commitAndWaitUntilSubmitted"));
	put(cb, "commit", (IMP) cb_commit, "v16@0:8");
	if (class_getInstanceMethod(cb, SEL_("commitAndWaitUntilSubmitted"))) put(cb, "commitAndWaitUntilSubmitted", (IMP) cb_commit_wait, "v16@0:8");
	put(cb, "useResidencySet:", (IMP) cb_use1, "v24@0:8@16");
	put(cb, "useResidencySets:count:", (IMP) cb_use_n, "v32@0:8^@16Q24");
	put(q, "addResidencySet:", (IMP) q_add1, "v24@0:8@16");
	put(q, "addResidencySets:count:", (IMP) q_add_n, "v32@0:8^@16Q24");
	put(q, "removeResidencySet:", (IMP) q_remove1, "v24@0:8@16");
	put(q, "removeResidencySets:count:", (IMP) q_remove_n, "v32@0:8^@16Q24");
	put(enc, "useResidencySet:", (IMP) enc_use1, "v24@0:8@16");
	put(enc, "useResidencySets:count:", (IMP) enc_use_n, "v32@0:8^@16Q24");
	put(dev, "newResidencySetWithDescriptor:error:", (IMP) dev_new_rs, "@32@0:8@16^@24");
	if (rs_log) fprintf(stderr, "simshim: residency sets on (%s)\n", class_getName(rs_class));
}

__attribute__((constructor)) static void shim_residency_setup(void)
{
	const char* e = getenv("X86SIM_METAL_RESIDENCY");
	if (e && strcmp(e, "0") == 0) return;
	rs_log = e && strcmp(e, "log") == 0;
	rs_on = true;
	_dyld_register_func_for_add_image(rs_added);
}

// after each dlopen (simshim.c shim_metal_dlopen): MTLSimDriver's classes are registered by then
__attribute__((visibility("hidden"))) void shim_residency_load(void)
{
	if (rs_on && !__atomic_load_n(&rs_done, __ATOMIC_ACQUIRE)) rs_added(NULL, 0);
}
