// x86Sim: truthful -respondsToSelector: for Metal's live classes, and -[MTLSimDevice supportsPlacementSparse].
//
// Apple's simulator runtime answers YES to -respondsToSelector: for a public Metal method whose implementation only
// raises (-doesNotRecognizeSelector:, Metal's abstract _MTL* methods) or always aborts (MTLReportFailure: "not supported
// in the simulator"), so an app that asks before it calls (a mesh path, an indirect command buffer, ray tracing, the
// iOS 26 stage barrier) still dies. simshim_respond.h lists those methods by the class whose own method is the stub.
// - Each class there gets its own -respondsToSelector: and +instancesRespondToSelector:. For a listed selector they
//   answer NO while the method the object's class runs is still that stub (its IMP as the class had it when this was
//   installed); for anything else, and once a real implementation is in (libsimshim's mesh, tile, barrier or ICB
//   work, put on the class or a subclass at any time), they answer as before. An entry is armed only when its class
//   has the method as its own and the IMP lies in the class's own image: one libsimshim already replaced is
//   implemented, never hidden.
// - Xcode's API validation and Metal's debug layer (MTL_DEBUG_LAYER=1), shader validation and the counters layer wrap
//   the device and every object in MetalTools' MTLToolsObject subclasses (MTLDebugRenderCommandEncoder, ...), which
//   forward each call to the object they wrap (-baseObject). They answer -respondsToSelector: by their own class
//   (MTLToolsDevice and MTLToolsCommandBuffer override it, but send only -newBufferWithIOSurface: and
//   one method for events to the wrapped object, the rest to MTLToolsObject), and they implement every
//   method, so they answered YES even where the wrapped object answers NO. MTLToolsObject gets a
//   -respondsToSelector: that, for a selector of the table its class has, asks the wrapped object.
// - In a user-installed app only (simshim_userapp.h): Metal's own and every other framework's questions in system
//   processes (backboardd, SpringBoard, the daemons) get the answers they always had, so they draw as before.
// - The answer is looked up in a small set of SEL pointers (simshim_respond.h): no lock, no allocation, nothing logged
//   on the way (Metal asks -respondsToSelector: on every present). A user app logs each hidden method once, the first
//   time it is asked; X86SIM_METAL_RESPOND=log also logs what was installed, in every process.
// - -[MTLSimDevice supportsPlacementSparse] (iOS 26.4) is missing from MTLSimDriver, so asking it was an unrecognized
//   selector. It is added answering NO in every process (add only). With Metal 4, simshim_mtl4.m replaces it with
//   what metalhostd's mtlvk offers (dev_sparse_offered: YES only where it offers sparse resources, which
//   simshim_mtl4.m then carries); with X86SIM_METAL4=0 the NO stands.
#include "simshim_respond.h"
#include "simshim_userapp.h"
#include <dlfcn.h>
#include <mach-o/dyld.h>
#include <objc/message.h>
#include <objc/runtime.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static bool resp_user, resp_log;
static struct shim_resp_set resp_set;   // every selector of the table: its entries
static int16_t resp_next[SHIM_RESP_N];
static IMP resp_stub[SHIM_RESP_N];      // the stub as installed; NULL: not armed (answers as before)
static uint16_t resp_mask[SHIM_RESP_N]; // the slots (classes below) whose class is the entry's class or a subclass
static uint8_t resp_said[SHIM_RESP_N];
static Class resp_cls[SHIM_RESP_CLASSES_MAX];
static unsigned resp_nslots;
typedef BOOL (*resp_fn)(id, SEL, SEL);
static resp_fn resp_orig[SHIM_RESP_CLASSES_MAX], resp_iorig[SHIM_RESP_CLASSES_MAX], resp_tools_orig;
static SEL resp_sel_base;
static bool resp_metal_done, resp_ready, resp_tools_done, resp_sparse_done;

// a user app: once per hidden method, the first time something asks
static void resp_say(int e, Class c)
{
	if (__atomic_load_n(&resp_said[e], __ATOMIC_RELAXED) || __atomic_exchange_n(&resp_said[e], 1, __ATOMIC_RELAXED))
		return;
	fprintf(stderr, "simshim: -[%s %s]: respondsToSelector: answers NO (-[%s %s] %s here)\n", class_getName(c),
		shim_resp_stubs[e].sel, shim_resp_stubs[e].cls, shim_resp_stubs[e].sel,
		shim_resp_stubs[e].kind == 'r' ? "only raises" : "always aborts");
}

// c runs one of the table's stubs for q, through the respondsToSelector: of slot i (c is that slot's class or below it)
static bool resp_hidden(unsigned i, Class c, SEL q)
{
	int e = shim_resp_set_find(&resp_set, q);
	IMP now = NULL;
	for (; e >= 0; e = resp_next[e]) {
		if (!resp_stub[e] || !(resp_mask[e] & (1u << i)))
			continue;
		if (!now)
			now = class_getMethodImplementation(c, q);
		if (now == resp_stub[e]) {
			resp_say(e, c);
			return true;
		}
	}
	return false;
}
static BOOL resp_inst(unsigned i, id self, SEL cmd, SEL q)
{
	return q && resp_hidden(i, object_getClass(self), q) ? NO : resp_orig[i](self, cmd, q);
}
static BOOL resp_class(unsigned i, id self, SEL cmd, SEL q)   // +instancesRespondToSelector: (self is the class)
{
	return q && resp_hidden(i, (Class) self, q) ? NO : resp_iorig[i](self, cmd, q);
}
#define RESP_SLOT(n)                                                                            \
	static BOOL resp_i##n(id s, SEL c, SEL q) { return resp_inst(n, s, c, q); }   \
	static BOOL resp_c##n(id s, SEL c, SEL q) { return resp_class(n, s, c, q); }
RESP_SLOT(0) RESP_SLOT(1) RESP_SLOT(2) RESP_SLOT(3) RESP_SLOT(4) RESP_SLOT(5) RESP_SLOT(6) RESP_SLOT(7)
RESP_SLOT(8) RESP_SLOT(9) RESP_SLOT(10) RESP_SLOT(11) RESP_SLOT(12) RESP_SLOT(13) RESP_SLOT(14) RESP_SLOT(15)
static const IMP resp_inst_imp[SHIM_RESP_CLASSES_MAX] = { (IMP) resp_i0, (IMP) resp_i1, (IMP) resp_i2, (IMP) resp_i3,
	(IMP) resp_i4, (IMP) resp_i5, (IMP) resp_i6, (IMP) resp_i7, (IMP) resp_i8, (IMP) resp_i9, (IMP) resp_i10,
	(IMP) resp_i11, (IMP) resp_i12, (IMP) resp_i13, (IMP) resp_i14, (IMP) resp_i15 };
static const IMP resp_class_imp[SHIM_RESP_CLASSES_MAX] = { (IMP) resp_c0, (IMP) resp_c1, (IMP) resp_c2, (IMP) resp_c3,
	(IMP) resp_c4, (IMP) resp_c5, (IMP) resp_c6, (IMP) resp_c7, (IMP) resp_c8, (IMP) resp_c9, (IMP) resp_c10,
	(IMP) resp_c11, (IMP) resp_c12, (IMP) resp_c13, (IMP) resp_c14, (IMP) resp_c15 };

// MetalTools' wrappers: a selector of the table the wrapper's class has is answered by the object it wraps
static BOOL resp_tools(id self, SEL cmd, SEL q)
{
	BOOL r = resp_tools_orig(self, cmd, q);
	if (!r || !q || shim_resp_set_find(&resp_set, q) < 0)
		return r;
	id base = ((id (*)(id, SEL)) objc_msgSend)(self, resp_sel_base);
	return base && base != self ? ((BOOL (*)(id, SEL, SEL)) objc_msgSend)(base, cmd, q) : r;
}

// the IMP lies in the image that defines the class (not libsimshim's, not an app's)
static bool resp_same_image(const void* imp, const void* cls)
{
	Dl_info a, b;
	return dladdr(imp, &a) && dladdr(cls, &b) && a.dli_fbase && a.dli_fbase == b.dli_fbase;
}

// the IMP `c` runs for `sel` (its own or inherited; NULL: none), read without running +initialize
static IMP resp_imp_of(Class c, SEL sel)
{
	Method m = class_getInstanceMethod(c, sel);
	return m ? method_getImplementation(m) : NULL;
}
// `c` gets `imp` for `sel`: added when it only inherits one, else its own replaced
static void resp_set_method(Class c, SEL sel, IMP imp, const char* types)
{
	if (!class_addMethod(c, sel, imp, types))
		method_setImplementation(class_getInstanceMethod(c, sel), imp);
}

static void resp_install_tools(void)
{
	Class t = objc_getClass("MTLToolsObject");
	resp_sel_base = sel_registerName("baseObject");
	SEL rs = sel_registerName("respondsToSelector:");
	if (!class_getInstanceMethod(t, resp_sel_base)) {
		fprintf(stderr, "simshim: MTLToolsObject has no -baseObject: Metal's validation layers answer respondsToSelector: by themselves\n");
		return;
	}
	// the original first: once the method is in another thread may call it
	resp_tools_orig = (resp_fn) resp_imp_of(t, rs);
	resp_set_method(t, rs, (IMP) resp_tools, "B24@0:8:16");
	if (resp_log)
		fprintf(stderr, "simshim: respondsToSelector: of MetalTools' wrappers asks the wrapped object for the %zu stubbed methods\n",
			SHIM_RESP_N);
}

static void resp_install_metal(void)
{
	unsigned armed = 0, missing = 0;
	for (size_t e = 0; e < SHIM_RESP_N; e++) {
		const struct shim_resp_stub* st = &shim_resp_stubs[e];
		SEL s = sel_registerName(st->sel);
		shim_resp_set_add(&resp_set, resp_next, s, (int) e);
		Class c = objc_getClass(st->cls);
		if (!c) {
			fprintf(stderr, "simshim: respondsToSelector: no class %s: -%s answers as before\n", st->cls, st->sel);
			missing++;
			continue;
		}
		unsigned i = 0;
		while (i < resp_nslots && resp_cls[i] != c)
			i++;
		if (i == resp_nslots) {
			if (resp_nslots == SHIM_RESP_CLASSES_MAX) {
				fprintf(stderr, "simshim: respondsToSelector: more than %d classes: -[%s %s] answers as before\n",
					SHIM_RESP_CLASSES_MAX, st->cls, st->sel);
				continue;
			}
			resp_cls[resp_nslots++] = c;
		}
		Method m = class_getInstanceMethod(c, s);
		Class sup = class_getSuperclass(c);
		IMP imp = m ? method_getImplementation(m) : NULL;
		if (!m || (sup && class_getInstanceMethod(sup, s) == m)) {
			fprintf(stderr, "simshim: respondsToSelector: -[%s %s] is not the class's own: it answers as before\n", st->cls, st->sel);
			missing++;
		} else if (!resp_same_image((const void*) imp, (const void*) c)) {
			if (resp_log)
				fprintf(stderr, "simshim: respondsToSelector: -[%s %s] is implemented here: YES\n", st->cls, st->sel);
		} else {
			resp_stub[e] = imp;
			armed++;
		}
	}
	for (size_t e = 0; e < SHIM_RESP_N; e++) {
		Class c = objc_getClass(shim_resp_stubs[e].cls);
		for (unsigned i = 0; c && i < resp_nslots; i++)
			for (Class k = resp_cls[i]; k; k = class_getSuperclass(k))
				if (k == c) {
					resp_mask[e] |= (uint16_t) (1u << i);
					break;
				}
	}
	// the originals of every class first (one class of the table may inherit from another), then the methods
	SEL rs = sel_registerName("respondsToSelector:"), irs = sel_registerName("instancesRespondToSelector:");
	for (unsigned i = 0; i < resp_nslots; i++) {
		resp_orig[i] = (resp_fn) resp_imp_of(resp_cls[i], rs);
		resp_iorig[i] = (resp_fn) resp_imp_of(object_getClass((id) resp_cls[i]), irs);
	}
	for (unsigned i = 0; i < resp_nslots; i++) {
		resp_set_method(resp_cls[i], rs, resp_inst_imp[i], "B24@0:8:16");
		resp_set_method(object_getClass((id) resp_cls[i]), irs, resp_class_imp[i], "B24@0:8:16");
	}
	__atomic_store_n(&resp_ready, true, __ATOMIC_RELEASE);
	if (resp_log || missing)
		fprintf(stderr, "simshim: respondsToSelector: %u of %zu stubbed Metal methods answer NO on %u classes (%u not as written for)\n",
			armed, SHIM_RESP_N, resp_nslots, missing);
}

static BOOL resp_no(id self, SEL sel)
{
	(void) self, (void) sel;
	return NO;
}
// add only: a runtime whose MTLSimDevice answers it keeps its own
static void put(Class c, const char* sel, IMP imp, const char* types)
{
	class_addMethod(c, sel_registerName(sel), imp, types);
}

static void resp_added(const struct mach_header* mh, intptr_t slide)
{
	(void) mh, (void) slide;
	if (!__atomic_load_n(&resp_sparse_done, __ATOMIC_ACQUIRE)) {
		Class dev = objc_getClass("MTLSimDevice");
		if (dev && !__atomic_exchange_n(&resp_sparse_done, true, __ATOMIC_ACQ_REL))
			put(dev, "supportsPlacementSparse", (IMP) resp_no, "B16@0:8");
	}
	if (!resp_user)
		return;
	if (!__atomic_load_n(&resp_metal_done, __ATOMIC_ACQUIRE) && objc_getClass("MTLSimDevice") &&
		objc_getClass("MTLSerializerRenderCommandEncoder") && !__atomic_exchange_n(&resp_metal_done, true, __ATOMIC_ACQ_REL))
		resp_install_metal();
	// MetalTools is loaded only with a validation layer, before or after MTLSimDriver
	if (__atomic_load_n(&resp_ready, __ATOMIC_ACQUIRE) && !__atomic_load_n(&resp_tools_done, __ATOMIC_ACQUIRE) &&
		objc_getClass("MTLToolsObject") && !__atomic_exchange_n(&resp_tools_done, true, __ATOMIC_ACQ_REL))
		resp_install_tools();
}

__attribute__((constructor)) static void shim_respond_setup(void)
{
	const char* e = getenv("X86SIM_METAL_RESPOND");
	resp_log = e && strcmp(e, "log") == 0;
	char exe[1024];
	uint32_t n = sizeof exe;
	const char* data = getenv("SIMULATOR_SHARED_RESOURCES_DIRECTORY");
	if (!data || !*data)
		data = getenv("IPHONE_SHARED_RESOURCES_DIRECTORY");
	resp_user = _NSGetExecutablePath(exe, &n) == 0 && shim_user_app(exe, data);
	if (resp_log && !resp_user)
		fprintf(stderr, "simshim: respondsToSelector: not a user app: Metal's answers are left as they are\n");
	_dyld_register_func_for_add_image(resp_added);
}

// whether this process installs the truthful answers: a user app only (simshim.c shim_hooks_report)
__attribute__((visibility("hidden"))) bool shim_respond_on(void)
{
	return resp_user;
}

// after each dlopen (simshim.c shim_metal_dlopen): MTLSimDriver's classes, and MetalTools', are registered by then
__attribute__((visibility("hidden"))) void shim_respond_load(void)
{
	resp_added(NULL, 0);
}
