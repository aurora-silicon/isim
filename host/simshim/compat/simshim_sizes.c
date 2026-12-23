// x86Sim: how much memory an app's Metal objects take, in the client. Apple's simulator client answers 0 for
// -[MTLSimResource allocatedSize] of every buffer and texture, for a heap's and for -[MTLSimDevice
// currentAllocatedSize] (measured, tests/metal/coverage: residency/set_object, buffer/storage_modes), so an app that
// streams textures by what is allocated never sees its budget fill, and a residency set's allocatedSize adds up to 0.
//
// What is answered here is what the object takes on the host: a buffer's length in whole pages; a texture's levels,
// slices and samples in the format MTLSimDriver keeps it in (-decompressedPixelFormat: ASTC and PVRTC are decoded), in
// whole pages; a heap's size. A memoryless texture takes nothing, and neither does a sparse one (its tiles are its
// heap's). The device's total is the live buffers, textures and heaps, each piece of memory once: nothing for a
// texture view, a texture over a buffer, or a resource of a heap.
//
// The same objects' purgeable state (setPurgeableState:) is answered here too, see below.
//
// User apps only (simshim_userapp.h): Apple's own client processes keep the client's answers.
#include "simshim_real.h"
#include "simshim_userapp.h"
#include <CoreFoundation/CoreFoundation.h>
#include <dlfcn.h>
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

enum { PAGE = 4096, FORMAT_COMPRESSED = 0x400, STORAGE_MEMORYLESS = 3, TYPE_CUBE = 5, TYPE_CUBE_ARRAY = 6 };

static bool sz_on, sz_done;
static SEL s_length, s_size, s_width, s_height, s_depth, s_array, s_mips, s_samples, s_type, s_format, s_kept, s_storage,
	s_sparse, s_heap, s_parent, s_buffer;

static unsigned long ul(id o, SEL s) { return MSG(unsigned long, id, SEL)(o, s); }
static unsigned long pages(unsigned long n) { return (n + PAGE - 1) & ~(unsigned long) (PAGE - 1); }

// Metal's own pixel format table (as metalhostd's vk_format_block reads it: vk_pf_info). The answer comes back through
// a pointer to the caller's space, so there is room for more fields than are read.
typedef struct {
	const char* name;
	uint32_t flags, pad;
	uint64_t q10, bytes, block_w, block_h, block_d;
	uint64_t more[16];
} pf_info;
static pf_info (*format_info)(id, unsigned long);

static unsigned long texture_size(id t)
{
	if (!format_info || ul(t, s_storage) == STORAGE_MEMORYLESS || MSG(bool, id, SEL)(t, s_sparse)) return 0;
	pf_info f = format_info(nil, ul(t, class_respondsToSelector(object_getClass(t), s_kept) ? s_kept : s_format));
	unsigned long bw = f.flags & FORMAT_COMPRESSED ? f.block_w : 1, bh = f.flags & FORMAT_COMPRESSED ? f.block_h : 1;
	if (!f.bytes || !bw || !bh) return 0;
	unsigned long w = ul(t, s_width), h = ul(t, s_height), d = ul(t, s_depth), mips = ul(t, s_mips), n = 0;
	for (unsigned long l = 0; l < mips && l < 32; l++) {
		unsigned long lw = w >> l, lh = h >> l, ld = d >> l;
		n += (((lw ? lw : 1) + bw - 1) / bw) * (((lh ? lh : 1) + bh - 1) / bh) * (ld ? ld : 1);
	}
	unsigned long type = ul(t, s_type), samples = ul(t, s_samples), layers = ul(t, s_array);
	if (type == TYPE_CUBE || type == TYPE_CUBE_ARRAY) layers *= 6;
	return pages(n * f.bytes * (samples ? samples : 1) * (layers ? layers : 1));
}

static unsigned long buffer_allocated(id self, SEL s) { (void) s; return pages(ul(self, s_length)); }
static unsigned long texture_allocated(id self, SEL s) { (void) s; return texture_size(self); }
static unsigned long heap_allocated(id self, SEL s) { (void) s; return ul(self, s_size); }

// ---------------------------------------------------------------------------------------------------------------------
// The device's total: the live objects, summed when asked. A buffer or texture enters once the initializer of its base
// class returned (it counts once its own fields are there), a heap once its own did, and each leaves before its own
// dealloc, all under the lock, so the sum never meets a freed one. The lock is recursive: a getter's autoreleased answer
// may be the last reference to something. Every buffer's and texture's dealloc takes it, so nothing is asked of
// metalhostd under it: a heap's size, which is (-size is a message to it), is read once, as the heap is made.
static pthread_mutex_t sz_lock;
static CFMutableDictionaryRef sz_live;  // object (unretained) -> a heap's size, 0 for a buffer or texture

static void live_add(id o, unsigned long size)
{
	pthread_mutex_lock(&sz_lock);
	CFDictionarySetValue(sz_live, (const void*) o, (const void*) size);
	pthread_mutex_unlock(&sz_lock);
}
static void live_remove(id o)
{
	pthread_mutex_lock(&sz_lock);
	CFDictionaryRemoveValue(sz_live, (const void*) o);
	pthread_mutex_unlock(&sz_lock);
}


static bool kind_of(id o, Class c)
{
	for (Class k = object_getClass(o); k; k = class_getSuperclass(k))
		if (k == c) return true;
	return false;
}

void shim_rows_before_message(void);   // simshim_rows.c
static Class c_buffer, c_texture, c_heap;
static unsigned long device_allocated(id self, SEL s)
{
	(void) self; (void) s;
	unsigned long total = 0;
	shim_rows_before_message();  // (gathered rows keep their texture, which the app may have released)
	pthread_mutex_lock(&sz_lock);
	CFIndex n = CFDictionaryGetCount(sz_live);
	const void** v = n ? malloc((size_t) n * sizeof *v) : NULL;
	if (v) CFDictionaryGetKeysAndValues(sz_live, v, NULL);
	for (CFIndex i = 0; v && i < n; i++) {
		const void* size = NULL;
		if (!CFDictionaryGetValueIfPresent(sz_live, v[i], &size)) continue;  // freed by an earlier one's getter
		id o = (id) v[i];
		if (kind_of(o, c_heap)) total += (unsigned long) size;
		else if (MSG(id, id, SEL)(o, s_heap)) continue;
		else if (kind_of(o, c_buffer)) total += buffer_allocated(o, s_length);
		else if (!MSG(id, id, SEL)(o, s_parent) && !MSG(id, id, SEL)(o, s_buffer)) total += texture_size(o);
	}
	free(v);
	pthread_mutex_unlock(&sz_lock);
	return total;
}

// ---------------------------------------------------------------------------------------------------------------------
// setPurgeableState: answers the state from before the call, and an app draws a texture's contents again when that is
// Empty. The client answers Empty for every texture, always: an app that asks for its cached texture back is told that
// it is lost, every time. Here the state is kept, by the rule an M3 Max follows (metal2vulkan's recordings
// heap-purgeable-states and resource-purgeable-states, all nine pairs of states):
// - an object starts NonVolatile, and KeepCurrent only asks;
// - Volatile leaves an Empty object Empty (its contents are gone already), every other state is taken as given;
// - a heap's resource is NonVolatile whatever is asked (only the whole heap can be purged), and so is a small buffer of
//   the device's. 4096 bytes is the one length measured: where the device begins to purge buffers is not known.
// A view and its texture, or a texture over a buffer and that buffer, are one piece of memory and have one state.
// Nothing is ever purged, which Metal allows: Volatile says that the system may, and after Empty the contents are
// undefined.
enum { KEEP_CURRENT = 1, NON_VOLATILE = 2, VOLATILE = 3, EMPTY = 4, SMALL_BUFFER = 4096 };
static ptrdiff_t resource_state, heap_state;  // where the client's own state is in the object

static unsigned long purgeable_next(unsigned long* state, unsigned long to)
{
	unsigned long was = __atomic_load_n(state, __ATOMIC_ACQUIRE), next;
	do next = to == KEEP_CURRENT || (to == VOLATILE && was == EMPTY) ? was : to;
	while (!__atomic_compare_exchange_n(state, &was, next, false, __ATOMIC_ACQ_REL, __ATOMIC_ACQUIRE));
	return was;
}
static unsigned long heap_purgeable(id self, SEL s, unsigned long to)
{
	(void) s;
	return purgeable_next((unsigned long*) ((char*) self + heap_state), to);
}
static unsigned long resource_purgeable(id self, SEL s, unsigned long to)
{
	(void) s;
	id o = self, up;
	while (kind_of(o, c_texture) && ((up = MSG(id, id, SEL)(o, s_parent)) || (up = MSG(id, id, SEL)(o, s_buffer)))) o = up;
	if (MSG(id, id, SEL)(o, s_heap) || (kind_of(o, c_buffer) && ul(o, s_length) <= SMALL_BUFFER)) return NON_VOLATILE;
	return purgeable_next((unsigned long*) ((char*) o + resource_state), to);
}

// ---------------------------------------------------------------------------------------------------------------------
// Installation (when MTLSimDriver is loaded)

typedef id (*resource_init_fn)(id, SEL, uint32_t, unsigned long, id, id);
static resource_init_fn resource_init_orig;
static id resource_init(id self, SEL s, uint32_t ref, unsigned long options, id device, id heap)
{
	id o = resource_init_orig(self, s, ref, options, device, heap);
	if (o && (kind_of(o, c_buffer) || kind_of(o, c_texture))) live_add(o, 0);
	return o;
}
typedef id (*heap_init_fn)(id, SEL, id, id, uint32_t);
static heap_init_fn heap_init_orig;
static id heap_init(id self, SEL s, id descriptor, id device, uint32_t ref)
{
	id o = heap_init_orig(self, s, descriptor, device, ref);
	if (o) live_add(o, ul(o, s_size));
	return o;
}

typedef void (*dealloc_fn)(id, SEL);
static dealloc_fn buffer_dealloc_orig, texture_dealloc_orig, heap_dealloc_orig;
static void buffer_dealloc(id self, SEL s) { live_remove(self); buffer_dealloc_orig(self, s); }
static void texture_dealloc(id self, SEL s) { live_remove(self); texture_dealloc_orig(self, s); }
static void heap_dealloc(id self, SEL s) { live_remove(self); heap_dealloc_orig(self, s); }

// `imp` for -[c sel], on c alone (a method c inherits gets an override)
static void put(Class c, const char* sel, IMP imp, const char* types)
{
	SEL s = sel_registerName(sel);
	if (!class_addMethod(c, s, imp, types)) method_setImplementation(class_getInstanceMethod(c, s), imp);
}
// c's own method `sel` of `types`, or NULL
static IMP own(Class c, const char* sel, const char* types)
{
	SEL s = sel_registerName(sel);
	Method m = class_getInstanceMethod(c, s), up = class_getInstanceMethod(class_getSuperclass(c), s);
	const char* t = m && m != up ? method_getTypeEncoding(m) : NULL;
	return t && !strcmp(t, types) ? method_getImplementation(m) : NULL;
}

// For every image dyld adds, and again by shim_sizes_load after each dlopen (simshim.c): dyld calls a dlopen's
// add-image callbacks before its classes are registered.
static void sz_added(const struct mach_header* mh, intptr_t slide)
{
	(void) mh; (void) slide;
	if (__atomic_load_n(&sz_done, __ATOMIC_ACQUIRE)) return;
	Class dev = objc_getClass("MTLSimDevice"), res = objc_getClass("MTLSimResource"), buf = objc_getClass("MTLSimBuffer"),
	      tex = objc_getClass("MTLSimTexture"), heap = objc_getClass("MTLSimHeap");
	if (!dev || !res || !buf || !tex || !heap) return;
	if (__atomic_exchange_n(&sz_done, true, __ATOMIC_ACQ_REL)) return;
	const char* dealloc = "v16@0:8";
	resource_init_orig = (resource_init_fn) own(res, "initWithResourceRef:options:device:heap:", "@44@0:8I16Q20@28@36");
	heap_init_orig = (heap_init_fn) own(heap, "initWithDescriptor:device:heapRef:", "@36@0:8@16@24I32");
	buffer_dealloc_orig = (dealloc_fn) own(buf, "dealloc", dealloc);
	texture_dealloc_orig = (dealloc_fn) own(tex, "dealloc", dealloc);
	heap_dealloc_orig = (dealloc_fn) own(heap, "dealloc", dealloc);
	format_info = (pf_info (*)(id, unsigned long)) dlsym(RTLD_DEFAULT, "MTLPixelFormatGetInfoForDevice");
	if (!resource_init_orig || !heap_init_orig || !buffer_dealloc_orig || !texture_dealloc_orig || !heap_dealloc_orig || !format_info) {
		fprintf(stderr, "simshim: allocated sizes: this runtime's client is not the one known (%d%d%d%d%d%d): left at 0\n",
			!!resource_init_orig, !!heap_init_orig, !!buffer_dealloc_orig, !!texture_dealloc_orig, !!heap_dealloc_orig, !!format_info);
		return;
	}
	s_length = sel_registerName("length"), s_size = sel_registerName("size"), s_width = sel_registerName("width"),
	s_height = sel_registerName("height"), s_depth = sel_registerName("depth"), s_array = sel_registerName("arrayLength"),
	s_mips = sel_registerName("mipmapLevelCount"), s_samples = sel_registerName("sampleCount"),
	s_type = sel_registerName("textureType"), s_format = sel_registerName("pixelFormat"),
	s_kept = sel_registerName("decompressedPixelFormat"), s_storage = sel_registerName("storageMode"),
	s_sparse = sel_registerName("isSparse"), s_heap = sel_registerName("heap"), s_parent = sel_registerName("parentTexture"),
	s_buffer = sel_registerName("buffer");
	c_buffer = buf, c_texture = tex, c_heap = heap;
	pthread_mutexattr_t a;
	pthread_mutexattr_init(&a);
	pthread_mutexattr_settype(&a, PTHREAD_MUTEX_RECURSIVE);
	pthread_mutex_init(&sz_lock, &a);
	pthread_mutexattr_destroy(&a);
	sz_live = CFDictionaryCreateMutable(NULL, 0, NULL, NULL);
	put(buf, "dealloc", (IMP) buffer_dealloc, dealloc);
	put(tex, "dealloc", (IMP) texture_dealloc, dealloc);
	put(heap, "dealloc", (IMP) heap_dealloc, dealloc);
	put(res, "initWithResourceRef:options:device:heap:", (IMP) resource_init, "@44@0:8I16Q20@28@36");
	put(heap, "initWithDescriptor:device:heapRef:", (IMP) heap_init, "@36@0:8@16@24I32");
	put(buf, "allocatedSize", (IMP) buffer_allocated, "Q16@0:8");
	put(tex, "allocatedSize", (IMP) texture_allocated, "Q16@0:8");
	put(heap, "allocatedSize", (IMP) heap_allocated, "Q16@0:8");
	put(dev, "currentAllocatedSize", (IMP) device_allocated, "Q16@0:8");

	Ivar rs = class_getInstanceVariable(res, "_purgeableState"), hs = class_getInstanceVariable(heap, "_purgeableState");
	const char *set = "setPurgeableState:", *types = "Q24@0:8Q16";
	if (!rs || !hs || strcmp(ivar_getTypeEncoding(rs), "Q") || strcmp(ivar_getTypeEncoding(hs), "Q") || !own(res, set, types) ||
	    !own(tex, set, types) || !own(heap, set, types)) {
		fprintf(stderr, "simshim: purgeable states: this runtime's client is not the one known: a texture's stays Empty\n");
		return;
	}
	resource_state = ivar_getOffset(rs), heap_state = ivar_getOffset(hs);
	put(res, "setPurgeableState:", (IMP) resource_purgeable, types);
	put(tex, "setPurgeableState:", (IMP) resource_purgeable, types);
	put(heap, "setPurgeableState:", (IMP) heap_purgeable, types);
}

__attribute__((constructor)) static void shim_sizes_setup(void)
{
	char exe[1024];
	uint32_t n = sizeof exe;
	const char* data = getenv("SIMULATOR_SHARED_RESOURCES_DIRECTORY");
	if (!data || !*data) data = getenv("IPHONE_SHARED_RESOURCES_DIRECTORY");
	sz_on = _NSGetExecutablePath(exe, &n) == 0 && shim_user_app(exe, data);
	if (sz_on) _dyld_register_func_for_add_image(sz_added);
}

// whether this process answers sizes: a user app only (simshim.c shim_hooks_report)
__attribute__((visibility("hidden"))) bool shim_sizes_on(void)
{
	return sz_on;
}

// after each dlopen (simshim.c shim_metal_dlopen): MTLSimDriver's classes are registered by then
__attribute__((visibility("hidden"))) void shim_sizes_load(void)
{
	if (sz_on && !__atomic_load_n(&sz_done, __ATOMIC_ACQUIRE)) sz_added(NULL, 0);
}
