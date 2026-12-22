// x86Sim: X86SIM_METAL_COVERAGE=<selector list>: which public Metal methods the objects a real app gets do not answer.
//
// The static check (tests/metal/coverage/apicov.py) reads the runtime's classes. This one asks the live objects of an
// app process: respondsToSelector: for every method of the list, on the device, the app's command queue, a command
// buffer and each kind of encoder made on it, a texture, buffer, heap, event, shared event, fence, sampler and
// depth-stencil state, the default library and its first function, the residency set and the Metal 4 objects where
// the device makes them, and (after the app's first present) the drawable.
// - When: once when the app makes its first command queue (-[MTLSimDevice newCommandQueueWithDescriptor:], which
//   every queue maker of Metal ends in: the device is made by then, and libsimshim's own methods are in, from
//   shim_metal_dlopen), and once after the app's first present (simshim_present.m's -present), from a utility queue.
// - The selector list is apicov.py --selectors: "<protocol> <selector> required|optional" a line, generated from the
//   SDK headers at run time (never committed). It must be a path the app process can read.
// - The dump goes to X86SIM_METAL_COVERAGE_OUT (a file, appended to), else next to the list as
//   apicov-live-<program>-<pid>.txt, else stderr. It is apicov's gap format, one line per method the object does not
//   answer: "<protocol> <selector> missing|optional <class>", after "# class <protocol> <class>" for each object and
//   "# none <protocol> <why>" for one it could not make. apicov.py --live <dump> compares it with the static check.
// Encoders are made on a scratch command buffer of the app's own queue and ended, never committed. Nothing that the
// static check finds aborting is called. Each object is made inside @try: a refusal is noted and the probe goes on.
#import <Metal/Metal.h>
#import <QuartzCore/CAMetalLayer.h>
#include <dispatch/dispatch.h>
#include <fcntl.h>
#include <libgen.h>
#include <mach-o/dyld.h>
#include <objc/message.h>
#include <objc/runtime.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>
#include "simshim_coverage.h"

#pragma clang diagnostic ignored "-Wunguarded-availability"
#pragma clang diagnostic ignored "-Wunguarded-availability-new"

#define CLS(n) ((Class)objc_getClass(#n))

bool shim_coverage_on;
static const char* cov_list;
static char cov_proto[128][64];   // the list's protocols
static size_t cov_nproto;
static struct cov_entry {
	unsigned proto;
	bool required;
	SEL sel;
	const char* name;
} *cov_entries;
static size_t cov_n;
static bool cov_hooked, cov_device_done, cov_present_done;
static id cov_queue;   // the app's first queue
static id (*cov_newq_orig)(id, SEL, id);

// One line of the list -> protocol, selector, required (false: not an entry)
static bool shim_cov_parse_line(const char* line, char* proto, size_t np, char* sel, size_t ns, bool* required)
{
	char p[128], s[512], k[32];
	if (line[0] == '#' || sscanf(line, "%127s %511s %31s", p, s, k) != 3)
		return false;
	if (strcmp(k, "required") != 0 && strcmp(k, "optional") != 0)
		return false;
	if (strlen(p) >= np || strlen(s) >= ns)
		return false;
	strcpy(proto, p);
	strcpy(sel, s);
	*required = strcmp(k, "required") == 0;
	return true;
}

static bool cov_read(const char* path)
{
	FILE* f = fopen(path, "r");
	if (!f)
		return false;
	char line[1024], p[64], s[512];
	bool req;
	size_t cap = 0;
	while (fgets(line, sizeof line, f)) {
		if (!shim_cov_parse_line(line, p, sizeof p, s, sizeof s, &req))
			continue;
		size_t i = 0;
		while (i < cov_nproto && strcmp(cov_proto[i], p) != 0)
			i++;
		if (i == cov_nproto) {
			if (cov_nproto == sizeof cov_proto / sizeof *cov_proto)
				continue;
			strcpy(cov_proto[cov_nproto++], p);
		}
		if (cov_n == cap) {
			cap = cap ? cap * 2 : 1024;
			struct cov_entry* e = realloc(cov_entries, cap * sizeof *e);
			if (!e)
				break;
			cov_entries = e;
		}
		cov_entries[cov_n++] = (struct cov_entry){ (unsigned)i, req, sel_registerName(s), strdup(s) };
	}
	fclose(f);
	return cov_n > 0;
}

// One object: its class, then each method of its protocol it does not answer
static void cov_object(FILE* m, const char* proto, id obj, const char* why)
{
	size_t p = 0;
	while (p < cov_nproto && strcmp(cov_proto[p], proto) != 0)
		p++;
	if (p == cov_nproto)
		return;   // not in the list
	if (!obj) {
		fprintf(m, "# none %s %s\n", proto, why ? why : "nil");
		return;
	}
	const char* cls = object_getClassName(obj);
	fprintf(m, "# class %s %s\n", proto, cls);
	for (size_t i = 0; i < cov_n; i++)
		if (cov_entries[i].proto == p && ![obj respondsToSelector:cov_entries[i].sel])
			fprintf(m, "%s %s %s %s\n", proto, cov_entries[i].name, cov_entries[i].required ? "missing" : "optional", cls);
}

#define COV_TRY(m, proto, expr)                                                                         \
	({                                                                                                  \
		id _o = nil;                                                                                    \
		@try {                                                                                          \
			_o = (expr);                                                                                \
		} @catch (id _e) {                                                                              \
			fprintf((m), "# none %s exception %s\n", (proto), object_getClassName(_e));               \
		}                                                                                               \
		_o;                                                                                             \
	})

static void cov_encoders(FILE* m, id<MTLDevice> dev, id<MTLCommandQueue> q, id<MTLTexture> rt)
{
	id<MTLCommandBuffer> cb = COV_TRY(m, "MTLCommandBuffer", [q commandBuffer]);
	cov_object(m, "MTLCommandBuffer", cb, NULL);
	if (!cb)
		return;
	MTLRenderPassDescriptor* pass = [CLS(MTLRenderPassDescriptor) renderPassDescriptor];
	pass.colorAttachments[0].texture = rt;
	pass.colorAttachments[0].loadAction = MTLLoadActionDontCare;
	pass.colorAttachments[0].storeAction = MTLStoreActionDontCare;
	id<MTLRenderCommandEncoder> re = rt ? COV_TRY(m, "MTLRenderCommandEncoder", [cb renderCommandEncoderWithDescriptor:pass]) : nil;
	cov_object(m, "MTLRenderCommandEncoder", re, rt ? NULL : "no render target");
	[re endEncoding];
	id<MTLComputeCommandEncoder> ce = COV_TRY(m, "MTLComputeCommandEncoder", [cb computeCommandEncoder]);
	cov_object(m, "MTLComputeCommandEncoder", ce, NULL);
	[ce endEncoding];
	id<MTLBlitCommandEncoder> be = COV_TRY(m, "MTLBlitCommandEncoder", [cb blitCommandEncoder]);
	cov_object(m, "MTLBlitCommandEncoder", be, NULL);
	[be endEncoding];
	id<MTLParallelRenderCommandEncoder> pe =
		rt ? COV_TRY(m, "MTLParallelRenderCommandEncoder", [cb parallelRenderCommandEncoderWithDescriptor:pass]) : nil;
	cov_object(m, "MTLParallelRenderCommandEncoder", pe, rt ? NULL : "no render target");
	[pe endEncoding];
	// only where the device says it ray traces: the encoder is Metal's software one
	if ([dev supportsRaytracing]) {
		id<MTLAccelerationStructureCommandEncoder> ae =
			COV_TRY(m, "MTLAccelerationStructureCommandEncoder", [cb accelerationStructureCommandEncoder]);
		cov_object(m, "MTLAccelerationStructureCommandEncoder", ae, NULL);
		[ae endEncoding];
	} else
		cov_object(m, "MTLAccelerationStructureCommandEncoder", nil, "supportsRaytracing NO");
	// never committed: released with this pool
}

static void cov_mtl4(FILE* m, id<MTLDevice> dev, id<MTLTexture> rt)
{
	if (![dev respondsToSelector:@selector(newMTL4CommandQueue)]) {
		cov_object(m, "MTL4CommandQueue", nil, "the device makes no MTL4CommandQueue");
		return;
	}
	id q4 = COV_TRY(m, "MTL4CommandQueue", [dev newMTL4CommandQueue]);
	cov_object(m, "MTL4CommandQueue", q4, NULL);
	id<MTL4CommandAllocator> alloc = COV_TRY(m, "MTL4CommandAllocator", [dev newCommandAllocator]);
	cov_object(m, "MTL4CommandAllocator", alloc, NULL);
	id<MTL4CommandBuffer> cb4 = COV_TRY(m, "MTL4CommandBuffer", [dev newCommandBuffer]);
	cov_object(m, "MTL4CommandBuffer", cb4, NULL);
	MTL4ArgumentTableDescriptor* td = [CLS(MTL4ArgumentTableDescriptor) new];
	td.maxBufferBindCount = 1;
	NSError* err = nil;
	id at = COV_TRY(m, "MTL4ArgumentTable", [dev newArgumentTableWithDescriptor:td error:&err]);
	cov_object(m, "MTL4ArgumentTable", at, NULL);
	err = nil;
	id comp = COV_TRY(m, "MTL4Compiler", [dev newCompilerWithDescriptor:[CLS(MTL4CompilerDescriptor) new] error:&err]);
	cov_object(m, "MTL4Compiler", comp, NULL);
	if (!cb4 || !alloc)
		return;
	@try {
		[cb4 beginCommandBufferWithAllocator:alloc];
		id<MTL4ComputeCommandEncoder> ce = COV_TRY(m, "MTL4ComputeCommandEncoder", [cb4 computeCommandEncoder]);
		cov_object(m, "MTL4ComputeCommandEncoder", ce, NULL);
		[ce endEncoding];
		MTL4RenderPassDescriptor* rp = [CLS(MTL4RenderPassDescriptor) new];
		rp.colorAttachments[0].texture = rt;
		rp.colorAttachments[0].loadAction = MTLLoadActionDontCare;
		rp.colorAttachments[0].storeAction = MTLStoreActionDontCare;
		id<MTL4RenderCommandEncoder> re = rt ? COV_TRY(m, "MTL4RenderCommandEncoder", [cb4 renderCommandEncoderWithDescriptor:rp]) : nil;
		cov_object(m, "MTL4RenderCommandEncoder", re, rt ? NULL : "no render target");
		[re endEncoding];
		[cb4 endCommandBuffer];
	} @catch (id e) {
		fprintf(m, "# MTL4 command buffer: exception %s\n", object_getClassName(e));
	}
}

static void cov_write(const char* text, size_t len)
{
	const char* out = getenv("X86SIM_METAL_COVERAGE_OUT");
	char path[1024];
	if (!out || !*out) {
		char dir[1024];
		snprintf(dir, sizeof dir, "%s", cov_list);
		snprintf(path, sizeof path, "%s/apicov-live-%s-%d.txt", dirname(dir), getprogname(), getpid());
		out = path;
	}
	int fd = open(out, O_WRONLY | O_CREAT | O_APPEND, 0644);
	if (fd < 0 || write(fd, text, len) != (ssize_t)len) {
		fprintf(stderr, "simshim coverage: cannot write %s: the dump follows\n", out);
		fwrite(text, 1, len, stderr);
	} else
		fprintf(stderr, "simshim coverage: wrote %s\n", out);
	if (fd >= 0)
		close(fd);
}

static void cov_probe(const char* when, id<MTLDevice> dev, id<MTLCommandQueue> q, id drawable)
{
	char* buf = NULL;
	size_t len = 0;
	FILE* m = open_memstream(&buf, &len);
	if (!m)
		return;
	@autoreleasepool {
		fprintf(m, "# x86Sim apicov live: %s pid %d, after the %s; device %s\n", getprogname(), getpid(), when,
			dev ? object_getClassName(dev) : "none");
		cov_object(m, "MTLDevice", dev, "no device");
		cov_object(m, "MTLCommandQueue", q, "no queue");
		if (drawable)
			cov_object(m, "CAMetalDrawable", drawable, NULL);
		if (dev) {
			MTLTextureDescriptor* td = [CLS(MTLTextureDescriptor) texture2DDescriptorWithPixelFormat:MTLPixelFormatBGRA8Unorm
				width:16 height:16 mipmapped:NO];
			td.usage = MTLTextureUsageRenderTarget | MTLTextureUsageShaderRead;
			td.storageMode = MTLStorageModePrivate;
			id<MTLTexture> tex = COV_TRY(m, "MTLTexture", [dev newTextureWithDescriptor:td]);
			cov_object(m, "MTLTexture", tex, NULL);
			cov_object(m, "MTLBuffer", COV_TRY(m, "MTLBuffer", [dev newBufferWithLength:256 options:MTLResourceStorageModeShared]), NULL);
			MTLHeapDescriptor* hd = [CLS(MTLHeapDescriptor) new];
			hd.size = 65536;
			hd.storageMode = MTLStorageModePrivate;
			cov_object(m, "MTLHeap", COV_TRY(m, "MTLHeap", [dev newHeapWithDescriptor:hd]), NULL);
			cov_object(m, "MTLEvent", COV_TRY(m, "MTLEvent", [dev newEvent]), NULL);
			cov_object(m, "MTLSharedEvent", COV_TRY(m, "MTLSharedEvent", [dev newSharedEvent]), NULL);
			cov_object(m, "MTLFence", COV_TRY(m, "MTLFence", [dev newFence]), NULL);
			cov_object(m, "MTLSamplerState",
				COV_TRY(m, "MTLSamplerState", [dev newSamplerStateWithDescriptor:[CLS(MTLSamplerDescriptor) new]]), NULL);
			cov_object(m, "MTLDepthStencilState",
				COV_TRY(m, "MTLDepthStencilState", [dev newDepthStencilStateWithDescriptor:[CLS(MTLDepthStencilDescriptor) new]]), NULL);
			id<MTLLibrary> lib = COV_TRY(m, "MTLLibrary", [dev newDefaultLibrary]);
			cov_object(m, "MTLLibrary", lib, "no default library in the app");
			NSString* fn = lib.functionNames.firstObject;
			cov_object(m, "MTLFunction", fn ? COV_TRY(m, "MTLFunction", [lib newFunctionWithName:fn]) : nil, "no function");
			if ([dev respondsToSelector:@selector(newResidencySetWithDescriptor:error:)]) {
				NSError* err = nil;
				cov_object(m, "MTLResidencySet", COV_TRY(m, "MTLResidencySet",
					[dev newResidencySetWithDescriptor:[CLS(MTLResidencySetDescriptor) new] error:&err]), "refused");
			} else
				cov_object(m, "MTLResidencySet", nil, "the device makes none");
			if (q)
				cov_encoders(m, dev, q, tex);
			cov_mtl4(m, dev, tex);
		}
	}
	fclose(m);
	cov_write(buf, len);
	free(buf);
}

// -[MTLSimDevice newCommandQueueWithDescriptor:]: the app's first queue
static id cov_newq(id self, SEL _cmd, id desc)
{
	id q = cov_newq_orig(self, _cmd, desc);
	if (q && !__atomic_exchange_n(&cov_device_done, true, __ATOMIC_ACQ_REL)) {
		cov_queue = q;
		cov_probe("device's first command queue", self, q, nil);
	}
	return q;
}

// From simshim_present.m's -present of a CAMetalDrawable: once, after the app's first present
void shim_coverage_present(id drawable)
{
	if (!drawable || __atomic_exchange_n(&cov_present_done, true, __ATOMIC_ACQ_REL))
		return;
	id d = drawable;
	dispatch_async(dispatch_get_global_queue(QOS_CLASS_UTILITY, 0), ^{
		id layer = [d respondsToSelector:@selector(layer)] ? [(id<CAMetalDrawable>)d layer] : nil;
		// (-device sent without naming CAMetalLayer: the watchOS SDK marks the class unavailable, and simshim builds for it)
		id<MTLDevice> dev = [layer respondsToSelector:@selector(device)] ? ((id<MTLDevice> (*)(id, SEL))objc_msgSend)(layer, @selector(device)) : nil;
		id<MTLCommandQueue> q = cov_queue && dev && [cov_queue device] == dev ? cov_queue : [dev newCommandQueue];
		cov_probe("app's first present", dev, q, d);
	});
}

// After each image (and after a dlopen returns: shim_metal_dlopen in simshim.c): MTLSimDriver's device
void shim_coverage_load(void)
{
	if (!shim_coverage_on || __atomic_load_n(&cov_hooked, __ATOMIC_ACQUIRE))
		return;
	Class d = objc_getClass("MTLSimDevice");
	Method m = d ? class_getInstanceMethod(d, @selector(newCommandQueueWithDescriptor:)) : NULL;
	if (!m || method_getTypeEncoding(m)[0] != '@')
		return;
	if (__atomic_exchange_n(&cov_hooked, true, __ATOMIC_ACQ_REL))
		return;
	// the original first: once the hook is visible another thread may call it
	cov_newq_orig = (id (*)(id, SEL, id))method_getImplementation(m);
	method_setImplementation(m, (IMP)cov_newq);
}

static void cov_added(const struct mach_header* mh, intptr_t slide)
{
	(void)mh;
	(void)slide;
	shim_coverage_load();
}

__attribute__((constructor)) static void shim_coverage_setup(void)
{
	cov_list = getenv("X86SIM_METAL_COVERAGE");
	if (!cov_list || !*cov_list)
		return;
	if (!cov_read(cov_list)) {
		fprintf(stderr, "simshim coverage: no selectors in %s (apicov.py --selectors writes them)\n", cov_list);
		return;
	}
	shim_coverage_on = true;
	_dyld_register_func_for_add_image(cov_added);
}
