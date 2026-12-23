// x86Sim: stand-in for CoreSimulator's SimFramebuffer.framework (arm64 simulator builds).
// There is no host: one built-in display; every submitted frame is copied to
// a shared-memory ring (see "frame output" below; cli/libexec/fbring.py) and, every 2 s, to $SIMFB_OUT (default
// $HOME/framebuffer.bgra) as a 16-byte header {w, h, stride, seq}
// followed by BGRA rows. API and semantics: see SimFramebuffer.h.
#include <CoreFoundation/CoreFoundation.h>
#include <CoreGraphics/CoreGraphics.h>
#include <IOSurface/IOSurfaceRef.h>
#include <dispatch/dispatch.h>
#include <stdatomic.h>
#include <mach/mach_time.h>
#include <stdbool.h>
#include <stdio.h>
#include <stdlib.h>
#include <math.h>
#include <string.h>
#include <fcntl.h>
#include <pthread.h>
#include <objc/runtime.h>
#include <objc/message.h>
#include <Block.h>
#include <unistd.h>
#include <sys/mman.h>
#include <sys/socket.h>
#include <sys/un.h>
#include <time.h>
#include <errno.h>
#include "simfb_hold.h"
#include "simfb_pace.h"
#include "simfb_glass.h"
#include "simfb_aim.h"
#include "surf_work.h"

extern int x86sim_syscall(int, ...) __asm("_syscall");
#define SYS_X86SIM_MEMFD_FOR_REGION 599

static double simfb_hz(void) {
	static double cached = -1.0;
	if (cached < 0.0) {
		const char* e = getenv("SIMFB_HZ");
		cached = (e && *e) ? atof(e) : 60.0;
		if (cached < 0.0) cached = 0.0;
	}
	return cached;
}

#define EXPORT __attribute__((visibility("default")))

#ifndef WIDTH0  // x86Sim: the arm64 build (iPhone 17, iOS 27) passes 1206 x 2622
#define WIDTH0 1179
#define HEIGHT0 2556
#endif
// Speed 22: the device's screen from sim.env (SIMULATOR_MAINSCREEN_WIDTH/HEIGHT, set per model by mksimdevice);
// the build's size when unset.
static uint32_t screen_dim(const char* var, uint32_t dflt) {
	const char* v = getenv(var);
	long n = v ? strtol(v, NULL, 10) : 0;
	return n > 0 && n < 16384 ? (uint32_t)n : dflt;
}
#define WIDTH screen_dim("SIMULATOR_MAINSCREEN_WIDTH", WIDTH0)
#define HEIGHT screen_dim("SIMULATOR_MAINSCREEN_HEIGHT", HEIGHT0)

typedef struct __attribute__((packed)) {
	uint32_t mode_id, width, height, unknown_0c, unknown_10, pixel_format, colorspace, refresh_centihz;
	uint8_t is_preferred, unknown_21, is_current;
} SFBDisplayMode;

// CF runtime (private, stable)
typedef struct {
	CFIndex version;
	const char* className;
	void (*init)(CFTypeRef);
	CFTypeRef (*copy)(CFAllocatorRef, CFTypeRef);
	void (*finalize)(CFTypeRef);
	Boolean (*equal)(CFTypeRef, CFTypeRef);
	CFHashCode (*hash)(CFTypeRef);
	CFStringRef (*copyFormattingDesc)(CFTypeRef, CFDictionaryRef);
	CFStringRef (*copyDebugDesc)(CFTypeRef);
	void* reclaim;
	void* refcount;
	uintptr_t requiredAlignment;
} CFRuntimeClass;
extern CFTypeID _CFRuntimeRegisterClass(const CFRuntimeClass* cls);
extern CFTypeRef _CFRuntimeCreateInstance(CFAllocatorRef allocator, CFTypeID typeID, CFIndex extraBytes, unsigned char* category);

typedef struct { uintptr_t cfisa; uint64_t cfinfo; } CFRuntimeBase;

typedef struct __SFBConnection { CFRuntimeBase base; uint64_t id; } *SFBConnectionRef;
typedef struct __SFBDisplay { CFRuntimeBase base; uint32_t idx; } *SFBDisplayRef;
struct __SFBSwapchain;
typedef void (^SFBSwapchainCallback)(CFErrorRef, struct __SFBSwapchain*, uint64_t, uint64_t, void*);
typedef struct __SFBSwapchain {
	CFRuntimeBase base;
	uint32_t width, height, presentation_mode;
	IOSurfaceRef pending;
	void* cb_context;
	dispatch_queue_t cb_queue;
	SFBSwapchainCallback cb;
	uint64_t seq;
	struct disp* d;
} *SFBSwapchainRef;

static dispatch_queue_t dump_q;
static pthread_mutex_t gpu_lock = PTHREAD_MUTEX_INITIALIZER;
// x86Sim: signalled (under gpu_lock) whenever a waiting present leaves its queue: SwapBegin's backpressure waits on it
static pthread_cond_t present_cond = PTHREAD_COND_INITIALIZER;
static CFTypeID conn_type, display_type, swapchain_type;

// Models 2: a device with several integrated screens (iPhone Duo: the outer "LCD" 1398x2034 and the inner "LCD-1"
// 2007x2853) gets one SFB display per "integrated" entry of its capabilities.plist ($SIMULATOR_CAPABILITIES, as
// CoreSimulator's framebuffer server publishes them): ID = screenID, name = displayName ("LCD", "LCD-1"), device name,
// size. Each has its own frame ring (the first one $SIMFB_RING, display N <ring>-N.ring) and its own present queue and
// refresh pacing. Every other device has the one display as before (SIMFB_DISPLAYS=1 forces that).
#define MAX_DISPLAYS 4
#define PRESENT_QUEUE 2
// Zero-copy dma-buf scanout protocol (fixed 56-byte little-endian messages over AF_UNIX SOCK_STREAM).
// op == 1 (SURFACE): exports a swapchain IOSurface memfd via SCM_RIGHTS once per (client, surface_id).
// op == 2 (FRAME): notifies viewers to attach the cached dma-buf wl_buffer for surface_id (zero CPU copy).
typedef struct __attribute__((packed)) {
	uint32_t op;       // 1 = SURFACE (with 1 SCM_RIGHTS fd), 2 = FRAME
	uint32_t sid;      // IOSurfaceID
	uint64_t f0;       // SURFACE: offset in memfd;     FRAME: monotonic seq
	uint64_t f1;       // SURFACE: alloc_size;          FRAME: wall_ns()
	uint32_t width;
	uint32_t height;
	uint32_t stride;
	uint32_t f2;       // SURFACE: fourcc ('XR24');     FRAME: age_us
	uint32_t dmg_x;    // FRAME: damage rect (dmg_w == 0 => full frame)
	uint32_t dmg_y;
	uint32_t dmg_w;
	uint32_t dmg_h;
} dmabuf_msg;
_Static_assert(sizeof(dmabuf_msg) == 56, "dmabuf_msg size");

#define DMABUF_OP_SURFACE 1u
#define DMABUF_OP_FRAME   2u
#define DMABUF_OP_HELLO   3u   // viewer: f0 bit 0 promises RELEASEs
#define DMABUF_OP_RELEASE 4u   // viewer: sid and f0 of the released FRAME
#define DMABUF_OP_SHOWN   5u   // viewer: the display showed FRAME f0; f1, width: ns from FRAME to that refresh and to the
                               // viewer's commit; height: the display's refresh period in ns
#define DMABUF_FOURCC_XR24 0x34325258u

static struct simfb_hold_gate release_gate = SIMFB_HOLD_INIT;
static bool inflight_overridden;
static long inflight_limit, begin_wait_ms;

struct ring_hdr;
struct waiting { SFBSwapchainRef sc; IOSurfaceRef s; uint64_t after, target, id, t0ns; };   // the command buffers to wait for: after..target
struct disp {
	SFBDisplayRef ref;
	uint32_t id, w, h;
	uint32_t type;   // SFBDisplayGetType: 0 a built-in panel, 1 an external display (see main_display_type)
	CFStringRef name, devname, uid;
	char ring_path[1024];
	// frame ring
	bool ring_tried;
	struct ring_hdr* ring;
	size_t ring_slot_bytes;
	uint64_t ring_frames;
	uint64_t ring_last_ns;   // RAM 15: last frame copied; ring_trimmed: the slots but the latest given back
	uint64_t ring_pub_ns;    // RAM 14: last publish (a copy, or a repeated frame republished)
	bool ring_trimmed;
	// Load 1: the newest present held while no reader wants frames (lazy_publish)
	IOSurfaceRef lazy_s;
	SFBSwapchainRef lazy_sc;
	uint64_t lazy_t0ns, lazy_idle_ns, st_lazy;
	// presents waiting for the GPU, refresh pacing (see below)
	struct waiting present[PRESENT_QUEUE];
	size_t npresent;
	IOSurfaceRef vs_s;
	SFBSwapchainRef vs_sc;
	uint64_t vs_t0ns, vs_ready_ns, vs_slot_ns, vs_id;
	struct simfb_pace vs_pace;
	struct simfb_aim vs_aim;
	struct simfb_glass glass;
	uint64_t glass_viewer;       // the viewer whose SHOWNs count (its holds' id), 0: none yet
	uint64_t glass_seq;          // its last SHOWN's FRAME, once glass has one
	uint64_t due_ns;             // on dump_q: the slot of the present that leaves, 0: it has none
	struct { uint64_t due_ns, late_ns; } frames[64];   // the last FRAMEs, by seq: their slot (or when they left), and how long after it they left
	bool vs_armed;
	uint64_t st_submits, st_superseded, st_watchdog, st_ready, st_wait_ns, st_wait_max_ns;
	// GitHub #309: the present the watchdog copied before its GPU work was done (copied again once it is), and the
	// id of the display's newest present (a newer one makes that copy moot)
	struct waiting recopy;
	uint64_t last_present, last_target, last_after;
	uint64_t published;   // on dump_q: the id of the newest one copied
	// zero-copy dma-buf scanout socket (exports IOSurface memfds via syscall 599 + SCM_RIGHTS)
	bool dmabuf_tried;
	int dmabuf_listen;
	dispatch_source_t dmabuf_accept_src;
	char dmabuf_sock_path[1024];
	uint64_t dmabuf_seq;
	IOSurfaceRef dmabuf_last_s;
	IOSurfaceRef dmabuf_prev_s;
	uint64_t dmabuf_last_submit_ns;
	bool dmabuf_last_sent;
	struct simfb_hold_display viewers;
	struct dmabuf_client {
		int fd;
		dispatch_source_t rd_src;
		struct simfb_hold_client* holds;
		dmabuf_msg incoming;
		size_t received;
		struct { uint32_t sid, w, h, stride; size_t alloc; uint64_t off; } sent[16];
		size_t nsent;
	} dmabuf_clients[4];
	size_t dmabuf_nclients;
};
static struct disp disps[MAX_DISPLAYS];
static int ndisps;
static struct disp* disp_of(SFBDisplayRef d) { return d && d->idx < (uint32_t)ndisps ? &disps[d->idx] : &disps[0]; }

static CFTypeRef dict_get(CFTypeRef d, const char* k) {
	if (!d || CFGetTypeID(d) != CFDictionaryGetTypeID()) return NULL;
	CFStringRef key = CFStringCreateWithCString(NULL, k, kCFStringEncodingUTF8);
	CFTypeRef v = CFDictionaryGetValue((CFDictionaryRef)d, key);
	CFRelease(key);
	return v;
}
static long dict_int(CFTypeRef d, const char* k) {
	CFTypeRef v = dict_get(d, k);
	long n = 0;
	if (v && CFGetTypeID(v) == CFNumberGetTypeID()) CFNumberGetValue((CFNumberRef)v, kCFNumberLongType, &n);
	return n;
}
static bool dict_str_is(CFTypeRef d, const char* k, const char* want) {
	CFTypeRef v = dict_get(d, k);
	char buf[64];
	return v && CFGetTypeID(v) == CFStringGetTypeID() && CFStringGetCString((CFStringRef)v, buf, sizeof(buf), kCFStringEncodingUTF8) && !strcmp(buf, want);
}
// the "integrated" displays of $SIMULATOR_CAPABILITIES (retained array of dictionaries), NULL when fewer than two
static CFArrayRef integrated_displays(void) {
	const char* path = getenv("SIMULATOR_CAPABILITIES");
	const char* force = getenv("SIMFB_DISPLAYS");
	if (!path || (force && atoi(force) == 1)) return NULL;
	CFURLRef url = CFURLCreateFromFileSystemRepresentation(NULL, (const UInt8*)path, strlen(path), false);
	CFReadStreamRef st = url ? CFReadStreamCreateWithFile(NULL, url) : NULL;
	CFPropertyListRef pl = NULL;
	if (st && CFReadStreamOpen(st)) {
		pl = CFPropertyListCreateWithStream(NULL, st, 0, kCFPropertyListImmutable, NULL, NULL);
		CFReadStreamClose(st);
	}
	if (st) CFRelease(st);
	if (url) CFRelease(url);
	CFTypeRef arr = dict_get(dict_get(pl, "capabilities"), "displays");
	if (!arr) arr = dict_get(pl, "displays");
	CFMutableArrayRef out = CFArrayCreateMutable(NULL, 0, &kCFTypeArrayCallBacks);
	if (arr && CFGetTypeID(arr) == CFArrayGetTypeID())
		for (CFIndex i = 0; i < CFArrayGetCount(arr) && CFArrayGetCount(out) < MAX_DISPLAYS; i++) {
			CFTypeRef e = CFArrayGetValueAtIndex(arr, i);
			if (dict_str_is(e, "displayType", "integrated") && dict_int(e, "width") > 0 && dict_int(e, "height") > 0)
				CFArrayAppendValue(out, e);
		}
	if (pl) CFRelease(pl);
	if (CFArrayGetCount(out) < 2) { CFRelease(out); return NULL; }
	return out;
}

// tvOS: the Apple TV's screen is its HDMI output. The device type's display is "displayType" "tvOut" (external-0,
// TVOut). In Apple's tvOS 27.2 simulator (Apple TV 4K 1080p) that display is an external CADisplay (displayType 1,
// isExternal) whose mode is sRGB ("1920x1080 60Hz sRGB SDR"), so UIScreen's traits say displayGamut sRGB (0) though
// the device type's capabilities say P3. SFB type 1 gives the same here (QuartzCore's SimDisplay makes the CADisplay
// external from it); as type 0 it was a built-in P3 panel: displayGamut P3 (1). SIMFB_DISPLAY_TYPE overrides.
static uint32_t main_display_type(void) {
	const char* force = getenv("SIMFB_DISPLAY_TYPE");
	if (force && *force) return (uint32_t)atoi(force);
	const char* path = getenv("SIMULATOR_CAPABILITIES");
	if (!path) return 0;
	CFURLRef url = CFURLCreateFromFileSystemRepresentation(NULL, (const UInt8*)path, strlen(path), false);
	CFReadStreamRef st = url ? CFReadStreamCreateWithFile(NULL, url) : NULL;
	CFPropertyListRef pl = NULL;
	if (st && CFReadStreamOpen(st)) {
		pl = CFPropertyListCreateWithStream(NULL, st, 0, kCFPropertyListImmutable, NULL, NULL);
		CFReadStreamClose(st);
	}
	if (st) CFRelease(st);
	if (url) CFRelease(url);
	CFTypeRef arr = dict_get(dict_get(pl, "capabilities"), "displays");
	if (!arr) arr = dict_get(pl, "displays");
	uint32_t t = 0;
	if (arr && CFGetTypeID(arr) == CFArrayGetTypeID() && CFArrayGetCount(arr) > 0 &&
		dict_str_is(CFArrayGetValueAtIndex(arr, 0), "displayType", "tvOut"))
		t = 1;
	if (pl) CFRelease(pl);
	return t;
}

static void swapchain_finalize(CFTypeRef ref) {
	SFBSwapchainRef sc = (SFBSwapchainRef)ref;
	if (sc->pending) CFRelease(sc->pending);
	if (sc->cb) Block_release(sc->cb);
}

static void init_types(void) {
	static dispatch_once_t once;
	dispatch_once(&once, ^{
		static const CFRuntimeClass c = { 0, "SFBConnection" }, d = { 0, "SFBDisplay" },
			s = { 0, "SFBSwapchain", NULL, NULL, swapchain_finalize };
		conn_type = _CFRuntimeRegisterClass(&c);
		display_type = _CFRuntimeRegisterClass(&d);
		swapchain_type = _CFRuntimeRegisterClass(&s);
		const char* v = getenv("SIMFB_MAX_INFLIGHT");
		inflight_overridden = v != NULL;
		if (v) inflight_limit = atol(v);
		v = getenv("SIMFB_BEGIN_WAIT_MS");
		begin_wait_ms = v ? atol(v) : 1000;
		v = getenv("SIMFB_RELEASE_WAIT_MS");
		if (v) release_gate.wait_ms = atol(v);
		const char* ring = getenv("SIMFB_RING") ?: "/Volumes/SystemRoot/dev/shm/x86sim-simfb.ring";
		CFArrayRef integ = integrated_displays();
		ndisps = integ ? (int)CFArrayGetCount(integ) : 1;
		for (int i = 0; i < ndisps; i++) {
			struct disp* d = &disps[i];
			d->ref = (SFBDisplayRef)_CFRuntimeCreateInstance(NULL, display_type, sizeof(*d->ref) - sizeof(CFRuntimeBase), NULL);
			d->ref->idx = i;
			CFTypeRef e = integ ? CFArrayGetValueAtIndex(integ, i) : NULL;
			if (i == 0) {
				d->id = 1;
				d->w = WIDTH; d->h = HEIGHT;
				d->name = CFSTR("LCD"); // CA clients pick the main display by this exact name
				d->devname = d->name;
				d->uid = CFSTR("x86Sim-main-display");
				d->type = main_display_type();
				snprintf(d->ring_path, sizeof(d->ring_path), "%s", ring);
			} else {
				d->id = (uint32_t)dict_int(e, "screenID") ?: (uint32_t)(i + 1);
				d->w = (uint32_t)dict_int(e, "width"); d->h = (uint32_t)dict_int(e, "height");
				CFTypeRef n = dict_get(e, "displayName"), dn = dict_get(e, "deviceName");
				d->name = n && CFGetTypeID(n) == CFStringGetTypeID() ? CFStringCreateCopy(NULL, n) : CFStringCreateWithFormat(NULL, NULL, CFSTR("LCD-%d"), i);
				d->devname = dn && CFGetTypeID(dn) == CFStringGetTypeID() ? CFStringCreateCopy(NULL, dn) : d->name;
				d->uid = CFStringCreateWithFormat(NULL, NULL, CFSTR("x86Sim-display-%u"), d->id);
				size_t l = strlen(ring);
				if (l > 5 && !strcmp(ring + l - 5, ".ring")) snprintf(d->ring_path, sizeof(d->ring_path), "%.*s-%u.ring", (int)(l - 5), ring, d->id);
				else snprintf(d->ring_path, sizeof(d->ring_path), "%s-%u", ring, d->id);
			}
			fprintf(stderr, "simfb: display %u %ux%u (%s)\n", d->id, d->w, d->h, d->ring_path);
		}
		if (integ) CFRelease(integ);
	});
}

static void fill_mode(SFBDisplayRef d, SFBDisplayMode* m) {
	memset(m, 0, sizeof(*m));
	m->width = disp_of(d)->w;
	m->height = disp_of(d)->h;
	m->pixel_format = 'BGRA';
	m->colorspace = 1;
	double hz = simfb_hz();
	if (hz <= 0.0) hz = 60.0;
	m->refresh_centihz = (uint32_t)lround(hz * 100.0);
	// x86Sim: 0x0C is the mode's preferred UI scale (QuartzCore -[CADisplayMode preferredScale] returns it when
	// non-zero; else 2 for a virtual device or a mode at least 1080 high). It was 0, so the 1080p Apple TV's mode said
	// 2 and FrontBoard made its display "960x540@2x": UIScreen.scale 2 (Apple: 1), HeadBoard asked for 3840x2160
	// buffers, MapKit refused snapshots ("Invalid content scale"). The device type's scale, as the Mac's simulator.
	const char* sc = getenv("SIMULATOR_MAINSCREEN_SCALE");
	long scale = sc ? lround(strtod(sc, NULL)) : 0;
	m->unknown_0c = scale > 0 && scale <= 4 ? (uint32_t)scale : 0;
	m->is_preferred = 1;
	m->is_current = 1;
}

// --- connection

EXPORT const char* simFramebufferGetStructName(uint32_t id) { return "unknown"; }
EXPORT CFTypeID SFBConnectionGetTypeID(void) { init_types(); return conn_type; }
EXPORT SFBConnectionRef SFBConnectionCreate(CFAllocatorRef allocator, CFStringRef name) {
	init_types();
	SFBConnectionRef c = (SFBConnectionRef)_CFRuntimeCreateInstance(allocator, conn_type, sizeof(*c) - sizeof(CFRuntimeBase), NULL);
	c->id = 1;
	return c;
}
EXPORT bool SFBConnectionConnect(SFBConnectionRef c, CFErrorRef* error) { return true; }
EXPORT uint64_t SFBConnectionGetID(SFBConnectionRef c) { return 1; }
EXPORT CFArrayRef SFBConnectionCopyDisplays(SFBConnectionRef c, CFErrorRef* error) {
	init_types();
	const void* v[MAX_DISPLAYS];
	for (int i = 0; i < ndisps; i++) v[i] = disps[i].ref;
	return CFArrayCreate(NULL, v, ndisps, &kCFTypeArrayCallBacks);
}
EXPORT SFBDisplayRef SFBConnectionCopyDisplay(SFBConnectionRef c, uint32_t id) {
	init_types();
	for (int i = 0; i < ndisps; i++) if (disps[i].id == id) return (SFBDisplayRef)CFRetain(disps[i].ref);
	return NULL;
}
EXPORT SFBDisplayRef SFBConnectionCopyDisplayByUID(SFBConnectionRef c, CFStringRef uid) {
	init_types();
	for (int i = 0; i < ndisps; i++) if (uid && CFEqual(uid, disps[i].uid)) return (SFBDisplayRef)CFRetain(disps[i].ref);
	return NULL;
}
EXPORT void SFBConnectionSetDisplayConnectedHandler(SFBConnectionRef c, dispatch_queue_t q, void* handler) {}
EXPORT void SFBConnectionSetDisplayDisconnectedHandler(SFBConnectionRef c, dispatch_queue_t q, void* handler) {}
EXPORT void SFBConnectionSetDisplayUpdatedHandler(SFBConnectionRef c, dispatch_queue_t q, void* handler) {}
EXPORT SFBDisplayRef SFBConnectionCreateDisplay(SFBConnectionRef c, void* a, void* b, void* d, void* e) { return NULL; }
EXPORT bool SFBConnectionUpdateDisplay(SFBConnectionRef c, SFBDisplayRef d, void* a, void* b) { return false; }
EXPORT bool SFBConnectionRemoveDisplay(SFBConnectionRef c, SFBDisplayRef d, void* a) { return false; }

// --- display

EXPORT CFTypeID SFBDisplayGetTypeID(void) { init_types(); return display_type; }
EXPORT uint64_t SFBDisplayGetConnectionID(SFBDisplayRef d) { return 1; }
EXPORT uint32_t SFBDisplayGetID(SFBDisplayRef d) { return disp_of(d)->id; }
EXPORT uint32_t SFBDisplayGetType(SFBDisplayRef d) { return disp_of(d)->type; }
EXPORT CFStringRef SFBDisplayGetName(SFBDisplayRef d) { return disp_of(d)->name; }
EXPORT CFStringRef SFBDisplayGetDisplayUID(SFBDisplayRef d) { return disp_of(d)->uid; }
// x86Sim: new in iOS 27's SimFramebuffer client interface
EXPORT CFStringRef SFBDisplayGetDeviceName(SFBDisplayRef d) { return disp_of(d)->devname; }
EXPORT CFStringRef SFBDisplayGetMaskPath(SFBDisplayRef d) { return NULL; }
EXPORT uint64_t SFBDisplayGetFlags(SFBDisplayRef d) { return 1; }
EXPORT uint32_t SFBDisplayGetPowerState(SFBDisplayRef d) { return 1; }
EXPORT uint64_t SFBDisplayGetSupportedSurfaceFlags(SFBDisplayRef d) { return 0; }
EXPORT uint32_t SFBDisplayGetSupportedPresentationModes(SFBDisplayRef d) { return 0x7; }
EXPORT uint32_t SFBDisplayGetDotPitch(SFBDisplayRef d) { return 460; }
EXPORT CFIndex SFBDisplayGetMaxLayerCount(SFBDisplayRef d) { return 1; }
EXPORT CFIndex SFBDisplayGetMaxSwapchainCount(SFBDisplayRef d) { return 1; }
EXPORT CGSize SFBDisplayGetDeviceSize(SFBDisplayRef d) { return CGSizeMake(disp_of(d)->w, disp_of(d)->h); }
EXPORT CGSize SFBDisplayGetCurrentCanvasSize(SFBDisplayRef d) { return CGSizeMake(disp_of(d)->w, disp_of(d)->h); }
EXPORT CFIndex SFBDisplayGetCanvasSizeCount(SFBDisplayRef d) { return 0; }
EXPORT CGSize SFBDisplayGetCanvasSize(SFBDisplayRef d, CFIndex i) { return CGSizeZero; }
EXPORT CFIndex SFBDisplayGetModeCount(SFBDisplayRef d) { return 1; }
EXPORT bool SFBDisplayGetMode(SFBDisplayRef d, CFIndex i, SFBDisplayMode* out) {
	if (i != 0 || !out) return false;
	fill_mode(d, out);
	return true;
}
EXPORT void SFBDisplayGetPreferredMode(SFBDisplayRef d, SFBDisplayMode* out) { fill_mode(d, out); }
EXPORT void SFBDisplayGetCurrentMode(SFBDisplayRef d, SFBDisplayMode* out) { fill_mode(d, out); }
EXPORT bool SFBDisplayGetExtendedProperties(SFBDisplayRef d, void* out) { return false; }
EXPORT CFArrayRef SFBDisplayCopyExtendedPropertyProtocols(SFBDisplayRef d) { return CFArrayCreate(NULL, NULL, 0, &kCFTypeArrayCallBacks); }
EXPORT bool SFBDisplaySetCurrentMode(SFBDisplayRef d, const SFBDisplayMode* m, CFErrorRef* e) { return true; }
EXPORT bool SFBDisplaySetCurrentUIOrientation(SFBDisplayRef d, uint32_t o, CFErrorRef* e) { return true; }
EXPORT bool SFBDisplaySetCanvasSize(SFBDisplayRef d, CGSize s, CFErrorRef* e) { return true; }
EXPORT bool SFBDisplaySetBacklightState(SFBDisplayRef d, int32_t s, CFErrorRef* e) {
	if (ndisps > 1) fprintf(stderr, "simfb: display %u backlight %d\n", disp_of(d)->id, s);
	return true;
}
EXPORT bool SFBDisplaySetBrightnessFactor(SFBDisplayRef d, double f, CFErrorRef* e) { return true; }

EXPORT SFBSwapchainRef SFBDisplayCreateSwapchain(SFBDisplayRef d, uint32_t mode, CFDictionaryRef options, CFErrorRef* error, CGSize size) {
	init_types();
	SFBSwapchainRef sc = (SFBSwapchainRef)_CFRuntimeCreateInstance(NULL, swapchain_type, sizeof(*sc) - sizeof(CFRuntimeBase), NULL);
	sc->width = size.width;
	sc->height = size.height;
	sc->presentation_mode = mode;
	sc->d = disp_of(d);
	fprintf(stderr, "simfb: swapchain %ux%u mode %u display %u\n", sc->width, sc->height, mode, sc->d->id);
	return sc;
}

// --- swapchain

EXPORT CFTypeID SFBSwapchainGetTypeID(void) { init_types(); return swapchain_type; }
EXPORT uint32_t SFBSwapchainGetID(SFBSwapchainRef sc) { return 1; }
EXPORT uint64_t SFBSwapchainGetConnectionID(SFBSwapchainRef sc) { return 1; }
EXPORT uint32_t SFBSwapchainGetDisplayID(SFBSwapchainRef sc) { return sc->d ? sc->d->id : 1; }
EXPORT CGSize SFBSwapchainGetFramebufferSize(SFBSwapchainRef sc) { return CGSizeMake(sc->width, sc->height); }
EXPORT uint32_t SFBSwapchainGetPixelFormat(SFBSwapchainRef sc) { return 'BGRA'; }
EXPORT uint32_t SFBSwapchainGetColorspace(SFBSwapchainRef sc) { return 1; }
EXPORT uint32_t SFBSwapchainGetHDRMode(SFBSwapchainRef sc) { return 0; }
EXPORT uint32_t SFBSwapchainGetPresentationMode(SFBSwapchainRef sc) { return sc->presentation_mode; }
EXPORT uint32_t SFBSwapchainGetMaxSurfacesPerOperation(SFBSwapchainRef sc) { return 32; }
EXPORT bool SFBSwapchainAcquireSurfaceFence(SFBSwapchainRef sc, IOSurfaceRef s, void* a, void* b) { return true; }

static void gpu_hook(void);
// x86Sim: backpressure. Defaults to 1, or 2 with releasing viewers and the gate enabled.
// A swap begins only once fewer than SIMFB_MAX_INFLIGHT of this display's presents
// still wait for the GPU, as on Apple's simulator, where the render server cannot start a frame before a swapchain
// surface is free. Without it the render server encoded frames as fast as the CPU went: on a slow GPU (a 2-CU iGPU
// drawing an iPad) the GPU queue grew to ~0.5 s of work, which was the lag, and most of those frames were drawn only to
// be dropped (superseded) once two waited. The wait is cut at SIMFB_BEGIN_WAIT_MS (default 1000, when the watchdog gives the
// work up as well); 0 in either turns the wait off. It was 100: a GPU that needed longer for a frame got ten a second all the
// same, each was replaced before its work was done, and the screen stood still while the work piled up.
static uint64_t now_ns(void);
static uint64_t st_begin_waits, st_begin_wait_ns, st_begin_timeouts;
static void begin_backpressure(struct disp* D) {
	long max_inflight = simfb_inflight(&D->viewers, inflight_overridden, inflight_limit);
	if (max_inflight <= 0 || begin_wait_ms <= 0) return;
	pthread_mutex_lock(&gpu_lock);
	if (D->npresent >= (size_t)max_inflight) {
		uint64_t t0 = now_ns();
		struct timespec ts;
		clock_gettime(CLOCK_REALTIME, &ts);
		uint64_t at = (uint64_t)ts.tv_sec * 1000000000ull + ts.tv_nsec + (uint64_t)begin_wait_ms * 1000000ull;
		ts.tv_sec = at / 1000000000ull; ts.tv_nsec = at % 1000000000ull;
		while (D->npresent >= (size_t)max_inflight)
			if (pthread_cond_timedwait(&present_cond, &gpu_lock, &ts) == ETIMEDOUT) { st_begin_timeouts++; break; }
		st_begin_waits++; st_begin_wait_ns += now_ns() - t0;
		if (st_begin_waits % 600 == 1)
			fprintf(stderr, "simfb: %llu swaps waited for the GPU to catch up (%.1f ms on average, %llu cut at %ld ms)\n",
				(unsigned long long)st_begin_waits, st_begin_wait_ns / 1e6 / st_begin_waits, (unsigned long long)st_begin_timeouts, begin_wait_ms);
	}
	pthread_mutex_unlock(&gpu_lock);
}
EXPORT bool SFBSwapchainSwapBegin(SFBSwapchainRef sc, uint64_t t, CFErrorRef* e) {
	gpu_hook();
	if (sc->pending) { CFRelease(sc->pending); sc->pending = NULL; }
	begin_backpressure(sc->d ?: &disps[0]);
	return true;
}
EXPORT bool SFBSwapchainSwapAddSurface(SFBSwapchainRef sc, IOSurfaceRef s, uint64_t a, uint64_t b, CFErrorRef* e, CGRect src, CGRect dst) {
	if (s) {
		if (sc->pending) CFRelease(sc->pending);
		sc->pending = (IOSurfaceRef)CFRetain(s);
	}
	return true;
}
EXPORT void SFBSwapchainSwapSetCallback(SFBSwapchainRef sc, void* context, dispatch_queue_t queue, SFBSwapchainCallback cb) {
	if (sc->cb) Block_release(sc->cb);
	sc->cb = cb ? Block_copy(cb) : NULL;
	sc->cb_context = context;
	sc->cb_queue = queue;
}

// x86Sim: frame output. Every completed present is copied into a ring of RING_SLOTS frame slots in a shared-memory
// file (default /Volumes/SystemRoot/dev/shm/x86sim-simfb.ring, i.e. Linux's /dev/shm; $SIMFB_RING overrides) that
// the Linux viewers mmap (cli/libexec/fbring.py documents the layout). The slot written is never the latest one; its seq
// is zeroed first and set after the copy, then the header's latest/seq are published (release order). The old
// framebuffer.bgra file ($SIMFB_OUT) is still written, but at most every 2 s (and once more for the last frame), for
// tools that read it. The header also carries present statistics (see struct ring_hdr).
// RAM 14: 3 slots (were 4): a reader has two frame periods before the slot it copies is reused (and re-reads a torn
// one). A screen that never stills (visionOS composites ~30 distinct frames/s) kept every slot resident: 32 MB a slot
// on a Vision Pro. The header keeps room for RING_SLOT_RECS slot records (the statistics stay at 192).
#define RING_SLOTS 3
#define RING_SLOT_RECS 4
#define RING_HDR 4096
// x86Sim: age_us = publish time - the present's SwapSubmit time (us): a long frame interval with a small age was late
// from CA (the app/render server), a large age was held by the GPU or the refresh pacing (tests/perf.py scroll)
struct ring_slot { _Atomic uint64_t seq; uint64_t time_ns; uint32_t width, height, stride, age_us; };
struct ring_hdr {
	uint32_t magic, version, nslots, slot_bytes, width, height, stride, pad0;
	_Atomic uint64_t seq; _Atomic uint32_t latest; uint32_t pad1;
	_Atomic uint64_t want_ns;   // at 48 (Load 1): CLOCK_REALTIME ns until which a reader wants frames (readers write it)
	_Atomic uint64_t held;      // at 56 (Load 1): 1 while a present is held unpublished (a reader then waits for seq)
	struct ring_slot slots[RING_SLOT_RECS];                // at 64 (RING_SLOTS used)

	// statistics (at 64 + 32 * RING_SLOT_RECS = 192): counts since the process started
	uint64_t st_submits, st_superseded, st_watchdog, st_copied, st_ready_at_submit;
	uint64_t st_wait_ns, st_wait_max_ns, st_copy_ns, st_copy_max_ns;
	uint64_t st_pid;
};
_Static_assert(__builtin_offsetof(struct ring_hdr, slots) == 64, "ring layout");
_Static_assert(__builtin_offsetof(struct ring_hdr, want_ns) == 48, "ring layout");
_Static_assert(__builtin_offsetof(struct ring_hdr, held) == 56, "ring layout");
_Static_assert(__builtin_offsetof(struct ring_hdr, st_submits) == 192, "ring layout");
static uint64_t file_last_ns;
static dispatch_source_t file_timer;

#ifdef __linux__   // a test on its host (tests/present_test.c), not Darling
#include <sys/syscall.h>
static long linux_syscall3(long n, long a, long b, long c) {
	long r = syscall(n == 202 ? SYS_futex : SYS_madvise, a, b, c);
	return r < 0 ? -errno : r;
}
#else
// isim: natively (Darling on an arm64 Linux kernel, no JIT) "svc #0xfffe" is an ordinary arm64 Linux system call (the
// kernel ignores the immediate), so x8 takes the arm64 number, not the x86_64 one. Probed once: 178 is gettid on arm64
// (> 0) and the long-removed query_module on x86_64 (-ENOSYS under libarm64jit).
static long isim_linux_nr(long n) {
	static int native = -1;
	if (native < 0) {
		register long p0 __asm__("x0") = 0;
		register long p8 __asm__("x8") = 178;
		__asm__ volatile("svc #0xfffe" : "+r"(p0) : "r"(p8) : "memory");
		native = p0 > 0;
	}
	if (!native) return n;
	switch (n) {
	case 0: return 63;     // read
	case 16: return 29;    // ioctl
	case 28: return 233;   // madvise
	case 55: return 209;   // getsockopt
	case 202: return 98;   // futex
	case 254: return 27;   // inotify_add_watch
	case 255: return 28;   // inotify_rm_watch
	case 294: return 26;   // inotify_init1
	default: return -1;    // not mapped: -ENOSYS
	}
}

// x86Sim: a Linux system call (Darling processes are Linux processes): under libarm64jit, "svc #0xfffe" is one, with
// x8 = the x86_64 syscall number
static long linux_syscall3(long n, long a, long b, long c) {
	register long x0 __asm__("x0") = a, x1 __asm__("x1") = b, x2 __asm__("x2") = c;
	register long x8 __asm__("x8") = isim_linux_nr(n);
	__asm__ volatile("svc #0xfffe" : "+r"(x0) : "r"(x1), "r"(x2), "r"(x8) : "memory");
	return x0;
}
#endif

// x86Sim: readers on Linux (simview, fbring.wait) sleep in FUTEX_WAIT on the low 32 bits of the header's
// seq instead of polling; every publish wakes them. This is Linux's futex(2) (shared, not FUTEX_PRIVATE: the page
// is a /dev/shm file mapped by other processes).
// Returns how many readers were waiting (FUTEX_WAKE's count): a viewer that streams frames sleeps there between them.
static long ring_wake(void* addr) {
	return linux_syscall3(202 /* futex */, (long)addr, 1 /* FUTEX_WAKE */, 0x7fffffffL);
}
static uint64_t now_ns(void) { static mach_timebase_info_data_t tb; if (!tb.denom) mach_timebase_info(&tb); return mach_absolute_time() * tb.numer / tb.denom; }
static uint64_t wall_ns(void) { struct timespec ts; clock_gettime(CLOCK_REALTIME, &ts); return (uint64_t)ts.tv_sec * 1000000000ull + ts.tv_nsec; }

// RAM 15: a ring holds RING_SLOTS whole frames in a tmpfs file (shared memory: iPhone 17 3 x 12.2 MB, Pro Max 3 x 14.5,
// iPad Pro 13 3 x 22.3, the Duo's inner screen 3 x 22.9 MB) and every slot stays resident once written, though only the
// latest one is read while the screen is still. After RING_IDLE_MS without a frame (a still home screen, the Duo's
// hidden screen) the other slots go back to the system (MADV_REMOVE frees a shared tmpfs range; a later write takes new
// zeroed pages): idle cost one frame per display. SIMFB_RING_IDLE_MS (default 1500; 0 = never trim).
#define RING_IDLE_MS_DEFAULT 1500
// MADV_REMOVE only takes whole host pages. The slots sit at RING_HDR + k * slot_bytes (4 KiB multiples, the ring's
// format), so on a 16 KiB-page host (Linux on Apple silicon, the native arm64 port) the slot edges aren't page-aligned
// and every call returned EINVAL. The range is shrunk inward to whole pages, so a page shared with a neighbouring slot
// (the latest one, still being read) is never given back. The host's page isn't the guest's vm_page_size, so it is
// found by trying: 4 KiB first (x86_64: same calls as before), then 16 KiB and 64 KiB on EINVAL. The first one that
// works is kept.
static long ring_madvise_remove(void* addr, size_t len) {   // on dump_q
	static size_t page = 4096;
	long first = 0;
	for (size_t g = page; g <= 65536; g <<= 2) {
		uintptr_t a = ((uintptr_t)addr + g - 1) & ~(uintptr_t)(g - 1);
		uintptr_t e = ((uintptr_t)addr + len) & ~(uintptr_t)(g - 1);
		if (e <= a) return 0;
		long r = linux_syscall3(28 /* madvise */, (long)a, (long)(e - a), 9 /* MADV_REMOVE */);
		if (r == 0) {
			page = g;
			return 0;
		}
		if (g == page) first = r;
		if (r != -22 /* EINVAL */) break;
	}
	return first;
}
static uint64_t ring_idle_ns;
static dispatch_source_t ring_trim_timer;
static void ring_trim_tick(void) {   // on dump_q (the only writer of slots)
	for (int i = 0; i < ndisps; i++) {
		struct disp* D = &disps[i];
		if (!D->ring || D->ring_trimmed || !D->ring_frames || now_ns() - D->ring_last_ns < ring_idle_ns) continue;
		uint32_t latest = atomic_load(&D->ring->latest);
		long r = 0;
		// GitHub #309: a slot's record seq goes to 0 before its pages do, so a reader still on it (it read `latest`
		// two publishes ago) finds it rewritten (its seq check after the read) instead of taking zeroed rows
		for (uint32_t k = 0; k < RING_SLOTS; k++)
			if (k != latest) atomic_store_explicit(&D->ring->slots[k].seq, 0, memory_order_relaxed);
		atomic_thread_fence(memory_order_seq_cst);
		for (uint32_t k = 0; k < RING_SLOTS; k++)
			if (k != latest) r |= ring_madvise_remove((char*)D->ring + RING_HDR + k * D->ring_slot_bytes, D->ring_slot_bytes);
		D->ring_trimmed = true;
		static int logged;
		if (logged++ < 4) fprintf(stderr, "simfb: display %u idle: %d of %d ring slots given back (%zu MB each)%s\n", D->id,
			RING_SLOTS - 1, RING_SLOTS, D->ring_slot_bytes >> 20, r ? " (madvise failed)" : "");
	}
}

static void ring_open(struct disp* D, size_t stride, size_t height) {
	if (D->ring_tried) return;
	D->ring_tried = true;
	const char* path = D->ring_path;
	size_t ring_slot_bytes;
	struct ring_hdr* ring;
	D->ring_slot_bytes = ring_slot_bytes = (stride * height + 4095) & ~(size_t)4095;
	size_t len = RING_HDR + RING_SLOTS * ring_slot_bytes;
	char tmp[1100];
	snprintf(tmp, sizeof(tmp), "%s.%d", path, getpid());
	int fd = open(tmp, O_RDWR | O_CREAT | O_TRUNC, 0644);   // a new file per process, renamed into place: readers
	if (fd < 0 || ftruncate(fd, len) != 0) {                   // of an older ring see its inode go away
		fprintf(stderr, "simfb: no frame ring at %s\n", path);
		if (fd >= 0) { close(fd); unlink(tmp); }
		return;
	}
	void* m = mmap(NULL, len, PROT_READ | PROT_WRITE, MAP_SHARED, fd, 0);
	close(fd);
	if (m == MAP_FAILED) { unlink(tmp); fprintf(stderr, "simfb: frame ring mmap failed\n"); return; }
	D->ring = ring = m;
	ring->magic = 'RBFS';   // "SFBR" in memory (little-endian)
	ring->version = 3;   // 2: every publish wakes futex waiters on the low word of seq (ring_wake); 3: want_ns (Load 1)
	atomic_store(&ring->want_ns, wall_ns() + 20000000000ull);   // the boot's first frames go out as before
	ring->nslots = RING_SLOTS;
	ring->slot_bytes = (uint32_t)ring_slot_bytes;
	ring->st_pid = getpid();
	rename(tmp, path);
	fprintf(stderr, "simfb: frame ring %s (%d slots of %zu bytes)\n", path, RING_SLOTS, ring_slot_bytes);
	if (!ring_trim_timer) {
		const char* e = getenv("SIMFB_RING_IDLE_MS");
		long ms = e ? atol(e) : RING_IDLE_MS_DEFAULT;
		if (ms > 0) {
			ring_idle_ns = (uint64_t)ms * 1000000ull;
			ring_trim_timer = dispatch_source_create(DISPATCH_SOURCE_TYPE_TIMER, 0, 0, dump_q);
			dispatch_source_set_timer(ring_trim_timer, dispatch_time(DISPATCH_TIME_NOW, ring_idle_ns), ring_idle_ns / 2, 100 * NSEC_PER_MSEC);
			dispatch_source_set_event_handler(ring_trim_timer, ^{ ring_trim_tick(); });
			dispatch_resume(ring_trim_timer);
		}
	}
}

static void file_write(const void* px, uint32_t w, uint32_t h, uint32_t stride, uint64_t seq) {   // on dump_q
	static const char* path;
	static char buf[1024];
	if (!path) {
		path = getenv("SIMFB_OUT");
		if (!path) { snprintf(buf, sizeof(buf), "%s/framebuffer.bgra", getenv("HOME") ?: "/tmp"); path = buf; }
	}
	if (!path[0] || !strcmp(path, "none")) { file_last_ns = now_ns(); return; }
	uint32_t hdr[4] = { w, h, stride, (uint32_t)seq };
	char tmp[1100];
	snprintf(tmp, sizeof(tmp), "%s.tmp", path);
	int fd = open(tmp, O_WRONLY | O_CREAT | O_TRUNC, 0644);
	if (fd >= 0) {
		write(fd, hdr, sizeof(hdr));
		write(fd, px, (size_t)stride * h);
		close(fd);
		rename(tmp, path);
	}
	file_last_ns = now_ns();
}
static uint64_t file_seq;   // ring frame last written to the file
static void file_from_ring(void) {   // on dump_q: the ring's latest slot (only dump_q writes slots); display 1 only
	struct ring_hdr* ring = disps[0].ring;
	size_t ring_slot_bytes = disps[0].ring_slot_bytes;
	if (!ring) return;
	uint64_t seq = atomic_load(&ring->seq);
	if (!seq || seq == file_seq) return;
	uint32_t slot = atomic_load(&ring->latest);
	struct ring_slot* rs = &ring->slots[slot];
	file_write((char*)ring + RING_HDR + slot * ring_slot_bytes, rs->width, rs->height, rs->stride, seq);
	file_seq = seq;
}

// Load 1: is the surface the ring's latest frame? A frame that changed almost always differs in one of 32 rows spread
// over the screen, so those are compared first; only a frame that matches them all (a repeated present) is compared
// whole. Before, every changed frame was compared from the top down to its first difference (a scroll: the status
// and navigation bars first), then copied: ~10% of backboardd's CPU while scrolling.
static bool same_frame(const char* a, const char* b, size_t stride, uint32_t h) {
	enum { PROBES = 32 };
	if (h >= 2 * PROBES)
		for (uint32_t k = 0; k < PROBES; k++) {
			size_t row = (size_t)(2 * k + 1) * h / (2 * PROBES);
			if (memcmp(a + row * stride, b + row * stride, stride)) return false;
		}
	return !memcmp(a, b, stride * h);
}

// Load 1: frames no one reads are not copied. Every present was copied into the ring (12-32 MB, ~20% of backboardd's
// CPU under a scroll load) though a phone an agent or a test drives has no viewer between its reads. Readers (fbring.py,
// the launcher's ring.rs: viewers, settles, screenshots, recordings) move the header's want_ns 3 s ahead on every read.
// Past it, a present is published only if the last publish is SIMFB_LAZY_MS old (default 1000; 0 = every present, as
// before); otherwise it is held (retained; a newer one replaces it) and lazy_tick publishes it once that time is up or
// as soon as a reader wants frames again (checked every 25 ms), so the ring always ends on the last frame. A held
// surface is CA's newest presented one, which it does not draw into again before two newer presents.
static uint64_t lazy_ns = 1;   // 1: not read yet
static dispatch_source_t lazy_timer;
// The surfaces are locked without waiting for the GPU: a present comes to dump_q when its work is done, or because the
// watchdog no longer waits for it. A Lock that did wait would hold up dump_q, with every display's frames and viewers.
#define SIMFB_LOCK (kIOSurfaceLockReadOnly | kIOSurfaceLockAvoidSync)
static void dump(SFBSwapchainRef sc, IOSurfaceRef s, uint64_t submit_ns);
// Load 1b: a reader that does not stamp want_ns (a web server, launcher or tool built before ring version 3) but waits
// for frames on the futex counts too: a publish that woke one keeps frames wanted for WAITER_NS. Without it such a
// viewer got one frame a second (ram2 in a Nov 26 x86sim-serve). It then misses at most the first second.
#define WAITER_NS 3000000000ull
static uint64_t waiter_until_ns;   // now_ns() clock; dump_q only
static void ring_woke(long n) { if (n > 0) waiter_until_ns = now_ns() + WAITER_NS; }
static bool lazy_wanted(struct disp* D) {
	return now_ns() < waiter_until_ns || wall_ns() < atomic_load_explicit(&D->ring->want_ns, memory_order_relaxed);
}
static void lazy_release(struct disp* D) {
	if (D->lazy_s) { CFRelease(D->lazy_s); CFRelease(D->lazy_sc); D->lazy_s = NULL; D->lazy_sc = NULL; }
}
static void dmabuf_drop_client(struct disp* D, size_t idx) {   // on dump_q
	if (idx >= D->dmabuf_nclients) return;
	pthread_mutex_lock(&gpu_lock);
	if (D->glass_viewer == D->dmabuf_clients[idx].holds->id) D->glass_viewer = 0, D->glass = (struct simfb_glass) { 0 };
	pthread_mutex_unlock(&gpu_lock);
	simfb_hold_drop(&release_gate, D->dmabuf_clients[idx].holds);
	if (D->dmabuf_clients[idx].rd_src) {
		dispatch_source_cancel(D->dmabuf_clients[idx].rd_src);
		dispatch_release(D->dmabuf_clients[idx].rd_src);
	} else if (D->dmabuf_clients[idx].fd >= 0) {
		close(D->dmabuf_clients[idx].fd);
	}
	D->dmabuf_nclients--;
	if (idx < D->dmabuf_nclients)
		D->dmabuf_clients[idx] = D->dmabuf_clients[D->dmabuf_nclients];
	memset(&D->dmabuf_clients[D->dmabuf_nclients], 0, sizeof(D->dmabuf_clients[0]));
	D->dmabuf_clients[D->dmabuf_nclients].fd = -1;
}

static bool dmabuf_send_msg(int fd, const dmabuf_msg* msg, int send_fd) {
	int flags = 0;
#ifdef MSG_NOSIGNAL
	flags |= MSG_NOSIGNAL;
#endif
	if (send_fd >= 0) {
		struct iovec iov = { (void*)msg, sizeof(*msg) };
		union { struct cmsghdr c; char buf[CMSG_SPACE(sizeof(int))]; } u;
		memset(&u, 0, sizeof(u));
		struct msghdr m = { 0 };
		m.msg_iov = &iov; m.msg_iovlen = 1;
		m.msg_control = u.buf; m.msg_controllen = sizeof(u.buf);
		struct cmsghdr* c = CMSG_FIRSTHDR(&m);
		c->cmsg_level = SOL_SOCKET; c->cmsg_type = SCM_RIGHTS; c->cmsg_len = CMSG_LEN(sizeof(int));
		memcpy(CMSG_DATA(c), &send_fd, sizeof(int));
		ssize_t n;
		do { n = sendmsg(fd, &m, flags); } while (n < 0 && errno == EINTR);
		return n == (ssize_t)sizeof(*msg);
	}
	const char* p = (const char*)msg;
	size_t left = sizeof(*msg);
	while (left) {
		ssize_t n = send(fd, p, left, flags);
		if (n < 0) { if (errno == EINTR) continue; return false; }
		if (n == 0) return false;
		p += n; left -= (size_t)n;
	}
	return true;
}

static bool dmabuf_push_client(struct disp* D, size_t ci, IOSurfaceRef s, uint64_t seq, uint64_t t_wall, uint32_t age_us) {
	void* base = IOSurfaceGetBaseAddress(s);
	size_t alloc = IOSurfaceGetAllocSize(s);
	uint32_t w = (uint32_t)IOSurfaceGetWidth(s);
	uint32_t h = (uint32_t)IOSurfaceGetHeight(s);
	uint32_t stride = (uint32_t)IOSurfaceGetBytesPerRow(s);
	uint32_t sid = IOSurfaceGetID(s);
	if (!base || !alloc || !w || !h || stride < w * 4 || !sid) return false;
	bool known = false;
	for (size_t k = 0; k < D->dmabuf_clients[ci].nsent; k++) {
		if (D->dmabuf_clients[ci].sent[k].sid == sid &&
		    D->dmabuf_clients[ci].sent[k].w == w &&
		    D->dmabuf_clients[ci].sent[k].h == h &&
		    D->dmabuf_clients[ci].sent[k].stride == stride &&
		    D->dmabuf_clients[ci].sent[k].alloc == alloc) {
			known = true;
			break;
		}
	}
	if (!known) {
		uint64_t off = 0; uint32_t shared = 0;
		int mfd = x86sim_syscall(SYS_X86SIM_MEMFD_FOR_REGION, (uint64_t)(uintptr_t)base, (uint64_t)alloc, &off, &shared);
		if (mfd < 0) return false;
		dmabuf_msg sm = {
			.op = DMABUF_OP_SURFACE, .sid = sid,
			.f0 = off, .f1 = (uint64_t)alloc,
			.width = w, .height = h, .stride = stride, .f2 = DMABUF_FOURCC_XR24,
			.dmg_x = 0, .dmg_y = 0, .dmg_w = 0, .dmg_h = 0,
		};
		bool ok = dmabuf_send_msg(D->dmabuf_clients[ci].fd, &sm, mfd);
		close(mfd);
		if (!ok) return false;
		size_t slot = D->dmabuf_clients[ci].nsent;
		if (slot >= 16) {
			memmove(&D->dmabuf_clients[ci].sent[0], &D->dmabuf_clients[ci].sent[1], 15 * sizeof(D->dmabuf_clients[ci].sent[0]));
			slot = 15;
		} else {
			D->dmabuf_clients[ci].nsent++;
		}
		D->dmabuf_clients[ci].sent[slot].sid = sid;
		D->dmabuf_clients[ci].sent[slot].w = w;
		D->dmabuf_clients[ci].sent[slot].h = h;
		D->dmabuf_clients[ci].sent[slot].stride = stride;
		D->dmabuf_clients[ci].sent[slot].alloc = alloc;
		D->dmabuf_clients[ci].sent[slot].off = off;
	}
	dmabuf_msg fm = {
		.op = DMABUF_OP_FRAME, .sid = sid,
		.f0 = seq, .f1 = t_wall,
		.width = w, .height = h, .stride = stride, .f2 = age_us,
		.dmg_x = 0, .dmg_y = 0, .dmg_w = 0, .dmg_h = 0,
	};
	// x86Sim: arm before the viewer can see FRAME. A failed send drops the client and its holds.
	return simfb_hold_frame(&release_gate, D->dmabuf_clients[ci].holds, sid, seq) &&
		dmabuf_send_msg(D->dmabuf_clients[ci].fd, &fm, -1);
}

#define FRAMES_KEPT (sizeof(disps[0].frames) / sizeof(disps[0].frames[0]))
static uint64_t dmabuf_next_seq(struct disp* D) {
	uint64_t seq = ++D->dmabuf_seq;
	uint64_t now = now_ns(), due = D->due_ns && D->due_ns < now ? D->due_ns : now;
	D->frames[seq % FRAMES_KEPT].due_ns = due, D->frames[seq % FRAMES_KEPT].late_ns = now - due;
	return seq;
}
// One viewer counts, the first to report, until it leaves or reports no more: another one may be on another display.
// A FRAME it says nothing of, between two that were shown, was replaced on its way by the second of them.
static void dmabuf_shown(struct disp* D, uint64_t viewer, const dmabuf_msg* m) {   // on dump_q
	if (!m->f0 || m->f0 > D->dmabuf_seq || D->dmabuf_seq - m->f0 >= FRAMES_KEPT) return;
	pthread_mutex_lock(&gpu_lock);
	if (D->glass_viewer != viewer && (!D->glass_viewer || (int64_t)(now_ns() - D->glass.shown_ns) > SIMFB_GLASS_OLD))
		D->glass_viewer = viewer, D->glass = (struct simfb_glass) { 0 };
	if (D->glass_viewer == viewer) {
		const typeof(D->frames[0]) *f = &D->frames[m->f0 % FRAMES_KEPT], *other = &D->frames[(m->f0 - 1) % FRAMES_KEPT];
		if (D->glass.refresh_ns && m->f0 == D->glass_seq + 2)
			simfb_glass_replaced(&D->glass, other->due_ns, other->late_ns, f->due_ns + f->late_ns + m->f1 - other->due_ns, m->height);
		simfb_glass_shown(&D->glass, f->due_ns, m->width + f->late_ns, m->f1 + f->late_ns, m->height);
		D->glass_seq = m->f0;
	}
	pthread_mutex_unlock(&gpu_lock);
}

static size_t dmabuf_broadcast(struct disp* D, IOSurfaceRef s, uint64_t submit_ns) {   // on dump_q; surface locked
	if (D->dmabuf_last_s != s) {
		if (D->dmabuf_prev_s) CFRelease(D->dmabuf_prev_s);
		D->dmabuf_prev_s = D->dmabuf_last_s;
		D->dmabuf_last_s = (IOSurfaceRef)CFRetain(s);
	}
	D->dmabuf_last_submit_ns = submit_ns;
	D->dmabuf_last_sent = false;
	if (!D->dmabuf_nclients) return 0;
	uint64_t seq = dmabuf_next_seq(D);
	uint64_t tw = wall_ns();
	uint64_t age = submit_ns ? (now_ns() - submit_ns) / 1000 : 0;
	uint32_t age_us = age > 0xffffffffu ? 0xffffffffu : (uint32_t)age;
	size_t sent = 0;
	for (size_t i = 0; i < D->dmabuf_nclients; ) {
		if (dmabuf_push_client(D, i, s, seq, tw, age_us)) {
			sent++;
			i++;
		} else {
			dmabuf_drop_client(D, i);
		}
	}
	if (sent > 0) D->dmabuf_last_sent = true;
	return sent;
}

static void dmabuf_read(struct disp* D, uint64_t id) {   // on dump_q
	// x86Sim: a drop can move another client into the old slot, including a partial message.
	size_t i = 0;
	while (i < D->dmabuf_nclients && D->dmabuf_clients[i].holds->id != id) i++;
	if (i == D->dmabuf_nclients) return;
	struct dmabuf_client* c = &D->dmabuf_clients[i];
	dmabuf_msg* m = &c->incoming;
	for (;;) {
		ssize_t n = recv(c->fd, (char*)m + c->received, sizeof(*m) - c->received, MSG_DONTWAIT);
		if (n < 0 && errno == EINTR) continue;
		if (n < 0 && (errno == EAGAIN || errno == EWOULDBLOCK)) return;
		if (n <= 0) { dmabuf_drop_client(D, i); return; }
		c->received += (size_t)n;
		if (c->received != sizeof(*m)) continue;
		c->received = 0;
		if (m->op == DMABUF_OP_HELLO) simfb_hold_hello(&release_gate, c->holds, m->f0);
		else if (m->op == DMABUF_OP_RELEASE) simfb_hold_release(&release_gate, c->holds, m->sid, m->f0);
		else if (m->op == DMABUF_OP_SHOWN) dmabuf_shown(D, id, m);
	}
}

static void dmabuf_accept(struct disp* D) {   // on dump_q
	for (;;) {
		int cfd = accept(D->dmabuf_listen, NULL, NULL);
		if (cfd < 0) break;
		fcntl(cfd, F_SETFL, fcntl(cfd, F_GETFL, 0) | O_NONBLOCK);
#ifdef SO_NOSIGPIPE
		int one = 1;
		setsockopt(cfd, SOL_SOCKET, SO_NOSIGPIPE, &one, sizeof(one));
#endif
		if (D->dmabuf_nclients >= 4) { close(cfd); continue; }
		struct simfb_hold_client* holds = simfb_hold_connect(&release_gate, &D->viewers);
		if (!holds) { close(cfd); continue; }
		uint64_t id = holds->id;
		size_t ci = D->dmabuf_nclients++;
		memset(&D->dmabuf_clients[ci], 0, sizeof(D->dmabuf_clients[ci]));
		D->dmabuf_clients[ci].fd = cfd;
		D->dmabuf_clients[ci].holds = holds;
		dispatch_source_t rs = dispatch_source_create(DISPATCH_SOURCE_TYPE_READ, (uintptr_t)cfd, 0, dump_q);
		dispatch_source_set_event_handler(rs, ^{ dmabuf_read(D, id); });
		dispatch_source_set_cancel_handler(rs, ^{ close(cfd); });
		D->dmabuf_clients[ci].rd_src = rs;
		dispatch_resume(rs);
		fprintf(stderr, "simfb: display %u: dma-buf viewer connected (%zu active)\n", D->id, D->dmabuf_nclients);
		if (D->dmabuf_last_s) {
			IOSurfaceLock(D->dmabuf_last_s, SIMFB_LOCK, NULL);
			uint64_t seq = dmabuf_next_seq(D);
			bool ok = dmabuf_push_client(D, ci, D->dmabuf_last_s, seq, wall_ns(), 0);
			IOSurfaceUnlock(D->dmabuf_last_s, SIMFB_LOCK, NULL);
			if (!ok) dmabuf_drop_client(D, ci);
		}
	}
}

static void dmabuf_init(struct disp* D) {   // on dump_q
	if (D->dmabuf_tried) return;
	D->dmabuf_tried = true;
	D->dmabuf_listen = -1;
	const char* en = getenv("SIMFB_DMABUF");
	if (en && (!strcmp(en, "0") || !strcmp(en, "false"))) return;
	const char* env_sock = (D == &disps[0]) ? getenv("SIMFB_DMABUF_SOCK") : NULL;
	if (env_sock && *env_sock) {
		snprintf(D->dmabuf_sock_path, sizeof(D->dmabuf_sock_path), "%s", env_sock);
	} else {
		size_t l = strlen(D->ring_path);
		if (l > 5 && !strcmp(D->ring_path + l - 5, ".ring"))
			snprintf(D->dmabuf_sock_path, sizeof(D->dmabuf_sock_path), "%.*s.dmabuf.sock", (int)(l - 5), D->ring_path);
		else
			snprintf(D->dmabuf_sock_path, sizeof(D->dmabuf_sock_path), "%s.dmabuf.sock", D->ring_path);
	}
	struct sockaddr_un a = { 0 };
	if (strlen(D->dmabuf_sock_path) >= sizeof(a.sun_path)) {
		fprintf(stderr, "simfb: dma-buf socket path too long: %s\n", D->dmabuf_sock_path);
		return;
	}
	int fd = socket(AF_UNIX, SOCK_STREAM, 0);
	if (fd < 0) return;
	fcntl(fd, F_SETFL, fcntl(fd, F_GETFL, 0) | O_NONBLOCK);
	a.sun_family = AF_UNIX;
	strncpy(a.sun_path, D->dmabuf_sock_path, sizeof(a.sun_path) - 1);
	unlink(D->dmabuf_sock_path);
	if (bind(fd, (struct sockaddr*)&a, sizeof(a)) != 0 || listen(fd, 4) != 0) {
		fprintf(stderr, "simfb: dma-buf listen %s failed: errno %d\n", D->dmabuf_sock_path, errno);
		close(fd);
		return;
	}
	D->dmabuf_listen = fd;
	dispatch_source_t src = dispatch_source_create(DISPATCH_SOURCE_TYPE_READ, (uintptr_t)fd, 0, dump_q);
	dispatch_source_set_event_handler(src, ^{ dmabuf_accept(D); });
	D->dmabuf_accept_src = src;
	dispatch_resume(src);
	fprintf(stderr, "simfb: dma-buf socket %s\n", D->dmabuf_sock_path);
}

static void lazy_tick(void) {   // on dump_q
	bool pending = false;
	for (int i = 0; i < ndisps; i++) {
		struct disp* D = &disps[i];
		if (!D->lazy_s) continue;
		// No periodic copies during dma-buf scanout. Flush the final frame after
		// a second of inactivity so an idle phone can stop polling for readers.
		if (!lazy_wanted(D) && (D->dmabuf_nclients ? now_ns() < D->lazy_idle_ns : now_ns() - D->ring_pub_ns < lazy_ns)) {
			pending = true;
			continue;
		}
		IOSurfaceRef s = D->lazy_s; SFBSwapchainRef sc = D->lazy_sc;
		D->lazy_s = NULL; D->lazy_sc = NULL;
		D->ring_pub_ns = 0;   // publish now (dump's own lazy check passes)
		dump(sc, s, D->lazy_t0ns);
		CFRelease(s); CFRelease(sc);
		if (D->lazy_s) pending = true;
	}
	if (!pending) {
		dispatch_source_cancel(lazy_timer);
		dispatch_release(lazy_timer);
		lazy_timer = NULL;
	}
}
static void lazy_arm_timer(void) {
	if (!lazy_timer) {
		lazy_timer = dispatch_source_create(DISPATCH_SOURCE_TYPE_TIMER, 0, 0, dump_q);
		dispatch_source_set_timer(lazy_timer, dispatch_time(DISPATCH_TIME_NOW, 25 * NSEC_PER_MSEC), 25 * NSEC_PER_MSEC, 10 * NSEC_PER_MSEC);
		dispatch_source_set_event_handler(lazy_timer, ^{ lazy_tick(); });
		dispatch_resume(lazy_timer);
	}
}
static void lazy_store(struct disp* D, SFBSwapchainRef sc, IOSurfaceRef s, uint64_t submit_ns) {
	if (D->ring) atomic_store(&D->ring->held, 1);
	lazy_release(D);
	D->lazy_s = (IOSurfaceRef)CFRetain(s); D->lazy_sc = (SFBSwapchainRef)CFRetain(sc); D->lazy_t0ns = submit_ns;
	D->lazy_idle_ns = now_ns() + NSEC_PER_SEC;
	lazy_arm_timer();
}
static bool lazy_hold(struct disp* D, SFBSwapchainRef sc, IOSurfaceRef s, uint64_t submit_ns) {   // on dump_q
	if (lazy_ns == 1) {
		const char* e = getenv("SIMFB_LAZY_MS");
		long ms = e ? atol(e) : 1000;
		lazy_ns = ms > 0 ? (uint64_t)ms * 1000000ull : 0;
	}
	if (!lazy_ns || !D->ring || lazy_wanted(D) || now_ns() - D->ring_pub_ns >= lazy_ns) {
		lazy_release(D);   // this one is published: an older held one is stale
		if (D->ring) atomic_store(&D->ring->held, 0);
		return false;
	}
	lazy_store(D, sc, s, submit_ns);
	if (D->st_lazy++ == 0) fprintf(stderr, "simfb: display %u: no reader, changed frames published at most every %llu ms\n",
		D->id, (unsigned long long)(lazy_ns / 1000000));
	return true;
}

static void dump(SFBSwapchainRef sc, IOSurfaceRef s, uint64_t submit_ns) {   // on dump_q
	struct disp* D = sc->d ?: &disps[0];
	dmabuf_init(D);
	uint64_t t0 = now_ns();
	// Fast zero-copy path: if a dma-buf viewer is attached, notify it before lazy_hold or any 12 MB CPU copy.
	if (D->dmabuf_nclients > 0 && !(D->dmabuf_last_sent && D->dmabuf_last_s == s && D->dmabuf_last_submit_ns == submit_ns)) {
		IOSurfaceLock(s, SIMFB_LOCK, NULL);
		uint32_t h = (uint32_t)IOSurfaceGetHeight(s), stride = (uint32_t)IOSurfaceGetBytesPerRow(s);
		ring_open(D, stride, h);
		size_t sent = dmabuf_broadcast(D, s, submit_ns);
		IOSurfaceUnlock(s, SIMFB_LOCK, NULL);
		if (sent > 0 && D->ring && atomic_load_explicit(&D->ring->seq, memory_order_relaxed) > 0 && !lazy_wanted(D)) {
			uint64_t dt = now_ns() - t0;
			struct ring_hdr* ring = D->ring;
			pthread_mutex_lock(&gpu_lock);
			ring->st_submits = D->st_submits; ring->st_superseded = D->st_superseded; ring->st_watchdog = D->st_watchdog;
			ring->st_ready_at_submit = D->st_ready; ring->st_wait_ns = D->st_wait_ns; ring->st_wait_max_ns = D->st_wait_max_ns;
			pthread_mutex_unlock(&gpu_lock);
			ring->st_copied++; ring->st_copy_ns += dt; if (dt > ring->st_copy_max_ns) ring->st_copy_max_ns = dt;
			lazy_store(D, sc, s, submit_ns);
			return;
		}
	} else {
		// Remember the latest surface so a viewer connecting on an idle screen gets an immediate dma-buf frame.
		if (D->dmabuf_last_s != s) {
			if (D->dmabuf_prev_s) CFRelease(D->dmabuf_prev_s);
			D->dmabuf_prev_s = D->dmabuf_last_s;
			D->dmabuf_last_s = (IOSurfaceRef)CFRetain(s);
		}
		D->dmabuf_last_submit_ns = submit_ns;
		D->dmabuf_last_sent = false;
	}
	if (lazy_hold(D, sc, s, submit_ns)) return;
	IOSurfaceLock(s, SIMFB_LOCK, NULL);
	uint32_t w = (uint32_t)IOSurfaceGetWidth(s), h = (uint32_t)IOSurfaceGetHeight(s), stride = (uint32_t)IOSurfaceGetBytesPerRow(s);
	uint64_t seq = ++sc->seq;
	ring_open(D, stride, h);
	struct ring_hdr* ring = D->ring;
	size_t ring_slot_bytes = D->ring_slot_bytes;
	// RAM 14: a present that repeats the latest frame (visionOS composites a still scene at 60 fps) is not copied into
	// a new slot: the ring counts as idle and ring_trim_tick gives the other slots back (Vision Pro: 3 x 32 MB). The
	// latest slot is republished at most once a second (seq and time only) for readers waiting on a newer frame.
	struct ring_slot* cur = ring && ring->seq ? &ring->slots[atomic_load_explicit(&ring->latest, memory_order_relaxed)] : NULL;
	if (cur && cur->width == w && cur->height == h && cur->stride == stride && (size_t)stride * h <= ring_slot_bytes &&
	    same_frame((char*)ring + RING_HDR + (size_t)(cur - ring->slots) * ring_slot_bytes, IOSurfaceGetBaseAddress(s), stride, h)) {
		IOSurfaceUnlock(s, SIMFB_LOCK, NULL);
		if (now_ns() - D->ring_pub_ns >= 1000000000ull) {
			D->ring_pub_ns = now_ns();
			cur->time_ns = wall_ns();
			atomic_store_explicit(&cur->seq, ++D->ring_frames, memory_order_release);
			atomic_store_explicit(&ring->seq, D->ring_frames, memory_order_release);
			ring_woke(ring_wake((void*)&ring->seq));
		}
		return;
	}
	if (ring && (size_t)stride * h <= ring_slot_bytes) {
		uint32_t slot = (atomic_load_explicit(&ring->latest, memory_order_relaxed) + 1) % RING_SLOTS;
		D->ring_pub_ns = now_ns();
		struct ring_slot* rs = &ring->slots[slot];
		atomic_store_explicit(&rs->seq, 0, memory_order_relaxed);
		atomic_thread_fence(memory_order_release);
		memcpy((char*)ring + RING_HDR + slot * ring_slot_bytes, IOSurfaceGetBaseAddress(s), (size_t)stride * h);
		rs->time_ns = wall_ns(); rs->width = w; rs->height = h; rs->stride = stride;
		{ uint64_t age = submit_ns ? (now_ns() - submit_ns) / 1000 : 0; rs->age_us = age > 0xffffffffu ? 0xffffffffu : (uint32_t)age; }
		ring->width = w; ring->height = h; ring->stride = stride;
		D->ring_last_ns = now_ns(); D->ring_trimmed = false;
		atomic_store_explicit(&rs->seq, ++D->ring_frames, memory_order_release);
		atomic_store_explicit(&ring->latest, slot, memory_order_release);
		atomic_store_explicit(&ring->seq, D->ring_frames, memory_order_release);
		ring_woke(ring_wake((void*)&ring->seq));
		IOSurfaceUnlock(s, SIMFB_LOCK, NULL);
		// the file (display 1 only): at most every 2 s, from the ring; skipped when SIMFB_OUT is empty or "none"
		const char* fo = getenv("SIMFB_OUT");
		bool want_file = !fo || (fo[0] && strcmp(fo, "none") != 0);
		if (want_file && D == &disps[0] && now_ns() - file_last_ns >= 2000000000ull) file_from_ring();
		if (want_file && D == &disps[0] && !file_timer) {
			file_timer = dispatch_source_create(DISPATCH_SOURCE_TYPE_TIMER, 0, 0, dump_q);
			dispatch_source_set_timer(file_timer, dispatch_time(DISPATCH_TIME_NOW, 2 * NSEC_PER_SEC), 2 * NSEC_PER_SEC, 100 * NSEC_PER_MSEC);
			dispatch_source_set_event_handler(file_timer, ^{ if (now_ns() - file_last_ns >= 1900000000ull) file_from_ring(); });
			dispatch_resume(file_timer);
		}
	} else {   // no ring: every frame to the file, as before (display 1)
		if (D == &disps[0]) file_write(IOSurfaceGetBaseAddress(s), w, h, stride, seq);
		IOSurfaceUnlock(s, SIMFB_LOCK, NULL);
	}
	uint64_t dt = now_ns() - t0;
	if (ring) {
		pthread_mutex_lock(&gpu_lock);
		ring->st_submits = D->st_submits; ring->st_superseded = D->st_superseded; ring->st_watchdog = D->st_watchdog;
		ring->st_ready_at_submit = D->st_ready; ring->st_wait_ns = D->st_wait_ns; ring->st_wait_max_ns = D->st_wait_max_ns;
		pthread_mutex_unlock(&gpu_lock);
		ring->st_copied++; ring->st_copy_ns += dt; if (dt > ring->st_copy_max_ns) ring->st_copy_max_ns = dt;
	}
	if (seq == 1 || seq % 600 == 0) fprintf(stderr, "simfb: frame %llu %ux%u (display %u)\n", (unsigned long long)seq, w, h, D->id);
}

// x86Sim: GPU completion for presents. With CA's Metal renderer (host/metalhostd, X86SIM_METAL) the GPU may still be
// writing the surface when CA submits it: CA passes no fence to SFBSwapchainSwapAddSurface (both extra arguments are
// 0) and never calls SFBSwapchainAcquireSurfaceFence; on a Mac the host's GPU reads of the surface are ordered after
// the simulator's GPU writes by the driver (implicit IOSurface sync). Here we track it in-process: every
// MTLSimCommandBuffer committed in this process gets a completed handler (fired by MTLSimDriver when metalhostd/mtlvk
// report the GPU finished, after which the surface's shared pages hold the result). A present waits for every
// command buffer committed before SwapSubmit, then the surface is copied. Without Metal (software renderer) nothing
// is outstanding and the copy happens at once. A newer present supersedes an older one still waiting.
static uint64_t gpu_commits;            // command buffers committed so far (their seq: 1..gpu_commits)
static uint64_t gpu_outstanding[4096];  // seqs of committed, not yet completed command buffers (ring of slots)
static size_t gpu_noutstanding;
// x86Sim: presents waiting for the GPU are a FIFO of up to PRESENT_QUEUE (CA rotates 3 swapchain surfaces, so a
// surface isn't drawn into again until two newer presents are out). The single waiting slot of before dropped every
// present that came while the previous one still waited (GPU latency ~9 ms vs a 16 ms frame: up to 60% of the
// presents of a home-screen swipe). Only when the queue is full is the oldest dropped ("superseded").
static uint64_t present_ids;   // struct waiting's id: identifies a waiting present for its watchdog (a counter, unique)
static IMP orig_commit;
static uint64_t stat_waited, stat_immediate, stat_frames;

// The newest command buffer a present waited a second for in vain (present_watchdog): no present waits for it, or for one
// before it, again. One that never finishes held every later present, too, and while the app went on drawing none of them
// got to its own second, because newer ones took its place: the screen stood still.
static uint64_t gpu_given_up;

static bool gpu_finished(uint64_t after, uint64_t upto) {
	for (size_t i = 0; i < gpu_noutstanding; i++) if (gpu_outstanding[i] > after && gpu_outstanding[i] <= upto) return false;
	return true;
}
static bool gpu_done_upto(uint64_t target) { return gpu_finished(gpu_given_up, target); }
// x86Sim: scanout at the display's refresh. CA's SimDisplay does not wait for the swap callback (finished_update is
// the replaced buffer's seed), so presents came whenever CA rendered: up to ~94 a second while dragging, unevenly
// spaced. A present whose GPU work is done now waits for the next refresh slot after the previous publish (a display
// shows a frame at vsync); a newer ready present replaces one still waiting (counted as superseded). Frames that come
// slower than the refresh are published at once. SIMFB_HZ (default 60) sets the rate, 0 publishes immediately.
// isim pacing: this holds for dma-buf viewers (isim-view, the probes) too. They were sent every ready present at once,
// and the render server, which also renders a frame for a transaction between its refresh ticks, reached 150-182
// frames a second on a 120 Hz display (Godot's squash while touched: the game presented 120). Viewers' frames still cost
// no copy: dump writes the ring then only for a ring reader. Where the slots lie, and that no source gets through
// faster than the display: simfb_pace.h. Once the viewer has said enough of its display to know when it takes a frame
// (simfb_glass.h), each frame goes to one of its refreshes instead: simfb_aim.h.
static uint64_t vs_period_ns;
// x86Sim: SIMFB_FRAME_LOG names a file that gets a line for each present once its fate is known: "published", or "replaced"
// by a newer one, while it waited for its slot (ready) or for the GPU (ready 0); display, number, and when it was
// submitted, ready, due and sent, on now_ns's clock (0: never); the dma-buf FRAME it became (0: none). To judge the slots
// one needs the presents no viewer saw, too.
static void frame_log(struct disp* D, const char* fate, uint64_t id, uint64_t submitted, uint64_t ready, uint64_t due, uint64_t sent, uint64_t frame) {
	static FILE* f;
	static dispatch_once_t once;
	dispatch_once(&once, ^{
		const char* path = getenv("SIMFB_FRAME_LOG");
		if (path && *path && (f = fopen(path, "w"))) setvbuf(f, NULL, _IOLBF, 0);
	});
	if (f) fprintf(f, "%s %u %llu %llu %llu %llu %llu %llu\n", fate, D->id, (unsigned long long)id, (unsigned long long)submitted,
		(unsigned long long)ready, (unsigned long long)due, (unsigned long long)sent, (unsigned long long)frame);
}
static void vsync_fire(struct disp* D) {   // on dump_q
	pthread_mutex_lock(&gpu_lock);
	IOSurfaceRef s = D->vs_s; SFBSwapchainRef sc = D->vs_sc; uint64_t t0ns = D->vs_t0ns;
	D->vs_s = NULL; D->vs_sc = NULL; D->vs_armed = false;
	uint64_t id = D->vs_id, ready = D->vs_ready_ns, due = D->vs_slot_ns;
	simfb_pace_published(&D->vs_pace, ready, vs_period_ns);
	D->vs_aim.left_ns = now_ns();
	pthread_mutex_unlock(&gpu_lock);
	if (!s) return;
	uint64_t frame = D->dmabuf_seq, sent = now_ns();
	D->published = id;
	D->due_ns = due;
	dump(sc, s, t0ns); CFRelease(s); CFRelease(sc);
	D->due_ns = 0;
	frame_log(D, "published", id, t0ns, ready, due, sent, D->dmabuf_seq == frame ? 0 : D->dmabuf_seq);
}
static void present_fire_locked(struct disp* D, size_t i) {   // gpu_lock held: copy waiting present i (and drop it from the queue)
	struct waiting* present = D->present;
	SFBSwapchainRef sc = present[i].sc;
	IOSurfaceRef s = present[i].s;
	uint64_t t0ns = present[i].t0ns, id = present[i].id;
	if (!gpu_finished(present[i].after, present[i].target)) {
		if (D->recopy.s) { CFRelease(D->recopy.s); CFRelease(D->recopy.sc); }
		D->recopy = present[i];
		CFRetain(D->recopy.s); CFRetain(D->recopy.sc);
	}
	uint64_t w = now_ns() - present[i].t0ns;
	D->st_wait_ns += w; if (w > D->st_wait_max_ns) D->st_wait_max_ns = w;
	memmove(&present[i], &present[i + 1], (D->npresent - i - 1) * sizeof(present[0]));
	D->npresent--;
	stat_frames++;
	if (!vs_period_ns) {
		double f = simfb_hz();
		vs_period_ns = f > 0 ? (uint64_t)(1e9 / f) : 1;
	}
	if (vs_period_ns <= 1) {
		if (D->vs_s) { CFRelease(D->vs_s); CFRelease(D->vs_sc); D->vs_s = NULL; D->vs_sc = NULL; D->st_superseded++; }
		dispatch_async(dump_q, ^{ D->published = id; dump(sc, s, t0ns); CFRelease(s); CFRelease(sc); });
		return;
	}
	if (D->vs_s) {
		CFRelease(D->vs_s); CFRelease(D->vs_sc); D->st_superseded++;
		frame_log(D, "replaced", D->vs_id, D->vs_t0ns, D->vs_ready_ns, D->vs_slot_ns, 0, 0);
	}
	uint64_t now = now_ns();
	D->vs_s = s; D->vs_sc = sc; D->vs_t0ns = t0ns; D->vs_ready_ns = now; D->vs_id = id;
	if (!D->vs_armed) {
		D->vs_armed = true;
		uint64_t slot = simfb_pace_slot(&D->vs_pace, now, vs_period_ns), aimed = simfb_aim_slot(&D->vs_aim, &D->glass, now, vs_period_ns);
		uint64_t next = aimed ? aimed : slot;   // (the grid goes on, for when the deadline is no longer known)
		D->vs_slot_ns = next > now ? next : now;
		if (next <= now) dispatch_async(dump_q, ^{ vsync_fire(D); });
		else dispatch_after(dispatch_time(DISPATCH_TIME_NOW, (int64_t)(next - now)), dump_q, ^{ vsync_fire(D); });
	}
}
static void present_fire_ready_locked(struct disp* D) {   // in order: the oldest first, stop at the first not ready
	while (D->npresent && gpu_done_upto(D->present[0].target)) present_fire_locked(D, 0);
}
// GitHub #309: a present the watchdog copied with its GPU work still running is copied again once that work is done,
// if it is still the display's newest present. The first copy may have read the surface before the GPU (mtlvk's
// copy back from VRAM, at the end of the command buffer) wrote it, or while it did: the previous picture, or its top
// rows (the copy runs top-down, slower than the GPU's) with the new frame below. A screen that then stands still
// presents nothing more, so that copy stayed the ring's latest frame for every screenshot.
// It waits only for work committed since the display's present before, and not given up by the submit: other work may never come.
static void recopy_ready_locked(struct disp* D) {   // gpu_lock held
	if (!D->recopy.s || !gpu_finished(D->recopy.after, D->recopy.target)) return;
	struct waiting r = D->recopy;
	D->recopy.s = NULL; D->recopy.sc = NULL;
	if (r.id != D->last_present) { CFRelease(r.s); CFRelease(r.sc); return; }   // a newer present is published instead
	dispatch_async(dump_q, ^{
		if (D->published > r.id) { CFRelease(r.s); CFRelease(r.sc); return; }   // meanwhile one was: this would put the older picture back
		fprintf(stderr, "simfb: display %u: the GPU finished the present copied by the watchdog: copied again\n", D->id);
		D->ring_pub_ns = 0;   // not held back (lazy_hold) as a frame changed too soon after the last
		D->dmabuf_last_sent = false;   // the viewers have it, too: their compositor takes a buffer up again only when told
		dump(r.sc, r.s, r.t0ns);
		CFRelease(r.s); CFRelease(r.sc);
	});
}
static void gpu_completed(uint64_t seq) {
	pthread_mutex_lock(&gpu_lock);
	for (size_t i = 0; i < gpu_noutstanding; i++)
		if (gpu_outstanding[i] == seq) { gpu_outstanding[i] = gpu_outstanding[--gpu_noutstanding]; break; }
	for (int i = 0; i < ndisps; i++) { present_fire_ready_locked(&disps[i]); recopy_ready_locked(&disps[i]); }
	pthread_cond_broadcast(&present_cond);
	pthread_mutex_unlock(&gpu_lock);
}
// GitHub #309: implicit IOSurface sync from the committing side. A CPU reader's IOSurfaceLock waits while work
// counted for the surface before it is not done (host/iosurfaced: surf_work.h); metalhostd counts a command buffer only once its
// commit has come to it over MTLSimDriver's connection. backboardd does not wait for the command buffers that render
// a screenshot (CARenderServerRenderDisplay: XCUIScreen's, UIKit's snapshots) and answers at once, so the reader in the
// other process (testmanagerd) could lock the surface before metalhostd had counted anything: no wait, and the
// picture read before or while the GPU wrote it (the surface's old content, or its top rows; a new surface is black).
// So backboardd counts the surfaces its command buffers render to (the render passes' attachments, noted as the
// encoders are made) from its own commit until their completion reaches it.
static surf_work* our_work(void) {
	static surf_work* work;
	static dispatch_once_t once;
	dispatch_once(&once, ^{   // (without it, or without Metal, nothing waits)
		surf_work* t = surf_work_map(SURF_WORK_PATH);
		if (t && surf_work_begin(t, SURF_WORK_PATH, SURF_WORK_SIMFB)) work = t;
	});
	return work;
}
static char rt_key;   // associated object of a command buffer: the IOSurface ids it renders to (uint32, a CFData)
static IMP orig_render_enc, orig_prender_enc;
static id msg0(id o, const char* sel) {   // nil for nil or an object without that method
	SEL s = sel_registerName(sel);
	return o && class_respondsToSelector(object_getClass(o), s) ? ((id (*)(id, SEL))objc_msgSend)(o, s) : nil;
}
static void rt_note_tex(CFMutableDataRef d, id tex) {
	if (!tex) return;
	IOSurfaceRef sf = (IOSurfaceRef)msg0(tex, "iosurface");
	if (!sf) sf = (IOSurfaceRef)msg0(msg0(tex, "parentTexture"), "iosurface");   // a view of a surface's texture
	if (!sf) return;
	uint32_t sid = IOSurfaceGetID(sf);
	const uint32_t* v = (const uint32_t*)CFDataGetBytePtr(d);
	for (CFIndex i = 0, n = CFDataGetLength(d) / 4; i < n; i++) if (v[i] == sid) return;
	CFDataAppendBytes(d, (const UInt8*)&sid, sizeof(sid));
}
static void rt_note(id cb, id pass) {
	if (!pass || (!our_work() && !atomic_load(&release_gate.active))) return;
	CFMutableDataRef d = (CFMutableDataRef)objc_getAssociatedObject(cb, &rt_key);
	if (!d) {
		d = CFDataCreateMutable(NULL, 0);
		objc_setAssociatedObject(cb, &rt_key, (id)d, OBJC_ASSOCIATION_RETAIN);
		CFRelease(d);
	}
	id colors = msg0(pass, "colorAttachments");
	for (unsigned long i = 0; colors && i < 8; i++) {
		id a = ((id (*)(id, SEL, unsigned long))objc_msgSend)(colors, sel_registerName("objectAtIndexedSubscript:"), i);
		rt_note_tex(d, msg0(a, "texture"));
		rt_note_tex(d, msg0(a, "resolveTexture"));
	}
	const char* other[] = { "depthAttachment", "stencilAttachment" };
	for (int k = 0; k < 2; k++) {
		id a = msg0(pass, other[k]);
		rt_note_tex(d, msg0(a, "texture"));
		rt_note_tex(d, msg0(a, "resolveTexture"));
	}
}
static id hooked_render_enc(id self, SEL cmd, id pass) {
	rt_note(self, pass);
	return ((id (*)(id, SEL, id))orig_render_enc)(self, cmd, pass);
}
static id hooked_prender_enc(id self, SEL cmd, id pass) {
	rt_note(self, pass);
	return ((id (*)(id, SEL, id))orig_prender_enc)(self, cmd, pass);
}
static void hooked_commit(id self, SEL cmd) {
	surf_work* work = our_work();
	bool gate = atomic_load(&release_gate.active);
	CFDataRef rt = (work || gate) ? (CFDataRef)objc_getAssociatedObject(self, &rt_key) : NULL;
	// x86Sim: wait before marking the surface pending. dump_q must be free to lock it and read RELEASEs.
	if (gate && rt) {
		struct simfb_hold_stats st;
		const uint32_t* ids = (const uint32_t*)CFDataGetBytePtr(rt);
		size_t count = CFDataGetLength(rt) / sizeof(*ids);
		if (count && simfb_hold_wait(&release_gate, ids, count, &st) && st.waits % 600 == 1)
			fprintf(stderr, "simfb: %llu commits waited for dma-buf release (%.1f ms on average, %llu cut at %ld ms)\n",
				(unsigned long long)st.waits, st.wait_ns / 1e6 / st.waits, (unsigned long long)st.timeouts, release_gate.wait_ms);
	}
	if (work && rt && CFDataGetLength(rt) >= 4) {   // counted from now until the completion comes back
		CFMutableDataRef added = CFDataCreateMutableCopy(NULL, 0, rt);
		uint32_t* v = (uint32_t*)CFDataGetMutableBytePtr(added);
		for (CFIndex i = 0, n = CFDataGetLength(added) / 4; i < n; i++) v[i] = surf_work_add(work, SURF_WORK_SIMFB, v[i]);
		void (^u)(id) = ^(id cb) {
			const uint32_t* w = (const uint32_t*)CFDataGetBytePtr(added);
			for (CFIndex i = 0, n = CFDataGetLength(added) / 4; i < n; i++) surf_work_done(work, SURF_WORK_SIMFB, w[i]);
			CFRelease(added);
		};
		((void (*)(id, SEL, void (^)(id)))objc_msgSend)(self, sel_registerName("addCompletedHandler:"), u);
	}
	pthread_mutex_lock(&gpu_lock);
	uint64_t seq = ++gpu_commits;
	if (gpu_noutstanding < sizeof(gpu_outstanding) / sizeof(gpu_outstanding[0])) gpu_outstanding[gpu_noutstanding++] = seq;
	pthread_mutex_unlock(&gpu_lock);
	void (^h)(id) = ^(id cb) { gpu_completed(seq); };
	((void (*)(id, SEL, void (^)(id)))objc_msgSend)(self, sel_registerName("addCompletedHandler:"), h);
	((void (*)(id, SEL))orig_commit)(self, cmd);
}
// x86Sim: under a lock. Each display's swapchain calls SwapBegin on its own thread, so on a two-display device
// (iPhone Duo) two threads got past an unlocked `done` together: the second found hooked_commit already added,
// method_setImplementation returned it as the "original", and every commit recursed into itself until the stack
// overflowed (backboardd SIGSEGV right after both swapchains were made, GitHub issue #2).
static void gpu_hook(void) {   // MTLSimDriver may load after us: retried at every SwapBegin until found
	static pthread_mutex_t hook_lock = PTHREAD_MUTEX_INITIALIZER;
	static _Atomic bool done;
	if (done) return;
	pthread_mutex_lock(&hook_lock);
	Class c = done ? Nil : objc_getClass("MTLSimCommandBuffer");
	if (!c) { pthread_mutex_unlock(&hook_lock); return; }
	done = true;
	SEL sel = sel_registerName("commit");
	Method m = class_getInstanceMethod(c, sel);   // inherited from Metal's _MTLCommandBuffer
	IMP cur = m ? method_getImplementation(m) : NULL;
	if (cur && cur != (IMP)hooked_commit) {
		orig_commit = cur;
		// override on MTLSimCommandBuffer only (class_addMethod), so other _MTLCommandBuffer subclasses keep theirs
		if (!class_addMethod(c, sel, (IMP)hooked_commit, method_getTypeEncoding(m))) {
			IMP prev = method_setImplementation(class_getInstanceMethod(c, sel), (IMP)hooked_commit);
			if (prev != (IMP)hooked_commit) orig_commit = prev;
		}
		fprintf(stderr, "simfb: presents wait for GPU completion of MTLSimCommandBuffers\n");
	}
	// the surfaces a command buffer renders to, for hooked_commit's counts (GitHub #309)
	struct { const char* sel; IMP hook; IMP* orig; } enc[] = {
		{ "renderCommandEncoderWithDescriptor:", (IMP)hooked_render_enc, &orig_render_enc },
		{ "parallelRenderCommandEncoderWithDescriptor:", (IMP)hooked_prender_enc, &orig_prender_enc },
	};
	for (size_t k = 0; k < sizeof(enc) / sizeof(enc[0]); k++) {
		SEL es = sel_registerName(enc[k].sel);
		Method em = class_getInstanceMethod(c, es);
		IMP ecur = em ? method_getImplementation(em) : NULL;
		if (!ecur || ecur == enc[k].hook) continue;
		*enc[k].orig = ecur;
		if (!class_addMethod(c, es, enc[k].hook, method_getTypeEncoding(em))) {
			IMP prev = method_setImplementation(class_getInstanceMethod(c, es), enc[k].hook);
			if (prev != enc[k].hook) *enc[k].orig = prev;
		}
	}
	pthread_mutex_unlock(&hook_lock);
}
// Work that a present has waited 1 s for (e.g. mtlvk died and completions never come) is given up: the presents that wait
// for nothing else are copied, this one if it is still there and those after it.
static void present_watchdog(uint64_t target) {
	dispatch_after(dispatch_time(DISPATCH_TIME_NOW, NSEC_PER_SEC), dump_q, ^{
		pthread_mutex_lock(&gpu_lock);
		if (!gpu_done_upto(target)) {
			fprintf(stderr, "simfb: a present waited 1 s for the GPU (%zu command buffers outstanding): no longer waited for\n", gpu_noutstanding);
			gpu_given_up = target;
			for (int i = 0; i < ndisps; i++) {
				size_t waiting = disps[i].npresent;
				present_fire_ready_locked(&disps[i]);
				disps[i].st_watchdog += waiting - disps[i].npresent;
			}
			pthread_cond_broadcast(&present_cond);
		}
		pthread_mutex_unlock(&gpu_lock);
	});
}

EXPORT bool SFBSwapchainSwapSubmit(SFBSwapchainRef sc, CFErrorRef* e) {
	IOSurfaceRef s = sc->pending;
	sc->pending = NULL;
	if (s) {
		static dispatch_once_t once;
		dispatch_once(&once, ^{ dump_q = dispatch_queue_create("simfb.dump", DISPATCH_QUEUE_SERIAL); });
		CFRetain(sc);
		struct disp* D = sc->d ?: &disps[0];
		struct waiting* present = D->present;
		pthread_mutex_lock(&gpu_lock);
		D->st_submits++;
		if (D->npresent == PRESENT_QUEUE) {   // full: the oldest is dropped
			CFRelease(present[0].s); CFRelease(present[0].sc); D->st_superseded++;
			frame_log(D, "replaced", present[0].id, present[0].t0ns, 0, 0, 0, 0);
			memmove(&present[0], &present[1], (D->npresent - 1) * sizeof(present[0]));
			D->npresent--;
		}
		uint64_t id = ++present_ids, target = gpu_commits;
		D->last_present = id;
		// Its second copy, if it needs one, waits for what was committed since the present before: if that one's work is lost, it
		// is given up only later. With nothing new committed it may show the same surface again, and waits for the same work.
		// Work that has been given up doesn't count, unless there is no other: then it is this one's, and may still be done.
		if (target != D->last_target) { D->last_after = D->last_target; D->last_target = target; }
		uint64_t after = D->last_after < gpu_given_up && gpu_given_up < target ? gpu_given_up : D->last_after;
		present[D->npresent++] = (struct waiting){ sc, s, after, target, id, now_ns() };
		present_fire_ready_locked(D);
		bool now = D->npresent == 0;
		if (now) { stat_immediate++; D->st_ready++; } else stat_waited++;
		if ((stat_immediate + stat_waited) % 600 == 1)
			fprintf(stderr, "simfb: %llu presents waited for the GPU, %llu were ready at submit; %llu copied\n",
				(unsigned long long)stat_waited, (unsigned long long)stat_immediate, (unsigned long long)stat_frames);
		pthread_mutex_unlock(&gpu_lock);
		if (!now) present_watchdog(target);
	}
	SFBSwapchainCallback cb = sc->cb;
	void* ctx = sc->cb_context;
	dispatch_queue_t q = sc->cb_queue ?: dispatch_get_global_queue(QOS_CLASS_USER_INTERACTIVE, 0);
	sc->cb = NULL;
	if (cb) {
		uint64_t now = mach_absolute_time();
		CFRetain(sc);
		double hz = simfb_hz();
		uint64_t period_ns = hz > 0.0 ? (uint64_t)(1e9 / hz) : 16666666ull;
		static mach_timebase_info_data_t cb_tb;
		if (!cb_tb.denom) mach_timebase_info(&cb_tb);
		uint64_t period_ticks = cb_tb.numer ? (period_ns * cb_tb.denom / cb_tb.numer) : period_ns;
		dispatch_async(q, ^{
			cb(NULL, sc, now, now + period_ticks, ctx);
			Block_release(cb);
			CFRelease(sc);
		});
	}
	return true;
}
EXPORT bool SFBSwapchainSwapCancel(SFBSwapchainRef sc, CFErrorRef* e) {
	if (sc->pending) { CFRelease(sc->pending); sc->pending = NULL; }
	return true;
}
