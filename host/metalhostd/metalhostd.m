// x86Sim: metalhostd -- the Metal simulator service of our iOS-simulator device (Darling side).
//
// Does what MTLSimDriverHost.xpc / CoreSimulator's SimMetalHost do on a Mac: loads the runtime's own
// MTLSimImplementation and hands it a listener (init_with_xpc_connection). MTLSimImplementation then serves
// the apps' MTLSimDriver connections (handshake, buffers, serialized object commands and command buffers)
// and replays them on MTLCreateSystemDefaultDevice() -- which in this process is libvkmtl's VKMTLDevice
// (vkmtl.m), forwarding to mtlvk on Vulkan.
//
// Service names: the MTLSimDriver client looks up "com.apple.metal.simulator.<progname>" first and then
// "com.apple.metal.simulator". The launchd job (core mksimdevice.rs, X86SIM_METAL) lists the names it
// owns as MachServices; X86SIM_METAL_NAMES (comma-separated) tells us which ones to listen on. Keeping the
// generic name unregistered keeps system processes (backboardd, SpringBoard: CoreAnimation) on their
// software renderer while only opted-in processes get a device.
#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#import <xpc/xpc.h>
#import <dlfcn.h>
#import <objc/message.h>
#import <objc/runtime.h>
#include <sys/socket.h>
#include <sys/un.h>
#include <sys/mman.h>
#include <errno.h>
#include <signal.h>
#include <libkern/OSCacheControl.h>
#include "vkmtl_client.h"
#include "simshim_tilestream.h"
#include "vkmtl_places.h"

// marked unavailable on iOS in the SDK, but libxpc in the simulator runtime has it (MTLSimDriverHost's peer
// listener API needs the XPC-service bootstrap we don't have)
extern xpc_connection_t x86_xpc_connection_create_mach_service(const char* name, dispatch_queue_t q, uint64_t flags)
	__asm__("_xpc_connection_create_mach_service");

extern id<MTLDevice> VKMTLCreateSystemDefaultDevice(void);
extern NSArray* VKMTLCopyAllDevices(void);
extern int VKMTLRebind(const char* image_name_part, void* real, void* ours);
extern void VKMTLSocketAddress(struct sockaddr_un* a);
extern uint32_t VKMTLFormatHolds(MTLTextureDescriptor* d);
extern int VKMTLTileSample(uint64_t ask, uint64_t* sample);
// This thread works for that app from now on. Returns the one before.
extern vkmtl_client* VKMTLClientEnter(vkmtl_client* client);
extern void VKMTLClientGone(vkmtl_client* client);

extern pid_t x86_xpc_connection_get_pid(xpc_connection_t c) __asm__("_xpc_connection_get_pid");
extern void x86_xpc_dictionary_get_audit_token(xpc_object_t e, audit_token_t* token) __asm__("_xpc_dictionary_get_audit_token");
extern int proc_pidinfo(int pid, int flavor, uint64_t arg, void* buffer, int size);  // <libproc.h> is not in the iOS SDK
extern int proc_name(int pid, void* buffer, uint32_t size);

// x86Sim: a program that outlived the metalhostd it was talking to (killed, or gone with mtlvk). libxpc brings its next
// message to this one, which has none of the program's objects. So the message is refused:
// - deleteObject, which has no answer, is dropped: the object is gone anyway. The connection stays, as cancelling it would
//   throw away what the program sent right after, unseen: maybe a command buffer that it waits for.
//   For any other message the connection is cancelled.
// - A program that waits for the answer gets an error, and MTLSimDriver aborts it ("Connection to SimMetalHost ... was
//   lost"). It is started again and has Metal, or software drawing.
// - A program that sent a message without an answer learns nothing. backboardd sent a command buffer that way, waited for its
//   end, and the screen was frozen until the phone was started again. So such a program is ended here
//   (vkmtl_refused_ends, vkmtl_client.h). This is meant for a program whose second connection said hello and found no
//   application, too: what it sent is lost just the same.
// - Only the sender itself: the message's audit token has its pid and the pid's version, which a later process with the
//   same pid does not have.
// tvOS and watchOS have no guard while metalhostd serves (see patch_entry): there the screen can freeze as before.
static uint32_t pid_version(pid_t pid) {  // 0: no such process
	struct { uint8_t uuid[16]; uint64_t id, parent; int32_t version, parent_version; uint64_t reserved[2]; } of = { 0 };
	enum { UNIQUE_IDENTIFIER = 17 };  // PROC_PIDUNIQIDENTIFIERINFO
	return proc_pidinfo(pid, UNIQUE_IDENTIFIER, 0, &of, sizeof of) == (int)sizeof of ? (uint32_t)of.version : 0;
}
static bool refuse(xpc_connection_t r, xpc_object_t e) {  // whether the connection is cancelled
	const uint64_t type = xpc_dictionary_get_uint64(e, "messageType");
	audit_token_t token = { { 0 } };
	x86_xpc_dictionary_get_audit_token(e, &token);
	const pid_t pid = (pid_t)token.val[5];
	xpc_object_t answer = xpc_dictionary_create_reply(e);  // NULL: the sender waits for none
	const bool waits = answer != NULL;
	if (!waits && type == VKMTL_DELETE_OBJECT) return false;
	const pid_t peer = x86_xpc_connection_get_pid(r);
	xpc_connection_cancel(r);
	if (answer) xpc_release(answer);
	if (waits) return true;
	char name[64] = "";
	proc_name(pid, name, sizeof name);
	const bool ends = vkmtl_refused_ends(type, waits, pid, peer, getpid(), token.val[7], pid_version(pid));
	const int failed = ends && kill(pid, SIGKILL) ? errno : 0;
	fprintf(stderr, "metalhostd: pid %d (%s) would wait forever for its refused messageType %llu: %s\n", pid, name, type,
		!ends ? "not ended, as it is gone or another process sent it" : failed ? strerror(failed) : "ended, so that it starts again");
	return true;
}

#define RT_MTLSIMIMPL "/System/Library/PrivateFrameworks/MTLSimImplementation.framework/MTLSimImplementation"

#if defined(__arm64__)
// x86Sim (Speed 9, arm64 runtime only; the frozen x86 path is not built with this): iOS 27's MTLSimImplementation
// keeps a per-connection context { u32; dispatch_queue_t; shared_ptr<MTLSimApplicationContext> } and sets the app
// pointer (+0x10) only in the connection's init message ("connectionType"). A secondary connection's init names its
// primary's "processRef"; when MTLSimGlobalContext has no application for it, the pointer stays NULL and the next
// command (deleteObject, newObjectCommand_DEPRECATED, ...) reads through it: metalhostd SIGSEGV (guest NULL read in
// MTLSimImplementation) and every client loses Metal. Instead such a message is refused (refuse, above) and logged.
static void (*real_set_event_handler)(xpc_connection_t, xpc_handler_t);
// x86Sim: whose work it is, and when an app is gone (vkmtl_client.h). An app's process is gone, however it ended, or has
// let go of its device: then its connections end, and each one's last event is XPC_ERROR_CONNECTION_INVALID.
// MTLSimImplementation lets go of the app's objects at the last one; its command buffers are ended here before that.
static xpc_handler_t for_client(xpc_handler_t h) {
	__block vkmtl_client* client = vkmtl_client_new();
	return Block_copy(^(xpc_object_t e) {
		const bool ended = e == XPC_ERROR_CONNECTION_INVALID;
		if (ended) VKMTLClientGone(client);
		else if (client && !client->pid && xpc_get_type(e) == XPC_TYPE_DICTIONARY) {
			xpc_connection_t r = xpc_dictionary_get_remote_connection(e);
			if (r) {
				client->pid = x86_xpc_connection_get_pid(r);
				client->found = client->pid > 0 && (kill(client->pid, 0) == 0 || errno != ESRCH);
			}
		}
		vkmtl_client* before = VKMTLClientEnter(client);
		h(e);
		VKMTLClientEnter(before);
		if (ended) { vkmtl_client_release(client); client = NULL; }
	});
}
// what MTLSimImplementation hands to a worker (message 51) it does for the same app
static void (*real_handoff_reply)(xpc_object_t, dispatch_queue_t, dispatch_block_t);
static void client_handoff_reply(xpc_object_t e, dispatch_queue_t q, dispatch_block_t work) {
	vkmtl_client* now = VKMTLClientEnter(NULL);
	VKMTLClientEnter(now);
	vkmtl_client* client = vkmtl_client_retain(now);
	real_handoff_reply(e, q, ^{
		vkmtl_client* before = VKMTLClientEnter(client);
		work();
		VKMTLClientEnter(before);
		vkmtl_client_release(client);
	});
}
// x86Sim: simshim's ask whether mtlvk holds an ETC2 or EAC texture's descriptor directly (host/simshim/compat/simshim.c,
// shim_etc_ask): a dictionary with x86simFormatHolds on a connection of simshim's own, which never sends an init. It is
// answered here, before MTLSimImplementation, which knows no such message, from mtlvk's FMT_HOLDS (VKMTLFormatHolds).
// An older metalhostd cancels the connection instead (below), which simshim takes as "decode".
static void answer_format_holds(xpc_connection_t r, xpc_object_t e) {
	MTLTextureDescriptor* d = [MTLTextureDescriptor new];
	d.textureType = (MTLTextureType)xpc_dictionary_get_uint64(e, "textureType");
	d.pixelFormat = (MTLPixelFormat)xpc_dictionary_get_uint64(e, "pixelFormat");
	d.width = MAX(xpc_dictionary_get_uint64(e, "width"), 1);
	d.height = MAX(xpc_dictionary_get_uint64(e, "height"), 1);
	d.depth = MAX(xpc_dictionary_get_uint64(e, "depth"), 1);
	d.resourceOptions = (MTLResourceOptions)xpc_dictionary_get_uint64(e, "resourceOptions");
	d.usage = (MTLTextureUsage)xpc_dictionary_get_uint64(e, "usage");
	uint32_t holds = VKMTLFormatHolds(d);
	[d release];
	xpc_object_t reply = r ? xpc_dictionary_create_reply(e) : NULL;
	if (!reply) return;
	xpc_dictionary_set_uint64(reply, "x86simFormatHolds", holds);
	xpc_connection_send_message(r, reply);
	xpc_release(reply);
}
// simshim's ask for the imageblockSampleLength of a tile pipeline it just had made (host/simshim/compat/simshim_tile.m,
// XT_ASK_SAMPLE), on that connection too. No key in the reply: no such pipeline.
static void answer_tile_sample(xpc_connection_t r, xpc_object_t e) {
	uint64_t sample = 0;
	const int found = VKMTLTileSample(xpc_dictionary_get_uint64(e, XT_ASK_SAMPLE), &sample);
	xpc_object_t reply = r ? xpc_dictionary_create_reply(e) : NULL;
	if (!reply) return;
	if (found) xpc_dictionary_set_uint64(reply, XT_ASK_SAMPLE, sample);
	xpc_connection_send_message(r, reply);
	xpc_release(reply);
}
// x86Sim: an app's pipelines side by side. MTLSimDriver asks for each pipeline with message 12, which MTLSimImplementation
// answers on the connection's own queue: one after the other for a whole app, also when several of its threads ask at once.
// Message 51 is the same request with the same answer, given from a worker queue of MTLSimImplementation's own, one for
// each request (docs/protocols/METAL.md); MTLSimDriver sends it for shared event waits only. The thread that asks waits for
// its answer either way, so what it does next still comes after its pipeline. Those with a completion handler come from
// several threads too (libsimshim, simshim_pipelines.m).
// No more than VKMTL_PLACES do so at once (vkmtl_places.h says why). The others keep message 12.
//
// A server aborts at a message it does not know, so all of them keep 12 where this runtime's does not answer 51. MTLSimDriver
// finds that out from its MTLSerializer, which knows it from the version the server says it has. That version is the
// runtime's own MTLDeserializerVersion, so the same question can be asked here. What it cannot tell is that the message still
// has the number 51: it has in iOS 26.5 and 27.3.
static bool g_server_async;
static bool server_async(void) {
	const uint32_t* version = dlsym(RTLD_DEFAULT, "MTLDeserializerVersion");
	Class serializer = objc_getClass("MTLSerializer");
	SEL init = sel_registerName("initWithDevice:deserializerGeneratesResourceRefs:deserializerVersion:");
	SEL asks = sel_registerName("supportsAsyncWithReply");
	if (!version || !serializer || !class_respondsToSelector(serializer, init) || !class_respondsToSelector(serializer, asks))
		return false;
	id s = class_createInstance(serializer, 0);
	s = ((id (*)(id, SEL, id, BOOL, uint32_t))objc_msgSend)(s, init, nil, *version > 1, *version);
	const bool yes = s && ((BOOL (*)(id, SEL))objc_msgSend)(s, asks);
	((void (*)(id, SEL))objc_msgSend)(s, sel_registerName("release"));
	return yes;
}
enum { XMS_ASK = 12, XMS_ASK_ON_WORKER = 51 };
static vkmtl_places g_places;
// The message E holds a place until it is freed.
static void hold_place(xpc_object_t e) {
	static const char any;
	dispatch_data_t data = dispatch_data_create(&any, 1, NULL, ^{ vkmtl_place_give(&g_places); });
	xpc_object_t place = xpc_data_create_with_dispatch_data(data);
	xpc_dictionary_set_value(e, "x86simPlace", place);
	xpc_release(place);
	dispatch_release(data);
}
static void pipeline_on_worker(xpc_object_t e) {
	if (!g_server_async || xpc_dictionary_get_uint64(e, "messageType") != XMS_ASK) return;
	size_t n = 0;
	const void* command = xpc_dictionary_get_data(e, "command", &n);
	if (!vkmtl_makes_pipeline(vkmtl_operation(command, n))) return;
	const int place = vkmtl_place_take(&g_places);
	if (place == 1) {
		hold_place(e);
		xpc_dictionary_set_uint64(e, "messageType", XMS_ASK_ON_WORKER);
	} else if (place < 0) {
		fprintf(stderr, "metalhostd: %d pipelines are being made at once, no more: until all are done, others wait for the ones before them\n",
			VKMTL_PLACES);
	}
}
static void guarded_set_event_handler(xpc_connection_t c, xpc_handler_t h) {
	xpc_handler_t hc = for_client(h);  // MRC: kept for the connection's lifetime
	__block bool dropped = false;      // a message, which the log says once for each connection
	real_set_event_handler(c, ^(xpc_object_t e) {
		if (xpc_get_type(e) != XPC_TYPE_DICTIONARY) { hc(e); return; }
		xpc_connection_t r = xpc_dictionary_get_remote_connection(e);
		if (xpc_dictionary_get_value(e, "x86simFormatHolds")) { answer_format_holds(r, e); return; }
		if (xpc_dictionary_get_value(e, XT_ASK_SAMPLE)) { answer_tile_sample(r, e); return; }
		void** ctx = r ? (void**)xpc_connection_get_context(r) : NULL;
		const bool init = xpc_dictionary_get_value(e, "connectionType") != NULL;
		if (ctx && !ctx[2] && !init) {
			const pid_t pid = x86_xpc_connection_get_pid(r);  // (before the connection is cancelled)
			const bool cancelled = refuse(r, e);
			if (cancelled || !dropped)
				fprintf(stderr, "metalhostd: pid %d messageType %llu on a connection without an application context: %s\n", pid,
					xpc_dictionary_get_uint64(e, "messageType"), cancelled ? "cancelled" : "dropped");
			dropped |= !cancelled;
			return;
		}
		pipeline_on_worker(e);
		hc(e);
		if (init && ctx && !ctx[2])
			fprintf(stderr, "metalhostd: pid %d init (connectionType %lld, processRef %llu) found no application\n",
				x86_xpc_connection_get_pid(r), xpc_dictionary_get_int64(e, "connectionType"), xpc_dictionary_get_uint64(e, "processRef"));
	});
}

// x86Sim Platforms 1: tvOS / watchOS have MTLSimImplementation and MetalSerializer in the dyld shared cache, where their
// calls into Metal branch straight to it: no GOT entry for VKMTLRebind, which found 0. Their device then came from the
// real MTLCreateSystemDefaultDevice: MTLSimDriver connecting to com.apple.metal.simulator, i.e. to this process, which
// waited on itself (and backboardd's CoreAnimation on it: no frame ever). Here the entry points themselves become a jump
// to ours ("ldr x16, #8; br x16; .quad ours"), in this process only (the cache's text is a private mapping).
static int patch_entry(void* fn, void* ours) {
	if (!fn || !ours) return 0;
	// whole 16 KiB pages (the shared cache maps its regions on 16 KiB boundaries): a native arm64 Linux host (Apple silicon) refuses a
	// 4 KiB-aligned mprotect. Kept executable while written: another thread may run code on the page natively.
	uintptr_t page = (uintptr_t)fn & ~(uintptr_t)16383, plen = (((uintptr_t)fn + 16 + 16383) & ~(uintptr_t)16383) - page;
	if (mprotect((void*)page, plen, PROT_READ | PROT_WRITE | PROT_EXEC) != 0) {
		fprintf(stderr, "metalhostd: cannot make %p writable: %d\n", fn, errno);
		return 0;
	}
	uint32_t* w = (uint32_t*)fn;
	w[0] = 0x58000050u;  // ldr x16, #8
	w[1] = 0xd61f0200u;  // br x16
	memcpy(&w[2], &ours, sizeof(ours));
	mprotect((void*)page, plen, PROT_READ | PROT_EXEC);
	sys_icache_invalidate(fn, 16);
	return 1;
}
#endif

int main(int argc, char** argv) {
	(void)argc; (void)argv;
	setvbuf(stderr, NULL, _IOLBF, 0);
	@autoreleasepool {
		void* impl = dlopen(RT_MTLSIMIMPL, RTLD_NOW);
		if (!impl) { fprintf(stderr, "metalhostd: dlopen MTLSimImplementation: %s\n", dlerror()); return 1; }
		void (*init_with_xpc_connection)(xpc_connection_t, uint64_t, uint64_t) = dlsym(impl, "init_with_xpc_connection");
		if (!init_with_xpc_connection) { fprintf(stderr, "metalhostd: no init_with_xpc_connection\n"); return 1; }
		// MTLSimImplementation (and MetalSerializer) get their device from MTLCreateSystemDefaultDevice: ours
		int n = 0;
		void* real_create = dlsym(RTLD_DEFAULT, "MTLCreateSystemDefaultDevice");
		void* real_all = dlsym(RTLD_DEFAULT, "MTLCopyAllDevices");
		const char* images[] = { "MTLSimImplementation", "MetalSerializer", NULL };
		for (int i = 0; images[i]; i++) {
			n += VKMTLRebind(images[i], real_create, (void*)VKMTLCreateSystemDefaultDevice);
			n += VKMTLRebind(images[i], real_all, (void*)VKMTLCopyAllDevices);
		}
		fprintf(stderr, "metalhostd: %d device entry points rebound\n", n);
#if defined(__arm64__)
		if (n == 0) {  // Platforms 1: cache-resident MTLSimImplementation (tvOS / watchOS), see patch_entry
			n = patch_entry(real_create, (void*)VKMTLCreateSystemDefaultDevice) + patch_entry(real_all, (void*)VKMTLCopyAllDevices);
			fprintf(stderr, "metalhostd: %d device entry points patched (MTLSimImplementation in the shared cache)\n", n);
		}
		real_handoff_reply = dlsym(RTLD_DEFAULT, "xpc_dictionary_handoff_reply");
		if (!real_handoff_reply || !VKMTLRebind("MTLSimImplementation", real_handoff_reply, (void*)client_handoff_reply))
			fprintf(stderr, "metalhostd: an app that is killed while it waits for an event keeps its memory until the wait's limit\n");
		real_set_event_handler = dlsym(RTLD_DEFAULT, "xpc_connection_set_event_handler");
		const int guards = VKMTLRebind("MTLSimImplementation", real_set_event_handler, (void*)guarded_set_event_handler);
		fprintf(stderr, "metalhostd: %d connection handler guards\n", guards);
		if (guards) {  // before the first client: nothing reads it yet
			g_server_async = server_async();
			fprintf(stderr, "metalhostd: an app's pipelines are made %s\n", g_server_async ? "side by side" :
				"one after the other: this runtime's Metal server does not say that it answers asynchronous requests");
		}
#endif

		const char* names_env = getenv("X86SIM_METAL_NAMES");
		NSArray* names = [@(names_env ?: "com.apple.metal.simulator") componentsSeparatedByString:@","];
		id<MTLDevice> dev = VKMTLCreateSystemDefaultDevice();
		if (!dev) {
			// x86Sim: no mtlvk (not started, or it died): keep the service names but refuse every client's first
			// message, so MTLSimDriver reports no device and CoreAnimation/apps use their software paths instead of
			// waiting on a service that never answers. mtlvk is looked for again every 10 s; when it is back we exit
			// and launchd starts a serving metalhostd on the next lookup (processes already running stay software).
			fprintf(stderr, "metalhostd: no device (is mtlvk running?): refusing clients\n");
			for (NSString* name in names) {
				if (!name.length) continue;
				xpc_connection_t l = x86_xpc_connection_create_mach_service(name.UTF8String, dispatch_get_main_queue(), XPC_CONNECTION_MACH_SERVICE_LISTENER);
				if (!l) continue;
				xpc_connection_set_event_handler(l, ^(xpc_object_t peer) {
					if (xpc_get_type(peer) == XPC_TYPE_CONNECTION) {
						xpc_connection_set_event_handler(peer, ^(xpc_object_t e) {
							if (xpc_get_type(e) == XPC_TYPE_DICTIONARY) refuse(peer, e);
						});
						xpc_connection_resume(peer);
					}
				});
				xpc_connection_resume(l);
			}
			dispatch_source_t t = dispatch_source_create(DISPATCH_SOURCE_TYPE_TIMER, 0, 0, dispatch_get_main_queue());
			dispatch_source_set_timer(t, dispatch_time(DISPATCH_TIME_NOW, 10 * NSEC_PER_SEC), 10 * NSEC_PER_SEC, NSEC_PER_SEC);
			dispatch_source_set_event_handler(t, ^{
				struct sockaddr_un a;
				VKMTLSocketAddress(&a);
				int s = socket(AF_UNIX, SOCK_STREAM, 0);
				if (connect(s, (struct sockaddr*)&a, sizeof(a)) == 0) { fprintf(stderr, "metalhostd: mtlvk is back, restarting\n"); _exit(0); }
				close(s);
			});
			dispatch_resume(t);
			fprintf(stderr, "metalhostd: CFRunLoopRun (refusing)\n");
			CFRunLoopRun();
			return 0;
		}
		uint64_t registryID = dev.registryID;

		for (NSString* name in names) {
			if (!name.length) continue;
			xpc_connection_t l = x86_xpc_connection_create_mach_service(name.UTF8String, dispatch_get_main_queue(), XPC_CONNECTION_MACH_SERVICE_LISTENER);
			if (!l) { fprintf(stderr, "metalhostd: cannot listen on %s\n", name.UTF8String); continue; }
			init_with_xpc_connection(l, registryID, 0);
			fprintf(stderr, "metalhostd: serving %s (device \"%s\", registryID %#llx)\n", name.UTF8String, dev.name.UTF8String, registryID);
		}
		// x86Sim: CFRunLoopRun keeps the main thread draining the main queue. dispatch_main's
		// pthread_exit parks the A64 JIT main thread in a way that can leave XPC peer handlers
		// unserved (mtlprobe hung in MTLCreateSystemDefaultDevice). Same for the refuse path above.
		fprintf(stderr, "metalhostd: CFRunLoopRun\n");
		CFRunLoopRun();
	}
	return 0;
}
