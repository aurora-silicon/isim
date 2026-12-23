// x86Sim MetalCoverage: buffers and blit encoders.
#import "mtlcov.h"
#include <objc/runtime.h>
#include <sys/mman.h>
#include <mach/mach.h>

MC_TEST(buffer, storage_modes, "MTLDevice newBufferWithLength:options:;MTLDevice newBufferWithBytes:length:options:;"
        "MTLBuffer contents;MTLBuffer length;MTLResource storageMode;MTLResource cpuCacheMode;MTLResource resourceOptions;"
        "MTLResource label;MTLResource allocatedSize") {
	uint32_t src[256];
	for (int i = 0; i < 256; i++) src[i] = i * 2654435761u;
	id<MTLBuffer> a = [dev newBufferWithBytes:src length:sizeof src options:MTLResourceStorageModeShared];
	id<MTLBuffer> wc = [dev newBufferWithLength:4096 options:MTLResourceStorageModeShared | MTLResourceCPUCacheModeWriteCombined];
	id<MTLBuffer> p = [dev newBufferWithLength:4096 options:MTLResourceStorageModePrivate];
	MC_NOTNIL(a, nil); MC_NOTNIL(wc, nil); MC_NOTNIL(p, nil);
	MC_CHECK(!memcmp(a.contents, src, sizeof src), @"newBufferWithBytes contents");
	MC_CHECK(a.length == sizeof src && a.storageMode == MTLStorageModeShared && p.storageMode == MTLStorageModePrivate, @"modes");
	MC_CHECK(wc.cpuCacheMode == MTLCPUCacheModeWriteCombined, @"cpuCacheMode %lu", (unsigned long)wc.cpuCacheMode);
	MC_CHECK(p.contents == NULL, @"private buffer has contents");
	a.label = @"a";
	MC_CHECK([a.label isEqual:@"a"], @"label %@", a.label);
	MC_CLIENT_CHECK(a.allocatedSize >= a.length, @"allocatedSize %lu (MTLSimResource answers 0)", (unsigned long)a.allocatedSize);
	return MC_PASS;
}

// Private buffers up to the longest the device states, written and read at their ends by the GPU; a longer one is nil, and
// the device works on. Only sizes a third of the working set holds are made: the phone needs memory for the rest. Nor is
// one that leaves the host under 4 GB, where the app's runner says what the host has free (MTLCOV_FREE_MB).
MC_TEST(buffer, largest, "MTLDevice maxBufferLength;MTLDevice newBufferWithLength:options:") {
	const NSUInteger max = dev.maxBufferLength, room = (NSUInteger)(dev.recommendedMaxWorkingSetSize / 3);
	const NSUInteger ns[] = { 64ul << 20, 300ul << 20, 1ul << 30, max - 4096, max };
	const char* mb = getenv("MTLCOV_FREE_MB");
	const NSUInteger free = mb ? strtoul(mb, NULL, 10) << 20 : 0;
	[detail appendFormat:@"longest %lu MB, made", (unsigned long)(max >> 20)];
	for (int i = 0; i < 6; i++) @autoreleasepool {  // each gone before the next
		const BOOL over = i == 5;
		const NSUInteger n = over ? max + 4096 : ns[i];
		if (!over && (n > max || n > room || (mb && n + (4ul << 30) > free))) {
			[detail appendFormat:@" (not %lu MB)", (unsigned long)(n >> 20)];
			continue;
		}
		id<MTLBuffer> b = [dev newBufferWithLength:n options:MTLResourceStorageModePrivate], r = mc_buf(dev, 32);
		if (over) { MC_CHECK(!b, @"a buffer of %lu bytes, past the longest", (unsigned long)n); break; }
		MC_CHECK(b && b.length == n, @"no buffer of %lu bytes", (unsigned long)n);
		id<MTLCommandBuffer> cb = [mc_queue(dev) commandBuffer];
		id<MTLBlitCommandEncoder> be = [cb blitCommandEncoder];
		[be fillBuffer:b range:NSMakeRange(0, 16) value:0x11 + i];
		[be fillBuffer:b range:NSMakeRange(n - 16, 16) value:0x51 + i];
		[be copyFromBuffer:b sourceOffset:0 toBuffer:r destinationOffset:0 size:16];
		[be copyFromBuffer:b sourceOffset:n - 16 toBuffer:r destinationOffset:16 size:16];
		[be endEncoding];
		NSString* e = mc_run(cb);
		MC_CHECK(!e, @"%lu bytes: %@", (unsigned long)n, e);
		for (int k = 0; k < 32; k++) MC_CHECK(((uint8_t*)r.contents)[k] == (k < 16 ? 0x11 : 0x51) + i, @"%lu bytes: byte %d is %#x", (unsigned long)n, k, ((uint8_t*)r.contents)[k]);
		[detail appendFormat:@" %lu MB", (unsigned long)(n >> 20)];
	}
	id<MTLBuffer> after = [dev newBufferWithBytes:"after" length:6 options:MTLResourceStorageModeShared];
	MC_CHECK(after && !strcmp(after.contents, "after"), @"no buffer after the refused one");
	return MC_PASS;
}

// currentAllocatedSize while a heap's answer is slow (its size comes from metalhostd): another thread still frees a buffer.
// The slow answer is played here: -size waits until the other thread's buffer is gone.
static dispatch_semaphore_t g_freed;
static BOOL g_stuck;
static IMP g_heap_size;
static NSUInteger slow_size(id self, SEL s) {
	if (g_freed) {
		dispatch_semaphore_t freed = g_freed;
		g_freed = nil;
		id<MTLDevice> dev = [(id<MTLHeap>)self device];
		dispatch_async(dispatch_get_global_queue(QOS_CLASS_USER_INITIATED, 0), ^{
			@autoreleasepool { __unused id<MTLBuffer> b = [dev newBufferWithLength:4096 options:MTLResourceStorageModeShared]; }
			dispatch_semaphore_signal(freed);
		});
		g_stuck = dispatch_semaphore_wait(freed, dispatch_time(DISPATCH_TIME_NOW, 5ll * NSEC_PER_SEC)) != 0;
	}
	return ((NSUInteger (*)(id, SEL))g_heap_size)(self, s);
}
MC_TEST(buffer, allocated_slow_heap, "MTLDevice currentAllocatedSize") {
	MTLHeapDescriptor* d = [MTLHeapDescriptor new];
	d.size = 1 << 20; d.storageMode = MTLStorageModePrivate;
	id<MTLHeap> h = [dev newHeapWithDescriptor:d];
	MC_CHECK(h, @"no heap");
	Method m = class_getInstanceMethod(object_getClass(h), @selector(size));
	g_heap_size = method_setImplementation(m, (IMP)slow_size);
	g_freed = dispatch_semaphore_create(0);
	NSUInteger total = dev.currentAllocatedSize;
	g_freed = nil;
	method_setImplementation(m, g_heap_size);
	MC_CHECK(!g_stuck, @"no thread could free a buffer while currentAllocatedSize waited for a heap");
	MC_CHECK(total >= h.size, @"total %lu, heap %lu", (unsigned long)total, (unsigned long)h.size);
	return MC_PASS;
}

// What the device says is allocated, which an app that streams its textures reads against recommendedMaxWorkingSetSize:
// it follows buffers, textures and heaps as they come and go, and counts a view or a heap's resource once.
MC_TEST(buffer, allocated_total, "MTLDevice currentAllocatedSize;MTLResource allocatedSize;MTLHeap size") {
	const NSUInteger mb = 1 << 20;
	NSUInteger before = dev.currentAllocatedSize, with, views, heaped;
	@autoreleasepool {
		id<MTLBuffer> b = [dev newBufferWithLength:4 * mb options:MTLResourceStorageModePrivate];
		MTLTextureDescriptor* td = [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:MTLPixelFormatRGBA8Unorm width:1024 height:1024 mipmapped:NO];
		td.storageMode = MTLStorageModePrivate;
		id<MTLTexture> t = [dev newTextureWithDescriptor:td];
		MC_CHECK(b.allocatedSize >= 4 * mb && b.allocatedSize < 5 * mb && t.allocatedSize >= 4 * mb && t.allocatedSize < 6 * mb,
			@"buffer %lu texture %lu", (unsigned long)b.allocatedSize, (unsigned long)t.allocatedSize);
		with = dev.currentAllocatedSize;
		id<MTLTexture> v = [t newTextureViewWithPixelFormat:MTLPixelFormatRGBA8Unorm];
		MC_NOTNIL(v, nil);
		views = dev.currentAllocatedSize;
		MTLHeapDescriptor* hd = [MTLHeapDescriptor new];
		hd.size = 8 * mb; hd.storageMode = MTLStorageModePrivate;
		id<MTLHeap> h = [dev newHeapWithDescriptor:hd];
		id<MTLBuffer> hb = [h newBufferWithLength:mb options:MTLResourceStorageModePrivate];
		MC_NOTNIL(hb, nil);
		heaped = dev.currentAllocatedSize;
		b = nil; t = nil; v = nil; hb = nil; h = nil;
	}
	NSUInteger after = dev.currentAllocatedSize;
	[detail appendFormat:@"before %lu, buffer and texture %lu, view %lu, heap %lu, after %lu", (unsigned long)before, (unsigned long)with,
		(unsigned long)views, (unsigned long)heaped, (unsigned long)after];
	MC_CHECK(with >= before + 7 * mb && with < before + 11 * mb,  // earlier tests' objects may go meanwhile
		 @": buffer and texture not counted");
	MC_CHECK(views < with + mb, @": the view is counted");
	MC_CHECK(heaped + 64 * 1024 >= views + 8 * mb && heaped < views + 9 * mb, @": the heap is not counted once");
	MC_CHECK(after < before + mb, @": freed objects are still counted");
	return MC_PASS;
}

// setPurgeableState: answers the state from before the call. The table is an M3 Max's (metal2vulkan's recordings
// heap-purgeable-states and resource-purgeable-states): from a new object's NonVolatile to `from`, then to `to`.
// A heap's buffer and a small one of the device's cannot be purged and stay NonVolatile.
static NSString* purgeable(BOOL can, NSUInteger (^make_set)(BOOL fresh, MTLPurgeableState s)) {
	static const MTLPurgeableState all[] = { MTLPurgeableStateNonVolatile, MTLPurgeableStateVolatile, MTLPurgeableStateEmpty };
	for (int f = 0; f < 3; f++) for (int t = 0; t < 3; t++) {
		NSUInteger non = MTLPurgeableStateNonVolatile, from = all[f], to = all[t];
		// Volatile does not bring an Empty object's contents back
		NSUInteger after = from == MTLPurgeableStateEmpty && to == MTLPurgeableStateVolatile ? MTLPurgeableStateEmpty : to;
		NSUInteger want[4] = { non, non, can ? from : non, can ? after : non };
		NSUInteger got[4] = { make_set(YES, MTLPurgeableStateKeepCurrent), make_set(NO, from), make_set(NO, to), make_set(NO, MTLPurgeableStateKeepCurrent) };
		if (memcmp(want, got, sizeof want))
			return [NSString stringWithFormat:@"%lu then %lu: %lu %lu %lu %lu, not %lu %lu %lu %lu", (unsigned long)from, (unsigned long)to,
				(unsigned long)got[0], (unsigned long)got[1], (unsigned long)got[2], (unsigned long)got[3],
				(unsigned long)want[0], (unsigned long)want[1], (unsigned long)want[2], (unsigned long)want[3]];
	}
	return nil;
}
MC_TEST(buffer, purgeable_states, "MTLResource setPurgeableState:;MTLHeap setPurgeableState:") {
	MTLTextureDescriptor* td = [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:MTLPixelFormatRGBA8Unorm width:64 height:64 mipmapped:NO];
	td.storageMode = MTLStorageModePrivate;
	MTLHeapDescriptor* hd = [MTLHeapDescriptor new];
	hd.size = 1 << 20; hd.storageMode = MTLStorageModePrivate;
	__block id<MTLHeap> h = nil;
	__block id<MTLResource> r = nil;
	NSString* e = purgeable(YES, ^NSUInteger(BOOL fresh, MTLPurgeableState s) {
		if (fresh) r = [dev newTextureWithDescriptor:td];
		return [r setPurgeableState:s];
	});
	MC_CHECK(!e, @"a texture, %@", e);
	e = purgeable(YES, ^NSUInteger(BOOL fresh, MTLPurgeableState s) {
		if (fresh) h = [dev newHeapWithDescriptor:hd];
		return [h setPurgeableState:s];
	});
	MC_CHECK(!e, @"a heap, %@", e);
	e = purgeable(NO, ^NSUInteger(BOOL fresh, MTLPurgeableState s) {
		if (fresh) { h = [dev newHeapWithDescriptor:hd]; r = [h newBufferWithLength:4096 options:MTLResourceStorageModePrivate]; }
		return [r setPurgeableState:s];
	});
	MC_CHECK(!e, @"a heap's buffer, %@", e);
	e = purgeable(NO, ^NSUInteger(BOOL fresh, MTLPurgeableState s) {
		if (fresh) r = [dev newBufferWithLength:4096 options:MTLResourceStorageModeShared];
		return [r setPurgeableState:s];
	});
	MC_CHECK(!e, @"a buffer of 4096 bytes, %@", e);
	return MC_PASS;
}

// What a cache of textures does: a texture it may lose is Volatile, and when it is wanted again the answer to
// NonVolatile says whether it has to be drawn anew. While it does not say Empty, the contents have to be there.
MC_TEST(buffer, purgeable_contents, "MTLResource setPurgeableState:") {
	id<MTLTexture> t = mc_tex(dev, MTLPixelFormatRGBA8Unorm, 64, 64, MTLTextureUsageShaderRead);
	uint32_t* px = malloc(64 * 64 * 4);
	for (int i = 0; i < 64 * 64; i++) px[i] = 0xff000000u | (uint32_t)i;
	[t replaceRegion:MTLRegionMake2D(0, 0, 64, 64) mipmapLevel:0 withBytes:px bytesPerRow:256];
	[t setPurgeableState:MTLPurgeableStateVolatile];
	MTLPurgeableState was = [t setPurgeableState:MTLPurgeableStateNonVolatile];
	uint32_t* got = calloc(64 * 64, 4);
	[t getBytes:got bytesPerRow:256 fromRegion:MTLRegionMake2D(0, 0, 64, 64) mipmapLevel:0];
	BOOL same = !memcmp(px, got, 64 * 64 * 4);
	free(px); free(got);
	MC_CHECK(was == MTLPurgeableStateVolatile || was == MTLPurgeableStateEmpty, @"Volatile came back as %lu", (unsigned long)was);
	MC_CHECK(was == MTLPurgeableStateEmpty || same, @"the contents are gone and the state is %lu", (unsigned long)was);
	[detail appendFormat:@"state %lu, contents %s", (unsigned long)was, same ? "kept" : "lost"];
	// nothing is under pressure in this test: a texture that was drawn a moment ago is not lost
	MC_CHECK(was == MTLPurgeableStateVolatile, @": told to draw it again");
	return MC_PASS;
}

// over vm_allocate'd pages. (posix_memalign'd pages crash Apple's simulator client itself, on a Mac too:
// xpc_shmem_create_readonly traps on malloc memory.)
MC_TEST(buffer, no_copy, "MTLDevice newBufferWithBytesNoCopy:length:options:deallocator:") {
	size_t len = 16384;
	vm_address_t va = 0;
	MC_CHECK(vm_allocate(mach_task_self(), &va, len, VM_FLAGS_ANYWHERE) == KERN_SUCCESS, @"vm_allocate");
	void* mem = (void*)va;
	memset(mem, 0x5a, len);
	__block BOOL freed = NO;
	@autoreleasepool {
		id<MTLBuffer> b = [dev newBufferWithBytesNoCopy:mem length:len options:MTLResourceStorageModeShared
		                                    deallocator:^(void* p, NSUInteger l) { vm_deallocate(mach_task_self(), (vm_address_t)p, l); freed = YES; }];
		MC_NOTNIL(b, nil);
		MC_CHECK(b.contents == mem, @"contents %p is not the caller's %p", b.contents, mem);
		// the GPU writes the caller's pages
		id<MTLCommandBuffer> cb = [mc_queue(dev) commandBuffer];
		id<MTLBlitCommandEncoder> be = [cb blitCommandEncoder];
		[be fillBuffer:b range:NSMakeRange(4096, 4096) value:0xa5];
		[be endEncoding];
		NSString* e = mc_run(cb);
		MC_CHECK(!e, @"%@", e);
		uint8_t* p = mem;
		MC_CHECK(p[0] == 0x5a && p[4096] == 0xa5 && p[8191] == 0xa5 && p[8192] == 0x5a, @"bytes %02x %02x %02x %02x",
			p[0], p[4096], p[8191], p[8192]);
	}
	for (int i = 0; i < 200 && !freed; i++) usleep(10000);
	MC_CHECK(freed, @"deallocator never ran");
	return MC_PASS;
}

// the same over mmap'd pages (no_copy uses posix_memalign memory, as apps often do)
MC_TEST(buffer, no_copy_mmap, "MTLDevice newBufferWithBytesNoCopy:length:options:deallocator:") {
	size_t len = 16384;
	void* mem = mmap(NULL, len, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANON, -1, 0);
	MC_CHECK(mem != MAP_FAILED, @"mmap");
	memset(mem, 0x5a, len);
	id<MTLBuffer> b = [dev newBufferWithBytesNoCopy:mem length:len options:MTLResourceStorageModeShared deallocator:nil];
	MC_NOTNIL(b, nil);
	id<MTLCommandBuffer> cb = [mc_queue(dev) commandBuffer];
	id<MTLBlitCommandEncoder> be = [cb blitCommandEncoder];
	[be fillBuffer:b range:NSMakeRange(4096, 4096) value:0xa5];
	[be endEncoding];
	NSString* e = mc_run(cb);
	MC_CHECK(!e, @"%@", e);
	uint8_t* p = mem;
	MC_CHECK(p[0] == 0x5a && p[4096] == 0xa5 && p[8192] == 0x5a, @"bytes %02x %02x %02x", p[0], p[4096], p[8192]);
	return MC_PASS;
}

MC_TEST(buffer, gpu_address, "MTLBuffer gpuAddress") {
	MC_CLAIM([dev supportsFamily:MTLGPUFamilyMetal3]);
	id<MTLBuffer> a = mc_buf(dev, 4096), b = mc_buf(dev, 4096);
	uint64_t ga = a.gpuAddress, gb = b.gpuAddress;
	[detail appendFormat:@"%#llx %#llx ", ga, gb];
	MC_CHECK(ga && gb && ga != gb, @"addresses");
	return MC_PASS;
}

MC_TEST(blit, copies, "MTLCommandBuffer blitCommandEncoder;MTLBlitCommandEncoder copyFromBuffer:sourceOffset:toBuffer:destinationOffset:size:;"
        "MTLBlitCommandEncoder fillBuffer:range:value:;MTLCommandEncoder endEncoding;MTLCommandEncoder label;MTLCommandEncoder device") {
	id<MTLBuffer> a = mc_buf(dev, 65536), b = mc_buf(dev, 65536);
	uint8_t* pa = a.contents;
	for (int i = 0; i < 65536; i++) pa[i] = (uint8_t)(i * 7);
	id<MTLCommandBuffer> cb = [mc_queue(dev) commandBuffer];
	id<MTLBlitCommandEncoder> be = [cb blitCommandEncoder];
	be.label = @"blit";
	[be copyFromBuffer:a sourceOffset:100 toBuffer:b destinationOffset:4 size:30000];
	[be fillBuffer:b range:NSMakeRange(40000, 1000) value:0xee];
	[be endEncoding];
	NSString* e = mc_run(cb);
	MC_CHECK(!e, @"%@", e);
	uint8_t* pb = b.contents;
	MC_CHECK(!memcmp(pb + 4, pa + 100, 30000), @"copy");
	MC_CHECK(pb[40000] == 0xee && pb[40999] == 0xee && pb[41000] == 0 && pb[3] == 0, @"fill/edges");
	return MC_PASS;
}

MC_TEST(blit, buffer_texture, "MTLBlitCommandEncoder copyFromBuffer:sourceOffset:sourceBytesPerRow:sourceBytesPerImage:sourceSize:toTexture:destinationSlice:destinationLevel:destinationOrigin:;"
        "MTLBlitCommandEncoder copyFromTexture:sourceSlice:sourceLevel:sourceOrigin:sourceSize:toBuffer:destinationOffset:destinationBytesPerRow:destinationBytesPerImage:;"
        "MTLBlitCommandEncoder copyFromTexture:sourceSlice:sourceLevel:sourceOrigin:sourceSize:toTexture:destinationSlice:destinationLevel:destinationOrigin:;"
        "MTLBlitCommandEncoder copyFromTexture:toTexture:") {
	MTLTextureDescriptor* d = [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:MTLPixelFormatRGBA8Unorm width:32 height:32 mipmapped:NO];
	d.storageMode = MTLStorageModePrivate;
	id<MTLTexture> t1 = [dev newTextureWithDescriptor:d], t2 = [dev newTextureWithDescriptor:d], t3 = [dev newTextureWithDescriptor:d];
	id<MTLBuffer> src = mc_buf(dev, 32 * 32 * 4), dst = mc_buf(dev, 32 * 32 * 4);
	uint32_t* s = src.contents;
	for (int i = 0; i < 32 * 32; i++) s[i] = 0x01000000u * (i & 0xff) + i;
	id<MTLCommandBuffer> cb = [mc_queue(dev) commandBuffer];
	id<MTLBlitCommandEncoder> be = [cb blitCommandEncoder];
	[be copyFromBuffer:src sourceOffset:0 sourceBytesPerRow:128 sourceBytesPerImage:4096 sourceSize:MTLSizeMake(32, 32, 1)
	         toTexture:t1 destinationSlice:0 destinationLevel:0 destinationOrigin:MTLOriginMake(0, 0, 0)];
	[be copyFromTexture:t1 sourceSlice:0 sourceLevel:0 sourceOrigin:MTLOriginMake(0, 0, 0) sourceSize:MTLSizeMake(32, 32, 1)
	          toTexture:t2 destinationSlice:0 destinationLevel:0 destinationOrigin:MTLOriginMake(0, 0, 0)];
	[be copyFromTexture:t2 toTexture:t3];
	[be copyFromTexture:t3 sourceSlice:0 sourceLevel:0 sourceOrigin:MTLOriginMake(0, 0, 0) sourceSize:MTLSizeMake(32, 32, 1)
	           toBuffer:dst destinationOffset:0 destinationBytesPerRow:128 destinationBytesPerImage:4096];
	[be endEncoding];
	NSString* e = mc_run(cb);
	MC_CHECK(!e, @"%@", e);
	MC_CHECK(!memcmp(src.contents, dst.contents, 4096), @"round trip through three private textures differs");
	return MC_PASS;
}

MC_TEST(blit, mipmaps, "MTLBlitCommandEncoder generateMipmapsForTexture:") {
	MTLTextureDescriptor* d = [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:MTLPixelFormatRGBA8Unorm width:64 height:64 mipmapped:YES];
	d.storageMode = MTLStorageModeShared;
	id<MTLTexture> t = [dev newTextureWithDescriptor:d];
	MC_CHECK(t.mipmapLevelCount == 7, @"levels %lu", (unsigned long)t.mipmapLevelCount);
	uint32_t* px = malloc(64 * 64 * 4);
	for (int i = 0; i < 64 * 64; i++) px[i] = (i & 1) ? 0xff0000ffu : 0xff00ff00u;  // alternating red / green columns
	[t replaceRegion:MTLRegionMake2D(0, 0, 64, 64) mipmapLevel:0 withBytes:px bytesPerRow:256];
	free(px);
	id<MTLCommandBuffer> cb = [mc_queue(dev) commandBuffer];
	id<MTLBlitCommandEncoder> be = [cb blitCommandEncoder];
	[be generateMipmapsForTexture:t];
	[be endEncoding];
	NSString* e = mc_run(cb);
	MC_CHECK(!e, @"%@", e);
	uint32_t v = 0;
	[t getBytes:&v bytesPerRow:4 fromRegion:MTLRegionMake2D(0, 0, 1, 1) mipmapLevel:6];
	int r = v & 0xff, g = (v >> 8) & 0xff;
	MC_CHECK(v != 0, @"level 6 never written");
	// an iPhone's GPU box-filters (~(128,128,0)); the iOS simulator (Apple's, on a Mac too) keeps one texel
	MC_CLIENT_CHECK(abs(r - 128) < 8 && abs(g - 128) < 8, @"1x1 level %08x, want ~ (128,128,0): unfiltered", v);
	return MC_PASS;
}

MC_TEST(blit, optimize_and_misc, "MTLBlitCommandEncoder optimizeContentsForGPUAccess:;MTLBlitCommandEncoder optimizeContentsForCPUAccess:;"
        "MTLBlitCommandEncoder updateFence:;MTLBlitCommandEncoder waitForFence:;MTLCommandEncoder pushDebugGroup:;"
        "MTLCommandEncoder popDebugGroup;MTLCommandEncoder insertDebugSignpost:") {
	id<MTLTexture> t = mc_tex(dev, MTLPixelFormatRGBA8Unorm, 16, 16, MTLTextureUsageShaderRead);
	id<MTLFence> f = [dev newFence];
	id<MTLCommandBuffer> cb = [mc_queue(dev) commandBuffer];
	id<MTLBlitCommandEncoder> be = [cb blitCommandEncoder];
	[be pushDebugGroup:@"g"];
	[be insertDebugSignpost:@"s"];
	[be optimizeContentsForGPUAccess:t];
	[be optimizeContentsForCPUAccess:t];
	[be updateFence:f];
	[be popDebugGroup];
	[be endEncoding];
	be = [cb blitCommandEncoder];
	[be waitForFence:f];
	[be endEncoding];
	NSString* e = mc_run(cb);
	MC_CHECK(!e, @"%@", e);
	return MC_PASS;
}
