// x86Sim: sparse mapping changes from libsimshim to metalhostd, through Apple's MTLSimDriver.
//
// MTLSimDriver makes no resource state encoder (-[MTLSimCommandBuffer resourceStateCommandEncoder] reports a failure
// and returns nil) and MetalSerializer encodes no mapping change, so libsimshim carries each one in a compute encoder
// of the same command buffer that never dispatches (a Metal 4 queue's in a command buffer of its own on the queue's
// Metal 3 queue, simshim_mtl4.m). The encoder names every object an op reaches with useResource:usage: (textures and
// buffers) or useHeap: (heaps), then sends the ops with setBytes:length:atIndex: at VKMTL_SPARSE_CARRIER_INDEX: a
// vkmtl_sparse_carrier_head and head.count vkmtl_sparse_carrier_op, at most VKMTL_SPARSE_CARRIER_MAX_OPS a call
// (MetalSerializer copies a compute setBytes into a staging buffer and sends a setBuffers command, so metalhostd reads
// the carrier from setBytes and setBuffer at the index alike). An op names an object by its use index: the n-th object
// the encoder named so far, counting from 0, each object of useResources:count:usage: / useHeaps:count: in turn.
// metalhostd ends the compute encoder on the wire, sends each op as VKMTL_C_SPARSE_TEXTURE / _BUFFER
// (vkmtl_proto.h), and begins the encoder again. The ops of one encoder run in order.
#ifndef VKMTL_SPARSE_CARRIER_H
#define VKMTL_SPARSE_CARRIER_H

#include <stdint.h>

#define VKMTL_SPARSE_CARRIER_INDEX 30
#define VKMTL_SPARSE_CARRIER_MAGIC 0x53525053u   // 'SPRS'
#define VKMTL_SPARSE_CARRIER_VERSION 1u
#define VKMTL_SPARSE_CARRIER_NONE 0xffffffffu    // no object
#define VKMTL_SPARSE_CARRIER_MAX_OPS 31u

enum {
	// a mapping change libsimshim refused (its stderr says why): metalhostd fails the command buffer, as for any op it
	// cannot carry, so none of the work after it runs on other memory than the app's
	VKMTL_SPARSE_OP_REFUSED = 0,
	// updateTextureMapping(s) (Metal 3, heap NONE: the texture's own sparse heap hands out pages) or
	// MTL4UpdateSparseTextureMappingOperation (heap: the placement heap, NONE for an unmap; page: heapOffset)
	VKMTL_SPARSE_OP_TEXTURE_UPDATE = 1,
	// MTL4CopySparseTextureMappingOperation: source -> target
	VKMTL_SPARSE_OP_TEXTURE_COPY = 2,
	// moveTextureMappingsFromTexture:...: source -> target
	VKMTL_SPARSE_OP_TEXTURE_MOVE = 3,
	// updateTextureMapping:mode:indirectBuffer:indirectBufferOffset: (source: the indirect buffer, which holds Apple's
	// MTLMapIndirectBufferFormat at the offset: u32 numMappings, then that many MTLMapIndirectArguments)
	VKMTL_SPARSE_OP_TEXTURE_INDIRECT = 4,
	// MTL4UpdateSparseBufferMappingOperation (heap: the placement heap, NONE for an unmap)
	VKMTL_SPARSE_OP_BUFFER_UPDATE = 5,
	// MTL4CopySparseBufferMappingOperation: source -> target
	VKMTL_SPARSE_OP_BUFFER_COPY = 6,
};

typedef struct {
	uint32_t magic, version, count, pad;
} vkmtl_sparse_carrier_head;

typedef struct {
	uint32_t kind;                 // VKMTL_SPARSE_OP_*
	uint32_t mode;                 // MTLSparseTextureMappingMode (0 map, 1 unmap)
	uint32_t target, source, heap; // use indices (VKMTL_SPARSE_CARRIER_NONE: none)
	uint32_t level, slice;         // the target's (texture ops)
	uint32_t srcLevel, srcSlice;   // the source's (texture copy and move)
	uint32_t pad;
	uint64_t region[6];            // tiles: x, y, z, w, h, d (texture: the target's, of copy and move the source's;
	                               // buffer: start, count of the target's, of copy the source's)
	uint64_t origin[3];            // tiles: the target's origin of a texture copy or move; buffer copy: origin[0]
	                               // is the target's first tile (destinationOffset)
	uint64_t page;                 // the heap's page of the first tile (MTL4 heapOffset), ~0 for none
	uint64_t indirectOffset;       // indirect: the offset in the source buffer
} vkmtl_sparse_carrier_op;

_Static_assert(sizeof(vkmtl_sparse_carrier_op) == 128, "carrier op is 128 bytes");
_Static_assert(sizeof(vkmtl_sparse_carrier_head) + VKMTL_SPARSE_CARRIER_MAX_OPS * sizeof(vkmtl_sparse_carrier_op) <= 4096,
               "one setBytes call");


// A sparse texture's tiles and mip tail, as libsimshim reports them (sparseTileSize*, firstMipmapInTail,
// tailSizeInBytes), metalhostd sends them, and mtlvk checks them against the device (its VkSparseImageMemoryRequirements;
// a mismatch refuses the texture). Apple's GPU lays a twiddled texture out in 16 KiB tiles: the largest
// power-of-two block of blocks that fills 16 KiB, wider than tall when not square (64x64 four-byte texels, 64x32
// eight-byte ones). A level is mappable tile by tile while it is at least one such tile on both axes; the levels
// from the first smaller one on are the device's mip tail, laid out together (the power-of-two miptree of the AGX
// layout: each level rounded up to powers of two and to 64 bytes) and mapped whole, per slice. A page larger than
// 16 KiB maps a block of 2x2 (64 KiB) or 4x4 (256 KiB) tiles, the texture's tile at that page; a level that holds
// whole 16 KiB tiles but not whole pages is in Metal's tail, which then maps those levels' 16 KiB tiles (each level
// in turn, rows of tiles in order) and the device's tail after them, in that many pages.
// in: bytesPerBlock (texel or compressed block; times sampleCount), blockW, blockH (texels a block covers),
//     width, height (level 0, texels), levels, pageSize (16384, 65536 or 262144), compressed (block-compressed),
//     type3D (MTLTextureType3D: its tiles are one slice deep).
// out: tileW, tileH (texels, at pageSize), firstMipmapInTail, tailBytes (one slice's tail, whole pages), and the
//     device's part: deviceFirst (its first tail level, at most levels) and deviceTail (one slice's, 16 KiB-aligned).
// Returns 0, or a reason the device cannot hold the texture as Metal maps it: a 3D texture's mip tail (the
// device's is a tail per slice of level 0, Apple's one per slice of the tail's first level).
typedef struct {
	uint32_t tileW, tileH, firstMipmapInTail, deviceFirst;
	uint64_t tailBytes, deviceTail;
} vkmtl_sparse_layout;

static inline unsigned vkmtl_sparse_log2_up(uint64_t v) {
	unsigned l = 0;
	while ((1ull << l) < v) l++;
	return l;
}

static inline const char* vkmtl_sparse_layout_of(uint32_t bytesPerBlock, uint32_t blockW, uint32_t blockH,
                                                 uint64_t width, uint64_t height, uint32_t levels, uint32_t pageSize,
                                                 int compressed, int type3D, vkmtl_sparse_layout* out) {
	if (!bytesPerBlock || (bytesPerBlock & (bytesPerBlock - 1)) || bytesPerBlock > 256 || !blockW || !blockH || !levels)
		return "a texel size that is not a power of two up to 256 bytes";
	if (pageSize != 16384 && pageSize != 65536 && pageSize != 262144) return "page size not 16, 64 or 256 KiB";
	// the 16 KiB tile, in blocks: 2^n blocks, the wider axis taking the odd power of two
	unsigned n = vkmtl_sparse_log2_up(16384 / bytesPerBlock);
	uint64_t tw = 1ull << ((n + 1) / 2), th = 1ull << (n / 2);
	unsigned grow = vkmtl_sparse_log2_up(pageSize / 16384) / 2;   // 64 KiB: 2x2 tiles, 256 KiB: 4x4
	out->tileW = (uint32_t)((tw << grow) * blockW);
	out->tileH = (uint32_t)((th << grow) * blockH);
	uint64_t wel = (width + blockW - 1) / blockW, hel = (height + blockH - 1) / blockH;
	// the first level smaller than a 16 KiB tile, and than the page's; the 16 KiB tiles of the levels between
	unsigned pot = 0, potPage = 0;
	uint64_t mid = 0;
	for (uint64_t pw = width, ph = height;; pot++) {
		uint64_t we = (pw + blockW - 1) / blockW, he = (ph + blockH - 1) / blockH;
		if (we < tw || he < th) break;
		if (we >= (tw << grow) && he >= (th << grow) && potPage == pot) potPage++;
		else if (pot < levels) mid += ((we + tw - 1) / tw) * ((he + th - 1) / th) * 16384;
		pw = pw > 1 ? pw >> 1 : 1;
		ph = ph > 1 ? ph >> 1 : 1;
	}
	uint32_t first = pot < levels ? pot : levels;
	out->deviceFirst = first;
	out->firstMipmapInTail = potPage < levels ? potPage : levels;
	out->tailBytes = out->deviceTail = 0;
	if (out->firstMipmapInTail == levels) return 0;
	if (type3D) return "a 3D texture with a mip tail";
	if (first < levels) {
		uint64_t potw, poth;
		if (compressed) {
			potw = (1ull << vkmtl_sparse_log2_up(wel)) >> first;
			poth = (1ull << vkmtl_sparse_log2_up(hel)) >> first;
		} else {
			potw = 1ull << vkmtl_sparse_log2_up(wel >> first ? wel >> first : 1);
			poth = 1ull << vkmtl_sparse_log2_up(hel >> first ? hel >> first : 1);
		}
		uint64_t bytes = 0;
		for (uint32_t l = first; l < levels; l++) {
			if (!potw) potw = 1;
			if (!poth) poth = 1;
			bytes = (bytes + (uint64_t)bytesPerBlock * potw * poth + 63) & ~63ull;
			potw >>= 1;
			poth >>= 1;
		}
		out->deviceTail = (bytes + 16383) & ~16383ull;
	}
	out->tailBytes = (mid + out->deviceTail + pageSize - 1) / pageSize * pageSize;
	return 0;
}

#endif
