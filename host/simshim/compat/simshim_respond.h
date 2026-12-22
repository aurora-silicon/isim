// x86Sim: the public Metal methods whose live implementation in the simulator runtime is still Apple's stub, which
// libsimshim hides from -respondsToSelector: (simshim_respond.c). Our own list, written from apicov-gaps.txt
// (tests/metal/coverage): a method there that "raises" (its only body is -doesNotRecognizeSelector:, Metal's abstract
// _MTL* methods) or "aborts" (it always ends in MTLReportFailure, "not supported in the simulator") answers YES to
// -respondsToSelector: in Apple's runtime, so an app that asks before it calls still dies. Here it answers NO while the
// class still runs that stub; once libsimshim (or anything else) installs a real implementation the answer is YES again,
// with no edit here. A method that raises or aborts only on some paths (apicov's "guarded" and "aborts-if": an
// attributeStride setter, -accelerationStructureSizesWithDescriptor:, -minimumLinearTextureAlignmentForPixelFormat:
// with a format the device lacks) is implemented and stays YES.
// Each entry names the class whose own method is the stub (apicov-gaps.txt's "raises on <class>" / "aborts on <class>"),
// so it covers every subclass that inherits it: the render encoder of a parallel encoder as well as the app's own.
// tests/metal/native/test_respond.py keeps this table and apicov-gaps.txt in step; test_apicov.py checks it against the
// runtime. Header-only so mtlprobe (tests/metal/mtlprobe.m, features respond) and the host tests build it too.
#ifndef SIMSHIM_RESPOND_H
#define SIMSHIM_RESPOND_H
#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

struct shim_resp_stub {
	const char* cls;   // the class whose own method is the stub
	const char* sel;
	char kind;         // 'r': raises (only -doesNotRecognizeSelector:); 'a': aborts (always MTLReportFailure)
	const char* why;   // NULL: a line of apicov-gaps.txt; else why it is here without one
};

// apicov-gaps.txt lists required methods; an optional one an app can only call after it asks
#define SHIM_RESP_OPTIONAL "optional in its protocol: apicov-gaps.txt lists required methods, and an app asks before it calls"

static const struct shim_resp_stub shim_resp_stubs[] = {
	// tile shading and imageblocks: the mesh and imageblock lane implements these
	{ "MTLSerializerRenderCommandEncoder", "dispatchThreadsPerTile:", 'r', NULL },
	{ "MTLSerializerRenderCommandEncoder", "setThreadgroupMemoryLength:offset:atIndex:", 'r', NULL },
	{ "MTLSerializerRenderCommandEncoder", "setTileBuffer:offset:atIndex:", 'r', NULL },
	{ "MTLSerializerRenderCommandEncoder", "setTileBufferOffset:atIndex:", 'r', NULL },
	{ "MTLSerializerRenderCommandEncoder", "setTileBuffers:offsets:withRange:", 'r', NULL },
	{ "MTLSerializerRenderCommandEncoder", "setTileBytes:length:atIndex:", 'r', NULL },
	{ "MTLSerializerRenderCommandEncoder", "setTileSamplerState:atIndex:", 'r', NULL },
	{ "MTLSerializerRenderCommandEncoder", "setTileSamplerState:lodMinClamp:lodMaxClamp:atIndex:", 'r', NULL },
	{ "MTLSerializerRenderCommandEncoder", "setTileSamplerStates:lodMinClamps:lodMaxClamps:withRange:", 'r', NULL },
	{ "MTLSerializerRenderCommandEncoder", "setTileSamplerStates:withRange:", 'r', NULL },
	{ "MTLSerializerRenderCommandEncoder", "setTileTexture:atIndex:", 'r', NULL },
	{ "MTLSerializerRenderCommandEncoder", "setTileTextures:withRange:", 'r', NULL },
	{ "MTLSimDevice", "newRenderPipelineStateWithTileDescriptor:options:completionHandler:", 'a', NULL },
	{ "MTLSimDevice", "newRenderPipelineStateWithTileDescriptor:options:reflection:error:", 'a', NULL },
	// the iOS 26 stage barrier of the Metal 3 encoders: the Metal 4 core lane implements it
	{ "_MTLCommandEncoder", "barrierAfterQueueStages:beforeStages:", 'r', NULL },
	// indirect command buffers
	{ "MTLSimArgumentEncoder", "setComputePipelineState:atIndex:", 'r', NULL },
	{ "MTLSimArgumentEncoder", "setComputePipelineStates:withRange:", 'r', NULL },
	{ "MTLSimArgumentEncoder", "setIndirectCommandBuffer:atIndex:", 'r', NULL },
	{ "MTLSimArgumentEncoder", "setIndirectCommandBuffers:withRange:", 'r', NULL },
	{ "MTLSimArgumentEncoder", "setRenderPipelineState:atIndex:", 'r', NULL },
	{ "MTLSimArgumentEncoder", "setRenderPipelineStates:withRange:", 'r', NULL },
	{ "MTLSerializerComputeCommandEncoder", "executeCommandsInBuffer:indirectBuffer:indirectBufferOffset:", 'a', NULL },
	{ "MTLSerializerComputeCommandEncoder", "executeCommandsInBuffer:withRange:", 'a', NULL },
	{ "MTLSimDevice", "newIndirectCommandBufferWithDescriptor:maxCommandCount:options:", 'a', NULL },
	// sparse textures
	{ "MTLSimCommandBuffer", "resourceStateCommandEncoder", 'a', NULL },
	{ "MTLSimCommandBuffer", "resourceStateCommandEncoderWithDescriptor:", 'a', NULL },
	{ "MTLSimDevice", "sparseTileSizeWithTextureType:pixelFormat:sampleCount:", 'a', NULL },
	{ "MTLSerializerBlitCommandEncoder", "getTextureAccessCounters:region:mipLevel:slice:resetCounters:countersBuffer:countersBufferOffset:", 'a', SHIM_RESP_OPTIONAL },
	{ "MTLSerializerBlitCommandEncoder", "resetTextureAccessCounters:region:mipLevel:slice:", 'a', SHIM_RESP_OPTIONAL },
	// ray tracing (-supportsRaytracing answers NO)
	{ "MTLSimArgumentEncoder", "setIntersectionFunctionTable:atIndex:", 'r', NULL },
	{ "MTLSimArgumentEncoder", "setIntersectionFunctionTables:withRange:", 'r', NULL },
	{ "MTLSerializerComputeCommandEncoder", "setAccelerationStructure:atBufferIndex:", 'a', NULL },
	{ "MTLSerializerComputeCommandEncoder", "setIntersectionFunctionTable:atBufferIndex:", 'a', NULL },
	{ "MTLSerializerComputeCommandEncoder", "setIntersectionFunctionTables:withBufferRange:", 'a', NULL },
	{ "_MTLDevice", "newAccelerationStructureWithSize:", 'r', NULL },
	{ "_MTLHeap", "newAccelerationStructureWithDescriptor:", 'r', NULL },
	{ "_MTLHeap", "newAccelerationStructureWithDescriptor:offset:", 'r', NULL },
	{ "_MTLHeap", "newAccelerationStructureWithSize:", 'r', NULL },
	{ "_MTLHeap", "newAccelerationStructureWithSize:offset:", 'r', NULL },
	{ "MTLSerializerRenderCommandEncoder", "setFragmentAccelerationStructure:atBufferIndex:", 'a', NULL },
	{ "MTLSerializerRenderCommandEncoder", "setFragmentIntersectionFunctionTable:atBufferIndex:", 'a', NULL },
	{ "MTLSerializerRenderCommandEncoder", "setFragmentIntersectionFunctionTables:withBufferRange:", 'a', NULL },
	{ "MTLSerializerRenderCommandEncoder", "setTileAccelerationStructure:atBufferIndex:", 'a', NULL },
	{ "MTLSerializerRenderCommandEncoder", "setTileIntersectionFunctionTable:atBufferIndex:", 'a', NULL },
	{ "MTLSerializerRenderCommandEncoder", "setTileIntersectionFunctionTables:withBufferRange:", 'a', NULL },
	{ "MTLSerializerRenderCommandEncoder", "setVertexAccelerationStructure:atBufferIndex:", 'a', NULL },
	{ "MTLSerializerRenderCommandEncoder", "setVertexIntersectionFunctionTable:atBufferIndex:", 'a', NULL },
	{ "MTLSerializerRenderCommandEncoder", "setVertexIntersectionFunctionTables:withBufferRange:", 'a', NULL },
	// function pointers (Metal's stubs: simshim_link.m replaces the ones it carries)
	{ "MTLSimArgumentEncoder", "setVisibleFunctionTable:atIndex:", 'r', NULL },
	{ "MTLSimArgumentEncoder", "setVisibleFunctionTables:withRange:", 'r', NULL },
	{ "MTLSerializerComputeCommandEncoder", "setVisibleFunctionTable:atBufferIndex:", 'a', NULL },
	{ "MTLSerializerComputeCommandEncoder", "setVisibleFunctionTables:withBufferRange:", 'a', NULL },
	{ "_MTLComputePipelineState", "functionHandleWithFunction:", 'a', NULL },
	{ "_MTLComputePipelineState", "functionHandleWithName:", 'r', NULL },
	{ "_MTLComputePipelineState", "newComputePipelineStateWithAdditionalBinaryFunctions:error:", 'a', NULL },
	{ "MTLSimDevice", "functionHandleWithFunction:", 'a', NULL },
	{ "MTLSerializerRenderCommandEncoder", "setFragmentVisibleFunctionTable:atBufferIndex:", 'a', NULL },
	{ "MTLSerializerRenderCommandEncoder", "setFragmentVisibleFunctionTables:withBufferRange:", 'a', NULL },
	{ "MTLSerializerRenderCommandEncoder", "setTileVisibleFunctionTable:atBufferIndex:", 'a', NULL },
	{ "MTLSerializerRenderCommandEncoder", "setTileVisibleFunctionTables:withBufferRange:", 'a', NULL },
	{ "MTLSerializerRenderCommandEncoder", "setVertexVisibleFunctionTable:atBufferIndex:", 'a', NULL },
	{ "MTLSerializerRenderCommandEncoder", "setVertexVisibleFunctionTables:withBufferRange:", 'a', NULL },
	{ "_MTLRenderPipelineState", "functionHandleWithName:stage:", 'r', NULL },
	// recent API the simulator's driver lacks
	{ "_MTLComputePipelineState", "recommendedPersistentThreadgroupsPerGridForThreadsPerThreadgroup:", 'a', NULL },
};
#define SHIM_RESP_N (sizeof shim_resp_stubs / sizeof *shim_resp_stubs)

// The most classes the table may name (simshim_respond.c has one respondsToSelector: per class)
#define SHIM_RESP_CLASSES_MAX 16

// The table's selectors, for a lookup on every respondsToSelector: of those classes: an open-addressed set of
// pointers (the SELs; any distinct pointers in the host test), each with the first of its entries, the next ones
// chained through next[] (a selector two classes stub, as -functionHandleWithFunction:). Built once, then read only:
// no lock, no allocation. At most half full, so a miss ends at an empty slot after a probe or two.
#define SHIM_RESP_SET_BITS 8
#define SHIM_RESP_SET_SIZE (1u << SHIM_RESP_SET_BITS)
_Static_assert(SHIM_RESP_N * 2 <= SHIM_RESP_SET_SIZE, "simshim_respond.h: the selector set is more than half full");

struct shim_resp_set {
	const void* key[SHIM_RESP_SET_SIZE];
	int16_t first[SHIM_RESP_SET_SIZE];
};

static inline unsigned shim_resp_hash(const void* key)
{
	return (unsigned) (((uint64_t) (uintptr_t) key * 0x9E3779B97F4A7C15ull) >> (64 - SHIM_RESP_SET_BITS));
}

// entry i under key (next: SHIM_RESP_N slots); false when the set is full
static inline bool shim_resp_set_add(struct shim_resp_set* s, int16_t* next, const void* key, int i)
{
	unsigned h = shim_resp_hash(key);
	for (unsigned n = 0; n < SHIM_RESP_SET_SIZE; n++, h = (h + 1) & (SHIM_RESP_SET_SIZE - 1)) {
		if (s->key[h] == key) {
			next[i] = s->first[h];
			s->first[h] = (int16_t) i;
			return true;
		}
		if (!s->key[h]) {
			s->key[h] = key;
			s->first[h] = (int16_t) i;
			next[i] = -1;
			return true;
		}
	}
	return false;
}

// the first entry under key, -1 for none (the rest through next[])
static inline int shim_resp_set_find(const struct shim_resp_set* s, const void* key)
{
	unsigned h = shim_resp_hash(key);
	for (;;) {   // never full (the assertion above): an empty slot ends a miss
		const void* k = s->key[h];
		if (k == key)
			return s->first[h];
		if (!k)
			return -1;
		h = (h + 1) & (SHIM_RESP_SET_SIZE - 1);
	}
}

#endif
