# Metal 4 (MTL4) and residency sets in the iOS 27.3 simulator

This page covers what x86Sim provides of the Metal 4 API, how it reaches the GPU, and what it refuses. Both
features are on by default. `X86SIM_METAL4=0` turns Metal 4 off and `X86SIM_METAL_RESIDENCY=0` turns residency sets
off. Setting either variable to `log` instead prints what that feature does.

## What the runtime lacks

The iOS 27.3 (24C64) arm64 simulator runtime has no Metal 4:

* Its `Metal.framework` exports no `MTL4*` or `MTLTensor*` class and no MTL4 selector.
* `MTLSimDriver` (the client in every app) and `MTLSimImplementation` (the server in metalhostd) have no MTL4
  operation.
* `libswiftMetal` has no MTL4 overlay. The iPhoneOS SDK's `libswiftMetal.tbd` declares 59 MTL4 overlay symbols and
  15 others that neither the simulator runtime nor Xcode 27.3's simulator SDK has (see "Swift overlay").
* `-[_MTLDevice supportsFamily:]` cannot name family 5002 (`MTLGPUFamilyMetal4`).

Residency sets are missing too:

* `-[_MTLDevice newResidencySetWithDescriptor:error:]` returns nil.
* `-[MTLSimCommandQueue add/removeResidencySet(s):]` do nothing.
* `useResidencySet(s):` raises `doesNotRecognizeSelector:`.

An iOS 26+ app references `_OBJC_CLASS_$_MTL4*` strongly. Without help, it fails to launch with "symbol not found
in Metal".

## How we provide it

Metal 4 runs entirely in the client, in libsimshim, which is in the `DYLD_INSERT_LIBRARIES` of every simulator
process. libsimshim translates each MTL4 call into calls on the runtime's own Metal 3 objects (`MTLSimDevice`,
`MTLSimCommandQueue` and the rest). MTLSimDriver already serializes those objects to metalhostd, and mtlvk runs them
natively. New wire commands carry what Metal 3 did not: the attribute-stride binds (commands 85-90, see
"Attribute strides" below), the render barrier and the tile stage (97-99, below), and the counter heaps' timestamps
(request 73, command 93, see "Counter heaps"). Requests 70 (`CPS_LINK`) and 71 (`RPS_LINK`) carry linked functions
(see "Linked functions and function tables"). The rest of requests 70-89 and commands 91-99 stay reserved.

| Piece | Where | What it does |
| --- | --- | --- |
| Classes | `host/simshim/compat/simshim_mtl4_types.m` | Defines the 53 `MTL4*` and `MTLTensor*` classes that the SDK headers declare and the runtime lacks, plus the three error domains. Each class has its documented defaults, `NSCopying`, and `isEqual:`/`hash`. `MTL4RenderPassDescriptor` and `MTL4TileRenderPipelineDescriptor` wrap their Metal 3 twins |
| Binding | `tools/launcher/core/src/devapp.rs` (`flatmetal.rs`) | When a device app is installed, binds by flat lookup each import from Metal that the runtime lacks and libsimshim exports (read from libsimshim at conversion time). It does this by setting the chained-fixup ordinal to `BIND_SPECIAL_DYLIB_FLAT_LOOKUP`. libsimshim loads before the app is bound, so those symbols resolve to it. Swift overlay imports go to `libswiftMetal_x86sim.dylib` instead (see "Swift overlay") |
| Device | `host/simshim/compat/simshim_mtl4.m` | Adds the MTL4 factory methods to `MTLSimDevice`. `supportsFamily(MTLGPUFamilyMetal4)` returns YES |
| Objects | `simshim_mtl4.m` | Provides the queue, allocator, command buffer, argument table, encoders, compiler, compiler task, feedback, the Swift overlay entry points, and `-[CAMetalLayer residencySet]` |
| Pipeline data sets | `host/simshim/compat/simshim_mtl4_archive.c` | Writes the pipelines script and the archive of `MTL4PipelineDataSetSerializer`, and reads the archives of `MTL4Archive` (pipelines and binary functions; see "Pipeline data sets") |
| Residency sets | `host/simshim/compat/simshim_residency.c` | Provides `MTLResidencySet` and every `useResidencySet(s):` and `add/removeResidencySet(s):` (see the residency section below) |

### Command buffers

An MTL4 command buffer records its encoders' operations in the client. `commit:count:options:` then works like
this:

1. It replays every command buffer of the commit, in order, into one Metal 3 command buffer on the MTL4 queue's own
   Metal 3 queue.
2. It declares the commit's residency sets (the queue's and each command buffer's) on that Metal 3 command buffer.
3. It commits the Metal 3 command buffer.

The handlers in `MTL4CommitOptions` run from that command buffer's completed handler. They receive its GPU start
and end times and its error.

| MTL4 | Metal 3 replay | Wire |
| --- | --- | --- |
| `MTL4CommandQueue` | A Metal 3 queue of the device | `QUEUE_NEW` |
| `commit:count:` / `commit:count:options:` | One Metal 3 command buffer per commit | `CB_COMMIT`, `EV_CB_DONE` |
| `MTL4CommandAllocator`, `reset`, `allocatedSize` | Client memory only | None |
| `beginCommandBufferWithAllocator:`, `endCommandBuffer` | Recording only | None |
| `MTL4RenderCommandEncoder` with an `MTL4RenderPassDescriptor` | A render encoder on the wrapped Metal 3 pass. Attachments carry across suspended and resumed passes: the suspending pass stores them and the resuming pass loads them | `C_RENDER_PASS`, `C_RE_*` |
| `MTL4ComputeCommandEncoder`: dispatches, indirect dispatches, `executeCommandsInBuffer:`, copies, fills, mipmaps | A concurrent compute encoder, as MTL4 runs its dispatches, with blit encoders in between for the blit operations (see "Ordering") | `C_CS_*`, `C_COPY_*`, `C_FILL`, `C_MIPMAPS` |
| `MTL4ArgumentTable`: `setAddress:atIndex:`, `setTexture:atIndex:`, `setSamplerState:atIndex:` | The table is snapshotted at each draw or dispatch, then bound slot by slot. An address maps back to the buffer that contains it and the offset within that buffer. A resource ID maps back to the texture or sampler it came from. Both lookups use the values the client got from `gpuAddress` and `gpuResourceID`. Apple's client answers 0 for a texture's `gpuResourceID` (`-[MTLSimTexture gpuResourceID]` is `return 0`), so libsimshim answers the texture's `uniqueIdentifier`, as `_MTLSamplerState` does for samplers; before, a texture set by its resource ID was skipped | `C_*_BUFFER`, `C_*_TEXTURE`, `C_*_SAMPLER`, sent only for slots that changed |
| `MTL4CounterHeap` timestamps: `writeTimestampIntoHeap:atIndex:`, the compute and render encoders' `writeTimestampWithGranularity:...` | An 8-byte `fillBuffer:` of the entry in the heap's buffer, which metalhostd sends as a timestamp (see "Counter heaps") | `C_TIMESTAMP` (93, with HELLO's `FEATURE_TIMESTAMPS` 0x400) |
| `resolveCounterHeap:withRange:intoBuffer:waitFence:updateFence:` | `copyFromBuffer:` of the entries into the range's buffer | `C_COPY_BB` |
| `setAddress:attributeStride:atIndex:` | The address is handled as above. On the vertex stage and in compute, the stride goes to `setVertexBuffer:offset:attributeStride:atIndex:` / `setBuffer:offset:attributeStride:atIndex:` | `C_RE_BUFFER_STRIDE` / `C_CS_BUFFER_STRIDE` (see "Attribute strides") |
| Barriers (`barrierAfterQueueStages:...`, producer and consumer barriers), `MTLFence` update and wait | Metal 3 orders encoders: mtlvk hazard-tracks every resource it makes (`vk_tracked`), an encoder that wrote owes the next one a barrier, a concurrent compute encoder begins after what came before it, and a blit records its own. That is at least what a barrier between encoders asks for. Inside an encoder, a consumer or encoder barrier after a dispatch, from dispatch to dispatch, becomes `memoryBarrierWithScope:` on the concurrent compute encoder. After a draw, one from render stages to render stages becomes `memoryBarrierWithScope:afterStages:beforeStages:` on the Metal 3 render encoder, and mtlvk ends the rendering, records one barrier and begins it again. On a tiler, a later draw's vertex stage otherwise runs before an earlier draw's fragments. Fences and producer barriers send nothing | `C_CS_BARRIER`; `C_RE_BARRIER` (97, with HELLO's `FEATURE_RE_BARRIER` 0x200) |
| Mesh draws (`drawMeshThreadgroups:...`, `drawMeshThreads:...`, the indirect form) with object and mesh argument tables | The same calls on the Metal 3 render encoder. Object and mesh tables bind like the others: addresses as `setObjectBuffer` / `setMeshBuffer`, textures and samplers as `setObject*` / `setMesh*` | `C_RE_MESH_BUFFER` (stages 2 and 3), `C_RE_TEXTURE` / `C_RE_SAMPLER` with stage 2 or 3, `C_RE_DRAW_MESH_*` |
| `setObjectThreadgroupMemoryLength:atIndex:` | The same call | `C_RE_TGMEM` (99) with stage 2 (`mesh_tess.md`) |
| The tile stage: tile argument table, `dispatchThreadsPerTile:`, `setThreadgroupMemoryLength:offset:atIndex:` | The same calls | `C_RE_BUFFER` / `_TEXTURE` / `_SAMPLER` with stage 4 and `C_RE_DISPATCH_TILE` (98): run by a native mtlvk (`tile.md`), refused by the plain build; `C_RE_TGMEM` (99) stage 4 refused by name |
| Queue `signalEvent:value:` / `waitForEvent:value:` | `encodeSignalEvent:` / `encodeWaitForEvent:`, each in a command buffer of its own | `C_SIGNAL` / `C_WAIT` |
| `waitForDrawable:`, `signalDrawable:`, `[drawable present]` | `signalDrawable:` stores a command buffer on the drawable. `present` then encodes `presentDrawable:` in that command buffer and commits it | The simulator's present path |
| `-[CAMetalLayer residencySet]` | An empty residency set of the layer's device, made once per layer. It can be empty because the pass that draws into a drawable's texture already binds that texture | None |

Render and mesh render pipelines built by the MTL4 compiler do not name their depth and stencil formats. The replay
therefore builds the Metal 3 pipeline again for each depth and stencil format pair it is drawn with, and keeps every variant
on the pipeline. A colour attachment whose `blendingState` is `MTL4BlendStateUnspecialized` builds with blending
off until `newRenderPipelineStateBySpecialization` sets it.

### Attribute strides

A vertex or compute `stage_in` layout of `MTLBufferLayoutStrideDynamic` fetches at the stride each bind states. That
stride comes from Metal 3.1's `setVertexBuffer:offset:attributeStride:atIndex:` and `setBuffer:offset:attributeStride:atIndex:`
(plus their offset and bytes forms), or from a Metal 4 argument table's `setAddress:attributeStride:atIndex:`.
metalhostd used to drop the stride, so a dynamic layout fetched every element at stride 0. These commands now carry
it to mtlvk (`host/metalhostd/vkmtl_proto.h`, `linux/mtlvk/src/conn/stride.rs`). In each command the stride is a
u64, and `MTLAttributeStrideStatic` is passed as is:

| Command | Body | Metal |
| --- | --- | --- |
| `C_CS_BUFFER_STRIDE` 85 | `{u64 buffer, u64 offset, u64 stride, u32 index, u32 pad}` | `setBuffer:offset:attributeStride:atIndex:` |
| `C_CS_BUFFER_OFFSET_STRIDE` 86 | `{u64 offset, u64 stride, u32 index, u32 pad}` | `setBufferOffset:attributeStride:atIndex:` |
| `C_CS_BYTES_STRIDE` 87 | `{u64 stride, u32 index, u32 len, bytes[len]}` | `setBytes:length:attributeStride:atIndex:` |
| `C_RE_BUFFER_STRIDE` 88 | `{u64 buffer, u64 offset, u64 stride, u32 index, u32 pad}` | `setVertexBuffer:offset:attributeStride:atIndex:` |
| `C_RE_BUFFER_OFFSET_STRIDE` 89 | `{u64 offset, u64 stride, u32 index, u32 pad}` | `setVertexBufferOffset:attributeStride:atIndex:` |
| `C_RE_BYTES_STRIDE` 90 | `{u64 stride, u32 index, u32 len, bytes[len]}` | `setVertexBytes:length:attributeStride:atIndex:` |

Both paths fetch at the bound stride. The translated (SPIR-V) path fetches at it directly. On the native path,
Apple's code multiplies the element index by driver constant AttributeStride (ConstantType 131). Each such constant
is a 64-bit word whose value is the layout's buffer index, and the fetch reads its low 32 bits. This is the same on
g15s, g16g, g17p and g17s (applegpu-nt 27.3). The worker turns these words into load binding 249, and the driver
fills them with the stride bound at each draw or dispatch (`vertex.py`, `dynamic.check_attribute_strides`). A driver
must accept the form for each case, or the worker refuses by name:

| Accept form | Function and layouts |
| --- | --- |
| `VA` | A vertex function's `PerVertex`, `PerInstance` and `Constant` layouts (record `VERTEX` `BIND_STRIDE`). |
| `TA` | A post-tessellation vertex function's `PerPatch` and `PerPatchControlPoint` layouts. The words sit beside PatchID, and record `TESS`'s bytes per patch becomes `PATCH_BIND_STRIDE` plus the elements per patch, which the driver multiplies by the bound stride (`mesh_tess.md`). |
| `CA` | A kernel's `[[stage_in]]` layouts (ISC1). |

Suite cases:

| Case | What it covers |
| --- | --- |
| `vertex_dynamic_stride` | Three quads, each bound at a different stride, with junk bytes between vertices. |
| `vertex_dynamic_stride_mixed` | Dynamic `PerVertex`, `PerInstance` rate 1 and rate 2 layouts beside a static one, in direct and indexed draws. |
| `vertex_dynamic_stride_indirect` | Indirect and indexed indirect draws. |
| `modern_stage_in_dynamic_stride` | Compute stage-in on grid X and Y layouts, in the buffer, offset and bytes forms. |
| `modern_tess_quad_stage_in_dynamic` | Post-tessellation control points and per-patch data. |
| `modern_mtl4_attribute_stride` | Argument tables (see below). |

In `modern_mtl4_attribute_stride`, the tables send the following:

* Every `setAddress:attributeStride:` is sent as the full bind (`C_RE_BUFFER_STRIDE` / `C_CS_BUFFER_STRIDE`), never
  in an offset form.
* A changed table re-sends every slot it holds.
* `setRenderPipelineState` re-sends the vertex table even when the table has not changed.

MTL4 compute has no stage-in: `MTL4ComputePipelineDescriptor` has no `stageInputDescriptor`, and
`MTL4ComputeCommandEncoder` has no `setStageInRegion`. A compute table's stride therefore reaches no fetch, and the
kernel reads that bind as a plain pointer.

The native path refuses these by name:

* A vertex bind stride above 65535. The driver holds the stride as a 16-bit Vulkan binding stride. This includes
  `MTLAttributeStrideStatic` (a plain bind) on a dynamic layout, which the runtime refuses as `VertexStride`.
* A dynamic attribute stride inside an indirect command buffer (`supportDynamicAttributeStride`). metalhostd refuses
  the ICB command's `setVertexBuffer:offset:attributeStride:atIndex:`.

An app's own stride binds, through Apple's simulator client, did not reach metalhostd at all. MetalSerializer's eight
stride setters bind without a stride for `MTLAttributeStrideStatic` and call `doesNotRecognizeSelector:` for any
other stride. Before that, Metal's pipeline descriptor validation refuses a dynamic layout, because the simulator's
device answers NO to `supportsDynamicAttributeStride`. libsimshim now carries the stride (see "Serializer carriers"),
and the device then answers YES.

### Counter heaps

`MTL4CounterHeap` of type `MTL4CounterHeapTypeTimestamp` holds real GPU timestamps (lane "res": request 73, command
93, HELLO feature 0x400; `host/metalhostd/vkmtl_proto.h`, `linux/mtlvk/src/conn/timestamp.rs`).

libsimshim keeps a heap in a Shared `MTLBuffer` of the device: a 128-byte `vkmtl_ts_header`, then one 8-byte
`MTL4TimestampHeapEntry` per entry (`count` of them, up to 2^20). The header is
`{char magic[16] "x86Sim MTL4 ts\0\1", u64 count, u64 frequency, u32 state, u32 version 1, char why[88]}`.
The client writes the magic, count and version, then reads the buffer's `gpuAddress`. A fresh buffer has none, so
Apple's client asks metalhostd for it synchronously (`-[_MTLDeserializer bufferGPUAddress:...]` calls `gpuAddress`
on metalhostd's buffer). metalhostd recognises the header there, asks mtlvk `TS_INFO` once, and writes the frequency
and state 1 (carried), or state 2 and why, before it answers. A heap whose header comes back otherwise (refused, or a
metalhostd that does not know the header) is refused when it is made, by name.

| Wire | Body | Reply | What |
| --- | --- | --- | --- |
| `TS_INFO` 73 (request) | `{}` | `{i32 status, u32 validBits, u64 frequency}`; refused: `{i32 -1, u32 validBits, u64 0, u32 len, text}` | `queryTimestampFrequency`: 10^9 over Vulkan's `timestampPeriod`, rounded. Refused where the queue's timestamps have fewer than 64 valid bits: they wrap, and a Metal 4 timestamp never does |
| `C_TIMESTAMP` 93 (blit command) | `{u64 buffer, u64 offset}` | None | The GPU timestamp in raw ticks, once every earlier command has completed, into the 8 bytes at `offset`: `vkCmdWriteTimestamp2` at all commands into a query of the command buffer, then `vkCmdCopyQueryPoolResults` (64-bit, waiting) into the buffer (metal2vulkan `BlitCommandEncoder::write_timestamp`), so a resolve later in the same command buffer copies it |

Both are sent only where mtlvk's HELLO offered `FEATURE_TIMESTAMPS`. metalhostd sends `C_TIMESTAMP` for an 8-byte
`fillBuffer:` of value 0 at an entry of a carried heap's buffer, which is exactly what the replay records for a
timestamp. Where each timestamp goes:

| Call | Replay |
| --- | --- |
| Command buffer `writeTimestampIntoHeap:atIndex:` | Between the encoders around it |
| Compute encoder `writeTimestampWithGranularity:intoHeap:atIndex:` | After the dispatches before it: the replay ends its Metal 3 compute encoder there, writes the timestamp, and begins another for the dispatches after it (both granularities; Apple's documentation allows Precise to split an encoder) |
| Render encoder `writeTimestampWithGranularity:afterStage:intoHeap:atIndex:` | Before the pass when no draw precedes it in the encoder, else after the pass ends, for every stage: Metal 3 has no timestamp inside a pass that the runtime carries, and Apple's documentation allows a timestamp at encoder boundaries |

`resolveCounterRange:` reads the entries from the buffer, so it is right once the command buffers that wrote them
have completed; `invalidateCounterRange:` zeroes them. `sizeOfCounterHeapEntry:` answers 8 for a timestamp heap
and 0 for any other type. `queryTimestampFrequency` answers the frequency of a one-entry heap made once; where
timestamps are not carried it answers 10^9 and prints why.

### Resource IDs in buffer slots

`MTL4ArgumentTable setResource:atBufferIndex:` puts a resource ID (an acceleration structure, an intersection or
visible function table, or an indirect command buffer) in a buffer slot. None can reach the GPU here: Apple's
simulator client makes none of them (`MTLSimDevice` inherits `-[_MTLDevice newAccelerationStructureWithSize:]`,
which raises; its `newIntersectionFunctionTable...` and `newVisibleFunctionTable...` return nil; its
`newIndirectCommandBuffer...` reports a failure and returns nil), and MetalSerializer's compute encoder carries no
`setAccelerationStructure:`, `set*FunctionTable(s):` or `executeCommandsInBuffer:` (each aborts). So no resource ID
the client answers can name one, and the replay refuses the slot by name, naming a texture's or sampler's ID there
as such (those bind with `setTexture:atIndex:` / `setSamplerState:atIndex:`). Acceleration structures reach the
GPU only from the suite's wire (`modern_rt` cases, passing natively on g16g, g17p and g17s; the RT lane refuses
g15s), which a Metal 4 table would bind exactly as Metal 3's `setAccelerationStructure:` does.

### Compiler

`MTL4Compiler` turns each MTL4 descriptor into the equivalent Metal 3 descriptor on the device. The Apple compiler
worker compiles every pipeline from its library, exactly as it does a Metal 3 pipeline. No binary is ever loaded
from the app.

| MTL4 | Metal 3 |
| --- | --- |
| `newLibraryWithDescriptor:` (from source) | `newLibraryWithSource:options:` |
| `MTL4LibraryFunctionDescriptor` | `newFunctionWithName:` |
| `MTL4SpecializedFunctionDescriptor` (constants, specialized name) | `newFunctionWithDescriptor:` |
| `MTL4RenderPipelineDescriptor` | `MTLRenderPipelineDescriptor` |
| `MTL4ComputePipelineDescriptor` | `MTLComputePipelineDescriptor` |
| `MTL4MeshRenderPipelineDescriptor` | `MTLMeshRenderPipelineDescriptor` (see "Mesh and tile render pipelines") |
| `MTL4TileRenderPipelineDescriptor` | Its wrapped `MTLTileRenderPipelineDescriptor`, with the tile function resolved |
| `MTL4StaticLinkingDescriptor` | `MTLLinkedFunctions` (functions, private functions, groups) |
| `newBinaryFunctionWithDescriptor:` (and its `completionHandler:` variant), `MTL4BinaryFunctionDescriptor` | The descriptor's `[[visible]]` function, held by an `MTL4BinaryFunction` |
| `MTL4PipelineStageDynamicLinkingDescriptor.binaryLinkedFunctions` | `MTLLinkedFunctions.binaryFunctions` of the compute, vertex or fragment stage |
| `newRenderPipelineStateBySpecializationWithDescriptor:pipeline:` | The pipeline's stored descriptor, rebuilt with the new colour state |
| The `...completionHandler:` variants | The same build, run on a queue and returned as an `MTL4CompilerTask` |

### Linked functions and function tables

The simulator runtime carries none of these: MetalSerializer serializes no `MTLLinkedFunctions` (its pipeline
descriptor deserializer sets none), `MTLSimDevice` answers nil for visible function tables and "not supported in the
simulator" for function handles, and `MTLSimComputePipelineState` / `MTLSimRenderPipelineState` have neither. Both
the Metal 3 calls and the pipelines the MTL4 compiler makes go through `host/simshim/compat/simshim_link.m`:

* Linked functions travel in the serialized pipeline descriptor's label, the one property the serializer carries
  that metalhostd can read back: a copy of the descriptor gets a tag that lists every list of its
  `MTLLinkedFunctions` (functions, private functions, binary functions, groups) as the functions' references, and a
  token naming the pipeline state. metalhostd's compute and render deserializers take the tag out, set the linked
  functions on the descriptor and give it back the app's label (`vkmtl.m` `vk_link_take`). The pipeline then goes to
  mtlvk as `CPS_LINK` (request 70: the compute state with every list) or `RPS_LINK` (request 71: the fragment
  function's lists, for the `RPS_NEW` of the same id). A table holds the functions, then the binary functions.
  Request 50 (`CPS_NEW_LINKED`) is unchanged. On the native path the Apple compiler worker links the table's functions
  (`linked:`) and the private ones (`private:`); plain mode fills every list of metal2vulkan's `LinkedFunctions`.
* A function's reference is what metalhostd's deserializer knows it by. A pipeline's stage functions get theirs as
  Metal builds the pipeline: `MTLSimDevice newFunctionVariantWithCompilerOutput:functionType:` sends each compiled
  metallib, and the host registers its first function under the reference. A linked function gets none that way: it
  is its library's own function (`_MTLFunction`, whose `functionRef` is 0), and Metal compiles no linked functions in
  the simulator. So the first time a pipeline links one, libsimshim sends it the same way, as a variant of its
  function type whose metallib is its library's made to list only that function, because the host makes a function
  only of a metallib that lists exactly one (`simshim_mtl4_archive.c` `m4_metallib_one`: the list keeps its place
  and size, so every offset in the file stays valid; the entry gets an `MDSZ` where it had none).
  The variant stays with the app's function, so each function is sent once. A function with function constants is
  refused by name (its library holds the bitcode without their values), as is one whose library cannot be read.
* A function handle (`functionHandleWithFunction:`, `functionHandleWithName:`, `functionHandleWithBinaryFunction:`
  and their `stage:` forms) is a client object of the pipeline state: the index of its function in that table.
* A pipeline-independent handle is the device's: `-[MTLDevice functionHandleWithFunction:]` of a function made with
  `MTLFunctionOptionPipelineIndependent`, or `functionHandleWithBinaryFunction:` of an MTL4 binary function made with
  `MTL4BinaryFunctionOptionPipelineIndependent`. Metal makes it the same for every pipeline state that links the
  function, so it names the function, and a table's `setFunction:atIndex:` finds that function among what the table's
  pipeline state holds (the same object, else one of its name). A table of a state that does not link it refuses it
  by name. A function made without the option has no such handle: nil, as Metal answers. Coverage
  `compute/independent_function_handle` and `mtl4/independent_binary_function` set one handle in the tables of two
  pipeline states that link its function in different places.
* A visible function table lives in the client. Binding it (`setVisibleFunctionTable:atBufferIndex:`,
  `setFragmentVisibleFunctionTable:atBufferIndex:`, or an MTL4 argument table's `setResource:` of its
  `gpuResourceID` at the compute or fragment stage) sends `setBytes` of a record at that index: the table and
  pipeline tokens, the stage, a version and the entries. MetalSerializer copies those bytes into its staging buffer
  and binds that buffer, so metalhostd looks for the record in a buffer bind as well as in `setBytes`. It makes
  mtlvk's table at its first bind (`VFT_NEW` 51 or `VFT_NEW_RENDER` 54), sends its entries whole (`VFT_SET` 52) when
  their version changed since the last bind, and binds it (`C_CS_VFT` 27, `C_RE_VFT` 28): the ftab lane's wire. So a
  dispatch or draw sees the entries the table had when it was bound: at encode time for Metal 3, at commit for Metal 4
  (the replay binds then), which is what Metal guarantees for a table the CPU does not change while the GPU uses it.
  mtlvk's tables live as long as their pipeline state. `useResource(s):` of a table (also from a residency set)
  declares nothing: mtlvk binds the table's words with the table.

Fragment function tables and fragment linked functions are native only (mtlvk refuses them in plain mode, as
`VFT_NEW_RENDER` always did).

In a user app with the link client in, `-supportsFunctionPointers` answers YES on both paths (`simshim_features.h`,
gated on `shim_link_ready`), so an app that asks first uses compute tables. `-supportsFunctionPointersFromRender`
answers YES natively and NO on translation: fragment linked functions, their tables and added fragment binary
functions (`newRenderPipelineStateWithAdditionalBinaryFunctions:error:`) run natively, and the driver binds a linked
fragment's table words through its record FUNCTIONS. Vertex, tile, object and mesh functions link nothing:
`simshim_link.m` refuses their handles, tables and binary functions by name. System processes answer NO, as before.

### Mesh and tile render pipelines

`m4_mesh_pipeline` builds an `MTLMeshRenderPipelineDescriptor` from these properties: the object, mesh and fragment
function descriptors; `maxTotalThreadsPerObject/MeshThreadgroup`; `object/meshThreadgroupSizeIsMultipleOfThreadExecutionWidth`;
`requiredThreadsPerObject/MeshThreadgroup`; `payloadMemoryLength`; `maxTotalThreadgroupsPerMeshGrid`;
`rasterSampleCount`; alpha to coverage and alpha to one; `rasterizationEnabled`; `maxVertexAmplificationCount`;
`supportIndirectCommandBuffers`; the colour attachments; and each stage's static linking descriptor (as
`object/mesh/fragmentLinkedFunctions`). The pipeline is built with `newRenderPipelineStateWithMeshDescriptor:`, which
metalhostd sends as `MESH_RPS_NEW` (`mesh_tess.md`). Like a render pipeline, it is rebuilt for each depth and stencil
format pair of the passes it draws in. `colorAttachmentMappingState` needs nothing, because the encoder refuses any
logical-to-physical colour map. These are refused by name:

* `supportObject/Mesh/FragmentBinaryLinking` and `binaryLinkedFunctions` on any stage (MTL4 binary functions).
* A `maxCallStackDepth` or preloaded libraries on any stage of a mesh pipeline's dynamic linking descriptor. Metal 3
  mesh descriptors have neither.
* A mesh descriptor without a mesh function.

`m4_tile_pipeline` copies the `MTLTileRenderPipelineDescriptor` that the MTL4 descriptor wraps. That copy already holds
the colour attachments, `rasterSampleCount`, `threadgroupSizeMatchesTileSize`, `maxTotalThreadsPerThreadgroup` and
`requiredThreadsPerThreadgroup`. The tile function, linked functions and the tile stage's dynamic linking are added,
and the result goes to `newRenderPipelineStateWithTileDescriptor:` (`TILE_RPS_NEW`). `supportBinaryLinking` and the
tile stage's `binaryLinkedFunctions` are refused.
`test_mtl4.py` checks that every property the SDK header declares on either descriptor is mapped or explained.

metalhostd used to drop every encoder selector it did not implement, after logging "unimplemented". That included the
object and mesh stage textures and samplers, so an MTL4 object or mesh table bound buffers but no textures. It now
sends these selectors. Each of the following reaches mtlvk (`linux/mtlvk/src/conn/tile.rs`):

| Command | Body | Metal | mtlvk |
| --- | --- | --- | --- |
| `C_RE_DISPATCH_TILE` 98 | `{u32 width, u32 height}` | `dispatchThreadsPerTile:` | A native build runs the bound tile render pipeline (`tile.md`); the plain build makes no tile render pipeline |
| `C_RE_TGMEM` 99 | `{u32 stage, u32 index, u32 length, u32 offset}` | `setObjectThreadgroupMemoryLength:atIndex:` (stage 2, offset 0), `setThreadgroupMemoryLength:offset:atIndex:` (stage 4) | Stage 2: the lengths of the object function's threadgroup memory from the next draw on (`mesh_tess.md`); the plain build refuses a pipeline whose object function takes any. Stage 4: a native build's tile functions take it (`tile.md`), the plain build refuses it by name |
| `C_RE_BUFFER` / `_BUFFER_OFFSET` / `_BYTES` / `_TEXTURE` / `_SAMPLER` with stage 4 (`TILE_STAGE`) | As for the other stages | `setTile*` | Bound to the tile function's tables in a native build |

`TILE_RPS_NEW` (45) carries the tile descriptor `{u64 id, u64 tile function, 8 x u32 colour pixel formats, u32
rasterSampleCount, u32 threadgroupSizeMatchesTileSize}`, from metalhostd's `newRenderPipelineStateWithTileDescriptor:`.
metalhostd refuses linked functions and preloaded libraries there, and mtlvk refuses a request without a body (an
older metalhostd) by name.
`suite/cases/modern_tile_dispatch.py` carries the `modern_mtl4_tile_*` cases: the wire the replay sends.

A render bind whose stage the command does not carry is now an error. Before, it was bound at the fragment stage.
Buffers carry stages 0 and 1, and textures and samplers carry stages 0 to 3.

Mesh pipelines from the MTL4 compiler compile natively wherever the Metal 3 mesh case they mirror does. They inherit
that case's remaining refusals:

| MTL4 case | Metal 3 case | Offline compile (g15s g16g g17p g17s) | Inherited refusal |
| --- | --- | --- | --- |
| `modern_mtl4_mesh_tables` | `modern_mesh_multi_tri` | All four | None |
| `modern_mtl4_mesh_grid` | `modern_mesh_multi_threadgroup` | All four | None |
| `modern_mtl4_mesh_fragment_attrs` | `modern_mesh_fragment_attrs` | All four | None |
| `modern_mtl4_mesh_depth` | `modern_mesh_multi_tri` | All four (both depth variants) | None |
| `modern_mtl4_object_payload` | `modern_object_payload_amplify` | g17s only | g15s, g16g, g17p: the compiler worker refuses it ("object functions import on G17S only": these chips run task stages in software) |
| `modern_mtl4_mesh_indirect` | `modern_mesh_indirect` | All four | g15s, g16g, g17p: the driver import refuses an indirect mesh draw ("a draw with NativeMeshGrid is not built") |
| `modern_mtl4_mesh_texture` | `modern_mesh_texture` | All four | All four at the driver import ("native mesh state ... isim_import_render ... failed: Requested feature is not available on this device") |

### Pipeline data sets

`host/simshim/compat/simshim_mtl4_archive.c` is plain C. It holds Apple's pipelines script, the Air pipeline script
of each pipeline, and the AIR-NT archive format. `simshim_mtl4.m` turns MTL4 descriptors into script values (`m4c_*`)
and implements the objects.

**Serializer.** `newPipelineDataSetSerializerWithDescriptor:` makes an `X86SimMTL4Serializer` with the descriptor's
`configuration` (default `CaptureDescriptors`). A compiler whose descriptor names the serializer records every
pipeline it builds (render, compute, mesh and tile) and every binary function
(`newBinaryFunctionWithDescriptor:compilerTaskOptions:`), synchronously or not, as Apple's pipelines script has them:

* Each library once. Its label is the file name, or the library's label, or `library<n>`, made unique. Its path is
  the file's path if the library came from `newDefaultLibrary`, `newDefaultLibraryWithBundle:error:`,
  `newLibraryWithURL:error:` or `newLibraryWithFile:error:` (libsimshim hooks these to note the path). Otherwise the
  path is `<label>.metallib`, and the library's bytes (`libraryDataContents`) still give its function hashes.
* Each function descriptor once. Specialized functions carry their constant values, by index or by name, typed as
  `Constant<Type><N>` from the value's `MTLDataType` (read with the runtime's `newIndexedConstantArray` /
  `newNamedConstantArray`).
* Each distinct pipeline descriptor once.
* Each distinct binary function once, as `{"function_descriptor": <label>}`. That is the only field applegpu-nt takes
  in a binary function descriptor; it rejects `name`, `options` and any other.

`serializeAsPipelinesScriptWithError:` returns the script as JSON (Apple's `.mtl4-json`, the flatbuffer schema
`Mtl4.PipelinesScript`, which `metal-tt` and `applegpu-nt -N` read). It has `libraries`, `function_descriptors`
(`library_function_descriptors`, `specialized_function_descriptors`), `pipeline_descriptors` (`compute_`, `render_`,
`tile_render_` and `mesh_render_pipeline_descriptors`), `binary_function_descriptors` when there are any, and
`generator: MetalFramework`. Enumerations are written by
name, and bit sets as names separated by spaces. Only public fields are written, because applegpu-nt rejects the
private ones. Linked functions are listed by function descriptor label, the members of a function group by
function name (applegpu-nt takes no label there), and named constants as
`"id_type": "FunctionConstantName", "id": "<name>"`. applegpu-nt builds the scripts on all four chips
(`test_mtl4_archive.py`).

`serializeAsArchiveAndFlushToURL:error:` writes an AIR-NT archive (below) of the captured pipelines and binary
functions.

**Archive.** `newArchiveWithURL:error:` reads an AIR-NT archive. This is the file `applegpu-nt -N` makes from a
pipelines script, and the file apps ship. It may be thin, or universal (`0xCAFEBABE`, `0xCBFEBABE`, `0xCAFEBABF`)
with one slice per GPU. Every GPU slice is read, and their pipelines and binary functions form one set. The
`X86SimMTL4Archive` keeps each pipeline's key and each binary function's module hash.
`newComputePipelineStateWithDescriptor:(dynamicLinkingDescriptor:)error:` and
`newRenderPipelineStateWithDescriptor:(dynamicLinkingDescriptor:)error:` look the descriptor up, then build it the
way the MTL4 compiler does (`m4_compute_pipeline`, `m4_render_pipeline`, which covers mesh and tile too), from the
descriptor's own library. Nothing is loaded from the archive but the keys. No GPU binary is read.

A descriptor is found when both of these hold:

* Its Air pipeline script (below) equals an archived one. Fields at their default values are dropped, and
  function names are compared without the `__air_resolved__::` prefix and `_<n>` suffix that applegpu-nt gives
  functions linked from another library.
* The hashes of its functions (the `HASH` of each function in its library) are among the AIR modules of the
  archived pipeline. This check is skipped for a specialized function, whose module is the specialized one and whose
  hash only Apple's compiler makes. So a specialized pipeline is found by its function names and descriptor, whatever
  its constant values; the pipeline built is still the one the descriptor asks for. The check is also skipped for an
  archived pipeline whose functions were linked from another library.

`newBinaryFunctionWithDescriptor:error:` looks a binary function up by its function's bitcode hash (the `HASH` of
the function in its library), then builds it the way the MTL4 compiler does (`m4_binary_function`). In the archive a
binary function is an `AIR_OBJECT` of its function's module and of an `Air.FunctionScript` descriptor (file id
`AIRF`), and no `AIR_PIPELINE` record names that object. The function script of a `[[visible]]` function names
nothing: it is 52 bytes (version 0.3.0, generator 1, `function_type` 5, an empty `VisibleFunctionDescriptor`), the
same on every chip. So the hash is the only key. A binary function of a specialized function descriptor is refused
by name, because its module is the specialized bitcode that only Apple's compiler makes. The reader skips any other
kind of descriptor (neither `AIRP` nor a visible function's `AIRF`).

| Case | `NSError` domain, code | Message |
| --- | --- | --- |
| Script without `CaptureDescriptors`, or archive without `CaptureBinaries` | `MTLBinaryArchiveDomain`, 2 (`UnexpectedElement`) | Serialization options not compatible with this binary archive |
| Archive with nothing captured | `MTLBinaryArchiveDomain`, 1 (`InvalidFile`) | The binary archive contains no items eligible to be serialized |
| Archive file not written | `MTLBinaryArchiveDomain`, 4 (`InternalError`) | The file system's error |
| `newArchiveWithURL:error:` on a missing file, or on one that is not an AIR-NT archive | `MTLBinaryArchiveDomain`, 1 | What was wrong |
| A descriptor the archive does not hold | `CompilerError`, 1 | failed to find compiled pipeline functions in the MTL4Archive |
| A binary function the archive does not hold | `CompilerError`, 1 | failed to find compiled binary function in the MTL4Archive |

The first two messages and codes come from the simulator runtime's Metal. `CompilerError` 1 is the error of a
Metal 3 `MTLPipelineOptionFailOnBinaryArchiveMiss` miss ("failed to find compiled pipeline functions in binary
archive."). The runtime has no `MTL4Archive`, so the two miss messages are ours, worded after that one.

**Air pipeline script.** applegpu-nt's `metal-script` stage turns each script pipeline into an `Air.PipelineScript`
flatbuffer (file id `AIRP`; generator `NativeTranslator` 1, version 0.4.0; `pipeline_type` render 1, compute 2,
tile 3, mesh 4). The archive keys each pipeline by that flatbuffer. `m4set_air` derives it the same way; the
toolchain tests check this against `-stop-after metal-script -save-temps` on every chip:

| Pipelines script | Air pipeline script |
| --- | --- |
| `*_function_descriptor` | `*_function`: the function's name, or a specialized function's `specialized_name` (else its function's name) |
| Compute fields | `compute_descriptor`, same names; `support_binary_linking` is `support_external_binary_functions`, `options` is `function_options` |
| `static_linking_descriptor` (and the per-stage ones) | `linked_functions`: `functions`, `private_functions`, `groups`, by function name |
| Render `vertex_descriptor`, topology, amplification, indirect command buffers, vertex linking and options | `vertex_descriptor` (`input_descriptor`, `input_primitive_topology`, ...) |
| Colour attachments, sample count, alpha to coverage and to one, colour attachment mapping, fragment linking and options | `fragment_descriptor`; `blending_state` is `blending_enabled`, `alpha_to_*_state` is `alpha_to_*_enabled` |
| (none) | `fragment_descriptor` `depth_attachment_pixel_format` 651 and `stencil_attachment_pixel_format` 652 (any depth, any stencil) |
| `rasterization_enabled: false` | `rasterization_enabled: false` in both the vertex and the fragment descriptor |
| Tile fields | `tile_descriptor`, named as for compute |
| Mesh fields | `object_descriptor` (always present) and `mesh_descriptor`, without the `object_` and `mesh_` prefixes, and `fragment_descriptor` as for render |
| `shader_validation` (`MTLShaderValidation` Enabled 1, Disabled 2) | Default 0, Disabled 1, Enabled 2 |

**AIR-NT archive.** A Mach-O file: `MH_MAGIC_64`, cputype `0x01000013` (AGX), cpusubtype the GPU (g15s 419, g16g 403,
g17p 323, g17s 355), filetype 13. An `__AIR_DATA` segment holds the tables that eight `LC_NOTE`s point at. Each note
is 40 bytes (owner, offset, size 16) and points at `{u64 table offset, u64 count}`:

| Note | Entry |
| --- | --- |
| `AIR_METALLIB` | 40 bytes: MD5 of the metallib file, then u64 a, b, c. External file (c = 1): a = path offset in the string table. Embedded (c = 0): a, b = file offset and size. Sorted by MD5. applegpu-nt embeds a metallib of the specialized functions |
| `AIR_MODULE` | 40 bytes: SHA-256 of the function's bitcode (the metallib's `HASH`), u64 library index; sorted by hash |
| `AIR_DESCRIPTOR` | 56 bytes: 32-byte key, u64 offset, size and alignment of a flatbuffer in `__TEXT,__descriptor`: a pipeline's `AIRP` (alignment 16) or a binary function's `AIRF` (alignment 4); sorted by key |
| `AIR_OBJECT` | 36 bytes: a module (flags 0) or an `AIR_OBJECT_INDEX` entry (flags 4), the descriptor, and the code ranges in `__TEXT` (`__vertex`, `__fragment`, `__compute`, `__mesh`, with `__reflection`) |
| `AIR_OBJECT_INDEX` | 24 bytes: the modules of a linked object, the primary one first |
| `AIR_PIPELINE` | u32 records: render `[0, vertex object, fragment object]`, compute `[1, object]`, tile `[2, object]`, mesh `[3, object-stage object or 0xffffffff, mesh object, fragment object]`; the count is the number of pipelines |
| `AIR_HASHES` | Not read |
| `AIR_STRTABLE` | Strings; the count is in bytes |

The archive we write has the same commands and tables, with these differences: no GPU code (empty code ranges, so
only `__descriptor` in `__TEXT`), no `AIR_OBJECT_INDEX` and no `AIR_HASHES` entries, descriptor keys that are the
SHA-256 of the flatbuffer (how Apple derives them is not known), libraries referenced by path only (no embedded
metallib of specialized functions, so a specialized function's object names no module: `0xffffffff`),
`LC_BUILD_VERSION` iOS simulator at the runtime's version, and an `LC_UUID` from the file's SHA-256. Its cpusubtype
is the device's GPU when `-[MTLDevice architecture]` names one of the four chips above, and 0 otherwise (as in the
simulator). The layout, the order of the libraries and the library of each module, the pipelines in it, and the
binary functions and their function scripts match applegpu-nt's for the same script on each chip
(`test_mtl4_archive.py`).

### Swift overlay

A Swift app calls the MTL4 API partly through Swift's Metal overlay. The iPhoneOS SDK's `libswiftMetal.tbd` has 74
symbols that the runtime's `libswiftMetal` lacks: 59 for MTL4 and `MTLTensorExtents`, plus 15 for
`MTLTextureViewDescriptor.levelRange` / `sliceRange`, the `MTLLogicalToPhysicalColorAttachmentMap` subscript,
`MTLResourceViewPool.copyResourceViews`, `MTLArgumentEncoder.setDepthStencilStates` and
`MTLIOCreateCompressionContext`. An app that imports any of them fails to launch with "symbol not found".

`libswiftMetal_x86sim.dylib` provides all 74. Its source is `host/simshim/swiftmetal/`, and
`build/mac-build-arm64-shims.sh swiftmetal` builds it into `host/simshim/arm64/compat/`.

* It is a Swift module named `Metal` over the Metal clang module, the way Apple builds its overlay
  (`-module-name Metal -import-underlying-module`). It makes the same declarations as the SDK's
  `Metal.swiftmodule/arm64e-apple-ios.swiftinterface`, so the compiler gives each function the mangled name that
  apps import, with the same calling convention. That includes the async entry points and their async function
  pointers (`...YaKF` and `...YaKFTu`).
* Each function calls the Objective-C method it wraps on whatever object the app passes in. The SDK's
  `Metal.apinotes` hide those methods from Swift as `__...`. Arrays go as a pointer and a count, a `Range<Int>` as an
  `NSRange`, and errors are the `NSError` the method returns. The async functions call the `completionHandler:`
  variants.
* What libsimshim refuses comes back as that refusal, never as a crash. A make method throws its `NSError`, the
  counter-heap resolve returns nil, and a void call logs `refused: ...`. Two calls check first and refuse when the
  runtime cannot take them: `setDepthStencilStates`, because the runtime's argument encoders lack the selector, and
  `MTLIOCreateCompressionContext`, which is looked up in libsimshim at the time of the call.
* `MTLTensorExtents.init?(_:)` and `extents` work for real (`initWithRank:values:`,
  `extentAtDimensionIndex:`). Swift emits only the allocating entry (`fC`) of a non-`@objc` convenience init, but the
  SDK's tbd also lists the initializing entry (`fc`), so a small C function (`mtl4_overlay_init.c`) provides it.
* It imports no `MTL4*` or `MTLTensor*` class. Those classes are libsimshim's, not the runtime Metal's, so a class
  reference would not bind. The only classes it imports are `NSArray`, `NSError` and `NSFileHandle`. It does not
  depend on libsimshim.
* It **re-exports** the runtime's `/usr/lib/swift/libswiftMetal.dylib` (`LC_REEXPORT_DYLIB`). Its other
  dependencies are libSystem, libobjc, CoreFoundation, Foundation, `libswiftCore`, `libswift_Concurrency` and
  Swift's weakly linked Darwin, Dispatch, ObjectiveC, CoreFoundation and XPC overlays. All of them are in the
  runtime's dyld cache.
* Its install name is `@rpath/libswiftMetal_x86sim.dylib`. When the launcher's device-app converter
  (`tools/launcher/core/src/flatmetal.rs`) installs an app, it handles each Mach-O that imports from
  `/usr/lib/swift/libswiftMetal.dylib` a symbol the dylib exports, as follows:
  * It rewrites that `LC_LOAD_DYLIB` in place to `@rpath/libswiftMetal_x86sim.dylib`. The new path, 33 characters,
    fits in the original 64-byte command, and the dylib ordinal is unchanged.
  * It adds an `LC_RPATH @loader_path/<path to the app's Frameworks/>` unless the Mach-O already has one that
    reaches it.
  * It copies the dylib into the app's `Frameworks/` before re-signing. The dylib comes from the tree, or from
    `X86SIM_SWIFTMETAL_DYLIB`.

  The app's other overlay imports still resolve, through the re-export. A Mach-O with no header room for the rpath
  keeps its Swift imports on flat lookup to libsimshim (below), and the converter notes it.

How it is built (`host/simshim/swiftmetal/build.sh`): Xcode 27.3's simulator SDK has empty MTL4 headers. The Swift
is therefore compiled for `arm64-apple-ios26.0` against `iPhoneOS.sdk`. The objects' `LC_BUILD_VERSION` is then
retagged to the iOS simulator, as `devapp.rs` retags device apps, and they are linked against `iPhoneSimulator.sdk`.
That way the re-export and every import are checked against the simulator's own tbds, and ld64.lld signs the
result. The script also checks the export list (exactly the device tbd's overlay symbols minus the simulator's),
the re-export, and the absence of any Metal class import. ld64.lld's `-dead_strip_dylibs` would drop the re-export,
so the script does not pass it.

libsimshim also keeps 12 C entry points for the synchronous calls, for a Mach-O the converter could not rewrite
(flat lookup): `commit(_:options:)`, `addResidencySets`, `removeResidencySets`, `useResidencySets`, the three
`barrier(...)` forms, `setViewports`, `setScissorRects`, `setVertexAmplificationCount(_:)`, and the synchronous
`makeRenderPipelineState`, `makeComputePipelineState` and `makeRenderPipelineStateBySpecialization`. Each is a C
function with Swift's calling convention: `swiftcall`, self in `swift_context`, errors in `swift_error_result`. The
dylib has the same 12 too.

### Sparse resources

MTLSimDriver makes no resource state encoder, and MetalSerializer carries no mapping change. libsimshim and metalhostd
carry them to mtlvk instead (requests 76-79, commands 95-96, HELLO feature `VKMTL_FEATURE_SPARSE` 0x100;
`linux/mtlvk/src/conn/sparse.rs`). At the first sparse question, libsimshim makes a 16 KiB sparse heap, the device's
carrier heap. If metalhostd returns nil, the device offers no sparse resources.

* **Heaps.** A sparse heap is an mtlvk pool, a `VkDeviceMemory` of its own. MetalSerializer drops `sparsePageSize`,
  so libsimshim tags the page size into the low bits of the heap's size and metalhostd takes it off
  (`vkmtl_sparse_shim.h`). A placement heap gets a pool of its own at the first mapping onto it. Its placed
  resources keep their own memory, so a mapping over bytes the heap placed a resource at is refused.
* **Tiles and mip tails.** `vkmtl_sparse_layout_of` (`vkmtl_sparse_carrier.h`) gives every tile and tail, with
  twins in mtlvk and in `suite/sparse_layout.py`. libsimshim uses it with Apple's pixel format table to answer
  `sparseTileSize*`, `firstMipmapInTail`, `tailSizeInBytes` and the sparse tiers (tier 1).
  * A tile is the texels one page holds: a 16 KiB hardware tile, grown 2x2 for 64 KiB pages and 4x4 for 256 KiB.
  * A Metal tile binds as its hardware tiles, in raster order from the page's first byte.
  * A slice's tail is first the hardware tiles of the levels between Metal's tail and Borealis's, then Borealis's
    own tail of the slice.
  * mtlvk checks every texture against the device's sparse image requirements and refuses one the device lays out
    differently.
* **Mapping changes.**
  * `resourceStateCommandEncoder` is a compute encoder of the same command buffer that never dispatches. It names
    each object with `useResource` / `useHeap` and sends each change as an op of a carrier at buffer index 30.
    metalhostd ends the encoder, sends each op as `C_SPARSE_TEXTURE` / `C_SPARSE_BUFFER`, then begins the encoder
    again.
  * The MTL4 queue's `updateTextureMappings`, `copyTextureMappingsFromTexture`, `updateBufferMappings` and
    `copyBufferMappingsFromBuffer` commit a Metal 3 command buffer on the queue's own Metal 3 queue, in queue order.
  * mtlvk commits and waits for the command buffer's work so far. The runtime then waits for every command buffer
    committed and every upload recorded before the change, binds with `vkQueueBindSparse`, and waits for the bind.
    The command buffer then goes on.
  * A sparse heap hands out its free pages. An MTL4 update names heap pages (`heapOffset`, in the resource's page
    size).
  * An unmapped tile reads zero and drops writes. Borealis's `residencyNonResidentStrict` is required.
* **Refusals.** A refused change fails its command buffer. A refused MTL4 mapping update also makes the queue refuse
  its later commits, because their work would read other memory than the app's.

### Refused

Anything below is refused, never silently dropped:

* A method that makes an object returns nil and an `NSError`.
* A void method on a command buffer marks the command buffer as refused. The commit then runs none of its work and
  passes the error to the feedback handlers.
* A selector that a class does not implement is refused the same way. It returns zero instead of raising.

Every refusal is also printed to stderr as `refused: ...`.

These are the refused features:

* `MTLTensor`, and machine-learning pipelines and encoders.
* A function handle's `gpuResourceID` (intersection function buffers the GPU writes), and a pipeline-independent
  handle of a function that is not `[[visible]]`.
* Visible function tables at the vertex, tile, object and mesh stages, in argument buffers, and from
  `-[MTLDevice newVisibleFunctionTableWithDescriptor:]`; a table of more than 1014 entries (one `setBytes` record).
* Vertex linked functions, and private fragment linked functions (the native fragment links only functions a table
  can hold).
* A stitched function in a pipeline data set serializer's capture or an MTL4Archive lookup (see "Stitched
  functions").
* `-[MTL4Archive newBinaryFunctionWithDescriptor:error:]` with a specialized (or stitched) function descriptor: the
  archive keys such a binary function by bitcode only Apple's compiler makes (see "Pipeline data sets").
* Tile threadgroup memory (`setThreadgroupMemoryLength:offset:atIndex:`, `[[threadgroup(n)]]` tile arguments),
  threadgroup barriers in tile functions, multisampled tile pipelines and the other tile refusals of `tile.md`.
  Tile render pipelines themselves run natively.
* Binary linking, and a call stack depth or preloaded libraries, on a mesh render pipeline.
* Counter heaps of a type other than timestamp. Every counter heap where mtlvk refuses `TS_INFO` (timestamps with
  fewer than 64 valid bits) or where metalhostd or mtlvk predates timestamps: `newCounterHeapWithDescriptor:error:`
  answers nil and why.
* `writeTimestampIntoHeap:atIndex:` or `resolveCounterHeap:...` while an encoder of the command buffer is open; a
  heap of another device; entries past the heap's count; a resolve into a range shorter than its entries.
* Sparse resources (heaps, `resourceStateCommandEncoder`, placement sparse textures and buffers, and the queue's
  mapping updates) when mtlvk offers none (no `VKMTL_FEATURE_SPARSE`): a device without sparse binding, sparse
  buffers or `residencyNonResidentStrict`. Where it offers them, these are refused:
  * Textures:
    * a sparse texture in a format the simulator decompresses (ASTC, ETC / EAC, PVRTC);
    * a sparse texture or buffer that is not Private;
    * a 3D sparse texture with a mip tail;
    * a multi-planar format, or a texture type or sample count the device has no sparse residency for (multisampled
      sparse textures on g17s);
    * a texel size that is not a power of two up to 256 bytes;
    * a texture the device lays out differently from `vkmtl_sparse_layout_of`.
  * Mapping changes:
    * a Metal 3 mapping of a placement sparse texture;
    * an MTL4 mapping of a resource that is not placement sparse, onto a heap that is not a placement heap, past
      the heap's end, or over a resource the heap placed;
    * an indirect mapping onto a placement heap;
    * copies between resources of different page sizes, and between a mip tail and a tile;
    * counter sample buffers on a resource state pass.
  * `maxCompatiblePlacementSparsePageSize` is kept but not enforced.
* Fragment residency queries that use the graphics information heap require the IH form
  in the native driver (ISR2.md). A direct read-only texture uses the same resource
  index in slots 47 and 51. The device still needs strict non-resident reads.
  Indirect indices and writes in this layout are refused.
* `setResource:atBufferIndex:` on an argument table, except a visible function table's `gpuResourceID` at the
  compute or fragment stage (see "Resource IDs in buffer slots").
* An argument-table address or resource ID that matches no live object whose `gpuAddress` or `gpuResourceID` the
  client has read.
* On the native path, a vertex bind stride above 65535, and attribute strides in an indirect command buffer (see
  "Attribute strides").

### Stitched functions

`MTL4StitchedFunctionDescriptor` is made the way Metal 3 makes a stitched library. `m4_stitched_function`
(`simshim_mtl4.m`) builds an `MTLStitchedLibraryDescriptor` of the descriptor's functions and its graph, and the
device's `newLibraryWithStitchedDescriptor:` stitches it through the client's compiler connection: MTLSimDriver has
no stitching of its own (`MTLSimDevice` implements no `newLibraryWithStitchedDescriptor:`), so this is `_MTLDevice`'s,
as for every library. The function of the graph's name in that library is a library function like any other: a
pipeline that links it sends it to metalhostd with its library ("Linked functions and function tables"). Coverage
`compute/stitched_library` (Metal 3) and `mtl4/stitched_binary_linked` (an MTL4 binary function) call one through a
visible function table, and both pass on the x86 loop (2026-12-16).

Still refused by name: the pipeline data set serializer records no stitched function (a note on stderr; Apple's
scripts carry them as `stitched_libraries`), and an MTL4Archive lookup with one fails, as one with a specialized
function does.

## Residency sets

`host/simshim/compat/simshim_residency.c` handles the residency-set calls as follows:

| Call | In the client | What metalhostd then sends |
| --- | --- | --- |
| `device newResidencySetWithDescriptor:error:` | Makes an `X86SimResidencySet` (conforms to `MTLResidencySet`) holding a label, the staged allocations and the committed allocations | Nothing |
| `addAllocation(s)`, `removeAllocation(s)`, `removeAllAllocations`, `containsAllocation:`, `allAllocations`, `allocationCount` | Act on the staged list | Nothing |
| `commit` | Staged allocations become committed | Nothing |
| `requestResidency`, `endResidency` | Nothing, because every buffer and texture lives in mtlvk's Vulkan memory from creation to release | Nothing |
| `allocatedSize` | The sum of the committed allocations' `allocatedSize` | Nothing |
| Encoder `useResidencySet(s):` on a render or compute encoder | `useResources:` for the committed buffers (read/write) and textures (read, plus write with ShaderWrite usage); `useHeaps:` for heaps | `C_RE_USE` / `C_CS_USE` in that encoder; heaps as `C_TOUCH` of their resources at the end |
| Encoder `useResidencySet(s):` on any other encoder (parallel render, blit) | The sets are handed to the encoder's command buffer and handled as in the next row | As in the next row |
| Command buffer `useResidencySet(s):`, queue `addResidencySet(s):` / `removeResidencySet(s):` (Metal 3 and MTL4) | The sets are kept on the object. At `commit`, one compute encoder is appended that only declares the committed allocations of the queue's and the command buffer's sets | `C_CS_BEGIN`, `C_CS_USE`..., `C_CS_END` (plus `C_TOUCH` for heaps), after the command buffer's work |

A residency set here grants reach, not residency. A shader can reach the set's allocations through GPU addresses
and resource IDs without any command naming them. mtlvk needs to know those allocations to order the work and to
refresh any buffer it keeps its own copy of. It collects everything a command buffer reaches and refreshes its
copies around the whole command buffer (`touched` in conn.rs). A declaration in a trailing encoder therefore counts
as much as one in the encoder that reads.

A kernel that stores through an address it loaded from memory is recorded as writing memory (`compute.py`,
`FLAG_WRITES`). Apple's metadata marks only the slots a kernel stores through directly, so it does not cover these
stores.

## Ordering

The replay first put an MTL4 compute encoder's dispatches on a serial Metal 3 encoder. Metal 3 tracks a buffer as a
whole, so a serial encoder ordered every dispatch after the last one that wrote the same buffer, even when the two
wrote disjoint ranges. MTL4 runs those dispatches together. On native AGX every kernel with a buffer also counts as
reaching memory through loaded addresses: Apple's metadata does not say whether it does (metal2vulkan
`pipeline/agx.rs`). So a serial encoder ordered each dispatch after any earlier write, even into separate buffers.

`modern_mtl4_replay_cost` measured this on g15s (median of repetitions 1-4, GPU time per command buffer):

| K dispatches | serial, one buffer (the old replay) | concurrent, one buffer (the replay now) | concurrent, barrier after each | serial, own buffers |
| --- | --- | --- | --- | --- |
| native, 256 x 64 threads | 373 us (255 barriers) | 54 us (0) | 430 us (255) | 427 us (255) |
| native, 64 x 1024 threads x 2048 steps | 3550 us (63) | 467 us (0) | 3181 us (63) | 2505 us (63) |
| plain, 256 x 64 threads | 610 us (255) | 46 us (0) | 618 us (255) | 50 us (0) |
| plain, 64 x 1024 threads x 2048 steps | 2314 us (63) | 282 us (0) | 2339 us (63) | 296 us (0) |

So the replay now opens a concurrent encoder and places a barrier only where the app does. That is about 7 times
faster when an encoder's dispatches are independent, and no slower when the app puts a barrier after each one.

Those numbers come from the suite, which builds its encoders in metalhostd. In an app, every compute encoder reached
mtlvk serial, the replay's concurrent ones included: Apple's serializer drops the dispatch type (see "Serializer
carriers"). On pc, the metal4 app's 962 compute encoders in one run all logged `dispatch type 0` (`MTLVK_LOG_PASSES`).
libsimshim now carries the type.

A render barrier (`C_RE_BARRIER`, or Metal 3's `memoryBarrierWithScope:afterStages:beforeStages:`) ends the rendering
and begins it again where a draw since it began may have written memory. Native draws do not say what their functions
write, so a barrier after one ended nothing. `modern_mtl4_render_barrier` then drew wrong pixels on g15s, native only:
the second draw's vertex stage read the flag before the first draw's fragments stored it. Since metal2vulkan
f9a993f9f, a native draw counts as one that may write, for the barrier alone. The case's pass is now two renders
(two TA and two 3D kicks) instead of one, as in plain.

## Serializer carriers

Apple's MetalSerializer carries every encoder call of a simulator app to metalhostd, but it drops three things:

* A compute encoder's dispatch type. A segment header holds only the encoder type, and metalhostd's deserializer opens
  every compute encoder with `computeCommandEncoder`.
* Attribute strides (see "Attribute strides").
* `barrierAfterQueueStages:beforeStages:` (iOS 26). `_MTLCommandEncoder`'s raises, and the parallel render encoder has
  none.
* A render encoder's memory barriers. The serializer writes `memoryBarrierWithScope:afterStages:beforeStages:` and
  the resource form, but metalhostd's deserializer reads each and calls nothing
  (the texture barrier too, iOS 27.3 MetalSerializer). Apps' render barriers, and the Metal 4 replay's barriers between
  draws, never reached mtlvk; only the suite, which writes the wire itself, sent `C_RE_BARRIER`.

`host/simshim/compat/simshim_carry.m` carries them in calls the stream holds, once metalhostd has answered a handshake
(`host/metalhostd/vkmtl_proto.h`, "x86Sim serializer carriers"). The client writes `VKMTL_CARRY_MAGIC` into a Shared
buffer and reads its `gpuAddress`, and metalhostd answers in the buffer's header before that call returns. The first
two need no wire command or HELLO bit. A metalhostd that does not answer gets no carrier, and the client logs what is
carried (`simshim carry: metalhostd carries compute dispatch types: yes, attribute strides: yes, queue barriers: yes,
render barriers: yes`).

* **Dispatch type.** A concurrent compute encoder's first command is `memoryBarrierWithScope:` of
  `VKMTL_CARRY_SCOPE_TAG | MTLDispatchTypeConcurrent`. Metal's scopes are bits 0-2, and the stream holds a scope's
  low 16 bits. metalhostd rewrites the encoder's `C_CS_BEGIN` with the type, and records no barrier.
* **Stride.** A bind with a stride becomes the same bind without one, at offset `VKMTL_CARRY_OFFSET(offset, stride)`:
  bit 63 set, the stride in bits 40-62, the offset in bits 0-39. The serializer writes an offset as it is given.
  metalhostd sends the stride command (`C_RE_BUFFER_STRIDE` and the rest above). Bytes with a stride go into a Shared
  buffer of their own, bound at offset 0.
* **Render carrier.** A render encoder's carriers are updates of a fence of the device's own, made once for it:
  the serializer writes `updateFence:afterStages:`'s 32 stage bits as they are (command 24), and the deserializer
  calls it with them. Metal's render stages are bits 0-4, so stages with `VKMTL_CARRY_FENCE_MASK` (0xfff00000) bits
  are a carrier. metalhostd's render encoder takes them and records no fence update.
* **Render barrier.** `memoryBarrierWithScope:s afterStages:a beforeStages:b` on a render encoder is the carrier
  fence's update with stages `VKMTL_CARRY_FENCE_RBAR | (s & 7) << 10 | (a & 0x1f) | (b & 0x1f) << 5`. The resource
  form takes scope buffers and textures (iOS has no `textureBarrier`). metalhostd
  sends `C_RE_BARRIER` among the pass's commands, between the draws it orders. It answers that it carries them only
  where mtlvk's HELLO offered `FEATURE_RE_BARRIER` 0x200; otherwise the client says once that they are dropped.
* **Queue barrier.** `barrierAfterQueueStages:a beforeStages:b` on a compute encoder is two memory barriers, of scope
  `VKMTL_CARRY_QBAR_TAG | pack(a)` and then `VKMTL_CARRY_QBAR_TAG | VKMTL_CARRY_QBAR_BEFORE | pack(b)`. `pack` puts
  MTLStages in 10 bits: Vertex to Mesh as they are, ResourceState to MachineLearning at bits 5-9, and any other bit
  (`MTLStageAll`) as every stage. On a render encoder it is the carrier fence's update with stages
  `VKMTL_CARRY_FENCE_QBAR | pack(a) | pack(b) << 10`. On a blit encoder it is a `fillBuffer:` of the handshake's buffer
  at range `{VKMTL_CARRY_QBAR_FILL_AT + pack(a), 1 + pack(b)}`, value `VKMTL_CARRY_QBAR_FILL_VALUE`. A parallel render
  encoder keeps its barrier for the next render encoder it makes, or makes one for it at `endEncoding`. metalhostd
  sends `C_QUEUE_BARRIER` 100 `{u64 after, u64 before}` among the encoder's commands (a render encoder's in its pass)
  and records no barrier or fill. It answers that it carries queue barriers only where mtlvk's HELLO offered
  `FEATURE_QUEUE_BARRIER` 0x2000; otherwise the client refuses each one by name. mtlvk calls metal2vulkan's
  `barrier_after_queue_stages` on the encoder (a blit encoder where none is open). metal2vulkan already orders render
  passes, blits and acceleration structure builds after all earlier work, so the barrier only adds one before the next
  dispatch where the encoder has written something.

`X86SIM_CARRY=0` turns the carriers off.

`tests/metal/native/test_simshim_carry.py` checks that both sides agree. The MetalCoverage cases
`render/vertex_*attribute_stride*` and `compute/stage_in_*attribute_stride*` cover the buffer, offset, bytes and array
forms. All eight pass on the x86_64 loop.

## Tests

| Where | What |
| --- | --- |
| `suite/cases/modern_residency.py` | The residency wire: a command buffer's set, an encoder's set, a heap in a set, and a render pass reading through a GPU address |
| `suite/cases/modern_address.py` | Kernels that store through addresses they read from memory, with a bound-slot kernel as the control |
| `suite/cases/modern_mtl4.py` | The wire the MTL4 replay sends. `modern_mtl4_compute_render`: a dispatch writes a buffer that four draws read through a fragment table that changes between them. `modern_mtl4_barriers`: two dependent dispatches, then two passes, the second sampling the first. `modern_mtl4_render_barrier`: a barrier between two draws of one pass, where the first draw's fragments store a flag that the second draw's vertex stage reads. `modern_mtl4_compiler`: a compute pipeline whose kernel calls a private linked function (`CPS_LINK`). `modern_mtl4_binary_linked`: a table holding a statically linked function and two `MTL4BinaryFunction`s, filled by name and with `functionHandleWithBinaryFunction:`. `modern_mtl4_binary_table`: a table of binary functions only, re-filled between two commits (`VFT_SET` again). `modern_mtl4_fragment_binary`: a fragment table over fragment `binaryLinkedFunctions` (`RPS_LINK`). The `modern_mtl4_mesh_*` and `modern_mtl4_object_payload` cases each mirror a Metal 3 mesh case (`MESH_MIRRORS`) through argument tables: tables that change between draws, a threadgroup grid, fragment attributes, a pipeline rebuilt for a depth pass, an object stage with a payload, an indirect draw, and mesh textures and samplers. Values and pixels are checked exactly |
| `suite/cases/modern_mtl4_cost.py` | `modern_mtl4_replay_cost` measures the replay's ordering (see "Ordering"). K independent dispatches write disjoint ranges of one buffer (the replay orders them: K - 1 barriers), timed against a concurrent encoder without and with a barrier after each dispatch, and against a serial encoder over separate buffers. The timed waits print GPU time and barriers. Values are checked exactly |
| `suite/cases/modern_compute.py`, `suite/cases/modern_sparse.py` | Sparse resources on the wire.<br>• `modern_sparse_kernel_residency` and `modern_sparse_fragment_residency`: a Metal 3 sparse heap's texture with two of its four tiles mapped, read with `sparse_read` / `sparse_sample`. Also checked: the tile, the tail and `usedSize`.<br>• `modern_sparse_mtl4_buffer_mappings` and `modern_sparse_mtl4_texture_mappings`: a placement heap's pages mapped, written, unmapped, remapped to other tiles and heap offsets, and copied between resources, including a copy of an unmapped tile.<br>• `modern_sparse_mtl4_texture_tail_64k`: level 0's tile and the mip tail at 64 KiB pages, the tail unmapped by naming a later level, then mapped again.<br>• `modern_sparse_heap_unmap_move_indirect`: a sparse heap's unmap, indirect map, and moves (one onto a mapped tile), with `usedSize`.<br>Values, residency and the tile and tail answers are checked exactly |
| `suite/cases/modern_mtl4.py` `modern_mtl4_timestamps` | Counter heap timestamps around two dispatches, a render pass and the command buffer's edges, then a third dispatch and a timestamp in a second command buffer. Checks (`P_CHECK_TIMES`, `P_CHECK_SAME`): each timestamp is written, none is before the one before it, and their span is within the command buffers' GPU time (plus 1 us); each resolve copies the entries exactly; entries invalidated between the commits resolve as 0; the header and the work's results are untouched |
| `test_mtl4.py`, `test_residency.py`, `test_sparse.py` | The command streams above, checked offline, and that the timestamp numbers agree across wire.py, mtlvk, metalhostd and libsimshim. `test_sparse.py` also checks the tile and tail rule's Python, C and Rust twins against each other |
| `tests/metal/coverage/t_mtl4.m` | `mtl4/counter_heap` (the heap object, entry size, frequency, invalidate), `mtl4/timestamps` (an MTL4 command buffer: timestamps around dispatches and a pass, nonzero, in order, within the commit feedback's GPU time; the resolve into a buffer equals `resolveCounterRange:`), `mtl4/table_texture` (a texture bound in an argument table by its resource ID) |
| `test_mtl4_archive.py` (with `m4tool.c`) | `simshim_mtl4_archive.c` on the host: pipelines scripts written back, constant values, library labels, binary functions, the Air pipeline script of each pipeline kind and its flatbuffer, archives written, read and looked up (hits, misses, other function hashes, binary functions, universal files), and malformed archives and scripts. With Apple's toolchain, for g15s, g16g, g17p and g17s: applegpu-nt builds our scripts, every pipeline and binary function of its archives is found and changed descriptors are not, our archives have its layout, library order, pipelines and binary functions, its Air pipeline scripts and binary function script are ours, and it rejects a mistyped constant |
| `tests/metal/coverage/t_mtl4_archive.m` | In an app: `mtl4/serializer_script` (the script of a compiler's pipelines, then a specialized pipeline run), `mtl4/archive_compute` (an archive written, opened and looked up across two libraries; the found pipelines run and are checked on the CPU; misses fail with `CompilerError` 1), `mtl4/archive_render` (a render pipeline from an archive draws, every texel checked), `mtl4/archive_binary_function` (a binary function captured, in the script, written and found in an archive; a miss fails with `CompilerError` 1), `mtl4/archive_binary_linked` (a pipeline that links a binary function, both from an archive, calls it through a visible function table, checked on the CPU), `mtl4/archive_errors` |
| `tests/metal/coverage/t_residency.m` | Residency sets in an app on each GPU, plus `residency/metal4`: the device claims family 5002 and answers the MTL4 factory methods |
| `tests/apps/games/metal4` | A device-built iOS 26 Swift app that uses Metal 4 unconditionally: MTKView, an MTL4 queue with the layer's residency set, argument tables, the MTL4 compiler, a depth pass, feedback handlers, and `waitForDrawable` / `signalDrawable` |

Every case runs on the native path: the Apple compiler worker compiles each pipeline and the Borealis driver runs
it, with no fallback.
