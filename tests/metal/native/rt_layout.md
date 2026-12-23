# Apple-compiled Metal ray tracing on Borealis

How a ray-tracing kernel made by Apple's Metal compiler runs on Borealis: what it needs from the driver, what the
worker checks, and what is refused.

Ray tracing is for the test suite. The device enables it only in an mtlvk built with the `ray-tracing-test` feature, and
no environment variable turns it on. A shipping build makes no ray tracing state and refuses the `modern_rt_*` cases by
name.

## Driver interface

A ray-tracing stage asks for the ordinary Metal buffers and, in front of them, for a fixed set of driver entries in its
pointer table. `rtmeta.py` maps each entry to its role and refuses any layout that is not this one.

| Role | What the driver supplies |
| --- | --- |
| launch context | threadgroup position and volume of the dispatch, as for a Vulkan ray query |
| request | the record the hardware reads for a trace; its first 8 bytes also go into a uniform |
| structure table | 16-byte entries by structure ID: the address of each acceleration structure |
| stack layout | the packed layout of the shader call stack, its end offsets and its parameter record |
| scratch entries | zeroed memory of the kick |

A structure is named by an ID, not by an address: `gpuResourceID`, and the value `setAccelerationStructure` binds, are
indices into the structure table. The driver gives an ID only to a structure whose image is aligned to 16 KiB.

G15S, G16G and G17P run the same code and take the same entries (GEN1). G17S has its own code; it asks for the same
entries but one and gets M5 values. Vulkan ray queries of Borealis use the same hardware protocol with their own stack
layout, so a launch of an imported kernel uses its own intersection table and never shares a compute stream with a
native ray query.

The stack must hold the bytes each kernel keeps per thread. The metadata gives that number, and the kernel tells the
driver by it which layout it needs:

| Kernel | GEN1 bytes per thread | G17S bytes per thread |
| --- | ---: | ---: |
| intersector over triangles | 72 | 40 |
| intersector over static instances | 92 | 72 |
| intersection query over triangles | 276 | 244 |

## G15S dispatch and missed rays

G15S lost rays that leave one instance without a hit and go on into another. The triangle program that Borealis puts in
the table for imported kernels had dropped an action on that way. With it corrected, all 14 static instance cases match
on an M3 Pro, the overlapping instances included. A driver names `RI92` when it has the correction, and the worker sends
this kind of kernel to no other G15S driver.

## Linked intersection functions

A kernel may be linked with intersection functions of its own. Metal's own lookup in an intersection function table is
not used: the launch gets a copy of the intersection table in which every entry of the function's class (boxes or
triangles) points at one launch program, made by Apple's compiler from the user's functions and a small entry of ours:

* `__isim_box_dispatch` calls the function of the geometry ID;
* `__isim_opaque_filter` keeps opaque triangles from the filter, as Metal does;
* `__isim_instance_box_dispatch` is a switch on the table index, for boxes behind an instance.

The entry is the last program of the pipeline, and no function handle names it. `intersection_air.py` writes these
entries, and `intersection.py` checks the compiled result.

### Native wire and launch

Request 50 (`CPS_NEW_LINKED`) carries ordered linked function IDs. MTLB TYPE 6 selects the intersection importer.
Requests 38-40 create the pipeline-specific table and set its functions and buffers. Command 67 binds the table or clears
the argument with zero. The direct argument is buffer 1, after the acceleration structure in buffer 0. The importer
retains the ISF1 entry addresses and adds an IFT3 launch record:

| Bytes | Field |
| --- | --- |
| 0 | `IFT3` |
| 4 | u32 size of the launch program, the last bytes of the code, 64-byte aligned |
| 8 | u16 half registers, 1..112 |
| 10 | u16 buffer count, 0..4 |
| 12 | u16 literal bytes, 4..96 |
| 14 | u8 class: 0 boxes, 1 triangles |
| 15 | u8 zero |
| 16 | a distinct buffer index (< 31) per buffer, then the literals |

| Driver bytes | Boxes, 1 or 2 functions | Triangles, 1 function | Boxes behind an instance, 1 to 4 functions |
| --- | --- | --- | --- |
| g15s | 72 | 92 (RI92) | 92, needs IB3G |
| g16g, g17p | 72 | 92 | 92, needs IB3G |
| g17s | 40 | 72 | 72, needs IB3 |

Every other combination is refused. A driver that decodes the record names it in its accept string: IF3 on g15s and
g17s, IF3H on g16g and g17p, whose kernels link another version of the ray-tracing runtime than g15s's. Apple's compiler
still gives the three GEN1 chips the same launch: over the four suite cases with linked functions and the eleven of
`suite/cases/rt_box_instances.py`, 14 of the 15 replies differ from g15s's in the chip's name and in one constant of the
traversal that belongs to the runtime's version, and the fifteenth (`modern_rt_opaque_anyhit_mask`) in the immediates of
that same traversal. All fifteen pass on the three chips.

The runtime's table buffer holds a small header, one or two native function addresses and 31 buffer addresses. The bound
functions must match the linked order. The encoder checks the owner, the kind of structure and the table storage again at
dispatch. A dispatch with such a table has a command of its own: no other traversal joins its stream, before or after it.

The worker changes the kernel in same-length places only, so that the hardware takes its programs from the launch's own
table while the kernel still sees that a table is bound. It refuses a kernel in which it does not find each of these
places exactly once. For two boxes the supported table offsets are exactly [0, 1]. Other nonzero offsets and dynamic
table permutations are refused. A triangle function may take only the primitive and instance IDs.

**Box leaves on G17S.** Bit 0 of a box leaf's first byte must be clear. A structure that a ray starts in takes a leaf with
the bit set for instance records and never launches a box program, so every ray missed. Below an instance both forms work.
Measured on an M5 Pro:

| Low byte | Boxes as the direct root | Boxes below an instance |
| --- | --- | --- |
| 0x81 | miss | hit |
| 0x80 | hit | hit |
| 0x82 (capacity 1) | miss | miss |
| 0x80 with the box count in bits 1-4 | miss | miss |

#### Boxes behind an instance

Only with a driver that names IB3 (g17s) or IB3G (g15s, g16g, g17p) (`suite/cases/rt_box_instances.py`, outside the
default suite). They pass on all four chips.

The function to call is table entry *instance offset + geometry offset*. The geometry's offset is kept in the box leaf's
record, above the marker in the low byte of its first word, and written by `agx3_leaf.comp` (GEN1) or
`agx3c_legacy_leaf.comp` (G17S) from the array given to `isim_cmd_build_boxes()`. The instance's offset is
kept in its instance record, above the four options, and written by the second pass of `isim_instances.comp`. The compiled
launch reads both in the same places on all four chips. The translated path reads the
instance's offset as Vulkan's 24-bit SBT record offset. Both kinds must be below 2^24. An index past the table accepts
nothing (undefined in Metal).

A function may take any of the ray's four values, the primitive, geometry, instance and user instance IDs, the two
offsets, and read-only `device` or `constant` buffers of any type. Two functions that name the same table buffer with the
same type share it. Mask, transform and user ID need no code here: the traversal and the instance record have them.

**Triangles in the same scene.** The launch forces every primitive opaque, so a triangle goes to the default program and
never to a box function. Metal does the same with an opaque triangle. It would hand a non-opaque one to the table's
function, which is undefined for a box function.

Refused by name:

* more than 4 functions, or functions of different kinds in one table;
* two functions that read one table buffer as different types;
* a function that writes a table buffer, takes a ray payload, or reads a `constant` reference that needs a constant
  program of its own;
* offsets of 2^24 and more;
* a structure built where the driver could not write its offsets.

**Non-opaque triangles.** Only the GPU sees an instance's options, which beat its geometry's opacity. So the instance pass
marks a word of that build's own when an instance with a mask has the NonOpaque option over triangles, or no opacity
option over non-opaque ones. A command buffer that launches box functions over a marked structure ends with
`InvalidResource`, and the log names the reason (`suite/cases/rt_box_refused.py`). Building such a structure, or tracing
it with any other kernel, is fine. The mark does not know the rays: a kernel is refused too when its ray mask passes those
instances by, or when it forces every primitive opaque.

**Structure kinds.** The runtime refuses a dispatch by name when a structure bound at a buffer index the kernel uses is
not of the kind its rays trace, for direct and indirect dispatches: an instance structure under a kernel without
instancing, or boxes or triangles alone under one with it. A structure that no build has written is refused too. The kind
is the one of the last build in commit order. A structure in an argument buffer is not checked: only the GPU reads which
one it is, and a trace of the wrong kind returns wrong hits.

App-side tables of the plain (non-native) translator are not part of this.

## Admission rules

* Compute on g15s, g16g and g17p requires exactly the driver entries that `rtmeta.decode()` accepts.
* Intersectors over triangles: the bytes per thread above, one kind of trace in the whole kernel, and a request from the
  driver's record.
* Intersection queries over triangles: the bytes per thread above, no instancing, and candidate records at the places the
  layout gives them. On G17S a driver must also name RQ3; the default driver does not.
* Intersectors over static instances: the bytes per thread above and one kind of trace. On g15s the driver must name RI92.
* Mixed requests, instanced queries, motion and other kinds are refused.
* Fragment stages are decoded and refused.
* Intersection function tables: one table at buffer 1, and only the shapes of "Native wire and launch". The driver must
  name the chip's word there. Binding a table whose pipeline is not native, visible function tables in ray-tracing kernels, and
  curves are refused.

## g17s

G17S (M5) keeps each query's candidates in the thread's own part of the stack, ten records of 20 bytes, and needs a
triangle program of its own for them. The driver keeps two tables, one for intersectors and one for queries, and never
mixes the two in one stream. The words the driver supplies per launch come from `hk_m5_rq_apple_words()`, the table from
`hk_m5_rt_build_apple_tri_program()` and `hk_m5_rt_fill_compute()`.

## Implementation

* Recipe (`compute.py`): FLAG_RAY_TRACING; the 16-bit field at byte 82 carries the required driver bytes per thread. A
  linked kernel also sets FLAG_LINKED (64). A visible-function table leaves the field zero. Linked ray tracing uses the
  ISF1/IFT3 trailer and retains the driver byte count.
* Driver (Mesa `hk_isim_compute.h`, `hk_gen1_query_state.c`): writes the driver words per launch from the native ray-query
  launch context, swaps a structure's address bound in a buffer slot for its ID, and uses the same layout for cached
  state, driver words and the kick. A change of layout or intersection table splits the compute stream and prevents a
  later merge. `isim_acceleration_structure_id()` gives `gpuResourceID`.
* Wire: requests 35 (structure sizes), 36 (new structure), 37 (resource ID); commands 61-67 (encoder begin, build, refit,
  copy, end; compute `setAccelerationStructure`; compute `setIntersectionFunctionTable`). `mtlvk` (`conn/rt.rs`) builds
  the structures with `VK_KHR_acceleration_structure`. Descriptor kind 1 is triangles, 2 bounding boxes, 3 instances.
  Kind 3 carries u32 kind, usage, instance count and zero, then u64 descriptor buffer handle, offset and stride, u32 type
  (Default 0 or UserID 1) and structure count, then that many ordered u64 handles. Motion, row-major input and nested
  instance structures are refused.
* Suite cases `modern_rt_*` (`suite/cases/modern_rt.py`): closest hit, barycentrics, uint16-indexed geometry, refit plus
  copy, a query and `modern_rt_intersect_instances`, which checks both IDs, primitive ID and distance bits for 64 rays
  including masked misses. `modern_rt_instances` in `modern_geometry.py` checks Default rows over two structures with
  translation, rotation, scale and overlapping hits. `modern_rt_instance_transforms` checks both matrices under
  nonuniform scale. `modern_rt_intersect_boxes`, `modern_rt_custom_intersection` and `modern_rt_opaque_anyhit_mask` use
  linked pipelines and command 67.
