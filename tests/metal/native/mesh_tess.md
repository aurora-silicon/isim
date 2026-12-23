# Mesh and tessellation: Apple ABI and the native AGX import

Measured from `applegpu-nt` (`-platform_version macos 27.3`) output for `applegpu_g15s`, `g16g`, `g17p`
and `g17s`. The samples are the suite3d mesh cases, plus mesh-only, object + mesh, threadgroup-array and
triangle-patch post-tessellation vertex probes. No Apple output is checked in. `mesh.py` reads every
field named here, and it refuses any field it does not name.

## Mesh render pipelines

**Script and container.** A `mesh_render_pipelines` entry (`mesh_function`, `fragment_function`, optional
`object_function`, attachments) compiles to a gpubin with `__TEXT,__mesh`, `__fragment` and, when there is
an object function, `__object`. Each section holds an inner Mach-O. Mesh and object metadata live in
`__GPU_METADATA,__compute` and `__GPU_LD_MD,__compute`: both programs are compute-class.

**Mesh program text.** The text holds three pieces:

- `_agc.main.constant_program` at 0. For most mesh functions it is the same trivial scoreboard-wait
  prefix as a vertex program's (`check_preamble`), so the recipe drops it and the stage has no
  preamble. A mesh function that samples a texture (`modern_mesh_texture*`) has a constant program
  of another form (14 bytes on G16G) on G15S, G16G and G17P, and one that computes with its constants
  alone, a product of two matrices for example, has a real one on every chip. The recipe keeps it
  as the stage's preamble, as for a vertex or fragment stage, and the stage's loader runs it ahead of
  the main program: on G15S, G16G and G17P (`mesh.CPROG_CHIPS`) of a driver that takes `MCP`
  (`hk_g17p_publish_mesh_loader`), and on G17S, for mesh and object functions, of one that takes `MC5`
  (`hk_upload_native_mesh_program`). The worker refuses it by name otherwise (`check_constant_program`),
  and in an object function on G15S, G16G and G17P.
- What a constant program reads it finds in memory of its own (`pre_scratch`): 32 bytes for up to 16 of
  inputs, a buffer's address being 8, and 16 more than the inputs, rounded up to 16, from there on. A vertex
  stage's draw state names that size, and the mesh state has two words in front of its two program addresses
  that Mesa's encoder computes in the same way (`agx_vdm_mesh_ti_template()`, `hk_g17p_mesh_cprog_template()`).
  Drivers up to v14 wrote what captured packets hold, 32 bytes for the mesh stage and nothing for the object
  stage. With such a driver mesh functions of 48 and 112 bytes drew right on an A18 Pro, an M4 and an M3 Pro, and
  one of 272 on the A18 Pro and the M3 Pro, three runs each, without a GPU fault, so a word that is too small does
  not show there. G17S has no hardware result yet. The cases are `mesh_constants_*` and `mesh_object_constants_*`.
- An outlined `_agc.mesh.write_uvb` at 0x40. It uses `allocate_uvb` and `uvst`. `uvst` with field
  25:1 is a primitive store; the others are vertex stores. These are the encodings of Borealis'
  `agx3_mesh_core.c`.
- `_agc.main` at the next 64-byte boundary (0x280 on g15s for the seed, 0x2c0 on g17s).

The body is relocated like a vertex body with helpers (`relocate.move`).

**Special registers.** These are Borealis' `agx3_map_sr` numbers:

| SR | Meaning |
|---|---|
| 13 | thread_index_in_threadgroup |
| 6 / 7 | SIMD group and lane |
| 26 | threadgroup_position_in_grid.x (y and z were not sampled) |
| 60 | object program: 1 in a run that only asks for the mesh grid again (by reading; below) |
| 61 | object program: 1 in a threadgroup's first run (by reading; below) |
| 62 / 63 | object payload address. A mesh-only program reads `threadgroups_per_grid` here, which Apple's passthrough object writes |
| 64 / 65 | per-primitive storage address |

**Uniforms.** GPU_METADATA table 0 fields:

| Field | Meaning |
|---|---|
| 0 | GPRs / 2 |
| 1 | uniforms / 2 |
| 3 | pointer table bytes |
| 9 | driver block bytes (4) |
| 10 | driver constants |
| 13 | literal |
| 14 | scratch |
| 28 | the function's own threadgroup memory bytes |
| 32 | 3 |
| 33 | 1 |

The ranges are:

- **Kind 3:** the pointer table. Pointer sources are buffer slots.
- **Kind 0:** the driver block. Its one constant is `ComputeLocalArgumentOffset` (enum 35): the
  threadgroup address of the mesh object.
- **Kind 6:** the literal.

The importer puts the mesh object at `ALIGN16(field 28)`. It sends that address as a literal and sizes
threadgroup memory to the address plus mesh table field 6 plus mesh table field 28, which the program uses
past the object (`mesh.allocation()`): 16 bytes in every suite mesh up to 4 primitives and 32 at 8, with or
without `[[primitive_culled]]`. The gen1 chips take that total exactly, with no rounding: kit gen9-4 on G16G
drew primitives 4 and up of two 8-primitive meshes with all-zero records when the total (48 + 336 = 384,
64-aligned) left field 28 out, while every mesh of up to 4 primitives, whose total happened to round up by 16
bytes or more, drew exactly. `modern_mesh_records_aligned_total` has that layout without culling, and the
offline precheck checks every compiled mesh reply's total against the program's own sizes.

**GPU_LD_MD.** The root has fields {0, 9}. Field 0 is the LD table: blob 2 `"mesh"`, blob 7 the function
name, 31 the maximum threads. Table 9 is the mesh table:

| Field | Meaning | seed | 6 vertices / 2 primitives |
|---|---|---|---|
| 1 | max vertices | 3 | 6 |
| 2 | max primitives | 1 | 2 |
| 3 | topology (0 point, 1 line, 2 triangle) | 2 | 2 |
| 4 | output words (position 4, user words, the primitive address word) | 5 | 9 |
| 6 | mesh object bytes in threadgroup memory | 96 | 304 |
| 8 | per-primitive record bytes | 16 | 16 |
| 10, 11 | unknown; not storage sizes | 40, 40 | 60, 44 |
| 13 | output list | | |
| 22 | the mesh threadgroup size (`maxTotalThreadsPerMeshThreadgroup`) | | |
| 23 | 1 when the program reads `threadgroups_per_grid` from the payload | | |
| 14 | 1 with `[[point_size]]`: one more output word, behind the user words | | |
| 15 | the number of `[[clip_distance]]` values: as many output words, the last ones | | |
| 16, 17 | `[[viewport_array_index]]`, `[[render_target_array_index]]` (24 with the last two): no imported program has them, see below | | |
| 18, 24 | 1, 1 with `[[primitive_culled]]` | | |
| 25, 28 | 1, 16 | | |

Apple's linker leaves out every output the fragment function does not read. A mesh whose fragment function reads none
of them, whatever its source declares, ends at the four words of the position, and the point size, layer/viewport word and clip distances if it writes any:
field 8 is absent unless records stay. The importer takes 4 to 128 words, up to 256 vertices and 512 primitives, which are Metal's
limits. The mesh state holds the last primitive's number in nine bits (`agx_vdm_m5_mesh_set_output_limits()`). A driver that does not
take `MP512` stops at 256 primitives.

Output list entries have a name (4), an offset in halfs (2) and a mode (3): 0 smooth, 1 flat, 2 linear,
3 per-primitive record field. A record field is read from memory by the fragment program; it takes no
output word and no coefficient.

The primitive address is the output `agc.per_prim.primitive_address`: one flat word after the user
words. Apple partitions the UVS words smooth, then flat, then linear, the order of `agx_assign_uvs()`
and of the hardware varying counts.

**Fragment side.** The fragment program does three things:

1. It reads two flat coefficients: the rasterizer-generated primitive coefficient (CF kind 7, Borealis
   `AGX_COEFFICIENT_SOURCE_PRIMITIVE_ID`) and the address word.
2. It forms `record = (page & ~0xffff) | ((primitive << 2) & 0xffff)`. With the PPP mesh primitive address
   enabled, that is exactly Borealis' `load_primitive_record()`.
3. It loads its per-primitive inputs from the record (`lddev`).

Fragment LD table 5 field 2 maps CF user index `k` to named input `ordinals[k]`, with `-1` for unused.

**threadgroups_per_grid.** A program that reads it (field 23) starts main with `rld` of SR 62 (32-bit)
and SR 63 (16-bit), the mesh payload-entry barrier (Borealis `AGX3_BARRIER_SCOPE_MESH_PAYLOAD_ENTRY`,
fields 24=1 30=3 40=1), then `lddev` of the grid from +0. Apple's passthrough object writes that record.
The importer rewrites the two reads into `copy` instructions of the same width from four uniform halves
after Apple's (`agx3_patch.grid_patch`), and the barrier into NOPs. Every rewrite keeps its size, so no
branch moves. The driver fills the halves with the address of the draw's grid (load binding 239,
`ISIM_LOAD_MESH_GRID`): the uploaded counts, or an indirect draw's arguments. The grid is the API grid,
since only grids the driver publishes as one launch are imported.

**Layers and viewports.** Metal gives them to a primitive, and Apple's program hands them to the hardware in the same word per
primitive as the cull mask (field 24), whose state no driver here knows. The rasterizer also takes them from a word of each vertex,
behind the point size and before the clip distances: the layer in the low half, the viewport in the high half. Vertex functions and
Aurora's own mesh shaders use that one. The worker therefore rewrites the function's AIR before Apple compiles it (`meshlayer.py`):
the word becomes one more `[[clip_distance]]` ahead of the function's own, which Apple stores unchanged as the first of the last
words, and flag 4 of the link blob says what it is. Where every primitive of a threadgroup provably has the same layer and viewport
(one expression of constants, the threadgroup's position, the payload and memory that the function does not write), all its vertices get that word. Else
each primitive gets vertices of its own, copies with its word, since a vertex shared by primitives of two layers can carry only one:
corners × max primitives vertices, of the 256 a threadgroup can have. A fragment function that reads the index finds it in the
primitive's record as before.

In a pass of one layer a layer past it would reach the hardware, and what that does then is not measured, nor what Metal draws. Apple's
vertex programs drop their layer there by driver constant 108; its mesh programs read no such constant on any of the four chips. So such a pass draws
through a second program, made at its first draw, whose word has the viewport alone (`layered 0` in the request, `conn/mesh.rs`):
nothing leaves the pass's one layer. That is this implementation's choice, not a measured rule of Metal's.

**`[[primitive_culled]]`.** Fields 18 and 24 are 1. The mesh object (field 6) holds a cull mask, one
word per primitive in 16-byte rows (+48 in `modern_mesh_primitive_cull`), so it is 16 bytes larger than
the vertices alone up to 4 primitives and 32 bytes at 8 (the four suite3d cull cases); field 28 is 16 up
to 4 primitives and 32 at 8, as without culling. After the index store, `write_uvb` hands the mask to the hardware with one more `uvst`,
of kind 2 (field 25; kind 0 stores a vertex, kind 1 the indices), on every chip. `allocate_uvb` is the
same instruction with or without culling: its field 13 is operand 0's last-use hint, clear here only
because `write_uvb` reads the primitive count again. Borealis culls in software (it compacts the index
list) and never set the hardware's cull state: kit mesh-2 on G17P drew the culled triangle (276 pixels of
its colour where the background belongs). A driver that takes `MSH2` (`isim_recipe_accept`) sets a cull
state from the `MSH2` trailer, but on G16G that changes nothing: kit cullprobe1 drew the culled
primitives of all three suite3d cull cases exactly as with no cull state, byte for byte, and so did every
variant of the state it tried, with the state emitted once, right before the draw. The worker therefore
never imports the cull mask (`mesh.CULL_CHIPS` is empty) and takes the cull out of the program instead.
On G15S, G16G, G17P and G17S (`mesh.DEGENERATE_CHIPS`) it rewrites the mesh function's AIR before Apple compiles
it (`meshcull.py`): the `[[primitive_culled]]` member goes, and each primitive marked culled ends with all
three indices equal to the first one the function wrote for it (0 when it wrote none). A zero-area
triangle covers no sample, so it draws nothing, as a culled primitive draws nothing. The flags and the
written indices live in two `threadgroup` arrays, cleared before a threadgroup barrier at entry and read
after another at the function's one return, so the fix-up's index writes come last. The compiled program
has no fields 18 and 24 and imports as a plain `MSH1` mesh. The AIR goes out to text and back through the
toolchain's own `metal` front end, with LLVM passes off and the module's own target triple.

G17S uses the same triangle index rewrite before Apple compiles the mesh.
Its separate object program still runs as the native task stage and supplies its payload.
The worker checks the resulting mesh metadata for residual hardware cull fields.
Point and line meshes (no zero-area form) and functions whose mesh reaches anything but an AIR
mesh intrinsic stay refused by name ("mesh primitive_culled is not imported on this chip",
with the reason the rewrite does not apply).

On the earlier three targets, against the gen9-2 kit drivers' accept records, the
three mesh-only suite3d cull cases import with `VK_SUCCESS` on all three chips through importcheck, and every
other `modern_mesh_` and `modern_object_` reply is unchanged byte for byte; no hardware row has run them yet.

**Object functions.** The object program's `_agc.object.write_childcount` uses the `uvsw` encoding of
Borealis' `agx3_gen1_mesh_object_childcount`. Object LD table 8 is {0 and 1: tables, 2: payload bytes,
3: the payload's alignment, 4: object threads}. Field 2 is absent without a payload, and is
`payloadMemoryLength` where the pipeline sets one. Field 3 is 16 for a payload with a `float4`, 4 for one of
`uint`s, 1 for `uchar`s or none. Field 4 is `maxTotalThreadsPerObjectThreadgroup`, absent where the pipeline
does not set it (Metal's most is then 1,024). The object and the mesh function both address the payload at the
start of its slot (SR 62/63), whatever its alignment. If the mesh function reads `threadgroups_per_grid`, Apple's
linker has the object store the grid there and moves the payload 16 bytes on, and field 2 counts both. That is
Borealis' M5 record (`AGX_M5_TASK_RECORD_PAYLOAD_BYTES`). So the slot is always 16 bytes and the payload, and
without that read its last 16 go unused. The object stores its grid in threadgroup memory, passes the object
payload-exit barrier, and `write_childcount` publishes the grid from lanes 0, 1 and 2, a count each. Its code does
not depend on `maxTotalThreadsPerObjectThreadgroup`, and Apple's driver launches a threadgroup of one or two threads
at that size, so its y or z count comes from no lane. We launch it the same way, for a driver that takes `OT1`; what
the hardware takes for such a count is for the cases `mesh_object_*_1` and `_2` to show, which write y and z into the
pixels. The tables at 0 and 1 are empty in every capture, and the importer requires that. Read as numbers they
are 8 in most, but those are offsets, which move with the file: 12 for a function that reads a texel. The object's metadata is compute-class,
its constant program is the vertex scoreboard-wait form, and it uses 16 bytes of scratch for the `bl` to
`write_childcount`.

On M5 (G17S) the object program runs as the driver's native task stage, the same launch Borealis' own
task shaders use (`agx_nir_lower_m5_task()`): payload slot of 16 + payload bytes
(`agx_vdm_m5_mesh_set_task_payload()`), the kernel's task mesh storage (`hk_m5_task_record()`), object
threads = the draw's `threadsPerObjectThreadgroup`. The object and mesh programs Apple makes for G15S, G16G and G17P
are the same as for G17S (the G16G and G17P object programs are identical; LD table 8 is the same on all four), but
the memory behind the payload address is not there: the kernel has to bind it for the render, and few do.

On an M5 that stage can run an object threadgroup more than once. Borealis' own task shaders ran twice each on an M5 Max and an M5 Pro
(aurora-silicon/mesa #3742, #1391) until #3775. Apple's object programs do better: on an M5 Pro (23 December 2026, the family `invocations`,
three rounds) every object threadgroup of an ordinary draw ran once, also one that stores. In a draw of 1024 object threadgroups and 4.2 million
vertices 6 of the 6144 threads stored twice, in each round: as many as one threadgroup has. What made it run again is not known; the GPU may
have ended the geometry early for want of memory. A payload and a grid that are written twice are the same, but a counter or a list is not.
So the worker refuses an object function of this stage that stores to memory (`mesh.check_runs_once()`), through a bound buffer or a pointer
in an argument buffer. The family `invocations` counts the runs of object, mesh and vertex functions; it is in no set, and its object cases need a worker
without the refusal on an M5. Running Apple's object function as a kernel, as below, would lift the refusal.

The likely reason, from those counts and from the object programs Apple's compiler makes: the stage starts a threadgroup that launches
something once more, only to ask for its grid, and says so in special register 60. Apple's programs publish the grid then and do
nothing else. Borealis' shaders don't look, so they did everything twice, but for one that launched nothing, which ran once. Register 61
tells a threadgroup's first run from a full repeat. A program that tests it leaves its stores out of the repeat, and an equally large
draw with such a function counted right (`invocations_zz_object_large`). The one that stored twice (`invocations_zz_store_large`) has no
such test. Of eight variants of its function, only the one whose payload and grid came from no buffer got the test, as did the
other functions of the family that read none and launch something. We expect most functions that store to read one, so refusing only
the programs without the test would spare few.

**Object functions on G15S, G16G and G17P** run as compute kernels ahead of the render instead, the way Borealis runs its
own task shaders there (`hk_draw_mesh_sw_task()`), on any kernel. Its task kernel writes each object threadgroup's mesh grid
and payload to an entry of a task record (`struct libagx_task_record`), and an object program of the driver's own launches the
mesh threadgroups of all entries. Apple's object program cannot be that kernel, since it hands its grid to the hardware, so
the worker changes both functions before Apple compiles them (`meshobject.py`, whose docstring shows the result in Metal terms):

- The object function becomes a kernel. Its payload is the entry, in device memory; `set_threadgroups_per_grid()` stores into
  threadgroup memory; at its end thread 0 writes the grid into the entry and raises the record's largest child count. A barrier
  on object data becomes one on device memory. The record's address takes the highest buffer index the function leaves free.
  Everything else is what it would be for a kernel: any size of threadgroup, threadgroup memory, a constant program.
- The mesh function reads the record's address and the number of the launch where it would read `threadgroups_per_grid` (the grid
  patch). It finds its object threadgroup and its place in that one's grid from `threadgroup_position_in_grid` and the shape of the
  launches: all in one grid of (most children, object threadgroups, 1), or rows of at most 32,768 children, up to ten launches of
  524,287 threadgroups. Places past a grid set no primitives. Its payload is the entry, in constant memory.

A driver that runs such a pair says `OBS` in its accept record, which stands for that shape and the record's layout as well;
`hk_shader.c` asserts both next to where they are defined. The worker refuses an object function on these chips for any other driver
(`mesh.check_object()`). What is different from Metal, or refused:

| Object functions on G15S, G16G and G17P | |
|---|---|
| Direct object grids | up to 65,535 threadgroups along an axis and 4,194,304 in all; a larger one is refused at the draw (`NativeMeshGrid`). So is one whose entries (16 bytes and the payload for each threadgroup) take more than 1 GiB: 65,472 threadgroups with a payload of 16 KiB fit |
| Indirect object grids | the same limits along an axis and in all; a larger one draws nothing. The entries come from the geometry heap, of which they take up to three quarters, all indirect object draws of a pass together. The heap has 128 MiB at first. A draw that finds no room draws nothing, and command buffers recorded after the driver recycles that one get a heap large enough for it, up to 1/32 of the memory (a power of two, 128 MiB to 2 GiB). The driver logs both, a draw past the largest heap once. The app gets no error, and no other draw is lost |
| Mesh grids an object asks for | as Metal: none past 65,535 along an axis or 1,048,575 in all |
| Mesh threadgroups of one draw | what counts is the number of object threadgroups times the largest count any one of them asks for: up to about 5.2 million. A draw is ten launches of up to 524,287 mesh threadgroups, and each object threadgroup takes as many places as the largest one needs. Past that the last object threadgroups draw nothing, and the driver logs it once. So 5,300 object threadgroups of which one asks for 1,000 are too many, however few the others ask for: a launch holds 524 of them, and the last 60 draw nothing |
| Bound textures and samplers | refused by name when the pipeline is compiled, as on G17S. Those of argument buffers work: the kernel reads the Metal heaps of the draw's descriptor set |
| Texture writes, also through an argument buffer | refused by name when the pipeline is compiled |
| Arguments no kernel has, such as `amplification_id`; all 31 buffers taken | refused by name when the pipeline is compiled |
| `drawMeshThreads` with a grid that is not whole object threadgroups | refused at the draw (`NativeMeshGrid`), as on G17S |

The way was tried on an M4 and an A18 Pro first with the two functions written out in Metal (family `mesh_by_hand`): both drew all
12 cases right, among them 500 object threadgroups with 512,000 places and 60,000 with 480,000. On 23 December 2026 an
M3 Pro got all 48 cases of the rewritten functions right in one round, without a GPU fault, `mesh_object_*` and `modern_*object*` among them. `mesh_object_layer_each_clip`
was compared with a wrong expected picture in that round; its pixels are the ones that passed on the two other Macs once that picture was corrected.
An A18 Pro got 46 cases right, 43 of them in each of three rounds and three in one (`mesh_object_payload_largest`, `mesh_object_memory_largest`,
`invocations_object_many`), without a GPU fault. `mesh_object_many` and `mesh_object_wide` were left out on the A18 Pro. An M4 has not run them yet,
and no Mac `mesh_object_no_room`. The software renderer draws 25 of them right with those
functions, a task record and launches of the driver's shape (`suite/soft_objects.py`); `mesh_object_no_room` is not among them, as it
fills the driver's geometry heap.

On an M5 Pro (the same day, kernel 7.4.0-aurora12) 41 cases of the native task stage were right, 39 of them in each of three rounds and
`mesh_object_payload_largest` and `mesh_object_memory_largest` in one, and so was `mesh_object_wide` in one.
`mesh_object_many`, with 66,000 object threadgroups in a draw, was not among them. On 7.4.0-aurora11, three hours before, it had ended with a
GPU page fault: a write to an address in the range of the geometry heap that the kernel driver manages, where nothing is mapped.
`modern_mesh_grid_1024x1023`, which has no object function, had the same fault once in the night before, and was right once on 7.4.0-aurora12.
A kernel bug leads to this fault: a new program was given a geometry heap that a program before had grown, with that program's
page count still in the heap's header (aurora-silicon/linux #7830). The same day `mesh_object_many` ran on two test kernels, ten times by itself
and then right after 24 programs that grow their heaps, let them shrink and end. Without #7830 it was right ten times by itself, and the first draw after
such programs faulted, 4 ms after the kernel had logged the stale header. With #7830 all 20 draws were right, and the header was reset each time.
That fault has the same address as the two before and is of the same kind. Their logs do not say what was in the header, so that they had this cause is
very likely, but not shown.

**Object request and reply.** The request's descriptor adds `obj: <name>` and
`object threads <T> payload <P> grid <G>` (0: unset) after `frag:`, the state an object-constants line,
and the third record holds `MOL1`, u32 mesh-library bytes, the mesh library, then the object library.
The reply's buffers of the object function take slot table 2 (the runtime's object table), after the
mesh and fragment slots. The driver blob ends with an `OBJ1` section: the object's own vertex-only ISR1
recipe framed as a driver row (chip, u32 bytes, recipe, an empty version-2 link), its program image, then
`OBJ1` and u32 payload slot bytes, object threads, threadgroup bytes, recipe bytes and image bytes.
Only a draw's encoder knows the lengths of an object function's `[[threadgroup(n)]]` arguments
(`setObjectThreadgroupMemoryLength:atIndex:`), and Apple's program takes each one's offset from its uniforms
(driver constant 43). The recipe loads zeros there, and behind the section stand each argument's `n`, the distance
from the section's end back to those bytes, their count, and `OBJM` (`mesh.object_memory()`). The runtime cuts that
off and makes the stage for the draw's lengths: the arguments follow the function's own memory, and their sum
goes into the section's threadgroup bytes (`render/agx/mesh.rs` `object_memory()`). On gen1 the section
holds the kernel's `ISC1` recipe behind `OBS1` and its u32 bytes in the place of the ISR1 one, then a byte for each of its buffers (its
vertex binding, or 255 for the task record) and the offsets of those arguments, and the first of the five words is the entry's size. It rounds the lengths up in
steps of a quarter at most, and mtlvk draws again with a state that holds enough, so a length that changes
from draw to draw does not make a stage each time.
`isim_import_object_mesh()` returns the task, mesh and fragment stages, and
`isim_create_graphics_pipeline()` takes the three.

## Native import (what is exact)

`mesh.py` answers a `mesh ...` compiler request with an AGX1 reply: the ISR1 recipe for the mesh and
fragment stages, a version-2 link blob and an `MSH1` trailer (`MSH2` with `[[primitive_culled]]`:
`MSH1`, then a cull flag and the mesh object bytes). Both cover field 28 past the object in their
threadgroup total. The recipe is the one a render pipeline gets (`recipes.pixel_state()`, `recipes.recipe()`): every
colour format, up to eight targets, blending, write masks, `[[color(n)]]` reads, 1 to 8 samples, alpha to coverage and
to one, depth and stencil, and the fragment function's stores to memory. Two colours of a format CORE names stay in
CORE. Mesa's `hk_isim_mesh.h`
`isim_import_mesh()` builds two stages:

- **The mesh stage** (`MESA_SHADER_MESH`) takes the mesh table limits, the record stride, storage of
  records × max primitives, threadgroup memory, and the UVS layout from the link. It sets
  `mesh_primitive_page` when the program has records. The draw-time `threadsPerMeshThreadgroup` is baked
  into the driver's mesh state, so mtlvk keeps one imported state per size.
- **The fragment stage** comes from the dynamic fragment import, with the version-2 coefficient bindings
  (`hk_isim_mesh_link.h`). It may write no colour (form `MZ`), and a pipeline without a fragment function has
  none: Apple compiles its mesh function alone, to the position's four words and any point size, layer/viewport word and clip distances, the request has no `frag:` line and
  an empty fourth record, and the draws use the driver's empty fragment, as those of a vertex function alone.

Mesh-only pipelines launch through the driver's own predicated (gen1) or passthrough (M5) object. That
object publishes the API grid unchanged when it fits one launch, so `threadgroup_position_in_grid` is
exact. Grids are checked by `isim_mesh_grid_ok()`. On M5 the passthrough (Apple's own three-thread
object) reads the grid from memory and publishes it whole in one dispatch, so every grid within
`maxMeshWorkGroupCount` / `maxMeshWorkGroupTotalCount` is one launch, and so is an indirect grid: the
runtime records `vkCmdDrawMeshTasksIndirectEXT` of the draw's own arguments (render command 80). Gen1
splits Borealis' own grids past 524,287 threadgroups into launches whose rows only Borealis' programs
rebuild, so an imported program's draw is one launch instead: the predicated object publishes the grid
unchanged when it fits one gen1 launch (at most 1,048,575 threadgroups, y at most 65,535;
`HK_MESH_ONE_LAUNCH_WGS`) and nothing otherwise. A larger direct grid is refused (`NativeMeshGrid`); an
indirect grid is imported, and one past a launch draws nothing. The one-launch bound is G17P's (a launch
of 2^20 or more runs none), taken to hold on G15S and G16G; `modern_mesh_large_grid` (524,800) and
`modern_mesh_indirect` are its rows.

**Textures and samplers.** A mesh function's bound textures and samplers use the vertex function's
dense tables: pointer slots 49 (textures) and 53 (samplers), with the read and sampler masks of LD
fields 9, 10 and 13. The sampler table holds the constexpr samplers (LD vector 4) after the bound ones,
so a function with only constexpr samplers reads slot 53 with an empty sampler mask. Borealis builds the tables for the pipeline's first stage from the resource IDs the
draw publishes (`isim_stage_tables()`), and the runtime publishes the mesh table's IDs in the vertex
stage's place. Texture writes stay refused.

A mesh function that takes a texture or a sampler from an argument buffer is in heap mode, as a vertex function is
(`bindings.py`): it reads the texture heap (slot 47) and the sampler heap (52) with the handles in the buffer. Its bound
textures and samplers are then heap indices in the driver block behind the mesh object's address, and so is what
`is_null_texture` compares; the recipe loads them with sources 240 and 254, and record ARGUMENTS names the heaps. An
object function reads the same heaps for an argument buffer's textures and samplers (`object_section()`, and as a kernel on G15S,
G16G and G17P `check_kernel()`); its bound ones stay refused. The loads of handles that do not depend on the thread are in the constant program, so on G17S most of these functions
need a driver that takes `MC5`. The cases are `mesh_arguments_*` and `mesh_object_arguments` (all right on an M3 Pro, an
A18 Pro and an M5 Pro; an M4 has run neither yet).

On G17S an object function that reads the size of its grid takes two addresses from the driver, in the first two pointers of its
table (slots 35 and 36): of the grid in object threadgroups and of the threads of one. Its constant program multiplies them, and the
main program divides by the size of its threadgroup for `threadgroups_per_grid`. The recipe loads both with source 239, the
second at offset 8 (`mesh.object_grid()`), so such a function needs a driver that takes `OGS`, and `MC5` for the constant program. The
kernels of the other chips have both from their dispatch. The case is `mesh_object_places`.

| Imported exactly | Refused, with the reason named |
|---|---|
| `drawMeshThreadgroups` | object functions on G15S, G16G and G17P for a driver that does not take `OBS`; on G17S where the kernel binds no task mesh storage |
| `drawMeshThreadgroupsWithIndirectBuffer`; any grid on G17S, one launch on G15S, G16G and G17P | direct grids past one launch on G15S, G16G and G17P (`NativeMeshGrid`) |
| `drawMeshThreadgroupsWithIndirectBuffer` with an object function on G15S, G16G and G17P (right on an M3 Pro and an A18 Pro; M4 pending) | the same on G17S (`IndirectObjectGrid`): the driver predicates the task launch with a flag Apple's object never reads |
| object functions on G15S, G16G and G17P, as kernels (above; right on an M3 Pro and an A18 Pro; M4 pending) | what the table above refuses |
| object functions on G17S, with a payload of any alignment up to 16 bytes and any size, or none, as the native task stage; threadgroups of 1 or 2 threads for a driver that takes `OT1` (right on an M5 Pro) | a ragged `drawMeshThreads` grid with an object |
| `threadgroups_per_grid` in the mesh function of an object pipeline | |
| `threadgroups_per_grid` and `threads_per_grid` in the object function; on G17S for a driver that takes `OGS` (right on an M5 Pro) | |
| vertices of a position alone; every colour attachment a render pipeline takes; more than 256 primitives, up to 512, for a driver that takes `MP512` (drawn right on G15S, G17P and G17S, G16G pending) | an explicit imageblock in the fragment function; a pipeline without rasterization, whose one result would be the mesh function's own stores to memory |
| a pipeline that writes no colour, as a shadow map's, for a driver that takes `MZ`: without a fragment function, or with one that writes a depth, discards, stores to memory or does nothing (drawn right on G15S, G17P and G17S, G16G pending) | |
| triangle and line meshes; point meshes with `[[point_size]]`, and `[[point_coord]]` behind them, for a driver that takes `MPS` (drawn right on G15S, G17P and G17S, G16G pending) | point meshes without `[[point_size]]`. The driver draws no point without it, and Metal leaves such a point's size undefined |
| one to eight `[[clip_distance]]` values, for a driver that takes `MCD` (drawn right on G15S, G17P and G17S, G16G pending) | |
| `[[render_target_array_index]]` and `[[viewport_array_index]]` for a driver that takes `MLV`, through the AIR rewrite (`meshlayer.py`; drawn right on G15S, G17P and G17S, G16G pending) | either one beside eight clip distances; either one where the primitives of a threadgroup may differ in it and corners × max primitives is more than 256, or an output's number is not constant |
| `[[primitive_culled]]` triangle meshes on G15S, G16G, G17P and G17S, as degenerate triangles through the AIR rewrite (`meshcull.py`; drawn right on G15S, G17P and G17S, G16G pending) | hardware cull masks, point and line meshes and functions the rewrite does not cover |
| `drawMeshThreads` (whole threadgroups, Metal's measured rule) | |
| `threadgroups_per_grid` (field 23) without an object function, through the grid patch | |
| per-vertex smooth, flat and linear outputs | |
| per-primitive outputs | texture writes in the mesh function |
| `threadgroup` arrays | textures and samplers bound to the object function |
| textures and samplers of argument buffers in the mesh and the object function | |
| sampled and read textures, `is_null_texture`, bound and constexpr samplers in the mesh function | |
| mesh and object functions that compute with their constants (`MCP`, `MC5`) | such an object function on G15S, G16G and G17P |
| mesh functions that store to device buffers (`VW`); object functions that do, on G15S, G16G and G17P, as kernels | object functions that do, on G17S: its object stage can run a threadgroup twice (above) |
| buffers through `setMeshBuffer` | outputs not partitioned smooth/flat/linear |

**G17S mesh textures.** For the three `modern_mesh_texture*` variants the constant program
is `430007024220a002 0e000000` followed by 26 two-byte NOPs. The AGX3C decoder
gives a 16-bit register copy from half 0 to half 0 and END. Its operand fields
match the vertex and fragment identity copies. Only fields 41 and 42 differ: the waits
on slot 1 and slot 2, both set in this form. Apple's compiler sets the first for a stage whose
first access to a texture comes from its main program, the second for a buffer's; where a mesh function
reads its payload first, that takes the buffer's place and the second stays clear. Nothing before
the copy signals either slot, so it waits for the loader alone. There is no uniform write or live input. The worker
recognizes the entire padded prefix for mesh stages only. It preserves the
relocated body, the texture and sampler tables and the main program's uniforms.
A live constant input with no preamble is still rejected in `recipes.stage`.
Any remaining constant program needs a driver that takes `MC5`, and runs as Apple wrote it. That
includes the copy which waits on slot 1 alone: a mesh function that reads a payload and a texture, or a texture
and no buffer before it (`mesh_payload_*`, `mesh_texture_*`), as in vertex functions, whose copies with
that wait have always run. Those cases were right on an M3 Pro, an A18 Pro and an M5 Pro; an M4 has not run them yet.

## Tessellation

**Post-tessellation vertex functions.** These compile to a vertex program whose linker stage is
`post-tessellation-vertex-hw`: Apple uses the hardware tessellator. Witnessed on all four chips with
`[[patch(quad, 4)]]` and `[[patch(triangle, 3)]]` functions that read `[[patch_id]]`,
`[[position_in_patch]]`, `[[instance_id]]`, device buffers and `[[stage_in]]` control points:

| Input | Where it comes from |
|---|---|
| SR 47 | the patch id the tessellator hands the program (`rld` with field 21 = 47) |
| SR 48 / 49 | the domain coordinates u / v (a triangle's w is computed as 1 - u - v) |
| driver constant `PatchID` (enum 60, argument 3) | 32 bits in the driver block. The constant program computes `h = (PatchID == 0) ? 0 : 48` into a uniform |
| pointer source 39 | the patch index buffer. The main program guards one `lddev` with `h`: `patch_id = h ? index[SR47] : SR47` |
| pointer / range source 45 | the base instance, as for ordinary vertex programs (`[[instance_id]]` only) |

`PatchID` and source 39 appear whenever the program needs the patch id, which includes control-point
fetches. Apple compiles the `stage_in` control-point fetch into the program like a vertex fetch.

Without a patch index buffer, the importer writes `PatchID` as a zero literal and leaves source 39 a
null pointer word. The guarded load never runs, and `patch_id` is SR 47.

**Linker metadata.** GPU_LD_MD root table 6 is the tessellation table. Field 0 is 1 for a quad patch
and absent for a triangle patch. Fields 1, 2 and 5 held 1, 1 and 2 in every sample. `bindings.py`
refuses other fields and values.

**Descriptor.** The partition mode and the step function change only the pipeline's `__descriptor`
section (table 3.2: field 8 = step function, field 10 = partition, omitted when 0). They never change
the program. Quad and triangle programs have the same descriptor.

**Hardware records** (`lib/agx_vdm_tessellate_core.{c,h}`, identical on G15, HAL200 and HAL300):

- The VDM tessellation state, 12 bytes. Header `0x40000090` is a VDM State Update with the
  tessellation and scale words present. Word 1: partition << 30, counterclockwise << 29,
  (maximum factor - 1, one less again for fractional odd) << 23, fixed bit 21, quads << 20,
  float factors << 19, step function << 17, program flag << 16. Word 2: the factor scale as a half.
  The enum values are Metal's (`MTLTessellationPartitionMode`, `MTLTessellationFactorStepFunction`,
  `MTLWinding`).
- The direct VDM Tessellate record, 36 bytes: the factor buffer VA, patch count, instance count,
  base patch, base instance, instance stride in words, and the factor buffer size in words minus one.

`agx_vdm_tessellation_state_pack()` is the inverse of the unpack, and the round-trip test covers it.

## Tessellation import (what is exact)

- **Worker.** mtlvk appends ` tess P S F M W I E` to the render header when any
  `MTLRenderPipelineDescriptor` tessellation field differs from Metal's defaults. `batch.py` turns it
  into Apple's pipeline keys. `bindings.py` admits the post-tessellation stage as described above.
  The recipe carries ISR2 record `TESS` (0x21, u8 domain: 0 triangle, 1 quad). For `[[stage_in]]` the
  record goes on with u8 count and, per `PerPatchControlPoint` or `PerPatch` layout the function fetches
  from, u8 dense buffer binding and u32 bytes per patch (stride times the control point count from the
  metallib's `TESS` function tag, bits 2-7, or the stride). A layout of `MTLBufferLayoutStrideDynamic`
  (accept `TA`) has `PATCH_BIND_STRIDE` (0xFFFFFF00) plus its elements per patch instead (1 for
  `PerPatch`, the control point count for `PerPatchControlPoint`), which the driver multiplies by the
  stride bound at the draw. Apple's code then reads that stride from AttributeStride words beside the
  PatchID word (`bindings.driver_constants`). Apple's fetch indexes those layouts with the
  patch ID and is unchecked, so the patch draw refuses a bound buffer that does not hold the last
  drawn patch. The function has no vertex ID: there is no `VERTEX` record.
- **Driver.** `isim_cmd_draw_patches()` (`hk_isim_tess.h`) is the only way to draw a recipe with
  `TESS`. An ordinary draw of such a pipeline is refused. The patch draw checks the factor buffer
  against the patches and instances the step function reads. Then it flushes the graphics state like a
  draw, so the post-tessellation program is the hardware vertex shader. In place of an Index List, the
  stream gets the draw-state selector after a fresh bind tail (G15, G16 and G17P), the tessellation
  state and the direct Tessellate record.

| Imported | Refused by name |
|---|---|
| `drawPatches` with `patchStart`, `patchCount` and `instanceCount`, without a patch index buffer | patch index buffers (`PatchID` nonzero, source 39) |
| all four partition modes, both windings, all four step functions, `maxTessellationFactor` 1-64 | `drawIndexedPatches` (control-point index buffers) |
| `setTessellationFactorBuffer` (offset, instance stride), `setTessellationFactorScale`; `baseInstance` with Constant or PerPatch factors (the program adds it from the draw parameters, source 45, as for HAL200 direct draws; the record's base instance stays 0) | `baseInstance` other than 0 with PerInstance or PerPatchAndPerInstance factors: whether the factor address counts from it is unwitnessed |
| half factors | float factor formats (Metal has only Half) |
| `[[stage_in]]` control points and per-patch data (`PerPatchControlPoint` and `PerPatch` layouts) of a function with a declared control point count, each bound buffer checked against the last drawn patch; layouts of `MTLBufferLayoutStrideDynamic` at the stride bound at the draw (accept `TA`) | a function without a control point count (`[[patch(quad)]]`: Apple adds a second driver constant), a `PerVertex` layout the function fetches from |
| | indirect patch draws, conditional rendering, pipeline-statistics queries |

What the refused forms need (witnessed with applegpu-nt 27.3, g15s, not imported):

- `tessellationControlPointIndexType` UInt16 or UInt32: the program gains pointer source 41 (the
  control-point index buffer) and an 8-byte zero literal range; the index width is compiled in.
  The indices then address the `[[stage_in]]` buffers unchecked, so an import needs a clamp in the
  program, like the vertex ID bound, not only a per-draw pointer.
- `[[patch(quad)]]` without a count: a second `ConstantTypePatchID` entry (argument 5, index 2), the
  draw's control point count, which is a per-draw value rather than a literal.
- A patch index buffer: `PatchID` nonzero and source 39 the buffer, also per draw.

The tessellator's output is triangles. The draw's primitive bound is unknown, so the control stream
does not use the small-primitive-count path (`g17p_primitive_bound`).

## The simulator client (host/simshim/compat/simshim_mesh.m)

An app in the simulator reaches Metal through MTLSimDriver and MetalSerializer, and neither carries mesh
shading: MTLSimDevice's four `newRenderPipelineStateWithMeshDescriptor:` entry points abort ("not
supported in the simulator"), and the render encoder the client gets has no object or mesh stage binds
and no mesh draws. libsimshim adds them (`X86SIM_METAL_MESH=0` off, `=log` logs what it installs and
every refusal):

- **Pipelines.** The four entry points run Metal's own `_MTLDevice` mesh flow. It compiles each stage with
  the simulator's compiler and builds the variants on metalhostd, as MTLSimDevice does for vertex and
  fragment functions. That compiler's check of the function type calls
  `abort()` for any type past kernel, so libsimshim lets object and mesh functions through it with a
  kernel's binding-limit checks (`simshim_meshcc.h`). Metal's flow then hands the device the render pipeline
  descriptor it made from the app's mesh descriptor, whose serializer writes no object or mesh function, so
  libsimshim makes the `MTLMeshRenderPipelineDescriptor` again from it with the variants' functions
  (`maxTotalThreadgroupsPerMeshGrid` has no field there: the host gets 0, no limit). That serialized
  descriptor goes, after the `x86sim-mesh-rpd` marker, through MetalSerializer's render pipeline operation
  (the reference comes in metalhostd's reply, as for vertex pipelines). metalhostd builds it on its
  VKMTL device (request 60) and the reply becomes an `MTLSimRenderPipelineState`. A pipeline metalhostd or
  mtlvk refuses comes back as nil with the host's reason: an NSError from the sync entry points, the
  completion handler's error from the async ones.
- **Encoder.** The object and mesh stage binds (buffers, offsets, bytes, textures, samplers), the lengths of an
  object function's threadgroup memory (`C_RE_TGMEM` with stage 2 on mtlvk's wire) and the three
  mesh draws go into the render stream as commands of `simshim_meshstream.h` (types 0x584d0001 and up,
  past Apple's last, 0x98). metalhostd decodes a render segment that holds any of them in pieces around
  them, and applies each to its VKMTL encoder as commands 75-80 and `C_RE_TEXTURE` / `C_RE_SAMPLER`
  with stage 2 or 3.
- **Refused by name** (the command buffer fails, with mtlvk's log "REFUSED: <text>", and none of its
  work runs):
  - `set{Object,Mesh}{AccelerationStructure,IntersectionFunctionTable(s),VisibleFunctionTable(s)}...
    (acceleration structures and function tables in object and mesh functions are not carried)`;
  - `<draw>: a size past 32 bits`, `<draw>: indirect buffer nil` (or of another class), and a bind of a
    resource that is not the simulator's (`<selector>: a buffer of class <c>, not the simulator's`, and
    the same for a texture or a sampler);
  - `set{Object,Mesh}Bytes:length:atIndex:: <n> bytes` past 16 MiB;
  - on metalhostd, a command it cannot read or one naming an object it does not have.
- **Pipeline state.** `requiredThreadsPerObjectThreadgroup` and `requiredThreadsPerMeshThreadgroup`, which
  `MTLSimRenderPipelineState` lacks, answer 0 in every dimension (no size required): this runtime's
  descriptors have no field to require one.

What libsimshim carries is no gap in `tests/metal/coverage/apicov-gaps.txt` and no hidden stub in
`simshim_respond.h`, so a user app's `respondsToSelector:` answers YES for it. apicov reads the entry
points, device hooks and encoder methods from `simshim_mesh.m`'s tables (`IMPL_TABLES`; an
`enc_not_carried` entry refuses by name and is not counted as carried). Metal's own `supportsMeshShaders`
still answers NO; its mesh flow and draws do not ask it (gap line tagged `later`).

Tile pipelines (`newRenderPipelineStateWithTileDescriptor:` and its async forms) still abort in
MTLSimDevice. tests/metal/mtlprobe.m's mesh checks build both kinds of pipeline, draw a triangle with
each, and check the refusal.

## Wire (vkmtl_proto.h, linux/mtlvk/src/conn/mesh.rs and conn/tess.rs)

Request 60 is `MESH_RPS_NEW`: u64 id, object, mesh and fragment function; 8 × 10 u32 colour attachments
as in `RPS_NEW`; u32 depth, stencil, samples, alpha to coverage, alpha to one, rasterization; u32
`maxTotalThreadsPerObjectThreadgroup`, `maxTotalThreadsPerMeshThreadgroup`,
`maxTotalThreadgroupsPerMeshGrid`, `payloadMemoryLength`. The reply is a status and, where the pipeline is refused, why:
a native mtlvk compiles and imports it once for one-thread threadgroups before it answers (as `RPS_NEW`, other requests go
on while the compiler works), so a refusal is the app's NSError. The states its draws use are made at the first draw of
each pair of threadgroup sizes. metalhostd refuses `maxVertexAmplificationCount` above 2 itself.

| Command | Name | Body |
|---|---|---|
| 75 | `C_RE_MESH_BUFFER` | u64 buffer, offset; u32 stage (2 object, 3 mesh), index |
| 76 | `C_RE_MESH_BUFFER_OFFSET` | u64 offset; u32 stage, index |
| 77 | `C_RE_MESH_BYTES` | u32 stage, index, length, 0; bytes |
| 78 | `C_RE_DRAW_MESH_THREADGROUPS` | u32 grid[3], object threads[3], mesh threads[3] |
| 79 | `C_RE_DRAW_MESH_THREADS` | u32 grid[3], object threads[3], mesh threads[3] |
| 80 | `C_RE_DRAW_MESH_INDIRECT` | u64 buffer, offset; u32 object threads[3], mesh threads[3] |
| 81 | `C_RE_TESS_FACTOR_BUFFER` | u64 buffer, offset; u32 instance stride, 0 (kept for the encoder's later draws) |
| 82 | `C_RE_DRAW_PATCHES` | u32 control points, patch start, patch count, instances, base instance, 0; u64 patch index buffer, offset (a buffer is refused) |
| 83 | `C_RE_DRAW_INDEXED_PATCHES` | as 82, then u64 control-point index buffer, offset (refused) |
| 84 | `C_RE_TESS_FACTOR_SCALE` | f32 scale, u32 0 (1.0 until set; used only by a pipeline with the scale enabled) |
| 94 | `C_RE_REFUSE` | u32 length, text: a render encoder call that is not carried; mtlvk fails the command buffer with the text |

`RPS_NEW` (request 19) may end with a tessellation block after the vertex descriptor: u32 `'TESS'`
(0x53534554), partition, step function, factor format, `maxTessellationFactor`, winding,
control-point index type, factor scale enabled, each the Metal enum value. Without the block a pipeline
has Metal's defaults (Pow2, Constant, Half, 16, Clockwise, None, disabled). The shim always sends it.

Requests 61–69 stay free for this lane.
