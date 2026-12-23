# ISR2: native render recipe wire format

The worker (`dynamic.py`) encodes one ISR2 blob per pipeline; the driver
(`hk_isim_dynamic.h`, `isim_decode_recipe`) decodes it into `struct isim_recipe`
(`hk_isim.h`). The driver blob is `chip[4] | u32 len | ISR2 | linkage blob`.
Little-endian. No code, addresses or Gallium numbers on the wire.

```
ISR2      := "ISR2" u8 count record{count}
record    := u8 tag | u16 length | payload[length]
```

* `CORE` comes first, every other tag at most once, unknown tags refuse.
* A record overrides the CORE fields it describes. The driver then runs
  `isim_validate_recipe()` once on the merged recipe.
* `ISR1` (CORE body behind the old magic) still decodes, so existing caches stay valid.

| tag | name | owner | payload |
|---|---|---|---|
| 0x01 | CORE | integration | ISR1 body: `fmt[2] mask[2] samples buffers classes packed u16 release`, then the stages |
| 0x03 | BUFFERS | (l) | `u8 pushed` (1..30): the dense buffers past CORE's 32 vertex bindings, which the draw pushes (see below); CORE `buffers` is then 32. Present exactly when there are more than 32 dense buffers (`dynamic.buffers_record`) |
| 0x10 | TARGETS | (e) MRT, (c) formats | `u8 n (1..8)`, then per slot `u16 MTLPixelFormat (0 = nil) u8 mask u16 tile_offset u8 tile_size` |
| 0x11 | DEPTH | (d) | `u16 MTLPixelFormat depth, u16 MTLPixelFormat stencil` (0 = none) |
| 0x12 | PIXEL | (c), (d), (e) | `u8 samples, u8 written slots, u16 release, u32 flags` |
| 0x13 | TILES | (e) | empty: the fragment's LLDCOL/LSTCOL sit at TARGETS' tile offsets (Apple's layout) and the driver moves them to the pass's layout at link; needs TARGETS |
| 0x15 | IMAGEBLOCK | tile | one byte, 4. G15S private uint at Apple byte 8, mapped through TARGETS and TILES to a second, cleared R32Uint attachment. Requires AGX1 length marker 0x84 and command 112. |
| 0x14 | DISPATCH | mtl4n-tile | `u8 version, u8 flags` (bit 0: threadgroupSizeMatchesTileSize; bit 2: the vertex stage writes its instance as the layer, and the driver draws one instance for each layer of the pass; a driver takes it if it names `TLA`). Version 1 uses three vertices in a triangle. Version 2 uses four vertices in a strip and requires TQ, on every chip but G15S also TQ3. Both run a tile function as the fragment program (`tile.md`) and draws only through `isim_cmd_dispatch_tile`. Version 4 has two more bytes, for a tile function whose threads meet at barriers (below). With several samples (PIXEL `samples`, a driver with `TMS`) only version 1, and its helper flag too: the strip's triangles share pixels. The hardware cuts that triangle, which runs some threads twice, unless the driver draws it in a larger viewport (`TM1`): the worker compiles a function that does not wait for its tile only for a driver with `TM1`. The dispatch itself is no part of the record: with `TDA` the driver takes the pass's area with it (`struct isim_tile_dispatch_area`, `hk_isim_tile.h`), which only the runtime asks for. Needs PIXEL with `ISIM_RECIPE_OWNS_PIXEL`, a colour attachment, no depth, stencil or coverage flags and no vertex layouts or tessellation |
| 0x20 | VERTEX | (f) | owner-defined, at most 255 bytes, stored raw in `recipe.vertex`; `vertex.py`: fetched PerVertex layouts and the vertex ID bound |
| 0x30 | ARGUMENTS | (g) | `u8 version (1), u8 vertex heaps, u8 fragment heaps`: bit 0 the stage reads the texture heap (pointer 47), bit 1 the sampler heap (pointer 52), bit 2 the fragment information heap (pointer 51, IH). Present exactly when a stage reads a heap |
| 0x31 | SAMPLING | (h) | per stage (vertex, fragment): `u16 compare, u16 one_d, u16 one_d_array` (`sampling.py`), or the same as `u32` (24 bytes) when a mask passes bit 15 and the driver accepts `SW`; bit i of compare is dense sampler i (bound samplers in slot order, then the constexpr samplers) that a depth comparison reads; bit i of one_d / one_d_array is dense texture i that Apple's code reads as 1D / 1D array |
| 0x32 | IMAGES | render | `u8 version (1), u32 written`: the fragment's written textures as Metal slots, a subset of its textures. Version 2 (accept `IMT`), where one is not written as a 2D or 1D texture: three `u32` more, those written as an array, as a cube (in both: a cube array) and as a 3D texture. The fragment writes them with imgwci through pointer code 50, its dense image (PBE) table (below). Present exactly when the fragment's pointer table has code 50; needs PIXEL flag `ISIM_RECIPE_WRITES_MEMORY` (`images.py`, `dynamic.images_record`) |
| 0x38 | PREAMBLE | (compute-dylib) | per stage (vertex, fragment): seven `u64` words of constant program input halves 64..511 (bit i of word w is half 64·(w+1)+i), which CORE's 64-bit `live` cannot name; every half bound, the stage has a constant program. Present exactly when a stage reads such a half (`dynamic.preamble`) |
| 0x39 | FUNCTIONS | modern-ftab | a stage's linked functions (below), decoded into `recipe.functions` |

DISPATCH version 4 is `u8 version (4), u8 flags (1), u8 geometry, u8 slot`, for a tile function
with a `threadgroup_barrier` or a `[[threadgroup(n)]]` argument on a trial G15S or G17S driver
(`ISIM_TILE_LOCAL_TEST`). `geometry` is 1 for the triangle, 2 for the strip; the driver names the one it
takes as `TG1` or `TG2`, beside `TQ` (and `TQ3` on G17S), and naming both or neither takes none. `slot` is the
argument's index n, 0..30, or 255 for a function that has none. The fragment has exactly one
load of binding 238 when `slot` is an index and none when it is 255. With record IMAGEBLOCK the
function may write the word back: PIXEL then has only class bit 1 or none. (Version 3 is not used.)

Record FUNCTIONS (`ftab.render_record`, `isim_decode_functions_record` in
`hk_isim_dynamic.h`): `u8 version (1), u8 stage (1 = fragment), u16 ptr_base,
u64 live_high` (constant program inputs from uniform half 64 on, bit i = half
64 + i; CORE `live` holds halves below 64), `u8 ptr_count (<= 32), u8
binding[ptr_count]` (a dense buffer slot, 255 for a zero word, or 244 for the
viewport depth ranges, accept `FTZ`; replaces the
stage's CORE pointer table, whose `ptr_count` is 0; the fragment has no
textures or samplers),
`u8 nfunc (<= 16), u32 offset[nfunc]` (each linked function's byte offset in
the stage image), `u8 nbits (<= 4), u8 bits[nbits][32]`, `u8 npatch (<= 32)`,
then per patch `u32 at, u8 high, u8 index, u8 bitmap`: after upload the driver
writes the low (`index` < nfunc) or high 32 bits of image base + offset[index]
into the instruction at byte `at`, bit k at instruction bit `bits[bitmap][k]`.
The worker leaves offset[index] in each low half and 0 in each high half; the
driver checks that first. A patch may lie in the constant program, and in a fragment
whose one function is inlined it is an `ldimm` after the code that nothing runs. See
function_tables.md.

Masks are physical channel bits: R=1, G=2, B=4, A=8 (`batch.channels()`).
With TILES, TARGETS tile offsets and sizes are Apple's own layout, which the
fragment code keeps (`isr2_targets.py`); the driver moves LLDCOL/LSTCOL to the
render pass's layout when it links the fragment, and refuses the link when the
pass spills an attachment the code reaches. Without TILES the code is already
placed and the driver links it as it is. With TARGETS, CORE's two colour slots
are empty and its classes byte holds the written slots, as PIXEL does.
Formats are Metal `MTLPixelFormat` values (`metalenum.PIXELFORMAT`); the
driver maps them in `isim_pipe_format()` / `isim_pipe_depth_format()`.
`PIXEL.flags` uses `ISIM_RECIPE_*` from `hk_isim.h`.

Colour slots (owner (c) for formats, masks and blends):
* A driver that accepts TILES (13) gets every fragment that writes colour,
  or has more than two slots, as TARGETS plus TILES, up to eight slots with nil slots anywhere, and the
  code as Apple compiled it (`tiles.tile_stores()` checks it). For any other
  driver the worker relocates one or two slots itself and keeps the ISR1
  form while CORE can name the slots (`dynamic.isr1_colours()`, the check a
  driver without TARGETS applies). A vertex-only pass has up to eight slots
  without TILES: no code reaches them. Otherwise TARGETS carries them and CORE's
  colour slots are zero: `isim_decode_targets()` replaces them whole.
* TARGETS formats are every MTLPixelFormat in `isr2_targets.METAL`, the same
  set as `isim_pipe_format()`. The extended-range (`_XR`) formats refuse.
  `tile_size` is Apple's tile bytes per sample (LSTCOL lanes << lane width),
  and `tile_offset` is LSTCOL field 57. The reply's `bytes` field is Metal's
  imageblock sample length, which differs from the tile bytes for packed
  16-bit formats and RGB10A2Uint.
* The written slots (`classes`) are the slots Apple's fragment stores: a
  subset of the masked slots. The fragment metadata's `color_classes` holds
  their partitions. A no-op blend stores nothing. The release
  follows `dynamic.release_ok()` / `isim_release_ok()`:
  * gate bit 9;
  * bits 2-7 hold two bits per colour partition, set unless a written slot
    owns the partition; slot s < 3 is in partition s and every later slot in
    partition 0 (`dynamic.colour_partitions()`; Apple's gap-0-3-7 releases
    0x2f3 and gap-2-5 0x233);
  * bits 0-1 are coverage: bit 0 is clear where the fragment writes a sample
    mask or device memory. Both are clear in a fragment with calls, which
    keeps the two classes beside the colours it orders
    (`isim_keeps_class_1()`). Any other such mask than 0x2f0 answers only a
    driver that accepts `PC1` (`dynamic.check_kept_classes`).
* Release 0 (owner q): Apple's `GPU_METADATA_2` root field 1 is absent, so
  the loader releases nothing. The fragment owns the gate and every class:
  it opens with one PIXWAIT for all of them (RealityKit's PBR fragment waits
  for 0x3ff, class 0x100 included) and its final PIXREL releases them
  (`relocate.pixel_protocol`). The recipe has PIXEL flag
  `ISIM_RECIPE_OWNS_PIXEL` (bit 10; bit 8 is FW, bit 9 EARLY_TESTS) with release 0, and the driver's loader
  emits no PIXREL. The fragment must write colour, since CORE decodes a
  fragment stage from its classes or release. The written slots come from
  the fragment's stores, within the masked ones. Only for a driver that
  accepts `PO` (`dynamic.check_owned`).
* There is a fragment stage exactly when the release is nonzero or the
  fragment owns every class, even one that stores no colour.
* Load binding 253 is the four blend-colour floats (Apple's
  FragmentBlendColor driver constant). It is valid only in the fragment
  stage, with count 8, and comes with PIXEL flag
  `ISIM_RECIPE_BLEND_CONSTANT`. The driver uploads the command buffer's
  dynamic blend constants at draw time.
* A fragment that stores to device memory comes with PIXEL flag
  `ISIM_RECIPE_WRITES_MEMORY` (accept `FW`): the draw writes memory
  (barriers, render packing). It has a writable pointer (flag 1), or a store
  in its code through an address it reads from memory, such as a pointer in a
  constant argument buffer, which no metadata names
  (`relocate.device_stores`). Its tests run where Apple's depth mode (fragment GPU_LD_MD root 2, field 4) puts them
  (`recipes.fragment_writes`). Mode ANY tests late, the driver's own mode for
  a storing fragment. Mode UNCHANGED adds `ISIM_RECIPE_EARLY_TESTS`, and the
  driver keeps the tests it gives a fragment that stores nothing, so only
  fragments that pass store. The flag needs accept `FD`, as does a depth or
  stencil attachment under either mode. GREATER and LESS, and UNCHANGED with
  a depth write, refuse by name with a writable pointer. A store only the code
  shows refuses nothing: under those modes the flags are the ones that keep
  the tests the driver gives the fragment without them, late over a depth
  write and early otherwise. A fragment that owns every pixel class
  (`ISIM_RECIPE_OWNS_PIXEL`) and tests early needs accept `OE`. Without it the
  fragment refuses by name, but for a store only the code shows: it gets no
  flag then, and nothing waits for what it stores, neither a later pass nor
  the CPU (`recipes.owned_writes`).
* A vertex, mesh or object function that stores to device memory comes with
  PIXEL flag `ISIM_RECIPE_VERTEX_WRITES_MEMORY` (bit 11, accept `VW`;
  `recipes.vertex_writes`): it has a writable pointer, or a store in its code
  (`relocate.device_stores`). It is the one flag of a recipe without a
  fragment. The driver treats the stage as a compiled one that stores: its
  draws write memory, and the vertex program runs without rasterization too
  (Metal: a void vertex function and no fragment function), where the runtime
  sets Vulkan's rasterizer discard. The runtime ends the rendering at a
  barrier after any native draw, so later draws of the pass see the stores.
  Apple's compiler stores the records of a mesh function's primitives and an
  object function's payload itself, through addresses in special registers 64
  and 65, and 62 and 63: those need no flag. Where the code does not show a
  store to be one of those, the function's AIR decides (`air_stores.stores`).
  An object function that stores is refused where it runs as the hardware's
  object stage (G17S), which can run a threadgroup twice (mesh_tess.md).
  The driver takes every object function for one that stores; its flag tells
  mtlvk, which refuses to replay a draw that stores (vertex amplification,
  rasterization rate maps). Vertex, mesh and object texture writes refuse
  where Apple's metadata names the texture.
* A fragment that writes textures (Metal `access::write` or `read_write`,
  raster order groups included) has a writable pointer at Apple's slot 50:
  its dense image table, one PBE descriptor per position of its texture
  table (slot 49). Apple numbers both tables over every texture the stage
  reads or writes (GPU_LD_MD texture read and write masks together), in
  Metal slot order, so the recipe's fragment `textures` holds the written
  ones too and the draw pushes their resource IDs. The pointer is code 50
  and record IMAGES (0x32) names the written textures. The driver fills a
  written position with the PBE of the texture's storage descriptor (set 1
  binding 1, at the texture's set index) and every other position with a
  null PBE. The draw also carries `ISIM_RECIPE_WRITES_MEMORY` (FW). The
  worker checks every imgwci (`images.py`): through the table, and an
  immediate position of a written texture. Version 2 of the record names the
  arrays, cubes and 3D textures, since the PBE of each is different. The worker
  names no cube: it refuses a write to a cube or cube array by name, since the
  texels of one did not arrive on an M3 Pro, an A18 Pro and an M5 Pro
  (`images.py`). A level or
  layer may be any value: Apple's store takes both from registers, and the PBE
  holds every level and layer of the texture. Register and uniform indices,
  imageblock writes, one texture written as two types
  and a written texture without an imgwci refuse by name, as do
  vertex texture writes and texture writes with linked functions. Texture
  atomics and a write to a texture of an argument buffer put the function in heap mode (writable image heap, slot 48),
  which refuses as a writable pointer.

Stage load bindings (`isim_load.binding`), reserved per owner:

| value | meaning | owner |
|---|---|---|
| 0..31 | dense buffer slot (`ISIM_MAX_BUFFERS`, Metal allows 31 per stage) | - |
| 238 | the byte offset of the tile function's threadgroup argument (`ISIM_LOAD_THREADGROUP_OFFSET`): count 2, offset 0, fragment only, with DISPATCH version 4 | tile |
| 240..243 | argument buffers: 240 heap indices (one byte per word: dense texture position, `0x40` + dense sampler position, 255 zero), 241 constant data (`offset` = byte length of the inline data, at most 64 KiB, past 128 bytes only for a driver that accepts `LD`; the range receives its address) | (g) |
| 244..247 | depth, stencil, sample constants | (d) |
| 248..252 | vertex fetch: 248 element count bounding the vertex ID (record VERTEX); 249 Apple's AttributeStride words (one literal byte per 32-bit word: the dense vertex binding whose bound stride fills it, 255 zero; accept `VA`, and `TA` in a post-tessellation vertex function, `vertex.py`); 250..252 reserved | (f) |
| 253 | blend constants (4 x f32) | (c) |
| 254 | texture heap indices (`is_null_texture`) | existing |
| 255 | literal (`2 * count` bytes, past 128 only for a driver that accepts `LD`) | existing |

Stage pointer-table codes (`isim_stage.pointers`, one per 8-byte table word):

| value | meaning | owner |
|---|---|---|
| 0..31 | dense buffer slot | - |
| 45 | vertex draw parameters | existing |
| 128..157 | pushed buffer k = code - 128 (record BUFFERS, `ISIM_POINTER_PUSHED_BUFFER`) | (l) |
| 47, 52 | texture and sampler heaps | (g) |
| 51 | fragment information heap, paired with 47 (IH) | (g) |
| 49, 53 | dense texture and sampler tables | existing |
| 50 | fragment dense image table (`ISIM_POINTER_IMAGES`): one PBE descriptor per position of the texture table, from the storage descriptor for a texture record IMAGES names, a null PBE elsewhere | render |
| 244 | fragment viewport depth-range table (`ISIM_LOAD_DEPTH_RANGE`) | (d) |
| 254 | dynamic library call record: 64 zero bytes (`ISIM_POINTER_CALL_RECORD`), accept tag `RC` | (compute-dylib) |
| 255 | zero word | existing |

Buffers (owner l): Metal binds 31 buffers per stage. The dense buffers are the vertex
stage's slots, then the fragment's, each in slot order, up to 62. The first 32 are Vulkan
vertex bindings (`AGX_MAX_VBUFS`), as the reply's buffer list names them. The rest are
pushed: the draw writes pushed buffer k's address word, metal2vulkan's
`FieldValue::BufferAddress` (the address less 2^31, the nil buffer's where none is bound,
refused below 4-byte alignment), into the push window. Pushed buffer k is at byte
`align8(end) + 8 k`, where `end` is the end of the resource IDs (the last one written whole,
0 with none): `dynamic.pushed_offset`, `isim_pushed_buffer_offset`,
`render/agx/resources.rs`. A pointer reaches a pushed buffer through code 128 + k. A load
does not (the worker refuses it by name), since the driver bounds a load by the buffer's
range. The resource IDs and the pushed addresses share the 256-byte window, and a pipeline
past it refuses. The runtime tracks a pushed buffer as it tracks a bound slot (read access),
so a rebind or an offset change pushes it again.

Dynamic library calls (owner compute-dylib, `dylib.py`): a stage that calls Metal dynamic
library functions starts its pointer table with Apple's call context (`bindings.CALL_CONTEXT`:
160 bytes in a vertex stage and 168 in a fragment stage, then the stage's own pointers), and
loads a 32-bit context flag (source 65). Main skips the call stack prologue when the flag is
zero. The constant program reads the word at byte 20 of the call record, the context's last
word. The worker links only functions that need no context, so the flag is a literal zero,
the record is code 254 and every other context word is 255. A pointer to the flag's source
past the context (a fragment whose constant program loads a buffer has one) is code 254
too, so the flag reads zero through it. The constant program reads the
record's pointer from u76..79 (vertex) or u80..83 (fragment), so record PREAMBLE names
those inputs. The stage's `gprs` cover the linked functions. Apple's compiler takes only a vertex and a fragment
library that name the same dynamic libraries: beside a stage that calls some, one that was linked against
none is linked against them too (`batch.name_libraries`). A main function can still need a stack frame after skipping the prologue.
For that case the worker can resolve a single bound library at pipeline creation. Each stage must
load exactly that install name. The imported symbols across the stages must account for every
export of one AIR module. Apple's linker combines it with each stage that calls into it, separately to
preserve the two dyld tables; a stage without calls is linked alone. The worker checks the full recompiled images for unresolved symbols, relocations,
calls and stack accesses before decoding their ordinary stage metadata. The request digest still
includes the dynamic library bytes. Unsupported call contexts continue to refuse.

Pointer slots stay as decoded by `isim_decode_stage` (45, 49, 53 today). (g) owns
new argument-buffer pointer slots (47 and up): 47 is the texture heap and 52 the sampler
heap that heap-mode stages index with the low word of a `gpuResourceID`. The runtime places
every texture and sampler there at its set-1 index (`hk_isim_heap.h`). A heap-mode stage
samples its own constexpr sampler k (GPU_LD_MD's constant list) through the same sampler table
with handle k, so the driver gives a stage with constants a mirror of the sampler heap holding
them at 0..k-1, and the consumer (`linux/mtlvk`) hands out sampler indices from 16
(`ISIM_HEAP_FIRST_SAMPLER`). The runtime places a sampler with its state's `SamplerWord`,
which the driver applies as it does to a bound sampler (owner (h)). Heap-mode draws refuse
until a consumer has placed a resource, and from the time a consumer offers a sampler index
below 16. An mtlvk that numbers samplers from 1 therefore loses only its argument-buffer
draws and never reads a constant sampler in place of its own. SAMPLING marks only reads
through the dense tables (pointers 49 and 53): `sampling.py` refuses a comparison or 1D read
through a register handle, which is how a heap-mode stage reads.

With IH, a fragment can read a bound texture through slot 47 and its 64-bit
information word through slot 51. Both tables come from the compute path's set 1
mirror. Consecutive ImageHeapIndex constants name the texture arguments even when
the linker read mask is empty. Load 254 publishes their resource IDs and maps the
null sentinel to zero. The driver checks each index in both tables before launch.
This layout permits dense samplers at 53. Indirect texture indices, writes through
the image table and vertex information pointers remain unsupported.

Each draw publishes the resource IDs of both stages' textures, then samplers, in ascending
Metal slot order (vertex first): 8 bytes each while there are at most 16 in all (Vulkan's
128-byte floor). Past that a texture takes its 4-byte low word and a sampler stays whole,
since the driver applies its high word (the runtime's `SamplerWord`, owner (h)); at most 64
IDs (`dynamic.RESOURCE_WORDS`) within the driver's 256-byte push window (`dynamic.push_bytes`;
a fragment at Metal's limits, 31 textures and 16 samplers, takes 252). The runtime
(`render/agx/resources.rs`) and the driver (`isim_push_offset`) place them from the same masks.

The linkage blob (`linkage.py` / `hk_isim_dynamic_link.h`) is separate and owned
by (b). `struct isim_extra.link` in `hk_isim_render.h` bounds its size (96 bytes).
The driver still decodes version 1. `linkage.py` emits version 2:

    2 | flags | UVS words | CF registers | user varyings | clip distances
      | binding count | (code, spec) per binding

* `flags`: bit 0 point size, bit 1 render-target array index, bit 2 viewport
  index (from vertex `GPU_ARCH_LD_MD`). Layer and viewport share one UVS word.
* UVS words = 4 + user words + point size + layer word + clip distances.
* Bindings come in fragment coefficient order. `code` is a user varying's
  physical index or a system source: `0xf0` W, `0xf1` Z, `0xf2` point coord,
  `0xf3` primitive id, `0xf4` and `0xf5` the barycentric weights of vertices 0
  and 1, over w and linear (accept `BC`). `spec` = `width - 1 | mode << 2 | 16-bit << 4`
  (mode 0 perspective, 1 flat, 2 linear).
* W comes first where there is one. Z follows it at once, or it stands behind other bindings (accept `CO`): Apple's compiler
  gives the first coefficient registers to what the coverage run of a long fragment reads, and Z is behind that when only
  the shading run reads it.
* A fragment that reads only the perspective-correct barycentric weights is compiled to the same code as one that reads
  the linear ones: Apple's compiler asks for the weights over w and does not divide by 1/W, and we run its code as it is.
  What macOS shows for vertices of different w, and the order of the weights in a triangle strip, are not measured.

16-bit varyings use the hardware 16-bit class in Apple's compiled layout:
32-bit varyings first (smooth, flat, linear, one word per component), then
16-bit ones (smooth, flat, linear, two per word, each group padded to a word).
Their coefficient slots follow the 32-bit ones, one per component. The vertex
body keeps its UVSW stores; only 32-bit locations may be relocated.

A vertex-only pipeline (`linkage.stencil_vertex`, owner p) has no varyings:
Apple's linker drops what no fragment reads (RealityKit's occlusion query writes 6 UVS
words with its fragment, 5 alone), and the worker refuses a vertex-only
stage that still writes one. Its point size, layer/viewport word and clip
distances stay, as the rasterizer reads them. Position and point size keep
version 1 (`1 | point | 4 + point | 0 | 0`); a layer/viewport word or clip
distances take version 2 with no CF registers and no bindings, for example
`2 4 5 0 0 0 0` for RealityKit's stencil grid, which writes the viewport index.

Rules for every owner:
* Change only your own record, decoder function, validate clause and load codes.
* Add a unit test in `tests/metal/native` and keep `python3 -B -m unittest discover` green.
* Refuse with a precise message rather than guess.

## Version handshake

A worker upgrade must never silently break a kit that is still running. The
driver exports `const char *isim_recipe_accept(void)` (`ISIM_RECIPE_ACCEPT` in
`hk_isim_render.h`): the containers it decodes, then the ISR2 record tags it
honours, in hex, then `L<n>` for each linkage blob version past 1 it decodes,
for example `ISR1 ISR2 01 10 L2`. The runtime frames that string
as an optional fifth request record after the four pipeline records, so it is
part of the request digest and of the AOT cache key. `aot.py --accept` builds
the same requests. A request without the record comes from a driver that takes
ISR1 alone.

An optional sixth record follows the accept record, and only it: the dynamic
libraries the stage libraries were linked against (`metal -l`), as u32-prefixed
metallibs (`dylib.bundle`, the compute request's fourth record). The runtime
sends it only to a driver with an accept record, and never empty; `aot.py`
reads it from a capture's `<id>-dylib.metallibs`. A request with calls answers
only a driver that accepts `RC` (`dynamic.check_calls`). A stage with more than
12 uniform loads, up to `ISIM_MAX_LOADS` (`dynamic.MAX_LOADS`), answers only a
driver that accepts `UL` (`dynamic.check_loads`). A fragment that owns every
pixel class (release 0) answers only a driver that accepts `PO`. A vertex
function that reads a layout of dynamic stride (AttributeStride words, record
VERTEX's `BIND_STRIDE`) answers only a driver that accepts `VA`. A
post-tessellation one (record TESS's `PATCH_BIND_STRIDE`) answers only a driver
that also accepts `TA` (`dynamic.check_attribute_strides`). A stage whose
constant program spills registers answers only a driver that accepts `CSP`
(`dynamic.check_constant_spills`): the spilled words lie behind the program's
inputs in the frame that `pre_scratch` sizes. The worker refuses a frame past the driver's bound by name: 360 bytes in a
vertex stage, 4096 in a fragment or mesh stage, and the inputs alone in an
object stage (`linkage.launch`).

The worker answers only in an accepted form. Otherwise it refuses by name, for
example `driver accepts ISR1, worker emits ISR2` or `driver accepts ISR2
records 01 10, worker emits 11`. Add your tag to `ISIM_RECIPE_ACCEPT` in the
same commit that makes `isim_decode_recipe` honour it.

Kernel requests carry the same record (`pipeline/agx.rs`). The driver appends
`ISIM_COMPUTE_ACCEPT` (`hk_isim_compute_abi.h`): `ISC1`, then the ISC1 forms
past it that `isim_decode_compute` honours: `CH` (the texture heap), `CB` (the
Metal heaps of set 1, texture and sampler, as one index space; a recipe cannot
tell a resource-ID read from an `ImageHeapIndex` one, so every heap source needs
it), `CS` (the stage-in region), `CA` (a stage-in layout's bind stride), `CR`
(the dynamic library call record), `RT` (a GEN1 ray-tracing kernel) and `CI`
(an explicit-layout imageblock: its sample bytes after the threadgroup list,
launched as Borealis' 32 by 32 imageblock).
`compute.check_accepted` refuses a kernel by name, for example `driver lacks the
stage-in region (CS)`. `CF` (linked functions) and `CP` (a linked function's address
in the constant program: bit 1 of an ISF1 patch's half byte, function_tables.md) stand
for the ISF1 trailer. `T1` names no form: the driver takes a recipe whose
`max_threads` is up to 1024 at any register count. A driver without it (or
without an accept record) refuses one past `agx_occupancy_for_register_count`
of the kernel's registers, so the worker gives it that bound
(`compute.group_threads`), and the runtime refuses a dispatch past it by name.
`compute.CONTRACT` lists every compute token and what a driver without it gets;
`suite/contract.py` checks a kit's drivers against it.
