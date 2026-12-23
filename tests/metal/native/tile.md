# Tile render pipelines on the native path

Metal 3 `newRenderPipelineStateWithTileDescriptor:`, the `setTile*` binds and `dispatchThreadsPerTile:`,
and the MTL4 twins (`MTL4TileRenderPipelineDescriptor` from the MTL4 compiler, the tile argument table and
the MTL4 render encoder's `dispatchThreadsPerTile:`, which libsimshim replays as the Metal 3 calls,
`mtl4.md`) run a tile function between the draws of a render pass. On the native path the tile function
is compiled with Apple's compiler and Borealis runs it as the fragment program of one full-screen
triangle at the pass's tile size (`isim_cmd_dispatch_tile`) or a four-vertex strip with DISPATCH v2.

A driver advertising `TQ` accepts the strip on G15S, and on every other chip only if it also
advertises `TQ3`: drivers from before one build for all chips named `TQ` where they lacked the
passes behind it. The compiler emits the four corners of the padded viewport in strip order. Version 1 lost 115 stores in the padded rows of
a 64×48 surface even when the visible colour matched. The driver requires v2 for stores
on partial tiles and checks the attachment and render area before drawing. The extra
`tile_edges` family checks every thread of the padded grid and two guard bands.

The same two words permit the private attachments of an explicit imageblock. The AIR,
instruction, attachment, dispatch and pixel ordering checks are the same on all four chips.
All four have run these cases: G15S, G16G, G17P and G17S.

## What a tile dispatch is

Metal has a tile function run once for each pixel of every tile of the pass, between two draws. On the hardware that is an
ordinary draw whose fragment program is the tile function:

* rectangles that cover whole tiles, one instance for each layer of the framebuffer;
* no depth or stencil test, and no depth or stencil writes;
* viewport and scissor are the framebuffer rounded up to whole tiles, so the threads of an edge tile's pixels outside
  the framebuffer run too;
* the size and count of the tiles reach the program as driver constants.

Tile threadgroup memory belongs to the render command, not to the program: the command says how much tile memory the
imageblock and the threadgroup memory need together. The drm/aurora render command has no such field on G15S to G17P:
Borealis sizes tile memory from the imageblock sample size alone. So tile threadgroup memory is refused by name (below).

## What Apple's compiler emits

Source: applegpu-nt 27.3 (`tile_render_pipelines` scripts) for g15s, g16g, g17p and g17s; the cases in
`suite/cases/modern_tile_dispatch.py`.

* The tile object's outer section is `__TEXT,__compute`. Its metadata sections are `__fragment` ones, and
  the `GPU_LD_MD` stage string is `tile`. It has no `GPU_LD_MD` table 5 (no varyings) and no root table 2
  (no fragment depth state).
* `GPU_METADATA_2` field 1 (the loader release) is `0x100`. The program opens with `pixwait 0x300` and
  ends with `pixrel 0x300`: the gate and class 8.
* Special registers: 9/10 `thread_position_in_threadgroup`, 26/27 `threadgroup_position_in_grid`. These
  are the fragment's position in its tile and the tile's position.
* A `[[threadgroup(n)]]` argument adds driver constant 43 (its offset in tile memory) and root fields 18,
  32 and 33 (on g17p, `modern_tile_average`: 1, 3 and 1). These fields are individual bytes.
  G15S and G17S give the same binding layout. For `modern_tile_average` and
  `modern_tile_reduce_tgmem`, the first offset occupies halves 0 and 1. For
  `modern_tile_imageblock_sum`, a device pointer occupies halves 0 through 3
  and the offset occupies halves 4 and 5. The destination comes from the
  kind-0 DMA range. In a two-argument kernel with slots 7 and 2, constant 43
  names dwords 0 and 2 respectively. Dword 1 is padding. The worker decodes
  these bindings before refusing dispatch. Neither the offset records nor these
  byte flags establish barrier support or a storage reservation.
* applegpu-nt refuses shader-declared `threadgroup` variables in tile functions (`cannot emit pipeline`).
* The driver constants of tile functions, by the number the metadata gives them:

  | Number | What it holds |
  |---|---|
  | 43 | offset of each threadgroup argument in tile memory |
  | 54, 55 | size of the dispatch in a tile |
  | 56, 57 | number of tiles |
  | 95, 96 | tile width, tile height |
  | 111 | threadgroup memory size |
  | 115, 116 | offset of the tile |
  | 117 | layer of the framebuffer |

  None of them appears in an accepted tile program.

## What iSim does

* **mtlvk** (`linux/mtlvk/src/conn/tile.rs`) handles `TILE_RPS_NEW` (request 45). Its body is `{u64 id, u64
  tile function, 8 x u32 colour pixel formats (0: none), u32 rasterSampleCount, u32
  threadgroupSizeMatchesTileSize}`. A native build sends the worker this request:
  * `tile colors [...] samples S matches M` and `tile: NAME`;
  * the render form's four-line state;
  * the tile function's library as the third record and an empty fourth record.

  metalhostd's `newRenderPipelineStateWithTileDescriptor:` sends the body. A request without one (an older
  metalhostd) is refused by name.
* **The simulator client** (libsimshim and metalhostd, `tile_client.md`) carries an iOS simulator app's tile
  render pipelines, binds and dispatches to these requests. The app gets an `MTLSimRenderPipelineState`, and
  metalhostd sends the tile stage's binds at each `dispatchThreadsPerTile:`.

  Each encoder command maps to one call:

  | Command | Call |
  |---|---|
  | `C_RE_BUFFER`, `_BUFFER_OFFSET`, `_BYTES`, `_TEXTURE`, `_SAMPLER` with stage 4 | `setTile*`, into the encoder's tile tables |
  | `C_RE_DISPATCH_TILE` (98) | `RenderCommandEncoder::dispatch_threads_per_tile` |
  | `C_RENDER_PASS_TILE` (112) | starts a pass with explicit tile requirements, currently refused before any attachment is touched |
  | `C_RE_TGMEM` (99) with stage 4 | refused by name |

  A pass with any explicit tile property uses command 112. Its body starts with the
  832 bytes of command 7 and ends with four little-endian 64-bit values in order,
  `tileWidth`, `tileHeight`, `imageblockSampleLength` and `threadgroupMemoryLength`.
  The distinct command prevents an older receiver silently ignoring the extra fields.
  Passes without these properties still use command 7 unchanged.

  G15S can request a four-byte explicit uint through ISR2 IMAGEBLOCK.
  A pass with 4 or 8 bytes of capacity, square 16 or 32 pixel tiles
  (default 32), one BGRA8Unorm colour and no depth, stencil, multisampling
  or threadgroup memory receives a private R32Uint attachment. The runtime
  clears it at the start and keeps it inaccessible to the application.
  Both the pass and every pipeline must opt in. An ordinary two-colour pass
  cannot bind these pipelines. The compiler checks the AIR member type,
  size, alignment and raster order group and the actual tile instructions.
  The driver relocates the accesses at byte 8 and refuses spills or resumes.
  A DISPATCH v2 reader can write a device buffer without storing colour.

  The plain build refuses `TILE_RPS_NEW` by name.
* **The worker** (`tile.py`) compiles two things:
  * the tile pipeline with applegpu-nt;
  * its own vertex function `isim_tile_vertex` (one triangle over the render target) as a vertex-only
    render pipeline.

  It renames the tile object's section to `__fragment` and changes the program's `pixwait`/`pixrel`
  `0x300` to `0x3ff`, so the program owns the gate and every pixel class (`ISIM_RECIPE_OWNS_PIXEL`). That
  orders it after every earlier fragment of its pixel and before every later one, at least as strictly as
  Apple's class 8. The reply is a render pair with linkage version 2 (`02 00 04 00 00 00 00`) and record
  DISPATCH (0x14, `ISR2.md`). A tile program that stores to device memory gets PIXEL flag
  `ISIM_RECIPE_WRITES_MEMORY`.
* **The runtime** (metal2vulkan `render/agx.rs`) imports the pair. It looks up `isim_cmd_dispatch_tile` in
  the ICD and records `dispatchThreadsPerTile` with it. Such a pipeline state draws nothing else, and no
  other pipeline state can be dispatched.
* **Borealis** (`hk_cmd_draw.c`, `isim_cmd_dispatch_tile`, `hk_isim_tile.h`) checks the dispatch, then:
  1. saves the dynamic state;
  2. sets the viewport and scissor to the render area rounded up to whole tiles (as Apple's scissor; the
     hardware scissor stays clipped to the framebuffer), rasterization on, fill, no cull, no depth bias,
     1x1 fragment shading rate, sample mask all, no depth, stencil or depth-bounds test, triangle list;
  3. draws 3 vertices, 1 instance;
  4. restores the dynamic state.

  A tile pipeline outside `isim_cmd_dispatch_tile`, or a dispatch without one, is refused by name in
  `hk_draw_impl`.

Ordering: the dispatch is same-pass work, ordered against the pass's other draws by pixel classes. It
does not depend on another render's output, so the render-barrier rule (TA of a dependent render waits for
the earlier render's 3D) is unaffected.

## Refused by name

| What | Where | Message |
|---|---|---|
| driver without record 14 | worker | `driver accepts no tile dispatch (ISR2 record 14)` |
| `rasterSampleCount` > 1 | worker | `tile render pipeline with rasterSampleCount N: multisampled tile dispatch is not imported` |
| function constants on the tile function | worker | `tile function constants are not imported` |
| `[[threadgroup(n)]]` arguments, on a driver without `TC` and `TG1`/`TG2` | worker | `unsupported tile threadgroup memory (...)` |
| `threadgroup_barrier` in a tile function, on a driver without `TC` and `TG1`/`TG2` | worker | `tile function with a threadgroup barrier: ...` |
| an explicit imageblock on a driver without record 15; one that is multisampled, has no colour attachment, is over the size limit, or needs more than eight attachments with the colours; one beside other than one opaque BGRA8 target or with 16-byte aligned members, on a driver without `IBC` | worker | `explicit imageblock ...`, `N colours and an explicit imageblock of ...` |
| `threadsPerTile` other than the pass's tile | Borealis | `threadsPerTile is not the pass's tile size`. The pass's tile is the largest of 32x32, 32x16 and 16x16 that fits the device's tile budget (`agx_select_tile_size`); one BGRA8Unorm attachment at one sample is 32x32. The simulator client's render encoder answers 0 for both |
| a storing tile function over a framebuffer with partial tiles | Borealis | Requires the strip (DISPATCH v2) on a full single-sample BGRA8Unorm surface, 32×32 tiles, no depth or stencil |
| layered or multiview passes, multisampled passes | Borealis | `a layered or multiview render pass`, `a multisampled render pass` |
| conditional rendering, a counted visibility result, pipeline statistics or primitives-generated queries | Borealis | named in `isim_tile_dispatch_check` |
| `dispatchThreadsPerTile` under vertex amplification or a rasterization rate map | mtlvk | `REFUSED: dispatchThreadsPerTile under vertex amplification or a rate map` |
| a tile pipeline drawn by `draw*`, or a dispatch with a non-tile pipeline | runtime, Borealis | `isim_cmd_dispatch_tile (a tile render pipeline state draws only tile dispatches)`, `isim: tile dispatch without a tile pipeline` |

A tile function with a threadgroup barrier or threadgroup arguments runs as a kernel between two renderings
(`tile_air.py`, drivers with `TC`). The rows on `threadsPerTile` and partial tiles above are for the functions that run
as draws. These are refused:

| What | Where | Message |
|---|---|---|
| a colour format of which tile memory holds more than the attachment keeps (B5G6R5Unorm, A1BGR5Unorm, ABGR4Unorm, BGR5A1Unorm, RGB10A2Uint) | worker | `tile function that runs as a kernel between two passes: colour N of format F, of which tile memory holds more than the attachment keeps` |
| a colour read after it is written, in a format whose rounding is not known | worker | the same start, `colour N read after it is written, as T in format F` |
| imageblock accesses in an outlined function or through an atomic, a barrier whose flags are not constant, and other forms `tile_air.py` does not know | worker | the same start, then what it is |
| an explicit imageblock, on a driver without `IB`, or without `IBC` where the row above asks for it | worker | `tile function with an explicit imageblock ... as a kernel: this driver takes none (IB)` or `(IBC)` |
| `threadsPerTile` that is empty or larger than the pass's tile; one that differs from it with `threadgroupSizeMatchesTileSize` or a `threads_per_grid` argument | runtime | `dispatchThreadsPerTile: threadsPerTile is ...`, `... threads_per_grid argument, and threadsPerTile below the pass's tile size` |
| a threadgroup argument without memory, outside the pass's `threadgroupMemoryLength`, not in steps of 16 bytes, or sharing memory with another | runtime | `dispatchThreadsPerTile: a threadgroup argument ...`, `two threadgroup arguments share memory` |
| a layered or multisampled pass; a texture argument that is an attachment of the pass; a counting visibility result | runtime | `dispatchThreadsPerTile: a tile function with a threadgroup barrier in a layered or multisampled pass`, `... that also binds an attachment of its pass as a texture`, the visibility interrupt's own refusal |
| partial tiles and a function that may read a colour or the explicit imageblock after it wrote it, or that reads a colour whose clear value, as its format keeps it, is not known (RG11B10Float, RGB9E5Float, BGR10_XR and others). What a thread past the edge reads of what it wrote in the same dispatch is not measured | runtime | `dispatchThreadsPerTile: ... that reads the imageblock in a pass whose last tiles are partial, where it may read what it wrote or a colour format whose clear value is not known` |
| partial tiles and a function that reads the imageblock, if the level of an attachment (a colour, depth or stencil) is larger than the pass, loaded or cleared. What the pass's tiles hold past the edge is not measured then (`tile_refused_*_barrier`) | runtime | `... in a pass whose last tiles are partial and whose attachments are larger than it` |
| partial tiles, and a function that runs as a draw and stores to memory, if the pass's smallest attachment ends inside the last tiles or `renderTargetWidth` cuts it so, and an attachment goes on there. Vulkan's render area ends with the smallest, and what tile memory holds past it is not measured then (`tile_refused_*_draw`) | runtime | `dispatchThreadsPerTile: a tile function without a threadgroup barrier that writes memory, in a pass whose last tiles are partial, where an attachment goes on past them` |
| partial tiles: after such a kernel or anything else that interrupts the rendering, a function that runs as a draw and stores to memory, if the pass cleared a colour to other than zero or an attachment is larger than the pass. The rendering begun again loads its attachments: past the edge a colour then reads as zero or, beside a larger attachment, as something not known | runtime | `dispatchThreadsPerTile: a tile function without a threadgroup barrier that writes memory, after one with a barrier or another interruption of the pass, with partial tiles and a clear colour other than zero or an attachment larger than the pass` |

## Suite cases (`suite/cases/modern_tile_dispatch.py`)

One BGRA8Unorm attachment at one sample (tile 32x32 on Apple's driver and Borealis), so the pixel values
are exact. Filter `^modern_(mtl4_)?tile_`.

| Case | What it checks | Native g15s / g16g / g17p | Plain |
|---|---|---|---|
| `modern_tile_color_rewrite` | 64x48 (a partial tile row): draw, tile rewrite of `[[color(0)]]` from value, tile position and tile, then a plain and an additive-blend draw | PASS expected | FAIL at `TILE_RPS_NEW` (named) |
| `modern_mtl4_tile_color_rewrite` | the same as libsimshim's MTL4 replay sends it | PASS expected | FAIL (named) |
| `modern_tile_bytes_twice` | two dispatches with draws between: `setTileBytes`, then `setTileBuffer` + `setTileBufferOffset` | PASS expected | FAIL (named) |
| `modern_mtl4_tile_bytes` | the same through the tile argument table | PASS expected | FAIL (named) |
| `modern_tile_store_pixels` | 64x64: the tile function stores every pixel to a device buffer and rewrites colour | PASS expected | FAIL (named) |
| `modern_tile_store_partial` | the same on 64x48 | PASS on G15S with TQ and DISPATCH v2, on G16G and G17P with TQ3 | FAIL (named) |
| `modern_tile_reduce_tgmem` | per-tile max in threadgroup memory | PASS on G15S as a kernel between two passes (`TC`), on G16G and G17P with TQ3 and `TC` | FAIL (named) |
| `modern_tile_imageblock_explicit` | explicit imageblock written by fragments, read by the tile function | PASS on G15S with the private uint attachment, on G16G and G17P with TQ3 | FAIL (named) |

On g17s (M5 Pro) all of them passed, in the row of 22 December.

`modern_tile_average` and `modern_tile_imageblock_sum` (`modern_render.py`) use 16x16 tiles and threadgroup
memory. Their streams include the allocation, binds and dispatch. With `TC` their functions run as
kernels between two passes; without it the worker refuses the tile pipeline before the encoder
starts. `modern_imageblock_fragment` requests 16x16 tiles
and eight bytes per sample with no tile dispatch.

## Partial tile barrier control

Build the optional family `--family tile_barrier` separately. The 64×48 pass uses
four 32×32 tiles. Each thread writes its coordinates to device memory, waits at
one device-memory threadgroup barrier and copies the opposite lane's word into
a second plane. Visible rows 32–47 consume padded rows 63–48. The first plane
tests coverage independently of the exchange. Each plane checks 4,096 words
and 5,120 untouched guards. A third check covers the visible green attachment.
This test uses no local threadgroup memory. The default suite stays at 633.

## The index of a thread

What a tile function reads for each value (compiler output, applegpu-nt 27.3, the same on all four chips), and what
it gets from a fragment's launch:

| Metal attribute | Special register | As a fragment |
|---|---|---|
| `thread_position_in_threadgroup` | 9, 10 | supplied: right in all 4096 threads of a 64x64 pass on M3 Pro (`tile_local_cover`, 22 December) |
| `threadgroup_position_in_grid` | 26, 27 | supplied, the same run |
| `thread_position_in_grid` | 23, 24 | supplied: the pixel, as Mesa's `load_pixel_coord` reads it |
| `thread_index_in_simdgroup`, `thread_index_in_quadgroup` | 7 | supplied: 0 to 31 in each SIMD group, the same run |
| `simd_is_first()`, `simd_broadcast_first()` | 34 | supplied, as to any fragment |
| `simdgroup_index_in_threadgroup` | 6 | **0 in every thread**, the same run |
| `thread_index_in_threadgroup` = 6 * 32 + 7, `quadgroup_index_in_threadgroup` = 6 * 8 + 7 / 4 | 6 and 7 | repeats in every SIMD group |
| `threads_per_threadgroup`, `threads_per_grid`, `simdgroups_per_threadgroup`, `quadgroups_per_threadgroup` and the `dispatch_` forms | 17, 18 | not known: refused by name |

Metal sets no order for the index: "For a tile function, the thread index is not a linear mapping from the lx and ly
values. Each thread in a tile function is guaranteed to get a unique index in the range [0, Sx * Sy)" (Metal Shading
Language Specification 4.1, 5.2.3.6). So `tile.position_index()` makes the SIMD group and the lane from the position,
for a program that reads the SIMD group: 18 instructions before the program, and a copy in place of each read. The
index has one bit per position bit, ordered so that a 16x16, 32x16 or 32x32 tile uses exactly 0 to its size - 1.
`test_tile_index.py` follows the code for every thread of each size. Every other program is unchanged.

The lane made this way need not be the one the thread runs in. A program that reads the SIMD group and also uses a
SIMD or quad operation is refused by name.

## Barriers and threadgroup memory: the trial on G15S and G17S

Off by default. A driver built with `ISIM_TILE_LOCAL_TEST` 1 or 2 names `TG1` or `TG2` and takes DISPATCH version
4 (`ISR2.md`). Everything above still holds for every other driver. **It does not work, on either chip:** the barrier
of such a launch holds one SIMD group. A driver that also names `TC` runs these functions as kernels (`tile_air.py`).

The SIMD groups of a tile cannot wait for each other in software either. On M5 Pro (`tile_arrive_*`, 22 December) all 32
met in every run until the GPU was busy; then 238 of 163,840 waits gave up, and in all 24 tiles concerned the last group
came only when others had left: it was not resident, not slow.

What each part rests on:

| Part | Source |
|---|---|
| Threadgroup memory and the imageblock are addressed apart: `sttg`/`ldtg` take a byte address from the uniform of driver constant 43, `lstcol`/`lldcol` a pixel and a byte in its sample | compiler output of the three cases and the `tile_local` probes |
| The uniform is the argument's byte offset in the pass's memory, and offset + length stay inside `threadgroupMemoryLength` | Metal's API (`setThreadgroupMemoryLength:offset:atIndex:`); all three cases use 0 |
| The fragment program's SPECLM carries threadgroup bytes as a compute program's does, in steps of 64 and at least 256 | Mesa's compute path (`hk_cmd_dispatch.c`). On M5 Pro compute kernels with both memories pass (`modern_cs_imageblock_ib_tg_*`, 22 December); that a fragment launch honours it is for the probes to show |
| A tile's memory is divided between the two | Metal Shading Language Specification 4.1 (tile functions); Metal Feature Set Tables, note 6 |
| On G15S the render command asks for the sum of both, as bytes per sample. The kernel turns bytes per sample times the tile's pixels into 2048-byte blocks and does nothing else with them on G15S, so every program keeps its imageblock stride and the UAPI is unchanged | drm/aurora `ClassicGeometry::new`; that the hardware then keeps the two apart is for `tile_local_fill` to show |
| On G17S the render's fragment programs name both, `threadgroup_bytes` and `imageblock_bytes`, which the UAPI has and the kernel plans apart. The command keeps its bytes per sample | drm/aurora `drm_asahi_render_program`, `TileStorage` and `RenderDemand::include_fragment` |
| The triangle runs every thread of whole tiles, the strip of partial ones too | `tile_edges` on M3 Pro, 17 December: 64x64 passed with both, 64x48 lost 115 stores with the triangle and none with the strip; no barrier in it. On M5 Pro the strip passed 47x49, 64x48 and 64x64 (22 December); its triangle has not been measured |
| Of the pixels past the pass's edge tile memory holds the clear value from the start of the pass to its end, or zero where the pass loads the attachment (measured with textures that end at the pass's edge). No draw reaches them, and what a tile function's threads write there is dropped: a later dispatch still reads the clear value | `tile_edges_values`; first measured on M5 Pro, 22 December, 1,793 pixels of a 47x49 pass, BGRA8Unorm |
| An M3 Pro (G15S) differs in one point: what a tile function that runs as a draw writes past the pass's edge stays readable there for the next such function until the pass ends. One that runs as a kernel (tile_air.py) neither leaves nor sees such a value. Every pixel inside the pass is the same. An app sees it only if a tile function writes past the edge and a later one in the same pass reads it back there. What macOS does on an M3 is not measured | `tile_edges_values`: `written` and `opposite` differ in those 1,793 pixels, the same bytes in two runs, 22 December |
| A barrier holds all threads of the tile when they come from one triangle, or from two that share a diagonal | **false**: it holds one SIMD group, 32 threads. `tile_local_barrier` with the triangle on M5 Pro and M3 Pro, 22 December: every wrong word lies in a whole 8x4 block |

`GPU_METADATA` root field 18 comes with a threadgroup argument. Fields 32 and 33 do not: they describe the code (32
bit 0 above about 256 bytes, 32 bit 1 and 33 with a loop) and appear on tile functions without threadgroup memory.

`rendezvous.py` refuses a function unless every thread reaches every barrier: no barrier under a condition,
and a loop around one only with a trip count that is the same for all threads. The driver refuses a second dispatch with
threadgroup memory in one pass, an argument outside the pass's memory, a tile over 32 KiB, and partial tiles under
`TG1`. G17S compiles to the same structure under agx3c's names and barrier encodings (Mesa's
`agx3_pack_scoped_barrier()`); every other chip stays refused.

`--family tile_local` builds the probes, in the order to run them (`suite/cases/tile_local.py`).
