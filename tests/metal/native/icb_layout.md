# Indirect command buffers on the native AGX path, and Apple's GPU-encoded ICB layout (g15s / g17s)

## Status in mtlvk (linux/mtlvk/src/conn/icb.rs)

* **CPU-encoded ICBs are implemented**, render and compute, in both the native and the plain build. The shim
  (host/metalhostd/vkmtl.m, "Indirect command buffers" section) batches `MTLIndirectRenderCommand` /
  `MTLIndirectComputeCommand` calls into `VKMTL_ICB_ENCODE`. mtlvk keeps each command and, at
  `executeCommandsInBuffer:withRange:`, replays it through the encoder's own command handlers. The replay
  honours the descriptor's inheritance and then restores the encoder state the commands changed.
  Apple-compiled pipelines therefore run their ordinary (direct-draw, direct-dispatch) native binaries.
* **Why the non-ICB compile is right:** `supportIndirectCommandBuffers` is not on the wire (RPS_NEW / CPS_NEW), so
  pipelines are compiled without it. Apple's `applegpu-nt` (g15s and g17s, render VS_POS/FS_CONST and a
  compute kernel) produces byte-identical stage code and GPU_METADATA / GPU_LD_MD / GPU_ARCH_LD_MD /
  GPU_METADATA_2 sections with the flag on or off. The only difference is 16 bytes per stage in the outer
  container's load commands.
* **GPU-encoded ICBs run on the native build** (linux/mtlvk/src/conn/icbgpu.rs, section 7), for kernels using
  the calls listed there. mtlvk chooses H and the pipeline objects, Apple's kernel writes the commands, and an
  execution reads them back and replays them as above. The CPU encodes into the same buffers, before their
  gpuResourceID is taken or after (section 7).
* **Refused, loudly:**
  * GPU encoding on the plain build, in a vertex or fragment function, or with a call section 7 does not read
    back (indexed draws, render `reset()`, per-command render state, and others). Such a pipeline is refused at
    RPS_NEW / CPS_NEW, so the native build exits.
  * `executeCommandsInBuffer:indirectBuffer:`.
  * Patch, mesh and ray-tracing command types.
  * `supportDynamicAttributeStride` and stride variants of `setVertexBuffer` / `setKernelBuffer`.
  * Colour-attachment mapping and `setImageblockWidth`.
  * ICBs mixing render and compute types.

  A refused descriptor fails `newIndirectCommandBufferWithDescriptor` (nil). A refused encoding call fails every
  command buffer that executes the ICB.
* Section 6 is the earlier verdict, from before the header values were known to be the driver's choice.

The rest of this file is the static RE of Apple's compiler output that the verdict rests on.


Static RE only: Apple `applegpu-nt` (`metal-27B47`, run through x86sim on x86_64), targets
`applegpu_g15s` (agx3b ISA) and `applegpu_g17s` (agx3c ISA), `-platform_version macos 27.3 27.3`.
No hardware was run. Instructions were decoded exactly (round-trip) with mesa
`agx3_compose/<arch>_tables.txt` through `relocate.isa()`. Operand meaning comes from mesa
`agx3_mem_core.c` (lddev/stdev) and `agx3_iadd_core.h` (iadd). Everything below is read from
those decodes. Header field *names* are my inference from how the code uses them.

Reproduce: the RE scripts are not in the tree. They were:
* `v/gen.py` writes one-call variant kernels (`v/*.metal`).
* `tools/build.sh <file> K` compiles them for both chips and extracts text, constant program and metadata
  into `out/`.
* `tools/dis.py` gives the exact decode and `tools/pp.py` a memory-op view.
* `tools/st.sh <variant> [chip]` gives a rough symbolic trace (agx3b only; isel/fsel opaque; loops shown
  once).
* `tools/cmp.py` gives a g15s vs g17s shape diff.

`out/` is not kept. Rebuild it from `v/` in about 2 minutes.

Notation: `H` is the ICB header pointer (see section 2). `[x]` is the 32-bit word at `H + x`.
Halves are AGX half-register indices (`rh0x14` = r10, `uh0x8` = u4).

## 1. Compiler acceptance and metadata

* `applegpu-nt` accepts every kernel tried, on both chips, with no diagnostics: `render_command`
  (set_vertex_buffer, set_fragment_buffer, draw_primitives, draw_indexed_primitives,
  set_render_pipeline_state, reset) and `compute_command` (set_kernel_buffer,
  concurrent_dispatch_threadgroups/threads, set_threadgroup_memory_length, set_barrier,
  clear_barrier, set_compute_pipeline_state, reset). This includes the original `k.metal` and
  `kc.metal`.
* An ICB kernel is an ordinary compute pipeline. GPU_METADATA shows one difference from a plain
  kernel: a pointer-table entry for **driver slot 49** (`pointers: {slot: 49, start_halfs: 0,
  flags: 0}`), placed before the user's buffer slots (slot 0 at half 4). The constant program reads
  it (decoded `rld f18=0x8/0xa`, while slot 0 is `rld f18=0xc/0xe`). There are no driver-constant
  (kind 10) entries and no texture or sampler masks. I saw no other ICB flag in the
  `bindings.decode()` view. The GPU_LD_MD and GPU_ARCH_LD_MD tables were not diffed field by
  field.
* `render_command c(a.cmds, 0);` with no call (`r_nothing`) compiles to an empty kernel
  (`end` only, no slot 49). Slot 49 appears only once the code touches the ICB.
* g15s and g17s show the same metadata shape (slot 49 at half 0, arg buffer at half 4). Only the
  literal uniform block differs (g17s carries more constants).

## 2. How the `command_buffer` value is resolved (both chips, from the constant program)

```
id  = *(u64*)(argbuf + offsetof(Args, cmds))     // 64-bit resource ID, not a pointer
T   = *(u64*)(slot49 + 0)                         // driver table base
H   = *(u64*)(T + id*8)                           // ICB header (driver object)
```
* Evidence: `r_draw0` constant program: `lddev [slot0]`, `lddev [slot49]`, `sll x,3` + 64-bit
  add, then `lddev [sum]`, which gives H. H is then dereferenced at `+0x48`, `+0xcc` and `+0x10c`
  and copied into uniforms.
* Moving `cmds` to argbuf offset 0x10 (`r_swap`) moves only the argbuf load (`+0x10`). The slot-49
  load stays at `+0`.
* `render_pipeline_state` / `compute_pipeline_state` resolve the same way:
  `P = *(*(slot49 + 8) + pso_id*8)`, with `pso_id` at argbuf+8. Not disambiguated: whether slot-49
  `+8` is "PSO table" by kind or follows the argbuf offset. Both tests had the PSO at argbuf+8.
* The kernel never computes a record address from compile-time constants. Every per-command
  array is located through **(offset, stride) u32 pairs in H**:
  `elem(n) = H + [off] + n*[off+4]`.
  - Index 0: plain `H + [off]`.
  - Index 1 adds `[off+4]`; index 2 adds `[off+4] << 1`. In `r_draw1` vs `r_draw2` the only change
    is the iadd shift field f54.
  - Index `i`: `imadd [off+4]*i + [off]`.

  **The stride and the record layout are runtime values chosen by the driver and stored in H.**
  The compiler bakes in only the header-field offsets and the within-element byte offsets.
* `[0]` (header word 0) is tested as a flag: `[0] & 8` gates the per-slot stride writes for
  `set_*_buffer`. The draw paths read `[0x48]` and select between H-derived bases through
  `isel`. This looks like an index bound or capacity check. The isel semantics were not decoded,
  so this is unconfirmed.

## 3. Render (`render_command`) header map, g15s (agx3b)

| H field (off, stride at +4) | What the kernel writes there (command n) |
|---|---|
| `0xa4` | **vertex buffer address table**: `set_vertex_buffer(p, k)` stores u64 `p` at `elem + 8*k` (k=0 → +0, 1 → +8, 5 → +0x28) |
| `0x144` | vertex per-slot u32 at `elem + 4*k` = `0xffffffff`, written only if `[0] & 8` (attribute-stride slot; ~0 = "no stride" default) |
| `0x94` | **fragment buffer address table**: `set_fragment_buffer(p, k)` stores u64 at `elem + 8*k`. No stride word |
| `0x10c` | draw sysval block: `{vertex_start or base_vertex, 0, base_instance, 0}` (4 x u32). Non-indexed: `{0x111,0,0x44,0}`; indexed: `{0x55 (base_vertex),0,0x44,0}` |
| `0xcc` | per-draw block: `+0x8` = 4 x u32 holding a pointer to this command's `0x10c` element plus derived values; `+0x18` = `{base_instance, 0}` |
| `0x7c` | **VDM control-stream chunk** for the command. `[0x6c]`, `[0x70]`, `[0x74]`, `[0x78]` are byte offsets of sub-sections inside the chunk (see below) |
| `0x84` | per-command state block: `{0x100000, x, y, 0x48}` at `+0`, `{0,0}` at `+0x14`, read-modify-write bitfield at `+0x24`; PSO copy target (`+0..+0x18`, `+0x1c..+0x54`) |
| `0x9c`, `0xac`, `0xbc`, `0x8c` | byte arrays filled from PSO bytes `P+0x0..0x27` by `set_render_pipeline_state` (state words; `0x9c` also gets 16-byte copies from `P+0xa8..0xd8`) |
| `0xec`, `0xf4`, `0xfc`, `0x104` | u64 x 3 each, copied from PSO `P+0x118..0x178` by `set_render_pipeline_state` (look like per-stage program/resource pointers) |
| `0x15c` | u64 = the PSO pointer `P` itself (`set_render_pipeline_state`); `reset` zeroes it |
| `0x16c`, `0x170`, `0x174`, `0x14c`, `0xdc`, `0x114` | further PSO-derived words (`set_render_pipeline_state`) |

VDM chunk contents written by `draw_primitives(type, start=0x111, count=0x2222, inst=0x33, baseinst=0x44)`:
* At `chunk + [0x74]`: **Index List** `0x61c40600`, then `count`, `instances`, `start`
  (`0x2222, 0x33, 0x111`). Per mesa `cmdbuf.xml`: block type 3; count, instance and start
  present; primitive in bits 8..15.
  - Primitive values: point `0x61c40000`, line_strip `0x61c40300`, triangle `0x61c40600`,
    triangle_strip `0x61c40900`. Primitive codes are 0, 3, 6 and 9, matching the AGX
    `Primitive` enum.
* At `chunk + [0x70]`: **VDM State Update** `0x40000040` (bit 6 set; unnamed in cmdbuf.xml) plus
  2 words of address-derived bits.
* At `chunk + [0x6c]`: 4 words, values derived from the `0x84` element address.
* Two loops fill the gaps between sections with **`0x20000000`** (VDM Barrier, no flags). This is
  NOP padding up to `[0x70]`/`[0x78]`, so every command keeps a fixed-size chunk.
* `draw_indexed_primitives`:
  - Adds VDM State Update `0x40000001` (restart index present) with restart value `0xffff` (u16)
    or `0xffffffff` (u32).
  - Index List header `0x61f20600` (u16) or `0x61f40600` (u32): index buffer present, buffer size
    present, index size 1 or 2. Followed by count `0x2222`, instances `0x33`, base vertex `0x55`,
    buffer-size word `0x0ffffffe`, and the index-buffer address word.
* `reset()`:
  - Zeroes element 0 of `0x15c`, `0x94`, `0xa4`, `0xc4`, `0xb4`, `0x144`, `0xf4`, `0xfc`, `0xec`,
    `0x104` and `0x16c`.
  - Writes `0x20000000` at `chunk + 0`.
  - Loops over `[0x48]`, `[0x148]` and `[0x170]`. These look like slot counts, and reset clears
    every buffer slot.

## 4. Compute (`compute_command`) header map, g15s and g17s identical

| H field (off, stride at +4) | What the kernel writes |
|---|---|
| `0x20` | **kernel buffer address table**: `set_kernel_buffer(p,k)` → u64 at `elem + 8*k` |
| `0x60` | per-slot u32 `0xffffffff` at `elem + 4*k`, gated by `[0] & 8` |
| `0x18` | **CDM chunk**. `+0x0` = barrier word: `set_barrier` writes `0x6000217c` on g15s and `0x60001160` on g17s (CDM Barrier, type 3); `clear_barrier` writes `0x60000000`. `+0x14..+0x28` = grid size in **threads** x/y/z, then threadgroup size x/y/z (CDM Global/Local size) |
| `0x50` | dispatch sysvals: `{tg_count.xyz, tptg.xyz}` at `+0..+0x14`. dispatch_threads stores `{threads.xyz, 1,1,1}` |
| `0x58` | one byte, read-modify-write by each dispatch (a "dispatch valid / mode" flag) |
| `0x40` | `set_threadgroup_memory_length(len, k)` → u32 `len` at `elem + 4*k`. It then recomputes the launch's local-memory config: copies 0x88 bytes from a PSO-derived block into `[0x28]+0x88..0x110` and packs u16 fields into `[0x38]` (long code; it differs between g15s and g17s) |
| `0x28`, `0x30`, `0x38`, `0x44`, `0x48`, `0x64` | PSO-derived launch state (`set_compute_pipeline_state`), cleared by `reset` |
| `0x28` | `+0x30..+0x48` = the stage-in region: `set_stage_in_region(origin, size)` writes the origin's x/y/z and the size's, one u32 each. `reset` zeroes those 24 bytes; no barrier, buffer, pipeline or dispatch call writes them (g15s, g16g, g17p and g17s) |

* `concurrent_dispatch_threadgroups(uint3(0x11,0x22,0x33), uint3(4,5,6))` stores
  `{0x44, 0xaa, 0x132, 4}` at `chunk+0x14` and `{5, 6}` at `chunk+0x24`. The hardware is given
  thread counts (tg x tptg), not threadgroup counts.
* `reset()`:
  - Zeroes the `0x20`, `0x60`, `0x30` and `0x40` tables.
  - Zeroes the `0x50` sysvals, the grid/local words in the CDM chunk and `[0x48]`.
  - Writes `0x60000000` (CDM barrier, no flags) to chunk word 0.

## 5. g15s vs g17s

* Identical on both chips (`tools/cmp.py`: the same memory-op shapes, offsets and constants):
  - all `set_vertex/fragment/kernel_buffer` variants (constant and dynamic index);
  - `concurrent_dispatch_*`, `clear_barrier`, compute `reset` and render `reset`;
  - argument resolution through slot 49.
* Different:
  - **CDM barrier word**: `0x6000217c` (g15s) vs `0x60001160` (g17s).
  - **Index List header**: g17s sets bit 27 ("Unk 2 present"), e.g. `0x69c40600` vs `0x61c40600`.
    One extra word follows (`0x7` in `r_draw0`).
  - **Trailing state block**: g15s `{0x100000, x, y, 0x48}`, g17s `{0x400000, x, y, 0x62}`, plus
    a 3-word zero store.
  - **Extra g17s header fields**: g17s draws read H `+0x134`, `+0x13c` and `+0x140`, which g15s
    never reads.
  - `set_threadgroup_memory_length` and `set_compute_pipeline_state` local-memory packing: g15s
    uses u16 RMW with constants 6/7/9; g17s uses `0x1ffff8`, `0xfcf8f0ff` and `0x10000`.
  - `set_render_pipeline_state`: g17s copies extra words (offsets 0xc..0x28 within an element).
* Strides and offsets live in H on both chips, so no compile-time stride exists to compare. The
  kernel reads H before every store. This is the header-read the task asked about: element bases
  and strides at `[0x18]...[0x174]`, a flag word `[0]`, and a count or bound at `[0x48]`.

## 6. Verdict

**Fully established (static, both chips):**
* The compiler accepts ICB-encoding kernels and adds driver pointer slot 49 (a table of
  per-resource-kind tables). `command_buffer` and `*_pipeline_state` in an argument buffer are
  64-bit IDs resolved as `*(table + id*8)`.
* The kernel writes hardware command words directly:
  - VDM for render (Index List / VDM State Update / Barrier-as-NOP);
  - CDM for compute (Barrier word, global and local size).
  It also writes driver side tables: buffer address tables, attribute-stride tables, draw and
  dispatch sysval blocks, and PSO state copies.
* Every per-command location is `H + off + n*stride`, with `(off, stride)` u32 pairs in the
  header. The within-element byte offsets for each API call are in the tables above, e.g.
  `set_vertex_buffer(k)` → `[0xa4]+8k`, `set_fragment_buffer(k)` → `[0x94]+8k`,
  `set_kernel_buffer(k)` → `[0x20]+8k`, tgmem length → `[0x40]+4k`, grid/local → CDM chunk
  `+0x14/+0x24`.
* VDM/CDM constant words and primitive encodings for g15s and g17s, and the specific places where
  the two chips differ.

**Not established:**
* The header H itself: how the driver fills `(off, stride)`, the chunk size and the sub-section
  offsets `[0x6c..0x78]`; the meaning of `[0]` bits other than bit 3; and whether `[0x48]` is a
  count or a bound. All of this is decided at `newIndirectCommandBufferWithDescriptor` time and
  needs a trace of Apple's driver (macOS userspace, or a GPU memory dump on hardware).
* How the driver executes the records (`executeCommandsInBuffer:withRange:`): whether it links
  per-command VDM/CDM chunks with Stream Link, how it consumes the side tables (sysval blocks, the
  `0x84` state block, the PSO copies) and the semantics of `0x40000040` bit 6, `0x100000`/`0x48`
  (g15s) and `0x400000`/`0x62` (g17s). This needs hardware command-stream traces.
* The isel/fsel field semantics, so the exact bounds-check and select logic is approximate. The
  agx3c (g17s) symbolic trace is incomplete because `tools/trace.py` does not model
  `iadd32`/`iadd64`.
* The PSO blob layout (render PSO bytes 0..0x180, compute local-memory packing) is copied, not
  interpreted.
* Untested API calls: draw_patches, mesh/object, set_*_buffer with an explicit stride, set_cull_mode
  and other per-command render state, set_imageblock_size, set_object/mesh
  buffers, and `copy_command`/`set_*` on `compute_command` beyond those listed.

**To implement it:**
1. Trace Apple's driver building an ICB (descriptor → H layout) for a few descriptor shapes,
   including maxBufferBindCount and inheritance flags. This fixes the header values.
2. Capture the command stream Apple submits for `executeCommandsInBuffer`, to see how chunks are
   linked and how the side tables become uniforms and sysvals.
3. Our compiler must then emit equivalent code. Because Apple resolves everything through H, a
   Borealis implementation can choose its own H layout, as long as its compiler and driver agree.
   Bit-compatibility with Apple is needed only if we run Apple-compiled binaries.

## 7. GPU-encoded ICBs in mtlvk (icbgpu.rs)

**The driver owns H.** The kernel reads only H's (offset, stride) pairs and a few scalars, and the pipeline
object P. Their values are the driver's: Apple's compiler fixes only which header word holds which field and the
byte offsets inside an element. mtlvk therefore needs no bit-compatibility with Apple's driver. It needs only a
layout in which every field Apple's kernel writes has room and no two fields overlap.

**Wiring:**
* Driver slot 49 (section 2) is a process-wide table T. `T[0]` is the base of the ICB table and `T[8]` the base of
  the pipeline table, each indexed by resource ID times 8.
* compute.py maps pointer source 49 to a free Metal buffer slot. Its reply gets a third part, `"ICBT" + slot`.
  metal2vulkan binds that slot to T (`set_icb_table`), so Borealis needs no change.
* A kernel that sets a pipeline state beside other calls in one straight run reads T's head without a pointer: a uniform
  range (kind 5) from source 49, 8 bytes at byte offset 8, puts `T[8]` in uniforms. compute.py maps that source to the same
  slot, with bounds; the runtime answers them as 16 bytes, the two bases.
* The wire has two requests:
  * `ICB_GPU` (26) `{u64 icb}`: mtlvk allocates H and the per-field arrays in one shared buffer and replies with
    the gpuResourceID.
  * `PSO_RID` (27) `{u64 pipeline, u32 kind, u32 pad}`: mtlvk allocates P, a zeroed 0x200-byte block, and replies
    with the pipeline's resource ID. P's address names the pipeline, because `set_*_pipeline_state` copies that
    address into the command (compute `[0x48]`, render `[0x15c]`).
* The resource IDs are what an argument buffer holds.

**H layout used:**
* Every field has its own array: `count` elements of the field's element size, after a 0x200-byte header.
* Compute element sizes:
  * `0x18` chunk 0x40
  * `0x20` 0x100
  * `0x28` 0x140
  * `0x30` 0x20
  * `0x38` 0x40
  * `0x40` 0x100
  * `0x48` 0x10
  * `0x50` 0x20
  * `0x58` 0x10
  * `0x60` 0x80
  * Scalar `[0x10]` = 0x20, the byte offset of the PSO bytes in the `0x38` element.
* Render:
  * `0x7c` chunk 0x80. Its sections are `[0x68]`=0x50, `[0x6c]`=0, `[0x70]`=0x10 (padding loop 1 runs
    `[0x70]..[0x74]`), `[0x74]`=0x20 (the Index List) and `[0x78]`=0x40.
  * `0x10c` 0x20, `0x15c` 0x10.
  * Every other pair from section 3 has 0x40 to 0x100 bytes. That includes `0x134` / `0x13c`, which only g17s
    reads.
  * `[0]` = `[0x48]` = 0, so no flag paths are taken.

**Execution:**
1. Before an encoder that executes a GPU-encoded ICB, and before a blit that resets or copies one, mtlvk commits
   the command buffer so far and waits for it. That is one CPU round trip per such encoder.
2. The execution then decodes commands `range` from memory into the CPU path's `Cmd` (`MTLVK_LOG=1` prints
   each one):
   * The pipeline comes from the P address. Buffers come from the address tables `0x20`, `0xa4` (vertex) and
     `0x94` (fragment), as buffer + offset. Threadgroup memory lengths come from `0x40`.
   * Barrier: chunk word 0 is neither 0 nor `0x60000000`.
   * Dispatch: grid and local size come from chunk `+0x14` / `+0x20`. `dispatch_threads` and
     `dispatch_threadgroups` are told apart by the `0x50` sysvals (`{threads, 1,1,1}` or `{groups, tptg}`, with
     grid = groups x tptg). This is checked, and a mismatch is refused.
   * Draw: the Index List at chunk `+0x20` must be type 3 with count, instances and start present (bits 22-24)
     and no index buffer, size, unk 1 or indirect words (bits 20, 21, 25, 26). Its words follow in bit order.
     The primitive is in bits 8-15 (AGX 0/1/3/6/9 map to Metal point/line/line strip/triangle/triangle strip).
     The base instance is `0x10c` `+8`. A zero word or a VDM Barrier (`0x20000000`) is an empty command.
3. Each decoded command is replayed through the encoder handlers like a CPU-encoded one.

**Encoding on both sides (native build):**
* A CPU encoding call on a GPU-encoded ICB writes the words above into the same memory (`put`): the P address, the
  buffer address, the threadgroup memory length, the barrier word, the dispatch's sizes and sysvals, the Index List.
  Taking the gpuResourceID of an ICB with CPU commands writes those there. The last writer of each field wins, so a
  command may have its pipeline state from the CPU and its draw from a kernel.
* A stage-in region is in the memory too, where section 4 has it: a kernel's barrier calls leave the CPU's, its `reset`
  drops it, and its `set_stage_in_region` replaces it. A command that has none runs with none: neither the encoder's nor
  the command's before it (each command has its own words; `icb_region` on M3 Pro,
  A18 Pro and M5 Pro, 23 December 2026).
* What none of the allowed kernel calls writes stays beside the memory: per-command render state, a draw's `setBarrier`
  and an indexed draw. The last has the word `0x43505544` where the Index List begins, which a kernel's `draw_primitives`
  overwrites.
* A blit copy between a CPU-encoded and a GPU-encoded ICB converts the commands.
* The plain build refuses both sides on one ICB.

**Allowed calls (everything else is refused at pipeline creation):**
* `draw_primitives`, `set_vertex_buffer`, `set_fragment_buffer` and `set_pipeline_state` on `render_command`.
* `set_kernel_buffer`, `concurrent_dispatch_threadgroups`, `concurrent_dispatch_threads`, `set_pipeline_state`,
  `set_barrier`, `clear_barrier`, `reset`, `set_threadgroup_memory_length` and `set_stage_in_region` on
  `compute_command`.
* Indexed draws are refused because the order of their 7 words is not confirmed offline. Render `reset()` is
  refused because it leaves the old Index List in place.

**Not handled:**
* CPU encoding into a GPU-encoded ICB, and copies between a GPU-encoded and a CPU-encoded one.
* More than 65536 commands per GPU-encoded ICB.
* A kernel that encodes and an execution in the same encoder. The flush is at the encoder's start.
* The shim side (`gpuResourceID`, argument-encoder `setIndirectCommandBuffer:`) is not wired. The suite drives
  ICB_GPU / PSO_RID directly.

**Evidence:**
* suite3d `modern_icb_compute_gpu`, `modern_icb_render_gpu` and `modern_icb_compute_gpu_threads` compile on
  g15s, g16g, g17p and g17s. All encoding kernels use pointer source 49.
* Hardware: kit icbgpu-1 on g17p (A18 Pro), 2026-12-16 10:00Z. Native 10/10 with exact results, including both
  GPU-encoded cases, and no GPU faults.
* Hardware: integration kit int-2 (isim 524d8fe8, which contains this work at e92be79a; m2v 56c841e6; mesa
  7d7df36d), 10:24-10:27Z. Both GPU-encoded cases pass natively on g15s, g16g, g17p and g17s.
  * On g17s the Index List is `69c40600 count instances start 00000007`: bit 27 is set and there is one extra
    word after start. The decoder ignores bit 27 and its word, and the result is exact.
  * On the other chips the Index List is `61c40600 count instances start`.
  The words read back on hardware match the static RE:
  * Render, with this layout (`[0x48]` = 0):
    * chunk `+0x20` holds `61c40600 count instances start`, then VDM Barrier padding `20000000` from `+0x30` up
      to `[0x78]`.
    * The `[0x6c]` and `[0x70]` sections stay zero.
    * The `0x10c` sysvals are `{start, 0, base_instance, 0}`.
    * A command that is never encoded, after a blit reset, is all zero.
  * Compute: `concurrent_dispatch_threadgroups(1, i+1)` leaves chunk word 0 zero (no barrier) and the launch
    header `+4..+0x10` zero. The grid at `+0x14` is `{i+1, 1, 1}` and the local size at `+0x20` is `{i+1, 1, 1}`.
    The `0x50` sysvals are `{1,1,1, i+1,1,1}`.
