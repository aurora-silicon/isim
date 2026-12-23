# Apple-compiled shaders through Borealis

The `native-agx` feature builds a separate **native-only** `mtlvk`. A refused render
or compute pipeline returns an error to its caller. If an encoder would
skip a draw or the runtime rejects a draw, the command buffer fails.
Neither path substitutes a cached translation. The simulator can continue
serving other command buffers.
The regular build refuses `ISIM_AGX_*` settings.

The iOS 27.3 (24C64) Home boot-and-drag capture has 53 render pipelines and
one compute pipeline. All 54 compiled offline for G15S, G16G, G17P and G17S.
The four native builds created all 53 captured graphics pipelines plus two
live-compiled variants without translation. Both directions of SiriBlur
passed pixel checks on each GPU.
Creation tests do not establish correct pixels for every draw. Later boots
requested more QuartzCore variants. Use the compiler worker below for
descriptors absent from the initial capture.

| Native wire test | What the pixel check exercises |
| --- | --- |
| SiriBlur | Two impulse images, 64×64 grid via dispatchThreadgroups and 63×63 dispatchThreads grid, one-pixel guard |
| QuartzCore `VfxU10/TimgXc_Isrc` | Two indexed draws, a texture-only rebind, transparent pixels and a scissor border |
| Home `Vfx/Xc` | Indexed vertices, half color and a separately rebound transform |
| RenderBox `plane__vertex/fca16feba4` | BGRA8, masked RG16Float and Stencil8 |
| RenderBox `plane__vertex/fca15dheba4` | RGBA16Float, masked RG16Float and Stencil8 |
| QuartzCore `read_surf_vert/attachment_clear_frag_lpf` | RGBA8 scissored clear, separate from the Home capture |

The native loader checks both library digests, function names and the
complete descriptor. Borealis checks the pair of GPU programs and their
device family. It bounds the indexed Vfx fetch and loads its matrix from
the bound GPU buffer at draw time. The plane vertex shader uses Apple's
constant program. The two stages read separate Metal buffer slots, even
when they share an allocation. The BGRA8 shader needs a relocated tile
store because Borealis orders the two attachments by alignment. The driver
checks the actual layout before each launch. Both plane tests verify the
masked target still contains its original clear color.

## Build

[Native AGX](../../../docs/NATIVE.md#native-agx) in docs/NATIVE.md has the steps for the driver, mtlvk and the compiler.
The commands below use `src` for the absolute path of this directory.

## Compile a local capture

Set `MTLVK_CAPTURE_PIPELINES` to a fresh, private, absolute directory when
collecting the inputs. Each pipeline gets a hex ID, one library per stage,
a text descriptor and, for graphics, a state file. Capture happens before
pipeline creation. A native-only run can only collect through its first
refusal. Use an existing complete capture for the workload. Check for any
capture errors in the log. Keep inputs and generated binaries local.

On the x86_64 Linux build host use the launcher with Darling and the
optional Metal tools. Choose `g15g` for M3, `g15s` for M3 Pro and Max,
`g16g` for M4, `g17p` for A18 Pro, `g17g` for M5 or `g17s` for M5 Pro and Max.
What is made for `g15g` and `g17g` was compiled and imported on a PC only,
never run on an M3 or an M5.
`RT` points to the simulator runtime root.

```sh
x86sim dev setup metal --native
chip=g15s
ca="$RT/System/Library/Frameworks/QuartzCore.framework/default.metallib"
python3 "$src/sidecar.py" "$chip" "$ca" "$src/readclear.mtlp-json" readclear
python3 "$src/batch.py" "$chip" capture compiled --runtime
```

The legacy standalone export exits nonzero if even one captured pipeline cannot
be exported. For this capture it retains the three test pairs and lists
51 unavailable IDs in `compiled/report.json`. Without `--runtime` the
command only compiles and inspects. Use a new output path for each run.

The report records library digests, entry sizes, constant-program inputs,
uniform ranges, texture and sampler masks. Buffer offsets are bytes.
Uniform positions and lengths count 16-bit halves. The per-stage `.text`
preserves callable code at its original offsets. In particular, `Xgc` has
a helper between the constant program and main. Concatenating just
`.pre` and `.agx` would lose it. The metadata decoder does not authorize
execution. Run `python3 -B -m unittest discover` in this directory
for synthetic metadata and pixel protocol tests.

Two inputs come from outside this directory, and tests skip by name
without them: the Borealis Mesa tree (`ISIM_MESA`, default `mesa` beside
this checkout) for test_agx3walk and test_agx3_patch, and an
iPhoneSimulator.sdk (`X86SIM_SDK`, default `sdks/` of this or the main
checkout) for test_apicov's static checks and test_profile1_answers. A
skip of either is a test that did not run, not a pass. So is one of
test_failed_dir, which needs a native mtlvk (`MTLVK`) and its Vulkan
driver (`ISIM_AGX_ICD`, `VK_DRIVER_FILES`):

```sh
ISIM_MESA=<mesa tree> X86SIM_SDK=<sdk>/iPhoneSimulator.sdk python3 -B -m unittest discover
```

## Check fragment programs offline

Set `mesa` to the pinned Borealis source tree above. Adding `--mesa` to
`batch.py` uses its ISA tables to check the fragment instructions and
record the loader's complementary PIXREL in the report. This is a static
check of the instruction stream. The runtime still requires an audited
import for the exact pipeline.

```sh
python3 -B "$src/batch.py" "$chip" capture inspected --mesa "$mesa"
```

For the captured `Xgc`, this also writes `<chip>.fragment.body` alongside
the raw code. Borealis copies the main program to the start of its code
block. The tool moves the helper to a 64-byte boundary after main and
retargets all 12 calls. It decodes the result again and checks every
branch destination and each call's scheduling fields. To regenerate just
the body from existing output for pipeline 0x12, use a new output file.

```sh
python3 -B "$src/relocate.py" "$chip" "compiled/12/$chip.fragment.text" xgc.body --mesa "$mesa"
```

Xgc waits on classes 7 and 8 and releases 2, 1 and 12. Its loader releases
`0x2f0`. The shader and driver share a fixed entry offset for the constant
program, a verified stack layout, and separate Metal texture, sampler and
buffer tables. The generator reorders vertex outputs for mixed interpolation
and relocates fragment tile loads and stores for the actual attachment order.

## Tile memory: programmable blending, raster order groups, memoryless, tile shaders

Apple's fragment programs order colour-attachment accesses with pixel
classes: `pixwait`/`pixrel` masks within `0x2ff`. Class `0x200` is the gate
and the final release, bit 0 is coverage/depth and device-memory writes,
bit 1 stays, with bit 0, with a fragment that makes calls (`Xgc`), and colour attachment (or raster order group) `n` uses
the pair `12 << 2n`. Within a pair, a read (`lldcol`) waits for the high
class and a write (`lstcol`) waits for the low one. The fragment's
`__GPU_METADATA_2` root field 1 is the release mask, the classes the loader
releases on the shader's behalf. A read-only `[[color(n)]]` keeps one class
of its pair (`0x2e3`: the shader releases `0x10` after the read and the
loader `0x20`).

- `bindings.loader_mask` turns Apple's release mask into the PIXREL that
  Borealis' loader emits: whole pairs only, so a pair that the shader
  touches at all stays with the shader. `relocate.pixel_protocol` checks
  that loader and shader together release every class once.
  `hk_isim.h` `isim_release_partitions` derives the same loader in the
  driver from the release mask in the dynamic recipe. Classes 0 and 1 stay
  with the fragment together or class 1 goes to the loader
  (`isim_keeps_class_1`); a driver without `PC1` takes both only beside
  colour pair 0 alone.
- A driver that accepts record TILES (`13`) gets Apple's `lldcol`/`lstcol`
  offsets unchanged with Apple's slots in record TARGETS, and moves them to
  the pass's own tilebuffer layout when it links the fragment
  (`hk_isim_tiles.h`): up to eight targets, multisampled too.
  Without it, `tiles.relocate_tiles` moves them in the worker from Apple's
  attachment-order layout to Borealis' alignment-sorted one (two targets,
  any of `FORMATS`, single-sample when the layouts differ).
- Under Borealis, Apple's protocol orders fragments on g15s, g16g, g17p
  and g17s only when the fragment's first colour `pixwait` after the gate is
  on pair 0, and pair 1 never orders. Suite3d tile-2 to tile-4 showed this:
  single-target raster order group 1 raced, and so did every MRT program
  that first read (or blended) attachment 1. In `modern_fbfetch_mrt_cross_only`,
  every `[[color(1)]]` read returned the clear value. The same programs with a
  pair-0 first wait were exact. `tiles.pixel_protocol_rewrite` keeps Apple's
  code and changes only pixel masks:
  - It renames the pairs the fragment owns onto pair 0, then pair 2, in every
    `pixwait`/`pixrel` and in the release mask of the recipe. A fragment
    that owns all three pairs (release mask 0, as in RealityKit's
    PBR fragment, or three raster order groups on three attachments) keeps
    its pairs and is ordered on pair 0 instead (`order_on_pair_zero`): every
    colour `pixwait` waits for both pair-0 classes. That needs a single final
    `pixrel`, each pair-0 class released exactly once with one of them only
    by the final release, no pixel operation or tile access after it and no
    branch back over it; anything else is refused.
  - It makes the first colour `pixwait` also wait for every colour class
    that the fragment waits for later. Earlier fragments release those
    classes without waiting for this one, so this only orders more.
- Imageblock data (tile accesses past the colour attachments, from explicit
  imageblocks in fragments) is refused: Borealis allocates no tile memory
  for it.

What runs and what is refused:

| Feature | Native path |
|---|---|
| `[[color(n)]]` reads (float/half, BGRA8, RGBA16F, MRT, blending on another attachment, MSAA; with differing layouts, MRT past two or MSAA MRT needs record TILES) | imported with Apple's protocol |
| `raster_order_group(n)` on colour attachments | imported, pairs renamed as above (two pairs owned: each on its own pair; all three: every group ordered on pair 0), MSAA MRT as for `[[color(n)]]` reads |
| fragment stores to device buffers, raster order groups on device memory | imported for drivers that accept `FW`: PIXEL flag `ISIM_RECIPE_WRITES_MEMORY` marks the draw as writing memory (Apple brackets the store with class 1 and orders a device-memory group on its colour pair). Tests run where Apple's depth mode puts them: late for ANY, before the stores for UNCHANGED (`ISIM_RECIPE_EARLY_TESTS`). Early tests, or a depth or stencil attachment, need `FD`. A store through an argument buffer, which only the code shows, refuses nothing: one that has early tests in a fragment that owns every pixel class is drawn without the flag by a driver without `OE`, and nothing waits for it (ISR2.md) |
| vertex, mesh and object function stores to device buffers, through a bound buffer or a pointer in an argument buffer, with or without rasterization or a fragment function | an object function's refused by name on G17S (mesh_tess.md); else imported for drivers that accept `VW`: PIXEL flag `ISIM_RECIPE_VERTEX_WRITES_MEMORY` (ISR2.md), found in Apple's metadata, in the function's code (`relocate.device_stores`), and for a mesh or object function in its AIR where the code leaves it open (`air_stores.stores`). Refused by name under a vertex amplification count of 2 or a rasterization rate map: such a draw is replayed (mtlvk's conn/amplify.rs), and would store again. Refused by name without rasterization beside a depth or stencil attachment, for a vertex function's writable pointer: the draw still writes depth there (`recipes.check_unrasterized_writes`). A store through an argument buffer shows no such pointer and is imported: the buffer gets its words, and where the draw writes depth it can leave holes in what is drawn behind it |
| fragment stores with a depth or stencil attachment | imported for drivers that accept `FD`, tested where Apple's depth mode puts them (late for ANY, early for UNCHANGED); refused by the worker, where Apple's metadata names the buffer: UNCHANGED with a depth write, any other depth mode, and for drivers without `OE` early tests in a fragment that owns every pixel class |
| fragment texture writes (incl. raster order groups on textures) | imported for drivers that accept record IMAGES (`32`) and `FW`: textures at an immediate position, through the fragment's dense image table (Apple's slot 50, ISR2.md), at any level and layer. Arrays and 3D textures need accept `IMT`. Refused by the worker by name: writes to a cube or cube array, register- or uniform-indexed writes, vertex texture writes, writes with linked functions, and texture atomics (heap mode, `unsupported fragment writable pointer (slot 48 ...)`) |
| `R32Uint` and other renderable formats | imported through record TARGETS |
| memoryless textures | real transient attachments; load action, `getBytes`/`replaceRegion`, buffer-backed and resolve-destination use, and store actions other than DontCare/MultisampleResolve are refused (mtlvk `conn/tile.rs`) |
| tile render pipelines (`newRenderPipelineStateWithTileDescriptor`, MTL4 `MTL4TileRenderPipelineDescriptor`), `setTile*`, `dispatchThreadsPerTile` | imported for drivers that accept record DISPATCH (`14`): the tile function runs as the fragment program of one triangle at the pass's tile size (`isim_cmd_dispatch_tile`, `tile.md`). One that waits at a barrier or uses threadgroup memory runs as a kernel between two halves of the pass (`tile_air.py`). In a layered pass it runs in every layer. Refused by name: multiview passes, `threadsPerTile` other than the pass's tile, memory-writing tile functions over partial tiles, and a request 45 without its descriptor |
| imageblocks in fragment functions | refused by the worker (tile offset past the colour attachments) |
| imageblocks in compute kernels | refused by the worker (`unsupported compute imageblock`): Apple marks them with `__GPU_METADATA` field 19 and gives the sample bytes in `__GPU_ARCH_LD_MD` field 0, and the kernel addresses the imageblock with `lldcol`/`lstcol` at thread coordinates; Borealis' native compute SPECLM carries only threadgroup memory, and its imageblock geometry record exists for fragments only |

Tile functions run mid-pass as Apple's driver runs them: as the fragment
program of a draw over whole tiles (`tile.md`). What stays refused is tile
threadgroup memory: its size belongs in the render command, and
drm/aurora does not take one, so the
suite's `TS_AVERAGE` and `TS_SUM` kernels are refused by name. applegpu-nt
compiles them; it refuses only shader-declared `threadgroup` variables in
tile functions (`cannot emit pipeline`).

Colour and device-memory groups pass on all four chips, so libsimshim
answers `areRasterOrderGroupsSupported` (and Metal's own
`supportsRasterOrderGroups`) YES on the native profiles
(`host/simshim/compat/simshim_features.h`). Texture groups import as
fragment texture writes (record IMAGES). The translation
profile 10001 answers YES too: metal2vulkan orders memory groups in
Borealis' sample interlock (`SampleInterlockOrderedEXT`) in a pipeline of
one sample, where it orders every fragment of the pixel, and refuses a
multisampled pipeline with such a group by name (`RasterOrderGroups`,
naming `fragmentShaderPixelInterlock`): the sample interlock orders only
fragments that share a covered sample.

## Generate the matching build inputs

Only for the fixed rows, which stand in when no compiler answers; a build with an empty table needs none of this.
Generate both tables **before** building either binary.
Use the same capture, chip and compiler report for both. The generator uses
libblake3 and Python 3. Run the following from private scratch with
`sim` and `mesa` set to the absolute source trees. The IDs here belong
to the original 24C64 capture. Its three original imports use their
separate bounded paths, and 7b is SiriBlur. The other 50 use generated rows.

```sh
mkdir -m 700 kit
python3 -B "$src/recipes.py" "$chip" inspected capture kit --mesa "$mesa" \
    $(cd capture && printf '%s\n' *.state | cut -d. -f1 | grep -vxE 'b|136|176')
cp kit/hk_isim_generated.h "$mesa/src/aurora/vulkan/"
cp kit/recipes.rs "$sim/external/metal2vulkan/crates/metal2vulkan-runtime/src/render/agx/"
cp "inspected/7b/$chip.compute.text" "kit/$chip-7b.compute.text"
cp capture/7b-compute.metallib kit/
python3 -B "$src/render_set.py" capture kit/render.bin
```

Use `MTLVK_TEST_RENDER_SET=$PWD/render.bin ./mtlvk selftest` to create the
full graphics set through the wire handlers. Use
`MTLVK_TEST_SIRI=$PWD/7b-compute.metallib ./mtlvk selftest` for compute
dispatch and readback. The helper `check_home.sh` runs both in a kit with
a local SHA256SUMS manifest. Check the actual pixel reports as well as exit status.
For the separate textured draw test, run
`MTLVK_TEST_IMAGE=$PWD/capture ./mtlvk selftest` with the original
`17-vert.metallib` and `17-frag.metallib` in that directory.

## Compile previously unseen render pairs

The native build can synchronously invoke a trusted Apple compiler worker.
Set `ISIM_AGX_COMPILER` to an absolute executable path. It receives four
little-endian length-prefixed records on stdin and returns an AGX1 response
on stdout. Keep this channel private. It contains application libraries.
No executable host code is loaded from the response. The runtime binds the
response to the exact request by SHA-256 and the driver checks the chip,
recipe, both AGX program digests and the linked stage interface.

On an x86_64 build host with the Metal toolchain installed, the worker
command is as follows. Use a separate private cache per toolchain and
generator version. Only native compiler output is cached.

```sh
python3 -B "$src/worker.py" "$chip" --mesa "$mesa" --cache "$private/cache"
```

Use this host command for offline tests. During a simulator run, start
[the local compiler](#compile-on-the-mac-itself) on the same arm64 Linux
machine as the renderer. A missing worker or unsupported pipeline must
produce an error. Both render and compute misses use the local worker.

To add a later capture to the offline set, use
`extend.py previous-capture new-capture delta`. Merge the files from
`delta` into a private copy of the previous capture, compile again with
`batch.py --mesa` and regenerate both tables. Numeric capture IDs can
change across boots. The merge compares full descriptors and library hashes.

## Compile on the Mac itself

Apple's toolchain asset is universal. On the x86_64 build host, keep its arm64
slice beside the host's own install. The default install is not affected.

```sh
x86sim dev setup metal --native --arch arm64   # into <data>/omarchy-apple-dev/metal/arm64/metal-<build>
```

Copy that `metal-<build>` directory to the Mac. `oncc.py serve` runs a warm
worker there. It speaks the same AGX1 protocol as `worker.py` and binds each
reply to its request with SHA-256. It runs this directory's recipe generator
in its own process. Only Apple's `metallib` and `applegpu-nt` run in isim's
rootless Darling. `metallib` runs only for a pipeline that needs linking: an app's
library of one function goes to `applegpu-nt` as it is. They run in a private holder and prefix, so a compile
never waits for a container start. The setup also builds
`liboncczygote.dylib` (`build/oncc-zygote.c`) into the toolchain. With it,
each tool starts once and parks after dyld, its plugins and its argument
parsing, at its first access to an input file. Each compile is then a fork of
the parked tool that changes to the compile's directory and continues there,
so Apple's code runs as it would in a new process started in that directory.
This removes the process start, dyld and plugin load from every compile. Before
it parks, `applegpu-nt` compiles an empty kernel, so what it sets up once per
process is in every fork too. If that fails, as it may under load, the tool
parks without it, and is replaced by one that parks with it after the first
compile that uses it once five minutes have passed, one tool at a time. A second
failure is the last: the tools then stay as they are. The dylib also spares
`applegpu-nt` the IDs it makes for Apple's pipeline archives, each at the cost
of compiling its function once more; nothing here reads them. A fork that calls `exit()` hands its exit
status to the parked tool and ends at once, without atexit handlers or static
destructors, so a compile does not wait for the tool's teardown. A parked tool
whose stdin closes kills its fork and exits: `--timeout` has passed, or the
server is gone. A tool that does not park, or a toolchain without the dylib,
runs as a new process in a pool of shells that stay up (`--no-park` forces
that); after `--timeout` that shell is killed in the container, with all it
started. Each of
the `--jobs` parallel compiles runs the generator's Python in a process of
its own, so their Python runs on as many cores. The processes fork from one
that loaded the generator and its instruction tables at start-up, and they
share those pages. Each keeps its instruction decodes across compiles. One
that grew past `GENERATOR_MB` exits after its compile, and those idle for
30 s exit, all but the one used last. They ask the server for every Apple
tool run, so all compiles share one set of shells and parked tools.
The compiles' files are in memory, in a folder of the server's own in
`XDG_RUNTIME_DIR`. The server uses a folder next to its socket instead if
Darling does not see that one, or once it is gone or has less than 64 MB
free. If Darling sees the folder in memory but not the one next to the socket
(one in `/dev/shm`, say), the log says so at the start, every compile stays in
memory, and a refusal by Apple's tools is not remembered. The server removes its
folder at the end, and at its start those of servers that were killed. `--work`
names another.
Identical requests in flight compile once. Replies go to a private cache,
keyed by the request, the chip, the contents of the toolchain files and
the generator sources, so they outlive a restart and a reinstall of the
same toolchain. `--cache user` is one cache for all of the user's devices on
that simulator runtime, so a new device starts with what an earlier one
compiled. The server also keeps the requests themselves. When their replies
are missing, as after an update, it compiles all of them in the background as
soon as the renderer first speaks to it, and an app's own requests go first.
Past 256 MB the replies unused for longest go. A damaged
or partial reply is compiled again. A refused request gets `AGXR` and the reason on one line instead
of a reply. The client prints the reason, and mtlvk built with a
metal2vulkan that reads it puts it in the refused pipeline's error, which
the app's `NSError` shows. Every client takes any reply but AGX1 as a
refusal, so older clients refuse as before.

```sh
export ISIM_RUNTIME_ROOT="$RT"
export ISIM_DARLING_TREE="$ISIM_WORK/dinst/opt" ISIM_RUN="$private/run" DPREFIX="$private/dprefix"
python3 -B "$src/oncc.py" serve "$private/oncc.sock" --toolchain "$tc" \
    --mesa "$mesa" --darling "$sim/tools/native/darling-holder.sh" --cache "$private/cache" --jobs 4
```

The server compiles for the Mac's own GPU, which the kernel driver names
(`gpuchip.py` prints it), and does not start on a chip the generator does not
support. To compile for a Mac on another machine, name its chip with `--chip`.

Set `RT` to the installed simulator's RuntimeRoot before starting the
server. It resolves Shader ML implementations from that runtime and
includes the archive identity in the cache key. After the server reports
ready, set these variables in the renderer shell on the same machine.

```sh
export ISIM_AGX_COMPILER="$src/oncc_client.py" ISIM_AGX_SOCKET="$private/oncc.sock"
```

`--mesa` needs only `src/aurora/compiler/agx3_compose`. The generator also
needs Python 3 and libblake3 (the `libblake3` package, or any build of the
BLAKE3 C library on `LD_LIBRARY_PATH`). It walks instructions with Mesa's
C decoder, `libagx3walk.so`, also on `LD_LIBRARY_PATH`.
`python3 -B "$src/agx3walk.py" "$mesa" libagx3walk.so` builds it from
this tree's `agx3walk.c` and `--mesa`'s `agx3_compose` (`--cc
aarch64-linux-gnu-gcc` builds a Mac payload's on x86_64). The server
refuses to start without one built from exactly those sources. With `--rest N`, the
worker stops its shells, its parked tools and its own Darling container
after `N` idle seconds.
The next compile starts them again. Only the Python process stays up.
The worker disables the launchd jobs that a compile never uses (`IDLE_JOBS`:
usernoted, mediaremoted, locationd, launchservicesd, settingsd,
eventmonitor, diskarbitrationd and aslmanager). It writes them into
launchd's job overrides database in its own prefix (`DPREFIX`), which
launchd reads at every boot. A new prefix boots once as Darling made it,
then boots again without these jobs. A boot after a rest finds them
already disabled. These jobs held about a quarter of an idle server's
memory and almost all of its wakeups. `--keep-jobs` leaves them enabled.
Without `DPREFIX`, no prefix is changed. Stop the server with SIGTERM. Then run
`darling-holder.sh shutdown` with the same `DPREFIX`, and stop the holder
named in `$ISIM_RUN/userns.pid`. `oncc_bench.py bench` replays framed
requests through the socket. With `--expected`, it checks every reply byte
for byte against another worker's replies. `oncc_bench.py usage` reports PSS
and CPU for the server and the processes in the holder's namespace.

Known issues:

- **Darling sometimes fails to start under heavy load; the cause is open.** Seen twice on an x86 PC with a load of
  115-120 on 24 threads: the first shell exited while Apple's compiler was asked for its version. 62 starts since then
  at loads of 50-130 all worked. A failed start is logged with Darling's own words ("Darling did not start after ...")
  and tried once more. When it happens again, keep that line.
- Under such load a tool of Apple's once could not read its own name ("Cannot detect flavor"). That message, a full
  disk's, and a failure without any message are retried like a crash. Every other error of a compiler is a refusal, once
  new processes (not forks of parked tools) with their files on disk have the same: it is answered, remembered, and the
  pipeline is not compiled again.

## Run on arm64 Linux

In a private scratch directory place the executables, the matching
driver, the exported `compiled/<chip>-*` pairs and `compiled/inputs`
directory. Place the clear stages beside the pairs as
`<chip>-clear.vertex.agx` and `<chip>-clear.fragment.agx`. Set `chip`
and `ca` as above. Do not install this driver system-wide.

```sh
echo '{"file_format_version":"1.0.0","ICD":{"library_path":"./libvulkan_aurora.so","api_version":"1.4.0"}}' > overlay.json
export VK_DRIVER_FILES="$PWD/overlay.json" VK_LOADER_LAYERS_DISABLE='~all~'
export ISIM_AGX_ICD="$PWD/libvulkan_aurora.so" ISIM_MTLVK_BIN="$PWD/mtlvk"
export ISIM_AGX_PREFIX="$PWD/$chip" MESA_SHADER_CACHE_DISABLE=true
export MTLVK_CACHE_ROOT="$PWD/cache" MTLVK_FAILED_DIR="$PWD/failed"
MTLVK_TEST_VFX="$PWD/inputs" ./mtlvk selftest
MTLVK_TEST_READCLEAR="$ca" ./mtlvk selftest
MTLVK_TEST_PLANE="$PWD/inputs" ./mtlvk selftest
MTLVK_TEST_PLANE="$PWD/inputs" MTLVK_PLANE_HALF=1 ./mtlvk selftest
```

Check for `direct AGX`, zero lowerings, and 4,096 correct pixels per
test. Repeat the Vfx test with the prefix set to a missing path. It
must exit nonzero and print `native AGX required`. Run
`tools/native/build.sh boot` from the simulator root with the same
absolute environment paths. Check the native log and shut down the
isolated device if the host refuses a pipeline.

## Audit a native session

Enable `MTLVK_LOG_PASSES=1` and `MTLVK_TIMES=1`. Point
`MTLVK_CAPTURE_PIPELINES` at a fresh private directory for one boot. After shutdown, use the full
renderer log and the matching directory on the analysis host.

```sh
python3 -B "$src/audit.py" "$out/mtlvk.log" --capture "$out/capture/boot0"
```

Without captures each render state needs its own direct import. With
captures, the audit accepts reuse only after an import with matching
formats and byte-identical descriptor, state, stage libraries and optional
dynamic libraries. Current pass logs also record SHA-256 of each render
request, covering linked fragment functions and their libraries. Require
`request_hashes` to equal `render_pipelines` for this stronger check. A zero
count identifies a legacy log, which cannot establish linked-function
identity. Mixed coverage fails. The audit checks compute names and counts
separately. Use a
single connection (zero) because the pipeline log omits connection IDs.
The boot runner can retry a deferred request. The audit accepts only its
first-stage file-exists diagnostic for a complete matching capture.

Check the kernel log for new faults and review the frames and interaction
results separately. Keep logs, captures and generated programs private.

## Find what the native path refuses, without a Mac

A phone on a PC draws through the translating mtlvk, so a shader that only the native path refuses passes there and fails on a Mac.
`refusals.py watch` puts itself between a running phone and its mtlvk: the phone draws as before, and a copy of every message goes to
an x86 `native-agx` mtlvk, which asks the compiler worker and imports the replies into an x86 Borealis on Mesa's no-op DRM shim
(`src/aurora/drm-shim`, `ASAHI_SHIM_CHIP=g17s`: an M5 Pro). It opens no GPU and stops at the submit. Whatever runs on the phone is
checked, so a new test needs nothing more here, and nothing in the product knows of it.

```sh
sock=...   # the phone's X86SIM_MTLVK_SOCKET
native="--mtlvk <x86 mtlvk, native-agx> --icd <x86 libvulkan_aurora.so> --shim <libasahi_noop_drm_shim.so> --shim-chip g17s --payload <oncc payload>"
python3 -B "$src/refusals.py" watch out --socket "$sock" $native --device-answers &
# then run anything: the coverage suite, mtlprobe, an app
python3 -B "$src/refusals.py" report out                  # each distinct refusal, its tests and its smallest shader
python3 -B "$src/refusals.py" replay out again $native    # the same messages to a new worker or driver, with no phone
```

Start it while the phone boots, as soon as that socket is there: it takes the place of the socket, so it sees only what connects after it,
and iOS's own pipelines at startup come first. (On a running phone metalhostd has to be restarted. Twice in four times that phone then
started no new process; why is not known.)

`LD_LIBRARY_PATH`, `PATH` and `ISIM_RUNTIME_ROOT` are the worker's (above). With `--device-answers` apps see the M5's feature answers
and take the paths they take there (function tables in fragments, for one, which tests skip otherwise), and a pipeline that only the native
path makes exists for them, though the phone cannot draw it. Such a run finds refusals; its test results mean nothing. Without it the
phone's answers and pictures are the PC's own. Pipe a test's console through `refusals.py stamp out` and the report names the test.

The native copy compiles every shader cold, one or two seconds each, and falls behind the phone. `--cache DIR` keeps the replies from run to
run (one directory for each payload), so the second run keeps up. `--patience` is how long a request that only the native path can answer
waits for it: keep it under the test's own watchdog. A refusal that gives no reason is reported with how far it got: no compiler request,
a compiler reply but no word from the driver, or the driver's last message.

What it cannot see: wrong pixels, hangs and GPU faults (nothing runs), and commands whose arguments a GPU wrote.

## Standalone probes

Generate these on x86_64 in scratch, then copy the result directories to
the target.

```sh
for p in identity fullscreen color; do
  x86sim tool metal -target air64-apple-ios26.0-simulator -c "$src/$p.metal" -o "$p.air"
  x86sim tool metallib "$p.air" -o "$p.metallib"
  python3 "$src/sidecar.py" "$chip" "$p.metallib" "$src/$p.mtlp-json" "$p"
done
python3 - "$src/../shaders/probe_metallib.h" <<'PY'
from pathlib import Path
import re, sys
data = re.findall(r"0x([0-9a-fA-F]{2})", Path(sys.argv[1]).read_text())
Path("probe.metallib").write_bytes(bytes(int(x, 16) for x in data))
PY
python3 "$src/sidecar.py" "$chip" probe.metallib "$src/quad.mtlp-json" quad
```

In the arm64 overlay environment, run the following. Each replay consumes
the previous driver's export in a fresh process. Replay only your own
binaries on the same GPU and driver.

```sh
set -e
export MESA_SHADER_CACHE_DISABLE=true
./shaderprobe agx "$ISIM_AGX_ICD" "identity/$chip.compute.agx" identity.bin
./shaderprobe identity identity.bin
for p in fullscreen color quad readclear; do
  case $p in fullscreen) suffix=;; readclear) suffix=-clear;; *) suffix=-$p;; esac
  ./shaderprobe render"$suffix" "$ISIM_AGX_ICD" "$p/$chip.vertex.agx" "$p/$chip.fragment.agx"
  ./shaderprobe render-replay"$suffix" vertex.bin fragment.bin
done
```

Compute checks 4,096 indices and each graphics run checks all 12,288 pixels.
For a separate stock Vulkan baseline build `../shaders/native.comp` with
`glslangValidator --target-env vulkan1.2 -V` and run
`shaderprobe compile native.spv device.bin` followed by
`shaderprobe replay device.bin`. Stock shader objects accept the driver's
opaque binary format. The raw Metal import requires the native driver.
