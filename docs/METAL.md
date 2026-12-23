# Metal stand-in for the iOS simulator (Linux, Vulkan)

Status: the five stages of the original plan work (handshake/device, buffers + textures over shared memory, blit and clear
passes, command buffers with handlers, shared events; compute: metallibs and runtime-compiled source,
function constants, compute pipelines, compute encoders, samplers, threadgroup memory, real GPU addresses;
**render** (stage 5): render pipeline states, vertex descriptors, blending, depth-stencil states, MSAA + resolve,
render encoders with all bindings, fixed-function state and draws, textures over IOSurfaces shared across
processes, imported without copies). mtlprobe: 46/46 when stage 5 landed (the output below); 48 of 49 with today's
probe ([LINUX-BUILD.md](LINUX-BUILD.md): the one failure is the 1206-wide IOSurface render).

**Metal is on by default**, in the launcher (its boot setting passes `X86SIM_METAL=all` to
`x86sim ctl boot`) and in `x86sim ctl boot` run by hand (`all` when `X86SIM_METAL` is unset); `X86SIM_METAL=0`
gives the software renderer. With software rendering iconservicesagent has no Core Image context (CoreUI's
`+[CUIShapeEffectStack sharedCIContext]` is nil without a Metal device and it traps), so icons it has not cached yet,
such as Settings' row icons, stay gray placeholders. CoreAnimation's own Metal renderer composites the screen on the host GPU into
SimFramebuffer's swapchain IOSurfaces, and it draws the iOS 26 glass dock platter that the software renderer leaves
out. MercuryPosterExtension draws the default wallpaper, which matches a Mac's since the `uint4` alignment fix. Apps get
a device too: Settings, Calendar, Safari and Maps' Metal map view work. Presents wait for real GPU completion.
If mtlvk does not start, the boot uses software rendering; if it dies, the boot starts it again. See "CoreAnimation on
Metal" and "Robustness" below.

Cross-process IOSurfaces (`com.apple.IOSurface.Remote`, host/iosurfaced/iosurfaced) are **on by default**.

The separate [native-only renderer](../tests/metal/native/README.md) imports Apple-compiled GPU programs
and refuses unsupported requests. Its [session audit](../tests/metal/native/README.md#audit-a-native-session)
checks native imports, pipeline reuse, translation counters and command buffer completions.

## Architecture as built

```
 sim app (mtlprobe)                     metalhostd (Darling, sim binary)                mtlvk (native Linux)
 Metal.framework -> MTLSimDriver  --XPC-->  Apple's MTLSimImplementation      --VKMTL-->  metal2vulkan-runtime
  "com.apple.metal.simulator.<proc>"         + MetalSerializer deserializer    Unix sock   (Metal API on Vulkan)
  MTLBuffer = mmap MAP_SHARED|ANON           replays on VKMTLDevice (vkmtl.m)   + memfds    -> NVIDIA RTX 5090
  -> xpc_shmem (darlingserver memfd)  ====  same pages  ====  syscall 599 -> fd  ==SCM_RIGHTS==> mmap + VK_EXT_external_memory_host
```

- **metalhostd** (`metalhostd.m` + `vkmtl.m`, one iossimulator binary; arm64 build in `host/metalhostd/arm64`): dlopens the runtime's
  `MTLSimImplementation`, rebinds its (and MetalSerializer's) GOT entries for `MTLCreateSystemDefaultDevice` /
  `MTLCopyAllDevices` to ours, and calls `init_with_xpc_connection(listener, registryID, 0)` for every service name in
  `X86SIM_METAL_NAMES` (a launchd job with those `MachServices`). Everything Apple's server does (handshake, buffers
  from xpc_shmem, object commands, command-buffer segments, getBytes into the app's shmem, completion messages 100/101,
  event listeners) is Apple's code; only the `id<MTLDevice>` below it is ours.
- **vkmtl.m**: `VKMTLDevice`, `VKMTLBuffer`, `VKMTLTexture`, `VKMTLCommandQueue`, `VKMTLCommandBuffer`,
  `VKMTLBlitCommandEncoder`, `VKMTLRenderCommandEncoder`, `VKMTLRenderPipelineState`, `VKMTLDepthStencilState`,
  `VKMTLSharedEvent` (also MTLEvent), `VKMTLFence`, `VKMTLHeap`, `VKMTLArgumentEncoder`, and for compute `VKMTLLibrary`,
  `VKMTLFunction`, `VKMTLComputePipelineState`, `VKMTLSamplerState`, `VKMTLComputeCommandEncoder`. Commands are recorded per command buffer and sent on commit; completions come back asynchronously and
  run the handlers. Unimplemented selectors are logged (`vkmtl: unimplemented -[...]`) and answer 0/nil
  (`forwardInvocation:` with signatures from the Metal protocols).
- **mtlvk** (`linux/mtlvk/`, Rust): one thread per metalhostd connection, which carries every app of a phone, so it
  never waits there for an event (a command buffer that would have it do so is put aside: `src/conn/hold.rs`); object
  table (buffers, textures, queues, events); executes commands with steelbrain/metal2vulkan's runtime crate (`external/metal2vulkan`, our fork's `x86sim`
  branch; license GPL-2.0-or-later OR LGPL-3.0-or-later; mtlvk takes the same). Buffers are imported **without copies**:
  our mmap of the memfd is one `import_host_memory` block (VK_EXT_external_memory_host) and the buffer is placed in it;
  if a driver refuses (amdgpu always does: libdrm asks `AMDGPU_GEM_USERPTR_ANONONLY` and the pages are shmem, issue
  #39), mtlvk makes a dma-buf of the same memfd range through `/dev/udmabuf` and imports that
  (`VK_EXT_external_memory_dma_buf`; darlingserver seals its memfds `F_SEAL_SHRINK`, which udmabuf requires). Only where
  that is refused too (no or no access to `/dev/udmabuf`, a range past its `size_limit_mb`, `MTLVK_UDMABUF=0`) mtlvk
  mirrors the buffer around each command buffer, and if Darling only has a snapshot fd, metalhostd copies
  (`BUF_WRITE`/`BUF_READ`). Only the mirrors a command buffer reaches are copied (to the GPU before it, back after
  it): the buffers its commands name, those behind the textures they name, and what its shaders reach without a
  command naming it, which metalhostd reports at commit as one `C_TOUCH` (`host/metalhostd/vkmtl_reach.h`: the
  resources an argument encoder wrote into an argument buffer that is bound or `useResource:`d, transitively, and
  every resource of a heap the command buffer `useHeap:`d); a mirror's GPU address in `setBytes` data counts too.
  A metalhostd older than protocol version 2 reports none of this, and mtlvk then copies every mirror around every
  command buffer. `MTLVK_MIRROR_ALL=1` does that for every client (for an app that reaches buffers some other way,
  e.g. addresses it wrote into a buffer itself without `useResource:`); `MTLVK_NO_IMPORT=1` mirrors every buffer
  (the path of a device that imports nothing, such as Dozen, on any GPU: `mtlvk selftest-compute` tests it this
  way). Textures live in mtlvk; replaceRegion/getBytes of Private textures go through a staging
  blit.
- **Protocol**: `host/metalhostd/vkmtl_proto.h` (mirrored by `linux/mtlvk/src/proto.rs`): 16-byte header, requests with
  seq get replies, `CB_COMMIT` carries a list of commands (copies, fill, mipmaps, render pass, signal/wait, compute
  encoder BEGIN/state/dispatch/END), `EV_CB_DONE` comes back. Stage 4 added `LIB_NEW`, `FUNC_NEW`, `CPS_NEW`,
  `SAMPLER_NEW`; `BUF_NEW`'s reply carries the buffer's GPU address. HELLO carries the client's `VKMTL_VERSION`
  and its reply ends with mtlvk's feature bits (`VKMTL_FEATURE_*`): an older client ignores them, and a client sends
  a newer command (`C_TOUCH`) only to an mtlvk that offered it.
- **Darling** (our forks' `x86sim` branches, [REPOS.md](REPOS.md); all marked `x86Sim:`):
  - darlingserver RPC `x86sim_memfd_for_region` (appended last in generate-rpc-wrappers.py so older clients keep their
    call numbers) + libsystem_kernel BSD syscall **599**: `fd = syscall(599, addr, len, &offset, &shared)` returns the
    memfd behind a range of the caller's memory (made shared first, as `mach_make_memory_entry` does).
  - darlingserver: anonymous `MAP_SHARED` memory (Linux "/dev/zero (deleted)") is moved into a memfd when it is
    shared, like private memory, instead of being handed out as a snapshot. MTLSimDriver allocates every MTLBuffer
    (and getBytes destination) with `mmap(MAP_SHARED|MAP_ANON)`; with snapshots the GPU's results never reached the app.
- **simshim**: `xpc_connection_enable_sim2host_4sim` is skipped for `com.apple.metal.simulator*`,
  `com.apple.IOSurface.Remote`, `com.apple.FileProvider.sim2host`, `com.apple.CoreSimulator.NearbyInteraction`,
  `com.apple.modelmanager.simulator` and connections with no name yet (it packs messages in the host's macOS XPC format
  for the Mac-side service; our services are inside the simulator and its libxpc dropped them).
- **IOSurfaces** (stage 5): `iosurfaced` (host/iosurfaced) serves `com.apple.IOSurface.Remote`: surfaces are
  `mmap(MAP_SHARED|MAP_ANON)` memory that every process maps from the `MemoryObject` xpc_shmem (darlingserver moves
  it into a memfd). For a texture over a surface (message 13: MTLSimImplementation calls
  `IOSurfaceLookupFromXPCObject` and then `newTextureWithDescriptor:iosurface:plane:`), metalhostd's IOSurface
  client maps the same pages. vkmtl wraps them in a VKMTLBuffer (memfd through syscall 599, imported by mtlvk
  without a copy), and mtlvk makes the texture with the runtime's `Buffer::new_texture` (over a host import the
  runtime copies it into an image of its own and back; large render targets are mtlvk's VRAM proxies instead).

## Gating

`x86sim ctl mksimdevice` (core mksimdevice.rs) adds the `com.x86sim.metalhostd` job only when `X86SIM_METAL` is set and not `0`.
`x86sim ctl boot` (core `boot/mtlvk.rs`) starts this boot's mtlvk on `mtlvk<key>.sock` in its socket dir (log
`mtlvk<key>.log` beside it; the socket dir is `x86sim-st-<hash of the state dir>` in the run dir, short whatever the
root, #455; the key names the GPU choice, see [GPU selection](#gpu-selection)), or shares a
running one (`A64_MTLVK_SOCKET`), and waits up to 5 s for the socket. If mtlvk does not come up, it boots with
`X86SIM_METAL=0`:
- `X86SIM_METAL=1`: `com.apple.metal.simulator.mtlprobe` only (the test client).
- `X86SIM_METAL=proc1,proc2`: `com.apple.metal.simulator.<proc>` for those processes (MTLSimDriver looks up
  `com.apple.metal.simulator.<getprogname()>` first).
- `X86SIM_METAL=backboardd`: CoreAnimation's render server (backboardd) composites with Metal. Every other process
  keeps the software path, except iconservicesagent: mksimdevice adds it to every process list, as it cannot render
  icons without a device.
- `X86SIM_METAL=all`: also the generic `com.apple.metal.simulator`, so every process gets a device (SpringBoard,
  the wallpaper poster, RenderBox, apps). **This is the launcher's default.**
- `X86SIM_METAL=backboardd,PosterBoard,MercuryPosterExtension`: CA plus the wallpaper only (apps stay software).
- `X86SIM_IOSURFACE` (default 1): the iosurfaced job, and no `IOSURFACE_REMOTE_EMULATED`. `X86SIM_IOSURFACE=0`
  goes back to per-process emulation (IOSurfaces cannot be shared; Metal IOSurface textures then fail).
  `X86SIM_IOSURFACE_LOG=1`: iosurfaced trace.

Diagnostics (mtlvk): `MTLVK_DUMP_PASSES=<dir>` (colour attachments after every render pass, resolve textures for
MSAA; every level of the textures a compute encoder bound; compute buffer bindings logged; `MTLVK_DUMP_MAX`
command buffers, default 60; view with a raw-to-PNG script), `MTLVK_DUMP_REPLACE=<dir>` (every replaceRegion's
bytes), and refused render pipelines are written to `var/metal/failed/` (replay through the compiler: `rpsrepro
<profile> <id>-vert.metallib <id>-frag.metallib I:FORMAT... stencil=N`; through metal2vulkan-runtime on this GPU, as
RPS_NEW does: `rpsgpu <id>-vert.metallib <id>-frag.metallib I:FORMAT... depth=N stencil=N samples=N` — the dump
holds no vertex descriptor, so a function with `[[stage_in]]` stops at `VertexAttribute`). `astctest` (bin) + tools/debug/astccmp.py check MTLSimDriver's ASTC kernel
against a CPU decoder.
What a pipeline costs the GPU: `MTLVK_DRAW_STATS=1` counts draws by pipeline name ("vertex/fragment"), and
`MTLVK_SKIP_PSO=a,b` skips the draws of pipelines whose name holds one of them, to measure a frame without it.
`SIGUSR1` makes mtlvk print its statistics and the runtime's metrics to its log.
More mtlvk diagnostics (all in mtlvk's environment, i.e. the launcher's; off when unset):
- With `MTLVK_DUMP_PASSES`: `MTLVK_DUMP_IDS=<hex id,...>` only passes rendering into one of these textures,
  `MTLVK_DUMP_RESOLVES` only passes with a resolve texture (either one leaves compute encoders out),
  `MTLVK_DUMP_AFTER=<s>` nothing until that many seconds after the first pass that would be dumped,
  `MTLVK_DUMP_SAMPLED_BY=<fragment function>` also the textures the draws of that fragment function sample.
- `MTLVK_FAILED_DIR=<dir>`: where refused pipelines go (default `var/metal/failed`, relative to mtlvk's working
  directory).
- `MTLVK_LOG_PASSES`: every pass, binding and draw on mtlvk's stderr.
- `MTLVK_TIMING`: per command buffer its encode, commit-to-complete and GPU time, summarised every 300 command
  buffers; `MTLVK_TIMING=2` adds a line per command buffer (its stages on the GPU clock, its mirror copies).
- `MTLVK_SKIP_RESOLVE_DRAWS`: skips every draw of passes with a resolve texture; `MTLVK_SKIP_FRAG=a,b` skips, in those
  passes, the draws whose fragment function is named (exactly) in the list.
- `MTLVK_MIRROR_CHANGED=0`: a mirror is copied back whole after a command buffer, not only the chunks the GPU changed.
- `MTLVK_OCCLUSION_HACK` (test, visionOS): pipelines whose fragment function is none, `fsOcclusion` or
  `fragmentShaderClearAll` write no colour (RealityKit's fsOcclusion writes only a sample mask; Vulkan leaves the
  attachment undefined, NVIDIA showed black).
- `MTLVK_PROF_TRIGGER=<file>`: with `MTLVK_MEMSTATS=<s>` and jemalloc preloaded, the file's appearance makes mtlvk
  remove it and write a jemalloc heap profile (`prof.dump`).
- Memory: `MTLVK_MMAP_THRESHOLD=<KiB>` (default 256; `0`: glibc's dynamic threshold) and `MTLVK_ARENA_MAX` (default 4;
  `0`: glibc's 8 per core) for mtlvk's malloc; `MTLVK_FILETRIM=<MB>` (default 8) drops clean file pages once mtlvk's
  file-backed memory grew that much since the last trim.
- `MTLVK_IDLE_EXIT=<s>`: mtlvk ends after this long with no client and no running phone naming its socket
  (default 30; `0`: never).
- Where mtlvk's time goes (`linux/mtlvk/src/prof.rs`): `MTLVK_PROF=1` prints, per connection every `MTLVK_PROF_SECS`
  (default 10) seconds of activity, its messages by opcode, command buffers, screen frames, draws and the time to
  record, finish, commit and run them, and the process's CPU time. `MTLVK_REPEATS=1` with it counts the command buffers
  that repeat one of the connection's last 256; it hashes each one, so take times in a run without it.
- `MTLVK_SAMPLE=<file>` (aarch64 only): samples mtlvk's CPU time, `MTLVK_SAMPLE_HZ` times a second (default 997, 10 to
  10000), into that file; `tests/metal/native/sample_report.py` names the functions.
- `MTLVK_SAVE_VFX=<dir>`: writes the metallibs of the first Core Animation pipeline `Vfx/Xc` an app makes to that
  directory, as `Vfx.metallib` and `Xc.metallib` (never over a file that is there): the inputs of `MTLVK_TEST_VFX`
  (docs/DEVELOPMENT.md, Internal variables).

Optional: `X86SIM_VKMTL_LOG=1` (metalhostd trace), `X86SIM_VKMTL_DUMP=1` (metalhostd saves every metallib it
receives as `lib-<pid>-<n>.metallib` in its `$HOME/tmp`, the device's `data/tmp`), `X86SIM_METAL_PROFILE=<n>`
(hostFeatureProfile; default 10001 = Mac2 + Common3, no tile shaders, except on the native AGX path, where mtlvk's HELLO
names the iOS profile of a real device with that GPU: 10 = Apple1-9 + Metal3 + Common1-3 on G15/G16/G17P, 12 = with
Apple10 on the M5's G17; docs/protocols/METAL.md section 1), `MTLVK_LOG=1` (mtlvk trace). The `MTLVK_*` variables reach mtlvk from the
environment of the boot that starts it (`MTLVK_LOG=1 x86sim aot --device PHONE sim start`), not from x86sim.env; an mtlvk already
running for other phones on that GPU keeps the environment it started with.
In the guest (libsimshim): every render or compute pipeline `MTLSimDevice` refuses is logged with its functions and the
compiler's message, and every library from source it refuses with the compiler's error lines ("simshim: Metal library
from source refused", where Metal itself says only "Compiler failed to build request") (the first 30 per process, on
the app's stderr: `x86sim launch --console`, `x86sim logs`; `X86SIM_METAL_ERRLOG=0` off); `X86SIM_METAL_RETARGET=0|log` and `X86SIM_METAL_FBFETCH=0` switch the device-build
workarounds (WORKAROUNDS.md). These three are read at boot (the environment or x86sim.env) and reach every process of
the phone through sim.env, MTLCompilerService included.
Metal's shader cache hides a change of `X86SIM_METAL_RETARGET`: a function MTLCompilerService compiled once (with the
retarget) is read from the cache (`com.apple.metal` in the process's `Library/Caches`, under the device's `data/`), so
with `=0` the same metallib still works and only shaders not compiled before are refused. To see what `=0` does,
remove those `com.apple.metal` folders with the phone stopped, or erase the app or the phone.
Slow or hung GPU work (issue #37: amdgpu `ring gfx_0.0.0 timeout`, thread `m2v-submit`): mtlvk.log names the Vulkan
driver and version at start, logs every command buffer still not complete `MTLVK_HANG_SECS` s after its commit
(default 1, `0` = off) with what it carries (passes and target sizes, draws, dispatches, blits, its pipelines'
function names, event waits with whether each is met: a wait not met is held on the host and never reaches the GPU)
and how long it finally took, and logs the device's first loss with the driver's fault report (`VK_EXT_device_fault`,
where the driver gives one), also with `MTLVK_HANG_SECS=0`. The device is not recreated: the phones on that mtlvk keep
their last frame until restarted. On RADV, `RADV_DEBUG=hang` in mtlvk's environment (the launcher's) also writes a hang
report (`~/radv_dumps_*`); it slows every submission.
The connect, close and hang lines carry the wall-clock time and the client (connection number, pid, program and the
phone's systemd scope, `x86sim-<pid>.scope`); a close says how many of its command buffers were still in flight.
Every phone's completions run on the runtime's one completion thread (`m2v-complete`), so mtlvk never waits on a
client there: what a client does not read is queued for that connection's writer thread (`conn<n>-out`), and a
client that leaves 256 MB unread is cut off (issue #295: a dying phone that stopped reading held every other phone's
completions until its processes were gone).

## GPU selection

Each device has a GPU setting, applied at its next start: `auto` (mtlvk's own pick among the Vulkan devices above
metal2vulkan-runtime's floor: a discrete GPU, else an integrated one, else the first, a CPU device last), `cpu` (a
software Vulkan device, lavapipe: no GPU at all, slow) or one GPU. Set it with `x86sim gpu [PHONE] set
auto|cpu|NAME|ID`, MCP `sim_gpu`, or the device page's GPU section in the hub; `x86sim gpu [PHONE] list` shows the host's GPUs
and the one a running device renders on.

- **Naming a GPU** (`linux/mtlvk/src/gpus.rs`): `mtlvk --list-gpus` prints every Vulkan device as JSON (index, name,
  type discrete / integrated / virtual / cpu, driver, whether it is usable, each item of metal2vulkan-runtime's floor
  it lacks, and its id); `mtlvk --floor` (and `x86sim gpu floor`) prints the same devices in words, one missing item a
  line. A Vulkan 1.2 device is named by its version and everything else it lacks (the runtime reads its Vulkan 1.3
  features through the extensions 1.3 promoted), which is how far a driver such as Mesa's Dozen on WSL 2 is from the
  floor (issue #362). The id is
  `<deviceUUID>,<vendor>:<device>`: the Vulkan deviceUUID stays the same across processes, reboots and driver
  versions, and the PCI vendor:device takes over when it changed (RADV derives its UUID from the PCI address, so a
  card moved to another slot gets a new one). The loader's index is never stored: its order can change between boots.
- **Passing it on**: the launcher keeps the setting per device (`BootSettings::gpu`, `core/src/gpu.rs`) and passes it
  to the boot as `MTLVK_DEVICE_ID`. By hand, `MTLVK_DEVICE_ID=<id>|cpu|auto` or `MTLVK_DEVICE=<n>` (the n-th device
  in the loader's order) do the same.
- **A choice that is not there** (`cpu` on a host without lavapipe, a GPU taken out, an index past the list, a device
  below the floor): mtlvk does not start. It ends with exit code 1 and `mtlvk: no Vulkan device: …`, which names the
  choice and what is missing: for `cpu`, where it looked for a software driver and how to get one; for a GPU, the
  devices that are there. Only `auto`, or no choice at all, picks a device by itself, so work asked for on the CPU never
  lands on a GPU. A device whose GPU is missing still starts: `x86sim start` says so with the command that
  fixes it, its boot log says `Metal off in this phone` with mtlvk's reason, and it draws in software until
  `x86sim gpu PHONE set auto` (or another GPU) and a restart.
- **One mtlvk per GPU choice**: the boot derives a key from the choice (`boot::mtlvk::key`: none for auto, `-cpu`,
  `-i<n>` for an index, else `-` and the first 8 hex digits of the UUID) and runs that choice's mtlvk at
  `<socket dir>/mtlvk<key>.{sock,pid,log}`. Devices that want the same GPU share one mtlvk (it keeps an object table per
  connection); a device switched to another GPU gets another mtlvk and never reuses or stops the one other devices
  still render through. mtlvk writes the device it chose next to its socket (`mtlvk<key>.gpu`), which is how a
  start finds a helper on the same GPU and how a running device's GPU is shown (`phones_list`'s `gpu_name`, the
  hub's device list and overview).
- **Lifetime**: an mtlvk's users are the other devices whose darlingservers or booting `x86sim-boot` processes name
  its resolved socket path in their environment (each device once, by its prefix); it is stopped only when none is left. Stopping a device starts
  no mtlvk.
- **lavapipe for `cpu`**: x86Sim comes with its own lavapipe, so `cpu` is a choice on every computer: one with no GPU,
  one with no Vulkan driver or loader installed, or one whose user wants a device off the GPU. `build/lavapipe.sh`
  builds it from Mesa's pinned source release (26.2.5, sha256 checked) with only llvmpipe and lavapipe, no window
  system, and Ubuntu 24.04's LLVM 20 linked in statically: `libvulkan_lvp.so` (about 75 MB, 18 MB compressed) needs
  only libc, libm, zlib, zstd and libdrm, and a copy of `libdrm.so.2` and of the Vulkan loader (`libvulkan.so.1`) sit
  beside it. One source change: lavapipe offers `VK_KHR_swapchain` only when a window system is built in, and the
  runtime's floor asks for the extension, so the script turns it on for Mesa's headless surfaces. The result is in
  `linux/mtlvk/target/lavapipe` (`make lavapipe` in a checkout, which needs an LLVM with static libraries; an
  AppImage's payload has it at the same path), where mtlvk looks beside its own binary.
  Which lavapipe `cpu` uses (`gpus.rs` `lavapipe_icd`): `MTLVK_LAVAPIPE_ICD=<lvp_icd.json>`, else
  `~/.local/share/x86sim/lavapipe/lvp_icd.json` (a user's own), else the distribution's when one is installed (the
  loader finds it itself; adding ours would list the CPU twice), else ours, added to the loader's search with
  `VK_ADD_DRIVER_FILES`. It is added only for `--list-gpus` and for `cpu`: `auto` and a named GPU never load it. On a
  computer without a Vulkan loader, mtlvk first loads the copy beside our lavapipe, so the runtime's own
  `dlopen("libvulkan.so.1")` finds it loaded. Checked in a container with no Vulkan and no DRM libraries
  (`mtlvk --list-gpus` lists llvmpipe as usable) and with an iPhone 17 Pro booted on it to its home screen and
  Settings.

## How buffers reach the GPU

A Metal buffer is guest memory behind a memfd (darlingserver), which mtlvk maps. It then takes the first of three
paths that the driver accepts:

1. **By address** (`VK_EXT_external_memory_host`): the mapping is one `import_host_memory` block. No copy. NVIDIA's
   driver takes this.
2. **As a udmabuf** (`linux/mtlvk/src/udmabuf.rs`): amdgpu refuses path 1 (a host-pointer import is a userptr BO,
   libdrm always asks `AMDGPU_GEM_USERPTR_ANONONLY`, and the kernel refuses that for file-backed pages; issue #39).
   mtlvk then makes a dma-buf of the same memfd range through `/dev/udmabuf` (`UDMABUF_CREATE`) and imports that with
   `VK_EXT_external_memory_dma_buf`. No copy either. The kernel takes only a memfd sealed `F_SEAL_SHRINK`, which
   darlingserver sets on its guest memfds. It needs read-write access to `/dev/udmabuf` (the `udmabuf` module; the
   Setup page checks it on AMD) and a range within udmabuf's `size_limit_mb`. `MTLVK_UDMABUF=0` turns it off,
   `MTLVK_UDMABUF=<path>` names another device node. On RADV a texture over an imported IOSurface is used in place
   instead of being copied into an image of the runtime's own (our metal2vulkan fork).
3. **Mirrored**: where both are refused, mtlvk keeps a buffer of its own and copies the guest's bytes in and out
   around each command buffer. This works everywhere and is slow (mtlvk then spends most of its time in `memmove`).

Which path buffers took is in `<socket>.state` (`linux/mtlvk/src/bufstate.rs`), a small JSON file next to the socket,
rewritten at most once a second:

```
{"gpu": "<name>", "udmabuf": "unused" | "on" | "off: <why>" | "unavailable: <why>",
 "direct": <buffers imported by address>, "udmabuf_buffers": <imported as udmabuf>, "mirrored": <copied>,
 "mirror_reason": "<the first reason a buffer was mirrored>" | null}
```

The hub's device overview reads it to say whether a device's GPU buffers are shared or copied.
In mtlvk's log a refusal reason is written in full the first time only; later ones are counted.

## Build and run

```sh
# Linux side (needs Vulkan)
make mtlvk                                                # cd linux/mtlvk && cargo build --release
linux/mtlvk/target/release/mtlvk selftest                 # memfd import, clear, blits, events on this GPU
linux/mtlvk/target/release/mtlvk selftest-compute         # stage 4 handlers: the probe library's kernels
linux/mtlvk/target/release/mtlvk --list-gpus              # the Vulkan devices and their ids
linux/mtlvk/target/release/mtlvk --floor                  # each device below the runtime's floor, with what it lacks
# translator survey: which functions of metallibs compile (function constants get zero values)
linux/mtlvk/target/release/survey <profile.json> <lib.metallib>...
# shaders, on Linux: Apple's Metal toolchain under Darling (x86sim dev setup metal, build/linux-metal.sh),
# target air64-apple-ios26.5-simulator: tests/metal/shaders/build.sh writes probe_metallib.h / probe_source.h,
# which mtlprobe embeds
# Darling side + probe (arm64 builds, on Linux with sdks/)
build/mac-build-arm64-shims.sh metalhostd iosurfaced mtlprobe         # -> host/*/arm64/..., tests/metal/arm64/mtlprobe
# (stops with "not in metalhostd" and a text where the compiler has left out a check with its message: build/lost_texts.py)
# Darling changes (no sudo needed: only darlingserver and libsystem_kernel change; replace by rename, they may be busy)
cd external/darling/build && ninja src/external/darlingserver/darlingserver src/external/xnu/darling/src/libsystem_kernel/libsystem_kernel.dylib
# test: starts mtlvk, boots a minimal arm64 device (metalhostd + mtlprobe + iosurfaced) in its own prefix
SECS=60 tests/metal/run-probe-a64.sh
# the normal boot: Metal for every process (the boot starts mtlvk; X86SIM_METAL=0 for software rendering)
X86SIM_METAL=all A64_KEEP=1 tools/launcher/target/release/x86sim ctl boot
```

Probe output (2026-10-27, RTX 5090, driver 615.78.08), stage 5 (46/46). Every result is checked on the CPU:

```
...stage 1-4 checks as below...
PASS render pipeline tri_vs/color_fs (BGRA8)
PASS clear + coloured triangle: 0 of 4096 texels wrong (1953 inside), (8,56) BGRA=30,34,191,255 (18.3 ms)
PASS render pipeline quad_vs/tex_fs (vertex descriptor, RGBA8)
PASS indexed quad (uint16), vertex descriptor, texture + sampler, tint: 0 of 4096 wrong, (40,20)=176,36,210,255
PASS blending 50% red over blue (src alpha, 1 - src alpha): 0 wrong, BGRA=128,0,127,191
PASS scissor rect (32,8 16x24): 0 wrong
PASS depth-stencil state and pipeline with a Depth32Float attachment
PASS depth test (Less, write): 0 of 4096 wrong, (8,8) BGRA=255,0,0 (40,8)=0,0,255
PASS 4x MSAA triangle resolved: 0 wrong off the edge, edge (20,20) BGRA=86,168,0,255
PASS texture over IOSurface 1 (64x64 BGRA, bytesPerRow 256)
PASS render into the IOSurface, read through IOSurfaceGetBaseAddress: 0 wrong
INFO child process 53: IOSurface 1 64x64: 0 wrong, 1953 inside
PASS process 53 looked IOSurface 1 up and read the rendered pixels (exit 0, spawn 0)
SUMMARY 46 passed 0 failed
```

The triangle check compares every texel off the diagonal with the CPU's barycentric interpolation (+-2/255). The
quad checks every texel against the 8x8 source texture (nearest), with the green channel halved by the tint from
`setFragmentBytes`. The IOSurface test renders into a texture over a surface made by `IOSurfaceCreate`. The
pixels are read through `IOSurfaceGetBaseAddress`, then by a child process (`posix_spawn` of mtlprobe
`readsurface <id>`, which calls `IOSurfaceLookup`).

Stage 4 (34/34):

```
...stage 1-3 checks as below...
PASS newLibraryWithData (probe.metallib, 29331 bytes, iOS-simulator AIR): reduce_sum,fconst,sample_tex,fill_tex,saxpy_bytes,via_ptr,vadd (2 ms)
INFO pipeline vadd: threadExecutionWidth=32 maxTotalThreadsPerThreadgroup=512 staticThreadgroupMemoryLength=0 (2 ms)
PASS compute pipeline vadd (width 32, max 512)
PASS vadd float x4096: 0 wrong, c[3]=998.5 (status 4, 1.3 ms)
PASS setBytes params + dispatchThreadgroups (saxpy): 0 wrong
PASS kernel writes a 100x60 RGBA8 texture (getBytes): 0 texels wrong, (7,5) = 7,5,12,255
PASS threadgroup-memory reduction (16 groups x 256): 0 of 16 sums wrong, sum[0]=228736
PASS function constants (float 2.5, bool true by index; int 3 by name): 0 wrong, y[2]=-5.5
PASS setSamplerState + texture sample in a kernel: 0 of 6000 wrong
PASS kernel reads buffer pointers (gpuAddress 0x100020000, 0x100028000) from memory: 0 wrong
PASS newLibraryWithSource (probe.metal): reduce_sum,fconst,sample_tex,fill_tex,saxpy_bytes,via_ptr,vadd (0 ms)
PASS vadd from newLibraryWithSource: 0 wrong
SUMMARY 34 passed 0 failed
```

Stages 1-3 (unchanged):

```
PASS MTLCreateSystemDefaultDevice() = 0x7f8503708880 (523 ms)
INFO name="Apple iOS simulator GPU" class=MTLSimDevice registryID=0xf02326ddc9527b2d
INFO maxBufferLength=268435456 unified=0 lowPower=0 headless=0 recommendedMaxWorkingSet=0
INFO maxThreadsPerThreadgroup=512x512x64 argumentBuffersSupport=0
INFO families: Apple4=0 Apple7=0 Apple9=0 Mac2=0 Common1=1 Common2=0 Common3=0 Metal3=0
PASS texture replaceRegion/getBytes round trip (64x64)
PASS command buffer completed: status 4 error none (16.0 ms)
PASS GPU clear to (1, 0.5, 0.25, 1) read back via blit: first texel BGRA = 64,128,255,255, 0 of 12288 texels wrong
PASS blit buffer->buffer (4096 bytes)
PASS blit buffer->texture (8x8 at 40,40), read with getBytes
PASS shared event signaled by GPU: 42
PASS CPU setSignaledValue(50) released it; it signaled 60 (value 60)
PASS notifyListener:atValue:70 fired (70)
PASS 100 command buffers in order (96.6 ms total)
SUMMARY 23 passed 0 failed
```

The device name the app sees is the client's own (MTLSimDriver's `MTLSimDevice`: "Apple iOS
simulator GPU"), as on a Mac. So was `maxBufferLength` (256 MB): it is now the GPU's longest, at most metal2vulkan's 2 GiB,
through the carry handshake (`linux/mtlvk/src/limits.rs`; coverage `buffer/largest`). The server's `registryID` (the Vulkan device's) and `hostFeatureProfile` come from
us, and the GPU families and the limits that follow from them are the host's profile's ([GPU families and
limits](#gpu-families-and-limits); the output above predates it).

### GPU families and limits

MTLSimDriver's `-[MTLSimDevice featureProfile]` always answers 1 in the iOS 27.3 runtime: on a Mac too, a
simulator app sees Apple1, Apple2 and Common1 only, whatever its host. Godot refused to start on every chip ("Your
Apple GPU does not support ... image cube arrays"). The connect reply's `hostFeatureProfile` is kept in the ivar
`_hostFeatureProfile` (`-simulatorHostFeatureProfile`) inside `-[MTLSimDevice init]`; Metal's `MTLAddDevice` then runs
`-initLimits` and its feature queries, and `-initGPUFamilySupport` fills the list `-[_MTLDevice supportsFamily:]`
searches, once, from `getSupportedFamilies([self featureProfile])`. libsimshim answers `featureProfile` with the
host's profile (host/simshim/compat/simshim.c, `shim_fam_*`), so Metal's own tables answer the families, the limits
and the feature queries, as on a real device with that profile. A Mac profile (10000 and up) is answered only inside
`-initGPUFamilySupport`: the iOS runtime's Metal has no limits for one (`-[_MTLDevice initLimits]` asserts
`_limits.maxColorAttachments > 0` on 10001 and the app aborts), so there the limits and every other lookup keep
MTLSimDriver's profile 1.

A Mac list alone breaks Flutter. In iOS 27.3, `-[_MTLDevice supportsFeatureSet:]` first asks
the device about the set itself. When the device says NO (as it does here),
Metal maps the set to a family with `MTLGetGPUFamilyFromFeatureSet` and calls `-supportsFamily:`. Flutter checks
`iOS_GPUFamily1_v3` (5), which maps to Apple1. The iOS runtime maps macOS and tvOS sets to family 0, so even a
device with Mac2 answers NO for those sets.

libsimshim adds Apple1-2 to `MTLSimDevice`'s `supportsFamily:` answers on profiles 10000–10002. For translation
(10001), it adds Apple3-7 too. [Apple silicon Macs support both Apple and Mac2 families](https://developer.apple.com/documentation/apple-silicon/porting-your-metal-code-to-apple-silicon).
The translation profile has no chip generation, so it uses the [M1 baseline of Apple7](https://developer.apple.com/metal/Metal-Feature-Set-Tables.pdf#page=2).
It adds Metal3 there too: every Apple7 GPU and every Apple silicon Mac supports Metal 3, and Metal's list for
10001 has none (Mac1, Mac2, Common1-3). Metal still supplies the Mac and Common answers from its original list.

| hostFeatureProfile | families | argumentBuffersSupport | maxThreadsPerThreadgroup / threadgroup memory |
|---|---|---|---|
| 10 (G15, G16, G17P) | Apple1-9, Metal3, Common1-3 | tier 2 | 1024x1024x64 / 32 KiB |
| 12 (G17S) | Apple1-10, Metal3, Common1-3 | tier 2 | 1024x1024x64 / 32 KiB |
| 10001 (translation) | Apple1-7, Metal3, Mac1, Mac2, Common1-3 (profile 1 limits) | tier 2 | 1024x1024x64 / 32 KiB |

On iOS profiles, Metal3 needs Apple7 for an app built with a fall 2024 or later SDK (Apple6 before); MacCatalyst1-2 only in a Mac
Catalyst app. Metal4 is simshim's Metal 4 layer's (YES unless `X86SIM_METAL4=0`, whatever the profile). Besides the
profile:
- argument buffers: tier 2 from Apple6 (profiles 10, 12 and 10001), as a real A13 or later GPU. `-[_MTLDevice
  argumentBuffersSupport]` is tier 2 when `-indirectArgumentBufferCapabilities` has its three low bits set, and
  MTLSimDevice inherits `_MTLDevice`'s 0, so libsimshim answers 7 there; `-initLimits` sizes the argument buffer limits
  (`maxArgumentBufferSamplerCount`, ...) from the tier before the family list exists, so libsimshim fills it first. A
  tier 2 app writes resource IDs into its argument buffers itself (Godot's Metal driver uses argument buffers only
  with Metal3 and tier 2; with tier 1 it binds directly and its 3D scene shaders name `[[sampler(16)]]` and
  `[[sampler(17)]]`, which the MSL compiler refuses: "'sampler' attribute parameter is out of bounds"), and Apple's
  client has none: `-[MTLSimTexture gpuResourceID]` always answers 0 and MTLSimSamplerState has
  no `-gpuResourceID`. libsimshim answers both with the object's `-uniqueIdentifier`, which
  MTLSimDriver asks of the host once per object and keeps (an operation with reply that
  `_MTLDeserializer uniqueIdentifier:serializedDataSize:allocator:` answers with the host object's
  `-uniqueIdentifier`), and metalhostd's textures and sampler states answer their `gpuResourceID` there: the ID mtlvk
  replied when it made them, which its shaders read (translated, and Apple-compiled on the native AGX path). A
  buffer's `gpuAddress` was real already. Where MTLSimDriver's classes are not the ones this was written for,
  argument buffers stay tier 1. A tier 1 process (a system process: profile 1, Apple1-2) keeps MTLSim's IDs (0 for a
  texture), as its argument buffers resolve none. Real IDs and tier 2 go together, as on a real device: a user app
  gets both (its Metal 4 argument tables name the same IDs), no other process either.
  The simulator's compiler held a function to tier 1's argument buffer limits (16 samplers, 31 textures); it takes a
  tier 2 device's (WORKAROUNDS.md, "argument buffer limits"). Its MTLCompilerService says which in the boot rows' hook
  log (`SIMULATOR_ISIM_HOOKLOG`): "ablimits patch applied" or "ablimits patch not applied", and `mtlprobe argbuf` fails
  on the latter or on no line. ab_many's source carries a per-run constant, so the compiler checks it in every run.
  `mtlprobe argbuf` (stage 7, after stage 1b) writes the IDs and a GPU address into an argument buffer from the CPU and
  from a kernel, and a dispatch and a draw read them.
- compute limits: `-[MTLSimDevice init]` seeds maxThreadsPerThreadgroup 512x512x512 and maxThreadgroupMemoryLength
  from its own table (16 KiB for profiles 0, 1 and 4, 64 KiB for 5-13, 0 for any other), then lowers both to the
  host's (the compute-info reply; metalhostd's VKMTLDevice: 1024x1024x64, 32 KiB). Just before that request the
  seeds become a real device's: 1024 per dimension for Apple4 and later and for Macs, 64 KiB where the table has 0
  and for Macs (the table sees profile 1 there: 16 KiB).
- readWriteTextureSupport (tier 2 from Apple4) is `_MTLDevice`'s, from the families: 10001 gets tier 2 too.
- feature queries: `_MTLDevice`'s own (`-supportsNonUniformThreadgroupSize`, `-supportsLayeredRendering`, ...) mostly
  end in `supportsFamily:0`, NO whatever the family, and Metal's validation stops the process on some of them (a cube
  array texture, a swizzle, a tessellation pipeline, a 64-bit atomic texture). libsimshim answers the ones in
  `host/simshim/compat/simshim_features.h` itself: YES when the process claims the row's family and the stack
  implements the feature in its mode, with the reason in each row. Native profiles answer YES to cube arrays, swizzle,
  tessellation, non-uniform threadgroups, raster order groups, MSAA depth resolve (every filter) and stencil resolve,
  layered rendering, viewport and scissor arrays, stencil feedback, float atomics, SIMD-group matrices, lossy
  compression (Apple8) and 64-bit atomic min/max (Apple9). 10001 answers the same except Apple8-9's; it answers raster
  order groups YES (metal2vulkan orders memory groups in Borealis' sample interlock in a pipeline of one sample, where
  it orders every fragment of the pixel, and refuses a multisampled pipeline with one by name, since the sample
  interlock orders only fragments that share a covered sample), and tessellation YES so that the host refuses a
  tessellated pipeline by name instead of Metal stopping the process.
  `rasterOrderGroupsSupported`, the public query, answers as Metal's own. System processes (profile 1) answer NO to
  every row, as before. `tests/metal/coverage/apicov-features.txt` says why each other claimed feature answers NO.
- features that vary with the GPU (`supportsBCTextureCompression`, `supports32BitFloatFiltering`, `supports32BitMSAA`,
  `supportsShaderBarycentricCoordinates`, `supportsQueryTextureLOD`, `supportsPullModelInterpolation`): mtlvk reads each
  from Vulkan's queries of the device (`linux/mtlvk/src/offers.rs`: format features, sample counts, device features) and
  HELLO ends with that word, `VKMTL_OFFERS_*`. metalhostd's device answers by it and hands it to libsimshim in the carry
  handshake, and a row of `simshim_features.h` that names an offer answers YES only where the GPU has it. No chip or
  driver name decides: llvmpipe, which has no `VK_KHR_fragment_shader_barycentric`, answers NO to that one alone. A
  build for native AGX answers it by the driver's accept text instead: YES with form `BC`, which binds the coefficients
  Apple's compiler reads the coordinates from. Which of the six an app is told is in the table's rows; the coverage app's
  `answers/` tests use each one, pixel for pixel.
  An mtlvk built with `--features offers-test` (a device session's kit, never a shipping build: test_rt_switch.py) leaves
  out the ones `MTLVK_TEST_OFFERS_OFF` names, apart by commas: `bc`, `float32-filter`, `barycentric`, `query-lod`,
  `pull-model`, `msaa32`.
- the same word has the tile memory of a pass with several samples a pixel (`VKMTL_OFFERS_TILE_48K`, `_TILE_64K`; 32 KB
  without either), which the native driver tells for its GPU and kernel. libsimshim works out a render encoder's
  `tileWidth` and `tileHeight` with it (`tests/metal/native/tile_client.md`).

The client's profile is whatever metalhostd answered (`X86SIM_METAL_PROFILE` or mtlvk's HELLO), per process.
`X86SIM_METAL_FAMILIES=0` (in the process's environment) keeps MTLSimDriver's profile 1; `=log` prints one line per
device (profile, compute limits). `mtlprobe` stage 1b (`mtlprobe families` alone, nonzero exit on a mismatch) checks
the families and limits against the table for the host's profile. On iOS it also checks all public iOS (0–16),
macOS (10000–10005) and tvOS (30000–30005) feature sets. It checks that the client's `featureProfile`
is the host's (1 with a Mac profile); `MTLPROBE_PROFILE=<n>`: and that the host answered n.

### Sampler LOD bias and reduction

`MTLSamplerDescriptor.lodBias` and `reductionMode` (iOS 26) are "Sampler LOD bias" and "Sampler minimum and maximum
reduction" in Apple's Metal Feature Set Tables, both from Apple10 on. Apple does not say what an older GPU does with
them. Measured on macOS 27.0.1, without Metal's validation layer: an M3 Max makes the sampler and ignores any bias
(metal2vulkan 2b0b5906) and a reduction (its recording `sampler-reduction-modes`), an M4 makes it and ignores a reduction
(`vk_sampler` in metal2vulkan's metal/sampler.rs). Not measured: a bias on an M4, and both on an A18 Pro. With the
validation layer the reduction is refused.

| GPU | `lodBias` | `reductionMode` |
|---|---|---|
| translating build | applied | applied, or the sampler is refused by name on a device without `samplerFilterMinmax` |
| native G17 of the M5 | applied | applied |
| native G16, G17P | applied: the hardware's sampler has the field. What Metal does with it there is not measured | ignored: no field |
| native G13 to G15 | ignored: no field | ignored: no field |

An ignored property is logged once per run ("sampler ... has no lodBias"). As in Metal's header, a reduction counts only
where the min, mag and mip filters are all linear. Neither property is in the descriptor Apple's simulator client sends, so
libsimshim carries them beside it (`VKMTL_CARRY_SAMPLER`). `suite/cases/sampler_modes.py` checks the table: on an Apple10 GPU
both have to work, and on an older one a property its samplers lack has to change nothing. Before it did so its pictures were
an Apple10 GPU's only: an M5 Pro passed them, an M4 and an A18 Pro failed the reduction and an M3 Pro both.

### Compressed textures

MTLSimDriver never sends a compressed format to the host. `+[MTLSimTexture getDecompressedFormat:]`, a fixed table
asked with no device or host in it, gives the format each texture gets there: PVRTC and ASTC LDR to RGBA8Unorm
(_sRGB), ETC2 RGB8, ETC2 RGB8A1 and EAC RGBA8 to RGBA8Unorm (_sRGB), EAC R11/RG11 to R16/RG16 (Unorm, Snorm), the
BGR10_XR formats to RGBA16Float; BC is not in it. Device and heap texture creation, the heap size query and the view
methods all ask it. When the answer differs, the host texture gets the answer and ShaderWrite and PixelFormatView
usage, `copyFromBuffer:toTexture:` copies the blocks into a buffer and runs one of the framework's decode kernels
(`DecodeETC2_RGB8`, `DecodeETC2_RGB8A1`, `DecodeEAC_RGBA8`, `DecodeEAC_R11Unorm`, ...), and `replaceRegion:` decodes
on the CPU.

libsimshim answers each of the ten ETC2 and EAC formats (EAC R11/RG11 Unorm/Snorm 170-176, EAC RGBA8, ETC2 RGB8 and
ETC2 RGB8A1 and their sRGB forms 178-183) with itself wherever the host holds a texture of the descriptor directly
(host/simshim/compat/simshim_etc.h), in native and translating builds alike. It asks metalhostd once per format, usage,
texture type and storage mode, with a dictionary holding `x86simFormatHolds` on a connection of its own to
`com.apple.metal.simulator.<process>` (then `com.apple.metal.simulator`); metalhostd's connection guard answers it
before MTLSimImplementation sees it, from mtlvk's FMT_HOLDS (request 130, offered by the HELLO feature bit 0x10).
mtlvk answers from metal2vulkan's `Device::holds_texture_directly`: the plan `new_texture` makes for the descriptor
(the Vulkan device's format and image format queries), with nothing made, held in the format's own Vulkan format, its
sRGB sibling among its views, and a storage view where its usage writes. A view takes its texture's answer.
Where the answer is no (lavapipe holds none of them; no Vulkan device stores into block formats, so a ShaderWrite
texture is decoded), and where nothing answers (an older metalhostd cancels the connection, an older mtlvk is not
asked, no reply within 5 s), MTLSimDriver decodes as before. Kept, the app's descriptor reaches the host unchanged,
uploads and read-backs (`getBytes:`, blits) copy blocks, and the texture unit reads them: for ETC2 and EAC RGBA8 bit
for bit what the decoded RGBA8 texture reads, and for EAC R11/RG11 c/2047 (c/1023 signed) exactly as floats, as an
Apple M3 Max under macOS 27.0.1 reads them in metal2vulkan's etc-textures recordings, where the decode path's R16
reads k/65535. The process logs `simshim: MTLPixelFormat <n> (usage ..., type ..., storage mode ...) keeps its blocks`
or `is decoded to <m>`, with the host's answer, once per key. PVRTC, ASTC and the XR formats keep the table's answer;
ASTC LDR is the next candidate (same table, same mechanism).

MTLSimDriver copies such blocks, and those of BC1 to BC7, with bytesPerRow for every row of texels, four times the
app's bytes, so libsimshim's `getBytes:` and `replaceRegion:` give it a scratch and copy the region's blocks between that
and the app's memory (simshim.c `shim_etc_scratch`; docs/WORKAROUNDS.md).

Only the iOS simulator build of libsimshim asks (`TARGET_OS_IOS`, set when it is compiled: a gate on where the
question can go, not on which device answers). metalhostd's guard, which answers it, goes in through
MTLSimImplementation's GOT; on iOS 27.3 it is installed (`metalhostd: 1 connection handler guards`) and has been since
4ef28caf. On tvOS and watchOS MTLSimImplementation is in the dyld shared cache, where that rebind finds nothing, so the
question would reach MTLSimImplementation itself; tvOS, watchOS and visionOS builds keep the table's answers and log
`simshim: format holds: not asked on this platform` once a process. Measured on an x86_64 PC (an iOS 27.3 x86loop device, mtlvk
on RADV, which holds none of the ten): with the guarded metalhostd of the kits, the question's connection is
cancelled (`messageType 0 on a connection without an application context: cancelled`), and libsimshim decodes within
6 ms, results identical to the old libsimshim's; with a metalhostd whose guard was not installed (a scratch build,
since deleted), MTLSimImplementation takes the dictionary for a connection's init and replies with its connect reply
(`hostFeatureProfile processRef registryID version`, no answer key) within 24-65 ms, no crash, and libsimshim decodes,
again identical. Should tvOS or watchOS matter, the fix to revisit is a mach service name of the question's own in
metalhostd's MachServices (tools/launcher mksimdevice.rs, tools/native/mkdev.py): Apple's code would never see it on
any platform, and a launcher without it fails the lookup at once, which decodes; it needs the new launcher wherever
passthrough is wanted.

Checks: `tests/metal/native/test_etc2.py` (the suite's Khronos decoder, suite/etc2.py, against the M3 Max
recordings; the format rule, the hook and the ask, the request number at both ends), metal2vulkan's
`holds_directly` and `held_textures` tests (every answer of "held" made by `new_texture` in its own format),
`MTLVK_TEST_FMT_HOLDS=1 mtlvk selftest` (every descriptor answering 1 made by TEX_NEW), the suite's
`textures_etc2_<format>_sample` and `_copy` cases (cases/textures_etc2.py) and the app tests/apps/x86etc2 (`ETC2 PASS`;
`ETC2 PATH` lines say which textures kept their blocks; with `MTLVK_CAPTURE_PIPELINES` set, the pipeline captures name
every `Decode*` kernel MTLSimDriver ran, none for a format whose textures all kept their blocks).

## Files

- `host/metalhostd/`: `metalhostd.m`, `vkmtl.m`, `vkmtl_proto.h`; binaries `host/metalhostd/arm64*/metalhostd`
  (from `build/mac-build-arm64-shims.sh`)
- `tests/metal/`: `mtlprobe.m` (binaries `tests/metal/arm64*/mtlprobe`), `run-probe-a64.sh` (the arm64 probe boot),
  `vision-frame.sh` (a Vision Pro boot fails on a black frame or a refused draw), `shaders/probe.metal` (the probe's
  kernels), `shaders/build.sh` (compiles them on Linux with `-target air64-apple-ios26.5-simulator`),
  `shaders/probe_metallib.h` / `probe_source.h` (embedded in mtlprobe), `shaders/captured/*.wire.metallib` (what
  MTLSimImplementation actually hands the device: one metallib per specialized function, see "Shader path")
- `host/simfb/simfb.c` (GPU-synced presents), `host/indigohid` (touch input, through Apple's SimulatorHID)
- `linux/mtlvk/` (Cargo crate; `src/main.rs`, `conn.rs`, `proto.rs`, `gpus.rs`, `udmabuf.rs`, `bufstate.rs`,
  `hang.rs`, `memstat.rs`; `src/bin/survey.rs`, the translator survey)
- `external/metal2vulkan` (branch `x86sim`): the translator and runtime, with our fixes
- `host/iosurfaced/iosurfaced.m` (com.apple.IOSurface.Remote)
- [protocols/METAL.md](protocols/METAL.md): Metal's XPC protocol and the VKMTL socket's wire format

## Shader path (stage 4)

The on-device compiler reports `applegpu-nt peak` and `applegpu-nt overlap ns` at shutdown.
They count simultaneous calls to Apple's backend and wall time with at least two such calls
in flight. The measurement starts after a worker owns its shell or parked process. It excludes
queue waits, startup, cache hits and linker calls. A worker count alone cannot establish overlap.


- The client compiles everything to AIR itself: `newLibraryWithData` keeps the app's metallib on the client, and
  `newLibraryWithSource` runs the runtime's own MTLCompilerService (it works under Darling, ~0.5 s cold). Each
  `newFunction*` / pipeline creation sends the server (message 15) a **metallib of one function, already
  specialized** (function constants resolved by the client's compiler): file format 2.4, no OS fields, triple
  `air64-apple-ios13.0.0-simulator`, producer metalfe-32023.884. The server calls `-[device newLibraryWithData:error:]`,
  `-[library setOverrideTriple:@"air64-apple-macosx10.14.0"]` (for the Mac's compiler; we only remember it),
  `-[library newFunctionWithName:]`, and for the pipeline `-[device newComputePipelineDescriptorWithSerializedData:
  deserializationContext:]` (borrowed from Metal.framework's `_MTLDevice`, it doesn't use the device) then
  `newComputePipelineStateWithDescriptor:options:reflection:error:`. So `newFunctionWithName:constantValues:` never
  reaches the server here; it is implemented anyway (the three MTLFunctionConstantValues setters are swizzled in
  metalhostd to record values).
- metal2vulkan translates this AIR (Xcode 27.1's `metal -target air64-apple-ios26.5-simulator` = air64_v28, and the
  runtime compiler's) without changes. `mtlvk survey` over the runtime's metallibs (RTX 50 profile, constants zeroed):
  MTLSimDriver 12/12 (after our fix), CoreImage 60/60 kernels, QuartzCore 141/168 (13 tile kernels need tile
  attachments, 14 fragments need framebuffer-fetch formats: both are pipeline inputs, not refusals), RenderBox 54/60,
  MercuryPoster 36/44 (7 refusals: MSL 3.2 program-scope bindings `air.global_bindings`, not implemented by the
  translator; **43/44 since stage 5**, see below).
- Translator fix (the metal2vulkan x86sim branch): a `select` between two constant globals' addresses (blob pointers)
  was refused (`Lowering(Access) NotImplemented`); MTLSimDriver's `pvrtc4` decoder does it.
- Translator fixes (Spike 3.7, same patch): `[[front_facing]]` taken as an `i8` (RenderBox's specialized
  `path_interior_fragment`), and no `uvec4` units for 16-byte leaves (a `uint4` load from a buffer bound at a
  4-aligned offset read the wrong bytes: the wallpaper's ASTC texture).
- Translator addition (stage 5, same patch): MSL 3.2 program-scope bindings. MercuryPoster declares e.g.
  `texture2d<half, sample> t [[texture(10)]]` at program scope. That becomes an `externally_initialized` addrspace(2)
  global, plus an `!air.global_bindings` entry `!{"air.global_binding", @G, <node>}`. The node is an ordinary
  entry-parameter node with index -1, and the code reads the global with a whole-value load. The ABI decoder now
  keeps these (`AirAbi::global_bindings`). A canon pass (`canon/global_binding.rs`, before SCCP) replaces each load
  with a new entry parameter, one per binding (two globals on one binding share it). From there they bind like
  ordinary arguments at the node's index. Tests: an ABI decode test and
  `tests::engine_arena::a_program_scope_buffer_binding_reads_its_bound_buffer`. MercuryPoster survey: 43/44. The
  last one, `fluidity::fragmentShader`, needs framebuffer-fetch formats, which a pipeline supplies.

## Render path (stage 5)

On the native AGX path, a render stage that needs a shader call stack for direct calls into a
Metal dynamic library can use Apple's linker at pipeline creation. The worker checks the bound
library's identity and exports and verifies that the resulting stages are self-contained. A stage that calls
nothing in it is linked alone.
[ISR2](../tests/metal/native/ISR2.md) describes the accepted layout and refusal conditions.

- Pipelines: the server borrows `_MTLDevice`'s `newRenderPipelineDescriptorWithSerializedData:` and calls
  `newRenderPipelineStateWithDescriptor:options:reflection:error:`. VKMTLDevice sends `RPS_NEW`: the vertex and
  fragment function ids, 8 colour attachments (format, blending, factors, operations, write mask), depth/stencil
  formats, raster sample count, alpha-to-coverage/one, rasterization enabled, input topology, and the vertex
  descriptor (only the layouts its attributes use). mtlvk builds metal2vulkan's `RenderPipelineDescriptor`. The
  attachment formats are what the translator gets for framebuffer fetch. Depth-stencil states: `DSS_NEW`.
- Encoders: a render encoder records into its own list. `endEncoding` sends `C_RENDER_PASS` (with the store actions
  known by then: an Unknown action becomes Store, or MultisampleResolve if there is a resolve texture), the list
  (`C_RE_*`: pipeline, vertex/fragment buffers/offsets/bytes/textures/samplers (with LOD clamps), viewport, scissor,
  cull, winding, fill, depth clip, depth bias, stencil refs, blend colour, depth-stencil state, useResource, draws
  direct/indexed/instanced/base vertex/base instance), then `C_RE_END`. mtlvk replays this on the runtime's
  `RenderCommandEncoder`. Colour/depth/stencil resolve textures are passed through.
- Textures over memory: `TEX_NEW_BUF` (buffer id + descriptor + offset + bytesPerRow + IOSurface flag) serves
  `newTextureWithDescriptor:iosurface:plane:` and `-[MTLBuffer newTextureWithDescriptor:offset:bytesPerRow:]`.
  MetalSerializer's `validateIOSurfaceDescriptor` checks `bytesPerRow % [device iosurfaceTextureAlignmentBytes]`
  (and a read-only twin). Answering 0 failed every surface ("IOSurface validation failed"), so we answer 16.

## CoreAnimation on Metal (backboardd)

`X86SIM_METAL=backboardd`: backboardd's QuartzCore finds a device and switches its render server to Metal. In a
200 s boot it created 27 render pipelines and 0 failed. They include CA's image/colour-matrix/blend fragment
shaders and the iOS 26 glass shaders (`glass_background_no_bleed_lpf`, `glass_background_sdf_no_bleed_lpf`,
`variable_blur_*`, `downsample_blur_*`). The swapchain's three full-screen BGRA IOSurfaces (from simfb, created in
backboardd) become render targets over their own pages. No command buffer failed and no selector was
unimplemented.

- Compared with the software renderer the home screen is the same, except the dock, where Metal draws the glass
  platter and the software renderer draws nothing. Text/icon anti-aliasing differs by a few levels. (Before simfb
  waited for the GPU it copied the surface at `SFBSwapchainSwapSubmit`, while the GPU was still drawing it, and
  layers were missing.)
- CA passes no fence to `SFBSwapchainSwapAddSurface` (both extra arguments are 0 in `SimDisplay::finish_update`), and
  it never uses `SFBSwapchainAcquireSurfaceFence`. On a Mac the driver orders the host's reads after the GPU's
  writes (implicit IOSurface sync). **simfb now waits for real completion.** It overrides
  `-[MTLSimCommandBuffer commit]` in its own process (backboardd) to add a completed handler to every command
  buffer. A present copies the surface once every command buffer committed before its `SwapSubmit` has completed:
  the handler runs after mtlvk's `EV_CB_DONE`, and the surface's pages then hold the result. There is no fixed
  delay. A newer present supersedes a waiting one, and a 1 s watchdog copies anyway if completions stop: simfb locks the
  surface with `kIOSurfaceLockAvoidSync`, as a Lock that waits for the GPU would hold up every display's frames. When
  the GPU then finishes that present after all (a long first draw), simfb copies it again if no newer present came
  (GitHub #309): the watchdog's copy may hold the surface's old content, or its top rows (the GPU's copy back from VRAM
  overtakes the CPU's top-down copy), and a screen that stands still presents nothing that would replace it.
- **Implicit sync for other processes.** A CPU reader's `IOSurfaceLock` waits until the GPU work counted for the
  surface before it is done, however long that takes (host/iosurfaced/surf_work.h, docs/protocols/IOSURFACE.md).
  That is for work at the GPU. A committed command buffer can be stuck behind one that was enqueued before it and is
  not committed yet, or wait for an event, and the thread that would go on with that may be the one in the Lock: for
  such work a Lock waits one second at most. metalhostd knows which is which, as every signal passes through it
  (host/metalhostd/vkmtl_runs.h); a wait whose signal is in a command buffer on its way counts as on its way too.
  Such work also ends with its app. metalhostd serves every app and lives on when one is killed, crashes or exits; the
  app's connection ends then, and with it the app's command buffers that have not reached the GPU
  (host/metalhostd/vkmtl_client.h, `VKMTL_QUEUE_ABANDON`): from the wait on nothing in them runs, no signal after it
  lands, and their counts go. What is at the GPU is finished, a command buffer's part before its wait too. An event keeps
  the value it has, so another process's command buffer that waits for a signal of the app's stays, as before. Where
  MTLSimImplementation is part of the shared cache (tvOS, watchOS) metalhostd cannot tell the connections apart, and
  such a command buffer still stays for good.
  metalhostd counts a command buffer from its commit, before it answers "scheduled"; backboardd's simfb also counts
  the surfaces its command buffers render to (the render passes' attachments) from backboardd's own commit until the
  completion reaches it, since backboardd answers a screenshot request (`CARenderServerRenderDisplay`, which
  XCUIScreen's screenshots and UIKit's snapshots use) without waiting for the GPU and the reader's lock could
  otherwise beat the commit to metalhostd.
- **Backpressure.** `SFBSwapchainSwapBegin` waits until fewer than `SIMFB_MAX_INFLIGHT` of the display's
  presents still wait for the GPU, at most `SIMFB_BEGIN_WAIT_MS` (default 1000; 0 in either turns it off). On Apple's
  simulator the render server cannot start a frame before a swapchain surface is free; without the wait backboardd
  encoded frames as fast as the CPU went, and on a slow GPU (an AMD iGPU drawing an iPad's 1640x2360 frames) the
  queue grew to about 0.5 s of work, which was the lag. Measured there: submit-to-shown worst case 371-578 ms before,
  27 ms after.
  The limit defaults to 1. It rises to 2 when the display has dma-buf viewers and all participate in the
  [release gate](protocols/SIMFB.md#zero-copy-dma-buf-scanout).
- CA renders only damaged regions into each of the 3 swapchain buffers (its display object
  keeps one damage shape per buffer). That only works because our textures alias the surfaces' pages: what the GPU wrote last time
  is still there.
- Checked with interaction through x86Sim's touch input: app launches, scrolling, page swipes, home button, typing,
  repeated launch/scroll/swipe cycles.
- Settings' row icons draw with Metal. With software rendering they stay gray placeholders (iconservicesagent has
  no Core Image context without a Metal device, see the top of this file), which is why mksimdevice always gives
  iconservicesagent Metal.

## Robustness (mtlvk missing or dying)

- At boot: the boot runs in software if mtlvk doesn't start. If metalhostd starts without mtlvk, it stays in
  *refusing* mode: it holds the service names but refuses every client's first message, so MTLSimDriver reports no
  device and processes render in software. It probes for mtlvk every 10 s and exits when it is back, so that
  launchd's next instance serves again.
- mtlvk dies while the phone runs: for a phone of the launcher, the boot's watch (`boot/mtlvk.rs` `watch`,
  `A64_MTLVK_WATCH=0` off) starts a new one on the same socket. For a native phone, `tools/native/mtlvk-watch.sh` does
  that (docs/NATIVE.md, "mtlvk startup and caches"). metalhostd exits, from the main queue (an `_exit` from the reader
  thread crashed darlingserver). Tested once, on a PC with a phone of the launcher: the home screen came back about 20 s
  later, drawn in software, without the wallpaper and the glass dock, and touch still worked. Processes that started
  without Metal stay without it until they restart, even after mtlvk is back. This is no promise for other phones, native
  ones with Metal least of all: see the next point.
- A process that outlived its metalhostd notices only at its next message, which the new metalhostd refuses. If it waits
  for the answer, MTLSimDriver aborts it ("Connection to SimMetalHost ... was lost"). If the message has no answer
  (`submitCommandBuffer`), it learns nothing and waits forever: seen on an M3 Pro, where backboardd sent one first and the
  screen was frozen. So metalhostd ends the sender of such a message itself (`refuse` in `metalhostd.m`). Either way
  launchd starts backboardd again, the home screen starts anew, and open apps are gone.
  Only `deleteObject` ends nobody: it is dropped, and the connection stays open for what the process sent after it.
  tvOS and watchOS have no such guard while metalhostd serves: there the screen can freeze.

## Wallpaper (MercuryPosterExtension)

- It decodes its ASTC textures with MTLSimDriver's `astc` compute kernel into RGBA8 textures with 3 mips, makes
  texture views of them, and renders the `space::*` cylinder/arc/background pipelines plus `VariableBlurrer`.
- Texture views (`VKMTL_TEX_VIEW` = 22, all three `newTextureViewWithPixelFormat:` variants) were missing and left
  the planet black.
- It crash-looped making its snapshot until Darling's commpage got its cache-line bits (vImage computed rowBytes 0).
- Its speckle and magenta rim came from one ASTC texture: MTLSimDriver's `astc` kernel reads `uint4` blocks
  from a KTX mip bound at a 4-aligned offset, and the translator's `uvec4` view dropped the bind residual's low
  bits. 16-byte leaves now use four aligned words (`memory/leaf.rs`). Now it matches a Mac.

## metal2vulkan's runtime (metal2vulkan-runtime 0.2)

Upstream replaced its runtime on 2026-11-20 (metal2vulkan-runtime 0.2, the former metal2vulkan-rt); mtlvk has run on
it since 2026-11-23 (`linux/mtlvk/Cargo.toml` takes the crate from `external/metal2vulkan`). What that means for mtlvk:

- **Device**: an `Instance`, a physical device above the runtime's floor chosen as [GPU selection](#gpu-selection)
  says, `Device::new`. Lowerings and the pipeline cache live in `pipeline_cache_dir`:
  `$XDG_CACHE_HOME/metal2vulkan-rt` (`MTLVK_PIPELINE_CACHE=<dir>`, `0` for none; `MTLVK_PIPELINE_CACHE_MB` caps the
  lowerings, default 128). The registryID is Vulkan's vendor << 32 | device id.
- **Indices**: textures and samplers sit at set-1 indices the consumer chooses. mtlvk grants both whole ranges and
  hands them out process-wide (one device for every phone), a released index again only after 5 s; constexpr
  samplers keep the index their state words took first. Sampler states are shared by descriptor across every
  connection (issue #295): Metal sampler objects with equal `SAMPLER_NEW` descriptors (all that reaches the GPU; the
  label and `supportArgumentBuffers` stay in metalhostd) are one runtime state at one index with one
  `gpuResourceID`, freed with the last object or its connection. One index per object ran the 3,999 out at ~31
  phones on one mtlvk. The indices in use go to `<socket>.state`, mtlvk.log's connect/close lines and
  `x86sim limits` (`usage.gpu_helpers`), which refuses a boot while a class has less than 5% free.
- **Memory**: blocks. A guest memfd mapping is one `import_host_memory` block; mtlvk's own buffers (mirrors, copies,
  staging) are Shared blocks. The VRAM proxy of a large IOSurface render target is filled from the surface's buffer
  once and copied back straight into it (`copy_from_texture_to_buffer`) after each command buffer that wrote it.
- **Old runtime knobs gone**: `MTLVK_RAYTRACING` (the runtime enables no ray tracing), `METAL2VULKAN_QUEUES` (one
  VkQueue), `MTLVK_MEMO_MB` (the runtime keeps 1,024 compiled contents), `MTLVK_TRIM_IDLE` (no spare command or
  descriptor pools to trim; NVIDIA's command memory stayed at 21 MB through a boot and nine apps).
- **x86Sim's runtime addition**: `Device::forget_idle_contents`, called by mtlvk's trim thread every
  `MTLVK_TRIM_EVERY` s for contents unused `MTLVK_PIPELINE_IDLE` s (default 300) that no live state holds (an ended
  app's pipelines).
- **Gaps**: kernels past the runtime's stage bound need a helper process (`serve_stage`) mtlvk does not run yet: such
  a compute pipeline fails and its dispatches are skipped (none met on the Duo's boot and nine apps). `MTLVK_MEMSTATS`
  prints the runtime's `Gauges` in place of the old spare counts and pipeline census.

## Next and known gaps

- Device builds' shaders (simshim, docs/WORKAROUNDS.md): a device-built metallib is retargeted to the simulator
  triple, and MTLCompiler lets fragment functions read colour attachments. Duolingo's Rive views draw with both.
  Metal orders a fragment's read of a colour attachment (framebuffer fetch, `[[color(n)]]`) after every earlier
  fragment at its pixel, the earlier triangles of the same draw included (as Apple GPUs do in tile memory).
  metal2vulkan orders it after earlier draws on every device, and within a draw on these devices:
  - local reads (`VK_KHR_dynamic_rendering_local_read`; run on an RTX 5090, a RADV iGPU and lavapipe, and listed by
    ANV's profiles too): the read goes in place
    through an input attachment, and a point, line or triangle list draw, direct or indexed, of at most 65,536
    primitives is drawn one primitive at a time with a by-region barrier between them (the same on a device without
    the attachment feedback loop, through render pass objects);
  - coherent tile-image reads (`VK_EXT_shader_tile_image`, none of the devices we have tested): ordered by the hardware.

  What stays unordered within one draw (`Metrics::unordered_fetch_draws` counts it): strips, indirect draws,
  indirect command buffers, mesh and patch draws, a pipeline that reads `[[primitive_id]]` (or the draw's base
  vertex without indices, or its base instance with more than one instance), draws past 65,536 primitives, fetches of
  colour 4 and up, and a multisampled pass on lavapipe (no local reads of multisampled attachments). Each split
  triangle costs about 0.75 µs of GPU time on an RTX 5090 and 4 µs on a Radeon iGPU (RADV): 3,600 overlapping
  triangles over 256x256 took 2.9 ms and 20 ms against 0.2 ms and 5.7 ms drawn whole. Rive's raster-ordering fills
  (Duolingo) are list draws of a few thousand triangles, so they are expected to draw as on Apple's GPUs (not yet run
  in x86Sim with this runtime).
- Mesh pipelines from simulator clients: libsimshim carries them and the encoder's object and mesh calls
  (tests/metal/native/mesh_tess.md, "The simulator client"); what it cannot carry fails the command buffer by name. A mesh
  pipeline mtlvk refuses is nil with the reason, on native AGX too: there it is compiled and imported once when it is
  made, so what Apple's compiler, our import of its code or the driver refuses is its NSError. What the driver knows
  without the compiler comes first: on an M5 an object function where the kernel's driver has no task mesh storage, and a stated
  `payloadMemoryLength` past the device's limit. A draw still fails its command buffer for threadgroups larger than the
  functions were compiled for. A mesh pipeline for more than two views (`maxVertexAmplificationCount`) is refused when it
  is made.
- Vertex amplification: the simulator's device answers NO to `supportsVertexAmplificationCount:2`, as Apple's does; Metal
  ends an app that makes a pipeline for 2 views, and Apple's client never passes an encoder's count on. libsimshim carries
  it (`VKMTL_CARRY_AMPLIFY`): 2 views draw 2, with a mesh or patch draw too, and more fail the command buffer by name. So
  does a draw for 2 with a function that reads `[[amplification_count]]`, or `[[amplification_id]]` anywhere but in an
  ordinary draw's vertex function.
- A texture around another process's surface (`newSharedTextureWithHandle:`) takes the format of the surface's pixels, and
  a format metalhostd does not know is refused by name. Untested: the simulator's device does not have the method, so no
  app reaches it.
- Tessellation and tile pipelines run only on the native AGX build; the translation build refuses tile pipelines by name. On
  the translation build's profile Metal ends an app that makes a tessellated pipeline ("maxTessellationFactor(16) must be <= 0").
- Partly: heaps hand out ordinary buffers and textures (their sizes are bookkeeping; `useHeap` is only logged).
  Indirect draws, viewport and
  scissor arrays (up to 16) and `newSharedEventHandle` are implemented.
- Assumed: `encodeWaitForEvent:value:timeout:` is not in Apple's headers. The simulator's command buffer has it, with a
  32-bit number for the timeout: that is what the Objective-C runtime answers for the method in a running app
  (`method_getTypeEncoding`: `v36@0:8@16Q24I32`; `sync/event_wait_gives_up` prints it). metalhostd takes the number as
  milliseconds, as Metal's other timeouts are, and never waits longer than 5 minutes, 0 and 0xffffffff included, so a
  wrong unit cannot hang. Past the limit the command buffer ends with `MTLCommandBufferErrorTimeout`: what came before
  the wait has run, nothing after it runs, its later signals never land, and its queue goes on. Another queue that waits
  for one of those signals keeps waiting, unless it has a limit too. metalhostd logs the first number it is given ("first
  timeout") and every wait that gives up, with the limit used. No app on the test phone has used it so far.
- A shared event handle whose event is unknown (its owner is gone, or the port is no event's) gives nil and a log line,
  where it once gave a new event that nobody signals. A command buffer that signals nil still runs, and the signal is
  dropped with a log line, as nobody can hear it. One that waits for nil fails, as its value never comes.
- Private-storage buffers are host memory (shared) for now; Private textures are real device-local images.
- One mtlvk thread per connection executes requests in order; replies to sync calls wait behind earlier async work.
- Known issue (translation build): a shader that stores a texture handle into an argument buffer (`a.t = t`) gets no
  pipeline. metal2vulkan does not translate the store; the app gets nil and an NSError that names the function and
  "HandleUse", not a wrong result. Textures set through an argument encoder and buffer addresses the app writes itself
  (`gpuAddress`) work. mtlprobe run as an app fails "argument buffers tier 2: pipelines" for it
  (`ab_write`) and does not run the checks after it; as a system process it sees tier 1 and skips the test.
- Compute gaps: Metal 3's binary archives; private buffers live in host memory. Argument encoders write the shader's struct layout (GPU addresses, resource IDs); indirect dispatch
  and `setStageInRegion` work. (A texture's `gpuResourceID` is the runtime's resource ID.)
- On the CPU renderer (lavapipe, Mesa 26.2.5 with LLVM 20.1.2) a mesh shader that culls can end mtlvk: LLVM aborts the process
  as it compiles the shader ("LLVM ERROR: Cannot emit physreg copy instruction"; suite cases modern_mesh_cull_all,
  modern_mesh_cull_odd_multi_tg, modern_mesh_fragment_attrs, modern_mesh_primitive_cull and modern_object_cull). They pass on
  native AGX (M5).
- visionOS is **untested, on every build**: no visionOS runtime was at hand.
- The translation build on a GPU without `VK_EXT_shader_stencil_export` (NVIDIA) draws a fragment function that writes
  `[[stencil]]` once per stencil bit. The runtime refuses two cases of it:
  1. the function writes a colour beside the stencil: the pipeline is nil with the reason;
  2. the stencil compare is not Always or Never: the draw fails its command buffer with the reason.

  A visibility query counts such a draw's samples once (row 1 below).

  The known symptom is from November 2026: visionOS's backboardd makes such a draw in every frame, its command buffers
  failed, and the Home View's icons went black. The runtime did not draw by bits then; whether that pipeline is one of
  the first two cases is not known. Native AGX has the stencil output itself (suite case modern_stencil_feedback, M5).

### Known gaps in what an app is told

Places where a call succeeds, or answers, without the effect or the value a device gives, from the audit of
2026-12-22. "Logged" ones say `known gap: ...` once a process, or name the call they refuse.

| # | What an app sees | State |
|---|---|---|
| 1 | Occlusion queries (`setVisibilityResultMode:offset:`) read 65536 everywhere | Fixed: the number of samples in counting mode, whatever comes between the draws (a barrier, a tile function), also at an offset that is set again in the pass or by another encoder of the same pass (of one `MTLParallelRenderCommandEncoder`, or of a suspended and resumed Metal 4 pass), and `MTLVisibilityResultTypeAccumulate` adds to what the buffer holds, as an Apple M3 Max does. **Still different**: a boolean result is the number of samples where a device writes 1 (Apple promises any non-zero value) |
| 2 | `recommendedMaxWorkingSetSize` was 0 | Fixed: mtlvk's value, through the carry handshake: the GPU's largest local memory heap, and at most three quarters of the phone's memory limit (`linux/mtlvk/src/limits.rs`) |
| 3 | `allocatedSize` of buffers, textures and heaps and the device's `currentAllocatedSize` were 0 | Fixed for user apps: `simshim_sizes.c` |
| 4 | A refused render or compute pipeline was a state whose draws and dispatches did nothing (translation build) | Fixed: nil with the reason; a refused draw fails its command buffer with the reason, as on native AGX. An app that draws or dispatches with nil all the same fails that command buffer; it no longer ends metalhostd, and Metal for every app (`vk_segments`, vkmtl.m) |
| 5 | A sampler's `reductionMode` and `lodBias` were dropped | Fixed where the GPU has them ("Sampler LOD bias and reduction") |
| 6 | A refused mesh pipeline quit mtlvk on native AGX, and was a state whose draws failed the command buffer on the translation build | Fixed: nil with the reason |
| 7 | A shared event from a port metalhostd does not know was a new event nobody signals | Fixed: nil, logged |
| 8 | A wait for an event with a timeout never timed out | Fixed: the command buffer ends with `MTLCommandBufferErrorTimeout` |
| 9 | Vertex amplification past 2 views dropped the rest | Fixed: the command buffer fails by name |
| 10 | A shared texture over another process's surface was always BGRA8 | Fixed: the surface's format, or refused by name |
| 11 | `setPurgeableState:` of a texture always answered Empty (its contents are lost), so an app that keeps textures it may lose drew them anew every time | Fixed for user apps: the state from before the call, by the rule of an Apple M3 Max, also for heaps and for what cannot be purged by itself (a heap's resource, a small buffer): `simshim_sizes.c`. Nothing is ever purged, which Metal allows; memory of an Empty object stays taken |
| 12 | A failed command buffer's error had the code Internal (or Timeout) whatever happened, no reason, and with `errorOptions` never an encoder at fault | Fixed: "What a failed command buffer says" below. Its `logs` are nil, as Metal answers them where no validation layer runs |
| 13 | Counter sample buffers attached to a pass | The device lists no counter set, so an app has nothing to make a sample buffer of. `supportsCounterSampling:` still answers YES for the draw, dispatch and blit points: that is Apple's simulator client, nothing of ours answers it, and an app that asks only that is misled (coverage: device/counters, CLIENT). Metal 4 timestamp heaps work |
| 14 | Shader reflection: a tile pipeline's was nil, a Metal 4 pipeline state's `reflection` too, and `reflectionForFunctionWithName:` of a library ended the app | Fixed (`simshim_reflect.m`), and the alignment of a buffer in the `constant` address space is that of its type, at least 4, as on an Apple GPU (it was at least 256). The reflection of every other pipeline, and a function's `vertexAttributes`, `stageInputAttributes` and `functionConstantsDictionary`, Metal makes in the app's process; metalhostd's own function objects still answer nil, with a log line (coverage: reflect/*) |
| 15 | Heap sizes were a guess (no mip levels, samples or cube faces) and `usedSize` only grew | Fixed: the texels' size in whole pages, given back when a resource is freed or made aliasable. A full heap still hands out resources, each with memory of its own |
| 16 | A Metal 4 command allocator's `allocatedSize` is 0 | **Open**, logged |
| 17 | Viewports and scissor rectangles past 16 are dropped | **Open** (16 is Metal's limit, which its validation holds an app to) |
| 18 | A render encoder's `tileWidth` and `tileHeight` are 0, and so is a tile pipeline's `maxTotalThreadsPerThreadgroup` | Fixed for the encoders of Metal 3 and Metal 4: the descriptor's size, or 32x32 where a pixel holds at most 32 bytes and 16x16 above that, and the pass has that tile (tests/metal/native/tile_client.md; coverage: unbound/tile_nil_after_one, render/tile_size). `maxTotalThreadsPerThreadgroup` is **open** |
| 19 | On native AGX, a pipeline that Apple's compiler or our import of its code refuses | **Open**, refused by name, as nil or at the first draw. Known: a kernel with two or more linked functions that never calls through its table, more than three tables in a kernel, a table beside textures in a fragment (tests/metal/native/function_tables.md), and a fragment that Apple's compiler makes for two runs (a long one that discards or writes a sample mask) with an instruction the driver's join does not know. Fixed, and right on an M3 Pro and an M5 Pro: a mesh pipeline without a colour output, which needs a driver that accepts `MZ` (suite cases mesh_shadow_*), render/fragment_function_table, render/fragment_add_binary_functions, compute/stitched_library, and mtl4/independent_binary_function, which needs a driver that accepts `CP`. Fixed, and right on an M5 Pro: mesh pipelines whose object threadgroup has one or two threads (suite cases mesh_object_counts_1 and mesh_object_counts_2; mtlprobe's `feat_mesh` and `probe_ms` haven't run there), which need a driver that accepts `OT1` |
| 20 | Shader logging: a function that calls `os_log`, compiled with `enableLogging` | **Open**. The translation build refuses the pipeline by name, so no message is lost unnoticed; without `enableLogging`, the default, Apple's compiler leaves the calls out, as for a device. Not tried on native AGX (coverage: sync/shader_log). `MTL4CommandBufferOptions.logState` is ignored with a log line |

Without an effect by design, and right as they are: fences (mtlvk orders by what commands touch),
`optimizeContentsFor...` and `synchronizeResource:` (one memory), debug groups, and the stages of `useResource:` and
`useHeap:` (every stage).

### What a failed command buffer says

Apple's simulator gives an app the domain and the code of a command buffer's error and nothing else, and its code in
metalhostd ends the process, and Metal for every app, on any code but Internal and Timeout. So the rest goes beside it:

1. mtlvk's `VKMTL_EV_CB_DONE` has Metal's code, the number of the command that failed and the reason in words
   (`linux/mtlvk/src/conn/failed.rs`).
2. metalhostd knows which commands came from which encoder. It writes a record to the buffer it shares with the command
   buffer's app, before the command buffer completes (`VKMTL_CARRY_FAILURES`, vkmtl_proto.h).
3. libsimshim finds the record by the command buffer's GPU times, which the client has in mach ticks (24 MHz on a Mac, 1 ns
   on an x86 host: `vkmtl_failtime.h`), and makes the app's error of it (`simshim_carry.m`).

| What an app reads | What it gets |
|---|---|
| `error.code` | OutOfMemory (8), InvalidResource (9: a blit of a memoryless texture) and Timeout (2) as on a device; Internal (1) for everything that is refused by name |
| `error.localizedDescription` | the name of the code, then `(isim: ` and the reason |
| `GPUStartTime`, `GPUEndTime` | positive and in order, also where nothing ran |
| `MTLCommandBufferEncoderInfoErrorKey`, with `errorOptions` EncoderExecutionStatus | Metal's own list: it follows the encoders by small blits around each and works out completed, affected or pending. The encoder that metalhostd knows to be at fault is Faulted. Where the two count different encoders, none is, but for a draw or a dispatch without a pipeline, at which metalhostd stops counting (`vkmtl_fault.h`) |

A blit of a memoryless texture ends in the app (`simshim_blit.m`): the client tells metalhostd of a Private texture, so mtlvk
never sees one. **Still different**: a draw or a dispatch that reads a memoryless texture, `useResource:` of one and a resolve
into one end with InvalidResource on a device and complete here. Another failure of the same command buffer goes first; then
only its own record names an encoder.

A Metal 4 commit's feedback has the same error in Metal 4's own domain and codes (`MTL4CommandQueueErrorDomain`), with the
command buffer's error under `NSUnderlyingErrorKey`. A record goes to the app
of its command buffer alone (`vkmtl_client.h`), which finds it by the times. On tvOS and watchOS metalhostd does not see
which connection is whose, so there nobody is told, and the reason is in its log only. Where an app on an
iPhone or a Vision Pro is not told, metalhostd's log says so ("is not told why its command buffer failed"). A plain error
without that line is a record the app did not find.

The buffer a record goes to is the app's memory, so metalhostd reads the app's header once and keeps what it decided
(`vkmtl_carry.h`).

A visible function table that is bound after its pipeline state is gone fails the command buffer. What a device does with one
is not known.

What ran differs from a device. A command buffer with a refused command runs nothing, so its other encoders are pending.
Where it executes indirect commands that the GPU encoded, or changes a sparse mapping, the work before that has run by
then and is completed; if that work failed, nothing after it runs, and the encoder after it is not the one at fault.
One that ends with InvalidResource runs all its other commands, so its other encoders are completed; an M3 Max drops
them back to the last event signal before the failing encoder (metal2vulkan's docs/API.md).
