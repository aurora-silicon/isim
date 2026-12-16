# isim native: the iOS simulator runtime on arm64 Linux, without a JIT

isim runs Apple's arm64 iOS simulator runtime (iOS 27.3, 24C64) on Apple-silicon Macs running Linux. The
simulator's code runs **natively** on the CPU. Darling supplies the Darwin side and the Linux GPU supplies Metal.
CPU execution needs no dynarmic, arm64jit, AOT cache or CPU translation.
The x86_64 setup this repo grew out of (x86Sim: the same runtime on x86_64 Linux through a JIT) still builds and
runs unchanged on x86_64 hosts. Everything here is about aarch64 hosts with 16 KiB pages.

SpringBoard boots to Home on M3 Pro with Metal through metalhostd and mtlvk. The default path translates
AIR to SPIR-V. The [private Borealis experiment](../tests/metal/native/README.md) runs selected Apple-compiled
AGX shaders directly and refuses unsupported pipelines. With translation disabled, the M3 Pro boot
creates `Vfx/Xc` and stops at `VfxXg/Xgc` before Home.

## Quick start

After a build (`tools/native/build.sh`, see "Building and running"), on the aarch64 Mac:

```sh
tools/native/isim doctor                    # what is missing: Darling, holder, runtime, Vulkan, audio muted, disk
tools/native/isim boot                      # warm boot of ~/isim-native/devices/iphone (made from the golden if new)
tools/native/isim view                      # the device in a window: mouse = touch, keyboard, Home/Lock/rotate keys
tools/native/isim dev watch                 # build, install, launch tools/native/apps/hello, again on every save
tools/native/isim stop
```

`ln -s "$PWD/tools/native/isim" ~/.local/bin/isim` puts it on the PATH. "The isim command" lists the rest.

## Layout

```
 Linux (aarch64, 16 KiB pages)                     Darling (rootless: user + mount namespace)
 ─────────────────────────────                     ──────────────────────────────────────────
 tools/native/darling-holder.sh ──nsenter──►  /opt/isim/darling (the DESTDIR install, bind-mounted)
                                               mldr ─► Darling's arm64 dyld ─► runtime usr/lib/dyld_sim
                                                      (DYLD_ROOT_PATH = RuntimeRoot)
                                                      ─► dyld_sim_shared_cache_arm64{,.01..} at 0x1C0000000
                                                      the cache's libsystem_sim_*_host link Darling's own
                                                      libsystem_kernel / platform / pthread
 darlingserver (Mach IPC, VM, memfds)        ◄────── every Darwin process (RPC)
 mtlvk (Vulkan: Honeykrisp) ◄── AF_UNIX ──────────── metalhostd (MTLSimDriver host side, launchd_sim job)
 SimFramebuffer ring  <dev>/simfb.ring ◄──────────── backboardd + SimFramebuffer.framework (host/simfb)
 simfb2png.py, isim-view, launcher readers           launchd_sim ◄─ simhost-arm64 ◄─ boot.sh
                                                     every job: DYLD_INSERT_LIBRARIES = libsimshim (+ simaudio)
```

## Loading: Darling's dyld, then dyld_sim

Darling's arm64 dyld sees `DYLD_ROOT_PATH` and hands each simulator process to the runtime's own `dyld_sim`
(`useSimulatorDyld`). dyld_sim maps the simulator shared cache and runs Apple's code as is. Inside the cache, the
`libsystem_sim_{kernel,platform,pthread}_host` dylibs link Darling's host libsystem, so system calls, Mach traps
and pthreads go through Darling the same way as for a macOS binary under Darling. Apple's arm64 code runs
directly. The x86Sim JIT, with its stub dylibs and signature hooks, is not involved. In mldr, the arm64host
re-exec is `#ifdef __x86_64__`, so it is compiled out.

The environment a simulator process needs (tools/native/mkdev.py writes it into `sim.env`, `boot.sh` and
launchd_sim's bootstrap plist):
- `DYLD_ROOT_PATH`, `DYLD_SHARED_CACHE_DIR=<RuntimeRoot>/System/Library/Caches/com.apple.dyld/`.
- `SIMULATOR_ROOT` and `IPHONE_SIMULATOR_ROOT`. Without `SIMULATOR_ROOT`, libsystem_featureflags traps:
  "BUG IN CLIENT OF LIBFEATUREFLAGS: No SIMULATOR_ROOT", and Swift/Foundation exit with 133.
- The CoreSimulator variables: `SIMULATOR_RUNTIME_VERSION`/`_BUILD_VERSION`, `SIMULATOR_UDID`, `_MODEL_IDENTIFIER`,
  `_MAINSCREEN_*`, `SIMULATOR_CAPABILITIES`, `HOME`/`CFFIXED_USER_HOME`/`TMPDIR`, and so on.

### What native needed, in the order it came up

| # | Symptom | Cause | Fix |
|---|---|---|---|
| 1 | "Library not loaded: /usr/lib/libSystem.B.dylib … incompatible platform" | dyld_sim silently skipped the shared cache. Its `F_ADDFILESIGS_RETURN` / `_FOR_DYLD_SIM` fcntl must report coverage up to the cache's code signature, which darlingserver can't parse | The isim-darling-xnu fork answers `F_ADDFILESIGS*` itself and covers the file up to its signature blob |
| 2 | SIGSEGV in dyld_sim right after `mrs Xt, TPIDRRO_EL0` | On Linux that register reads 0, but Darwin keeps its TSD base there | dyld 5a19fd7a: dyld's mmap slot is wrapped by `simMmap`, and dyld_sim's own segments are rewritten. Darwin TSD reads become `mrs tpidr_el0; ldr <native slot>`, lone reads become a UDF trap that is emulated, and CPU-number reads become rseq loads |
| 3 | Every sim process spent 0.5 s starting | 95% of samples were in `simScanSites`, which scanned the 1.5 GB of cache text in every process | dyld 67b222b9: sites are recorded per mapping in `/private/var/db/dyld/isim-tsd/<cacheUUID>-<fileoff>-<size>` and checked, not rescanned. Only pages that hold a site are made writable. The key includes the size because dyld_sim also maps 0x4000-byte probes at offset 0 |
| 4 | dyld_sim TSD reads still trapped | dyld_sim masks with `and x8, x8, #0xfffffffffff8` (imms 44), not `#~7` | dyld 7d37250c accepts N=1, immr=61, imms 44..60 |
| 5 | launchd_sim SIGTRAP: "BUG IN LIBDISPATCH: QoS Maintenance support required" | Upstream Darling's `bsdthread_register` reports no workqueue features. Darling's own libdispatch has that check removed, but Apple's sim libdispatch does not | The forks' `isim` branches: workqueue features plus XNU-style async kevent workqueues for "foreign libSystem" processes (`darling_foreign_libsystem()`), and about 180 other runtime fixes from x86Sim. Their x86_64-only parts build for aarch64 with xnu 5f8563d9 |
| 6 | darlingserver abort after "simhost: sent service port" | `bank.c:1093` asserts `ba_thread_group != NULL`, but Darling has no thread groups | darlingserver ad949be |
| 7 | backboardd showed no frames: "failed to query region 0xffff3c08c000 … Failed to decode shmem" | `dtape_region_lookup` cut user addresses off at the x86 limit 0x800000000000, but arm64 Linux user VAs reach 2^48 | darlingserver 0503cda (`DTAPE_USER_VA_END`, also used for `map->max_offset`) |
| 8 | SpringBoard SIGTRAP every ~23 s | sqlite checks each FTS tokenizer pointer with `mincore(ptr, 8)` and runs `brk #1` on failure. A 4 KiB-aligned mincore gets EINVAL on 16 KiB pages | xnu 17610576 aligns to `vm_page_size` and retries at 16K/64K |
| 9 | The boot overlay stayed up for ~2.5 min ("Accessibility ready in 52 s") | libAccessibility checks `geteuid() == 0`, and Darling returns euid 0. That sent backboardd's main thread into an AX IPC to its own blocked AX server, which then timed out | simshim (be2fc96f): a dyld interpose of `geteuid` returns 501 for callers inside libAccessibility's `__TEXT` and for fileproviderd. It replaces the JIT's `h_geteuid` hook |
| 10 | Shims made raw `svc` calls with x86_64 Linux syscall numbers | Under the JIT the host was x86_64 | `host: map Linux syscall numbers to arm64` (8f78e4b3): a runtime probe picks the arm64 numbers (gettid, memfd_create, ftruncate, …) in simfb, openurl, fseventsd, bluetoothsim and simshim_net |

### 16 KiB pages

Darwin arm64 already uses 16 KiB pages, but a few places assumed 4 KiB pages from the x86_64 host:

| Where | Fix |
|---|---|
| darlingserver: guest memfd imports (syscall 599, zero-copy Metal buffers), region compare at 4 KiB offsets, frozen-copy copyout over 4 KiB-multiple destinations | darlingserver ca43a6fe rounds by the host page |
| `hw.pagesize` sysctl was hard-coded to 4096 (getpagesize()/sysconf in guests) | xnu 2f095ad5 answers `vm_page_size` |
| `mincore` alignment | xnu 17610576 |
| mtlvk host-pointer import: Honeykrisp's `minImportedHostPointerAlignment` is 0x4000, so 4 KiB-multiple buffers were mirrored | mtlvk (319a4541) takes the page size from sysconf and maps and imports by max(page, import alignment) when the memfd covers it |
| simfb ring slots: the `MADV_REMOVE` trim got EINVAL | simfb (7abb15af) trims inward to whole host pages, learning the granule on EINVAL |
| 4 KiB-aligned `mprotect` in the simshim, metalhostd and vkmtl code patches | 38bc2244: `shim_patch_bytes` does a host-page mprotect, then write, then R-X, then `sys_icache_invalidate` |

These Darling fixes are on the forks' `isim-native` branches. The isim-darling `isim-native` commit that
`external/darling` pins also pins those branches (docs/REPOS.md lists the SHAs), so a plain submodule update gets
them all. isim-darling 9f29f870 builds `sourcekitdInProc` only when the toolchain has an x86_64 slice, which an
aarch64 configure needs.

## Rootless Darling

Stock Darling installs `bin/darling` setuid root. isim installs nothing system-wide and needs no root:

- Darling is configured with the prefix `/opt/isim/darling` and installed with `DESTDIR=$ISIM_WORK/dinst`.
- `tools/native/darling-holder.sh` starts one holder process with `setsid unshare -r -m`. The holder
  bind-mounts `dinst/opt` at `/opt` inside its new user and mount namespace, writes its pid to
  `$ISIM_RUN/userns.pid`, and sleeps. It closes inherited fds first, so a caller's pipe is never held open.
- Each call joins the holder with `nsenter --preserve-credentials -t <pid> -U -m` and runs
  `/opt/isim/darling/bin/darling "$@"`. That is Darling's own launcher, which now runs as "root" inside the
  namespace. A `flock` serializes holder start-up. `DPREFIX` defaults to `$ISIM_WORK/dprefix`.
- `ISIM_DARLING_TREE`, `ISIM_RUN` and `DPREFIX` select another install, holder and prefix, so two Darling trees
  can run side by side, as on m3 with `darling` and `darling-isim`.
- The host filesystem is at `/Volumes/SystemRoot` inside Darling. Every path that mkdev.py hands to Darling is
  the host path under that prefix.

The host only needs unprivileged user namespaces (`unshare -r -m true` must work).

## Graphics, display and input

```
 iOS sim process (Darling, arm64 Mach-O)                        Linux host (native ELF)
 UIKit/CoreAnimation ──Metal──► MTLSimDriver (Apple's)
                                 │ XPC com.apple.metal.simulator[.<proc>]
                                 ▼
                           metalhostd (host/metalhostd + vkmtl.m)
                                 │ AF_UNIX $X86SIM_MTLVK_SOCKET ─────────► mtlvk (linux/mtlvk, metal2vulkan:
                                                                           AIR→SPIR-V, Vulkan, memfd import of
                                                                           guest memory via syscall 599)
 IOSurfaces across processes: iosurfaced (com.apple.IOSurface.Remote)
 backboardd ── SimFramebuffer.framework (host/simfb): each swap copies BGRA into <dev>/simfb.ring ──► readers
 backboardd ── SimulatorHID (host/simhid, or Apple's + host/indigohid) ◄── taps/keys from the launcher
```

- **Who renders:** CoreAnimation renders in backboardd, and apps render their own layers. With Metal, every
  process gets a device through metalhostd → mtlvk. Without Metal (`ISIM_METAL` unset), CoreAnimation uses its
  CPU renderer.
- **simfb doesn't need the GPU:** it receives the final IOSurface from backboardd's display pipeline. A home
  screen needs only launchd_sim, backboardd, SpringBoard and simfb. Metal improves speed and compatibility.
- **Screenshots:** `tools/native/simfb2png.py <dev>/simfb.ring out.png --wait 60 --info` (stdlib only). The reader
  moves the ring's `want_ns` ahead so simfb keeps publishing. The launcher's ring readers (screenshot, viewer,
  serve) read the same layout (docs/protocols/SIMFB.md).
- **Metal on the device:** `ISIM_METAL=all` at device creation adds the `com.x86sim.metalhostd` job (MachServices
  `com.apple.metal.simulator[.<proc>]`). `build.sh boot` starts mtlvk on `<dev>/mtlvk.sock`. metalhostd reaches it
  with Linux syscalls, so the socket is a host path.

The x86Sim JIT patched some guest code by signature at load time. Natively there is no such hook point, so each
patch is either unnecessary or done in libsimshim, which `DYLD_INSERT_LIBRARIES` brings into every job. The
native patches only switch on when libsimshim detects it is running natively:

| JIT patch | Native |
|---|---|
| BackBoardServices `-[_BKSHIDUISensorOverseer _connectionLock_connectToRemoteServiceIfNeeded]` → nil (a race that aborted SpringBoard with "we must have a remote target") | libsimshim: a masked signature scan when the image loads, a prologue check, then `mov x0, #0; ret`. `X86SIM_A64_UISENSOR=1` turns it off |
| RenderBox ImageProvider GPU wait raised from 2000 to 30000 ms | libsimshim rewrites the {250, 2000, 5000} ms table entry to `X86SIM_A64_RB_TIMEOUT_MS` (default 30000; 0 leaves it alone) |
| `geteuid` → 501 for libAccessibility / fileproviderd | libsimshim dyld interpose (table above, #9) |
| libobjc `_collecting_in_critical` guard (under the JIT, PCs were host PCs) | Not needed if Darling's `thread_get_state` returns real ARM_THREAD_STATE64 PCs. If wrong, the symptom is rare `objc_msgSend` crashes after cache growth |
| ASTC decode / fp16 helpers | Not needed: real NEON and fp16 |

`X86SIM_A64_STATS=1` logs each native patch: the image, the address, and whether it worked.

GPU results: on m3 (M3 Pro, Vulkan 1.4, Mesa 26.3 Honeykrisp), `mtlvk selftest` and `mtlvk selftest-compute`
(AIR→SPIR-V compute) both pass, and buffers are imported as host pointers with no mirroring. `/dev/udmabuf` isn't
needed. M3 Pro, M4, Neo and M5 Pro also pass the private Borealis overlay tests for native compute,
graphics, shader-object replay and four native mtlvk pipeline tests. Three of those pipelines occur in the
54-pipeline Home capture. The fourth tests a separate QuartzCore clear. All 54 compiled offline for each
chip. The native-only build still lacks runtime support for 51 of them.

### mtlvk startup and caches

metal2vulkan's runtime already keeps two caches in `DeviceOptions::pipeline_cache_dir`. The first is the
VkPipelineCache blob (`pipelines-<driver header>`, which includes pipelineCacheUUID). The second holds the
AIR→SPIR-V lowerings (`g<N>/translations/<key>`), keyed by the translator's semantics and artifact versions. mtlvk
used to put them in `$XDG_CACHE_HOME`, outside the device, and it exited without quiescing, so SIGTERM and idle exit
dropped the blob. Now:

- **Location:** `build.sh boot` passes `MTLVK_CACHE_ROOT=<dev>/data/var/isim/mtlvk` (`ISIM_MTLVK_CACHE`). Goldens
  copy `data/`, so a seeded device inherits the cache. Inside that root, mtlvk uses
  `<driverUUID>-<driverVersion>-<mtlvk build id>`, so a Mesa update or a new mtlvk build starts with an empty
  directory and never reads stale data. It prunes everything except the newest `MTLVK_CACHE_KEEP` (2) directories of
  its own. Mesa's shader cache goes into `mesa/` next to it (`MESA_SHADER_CACHE_DIR`). `ISIM_MTLVK_CACHE=0` turns
  the mtlvk cache off. `MTLVK_PIPELINE_CACHE=<dir>` still overrides the location.
- **Write-back:** SIGTERM, SIGINT, idle exit and the self-tests all quiesce the device (`MTLVK_QUIESCE`, 3 s by
  default) before `_exit`, which writes the blob. `build.sh shutdown` waits up to 5 s for that.
- **Timeline:** mtlvk logs `mtlvk startup: <mark> +<s> s` (to `$ISIM_WORK/runs/mtlvk.log`; `MTLVK_TIMES=0` turns
  it off). The marks are main (with wall clock and exec→main), instance, devices, device, listening, and the first
  conn, hello, lib, cps, rps, surface, commit and done. Counter lines follow at +1…300 s whenever the counters
  change: pipelines made and ms in the driver, functions lowered and ms in the translator, and lowerings and render
  records read from the cache.
- **Early listen:** `start_mtlvk` blocks the boot until the socket exists, and mtlvk used to bind it only after
  creating the Vulkan instance and device. `ISIM_MTLVK_EARLY=1` (`MTLVK_EARLY_LISTEN`) binds first, and metalhostd
  waits in the backlog. It is opt-in until the Neo A/B confirms it.
- **A/B:** `tools/native/mtlvk-ab.sh [--runs N] [--early] [--bin MTLVK]` runs warm boots of a Metal device
  (`run.sh --no-device`) in five variants:
  - cold (both caches emptied);
  - warm ×N;
  - coldv (only mtlvk's cache emptied, Mesa's kept);
  - early ×N.

  It tabulates `$ISIM_WORK/runs/mtlvk-ab-*/table.txt`, measured from the boot's t0: listening, first conn, first
  render pipeline, first commit and completion, the first frame in simfb.ring, and home. It also records mtlvk's own
  split and pipeline counters.

On pc, with lavapipe on the CPU (pc has no GPU tests), `selftest-compute` takes 0.125 s cold and lowers 6 functions.
Warm, it takes 0.040 s and reads all 6 from the cache. The device is ready 0.12 s after main (instance +0.02,
devices +0.05). With early listen, the socket is up at +0.008 s.

### The device window (isim-view)

x86Sim shows a device in a browser: `x86sim serve` encodes the screen as H.264/JPEG over a WebSocket, and a Chromium
`--app` window plays it. Native has its own window instead: `tools/native/view` (`isim-view`), a small Wayland
client. The viewer uses the desktop sans-serif face selected by Fontconfig (`fc-match`), with common
DejaVu and Noto font paths as fallbacks. The Rust renderer draws the frame and antialiased title at the
output scale when the layout changes. The aarch64 cross-build needs no desktop development libraries.

```sh
tools/native/build.sh viewer                      # or build.sh --cross aarch64 viewer
tools/native/isim view                            # floating device, 85% of point size, 20 px padding
tools/native/isim view --size points --pad 12
tools/native/isim view --no-bezel --fullscreen
```

- **Display.** On compatible Wayland hosts, isim-view passes simfb's IOSurface memory to the compositor
  via `/dev/udmabuf` and the Linux dma-buf protocol. When import fails or `--shm` is requested, the viewer
  maps the frame ring as a `wl_shm` pool, waits on its futex and compares slots to limit damage. Both paths
  use compositor frame callbacks and present the newest available frame. A new boot's ring and socket are detected automatically.
- **Refresh rate.** Run `ISIM_HZ=120 tools/native/isim boot` with the device stopped to save a fixed 120 Hz
  guest mode. Use `ISIM_HZ=60` on the next boot to revert. This preserves installed apps. iOS drag, pinch and
  scroll updates follow rates up to 120 Hz. The compositor and monitor limit visible frames. Adaptive
  ProMotion inside the guest is unsupported. On the M3 Pro internal ProMotion display, a synthetic
  1206×2622 feed at 120 Hz presented 1,195 frames in 10 seconds under KWin via shared memory.
- **Scaling.** `--size` takes a factor of the phone's point size, `points` (1.0) or `pixels` (one screen
  pixel per output pixel). The screen keeps its aspect ratio and zoom across rotation and bezel toggles.
- **Window.** Drag the titlebar or bezel to move, and the padding to resize. The close button exits the viewer
  and leaves the device running. Home, rotate and the side buttons send device input. Use `--ssd` to request
  desktop decorations, `--no-bezel` to hide the frame, or `--pad PX` to change the outer space.
- **Timing.** `--stats` reports session counts and latency percentiles for the latest 8192 samples per metric.
  With Wayland presentation feedback, input → presented measures the time from the last marked input to
  presentation of a newer frame. The viewer excludes frames submitted before input when simfb reports
  their age. An unrelated animation can still supply the next frame. Presented fps counts compositor
  feedback over the whole session, including idle time, even when the output reports no fixed refresh.
  To compare gesture recognition with rendering delay, start at Home and run
  `python3 host/simfb/drag_latency.py "$ISIM_DEVICE"`. This sends real drags, checks the HID socket
  and times the next submission and publication. It samples eight horizontal rows for the first observed
  change. To include presentation, launch the viewer with `--shm --trace-present 2>view.log` and add
  `--present-log view.log` to the probe. Only matching ring sequences on a monotonic compositor clock
  yield a time. A dropped frame leaves the field empty. Use a fresh log for each run.
  These times start at socket injection. The changed rows can include unrelated animation.
  Use `--first-delay-ms 2` to exercise a move soon after touch-down or `--no-pixels` to leave
  DMA-BUF scanout alone. Requesting ring pixels can add a copy.
- **Rotation.** On `rotate left|right`, simhid writes `<data>/orientation`. The screen subsurface then turns via
  `set_buffer_transform`, so the compositor rotates it without a copy. Input is unrotated the way the launcher does
  it.
- **Input** goes over `<dev>/data/simhid.sock` (docs/protocols/SIMHID.md):
  - The left button is a finger. Edge swipes start within 4% of an edge. Alt+drag pinches about the centre.
  - The wheel and touchpad scroll (`wheel notch|px|end`). A touchscreen's touches pass straight through.
  - The keyboard sends raw evdev codes as HID usages, so the phone applies its own layout and key repeat.
  - Ctrl+Shift chords:
    - H home, L lock, Up/Down volume (held while the keys are held);
    - Left/Right rotate, K software keyboard, Z shake;
    - V pastes the host clipboard (typed as US keys);
    - B bezel, F fullscreen, 0 pixel size, 1 point size, W quit.

    A chord releases the Ctrl and Shift it already sent to the phone.

Measured on pc with this setup:
- headless sway 1.12 (pixman renderer, output 1280x1600 at scale 2);
- the stand-in sim `tools/native/view/fakesim.py` (a v2 ring of 1206x2622 BGRA plus a simhid socket);
- `isim-view-probe`, which clicks through the compositor's virtual pointer and watches the output through
  screencopy.

| Measurement | isim-view |
|---|---|
| Static screen, 60 s | 0 CPU ticks (< 0.02%); about 2 wakeups/s (the want_ns stamp, the skipped 1 Hz republish) |
| 60 fps animation, 22 s | 0.27% CPU, 1263 frames, publish → commit median 8.3 ms (waits for the frame callback) |
| Memory | 3.1 MB RSS, 1.0 MB PSS (only the compositor reads the ring's pixels) |
| Tap → frame committed (simhid line out → fakesim paints 12.6 MB → futex → commit) | median 3.5 ms, p95 6.2 ms |
| Click → changed pixel on the output (12 taps) | median 17.4 ms, max 17.7 ms: one 60 Hz compositor frame |
| Live Neo (J700, A18 Pro, kwin_wayland, `neo2` GPU) | 0 idle ticks (3 s), 0.18% CPU over 11 s / 158 frames, 3.6 MB max RSS, publish → commit median 0.1 ms (p95 0.4 ms) |

To reproduce with the test kit:
1. `python3 tools/native/view/fakesim.py DEV [--animate 60]` starts the stand-in sim.
2. `isim-view DEV --stats` opens the window. On exit it prints a summary: CPU, RSS, publish→commit, commit→presented
   and input→frame.
3. `isim-view-probe --taps 12` measures click → pixel. `isim-view-probe keys 29+42+35 ...` types evdev chords
   through a virtual keyboard.

Limits:
- Ctrl+Shift+V types the host clipboard as US keys, so characters outside US ASCII are left out. `isim pbcopy
  --host` / `isim pbpaste --host` move text through the phone's pasteboard instead (openurl's `pasteboard`
  request, UIPasteboard), in either direction and in full Unicode.
- There is no device artwork beyond the drawn bezel.

## Measurements

m3, mkdev `sb` job set (34 jobs), software CoreAnimation:

| Run | Boot → first frame | Boot → home (backboardd "Dismissing boot logo") | Procs | PSS | Idle CPU |
|---|---|---|---|---|---|
| x86_64 reference (pc, JIT, 127 jobs, warm) | – | 52 s | 79 | 1.7 GB | 12% |
| native, cold, before the geteuid fix | 2.5 s | 157 s | 48 | 1496 MB | 5.3% of one core |
| native, warm, with the geteuid fix | 2.0 s | **6.7 s** | 49 | 1495 MB | 3.1% of one core |

- Shared cache: 820 MB PSS, of which 64 MB is private dirty. These are clean file pages shared by every process.
- Anonymous memory: 288 MB. mldr 41 MB (0.8 MB per process), darling memfds 56 MB, simfb ring 36 MB.
- Largest processes: SpringBoard 406 MB, Spotlight 223 MB, backboardd 177 MB.

Single processes (warm container, bash `time`):

| Binary | Before the TSD-site records | After |
|---|---|---|
| C hello | 0.51 s | 0.030 s |
| SwiftHello (Foundation) | 0.63 s | 0.10–0.14 s |
| Darling `/bin/echo` (reference) | 0.010 s | |

A C process uses RSS 21.5 MB, PSS 15.3 MB and 3.0 MB private dirty. Before the records, each process kept the
whole 2.1 GB cache resident.

With the `sbp` set and Metal through mtlvk, a device's first boot takes 42–45 s to reach home, and icons fill in
10–15 s after that. A warm boot of the same device reaches home in 10.0 s with everything drawn by home+1 s.
docs/native/GOLDEN.md describes seeding new devices from a golden device so that a first boot behaves like a warm
one. The `lean` and `dev` sets include the Spotlight index and query services on demand. At boot,
Darling's prefix links CoreSpotlight to the selected runtime so search suggestions can load localized strings.
Setting `ISIM_PARK=Spotlight.app` prevents its initializers from running
and leaves Search unresponsive. The static poster option parks only the wallpaper extension once a snapshot exists.
MTLCompilerService (Metal's compiler: `newLibraryWithSource`, function specialization, one service instance per
Metal client) exits after 30 s idle: this simulator build compiles out Apple's own idle timer, so every poster
extension or app that once compiled a shader kept one alive. libsimshim counts the requests in its connection
handlers and calls `_exit` between them; the next compile relaunches it through Metal's retry path. `ISIM_MTLC_IDLE`
(mkdev, `SIMULATOR_ISIM_MTLC_IDLE` in sim.env) sets the seconds, `0` turns it off; under the JIT it is off unless set.
The default job set is `lean` (no PosterBoard once the device has its wallpaper snapshot, lazy LaunchEvents);
docs/native/LEAN.md lists it, the other memory/CPU knobs and the tools in tools/native/lean/.

## Building and running

On the aarch64 Mac, as a normal user, with clang, cmake, ninja, cargo, python3, util-linux (`unshare`,
`nsenter`) and, optionally, ccache. Everything goes under `$ISIM_WORK` (default `~/isim-native`):

```sh
tools/native/build.sh                      # fetch darling install holder mtlvk launcher runtime device
tools/native/build.sh boot screenshot      # boot in the background, wait for the first frame, PNG in $ISIM_WORK/shots/
tools/native/build.sh measure shutdown
```

| Step | What it does |
|---|---|
| `fetch` | `external/darling` (aurora-silicon/isim-darling, branch `isim-native`) and its submodules at the pinned commits, through build/submodules.sh |
| `darling` | configure once with the m3 flags (build/darling-options.sh, `-DCMAKE_INSTALL_PREFIX=/opt/isim/darling -DENABLE_METAL=OFF -fno-objc-constant-literals`, RelWithDebInfo, clang), then `nice ninja` |
| `install` | `DESTDIR=$ISIM_WORK/dinst ninja install` plus `private/var/{tmp,log}` |
| `holder` | writes `$ISIM_WORK/bin/darling` (darling-holder.sh with this work dir) and starts the holder |
| `shims` | only after changing host/: rebuilds `host/<name>/arm64` and `host/simhost/simhost-arm64` on Linux (needs sdks/). The committed binaries are built by these scripts |
| `mtlvk`, `launcher` | `cargo build --release` of linux/mtlvk and tools/launcher. On aarch64 the launcher defaults to native mode: no AOT, translator or JIT placement |
| `runtime` | `$ISIM_RT` if set, else `runtimes/ios-*-$ISIM_RUNTIME_BUILD-arm64`, else `cli/x86sim runtime fetch 24C64` (Apple's CDN, no Apple ID). The result is linked as `$ISIM_WORK/rt` |
| `device` | `mkdev.py --runtime $ISIM_WORK/rt $ISIM_DEVICE ${ISIM_JOBSET:-sb}` (`ISIM_METAL=all` for Metal) |
| `boot` | `darling shutdown`, rotates the device's logs, then runs `setsid timeout 1800 darling shell <dev>/boot.sh` (logs in `$ISIM_WORK/runs/`). Starts mtlvk if the device uses Metal, and waits for `simfb.ring` |
| `home` | waits for backboardd's "Dismissing boot logo" and prints the time since boot |
| `screenshot`, `measure`, `shutdown` | simfb2png.py on the ring; measure.py inside the holder's namespaces (PSS/RSS/CPU of mldr and darlingserver); stop the container and mtlvk |

To boot and measure an already built setup, use `tools/native/run.sh [--shims] [--mtlvk] [--no-device] [--keep]
[SECONDS...]`. It runs `shutdown`, optional rebuilds, `device` (left out with `--no-device` for a warm boot), `boot`
and `home`, takes screenshots at home+SECONDS (default 0 3 10), then runs `measure` and `shutdown`. The log and
screenshots go to `$ISIM_WORK/runs/<timestamp>/`.

mkdev job sets: `tiny`, `min` (base daemons), `slim`, `sb` (min + backboardd, SpringBoard and what they need), `sbp`
(sb + PosterBoard), and `dev` (sbp + installcoordinationd + isim's openurl host job for app install and launch). A
comma-separated list of labels also works.

### The isim command

`tools/native/isim` is a thin shell front-end over build.sh, run.sh, devloop.sh and isim-view. It has no daemon and
no state of its own. It works on one device: `~/isim-native/devices/iphone`, or `-d NAME|PATH` / `$ISIM_DEVICE`. An
x86sim device (`<data>/var/device-a64-<name>`) works too, through its x86sim CLI.

| Command | What it does |
|---|---|
| `isim boot [DEVICE] [--jobset SET]` | `build.sh boot home` (`device boot home` for a new device, seeded from its job set's golden). It returns at once if the device is up, waits if it is booting and resumes it if it is suspended. No time limit (`ISIM_BOOT_TIMEOUT=0`), and in the systemd user slice when the manager runs (`ISIM_SCOPE=1`) |
| `isim view [ARGS]` | isim-view on the device |
| `isim shot [OUT.png]` | simfb2png.py on the ring, to `$ISIM_WORK/shots/` by default; prints the path |
| `isim install APP` | an app dir (built with `devloop.sh build`) or a built .app, through openurl's `install` (installcoordinationd → installd) |
| `isim launch APP\|BUNDLEID` | openurl's `launch`, terminating a running copy |
| `isim dev [watch\|build\|check] [APP] [OPTIONS]` | devloop.sh with the device; `watch` reruns the loop on every save |
| `isim pbpaste [--host]`, `isim pbcopy [--host\|TEXT]` | the phone's pasteboard, to stdout or the host clipboard, and from TEXT, stdin or the host clipboard (wl-clipboard, xclip or xsel) |
| `isim suspend [--reclaim[=SIZE]]`, `isim resume`, `isim stop` | build.sh suspend / resume / shutdown |
| `isim status [--cpu]` | up, booting, suspended or down; the container's processes (everything in darlingserver's mount namespace), PSS and CPU (`--cpu`: a 1 s sample), mtlvk, the last frame, boot times |
| `isim doctor [--fix] [--du]` | the Darling install, holder, user namespaces, runtime, goldens, device, guest shims, Vulkan ICDs and devices (Honeykrisp), render nodes, mtlvk, isim-view, Wayland, audio, free disk, systemd user manager and app toolchain. Audio must be 0 % and muted on every sink; `--fix` mutes, and nothing in isim ever unmutes |

The no-op paths are plain bash, with no python and no systemctl. `tools/native/test-isim.sh` runs every command
against a stand-in Darling (fakesim.py as the device, with its openurl queue) through the real build.sh, holder and
openurl paths, on any Linux host. On pc (x86_64, loaded) it measured these medians over 20 runs:

| Command | Time |
|---|---|
| `isim help` | 1.2 ms |
| `isim status`, nothing running | 1.4 ms |
| `isim boot`, already up | 2.0 ms |
| `isim status`, up | 7.9 ms |
| `isim shot` | 14 ms |
| `isim install` of a built .app | 73 ms |
| `isim launch` | 68 ms |
| `isim pbcopy` / `isim pbpaste` | 37 / 57 ms |
| `isim suspend` / `isim resume` | 25 / 23 ms |

Against pc's x86sim device nat17 (84 processes, 1.7 GB PSS), `isim status` took 87 ms and `isim pbpaste` took
0.44 s, which is the real openurl round trip.

### App dev loop

`tools/native/toolchain.sh` sets up the iOS app toolchain on any Linux host (aarch64 or x86_64; idempotent): Swift
6.4.3 (GPG-verified), xtool 2.0.0-beta.2, the iOS 27.3 SDK from Xcode_27.3.xip (`xtool sdk install`) and a SwiftPM
Darwin artifact bundle, in `$ISIM_TC` (default `$ISIM_WORK/toolchain`; source `$ISIM_TC/env.sh`). `toolchain.sh
verify` builds `tools/native/apps/hello` (org.aurorasilicon.isim.hello: a "Tap me" button at the screen center and a
"Count: N" label above it).

`tools/native/devloop.sh [APP] [--no-build] [--no-boot] [--no-tap] [--tap X,Y] [--settle S] [--uninstall]` runs the
loop on the host that runs the device: `xtool dev build --triple arm64-apple-ios-simulator`, then (booting a `dev`
job-set device with run.sh --keep when its openurl job does not answer) install through installcoordinationd
(openurl queue `install`), launch through FrontBoard (openurl `launch`), screenshot from simfb.ring, tap over
simhid.sock and screenshot again. Each step is timed and appended to `$ISIM_WORK/devloop/times.tsv`. A host
without a toolchain (Neo) builds on another host with `ISIM_BUILD_HOST=pc`: the app source is rsynced there, built
with `~/isim-native/toolchain` and the .app is rsynced back. `devloop.sh build` only builds, and `devloop.sh check`
pings the openurl job. It is m3's `work/devloop.sh` without its `prep` step, which the `dev` job set covers.

Hello build times (xtool dev build, Swift 6.4.3, iOS 27.3 SDK):

| host | clean | no-op | incremental (one-line edit) |
| --- | --- | --- | --- |
| m3 (M3 Pro, native) | 6.1 s (8.6 s first) | 1.2 s | 2.9-3.2 s |
| pc (x86_64, 24 threads, load average 45-75 from other builds) | 13.1 s | 1.5-2.8 s | 5.3-5.9 s |
| `ISIM_BUILD_HOST=pc` from another LAN host (rsync both ways) | 10.2 s | 3.6 s | |

### Cross-building Darling (x86_64 -> aarch64)

Darling's Linux side (mldr, darlingserver, hosttools and the ELF libraries that wrap_elf() wraps) is the only part
that depends on the host. The Mach-O part is the same clang output on any build machine. So an x86_64 box such as pc
can build the whole install for a Mac, which helps Macs without clang or cmake (Neo):

```sh
tools/native/build.sh --cross aarch64 darling install           # dinst/ for /opt/isim/darling, as on m3
tools/native/build.sh --cross aarch64 --components isim darling install   # just the simulator host's set: dinst-isim/
```

- `tools/native/mksysroot.sh $ISIM_WORK/sysroot-aarch64` (run by the first `--cross` build) sets up an Arch Linux ARM
  sysroot. It runs pacman under fakeroot with a private config, database and cache, and skips scriptlets and hooks,
  so no root is needed. The sysroot holds glibc, gcc (crt files, libstdc++) and the libraries Darling builds
  against or wraps: openssl, libxml2, fmt, dbus, wayland, libxkbcommon, libglvnd/mesa, glu, X11, cairo, fontconfig,
  freetype2, fuse2, giflib, libjpeg, libpng, libtiff, libxkbfile, libpulse and ffmpeg. It takes about 1.4 GB and
  half a minute. The mirror is HTTP only. Set `ISIM_ALARM_KEYRING` to an archlinuxarm keyring directory to have
  pacman check signatures.
- `build.sh` writes clang wrappers and a CMake toolchain file into `build-aarch64/xtools`:
  - Every Darwin-target compile (`-target *-apple-*`, `-arch`) runs clang unchanged, so the Mach-O output matches a
    native build's.
  - Linux compiles get `--target=aarch64-unknown-linux-gnu --sysroot=<sysroot>`, and links also get `-fuse-ld=lld`.
- Darling's `DARLING_CROSS_BUILD` builds the build-time tools for the build machine (`host-tools-build/`), and
  generators use `DARLING_BUILD_CC`. Nothing built for the target runs during the build.
  - If qemu-user binfmt is registered (pc has it), a target program that the build did run would still fail on pc,
    because there is no aarch64 loader at `/lib`.
- Arch has moved to OpenSSL 4. darlingserver is the only ELF that links libcrypto, and it is linked against the
  sysroot's `openssl-3` compat package. The result needs only `libcrypto.so.3`, which Fedora (Neo) and Arch both
  have. `ISIM_CROSS_OPENSSL=4` links libcrypto.so.4 instead (Arch only).
- Before configuring, `build.sh` replaces any Git LFS pointer under `src/external/*` with the real file and checks
  its sha256. These are the ICU data and the prebuilt Swift dylibs (about 40 files). GitHub's LFS returns 404 for
  them, so they come from the `.lfsconfig` server (git-lfs.darlinghq.org), or from another checkout given as
  `ISIM_LFS_FROM`. Each replaced file is marked `assume-unchanged`.
- The pc reference build: full set 380 MB / 11296 entries in `dinst/`. A no-change rebuild plus install takes about
  95 s.
- To use the result, copy `dinst/` (or `dinst-isim/`) to the Mac as `$ISIM_WORK/dinst`, for example with
  `rsync -aH --delete`. Then run `build.sh holder` and the remaining steps there.
  - `bin/mldr` and `bin/darlingserver` keep the file capabilities that `ninja install` gives them on a native build
    only when the copy preserves xattrs. The rootless holder does not need them.

On aarch64, `make` and build/release/build.sh also leave the JIT out: no external/dynarmic, no arm64jit or
arm64host steps, no `TARGET_i386=OFF`, and an arm64 simhost. The device's audio settings use volume 0, and no
host audio socket is set.

## Debugging

- `direct.sh` in the device dir is boot.sh without simhost, for gdb. Attach gdb from the holder namespace with
  `nsenter --preserve-credentials -t $(bin/darling --pid) -U -m gdb -p <pid>`.
- Per-job logs are in `<dev>/data/var/log/<label>.log`. launchd_sim's own logs are in the same directory.
  `LOGIPC=1` at device creation logs bootstrap IPC.
- `X86SIM_A64_STATS=1` (via `ISIM_SIMENV_X86SIM_A64_STATS=1` when making the device) prints what libsimshim patched.
- tools/native/debug/: stk.sh (all threads' frame chains of a running process), cachesym.py (shared cache address →
  image and symbol), psamp.c (user-space IP sampler) and tsdscan.c (TSD reads in a cache file). The m3 bring-up
  log, with each problem and its fix in order, is in docs/native/NATIVE-NOTES.md.
