# isim repositories

## Native arm64 (branch `native`)

isim runs the arm64 iOS simulator runtime natively on Apple-silicon Macs running Linux. Its Darling is
**`aurora-silicon/isim-darling`**, branch **`isim-native`**, checked out as `external/darling`. That tree's
`.gitmodules` points the submodules it changes at `aurora-silicon/isim-darling-<name>` forks, each on branch
`isim` (`isim-native` for dyld, darlingserver, xnu and libkqueue): xnu, darlingserver, dyld, libunwind, libkqueue, libpthread, libplatform, libxpc, objc4, foundation,
corefoundation, cocotron, iokitd, nghttp2, sqlite, swift and metal, plus `isim-xcbuild`. Every other submodule
comes from its upstream by HTTPS.

| Local path | Repo | Branch |
|---|---|---|
| `.` (this repo) | https://github.com/aurora-silicon/isim.git | `native` |
| `external/darling` | https://github.com/aurora-silicon/isim-darling.git | `isim-native` |
| `external/darling/src/external/<name>` | https://github.com/aurora-silicon/isim-darling-<name>.git | `isim` (`isim-native`: dyld, darlingserver, xnu, libkqueue) |
| `external/metal2vulkan` | https://github.com/aurora-silicon/isim-metal2vulkan.git (x86sim/metal2vulkan `0202d33c` with isim's changes) | `isim-native`, `31394e3a` |
| none: the driver of the native AGX build (docs/NATIVE.md) | https://github.com/aurora-silicon/mesa.git | tag `isim-native-16-pre1`, `27817ca1` |

The native path uses each fork's `isim-native` branch: the `isim` branch plus the arm64 / 16 KiB fixes.
`external/darling` pins isim-darling `isim-native`, which pins the others. `tools/native/build.sh fetch` is a
plain submodule update.

| Repo | `isim-native` commit | On top of `isim` |
|---|---|---|
| isim-darling | `430f6ad4` | `9f29f870` sourcekitdInProc only with an x86_64 slice; 8a667c15 submodule bump; 82f127e5 isim component set and DARLING_SWIFT; fbc1bf5b cross-build fixes (clang_version_check, DARLING_BUILD_CC); 2f4543c3 darlingserver bump; 2c9b0aa3 darlingserver bump; d46720e7 launcher passes DSERVER_SPIN_MIN_BATCHES; 93dc978b shellspawn waits on SIGCHLD (no 20 Hz poll); 6db10aa3 darlingserver and xnu bump; 253afb21 darlingserver and xnu bump (S2C mmap below 2^47); 7afd9248 launcher finds launchd without /proc/PID/task/PID/children; e970c01d xnu bump (vm_map alignment), dyld bump (faster start of simulator processes) and darlingserver bump (call tests build); 9b287c3f, a4595f7d mldr: the host library tables are shared from its file, no libstdc++ in every process (less private memory); 56423749 tests check the generated host library tables; d4d3c88b, 4a559b48, 2c6670ea, 22df73c0, 82d59f5d, 47d3a843, 2eb55100, 430f6ad4 xnu and libkqueue bumps |
| isim-darling-dyld | `7391bcd1` | 5a19fd7a, 67b222b9, 7d37250c: dyld_sim TSD/CPU-number rewrites and site records; 63739f9a: dyld_sim remembers the install names of cache dylibs; 7391bcd1: our own libsystem dylibs don't count as overridden cache dylibs |
| isim-darlingserver | `848e2d65` | aa89a64, ad949be, 0503cda, ca43a6fe, e2be641c, 9fd40a57, ee0429a, ca956b2, 1f12111, 848e2d6: arm64 copyinmsg, bank assert, arm64 VA range, 16K memfd/frozen copy, target-arch exception codes (cross builds), kernel async runners free their stacks (no 64 KiB leak per thread that dies in a suspended call), env-gated RPC statistics (`$X86SIM_SCRATCH/ds-rpcstats.on`), main loop spins only while calls keep coming (`DSERVER_SPIN_MIN_BATCHES`), anonymous mach_vm_map honors the alignment mask, call tests stub the statistics |
| isim-darling-xnu | `b2611cb9` | 5f8563d9, 17610576, 2f095ad5, 380234be, 35917630, 761a701e, 68119b13: aarch64 emulation build, mincore, hw.pagesize, own executable path and csops status cached per process, S2C mmap below DARWIN_ARM64_MMAP_LIMIT, vm_map and mach_vm_map honor the alignment mask of anywhere maps (anonymous vm_map goes the mach_vm_map way), so Dart heap pages are aligned and below 2^47; 68119b13..b2611cb9: up to 4,096 threads can wait in dispatch_sync, and more wait for a place instead of ending the app; more than 256 serial queues can be busy, workers start while others wait, a deferred delete keeps its event and ends its source, the table of event sources grows, a worker's messages are in its own memory, each user has a folder of their own for the aliases of long socket paths, inotify_init returns its descriptor on arm64, a program that ends of a signal says where on arm64, a canceled XPC connection on the main queue loses its cancel handler far less often when a message arrives at the same moment |
| isim-darling-libkqueue | `2425122f` | fd1bdeef..2425122f: an event that was already taken goes together with its source, file watches (EVFILT_VNODE) work on arm64 and are not inherited by a started program, no word of a dead port after its deletion |
`external/dynarmic` belongs to the x86_64 JIT and is not fetched on aarch64 hosts.

The rest of this file describes the x86_64 (JIT) reference setup isim grew out of. Its `external/darling` row
now reads `aurora-silicon/isim-darling` too; the x86sim Darling history it describes is part of that fork.

## x86Sim reference (x86_64)

Everything lives in the GitHub organization **`x86sim`**. This repo (`x86sim/x86sim`, public) holds our own
code; Darling, dynarmic and metal2vulkan are git submodules under `external/`. Only the repos we change are
**public GitHub forks** in the organization (`darlinghq/*`, `azahar-emu/dynarmic`, `steelbrain/metal2vulkan`, ...);
every other submodule is fetched straight from its upstream. Our work is on branch **`x86sim`**; the upstream default
branch (`main`/`master`) is mirrored unchanged. In the local checkouts, `origin` =
the x86sim fork (SSH for the ones in the first part of the table, HTTPS for the second), `upstream` = the original repo.

| Local path | Repo | Upstream | Upstream base commit |
|---|---|---|---|
| `.` (this repo) | git@github.com:x86sim/x86sim.git (`main`) | (ours) | - |
| `external/darling` | https://github.com/aurora-silicon/isim-darling.git (`isim`; was git@github.com:x86sim/darling.git) | darlinghq/darling (`master`) | `60ba801d` |
| `external/darling/src/external/xnu` | git@github.com:x86sim/darling-xnu.git | darlinghq/darling-xnu (`main`) | `fa29287a` |
| `external/darling/src/external/darlingserver` | git@github.com:x86sim/darlingserver.git | darlinghq/darlingserver (`main`) | `89751e64` |
| `external/darling/src/external/libkqueue` | git@github.com:x86sim/darling-libkqueue.git | darlinghq/darling-libkqueue (`master`) | `b0795a2e` |
| `external/darling/src/external/iokitd` | git@github.com:x86sim/darling-iokitd.git | darlinghq/darling-iokitd (`master`) | `5549ac4c` |
| `external/darling/src/external/libplatform` | git@github.com:x86sim/darling-libplatform.git | darlinghq/darling-libplatform (`master`) | `5a3e5b52` |
| `external/darling/src/external/libpthread` | git@github.com:x86sim/darling-libpthread.git | darlinghq/darling-libpthread (`master`) | `f07f265b` |
| `external/darling/src/external/dyld` | git@github.com:x86sim/darling-dyld.git | darlinghq/darling-dyld (`main`) | `63f667cf` |
| `external/darling/src/external/libunwind` | git@github.com:x86sim/darling-libunwind.git | darlinghq/darling-libunwind (`main`) | `a91da1a0` |
| `external/darling/src/external/objc4` | git@github.com:x86sim/darling-objc4.git | darlinghq/darling-objc4 (`master`) | `1a12df76` |
| `external/darling/src/external/sqlite` | git@github.com:x86sim/darling-sqlite.git | darlinghq/darling-sqlite (`master`) | `3472e256` |
| `external/metal2vulkan` | git@github.com:x86sim/metal2vulkan.git | steelbrain/metal2vulkan (`master`) | `32621de6` |
| `external/dynarmic` | git@github.com:x86sim/dynarmic.git | azahar-emu/dynarmic | - |
| `external/darling/src/external/foundation` | https://github.com/x86sim/darling-foundation.git | darlinghq/darling-foundation (`master`) | - |
| `external/darling/src/external/corefoundation` | https://github.com/x86sim/darling-corefoundation.git | darlinghq/darling-corefoundation (`master`) | - |
| `external/darling/src/external/swift` | https://github.com/x86sim/darling-swift.git | darlinghq/darling-swift (`master`) | - |
| `external/darling/src/external/libxpc` | https://github.com/x86sim/darling-libxpc.git | darlinghq/darling-libxpc (`master`) | - |
| `external/darling/src/external/xcbuild` | https://github.com/x86sim/xcbuild.git | darlinghq/xcbuild (`master`) | - |
| `external/darling/src/external/nghttp2` | https://github.com/x86sim/darling-nghttp2.git | darlinghq/darling-nghttp2 (`master`) | - |
| `external/darling/src/external/metal` | https://github.com/x86sim/darling-metal.git | darlinghq/darling-metal (`main`) | - |
| `external/darling/src/external/cocotron` | https://github.com/x86sim/darling-cocotron.git | darlinghq/darling-cocotron (`master`) | - |
| `external/darling/src/external/dynarmic` | https://github.com/x86sim/dynarmic.git (`darling`) | darlinghq/dynarmic | - |
| `external/darling/src/external/swift/overlays/AssetKit/vendor/AssetKit` | https://github.com/x86sim/AssetKit.git | joshuaswarren/AssetKit (`main`) | - |

The second part of the table is darling's submodules that use one of our forks by HTTPS. darling-foundation,
darling-corefoundation and darling-swift carry code changes of ours; darling-libxpc, xcbuild, darling-nghttp2 and
darling-metal only change their own `.gitmodules` (their submodules point at the upstreams); darling-cocotron's
`x86sim` branch holds only merges of upstream (the same tree as upstream `master`), but darling pins one of those
merge commits, which only the fork has. darling's `src/external/dynarmic` is not built (see *Upstream sync
2026-12-11*). AssetKit carries our actool 27.2 parity work (tvOS brand assets, Icon Composer, color spaces, ...);
darling-swift can build it as a private catalog writer (`DARLING_ASSETKIT`, off in x86Sim's builds: nothing uses it),
and `tools/dev/actool` (`x86sim dev`'s actool) takes it by SwiftPM at the commit in its `Package.swift`.

metal2vulkan is dual-licensed GPL-2.0-or-later OR LGPL-3.0-or-later; LICENSE files are kept.

The dev toolchain (`x86sim dev`, core `dev/` and `tools/dev/`) derives from joshuaswarren/omarchy-apple-dev (MIT,
`tools/dev/LICENSE`) and is not a submodule: `tools/dev/UPSTREAM.toml` records the upstream commit it matches and where
each upstream path lives here. Upstream is compared by hand; no job or `repos` command follows it.

In the top-level darling `.gitmodules` (branch `x86sim`) the submodules in the first part of the table point at
their `x86sim` forks by SSH and those in the second part by HTTPS; every other one points at its upstream by HTTPS
(`https://github.com/darlinghq/<name>.git`, or wherever the upstream lives), never by a relative URL: `../<name>.git`
resolves against our fork's origin, i.e. the x86sim organization. The same holds for the submodules of our forks (dynarmic's, xcbuild's, darling-metal's, ...). To change
a submodule that is not forked yet: fork it into the organization, give it an `x86sim` branch and point the URL at the
fork by SSH. Push a modified submodule's `x86sim` branch before the parents that point at it (innermost first:
e.g. darling-xnu, then darling, then this repo); `git push --recurse-submodules=check` refuses otherwise.

Forks kept without an `x86sim` branch, because something outside this repo uses them: `xtool` (our
`omarchy-platforms` branch, pinned in `tools/dev/pins.toml`), `darwin-tools-linux-llvm` (our `v*-x86sim.*` toolset
releases, which that xtool branch downloads) with its `llvm-project`, and dynarmic's submodules (`biscuit`, `Catch2`,
`fmt`, `mcl`, `oaknut`, `robin-map`, `xbyak`, `zycore-c`, `zydis`): darlinghq/dynarmic is a fork of ours and its
`.gitmodules` still names those x86sim copies, so upstream Darling's recursive clone needs them.

### Commits on `x86sim`

The lists below are the first commits of each fork's `x86sim` branch, kept for orientation; the branches have many
more since. `git log <upstream default branch>..x86sim` in a fork is the current list, and `git submodule status` in
this repo the commits it pins.

#### darling
- `674c357c` Point submodules at absolute URLs; use designgears private forks for x86Sim-modified ones
- `59e024cd` mldr commpage: set kCache64 cache line size bit
- `53e5b414` Update submodules to x86Sim branches
- `b6e14cd8` Update xnu: file flags, fsctl, O_SYMLINK reopen, simulator host version

#### darling-xnu
- `8a27b13` Simulator host: kern.osproductversion reports macOS 26.4 to iOS simulator processes; PROC_PIDPATHINFO returns 0
- `1dcf807` openat O_SYMLINK: reopen regular files and directories with real access instead of O_PATH
- `fd1345e` fsctl/ffsctl: implement the APFS requests the iOS simulator uses (ENOTTY otherwise)
- `988c6f3` File flags: persist chflags flags in an xattr, report them in stat/getattrlist; getattrlist volume-attribute and dir/file packing fixes
- `a340593` IOSurface/memfd: add x86Sim memfd syscall 599
- `1d0e910` Code signing: csops and mac_syscall emulation
- `833ad1d` Networking: PF_ROUTE/rtnetlink, socket options, ioctls, EVFILT_SOCK state (ports willi/darling-xnu#7, #8)
- `e95ba1c` Workqueue, ulock/psynch and thread reuse; TSD, sim-compat and signal fixes (ports willi/darling-xnu#26)
- `01198bc` kevent: workloops, cooperative pool and kevent_qos support
- `0324091` Mach memory entries and VM traps (mmap/madvise)
- `96da44b` File system: getattrlist, statfs, fsgetpath, fcntl locks, xattrs, guarded fds
- `e3f6bab` Syscalls and sysctls: misc additions and build wiring

#### darlingserver
- `85861be` Semaphores: reference-count dtape semaphores (ports willi/darlingserver#6)
- `d6d86a1` Mach memory entries and VM map support
- `7361305` kqchan: kevent channel fixes for workloops and cooperative pool
- `da5b066` Exceptions and host ports: mach_exc, ux_handler, host/task special ports
- `843c107` Threads, S2C, timers and IPC: thread lifetime/reuse, dying threads, timer calls (ports willi/darlingserver#10)

#### darling-libkqueue
- `42ba5e2` EVFILT_SOCK: socket filter driven by libsystem_kernel connect/shutdown hooks (ports willi/darling-libkqueue#5)
- `722099d` Machport/vnode filters, knote locking and sim exports for kevent workloops

#### Others (one commit each)
- darling-iokitd `6484b92` IOKit: IOProviderClass matching, IOServiceGetMatchingService, EGL default display for IOSurface
- darling-libplatform `8c8cab3` Export string/memory functions (memset etc.) for the iOS simulator runtime
- darling-libpthread `b53853c` Cooperative thread pool support for Swift concurrency; sim-compat exports
- darling-dyld `c98ef6c` Set ALLOW_LIBRARY_INTERPOSING so newer dyld_sim keeps __interpose tuples
- darling-libunwind `d4b2749` Disable relative lookup tables (clang 23) that bundled ld64 cannot link
- darling-objc4 `9927f0a` Do not pass -DNDEBUG: objc4 always defines OBJC_IS_DEBUG_BUILD=1
- darling-sqlite `999dc2c` sqlite3_serialize (SQLITE_ENABLE_DESERIALIZE) and sqlite3_exec_b for update_dyld_sim_shared_cache
- metal2vulkan `a980409` Translator fixes: global bindings, front_facing bool builtin, no uvec4 units for 16-byte leaves (tests with changed goldens marked `#[ignore]`)

### Clone

```sh
git clone git@github.com:x86sim/x86sim.git && cd x86sim
make submodules     # external/darling and external/dynarmic (recursive, x86sim branches), external/metal2vulkan
# our Darling submodules are checked out detached at the x86sim commits; to work on them:
for d in xnu darlingserver libkqueue iokitd libplatform libpthread dyld libunwind objc4 sqlite; do
  git -C external/darling/src/external/$d checkout x86sim
done
git -C external/darling checkout x86sim; git -C external/metal2vulkan checkout x86sim
```

### Committing further work

1. In the submodule: commit on `x86sim`, `git push origin x86sim`.
2. In `external/darling`: `git add src/external/<name> && git commit && git push origin x86sim`.
3. In this repo: `git add external/darling` (or `external/metal2vulkan`), commit, push `main`.

After `.gitmodules` changes in an existing checkout run `git submodule sync --recursive`.

### What x86Sim builds of Darling

`make submodules` and CI fetch through `build/submodules.sh`, which leaves out the nested submodules no build step reads:
darling's `src/external/dynarmic` (not built: `WITH_DYNARMIC`) and `xcbuild` (its `add_subdirectory` is commented out),
the Swift overlays' sources (`swift-foundation`, `swift-cmark`, `swift-crypto`, `swift-log`, `swift-runtime-headers`,
`OpenSwiftUI`, `OpenAttributeGraph`, `OpenCombine`, `OpenCoreGraphics`, `OpenObservation`, `OpenRenderBox`) and
darling-swift's AssetKit vendor dir, darling-metal's `deps/indium` (Metal is off), darling-nghttp2's `third-party`
(only `lib/` is built), and dynarmic's `catch`, `biscuit`, `oaknut` and zydis's own `zycore` (tests off; x86-64 only).

`build/darling-options.sh` gives Darling's CMake options (the Makefile and the release build use it). Nothing in
x86Sim, its boot or `x86sim dev` uses what they leave out, which is also not shipped in the AppImage:

- `COMPONENTS=cli,gui_frameworks,gui_stubs`: Darling's `stock` without Python 2.7 (with pyobjc), Ruby and Perl (about
  235 MB installed). CocoaPods runs on its own Ruby, lldb on a Linux Python.
- `DARLING_OMIT_UNITS` (our fork): libressl 2.2.9, 2.5.5 and 2.6.5 (Darling's own note: used by nothing it builds),
  vim, bind9, openssh, groff, man, screen, nano, mail_cmds, cups and dbuskit.
- `DARLING_APPS=OFF` (our fork): TextEdit, Console, Chess, iTerm, System Preferences and its panes.
  `DARLING_HOST_TESTS=OFF` (our fork): the host tests of Darling's build tools.
- `SWIFT_TOOLCHAIN=OFF`, `DARLING_ASSETKIT=OFF`: no Swift overlays (their submodules are not fetched). Without them
  Darling has no Combine.framework, as before: a build machine never had the Swift toolchain they need.

The gui and stub frameworks stay: Cocotron's AppKit (which `x86sim dev` runs macOS tools on) links UIFoundation and
other stubs, and the prebuilt Swift overlays link them too.

### Pulling upstream into x86sim

```sh
cd <repo>
git remote add upstream https://github.com/darlinghq/<name>.git   # if missing
git fetch upstream
git checkout x86sim
git merge upstream/<main|master>        # or rebase, if history is still private-only
git push origin x86sim
git push origin upstream/<main|master>:refs/heads/<main|master>   # keep the mirror branch current
```
For the top-level darling, after merging upstream re-check `.gitmodules` (new upstream submodules
come in with relative URLs and must be made absolute, to the upstream: `https://github.com/darlinghq/<name>.git`)
and our submodule pointers.

Merge, don't rebase, once `x86sim` is pushed: this repo's history pins submodule commits by SHA, and a rebased
`x86sim` leaves them unreachable (`repos.sh upstream-sync --apply` rebases; use its dry run for the report only).
After a merge, check our own lines survived (`git diff -U0 <base> <ours>`: every `+` line still in the tree) and
the lines upstream deleted in files we changed: git drops a base line upstream removed without a conflict even when
our code relies on it (libkqueue's `kqueue_closed_fd` lost its four deletes that way). Picked upstream commits can
bump submodule pointers without moving the checkouts; `git submodule status` shows `+` for those, and a later
`commit -a` would record the old checkout again.

#### Upstream sync 2026-11-10

Upstream Darling became very active (2026-11-06..09: arm64 Linux hosts, launcher hardening, many fixes). darling,
darling-xnu and darlingserver were not merged: upstream xnu and mldr call darlingserver RPCs ours lacks (code
signing, file refs, pthread cancel, system config, platform identity), xnu moves libkqueue into libsystem_kernel,
and the launcher hardening breaks the userns mode (`setgroups` EPERM) and drops darlingserver's `X86SIM_*` and
`DSERVER_*` environment. Fixes that need none of that were cherry-picked (`-x`, so `git log --grep 'cherry picked
from'` lists them):
- **darlingserver** (19): SIGPIPE from dead clients, task_info on dying tasks, truncated datagrams dropped, a reply
  failing for one destination dropped, reply-push pipe closed, descriptor index checks, fork() woken only by its
  fork child's check-in (plus EINTR retry), psynch_cvwait timeout saturation, thread_get/setstatus, fd soft limit,
  physical core count, small duct-tape stubs.
- **darling-xnu** (37): psynch generation numbers and errno, recvfrom flags, lstat, thread_switch without the 1 ms
  sleep, clock_gettime through the host vDSO, signal re-raise on the faulting thread (not the process group),
  signals on threads without a server connection, spawn's CLOEXEC_DEFAULT sparing Darling's descriptors, fork
  failure, pselect timespec, SO_SNDTIMEO, ptrace, vchroot host symlinks, statfs/semctl/futimes/fclonefileat, sysctls.
- **darling** (39): mldr RPC socket and lifetime-pipe placement, CPUID capability bits from the right registers,
  read-only commpage, thread stack guards, segment tail pages, launchd job fixes and XPC opcode-0 routines,
  shellspawn (taken whole up to 40887b5d8, before it waits for the system configuration), wrapgen vector registers,
  libm exp10, clang/MIG/DESTDIR build fixes. CTest stays off (its `test` target collides with shell_cmds').
Merged from upstream: metal2vulkan (all, up to steelbrain's cf06855ac), libkqueue (all but 64f45f2, which needs xnu's signal watch), iokitd
(power assertions, registry/MIG fixes; our no-EGL IOSurfaceRoot, IO master port and MIG deallocate kept; no platform
identity), libxpc, libplatform (AVX2 string routines), libpthread, libunwind, objc4 (now a release build), sqlite,
dyld up to b15ee64 (the hardened-runtime commits after it need xnu's system config and sealing calls).

#### Upstream sync 2026-12-11

Every fork with an `x86sim` branch merged its upstream's default branch, darling, darling-xnu and darlingserver
included (the 2026-11-10 blockers are gone: darlingserver now has the RPCs xnu calls, and upstream's launcher leaves
`setgroups` alone in an unprivileged userns and passes the `X86SIM_*` / `DSERVER_*` environment through). Checked by
building the release AppImage from the merged trees and booting an iPhone 17 Pro (iOS 27.2) to its home screen,
compared with v0.12.8 on the same machine: the same home screen, no crashes. Every fork's mirror branch is synced.
Points to know:
- Merges that git called clean still defined things twice where both sides had added them: xnu's `kern.bootargs`,
  libpthread's `_pthread_workqueue_add_cooperativethreads` (ours kept: upstream's refuses without `__workq_newapi`) and
  `pthread_install_workgroup_functions_np` (upstream's), libplatform's `_platform_memcmp_zero_aligned8` (upstream's),
  and xnu's `os_channel_attr_*` / `openat_authenticated_np` (upstream's; our simcompat stubs dropped). A build is the
  check for those.
- darlingserver: our shared-entry pruning instead of upstream's sweep; both sides' `host_create_mach_voucher` RPC
  kept once at its old place, so no RPC number moved. xnu: upstream's split of Darling's libkernel callbacks
  (`__darling_libkernel_init`, set by darling-Libsystem); `kernel_control.c` without `nosigpipe_created` (our
  SO_NOSIGPIPE table keys each descriptor by its socket's cookie).
- libkqueue: our `KNFL_PARKED` moved to 0x80 (upstream's `KNFL_LATE_EVENT` took 0x20).
- metal2vulkan: upstream reimplemented our handles in untyped argument buffers; reads through a literal `inttoptr`
  (a buffer a function constant removed) ported onto it; `SEMANTICS_VERSION` 2447.
- darling-icu keeps its ICU data (`icudt78l.dat.xz`) in Git LFS on darlinghq's own server: its `.lfsconfig` sets
  `lfs.url = https://git-lfs.darlinghq.org/lubos/darling-icu`, so GitHub's LFS endpoint never has the objects. A
  checkout needs the LFS filter (`git lfs install` before `git submodule update`, as build.yml does); without it the
  file is a 132-byte pointer and Darling's build fails unpacking it ("File format not recognized").
- New upstream submodules point at their upstreams (Chess, iterm, moira, multiversal, OpenSwiftUI,
  OpenAttributeGraph, OpenRenderBox, OpenObservation, OpenCoreGraphics, swift-log, swift-runtime-headers). darling's
  `src/external/dynarmic` (not built: `WITH_DYNARMIC` is off) pins darlinghq/dynarmic's d81542f3, our dynarmic plus
  three commits that route LSE atomics through a compare-exchange callback; it is on x86sim/dynarmic's `darling`
  branch, not merged into `x86sim` (arm64jit's code generation and JIT cache would change with it).

#### metal2vulkan upstream sync 2026-12-13

x86sim/metal2vulkan merged steelbrain's `master` at cf06855ac (125 commits; merge `32621de6`). Checked by the
translator's, runtime's, validation's and conformance's tests, the runtime's device tests on the RTX 5090, RADV and
lavapipe, `mtlvk selftest`, and an iPhone 17 Pro (Settings, Photos, tests/metal's mtlprobe, a framebuffer-fetch
program), each compared with the previous pin (`de040ff8`). Points to know:
- Upstream took our idle trim (`Device::forget_idle_contents`) and the MoltenVK event-semaphore device test, and went
  on with them: the trim's entries take their use's time from the caller, and a command buffer that has not retired
  holds its contents. Our copies were the ones it took, so the files are upstream's now.
- `CommandBuffer::retained_shared_ranges` (ours) ported onto upstream's coherence ranges, which now count the blocks
  a command buffer declares read; its device test takes a `Label` row as upstream's helpers now ask.
- `SEMANTICS_VERSION` 2455 (above ours, 2447, and upstream's, 2454).
- Upstream's coherent colour reads through `VK_EXT_shader_tile_image` need a feedback-loop device that reports
  coherent tile-image reads; neither the RTX 5090 nor RADV offers the extension.

#### metal2vulkan fetch order 2026-12-14

x86sim/metal2vulkan's `x86sim-fetch-order` (on `x86sim` after #5's merge and its two follow-ups: the linear
stand-in's DRM-modifier refusal, `retained_shared_ranges` on upstream's `reads_unbound` / `writes_unbound`) orders a
framebuffer fetch within a draw in the runtime itself: local reads (`VK_KHR_dynamic_rendering_local_read`, rule 2's
twentieth form there) read a colour in place through an input attachment inside the dynamic rendering, and a fetching
point, line or triangle list draw of at most 65,536 primitives is drawn one primitive at a time with a by-region
barrier between them (METAL.md, Next and known gaps). mtlvk's own split (#387) is reverted with it: it split on every
form, through the feedback loop's end and begin of the rendering a triangle (#385's 5.4 s command buffers).

#### Unmodified forks removed 2026-12-12

The 164 forks that held no change of ours (mirror branches only) were deleted, and every submodule that used one,
in darling and in darling-corefoundation, darling-libxpc, darling-metal, darling-nghttp2, xcbuild and dynarmic, points
at its upstream. No upstream pin moved (those six moved only to their `.gitmodules` commits); each is reachable from its upstream's branches or tags (checked, and a fresh
recursive `git submodule update --init` of darling ran clean). In an existing checkout run
`git submodule sync --recursive` once. Checkouts of older x86Sim commits still name the deleted copies.

Pushing needs SSH: the gh OAuth token lacks the `workflow` scope, so HTTPS pushes of upstream
history containing `.github/workflows` are rejected.
