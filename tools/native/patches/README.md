# Darling patches for native arm64

These are the commits the native path needs on top of the `isim` branches of the aurora-silicon Darling forks,
kept here as `git format-patch` series until they land on those branches. `tools/native/build.sh fetch` applies
each series with `git am` in its submodule. A series that is already in the checkout is skipped: the step checks
each patch's subject against the submodule's log.

| Directory | Submodule (in `external/darling`) | Base (fork `isim` = the gitlink in isim-darling 169e8a6b) |
|---|---|---|
| `darling/` | `.` (isim-darling itself) | `169e8a6b` |
| `darlingserver/` | `src/external/darlingserver` (isim-darlingserver) | `547e8acb` |
| `xnu/` | `src/external/xnu` (isim-darling-xnu) | `b76a53c4` |
| `dyld/` | `src/external/dyld` (isim-darling-dyld) | `0b393bad` |

What they do:

- **darling** 0001: build `sourcekitdInProc` only when the toolchain has an x86_64 slice. Without the patch an
  aarch64 configure fails.
- **darlingserver**
  - 0001: `copyinmsg`/`copyoutmsg` on arm64 too.
  - 0002: no assert on bank thread groups, which Darling doesn't have.
  - 0003: accept the arm64 Linux user address range (48-bit VA) in region lookups.
  - 0004: round guest memfd imports (syscall 599, zero-copy Metal buffers) and frozen copies by the host page
    (16 KiB on Apple silicon).
- **xnu**
  - 0001: build x86Sim's emulation additions for aarch64: bsdthread_register's stack pointer, the workqueue
    entry jump, and `darling_stat64_t` in place of `struct stat64`.
  - 0002: align `mincore` to the host page.
  - 0003: `hw.pagesize` answers the host page size, not 4096.
- **dyld** (dyld_sim)
  - 0001: rewrite Darwin TSD reads (`mrs tpidrro_el0`, which reads 0 on Linux) and CPU number reads in the
    simulator's images and shared cache.
  - 0002: record the rewrite sites per shared-cache mapping in `/private/var/db/dyld/isim-tsd/`, so later
    processes skip the scan.
  - 0003: handle reads masked with `#0xfffffffffff8`.

docs/NATIVE.md explains why each one is needed.

Regenerate a series after changing a fork checkout:
`git -C external/darling/src/external/<sub> format-patch --no-signature --zero-commit -o tools/native/patches/<dir> <base>..HEAD`.
