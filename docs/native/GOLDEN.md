# Golden-device seeding (native isim)

Goal: a new device's **first** boot behaves like a warm boot: home in about 10 s, with icons and wallpaper in the first home frame. Measured on an M3 Pro (sbp + GPU), a first boot takes 42–45 s to home, and icons fill in another 10–15 s after that. A warm boot of the same device reaches home in 10.0 s with everything drawn by home+1 s.

## What a first boot does that a warm boot doesn't

Everything below lives in `<dev>/data`:

| Work | Where it lands |
|---|---|
| Data migration (com.apple.datamigrator) | `data/Library/Preferences`, migration markers |
| containermanagerd creates the system, plugin and app-group containers (UUID dirs) | `data/Containers/**`, containermanagerd's DB |
| lsd / installd / pkd register every app and plugin | lsd csstore, `data/Library/MobileInstallation`, pkd DB |
| iconservicesagent renders the icon store (on the GPU; kept only for the render stack that drew it, section 5) | `data/Containers/Shared/SystemGroup/systemgroup.com.apple.lsd.iconscache/Library/Caches/com.apple.IconsCache/<uuid>/` |
| MTLCompilerService compiles RenderBox's pipelines (the grey icon placeholders) | `__METAL_CACHE__` inside that IconsCache dir (MTLSetShaderCachePath) |
| PosterBoard builds the poster/wallpaper snapshots | PosterBoard's container |

Two pieces of state live outside `data` and are already shared host-wide and persistent:
- mtlvk's Metal→Vulkan lowerings in `~/.cache/metal2vulkan-rt` (`MTLVK_PIPELINE_CACHE`).
- Mesa's own shader cache.

## Design

### 1. A stable in-sim device path, so `data/` can be copied as-is

The obstacle: many stores keep the device path as an absolute string (`/Volumes/SystemRoot/<host dev path>/data/...`). Examples are lsd's csstore, containermanagerd, plists and sqlite cells. x86sim solves this with `repath.rs`, which rewrites plists and sqlite, deletes csstores, and so on. That is a lot of machinery.

The native fix is to remove the problem instead (implemented: `tools/native/darling-holder.sh --bind-dev`,
`mkdev.py` `ISIM_STABLE`, `build.sh boot`):
- Before each boot, `build.sh boot` runs `bin/darling --bind-dev <dev> <RuntimeRoot>`. Inside the holder's own
  user+mount namespace, that bind-mounts the device dir at `/opt/isim/dev` and the RuntimeRoot at `/opt/isim/RuntimeRoot`.
  The mount points live in the install tree the holder already binds at `/opt`, so no root is needed. The Darling
  container started next inherits the mounts, and the sim reaches them through vchroot as
  `/Volumes/SystemRoot/opt/isim/{dev,rt}`.
- mkdev (`ISIM_STABLE=1`, the default) emits every path inside the device (`HOME`, `CFFIXED_USER_HOME`,
  `SIMULATOR_*`, logs, the bootstrap plist, LaunchDaemons) as `/Volumes/SystemRoot/opt/isim/dev/...`. It emits
  every runtime path (`DYLD_ROOT_PATH`, `SimulatorRuntimeRoot`, the angels dir, the shared cache) as
  `/Volumes/SystemRoot/opt/isim/RuntimeRoot/...`. It writes `<dev>/.isim-stable` (the real dev and runtime paths) for `boot`.
- Every device, on every host, then sees the same paths, so a plain reflink copy of `data/` is a valid device with
  zero rewrites. Because the runtime path is stable too, the lsd/pkd stores don't depend on where the runtime sits on
  the host, so a golden can even move between hosts.
- Host-facing Linux paths stay real: the mtlvk socket (metalhostd adds `/Volumes/SystemRoot`) and the simfb ring and
  device dir that host tools read (same inode through the bind).
- Why not `$DPREFIX/private/var/isim/dev`, as first planned: Darling mounts its overlay on the prefix when the
  container starts, which would hide a bind made beforehand in the holder's namespace. `/opt` is the holder's own bind.

One device per mount namespace. That is already the case: one launchd_sim per Darling prefix. Running devices concurrently later means one holder (mount ns) per device sharing the read-only parts of the prefix, and that also works with this layout.

**Fallback if the bind mount isn't viable:** fixed-width device dir names (`dev-XXXXXXXX`) plus a same-length byte replace of the device path. Run it only on the files recorded at golden creation (`grep -rl`). sqlite pages and bplist offsets don't move, because the length is unchanged.

### 2. Golden key (`mkdev.py --golden-key <set>`)

```
key = <build>-sha1("v1" | runtime build (24C64) | devicetype json | sorted job set | ISIM_METAL | ISIM_PARK | ISIM_STABLE)[:12]
$ISIM_WORK/golden/<key>/data        the settled data dir (devices are reflink copies of it)
$ISIM_WORK/golden/<key>/meta.json   {created, udid, udid_files[], home_s}
```

The simshim build is deliberately left out of the key. Shim changes rarely change what lands in `data/`, and
`ISIM_GOLDEN=0` or a fresh `build.sh golden` covers the cases where they do.

The Metal shader cache inside it is keyed by the GPU it was compiled for ("Apple M3 Pro (G15S B1) (Vulkan, x86Sim)").
On another Mac it simply misses and recompiles, so it isn't part of the key.

### 3. Making a golden (`build.sh golden`, or `run.sh --make-golden`), once per key per host

1. `ISIM_GOLDEN=0 mkdev golden/<key>.tmp <set>`, then a cold boot to home.
2. Wait until it has settled: the data dir's size has been unchanged for 10 s and no MTLCompilerService is
   compiling (their CPU time is flat; each exits after 30 s idle, `ISIM_MTLC_IDLE`) (at most `ISIM_GOLDEN_WAIT`,
   default 900 s).
3. `darling shutdown`, then `sync`. The kill leaves sqlite databases with their WAL files, which is crash-consistent;
   sqlite replays the WAL on the next open. No SIGTERM choreography is needed.
4. Strip what is volatile or history:
   - `var/log`, `tmp`, `var/run`, `Library/Logs`, `var/db/diagnostics`, `var/db/uuidtext`, `*.lock`;
   - from the device dir: LaunchDaemons, the simfb ring, `framebuffer.bgra`, the mtlvk socket;
   - the temp device's angels dir in the runtime.
5. Record in `meta.json` the files that contain the golden's UDID.
6. `mv` it into place.

### 4. Creating a device (`build.sh device`, automatic when golden/<key> exists; `ISIM_GOLDEN=0` opts out)

1. `mkdev.py --from-golden golden/<key>`: `cp -a --reflink=auto golden/<key>/data <dev>/data`, then `chmod -R u+w`
   and touch `data` (SIMULATOR_BOOT_TIME). On btrfs this copies metadata only, in milliseconds, and costs 0 bytes
   until the device writes.
2. mkdev writes the device-specific files as it does for a fresh device: LaunchDaemons, angels, sim.env, boot.sh,
   capabilities, audio plists, var/run. It keeps the golden's IconState.plist and preferences.
3. UDID: the new device's own UDID replaces the golden's (same 36-char length) in `meta.udid_files` only.

### 5. Icon store: kept only for the render stack that drew it

iconservicesagent draws every app icon on the GPU once (RenderBox, through Metal, so through mtlvk and Borealis or the
translating path) and keeps the bitmaps in the icon store, with RenderBox's pipeline cache in `__METAL_CACHE__`. It
keeps them across boots, and nothing in our stack tells it that the pixels behind them changed. So a store drawn
by a render stack with a bug shows that bug on every later Home, whatever build or mode boots the device, and a golden
carries it into every device seeded from it. That happened on a MacBook Neo: the store of one device, drawn into by
several test builds, held a Safari icon drawn as a plain blue circle (and streaked Settings-row icons), and every later
build showed it in the dock, native and plain, while an M3 Pro, an M4 and an M5 Pro drew the compass (a store on the
M3 Pro had streaked Settings-row icons too). The golden on that MacBook Neo, `24C64-6bc8564fd65e`, was clean: its Safari
bitmaps decode to the compass. With the store dropped the same build drew the compass in both modes.

So the store is tied to the stack that drew it:
- `<dev>/data/var/isim/icons.render` names the render stack that drew the store. Goldens carry it with `data/`.
- `build.sh boot` computes this boot's id before it starts anything, from what the boot runs: a hash of mtlvk, the
  Vulkan driver (`ISIM_AGX_ICD`, the libraries of `VK_DRIVER_FILES` / `VK_ICD_FILENAMES`), simshim and metalhostd,
  plus `native` or `plain`. Nothing overrides it, and nothing skips the check.
- `mkdev.py --icons <id> <dev>` keeps the store when the stamp matches, else drops every `com.apple.IconsCache` of the
  device's system group containers and stamps the id. A store with no stamp (every golden made before this) goes too.

Cost: the first boot of a device with a new stack draws its icons again. On a MacBook Neo that boot reached
home in 21.85 s, against 21.1–23.9 s for warm-store boots of the same device, and its Home shot had every icon. Boots
with the same stack keep the store, so warm boots and a golden's first boot are unchanged. A change of build or mode now
shows that stack's own icons, so a Home shot is evidence for the stack that took it, not for whichever stack drew the
store first.

### 6. Expected result and how it will be checked

- Seeded first boot: home ≈ warm (10 s, against 42–45 s cold), and `tools/native/run.sh 0 1 2` shows icons and wallpaper at home+1 s.
- iconservicesagent log: no "delete previous cache" or "Cache reset". No datamigrator run, no MTLCompilerService.
- Private disk per device after a boot: only what it wrote (`btrfs filesystem du`).
- `devloop.sh` install, launch and tap still work on a seeded device, since containermanagerd resolves app containers under HOME.

### Leanness

The design adds no daemons and no runtime layers: one bind mount per boot, plus a reflink copy at create time. All sim processes get the stable paths. Disk is shared across devices through extents.
