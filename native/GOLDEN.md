# Golden-device seeding (native isim)

Goal: a new device's **first** boot behaves like a warm boot: home in about 10 s, with icons and wallpaper in the first home frame. Measured on m3 (sbp + GPU), a first boot takes 42–45 s to home, and icons fill in another 10–15 s after that. A warm boot of the same device reaches home in 10.0 s with everything drawn by home+1 s.

## What a first boot does that a warm boot doesn't

Everything below lives in `<dev>/data`:

| Work | Where it lands |
|---|---|
| Data migration (com.apple.datamigrator) | `data/Library/Preferences`, migration markers |
| containermanagerd creates the system, plugin and app-group containers (UUID dirs) | `data/Containers/**`, containermanagerd's DB |
| lsd / installd / pkd register every app and plugin | lsd csstore, `data/Library/MobileInstallation`, pkd DB |
| iconservicesagent renders the icon store | `data/Containers/Shared/SystemGroup/systemgroup.com.apple.lsd.iconscache/Library/Caches/com.apple.IconsCache/<uuid>/` |
| MTLCompilerService compiles RenderBox's pipelines (the grey icon placeholders) | `__METAL_CACHE__` inside that IconsCache dir (MTLSetShaderCachePath) |
| PosterBoard builds the poster/wallpaper snapshots | PosterBoard's container |

Two pieces of state live outside `data` and are already shared host-wide and persistent:
- mtlvk's Metal→Vulkan lowerings in `~/.cache/metal2vulkan-rt` (`MTLVK_PIPELINE_CACHE`).
- Mesa's own shader cache.

## Design

### 1. A stable in-sim device path, so `data/` can be copied as-is

The obstacle: many stores keep the device path as an absolute string (`/Volumes/SystemRoot/<host dev path>/data/...`). Examples are lsd's csstore, containermanagerd, plists and sqlite cells. x86sim solves this with `repath.rs`, which rewrites plists and sqlite, deletes csstores, and so on. That is a lot of machinery.

The native fix is to remove the problem instead:
- Each boot bind-mounts `<dev>` onto `$DPREFIX/private/var/isim/dev`. This happens inside the holder's own user+mount namespace (bin/darling-isim already has one), so no root is needed.
- mkdev (`ISIM_STABLE=1`, the default) emits `HOME`, `CFFIXED_USER_HOME`, `SIMULATOR_*`, log paths and so on as `/private/var/isim/dev/...`.
- Every device then sees the same paths, so a plain reflink copy of `data/` is a valid device with zero rewrites.
- Host-facing Linux paths stay real: the mtlvk socket (metalhostd adds `/Volumes/SystemRoot`) and the simfb ring that host tools read.
- Darling's vchroot translates `/private/var/isim/dev` to `$DPREFIX/private/var/isim/dev`. That is a kernel mount point, so `realpath()` inside the sim returns the stable path.

One device per mount namespace. That is already the case: one launchd_sim per Darling prefix. Running devices concurrently later means one holder (mount ns) per device sharing the read-only parts of the prefix, and that also works with this layout.

**Fallback if the bind mount isn't viable:** fixed-width device dir names (`dev-XXXXXXXX`) plus a same-length byte replace of the device path. Run it only on the files recorded at golden creation (`grep -rl`). sqlite pages and bplist offsets don't move, because the length is unchanged.

### 2. Golden key

```
key = sha1(runtime build (24C64) | devicetype json | mkdev job set + ISIM_METAL + ISIM_PARK | simshim build id)
golden/<key>/data   (read-only)
golden/<key>/meta.json  {created, source run, udid, udid_files[], home_s, icons_s}
```

The Metal shader cache inside it is keyed by the GPU it was compiled for ("Apple M3 Pro (G15S B1) (Vulkan, x86Sim)"). On another Mac it simply misses and recompiles, so it isn't part of the key.

### 3. Making a golden (`isim golden make <set>`), once per key per host

1. `mkdev golden/<key>.tmp <set>`, then a cold boot.
2. Wait until it has settled:
   - "Dismissing boot logo";
   - the IconsCache dir size has stayed unchanged for 5 s;
   - no MTLCompilerService is running;
   - idle CPU is below 5% for 5 s.
3. Clean shutdown: SIGTERM launchd_sim, so jobs exit and sqlite WALs checkpoint, then `darling shutdown`.
4. Strip what is volatile or history:
   - `var/log/*`, `tmp/*`, `var/run/*` (sockets, pids), `Library/Logs`;
   - `var/db/diagnostics` and uuidtext (os_log archives);
   - `simfb.ring`, `framebuffer.bgra`, `*.lock`.
5. Record the files that contain the golden's UDID (`grep -rlF <udid>`). The list is expected to be empty or tiny.
6. `mv` it into place and `chmod -R a-w`. Optionally use a read-only btrfs snapshot, if unprivileged snapshots are allowed there.

### 4. Creating a device (`mkdev <dev> <set>` when golden/<key> exists)

1. `cp -a --reflink=always golden/<key>/data <dev>/data`. This copies metadata only on btrfs, in milliseconds, and costs 0 bytes until the device writes.
2. mkdev writes the device-specific files as it does today: LaunchDaemons, angels, sim.env, boot.sh, capabilities, audio plists. It leaves IconState.plist alone if it is already present.
3. UDID: give the device a new UDID and do a same-length (36-char) replace only in `meta.udid_files`.

### 5. Expected result and how it will be checked on m3

- Seeded first boot: home ≈ warm (10 s, against 42–45 s cold), and `bootshots.sh <dev> run 0 1 2` shows icons and wallpaper at home+1 s.
- iconservicesagent log: no "delete previous cache" or "Cache reset". No datamigrator run, no MTLCompilerService.
- Private disk per device after a boot: only what it wrote (`btrfs filesystem du`).
- `devloop.sh` install, launch and tap still work on a seeded device, since containermanagerd resolves app containers under HOME.

### Leanness

The design adds no daemons and no runtime layers: one bind mount per boot, plus a reflink copy at create time. All sim processes get the stable paths. Disk is shared across devices through extents.
