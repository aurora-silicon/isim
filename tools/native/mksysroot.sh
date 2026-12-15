#!/usr/bin/env bash
# Build an aarch64 Arch Linux ARM sysroot for cross-compiling Darling's Linux side
# (mldr, darlingserver, hosttools and the wrap_elf()'d libraries) on an x86_64 host.
#
#   tools/native/mksysroot.sh <sysroot-dir>
#
# Rootless: pacman runs under fakeroot with a private config, database and cache,
# no install scriptlets and no hooks. Nothing outside <sysroot-dir> is touched.
# Re-running it updates the sysroot in place.
#
# Needs pacman, fakeroot and network access to an Arch Linux ARM mirror
# (ISIM_ALARM_MIRROR, default http://mirror.archlinuxarm.org).
#
# Package signatures: pacman checks them when ISIM_ALARM_KEYRING points at an
# unpacked archlinuxarm-keyring (archlinuxarm.gpg + -trusted); otherwise the
# packages are taken unsigned-checked (SigLevel = Never), which is fine for a
# build sysroot whose output is rebuilt from source anyway.
set -euo pipefail

root=${1:?usage: mksysroot.sh <sysroot-dir>}
mkdir -p "$root"
root=$(cd "$root" && pwd)
mirror=${ISIM_ALARM_MIRROR:-http://mirror.archlinuxarm.org}
state="$root/.pacman"
mkdir -p "$state"/{db,cache,hooks,gnupg} "$root/var/lib/pacman"

# what Darling's cross build reads from the target:
#  toolchain: glibc, linux-api-headers, gcc (crt files, libstdc++ headers/libs)
#  darlingserver: openssl (+ openssl-3: libcrypto.so.3 for Fedora targets), libxml2, fmt; hosttools: dbus
#  wrap_elf() (src/native, src/external/*): wayland, libxkbcommon, libglvnd (EGL/GL),
#  glu, libx11, libxrandr, libxcursor, libxext, libxi, cairo, dbus, fontconfig,
#  freetype2, fuse2, giflib, libjpeg-turbo, libpng, libtiff, libxkbfile, libpulse,
#  ffmpeg (avcodec/avformat/avutil/swresample/swscale)
pkgs=(
	glibc linux-api-headers gcc gcc-libs
	openssl openssl-3 libxml2 fmt dbus
	wayland libxkbcommon libglvnd mesa glu
	libx11 libxrandr libxcursor libxext libxi libxkbfile
	cairo fontconfig freetype2 fuse2 giflib libjpeg-turbo libpng libtiff
	libpulse ffmpeg
)

siglevel="Never"
if [ -n "${ISIM_ALARM_KEYRING:-}" ]; then
	siglevel="Required DatabaseOptional"
fi

cat >"$state/pacman.conf" <<EOF
[options]
RootDir     = $root
DBPath      = $root/var/lib/pacman
CacheDir    = $state/cache
HookDir     = $state/hooks
GPGDir      = $state/gnupg
LogFile     = $state/pacman.log
Architecture = aarch64
SigLevel    = $siglevel
LocalFileSigLevel = Optional
DisableSandbox
ParallelDownloads = 8
NoExtract   = usr/share/man/* usr/share/doc/* usr/share/info/* usr/share/locale/* usr/share/i18n/* usr/share/libalpm/hooks/*

[core]
Server = $mirror/\$arch/\$repo
[extra]
Server = $mirror/\$arch/\$repo
[alarm]
Server = $mirror/\$arch/\$repo
EOF

if [ -n "${ISIM_ALARM_KEYRING:-}" ] && [ ! -e "$state/gnupg/pubring.gpg" ] && [ ! -e "$state/gnupg/pubring.kbx" ]; then
	# e.g. ISIM_ALARM_KEYRING=/usr/share/pacman/keyrings copied from an Arch Linux ARM box
	pk=(fakeroot -- pacman-key --config "$state/pacman.conf" --gpgdir "$state/gnupg")
	"${pk[@]}" --init
	"${pk[@]}" --add "$ISIM_ALARM_KEYRING/archlinuxarm.gpg"
	cut -d: -f1 "$ISIM_ALARM_KEYRING/archlinuxarm-trusted" | while read -r k; do
		[ -n "$k" ] && "${pk[@]}" --lsign-key "$k" >/dev/null
	done
fi

fakeroot -- pacman --config "$state/pacman.conf" --noconfirm --noscriptlet --needed \
	-Sy "${pkgs[@]}"

# absolute symlinks inside the sysroot (e.g. lib -> usr/lib is relative, but some
# packages ship /usr/lib/libfoo.so -> /usr/lib/libfoo.so.N) resolve against the
# sysroot when the linker gets --sysroot; nothing to rewrite.
echo "sysroot ready: $root ($(du -sh "$root" | cut -f1))"
