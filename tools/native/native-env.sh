# shellcheck shell=bash
# The native compiler's settings of a work dir: $ISIM_WORK/native.env, read by build.sh and isim, so that a phone started
# from a shell, by another program or at login (isim prewarm --at-login) uses the same compiler server, driver and mtlvk.
# A KEY=VALUE a line, the value as it stands (no quotes, no $VARIABLES); lines that start with # are comments. A caller
# with settings of its own (any ISIM_AGX_* or ISIM_MTLVK_BIN) uses only those: the two are never mixed.

# native_env: exports the file's settings; NATIVE_OWN=1 when the caller has its own
native_env() {
	NATIVE_FILE=$ISIM_WORK/native.env NATIVE_OWN=
	if [ -n "${!ISIM_AGX_*}${ISIM_MTLVK_BIN+x}" ]; then NATIVE_OWN=1; return 0; fi
	[ -e "$NATIVE_FILE" ] || return 0
	local line at=0
	while IFS= read -r line || [ -n "$line" ]; do
		at=$((at + 1))
		case $line in
		'' | '#'*) ;;
		ISIM_AGX_[A-Z]*=* | ISIM_MTLVK_BIN=* | VK_DRIVER_FILES=* | VK_LOADER_LAYERS_DISABLE=* | MESA_SHADER_CACHE_DISABLE=*)
			export "${line%%=*}=${line#*=}" ;;
		*) die "$NATIVE_FILE:$at: not a native setting: $line" ;;
		esac
	done < "$NATIVE_FILE"
}
# native_helpers: one line when the native compiler can't be as fast as this version makes it, because the two libraries
# that `x86sim dev setup metal` builds for it are missing or another version's. An update doesn't renew them, and the
# server works with the old ones too, so a boot and the doctor say it. The setup keeps the source of each library beside
# it (SHIMS in metal.rs); up to v15 it kept none. Nothing is said about a toolchain that the setup didn't install: the
# command would not change it.
native_helpers() {
	[ -n "${ISIM_AGX_SOCKET:-}" ] || return 0
	local root=${N%/*/*} metal tc lib src what=
	metal=$(realpath -e "${XDG_DATA_HOME:-$HOME/.local/share}/omarchy-apple-dev/metal" 2> /dev/null) || return 0
	# the server names the toolchain it uses. One from v15 doesn't, nor one that isn't up; one that was killed may have
	# left the name of a toolchain that is gone
	tc=$(realpath -e "$ISIM_AGX_SOCKET.toolchain" 2> /dev/null) || tc=$(realpath -e "$metal/current" 2> /dev/null) || return 0
	[ "${tc%/*}" = "$metal" ] || return 0
	for lib in metalshim:metal-shim oncczygote:oncc-zygote; do
		src=$root/build/${lib#*:}.c lib=$tc/lib${lib%:*}.dylib
		[ -r "$src" ] || return 0
		if [ ! -f "$lib" ]; then what=missing; break; fi
		{ [ "$(< "$src")" = "$(< "$lib.source")" ]; } 2> /dev/null || what="from another isim version"
	done
	# the launcher first: it has the libraries' source in it, and an update of the checkout doesn't build it
	[ -z "$what" ] || printf '%s\n' "the native compiler is slower than it could be: its helper libraries are $what. To renew them: (cd $(printf %q "$root") && tools/native/build.sh launcher && cli/x86sim dev setup metal --native), then restart the compiler server"
}
# native_settings: the settings in effect, one KEY=VALUE a line, sorted
native_settings() {
	local k
	for k in "${!ISIM_AGX_@}" ISIM_MTLVK_BIN MESA_SHADER_CACHE_DISABLE VK_DRIVER_FILES VK_LOADER_LAYERS_DISABLE; do
		[ -z "${!k+x}" ] || echo "$k=${!k}"
	done
}
