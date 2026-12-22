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
# native_settings: the settings in effect, one KEY=VALUE a line, sorted
native_settings() {
	local k
	for k in "${!ISIM_AGX_@}" ISIM_MTLVK_BIN MESA_SHADER_CACHE_DISABLE VK_DRIVER_FILES VK_LOADER_LAYERS_DISABLE; do
		[ -z "${!k+x}" ] || echo "$k=${!k}"
	done
}
