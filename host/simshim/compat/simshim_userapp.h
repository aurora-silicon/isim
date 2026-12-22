// x86Sim: is this process a user-installed app (or one of its extensions)? Its executable lies under the device's
// data directory's Containers/Bundle/Application/ (where installd puts what simctl install / the App Store installs;
// data is SIMULATOR_SHARED_RESOURCES_DIRECTORY, which launchd_sim gives every job). An absolute prefix, never a name
// list: backboardd, SpringBoard, every daemon and the apps the runtime ships under /Applications (Settings, Safari,
// Maps) are system processes. Header-only so tests/metal/native/test_families_user_app.py builds it on the host.
#ifndef SIMSHIM_USERAPP_H
#define SIMSHIM_USERAPP_H
#include <stdbool.h>
#include <stdint.h>
#include <string.h>

static inline bool shim_user_app(const char* exe, const char* data)
{
	static const char sub[] = "/Containers/Bundle/Application/";
	if (!exe || !data || data[0] != '/')
		return false;
	size_t n = strlen(data);
	while (n > 1 && data[n - 1] == '/')
		n--;
	if (n == 1)   // data "/": no device directory
		return false;
	return strncmp(exe, data, n) == 0 && strncmp(exe + n, sub, sizeof sub - 1) == 0 && exe[n + sizeof sub - 1] &&
		exe[n + sizeof sub - 1] != '/';
}

// metalhostd's profile for translation: Mac2, and libsimshim's Apple1 to 7 (image cube arrays, no imageblocks)
#define SHIM_PROFILE_TRANSLATION 10001

// The feature profile a process answers, from the host's (the client's _hostFeatureProfile: what mtlvk's HELLO sent).
// A system process answers 1 (Apple1 and Apple2, Apple's own simulator client) whatever the host's. A user app answers
// the host's, a native build's GPU profile (10, or 12 on g17s), but a translating build's host profile stays 1 (HELLO
// 1, as before per-process families): its system processes then see profile 1 end to end, the _hostFeatureProfile and
// the limits MTLSimDriver derives from it included, and only a user app answers the translation profile.
static inline uint64_t shim_process_profile(uint64_t host, bool user)
{
	if (!user)
		return host > 1 ? 1 : host;
	return host == 1 ? SHIM_PROFILE_TRANSLATION : host;
}

#endif
