//! Native mode: the phone's arm64 code runs on the host CPU as it is, with no translator.
//!
//! On an x86_64 host every phone process is an arm64 Mach-O that Darling's mldr hands to libarm64jit (arm64host), and
//! the launcher keeps that translator fed: the AOT image (build, check, autoupdate, the pool's wait for it), the
//! per-device JIT cache and AOT placement table (X86SIM_A64_JITCACHE_DIR, placement.txt), the translator's settings
//! and facts (jitconf, key.rs), its malloc arenas and log switches in sim.env, and host checks that libarm64jit.so and
//! arm64host exist.
//!
//! On an aarch64 host (an Apple silicon Mac running Linux, 16 KiB pages) mldr maps the same Mach-O and jumps into it:
//! none of that exists or is needed. Native mode skips all of it with an early return at each place that would touch
//! it; everything else (simhost starting launchd_sim, the mtlvk GPU helper, the simfb ring, simhid, the services, the
//! limits) is the same in both modes.
//!
//! The mode follows the build's architecture: on in an aarch64 build, off in an x86_64 one. `X86SIM_NATIVE=0` turns it
//! off on aarch64 (nothing then runs the phone; only for comparing the two paths) and `X86SIM_NATIVE=1` turns it on
//! on x86_64 (a debugging aid: the JIT/AOT side is skipped but the phone still needs the translator to run). The value
//! may come from the environment or from x86sim.env / limits.env: cli/lib/config.sh exports it and `x86sim` applies
//! config.sh before anything runs.
//!
//! A host with no setuid Darling install (a rootless user-namespace wrapper instead) points X86SIM_DARLING_BIN at
//! that program; config.sh then derives X86SIM_DARLING from it rather than from `$X86SIM_PREFIX/bin/darling`.

/// Whether this process runs phones natively (see the module comment)
pub fn native() -> bool {
    decide(std::env::var("X86SIM_NATIVE").ok().as_deref(), cfg!(target_arch = "aarch64"))
}

/// `X86SIM_NATIVE`'s value (unset or empty: the build's default; 0 / 1 and their spelled-out forms: off / on; anything
/// else: the default)
fn decide(v: Option<&str>, default: bool) -> bool {
    match v.map(str::trim).map(str::to_ascii_lowercase).as_deref() {
        Some("1" | "yes" | "true" | "on") => true,
        Some("0" | "no" | "false" | "off") => false,
        _ => default,
    }
}

#[cfg(test)]
mod tests {
    use super::decide;

    #[test]
    fn default_follows_the_build_and_the_switch_overrides_it() {
        assert!(decide(None, true));
        assert!(!decide(None, false));
        assert!(decide(Some(""), true));
        assert!(!decide(Some(""), false));
        assert!(!decide(Some("0"), true));
        assert!(decide(Some("1"), false));
        assert!(decide(Some(" On "), false));
        assert!(!decide(Some("false"), true));
        assert!(decide(Some("bogus"), true));
        assert!(!decide(Some("bogus"), false));
    }
}
