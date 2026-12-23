//! Apple's Metal shader compiler (`metal` and `metallib`), downloaded straight from Apple's public MobileAsset
//! catalogue (no Mac, no Apple ID) and run under Darling.
//!
//! Installed into `$XDG_DATA_HOME/omarchy-apple-dev/metal/metal-<build>` with `current` pointing at it (same layout
//! as `swiftbuild`): outside x86Sim's own files, so an AppImage (a read-only mount) can install it and it persists
//! across updates. The download waits in `metal/downloads/` until the install is done, so an interrupted one resumes.
//! Also finds a checkout's `sdks/metal-<build>` (made by an older `build/metal-toolchain.py`) or an explicit
//! `X86SIM_METAL_TOOLCHAIN`.
//!
//! This is the one implementation: `build/linux-metal.sh` (xcrun's `metal` / `metallib` in the Linux build of x86Sim
//! itself) runs `x86sim tool metal|metallib`.
//!
//! Apple's asset is universal. An install keeps the slice that Darling runs on this host (`x86_64`, or `arm64` on an
//! aarch64 host, where isim's native Darling runs it). `--arch` installs another host's slice into
//! `metal/<arch>/metal-<build>` instead, so a build host can prepare the arm64 compiler for the Macs
//! (tests/metal/native/oncc.py runs it there).
use super::super::status::Piece;
use super::super::{data_dir, home, sdk_bundle, shims, stream, tempdir, which};
use super::{tc_command, Say};
use crate::aot::{repo_root, scratch};
use anyhow::{bail, Context, Result};
use std::ffi::{OsStr, OsString};
use std::io::Write;
use std::os::unix::process::ExitStatusExt;
use std::path::{Component, Path, PathBuf};
use std::process::{Command, Stdio};

/// Xcode 27.2's Metal toolchain build (matches the 27.2 SDKs and runtimes)
pub const PINNED: &str = "27B47";
const ASSET_TYPE: &str = "com.apple.MobileAsset.MetalToolchain";
const KEEP: &[&str] = &["bin/metal", "bin/air-lld", "bin/metallib", "lib/clang", "lib/metalfe", "ToolchainInfo.plist"];
const NATIVE_RUNTIME: &str = "lib/applegpu-nt";
const NATIVE: &[&str] = &["bin/air-nt", "bin/applegpu-nt", "lib/libapplegpu-nt.dylib", "lib/libMTLPasses.dylib"];
// air-nt reads its plugins relative to the toolchain. The stock config also loads
// legacy platform wrappers which require several more compiler generations.
const NATIVE_CONFIG: &str = "- plugin: native
  path: lib/libapplegpu-nt.dylib
- plugin: native
  path: lib/libMTLPasses.dylib
";
const SHIM_C: &str = include_str!("../../../../../../build/metal-shim.c");
/// Parks a tool after start-up so oncc.py runs each request in a fork of it (tests/metal/native/oncc.py)
const ZYGOTE_C: &str = include_str!("../../../../../../build/oncc-zygote.c");
/// What [`build_shim`] makes, and from what
const SHIMS: [(&str, &str); 2] = [("libmetalshim.dylib", SHIM_C), ("liboncczygote.dylib", ZYGOTE_C)];
const DVIEW: &str = "/Volumes/SystemRoot";

pub fn metal_dir() -> PathBuf {
    data_dir("metal")
}

/// The Mach-O slice Darling runs on this host
pub fn host_arch() -> &'static str {
    if cfg!(target_arch = "aarch64") {
        "arm64"
    } else {
        "x86_64"
    }
}

/// Where the toolchain for ARCH is installed: the data dir for this host's slice, `metal/<arch>` for another one (never
/// picked by [`installed`], which runs tools on this host)
pub fn arch_dir(arch: &str) -> PathBuf {
    if arch == host_arch() {
        metal_dir()
    } else {
        metal_dir().join(arch)
    }
}

/// The macOS target a slice's shim is built for (Darling's arm64 libSystem starts at macOS 11)
fn shim_target(arch: &str) -> Result<&'static str> {
    match arch {
        "x86_64" => Ok("x86_64-apple-macos10.15"),
        "arm64" => Ok("arm64-apple-macos11.0"),
        a => bail!("{a:?} is not a Metal toolchain slice (arm64 or x86_64)"),
    }
}

/// The installed Metal toolchain directory, if any: `$X86SIM_METAL_TOOLCHAIN`, else `data_dir("metal")/current` (or
/// newest `metal-*` there), else a repo checkout's `sdks/metal-*` (`build/metal-toolchain.py`).
pub fn installed() -> Option<PathBuf> {
    if let Some(p) = std::env::var_os("X86SIM_METAL_TOOLCHAIN").filter(|v| !v.is_empty()).map(PathBuf::from) {
        if has_metal_bin(&p) {
            return Some(p);
        }
    }
    let dir = metal_dir();
    let cur = dir.join("current");
    if has_metal_bin(&cur) {
        return Some(std::fs::canonicalize(&cur).unwrap_or(cur));
    }
    if let Some(p) = find_in_dir(&dir) {
        return Some(p);
    }
    find_in_dir(&repo_root().join("sdks"))
}

fn has_metal_bin(dir: &Path) -> bool {
    dir.join("bin/metal").is_file()
}

fn has_native_files(dir: &Path) -> bool {
    NATIVE.iter().all(|p| dir.join(p).is_file())
        && std::fs::read_dir(dir.join(NATIVE_RUNTIME)).is_ok_and(|mut entries| {
            entries.any(|e| e.is_ok_and(|f| f.path().extension() == Some(OsStr::new("metallib"))))
        })
}

fn configure_native(dir: &Path) -> Result<()> {
    let config = dir.join("lib/air-nt/config.yaml");
    if std::fs::read_to_string(&config).as_deref().ok() != Some(NATIVE_CONFIG) {
        std::fs::create_dir_all(dir.join("lib/air-nt"))?;
        std::fs::write(config, NATIVE_CONFIG)?;
    }
    Ok(())
}

fn find_in_dir(dir: &Path) -> Option<PathBuf> {
    let entries: Vec<String> = std::fs::read_dir(dir)
        .into_iter()
        .flatten()
        .flatten()
        .map(|e| e.file_name().to_string_lossy().into_owned())
        .filter(|n| n.starts_with("metal-") || n.starts_with("metal-toolchain-"))
        .collect();
    // prefer the pinned build, then reverse-sorted (newest build first)
    for prefix in [format!("metal-{PINNED}"), format!("metal-toolchain-{PINNED}")] {
        let p = dir.join(&prefix);
        if has_metal_bin(&p) {
            return Some(p);
        }
    }
    let mut rest = entries;
    rest.sort();
    rest.reverse();
    rest.into_iter().map(|n| dir.join(n)).find(|p| has_metal_bin(p))
}

fn build_label(dir: &Path) -> String {
    let name = dir.file_name().map(|n| n.to_string_lossy().into_owned()).unwrap_or_default();
    if let Some(b) = name.strip_prefix("metal-toolchain-").or_else(|| name.strip_prefix("metal-")) {
        return b.to_string();
    }
    "custom".to_string()
}

pub fn piece() -> Piece {
    match installed() {
        Some(dir) if dir.join("libmetalshim.dylib").is_file() => Piece::new(
            "metal",
            "Metal toolchain",
            "ok",
            format!("Metal toolchain {} ({})", build_label(&dir), dir.display()),
            "",
        ),
        Some(dir) => Piece::new(
            "metal",
            "Metal toolchain",
            "warn",
            format!("Metal toolchain {} in {} is missing libmetalshim.dylib", build_label(&dir), dir.display()),
            "x86sim dev setup metal",
        ),
        None => Piece::new(
            "metal",
            "Metal toolchain",
            "warn",
            "not installed (apps with .metal shaders need it; about 840 MB from Apple, no Apple ID)",
            "x86sim dev setup metal",
        ),
    }
}

fn find_tool(names: &[&str]) -> Option<PathBuf> {
    let app_bin = std::fs::canonicalize(repo_root().join("tools")).ok().and_then(|t| t.parent().map(|p| p.join("bin")));
    for n in names {
        let bundled = repo_root().join("bin").join(n);
        if bundled.is_file() {
            return Some(bundled);
        }
        if let Some(p) = app_bin.as_ref().map(|b| b.join(n)).filter(|p| p.is_file()) {
            return Some(p);
        }
        let local = home().join(".local/bin").join(n);
        if local.is_file() {
            return Some(local);
        }
        if let Some(p) = which(n) {
            return Some(p);
        }
    }
    None
}

fn macos_sdk() -> Option<PathBuf> {
    let sdks_dir = crate::dev::sdks_dir(&sdk_bundle(), "MacOSX");
    let direct = sdks_dir.join("MacOSX.sdk");
    if direct.is_dir() {
        return Some(direct);
    }
    if let Ok(rd) = std::fs::read_dir(&sdks_dir) {
        let mut cands: Vec<PathBuf> = rd
            .flatten()
            .map(|e| e.path())
            .filter(|p| p.is_dir() && p.file_name().is_some_and(|n| n.to_string_lossy().starts_with("MacOSX") && n.to_string_lossy().ends_with(".sdk")))
            .collect();
        cands.sort();
        if let Some(p) = cands.pop() {
            return Some(p);
        }
    }
    let repo_sdk = repo_root().join("sdks/MacOSX.sdk");
    repo_sdk.is_dir().then_some(repo_sdk)
}

/// Compiles `build/metal-shim.c` into `<dst>/libmetalshim.dylib` and `build/oncc-zygote.c` into
/// `<dst>/liboncczygote.dylib` (macOS ARCH) using clang + ld64.lld + MacOSX.sdk.
pub fn build_shim(dst: &Path, arch: &str, say: Say) -> Result<()> {
    for (name, source) in SHIMS {
        build_dylib(dst, arch, source, name, say)?;
        // only now: a build that was interrupted is made again
        std::fs::write(shim_source(dst, name), source)?;
    }
    Ok(())
}

/// The source that the dylib NAME in DIR was built from
fn shim_source(dir: &Path, name: &str) -> PathBuf {
    dir.join(format!("{name}.source"))
}

/// Whether DIR has the dylibs of [`build_shim`] as this version makes them: a toolchain that an older version installed
/// has that version's
fn has_current_shims(dir: &Path) -> bool {
    SHIMS.iter().all(|(name, source)| dir.join(name).is_file() && std::fs::read(shim_source(dir, name)).is_ok_and(|s| s == source.as_bytes()))
}

/// Brings the dylibs of the installed toolchain DIR to this version with BUILD. Where that fails, for want of a
/// MacOSX.sdk say, an older version's stay: the compiler works with them, only without what is new. The first one is all
/// it needs, and all that a toolchain from before the second one has.
fn renew_shims(dir: &Path, build: impl FnOnce(Say) -> Result<()>, say: Say) -> Result<()> {
    if has_current_shims(dir) {
        return Ok(());
    }
    say("== metal: build shim");
    match build(&mut *say) {
        Err(e) if dir.join(SHIMS[0].0).is_file() => say(&format!("metal: {e:#}. The libraries of an older version stay; run this again to renew them")),
        other => other?,
    }
    Ok(())
}

fn build_dylib(dst: &Path, arch: &str, source: &str, name: &str, say: Say) -> Result<()> {
    let target = shim_target(arch)?;
    let sdk = macos_sdk().context("no MacOSX.sdk found (run x86sim dev setup sdks, or dev setup sdk with an Xcode.xip)")?;
    let src = dst.join(format!(".{name}.c"));
    std::fs::write(&src, source)?;
    let (out, new) = (dst.join(name), dst.join(format!(".{name}.new")));
    let mut c = tc_command("clang");
    c.arg("-fuse-ld=lld");
    let ld = sdk_bundle().join("toolset/bin/ld64.lld");
    if ld.is_file() {
        c.arg(format!("--ld-path={}", ld.display()));
    }
    c.args(["-isysroot"])
        .arg(&sdk)
        .args(["-target", target, "-dynamiclib", "-install_name"])
        .arg(&out)
        .args(["-O1", "-Wno-unused-command-line-argument", "-o"])
        .arg(&new)
        .arg(&src);
    let rc = stream(c, say);
    let _ = std::fs::remove_file(&src);
    // the one that is there stays until the new one is whole: a compile that fails removes what it was to write
    if !(rc? == 0 && new.is_file()) {
        let _ = std::fs::remove_file(&new);
        bail!("compiling {name} failed");
    }
    std::fs::rename(&new, &out)?;
    Ok(())
}

fn find_dmg(dir: &Path) -> Option<PathBuf> {
    let mut best: Option<(u64, PathBuf)> = None;
    fn walk(dir: &Path, best: &mut Option<(u64, PathBuf)>) {
        for e in std::fs::read_dir(dir).into_iter().flatten().flatten() {
            let p = e.path();
            if e.file_type().is_ok_and(|t| t.is_dir()) {
                walk(&p, best);
            } else if p.extension().is_some_and(|x| x == "dmg") {
                let sz = e.metadata().map(|m| m.len()).unwrap_or(0);
                if best.as_ref().is_none_or(|(b, _)| sz > *b) {
                    *best = Some((sz, p));
                }
            }
        }
    }
    walk(dir, &mut best);
    best.map(|(_, p)| p)
}

/// An Apple build id as gdmf and Xcode spell it (27B47, 26A5279m): letters and digits only. It names a directory and a
/// file below the data dir, so nothing else gets that far.
fn valid_build(b: &str) -> bool {
    (1..=16).contains(&b.len()) && b.bytes().all(|c| c.is_ascii_alphanumeric())
}

/// Where a download of BUILD's archive lives until the install is done: a stable path (no pid), so `curl -C -` resumes
/// what an interrupted run left there
fn partial_download(root: &Path, build: &str) -> PathBuf {
    root.join("downloads").join(format!("metal-{build}.aar"))
}

/// `x86sim dev setup metal [BUILD] [--native] [--arch arm64|x86_64]`
pub fn install(build: Option<&str>, native: bool, arch: Option<&str>, say: Say) -> Result<i32> {
    let build = build.filter(|b| !b.is_empty()).unwrap_or(PINNED);
    anyhow::ensure!(valid_build(build), "{build:?} is not an Apple build id (letters and digits, like {PINNED})");
    let arch = arch.unwrap_or(host_arch());
    shim_target(arch)?;
    say(&format!("== metal: install {build} ({arch})"));
    // the download is shared by every slice's install: one archive, resumed by whichever runs next
    let top = metal_dir();
    let root = arch_dir(arch);
    let name = format!("metal-{build}");
    let dest = root.join(&name);
    std::fs::create_dir_all(&root)?;
    // one install at a time: two would write the same partial download
    let lock = std::fs::OpenOptions::new().create(true).truncate(false).write(true).open(top.join(".install.lock"))?;
    if !flock(&lock, libc::LOCK_EX | libc::LOCK_NB)? {
        bail!("another x86sim dev setup metal is running ({})", root.display());
    }

    let upgrade = has_metal_bin(&dest);
    if upgrade {
        renew_shims(&dest, |say| build_shim(&dest, arch, say), say)?;
        if !native || has_native_files(&dest) {
            if native {
                configure_native(&dest)?;
            }
            link_current(&root, &name)?;
            say(&format!("metal: already installed at {}", dest.display()));
            return Ok(0);
        }
    }

    if find_tool(&["ipsw"]).is_none() {
        super::device::install_ipsw(say)?;
    }
    let ipsw = find_tool(&["ipsw"]).context("ipsw not found (https://github.com/blacktop/ipsw)")?;
    let sevenz = find_tool(&["7zz", "7z"]).context("7z / 7zz not found (install 7-Zip: the toolchain is in a disk image)")?;
    let lipo = shims::llvm_lipo().context("no lipo found (install the Darwin SDK or llvm-lipo)")?;
    if !upgrade && macos_sdk().is_none() {
        bail!("no MacOSX.sdk found (run x86sim dev setup sdks, or dev setup sdk with an Xcode.xip)");
    }

    say("== metal: query Apple catalogue");
    let body = serde_json::json!({
        "AssetAudience": crate::runtimefetch::XCODE_SIM_AUDIENCE,
        "AssetType": ASSET_TYPE,
        "ClientVersion": 2,
        "CertIssuanceDay": "2023-12-10",
        "RequestedBuild": build,
        "Build": build,
        "BuildVersion": build,
    });
    let resp = crate::runtimefetch::gdmf(&body)?;
    let asset = resp["Assets"]
        .as_array()
        .into_iter()
        .flatten()
        .find(|a| a["Build"].as_str() == Some(build))
        .cloned()
        .with_context(|| format!("gdmf has no Metal toolchain for build {build}"))?;
    let url = crate::runtimefetch::url(&asset);
    let size = asset["_DownloadSize"].as_u64().context("no _DownloadSize in Metal toolchain asset")?;
    let key = asset["ArchiveDecryptionKey"].as_str().context("no ArchiveDecryptionKey in Metal toolchain asset")?;

    let aar = partial_download(&top, build);
    std::fs::create_dir_all(aar.parent().unwrap())?;
    let have = || std::fs::metadata(&aar).map(|m| m.len()).unwrap_or(0);
    if have() > size {
        let _ = std::fs::remove_file(&aar);
    }
    if have() == 0 {
        say(&format!("== metal: download {build} ({:.0} MB)", size as f64 / 1e6));
    } else {
        say(&format!("== metal: download {build} ({:.0} MB, resuming at {:.0} MB)", size as f64 / 1e6, have() as f64 / 1e6));
    }
    if have() != size {
        let mut c = Command::new("curl");
        c.args(["-fL", "--retry", "3", "-C", "-", "-o"]).arg(&aar).arg(&url);
        if stream(c, say)? != 0 {
            bail!("download failed: {url}\nthe part downloaded is kept in {}: run x86sim dev setup metal again to resume", aar.display());
        }
    }
    if have() != size {
        let got = have();
        let _ = std::fs::remove_file(&aar);
        bail!("Metal toolchain size mismatch: got {got}, expected {size} (deleted; run x86sim dev setup metal again)");
    }

    say("== metal: unpack");
    let tmp = tempdir(&root, &format!(".{name}.unpack"))?;
    let dec = tmp.0.join("decrypted");
    std::fs::create_dir_all(&dec)?;
    let mut c = Command::new(&ipsw);
    c.args(["fw", "aea"]).arg(&aar).args(["-b", key, "-o"]).arg(&dec);
    anyhow::ensure!(stream(c, say)? == 0, "ipsw fw aea decryption failed");

    let bundle = tmp.0.join("bundle");
    for e in std::fs::read_dir(&dec)?.flatten() {
        let p = e.path();
        if p.is_file() {
            crate::aar::extract(&p, &bundle)?;
        }
    }
    let _ = std::fs::remove_dir_all(&dec);

    let dmg = find_dmg(&bundle).context("no disk image in Metal toolchain archive")?;
    let list = Command::new(&sevenz).args(["l", "-slt"]).arg(&dmg).output().context("running 7z l")?;
    anyhow::ensure!(list.status.success(), "7z l failed on {}", dmg.display());
    let tc_rel = String::from_utf8_lossy(&list.stdout)
        .lines()
        .filter_map(|l| l.strip_prefix("Path = "))
        .filter(|p| p.ends_with("/bin/metal") && p.contains("/usr/metal/"))
        .map(|p| p.trim_end_matches("/bin/metal").to_string())
        .min()
        .context("no usr/metal/<n>/bin/metal in disk image")?;

    let ex = tmp.0.join("x");
    let mut c = Command::new(&sevenz);
    c.args(["x", "-snld", "-y"]).arg(format!("-o{}", ex.display())).arg(&dmg);
    let extra = if native { NATIVE } else { &[] };
    let base = if upgrade { &[] } else { KEEP };
    for k in base.iter().chain(extra) {
        c.arg(format!("{tc_rel}/{k}"));
    }
    if native {
        // The translator needs the target-specific runtime libraries to emit pipelines.
        c.arg(format!("{tc_rel}/{NATIVE_RUNTIME}"));
    }
    c.arg("-r").stdout(Stdio::null());
    let st = c.status().context("running 7z x")?;
    anyhow::ensure!(st.success(), "7z x failed ({st})");

    let extracted = ex.join(&tc_rel);
    anyhow::ensure!(upgrade || has_metal_bin(&extracted), "extracted Metal toolchain missing bin/metal");
    anyhow::ensure!(!native || has_native_files(&extracted), "Metal toolchain {build} lacks the native translator or its runtime");

    // thin to the slice Darling runs (x86_64 on x86_64 hosts, arm64 on the Macs)
    for name in ["bin/metal", "bin/air-lld", "bin/metallib"].iter().chain(extra) {
        let p = extracted.join(name);
        if p.symlink_metadata().is_ok_and(|m| m.is_file()) {
            let thin = p.with_extension(arch);
            let st = Command::new(&lipo).args(["-thin", arch]).arg(&p).arg("-output").arg(&thin).status().context("running lipo")?;
            if st.success() && thin.is_file() {
                std::fs::rename(&thin, &p)?;
            } else {
                let _ = std::fs::remove_file(&thin);
            }
        }
    }

    if upgrade {
        // Merge only the new files. The existing compiler, linker and shim stay usable.
        let runtime = dest.join(NATIVE_RUNTIME);
        std::fs::create_dir_all(&runtime)?;
        for entry in std::fs::read_dir(extracted.join(NATIVE_RUNTIME))? {
            let entry = entry?;
            std::fs::rename(entry.path(), runtime.join(entry.file_name()))?;
        }
        for k in NATIVE {
            std::fs::rename(extracted.join(k), dest.join(k))?;
        }
        configure_native(&dest)?;
    } else {
        if native {
            configure_native(&extracted)?;
        }
        say("== metal: build shim");
        build_shim(&extracted, arch, say)?;

        if let Some(obj) = asset.as_object() {
            let mut scrubbed = obj.clone();
            scrubbed.remove("ArchiveDecryptionKey");
            let _ = std::fs::write(extracted.join("asset.json"), serde_json::to_string_pretty(&scrubbed)?);
        }

        let _ = std::fs::remove_dir_all(&dest);
        std::fs::rename(&extracted, &dest)?;
    }
    link_current(&root, &name)?;
    // installed: the archive is not needed again (an install that failed after the download kept it for the next run)
    let _ = std::fs::remove_file(&aar);
    let _ = std::fs::remove_dir(aar.parent().unwrap());
    say(&format!("metal: installed at {}", dest.display()));
    Ok(0)
}

fn link_current(root: &Path, name: &str) -> Result<()> {
    let cur = root.join("current");
    let _ = std::fs::remove_file(&cur);
    std::os::unix::fs::symlink(name, &cur)?;
    Ok(())
}

/// PATH with every symlink in it resolved, as `realpath -m` does: the parts that exist are followed (an absolute link
/// such as Fedora Atomic's /home -> var/home, a project linked in from elsewhere), the rest is taken as written. Darling
/// sees the host's root at /Volumes/SystemRoot, where an absolute link would point into the macOS root instead.
fn physical(p: &Path) -> PathBuf {
    physical_at(p, 0)
}

fn physical_at(p: &Path, depth: u32) -> PathBuf {
    let mut out = PathBuf::from("/");
    for c in p.components() {
        match c {
            Component::Prefix(_) | Component::RootDir | Component::CurDir => {}
            // `out` is already physical where it exists (and a path that does not exist has no links below it)
            Component::ParentDir => {
                out.pop();
            }
            Component::Normal(n) => {
                let next = out.join(n);
                out = match std::fs::canonicalize(&next) {
                    Ok(r) => r,
                    // a link to something not there (yet): its target, resolved the same way
                    Err(_) => match std::fs::read_link(&next) {
                        Ok(t) if depth < 40 => physical_at(&out.join(t), depth + 1),
                        _ => next,
                    },
                };
            }
        }
    }
    out
}

/// A host path as Darling's processes see it: /Volumes/SystemRoot and the path without links
fn to_dview(p: &Path) -> String {
    if p.starts_with(DVIEW) {
        return p.to_string_lossy().into_owned();
    }
    format!("{DVIEW}{}", physical(p).display())
}

fn sh_quote(s: &str) -> String {
    format!("'{}'", s.replace('\'', "'\\''"))
}

fn resolve_sdk_name(name: &str) -> Option<PathBuf> {
    let lower = name.to_ascii_lowercase();
    let plat = if lower.starts_with("iphonesimulator") {
        "iPhoneSimulator"
    } else if lower.starts_with("iphoneos") {
        "iPhoneOS"
    } else if lower.starts_with("appletvsimulator") {
        "AppleTVSimulator"
    } else if lower.starts_with("appletvos") {
        "AppleTVOS"
    } else if lower.starts_with("watchsimulator") {
        "WatchSimulator"
    } else if lower.starts_with("watchos") {
        "WatchOS"
    } else if lower.starts_with("xrsimulator") {
        "XRSimulator"
    } else if lower.starts_with("xros") {
        "XROS"
    } else if lower.starts_with("macosx") {
        "MacOSX"
    } else {
        return None;
    };
    let sdks_dir = crate::dev::sdks_dir(&crate::dev::darwin_bundle(), plat);
    let direct = sdks_dir.join(format!("{plat}.sdk"));
    if direct.is_dir() {
        return Some(direct);
    }
    if let Ok(rd) = std::fs::read_dir(&sdks_dir) {
        let mut cands: Vec<PathBuf> = rd
            .flatten()
            .map(|e| e.path())
            .filter(|p| p.is_dir() && p.file_name().is_some_and(|n| n.to_string_lossy().starts_with(plat) && n.to_string_lossy().ends_with(".sdk")))
            .collect();
        cands.sort();
        if let Some(p) = cands.pop() {
            return Some(p);
        }
    }
    let repo_sdk = repo_root().join("sdks").join(format!("{plat}.sdk"));
    repo_sdk.is_dir().then_some(repo_sdk)
}

#[derive(Debug, PartialEq)]
struct Rewritten {
    args: Vec<String>,
    sdkroot: Option<String>,
    depfile: Option<PathBuf>,
}

fn rewrite_args(args: &[OsString], env_sdkroot: Option<&OsStr>, cwd: &Path, sdk_lookup: impl Fn(&str) -> Option<PathBuf>) -> Result<Rewritten> {
    let mut out = Vec::with_capacity(args.len());
    let mut sdkroot = env_sdkroot.and_then(|v| {
        let s = v.to_string_lossy();
        if s.is_empty() {
            None
        } else if s.starts_with('/') {
            Some(to_dview(Path::new(&*s)))
        } else {
            Some(s.into_owned())
        }
    });
    let mut depfile: Option<PathBuf> = None;
    let mut i = 0;
    while i < args.len() {
        let a = args[i].to_string_lossy();
        if a == "-sdk" {
            let Some(name) = args.get(i + 1) else {
                bail!("metal: -sdk requires an argument");
            };
            let name_s = name.to_string_lossy();
            let resolved = sdk_lookup(&name_s).with_context(|| format!("metal: unknown or missing SDK '{name_s}'"))?;
            sdkroot = Some(to_dview(&resolved));
            i += 2;
            continue;
        }
        if a == "-MF" {
            out.push("-MF".to_string());
            if let Some(next) = args.get(i + 1) {
                let ns = next.to_string_lossy();
                let p = Path::new(&*ns);
                depfile = Some(if p.is_absolute() { p.to_path_buf() } else { cwd.join(p) });
                out.push(if ns.starts_with('/') { to_dview(p) } else { ns.into_owned() });
                i += 2;
                continue;
            }
            i += 1;
            continue;
        }
        if let Some(rest) = a.strip_prefix("-MF=") {
            let p = Path::new(rest);
            depfile = Some(if p.is_absolute() { p.to_path_buf() } else { cwd.join(p) });
            out.push(if rest.starts_with('/') { format!("-MF={}", to_dview(p)) } else { a.into_owned() });
            i += 1;
            continue;
        }
        let rewritten = if a.starts_with('/') {
            to_dview(Path::new(&*a))
        } else if let Some((flag, path)) = split_glued_path(&a) {
            format!("{flag}{}", to_dview(Path::new(path)))
        } else {
            a.into_owned()
        };
        out.push(rewritten);
        i += 1;
    }
    Ok(Rewritten { args: out, sdkroot, depfile })
}

fn split_glued_path(a: &str) -> Option<(&str, &str)> {
    for prefix in ["-I", "-o", "-F", "-L", "-isysroot=", "-o=", "--serialize-diagnostics="] {
        if let Some(rest) = a.strip_prefix(prefix) {
            if rest.starts_with('/') {
                return Some((prefix, rest));
            }
        }
    }
    None
}

fn strip_dview_from_depfile(path: &Path) {
    let Ok(bytes) = std::fs::read(path) else { return };
    let text = String::from_utf8_lossy(&bytes);
    if text.contains(DVIEW) {
        let fixed = text.replace(DVIEW, "");
        let _ = std::fs::write(path, fixed);
    }
}

/// flock(2) on F, again after a signal; with LOCK_NB, false when another holds it
fn flock(f: &std::fs::File, op: libc::c_int) -> Result<bool> {
    use std::os::fd::AsRawFd;
    loop {
        if unsafe { libc::flock(f.as_raw_fd(), op) } == 0 {
            return Ok(true);
        }
        match std::io::Error::last_os_error() {
            e if e.raw_os_error() == Some(libc::EINTR) => continue,
            e if e.raw_os_error() == Some(libc::EWOULDBLOCK) => return Ok(false),
            e => bail!("flock: {e}"),
        }
    }
}

/// This process's user namespace (a rootless container can be joined only from the one that started it)
fn user_ns() -> String {
    use std::os::unix::fs::MetadataExt;
    std::fs::metadata("/proc/self/ns/user").map(|m| format!("{}:{}", m.dev(), m.ino())).unwrap_or_default()
}

/// Whether PREFIX's container is up: the darlingserver its .init.pid names runs (its socket is inside the container's
/// mount namespace, not in the prefix as the host sees it)
fn server_running(prefix: &Path) -> bool {
    let Some(pid) = std::fs::read_to_string(prefix.join(".init.pid")).ok().and_then(|p| p.trim().parse::<u32>().ok()) else { return false };
    std::fs::read(format!("/proc/{pid}/cmdline")).is_ok_and(|c| c.split(|b| *b == 0).next().is_some_and(|a| a.ends_with(b"darlingserver")))
}

/// The Darling container of a prefix, shared by the Metal compiles that run at the same time.
///
/// Two locks next to the prefix: `<prefix>.lock`, held only while the container is started, healed or stopped (two
/// `darling shell`s starting one container race: the second finds a server but no .init.pid and gives up), and
/// `<prefix>.users`, held shared by every compile for as long as it runs in the container. The users lock is taken
/// and tested only under the start lock, so a compile that finds no other user may heal and start the container, and
/// the last one out (rootless) may stop it, without anyone joining in between. The compiles themselves run in
/// parallel: joining a running container is what `darling shell` does for every command.
struct Container {
    darling: PathBuf,
    prefix: PathBuf,
    rootless: bool,
    start: std::fs::File,
    users: std::fs::File,
}

impl Container {
    fn darling(&self) -> Command {
        let mut c = Command::new(&self.darling);
        c.env("DPREFIX", &self.prefix).stdin(Stdio::null());
        if self.rootless {
            c.env("DARLING_ROOTLESS", "1");
        }
        c
    }

    fn quiet(&self, args: &[&str]) -> std::io::Result<std::process::ExitStatus> {
        self.darling().args(args).stdout(Stdio::null()).stderr(Stdio::null()).status()
    }

    /// Takes a place in PREFIX's container, starting it when no compile has it up
    fn join(darling: PathBuf, prefix: PathBuf, rootless: bool) -> Result<Container> {
        let open = |ext: &str| std::fs::OpenOptions::new().create(true).truncate(false).write(true).open(prefix.with_extension(ext));
        let (start, users) = (open("lock")?, open("users")?);
        let c = Container { darling, prefix, rootless, start, users };
        let me = user_ns();
        let owner = c.prefix.with_extension("userns");
        loop {
            flock(&c.start, libc::LOCK_EX)?;
            if flock(&c.users, libc::LOCK_EX | libc::LOCK_NB)? {
                // no compile runs here: heal and start the container, then share it (no compile can join in between:
                // joining takes the start lock, which this holds)
                let r = c.start_container(std::fs::read_to_string(&owner).is_ok_and(|o| o == me));
                if r.is_ok() {
                    let _ = std::fs::write(&owner, &me);
                    flock(&c.users, libc::LOCK_SH)?;
                } else {
                    flock(&c.users, libc::LOCK_UN)?;
                }
                flock(&c.start, libc::LOCK_UN)?;
                return r.map(|_| c);
            }
            // compiles run in the container: join them when it is this namespace's (as a build's parallel compiles are)
            if std::fs::read_to_string(&owner).is_ok_and(|o| o == me) {
                flock(&c.users, libc::LOCK_SH)?;
                flock(&c.start, libc::LOCK_UN)?;
                return Ok(c);
            }
            // another build's rootless container (another user namespace, which this one cannot join): wait for its
            // compiles to end, then start one of this namespace
            flock(&c.start, libc::LOCK_UN)?;
            flock(&c.users, libc::LOCK_EX)?;
            flock(&c.users, libc::LOCK_UN)?;
        }
    }

    /// Under the start lock with no compile in the container. MINE: the container last started was this namespace's
    fn start_container(&self, mine: bool) -> Result<()> {
        let up = server_running(&self.prefix);
        // the container an earlier compile left up (not rootless: it is stopped there): the compile joins it
        if up && mine {
            return Ok(());
        }
        // a dead darlingserver socket left by a cancelled build: the next server could not bind it
        let sock = self.prefix.join(".darlingserver.sock");
        if sock.exists() && !super::super::macos::server_answers(&sock) {
            let _ = std::fs::remove_file(&sock);
        }
        // a container left up in another user namespace (a rootless one a killed build left, which this one cannot
        // join): stopped, as nothing uses it
        if up {
            let _ = self.quiet(&["shutdown"]);
        }
        for attempt in 1..=2 {
            let out = self.darling().args(["shell", "true"]).stdout(Stdio::null()).output().with_context(|| format!("running Darling ({})", self.darling.display()))?;
            if out.status.success() {
                return Ok(());
            }
            let err = String::from_utf8_lossy(&out.stderr);
            // a prefix an older Darling made is refused before anything runs: set it aside, make a new one
            if attempt == 1 && err.contains("is not an initialized Darling prefix") {
                let stale = self.prefix.with_extension(format!("stale-{}", std::process::id()));
                eprintln!("metal: {} was made by an older Darling: moved to {}, making a new one", self.prefix.display(), stale.display());
                std::fs::rename(&self.prefix, &stale)?;
                continue;
            }
            // a container whose server is gone ("launchd ... is still running ... but its darlingserver has exited"),
            // or one another namespace started: stopped, and started again
            if attempt == 1 {
                let _ = self.quiet(&["shutdown"]);
                continue;
            }
            bail!("starting the Darling container of {} failed ({}): {}", self.prefix.display(), out.status, err.trim());
        }
        unreachable!()
    }
}

impl Drop for Container {
    fn drop(&mut self) {
        let _ = flock(&self.users, libc::LOCK_UN);
        // a rootless container left up holds the user's one rootless darlingserver socket: the next rootless container
        // (a macOS tool of a script phase, dev/macos.rs) could not start. The last compile out stops it
        if self.rootless && flock(&self.start, libc::LOCK_EX).unwrap_or(false) {
            if flock(&self.users, libc::LOCK_EX | libc::LOCK_NB).unwrap_or(false) {
                let _ = self.quiet(&["shutdown"]);
                let _ = flock(&self.users, libc::LOCK_UN);
            }
            let _ = flock(&self.start, libc::LOCK_UN);
        }
    }
}

/// Runs `metal`, `metallib` or `applegpu-nt` under Darling. Concurrent compiles share
/// one container and run in parallel ([`Container`]).
pub fn run(tool: &str, args: &[OsString]) -> Result<i32> {
    let tc = if tool == "applegpu-nt" {
        installed().filter(|t| has_native_files(t) && t.join("lib/air-nt/config.yaml").is_file()).context("install the native translator with x86sim dev setup metal --native")?
    } else {
        installed().context("Metal shaders need Apple's Metal toolchain: x86sim dev setup metal (downloads it from Apple, no Apple ID)")?
    };
    let shim = tc.join("libmetalshim.dylib");
    if !shim.is_file() {
        build_shim(&tc, host_arch(), &mut |_| {}).context("Metal toolchain is missing libmetalshim.dylib; run x86sim dev setup metal")?;
    }
    let bin = tc.join("bin").join(tool);
    anyhow::ensure!(bin.exists(), "{} is missing from Metal toolchain {}", bin.display(), tc.display());

    let cwd = std::env::current_dir().context("current_dir")?;
    let rw = rewrite_args(args, std::env::var_os("SDKROOT").as_deref(), &cwd, resolve_sdk_name)?;

    // inside Swift Build's user namespace (xcodebuild/helpers.rs) setuid is gone: Darling runs rootless there, in a
    // prefix of its own (a root-made prefix is not one a rootless container can use), as dev/macos.rs runs macOS tools
    let rootless = super::super::macos::in_user_namespace();
    let scratch_dir = scratch();
    std::fs::create_dir_all(&scratch_dir)?;
    let prefix = std::env::var_os("X86SIM_METAL_DPREFIX")
        .filter(|v| !v.is_empty())
        .map(PathBuf::from)
        .unwrap_or_else(|| scratch_dir.join(if rootless { "metal-prefix-rootless" } else { "metal-prefix" }));

    let mut env_prefix = format!("DYLD_FORCE_FLAT_NAMESPACE=1 DYLD_INSERT_LIBRARIES={}", sh_quote(&to_dview(&shim)));
    if let Some(sdk) = &rw.sdkroot {
        env_prefix.push_str(&format!(" SDKROOT={}", sh_quote(sdk)));
    }
    let quoted_args: Vec<String> = rw.args.iter().map(|a| sh_quote(a)).collect();
    // the program by its own name: bin/metallib is a link to air-lld, which acts as metallib only when run as that
    let exe = format!("{}/{tool}", to_dview(&tc.join("bin")));
    let shell_cmd = format!("cd {} && {env_prefix} exec {} {}", sh_quote(&to_dview(&cwd)), sh_quote(&exe), quoted_args.join(" "));

    let container = Container::join(super::super::macos::darling(), prefix, rootless)?;
    let out = container.darling().args(["shell", "/bin/sh", "-c", &shell_cmd]).output().with_context(|| format!("running {tool} under Darling ({})", container.darling.display()));
    drop(container);
    let out = out?;
    let rc = out.status.code().unwrap_or(128 + out.status.signal().unwrap_or(0));

    let _ = std::io::stdout().write_all(&out.stdout);
    let _ = std::io::stderr().write_all(&out.stderr);
    if rc == 0 {
        if let Some(df) = &rw.depfile {
            strip_dview_from_depfile(df);
        }
    }
    Ok(rc)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn os(v: &[&str]) -> Vec<OsString> {
        v.iter().map(OsString::from).collect()
    }

    #[test]
    fn rewrites_paths_flags_and_depfile() {
        let cwd = Path::new("/work/pkg");
        let rw = rewrite_args(
            &os(&[
                "-c",
                "-target",
                "air64-apple-ios18.0-simulator",
                "-I/work/include",
                "-F/work/fw",
                "-isysroot",
                "/sdks/iPhoneSimulator27.2.sdk",
                "-o",
                "/out/a.air",
                "-MMD",
                "-MF",
                "/out/a.dat",
                "/work/pkg/Shaders.metal",
            ]),
            None,
            cwd,
            |_| None,
        )
        .unwrap();
        assert_eq!(
            rw.args,
            vec![
                "-c",
                "-target",
                "air64-apple-ios18.0-simulator",
                "-I/Volumes/SystemRoot/work/include",
                "-F/Volumes/SystemRoot/work/fw",
                "-isysroot",
                "/Volumes/SystemRoot/sdks/iPhoneSimulator27.2.sdk",
                "-o",
                "/Volumes/SystemRoot/out/a.air",
                "-MMD",
                "-MF",
                "/Volumes/SystemRoot/out/a.dat",
                "/Volumes/SystemRoot/work/pkg/Shaders.metal",
            ]
        );
        assert_eq!(rw.depfile, Some(PathBuf::from("/out/a.dat")));
        assert_eq!(rw.sdkroot, None);
    }

    #[test]
    fn rewrites_sdk_flag_and_env_sdkroot() {
        let rw = rewrite_args(&os(&["-sdk", "iphonesimulator", "k.metal", "-o", "k.metallib"]), None, Path::new("/w"), |n| {
            assert_eq!(n, "iphonesimulator");
            Some(PathBuf::from("/sdks/iPhoneSimulator.sdk"))
        })
        .unwrap();
        assert_eq!(rw.sdkroot.as_deref(), Some("/Volumes/SystemRoot/sdks/iPhoneSimulator.sdk"));
        assert_eq!(rw.args, vec!["k.metal", "-o", "k.metallib"]);

        let rw2 = rewrite_args(&os(&["a.metal"]), Some(OsStr::new("/sdks/MacOSX.sdk")), Path::new("/w"), |_| None).unwrap();
        assert_eq!(rw2.sdkroot.as_deref(), Some("/Volumes/SystemRoot/sdks/MacOSX.sdk"));
    }

    #[test]
    fn native_needs_runtime_and_only_the_current_plugins() {
        let t = tempdir(&std::env::temp_dir(), "x86sim-metal-native").unwrap();
        for file in NATIVE {
            let path = t.0.join(file);
            std::fs::create_dir_all(path.parent().unwrap()).unwrap();
            std::fs::write(path, "").unwrap();
        }
        assert!(!has_native_files(&t.0));
        std::fs::create_dir(t.0.join(NATIVE_RUNTIME)).unwrap();
        assert!(!has_native_files(&t.0));
        std::fs::write(t.0.join(NATIVE_RUNTIME).join("ei_rt_hal200.metallib"), "").unwrap();
        assert!(has_native_files(&t.0));
        configure_native(&t.0).unwrap();
        let config = std::fs::read_to_string(t.0.join("lib/air-nt/config.yaml")).unwrap();
        assert_eq!(config.lines().filter(|s| *s == "- plugin: native").count(), 2);
        for path in config.lines().filter_map(|s| s.strip_prefix("  path: ")) {
            assert!(t.0.join(path).is_file());
        }
    }

    #[test]
    fn shims_of_another_version_are_built_again() {
        let dir = std::env::temp_dir().join(format!("isim-shims-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        for (name, _) in SHIMS {
            assert!(!has_current_shims(&dir)); // missing
            std::fs::write(dir.join(name), "dylib").unwrap();
        }
        assert!(!has_current_shims(&dir)); // from a version that left no source
        for (name, source) in SHIMS {
            std::fs::write(shim_source(&dir, name), source).unwrap();
        }
        assert!(has_current_shims(&dir));
        std::fs::write(shim_source(&dir, "liboncczygote.dylib"), "older").unwrap();
        assert!(!has_current_shims(&dir));
        std::fs::remove_dir_all(&dir).unwrap();
    }

    #[test]
    fn older_shims_stay_where_new_ones_cannot_be_built() {
        fn fails(_: Say) -> Result<()> {
            bail!("no SDK")
        }
        let dir = std::env::temp_dir().join(format!("isim-shims-stay-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        assert!(renew_shims(&dir, fails, &mut |_| {}).is_err()); // nothing to go on with
        for (name, _) in SHIMS {
            std::fs::write(dir.join(name), "older").unwrap(); // the first one alone will do
            let mut said = String::new();
            renew_shims(&dir, fails, &mut |s| said += s).unwrap();
            assert!(said.contains("no SDK") && said.contains("stay"));
        }
        for (name, source) in SHIMS {
            assert_eq!(std::fs::read(dir.join(name)).unwrap(), b"older");
            std::fs::write(shim_source(&dir, name), source).unwrap();
        }
        renew_shims(&dir, |_| unreachable!(), &mut |_| {}).unwrap(); // this version's: no build
        std::fs::remove_dir_all(&dir).unwrap();
    }

    #[test]
    fn finds_both_metal_and_metal_toolchain_dirs() {
        let t = std::env::temp_dir().join(format!("x86sim-metal-find-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&t);
        std::fs::create_dir_all(t.join("metal-27B40/bin")).unwrap();
        std::fs::write(t.join("metal-27B40/bin/metal"), "").unwrap();
        assert_eq!(find_in_dir(&t), Some(t.join("metal-27B40")));

        std::fs::create_dir_all(t.join(format!("metal-{PINNED}/bin"))).unwrap();
        std::fs::write(t.join(format!("metal-{PINNED}/bin/metal")), "").unwrap();
        assert_eq!(find_in_dir(&t), Some(t.join(format!("metal-{PINNED}"))));

        let _ = std::fs::remove_dir_all(&t);
    }

    #[test]
    fn follows_symlinks_as_realpath_m() {
        let t = std::fs::canonicalize(std::env::temp_dir()).unwrap().join(format!("x86sim-metal-links-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&t);
        std::fs::create_dir_all(t.join("var/home/u/proj")).unwrap();
        std::fs::write(t.join("var/home/u/proj/a.metal"), "").unwrap();
        // an absolute link (/home -> /var/home on Fedora Atomic), a relative one, and one to what is not there yet
        std::os::unix::fs::symlink(t.join("var/home"), t.join("home")).unwrap();
        std::os::unix::fs::symlink("u/proj", t.join("var/home/p")).unwrap();
        std::os::unix::fs::symlink(t.join("var/out"), t.join("out")).unwrap();
        let real = t.join("var/home/u/proj");
        assert_eq!(physical(&t.join("home/u/proj/a.metal")), real.join("a.metal"));
        assert_eq!(physical(&t.join("home/p/a.metal")), real.join("a.metal"));
        // `..` after a link is the target's parent, as the kernel takes it (not the link's)
        assert_eq!(physical(&t.join("home/p/../proj/./x.air")), real.join("x.air"));
        assert_eq!(physical(&t.join("home/u/proj/build/sub/x.air")), real.join("build/sub/x.air"));
        assert_eq!(physical(&t.join("out/x.metallib")), t.join("var/out/x.metallib"));
        assert_eq!(to_dview(&t.join("home/u/proj/a.metal")), format!("/Volumes/SystemRoot{}", real.join("a.metal").display()));
        assert_eq!(to_dview(Path::new("/Volumes/SystemRoot/x")), "/Volumes/SystemRoot/x");

        // through the argument rewrite: plain, glued (-I/...), -MF and SDKROOT
        let link = t.join("home/u/proj");
        let rw = rewrite_args(
            &os(&[&format!("-I{}", link.display()), "-MF", &link.join("a.d").to_string_lossy(), &link.join("a.metal").to_string_lossy()]),
            Some(link.as_os_str()),
            &link,
            |_| None,
        )
        .unwrap();
        let v = |p: &Path| format!("/Volumes/SystemRoot{}", p.display());
        assert_eq!(rw.args, vec![format!("-I{}", v(&real)), "-MF".into(), v(&real.join("a.d")), v(&real.join("a.metal"))]);
        assert_eq!(rw.sdkroot, Some(v(&real)));
        let _ = std::fs::remove_dir_all(&t);
    }

    #[test]
    fn darlingserver_socket_is_datagram() {
        // darlingserver binds a SOCK_DGRAM socket: a stream connect would call a live server dead (and remove its socket).
        // In the run dir, where sockets go: under a long TMPDIR (an agent's worktree) the path passed SUN_LEN (#492)
        let d = crate::rundir::run_dir().join(format!("x86sim-metal-sock-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&d);
        std::fs::create_dir_all(&d).unwrap();
        let sock = d.join(".darlingserver.sock");
        let server = std::os::unix::net::UnixDatagram::bind(&sock).unwrap();
        assert!(std::os::unix::net::UnixStream::connect(&sock).is_err());
        assert!(crate::dev::macos::server_answers(&sock));
        drop(server);
        assert!(sock.exists() && !crate::dev::macos::server_answers(&sock));
        let _ = std::fs::remove_dir_all(&d);
    }

    #[test]
    fn build_ids_only() {
        for b in ["27B47", "26A5279m", PINNED] {
            assert!(valid_build(b), "{b}");
        }
        for b in ["", "../27B47", "27B47/x", "27 B47", "27B47\n", ".", "-rf", "aaaaaaaaaaaaaaaaa"] {
            assert!(!valid_build(b), "{b:?}");
        }
        assert!(install(Some("../../x"), false, None, &mut |_| {}).is_err());
        assert!(install(None, true, Some("ppc"), &mut |_| {}).is_err());
        // the partial download does not depend on the process: a second run resumes the first one's
        let r = Path::new("/d/metal");
        assert_eq!(partial_download(r, "27B47"), Path::new("/d/metal/downloads/metal-27B47.aar"));
    }

    #[test]
    fn other_slices_install_beside_the_host_one() {
        assert_eq!(arch_dir(host_arch()), metal_dir());
        let other = if host_arch() == "arm64" { "x86_64" } else { "arm64" };
        assert_eq!(arch_dir(other), metal_dir().join(other));
        // a foreign slice's directory is not a metal-* entry, so installed() never runs it on this host
        assert!(!other.starts_with("metal-"));
        assert_eq!(shim_target("arm64").unwrap(), "arm64-apple-macos11.0");
        assert!(shim_target("i386").is_err());
    }

    #[test]
    fn strips_systemroot_from_depfile() {
        let f = std::env::temp_dir().join(format!("x86sim-metal-dep-{}.dat", std::process::id()));
        std::fs::write(&f, "dependencies: /Volumes/SystemRoot/home/u/a.metal \\\n  /Volumes/SystemRoot/home/u/b.h\n").unwrap();
        strip_dview_from_depfile(&f);
        assert_eq!(std::fs::read_to_string(&f).unwrap(), "dependencies: /home/u/a.metal \\\n  /home/u/b.h\n");
        let _ = std::fs::remove_file(&f);
    }
}
