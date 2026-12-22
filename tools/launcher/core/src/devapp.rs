//! Device builds on a simulator phone: an .ipa, an .xcarchive or a device .app becomes a simulator .app that
//! `apps::install` installs like any other (simctl install takes only simulator builds; Apple's simulator refuses a
//! device binary at exec: "built for iOS" vs "iOS Simulator").
//!
//! The arm64 code of a device build is the code a simulator build would have (both are arm64; x86Sim translates either
//! way), so the conversion is metadata:
//!   - every Mach-O in the bundle (the app, Frameworks/, PlugIns/ and Extensions/ appexes, a Watch/ app, nested
//!     bundles): LC_BUILD_VERSION's platform becomes the matching simulator one (iOS 2 -> 7, tvOS 3 -> 8, watchOS 4 -> 9,
//!     visionOS 11 -> 12). An old binary's LC_VERSION_MIN_* (which has no simulator variant on arm64) is rewritten as
//!     an LC_BUILD_VERSION in the header's padding. A fat file keeps only its arm64 slice (armv7 / arm64e / x86_64
//!     slices go; the translator runs plain arm64 only).
//!   - FairPlay: a binary whose LC_ENCRYPTION_INFO has cryptid != 0 (App Store downloads) is encrypted for one device
//!     and cannot run anywhere else: refused with a message naming it.
//!   - Info.plists of every bundle: CFBundleSupportedPlatforms / DTPlatformName / DTSDKName name the simulator.
//!   - signature: each binary's entitlements are read from its signature (the entitlements slot) before the change and
//!     put back in an ad-hoc signature (rcodesign, the tool build/linux-bin/codesign wraps). Darling's csops serves the
//!     signature's entitlements when a binary has no __TEXT,__entitlements section (a device build never has one).
//!     The provisioning profile is left in the bundle (inert in the simulator), and .dSYM folders (a hosted test
//!     bundle's, which Xcode writes into the app) are left out of the signing.
//!
//!   - Metal API the simulator runtime lacks (crate::flatmetal: the Metal 4 classes): imports of it from Metal are
//!     retargeted to flat lookup, which binds them to libsimshim's. A binary that imports Swift Metal API the runtime
//!     lacks from libswiftMetal loads libswiftMetal_x86sim.dylib in its place (copied into Frameworks/), which has it
//!     and re-exports the rest. A simulator build that has such imports is copied, retargeted and re-signed the same
//!     way.
//!   - MetalFX, which the runtime does not have at all: a binary that loads it loads host/metalfx's MetalFX.framework
//!     (copied into Frameworks/) in its place, by the same load-command rewrite; a simulator build too.
//!
//! The input is never changed: an .app is copied (reflink where the file system can) to a work dir, and that copy is
//! converted. Any other simulator .app passes through untouched.
use crate::macho::{Fat, CPU_TYPE_ARM64, MH_MAGIC, MH_MAGIC_64};
use anyhow::{bail, Context, Result};
use serde::Serialize;
use std::path::{Path, PathBuf};
use std::process::Command;
use std::time::{Duration, Instant};

const LC_SEGMENT_64: u32 = 0x19;
const LC_CODE_SIGNATURE: u32 = 0x1d;
const LC_ENCRYPTION_INFO: u32 = 0x21;
const LC_ENCRYPTION_INFO_64: u32 = 0x2c;
const LC_VERSION_MIN_IPHONEOS: u32 = 0x25;
const LC_VERSION_MIN_TVOS: u32 = 0x2f;
const LC_VERSION_MIN_WATCHOS: u32 = 0x30;
const LC_BUILD_VERSION: u32 = 0x32;

/// (device platform, its simulator platform, CFBundleSupportedPlatforms device / simulator name, DTPlatformName)
pub(crate) const PLATFORMS: [(u32, u32, &str, &str, &str); 4] = [
    (2, 7, "iPhoneOS", "iPhoneSimulator", "iphonesimulator"),
    (3, 8, "AppleTVOS", "AppleTVSimulator", "appletvsimulator"),
    (4, 9, "WatchOS", "WatchSimulator", "watchsimulator"),
    (11, 12, "XROS", "XRSimulator", "xrsimulator"),
];

pub fn platform_label(p: u32) -> &'static str {
    match p {
        1 => "macOS",
        2 => "iOS",
        3 => "tvOS",
        4 => "watchOS",
        6 => "Mac Catalyst",
        7 => "iOS Simulator",
        8 => "tvOS Simulator",
        9 => "watchOS Simulator",
        11 => "visionOS",
        12 => "visionOS Simulator",
        _ => "unknown platform",
    }
}

fn simulator_of(p: u32) -> Option<u32> {
    PLATFORMS.iter().find(|x| x.0 == p).map(|x| x.1)
}

fn is_simulator(p: u32) -> bool {
    PLATFORMS.iter().any(|x| x.1 == p)
}

// Every read of a file's bytes is bounds-checked: a malformed Mach-O is an error, never a panic (an .ipa is untrusted
// input, and a panic in the MCP server would end it with every pool lease it holds).
fn bytes_at<const N: usize>(b: &[u8], o: usize) -> Result<[u8; N]> {
    o.checked_add(N).and_then(|e| b.get(o..e)).map(|s| s.try_into().unwrap()).ok_or_else(|| anyhow::anyhow!("truncated Mach-O (read at {o:#x} past the end, {:#x})", b.len()))
}
fn rd32(b: &[u8], o: usize) -> Result<u32> {
    Ok(u32::from_le_bytes(bytes_at(b, o)?))
}
fn rd64(b: &[u8], o: usize) -> Result<u64> {
    Ok(u64::from_le_bytes(bytes_at(b, o)?))
}
fn rd32be(b: &[u8], o: usize) -> Result<u32> {
    Ok(u32::from_be_bytes(bytes_at(b, o)?))
}
fn wr32(b: &mut [u8], o: usize, v: u32) -> Result<()> {
    let n = b.len();
    o.checked_add(4).and_then(|e| b.get_mut(o..e)).ok_or_else(|| anyhow::anyhow!("write at {o:#x} past the end ({n:#x})"))?.copy_from_slice(&v.to_le_bytes());
    Ok(())
}

/// What one Mach-O file is and what the conversion did to it.
#[derive(Debug, Clone, Serialize, Default, schemars::JsonSchema)]
pub struct Binary {
    /// path inside the bundle
    pub path: String,
    /// platform before (LC_BUILD_VERSION / LC_VERSION_MIN_*), 0 = none recorded
    pub platform: u32,
    pub platform_name: String,
    /// FairPlay: cryptid != 0
    pub encrypted: bool,
    /// slices of a fat file other than arm64 that were dropped (armv7, arm64e, x86_64)
    pub dropped_slices: Vec<String>,
    /// has entitlements in its signature (kept)
    pub entitlements: bool,
    /// imports of Metal API the runtime lacks (crate::flatmetal), retargeted to libsimshim by flat lookup
    pub flat_imports: usize,
    /// imports of Swift Metal API the runtime lacks, bound from libswiftMetal_x86sim.dylib in place of libswiftMetal
    pub swift_overlay_imports: usize,
    /// loads MetalFX, which the runtime lacks: bound to host/metalfx's MetalFX.framework, copied into Frameworks/
    pub metalfx: bool,
    pub changed: bool,
}

fn cpu_name(cpu: u32, sub: u32) -> String {
    match (cpu, sub & 0xff) {
        (CPU_TYPE_ARM64, 2) => "arm64e".into(),
        (CPU_TYPE_ARM64, _) => "arm64".into(),
        (0x0200_000c, _) => "arm64_32".into(),
        (12, _) => "armv7".into(),
        (0x0100_0007, _) => "x86_64".into(),
        (7, _) => "i386".into(),
        _ => format!("cpu {cpu:#x}"),
    }
}

/// Load-command facts of a thin 64-bit image.
#[derive(Debug, Default)]
struct Scan {
    platform: u32,
    encrypted: bool,
    /// the signature's entitlements plist (XML)
    entitlements: Option<Vec<u8>>,
}

/// (ncmds, end of the load commands) of a thin 64-bit image, checked against its length
fn header(b: &[u8]) -> Result<(usize, usize)> {
    anyhow::ensure!(b.len() >= 32 && rd32(b, 0)? == MH_MAGIC_64, "not a 64-bit Mach-O");
    let (ncmds, sizeofcmds) = (rd32(b, 16)? as usize, rd32(b, 20)? as usize);
    let end = 32usize.checked_add(sizeofcmds).filter(|e| *e <= b.len()).ok_or_else(|| anyhow::anyhow!("truncated load commands"))?;
    Ok((ncmds, end))
}

/// The next load command at `off`: (cmd, cmdsize), the whole command inside the load commands
fn load_command(b: &[u8], off: usize, end: usize) -> Result<(u32, usize)> {
    anyhow::ensure!(off.checked_add(8).is_some_and(|e| e <= end), "load commands run past sizeofcmds at {off:#x}");
    let (cmd, cs) = (rd32(b, off)?, rd32(b, off + 4)? as usize);
    anyhow::ensure!(cs >= 8 && off.checked_add(cs).is_some_and(|e| e <= end), "bad load command at {off:#x}");
    let min = match cmd {
        LC_BUILD_VERSION => 24,
        LC_VERSION_MIN_IPHONEOS | LC_VERSION_MIN_TVOS | LC_VERSION_MIN_WATCHOS => 16,
        LC_ENCRYPTION_INFO => 20,
        LC_ENCRYPTION_INFO_64 => 24,
        LC_CODE_SIGNATURE => 16,
        LC_SEGMENT_64 => 72,
        _ => 8,
    };
    anyhow::ensure!(cs >= min, "load command {cmd:#x} at {off:#x} is {cs} bytes, shorter than its {min}");
    if cmd == LC_SEGMENT_64 {
        let nsects = rd32(b, off + 64)? as usize;
        anyhow::ensure!(nsects.checked_mul(80).and_then(|n| n.checked_add(72)).is_some_and(|n| n <= cs), "LC_SEGMENT_64 at {off:#x}: {nsects} sections don't fit its {cs} bytes");
    }
    Ok((cmd, cs))
}

fn scan_thin(b: &[u8]) -> Result<Scan> {
    let (ncmds, end) = header(b)?;
    let mut s = Scan::default();
    let mut off = 32;
    for _ in 0..ncmds {
        let (cmd, cs) = load_command(b, off, end)?;
        match cmd {
            LC_BUILD_VERSION => s.platform = rd32(b, off + 8)?,
            LC_VERSION_MIN_IPHONEOS if s.platform == 0 => s.platform = 2,
            LC_VERSION_MIN_TVOS if s.platform == 0 => s.platform = 3,
            LC_VERSION_MIN_WATCHOS if s.platform == 0 => s.platform = 4,
            LC_ENCRYPTION_INFO | LC_ENCRYPTION_INFO_64 => s.encrypted |= rd32(b, off + 16)? != 0,
            LC_CODE_SIGNATURE => s.entitlements = signature_entitlements(b, rd32(b, off + 8)? as usize, rd32(b, off + 12)? as usize),
            _ => {}
        }
        off += cs;
    }
    Ok(s)
}

/// The entitlements blob (slot 5, magic 0xfade7171) of an embedded signature superblob (0xfade0cc0), big-endian.
fn signature_entitlements(b: &[u8], off: usize, size: usize) -> Option<Vec<u8>> {
    let sig = b.get(off..off.checked_add(size)?)?;
    if rd32be(sig, 0).ok()? != 0xfade_0cc0 {
        return None;
    }
    let count = rd32be(sig, 8).ok()? as usize;
    for i in 0..count.min(sig.len() / 8) {
        let e = 12 + i * 8;
        if rd32be(sig, e).ok()? != 5 {
            continue;
        }
        let o = rd32be(sig, e + 4).ok()? as usize;
        if rd32be(sig, o).ok()? != 0xfade_7171 {
            return None;
        }
        let len = rd32be(sig, o + 4).ok()? as usize;
        let body = sig.get(o.checked_add(8)?..o.checked_add(len)?)?.to_vec();
        // an empty plist (<dict/>) is no entitlements
        let txt = String::from_utf8_lossy(&body);
        return (txt.contains("<key>")).then_some(body);
    }
    None
}

/// Retags a thin 64-bit image in place for the simulator. Returns whether anything changed.
fn retag_thin(b: &mut [u8]) -> Result<bool> {
    let (ncmds, end) = header(b)?;
    let sizeofcmds = end - 32;
    let mut off = 32;
    let mut changed = false;
    let mut vmin: Option<(usize, u32)> = None;
    let mut has_bv = false;
    // the lowest file offset any section's (or non-zero-offset segment's) data starts at: the header padding ends there
    let mut first_data = b.len();
    for _ in 0..ncmds {
        let (cmd, cs) = load_command(b, off, end)?;
        match cmd {
            LC_BUILD_VERSION => {
                has_bv = true;
                let p = rd32(b, off + 8)?;
                if let Some(sim) = simulator_of(p) {
                    wr32(b, off + 8, sim)?;
                    changed = true;
                }
            }
            LC_VERSION_MIN_IPHONEOS | LC_VERSION_MIN_TVOS | LC_VERSION_MIN_WATCHOS => {
                anyhow::ensure!(cs == 16, "LC_VERSION_MIN at {off:#x} is {cs} bytes, not 16");
                let p = match cmd {
                    LC_VERSION_MIN_IPHONEOS => 2,
                    LC_VERSION_MIN_TVOS => 3,
                    _ => 4,
                };
                vmin = Some((off, p));
            }
            LC_SEGMENT_64 => {
                // load_command checked that the nsects sections fit in the command
                let nsects = rd32(b, off + 64)? as usize;
                for i in 0..nsects {
                    let s = off + 72 + i * 80;
                    let (soff, flags) = (rd32(b, s + 48)? as usize, rd32(b, s + 64)?);
                    // zerofill sections (S_ZEROFILL 1, S_GB_ZEROFILL 0xc, S_THREAD_LOCAL_ZEROFILL 0x12) have no file data
                    if soff != 0 && !matches!(flags & 0xff, 0x1 | 0xc | 0x12) {
                        first_data = first_data.min(soff);
                    }
                }
                let fileoff = rd64(b, off + 40)?;
                let filesize = rd64(b, off + 48)?;
                if fileoff != 0 && filesize != 0 {
                    first_data = first_data.min(usize::try_from(fileoff).unwrap_or(usize::MAX));
                }
            }
            _ => {}
        }
        off += cs;
    }
    if let (Some((at, p)), false) = (vmin, has_bv) {
        // LC_VERSION_MIN_* {cmd, size 16, version, sdk} -> LC_BUILD_VERSION {cmd, size 24, platform, minos, sdk, ntools 0}:
        // 8 more bytes, taken from the padding after the load commands
        anyhow::ensure!(end + 8 <= first_data && end + 8 <= b.len(), "no room in the Mach-O header to add LC_BUILD_VERSION (old LC_VERSION_MIN binary linked without header padding)");
        let (ver, sdk) = (rd32(b, at + 8)?, rd32(b, at + 12)?);
        b.copy_within(at + 16..end, at + 24);
        let sim = simulator_of(p).unwrap();
        for (i, v) in [LC_BUILD_VERSION, 24, sim, ver, sdk, 0].into_iter().enumerate() {
            wr32(b, at + i * 4, v)?;
        }
        wr32(b, 20, (sizeofcmds + 8) as u32)?;
        changed = true;
    }
    Ok(changed)
}

fn is_macho(head: &[u8]) -> bool {
    Fat::parse(head).is_some() || matches!(crate::macho::le32(head, 0), Some(MH_MAGIC_64 | MH_MAGIC))
}

/// Select the arm64 bytes in the caller's buffer. Both inspection and conversion
/// can work on that range without a second copy of every executable and framework.
fn arm64_range(bytes: &[u8]) -> Result<(std::ops::Range<usize>, Vec<String>, bool)> {
    rd32be(bytes, 0)?; // shorter than a magic: the read's error
    if let Some(fat) = Fat::parse(bytes) {
        let n = rd32be(bytes, 4)? as usize;
        let slices = (0..n).map(|i| fat.arch(i).context("truncated fat header")).collect::<Result<Vec<_>>>()?;
        let pick = slices.iter().find(|a| a.cputype == CPU_TYPE_ARM64 && a.cpusubtype & 0xff != 2);
        let names: Vec<String> = slices.iter().map(|a| cpu_name(a.cputype, a.cpusubtype)).collect();
        let Some(&crate::macho::FatArch { offset: o, size: s, .. }) = pick else { bail!("no arm64 slice (has {})", names.join(", ")) };
        let start = usize::try_from(o).context("truncated fat slice")?;
        let end = usize::try_from(s).ok().and_then(|n| start.checked_add(n)).filter(|&end| end <= bytes.len()).context("truncated fat slice")?;
        let dropped = names.into_iter().filter(|n| n != "arm64").collect();
        return Ok((start..end, dropped, true));
    }
    anyhow::ensure!(bytes.len() >= 12, "truncated Mach-O header");
    if rd32(bytes, 0)? == 0xfeed_face {
        bail!("32-bit Mach-O ({}): only arm64 runs", cpu_name(rd32(bytes, 4)?, rd32(bytes, 8)?));
    }
    let (cpu, sub) = (rd32(bytes, 4)?, rd32(bytes, 8)?);
    if cpu != CPU_TYPE_ARM64 || sub & 0xff == 2 {
        bail!("built for {}: only arm64 runs", cpu_name(cpu, sub));
    }
    Ok((0..bytes.len(), vec![], false))
}

/// Regular files below `root` (symlinks are not followed), sorted
fn files_below(root: &Path) -> Result<Vec<PathBuf>> {
    let (mut dirs, mut files) = (vec![root.to_path_buf()], vec![]);
    while let Some(dir) = dirs.pop() {
        for entry in std::fs::read_dir(&dir).with_context(|| dir.display().to_string())? {
            let entry = entry?;
            let kind = entry.file_type()?;
            if kind.is_dir() {
                dirs.push(entry.path());
            } else if kind.is_file() {
                files.push(entry.path());
            }
        }
    }
    files.sort();
    Ok(files)
}

fn machos(app: &Path) -> Result<Vec<PathBuf>> {
    Ok(files_below(app)?
        .into_iter()
        .filter(|p| {
            let mut h = [0u8; 4];
            std::fs::File::open(p).and_then(|mut f| std::io::Read::read_exact(&mut f, &mut h)).is_ok() && is_macho(&h)
        })
        .collect())
}

/// `x86sim devapp convert|inspect --json`: what the input is, and the simulator .app made of it
#[derive(Debug, Clone, Serialize, Default, schemars::JsonSchema)]
pub struct Prepared {
    pub schema: crate::json::Schema<1>,
    /// the .app to install (the input itself for a simulator .app)
    pub app: PathBuf,
    /// what the input was: "simulator app", "device app", "ipa", "xcarchive"
    pub kind: String,
    /// a device build was turned into a simulator one
    pub converted: bool,
    pub binaries: Vec<Binary>,
    pub notes: Vec<String>,
}

/// Is `p` something `prepare` takes (an .app / .ipa / .xcarchive, or a zip / tarball holding one)?
pub fn accepts(p: &Path) -> bool {
    let e = p.extension().map(|e| e.to_string_lossy().to_lowercase()).unwrap_or_default();
    matches!(e.as_str(), "app" | "ipa" | "xcarchive" | "zip" | "tar" | "tgz") || p.to_string_lossy().to_lowercase().ends_with(".tar.gz")
}

/// Work dir for conversions: $X86SIM_SCRATCH/devapp/<n> (never /tmp: it is RAM on this host).
pub fn work_dir() -> PathBuf {
    crate::aot::scratch().join("devapp")
}

/// The single .app in `dir` (Payload/ of an ipa, Products/Applications/ of an archive). A symlinked .app is refused:
/// converting "it" would rewrite and re-sign whatever it points at.
fn only_app(dir: &Path, what: &str) -> Result<PathBuf> {
    let apps: Vec<PathBuf> =
        std::fs::read_dir(dir).with_context(|| format!("{what}: no {}", dir.display()))?.flatten().map(|e| e.path()).filter(|p| p.extension().is_some_and(|e| e == "app")).collect();
    match apps.len() {
        1 => {
            let m = apps[0].symlink_metadata()?;
            anyhow::ensure!(!m.file_type().is_symlink(), "{what}: {} is a symbolic link, not an app bundle", apps[0].display());
            anyhow::ensure!(m.is_dir(), "{what}: {} is not a directory", apps[0].display());
            Ok(apps[0].clone())
        }
        0 => bail!("{what}: no .app in {}", dir.display()),
        _ => bail!("{what}: more than one .app in {}", dir.display()),
    }
}

/// Limits for an unpacked .ipa (a zip bomb would otherwise fill the scratch disk): the biggest App Store apps are a
/// few GB unpacked.
pub const MAX_UNPACKED_BYTES: u64 = 16 << 30;
pub const MAX_UNPACKED_FILES: u64 = 200_000;

/// Refuses an archive entry name that would land outside the extraction dir (unzip strips these, but we don't rely on
/// it): absolute, or with a ".." component.
fn safe_entry_name(n: &str) -> bool {
    !n.starts_with('/') && !n.starts_with('\\') && !n.split(['/', '\\']).any(|c| c == "..") && !n.contains('\0')
}

/// Every symlink under `root` must resolve inside `root` (a link to /home/... or ../../ would let the conversion write
/// through it). Dangling links are refused too: their target could be created later.
pub fn check_contained(root: &Path) -> Result<()> {
    let base = root.canonicalize().with_context(|| root.display().to_string())?;
    let mut stack = vec![root.to_path_buf()];
    while let Some(d) = stack.pop() {
        for e in std::fs::read_dir(&d).with_context(|| d.display().to_string())? {
            let e = e?;
            let (p, t) = (e.path(), e.file_type()?);
            if t.is_symlink() {
                let to = std::fs::read_link(&p)?;
                let ok = !to.is_absolute() && p.canonicalize().is_ok_and(|r| r.starts_with(&base));
                anyhow::ensure!(ok, "{}: a symbolic link to {} outside the bundle", p.strip_prefix(root).unwrap_or(&p).display(), to.display());
            } else if t.is_dir() {
                stack.push(p);
            } else {
                anyhow::ensure!(t.is_file(), "{}: not a regular file, directory or symlink", p.strip_prefix(root).unwrap_or(&p).display());
            }
        }
    }
    Ok(())
}

/// Size and file count of a tree (symlinks not followed)
fn tree_size(root: &Path) -> (u64, u64) {
    let (mut bytes, mut files) = (0, 0);
    let mut stack = vec![root.to_path_buf()];
    while let Some(d) = stack.pop() {
        for e in std::fs::read_dir(&d).into_iter().flatten().flatten() {
            files += 1;
            match e.file_type() {
                Ok(t) if t.is_dir() => stack.push(e.path()),
                _ => bytes += e.metadata().map(|m| m.len()).unwrap_or(0),
            }
        }
    }
    (bytes, files)
}

/// Unpacks an .ipa into `un` safely: entry names checked first, the declared size and count capped, unzip watched (a
/// lying header can't get past MAX_UNPACKED_BYTES on disk either), then every symlink checked to stay inside.
fn unpack(ipa: &Path, un: &Path, max_bytes: u64, max_files: u64) -> Result<()> {
    let out = Command::new("unzip").arg("-Z1").arg(ipa).output().context("running unzip")?;
    anyhow::ensure!(out.status.success(), "unzip -Z1: {}", String::from_utf8_lossy(&out.stderr).trim());
    let names = String::from_utf8_lossy(&out.stdout);
    let mut n = 0u64;
    for name in names.lines() {
        anyhow::ensure!(safe_entry_name(name), "the archive has an entry outside its own folder: {name:?}");
        n += 1;
    }
    anyhow::ensure!(n <= max_files, "the archive has {n} entries (more than {max_files})");
    // "N files, X bytes uncompressed, Y bytes compressed: Z%"
    let out = Command::new("unzip").arg("-Zt").arg(ipa).output().context("running unzip")?;
    let t = String::from_utf8_lossy(&out.stdout);
    let declared: u64 = t.split(',').nth(1).and_then(|x| x.split_whitespace().next()).and_then(|x| x.parse().ok()).unwrap_or(0);
    anyhow::ensure!(declared <= max_bytes, "the archive unpacks to {declared} bytes (more than {max_bytes})");
    let child = Command::new("unzip").args(["-q", "-o"]).arg(ipa).arg("-d").arg(un).stdout(std::process::Stdio::null()).stderr(std::process::Stdio::piped()).spawn().context("running unzip")?;
    watch(child, "unzip", un, (max_bytes, max_files), Duration::from_millis(100), Duration::from_secs(1))?;
    let (b, f) = tree_size(un);
    anyhow::ensure!(b <= max_bytes && f <= max_files, "the archive unpacks to more than {max_bytes} bytes or {max_files} files");
    check_contained(un)
}

#[derive(Clone, Copy, PartialEq, Debug)]
enum Archive {
    Zip,
    /// plain or gzip-compressed (.tar, .tar.gz, .tgz)
    Tar,
}

/// What kind of archive a file is, by its first bytes (its name may say nothing: a download, `artifact`)
fn archive_format(p: &Path) -> Result<Archive> {
    let mut h = vec![0u8; 512];
    let mut f = std::fs::File::open(p).with_context(|| format!("reading {}", p.display()))?;
    let n = std::io::Read::read(&mut f, &mut h).context("reading the archive")?;
    h.truncate(n);
    if h.starts_with(b"PK\x03\x04") {
        Ok(Archive::Zip)
    } else if h.starts_with(&[0x1f, 0x8b]) || h.get(257..262) == Some(b"ustar") {
        Ok(Archive::Tar)
    } else {
        bail!("{} is not an .ipa, a .zip or a .tar / .tar.gz archive", p.display())
    }
}

/// unpack() for a tarball (plain or gzip): member names checked first and every member a plain file, directory or
/// symlink (no devices, hard links or fifos), tar watched against the same caps, links checked to stay inside
fn unpack_tar(tarball: &Path, un: &Path, max_bytes: u64, max_files: u64) -> Result<()> {
    let out = Command::new("tar").args(["-tvf"]).arg(tarball).env("LC_ALL", "C").output().context("running tar")?;
    anyhow::ensure!(out.status.success(), "tar -t: {}", String::from_utf8_lossy(&out.stderr).trim());
    let names = Command::new("tar").args(["-tf"]).arg(tarball).output().context("running tar")?;
    let (mut n, mut declared) = (0u64, 0u64);
    for (long, name) in String::from_utf8_lossy(&out.stdout).lines().zip(String::from_utf8_lossy(&names.stdout).lines()) {
        anyhow::ensure!(safe_entry_name(name), "the archive has an entry outside its own folder: {name:?}");
        anyhow::ensure!(matches!(long.chars().next(), Some('-' | 'd' | 'l')), "the archive has an entry that is not a file, folder or symbolic link: {name:?}");
        declared += long.split_whitespace().nth(2).and_then(|x| x.parse::<u64>().ok()).unwrap_or(0);
        n += 1;
    }
    anyhow::ensure!(n <= max_files, "the archive has {n} entries (more than {max_files})");
    anyhow::ensure!(declared <= max_bytes, "the archive unpacks to {declared} bytes (more than {max_bytes})");
    let child = Command::new("tar")
        .args(["-xf"])
        .arg(tarball)
        .args(["--no-same-owner", "--no-overwrite-dir", "-C"])
        .arg(un)
        .stdout(std::process::Stdio::null())
        .stderr(std::process::Stdio::piped())
        .spawn()
        .context("running tar")?;
    watch(child, "tar", un, (max_bytes, max_files), Duration::from_millis(250), Duration::ZERO)?;
    check_contained(un)
}

/// Waits for an unpacker (`what`) writing into `un`, its tree measured every `every` (polled each `tick`) and the
/// unpacker stopped once it is past the caps (bytes, files); its stderr when it fails
fn watch(mut child: std::process::Child, what: &str, un: &Path, (max_bytes, max_files): (u64, u64), tick: Duration, every: Duration) -> Result<()> {
    let mut last = Instant::now();
    let status = loop {
        if let Some(st) = child.try_wait()? {
            break st;
        }
        std::thread::sleep(tick);
        if last.elapsed() >= every {
            last = Instant::now();
            let (b, f) = tree_size(un);
            if b > max_bytes || f > max_files {
                let _ = child.kill();
                let _ = child.wait();
                bail!("the archive unpacks to more than {max_bytes} bytes or {max_files} files: stopped");
            }
        }
    };
    let mut err = String::new();
    if let Some(mut e) = child.stderr.take() {
        let _ = std::io::Read::read_to_string(&mut e, &mut err);
    }
    anyhow::ensure!(status.success(), "{what}: {}", err.trim());
    Ok(())
}

/// The one .app in an unpacked archive: at its top or a few folders down (`Build/Products/Debug-iphonesimulator/`),
/// or the app of the one .xcarchive in it. macOS's __MACOSX resource-fork folder is skipped.
fn app_in_archive(un: &Path, what: &str) -> Result<PathBuf> {
    let (mut apps, mut archives) = (vec![], vec![]);
    let mut stack = vec![(un.to_path_buf(), 0)];
    while let Some((d, depth)) = stack.pop() {
        for e in std::fs::read_dir(&d)?.flatten() {
            let p = e.path();
            if !e.file_type().is_ok_and(|t| t.is_dir()) || e.file_name() == "__MACOSX" {
                continue;
            }
            match p.extension().and_then(|x| x.to_str()) {
                Some("app") => apps.push(p),
                Some("xcarchive") => archives.push(p),
                _ if depth < 5 => stack.push((p, depth + 1)),
                _ => {}
            }
        }
    }
    match (apps.len(), archives.len()) {
        (1, 0) => only_app(apps[0].parent().unwrap_or(un), what),
        (0, 1) => only_app(&archives[0].join("Products/Applications"), what),
        (0, 0) => bail!("{what}: no .app or .xcarchive in it"),
        _ => {
            let rel: Vec<String> = apps.iter().chain(&archives).map(|p| p.strip_prefix(un).unwrap_or(p).display().to_string()).collect();
            bail!("{what}: more than one app in it ({}): unpack it and give the one to install", rel.join(", "))
        }
    }
}

/// Where `fetch` keeps downloads: $XDG_CACHE_HOME/x86sim/downloads, else ~/.cache/x86sim/downloads (never /tmp: RAM)
pub fn downloads_dir() -> PathBuf {
    let base = std::env::var_os("XDG_CACHE_HOME").map(PathBuf::from).filter(|p| p.is_absolute()).unwrap_or_else(|| PathBuf::from(std::env::var_os("HOME").unwrap_or_default()).join(".cache"));
    base.join("x86sim/downloads")
}

pub fn is_url(s: &str) -> bool {
    let l = s.get(..8).unwrap_or(s).to_ascii_lowercase();
    l.starts_with("https://") || l.starts_with("http://")
}

/// An http(s) URL downloaded (curl) into downloads_dir()/<hash of the URL>/<its file name>; asked again, the copy is
/// kept when the server says it has not changed (If-Modified-Since). Anything else is returned as it is.
pub fn fetch(input: &str) -> Result<PathBuf> {
    if !is_url(input) {
        return Ok(PathBuf::from(input));
    }
    use sha2::Digest;
    let key = crate::hex(&sha2::Sha256::digest(input.as_bytes())[..8]);
    let name = input.split(['?', '#']).next().unwrap_or("").rsplit('/').next().filter(|n| !n.is_empty() && *n != "." && *n != "..").unwrap_or("download");
    let name: String = name.chars().map(|c| if c.is_ascii_alphanumeric() || "._-+".contains(c) { c } else { '_' }).collect();
    let dir = downloads_dir().join(key);
    std::fs::create_dir_all(&dir).with_context(|| format!("creating {}", dir.display()))?;
    let file = dir.join(&name);
    let part = dir.join(format!(".{name}.part"));
    let _ = std::fs::remove_file(&part);
    let mut c = Command::new("curl");
    c.args(["-fsSL", "--retry", "2", "--proto", "=https,http", "--proto-redir", "=https,http", "--max-filesize"]).arg(MAX_UNPACKED_BYTES.to_string());
    c.args(["-H", "User-Agent: x86sim", "-w", "%{http_code}", "-o"]).arg(&part);
    if file.is_file() {
        c.arg("-z").arg(&file);
    }
    let out = c.arg("--").arg(input).stdin(std::process::Stdio::null()).output().context("running curl")?;
    let code = String::from_utf8_lossy(&out.stdout).trim().to_string();
    if !out.status.success() {
        let _ = std::fs::remove_file(&part);
        bail!("downloading {input}: {} (HTTP {code})", String::from_utf8_lossy(&out.stderr).trim());
    }
    if code == "304" && file.is_file() {
        let _ = std::fs::remove_file(&part);
        return Ok(file);
    }
    std::fs::rename(&part, &file)?;
    // a download of an .app is a zip or tarball whatever its name ends in: install reads its first bytes
    Ok(file)
}

/// Turns `input` (.app, .ipa, .xcarchive) into a simulator .app. `work`: a fresh dir for the unpacked / converted copy
/// (made; its old contents removed).
pub fn prepare(input: &Path, work: &Path) -> Result<Prepared> {
    prepare_opts(input, work, true)
}

/// What `prepare` would find, without converting anything (an .ipa is still unpacked into `work` to look inside)
pub fn inspect(input: &Path, work: &Path) -> Result<Prepared> {
    prepare_opts(input, work, false)
}

fn prepare_opts(input: &Path, work: &Path, convert: bool) -> Result<Prepared> {
    let input = input.canonicalize().with_context(|| input.display().to_string())?;
    let ext = input.extension().map(|e| e.to_string_lossy().to_lowercase()).unwrap_or_default();
    let mut notes = vec![];
    let fresh = |d: &Path| -> Result<()> {
        if d.exists() {
            std::fs::remove_dir_all(d)?;
        }
        std::fs::create_dir_all(d)?;
        Ok(())
    };
    let (src, mut kind, unpacked) = if input.is_dir() && ext == "app" {
        (input.clone(), "app", false)
    } else if input.is_dir() && ext == "xcarchive" {
        (only_app(&input.join("Products/Applications"), "xcarchive")?, "xcarchive", false)
    } else if input.is_file() {
        let format = archive_format(&input)?;
        fresh(work)?;
        let un = work.join("unpacked");
        std::fs::create_dir_all(&un)?;
        // X86SIM_DEVAPP_MAX_MB: a lower cap (tests/devapp/hostile.sh); never a higher one
        let max = std::env::var("X86SIM_DEVAPP_MAX_MB").ok().and_then(|v| v.parse::<u64>().ok()).map(|m| (m << 20).min(MAX_UNPACKED_BYTES)).unwrap_or(MAX_UNPACKED_BYTES);
        match format {
            Archive::Zip => unpack(&input, &un, max, MAX_UNPACKED_FILES)?,
            Archive::Tar => unpack_tar(&input, &un, max, MAX_UNPACKED_FILES)?,
        }
        if un.join("Payload").is_dir() {
            (only_app(&un.join("Payload"), "ipa")?, "ipa", true)
        } else {
            // a CI / cloud build's artifact: the .app (or an .xcarchive) somewhere in a zip or tarball
            let what = if format == Archive::Zip { "zip archive" } else { "tar archive" };
            (app_in_archive(&un, what)?, what, true)
        }
    } else {
        bail!("{}: give an .app, .ipa, .xcarchive, or a .zip / .tar.gz / .tar holding one", input.display());
    };
    anyhow::ensure!(src.join("Info.plist").is_file(), "{} is not an app bundle (no Info.plist)", src.display());

    // look first: what platform, encryption, slices
    let files = machos(&src)?;
    let exe = info_value(&src, "CFBundleExecutable").unwrap_or_default();
    anyhow::ensure!(!exe.is_empty() && files.contains(&src.join(&exe)), "{}: its executable {exe:?} (CFBundleExecutable) is missing or not a Mach-O", src.display());
    let mut bins = vec![];
    let mut problems = vec![];
    let mut legacy = vec![];
    // the Metal API the libsimshim of the app's platform defines (crate::flatmetal)
    let exe_platform = std::fs::read(src.join(&exe)).ok().and_then(|b| arm64_range(&b).ok().and_then(|(r, ..)| scan_thin(&b[r]).ok())).map(|s| s.platform).unwrap_or(2);
    let shim = crate::flatmetal::simshim_path(exe_platform);
    let metal_api = crate::flatmetal::simshim_symbols(&shim).unwrap_or_else(|e| {
        notes.push(format!("no libsimshim to bind Metal 4 API from ({e:#}): its imports are left as they are"));
        Default::default()
    });
    // the Swift Metal overlay: what it exports goes through it, not flat lookup to libsimshim
    let overlay = crate::flatmetal::overlay_path(exe_platform).map(|p| crate::flatmetal::overlay(&p));
    let (overlay, overlay_err) = match overlay {
        Some(Ok(o)) => (Some(o), None),
        Some(Err(e)) => (None, Some(format!("{e:#}"))),
        None => (None, None),
    };
    let flat_api: std::collections::HashSet<String> = match &overlay {
        Some(o) => metal_api.difference(&o.symbols).cloned().collect(),
        None => metal_api.clone(),
    };
    // MetalFX: the runtime has none; host/metalfx's goes in the app
    let metalfx = crate::flatmetal::metalfx_path(exe_platform).map(|p| crate::flatmetal::metalfx(&p));
    let (metalfx, metalfx_err) = match metalfx {
        Some(Ok(f)) => (Some(f), None),
        Some(Err(e)) => (None, Some(format!("{e:#}"))),
        None => (None, Some("there is one for iOS only".into())),
    };
    for f in &files {
        let rel = f.strip_prefix(&src).unwrap_or(f).to_string_lossy().into_owned();
        let bytes = std::fs::read(f)?;
        let (range, dropped, _) = match arm64_range(&bytes) {
            Ok(x) => x,
            Err(e) => {
                problems.push(format!("{rel}: {e}"));
                continue;
            }
        };
        let s = scan_thin(&bytes[range.clone()]).with_context(|| rel.clone())?;
        let swift = match &overlay {
            Some(o) => crate::flatmetal::overlay_imports(&bytes[range.clone()], o).with_context(|| rel.clone())?.len(),
            None => 0,
        };
        let fx = crate::flatmetal::loads(&bytes[range.clone()], crate::flatmetal::METALFX).with_context(|| rel.clone())?;
        let flat = crate::flatmetal::scan(&bytes[range], &flat_api).with_context(|| rel.clone())?;
        legacy.extend(flat.legacy.iter().map(|l| format!("{rel}: {l}")));
        bins.push(Binary {
            path: rel,
            platform: s.platform,
            platform_name: platform_label(s.platform).into(),
            encrypted: s.encrypted,
            dropped_slices: dropped,
            entitlements: s.entitlements.is_some(),
            flat_imports: flat.retargeted.len(),
            swift_overlay_imports: swift,
            metalfx: fx,
            changed: false,
        });
    }
    let enc: Vec<&str> = bins.iter().filter(|b| b.encrypted).map(|b| b.path.as_str()).collect();
    if !enc.is_empty() {
        bail!(
            "{} is encrypted with FairPlay (an App Store download: LC_ENCRYPTION_INFO cryptid=1 in {}). It only runs on the device it was bought for; install a development / ad-hoc / enterprise export (Xcode: Product > Archive > Distribute App > Debugging or Release Testing) or the simulator build",
            input.file_name().unwrap_or_default().to_string_lossy(),
            enc.join(", ")
        );
    }
    anyhow::ensure!(problems.is_empty(), "can't run in the simulator: {}", problems.join("; "));
    let other: Vec<String> = bins.iter().filter(|b| !matches!(b.platform, 0 | 2 | 3 | 4 | 11) && !is_simulator(b.platform)).map(|b| format!("{} ({})", b.path, b.platform_name)).collect();
    anyhow::ensure!(other.is_empty(), "built for another platform: {}", other.join(", "));
    if !legacy.is_empty() {
        notes.push(format!("Metal API the simulator runtime lacks, bound with dyld-info opcodes (not retargeted: they fail to bind): {}", legacy.join(", ")));
    }
    let device = bins.iter().any(|b| simulator_of(b.platform).is_some() || !b.dropped_slices.is_empty());
    let flat: usize = bins.iter().map(|b| b.flat_imports).sum();
    let swift: usize = bins.iter().map(|b| b.swift_overlay_imports).sum();
    let fx = bins.iter().filter(|b| b.metalfx).count();
    if !device && flat == 0 && swift == 0 && fx == 0 {
        kind = if kind == "app" { "simulator app" } else { kind };
        return Ok(Prepared { app: src, kind: kind.into(), converted: false, binaries: bins, notes, ..Default::default() });
    }
    if kind == "app" {
        kind = if device { "device app" } else { "simulator app" };
    }
    if !convert {
        notes.push(if device {
            "a device build: install converts it for the simulator"
        } else if flat + swift > 0 {
            "uses Metal API the simulator runtime lacks: install retargets it to libsimshim"
        } else {
            "loads MetalFX, which the simulator runtime lacks: install binds it to host/metalfx's MetalFX.framework"
        }
        .into());
        return Ok(Prepared { app: src, kind: kind.into(), converted: false, binaries: bins, notes, ..Default::default() });
    }

    // convert a copy
    let dst = if unpacked {
        src.clone()
    } else {
        fresh(work)?;
        let dst = work.join(src.file_name().unwrap());
        let out = Command::new("cp").args(["-a", "--reflink=auto"]).arg(&src).arg(&dst).output().context("copying the app")?;
        anyhow::ensure!(out.status.success(), "cp: {}", String::from_utf8_lossy(&out.stderr).trim());
        dst
    };
    // the copy (or the unpacked .ipa, checked already) is written to below: no link in it may lead out of it
    check_contained(&dst)?;
    let ents_dir = work.join("entitlements");
    std::fs::create_dir_all(&ents_dir)?;
    let mut scoped: Vec<(String, PathBuf)> = vec![];
    let mut no_room = vec![];
    let mut fx_no_room = vec![];
    for b in bins.iter_mut() {
        let p = dst.join(&b.path);
        let mut bytes = std::fs::read(&p)?;
        let (range, _, thinned) = arm64_range(&bytes)?;
        let img = &mut bytes[range];
        let ents = scan_thin(img)?.entitlements;
        let changed = retag_thin(img).with_context(|| b.path.clone())?;
        // its Swift Metal imports through the overlay; with no room for the rpath, flat lookup to libsimshim as before
        let mut api = &flat_api;
        let mut relinked = false;
        if let (Some(o), true) = (&overlay, b.swift_overlay_imports > 0) {
            let main_rpath = if b.path == exe { &["@executable_path/Frameworks"][..] } else { &[] };
            match crate::flatmetal::relink(img, o, &crate::flatmetal::frameworks_rpath(&b.path), main_rpath).with_context(|| b.path.clone())? {
                crate::flatmetal::Relink::Done { .. } => relinked = true,
                crate::flatmetal::Relink::NoRoom => {
                    no_room.push(b.path.clone());
                    b.swift_overlay_imports = 0;
                    api = &metal_api;
                }
            }
        }
        // MetalFX through the app's copy; there is nothing to fall back on without room for the rpath
        if let (Some(f), true) = (&metalfx, b.metalfx) {
            let main_rpath = if b.path == exe { &["@executable_path/Frameworks"][..] } else { &[] };
            match crate::flatmetal::relink_metalfx(img, f, &crate::flatmetal::frameworks_rpath(&b.path), main_rpath).with_context(|| b.path.clone())? {
                crate::flatmetal::Relink::Done { .. } => relinked = true,
                crate::flatmetal::Relink::NoRoom => fx_no_room.push(b.path.clone()),
            }
        }
        let flat = crate::flatmetal::retarget(img, api).with_context(|| b.path.clone())?;
        b.flat_imports = flat.retargeted.len();
        if changed || thinned || relinked || !flat.retargeted.is_empty() {
            std::fs::write(&p, img)?;
            b.changed = true;
        }
        if let Some(e) = ents {
            let f = ents_dir.join(format!("{}.plist", scoped.len()));
            std::fs::write(&f, e)?;
            scoped.push((b.path.clone(), f));
        }
    }
    let dropped: Vec<String> = bins.iter().filter(|b| !b.dropped_slices.is_empty()).map(|b| format!("{} ({})", b.path, b.dropped_slices.join(", "))).collect();
    if !dropped.is_empty() {
        notes.push(format!("kept the arm64 slice only: {}", dropped.join("; ")));
    }
    let flat: usize = bins.iter().map(|b| b.flat_imports).sum();
    if flat > 0 {
        let n = bins.iter().filter(|b| b.flat_imports > 0).count();
        notes.push(format!("{flat} import(s) of Metal API the simulator runtime lacks (Metal 4) bound to libsimshim ({}) by flat lookup, in {n} binar{}", shim.display(), if n == 1 { "y" } else { "ies" }));
    }
    let swift: usize = bins.iter().map(|b| b.swift_overlay_imports).sum();
    if let (Some(o), true) = (&overlay, swift > 0) {
        let fw = dst.join("Frameworks");
        std::fs::create_dir_all(&fw)?;
        std::fs::copy(&o.path, fw.join(crate::flatmetal::OVERLAY_FILE)).with_context(|| o.path.display().to_string())?;
        let n = bins.iter().filter(|b| b.swift_overlay_imports > 0).count();
        notes.push(format!("{swift} import(s) of Swift Metal API the simulator runtime lacks bound to Frameworks/{} (from {}) in place of libswiftMetal, in {n} binar{}", crate::flatmetal::OVERLAY_FILE, o.path.display(), if n == 1 { "y" } else { "ies" }));
    }
    if !no_room.is_empty() {
        notes.push(format!("no header room for an rpath to Frameworks/ (Swift Metal imports left on flat lookup to libsimshim): {}", no_room.join(", ")));
    }
    if let (Some(f), true) = (&metalfx, fx > fx_no_room.len()) {
        let to = dst.join("Frameworks").join(crate::flatmetal::METALFX_DIR);
        std::fs::create_dir_all(to.parent().unwrap())?;
        if to.symlink_metadata().is_ok() {
            notes.push(format!("replaced the app's own Frameworks/{}", crate::flatmetal::METALFX_DIR));
            std::fs::remove_dir_all(&to).with_context(|| to.display().to_string())?;
        }
        let out = Command::new("cp").args(["-R", "--reflink=auto"]).arg(&f.dir).arg(&to).output().context("copying MetalFX.framework")?;
        anyhow::ensure!(out.status.success(), "cp: {}", String::from_utf8_lossy(&out.stderr).trim());
        let n = fx - fx_no_room.len();
        notes.push(format!("MetalFX (the simulator runtime has none) bound to Frameworks/{} (from {}) in {n} binar{}", crate::flatmetal::METALFX_DIR, f.dir.display(), if n == 1 { "y" } else { "ies" }));
    }
    if !fx_no_room.is_empty() {
        notes.push(format!("no header room for an rpath to Frameworks/: MetalFX is not bound and these do not load: {}", fx_no_room.join(", ")));
    }
    if let (Some(e), true) = (&metalfx_err, fx > 0) {
        notes.push(format!("no MetalFX.framework ({e}; host/metalfx/build.sh builds it, X86SIM_METALFX_FRAMEWORK names one): {fx} binar{} that load MetalFX do not load", if fx == 1 { "y" } else { "ies" }));
    }
    if let (Some(e), true) = (&overlay_err, flat + swift > 0) {
        notes.push(format!("no Swift Metal overlay ({e}): Swift Metal imports the runtime lacks are bound by flat lookup to libsimshim, which has only some"));
    }
    let plists = retag_plists(&dst)?;
    notes.push(format!("Info.plist platform keys set to the simulator in {plists} bundle(s)"));
    sign(&dst, &scoped)?;
    notes.push(format!("ad-hoc signed; entitlements kept for {} binar{}", scoped.len(), if scoped.len() == 1 { "y" } else { "ies" }));
    if dst.join("embedded.mobileprovision").exists() {
        notes.push("embedded.mobileprovision left in place (the simulator does not read it)".into());
    }
    if let Some(n) = flutter_release_note(&dst) {
        notes.push(n);
    }
    Ok(Prepared { app: dst, kind: kind.into(), converted: true, binaries: bins, notes, ..Default::default() })
}

/// A Flutter release build (Dart compiled ahead of time: no kernel snapshot in App.framework) runs on x86Sim but its
/// engine draws nothing yet (Impeller asks for wide-gamut BGRA10_XR drawables the Metal-to-Vulkan service does not make
/// over an IOSurface); the simulator build is what Flutter itself runs on a simulator
fn flutter_release_note(app: &Path) -> Option<String> {
    let fws = app.join("Frameworks");
    (fws.join("Flutter.framework").is_dir() && fws.join("App.framework/flutter_assets").is_dir() && !fws.join("App.framework/flutter_assets/kernel_blob.bin").exists()).then(|| {
        "a Flutter release (device) build: its screen stays black on x86Sim; build the app for the simulator instead (x86sim dev build / dev_run in the app's folder: debug, Flutter's simulator engine, as on a Mac)".into()
    })
}

/// Rewrites the platform keys of every bundle's Info.plist (XML or binary, kept in its format). Returns how many.
fn retag_plists(app: &Path) -> Result<usize> {
    fn walk(d: &Path, top: bool, n: &mut usize) -> Result<()> {
        let p = d.join("Info.plist");
        if (top || d.extension().is_some()) && p.symlink_metadata().is_ok_and(|m| m.is_file()) {
            *n += usize::from(retag(&p)?);
        }
        for e in std::fs::read_dir(d)?.flatten() {
            if e.file_type().is_ok_and(|t| t.is_dir()) {
                walk(&e.path(), false, n)?;
            }
        }
        Ok(())
    }
    fn retag(p: &Path) -> Result<bool> {
        let raw = std::fs::read(p)?;
        let Some(mut pl) = plist::Value::from_reader(std::io::Cursor::new(&raw)).ok().and_then(plist::Value::into_dictionary) else { return Ok(false) };
        let str_of = |k: &str| pl.get(k).and_then(|v| v.as_string()).map(str::to_string);
        let listed = pl.get("CFBundleSupportedPlatforms").and_then(|v| v.as_array()).into_iter().flatten().filter_map(|v| v.as_string()).find_map(|x| PLATFORMS.iter().find(|p| p.2 == x));
        let (dt, sdk_name) = (str_of("DTPlatformName"), str_of("DTSDKName"));
        let Some(&(_, _, dev, sim, sdk)) = listed.or_else(|| PLATFORMS.iter().find(|p| dt.as_deref() == Some(&p.2.to_lowercase()))) else { return Ok(false) };
        pl.insert("CFBundleSupportedPlatforms".into(), plist::Value::Array(vec![sim.into()]));
        pl.insert("DTPlatformName".into(), sdk.into());
        if let Some(n) = sdk_name.filter(|n| n.to_lowercase().starts_with(&dev.to_lowercase())) {
            pl.insert("DTSDKName".into(), format!("{sdk}{}", &n[dev.len()..]).into());
        }
        if raw.starts_with(b"bplist") {
            plist::to_file_binary(p, &pl)?;
        } else {
            plist::to_file_xml(p, &pl)?;
        }
        Ok(true)
    }
    let mut n = 0;
    walk(app, true, &mut n).context("Info.plist")?;
    Ok(n)
}

/// rcodesign, as build/linux-bin/codesign finds it (PATH, then ~/.local/bin, where `x86sim dev setup` puts it, then
/// ~/.cargo/bin)
fn rcodesign() -> Result<PathBuf> {
    let mut dirs: Vec<PathBuf> = std::env::var_os("PATH").map(|p| std::env::split_paths(&p).collect()).unwrap_or_default();
    if let Some(h) = std::env::var_os("HOME") {
        dirs.push(PathBuf::from(&h).join(".local/bin"));
        dirs.push(PathBuf::from(h).join(".cargo/bin"));
    }
    dirs.into_iter().map(|d| d.join("rcodesign")).find(|p| p.is_file()).ok_or_else(|| anyhow::anyhow!("rcodesign not found (cargo install apple-codesign): needed to re-sign the converted app"))
}

/// A bundle's .dSYM folders, moved out beside it while rcodesign signs it and put back when this goes (after an error
/// too). Xcode writes a hosted test bundle's dSYM into its host app (PlugIns/<Tests>.xctest.dSYM: the test bundle's
/// DWARF_DSYM_FOLDER_PATH is its TARGET_BUILD_DIR) and seals its files as plain resources; rcodesign signs the DWARF
/// file in it as nested code and fails ("__LINKEDIT isn't final Mach-O segment": __DWARF comes after it), and its
/// --exclude does not leave it out
struct DsymsAside {
    dir: PathBuf,
    moved: Vec<(PathBuf, PathBuf)>,
}

impl DsymsAside {
    fn new(app: &Path) -> Result<DsymsAside> {
        let name = app.file_name().unwrap_or_default().to_string_lossy();
        let dir = app.with_file_name(format!(".{name}.dsyms-{}", std::process::id()));
        let mut aside = DsymsAside { dir, moved: vec![] };
        let mut dirs = vec![app.to_path_buf()];
        while let Some(d) = dirs.pop() {
            for e in std::fs::read_dir(&d).with_context(|| d.display().to_string())?.flatten() {
                if !e.file_type().is_ok_and(|t| t.is_dir()) {
                    continue;
                }
                if e.path().extension().is_some_and(|x| x == "dSYM") {
                    let to = aside.dir.join(aside.moved.len().to_string());
                    std::fs::create_dir_all(&to)?;
                    let to = to.join(e.file_name());
                    std::fs::rename(e.path(), &to).with_context(|| format!("moving {} aside while signing", e.path().display()))?;
                    aside.moved.push((e.path(), to));
                } else {
                    dirs.push(e.path());
                }
            }
        }
        Ok(aside)
    }
}

impl Drop for DsymsAside {
    fn drop(&mut self) {
        for (at, to) in &self.moved {
            if let Err(e) = std::fs::rename(to, at) {
                eprintln!("x86sim: putting {} back: {e}", at.display());
            }
        }
        let _ = std::fs::remove_dir_all(&self.dir);
    }
}

/// Ad-hoc signs the bundle (nested bundles too, inside out, as rcodesign does) with each binary's own entitlements:
/// the main executable's unscoped, the others scoped by their bundle-relative path. Its .dSYM folders are left out
/// (DsymsAside).
pub(crate) fn sign(app: &Path, ents: &[(String, PathBuf)]) -> Result<()> {
    let _aside = DsymsAside::new(app)?;
    let main_exe = info_value(app, "CFBundleExecutable").unwrap_or_default();
    let mut cmd = Command::new(rcodesign()?);
    cmd.arg("sign");
    for (rel, f) in ents {
        // rcodesign's scoped form is PATH:FILE: a ':' in the bundle path would be read as the separator
        anyhow::ensure!(*rel == main_exe || !rel.contains(':'), "{rel}: a ':' in a binary's path can't be passed to rcodesign");
        if *rel == main_exe {
            cmd.arg("--entitlements-xml-file").arg(f);
        } else {
            cmd.arg("--entitlements-xml-file").arg(format!("{rel}:{}", f.display()));
        }
    }
    let out = cmd.arg(app).output().context("running rcodesign")?;
    anyhow::ensure!(out.status.success(), "rcodesign sign: {}", String::from_utf8_lossy(&out.stderr).lines().filter(|l| l.contains("error") || l.contains("Error")).collect::<Vec<_>>().join("; "));
    Ok(())
}

fn info_value(app: &Path, key: &str) -> Option<String> {
    Some(plist::Value::from_file(app.join("Info.plist")).ok()?.into_dictionary()?.get(key).and_then(|v| v.as_string()).unwrap_or_default().to_string())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::macho::{FAT_MAGIC, FAT_MAGIC_64};

    fn macho(cmds: &[Vec<u8>], pad: usize) -> Vec<u8> {
        let size: usize = cmds.iter().map(|c| c.len()).sum();
        let mut b = vec![];
        for v in [MH_MAGIC_64, CPU_TYPE_ARM64, 0, 2, cmds.len() as u32, size as u32, 0, 0] {
            b.extend(v.to_le_bytes());
        }
        for c in cmds {
            b.extend(c);
        }
        b.resize(b.len() + pad, 0);
        b
    }
    fn cmd(words: &[u32]) -> Vec<u8> {
        words.iter().flat_map(|w| w.to_le_bytes()).collect()
    }

    #[test]
    fn build_version_is_retagged() {
        let mut b = macho(&[cmd(&[LC_BUILD_VERSION, 24, 2, 0x1b0000, 0x1b0200, 0])], 64);
        assert!(retag_thin(&mut b).unwrap());
        assert_eq!(scan_thin(&b).unwrap().platform, 7);
        let mut tv = macho(&[cmd(&[LC_BUILD_VERSION, 24, 3, 0, 0, 0])], 0);
        retag_thin(&mut tv).unwrap();
        assert_eq!(scan_thin(&tv).unwrap().platform, 8);
    }

    #[test]
    fn flutter_release_builds_are_named() {
        let d = std::env::temp_dir().join(format!("x86sim-devapp-flutter-{}", std::process::id()));
        let assets = d.join("Frameworks/App.framework/flutter_assets");
        std::fs::create_dir_all(&assets).unwrap();
        std::fs::create_dir_all(d.join("Frameworks/Flutter.framework")).unwrap();
        assert!(flutter_release_note(&d).is_some_and(|n| n.contains("x86sim dev build")));
        // a debug build carries its kernel snapshot: it draws
        std::fs::write(assets.join("kernel_blob.bin"), "").unwrap();
        assert!(flutter_release_note(&d).is_none());
        std::fs::remove_dir_all(&d).unwrap();
        assert!(flutter_release_note(&d).is_none());
    }

    #[test]
    fn version_min_becomes_build_version() {
        let mut b = macho(&[cmd(&[LC_VERSION_MIN_IPHONEOS, 16, 0x0c0000, 0x0e0000]), cmd(&[0x1b, 24, 1, 2, 3, 4])], 16);
        assert!(retag_thin(&mut b).unwrap());
        assert_eq!(rd32(&b, 20).unwrap(), 48);
        assert_eq!(&b[32..56], &cmd(&[LC_BUILD_VERSION, 24, 7, 0x0c0000, 0x0e0000, 0])[..]);
        // the following command moved along intact
        assert_eq!(&b[56..80], &cmd(&[0x1b, 24, 1, 2, 3, 4])[..]);
        // without padding it is refused
        let mut tight = macho(&[cmd(&[LC_VERSION_MIN_IPHONEOS, 16, 0, 0])], 0);
        assert!(retag_thin(&mut tight).is_err());
    }

    #[test]
    fn encryption_is_seen() {
        let b = macho(&[cmd(&[LC_ENCRYPTION_INFO_64, 24, 0x4000, 0x1000, 1, 0])], 0);
        assert!(scan_thin(&b).unwrap().encrypted);
        let b = macho(&[cmd(&[LC_ENCRYPTION_INFO_64, 24, 0x4000, 0x1000, 0, 0])], 0);
        assert!(!scan_thin(&b).unwrap().encrypted);
    }

    #[test]
    fn thin_uses_the_entire_file_buffer() {
        let thin = macho(&[cmd(&[LC_BUILD_VERSION, 24, 7, 0, 0, 0])], 8192);
        let (range, dropped, thinned) = arm64_range(&thin).unwrap();
        assert_eq!(range, 0..thin.len());
        assert!(dropped.is_empty());
        assert!(!thinned);
        assert_eq!(scan_thin(&thin[range]).unwrap().platform, 7);
    }

    #[test]
    fn fat_keeps_arm64() {
        let thin = macho(&[cmd(&[LC_BUILD_VERSION, 24, 2, 0, 0, 0])], 0);
        let mut fat = vec![];
        for v in [FAT_MAGIC, 2, 12, 9, 64, 0, 14, CPU_TYPE_ARM64, 0, 64 + thin.len() as u32, thin.len() as u32, 14] {
            fat.extend(v.to_be_bytes());
        }
        fat.resize(64, 0);
        fat.extend(&thin); // "armv7" slice (content irrelevant)
        fat.extend(&thin);
        let (range, dropped, thinned) = arm64_range(&fat).unwrap();
        assert!(thinned);
        assert_eq!(dropped, vec!["armv7".to_string()]);
        assert_eq!(range, 64 + thin.len()..fat.len());
        assert_eq!(&fat[range.clone()], thin.as_slice());
        assert!(retag_thin(&mut fat[range.clone()]).unwrap());
        assert_eq!(scan_thin(&fat[range]).unwrap().platform, 7);
        assert_eq!(&fat[64..64 + thin.len()], thin.as_slice());
        // arm64e alone is refused
        let mut e = thin.clone();
        wr32(&mut e, 8, 2).unwrap();
        assert!(arm64_range(&e).is_err());
    }

    #[test]
    fn entitlements_from_signature() {
        let xml = b"<?xml version=\"1.0\"?><plist><dict><key>application-identifier</key><string>T.x</string></dict></plist>";
        let mut blob = vec![];
        blob.extend(0xfade_7171u32.to_be_bytes());
        blob.extend(((8 + xml.len()) as u32).to_be_bytes());
        blob.extend(xml);
        let mut sig = vec![];
        sig.extend(0xfade_0cc0u32.to_be_bytes());
        sig.extend(((20 + blob.len()) as u32).to_be_bytes());
        sig.extend(1u32.to_be_bytes());
        sig.extend(5u32.to_be_bytes());
        sig.extend(20u32.to_be_bytes());
        sig.extend(&blob);
        let mut b = macho(&[cmd(&[LC_CODE_SIGNATURE, 16, 0, sig.len() as u32])], 0);
        let at = b.len() as u32;
        wr32(&mut b, 32 + 8, at).unwrap();
        b.extend(&sig);
        assert_eq!(scan_thin(&b).unwrap().entitlements.as_deref(), Some(&xml[..]));
    }

    #[test]
    fn malformed_machos_are_errors_not_panics() {
        // the review's case: ncmds 2, sizeofcmds 24 (one LC_BUILD_VERSION), the file ends there
        let mut b = macho(&[cmd(&[LC_BUILD_VERSION, 24, 2, 0, 0, 0])], 0);
        wr32(&mut b, 16, 2).unwrap();
        assert!(scan_thin(&b).is_err());
        assert!(retag_thin(&mut b.clone()).is_err());
        // short commands: LC_BUILD_VERSION of 8 bytes, LC_SEGMENT_64 of 8, sections past the command, VERSION_MIN of 24
        for c in [cmd(&[LC_BUILD_VERSION, 8]), cmd(&[LC_SEGMENT_64, 8]), cmd(&[LC_ENCRYPTION_INFO_64, 8]), cmd(&[LC_CODE_SIGNATURE, 8])] {
            let mut b = macho(&[c], 0);
            assert!(scan_thin(&b).is_err());
            assert!(retag_thin(&mut b).is_err());
        }
        let mut seg = vec![0u32; 18];
        seg[0] = LC_SEGMENT_64;
        seg[1] = 72;
        seg[16] = 0xffff_ffff; // nsects
        let mut b = macho(&[cmd(&seg)], 0);
        assert!(retag_thin(&mut b).is_err());
        let mut b = macho(&[cmd(&[LC_VERSION_MIN_IPHONEOS, 24, 0, 0, 0, 0])], 64);
        assert!(retag_thin(&mut b).is_err());
        // a cmdsize that wraps, sizeofcmds past the end
        let mut b = macho(&[cmd(&[LC_BUILD_VERSION, 24, 2, 0, 0, 0])], 0);
        wr32(&mut b, 36, u32::MAX).unwrap();
        assert!(scan_thin(&b).is_err());
        let mut b = macho(&[], 0);
        wr32(&mut b, 20, u32::MAX).unwrap();
        assert!(scan_thin(&b).is_err());
        // arm64_range: 4 bytes of a thin magic, a fat slice whose offset + size wraps, a huge fat count
        assert!(arm64_range(&MH_MAGIC_64.to_le_bytes()).is_err());
        assert!(arm64_range(&[]).is_err());
        let mut fat = vec![];
        for v in [FAT_MAGIC_64, 1, CPU_TYPE_ARM64, 0] {
            fat.extend(v.to_be_bytes());
        }
        fat.extend(u64::MAX.to_be_bytes());
        fat.extend(16u64.to_be_bytes());
        fat.extend(0u64.to_be_bytes());
        assert!(arm64_range(&fat).is_err());
        let mut fat = vec![];
        for v in [FAT_MAGIC, u32::MAX] {
            fat.extend(v.to_be_bytes());
        }
        assert!(arm64_range(&fat).is_err());
        // a signature with a huge count and a blob length below its header
        let mut sig = vec![];
        for v in [0xfade_0cc0u32, 0, u32::MAX, 5, 20, 0xfade_7171, 2] {
            sig.extend(v.to_be_bytes());
        }
        assert!(signature_entitlements(&sig, 0, sig.len()).is_none());
        assert!(signature_entitlements(&sig, usize::MAX, 2).is_none());
    }

    /// A fuzz-ish pass: every truncation and many single-byte corruptions of valid images never panic
    #[test]
    fn truncations_and_corruptions_never_panic() {
        let seg = {
            let mut w = vec![0u32; 18 + 20];
            w[0] = LC_SEGMENT_64;
            w[1] = 152;
            w[16] = 1;
            w[18 + 12] = 0x400;
            w
        };
        let base = macho(&[cmd(&[LC_VERSION_MIN_IPHONEOS, 16, 0x0c0000, 0x0e0000]), cmd(&seg), cmd(&[LC_ENCRYPTION_INFO_64, 24, 0, 0, 0, 0])], 64);
        for n in 0..base.len() {
            let _ = scan_thin(&base[..n]);
            let _ = retag_thin(&mut base[..n].to_vec());
            let _ = arm64_range(&base[..n]);
        }
        let mut x: u32 = 0x1234_5678;
        for _ in 0..20000 {
            x ^= x << 13;
            x ^= x >> 17;
            x ^= x << 5;
            let mut b = base.clone();
            let i = x as usize % b.len();
            b[i] = (x >> 8) as u8;
            let _ = scan_thin(&b);
            let _ = retag_thin(&mut b);
        }
    }

    #[test]
    fn entry_names_and_links_stay_inside() {
        assert!(safe_entry_name("Payload/A.app/Info.plist"));
        assert!(!safe_entry_name("/etc/passwd"));
        assert!(!safe_entry_name("Payload/../../x"));
        assert!(!safe_entry_name("..\\x"));
        let d = crate::aot::scratch().join(format!("devapp-test-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&d);
        let root = d.join("root");
        std::fs::create_dir_all(root.join("A.app/Frameworks")).unwrap();
        std::fs::write(root.join("A.app/Info.plist"), b"x").unwrap();
        std::os::unix::fs::symlink("../Info.plist", root.join("A.app/Frameworks/ok")).unwrap();
        check_contained(&root).unwrap();
        std::os::unix::fs::symlink("../../../outside", root.join("A.app/bad")).unwrap();
        assert!(check_contained(&root).is_err());
        std::fs::remove_file(root.join("A.app/bad")).unwrap();
        std::os::unix::fs::symlink(&d, root.join("A.app/abs")).unwrap();
        assert!(check_contained(&root).is_err());
        std::fs::remove_file(root.join("A.app/abs")).unwrap();
        // a symlinked .app is refused by only_app
        std::fs::create_dir_all(d.join("Payload")).unwrap();
        std::os::unix::fs::symlink(root.join("A.app"), d.join("Payload/Evil.app")).unwrap();
        assert!(only_app(&d.join("Payload"), "ipa").unwrap_err().to_string().contains("symbolic link"));
        let _ = std::fs::remove_dir_all(&d);
    }

    #[test]
    fn apps_in_zips_and_tarballs() {
        let d = crate::aot::scratch().join(format!("devapp-arch-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&d);
        let src = d.join("src");
        std::fs::create_dir_all(src.join("Build/Products/Debug-iphonesimulator/My App.app")).unwrap();
        std::fs::write(src.join("Build/Products/Debug-iphonesimulator/My App.app/Info.plist"), b"x").unwrap();
        std::fs::create_dir_all(src.join("__MACOSX/Other.app")).unwrap();
        let run = |c: &mut Command| assert!(c.current_dir(&src).output().unwrap().status.success());
        run(Command::new("tar").args(["-czf", "../a.tar.gz", "Build", "__MACOSX"]));
        run(Command::new("tar").args(["-cf", "../a.tar", "Build"]));
        run(Command::new("zip").args(["-qr", "../a.zip", "Build"]));
        for (f, kind) in [("a.tar.gz", Archive::Tar), ("a.tar", Archive::Tar), ("a.zip", Archive::Zip)] {
            assert_eq!(archive_format(&d.join(f)).unwrap(), kind, "{f}");
            let un = d.join(format!("un-{f}"));
            std::fs::create_dir_all(&un).unwrap();
            match kind {
                Archive::Zip => unpack(&d.join(f), &un, 1 << 20, 100).unwrap(),
                Archive::Tar => unpack_tar(&d.join(f), &un, 1 << 20, 100).unwrap(),
            }
            assert!(app_in_archive(&un, "t").unwrap().ends_with("Debug-iphonesimulator/My App.app"), "{f}");
        }
        // two apps: refused, naming both
        std::fs::create_dir_all(src.join("Build/B.app")).unwrap();
        run(Command::new("tar").args(["-czf", "../two.tgz", "Build"]));
        let un = d.join("un-two");
        std::fs::create_dir_all(&un).unwrap();
        unpack_tar(&d.join("two.tgz"), &un, 1 << 20, 100).unwrap();
        assert!(app_in_archive(&un, "t").unwrap_err().to_string().contains("more than one app"));
        // a hard link or a member outside the folder: refused before anything is written
        std::fs::hard_link(src.join("Build/Products/Debug-iphonesimulator/My App.app/Info.plist"), src.join("Build/B.app/Info.plist")).unwrap();
        run(Command::new("tar").args(["-cf", "../hard.tar", "Build"]));
        let un = d.join("un-hard");
        std::fs::create_dir_all(&un).unwrap();
        assert!(unpack_tar(&d.join("hard.tar"), &un, 1 << 20, 100).unwrap_err().to_string().contains("not a file"));
        run(Command::new("tar").args(["-cf", "../dots.tar", "-P", "--transform", "s,^Build,../Build,", "Build"]));
        assert!(unpack_tar(&d.join("dots.tar"), &un, 1 << 20, 100).unwrap_err().to_string().contains("outside"));
        // too big for the cap
        assert!(unpack_tar(&d.join("a.tar"), &d.join("un-hard"), 0, 100).unwrap_err().to_string().contains("bytes"));
        assert!(archive_format(&src.join("Build/B.app/Info.plist")).is_err());
        let _ = std::fs::remove_dir_all(&d);
    }

    /// A .dSYM's DWARF file as dsymutil lays it out: MH_DSYM, __TEXT with no file data, __LINKEDIT, then __DWARF
    fn dwarf_file() -> Vec<u8> {
        let seg = |name: &str, vmaddr: u64, vmsize: u64, fileoff: u64, filesize: u64| {
            let mut c = cmd(&[LC_SEGMENT_64, 72]);
            c.extend(format!("{name:\0<16}").as_bytes());
            [vmaddr, vmsize, fileoff, filesize].iter().for_each(|v| c.extend(v.to_le_bytes()));
            c.extend(cmd(&[7, 5, 0, 0]));
            c
        };
        let uuid = cmd(&[0x1b, 24, 1, 2, 3, 4]);
        let mut b = macho(&[uuid, cmd(&[LC_BUILD_VERSION, 24, 7, 0x1a0000, 0x1b0000, 0]), seg("__TEXT", 0, 0x4000, 0, 0), seg("__LINKEDIT", 0x4000, 0x1000, 0x1000, 0x100), seg("__DWARF", 0x5000, 0x1000, 0x2000, 0x100)], 0);
        wr32(&mut b, 12, crate::macho::MH_DSYM).unwrap();
        b.resize(0x2100, 0);
        b[0x2000..0x2010].copy_from_slice(b"DWARFDWARFDWARF!");
        b
    }

    /// A simulator app that install converts (a fat executable: its x86_64 slice goes) with a hosted test bundle's
    /// .dSYM inside, where Xcode 27.2 writes it (PlugIns/T.xctest.dSYM): signed, the dSYM back in place as it was.
    /// Before, rcodesign failed on its DWARF file: "__LINKEDIT isn't final Mach-O segment". Needs rcodesign.
    #[test]
    fn signing_leaves_dsyms_alone() {
        if rcodesign().is_err() {
            return eprintln!("skipped: no rcodesign");
        }
        let d = crate::aot::scratch().join(format!("devapp-dsym-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&d);
        let app = d.join("Demo.app");
        let sim = std::fs::read(Path::new(env!("CARGO_MANIFEST_DIR")).join("../../../tests/arm64/bench.sim")).unwrap();
        let x86 = vec![0u8; 64]; // (its content is not read)
        let mut fat = vec![];
        for v in [FAT_MAGIC, 2, 0x0100_0007, 3, 64, x86.len() as u32, 0, CPU_TYPE_ARM64, 0, 64 + x86.len() as u32, sim.len() as u32, 0] {
            fat.extend(v.to_be_bytes());
        }
        fat.resize(64, 0);
        fat.extend(&x86);
        fat.extend(&sim);
        let dwarf = "PlugIns/T.xctest.dSYM/Contents/Resources/DWARF/T";
        std::fs::create_dir_all(app.join(dwarf).parent().unwrap()).unwrap();
        std::fs::create_dir_all(app.join("PlugIns/T.xctest")).unwrap();
        std::fs::write(app.join("Demo"), &fat).unwrap();
        std::fs::write(app.join("PlugIns/T.xctest/T"), &sim).unwrap();
        std::fs::write(app.join(dwarf), dwarf_file()).unwrap();
        let info = |exe: Option<&str>, id: &str, kind: &str| {
            let mut d = plist::Dictionary::new();
            if let Some(e) = exe {
                d.insert("CFBundleExecutable".into(), e.into());
            }
            d.insert("CFBundleIdentifier".into(), id.into());
            d.insert("CFBundlePackageType".into(), kind.into());
            plist::Value::Dictionary(d)
        };
        info(Some("Demo"), "com.x.Demo", "APPL").to_file_xml(app.join("Info.plist")).unwrap();
        info(Some("T"), "com.x.Demo.T", "BNDL").to_file_xml(app.join("PlugIns/T.xctest/Info.plist")).unwrap();
        info(None, "com.apple.xcode.dsym.T", "dSYM").to_file_xml(app.join("PlugIns/T.xctest.dSYM/Contents/Info.plist")).unwrap();
        let work = d.join("work");
        let p = prepare(&app, &work).unwrap();
        assert!(p.converted && p.app.starts_with(&work), "{p:?}");
        assert!(p.app.join("_CodeSignature/CodeResources").is_file());
        assert!(p.app.join("PlugIns/T.xctest/_CodeSignature/CodeResources").is_file());
        assert_eq!(std::fs::read(p.app.join(dwarf)).unwrap(), dwarf_file());
        let beside: Vec<String> = std::fs::read_dir(&work).unwrap().flatten().map(|e| e.file_name().to_string_lossy().into_owned()).collect();
        assert!(!beside.iter().any(|n| n.contains(".dsyms-")), "{beside:?}");
        std::fs::remove_dir_all(&d).unwrap();
    }

    #[test]
    fn urls() {
        assert!(is_url("https://example.com/a.tar.gz") && is_url("HTTP://x/y") && !is_url("/srv/a.app") && !is_url("ftp://x"));
        assert_eq!(fetch("/srv/a.app").unwrap(), PathBuf::from("/srv/a.app"));
    }
}
