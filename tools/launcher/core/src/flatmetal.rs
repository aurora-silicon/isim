//! Metal API the simulator runtime lacks, bound from libsimshim and the Swift Metal overlay: at install
//! (crate::devapp::prepare) an app's imports of it are retargeted to flat-namespace lookup, or to the overlay.
//!
//! The iOS 27.3 simulator runtime's Metal.framework exports no MTL4* or MTLTensor* class (and a few other symbols the
//! SDK declares), so an iOS 26+ app that uses Metal 4 aborts at launch: dyld finds no `_OBJC_CLASS_$_MTL4...` in
//! Metal. libsimshim, which every simulator process loads first (DYLD_INSERT_LIBRARIES), defines them
//! (host/simshim/compat/simshim_mtl4_types.m, and the libswiftMetal overlay functions next to it). An import names the
//! library it binds from (its ordinal); this sets the ordinal of exactly those imports to
//! BIND_SPECIAL_DYLIB_FLAT_LOOKUP (-2), and dyld then looks the symbol up in every loaded image, in load order, and
//! finds libsimshim's (dyld-1378 Loader::resolveSymbol: no MH_TWOLEVEL or other condition on a flat import).
//!
//! An import is retargeted when it is from Metal or libswiftMetal and the libsimshim the phone loads exports its
//! symbol as Metal API (`is_metal_api`): read from that dylib's export trie at conversion time (`simshim_symbols`; the
//! tree's build for the app's platform, or X86SIM_SIMSHIM_DYLIB). libsimshim defines only what the runtime's Metal and
//! libswiftMetal lack. Strong and weak imports alike: a weak one behind an `@available` check would otherwise bind to
//! NULL. Chained fixups (every iOS 15+ build) are changed in place; binds in the older dyld-info opcodes are only
//! reported.
//!
//! Swift's Metal overlay is different: what the runtime's libswiftMetal lacks (the MTL4 / MTLTensor functions and a
//! few more) is libswiftMetal_x86sim.dylib (host/simshim/swiftmetal), which re-exports the runtime's. An image that
//! imports any of its exports from libswiftMetal gets that load command rewritten to it (`relink`: same cmdsize, plus
//! an LC_RPATH to the app's Frameworks/ in the header padding), and the dylib is copied into Frameworks/. Those
//! imports keep their ordinal and bind two-level, dyld-info ones too; the caller takes the overlay's exports out of
//! the set it retargets to flat lookup. Without the overlay, or with no header room for the rpath, they stay on flat
//! lookup to libsimshim's copies (the synchronous calls only).
//!
//! MetalFX is a whole framework the runtime lacks: an image that loads /System/Library/Frameworks/MetalFX.framework
//! gets that load command pointed at `@rpath/MetalFX.framework/MetalFX` the same way (`relink_metalfx`), and
//! host/metalfx's MetalFX.framework (built by host/metalfx/build.sh) is copied into Frameworks/.
use anyhow::{bail, Context, Result};
use std::collections::HashSet;
use std::path::PathBuf;

/// The libraries whose imports are retargeted (install names): Metal, libswiftMetal, and the overlay that replaces it
/// after `relink` (what it does not export, it does not bind)
pub const LIBRARIES: &[&str] = &["/System/Library/Frameworks/Metal.framework/Metal", SWIFT_METAL, OVERLAY_ID];

const MH_MAGIC_64: u32 = 0xfeed_facf;
const LC_REQ_DYLD: u32 = 0x8000_0000;
const LC_LOAD_DYLIB: u32 = 0xc;
const LC_LOAD_WEAK_DYLIB: u32 = 0x18 | LC_REQ_DYLD;
const LC_REEXPORT_DYLIB: u32 = 0x1f | LC_REQ_DYLD;
const LC_LAZY_LOAD_DYLIB: u32 = 0x20;
const LC_LOAD_UPWARD_DYLIB: u32 = 0x23 | LC_REQ_DYLD;
const LC_DYLD_INFO: u32 = 0x22;
const LC_DYLD_INFO_ONLY: u32 = 0x22 | LC_REQ_DYLD;
const LC_DYLD_CHAINED_FIXUPS: u32 = 0x34 | LC_REQ_DYLD;
const DYLD_CHAINED_IMPORT: u32 = 1;
const DYLD_CHAINED_IMPORT_ADDEND: u32 = 2;
const DYLD_CHAINED_IMPORT_ADDEND64: u32 = 3;
/// BIND_SPECIAL_DYLIB_FLAT_LOOKUP as the 8-bit and 16-bit lib_ordinal of a chained import
const FLAT8: u8 = 0xfe;
const FLAT16: u16 = 0xfffe;

const LC_DYLD_EXPORTS_TRIE: u32 = 0x33 | LC_REQ_DYLD;
const LC_ID_DYLIB: u32 = 0xd;
const LC_RPATH: u32 = 0x1c | LC_REQ_DYLD;
const LC_SEGMENT_64: u32 = 0x19;

/// The libsimshim phones of this platform (Mach-O platform number, device or simulator) load: X86SIM_SIMSHIM_DYLIB,
/// else the tree's build (host/simshim/arm64[-<os>]/compat/libsimshim.dylib, as mksimdevice inserts it)
pub fn simshim_path(platform: u32) -> PathBuf {
    if let Some(p) = std::env::var_os("X86SIM_SIMSHIM_DYLIB").filter(|p| !p.is_empty()) {
        return p.into();
    }
    let arch = match platform {
        3 | 8 => "arm64-tvos",
        4 | 9 => "arm64-watchos",
        11 | 12 => "arm64-xros",
        _ => "arm64",
    };
    crate::aot::repo_root().join("host/simshim").join(arch).join("compat/libsimshim.dylib")
}

/// The Metal API a libsimshim exports (`is_metal_api` of its export trie)
pub fn simshim_symbols(dylib: &std::path::Path) -> Result<HashSet<String>> {
    let b = std::fs::read(dylib).with_context(|| dylib.display().to_string())?;
    Ok(exports(&b).with_context(|| dylib.display().to_string())?.into_iter().filter(|s| is_metal_api(s)).collect())
}

/// The exported symbols of a thin 64-bit Mach-O (LC_DYLD_EXPORTS_TRIE, or LC_DYLD_INFO_ONLY's trie)
pub fn exports(b: &[u8]) -> Result<Vec<String>> {
    anyhow::ensure!(rd32(b, 0)? == MH_MAGIC_64, "not a 64-bit Mach-O");
    let (ncmds, mut off) = (rd32(b, 16)?, 32usize);
    for _ in 0..ncmds {
        let (cmd, cs) = (rd32(b, off)?, rd32(b, off + 4)? as usize);
        anyhow::ensure!(cs >= 8, "bad load command at {off:#x}");
        let trie = match cmd {
            LC_DYLD_EXPORTS_TRIE => Some((rd32(b, off + 8)?, rd32(b, off + 12)?)),
            LC_DYLD_INFO | LC_DYLD_INFO_ONLY if rd32(b, off + 44)? != 0 => Some((rd32(b, off + 40)?, rd32(b, off + 44)?)),
            _ => None,
        };
        if let Some((o, n)) = trie {
            let t = crate::macho::exports(&b[region(b, o, n)?]).context("damaged export trie")?;
            return Ok(t.into_iter().map(|e| e.0).collect());
        }
        off += cs;
    }
    Ok(vec![])
}

/// Whether an exported symbol of libsimshim is Metal API: an Objective-C class, metaclass or ivar named MTL*, a C
/// symbol MTL*, or a Swift symbol in Metal's namespace (the libswiftMetal overlay's)
pub fn is_metal_api(sym: &str) -> bool {
    ["_OBJC_CLASS_$_MTL", "_OBJC_METACLASS_$_MTL", "_OBJC_IVAR_$_MTL", "_MTL"].iter().any(|p| sym.starts_with(p))
        || (sym.starts_with("_$s") && sym.contains("5Metal"))
}

/// What retargeting found (or did) in one image
#[derive(Debug, Default, Clone, PartialEq, Eq)]
pub struct Flat {
    /// chained-fixup imports now (or to be) looked up flat, by symbol
    pub retargeted: Vec<String>,
    /// imports that would need it but are dyld-info binds: left as they are (they still fail to bind)
    pub legacy: Vec<String>,
}

impl Flat {
    pub fn is_empty(&self) -> bool {
        self.retargeted.is_empty() && self.legacy.is_empty()
    }
}

/// What `retarget` would do to a thin 64-bit image, without changing it
pub fn scan(img: &[u8], syms: &HashSet<String>) -> Result<Flat> {
    Ok(plan(img, LIBRARIES, syms)?.0)
}

/// Retargets the image's imports from Metal / libswiftMetal of `syms` (libsimshim's Metal API) to flat lookup (the
/// caller re-signs it)
pub fn retarget(img: &mut [u8], syms: &HashSet<String>) -> Result<Flat> {
    let (flat, edits) = plan(img, LIBRARIES, syms)?;
    for e in edits {
        match e {
            Edit::Byte(o) => img[o] = FLAT8,
            Edit::Half(o) => img[o..o + 2].copy_from_slice(&FLAT16.to_le_bytes()),
        }
    }
    Ok(flat)
}

enum Edit {
    /// the lib_ordinal byte of a DYLD_CHAINED_IMPORT(_ADDEND)
    Byte(usize),
    /// the lib_ordinal half of a DYLD_CHAINED_IMPORT_ADDEND64
    Half(usize),
}

/// The runtime's Swift Metal overlay
pub const SWIFT_METAL: &str = "/usr/lib/swift/libswiftMetal.dylib";
/// The part of it the runtime lacks (host/simshim/swiftmetal), in the app's Frameworks/ under this name
pub const OVERLAY_FILE: &str = "libswiftMetal_x86sim.dylib";
const OVERLAY_ID: &str = "@rpath/libswiftMetal_x86sim.dylib";

/// The Swift Metal overlay phones of this platform get: X86SIM_SWIFTMETAL_DYLIB, else the tree's build
/// (`build/mac-build-arm64-shims.sh swiftmetal`); iOS only
pub fn overlay_path(platform: u32) -> Option<PathBuf> {
    if let Some(p) = std::env::var_os("X86SIM_SWIFTMETAL_DYLIB").filter(|p| !p.is_empty()) {
        return Some(p.into());
    }
    matches!(platform, 2 | 7).then(|| crate::aot::repo_root().join("host/simshim/arm64/compat").join(OVERLAY_FILE))
}

/// libswiftMetal_x86sim.dylib as read from disk
pub struct Overlay {
    pub path: PathBuf,
    /// its exports: the Swift Metal API the runtime's libswiftMetal lacks
    pub symbols: HashSet<String>,
    /// LC_ID_DYLIB current and compatibility versions
    versions: (u32, u32),
}

/// Reads the overlay: its exports and its LC_ID_DYLIB, which must be OVERLAY_ID (the name relink writes)
pub fn overlay(path: &std::path::Path) -> Result<Overlay> {
    let (symbols, versions) = dylib_as(path, OVERLAY_ID)?;
    Ok(Overlay { path: path.into(), symbols, versions })
}

/// A dylib's exports (at least one) and LC_ID_DYLIB versions, its install name being `id`
fn dylib_as(path: &std::path::Path, id: &str) -> Result<(HashSet<String>, (u32, u32))> {
    let b = std::fs::read(path).with_context(|| path.display().to_string())?;
    let symbols: HashSet<String> = exports(&b).with_context(|| path.display().to_string())?.into_iter().collect();
    anyhow::ensure!(!symbols.is_empty(), "{}: exports nothing", path.display());
    let (ncmds, mut off) = (rd32(&b, 16)?, 32usize);
    for _ in 0..ncmds {
        let (cmd, cs) = (rd32(&b, off)?, rd32(&b, off + 4)? as usize);
        anyhow::ensure!(cs >= 8, "bad load command at {off:#x}");
        if cmd == LC_ID_DYLIB {
            let name = cstr(&b[..off + cs], off + rd32(&b, off + 8)? as usize)?;
            anyhow::ensure!(name == id, "{}: install name {name}, not {id}", path.display());
            return Ok((symbols, (rd32(&b, off + 16)?, rd32(&b, off + 20)?)));
        }
        off += cs;
    }
    bail!("{}: not a dylib (no LC_ID_DYLIB)", path.display())
}

/// MetalFX as apps load it (the SDKs' install name); the simulator runtime has no MetalFX
pub const METALFX: &str = "/System/Library/Frameworks/MetalFX.framework/MetalFX";
/// host/metalfx's framework, in the app's Frameworks/ under this name
pub const METALFX_DIR: &str = "MetalFX.framework";
const METALFX_ID: &str = "@rpath/MetalFX.framework/MetalFX";

/// The MetalFX.framework phones of this platform get: X86SIM_METALFX_FRAMEWORK, else the tree's build
/// (host/metalfx/build.sh: host/metalfx/arm64/MetalFX.framework); iOS only
pub fn metalfx_path(platform: u32) -> Option<PathBuf> {
    if let Some(p) = std::env::var_os("X86SIM_METALFX_FRAMEWORK").filter(|p| !p.is_empty()) {
        return Some(p.into());
    }
    matches!(platform, 2 | 7).then(|| crate::aot::repo_root().join("host/metalfx/arm64").join(METALFX_DIR))
}

/// host/metalfx's MetalFX.framework as read from disk
pub struct MetalFx {
    /// the .framework directory
    pub dir: PathBuf,
    /// LC_ID_DYLIB current and compatibility versions
    versions: (u32, u32),
}

/// Reads the framework: its binary's LC_ID_DYLIB must be METALFX_ID (the name relink_metalfx writes), and it must have
/// an Info.plist (rcodesign signs it as a bundle)
pub fn metalfx(dir: &std::path::Path) -> Result<MetalFx> {
    anyhow::ensure!(dir.join("Info.plist").is_file(), "{}: no Info.plist", dir.display());
    let (_, versions) = dylib_as(&dir.join("MetalFX"), METALFX_ID)?;
    Ok(MetalFx { dir: dir.into(), versions })
}

/// Whether the image has a load command (of any kind) of the dylib `lib`
pub fn loads(img: &[u8], lib: &str) -> Result<bool> {
    anyhow::ensure!(rd32(img, 0)? == MH_MAGIC_64, "not a 64-bit Mach-O");
    let (ncmds, sizeofcmds) = (rd32(img, 16)?, rd32(img, 20)? as usize);
    let end = 32usize.checked_add(sizeofcmds).filter(|e| *e <= img.len()).context("truncated load commands")?;
    let mut off = 32usize;
    for _ in 0..ncmds {
        anyhow::ensure!(off + 8 <= end, "load commands run past sizeofcmds");
        let (cmd, cs) = (rd32(img, off)?, rd32(img, off + 4)? as usize);
        anyhow::ensure!(cs >= 8 && off + cs <= end, "bad load command at {off:#x}");
        if matches!(cmd, LC_LOAD_DYLIB | LC_LOAD_WEAK_DYLIB | LC_REEXPORT_DYLIB | LC_LAZY_LOAD_DYLIB | LC_LOAD_UPWARD_DYLIB) {
            let name = rd32(img, off + 8)? as usize;
            anyhow::ensure!(name < cs, "dylib load command at {off:#x}: name outside it");
            if cstr(&img[..off + cs], off + name)? == lib {
                return Ok(true);
            }
        }
        off += cs;
    }
    Ok(false)
}

/// The image's imports from the runtime's libswiftMetal that the overlay provides (chained or dyld-info: relink serves
/// both)
pub fn overlay_imports(img: &[u8], ov: &Overlay) -> Result<Vec<String>> {
    let f = plan(img, &[SWIFT_METAL], &ov.symbols)?.0;
    Ok(f.retargeted.into_iter().chain(f.legacy).collect())
}

/// What relink (or relink_metalfx) did
#[derive(Debug, PartialEq, Eq)]
pub enum Relink {
    /// the load command names the replacement; `rpath_added`: an LC_RPATH to the app's Frameworks/ was added
    Done { rpath_added: bool },
    /// no room for the LC_RPATH in the header padding: nothing changed
    NoRoom,
}

/// Points the image's load command of the runtime's libswiftMetal at the overlay (OVERLAY_ID, same cmdsize, zero
/// padded, the overlay's versions), so its imports bind two-level through the same ordinal and the rest of
/// libswiftMetal through the overlay's re-export. `rpath` (`@loader_path/<to the app's Frameworks>`) is added as an
/// LC_RPATH in the header padding unless the image has it or one of `also` already. The caller re-signs.
pub fn relink(img: &mut [u8], ov: &Overlay, rpath: &str, also: &[&str]) -> Result<Relink> {
    relink_to(img, SWIFT_METAL, OVERLAY_ID, ov.versions, rpath, also)
}

/// Points the image's load command of MetalFX (METALFX) at host/metalfx's framework in the app's Frameworks/
/// (METALFX_ID, same cmdsize), with an rpath to it, as `relink` does for the Swift overlay. The caller re-signs.
pub fn relink_metalfx(img: &mut [u8], fx: &MetalFx, rpath: &str, also: &[&str]) -> Result<Relink> {
    relink_to(img, METALFX, METALFX_ID, fx.versions, rpath, also)
}

/// Rewrites the load commands of `from` to `to` (shorter, so the same cmdsize; zero padded) with `versions`, and adds
/// the LC_RPATH `rpath` in the header padding unless the image has it or one of `also`; nothing when it has no room
fn relink_to(img: &mut [u8], from: &str, to: &str, versions: (u32, u32), rpath: &str, also: &[&str]) -> Result<Relink> {
    anyhow::ensure!(rd32(img, 0)? == MH_MAGIC_64, "not a 64-bit Mach-O");
    let (ncmds, sizeofcmds) = (rd32(img, 16)?, rd32(img, 20)? as usize);
    let end = 32usize.checked_add(sizeofcmds).filter(|e| *e <= img.len()).context("truncated load commands")?;
    let (mut off, mut dylibs, mut have, mut first) = (32usize, vec![], false, img.len());
    for _ in 0..ncmds {
        anyhow::ensure!(off + 8 <= end, "load commands run past sizeofcmds");
        let (cmd, cs) = (rd32(img, off)?, rd32(img, off + 4)? as usize);
        anyhow::ensure!(cs >= 8 && off + cs <= end, "bad load command at {off:#x}");
        match cmd {
            LC_LOAD_DYLIB | LC_LOAD_WEAK_DYLIB | LC_REEXPORT_DYLIB | LC_LAZY_LOAD_DYLIB | LC_LOAD_UPWARD_DYLIB => {
                let name = rd32(img, off + 8)? as usize;
                anyhow::ensure!(name < cs, "dylib load command at {off:#x}: name outside it");
                if cstr(&img[..off + cs], off + name)? == from {
                    anyhow::ensure!(name + to.len() < cs, "{from} load command at {off:#x}: too short for {to}");
                    dylibs.push((off, name, cs));
                }
            }
            LC_RPATH => {
                let p = cstr(&img[..off + cs], off + rd32(img, off + 8)? as usize)?;
                have |= p == rpath || also.contains(&p);
            }
            LC_SEGMENT_64 => {
                // the header padding ends at the first section with file contents
                for i in 0..rd32(img, off + 64)? as usize {
                    let s = off + 72 + i * 80;
                    let (o, flags) = (rd32(img, s + 48)? as usize, rd32(img, s + 64)?);
                    if o != 0 && !matches!(flags & 0xff, 0x1 | 0xc | 0x12) {
                        first = first.min(o);
                    }
                }
            }
            _ => {}
        }
        off += cs;
    }
    if dylibs.is_empty() {
        return Ok(Relink::Done { rpath_added: false });
    }
    let rp = (12 + rpath.len() + 1 + 7) & !7;
    if !have && (end + rp > first || img[end..end + rp].iter().any(|&c| c != 0)) {
        return Ok(Relink::NoRoom);
    }
    for (off, name, cs) in dylibs {
        img[off + name..off + cs].fill(0);
        img[off + name..off + name + to.len()].copy_from_slice(to.as_bytes());
        img[off + 16..off + 20].copy_from_slice(&versions.0.to_le_bytes());
        img[off + 20..off + 24].copy_from_slice(&versions.1.to_le_bytes());
    }
    if !have {
        img[end..end + 4].copy_from_slice(&LC_RPATH.to_le_bytes());
        img[end + 4..end + 8].copy_from_slice(&(rp as u32).to_le_bytes());
        img[end + 8..end + 12].copy_from_slice(&12u32.to_le_bytes());
        img[end + 12..end + 12 + rpath.len()].copy_from_slice(rpath.as_bytes());
        img[16..20].copy_from_slice(&(ncmds + 1).to_le_bytes());
        img[20..24].copy_from_slice(&((sizeofcmds + rp) as u32).to_le_bytes());
    }
    Ok(Relink::Done { rpath_added: !have })
}

/// The rpath from a binary at `rel` (bundle-relative) to the app's Frameworks/
pub fn frameworks_rpath(rel: &str) -> String {
    let ups = std::path::Path::new(rel).parent().map(|p| p.components().count()).unwrap_or(0);
    format!("@loader_path/{}Frameworks", "../".repeat(ups))
}

fn rd32(b: &[u8], o: usize) -> Result<u32> {
    Ok(u32::from_le_bytes(o.checked_add(4).and_then(|e| b.get(o..e)).with_context(|| format!("read at {o:#x} past the end"))?.try_into().unwrap()))
}
fn rd64(b: &[u8], o: usize) -> Result<u64> {
    Ok(u64::from_le_bytes(o.checked_add(8).and_then(|e| b.get(o..e)).with_context(|| format!("read at {o:#x} past the end"))?.try_into().unwrap()))
}
fn cstr(b: &[u8], o: usize) -> Result<&str> {
    let s = b.get(o..).with_context(|| format!("string at {o:#x} past the end"))?;
    let n = s.iter().position(|&c| c == 0).context("unterminated string")?;
    std::str::from_utf8(&s[..n]).context("symbol name not UTF-8")
}
/// a slice of `size` bytes at `off`, inside `b`
fn region(b: &[u8], off: u32, size: u32) -> Result<std::ops::Range<usize>> {
    let (o, n) = (off as usize, size as usize);
    let e = o.checked_add(n).filter(|e| *e <= b.len()).with_context(|| format!("{n:#x} bytes at {o:#x} run past the end"))?;
    Ok(o..e)
}

/// The imports from `libs` (install names) of `syms`: chained ones (with the edit that makes each flat) and dyld-info
/// ones
fn plan(img: &[u8], libs: &[&str], syms: &HashSet<String>) -> Result<(Flat, Vec<Edit>)> {
    anyhow::ensure!(rd32(img, 0)? == MH_MAGIC_64, "not a 64-bit Mach-O");
    let (ncmds, sizeofcmds) = (rd32(img, 16)? as usize, rd32(img, 20)? as usize);
    let end = 32usize.checked_add(sizeofcmds).filter(|e| *e <= img.len()).context("truncated load commands")?;
    // the ordinals (1-based, in load command order) of the Metal libraries
    let (mut ordinal, mut metal) = (0u32, HashSet::new());
    let (mut chained, mut info) = (None, None);
    let mut off = 32;
    for _ in 0..ncmds {
        anyhow::ensure!(off + 8 <= end, "load commands run past sizeofcmds");
        let (cmd, cs) = (rd32(img, off)?, rd32(img, off + 4)? as usize);
        anyhow::ensure!(cs >= 8 && off + cs <= end, "bad load command at {off:#x}");
        match cmd {
            LC_LOAD_DYLIB | LC_LOAD_WEAK_DYLIB | LC_REEXPORT_DYLIB | LC_LAZY_LOAD_DYLIB | LC_LOAD_UPWARD_DYLIB => {
                ordinal += 1;
                let name = rd32(img, off + 8)? as usize;
                anyhow::ensure!(name < cs, "dylib load command at {off:#x}: name outside it");
                let s = &img[off + name..off + cs];
                let s = &s[..s.iter().position(|&c| c == 0).unwrap_or(s.len())];
                if libs.iter().any(|l| l.as_bytes() == s) {
                    metal.insert(ordinal);
                }
            }
            LC_DYLD_CHAINED_FIXUPS => chained = Some(region(img, rd32(img, off + 8)?, rd32(img, off + 12)?)?),
            LC_DYLD_INFO | LC_DYLD_INFO_ONLY => {
                anyhow::ensure!(cs >= 48, "LC_DYLD_INFO at {off:#x} too short");
                // bind and lazy bind (weak binds name no library)
                info = Some([region(img, rd32(img, off + 16)?, rd32(img, off + 20)?)?, region(img, rd32(img, off + 32)?, rd32(img, off + 36)?)?]);
            }
            _ => {}
        }
        off += cs;
    }
    let (mut flat, mut edits) = (Flat::default(), vec![]);
    if metal.is_empty() {
        return Ok((flat, edits));
    }
    if let Some(r) = chained {
        let (base, d) = (r.start, &img[r]);
        let (imports, symbols, count, format, compressed) = (rd32(d, 8)? as usize, rd32(d, 12)? as usize, rd32(d, 16)? as usize, rd32(d, 20)?, rd32(d, 24)?);
        anyhow::ensure!(compressed == 0, "chained fixups: compressed symbol names (symbols_format {compressed})");
        for i in 0..count {
            let (at, lib, name) = match format {
                DYLD_CHAINED_IMPORT | DYLD_CHAINED_IMPORT_ADDEND => {
                    let at = imports + i * if format == DYLD_CHAINED_IMPORT { 4 } else { 8 };
                    let raw = rd32(d, at)?;
                    let lib = (raw & 0xff) as u8;
                    // > 0xf0: a special ordinal (negative)
                    (at, if lib > 0xf0 { None } else { Some(lib as u32) }, (raw >> 9) as usize)
                }
                DYLD_CHAINED_IMPORT_ADDEND64 => {
                    let at = imports + i * 16;
                    let raw = rd64(d, at)?;
                    let lib = (raw & 0xffff) as u16;
                    (at, if lib > 0xfff0 { None } else { Some(lib as u32) }, (raw >> 32) as usize)
                }
                f => bail!("chained fixups: unknown imports_format {f}"),
            };
            if !lib.is_some_and(|l| metal.contains(&l)) {
                continue;
            }
            let name = cstr(d, symbols.checked_add(name).context("symbol offset overflows")?)?;
            if syms.contains(name) {
                flat.retargeted.push(name.to_string());
                edits.push(if format == DYLD_CHAINED_IMPORT_ADDEND64 { Edit::Half(base + at) } else { Edit::Byte(base + at) });
            }
        }
    }
    if let Some(streams) = info {
        let mut seen = HashSet::new();
        for r in streams {
            for name in binds_from(&img[r], &metal)? {
                if syms.contains(&name) && seen.insert(name.clone()) {
                    flat.legacy.push(name);
                }
            }
        }
    }
    Ok((flat, edits))
}

fn uleb(b: &[u8], p: &mut usize) -> Result<u64> {
    let (mut v, mut s) = (0u64, 0);
    loop {
        let c = *b.get(*p).context("bind opcodes: truncated")?;
        *p += 1;
        if s < 64 {
            v |= ((c & 0x7f) as u64) << s;
        }
        s += 7;
        if c & 0x80 == 0 {
            return Ok(v);
        }
    }
}

/// The symbols a dyld-info bind (or lazy bind) opcode stream binds from one of `libs` (ordinals)
fn binds_from(b: &[u8], libs: &HashSet<u32>) -> Result<Vec<String>> {
    let (mut out, mut p, mut ord, mut sym) = (vec![], 0, 0i64, String::new());
    while p < b.len() {
        let (op, imm) = (b[p] & 0xf0, b[p] & 0x0f);
        p += 1;
        let mut bind = false;
        match op {
            0x00 => {} // DONE (the lazy stream has one after each entry)
            0x10 => ord = imm as i64,
            0x20 => ord = uleb(b, &mut p)? as i64,
            0x30 => ord = if imm == 0 { 0 } else { (0xf0 | imm) as i8 as i64 },
            0x40 => {
                let n = b[p..].iter().position(|&c| c == 0).context("bind opcodes: unterminated symbol")?;
                sym = String::from_utf8_lossy(&b[p..p + n]).into_owned();
                p += n + 1;
            }
            0x50 | 0xb0 => bind = op == 0xb0,
            0x60 | 0x70 | 0x80 => {
                uleb(b, &mut p)?; // SET_ADDEND_SLEB reads as a ULEB of the same length
            }
            0x90 => bind = true,
            0xa0 => {
                uleb(b, &mut p)?;
                bind = true;
            }
            0xc0 => {
                uleb(b, &mut p)?;
                uleb(b, &mut p)?;
                bind = true;
            }
            0xd0 => {
                if imm == 0 {
                    uleb(b, &mut p)?;
                }
            }
            _ => bail!("bind opcodes: unknown opcode {:#x}", b[p - 1]),
        }
        if bind && ord > 0 && libs.contains(&(ord as u32)) && !sym.is_empty() {
            out.push(sym.clone());
        }
    }
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn words(w: &[u32]) -> Vec<u8> {
        w.iter().flat_map(|v| v.to_le_bytes()).collect()
    }
    fn dylib_cmd(cmd: u32, name: &str) -> Vec<u8> {
        let mut c = words(&[cmd, 0, 24, 2, 0x10000, 0x10000]);
        c.extend(name.as_bytes());
        c.push(0);
        c.resize((c.len() + 7) & !7, 0);
        let n = c.len() as u32;
        c[4..8].copy_from_slice(&n.to_le_bytes());
        c
    }
    /// A thin image: Foundation (1), Metal (2), weak libswiftMetal (3), and a chained-fixups blob of `imports`
    /// (lib ordinal, weak, name) in `format`, or dyld-info binds of them when `format` is 0
    fn image(format: u32, imports: &[(u32, bool, &str)]) -> Vec<u8> {
        image_with(format, imports, 0, false)
    }
    /// `image` with `pad` zero bytes of header padding, and (`text`) a __TEXT segment whose one section starts right
    /// after it
    fn image_with(format: u32, imports: &[(u32, bool, &str)], pad: usize, text: bool) -> Vec<u8> {
        let mut cmds = vec![
            dylib_cmd(LC_LOAD_DYLIB, "/System/Library/Frameworks/Foundation.framework/Foundation"),
            dylib_cmd(LC_LOAD_DYLIB, LIBRARIES[0]),
            dylib_cmd(LC_LOAD_WEAK_DYLIB, LIBRARIES[1]),
        ];
        let link_cmd_size = if format == 0 { 48 } else { 16 };
        let text_size = if text { 72 + 80 } else { 0 };
        let sizeofcmds: usize = cmds.iter().map(|c| c.len()).sum::<usize>() + link_cmd_size + text_size;
        let data_off = (32 + sizeofcmds + pad + 15) & !15;
        if text {
            let mut seg = words(&[LC_SEGMENT_64, 152]);
            seg.extend(b"__TEXT\0\0\0\0\0\0\0\0\0\0");
            seg.extend(words(&[0, 0, 0, 0, 0, 0, 0, 0, 5, 5, 1, 0]));
            seg.extend(b"__text\0\0\0\0\0\0\0\0\0\0__TEXT\0\0\0\0\0\0\0\0\0\0");
            seg.extend(words(&[0, 0, 0, 0, data_off as u32, 2, 0, 0, 0x8000_0400, 0, 0, 0]));
            assert_eq!(seg.len(), 152);
            cmds.push(seg);
        }
        let mut data = vec![];
        if format == 0 {
            for (lib, weak, name) in imports {
                data.push(0x10 | *lib as u8);
                data.push(0x40 | if *weak { 1 } else { 0 });
                data.extend(name.as_bytes());
                data.push(0);
                data.extend([0x51, 0x72, 0x00, 0x90]);
            }
            data.push(0);
            cmds.push(words(&[LC_DYLD_INFO_ONLY, 48, 0, 0, data_off as u32, data.len() as u32, 0, 0, 0, 0, 0, 0]));
        } else {
            let mut pool = vec![0u8];
            let mut table = vec![];
            for (lib, weak, name) in imports {
                let at = pool.len() as u64;
                pool.extend(name.as_bytes());
                pool.push(0);
                match format {
                    DYLD_CHAINED_IMPORT => table.extend(words(&[lib | (*weak as u32) << 8 | (at as u32) << 9])),
                    DYLD_CHAINED_IMPORT_ADDEND => table.extend(words(&[lib | (*weak as u32) << 8 | (at as u32) << 9, 0])),
                    _ => {
                        table.extend((*lib as u64 | (*weak as u64) << 16 | at << 32).to_le_bytes());
                        table.extend(0u64.to_le_bytes());
                    }
                }
            }
            let (imports_at, symbols_at) = (28u32 + 4, 32 + table.len() as u32);
            data = words(&[0, 28, imports_at, symbols_at, imports.len() as u32, format, 0, 0]);
            data.extend(table);
            data.extend(pool);
            cmds.push(words(&[LC_DYLD_CHAINED_FIXUPS, 16, data_off as u32, data.len() as u32]));
        }
        let mut b = words(&[MH_MAGIC_64, 0x0100_000c, 0, 6, cmds.len() as u32, sizeofcmds as u32, 0x85, 0]);
        cmds.iter().for_each(|c| b.extend(c));
        b.resize(data_off, 0);
        b.extend(data);
        b
    }

    const SAMPLE: &[(u32, bool, &str)] = &[
        (1, false, "_OBJC_CLASS_$_NSObject"),
        (2, false, "_OBJC_CLASS_$_MTL4RenderPassDescriptor"),
        (2, false, "_OBJC_CLASS_$_MTLRenderPassDescriptor"),
        (2, true, "_OBJC_METACLASS_$_MTL4CommitOptions"),
        (3, false, "_MTL4CommandQueueErrorDomain"),
        // libsimshim's symbol, imported from another library: left alone
        (1, false, "_OBJC_CLASS_$_MTLTensorDescriptor"),
    ];
    fn simshim_symbols_of(names: &[&str]) -> HashSet<String> {
        names.iter().filter(|s| is_metal_api(s)).map(|s| s.to_string()).collect()
    }
    fn syms() -> HashSet<String> {
        simshim_symbols_of(&["_OBJC_CLASS_$_MTL4RenderPassDescriptor", "_OBJC_METACLASS_$_MTL4CommitOptions", "_MTL4CommandQueueErrorDomain", "_OBJC_CLASS_$_MTLTensorDescriptor"])
    }
    const WANT: &[&str] = &["_OBJC_CLASS_$_MTL4RenderPassDescriptor", "_OBJC_METACLASS_$_MTL4CommitOptions", "_MTL4CommandQueueErrorDomain"];

    fn ordinals(b: &[u8], format: u32) -> Vec<u32> {
        let off = (32..b.len() - 4).step_by(8).find(|&o| rd32(b, o).unwrap() == LC_DYLD_CHAINED_FIXUPS).unwrap();
        let d = &b[region(b, rd32(b, off + 8).unwrap(), rd32(b, off + 12).unwrap()).unwrap()];
        let (at, count) = (rd32(d, 8).unwrap() as usize, rd32(d, 16).unwrap() as usize);
        (0..count)
            .map(|i| match format {
                DYLD_CHAINED_IMPORT => rd32(d, at + i * 4).unwrap() & 0xff,
                DYLD_CHAINED_IMPORT_ADDEND => rd32(d, at + i * 8).unwrap() & 0xff,
                _ => (rd64(d, at + i * 16).unwrap() & 0xffff) as u32,
            })
            .collect()
    }

    #[test]
    fn chained_imports_of_metal_become_flat() {
        for format in [DYLD_CHAINED_IMPORT, DYLD_CHAINED_IMPORT_ADDEND, DYLD_CHAINED_IMPORT_ADDEND64] {
            let orig = image(format, SAMPLE);
            let mut b = orig.clone();
            assert_eq!(scan(&b, &syms()).unwrap().retargeted, WANT, "format {format}");
            let f = retarget(&mut b, &syms()).unwrap();
            assert_eq!(f.retargeted, WANT);
            assert!(f.legacy.is_empty());
            let flat = if format == DYLD_CHAINED_IMPORT_ADDEND64 { 0xfffe } else { 0xfe };
            assert_eq!(ordinals(&b, format), [1, flat, 2, flat, flat, 1], "format {format}");
            // nothing else changed: only the ordinal bytes differ
            let diff = orig.iter().zip(&b).filter(|(x, y)| x != y).count();
            assert_eq!(diff, if format == DYLD_CHAINED_IMPORT_ADDEND64 { 6 } else { 3 });
            // and again: already flat, nothing to do
            assert!(retarget(&mut b, &syms()).unwrap().is_empty());
        }
    }

    #[test]
    fn an_image_without_metal_is_left_alone() {
        let mut b = image(DYLD_CHAINED_IMPORT, &[(1, false, "_OBJC_CLASS_$_MTL4RenderPassDescriptor")]);
        // the same name from Foundation only (ordinal 1): no Metal import
        let orig = b.clone();
        assert!(retarget(&mut b, &syms()).unwrap().is_empty());
        assert_eq!(b, orig);
    }

    #[test]
    fn dyld_info_binds_are_reported_not_changed() {
        let orig = image(0, SAMPLE);
        let mut b = orig.clone();
        let f = retarget(&mut b, &syms()).unwrap();
        assert!(f.retargeted.is_empty());
        assert_eq!(f.legacy, WANT);
        assert_eq!(b, orig);
    }

    fn uleb2(v: usize) -> [u8; 2] {
        assert!(v < 1 << 14);
        [0x80 | (v & 0x7f) as u8, (v >> 7) as u8]
    }
    /// A thin dylib exporting `names` (an export trie whose root has an edge per name, LC_DYLD_EXPORTS_TRIE)
    fn dylib(names: &[&str]) -> Vec<u8> {
        dylib_with(names, None)
    }
    /// `dylib`, with an LC_ID_DYLIB of `id` (versions 0.0.0 and 1.0.0)
    fn dylib_with(names: &[&str], id: Option<&str>) -> Vec<u8> {
        let root_len = 2 + names.iter().map(|n| n.len() + 1 + 2).sum::<usize>();
        let mut trie = vec![0u8, names.len() as u8];
        for (i, n) in names.iter().enumerate() {
            trie.extend(n.as_bytes());
            trie.push(0);
            trie.extend(uleb2(root_len + i * 4));
        }
        for _ in names {
            trie.extend([2, 0, 0x10, 0]); // terminal: flags 0, address 0x10; no children
        }
        let mut cmds = id.map(|n| dylib_cmd(LC_ID_DYLIB, n)).unwrap_or_default();
        if !cmds.is_empty() {
            cmds[16..24].copy_from_slice(&words(&[0, 0x10000]));
        }
        let at = (32 + cmds.len() + 16 + 15) & !15;
        cmds.extend(words(&[LC_DYLD_EXPORTS_TRIE, 16, at as u32, trie.len() as u32]));
        let mut b = words(&[MH_MAGIC_64, 0x0100_000c, 0, 6, 1 + id.is_some() as u32, cmds.len() as u32, 0x85, 0]);
        b.extend(cmds);
        b.resize(at, 0);
        b.extend(trie);
        b
    }

    #[test]
    fn metal_api_is_read_from_the_simshim_it_installs() {
        let names = ["_OBJC_CLASS_$_MTL4RenderPassDescriptor", "_OBJC_METACLASS_$_MTL4CommitOptions", "_MTL4CommandQueueErrorDomain",
            "_$sSo16MTL4CommandQueueP5MetalE6commit_7optionsySaySo0aB6Buffer_pG_So0A13CommitOptionsCSgtF", "_shim_nfc_load", "_OBJC_CLASS_$_SimShimThing"];
        let b = dylib(&names);
        let mut all = exports(&b).unwrap();
        all.sort();
        let mut sorted = names.map(String::from).to_vec();
        sorted.sort();
        assert_eq!(all, sorted);
        let d = std::env::temp_dir().join(format!("x86sim-flatmetal-{}.dylib", std::process::id()));
        std::fs::write(&d, &b).unwrap();
        let mut got: Vec<String> = simshim_symbols(&d).unwrap().into_iter().collect();
        std::fs::remove_file(&d).unwrap();
        got.sort();
        let mut want: Vec<String> = names[..4].iter().map(|s| s.to_string()).collect();
        want.sort();
        assert_eq!(got, want);
        // retargeting with them
        let mut img = image(DYLD_CHAINED_IMPORT, SAMPLE);
        let f = retarget(&mut img, &simshim_symbols_of(&names)).unwrap();
        assert_eq!(f.retargeted, ["_OBJC_CLASS_$_MTL4RenderPassDescriptor", "_OBJC_METACLASS_$_MTL4CommitOptions", "_MTL4CommandQueueErrorDomain"]);
        // the tree's build for each platform, unless overridden
        assert!(simshim_path(7).ends_with("host/simshim/arm64/compat/libsimshim.dylib") || std::env::var_os("X86SIM_SIMSHIM_DYLIB").is_some());
    }

    /// X86SIM_FLATMETAL_FIXTURE=<a thin Mach-O>: prints what retargeting would do to it against the libsimshim
    /// simshim_path names (an app binary is never committed)
    #[test]
    fn fixture_from_env() {
        let Ok(p) = std::env::var("X86SIM_FLATMETAL_FIXTURE") else { return };
        let b = std::fs::read(&p).unwrap();
        let f = scan(&b, &simshim_symbols(&simshim_path(7)).unwrap()).unwrap();
        eprintln!("{p}: {} retargeted, {} legacy:\n{}", f.retargeted.len(), f.legacy.len(), f.retargeted.join("\n"));
        assert!(!f.retargeted.is_empty());
        // and with the Swift overlay (X86SIM_SWIFTMETAL_DYLIB or the tree's build), when there is one
        let Some(ov) = overlay_path(7).and_then(|o| overlay(&o).ok()) else { return };
        let imports = overlay_imports(&b, &ov).unwrap();
        let api: HashSet<String> = simshim_symbols(&simshim_path(7)).unwrap().difference(&ov.symbols).cloned().collect();
        let mut img = b.clone();
        let r = relink(&mut img, &ov, "@loader_path/Frameworks", &["@executable_path/Frameworks"]).unwrap();
        let f = retarget(&mut img, &api).unwrap();
        eprintln!("{}: {} overlay import(s) {r:?}, then {} flat:\n{}", ov.path.display(), imports.len(), f.retargeted.len(), imports.join("\n"));
    }

    const COMMIT: &str = "_$sSo16MTL4CommandQueueP5MetalE6commit_7optionsySaySo0aB6Buffer_pG_So0A13CommitOptionsCSgtF";
    fn ov() -> Overlay {
        Overlay { path: "ov".into(), symbols: [COMMIT.to_string(), "_$s5Metal10MTL4Thing".into()].into(), versions: (0, 0x10000) }
    }
    /// the name and versions of each dylib load command, and the LC_RPATHs
    fn deps(b: &[u8]) -> (Vec<(String, u32, u32)>, Vec<String>) {
        let (mut off, mut d, mut r) = (32, vec![], vec![]);
        for _ in 0..rd32(b, 16).unwrap() {
            let (cmd, cs) = (rd32(b, off).unwrap(), rd32(b, off + 4).unwrap() as usize);
            let s = cstr(b, off + rd32(b, off + 8).unwrap() as usize).unwrap_or("").to_string();
            match cmd {
                LC_LOAD_DYLIB | LC_LOAD_WEAK_DYLIB => d.push((s, rd32(b, off + 16).unwrap(), rd32(b, off + 20).unwrap())),
                LC_RPATH => r.push(s),
                _ => {}
            }
            off += cs;
        }
        (d, r)
    }

    #[test]
    fn swift_overlay_imports_are_relinked_not_flat() {
        let mut imports = SAMPLE.to_vec();
        imports.push((3, false, COMMIT));
        imports.push((3, false, "_$s5Metal13MTLOldThingVN")); // the runtime's own: stays as is
        for format in [0, DYLD_CHAINED_IMPORT, DYLD_CHAINED_IMPORT_ADDEND, DYLD_CHAINED_IMPORT_ADDEND64] {
            let orig = image_with(format, &imports, 64, true);
            let mut b = orig.clone();
            assert_eq!(overlay_imports(&b, &ov()).unwrap(), [COMMIT], "format {format}");
            assert_eq!(relink(&mut b, &ov(), "@loader_path/Frameworks", &[]).unwrap(), Relink::Done { rpath_added: true });
            let (d, r) = deps(&b);
            assert_eq!(d[2], (OVERLAY_ID.to_string(), 0, 0x10000), "format {format}");
            assert_eq!(d[..2], deps(&orig).0[..2]);
            assert_eq!(r, ["@loader_path/Frameworks"]);
            assert_eq!(b.len(), orig.len());
            // libsimshim's Metal API without the overlay's: the classes go flat, the Swift imports keep ordinal 3
            let mut api = syms();
            api.insert(COMMIT.into());
            let api: HashSet<String> = api.difference(&ov().symbols).cloned().collect();
            let f = retarget(&mut b, &api).unwrap();
            if format != 0 {
                assert_eq!(f.retargeted, WANT);
                let flat = if format == DYLD_CHAINED_IMPORT_ADDEND64 { 0xfffe } else { 0xfe };
                assert_eq!(ordinals(&b, format), [1, flat, 2, flat, flat, 1, 3, 3]);
            }
            // again: nothing left to do
            let before = b.clone();
            assert_eq!(relink(&mut b, &ov(), "@loader_path/Frameworks", &[]).unwrap(), Relink::Done { rpath_added: false });
            assert_eq!(b, before);
        }
    }

    #[test]
    fn relink_keeps_an_rpath_the_image_has_and_refuses_without_room() {
        let imports = [(3, false, COMMIT)];
        // no header padding: nothing changes
        let orig = image_with(DYLD_CHAINED_IMPORT, &imports, 0, true);
        let mut b = orig.clone();
        assert_eq!(relink(&mut b, &ov(), "@loader_path/Frameworks", &[]).unwrap(), Relink::NoRoom);
        assert_eq!(b, orig);
        // an rpath the image has (or an equivalent the caller names) is not added again
        let mut b = image_with(DYLD_CHAINED_IMPORT, &imports, 64, true);
        relink(&mut b, &ov(), "@loader_path/Frameworks", &[]).unwrap();
        let at = b.windows(OVERLAY_ID.len()).position(|w| w == OVERLAY_ID.as_bytes()).unwrap();
        b[at..at + OVERLAY_ID.len() + 1].fill(0);
        b[at..at + SWIFT_METAL.len()].copy_from_slice(SWIFT_METAL.as_bytes());
        assert_eq!(relink(&mut b, &ov(), "@executable_path/Frameworks", &["@loader_path/Frameworks"]).unwrap(), Relink::Done { rpath_added: false });
        assert_eq!(deps(&b).1, ["@loader_path/Frameworks"]);
        assert_eq!(deps(&b).0[2].0, OVERLAY_ID);
        assert_eq!(frameworks_rpath("metal4"), "@loader_path/Frameworks");
        assert_eq!(frameworks_rpath("PlugIns/W.appex/W"), "@loader_path/../../Frameworks");
        assert_eq!(frameworks_rpath("Frameworks/A.framework/A"), "@loader_path/../../Frameworks");
    }

    /// `image_with` (chained imports) whose first dylib, Foundation's, is MetalFX
    fn metalfx_image(pad: usize) -> Vec<u8> {
        let mut b = image_with(DYLD_CHAINED_IMPORT, &[(1, false, "_OBJC_CLASS_$_MTLFXSpatialScalerDescriptor"), (3, false, COMMIT)], pad, true);
        let f = "/System/Library/Frameworks/Foundation.framework/Foundation";
        let at = b.windows(f.len()).position(|w| w == f.as_bytes()).unwrap();
        b[at..at + f.len()].fill(0);
        b[at..at + METALFX.len()].copy_from_slice(METALFX.as_bytes());
        b
    }

    #[test]
    fn metalfx_loads_are_relinked_to_the_apps_copy() {
        let fx = MetalFx { dir: "fx".into(), versions: (0x20000, 0x10000) };
        let orig = metalfx_image(64);
        assert!(loads(&orig, METALFX).unwrap() && loads(&orig, SWIFT_METAL).unwrap() && !loads(&orig, METALFX_ID).unwrap());
        assert!(!loads(&image(DYLD_CHAINED_IMPORT, SAMPLE), METALFX).unwrap());
        let mut b = orig.clone();
        assert_eq!(relink_metalfx(&mut b, &fx, "@loader_path/Frameworks", &[]).unwrap(), Relink::Done { rpath_added: true });
        let (d, r) = deps(&b);
        assert_eq!(d[0], (METALFX_ID.to_string(), 0x20000, 0x10000));
        assert_eq!(d[1..], deps(&orig).0[1..]);
        assert_eq!(r, ["@loader_path/Frameworks"]);
        assert!(!loads(&b, METALFX).unwrap() && loads(&b, METALFX_ID).unwrap());
        assert_eq!(b.len(), orig.len());
        // the imports keep their ordinals: 1 is now the app's MetalFX
        assert_eq!(ordinals(&b, DYLD_CHAINED_IMPORT), ordinals(&orig, DYLD_CHAINED_IMPORT));
        // the Swift overlay after it in the same image: one rpath serves both
        assert_eq!(relink(&mut b, &ov(), "@loader_path/Frameworks", &[]).unwrap(), Relink::Done { rpath_added: false });
        let (d, r) = deps(&b);
        assert_eq!((d[0].0.as_str(), d[2].0.as_str()), (METALFX_ID, OVERLAY_ID));
        assert_eq!(r, ["@loader_path/Frameworks"]);
        // again: nothing left to do
        let before = b.clone();
        assert_eq!(relink_metalfx(&mut b, &fx, "@loader_path/Frameworks", &[]).unwrap(), Relink::Done { rpath_added: false });
        assert_eq!(b, before);
        // no header room for the rpath: nothing changes
        let orig = metalfx_image(0);
        let mut b = orig.clone();
        assert_eq!(relink_metalfx(&mut b, &fx, "@loader_path/Frameworks", &[]).unwrap(), Relink::NoRoom);
        assert_eq!(b, orig);
    }

    #[test]
    fn the_metalfx_framework_is_read_from_its_dir() {
        let d = std::env::temp_dir().join(format!("x86sim-flatmetal-fx-{}", std::process::id()));
        let fw = d.join(METALFX_DIR);
        std::fs::create_dir_all(&fw).unwrap();
        let names = ["_OBJC_CLASS_$_MTLFXSpatialScalerDescriptor"];
        std::fs::write(fw.join("MetalFX"), dylib_with(&names, Some(METALFX_ID))).unwrap();
        // a bundle: rcodesign signs it as one
        assert!(metalfx(&fw).is_err());
        std::fs::write(fw.join("Info.plist"), "<plist/>").unwrap();
        assert_eq!(metalfx(&fw).unwrap().versions, (0, 0x10000));
        // the SDKs' install name is what apps load, not what relink_metalfx writes
        std::fs::write(fw.join("MetalFX"), dylib_with(&names, Some(METALFX))).unwrap();
        assert!(metalfx(&fw).is_err());
        std::fs::remove_dir_all(&d).unwrap();
        assert!(metalfx_path(7).is_some_and(|p| p.ends_with("host/metalfx/arm64/MetalFX.framework")) && metalfx_path(3).is_none() || std::env::var_os("X86SIM_METALFX_FRAMEWORK").is_some());
    }

    #[test]
    fn the_overlay_is_read_from_its_dylib() {
        let names = [COMMIT, "_$s5Metal10MTL4ThingVN"];
        let d = std::env::temp_dir().join(format!("x86sim-flatmetal-ov-{}.dylib", std::process::id()));
        std::fs::write(&d, dylib_with(&names, Some(OVERLAY_ID))).unwrap();
        let o = overlay(&d).unwrap();
        assert_eq!(o.symbols, names.iter().map(|s| s.to_string()).collect());
        assert_eq!(o.versions, (0, 0x10000));
        // another install name would not be what relink writes
        std::fs::write(&d, dylib_with(&names, Some("/usr/lib/swift/libswiftMetal.dylib"))).unwrap();
        assert!(overlay(&d).is_err());
        std::fs::remove_file(&d).unwrap();
        assert!(overlay_path(7).is_some() && overlay_path(3).is_none() || std::env::var_os("X86SIM_SWIFTMETAL_DYLIB").is_some());
    }
}
