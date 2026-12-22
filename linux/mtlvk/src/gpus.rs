//! Which Vulkan device mtlvk serves on: the list (`mtlvk --list-gpus`), the choice (MTLVK_DEVICE_ID, MTLVK_DEVICE)
//! and the record of what it chose (`<socket>.gpu` beside its socket, read by the boot and the launcher).
//!
//! A GPU is named by its Vulkan deviceUUID, which the spec keeps the same across processes, reboots and driver
//! versions, with its PCI vendor:device as a fallback (RADV derives its UUID from the PCI address, so a card moved to
//! another slot gets a new one): MTLVK_DEVICE_ID="<uuid>,<vendor>:<device>" takes the first that matches. "cpu" is a
//! software device (lavapipe: everything on the CPU, no GPU at all), "auto" (or unset) mtlvk's own pick. The loader's
//! order, which MTLVK_DEVICE=<n> indexes, can change between boots.
//!
//! Only auto picks a device by itself. A choice that names no usable device (cpu without a software driver, a GPU
//! taken out) ends mtlvk with what is missing (`refusal`): serving on another device put work meant for the CPU on the
//! computer's GPU.

use metal2vulkan_runtime::PhysicalDevice;
use std::io::Write;

pub struct Gpu {
    pub index: usize,
    pub name: String,
    pub vendor_id: u32,
    pub device_id: u32,
    /// discrete | integrated | virtual | cpu | other
    pub kind: &'static str,
    pub driver: String,
    pub uuid: String,
    /// VkPhysicalDeviceIDProperties::driverUUID (32 hex digits) and the driver's version: what the driver's compiled
    /// output depends on (main.rs cache_dir keys the on-disk caches by it)
    pub driver_uuid: String,
    pub driver_version: u32,
    /// above metal2vulkan-runtime's floor
    pub usable: bool,
    /// Each item of the floor the device lacks, in the runtime's words (`floor::Missing`'s Display); empty when usable
    pub missing: Vec<String>,
}

impl Gpu {
    pub fn pci(&self) -> String {
        format!("{:04x}:{:04x}", self.vendor_id, self.device_id)
    }
    /// The setting's form: the UUID, then vendor:device
    pub fn id(&self) -> String {
        format!("{},{}", self.uuid, self.pci())
    }
    fn json(&self, auto: bool) -> String {
        format!(
            "{{\"index\":{},\"id\":{},\"uuid\":{},\"pci\":{},\"name\":{},\"type\":{},\"driver\":{},\"usable\":{},\"auto\":{},\"missing\":[{}]}}",
            self.index,
            json_str(&self.id()),
            json_str(&self.uuid),
            json_str(&self.pci()),
            json_str(&self.name),
            json_str(self.kind),
            json_str(&self.driver),
            self.usable,
            auto,
            self.missing.iter().map(|m| json_str(m)).collect::<Vec<_>>().join(",")
        )
    }
}

/// A JSON string (quotes, backslashes and control characters escaped)
pub fn json_str(s: &str) -> String {
    let mut o = String::with_capacity(s.len() + 2);
    o.push('"');
    for c in s.chars() {
        match c {
            '"' => o.push_str("\\\""),
            '\\' => o.push_str("\\\\"),
            c if (c as u32) < 0x20 => o.push_str(&format!("\\u{:04x}", c as u32)),
            c => o.push(c),
        }
    }
    o.push('"');
    o
}

fn uuid_str(u: &[u8; 16]) -> String {
    let h: String = u.iter().map(|b| format!("{b:02x}")).collect();
    format!("{}-{}-{}-{}-{}", &h[0..8], &h[8..12], &h[12..16], &h[16..20], &h[20..32])
}

/// What mtlvk was asked for: MTLVK_DEVICE_ID, else MTLVK_DEVICE's index, else auto (the boot's key for it, core boot/mtlvk.rs, says
/// the same, to tell whether a running mtlvk serves the GPU a boot wants)
pub fn want() -> String {
    match std::env::var("MTLVK_DEVICE_ID").map(|v| v.trim().to_string()) {
        Ok(v) if !v.is_empty() && v != "auto" => v,
        _ => match std::env::var("MTLVK_DEVICE").map(|v| v.trim().to_string()) {
            Ok(n) if !n.is_empty() && n != "auto" => format!("index:{n}"),
            _ => "auto".into(),
        },
    }
}

/// The lavapipe that comes with x86Sim (build/lavapipe.sh: Mesa's CPU Vulkan driver with LLVM linked in, and a copy of
/// the Vulkan loader): `<mtlvk's dir>/../lavapipe`, which is linux/mtlvk/target/lavapipe in a checkout and in an
/// AppImage's payload
fn bundled_dir() -> Option<std::path::PathBuf> {
    let exe = std::env::current_exe().ok()?;
    let d = exe.parent()?.parent()?.join("lavapipe");
    d.join("lvp_icd.json").exists().then_some(d)
}

/// $XDG_DATA_HOME, else ~/.local/share
fn data_home() -> Option<std::path::PathBuf> {
    std::env::var_os("XDG_DATA_HOME").map(std::path::PathBuf::from).or_else(|| std::env::var_os("HOME").map(|h| std::path::Path::new(&h).join(".local/share")))
}

/// Where the Vulkan loader looks for drivers by itself
fn icd_dirs() -> Vec<std::path::PathBuf> {
    let mut dirs: Vec<std::path::PathBuf> = ["/usr/share/vulkan/icd.d", "/usr/local/share/vulkan/icd.d", "/etc/vulkan/icd.d"].iter().map(Into::into).collect();
    if let Some(d) = data_home() {
        dirs.push(d.join("vulkan/icd.d"));
    }
    dirs
}

/// Whether a lavapipe is installed where the Vulkan loader looks by itself (the distribution's package)
fn system_lavapipe() -> bool {
    icd_dirs().iter().filter_map(|d| std::fs::read_dir(d).ok()).flatten().flatten().any(|e| e.file_name().to_string_lossy().starts_with("lvp_icd"))
}

/// A software Vulkan driver's manifest to add to the loader's search: MTLVK_LAVAPIPE_ICD, else
/// $XDG_DATA_HOME/x86sim/lavapipe/lvp_icd.json (a user's own unpacked lavapipe), else, when the distribution has none
/// installed (the loader finds that one itself, and two would list the CPU twice), the one that comes with x86Sim.
fn lavapipe_icd() -> Option<String> {
    if let Some(p) = std::env::var_os("MTLVK_LAVAPIPE_ICD").filter(|p| !p.is_empty()) {
        return Some(p.to_string_lossy().into_owned());
    }
    if let Some(p) = data_home().map(|d| d.join("x86sim/lavapipe/lvp_icd.json")).filter(|p| p.exists()) {
        return Some(p.to_string_lossy().into_owned());
    }
    if system_lavapipe() {
        return None;
    }
    bundled_dir().map(|d| d.join("lvp_icd.json").to_string_lossy().into_owned())
}

/// Where a software Vulkan driver was looked for, for a `cpu` that found none
fn lavapipe_looked() -> String {
    // the loader then loads these alone and ignores VK_ADD_DRIVER_FILES (prepare_loader)
    for k in ["VK_DRIVER_FILES", "VK_ICD_FILENAMES"] {
        if let Some(v) = std::env::var_os(k).filter(|v| !v.is_empty()) {
            return format!("{k}={} limits the Vulkan loader to drivers that give no CPU device", v.to_string_lossy());
        }
    }
    if let Some(p) = lavapipe_icd() {
        let there = std::path::Path::new(&p).exists();
        return format!("{p} {}", if there { "is there, but the Vulkan loader got no CPU device from it" } else { "does not exist" });
    }
    if system_lavapipe() {
        return "the installed lavapipe (lvp_icd) is there, but the Vulkan loader got no CPU device from it".into();
    }
    let mut at: Vec<String> = icd_dirs().iter().map(|d| d.join("lvp_icd*.json").display().to_string()).collect();
    at.extend(data_home().map(|d| d.join("x86sim/lavapipe/lvp_icd.json").display().to_string()));
    let exe = std::env::current_exe().ok();
    at.extend(exe.as_deref().and_then(|e| e.parent()?.parent()).map(|d| d.join("lavapipe/lvp_icd.json").display().to_string()));
    format!("looked for {}", at.join(", "))
}

/// A host with no Vulkan loader at all (a server, a container): load the copy beside the bundled lavapipe, so the
/// runtime's own dlopen of "libvulkan.so.1" finds it loaded (glibc matches a loaded library by its soname)
fn ensure_loader() {
    // SAFETY: dlopen of a library by name; the handle is kept for the life of the process (never closed)
    unsafe {
        if !libc::dlopen(c"libvulkan.so.1".as_ptr(), libc::RTLD_NOW | libc::RTLD_GLOBAL).is_null() {
            return;
        }
        let Some(lib) = bundled_dir().map(|d| d.join("libvulkan.so.1")).filter(|p| p.exists()) else { return };
        let Ok(c) = std::ffi::CString::new(lib.to_string_lossy().as_bytes()) else { return };
        if libc::dlopen(c.as_ptr(), libc::RTLD_NOW | libc::RTLD_GLOBAL).is_null() {
            eprintln!("mtlvk: no Vulkan loader on this computer, and {} did not load", lib.display());
        }
    }
}

/// Before the Vulkan instance: let the loader also find a lavapipe that is not installed system-wide, when the list
/// or a CPU device is wanted (a GPU choice does not load it)
pub fn prepare_loader(listing: bool) {
    if !(listing || want() == "cpu") {
        return;
    }
    ensure_loader();
    let Some(icd) = lavapipe_icd() else { return };
    let mut v = std::env::var("VK_ADD_DRIVER_FILES").unwrap_or_default();
    if !v.split(':').any(|p| p == icd) {
        if !v.is_empty() {
            v.push(':');
        }
        v.push_str(&icd);
        // main's first steps, before any other thread starts
        std::env::set_var("VK_ADD_DRIVER_FILES", v);
    }
}

/// Every Vulkan device, in the loader's order
pub fn describe(instance: &ash::Instance, physical: &[PhysicalDevice]) -> Vec<Gpu> {
    physical
        .iter()
        .enumerate()
        .map(|(index, p)| {
            let mut id = ash::vk::PhysicalDeviceIDProperties::default();
            let mut driver = ash::vk::PhysicalDeviceDriverProperties::default();
            let mut props = ash::vk::PhysicalDeviceProperties2::default().push_next(&mut id).push_next(&mut driver);
            // SAFETY: a query of the instance's own physical device (Vulkan 1.2 queries; the instance is 1.3)
            unsafe { instance.get_physical_device_properties2(p.raw(), &mut props) };
            let pr = props.properties;
            use ash::vk::PhysicalDeviceType as T;
            let kind = match pr.device_type {
                T::DISCRETE_GPU => "discrete",
                T::INTEGRATED_GPU => "integrated",
                T::VIRTUAL_GPU => "virtual",
                T::CPU => "cpu",
                _ => "other",
            };
            let s = |c: Result<&std::ffi::CStr, _>| c.map(|c| c.to_string_lossy().into_owned()).unwrap_or_default();
            let (dn, di) = (s(driver.driver_name_as_c_str()), s(driver.driver_info_as_c_str()));
            let missing: Vec<String> = match p.check() {
                Ok(_) => Vec::new(),
                Err(below) => below.missing.iter().map(ToString::to_string).collect(),
            };
            Gpu {
                index,
                name: s(pr.device_name_as_c_str()),
                vendor_id: pr.vendor_id,
                device_id: pr.device_id,
                kind,
                driver: if di.is_empty() || dn.contains(&di) { dn } else { format!("{dn} {di}") },
                uuid: uuid_str(&id.device_uuid),
                driver_uuid: id.driver_uuid.iter().map(|b| format!("{b:02x}")).collect(),
                driver_version: pr.driver_version,
                usable: missing.is_empty(),
                missing,
            }
        })
        .collect()
}

/// mtlvk's own pick among the usable: a discrete GPU, else an integrated one, else the first; a CPU device last
fn auto(g: &[Gpu]) -> Option<usize> {
    let rank = |k: &str| match k {
        "discrete" => 0,
        "integrated" => 1,
        "cpu" => 3,
        _ => 2,
    };
    g.iter().filter(|g| g.usable).min_by_key(|g| (rank(g.kind), g.index)).map(|g| g.index)
}

/// The device `want` names among the usable, None when it names none of them
fn named(g: &[Gpu], want: &str) -> Option<usize> {
    let ok = || g.iter().filter(|g| g.usable);
    if want == "cpu" {
        return ok().find(|g| g.kind == "cpu").map(|g| g.index);
    }
    if let Some(n) = want.strip_prefix("index:") {
        // MTLVK_DEVICE=<n>: the n-th usable one, in the loader's order (as before)
        return n.parse::<usize>().ok().and_then(|n| ok().nth(n)).map(|g| g.index);
    }
    // each part in turn: "<vendor>:<device>" (hex), else a UUID (dashes and case aside)
    let norm = |s: &str| s.trim().to_ascii_lowercase().replace('-', "");
    want.split(',').map(norm).filter(|w| !w.is_empty()).find_map(|w| {
        let hit = |g: &&Gpu| if w.contains(':') { g.pci() == w } else { norm(&g.uuid) == w };
        ok().find(hit).map(|g| g.index)
    })
}

/// The index mtlvk serves on. Only auto picks by itself: a choice that names no usable device is an error that says
/// what is missing, never another device.
pub fn pick(g: &[Gpu], want: &str) -> Result<usize, String> {
    if want == "auto" {
        return auto(g).ok_or_else(|| "none is above metal2vulkan-runtime's floor (mtlvk --floor names what each lacks)".into());
    }
    named(g, want).ok_or_else(|| refusal(g, want, &lavapipe_looked()))
}

/// Why `want` cannot be served; `looked`: where a software driver was looked for
fn refusal(g: &[Gpu], want: &str, looked: &str) -> String {
    let lacks = |x: &Gpu| format!("{} is there, but below metal2vulkan-runtime's floor: it lacks {}", x.name, x.missing.join("; "));
    if want == "cpu" {
        let why = match g.iter().find(|x| x.kind == "cpu") {
            Some(x) => lacks(x),
            None => format!("there is no software Vulkan driver (lavapipe): {looked}. Install your distribution's (Arch: vulkan-swrast; Debian, Ubuntu, Fedora: mesa-vulkan-drivers), build x86Sim's own with build/lavapipe.sh, or name one with MTLVK_LAVAPIPE_ICD=<lvp_icd.json>"),
        };
        return format!("cpu was asked for, and {why}. No GPU is used instead");
    }
    // the named device itself, when only the floor keeps it out
    let below: Vec<Gpu> = g.iter().map(|x| Gpu { usable: true, missing: x.missing.clone(), name: x.name.clone(), driver: String::new(), uuid: x.uuid.clone(), driver_uuid: String::new(), ..*x }).collect();
    if let Some(x) = named(&below, want).filter(|_| !want.starts_with("index:")).map(|i| &below[i]) {
        return format!("{want} was asked for: {}. No other device is used instead", lacks(x));
    }
    let have: Vec<String> = g.iter().filter(|x| x.usable).map(|x| format!("{} ({})", x.name, x.id())).collect();
    let have = if have.is_empty() { "none".into() } else { have.join(", ") };
    format!("{want} was asked for, and no usable Vulkan device matches it (there: {have}). No other device is used instead; auto lets mtlvk pick")
}

/// The Vulkan instance could not be made: for `cpu`, also which software driver is missing (the loader gives no
/// instance when it has no driver at all)
pub fn no_instance(e: impl std::fmt::Display) -> String {
    match want().as_str() {
        "cpu" => format!("Vulkan instance: {e}: {}", refusal(&[], "cpu", &lavapipe_looked())),
        _ => format!("Vulkan instance: {e}"),
    }
}

/// `mtlvk --list-gpus`: every Vulkan device as a JSON array on stdout (no device is opened)
pub fn list() -> Result<(), String> {
    let mut out = own_stdout();
    prepare_loader(true);
    let instance = metal2vulkan_runtime::Instance::new(&[]).map_err(|e| format!("Vulkan instance: {e}"))?;
    let physical = instance.physical_devices().map_err(|e| format!("physical devices: {e}"))?;
    let g = describe(instance.raw().1, &physical);
    let a = auto(&g);
    let rows: Vec<String> = g.iter().map(|x| x.json(Some(x.index) == a)).collect();
    writeln!(out, "[{}]", rows.join(",\n ")).map_err(|e| format!("stdout: {e}"))
}

/// The process's stdout for mtlvk's own answer, with fd 1 sent to stderr from here on: a Vulkan driver loaded in this
/// process may print to stdout (Intel's WDDM library under WSL 2's Dozen prints "dllPath = ..." lines while devices are
/// listed), which would break `--list-gpus`'s JSON for the launcher (core gpu.rs parses all of stdout). Called before
/// the loader or any driver loads; falls back to the plain stdout where the descriptors cannot be moved.
fn own_stdout() -> Box<dyn std::io::Write> {
    use std::os::fd::FromRawFd;
    // SAFETY: dup / dup2 of the process's standard descriptors, before any other thread starts (main's first steps);
    // the duplicate is owned by the File alone
    unsafe {
        let saved = libc::dup(libc::STDOUT_FILENO);
        if saved < 0 {
            return Box::new(std::io::stdout());
        }
        if libc::dup2(libc::STDERR_FILENO, libc::STDOUT_FILENO) < 0 {
            libc::close(saved);
            return Box::new(std::io::stdout());
        }
        Box::new(std::fs::File::from_raw_fd(saved))
    }
}

/// `mtlvk --floor`: every Vulkan device and, for one below metal2vulkan-runtime's floor, each item it lacks, one per
/// line (no device is opened). The way to see how far a driver is from the floor (Mesa's Dozen on WSL 2: select it
/// with VK_DRIVER_FILES=<dzn_icd json>, issue #362).
pub fn floor() -> Result<(), String> {
    let mut out = own_stdout();
    prepare_loader(true);
    let instance = metal2vulkan_runtime::Instance::new(&[]).map_err(|e| format!("Vulkan instance: {e}"))?;
    let physical = instance.physical_devices().map_err(|e| format!("physical devices: {e}"))?;
    let g = describe(instance.raw().1, &physical);
    let report = if g.is_empty() { "no Vulkan device\n".to_string() } else { floor_report(&g) };
    out.write_all(report.as_bytes()).map_err(|e| format!("stdout: {e}"))
}

fn floor_report(g: &[Gpu]) -> String {
    let mut o = String::new();
    for x in g {
        o.push_str(&format!("{}: {} ({}, {}, {})
", x.index, x.name, x.kind, x.driver, x.pci()));
        if x.missing.is_empty() {
            o.push_str("   above the floor
");
        } else {
            let n = x.missing.len();
            o.push_str(&format!("   below the floor: lacks {n} item{}
", if n == 1 { "" } else { "s" }));
            for m in &x.missing {
                o.push_str(&format!("   - {m}\n"));
            }
        }
    }
    o
}

/// `<socket>.gpu` (mtlvk.sock -> mtlvk.gpu): the device this mtlvk serves on and what it was asked for, so a boot or
/// the launcher shares it only with phones that want the same GPU
pub fn record(sock: &str, g: &Gpu) {
    let path = std::path::Path::new(sock).with_extension("gpu");
    let body = format!(
        "{{\"want\":{},\"id\":{},\"uuid\":{},\"pci\":{},\"name\":{},\"type\":{},\"driver\":{},\"pid\":{}}}\n",
        json_str(&want()),
        json_str(&g.id()),
        json_str(&g.uuid),
        json_str(&g.pci()),
        json_str(&g.name),
        json_str(g.kind),
        json_str(&g.driver),
        std::process::id()
    );
    let tmp = path.with_extension("gpu.tmp");
    if std::fs::write(&tmp, body).is_ok() {
        let _ = std::fs::rename(&tmp, &path);
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    fn g(index: usize, kind: &'static str, uuid: &str, v: u32, d: u32) -> Gpu {
        Gpu { index, name: format!("g{index}"), vendor_id: v, device_id: d, kind, driver: String::new(), uuid: uuid.into(), driver_uuid: String::new(), driver_version: 0, usable: true, missing: Vec::new() }
    }
    #[test]
    fn names_what_a_device_lacks() {
        let mut dozen = g(1, "discrete", "00000000-0000-0000-0000-000000000001", 0x1002, 0x73df);
        dozen.name = "Microsoft Direct3D12 (AMD Radeon RX 6750 XT)".into();
        dozen.driver = "Dozen".into();
        dozen.usable = false;
        dozen.missing = vec!["Vulkan 1.2.0, below 1.3".into(), "VK_EXT_robustness2".into(), "VkPhysicalDeviceFeatures.logicOp".into()];
        let l = vec![g(0, "cpu", "6d657361-3236-2e32-2e35-000000000000", 0x10005, 0), dozen];
        assert_eq!(
            floor_report(&l),
            "0: g0 (cpu, , 10005:0000)\n   above the floor\n\
             1: Microsoft Direct3D12 (AMD Radeon RX 6750 XT) (discrete, Dozen, 1002:73df)\n   below the floor: lacks 3 items\n\
             \x20  - Vulkan 1.2.0, below 1.3\n   - VK_EXT_robustness2\n   - VkPhysicalDeviceFeatures.logicOp\n"
        );
        assert_eq!(
            l[1].json(false),
            "{\"index\":1,\"id\":\"00000000-0000-0000-0000-000000000001,1002:73df\",\"uuid\":\"00000000-0000-0000-0000-000000000001\",\"pci\":\"1002:73df\",\"name\":\"Microsoft Direct3D12 (AMD Radeon RX 6750 XT)\",\"type\":\"discrete\",\"driver\":\"Dozen\",\"usable\":false,\"auto\":false,\"missing\":[\"Vulkan 1.2.0, below 1.3\",\"VK_EXT_robustness2\",\"VkPhysicalDeviceFeatures.logicOp\"]}"
        );
        assert!(l[0].json(true).ends_with("\"auto\":true,\"missing\":[]}"));
    }
    #[test]
    fn picks() {
        let l = vec![
            g(0, "integrated", "00000000-7a00-0000-0000-000000000000", 0x1002, 0x13c0),
            g(1, "cpu", "6d657361-3236-2e32-2e35-000000000000", 0x10005, 0),
            g(2, "discrete", "db9f2c19-5281-1700-f6e4-7ed08fa734f0", 0x10de, 0x2b85),
        ];
        assert_eq!(pick(&l, "auto").unwrap(), 2);
        assert_eq!(pick(&l, "cpu").unwrap(), 1);
        assert_eq!(pick(&l, "00000000-7a00-0000-0000-000000000000,1002:13c0").unwrap(), 0);
        // the UUID changed (another PCI slot): vendor:device
        assert_eq!(pick(&l, "11111111-7a00-0000-0000-000000000000,1002:13c0").unwrap(), 0);
        assert_eq!(pick(&l, "DB9F2C1952811700F6E47ED08FA734F0").unwrap(), 2);
        assert_eq!(pick(&l, "index:0").unwrap(), 0);
        assert_eq!(l[2].id(), "db9f2c19-5281-1700-f6e4-7ed08fa734f0,10de:2b85");
    }
    /// A choice that is not there never becomes another device: only auto picks one by itself
    #[test]
    fn a_missing_choice_is_refused() {
        let mut l = vec![
            g(0, "discrete", "db9f2c19-5281-1700-f6e4-7ed08fa734f0", 0x10de, 0x2b85),
            g(1, "integrated", "00000000-7a00-0000-0000-000000000000", 0x1002, 0x13c0),
        ];
        assert_eq!(pick(&l, "auto").unwrap(), 0);
        for want in ["cpu", "ffffffff-0000-0000-0000-000000000000,8086:1234", "index:2", "index:x", "CPU", ","] {
            assert!(pick(&l, want).is_err(), "{want} picked a device");
        }
        let e = refusal(&l, "cpu", "looked for /a/lvp_icd.json");
        assert!(e.contains("there is no software Vulkan driver (lavapipe): looked for /a/lvp_icd.json. Install") && e.ends_with("No GPU is used instead"), "{e}");
        let e = refusal(&l, "ffffffff-0000-0000-0000-000000000000,8086:1234", "");
        assert!(e.starts_with("ffffffff-0000-0000-0000-000000000000,8086:1234 was asked for") && e.contains("g0 (db9f2c19-5281-1700-f6e4-7ed08fa734f0,10de:2b85), g1 ("), "{e}");
        // there, but below the floor: it says what the device lacks
        l.push(g(2, "cpu", "6d657361-3236-2e32-2e35-000000000000", 0x10005, 0));
        for x in &mut l[1..] {
            x.usable = false;
            x.missing = vec!["VK_KHR_swapchain".into()];
        }
        let e = pick(&l, "cpu").unwrap_err();
        assert!(e.contains("g2 is there, but below metal2vulkan-runtime's floor: it lacks VK_KHR_swapchain"), "{e}");
        let e = pick(&l, "1002:13c0").unwrap_err();
        assert!(e.contains("g1 is there, but below metal2vulkan-runtime's floor: it lacks VK_KHR_swapchain"), "{e}");
        assert!(pick(&[], "auto").is_err() && pick(&[], "cpu").is_err());
    }
}
