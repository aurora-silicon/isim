//! The sizes HELLO states of the device, read from Vulkan's queries of it.
use ash::vk;
use metal2vulkan_runtime::{Device, MAX_BUFFER_LENGTH};

/// `maxBufferLength`: the device's longest buffer in the device's longest allocation, and no longer than metal2vulkan's
/// own (2 GiB)
pub fn buffer_length(device: &Device) -> u64 {
    static LONGEST: std::sync::OnceLock<u64> = std::sync::OnceLock::new(); // asked for every new buffer
    *LONGEST.get_or_init(|| {
        let raw = device.raw();
        let (mut v11, mut v13) = (vk::PhysicalDeviceVulkan11Properties::default(), vk::PhysicalDeviceVulkan13Properties::default());
        let mut all = vk::PhysicalDeviceProperties2::default().push_next(&mut v11).push_next(&mut v13);
        // SAFETY: the device's own physical device, and structures the call fills
        unsafe { raw.instance.get_physical_device_properties2(raw.physical_device, &mut all) };
        shortest(v11.max_memory_allocation_size, v13.max_buffer_size)
    })
}

/// A buffer past the longest is refused by its length alone, before any driver is asked for its memory
pub fn within(length: u64, longest: u64) -> Result<(), String> {
    if length > longest { Err(format!("longer than maxBufferLength, {longest} bytes")) } else { Ok(()) }
}

/// `recommendedMaxWorkingSetSize`: the GPU's largest local heap, and at most three quarters of the memory limit of the
/// phone that asks (`client`, its process: the limit of its systemd scope, or of one around it), whose other programs need
/// the rest
pub fn working_set(device: &Device, client: i32) -> u64 {
    let raw = device.raw();
    // SAFETY: the device's own physical device
    let memory = unsafe { raw.instance.get_physical_device_memory_properties(raw.physical_device) };
    let local = memory.memory_heaps_as_slice().iter().filter(|h| h.flags.contains(vk::MemoryHeapFlags::DEVICE_LOCAL));
    let cgroup = std::fs::read_to_string(format!("/proc/{client}/cgroup")).unwrap_or_default();
    let limits = scopes(&cgroup).into_iter().filter_map(|c| std::fs::read_to_string(format!("/sys/fs/cgroup{c}/memory.max")).ok()?.trim().parse().ok());
    share(local.map(|h| h.size).max().unwrap_or(0), limits)
}

/// a process's cgroup and the ones around it, from its /proc/<pid>/cgroup
fn scopes(cgroup: &str) -> Vec<&str> {
    let own = cgroup.lines().find_map(|l| l.strip_prefix("0::")).unwrap_or("");
    std::iter::successors(Some(own), |c| c.rsplit_once('/').map(|(up, _)| up)).filter(|c| c.len() > 1).collect()
}

fn share(gpu: u64, limits: impl Iterator<Item = u64>) -> u64 {
    limits.fold(gpu, |n, limit| n.min(limit / 4 * 3))
}

fn shortest(allocation: u64, buffer: u64) -> u64 {
    allocation.min(buffer).min(MAX_BUFFER_LENGTH)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_working_set_leaves_the_phone_a_quarter_of_its_memory() {
        assert_eq!(share(24 << 30, [].into_iter()), 24 << 30);
        assert_eq!(share(24 << 30, [12 << 30, 64 << 30].into_iter()), 9 << 30);
        assert_eq!(share(4 << 30, [12 << 30].into_iter()), 4 << 30);
        assert_eq!(scopes("0::/user.slice/x86sim.slice/x86sim-7.scope\n"), ["/user.slice/x86sim.slice/x86sim-7.scope", "/user.slice/x86sim.slice", "/user.slice"]);
        assert!(scopes("").is_empty() && scopes("0::/\n").is_empty());
    }

    #[test]
    fn the_longest_buffer_fits_every_limit() {
        assert_eq!(shortest(1 << 40, 1 << 37), 1 << 31);
        assert_eq!(shortest(1 << 30, 1 << 37), 1 << 30);
        assert_eq!(shortest(1 << 40, 3 << 28), 3 << 28);
        assert!(within(0, 1 << 31).is_ok() && within(1 << 31, 1 << 31).is_ok());
        assert_eq!(within((1 << 31) + 1, 1 << 31).unwrap_err(), "longer than maxBufferLength, 2147483648 bytes");
    }
}
