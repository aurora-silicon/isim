//! x86Sim (issue #37): command buffers that take too long, named in mtlvk.log.
//!
//! A GPU job that runs past the kernel's timeout is ended by the driver (amdgpu: "ring gfx_0.0.0 timeout", the
//! process and thread named are mtlvk's m2v-submit, which only submitted it), and the log then showed nothing of
//! what that job was. Every committed command buffer is noted here with a one-line summary of what it carries (render
//! passes and their target sizes, draws, dispatches, blits, the pipelines' function names, its event waits and
//! signals); a watchdog thread logs each one still not complete MTLVK_HANG_SECS (default 1; 0 = off) after its commit,
//! once, before amdgpu's ~10 s timeout fires, with whether each of its event waits is met (a wait not met is held on
//! the host by the runtime and never reaches the GPU), and how long it finally took. The device's first loss
//! (`Device::loss`: the Vulkan call, its result and the driver's fault report, where VK_EXT_device_fault gave one) is
//! logged once, as are the Vulkan driver and its version at startup.

use metal2vulkan_runtime::{CommandBufferError, Device, DeviceLoss, SharedEvent};
use std::collections::BTreeMap;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::Mutex;
use std::time::{Duration, Instant};

/// What one committed command buffer carries, built while its commands are decoded.
#[derive(Clone, Default)]
pub struct Summary {
    pub passes: u32,
    /// The first colour (or depth) target size of each render pass, up to a few.
    pub targets: Vec<(u32, u32)>,
    pub draws: u32,
    pub indirect_draws: u32,
    /// The most vertices (or indices) x instances of one direct draw.
    pub max_draw: u64,
    pub dispatches: u32,
    pub indirect_dispatches: u32,
    /// The most threads of one direct dispatch.
    pub max_threads: u64,
    pub blits: u32,
    /// Function names of the render pipelines bound, in order, without repeats (up to a few).
    pub pipelines: Vec<String>,
    /// The compute kernels it dispatches, in order, without repeats (up to a few), apart from `pipelines`: a
    /// frame's render functions fill those first, and a hung dispatch went unnamed (M3 boot27b plain, cb 0x701).
    pub kernels: Vec<String>,
    /// (event id, value): the event waits and signals it encodes.
    pub waits: Vec<(u64, SharedEvent, u64)>,
    pub signals: Vec<(u64, u64)>,
    pub proxy_copies: usize,
}

impl Summary {
    pub fn pipeline(&mut self, name: Option<&str>) {
        let name = name.unwrap_or("?");
        if self.pipelines.len() < 8 && !self.pipelines.iter().any(|p| p == name) {
            self.pipelines.push(name.to_owned());
        }
    }

    pub fn kernel(&mut self, name: Option<&str>) {
        let name = name.unwrap_or("?");
        if self.kernels.len() < 8 && !self.kernels.iter().any(|k| k == name) {
            self.kernels.push(name.to_owned());
        }
    }

    fn line(&self) -> String {
        let mut s = format!("{} pass(es)", self.passes);
        if !self.targets.is_empty() {
            let t: Vec<String> = self.targets.iter().map(|(w, h)| format!("{w}x{h}")).collect();
            s += &format!(" [{}]", t.join(" "));
        }
        s += &format!(", {} draw(s) (+{} indirect, largest {})", self.draws, self.indirect_draws, self.max_draw);
        s += &format!(", {} dispatch(es) (+{} indirect, largest {} threads)", self.dispatches, self.indirect_dispatches, self.max_threads);
        if !self.kernels.is_empty() {
            s += &format!(" of {}", self.kernels.join(" "));
        }
        s += &format!(", {} blit(s), {} VRAM-target copy-back(s)", self.blits, self.proxy_copies);
        if !self.pipelines.is_empty() {
            s += &format!(", functions: {}", self.pipelines.join(" "));
        }
        for (id, ev, v) in &self.waits {
            let now = ev.signaled_value();
            s += &format!(", waits event {id:#x} for {v} (now {now}{})", if now >= *v { ", met" } else { ", NOT met: held on the host" });
        }
        for (id, v) in &self.signals {
            s += &format!(", signals event {id:#x} to {v}");
        }
        s
    }
}

struct Flight {
    conn: usize,
    cb: u64,
    at: Instant,
    summary: Summary,
    reported: bool,
}

static NEXT: AtomicU64 = AtomicU64::new(1);
static FLIGHT: Mutex<BTreeMap<u64, Flight>> = Mutex::new(BTreeMap::new());
static ON: AtomicBool = AtomicBool::new(false);
static DEVICE_LOST: AtomicBool = AtomicBool::new(false);

pub fn is_lost() -> bool {
    DEVICE_LOST.load(Ordering::Relaxed)
}

pub fn mark_lost() {
    DEVICE_LOST.store(true, Ordering::Relaxed);
}
/// x86Sim (issue #295): each open connection's client (pid, program, the phone's systemd scope), for the hang lines.
static PEERS: Mutex<BTreeMap<usize, String>> = Mutex::new(BTreeMap::new());

pub fn connected(conn: usize, peer: &str) {
    PEERS.lock().unwrap_or_else(|e| e.into_inner()).insert(conn, peer.to_owned());
}

pub fn closed(conn: usize) {
    PEERS.lock().unwrap_or_else(|e| e.into_inner()).remove(&conn);
}

/// Command buffers of `conn` committed and not yet complete (counted only while the watchdog runs).
pub fn in_flight(conn: usize) -> usize {
    FLIGHT.lock().unwrap_or_else(|e| e.into_inner()).values().filter(|f| f.conn == conn).count()
}

/// "conn5 (pid 1234 metalhostd, x86sim-999.scope)", or "conn5 (closed)" for a connection gone since its commit.
fn who(conn: usize) -> String {
    match PEERS.lock().unwrap_or_else(|e| e.into_inner()).get(&conn) {
        Some(p) => format!("conn{conn} ({p})"),
        None => format!("conn{conn} (closed)"),
    }
}

fn secs() -> f64 {
    std::env::var("MTLVK_HANG_SECS").ok().and_then(|v| v.parse::<f64>().ok()).unwrap_or(1.0)
}

/// Notes a command buffer as it is committed; the token goes to [`done`] from its completed handler.
pub fn committed(conn: usize, cb: u64, summary: Summary) -> u64 {
    let token = NEXT.fetch_add(1, Ordering::Relaxed);
    if ON.load(Ordering::Relaxed) {
        let f = Flight { conn, cb, at: Instant::now(), summary, reported: false };
        FLIGHT.lock().unwrap_or_else(|e| e.into_inner()).insert(token, f);
    }
    token
}

/// The command buffer of `token` completed (`ok`) or ended with `error`. One that its client dropped (NotRun) has not
/// failed: it is named only if it was reported late.
pub fn done(token: u64, ok: bool, error: Option<CommandBufferError>) {
    let Some(f) = FLIGHT.lock().unwrap_or_else(|e| e.into_inner()).remove(&token) else { return };
    let dropped = !ok && error == Some(CommandBufferError::NotRun);
    if f.reported || !(ok || dropped) {
        let how = if ok { "completed" } else if dropped { "dropped" } else { "FAILED" };
        eprintln!("{} mtlvk hang: {} cb {:#x} {how} after {:.1} s", crate::conn::log_time(), who(f.conn), f.cb, f.at.elapsed().as_secs_f64());
    }
}

/// Logs the Vulkan driver once, and starts the watchdog: the device's loss always (issue #39: MTLVK_HANG_SECS=0 hid it
/// too), late command buffers unless MTLVK_HANG_SECS=0.
pub fn start(device: Device) {
    log_driver(&device);
    let limit = secs();
    let late_on = limit > 0.0;
    ON.store(late_on, Ordering::Relaxed);
    let limit = Duration::from_secs_f64(limit.max(0.0));
    if late_on {
        eprintln!("mtlvk: command buffers not complete {:.1} s after commit are logged (MTLVK_HANG_SECS)", limit.as_secs_f64());
    }
    let _ = std::thread::Builder::new().name("hang-watch".into()).spawn(move || {
        let mut loss_logged = false;
        loop {
            std::thread::sleep(Duration::from_millis(500));
            if !loss_logged {
                if device.loss().is_some() {
                    mark_lost();
                    loss_logged = true;
                    // The command buffers the loss reached end DeviceLost and their handlers send each status and end
                    // mtlvk (`end_if_lost`); a loss no command buffer of ours finds (a consumer's own call) ends it here.
                    std::thread::sleep(Duration::from_millis(500));
                    end_if_lost(None);
                }
            }
            if !late_on {
                if loss_logged {
                    return;
                }
                continue;
            }
            let mut flight = FLIGHT.lock().unwrap_or_else(|e| e.into_inner());
            let total = flight.len();
            let late: Vec<u64> = flight.iter().filter(|(_, f)| !f.reported && f.at.elapsed() >= limit).map(|(t, _)| *t).collect();
            if late.is_empty() {
                continue;
            }
            let conns: std::collections::BTreeSet<usize> = late.iter().map(|t| flight[t].conn).collect();
            eprintln!(
                "{} mtlvk hang: {} command buffer(s) of {} connection(s) not complete after {:.1} s ({total} in flight):",
                crate::conn::log_time(),
                late.len(),
                conns.len(),
                limit.as_secs_f64()
            );
            for (i, t) in late.iter().enumerate() {
                let f = flight.get_mut(t).unwrap();
                f.reported = true;
                if i < 6 {
                    eprintln!("mtlvk hang:   {} cb {:#x}, committed {:.1} s ago: {}", who(f.conn), f.cb, f.at.elapsed().as_secs_f64(), f.summary.line());
                }
            }
            if late.len() > 6 {
                eprintln!("mtlvk hang:   ... and {} more", late.len() - 6);
            }
        }
    });
}

fn log_driver(device: &Device) {
    let raw = device.raw();
    let mut driver = ash::vk::PhysicalDeviceDriverProperties::default();
    let mut props = ash::vk::PhysicalDeviceProperties2::default().push_next(&mut driver);
    // SAFETY: a query of the device's own physical device (Vulkan 1.2 is in the runtime's floor).
    unsafe { raw.instance.get_physical_device_properties2(raw.physical_device, &mut props) };
    let p = props.properties;
    let name = driver.driver_name_as_c_str().map(|c| c.to_string_lossy().into_owned()).unwrap_or_default();
    let info = driver.driver_info_as_c_str().map(|c| c.to_string_lossy().into_owned()).unwrap_or_default();
    eprintln!(
        "mtlvk: Vulkan driver {name} (id {}) {info}, API {}.{}.{}, vendor {:#06x} device {:#06x}",
        driver.driver_id.as_raw(),
        ash::vk::api_version_major(p.api_version),
        ash::vk::api_version_minor(p.api_version),
        ash::vk::api_version_patch(p.api_version),
        p.vendor_id,
        p.device_id
    );
}

/// Exit status of an mtlvk that stopped on a lost device, for its runner to restart it.
pub const LOST_EXIT: i32 = 3;
static ENDING: AtomicBool = AtomicBool::new(false);

/// The one loud line of a lost device: the command buffer that found the loss and its client, or none, and the Vulkan
/// call that lost it. None once a line was given: that thread ends the process.
fn lost_line(found: Option<(usize, u64)>, call: &str, result: &str) -> Option<String> {
    if ENDING.swap(true, Ordering::SeqCst) {
        return None;
    }
    let what = match found {
        Some((conn, cb)) => format!(
            "command buffer {cb:#x} of {} failed ({call} returned {result}); its status went to its client as MTLCommandBufferStatusError",
            who(conn)
        ),
        None => format!("{call} returned {result}, found by the watchdog with no command buffer failed"),
    };
    Some(format!("mtlvk: DEVICE LOST: {what}; mtlvk exits {LOST_EXIT} so its runner restarts it: a lost device runs no more work"))
}

/// A failed command buffer's line where the device lives (OutOfMemory, InvalidResource; NotRun is a client's own
/// abandon or teardown): the device serves on.
fn failed_line(conn: usize, cb: u64, error: Option<CommandBufferError>) -> Option<String> {
    match error {
        None | Some(CommandBufferError::NotRun) => None,
        Some(e) => Some(format!("mtlvk: command buffer {cb:#x} of {} failed: {e:?}; its status went to its client as MTLCommandBufferStatusError", who(conn))),
    }
}

fn report_fault(loss: &DeviceLoss) {
    match &loss.fault {
        Some(f) => {
            eprintln!("mtlvk hang: driver fault report: {:?}", f.description);
            for a in f.accesses.iter().chain(&f.instructions) {
                eprintln!("mtlvk hang:   {a:?}");
            }
            for p in &f.places {
                eprintln!("mtlvk hang:   {p}");
            }
            for (d, code, data) in &f.vendor {
                eprintln!("mtlvk hang:   vendor {d:?} code {code:#x} data {data:#x}");
            }
        }
        None => eprintln!("mtlvk hang: no driver fault report (VK_EXT_device_fault absent or empty)"),
    }
}

/// x86Sim: mtlvk on a lost device. Every later commit would end DeviceLost at once while mtlvk kept serving, so the
/// phones ran on with every draw skipped (M5 r24 godot-dodge: drm/aurora refused a submit, vkQueueSubmit2 answered
/// ERROR_DEVICE_LOST on cb 0x1e55, and nothing said so). The device is not recreated: every guest Metal object of every
/// phone lives on it, and metalhostd does not reconnect. So the first to find the loss, once its command buffer's
/// status has gone to its client, logs one line naming it and its client and ends mtlvk; any other thread that finds
/// it waits for that end. Returns where the device is not lost.
pub fn end_if_lost(found: Option<(usize, u64)>) {
    let Some(loss) = crate::DEVICE.get().and_then(|d| d.loss()) else { return };
    mark_lost();
    let Some(line) = lost_line(found, loss.call, &format!("{:?}", loss.result)) else {
        loop {
            std::thread::park();
        }
    };
    eprintln!("{} {line}", crate::conn::log_time());
    report_fault(&loss);
    // the connections' writer threads send what they queued, that command buffer's status among it
    std::thread::sleep(Duration::from_millis(250));
    crate::quit(LOST_EXIT)
}

/// A command buffer that ended in error: a lost device ends mtlvk (`end_if_lost`), any other error is logged and
/// the device serves on.
pub fn failed(conn: usize, cb: u64, error: Option<CommandBufferError>) {
    end_if_lost(Some((conn, cb)));
    if let Some(line) = failed_line(conn, cb, error) {
        eprintln!("{} {line}", crate::conn::log_time());
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// M5 r24: the loss of a device logs one line naming the command buffer, its client and the call that lost it,
    /// and every later command buffer that finds it logs nothing more (its thread waits for mtlvk's exit); an error
    /// that leaves the device alive is logged and served on, a client's own abandon is not.
    #[test]
    fn a_lost_device_gives_one_line_naming_the_command_buffer_and_its_client() {
        connected(7, "pid 4242 metalhostd, x86sim-godot-dodge.scope");
        let line = lost_line(Some((7, 0x1e55)), "vkQueueSubmit2", "ERROR_DEVICE_LOST").expect("the first loss is logged");
        for want in ["DEVICE LOST", "command buffer 0x1e55", "conn7 (pid 4242 metalhostd, x86sim-godot-dodge.scope)", "(vkQueueSubmit2 returned ERROR_DEVICE_LOST)", "MTLCommandBufferStatusError", "exits 3"] {
            assert!(line.contains(want), "{want:?} not in {line:?}");
        }
        assert_eq!(lost_line(Some((7, 0x1e56)), "vkQueueSubmit2", "ERROR_DEVICE_LOST"), None);
        assert_eq!(lost_line(None, "vkQueuePresentKHR", "ERROR_DEVICE_LOST"), None);
        let oom = failed_line(7, 0x1e57, Some(CommandBufferError::OutOfMemory)).expect("a failed command buffer is logged");
        assert!(oom.contains("command buffer 0x1e57 of conn7 (pid 4242") && oom.contains("OutOfMemory"), "{oom}");
        assert_eq!(failed_line(7, 0x1e58, Some(CommandBufferError::NotRun)), None);
        assert_eq!(failed_line(7, 0x1e59, None), None);
        closed(7);
    }

    /// M3 boot27b: a frame's render functions filled the eight names, and the hang line of the command buffer
    /// that wedged the GPU named none of its four dispatches. The kernels it dispatches are named by themselves.
    #[test]
    fn a_hang_line_names_the_kernels_it_dispatches_past_the_render_functions() {
        let mut s = Summary::default();
        for i in 0..10 {
            s.pipeline(Some(&format!("VfxU10/Timg{i}")));
        }
        s.kernel(Some("compute_clear"));
        s.kernel(Some("compute_average_luma"));
        s.kernel(Some("compute_clear"));
        s.kernel(None);
        s.dispatches = 4;
        s.max_threads = 2048;
        let line = s.line();
        assert!(line.contains("4 dispatch(es) (+0 indirect, largest 2048 threads) of compute_clear compute_average_luma ?,"), "{line}");
        assert_eq!(s.pipelines.len(), 8);
        let none = Summary::default().line();
        assert!(none.contains("largest 0 threads), 0 blit(s)"), "{none}");
    }
}
