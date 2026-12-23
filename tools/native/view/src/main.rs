//! isim-view: a simulator's screen in a Wayland window, with its touch, keyboard and buttons.
//!
//! - simfb sends dma-buf surface metadata over a socket. Without /dev/udmabuf the surfaces' own memory is the wl_shm
//!   pool; the last fallback maps simfb's ring as one.
//! - frame callbacks pace commits. The main loop sleeps on Wayland, simfb, inotify and a reconnect timer.
//! - the transparent frame is drawn on layout changes only.
//! - scaling, HiDPI and turning are the compositor's (wp_viewporter, wp_fractional_scale, buffer transform).
//!
//! Keys go to the phone as a hardware keyboard (HID usages from the evdev codes: the phone's own layout applies).
//! Ctrl+Shift+ chords are the viewer's: H home, L lock (side), Up/Down volume, Left/Right rotate, K software
//! keyboard, V paste the host clipboard as typing, Z shake, B bezel, F fullscreen, 0 pixel size, 1 point size, W quit.
//! Mouse: left button = a finger, Alt+drag = pinch about the screen's centre, wheel / touchpad = scroll.
mod dmabuf;
mod draw;
mod hid;
mod ring;

use std::collections::{HashSet, VecDeque};
use std::os::fd::{AsFd, AsRawFd, FromRawFd, OwnedFd};
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::time::{Duration, Instant};

use wayland_client::globals::{registry_queue_init, GlobalListContents};
use wayland_client::protocol::{
    wl_buffer::{self, WlBuffer},
    wl_callback::{self, WlCallback},
    wl_compositor::WlCompositor,
    wl_data_device::{self, WlDataDevice},
    wl_data_device_manager::WlDataDeviceManager,
    wl_data_offer::{self, WlDataOffer},
    wl_keyboard::{self, WlKeyboard},
    wl_pointer::{self, WlPointer},
    wl_region::WlRegion,
    wl_registry::WlRegistry,
    wl_seat::{self, WlSeat},
    wl_shm::{self, WlShm},
    wl_shm_pool::WlShmPool,
    wl_subcompositor::WlSubcompositor,
    wl_subsurface::WlSubsurface,
    wl_surface::{self, WlSurface},
    wl_touch::{self, WlTouch},
};
use wayland_client::{delegate_noop, event_created_child, Connection, Dispatch, Proxy, QueueHandle, WEnum};
use wayland_protocols::wp::cursor_shape::v1::client::{
    wp_cursor_shape_device_v1::{self, WpCursorShapeDeviceV1},
    wp_cursor_shape_manager_v1::WpCursorShapeManagerV1,
};
use wayland_protocols::wp::linux_dmabuf::zv1::client::{
    zwp_linux_buffer_params_v1::{self, Flags as DmabufFlags, ZwpLinuxBufferParamsV1},
    zwp_linux_dmabuf_v1::{self, ZwpLinuxDmabufV1},
};
use wayland_protocols::wp::fractional_scale::v1::client::{
    wp_fractional_scale_manager_v1::WpFractionalScaleManagerV1,
    wp_fractional_scale_v1::{self, WpFractionalScaleV1},
};
use wayland_protocols::wp::presentation_time::client::{
    wp_presentation::{self, WpPresentation},
    wp_presentation_feedback::{self, WpPresentationFeedback},
};
use wayland_protocols::wp::viewporter::client::{wp_viewport::WpViewport, wp_viewporter::WpViewporter};
use wayland_protocols::xdg::decoration::zv1::client::{
    zxdg_decoration_manager_v1::ZxdgDecorationManagerV1,
    zxdg_toplevel_decoration_v1::{self, ZxdgToplevelDecorationV1},
};
use wayland_protocols::xdg::shell::client::{
    xdg_surface::{self, XdgSurface},
    xdg_toplevel::{self, XdgToplevel},
    xdg_wm_base::{self, XdgWmBase},
};

use draw::Rect;
use ring::{Ring, Slot, Waiter};

const USAGE: &str = "usage: isim-view [DEVICE] [--ring PATH] [--dmabuf PATH] [--no-dmabuf|--shm] [--hid PATH] [--bezel|--no-bezel]
                 [--pad PX] [--ssd] [--size points|pixels|<factor>] [--fullscreen] [--title TEXT] [--stats|--trace-present] [--exit-after SECS]
  DEVICE   the device directory (default $ISIM_DEVICE, else $ISIM_WORK/devices/iphone, else
           ~/isim-native/devices/iphone); its sim.env gives the ring (SIMFB_RING) and the input socket
           (SIMHID_SOCKET), else <DEVICE>/simfb.ring and <DEVICE>/data/simhid.sock
  --size   the window's first size: points (the phone's size in points), pixels (one screen pixel per
           output pixel), or a factor of points (default 0.85)
  --pad    space around the device in logical pixels (default 20)
  --ssd    request the desktop titlebar instead of the built-in controls
  --no-dmabuf  give the compositor each surface as shared memory, as without access to /dev/udmabuf
  --shm    show the copies in simfb's ring only
  --stats  report frame counts and latency at exit (last 8192 samples per metric)
  --trace-present  also log frame sequence and Wayland presentation timestamps";

struct Args {
    dev: PathBuf,
    ring: PathBuf,
    dmabuf: PathBuf,
    force_shm: bool,
    no_dmabuf: bool,
    hid: PathBuf,
    data: PathBuf,
    bezel: bool,
    pad: f32,
    ssd: bool,
    size: SizeMode,
    fullscreen: bool,
    title: String,
    stats: bool,
    trace_present: bool,
    exit_after: Option<Duration>,
    /// the panel's size and scale from sim.env (before the first frame)
    panel: (u32, u32),
    dev_scale: f32,
}

#[derive(Clone, Copy, PartialEq)]
enum SizeMode {
    Points(f32),
    Pixels,
}

fn sim_env(dev: &Path) -> Vec<(String, String)> {
    let Ok(s) = std::fs::read_to_string(dev.join("sim.env")) else { return vec![] };
    s.lines()
        .filter_map(|l| {
            let l = l.trim().trim_start_matches("export ");
            let (k, v) = l.split_once('=')?;
            Some((k.trim().to_string(), v.trim().trim_matches('"').trim_matches('\'').to_string()))
        })
        .collect()
}

fn parse_args() -> Args {
    let mut a = std::env::args().skip(1);
    let (mut dev, mut ring, mut dmabuf_p, mut hidp) = (None::<PathBuf>, None::<PathBuf>, None::<PathBuf>, None::<PathBuf>);
    let (mut bezel, mut pad, mut ssd, mut size) = (true, 20.0f32, false, SizeMode::Points(0.85));
    let mut trace_present = false;
    let (mut fullscreen, mut title, mut stats, mut exit_after, mut force_shm, mut no_dmabuf) = (false, None, false, None, false, false);
    while let Some(x) = a.next() {
        let mut val = |n: &str| a.next().unwrap_or_else(|| die(&format!("{n} needs a value")));
        match x.as_str() {
            "--ring" => ring = Some(val("--ring").into()),
            "--dmabuf" => dmabuf_p = Some(val("--dmabuf").into()),
            "--shm" => force_shm = true,
            "--no-dmabuf" => no_dmabuf = true,
            "--hid" => hidp = Some(val("--hid").into()),
            "--bezel" => bezel = true,
            "--no-bezel" => bezel = false,
            "--pad" => pad = val("--pad").parse::<f32>().ok().filter(|v| v.is_finite() && (0.0..=1024.0).contains(v)).unwrap_or_else(|| die("--pad needs 0 to 1024 pixels")),
            "--ssd" => ssd = true,
            "--fullscreen" => fullscreen = true,
            "--stats" => stats = true,
            "--trace-present" => { stats = true; trace_present = true; }
            "--title" => title = Some(val("--title")),
            "--exit-after" => {
                let secs = val("--exit-after").parse().unwrap_or_else(|_| die("--exit-after SECS"));
                exit_after = Some(Duration::try_from_secs_f64(secs).unwrap_or_else(|_| die("--exit-after SECS")));
            }
            "--size" => {
                size = match val("--size").as_str() {
                    "points" => SizeMode::Points(1.0),
                    "pixels" => SizeMode::Pixels,
                    f => SizeMode::Points(f.parse::<f32>().ok().filter(|v| v.is_finite() && *v > 0.0 && *v <= 16.0).unwrap_or_else(|| die("--size points|pixels|<factor up to 16>"))),
                }
            }
            "-h" | "--help" => {
                println!("{USAGE}");
                std::process::exit(0);
            }
            _ if x.starts_with('-') => die(&format!("unknown option {x}\n{USAGE}")),
            _ => dev = Some(x.into()),
        }
    }
    let home = std::env::var("HOME").unwrap_or_default();
    let dev = dev
        .or_else(|| std::env::var_os("ISIM_DEVICE").map(PathBuf::from))
        .or_else(|| std::env::var_os("ISIM_WORK").map(|w| PathBuf::from(w).join("devices/iphone")))
        .unwrap_or_else(|| PathBuf::from(home).join("isim-native/devices/iphone"));
    let env = sim_env(&dev);
    let get = |k: &str| env.iter().find(|(n, _)| n == k).map(|(_, v)| v.clone());
    // sim.env's paths are the guest's: Darling's /Volumes/SystemRoot is the host's /, and /opt/isim/dev is `dev`
    let host = |v: String| {
        let s = v.strip_prefix("/Volumes/SystemRoot").unwrap_or(&v);
        if let Some(rest) = s.strip_prefix("/opt/isim/dev/") {
            dev.join(rest)
        } else if s == "/opt/isim/dev" {
            dev.clone()
        } else {
            PathBuf::from(s)
        }
    };
    let ring = ring.or_else(|| get("SIMFB_RING_LINUX").map(host)).or_else(|| get("SIMFB_RING").map(host)).unwrap_or_else(|| dev.join("simfb.ring"));
    let dmabuf = dmabuf_p.or_else(|| get("SIMFB_DMABUF_SOCK").map(host)).unwrap_or_else(|| dev.join("simfb.dmabuf.sock"));
    let hidp = hidp.or_else(|| get("SIMHID_SOCKET").map(host)).unwrap_or_else(|| dev.join("data/simhid.sock"));
    let data = hidp.parent().map(Path::to_path_buf).unwrap_or_else(|| dev.join("data"));
    let num = |k: &str| get(k).and_then(|v| v.parse::<f32>().ok());
    let panel = (num("SIMULATOR_MAINSCREEN_WIDTH").unwrap_or(1206.0) as u32, num("SIMULATOR_MAINSCREEN_HEIGHT").unwrap_or(2622.0) as u32);
    let dev_scale = num("SIMULATOR_MAINSCREEN_SCALE").unwrap_or(3.0).max(1.0);
    let name = dev.file_name().map(|n| n.to_string_lossy().into_owned()).unwrap_or_else(|| "device".into());
    let default_title = {
        let model = get("SIMULATOR_MODEL_IDENTIFIER").unwrap_or_default();
        let ver = get("SIMULATOR_RUNTIME_VERSION").unwrap_or_default();
        let pretty = match model.as_str() {
            "iPhone18,1" => "iPhone 17 Pro".to_string(),
            "iPhone18,2" => "iPhone 17 Pro Max".to_string(),
            "iPhone17,1" => "iPhone 16 Pro".to_string(),
            "iPhone17,2" => "iPhone 16 Pro Max".to_string(),
            "" => format!("isim - {name}"),
            other => other.to_string(),
        };
        if ver.is_empty() { pretty } else { format!("{pretty} · iOS {ver}") }
    };
    Args { title: title.unwrap_or(default_title), dev, ring, dmabuf, force_shm, no_dmabuf, hid: hidp, data, bezel, pad, ssd, size, fullscreen, stats, trace_present, exit_after, panel, dev_scale }
}

fn die(m: &str) -> ! {
    eprintln!("isim-view: {m}");
    std::process::exit(2)
}

fn now_ns(clock: libc::clockid_t) -> u64 {
    let mut t = libc::timespec { tv_sec: 0, tv_nsec: 0 };
    // SAFETY: plain clock read
    unsafe { libc::clock_gettime(clock, &mut t) };
    t.tv_sec as u64 * 1_000_000_000 + t.tv_nsec as u64
}

/// A memfd with `bytes`, for small buffers of our own (the background pixel, the frame)
fn memfd_with(name: &str, bytes: &[u8]) -> OwnedFd {
    let cname = std::ffi::CString::new(name).unwrap();
    // SAFETY: a new anonymous file, written then handed to the compositor
    unsafe {
        let fd = libc::memfd_create(cname.as_ptr(), libc::MFD_CLOEXEC);
        assert!(fd >= 0, "memfd_create");
        let mut off = 0;
        while off < bytes.len() {
            let n = libc::write(fd, bytes[off..].as_ptr() as *const libc::c_void, bytes.len() - off);
            assert!(n > 0, "memfd write");
            off += n as usize;
        }
        OwnedFd::from_raw_fd(fd)
    }
}

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
enum Surf {
    Root,
    Screen,
    Other,
}

#[derive(Clone, Copy)]
enum Cb {
    Screen,
}

struct SlotBuf {
    buf: WlBuffer,
    key: (u32, u32, u32),
}

/// What the pointer's left button is doing
#[derive(Clone, Copy, PartialEq)]
enum Drag {
    None,
    Touch,
    Pinch,
    Button(&'static str),
}

struct DmabufEntry {
    buf: Option<WlBuffer>,
    sid: u32,
    hold: dmabuf::Hold,
    /// none: shared memory, whose buffer needs no answer
    params: Option<ZwpLinuxBufferParamsV1>,
    w: u32,
    h: u32,
    stride: u32,
}

impl Drop for DmabufEntry {
    fn drop(&mut self) {
        if let Some(buf) = self.buf.take() {
            buf.destroy();
        }
    }
}

// Keep the same FIFO as simfb's dmabuf_push_client. Once a surface falls out,
// simfb sends its fd again before using it, so we can release its wl_buffer.
const SURFACE_HISTORY: usize = 16;

/// How a frame's pixels reach the compositor, as the log names it: the surface as a dma-buf, the surface as shared memory,
/// or simfb's copy of it in the ring.
const DMABUF: &str = "dmabuf";
const MEMFD: &str = "memfd";
const RING: &str = "shm";
const DRM_FORMAT_XRGB8888: u32 = 0x3432_5258;

#[derive(Default)]
struct Samples(VecDeque<f64>);

impl Samples {
    fn push(&mut self, ms: f64) {
        if self.0.len() == 8192 {
            self.0.pop_front();
        }
        self.0.push_back(ms);
    }
}

struct Stats {
    on: bool,
    frames: u64,
    dmabuf_frames: u64,
    memfd_frames: u64,
    shm_frames: u64,
    republish_skipped: u64,
    releases: u64,
    releases_skipped: u64,
    damage_px: u64,
    total_px: u64,
    presented: u64,
    present_refresh_ns: u32,
    last_presented_ns: Option<u64>,
    present_intervals_ms: Samples,
    last_input: Option<(Instant, u64, &'static str)>,
    input_lat: Samples,
    input_present: Samples,
    submit_to_publish: Samples,
    pub_to_commit: Samples,
    commit_to_present: Samples,
    clock: u32,
    started: Instant,
}

type LayoutKey = ((i32, i32), (u32, u32), u32, bool, u32, bool);

struct App {
    args: Args,
    qh: QueueHandle<App>,
    compositor: WlCompositor,
    shm: WlShm,
    linux_dmabuf: Option<ZwpLinuxDmabufV1>,
    viewporter: WpViewporter,
    presentation: Option<WpPresentation>,
    cursor_mgr: Option<WpCursorShapeManagerV1>,
    ddm: Option<WlDataDeviceManager>,
    seat: Option<WlSeat>,
    pointer: Option<WlPointer>,
    cursor_dev: Option<WpCursorShapeDeviceV1>,
    keyboard: Option<WlKeyboard>,
    touch: Option<WlTouch>,
    data_device: Option<WlDataDevice>,
    selection: Option<(WlDataOffer, bool)>,
    offers: Vec<(WlDataOffer, bool)>,

    root: WlSurface,
    root_vp: WpViewport,
    toplevel: XdgToplevel,
    deco: Option<ZxdgToplevelDecorationV1>,
    xdg_surface: XdgSurface,
    screen: WlSurface,
    screen_sub: WlSubsurface,
    screen_vp: WpViewport,
    overlay: Option<(WlSurface, WlSubsurface, WpViewport, Option<WlBuffer>)>,
    _frac: Option<WpFractionalScaleV1>,
    black: WlBuffer,
    clear: WlBuffer,

    configured: bool,
    cfg_size: (i32, i32),
    win: (i32, i32),
    fullscreen: bool,
    floating: bool,
    suspended: bool,
    scale120: u32,
    rot: u32,
    bezel: bool,
    screen_rect: Rect,
    body_rect: Rect,
    titlebar_rect: Rect,
    tb_close: Rect,
    tb_home: Rect,
    tb_rotate: Rect,
    buttons: Vec<(Rect, &'static str)>,
    layout_key: Option<LayoutKey>,
    want_size: Option<(i32, i32)>,

    ring: Option<Arc<Ring>>,
    waiter: Option<Waiter>,
    pool: Option<WlShmPool>,
    slots: Vec<Option<SlotBuf>>,
    shown: Option<(usize, u64)>,
    dmabuf_disabled: bool,
    dmabuf_client: Option<dmabuf::Client>,
    dmabuf_surfaces: VecDeque<DmabufEntry>,
    dmabuf_pending: Option<dmabuf::FrameMsg>,
    dmabuf_shown_seq: u64,
    panel: (u32, u32),
    frame_pending: bool,
    dirty: bool,
    last_done: Instant,
    last_input_at: Instant,

    hid: hid::Hid,
    keys_down: HashSet<u32>,
    swallowed: HashSet<u32>,
    held_buttons: Vec<(u32, &'static str)>,
    ctrl: u8,
    shift: u8,
    alt: u8,
    /// the compositor's depressed modifiers (xkb's usual order: Shift 1, Control 4, Mod1 8), for keyboards whose
    /// modifier keys we never see as keys (virtual keyboards, sticky keys)
    mods: u32,
    ptr_surf: Surf,
    ptr: (f64, f64),
    ptr_moved: bool,
    ptr_enter_serial: u32,
    ptr_cursor: Option<wp_cursor_shape_device_v1::Shape>,
    drag: Drag,
    contact: Option<(i32, Surf)>,
    touch_moved: bool,
    touch_pos: (f64, f64),
    wheel: (f64, f64),
    wheel_px: (f64, f64),
    wheel_discrete: bool,
    wheel_finger: bool,
    wheel_stop: bool,

    stats: Stats,
    quit: bool,
}

impl App {
    fn upright_panel(&self) -> (f32, f32) {
        let (w, h) = (self.panel.0 as f32, self.panel.1 as f32);
        if self.rot % 180 == 90 { (h, w) } else { (w, h) }
    }

    /// Outer transparent padding (logical pixels) around the phone body + buttons (for drop shadow and breathing room).
    fn outer_pad(&self) -> f32 {
        if self.bezel && !self.fullscreen { self.args.pad } else { 0.0 }
    }

    /// Floating Simulator.app titlebar height + gap above the phone frame (logical pixels).
    fn titlebar_reserve(&self) -> (f32, f32) {
        if self.bezel && !self.fullscreen && !self.args.ssd { (34.0, 8.0) } else { (0.0, 0.0) }
    }

    /// iPhone 17 Pro (`HasThinBezel`) bezel dimensions in panel pixels: (glass, rail, button_protrusion).
    fn bezel_dims(&self, uw: f32, uh: f32) -> (f32, f32, f32) {
        let short = uw.min(uh);
        (0.0336 * short, 0.0137 * short, 0.0105 * short)
    }

    /// The window's wanted size in logical pixels for a size mode
    fn size_for(&self, m: SizeMode) -> (i32, i32) {
        let (uw, uh) = self.upright_panel();
        let k = match m {
            SizeMode::Points(f) => f / self.args.dev_scale,
            SizeMode::Pixels => 120.0 / self.scale120.max(1) as f32,
        };
        let (bx, by) = if self.bezel { self.bezel_margins(uw, uh) } else { (0.0, 0.0) };
        let pad = self.outer_pad();
        let (tbh, tbg) = self.titlebar_reserve();
        (((uw + 2.0 * bx) * k + 2.0 * pad).round() as i32, ((uh + 2.0 * by) * k + 2.0 * pad + tbh + tbg).round() as i32)
    }

    /// The frame around an upright screen of uw x uh (panel pixels): (x, y) margins, the side buttons included
    fn bezel_margins(&self, uw: f32, uh: f32) -> (f32, f32) {
        let (glass, rail, btn) = self.bezel_dims(uw, uh);
        let b = glass + rail;
        if self.rot % 180 == 90 { (b, b + btn) } else { (b + btn, b) }
    }

    fn sync_decoration(&self) {
        if let Some(d) = &self.deco {
            let mode = if self.bezel && !self.args.ssd && !self.fullscreen {
                zxdg_toplevel_decoration_v1::Mode::ClientSide
            } else {
                zxdg_toplevel_decoration_v1::Mode::ServerSide
            };
            d.set_mode(mode);
        }
    }

    /// Places the screen (and the frame) in the window; commits the root when anything moved
    fn layout(&mut self) {
        if !self.configured {
            return;
        }
        let key = (self.win, self.panel, self.rot, self.bezel, self.scale120, self.fullscreen);
        if self.layout_key == Some(key) {
            return;
        }
        self.layout_key = Some(key);
        let (ww, wh) = (self.win.0.max(1) as f32, self.win.1.max(1) as f32);
        let (uw, uh) = self.upright_panel();
        let (bx, by) = if self.bezel { self.bezel_margins(uw, uh) } else { (0.0, 0.0) };
        let pad = self.outer_pad().min((ww * 0.15).min(wh * 0.15));
        let (tbh, tbg) = self.titlebar_reserve();
        let top_extra = tbh + tbg;
        let avail_w = (ww - 2.0 * pad).max(1.0);
        let avail_h = (wh - 2.0 * pad - top_extra).max(1.0);
        let k = (avail_w / (uw + 2.0 * bx)).min(avail_h / (uh + 2.0 * by));
        let (sw, sh) = ((uw * k).round().max(1.0), (uh * k).round().max(1.0));
        let (glass, rail, _) = self.bezel_dims(uw, uh);
        let bezel_px = if self.bezel { (glass + rail) * k } else { 0.0 };
        let body_h = sh + 2.0 * bezel_px;
        let total_h = body_h + top_extra;
        let top_y = ((wh - total_h) / 2.0).round();
        let sx = ((ww - sw) / 2.0).round();
        let sy = (top_y + top_extra + bezel_px).round();
        self.screen_rect = Rect { x: sx, y: sy, w: sw, h: sh };
        self.body_rect = self.screen_rect.grow(bezel_px);
        if tbh > 0.0 {
            let tbw = self.body_rect.w.max(160.0).min(ww - 2.0 * pad);
            let tbx = ((ww - tbw) / 2.0).round();
            let tby = (self.body_rect.y - tbg - tbh).round().max(pad * 0.5);
            self.titlebar_rect = Rect { x: tbx, y: tby, w: tbw, h: tbh };
            let dot = 12.0f32;
            let icon = 18.0f32;
            self.tb_close = Rect { x: tbx + 10.0, y: tby + (tbh - dot) * 0.5, w: dot, h: dot };
            self.tb_rotate = Rect { x: tbx + tbw - 8.0 - icon, y: tby + (tbh - icon) * 0.5, w: icon, h: icon };
            self.tb_home = Rect { x: self.tb_rotate.x - 6.0 - icon, y: tby + (tbh - icon) * 0.5, w: icon, h: icon };
        } else {
            self.titlebar_rect = Rect::default();
            self.tb_close = Rect::default();
            self.tb_home = Rect::default();
            self.tb_rotate = Rect::default();
        }

        // root: transparent outside fullscreen so the phone floats cleanly over the desktop; black letterbox in fullscreen
        if self.fullscreen {
            self.root.attach(Some(&self.black), 0, 0);
            let opaque = self.compositor.create_region(&self.qh, ());
            opaque.add(0, 0, self.win.0, self.win.1);
            self.root.set_opaque_region(Some(&opaque));
            opaque.destroy();
        } else {
            self.root.attach(Some(&self.clear), 0, 0);
            self.root.set_opaque_region(None);
        }
        self.root_vp.set_destination(self.win.0.max(1), self.win.1.max(1));
        self.root.damage_buffer(0, 0, 1, 1);

        self.screen_sub.set_position(sx as i32, sy as i32);
        self.screen_vp.set_destination(sw as i32, sh as i32);
        let transform = match self.rot % 360 {
            90 => wayland_client::protocol::wl_output::Transform::_270,
            180 => wayland_client::protocol::wl_output::Transform::_180,
            270 => wayland_client::protocol::wl_output::Transform::_90,
            _ => wayland_client::protocol::wl_output::Transform::Normal,
        };
        self.screen.set_buffer_transform(transform);
        if self.bezel {
            // Let the compositor blend the rounded overlay over the screen's corners cleanly
            self.screen.set_opaque_region(None);
        } else {
            let op = self.compositor.create_region(&self.qh, ());
            op.add(0, 0, sw as i32, sh as i32);
            self.screen.set_opaque_region(Some(&op));
            op.destroy();
        }
        // the screen's own state (viewport, transform) applies at its commit; re-commit the frame shown
        self.screen.commit();

        self.buttons.clear();
        if self.bezel {
            self.draw_frame(k, pad);
        } else if let Some((s, sub, vp, b)) = self.overlay.take() {
            if let Some(b) = b {
                b.destroy();
            }
            vp.destroy();
            sub.destroy();
            s.destroy();
        }
        self.root.commit();
    }

    /// Simulator.app-style iPhone 17 Pro device frame over the screen, at the window's scale
    fn draw_frame(&mut self, k: f32, pad: f32) {
        let (pw, ph) = (self.panel.0 as f32, self.panel.1 as f32);
        let (glass, rail, bt) = self.bezel_dims(pw, ph);
        let m = glass + rail;
        // Buttons on a portrait panel (panel pixels relative to the screen's top left):
        // left: Action, Volume Up, Volume Down; right: Side (Lock)
        let portrait: [(f32, f32, f32, f32, &'static str); 4] = [
            (-m - bt, 0.175 * ph, bt + 3.0, 0.036 * ph, "action"),
            (-m - bt, 0.242 * ph, bt + 3.0, 0.068 * ph, "volup"),
            (-m - bt, 0.326 * ph, bt + 3.0, 0.068 * ph, "voldown"),
            (pw + m - 3.0, 0.275 * ph, bt + 3.0, 0.102 * ph, "lock"),
        ];
        // Subtle matte antenna band breaks across the titanium rails
        let ant_h = 0.011 * pw.min(ph);
        let portrait_antennas: [(f32, f32, f32, f32); 4] = [
            (-m - 1.0, 0.088 * ph, rail + 2.0, ant_h),
            (pw + glass - 1.0, 0.088 * ph, rail + 2.0, ant_h),
            (-m - 1.0, 0.912 * ph - ant_h, rail + 2.0, ant_h),
            (pw + glass - 1.0, 0.912 * ph - ant_h, rail + 2.0, ant_h),
        ];
        // Earpiece speaker micro-slit centered in the top black glass bezel
        let sp_w = 0.115 * pw;
        let sp_h = (0.0055 * pw).max(3.0);
        let portrait_speaker = ((pw - sp_w) * 0.5, -glass * 0.62 - sp_h * 0.5, sp_w, sp_h);

        let turn = |x: f32, y: f32| -> (f32, f32) {
            match self.rot % 360 {
                90 => (y, pw - x),
                180 => (pw - x, ph - y),
                270 => (ph - y, x),
                _ => (x, y),
            }
        };
        let s = self.screen_rect;
        let map_rect = |x: f32, y: f32, w: f32, h: f32| -> Rect {
            let (ax, ay) = turn(x, y);
            let (bx2, by2) = turn(x + w, y + h);
            Rect { x: ax.min(bx2) * k + s.x, y: ay.min(by2) * k + s.y, w: (bx2 - ax).abs() * k, h: (by2 - ay).abs() * k }
        };
        for (x, y, w, h, name) in portrait {
            self.buttons.push((map_rect(x, y, w, h), name));
        }
        let sc = self.scale120.max(120) as f32 / 120.0;
        let (bw, bh) = (((self.win.0 as f32) * sc).ceil() as u32, ((self.win.1 as f32) * sc).ceil() as u32);
        // iPhone 17 Pro (`iPhone18,1`) display corner radius is 62 pt on 402 pt width = 0.15423
        let corner = (62.0 / 402.0) * s.w.min(s.h) * sc;
        let shadow_blur = if !self.fullscreen && pad >= 6.0 { (pad * 0.72 * sc).min(24.0 * sc) } else { 0.0 };
        let shadow_y = if shadow_blur > 0.0 { (pad * 0.18 * sc).min(6.0 * sc) } else { 0.0 };
        let frame = draw::Frame {
            screen: s.scale(sc),
            corner,
            glass: glass * k * sc,
            rail: rail * k * sc,
            shadow_blur,
            shadow_y,
            buttons: self.buttons.iter().map(|(r, _)| r.scale(sc)).collect(),
            antennas: portrait_antennas.iter().map(|&(x, y, w, h)| map_rect(x, y, w, h).scale(sc)).collect(),
            speaker: Some(map_rect(portrait_speaker.0, portrait_speaker.1, portrait_speaker.2, portrait_speaker.3).scale(sc)),
            titlebar: (self.titlebar_rect.h > 0.0).then(|| draw::Titlebar {
                rect: self.titlebar_rect.scale(sc),
                title: self.args.title.clone(),
                close: self.tb_close.scale(sc),
                home: self.tb_home.scale(sc),
                rotate: self.tb_rotate.scale(sc),
                scale: sc,
            }),
        };
        let px = draw::draw(bw, bh, &frame);
        // SAFETY: viewing the u32 words as bytes
        let bytes = unsafe { std::slice::from_raw_parts(px.as_ptr() as *const u8, px.len() * 4) };
        let fd = memfd_with("isim-view-frame", bytes);
        let pool = self.shm.create_pool(fd.as_fd(), bytes.len() as i32, &self.qh, ());
        let buf = pool.create_buffer(0, bw as i32, bh as i32, bw as i32 * 4, wl_shm::Format::Argb8888, &self.qh, ());
        pool.destroy();
        if self.overlay.is_none() {
            let s = self.compositor.create_surface(&self.qh, Surf::Other);
            let sub = self.subcompositor().get_subsurface(&s, &self.root, &self.qh, ());
            sub.place_above(&self.screen);
            sub.set_desync();
            let vp = self.viewporter.get_viewport(&s, &self.qh, ());
            let empty = self.compositor.create_region(&self.qh, ());
            s.set_input_region(Some(&empty));
            empty.destroy();
            self.overlay = Some((s, sub, vp, None));
        }
        let (s, _, vp, old) = self.overlay.as_mut().unwrap();
        s.attach(Some(&buf), 0, 0);
        vp.set_destination(self.win.0.max(1), self.win.1.max(1));
        s.damage_buffer(0, 0, bw as i32, bh as i32);
        s.commit();
        if let Some(o) = old.replace(buf) {
            o.destroy();
        }
    }

    fn subcompositor(&self) -> &WlSubcompositor {
        SUBCOMP.get().expect("subcompositor")
    }

    // --- the ring ---------------------------------------------------------------------------------------------

    /// (Re)opens the ring when its file is new; false when there is none (the device is not booted)
    fn check_ring(&mut self, efd: i32) -> bool {
        use std::os::unix::fs::MetadataExt;
        let st = std::fs::metadata(&self.args.ring).ok();
        let key = st.as_ref().map(|s| (s.dev(), s.ino(), s.len()));
        if let (Some(r), Some(k)) = (&self.ring, key) {
            if (r.ino.0, r.ino.1, r.len as u64) == k {
                return true;
            }
        }
        self.drop_ring();
        if key.is_none() {
            return false;
        }
        match Ring::open(&self.args.ring) {
            Ok(r) => {
                let r = Arc::new(r);
                if self.args.stats {
                    eprintln!("isim-view: ring {} v{} {} slots of {} bytes", self.args.ring.display(), r.version, r.nslots, r.slot_bytes);
                }
                let (w, h) = r.size();
                if w > 0 && h > 0 {
                    self.panel = (w, h);
                }
                let pool = self.shm.create_pool(r.file.as_fd(), r.len.min(i32::MAX as usize) as i32, &self.qh, ());
                self.pool = Some(pool);
                self.slots = (0..r.nslots).map(|_| None).collect();
                if !self.dmabuf_active() {
                    self.waiter = Some(Waiter::start(r.clone(), efd));
                    r.stamp(Duration::from_secs(3));
                }
                self.ring = Some(r);
                self.layout();
                self.dirty = true;
                true
            }
            Err(e) => {
                eprintln!("isim-view: {}: {e}", self.args.ring.display());
                false
            }
        }
    }

    fn drop_ring(&mut self) {
        self.waiter = None;
        for s in self.slots.drain(..).flatten() {
            s.buf.destroy();
        }
        if let Some(p) = self.pool.take() {
            p.destroy();
        }
        self.ring = None;
        self.shown = None;
    }

    fn slot_buffer(&mut self, s: &Slot) -> WlBuffer {
        let key = (s.w, s.h, s.stride);
        if let Some(Some(b)) = self.slots.get(s.idx) {
            if b.key == key {
                return b.buf.clone();
            }
        }
        let off = self.ring.as_ref().unwrap().slot_offset(s.idx) as i32;
        let buf = self.pool.as_ref().unwrap().create_buffer(off, s.w as i32, s.h as i32, s.stride as i32, wl_shm::Format::Xrgb8888, &self.qh, ());
        if let Some(Some(old)) = self.slots.get_mut(s.idx).map(|o| o.take()) {
            old.buf.destroy();
        }
        self.slots[s.idx] = Some(SlotBuf { buf: buf.clone(), key });
        buf
    }

    /// Tells simfb that `sid` is free as of FRAME `seq`; a dead socket falls back to wl_shm at the next readable.
    fn send_release(&mut self, sid: u32, seq: u64) {
        self.stats.releases += 1;
        if let Some(c) = &mut self.dmabuf_client {
            if let Err(e) = c.send(dmabuf::OP_RELEASE, sid, seq) {
                if self.args.stats {
                    eprintln!("isim-view: dma-buf release of surface {sid} failed ({e})");
                }
            }
        }
    }

    fn dmabuf_active(&self) -> bool {
        self.dmabuf_client.is_some() && !self.dmabuf_disabled
    }

    fn try_connect_dmabuf(&mut self) -> bool {
        if self.dmabuf_disabled || self.args.force_shm {
            return false;
        }
        if self.dmabuf_client.is_some() {
            return true;
        }
        match dmabuf::Client::connect(&self.args.dmabuf).and_then(|mut c| {
            c.send(dmabuf::OP_HELLO, 0, dmabuf::HELLO_RELEASES)?;
            Ok(c)
        }) {
            Ok(c) => {
                if self.args.stats {
                    eprintln!("isim-view: connected {} {}", if self.linux_dmabuf.is_some() { "zero-copy dma-buf" } else { "shared-memory" }, self.args.dmabuf.display());
                }
                self.dmabuf_client = Some(c);
                // Stop shm waiter so simfb does not copy 12 MB frames into simfb.ring while dma-buf is active
                self.waiter = None;
                true
            }
            Err(_) => false,
        }
    }

    fn reset_dmabuf(&mut self) {
        if let Some(c) = &mut self.dmabuf_client {
            let pending = self.dmabuf_pending.take();
            if let Some(seq) = pending.and_then(|f| skip_hold(&mut self.dmabuf_surfaces, &f)) {
                let _ = c.send(dmabuf::OP_RELEASE, pending.unwrap().sid, seq);
            }
            for e in &mut self.dmabuf_surfaces {
                if let Some(seq) = e.hold.end() {
                    let _ = c.send(dmabuf::OP_RELEASE, e.sid, seq);
                }
            }
        }
        self.dmabuf_client = None;
        self.dmabuf_pending = None;
        self.dmabuf_surfaces.clear();
        self.dmabuf_shown_seq = 0;
        self.shown = None;
    }

    fn drop_dmabuf(&mut self, disable: bool, efd: i32) {
        self.reset_dmabuf();
        if disable {
            self.dmabuf_disabled = true;
        }
        // Open ring and resume wl_shm waiter immediately so screen updates never stall
        if self.ring.is_none() {
            self.check_ring(efd);
        } else if let Some(r) = &self.ring {
            if self.waiter.is_none() {
                self.waiter = Some(Waiter::start(r.clone(), efd));
                r.stamp(Duration::from_secs(3));
            }
        }
    }

    fn handle_dmabuf_ready(&mut self, efd: i32) {
        let Some(client) = &mut self.dmabuf_client else { return };
        if client.flush().is_err() {
            self.drop_dmabuf(false, efd);
            self.dirty = true;
            return;
        }
        loop {
            let ev = match client.next_event() {
                Ok(Some(ev)) => ev,
                Ok(None) => return,
                Err(e) => {
                    if self.args.stats {
                        eprintln!("isim-view: dma-buf closed ({e}), waiting for reconnect / falling back to shm");
                    }
                    self.drop_dmabuf(false, efd);
                    self.dirty = true;
                    return;
                }
            };
            match ev {
                dmabuf::Event::Surface(sm) => {
                    let import = match &self.linux_dmabuf {
                        Some(ld) => dmabuf::export_dmabuf(sm.memfd.as_raw_fd(), sm.offset, sm.alloc_size, sm.stride, sm.h).map(|(fd, plane_off)| {
                            let params = ld.create_params(&self.qh, sm.sid);
                            params.add(fd.as_fd(), 0, plane_off, sm.stride, 0, 0);
                            params.create(sm.w as i32, sm.h as i32, sm.fourcc, DmabufFlags::empty());
                            (Some(params), None)
                        }),
                        // the one format simfb exports, by wl_shm's name for it
                        None if sm.fourcc != DRM_FORMAT_XRGB8888 => Err(format!("format {:#x}", sm.fourcc)),
                        None => dmabuf::shareable(sm.memfd.as_raw_fd(), sm.offset, sm.stride, sm.h).map(|size| {
                            let pool = self.shm.create_pool(sm.memfd.as_fd(), size, &self.qh, ());
                            let buf = pool.create_buffer(sm.offset as i32, sm.w as i32, sm.h as i32, sm.stride as i32, wl_shm::Format::Xrgb8888, &self.qh, ());
                            pool.destroy();
                            (None, Some(buf))
                        }),
                    };
                    match import {
                        Ok((params, buf)) => {
                            if self.dmabuf_surfaces.len() == SURFACE_HISTORY {
                                // its wl_buffer goes with it: simfb may reuse the surface
                                if let Some(seq) = self.dmabuf_surfaces.pop_front().and_then(|mut e| e.hold.end().map(|s| (e.sid, s))) {
                                    self.stats.releases += 1;
                                    if client.send(dmabuf::OP_RELEASE, seq.0, seq.1).is_err() {
                                        self.drop_dmabuf(false, efd);
                                        self.dirty = true;
                                        return;
                                    }
                                }
                            }
                            self.dmabuf_surfaces.push_back(DmabufEntry {
                                sid: sm.sid, params, buf, hold: Default::default(), w: sm.w, h: sm.h, stride: sm.stride,
                            });
                        }
                        Err(err) => {
                            eprintln!("isim-view: surface import failed ({err}); falling back to wl_shm");
                            self.drop_dmabuf(true, efd);
                            self.dirty = true;
                            return;
                        }
                    }
                }
                dmabuf::Event::Frame(fm) => {
                    if let Some(old) = self.dmabuf_pending.replace(fm) {
                        if let Some(seq) = skip_hold(&mut self.dmabuf_surfaces, &old) {
                            self.stats.releases += 1;
                            self.stats.releases_skipped += 1;
                            if client.send(dmabuf::OP_RELEASE, old.sid, seq).is_err() {
                                self.drop_dmabuf(false, efd);
                                self.dirty = true;
                                return;
                            }
                        }
                    }
                    self.dirty = true;
                }
            }
        }
    }

    fn record_commit_stats(&mut self, seq: u64, t_ns: u64, age_us: u32, dmg: (i32, i32, i32, i32), (w, h): (u32, u32), source: &'static str) -> Option<f64> {
        if !self.stats.on { return None; }
        let commit_rt = now_ns(libc::CLOCK_REALTIME);
        self.stats.frames += 1;
        match source {
            DMABUF => self.stats.dmabuf_frames += 1,
            MEMFD => self.stats.memfd_frames += 1,
            _ => self.stats.shm_frames += 1,
        }
        self.stats.damage_px += (dmg.2.max(0) as u64) * (dmg.3.max(0) as u64);
        self.stats.total_px += (w as u64) * (h as u64);
        self.stats.pub_to_commit.push((commit_rt.saturating_sub(t_ns)) as f64 / 1e6);
        if age_us > 0 {
            self.stats.submit_to_publish.push(f64::from(age_us) / 1000.0);
        }
        // A frame already queued at input time is not a response to this input.
        let mut input_ms = None;
        if let Some((t, input_rt, what)) = self.stats.last_input {
            if t_ns.saturating_sub(u64::from(age_us) * 1000) >= input_rt {
                self.stats.last_input = None;
                let ms = t.elapsed().as_secs_f64() * 1e3;
                self.stats.input_lat.push(ms);
                input_ms = Some(ms);
                eprintln!("isim-view: {what} -> frame {seq} committed after {ms:.1} ms");
            }
        }
        input_ms
    }

    /// Asks the compositor when the frame about to be committed is shown: for simfb, which is told of its FRAMEs
    /// (`sid`; the ring has no way back), and for the statistics.
    fn ask_when_shown(&self, sid: Option<u32>, seq: u64, t_ns: u64, input_ms: Option<f64>, source: &'static str) {
        let Some(p) = &self.presentation else { return };
        if sid.is_none() && !self.stats.on { return; }
        let committed = now_ns(self.stats.clock as libc::clockid_t);
        let after = now_ns(libc::CLOCK_REALTIME).checked_sub(t_ns);
        let _ = p.feedback(&self.screen, &self.qh, Feedback { committed, after, sid, input_ms, seq, source });
    }

    /// The refresh at `t`, one every `refresh` ns, was the first to show the frame.
    fn tell_shown(&mut self, f: &Feedback, t: u64, refresh: u32) {
        let (Some(sid), Some(after), Some(shown)) = (f.sid, f.after, t.checked_sub(f.committed)) else { return };
        let Ok(commit) = u32::try_from(after) else { return };
        // (a frame of the connection before counts for nothing)
        if refresh == 0 || f.seq > self.dmabuf_shown_seq { return; }
        if let Some(c) = &mut self.dmabuf_client {
            let _ = c.send_msg(&dmabuf::shown(sid, f.seq, after + shown, commit, refresh)); // a dead socket shows at the next readable
        }
    }

    /// Shows the newest frame (zero-copy dma-buf if active, else wl_shm ring with partial damage)
    fn present(&mut self) {
        if let Some(fm) = self.dmabuf_pending {
            if fm.seq == self.dmabuf_shown_seq {
                self.dmabuf_pending = None;
                if let Some(seq) = skip_hold(&mut self.dmabuf_surfaces, &fm) {
                    self.send_release(fm.sid, seq);
                }
                return;
            }
            let entry = self.dmabuf_surfaces.iter_mut().rev().find(|e|
                (e.sid, e.w, e.h, e.stride) == (fm.sid, fm.w, fm.h, fm.stride));
            // Wait for the compositor to acknowledge this import.
            let Some((buf, hold)) = entry.and_then(|e| Some((e.buf.clone()?, &mut e.hold))) else { return };
            hold.attach(fm.seq);
            if (fm.w, fm.h) != self.panel {
                self.panel = (fm.w, fm.h);
                self.layout();
            }
            // Partial damage describes just one transition. Coalesced frames need full damage.
            let dmg = fm.dmg.filter(|_| self.dmabuf_shown_seq != 0 && fm.seq == self.dmabuf_shown_seq.wrapping_add(1))
                .unwrap_or((0, 0, fm.w as i32, fm.h as i32));
            self.screen.attach(Some(&buf), 0, 0);
            self.screen.damage_buffer(dmg.0, dmg.1, dmg.2, dmg.3);
            self.screen.frame(&self.qh, Cb::Screen);
            let source = if self.linux_dmabuf.is_some() { DMABUF } else { MEMFD };
            let input_ms = self.record_commit_stats(fm.seq, fm.time_ns, fm.age_us, dmg, (fm.w, fm.h), source);
            self.ask_when_shown(Some(fm.sid), fm.seq, fm.time_ns, input_ms, source);
            self.screen.commit();
            self.frame_pending = true;
            self.dmabuf_shown_seq = fm.seq;
            self.dmabuf_pending = None;
            return;
        }
        if self.dmabuf_active() && self.dmabuf_shown_seq > 0 {
            return;
        }
        let Some(ring) = self.ring.clone() else { return };
        let Some(s) = ring.current() else { return };
        // A fast producer can lap the viewer and reuse the same slot with new pixels.
        if let Some((idx, seq)) = self.shown {
            if s.is_republish(idx, seq, ring.nslots)
                && self.slots.get(idx).and_then(|b| b.as_ref()).is_some_and(|b| b.key == (s.w, s.h, s.stride))
            {
                self.stats.republish_skipped += 1;
                self.shown = Some((s.idx, s.seq));
                return;
            }
        }
        let dmg = match self.shown {
            Some((prev_idx, prev_seq)) => match ring.diff_rect(prev_idx, prev_seq, &s) {
                Some(r) => r,
                None => {
                    self.stats.republish_skipped += 1;
                    self.shown = Some((s.idx, s.seq));
                    return;
                }
            },
            None => (0, 0, s.w as i32, s.h as i32),
        };
        if (s.w, s.h) != self.panel {
            self.panel = (s.w, s.h);
            self.layout();
        }
        let buf = self.slot_buffer(&s);
        self.screen.attach(Some(&buf), 0, 0);
        self.screen.damage_buffer(dmg.0, dmg.1, dmg.2, dmg.3);
        self.screen.frame(&self.qh, Cb::Screen);
        let input_ms = self.record_commit_stats(s.seq, s.t_ns, s.age_us, dmg, (s.w, s.h), RING);
        self.ask_when_shown(None, s.seq, s.t_ns, input_ms, RING);
        self.screen.commit();
        self.frame_pending = true;
        self.shown = Some((s.idx, s.seq));
        if !self.dmabuf_active() {
            ring.stamp(Duration::from_secs(3));
        }
    }

    fn visible(&self) -> bool {
        !self.suspended && (self.last_done.elapsed() < Duration::from_secs(3) || !self.frame_pending)
    }

    // --- input ------------------------------------------------------------------------------------------------

    fn input_mark(&mut self, what: &'static str) {
        self.last_input_at = Instant::now();
        if self.stats.on {
            self.stats.last_input = Some((self.last_input_at, now_ns(libc::CLOCK_REALTIME), what));
        }
        if !self.dmabuf_active() {
            if let Some(r) = &self.ring {
                r.stamp(Duration::from_secs(3));
            }
        }
    }

    /// Window coordinates -> (upright normalized on the screen, panel normalized)
    fn to_screen(&self, x: f64, y: f64) -> ((f32, f32), (f32, f32)) {
        let s = self.screen_rect;
        let ux = ((x as f32 - s.x) / s.w.max(1.0)).clamp(0.0, 1.0);
        let uy = ((y as f32 - s.y) / s.h.max(1.0)).clamp(0.0, 1.0);
        ((ux, uy), hid::unrotate(ux, uy, self.rot))
    }

    /// Pointer coordinates are the focused surface's: make them the window's
    fn win_pos(&self, surf: Surf, x: f64, y: f64) -> (f64, f64) {
        match surf {
            Surf::Screen => (x + self.screen_rect.x as f64, y + self.screen_rect.y as f64),
            _ => (x, y),
        }
    }

    fn finger_down(&mut self, x: f64, y: f64) {
        let ((ux, uy), (px, py)) = self.to_screen(x, y);
        let (uw, uh) = self.upright_panel();
        let edge = hid::edge_at(ux, uy, uw, uh).map(|e| hid::unrotate_edge(e, self.rot));
        self.input_mark("touch");
        self.hid.touch("down", px, py, edge);
    }

    fn finger(&mut self, phase: &str, x: f64, y: f64) {
        let (_, (px, py)) = self.to_screen(x, y);
        self.hid.touch(phase, px, py, None);
    }

    fn pinch(&mut self, phase: &str, x: f64, y: f64) {
        let ((ux, uy), _) = self.to_screen(x, y);
        let (ox, oy) = (1.0 - ux, 1.0 - uy);
        let a = hid::unrotate(ux, uy, self.rot);
        let b = hid::unrotate(ox, oy, self.rot);
        if phase == "down" {
            self.input_mark("pinch");
        }
        self.hid.touch2(phase, a, b);
    }

    fn in_display(&self, x: f64, y: f64) -> bool {
        if !self.screen_rect.contains(x as f32, y as f32) {
            return false;
        }
        if !self.bezel {
            return true;
        }
        let corner = (62.0 / 402.0) * self.screen_rect.w.min(self.screen_rect.h);
        draw::sd_squircle(x as f32, y as f32, &self.screen_rect, corner) <= 0.0
    }

    fn button_at(&self, x: f64, y: f64) -> Option<&'static str> {
        self.buttons.iter().find(|(r, _)| r.grow(4.0).contains(x as f32, y as f32)).map(|(_, n)| *n)
    }

    /// Outer resize grip in the transparent padding / outer rim around the floating phone chassis.
    fn resize_edge(&self, x: f64, y: f64) -> Option<xdg_toplevel::ResizeEdge> {
        if !self.bezel || self.fullscreen || self.args.ssd {
            return None;
        }
        let (x, y) = (x as f32, y as f32);
        let b = self.body_rect;
        if b.w <= 0.0 || b.h <= 0.0 {
            return None;
        }
        let inner = b.grow(-4.0);
        if inner.contains(x, y) {
            return None;
        }
        let corner = 28.0f32;
        let left = x < b.x + corner;
        let right = x > b.x + b.w - corner;
        let top = y < b.y + corner;
        let bottom = y > b.y + b.h - corner;
        use xdg_toplevel::ResizeEdge;
        match (left, right, top, bottom) {
            (true, _, true, _) => Some(ResizeEdge::TopLeft),
            (_, true, true, _) => Some(ResizeEdge::TopRight),
            (true, _, _, true) => Some(ResizeEdge::BottomLeft),
            (_, true, _, true) => Some(ResizeEdge::BottomRight),
            (true, _, _, _) if x < b.x + 4.0 => Some(ResizeEdge::Left),
            (_, true, _, _) if x > b.x + b.w - 4.0 => Some(ResizeEdge::Right),
            (_, _, true, _) if y < b.y + 4.0 => Some(ResizeEdge::Top),
            (_, _, _, true) if y > b.y + b.h - 4.0 => Some(ResizeEdge::Bottom),
            _ => None,
        }
    }

    fn update_cursor(&mut self) {
        let Some(d) = &self.cursor_dev else { return };
        let (x, y) = self.ptr;
        use wp_cursor_shape_device_v1::Shape;
        let shape = if self.in_display(x, y)
            || self.button_at(x, y).is_some()
            || self.tb_close.grow(3.0).contains(x as f32, y as f32)
            || self.tb_home.grow(3.0).contains(x as f32, y as f32)
            || self.tb_rotate.grow(3.0).contains(x as f32, y as f32)
        {
            Shape::Default
        } else if self.titlebar_rect.contains(x as f32, y as f32) {
            Shape::Grab
        } else if let Some(edge) = self.resize_edge(x, y) {
            use xdg_toplevel::ResizeEdge;
            match edge {
                ResizeEdge::TopLeft | ResizeEdge::BottomRight => Shape::NwseResize,
                ResizeEdge::TopRight | ResizeEdge::BottomLeft => Shape::NeswResize,
                ResizeEdge::Left | ResizeEdge::Right => Shape::EwResize,
                ResizeEdge::Top | ResizeEdge::Bottom => Shape::NsResize,
                _ => Shape::Default,
            }
        } else if self.bezel && !self.fullscreen && self.body_rect.contains(x as f32, y as f32) {
            Shape::Grab
        } else {
            Shape::Default
        };
        if self.ptr_cursor != Some(shape) {
            self.ptr_cursor = Some(shape);
            d.set_shape(self.ptr_enter_serial, shape);
        }
    }

    fn release_all(&mut self) {
        for u in std::mem::take(&mut self.keys_down) {
            self.hid.key(false, u);
        }
        for (_, b) in std::mem::take(&mut self.held_buttons) {
            self.hid.button(b, false);
        }
        self.swallowed.clear();
        self.ctrl = 0;
        self.shift = 0;
        self.alt = 0;
        self.mods = 0;
    }

    fn key(&mut self, code: u32, down: bool) {
        if self.hid.debug {
            eprintln!("isim-view: evdev {code} {} (ctrl {} shift {} mods {:#x})", if down { "down" } else { "up" }, self.ctrl, self.shift, self.mods);
        }
        match code {
            29 | 97 => self.ctrl = if down { self.ctrl.saturating_add(1) } else { self.ctrl.saturating_sub(1) },
            42 | 54 => self.shift = if down { self.shift.saturating_add(1) } else { self.shift.saturating_sub(1) },
            56 | 100 => self.alt = if down { self.alt.saturating_add(1) } else { self.alt.saturating_sub(1) },
            _ => {}
        }
        if !down && self.swallowed.remove(&code) {
            if let Some(i) = self.held_buttons.iter().position(|(c, _)| *c == code) {
                let (_, b) = self.held_buttons.remove(i);
                self.hid.button(b, false);
            }
            return;
        }
        if down && (self.ctrl > 0 || self.mods & 4 != 0) && (self.shift > 0 || self.mods & 1 != 0) && self.chord(code) {
            self.swallowed.insert(code);
            // the chord's Ctrl and Shift went to the phone as they were pressed: let go of them there, so what
            // the chord does (a paste typing, a held button) is not Ctrl+Shift+something on the phone
            for u in [0xe0, 0xe1, 0xe4, 0xe5] {
                if self.keys_down.remove(&u) {
                    self.hid.key(false, u);
                }
            }
            return;
        }
        let u = hid::evdev_to_hid(code);
        if u == 0 {
            return;
        }
        if down {
            if self.keys_down.insert(u) {
                self.input_mark("key");
                self.hid.key(true, u);
            }
        } else if self.keys_down.remove(&u) {
            self.hid.key(false, u);
        }
    }

    /// Ctrl+Shift+<key>: the viewer's own; true when it was one
    fn chord(&mut self, code: u32) -> bool {
        let hold = |s: &mut App, name: &'static str| {
            s.input_mark("button");
            s.hid.button(name, true);
            s.held_buttons.push((code, name));
        };
        match code {
            35 => hold(self, "home"),                     // H
            38 => hold(self, "lock"),                     // L
            103 => hold(self, "volup"),                   // Up
            108 => hold(self, "voldown"),                 // Down
            105 => self.hid.send("rotate left"),          // Left
            106 => self.hid.send("rotate right"),         // Right
            44 => self.hid.send("shake"),                 // Z
            37 => {
                // K: Apple's Toggle Software Keyboard
                self.hid.send("key down 0x1ae 0x0c");
                self.hid.send("key up 0x1ae 0x0c");
            }
            47 => self.paste(),                           // V
            48 => {
                // B
                let zoom = self.zoom();
                self.bezel = !self.bezel;
                self.sync_decoration();
                self.layout_key = None;
                if self.floating {
                    self.want_size = Some(self.size_for(SizeMode::Points(zoom)));
                    self.apply_want_size();
                }
                self.layout();
            }
            33 => {
                // F
                if self.fullscreen { self.toplevel.unset_fullscreen() } else { self.toplevel.set_fullscreen(None) }
            }
            11 => {
                // 0: a screen pixel per output pixel
                self.want_size = Some(self.size_for(SizeMode::Pixels));
                self.apply_want_size();
            }
            2 => {
                // 1: the phone's size in points
                self.want_size = Some(self.size_for(SizeMode::Points(1.0)));
                self.apply_want_size();
            }
            17 => self.quit = true,                       // W
            _ => return false,
        }
        true
    }

    /// A size of our own takes effect while the compositor leaves the size to us (a floating window)
    fn apply_want_size(&mut self) {
        if let Some((w, h)) = self.want_size {
            if self.floating && !self.fullscreen {
                self.win = (w, h);
                self.layout_key = None;
                self.layout();
            }
        }
    }

    /// Ctrl+Shift+V: the host clipboard's text typed on the phone's keyboard (on a thread of its own)
    fn paste(&mut self) {
        let Some((offer, true)) = self.selection.clone() else {
            eprintln!("isim-view: paste: no text on the clipboard");
            return;
        };
        let mut fds = [0i32; 2];
        // SAFETY: a pipe for the transfer
        if unsafe { libc::pipe2(fds.as_mut_ptr(), libc::O_CLOEXEC) } != 0 {
            return;
        }
        // SAFETY: both ends are ours
        let (r, w) = unsafe { (OwnedFd::from_raw_fd(fds[0]), OwnedFd::from_raw_fd(fds[1])) };
        offer.receive("text/plain;charset=utf-8".into(), w.as_fd());
        drop(w);
        let path = self.args.hid.clone();
        std::thread::spawn(move || {
            use std::io::Read;
            let mut s = String::new();
            let _ = std::fs::File::from(r).take(1 << 20).read_to_string(&mut s);
            let skipped = hid::Hid::new(&path).type_text(&s);
            if skipped > 0 {
                eprintln!("isim-view: paste: {skipped} characters have no US key and were left out");
            }
        });
    }

    fn orientation_changed(&mut self) {
        let Ok(o) = std::fs::read_to_string(self.args.data.join("orientation")) else { return };
        if let Some(r) = hid::orientation_rot(&o) {
            if r != self.rot {
                let zoom = self.zoom();
                self.rot = r;
                if self.configured && self.floating && !self.fullscreen {
                    self.win = self.size_for(SizeMode::Points(zoom));
                    self.want_size = Some(self.win);
                }
                self.layout_key = None;
                self.layout();
            }
        }
    }

    /// The window's size now as a factor of the phone's points (kept across a turn)
    fn zoom(&self) -> f32 {
        let (w, h) = self.upright_panel();
        self.args.dev_scale * self.screen_rect.w.max(self.screen_rect.h) / w.max(h)
    }

    fn summary(&self) {
        let mut ru: libc::rusage = unsafe { std::mem::zeroed() };
        // SAFETY: plain getrusage
        unsafe { libc::getrusage(libc::RUSAGE_SELF, &mut ru) };
        let cpu = ru.ru_utime.tv_sec as f64 + ru.ru_utime.tv_usec as f64 / 1e6 + ru.ru_stime.tv_sec as f64 + ru.ru_stime.tv_usec as f64 / 1e6;
        let el = self.stats.started.elapsed().as_secs_f64();
        let med = |samples: &Samples| {
            let v = &samples.0;
            if v.is_empty() {
                return "-".to_string();
            }
            let mut s: Vec<_> = v.iter().copied().collect();
            s.sort_by(|a, b| a.partial_cmp(b).unwrap());
            format!("median {:.1} ms, p95 {:.1} ms, n {}", s[s.len() / 2], s[(s.len() * 95 / 100).min(s.len() - 1)], s.len())
        };
        let dmg_pct = if self.stats.total_px > 0 {
            100.0 * self.stats.damage_px as f64 / self.stats.total_px as f64
        } else {
            0.0
        };
        let used = [(DMABUF, self.stats.dmabuf_frames), (MEMFD, self.stats.memfd_frames), (RING, self.stats.shm_frames)];
        let mode = used.iter().filter(|(_, n)| *n > 0).map(|(name, _)| *name).collect::<Vec<_>>().join("+");
        let mode = if mode.is_empty() { RING } else { &mode };
        let hz_str = if self.stats.present_refresh_ns > 0 {
            format!("{:.1} Hz", 1e9 / self.stats.present_refresh_ns as f64)
        } else {
            "-".to_string()
        };
        let presented = if self.presentation.is_some() {
            format!("{} ({:.1} fps)", self.stats.presented, self.stats.presented as f64 / el.max(1e-9))
        } else {
            "-".to_string()
        };
        eprintln!(
            "isim-view: summary: {:.1} s, mode {mode} (dmabuf {}, memfd {}, shm {}), cpu {:.3} s ({:.2}%), max rss {} KB, frames {}, republishes skipped {}, avg damage {:.1}%, output {hz_str}, presented {presented}",
            el,
            self.stats.dmabuf_frames,
            self.stats.memfd_frames,
            self.stats.shm_frames,
            cpu,
            100.0 * cpu / el.max(1e-9),
            ru.ru_maxrss,
            self.stats.frames,
            self.stats.republish_skipped,
            dmg_pct,
        );
        eprintln!("isim-view: summary: dma-buf releases {} ({} of skipped frames)", self.stats.releases, self.stats.releases_skipped);
        eprintln!("isim-view: summary: swap submit->publish {}", med(&self.stats.submit_to_publish));
        eprintln!("isim-view: summary: input->presented {}", med(&self.stats.input_present));
        eprintln!("isim-view: summary: publish->commit {}", med(&self.stats.pub_to_commit));
        eprintln!("isim-view: summary: commit->presented {}", med(&self.stats.commit_to_present));
        eprintln!("isim-view: summary: present interval {}", med(&self.stats.present_intervals_ms));
        eprintln!("isim-view: summary: input->frame commit {}", med(&self.stats.input_lat));
    }
}

static SUBCOMP: std::sync::OnceLock<WlSubcompositor> = std::sync::OnceLock::new();

// ------------------------------------------------------------------------------------------------------------------
// Wayland events

impl Dispatch<WlRegistry, GlobalListContents> for App {
    fn event(_: &mut Self, _: &WlRegistry, _: <WlRegistry as Proxy>::Event, _: &GlobalListContents, _: &Connection, _: &QueueHandle<Self>) {}
}

delegate_noop!(App: ignore WlCompositor);
delegate_noop!(App: ignore WlSubcompositor);
delegate_noop!(App: ignore WlShm);
delegate_noop!(App: ignore WlShmPool);
delegate_noop!(App: ignore WlRegion);
delegate_noop!(App: ignore WlSubsurface);
delegate_noop!(App: ignore WpViewporter);
delegate_noop!(App: ignore WpViewport);
delegate_noop!(App: ignore WpFractionalScaleManagerV1);
delegate_noop!(App: ignore ZxdgDecorationManagerV1);
delegate_noop!(App: ignore WpCursorShapeManagerV1);
delegate_noop!(App: ignore WpCursorShapeDeviceV1);
delegate_noop!(App: ignore WlDataDeviceManager);

impl Dispatch<WlBuffer, ()> for App {
    fn event(app: &mut Self, buffer: &WlBuffer, ev: wl_buffer::Event, _: &(), _: &Connection, _: &QueueHandle<Self>) {
        if let wl_buffer::Event::Release = ev {
            let held = app.dmabuf_surfaces.iter_mut().find(|e| e.buf.as_ref() == Some(buffer))
                .and_then(|e| Some((e.sid, e.hold.end()?)));
            if let Some((sid, seq)) = held {
                app.send_release(sid, seq);
            }
        }
    }
}

/// A FRAME skipped without being attached: the seq to RELEASE now, unless the compositor still holds the surface's
/// buffer, whose release then carries it.
fn skip_hold(surfaces: &mut VecDeque<DmabufEntry>, fm: &dmabuf::FrameMsg) -> Option<u64> {
    match surfaces.iter_mut().rev().find(|e| (e.sid, e.w, e.h, e.stride) == (fm.sid, fm.w, fm.h, fm.stride)) {
        Some(e) => e.hold.skip(fm.seq),
        None => Some(fm.seq),
    }
}

impl Dispatch<ZwpLinuxDmabufV1, ()> for App {
    fn event(_: &mut Self, _: &ZwpLinuxDmabufV1, _: zwp_linux_dmabuf_v1::Event, _: &(), _: &Connection, _: &QueueHandle<Self>) {}
}

impl Dispatch<ZwpLinuxBufferParamsV1, u32> for App {
    fn event(app: &mut Self, params: &ZwpLinuxBufferParamsV1, ev: zwp_linux_buffer_params_v1::Event, sid: &u32, _: &Connection, _: &QueueHandle<Self>) {
        match ev {
            zwp_linux_buffer_params_v1::Event::Created { buffer } => {
                params.destroy();
                if let Some(entry) = app.dmabuf_surfaces.iter_mut().find(|e| e.params.as_ref() == Some(params)) {
                    if let Some(old) = entry.buf.replace(buffer) {
                        old.destroy();
                    }
                    if app.dmabuf_pending.is_some_and(|f| f.sid == *sid) {
                        app.dirty = true;
                    }
                } else {
                    buffer.destroy();
                }
            }
            zwp_linux_buffer_params_v1::Event::Failed => {
                params.destroy();
                if !app.dmabuf_surfaces.iter().any(|e| e.params.as_ref() == Some(params)) { return; }
                eprintln!("isim-view: compositor rejected dma-buf surface {sid}; falling back to wl_shm");
                app.dmabuf_disabled = true;
                app.reset_dmabuf();
                if let Some(r) = &app.ring {
                    r.stamp(Duration::from_secs(3));
                }
                app.dirty = true;
            }
            _ => {}
        }
    }

    event_created_child!(App, ZwpLinuxBufferParamsV1, [
        zwp_linux_buffer_params_v1::EVT_CREATED_OPCODE => (WlBuffer, ()),
    ]);
}

impl Dispatch<WlSurface, Surf> for App {
    fn event(app: &mut Self, _: &WlSurface, ev: wl_surface::Event, which: &Surf, _: &Connection, _: &QueueHandle<Self>) {
        // compositors without fractional scaling: the integer scale they prefer (wl_surface v6)
        if let (wl_surface::Event::PreferredBufferScale { factor }, Surf::Root) = (ev, which) {
            if app._frac.is_none() && factor > 0 {
                app.scale120 = factor as u32 * 120;
                app.layout_key = None;
                app.layout();
            }
        }
    }
}

impl Dispatch<WpFractionalScaleV1, ()> for App {
    fn event(app: &mut Self, _: &WpFractionalScaleV1, ev: wp_fractional_scale_v1::Event, _: &(), _: &Connection, _: &QueueHandle<Self>) {
        if let wp_fractional_scale_v1::Event::PreferredScale { scale } = ev {
            if scale != app.scale120 {
                app.scale120 = scale;
                app.layout_key = None;
                app.layout();
            }
        }
    }
}

impl Dispatch<WlCallback, Cb> for App {
    fn event(app: &mut Self, _: &WlCallback, ev: wl_callback::Event, _: &Cb, _: &Connection, _: &QueueHandle<Self>) {
        if let wl_callback::Event::Done { .. } = ev {
            app.frame_pending = false;
            app.last_done = Instant::now();
        }
    }
}

impl Dispatch<WpPresentation, ()> for App {
    fn event(app: &mut Self, _: &WpPresentation, ev: wp_presentation::Event, _: &(), _: &Connection, _: &QueueHandle<Self>) {
        if let wp_presentation::Event::ClockId { clk_id } = ev {
            app.stats.clock = clk_id;
        }
    }
}

struct Feedback {
    committed: u64,
    /// ns the commit came after the frame left simfb; none if the clock was set back
    after: Option<u64>,
    sid: Option<u32>,
    input_ms: Option<f64>,
    seq: u64,
    source: &'static str,
}

impl Dispatch<WpPresentationFeedback, Feedback> for App {
    fn event(app: &mut Self, _: &WpPresentationFeedback, ev: wp_presentation_feedback::Event, timing: &Feedback, _: &Connection, _: &QueueHandle<Self>) {
        if let wp_presentation_feedback::Event::Presented { tv_sec_hi, tv_sec_lo, tv_nsec, refresh, seq_hi, seq_lo, flags } = ev {
            let t = ((tv_sec_hi as u64) << 32 | tv_sec_lo as u64) * 1_000_000_000 + tv_nsec as u64;
            // A variable-refresh compositor may report no fixed output period.
            app.tell_shown(timing, t, refresh);
            if !app.stats.on { return; }
            if app.args.trace_present {
                let source = timing.source;
                eprintln!("isim-view: presented {source} {} {} {} {t}", timing.seq, app.stats.clock, timing.committed);
                // on a line of its own, for readers of the one above: the output's refresh count and period and how the
                // frame was shown (wp_presentation kind bits: 1 vsync, 2 and 4 hardware times, 8 zero-copy)
                let kind: u32 = flags.into();
                eprintln!("isim-view: shown {source} {} {} {refresh} {kind}", timing.seq, (seq_hi as u64) << 32 | seq_lo as u64);
            }
            app.stats.presented += 1;
            app.stats.present_refresh_ns = refresh;
            if let Some(prev) = app.stats.last_presented_ns {
                let dt_ms = t.saturating_sub(prev) as f64 / 1e6;
                if dt_ms > 0.5 && dt_ms < 250.0 {
                    app.stats.present_intervals_ms.push(dt_ms);
                }
            }
            app.stats.last_presented_ns = Some(t);
            let elapsed = t.saturating_sub(timing.committed) as f64 / 1e6;
            app.stats.commit_to_present.push(elapsed);
            if let Some(ms) = timing.input_ms {
                app.stats.input_present.push(ms + elapsed);
            }
        } else if let (wp_presentation_feedback::Event::Discarded, true) = (ev, app.args.trace_present) {
            eprintln!("isim-view: never shown {} {}", timing.source, timing.seq);
        }
    }
}

impl Dispatch<XdgWmBase, ()> for App {
    fn event(_: &mut Self, wm: &XdgWmBase, ev: xdg_wm_base::Event, _: &(), _: &Connection, _: &QueueHandle<Self>) {
        if let xdg_wm_base::Event::Ping { serial } = ev {
            wm.pong(serial);
        }
    }
}

impl Dispatch<XdgSurface, ()> for App {
    fn event(app: &mut Self, xs: &XdgSurface, ev: xdg_surface::Event, _: &(), _: &Connection, _: &QueueHandle<Self>) {
        if let xdg_surface::Event::Configure { serial } = ev {
            xs.ack_configure(serial);
            let first = !app.configured;
            app.configured = true;
            let (w, h) = app.cfg_size;
            app.win = if w > 0 && h > 0 {
                (w, h)
            } else if let Some(s) = app.want_size {
                s
            } else {
                app.size_for(app.args.size)
            };
            app.layout();
            if first {
                app.dirty = true;
            }
        }
    }
}

impl Dispatch<XdgToplevel, ()> for App {
    fn event(app: &mut Self, _: &XdgToplevel, ev: xdg_toplevel::Event, _: &(), _: &Connection, _: &QueueHandle<Self>) {
        match ev {
            xdg_toplevel::Event::Configure { width, height, states } => {
                app.cfg_size = (width, height);
                let mut st = states.as_chunks::<4>().0.iter().copied().map(u32::from_ne_bytes);
                let was_fs = app.fullscreen;
                app.fullscreen = st.clone().any(|s| s == xdg_toplevel::State::Fullscreen as u32);
                if was_fs != app.fullscreen {
                    app.sync_decoration();
                }
                let fixed = st.clone().any(|s| matches!(s, 1 | 2 | 5 | 6 | 7 | 8)); // maximized, fullscreen, tiled
                app.floating = !fixed;
                let was = app.suspended;
                app.suspended = st.any(|s| s == 9); // suspended (xdg-shell v6): not shown at all
                if was && !app.suspended {
                    app.dirty = true;
                }
            }
            xdg_toplevel::Event::Close => app.quit = true,
            _ => {}
        }
    }
}

impl Dispatch<ZxdgToplevelDecorationV1, ()> for App {
    fn event(_: &mut Self, _: &ZxdgToplevelDecorationV1, _: zxdg_toplevel_decoration_v1::Event, _: &(), _: &Connection, _: &QueueHandle<Self>) {}
}

impl Dispatch<WlSeat, ()> for App {
    fn event(app: &mut Self, seat: &WlSeat, ev: wl_seat::Event, _: &(), _: &Connection, qh: &QueueHandle<Self>) {
        if let wl_seat::Event::Capabilities { capabilities: WEnum::Value(c) } = ev {
            if c.contains(wl_seat::Capability::Pointer) && app.pointer.is_none() {
                let p = seat.get_pointer(qh, ());
                app.cursor_dev = app.cursor_mgr.as_ref().map(|m| m.get_pointer(&p, qh, ()));
                app.pointer = Some(p);
            }
            if c.contains(wl_seat::Capability::Keyboard) && app.keyboard.is_none() {
                app.keyboard = Some(seat.get_keyboard(qh, ()));
            }
            if c.contains(wl_seat::Capability::Touch) && app.touch.is_none() {
                app.touch = Some(seat.get_touch(qh, ()));
            }
        }
    }
}

impl Dispatch<WlPointer, ()> for App {
    fn event(app: &mut Self, _: &WlPointer, ev: wl_pointer::Event, _: &(), _: &Connection, _: &QueueHandle<Self>) {
        match ev {
            wl_pointer::Event::Enter { serial, surface, surface_x, surface_y } => {
                app.ptr_surf = surface.data::<Surf>().copied().unwrap_or(Surf::Other);
                app.ptr_enter_serial = serial;
                app.ptr_cursor = None;
                app.ptr = app.win_pos(app.ptr_surf, surface_x, surface_y);
                app.update_cursor();
            }
            wl_pointer::Event::Leave { .. } => {
                if app.drag == Drag::None {
                    app.ptr_surf = Surf::Other;
                    app.ptr_cursor = None;
                }
            }
            wl_pointer::Event::Motion { surface_x, surface_y, .. } => {
                app.ptr = app.win_pos(app.ptr_surf, surface_x, surface_y);
                app.ptr_moved = true;
                if app.drag == Drag::None {
                    app.update_cursor();
                }
            }
            wl_pointer::Event::Button { serial, button, state, .. } => {
                let down = matches!(state, WEnum::Value(wl_pointer::ButtonState::Pressed));
                if button != 0x110 {
                    return; // BTN_LEFT only
                }
                let (x, y) = app.ptr;
                if down && app.drag == Drag::None {
                    app.ptr_moved = false; // Earlier motion in this frame predates the press.
                    if app.in_display(x, y) {
                        if app.alt > 0 || app.mods & 8 != 0 {
                            app.drag = Drag::Pinch;
                            app.pinch("down", x, y);
                        } else {
                            app.drag = Drag::Touch;
                            app.finger_down(x, y);
                        }
                    } else if app.titlebar_rect.h > 0.0 && app.tb_close.grow(3.0).contains(x as f32, y as f32) {
                        app.quit = true;
                    } else if app.titlebar_rect.h > 0.0 && app.tb_home.grow(3.0).contains(x as f32, y as f32) {
                        app.drag = Drag::Button("home");
                        app.input_mark("button");
                        app.hid.button("home", true);
                    } else if app.titlebar_rect.h > 0.0 && app.tb_rotate.grow(3.0).contains(x as f32, y as f32) {
                        app.hid.send("rotate right");
                    } else if app.titlebar_rect.contains(x as f32, y as f32) {
                        if let Some(seat) = app.seat.clone() {
                            app.toplevel._move(&seat, serial);
                        }
                    } else if let Some(b) = app.button_at(x, y) {
                        app.drag = Drag::Button(b);
                        app.input_mark("button");
                        app.hid.button(b, true);
                    } else if !app.fullscreen {
                        if let Some(seat) = app.seat.clone() {
                            if let Some(edge) = app.resize_edge(x, y) {
                                app.toplevel.resize(&seat, serial, edge);
                            } else if app.body_rect.contains(x as f32, y as f32) || !app.bezel {
                                app.toplevel._move(&seat, serial);
                            }
                        }
                    }
                } else if !down {
                    match app.drag {
                        Drag::Touch => app.finger("up", x, y),
                        Drag::Pinch => app.pinch("up", x, y),
                        Drag::Button(b) => app.hid.button(b, false),
                        Drag::None => {}
                    }
                    app.drag = Drag::None;
                }
            }
            wl_pointer::Event::AxisSource { axis_source: WEnum::Value(s) } => {
                app.wheel_finger = matches!(s, wl_pointer::AxisSource::Finger | wl_pointer::AxisSource::Continuous);
            }
            wl_pointer::Event::AxisValue120 { axis: WEnum::Value(a), value120 } => {
                app.wheel_discrete = true;
                let v = value120 as f64 / 120.0;
                if a == wl_pointer::Axis::VerticalScroll { app.wheel.1 += v } else { app.wheel.0 += v }
            }
            wl_pointer::Event::AxisDiscrete { axis: WEnum::Value(a), discrete } => {
                app.wheel_discrete = true;
                if a == wl_pointer::Axis::VerticalScroll { app.wheel.1 += discrete as f64 } else { app.wheel.0 += discrete as f64 }
            }
            wl_pointer::Event::Axis { axis: WEnum::Value(a), value, .. } => {
                if a == wl_pointer::Axis::VerticalScroll { app.wheel_px.1 += value } else { app.wheel_px.0 += value }
            }
            wl_pointer::Event::AxisStop { .. } => app.wheel_stop = true,
            wl_pointer::Event::Frame => {
                let (x, y) = app.ptr;
                if app.ptr_moved {
                    app.ptr_moved = false;
                    match app.drag {
                        Drag::Touch => app.finger("move", x, y),
                        Drag::Pinch => app.pinch("move", x, y),
                        _ => {}
                    }
                }
                let over = app.screen_rect.contains(x as f32, y as f32);
                let ((ux, uy), _) = app.to_screen(x, y);
                let (pnx, pny) = hid::unrotate(ux, uy, app.rot);
                if app.wheel_discrete && !app.wheel_finger {
                    let (dx, dy) = hid::unrotate_vec(app.wheel.0 as f32, app.wheel.1 as f32, app.rot);
                    if over && (dx != 0.0 || dy != 0.0) {
                        app.input_mark("wheel");
                        app.hid.send(format_args!("wheel notch {dx:.3} {dy:.3} {pnx:.5} {pny:.5}"));
                    }
                } else if app.wheel_px != (0.0, 0.0) && over {
                    // touchpad pixels over the picture as shown (logical pixels; its size in the same units)
                    let (dx, dy) = hid::unrotate_vec(app.wheel_px.0 as f32, app.wheel_px.1 as f32, app.rot);
                    let s = app.screen_rect;
                    let (pw, ph) = if app.rot % 180 == 90 { (s.h, s.w) } else { (s.w, s.h) };
                    app.input_mark("wheel");
                    app.hid.send(format_args!("wheel px {dx:.2} {dy:.2} {pnx:.5} {pny:.5} {pw:.1} {ph:.1}"));
                }
                if app.wheel_stop && app.wheel_finger {
                    app.hid.send("wheel end");
                }
                app.wheel = (0.0, 0.0);
                app.wheel_px = (0.0, 0.0);
                app.wheel_discrete = false;
                app.wheel_stop = false;
            }
            _ => {}
        }
    }
}

impl Dispatch<WlKeyboard, ()> for App {
    fn event(app: &mut Self, _: &WlKeyboard, ev: wl_keyboard::Event, _: &(), _: &Connection, _: &QueueHandle<Self>) {
        match ev {
            wl_keyboard::Event::Key { key, state, .. } => {
                let down = matches!(state, WEnum::Value(wl_keyboard::KeyState::Pressed));
                app.key(key, down);
            }
            wl_keyboard::Event::Enter { keys, .. } => {
                // modifiers already held as the window got focus
                for c in keys.as_chunks::<4>().0.iter().copied().map(u32::from_ne_bytes) {
                    match c {
                        29 | 97 => app.ctrl += 1,
                        42 | 54 => app.shift += 1,
                        56 | 100 => app.alt += 1,
                        _ => {}
                    }
                }
            }
            wl_keyboard::Event::Leave { .. } => app.release_all(),
            wl_keyboard::Event::Modifiers { mods_depressed, .. } => app.mods = mods_depressed,
            _ => {} // keymap (the phone has its own layout), repeat (the phone repeats keys itself)
        }
    }
}

impl Dispatch<WlTouch, ()> for App {
    fn event(app: &mut Self, _: &WlTouch, ev: wl_touch::Event, _: &(), _: &Connection, _: &QueueHandle<Self>) {
        match ev {
            wl_touch::Event::Down { surface, id, x, y, .. } => {
                if app.contact.is_none() {
                    let s = surface.data::<Surf>().copied().unwrap_or(Surf::Other);
                    let (wx, wy) = app.win_pos(s, x, y);
                    if app.screen_rect.contains(wx as f32, wy as f32) {
                        app.contact = Some((id, s));
                        app.touch_pos = (wx, wy);
                        app.finger_down(wx, wy);
                    }
                }
            }
            wl_touch::Event::Motion { id, x, y, .. } => {
                if let Some((_, surface)) = app.contact.filter(|(active, _)| *active == id) {
                    app.touch_pos = app.win_pos(surface, x, y);
                    app.touch_moved = true;
                }
            }
            wl_touch::Event::Frame if app.touch_moved => {
                app.touch_moved = false;
                let (x, y) = app.touch_pos;
                app.finger("move", x, y);
            }
            wl_touch::Event::Up { id, .. } if !app.contact.is_some_and(|(active, _)| active == id) => {}
            wl_touch::Event::Up { .. } | wl_touch::Event::Cancel if app.contact.is_some() => {
                // Release carries the last position. Never flush it as motion on the next contact.
                app.touch_moved = false;
                app.contact = None;
                let (x, y) = app.touch_pos;
                app.finger("up", x, y);
            }
            _ => {}
        }
    }
}

impl Dispatch<WlDataDevice, ()> for App {
    fn event(app: &mut Self, _: &WlDataDevice, ev: wl_data_device::Event, _: &(), _: &Connection, _: &QueueHandle<Self>) {
        match ev {
            wl_data_device::Event::DataOffer { id } => app.offers.push((id, false)),
            wl_data_device::Event::Selection { id } => {
                if let Some((old, _)) = app.selection.take() {
                    old.destroy();
                }
                app.selection = id.map(|o| {
                    let text = app.offers.iter().find(|(x, _)| *x == o).is_some_and(|(_, t)| *t);
                    (o, text)
                });
                let keep = app.selection.as_ref().map(|(o, _)| o.clone());
                app.offers.retain(|(o, _)| {
                    let k = Some(o) == keep.as_ref();
                    if !k {
                        o.destroy();
                    }
                    false
                });
            }
            _ => {}
        }
    }

    event_created_child!(App, WlDataDevice, [
        wl_data_device::EVT_DATA_OFFER_OPCODE => (WlDataOffer, ()),
    ]);
}

impl Dispatch<WlDataOffer, ()> for App {
    fn event(app: &mut Self, offer: &WlDataOffer, ev: wl_data_offer::Event, _: &(), _: &Connection, _: &QueueHandle<Self>) {
        if let wl_data_offer::Event::Offer { mime_type } = ev {
            if mime_type == "text/plain;charset=utf-8" {
                if let Some(e) = app.offers.iter_mut().find(|(o, _)| o == offer) {
                    e.1 = true;
                }
            }
        }
    }
}

// ------------------------------------------------------------------------------------------------------------------

/// A full listen backlog must not block the display loop either.
fn connect_nonblocking(path: &Path) -> std::io::Result<OwnedFd> {
    use std::io;
    use std::os::unix::ffi::OsStrExt;
    let bytes = path.as_os_str().as_bytes();
    let mut addr: libc::sockaddr_un = unsafe { std::mem::zeroed() };
    if bytes.is_empty() || bytes.contains(&0) || bytes.len() >= addr.sun_path.len() {
        return Err(io::Error::new(io::ErrorKind::InvalidInput, "invalid Unix socket path"));
    }
    // SAFETY: creating nonblocking AF_UNIX socket
    let fd = unsafe { libc::socket(libc::AF_UNIX, libc::SOCK_STREAM | libc::SOCK_NONBLOCK | libc::SOCK_CLOEXEC, 0) };
    if fd < 0 {
        return Err(io::Error::last_os_error());
    }
    // SAFETY: fd is newly opened
    let fd = unsafe { OwnedFd::from_raw_fd(fd) };
    addr.sun_family = libc::AF_UNIX as libc::sa_family_t;
    for (i, &b) in bytes.iter().enumerate() {
        addr.sun_path[i] = b as libc::c_char;
    }
    let len = (std::mem::offset_of!(libc::sockaddr_un, sun_path) + bytes.len() + 1) as libc::socklen_t;
    // SAFETY: connecting Unix socket
    let r = unsafe { libc::connect(fd.as_raw_fd(), &addr as *const _ as *const libc::sockaddr, len) };
    if r < 0 {
        let e = io::Error::last_os_error();
        if e.raw_os_error() != Some(libc::EINPROGRESS) {
            return Err(e);
        }
    }
    Ok(fd)
}

/// Drain a viewer socket without making frames, input or releases wait for its peer.
fn flush_pending(fd: &impl AsRawFd, unsent: &mut Vec<u8>) -> std::io::Result<()> {
    use std::io;
    while !unsent.is_empty() {
        // SAFETY: nonblocking send from our own buffer
        let n = unsafe {
            libc::send(
                fd.as_raw_fd(),
                unsent.as_ptr() as *const libc::c_void,
                unsent.len(),
                libc::MSG_DONTWAIT | libc::MSG_NOSIGNAL,
            )
        };
        if n < 0 {
            let e = io::Error::last_os_error();
            match e.kind() {
                io::ErrorKind::WouldBlock => return Ok(()),
                io::ErrorKind::Interrupted => continue,
                _ => return Err(e),
            }
        }
        if n == 0 {
            return Err(io::ErrorKind::WriteZero.into());
        }
        unsent.drain(..n as usize);
    }
    Ok(())
}

// The backend retains unsent bytes and descriptors on EAGAIN. Keep processing
// input and surface releases while waiting for the compositor to drain them.
fn wayland_events(conn: &Connection) -> Result<i16, wayland_client::backend::WaylandError> {
    match conn.flush() {
        Ok(()) => Ok(libc::POLLIN),
        Err(wayland_client::backend::WaylandError::Io(e)) if e.kind() == std::io::ErrorKind::WouldBlock => {
            Ok(libc::POLLIN | libc::POLLOUT)
        }
        Err(e) => Err(e),
    }
}

fn main() {
    let args = parse_args();
    let conn = Connection::connect_to_env().unwrap_or_else(|e| die(&format!("no Wayland display ({e}); set WAYLAND_DISPLAY")));
    let (globals, mut queue) = registry_queue_init::<App>(&conn).unwrap_or_else(|e| die(&format!("registry: {e}")));
    let qh = queue.handle();
    fn need<T>(what: &str, r: Result<T, wayland_client::globals::BindError>) -> T {
        r.unwrap_or_else(|e| die(&format!("the compositor lacks {what}: {e}")))
    }
    let compositor: WlCompositor = need("wl_compositor 4", globals.bind(&qh, 4..=6, ()));
    let subcomp: WlSubcompositor = need("wl_subcompositor", globals.bind(&qh, 1..=1, ()));
    let _ = SUBCOMP.set(subcomp);
    let shm: WlShm = need("wl_shm", globals.bind(&qh, 1..=1, ()));
    // without them the compositor gets the surfaces as shared memory and copies each frame it shows
    let linux_dmabuf: Option<ZwpLinuxDmabufV1> = if args.force_shm || args.no_dmabuf { None } else {
        let found = dmabuf::available().map_err(|e| format!("no access to /dev/udmabuf ({e})"))
            .and_then(|()| globals.bind(&qh, 1..=5, ()).map_err(|_| "the compositor takes no dma-bufs".into()));
        found.map_err(|why| eprintln!("isim-view: {why}: frames go to the compositor as shared memory, which it copies")).ok()
    };
    let wm: XdgWmBase = need("xdg_wm_base", globals.bind(&qh, 1..=6, ()));
    let viewporter: WpViewporter = need("wp_viewporter", globals.bind(&qh, 1..=1, ()));
    let fracmgr: Option<WpFractionalScaleManagerV1> = globals.bind(&qh, 1..=1, ()).ok();
    let decomgr: Option<ZxdgDecorationManagerV1> = globals.bind(&qh, 1..=1, ()).ok();
    let presentation: Option<WpPresentation> = globals.bind(&qh, 1..=1, ()).ok();
    let cursor_mgr: Option<WpCursorShapeManagerV1> = globals.bind(&qh, 1..=1, ()).ok();
    let ddm: Option<WlDataDeviceManager> = globals.bind(&qh, 1..=3, ()).ok();
    let seat: Option<WlSeat> = globals.bind(&qh, 1..=8, ()).ok();

    let root = compositor.create_surface(&qh, Surf::Root);
    let root_vp = viewporter.get_viewport(&root, &qh, ());
    let frac = fracmgr.as_ref().map(|m| m.get_fractional_scale(&root, &qh, ()));
    let xdg_surface = wm.get_xdg_surface(&root, &qh, ());
    let toplevel = xdg_surface.get_toplevel(&qh, ());
    toplevel.set_title(args.title.clone());
    toplevel.set_app_id("org.aurorasilicon.isim.view".into());
    let deco = decomgr.as_ref().map(|d| d.get_toplevel_decoration(&toplevel, &qh, ()));
    if args.fullscreen {
        toplevel.set_fullscreen(None);
    }
    let screen = compositor.create_surface(&qh, Surf::Screen);
    let screen_sub = SUBCOMP.get().unwrap().get_subsurface(&screen, &root, &qh, ());
    screen_sub.set_desync();
    let screen_vp = viewporter.get_viewport(&screen, &qh, ());

    // fullscreen letterbox (opaque black) and transparent floating background (premultiplied alpha 0)
    let px = memfd_with("isim-view-bg", &[0, 0, 0, 0xff, 0, 0, 0, 0]);
    let pool = shm.create_pool(px.as_fd(), 8, &qh, ());
    let black = pool.create_buffer(0, 1, 1, 4, wl_shm::Format::Xrgb8888, &qh, ());
    let clear = pool.create_buffer(4, 1, 1, 4, wl_shm::Format::Argb8888, &qh, ());
    pool.destroy();

    let data_device = match (&ddm, &seat) {
        (Some(m), Some(s)) => Some(m.get_data_device(s, &qh, ())),
        _ => None,
    };

    let hid = hid::Hid::interactive(&args.hid);
    let panel = args.panel;
    let bezel = args.bezel;
    let stats_on = args.stats;
    let mut app = App {
        args,
        qh: qh.clone(),
        compositor,
        shm,
        linux_dmabuf,
        viewporter,
        presentation,
        cursor_mgr,
        ddm,
        seat,
        pointer: None,
        cursor_dev: None,
        keyboard: None,
        touch: None,
        data_device,
        selection: None,
        offers: vec![],
        root,
        root_vp,
        toplevel,
        deco,
        xdg_surface,
        screen,
        screen_sub,
        screen_vp,
        overlay: None,
        _frac: frac,
        black,
        clear,
        configured: false,
        cfg_size: (0, 0),
        win: (0, 0),
        fullscreen: false,
        floating: true,
        suspended: false,
        scale120: 120,
        rot: 0,
        bezel,
        screen_rect: Rect::default(),
        body_rect: Rect::default(),
        titlebar_rect: Rect::default(),
        tb_close: Rect::default(),
        tb_home: Rect::default(),
        tb_rotate: Rect::default(),
        buttons: vec![],
        layout_key: None,
        want_size: None,
        ring: None,
        waiter: None,
        pool: None,
        slots: vec![],
        shown: None,
        dmabuf_disabled: false,
        dmabuf_client: None,
        dmabuf_surfaces: VecDeque::new(),
        dmabuf_pending: None,
        dmabuf_shown_seq: 0,
        panel,
        frame_pending: false,
        dirty: false,
        last_done: Instant::now(),
        last_input_at: Instant::now(),
        hid,
        keys_down: HashSet::new(),
        swallowed: HashSet::new(),
        held_buttons: vec![],
        ctrl: 0,
        shift: 0,
        alt: 0,
        mods: 0,
        ptr_surf: Surf::Other,
        ptr: (0.0, 0.0),
        ptr_moved: false,
        ptr_enter_serial: 0,
        ptr_cursor: None,
        drag: Drag::None,
        contact: None,
        touch_moved: false,
        touch_pos: (0.0, 0.0),
        wheel: (0.0, 0.0),
        wheel_px: (0.0, 0.0),
        wheel_discrete: false,
        wheel_finger: false,
        wheel_stop: false,
        stats: Stats {
            on: stats_on,
            frames: 0,
            dmabuf_frames: 0,
            memfd_frames: 0,
            shm_frames: 0,
            republish_skipped: 0,
            releases: 0,
            releases_skipped: 0,
            damage_px: 0,
            total_px: 0,
            presented: 0,
            present_refresh_ns: 0,
            last_presented_ns: None,
            present_intervals_ms: Samples::default(),
            last_input: None,
            input_lat: Samples::default(),
            input_present: Samples::default(),
            submit_to_publish: Samples::default(),
            pub_to_commit: Samples::default(),
            commit_to_present: Samples::default(),
            clock: libc::CLOCK_MONOTONIC as u32,
            started: Instant::now(),
        },
        quit: false,
    };
    let _ = (&app.ddm, &app.seat, &app.pointer, &app.keyboard, &app.touch, &app.data_device, &app.xdg_surface);
    app.sync_decoration();
    app.orientation_changed();
    app.root.commit();

    // the ring's publishes (eventfd from the waiter thread), the device's files (inotify), want_ns (timerfd), and
    // SIGINT / SIGTERM (signalfd) for a clean exit with the summary
    // SAFETY: plain fd creation
    let efd = unsafe { libc::eventfd(0, libc::EFD_CLOEXEC | libc::EFD_NONBLOCK) };
    let ifd = unsafe { libc::inotify_init1(libc::IN_CLOEXEC | libc::IN_NONBLOCK) };
    let tfd = unsafe { libc::timerfd_create(libc::CLOCK_MONOTONIC, libc::TFD_CLOEXEC | libc::TFD_NONBLOCK) };
    let sfd = unsafe {
        let mut set: libc::sigset_t = std::mem::zeroed();
        libc::sigemptyset(&mut set);
        libc::sigaddset(&mut set, libc::SIGINT);
        libc::sigaddset(&mut set, libc::SIGTERM);
        libc::pthread_sigmask(libc::SIG_BLOCK, &set, std::ptr::null_mut());
        libc::signalfd(-1, &set, libc::SFD_CLOEXEC | libc::SFD_NONBLOCK)
    };
    let watch = |dir: &Path| {
        let c = std::ffi::CString::new(dir.as_os_str().to_string_lossy().as_bytes()).unwrap();
        // SAFETY: inotify watch on a directory
        unsafe { libc::inotify_add_watch(ifd, c.as_ptr(), libc::IN_CREATE | libc::IN_MOVED_TO | libc::IN_CLOSE_WRITE | libc::IN_DELETE) }
    };
    let ring_dir = app.args.ring.parent().map(Path::to_path_buf).unwrap_or_else(|| PathBuf::from("."));
    let dmabuf_dir = app.args.dmabuf.parent().map(Path::to_path_buf).unwrap_or_else(|| PathBuf::from("."));
    let mut ring_watch = watch(&ring_dir);
    let mut dmabuf_watch = if dmabuf_dir == ring_dir { ring_watch } else { watch(&dmabuf_dir) };
    let mut data_watch = watch(&app.args.data);
    let tick = libc::itimerspec { it_interval: libc::timespec { tv_sec: 1, tv_nsec: 0 }, it_value: libc::timespec { tv_sec: 1, tv_nsec: 0 } };
    // SAFETY: arming our timer
    unsafe { libc::timerfd_settime(tfd, 0, &tick, std::ptr::null_mut()) };
    if !app.try_connect_dmabuf() && !app.check_ring(efd) {
        eprintln!("isim-view: waiting for {} (the device is not booted yet)", app.args.ring.display());
    }
    let deadline = app.args.exit_after.map(|d| app.stats.started.checked_add(d).unwrap_or_else(|| die("--exit-after is too large")));

    let mut buf = [0u8; 4096];
    let mut wevents = libc::POLLIN;
    while !app.quit {
        if let Err(e) = queue.dispatch_pending(&mut app) {
            die(&format!("wayland: {e}"));
        }
        if app.quit {
            break;
        }
        // If a dma-buf Failed event just fired during dispatch, open ring / start shm waiter
        if app.dmabuf_disabled && app.waiter.is_none() {
            if app.ring.is_none() {
                app.check_ring(efd);
            } else if let Some(r) = &app.ring {
                app.waiter = Some(Waiter::start(r.clone(), efd));
            }
        }
        // A callback and a new frame can arrive in one poll. Drain both first,
        // otherwise we commit the older frame and wait another refresh.
        // A dma-buf frame is committed at once, frame callback pending or not: the compositor takes the newest commit
        // at its own repaint, so a frame that comes mid-refresh makes that repaint instead of the one after the next
        // callback (up to a whole refresh later). It costs no copy (the screen is a desync subsurface; a superseded
        // commit is dropped). Ring frames still wait for the callback: each is a copy into a wl_shm buffer.
        // Leave the latest frame pending while an earlier commit is still
        // buffered. Retrying here also handles a wakeup with only POLLOUT.
        let can_present = app.dirty && app.configured && (!app.frame_pending || app.dmabuf_pending.is_some());
        let deferred = can_present && wevents & libc::POLLOUT != 0;
        if can_present && !deferred {
            app.dirty = false;
            app.present();
        }
        wevents = wayland_events(&conn).unwrap_or_else(|e| die(&format!("wayland: {e}")));
        if deferred && wevents & libc::POLLOUT == 0 {
            continue;
        }
        let Some(guard) = queue.prepare_read() else { continue };
        let wfd = guard.connection_fd().as_raw_fd();
        let (dfd, events) = app.dmabuf_client.as_ref().map_or((-1, 0), |c| (c.raw_fd(), c.poll_events()));
        let mut fds = [
            libc::pollfd { fd: wfd, events: wevents, revents: 0 },
            libc::pollfd { fd: efd, events: libc::POLLIN, revents: 0 },
            libc::pollfd { fd: ifd, events: libc::POLLIN, revents: 0 },
            libc::pollfd { fd: tfd, events: libc::POLLIN, revents: 0 },
            libc::pollfd { fd: sfd, events: libc::POLLIN, revents: 0 },
            libc::pollfd { fd: dfd, events, revents: 0 },
            libc::pollfd { fd: app.hid.pending_fd(), events: libc::POLLOUT, revents: 0 },
        ];
        // End timed runs on their own deadline, including when the screen is idle.
        let timeout = if let Some(d) = deadline {
            let left = d.saturating_duration_since(Instant::now());
            if left.is_zero() { break; }
            left.as_nanos().div_ceil(1_000_000).min(i32::MAX as u128) as i32
        } else { -1 };
        // SAFETY: poll on our fds
        let n = unsafe { libc::poll(fds.as_mut_ptr(), fds.len() as libc::nfds_t, timeout) };
        if n < 0 {
            drop(guard);
            continue;
        }
        if fds[6].revents != 0 {
            app.hid.flush();
        }
        if fds[0].revents & libc::POLLIN != 0 {
            if let Err(e) = guard.read() {
                if !matches!(e, wayland_client::backend::WaylandError::Io(ref io) if io.kind() == std::io::ErrorKind::WouldBlock) {
                    die(&format!("wayland: {e}"));
                }
            }
        } else {
            drop(guard);
            if fds[0].revents & (libc::POLLHUP | libc::POLLERR) != 0 {
                die("the compositor went away");
            }
        }
        if let Err(e) = queue.dispatch_pending(&mut app) {
            die(&format!("wayland: {e}"));
        }
        if fds[1].revents & libc::POLLIN != 0 {
            // SAFETY: draining the eventfd
            unsafe { libc::read(efd, buf.as_mut_ptr() as *mut libc::c_void, 8) };
            app.dirty = true;
        }
        if fds[5].revents & (events | libc::POLLHUP | libc::POLLERR) != 0 {
            app.handle_dmabuf_ready(efd);
        }
        if fds[2].revents & libc::POLLIN != 0 {
            let ring_name = app.args.ring.file_name().map(|n| n.to_os_string()).unwrap_or_default();
            let dmabuf_name = app.args.dmabuf.file_name().map(|n| n.to_os_string()).unwrap_or_default();
            let (mut ring_ev, mut dmabuf_ev, mut orient_ev) = (false, false, false);
            loop {
                // SAFETY: reading inotify records into buf
                let n = unsafe { libc::read(ifd, buf.as_mut_ptr() as *mut libc::c_void, buf.len()) };
                if n <= 0 {
                    break;
                }
                let mut o = 0usize;
                while o + 16 <= n as usize {
                    let wd = i32::from_ne_bytes(buf[o..o + 4].try_into().unwrap());
                    let len = u32::from_ne_bytes(buf[o + 12..o + 16].try_into().unwrap()) as usize;
                    let name = &buf[o + 16..o + 16 + len];
                    let name = std::ffi::OsStr::new(std::str::from_utf8(name).unwrap_or("").trim_end_matches('\0'));
                    if wd == ring_watch && name == ring_name.as_os_str() {
                        ring_ev = true;
                    }
                    if wd == dmabuf_watch && name == dmabuf_name.as_os_str() {
                        dmabuf_ev = true;
                    }
                    if wd == data_watch && name == "orientation" {
                        orient_ev = true;
                    }
                    o += 16 + len;
                }
            }
            if dmabuf_ev && app.dmabuf_client.is_none() {
                app.try_connect_dmabuf();
            }
            if ring_ev && !app.dmabuf_active() {
                app.check_ring(efd);
            }
            if orient_ev {
                app.orientation_changed();
            }
        }
        if fds[3].revents & libc::POLLIN != 0 {
            // SAFETY: draining the timerfd
            unsafe { libc::read(tfd, buf.as_mut_ptr() as *mut libc::c_void, 8) };
            if !app.dmabuf_active() && (app.visible() || app.last_input_at.elapsed() < Duration::from_secs(3)) {
                if let Some(r) = &app.ring {
                    r.stamp(Duration::from_secs(3));
                }
            }
            // a device dir made after the viewer started: watch it now
            if ring_watch < 0 {
                ring_watch = watch(&ring_dir);
                if ring_watch >= 0 {
                    app.check_ring(efd);
                }
            }
            if dmabuf_watch < 0 {
                dmabuf_watch = if dmabuf_dir == ring_dir { ring_watch } else { watch(&dmabuf_dir) };
            }
            if data_watch < 0 {
                data_watch = watch(&app.args.data);
            }
            if app.dmabuf_client.is_none() {
                app.try_connect_dmabuf();
            }
            if !app.dmabuf_active() && app.ring.is_none() && ring_watch >= 0 {
                // (a missed rename: cheap stat once a second while there is no ring)
                app.check_ring(efd);
            }
        }
        if fds[4].revents & libc::POLLIN != 0 {
            app.quit = true;
        }
    }
    app.release_all();
    let (x, y) = app.ptr;
    match app.drag {
        Drag::Touch => app.finger("up", x, y),
        Drag::Pinch => app.pinch("up", x, y),
        Drag::Button(b) => app.hid.button(b, false),
        Drag::None => {}
    }
    if app.contact.is_some() {
        let (x, y) = app.touch_pos;
        app.finger("up", x, y);
    }
    app.hid.finish();
    if app.stats.on {
        app.summary();
    }
    let _ = app.args.dev.as_os_str();
}

#[cfg(test)]
mod wayland_tests {
    use super::*;
    use std::io::{Read, Write};
    use std::os::unix::net::UnixStream;

    struct Client;
    delegate_noop!(Client: ignore WlCallback);

    #[test]
    fn blocked_commit_resumes_without_a_compositor_event() {
        let (mut writer, mut peer) = UnixStream::pair().unwrap();
        writer.set_nonblocking(true).unwrap();
        peer.set_read_timeout(Some(Duration::from_secs(1))).unwrap();
        let conn = Connection::from_socket(writer.try_clone().unwrap()).unwrap();
        let queue = conn.new_event_queue::<Client>();
        let mut pending = 0;
        loop {
            match writer.write(&[0; 4096]) {
                Ok(0) => panic!("disconnected"),
                Ok(n) => pending += n,
                Err(e) if e.kind() == std::io::ErrorKind::WouldBlock => break,
                Err(e) => panic!("{e}"),
            }
        }
        let callback = conn.display().sync(&queue.handle(), ());
        let events = wayland_events(&conn).unwrap();
        assert_eq!(events, libc::POLLIN | libc::POLLOUT);
        peer.read_exact(&mut vec![0; pending]).unwrap();
        let mut fd = libc::pollfd { fd: writer.as_raw_fd(), events, revents: 0 };
        // SAFETY: fd is live and the array has one entry.
        assert_eq!(unsafe { libc::poll(&mut fd, 1, 1000) }, 1);
        assert_eq!(fd.revents, libc::POLLOUT);
        assert_eq!(wayland_events(&conn).unwrap(), libc::POLLIN);
        let mut msg = [0; 12];
        peer.read_exact(&mut msg).unwrap();
        assert_eq!(u32::from_ne_bytes(msg[8..].try_into().unwrap()), callback.id().protocol_id());
        drop(peer);
        let _ = conn.display().sync(&queue.handle(), ());
        assert!(wayland_events(&conn).is_err());
    }
}
