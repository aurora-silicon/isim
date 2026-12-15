//! isim-view: a simulator's screen in a Wayland window, with its touch, keyboard and buttons.
//!
//! Lean by construction:
//! - zero-copy: simfb's ring file is the wl_shm pool and each slot a wl_buffer, so no pixel passes through this
//!   process (the compositor reads them at the commit);
//! - present only on a new frame: a thread sleeps on the ring's futex, simfb wakes it after a publish; a republish of
//!   the same slot (a still screen's heartbeat) is not committed, and commits wait for the compositor's frame callback;
//! - no polling: the main loop sleeps in poll(2) on the Wayland socket, that eventfd, an inotify on the device (the
//!   ring a new boot creates, the orientation simhid writes) and a 1 s timer that keeps simfb's want_ns ahead while
//!   the window is shown (a hidden window stops it: simfb then publishes at most once a second);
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

use std::collections::{HashMap, HashSet};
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

const USAGE: &str = "usage: isim-view [DEVICE] [--ring PATH] [--dmabuf PATH] [--shm] [--hid PATH] [--bezel] [--size points|pixels|<factor>]
                 [--fullscreen] [--title TEXT] [--stats] [--exit-after SECS]
  DEVICE   the device directory (default $ISIM_DEVICE, else $ISIM_WORK/devices/iphone, else
           ~/isim-native/devices/iphone); its sim.env gives the ring (SIMFB_RING) and the input socket
           (SIMHID_SOCKET), else <DEVICE>/simfb.ring and <DEVICE>/data/simhid.sock
  --size   the window's first size: points (the phone's size in points, default), pixels (one screen pixel per
           output pixel), or a factor of points
  --stats  log each frame (publish->commit, commit->presented) and input->frame latency; a summary at exit";

struct Args {
    dev: PathBuf,
    ring: PathBuf,
    dmabuf: PathBuf,
    force_shm: bool,
    hid: PathBuf,
    data: PathBuf,
    bezel: bool,
    size: SizeMode,
    fullscreen: bool,
    title: String,
    stats: bool,
    exit_after: Option<f64>,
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
    let (mut bezel, mut size, mut fullscreen, mut title, mut stats, mut exit_after, mut force_shm) = (false, SizeMode::Points(1.0), false, None, false, None, false);
    while let Some(x) = a.next() {
        let mut val = |n: &str| a.next().unwrap_or_else(|| die(&format!("{n} needs a value")));
        match x.as_str() {
            "--ring" => ring = Some(val("--ring").into()),
            "--dmabuf" => dmabuf_p = Some(val("--dmabuf").into()),
            "--shm" => force_shm = true,
            "--hid" => hidp = Some(val("--hid").into()),
            "--bezel" => bezel = true,
            "--no-bezel" => bezel = false,
            "--fullscreen" => fullscreen = true,
            "--stats" => stats = true,
            "--title" => title = Some(val("--title")),
            "--exit-after" => exit_after = Some(val("--exit-after").parse().unwrap_or_else(|_| die("--exit-after SECS"))),
            "--size" => {
                size = match val("--size").as_str() {
                    "points" => SizeMode::Points(1.0),
                    "pixels" => SizeMode::Pixels,
                    f => SizeMode::Points(f.parse().unwrap_or_else(|_| die("--size points|pixels|<factor>"))),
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
    Args { title: title.unwrap_or(format!("isim — {name}")), dev, ring, dmabuf, force_shm, hid: hidp, data, bezel, size, fullscreen, stats, exit_after, panel, dev_scale }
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
    _dmabuf_fd: OwnedFd,
    w: u32,
    h: u32,
    stride: u32,
}

struct Stats {
    on: bool,
    frames: u64,
    dmabuf_frames: u64,
    shm_frames: u64,
    republish_skipped: u64,
    damage_px: u64,
    total_px: u64,
    present_refresh_ns: u32,
    last_presented_ns: Option<u64>,
    present_intervals_ms: Vec<f64>,
    last_input: Option<(Instant, u64, &'static str)>,
    input_lat: Vec<f64>,
    pub_to_commit: Vec<f64>,
    commit_to_present: Vec<f64>,
    pending_fb: Vec<(u64, u64)>,
    clock: u32,
    started: Instant,
}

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
    xdg_surface: XdgSurface,
    screen: WlSurface,
    screen_sub: WlSubsurface,
    screen_vp: WpViewport,
    overlay: Option<(WlSurface, WlSubsurface, WpViewport, Option<WlBuffer>)>,
    _frac: Option<WpFractionalScaleV1>,
    black: WlBuffer,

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
    buttons: Vec<(Rect, &'static str)>,
    layout_key: Option<(i32, i32, u32, u32, u32, bool, u32, u32)>,
    want_size: Option<(i32, i32)>,

    ring: Option<Arc<Ring>>,
    waiter: Option<Waiter>,
    pool: Option<WlShmPool>,
    slots: Vec<Option<SlotBuf>>,
    shown: Option<(usize, u64)>,
    dmabuf_disabled: bool,
    dmabuf_client: Option<dmabuf::Client>,
    dmabuf_surfaces: HashMap<u32, DmabufEntry>,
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
    drag: Drag,
    touch_id: Option<i32>,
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

    /// The window's wanted size in logical pixels for a size mode
    fn size_for(&self, m: SizeMode) -> (i32, i32) {
        let (uw, uh) = self.upright_panel();
        let k = match m {
            SizeMode::Points(f) => f / self.args.dev_scale,
            SizeMode::Pixels => 120.0 / self.scale120.max(1) as f32,
        };
        let (bx, by) = if self.bezel { self.bezel_margins(uw, uh) } else { (0.0, 0.0) };
        (((uw + 2.0 * bx) * k).round() as i32, ((uh + 2.0 * by) * k).round() as i32)
    }

    /// The frame around an upright screen of uw x uh (panel pixels): (x, y) margins, the side buttons included
    fn bezel_margins(&self, uw: f32, uh: f32) -> (f32, f32) {
        let b = 0.055 * uw.min(uh);
        let btn = 0.012 * uw.min(uh);
        if self.rot % 180 == 90 { (b, b + btn) } else { (b + btn, b) }
    }

    /// Places the screen (and the frame) in the window; commits the root when anything moved
    fn layout(&mut self) {
        if !self.configured {
            return;
        }
        let key = (self.win.0, self.win.1, self.panel.0, self.panel.1, self.rot, self.bezel, self.scale120, 0);
        if self.layout_key == Some(key) {
            return;
        }
        self.layout_key = Some(key);
        let (ww, wh) = (self.win.0.max(1) as f32, self.win.1.max(1) as f32);
        let (uw, uh) = self.upright_panel();
        let (bx, by) = if self.bezel { self.bezel_margins(uw, uh) } else { (0.0, 0.0) };
        let k = (ww / (uw + 2.0 * bx)).min(wh / (uh + 2.0 * by));
        let (sw, sh) = ((uw * k).round().max(1.0), (uh * k).round().max(1.0));
        let (sx, sy) = (((ww - sw) / 2.0).round(), ((wh - sh) / 2.0).round());
        self.screen_rect = Rect { x: sx, y: sy, w: sw, h: sh };

        // root: one black pixel stretched over the window
        self.root.attach(Some(&self.black), 0, 0);
        self.root_vp.set_destination(self.win.0.max(1), self.win.1.max(1));
        self.root.damage_buffer(0, 0, 1, 1);
        let opaque = self.compositor.create_region(&self.qh, ());
        opaque.add(0, 0, self.win.0, self.win.1);
        self.root.set_opaque_region(Some(&opaque));
        opaque.destroy();

        self.screen_sub.set_position(sx as i32, sy as i32);
        self.screen_vp.set_destination(sw as i32, sh as i32);
        let transform = match self.rot % 360 {
            90 => wayland_client::protocol::wl_output::Transform::_270,
            180 => wayland_client::protocol::wl_output::Transform::_180,
            270 => wayland_client::protocol::wl_output::Transform::_90,
            _ => wayland_client::protocol::wl_output::Transform::Normal,
        };
        self.screen.set_buffer_transform(transform);
        let op = self.compositor.create_region(&self.qh, ());
        op.add(0, 0, sw as i32, sh as i32);
        self.screen.set_opaque_region(Some(&op));
        op.destroy();
        // the screen's own state (viewport, transform) applies at its commit; re-commit the frame shown
        self.screen.commit();

        self.buttons.clear();
        if self.bezel {
            self.draw_frame(k, bx, by);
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

    /// The device frame over the screen, at the window's scale; side buttons in panel terms, turned with it
    fn draw_frame(&mut self, k: f32, _bx: f32, _by: f32) {
        let (pw, ph) = (self.panel.0 as f32, self.panel.1 as f32);
        let m = 0.055 * pw.min(ph);
        let bt = 0.012 * pw.min(ph);
        // buttons on a portrait panel (panel pixels relative to the screen's top left): left: action, volume up,
        // volume down; right: side (lock)
        let portrait: [(f32, f32, f32, f32, &'static str); 4] = [
            (-m - bt, 0.16 * ph, bt + 2.0, 0.035 * ph, "action"),
            (-m - bt, 0.23 * ph, bt + 2.0, 0.06 * ph, "volup"),
            (-m - bt, 0.31 * ph, bt + 2.0, 0.06 * ph, "voldown"),
            (pw + m - 2.0, 0.25 * ph, bt + 2.0, 0.09 * ph, "lock"),
        ];
        let turn = |x: f32, y: f32| -> (f32, f32) {
            match self.rot % 360 {
                90 => (y, pw - x),
                180 => (pw - x, ph - y),
                270 => (ph - y, x),
                _ => (x, y),
            }
        };
        let s = self.screen_rect;
        let mut rects = vec![];
        for (x, y, w, h, name) in portrait {
            let (ax, ay) = turn(x, y);
            let (bx2, by2) = turn(x + w, y + h);
            let r = Rect { x: ax.min(bx2) * k + s.x, y: ay.min(by2) * k + s.y, w: (bx2 - ax).abs() * k, h: (by2 - ay).abs() * k };
            rects.push((r, name));
        }
        self.buttons = rects.clone();
        let sc = self.scale120.max(120) as f32 / 120.0;
        let (bw, bh) = (((self.win.0 as f32) * sc).ceil() as u32, ((self.win.1 as f32) * sc).ceil() as u32);
        let frame = draw::Frame {
            screen: s.scale(sc),
            corner: 0.12 * s.w.min(s.h) * sc,
            bezel: m * k * sc,
            buttons: rects.iter().map(|(r, _)| r.scale(sc)).collect(),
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
                self.present();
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

    fn dmabuf_active(&self) -> bool {
        self.dmabuf_client.is_some() && !self.dmabuf_disabled
    }

    fn try_connect_dmabuf(&mut self) -> bool {
        if self.dmabuf_disabled || self.args.force_shm || self.linux_dmabuf.is_none() || !dmabuf::available() {
            return false;
        }
        if self.dmabuf_client.is_some() {
            return true;
        }
        match dmabuf::Client::connect(&self.args.dmabuf) {
            Ok(c) => {
                if self.args.stats {
                    eprintln!("isim-view: connected zero-copy dma-buf {}", self.args.dmabuf.display());
                }
                self.dmabuf_client = Some(c);
                // Stop shm waiter so simfb does not copy 12 MB frames into simfb.ring while dma-buf is active
                self.waiter = None;
                true
            }
            Err(_) => false,
        }
    }

    fn drop_dmabuf(&mut self, disable: bool, efd: i32) {
        self.dmabuf_client = None;
        self.dmabuf_pending = None;
        for (_, mut e) in self.dmabuf_surfaces.drain() {
            if let Some(b) = e.buf.take() {
                b.destroy();
            }
        }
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

    fn handle_dmabuf_readable(&mut self, efd: i32) {
        let evs = match self.dmabuf_client.as_mut() {
            Some(c) => match c.drain() {
                Ok(v) => v,
                Err(e) => {
                    if self.args.stats {
                        eprintln!("isim-view: dma-buf closed ({e}), waiting for reconnect / falling back to shm");
                    }
                    self.drop_dmabuf(false, efd);
                    self.present();
                    return;
                }
            },
            None => return,
        };
        let mut latest_frame = None;
        for ev in evs {
            match ev {
                dmabuf::Event::Surface(sm) => {
                    match dmabuf::export_dmabuf(sm.memfd.as_raw_fd(), sm.offset, sm.alloc_size, sm.stride, sm.h) {
                        Ok((dmabuf_fd, plane_off)) => {
                            if let Some(ld) = &self.linux_dmabuf {
                                let params = ld.create_params(&self.qh, sm.sid);
                                params.add(dmabuf_fd.as_fd(), 0, plane_off, sm.stride, 0, 0);
                                params.create(sm.w as i32, sm.h as i32, sm.fourcc, DmabufFlags::empty());
                                if let Some(mut old) = self.dmabuf_surfaces.insert(
                                    sm.sid,
                                    DmabufEntry { buf: None, _dmabuf_fd: dmabuf_fd, w: sm.w, h: sm.h, stride: sm.stride },
                                ) {
                                    if let Some(b) = old.buf.take() {
                                        b.destroy();
                                    }
                                }
                            }
                        }
                        Err(err) => {
                            eprintln!("isim-view: dma-buf import failed ({err}); falling back to wl_shm");
                            self.drop_dmabuf(true, efd);
                            self.present();
                            return;
                        }
                    }
                }
                dmabuf::Event::Frame(fm) => {
                    latest_frame = Some(fm);
                }
            }
        }
        if let Some(fm) = latest_frame {
            self.dmabuf_pending = Some(fm);
            self.present();
        }
    }

    fn record_commit_stats(&mut self, seq: u64, t_ns: u64, dmg: (i32, i32, i32, i32), w: u32, h: u32, is_dmabuf: bool) {
        let commit_rt = now_ns(libc::CLOCK_REALTIME);
        self.stats.frames += 1;
        if is_dmabuf {
            self.stats.dmabuf_frames += 1;
        } else {
            self.stats.shm_frames += 1;
        }
        self.stats.damage_px += (dmg.2.max(0) as u64) * (dmg.3.max(0) as u64);
        self.stats.total_px += (w as u64) * (h as u64);
        if self.stats.on {
            if let Some(p) = &self.presentation {
                let _ = p.feedback(&self.screen, &self.qh, seq);
            }
            self.stats.pub_to_commit.push((commit_rt.saturating_sub(t_ns)) as f64 / 1e6);
            self.stats.pending_fb.push((seq, now_ns(self.stats.clock as libc::clockid_t)));
            if let Some((t, seq0, what)) = self.stats.last_input.take() {
                if seq > seq0 {
                    let ms = t.elapsed().as_secs_f64() * 1e3;
                    self.stats.input_lat.push(ms);
                    eprintln!("isim-view: {what} -> frame {seq} committed after {ms:.1} ms");
                } else {
                    self.stats.last_input = Some((t, seq0, what));
                }
            }
        }
    }

    /// Shows the newest frame (zero-copy dma-buf if active, else wl_shm ring with partial damage)
    fn present(&mut self) {
        if !self.configured {
            return;
        }
        if self.frame_pending {
            self.dirty = true;
            return;
        }
        if let Some(fm) = self.dmabuf_pending {
            if fm.seq == self.dmabuf_shown_seq {
                self.dmabuf_pending = None;
                return;
            }
            if let Some(entry) = self.dmabuf_surfaces.get(&fm.sid) {
                if entry.w == fm.w && entry.h == fm.h && entry.stride == fm.stride {
                    if let Some(buf) = entry.buf.clone() {
                    if (fm.w, fm.h) != self.panel {
                        self.panel = (fm.w, fm.h);
                        self.layout();
                    }
                    let dmg = fm.dmg.unwrap_or((0, 0, fm.w as i32, fm.h as i32));
                    self.screen.attach(Some(&buf), 0, 0);
                    self.screen.damage_buffer(dmg.0, dmg.1, dmg.2, dmg.3);
                    self.screen.frame(&self.qh, Cb::Screen);
                    self.record_commit_stats(fm.seq, fm.time_ns, dmg, fm.w, fm.h, true);
                    self.screen.commit();
                    self.frame_pending = true;
                    self.dmabuf_shown_seq = fm.seq;
                    self.dmabuf_pending = None;
                    return;
                    }
                }
            }
            // Waiting for zwp_linux_buffer_params_v1::Created for this surface id
            return;
        }
        if self.dmabuf_active() && self.dmabuf_shown_seq > 0 {
            return;
        }
        let Some(ring) = self.ring.clone() else { return };
        let Some(s) = ring.current() else { return };
        if let Some((idx, _)) = self.shown {
            // a republish (the same slot's seq and time moved, its pixels did not: simfb writes new frames to
            // another slot) needs no commit
            if idx == s.idx && self.slots.get(s.idx).and_then(|b| b.as_ref()).is_some_and(|b| b.key == (s.w, s.h, s.stride)) {
                self.stats.republish_skipped += 1;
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
        self.record_commit_stats(s.seq, s.t_ns, dmg, s.w, s.h, false);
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
        if self.dmabuf_active() {
            if self.stats.on {
                self.stats.last_input = Some((Instant::now(), self.dmabuf_shown_seq, what));
            }
        } else if let Some(r) = &self.ring {
            r.stamp(Duration::from_secs(3));
            if self.stats.on {
                self.stats.last_input = Some((Instant::now(), r.seq(), what));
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

    fn button_at(&self, x: f64, y: f64) -> Option<&'static str> {
        self.buttons.iter().find(|(r, _)| r.grow(4.0).contains(x as f32, y as f32)).map(|(_, n)| *n)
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
                self.bezel = !self.bezel;
                self.layout_key = None;
                if self.floating {
                    self.want_size = Some(self.size_for(SizeMode::Points(1.0)));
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
                self.rot = r;
                if self.floating && !self.fullscreen {
                    self.win = self.size_for(SizeMode::Points(self.zoom()));
                }
                self.layout_key = None;
                self.layout();
            }
        }
    }

    /// The window's size now as a factor of the phone's points (kept across a turn)
    fn zoom(&self) -> f32 {
        let (uw, uh) = self.upright_panel();
        let (bx, by) = if self.bezel { self.bezel_margins(uw, uh) } else { (0.0, 0.0) };
        let pts = (uw + 2.0 * bx).max(uh + 2.0 * by) / self.args.dev_scale;
        (self.win.0.max(self.win.1) as f32 / pts).max(0.1)
    }

    fn summary(&self) {
        let mut ru: libc::rusage = unsafe { std::mem::zeroed() };
        // SAFETY: plain getrusage
        unsafe { libc::getrusage(libc::RUSAGE_SELF, &mut ru) };
        let cpu = ru.ru_utime.tv_sec as f64 + ru.ru_utime.tv_usec as f64 / 1e6 + ru.ru_stime.tv_sec as f64 + ru.ru_stime.tv_usec as f64 / 1e6;
        let el = self.stats.started.elapsed().as_secs_f64();
        let med = |v: &Vec<f64>| {
            if v.is_empty() {
                return "-".to_string();
            }
            let mut s = v.clone();
            s.sort_by(|a, b| a.partial_cmp(b).unwrap());
            format!("median {:.1} ms, p95 {:.1} ms, n {}", s[s.len() / 2], s[(s.len() * 95 / 100).min(s.len() - 1)], s.len())
        };
        let dmg_pct = if self.stats.total_px > 0 {
            100.0 * self.stats.damage_px as f64 / self.stats.total_px as f64
        } else {
            0.0
        };
        let mode = if self.stats.dmabuf_frames > 0 && self.stats.shm_frames == 0 {
            "dmabuf"
        } else if self.stats.dmabuf_frames > 0 {
            "dmabuf+shm"
        } else {
            "shm"
        };
        let hz_str = if self.stats.present_refresh_ns > 0 {
            format!("{:.1} Hz", 1e9 / self.stats.present_refresh_ns as f64)
        } else {
            "-".to_string()
        };
        eprintln!(
            "isim-view: summary: {:.1} s, mode {mode} (dmabuf {}, shm {}), cpu {:.3} s ({:.2}%), max rss {} KB, frames {}, republishes skipped {}, avg damage {:.1}%, output {hz_str}",
            el,
            self.stats.dmabuf_frames,
            self.stats.shm_frames,
            cpu,
            100.0 * cpu / el.max(1e-9),
            ru.ru_maxrss,
            self.stats.frames,
            self.stats.republish_skipped,
            dmg_pct,
        );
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
    fn event(_: &mut Self, _: &WlBuffer, _: wl_buffer::Event, _: &(), _: &Connection, _: &QueueHandle<Self>) {}
}

impl Dispatch<ZwpLinuxDmabufV1, ()> for App {
    fn event(_: &mut Self, _: &ZwpLinuxDmabufV1, _: zwp_linux_dmabuf_v1::Event, _: &(), _: &Connection, _: &QueueHandle<Self>) {}
}

impl Dispatch<ZwpLinuxBufferParamsV1, u32> for App {
    fn event(app: &mut Self, params: &ZwpLinuxBufferParamsV1, ev: zwp_linux_buffer_params_v1::Event, sid: &u32, _: &Connection, _: &QueueHandle<Self>) {
        match ev {
            zwp_linux_buffer_params_v1::Event::Created { buffer } => {
                params.destroy();
                if let Some(entry) = app.dmabuf_surfaces.get_mut(sid) {
                    if let Some(old) = entry.buf.replace(buffer) {
                        old.destroy();
                    }
                    if app.dmabuf_pending.is_some_and(|f| f.sid == *sid) {
                        app.present();
                    }
                } else {
                    buffer.destroy();
                }
            }
            zwp_linux_buffer_params_v1::Event::Failed => {
                params.destroy();
                eprintln!("isim-view: compositor rejected dma-buf surface {sid}; falling back to wl_shm");
                app.dmabuf_disabled = true;
                app.dmabuf_client = None;
                app.dmabuf_pending = None;
                for (_, mut e) in app.dmabuf_surfaces.drain() {
                    if let Some(b) = e.buf.take() {
                        b.destroy();
                    }
                }
                if let Some(r) = &app.ring {
                    r.stamp(Duration::from_secs(3));
                }
                app.present();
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
            if app.dirty {
                app.dirty = false;
                app.present();
            }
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

impl Dispatch<WpPresentationFeedback, u64> for App {
    fn event(app: &mut Self, _: &WpPresentationFeedback, ev: wp_presentation_feedback::Event, seq: &u64, _: &Connection, _: &QueueHandle<Self>) {
        let pos = app.stats.pending_fb.iter().position(|(s, _)| s == seq);
        match ev {
            wp_presentation_feedback::Event::Presented { tv_sec_hi, tv_sec_lo, tv_nsec, refresh, .. } => {
                let t = ((tv_sec_hi as u64) << 32 | tv_sec_lo as u64) * 1_000_000_000 + tv_nsec as u64;
                if refresh > 0 {
                    app.stats.present_refresh_ns = refresh;
                }
                if let Some(prev) = app.stats.last_presented_ns {
                    let dt_ms = t.saturating_sub(prev) as f64 / 1e6;
                    if dt_ms > 0.5 && dt_ms < 250.0 {
                        app.stats.present_intervals_ms.push(dt_ms);
                    }
                }
                app.stats.last_presented_ns = Some(t);
                if let Some(i) = pos {
                    let (_, c) = app.stats.pending_fb.remove(i);
                    app.stats.commit_to_present.push(t.saturating_sub(c) as f64 / 1e6);
                }
            }
            wp_presentation_feedback::Event::Discarded => {
                if let Some(i) = pos {
                    app.stats.pending_fb.remove(i);
                }
            }
            _ => {}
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
                app.present();
            }
        }
    }
}

impl Dispatch<XdgToplevel, ()> for App {
    fn event(app: &mut Self, _: &XdgToplevel, ev: xdg_toplevel::Event, _: &(), _: &Connection, _: &QueueHandle<Self>) {
        match ev {
            xdg_toplevel::Event::Configure { width, height, states } => {
                app.cfg_size = (width, height);
                let st: Vec<u32> = states.chunks_exact(4).map(|c| u32::from_ne_bytes([c[0], c[1], c[2], c[3]])).collect();
                app.fullscreen = st.contains(&(xdg_toplevel::State::Fullscreen as u32));
                let fixed = st.iter().any(|s| matches!(*s, 1 | 2 | 5 | 6 | 7 | 8)); // maximized, fullscreen, tiled
                app.floating = !fixed;
                let was = app.suspended;
                app.suspended = st.contains(&9); // suspended (xdg-shell v6): not shown at all
                if was && !app.suspended {
                    app.present();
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
                app.ptr = app.win_pos(app.ptr_surf, surface_x, surface_y);
                if let Some(d) = &app.cursor_dev {
                    d.set_shape(serial, wp_cursor_shape_device_v1::Shape::Default);
                }
            }
            wl_pointer::Event::Leave { .. } => {
                if app.drag == Drag::None {
                    app.ptr_surf = Surf::Other;
                }
            }
            wl_pointer::Event::Motion { surface_x, surface_y, .. } => {
                app.ptr = app.win_pos(app.ptr_surf, surface_x, surface_y);
                app.ptr_moved = true;
            }
            wl_pointer::Event::Button { button, state, .. } => {
                let down = matches!(state, WEnum::Value(wl_pointer::ButtonState::Pressed));
                if button != 0x110 {
                    return; // BTN_LEFT only
                }
                let (x, y) = app.ptr;
                if down && app.drag == Drag::None {
                    if app.screen_rect.contains(x as f32, y as f32) {
                        if app.alt > 0 || app.mods & 8 != 0 {
                            app.drag = Drag::Pinch;
                            app.pinch("down", x, y);
                        } else {
                            app.drag = Drag::Touch;
                            app.finger_down(x, y);
                        }
                    } else if let Some(b) = app.button_at(x, y) {
                        app.drag = Drag::Button(b);
                        app.input_mark("button");
                        app.hid.button(b, true);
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
                        app.hid.send(&format!("wheel notch {dx:.3} {dy:.3} {pnx:.5} {pny:.5}"));
                    }
                } else if app.wheel_px != (0.0, 0.0) && over {
                    // touchpad pixels over the picture as shown (logical pixels; its size in the same units)
                    let (dx, dy) = hid::unrotate_vec(app.wheel_px.0 as f32, app.wheel_px.1 as f32, app.rot);
                    let s = app.screen_rect;
                    let (pw, ph) = if app.rot % 180 == 90 { (s.h, s.w) } else { (s.w, s.h) };
                    app.input_mark("wheel");
                    app.hid.send(&format!("wheel px {dx:.2} {dy:.2} {pnx:.5} {pny:.5} {pw:.1} {ph:.1}"));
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
                for c in keys.chunks_exact(4).map(|c| u32::from_ne_bytes([c[0], c[1], c[2], c[3]])) {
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
                if app.touch_id.is_none() {
                    let s = surface.data::<Surf>().copied().unwrap_or(Surf::Other);
                    let (wx, wy) = app.win_pos(s, x, y);
                    if app.screen_rect.contains(wx as f32, wy as f32) {
                        app.touch_id = Some(id);
                        app.touch_pos = (wx, wy);
                        app.finger_down(wx, wy);
                    }
                }
            }
            wl_touch::Event::Motion { id, x, y, .. } => {
                if app.touch_id == Some(id) {
                    // touch coordinates stay the surface's the touch began on: the screen's
                    app.touch_pos = (x + app.screen_rect.x as f64, y + app.screen_rect.y as f64);
                    app.touch_moved = true;
                }
            }
            wl_touch::Event::Frame => {
                if app.touch_moved {
                    app.touch_moved = false;
                    let (x, y) = app.touch_pos;
                    app.finger("move", x, y);
                }
            }
            wl_touch::Event::Up { id, .. } => {
                if app.touch_id == Some(id) {
                    let (x, y) = app.touch_pos;
                    app.finger("up", x, y);
                    app.touch_id = None;
                }
            }
            wl_touch::Event::Cancel => {
                if app.touch_id.is_some() {
                    let (x, y) = app.touch_pos;
                    app.finger("up", x, y);
                    app.touch_id = None;
                }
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
    let linux_dmabuf: Option<ZwpLinuxDmabufV1> = if !args.force_shm && dmabuf::available() { globals.bind(&qh, 1..=5, ()).ok() } else { None };
    let wm: XdgWmBase = need("xdg_wm_base", globals.bind(&qh, 1..=6, ()));
    let viewporter: WpViewporter = need("wp_viewporter", globals.bind(&qh, 1..=1, ()));
    let fracmgr: Option<WpFractionalScaleManagerV1> = globals.bind(&qh, 1..=1, ()).ok();
    let decomgr: Option<ZxdgDecorationManagerV1> = globals.bind(&qh, 1..=1, ()).ok();
    let presentation: Option<WpPresentation> = if args.stats { globals.bind(&qh, 1..=1, ()).ok() } else { None };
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
    if let Some(d) = &decomgr {
        let deco = d.get_toplevel_decoration(&toplevel, &qh, ());
        deco.set_mode(zxdg_toplevel_decoration_v1::Mode::ServerSide);
    }
    if args.fullscreen {
        toplevel.set_fullscreen(None);
    }
    let screen = compositor.create_surface(&qh, Surf::Screen);
    let screen_sub = SUBCOMP.get().unwrap().get_subsurface(&screen, &root, &qh, ());
    screen_sub.set_desync();
    let screen_vp = viewporter.get_viewport(&screen, &qh, ());

    // the letterbox: one opaque black pixel (stretched by the root's viewport)
    let px = memfd_with("isim-view-black", &[0, 0, 0, 0xff]);
    let pool = shm.create_pool(px.as_fd(), 4, &qh, ());
    let black = pool.create_buffer(0, 1, 1, 4, wl_shm::Format::Xrgb8888, &qh, ());
    pool.destroy();

    let data_device = match (&ddm, &seat) {
        (Some(m), Some(s)) => Some(m.get_data_device(s, &qh, ())),
        _ => None,
    };

    let hid = hid::Hid::new(&args.hid);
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
        xdg_surface,
        screen,
        screen_sub,
        screen_vp,
        overlay: None,
        _frac: frac,
        black,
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
        dmabuf_surfaces: HashMap::new(),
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
        drag: Drag::None,
        touch_id: None,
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
            shm_frames: 0,
            republish_skipped: 0,
            damage_px: 0,
            total_px: 0,
            present_refresh_ns: 0,
            last_presented_ns: None,
            present_intervals_ms: vec![],
            last_input: None,
            input_lat: vec![],
            pub_to_commit: vec![],
            commit_to_present: vec![],
            pending_fb: vec![],
            clock: libc::CLOCK_MONOTONIC as u32,
            started: Instant::now(),
        },
        quit: false,
    };
    let _ = (&app.ddm, &app.seat, &app.pointer, &app.keyboard, &app.touch, &app.data_device, &app.xdg_surface);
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
    let deadline = app.args.exit_after.map(|s| Instant::now() + Duration::from_secs_f64(s));

    let mut buf = [0u8; 4096];
    while !app.quit {
        if let Err(e) = queue.dispatch_pending(&mut app) {
            die(&format!("wayland: {e}"));
        }
        if app.quit {
            break;
        }
        if let Err(e) = queue.flush() {
            die(&format!("wayland: {e}"));
        }
        let Some(guard) = queue.prepare_read() else { continue };
        let wfd = guard.connection_fd().as_raw_fd();
        // If a dma-buf Failed event just fired during dispatch, open ring / start shm waiter
        if app.dmabuf_disabled && app.waiter.is_none() {
            if app.ring.is_none() {
                app.check_ring(efd);
            } else if let Some(r) = &app.ring {
                app.waiter = Some(Waiter::start(r.clone(), efd));
            }
        }
        let dfd = app.dmabuf_client.as_ref().map_or(-1, |c| c.raw_fd());
        let mut fds = [
            libc::pollfd { fd: wfd, events: libc::POLLIN, revents: 0 },
            libc::pollfd { fd: efd, events: libc::POLLIN, revents: 0 },
            libc::pollfd { fd: ifd, events: libc::POLLIN, revents: 0 },
            libc::pollfd { fd: tfd, events: libc::POLLIN, revents: 0 },
            libc::pollfd { fd: sfd, events: libc::POLLIN, revents: 0 },
            libc::pollfd { fd: dfd, events: libc::POLLIN, revents: 0 },
        ];
        // SAFETY: poll on our fds
        let n = unsafe { libc::poll(fds.as_mut_ptr(), fds.len() as libc::nfds_t, -1) };
        if n < 0 {
            drop(guard);
            continue;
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
            app.present();
        }
        if fds[5].revents & (libc::POLLIN | libc::POLLHUP | libc::POLLERR) != 0 {
            app.handle_dmabuf_readable(efd);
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
            if deadline.is_some_and(|d| Instant::now() >= d) {
                app.quit = true;
            }
        }
        if fds[4].revents & libc::POLLIN != 0 {
            app.quit = true;
        }
    }
    app.release_all();
    if app.drag == Drag::Touch {
        let (x, y) = app.ptr;
        app.finger("up", x, y);
    }
    if app.stats.on {
        app.summary();
    }
    let _ = app.args.dev.as_os_str();
}
