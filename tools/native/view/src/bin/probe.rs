//! isim-view-probe: tap -> pixel latency through a real compositor, for testing isim-view headless.
//!
//! It drives the compositor's virtual pointer (zwlr_virtual_pointer_v1) to click at an output point and watches that
//! point with screencopy (zwlr_screencopy_manager_v1, copy_with_damage so it waits on the compositor's damage
//! instead of polling) until its colour changes. Each tap prints the CLOCK_REALTIME time of the click and the
//! latency to the first output frame showing the change, so it lines up with fakesim.log and isim-view --stats.
//!
//! Usage: isim-view-probe [--at X,Y] [--taps N] [--gap MS]   (X,Y in the output's logical coordinates; default its
//! centre)
//!        isim-view-probe keys CHORD...   (a virtual keyboard with the US keymap typing evdev codes: `35` is H,
//!        `29+42+35` is Ctrl+Shift+H; each chord is pressed in order and released in reverse; `pause:MS` waits)

use std::os::fd::{AsFd, FromRawFd, OwnedFd};
use std::time::{Duration, Instant};

use wayland_client::globals::{registry_queue_init, GlobalListContents};
use wayland_client::protocol::{wl_buffer::WlBuffer, wl_output, wl_output::WlOutput, wl_registry, wl_seat::WlSeat, wl_shm, wl_shm::WlShm, wl_shm_pool::WlShmPool};
use wayland_client::{delegate_noop, Connection, Dispatch, QueueHandle, WEnum};
use wayland_protocols_wlr::screencopy::v1::client::{zwlr_screencopy_frame_v1, zwlr_screencopy_frame_v1::ZwlrScreencopyFrameV1, zwlr_screencopy_manager_v1::ZwlrScreencopyManagerV1};
use wayland_protocols_misc::zwp_virtual_keyboard_v1::client::{zwp_virtual_keyboard_manager_v1::ZwpVirtualKeyboardManagerV1, zwp_virtual_keyboard_v1::ZwpVirtualKeyboardV1};
use wayland_protocols_wlr::virtual_pointer::v1::client::{zwlr_virtual_pointer_manager_v1::ZwlrVirtualPointerManagerV1, zwlr_virtual_pointer_v1::ZwlrVirtualPointerV1};

const BTN_LEFT: u32 = 0x110;

#[derive(Default)]
struct St {
    mode: Option<(i32, i32)>,
    scale: i32,
    buf_info: Option<(u32, u32, u32, u32)>,
    buf_done: bool,
    ready: bool,
    failed: bool,
}

impl Dispatch<wl_registry::WlRegistry, GlobalListContents> for St {
    fn event(_: &mut Self, _: &wl_registry::WlRegistry, _: wl_registry::Event, _: &GlobalListContents, _: &Connection, _: &QueueHandle<Self>) {}
}

impl Dispatch<WlOutput, ()> for St {
    fn event(st: &mut Self, _: &WlOutput, ev: wl_output::Event, _: &(), _: &Connection, _: &QueueHandle<Self>) {
        match ev {
            wl_output::Event::Mode { flags: WEnum::Value(f), width, height, .. } if f.contains(wl_output::Mode::Current) => st.mode = Some((width, height)),
            wl_output::Event::Scale { factor } => st.scale = factor,
            _ => {}
        }
    }
}

impl Dispatch<ZwlrScreencopyFrameV1, ()> for St {
    fn event(st: &mut Self, _: &ZwlrScreencopyFrameV1, ev: zwlr_screencopy_frame_v1::Event, _: &(), _: &Connection, _: &QueueHandle<Self>) {
        match ev {
            zwlr_screencopy_frame_v1::Event::Buffer { format: WEnum::Value(f), width, height, stride } => st.buf_info = Some((f as u32, width, height, stride)),
            zwlr_screencopy_frame_v1::Event::BufferDone => st.buf_done = true,
            zwlr_screencopy_frame_v1::Event::Ready { .. } => st.ready = true,
            zwlr_screencopy_frame_v1::Event::Failed => st.failed = true,
            _ => {}
        }
    }
}

delegate_noop!(St: ignore WlShm);
delegate_noop!(St: ignore WlSeat);
delegate_noop!(St: WlShmPool);
delegate_noop!(St: ignore WlBuffer);
delegate_noop!(St: ZwlrScreencopyManagerV1);
delegate_noop!(St: ZwlrVirtualPointerManagerV1);
delegate_noop!(St: ZwlrVirtualPointerV1);
delegate_noop!(St: ZwpVirtualKeyboardManagerV1);
delegate_noop!(St: ZwpVirtualKeyboardV1);

/// Types evdev key codes through zwp_virtual_keyboard_v1 with the US layout (xkbcli compile-keymap)
fn keys(chords: &[String]) {
    let conn = Connection::connect_to_env().expect("WAYLAND_DISPLAY");
    let (globals, mut q) = registry_queue_init::<St>(&conn).expect("registry");
    let qh = q.handle();
    let seat: WlSeat = globals.bind(&qh, 1..=1, ()).expect("wl_seat");
    let vkm: ZwpVirtualKeyboardManagerV1 = globals.bind(&qh, 1..=1, ()).expect("zwp_virtual_keyboard_manager_v1");
    let out = std::process::Command::new("xkbcli").args(["compile-keymap", "--layout", "us"]).output().expect("xkbcli compile-keymap");
    let mut km = out.stdout;
    km.push(0);
    // SAFETY: a fresh memfd holding the keymap for the compositor
    let fd = unsafe {
        let fd = libc::memfd_create(c"keymap".as_ptr(), libc::MFD_CLOEXEC);
        assert!(fd >= 0);
        assert_eq!(libc::write(fd, km.as_ptr() as *const libc::c_void, km.len()), km.len() as isize);
        OwnedFd::from_raw_fd(fd)
    };
    let vk = vkm.create_virtual_keyboard(&seat, &qh, ());
    vk.keymap(1, fd.as_fd(), km.len() as u32);
    let mut st = St::default();
    // the compositor takes the new keymap with a modifiers event; keys sent before it settles get lost
    vk.modifiers(0, 0, 0, 0);
    q.roundtrip(&mut st).unwrap();
    std::thread::sleep(Duration::from_millis(200));
    let t0 = Instant::now();
    let modbit = |c: u32| match c { 42 | 54 => 1, 29 | 97 => 4, 56 | 100 => 8, _ => 0 };
    for ch in chords {
        if let Some(ms) = ch.strip_prefix("pause:") {
            std::thread::sleep(Duration::from_millis(ms.parse().expect("pause:MS")));
            continue;
        }
        let codes: Vec<u32> = ch.split('+').map(|c| c.parse().expect("evdev code")).collect();
        let mut mods = 0;
        for &c in &codes {
            vk.key(ms_time(t0), c, 1);
            if modbit(c) != 0 {
                mods |= modbit(c);
                vk.modifiers(mods, 0, 0, 0);
            }
            q.roundtrip(&mut st).unwrap();
            std::thread::sleep(Duration::from_millis(20));
        }
        for &c in codes.iter().rev() {
            vk.key(ms_time(t0), c, 0);
            if modbit(c) != 0 {
                mods &= !modbit(c);
                vk.modifiers(mods, 0, 0, 0);
            }
            q.roundtrip(&mut st).unwrap();
            std::thread::sleep(Duration::from_millis(20));
        }
        println!("probe: typed {ch}");
        std::thread::sleep(Duration::from_millis(150));
    }
    vk.destroy();
    q.roundtrip(&mut st).unwrap();
}

fn rt_ns() -> u64 {
    let mut t = libc::timespec { tv_sec: 0, tv_nsec: 0 };
    // SAFETY: plain clock read
    unsafe { libc::clock_gettime(libc::CLOCK_REALTIME, &mut t) };
    t.tv_sec as u64 * 1_000_000_000 + t.tv_nsec as u64
}

fn ms_time(t0: Instant) -> u32 {
    t0.elapsed().as_millis() as u32
}

struct Shot {
    buf: WlBuffer,
    map: *const u8,
    len: usize,
}

fn main() {
    let mut at: Option<(i32, i32)> = None;
    let (mut taps, mut gap) = (10usize, 400u64);
    let argv: Vec<String> = std::env::args().skip(1).collect();
    if argv.first().map(String::as_str) == Some("keys") {
        return keys(&argv[1..]);
    }
    let mut a = argv.into_iter();
    while let Some(x) = a.next() {
        match x.as_str() {
            "--at" => {
                let v = a.next().expect("--at X,Y");
                let (x, y) = v.split_once(',').expect("--at X,Y");
                at = Some((x.parse().unwrap(), y.parse().unwrap()));
            }
            "--taps" => taps = a.next().and_then(|v| v.parse().ok()).expect("--taps N"),
            "--gap" => gap = a.next().and_then(|v| v.parse().ok()).expect("--gap MS"),
            _ => {
                eprintln!("usage: isim-view-probe [--at X,Y] [--taps N] [--gap MS]");
                std::process::exit(2)
            }
        }
    }
    let conn = Connection::connect_to_env().expect("WAYLAND_DISPLAY");
    let (globals, mut q) = registry_queue_init::<St>(&conn).expect("registry");
    let qh = q.handle();
    let shm: WlShm = globals.bind(&qh, 1..=1, ()).expect("wl_shm");
    let output: WlOutput = globals.bind(&qh, 2..=4, ()).expect("wl_output");
    let sc: ZwlrScreencopyManagerV1 = globals.bind(&qh, 3..=3, ()).expect("zwlr_screencopy_manager_v1 v3");
    let vpm: ZwlrVirtualPointerManagerV1 = globals.bind(&qh, 1..=2, ()).expect("zwlr_virtual_pointer_manager_v1");
    let seat: Option<WlSeat> = globals.bind(&qh, 1..=1, ()).ok();
    let mut st = St { scale: 1, ..Default::default() };
    q.roundtrip(&mut st).unwrap();
    let (mw, mh) = st.mode.expect("output mode");
    let (lw, lh) = (mw / st.scale.max(1), mh / st.scale.max(1));
    let (x, y) = at.unwrap_or((lw / 2, lh / 2));
    let vp = vpm.create_virtual_pointer(seat.as_ref(), &qh, ());
    eprintln!("probe: output {mw}x{mh} scale {} -> {lw}x{lh}; tapping at {x},{y}", st.scale);
    let t0 = Instant::now();

    let mut shot: Option<Shot> = None;
    let mut grab = |st: &mut St, q: &mut wayland_client::EventQueue<St>, damage: bool| -> Option<u32> {
        st.buf_info = None;
        st.buf_done = false;
        st.ready = false;
        st.failed = false;
        let frame = sc.capture_output_region(0, &output, x, y, 1, 1, &qh, ());
        while !st.buf_done && !st.failed {
            q.blocking_dispatch(st).unwrap();
        }
        let (fmt, w, h, stride) = st.buf_info?;
        let len = (stride * h) as usize;
        if shot.as_ref().map(|s| s.len) != Some(len) {
            // SAFETY: a fresh memfd sized for the copy, mapped for reading it back
            let (fd, map) = unsafe {
                let fd = libc::memfd_create(c"probe".as_ptr(), libc::MFD_CLOEXEC);
                assert!(fd >= 0);
                assert_eq!(libc::ftruncate(fd, len as i64), 0);
                let m = libc::mmap(std::ptr::null_mut(), len, libc::PROT_READ, libc::MAP_SHARED, fd, 0);
                assert_ne!(m, libc::MAP_FAILED);
                (OwnedFd::from_raw_fd(fd), m as *const u8)
            };
            let pool = shm.create_pool(fd.as_fd(), len as i32, &qh, ());
            let fmt = wl_shm::Format::try_from(fmt).unwrap_or(wl_shm::Format::Xrgb8888);
            let buf = pool.create_buffer(0, w as i32, h as i32, stride as i32, fmt, &qh, ());
            pool.destroy();
            shot = Some(Shot { buf, map, len });
        }
        let s = shot.as_ref().unwrap();
        if damage {
            frame.copy_with_damage(&s.buf);
        } else {
            frame.copy(&s.buf);
        }
        while !st.ready && !st.failed {
            q.blocking_dispatch(st).unwrap();
        }
        frame.destroy();
        if st.failed {
            return None;
        }
        // SAFETY: the compositor wrote the copy before `ready`
        Some(unsafe { std::ptr::read_unaligned(s.map as *const u32) } & 0x00FF_FFFF)
    };

    let mut lat = Vec::new();
    for i in 0..taps {
        // park the pointer on the point first so the click is all that changes the screen
        vp.motion_absolute(ms_time(t0), x as u32, y as u32, lw as u32, lh as u32);
        vp.frame();
        q.roundtrip(&mut st).unwrap();
        std::thread::sleep(Duration::from_millis(50));
        let before = grab(&mut st, &mut q, false).expect("screencopy failed");
        let click_rt = rt_ns();
        let click = Instant::now();
        vp.button(ms_time(t0), BTN_LEFT, wayland_client::protocol::wl_pointer::ButtonState::Pressed);
        vp.frame();
        conn.flush().unwrap();
        let mut after = before;
        let mut frames = 0;
        while after == before && click.elapsed() < Duration::from_secs(2) {
            after = grab(&mut st, &mut q, true).unwrap_or(before);
            frames += 1;
        }
        let ms = click.elapsed().as_secs_f64() * 1e3;
        vp.button(ms_time(t0), BTN_LEFT, wayland_client::protocol::wl_pointer::ButtonState::Released);
        vp.frame();
        conn.flush().unwrap();
        if after == before {
            println!("tap {i}: click at {click_rt}: no change within 2 s");
        } else {
            println!("tap {i}: click at {click_rt}: {before:06x} -> {after:06x} after {ms:.1} ms ({frames} damaged frames)");
            lat.push(ms);
        }
        std::thread::sleep(Duration::from_millis(gap));
    }
    if !lat.is_empty() {
        lat.sort_by(|a, b| a.partial_cmp(b).unwrap());
        let p = |f: f64| lat[((lat.len() - 1) as f64 * f).round() as usize];
        println!("probe: tap -> pixel over {} taps: min {:.1} median {:.1} p90 {:.1} max {:.1} ms", lat.len(), lat[0], p(0.5), p(0.9), lat[lat.len() - 1]);
    }
    vp.destroy();
    conn.flush().ok();
}
