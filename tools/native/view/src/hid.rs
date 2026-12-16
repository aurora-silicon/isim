//! Input to the phone: host/indigohid's line protocol on <device>/data/simhid.sock (docs/protocols/SIMHID.md), as
//! the launcher's hid.rs speaks it: touches normalized to the panel (0..1, origin top left), edges, keys as HID
//! keyboard usages, buttons by name, wheel, rotation.
use std::io::Write;
use std::os::unix::net::UnixStream;
use std::path::{Path, PathBuf};
use std::time::Duration;

pub struct Hid {
    path: PathBuf,
    sock: Option<UnixStream>,
    line: String,
    warned: bool,
    pub debug: bool,
}

impl Hid {
    pub fn new(path: &Path) -> Hid {
        Hid { path: path.to_path_buf(), sock: None, line: String::with_capacity(96), warned: false, debug: std::env::var_os("ISIM_VIEW_HID_DEBUG").is_some() }
    }

    /// One command line; a lost connection (the phone rebooted) is made again once, else the line is dropped
    pub fn send(&mut self, line: impl std::fmt::Display) {
        use std::fmt::Write as _;
        self.line.clear();
        writeln!(self.line, "{line}").unwrap();
        if self.debug {
            eprintln!("isim-view: hid {line}");
        }
        for _ in 0..2 {
            if self.sock.is_none() {
                // a device path too long for sun_path is a symlink to a short socket (host/indigohid listen_socket)
                let p = std::fs::canonicalize(&self.path).unwrap_or_else(|_| self.path.clone());
                match UnixStream::connect(&p) {
                    Ok(s) => {
                        let _ = s.set_write_timeout(Some(Duration::from_millis(300)));
                        self.sock = Some(s);
                        self.warned = false;
                    }
                    Err(e) => {
                        if !self.warned {
                            eprintln!("isim-view: no input socket {}: {e} (is the device booted?)", self.path.display());
                            self.warned = true;
                        }
                        return;
                    }
                }
            }
            if self.sock.as_mut().unwrap().write_all(self.line.as_bytes()).is_ok() {
                return;
            }
            self.sock = None;
        }
    }

    /// x, y: panel coordinates 0..1
    pub fn touch(&mut self, phase: &str, x: f32, y: f32, edge: Option<&str>) {
        let (x, y) = (x.clamp(0.0, 1.0), y.clamp(0.0, 1.0));
        match edge {
            Some(e) => self.send(format_args!("touch {phase} {x:.5} {y:.5} {e}")),
            None => self.send(format_args!("touch {phase} {x:.5} {y:.5}")),
        }
    }

    pub fn touch2(&mut self, phase: &str, a: (f32, f32), b: (f32, f32)) {
        let c = |v: f32| v.clamp(0.0, 1.0);
        self.send(format_args!("touch2 {phase} {:.5} {:.5} {:.5} {:.5}", c(a.0), c(a.1), c(b.0), c(b.1)));
    }

    pub fn key(&mut self, down: bool, usage: u32) {
        self.send(format_args!("key {} {usage}", if down { "down" } else { "up" }));
    }

    pub fn button(&mut self, name: &str, down: bool) {
        self.send(format_args!("button {name} {}", if down { "down" } else { "up" }));
    }

    /// Types US-ASCII text as key presses (Shift held for shifted characters), as the launcher's type_keys
    pub fn type_text(&mut self, text: &str) -> usize {
        let (hold, gap) = (Duration::from_millis(20), Duration::from_millis(30));
        let mut skipped = 0;
        for c in text.chars() {
            let Some((usage, shift)) = us_stroke(c) else {
                skipped += 1;
                continue;
            };
            if shift {
                self.key(true, 225);
                std::thread::sleep(hold);
            }
            self.key(true, usage);
            std::thread::sleep(hold);
            self.key(false, usage);
            if shift {
                std::thread::sleep(hold);
                self.key(false, 225);
            }
            std::thread::sleep(gap);
        }
        skipped
    }
}

/// Upright normalized (x, y) on a panel shown turned `rot` degrees -> the panel's coordinates (launcher hid::unrotate)
pub fn unrotate(x: f32, y: f32, rot: u32) -> (f32, f32) {
    match rot % 360 {
        270 => (y, 1.0 - x),
        90 => (1.0 - y, x),
        180 => (1.0 - x, 1.0 - y),
        _ => (x, y),
    }
}

pub fn unrotate_vec(dx: f32, dy: f32, rot: u32) -> (f32, f32) {
    match rot % 360 {
        270 => (dy, -dx),
        90 => (-dy, dx),
        180 => (-dx, -dy),
        _ => (dx, dy),
    }
}

pub fn unrotate_edge(e: &'static str, rot: u32) -> &'static str {
    const E: [&str; 4] = ["top", "right", "bottom", "left"];
    let Some(i) = E.iter().position(|n| *n == e) else { return e };
    E[(i + (rot % 360 / 90) as usize) % 4]
}

/// The edge a touch at upright normalized (x, y) begins on, for an upright screen of w x h (Apple's Simulator's rule:
/// within 4% of the width of an edge; top and bottom win in the corners)
pub fn edge_at(x: f32, y: f32, w: f32, h: f32) -> Option<&'static str> {
    let mx = 0.04;
    let my = 0.04 * w / h.max(1.0);
    if y >= 1.0 - my {
        Some("bottom")
    } else if y <= my {
        Some("top")
    } else if x <= mx {
        Some("left")
    } else if x >= 1.0 - mx {
        Some("right")
    } else {
        None
    }
}

/// The orientation names host/indigohid writes to <data>/orientation -> how far the panel is shown turned
pub fn orientation_rot(o: &str) -> Option<u32> {
    match o.trim() {
        "portrait" => Some(0),
        "landscapeLeft" => Some(90),
        "portraitUpsideDown" => Some(180),
        "landscapeRight" => Some(270),
        _ => None,
    }
}

const RUNS: [(u32, &str, &str); 3] = [
    (0x04, "abcdefghijklmnopqrstuvwxyz", "ABCDEFGHIJKLMNOPQRSTUVWXYZ"),
    (0x1e, "1234567890", "!@#$%^&*()"),
    (0x2d, "-=[]\\\0;'`,./", "_+{}|\0:\"~<>?"),
];

/// The US key that types `c` (usage, shift), as the launcher's keymap::us_stroke
pub fn us_stroke(c: char) -> Option<(u32, bool)> {
    match c {
        '\n' => return Some((0x28, false)),
        '\t' => return Some((0x2b, false)),
        ' ' => return Some((0x2c, false)),
        '\0' => return None,
        _ => {}
    }
    RUNS.iter().find_map(|&(first, plain, shifted)| {
        let at = |l: &str| l.chars().position(|x| x == c).map(|i| first + i as u32);
        at(plain).map(|u| (u, false)).or_else(|| at(shifted).map(|u| (u, true)))
    })
}

/// Linux evdev key codes (what wl_keyboard sends) -> HID keyboard page usages (the inverse of the kernel's
/// hid-input table for page 7). 0: no key there.
pub fn evdev_to_hid(code: u32) -> u32 {
    #[rustfmt::skip]
    const T: [u8; 128] = [
        0x00, 0x29, 0x1e, 0x1f, 0x20, 0x21, 0x22, 0x23, 0x24, 0x25, 0x26, 0x27, 0x2d, 0x2e, 0x2a, 0x2b, // 0-15
        0x14, 0x1a, 0x08, 0x15, 0x17, 0x1c, 0x18, 0x0c, 0x12, 0x13, 0x2f, 0x30, 0x28, 0xe0, 0x04, 0x16, // 16-31
        0x07, 0x09, 0x0a, 0x0b, 0x0d, 0x0e, 0x0f, 0x33, 0x34, 0x35, 0xe1, 0x31, 0x1d, 0x1b, 0x06, 0x19, // 32-47
        0x05, 0x11, 0x10, 0x36, 0x37, 0x38, 0xe5, 0x55, 0xe2, 0x2c, 0x39, 0x3a, 0x3b, 0x3c, 0x3d, 0x3e, // 48-63
        0x3f, 0x40, 0x41, 0x42, 0x43, 0x53, 0x47, 0x5f, 0x60, 0x61, 0x56, 0x5c, 0x5d, 0x5e, 0x57, 0x59, // 64-79
        0x5a, 0x5b, 0x62, 0x63, 0x00, 0x00, 0x64, 0x44, 0x45, 0x87, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, // 80-95
        0x58, 0xe4, 0x54, 0x46, 0xe6, 0x00, 0x4a, 0x52, 0x4b, 0x50, 0x4f, 0x4d, 0x51, 0x4e, 0x49, 0x4c, // 96-111
        0x00, 0x00, 0x00, 0x00, 0x00, 0x67, 0x00, 0x48, 0x00, 0x85, 0x00, 0x00, 0x89, 0xe3, 0xe7, 0x65, // 112-127
    ];
    // (113-115 mute / volume: the host's, never the phone's; 0x87 / 0x89 / 0x85: JIS ro / yen, keypad comma)
    T.get(code as usize).copied().unwrap_or(0) as u32
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn send_reuses_one_line_per_event() {
        use std::io::Read;
        let (sock, mut rx) = UnixStream::pair().unwrap();
        let mut hid = Hid::new(Path::new(""));
        hid.sock = Some(sock);
        hid.touch("down", 0.25, 1.1, Some("bottom"));
        hid.key(true, 4);
        drop(hid);
        let mut lines = String::new();
        rx.read_to_string(&mut lines).unwrap();
        assert_eq!(lines, "touch down 0.25000 1.00000 bottom\nkey down 4\n");
    }

    #[test]
    fn keys() {
        // KEY_A 30, KEY_ENTER 28, KEY_LEFTSHIFT 42, KEY_UP 103, KEY_LEFTMETA 125, KEY_F12 88, KEY_SPACE 57
        assert_eq!([30, 28, 42, 103, 125, 88, 57].map(evdev_to_hid), [0x04, 0x28, 0xe1, 0x52, 0xe3, 0x45, 0x2c]);
        assert_eq!(evdev_to_hid(115), 0);
        assert_eq!(evdev_to_hid(400), 0);
        for b in 0x20u8..0x7f {
            assert!(us_stroke(b as char).is_some());
        }
    }

    #[test]
    fn turns() {
        assert_eq!(unrotate(0.25, 0.1, 270), (0.1, 0.75));
        assert_eq!(unrotate(0.25, 0.1, 90), (0.9, 0.25));
        assert_eq!(unrotate_edge("top", 270), "left");
        assert_eq!(edge_at(0.5, 0.99, 1206.0, 2622.0), Some("bottom"));
        assert_eq!(edge_at(0.5, 0.5, 1206.0, 2622.0), None);
    }
}
