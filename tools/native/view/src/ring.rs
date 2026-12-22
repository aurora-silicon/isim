//! simfb's frame ring (docs/protocols/SIMFB.md, host/simfb/simfb.c), mapped once for the life of a boot's ring.
//!
//! The viewer never copies a frame: the ring file's descriptor becomes the window's wl_shm pool and each slot a
//! wl_buffer at its offset, so the compositor reads the pixels simfb wrote. simfb writes a slot other than the
//! latest, so the slot the window shows is not written while the compositor takes it in (it uploads a shm buffer at
//! the commit). A waiter thread sleeps on the header's seq word (FUTEX_WAIT; simfb wakes it after each publish,
//! version 2), so a still screen costs no wakeups.
use std::fs::File;
use std::io;
use std::os::fd::AsRawFd;
use std::os::unix::fs::MetadataExt;
use std::path::Path;
use std::sync::atomic::{AtomicBool, AtomicU32, AtomicU64, Ordering};
use std::sync::Arc;
use std::time::Duration;

pub const HDR: usize = 4096;
pub const MAGIC: u32 = 0x5242_4653; // "SFBR"
const WANT_AT: usize = 48;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Slot {
    pub idx: usize,
    pub seq: u64,
    pub t_ns: u64,
    pub age_us: u32,
    pub w: u32,
    pub h: u32,
    pub stride: u32,
}

impl Slot {
    // simfb advances its slot for every changed frame. A full rotation can put
    // a new frame at the displayed index, even if its dimensions are unchanged.
    pub fn is_republish(&self, idx: usize, seq: u64, nslots: u32) -> bool {
        self.idx == idx && self.seq.wrapping_sub(seq) < u64::from(nslots)
    }
}

pub struct Ring {
    pub file: File,
    /// (dev, ino) of the file mapped: a new boot's simfb renames a new ring into place
    pub ino: (u64, u64),
    pub len: usize,
    base: *mut u8,
    /// the header mapped writable (want_ns), when the file could be opened for writing
    hdr_rw: *mut u8,
    pub nslots: u32,
    pub slot_bytes: u32,
    pub version: u32,
}

// SAFETY: the mappings live as long as the Ring; the words simfb changes are read and written as atomics
unsafe impl Send for Ring {}
unsafe impl Sync for Ring {}

impl Ring {
    pub fn open(path: &Path) -> io::Result<Ring> {
        let (file, rw) = match std::fs::OpenOptions::new().read(true).write(true).open(path) {
            Ok(f) => (f, true),
            Err(_) => (File::open(path)?, false),
        };
        let st = file.metadata()?;
        let len = st.len() as usize;
        if len < HDR {
            return Err(io::Error::new(io::ErrorKind::InvalidData, "short ring"));
        }
        let fd = file.as_raw_fd();
        // SAFETY: a shared read-only mapping of the whole file, unmapped in Drop
        let base = unsafe { libc::mmap(std::ptr::null_mut(), len, libc::PROT_READ, libc::MAP_SHARED, fd, 0) };
        if base == libc::MAP_FAILED {
            return Err(io::Error::last_os_error());
        }
        let hdr_rw = if rw {
            // SAFETY: the header page, shared and writable (only want_ns is written)
            let p = unsafe { libc::mmap(std::ptr::null_mut(), HDR, libc::PROT_READ | libc::PROT_WRITE, libc::MAP_SHARED, fd, 0) };
            if p == libc::MAP_FAILED { std::ptr::null_mut() } else { p as *mut u8 }
        } else {
            std::ptr::null_mut()
        };
        let mut r = Ring { file, ino: (st.dev(), st.ino()), len, base: base as *mut u8, hdr_rw, nslots: 0, slot_bytes: 0, version: 0 };
        if r.u32(0) != MAGIC {
            return Err(io::Error::new(io::ErrorKind::InvalidData, "not a simfb ring"));
        }
        r.version = r.u32(4);
        r.nslots = r.u32(8).min(4);
        r.slot_bytes = r.u32(12);
        if r.nslots == 0 || HDR + r.nslots as usize * r.slot_bytes as usize > len {
            return Err(io::Error::new(io::ErrorKind::InvalidData, "ring smaller than its slots"));
        }
        Ok(r)
    }

    fn u32(&self, o: usize) -> u32 {
        // SAFETY: aligned, inside the mapped header
        unsafe { (*(self.base.add(o) as *const AtomicU32)).load(Ordering::Acquire) }
    }
    fn u64(&self, o: usize) -> u64 {
        // SAFETY: aligned, inside the mapped header
        unsafe { (*(self.base.add(o) as *const AtomicU64)).load(Ordering::Acquire) }
    }

    pub fn seq(&self) -> u64 {
        self.u64(32)
    }
    pub fn seq_word(&self) -> *const AtomicU32 {
        // SAFETY: offset 32 of the header: the low 32 bits of seq (little-endian), the futex simfb wakes
        unsafe { self.base.add(32) as *const AtomicU32 }
    }

    pub fn slot(&self, i: usize) -> Slot {
        let o = 64 + 32 * i;
        Slot { idx: i, seq: self.u64(o), t_ns: self.u64(o + 8), w: self.u32(o + 16), h: self.u32(o + 20), stride: self.u32(o + 24), age_us: self.u32(o + 28) }
    }

    /// The newest published frame, if any
    pub fn current(&self) -> Option<Slot> {
        if self.seq() == 0 {
            return None;
        }
        let i = self.u32(40) as usize;
        if i >= self.nslots as usize {
            return None;
        }
        let s = self.slot(i);
        let fits = s.w > 0 && s.h > 0 && s.stride >= s.w * 4 && s.stride as u64 * s.h as u64 <= self.slot_bytes as u64;
        (s.seq != 0 && fits).then_some(s)
    }

    pub fn slot_offset(&self, i: usize) -> usize {
        HDR + i * self.slot_bytes as usize
    }

    /// Mapped pixel slice for slot `i`, checked against ring length.
    pub fn slot_slice(&self, i: usize, len: usize) -> Option<&[u8]> {
        let off = self.slot_offset(i);
        if off.checked_add(len)? > self.len {
            return None;
        }
        // SAFETY: offset + len is inside the shared mapping alive for &self
        Some(unsafe { std::slice::from_raw_parts(self.base.add(off), len) })
    }

    /// Bounding rectangle of pixels that changed between `prev_idx` (when still holding `prev_seq`) and `curr`.
    /// Returns `None` if identical, or `Some((x, y, w, h))` in buffer coordinates. Falls back to full frame if the
    /// previous slot was overwritten or trimmed while comparing.
    pub fn diff_rect(&self, prev_idx: usize, prev_seq: u64, curr: &Slot) -> Option<(i32, i32, i32, i32)> {
        let full = Some((0, 0, curr.w as i32, curr.h as i32));
        if prev_idx >= self.nslots as usize || prev_idx == curr.idx || prev_seq == 0 {
            return full;
        }
        let prev = self.slot(prev_idx);
        if prev.seq != prev_seq || prev.w != curr.w || prev.h != curr.h || prev.stride != curr.stride {
            return full;
        }
        let bytes = (curr.stride as usize).checked_mul(curr.h as usize)?;
        let a = self.slot_slice(prev_idx, bytes)?;
        let b = self.slot_slice(curr.idx, bytes)?;
        let r = diff_pixels(a, b, curr.w, curr.h, curr.stride);
        // Verify neither slot was recycled or MADV_REMOVEd during the scan
        if self.slot(prev_idx).seq != prev_seq || self.slot(curr.idx).seq != curr.seq {
            return full;
        }
        r
    }

    /// The size of the screen as the header gives it (before any frame)
    pub fn size(&self) -> (u32, u32) {
        (self.u32(16), self.u32(20))
    }

    /// Frames wanted until now + `ahead` (simfb copies every present while it is ahead, else at most one a second)
    pub fn stamp(&self, ahead: Duration) {
        if self.hdr_rw.is_null() {
            return;
        }
        let now = std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH).unwrap_or_default();
        let until = (now + ahead).as_nanos() as u64;
        // SAFETY: aligned u64 in the writable header mapping; simfb only reads it
        unsafe { (*(self.hdr_rw.add(WANT_AT) as *const AtomicU64)).store(until, Ordering::Relaxed) };
    }

}

impl Drop for Ring {
    fn drop(&mut self) {
        // SAFETY: the mappings made in open
        unsafe {
            libc::munmap(self.base as *mut libc::c_void, self.len);
            if !self.hdr_rw.is_null() {
                libc::munmap(self.hdr_rw as *mut libc::c_void, HDR);
            }
        }
    }
}

pub fn futex_wait(word: *const AtomicU32, val: u32, timeout: Option<Duration>) {
    let ts = timeout.map(|d| libc::timespec { tv_sec: d.as_secs() as libc::time_t, tv_nsec: d.subsec_nanos() as libc::c_long });
    let tp = ts.as_ref().map_or(std::ptr::null(), |t| t as *const libc::timespec);
    // SAFETY: a shared futex on a word of a shared file mapping (simfb wakes it with FUTEX_WAKE)
    unsafe { libc::syscall(libc::SYS_futex, word, libc::FUTEX_WAIT, val, tp, std::ptr::null::<u32>(), 0u32) };
}

pub fn futex_wake(word: *const AtomicU32) {
    // SAFETY: as futex_wait
    unsafe { libc::syscall(libc::SYS_futex, word, libc::FUTEX_WAKE, i32::MAX, std::ptr::null::<libc::timespec>(), std::ptr::null::<u32>(), 0u32) };
}

/// The thread that turns the ring's publishes into eventfd writes for the main loop. Version-1 rings (no futex wake)
/// are polled every 8 ms instead.
pub struct Waiter {
    stop: Arc<AtomicBool>,
    ring: Arc<Ring>,
    th: Option<std::thread::JoinHandle<()>>,
}

impl Waiter {
    pub fn start(ring: Arc<Ring>, efd: i32) -> Waiter {
        let stop = Arc::new(AtomicBool::new(false));
        let (r, s) = (ring.clone(), stop.clone());
        // Take the baseline before returning control to the event loop. The
        // first publish can precede the waiter thread's first instruction.
        let mut last = ring.seq() as u32;
        let th = std::thread::Builder::new()
            .name("ring".into())
            .spawn(move || {
                let poll = if r.version >= 2 { None } else { Some(Duration::from_millis(8)) };
                // SAFETY: seq_word points into r's mapping, alive while r is
                let word = unsafe { &*r.seq_word() };
                while !s.load(Ordering::Acquire) {
                    futex_wait(word, last, poll);
                    let now = word.load(Ordering::Acquire);
                    if now != last && !s.load(Ordering::Acquire) {
                        last = now;
                        let one: u64 = 1;
                        // SAFETY: writing 8 bytes to the eventfd
                        unsafe { libc::write(efd, &one as *const u64 as *const libc::c_void, 8) };
                    }
                }
            })
            .expect("ring thread");
        Waiter { stop, ring, th: Some(th) }
    }
}

impl Drop for Waiter {
    fn drop(&mut self) {
        self.stop.store(true, Ordering::Release);
        if let Some(t) = self.th.take() {
            wake_and_join(self.ring.seq_word(), t);
        }
    }
}

// The shared sequence belongs to simfb. We cannot increment it to make
// FUTEX_WAIT fail if the worker was between the stop check and the syscall
// at shutdown. Retry only during teardown, with no idle wakeups in use.
fn wake_and_join(word: *const AtomicU32, thread: std::thread::JoinHandle<()>) {
    while !thread.is_finished() {
        futex_wake(word);
        std::thread::sleep(Duration::from_micros(100));
    }
    let _ = thread.join();
}

/// Fast bounding-box diff of two BGRA/XRGB framebuffers.
/// Scans top-down and bottom-up with slice equality (auto-vectorized memcmp), then tightens horizontal bounds only
/// over changed rows. Returns `None` if every pixel is identical.
pub fn diff_pixels(prev: &[u8], curr: &[u8], w: u32, h: u32, stride: u32) -> Option<(i32, i32, i32, i32)> {
    let (w, h, stride) = (w as usize, h as usize, stride as usize);
    let row_bytes = w.checked_mul(4)?;
    if w == 0 || h == 0 || stride < row_bytes {
        return None;
    }
    let need = stride.checked_mul(h)?;
    if prev.len() < need || curr.len() < need {
        return Some((0, 0, w as i32, h as i32));
    }
    let mut y_min = h;
    for y in 0..h {
        let o = y * stride;
        if prev[o..o + row_bytes] != curr[o..o + row_bytes] {
            y_min = y;
            break;
        }
    }
    if y_min == h {
        return None;
    }
    let mut y_max = y_min;
    for y in (y_min..h).rev() {
        let o = y * stride;
        if prev[o..o + row_bytes] != curr[o..o + row_bytes] {
            y_max = y;
            break;
        }
    }
    let mut x_min = w;
    let mut x_max = 0usize;
    for y in y_min..=y_max {
        let o = y * stride;
        let pa = &prev[o..o + row_bytes];
        let pb = &curr[o..o + row_bytes];
        // Only a change outside the accumulated bounds can expand them.
        // Compare those strips in bulk before locating the edge pixel.
        if x_min > 0 && pa[..x_min * 4] != pb[..x_min * 4] {
            for x in 0..x_min {
                let p = x * 4;
                if pa[p..p + 4] != pb[p..p + 4] {
                    x_min = x;
                    break;
                }
            }
        }
        if x_max < w && pa[x_max * 4..] != pb[x_max * 4..] {
            for x in (x_max..w).rev() {
                let p = x * 4;
                if pa[p..p + 4] != pb[p..p + 4] {
                    x_max = x + 1;
                    break;
                }
            }
        }
        if x_min == 0 && x_max == w {
            break;
        }
    }
    if x_min >= x_max {
        return None;
    }
    Some((x_min as i32, y_min as i32, (x_max - x_min) as i32, (y_max - y_min + 1) as i32))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn teardown_handles_a_wait_that_starts_after_the_stop_signal() {
        let seq = Arc::new(AtomicU32::new(3));
        let worker_seq = seq.clone();
        let worker = std::thread::spawn(move || {
            // Simulate preemption after the stop check. Bound the test if
            // the wakeup is lost and no further frames arrive.
            std::thread::sleep(Duration::from_millis(10));
            futex_wait(Arc::as_ptr(&worker_seq), 3, Some(Duration::from_secs(2)));
        });
        let start = std::time::Instant::now();
        wake_and_join(Arc::as_ptr(&seq), worker);
        assert!(start.elapsed() < Duration::from_secs(1));
        assert_eq!(seq.load(Ordering::Relaxed), 3);
    }

    #[test]
    fn distinguish_republish_from_slot_reuse() {
        let s = Slot { idx: 2, seq: 12, t_ns: 0, age_us: 0, w: 8, h: 4, stride: 32 };
        assert!(s.is_republish(2, 11, 3));
        assert!(!s.is_republish(2, 9, 3));
        assert!(!s.is_republish(1, 11, 3));
        assert!(!s.is_republish(2, 13, 3));
    }

    #[test]
    fn diff_expands_both_edges_on_later_rows() {
        let a = [0u8; 4 * 64];
        let mut b = a;
        for (x, y) in [(7, 0), (2, 1), (13, 1), (6, 2), (9, 3)] {
            b[y * 64 + x * 4 + 3] = 1;
        }
        assert_eq!(diff_pixels(&a, &b, 15, 4, 64), Some((2, 0, 12, 4)));
    }

    #[test]
    fn diff_identical_and_single_pixel() {
        let (w, h, stride) = (16, 12, 80); // 16*4=64 + 16 pad bytes
        let a = vec![0x22u8; stride * h];
        let mut b = a.clone();
        assert_eq!(diff_pixels(&a, &b, w as u32, h as u32, stride as u32), None);
        // Padding change only -> ignored
        b[3 * stride + 68] = 0xff;
        assert_eq!(diff_pixels(&a, &b, w as u32, h as u32, stride as u32), None);
        // Single pixel at (7, 5)
        b[5 * stride + 7 * 4 + 1] = 0x99;
        assert_eq!(diff_pixels(&a, &b, w as u32, h as u32, stride as u32), Some((7, 5, 1, 1)));
        // Second pixel at (12, 9)
        b[9 * stride + 12 * 4] = 0x11;
        assert_eq!(diff_pixels(&a, &b, w as u32, h as u32, stride as u32), Some((7, 5, 6, 5)));
    }
}
