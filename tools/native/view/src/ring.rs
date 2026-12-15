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
    pub w: u32,
    pub h: u32,
    pub stride: u32,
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
        Slot { idx: i, seq: self.u64(o), t_ns: self.u64(o + 8), w: self.u32(o + 16), h: self.u32(o + 20), stride: self.u32(o + 24) }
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
        let th = std::thread::Builder::new()
            .name("ring".into())
            .spawn(move || {
                let poll = if r.version >= 2 { None } else { Some(Duration::from_millis(8)) };
                // SAFETY: seq_word points into r's mapping, alive while r is
                let word = unsafe { &*r.seq_word() };
                let mut last = word.load(Ordering::Acquire);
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
        futex_wake(self.ring.seq_word());
        if let Some(t) = self.th.take() {
            let _ = t.join();
        }
    }
}
