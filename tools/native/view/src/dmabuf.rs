//! Zero-copy dma-buf scanout client for simfb (host/simfb/simfb.c).
//!
//! simfb exports each swapchain IOSurface's sealed memfd once via SCM_RIGHTS over `<dev>/simfb.dmabuf.sock`, then
//! sends 56-byte frame notifications. Here each memfd is turned into a dma-buf via `/dev/udmabuf` (`UDMABUF_CREATE`,
//! aligned to the host page size — 16 KiB on Apple Silicon, 4 KiB on x86_64) and imported into the Wayland compositor
//! through `zwp_linux_dmabuf_v1` as `DRM_FORMAT_XRGB8888` linear. Zero CPU pixel copies in simfb and zero shm texture
//! uploads in the compositor.
//!
//! Where the user cannot open `/dev/udmabuf`, or the compositor takes no dma-bufs, the same memfds go to it as `wl_shm`
//! pools ([`shareable`]): the same frames and releases, still no copy in simfb, and one in the compositor for each frame.
//!
//! The viewer says HELLO with [`HELLO_RELEASES`] once connected and then RELEASEs every surface it was shown once
//! the compositor is done with it, so simfb never lets CoreAnimation render into a buffer still on screen (udmabuf
//! has no implicit fences).
use std::io;
use std::os::fd::{AsRawFd, FromRawFd, OwnedFd, RawFd};
use std::path::Path;
use std::sync::OnceLock;

pub const MSG_LEN: usize = 56;
pub const OP_SURFACE: u32 = 1;
pub const OP_FRAME: u32 = 2;
/// Viewer to simfb, once after connect: `f0` [`HELLO_RELEASES`] says this viewer sends RELEASEs, so simfb holds
/// each surface it names in a FRAME until the viewer releases it.
pub const OP_HELLO: u32 = 3;
/// Viewer to simfb: surface `sid` is free as of FRAME seq `f0`. The compositor released its wl_buffer, the viewer
/// skipped that FRAME without attaching it, or the viewer destroyed the buffer.
pub const OP_RELEASE: u32 = 4;
/// Viewer to simfb: a FRAME was shown, see [`shown`].
pub const OP_SHOWN: u32 = 5;
pub const HELLO_RELEASES: u64 = 1;
/// Bytes simfb has not read yet past which the viewer gives up on the connection.
const MAX_UNSENT: usize = 256 * MSG_LEN;

/// A viewer to simfb message in the `dmabuf_msg` layout: op, sid and f0, the rest zero.
pub fn encode(op: u32, sid: u32, f0: u64) -> [u8; MSG_LEN] {
    let mut b = [0u8; MSG_LEN];
    b[0..4].copy_from_slice(&op.to_le_bytes());
    b[4..8].copy_from_slice(&sid.to_le_bytes());
    b[8..16].copy_from_slice(&f0.to_le_bytes());
    b
}

/// The display showed FRAME `seq` of surface `sid`: the time from the FRAME to that refresh and to the viewer's commit,
/// and the display's refresh period, all in ns. simfb keeps the frames after it clear of the compositor's deadline.
pub fn shown(sid: u32, seq: u64, shown: u64, commit: u32, refresh: u32) -> [u8; MSG_LEN] {
    let mut b = encode(OP_SHOWN, sid, seq);
    b[16..24].copy_from_slice(&shown.to_le_bytes());
    b[24..28].copy_from_slice(&commit.to_le_bytes());
    b[28..32].copy_from_slice(&refresh.to_le_bytes());
    b
}

/// What the viewer owes simfb for one surface's wl_buffer: the newest FRAME seq it attached, or skipped while the
/// compositor held the buffer, until the compositor releases it.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct Hold(Option<u64>);

impl Hold {
    /// The buffer was attached for FRAME `seq`: the compositor holds it until `wl_buffer.release`.
    pub fn attach(&mut self, seq: u64) {
        self.0 = Some(self.0.map_or(seq, |s| s.max(seq)));
    }

    /// FRAME `seq` of this surface was skipped without being attached: the seq to RELEASE now, or none while the
    /// compositor still holds the buffer, whose release then carries `seq`.
    pub fn skip(&mut self, seq: u64) -> Option<u64> {
        match &mut self.0 {
            Some(s) => {
                *s = (*s).max(seq);
                None
            }
            None => Some(seq),
        }
    }

    /// The compositor released the buffer, or the viewer destroys it: the seq to RELEASE, if it was held.
    pub fn end(&mut self) -> Option<u64> {
        self.0.take()
    }
}

#[repr(C)]
struct UdmabufCreate {
    memfd: u32,
    flags: u32,
    offset: u64,
    size: u64,
}

const UDMABUF_FLAGS_CLOEXEC: u32 = 0x01;
/// `_IOW('u', 0x42, struct udmabuf_create)`
const UDMABUF_CREATE: libc::c_ulong =
    (1 << 30) | ((std::mem::size_of::<UdmabufCreate>() as libc::c_ulong) << 16) | (0x75 << 8) | 0x42;

fn host_page_size() -> u64 {
    static PS: OnceLock<u64> = OnceLock::new();
    *PS.get_or_init(|| {
        // SAFETY: plain sysconf query
        let n = unsafe { libc::sysconf(libc::_SC_PAGESIZE) };
        if n > 0 { n as u64 } else { 4096 }
    })
}

fn udmabuf_device() -> Result<&'static OwnedFd, &'static str> {
    static DEV: OnceLock<Result<OwnedFd, String>> = OnceLock::new();
    DEV.get_or_init(|| {
        let path = std::ffi::CString::new("/dev/udmabuf").unwrap();
        // SAFETY: opening device node; owned fd stored for process lifetime
        let fd = unsafe { libc::open(path.as_ptr(), libc::O_RDWR | libc::O_CLOEXEC) };
        if fd < 0 {
            Err(io::Error::last_os_error().to_string())
        } else {
            // SAFETY: valid fd just opened
            Ok(unsafe { OwnedFd::from_raw_fd(fd) })
        }
    })
    .as_ref()
    .map_err(String::as_str)
}

/// Err: why `/dev/udmabuf` cannot be used.
pub fn available() -> Result<(), &'static str> {
    udmabuf_device().map(|_| ())
}

/// The size of a `wl_shm` pool over `memfd` that holds the surface. A pool the compositor cannot map ends the
/// connection, so it is mapped here first, as it will be.
pub fn shareable(memfd: RawFd, offset: u64, stride: u32, height: u32) -> Result<i32, String> {
    let end = offset.saturating_add(u64::from(stride) * u64::from(height));
    let size = i32::try_from(end).map_err(|_| format!("the surface ends at {end}, past a wl_shm pool"))?;
    // SAFETY: fstat on valid memfd
    let mut st: libc::stat = unsafe { std::mem::zeroed() };
    if unsafe { libc::fstat(memfd, &mut st) } != 0 || (st.st_size.max(0) as u64) < end {
        return Err(format!("memfd too small: file_len={}, need={end}", st.st_size));
    }
    // SAFETY: a new mapping, never read, unmapped at once
    unsafe {
        let p = libc::mmap(std::ptr::null_mut(), size as usize, libc::PROT_READ | libc::PROT_WRITE, libc::MAP_SHARED, memfd, 0);
        if p == libc::MAP_FAILED {
            return Err(format!("mmap: {}", io::Error::last_os_error()));
        }
        libc::munmap(p, size as usize);
    }
    Ok(size)
}

/// Converts a sealed memfd region into a dma-buf, returning `(dmabuf_fd, plane_offset)`.
pub fn export_dmabuf(memfd: RawFd, offset: u64, alloc_size: u64, stride: u32, height: u32) -> Result<(OwnedFd, u32), String> {
    let dev = udmabuf_device().map_err(|e| format!("/dev/udmabuf: {e}"))?;
    let ps = host_page_size();
    let aligned_off = offset & !(ps - 1);
    let plane_off = (offset - aligned_off) as u32;
    let min_bytes = (stride as u64).saturating_mul(height as u64);
    let need_end = offset.saturating_add(min_bytes.max(alloc_size));

    let mut st: libc::stat = unsafe { std::mem::zeroed() };
    // SAFETY: fstat on valid memfd
    if unsafe { libc::fstat(memfd, &mut st) } != 0 {
        return Err(format!("fstat(memfd): {}", io::Error::last_os_error()));
    }
    let file_len = st.st_size.max(0) as u64;
    let clamped_end = need_end.min(file_len);
    let mut aligned_end = clamped_end.saturating_add(ps - 1) & !(ps - 1);
    if aligned_end > file_len {
        aligned_end = file_len & !(ps - 1);
    }
    if aligned_end < offset.saturating_add(min_bytes) || aligned_end <= aligned_off {
        return Err(format!(
            "memfd too small: file_len={file_len}, offset={offset}, need={min_bytes}, page={ps}"
        ));
    }
    let aligned_size = aligned_end - aligned_off;
    let arg = UdmabufCreate {
        memfd: memfd as u32,
        flags: UDMABUF_FLAGS_CLOEXEC,
        offset: aligned_off,
        size: aligned_size,
    };
    // SAFETY: ioctl reads arg and returns a new owned fd
    let fd = unsafe { libc::ioctl(dev.as_raw_fd(), UDMABUF_CREATE, &arg) };
    if fd < 0 {
        let e = io::Error::last_os_error();
        return Err(format!("UDMABUF_CREATE({aligned_off} +{aligned_size}): {e}"));
    }
    // SAFETY: valid fd returned by UDMABUF_CREATE
    Ok((unsafe { OwnedFd::from_raw_fd(fd) }, plane_off))
}

#[derive(Debug)]
pub struct SurfaceMsg {
    pub sid: u32,
    pub memfd: OwnedFd,
    pub offset: u64,
    pub alloc_size: u64,
    pub w: u32,
    pub h: u32,
    pub stride: u32,
    pub fourcc: u32,
}

#[derive(Clone, Copy, Debug)]
pub struct FrameMsg {
    pub sid: u32,
    pub seq: u64,
    pub time_ns: u64,
    pub w: u32,
    pub h: u32,
    pub stride: u32,
    pub age_us: u32,
    pub dmg: Option<(i32, i32, i32, i32)>,
}

#[derive(Debug)]
pub enum Event {
    Surface(SurfaceMsg),
    Frame(FrameMsg),
}

pub struct Client {
    fd: OwnedFd,
    buf: [u8; MSG_LEN],
    have: usize,
    pending_fd: Option<OwnedFd>,
    unsent: Vec<u8>,
}

impl Client {
    pub fn connect(path: &Path) -> io::Result<Self> {
        let fd = crate::connect_nonblocking(path)?;
        Ok(Client { fd, buf: [0u8; MSG_LEN], have: 0, pending_fd: None, unsent: Vec::new() })
    }

    pub fn send(&mut self, op: u32, sid: u32, f0: u64) -> io::Result<()> {
        self.send_msg(&encode(op, sid, f0))
    }

    /// Sends a message to simfb, after any the socket did not take yet.
    pub fn send_msg(&mut self, msg: &[u8; MSG_LEN]) -> io::Result<()> {
        if self.unsent.len() >= MAX_UNSENT {
            return Err(io::Error::other("simfb stopped reading the dma-buf socket"));
        }
        self.unsent.extend_from_slice(msg);
        self.flush()
    }

    /// Sends what the socket takes now; the rest goes with the next send or flush.
    pub fn flush(&mut self) -> io::Result<()> {
        match crate::flush_pending(&self.fd, &mut self.unsent) {
            Err(e) if e.raw_os_error() == Some(libc::ENOTCONN) => Ok(()), // still connecting
            result => result,
        }
    }

    /// A queued RELEASE can be the only thing keeping simfb from sending
    /// another frame. Stop polling for writes as soon as the queue drains.
    pub fn poll_events(&self) -> libc::c_short {
        if self.unsent.is_empty() { libc::POLLIN } else { libc::POLLIN | libc::POLLOUT }
    }

    pub fn raw_fd(&self) -> RawFd {
        self.fd.as_raw_fd()
    }

    /// Keep partial messages and their fds across wakeups. No per-frame event list.
    pub fn next_event(&mut self) -> io::Result<Option<Event>> {
        loop {
            let mut iov = libc::iovec {
                iov_base: self.buf[self.have..].as_mut_ptr() as *mut libc::c_void,
                iov_len: MSG_LEN - self.have,
            };
            let mut cbuf = [0u64; 8]; // aligned control buffer for SCM_RIGHTS
            let mut msg: libc::msghdr = unsafe { std::mem::zeroed() };
            msg.msg_iov = &mut iov;
            msg.msg_iovlen = 1;
            msg.msg_control = cbuf.as_mut_ptr() as *mut libc::c_void;
            msg.msg_controllen = std::mem::size_of_val(&cbuf) as _;

            // SAFETY: nonblocking recvmsg into our stack/struct buffers
            let n = unsafe { libc::recvmsg(self.fd.as_raw_fd(), &mut msg, libc::MSG_DONTWAIT | libc::MSG_CMSG_CLOEXEC) };
            if n < 0 {
                let e = io::Error::last_os_error();
                if e.kind() == io::ErrorKind::WouldBlock {
                    return Ok(None);
                }
                if e.kind() == io::ErrorKind::Interrupted {
                    continue;
                }
                return Err(e);
            }
            if n == 0 {
                return Err(io::Error::new(io::ErrorKind::UnexpectedEof, "simfb dmabuf closed"));
            }

            // Extract any received SCM_RIGHTS fd
            // SAFETY: walking cmsg headers populated by recvmsg
            unsafe {
                let mut c = libc::CMSG_FIRSTHDR(&msg);
                while !c.is_null() {
                    if (*c).cmsg_level == libc::SOL_SOCKET && (*c).cmsg_type == libc::SCM_RIGHTS {
                        let mut rfd: libc::c_int = -1;
                        std::ptr::copy_nonoverlapping(
                            libc::CMSG_DATA(c) as *const u8,
                            &mut rfd as *mut libc::c_int as *mut u8,
                            std::mem::size_of::<libc::c_int>(),
                        );
                        if rfd >= 0 {
                            self.pending_fd = Some(OwnedFd::from_raw_fd(rfd));
                        }
                    }
                    c = libc::CMSG_NXTHDR(&msg, c);
                }
            }

            self.have += n as usize;
            if self.have < MSG_LEN {
                continue;
            }
            self.have = 0;
            let fd = self.pending_fd.take();
            let b = &self.buf;
            let u32_at = |o: usize| u32::from_le_bytes(b[o..o + 4].try_into().unwrap());
            let u64_at = |o: usize| u64::from_le_bytes(b[o..o + 8].try_into().unwrap());
            let op = u32_at(0);
            let sid = u32_at(4);
            let f0 = u64_at(8);
            let f1 = u64_at(16);
            let w = u32_at(24);
            let h = u32_at(28);
            let stride = u32_at(32);
            let f2 = u32_at(36);
            let dx = u32_at(40);
            let dy = u32_at(44);
            let dw = u32_at(48);
            let dh = u32_at(52);
            match op {
                OP_SURFACE => {
                    if let Some(memfd) = fd {
                        return Ok(Some(Event::Surface(SurfaceMsg {
                            sid,
                            memfd,
                            offset: f0,
                            alloc_size: f1,
                            w,
                            h,
                            stride,
                            fourcc: f2,
                        })));
                    }
                }
                OP_FRAME => {
                    let dmg = if dw > 0 && dh > 0 {
                        Some((dx as i32, dy as i32, dw as i32, dh as i32))
                    } else {
                        None
                    };
                    return Ok(Some(Event::Frame(FrameMsg {
                        sid,
                        seq: f0,
                        time_ns: f1,
                        w,
                        h,
                        stride,
                        age_us: f2,
                        dmg,
                    })));
                }
                _ => {}
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::io::Read;
    use std::os::unix::net::UnixListener;

    #[test]
    fn messages_are_dmabuf_msgs() {
        let b = encode(OP_RELEASE, 0x1234, 0x0102_0304_0506_0708);
        assert_eq!(b.len(), 56);
        assert_eq!(b[0..4], 4u32.to_le_bytes());
        assert_eq!(b[4..8], 0x1234u32.to_le_bytes());
        assert_eq!(b[8..16], 0x0102_0304_0506_0708u64.to_le_bytes());
        assert!(b[16..].iter().all(|&x| x == 0));
        assert_eq!(encode(OP_HELLO, 0, HELLO_RELEASES)[0..16], [3, 0, 0, 0, 0, 0, 0, 0, 1, 0, 0, 0, 0, 0, 0, 0]);
        let b = shown(0x1234, 7, 0x0102_0304_0506_0708, 0x1112_1314, 8_333_333);
        assert_eq!(b[..16], encode(OP_SHOWN, 0x1234, 7)[..16]);
        assert_eq!(b[16..24], 0x0102_0304_0506_0708u64.to_le_bytes());
        assert_eq!(b[24..28], 0x1112_1314u32.to_le_bytes());
        assert_eq!(b[28..32], 8_333_333u32.to_le_bytes());
        assert!(b[32..].iter().all(|&x| x == 0));
    }

    #[test]
    fn only_a_surface_a_compositor_can_map_is_shared() {
        // SAFETY: a new memfd
        let fd = unsafe { OwnedFd::from_raw_fd(libc::memfd_create(c"t".as_ptr(), libc::MFD_CLOEXEC | libc::MFD_ALLOW_SEALING)) };
        assert_eq!(unsafe { libc::ftruncate(fd.as_raw_fd(), 65536) }, 0);
        assert_eq!(shareable(fd.as_raw_fd(), 16384, 4096, 12), Ok(65536));
        assert!(shareable(fd.as_raw_fd(), 16384, 4096, 13).unwrap_err().contains("too small"));
        assert!(shareable(fd.as_raw_fd(), 1 << 31, 4096, 1).unwrap_err().contains("past"));
        // a compositor maps it for writing too
        assert_eq!(unsafe { libc::fcntl(fd.as_raw_fd(), libc::F_ADD_SEALS, libc::F_SEAL_WRITE) }, 0);
        assert!(shareable(fd.as_raw_fd(), 0, 4096, 1).unwrap_err().contains("mmap"));
    }

    #[test]
    fn a_skipped_frame_of_a_free_surface_is_released_at_once() {
        let mut h = Hold::default();
        assert_eq!(h.skip(7), Some(7));
        assert_eq!(h.end(), None);
    }

    #[test]
    fn a_held_surface_is_released_once_with_its_newest_seq() {
        let mut h = Hold::default();
        h.attach(3);
        // skipped while the compositor still shows the buffer: owed at its release
        assert_eq!(h.skip(5), None);
        // attached again before the release: an older seq never lowers what is owed
        h.attach(4);
        assert_eq!(h.end(), Some(5));
        // a second release, or destroying the buffer after it, sends nothing
        assert_eq!(h.end(), None);
        assert_eq!(h.skip(9), Some(9));
    }

    #[test]
    fn pending_release_wakes_even_when_simfb_sends_no_more_frames() {
        use std::io::Write;
        use std::os::unix::net::UnixStream;
        let (mut tx, mut simfb) = UnixStream::pair().unwrap();
        tx.set_nonblocking(true).unwrap();
        simfb.set_read_timeout(Some(std::time::Duration::from_secs(1))).unwrap();
        let mut queued = 0;
        loop {
            match tx.write(&[0; MSG_LEN]) {
                Ok(0) => panic!("short send"),
                Ok(n) => queued += n,
                Err(e) if e.kind() == io::ErrorKind::WouldBlock => break,
                Err(e) => panic!("{e}"),
            }
        }
        let mut c = Client { fd: tx.into(), buf: [0; MSG_LEN], have: 0, pending_fd: None, unsent: vec![] };
        assert_eq!(c.poll_events(), libc::POLLIN);
        c.send(OP_RELEASE, 42, 17).unwrap();
        c.send(OP_RELEASE, 19, 18).unwrap();
        assert!(!c.unsent.is_empty());
        let mut pfd = libc::pollfd { fd: c.raw_fd(), events: c.poll_events(), revents: 0 };
        simfb.read_exact(&mut vec![0; queued]).unwrap();
        // SAFETY: one valid descriptor pointing to the live client.
        assert_eq!(unsafe { libc::poll(&mut pfd, 1, 200) }, 1);
        assert_eq!(pfd.revents, libc::POLLOUT);
        c.flush().unwrap();
        assert_eq!(c.poll_events(), libc::POLLIN);
        let mut data = [0; MSG_LEN * 2];
        simfb.read_exact(&mut data).unwrap();
        assert_eq!(data[..MSG_LEN], encode(OP_RELEASE, 42, 17));
        assert_eq!(data[MSG_LEN..], encode(OP_RELEASE, 19, 18));
    }

    #[test]
    fn hello_and_releases_reach_simfb_in_order() {
        let dir = std::env::temp_dir().join(format!("isim-view-dmabuf-test-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir(&dir).unwrap();
        let path = dir.join("simfb.dmabuf.sock");
        let listener = UnixListener::bind(&path).unwrap();
        let mut c = Client::connect(&path).unwrap();
        let (mut simfb, _) = listener.accept().unwrap();
        c.send(OP_HELLO, 0, HELLO_RELEASES).unwrap();
        c.send(OP_RELEASE, 42, 17).unwrap();
        let mut got = [0u8; 2 * MSG_LEN];
        simfb.read_exact(&mut got).unwrap();
        assert_eq!(got[..MSG_LEN], encode(OP_HELLO, 0, HELLO_RELEASES));
        assert_eq!(got[MSG_LEN..], encode(OP_RELEASE, 42, 17));
        assert!(c.unsent.is_empty());
        std::fs::remove_dir_all(&dir).unwrap();
    }
}
