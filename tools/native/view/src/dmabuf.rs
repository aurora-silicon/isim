//! Zero-copy dma-buf scanout client for simfb (host/simfb/simfb.c).
//!
//! simfb exports each swapchain IOSurface's sealed memfd once via SCM_RIGHTS over `<dev>/simfb.dmabuf.sock`, then
//! sends 56-byte frame notifications. Here each memfd is turned into a dma-buf via `/dev/udmabuf` (`UDMABUF_CREATE`,
//! aligned to the host page size — 16 KiB on Apple Silicon, 4 KiB on x86_64) and imported into the Wayland compositor
//! through `zwp_linux_dmabuf_v1` as `DRM_FORMAT_XRGB8888` linear. Zero CPU pixel copies in simfb and zero shm texture
//! uploads in the compositor.
use std::io;
use std::os::fd::{AsRawFd, FromRawFd, OwnedFd, RawFd};
use std::os::unix::ffi::OsStrExt;
use std::path::Path;
use std::sync::OnceLock;

pub const MSG_LEN: usize = 56;
pub const OP_SURFACE: u32 = 1;
pub const OP_FRAME: u32 = 2;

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

fn udmabuf_device() -> Option<&'static OwnedFd> {
    static DEV: OnceLock<Option<OwnedFd>> = OnceLock::new();
    DEV.get_or_init(|| {
        let path = std::ffi::CString::new("/dev/udmabuf").unwrap();
        // SAFETY: opening device node; owned fd stored for process lifetime
        let fd = unsafe { libc::open(path.as_ptr(), libc::O_RDWR | libc::O_CLOEXEC) };
        if fd < 0 {
            None
        } else {
            // SAFETY: valid fd just opened
            Some(unsafe { OwnedFd::from_raw_fd(fd) })
        }
    })
    .as_ref()
}

pub fn available() -> bool {
    udmabuf_device().is_some()
}

/// Converts a sealed memfd region into a dma-buf, returning `(dmabuf_fd, plane_offset)`.
pub fn export_dmabuf(memfd: RawFd, offset: u64, alloc_size: u64, stride: u32, height: u32) -> Result<(OwnedFd, u32), String> {
    let dev = udmabuf_device().ok_or_else(|| "no /dev/udmabuf".to_string())?;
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
    #[allow(dead_code)]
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
}

impl Client {
    pub fn connect(path: &Path) -> io::Result<Self> {
        let bytes = path.as_os_str().as_bytes();
        let mut addr: libc::sockaddr_un = unsafe { std::mem::zeroed() };
        if bytes.len() >= addr.sun_path.len() {
            return Err(io::Error::new(io::ErrorKind::InvalidInput, "dmabuf socket path too long"));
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
        Ok(Client { fd, buf: [0u8; MSG_LEN], have: 0, pending_fd: None })
    }

    pub fn raw_fd(&self) -> RawFd {
        self.fd.as_raw_fd()
    }

    /// Reads all currently queued messages without blocking.
    pub fn drain(&mut self) -> io::Result<Vec<Event>> {
        let mut out = Vec::new();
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
                    break;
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
                        out.push(Event::Surface(SurfaceMsg {
                            sid,
                            memfd,
                            offset: f0,
                            alloc_size: f1,
                            w,
                            h,
                            stride,
                            fourcc: f2,
                        }));
                    }
                }
                OP_FRAME => {
                    let dmg = if dw > 0 && dh > 0 {
                        Some((dx as i32, dy as i32, dw as i32, dh as i32))
                    } else {
                        None
                    };
                    out.push(Event::Frame(FrameMsg {
                        sid,
                        seq: f0,
                        time_ns: f1,
                        w,
                        h,
                        stride,
                        age_us: f2,
                        dmg,
                    }));
                }
                _ => {}
            }
        }
        Ok(out)
    }
}
