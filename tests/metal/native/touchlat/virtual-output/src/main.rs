//! virtual-output: a Wayland compositor with one virtual output, for touchlat.py where there is no desktop to use.
//!
//!   virtual-output SOCKET --hz 120 [--gpu /dev/dri/renderD128] [--size 3456x2234] [--scale 2] [--ticks FILE] [--picture FILE]
//!
//! It draws its clients' windows into an offscreen picture of the output's size on the host's GPU, through the host's own
//! EGL and GLES (--gpu: on that render node's GPU or not at all), and shows nothing. Its refreshes are times on CLOCK_MONOTONIC, exactly 1/hz apart. At each it takes
//! what clients have committed, answers their frame callbacks, draws and waits for the GPU; that picture's
//! presentation time (wp_presentation) is the first refresh after the GPU was done, as a page flip's would be. So a
//! commit is "shown" one to two refreshes later. No display stands behind that time: the kind it reports has no vsync
//! or hardware-clock bit. A dma-buf is released when its replacement is taken; shared memory is copied to the GPU once,
//! as the refresh takes it, and released.
//!
//! What a real session adds is not here: its display engine, a panel, other windows, a different moment within the
//! refresh to begin drawing at.
//!
//! It listens on SOCKET only (WAYLAND_DISPLAY=SOCKET), has no input devices, and ends on SIGTERM or SIGINT. At the end
//! --ticks gets a line for each refresh it drew or woke late for: its time, how late it woke, how long it took
//! until the GPU was done, how much of that was copying shared memory, and the refresh the picture was shown at (0: none), all ns; --picture gets the last output as a PPM.
//! Exit 2: no such output (GPU, socket), with the reason.
mod gl;

use gl::{Gl, Quad, Texture};
use std::collections::HashMap;
use std::io::Write;
use std::os::fd::{AsFd, AsRawFd, FromRawFd, OwnedFd, RawFd};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex};
use wayland_protocols::wp::linux_dmabuf::zv1::server::{
    zwp_linux_buffer_params_v1::{self as params, ZwpLinuxBufferParamsV1},
    zwp_linux_dmabuf_v1::{self as dmabuf, ZwpLinuxDmabufV1},
};
use wayland_protocols::wp::presentation_time::server::{
    wp_presentation::{self, WpPresentation},
    wp_presentation_feedback::{Kind, WpPresentationFeedback},
};
use wayland_protocols::wp::viewporter::server::{
    wp_viewport::{self, WpViewport},
    wp_viewporter::{self, WpViewporter},
};
use wayland_protocols::xdg::shell::server::{
    xdg_popup::XdgPopup,
    xdg_positioner::XdgPositioner,
    xdg_surface::{self, XdgSurface},
    xdg_toplevel::{self, XdgToplevel},
    xdg_wm_base::{self, XdgWmBase},
};
use wayland_server::backend::{ClientData, ClientId, ObjectId};
use wayland_server::protocol::{
    wl_buffer::{self, WlBuffer},
    wl_callback::WlCallback,
    wl_compositor::{self, WlCompositor},
    wl_output::{self, WlOutput},
    wl_region::WlRegion,
    wl_shm::{self, WlShm},
    wl_shm_pool::{self, WlShmPool},
    wl_subcompositor::{self, WlSubcompositor},
    wl_subsurface::{self, WlSubsurface},
    wl_surface::{self, WlSurface},
};
use wayland_server::{Client, DataInit, Dispatch, Display, DisplayHandle, GlobalDispatch, ListeningSocket, New, Resource};

static END: AtomicBool = AtomicBool::new(false);
const XRGB: u32 = 0x3432_5258;
const ARGB: u32 = 0x3432_5241;

fn die(why: &str) -> ! {
    eprintln!("virtual-output: {why}");
    std::process::exit(2);
}

fn now() -> i64 {
    let mut t = libc::timespec { tv_sec: 0, tv_nsec: 0 };
    // SAFETY: a valid timespec.
    unsafe { libc::clock_gettime(libc::CLOCK_MONOTONIC, &mut t) };
    t.tv_sec * 1_000_000_000 + t.tv_nsec
}

/// A wl_shm_pool's memory.
struct Pool(OwnedFd);

/// A buffer's pages of its pool.
struct Pages {
    at: *mut libc::c_void,
    len: usize,
    skip: usize,
}
// SAFETY: memory that is only read, and unmapped once.
unsafe impl Send for Pages {}
unsafe impl Sync for Pages {}
impl Drop for Pages {
    fn drop(&mut self) {
        // SAFETY: our own mapping.
        unsafe { libc::munmap(self.at, self.len) };
    }
}

enum Content {
    Dmabuf(Mutex<Option<Texture>>),
    Shm { pages: Pages, stride: i32 },
}
struct Buffer {
    content: Content,
    size: (i32, i32),
    opaque: bool,
}

/// What a commit changes: `buffer` Some(None) takes the picture away.
#[derive(Default)]
struct Changes {
    buffer: Option<Option<WlBuffer>>,
    callbacks: Vec<WlCallback>,
    feedback: Vec<WpPresentationFeedback>,
    source: Option<Option<[f64; 4]>>,
    dest: Option<Option<(i32, i32)>>,
    scale: Option<i32>,
    committed: bool,
}
impl Changes {
    /// `newer` over this one; what it replaced before it was ever taken goes back.
    fn over(&mut self, newer: Changes) {
        if newer.buffer.is_some() {
            if let Some(Some(old)) = self.buffer.take() {
                if newer.buffer.as_ref().unwrap().as_ref() != Some(&old) {
                    release(&old);
                }
            }
            self.buffer = newer.buffer;
        }
        if newer.committed {
            for f in self.feedback.drain(..) {
                f.discarded();
            }
        }
        self.callbacks.extend(newer.callbacks);
        self.feedback.extend(newer.feedback);
        self.source = newer.source.or(self.source);
        self.dest = newer.dest.or(self.dest);
        self.scale = newer.scale.or(self.scale);
        self.committed |= newer.committed;
    }
}
fn release(b: &WlBuffer) {
    if b.is_alive() {
        b.release();
    }
}

#[derive(Default)]
struct Surface {
    order: u64,
    parent: Option<ObjectId>,
    role: bool,
    at: (i32, i32),
    next_at: Option<(i32, i32)>,
    sync: bool,
    /// requests since the last commit, a synchronised subsurface's commits its parent has not committed, and commits
    /// the output has not taken
    pending: Changes,
    cached: Changes,
    ready: Changes,
    buffer: Option<WlBuffer>,
    shm: Option<Texture>,
    source: Option<[f64; 4]>,
    dest: Option<(i32, i32)>,
    scale: i32,
}

struct State {
    gl: Gl,
    surfaces: HashMap<ObjectId, Surface>,
    made: u64,
    scale: i32,
    millihertz: i32,
    failed: Option<String>,
    /// ns the last `take` spent copying shared memory
    copied: i64,
    clients: Arc<Mutex<i32>>,
}

impl State {
    fn commit(&mut self, id: &ObjectId) {
        let Some(s) = self.surfaces.get_mut(id) else { return };
        let mut changes = std::mem::take(&mut s.pending);
        changes.committed = true;
        if s.sync && s.parent.is_some() {
            s.cached.over(changes);
            return;
        }
        s.ready.over(changes);
        self.children(id);
    }

    /// A parent's commit: its subsurfaces' places, and what synchronised ones had committed.
    fn children(&mut self, id: &ObjectId) {
        let of: Vec<ObjectId> = self.surfaces.iter().filter(|(_, s)| s.parent.as_ref() == Some(id)).map(|(k, _)| k.clone()).collect();
        for k in of {
            let s = self.surfaces.get_mut(&k).unwrap();
            s.at = s.next_at.take().unwrap_or(s.at);
            if s.sync {
                let cached = std::mem::take(&mut s.cached);
                s.ready.over(cached);
                self.children(&k);
            }
        }
    }

    /// Takes what is committed; whether there was anything, and the feedback of the frame it goes into.
    fn take(&mut self, ms: u32) -> (bool, Vec<WpPresentationFeedback>) {
        let (mut any, mut feedback) = (false, Vec::new());
        self.copied = 0;
        for s in self.surfaces.values_mut() {
            if !s.ready.committed {
                continue;
            }
            any = true;
            let c = std::mem::take(&mut s.ready);
            s.source = c.source.unwrap_or(s.source);
            s.dest = c.dest.unwrap_or(s.dest);
            s.scale = c.scale.unwrap_or(s.scale);
            for done in c.callbacks {
                done.done(ms);
            }
            feedback.extend(c.feedback);
            let Some(new) = c.buffer else { continue };
            if let Some(old) = s.buffer.take() {
                if new.as_ref() != Some(&old) {
                    release(&old);
                }
            }
            let old = s.shm.take();
            match new.as_ref().and_then(|b| Some((b, b.data::<Buffer>()?))) {
                Some((b, Buffer { content: Content::Shm { pages, stride }, size, .. })) => {
                    let begun = now();
                    // SAFETY: mapped, and within the file's size when it was made.
                    let pixels = unsafe { std::slice::from_raw_parts(pages.at.cast::<u8>().add(pages.skip), pages.len - pages.skip) };
                    s.shm = Some(self.gl.upload(pixels, *stride, *size, old));
                    self.copied += now() - begun;
                    release(b);
                }
                _ => {
                    if let Some(t) = old {
                        self.gl.free(t);
                    }
                }
            }
            s.buffer = new;
        }
        (any, feedback)
    }

    fn draw(&mut self) -> Result<(), String> {
        let mut order: Vec<&ObjectId> = self.surfaces.iter().filter(|(_, s)| s.role || s.parent.is_some()).map(|(k, _)| k).collect();
        order.sort_by_key(|k| self.surfaces[*k].order);
        // held until the draw is done, so that a texture lives as long
        let buffers: Vec<_> = order.iter().filter_map(|k| {
            let s = &self.surfaces[*k];
            let b = s.buffer.as_ref()?;
            let data = b.data::<Buffer>()?;
            let (bw, bh) = data.size;
            let [sx, sy, sw, sh] = s.source.unwrap_or([0.0, 0.0, bw as f64 / s.scale as f64, bh as f64 / s.scale as f64]);
            let (w, h) = s.dest.unwrap_or((sw as i32, sh as i32));
            // places add up to the window's, which is in the middle of the output
            let (mut x, mut y, mut at) = (0, 0, *k);
            while let Some(s) = self.surfaces.get(at) {
                x += s.at.0;
                y += s.at.1;
                match &s.parent {
                    Some(p) => at = p,
                    None => break,
                }
            }
            let top = self.surfaces.get(at)?;
            let (tw, th) = top.dest.or_else(|| Some(top.buffer.as_ref()?.data::<Buffer>()?.size)).unwrap_or((0, 0));
            let k = self.scale;
            let to = [((self.gl.size.0 - tw * k) / 2 + x * k) as f32, ((self.gl.size.1 - th * k) / 2 + y * k) as f32, (w * k) as f32, (h * k) as f32];
            let (fw, fh) = (bw as f64 / s.scale as f64, bh as f64 / s.scale as f64);
            Some((s, data, to, [(sx / fw) as f32, (sy / fh) as f32, (sw / fw) as f32, (sh / fh) as f32]))
        }).collect();
        let held: Vec<_> = buffers.iter().map(|(s, data, to, from)| {
            let guard = match &data.content {
                Content::Dmabuf(t) => Some(t.lock().unwrap()),
                Content::Shm { .. } => None,
            };
            (guard, *s, data.opaque, *to, *from)
        }).collect();
        let quads: Vec<Quad> = held.iter().filter_map(|(guard, s, opaque, to, from)| {
            let texture = match guard {
                Some(g) => g.as_ref()?,
                None => s.shm.as_ref()?,
            };
            Some(Quad { texture, opaque: *opaque, to: *to, from: *from })
        }).collect();
        // SAFETY of the borrow: `draw` touches only the output's own names.
        let gl: *mut Gl = &mut self.gl;
        unsafe { (*gl).draw(&quads) }
    }

    fn drop_buffer(&mut self, data: &Buffer) {
        if let Content::Dmabuf(t) = &data.content {
            if let Some(t) = t.lock().unwrap().take() {
                self.gl.free(t);
            }
        }
    }
}

impl Pool {
    /// `need` bytes at `offset`, or None where the file does not hold them. A client that shrinks its file later ends this
    /// process (SIGBUS): it serves one client, isim-view, which does not.
    fn pages(&self, offset: i64, need: usize) -> Option<Pages> {
        // SAFETY: a new read-only mapping of a live descriptor, whose size is checked.
        unsafe {
            let mut st: libc::stat = std::mem::zeroed();
            if libc::fstat(self.0.as_raw_fd(), &mut st) != 0 || offset + need as i64 > st.st_size {
                return None;
            }
            let skip = (offset % libc::sysconf(libc::_SC_PAGESIZE)) as usize;
            let (at, len) = (offset - skip as i64, skip + need);
            let at = libc::mmap(std::ptr::null_mut(), len, libc::PROT_READ, libc::MAP_SHARED, self.0.as_raw_fd(), at);
            (at != libc::MAP_FAILED).then_some(Pages { at, len, skip })
        }
    }
}

struct Peer(Arc<Mutex<i32>>);
impl ClientData for Peer {
    fn initialized(&self, _: ClientId) {
        *self.0.lock().unwrap() += 1;
    }
    fn disconnected(&self, _: ClientId, why: wayland_server::backend::DisconnectReason) {
        *self.0.lock().unwrap() -= 1;
        eprintln!("virtual-output: a client left ({why:?})");
    }
}

macro_rules! global {
    ($($i:ty: |$s:ident, $r:ident| $then:expr;)*) => {$(
        impl GlobalDispatch<$i, ()> for State {
            fn bind($s: &mut Self, _: &DisplayHandle, _: &Client, new: New<$i>, _: &(), init: &mut DataInit<'_, Self>) {
                let $r = init.init(new, ());
                $then;
            }
        }
    )*};
}
global! {
    WlCompositor: |_s, _r| ();
    WlSubcompositor: |_s, _r| ();
    WlShm: |_s, r| { r.format(wl_shm::Format::Argb8888); r.format(wl_shm::Format::Xrgb8888) };
    WlOutput: |s, r| {
        r.geometry(0, 0, 0, 0, wl_output::Subpixel::Unknown, "isim".into(), "virtual".into(), wl_output::Transform::Normal);
        r.mode(wl_output::Mode::Current | wl_output::Mode::Preferred, s.gl.size.0, s.gl.size.1, s.millihertz);
        if r.version() >= 2 { r.scale(s.scale); r.done(); }
    };
    XdgWmBase: |_s, _r| ();
    WpViewporter: |_s, _r| ();
    WpPresentation: |_s, r| r.clock_id(libc::CLOCK_MONOTONIC as u32);
    ZwpLinuxDmabufV1: |_s, r| for f in [XRGB, ARGB] {
        r.format(f);
        if r.version() >= 3 { r.modifier(f, 0, 0); }
    };
}
macro_rules! requests {
    ($($i:ty, $d:ty: |$s:ident, $r:ident, $q:ident, $data:ident, $init:ident| $then:expr;)*) => {$(
        impl Dispatch<$i, $d> for State {
            fn request($s: &mut Self, _: &Client, $r: &$i, $q: <$i as Resource>::Request, $data: &$d, _: &DisplayHandle, $init: &mut DataInit<'_, Self>) {
                $then;
            }
        }
    )*};
}
type Fds = Mutex<Option<(OwnedFd, u32, u32, u64)>>;
requests! {
    WlCompositor, (): |s, _r, q, _d, init| match q {
        wl_compositor::Request::CreateSurface { id } => {
            let r = init.init(id, ());
            s.made += 1;
            s.surfaces.insert(r.id(), Surface { order: s.made, scale: 1, ..Default::default() });
        }
        wl_compositor::Request::CreateRegion { id } => { init.init(id, ()); }
        _ => {}
    };
    WlRegion, (): |_s, _r, _q, _d, _i| ();
    WlOutput, (): |_s, _r, _q, _d, _i| ();
    WlCallback, (): |_s, _r, _q, _d, _i| ();
    WpPresentationFeedback, (): |_s, _r, _q, _d, _i| ();
    WlSubcompositor, (): |s, _r, q, _d, init| if let wl_subcompositor::Request::GetSubsurface { id, surface, parent } = q {
        init.init(id, surface.id());
        if let Some(x) = s.surfaces.get_mut(&surface.id()) {
            (x.parent, x.sync) = (Some(parent.id()), true);
        }
    };
    WlSubsurface, ObjectId: |s, _r, q, id, _i| if let Some(x) = s.surfaces.get_mut(id) {
        match q {
            wl_subsurface::Request::SetPosition { x: px, y } => x.next_at = Some((px, y)),
            wl_subsurface::Request::SetSync => x.sync = true,
            wl_subsurface::Request::SetDesync => {
                x.sync = false;
                let cached = std::mem::take(&mut x.cached);
                x.ready.over(cached);
            }
            wl_subsurface::Request::Destroy => x.parent = None,
            _ => {} // placed in the order they were made: all isim-view needs
        }
    };
    WlShm, (): |_s, _r, q, _d, init| if let wl_shm::Request::CreatePool { id, fd, .. } = q {
        init.init(id, Arc::new(Pool(fd)));
    };
    WlShmPool, Arc<Pool>: |_s, r, q, pool, init| if let wl_shm_pool::Request::CreateBuffer { id, offset, width, height, stride, format } = q {
        if width <= 0 || height <= 0 || width > 16384 || height > 16384 || offset < 0 || stride < width * 4 || stride % 4 != 0 {
            r.post_error(wl_shm::Error::InvalidStride, "bad size");
            return;
        }
        let opaque = format == wayland_server::WEnum::Value(wl_shm::Format::Xrgb8888);
        let Some(pages) = pool.pages(i64::from(offset), stride as usize * (height as usize - 1) + width as usize * 4) else {
            r.post_error(wl_shm::Error::InvalidFd, "a buffer past its pool's end");
            return;
        };
        init.init(id, Buffer { content: Content::Shm { pages, stride }, size: (width, height), opaque });
    };
    ZwpLinuxDmabufV1, (): |_s, _r, q, _d, init| match q {
        dmabuf::Request::CreateParams { params_id } => { init.init(params_id, Fds::default()); }
        _ => {}
    };
    WpViewporter, (): |_s, _r, q, _d, init| if let wp_viewporter::Request::GetViewport { id, surface } = q { init.init(id, surface.id()); };
    WpViewport, ObjectId: |s, _r, q, id, _i| if let Some(x) = s.surfaces.get_mut(id) {
        match q {
            wp_viewport::Request::SetSource { x: sx, y, width, height } => x.pending.source = Some((width > 0.0).then_some([sx, y, width, height])),
            wp_viewport::Request::SetDestination { width, height } => x.pending.dest = Some((width > 0).then_some((width, height))),
            wp_viewport::Request::Destroy => (x.pending.source, x.pending.dest) = (Some(None), Some(None)),
            _ => {}
        }
    };
    WpPresentation, (): |s, _r, q, _d, init| if let wp_presentation::Request::Feedback { surface, callback } = q {
        let f = init.init(callback, ());
        if let Some(x) = s.surfaces.get_mut(&surface.id()) { x.pending.feedback.push(f); }
    };
    XdgWmBase, (): |s, _r, q, _d, init| match q {
        xdg_wm_base::Request::GetXdgSurface { id, surface } => {
            if let Some(x) = s.surfaces.get_mut(&surface.id()) { x.role = true; }
            init.init(id, ());
        }
        xdg_wm_base::Request::CreatePositioner { id } => { init.init(id, ()); }
        _ => {}
    };
    XdgPositioner, (): |_s, _r, _q, _d, _i| ();
    XdgPopup, (): |_s, _r, _q, _d, _i| ();
    XdgSurface, (): |s, r, q, _d, init| match q {
        xdg_surface::Request::GetToplevel { id } => {
            let t = init.init(id, r.clone());
            s.configure(&t, r, false);
        }
        xdg_surface::Request::GetPopup { id, .. } => { init.init(id, ()).popup_done(); }
        _ => {}
    };
    XdgToplevel, XdgSurface: |s, r, q, xs, _i| match q {
        xdg_toplevel::Request::SetFullscreen { .. } => s.configure(r, xs, true),
        xdg_toplevel::Request::UnsetFullscreen => s.configure(r, xs, false),
        _ => {}
    };
}
impl State {
    fn configure(&self, t: &XdgToplevel, xs: &XdgSurface, full: bool) {
        let mut states = (xdg_toplevel::State::Activated as u32).to_ne_bytes().to_vec();
        let mut size = (0, 0);
        if full {
            states.extend((xdg_toplevel::State::Fullscreen as u32).to_ne_bytes());
            size = (self.gl.size.0 / self.scale, self.gl.size.1 / self.scale);
        }
        t.configure(size.0, size.1, states);
        xs.configure(1);
    }
}

impl Dispatch<WlSurface, ()> for State {
    fn request(s: &mut Self, _: &Client, r: &WlSurface, q: wl_surface::Request, _: &(), _: &DisplayHandle, init: &mut DataInit<'_, Self>) {
        let id = r.id();
        let Some(x) = s.surfaces.get_mut(&id) else { return };
        match q {
            wl_surface::Request::Attach { buffer, .. } => x.pending.buffer = Some(buffer),
            wl_surface::Request::Frame { callback } => x.pending.callbacks.push(init.init(callback, ())),
            wl_surface::Request::SetBufferScale { scale } => x.pending.scale = Some(scale.max(1)),
            wl_surface::Request::Commit => s.commit(&id),
            _ => {} // damage and opaque regions: everything is drawn anew
        }
    }
    fn destroyed(s: &mut Self, _: ClientId, r: &WlSurface, _: &()) {
        if let Some(t) = s.surfaces.remove(&r.id()).and_then(|x| x.shm) {
            s.gl.free(t);
        }
    }
}
impl Dispatch<WlBuffer, Buffer> for State {
    fn request(_: &mut Self, _: &Client, _: &WlBuffer, _: wl_buffer::Request, _: &Buffer, _: &DisplayHandle, _: &mut DataInit<'_, Self>) {}
    fn destroyed(s: &mut Self, _: ClientId, _: &WlBuffer, data: &Buffer) {
        s.drop_buffer(data);
    }
}
impl Dispatch<ZwpLinuxBufferParamsV1, Fds> for State {
    fn request(s: &mut Self, client: &Client, r: &ZwpLinuxBufferParamsV1, q: params::Request, data: &Fds, dh: &DisplayHandle, init: &mut DataInit<'_, Self>) {
        let import = |w: i32, h: i32, format: u32| -> Result<Buffer, String> {
            let Some((fd, offset, stride, modifier)) = data.lock().unwrap().take() else { return Err("no plane".into()) };
            if w <= 0 || h <= 0 || ![XRGB, ARGB].contains(&format) || modifier != 0 {
                return Err(format!("{w}x{h} format {format:#x} modifier {modifier:#x}"));
            }
            let t = s.gl.import(fd.as_raw_fd(), (w, h), format, offset, stride)?;
            Ok(Buffer { content: Content::Dmabuf(Mutex::new(Some(t))), size: (w, h), opaque: format == XRGB })
        };
        match q {
            params::Request::Add { fd, plane_idx: 0, offset, stride, modifier_hi, modifier_lo } =>
                *data.lock().unwrap() = Some((fd, offset, stride, u64::from(modifier_hi) << 32 | u64::from(modifier_lo))),
            params::Request::Create { width, height, format, .. } => match import(width, height, format) {
                Ok(b) => match client.create_resource::<WlBuffer, Buffer, State>(dh, 1, b) {
                    Ok(b) => r.created(&b),
                    Err(_) => r.failed(),
                },
                Err(why) => {
                    eprintln!("virtual-output: the GPU does not take a client's dma-buf: {why}");
                    r.failed();
                }
            },
            params::Request::CreateImmed { buffer_id, width, height, format, .. } => match import(width, height, format) {
                Ok(b) => { init.init(buffer_id, b); }
                Err(why) => r.post_error(params::Error::InvalidWlBuffer, why),
            },
            _ => {}
        }
    }
}

struct Args {
    socket: String,
    gpu: Option<String>,
    hz: f64,
    size: (i32, i32),
    scale: i32,
    ticks: Option<String>,
    picture: Option<String>,
}
fn arguments() -> Args {
    let mut a = Args { socket: String::new(), gpu: None, hz: 0.0, size: (3456, 2234), scale: 2, ticks: None, picture: None };
    let mut it = std::env::args().skip(1);
    while let Some(k) = it.next() {
        let mut v = || it.next().unwrap_or_else(|| die(&format!("{k} needs a value")));
        match k.as_str() {
            "--hz" => a.hz = v().parse().unwrap_or(0.0),
            "--scale" => a.scale = v().parse().unwrap_or(0),
            "--size" => a.size = v().split_once('x').and_then(|(w, h)| Some((w.parse().ok()?, h.parse().ok()?))).unwrap_or((0, 0)),
            "--gpu" => a.gpu = Some(v()),
            "--ticks" => a.ticks = Some(v()),
            "--picture" => a.picture = Some(v()),
            _ if a.socket.is_empty() && !k.starts_with('-') => a.socket = k,
            _ => die(&format!("unknown argument {k}")),
        }
    }
    if a.socket.is_empty() || !(10.0..=1000.0).contains(&a.hz) || a.scale < 1 || a.size.0 < 64 || a.size.1 < 64 {
        die("usage: virtual-output SOCKET --hz 120 [--gpu /dev/dri/renderD128] [--size 3456x2234] [--scale 2] [--ticks FILE] [--picture FILE]");
    }
    a
}

/// The GL and EGL libraries this process has loaded, by file: which of several installed drivers it is.
fn libraries() -> Vec<String> {
    let maps = std::fs::read_to_string("/proc/self/maps").unwrap_or_default();
    let of = |l: &str| l.find('/').map(|i| l[i..].to_string());
    let mut found: Vec<_> = maps.lines().filter_map(of)
        .filter(|p| p.rsplit('/').next().is_some_and(|n| ["EGL", "gallium", "GLES", "_dri", "nvidia"].iter().any(|w| n.contains(w)))).collect();
    found.sort();
    found.dedup();
    found
}

extern "C" fn end(_: libc::c_int) {
    END.store(true, Ordering::Relaxed);
}

fn main() {
    let args = arguments();
    for s in [libc::SIGTERM, libc::SIGINT, libc::SIGHUP] {
        // SAFETY: the handler only stores an atomic.
        unsafe { libc::signal(s, end as extern "C" fn(libc::c_int) as libc::sighandler_t) };
    }
    let gl = Gl::new(args.size, args.gpu.as_deref()).unwrap_or_else(|e| die(&e));
    let mut display: Display<State> = Display::new().unwrap_or_else(|e| die(&e.to_string()));
    let dh = display.handle();
    let clients = Arc::new(Mutex::new(0));
    let mut state = State { gl, surfaces: HashMap::new(), made: 0, scale: args.scale, millihertz: (args.hz * 1000.0) as i32, failed: None, copied: 0, clients: clients.clone() };
    dh.create_global::<State, WlCompositor, ()>(4, ());
    dh.create_global::<State, WlSubcompositor, ()>(1, ());
    dh.create_global::<State, WlShm, ()>(1, ());
    dh.create_global::<State, WlOutput, ()>(2, ());
    dh.create_global::<State, XdgWmBase, ()>(1, ());
    dh.create_global::<State, WpViewporter, ()>(1, ());
    dh.create_global::<State, WpPresentation, ()>(1, ());
    dh.create_global::<State, ZwpLinuxDmabufV1, ()>(3, ());
    let listener = ListeningSocket::bind_absolute(args.socket.clone().into()).unwrap_or_else(|e| die(&format!("{}: {e}", args.socket)));
    // SAFETY: a new descriptor or -1.
    let timer = unsafe { libc::timerfd_create(libc::CLOCK_MONOTONIC, libc::TFD_NONBLOCK | libc::TFD_CLOEXEC) };
    if timer < 0 {
        die("no timer");
    }
    // SAFETY: just made, owned here only.
    let timer = unsafe { OwnedFd::from_raw_fd(timer) };
    println!("virtual-output: driver {}: {}", state.gl.version, libraries().join(" "));
    println!("virtual-output: {}x{} at {} Hz on {}; no display behind it", args.size.0, args.size.1, args.hz, state.gl.renderer);
    std::io::stdout().flush().ok();

    let start = now() + 1_000_000;
    let time = |k: i64| start + (k as f64 * 1e9 / args.hz) as i64;
    let index = |t: i64| ((t - start) as f64 * args.hz / 1e9).floor() as i64;
    let period = (1e9 / args.hz).round() as u32;
    let mut k = 0i64;
    let mut shown: Vec<(i64, Vec<WpPresentationFeedback>)> = Vec::new();
    let mut ticks: Vec<(i64, i64, i64, i64, i64)> = Vec::new();
    while !END.load(Ordering::Relaxed) && state.failed.is_none() {
        let t = time(k);
        let at = libc::timespec { tv_sec: t / 1_000_000_000, tv_nsec: t % 1_000_000_000 };
        let spec = libc::itimerspec { it_interval: libc::timespec { tv_sec: 0, tv_nsec: 0 }, it_value: at };
        // SAFETY: valid pointers. An absolute time already past fires at once.
        unsafe { libc::timerfd_settime(timer.as_raw_fd(), libc::TFD_TIMER_ABSTIME, &spec, std::ptr::null_mut()) };
        let clients_fd: RawFd = display.backend().poll_fd().as_raw_fd();
        let mut fds = [timer.as_fd().as_raw_fd(), clients_fd, listener.as_raw_fd()].map(|fd| libc::pollfd { fd, events: libc::POLLIN, revents: 0 });
        // SAFETY: three valid pollfds.
        unsafe { libc::poll(fds.as_mut_ptr(), 3, -1) };
        // what clients sent before this refresh is part of it
        while let Ok(Some(stream)) = listener.accept() {
            let _ = display.handle().insert_client(stream, Arc::new(Peer(clients.clone())));
        }
        if let Err(e) = display.dispatch_clients(&mut state) {
            state.failed = Some(e.to_string());
        }
        let woke = now();
        if woke >= t {
            // a refresh slept through is gone: this one is the newest
            k = index(woke).max(k);
            let late = woke - t;
            let t = time(k);
            shown.retain(|(at, feedback)| {
                if *at > k {
                    return true;
                }
                let (sec, seq) = (time(*at) / 1_000_000_000, *at as u64);
                for f in feedback {
                    f.presented((sec >> 32) as u32, sec as u32, (time(*at) % 1_000_000_000) as u32, period, (seq >> 32) as u32, seq as u32, Kind::empty());
                }
                false
            });
            let begun = now();
            let (any, feedback) = state.take((t / 1_000_000) as u32);
            if any {
                if let Err(e) = state.draw() {
                    state.failed = Some(e);
                }
                let done = now();
                let at = index(done) + 1;
                ticks.push((t, late, done - begun, state.copied, time(at)));
                shown.push((at, feedback));
            } else if late > 500_000 {
                ticks.push((t, late, 0, 0, 0));
            }
            k += 1;
        }
        let _ = display.flush_clients();
    }
    let _ = std::fs::remove_file(&args.socket);
    if let Some(path) = &args.ticks {
        let text: String = ticks.iter().map(|(t, l, g, c, s)| format!("{t} {l} {g} {c} {s}\n")).collect();
        std::fs::write(path, text).unwrap_or_else(|e| eprintln!("virtual-output: {path}: {e}"));
    }
    if let (Some(path), None) = (&args.picture, &state.failed) {
        let rgba = state.gl.picture();
        let mut out = format!("P6 {} {} 255\n", args.size.0, args.size.1).into_bytes();
        out.extend(rgba.chunks_exact(4).flat_map(|p| [p[0], p[1], p[2]]));
        std::fs::write(path, out).unwrap_or_else(|e| eprintln!("virtual-output: {path}: {e}"));
    }
    println!("virtual-output: ended after {k} refreshes, {} drawn, {} client(s) still there", ticks.iter().filter(|t| t.4 != 0).count(), state.clients.lock().unwrap());
    if let Some(why) = state.failed {
        die(&why);
    }
}
