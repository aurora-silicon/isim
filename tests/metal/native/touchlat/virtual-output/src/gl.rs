//! The host's own EGL and GLES (dlopen: nothing to link or ship), on the render node, with no window system.
use std::ffi::{c_char, c_int, c_uint, c_void, CStr, CString};
use std::os::fd::RawFd;

type P = *mut c_void;
macro_rules! api {
    ($($name:ident: fn($($t:ty),*) $(-> $r:ty)?;)*) => {
        #[allow(non_snake_case)]
        struct Api { $($name: unsafe extern "C" fn($($t),*) $(-> $r)?,)* }
        impl Api {
            fn load(find: impl Fn(&CStr) -> P) -> Result<Api, String> {
                Ok(Api { $($name: {
                    let p = find(&CString::new(stringify!($name)).unwrap());
                    if p.is_null() { return Err(format!("no {}", stringify!($name))); }
                    // SAFETY: the symbol of that name has this signature (EGL, GLES 2 and their extensions).
                    unsafe { std::mem::transmute::<P, unsafe extern "C" fn($($t),*) $(-> $r)?>(p) }
                },)* })
            }
        }
    };
}
api! {
    eglQueryDevicesEXT: fn(c_int, *mut P, *mut c_int) -> c_uint;
    eglQueryDeviceStringEXT: fn(P, c_int) -> *const c_char;
    eglGetPlatformDisplayEXT: fn(c_uint, P, *const c_int) -> P;
    eglInitialize: fn(P, *mut c_int, *mut c_int) -> c_uint;
    eglBindAPI: fn(c_uint) -> c_uint;
    eglCreateContext: fn(P, P, P, *const c_int) -> P;
    eglMakeCurrent: fn(P, P, P, P) -> c_uint;
    eglGetError: fn() -> c_int;
    eglCreateImageKHR: fn(P, P, c_uint, P, *const c_int) -> P;
    eglDestroyImageKHR: fn(P, P) -> c_uint;
    glEGLImageTargetTexture2DOES: fn(c_uint, P);
    glGetString: fn(c_uint) -> *const c_char;
    glGetError: fn() -> c_uint;
    glGenTextures: fn(c_int, *mut c_uint);
    glDeleteTextures: fn(c_int, *const c_uint);
    glBindTexture: fn(c_uint, c_uint);
    glTexParameteri: fn(c_uint, c_uint, c_int);
    glPixelStorei: fn(c_uint, c_int);
    glTexSubImage2D: fn(c_uint, c_int, c_int, c_int, c_int, c_int, c_uint, c_uint, *const c_void);
    glTexImage2D: fn(c_uint, c_int, c_int, c_int, c_int, c_int, c_uint, c_uint, *const c_void);
    glGenFramebuffers: fn(c_int, *mut c_uint);
    glBindFramebuffer: fn(c_uint, c_uint);
    glFramebufferTexture2D: fn(c_uint, c_uint, c_uint, c_uint, c_int);
    glCheckFramebufferStatus: fn(c_uint) -> c_uint;
    glCreateShader: fn(c_uint) -> c_uint;
    glShaderSource: fn(c_uint, c_int, *const *const c_char, *const c_int);
    glCompileShader: fn(c_uint);
    glCreateProgram: fn() -> c_uint;
    glAttachShader: fn(c_uint, c_uint);
    glBindAttribLocation: fn(c_uint, c_uint, *const c_char);
    glLinkProgram: fn(c_uint);
    glGetProgramiv: fn(c_uint, c_uint, *mut c_int);
    glUseProgram: fn(c_uint);
    glGetUniformLocation: fn(c_uint, *const c_char) -> c_int;
    glUniform1f: fn(c_int, f32);
    glVertexAttribPointer: fn(c_uint, c_int, c_uint, u8, c_int, *const c_void);
    glEnableVertexAttribArray: fn(c_uint);
    glViewport: fn(c_int, c_int, c_int, c_int);
    glClearColor: fn(f32, f32, f32, f32);
    glClear: fn(c_uint);
    glEnable: fn(c_uint);
    glBlendFunc: fn(c_uint, c_uint);
    glDrawArrays: fn(c_uint, c_int, c_int);
    glFinish: fn();
    glReadPixels: fn(c_int, c_int, c_int, c_int, c_uint, c_uint, *mut c_void);
}

const TEXTURE_2D: c_uint = 0x0DE1;
const FRAMEBUFFER: c_uint = 0x8D40;
const RGBA: c_uint = 0x1908;
const BGRA: c_uint = 0x80E1;
const FLOAT: c_uint = 0x1406;
const UNSIGNED_BYTE: c_uint = 0x1401;

pub struct Gl {
    api: Api,
    dpy: P,
    opaque: c_int,
    targets: [(c_uint, c_uint); 2],
    back: usize,
    pub size: (i32, i32),
    pub renderer: String,
    /// the GL version string, which names the driver
    pub version: String,
}

/// A client buffer the GPU reads: an imported dma-buf, or an uploaded shm picture.
pub struct Texture {
    name: c_uint,
    /// its EGLImage's address, or 0 (used on the one thread that has the context)
    image: usize,
    size: (i32, i32),
}

pub struct Quad<'a> {
    pub texture: &'a Texture,
    pub opaque: bool,
    /// x, y, width, height on the output, in its pixels
    pub to: [f32; 4],
    /// x, y, width, height of the picture, 0 to 1
    pub from: [f32; 4],
}

impl Gl {
    /// On the GPU whose render node is `node`, whichever vendor's EGL comes first; none: EGL's own choice.
    pub fn new(size: (i32, i32), node: Option<&str>) -> Result<Gl, String> {
        let open = |name: &CStr| {
            // SAFETY: a system library.
            let p = unsafe { libc::dlopen(name.as_ptr(), libc::RTLD_NOW | libc::RTLD_GLOBAL) };
            if p.is_null() { Err(format!("no {}", name.to_string_lossy())) } else { Ok(p) }
        };
        let (egl, gles) = (open(c"libEGL.so.1")?, open(c"libGLESv2.so.2")?);
        // SAFETY: the handles stay open for as long as the process lives.
        let get: unsafe extern "C" fn(*const c_char) -> P = unsafe {
            let p = libc::dlsym(egl, c"eglGetProcAddress".as_ptr());
            if p.is_null() {
                return Err("no eglGetProcAddress".into());
            }
            std::mem::transmute(p)
        };
        // SAFETY: as above.
        let api = Api::load(|n| unsafe {
            let p = libc::dlsym(egl, n.as_ptr());
            let p = if p.is_null() { libc::dlsym(gles, n.as_ptr()) } else { p };
            if p.is_null() { get(n.as_ptr()) } else { p }
        })?;
        const NONE: P = std::ptr::null_mut();
        // SAFETY: EGL and GLES as their specifications say, on this thread only.
        unsafe {
            let dpy = match node {
                None => (api.eglGetPlatformDisplayEXT)(0x31DD, NONE, std::ptr::null()), // surfaceless
                Some(node) => {
                    let (mut devices, mut n) = ([NONE; 16], 0);
                    (api.eglQueryDevicesEXT)(16, devices.as_mut_ptr(), &mut n);
                    let of = |d: P| {
                        let p = (api.eglQueryDeviceStringEXT)(d, 0x3377); // its DRM render node
                        if p.is_null() { "one without a render node".into() } else { CStr::from_ptr(p).to_string_lossy().into_owned() }
                    };
                    let devices = &devices[..n.clamp(0, 16) as usize];
                    match devices.iter().find(|d| of(**d) == node) {
                        Some(d) => (api.eglGetPlatformDisplayEXT)(0x313F, *d, std::ptr::null()),
                        None => return Err(format!("EGL has no device of {node}, only {:?}", devices.iter().map(|d| of(*d)).collect::<Vec<_>>())),
                    }
                }
            };
            if dpy.is_null() || (api.eglInitialize)(dpy, std::ptr::null_mut(), std::ptr::null_mut()) == 0 {
                return Err(format!("no EGL display without a window system ({:#x})", (api.eglGetError)()));
            }
            (api.eglBindAPI)(0x30A0);
            let context = (api.eglCreateContext)(dpy, NONE, NONE, [0x3098, 2, 0x3038].as_ptr());
            if context.is_null() || (api.eglMakeCurrent)(dpy, NONE, NONE, context) == 0 {
                return Err(format!("no GLES context ({:#x})", (api.eglGetError)()));
            }
            let string = |k| CStr::from_ptr((api.glGetString)(k)).to_string_lossy().into_owned();
            let (renderer, version) = (string(0x1F01), string(0x1F02));
            let program = (api.glCreateProgram)();
            for (kind, text) in [
                (0x8B31, c"attribute vec4 v; varying vec2 t; void main() { t = v.zw; gl_Position = vec4(v.xy, 0.0, 1.0); }"),
                (0x8B30, c"precision mediump float; varying vec2 t; uniform sampler2D s; uniform float opaque; void main() { vec4 c = texture2D(s, t); gl_FragColor = vec4(c.rgb, max(c.a, opaque)); }"),
            ] {
                let shader = (api.glCreateShader)(kind);
                (api.glShaderSource)(shader, 1, &text.as_ptr(), std::ptr::null());
                (api.glCompileShader)(shader);
                (api.glAttachShader)(program, shader);
            }
            (api.glBindAttribLocation)(program, 0, c"v".as_ptr());
            (api.glLinkProgram)(program);
            let mut ok = 0;
            (api.glGetProgramiv)(program, 0x8B82, &mut ok);
            if ok == 0 {
                return Err("the compositing shader does not link".into());
            }
            (api.glUseProgram)(program);
            let opaque = (api.glGetUniformLocation)(program, c"opaque".as_ptr());
            let mut targets = [(0, 0); 2];
            for (texture, frame) in &mut targets {
                (api.glGenTextures)(1, texture);
                (api.glBindTexture)(TEXTURE_2D, *texture);
                (api.glTexImage2D)(TEXTURE_2D, 0, RGBA as c_int, size.0, size.1, 0, RGBA, UNSIGNED_BYTE, std::ptr::null());
                (api.glGenFramebuffers)(1, frame);
                (api.glBindFramebuffer)(FRAMEBUFFER, *frame);
                (api.glFramebufferTexture2D)(FRAMEBUFFER, 0x8CE0, TEXTURE_2D, *texture, 0);
                if (api.glCheckFramebufferStatus)(FRAMEBUFFER) != 0x8CD5 {
                    return Err("no framebuffer of that size".into());
                }
            }
            (api.glEnable)(0x0BE2);
            (api.glBlendFunc)(1, 0x0303); // premultiplied
            (api.glEnableVertexAttribArray)(0);
            Ok(Gl { api, dpy, opaque, targets, back: 0, size, renderer, version })
        }
    }

    fn texture(&self) -> c_uint {
        let mut name = 0;
        // SAFETY: the context is current on this thread.
        unsafe {
            (self.api.glGenTextures)(1, &mut name);
            (self.api.glBindTexture)(TEXTURE_2D, name);
            for (key, value) in [(0x2801, 0x2601), (0x2800, 0x2601), (0x2802, 0x812F), (0x2803, 0x812F)] {
                (self.api.glTexParameteri)(TEXTURE_2D, key, value);
            }
        }
        name
    }

    /// Imports a one-plane linear dma-buf: the GPU reads the client's own memory.
    pub fn import(&self, fd: RawFd, (w, h): (i32, i32), fourcc: u32, offset: u32, stride: u32) -> Result<Texture, String> {
        let list = [0x3057, w, 0x3056, h, 0x3271, fourcc as c_int, 0x3272, fd, 0x3273, offset as c_int, 0x3274,
                    stride as c_int, 0x3443, 0, 0x3444, 0, 0x3038];
        // SAFETY: a terminated attribute list; EGL duplicates the descriptor.
        unsafe {
            let image = (self.api.eglCreateImageKHR)(self.dpy, std::ptr::null_mut(), 0x3270, std::ptr::null_mut(), list.as_ptr());
            if image.is_null() {
                return Err(format!("eglCreateImage {:#x}", (self.api.eglGetError)()));
            }
            let name = self.texture();
            (self.api.glGetError)();
            (self.api.glEGLImageTargetTexture2DOES)(TEXTURE_2D, image);
            let texture = Texture { name, image: image as usize, size: (w, h) };
            match (self.api.glGetError)() {
                0 => Ok(texture),
                e => {
                    self.free(texture);
                    Err(format!("glEGLImageTargetTexture2D {e:#x}"))
                }
            }
        }
    }

    /// Uploads `pixels`, BGRA rows `stride` bytes apart, into `old` where that has the size.
    pub fn upload(&self, pixels: &[u8], stride: i32, (w, h): (i32, i32), old: Option<Texture>) -> Texture {
        assert!(pixels.len() >= stride as usize * (h as usize - 1) + w as usize * 4 && stride % 4 == 0);
        let keep = old.as_ref().is_some_and(|t| t.size == (w, h));
        let texture = match old {
            Some(t) if keep => t,
            old => {
                if let Some(t) = old {
                    self.free(t);
                }
                Texture { name: self.texture(), image: 0, size: (w, h) }
            }
        };
        // SAFETY: `pixels` holds the whole picture.
        unsafe {
            (self.api.glBindTexture)(TEXTURE_2D, texture.name);
            if !keep {
                (self.api.glTexImage2D)(TEXTURE_2D, 0, BGRA as c_int, w, h, 0, BGRA, UNSIGNED_BYTE, std::ptr::null());
            }
            (self.api.glPixelStorei)(0x0CF2, stride / 4); // the row length
            (self.api.glTexSubImage2D)(TEXTURE_2D, 0, 0, 0, w, h, BGRA, UNSIGNED_BYTE, pixels.as_ptr().cast());
            (self.api.glPixelStorei)(0x0CF2, 0);
        }
        texture
    }

    pub fn free(&self, t: Texture) {
        // SAFETY: names and images of this context, freed once (`t` is consumed).
        unsafe {
            (self.api.glDeleteTextures)(1, &t.name);
            if t.image != 0 {
                (self.api.eglDestroyImageKHR)(self.dpy, t.image as P);
            }
        }
    }

    /// Draws the output into its back buffer and waits until the GPU is done.
    pub fn draw(&mut self, quads: &[Quad]) -> Result<(), String> {
        self.back ^= 1;
        let (w, h) = (self.size.0 as f32, self.size.1 as f32);
        // SAFETY: the context is current; `v` outlives the draw that reads it.
        unsafe {
            (self.api.glBindFramebuffer)(FRAMEBUFFER, self.targets[self.back].1);
            (self.api.glViewport)(0, 0, self.size.0, self.size.1);
            (self.api.glClearColor)(0.1, 0.1, 0.1, 1.0);
            (self.api.glClear)(0x4000);
            for q in quads {
                let [x, y, qw, qh] = q.to;
                let [u, v, uw, vh] = q.from;
                // row 0 of the framebuffer is the output's top
                let mut at = [[0f32; 4]; 4];
                for (i, p) in at.iter_mut().enumerate() {
                    let (a, b) = ((i & 1) as f32, (i >> 1) as f32);
                    *p = [(x + qw * a) / w * 2.0 - 1.0, (y + qh * b) / h * 2.0 - 1.0, u + uw * a, v + vh * b];
                }
                (self.api.glUniform1f)(self.opaque, if q.opaque { 1.0 } else { 0.0 });
                (self.api.glBindTexture)(TEXTURE_2D, q.texture.name);
                (self.api.glVertexAttribPointer)(0, 4, FLOAT, 0, 0, at.as_ptr().cast());
                (self.api.glDrawArrays)(5, 0, 4);
            }
            (self.api.glFinish)();
            match (self.api.glGetError)() {
                0 => Ok(()),
                e => Err(format!("GLES error {e:#x} (GPU reset?)")),
            }
        }
    }

    /// The last output drawn, RGBA.
    pub fn picture(&self) -> Vec<u8> {
        let mut out = vec![0u8; self.size.0 as usize * self.size.1 as usize * 4];
        // SAFETY: `out` holds the whole output.
        unsafe {
            (self.api.glBindFramebuffer)(FRAMEBUFFER, self.targets[self.back].1);
            (self.api.glReadPixels)(0, 0, self.size.0, self.size.1, RGBA, UNSIGNED_BYTE, out.as_mut_ptr().cast());
        }
        out
    }
}
