//! isim: where the API path's time goes (MTLVK_PROF=1), and a CPU sampler for a host without perf
//! (MTLVK_SAMPLE=<file>).
//!
//! MTLVK_PROF=1 prints, per connection every MTLVK_PROF_SECS (default 10) seconds of activity: messages, bytes in and
//! out and handler time by opcode; command buffers, screen frames (a command buffer whose largest render target is at
//! least a million pixels), commands and draws; the time to record a command buffer (decode plus the runtime's and the
//! driver's recording, up to its commit), to finish it (copy-backs, mirrors, surface refreshes) and to commit it;
//! and, from the completions, commit to done, GPU time and the interval between screen frames. A process line gives
//! the CPU the whole process used (getrusage) and its context switches. Every figure is over the window just ended.
//!
//! MTLVK_SAMPLE=<file> samples the process's CPU time (ITIMER_PROF, MTLVK_SAMPLE_HZ, default 997) and writes each
//! sample's thread, PC, LR and frame-pointer chain to <file>, followed by the process's maps, for
//! `tests/metal/native/sample_report.py` to symbolize offline. Stack words are read with process_vm_readv, so a chain
//! through code without frame pointers ends the walk instead of faulting.
use crate::proto::*;
use std::sync::atomic::{AtomicU64, Ordering::*};
#[cfg(target_arch = "aarch64")]
use std::sync::atomic::AtomicUsize;
use std::sync::{LazyLock, Mutex};
use std::time::Instant;

pub static ON: LazyLock<bool> = LazyLock::new(|| std::env::var_os("MTLVK_PROF").is_some_and(|v| v != "0"));
static SECS: LazyLock<f64> = LazyLock::new(|| std::env::var("MTLVK_PROF_SECS").ok().and_then(|v| v.parse().ok()).unwrap_or(10.0));

/// MTLVK_REPEATS=1, with MTLVK_PROF: how many command buffers repeat one of the connection's last [`REPEAT_WINDOW`],
/// byte for byte or but for their buffer offsets and inline bytes, and the draws in them: what replaying a recorded
/// command buffer, or patching one, would save. It hashes every command buffer, so time the path in a run without it.
pub static REPEATS: LazyLock<bool> = LazyLock::new(|| std::env::var_os("MTLVK_REPEATS").is_some_and(|v| v != "0"));
const REPEAT_WINDOW: usize = 256;

/// The connection's recent command buffers by hash, and the window's counts: `[exact, shape only, new]` command
/// buffers and the draws in them.
#[derive(Default)]
pub struct Repeats {
    exact: std::collections::VecDeque<u64>,
    shape: std::collections::VecDeque<u64>,
    cbs: [u64; 3],
    draws: [u64; 3],
}

/// A command buffer's hashes: of every byte, and of its shape (each command's kind and size, and its payload but for
/// the offsets of C_RE_BUFFER and C_RE_BUFFER_OFFSET and the bytes of C_RE_BYTES), and its draws.
pub fn cb_hashes(count: u32, body: &[u8]) -> (u64, u64, u64) {
    fn mix(h: u64, bytes: &[u8]) -> u64 {
        let mut h = h;
        let mut chunks = bytes.chunks_exact(8);
        for c in &mut chunks {
            h = (h.rotate_left(5) ^ u64::from_le_bytes(c.try_into().unwrap())).wrapping_mul(0x9E37_79B9_7F4A_7C15);
        }
        for &b in chunks.remainder() {
            h = (h.rotate_left(5) ^ b as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15);
        }
        h
    }
    let exact = mix(count as u64, body);
    let (mut shape, mut draws, mut at) = (count as u64, 0u64, 0usize);
    for _ in 0..count {
        let Some(head) = body.get(at..at + 8) else { break };
        let kind = u32::from_le_bytes(head[..4].try_into().unwrap());
        let size = u32::from_le_bytes(head[4..].try_into().unwrap()) as usize;
        let Some(payload) = body.get(at + 8..at + 8 + size) else { break };
        shape = mix(shape, head);
        shape = match kind {
            C_RE_BUFFER if size >= 16 => mix(mix(shape, &payload[..8]), &payload[16..]),
            C_RE_BUFFER_OFFSET if size >= 8 => mix(shape, &payload[8..]),
            C_RE_BYTES => shape,
            _ => mix(shape, payload),
        };
        draws += matches!(kind, C_RE_DRAW | C_RE_DRAW_INDEXED) as u64;
        at += 8 + size;
    }
    (exact, shape, draws)
}

impl Repeats {
    /// One committed command buffer of `count` commands in `body`.
    pub fn cb(&mut self, count: u32, body: &[u8]) {
        let (exact, shape, draws) = cb_hashes(count, body);
        let k = if self.exact.contains(&exact) {
            0
        } else if self.shape.contains(&shape) {
            1
        } else {
            2
        };
        self.cbs[k] += 1;
        self.draws[k] += draws;
        for (ring, h) in [(&mut self.exact, exact), (&mut self.shape, shape)] {
            if ring.len() == REPEAT_WINDOW {
                ring.pop_front();
            }
            ring.push_back(h);
        }
    }

    fn line(&mut self) -> String {
        let (cbs, draws) = (std::mem::take(&mut self.cbs), std::mem::take(&mut self.draws));
        let pct = |x: [u64; 3], i: usize| 100.0 * x[i] as f64 / x.iter().sum::<u64>().max(1) as f64;
        format!(
            "repeats of the last {REPEAT_WINDOW} cbs: byte-identical {:.1}% of cbs ({:.1}% of draws), same but offsets/bytes {:.1}% ({:.1}%), new {:.1}% ({:.1}%)",
            pct(cbs, 0),
            pct(draws, 0),
            pct(cbs, 1),
            pct(draws, 1),
            pct(cbs, 2),
            pct(draws, 2)
        )
    }
}

/// A command buffer whose largest render target is at least this many pixels counts as a screen frame.
pub const SCREEN_PIXELS: u64 = 1_000_000;

fn clock(id: libc::clockid_t) -> u64 {
    let mut ts = libc::timespec { tv_sec: 0, tv_nsec: 0 };
    // SAFETY: a plain clock read into our own timespec.
    unsafe { libc::clock_gettime(id, &mut ts) };
    ts.tv_sec as u64 * 1_000_000_000 + ts.tv_nsec as u64
}

pub fn now_ns() -> u64 {
    clock(libc::CLOCK_MONOTONIC)
}

pub fn thread_cpu_ns() -> u64 {
    clock(libc::CLOCK_THREAD_CPUTIME_ID)
}

#[derive(Default, Clone, Copy)]
struct Op {
    n: u64,
    bytes_in: u64,
    bytes_out: u64,
    ns: u64,
}

/// One command buffer's recording, as `cb_commit` measured it.
#[derive(Default, Clone, Copy)]
pub struct Cb {
    pub commands: u64,
    pub draws: u64,
    pub dispatches: u64,
    pub passes: u64,
    pub blits: u64,
    pub screen: bool,
    /// CB_COMMIT received -> every command recorded and the encoder ended
    pub record_ns: u64,
    /// -> copy-backs, surface refreshes and mirror uploads done
    pub finish_ns: u64,
    /// the runtime's commit call
    pub commit_ns: u64,
    /// the recording thread's CPU time over the whole cb_commit
    pub cpu_ns: u64,
}

impl Cb {
    fn add(&mut self, cb: &Cb) {
        self.commands += cb.commands;
        self.draws += cb.draws;
        self.dispatches += cb.dispatches;
        self.passes += cb.passes;
        self.blits += cb.blits;
        self.record_ns += cb.record_ns;
        self.finish_ns += cb.finish_ns;
        self.commit_ns += cb.commit_ns;
        self.cpu_ns += cb.cpu_ns;
    }
}

/// A connection's figures for the current window. Lives in its `State`; only that connection's thread touches it.
pub struct Conn {
    start: Instant,
    ops: [Op; 32],
    /// the command buffer being recorded
    pub cb: Cb,
    /// the window's command buffers, summed
    total: Cb,
    cbs: u64,
    screens: u64,
    cb_bytes: u64,
    /// commands by kind (C_*)
    kinds: [u64; 64],
    /// MTLVK_REPEATS: the recent command buffers, kept across windows
    pub repeats: Repeats,
}

impl Default for Conn {
    fn default() -> Self {
        Conn { start: Instant::now(), ops: [Op::default(); 32], cb: Cb::default(), total: Cb::default(), cbs: 0, screens: 0, cb_bytes: 0, kinds: [0; 64], repeats: Repeats::default() }
    }
}

#[derive(Default)]
struct Done {
    lat: Vec<u64>,
    gpu: Vec<u64>,
    last_screen: u64,
    intervals: Vec<u64>,
    events_bytes: u64,
}

static DONE: Mutex<Vec<(usize, Done)>> = Mutex::new(Vec::new());

fn with_done<R>(conn: usize, f: impl FnOnce(&mut Done) -> R) -> R {
    let mut g = DONE.lock().unwrap_or_else(std::sync::PoisonError::into_inner);
    let i = match g.iter().position(|(c, _)| *c == conn) {
        Some(i) => i,
        None => {
            g.push((conn, Done::default()));
            g.len() - 1
        }
    };
    f(&mut g[i].1)
}

/// From a command buffer's completed handler: commit -> done, its GPU time, and for a screen frame the time since
/// the connection's previous one completed.
pub fn completed(conn: usize, commit_mono: u64, gpu_ns: u64, screen: bool, event_bytes: usize) {
    let now = now_ns();
    with_done(conn, |d| {
        d.lat.push(now.saturating_sub(commit_mono));
        d.gpu.push(gpu_ns);
        d.events_bytes += event_bytes as u64 + 16;
        if screen {
            if d.last_screen != 0 {
                d.intervals.push(now - d.last_screen);
            }
            d.last_screen = now;
        }
    });
}

/// The p-th percentile of `v` in ms (sorts it).
fn pct(v: &mut [u64], p: usize) -> f64 {
    if v.is_empty() {
        return 0.0;
    }
    v.sort_unstable();
    v[(v.len() * p / 100).min(v.len() - 1)] as f64 / 1e6
}

fn op_name(op: usize) -> &'static str {
    match op as u32 {
        HELLO => "HELLO",
        BUF_NEW => "BUF_NEW",
        OBJ_DEL => "OBJ_DEL",
        TEX_NEW => "TEX_NEW",
        TEX_REPLACE => "TEX_REPLACE",
        TEX_GETBYTES => "TEX_GETBYTES",
        QUEUE_NEW => "QUEUE_NEW",
        CB_COMMIT => "CB_COMMIT",
        EVENT_NEW => "EVENT_NEW",
        EVENT_SET => "EVENT_SET",
        EVENT_GET => "EVENT_GET",
        EVENT_WAIT => "EVENT_WAIT",
        EVENT_WAIT_CANCEL => "EVENT_WAIT_CANCEL",
        BUF_WRITE => "BUF_WRITE",
        BUF_READ => "BUF_READ",
        SYNC => "SYNC",
        LIB_NEW => "LIB_NEW",
        FUNC_NEW => "FUNC_NEW",
        CPS_NEW => "CPS_NEW",
        SAMPLER_NEW => "SAMPLER_NEW",
        RPS_NEW => "RPS_NEW",
        DSS_NEW => "DSS_NEW",
        TEX_NEW_BUF => "TEX_NEW_BUF",
        TEX_VIEW => "TEX_VIEW",
        _ => "other",
    }
}

fn kind_name(k: usize) -> String {
    match k as u32 {
        C_COPY_BB => "copyBB".into(),
        C_COPY_BT => "copyBT".into(),
        C_COPY_TB => "copyTB".into(),
        C_COPY_TT => "copyTT".into(),
        C_FILL => "fill".into(),
        C_QUEUE_BARRIER => "queue barrier".into(),
        C_MIPMAPS => "mipmaps".into(),
        C_RENDER_PASS | C_RENDER_PASS_TILE => "pass".into(),
        C_SIGNAL => "signal".into(),
        C_WAIT => "wait".into(),
        C_CS_BEGIN => "cs.begin".into(),
        C_CS_PIPELINE => "cs.pipeline".into(),
        C_CS_BUFFER => "cs.buffer".into(),
        C_CS_BYTES => "cs.bytes".into(),
        C_CS_TEXTURE => "cs.texture".into(),
        C_CS_SAMPLER => "cs.sampler".into(),
        C_CS_DISPATCH => "cs.dispatch".into(),
        C_CS_END => "cs.end".into(),
        C_RE_PIPELINE => "re.pipeline".into(),
        C_RE_BUFFER => "re.buffer".into(),
        C_RE_BYTES => "re.bytes".into(),
        C_RE_TEXTURE => "re.texture".into(),
        C_RE_SAMPLER => "re.sampler".into(),
        C_RE_BUFFER_OFFSET => "re.offset".into(),
        C_RE_VIEWPORT => "re.viewport".into(),
        C_RE_SCISSOR => "re.scissor".into(),
        C_RE_CULL => "re.cull".into(),
        C_RE_WINDING => "re.winding".into(),
        C_RE_DSS => "re.dss".into(),
        C_VISIBILITY_BUFFER => "visibility buffer".into(),
        C_RE_VISIBILITY => "re.visibility".into(),
        C_RE_STENCIL_REF => "re.stencilref".into(),
        C_RE_BLEND_COLOR => "re.blendcolor".into(),
        C_RE_DRAW => "re.draw".into(),
        C_RE_DRAW_INDEXED => "re.drawindexed".into(),
        C_RE_END => "re.end".into(),
        C_RE_USE => "re.use".into(),
        C_TOUCH => "touch".into(),
        k => format!("c{k}"),
    }
}

impl Conn {
    /// One command of the command buffer being recorded.
    pub fn kind(&mut self, kind: u32) {
        self.kinds[(kind as usize).min(63)] += 1;
    }

    /// One message handled: its opcode, payload and reply sizes and the handler's time. Prints the window when it
    /// is over.
    pub fn message(&mut self, conn: usize, peer: &str, op: u32, bytes_in: usize, bytes_out: Option<usize>, ns: u64) {
        let o = &mut self.ops[(op as usize).min(31)];
        o.n += 1;
        o.bytes_in += bytes_in as u64 + 16;
        o.bytes_out += bytes_out.map_or(0, |b| b as u64 + 16);
        o.ns += ns;
        if op == CB_COMMIT {
            let cb = std::mem::take(&mut self.cb);
            self.cbs += 1;
            self.screens += cb.screen as u64;
            self.cb_bytes += bytes_in as u64 + 16;
            self.total.add(&cb);
        }
        if self.start.elapsed().as_secs_f64() >= *SECS {
            self.report(conn, peer);
            let repeats = std::mem::take(&mut self.repeats);
            *self = Conn::default();
            self.repeats = repeats;
        }
    }

    fn report(&mut self, conn: usize, peer: &str) {
        let secs = self.start.elapsed().as_secs_f64();
        let (msgs, bytes_in, bytes_out): (u64, u64, u64) = self.ops.iter().fold((0, 0, 0), |a, o| (a.0 + o.n, a.1 + o.bytes_in, a.2 + o.bytes_out));
        let (mut lat, mut gpu, mut iv, ev_bytes) = with_done(conn, |d| {
            (std::mem::take(&mut d.lat), std::mem::take(&mut d.gpu), std::mem::take(&mut d.intervals), std::mem::take(&mut d.events_bytes))
        });
        let t = &self.total;
        let per = |x: u64, n: u64| if n == 0 { 0.0 } else { x as f64 / n as f64 };
        let frames = self.screens.max(1);
        let late = iv.iter().filter(|&&i| i > 12_500_000).count();
        let gpu_sum: u64 = gpu.iter().sum();
        let mut ops: Vec<(usize, &Op)> = self.ops.iter().enumerate().filter(|(_, o)| o.n > 0).collect();
        ops.sort_by(|a, b| b.1.ns.cmp(&a.1.ns));
        let ops: Vec<String> = ops
            .iter()
            .map(|(i, o)| format!("{} n{} in{}K out{}K {:.2}ms", op_name(*i), o.n, o.bytes_in >> 10, o.bytes_out >> 10, o.ns as f64 / 1e6))
            .collect();
        eprintln!(
            "mtlvk prof conn{conn} ({peer}) {secs:.1}s: {} cbs ({:.1}/s) {} screen frames ({:.1}/s) | {} cmds {} draws ({:.0}/s, {:.1}/cb) {} dispatches {} passes {} blits",
            self.cbs,
            self.cbs as f64 / secs,
            self.screens,
            self.screens as f64 / secs,
            t.commands,
            t.draws,
            t.draws as f64 / secs,
            per(t.draws, self.cbs),
            t.dispatches,
            t.passes,
            t.blits
        );
        eprintln!(
            "mtlvk prof conn{conn}: cpu/cb ms record {:.3} finish {:.3} commit {:.3} thread-cpu {:.3} | ns/draw record {:.0} all {:.0} | ns/cmd {:.0} | per screen frame: cb ms {:.3} ipc in {:.1} KB out {:.2} KB msgs {:.1}",
            per(t.record_ns, self.cbs) / 1e6,
            per(t.finish_ns, self.cbs) / 1e6,
            per(t.commit_ns, self.cbs) / 1e6,
            per(t.cpu_ns, self.cbs) / 1e6,
            per(t.record_ns, t.draws),
            per(t.record_ns + t.finish_ns + t.commit_ns, t.draws),
            per(t.record_ns, t.commands),
            per(t.record_ns + t.finish_ns + t.commit_ns, frames) / 1e6,
            bytes_in as f64 / frames as f64 / 1024.0,
            (bytes_out + ev_bytes) as f64 / frames as f64 / 1024.0,
            msgs as f64 / frames as f64
        );
        eprintln!(
            "mtlvk prof conn{conn}: done {} commit->done ms p50 {:.2} p95 {:.2} max {:.2} | gpu ms/cb avg {:.3} p95 {:.3} busy {:.1}% | screen interval ms p50 {:.2} p95 {:.2} max {:.2} >12.5ms {}/{} | cb bytes avg {:.0}",
            lat.len(),
            pct(&mut lat, 50),
            pct(&mut lat, 95),
            pct(&mut lat, 100),
            per(gpu_sum, gpu.len() as u64) / 1e6,
            pct(&mut gpu, 95),
            gpu_sum as f64 / 1e9 / secs * 100.0,
            pct(&mut iv, 50),
            pct(&mut iv, 95),
            pct(&mut iv, 100),
            late,
            iv.len(),
            per(self.cb_bytes, self.cbs)
        );
        eprintln!("mtlvk prof conn{conn}: ops {}", ops.join("; "));
        let mut kinds: Vec<(usize, u64)> = self.kinds.iter().copied().enumerate().filter(|k| k.1 > 0).collect();
        kinds.sort_by(|a, b| b.1.cmp(&a.1));
        let kinds: Vec<String> = kinds.iter().map(|(k, n)| format!("{} {n} ({:.2}/draw)", kind_name(*k), per(*n, t.draws))).collect();
        eprintln!("mtlvk prof conn{conn}: commands {}", kinds.join(", "));
        eprintln!("mtlvk prof conn{conn}: {}", lane_line());
        if *REPEATS {
            eprintln!("mtlvk prof conn{conn}: {}", self.repeats.line());
        }
    }
}

/// The native lane's draws, its calls into the driver, and the native draws that took the
/// runtime's ordinary path, since the process began.
pub fn lane_line() -> String {
    let (lane, calls, ordinary) = metal2vulkan_runtime::native_lane_counts();
    format!(
        "native lane: {lane} draws in {calls} driver calls ({:.1} draws/call), {ordinary} native draws on the ordinary path",
        lane as f64 / calls.max(1) as f64
    )
}

/// Process-wide: CPU time and context switches per window, from its own thread.
pub fn start_process_line() {
    if !*ON {
        return;
    }
    let _ = std::thread::Builder::new().name("prof".into()).spawn(|| {
        let usage = || {
            // SAFETY: getrusage into a zeroed struct of our own.
            let mut u: libc::rusage = unsafe { std::mem::zeroed() };
            unsafe { libc::getrusage(libc::RUSAGE_SELF, &mut u) };
            let us = |t: libc::timeval| t.tv_sec as u64 * 1_000_000 + t.tv_usec as u64;
            (us(u.ru_utime), us(u.ru_stime), u.ru_nvcsw as u64, u.ru_nivcsw as u64)
        };
        let mut last = (usage(), Instant::now());
        loop {
            std::thread::sleep(std::time::Duration::from_secs_f64(*SECS));
            let now = (usage(), Instant::now());
            let secs = (now.1 - last.1).as_secs_f64();
            let (a, b) = (last.0, now.0);
            eprintln!(
                "mtlvk prof process {secs:.1}s: cpu user {:.1} ms/s sys {:.1} ms/s | ctx switches vol {:.0}/s invol {:.0}/s | samples {}",
                (b.0 - a.0) as f64 / 1e3 / secs,
                (b.1 - a.1) as f64 / 1e3 / secs,
                (b.2 - a.2) as f64 / secs,
                (b.3 - a.3) as f64 / secs,
                SAMPLED.load(Relaxed)
            );
            last = now;
        }
    });
}

// ---- the sampler ----

#[cfg(target_arch = "aarch64")]
const FRAMES: usize = 28;
/// tid, pc, lr, then up to FRAMES return addresses (0-terminated)
#[cfg(target_arch = "aarch64")]
const WORDS: usize = 3 + FRAMES;
#[cfg(target_arch = "aarch64")]
const SLOTS: usize = 1 << 15;
#[cfg(target_arch = "aarch64")]
static RING: [[AtomicU64; WORDS]; SLOTS] = [const { [const { AtomicU64::new(0) }; WORDS] }; SLOTS];
/// per slot: the sample number + 1 written into it once complete
#[cfg(target_arch = "aarch64")]
static READY: [AtomicU64; SLOTS] = [const { AtomicU64::new(0) }; SLOTS];
#[cfg(target_arch = "aarch64")]
static HEAD: AtomicUsize = AtomicUsize::new(0);
static SAMPLED: AtomicU64 = AtomicU64::new(0);

/// Reads one u64 of this process at `addr` without faulting on a bad address.
#[cfg(target_arch = "aarch64")]
fn peek(addr: u64) -> Option<u64> {
    let mut v = 0u64;
    let local = libc::iovec { iov_base: (&mut v as *mut u64).cast(), iov_len: 8 };
    let remote = libc::iovec { iov_base: addr as *mut libc::c_void, iov_len: 8 };
    // SAFETY: reads our own memory through the kernel, which fails cleanly on an unmapped address.
    let n = unsafe { libc::process_vm_readv(libc::getpid(), &local, 1, &remote, 1, 0) };
    (n == 8).then_some(v)
}

#[cfg(target_arch = "aarch64")]
extern "C" fn on_prof(_: libc::c_int, _: *mut libc::siginfo_t, ctx: *mut libc::c_void) {
    // SAFETY: the kernel hands an aarch64 ucontext_t to an SA_SIGINFO handler.
    let uc = unsafe { &*(ctx as *const libc::ucontext_t) };
    let m = &uc.uc_mcontext;
    let n = HEAD.fetch_add(1, Relaxed);
    let slot = n % SLOTS;
    let w = &RING[slot];
    // SAFETY: gettid has no preconditions and is async-signal-safe.
    w[0].store(unsafe { libc::syscall(libc::SYS_gettid) } as u64, Relaxed);
    w[1].store(m.pc, Relaxed);
    w[2].store(m.regs[30], Relaxed);
    let (sp, mut fp) = (m.sp, m.regs[29]);
    let mut i = 0;
    while i < FRAMES {
        // a frame record lies above the stack pointer, 16-aligned, and each caller's above its callee's
        if fp < sp || fp & 15 != 0 || fp - sp > 8 << 20 {
            break;
        }
        let (Some(next), Some(ret)) = (peek(fp), peek(fp + 8)) else { break };
        if ret == 0 {
            break;
        }
        w[3 + i].store(ret, Relaxed);
        i += 1;
        if next <= fp {
            break;
        }
        fp = next;
    }
    if i < FRAMES {
        w[3 + i].store(0, Relaxed);
    }
    READY[slot].store(n as u64 + 1, Release);
    SAMPLED.fetch_add(1, Relaxed);
}

/// Where the sampler's samples go: the file, the next sample to write, and the sample count when the maps were last
/// written.
#[cfg(target_arch = "aarch64")]
struct SampleOut {
    file: std::io::BufWriter<std::fs::File>,
    tail: usize,
    maps_written: u64,
}

#[cfg(target_arch = "aarch64")]
static SAMPLE_OUT: Mutex<Option<SampleOut>> = Mutex::new(None);

#[cfg(target_arch = "aarch64")]
impl SampleOut {
    /// Writes the samples complete so far, then the maps when the count doubled since they were last written
    /// (libraries load late: the ICD at the first device) or `maps` asks for them.
    fn drain(&mut self, maps: bool) {
        use std::io::Write;
        let file = &mut self.file;
        let head = HEAD.load(Acquire);
        if head - self.tail > SLOTS {
            let _ = writeln!(file, "lost {}", head - self.tail - SLOTS);
            self.tail = head - SLOTS;
        }
        while self.tail < head {
            let slot = self.tail % SLOTS;
            if READY[slot].load(Acquire) != self.tail as u64 + 1 {
                break;
            }
            let w = &RING[slot];
            let mut line = format!("s {:x} {:x} {:x}", w[0].load(Relaxed), w[1].load(Relaxed), w[2].load(Relaxed));
            for f in &w[3..] {
                let f = f.load(Relaxed);
                if f == 0 {
                    break;
                }
                line.push_str(&format!(" {f:x}"));
            }
            let _ = writeln!(file, "{line}");
            self.tail += 1;
        }
        let n = SAMPLED.load(Relaxed);
        if maps || n >= self.maps_written * 2 + 16 {
            if let Ok(maps) = std::fs::read_to_string("/proc/self/maps") {
                let _ = writeln!(file, "maps-begin");
                let _ = file.write_all(maps.as_bytes());
                let _ = writeln!(file, "maps-end");
            }
            self.maps_written = n;
        }
        let _ = file.flush();
    }
}

/// At exit: stops the sampler and writes what it took since the writer's last second, with the maps, so a run shorter
/// than a second keeps its samples.
pub fn finish_samples() {
    #[cfg(target_arch = "aarch64")]
    if let Some(out) = SAMPLE_OUT.lock().unwrap_or_else(|e| e.into_inner()).as_mut() {
        let off = libc::itimerval { it_interval: libc::timeval { tv_sec: 0, tv_usec: 0 }, it_value: libc::timeval { tv_sec: 0, tv_usec: 0 } };
        // SAFETY: disarms this process's profiling timer.
        unsafe { libc::setitimer(libc::ITIMER_PROF, &off, std::ptr::null_mut()) };
        out.drain(true);
    }
}

/// MTLVK_SAMPLE=<file>: starts the sampler and the thread that writes its samples out every second.
pub fn start_sampler() {
    let Some(path) = std::env::var_os("MTLVK_SAMPLE") else { return };
    #[cfg(not(target_arch = "aarch64"))]
    {
        let _ = path;
        eprintln!("mtlvk: MTLVK_SAMPLE is only implemented on aarch64");
    }
    #[cfg(target_arch = "aarch64")]
    {
        use std::io::Write;
        let hz: u64 = std::env::var("MTLVK_SAMPLE_HZ").ok().and_then(|v| v.parse().ok()).unwrap_or(997).clamp(10, 10_000);
        let mut file = match std::fs::File::create(&path) {
            Ok(f) => std::io::BufWriter::new(f),
            Err(e) => {
                eprintln!("mtlvk: MTLVK_SAMPLE: {e}");
                return;
            }
        };
        let _ = writeln!(file, "mtlvk-samples 1 hz {hz}");
        // SAFETY: installs a handler that only touches atomics and makes async-signal-safe syscalls; then the timer.
        unsafe {
            let mut sa: libc::sigaction = std::mem::zeroed();
            sa.sa_sigaction = on_prof as extern "C" fn(libc::c_int, *mut libc::siginfo_t, *mut libc::c_void) as usize;
            sa.sa_flags = libc::SA_SIGINFO | libc::SA_RESTART;
            libc::sigemptyset(&mut sa.sa_mask);
            libc::sigaction(libc::SIGPROF, &sa, std::ptr::null_mut());
            let us = (1_000_000 / hz) as libc::suseconds_t;
            let it = libc::itimerval { it_interval: libc::timeval { tv_sec: 0, tv_usec: us }, it_value: libc::timeval { tv_sec: 0, tv_usec: us } };
            libc::setitimer(libc::ITIMER_PROF, &it, std::ptr::null_mut());
        }
        *SAMPLE_OUT.lock().unwrap_or_else(|e| e.into_inner()) = Some(SampleOut { file, tail: 0, maps_written: 0 });
        let _ = std::thread::Builder::new().name("sampler".into()).spawn(|| loop {
            // the writer must not be sampled into a feedback loop: it sleeps most of the time
            std::thread::sleep(std::time::Duration::from_secs(1));
            if let Some(out) = SAMPLE_OUT.lock().unwrap_or_else(|e| e.into_inner()).as_mut() {
                out.drain(false);
            }
        });
        eprintln!("mtlvk: sampling CPU at {hz} Hz into {}", std::path::Path::new(&path).display());
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn cb(cmds: &[(u32, Vec<u8>)]) -> Vec<u8> {
        let mut b = Vec::new();
        for (kind, payload) in cmds {
            b.extend_from_slice(&kind.to_le_bytes());
            b.extend_from_slice(&(payload.len() as u32).to_le_bytes());
            b.extend_from_slice(payload);
        }
        b
    }

    fn buffer(id: u64, offset: u64) -> Vec<u8> {
        [id.to_le_bytes(), offset.to_le_bytes(), 0x1_0000_0000u64.to_le_bytes()].concat()
    }

    #[test]
    fn repeats_tell_exact_from_offsets_only_and_count_draws() {
        let draw = (C_RE_DRAW, vec![0; 20]);
        let a = cb(&[(C_RE_BUFFER, buffer(1, 0)), draw.clone(), draw.clone()]);
        let moved = cb(&[(C_RE_BUFFER, buffer(1, 256)), draw.clone(), draw.clone()]);
        let other = cb(&[(C_RE_BUFFER, buffer(2, 0)), draw.clone(), draw.clone()]);
        assert_eq!(cb_hashes(3, &a).2, 2);
        assert_ne!(cb_hashes(3, &a).0, cb_hashes(3, &moved).0);
        assert_eq!(cb_hashes(3, &a).1, cb_hashes(3, &moved).1);
        assert_ne!(cb_hashes(3, &a).1, cb_hashes(3, &other).1);
        let mut r = Repeats::default();
        for body in [&a, &a, &moved, &other] {
            r.cb(3, body);
        }
        assert_eq!(r.cbs, [1, 1, 2]);
        assert_eq!(r.draws, [2, 2, 4]);
        // a truncated command buffer hashes what it holds and stops
        assert_eq!(cb_hashes(3, &a[..30]).2, 0);
    }
}
