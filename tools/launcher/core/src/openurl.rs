//! host/openurl, the com.x86sim.openurl job in a device (what CoreSimulatorBridge does in a Mac's simulator): it takes
//! one line at a time from the queue file <data>/tmp/x86sim-openurl, a URL to open ("app <bundle id>": an app), or a
//! request "req <id> <json>" whose answer is the line "result <id> <json>" in <data>/var/log/x86sim-openurl.log.
//! Clients stage their line in a file of their own and rename it in under <queue>.lock once the queue is empty, however
//! long that takes: the helper takes the file whole and removes it, so a request put over another loses that one.
use serde_json::Value;
use std::io::{Read, Seek, SeekFrom};
use std::os::fd::AsRawFd;
use std::path::{Path, PathBuf};
use std::time::{Duration, Instant};

pub fn queue(data: &Path) -> PathBuf {
    data.join("tmp/x86sim-openurl")
}

pub fn log(data: &Path) -> PathBuf {
    data.join("var/log/x86sim-openurl.log")
}

/// Ends the file of a request whose client waits for the answer and holds the file's flock meanwhile (the helper skips
/// blank lines). One without it has nobody to wait for, or is from an older client: it stays until it is taken.
const OWNED: &str = " \n";

/// How long a request may wait for its turn: the helper is busy with one request at a time, an install for up to 300 s
/// (apps.rs INSTALL). From the last change in the queue, so a queue that moves is waited for.
const TURN: Duration = Duration::from_secs(300 + 30);

/// A request in the queue: its file, still open after the rename, so what becomes of it is known whoever comes next.
pub(crate) struct Queued(std::fs::File);

impl Queued {
    /// The helper removes the file as it takes it.
    pub(crate) fn taken(&self) -> bool {
        use std::os::unix::fs::MetadataExt;
        self.0.metadata().is_ok_and(|m| m.nlink() == 0)
    }

    /// Nobody waits for it any longer: the helper finds an empty request. Emptied and not removed: the helper reads the
    /// file and then removes whatever has its name, so another client's request put there in between would be lost.
    /// Whether the phone took it after all, just before.
    pub(crate) fn withdraw(&self) -> bool {
        let _ = self.0.set_len(0);
        self.taken()
    }
}

fn try_flock(f: &std::fs::File, how: i32) -> bool {
    // SAFETY: the descriptor is open for the call.
    unsafe { libc::flock(f.as_raw_fd(), how | libc::LOCK_NB) == 0 }
}

/// The request file at `p` when its client is gone (killed, say): the kernel then let go of the file's lock. Opened for
/// reading: each close of a file that was open for writing here wakes the phone's helper (its inotify watch).
fn abandoned(p: &Path) -> Option<std::fs::File> {
    let mut f = std::fs::File::open(p).ok()?;
    let mut text = vec![];
    f.read_to_end(&mut text).ok()?;
    (text.ends_with(format!("\n{OWNED}").as_bytes()) && try_flock(&f, libc::LOCK_SH)).then_some(f)
}

/// Empties the request in the queue when its client is gone: that very file, whatever has its name by now.
fn clear_abandoned(q: &Path) {
    if let Some(f) = abandoned(q) {
        if let Ok(w) = std::fs::OpenOptions::new().write(true).open(format!("/proc/self/fd/{}", f.as_raw_fd())) {
            let _ = w.set_len(0);
        }
    }
}

/// Removes the files that killed clients staged and never put in the queue (the caller holds <queue>.lock).
fn sweep_staged(q: &Path) {
    let (Some(dir), Some(name)) = (q.parent(), q.file_name()) else { return };
    let prefix = format!("{}.new.", name.to_string_lossy());
    for e in std::fs::read_dir(dir).into_iter().flatten().flatten().filter(|e| e.file_name().to_string_lossy().starts_with(&prefix)) {
        if abandoned(&e.path()).is_some() {
            let _ = std::fs::remove_file(e.path());
        }
    }
}

/// Puts `line` (no newline) in the device's queue once every earlier request was taken: it never replaces one. An error
/// (TimedOut) when the queue has not moved for `turn`; every `tick` of waiting goes to `say`. The answers start where
/// the log ended as the request went in.
pub(crate) fn put(data: &Path, line: &str, owned: bool, turn: Duration, tick: Duration, say: impl Fn(&str)) -> std::io::Result<(Queued, Answers)> {
    use std::io::Write;
    use std::os::unix::fs::MetadataExt;
    let q = queue(data);
    let staging = PathBuf::from(format!("{}.new.{}.{}", q.display(), std::process::id(), &crate::share::random_token()[..12]));
    let mut file = std::fs::File::create(&staging)?;
    let placed = (|| {
        if owned && !try_flock(&file, libc::LOCK_EX) {
            return Err(std::io::Error::last_os_error());
        }
        file.write_all(format!("{line}\n{}", if owned { OWNED } else { "" }).as_bytes())?;
        let lock = std::fs::OpenOptions::new().create(true).append(true).open(format!("{}.lock", q.display()))?;
        let start = Instant::now();
        let (mut moved, mut said, mut front, mut ours) = (start, start, None, false);
        loop {
            if !ours && try_flock(&lock, libc::LOCK_EX) {
                ours = true;
                sweep_staged(&q);
            }
            let now = std::fs::metadata(&q).ok().map(|m| (m.ino(), m.mtime(), m.mtime_nsec()));
            if ours && now.is_none() {
                let answers = Answers::new(data);
                return std::fs::rename(&staging, &q).map(|_| answers);
            }
            if ours {
                clear_abandoned(&q);
            }
            if now != front {
                (front, moved) = (now, Instant::now());
            }
            if moved.elapsed() >= turn {
                let why = format!("the phone has not taken an earlier request for {} s: this one was not sent (is the device booted? see {}; if it is and this goes on, delete {})", turn.as_secs(), log(data).display(), q.display());
                return Err(std::io::Error::new(std::io::ErrorKind::TimedOut, why));
            }
            if said.elapsed() >= tick {
                said = Instant::now();
                say(&format!("waiting for an earlier request that the phone has not taken yet, {} s so far", start.elapsed().as_secs()));
            }
            std::thread::sleep(Duration::from_millis(20));
        }
    })();
    match placed {
        Ok(answers) => Ok((Queued(file), answers)),
        Err(e) => {
            let _ = std::fs::remove_file(&staging);
            Err(e)
        }
    }
}

/// Opens a URL as `simctl openurl` does ("app <bundle id>": an app, also one the home screen doesn't show)
pub fn enqueue(data: &Path, line: &str) -> std::io::Result<()> {
    put(data, line, false, TURN, crate::apps::TICK, |p| eprintln!("x86sim: {p}")).map(|_| ())
}

/// Snapshot the end before publishing a request. A warm device can have a long history
/// of app installs and JSON replies. Only consume appended bytes, including across wakes.
pub(crate) struct Answers {
    path: PathBuf,
    pos: u64,
    line: Vec<u8>,
}

impl Answers {
    pub(crate) fn new(data: &Path) -> Self {
        let path = log(data);
        let pos = std::fs::metadata(&path).map(|m| m.len()).unwrap_or(0);
        Self { path, pos, line: vec![] }
    }

    fn scan<T>(&mut self, parse: &impl Fn(&str) -> Option<T>) -> Option<T> {
        let mut f = std::fs::File::open(&self.path).ok()?;
        let len = f.metadata().ok()?.len();
        if len < self.pos {
            self.pos = 0;
            self.line.clear();
        }
        if len == self.pos {
            return None;
        }
        let mut b = vec![];
        f.seek(SeekFrom::Start(self.pos)).ok()?;
        f.take(len - self.pos).read_to_end(&mut b).ok()?;
        self.pos += b.len() as u64;
        // whole lines only: an install's "<bid>: " alone is not its answer, "failed ..." may be in the next write
        let lines = crate::logs::complete_lines(&mut self.line, &b);
        lines.split_inclusive(|&c| c == b'\n').find_map(|l| parse(String::from_utf8_lossy(l).trim_end_matches(['\r', '\n'])))
    }

    pub(crate) fn wait<T>(&mut self, timeout: Duration, parse: impl Fn(&str) -> Option<T>) -> Option<T> {
        let end = Instant::now() + timeout;
        // Arm before the first read: even a reply already written or arriving during that
        // read is covered. A bounded fallback covers a missing log, lost events and rotation.
        let mut watch = watch_log(&self.path);
        let mut delay = Duration::from_millis(10);
        loop {
            if let Some(answer) = self.scan(&parse) {
                return Some(answer);
            }
            let left = end.checked_duration_since(Instant::now())?;
            if let Some(fd) = &mut watch {
                let mut p = libc::pollfd { fd: fd.as_raw_fd(), events: libc::POLLIN, revents: 0 };
                let ms = left.as_millis().clamp(1, 500) as i32;
                // SAFETY: p is one writable entry; fd stays open for the call.
                let n = unsafe { libc::poll(&mut p, 1, ms) };
                if n < 0 || (n > 0 && !matches!(fd.read(&mut [0; 4096]), Ok(1..))) {
                    watch = None;
                }
            } else {
                std::thread::sleep(delay.min(left));
                delay = (delay * 2).min(Duration::from_millis(200));
            }
        }
    }
}

fn watch_log(path: &Path) -> Option<std::fs::File> {
    use std::os::fd::FromRawFd;
    let name = std::ffi::CString::new(path.as_os_str().as_encoded_bytes()).ok()?;
    // SAFETY: on success the returned descriptor is fresh, owned by the File below.
    let fd = unsafe { libc::inotify_init1(libc::IN_CLOEXEC | libc::IN_NONBLOCK) };
    if fd < 0 {
        return None;
    }
    let f = unsafe { std::fs::File::from_raw_fd(fd) };
    // SAFETY: both fd and the NUL-terminated name are live for this call.
    let wd = unsafe { libc::inotify_add_watch(fd, name.as_ptr(), libc::IN_MODIFY) };
    (wd >= 0).then_some(f)
}

/// One request (`cmd` plus the fields of `kw`, an object) and its answer; None when none came in `timeout` (it is then
/// withdrawn, if the phone has not taken it), an error when an earlier request kept it out of the queue.
/// The helper writes and flushes one line, the same as for installs.
pub fn request(data: &Path, cmd: &str, kw: &Value, timeout: Duration) -> std::io::Result<Option<Value>> {
    let mut req = kw.as_object().cloned().unwrap_or_default();
    req.insert("cmd".into(), Value::String(cmd.into()));
    let rid = crate::share::random_token()[..12].to_string();
    let (queued, mut answers) = put(data, &format!("req {rid} {}", Value::Object(req)), true, timeout.max(Duration::from_secs(10)), timeout, |_| ())?;
    let key = format!("result {rid} ");
    let answer = answers.wait(timeout, |line| serde_json::from_str(line.strip_prefix(&key)?).ok());
    if answer.is_none() {
        queued.withdraw();
    }
    Ok(answer)
}

/// The environment of an app whose os_log goes to <data>/var/log/oslog.<executable>.<pid>.log: libsimshim's os_log
/// formatter (host/simshim/diag/oslogdiag.m) turns on for X86SIM_OSLOG, without logd or diagnosticd
pub fn oslog_env(data: &Path) -> serde_json::Map<String, Value> {
    let dir = format!("{}{}", crate::rundir::DARLING_VIEW, data.join("var/log").display());
    [("X86SIM_OSLOG".to_string(), Value::from("all")), ("X86SIM_OSLOG_DIR".to_string(), Value::from(dir))].into_iter().collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn answers_only_parse_new_complete_lines_once() {
        use std::io::Write;
        let data = std::env::temp_dir().join(format!("x86sim-answers-{}", std::process::id()));
        std::fs::create_dir_all(data.join("var/log")).unwrap();
        let mut f = std::fs::File::create(log(&data)).unwrap();
        writeln!(f, "uninstall example: ok").unwrap();
        let mut answers = Answers::new(&data);
        let count = std::cell::Cell::new(0);
        let parse = |l: &str| {
            count.set(count.get() + 1);
            l.strip_prefix("uninstall example: ").map(String::from)
        };
        write!(f, "other client\nuninstall example: ").unwrap();
        assert_eq!(answers.scan(&parse), None);
        assert_eq!(answers.scan(&parse), None);
        assert_eq!(count.get(), 1);
        f.write_all(b"failed \xc3").unwrap();
        assert_eq!(answers.scan(&parse), None);
        f.write_all(b"\xa9\r\n").unwrap();
        assert_eq!(answers.scan(&parse).as_deref(), Some("failed é"));
        assert_eq!(count.get(), 2);
        std::fs::write(log(&data), "uninstall example: ok\n").unwrap();
        assert_eq!(answers.scan(&parse).as_deref(), Some("ok"));
        std::fs::remove_dir_all(&data).unwrap();
    }

    #[test]
    fn missing_log_can_still_deliver_a_reply() {
        let data = std::env::temp_dir().join(format!("x86sim-late-log-{}", std::process::id()));
        std::fs::create_dir_all(data.join("var/log")).unwrap();
        let mut answers = Answers::new(&data);
        assert!(watch_log(&answers.path).is_none());
        let path = log(&data);
        let writer = std::thread::spawn(move || {
            std::thread::sleep(Duration::from_millis(25));
            std::fs::write(path, "other\nresult tag 42\n").unwrap();
        });
        assert_eq!(answers.wait(Duration::from_secs(5), |l| l.strip_prefix("result tag ")?.parse::<u32>().ok()), Some(42));
        writer.join().unwrap();
        std::fs::remove_dir_all(&data).unwrap();
    }

    /// A device's data dir, and a stand-in helper that is `busy` for a while with each request, as with an install; as
    /// the real one, it reads the file and then removes whatever has its name. It ends with an "end" line.
    fn phone(tag: &str, busy: Duration) -> (PathBuf, std::thread::JoinHandle<Vec<String>>) {
        let t = std::env::temp_dir().join(format!("x86sim-queue-{tag}-{}", std::process::id()));
        std::fs::create_dir_all(t.join("tmp")).unwrap();
        std::fs::create_dir_all(t.join("var/log")).unwrap();
        std::fs::write(log(&t), "openurl: ready\n").unwrap();
        let data = t.clone();
        let helper = std::thread::spawn(move || {
            use std::io::Write;
            let mut took = vec![];
            loop {
                std::thread::sleep(Duration::from_millis(5));
                let Ok(text) = std::fs::read_to_string(queue(&data)) else { continue };
                std::thread::sleep(Duration::from_millis(30));
                std::fs::remove_file(queue(&data)).unwrap();
                for l in text.lines().map(str::trim).filter(|l| !l.is_empty()) {
                    if l == "end" {
                        return took;
                    }
                    took.push(l.to_string());
                    std::thread::sleep(busy);
                    writeln!(std::fs::OpenOptions::new().append(true).open(log(&data)).unwrap(), "{l}: ok").unwrap();
                }
            }
        });
        (t, helper)
    }

    #[test]
    fn no_request_replaces_another() {
        let (t, helper) = phone("many", Duration::from_millis(300));
        let clients: Vec<_> = (0..6)
            .map(|i| {
                let t = t.clone();
                std::thread::spawn(move || {
                    let line = format!("install tmp/{i}");
                    // each waits its turn, longer in all than its limit for a queue that stands still
                    let (_queued, mut answers) = put(&t, &line, true, Duration::from_millis(1000), Duration::from_secs(9), |_| ()).unwrap();
                    answers.wait(Duration::from_secs(20), |l| (l == format!("{line}: ok")).then_some(())).expect("an answer")
                })
            })
            .collect();
        for c in clients {
            c.join().unwrap();
        }
        enqueue(&t, "end").unwrap();
        let mut took = helper.join().unwrap();
        took.sort();
        assert_eq!(took, (0..6).map(|i| format!("install tmp/{i}")).collect::<Vec<_>>());
        std::fs::remove_dir_all(&t).unwrap();
    }

    #[test]
    fn what_becomes_of_a_request_nobody_takes() {
        let t = std::env::temp_dir().join(format!("x86sim-untaken-{}", std::process::id()));
        std::fs::create_dir_all(t.join("tmp")).unwrap();
        let ms = Duration::from_millis;
        let said = std::cell::RefCell::new(vec![]);
        let second = || put(&t, "install tmp/b", true, ms(300), ms(100), |p| said.borrow_mut().push(p.to_string()));
        let now = || std::fs::read_to_string(queue(&t)).unwrap();
        // its client lives: the second one says that it waits, gives up and leaves it alone
        let (first, _) = put(&t, "install tmp/a", true, ms(300), ms(100), |_| ()).unwrap();
        let e = second().err().unwrap();
        assert_eq!(e.kind(), std::io::ErrorKind::TimedOut);
        assert!(e.to_string().contains("has not taken an earlier request"), "{e}");
        assert!(said.borrow().iter().any(|p| p.starts_with("waiting for an earlier request")), "{said:?}");
        assert!(now().starts_with("install tmp/a\n") && !first.taken());
        // its client is gone (its lock went with it): emptied in place, for the phone to remove
        drop(first);
        assert!(second().is_err());
        assert_eq!(now(), "");
        std::fs::remove_file(queue(&t)).unwrap();
        // nobody waits for an answer to this one, or an older client sent it: it stays
        put(&t, "https://example.com", false, ms(300), ms(100), |_| ()).unwrap();
        assert!(second().is_err());
        assert_eq!(now(), "https://example.com\n");
        std::fs::remove_file(queue(&t)).unwrap();
        // withdrawn while in the queue; taken; withdrawn after that, which must not touch the next one
        let (third, _) = second().unwrap();
        assert_eq!((third.withdraw(), now().as_str(), third.taken()), (false, "", false));
        std::fs::remove_file(queue(&t)).unwrap();
        assert!(third.taken());
        let (_fourth, _) = second().unwrap();
        assert!(third.withdraw(), "taken after all");
        assert_eq!(now(), format!("install tmp/b\n{OWNED}"));
        // what a killed client staged goes with the next request; a live one's and an unmarked one stay
        let staged = |n: &str| PathBuf::from(format!("{}.new.{n}", queue(&t).display()));
        for n in ["dead", "live", "other"] {
            std::fs::write(staged(n), format!("x\n{}", if n == "other" { "" } else { OWNED })).unwrap();
        }
        let live = std::fs::File::open(staged("live")).unwrap();
        assert!(try_flock(&live, libc::LOCK_EX));
        assert!(second().is_err());
        assert_eq!(["dead", "live", "other"].map(|n| staged(n).exists()), [false, true, true]);
        std::fs::remove_file(staged("live")).unwrap();
        std::fs::remove_file(staged("other")).unwrap();
        // no staged file is left behind
        let left: Vec<_> = std::fs::read_dir(t.join("tmp")).unwrap().flatten().map(|e| e.file_name()).filter(|n| n.to_string_lossy().contains(".new.")).collect();
        assert!(left.is_empty(), "{left:?}");
        std::fs::remove_dir_all(&t).unwrap();
    }

    #[test]
    fn request_round_trip() {
        // a stand-in helper: takes the queued request, answers it in the log
        let t = std::env::temp_dir().join(format!("x86sim-openurl-{}", std::process::id()));
        std::fs::create_dir_all(t.join("tmp")).unwrap();
        std::fs::create_dir_all(t.join("var/log")).unwrap();
        std::fs::write(log(&t), "result old {}\n").unwrap();
        let data = t.clone();
        let helper = std::thread::spawn(move || {
            let q = queue(&data);
            for _ in 0..200 {
                if let Ok(l) = std::fs::read_to_string(&q) {
                    std::fs::remove_file(&q).unwrap();
                    let mut it = l.trim_end().splitn(3, ' ');
                    assert_eq!(it.next(), Some("req"));
                    let rid = it.next().unwrap().to_string();
                    let v: Value = serde_json::from_str(it.next().unwrap()).unwrap();
                    use std::io::Write;
                    let mut f = std::fs::OpenOptions::new().append(true).open(log(&data)).unwrap();
                    writeln!(f, "result {rid} {}", serde_json::json!({"ok": true, "echo": v})).unwrap();
                    return;
                }
                std::thread::sleep(Duration::from_millis(10));
            }
        });
        let r = request(&t, "ui", &serde_json::json!({"what": "appearance"}), Duration::from_secs(5)).unwrap().unwrap();
        helper.join().unwrap();
        assert_eq!(r["echo"], serde_json::json!({"cmd": "ui", "what": "appearance"}));
        // nobody answers: None in time
        assert!(request(&t, "ui", &serde_json::json!({}), Duration::from_millis(300)).unwrap().is_none());
        std::fs::remove_dir_all(&t).unwrap();
    }
}
