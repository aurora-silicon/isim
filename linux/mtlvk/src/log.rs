//! isim: a log line goes out in one write.
//!
//! std's `eprintln!` hands stderr, which has no buffer, every piece of its format on its own: "+{:.3} s" alone is four
//! writes. The suite and the harnesses write to the same log, so one of their lines could begin in the middle of ours
//! ("35suite: ..."), and a check that reads its first word counted a passed case as failed.
//!
//! The macro stands in for std's in every module that main.rs names after this one.

macro_rules! eprintln {
    ($($arg:tt)*) => { $crate::log::line(format_args!($($arg)*)) };
}

pub fn line(args: std::fmt::Arguments) {
    let line = format!("{args}\n");
    // one argument and no text around it: std passes it on whole, and a test's output is still captured
    std::eprint!("{line}");
}

#[cfg(test)]
mod tests {
    /// Run by the test below, in a process of its own.
    #[test]
    #[ignore = "writes the lines that a_line_is_one_write reads"]
    fn two_lines() {
        let (seconds, id) = (0.035, 7);
        eprintln!("mtlvk: startup: done +{seconds:.3} s, {id:#x} of {}", "all");
        eprintln!("mtlvk: plain");
    }

    #[test]
    fn a_line_is_one_write() {
        // a datagram socket keeps every write apart
        let (ours, theirs) = std::os::unix::net::UnixDatagram::pair().unwrap();
        let done = std::process::Command::new(std::env::current_exe().unwrap())
            .args(["--exact", "log::tests::two_lines", "--ignored", "--nocapture"])
            .stdout(std::process::Stdio::null())
            .stderr(std::os::fd::OwnedFd::from(theirs))
            .status()
            .unwrap();
        assert!(done.success());
        ours.set_nonblocking(true).unwrap();
        let mut writes = Vec::new();
        let mut buf = [0; 4096];
        while let Ok(n @ 1..) = ours.recv(&mut buf) {
            writes.push(String::from_utf8(buf[..n].to_vec()).unwrap());
        }
        assert_eq!(writes, ["mtlvk: startup: done +0.035 s, 0x7 of all\n", "mtlvk: plain\n"]);
    }
}
