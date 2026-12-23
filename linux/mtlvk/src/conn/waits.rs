//! The client's waits for values of shared events (EVENT_WAIT): `waitUntilSignaledValue:timeoutMS:` and
//! `notifyListener:atValue:block:` without polling, and a listener that runs in the middle of a command buffer.
//!
//! Each wait is a listener of the runtime's event and is answered once, by EV_EVENT with the client's number of it. It
//! ends with its answer, with EVENT_WAIT_CANCEL (a timeout is the client's), with its event, or with the connection: then
//! its listener goes too. An answer may cross a cancel; the client ignores numbers it no longer knows.

use super::Sink;
use crate::proto::*;
use metal2vulkan_runtime::{ListenerHandle, SharedEvent};
use std::collections::HashMap;
use std::sync::{Arc, Mutex, MutexGuard, PoisonError};

/// wait -> its event's id and its listener
type Held = HashMap<u64, (u64, ListenerHandle)>;

#[derive(Default)]
pub struct Waits(Arc<Mutex<Held>>);

fn lock(held: &Mutex<Held>) -> MutexGuard<'_, Held> {
    held.lock().unwrap_or_else(PoisonError::into_inner)
}

/// Sent with the waits locked, so that answers go in the order the waits were met.
fn answer(out: &Sink, wait: u64, value: u64, status: u32) {
    let mut w = Wr::default();
    w.u64(wait).u64(value).u32(status).u32(0);
    out(EV_EVENT, 0, w.0);
}

impl Waits {
    pub fn begin(&self, out: &Sink, wait: u64, id: u64, event: Option<&SharedEvent>, value: u64) {
        let mut held = lock(&self.0);
        let Some(event) = event else {
            return answer(out, wait, 0, EVENT_GONE);
        };
        // reached: answered from here, but behind the waits the completion thread may be about to answer
        if !held.values().any(|(e, _)| *e == id) {
            let now = event.signaled_value();
            if now >= value {
                return answer(out, wait, now, EVENT_MET);
            }
        }
        // (the listener waits for the lock, so for its entry)
        let (waits, sink) = (Arc::downgrade(&self.0), out.clone());
        let listener = event.add_listener(value, move |now| {
            if let Some(waits) = waits.upgrade() {
                let mut held = lock(&waits);
                if held.remove(&wait).is_some() {
                    answer(&sink, wait, now, EVENT_MET);
                }
            }
        });
        match listener {
            Ok(listener) => {
                held.insert(wait, (id, listener));
            }
            Err(e) => {
                eprintln!("mtlvk: EVENT_WAIT: {e}");
                answer(out, wait, 0, EVENT_GONE);
            }
        }
    }

    pub fn cancel(&self, wait: u64) {
        if let Some((_, listener)) = lock(&self.0).remove(&wait) {
            listener.cancel();
        }
    }

    /// The client deleted the event: its waits end.
    pub fn event_gone(&self, out: &Sink, id: u64) {
        let mut held = lock(&self.0);
        for (wait, (_, listener)) in held.extract_if(|_, (event, _)| *event == id) {
            listener.cancel();
            answer(out, wait, 0, EVENT_GONE);
        }
    }

    /// The connection ends: no answer goes out any more.
    pub fn end(&self) {
        for (_, (_, listener)) in lock(&self.0).drain() {
            listener.cancel();
        }
    }

    pub fn len(&self) -> usize {
        lock(&self.0).len()
    }
}

/// EVENT_WAIT through the requests: answers in the middle of a command buffer, many waiters, a jump past values, cancels
/// that cross answers, a deleted event and a lost connection. No case may leave a listener on its event.
pub fn selftest(device: &metal2vulkan_runtime::Device) -> super::Res<()> {
    use std::sync::mpsc::{channel, Receiver};
    use std::time::Duration;
    const LONG: Duration = Duration::from_secs(20);
    const SHORT: Duration = Duration::from_millis(100);
    let (tx, rx) = channel::<(u32, Vec<u8>)>();
    let tx = Mutex::new(tx);
    let mut s = super::State::new(device.clone(), Arc::new(move |op, _, p| {
        let _ = lock_any(&tx).send((op, p));
    }))?;
    fn lock_any<T>(m: &Mutex<T>) -> MutexGuard<'_, T> {
        m.lock().unwrap_or_else(PoisonError::into_inner)
    }
    fn send(s: &mut super::State, op: u32, words: &[u64]) {
        let mut w = Wr::default();
        for v in words {
            w.u64(*v);
        }
        s.handle(op, &w.0, None);
    }
    /// (wait, value, status) of the next answer
    fn next(rx: &Receiver<(u32, Vec<u8>)>, patience: Duration) -> Option<(u64, u64, u32)> {
        let (op, p) = rx.recv_timeout(patience).ok()?;
        let mut r = Rd::new(&p);
        Some(if op == EV_EVENT { (r.u64(), r.u64(), r.u32()) } else { (r.u64(), 0, u32::MAX) })
    }
    let check = |ok: bool, what: String| if ok { Ok(()) } else { Err(format!("event waits: {what}")) };
    let (a, b, queue, cb) = (0x401u64, 0x402u64, 0x403u64, 0x404u64);
    for id in [a, b] {
        let mut w = Wr::default();
        w.u64(id).u32(1).u32(0);
        s.handle(EVENT_NEW, &w.0, None);
    }
    send(&mut s, QUEUE_NEW, &[queue]);
    let (event_a, event_b) = (s.event(a)?.clone(), s.event(b)?.clone());
    let commit = |s: &mut super::State, cb: u64, cmds: &[(u32, u64, u64)]| {
        let mut w = Wr::default();
        w.u64(queue).u64(cb).u32(cmds.len() as u32).u32(0);
        for &(op, event, value) in cmds {
            w.u32(op).u32(16).u64(event).u64(value);
        }
        s.handle(CB_COMMIT, &w.0, None);
    };

    // the listener's answer lets the command buffer that signalled it go on
    send(&mut s, EVENT_WAIT, &[1, a, 1]);
    commit(&mut s, cb, &[(C_SIGNAL, a, 1), (C_WAIT, b, 1), (C_SIGNAL, a, 2)]);
    let got = next(&rx, LONG);
    check(got == Some((1, 1, EVENT_MET)), format!("in a command buffer: {got:?}"))?;
    send(&mut s, EVENT_SET, &[b, 1]);
    let got = next(&rx, LONG);
    check(got == Some((cb, 0, u32::MAX)), format!("the command buffer after its listener: {got:?}"))?;
    send(&mut s, EVENT_WAIT, &[2, a, 2]);
    let got = next(&rx, LONG);
    check(got == Some((2, 2, EVENT_MET)), format!("a value already reached: {got:?}"))?;

    // waiters for 33..=64 on one event; the GPU signals 50 at once, then the host sets 100
    for wait in 33..=64 {
        send(&mut s, EVENT_WAIT, &[wait, a, wait]);
    }
    check(next(&rx, SHORT).is_none() && event_a.listener_count() == 32, format!("{} listeners of 32", event_a.listener_count()))?;
    commit(&mut s, cb + 1, &[(C_SIGNAL, a, 50)]);
    let mut met: Vec<_> = (0..19).filter_map(|_| next(&rx, LONG)).collect();
    met.retain(|&(wait, ..)| wait != cb + 1);
    check(met == (33..=50).map(|wait| (wait, 50, EVENT_MET)).collect::<Vec<_>>(), format!("a jump to 50: {met:?}"))?;
    check(next(&rx, SHORT).is_none(), "an answer too many".into())?;
    send(&mut s, EVENT_SET, &[a, 100]);
    let met: Vec<_> = (0..14).filter_map(|_| next(&rx, LONG)).collect();
    check(met == (51..=64).map(|wait| (wait, 100, EVENT_MET)).collect::<Vec<_>>(), format!("the host's 100: {met:?}"))?;

    // a cancelled wait leaves nothing and is not answered
    send(&mut s, EVENT_WAIT, &[70, a, 200]);
    send(&mut s, EVENT_WAIT_CANCEL, &[70]);
    check(event_a.listener_count() == 0 && s.waits.len() == 0, "a cancelled wait's listener is left".into())?;
    send(&mut s, EVENT_SET, &[a, 200]);
    check(next(&rx, SHORT).is_none(), "a cancelled wait was answered".into())?;

    // answers that cross their cancel: one at most, and nothing left
    let (mut answered, rounds) = (0, 2000);
    let (go, turn) = channel::<u64>();
    let setter = std::thread::spawn({
        let event = event_a.clone();
        move || turn.iter().for_each(|value| event.set_signaled_value(value))
    });
    for n in 0..rounds {
        let value = 1000 + n;
        send(&mut s, EVENT_WAIT, &[value, a, value]);
        let _ = go.send(value);
        for _ in 0..(n % 40) * 20 {
            std::hint::spin_loop();
        }
        send(&mut s, EVENT_WAIT_CANCEL, &[value]);
    }
    drop(go);
    let _ = setter.join();
    let mut last = 0;
    while let Some((wait, _, status)) = next(&rx, SHORT) {
        check(wait > last && status == EVENT_MET, format!("answer {wait} after {last}"))?;
        last = wait;
        answered += 1;
    }
    check(event_a.listener_count() == 0 && s.waits.len() == 0, "a crossed wait's listener is left".into())?;

    // the event is deleted while it is waited for; a wait on an event that is not there
    send(&mut s, EVENT_WAIT, &[80, b, 9]);
    send(&mut s, EVENT_WAIT, &[81, a, 9000]);
    send(&mut s, OBJ_DEL, &[b]);
    let got = next(&rx, LONG);
    check(got == Some((80, 0, EVENT_GONE)) && event_b.listener_count() == 0, format!("a deleted event: {got:?}"))?;
    send(&mut s, EVENT_WAIT, &[82, b, 1]);
    let got = next(&rx, LONG);
    check(got == Some((82, 0, EVENT_GONE)), format!("no such event: {got:?}"))?;
    event_b.set_signaled_value(9);

    // C_WAIT with a limit gives up as a timeout, and the signal after it does not land; the queue goes on, and a wait
    // without the field (an older client's) has no limit
    let mut w = Wr::default();
    w.u64(queue).u64(cb + 2).u32(2).u32(0);
    w.u32(C_WAIT).u32(24).u64(a).u64(9000).u64(50_000_000);
    w.u32(C_SIGNAL).u32(16).u64(a).u64(8000);
    let begun = std::time::Instant::now();
    s.handle(CB_COMMIT, &w.0, None);
    let (_, p) = rx.recv_timeout(LONG).map_err(|_| "event waits: a wait with a limit does not end".to_string())?;
    let mut r = Rd::new(&p);
    let got = (r.u64(), r.u32(), r.u32(), begun.elapsed() >= Duration::from_millis(50), event_a.signaled_value() < 8000);
    check(got == (cb + 2, 5, 2, true, true), format!("a wait with a limit: {got:?}"))?;
    commit(&mut s, cb + 3, &[(C_WAIT, a, 8500)]);
    check(next(&rx, SHORT).is_none(), "a wait without a limit gave up".into())?;
    send(&mut s, EVENT_SET, &[a, 8500]);
    let got = next(&rx, LONG);
    check(got == Some((cb + 3, 0, u32::MAX)), format!("the queue after a timeout: {got:?}"))?;

    // the connection ends with a wait open
    check(event_a.listener_count() == 1, "the last wait is not there".into())?;
    drop(s);
    check(event_a.listener_count() == 0, "a lost connection's listener is left".into())?;
    event_a.set_signaled_value(9000);
    check(next(&rx, SHORT).is_none(), "an answer after the connection".into())?;
    println!("event waits: ok ({answered} of {rounds} answers crossed their cancel)");
    Ok(())
}

/// QUEUE_ABANDON through the requests, as metalhostd sends it for an app that is gone: a queue's command buffers behind
/// an event nobody signals all end with an error, in order, and their signals do not land; another queue's stay and are
/// done. And a queue takes more command buffers than Metal's default maximum, 64, while the first still waits: the event
/// is signalled through the same requests.
pub fn selftest_abandon(device: &metal2vulkan_runtime::Device) -> super::Res<()> {
    use std::time::Duration;
    const LONG: Duration = Duration::from_secs(20);
    const SHORT: Duration = Duration::from_millis(100);
    const HELD: u64 = 200;
    let (tx, rx) = std::sync::mpsc::channel::<(u32, Vec<u8>)>();
    let tx = Mutex::new(tx);
    let mut s = super::State::new(device.clone(), Arc::new(move |op, _, p| {
        let _ = tx.lock().unwrap_or_else(PoisonError::into_inner).send((op, p));
    }))?;
    let send = |s: &mut super::State, op: u32, words: &[u64]| {
        let w = words.iter().fold(Wr::default(), |mut w, v| {
            w.u64(*v);
            w
        });
        s.handle(op, &w.0, None);
    };
    /// (command buffer, status, error) of the next one that ends
    fn next(rx: &std::sync::mpsc::Receiver<(u32, Vec<u8>)>, patience: Duration) -> Option<(u64, u32, u32)> {
        let (_, p) = rx.recv_timeout(patience).ok()?;
        let mut r = Rd::new(&p);
        Some((r.u64(), r.u32(), r.u32()))
    }
    let commit = |s: &mut super::State, queue: u64, cb: u64, cmds: &[(u32, u64, u64)]| {
        let mut w = Wr::default();
        w.u64(queue).u64(cb).u32(cmds.len() as u32).u32(0);
        for &(op, event, value) in cmds {
            w.u32(op).u32(16).u64(event).u64(value);
        }
        s.handle(CB_COMMIT, &w.0, None);
    };
    let check = |ok: bool, what: String| if ok { Ok(()) } else { Err(format!("abandoned queue: {what}")) };
    let (never, theirs, after) = (0x501u64, 0x502u64, 0x503u64);
    for id in [never, theirs, after] {
        let mut w = Wr::default();
        w.u64(id).u32(1).u32(0);
        s.handle(EVENT_NEW, &w.0, None);
    }
    let (gone, lives, helped) = (0x511u64, 0x512u64, 0x513u64);
    for queue in [gone, lives, helped] {
        send(&mut s, QUEUE_NEW, &[queue]);
    }

    commit(&mut s, lives, 1, &[(C_WAIT, theirs, 1)]);
    commit(&mut s, gone, 999, &[]);
    let got = next(&rx, LONG);
    check(got == Some((999, 4, 0)), format!("a command buffer with nothing before it: {got:?}"))?;
    commit(&mut s, gone, 1000, &[(C_WAIT, never, 1), (C_SIGNAL, after, 1)]);
    for cb in 1..HELD {
        commit(&mut s, gone, 1000 + cb, &[(C_SIGNAL, after, 1 + cb)]);
    }
    let got = next(&rx, SHORT);
    check(got.is_none(), format!("ended before its queue was abandoned: {got:?}"))?;
    send(&mut s, QUEUE_ABANDON, &[gone]);
    let ended: Vec<_> = (0..HELD).map_while(|_| next(&rx, LONG)).collect();
    check(ended == (0..HELD).map(|cb| (1000 + cb, 5, 1)).collect::<Vec<_>>(), format!("{} of {HELD} ended, the last {:?}", ended.len(), ended.last()))?;
    let value = s.event(after)?.signaled_value();
    check(value == 0, format!("a dropped command buffer's signal landed: {value}"))?;
    let got = next(&rx, SHORT);
    check(got.is_none(), format!("the other queue's command buffer ended too: {got:?}"))?;
    send(&mut s, EVENT_SET, &[theirs, 1]);
    let got = next(&rx, LONG);
    check(got == Some((1, 4, 0)), format!("the other queue's command buffer: {got:?}"))?;
    // twice, a queue with nothing on it, one that is not there; and the queue still works
    for queue in [gone, helped, 0x5ff] {
        send(&mut s, QUEUE_ABANDON, &[queue]);
    }
    commit(&mut s, gone, 2000, &[(C_SIGNAL, after, 5000)]);
    let got = next(&rx, LONG);
    check(got == Some((2000, 4, 0)) && s.event(after)?.signaled_value() == 5000, format!("the queue afterwards: {got:?}"))?;

    // with a maximum below HELD the commits stop at it, until the helper signals the event on its own
    let event = s.event(theirs)?.clone();
    let (go, done) = std::sync::mpsc::channel::<()>();
    let helper = std::thread::spawn(move || done.recv_timeout(Duration::from_secs(5)).is_err().then(|| event.set_signaled_value(2)).is_some());
    commit(&mut s, helped, 3000, &[(C_WAIT, theirs, 2)]);
    for cb in 1..HELD {
        commit(&mut s, helped, 3000 + cb, &[]);
    }
    let _ = go.send(());
    check(!helper.join().unwrap_or(true), format!("{HELD} command buffers behind an event stop every other request"))?;
    send(&mut s, EVENT_SET, &[theirs, 2]);
    let ended: Vec<_> = (0..HELD).map_while(|_| next(&rx, LONG)).collect();
    check(ended == (0..HELD).map(|cb| (3000 + cb, 4, 0)).collect::<Vec<_>>(), format!("{} of {HELD} done after the signal", ended.len()))?;

    // the connection ends: what waits for an event nobody can signal any more ends too, and lets go of its memory, whether it
    // waits in the runtime or was put aside in the middle (hold.rs)
    const DISPATCH: u32 = 1 << 5;
    let (put_aside, icb) = (0x514u64, 0x521u64);
    send(&mut s, QUEUE_NEW, &[put_aside]);
    let mut w = Wr::default();
    w.u64(icb);
    for v in [DISPATCH, 1, 0, 0, 2, 0, 4, 0] {
        w.u32(v);
    }
    w.u64(0);
    let made = s.handle(ICB_NEW, &w.0, None).map(|r| Rd::new(&r).u32());
    check(made == Some(0), format!("the indirect command buffer: {made:?}"))?;
    let mut w = Wr::default();
    w.u64(icb);
    s.handle(ICB_GPU, &w.0, None);
    s.flow.wake = Some(Arc::new(|| ()));
    commit(&mut s, lives, 4000, &[(C_WAIT, never, 1)]);
    commit(&mut s, lives, 4001, &[]);
    let mut w = Wr::default();
    w.u64(put_aside).u64(5000).u32(2).u32(0);
    w.u32(C_WAIT).u32(16).u64(never).u64(1);
    w.u32(C_ICB_BLIT_RESET).u32(24).u64(icb).u64(0).u64(4);
    s.handle(CB_COMMIT, &w.0, None);
    check(s.holds(), "a command buffer that waits for an event before indirect commands was not put aside".into())?;
    let got = next(&rx, SHORT);
    check(got.is_none(), format!("ended before the connection did: {got:?}"))?;
    let flow = s.flow.clone();
    drop(s);
    let got = [next(&rx, LONG), next(&rx, LONG)];
    check(got == [Some((4000, 5, 1)), Some((4001, 5, 1))], format!("what the connection left waiting: {got:?}"))?;
    let end = std::time::Instant::now() + LONG;
    while flow.waits(put_aside, &[]) && std::time::Instant::now() < end {
        std::thread::sleep(Duration::from_millis(1));
    }
    check(!flow.waits(put_aside, &[]), "what the connection had put aside still waits in the runtime".into())?;
    println!("abandoned queue: ok ({HELD} command buffers dropped, {HELD} held and done, a connection's end leaves none waiting)");
    Ok(())
}
