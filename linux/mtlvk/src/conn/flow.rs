//! The committed command buffers that signal events or wait for them, and which of them are done with no more help from any
//! program (hold.rs says what for). host/metalhostd/vkmtl_runs.h works out the same for the Locks of surfaces.
//!
//! In a command buffer's way, besides the GPU's work, are the events it waits for and what was committed before it to its
//! queue. An event gets its value from a program or from a command buffer, and from one that is done without help it is as
//! good as there, however long the GPU takes.

use std::collections::{HashMap, HashSet};
use std::sync::{Arc, Condvar, Mutex, MutexGuard, PoisonError};

/// An event as `Flow` needs it.
pub trait Value {
    fn now(&self) -> u64;
}

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum Does {
    Signal,
    Wait,
}

/// A command buffer's signal of an event, or its wait for one.
pub struct Point<E> {
    pub id: u64,
    pub event: E,
    pub value: u64,
    pub does: Does,
}

/// Committed work that is not done: its points, in its order.
struct Work<E> {
    token: u64,
    queue: u64,
    points: Vec<Point<E>>,
}

struct Known<E> {
    /// in the order of the commits
    work: Vec<Work<E>>,
    last: u64,
    /// tokens of parts the loop is to be woken for
    held: HashSet<u64>,
}

pub type Wake = Arc<dyn Fn() + Send + Sync>;

struct Shared<E> {
    known: Mutex<Known<E>>,
    /// some work is done
    changed: Condvar,
}

pub struct Flow<E> {
    shared: Arc<Shared<E>>,
    /// Has the loop call `State::go_on`. None: nobody would, so nothing is held (a selftest without a loop).
    pub wake: Option<Wake>,
}

impl<E> Clone for Flow<E> {
    fn clone(&self) -> Self {
        Flow { shared: self.shared.clone(), wake: self.wake.clone() }
    }
}

impl<E> Default for Flow<E> {
    fn default() -> Self {
        let known = Known { work: Vec::new(), last: 0, held: HashSet::new() };
        Flow { shared: Arc::new(Shared { known: Mutex::new(known), changed: Condvar::new() }), wake: None }
    }
}

/// Whether `token`'s work is done with no more help from a program: each queue's work goes as far as it gets, again and
/// again until none gets further. A signal of work that gets there is as good as there. A wait with a limit counts as any
/// other: until the limit is over it stands, and that may be minutes.
fn runs<E: Value>(work: &[Work<E>], token: u64) -> bool {
    let mut value: HashMap<u64, u64> = HashMap::new();
    let mut at = vec![0; work.len()];
    loop {
        let (mut further, mut done) = (false, false);
        let mut stuck = HashSet::new();
        for (w, at) in work.iter().zip(&mut at) {
            while let (false, Some(p)) = (stuck.contains(&w.queue), w.points.get(*at)) {
                let v = value.entry(p.id).or_insert_with(|| p.event.now());
                match p.does {
                    Does::Signal => *v = p.value.max(*v),
                    Does::Wait if *v >= p.value => {}
                    Does::Wait => {
                        stuck.insert(w.queue);
                        break;
                    }
                }
                *at += 1;
                further = true;
            }
            done |= w.token == token && !stuck.contains(&w.queue);
        }
        if !further {
            return done;
        }
    }
}

impl<E: Value> Flow<E> {
    fn known(&self) -> MutexGuard<'_, Known<E>> {
        self.shared.known.lock().unwrap_or_else(PoisonError::into_inner)
    }

    /// Whether an event may be in the way of work with these points, committed to `queue` now.
    pub fn waits(&self, queue: u64, points: &[Point<E>]) -> bool {
        let wait = |points: &[Point<E>]| points.iter().any(|p| p.does == Does::Wait);
        wait(points) || self.known().work.iter().any(|w| w.queue == queue && wait(&w.points))
    }

    /// The last work begun.
    pub fn last(&self) -> u64 {
        self.known().last
    }

    /// Whether what was committed to `queue` up to the work `last` waits for a program: some of it does.
    pub fn stands(&self, queue: u64, last: u64) -> bool {
        let known = self.known();
        known.work.iter().any(|w| w.queue == queue && w.token <= last && !runs(&known.work, w.token))
    }

    /// Before work is committed. The answer goes to `done` when it has ended.
    pub fn begin(&self, queue: u64, points: Vec<Point<E>>) -> u64 {
        let mut known = self.known();
        known.last += 1;
        let token = known.last;
        known.work.push(Work { token, queue, points });
        token
    }

    /// From the completed handler: of what had signalled by then the events know, and the rest never comes.
    pub fn done(&self, token: u64) {
        let mut known = self.known();
        let work = known.work.iter().position(|w| w.token == token).map(|i| known.work.remove(i));
        let held = known.held.remove(&token);
        drop(known);
        drop(work);  // its events: not while others wait for the lock
        self.shared.changed.notify_all();
        if let (true, Some(wake)) = (held, &self.wake) {
            wake();
        }
    }

    pub fn is_done(&self, token: u64) -> bool {
        !self.known().work.iter().any(|w| w.token == token)
    }

    /// Waits until the work has ended, as long as only the GPU is in its way. false: a program has to help first, and
    /// `wake` is called once it has ended. Asked again whenever work ends: a signal that was on its way may have failed.
    pub fn wait(&self, token: u64) -> bool {
        let mut known = self.known();
        while known.work.iter().any(|w| w.token == token) {
            if self.wake.is_some() && !runs(&known.work, token) {
                known.held.insert(token);
                return false;
            }
            known = self.shared.changed.wait(known).unwrap_or_else(PoisonError::into_inner);
        }
        true
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::atomic::{AtomicU64, Ordering};
    use std::time::Duration;

    type Event = Arc<AtomicU64>;
    impl Value for Event {
        fn now(&self) -> u64 {
            self.load(Ordering::SeqCst)
        }
    }
    fn events() -> [Event; 3] {
        Default::default()
    }
    fn signal(events: &[Event], id: usize, value: u64) -> Point<Event> {
        Point { id: id as u64, event: events[id].clone(), value, does: Does::Signal }
    }
    fn wait(events: &[Event], id: usize, value: u64) -> Point<Event> {
        Point { does: Does::Wait, ..signal(events, id, value) }
    }
    fn flow() -> (Flow<Event>, Arc<AtomicU64>) {
        let woken = Arc::new(AtomicU64::new(0));
        let w = woken.clone();
        (Flow { wake: Some(Arc::new(move || {
            w.fetch_add(1, Ordering::SeqCst);
        })), ..Flow::default() }, woken)
    }
    impl Flow<Event> {
        fn runs(&self, token: u64) -> bool {
            runs(&self.known().work, token)
        }
    }

    #[test]
    fn a_program_signals() {
        let (f, woken) = flow();
        let e = events();
        assert!(!f.waits(1, &[signal(&e, 0, 1)]) && f.waits(1, &[wait(&e, 0, 1)]));
        let a = f.begin(1, vec![wait(&e, 0, 1)]);
        assert!(f.waits(1, &[]) && !f.waits(2, &[]), "what is behind it on its queue waits too");
        assert!(f.stands(1, f.last()) && !f.stands(1, a - 1) && !f.stands(2, f.last()));
        let (behind, other) = (f.begin(1, vec![]), f.begin(2, vec![]));
        assert_eq!((f.runs(a), f.runs(behind), f.runs(other)), (false, false, true));
        assert!(!f.wait(a) && !f.wait(behind));
        e[0].store(1, Ordering::SeqCst);
        assert!(f.runs(a) && f.runs(behind) && !f.stands(1, behind));
        f.done(a);
        assert_eq!(woken.load(Ordering::SeqCst), 1);
        f.done(other);
        assert_eq!(woken.load(Ordering::SeqCst), 1, "nobody holds that one");
        f.done(behind);
        assert!(woken.load(Ordering::SeqCst) == 2 && f.is_done(behind) && f.wait(behind));
    }

    /// Two queues that hand over to each other in the middle of a command buffer run; a circle does not.
    #[test]
    fn the_gpu_signals() {
        let (f, _) = flow();
        let e = events();
        let a = f.begin(1, vec![signal(&e, 0, 1), wait(&e, 1, 1)]);
        assert!(!f.runs(a));
        let b = f.begin(2, vec![wait(&e, 0, 1), signal(&e, 1, 1)]);
        assert!(f.runs(a) && f.runs(b));
        let c = f.begin(1, vec![wait(&e, 1, 2), signal(&e, 0, 2)]);
        let d = f.begin(2, vec![wait(&e, 0, 2), signal(&e, 1, 2)]);
        assert!(f.runs(a) && f.runs(b) && !f.runs(c) && !f.runs(d));
        let (g, _) = flow();
        let a = g.begin(1, vec![wait(&e, 2, 1)]);
        let b = g.begin(1, vec![signal(&e, 2, 1)]);
        assert!(!g.runs(a) && !g.runs(b), "on one queue the signal is behind the wait");
    }

    /// While the loop waits for the GPU, the work that would have signalled ends without it.
    #[test]
    fn a_signal_that_fails() {
        let (f, woken) = flow();
        let e = events();
        let signals = f.begin(1, vec![signal(&e, 0, 1)]);
        let waits = f.begin(2, vec![wait(&e, 0, 1)]);
        assert!(f.runs(waits));
        let other = f.clone();
        let t = std::thread::spawn(move || {
            std::thread::sleep(Duration::from_millis(50));
            other.done(signals);
        });
        assert!(!f.wait(waits), "nothing signals any more");
        t.join().unwrap();
        assert_eq!(woken.load(Ordering::SeqCst), 0);
        f.done(waits);
        assert_eq!(woken.load(Ordering::SeqCst), 1);
    }

    /// Its end may come before anybody asks.
    #[test]
    fn done_is_never_missed() {
        for round in 0..2000u64 {
            let (f, woken) = flow();
            let e = events();
            let a = f.begin(1, vec![wait(&e, 0, 1)]);
            let other = f.clone();
            let t = std::thread::spawn(move || {
                (0..round % 50 * 20).for_each(|_| std::hint::spin_loop());
                other.done(a);
            });
            let ended = f.wait(a);
            t.join().unwrap();
            assert_eq!(woken.load(Ordering::SeqCst), u64::from(!ended), "woken exactly if it was held");
        }
    }

    /// Random work against a GPU that runs it: what is said to be done without help comes to its end with nobody doing
    /// anything more, and what is said not to be does not.
    #[test]
    fn any_order() {
        let mut seed = 5u64;
        let mut below = |n: u64| {
            seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            (seed >> 33) % n
        };
        let (mut ran, mut held) = (0, 0);
        for _ in 0..20000 {
            let (f, e, mut next) = (Flow::<Event>::default(), events(), [1u64; 3]);
            let work: Vec<(u64, u64)> = (0..10)
                .map(|_| {
                    let queue = below(3);
                    let points = (0..below(4)).map(|_| {
                        let id = below(3) as usize;
                        if below(2) == 0 {
                            next[id] += 1;
                            signal(&e, id, next[id] - 1)
                        } else {
                            wait(&e, id, 1 + below(next[id] + 1))
                        }
                    });
                    (f.begin(queue, points.collect()), queue)
                })
                .collect();
            if below(4) == 0 {
                e[below(3) as usize].store(2, Ordering::SeqCst);
            }
            let said: Vec<bool> = work.iter().map(|w| f.runs(w.0)).collect();
            // each queue's oldest that is not done goes on by one point, or ends
            let mut known = f.known();
            let mut done = HashSet::new();
            loop {
                let before = (done.len(), known.work.iter().map(|w| w.points.len()).sum::<usize>());
                for queue in 0..3 {
                    let Some(w) = known.work.iter_mut().find(|w| w.queue == queue && !done.contains(&w.token)) else { continue };
                    let Some(p) = w.points.first() else {
                        done.insert(w.token);
                        continue;
                    };
                    match p.does {
                        Does::Signal => {
                            p.event.fetch_max(p.value, Ordering::SeqCst);
                        }
                        Does::Wait if p.event.now() >= p.value => {}
                        Does::Wait => continue,
                    }
                    w.points.remove(0);
                }
                if before == (done.len(), known.work.iter().map(|w| w.points.len()).sum()) {
                    break;
                }
            }
            for (w, said) in work.iter().zip(said) {
                assert_eq!(said, done.contains(&w.0));
                if said { ran += 1 } else { held += 1 }
            }
        }
        assert!(ran > 20000 && held > 20000, "{ran} ran, {held} held");
    }

    /// Without a loop to wake, work is waited for whatever it waits for.
    #[test]
    fn nobody_to_wake() {
        let f = Flow::<Event>::default();
        let e = events();
        let a = f.begin(1, vec![wait(&e, 0, 1)]);
        let other = f.clone();
        let t = std::thread::spawn(move || {
            std::thread::sleep(Duration::from_millis(30));
            other.done(a);
        });
        assert!(f.wait(a));
        t.join().unwrap();
    }
}
