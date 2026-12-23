//! Command buffers put aside in the middle of their recording, so that one app's never keeps this loop from another's.
//!
//! A GPU-encoded indirect command buffer and a sparse mapping (icbgpu.rs, sparse.rs) need the work before them done: the
//! command buffer so far is committed as a part of its own and waited for, and the rest recorded after that. Where that part,
//! or one before it on its queue, waits for an event, the signal may be a request still to be read: by this loop, which
//! serves every app of a phone. Waiting here would then stop all of them for good.
//!
//! So `Flow` knows the committed command buffers that signal events or wait for them, and tells which are done with no more
//! help from any program (flow.rs). A part that is gets waited for here, as only the GPU is in its way: what other queues
//! commit after it stays behind it, and an app's surface is drawn before the compositor's command buffer reads it. Any other
//! part is left alone: its command buffer is `Held`, with what its queue commits meanwhile behind it, and the loop reads
//! on. It is woken when the part ends, however it does: done, given up at a wait's limit, or dropped with its app
//! (QUEUE_ABANDON).

use super::{failed, flow, mono_ns, IdSet, Recording, State};
use crate::hang;
use crate::proto::Rd;
use metal2vulkan_runtime::{CommandBuffer, CommandBufferError, CommandBufferStatus, SharedEvent};
use std::collections::{BTreeSet, VecDeque};

pub type Flow = flow::Flow<SharedEvent>;
pub type Point = flow::Point<SharedEvent>;

impl flow::Value for SharedEvent {
    fn now(&self) -> u64 {
        self.signaled_value()
    }
}

/// The part of a command buffer that was committed on its own.
pub struct Part {
    pub work: CommandBuffer,
    pub token: u64,
}

/// What the commands so far left in `State` for the end of their command buffer: other command buffers are recorded before it.
struct Left {
    touched: IdSet,
    read_proxies: IdSet,
    written: BTreeSet<u64>,
    visibility: super::visibility::Results,
}

pub(super) struct Held {
    queue: u64,
    id: u64,
    received: u64,
    part: Part,
    /// its entry in the log of late command buffers
    late: u64,
    recording: Recording,
    /// its commands from the one on that needed the part
    rest: Vec<u8>,
    left: Left,
    /// what its queue committed meanwhile
    behind: VecDeque<Behind>,
    dropped: bool,
}

struct Behind {
    id: u64,
    commands: Vec<u8>,
    /// its app is gone (QUEUE_ABANDON): nothing more of it runs
    dropped: bool,
}

impl State {
    /// CB_COMMIT: `commands` as they came, from their count on.
    pub(super) fn commit(&mut self, queue: u64, id: u64, commands: &[u8]) {
        if let Some(h) = self.held.iter_mut().find(|h| h.queue == queue) {
            h.behind.push_back(Behind { id, commands: commands.to_vec(), dropped: false });
            return;
        }
        let received = mono_ns();
        (self.at_command, self.failed_code, self.given_up) = (failed::NO_COMMAND, failed::INTERNAL, false);
        if let Err(e) = self.cb_commit(queue, id, received, &mut Rd::new(commands)) {
            self.refused(id, received, &e);
        }
    }

    pub(super) fn hold(&mut self, queue: u64, id: u64, received: u64, part: Part, recording: Recording, rest: &[u8]) {
        if self.log {
            eprintln!("mtlvk: command buffer {id:#x} waits for an event in the middle of its recording");
        }
        let left = Left {
            touched: self.touched.take(),
            read_proxies: self.read_proxies.take(),
            written: self.written.take(),
            visibility: self.visibility.take(),
        };
        let rest = rest.to_vec();
        let late = hang::committed(self.conn, id, recording.sum.clone());
        self.held.push(Held { queue, id, received, part, late, recording, rest, left, behind: VecDeque::new(), dropped: false });
    }

    /// The connection ends. What waits for an event would wait for good, as nobody is left to signal it, and keep its
    /// memory: the device lives on, for every phone's other connections. Nobody hears how the held ones end either.
    pub(super) fn abandon_all(&mut self) {
        for o in self.objs.values() {
            if let super::Obj::Queue(q) = o {
                q.abandon();
            }
        }
        for h in self.held.drain(..) {
            // (the client may have let go of its queue)
            h.recording.q.abandon();
            hang::done(h.late, false, Some(CommandBufferError::NotRun));
        }
    }

    pub fn holds(&self) -> bool {
        !self.held.is_empty()
    }

    /// QUEUE_ABANDON: the parts of the queue end now, and with them what is held for them (`go_on`).
    pub(super) fn drop_held(&mut self, queue: u64) {
        for h in self.held.iter_mut().filter(|h| h.queue == queue) {
            h.dropped = true;
            h.behind.iter_mut().for_each(|b| b.dropped = true);
        }
    }

    /// Goes on with the command buffers whose part has ended, and with those behind them, in their queue's order.
    pub fn go_on(&mut self) {
        while let Some(i) = self.held.iter().position(|h| self.flow.is_done(h.part.token)) {
            let Held { queue, id, received, part, late, recording, rest, left, mut behind, dropped } = self.held.remove(i);
            (self.at_command, self.failed_code, self.given_up) = (failed::NO_COMMAND, failed::INTERNAL, dropped);
            self.touched.replace(left.touched);
            self.read_proxies.replace(left.read_proxies);
            self.written.replace(left.written);
            self.visibility.replace(left.visibility);
            let done = matches!(part.work.status(), CommandBufferStatus::Completed) && !dropped;
            hang::done(late, done, if dropped { Some(CommandBufferError::NotRun) } else { part.work.error() });
            let r = if dropped { Err(DROPPED.into()) } else { self.part_ended(&part.work, recording.invalid_at) };
            if let Err(e) = r.and_then(|()| self.record(queue, id, received, &mut Rd::new(&rest), recording)) {
                self.refused(id, received, &e);
            }
            while let Some(Behind { id, commands, dropped }) = behind.pop_front() {
                if dropped {
                    (self.at_command, self.failed_code, self.given_up) = (failed::NO_COMMAND, failed::INTERNAL, true);
                    self.refused(id, mono_ns(), DROPPED);
                    continue;
                }
                self.commit(queue, id, &commands);
                // held again: the others stay behind that one
                if let Some(h) = self.held.iter_mut().find(|h| h.queue == queue) {
                    h.behind.append(&mut behind);
                }
            }
        }
    }
}

const DROPPED: &str = "it was ended before all of it ran";
