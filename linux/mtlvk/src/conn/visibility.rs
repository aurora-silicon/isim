//! Occlusion queries: a render pass's `visibilityResultBuffer` (`C_VISIBILITY_BUFFER`, before the pass) and
//! `setVisibilityResultMode:offset:` (`C_RE_VISIBILITY`, among its commands).
//!
//! The runtime counts the samples and writes the counts into the buffer on the GPU as the pass ends; a mode no draw
//! followed writes 0. What ends the rendering between a mode's draws (a barrier, a tile function, a copy a draw needs
//! first) costs a query more, whose count it adds, and so do an offset set again in the pass and a pass of
//! `MTLVisibilityResultTypeAccumulate`, which adds to what the buffer holds.
//!
//! Apple's client sends each encoder of an MTLParallelRenderCommandEncoder as a pass of its own. `C_VISIBILITY_BUFFER`
//! says which pass goes on from the ones before it (simshim_carry.m marks a parallel encoder's second encoder and the
//! later ones), and a result there adds to what they left at its offset.
//!
//! A mode Metal's own validation stops (no buffer, a place outside it or off its 8 bytes) is written nowhere, with a
//! log line.
use super::*;
use metal2vulkan_runtime::{VisibilityResultMode, VisibilityResultType};

/// The visibility results of the render pass being recorded.
#[derive(Default)]
pub(super) struct Results {
    /// `C_VISIBILITY_BUFFER`'s, for the pass that comes next.
    next: Option<(Buffer, VisibilityResultType)>,
    /// The bytes of the pass's own buffer.
    length: Option<u64>,
    /// The offsets the pass's modes took, and those of the passes it goes on from.
    taken: BTreeSet<u64>,
}

impl Results {
    /// A pass begins whose buffer has `length` bytes, or that has none.
    fn begin(&mut self, length: Option<u64>) {
        self.length = length;
    }

    /// A mode at `offset`: whether its result has a place in the pass's buffer, or why not.
    fn take(&mut self, offset: u64) -> Result<(), &'static str> {
        let length = self.length.ok_or("the pass has no visibility result buffer: not written")?;
        if offset % 8 != 0 || offset.checked_add(8).is_none_or(|end| end > length) {
            return Err("not a multiple of 8 inside the buffer: not written");
        }
        self.taken.insert(offset);
        Ok(())
    }
}

/// Says why a result is not written, once for each reason in this mtlvk, however many queries it takes.
fn say(reason: &'static str, first: u64) {
    if first_time(reason) {
        eprintln!("mtlvk: visibility result at offset {first}: {reason} (logged once)");
    }
}

fn first_time(reason: &'static str) -> bool {
    static SEEN: Mutex<BTreeSet<&'static str>> = Mutex::new(BTreeSet::new());
    SEEN.lock().unwrap_or_else(std::sync::PoisonError::into_inner).insert(reason)
}

impl State {
    /// `C_VISIBILITY_BUFFER` {u64 buffer, u32 MTLVisibilityResultType, u32 1 where the pass goes on from the passes
    /// before it back to the last with 0 (another encoder of their parallel encoder)}.
    pub(super) fn visibility_buffer(&self, c: &mut Rd) -> Res<()> {
        let (id, kind, goes_on) = (c.u64(), c.u32(), c.u32());
        if c.short {
            return Err("truncated visibility result buffer".into());
        }
        let kind = match kind {
            0 => VisibilityResultType::Reset,
            1 => VisibilityResultType::Accumulate,
            k => return Err(format!("visibility result type {k}")),
        };
        let mut v = self.visibility.borrow_mut();
        if goes_on == 0 {
            v.taken.clear();
        }
        v.next = Some((self.buf(id)?.clone(), kind));
        Ok(())
    }

    /// The next pass's visibility results, which `pass` gets.
    pub(super) fn visibility_begin(&self, pass: &mut RenderPassDescriptor) {
        let mut v = self.visibility.borrow_mut();
        let next = v.next.take();
        v.begin(next.as_ref().map(|(b, _)| b.length()));
        if let Some((buffer, kind)) = next {
            pass.visibility_result_buffer = Some(buffer);
            pass.visibility_result_type = kind;
            pass.visibility_offsets_taken = v.taken.iter().copied().collect();
        }
    }

    /// `C_RE_VISIBILITY` {u64 offset, u32 MTLVisibilityResultMode, u32 pad}.
    pub(super) fn visibility_mode(&self, enc: &mut RenderCommandEncoder, c: &mut Rd) -> Res<()> {
        let (offset, mode) = (c.u64(), c.u32());
        c.u32();
        if c.short {
            return Err("truncated visibility result mode".into());
        }
        let mut mode = match mode {
            0 => VisibilityResultMode::Disabled,
            1 => VisibilityResultMode::Boolean,
            2 => VisibilityResultMode::Counting,
            m => return Err(format!("visibility result mode {m}")),
        };
        if mode != VisibilityResultMode::Disabled {
            if let Err(why) = self.visibility.borrow_mut().take(offset) {
                say(why, offset);
                mode = VisibilityResultMode::Disabled;
            }
        }
        enc.set_visibility_result_mode(mode, offset).map_err(|e| format!("visibility result mode: {e}"))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_mode_takes_its_offset_where_the_buffer_has_its_eight_bytes() {
        let mut r = Results::default();
        assert!(r.take(0).is_err(), "no buffer");
        r.begin(Some(20));
        assert_eq!((r.take(0), r.take(8)), (Ok(()), Ok(())));
        assert!(r.take(16).is_err(), "4 bytes past the end");
        assert!(r.take(4).is_err(), "not a multiple of 8");
        assert!(r.take(u64::MAX - 7).is_err(), "the end wraps");
        assert_eq!(r.taken.iter().copied().collect::<Vec<_>>(), [0, 8]);
        r.begin(None);
        assert!(r.take(0).is_err(), "a later pass without one");
    }

    #[test]
    fn a_reason_is_said_once() {
        assert!(first_time("test: one"));
        assert!(!first_time("test: one"));
        assert!(first_time("test: another"));
    }
}
