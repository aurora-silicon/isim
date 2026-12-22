//! Occlusion queries: a render pass's `visibilityResultBuffer` (`C_VISIBILITY_BUFFER`, before the pass) and
//! `setVisibilityResultMode:offset:` (`C_RE_VISIBILITY`, among its commands).
//!
//! The runtime counts the samples and writes the counts into the buffer on the GPU as the pass ends; a mode no draw
//! followed writes 0. What it cannot count gets [`VISIBLE`] instead, written on the GPU after the pass, and a log line
//! that names the reason, never a silent guess. "Visible" is the safe side of a wrong answer: an app that culls by the
//! results draws too much, never too little. That is the case for:
//! - a command that ends the rendering while a query counts (a barrier after draws that wrote memory, a draw that needs
//!   a copy first): Vulkan's query ends inside the rendering it began in;
//! - a tile function while a query counts (native AGX, `visibility_stop`), with or without a threadgroup barrier: the
//!   driver runs one without as a draw, which a query must not count, and refuses it;
//! - a draw that writes `[[stencil]]` on a GPU without VK_EXT_shader_stencil_export, which takes several draws;
//! - an offset set again later in the same pass, where Metal adds the counts up;
//! - an offset the pass just before took, where the two may be one pass of the app (`Pass::goes_on`): Apple's client
//!   sends each encoder of an MTLParallelRenderCommandEncoder as a pass of its own, and each would write over the last;
//! - a pass of `MTLVisibilityResultTypeAccumulate`, where Metal adds to what the buffer holds.
use super::*;
use metal2vulkan_runtime::{DrawKind, Error, Gap, Refusal, VisibilityResultMode};

/// The count written where the samples were not counted.
pub(super) const VISIBLE: u64 = 0x10000;

/// The visibility results of the render pass being recorded.
#[derive(Default)]
pub(super) struct Results {
    /// `C_VISIBILITY_BUFFER`'s buffer and whether the pass accumulates, for the pass that comes next.
    next: Option<(Buffer, bool)>,
    /// What tells the coming pass, the one being recorded and the one before it apart.
    coming: Pass,
    pass: Pass,
    before: Option<Pass>,
    /// The pass's own.
    buffer: Option<(Buffer, bool)>,
    /// The offset whose samples a query counts now.
    counting: Option<u64>,
    /// The offsets this pass set.
    set: BTreeSet<u64>,
    /// The offsets that get [`VISIBLE`] after the pass.
    visible: BTreeSet<u64>,
}

/// A pass as the rule for parallel encoders sees it.
#[derive(Default)]
struct Pass {
    /// The visibility result buffer's id.
    buffer: u64,
    /// Each attachment's texture id, level, slice and depth plane.
    attachments: Vec<(u64, u32, u32, u32)>,
    /// An attachment is cleared: a pass that begins, never a parallel encoder's second.
    clears: bool,
    /// The offsets this pass set, and those of the passes it goes on from.
    taken: BTreeSet<u64>,
}

impl Pass {
    /// Whether this pass may be the next encoder of the parallel encoder that `before`, the pass just before it with
    /// no other encoder between, came from. No command says so. Two passes of the app that look the same answer
    /// "visible" where Metal has the second one's count: too much, never too little.
    fn goes_on(&self, before: &Pass) -> bool {
        !self.clears && self.buffer == before.buffer && self.attachments == before.attachments
    }
}

/// Why the runtime refuses a command that it takes when no query counts: one that would end the rendering the query
/// counts in, or a stencil output on a GPU without VK_EXT_shader_stencil_export (NVIDIA), drawn once per stencil bit.
/// None for any other refusal. A stencil output is refused under a stencil compare too, whatever counts: that refusal
/// comes again without the query and is the draw's own.
fn count_refused(e: &Error) -> Option<&'static str> {
    match e {
        Error::Unsupported(Gap::Draw { kind: DrawKind::VisibilityResultInterrupt }) => {
            Some("a command among its draws ends the rendering its query counts in: answers visible")
        }
        Error::Unsupported(Gap::Draw { kind: DrawKind::StencilOutput }) => {
            Some("a draw that writes [[stencil]] takes several draws on this GPU: answers visible")
        }
        _ => None,
    }
}

/// Says why a result is not a count, once for each reason in this mtlvk, however many queries it takes.
fn say(reason: &'static str, first: impl std::fmt::Display) {
    if first_time(reason) {
        eprintln!("mtlvk: visibility result at offset {first}: {reason} (logged once)");
    }
}

fn first_time(reason: &'static str) -> bool {
    static SEEN: Mutex<BTreeSet<&'static str>> = Mutex::new(BTreeSet::new());
    SEEN.lock().unwrap_or_else(std::sync::PoisonError::into_inner).insert(reason)
}

impl State {
    /// `C_VISIBILITY_BUFFER` {u64 buffer, u32 MTLVisibilityResultType, u32 pad}.
    pub(super) fn visibility_buffer(&self, c: &mut Rd) -> Res<()> {
        let (id, kind) = (c.u64(), c.u32());
        c.u32();
        if c.short {
            return Err("truncated visibility result buffer".into());
        }
        let accumulate = match kind {
            0 => false,
            1 => true,
            k => return Err(format!("visibility result type {k}")),
        };
        let mut v = self.visibility.borrow_mut();
        v.next = Some((self.buf(id)?.clone(), accumulate));
        v.coming = Pass { buffer: id, ..Pass::default() };
        Ok(())
    }

    /// An attachment of the pass that comes next, read by `pass`.
    pub(super) fn visibility_attachment(&self, at: (u64, u32, u32, u32), clears: bool) {
        let mut v = self.visibility.borrow_mut();
        if v.next.is_some() {
            v.coming.attachments.push(at);
            v.coming.clears |= clears;
        }
    }

    /// Another encoder ran since the last pass: the next one does not go on from it.
    pub(super) fn visibility_apart(&self) {
        self.visibility.borrow_mut().before = None;
    }

    /// The next pass's visibility result buffer, which `pass` gets (the pass before it ended: `visibility_end`).
    pub(super) fn visibility_begin(&self, pass: &mut RenderPassDescriptor) {
        let mut v = self.visibility.borrow_mut();
        v.buffer = v.next.take();
        v.pass = std::mem::take(&mut v.coming);
        let before = v.before.take();
        if let Some(b) = before.filter(|b| v.buffer.is_some() && v.pass.goes_on(b)) {
            v.pass.taken = b.taken;
        }
        v.set.clear();
        pass.visibility_result_buffer = v.buffer.as_ref().map(|(b, _)| b.clone());
    }

    /// `C_RE_VISIBILITY` {u64 offset, u32 MTLVisibilityResultMode, u32 pad}.
    pub(super) fn visibility_mode(&self, enc: &mut RenderCommandEncoder, c: &mut Rd) -> Res<()> {
        let (offset, mode) = (c.u64(), c.u32());
        c.u32();
        if c.short {
            return Err("truncated visibility result mode".into());
        }
        let mode = match mode {
            0 => VisibilityResultMode::Disabled,
            1 => VisibilityResultMode::Boolean,
            2 => VisibilityResultMode::Counting,
            m => return Err(format!("visibility result mode {m}")),
        };
        let off = |enc: &mut RenderCommandEncoder| {
            enc.set_visibility_result_mode(VisibilityResultMode::Disabled, 0).map_err(|e| format!("visibility result mode: {e}"))
        };
        let mut v = self.visibility.borrow_mut();
        if mode == VisibilityResultMode::Disabled {
            v.counting = None;
            return off(enc);
        }
        // the same offset again, nothing between: it counts on
        if v.counting == Some(offset) {
            return Ok(());
        }
        v.counting = None;
        let Some((buffer, accumulate)) = v.buffer.clone() else {
            say("the pass has no visibility result buffer: not written", offset);
            return off(enc);
        };
        // Metal's own validation refuses these; the runtime does as well, but an Accumulate pass never asks it
        if offset % 8 != 0 || offset.checked_add(8).is_none_or(|end| end > buffer.length()) {
            say("not a multiple of 8 inside the buffer: not written", offset);
            return off(enc);
        }
        if accumulate {
            say("MTLVisibilityResultTypeAccumulate is not counted: answers visible", offset);
            v.visible.insert(offset);
            return off(enc);
        }
        if v.pass.taken.contains(&offset) {
            if v.visible.insert(offset) {
                say("the pass just before, perhaps another encoder of one parallel encoder, set it too: answers visible", offset);
            }
            return off(enc);
        }
        v.set.insert(offset);
        match enc.set_visibility_result_mode(mode, offset) {
            Ok(()) => {
                v.counting = Some(offset);
                Ok(())
            }
            Err(Error::Refused(Refusal::VisibilityResultOffsetTaken { .. })) => {
                if v.visible.insert(offset) {
                    say("set again in the same pass, whose counts are not added up: answers visible", offset);
                }
                off(enc)
            }
            Err(Error::Refused(why @ Refusal::ArgumentPlace { .. })) => {
                say("the runtime does not count there: answers visible", format_args!("{offset} ({why:?})"));
                v.visible.insert(offset);
                off(enc)
            }
            Err(e) => Err(format!("visibility result mode: {e}")),
        }
    }

    /// Runs `draw`, a draw or another call of the render encoder that may end the rendering. Where the runtime refuses
    /// it only because a query counts, the query's offset answers "visible" and `draw` runs again without it (the
    /// refusal leaves the encoder as it was).
    #[inline(always)]
    pub(super) fn counted(
        &self,
        enc: &mut RenderCommandEncoder,
        mut draw: impl FnMut(&mut RenderCommandEncoder) -> Result<(), Error>,
    ) -> Result<(), Error> {
        match draw(enc) {
            Ok(()) => Ok(()),
            Err(e) => self.uncounted(enc, e, &mut draw),
        }
    }

    /// [`Self::counted`] after REFUSED. On its own, so that a draw that is done costs one test.
    #[cold]
    #[inline(never)]
    fn uncounted(
        &self,
        enc: &mut RenderCommandEncoder,
        refused: Error,
        draw: &mut dyn FnMut(&mut RenderCommandEncoder) -> Result<(), Error>,
    ) -> Result<(), Error> {
        match count_refused(&refused) {
            Some(why) if self.visibility_stop(enc, why)? => draw(enc),
            _ => Err(refused),
        }
    }

    /// Ends the query that counts now, if any (true): its offset answers "visible".
    pub(super) fn visibility_stop(&self, enc: &mut RenderCommandEncoder, why: &'static str) -> Result<bool, Error> {
        let mut v = self.visibility.borrow_mut();
        let Some(offset) = v.counting.take() else {
            return Ok(false);
        };
        say(why, offset);
        v.visible.insert(offset);
        enc.set_visibility_result_mode(VisibilityResultMode::Disabled, 0)?;
        Ok(true)
    }

    /// After the pass's encoder ended: [`VISIBLE`] into the offsets that were not counted, over what the pass wrote.
    pub(super) fn visibility_end(&self, cb: &CommandBuffer) -> Res<()> {
        let (buffer, visible) = {
            let mut v = self.visibility.borrow_mut();
            v.counting = None;
            if v.buffer.is_some() {
                let mut pass = std::mem::take(&mut v.pass);
                pass.taken.append(&mut v.set);
                v.before = Some(pass);
            }
            (v.buffer.take(), std::mem::take(&mut v.visible))
        };
        let (Some((buffer, _)), false) = (buffer, visible.is_empty()) else {
            return Ok(());
        };
        if self.visible.borrow().is_none() {
            let b = own_buffer(&self.device, 8)?;
            let at = b.contents().ok_or("visibility: a buffer without contents")?;
            // SAFETY: 8 bytes of a new buffer no command names yet.
            unsafe { std::ptr::copy_nonoverlapping(VISIBLE.to_le_bytes().as_ptr(), at.as_ptr(), 8) };
            *self.visible.borrow_mut() = Some(b);
        }
        let one = self.visible.borrow();
        let one = one.as_ref().expect("made above");
        let mut be = cb.blit_command_encoder().map_err(err("blit encoder"))?;
        for offset in visible {
            be.copy_from_buffer_to_buffer(one, 0, &buffer, offset, 8).map_err(err("visibility result"))?;
        }
        be.end_encoding();
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn only_what_a_query_refuses_is_drawn_again_without_it() {
        let gap = |kind| Error::Unsupported(Gap::Draw { kind });
        assert!(count_refused(&gap(DrawKind::VisibilityResultInterrupt)).is_some());
        assert!(count_refused(&gap(DrawKind::StencilOutput)).is_some());
        assert!(count_refused(&gap(DrawKind::SamplePositions)).is_none());
        assert!(count_refused(&Error::NoDirectDriverLoading).is_none());
    }

    #[test]
    fn a_pass_goes_on_from_the_same_buffer_and_attachments_unless_it_clears() {
        let pass = |buffer, texture, slice, clears| Pass { buffer, attachments: vec![(texture, 0, slice, 0)], clears, ..Pass::default() };
        let first = pass(1, 2, 0, true);
        assert!(pass(1, 2, 0, false).goes_on(&first));
        assert!(!pass(1, 2, 0, true).goes_on(&first));
        assert!(!pass(9, 2, 0, false).goes_on(&first));
        assert!(!pass(1, 9, 0, false).goes_on(&first));
        assert!(!pass(1, 2, 1, false).goes_on(&first));
    }

    #[test]
    fn a_reason_is_said_once() {
        assert!(first_time("test: one"));
        assert!(!first_time("test: one"));
        assert!(first_time("test: another"));
    }
}
