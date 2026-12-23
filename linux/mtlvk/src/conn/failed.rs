//! What a command buffer's end says to metalhostd (EV_CB_DONE, vkmtl_proto.h): for one that failed, the
//! `MTLCommandBufferError` a device gives, the command that failed where one did, and why, in words. metalhostd finds
//! the encoder by the command, and the app reads all of it in the command buffer's error.

use crate::proto::Wr;
use metal2vulkan_runtime::CommandBufferError;

/// `MTLCommandBufferError`
pub const INTERNAL: u32 = 1;
pub const TIMEOUT: u32 = 2;
pub const OUT_OF_MEMORY: u32 = 8;
pub const INVALID_RESOURCE: u32 = 9;

/// No command of the command buffer is known to have failed.
pub const NO_COMMAND: u32 = u32::MAX;

/// The error's code and what it means, where the runtime ended a committed command buffer. It does not say in which
/// command.
pub fn reason(error: Option<CommandBufferError>) -> (u32, &'static str) {
    match error {
        Some(CommandBufferError::WaitTimeout) => (TIMEOUT, "a wait for an event was not met within its limit; nothing after the wait ran"),
        Some(CommandBufferError::OutOfMemory) => (OUT_OF_MEMORY, "there was not enough memory to submit it; it did not run"),
        Some(CommandBufferError::InvalidResource) => (
            INVALID_RESOURCE,
            "it uses a memoryless texture where Metal does not allow one (in a blit, as a function's texture or as a resolve texture)",
        ),
        Some(CommandBufferError::NotRun) => (INTERNAL, "it was ended before all of it ran"),
        Some(CommandBufferError::DeviceLost { in_flight: true }) => (INTERNAL, "the GPU was lost while it ran"),
        Some(CommandBufferError::DeviceLost { in_flight: false }) => (INTERNAL, "the GPU was lost before it ran"),
        _ => (INTERNAL, "it failed on the GPU"),
    }
}

/// The code, the command and the reason of committed work that failed. `invalid_at`: the first command that used a resource
/// where Metal allows none, which is at fault only where that is what the work ended with.
pub fn on_gpu(error: Option<CommandBufferError>, invalid_at: Option<u32>) -> (u32, u32, &'static str) {
    let (code, why) = reason(error);
    (code, invalid_at.filter(|_| code == INVALID_RESOURCE).unwrap_or(NO_COMMAND), why)
}

/// EV_CB_DONE of command buffer `cb` with its GPU times in seconds; `failed`: the code, the command and the reason.
///
/// The old `error` field stays Internal or Timeout: Apple's code in an older metalhostd aborts on other codes.
pub fn event(cb: u64, start: f64, end: f64, failed: Option<(u32, u32, &str)>) -> Vec<u8> {
    let mut w = Wr::default();
    w.u64(cb);
    match failed {
        None => w.u32(4).u32(0).f64(start).f64(end),
        Some((code, command, why)) => {
            let old = if code == TIMEOUT { TIMEOUT } else { INTERNAL };
            w.u32(5).u32(old).f64(start).f64(end).u32(code).u32(command).u32(why.len() as u32).u32(0).bytes(why.as_bytes())
        }
    };
    w.0
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The bytes metalhostd reads (vkmtl.m vk_reader): the first 32 as ever, then code, command, length, 0 and the text.
    #[test]
    fn a_failure_goes_after_the_fields_there_were() {
        let ok = event(7, 1.5, 2.5, None);
        assert_eq!(ok.len(), 32);
        assert_eq!((&ok[..8], &ok[8..12], &ok[12..16]), (&7u64.to_le_bytes()[..], &4u32.to_le_bytes()[..], &0u32.to_le_bytes()[..]));
        assert_eq!((&ok[16..24], &ok[24..32]), (&1.5f64.to_le_bytes()[..], &2.5f64.to_le_bytes()[..]));

        let bad = event(7, 1.5, 2.5, Some((INVALID_RESOURCE, 12, "why é")));
        assert_eq!(&bad[8..16], &[5, 0, 0, 0, 1, 0, 0, 0]);
        assert_eq!(bad[16..32], ok[16..32]);
        assert_eq!(&bad[32..48], &[9, 0, 0, 0, 12, 0, 0, 0, 6, 0, 0, 0, 0, 0, 0, 0]);
        assert_eq!(&bad[48..], "why é".as_bytes());
        let timeout = event(7, 0.0, 0.0, Some((TIMEOUT, NO_COMMAND, "")));
        assert_eq!((timeout[12], &timeout[36..40], timeout.len()), (2, &[0xff; 4][..], 48));
    }

    /// The codes are `MTLCommandBufferError`'s: InvalidResource for a memoryless texture is what an Apple M3 Max gives
    /// (the conformance crate's command-buffer-error-work), the others are what Apple's documentation says they mean.
    #[test]
    fn each_runtime_error_has_metals_code() {
        for (error, code) in [
            (CommandBufferError::WaitTimeout, 2),
            (CommandBufferError::OutOfMemory, 8),
            (CommandBufferError::InvalidResource, 9),
            (CommandBufferError::NotRun, 1),
            (CommandBufferError::DeviceLost { in_flight: true }, 1),
        ] {
            let (got, why) = reason(Some(error));
            assert_eq!(got, code, "{error:?}");
            assert!(!why.is_empty() && why.len() < 200, "{error:?}: {why}");
        }
        assert_eq!(reason(None).0, INTERNAL);
    }

    /// Only InvalidResource is the fault of the command that used the resource; of other failures none is known.
    #[test]
    fn a_failure_on_the_gpu_names_the_command_that_used_the_resource() {
        let at = |error, invalid_at| {
            let (code, command, _) = on_gpu(error, invalid_at);
            (code, command)
        };
        assert_eq!(at(Some(CommandBufferError::InvalidResource), Some(3)), (INVALID_RESOURCE, 3));
        assert_eq!(at(Some(CommandBufferError::InvalidResource), None), (INVALID_RESOURCE, NO_COMMAND));
        assert_eq!(at(Some(CommandBufferError::DeviceLost { in_flight: true }), Some(3)), (INTERNAL, NO_COMMAND));
        assert_eq!(at(Some(CommandBufferError::OutOfMemory), Some(3)), (OUT_OF_MEMORY, NO_COMMAND));
    }
}
