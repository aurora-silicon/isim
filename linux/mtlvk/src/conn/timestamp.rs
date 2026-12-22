//! x86Sim Metal 4 counter heaps: GPU timestamps, wire request 73 and command 93 (the Metal 4 lane's requests 73-75 and
//! commands 93-94 are this module's; `host/metalhostd/vkmtl_proto.h`).
//!
//! The simulator's client keeps an `MTL4CounterHeap` of timestamps in a Shared buffer of its own
//! (`host/simshim/compat/simshim_mtl4.m`): a 128-byte header (`vkmtl_ts_header`), then one 8-byte
//! `MTL4TimestampHeapEntry` per entry. metalhostd answers the header's handshake with what `TS_INFO` says, and turns
//! each timestamp the client's replay encodes (an 8-byte fill of an entry) into `C_TIMESTAMP`:
//! * `TS_INFO` (73) `{}` -> `{i32 status, u32 validBits, u64 frequency}`, or refused `{i32 -1, u32 validBits, u64 0,
//!   u32 len, text}`: the GPU's timestamp ticks per second (`queryTimestampFrequency`), 10^9 over Vulkan's
//!   `timestampPeriod` (nanoseconds a tick), to the nearest whole tick. Refused where the queue's timestamps have
//!   fewer than 64 valid bits: they wrap, and a Metal 4 timestamp is a 64-bit count that never does.
//! * `C_TIMESTAMP` (93), a blit command: `{u64 buffer, u64 offset}`: the GPU's timestamp in raw ticks, once every
//!   earlier command of the command buffer has completed, as the 8 bytes at `offset` of `buffer`
//!   (`BlitCommandEncoder::write_timestamp`: `vkCmdWriteTimestamp2` at all commands into a query of the command
//!   buffer's own, copied into the buffer on the GPU, so a later resolve in the same command buffer reads it).
use super::*;

pub(super) const TS_INFO: u32 = 73;
pub(super) const C_TIMESTAMP: u32 = 93;

/// `queryTimestampFrequency` for timestamps of `period` nanoseconds a tick, `bits` of them valid, or why there is none.
pub(super) fn frequency(period: f64, bits: u32) -> Result<u64, String> {
    if bits < 64 {
        return Err(format!("the GPU queue's timestamps have {bits} valid bits (timestampValidBits) and wrap; Metal 4 timestamps are 64-bit"));
    }
    if !(period.is_finite() && period > 0.0) {
        return Err(format!("the GPU's timestampPeriod is {period}"));
    }
    let f = (1e9 / period).round();
    if !(1.0..=1e12).contains(&f) {
        return Err(format!("the GPU's timestampPeriod {period} ns gives no frequency"));
    }
    Ok(f as u64)
}

impl State {
    /// The device's timestamp frequency, or why its timestamps cannot be Metal 4's.
    pub(super) fn ts_frequency(&self) -> Result<u64, String> {
        let (period, bits) = self.device.timestamp_ticks();
        frequency(period, bits)
    }

    pub(super) fn ts_info(&self) -> Vec<u8> {
        let (_, bits) = self.device.timestamp_ticks();
        let mut w = Wr::default();
        match self.ts_frequency() {
            Ok(f) => {
                w.i32(0).u32(bits).u64(f);
            }
            Err(e) => {
                eprintln!("mtlvk: {}TS_INFO refused: {e}", super::refusal());
                w.i32(-1).u32(bits).u64(0).text(&format!("GPU timestamps: {e}"));
            }
        }
        w.0
    }

    /// `C_TIMESTAMP` in the blit encoder `enc`.
    pub(super) fn timestamp(&self, enc: &mut BlitCommandEncoder, c: &mut Rd) -> Res<()> {
        let (b, off) = (c.u64(), c.u64());
        if c.short {
            return Err("truncated timestamp command".into());
        }
        if KNOBS.log_passes {
            eprintln!("mtlvk: timestamp into buffer {b:#x} at {off}");
        }
        // (metalhostd sends none where TS_INFO was refused; a raw wire that does is refused the same way)
        self.ts_frequency().map_err(|e| format!("timestamp into buffer {b:#x} at {off}: {e}"))?;
        enc.write_timestamp(self.buf(b)?, off).map_err(|e| format!("timestamp into buffer {b:#x} at {off}: {e}"))
    }
}

/// The suite's timestamp check (`P_CHECK_TIMES`): `ticks` (raw, at `freq` a second) each nonzero, none before the one
/// before it, the last past the first, and the span from the first to the last within `window_ns` of GPU time plus
/// `slack_ns`. Ok: what was checked; Err: what is wrong.
pub(super) fn check_times(ticks: &[u64], freq: u64, window_ns: f64, slack_ns: f64) -> Result<String, String> {
    let n = ticks.len();
    if n < 2 || freq == 0 {
        return Err(format!("{n} timestamps at frequency {freq}"));
    }
    if let Some(i) = ticks.iter().position(|&t| t == 0) {
        return Err(format!("timestamp {i} of {n} is 0 (never written): {ticks:?}"));
    }
    if let Some(i) = ticks.windows(2).position(|w| w[1] < w[0]) {
        return Err(format!("timestamp {} of {n} is before the one before it: {ticks:?}", i + 1));
    }
    if ticks[n - 1] == ticks[0] {
        return Err(format!("all {n} timestamps are the same tick {}", ticks[0]));
    }
    let span_ns = (ticks[n - 1] - ticks[0]) as f64 * 1e9 / freq as f64;
    let steps: Vec<f64> = ticks.windows(2).map(|w| (w[1] - w[0]) as f64 * 1e6 / freq as f64).collect();
    let what = format!(
        "{n} timestamps, steps {steps:.1?} us, span {:.1} us, the command buffers' GPU time {:.1} us (+ {:.1} us slack)",
        span_ns / 1e3,
        window_ns / 1e3,
        slack_ns / 1e3
    );
    if !(window_ns >= 0.0) || span_ns > window_ns + slack_ns {
        return Err(what);
    }
    Ok(what)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn frequency_is_the_inverse_of_the_period() {
        assert_eq!(frequency(1.0, 64), Ok(1_000_000_000));
        assert_eq!(frequency(41.666_667, 64), Ok(24_000_000));
        assert_eq!(frequency(10.0, 64), Ok(100_000_000));
    }

    #[test]
    fn timestamps_that_wrap_or_have_no_period_are_refused() {
        assert!(frequency(1.0, 36).unwrap_err().contains("36 valid bits"));
        assert!(frequency(0.0, 64).is_err());
        assert!(frequency(f64::NAN, 64).is_err());
    }

    #[test]
    fn checked_timestamps_are_written_ordered_and_inside_the_command_buffer() {
        let ok = check_times(&[100, 150, 150, 400], 1_000_000_000, 400.0, 0.0);
        assert!(ok.is_ok(), "{ok:?}");
        assert!(check_times(&[100, 0, 400], 1_000_000_000, 1e6, 0.0).unwrap_err().contains("is 0"));
        assert!(check_times(&[100, 90, 400], 1_000_000_000, 1e6, 0.0).unwrap_err().contains("before the one before"));
        assert!(check_times(&[100, 100], 1_000_000_000, 1e6, 0.0).unwrap_err().contains("same tick"));
        // 24 MHz: 2400 ticks are 100 us, past a 90 us command buffer with 5 us of slack
        assert!(check_times(&[1, 2401], 24_000_000, 90_000.0, 5_000.0).is_err());
        assert!(check_times(&[1, 2401], 24_000_000, 96_000.0, 5_000.0).is_ok());
    }
}
