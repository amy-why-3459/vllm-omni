// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

//! Delivery policy shared by the Rust API and the in-process engine.
//! Worker payloads remain opaque. Only terminal boundaries change stage state.

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Delivery {
    Session,
    Metrics,
    Yield,
    Emit,
    Hold,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Handoff {
    Skip,
    Submit,
    Final,
    SubmitThenFinish,
}

#[derive(Clone, Copy, Debug, Default)]
pub struct StageOutput {
    pub finished: bool,
    pub segment_finished: bool,
    pub session_owned: bool,
    pub streaming: bool,
}

impl StageOutput {
    pub fn terminal(self) -> bool {
        self.finished && !self.segment_finished
    }

    /// Direct chunk delivery can finish the decoder before upstream metrics.
    /// Hold the terminal message until all submitted stages are accounted for.
    pub fn delivery(self, publishes: bool, yielding: bool, wait_for_metrics: bool) -> Delivery {
        if self.session_owned {
            Delivery::Session
        } else if !publishes {
            Delivery::Metrics
        } else if yielding {
            Delivery::Yield
        } else if self.terminal() && !self.streaming && wait_for_metrics {
            Delivery::Hold
        } else {
            Delivery::Emit
        }
    }

    pub fn handoff(self, submitted: bool, final_only: bool) -> Handoff {
        if !(self.finished || self.segment_finished) || submitted && !self.streaming {
            Handoff::Skip
        } else if self.streaming && self.finished && final_only {
            Handoff::Final
        } else if self.streaming && self.finished && !self.session_owned {
            Handoff::SubmitThenFinish
        } else {
            Handoff::Submit
        }
    }
}

/// Upper bound on ready messages consumed without another queue wait.
pub const BATCH_LIMIT: usize = 32;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Admission {
    Add,
    Update,
    Companion,
    Abort,
    Rpc,
    Control,
}

impl Admission {
    pub fn classify(kind: &str, direct: bool) -> Self {
        if !direct {
            return Self::Control;
        }
        match kind {
            "add_request" => Self::Add,
            "streaming_update" => Self::Update,
            "add_companion_request" => Self::Companion,
            "abort" => Self::Abort,
            "collective_rpc" => Self::Rpc,
            _ => Self::Control,
        }
    }
}

/// Return the ready prefix only. The first barrier can invalidate any
/// subsequent request, so do not inspect its successors until it completes.
pub fn ready_prefix<T, E>(
    items: impl IntoIterator<Item = T>,
    mut ready: impl FnMut(T) -> Result<bool, E>,
) -> Result<usize, E> {
    let mut count = 0;
    for item in items.into_iter().take(BATCH_LIMIT) {
        if !ready(item)? {
            break;
        }
        count += 1;
    }
    Ok(count)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn batching_stops_at_the_first_barrier_or_budget() {
        let prefix = ready_prefix(0..100, |i| {
            assert!(i <= 3);
            Ok::<_, ()>(i != 3)
        });
        assert_eq!(prefix, Ok(3));
        assert_eq!(ready_prefix(0..100, |_| Ok::<_, ()>(true)), Ok(BATCH_LIMIT));
        assert_eq!(
            ready_prefix([1], |_| Err("invalid output")),
            Err("invalid output")
        );
        assert_eq!(
            Admission::classify("add_request", false),
            Admission::Control
        );
        assert_eq!(Admission::classify("add_request", true), Admission::Add);
    }

    #[test]
    fn terminal_waits_for_upstream_usage_only_for_ordinary_outputs() {
        let mut out = StageOutput {
            finished: true,
            ..Default::default()
        };
        assert_eq!(out.delivery(true, false, true), Delivery::Hold);
        assert_eq!(out.delivery(true, true, true), Delivery::Yield);
        assert_eq!(out.delivery(false, true, true), Delivery::Metrics);
        assert_eq!(out.handoff(true, false), Handoff::Skip);
        out.streaming = true;
        assert_eq!(out.delivery(true, false, true), Delivery::Emit);
        assert_eq!(out.handoff(true, false), Handoff::SubmitThenFinish);
        assert_eq!(out.handoff(true, true), Handoff::Final);
        out.session_owned = true;
        assert_eq!(out.delivery(true, false, true), Delivery::Session);
        assert_eq!(out.handoff(true, false), Handoff::Submit);
        out.segment_finished = true;
        assert!(!out.terminal());
    }
}
