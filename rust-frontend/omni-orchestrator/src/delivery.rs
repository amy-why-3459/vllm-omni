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

#[cfg(test)]
mod tests {
    use super::*;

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
