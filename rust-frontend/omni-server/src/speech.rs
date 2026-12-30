// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

//! Speech event framing shared by Rust callers and the Python adapters.
use base64::engine::general_purpose::STANDARD;
use base64::Engine;
use serde_json::{json, Value};

pub fn audio_delta(bytes: &[u8], format: &str, metadata: Option<(u32, u32)>) -> String {
    let mut event = json!({
        "type": "speech.audio.delta",
        "audio": STANDARD.encode(bytes),
        "response_format": format,
    });
    if let Some((rate, channels)) = metadata {
        event["sample_rate"] = rate.into();
        event["channels"] = channels.into();
    }
    format!("event: speech.audio.delta\ndata: {event}\n\n")
}

pub fn audio_done(duration: Option<f64>, usage: Option<Value>, truncated: Option<bool>) -> String {
    let mut event = json!({"type": "speech.audio.done"});
    if let Some(seconds) = duration {
        event["duration"] = seconds.into();
    }
    if let Some(usage) = usage {
        event["usage"] = usage;
    }
    if let Some(truncated) = truncated {
        event["truncated"] = truncated.into();
    }
    format!("event: speech.audio.done\ndata: {event}\n\n")
}

pub fn audio_error(message: &str, partial: bool) -> String {
    let mut error = json!({"message": message, "type": "server_error", "param": null, "code": 500});
    if partial {
        error["partial_audio"] = true.into();
        error["action"] = "discard".into();
    }
    let event = json!({"type":"speech.audio.error", "error":error});
    format!("event: speech.audio.error\ndata: {event}\n\n")
}

/// Text and sequencing for the default one-request-per-utterance policy.
/// A session can be reconfigured only at an utterance boundary.
#[derive(Default)]
pub struct Utterances {
    text: String,
    index: u64,
}

impl Utterances {
    pub fn new(index: u64) -> Self {
        Self {
            text: String::new(),
            index,
        }
    }
    pub fn push(&mut self, fragment: &str) {
        self.text.push_str(fragment);
    }
    pub fn is_open(&self) -> bool {
        !self.text.is_empty()
    }
    pub fn index(&self) -> u64 {
        self.index
    }
    pub fn finish(&mut self) -> (u64, String) {
        let index = self.index;
        self.index += 1;
        let text = std::mem::take(&mut self.text);
        (index, text.trim().to_owned())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn empty_utterances_and_fragment_boundaries() {
        let mut session = Utterances::default();
        assert_eq!(session.finish(), (0, String::new()));
        session.push("  hello ");
        session.push("world ");
        assert_eq!(session.finish(), (1, "hello world".to_string()));
        assert!(!session.is_open());
        assert!(audio_error("failed", true).contains("discard"));
        assert!(!audio_error("failed", false).contains("discard"));
        assert!(audio_delta(b"hi", "pcm", Some((24000, 1))).contains("aGk="));
    }
}
