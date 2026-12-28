// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

use omni_orchestrator::stage_call::{prepare, StageCall, StageCallError, StageInput};

#[test]
fn validate_before_decoding_or_dispatching() {
    let prompt = StageInput::<_, ()>::Prompt("prompt");
    let entry = prepare(0.into(), prompt, true, |_| -> Result<(_, ()), ()> {
        panic!("entry has no continuation")
    });
    assert!(matches!(entry, Ok(StageCall::Entry("prompt"))));

    let encoded = || StageInput::<(), _>::Continuation("encoded");
    let invalid = prepare(1.into(), encoded(), true, |_| -> Result<(_, ()), ()> {
        panic!("invalid input reached decoder")
    });
    assert!(matches!(invalid, Err(StageCallError::Request(_))));
    let resume = prepare(1.into(), encoded(), false, |s| Ok::<_, ()>((1.into(), s)));
    assert!(matches!(resume, Ok(StageCall::Resume("encoded"))));
    let mismatch = prepare(2.into(), encoded(), false, |s| Ok::<_, ()>((1.into(), s)));
    assert!(matches!(mismatch, Err(StageCallError::Request(_))));
}
