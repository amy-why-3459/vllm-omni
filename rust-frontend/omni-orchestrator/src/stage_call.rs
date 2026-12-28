// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

pub use num_bigint::BigInt as RequestedStage;

pub enum StageInput<P, B> {
    Prompt(P),
    Continuation(B),
}

pub enum StageCall<P, C> {
    Entry(P),
    Resume(C),
}

#[derive(Debug, PartialEq, Eq)]
pub enum StageCallError<E> {
    Request(String),
    Decode(E),
}

/// Select a single stage for the run API. The decoder reconstructs worker-owned
/// objects and checks their schema against the deployed pipeline.
pub fn prepare<P, B, C, E>(
    stage: RequestedStage,
    input: StageInput<P, B>,
    has_sampling_params: bool,
    decode: impl FnOnce(B) -> Result<(RequestedStage, C), E>,
) -> Result<StageCall<P, C>, StageCallError<E>> {
    use StageCallError::Request;
    if stage == RequestedStage::default() {
        return match input {
            StageInput::Prompt(prompt) => Ok(StageCall::Entry(prompt)),
            StageInput::Continuation(_) => {
                Err(Request("Stage 0 takes a prompt dict as stage_input".into()))
            }
        };
    }
    let StageInput::Continuation(data) = input else {
        return Err(Request(format!(
            "Stage {stage} takes the stage_input returned by the previous call"
        )));
    };
    if has_sampling_params {
        return Err(Request(
            "Only the stage 0 call takes sampling_params; later calls carry them in stage_input"
                .into(),
        ));
    }
    let (receiver, value) = decode(data).map_err(StageCallError::Decode)?;
    if receiver != stage {
        return Err(Request(format!(
            "stage_input is for stage {receiver}, not stage {stage}"
        )));
    }
    Ok(StageCall::Resume(value))
}
