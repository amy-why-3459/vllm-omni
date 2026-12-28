// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

use pyo3::prelude::*;
use pyo3::types::PyDict;
use vllm_omni::orchestration::stage_call::{
    prepare, RequestedStage, StageCall, StageCallError, StageInput,
};

#[pyfunction]
pub fn run_stage<'py>(
    service: &Bound<'py, PyAny>,
    request: &Bound<'py, PyAny>,
    request_id: &str,
) -> PyResult<Bound<'py, PyAny>> {
    let py = service.py();
    let stage: RequestedStage = request.getattr("stage_id")?.extract()?;
    let value = request.getattr("stage_input")?;
    let params = request.getattr("sampling_params")?;
    let input = if value.is_instance_of::<PyDict>() {
        StageInput::Prompt(value)
    } else {
        StageInput::Continuation(value)
    };
    let plan = prepare(stage, input, !params.is_none(), |encoded| {
        let decoded = service.call_method1("_decode_input", (encoded,))?;
        let receiver = decoded.getattr("receiver_stage_id")?.extract()?;
        Ok::<_, PyErr>((receiver, decoded))
    })
    .map_err(|err| match err {
        StageCallError::Decode(err) => err,
        StageCallError::Request(message) => match py
            .import("vllm_omni.errors")
            .and_then(|m| m.getattr("OmniClientError"))
            .and_then(|cls| cls.call1((message,)))
        {
            Ok(err) => PyErr::from_value(err),
            Err(err) => err,
        },
    })?;
    let kwargs = PyDict::new(py);
    kwargs.set_item("request_id", request_id)?;
    kwargs.set_item("requested_replica_id", request.getattr("replica_id")?)?;
    let engine = service.getattr("engine_client")?;
    match plan {
        StageCall::Entry(prompt) => {
            let sampling = service.call_method1("_entry_sampling", (params,))?;
            engine.call_method("run_entry_stage", (prompt, sampling), Some(&kwargs))
        }
        StageCall::Resume(decoded) => {
            engine.call_method("run_downstream_stage", (decoded,), Some(&kwargs))
        }
    }
}
