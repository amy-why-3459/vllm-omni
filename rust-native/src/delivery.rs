// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

use crate::driver::{Driver, Machine, Step};
use pyo3::prelude::*;
use pyo3::types::{PyDict, PyList};
use vllm_omni::orchestration::{Delivery, Handoff, StageOutput};

enum Phase {
    Deliver,
    Intercept,
    Forward,
    FinishStream,
    Flush,
    Cleanup,
    Done,
}

struct Route {
    engine: Py<PyAny>,
    stage: usize,
    replica: usize,
    output: Py<PyAny>,
    state: Py<PyAny>,
    metrics: Py<PyAny>,
    boundary: StageOutput,
    phase: Phase,
    complete: bool,
}

#[pyfunction]
pub fn route_output(
    engine: Py<PyAny>,
    stage: usize,
    replica: usize,
    output: Bound<'_, PyAny>,
    state: Py<PyAny>,
    metrics: Py<PyAny>,
    segment_finished: bool,
) -> PyResult<Driver> {
    let py = output.py();
    let boundary = StageOutput {
        finished: output.getattr("finished")?.is_truthy()?,
        segment_finished,
        streaming: state
            .bind(py)
            .getattr("streaming")?
            .getattr("enabled")?
            .is_truthy()?,
        session_owned: state.bind(py).getattr("session_owned")?.is_truthy()?,
    };
    Ok(Driver::new(Route {
        engine,
        stage,
        replica,
        output: output.unbind(),
        state,
        metrics,
        boundary,
        phase: Phase::Deliver,
        complete: false,
    }))
}

fn drained(state: &Bound<'_, PyAny>) -> PyResult<bool> {
    let finished = state.getattr("finished_stage_ids")?;
    for id in state.getattr("stage_submit_ts")?.try_iter()? {
        if !finished.contains(id?)? {
            return Ok(false);
        }
    }
    Ok(true)
}

impl Route {
    fn forward(&self, py: Python<'_>, final_update: bool) -> PyResult<Step> {
        let kwargs = PyDict::new(py);
        kwargs.set_item("src_replica_id", self.replica)?;
        kwargs.set_item("is_streaming_session", self.boundary.streaming)?;
        kwargs.set_item("is_final_update", final_update)?;
        let output = self.output.bind(py);
        Ok(Step::Await(
            self.engine
                .bind(py)
                .call_method(
                    "_forward_to_next_stage",
                    (
                        output.getattr("request_id")?,
                        self.stage,
                        output,
                        self.state.bind(py),
                    ),
                    Some(&kwargs),
                )?
                .unbind(),
        ))
    }
}

impl Machine for Route {
    fn resume(&mut self, py: Python<'_>, value: Py<PyAny>) -> PyResult<Step> {
        let engine = self.engine.bind(py);
        let state = self.state.bind(py);
        let output = self.output.bind(py);
        let metrics = self.metrics.bind(py);
        let id = output.getattr("request_id")?;
        let stage = self.stage;
        let out = self.boundary;
        let send = |message: &Bound<'_, PyAny>| -> PyResult<Step> {
            Ok(Step::Await(
                engine
                    .getattr("output_async_queue")?
                    .call_method1("put", (message,))?
                    .unbind(),
            ))
        };
        loop {
            match self.phase {
                Phase::Deliver => {
                    self.phase = Phase::Intercept;
                    let publishes = engine
                        .getattr("stage_pools")?
                        .get_item(stage)?
                        .getattr("final_output")?
                        .is_truthy()?;
                    if out.terminal() {
                        state
                            .getattr("finished_stage_ids")?
                            .call_method1("add", (stage,))?;
                        if publishes {
                            let done = state.getattr("finished_final_output_stage_ids")?;
                            done.call_method1("add", (stage,))?;
                            let required = state.getattr("final_output_stage_ids")?;
                            self.complete = if required.is_truthy()? {
                                required.call_method1("issubset", (done,))?.is_truthy()?
                            } else {
                                done.contains(state.getattr("final_stage_id")?)?
                            };
                        }
                    }
                    let wait = self.complete
                        && engine.getattr("async_chunk")?.is_truthy()?
                        && !out.streaming
                        && !drained(state)?;
                    let action =
                        out.delivery(publishes, state.getattr("yield_stage_id")?.eq(stage)?, wait);
                    match action {
                        Delivery::Session => {}
                        Delivery::Yield => state.setattr("yield_stage_output", output)?,
                        Delivery::Metrics if metrics.is_none() => {}
                        _ => {
                            let message = engine.call_method1(
                                "_stage_message",
                                (
                                    stage,
                                    self.replica,
                                    output,
                                    state,
                                    metrics,
                                    publishes,
                                    self.complete,
                                ),
                            )?;
                            if action != Delivery::Hold {
                                return send(&message);
                            }
                            state.setattr("pending_final_output", message)?;
                            self.complete = false;
                        }
                    }
                }
                Phase::Intercept => {
                    self.phase = Phase::Forward;
                    return Ok(Step::Await(
                        engine
                            .call_method1(
                                "_intercept_worker_output",
                                (stage, self.replica, output, state, metrics),
                            )?
                            .unbind(),
                    ));
                }
                Phase::Forward => {
                    if value.bind(py).is_truthy()? {
                        return Ok(Step::Return(py.None()));
                    }
                    self.phase = Phase::Flush;
                    if !(out.finished || out.segment_finished)
                        || state.getattr("skip_legacy_stage_forward")?.is_truthy()?
                    {
                        continue;
                    }
                    let next = engine
                        .call_method1("_resolve_next_stage_id", (stage,))?
                        .extract::<usize>()?;
                    if state.getattr("final_stage_id")?.lt(next)?
                        || next >= engine.getattr("stage_pools")?.len()?
                        || (engine.getattr("async_chunk")?.is_truthy()?
                            && engine
                                .call_method1("_stage_receives_async_chunks", (next,))?
                                .is_truthy()?)
                    {
                        continue;
                    }
                    let submitted = state.getattr("stage_submit_ts")?.contains(next)?;
                    if out.handoff(submitted, false) == Handoff::Skip {
                        continue;
                    }
                    if out.finished
                        && engine
                            .getattr("_cfg_tracker")?
                            .call_method1("defer_if_waiting", (&id, output, stage))?
                            .is_truthy()?
                    {
                        continue;
                    }
                    let final_only = out.streaming
                        && out.finished
                        && engine
                            .call_method1("_final_only", (state, stage))?
                            .is_truthy()?;
                    let handoff = out.handoff(submitted, final_only);
                    if handoff == Handoff::SubmitThenFinish {
                        self.phase = Phase::FinishStream;
                    }
                    return self.forward(py, handoff == Handoff::Final);
                }
                Phase::FinishStream => {
                    self.phase = Phase::Flush;
                    // Failed submission may have already retired the request.
                    if engine
                        .getattr("request_states")?
                        .call_method1("get", (&id,))?
                        .is(state)
                    {
                        return self.forward(py, true);
                    }
                }
                Phase::Flush => {
                    self.phase = Phase::Cleanup;
                    let pending = state.getattr("pending_final_output")?;
                    if !pending.is_none() && drained(state)? {
                        state.setattr("pending_final_output", py.None())?;
                        self.complete = true;
                        return send(&pending);
                    }
                }
                Phase::Cleanup => {
                    self.phase = Phase::Done;
                    if self.complete && !state.getattr("session_owned")?.is_truthy()? {
                        let ids = PyList::new(py, [&id])?;
                        let companions = engine
                            .getattr("_cfg_tracker")?
                            .call_method1("cleanup_parent", (&id,))?;
                        ids.call_method1("extend", (companions,))?;
                        return Ok(Step::Await(
                            engine
                                .call_method1("_cleanup_request_ids", (ids,))?
                                .unbind(),
                        ));
                    }
                }
                Phase::Done => return Ok(Step::Return(py.None())),
            }
        }
    }
}
