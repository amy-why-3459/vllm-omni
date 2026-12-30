// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

use crate::driver::{Driver, Machine, Step};
use pyo3::intern;
use pyo3::prelude::*;
use pyo3::types::{PyDict, PyList};
use std::sync::Arc;
use vllm_omni::orchestration::{ready_prefix, Admission, Dispatcher, BATCH_LIMIT};

#[pyclass]
#[derive(Default)]
pub struct BatchScheduler {
    requests: usize,
    admissions: usize,
    chunks: usize,
    deliveries: usize,
}

#[pymethods]
impl BatchScheduler {
    #[new]
    fn new() -> Self {
        Self::default()
    }

    fn counts(&self) -> (usize, usize, usize, usize) {
        (self.requests, self.admissions, self.chunks, self.deliveries)
    }

    fn chunks(
        &mut self,
        outputs: &Bound<'_, PyList>,
        start: usize,
        states: &Bound<'_, PyDict>,
        stage: usize,
    ) -> PyResult<usize> {
        let size = ready_prefix(start..outputs.len(), |idx| -> PyResult<bool> {
            let output = outputs.get_item(idx)?;
            let Some(state) =
                states.get_item(output.getattr(intern!(output.py(), "request_id"))?)?
            else {
                return Ok(false);
            };
            let py = output.py();
            Ok(!output
                .getattr_opt(intern!(py, "error"))?
                .is_some_and(|err| !err.is_none())
                && !output.getattr(intern!(py, "finished"))?.is_truthy()?
                && state.getattr(intern!(py, "trace"))?.is_none()
                && !state.getattr(intern!(py, "session_owned"))?.is_truthy()?
                && !state.getattr(intern!(py, "yield_stage_id"))?.eq(stage)?
                && state
                    .getattr(intern!(py, "pending_final_output"))?
                    .is_none()
                && !state
                    .getattr(intern!(py, "streaming"))?
                    .getattr(intern!(py, "enabled"))?
                    .is_truthy()?)
        })?;
        self.chunks += size;
        self.deliveries += usize::from(size != 0);
        Ok(start + size)
    }
}

struct Requests {
    engine: Py<PyAny>,
    receive: Py<PyAny>,
    receiving: bool,
}

#[pyfunction]
pub fn requests(py: Python<'_>, engine: Py<PyAny>) -> PyResult<Driver> {
    let receive = engine.bind(py).getattr("_read_request_batch")?.unbind();
    Ok(Driver::new(Requests {
        engine,
        receive,
        receiving: false,
    }))
}

fn handler(kind: Admission) -> &'static str {
    match kind {
        Admission::Add => "_handle_add_request",
        Admission::Update => "_handle_streaming_update",
        Admission::Companion => "_handle_add_companion",
        Admission::Abort => "_handle_abort",
        Admission::Rpc => "_handle_collective_rpc",
        Admission::Control => "_admit_control_message",
    }
}

impl Machine for Requests {
    fn resume(&mut self, py: Python<'_>, value: Py<PyAny>) -> PyResult<Step> {
        if !self.receiving {
            if value.bind(py).is_truthy()? {
                return Ok(Step::Return(py.None()));
            }
            self.receiving = true;
            return Ok(Step::Await(self.receive.call1(py, (BATCH_LIMIT,))?));
        }
        self.receiving = false;
        let engine = self.engine.bind(py);
        let batch = value.bind(py).cast::<PyList>()?;
        let direct = engine.getattr("_direct_admission")?.is_truthy()?;
        let continuation = engine.getattr("_continuation_type")?;
        let classify = |message: &Bound<'_, PyAny>| -> PyResult<Admission> {
            let kind = message.getattr("type")?;
            Ok(Admission::classify(
                kind.extract::<&str>()?,
                direct && !message.is_instance(&continuation)?,
            ))
        };
        {
            let mut stats = engine
                .getattr("_batch_scheduler")?
                .extract::<PyRefMut<'_, BatchScheduler>>()?;
            stats.requests += batch.len();
            stats.admissions += 1;
        }
        if batch.len() == 1 {
            let message = batch.get_item(0)?;
            let method = handler(classify(&message)?);
            return Ok(Step::Await(
                engine.call_method1(method, (message,))?.unbind(),
            ));
        }
        let plan = PyList::empty(py);
        let mut last = None;
        for message in batch {
            let kind = classify(&message)?;
            if !matches!(&last, Some((prior, _)) if *prior == kind) {
                last = Some((kind, engine.getattr(handler(kind))?));
            }
            let (_, callback) = last.as_ref().expect("handler just resolved");
            plan.append((callback, message))?;
        }
        Ok(Step::Await(
            engine
                .call_method1("_apply_request_batch", (plan,))?
                .unbind(),
        ))
    }
}

pub struct Outputs {
    pub queue: Arc<Dispatcher<Py<PyAny>>>,
    pub port: Py<PyAny>,
    pub reconcile: Py<PyAny>,
    pub engine: Py<PyAny>,
    pub budget: usize,
}

impl Machine for Outputs {
    fn resume(&mut self, py: Python<'_>, _: Py<PyAny>) -> PyResult<Step> {
        let engine = self.engine.bind(py);
        let port = self.port.bind(py);
        loop {
            if engine
                .getattr("_shutdown_event")?
                .call_method0("is_set")?
                .is_truthy()?
            {
                return Ok(Step::Return(py.None()));
            }
            // Bound synchronous work per asyncio turn. Recheck membership
            // before every output, including ones already in the backlog.
            if self.budget == 0 {
                self.budget = 32;
                return Ok(Step::Await(port.call_method0("yield_turn")?.unbind()));
            }
            let Some(tick) = self.queue.poll() else {
                self.budget = 32;
                let remaining = self.queue.time_to_reconcile().as_secs_f64();
                return Ok(Step::Await(
                    port.call_method1("wait", (remaining,))?.unbind(),
                ));
            };
            if tick.stopped {
                return Ok(Step::Return(py.None()));
            }
            if tick.reconcile {
                self.reconcile.call0(py)?;
            }
            let monitor = engine.getattr("_orch_monitor")?;
            if tick.idle {
                let kw = PyDict::new(py);
                kw.set_item("idle", true)?;
                monitor.call_method("note_loop", (), Some(&kw))?;
            }
            if let Some(event) = tick.output {
                self.budget -= 1;
                monitor.call_method1("set_dispatch_queue_size", (tick.queued,))?;
                return Ok(Step::Await(
                    engine
                        .call_method1("_process_stage_event", (event, self.reconcile.bind(py)))?
                        .unbind(),
                ));
            }
        }
    }
}

// Keep the polling contract for deployments using non-blocking workers.
// Snapshot replica membership once per stage, as replicas may disappear
// between two polls. The worker adapter handles replica-local failures.
struct PollOutputs {
    engine: Py<PyAny>,
    sleep: Py<PyAny>,
    stage: usize,
    replicas: std::vec::IntoIter<usize>,
    idle: bool,
    polling: bool,
}

#[pyfunction]
pub fn poll_outputs(engine: Py<PyAny>, sleep: Py<PyAny>) -> Driver {
    Driver::new(PollOutputs {
        engine,
        sleep,
        stage: 0,
        replicas: Vec::new().into_iter(),
        idle: true,
        polling: false,
    })
}

impl Machine for PollOutputs {
    fn resume(&mut self, py: Python<'_>, value: Py<PyAny>) -> PyResult<Step> {
        if self.polling {
            self.idle &= !value.bind(py).is_truthy()?;
        }
        let engine = self.engine.bind(py);
        while !engine
            .getattr("_shutdown_event")?
            .call_method0("is_set")?
            .is_truthy()?
        {
            if let Some(replica) = self.replicas.next() {
                self.polling = true;
                return Ok(Step::Await(
                    engine
                        .call_method1("_poll_worker", (self.stage - 1, replica))?
                        .unbind(),
                ));
            }
            if self.stage == engine.getattr("num_stages")?.extract::<usize>()? {
                let kw = PyDict::new(py);
                kw.set_item("idle", self.idle)?;
                engine
                    .getattr("_orch_monitor")?
                    .call_method("note_loop", (), Some(&kw))?;
                let delay = if self.idle { 0.001 } else { 0.0 };
                self.stage = 0;
                self.idle = true;
                self.polling = false;
                return Ok(Step::Await(self.sleep.call1(py, (delay,))?));
            }
            let pool = engine.getattr("stage_pools")?.get_item(self.stage)?;
            self.replicas = pool
                .call_method0("available_replica_ids")?
                .try_iter()?
                .map(|r| r?.extract::<usize>())
                .collect::<PyResult<Vec<_>>>()?
                .into_iter();
            self.stage += 1;
        }
        Ok(Step::Return(py.None()))
    }
}
