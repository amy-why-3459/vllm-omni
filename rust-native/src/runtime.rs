// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

use crate::driver::{Driver, Machine, Step};
use pyo3::prelude::*;
use pyo3::types::PyDict;
use std::sync::Arc;
use vllm_omni::orchestration::Dispatcher;

struct Requests {
    engine: Py<PyAny>,
    get: Py<PyAny>,
    receiving: bool,
}

#[pyfunction]
pub fn requests(py: Python<'_>, engine: Py<PyAny>) -> PyResult<Driver> {
    let get = engine
        .bind(py)
        .getattr("request_async_queue")?
        .getattr("get")?
        .unbind();
    Ok(Driver::new(Requests {
        engine,
        get,
        receiving: false,
    }))
}

impl Machine for Requests {
    fn resume(&mut self, py: Python<'_>, value: Py<PyAny>) -> PyResult<Step> {
        if !self.receiving {
            // The compatibility adapter returns True only on shutdown.
            if value.bind(py).is_truthy()? {
                return Ok(Step::Return(py.None()));
            }
            self.receiving = true;
            return Ok(Step::Await(self.get.call0(py)?));
        }
        self.receiving = false;
        let engine = self.engine.bind(py);
        let message = value.bind(py);
        let kind = message.getattr("type")?.extract::<String>()?;
        // Subclasses and shared-admission groups have their own admission
        // rules. A run continuation is identified by class, even if its
        // serialized type field has been edited by a caller.
        let method = if engine.getattr("_direct_admission")?.is_truthy()?
            && !message.is_instance(&engine.getattr("_continuation_type")?)?
        {
            match kind.as_str() {
                "add_request" => "_handle_add_request",
                "streaming_update" => "_handle_streaming_update",
                "add_companion_request" => "_handle_add_companion",
                "abort" => "_handle_abort",
                "collective_rpc" => "_handle_collective_rpc",
                _ => "_admit_control_message",
            }
        } else {
            "_admit_control_message"
        };
        Ok(Step::Await(
            engine.call_method1(method, (message,))?.unbind(),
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
