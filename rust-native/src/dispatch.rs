// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

use crate::driver::Driver;
use crate::runtime::Outputs;
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use std::sync::Arc;
use std::time::Duration;
use vllm_omni::orchestration::Dispatcher;

type PyTick = (bool, bool, bool, Option<Py<PyAny>>, usize);

#[pyclass]
pub struct StageDispatcher(Arc<Dispatcher<Py<PyAny>>>);

#[pymethods]
impl StageDispatcher {
    #[new]
    fn new(interval: f64) -> PyResult<Self> {
        let interval = Duration::try_from_secs_f64(interval)
            .map_err(|e| PyValueError::new_err(e.to_string()))?;
        if std::time::Instant::now().checked_add(interval).is_none() {
            return Err(PyValueError::new_err("reconcile interval is too large"));
        }
        Ok(Self(Arc::new(Dispatcher::new(interval))))
    }
    fn push(&self, output: Py<PyAny>) -> usize {
        self.0.push(output)
    }
    fn poll(&self) -> Option<PyTick> {
        self.0
            .poll()
            .map(|t| (t.stopped, t.reconcile, t.idle, t.output, t.queued))
    }
    fn membership_changed(&self) {
        self.0.membership_changed()
    }
    fn stop(&self) {
        self.0.stop()
    }
    fn run(&self, port: Py<PyAny>, engine: Py<PyAny>, reconcile: Py<PyAny>) -> Driver {
        Driver::new(Outputs {
            queue: self.0.clone(),
            port,
            reconcile,
            engine,
            budget: 32,
        })
    }
}
