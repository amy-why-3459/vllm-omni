// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

//! Drive Rust state machines on the owning asyncio thread. Each step either
//! completes or delegates to a Python awaitable. Like 'yield from', this
//! passes cancellation and exceptions to the suspended worker in the *same*
//! Task, retaining contextvars and avoiding a Tokio round trip per output.

use pyo3::exceptions::{PyRuntimeError, PyStopIteration};
use pyo3::prelude::*;
use pyo3::types::PyTuple;

pub enum Step {
    Await(Py<PyAny>),
    Return(Py<PyAny>),
}

pub trait Machine: Send + Sync {
    fn resume(&mut self, py: Python<'_>, value: Py<PyAny>) -> PyResult<Step>;
}

#[pyclass]
pub struct Driver {
    machine: Option<Box<dyn Machine>>,
    pending: Option<Py<PyAny>>,
    started: bool,
}

impl Driver {
    pub fn new(machine: impl Machine + 'static) -> Self {
        Self {
            machine: Some(Box::new(machine)),
            pending: None,
            started: false,
        }
    }

    fn advance(
        &mut self,
        py: Python<'_>,
        mut value: Py<PyAny>,
        mut error: Option<&Bound<'_, PyTuple>>,
    ) -> PyResult<Py<PyAny>> {
        loop {
            if let Some(iterator) = self.pending.as_ref() {
                let result = match error.take() {
                    Some(args) => iterator.bind(py).call_method1("throw", args),
                    None => iterator.bind(py).call_method1("send", (value,)),
                };
                match result {
                    Ok(yielded) => return Ok(yielded.unbind()),
                    Err(e) if e.is_instance_of::<PyStopIteration>(py) => {
                        self.pending = None;
                        value = e.value(py).getattr("value")?.unbind();
                    }
                    Err(e) => {
                        self.pending = None;
                        self.machine = None;
                        return Err(e);
                    }
                }
            }
            let mut machine = self
                .machine
                .take()
                .ok_or_else(|| PyRuntimeError::new_err("cannot reuse completed driver"))?;
            match machine.resume(py, value)? {
                Step::Return(result) => return Err(PyStopIteration::new_err((result,))),
                Step::Await(call) => {
                    self.pending = Some(call.bind(py).call_method0("__await__")?.unbind());
                    self.machine = Some(machine);
                    value = py.None();
                }
            }
        }
    }
}

#[pymethods]
impl Driver {
    fn __await__(mut slf: PyRefMut<'_, Self>) -> PyResult<PyRefMut<'_, Self>> {
        if slf.started {
            return Err(PyRuntimeError::new_err("driver already awaited"));
        }
        slf.started = true;
        Ok(slf)
    }

    fn __iter__(slf: PyRef<'_, Self>) -> PyRef<'_, Self> {
        slf
    }

    fn __next__(&mut self, py: Python<'_>) -> PyResult<Py<PyAny>> {
        self.advance(py, py.None(), None)
    }

    fn send(&mut self, py: Python<'_>, value: Py<PyAny>) -> PyResult<Py<PyAny>> {
        self.advance(py, value, None)
    }

    #[pyo3(signature = (*args))]
    fn throw(&mut self, py: Python<'_>, args: &Bound<'_, PyTuple>) -> PyResult<Py<PyAny>> {
        self.advance(py, py.None(), Some(args))
    }

    fn close(&mut self, py: Python<'_>) -> PyResult<()> {
        self.machine = None;
        if let Some(iterator) = self.pending.take() {
            iterator.bind(py).call_method0("close")?;
        }
        Ok(())
    }
}
