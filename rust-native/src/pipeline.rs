// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use pyo3::types::PyList;
use pyo3_async_runtimes::{into_future_with_locals, tokio as aio, TaskLocals};
use std::sync::Arc;
use vllm_omni::orchestration::{run, PipelineError, StageExecutor, StageGraph, StageId};

struct Workers {
    adapter: Py<PyAny>,
    locals: TaskLocals,
}

impl StageExecutor for Workers {
    type Output = Py<PyAny>;
    type Error = PyErr;

    async fn execute(
        &self,
        stage: StageId,
        inputs: Vec<Arc<Self::Output>>,
    ) -> PyResult<Self::Output> {
        Python::attach(|py| {
            let inputs = PyList::new(py, inputs.iter().map(|value| value.bind(py)))?;
            let call = self
                .adapter
                .bind(py)
                .call_method1("execute", (stage, inputs))?;
            into_future_with_locals(&self.locals, call)
        })?
        .await
    }

    fn abort(&self, stage: StageId) {
        Python::attach(|py| {
            let result = self.adapter.bind(py).getattr("abort").and_then(|abort| {
                self.locals
                    .event_loop(py)
                    .call_method1("call_soon_threadsafe", (abort, stage))
            });
            if let Err(err) = result {
                err.write_unraisable(py, Some(self.adapter.bind(py)));
            }
        });
    }
}

/// A graph is shared by concurrent requests. Each run holds one Python worker
/// adapter and returns original stage output objects by reference.
#[pyclass]
pub struct Pipeline(StageGraph);

#[pymethods]
impl Pipeline {
    #[new]
    fn new(stages: Vec<(StageId, Vec<StageId>)>) -> PyResult<Self> {
        StageGraph::new(stages)
            .map(Self)
            .map_err(|err| PyValueError::new_err(err.to_string()))
    }

    fn run<'py>(
        &self,
        py: Python<'py>,
        target: StageId,
        workers: Py<PyAny>,
    ) -> PyResult<Bound<'py, PyAny>> {
        let graph = self.0.clone();
        let adapter = Workers {
            adapter: workers,
            locals: aio::get_current_locals(py)?,
        };
        aio::future_into_py(py, async move {
            run(&graph, &adapter, target)
                .await
                .map_err(|err| match err {
                    PipelineError::Graph(err) => PyValueError::new_err(err.to_string()),
                    PipelineError::Stage { source, .. } => source,
                })
        })
    }
}
