// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

use axum::{
    extract::{Request, State},
    middleware::{from_fn_with_state, Next},
    response::{IntoResponse, Response},
    Router,
};
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use pyo3::types::{PyBytes, PyDict};
use pyo3_async_runtimes::{into_future_with_locals, tokio as aio, TaskLocals};
use serde_json::Value;
use std::sync::Arc;
use vllm_omni::serving::rollout::{self, InferenceError, Rollouts, WorldModel};

struct Worker {
    adapter: Py<PyAny>,
    name: Option<String>,
}

/// Dropping the Rust request must also interrupt inference on its owning
/// asyncio loop. run_coroutine_threadsafe's concurrent future supports
/// thread-safe cancellation from the Tokio executor.
struct PendingPrediction(Py<PyAny>);
impl Drop for PendingPrediction {
    fn drop(&mut self) {
        Python::attach(|py| {
            if let Err(err) = self.0.bind(py).call_method0("cancel") {
                err.write_unraisable(py, Some(self.0.bind(py)));
            }
        })
    }
}

impl Worker {
    async fn predict_object(
        &self,
        input: Py<PyAny>,
        session: &str,
        reset: bool,
    ) -> Result<Value, InferenceError> {
        let invoke = Python::attach(|py| {
            let locals = aio::get_current_locals(py)?;
            let call = self
                .adapter
                .bind(py)
                .call_method1("_predict_rollout", (input, session, reset))?;
            let asyncio = py.import("asyncio")?;
            let event_loop = locals.event_loop(py);
            let context = locals.context(py).call_method0("copy")?;
            let scheduled = context.call_method1(
                "run",
                (
                    asyncio.getattr("run_coroutine_threadsafe")?,
                    call,
                    &event_loop,
                ),
            )?;
            let kwargs = PyDict::new(py);
            kwargs.set_item("loop", &event_loop)?;
            let pending = PendingPrediction(scheduled.unbind());
            let wrapped =
                asyncio.call_method("wrap_future", (pending.0.bind(py),), Some(&kwargs))?;
            let future = into_future_with_locals(&locals, wrapped)?;
            Ok::<_, PyErr>((pending, future))
        });
        let output = match invoke {
            Ok((_pending, future)) => future.await,
            Err(err) => Err(err),
        };
        Python::attach(|py| {
            let data = output.map_err(|err| {
                let message = err.value(py).to_string();
                if err.is_instance_of::<PyValueError>(py) {
                    InferenceError::Invalid(message)
                } else {
                    err.print(py);
                    InferenceError::Failed(message)
                }
            })?;
            let bytes = data
                .bind(py)
                .cast::<PyBytes>()
                .map_err(|err| InferenceError::Failed(err.to_string()))?;
            serde_json::from_slice(bytes.as_bytes())
                .map_err(|err| InferenceError::Failed(err.to_string()))
        })
    }
}

impl WorldModel for Worker {
    fn model_name(&self) -> Option<&str> {
        self.name.as_deref()
    }
    async fn predict(
        &self,
        observation: Value,
        action: Value,
        session: &str,
        reset: bool,
    ) -> Result<Value, InferenceError> {
        let input = serde_json::to_vec(&(observation, action))
            .map_err(|err| InferenceError::Invalid(err.to_string()))?;
        self.predict_object(
            Python::attach(|py| PyBytes::new(py, &input).into_any().unbind()),
            session,
            reset,
        )
        .await
    }

    async fn release(&self, session: &str) {
        let call = Python::attach(|py| {
            let locals = aio::get_current_locals(py)?;
            let fut = self
                .adapter
                .bind(py)
                .call_method1("_release_rollout", (session,))?;
            into_future_with_locals(&locals, fut)
        });
        let result = match call {
            Ok(fut) => fut.await,
            Err(err) => Err(err),
        };
        if let Err(err) = result {
            Python::attach(|py| err.print(py));
        }
    }
}

#[pyclass]
pub struct RolloutService(Arc<Rollouts<Worker>>);

#[pymethods]
impl RolloutService {
    #[new]
    #[pyo3(signature=(adapter, model=None, capacity=64))]
    fn new(adapter: Py<PyAny>, model: Option<String>, capacity: usize) -> Self {
        Self(Arc::new(Rollouts::new(
            Some(Worker {
                adapter,
                name: model,
            }),
            capacity,
        )))
    }

    #[pyo3(signature=(operation, session, body=None))]
    fn request<'py>(
        &self,
        py: Python<'py>,
        operation: String,
        session: String,
        body: Option<Vec<u8>>,
    ) -> PyResult<Bound<'py, PyAny>> {
        let service = Arc::clone(&self.0);
        aio::future_into_py(py, async move {
            let body = body.as_deref().unwrap_or_default();
            let reply = match operation.as_str() {
                "create" => service.create(
                    serde_json::from_slice(body)
                        .map_err(|err| PyValueError::new_err(err.to_string()))?,
                ),
                "status" => service.status(&session).await,
                "reset" => service.reset(&session).await,
                "close" => service.close(&session).await,
                _ => return Err(PyValueError::new_err("unknown rollout operation")),
            }
            .unwrap_or_else(|err| err);
            let data = serde_json::to_vec(&reply.1)
                .map_err(|err| PyValueError::new_err(err.to_string()))?;
            Ok((
                reply.0.as_u16(),
                Python::attach(|py| PyBytes::new(py, &data).unbind()),
            ))
        })
    }
    fn step<'py>(
        &self,
        py: Python<'py>,
        session: String,
        step_id: vllm_omni::rollout::StepId,
        contextual: bool,
        request: Py<PyAny>,
    ) -> PyResult<Bound<'py, PyAny>> {
        let service = Arc::clone(&self.0);
        aio::future_into_py(py, async move {
            let worker = service.model.as_ref().expect("Python service has a model");
            let reply = service
                .step_with(&session, step_id, contextual, |id, reset| async move {
                    worker.predict_object(request, &id, reset).await
                })
                .await
                .unwrap_or_else(|err| err);
            let data = serde_json::to_vec(&reply.1)
                .map_err(|err| PyValueError::new_err(err.to_string()))?;
            Ok(Python::attach(|py| PyBytes::new(py, &data).unbind()))
        })
    }
}

use vllm_omni::serving::motubrain::CancellationToken;

async fn on_engine_loop(
    State((locals, shutdown)): State<(TaskLocals, CancellationToken)>,
    req: Request,
    next: Next,
) -> Response {
    tokio::select! {
        biased;
        _ = shutdown.cancelled() => axum::http::StatusCode::SERVICE_UNAVAILABLE.into_response(),
        response = aio::scope(locals, next.run(req)) => response,
    }
}

pub fn routes(
    service: Option<&RolloutService>,
    locals: TaskLocals,
    shutdown: CancellationToken,
) -> Router {
    let service = match service {
        Some(s) => s.0.clone(),
        None => Arc::new(Rollouts::new(None, 64)),
    };
    rollout::routes(service).layer(from_fn_with_state((locals, shutdown), on_engine_loop))
}
