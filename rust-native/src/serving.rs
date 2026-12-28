// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

use std::io::Cursor;
use std::net::{Ipv4Addr, TcpListener};
use std::sync::Arc;

use axum::extract::{Request, State};
use axum::http::{
    header::{AUTHORIZATION, CONTENT_TYPE},
    StatusCode,
};
use axum::middleware::{from_fn_with_state, Next};
use axum::response::{IntoResponse, Response};
use pyo3::exceptions::{PyRuntimeError, PyValueError};
use pyo3::prelude::*;
use pyo3::types::PyBytes;
use pyo3_async_runtimes::{into_future_with_locals, tokio as aio, TaskLocals};
use subtle::ConstantTimeEq;
use vllm_omni::serving::motubrain::{self, InferenceError, Observation, RobotPolicy, Value};
use vllm_omni::serving::{management_routes, EngineHealth, Management, RuntimeError};

struct PythonRuntime {
    backend: Py<PyAny>,
    locals: TaskLocals,
    metadata: Option<Value>,
}

/// The ASGI compatibility entrypoint and the Axum listener drive the same
/// binary session protocol. Only model execution returns to Python.
#[pyclass]
pub struct RobotSession {
    state: Arc<tokio::sync::Mutex<motubrain::Session>>,
    runtime: Arc<PythonRuntime>,
}

#[pymethods]
impl RobotSession {
    #[new]
    fn new(py: Python<'_>, backend: Py<PyAny>) -> PyResult<Self> {
        Ok(Self {
            state: Arc::default(),
            runtime: Arc::new(PythonRuntime {
                backend,
                locals: aio::get_current_locals(py)?,
                metadata: None,
            }),
        })
    }

    fn reply<'py>(
        &self,
        py: Python<'py>,
        binary: Option<Py<PyBytes>>,
    ) -> PyResult<Bound<'py, PyAny>> {
        let state = self.state.clone();
        let runtime = self.runtime.clone();
        aio::future_into_py(py, async move {
            let mut state = state.lock().await;
            let data = binary
                .as_ref()
                .map(|bytes| Python::attach(|py| bytes.as_bytes(py)));
            let value = state.frame(data, runtime.as_ref()).await;
            let mut bytes = Vec::new();
            rmpv::encode::write_value(&mut bytes, &value)
                .map_err(|err| PyRuntimeError::new_err(err.to_string()))?;
            Ok(Python::attach(|py| PyBytes::new(py, &bytes).unbind()))
        })
    }
}

async fn authorize(State(expected): State<Arc<[u8]>>, request: Request, next: Next) -> Response {
    let mut headers = request.headers().get_all(AUTHORIZATION).iter();
    let authorized = headers
        .next()
        .is_some_and(|value| bool::from(expected.as_ref().ct_eq(value.as_bytes())))
        && headers.next().is_none();
    if authorized {
        next.run(request).await
    } else {
        StatusCode::UNAUTHORIZED.into_response()
    }
}

impl PythonRuntime {
    async fn query(&self, name: &str) -> PyResult<Py<PyAny>> {
        Python::attach(|py| {
            into_future_with_locals(
                &self.locals,
                self.backend.bind(py).call_method1("dispatch", (name,))?,
            )
        })?
        .await
    }
}

fn runtime_error(err: PyErr) -> RuntimeError {
    Python::attach(|py| err.print(py));
    RuntimeError
}

impl PythonRuntime {
    async fn fetch_health(&self) -> PyResult<EngineHealth> {
        let result = self.query("health").await?;
        Python::attach(|py| match result.bind(py).extract::<Option<bool>>()? {
            Some(true) => Ok(EngineHealth::Ready),
            Some(false) => Ok(EngineHealth::Dead),
            None => Ok(EngineHealth::Uninitialized),
        })
    }

    async fn fetch_model_list(&self) -> PyResult<Py<PyBytes>> {
        let result = self.query("models_json").await?;
        Python::attach(|py| Ok(result.into_bound(py).cast_into::<PyBytes>()?.unbind()))
    }
}

impl Management for PythonRuntime {
    async fn health(&self) -> Result<EngineHealth, RuntimeError> {
        self.fetch_health().await.map_err(runtime_error)
    }

    async fn models(&self) -> Result<Vec<serde_json::Value>, RuntimeError> {
        let body = self.fetch_model_list().await.map_err(runtime_error)?;
        Python::attach(|py| {
            let mut listing: serde_json::Value =
                serde_json::from_slice(body.as_bytes(py)).map_err(|_| RuntimeError)?;
            serde_json::from_value(listing["data"].take()).map_err(|_| RuntimeError)
        })
    }

    async fn model_response(&self) -> Result<Response, RuntimeError> {
        let body = self.fetch_model_list().await.map_err(runtime_error)?;
        let bytes = Python::attach(|py| body.as_bytes(py).to_vec());
        Ok(([(CONTENT_TYPE, "application/json")], bytes).into_response())
    }
}

#[pyfunction]
pub fn management_reply<'py>(
    py: Python<'py>,
    backend: Py<PyAny>,
    health: bool,
) -> PyResult<Bound<'py, PyAny>> {
    let runtime = PythonRuntime {
        backend,
        locals: aio::get_current_locals(py)?,
        metadata: None,
    };
    aio::future_into_py(py, async move {
        if !health {
            return Ok((StatusCode::OK.as_u16(), runtime.fetch_model_list().await?));
        }
        let (code, body) = vllm_omni::serving::health_response(runtime.fetch_health().await?);
        let bytes =
            serde_json::to_vec(&body).map_err(|err| PyValueError::new_err(err.to_string()))?;
        Ok((
            code.as_u16(),
            Python::attach(|py| PyBytes::new(py, &bytes).unbind()),
        ))
    })
}

impl RobotPolicy for PythonRuntime {
    fn metadata(&self) -> Option<Value> {
        self.metadata.clone()
    }

    async fn infer(
        &self,
        observation: Observation,
        session_id: &str,
        reset: bool,
    ) -> Result<Value, InferenceError> {
        let mut packed = Vec::new();
        rmpv::encode::write_value(&mut packed, &Value::Map(observation))
            .map_err(|_| InferenceError::Failed)?;
        let invoke = Python::attach(|py| {
            let call = self.backend.bind(py).call_method1(
                "dispatch",
                ("infer", PyBytes::new(py, &packed), session_id, reset),
            )?;
            into_future_with_locals(&self.locals, call)
        });
        let result = match invoke {
            Ok(future) => future.await,
            Err(err) => Err(err),
        };
        Python::attach(|py| {
            let result = result.map_err(|err| {
                if err.is_instance_of::<PyValueError>(py) {
                    InferenceError::Invalid(err.value(py).to_string())
                } else {
                    err.print(py);
                    InferenceError::Failed
                }
            })?;
            let bytes = result
                .bind(py)
                .cast::<PyBytes>()
                .map_err(|_| InferenceError::Failed)?;
            rmpv::decode::read_value(&mut Cursor::new(bytes.as_bytes()))
                .map_err(|_| InferenceError::Failed)
        })
    }
}

/// Bind before returning the awaitable, allowing the caller to observe startup
/// errors immediately. Bind the same port for HTTP and WebSocket upgrades.
#[pyfunction]
#[pyo3(signature = (token, backend, stopping, robot_enabled, metadata=None, rollouts=None))]
pub fn serve_local<'py>(
    py: Python<'py>,
    token: &str,
    backend: Py<PyAny>,
    stopping: &Bound<'py, PyAny>,
    robot_enabled: bool,
    metadata: Option<&[u8]>,
    rollouts: Option<&crate::rollout::RolloutService>,
) -> PyResult<(u16, Bound<'py, PyAny>)> {
    if token.is_empty()
        || !token
            .bytes()
            .all(|b| b.is_ascii_alphanumeric() || matches!(b, b'-' | b'_'))
    {
        return Err(PyValueError::new_err("expected a URL-safe bearer token"));
    }
    let listener = TcpListener::bind((Ipv4Addr::LOCALHOST, 0))?;
    let port = listener.local_addr()?.port();
    listener.set_nonblocking(true)?;
    let metadata = metadata
        .map(|bytes| rmpv::decode::read_value(&mut Cursor::new(bytes)))
        .transpose()
        .map_err(|err| PyValueError::new_err(err.to_string()))?;
    let locals = aio::get_current_locals(py)?;
    let stopped = into_future_with_locals(&locals, stopping.call_method0("wait")?)?;
    let shutdown = motubrain::CancellationToken::new();
    let rollout_routes = crate::rollout::routes(rollouts, locals.clone(), shutdown.clone());
    let state = Arc::new(PythonRuntime {
        backend,
        locals,
        metadata,
    });
    let mut app = management_routes(state.clone()).merge(rollout_routes);
    if robot_enabled {
        app = app.merge(motubrain::routes_with_shutdown(state, shutdown.clone()));
    }
    let expected: Arc<[u8]> = format!("Bearer {token}").into_bytes().into();
    let app = app.layer(from_fn_with_state(expected, authorize));
    let server = aio::future_into_py(py, async move {
        let listener = tokio::net::TcpListener::from_std(listener)?;
        axum::serve(listener, app)
            .with_graceful_shutdown(async move {
                let _ = stopped.await;
                shutdown.cancel();
            })
            .await
            .map_err(|err| PyRuntimeError::new_err(err.to_string()))
    })?;
    Ok((port, server))
}
