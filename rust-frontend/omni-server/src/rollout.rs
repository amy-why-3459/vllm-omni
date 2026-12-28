// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

//! World-model rollout HTTP API and in-process session operations.
use axum::{
    extract::{DefaultBodyLimit, Path, State},
    http::StatusCode,
    response::{IntoResponse, Response},
    routing::{get, post},
    Json, Router,
};
use omni_orchestrator::rollout::{Error, Sessions, Status, StepId};
use serde::Deserialize;
use serde_json::{json, Value};
use std::future::Future;
use std::sync::Arc;
use std::time::{Instant, SystemTime, UNIX_EPOCH};
use uuid::Uuid;

#[derive(Debug)]
pub enum InferenceError {
    Invalid(String),
    Failed(String),
}

/// Model-specific observation conversion and execution live in the worker.
pub trait WorldModel: Send + Sync + 'static {
    fn model_name(&self) -> Option<&str>;
    fn predict(
        &self,
        observation: Value,
        action: Value,
        session: &str,
        reset: bool,
    ) -> impl Future<Output = Result<Value, InferenceError>> + Send;
    fn release(&self, session: &str) -> impl Future<Output = ()> + Send;
}

#[derive(Deserialize)]
pub struct CreateRequest {
    pub model: String,
    #[serde(default)]
    pub mode: Mode,
}

#[derive(Deserialize, Default)]
#[serde(rename_all = "snake_case")]
pub enum Mode {
    #[default]
    WorldModelEnv,
}

#[derive(Deserialize)]
pub struct StepRequest {
    #[serde(deserialize_with = "deserialize_step_id")]
    pub step_id: StepId,
    pub observation: serde_json::Map<String, Value>,
    pub action: serde_json::Map<String, Value>,
    #[serde(default = "context_by_default")]
    pub use_session_context: bool,
}
fn deserialize_step_id<'de, D: serde::Deserializer<'de>>(
    deserializer: D,
) -> Result<StepId, D::Error> {
    let num = serde_json::Number::deserialize(deserializer)?;
    num.to_string().parse().map_err(serde::de::Error::custom)
}

fn context_by_default() -> bool {
    true
}

pub struct Reply(pub StatusCode, pub Value);
impl IntoResponse for Reply {
    fn into_response(self) -> Response {
        (self.0, Json(self.1)).into_response()
    }
}
fn detail(status: StatusCode, message: String) -> Reply {
    Reply(status, json!({"detail": message}))
}

fn lookup_error(error: Error, id: &str) -> Reply {
    match error {
        Error::Closed => detail(StatusCode::GONE, format!("Session '{id}' is closed.")),
        _ => detail(StatusCode::NOT_FOUND, format!("Session '{id}' not found.")),
    }
}

pub struct Rollouts<M> {
    pub model: Option<M>,
    sessions: Sessions,
    capacity: usize,
}
impl<M: WorldModel> Rollouts<M> {
    pub fn new(model: Option<M>, capacity: usize) -> Self {
        Self {
            model,
            sessions: Sessions::new(capacity),
            capacity,
        }
    }
    fn worker(&self) -> Result<&M, Reply> {
        self.model.as_ref().ok_or_else(|| {
            detail(
                StatusCode::NOT_IMPLEMENTED,
                "RL rollout serving not available for this model.".into(),
            )
        })
    }
    pub fn create(&self, req: CreateRequest) -> Result<Reply, Reply> {
        let worker = self.worker()?;
        if let Some(name) = worker.model_name() {
            if name != req.model
                && !(req.model.eq_ignore_ascii_case("dreamzero")
                    && name.to_lowercase().contains("dreamzero"))
            {
                return Err(detail(
                    StatusCode::BAD_REQUEST,
                    format!(
                        "Requested rollout model '{}' does not match served model '{}'.",
                        req.model, name
                    ),
                ));
            }
        }
        let id = Uuid::new_v4().simple().to_string();
        self.sessions.create(id.clone()).map_err(|_| {
            detail(
                StatusCode::SERVICE_UNAVAILABLE,
                format!(
                    "Maximum active rollout sessions reached: {}.",
                    self.capacity
                ),
            )
        })?;
        let created = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .unwrap_or_default()
            .as_secs_f64();
        Ok(Reply(
            StatusCode::OK,
            json!({"session_id":id,"mode":"world_model_env","created_at":created}),
        ))
    }
    pub async fn status(&self, id: &str) -> Result<Reply, Reply> {
        self.worker()?;
        let state = self
            .sessions
            .status(id)
            .await
            .map_err(|e| lookup_error(e, id))?;
        let (step, length) = counters(&state);
        Ok(Reply(
            StatusCode::OK,
            json!({"session_id":id,"committed_step_id":step,"context_length":length,"closed":state.closed}),
        ))
    }
    pub async fn reset(&self, id: &str) -> Result<Reply, Reply> {
        let worker = self.worker()?;
        let guard = self
            .sessions
            .reset_guard(id)
            .await
            .map_err(|e| lookup_error(e, id))?;
        worker.release(id).await;
        drop(guard);
        Ok(Reply(
            StatusCode::OK,
            json!({"session_id":id,"committed_step_id":-1}),
        ))
    }
    pub async fn close(&self, id: &str) -> Result<Reply, Reply> {
        let worker = self.worker()?;
        let guard = self
            .sessions
            .close_guard(id)
            .await
            .map_err(|e| lookup_error(e, id))?;
        worker.release(id).await;
        worker.release(&format!("{id}:stateless")).await;
        drop(guard);
        Ok(Reply(
            StatusCode::OK,
            json!({"session_id":id,"closed":true}),
        ))
    }
    pub async fn step(&self, id: &str, req: StepRequest) -> Result<Reply, Reply> {
        let worker = self.worker()?;
        self.step_with(
            id,
            req.step_id,
            req.use_session_context,
            |engine_id, reset| async move {
                worker
                    .predict(req.observation.into(), req.action.into(), &engine_id, reset)
                    .await
            },
        )
        .await
    }

    /// Advance a session with a worker that retains its input in-process.
    pub async fn step_with<F, R>(
        &self,
        id: &str,
        step: StepId,
        contextual: bool,
        predict: F,
    ) -> Result<Reply, Reply>
    where
        F: FnOnce(String, bool) -> R,
        R: Future<Output = Result<Value, InferenceError>>,
    {
        let guard = match self.sessions.begin(id, step.clone(), contextual).await {
            Ok(guard) => guard,
            Err(e) => {
                let (status, code, message) = match e.kind {
                    Error::NotFound => (
                        StatusCode::NOT_FOUND,
                        "session_not_found",
                        format!("Session '{id}' does not exist."),
                    ),
                    Error::Closed => (
                        StatusCode::GONE,
                        "session_closed",
                        format!("Session '{id}' is closed."),
                    ),
                    Error::AlreadyCommitted => (
                        StatusCode::BAD_REQUEST,
                        "step_already_committed",
                        format!(
                            "Step {step} is already committed; highest committed step is {}.",
                            counters(&e.status).0
                        ),
                    ),
                    Error::OutOfOrder => (
                        StatusCode::BAD_REQUEST,
                        "step_out_of_order",
                        format!("Expected step_id {}, got {step}.", counters(&e.status).1),
                    ),
                    _ => unreachable!("admission error is returned only on create"),
                };
                let state = if e.kind == Error::Closed {
                    Status::default()
                } else {
                    e.status
                };
                return Ok(step_reply(
                    step,
                    state,
                    0.0,
                    None,
                    Some((status, code, message)),
                ));
            }
        };
        let start = Instant::now();
        let engine_id = if contextual {
            id.to_owned()
        } else {
            format!("{id}:stateless")
        };
        let result = predict(engine_id, guard.reset_worker()).await;
        let reply = match result {
            Ok(obs) => step_reply(
                step,
                guard.commit(),
                (start.elapsed().as_secs_f64() * 100000.0).round() / 100.0,
                Some(obs),
                None,
            ),
            Err(e) => {
                let diagnostic = match e {
                    InferenceError::Invalid(msg) => {
                        (StatusCode::BAD_REQUEST, "invalid_request", msg)
                    }
                    InferenceError::Failed(msg) => (StatusCode::OK, "inference_error", msg),
                };
                step_reply(step, guard.status(), 0.0, None, Some(diagnostic))
            }
        };
        Ok(reply)
    }
}

fn json_number(value: &StepId) -> serde_json::Number {
    value
        .to_string()
        .parse()
        .expect("unsigned integer is valid JSON")
}

fn counters(status: &Status) -> (serde_json::Number, serde_json::Number) {
    match status.committed_step.as_ref() {
        Some(step) => (json_number(step), json_number(&(step + 1u8))),
        None => ((-1).into(), 0.into()),
    }
}

fn step_reply(
    step: StepId,
    state: Status,
    latency: f64,
    next: Option<Value>,
    error: Option<(StatusCode, &str, String)>,
) -> Reply {
    let (committed, length) = counters(&state);
    let success = error.is_none();
    let status = error.as_ref().map_or(StatusCode::OK, |e| e.0);
    let step = json_number(&step);
    let diagnostic = error.map(|(_,code,message)| json!({"code":code,"message":message,"step_id":step,"committed_step_id":committed}));
    Reply(
        status,
        json!({"step_id":step,"next_observation":next,"error":diagnostic,
        "model_metadata":{"latency_ms":latency,"steps_generated":usize::from(success),"context_length":length,
        "committed_step_id":committed,"session_memory_bytes":null,"uncertainty":null}}),
    )
}

pub fn routes<M: WorldModel>(service: Arc<Rollouts<M>>) -> Router {
    Router::new()
        .route(
            "/v1/realtime/sessions",
            post(
                |State(s): State<Arc<Rollouts<M>>>, Json(req): Json<CreateRequest>| async move {
                    s.create(req)
                },
            ),
        )
        .route(
            "/v1/realtime/sessions/{id}/step",
            post(
                |State(s): State<Arc<Rollouts<M>>>,
                 Path(id): Path<String>,
                 Json(req): Json<StepRequest>| async move { s.step(&id, req).await },
            ),
        )
        .route(
            "/v1/realtime/sessions/{id}/status",
            get(
                |State(s): State<Arc<Rollouts<M>>>, Path(id): Path<String>| async move {
                    s.status(&id).await
                },
            ),
        )
        .route(
            "/v1/realtime/sessions/{id}/reset",
            post(
                |State(s): State<Arc<Rollouts<M>>>, Path(id): Path<String>| async move {
                    s.reset(&id).await
                },
            ),
        )
        .route(
            "/v1/realtime/sessions/{id}/close",
            post(
                |State(s): State<Arc<Rollouts<M>>>, Path(id): Path<String>| async move {
                    s.close(&id).await
                },
            ),
        )
        .layer(DefaultBodyLimit::disable())
        .with_state(service)
}
