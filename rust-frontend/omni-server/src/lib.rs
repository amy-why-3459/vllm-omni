// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

//! Embeddable Omni routes. Merge these into the application's router before
//! applying its authentication, CORS and tracing layers. Register the robot
//! route only for deployments configured for Motubrain.

use axum::extract::State;
use axum::http::StatusCode;
use axum::response::{IntoResponse, Response};
use axum::routing::get;
use axum::{Json, Router};
use serde_json::{json, Value};
use std::future::Future;
use std::sync::Arc;

pub mod dispatch;
pub mod motubrain;
pub mod rollout;
pub mod speech;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum EngineHealth {
    Ready,
    Dead,
    Uninitialized,
}

/// Query the live engine on every call so worker failures and model changes
/// are visible without restarting the listener.
pub trait Management: Send + Sync + 'static {
    fn health(&self) -> impl Future<Output = Result<EngineHealth, RuntimeError>> + Send;
    /// The model cards in serving order, including backend-specific fields.
    fn models(&self) -> impl Future<Output = Result<Vec<Value>, RuntimeError>> + Send;

    fn model_response(&self) -> impl Future<Output = Result<Response, RuntimeError>> + Send {
        async { Ok(Json(json!({"object":"list","data":self.models().await?})).into_response()) }
    }
}

/// An unexpected backend failure. The runtime owns logging its diagnostics.
#[derive(Debug)]
pub struct RuntimeError;

impl IntoResponse for RuntimeError {
    fn into_response(self) -> Response {
        (StatusCode::INTERNAL_SERVER_ERROR, "Internal Server Error").into_response()
    }
}

pub fn management_routes<M: Management>(runtime: Arc<M>) -> Router {
    Router::new()
        .route("/health", get(health::<M>))
        .route("/v1/models", get(models::<M>))
        .with_state(runtime)
}

pub fn health_response(health: EngineHealth) -> (StatusCode, Value) {
    match health {
        EngineHealth::Ready => (StatusCode::OK, json!({"status":"healthy"})),
        EngineHealth::Dead => (
            StatusCode::SERVICE_UNAVAILABLE,
            json!({"status":"unhealthy"}),
        ),
        EngineHealth::Uninitialized => (
            StatusCode::SERVICE_UNAVAILABLE,
            json!({"status":"unhealthy","reason":"No engine initialized"}),
        ),
    }
}

async fn health<M: Management>(State(runtime): State<Arc<M>>) -> Result<Response, RuntimeError> {
    let (status, body) = health_response(runtime.health().await?);
    Ok((status, Json(body)).into_response())
}

async fn models<M: Management>(State(runtime): State<Arc<M>>) -> Result<Response, RuntimeError> {
    runtime.model_response().await
}
