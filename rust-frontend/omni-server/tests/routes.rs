// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

use axum::body::{to_bytes, Body};
use axum::http::{Request, StatusCode};
use futures_util::{SinkExt, StreamExt};
use omni_server::motubrain::{self, InferenceError, Observation, RobotPolicy, Value as MsgPack};
use omni_server::{management_routes, EngineHealth, Management, RuntimeError};
use serde_json::{json, Value};
use std::sync::Arc;
use tokio_tungstenite::{connect_async, tungstenite::Message};
use tower::ServiceExt;

struct Runtime(EngineHealth);

impl Management for Runtime {
    async fn health(&self) -> Result<EngineHealth, RuntimeError> {
        Ok(self.0)
    }

    async fn models(&self) -> Result<Vec<Value>, RuntimeError> {
        Ok(vec![
            json!({"object":"model","id":"test","root":"base","permission":[]}),
        ])
    }
}

#[tokio::test]
async fn http_contract() {
    for (state, status, payload) in [
        (
            EngineHealth::Ready,
            StatusCode::OK,
            json!({"status":"healthy"}),
        ),
        (
            EngineHealth::Dead,
            StatusCode::SERVICE_UNAVAILABLE,
            json!({"status":"unhealthy"}),
        ),
        (
            EngineHealth::Uninitialized,
            StatusCode::SERVICE_UNAVAILABLE,
            json!({"status":"unhealthy","reason":"No engine initialized"}),
        ),
    ] {
        let app = management_routes(Arc::new(Runtime(state)));
        for (path, code, body) in [
            ("/health", status, payload),
            (
                "/v1/models",
                StatusCode::OK,
                json!({"object":"list","data":[{"object":"model","id":"test","root":"base","permission":[]}]}),
            ),
        ] {
            let response = app
                .clone()
                .oneshot(Request::get(path).body(Body::empty()).unwrap())
                .await
                .unwrap();
            assert_eq!(response.status(), code);
            assert_eq!(response.headers()["content-type"], "application/json");
            let bytes = to_bytes(response.into_body(), 4096).await.unwrap();
            assert_eq!(serde_json::from_slice::<Value>(&bytes).unwrap(), body);
        }
    }
}

impl RobotPolicy for Runtime {
    fn metadata(&self) -> Option<MsgPack> {
        Some(MsgPack::Map(vec![("action_dim".into(), 4.into())]))
    }
    async fn infer(
        &self,
        observation: Observation,
        session_id: &str,
        reset: bool,
    ) -> Result<MsgPack, InferenceError> {
        assert!(observation
            .iter()
            .all(|(key, _)| key.as_str() != Some("endpoint")));
        Ok(MsgPack::Array(vec![session_id.into(), reset.into()]))
    }
}

fn binary(value: MsgPack) -> Message {
    let mut bytes = Vec::new();
    rmpv::encode::write_value(&mut bytes, &value).unwrap();
    Message::Binary(bytes.into())
}

#[tokio::test]
async fn websocket_handshake_inference_and_reset() {
    let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
    let addr = listener.local_addr().unwrap();
    let server = tokio::spawn(async move {
        axum::serve(
            listener,
            motubrain::routes(Arc::new(Runtime(EngineHealth::Ready))),
        )
        .await
        .unwrap();
    });
    let (mut socket, _) = connect_async(format!("ws://{addr}/v1/realtime/robot/motubrain2"))
        .await
        .unwrap();
    assert_eq!(
        socket.next().await.unwrap().unwrap(),
        binary(MsgPack::Map(vec![("action_dim".into(), 4.into())]))
    );
    let infer = MsgPack::Map(vec![("session_id".into(), "trial".into())]);
    let reset = MsgPack::Map(vec![("endpoint".into(), "reset".into())]);
    for (input, output) in [
        (
            infer.clone(),
            MsgPack::Array(vec!["trial".into(), true.into()]),
        ),
        (
            infer.clone(),
            MsgPack::Array(vec!["trial".into(), false.into()]),
        ),
        (
            reset,
            MsgPack::Map(vec![("status".into(), "reset successful".into())]),
        ),
        (infer, MsgPack::Array(vec!["trial".into(), true.into()])),
    ] {
        socket.send(binary(input)).await.unwrap();
        assert_eq!(socket.next().await.unwrap().unwrap(), binary(output));
    }
    socket.close(None).await.unwrap();
    server.abort();
}
