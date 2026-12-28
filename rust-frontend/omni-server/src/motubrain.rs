// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

//! Binary Motubrain sessions. The model adapter owns tensor conversion,
//! sampling defaults and inference. Transport state is private to each socket.
use axum::extract::ws::{Message, WebSocket, WebSocketUpgrade};
use axum::extract::State;
use axum::response::Response;
use axum::routing::any;
use axum::Router;
pub use rmpv::Value;
use std::collections::VecDeque;
use std::future::Future;
use std::io::Cursor;
use std::sync::Arc;
pub use tokio_util::sync::CancellationToken;

const MAX_REQUEST: usize = 64 * 1024 * 1024;
const SESSION_HISTORY: usize = 1024;

pub type Observation = Vec<(Value, Value)>;

pub enum InferenceError {
    Invalid(String),
    Failed,
}

pub trait RobotPolicy: Send + Sync + 'static {
    /// Deployment metadata advertised at the start of each connection.
    fn metadata(&self) -> Option<Value>;
    fn infer(
        &self,
        observation: Observation,
        session_id: &str,
        reset: bool,
    ) -> impl Future<Output = Result<Value, InferenceError>> + Send;
}

pub fn routes<P: RobotPolicy>(policy: Arc<P>) -> Router {
    routes_with_shutdown(policy, CancellationToken::new())
}

/// Close upgraded connections when the embedding server stops accepting requests.
pub fn routes_with_shutdown<P: RobotPolicy>(policy: Arc<P>, shutdown: CancellationToken) -> Router {
    Router::new()
        .route("/v1/realtime/robot/motubrain2", any(upgrade::<P>))
        .with_state((policy, shutdown))
}

async fn upgrade<P: RobotPolicy>(
    State((policy, shutdown)): State<(Arc<P>, CancellationToken)>,
    ws: WebSocketUpgrade,
) -> Response {
    ws.max_message_size(MAX_REQUEST)
        .max_frame_size(MAX_REQUEST)
        .on_upgrade(move |socket| async move {
            tokio::select! {
                _ = shutdown.cancelled() => (),
                _ = session(socket, policy) => (),
            }
        })
}

fn envelope(key: &str, value: &str) -> Value {
    Value::Map(vec![(key.into(), value.into())])
}

fn error(message: &str) -> Value {
    Value::Map(vec![
        ("type".into(), "error".into()),
        ("message".into(), message.into()),
    ])
}

async fn send(socket: &mut WebSocket, value: Value) -> Result<(), ()> {
    let mut bytes = Vec::new();
    rmpv::encode::write_value(&mut bytes, &value).map_err(|_| ())?;
    socket
        .send(Message::Binary(bytes.into()))
        .await
        .map_err(|_| ())
}

pub struct Session {
    current: String,
    seen: VecDeque<String>,
}

impl Default for Session {
    fn default() -> Self {
        Self {
            current: "default".into(),
            seen: VecDeque::new(),
        }
    }
}

impl Session {
    pub async fn handle<P: RobotPolicy>(&mut self, data: &[u8], policy: &P) -> Value {
        let mut cursor = Cursor::new(data);
        let value = match rmpv::decode::read_value(&mut cursor) {
            Ok(value) if cursor.position() as usize == data.len() => value,
            _ => return error("Invalid MessagePack observation"),
        };
        let Value::Map(mut obs) = value else {
            return error("Expected a robot observation mapping");
        };
        let endpoint = obs
            .iter()
            .position(|(k, _)| k.as_str() == Some("endpoint"))
            .map(|i| obs.remove(i).1)
            .unwrap_or_else(|| "infer".into());
        match endpoint.as_str() {
            Some("reset") => {
                *self = Self::default();
                envelope("status", "reset successful")
            }
            Some("infer") => {
                if let Some((_, id)) = obs.iter().find(|(k, _)| k.as_str() == Some("session_id")) {
                    if let Some(id) = id.as_str().filter(|s| !s.is_empty()) {
                        self.current = id.to_owned();
                    } else if let Some(id) = id.as_i64().filter(|i| *i != 0) {
                        self.current = id.to_string();
                    }
                }
                let previous = self.seen.iter().position(|id| id == &self.current);
                match policy.infer(obs, &self.current, previous.is_none()).await {
                    Ok(reply) => {
                        if let Some(index) = previous {
                            self.seen.remove(index);
                        } else if self.seen.len() == SESSION_HISTORY {
                            self.seen.pop_front();
                        }
                        self.seen.push_back(self.current.clone());
                        reply
                    }
                    Err(InferenceError::Invalid(message)) => error(&message),
                    Err(InferenceError::Failed) => error("Invalid request or inference failed"),
                }
            }
            _ => error("Unknown robot endpoint"),
        }
    }

    pub async fn frame<P: RobotPolicy>(&mut self, binary: Option<&[u8]>, policy: &P) -> Value {
        match binary {
            Some(data) if data.len() <= MAX_REQUEST => self.handle(data, policy).await,
            _ => error("Expected a binary robot observation of at most 64 MiB"),
        }
    }
}

async fn session<P: RobotPolicy>(mut socket: WebSocket, policy: Arc<P>) {
    let Some(metadata) = policy.metadata() else {
        let _ = send(&mut socket, error("Motubrain robot metadata unavailable")).await;
        let _ = socket.send(Message::Close(None)).await;
        return;
    };
    if send(&mut socket, metadata).await.is_err() {
        return;
    }
    let mut state = Session::default();
    while let Some(Ok(frame)) = socket.recv().await {
        let reply = match frame {
            Message::Binary(data) => state.frame(Some(&data), policy.as_ref()).await,
            Message::Text(_) => state.frame(None, policy.as_ref()).await,
            Message::Close(_) => return,
            Message::Ping(_) | Message::Pong(_) => continue,
        };
        if send(&mut socket, reply).await.is_err() {
            return;
        }
    }
}
