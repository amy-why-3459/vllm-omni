// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

//! Frontend subscriber for the existing coordinator's JSON replica snapshots.

use arc_swap::ArcSwap;
use serde::Deserialize;
use std::io;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex};
use std::thread::{self, JoinHandle};
use std::time::Duration;

#[derive(Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum Status {
    Up,
    Down,
    Error,
}

#[derive(Deserialize)]
pub struct Replica {
    pub input_addr: String,
    pub output_addr: String,
    pub stage_id: i64,
    pub status: Status,
    pub queue_length: i64,
    pub last_heartbeat: f64,
    pub registered_at: f64,
}

#[derive(Default, Deserialize)]
pub struct Snapshot {
    pub replicas: Vec<Replica>,
    pub timestamp: f64,
}

pub struct Client {
    latest: Arc<ArcSwap<Snapshot>>,
    stop: Arc<AtomicBool>,
    worker: Mutex<Option<JoinHandle<()>>>,
}

fn subscribe(endpoint: &str) -> zmq::Result<zmq::Socket> {
    let socket = zmq::Context::new().socket(zmq::SUB)?;
    socket.set_linger(0)?;
    socket.set_rcvtimeo(100)?;
    socket.set_subscribe(b"")?;
    socket.connect(endpoint)?;
    Ok(socket)
}

impl Client {
    pub fn connect(endpoint: &str) -> io::Result<Self> {
        let endpoint = endpoint.to_owned();
        let mut socket = Some(subscribe(&endpoint)?);

        let latest = Arc::new(ArcSwap::from_pointee(Snapshot::default()));
        let stop = Arc::new(AtomicBool::new(false));
        let receiver_cache = Arc::clone(&latest);
        let receiver_stop = Arc::clone(&stop);
        let worker = thread::Builder::new()
            .name("coord-client".into())
            .spawn(move || {
                while !receiver_stop.load(Ordering::Acquire) {
                    let Some(subscriber) = &socket else {
                        thread::park_timeout(Duration::from_millis(100));
                        socket = subscribe(&endpoint).ok();
                        continue;
                    };
                    match subscriber.recv_msg(0) {
                        Ok(bytes) => {
                            if let Ok(snapshot) = serde_json::from_slice(&bytes) {
                                receiver_cache.store(Arc::new(snapshot));
                            }
                        }
                        Err(zmq::Error::EAGAIN | zmq::Error::EINTR) => continue,
                        Err(_) => socket = None,
                    }
                }
            })?;
        Ok(Self {
            latest,
            stop,
            worker: Mutex::new(Some(worker)),
        })
    }

    pub fn snapshot(&self) -> Arc<Snapshot> {
        self.latest.load_full()
    }

    pub fn close(&self) -> io::Result<()> {
        let worker = self
            .worker
            .lock()
            .map_err(|_| io::Error::other("coordinator receiver lock poisoned"))?
            .take()
            .ok_or_else(|| io::Error::other("Client already closed"))?;
        self.stop.store(true, Ordering::Release);
        worker.thread().unpark();
        worker
            .join()
            .map_err(|_| io::Error::other("coordinator receiver panicked"))
    }
}

impl Drop for Client {
    fn drop(&mut self) {
        let _ = self.close();
    }
}
