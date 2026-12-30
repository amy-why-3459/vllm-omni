// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

//! Single-consumer dispatcher for ready stage output, membership updates and
//! shutdown. Producers may run on any worker thread.
use std::collections::VecDeque;
use std::sync::Mutex;
use std::time::{Duration, Instant};
use tokio::sync::Notify;

pub struct Tick<T> {
    pub stopped: bool,
    pub reconcile: bool,
    pub idle: bool,
    pub output: Option<T>,
    pub queued: usize,
}

struct State<T> {
    queue: VecDeque<T>,
    membership: bool,
    stopped: bool,
    deadline: Instant,
}

pub struct Dispatcher<T> {
    state: Mutex<State<T>>,
    interval: Duration,
    wake: Notify,
}

impl<T> Dispatcher<T> {
    pub fn new(interval: Duration) -> Self {
        Self {
            state: Mutex::new(State {
                queue: VecDeque::new(),
                membership: false,
                stopped: false,
                deadline: Instant::now() + interval,
            }),
            interval,
            wake: Notify::new(),
        }
    }

    pub fn push(&self, output: T) -> usize {
        let depth = {
            let mut state = self.state.lock().expect("dispatcher state poisoned");
            if !state.stopped {
                state.queue.push_back(output);
            }
            state.queue.len()
        };
        self.wake.notify_one();
        depth
    }

    pub fn membership_changed(&self) {
        self.state
            .lock()
            .expect("dispatcher state poisoned")
            .membership = true;
        self.wake.notify_one();
    }

    pub fn stop(&self) {
        self.state
            .lock()
            .expect("dispatcher state poisoned")
            .stopped = true;
        self.wake.notify_one();
    }

    /// Consume at most one output so new membership and shutdown events take
    /// priority even while a previous output awaited a slow stage handoff.
    pub fn poll(&self) -> Option<Tick<T>> {
        let mut state = self.state.lock().expect("dispatcher state poisoned");
        let now = Instant::now();
        let timer = now >= state.deadline;
        let membership = std::mem::take(&mut state.membership);
        let reconcile = membership || timer;
        if !state.stopped && !reconcile && state.queue.is_empty() {
            return None;
        }
        if reconcile {
            state.deadline = now + self.interval;
        }
        let output = if state.stopped {
            None
        } else {
            state.queue.pop_front()
        };
        Some(Tick {
            stopped: state.stopped,
            reconcile,
            idle: timer && !membership && output.is_none(),
            output,
            queued: state.queue.len(),
        })
    }

    /// Deadline for callers integrating the dispatcher with another executor.
    pub fn time_to_reconcile(&self) -> Duration {
        let state = self.state.lock().expect("dispatcher state poisoned");
        state.deadline.saturating_duration_since(Instant::now())
    }

    /// Wait without removing anything. Cancelling a waiting consumer cannot
    /// discard an output that arrived at the same time.
    pub async fn wait(&self) {
        let deadline = {
            let state = self.state.lock().expect("dispatcher state poisoned");
            if state.stopped || state.membership || !state.queue.is_empty() {
                return;
            }
            state.deadline
        };
        let _ = tokio::time::timeout_at(deadline.into(), self.wake.notified()).await;
    }
}
