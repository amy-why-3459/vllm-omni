// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

//! Per-session serialization for stateful world-model inference.

pub use num_bigint::BigUint as StepId;
use std::collections::VecDeque;
use std::sync::{Arc, Mutex};
use tokio::sync::{Mutex as AsyncMutex, OwnedMutexGuard};

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum Error {
    NotFound,
    Closed,
    Capacity,
    Duplicate,
    AlreadyCommitted,
    OutOfOrder,
}

#[derive(Clone, Debug, Default, Eq, PartialEq)]
pub struct Status {
    pub committed_step: Option<StepId>,
    pub closed: bool,
}

struct Entry {
    id: String,
    state: Arc<AsyncMutex<Status>>,
}

/// Bounded session directory, with least-recently-used closed entries evicted
/// on admission. Different sessions can run inference concurrently.
pub struct Sessions {
    capacity: usize,
    entries: Mutex<VecDeque<Entry>>,
}

impl Sessions {
    pub fn new(capacity: usize) -> Self {
        Self {
            capacity,
            entries: Mutex::new(VecDeque::new()),
        }
    }

    pub fn create(&self, id: String) -> Result<(), Error> {
        let mut entries = self.entries.lock().expect("rollout directory poisoned");
        if entries.iter().any(|entry| entry.id == id) {
            return Err(Error::Duplicate);
        }
        if entries.len() >= self.capacity {
            let closed = entries
                .iter()
                .position(|entry| entry.state.try_lock().is_ok_and(|s| s.closed));
            entries.remove(closed.ok_or(Error::Capacity)?);
        }
        entries.push_back(Entry {
            id,
            state: Arc::default(),
        });
        Ok(())
    }

    async fn lock(&self, id: &str) -> Result<OwnedMutexGuard<Status>, Error> {
        let state = {
            let mut entries = self.entries.lock().expect("rollout directory poisoned");
            let index = entries
                .iter()
                .position(|entry| entry.id == id)
                .ok_or(Error::NotFound)?;
            let entry = entries.remove(index).expect("located session");
            let state = Arc::clone(&entry.state);
            entries.push_back(entry);
            state
        };
        Ok(state.lock_owned().await)
    }

    pub async fn status(&self, id: &str) -> Result<Status, Error> {
        Ok(self.lock(id).await?.clone())
    }

    pub async fn reset_guard(&self, id: &str) -> Result<SessionLease, Error> {
        let mut state = self.lock(id).await?;
        if state.closed {
            return Err(Error::Closed);
        }
        state.committed_step = None;
        Ok(SessionLease { _state: state })
    }

    pub async fn close_guard(&self, id: &str) -> Result<SessionLease, Error> {
        let mut state = self.lock(id).await?;
        state.closed = true;
        Ok(SessionLease { _state: state })
    }

    pub async fn begin(&self, id: &str, step: StepId, contextual: bool) -> Result<Step, StepError> {
        let state = self.lock(id).await.map_err(|kind| StepError {
            kind,
            status: Status::default(),
        })?;
        let failure = if state.closed {
            Some(Error::Closed)
        } else if contextual
            && state
                .committed_step
                .as_ref()
                .is_some_and(|last| &step <= last)
        {
            Some(Error::AlreadyCommitted)
        } else if contextual
            && step
                != state
                    .committed_step
                    .as_ref()
                    .map_or_else(StepId::default, |last| last + 1u8)
        {
            Some(Error::OutOfOrder)
        } else {
            None
        };
        if let Some(kind) = failure {
            return Err(StepError {
                kind,
                status: state.clone(),
            });
        }
        Ok(Step {
            state,
            step,
            contextual,
        })
    }
}

#[derive(Debug)]
pub struct StepError {
    pub kind: Error,
    pub status: Status,
}

/// Prevent subsequent operations from overtaking a worker cache release.
pub struct SessionLease {
    _state: OwnedMutexGuard<Status>,
}

/// Holds exclusive use of one session until inference ends. Dropping it on a
/// backend error or cancellation leaves the last committed step intact.
pub struct Step {
    state: OwnedMutexGuard<Status>,
    step: StepId,
    contextual: bool,
}

impl Step {
    pub fn reset_worker(&self) -> bool {
        !self.contextual || self.state.committed_step.is_none()
    }
    pub fn status(&self) -> Status {
        self.state.clone()
    }
    pub fn commit(mut self) -> Status {
        if self.contextual {
            self.state.committed_step = Some(self.step);
        }
        self.state.clone()
    }
}
