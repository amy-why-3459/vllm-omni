// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

//! The bounded replay journal for one duplex session. The caller serializes
//! admission against output invalidation before committing an entry.

use std::collections::VecDeque;

pub mod companions;
pub mod delivery;
pub mod dispatch;
pub mod forward;
pub mod graph;
pub mod pipeline;
pub mod rollout;
pub mod stage_call;

struct Entry<T> {
    sequence: u64,
    created: f64,
    bytes: usize,
    payload: T,
}

pub struct Journal<T> {
    entries: VecDeque<Entry<T>>,
    head: u64,
    dropped_through: u64,
    max_bytes: usize,
    retained: usize,
    ttl: f64,
    overflowed: bool,
}

#[derive(Debug, PartialEq, Eq)]
pub enum Error {
    Overflow,
    Gap,
    Future,
}

impl<T> Journal<T> {
    pub fn new(max_bytes: usize, ttl: f64) -> Self {
        Self {
            entries: VecDeque::new(),
            head: 0,
            dropped_through: 0,
            max_bytes,
            retained: 0,
            ttl,
            overflowed: false,
        }
    }

    pub fn head(&self) -> u64 {
        self.head
    }
    pub fn retained(&self) -> usize {
        self.retained
    }
    pub fn overflowed(&self) -> bool {
        self.overflowed
    }

    /// Append after admission-time pruning. Encoding can take time, so the
    /// entry's creation timestamp can be later than the pruning cutoff.
    pub fn record(&mut self, payload: T, bytes: usize, now: f64) -> Result<(), Error> {
        if self.overflowed {
            return Err(Error::Overflow);
        }
        if bytes > self.max_bytes - self.retained {
            self.overflowed = true;
            return Err(Error::Overflow);
        }
        self.head += 1;
        self.retained += bytes;
        self.entries.push_back(Entry {
            sequence: self.head,
            created: now,
            bytes,
            payload,
        });
        Ok(())
    }

    fn remove_while(&mut self, predicate: impl Fn(&Entry<T>) -> bool) -> usize {
        let before = self.entries.len();
        while self.entries.front().is_some_and(&predicate) {
            let entry = self.entries.pop_front().unwrap();
            self.dropped_through = entry.sequence;
            self.retained -= entry.bytes;
        }
        before - self.entries.len()
    }

    pub fn prune(&mut self, now: f64) -> usize {
        let cutoff = now - self.ttl;
        self.remove_while(|entry| entry.created <= cutoff)
    }

    pub fn acknowledge(&mut self, sequence: u64) -> Result<usize, Error> {
        if sequence > self.head {
            return Err(Error::Future);
        }
        Ok(self.remove_while(|entry| entry.sequence <= sequence))
    }

    pub fn replay_after(
        &mut self,
        sequence: u64,
        now: f64,
    ) -> Result<impl Iterator<Item = &T>, Error> {
        self.prune(now);
        if self.overflowed {
            return Err(Error::Overflow);
        }
        if sequence < self.dropped_through {
            return Err(Error::Gap);
        }
        if sequence > self.head {
            return Err(Error::Future);
        }
        Ok(self
            .entries
            .iter()
            .filter(move |entry| entry.sequence > sequence)
            .map(|entry| &entry.payload))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn duplicate_ack_and_expiry_preserve_replay_boundary() {
        let mut journal = Journal::new(10, 5.0);
        journal.record("a", 2, 0.0).unwrap();
        journal.record("b", 3, 1.0).unwrap();
        assert_eq!(journal.acknowledge(1), Ok(1));
        assert_eq!(journal.acknowledge(1), Ok(0));
        assert_eq!(
            journal
                .replay_after(1, 5.0)
                .unwrap()
                .copied()
                .collect::<Vec<_>>(),
            ["b"]
        );
        assert_eq!(journal.prune(6.0), 1);
        assert_eq!(journal.retained(), 0);
        assert!(matches!(journal.replay_after(1, 6.0), Err(Error::Gap)));
        assert_eq!(journal.acknowledge(3), Err(Error::Future));
    }

    #[test]
    fn overflow_retains_bytes_and_head_and_prevents_partial_replay() {
        let mut journal = Journal::new(3, 5.0);
        journal.record("a", 3, 0.0).unwrap();
        assert_eq!(journal.record("b", 1, 0.0), Err(Error::Overflow));
        assert_eq!((journal.retained(), journal.head()), (3, 1));
        assert!(matches!(journal.replay_after(0, 6.0), Err(Error::Overflow)));
        assert_eq!(journal.record("c", 1, 6.0), Err(Error::Overflow));
    }
}
