// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

//! Completion-driven routing for a single request. Each admission gets its
//! own execution state. Streaming/prewarmed stages have a different contract.

use std::collections::{BTreeMap, BTreeSet, VecDeque};
use std::fmt;
use std::sync::Arc;

pub type StageId = u32;

#[derive(Debug, PartialEq, Eq)]
pub enum GraphError {
    DuplicateStage(StageId),
    UnknownStage(StageId),
    DuplicateInput { stage: StageId, input: StageId },
    Cycle,
    NotDispatched(StageId),
}

impl fmt::Display for GraphError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::DuplicateStage(id) => write!(f, "duplicate stage {id}"),
            Self::UnknownStage(id) => write!(f, "unknown stage {id}"),
            Self::DuplicateInput { stage, input } => {
                write!(f, "stage {stage} repeats input {input}")
            }
            Self::Cycle => f.write_str("stage graph contains a cycle"),
            Self::NotDispatched(id) => write!(f, "stage {id} has not been dispatched"),
        }
    }
}

impl std::error::Error for GraphError {}

#[derive(Debug)]
struct Edges {
    inputs: BTreeMap<StageId, Vec<StageId>>,
    consumers: BTreeMap<StageId, Vec<StageId>>,
}

/// Immutable stage topology, shared by requests. Stage IDs need not be dense.
#[derive(Clone, Debug)]
pub struct StageGraph(Arc<Edges>);

impl StageGraph {
    /// Input stage IDs in the order declared by the model pipeline.
    pub fn inputs(&self, stage: StageId) -> Result<&[StageId], GraphError> {
        self.0
            .inputs
            .get(&stage)
            .map(Vec::as_slice)
            .ok_or(GraphError::UnknownStage(stage))
    }

    pub fn new(
        stages: impl IntoIterator<Item = (StageId, Vec<StageId>)>,
    ) -> Result<Self, GraphError> {
        let mut inputs = BTreeMap::new();
        for (stage, sources) in stages {
            if inputs.insert(stage, sources).is_some() {
                return Err(GraphError::DuplicateStage(stage));
            }
        }
        let mut consumers = BTreeMap::<_, Vec<_>>::new();
        let mut counts = BTreeMap::new();
        let mut ready = VecDeque::new();
        for (&stage, sources) in &inputs {
            let mut seen = BTreeSet::new();
            for &source in sources {
                if !inputs.contains_key(&source) {
                    return Err(GraphError::UnknownStage(source));
                }
                if !seen.insert(source) {
                    return Err(GraphError::DuplicateInput {
                        stage,
                        input: source,
                    });
                }
                consumers.entry(source).or_default().push(stage);
            }
            counts.insert(stage, sources.len());
            if sources.is_empty() {
                ready.push_back(stage);
            }
        }
        let mut visited = 0;
        while let Some(stage) = ready.pop_front() {
            visited += 1;
            for child in consumers.get(&stage).into_iter().flatten() {
                let count = counts.get_mut(child).expect("registered consumer");
                *count -= 1;
                if *count == 0 {
                    ready.push_back(*child);
                }
            }
        }
        if visited != inputs.len() {
            return Err(GraphError::Cycle);
        }
        Ok(Self(Arc::new(Edges { inputs, consumers })))
    }

    /// Admit the stages needed for one requested output. Returns the initial
    /// dispatches in stage-ID order. An unrelated output branch consumes no capacity.
    pub fn start(&self, target: StageId) -> Result<(Execution, Vec<StageId>), GraphError> {
        if !self.0.inputs.contains_key(&target) {
            return Err(GraphError::UnknownStage(target));
        }
        let mut pending = BTreeMap::new();
        let mut stack = vec![target];
        let mut active = BTreeSet::new();
        while let Some(stage) = stack.pop() {
            if pending.contains_key(&stage) {
                continue;
            }
            let inputs = &self.0.inputs[&stage];
            pending.insert(stage, inputs.len());
            if inputs.is_empty() {
                active.insert(stage);
            }
            stack.extend(inputs);
        }
        let first = active.iter().copied().collect();
        Ok((
            Execution {
                edges: Arc::clone(&self.0),
                pending,
                active,
                target,
                terminal: false,
            },
            first,
        ))
    }
}

/// Request-local state owned by the orchestrator. A stage enters `active`
/// before its dispatch is returned, so cancellation covers in-flight submits.
#[derive(Debug)]
pub struct Execution {
    edges: Arc<Edges>,
    pending: BTreeMap<StageId, usize>,
    active: BTreeSet<StageId>,
    target: StageId,
    terminal: bool,
}

impl Execution {
    pub(crate) fn consumer_count(&self, stage: StageId) -> usize {
        self.edges
            .consumers
            .get(&stage)
            .into_iter()
            .flatten()
            .filter(|id| self.pending.contains_key(id))
            .count()
    }

    pub fn is_terminal(&self) -> bool {
        self.terminal
    }

    /// Consume one terminal stage result and return newly eligible consumers.
    /// Already-completed stages and late results after cancellation are idempotent.
    pub fn complete(&mut self, stage: StageId) -> Result<Vec<StageId>, GraphError> {
        if self.terminal {
            return Ok(Vec::new());
        }
        if !self.edges.inputs.contains_key(&stage) {
            return Err(GraphError::UnknownStage(stage));
        }
        if !self.active.remove(&stage) {
            return match self.pending.get(&stage) {
                Some(0) => Ok(Vec::new()),
                _ => Err(GraphError::NotDispatched(stage)),
            };
        }
        if stage == self.target {
            self.terminal = true;
            return Ok(Vec::new());
        }
        let mut ready = Vec::new();
        for child in self.edges.consumers.get(&stage).into_iter().flatten() {
            if let Some(count) = self.pending.get_mut(child) {
                *count -= 1;
                if *count == 0 {
                    self.active.insert(*child);
                    ready.push(*child);
                }
            }
        }
        Ok(ready)
    }

    /// Stop future dispatches and return exactly the stages to abort.
    pub fn cancel(&mut self) -> Vec<StageId> {
        self.terminal = true;
        std::mem::take(&mut self.active).into_iter().collect()
    }
}
