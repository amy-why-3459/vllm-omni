// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

//! Run a completion-driven graph against model or IPC stage workers.

use crate::graph::{Execution, GraphError, StageGraph, StageId};
use futures_util::stream::{FuturesUnordered, StreamExt};
use std::collections::BTreeMap;
use std::future::Future;
use std::sync::Arc;

/// Stage execution for one admitted request. The executor holds its request
/// ID, initial prompt, placement and sampling options. Fan-in inputs follow
/// the model's declared order independently of worker completion order.
pub trait StageExecutor: Sync {
    type Output: Send + Sync;
    type Error: Send;

    fn execute(
        &self,
        stage: StageId,
        inputs: Vec<Arc<Self::Output>>,
    ) -> impl Future<Output = Result<Self::Output, Self::Error>> + Send;

    /// Enqueue cancellation for this request on the given stage. Called on
    /// failure or if the caller drops the run future. Must be nonblocking
    /// and tolerate submission racing with cancellation.
    fn abort(&self, stage: StageId);
}

#[derive(Debug)]
pub enum PipelineError<E> {
    Graph(GraphError),
    Stage { stage: StageId, source: E },
}

struct Admission<'a, E: StageExecutor> {
    state: Execution,
    executor: &'a E,
}

impl<E: StageExecutor> Drop for Admission<'_, E> {
    fn drop(&mut self) {
        for stage in self.state.cancel() {
            self.executor.abort(stage);
        }
    }
}

/// Execute the ancestors of one target. Independent branches may complete in
/// either order. Large stage outputs can be lightweight handles to worker-owned
/// buffers. Fan-out shares their ownership without copying tensor data.
pub async fn run<E: StageExecutor>(
    graph: &StageGraph,
    executor: &E,
    target: StageId,
) -> Result<E::Output, PipelineError<E::Error>> {
    let (state, mut ready) = graph.start(target).map_err(PipelineError::Graph)?;
    let mut admission = Admission { state, executor };
    let mut workers = FuturesUnordered::new();
    let mut results = BTreeMap::<StageId, (Arc<E::Output>, usize)>::new();
    loop {
        for stage in ready.drain(..) {
            let mut inputs = Vec::new();
            for source in graph.inputs(stage).map_err(PipelineError::Graph)? {
                let (output, remaining) = results.get_mut(source).expect("completed stage input");
                inputs.push(Arc::clone(output));
                *remaining -= 1;
                if *remaining == 0 {
                    results.remove(source);
                }
            }
            workers.push(async move { (stage, executor.execute(stage, inputs).await) });
        }
        let (stage, result) = workers
            .next()
            .await
            .expect("a validated graph always has an active target ancestor");
        let output = result.map_err(|source| PipelineError::Stage { stage, source })?;
        ready = admission
            .state
            .complete(stage)
            .map_err(PipelineError::Graph)?;
        if stage == target {
            return Ok(output);
        }
        results.insert(
            stage,
            (Arc::new(output), admission.state.consumer_count(stage)),
        );
    }
}
