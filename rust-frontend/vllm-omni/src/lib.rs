// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

//! In-process Rust API for vLLM-Omni.
//!
//! Rust applications and the Python extension use the same coordinator and
//! session types. A Rust caller can use this crate without loading CPython.

/// HTTP and WebSocket adapters for a model runtime.
#[cfg(feature = "server")]
pub use omni_server as serving;

/// Replica discovery for routing requests to stage workers.
///
/// ```no_run
/// use vllm_omni::coordinator::CoordinatorClient;
///
/// let client = CoordinatorClient::connect("tcp://127.0.0.1:5556")?;
/// let view = client.snapshot();
/// for replica in view.replicas.iter().filter(|replica| replica.stage_id == 0) {
///     println!("{}", replica.input_addr);
/// }
/// client.close()?;
/// # Ok::<(), std::io::Error>(())
/// ```
pub mod coordinator {
    pub use coord_client::{
        Client as CoordinatorClient, Replica, Snapshot as ReplicaSnapshot, Status as ReplicaStatus,
    };
}

/// Bounded replay for one duplex session. Supply times in monotonic seconds
/// and sizes in encoded wire bytes. Prune before admitting a new event.
///
/// ```
/// use vllm_omni::duplex::{ReplayError, ReplayJournal};
///
/// let mut journal = ReplayJournal::new(4096, 60.0);
/// journal.prune(0.0);
/// journal.record("response.done", 13, 0.0)?;
/// assert_eq!(journal.replay_after(0, 1.0)?.copied().collect::<Vec<_>>(), ["response.done"]);
/// assert_eq!(journal.acknowledge(1)?, 1);
/// # Ok::<(), ReplayError>(())
/// ```
pub mod duplex {
    pub use omni_orchestrator::{Error as ReplayError, Journal as ReplayJournal};
}

/// Completion-driven, multi-stage request routing.
///
/// ```
/// use vllm_omni::orchestration::{GraphError, StageGraph};
///
/// let graph = StageGraph::new([(0, vec![]), (1, vec![0]), (2, vec![0]), (3, vec![1, 2])])?;
/// let (mut request, first) = graph.start(3)?;
/// assert_eq!(first, [0]);
/// assert_eq!(request.complete(0)?, [1, 2]);
/// assert!(request.complete(2)?.is_empty());
/// assert_eq!(request.cancel(), [1]);
/// assert!(request.complete(1)?.is_empty());
/// # Ok::<(), GraphError>(())
/// ```
pub mod orchestration {
    pub use omni_orchestrator::companions::Companions;
    pub use omni_orchestrator::delivery::{
        ready_prefix, Admission, Delivery, Handoff, StageOutput, BATCH_LIMIT,
    };
    pub use omni_orchestrator::dispatch::{Dispatcher, Tick};
    pub use omni_orchestrator::forward::forwarding_plan;
    pub use omni_orchestrator::graph::{Execution, GraphError, StageGraph, StageId};
    pub use omni_orchestrator::pipeline::{run, PipelineError, StageExecutor};
    pub use omni_orchestrator::stage_call;
}

/// Session ordering and atomic commits for world-model rollouts.
pub use omni_orchestrator::rollout;
