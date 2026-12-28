// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

use futures_util::poll;
use omni_orchestrator::graph::{StageGraph, StageId};
use omni_orchestrator::pipeline::{run, PipelineError, StageExecutor};
use std::future::pending;
use std::sync::{Arc, Mutex};

#[derive(Default)]
struct Workers {
    blocked: Option<StageId>,
    failing: Option<StageId>,
    aborted: Mutex<Vec<StageId>>,
}

impl StageExecutor for Workers {
    type Output = String;
    type Error = &'static str;

    async fn execute(
        &self,
        stage: StageId,
        inputs: Vec<Arc<String>>,
    ) -> Result<String, Self::Error> {
        if Some(stage) == self.blocked {
            pending::<()>().await;
        }
        if Some(stage) == self.failing {
            return Err("failed");
        }
        let values: Vec<_> = inputs.iter().map(|v| v.as_str()).collect();
        Ok(format!("{stage}[{}]", values.join(",")))
    }

    fn abort(&self, stage: StageId) {
        self.aborted.lock().unwrap().push(stage);
    }
}

#[tokio::test]
async fn model_order_is_preserved_on_fan_in() {
    let graph =
        StageGraph::new([(4, vec![]), (7, vec![4]), (2, vec![4]), (9, vec![7, 2])]).unwrap();
    let workers = Workers::default();
    assert_eq!(run(&graph, &workers, 9).await.unwrap(), "9[7[4[]],2[4[]]]");
    assert!(workers.aborted.lock().unwrap().is_empty());
}

#[tokio::test]
async fn failed_sibling_aborts_inflight_stages() {
    let graph = StageGraph::new([(0, vec![]), (1, vec![]), (2, vec![1, 0])]).unwrap();
    let workers = Workers {
        blocked: Some(0),
        failing: Some(1),
        ..Default::default()
    };
    assert!(matches!(
        run(&graph, &workers, 2).await,
        Err(PipelineError::Stage { stage: 1, .. })
    ));
    assert_eq!(*workers.aborted.lock().unwrap(), [0, 1]);
}

#[tokio::test]
async fn dropping_client_aborts_only_active_work() {
    let graph = StageGraph::new([(5, vec![]), (7, vec![5]), (8, vec![7])]).unwrap();
    let workers = Workers {
        blocked: Some(7),
        ..Default::default()
    };
    let mut request = Box::pin(run(&graph, &workers, 8));
    assert!(poll!(request.as_mut()).is_pending());
    drop(request);
    assert_eq!(*workers.aborted.lock().unwrap(), [7]);
}
