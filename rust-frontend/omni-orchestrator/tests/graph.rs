// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

use omni_orchestrator::graph::{GraphError, StageGraph};

#[test]
fn validates_deployment_before_admission() {
    assert_eq!(
        StageGraph::new([(0, vec![]), (0, vec![])]).unwrap_err(),
        GraphError::DuplicateStage(0)
    );
    assert_eq!(
        StageGraph::new([(3, vec![8])]).unwrap_err(),
        GraphError::UnknownStage(8)
    );
    assert_eq!(
        StageGraph::new([(3, vec![3])]).unwrap_err(),
        GraphError::Cycle
    );
    assert_eq!(
        StageGraph::new([(0, vec![]), (3, vec![0, 0])]).unwrap_err(),
        GraphError::DuplicateInput { stage: 3, input: 0 }
    );
}

#[test]
fn independent_requests_join_only_dispatched_ancestors() {
    let graph = StageGraph::new([
        (2, vec![]),
        (4, vec![2]),
        (7, vec![2]),
        (9, vec![4, 7]),
        (8, vec![2]),
    ])
    .unwrap();
    assert_eq!(graph.start(0).unwrap_err(), GraphError::UnknownStage(0));
    let (mut request, first) = graph.start(9).unwrap();
    let (mut sibling, _) = graph.start(8).unwrap();
    assert_eq!(first, [2]);
    assert_eq!(request.complete(8), Err(GraphError::NotDispatched(8)));
    assert_eq!(request.complete(9), Err(GraphError::NotDispatched(9)));
    assert_eq!(request.complete(2).unwrap(), [4, 7]);
    assert!(request.complete(7).unwrap().is_empty());
    assert!(request.complete(7).unwrap().is_empty());
    assert_eq!(request.complete(4).unwrap(), [9]);
    assert!(request.complete(9).unwrap().is_empty());
    assert!(request.is_terminal());
    assert!(request.cancel().is_empty());
    assert_eq!(sibling.cancel(), [2]);
    assert!(sibling.complete(2).unwrap().is_empty());
}
