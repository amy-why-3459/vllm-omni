// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

use omni_orchestrator::dispatch::Dispatcher;
use std::time::Duration;

#[tokio::test]
async fn membership_and_shutdown_take_priority_over_backlog() {
    let queue = Dispatcher::new(Duration::from_secs(10));
    assert!(queue.poll().is_none());
    assert_eq!(queue.push("first"), 1);
    assert_eq!(queue.push("second"), 2);
    queue.membership_changed();
    queue.wait().await;
    let tick = queue.poll().unwrap();
    assert!(tick.reconcile);
    assert_eq!((tick.output, tick.queued), (Some("first"), 1));
    queue.stop();
    let tick = queue.poll().unwrap();
    assert!(tick.stopped);
    assert_eq!((tick.output, tick.queued), (None, 1));
}

#[tokio::test]
async fn periodic_reconcile_survives_busy_and_idle_queues() {
    let queue = Dispatcher::new(Duration::from_millis(2));
    queue.push(1);
    tokio::time::sleep(Duration::from_millis(5)).await;
    let busy = queue.poll().unwrap();
    assert!(busy.reconcile && !busy.idle);
    assert_eq!(busy.output, Some(1));
    while queue.poll().is_none() {
        queue.wait().await;
    }
    queue.wait().await;
    assert!(queue.poll().unwrap().idle);
}
