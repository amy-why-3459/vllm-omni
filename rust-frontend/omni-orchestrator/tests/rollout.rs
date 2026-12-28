// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

use futures_util::poll;
use omni_orchestrator::rollout::{Error, Sessions};

#[tokio::test]
async fn commit_failure_and_capacity() {
    let sessions = Sessions::new(1);
    sessions.create("one".into()).unwrap();
    assert_eq!(sessions.create("two".into()), Err(Error::Capacity));
    let first = sessions.begin("one", 0u8.into(), true).await.unwrap();
    assert!(first.reset_worker());
    let mut retry = Box::pin(sessions.begin("one", 0u8.into(), true));
    assert!(poll!(retry.as_mut()).is_pending());
    drop(first);
    let next = retry.await.unwrap();
    assert_eq!(next.commit().committed_step, Some(0u8.into()));
    assert_eq!(
        sessions
            .begin("one", 0u8.into(), true)
            .await
            .err()
            .unwrap()
            .kind,
        Error::AlreadyCommitted
    );
    assert_eq!(
        sessions
            .begin("one", 3u8.into(), true)
            .await
            .err()
            .unwrap()
            .kind,
        Error::OutOfOrder
    );
    assert_eq!(
        sessions
            .begin("one", 7u8.into(), false)
            .await
            .unwrap()
            .commit()
            .committed_step,
        Some(0u8.into())
    );
    let releasing = sessions.close_guard("one").await.unwrap();
    assert_eq!(sessions.create("two".into()), Err(Error::Capacity));
    drop(releasing);
    sessions.create("two".into()).unwrap();
    assert_eq!(sessions.status("one").await, Err(Error::NotFound));
}

#[tokio::test]
async fn reset_cannot_overtake_inference() {
    let sessions = Sessions::new(2);
    sessions.create("one".into()).unwrap();
    sessions.create("two".into()).unwrap();
    let first = sessions.begin("one", 0u8.into(), true).await.unwrap();
    let mut reset = Box::pin(sessions.reset_guard("one"));
    assert!(poll!(reset.as_mut()).is_pending());
    sessions
        .begin("two", 0u8.into(), true)
        .await
        .unwrap()
        .commit();
    first.commit();
    let cache = reset.await.unwrap();
    let mut next = Box::pin(sessions.begin("one", 0u8.into(), true));
    assert!(poll!(next.as_mut()).is_pending());
    drop(cache);
    assert!(next.await.unwrap().reset_worker());
}
