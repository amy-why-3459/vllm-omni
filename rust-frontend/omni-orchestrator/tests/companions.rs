// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

use omni_orchestrator::companions::Companions;

#[test]
fn deferred_parent_observes_registration_order_and_flushes_once() {
    let mut requests = Companions::new();
    requests.register_companion("p", "text", "text-1");
    requests.register_companion("p", "image", "image-1");
    assert!(!requests.defer_if_waiting("independent", "ready", 0));
    assert!(requests.defer_if_waiting("p", "parent output", 0));
    requests.set_output("image-1".into(), Some("image output"));
    assert_eq!(requests.complete("image-1"), None);
    requests.set_output("text-1".into(), Some("text output"));
    assert_eq!(requests.complete("text-1").as_deref(), Some("p"));
    assert_eq!(requests.complete("text-1"), None);
    assert!(!requests.defer_if_waiting("p", "next output", 0));
    assert_eq!(
        requests.outputs("p").copied().collect::<Vec<_>>(),
        ["text output", "image output"]
    );
    assert_eq!(requests.take_pending("p"), Some(("parent output", 0)));
    assert_eq!(
        requests.abort(vec!["p".into(), "image-1".into()]),
        ["p", "image-1", "text-1"]
    );
    assert_eq!(requests.owner("image-1"), None);
    assert_eq!(requests.outputs("p").count(), 0);
}
