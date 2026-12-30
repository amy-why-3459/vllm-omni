# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

from vllm_omni.native_control import control

from .messages import ReplicaInfo, ReplicaList, ReplicaStatus


class RustCoordClientForHub:
    """Adapt the Rust subscriber's immutable routing view to the public Python schema."""

    def __init__(self, coord_zmq_addr: str) -> None:
        self._client = control.CoordinatorClient(coord_zmq_addr)

    def _snapshot(self, stage_id: int | None) -> ReplicaList:
        timestamp, rows = self._client.snapshot(stage_id)
        replicas = [
            ReplicaInfo(input_addr, output_addr, stage, ReplicaStatus(status), queue, heartbeat, registered)
            for input_addr, output_addr, stage, status, queue, heartbeat, registered in rows
        ]
        return ReplicaList(replicas, timestamp)

    def get_replica_list(self) -> ReplicaList:
        return self._snapshot(None)

    def get_replicas_for_stage(self, stage_id: int) -> ReplicaList:
        return self._snapshot(stage_id)

    def close(self) -> None:
        self._client.close()


class OmniCoordClientForHub(RustCoordClientForHub):
    """Coordinator subscriber shared by membership and stage routing."""
