# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Serving layer for RL rollout (RFC #3747, P0).

P0 scope: world_model_env mode, single-session, DreamZero backbone.

P0 maps client rollout input onto DreamZero's DROID robot_obs schema and returns
DreamZero video latents explicitly. RGB/frame decoding can be added as a later
contract without pretending the latent is already an image observation.
"""

from __future__ import annotations

import asyncio
import binascii
import json
import weakref
from collections import abc
from typing import Any

import numpy as np
from vllm.logger import init_logger

from vllm_omni.entrypoints.openai.protocol.rollout import (
    Action,
    CreateSessionRequest,
    CreateSessionResponse,
    Observation,
    ResetSessionResponse,
    RolloutStepRequest,
    RolloutStepResponse,
    SessionStatusResponse,
)
from vllm_omni.entrypoints.openai.rollout_session import (
    RolloutSessionCapacityError,
    RolloutSessionClosedError,
    RolloutSessionNotFoundError,
)
from vllm_omni.entrypoints.openpi.serving import ServingRealtimeRobotOpenPI
from vllm_omni.native_control import control

logger = init_logger(__name__)


def _merge_action_into_obs(obs: Observation, action: Action | None) -> dict[str, Any]:
    """Build DreamZero-compatible robot_obs."""
    robot_obs: dict[str, Any] = {"prompt": obs.prompt}

    if obs.images:
        robot_obs.update(obs.images)

    if obs.extra:
        for key, value in obs.extra.items():
            if key.startswith("observation/") or key in {"seed", "embodiment_name"}:
                robot_obs[key] = value

    joint_positions = action.joint_positions if action is not None else None
    gripper_position = action.gripper_position if action is not None else None

    if joint_positions is None and obs.state:
        joint_positions = obs.state[:7]
        if len(obs.state) > 7 and gripper_position is None:
            gripper_position = obs.state[7:8]

    if joint_positions is not None:
        joint_arr = np.asarray(joint_positions, dtype=np.float64).flatten()
        if joint_arr.size != 7:
            raise ValueError(f"DreamZero DROID joint_positions must have 7 values, got {joint_arr.size}.")
        robot_obs["observation/joint_position"] = joint_arr

    if gripper_position is not None:
        gripper_arr = np.asarray(gripper_position, dtype=np.float64).flatten()
        if gripper_arr.size != 1:
            raise ValueError(f"DreamZero DROID gripper_position must have 1 value, got {gripper_arr.size}.")
        robot_obs["observation/gripper_position"] = gripper_arr

    return robot_obs


def _encode_video_output(video: Any) -> dict[str, Any]:
    """Encode DreamZero video latent tensor / ndarray to JSON metadata."""
    if video is None:
        return {}
    if hasattr(video, "detach") and callable(video.detach):
        video = video.detach()
    if hasattr(video, "float") and callable(video.float):
        video = video.float()
    if hasattr(video, "cpu") and callable(video.cpu):
        video = video.cpu()
    if hasattr(video, "numpy"):
        video = video.numpy()
    if isinstance(video, np.ndarray):
        return {
            "video_latent": binascii.b2a_base64(video.tobytes(), newline=False).decode(),
            "shape": list(video.shape),
            "dtype": str(video.dtype),
            "encoding": "base64_raw_tensor",
        }
    return {"video_latent": str(video), "encoding": "string"}


class ServingRLRollout:
    """HTTP serving layer for RL rollout sessions.

    Wraps ServingRealtimeRobotOpenPI for world_model_env mode.
    Rust owns session state and commits successful steps.
    """

    def __init__(self, openpi_serving: ServingRealtimeRobotOpenPI) -> None:
        self._openpi = openpi_serving
        self._worker_locks: weakref.WeakValueDictionary[str, asyncio.Lock] = weakref.WeakValueDictionary()
        self.native_service = control.RolloutService(weakref.proxy(self), getattr(openpi_serving, "model_name", None))

    async def _native_request(self, operation, session_id="", request=None):
        body = request.model_dump_json().encode() if request is not None else None
        code, data = await self.native_service.request(operation, session_id, body)
        if code >= 400:
            if code == 404:
                raise RolloutSessionNotFoundError(session_id)
            if code == 410:
                raise RolloutSessionClosedError(session_id)
            message = json.loads(data)["detail"]
            if code == 503:
                raise RolloutSessionCapacityError(message)
            raise ValueError(message)
        return data

    async def _predict_rollout(self, payload: bytes | RolloutStepRequest, session_id: str, reset: bool) -> bytes:
        async with self._worker_locks.setdefault(session_id, asyncio.Lock()):
            if isinstance(payload, bytes):
                obs, action = json.loads(payload)
                robot_obs = _merge_action_into_obs(Observation.model_validate(obs), Action.model_validate(action))
            else:
                robot_obs = _merge_action_into_obs(payload.observation, payload.action)
            video = await self._infer_world_model(obs=robot_obs, session_id=session_id, reset=reset)
            return json.dumps(_encode_video_output(video)).encode()

    async def _release_rollout(self, session_id: str) -> None:
        async with self._worker_locks.setdefault(session_id, asyncio.Lock()):
            self._drop_engine_session(session_id)

    # ------------------------------------------------------------------ #
    # Session lifecycle                                                    #
    # ------------------------------------------------------------------ #

    async def create_session(self, req: CreateSessionRequest) -> CreateSessionResponse:
        return CreateSessionResponse.model_validate_json(await self._native_request("create", request=req))

    async def reset_session(self, session_id: str) -> ResetSessionResponse:
        return ResetSessionResponse.model_validate_json(await self._native_request("reset", session_id))

    async def close_session(self, session_id: str) -> None:
        await self._native_request("close", session_id)

    async def get_status(self, session_id: str) -> SessionStatusResponse:
        return SessionStatusResponse.model_validate_json(await self._native_request("status", session_id))

    async def step(
        self,
        session_id: str,
        req: RolloutStepRequest,
    ) -> RolloutStepResponse:
        result = await self.native_service.step(session_id, req.step_id, req.use_session_context, req)
        return RolloutStepResponse.model_validate_json(result)

    async def _infer_world_model(
        self,
        obs: dict[str, Any],
        *,
        session_id: str,
        reset: bool,
    ) -> Any:
        """Call the engine and return the video (next-observation) output.

        Reuses ServingRealtimeRobotOpenPI.build_request() so request routing,
        session_id threading, and OmniDiffusionSamplingParams construction are
        identical to the policy_inference path. DreamZero's formatter peels
        ``video`` into ``result.images`` and leaves only ``actions`` on
        ``multimodal_output``; read images first and fall back to the raw key.
        """
        request = self._openpi.build_request(obs, session_id=session_id, reset=reset)
        result = None
        async for output in self._openpi.engine_client.generate(
            prompt=self._request_prompt(request),
            request_id=request.request_id,
            sampling_params_list=[request.sampling_params],
        ):
            result = output

        if result is None:
            raise RuntimeError("World model request produced no output.")
        return self._extract_video_output(result)

    @staticmethod
    def _request_prompt(request: Any) -> Any:
        prompt = getattr(request, "prompt", None)
        if prompt is not None:
            return prompt
        return request.prompts[0]

    @staticmethod
    def _extract_video_output(result: Any) -> Any:
        """Prefer formatter-placed ``images``; fall back to multimodal video."""
        images = getattr(result, "images", None)
        if isinstance(images, (list, tuple)):
            if images:
                return images[0]
        elif images is not None and not isinstance(images, abc.Mapping):
            # Formatter assigns the peeled video tensor directly to images.
            return images

        multimodal_output = getattr(result, "multimodal_output", None)
        if isinstance(multimodal_output, abc.Mapping):
            video = multimodal_output.get("video")
            if video is not None:
                return video

        raise RuntimeError(
            "No video on result.images or multimodal_output['video']. "
            "Confirm DreamZero formatter placement for world_model_env."
        )

    def _drop_engine_session(self, session_id: str) -> None:
        drop = getattr(self._openpi, "drop_session", None)
        if not callable(drop):
            return
        try:
            drop(session_id)
        except Exception:
            logger.exception("Failed to drop engine session %s", session_id)
