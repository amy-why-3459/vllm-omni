# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""CPU checks of MiniCPM-o 5.5 split encoding, including restoration of nested visibility."""

import os
from threading import Lock
from types import SimpleNamespace

import pytest
import torch

from tests.helpers.stage_config import get_deploy_config_path
from vllm_omni.config.pipeline_registry import resolve_pipeline_config
from vllm_omni.config.stage_config import load_deploy_config, merge_pipeline_deploy
from vllm_omni.engine import stage_engine_startup as startup
from vllm_omni.model_executor.models.minicpmo_5_5.duplex.stage0 import MiniCPMO55Stage0DuplexRuntime as Runtime

pytestmark = [pytest.mark.core_model, pytest.mark.cpu]


@pytest.mark.parametrize("name", ["minicpmo_5_5_duplex_epd_l20x.yaml", "minicpmo_5_5_duplex_epd.yaml"])
def test_aligned_config(monkeypatch, name):
    monkeypatch.delenv("VLLM_OMNI_MINICPMO_5_5_SESSION_MODE", raising=False)
    deploy = load_deploy_config(get_deploy_config_path(name))
    pipeline = resolve_pipeline_config("minicpmo_5_5", SimpleNamespace(text_model_type="qwen3_5_moe_text"))
    stages = merge_pipeline_deploy(pipeline, deploy)
    assert [stage.yaml_runtime["devices"] for stage in stages] == ["0", "1", "1"]
    assert deploy.duplex_session.max_sessions == 64
    thinker = stages[0].yaml_engine_args
    assert thinker["tensor_parallel_size"] == 1
    assert thinker["max_num_batched_tokens"] == 2048
    assert thinker["max_model_len"] == 32768
    assert thinker["additional_config"]["minicpmo_duplex_max_prefill_admissions"] == 2
    hf = thinker["hf_overrides"]
    assert hf["duplex_audio_encoder_cuda_graph_batch_sizes"] == [1, 2]
    assert hf["duplex_audio_encoder_cuda_graph_cache_buckets"] == [250, 500, 750, 900, *range(950, 1401, 50)]


@pytest.fixture
def platform(monkeypatch):
    name = "TEST_VISIBLE_DEVICES"
    obj = SimpleNamespace(
        device_control_env_var=name,
        set_device_control_env_var=lambda x: os.environ.__setitem__(name, x),
        unset_device_control_env_var=lambda: os.environ.pop(name, None),
    )
    monkeypatch.setattr(startup, "current_omni_platform", obj)
    monkeypatch.setenv(name, "before")
    monkeypatch.setenv("EXPERIMENT_GPUS", "2,7")
    monkeypatch.setenv("EXP_KIND", "split")
    return name


@pytest.mark.parametrize(("stage", "visible", "expected"), [(0, "2", "2,7"), (1, "7", "7"), (2, "7", "7")])
def test_scoped_split(platform, stage, visible, expected):
    with startup.scoped_spawn_device_env(visible, Lock(), stage_id=stage):
        assert os.environ[platform] == expected
    assert os.environ[platform] == "before"


def test_ordinary_spawn_is_unchanged(platform, monkeypatch):
    monkeypatch.delenv("EXP_KIND")
    with startup.scoped_spawn_device_env("2", Lock(), stage_id=0):
        assert os.environ[platform] == "2"
    assert os.environ[platform] == "before"


@pytest.mark.parametrize("devices", ["7,2", "2", "2,7,8"])
def test_mismatched_assignment_restores_visibility(monkeypatch, platform, devices):
    monkeypatch.setenv("EXPERIMENT_GPUS", devices)
    with (
        pytest.raises(RuntimeError, match="Unexpected stage 0 devices"),
        startup.scoped_spawn_device_env("2", Lock(), stage_id=0),
    ):
        pytest.fail("mismatched assignment was accepted")
    assert os.environ[platform] == "before"


def test_encoder_outputs_and_placement():
    helper = Runtime.__new__(Runtime)
    helper.encoder_device = helper.decoder_device = torch.device("cpu")
    t = torch.tensor([1], dtype=torch.bfloat16)
    assert helper.transfer_embeddings([[t], None])[0][0] is t
    assert helper.transfer_embeddings([None]) == [None]
    helper.encoder_device = torch.device("meta")
    with pytest.raises(RuntimeError, match="Unexpected encoder output device"):
        helper.transfer_embeddings([[t]])
