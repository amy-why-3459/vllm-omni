# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

from types import SimpleNamespace

import pytest

from vllm_omni import native_control

pytestmark = [pytest.mark.core_model, pytest.mark.cpu]


@pytest.mark.parametrize(
    "failure, message",
    [("missing", "required Rust extension"), ("api_version", "Incompatible"), ("free_threaded", "GIL-enabled")],
)
def test_native_control_unavailable(monkeypatch, failure, message):
    monkeypatch.setattr(native_control.sysconfig, "get_config_var", lambda _: failure == "free_threaded")

    def load(_name):
        if failure == "missing":
            raise ImportError("extension unavailable")
        assert failure != "free_threaded"
        return SimpleNamespace(CONTROL_API_VERSION=0)

    monkeypatch.setattr(native_control, "import_module", load)
    with pytest.raises(RuntimeError, match=message):
        native_control._select()


def test_legacy_opt_out_cannot_disable_rust(monkeypatch):
    monkeypatch.setenv("VLLM_OMNI_NATIVE", "0")
    assert native_control._select() is native_control.control
