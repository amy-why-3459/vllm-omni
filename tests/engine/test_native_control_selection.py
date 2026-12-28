# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

from types import SimpleNamespace

import pytest

from vllm_omni import native_control

pytestmark = [pytest.mark.core_model, pytest.mark.cpu]


@pytest.mark.parametrize("mode", ["auto", "1"])
@pytest.mark.parametrize("failure", ["missing", "api_version", "free_threaded"])
def test_native_control_unavailable(monkeypatch, mode, failure):
    monkeypatch.setenv("VLLM_OMNI_NATIVE", mode)
    monkeypatch.setattr(native_control.sysconfig, "get_config_var", lambda _: failure == "free_threaded")

    def load(_name):
        if failure == "missing":
            raise ImportError("extension unavailable")
        assert failure != "free_threaded"
        return SimpleNamespace(CONTROL_API_VERSION=0)

    monkeypatch.setattr(native_control, "import_module", load)
    if mode == "auto":
        assert native_control._select() is None
    else:
        with pytest.raises(RuntimeError, match="compatible vllm_omni_control"):
            native_control._select()


def test_default_python_needs_no_extension(monkeypatch):
    monkeypatch.delenv("VLLM_OMNI_NATIVE", raising=False)
    monkeypatch.setattr(native_control, "import_module", lambda _: pytest.fail("unexpected extension import"))
    assert native_control._select() is None
