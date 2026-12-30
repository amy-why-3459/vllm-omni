# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

"""Load the required serving and orchestration extension once per process."""

import sysconfig
from importlib import import_module
from types import ModuleType


def _select() -> ModuleType:
    if sysconfig.get_config_var("Py_GIL_DISABLED"):
        raise RuntimeError("The Rust control extension requires a GIL-enabled Python build")
    try:
        module = import_module("vllm_omni.vllm_omni_control")
    except ImportError as exc:
        raise RuntimeError("Rebuild vLLM-Omni with its required Rust extension") from exc
    if getattr(module, "CONTROL_API_VERSION", None) != 5:
        raise RuntimeError("Incompatible vllm_omni_control extension. Rebuild it from this checkout.")
    return module


control = _select()
