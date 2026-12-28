# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

"""Process-local selection of the optional CPU control-plane extension."""

import logging
import os
import sysconfig
from importlib import import_module
from types import ModuleType

logger = logging.getLogger(__name__)


def _select() -> ModuleType | None:
    mode = os.getenv("VLLM_OMNI_NATIVE", "0")
    if mode == "0":
        return None
    if mode not in ("1", "auto"):
        raise ValueError("VLLM_OMNI_NATIVE must be 0, auto, or 1")
    try:
        if sysconfig.get_config_var("Py_GIL_DISABLED"):
            raise ImportError("the control extension requires a GIL-enabled Python build")
        module = import_module("vllm_omni_control")
        if getattr(module, "CONTROL_API_VERSION", None) != 3:
            raise ImportError("incompatible vllm_omni_control API version")
    except ImportError as exc:
        if mode == "1":
            raise RuntimeError(f"VLLM_OMNI_NATIVE=1 requires a compatible vllm_omni_control: {exc}") from exc
        logger.info("Using the Python control plane: %s", exc)
        return None
    logger.info("Using the Rust control plane")
    return module


control = _select()
