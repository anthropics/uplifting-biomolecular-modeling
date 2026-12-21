# Copyright 2026 Anthropic PBC
# SPDX-License-Identifier: Apache-2.0
"""Helpers to enable a mode without initializing CUDA.

The user's code can then still fork or set CUDA_VISIBLE_DEVICES.
"""

import contextlib
import re
import subprocess
import sys
import types
from unittest import mock

_CUDA_CC_CODE = """
import ctypes
cuda, major, minor = ctypes.CDLL("libcuda.so.1"), ctypes.c_int(), ctypes.c_int()
if not (cuda.cuInit(0) or cuda.cuDeviceGetAttribute(ctypes.byref(major), 75, 0) or cuda.cuDeviceGetAttribute(ctypes.byref(minor), 76, 0)):
    print(f"cc={major.value}.{minor.value}")
"""


def _said(*command: str) -> str:
    with contextlib.suppress(OSError, subprocess.SubprocessError):
        return subprocess.run(command, capture_output=True, text=True, timeout=20).stdout
    return ""


def card():
    import torch

    # device_count() would initialize CUDA under MIG.
    if torch.cuda.is_initialized() or not torch.version.cuda or not torch.cuda._device_count_nvml():
        return None
    rows = re.findall(
        r"(.+), (\d+\.\d+), (\d*)",
        _said("nvidia-smi", "--query-gpu=name,compute_cap,memory.total", "--format=csv,noheader,nounits"),
    )
    kinds = {capability: (name, mib) for name, capability, mib in reversed(rows)}
    for capability in (
        kinds if len(kinds) == 1 else re.findall("cc=(.+)", _said(sys.executable, "-I", "-S", "-c", _CUDA_CC_CODE))
    ):
        (name, mib), (major, minor) = kinds.get(capability, ("GPU", 0)), map(int, capability.split("."))
        return types.SimpleNamespace(name=name, major=major, minor=minor, total_memory=int(mib or 0) << 20)


def answering(card, **more):
    if not card:
        return contextlib.nullcontext()
    import torch

    def either(real, answer):
        return (
            lambda *args, **kwargs: answer
            if sys._getframe(1).f_globals.get("__name__", "").startswith(("atlasfold_opt.", "opt_core."))
            else real(*args, **kwargs)
        )

    answers = dict(
        is_available=True,
        current_device=0,
        get_device_name=card.name,
        get_device_capability=(card.major, card.minor),
        **more,
    )
    return mock.patch.multiple(
        torch.cuda, **{name: either(getattr(torch.cuda, name), answer) for name, answer in answers.items()}
    )
