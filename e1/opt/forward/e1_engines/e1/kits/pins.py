"""Pinned versions, weights and Triton autotune choices for the E1 kits.

E1's RMSNorm kernel autotunes `num_warps` by timing its first call, so two fresh processes can pick
differently. Pinning `num_warps` to one of upstream's observed picks avoids this.
"""

from __future__ import annotations

import hashlib
import importlib.metadata as _md
import os

STOCK = {
    "repo": "https://github.com/Profluent-AI/E1",
    "commit": "bfd2620a602248499f3d2583d85a7ecddf0b6e02",
    "package": "E1",
    "version": "1.0.0",
    "cite": "git log (commit 2026-03-11 'update python version', the tip of main; no tags)",
}

# Dependency versions from upstream's pixi.lock, plus the flash-attn release wheel.
STACK = {
    "torch": "2.8.0",
    "torch_version_str": "2.8.0+cu128",
    "cuda": "12.8",
    "triton": "3.4.0",
    "transformers": "4.56.2",
    "tokenizers": "0.22.1",
    "kernels": "0.11.0",
    "flash_attn": "2.8.3.post1",
    "python": "3.12",
    "cite": (
        "pixi.lock @ bfd2620a (linux-64 pypi pins; the PyPI torch 2.8.0 wheel: pip metadata '2.8.0', "
        "torch.__version__ '2.8.0+cu128', torch.version.cuda '12.8'); "
        "flash_attn-2.8.3.post1+cu12torch2.8cxx11abiTRUE-cp312-cp312-linux_x86_64.whl "
        "(github.com/Dao-AILab/flash-attention release v2.8.3.post1, 256,040,449 B)"
    ),
}

WEIGHTS = {
    "150m": {
        "repo": "Profluent-Bio/E1-150m",
        "rev": "c4dbfe827e4aa6ed7f95eaef50dc1e084f4d77dc",
        "sha256": "ba2656339005e6598642836acfdafde480fecc7e145ce0058eb54adf572c3484",
        "bytes": 308869268,
        "hidden_size": 768,
    },
    "300m": {
        "repo": "Profluent-Bio/E1-300m",
        "rev": "5a2871c587eadbcc9237bc686ea45e5b4d28dfb3",
        "sha256": "31e09a2542f45b04e6ce4adafb3b657f21e2d56d12bf68fd2266b1576a80bc9b",
        "bytes": 548657620,
        "hidden_size": 1024,
    },
    "600m": {
        "repo": "Profluent-Bio/E1-600m",
        "rev": "52d959fb87a609d15cf223a485127b29ed5c382a",
        "sha256": "cfc108d4b98baaa62932331b40be265eae39dc382595bc3cde4a5ab55db1bf7a",
        "bytes": 1282911716,
        "hidden_size": 1280,
    },
}
WEIGHTS_CITE = (
    "huggingface.co/api/models/<repo> 2026-08-25 (sha = the repo revision; model.safetensors LFS oid = sha256 of the "
    "file, re-hashed on disk after download)"
)

KERNEL = {
    "repo": "kernels-community/triton-layer-norm",
    "rev": "5ebc83aa387c282ff3f233bc3022c3a8be33a013",
    "layer_norm_py_sha256": "e7a4a0000fc6254431adfbc99455ed838c2829d181962f7fa0efb4fbd371d529",
    "license": "bsd-3-clause",
    "cite": (
        "E1/modeling.py L23 get_kernel('kernels-community/triton-layer-norm') (revision main, resolved 2026-08-25 "
        "07:50Z); build/torch-universal/triton_layer_norm/layer_norm.py (42,646 B)"
    ),
}

# The autotuner's most common `num_warps` per GPU and model size at first-call shape (1, 202). Two
# runs match bitwise only with equal `num_warps`.
TRITON_AUTOTUNE_PIN = {
    "NVIDIA H100 80GB HBM3": {"150m": 1, "300m": 8, "600m": 8},
    'NVIDIA H200': {"150m": 1, "300m": 8, "600m": 8},
    'NVIDIA B200': {"150m": 4, "300m": 16, "600m": 32},
    'NVIDIA A100-SXM4-80GB': {"150m": 4, "300m": 4, "600m": 4},
    'NVIDIA L40S': {"150m": 1, "300m": 1, "600m": 16},
}


# Known `num_warps` autotune picks per (GPU, model size, first-call shape).
#
# `pin` is the most frequent pick in `counts`.
W_CELLS = [
    {
        "cite": "the num_warps that the original picked in 12 separate runs",
        "counts": {"1": 1, "4": 11},
        "device_name": "NVIDIA H100 80GB HBM3",
        "gpu_key": "NVIDIA H100 80GB HBM3",
        "n": 12,
        "pin": 4,
        "pin_rule": "mode",
        "shape": [16, 256],
        "size": "150m",
    },
    {
        "cite": "the num_warps that the original picked in 12 separate runs",
        "counts": {"1": 12},
        "device_name": "NVIDIA H100 80GB HBM3",
        "gpu_key": "NVIDIA H100 80GB HBM3",
        "n": 12,
        "pin": 1,
        "pin_rule": "mode",
        "shape": [16, 256],
        "size": "300m",
    },
    {
        "cite": "the num_warps that the original picked in 12 separate runs",
        "counts": {"4": 8, "8": 4},
        "device_name": "NVIDIA H100 80GB HBM3",
        "gpu_key": "NVIDIA H100 80GB HBM3",
        "n": 12,
        "pin": 4,
        "pin_rule": "mode",
        "shape": [16, 256],
        "size": "600m",
    },
    {
        "cite": "the num_warps that the original picked in 12 separate runs",
        "counts": {"1": 3, "4": 6, "8": 3},
        "device_name": "NVIDIA H100 80GB HBM3",
        "gpu_key": "NVIDIA H100 80GB HBM3",
        "n": 12,
        "pin": 4,
        "pin_rule": "mode",
        "shape": [4, 256],
        "size": "150m",
    },
    {
        "cite": "the num_warps that the original picked in 12 separate runs",
        "counts": {"4": 3, "8": 9},
        "device_name": "NVIDIA H100 80GB HBM3",
        "gpu_key": "NVIDIA H100 80GB HBM3",
        "n": 12,
        "pin": 8,
        "pin_rule": "mode",
        "shape": [4, 256],
        "size": "300m",
    },
    {
        "cite": "the num_warps that the original picked in 12 separate runs",
        "counts": {"8": 12},
        "device_name": "NVIDIA H100 80GB HBM3",
        "gpu_key": "NVIDIA H100 80GB HBM3",
        "n": 12,
        "pin": 8,
        "pin_rule": "mode",
        "shape": [4, 256],
        "size": "600m",
    },
    {
        "cite": "the num_warps that the original picked in 12 separate runs",
        "counts": {"1": 6, "16": 1, "8": 5},
        "device_name": "NVIDIA H100 80GB HBM3",
        "gpu_key": "NVIDIA H100 80GB HBM3",
        "n": 12,
        "pin": 1,
        "pin_rule": "mode",
        "shape": [1, 256],
        "size": "150m",
    },
    {
        "cite": "the num_warps that the original picked in 12 separate runs",
        "counts": {"1": 1, "16": 2, "4": 4, "8": 5},
        "device_name": "NVIDIA H100 80GB HBM3",
        "gpu_key": "NVIDIA H100 80GB HBM3",
        "n": 12,
        "pin": 8,
        "pin_rule": "mode",
        "shape": [1, 256],
        "size": "300m",
    },
    {
        "cite": "the num_warps that the original picked in 12 separate runs",
        "counts": {"16": 5, "8": 7},
        "device_name": "NVIDIA H100 80GB HBM3",
        "gpu_key": "NVIDIA H100 80GB HBM3",
        "n": 12,
        "pin": 8,
        "pin_rule": "mode",
        "shape": [1, 256],
        "size": "600m",
    },
    {
        "cite": "the num_warps that the original picked in 30 separate runs",
        "counts": {"1": 18, "16": 3, "4": 4, "8": 5},
        "device_name": "NVIDIA H100 80GB HBM3",
        "gpu_key": "NVIDIA H100 80GB HBM3",
        "n": 30,
        "pin": 1,
        "pin_rule": "mode",
        "shape": [1, 202],
        "size": "150m",
    },
    {
        "cite": "the num_warps that the original picked in 30 separate runs",
        "counts": {"1": 2, "16": 5, "4": 4, "8": 19},
        "device_name": "NVIDIA H100 80GB HBM3",
        "gpu_key": "NVIDIA H100 80GB HBM3",
        "n": 30,
        "pin": 8,
        "pin_rule": "mode",
        "shape": [1, 202],
        "size": "300m",
    },
    {
        "cite": "the num_warps that the original picked in 30 separate runs",
        "counts": {"16": 13, "32": 2, "4": 1, "8": 14},
        "device_name": "NVIDIA H100 80GB HBM3",
        "gpu_key": "NVIDIA H100 80GB HBM3",
        "n": 30,
        "pin": 8,
        "pin_rule": "mode",
        "shape": [1, 202],
        "size": "600m",
    },
    {
        "cite": "the num_warps that the original picked in 6 separate runs",
        "counts": {"1": 6},
        "device_name": "NVIDIA H100 80GB HBM3",
        "gpu_key": "NVIDIA H100 80GB HBM3",
        "n": 6,
        "pin": 1,
        "pin_rule": "mode",
        "shape": [15, 154],
        "size": "150m",
    },
    {
        "cite": "the num_warps that the original picked in 6 separate runs",
        "counts": {"1": 1, "4": 5},
        "device_name": "NVIDIA H100 80GB HBM3",
        "gpu_key": "NVIDIA H100 80GB HBM3",
        "n": 6,
        "pin": 4,
        "pin_rule": "mode",
        "shape": [72, 76],
        "size": "150m",
    },
    {
        "cite": "the num_warps that the original picked in 6 separate runs",
        "counts": {"4": 6},
        "device_name": "NVIDIA H100 80GB HBM3",
        "gpu_key": "NVIDIA H100 80GB HBM3",
        "n": 6,
        "pin": 4,
        "pin_rule": "mode",
        "shape": [127, 133],
        "size": "150m",
    },
    {
        "cite": "the num_warps that the original picked in 6 separate runs",
        "counts": {"1": 5, "4": 1},
        "device_name": "NVIDIA H100 80GB HBM3",
        "gpu_key": "NVIDIA H100 80GB HBM3",
        "n": 6,
        "pin": 1,
        "pin_rule": "mode",
        "shape": [75, 132],
        "size": "150m",
    },
    {
        "cite": "the num_warps that the original picked in 6 separate runs",
        "counts": {"1": 4, "4": 2},
        "device_name": "NVIDIA H100 80GB HBM3",
        "gpu_key": "NVIDIA H100 80GB HBM3",
        "n": 6,
        "pin": 1,
        "pin_rule": "mode",
        "shape": [40, 44],
        "size": "150m",
    },
    {
        "cite": "the num_warps that the original picked in 6 separate runs",
        "counts": {"1": 6},
        "device_name": "NVIDIA H100 80GB HBM3",
        "gpu_key": "NVIDIA H100 80GB HBM3",
        "n": 6,
        "pin": 1,
        "pin_rule": "mode",
        "shape": [15, 154],
        "size": "300m",
    },
    {
        "cite": "the num_warps that the original picked in 6 separate runs",
        "counts": {"4": 6},
        "device_name": "NVIDIA H100 80GB HBM3",
        "gpu_key": "NVIDIA H100 80GB HBM3",
        "n": 6,
        "pin": 4,
        "pin_rule": "mode",
        "shape": [72, 76],
        "size": "300m",
    },
    {
        "cite": "the num_warps that the original picked in 6 separate runs",
        "counts": {"4": 6},
        "device_name": "NVIDIA H100 80GB HBM3",
        "gpu_key": "NVIDIA H100 80GB HBM3",
        "n": 6,
        "pin": 4,
        "pin_rule": "mode",
        "shape": [127, 133],
        "size": "300m",
    },
    {
        "cite": "the num_warps that the original picked in 6 separate runs",
        "counts": {"1": 1, "4": 5},
        "device_name": "NVIDIA H100 80GB HBM3",
        "gpu_key": "NVIDIA H100 80GB HBM3",
        "n": 6,
        "pin": 4,
        "pin_rule": "mode",
        "shape": [75, 132],
        "size": "300m",
    },
    {
        "cite": "the num_warps that the original picked in 6 separate runs",
        "counts": {"2": 6},
        "device_name": "NVIDIA H100 80GB HBM3",
        "gpu_key": "NVIDIA H100 80GB HBM3",
        "n": 6,
        "pin": 2,
        "pin_rule": "mode",
        "shape": [15, 154],
        "size": "600m",
    },
    {
        "cite": "the num_warps that the original picked in 6 separate runs",
        "counts": {"2": 6},
        "device_name": "NVIDIA H100 80GB HBM3",
        "gpu_key": "NVIDIA H100 80GB HBM3",
        "n": 6,
        "pin": 2,
        "pin_rule": "mode",
        "shape": [73, 892],
        "size": "600m",
    },
    {
        "cite": "the num_warps that the original picked in 6 separate runs",
        "counts": {"2": 1, "4": 5},
        "device_name": "NVIDIA H100 80GB HBM3",
        "gpu_key": "NVIDIA H100 80GB HBM3",
        "n": 6,
        "pin": 4,
        "pin_rule": "mode",
        "shape": [72, 76],
        "size": "600m",
    },
    {
        "cite": "the num_warps that the original picked in 6 separate runs",
        "counts": {"2": 4, "4": 2},
        "device_name": "NVIDIA H100 80GB HBM3",
        "gpu_key": "NVIDIA H100 80GB HBM3",
        "n": 6,
        "pin": 2,
        "pin_rule": "mode",
        "shape": [127, 133],
        "size": "600m",
    },
    {
        "cite": "the num_warps that the original picked in 6 separate runs",
        "counts": {"2": 2, "4": 4},
        "device_name": "NVIDIA H100 80GB HBM3",
        "gpu_key": "NVIDIA H100 80GB HBM3",
        "n": 6,
        "pin": 4,
        "pin_rule": "mode",
        "shape": [75, 132],
        "size": "600m",
    },
    {
        "cite": "the num_warps that the original picked in 6 separate runs",
        "counts": {"2": 5, "4": 1},
        "device_name": "NVIDIA H100 80GB HBM3",
        "gpu_key": "NVIDIA H100 80GB HBM3",
        "n": 6,
        "pin": 2,
        "pin_rule": "mode",
        "shape": [40, 44],
        "size": "600m",
    },
    {
        "cite": "the num_warps that the original picked in 6 separate runs",
        "counts": {"16": 1, "32": 2, "4": 2, "8": 1},
        "device_name": "NVIDIA H100 80GB HBM3",
        "gpu_key": "NVIDIA H100 80GB HBM3",
        "n": 6,
        "pin": 32,
        "pin_rule": "mode; tie broken by run time",
        "shape": [1, 76],
        "size": "600m",
    },
    {
        "cite": "the num_warps that the original picked in 6 separate runs",
        "counts": {"1": 2, "4": 4},
        "device_name": "NVIDIA H100 80GB HBM3",
        "gpu_key": "NVIDIA H100 80GB HBM3",
        "n": 6,
        "pin": 4,
        "pin_rule": "mode",
        "shape": [40, 44],
        "size": "300m",
    },
    {
        "cite": "the num_warps that the original picked in 16 separate runs",
        "counts": {"1": 2, "2": 3, "4": 2, "8": 9},
        "device_name": None,
        "gpu_key": "a100",
        "n": 16,
        "pin": 8,
        "pin_rule": "mode",
        "shape": [10, 202],
        "size": "600m",
    },
    {
        "cite": "the num_warps that the original picked in 16 separate runs",
        "counts": {"2": 4, "4": 9, "8": 3},
        "device_name": None,
        "gpu_key": "a100",
        "n": 16,
        "pin": 4,
        "pin_rule": "mode",
        "shape": [10, 202],
        "size": "300m",
    },
    {
        "cite": "the num_warps that the original picked in 16 separate runs",
        "counts": {"2": 4, "4": 11, "8": 1},
        "device_name": None,
        "gpu_key": "a100",
        "n": 16,
        "pin": 4,
        "pin_rule": "mode",
        "shape": [10, 202],
        "size": "150m",
    },
    {
        "cite": "the num_warps that the original picked in 16 separate runs",
        "counts": {"2": 3, "4": 13},
        "device_name": None,
        "gpu_key": "b200",
        "n": 16,
        "pin": 4,
        "pin_rule": "mode",
        "shape": [10, 202],
        "size": "600m",
    },
    {
        "cite": "the num_warps that the original picked in 16 separate runs",
        "counts": {"1": 3, "2": 2, "4": 9, "8": 2},
        "device_name": None,
        "gpu_key": "b200",
        "n": 16,
        "pin": 4,
        "pin_rule": "mode",
        "shape": [10, 202],
        "size": "300m",
    },
    {
        "cite": "the num_warps that the original picked in 16 separate runs",
        "counts": {"1": 9, "2": 3, "4": 3, "8": 1},
        "device_name": None,
        "gpu_key": "b200",
        "n": 16,
        "pin": 1,
        "pin_rule": "mode",
        "shape": [10, 202],
        "size": "150m",
    },
    {
        "cite": "the num_warps that the original picked in 16 separate runs",
        "counts": {"2": 16},
        "device_name": None,
        "gpu_key": "l40s",
        "n": 16,
        "pin": 2,
        "pin_rule": "mode",
        "shape": [10, 202],
        "size": "600m",
    },
    {
        "cite": "the num_warps that the original picked in 16 separate runs",
        "counts": {"1": 10, "2": 6},
        "device_name": None,
        "gpu_key": "l40s",
        "n": 16,
        "pin": 1,
        "pin_rule": "mode",
        "shape": [10, 202],
        "size": "300m",
    },
    {
        "cite": "the num_warps that the original picked in 16 separate runs",
        "counts": {"1": 14, "2": 2},
        "device_name": None,
        "gpu_key": "l40s",
        "n": 16,
        "pin": 1,
        "pin_rule": "mode",
        "shape": [10, 202],
        "size": "150m",
    },
    {
        "cite": "the num_warps that the original picked in 6 separate runs",
        "counts": {"1": 1, "4": 2, "8": 3},
        "device_name": "NVIDIA H100 80GB HBM3",
        "gpu_key": "NVIDIA H100 80GB HBM3",
        "n": 6,
        "pin": 8,
        "pin_rule": "mode",
        "shape": [1, 76],
        "size": "150m",
    },
    {
        "cite": "the num_warps that the original picked in 6 separate runs",
        "counts": {"1": 5, "4": 1},
        "device_name": "NVIDIA H100 80GB HBM3",
        "gpu_key": "NVIDIA H100 80GB HBM3",
        "n": 6,
        "pin": 1,
        "pin_rule": "mode",
        "shape": [60, 64],
        "size": "150m",
    },
    {
        "cite": "the num_warps that the original picked in 6 separate runs",
        "counts": {"1": 6},
        "device_name": "NVIDIA H100 80GB HBM3",
        "gpu_key": "NVIDIA H100 80GB HBM3",
        "n": 6,
        "pin": 1,
        "pin_rule": "mode",
        "shape": [73, 892],
        "size": "150m",
    },
    {
        "cite": "the num_warps that the original picked in 6 separate runs",
        "counts": {"1": 3, "4": 3},
        "device_name": "NVIDIA H100 80GB HBM3",
        "gpu_key": "NVIDIA H100 80GB HBM3",
        "n": 6,
        "pin": 4,
        "pin_rule": "mode; tie broken by run time",
        "shape": [10, 202],
        "size": "150m",
    },
    {
        "cite": "the num_warps that the original picked in 6 separate runs",
        "counts": {"1": 4, "4": 2},
        "device_name": "NVIDIA H100 80GB HBM3",
        "gpu_key": "NVIDIA H100 80GB HBM3",
        "n": 6,
        "pin": 1,
        "pin_rule": "mode",
        "shape": [55, 59],
        "size": "150m",
    },
    {
        "cite": "the num_warps that the original picked in 6 separate runs",
        "counts": {"4": 3, "8": 3},
        "device_name": "NVIDIA H100 80GB HBM3",
        "gpu_key": "NVIDIA H100 80GB HBM3",
        "n": 6,
        "pin": 4,
        "pin_rule": "mode; tie broken by run time",
        "shape": [1, 76],
        "size": "300m",
    },
    {
        "cite": "the num_warps that the original picked in 6 separate runs",
        "counts": {"1": 6},
        "device_name": "NVIDIA H100 80GB HBM3",
        "gpu_key": "NVIDIA H100 80GB HBM3",
        "n": 6,
        "pin": 1,
        "pin_rule": "mode",
        "shape": [60, 64],
        "size": "300m",
    },
    {
        "cite": "the num_warps that the original picked in 6 separate runs",
        "counts": {"4": 6},
        "device_name": "NVIDIA H100 80GB HBM3",
        "gpu_key": "NVIDIA H100 80GB HBM3",
        "n": 6,
        "pin": 4,
        "pin_rule": "mode",
        "shape": [73, 892],
        "size": "300m",
    },
    {
        "cite": "the num_warps that the original picked in 6 separate runs",
        "counts": {"4": 6},
        "device_name": "NVIDIA H100 80GB HBM3",
        "gpu_key": "NVIDIA H100 80GB HBM3",
        "n": 6,
        "pin": 4,
        "pin_rule": "mode",
        "shape": [10, 202],
        "size": "300m",
    },
    {
        "cite": "the num_warps that the original picked in 6 separate runs",
        "counts": {"1": 6},
        "device_name": "NVIDIA H100 80GB HBM3",
        "gpu_key": "NVIDIA H100 80GB HBM3",
        "n": 6,
        "pin": 1,
        "pin_rule": "mode",
        "shape": [55, 59],
        "size": "300m",
    },
    {
        "cite": "the num_warps that the original picked in 6 separate runs",
        "counts": {"4": 1, "8": 5},
        "device_name": "NVIDIA H100 80GB HBM3",
        "gpu_key": "NVIDIA H100 80GB HBM3",
        "n": 6,
        "pin": 8,
        "pin_rule": "mode",
        "shape": [60, 64],
        "size": "600m",
    },
    {
        "cite": "the num_warps that the original picked in 6 separate runs",
        "counts": {"2": 5, "4": 1},
        "device_name": "NVIDIA H100 80GB HBM3",
        "gpu_key": "NVIDIA H100 80GB HBM3",
        "n": 6,
        "pin": 2,
        "pin_rule": "mode",
        "shape": [10, 202],
        "size": "600m",
    },
    {
        "cite": "the num_warps that the original picked in 6 separate runs",
        "counts": {"8": 6},
        "device_name": "NVIDIA H100 80GB HBM3",
        "gpu_key": "NVIDIA H100 80GB HBM3",
        "n": 6,
        "pin": 8,
        "pin_rule": "mode",
        "shape": [55, 59],
        "size": "600m",
    },
    {
        "cite": "the num_warps that the original picked in 10 separate runs",
        "counts": {"1": 5, "4": 1, "8": 4},
        "device_name": "NVIDIA H200",
        "gpu_key": "h200",
        "n": 10,
        "pin": 1,
        "pin_rule": "mode",
        "shape": [1, 202],
        "size": "150m",
    },
    {
        "cite": "the num_warps that the original picked in 10 separate runs",
        "counts": {"16": 1, "4": 4, "8": 5},
        "device_name": "NVIDIA H200",
        "gpu_key": "h200",
        "n": 10,
        "pin": 8,
        "pin_rule": "mode",
        "shape": [1, 202],
        "size": "300m",
    },
    {
        "cite": "the num_warps that the original picked in 10 separate runs",
        "counts": {"16": 4, "8": 6},
        "device_name": "NVIDIA H200",
        "gpu_key": "h200",
        "n": 10,
        "pin": 8,
        "pin_rule": "mode",
        "shape": [1, 202],
        "size": "600m",
    },
    {
        "cite": "the num_warps that the original picked in 10 separate runs",
        "counts": {"1": 1, "2": 1, "32": 2, "4": 4, "8": 2},
        "device_name": "NVIDIA B200",
        "gpu_key": "b200",
        "n": 10,
        "pin": 4,
        "pin_rule": "mode",
        "shape": [1, 202],
        "size": "150m",
    },
    {
        "cite": "the num_warps that the original picked in 10 separate runs",
        "counts": {"1": 1, "16": 3, "2": 1, "32": 2, "8": 3},
        "device_name": "NVIDIA B200",
        "gpu_key": "b200",
        "n": 10,
        "pin": 16,
        "pin_rule": "mode; tie between 8 and 16",
        "shape": [1, 202],
        "size": "300m",
    },
    {
        "cite": "the num_warps that the original picked in 10 separate runs",
        "counts": {"1": 1, "16": 2, "2": 1, "32": 4, "4": 1, "8": 1},
        "device_name": "NVIDIA B200",
        "gpu_key": "b200",
        "n": 10,
        "pin": 32,
        "pin_rule": "mode",
        "shape": [1, 202],
        "size": "600m",
    },
    {
        "cite": "the num_warps that the original picked in 30 separate runs",
        "counts": {"16": 5, "2": 4, "4": 14, "8": 7},
        "device_name": "NVIDIA A100-SXM4-80GB",
        "gpu_key": "a100",
        "n": 30,
        "pin": 4,
        "pin_rule": "mode",
        "shape": [1, 202],
        "size": "150m",
    },
    {
        "cite": "the num_warps that the original picked in 30 separate runs",
        "counts": {"16": 6, "2": 4, "32": 4, "4": 12, "8": 4},
        "device_name": "NVIDIA A100-SXM4-80GB",
        "gpu_key": "a100",
        "n": 30,
        "pin": 4,
        "pin_rule": "mode",
        "shape": [1, 202],
        "size": "300m",
    },
    {
        "cite": "the num_warps that the original picked in 30 separate runs",
        "counts": {"16": 4, "2": 1, "32": 1, "4": 20, "8": 4},
        "device_name": "NVIDIA A100-SXM4-80GB",
        "gpu_key": "a100",
        "n": 30,
        "pin": 4,
        "pin_rule": "mode",
        "shape": [1, 202],
        "size": "600m",
    },
    {
        "cite": "the num_warps that the original picked in 30 separate runs",
        "counts": {"1": 25, "16": 5},
        "device_name": "NVIDIA L40S",
        "gpu_key": "l40s",
        "n": 30,
        "pin": 1,
        "pin_rule": "mode",
        "shape": [1, 202],
        "size": "150m",
    },
    {
        "cite": "the num_warps that the original picked in 30 separate runs",
        "counts": {"1": 25, "4": 5},
        "device_name": "NVIDIA L40S",
        "gpu_key": "l40s",
        "n": 30,
        "pin": 1,
        "pin_rule": "mode",
        "shape": [1, 202],
        "size": "300m",
    },
    {
        "cite": "the num_warps that the original picked in 30 separate runs",
        "counts": {"16": 16, "4": 12, "8": 2},
        "device_name": "NVIDIA L40S",
        "gpu_key": "l40s",
        "n": 30,
        "pin": 16,
        "pin_rule": "mode",
        "shape": [1, 202],
        "size": "600m",
    },
    {
        "cite": "the num_warps that the original picked in 6 separate runs",
        "counts": {"4": 6},
        "device_name": "NVIDIA H100 80GB HBM3",
        "gpu_key": "NVIDIA H100 80GB HBM3",
        "n": 6,
        "pin": 4,
        "pin_rule": "mode",
        "shape": [35, 1867],
        "size": "300m",
    },
    {
        "cite": "the num_warps that the original picked in 6 separate runs",
        "counts": {"1": 6},
        "device_name": "NVIDIA H100 80GB HBM3",
        "gpu_key": "NVIDIA H100 80GB HBM3",
        "n": 6,
        "pin": 1,
        "pin_rule": "mode",
        "shape": [35, 1867],
        "size": "150m",
    },
    {
        "cite": "the num_warps that the original picked in 6 separate runs",
        "counts": {"2": 6},
        "device_name": "NVIDIA H100 80GB HBM3",
        "gpu_key": "NVIDIA H100 80GB HBM3",
        "n": 6,
        "pin": 2,
        "pin_rule": "mode",
        "shape": [35, 1867],
        "size": "600m",
    },
]

W_CELL_TABLE = {(c["gpu_key"], c["size"], tuple(c["shape"])): c for c in W_CELLS}
assert len(W_CELL_TABLE) == len(W_CELLS), "duplicate W cells"
DEFAULT_FIRST_CALL_SHAPE = (1, 202)  # (batch, tokens) for one 198-residue sequence plus 4 special tokens.
_GPU_SLUGS = ("h100", "a100", "b200", "l40s", "h200")


DEFAULT_W_ROW = "NVIDIA H100 80GB HBM3"  # TRITON_AUTOTUNE_PIN row for compute capabilities not in DEFAULT_W_ROW_BY_CC.
# TRITON_AUTOTUNE_PIN row per compute capability, used when W_CELLS has no matching entry.
DEFAULT_W_ROW_BY_CC = {"9.0": "NVIDIA H100 80GB HBM3", "8.0": "NVIDIA A100-SXM4-80GB"}
assert all(row in TRITON_AUTOTUNE_PIN for row in DEFAULT_W_ROW_BY_CC.values()) and DEFAULT_W_ROW in TRITON_AUTOTUNE_PIN
UNPINNED_LINE = (
    "[e1-opt] NOTE: No tested RMSNorm setting for {size} on {gpu!r}. Using num_warps={W} ({how}). Results "
    "can differ in the last bits from the original's, unless it uses the same setting."
)


def _device_name_now() -> str:
    """Return the name of CUDA device 0.

    Torch is imported here so hosts without it can still look up pins by GPU name.
    """
    import torch

    return torch.cuda.get_device_name(0)


def _cc_now() -> str | None:
    """Return device 0's compute capability as 'major.minor', or None without CUDA."""
    try:
        import torch

        if not torch.cuda.is_available():
            return None
        major, minor = torch.cuda.get_device_capability(0)
        return f"{int(major)}.{int(minor)}"
    except Exception:
        return None


def default_w_row(cc: str | None = None) -> str:
    """Return the TRITON_AUTOTUNE_PIN row to use for a compute capability.

    If `cc` is None, use device 0's.
    """
    key = cc if cc is not None else _cc_now()
    return DEFAULT_W_ROW_BY_CC.get(str(key), DEFAULT_W_ROW) if key is not None else DEFAULT_W_ROW


def gpu_key_of(device_name: str) -> str | None:
    """Return the W_CELLS `gpu_key` for a device name, or None if none matches."""
    if any(c["gpu_key"] == device_name for c in W_CELLS):
        return device_name
    low = device_name.lower()
    for slug in _GPU_SLUGS:
        if slug in low and any(c["gpu_key"] == slug for c in W_CELLS):
            return slug
    return None


def w_cell(size: str, first_call_shape, gpu_name: str | None = None) -> dict:
    """Return the W_CELLS entry for (GPU, size, first_call_shape), or raise PinUncensused."""
    gpu = gpu_name or _device_name_now()
    key_gpu = gpu_key_of(gpu)
    shape = tuple(int(x) for x in first_call_shape)
    cell = W_CELL_TABLE.get((key_gpu, size, shape)) if key_gpu else None
    if cell is None:
        have = (
            sorted(
                {
                    c["shape"][0]
                    for c in W_CELLS
                    if c["gpu_key"] == key_gpu and c["size"] == size and c["shape"][1] == shape[1]
                }
            )
            if key_gpu
            else []
        )
        raise PinUncensused(
            f"No tested RMSNorm setting for {size} on {gpu!r} (GPU type {key_gpu!r}) at batch shape {shape}"
            + (f" (tested batch sizes at length {shape[1]}: {have})" if have else "")
        )
    return dict(cell, gpu_key_matched=key_gpu, device_name_seen=gpu)


# Maps lowercase GPU names to class keys.
GPU_CLASS_ALIASES = {
    "nvidia h100 80gb hbm3": "h100",
    "nvidia h100 nvl": "h100",
    "nvidia h200": "h200",
    "nvidia a100-sxm4-80gb": "a100",
    "nvidia a100 80gb pcie": "a100",
    "nvidia a100-sxm4-40gb": "a100",
    "nvidia a100-pcie-40gb": "a100",
    "nvidia l40s": "l40s",
    "nvidia b200": "b200",
    "a100-80gb": "a100",
    "a100-40gb": "a100",
    "h100-80gb": "h100",
}


def gpu_class_key(name: str | None) -> str | None:
    """Normalize a GPU name to its class key, such as 'a100'."""
    if not name:
        return None
    k = str(name).strip().lower()
    k = GPU_CLASS_ALIASES.get(k, k)
    if "a100" in k.replace("-", " ").replace("_", " ").split():
        return "a100"
    if "-" in k and k.split("-")[0] in ("a100", "h100"):
        k = k.split("-")[0]
    return k


# Unpadded input shapes as (batch size, residues per sequence).
PROBE_SHAPES = ((1, 256), (16, 256), (252, 256), (127, 512), (63, 1024))

# Settings for deterministic runs, used with the autotune pin.
DET_RECIPE = {
    "seed": 0,
    "deterministic_algorithms": True,
    "tf32": False,
    "cudnn_benchmark": False,
    "dtype": "bfloat16",
    "batch_size": 1,
    "env": {
        "CUBLAS_WORKSPACE_CONFIG": ":4096:8",
        "NPY_DISABLE_CPU_FEATURES": (
            "AVX512F AVX512CD AVX512_SKX AVX512_CLX AVX512_CNL AVX512_ICL AVX512_SPR AVX2 FMA3 X86_V3 X86_V4"
        ),
        "OPENBLAS_CORETYPE": "Haswell",
        "OPENBLAS_NUM_THREADS": "1",
    },
    "framework": "torch",
    "triton_autotune_pin": TRITON_AUTOTUNE_PIN,
}


class PinDrift(RuntimeError):
    """A pinned value does not match what is installed or loaded."""


class PinUncensused(PinDrift):
    """No W_CELLS entry exists for this GPU class, model size and first-call shape.

    apply_autotune_pin uses a default `num_warps` instead of raising.
    """


def sha256_file(path: str, bufsize: int = 1 << 24) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(bufsize), b""):
            h.update(chunk)
    return h.hexdigest()


def weights_snapshot(size: str, hf_home: str | None = None) -> str:
    w = WEIGHTS[size]
    hf_home = hf_home or os.environ.get("HF_HOME") or os.path.join(os.path.expanduser("~"), ".cache", "huggingface")
    return os.path.join(hf_home, "hub", "models--" + w["repo"].replace("/", "--"), "snapshots", w["rev"])


# SHA-256 of each model's config.json, keyed by the first 16 hex digits of its weights hash.
CONFIG_SHA256 = {
    "ba2656339005e659": "5722eaebe049f0d5ec4c5b1d08c763c9b68cc8a4fce5997c2f0fdabb3e694886",
    "31e09a2542f45b04": "3c77625548087d790a4e0b5f222c463b9c32bbc950e7022d5b6422084d1ed18b",
    "cfc108d4b98baaa6": "0aba9a66d5293ccc014dc07695a2e880a0124c26b5407e25d0d46250a3aa39c9",
}


def assert_weights(size: str, snapshot: str | None = None) -> dict:
    """Hash the snapshot's model.safetensors and compare it with the pinned SHA-256 and size.

    Mismatched weights are reported, not rejected. Raise PinDrift if the file is missing.
    """
    w = WEIGHTS[size]
    snap = snapshot or weights_snapshot(size)
    st = os.path.join(snap, "model.safetensors")
    if not os.path.exists(st):
        raise PinDrift(
            f"{size}: no model.safetensors at {snap}. Run 'run.sh install --weights DIR', then set HF_HOME=DIR"
        )
    sha, n = sha256_file(st), os.path.getsize(st)
    word = WEIGHTS_WORDS[0] if (sha == w["sha256"] and n == w["bytes"]) else WEIGHTS_WORDS[1]
    config = os.path.join(snap, "config.json")
    if sha[:16] in CONFIG_SHA256 and not (os.path.isfile(config) and sha256_file(config) == CONFIG_SHA256[sha[:16]]):
        word = WEIGHTS_WORDS[1]
    return {
        "size": size,
        "repo": w["repo"],
        "snapshot": snap,
        "sha256": sha,
        "bytes": n,
        "rev": w["rev"],
        "pinned_sha256": w["sha256"],
        "pinned_bytes": w["bytes"],
        "word": word,
    }


def stack_report() -> dict:
    """Return installed package versions and list any that differ from STACK under `drift`."""
    got, drift = {}, []
    for pkg in ("torch", "triton", "transformers", "tokenizers", "kernels", "flash_attn"):
        dist = "flash-attn" if pkg == "flash_attn" else pkg
        try:
            got[pkg] = _md.version(dist)
        except _md.PackageNotFoundError:
            got[pkg] = None
            drift.append(f"{pkg} is not installed (expected {STACK[pkg]})")
            continue
        if got[pkg] != STACK[pkg]:
            drift.append(f"{pkg} {got[pkg]} (expected {STACK[pkg]})")
    try:
        import torch

        got["torch_version_str"], got["cuda"] = str(torch.__version__), str(torch.version.cuda)
    except ImportError:
        got["torch_version_str"], got["cuda"] = None, None
    got["drift"] = drift
    return got


def assert_stock_version() -> str:
    try:
        v = _md.version("E1")
    except _md.PackageNotFoundError:
        raise PinDrift("E1 is not installed")
    if v != STOCK["version"]:
        raise PinDrift(f"E1 {v} is installed, expected {STOCK['version']}")
    return v


def rmsnorm_autotuner():
    """Return the hub RMSNorm kernel's Triton Autotuner, or raise PinDrift if it did not load."""
    import E1.modeling as M

    if M.layer_norm is None:
        raise PinDrift("E1 couldn't load the Triton RMSNorm kernel, and PyTorch's RMSNorm gives different results")
    k = M.layer_norm.rms_norm_fn.__globals__["_layer_norm_fwd_1pass_kernel"]
    if type(k).__name__ != "Autotuner":
        raise PinDrift(
            f"_layer_norm_fwd_1pass_kernel is {type(k).__name__}, expected a Triton Autotuner. The RMSNorm kernel may "
            "be an unsupported version"
        )
    return k


def kernel_revision_report() -> dict:
    try:
        import E1.modeling as M
    except Exception as e:  # noqa: BLE001
        return {
            "file": None,
            "layer_norm_py_sha256": None,
            "rev": KERNEL["rev"],
            "drift": [f"can't import E1.modeling ({type(e).__name__})"],
        }
    if M.layer_norm is None:
        return {
            "file": None,
            "layer_norm_py_sha256": None,
            "rev": KERNEL["rev"],
            "drift": ["the RMSNorm kernel isn't loaded, so E1 uses PyTorch's RMSNorm"],
        }
    f = getattr(M.layer_norm, "__file__", None) or ""
    drift = []
    if KERNEL["rev"] not in f and "/stock/hub_kernel/" not in f:
        drift.append(f"RMSNorm kernel loaded from {f!r}, expected revision {KERNEL['rev'][:12]}")
    ln = os.path.join(os.path.dirname(f), "layer_norm.py")
    try:
        sha = sha256_file(ln)
    except OSError:
        sha = None
    if sha != KERNEL["layer_norm_py_sha256"]:
        drift.append(f"layer_norm.py has sha256 {str(sha)[:12]}, expected {KERNEL['layer_norm_py_sha256'][:12]}")
    return {"file": f, "layer_norm_py_sha256": sha, "rev": KERNEL["rev"], "drift": drift}


_EARLIER_PICKS: set = set()


def apply_autotune_pin(
    size: str, gpu_name: str | None = None, num_warps: int | None = None, first_call_shape=None, cc: str | None = None
) -> dict:
    """Restrict the hub RMSNorm kernel's autotune configs to a single `num_warps`.

    Call before the first forward. `first_call_shape` is (rows, T) of the kernel's first call,
    default (1, 202). An explicit `num_warps` must be one of the picks observed for the matching
    W_CELLS entry.
    """
    gpu = gpu_name or _device_name_now()
    shape = tuple(first_call_shape) if first_call_shape is not None else DEFAULT_FIRST_CALL_SHAPE
    try:
        cell = w_cell(size, shape, gpu)
    except PinUncensused:
        cell = None
    outcomes = {int(w) for w in cell["counts"]} if cell is not None else set()
    row = default_w_row(cc) if cell is None else None
    W = (
        (int(cell["pin"]) if cell is not None else int(TRITON_AUTOTUNE_PIN[row][size]))
        if num_warps is None
        else int(num_warps)
    )
    if cell is None:
        print(
            UNPINNED_LINE.format(
                gpu=gpu, size=size, W=W, how="as requested" if num_warps is not None else f"as on {row!r}"
            ),
            flush=True,
        )
    elif W not in outcomes | _EARLIER_PICKS:
        raise PinDrift(
            f"num_warps={W} is not among the values {sorted(outcomes)} that the original picks for this GPU, model "
            f"size and batch shape: {(cell['gpu_key_matched'], size, shape)}"
        )
    try:
        import triton
    except ImportError as e:
        raise PinDrift(f"Triton is not installed ({e}), so the RMSNorm kernel can't be configured") from e
    k = rmsnorm_autotuner()
    N = WEIGHTS[size]["hidden_size"]
    for key in list(getattr(k, "cache", {}).keys()):
        if str(key).startswith(f"({N},"):
            _EARLIER_PICKS.add(W := k.cache[key].num_warps)
    before = [c.num_warps for c in k.configs]
    k.configs = [triton.Config({}, num_warps=int(W))]
    return {
        "kernel": "_layer_norm_fwd_1pass_kernel",
        "gpu": gpu,
        "size": size,
        "num_warps": int(W),
        "pinned": True,
        "uncensused": cell is None,
        "configs_before": before,
        "size_default": num_warps is None,
        "outcome_set": sorted(outcomes),
        "cell": None
        if cell is None
        else {
            "gpu_key": cell["gpu_key_matched"],
            "size": size,
            "first_call_shape": list(shape),
            "pin": int(cell["pin"]),
            "pin_rule": cell["pin_rule"],
            "counts": cell["counts"],
            "n": cell["n"],
            "cite": (
                cell["cite"][:200] if cell is not None else f"no tested setting, so using the one for {DEFAULT_W_ROW!r}"
            ),
        },
        "shape_default": first_call_shape is None,
        "default_row": row,
        "cite": (cell["cite"][:200] if cell is not None else f"no tested setting, so using the one for {row!r}"),
    }


def autotune_readback() -> dict:
    """Return the Autotuner's configs, last-used config and timing cache.

    With a single pinned config Triton skips timing, so `cache` stays empty.
    """
    k = rmsnorm_autotuner()
    best = getattr(k, "best_config", None)
    return {
        "configs": [c.num_warps for c in k.configs],
        "best_config_num_warps": getattr(best, "num_warps", None),
        "cache": {str(key): cfg.num_warps for key, cfg in getattr(k, "cache", {}).items()},
    }


def inductor_readback() -> dict:
    """Return this process's inductor autotune settings and JIT cache directories."""
    import os

    try:
        from torch._inductor import config as ic

        tri = ic.triton
        state = {
            "autotune_pointwise": bool(getattr(tri, "autotune_pointwise", None)),
            "coordinate_descent_tuning": bool(getattr(ic, "coordinate_descent_tuning", None)),
            "max_autotune": bool(getattr(ic, "max_autotune", None)),
            "max_autotune_gemm": bool(getattr(ic, "max_autotune_gemm", None)),
            "fx_graph_cache": bool(getattr(ic, "fx_graph_cache", None)),
        }
    except Exception as e:  # noqa: BLE001
        state = {"error": repr(e)[:200]}
    cache = os.environ.get("TORCHINDUCTOR_CACHE_DIR")
    n = sum(len(f) for _, _, f in os.walk(cache)) if cache and os.path.isdir(cache) else None
    return {
        **state,
        "TORCHINDUCTOR_CACHE_DIR": cache,
        "inductor_cache_files_now": n,
        "TRITON_CACHE_DIR": os.environ.get("TRITON_CACHE_DIR"),
        "PYTHONHASHSEED": os.environ.get("PYTHONHASHSEED"),
        "pid": os.getpid(),
    }


def cpu_model() -> str | None:
    """Return the CPU model name, or None if unavailable."""
    try:
        for line in open("/proc/cpuinfo", encoding="utf-8"):
            if line.startswith("model name"):
                return line.split(":", 1)[1].strip()
    except OSError:
        return None
    return None


def assert_stock_commit() -> dict:
    """Check that E1 was installed from the pinned commit.

    The version is '1.0.0' at every commit, so read PEP 610 direct_url.json. Installs without a
    commit id are reported, not rejected.
    """
    import importlib.metadata as md
    import json

    version = assert_stock_version()
    dist = md.distribution("E1")
    raw = dist.read_text("direct_url.json")
    du = json.loads(raw) if raw else {}
    commit = (du.get("vcs_info") or {}).get("commit_id")
    if commit is None:
        why = "it has no direct_url.json" if not raw else f"installed from {du.get('url')!r} without a commit id"
        return {
            "url": du.get("url"),
            "commit_id": None,
            "version": version,
            "commit_recorded": False,
            "why": f"the installed E1's commit is unknown ({why}), but its version {version} is supported",
            "cite": "PEP 610 direct_url.json of the installed E1 distribution",
        }
    if commit != STOCK["commit"]:
        raise PinDrift(f"E1 was installed from commit {commit!r}, expected {STOCK['commit']} ({du.get('url')})")
    return {
        "url": du.get("url"),
        "commit_id": commit,
        "version": version,
        "commit_recorded": True,
        "why": None,
        "cite": "PEP 610 direct_url.json of the installed E1 distribution",
    }


def triton_cache_keys(cache_dir: str | None = None, kernel_substr: str | None = None) -> dict:
    """Report the Triton cache keys and their kernel metadata file names.

    `kernel_substr` filters by file name.
    """
    import os

    cache = cache_dir or os.environ.get("TRITON_CACHE_DIR") or os.path.expanduser("~/.triton/cache")
    keys: dict[str, list[str]] = {}
    if os.path.isdir(cache):
        for h in sorted(os.listdir(cache)):
            d = os.path.join(cache, h)
            if not os.path.isdir(d):
                continue
            names = sorted(
                f for f in os.listdir(d) if f.endswith(".json") and (kernel_substr is None or kernel_substr in f)
            )
            if names:
                keys[h] = names
    try:
        import triton

        tv = triton.__version__
    except Exception:  # noqa: BLE001
        tv = None
    return {"triton": tv, "cache_dir": cache, "n_keys": len(keys), "keys": keys}


WEIGHTS_WORDS = ("pinned", "not-pinned")  # Values of `word` returned by assert_weights.
WEIGHTS_NOTICE = "don't match the original checkpoint, so the kit's benchmarks may not apply"


def weights_words(rec: dict) -> str:
    """Format an assert_weights result as one line."""
    if rec.get("word") != WEIGHTS_WORDS[0] and rec.get("sha256") == rec.get("pinned_sha256"):
        return (
            f"WARNING: The config.json of the {rec.get('size')} weights is missing or has changed, so results can "
            "differ from the original's."
        )
    s = str(rec.get("sha256"))[:12]
    if rec.get("word") == WEIGHTS_WORDS[0]:
        return f"Verified the {rec.get('repo')}@{str(rec.get('rev'))[:12]} weights (sha256={s})"
    return (
        f"WARNING: The weights (sha256={s}) {WEIGHTS_NOTICE} ({rec.get('size')}: found {rec.get('sha256')} with "
        f"{rec.get('bytes')} bytes, expected {rec.get('pinned_sha256')} with {rec.get('pinned_bytes')} bytes)"
    )
