# Copyright 2026 Anthropic PBC
# SPDX-License-Identifier: Apache-2.0
"""Detect user code and edited upstream source files."""

from __future__ import annotations

import functools
import hashlib
import importlib.util
import inspect
import os
import re
import sys
import traceback
from pathlib import Path

from . import _core

LIBRARIES = {
    *sys.stdlib_module_names, __package__, "atomworks", "rf3", "foundry", "beartype", "biotite", "einops", "jaxtyping",
    "numpy", "omegaconf", "pandas", "opt_core", "opt_einsum", "pygments", "rdkit", "scipy", "toolz", "torch", "tqdm",
} - {"unittest"}
# Hashes of upstream files at the pinned commit.
COMMAND_FILES = {
    "rf3/cli.py": "8f18eaf2eefb27c8",
    "rf3/inference.py": "069713c9f786d89f",
    "rf3/inference_engines/rf3.py": "292bba9feae83d60",
    "rf3/trainers/rf3.py": "d4f93f826e003359",
    "foundry/inference_engines/base.py": "fcb76d4a8f5fbf4d",
    "foundry/trainers/fabric.py": "fe06a3aba5e34098",
}
NETWORK_FILES = {
    "rf3/model/**/*.py": "8bcea16b795ab597",
    "foundry/model/**/*.py": "d6a50b4f6d823873",
    "foundry/utils/rotation_augmentation.py": "7b049d061735105e",
}
ADDED = set()  # Prefixes, ending in a dot, of the modules that the user has added to upstream's packages.
PATCHED = ("RF3_structure.py", "af3_diffusion_transformer.py")
STATE = {"as_stock": False}
NEEDS_ONE_GPU = "[rosettafold3-opt] NEEDS ONE GPU"


SLOWER = "This is slower, and a large input may run out of GPU memory."
COST = f"{SLOWER} In fast and big modes, bond lengths also become less accurate."


@functools.cache
def as_stock(why: str, more: str = COST) -> None:
    STATE["as_stock"] = True
    STATE.setdefault("warnings", []).append(f"[rosettafold3-opt] WARNING {why}. {more}")
    print(STATE["warnings"][-1], file=sys.stderr, flush=True)


@functools.cache
def warn_once(text: str) -> None:
    print(f"[rosettafold3-opt] WARNING {text}", file=sys.stderr, flush=True)


def ask_for_one_gpu() -> None:
    """On several GPUs, log the line that makes pred start again on one."""
    if "ROWPAIR_RANK" in os.environ:
        print(NEEDS_ONE_GPU, file=sys.stderr, flush=True)


def from_script(code) -> bool:
    """Return whether a callable, or anything it wraps, comes from user code.

    Functions are checked by their globals because `functools.wraps` copies `__module__`.
    """
    home = str(
        code.__globals__.get("__name__")
        if inspect.isfunction(code)
        else (code if inspect.isclass(code) else type(code)).__module__
    )
    if home.partition(".")[0] not in LIBRARIES and not home.startswith(("_cython", "fpf_rf3_")):
        return True
    if ADDED and f"{home}.".startswith(tuple(ADDED)):
        return True
    return any(
        callable(inner := getattr(code, name, None)) and from_script(inner)
        for name in ("__wrapped__", "__func__", "func")
    )


def holds_a_scripts_code(
    pipeline, used: tuple = ("atomworks.ml.", "atomworks.io.", "rf3.data.", "rf3.utils.inference")
) -> bool:
    found, seen = [pipeline], set()
    for name, module in list(sys.modules.items()):
        if name.startswith(used):
            found += filter(callable, vars(module).values())
    if any(isinstance(x, functools.partial) for x in found):
        return True
    for x in (x for x in found if id(x) not in seen):
        seen.add(id(x))
        if callable(x := getattr(x, "__func__", x)) and from_script(x):
            return True
        if isinstance(x, (list, tuple, dict)):
            found += x.values() if isinstance(x, dict) else x
        elif not inspect.isfunction(x) and str(getattr(x, "__module__", "")).startswith(("atomworks.", "rf3.")):
            found += getattr(x, "__dict__", {}).values()
    return False


def _digest(pattern: str) -> str:
    package, _, below = pattern.partition("/")
    spec = sys.modules[package].__spec__ if package in sys.modules else importlib.util.find_spec(package)
    files = sorted(Path(spec.origin).parent.glob(below)) if spec and spec.origin else []
    files = [path for path in files if path.name[0] != "." and ".ipynb_checkpoints" not in path.parts]
    return hashlib.sha256(
        b"".join(path.read_bytes() for path in files if path.is_file() and path.name not in PATCHED)
    ).hexdigest()[:16]


def pinned(module) -> bool:
    """Return whether `module`, one of COMMAND_FILES, was loaded from an unedited file."""
    digest = hashlib.sha256(Path(module.__file__).read_bytes()).hexdigest()
    return digest.startswith(COMMAND_FILES[module.__name__.replace(".", "/") + ".py"])


def edited_model(site_packages: str) -> list:
    """Return model file patterns that differ from the pinned commit.

    Many optimizations of every mode restate those files.
    """
    whole = Path(site_packages, "rf3/model/layers/pairformer_layers.py").exists()
    return [pattern for pattern, digest in NETWORK_FILES.items() if whole and _digest(pattern) != digest]


def _only_the_command() -> bool:
    if os.path.basename(sys.argv[0]) != "rf3" and sys.orig_argv[1:3] != ["-m", "rf3.cli"]:
        return False
    if all(_digest(file) == digest for file, digest in COMMAND_FILES.items()):
        configs = (
            file.read_text("latin-1")
            for file in Path(importlib.util.find_spec("rf3").origin).parent.glob("configs/inference_engine/[!.]*.yaml")
        )
        callers = {frame.f_globals.get("__name__") for frame, _ in traceback.walk_stack(sys._getframe())}
        if "site" not in callers and not re.search(r"\b_target_\b(?!(: |=)rf3\.)", " ".join([*sys.argv, *configs])):
            return True
    return False


COMMAND = _only_the_command() and not _core.load("mem.torch_alloc").custom_allocator()
