"""Optionally keep the Triton and Inductor JIT caches in a persistent directory."""

from __future__ import annotations

import atexit
import os
import shutil
import tempfile
from pathlib import Path
from typing import Dict, Optional

from .report import warn

ENV_ROOT, ENV_KEY = "MODEL_OPT_JIT_ROOT", "MODEL_OPT_STACK_KEY"
CACHES = (("TRITON_CACHE_DIR", "triton"), ("TORCHINDUCTOR_CACHE_DIR", "inductor"))


def cache_key(torch=None, environ=None) -> str:
    """Return a key for the torch and CUDA versions and target GPU, without initializing CUDA."""
    env = os.environ if environ is None else environ
    ver, cu = None, None
    if torch is not None:
        ver, cu = str(torch.__version__), getattr(getattr(torch, "version", None), "cuda", None)
    else:
        import sys

        t = sys.modules.get("torch")
        if t is not None:
            ver, cu = str(t.__version__), getattr(getattr(t, "version", None), "cuda", None)
        else:
            ver, cu = _torch_version_file()  # Read the versions without importing torch.
            if ver is None:
                try:
                    import importlib.metadata as md

                    ver = md.version("torch")
                except Exception:  # noqa: BLE001
                    ver = "unknown"
    local = ver.split("+")[1] if "+" in ver else ""
    cu = (cu or (local if local.startswith("cu") else "") or "none").replace(".", "").replace("cu", "")
    arch = (env.get("MODEL_OPT_TARGET_GPU") or "gpu").strip().lower()
    return f"torch{ver.split('+')[0]}-cu{cu}-{arch}"


def _torch_version_file():
    try:
        import importlib.util, re

        spec = importlib.util.find_spec("torch")
        loc = os.path.dirname(spec.origin) if spec and spec.origin else None
        src = open(os.path.join(loc, "version.py"), encoding="utf-8").read() if loc else ""
        v = re.search(r"^__version__\s*=\s*['\"]([^'\"]+)['\"]", src, re.M)
        c = re.search(r"^cuda\s*[:=][^'\"\n]*['\"]([\d.]+)['\"]", src, re.M)
        return (v.group(1) if v else None), (c.group(1) if c else None)
    except Exception:  # noqa: BLE001
        return None, None


def _usable(folder: str) -> str:
    """Return `folder` if it exists or can be created, else a temporary directory.

    The fallback keeps compilation from failing.
    """
    nearest = next(filter(os.path.exists, Path(folder).absolute().parents))
    if os.path.isdir(folder) or (nearest.is_dir() and os.access(nearest, os.W_OK)):
        return folder
    warn(
        f"{ENV_ROOT} is not writable, so GPU kernels are compiled again in each run. Set it to a new private directory"
    )
    atexit.register(shutil.rmtree, private := tempfile.mkdtemp(prefix="chai1_opt_jit_"), ignore_errors=True)
    return private


def apply(environ=None, torch=None) -> Dict[str, Optional[str]]:
    """Default the cache paths to subdirectories of `MODEL_OPT_JIT_ROOT`, if it is set."""
    env = os.environ if environ is None else environ
    root = env.get(ENV_ROOT) or None
    out: Dict[str, object] = {"root": root, "key": None, "set": []}
    if root:
        key = env.get(ENV_KEY) or cache_key(torch, env)
        out["key"] = key
        for var, leaf in CACHES:
            if not env.get(var):
                folder = os.path.join(root, key, leaf)
                env[var] = _usable(folder) if environ is None else folder
                out["set"].append(var)
    for var, _ in CACHES:
        out[var] = env.get(var) or None
    return out


def note(facts: Dict[str, object]) -> str:
    if facts.get("root"):
        how = f"{ENV_ROOT}={facts['root']} key={facts['key']}" + (
            f" (set by the kit: {','.join(facts['set'])})" if facts.get("set") else " (already set in the environment)"
        )
    else:
        how = f"{ENV_ROOT} is not set, using the libraries' defaults"
    dirs = " ".join(f"{v}={facts.get(v) or '(default)'}" for v, _ in CACHES)
    return f"JIT caches: {dirs} ({how})"
