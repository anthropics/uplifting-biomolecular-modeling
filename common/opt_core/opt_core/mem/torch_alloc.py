"""Set and read back the CUDA caching allocator's policy, `PYTORCH_CUDA_ALLOC_CONF`.

Torch reads the setting at its first CUDA allocation, so export it before any CUDA work.
"""

from __future__ import annotations

import functools
import os
import re
import sys
from typing import Dict, Mapping, MutableMapping, Optional

from . import MemLeverRefused

__all__ = [
    "POLICIES", "ENV", "conf_for", "env_row", "parse_conf", "format_conf", "torch_state", "allocator_settings",
    "write_conf", "export", "effective", "facts",
]

ENV = "PYTORCH_CUDA_ALLOC_CONF"
POLICIES = ("expandable", "capped")
GC_THRESHOLD_DEFAULT = 0.5
_EXPANDABLE = "expandable_segments:True"


def conf_for(policy: str, gc_threshold: float = GC_THRESHOLD_DEFAULT) -> str:
    if policy == "expandable":
        return _EXPANDABLE
    if policy == "capped":
        g = float(gc_threshold)
        if not 0.0 < g < 1.0:
            raise ValueError(f"gc_threshold must be in (0, 1) (got {gc_threshold!r})")
        return f"{_EXPANDABLE},garbage_collection_threshold:{g:g}"
    raise MemLeverRefused("alloc", f"unknown allocator policy {policy!r} (known: {','.join(POLICIES)})")


def env_row(policy: Optional[str], gc_threshold: float = GC_THRESHOLD_DEFAULT) -> Dict[str, str]:
    if policy in (None, "", "off"):
        return {}
    return {ENV: conf_for(policy, gc_threshold)}


def parse_conf(value: Optional[str]) -> Dict[str, str]:
    out: Dict[str, str] = {}
    for item in (value or "").split(","):
        item = item.strip()
        if not item:
            continue
        if ":" not in item:
            raise ValueError(f"{ENV} entry {item!r} is not key:value")
        k, _, v = item.partition(":")
        out[k.strip()] = v.strip()
    return out


def format_conf(conf: Mapping[str, str]) -> str:
    return ",".join(f"{k}:{v}" for k, v in conf.items())


def torch_state() -> Dict[str, object]:
    """Describe torch's state in this process without importing it."""
    t = sys.modules.get("torch")
    if t is None:
        return {"imported": False, "version": None, "cuda_initialized": None, "runtime_api": None}
    cuda = getattr(t, "cuda", None)
    try:
        initialised = bool(cuda.is_initialized()) if cuda is not None else None
    except Exception:  # noqa: BLE001
        initialised = None
    mem = getattr(cuda, "memory", None)
    return {
        "imported": True,
        "version": getattr(t, "__version__", None),
        "cuda_initialized": initialised,
        "runtime_api": bool(mem is not None and hasattr(mem, "_set_allocator_settings")),
    }


def _cuda_initialized() -> Optional[bool]:
    """Return whether CUDA is initialized, or None if torch isn't imported."""
    return torch_state()["cuda_initialized"]  # type: ignore[return-value]


def allocator_settings() -> Optional[Dict[str, object]]:
    """Return the allocator's current settings, or None if unavailable."""
    t = sys.modules.get("torch")
    if t is None or not t.cuda.is_available() or not t.cuda.is_initialized():
        return None
    snap = t.cuda.memory._snapshot()
    s = snap.get("allocator_settings") if isinstance(snap, Mapping) else None
    return dict(s) if isinstance(s, Mapping) else None


def write_conf(conf: str, environ: Optional[MutableMapping[str, str]] = None, *, via: str = "env") -> None:
    """Write the allocator configuration to the environment or through torch's runtime API.

    This skips the checks in `export`.
    """
    if via not in ("env", "runtime_api"):
        raise ValueError(f"invalid write_conf via value {via!r}, expected env or runtime_api")
    conf = with_users_cap(conf, environ)
    if via == "runtime_api":
        t = sys.modules.get("torch")
        if t is None or not torch_state()["runtime_api"]:
            raise MemLeverRefused(
                "alloc",
                "runtime_api write requires torch to be imported and to provide "
                "torch.cuda.memory._set_allocator_settings",
            )
        t.cuda.memory._set_allocator_settings(conf)
    if environ is not None or via == "env":
        env = os.environ if environ is None else environ
        env[ENV] = conf


def export(
    policy: str,
    environ: Optional[MutableMapping[str, str]] = None,
    *,
    lever: str = "alloc",
    gc_threshold: float = GC_THRESHOLD_DEFAULT,
    graphs_on: bool = False,
    allow_with_graphs: bool = False,
    cuda_initialized: Optional[bool] = None,
) -> Dict[str, object]:
    """Export the policy into `environ` and return a status dict, or raise MemLeverRefused."""
    conf = conf_for(policy, gc_threshold)
    env = os.environ if environ is None else environ
    if graphs_on and not allow_with_graphs:
        raise MemLeverRefused(
            lever,
            f"{ENV}={conf} does not release memory in CUDA graph private pools, so it is not supported with graph "
            "capture enabled. Pass allow_with_graphs=True to use both",
        )
    have = env.get(ENV)
    if have and have.startswith(conf + ",") and have == with_users_cap(conf, {k: env[k] for k in env if k != ENV}):
        have = conf  # An earlier call wrote it.
    if have not in (None, "") and have != conf:
        raise MemLeverRefused(lever, f"{ENV}={have!r} is already set in the environment, expected {conf!r} or unset")
    this_process = environ is None or environ is os.environ
    inited = cuda_initialized if cuda_initialized is not None else (_cuda_initialized() if this_process else False)
    if inited:
        raise MemLeverRefused(
            lever,
            f"{ENV}={conf} has no effect because CUDA is already initialized in this process. Set it before any CUDA "
            "work",
        )
    if have == conf:
        return {"alloc": policy, "alloc_conf": conf, "alloc_export": "present"}
    write_conf(conf, env)
    return {"alloc": policy, "alloc_conf": conf, "alloc_export": "exported"}


def effective() -> Dict[str, object]:
    """Report whether the live allocator uses expandable segments."""
    torch = sys.modules.get("torch")
    if torch is None:
        return {"expandable": None, "source": "pending:torch-not-imported"}
    try:
        if not torch.cuda.is_available():
            return {"expandable": False, "source": "no-cuda"}
        if not torch.cuda.is_initialized():
            return {"expandable": None, "source": "pending:cuda-not-initialized"}
        settings = allocator_settings()
        if settings is None or "expandable_segments" not in settings:
            return {
                "expandable": False,
                "source": f"unreadable:no-allocator_settings:torch{getattr(torch, '__version__', '?')}",
            }
        return {"expandable": bool(settings.get("expandable_segments")) is True, "source": "snapshot"}
    except Exception as exc:  # noqa: BLE001
        return {
            "expandable": False,
            "source": f"unreadable:{type(exc).__name__}:torch{getattr(torch, '__version__', '?')}",
        }


def facts(policy: Optional[str], environ: Optional[MutableMapping[str, str]] = None) -> Dict[str, object]:
    env = os.environ if environ is None else environ
    eff = effective()
    e = eff["expandable"]
    return {
        "alloc": policy or None,
        "alloc_conf": env.get(ENV) or None,
        "alloc_effective": ("pending" if e is None else str(bool(e)).lower()),
        "alloc_source": eff["source"],
    }


def variable(environ: Optional[Mapping[str, str]] = None) -> str:
    """Return the environment variable that torch reads allocator settings from.

    Torch 2.10+ also reads `PYTORCH_ALLOC_CONF`, but only while `PYTORCH_CUDA_ALLOC_CONF` is unset.
    """
    env, newer = os.environ if environ is None else environ, "PYTORCH_ALLOC_CONF"
    if ENV in env or newer not in env:
        return ENV
    from ..gates import dist_version, version_tuple

    return newer if version_tuple(dist_version("torch")) >= (2, 10) else ENV


def custom_allocator() -> bool:
    """Return whether a pluggable CUDA allocator is installed."""
    return getattr(getattr(sys.modules.get("torch"), "_C", None), "_cuda_getAllocatorBackend", str)() == "pluggable"


def with_callers(row: Mapping[str, str], environ: Mapping[str, str], tag: str) -> dict:
    if ENV not in row:
        return dict(row)
    name, kept = variable(environ), row[ENV].split(",")
    for part in re.split(r",(?![^[]*\])", environ.get(name, "").replace(" ", "")):
        if part.startswith(("per_process_memory_fraction:", "garbage_collection_threshold:")):
            kept.append(part)
        elif part not in ("", "backend:native", *kept):
            _say_once(f"[{tag}] NOTE {part} in {name} is ignored, because this mode sets up PyTorch's allocator itself")
    return {**row, ENV: ",".join(kept)}


def with_users_cap(conf: str, environ: Optional[Mapping[str, str]] = None) -> str:
    """Add the user's memory cap from `PYTORCH_ALLOC_CONF`, which exporting `conf` would hide."""
    env = os.environ if environ is None else environ
    return conf if variable(env) == ENV else with_callers({ENV: conf}, env, "opt_core")[ENV]


def without_split(conf: str, tag: str) -> str:
    if re.findall(r"expandable_segments: *(\w+)", conf)[-1:] != ["True"] or "max_split_size_mb" not in conf:
        return conf
    _say_once(
        f"[{tag}] NOTE max_split_size_mb is ignored unless CUDA has already started. It wastes GPU memory in this "
        f"mode, so take it out of {variable()}"
    )
    return ",".join(part for part in conf.split(",") if "max_split_size_mb" not in part)


@functools.lru_cache(None)
def _say_once(line: str) -> None:
    print(line, file=sys.stderr)


def keep_native(tag: str, environ: Optional[MutableMapping[str, str]] = None) -> None:
    """Unset or warn about allocator variables that request cudaMallocAsync."""
    env = os.environ if environ is None else environ
    for name in (ENV, "PYTORCH_ALLOC_CONF"):
        if "cudaMallocAsync" not in env.get(name, ""):
            continue
        if environ is None and "torch" in sys.modules:  # Too late: torch picks its allocator at import.
            print(
                f"[{tag}] WARNING: {name} asks for cudaMallocAsync, under which the kit can fail. Unset "
                "it before you import torch",
                file=sys.stderr,
            )
        else:
            del env[name]
            print(
                f"[{tag}] NOTE {name} is ignored: it asks for cudaMallocAsync, and the kit needs torch's own allocator",
                file=sys.stderr,
            )


def threshold_frees() -> bool:
    conf = os.environ.get(variable(), "")
    return "garbage_collection_threshold" in conf and not (
        conf.rpartition("expandable_segments:")[2].startswith("True") or effective()["expandable"]
    )


def drop_threshold() -> None:
    torch = sys.modules["torch"]
    cap = getattr(torch.cuda, "get_per_process_memory_fraction", None)
    if not (cap and torch.cuda.get_allocator_backend() == "native" and cap() < 1 and threshold_frees()):
        return
    if "garbage_collection_threshold" in (held := (allocator_settings() or {}).get(ENV, "")):
        less = lambda conf: ",".join(part for part in conf.split(",") if "garbage_collection_threshold" not in part)
        (getattr(torch._C, "_accelerator_setAllocatorSettings", None) or torch.cuda.memory._set_allocator_settings)(
            less(held)
        )
        os.environ.update({name: less(os.environ[name]) for name in (ENV, "PYTORCH_ALLOC_CONF") if name in os.environ})
        _say_once("[opt_core] NOTE garbage_collection_threshold is off from now on, because it breaks CUDA graphs")
