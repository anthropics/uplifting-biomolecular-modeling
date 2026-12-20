"""Configure the GPU allocator for mode `big`.

Existing PYTORCH_CUDA_ALLOC_CONF and XLA settings are never overridden.
"""

from __future__ import annotations

import importlib.util
import os
import sys
from typing import Mapping, MutableMapping, Optional

from . import torch_alloc as _talloc
from .registry import Applied, Ctx, Pending, Refusal, RefusalError, off_ref, refuse, register

TORCH_CONF = _talloc.ENV
EXPANDABLE = "expandable_segments"
JAX_VARS = (
    "XLA_PYTHON_CLIENT_PREALLOCATE",
    "XLA_PYTHON_CLIENT_MEM_FRACTION",
    "XLA_PYTHON_CLIENT_ALLOCATOR",
    "XLA_FLAGS",
)
RELEASE_POLICIES = ("per_unit", "per_stage", "never")
GIB = float(1 << 30)


class _Nowhere(dict):
    """Substitute for `os.environ` that discards writes."""

    def __setitem__(self, k, v):
        pass


_NOWHERE = _Nowhere()


parse_conf = _talloc.parse_conf
format_conf = _talloc.format_conf
torch_state = _talloc.torch_state
allocator_settings = _talloc.allocator_settings


def expandable_in_force():
    """Return None if expandable segments are active, `Pending` if not yet known, else a reason."""
    t = sys.modules.get("torch")
    if t is None:
        return Pending("torch not imported yet, so the setting has not been used")
    if not t.cuda.is_available():
        return "torch.cuda is unavailable, so the setting was never used"
    if not t.cuda.is_initialized():
        return Pending("CUDA not initialized yet, so the setting has not been used")
    s = allocator_settings()
    if s is None or EXPANDABLE not in s:
        return "this torch version is too old to verify expandable_segments"
    return (
        None
        if bool(s[EXPANDABLE])
        else "allocator_settings.expandable_segments is False, so the setting did not reach the allocator"
    )


def torch_settings(environ: Optional[Mapping[str, str]] = None) -> dict:
    """Return PYTORCH_CUDA_ALLOC_CONF, raw and parsed, and the torch state."""
    environ = os.environ if environ is None else environ
    raw = environ.get(TORCH_CONF)
    try:
        parsed = parse_conf(raw)
    except ValueError as e:
        parsed = {"<malformed>": str(e)}
    return {"conf": raw, "parsed": parsed, "torch": torch_state()}


def jax_state() -> dict:
    """Return the jax import and backend state without importing jax."""
    j = sys.modules.get("jax")
    if j is None:
        return {"imported": False, "version": None, "backends_initialized": None}
    init = None
    xb = sys.modules.get("jax._src.xla_bridge")
    fn = getattr(xb, "backends_are_initialized", None)
    if callable(fn):
        try:
            init = bool(fn())
        except Exception:  # noqa: BLE001
            init = None
    elif xb is not None:
        init = bool(getattr(xb, "_backends", None))  # Older jax releases lack backends_are_initialized.
    return {"imported": True, "version": getattr(j, "__version__", None), "backends_initialized": init}


def jax_settings(environ: Optional[Mapping[str, str]] = None) -> dict:
    environ = os.environ if environ is None else environ
    out = {v: environ.get(v) for v in JAX_VARS}
    out["jax"] = jax_state()
    return out


def snapshot(environ: Optional[Mapping[str, str]] = None, *, framework: str = "torch") -> dict:
    return {"framework": framework, "torch": torch_settings(environ), "jax": jax_settings(environ)}


def _record_write(ctx: Ctx, lever: str, name: str, before, after, via: str) -> None:
    rec = ctx.record
    if rec is not None and isinstance(getattr(rec, "allocator", None), dict):
        rec.allocator.setdefault("writes", []).append(
            {"lever": lever, "name": name, "before": before, "after": after, "via": via}
        )


def _expandable_applies(ctx: Ctx) -> Optional[Refusal]:
    lever = EXPANDABLE
    raw = ctx.environ.get(TORCH_CONF)
    try:
        conf = parse_conf(raw)
    except ValueError as e:
        return refuse(lever, "conf", f"{TORCH_CONF}={raw!r}: {e}")
    pre = conf.get(EXPANDABLE)
    if pre is not None and pre.strip().lower() != "true":
        return refuse(
            lever,
            "conf",
            f"{TORCH_CONF} already sets {EXPANDABLE}:{pre}. To keep it, disable this optimization with "
            f"{off_ref(EXPANDABLE)}",
            conf=dict(conf),
        )
    if ctx.graphs:
        return refuse(
            lever,
            "graphs",
            "expandable_segments cannot be used when CUDA graph capture is enabled. Drop the graph optimizations with "
            f"compose_big(drop=...) or set {off_ref(EXPANDABLE)}. To use both, declare "
            "mem.torch_alloc.export(graphs_on=True, allow_with_graphs=True) in the kit's mode table",
        )
    st = torch_state()
    if not st["imported"] and importlib.util.find_spec("torch") is None:
        return refuse(lever, "torch", "torch cannot be imported, so the allocator setting would have no effect")
    if st["imported"] and st["cuda_initialized"]:
        if not st["runtime_api"]:
            return refuse(
                lever,
                "cuda_state",
                "CUDA is already initialized and torch.cuda.memory._set_allocator_settings is not available. Set the "
                "allocator configuration before the first CUDA call",
                torch=st,
            )
    elif not isinstance(ctx.environ, MutableMapping):
        return refuse(
            lever,
            "environ",
            "ctx.environ is read-only and CUDA is not initialized, so the allocator setting cannot be exported "
            "(pass a writable mapping such as os.environ)",
        )
    return None


@register(
    EXPANDABLE,
    family="allocator",
    exact="bitwise",
    exact_reason="the segment policy changes where tensors are stored, not their values",
    applies=_expandable_applies,
    description="PYTORCH_CUDA_ALLOC_CONF expandable_segments:True for the kit process",
    preconditions=("conf", "graphs", "torch", "cuda_state", "environ"),
    settings=(),
    scope="process",
)
def expandable_segments(ctx: Ctx) -> Applied:
    """Enable expandable segments, via the runtime API if CUDA is already initialized."""
    before = ctx.environ.get(TORCH_CONF)
    conf = parse_conf(before)
    conf[EXPANDABLE] = "True"
    after = format_conf(conf)
    st = torch_state()  # CUDA may have been initialized since `_expandable_applies` ran.
    via = "runtime_api" if (st["imported"] and st["cuda_initialized"]) else "env"
    environ = ctx.environ
    if via == "runtime_api" and not st["runtime_api"]:
        raise RefusalError(
            refuse(
                EXPANDABLE,
                "cuda_state",
                "CUDA was initialized after the precondition check, and torch does not have "
                "torch.cuda.memory._set_allocator_settings",
                torch=st,
            )
        )
    if via == "env" and not isinstance(environ, MutableMapping):
        raise RefusalError(
            refuse(EXPANDABLE, "environ", "ctx.environ is read-only: PYTORCH_CUDA_ALLOC_CONF cannot be exported")
        )
    notes = []
    _talloc.write_conf(after, environ if isinstance(environ, MutableMapping) else _NOWHERE, via=via)
    if via == "runtime_api":
        notes.append(
            "CUDA was already initialized when big mode was enabled, so the setting was applied through the runtime API"
        )
    _record_write(ctx, EXPANDABLE, TORCH_CONF, before, after, via)

    def undo():
        if isinstance(environ, MutableMapping):
            if before is None:
                environ.pop(TORCH_CONF, None)
            else:
                environ[TORCH_CONF] = before
        if via == "runtime_api":
            _talloc.write_conf(
                before if before is not None else format_conf({EXPANDABLE: "False"}), _NOWHERE, via="runtime_api"
            )

    return Applied(
        lever=EXPANDABLE,
        settings={EXPANDABLE: True, "conf": after, "applied_via": via, "cuda_graphs": bool(ctx.graphs)},
        sites=(TORCH_CONF,),
        notes=notes,
        undo=undo,
        verify=expandable_in_force,
    )


def _cache_release_applies(ctx: Ctx) -> Optional[Refusal]:
    policy = ctx.setting("cache_release", "policy", "per_unit")
    if policy not in RELEASE_POLICIES:
        return refuse("cache_release", "policy", f"policy {policy!r} is not one of {RELEASE_POLICIES}")
    return None


@register(
    "cache_release",
    family="allocator",
    exact="bitwise",
    exact_reason="releasing cached memory blocks does not change any tensor",
    applies=_cache_release_applies,
    description="torch.cuda.empty_cache at the kit's points (policy per_unit|per_stage|never)",
    preconditions=("policy",),
    settings=("policy",),
)
def cache_release(ctx: Ctx) -> Applied:
    policy = ctx.setting("cache_release", "policy", "per_unit")
    return Applied(lever="cache_release", settings={"policy": policy}, sites=("torch.cuda.empty_cache",))


def release(ctx: Ctx, point: str, *, unit: Optional[str] = None) -> bool:
    """Empty the CUDA cache if the `cache_release` policy calls for it at `point`.

    Returns True if the cache was emptied.
    """
    rec = ctx.record
    policy = None
    if rec is not None:
        for a in rec.applied:
            if a.lever == "cache_release":
                policy = a.settings.get("policy")
    if policy is None:
        return False
    want = (policy == "per_unit" and point == "unit") or (policy == "per_stage" and point in ("unit", "stage"))
    if not want:
        rec.skip("cache_release", f"policy {policy}: cache not released at {point}", unit=unit)
        return False
    t = sys.modules.get("torch")
    if t is None or not t.cuda.is_available():
        rec.fallback("cache_release", "torch.cuda unavailable: nothing released", unit=unit)
        return False
    t.cuda.empty_cache()
    rec.mark("cache_release", unit=unit, detail=point)
    return True


def reset_peak(device=None) -> bool:
    t = sys.modules.get("torch")
    if t is None or not t.cuda.is_available():
        return False
    t.cuda.reset_peak_memory_stats(device)
    return True


def counters(device=None) -> dict:
    """Return current and peak CUDA memory in GiB, with None values when unavailable."""
    t = sys.modules.get("torch")
    if t is None or not t.cuda.is_available() or _talloc.custom_allocator():
        return {
            "max_allocated_gib": None,
            "max_reserved_gib": None,
            "allocated_gib": None,
            "reserved_gib": None,
            "device": None,
        }
    dev = t.cuda.current_device() if device is None else device
    return {
        "max_allocated_gib": t.cuda.max_memory_allocated(dev) / GIB,
        "max_reserved_gib": t.cuda.max_memory_reserved(dev) / GIB,
        "allocated_gib": t.cuda.memory_allocated(dev) / GIB,
        "reserved_gib": t.cuda.memory_reserved(dev) / GIB,
        "device": str(dev),
    }


def jax_export(ctx: Ctx, lever: str, **wanted) -> dict:
    """Export XLA variables for a JAX optimization, never overriding an existing value.

    Raises RefusalError on a conflicting value, a read-only `ctx.environ`, or an already initialized
    XLA backend, which reads the variables only at startup.
    """
    out: dict = {}
    environ = ctx.environ
    st = jax_state()
    if st["backends_initialized"]:
        raise RefusalError(
            refuse(
                lever,
                "backend_initialized",
                "the XLA backend is already initialized, so exported variables would have no effect. Set them before "
                "the first JAX device call",
                jax=st,
            )
        )
    for name, value in wanted.items():
        value = str(value)
        pre = environ.get(name)
        if pre is None:
            if not isinstance(environ, MutableMapping):
                raise RefusalError(refuse(lever, "environ", f"ctx.environ is read-only: {name} cannot be exported"))
            environ[name] = value
            _record_write(ctx, lever, name, None, value, "env")
            out[name] = {"value": value, "state": "exported"}
        elif str(pre).strip().lower() == value.strip().lower():
            out[name] = {"value": pre, "state": "kept"}
        else:
            raise RefusalError(
                refuse(
                    lever,
                    f"xla.{name}",
                    f"{name}={pre!r} is already set and will not be overridden, but optimization {lever} requires "
                    f"{value!r}. Change it or disable the optimization",
                    pinned=pre,
                    wanted=value,
                )
            )
    return out
