"""Memory optimizations for JAX/XLA models, applied as config and environment changes.

Environment variables that are already set, or pinned by the kit, are never overridden. Do not set
both `XLA_CLIENT_MEM_FRACTION` and `XLA_PYTHON_CLIENT_MEM_FRACTION`, or JAX's CUDA plugin will fail
to initialize.
"""

from __future__ import annotations

import json
import os
from typing import Any, Mapping, Optional, Sequence

from . import allocator, peak
from .ckpt import parse_bool
from .registry import Applied, Ctx, Refusal, off_ref, refuse, register, setting_ref

# Extra environment variable prefixes captured by `xla_env_record`.
RECORD_EXTRA_PREFIXES = ("TF_", "NCCL_", "CUDA_VISIBLE_DEVICES", "TPU_")
XLA_PREFIXES = tuple(peak.XLA_PREFIXES) + RECORD_EXTRA_PREFIXES
MEM_FRACTION_VAR = "XLA_PYTHON_CLIENT_MEM_FRACTION"  # Used when neither memory fraction variable is set or pinned.
PREALLOCATE_VAR = "XLA_PYTHON_CLIENT_PREALLOCATE"
for _name in (MEM_FRACTION_VAR, PREALLOCATE_VAR):
    if _name not in peak.XLA_NAMES:
        raise ImportError(f"opt_core.mem.jax_mem: {_name} is not in opt_core.mem.peak.XLA_NAMES {peak.XLA_NAMES}")
if MEM_FRACTION_VAR not in peak.MEM_FRACTION_PRECEDENCE:
    raise ImportError(
        f"opt_core.mem.jax_mem: {MEM_FRACTION_VAR} is not in opt_core.mem.peak.MEM_FRACTION_PRECEDENCE "
        f"{peak.MEM_FRACTION_PRECEDENCE}"
    )
JAX = ("jax",)

HOOKS: dict = {
    "subbatch": ("config", "path"),
    "bucket_policy": ("buckets",),
    "xla_env": ("pinned", "requested"),
    "mem_fraction": ("pinned",),
}


class JaxMemError(RuntimeError):
    """Raised on errors in config access, sub-batch specs or bucket lookup."""


def _get_child(obj: Any, key: str):
    if isinstance(obj, Mapping):
        if key in obj:
            return obj[key]
        raise KeyError(key)
    if hasattr(obj, key):
        return getattr(obj, key)
    try:
        return obj[key]
    except (TypeError, KeyError, IndexError):
        raise KeyError(key) from None


def _set_child(obj: Any, key: str, value: Any) -> None:
    """Set `key` on `obj`, raising JaxMemError if the assignment fails."""
    if isinstance(obj, dict):
        try:
            obj[key] = value
        except Exception as e:  # noqa: BLE001
            raise JaxMemError(f"config knob {key!r} on {type(obj).__name__} is not settable: {e!r}") from None
        return
    if hasattr(obj, key):
        try:
            setattr(obj, key, value)
        except Exception as e:  # noqa: BLE001
            raise JaxMemError(f"config knob {key!r} on {type(obj).__name__} is not settable: {e!r}") from None
        return
    try:
        obj[key] = value
    except Exception as e:  # noqa: BLE001
        raise JaxMemError(f"config knob {key!r} on {type(obj).__name__} is not settable: {e!r}") from None


def get_config_path(config: Any, path: str):
    """Return the value at a dotted `path` in an attribute- or mapping-style config."""
    parts = [p for p in str(path).split(".") if p]
    if not parts:
        raise JaxMemError("empty config path")
    obj = config
    for i, key in enumerate(parts):
        try:
            obj = _get_child(obj, key)
        except KeyError:
            raise JaxMemError(f"config path {'.'.join(parts[: i + 1])!r} not found in the model's config") from None
    return obj


def set_config_path(config: Any, path: str, value: Any) -> dict:
    """Set `value` at an existing dotted `path` and return the old and new values."""
    parts = [p for p in str(path).split(".") if p]
    stock = get_config_path(config, path)
    parent = get_config_path(config, ".".join(parts[:-1])) if len(parts) > 1 else config
    _set_child(parent, parts[-1], value)
    return {"path": ".".join(parts), "stock_value": stock, "value": value}


def settable(config: Any, path: str) -> Optional[str]:
    """Return None if the knob at `path` can be set, else the reason."""
    try:
        stock = get_config_path(config, path)
        set_config_path(config, path, stock)
    except JaxMemError as e:
        return str(e)
    return None


def check_shape_spec(spec: Sequence) -> list:
    """Validate a per-shape spec `((max_tokens | None, value), ...)` and return its rows."""
    rows = list(spec)
    if not rows:
        raise JaxMemError("shape spec is empty")
    last = None
    for i, row in enumerate(rows):
        if not isinstance(row, (list, tuple)) or len(row) != 2:
            raise JaxMemError(f"shape spec row {i} {row!r} is not (max_tokens, value)")
        max_tokens = row[0]
        if max_tokens is None:
            if i != len(rows) - 1:
                raise JaxMemError(f"shape spec row {i} has max_tokens None before the last row")
            continue
        if isinstance(max_tokens, bool) or not isinstance(max_tokens, int) or max_tokens < 1:
            raise JaxMemError(f"shape spec row {i} max_tokens {max_tokens!r} is not a positive int or None")
        if last is not None and max_tokens <= last:
            raise JaxMemError(f"shape spec row {i} max_tokens {max_tokens} is not above the previous row's {last}")
        last = max_tokens
    return rows


def shape_spec_value(spec: Sequence, tokens: int):
    """Return the value of the first spec row that covers `tokens`."""
    for max_tokens, value in check_shape_spec(spec):
        if max_tokens is None or int(tokens) <= int(max_tokens):
            return value
    raise JaxMemError(f"no row of the shape spec {tuple(spec)!r} covers {tokens} tokens")


def parse_value(raw: str):
    """Parse a sub-batch setting as an int or a JSON per-shape spec."""
    s = str(raw).strip()
    if s.lstrip("-").isdigit():
        return int(s)
    v = json.loads(s)
    if isinstance(v, list):
        return tuple(tuple(r) if isinstance(r, list) else r for r in v)
    return v


def _value_kind(value: Any) -> str:
    """Classify a sub-batch value as `count` or `shape_spec`."""
    if isinstance(value, bool):
        raise JaxMemError(f"value {value!r} is neither a row count nor a per-shape spec")
    if isinstance(value, int):
        if value < 1:
            raise JaxMemError(f"row count must be >= 1 (got {value})")
        return "count"
    if isinstance(value, (list, tuple)):
        check_shape_spec(value)
        return "shape_spec"
    raise JaxMemError(f"value {value!r} is neither a row count nor a per-shape spec")


def _subbatch_applies(ctx: Ctx) -> Optional[Refusal]:
    lever = "subbatch"
    h = ctx.require(lever, "config", "path")
    if not isinstance(h["path"], str) or not h["path"].strip("."):
        return refuse(lever, "hooks.path", f"path must be a dotted config path (got {h['path']!r})")
    value = ctx.setting(lever, "value", None, cast=parse_value)
    if value is None:
        return refuse(
            lever, "value", f"value not set: set {setting_ref(lever, 'value')} to a row count or a JSON per-shape spec"
        )
    try:
        _value_kind(value)
    except JaxMemError as e:
        return refuse(lever, "value", f"malformed value: {e}")
    why = settable(h["config"], h["path"])
    if why is not None:
        return refuse(lever, "hooks.path", why)
    if get_config_path(h["config"], h["path"]) == value:
        return refuse(
            lever,
            "value",
            f"value {value!r} at {h['path']!r} is already the original value. Disable the optimization "
            f"({off_ref(lever)}) or set a different value",
        )
    return None


def mark_subbatch(ctx: Ctx, detail: Optional[str] = None) -> None:
    """Mark the `subbatch` optimization as used in `ctx.record`."""
    rec = ctx.record
    if rec is None or "subbatch" not in rec.levers:
        return
    rec.mark("subbatch", detail=detail)


@register(
    "subbatch",
    family="jax",
    exact="measured",
    exact_reason=(
        "splitting a batched op into chunks may use different XLA kernels than the full batch, so "
        "results may differ slightly"
    ),
    applies=_subbatch_applies,
    description=(
        "sets the model's sub-batch size (a row count or a per-shape shard spec) at its config path and "
        "records the original value"
    ),
    preconditions=("hooks.config", "hooks.path", "value"),
    settings=("value",),
    frameworks=JAX,
)
def subbatch(ctx: Ctx) -> Applied:
    h = ctx.require("subbatch", "config", "path")
    value = ctx.setting("subbatch", "value", None, cast=parse_value)
    rec = set_config_path(h["config"], h["path"], value)
    rec["kind"] = _value_kind(value)
    rec["stock"] = False
    config, path, stock = h["config"], h["path"], rec["stock_value"]

    def undo():
        set_config_path(config, path, stock)

    return Applied(lever="subbatch", settings=rec, sites=(h["path"],), undo=undo)


def resolve_bucket(tokens: int, buckets: Sequence[int], probe_bucket: Optional[int] = None) -> dict:
    """Return the smallest table bucket that fits `tokens`, else the probe bucket or exact size."""
    tokens = int(tokens)
    if tokens < 1:
        raise JaxMemError(f"tokens must be >= 1 (got {tokens})")
    table = [int(b) for b in buckets]
    if table != sorted(table) or len(set(table)) != len(table) or any(b < 1 for b in table):
        raise JaxMemError(f"the bucket table must be strictly increasing positive sizes (got {table})")
    for b in table:
        if tokens <= b:
            return {"tokens": tokens, "bucket": b, "padding": b - tokens, "case": "shipped"}
    if probe_bucket is not None:
        pb = int(probe_bucket)
        if table and pb <= table[-1]:
            raise JaxMemError(f"probe bucket {pb} must be larger than the largest default bucket ({table[-1]})")
        if pb < tokens:
            raise JaxMemError(f"probe bucket {pb} is too small for {tokens} tokens")
        return {"tokens": tokens, "bucket": pb, "padding": pb - tokens, "case": "probe"}
    return {"tokens": tokens, "bucket": tokens, "padding": 0, "case": "exact"}


def bucket_for(ctx: Ctx, tokens: int) -> dict:
    """Resolve the bucket for `tokens` and mark `bucket_policy` as used in `ctx.record`.

    Requires `bucket_policy` to be applied.
    """
    a = None
    for x in ctx.record.applied if ctx.record is not None else ():
        if x.lever == "bucket_policy":
            a = x
    if a is None:
        raise JaxMemError("bucket_policy is not applied on this record")
    r = resolve_bucket(tokens, a.settings["table"], a.settings.get("probe_bucket"))
    if r["case"] == "probe":
        a.notes.append(f"using non-default probe bucket {r['bucket']} for {tokens} tokens (padding {r['padding']})")
    ctx.record.mark("bucket_policy", detail=f"tokens={tokens} bucket={r['bucket']} case={r['case']}")
    return r


def _bucket_policy_applies(ctx: Ctx) -> Optional[Refusal]:
    lever = "bucket_policy"
    h = ctx.require(lever, "buckets")
    table = h["buckets"]
    if isinstance(table, (str, bytes)) or not isinstance(table, (list, tuple)) or not table:
        return refuse(
            lever,
            "hooks.buckets",
            f"buckets must be a non-empty sequence of the model's default bucket sizes, got {table!r}",
        )
    probe = ctx.setting(lever, "probe_bucket", None, cast=int)
    if probe is None:
        return refuse(
            lever,
            "probe_bucket",
            f"no probe bucket given. Set {setting_ref(lever, 'probe_bucket')} to a size above the largest default "
            "bucket, or disable this optimization",
        )
    try:
        resolve_bucket(1, table, None)
        resolve_bucket(int(table[-1]) + 1, table, probe)
    except (JaxMemError, TypeError, ValueError) as e:
        return refuse(lever, "probe_bucket", str(e) or repr(e))
    return None


@register(
    "bucket_policy",
    family="jax",
    exact="measured",
    exact_reason=(
        "a probe bucket pads inputs that the original code compiles at their exact size, so results may differ slightly"
    ),
    applies=_bucket_policy_applies,
    description="an extra compilation bucket (probe_bucket) for inputs larger than the default buckets",
    preconditions=("hooks.buckets", "probe_bucket"),
    settings=("probe_bucket",),
    frameworks=JAX,
    scope="process",
)
def bucket_policy(ctx: Ctx) -> Applied:
    table = [int(b) for b in ctx.hook("bucket_policy", "buckets")]
    probe = int(ctx.setting("bucket_policy", "probe_bucket", None, cast=int))
    return Applied(
        lever="bucket_policy",
        settings={"table": table, "probe_bucket": probe, "stock": False},
        sites=("hooks.buckets",),
        notes=[f"probe bucket {probe} added above the largest default bucket ({table[-1]})"],
    )


def xla_env_record(environ: Optional[Mapping[str, str]] = None) -> dict:
    """Snapshot the XLA, JAX, TF, NCCL and device environment variables, sorted."""
    env = os.environ if environ is None else environ
    rec = dict(peak.xla_env(env))
    rec.update({k: env[k] for k in env if k.startswith(RECORD_EXTRA_PREFIXES)})
    return {k: rec[k] for k in sorted(rec)}


def mem_fraction_name(environ: Mapping[str, str], pinned: Optional[Mapping[str, str]] = None) -> str:
    """Return the memory fraction variable to use.

    Prefer a name already in `environ`, then a pinned one, then `MEM_FRACTION_VAR`.
    """
    for source in (environ, pinned or {}):
        for name in peak.MEM_FRACTION_PRECEDENCE:
            if name in source:
                return name
    return MEM_FRACTION_VAR


def mem_fraction_conflict(environ: Mapping[str, str]) -> Optional[dict]:
    """Return both memory fraction variables if both are set, else None.

    The CUDA plugin does not initialize with both set.
    """
    both = {n: environ[n] for n in peak.MEM_FRACTION_PRECEDENCE if n in environ}
    return both if len(both) == len(peak.MEM_FRACTION_PRECEDENCE) else None


def xla_env_check(
    pinned: Mapping[str, str],
    environ: Optional[Mapping[str, str]] = None,
    requested: Optional[Mapping[str, str]] = None,
) -> dict:
    """Compare requested and live values against the pinned XLA variables.

    The comparison ignores case and surrounding whitespace, as in `allocator.jax_export`.
    """
    env = os.environ if environ is None else environ
    requested = dict(requested or {})
    collisions, live, unset = {}, {}, []
    for k, v in pinned.items():
        if k in requested and not _same(requested[k], v):
            collisions[k] = {"pinned": v, "requested": requested[k]}
        if k not in env:
            unset.append(k)
        elif not _same(env[k], v):
            live[k] = {"pinned": v, "live": env[k]}
    return {
        "ok": not collisions,
        "collisions": collisions,
        "live_differs": live,
        "unset_pins": unset,
        "record": xla_env_record(env),
    }


def _same(a: Any, b: Any) -> bool:
    return str(a).strip().lower() == str(b).strip().lower()


def _drift_notes(chk: Mapping) -> list:
    return [
        f"environment variable {k}={v['live']} differs from the expected value {v['pinned']}"
        for k, v in chk["live_differs"].items()
    ]


def _xla_env_applies(ctx: Ctx) -> Optional[Refusal]:
    lever = "xla_env"
    h = ctx.require(lever, "pinned")
    if not isinstance(h["pinned"], Mapping):
        return refuse(
            lever,
            "hooks.pinned",
            "pinned must be a mapping of the model's required environment variables (got "
            f"{type(h['pinned']).__name__})",
        )
    requested = ctx.hook(lever, "requested")
    if requested is not None and not isinstance(requested, Mapping):
        return refuse(lever, "hooks.requested", "requested must be a mapping of variable to value, or None")
    chk = xla_env_check(h["pinned"], ctx.environ, requested)
    for k, v in chk["collisions"].items():
        return refuse(
            lever,
            f"xla.{k}",
            f"{k}={v['requested']!r} was requested, but the kit requires {v['pinned']!r}. The value is not "
            "overridden. Change the kit's required value or remove the request",
            pinned=v["pinned"],
            requested=v["requested"],
        )
    return None


@register(
    "xla_env",
    family="jax",
    exact="bitwise",
    exact_reason="records the environment without changing it",
    applies=_xla_env_applies,
    description=(
        "records the XLA / JAX environment, fails if a requested value conflicts with a required one, and "
        "notes values that differ"
    ),
    preconditions=("hooks.pinned", "hooks.requested", "xla"),
    settings=(),
    frameworks=JAX,
    scope="process",
)
def xla_env(ctx: Ctx) -> Applied:
    chk = xla_env_check(ctx.hook("xla_env", "pinned"), ctx.environ, ctx.hook("xla_env", "requested"))
    return Applied(
        lever="xla_env",
        settings={
            "record": chk["record"],
            "pinned": dict(ctx.hook("xla_env", "pinned")),
            "unset_pins": chk["unset_pins"],
            "live_differs": chk["live_differs"],
            "stock": True,
        },
        sites=("environ",),
        notes=_drift_notes(chk),
    )


def _fraction_str(f: float) -> str:
    s = f"{float(f):.4f}".rstrip("0")
    return s + "0" if s.endswith(".") else s


def _mem_fraction_wanted(ctx: Ctx) -> dict:
    f = ctx.setting("mem_fraction", "fraction", None, cast=float)
    pre = ctx.setting("mem_fraction", "preallocate", None, cast=parse_bool)
    pinned = ctx.hook("mem_fraction", "pinned", None)
    wanted = {mem_fraction_name(ctx.environ, pinned if isinstance(pinned, Mapping) else None): _fraction_str(f)}
    if pre is not None:
        wanted[PREALLOCATE_VAR] = "true" if pre else "false"
    return wanted


def _mem_fraction_applies(ctx: Ctx) -> Optional[Refusal]:
    lever = "mem_fraction"
    h = ctx.require(lever, "pinned")
    if not isinstance(h["pinned"], Mapping):
        return refuse(
            lever,
            "hooks.pinned",
            "pinned must be a mapping of the model's required environment variables (got "
            f"{type(h['pinned']).__name__})",
        )
    f = ctx.setting(lever, "fraction", None, cast=float)
    if f is None:
        return refuse(lever, "fraction", f"fraction not set: set {setting_ref(lever, 'fraction')} to a value > 0")
    if isinstance(f, bool) or not isinstance(f, (int, float)) or not float(f) > 0:
        return refuse(lever, "fraction", f"fraction must be numeric and > 0 (got {f!r})")
    unified = ctx.setting(lever, "unified_memory", False, cast=parse_bool)
    if float(f) > 1 and not unified:
        return refuse(
            lever,
            "unified_memory",
            f"fraction {f} above 1 requires unified memory: enable the model's unified-memory setting, then set "
            "unified_memory=1",
        )
    ctx.setting(lever, "preallocate", None, cast=parse_bool)  # Parse now so that a malformed value is rejected here.
    both = mem_fraction_conflict(ctx.environ)
    if both is not None:
        return refuse(
            lever,
            "xla.MEM_FRACTION",
            "both "
            + " and ".join(peak.MEM_FRACTION_PRECEDENCE)
            + " are set, but the CUDA plugin does not initialize with both (jax falls back to the CPU backend). "
            "Unset one of them in the kit's environment. The memory fraction was not exported",
            present=both,
        )
    wanted = _mem_fraction_wanted(ctx)
    for k, v in wanted.items():
        if k in h["pinned"] and not _same(h["pinned"][k], v):
            return refuse(
                lever,
                f"pins.{k}",
                f"the kit requires {k}={h['pinned'][k]!r}, but the optimization sets {v!r}. The value is not "
                "overridden. Change the kit's required value or disable the optimization",
                pinned=h["pinned"][k],
                wanted=v,
            )
    return None


@register(
    "mem_fraction",
    family="jax",
    exact="bitwise",
    exact_reason="changes only the size of the client allocator's reservation, not the numerics",
    applies=_mem_fraction_applies,
    description=(
        "sets the XLA client memory fraction (and optionally preallocation) under whichever of "
        "XLA_CLIENT_MEM_FRACTION or XLA_PYTHON_CLIENT_MEM_FRACTION is already set or required, "
        "and fails if both are set"
    ),
    preconditions=("hooks.pinned", "fraction", "unified_memory", "preallocate", "pins", "xla"),
    settings=("fraction", "preallocate", "unified_memory"),
    frameworks=JAX,
    scope="process",
)
def mem_fraction(ctx: Ctx) -> Applied:
    wanted = _mem_fraction_wanted(ctx)
    # `allocator.jax_export` raises if a variable is already set to a different value.
    exported = allocator.jax_export(ctx, "mem_fraction", **wanted)
    chk = xla_env_check(ctx.hook("mem_fraction", "pinned"), ctx.environ)
    return Applied(
        lever="mem_fraction",
        settings={
            "fraction": float(ctx.setting("mem_fraction", "fraction", None, cast=float)),
            "wanted": wanted,
            "exported": exported,
            "stock": all(v["state"] == "kept" for v in exported.values()),
        },
        sites=tuple(wanted),
        notes=_drift_notes(chk),
    )
