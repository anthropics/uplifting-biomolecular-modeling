"""Set, check and restore torch's numerics flags, such as matmul precision and TF32."""

from __future__ import annotations

import contextlib
import os
from dataclasses import dataclass
from typing import Callable, List, Mapping, Optional, Sequence, Tuple

from ..gates import Gate
from . import PrecisionError, require_torch

MATMUL_PRECISIONS = ("highest", "high", "medium")  # Values accepted by torch.set_float32_matmul_precision.
AUTOCAST_DTYPES = (None, "bf16", "fp16")
_DTYPE_ATTR = {"bf16": "bfloat16", "fp16": "float16"}
# `tl.dot` input precision for fp32 operands, by matmul precision.
_INPUT_PRECISION = {"highest": "ieee", "high": "tf32", "medium": "tf32"}


class PolicyMismatch(PrecisionError):
    """Raised when live numerics flags differ from a declared policy."""

    event = "policy_mismatch"


@dataclass(frozen=True)
class Policy:
    name: str
    matmul: Optional[str] = None
    cudnn_tf32: Optional[bool] = None
    autocast: Optional[str] = None
    cudnn_benchmark: Optional[bool] = None
    note: str = ""

    def __post_init__(self):
        if self.matmul is not None and self.matmul not in MATMUL_PRECISIONS:
            raise ValueError(
                "Policy %r: matmul must be one of %s or None, not %r" % (self.name, MATMUL_PRECISIONS, self.matmul)
            )
        if self.autocast not in AUTOCAST_DTYPES:
            raise ValueError(
                "Policy %r: autocast must be one of %s, not %r" % (self.name, AUTOCAST_DTYPES, self.autocast)
            )

    def describe(self) -> dict:
        return {
            "policy": self.name,
            "matmul": _word(self.matmul),
            "cudnn_tf32": _word(self.cudnn_tf32),
            "autocast": _word(self.autocast),
            "cudnn_benchmark": _word(self.cudnn_benchmark),
        }


FP32_STRICT = Policy("fp32_strict", matmul="highest", cudnn_tf32=False, note="IEEE fp32 matmuls, no TF32 anywhere")
FP32_TF32 = Policy("fp32_tf32", matmul="high", cudnn_tf32=True, note="TF32 tensor cores for fp32 matmuls and cuDNN")
BF16_AUTOCAST = Policy(
    "bf16_autocast", autocast="bf16", note="bf16 autocast with fp32 weights, matmul precision unchanged"
)
BF16_AUTOCAST_STRICT = Policy(
    "bf16_autocast_strict",
    matmul="highest",
    cudnn_tf32=False,
    autocast="bf16",
    note="bf16 autocast with IEEE precision for fp32 operations",
)
UNTOUCHED = Policy("untouched", note="the interpreter's defaults, whatever they are (recorded, not set)")


def _word(v) -> str:
    if v is None:
        return "untouched"
    if isinstance(v, bool):
        return "on" if v else "off"
    return str(v)


def _fp32_state(torch) -> Tuple[str, bool, bool]:
    """Return (matmul precision, matmul TF32, cuDNN TF32).

    Uses `fp32_precision` when torch rejects the legacy getters.
    """
    try:
        return (
            str(torch.get_float32_matmul_precision()),
            bool(torch.backends.cuda.matmul.allow_tf32),
            bool(torch.backends.cudnn.allow_tf32),
        )
    except RuntimeError:
        mm = str(getattr(torch.backends.cuda.matmul, "fp32_precision", "ieee")) == "tf32"
        cu = str(getattr(getattr(torch.backends.cudnn, "conv", None), "fp32_precision", "ieee")) == "tf32"
        return ("high" if mm else "highest", mm, cu)


def live(torch=None) -> dict:
    torch = require_torch(torch)
    matmul, matmul_tf32, cudnn_tf32 = _fp32_state(torch)
    return {
        "matmul": matmul,
        "cudnn_tf32": cudnn_tf32,
        "matmul_tf32": matmul_tf32,
        "cudnn_benchmark": bool(torch.backends.cudnn.benchmark),
    }


def apply(policy: Policy, torch=None) -> dict:
    """Set the flags that the policy specifies and return a record of the result.

    Autocast is handled by :func:`autocast_context`.
    """
    torch = require_torch(torch)
    before = live(torch)
    if policy.matmul is not None:
        torch.set_float32_matmul_precision(policy.matmul)
    if policy.cudnn_tf32 is not None:
        torch.backends.cudnn.allow_tf32 = bool(policy.cudnn_tf32)
    if policy.cudnn_benchmark is not None:
        torch.backends.cudnn.benchmark = bool(policy.cudnn_benchmark)
    after = live(torch)
    rec = policy.describe()
    rec["changed"] = [k for k in sorted(after) if after[k] != before[k]]
    rec["live"] = "%s/matmul_tf32=%s/cudnn_tf32=%s" % (
        after["matmul"],
        _word(after["matmul_tf32"]),
        _word(after["cudnn_tf32"]),
    )
    return rec


def mismatches(policy: Policy, torch=None) -> dict:
    now = live(torch)
    out = {}
    if policy.matmul is not None and now["matmul"] != policy.matmul:
        out["matmul"] = (policy.matmul, now["matmul"])
    if policy.cudnn_tf32 is not None and now["cudnn_tf32"] != bool(policy.cudnn_tf32):
        out["cudnn_tf32"] = (bool(policy.cudnn_tf32), now["cudnn_tf32"])
    if policy.cudnn_benchmark is not None and now["cudnn_benchmark"] != bool(policy.cudnn_benchmark):
        out["cudnn_benchmark"] = (bool(policy.cudnn_benchmark), now["cudnn_benchmark"])
    return out


def expect(policy: Policy, torch=None, *, exact: bool = True) -> dict:
    """Check torch's current flags against the policy, ignoring autocast.

    With `exact=True` any difference raises PolicyMismatch. Otherwise differences are recorded as
    drift. Call this after upstream has set its own flags.
    """
    from ..report import word as _named  # noqa: PLC0415

    torch = require_torch(torch)
    diff = mismatches(policy, torch)
    if diff and exact:
        detail = ",".join("%s:declared=%s,live=%s" % (k, _word(v[0]), _word(v[1])) for k, v in sorted(diff.items()))
        raise PolicyMismatch(
            "current numerics settings differ from policy %r: %s" % (policy.name, detail),
            policy=policy.name,
            fields=detail,
        )
    rec = policy.describe()
    rec["changed"] = []
    rec["drift"] = {k: {"declared": _word(v[0]), "live": _word(v[1])} for k, v in sorted(diff.items())}
    rec["words"] = (
        [_named("numerics", "drift", *["%s:%s!=%s" % (k, _word(v[1]), _word(v[0])) for k, v in sorted(diff.items())])]
        if diff
        else []
    )
    now = live(torch)
    rec["live"] = "%s/matmul_tf32=%s/cudnn_tf32=%s" % (
        now["matmul"],
        _word(now["matmul_tf32"]),
        _word(now["cudnn_tf32"]),
    )
    return rec


def autocast_context(policy: Policy, torch=None, device_type: str = "cuda"):
    """Return an autocast context for the policy's dtype, or a null context.

    Open it only around the kit's own forward, never around upstream code.
    """
    if policy.autocast is None:
        return contextlib.nullcontext()
    torch = require_torch(torch)
    return torch.autocast(device_type=device_type, dtype=getattr(torch, _DTYPE_ATTR[policy.autocast]))


def input_precision_for(matmul_precision: str, tf32x3: bool = False) -> str:
    """Return the `tl.dot` input precision for fp32 operands."""
    if matmul_precision not in MATMUL_PRECISIONS:
        raise ValueError("matmul precision must be one of %s, not %r" % (MATMUL_PRECISIONS, matmul_precision))
    if matmul_precision == "highest" and tf32x3:
        return "tf32x3"
    return _INPUT_PRECISION[matmul_precision]


# Library TF32 overrides, which bypass the declared policy.
TF32_OVERRIDE_ENV = ("NVIDIA_TF32_OVERRIDE", "TORCH_ALLOW_TF32_CUBLAS_OVERRIDE")


def tf32_override_env(environ: Optional[Mapping[str, str]] = None) -> List[str]:
    environ = os.environ if environ is None else environ
    return sorted(k for k in environ if k in TF32_OVERRIDE_ENV)


def tf32_override_refusal(hits) -> str:
    """Return the error message for TF32 override variables that are set."""
    return "TF32 override variables are set in the environment %s, which is not supported in this mode. Unset them" % (
        list(hits),
    )


def tf32_override_gate(
    environ: Optional[Mapping[str, str]] = None, *, name: str = "tf32_override_env", exact: bool = True
) -> Gate:
    """Check the environment for TF32 override variables.

    With `exact=True`, the check fails if any of them is set, even to 0.
    """
    from ..report import word as _named  # noqa: PLC0415

    environ = os.environ if environ is None else environ
    hits = tf32_override_env(environ)
    details = {"hits": hits, "checked": list(TF32_OVERRIDE_ENV)}
    if hits and exact:
        return Gate(name=name, ok=False, reason=tf32_override_refusal(hits), details=details)
    if hits:
        return Gate(
            name=name,
            ok=True,
            details=details,
            words=(_named("tf32_override", ",".join("%s=%s" % (k, environ.get(k)) for k in hits)),),
        )
    return Gate(name=name, ok=True, details=details)


SIGNATURE_FIELDS = (
    "matmul", "matmul_tf32", "cudnn_tf32", "cudnn_deterministic", "cudnn_benchmark", "deterministic_algorithms",
    "warn_only", "autocast_gpu", "autocast_gpu_dtype", "autocast_cpu",
)
RESTORABLE_FIELDS = (
    "matmul",
    "matmul_tf32",
    "cudnn_tf32",
    "cudnn_deterministic",
    "cudnn_benchmark",
    "deterministic_algorithms",
    "warn_only",
)
PROCESS_STATE_FIELDS = ("grad_enabled",)  # Non-numerics state, restored only when listed in `process_state`.


def process_state_reader(torch=None) -> Tuple[Tuple[str, object], ...]:
    torch = require_torch(torch)
    return (("grad_enabled", bool(torch.is_grad_enabled())),)


def _process_state_names(names) -> tuple:
    names = tuple(names)
    bad = [n for n in names if n not in PROCESS_STATE_FIELDS]
    if bad:
        raise ValueError("process_state names must come from %s, not %r" % (PROCESS_STATE_FIELDS, bad))
    return names


def torch_reader(torch=None) -> Tuple[Tuple[str, object], ...]:
    torch = require_torch(torch)
    try:
        ac_on = bool(torch.is_autocast_enabled("cuda"))  # Device-generic API, torch >= 2.4.
        ac_dtype = str(torch.get_autocast_dtype("cuda")) if ac_on else "none"
        ac_cpu = bool(torch.is_autocast_enabled("cpu"))
    except TypeError:
        ac_on = bool(torch.is_autocast_enabled())
        ac_dtype = str(torch.get_autocast_gpu_dtype()) if ac_on else "none"
        ac_cpu = bool(torch.is_autocast_cpu_enabled())
    matmul, matmul_tf32, cudnn_tf32 = _fp32_state(torch)
    return (
        ("matmul", matmul),
        ("matmul_tf32", matmul_tf32),
        ("cudnn_tf32", cudnn_tf32),
        ("cudnn_deterministic", bool(torch.backends.cudnn.deterministic)),
        ("cudnn_benchmark", bool(torch.backends.cudnn.benchmark)),
        ("deterministic_algorithms", bool(torch.are_deterministic_algorithms_enabled())),
        ("warn_only", bool(torch.is_deterministic_algorithms_warn_only_enabled())),
        ("autocast_gpu", ac_on),
        ("autocast_gpu_dtype", ac_dtype),
        ("autocast_cpu", ac_cpu),
    )


READERS = {"torch": torch_reader}


def numerics_signature(
    torch=None, extra: Sequence[Tuple[str, object]] = (), reader: Optional[Callable] = None
) -> Tuple[Tuple[str, object], ...]:
    """Return the current numerics flags as (field, value) pairs, followed by `extra`."""
    reader = torch_reader if reader is None else reader
    sig = list(reader(torch))
    sig.extend((str(k), v) for k, v in extra)
    return tuple(sig)


def snapshot(torch=None, reader: Optional[Callable] = None, process_state: Sequence[str] = ()) -> dict:
    """Record the numerics signature, plus any requested process state, for :func:`restore`.

    If several pipeline stages share a process, call this once at import, outside any no_grad,
    inference_mode or autocast region.
    """
    snap = dict(numerics_signature(torch, reader=reader))
    names = _process_state_names(process_state)
    if names:
        state = dict(process_state_reader(torch))
        snap["process_state"] = {n: state[n] for n in names}
    return snap


def restore(snap, torch=None, process_state: Sequence[str] = (), clear_autocast_cache: bool = False) -> dict:
    """Restore torch numerics flags from a snapshot and report what changed.

    Autocast state is not restored, and changes to it are listed in `unrestorable`. In multi-stage
    pipelines, call this outside no_grad, inference_mode and autocast regions.
    """
    torch = require_torch(torch)
    snap = dict(snap)
    names = _process_state_names(process_state)
    now = dict(torch_reader(torch))
    differs = {k for k in RESTORABLE_FIELDS if k in snap and now.get(k) != snap[k]}
    restored = []
    if "matmul" in differs:
        torch.set_float32_matmul_precision(snap["matmul"])
        restored.append("matmul")
    if "matmul_tf32" in differs:
        torch.backends.cuda.matmul.allow_tf32 = bool(snap["matmul_tf32"])
        restored.append("matmul_tf32")
    if "cudnn_tf32" in differs:
        torch.backends.cudnn.allow_tf32 = bool(snap["cudnn_tf32"])
        restored.append("cudnn_tf32")
    if "cudnn_deterministic" in differs:
        torch.backends.cudnn.deterministic = bool(snap["cudnn_deterministic"])
        restored.append("cudnn_deterministic")
    if "cudnn_benchmark" in differs:
        torch.backends.cudnn.benchmark = bool(snap["cudnn_benchmark"])
        restored.append("cudnn_benchmark")
    if "deterministic_algorithms" in differs or "warn_only" in differs:
        torch.use_deterministic_algorithms(
            bool(snap.get("deterministic_algorithms", now["deterministic_algorithms"])),
            warn_only=bool(snap.get("warn_only", now["warn_only"])),
        )
        restored.extend([k for k in ("deterministic_algorithms", "warn_only") if k in differs])
    after = dict(torch_reader(torch))
    unrestorable = [k for k in snap if k not in RESTORABLE_FIELDS and k in after and after[k] != snap[k]]
    rec = {"restored": restored, "unrestorable": unrestorable}
    if names:
        have = snap.get("process_state")
        if not isinstance(have, dict) or any(n not in have for n in names):
            raise ValueError(
                "restore(process_state=%r): the snapshot is missing the requested process_state. Call "
                "snapshot(process_state=...) first" % (names,)
            )
        cur = dict(process_state_reader(torch))
        ps_restored = []
        if "grad_enabled" in names and cur["grad_enabled"] != bool(have["grad_enabled"]):
            torch.set_grad_enabled(bool(have["grad_enabled"]))
            ps_restored.append("grad_enabled")
        rec["process_state"] = {"restored": ps_restored}
    if clear_autocast_cache:
        torch.clear_autocast_cache()
        rec["autocast_cache"] = "cleared"
    return rec


def signature_diff(a: Sequence[Tuple[str, object]], b: Sequence[Tuple[str, object]]) -> list:
    """Return the fields that differ between two signatures, including missing ones."""
    da, db = dict(a), dict(b)
    return [k for k in list(dict.fromkeys(list(da) + list(db))) if da.get(k, _MISSING) != db.get(k, _MISSING)]


_MISSING = object()


class NumericsGuard:
    """Detect changes to the numerics signature that caches were built under."""

    EVENT = "numerics_signature_changed"

    def __init__(
        self,
        on_change: Optional[Callable[[dict], None]] = None,
        torch=None,
        extra: Callable[[], Sequence] = tuple,
        reader: Optional[Callable] = None,
    ):
        self._torch = torch
        self._extra = extra
        self._reader = reader
        self.on_change = on_change
        self.changes = 0
        self.signature = numerics_signature(torch, extra(), reader)

    def snapshot(self) -> dict:
        return dict(self.signature)

    def check(self) -> Optional[dict]:
        now = numerics_signature(self._torch, self._extra(), self._reader)
        if now == self.signature:
            return None
        changed = signature_diff(self.signature, now)
        self.changes += 1
        event = {"event": self.EVENT, "changed": changed, "n": self.changes}
        if self.on_change is not None:
            self.on_change(event)  # Let the callback drop graphs and caches before the new signature is adopted.
        self.signature = now
        return event
