"""Read, classify and temporarily set torch's numerics flags for sequence models."""

from __future__ import annotations

import contextlib
import os
import sys
from typing import Iterator, List, Mapping, Optional

from ..gates import Gate
from ..precision import FrameworkMissing as TorchUnavailable
from ..precision import require_torch

CLASSES = ("det", "tf32-matmul", "prod+benchmark", "fp32-conv", "prod")
READBACK_KEYS = (
    "matmul_allow_tf32",
    "cudnn_allow_tf32",
    "cudnn_benchmark",
    "cudnn_deterministic",
    "deterministic_algorithms",
    "deterministic_algorithms_warn_only",
    "float32_matmul_precision",
    "autocast_gpu_dtype",
    "cublas_workspace_config",
)
CUBLAS_ENV = "CUBLAS_WORKSPACE_CONFIG"
SIGNATURE_TO_READBACK = {
    "matmul_tf32": "matmul_allow_tf32",
    "cudnn_tf32": "cudnn_allow_tf32",
    "cudnn_benchmark": "cudnn_benchmark",
    "cudnn_deterministic": "cudnn_deterministic",
    "deterministic_algorithms": "deterministic_algorithms",
    "warn_only": "deterministic_algorithms_warn_only",
    "matmul": "float32_matmul_precision",
}


class NumericsResidue(AssertionError):
    """Raised when a numerics setting changes across a call."""


def _policy():
    from ..precision import policy  # noqa: PLC0415

    return policy


try:
    from ..precision.policy import TF32_OVERRIDE_ENV, tf32_override_env, tf32_override_gate, tf32_override_refusal
except ImportError:
    TF32_OVERRIDE_ENV = ("NVIDIA_TF32_OVERRIDE", "TORCH_ALLOW_TF32_CUBLAS_OVERRIDE")

    def tf32_override_env(environ: Optional[Mapping[str, str]] = None) -> List[str]:
        environ = os.environ if environ is None else environ
        return sorted(k for k in environ if k in TF32_OVERRIDE_ENV)

    def tf32_override_refusal(hits) -> str:
        return (
            "TF32 override variables are set in the environment %s, which is not supported in this mode. Unset them"
            % (list(hits),)
        )

    def tf32_override_gate(environ: Optional[Mapping[str, str]] = None, *, name: str = "tf32_override_env") -> Gate:
        """Return a `Gate` that fails if any TF32 override variable is set."""
        hits = tf32_override_env(environ)
        if hits:
            return Gate(
                name=name,
                ok=False,
                reason=tf32_override_refusal(hits),
                details={"hits": hits, "checked": list(TF32_OVERRIDE_ENV)},
            )
        return Gate(name=name, ok=True, details={"hits": [], "checked": list(TF32_OVERRIDE_ENV)})


def _default_autocast_gpu_dtype(torch) -> Optional[str]:
    if hasattr(torch, "get_autocast_dtype"):
        return str(torch.get_autocast_dtype("cuda"))
    if hasattr(torch, "get_autocast_gpu_dtype"):
        return str(torch.get_autocast_gpu_dtype())
    return None


def _read(torch, environ: Optional[Mapping[str, str]] = None) -> dict:
    environ = os.environ if environ is None else environ
    sig = dict(_policy().numerics_signature(torch))
    out = {}
    for field, key in SIGNATURE_TO_READBACK.items():
        v = sig[field]
        out[key] = str(v) if key == "float32_matmul_precision" else bool(v)
    out["autocast_gpu_dtype"] = _default_autocast_gpu_dtype(torch)
    out["cublas_workspace_config"] = environ.get(CUBLAS_ENV)
    return {k: out[k] for k in READBACK_KEYS}


def readback(environ: Optional[Mapping[str, str]] = None, torch=None) -> dict:
    """Return torch's current numerics settings, keyed by `READBACK_KEYS`."""
    return _read(require_torch(torch), environ)


def readback_if_loaded(environ: Optional[Mapping[str, str]] = None) -> Optional[dict]:
    """Return readback() if torch is already imported, else None."""
    torch = sys.modules.get("torch")
    if torch is None:
        return None
    return _read(torch, environ)


def classify(rb: Mapping) -> str:
    """Return the `CLASSES` entry that describes a `readback()` result."""
    if rb.get("cudnn_deterministic") or rb.get("deterministic_algorithms"):
        return "det"
    if rb.get("matmul_allow_tf32") or str(rb.get("float32_matmul_precision", "highest")) != "highest":
        return "tf32-matmul"
    if rb.get("cudnn_benchmark"):
        return "prod+benchmark"
    if not rb.get("cudnn_allow_tf32"):
        return "fp32-conv"
    return "prod"


def line_fields(rb: Optional[Mapping]) -> dict:
    return {"numerics": classify(rb) if rb is not None else "unread"}


@contextlib.contextmanager
def scoped_tf32(matmul: Optional[bool] = None, cudnn: Optional[bool] = None, torch=None) -> Iterator[dict]:
    """Set the given TF32 flags for the block, then restore them.

    `None` leaves a flag untouched.
    """
    policy = _policy()
    torch = require_torch(torch)
    found = {}
    keep = {}
    if matmul is not None or cudnn is not None:
        snap = policy.snapshot(torch)
        if matmul is not None:
            found["matmul_allow_tf32"] = bool(snap["matmul_tf32"])
            keep["matmul"] = snap["matmul"]
            keep["matmul_tf32"] = snap["matmul_tf32"]
        if cudnn is not None:
            found["cudnn_allow_tf32"] = bool(snap["cudnn_tf32"])
            keep["cudnn_tf32"] = snap["cudnn_tf32"]
        policy.apply(
            policy.Policy(
                "scoped_tf32",
                matmul=(None if matmul is None else ("high" if matmul else "highest")),
                cudnn_tf32=(None if cudnn is None else bool(cudnn)),
            ),
            torch,
        )
    try:
        yield dict(found)
    finally:
        if keep:
            policy.restore(keep, torch)


def assert_unchanged(before: Mapping, after: Mapping, what: str = "numerics switches") -> None:
    moved = {k: (before[k], after.get(k)) for k in before if after.get(k) != before[k]}
    if moved:
        raise NumericsResidue("%s changed across the call {name: (before, after)} = %s" % (what, moved))


__all__ = [
    "CLASSES", "CUBLAS_ENV", "NumericsResidue", "READBACK_KEYS", "SIGNATURE_TO_READBACK", "TF32_OVERRIDE_ENV",
    "TorchUnavailable", "assert_unchanged", "classify", "line_fields", "readback", "readback_if_loaded",
    "require_torch", "scoped_tf32", "tf32_override_env", "tf32_override_gate", "tf32_override_refusal",
]
