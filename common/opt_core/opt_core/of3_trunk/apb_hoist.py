"""Cache the key-mask bias shared by the blocks of a pairformer stack.

Follows upstream's `AttentionPairBias._prep_bias` (core/model/layers/attention_pair_bias.py).
Assumes inference-mode masks are not edited in place during a stack call. The cache holds the mask
so its memory is not reused under the same key. CUDA graph capture uses the original method, so no
cached address is baked into the graph.
"""

from __future__ import annotations

import atexit
import inspect
import os
import sys
from typing import Any, Dict, Optional

PREFIX = "[opt_core/of3_trunk.apb_hoist]"
ENV: Optional[str] = None  # Environment variable that enables the mask-bias cache.
VALUES = ("1",)
M_APB: Optional[str] = None
CONFIGURABLE = ("PREFIX", "ENV", "M_APB")
SOURCE = (
    "mask.expand((*batch_dims, -1))",
    "(self.inf * (mask - 1))[..., None, None, :]",
    "self.layer_norm_z(z)",
    "self.linear_z(z)",
    "permute_final_dims(z, [2, 0, 1])",
)


def configure(**kw) -> None:
    for k, v in kw.items():
        if k not in CONFIGURABLE:
            raise KeyError(f"{__name__}.configure: unknown setting {k!r} (known: {', '.join(CONFIGURABLE)})")
        globals()[k] = v


STATE: Dict[str, Any] = {
    "installed": False,
    "state": "off",
    "reason": "",
    "hit": 0,
    "fill": 0,
    "fallback": {},
    "patched": [],
}
_MEMO = {"key": None, "mask": None, "bias": None}


def _log(msg: str) -> None:
    sys.stderr.write(f"{PREFIX} {msg}\n")


def _count(d: dict, k, n: int = 1) -> None:
    d[k] = d.get(k, 0) + n


def requested(environ=None) -> bool:
    environ = os.environ if environ is None else environ
    if not ENV:
        return False
    v = (environ.get(ENV) or "").strip()
    if not v:
        return False
    if v not in VALUES:
        raise ValueError(f"{ENV}={v!r} is not one of {'|'.join(VALUES)}")
    return True


def serving() -> bool:
    return STATE["state"] == "on"


def _tkey(t) -> tuple:
    try:
        v = None if t.is_inference() else t._version
    except Exception as e:  # noqa: BLE001
        from ..oom import is_oom

        if is_oom(e):
            raise
        v = None
    return (t.data_ptr(), v, tuple(t.shape), t.dtype, str(t.device))


def release() -> None:
    """Drop the cached mask bias."""
    _MEMO.update(key=None, mask=None, bias=None)


def _make_prep_bias(orig, A):
    import torch

    permute_final_dims = A.permute_final_dims

    def _prep_bias(self, a, z, mask=None):
        if mask is None or (mask.is_cuda and torch.cuda.is_current_stream_capturing()):
            _count(STATE["fallback"], "no_mask" if mask is None else "capturing")
            return orig(self, a=a, z=z, mask=mask)
        batch_dims = a.shape[:-2]
        key = (_tkey(mask), tuple(batch_dims), float(self.inf))
        if _MEMO["key"] == key and _MEMO["mask"] is mask:
            mask_bias = _MEMO["bias"]
            STATE["hit"] += 1
        else:
            m = mask.expand((*batch_dims, -1))
            mask_bias = (self.inf * (m - 1))[..., None, None, :]
            _MEMO["key"], _MEMO["mask"], _MEMO["bias"] = key, mask, mask_bias
            STATE["fill"] += 1
        z = self.layer_norm_z(z)
        z = self.linear_z(z)
        z = permute_final_dims(z, [2, 0, 1])
        return [mask_bias, z]

    _prep_bias.__wrapped__ = orig
    _prep_bias._of3opt_apb_hoist = True
    return _prep_bias


def census_line() -> str:
    return (
        f"{PREFIX} LEVER name=apb_hoist state={STATE['state']}"
        + (f" reason={STATE['reason']}" if STATE["reason"] else "")
        + f" hit={STATE['hit']} fill={STATE['fill']} "
        f"fallback={','.join('%s:%d' % kv for kv in sorted(STATE['fallback'].items())) or 'none'}"
    )


def install(environ=None) -> dict:
    environ = os.environ if environ is None else environ
    if STATE["installed"] or not requested(environ):
        return STATE
    if not M_APB:
        raise RuntimeError(f"{PREFIX} not configured: the kit adapter must call configure(M_APB=) before install")
    import importlib

    A = importlib.import_module(M_APB)
    orig = A.AttentionPairBias._prep_bias
    try:
        src = inspect.getsource(orig)
        missing = [s for s in SOURCE if s not in src]
    except Exception as e:  # noqa: BLE001
        from ..oom import is_oom

        if is_oom(e):
            raise
        missing = [f"source unreadable: {type(e).__name__}"]
    if missing:
        STATE.update(installed=True, state="refused", reason="prep_bias_source_differs")
        _log(
            f"AttentionPairBias._prep_bias does not match the expected source (missing {missing}). Falling back to "
            "the original implementation."
        )
    else:
        if not getattr(orig, "_of3opt_apb_hoist", False):
            A.AttentionPairBias._prep_bias = _make_prep_bias(orig, A)
            STATE["patched"].append("AttentionPairBias._prep_bias")
        STATE.update(installed=True, state="on")
        if os.environ.get("MODEL_OPT_VERBOSE") == "1":
            _log("installed: AttentionPairBias._prep_bias now caches the key-mask bias")
    from opt_core.report import print_status

    atexit.register(lambda: print_status(census_line()))
    return STATE
