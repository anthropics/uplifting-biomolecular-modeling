"""Fall back to upstream code when an input is too large for the fused kernels to index."""

from __future__ import annotations

import types
from collections import Counter

INT32_BOUND = 2**31
INT64_BOUND = 2**63  # Bound for kernels with 64-bit offsets, never reached in practice.
CTR = Counter()
_G = {
    "installed": False,
    "stock": False,
    "bound_tokens": None,
    "bound": None,
    "int32_bound_tokens": None,
    "sizes": None,
    "wrapped": [],
    "model_id": None,
}


class GuardRefused(RuntimeError):
    pass


def bound_tokens(hidden_size: int, intermediate_size: int, bound: int = INT32_BOUND) -> int:
    """Return the token count at which the widest activation reaches `bound` elements."""
    width = max(int(hidden_size), int(intermediate_size))
    if width <= 0:
        raise GuardRefused(f"The layer width must be positive, got {width}")
    return -(-bound // width)


def route_to_stock(tokens: int, hidden_size: int, intermediate_size: int, bound: int = INT32_BOUND) -> bool:
    """Return True if the widest activation reaches `bound` elements."""
    return int(tokens) * max(int(hidden_size), int(intermediate_size)) >= bound


def _wrap_outer(obj, name, bound, sizes):
    ew1_bound = obj.__dict__[name]
    stock_fn = getattr(type(obj), name)

    def guarded(self, input_ids, *args, **kwargs):
        tokens = int(input_ids.numel()) if hasattr(input_ids, "numel") else int(input_ids.shape[0] * input_ids.shape[1])
        CTR["forwards"] += 1
        if tokens > CTR.get("max_tokens_seen", 0):
            CTR["max_tokens_seen"] = tokens
        if route_to_stock(tokens, sizes["hidden_size"], sizes["intermediate_size"], INT32_BOUND):
            CTR["above_int32_bound_forwards"] += 1
        if route_to_stock(tokens, sizes["hidden_size"], sizes["intermediate_size"], bound):
            CTR["stock_path_forwards"] += 1
            CTR["stock_path_tokens_last"] = tokens
            _G["stock"] = True
            try:
                return stock_fn(self, input_ids, *args, **kwargs)
            finally:
                _G["stock"] = False
        return ew1_bound(input_ids, *args, **kwargs)

    guarded._guard_outer = True
    guarded._guard_inner_fn = ew1_bound
    obj.__dict__[name] = types.MethodType(guarded, obj)
    return (obj, name, ew1_bound)


def _wrap_inner(obj, name):
    ew1_bound = obj.__dict__[name]
    stock_fn = getattr(type(obj), name)

    def guarded(self, *args, **kwargs):
        if _G["stock"]:
            CTR["stock_path_sites"] += 1
            return stock_fn(self, *args, **kwargs)
        return ew1_bound(*args, **kwargs)

    guarded._guard_inner = True
    obj.__dict__[name] = types.MethodType(guarded, obj)
    return (obj, name, ew1_bound)


def install(model, ew1_state: dict, hidden_size: int, intermediate_size: int, bound: int = INT32_BOUND) -> dict:
    """Wrap the fused-kernel methods so oversized inputs fall back to upstream."""
    if _G["installed"]:
        raise GuardRefused("The batch size check is already installed. Call uninstall() first")
    sizes = {"hidden_size": int(hidden_size), "intermediate_size": int(intermediate_size)}
    bound_tok = bound_tokens(hidden_size, intermediate_size, bound)
    int32_tok = bound_tokens(hidden_size, intermediate_size, INT32_BOUND)
    inner_model = getattr(model, "model", None)
    if inner_model is None or "forward" not in inner_model.__dict__:
        raise GuardRefused("Apply the fused kernels before installing the batch size check")
    wrapped = []
    outer_key = (id(inner_model), "forward")
    for key, (obj, name, _prior) in list(ew1_state["originals"].items()):
        if name not in obj.__dict__:
            continue
        if key == outer_key:
            wrapped.append(_wrap_outer(obj, name, int(bound), sizes))
        else:
            wrapped.append(_wrap_inner(obj, name))
    if not any(w[0] is inner_model and w[1] == "forward" for w in wrapped):
        raise GuardRefused(
            "Can't install the batch size check, because model.model.forward doesn't use the fused kernels"
        )
    _G.update(
        {
            "installed": True,
            "bound_tokens": bound_tok,
            "bound": int(bound),
            "int32_bound_tokens": int32_tok,
            "sizes": sizes,
            "wrapped": wrapped,
            "model_id": id(model),
        }
    )
    CTR.clear()
    return {
        "installed": True,
        "bound": int(bound),
        "bound_tokens": bound_tok,
        "int32_bound_tokens": int32_tok,
        "sites_wrapped": len(wrapped),
        "outer": "E1Model.forward",
        **sizes,
        "line": (
            f"The original code runs above 2^31 elements of the GLU intermediate: tokens >= {int32_tok} (d_ff "
            f"{sizes['intermediate_size']}, d_model {sizes['hidden_size']})"
        ),
    }


def uninstall() -> None:
    for obj, name, ew1_bound in _G["wrapped"]:
        if name in obj.__dict__:
            obj.__dict__[name] = ew1_bound
    _G.update(
        {
            "installed": False,
            "stock": False,
            "bound_tokens": None,
            "bound": None,
            "int32_bound_tokens": None,
            "sizes": None,
            "wrapped": [],
            "model_id": None,
        }
    )


def counters() -> dict:
    return {f"guard:{k}": int(v) for k, v in CTR.items()}


def line() -> str | None:
    if not _G["installed"]:
        return None
    return (
        f"The original code runs above {'2^31' if _G['bound'] == INT32_BOUND else '2^63 (64-bit offsets)'} elements "
        f"of the GLU intermediate: tokens >= {_G['bound_tokens']}; it ran in {CTR.get('stock_path_forwards', 0)} of "
        f"{CTR.get('forwards', 0)} forward passes; passes above the int32 limit: "
        f"{CTR.get('above_int32_bound_forwards', 0)}"
    )
