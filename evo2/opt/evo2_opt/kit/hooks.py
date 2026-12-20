"""Use upstream code for models with forward hooks."""

from __future__ import annotations

import weakref

from evo2_opt.kit import gate as GT


class KitRefusedHooks(RuntimeError):
    pass


# Maps id(model) to (weakref to model, every submodule's __dict__).
# guard.py notices a replaced submodule.
_hook_dicts: dict = {}


def hooked_modules(model) -> list:
    ent = _hook_dicts.get(id(model))
    if ent is None or ent[0]() is not model:
        ent = _hook_dicts[id(model)] = (weakref.ref(model), [vars(m) for _, m in model.named_modules()])
    if not any(d.get("_forward_hooks") or d.get("_forward_pre_hooks") for d in ent[1]):
        return []
    out = []
    for name, m in model.named_modules():
        if getattr(m, "_forward_hooks", None) or getattr(m, "_forward_pre_hooks", None):
            out.append((name, m))
    return out


def folded_projection_hooks(hooked: list) -> list:
    return [name for name, m in hooked if getattr(m, "_v40_w1", False) or name.endswith(".projections")]


def decide_hooks(model) -> tuple:
    """Route models with forward hooks to upstream code, and others to the kit.

    Raises KitRefusedHooks for hooks on Hyena projections.
    """
    hooked = hooked_modules(model)
    if not hooked:
        return "kit", None
    bad = folded_projection_hooks(hooked)
    if bad:
        raise KitRefusedHooks(
            f"The optimizations do not support forward hooks on the Hyena projections {bad}. "
            "To get embeddings from these layers, use EVO2_OPT=off."
        )
    names = [n for n, _ in hooked]
    return (
        "stock",
        f"hooks|{len(hooked)} module(s) have forward hooks (e.g., from return_embeddings), including {names[:4]}",
    )


def decide(model, B, L, inference_params_dict, padding_mask) -> tuple:
    route, reason = decide_hooks(model)
    if route == "kit":
        route, reason = GT.decide_route(B, L, inference_params_dict, padding_mask)
    return route, reason


def forward_gate(orig_forward, gate: GT.Gate, manager: GT.ShapeManager):
    f = GT.route_forward(orig_forward, gate, manager, decide)
    f.__hooks_gate__ = True
    return f
