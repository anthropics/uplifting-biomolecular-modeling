"""TF32 matmul precision for the `fast` and `big` modes."""

from __future__ import annotations

import functools
import sys
from typing import Dict, Tuple

from . import modes, registry


def _flag(torch, name: str):
    if name not in modes.OPTIN_LEVERS or name not in registry.FLAG_PROBES:
        raise KeyError(f"{name!r} is not an opt-in optimization, expected one of {','.join(modes.OPTIN_LEVERS)}")
    path = registry.FLAG_PROBES[name][1].split(".")
    obj = torch
    for p in path[:-1]:
        obj = getattr(obj, p)
    return obj, path[-1]


POLICIES = {
    "tf32": dict(
        name="tf32",
        matmul="high",
        note="TF32 tensor-core matmuls for fp32 GEMMs, with the cuDNN TF32 setting unchanged",
    ),
}


def _rotating_in_float32(augment, torch):
    """Wrap center_random_augmentation so its rotation avoids TF32 rounding."""

    class Elementwise(torch.overrides.TorchFunctionMode):
        # Torch function modes are thread-local, unlike the global TF32 flag.
        def __torch_function__(self, function, _, args=(), kwargs=None):
            if function is torch.einsum and args[:-2] == ("b i j, b a j -> b a i",):
                return (args[1][:, None] * args[2][:, :, None]).sum(-1)
            return function(*args, **(kwargs or {}))

    @functools.wraps(augment)
    def rotated(*args, **kwargs):
        with Elementwise():
            return augment(*args, **kwargs)

    return rotated


def keep_rotation_in_float32(torch) -> None:
    if hasattr(chai1 := sys.modules.get("chai_lab.chai1"), "center_random_augmentation"):
        chai1.center_random_augmentation = _rotating_in_float32(chai1.center_random_augmentation, torch)


def apply(names: Tuple[str, ...], torch) -> Dict[str, object]:
    """Apply the named precision optimizations and return flags and policy records."""
    out: Dict[str, object] = {}
    if not names:
        return out
    from ._core import ensure_importable

    ensure_importable()
    from opt_core.precision.policy import Policy, apply as apply_policy

    for n in names:
        obj, attr = _flag(torch, n)
        if n not in POLICIES:
            raise KeyError(f"no precision policy for {n!r}, expected one of {','.join(POLICIES)}")
        out[f"{n}_policy"] = apply_policy(Policy(**POLICIES[n]), torch)
        out[n] = getattr(obj, attr)
        keep_rotation_in_float32(torch)
    return out


def numerics(torch) -> Dict[str, object]:
    try:
        from ._core import ensure_importable

        ensure_importable()
        from opt_core.precision.policy import numerics_signature

        return dict(numerics_signature(torch))
    except Exception as e:  # noqa: BLE001
        return {"error": repr(e)}


def probe(name: str, torch) -> bool:
    """Return whether the torch flag for the named optimization is set."""
    try:
        obj, attr = _flag(torch, name)
        return bool(getattr(obj, attr))
    except AttributeError:
        return False
    except RuntimeError:  # Reading allow_tf32 can raise once fp32_precision has been set.
        return obj.fp32_precision == "tf32"


def applied(torch) -> Tuple[str, ...]:
    return tuple(n for n in modes.OPTIN_LEVERS if n in registry.FLAG_PROBES and probe(n, torch))
