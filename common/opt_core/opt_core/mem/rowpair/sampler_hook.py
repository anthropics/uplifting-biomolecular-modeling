"""Hook point for replacing noise and coordinates in diffusion sampling (AF3 Alg. 18).

Noise and coordinates are replicated under row sharding, so hooks run on every rank and must be
deterministic.
"""

from __future__ import annotations

import importlib
import os
from typing import Any, Callable, Dict, Optional

__all__ = [
    "ENV", "PROTOCOL_VERSION", "spec_from_env", "configured", "make", "build_info", "checked", "call_init_noise",
    "call_project", "Identity", "RecenterExample",
]

ENV = "ROWPAIR_SAMPLER_HOOK"
PROTOCOL_VERSION = 1
CTX_KEYS = ("step", "t_hat", "sigma_next", "gamma", "aug_rot", "aug_trans", "aug_center")


def spec_from_env(env: str = ENV) -> str:
    return os.environ.get(env, "").strip()


def configured(env: str = ENV) -> bool:
    return bool(spec_from_env(env))


def make(spec: Optional[str], info: Dict[str, Any]):
    """Build a hook from a '<module>:<factory>' spec, or return None if the spec is empty."""
    spec = (spec or "").strip()
    if not spec:
        return None
    mod, sep, name = spec.partition(":")
    if not sep or not mod or not name:
        raise ValueError(f"sampler hook spec must be '<module>:<factory>', got {spec!r}")
    factory: Callable = getattr(importlib.import_module(mod), name)
    return factory(info)


def build_info(
    *,
    n_token: int,
    n_atom: int,
    atom_to_token,
    asym_id,
    entity_id,
    sym_id,
    num_steps: int,
    num_samples: int,
    seed: int,
    **extras,
) -> Dict[str, Any]:
    info = dict(
        n_token=int(n_token),
        n_atom=int(n_atom),
        atom_to_token=atom_to_token,
        asym_id=asym_id,
        entity_id=entity_id,
        sym_id=sym_id,
        num_steps=int(num_steps),
        num_samples=int(num_samples),
        seed=int(seed),
        protocol=PROTOCOL_VERSION,
    )
    info.update(extras)
    return info


def checked(y, x, what: str):
    ok = hasattr(y, "shape") and hasattr(y, "dtype") and hasattr(y, "device")
    if not ok or tuple(y.shape) != tuple(x.shape) or y.dtype != x.dtype or y.device != x.device:
        got = (tuple(y.shape), str(y.dtype), str(y.device)) if ok else type(y).__name__
        raise TypeError(
            f"sampler hook {what}() must return a tensor like its input {tuple(x.shape)} "
            f"{x.dtype} {x.device}; got {got}"
        )
    return y


def call_init_noise(hook, noise, ctx: Dict[str, Any], *, per_step: bool = False):
    """Apply the hook to initial noise, and to per-step noise if `hook.per_step_noise`."""
    if hook is None:
        return noise
    if per_step and not getattr(hook, "per_step_noise", False):
        return noise
    fn = getattr(hook, "init_noise", None)
    return noise if fn is None else checked(fn(noise, ctx), noise, "init_noise")


def call_project(hook, x, ctx: Dict[str, Any]):
    fn = getattr(hook, "project", None) if hook is not None else None
    return x if fn is None else checked(fn(x, ctx), x, "project")


class Identity(object):
    per_step_noise = True

    def __init__(self, info):
        self.info = info
        self.calls = []

    def init_noise(self, noise, ctx):
        self.calls.append(("init_noise", int(ctx["step"])))
        return noise

    def project(self, x, ctx):
        self.calls.append(("project", int(ctx["step"])))
        return x


class RecenterExample(Identity):
    """Re-center each sample on the centroid of its real atoms.

    Hooks must leave padded atoms unchanged, so only real atoms are shifted.
    """

    per_step_noise = False

    def project(self, x, ctx):
        self.calls.append(("project", int(ctx["step"])))
        m = self.info["atom_mask"].to(x)
        m = m.reshape((1,) * (x.dim() - 2) + (-1, 1))
        centroid = (x * m).sum(dim=-2, keepdim=True) / m.sum(dim=-2, keepdim=True).clamp(min=1)
        return x - centroid * (m > 0).to(x)
