"""Avoid the diffusion sampler's two per-step host syncs while keeping outputs bit-identical.

The noise schedule keeps a host copy to answer `c_tau > gamma_min`, and each step's random rotation
is copied to the GPU without blocking.
"""

from __future__ import annotations

import json
import sys
import threading
from typing import Optional

LEVER = "sched_host"
TAG = "opendde-opt"
SCHED_MODULE, SCHED_ATTR = "opendde.model.generator", "InferenceNoiseScheduler.__call__"
AUG_MODULE, AUG_ATTR = "opendde.model.generator", "centre_random_augmentation"
UTILS_MODULE, ROT_ATTR = "opendde.model.utils", "uniform_random_rotation"

_STATS0 = {
    "installed": False,
    "patches": 0,
    "sched_calls": 0,
    "host_cmp": 0,
    "rot_copies": 0,
    "aug_calls": 0,
    "aside": {},
    "failures": 0,
    "failure": None,
    "wrap_cpu": False,
}
STATS = json.loads(json.dumps(_STATS0))
_PATCH = {"sched": None, "aug": None}
_TLS = threading.local()


class ActivationError(RuntimeError):
    pass


def _aside(word: str) -> None:
    STATS["aside"][word] = STATS["aside"].get(word, 0) + 1


def _schedule_class():
    cls = _CLS.get("cls")
    if cls is not None:
        return cls
    import torch

    class HostSchedule(torch.Tensor):
        """Noise schedule tensor with a host copy for `>` comparisons against Python numbers."""

        @staticmethod
        def __new__(cls, data, shadow):
            t = torch.Tensor._make_subclass(cls, data, bool(data.requires_grad))
            t._host = shadow
            return t

        @classmethod
        def __torch_function__(cls, func, types, args=(), kwargs=None):
            kwargs = kwargs or {}
            if (
                func is torch.Tensor.__getitem__
                and len(args) == 2
                and isinstance(args[0], cls)
                and _host_indexable(args[1])
            ):
                with torch._C.DisableTorchFunctionSubclass():
                    out = func(*args, **kwargs)
                try:
                    return cls(out, args[0]._host[args[1]])
                except Exception:  # noqa: BLE001
                    return out
            if func in (torch.Tensor.unbind, torch.unbind) and args and isinstance(args[0], cls):
                dim = kwargs.get("dim", args[1] if len(args) > 1 else 0)
                with torch._C.DisableTorchFunctionSubclass():
                    outs = func(*args, **kwargs)
                if dim in (0, -args[0].dim()) or args[0].dim() == 1:
                    hs = args[0]._host.unbind(0)
                    if len(hs) == len(outs):
                        return tuple(cls(o, h) for o, h in zip(outs, hs))
                return outs
            if (
                func in (torch.Tensor.__gt__, torch.Tensor.gt, torch.gt)
                and len(args) == 2
                and isinstance(args[0], cls)
                and args[0].dim() == 0
                and isinstance(args[1], (int, float))
                and not isinstance(args[1], bool)
                and not kwargs
            ):
                # Compare in the schedule's dtype so the result matches torch's comparison on the device.
                STATS["host_cmp"] += 1
                return bool(args[0]._host > args[1])
            with torch._C.DisableTorchFunctionSubclass():
                return func(*args, **kwargs)

    _CLS["cls"] = HostSchedule
    return HostSchedule


_CLS: dict = {}


def _host_indexable(idx) -> bool:
    return isinstance(idx, (int, slice)) and not isinstance(idx, bool)


def host_schedule(sched):
    """Wrap a 1-D CUDA float schedule as HostSchedule, or return `sched` unchanged."""
    import torch

    if not torch.is_tensor(sched) or sched.dim() != 1 or not sched.is_floating_point():
        _aside("schedule_not_1d_float")
        return sched
    if not sched.is_cuda and not STATS["wrap_cpu"]:
        _aside("schedule_not_cuda")
        return sched
    cls = _schedule_class()
    if isinstance(sched, cls):
        return sched
    shadow = sched.detach().to("cpu")
    out = cls(sched.detach(), shadow)
    STATS["sched_calls"] += 1
    return out


def make_sched_wrapper(orig):
    def scheduler_call(self, *args, **kwargs):
        out = orig(self, *args, **kwargs)
        try:
            return host_schedule(out)
        except Exception as e:  # noqa: BLE001  # Fall back to the plain tensor if wrapping fails.
            STATS["failures"] += 1
            STATS["failure"] = f"host_schedule_failed:{type(e).__name__}"
            return out

    scheduler_call._orig = orig
    scheduler_call._sched_host = True
    return scheduler_call


def make_aug_wrapper(orig):
    def centre_random_augmentation(*args, **kwargs):
        import torch

        x = kwargs.get("x_input_coords", args[0] if args else None)
        if not (torch.is_tensor(x) and x.is_cuda):
            _aside("coords_not_cuda")
            return orig(*args, **kwargs)
        utils = sys.modules.get(UTILS_MODULE)
        stock_rot = getattr(utils, ROT_ATTR, None) if utils is not None else None
        if stock_rot is None or getattr(_TLS, "depth", 0) > 0:
            return orig(*args, **kwargs)
        dev = x.device

        def uniform_random_rotation(N_sample=1, numpy_rng=None):
            r = stock_rot(N_sample=N_sample, numpy_rng=numpy_rng)
            if torch.is_tensor(r) and not r.is_cuda:
                STATS["rot_copies"] += 1
                # `non_blocking` skips the stream sync, and CUDA stages pageable memory before returning.
                return r.to(dev, non_blocking=True)
            return r

        STATS["aug_calls"] += 1
        _TLS.depth = getattr(_TLS, "depth", 0) + 1
        setattr(utils, ROT_ATTR, uniform_random_rotation)
        try:
            return orig(*args, **kwargs)
        finally:
            setattr(utils, ROT_ATTR, stock_rot)
            _TLS.depth -= 1

    centre_random_augmentation._orig = orig
    centre_random_augmentation._sched_host = True
    return centre_random_augmentation


def _sync() -> None:
    ps = [p for p in _PATCH.values() if p is not None]
    STATS["patches"] = sum(1 for p in ps if getattr(p, "state", None) == "installed")
    STATS["installed"] = bool(ps) and STATS["patches"] == len(ps)


def install() -> None:
    from opt_core import autoload

    if _PATCH["sched"] is None:
        try:
            _PATCH["sched"] = autoload.patch_attr_at_import(
                SCHED_MODULE, SCHED_ATTR, make_sched_wrapper, tag=TAG, name=LEVER
            )
            _PATCH["aug"] = autoload.patch_attr_at_import(AUG_MODULE, AUG_ATTR, make_aug_wrapper, tag=TAG, name=LEVER)
        except autoload.PatchError as e:
            raise ActivationError(str(e)) from None
    _sync()


def armed() -> bool:
    return any(p is not None for p in _PATCH.values())


def _reset() -> None:
    STATS.clear()
    STATS.update(json.loads(json.dumps(_STATS0)))


def served() -> int:
    return int(STATS["host_cmp"]) + int(STATS["rot_copies"])


def fallbacks(planned) -> list:
    """Return the last error from wrapping the noise schedule, if any, in a list."""
    if LEVER not in planned or not STATS["failure"]:
        return []
    return [f"{LEVER}:{STATS['failure']}"]


def kit_stats() -> dict:
    _sync()
    return json.loads(json.dumps(STATS, default=str))
