"""Count RF3 inputs and early stops by wrapping the trainers' `validation_step`.

This lets callers report why no input reached diffusion. `WRAP_NAME` must differ from any other
wrapper's name, or counting may be skipped.
"""

from __future__ import annotations

import sys
from typing import Callable, Dict, Optional

from . import scripts

TRAINERS_MODULE = "rf3.trainers.rf3"
TRAINER_CLASSES = ("RF3Trainer", "RF3TrainerWithConfidence")
WRAP_NAME = "validation_step_upstream_census"

STATE: Dict[str, object] = {
    "armed": False,
    "installed": False,
    "reason": None,
    "items": 0,
    "early_stopped": 0,
    "classes": [],
}
_DEPTH = {"n": 0}


def _early_stopped(out) -> bool:
    try:
        net = out.get("network_output") if isinstance(out, dict) else None
        return bool(net.get("early_stopped", False)) if isinstance(net, dict) else False
    except Exception:  # noqa: BLE001  # Never raise into upstream.
        return False


def _wrap(orig):
    def validation_step(self, *args, **kwargs):
        outer = _DEPTH["n"] == 0  # Count only the outermost call, since subclasses may call their base.
        _DEPTH["n"] += 1
        if outer:
            STATE["items"] = int(STATE["items"]) + 1
        try:
            out = orig(self, *args, **kwargs)
        except BaseException as error:
            from opt_core.oom import is_oom

            from . import fallback

            if STATE["items"] == 1 and not is_oom(error) and isinstance(error, Exception) and fallback.in_kernel(error):
                fallback.tell_pred(error)
            # Record the failure to avoid warnings about optimizations that no prediction reached.
            scripts.STATE.setdefault("raised", True)
            raise
        finally:
            _DEPTH["n"] -= 1
        if outer and _early_stopped(out):
            STATE["early_stopped"] = int(STATE["early_stopped"]) + 1
        elif outer:
            scripts.STATE["raised"] = False
        return out

    validation_step.__wrapped__ = orig
    validation_step.__name__ = WRAP_NAME
    validation_step.__qualname__ = WRAP_NAME
    validation_step.__doc__ = getattr(orig, "__doc__", None)
    return validation_step


def _already_wrapped(fn) -> bool:
    while fn is not None:
        if getattr(fn, "__name__", "") == WRAP_NAME:
            return True
        fn = getattr(fn, "__wrapped__", None)
    return False


def enable(trainers=None) -> dict:
    """Wrap each trainer class's own `validation_step` once, skipping any that are missing."""
    if trainers is None:
        import importlib

        trainers = importlib.import_module(TRAINERS_MODULE)
    done, missing = [], []
    for c in TRAINER_CLASSES:
        cls = getattr(trainers, c, None)
        vs = cls.__dict__.get("validation_step") if cls is not None else None
        if vs is None:
            missing.append(c)
            continue
        if not _already_wrapped(vs):
            setattr(cls, "validation_step", _wrap(vs))
        done.append(c)
    STATE.update(
        installed=bool(done),
        classes=done,
        reason=(None if done else f"no validation_step on {','.join(missing) or TRAINER_CLASSES}"),
    )
    return describe()


def arm(rep: dict, install_watch: Callable) -> dict:
    """Wrap the trainer classes now, or when `rf3.trainers.rf3` is imported."""
    if STATE.get("armed"):
        return rep
    STATE["armed"] = True

    def on_trainers(module):
        try:
            rep["upstream"] = enable(trainers=module)
        except Exception as e:  # noqa: BLE001
            STATE.update(installed=False, reason=f"{type(e).__name__}: {e}")
            rep["upstream"] = describe()

    if TRAINERS_MODULE in sys.modules:
        on_trainers(sys.modules[TRAINERS_MODULE])
    else:
        install_watch(TRAINERS_MODULE, on_trainers, rep)
    return rep


def describe() -> dict:
    items, early = int(STATE["items"]), int(STATE["early_stopped"])
    return {
        "installed": bool(STATE["installed"]),
        "items": items,
        "early_stopped": early,
        "rolled_out": max(0, items - early),
        "reason": STATE.get("reason"),
    }


def no_rollout_reason(desc: Optional[dict] = None) -> Optional[str]:
    """Return why no input reached diffusion, or None if some did or the wrapper isn't installed."""
    d = desc or describe()
    if not d.get("installed"):
        return None
    if int(d.get("items") or 0) == 0:
        return "zero_items"
    if int(d.get("rolled_out") or 0) == 0:
        return "early_stop"
    return None


def reset() -> None:
    """Zero the counters and leave the wrapper installed."""
    STATE.update(items=0, early_stopped=0)
