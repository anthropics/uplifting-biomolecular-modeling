"""Skip RF3's symmetry resolution in `validation_step` when no metric reads ground truth.

Symmetry resolution only permutes the ground truth to match the prediction. It still runs if a
metric's inputs cannot be determined.
"""

import sys
from collections import Counter
from typing import Callable, Dict, List, Optional

NAME = "hostlean"
TRAINERS_MODULE = "rf3.trainers.rf3"

GT_STACK_ARGS = ("ground_truth_atom_array_stack",)
GT_EXTRA_KEYS = ("X_gt_L", "crd_mask_L")
TRAINER_CLASSES = ("RF3Trainer", "RF3TrainerWithConfidence")
RESOLUTION_CLASSES = ("SubunitSymmetryResolution", "ResidueSymmetryResolution")

STATE: Dict[str, object] = {"on": False, "installed": False, "reason": None, "armed": False}
CENSUS: Counter = Counter()
_ACTIVE = {"skip": False, "depth": 0}
_ORIG: Dict[str, object] = {}
_CONSUMERS: Dict[int, List[str]] = {}


class HostleanRefused(RuntimeError):
    """Raised when upstream classes or their patched methods are missing."""


def _path(key) -> tuple:
    if isinstance(key, str):
        return (key,)
    try:
        return tuple(key)
    except TypeError:
        return (repr(key),)


def reads_ground_truth(metric) -> Optional[str]:
    """Return why this metric may read ground truth, or None if it does not."""
    try:
        from foundry.metrics.metric import Metric
    except Exception:  # pragma: no cover
        Metric = None
    if Metric is not None and type(metric).compute_from_kwargs is not Metric.compute_from_kwargs:
        return "own compute_from_kwargs"
    try:
        table = metric.kwargs_to_compute_args
    except Exception as e:
        return f"inputs unreadable ({type(e).__name__})"
    if not table:
        return "no input table (receives every argument)"
    for key in table.values():
        p = _path(key)
        if p[0] in GT_STACK_ARGS:
            return f"reads {p[0]}"
        if p[0] == "extra_info" and (len(p) == 1 or p[1] in GT_EXTRA_KEYS):
            return "reads extra_info" + (f".{p[1]}" if len(p) > 1 else " (whole)")
    return None


def gt_consumers(metric_manager) -> List[str]:
    """List the metrics that may read ground truth, with reasons."""
    if metric_manager is None:
        return []
    metrics = getattr(metric_manager, "metrics", None)
    if not isinstance(metrics, dict):
        return [f"<manager {type(metric_manager).__name__}: no metrics table>"]
    out = []
    for name, m in metrics.items():
        why = reads_ground_truth(m)
        if why:
            out.append(f"{name}({why})")
    return out


def consumers_of(trainer) -> List[str]:
    mm = getattr(trainer, "metrics", None)
    key = id(mm)
    if key not in _CONSUMERS:
        _CONSUMERS[key] = gt_consumers(mm)
    return _CONSUMERS[key]


def _wrap_validation_step(orig):
    def validation_step(self, *args, **kwargs):
        if _ACTIVE["depth"] > 0:  # Nested call from a subclass's validation_step keeps the outer call's skip decision.
            return orig(self, *args, **kwargs)
        consumers = consumers_of(self) if STATE["on"] else ["<lever off>"]
        skip = not consumers
        CENSUS["steps:skip" if skip else "steps:kept:" + ",".join(consumers)] += 1
        _ACTIVE["skip"] = skip
        _ACTIVE["depth"] += 1
        try:
            return orig(self, *args, **kwargs)
        finally:
            _ACTIVE["depth"] -= 1
            _ACTIVE["skip"] = False

    validation_step.__wrapped__ = orig
    validation_step.__name__ = "validation_step_hostlean"
    return validation_step


def _wrap_resolution(orig, name):
    def forward(self, network_output, loss_input, *rest, **kwargs):
        if _ACTIVE["skip"]:
            CENSUS[f"skipped:{name}"] += 1
            return loss_input  # Upstream mutates and returns the same dict.
        CENSUS[f"resolved:{name}"] += 1
        return orig(self, network_output, loss_input, *rest, **kwargs)

    forward.__wrapped__ = orig
    forward.__name__ = f"{name}_forward_hostlean"
    return forward


def enable(trainers=None, losses=None) -> dict:
    """Patch upstream trainer and resolution classes, skipping those already patched."""
    if trainers is None:
        import rf3.trainers.rf3 as trainers
    if losses is None:
        import rf3.loss.af3_losses as losses
    missing = [c for c in TRAINER_CLASSES if not hasattr(getattr(trainers, c, None), "validation_step")] + [
        c for c in RESOLUTION_CLASSES if not hasattr(getattr(losses, c, None), "forward")
    ]
    if missing:
        STATE.update({"on": False, "installed": False, "reason": f"RF3 classes not found: {','.join(missing)}"})
        raise HostleanRefused(STATE["reason"])
    for c in TRAINER_CLASSES:
        cls = getattr(trainers, c)
        vs = cls.__dict__.get("validation_step")
        if vs is not None and getattr(vs, "__name__", "") != "validation_step_hostlean":
            _ORIG[f"{c}.validation_step"] = vs
            cls.validation_step = _wrap_validation_step(vs)
    for c in RESOLUTION_CLASSES:
        cls = getattr(losses, c)
        fw = cls.__dict__.get("forward")
        if fw is not None and not getattr(fw, "__name__", "").endswith("_forward_hostlean"):
            _ORIG[f"{c}.forward"] = fw
            cls.forward = _wrap_resolution(fw, c)
    STATE.update({"on": True, "installed": True, "reason": None})
    return describe()


def arm(rep: dict, install_watch: Callable) -> dict:
    """Call `enable` once `rf3.trainers.rf3` is imported, if the mode enables `hostlean`."""
    if NAME not in (rep.get("levers") or []) or STATE.get("armed"):
        return rep
    STATE["armed"] = True

    def on_trainers(module):
        try:
            rep[NAME] = enable(trainers=module)
        except HostleanRefused as e:
            rep[NAME] = {"on": False, "installed": False, "reason": str(e), "census": None}
        if rep[NAME].get("on"):
            rep["levers_applied"] = list(dict.fromkeys(list(rep.get("levers_applied") or []) + [NAME]))

    if TRAINERS_MODULE in sys.modules:
        on_trainers(sys.modules[TRAINERS_MODULE])
    else:
        install_watch(TRAINERS_MODULE, on_trainers, rep)
    return rep


def lever_tokens(desc: Optional[dict] = None) -> List[tuple]:
    d = desc or describe()
    c = d.get("census") or census()
    out = [("skipped", c["skipped"]), ("resolved", c["resolved"]), ("steps_kept", c["steps_kept"])]
    if c["kept_reasons"]:
        out.append(("kept", "|".join(c["kept_reasons"])))
    return out


def disable(trainers=None, losses=None) -> None:
    if trainers is None:
        import rf3.trainers.rf3 as trainers
    if losses is None:
        import rf3.loss.af3_losses as losses
    for k, fn in list(_ORIG.items()):
        cname, attr = k.split(".")
        mod = trainers if cname in TRAINER_CLASSES else losses
        setattr(getattr(mod, cname), attr, fn)
        del _ORIG[k]
    STATE.update({"on": False, "installed": False})
    _CONSUMERS.clear()


def census() -> dict:
    c = dict(CENSUS)
    return {
        "skipped": sum(v for k, v in c.items() if k.startswith("skipped:")),
        "resolved": sum(v for k, v in c.items() if k.startswith("resolved:")),
        "steps_skip": c.get("steps:skip", 0),
        "steps_kept": sum(v for k, v in c.items() if k.startswith("steps:kept:")),
        "kept_reasons": sorted(k[len("steps:kept:") :] for k in c if k.startswith("steps:kept:")),
        "by_key": c,
    }


def describe() -> dict:
    return {
        "on": STATE["on"],
        "installed": STATE["installed"],
        "reason": STATE["reason"],
        "rule": "symmetry resolution is skipped when no configured metric reads ground truth",
        "census": census() if STATE["installed"] else None,
    }


def lever_evidence() -> list:
    c = census()
    return [("skipped", c["skipped"]), ("resolved", c["resolved"]), ("steps_kept", c["steps_kept"])] + (
        [("kept", "|".join(c["kept_reasons"]))] if c["kept_reasons"] else []
    )
