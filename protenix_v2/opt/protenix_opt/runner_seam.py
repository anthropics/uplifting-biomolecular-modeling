"""Patch `InferenceRunner.__init__` once to run installers, in order, on each new runner.

A second opt_core patch of `InferenceRunner.__init__` would replace this one.
"""

from __future__ import annotations

import os
import sys
from typing import Any, Callable, Dict, List, Tuple

from . import _core  # noqa: F401  # Makes the pinned opt_core importable when the package is not installed.
from .report import EXIT_GATE_ENV, TAG, exit_gate
from .same_names import upstream_loop
from opt_core import lost

TARGET = "runner.inference"
CLASS, METHOD = "InferenceRunner", "__init__"
SITE = f"{CLASS}.{METHOD}"
_OPTIONAL = ("atom_attn_exact", "atom_fused", "cond_dedupe", "dit_fused")  # These leave a working model if they fail.
_INSTALLERS: List[Tuple[str, Callable[[Any], None]]] = []
_STATE: Dict[str, Any] = {"patch": None, "runners": 0, "ran": []}


class CannotInstall(RuntimeError):
    """An optimization could not be installed on the model."""


def add(name: str, installer: Callable[[Any], None]) -> None:
    """Register or replace an installer, keeping its original position."""
    for i, (n, _) in enumerate(_INSTALLERS):
        if n == name:
            _INSTALLERS[i] = (name, installer)
            return
    _INSTALLERS.append((name, installer))


def names() -> List[str]:
    return [n for n, _ in _INSTALLERS]


def make_wrapper(orig):
    def __init__(self, *a, **kw):
        orig(self, *a, **kw)
        for name, installer in list(_INSTALLERS):
            try:
                installer(self)
            except Exception as e:
                from .cli import edited_files

                lost.raise_if_from_a_signal(e)
                # `pred` restarts without optimizations. A script can't, so it continues if the model still works.
                # It stops if Protenix was edited, since the other optimizations might ignore the edit.
                if name not in _OPTIONAL or exit_gate() != EXIT_GATE_ENV or edited_files():
                    raise CannotInstall(f"{name}: {type(e).__name__}: {e}") from e
                if (torch := sys.modules.get("torch")) and torch.cuda.is_initialized():
                    torch.cuda.synchronize()  # This raises after a GPU fault.
                lost.go_on(f"[{TAG}]", os.environ.get("PROTENIX_OPT"), {name: e})
                continue
            _STATE["ran"].append(name)
        _STATE["runners"] += 1
        if hasattr(model := getattr(self, "model", None), "register_load_state_dict_pre_hook"):
            model.register_load_state_dict_pre_hook(_no_second_load)
            if not upstream_loop():  # Upstream's own loop never changes the weights, so skip the check there.
                _warn_of_changed_weights(model)
        if getattr(getattr(self, "configs", None), "dtype", None) == "fp32":
            _warn_of_lower_precision()

    return __init__


def _warn_of_lower_precision():
    from .stack import status

    if status().get("mode") in ("fast", "big") and os.environ.get("RANK", "0") == "0":
        print(
            f"[{TAG}] WARNING: even with --dtype fp32, fast and big modes can run some steps in 16-bit precision, "
            "such as the triangle multiplication. Use exact mode to keep the original precision.",
            file=sys.stderr,
            flush=True,
        )


def _no_second_load(model, new, prefix, *_):
    if all(
        prefix + name not in new or old.equal(new[prefix + name].to(old)) for name, old in model.state_dict().items()
    ):
        return
    raise RuntimeError(
        f"[{TAG}] cannot load other weights into this model, because the kit keeps its own copies of the first ones. "
        "Start a new process for the other checkpoint."
    )


def _warn_of_changed_weights(model):
    """Warn before a prediction if the model's weights are found to have changed."""
    from opt_core import model_changes

    weights, checked = [weight for weight in model.parameters() if not weight.is_inference()], None

    def check(module, _):
        # Comparing norms takes time, so do it only at the first prediction, and after a weight was written or moved.
        # This misses edits that keep the norm, later writes to `.data` or inference tensors, and replaced parameters.
        nonlocal checked
        last, checked = checked, (id(module), sum(weight._version + weight.data_ptr() for weight in weights))
        if checked != last:
            model_changes.warn(module, TAG, ("",))  # ("",) allows hooks and layers from any package.

    model_changes.warn(model, TAG, ("",))  # The first call records the weights.
    model.register_forward_pre_hook(check)


def arm():
    from opt_core.autoload import patch_attr_at_import

    _STATE["patch"] = patch_attr_at_import(TARGET, SITE, make_wrapper, tag=TAG, name="runner_seam")
    return _STATE["patch"]


def patched() -> bool:
    p = _STATE["patch"]
    return p is not None and getattr(p, "state", None) == "installed"


def state() -> dict:
    return {"patched": patched(), "installers": names(), "runners": int(_STATE["runners"]), "ran": list(_STATE["ran"])}
