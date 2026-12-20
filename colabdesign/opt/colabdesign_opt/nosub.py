"""Trace ColabDesign's design step (`grad_fn`) without sub-batching.

Upstream builds `fn` and `grad_fn` from one config. This module gives each its own `subbatch_size`.
Both keep upstream's chunking when `_tight` says memory may be short.

Above SIZE_GATE_TOKENS the unchunked design step can differ numerically from upstream.
"""

from __future__ import annotations

import copy
from typing import List

import opt_core
from opt_core import report as _core_report
from opt_core.attn.size_gate import SizeGate
from opt_core.jax_design import subbatch_policy as _policy

from .modes import SIZE_GATE_TOKENS, STOCK_SUBBATCH
from .names import LEVER_NOSUB, LEVER_NOSUB_FN, TAG
from .report import log, status

IMPL = f"subbatch_policy@{opt_core.__version__}"
STOCK_RULE = _policy.threshold_rule(SIZE_GATE_TOKENS, STOCK_SUBBATCH)  # Upstream's chunking rule, as in prep.py:28-31.
GATE = SizeGate(LEVER_NOSUB, min_tokens=SIZE_GATE_TOKENS + 1, source="colabdesign/af/prep.py:30")
MARKER = "_colabdesign_opt_nosub"
FN_REQUEST = "stock"
KIT, STOCK = "kit", "stock"
POLICY = {"grad": STOCK, "fn": STOCK}  # Sub-batch policy for `grad_fn` and `fn`.
GATE_FN = SizeGate(LEVER_NOSUB_FN, min_tokens=SIZE_GATE_TOKENS + 1, source="colabdesign/af/prep.py:30")
_BUILDS: List[dict] = []
_LINES: List[str] = []


def _decision(tokens: int, policy: str):
    if policy == KIT:
        return _policy.fixed(tokens=tokens, value=None, stock_value=STOCK_SUBBATCH)
    return _policy.choose(tokens=tokens, stock_value=STOCK_SUBBATCH, requested=FN_REQUEST, stock_rule=STOCK_RULE)


def decide(tokens: int, grad: str = KIT, fn: str = STOCK) -> dict:
    """Return sub-batch decisions for `grad_fn` and `fn` at a given token count."""
    return {
        "tokens": int(tokens),
        "grad": _decision(tokens, grad),
        "fn": _decision(tokens, fn),
        "gate": GATE.decide(int(tokens)),
        "gate_fn": GATE_FN.decide(int(tokens)),
        "policy": {"grad": grad, "fn": fn},
    }


def _tight(tokens: int) -> bool:
    """Return whether to keep upstream's chunking because attention kernels can't run and memory may be short."""
    from . import levers, outline

    if tokens <= SIZE_GATE_TOKENS or not ("triatt" in levers.skipped() or outline.library_patches()):
        return False
    import jax

    # `512 * tokens ** 3` is about three times the bytes that an unchunked step takes.
    return 512 * tokens**3 >= (jax.local_devices()[0].memory_stats() or {}).get("bytes_limit", 0)


def line_of(d: dict) -> str:
    pairs = (
        [("tokens", d["tokens"])]
        + list(d["grad"].fields("grad_subbatch").items())
        + list(d["fn"].fields("fn_subbatch").items())
        + GATE.evidence()
    )
    state, reason = ("on", None) if d["gate"].served else ("skipped", "gated")
    return _core_report.lever_line(TAG, LEVER_NOSUB, state, *pairs, reason=reason, impl=IMPL, origin="core")


def line_of_fn(d: dict) -> str:
    pairs = (
        [("tokens", d["tokens"])]
        + list(d["fn"].fields("fn_subbatch").items())
        + [("stock_fn_subbatch", STOCK_RULE(d["tokens"]))]
        + GATE_FN.evidence()
    )
    state, reason = ("on", None) if d["gate_fn"].served else ("skipped", "gated")
    return _core_report.lever_line(TAG, LEVER_NOSUB_FN, state, *pairs, reason=reason, impl=IMPL, origin="core")


def builds() -> List[dict]:
    return [
        {
            "tokens": b["tokens"],
            "grad": b["grad"].as_dict(),
            "fn": b["fn"].as_dict(),
            "gate": b["gate"].event,
            "gate_fn": b["gate_fn"].event,
            "policy": dict(b["policy"]),
            "line": b.get("line"),
            "lines": list(b.get("lines") or []),
        }
        for b in _BUILDS
    ]


REFUSALS = ()
NUMERICS = "precision"
_STOCK_PREP_MODEL = None


def off_line(reason: str) -> str:
    return _core_report.lever_line(TAG, LEVER_NOSUB, "off", reason=reason, impl=IMPL, origin="core")


def uninstall() -> None:
    POLICY["grad"] = STOCK
    uninstall_hook()


def evidence() -> dict:
    return {"builds": builds()}


def install_hook() -> None:
    """Replace ColabDesign's `_prep_model` with one that applies POLICY.

    Call before `mk_afdesign_model`.
    """
    from colabdesign.af import prep as _prep_mod
    from colabdesign.af.prep import _af_prep

    if getattr(_af_prep._prep_model, MARKER, False):
        return
    global _STOCK_PREP_MODEL
    _STOCK_PREP_MODEL = _af_prep._prep_model

    def _prep_model(self, **kwargs):
        """Prepare the model, choosing `subbatch_size` separately for `fn` and `grad_fn`."""
        was_tight, self._tight = getattr(self, "_tight", False), _tight(sum(self._lengths))
        if self._tight != was_tight or not hasattr(self, "_model") or self._cfg != self._model["runner"].config:
            L = int(sum(self._lengths))
            if self._tight:
                log(
                    "WARNING: the attention kernels are off and GPU memory may be short, so this "
                    "input runs in slower chunks."
                )
            d = decide(L, STOCK, STOCK) if _tight(L) else decide(L, grad=POLICY["grad"], fn=POLICY["fn"])
            gc = self._cfg.model.global_config
            gc.subbatch_size = d["grad"].value
            self._model = self._get_model(self._cfg)
            if d["fn"].value != d["grad"].value:
                cfg_fn = copy.deepcopy(self._cfg)
                cfg_fn.model.global_config.subbatch_size = d["fn"].value
                self._model["fn"] = self._get_model(cfg_fn)["fn"]
            key = (L, d["grad"].value, d["fn"].value)
            if key not in {(b["tokens"], b["grad"].value, b["fn"].value) for b in _BUILDS}:
                d["lines"] = []
                if POLICY["grad"] == KIT:
                    d["line"] = status(line_of(d))
                    d["lines"].append(d["line"])
                if POLICY["fn"] == KIT:
                    d["lines"].append(status(line_of_fn(d)))
                _BUILDS.append(d)
                _LINES.extend(d["lines"])
        self._opt = _prep_mod.copy_dict(self.opt)
        self.restart(**kwargs)

    setattr(_prep_model, MARKER, True)
    _af_prep._prep_model = _prep_model


def hook_installed() -> bool:
    import sys

    prep = sys.modules.get("colabdesign.af.prep")
    return bool(prep and getattr(getattr(prep._af_prep, "_prep_model", None), MARKER, False))


def uninstall_hook() -> None:
    """Restore ColabDesign's `_prep_model` if both POLICY entries are `stock`."""
    from colabdesign.af.prep import _af_prep

    if (
        POLICY["grad"] == STOCK
        and POLICY["fn"] == STOCK
        and _STOCK_PREP_MODEL is not None
        and getattr(_af_prep._prep_model, MARKER, False)
    ):
        _af_prep._prep_model = _STOCK_PREP_MODEL


def install() -> None:
    """Turn off sub-batching for the design step."""
    install_hook()
    POLICY["grad"] = KIT


def installed() -> bool:
    return POLICY["grad"] == KIT and hook_installed()
