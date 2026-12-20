"""Memory-saving model patches, applied before the server's `configure()`."""

import importlib
import json
import os
import re
import sys
from typing import Dict, List, Optional, Sequence

from . import ActivationError, __version__
from . import report as _report
from .modes import Resolution
from .registry import LEVERS
from .stack import MODEL_MODULE, _install_sys_path, driver_dirs, kit_home


XL_RELPATH = "large_inputs"


ALLOC_CONF = "PYTORCH_CUDA_ALLOC_CONF"


ALLOC_POLICY = "expandable"
ALLOC_CONF_XL = "expandable_segments:True"  # Must equal torch_alloc.conf_for(ALLOC_POLICY).


def alloc_export(environ=None) -> dict:
    """Set the expandable-segments allocator policy, or raise on a conflicting one.

    Call before any CUDA allocation, since torch reads the setting at the first one.
    """
    from opt_core.mem import MemLeverRefused, torch_alloc

    try:
        return dict(torch_alloc.export(ALLOC_POLICY, environ, lever="es", graphs_on=True, allow_with_graphs=True))
    except MemLeverRefused as e:
        raise ActivationError(str(e)) from e


def xl_home(kit: Optional[str] = None) -> str:
    return os.path.abspath(os.path.join(os.path.dirname(kit or kit_home()), XL_RELPATH))


def xl_knobs(samples: int, has_msa_encoder: bool, xl_set: Sequence[str]) -> dict:
    """Map the mode's XL optimization set to `ef2_xl.apply` keywords."""
    on = set(xl_set)
    return {
        "own": False,
        "cond": "lean" if "x3" in on else "off",
        "lmpair": "x6" in on,
        "relpos": "x7" in on,
        "initlean": "x8" in on,
        "distocpu": "x10" in on,
        # Freeing z and relpos storage is only supported with one diffusion sample.
        "free": ("z,relpos" if ("x2b" in on and int(samples) == 1) else ""),
        "esmc_offload": "x4" in on,
        "esmc_min_tok": 0,
    }


def xl_levers_on(knobs: dict) -> List[str]:
    on = []
    if knobs.get("free"):
        on.append("x2b")
    if knobs.get("cond") == "lean":
        on.append("x3")
    on += [n for n, k in (("x6", "lmpair"), ("x7", "relpos"), ("x8", "initlean")) if knobs.get(k)]
    if knobs.get("distocpu"):
        on.append("x10")
    if knobs.get("esmc_offload"):
        on.append("x4")
    return on


XL_STATE: dict = {"installed": False}


def xl_install(model, res: Resolution, samples: int) -> dict:
    """Install the XL memory optimizations on `model`, raising if they fail."""
    home = xl_home()
    if not os.path.isfile(os.path.join(home, "ef2_xl.py")):
        raise ActivationError(f"xl: {os.path.join(home, 'ef2_xl.py')} not found")
    _install_sys_path([home])
    ef2_xl = importlib.import_module("ef2_xl")
    if again := XL_STATE.get("installed"):  # An earlier model installed the counters, so only reset them.
        for counts in getattr(ef2_xl, "_STATS", {}), XL_STOCK_CALLS:
            counts.update({name: 0 for name, count in counts.items() if isinstance(count, int)})
    has_msa = getattr(model, "msa_encoder", None) is not None
    knobs = x4_threshold(dict(xl_knobs(samples, has_msa, res.xl_set), **res.xl_knobs))
    try:
        # Install call counters before `ef2_xl.apply` captures the upstream functions.
        probes = XL_STATE["stock_probes"] if again else xl_stock_probes(res.xl_set)
        XL_LM_TOKENS.clear()
        if knobs.get("esmc_offload") and not again:
            xl_lm_probe(model)
        led = ef2_xl.apply(model, **knobs)
    except Exception as e:  # noqa: BLE001
        from opt_core.oom import is_oom

        if is_oom(e):
            raise
        raise ActivationError(f"xl: ef2_xl.apply failed: {e!r}") from e
    rec = {
        "installed": True,
        "version": getattr(ef2_xl, "__version__", None),
        "knobs": knobs,
        "levers": xl_levers_on(knobs),
        "x2b": "on" if knobs["free"] else f"off (num_diffusion_samples={int(samples)}, FREE supports only one sample)",
        "x4": f"on (inputs >= {knobs['esmc_min_tok']} tokens)"
        if knobs["esmc_offload"]
        else "off (not enabled in this mode)",
        "line": res.line,
        "xl_set": list(res.xl_set),
        "patch_shas": led.get("patch_shas"),
        "ledger": led,
        "alloc_conf": os.environ.get(ALLOC_CONF),
        "stock_probes": probes,
        "samples": int(samples),
    }
    XL_STATE.clear()
    XL_STATE.update(rec)
    return dict(rec)


def xl_stats() -> Optional[dict]:
    m = sys.modules.get("ef2_xl")
    return dict(m.stats()) if m is not None else None


XL_STOCK_CALLS: Dict[str, int] = {}


XL_PROBES = {  # probe -> (module, class, attribute, optimization)
    "relpos": (
        "transformers.models.esmfold2.modeling_esmfold2_common",
        "ResIdxAsymIdSymIdEntityIdEncoding",
        "forward",
        "x7",
    ),
    "init": (MODEL_MODULE, "ESMFold2Model", "_init_pair_state", "x8"),
}


XL_LM_TOKENS: List[int] = []


def xl_lm_probe(model) -> bool:
    """Record tokens per LM call, to check the ESMC offload against its size threshold."""
    cls = type(model)
    orig = getattr(cls, "_compute_lm_hidden_states", None)
    if orig is None:
        return False
    if getattr(orig, "_ef2_opt_probe", None):
        return True

    def probed(self, input_ids, *a, **k):
        XL_LM_TOKENS.append(int(input_ids.shape[-1]) if hasattr(input_ids, "shape") else 0)
        return orig(self, input_ids, *a, **k)

    probed._ef2_opt_probe = "lm_tokens"
    probed.__wrapped__ = orig
    cls._compute_lm_hidden_states = probed
    return True


ENV_X4_MIN_TOKENS = "EF2_X4_MIN_TOKENS"
X4_NOTES = {"threshold_set": 0}


def x4_threshold(knobs: dict, environ=None) -> dict:
    """Apply the `EF2_X4_MIN_TOKENS` override to the ESMC offload's token threshold."""
    environ = os.environ if environ is None else environ
    raw = environ.get(ENV_X4_MIN_TOKENS)
    if raw in (None, "") or not knobs.get("esmc_offload"):
        return knobs
    try:
        n = int(str(raw).strip())
        if n < 0:
            raise ValueError
    except ValueError:
        raise ActivationError(
            f"{ENV_X4_MIN_TOKENS}={raw!r}: a non-negative integer token count is required (default "
            f"{knobs.get('esmc_min_tok')})"
        ) from None
    out = dict(knobs, esmc_min_tok=n)
    X4_NOTES["threshold_set"] += 1
    sys.stderr.write(
        f"[esmfold2-opt] NOTE x4 threshold {ENV_X4_MIN_TOKENS}={n} (default {knobs.get('esmc_min_tok')}): ESMC-6B is "
        f"offloaded to CPU memory for inputs of {n} or more tokens.\n"
    )
    sys.stderr.flush()
    return out


def x4_census(knobs: dict, st: dict, tokens: Optional[List[int]] = None) -> dict:
    thr = int(knobs.get("esmc_min_tok") or 0)
    ev = int(st.get("esmc_offload_events") or 0)
    seen = list(XL_LM_TOKENS if tokens is None else tokens)
    exp = sum(1 for n in seen if n >= thr)
    state = "engaged" if (exp and ev == exp) else ("off-by-size" if (exp == 0 and ev == 0) else "MISMATCH")
    return {
        "state": state,
        "threshold": thr,
        "lm_passes": len(seen),
        "max_tokens": max(seen) if seen else 0,
        "events": ev,
        "expected": exp,
    }


def xl_stock_probes(xl_set) -> List[str]:
    """Add call counters to the upstream callables listed in `XL_PROBES`."""
    installed = []
    for key, (modname, cls, attr, lever) in XL_PROBES.items():
        if lever not in xl_set:
            continue
        owner = getattr(importlib.import_module(modname), cls)
        orig = getattr(owner, attr)
        if getattr(orig, "_ef2_opt_probe", None):
            XL_STOCK_CALLS[key] = 0
            installed.append(key)
            continue

        def make(orig, key):
            def probed(*a, **k):
                XL_STOCK_CALLS[key] = XL_STOCK_CALLS.get(key, 0) + 1
                return orig(*a, **k)

            probed._ef2_opt_probe = key
            probed.__wrapped__ = orig
            return probed

        setattr(owner, attr, make(orig, key))
        XL_STOCK_CALLS[key] = 0
        installed.append(key)
    return installed


def xl_gate(expected_folds: Optional[int] = None, replaced: Sequence[str] = ()) -> dict:
    """Check the XL optimization counters after a run, raising if any check fails."""
    if not XL_STATE.get("installed"):
        return {"checked": False}
    st = xl_stats() or {}
    knobs = XL_STATE.get("knobs") or {}
    replaced = [n for n in (XL_STATE.get("levers") or []) if n in set(replaced)]
    levers = [n for n in (XL_STATE.get("levers") or []) if n not in set(replaced)]
    bad = []
    x4 = None
    too_often = False
    for name in levers:
        kind, key = LEVERS[name].probe
        if name == "x4":
            x4 = x4_census(knobs, st)
            if x4["state"] == "MISMATCH":
                too_often |= x4["events"] > x4["expected"]
                bad.append(
                    f"x4 esmc_offload_events={x4['events']} expected={x4['expected']} ({x4['expected']} of "
                    f"{x4['lm_passes']} LM passes had >= {x4['threshold']} tokens, max {x4['max_tokens']} tokens)"
                )
            continue
        if not st.get(key):
            bad.append(f"{name} ({key}={st.get(key)})")
    folds = expected_folds
    probes = dict(XL_STOCK_CALLS)
    for key, n in probes.items():
        if n != 0:
            bad.append(
                f"{key} stock calls={n} expected=0 (calls reached the original code outside the "
                "XL optimization's scope)"
            )
    for name, calls, xl in (
        ("x3", "cond_calls", "cond_xl_calls"),
        ("x6", "s2p_calls", "s2p_xl_calls"),
        ("x7", "relpos_calls", "relpos_xl_calls"),
    ):
        if name in levers and st.get(calls, 0) != st.get(xl, 0):
            bad.append(
                f"{name} passthrough ({st.get(calls, 0) - st.get(xl, 0)} of {st.get(calls, 0)} calls used the "
                "original implementation)"
            )
    if folds is not None:
        for name, key, per in (("x8", "init_xl_calls", 1), ("x10", "disto_cpu_events", 1), ("x2b", "free_events", 3)):
            if name in levers and st.get(key, 0) != per * folds:
                too_often |= st.get(key, 0) > per * folds
                bad.append(
                    f"{name} {key}={st.get(key, 0)} expected={per * folds} ({per} per prediction, {folds} predictions)"
                )
    rec = {
        "checked": True,
        "ok": not bad,
        "failed": bad,
        "stats": st,
        "stock_probes": probes,
        "expected_folds": folds,
        "replaced_by_rowpair": replaced,
        "x4": x4,
        "too_often": too_often,
    }
    XL_STATE["gate"] = rec
    if bad:
        raise ActivationError("xl check failed: " + "; ".join(bad))
    return rec


def apply(model, res: Resolution, samples: int, out_dir: Optional[str] = None, n_gpu: int = 1) -> dict:
    """Install the memory optimizations for `res` on `model`."""
    if n_gpu != 1:
        from . import tp

        why, _code = tp.refusal(res.mode, int(n_gpu))
        raise ActivationError(
            f"big.apply(n_gpu={n_gpu}): "
            + (
                why
                or "requires n_gpu=1. For multiple GPUs, use run.sh pred --mode big --n_gpu P, which calls "
                "rowpair.install_rank on each rank"
            )
        )
    out: dict = {}
    if res.composition.get("xl"):
        out["xl"] = xl_install(model, res, samples)
    return out


def report() -> dict:
    """Return the XL install record and stats for status()."""
    out: dict = {}
    if XL_STATE.get("installed"):
        out["xl"] = dict(XL_STATE, stats=xl_stats())
    return out
