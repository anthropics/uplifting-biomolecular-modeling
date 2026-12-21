"""Install fused optimizations for Protenix's diffusion sampler and atom attention.

The installers run when the inference runner is built and must run after those of sampler_fuse
and apb_levers.

The `atom_attn_exact` kernel handles the chunk batch counts whose cuBLAS numerics its install
determined. A call with any other count falls back to upstream (see `dtype_gate`).
"""

from __future__ import annotations

import importlib
import os
import sys
from typing import Any, Dict, List, Optional, Tuple

PREFIX = "[protenix-opt]"
LEVERS: Tuple[str, ...] = ("cond_dedupe", "dit_fused", "dit_lowp", "atom_fused", "atom_attn_exact")
KERNEL_LEVERS: Tuple[str, ...] = ("cond_dedupe", "dit_fused", "atom_fused", "atom_attn_exact")
# Maps each precision option to the kernel optimization that applies it.
PRECISION: Dict[str, str] = {"dit_lowp": "dit_fused"}
ENVS: Dict[str, str] = {
    "cond_dedupe": "PTX_COND_DEDUPE",
    "dit_fused": "PTX_DIT_FAST",
    "dit_lowp": "PTX_DIT_LOWP",
    "atom_fused": "PTX_ATOM_FAST",
    "atom_attn_exact": "PTX_ATOM_ATTN_EXACT",
}
LOWP_WORDS: Tuple[str, ...] = ("fp16", "bf16")
LOWP_OFF = "off"
MARKS: Dict[str, str] = {
    "cond_dedupe": "CONDDEDUPE:",
    "dit_fused": "DITFAST:",
    "dit_lowp": "DITLOWP:",
    "atom_fused": "ATOMFAST:",
    "atom_attn_exact": "ATOMATTNEXACT:",
}
PACKAGES: Dict[str, Tuple[str, str]] = {
    "ditfast": ("protenix_fpf_ditfast", "fpf_ditfast"),
    "atomx": ("protenix_opt.apb_atom_exact", "kernels.apb.atom_exact"),
}
LEVER_PKG: Dict[str, str] = {
    "cond_dedupe": "ditfast",
    "dit_fused": "ditfast",
    "dit_lowp": "ditfast",
    "atom_fused": "ditfast",
    "atom_attn_exact": "atomx",
}
INSTALL_FNS: Dict[str, str] = {
    "cond_dedupe": "install_cond_dedupe",
    "dit_fused": "install_dit_fast",
    "atom_fused": "install_atom_fast",
    "atom_attn_exact": "install",
}
STRATEGIES: Dict[str, str] = {
    "cond_dedupe": "LOCAL.protenix_v2.cond_dedupe",
    "dit_fused": "LOCAL.protenix_v2.dit_fused",
    "dit_lowp": "F4.autocast_policy",
    "atom_fused": "LOCAL.protenix_v2.atom_fused",
    "atom_attn_exact": "LOCAL.protenix_v2.atom_attn_exact",
}

_STATE: Dict[str, Any] = {
    "on": [],
    "patch": None,
    "installed": {},
    "errors": {},
    "reports": {},
    "lowp": None,
    "models": 0,
    "gate": {},
}


def from_env(lever: str, environ=None) -> bool:
    """Return whether an optimization's environment variable enables it, rejecting invalid values."""
    env = ENVS[lever]
    v = (environ if environ is not None else os.environ).get(env)
    if lever == "dit_lowp":
        if v is None or v == "" or v == LOWP_OFF:
            return False
        if v in LOWP_WORDS:
            return True
        raise ValueError(f"{env}={v!r}: expected {LOWP_OFF}, {' or '.join(LOWP_WORDS)}")
    if v is None or v == "" or v == "0":
        return False
    if v == "1":
        return True
    raise ValueError(f"{env}={v!r}: expected 0 or 1")


def lowp_word(environ=None) -> str:
    v = (environ if environ is not None else os.environ).get(ENVS["dit_lowp"])
    return v if v in LOWP_WORDS else LOWP_OFF


def check_requires(on: List[str]) -> None:
    """Raise if dit_lowp is enabled without dit_fused."""
    for prec, kernel in PRECISION.items():
        if prec in on and kernel not in on:
            raise RuntimeError(f"{prec}: requires {kernel} ({ENVS[prec]}={lowp_word()} with {ENVS[kernel]} != 1)")


def _package(lever: str):
    return importlib.import_module(PACKAGES[LEVER_PKG[lever]][0])


def installed_sites(lever: str, st: dict) -> int:
    if not st or not st.get("installed"):
        return 0
    if lever == "dit_fused":
        return int(st.get("blocks") or 0)
    if lever == "atom_fused":
        stacks = st.get("stacks") or {}
        return int(sum(int((v or {}).get("blocks") or 0) for v in stacks.values())) if isinstance(stacks, dict) else 0
    return 1


GATED: Tuple[str, ...] = ("atom_attn_exact",)
# Module global that the atom_attn_exact install replaces.
ATOMX_SITE = ("protenix.model.modules.primitives", "_local_attention")


def gate_tally(lever: str) -> dict:
    from .dtype_gate import new_tally

    g = _STATE.setdefault("gate", {})
    if lever not in g:
        g[lever] = new_tally()
    return g[lever]


def _atomx_site():
    try:
        mod = importlib.import_module(ATOMX_SITE[0])
    except ImportError:
        return None, None
    return mod, getattr(mod, ATOMX_SITE[1], None)


def gate_atom_attn_exact(prior) -> bool:
    """Wrap the fused ``_local_attention`` to fall back to ``prior``, upstream's function.

    The kernel raises ``kernel.Refused`` for a chunk batch count whose cuBLAS numerics the install
    did not determine. Such a call falls back and is counted by reason. It is also subtracted from
    the package's ``calls['kernel']``, which is incremented before that check.

    This function is idempotent. It returns False if ``_local_attention`` is missing or is not the
    fused version, or if there is no upstream function to fall back to.
    """
    mod, fused = _atomx_site()
    if mod is None or fused is None or not getattr(fused, "_atom_attn_exact", False):
        return False
    if getattr(fused, "_ptx_dtype_gate", None):
        return True
    if prior is None or prior is fused or getattr(prior, "_atom_attn_exact", False):
        return False
    _pkg = _package("atom_attn_exact")
    K = getattr(_pkg, "kernel", None) or importlib.import_module(PACKAGES["atomx"][0] + ".kernel")
    from .dtype_gate import gate_refusable

    def on_aside(word, _K=K):
        calls = (getattr(_K, "STATE", None) or {}).get("calls")
        if isinstance(calls, dict) and int(calls.get("kernel") or 0) > 0:
            calls["kernel"] -= 1

    setattr(
        mod, ATOMX_SITE[1], gate_refusable(fused, prior, (K.Refused,), gate_tally("atom_attn_exact"), on_aside=on_aside)
    )
    return True


def gate_census() -> Dict[str, Tuple[Optional[bool], str]]:
    from .dtype_gate import census

    if not _STATE.get("on") or not _STATE.get("gate"):
        return {}
    return {
        lever: census(_STATE["gate"].get(lever)) for lever in GATED if lever in _STATE["on"] and lever in _STATE["gate"]
    }


def _installer(lever: str):
    """Return a function that installs one kernel optimization on a runner's model."""

    def install_on(runner) -> None:
        pkg = _package(lever)
        fn = getattr(pkg, INSTALL_FNS[lever])
        if lever == "dit_fused" and lowp_word() == "fp16":
            from opt_core.gates import keep_float32_sums

            keep_float32_sums()
        # Capture the upstream function before the install replaces it.
        prior = _atomx_site()[1] if lever in GATED else None
        try:
            st = fn(runner.model)
        except Exception as e:
            _STATE["errors"][lever] = repr(e)
            sys.stderr.write(f"{PREFIX} {MARKS[lever]}unavailable({e!r})\n")
            sys.stderr.flush()
            raise
        st = dict(st or {})
        if lever in GATED:
            st["gated"] = gate_atom_attn_exact(prior)  # Fall back to upstream for calls the kernel rejects.
        _STATE["reports"][lever] = st
        _STATE["installed"][lever] = installed_sites(lever, st)
        if os.environ.get("MODEL_OPT_VERBOSE") == "1":
            sys.stderr.write(
                f"{PREFIX} {MARKS[lever]}installed({_STATE['installed'][lever]} sites; "
                f"{PACKAGES[LEVER_PKG[lever]][1]} {getattr(pkg, '__version__', '?')})\n"
            )
        if lever == "dit_fused":
            _STATE["lowp"] = st.get("lowp") or lowp_word()
            _bg = sys.modules.get(__package__ + ".big")
            # When mode `big` applies `apb_bias_chunk`, compute the DiT block biases one block at a time.
            if _bg is not None and _bg._STATE.get("apb_policy") is not None:
                _n = _bg.dit_bias_per_block(runner.model)
                if os.environ.get("MODEL_OPT_VERBOSE") == "1":
                    sys.stderr.write(
                        f"{PREFIX} MEM:apb_bias_chunk(dit_stacks_per_block={_n}; bound after dit_fused's install)\n"
                    )
            on = "dit_lowp" in _STATE["on"] and _STATE["lowp"] in LOWP_WORDS
            if os.environ.get("MODEL_OPT_VERBOSE") == "1":
                sys.stderr.write(
                    f"{PREFIX} {MARKS['dit_lowp']}{'on(word=' + str(_STATE['lowp']) + ')' if on else 'off'}\n"
                )
        sys.stderr.flush()

    install_on.__name__ = f"install_{lever}"
    return install_on


def install(levers: List[str]) -> List[str]:
    """Register the given optimizations with `runner_seam` and return their status markers."""
    from . import runner_seam

    check_requires(list(levers))
    out = []
    for lever in LEVERS:
        if lever not in levers:
            continue
        if lever not in _STATE["on"]:
            _STATE["on"].append(lever)
        if lever in KERNEL_LEVERS:
            runner_seam.add(lever, _installer(lever))
            _STATE["patch"] = runner_seam.arm()
            out.append(f"{MARKS[lever]}{'patched' if runner_seam.patched() else 'armed'}")
        else:
            out.append(f"{MARKS[lever]}requested")
    return out


def package_report() -> Dict[str, dict]:
    out: Dict[str, dict] = {}
    d = sys.modules.get(PACKAGES["ditfast"][0])
    if d is not None:
        try:
            rep = d.report() or {}
        except Exception as e:  # noqa: BLE001  # A reporting error should not fail the run.
            rep = {"error": repr(e)}
        for lever in ("cond_dedupe", "dit_fused", "atom_fused"):
            if isinstance(rep.get(lever), dict):
                out[lever] = rep[lever]
    x = sys.modules.get(PACKAGES["atomx"][0])
    if x is not None:
        try:
            out["atom_attn_exact"] = dict(x.report() or {})
        except Exception as e:  # noqa: BLE001
            out["atom_attn_exact"] = {"error": repr(e)}
    return out


def state() -> dict:
    from . import runner_seam

    rep = package_report()
    out: Dict[str, Any] = {
        "patched": runner_seam.patched(),
        "models": runner_seam.state()["runners"],
        "versions": {k: getattr(sys.modules.get(v[0]), "__version__", None) for k, v in PACKAGES.items()},
    }
    for lever in KERNEL_LEVERS:
        out[lever] = {
            "on": lever in _STATE["on"],
            "installed_on": int(_STATE["installed"].get(lever) or 0),
            "census": rep.get(lever) or {},
            "install": _STATE["reports"].get(lever) or {},
            "error": _STATE["errors"].get(lever),
            "gate": dict((_STATE.get("gate") or {}).get(lever) or {}) or None,
        }
    word = _STATE.get("lowp") or ((rep.get("dit_fused") or {}).get("lowp"))
    out["dit_lowp"] = {
        "on": "dit_lowp" in _STATE["on"],
        "engaged": word in LOWP_WORDS,
        "word": word or LOWP_OFF,
        "kernel": "dit_fused",
    }
    return out


def _token(v) -> str:
    s = str(v)
    for a, b in ((" ", ""), ("'", ""), ('"', ""), ("{", ""), ("}", ""), ("[", ""), ("]", "")):
        s = s.replace(a, b)
    return s or "none"


def evidence(lever: str) -> List[Tuple[str, Any]]:
    """Return (key, value) pairs for the optimization's log line."""
    st = state()
    if lever == "dit_lowp":
        r = st["dit_lowp"]
        return [("word", r["word"]), ("engaged", int(bool(r["engaged"]))), ("kernel", "dit_fused")]
    r = st.get(lever) or {}
    cen, ins = (r.get("census") or {}), (r.get("install") or {})
    pairs: List[Tuple[str, Any]] = [("models", st.get("models", 0)), ("sites", int(r.get("installed_on") or 0))]
    if lever == "cond_dedupe":
        pairs += [(k, int(cen.get(k) or 0)) for k in ("dedupe_calls", "stock_path_calls", "rows_in", "rows_computed")]
    elif lever == "dit_fused":
        pairs += [
            ("stack_calls", int(cen.get("stack_calls") or 0)),
            ("blocks_x_calls", int(cen.get("blocks_x_calls") or 0)),
            ("lowp", cen.get("lowp") or ins.get("lowp") or "none"),
            ("bias_slots", cen.get("bias_slots") or ins.get("bias_slots") or "none"),
            ("act", _token(cen.get("act") or ins.get("act") or "none")),
        ]
    elif lever == "atom_fused":
        sc = cen.get("stack_calls") or {}
        pairs += [
            (
                "stack_calls",
                _token(",".join(f"{k}:{v}" for k, v in sorted(sc.items())) if isinstance(sc, dict) else sc),
            ),
            ("blocks_x_calls", int(cen.get("blocks_x_calls") or 0)),
            ("cond_slots", cen.get("cond_slots") or ins.get("cond_slots") or "none"),
        ]
    elif lever == "atom_attn_exact":
        calls = cen.get("calls") or {}
        why = cen.get("original_path_reasons") or {}
        pairs += [
            ("kernel_calls", int(calls.get("kernel") or 0)),
            ("original_calls", int(calls.get("original") or 0)),
            ("original_reasons", _token(",".join(f"{k}:{v}" for k, v in sorted(why.items()))) if why else "none"),
            ("loadcheck", _token(len(ins.get("loadcheck") or [])) if ins else "none"),
            ("routes", _token(cen.get("routes") or ins.get("routes") or "none")),
        ]
        from .dtype_gate import aside_token

        aside = aside_token(r.get("gate"))
        if aside:
            pairs.append(("aside", aside))
    if r.get("error"):
        pairs.append(("error", _token(r["error"])[:120]))
    return pairs
