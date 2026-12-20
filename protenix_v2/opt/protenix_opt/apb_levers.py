"""Attention-with-pair-bias and MSA-module optimizations for Protenix.

They replace bound methods on module instances, so they install when InferenceRunner builds the model.
"""

from __future__ import annotations

import importlib
import os
import sys
from typing import Any, Dict, List, Optional, Tuple

from . import _core  # noqa: F401  # Makes the pinned opt_core importable without installation.
from .report import PREFIX, TAG, _token  # noqa: F401

# Installation order. `dit_attn_fp16` is applied by the `dit_attn` installer.
LEVERS: Tuple[str, ...] = ("dit_attn", "dit_attn_fp16", "atom_attn", "pf_attn", "opm_fused", "pwa_fused")
KERNEL_LEVERS: Tuple[str, ...] = ("dit_attn", "atom_attn", "pf_attn", "opm_fused", "pwa_fused")
PRECISION: Dict[str, str] = {"dit_attn_fp16": "dit_attn"}
ENVS: Dict[str, str] = {
    "dit_attn": "PTX_DIT_ATTN",
    "dit_attn_fp16": "PTX_DIT_ATTN_FP16",
    "atom_attn": "PTX_ATOM_ATTN",
    "pf_attn": "PTX_PF_ATTN",
    "opm_fused": "PTX_OPM_FUSED",
    "pwa_fused": "PTX_PWA_FUSED",
}
MARKS: Dict[str, str] = {
    "dit_attn": "DIT_ATTN:",
    "dit_attn_fp16": "DIT_ATTN_FP16:",
    "atom_attn": "ATOM_ATTN:",
    "pf_attn": "PF_ATTN:",
    "opm_fused": "OPM_FUSED:",
    "pwa_fused": "PWA_FUSED:",
}
INSTALL_FNS: Dict[str, str] = {
    "dit_attn": "install_dit_attn",
    "atom_attn": "install_atom_attn",
    "pf_attn": "install_pf_attn",
    "opm_fused": "install_opm_fused",
    "pwa_fused": "install_pwa_fused",
}
PACKAGES: Dict[str, Tuple[str, str]] = {
    "core": ("protenix_opt.apb_core", "opt_core.kernels.apb"),
    "msa": ("protenix_fpf_msa", "fpf_msa"),
}
LEVER_PKG: Dict[str, str] = {
    "dit_attn": "core",
    "dit_attn_fp16": "core",
    "atom_attn": "core",
    "pf_attn": "core",
    "opm_fused": "msa",
    "pwa_fused": "msa",
}
PACKAGE = "opt_core.kernels.apb"
IMPORT_NAME = "opt_core"
MSA_IMPORT_NAME = "protenix_fpf_msa"
STRATEGIES: Dict[str, str] = {
    "dit_attn": "F5.flash_attn_dense",
    "dit_attn_fp16": "F4.autocast_policy",
    "atom_attn": "F5.flash_attn_dense",
    "pf_attn": "LOCAL.protenix_v2.pf_attn",
    "opm_fused": "LOCAL.protenix_v2.opm_fused",
    "pwa_fused": "LOCAL.protenix_v2.pwa_fused",
}
# These kernels support only bf16 autocast. Calls with other dtypes fall back.
DTYPE_GATED: Tuple[str, ...] = ("pf_attn", "opm_fused", "pwa_fused")
GATED_ATTRS: Tuple[str, ...] = ("forward", "standard_multihead_attention")
REQUIRES_MSG = "dit_attn_fp16: requires dit_attn (PTX_DIT_ATTN=1)"
TESTED_TRITON: Tuple[str, ...] = ("3.7",)  # Triton major.minor versions the kernels were tested with.
_STATE: Dict[str, Any] = {
    "on": [],
    "patch": None,
    "installed": {},
    "errors": {},
    "named": {},
    "precision": None,
    "models": 0,
    "gate": {},
}


def from_env(lever: str, environ=None) -> bool:
    """Return whether the environment variable for `lever` is "1".

    Raise ValueError on values other than empty, 0 or 1.
    """
    env = ENVS[lever]
    v = (environ if environ is not None else os.environ).get(env)
    if v is None or v == "" or v == "0":
        return False
    if v == "1":
        return True
    raise ValueError(f"{env}={v!r}: expected 0 or 1")


def check_requires(on: List[str]) -> None:
    """Raise if a precision option is on without its kernel optimization."""
    for prec, kernel in PRECISION.items():
        if prec in on and kernel not in on:
            raise RuntimeError(REQUIRES_MSG if prec == "dit_attn_fp16" else f"{prec}: requires {kernel}")


def triton_note() -> Optional[str]:
    """Return a warning if the installed Triton version is untested, else None."""
    from opt_core.gates import dist_version

    v = dist_version("triton")
    if not v:
        return None
    mm = ".".join(v.split(".")[:2])
    return None if mm in TESTED_TRITON else f"untested triton {v}: engaged with the {'/'.join(TESTED_TRITON)} cells"


def _package(lever: str = "dit_attn"):
    """Import the package that installs `lever`, raising if it is missing."""
    imp, own = PACKAGES[LEVER_PKG[lever]]
    try:
        pkg = importlib.import_module(imp)
    except ImportError as e:
        where = (
            "the kit package itself"
            if LEVER_PKG[lever] == "core"
            else f"opt/forward/flashpairformer/third_party/{imp} (on the PYTHONPATH set by env.sh)"
        )
        raise RuntimeError(f"apb_levers: failed to import {imp} ({own}): {e!r}. It is bundled in {where}.") from e
    return pkg


def _version(lever: str) -> str:
    if LEVER_PKG[lever] == "core":
        from . import apb_core

        return apb_core.core_version()
    return str(
        getattr(sys.modules.get(MSA_IMPORT_NAME), "__version__", None) or getattr(_package(lever), "__version__", "?")
    )


def on_line(lever: str, st: dict, version: str, named: List[str]) -> str:
    """Format the log line for an installed kernel optimization."""
    cell = st.get("cell") or {}
    kv = " ".join(f"{k}={v}" for k, v in sorted(cell.items()))
    return (
        f"{MARKS[lever]}on({int(st.get('installed_on') or 0)} modules; cell={st.get('cell_key')}"
        + (f" {kv}" if kv else "")
        + f"; {PACKAGES[LEVER_PKG[lever]][1]} {version}"
        + (f"; NAMED {'; '.join(named)}" if named else "")
        + ")"
    )


def gate_tally(lever: str) -> dict:
    from .dtype_gate import new_tally

    g = _STATE.setdefault("gate", {})
    if lever not in g:
        g[lever] = new_tally()
    return g[lever]


def gate_installed(lever: str, model) -> int:
    """Add a per-call dtype check to the methods installed by a bf16-only optimization."""
    if lever not in DTYPE_GATED or model is None or not callable(getattr(model, "modules", None)):
        return 0
    import torch
    from .dtype_gate import gate_method

    tally = gate_tally(lever)
    n = 0
    for mod in model.modules():
        for attr in GATED_ATTRS:
            fn = mod.__dict__.get(attr)
            if (
                fn is None
                or getattr(fn, "_ptx_dtype_gate", None)
                or lever not in (getattr(fn, "_fpf_msa", None), getattr(fn, "_fpf_apb", None))
            ):
                continue
            setattr(mod, attr, gate_method(mod, attr, fn, tally, torch, lever))
            n += 1
    return n


def gate_census() -> Dict[str, Tuple[Optional[bool], str]]:
    from .dtype_gate import census

    if not _STATE.get("on") or not _STATE.get("gate"):
        return {}
    return {
        lever: census(_STATE["gate"].get(lever))
        for lever in DTYPE_GATED
        if lever in _STATE["on"] and lever in _STATE["gate"]
    }


def _installer(lever: str):
    """Return the runner hook that installs `lever` on runner.model and records the result.""" 

    def install_on(runner) -> None:
        pkg = _package(lever)
        fp16 = lever == "dit_attn" and "dit_attn_fp16" in _STATE["on"]
        try:
            if LEVER_PKG[lever] == "core":
                word = pkg.tier_word()
                fn = pkg.INSTALLERS[lever]
                st = fn(runner.model, word=word, fp16=fp16) if lever == "dit_attn" else fn(runner.model, word=word)
            else:
                fn = getattr(pkg, INSTALL_FNS[lever], None) or getattr(
                    importlib.import_module(PACKAGES[LEVER_PKG[lever]][0] + ".install"), INSTALL_FNS[lever]
                )
                st = fn(runner.model)
        except Exception as e:  # Fall back to upstream modules and log why. The run continues.
            _STATE["errors"][lever] = repr(e)
            _STATE["installed"][lever] = 0
            _STATE["named"][lever] = f"aside at install: {e!r}"
            sys.stderr.write(f"{PREFIX} {MARKS[lever]}aside(install: {e!r}; the modules keep the stock statement)\n")
            if lever == "dit_attn":
                _STATE["precision"] = "fp32"
                if os.environ.get("MODEL_OPT_VERBOSE") == "1":
                    sys.stderr.write(f"{PREFIX} {MARKS['dit_attn_fp16']}off\n")
            sys.stderr.flush()
            return
        if st.get("aside"):
            _STATE["named"][lever] = st["aside"]
            if os.environ.get("MODEL_OPT_VERBOSE") == "1":
                sys.stderr.write(f"{PREFIX} {MARKS[lever]}skipped({st['aside']})\n")
            if lever == "dit_attn":
                _STATE["precision"] = st.get("precision") or ("fp16" if fp16 else "fp32")
                if os.environ.get("MODEL_OPT_VERBOSE") == "1":
                    sys.stderr.write(f"{PREFIX} {MARKS['dit_attn_fp16']}{'on' if fp16 else 'off'}\n")
            sys.stderr.flush()
            return
        gate_installed(lever, getattr(runner, "model", None))
        left = int(st.get("left_alone") or 0)
        named = [
            n
            for n in (
                st.get("named"),
                (f"{left} module(s) owned by another lever left alone" if left else None),
                triton_note(),
            )
            if n
        ]
        _STATE["installed"][lever] = int(st.get("installed_on") or 0)
        _STATE["named"][lever] = "; ".join(named) if named else None
        if os.environ.get("MODEL_OPT_VERBOSE") == "1":
            sys.stderr.write(f"{PREFIX} {on_line(lever, st, _version(lever), named)}\n")
        if lever == "dit_attn":
            _STATE["precision"] = st.get("precision") or ("fp16" if fp16 else "fp32")
            if os.environ.get("MODEL_OPT_VERBOSE") == "1":
                sys.stderr.write(f"{PREFIX} {MARKS['dit_attn_fp16']}{'on' if fp16 else 'off'}\n")
        sys.stderr.flush()

    install_on.__name__ = f"install_{lever}"
    return install_on


def install(levers: List[str]) -> List[str]:
    """Register `levers` for installation on each new runner and return their status markers."""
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
    for imp, own in PACKAGES.values():
        pkg = sys.modules.get(imp)
        rep = getattr(pkg, "report", None) if pkg is not None else None
        if rep is None and pkg is not None:
            rep = getattr(sys.modules.get(imp + ".install"), "report", None)
        if rep is None:
            continue
        if imp == "protenix_opt.apb_core":
            # apb_core.report() describes dit_attn_exact, not these optimizations.
            rep = getattr(pkg, "lever_report", None)
        try:
            out.update(dict(rep()))
        except Exception as e:  # noqa: BLE001
            out[own + "_report_error"] = {"error": repr(e)}
    return out


def state() -> dict:
    from . import runner_seam

    rep = package_report()
    out: Dict[str, Any] = {
        "patched": runner_seam.patched(),
        "models": runner_seam.state()["runners"],
        "package": PACKAGE,
        "version": getattr(sys.modules.get(IMPORT_NAME), "__version__", None),
        "msa_version": getattr(sys.modules.get(MSA_IMPORT_NAME), "__version__", None),
    }
    for lever in KERNEL_LEVERS:
        r = rep.get(lever) or {}
        out[lever] = {
            "on": lever in _STATE["on"],
            "installed_on": int(r.get("installed_on") or _STATE["installed"].get(lever) or 0),
            "calls": int(r.get("calls") or 0),
            "cell_key": r.get("cell_key"),
            "cell": r.get("cell"),
            "named": _STATE["named"].get(lever) or r.get("named"),
            "error": _STATE["errors"].get(lever) or r.get("error"),
            "extra": {k: r.get(k) for k in ("chunks", "zcache_hits", "left_alone") if r.get(k) is not None},
            "served": dict(r.get("served") or {}),
            "aside_kinds": dict(r.get("aside_kinds") or {}),
            "producer": dict(r.get("producer") or {}),
            "gate": dict((_STATE.get("gate") or {}).get(lever) or {}) or None,
        }
    out["dit_attn"]["precision"] = (rep.get("dit_attn") or {}).get("precision") or _STATE.get("precision")
    pf = rep.get("dit_attn_fp16") or {}
    out["dit_attn_fp16"] = {
        "on": "dit_attn_fp16" in _STATE["on"],
        "engaged": bool(pf.get("on")) if pf else (_STATE.get("precision") == "fp16"),
        "engaged_calls": int(pf.get("engaged_calls") or 0),
        "kernel": "dit_attn",
        "error": pf.get("error"),
    }
    return out


def _rows_token(d: dict) -> str:
    return "+".join(f"{_token(k)}:{int(v)}" for k, v in sorted(d.items())) if d else "none"


def _count(v) -> Any:
    try:
        return int(v)
    except (TypeError, ValueError):
        return _token(v)


def evidence(lever: str) -> list:
    """Return the (key, value) pairs logged for `lever`."""
    st = state()
    if lever in PRECISION:
        r = st[lever]
        k = st[PRECISION[lever]]
        return [
            ("models", st["models"]),
            ("kernel", PRECISION[lever]),
            ("engaged", int(bool(r["engaged"]))),
            ("opd", "fp16"),
            ("kernel_modules", k["installed_on"]),
            ("kernel_calls", k["calls"]),
            ("fp16_calls", int(r.get("engaged_calls") or 0)),
        ]
    r = st.get(lever) or {}
    cell = r.get("cell") or {}
    pairs = [
        ("models", st.get("models", 0)),
        ("modules", int(r.get("installed_on") or 0)),
        ("calls", int(r.get("calls") or 0)),
        ("cell", r.get("cell_key") or "none"),
    ]
    if lever == "dit_attn":
        pairs.append(("precision", r.get("precision") or "none"))
    pairs += [(k, (int(v) if isinstance(v, bool) else _token(str(v)))) for k, v in sorted(cell.items())]
    for k, v in sorted((r.get("extra") or {}).items()):
        pairs.append((k, len(v) if isinstance(v, (list, tuple, set, dict)) else _count(v)))
    from .dtype_gate import aside_token

    aside = aside_token(r.get("gate"))
    if aside:
        pairs.append(("aside", aside))
    elif r.get("aside_kinds"):
        pairs.append(("aside", _rows_token(r["aside_kinds"])))
    pairs.append(("named", _token(r["named"]) if r.get("named") else "none"))
    if LEVER_PKG.get(lever) == "core":
        pairs.append(("served", int(sum(int(v) for v in (r.get("served") or {}).values()))))
        pairs.append(("rows", _rows_token(r.get("served") or {})))
        if lever == "pf_attn":
            pairs.append(("bias_rows", _rows_token(r.get("producer") or {})))
    return pairs
