"""Patch Boltz-2's MSA-module layers to use fused Triton kernels.

`BOLTZ_FPF_MSA` selects the kernels: `opm` for OuterProductMean and `pwa` for PairWeightedAveraging.
Outputs are close to upstream's but not bit-identical. Unsupported or failed calls fall back to the
original forward, but out-of-memory errors propagate. Nothing is patched when the trunk is
row-sharded across GPUs.
"""

import atexit
import importlib.util
import os
import sys
from typing import Any, Dict, List, Optional

from opt_core.oom import is_oom

TAG = "boltz2-opt"
SWITCH = "BOLTZ_FPF_MSA"
BUNDLE = "forward"
PACKAGE = "fpf_msa"
PACKAGE_FILES = tuple(f"{BUNDLE}/{PACKAGE}/{f}" for f in ("__init__.py", "_compat.py", "boltz2.py"))
CORE_OPM = "opt_core.ops.msa_opm"
CORE_PWA = "opt_core.ops.msa_pwa"
UNITS: Dict[str, dict] = {  # Settings for each unit, including the class whose forward is patched.
    "opm": {
        "lever": "fpf_opm",
        "module": "boltz.model.layers.outer_product_mean",
        "cls": "OuterProductMean",
        "entry": "outer_product_mean",
        "cfg_switch": "BOLTZ_FPF_MSA_OPM_CFG",
        "bundle_cfg_env": "FPF_OPM_CFG",
        "strategy": "LOCAL.boltz2.fused_outer_product_mean",
    },
    "pwa": {
        "lever": "fpf_pwa",
        "module": "boltz.model.layers.pair_averaging",
        "cls": "PairWeightedAveraging",
        "entry": "msa_pair_weighted_avg",
        "cfg_switch": "BOLTZ_FPF_MSA_PWA_CFG",
        "bundle_cfg_env": "FPF_PWA_CFG",
        "strategy": "LOCAL.boltz2.fused_pair_weighted_averaging",
    },
}
LEVERS = tuple(u["lever"] for u in UNITS.values())  # Optimizations this module can install.
EXPECTED = ()  # No fallbacks are expected because the kernels support Boltz-2's layer dimensions.
_STATE: Dict[str, Any] = {
    "execution": {},
    "n_gpu": 1,
    "ledgers": {},
    "applied": [],
    "patched": [],
    "units": [],
    "facts": {},
    "orig": {},
    "classes": {},
}


def _env(environ):
    return os.environ if environ is None else environ


def units(environ=None) -> List[str]:
    """Return the units named by `BOLTZ_FPF_MSA`, in order and without duplicates."""
    raw = [t.strip().lower() for t in (_env(environ).get(SWITCH) or "").split(",") if t.strip()]
    out: List[str] = []
    for t in raw:
        if t not in UNITS:
            raise ValueError(
                f"{SWITCH}={_env(environ).get(SWITCH)!r}: unknown optimization '{t}', expected one of {'|'.join(UNITS)}"
            )
        if t not in out:
            out.append(t)
    return out


def requested(environ=None) -> bool:
    return bool(units(environ))


def levers_of(environ=None) -> List[str]:
    return [UNITS[u]["lever"] for u in units(environ)]


def carried_problems() -> List[str]:
    from . import stack

    problems, _ = stack.check_kit_files(list(PACKAGE_FILES))
    return list(problems)


def problems(environ=None) -> List[str]:
    """Return errors in unit names or bundled files, without importing torch."""
    env = _env(environ)
    try:
        us = units(env)
    except ValueError as e:
        return [str(e)]
    if not us:
        return []
    return carried_problems()


def _load_package():
    """Import the bundled `fpf_msa` package and return its `boltz2` module."""
    from . import stack

    if PACKAGE not in sys.modules:
        pkg_dir = stack.kit_path(f"{BUNDLE}/{PACKAGE}")
        spec = importlib.util.spec_from_file_location(
            PACKAGE, os.path.join(pkg_dir, "__init__.py"), submodule_search_locations=[pkg_dir]
        )
        if spec is None or spec.loader is None:
            raise RuntimeError(f"{PACKAGE}: no importable package at {pkg_dir}")
        mod = importlib.util.module_from_spec(spec)
        sys.modules[PACKAGE] = mod
        spec.loader.exec_module(mod)
    import importlib as _il

    return _il.import_module(f"{PACKAGE}.boltz2")


def _cfg_facts(unit: str) -> Dict[str, Any]:
    """Return the Triton version and tile configuration for a unit's kernel."""
    import importlib as _il

    facts: Dict[str, Any] = {"cfg_switch": os.environ.get(UNITS[unit]["cfg_switch"], "") or None}
    try:
        import triton

        facts["triton"] = triton.__version__
    except Exception as e:  # noqa: BLE001
        facts["triton"] = f"unavailable: {type(e).__name__}"
    try:
        if unit == "opm":
            O = _il.import_module(CORE_OPM)
            cfg, source = O.cfg_for("mask_norm", 128)
            name = O.cfg_name(cfg) or "?"
            facts.update(
                tma=bool(O._tma_available()),
                cfg=(
                    source if source.startswith("override:") else name if source == "default" else f"{name}({source})"
                ),
                tiles=dict(cfg),
                card_min_tokens=card_min_tokens("opm"),
            )
        else:
            P = _il.import_module(CORE_PWA)
            name = os.environ.get("FPF_PWA_CFG", "").strip()
            facts.update(
                cfg=(name or "default"),
                tiles=dict(P.CFG_VARIANTS[name])
                if name and hasattr(P, "CFG_VARIANTS") and name in P.CFG_VARIANTS
                else None,
            )
    except Exception as e:  # noqa: BLE001
        facts["cfg_error"] = f"{type(e).__name__}: {str(e)[:200]}"
    return facts


# Skip the `pwa` kernel when its value tensor has at least this many elements. The kernel uses int64
# offsets, so the limit can exceed 2^31.
INT32_LIMIT = 35_000_000 * 256 + 1
SKIP_INT32 = "int32_limit"
SKIP_BELOW = "below_min_tokens"
# Minimum tokens per compute capability. On A100 the `opm` kernel is faster only above 384 tokens,
# where Boltz-2 chunks the outer product.
CARD_MIN_TOKENS: Dict[str, Dict[str, int]] = {"8.0": {"opm": 385}}


def device_cc() -> Optional[str]:
    if "cc" not in _STATE:
        try:
            import torch

            _STATE["cc"] = "%d.%d" % torch.cuda.get_device_capability(0) if torch.cuda.is_available() else None
        except Exception:  # noqa: BLE001
            _STATE["cc"] = None
    return _STATE["cc"]


def card_min_tokens(unit: str) -> Optional[int]:
    return (CARD_MIN_TOKENS.get(device_cc() or "") or {}).get(unit)


def precall_disposition(unit: str, module, args, kwargs) -> Optional[str]:
    """Return why this call should run the original forward, or None to launch the kernel."""
    m = args[0] if args else kwargs.get("m")
    shape = getattr(m, "shape", None)
    if shape is None or len(shape) < 3:
        return None
    floor = card_min_tokens(unit)
    if floor is not None and int(shape[-2]) < floor:
        return f"{SKIP_BELOW}:N={int(shape[-2])}<{floor}(cc{device_cc()})"
    if unit != "pwa":
        return None
    n = int(shape[-3]) * int(shape[-2]) * int(getattr(module, "num_heads")) * int(getattr(module, "c_h"))
    return f"{SKIP_INT32}:S·N·HC={n}>=2^31" if n >= INT32_LIMIT else None


def skip_by_name(unit: str, ledger, why: str, args) -> int:
    kind = why.split(":", 1)[0]
    by = dict(ledger.get("skipped_by_name") or {})
    by[kind] = int(by.get(kind, 0)) + 1
    ledger.set("skipped_by_name", by)
    ledger.set("skipped_last", why)
    n = sum(by.values())
    if n <= 2:
        m = args[0] if args else None
        shape = "x".join(str(int(d)) for d in getattr(m, "shape", ())) or "?"
        sys.stderr.write(
            f"[{TAG}] {UNITS[unit]['lever']}: call #{n} skipped_by_name on {UNITS[unit]['cls']} input {shape} "
            f"({why}). Running the original {UNITS[unit]['cls']} forward for this call.\n"
        )
    return n


def skipped(ledger) -> Dict[str, int]:
    return dict(ledger.get("skipped_by_name") or {}) if ledger is not None else {}


def execution_word(ledger) -> str:
    w = f"executed:{ledger.fields().get('calls', 0)}"
    for kind, n in sorted(skipped(ledger).items()):
        w += f",skipped_by_name:{kind}:{n}"
    return w


def dispatch(unit: str, ledger, entry, fallback_exc, module, args, kwargs, orig):
    """Run the original forward for skipped calls, otherwise try the kernel."""
    why = precall_disposition(unit, module, args, kwargs)
    if why is not None:
        skip_by_name(unit, ledger, why, args)
        return orig()
    return serve(unit, ledger, entry, fallback_exc, module, args, kwargs, orig)


def serve(unit: str, ledger, entry, fallback_exc, module, args, kwargs, orig):
    """Run the kernel, falling back to `orig` on unsupported inputs or non-OOM errors."""
    m = args[0] if args else None
    shape = "x".join(str(int(d)) for d in getattr(m, "shape", ())) or "?"
    try:
        out = entry(module, *args, **kwargs)
    except fallback_exc as e:
        ledger.fallback(str(getattr(e, "reason", None) or (e.args[0] if e.args else type(e).__name__)))
        return orig()
    except Exception as e:  # noqa: BLE001
        if is_oom(e): raise
        n = ledger.error(e)
        if n <= 2:
            sys.stderr.write(
                f"[{TAG}] {UNITS[unit]['lever']}: kernel error #{n} on {UNITS[unit]['cls']} input {shape} "
                f"({type(e).__name__}: {str(e)[:240]}). Falling back to the original {UNITS[unit]['cls']} "
                "forward for this call.\n"
            )
        return orig()
    ledger.serve(
        f"{shape}/{str(getattr(m, 'dtype', '')).replace('torch.', '')}",
        first={
            "shape": shape,
            "chunk": kwargs.get("chunk_size", args[2] if unit == "opm" and len(args) > 2 else None)
            if unit == "opm"
            else kwargs.get("chunk_heads", args[3] if len(args) > 3 else None),
        },
    )
    return out


REPLACED = "replaced_by_rowpair"


def worker_n_gpu(env=None) -> int:
    """Return the number of GPUs the trunk is row-sharded across."""
    from .rowpair import ENV_P

    v = ((os.environ if env is None else env).get(ENV_P) or "").strip()
    return int(v) if v.isdigit() and int(v) > 1 else 1


def replaced_statement(unit: str) -> str:
    from .rowpair import REPLACED_LEVERS

    return REPLACED_LEVERS[UNITS[unit]["lever"]]


def dispositions() -> Dict[str, str]:
    return {UNITS[u]["lever"]: w for u, w in (_STATE.get("execution") or {}).items() if w == REPLACED}


def apply(spec: Optional[str] = None) -> List[str]:
    """Patch the requested units' forwards and return the optimizations installed.

    Does nothing if already applied. `spec` overrides `BOLTZ_FPF_MSA`.
    """
    if _STATE["ledgers"] or _STATE["execution"]:
        return list(_STATE["applied"])
    env = dict(os.environ)
    if spec is not None:
        env[SWITCH] = str(spec)
    us = units(env)
    if not us:
        return []
    ngpu = worker_n_gpu(env)
    _STATE["n_gpu"] = ngpu
    if ngpu > 1:  # The row-sharded trunk computes both ops itself, so nothing is patched.
        _STATE["units"] = list(us)
        _STATE["execution"] = {u: REPLACED for u in us}
        if not _STATE.get("atexit"):
            atexit.register(_exit_lines)
            _STATE["atexit"] = True
        for u in us:
            sys.stderr.write(line(u) + "\n")
        return []
    bad = carried_problems()
    if bad:
        raise RuntimeError(f"{SWITCH}: bundled kernel files failed verification: " + "; ".join(bad))
    for u in us:  # Copy tile settings to the FPF_*_CFG variables that the kernels read.
        v = (os.environ.get(UNITS[u]["cfg_switch"]) or "").strip()
        if v:
            os.environ[UNITS[u]["bundle_cfg_env"]] = v
    import importlib as _il
    from opt_core.counters import Ledger

    B2 = _load_package()
    FPFFallback = _il.import_module(f"{PACKAGE}._compat").FPFFallback
    applied: List[str] = []
    for u in us:
        U = UNITS[u]
        M = _il.import_module(U["module"])
        cls = getattr(M, U["cls"])
        entry = getattr(B2, U["entry"])
        if u == "opm":
            cfg = (os.environ.get("FPF_OPM_CFG") or "").strip()
            O = _il.import_module(CORE_OPM)
            if cfg and cfg not in getattr(O, "CFG_VARIANTS", {}):
                raise RuntimeError(f"{U['cfg_switch']}={cfg!r}: not a configuration of {CORE_OPM}.CFG_VARIANTS")
        else:
            cfg = (os.environ.get("FPF_PWA_CFG") or "").strip()
            P = _il.import_module(CORE_PWA)
            if cfg and cfg not in getattr(P, "CFG_VARIANTS", {}):
                raise RuntimeError(f"{U['cfg_switch']}={cfg!r}: not a configuration of {CORE_PWA}.CFG_VARIANTS")
        ledger = Ledger(
            U["lever"], impl=f"{PACKAGE}.boltz2:{U['entry']}", origin="core", min_tokens=None, expected=EXPECTED
        )
        facts = _cfg_facts(u)
        for k, v in facts.items():
            ledger.set(k, v)
        orig_forward = cls.forward

        def forward(self, *args, _u=u, _ledger=ledger, _entry=entry, _orig=orig_forward, **kwargs):
            return dispatch(
                _u, _ledger, _entry, FPFFallback, self, args, kwargs, orig=lambda: _orig(self, *args, **kwargs)
            )

        cls.forward = forward
        _STATE["ledgers"][u] = ledger
        _STATE["orig"][u] = orig_forward
        _STATE["classes"][u] = cls
        _STATE["facts"][u] = facts
        _STATE["patched"].append(f"{U['cls']}.forward")
        applied.append(U["lever"])
    _STATE["applied"] = applied
    _STATE["units"] = us
    _STATE["execution"] = {u: "executed" for u in us}
    if not _STATE.get("atexit"):
        atexit.register(_exit_lines)
        _STATE["atexit"] = True
    for u in us:
        sys.stderr.write(line(u, "on") + "\n")
    return list(applied)


def _exit_lines() -> None:
    for u in _STATE.get("units") or []:
        sys.stderr.write(line(u) + "\n")


def undo() -> None:
    """Restore the original forwards."""
    for u, cls in (_STATE.get("classes") or {}).items():
        cls.forward = _STATE["orig"][u]
    _STATE.update(ledgers={}, applied=[], patched=[], units=[], facts={}, orig={}, classes={}, execution={}, n_gpu=1)


def verdict(ledger) -> Dict[str, Any]:
    g = ledger.gate()
    return {"ok": bool(g.ok), "idle": False, "reason": g.reason}


def line(unit: str, state: Optional[str] = None, reason: Optional[str] = None) -> str:
    """Format one unit's status log line."""
    U = UNITS[unit]
    ledger = _STATE["ledgers"].get(unit)
    if ledger is None:
        from opt_core.report import lever_line

        if _STATE["execution"].get(unit) == REPLACED:
            return lever_line(
                TAG,
                U["lever"],
                "skipped",
                ("impl", f"{PACKAGE}.boltz2:{U['entry']}"),
                ("origin", "kit"),
                ("n_gpu", _STATE["n_gpu"]),
                ("execution", REPLACED),
                ("statement", replaced_statement(unit).split(" (")[0].replace(" ", "_")),
                reason=reason or REPLACED,
                strategy=U["strategy"],
            )
        return lever_line(
            TAG,
            U["lever"],
            "off",
            ("impl", f"{PACKAGE}.boltz2:{U['entry']}"),
            ("origin", "kit"),
            reason=reason or "not_requested",
            strategy=U["strategy"],
        )
    v = verdict(ledger)
    return ledger.line(
        TAG,
        state,
        reason,
        strategy=U["strategy"],
        execution=execution_word(ledger),
        gate="ok" if v["ok"] else "refused",
    )


def report() -> Dict[str, Any]:
    if not _STATE["ledgers"] and not _STATE["execution"]:
        return {
            "applied": [],
            "disabled": {},
            "units": {},
            "lines": [],
            "gate": None,
            "patched": [],
            "n_gpu": _STATE["n_gpu"],
        }
    if not _STATE["ledgers"]:
        per = {
            u: {
                "lever": UNITS[u]["lever"],
                "execution": REPLACED,
                "statement": replaced_statement(u),
                "census": {"calls": 0, "served": 0, "fallback": 0, "fallback_by": {}, "errors": {}},
                "gate": {"ok": True, "idle": True, "reason": REPLACED},
                "line": line(u),
            }
            for u in _STATE["units"]
        }
        return {
            "applied": [],
            "disabled": {},
            "units": per,
            "lines": [p["line"] for p in per.values()],
            "gate": {"ok": True, "idle": True, "reason": REPLACED},
            "patched": [],
            "variant": ",".join(_STATE["units"]),
            "expected": list(EXPECTED),
            "n_gpu": _STATE["n_gpu"],
            "execution": dict(_STATE["execution"]),
        }
    per = {}
    for u, ledger in _STATE["ledgers"].items():
        per[u] = {
            "lever": UNITS[u]["lever"],
            "execution": execution_word(ledger),
            "skipped_by_name": skipped(ledger),
            "census": ledger.fields(),
            "gate": verdict(ledger),
            "line": line(u),
            **{k: v for k, v in (_STATE["facts"].get(u) or {}).items()},
        }
    ok = all(p["gate"]["ok"] for p in per.values())
    return {
        "applied": list(_STATE["applied"]),
        "disabled": {},
        "units": per,
        "lines": [p["line"] for p in per.values()],
        "gate": {
            "ok": ok,
            "idle": False,
            "reason": None
            if ok
            else "; ".join(f"{u}: {p['gate']['reason']}" for u, p in per.items() if not p["gate"]["ok"]),
        },
        "patched": list(_STATE["patched"]),
        "variant": ",".join(_STATE["units"]),
        "expected": list(EXPECTED),
        "n_gpu": _STATE["n_gpu"],
        "execution": {u: p["execution"] for u, p in per.items()},
    }
