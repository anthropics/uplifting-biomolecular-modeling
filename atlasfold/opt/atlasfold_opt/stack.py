"""Activate a mode's optimizations and record which were applied."""

import atexit
import os
import sys
import time
from typing import Dict, List, Optional

from . import TAG, ENV, STOCK, __version__, ActivationError, _core
from .modes import MODES, MODE_NAMES, levers_of

_REPORT: Optional[dict] = None
_INSTALLED: List = []
_T0 = time.time()


def _emit(line: str) -> str:
    sys.stderr.write(line + "\n")
    sys.stderr.flush()
    return line


def status() -> dict:
    return dict(_REPORT) if _REPORT else {"active": False, "reason": "enable() has not run"}


def _fit_numba() -> None:
    """Cap numba threads at the available CPUs, since upstream requests four."""
    numba = sys.modules.get("numba")
    if (cpus := numba.config.NUMBA_NUM_THREADS if numba else len(os.sched_getaffinity(0))) < 4:
        os.environ.setdefault("NUMBA_NUM_THREADS", str(cpus))


def _gpu_probe() -> dict:
    try:
        import torch

        if not torch.cuda.is_available():
            return {"name": "none", "cc": None, "sm": None, "cuda": False}
        p = torch.cuda.get_device_properties(0)
        return {
            "name": p.name,
            "cc": f"{p.major}.{p.minor}",
            "sm": f"sm{p.major}{p.minor}",
            "memory_mib": p.total_memory // 2**20,
            "cuda": True,
            "torch": torch.__version__,
        }
    except Exception as e:  # noqa: BLE001
        return {"name": "none", "cc": None, "sm": None, "cuda": False, "error": type(e).__name__}


def _stock_facts() -> dict:
    facts = {"importable": False}
    try:
        import importlib.metadata as md

        try:
            facts["dist_version"] = md.version("atlasfold")
        except md.PackageNotFoundError:
            facts["dist_version"] = None
        import importlib.util as u

        spec = u.find_spec("atlasfold")
        facts["importable"] = spec is not None
        facts["location"] = os.path.dirname(spec.origin) if spec and spec.origin else None
        cue = u.find_spec("cuequivariance_torch")
        facts["cuequivariance_torch"] = md.version("cuequivariance-torch") if cue else None
    except Exception as e:  # noqa: BLE001
        facts["error"] = repr(e)
    return facts


def _fill_word(det_facts: dict) -> str:
    if not det_facts.get("det"):
        return "na"
    v = det_facts.get("fill_uninitialized_memory")
    return str(int(v)) if isinstance(v, bool) else str(v)


# Import torch first so the cuEquivariance ops can find its CUDA libraries.
WARM_LIBRARIES = ("torch", "cuequivariance_ops_torch", "cuequivariance_torch")


def warm_imports(prefix: str) -> Dict:
    """Import heavy libraries once at activation."""
    try:
        import opt_core

        rep = dict(opt_core.warm_imports(libraries=WARM_LIBRARIES, origin="atlasfold_opt.activate"))
        words = ",".join(f"{k}:{v}" for k, v in rep.items()) or "none"
    except Exception as e:  # noqa: BLE001  # Not fatal: the libraries then load on first use.
        rep, words = {}, f"unavailable:{type(e).__name__}"
    if os.environ.get("MODEL_OPT_VERBOSE") == "1":
        _emit(f"{prefix} NOTE warm_imports={words} origin=activate")
    return rep


def _only_missing(why: str) -> bool:
    """Return whether an optimization was skipped only for a missing dependency.

    Other skips are fatal without --allow-partial, since they can mean that upstream code was edited
    or an installer failed partway.
    """
    missing = why.startswith("requires:") or any(
        word in why for word in ("ImportError", "ModuleNotFoundError", "_missing", "_absent")
    )
    return missing and not why.startswith(
        ("raised:", "source:", "not_innermost:", "no_hoist:", "wrapped:", "attention_wrapper:")
    )


def activate(
    mode: str,
    *,
    strict: bool = False,
    trigger: str = None,
    det: int = None,
    n_gpu: int = 1,
    allow_partial: bool = None,
    inputs: dict = None,
) -> dict:
    global _REPORT
    if _REPORT is not None:  # The first activation wins.
        if (trigger or "").startswith("worker"):  # In a --gpu-ids worker, the import hook may have run first.
            _REPORT["trigger"] = trigger
        return dict(_REPORT)
    core = _core.gate()
    from opt_core import report as R
    from opt_core.modes import levers_label

    prefix = R.prefix(TAG)
    if mode not in MODES:
        _emit(
            R.not_active_line(TAG, f"unknown_mode:{mode} (expected one of {','.join(MODE_NAMES)})", None)
            if hasattr(R, "not_active_line")
            else f"{prefix} NOT ACTIVE: reason=unknown_mode:{mode}"
        )
        raise SystemExit(3)
    allow_partial = bool(allow_partial) if allow_partial is not None else (os.environ.get("AFO_ALLOW_PARTIAL") == "1")
    det = int(det if det is not None else os.environ.get("AFO_DET", "0") or 0)
    from . import ablation as A  # Validate MODEL_OPT_LEVERS_OFF before applying any optimization.

    ablated = A.requested()
    try:
        row = A.row_without(mode, ablated) if ablated else levers_of(mode)
        why = A.reasons(mode, ablated)
    except A.AblationError as e:
        _emit(f"{prefix} NOT ACTIVE: reason=levers_off_refused: {e}")
        raise SystemExit(3)
    ablated = list(why)
    rep: Dict = {
        "active": False,
        "mode": mode,
        "kit": "atlasfold",
        "package_version": __version__,
        "core_version": core["installed"]["version"],
        "stock": STOCK,
        "trigger": trigger or "api",
        "n_gpu": int(n_gpu),
        "det": det,
        "levers_selected": list(row),
        "levers_ablated": list(ablated),
        "ablation_reasons": dict(why),
        "levers_applied": [],
        "levers_skipped": {},
        "t_activate": time.time(),
    }
    if mode == "off":
        rep.update(
            active=False, reason="mode_off: original code (pred --mode off runs the original CLI in a clean subprocess)"
        )
        _REPORT = rep
        return dict(rep)
    stock = _stock_facts()
    rep["stock_facts"] = stock
    if not stock.get("importable"):
        _emit(
            f"{prefix} NOT ACTIVE: reason=stock_missing: atlasfold is not importable (run pip install -e stock/src or "
            "set PYTHONPATH=stock/src/src)"
        )
        raise SystemExit(3)
    from . import unstarted

    command = (
        trigger == "cli"
        or "atlasfold_opt.workers" in sys.modules
        or str(getattr(sys.modules["__main__"], "__file__", "")).endswith("/bin/atlasfold")
    )
    card = None if command else unstarted.card()
    with unstarted.answering(card, get_device_properties=card):
        gpu = _gpu_probe()
        rep["gpu"] = gpu
    _fit_numba()
    if strict and not gpu.get("cuda"):
        _emit(
            f"{prefix} NOT ACTIVE: reason=no_cuda_device (the kit's optimizations require an NVIDIA "
            "GPU; use --mode off on CPU)"
        )
        raise SystemExit(3)
    if int(n_gpu) > 1:
        _emit(
            f"{prefix} WARNING: --n_gpu {n_gpu} is ignored, since each input is folded on one GPU. To share several "
            "inputs among GPUs, use atlasfold's --gpu-ids."
        )
        n_gpu = rep["n_gpu"] = 1
    late = False
    try:
        from opt_core import instances as I

        late = I.instance_check("atlasfold.model.model", "AtlasFold").get("n", 0) > 0
        if not late:
            I.register_instance_counter("atlasfold.model.model", "AtlasFold")
    except Exception as e:  # noqa: BLE001
        rep["instance_counter"] = f"unavailable:{type(e).__name__}"
    from . import det as D

    rep["det_facts"] = D.apply(det, TAG)
    if mode in ("fast", "big"):
        from . import many_chains

        many_chains.install(TAG)
    if late or not gpu.get("cuda"):  # Patched class methods would not reach an existing model consistently.
        from opt_core import lost
        from opt_core.mem.torch_hostpair import LayerNormGuard

        LayerNormGuard().install()
        why = "enable() was called after load_model(), and must come first" if late else "no GPU was found"
        lost.as_off(prefix, mode, why, loses_fixes=False)
        return dict(rep, reason="late_activation" if late else "no_cuda_device")
    rep["warm_imports"] = warm_imports(prefix)
    if card:
        # Import now so libraries don't capture the torch.cuda mocks from unstarted.answering().
        __import__("atlasfold.model")
    from .hooks import installers as _installers

    installers = _installers()
    ctx: Dict = {"mode": mode, "det": det, "inputs": dict(inputs or {})}
    rep["inputs"] = dict(inputs or {})
    for lever in row:
        if lever == "lever_report":
            rep["levers_applied"].append(lever)
            continue
        fn = installers.get(lever)
        if fn is None:
            rep["levers_skipped"][lever] = "no_installer"
            continue
        try:
            with unstarted.answering(card):
                ins = fn(mode, TAG, ctx)
        except Exception as e:  # noqa: BLE001
            rep["levers_skipped"][lever] = f"raised:{type(e).__name__}:{str(e)[:120]}"
            continue
        if ins.applied:
            rep["levers_applied"].append(lever)
            _INSTALLED.append(ins)
        else:
            rep["levers_skipped"][lever] = ins.reason or "not_applied"
    rep["ctx"] = {k: v for k, v in ctx.items() if isinstance(v, (int, float, str))}
    partial = bool(rep["levers_skipped"])
    rep["partial"] = partial
    rep["allow_partial"] = allow_partial
    label = levers_label(rep["levers_applied"]) if rep["levers_applied"] else "none"
    skipped = ",".join(f"{k}:{v}" for k, v in rep["levers_skipped"].items()) or "none"
    abl = ((A.TOKEN, A.token(ablated)),) if ablated else ()
    head = R.kv(
        ("mode", mode),
        ("n_gpu", int(n_gpu)),
        ("gpu", R.gpu_label(gpu)),
        ("levers", label),
        ("skipped", skipped),
        *abl,
        ("stock", f"atlasfold@{STOCK['commit'][:7]}"),
        ("cueq", stock.get("cuequivariance_torch") or "none"),
        ("torch", gpu.get("torch", "?")),
        ("core", core["installed"]["version"]),
        ("kit", __version__),
        ("det", det),
        ("fill", _fill_word(rep["det_facts"])),
        ("trigger", trigger or "api"),
    )
    if not all(map(_only_missing, rep["levers_skipped"].values())) and not allow_partial:
        _emit(
            f"{prefix} PARTIAL ERROR: failed to enable some optimizations ({skipped}). Use --allow-partial or set "
            "AFO_ALLOW_PARTIAL=1 to continue without them."
        )
        _emit(f"{prefix} NOT ACTIVE: reason=partial_activation {head}")
        raise SystemExit(3)
    lose(
        {
            lever: (
                "the original code that it replaces was edited"
                if why.startswith("source:")
                else "it could not be installed"
            )
            + f" ({why})"
            for lever, why in rep["levers_skipped"].items()
        },
        mode,
    )
    # Without cuEquivariance, the triangle attention and `pair_block_residual` optimizations never run.
    if "cuequivariance_missing" in skipped:
        lose(
            {
                lever: "they only run when cuEquivariance is installed"
                for lever in rep["levers_applied"]
                if "triatt" in lever or lever == "pair_block_residual"
            },
            mode,
        )
    from opt_core.mem.torch_hostpair import LayerNormGuard
    from . import guard

    LayerNormGuard().install()
    guard.install(mode, [ins.facts for ins in _INSTALLED])
    rep["active"] = True
    if ablated or os.environ.get("MODEL_OPT_VERBOSE") == "1":
        _emit(f"{prefix} ACTIVE {head}")
    else:
        _emit(
            f"{prefix} Running with --mode {mode}."
            + (
                ""
                if gpu.get("cc") in ("8.0", "9.0")
                else " Some optimizations may not run on this GPU. Set MODEL_OPT_VERBOSE=1 to see which."
            )
        )
    _REPORT = rep
    _register_exit_lines()
    return dict(rep)


def lose(levers: dict, mode: str = None) -> None:
    if levers and (mode := mode or (_REPORT or {}).get("mode")):
        from opt_core import lost

        lost.go_on(f"[{TAG}]", mode, levers)


def doubtful(why) -> bool:
    """Return whether a failed check's reason may mean a wrong result, not only slower code."""
    return any(word in str(why) for word in ("gate_raised", "=probe:", ",probe:"))


def warn_of_losses(refused) -> None:
    lose({lever: f"slower code did some or all of its work ({why})" for lever, why in refused if not doubtful(why)})


def warn_of_doubts(refused) -> None:
    for lever, why in refused:
        if doubtful(why):
            _emit(
                f"[{TAG}] WARNING: optimization {lever} failed a check ({why}), so this run's results may differ from "
                "the original code's. To run without it, add it to MODEL_OPT_LEVERS_OFF."
            )


def _register_exit_lines() -> None:
    from opt_core import report as R

    for ins in _INSTALLED:
        for i, line_fn in enumerate(ins.lines):
            R.register_exit_tally(f"{TAG}/{ins.lever}/{i}", lambda f=line_fn: f(), verbose_only=True)
    from . import ablation as A

    for lever, text in zip(
        _REPORT.get("levers_ablated") or [],
        A.lever_lines(TAG, _REPORT.get("levers_ablated") or [], _REPORT.get("ablation_reasons")),
    ):
        R.register_exit_tally(f"{TAG}/{lever}/levers_off", lambda t=text: t, verbose_only=True)

    def exit_line(*_a, **_k):
        gates = []
        for ins in _INSTALLED:
            for g in ins.gates:
                try:
                    gg = g()
                    gates.append((ins.lever, bool(getattr(gg, "ok", True)), getattr(gg, "reason", None)))
                except Exception as e:  # noqa: BLE001
                    gates.append((ins.lever, False, f"gate_raised:{type(e).__name__}"))
        # The pred command reports these failures itself.
        if not _REPORT.get("trigger", "").startswith(("cli", "worker")):
            if not hasattr(sys, "last_value"):  # Skip this warning if the script crashed.
                warn_of_losses((n, r) for n, ok, r in gates if not ok)
            warn_of_doubts((n, str(r)) for n, ok, r in gates if not ok)
        refused = [f"{n}:{(r or '')[:60]}" for n, ok, r in gates if not ok]
        fields = R.kv(
            ("mode", _REPORT.get("mode")),
            ("active", int(bool(_REPORT.get("active")))),
            ("levers", "+".join(_REPORT.get("levers_applied", [])) or "none"),
            ("gates_refused", ",".join(refused) or "none"),
            ("wall_s", round(time.time() - _T0, 1)),
        )
        return (
            R.exit_tally_line(TAG, [fields], os.getpid(), "atexit")
            if hasattr(R, "exit_tally_line")
            else f"{R.prefix(TAG)} EXIT pid={os.getpid()} source=atexit {fields}"
        )

    R.register_exit_tally(TAG, exit_line, verbose_only=True)


def gates_verdict() -> dict:
    """Run each optimization's end-of-run checks and collect the failures."""
    out = {"ok": True, "refused": []}
    for ins in _INSTALLED:
        for g in ins.gates:
            try:
                gg = g()
                if not getattr(gg, "ok", True):
                    out["ok"] = False
                    out["refused"].append((ins.lever, getattr(gg, "reason", None)))
            except Exception as e:  # noqa: BLE001
                out["ok"] = False
                out["refused"].append((ins.lever, f"gate_raised:{type(e).__name__}"))
    return out
