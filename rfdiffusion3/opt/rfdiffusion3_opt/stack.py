"""Check that a mode can run, then export its environment variables.

The kit's `rfd3.model.hoist` reads `RFD3_HOIST` when imported, so `activate()` must run before that
import. Upstream version pins are reported, not enforced.
"""

from __future__ import annotations

import contextlib
import ctypes
import functools
import os
import re
import site
import sys
from typing import Dict, List, Optional, Tuple

from opt_core.gates import dist_version, nvidia_smi_probe

from . import ActivationError, __version__
from .census import ALLOC_CONF_ENV
from . import det as _det, census, modes, registry
from . import report as _report
from ._autoload import ENV_NAMES, core_gate

PACKAGE_ENV = ENV_NAMES  # The package's own environment variables.
# Determinism variables, which activation reports but does not reject.
DET_RECIPE_NAMES = ("FOUNDRY_DET_SCATTER", "CUBLAS_WORKSPACE_CONFIG")
_STATE: Dict[str, object] = {"report": None, "hook": None}


pins = registry.pins
_check_pins_module = registry.check_pins_module


def lever_names() -> Tuple[str, ...]:
    """Return the environment variables that must be unset for an upstream run."""
    return tuple(pins()["stock_environment"]["must_be_absent"])


def upstream_switches() -> Tuple[str, ...]:
    return tuple(pins()["stock_environment"]["upstream_switches_unset"])


def pin_check(expect: str = "any") -> Tuple[List[str], dict]:
    """Check the foundry install against PINS.json and return (problems, details)."""
    cp = _check_pins_module()
    return cp.check(pins(), expect)


def foundry_version() -> Optional[str]:
    """Return the installed foundry version, or None."""
    return dist_version(pins()["upstream"]["foundry"]["distribution"])


@functools.cache
def warn_if_shared() -> None:
    if re.match(r" *0*\d\d?(\D|$)", os.environ.get("CUDA_MPS_ACTIVE_THREAD_PERCENTAGE", "")):
        _report.emit(
            f"{_report.PREFIX} WARNING: CUDA_MPS_ACTIVE_THREAD_PERCENTAGE is below 100, so on an H100 or H200 results "
            "can be wrong with no error. On those GPUs, request a whole GPU."
        )


def gpu_info() -> Optional[dict]:
    """Describe the first visible GPU without importing torch, or return None."""
    g = nvidia_smi_probe()
    if g.get("probe") != "nvidia-smi" or not g.get("name"):
        return None
    return {
        "name": g["name"],
        "compute_cap": g["cc"],
        "sm": (g["cc"] or "").replace(".", "") or None,
        "memory_mib": g["memory_mib"],
        "probe": g["probe"],
    }


def unusable(gpu: dict) -> Optional[str]:
    """Return why a CUDA 13 torch cannot use this GPU, or None."""
    if not (dist_version("cuda-toolkit") or "").startswith("13."):
        return None
    if str(gpu["compute_cap"]).startswith(("5.", "6.", "7.0")):
        return "the installed PyTorch doesn't support V100 or older GPUs."
    version = ctypes.c_int()
    with contextlib.suppress(OSError):
        ctypes.CDLL("libcuda.so.1").cuDriverGetVersion(ctypes.byref(version))
    if 0 < version.value < 13000:
        return "the NVIDIA driver is too old for the installed PyTorch, which needs version 580 or newer."
    return None


def interpreter_state(site: Optional[str] = None) -> dict:
    """Return the patch state of the kit's target files in this interpreter."""
    states = registry.classify(site)
    label, detail = registry.summarize(states)
    return {
        "label": label,
        "detail": detail,
        "states": states,
        "site": site or registry.site_dir(),
        "python": sys.executable,
    }


def environment_findings(res: modes.Resolution) -> Tuple[List[str], Dict[str, str]]:
    """Find environment variables that conflict with the mode.

    Return the error messages and any determinism variables that are set. A variable that is already
    set must match the mode's value exactly.
    """
    bad, det_env = [], {}
    env = os.environ
    for name in lever_names():
        if name in PACKAGE_ENV or name not in env:
            continue
        if name in DET_RECIPE_NAMES:
            det_env[name] = env[name]
            continue
        if name in res.env:
            if env[name] != res.env[name]:
                bad.append(
                    f"{name} is set to {env[name]!r}, but {res.mode} mode needs {name}={res.env[name]}. Unset it."
                )
            continue
        bad.append(f"{name} is set to {env[name]!r}, but {res.mode} mode doesn't support that variable. Unset it.")
    return bad, det_env


def kit_state_findings(res: modes.Resolution) -> List[str]:
    """Return errors for kit modules that were imported before activation."""
    out: List[str] = []
    mod = sys.modules.get(modes.KIT_HOIST_MODULE)
    if mod is not None:
        out.append(
            f"{modes.KIT_HOIST_MODULE} was imported before {res.mode} mode was enabled. Restart Python and call "
            "rfdiffusion3_opt.enable() before importing rfd3."
        )
    mod = sys.modules.get(modes.KIT_FZT_MODULE)
    if mod is not None:
        out.append(
            f"{modes.KIT_FZT_MODULE} was imported before {res.mode} mode was enabled. Restart Python and call "
            "rfdiffusion3_opt.enable() before importing rfd3."
        )
    return out


def activate(
    mode: str,
    *,
    strict: bool = False,
    trigger: Optional[str] = None,
    dry_run: bool = False,
    hook: bool = True,
    allow_partial: Optional[bool] = None,
    argv: Optional[List[str]] = None,
    det: Optional[int] = None,
) -> dict:
    prev = _STATE["report"]
    try:
        res = modes.resolve(mode)
    except ValueError as e:
        rep = {"active": False, "mode": modes.normalize(mode), "reason": str(e), "dry_run": dry_run}
        return _finish(rep, strict, dry_run)
    if prev is not None and not dry_run:
        if res.mode in (prev.get("mode"), prev.get("requested_mode")):
            return prev
        rep = {
            "active": False,
            "mode": res.mode,
            "reason": (
                f"{prev.get('mode')} mode was already {'enabled' if prev.get('active') else 'requested'} in this "
                "process. Restart Python to use another mode."
            ),
            "dry_run": False,
        }
        return _finish(rep, strict, dry_run)

    rep: Dict[str, object] = {
        "active": False,
        "mode": res.mode,
        "variant": res.variant,
        "env": dict(res.env),
        "env_line": modes.describe_env(res.env),
        "tier": res.tier,
        "kit_class": res.kit_class,
        "activation_point": res.activation_point,
        "dry_run": dry_run,
        "trigger": trigger,
        "package_version": __version__,
        "python": sys.executable,
        "levers_planned": sorted(res.env),
        "levers_applied": [],
        "levers_fallback": [],
        "levers_unavailable": [],
        "partial": False,
        "partial_reason": None,
        "allow_partial": False,
        "alloc_conf": os.environ.get(ALLOC_CONF_ENV) or "unset",
    }
    findings: List[str] = []
    try:
        det_level = _det.level(det) if det is not None else _det.level_from_env()
    except ValueError as e:
        det_level = 0
        findings.append(str(e))
    rep["det"] = {"level": det_level}
    core = core_gate()
    rep["core"] = dict(core["installed"], ok=True, pinned=core["pinned"])
    kv = registry.check_tree()
    rep["kit"] = {
        k: kv[k] for k in ("ok", "kit", "checked", "missing", "stray", "version", "modified", "git_check") if k in kv
    }
    rep["kit_version"] = kv.get("version")
    if not kv["ok"]:
        changes = kv.get("reason") or f"missing: {kv['missing']}, unexpected: {kv['stray']}, modified: {kv['modified']}"
        findings.append(
            f"the kit's files have changed ({changes}). Restore {kv['kit']} from a fresh copy of this repository."
        )
    st = interpreter_state()
    rep["interpreter"] = {
        "label": st["label"],
        "detail": st["detail"],
        "site": st["site"],
        "python": st["python"],
        "states": st["states"],
    }
    pin_notes, pin_detail = pin_check("any")
    rep["pins"] = {
        "ok": not pin_notes,
        "notes": pin_notes,
        "distribution": pin_detail.get("distribution"),
        "stack": pin_detail.get("stack"),
        "pinned_stack": pin_detail.get("pinned_stack"),
    }
    rep["foundry_version"] = (pin_detail.get("distribution") or {}).get("version") or foundry_version()
    for n in pin_notes:
        _report.emit(_report.pins_line(n))
    rep["gpu"] = gpu_info()
    warn_if_shared()
    if res.mode == "off":
        rep["reason"] = (
            "the mode is off, so no optimizations were enabled. To run the unpatched RFdiffusion3, use "
            "'run.sh design --mode off'."
        )
        rep["findings"] = findings
        rep["applied"] = "none"
        rep["env_present"] = sorted(
            n for n in list(lever_names()) + list(upstream_switches()) if n in os.environ and n not in PACKAGE_ENV
        )
        _STATE["report"] = rep if not dry_run else _STATE["report"]
        _report.emit(_report.activation_line(rep))
        return rep
    if st["label"] != "patched":
        findings.append(
            f"the kit's patches are missing or out of date in this Python environment (rfd3 state: {st['label']}). "
            "Activate the kit's environment, or run 'PYTHONSAFEPATH=1 python -m rfdiffusion3_opt.install rebind'. "
            "Don't patch the environment that you use for --mode off."
        )
    if rep["gpu"] is None:
        findings.append(f"no NVIDIA GPU found, and {res.mode} mode needs one. Check that nvidia-smi works.")
    rep["attn_pin"] = bool(getattr(modes.ROUTES.get(res.mode), "attn_pin", False))
    line_tokens = list(sys.argv[1:] if argv is None else argv) if (trigger is not None or argv is not None) else []
    env_bad, det_env = environment_findings(res)
    findings.extend(env_bad)
    rep["det_env"] = det_env
    findings.extend(kit_state_findings(res))
    unserved = line_refusal(line_tokens, res.mode)
    if not unserved and census.census_atom_attn_static():
        unserved = f"{census.DENSE_ENV} or {census.LOWMEM_ENV} forces sparse attention."
    if dry_run and rep["gpu"] and (why := unusable(rep["gpu"])):
        findings.append(why)
    rep["findings"] = findings
    if findings:
        rep["reason"] = findings[0] if len(findings) == 1 else f"{len(findings)} findings: " + " | ".join(findings)
        rep["applied"] = "no"
        return _finish(rep, strict, dry_run)
    if unserved and not dry_run:
        return _run_original(rep, unserved, line_tokens)
    if dry_run:
        rep["applied"] = "dry-run"
        _report.emit(_report.activation_line(rep))
        return rep
    os.environ.update(res.env)
    if det_level and not dry_run:
        rep["det"] = _det.apply(det_level)  # Apply determinism settings before upstream is imported.
    _report.register_exit_tally()
    _report.before_exit(report_graph)  # Upstream's CLI has no post-run hook, so report at exit.
    _report.before_exit(report_fzt)
    _report.before_exit(report_init_chunk)
    _report.before_exit(report_gather)
    _report.before_exit(warn_if_partial)
    if hook:
        line_tokens = list(sys.argv[1:] if argv is None else argv)
        try:
            route = modes.route_of(res.mode, line_tokens)
        except ValueError:  # `sys.argv` is from the script that called enable(), so use the mode's default code path.
            route = modes.route_of(res.mode, [])
        census.observe(route.name, res.mode, line_tokens)
        _report.before_exit(census.finish_at_exit)
    rep["active"] = True
    rep["applied"] = "at-import"
    rep["levers_applied"] = sorted(res.env)
    rep["allow_partial"] = _report.allow_partial_env() if allow_partial is None else bool(allow_partial)
    _STATE["report"] = rep
    _STATE["hook"] = AppliedHook.install() if hook else None
    _report.emit(_report.activation_line(rep))
    return rep


def _run_original(rep: dict, why: str, tokens: List[str]) -> dict:
    """Run without optimizations when the mode rejects these arguments.

    Unlike mode `off`, this keeps the checks that protect earlier results.
    """
    why = why.removesuffix(f" {modes.STOCK_PATH}")
    for name in rep["env"]:
        os.environ.pop(name, None)
    rep.update(
        mode="off",
        requested_mode=rep["mode"],
        reason=why,
        applied="none",
        env={},
        env_line="none",
        levers_planned=[],
        attn_pin=False,
        tier=None,
        kit_class=None,
    )
    if rep["det"]["level"]:
        rep["det"] = _det.apply(rep["det"]["level"])
    census.observe(modes.route_of("off", tokens).name, "off", tokens)
    census.protect_results()
    _STATE["report"] = rep
    _report.emit(
        f"{_report.PREFIX} WARNING: {why} Running RFdiffusion3 without the kit's optimizations, which is slower, "
        "needs more GPU memory, and can be less reliable on very large inputs or batches."
    )
    return rep


def _finish(rep: dict, strict: bool, dry_run: bool) -> dict:
    if not dry_run:
        _STATE["report"] = rep
    _report.emit(_report.activation_line(rep))
    if strict and not rep.get("active") and rep.get("mode") != "off":
        raise ActivationError(rep.get("reason", "not active"))
    return rep


def status() -> dict:
    rep = _STATE["report"]
    if rep is None:
        return {"active": False, "reason": "enable() has not run in this process"}
    return rep


def _mark_partial(rep: dict, reason: str, levers: Optional[List[str]] = None) -> None:
    """Mark the given optimizations as not applied and the report as partial."""
    levers = list(rep["levers_applied"]) if levers is None else [n for n in levers if n in rep["levers_applied"]]
    if not levers:
        return
    rep["levers_fallback"] = list(rep.get("levers_fallback") or []) + levers
    rep["levers_unavailable"] = list(rep.get("levers_unavailable") or []) + levers
    rep["levers_applied"] = [n for n in rep["levers_applied"] if n not in levers]
    rep["partial"] = True
    rep["partial_reason"] = reason if not rep.get("partial_reason") else f"{rep['partial_reason']}; {reason}"


def report_applied(module=None) -> str:
    """Print the APPLIED line, marking the activation partial if RFD3_HOIST did not take effect."""
    module = module or sys.modules.get(modes.KIT_HOIST_MODULE)
    rep = _STATE["report"]
    if module is None:
        line = f"{_report.PREFIX} APPLIED none: {modes.KIT_HOIST_MODULE} is not imported"
        if rep is not None and rep.get("active") and rep.get("levers_applied"):
            rep["applied"] = "none"
            _mark_partial(rep, f"{modes.KIT_HOIST_MODULE} was never imported", [modes.KIT_SWITCH])
    else:
        line = _report.applied_line(module)
        _report.note_module(module)
        reopened = _report.reopen_warnings()
        if rep is not None:
            rep["warnings_reopened"] = reopened
            try:
                rep["applied_describe"] = module.describe()
                got = bool(getattr(module, "HOIST", False))
                agreed = got == (rep.get("env", {}).get(modes.KIT_SWITCH) == "1")
                rep["applied"] = "read-at-import" if agreed else "MISMATCH"
                if not agreed and rep.get("levers_applied"):
                    _mark_partial(
                        rep,
                        f"{modes.KIT_SWITCH} was turned {'on' if got else 'off'} after "
                        f"{rep.get('mode')} mode was enabled",
                        [modes.KIT_SWITCH],
                    )
            except Exception as e:  # noqa: BLE001
                rep["applied_describe"] = repr(e)
    _report.emit_status(line)
    return line


def _planned(switch: str) -> Optional[dict]:
    """Return the report if the active mode sets `switch`."""
    rep = _STATE["report"]
    if rep is None or not rep.get("active") or switch not in (rep.get("env") or {}):
        return None
    return rep


def warn_if_partial() -> None:
    """Warn at exit if the model ran without some of the mode's optimizations.

    The design command reports this itself.
    """
    rep, observer = status(), census.observer()
    if rep.get("partial") and rep.get("trigger") != "design" and observer and observer.preflight:
        _report.emit(_report.partial_line(rep["partial_reason"]))


def report_graph() -> Optional[str]:
    """Report CUDA graph sampler statistics, marking the activation partial if the sampler was not fully used."""
    rep = _planned(modes.KIT_GRAPH_SWITCH)
    if rep is None:
        return None
    if rep.get("graph_line"):
        return rep["graph_line"]
    stats = _report.graph_stats()
    rep["graph_stats"] = stats
    if stats is None:
        line = f"{_report.PREFIX} APPLIED none: {modes.KIT_GRAPH_MODULE} is not imported"
        _mark_partial(rep, f"{modes.KIT_GRAPH_MODULE} was never imported", [modes.KIT_GRAPH_SWITCH])
    else:
        _report.note_module(sys.modules.get(modes.KIT_GRAPH_MODULE), "graph")
        line = f"{_report.PREFIX} APPLIED {modes.KIT_GRAPH_MODULE} " + " ".join(f"{k}={v}" for k, v in stats.items())
        if not stats.get("installs"):
            _mark_partial(rep, f"{modes.KIT_GRAPH_MODULE} was not used by any sampler", [modes.KIT_GRAPH_SWITCH])
        elif int(stats.get("fallbacks") or 0) > 0:
            _mark_partial(
                rep, f"a CUDA graph couldn't be recorded for {stats['fallbacks']} batch(es)", [modes.KIT_GRAPH_SWITCH]
            )
        elif int(stats.get("declined") or 0) > 0:
            _mark_partial(
                rep,
                f"{stats['declined']} batch(es) ran without a CUDA graph: {stats.get('declined_by')}",
                [modes.KIT_GRAPH_SWITCH],
            )
    rep["graph_line"] = line
    _report.emit_status(line)
    lever = _report.graph_lever_line(stats)
    rep["graph_lever_line"] = lever
    _report.emit_status(lever)
    return line


def report_fzt() -> Optional[str]:
    """Report fused transition statistics."""
    rep = _planned(modes.KIT_FZT_SWITCH)
    if rep is None:
        return None
    if rep.get("fzt_line"):
        return rep["fzt_line"]
    stats = _report.fzt_stats()
    rep["fzt_stats"] = stats
    fallback = None
    if stats is None:
        line = f"{_report.PREFIX} APPLIED none: {modes.KIT_FZT_MODULE} is not imported"
        _mark_partial(rep, f"{modes.KIT_FZT_MODULE} was never imported", [modes.KIT_FZT_SWITCH])
    else:
        _report.note_module(sys.modules.get(modes.KIT_FZT_MODULE), "fzt")
        line = f"{_report.PREFIX} APPLIED {modes.KIT_FZT_MODULE} " + " ".join(
            f"{k}={v}" for k, v in stats.items() if not isinstance(v, dict)
        )
        if not stats.get("installs"):
            _mark_partial(
                rep,
                f"{modes.KIT_FZT_MODULE} was imported with {modes.KIT_FZT_SWITCH} turned off",
                [modes.KIT_FZT_SWITCH],
            )
        unserved = stats.get("cells_unserved") or {}
        if unserved:
            calls = sum(int(n) for k, n in (stats.get("cells_stock") or {}).items() if str(k).startswith("no-cell:"))
            fallback = _report.fzt_fallback_line(unserved, calls)
            _mark_partial(
                rep,
                f"no transition kernel is available for {','.join(sorted(unserved))} with this GPU and Triton version "
                f"({'; '.join(sorted(set(unserved.values())))}), so {calls} call(s) used the original code",
                [modes.KIT_FZT_SWITCH],
            )
    rep["fzt_line"] = line
    _report.emit_status(line)
    if fallback is not None:
        rep["fzt_fallback_line"] = fallback
        _report.emit_status(fallback)
    return line


def report_init_chunk() -> Optional[str]:
    """Report chunked initializer embedding statistics."""
    rep = _planned(modes.KIT_INIT_CHUNK_SWITCH)
    if rep is None:
        return None
    if rep.get("init_chunk_line"):
        return rep["init_chunk_line"]
    stats = _report.init_chunk_stats()
    rep["init_chunk_stats"] = stats
    if stats is None:
        line = f"{_report.PREFIX} APPLIED none: {modes.KIT_INIT_CHUNK_MODULE} is not imported"
        _mark_partial(rep, f"{modes.KIT_INIT_CHUNK_MODULE} was never imported", [modes.KIT_INIT_CHUNK_SWITCH])
    else:
        _report.note_module(sys.modules.get(modes.KIT_INIT_CHUNK_MODULE), "init_chunk")
        line = f"{_report.PREFIX} APPLIED {modes.KIT_INIT_CHUNK_MODULE} " + " ".join(
            f"{k}={v}" for k, v in stats.items() if not isinstance(v, dict)
        )
        if not stats.get(modes.KIT_INIT_CHUNK_SWITCH):
            _mark_partial(
                rep,
                f"{modes.KIT_INIT_CHUNK_MODULE} was imported with {modes.KIT_INIT_CHUNK_SWITCH} turned off",
                [modes.KIT_INIT_CHUNK_SWITCH],
            )
    rep["init_chunk_line"] = line
    _report.emit_status(line)
    return line


def report_gather() -> Optional[str]:
    """Report gather attention statistics."""
    rep = _planned(modes.KIT_GATHER_SWITCH)
    if rep is None:
        return None
    if rep.get("gather_line"):
        return rep["gather_line"]
    from . import gather as _g

    stats = _g.describe()
    rep["gather_stats"] = stats
    flat = {k: v for k, v in stats.items() if not isinstance(v, dict) and k not in ("active",)}
    by = ",".join(f"{k}:{v}" for k, v in sorted((stats.get("stock_by") or {}).items())) or "none"
    cells = ",".join(f"{k}:{v}" for k, v in sorted((stats.get("cells_served") or {}).items())) or "none"
    line = (
        f"{_report.PREFIX} APPLIED rfdiffusion3_opt.gather "
        + " ".join(f"{k}={v}" for k, v in flat.items())
        + f" stock_by={by} cells_served={cells}"
    )
    if not stats.get(modes.KIT_GATHER_SWITCH):
        line = f"{_report.PREFIX} APPLIED none: rfdiffusion3_opt.gather was never set up"
        _mark_partial(rep, f"no model was loaded with {modes.KIT_GATHER_SWITCH} turned on", [modes.KIT_GATHER_SWITCH])
    elif stats.get("unavailable"):
        _mark_partial(
            rep, f"the custom attention kernel couldn't be loaded: {stats['unavailable']}", [modes.KIT_GATHER_SWITCH]
        )
    rep["gather_line"] = line
    _report.emit_status(line)
    return line


def partial_levers(rep: Optional[dict] = None) -> Tuple[List[str], Optional[str]]:
    """Return (optimizations, reason) for a partial activation, or ([], None)."""
    rep = status() if rep is None else rep
    if not rep.get("partial"):
        return [], None
    return list(rep.get("levers_fallback") or []), rep.get("partial_reason")


class AppliedHook:
    """Import hook that checks RFD3_HOIST took effect when `rfd3.model.hoist` loads."""

    def __init__(self):
        self.applied = None
        self.partial = None

    @classmethod
    def install(cls) -> "AppliedHook":
        for f in sys.meta_path:
            if isinstance(f, cls):
                return f
        hook = cls()
        sys.meta_path.insert(0, hook)
        return hook

    def remove(self) -> None:
        try:
            sys.meta_path.remove(self)
        except ValueError:
            pass

    def find_spec(self, fullname, path=None, target=None):
        if fullname != modes.KIT_HOIST_MODULE or self.applied is not None:
            return None
        spec = None
        for finder in sys.meta_path:
            if finder is self:
                continue
            try:
                spec = finder.find_spec(fullname, path, target)
            except Exception:  # noqa: BLE001
                spec = None
            if spec is not None:
                break
        if spec is None or spec.loader is None:
            return None
        orig = spec.loader.exec_module

        def exec_module(module, _orig=orig):
            _orig(module)
            self._report(module)

        spec.loader.exec_module = exec_module
        return spec

    def _report(self, module) -> None:
        self.applied = True
        self.remove()
        report_applied(module)
        levers, reason = partial_levers()
        if not levers:
            self.partial = {}
            return
        allowed = bool(status().get("allow_partial"))
        self.partial = {"levers": levers, "reason": reason, "allowed": allowed}
        _report.emit(_report.partial_line(reason))


def applied_hook() -> Optional[AppliedHook]:
    return _STATE["hook"]


def line_refusal(tokens: List[str], mode: str) -> Optional[str]:
    """Return why `mode` cannot run with these command-line arguments, or None."""
    if mode == "off":
        return None
    return modes.route_refusal(tokens, mode) or modes.line_unserved(tokens, mode)


def stock_python() -> str:
    """Return the interpreter for upstream runs: RFDIFFUSION3_STOCK_PYTHON, else this one.

    Its copy of rfd3 must be unpatched.
    """
    return os.environ.get("RFDIFFUSION3_STOCK_PYTHON") or sys.executable


def stock_python_env(environ: Optional[Dict[str, str]] = None) -> Dict[str, str]:
    """Return strip_env() without Python's own variables, such as PYTHONPATH, that could bring in other code."""
    kept = "PYTHONHASHSEED", "PYTHONSAFEPATH", "PYTHONNOUSERSITE", "PYTHONUSERBASE", "PYTHON_"
    env = {k: v for k, v in strip_env(environ).items() if not k.startswith("PYTHON") or k.startswith(kept)}
    if os.path.exists(os.path.join(site.getusersitepackages(), "rfd3", "model", "hoist.py")):
        env["PYTHONNOUSERSITE"] = "1"  # A patched copy there would hide the original.
    return env


def strip_env(environ: Optional[Dict[str, str]] = None) -> Dict[str, str]:
    """Return the environment without the kit's variables, for upstream runs."""
    environ = os.environ if environ is None else environ
    drop = set(PACKAGE_ENV) | set(lever_names())
    return {k: v for k, v in environ.items() if k not in drop}
