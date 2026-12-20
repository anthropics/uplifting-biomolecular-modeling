"""Activate an optimization mode in this process and report what was applied.

Modes other than `off` load optimized modules through an import hook. Call enable() before importing
caliby, chroma or protpardelle.
"""

from __future__ import annotations

import functools
import os
from pathlib import Path
from typing import Optional

from . import ActivationError, __version__, modes, overlay, registry, report as _report, stack, tree

NO_GPU = "PyTorch can't use a CUDA GPU, so the model runs on the CPU"
NEED_GPU = ("CALIBY_FAST_SAMPLER", "CALIBY_X_MULTISEQ")
_REPORT: Optional[dict] = None
INERT_VALUES = ("0", "")  # Flag values that leave an optimization disabled.


def status() -> dict:
    return (
        dict(_REPORT)
        if _REPORT is not None
        else {"active": False, "reason": "caliby_opt.enable() has not run in this process"}
    )


def _effective_variant(variant: Optional[str]) -> Optional[str]:
    env_v = (os.environ.get(stack.ENV_VARIANT) or "").strip().lower() or None
    v = (variant or "").strip().lower() or None
    if v and env_v and v != env_v:
        raise ValueError(
            f'Variant {v!r} conflicts with {stack.ENV_VARIANT}={env_v} in your environment. Set only one of them.'
        )
    return v or env_v or modes.DEFAULT_VARIANT


def levers_applied(switches: dict) -> list:
    """Return the mode's flags that enable an optimization, in order."""
    return [k for k, v in (switches or {}).items() if v not in INERT_VALUES]


def target_gpu_note(target: Optional[str], gpu: Optional[dict]) -> Optional[str]:
    """Describe a mismatch between MODEL_OPT_TARGET_GPU and this GPU, or return None."""
    g = gpu or {}
    if not target or not g.get("name"):
        return None
    if target.lower() in g["name"].lower():
        return None
    return (
        f"MODEL_OPT_TARGET_GPU is {target}, but this GPU is {g['name']} (compute capability {g.get('sm')}, "
        f"{g.get('memory_gb')} GB). This does not stop the run."
    )


def environment_notes(rep: dict, pins: Optional[dict] = None) -> list:
    """Return environment warnings that are reported but do not block activation."""
    notes = []
    if "CALIBY_X_LCP" in (rep.get("levers_applied") or []) and not rep.get("compiler"):
        notes.append("no C compiler on PATH: runs will be slower unless the GPU kernel is already in Triton's cache")
    want = (pins or {}).get("pinned_stack") or {}
    torch_v = (rep.get("gpu") or {}).get("torch")
    if torch_v and want.get("torch") and torch_v != want["torch"]:
        notes.append(f"torch is {torch_v} but caliby_opt was tested with {want['torch']}")
    triton_v = stack.dist_version("triton")
    if torch_v and want.get("triton") and triton_v != want["triton"]:
        notes.append(f"triton is {triton_v or 'not installed'} but caliby_opt was tested with {want['triton']}")
    return notes


def _base(mode: str, variant: Optional[str], trigger: Optional[str] = None) -> dict:
    up = stack.upstream_versions()
    return {
        "active": False,
        "mode": mode,
        "variant": variant,
        "tier": None,
        "row_label": None,
        "row_source": None,
        "switches": {},
        "row_alternatives": [],
        "levers_applied": [],
        "levers_fallback": [],
        "levers_unavailable": [],
        "partial": False,
        "lever_gates": {},
        "tree_state": None,
        "site_packages_state": None,
        "tree_digest": None,
        "overlay": {},
        "opt_core": None,
        "gpu": {"name": None, "sm": None},
        "stack_key": None,
        "compiler": None,
        "package_version": __version__,
        "trigger": trigger,
        "upstream": up,
        "caliby_version": (up.get("caliby") or {}).get("version"),
        "target_gpu": os.environ.get(stack.ENV_TARGET_GPU) or None,
        "target_gpu_note": None,
        "notes": [],
        "reason": None,
    }


def _mode_that_runs(mode: str, variant: str) -> str:
    """Return `mode`, or warn and return "off" if the variant has no optimizations for it."""
    if why := modes.RUNS_AS_OFF.get((mode, variant)):
        from opt_core import lost

        lost.as_off(_report.PREFIX, mode, why, loses_fixes=False)
        return "off"
    return mode


def resolve_report(
    mode: str,
    variant: Optional[str] = None,
    clean_workers: Optional[int] = None,
    *,
    dry_run: bool = False,
    trigger: Optional[str] = None,
    need_gpu: bool = True,
    env: Optional[dict] = None,
    ckpt: Optional[str] = None,
) -> dict:
    """Build the activation report for (mode, variant).

    Sets `reason` and `would_refuse` instead of raising when activation would fail.
    """
    variant = _effective_variant(variant)
    env = os.environ if env is None else env
    if _mode_that_runs(mode, variant) != mode:
        mode, env = "off", stack.strip_env(env)[0]
    rep = _base(mode, variant, trigger)
    rep["would_refuse"] = False

    def refuse(why: str) -> dict:
        rep["reason"], rep["would_refuse"] = why, True
        return rep

    why = modes.mode_refusal(mode, variant)
    if why:
        return refuse(why)
    rep["tier"] = modes.TIER_OF.get(mode)
    core = stack.core_gate()
    rep["opt_core"] = dict(core["installed"], ok=True, pinned=core["pinned"])
    try:
        for k in (stack.KIT_FAST_INFERENCE, stack.KIT_ADDON):
            stack.kit_dir(k)
    except FileNotFoundError as e:
        return refuse(str(e))
    if not os.path.isfile(stack.pins_path()):
        return refuse(f'File not found: {stack.pins_path()}. Restore it, or download caliby_opt again.')
    p = stack.pins()
    try:
        res = modes.resolve(mode, variant, clean_workers)
    except ValueError as e:
        return refuse(str(e))
    rep["row_label"] = res.label
    rep["row_source"] = res.source
    rep["switches"] = dict(res.env)
    rep["clean_workers"] = res.clean_workers
    rep["row_alternatives"] = [f"{k}: {modes.ALTERNATIVES[k]}" for k in res.alternatives]
    rep["lever_classes"] = registry.classes(res.env.keys())
    rep["levers_applied"] = levers_applied(_report.in_use(rep))
    bad, detail = stack.check_pins_detail()
    rep["pins"] = detail
    if bad:
        return refuse('A required package is missing or has the wrong version. ' + " ".join(bad))
    if detail.get("protpardelle", {}).get("source") == "not installed":
        return refuse("protpardelle is required but is not installed. See STOCK.md for how to install it.")
    rep["ckpt"] = ckpt or p["weights"]["weight_set"]
    why, wdetail = stack.weights_gate(variant, p, env, ckpt=rep["ckpt"])
    rep["weights"] = wdetail
    if why:
        return refuse(why)
    # Upstream files must match their pins in every mode.
    files = stack.installed_files()
    state = stack.tree_state(files)
    rep["site_packages_state"] = state
    rep["tree_files"] = {n: f["state"] for n, f in files.items()}
    if state != "stock":
        changed = ["/".join(stack.TOUCHED[n]) for n, f in files.items() if f["state"] != "upstream"]
        return refuse(
            "These installed files are missing or differ from the required version: "
            f"{', '.join(changed)}. {tree.REINSTALL}"
        )
    rep["tree_state"] = "exact" if modes.is_kit_mode(mode) else "stock"
    # An import hook cannot replace an already loaded module.
    loaded = stack.lever_modules_loaded()
    rep["lever_modules_loaded"] = loaded
    if loaded and not dry_run:
        return refuse(
            f'{loaded[0]} is already imported, so it is too late to set the mode. Call caliby_opt.enable() before '
            f'importing caliby, chroma or protpardelle. If you use {stack.ENV_MODE} instead, import caliby first.'
        )
    ov = overlay.plan(files, mode)
    rep["overlay"] = {
        m: {"file": e["file"], "path": os.path.relpath(e["path"], stack.tree_home()), "sha256": e["sha256"]}
        for m, e in ov.items()
    }
    bad_files = overlay.missing(ov)
    if bad_files:
        return refuse(
            f"This copy of caliby_opt is incomplete ({'; '.join(bad_files)}). Restore the missing "
            "files, or download it again."
        )
    rep["compiler"] = stack.compiler()
    if need_gpu or not dry_run:
        gpu = stack.gpu_info()
        rep["gpu"] = gpu
        rep["stack_key"] = stack.stack_key(gpu)
        rep["target_gpu_note"] = target_gpu_note(rep["target_gpu"], gpu)
    if modes.is_kit_mode(mode):
        if not rep["gpu"].get("torch") and (need_gpu or not dry_run):
            return refuse(rep["gpu"]["reason"])
        if rep["gpu"].get("available") is False:
            from opt_core import lost

            lost.go_on(_report.PREFIX, mode, dict.fromkeys(NEED_GPU, NO_GPU))
        rep["notes"] = environment_notes(rep, p)
        conflicts = {k: env[k] for k, v in res.env.items() if k in env and env[k] != v}
        if conflicts:
            return refuse(
                f"These environment variables conflict with {mode} mode: {', '.join(conflicts)}. "
                "Unset them and try again."
            )
        extra = {k: v for k, v in stack.kit_switches_in(env).items() if k not in res.env}
        rep["switches_extra_in_env"] = extra
        if extra:
            return refuse(
                f"These environment variables cannot be used in {mode} mode with the {variant} variant: "
                f"{', '.join(extra)}. Unset them and try again."
            )
    else:
        proof = stack.stock_env_proof(env)
        rep["stock_env_proof"] = proof
        if not proof["clean"]:
            return refuse(
                f"These environment variables cannot be used in off mode: {', '.join(proof['present'])}. "
                "Unset them and try again."
            )
    return rep


@functools.cache
def _pinned_files() -> dict:
    return stack.pins()["weights"]["files"]  # Read once, since a script may later change directory.


@functools.cache
def warn_if_changed(path: Path) -> None:
    """Warn if `path` is where a pinned weights file belongs, but has another checksum."""
    pin = _pinned_files().get(os.path.relpath(path, os.environ.get("MODEL_PARAMS_DIR") or "."))
    if pin and stack.sha256_file(path) != pin["sha256"]:
        _report.say(
            f"{_report.PREFIX} WARNING: The checksum of {path} does not match the expected value. Using it anyway."
        )


def enable(
    mode: str,
    variant: Optional[str] = None,
    *,
    clean_workers: Optional[int] = None,
    strict: bool = False,
    trigger: Optional[str] = None,
    ckpt: Optional[str] = None,
) -> dict:
    """Activate `mode` for `variant` in this process and return the report.

    Raises ActivationError if activation fails.
    """
    global _REPORT
    mode = (mode or "").strip().lower()
    variant = _effective_variant(variant)
    asked, mode = mode, _mode_that_runs(mode, variant)
    if _REPORT is not None and not _REPORT.get("would_refuse"):
        if _REPORT.get("mode") == mode and _REPORT.get("variant") == variant:
            return dict(_REPORT)
        why = (
            f"This process is already using mode={_REPORT.get('mode')} variant={_REPORT.get('variant')}. Restart "
            f"Python to use mode={mode} variant={variant}."
        )
        _report.say(f"{_report.PREFIX} NOT ACTIVE: {why}")
        raise ActivationError(why)
    rep = resolve_report(asked, variant, clean_workers, dry_run=False, trigger=trigger, ckpt=ckpt)

    def refused(why: str):
        rep["reason"], rep["would_refuse"], rep["active"] = why, True, False
        _report.say(_report.activation_line(rep))
        return ActivationError(why)

    if rep.get("would_refuse"):
        rep["active"] = False
        _REPORT = rep
        _report.say(_report.activation_line(rep))
        raise ActivationError(rep["reason"])
    rep["tree_digest"], _ = tree.digest()
    want = stack.pins()["tree_digest_upstream"]["sha256"]
    if rep["tree_digest"] != want:
        _REPORT = rep
        raise refused(
            "The installed caliby or protpardelle package differs from the required version (checksum "
            f"{rep['tree_digest'][:16]}, expected {want[:16]}). {tree.REINSTALL}"
        )
    for file in rep["weights"].get("files", {}).values():
        warn_if_changed(Path(file["path"]))
    if asked != "off":
        from . import upstream

        # Call `upstream.install` before `overlay.install` so that the overlay's import hook stays first.
        upstream.install(lambda words: _report.say(f"{_report.PREFIX} {words}"), fix=mode == "fast")
    if mode == "off":
        rep["active"] = False
    else:
        try:  # Load the optimized modules through an import hook.
            overlay.install(overlay.plan(mode=mode))
        except overlay.OverlayError as e:
            _REPORT = rep
            raise refused(str(e))
        for k, v in rep["switches"].items():
            os.environ[k] = v
        from .bg_writers import fork_in_turn

        fork_in_turn()
        rep["active"] = True
    _REPORT = rep
    _report.register_exit_tally(mode, rep.get("tree_state"))
    _report.say(_report.activation_line(rep))
    if rep["active"] and not rep["gpu"]["available"]:
        _report.lose(NO_GPU, *NEED_GPU)
    return dict(rep)


def check(
    mode: str,
    variant: Optional[str] = None,
    clean_workers: Optional[int] = None,
    need_gpu: bool = True,
    *,
    env: Optional[dict] = None,
    ckpt: Optional[str] = None,
) -> dict:
    """Resolve and check a mode without activating anything.

    `need_gpu=False` skips importing torch.
    """
    rep = resolve_report(mode, variant, clean_workers, dry_run=True, need_gpu=need_gpu, env=env, ckpt=ckpt)
    if modes.is_kit_mode(mode) and not rep.get("would_refuse") and stack.lever_modules_loaded():
        rep["note"] = 'caliby, chroma or protpardelle is already imported, so enable() would fail in this process.'
    return rep


def completion(rep: Optional[dict] = None) -> dict:
    """Collect the fallbacks and module state recorded during the run."""
    t = _report.tally()
    rep = rep if rep is not None else (_REPORT or {})
    applied = levers_applied(rep.get("switches") or {})
    reasons = {k: why for k, why in t["lost"].items() if k in applied}
    fallback = [k for k in applied if k in reasons]
    mode = rep.get("mode") or "off"
    want = "exact" if modes.is_kit_mode(mode) else "stock"
    state = overlay.exit_state(mode)
    got = overlay.loaded()
    wrong = sorted(n for n, e in got.items() if not e["ok"])
    if not modes.is_kit_mode(mode):
        wrong += overlay.foreign_lever_modules(exclude=set(got))
    return {
        "levers_fallback": fallback,
        "fallback_reasons": reasons,
        "partial": bool(fallback),
        "lever_gates": dict(t.get("gates") or {}),
        "exit_tally": t,
        "modules_state": state,
        "modules_expected": want,
        "modules_wrong": wrong,
    }


def modules_wrong(done: dict) -> bool:
    """Return True if the loaded modules are not the ones this mode expects."""
    state = done.get("modules_state")
    return state is not None and state != done.get("modules_expected")


def modules_exit(rc: int, done: dict, not_active_code: int) -> int:
    """Return `not_active_code` if the wrong modules were loaded, else `rc`."""
    if not modules_wrong(done):
        return rc
    _report.say(_report.modules_not_active_line(done, not_active_code) + f" (writer rc={rc})")
    return not_active_code
