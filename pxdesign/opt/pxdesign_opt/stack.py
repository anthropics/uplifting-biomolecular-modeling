"""Activate an optimization mode and apply it to PXDesign.

Optimizations are installed when `InferenceRunner.load_checkpoint` returns.
"""

import atexit
import functools
import logging
import importlib
import importlib.util
import os
import sys
from typing import Optional

from opt_core import gates as _gates
from opt_core import home as _home
from opt_core import instances as _instances
from opt_core import report as _core_report

from . import TAG, core_gate, guard, host
from . import precision as _precision
from . import report as _report
from .modes import kit_switch_defaults, resolve, check_mode
from .registry import KIT_RELPATH, KIT_VERSION_LINE, LEVERS, LEVER_FILE, LEVER_MODULE, list_kit_files

ENV_HOME = "PXDESIGN_OPT_HOME"  # Path to the pxdesign/ directory.
ENV_TARGET_GPU = "MODEL_OPT_TARGET_GPU"  # GPU that the deployment config targets.
MODEL_MODULE, MODEL_CLASS = "pxdesign.model.pxdesign", "ProtenixDesign"
RUNNER_MODULE, RUNNER_CLASS, RUNNER_METHOD = "pxdesign.runner.inference", "InferenceRunner", "load_checkpoint"
NORM_MODULE = "protenix.openfold_local.model.primitives"
UPSTREAM = ("pxdesign", "protenix", "pxdbench")
SPARE = {"featdiet", "padmask", "tf32", "sdedup"}  # A run can go on without these optimizations.
MEASURED_CC = ("8.0", "9.0")  # Targeted compute capabilities. Others run with a warning.
_REPORT: Optional[dict] = None
_HOOK = {"armed": False, "wrapped": False, "own": False, "finder": None, "applications": []}
_VERDICT = {"registered": False}
HOOK_NEVER_RAN = "InferenceRunner.load_checkpoint failed or was never called: the optimizations were not applied"


class ActivationError(RuntimeError):
    pass


def tree_home() -> str:
    return _home.tree_home(__file__, env_home=ENV_HOME, levels=2)


def opt_dir() -> str:
    return os.path.join(tree_home(), "opt")


def kit_home() -> str:
    return os.path.join(tree_home(), KIT_RELPATH)


def kit_dirs() -> list:
    return [os.path.join(opt_dir(), "forward")]


def pins_path() -> str:
    return os.path.join(tree_home(), "stock", "PINS.json")


def read_pins() -> dict:
    return _gates.load_pins(pins_path())


def check_pins_module():
    p = os.path.join(tree_home(), "stock", "check_pins.py")
    spec = importlib.util.spec_from_file_location("pxdesign_stock_check_pins", p)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def package_version() -> str:
    from . import __version__

    return __version__


def upstream_versions() -> dict:
    return {name: _gates.dist_version(name) for name in UPSTREAM}


def core_pin_facts() -> dict:
    """Return the installed and pinned opt_core versions for the report."""
    facts = core_gate()
    return dict(facts["installed"], ok=True, pinned=facts["pinned"])


def kit_status(kh: Optional[str] = None) -> dict:
    """Report whether the optimization kit is present on disk."""
    kh = kh or kit_home()
    lever = os.path.join(kh, LEVER_FILE)
    st = {"kit_home": kh, "present": os.path.isfile(lever), "carry": None}
    if not st["present"]:
        return st
    counts = {"hoist": len(list_kit_files(kh))}
    empty = sorted(name for name, n in counts.items() if n == 0)
    st["carry"] = {
        "ok": not empty,
        "reason": None if not empty else f"empty or missing directory: {', '.join(empty)}",
        "counts": counts,
    }
    return st


def pins_report(pins: Optional[dict] = None) -> dict:
    """Check that the installed upstream packages match the pinned versions."""
    pins = pins or read_pins()
    try:
        cp = check_pins_module()
        bad, detail = cp.check(pins["upstream"], tree=tree_home())
        stack = cp.stack_report(pins)
    except Exception as e:  # noqa: BLE001
        return {"pinned": False, "bad": [f"check_pins failed: {e!r}"], "detail": {}, "stack": None}
    return {"pinned": not bad, "bad": bad, "detail": detail, "stack": stack}


def gpu_probe() -> dict:
    """Describe the GPU and torch/CUDA versions. `name` is None without a GPU or torch."""
    g = {
        "name": None,
        "cc": None,
        "sm": None,
        "memory_mib": None,
        "mem_gib": None,
        "torch": None,
        "cuda": None,
        "count": 0,
        "probe": "torch",
    }
    try:
        import torch
    except Exception as e:  # noqa: BLE001
        g["probe"] = f"no torch: {type(e).__name__}"
        return g
    g["torch"] = torch.__version__
    g["cuda"] = getattr(torch.version, "cuda", None)
    try:
        g.update(_gates.torch_gpu_probe())
        if g["name"] is not None:
            g["count"] = torch.cuda.device_count()
            g["mem_gib"] = round(g["memory_mib"] / 1024, 1) if g.get("memory_mib") is not None else None
    except Exception as e:  # noqa: BLE001
        g["probe"] = f"cuda probe failed: {type(e).__name__}: {e}"
    return g


def _stack_gates(base: dict) -> Optional[str]:
    """Return why activation must fail on this machine, or None."""
    ks = base["kit"]
    if not ks["present"]:
        return (
            f"optimization files not found: {os.path.join(ks['kit_home'], LEVER_FILE)} (set {ENV_HOME} or MODEL_OPT "
            "to the pxdesign/ directory)"
        )
    if ks["carry"] is not None and not ks["carry"]["ok"]:
        return f"kit files not found ({ks['carry']['reason']})"
    if {"check-input", "parse-target", "prepare-msa"} & {*sys.argv[1:2]}:  # Commands that need no GPU skip this check.
        return None
    g = base["gpu"]
    if g["name"] is None:
        return "no visible GPU" + ("" if g["probe"] == "torch" else f" ({g['probe']})")
    return None


def _only_model_code_differs(package: dict) -> bool:
    """Return whether a package matches its pins outside model/.

    The kit's input checks depend on everything outside model/ being unmodified.
    """
    content = package.get("content") or {}
    if package.get("pinned") or "differ" not in content:
        return bool(package.get("pinned"))
    if any(len(content[kind]) < content["n_" + kind] for kind in ("differ", "extra", "missing")):
        return False
    # Missing csrc/ files are ignored because pip installs leave that directory out.
    files = [*content["differ"], *content["extra"], *(f for f in content["missing"] if "/csrc/" not in f)]
    # Edits under model/layer_norm/ are rejected because they might never be executed.
    return all(f.startswith("model/") and not f.startswith("model/layer_norm/") for f in files)


def _stock_gate(base: dict) -> Optional[str]:
    """Return why the installed upstream packages block activation, or None."""
    pr = pins_report()
    base["stock_pins"] = {"pinned": pr["pinned"], "bad": list(pr["bad"])}
    if pr["pinned"]:
        return None
    if all(
        _only_model_code_differs(pr["detail"].get(name, {})) for name in ("pxdesign", "protenix")
    ) and importlib.util.find_spec("pxdbench"):
        base["without_levers"] = True
        why = "they need the pinned, unmodified packages (" + "; ".join(map(str, pr["bad"])) + ")"
        host.went_without("all", "the model as installed, which is slower and can use more GPU memory", why)
        return None
    return (
        "the installed PXDesign or one of its dependencies does not match the required version: "
        + "; ".join(str(b) for b in pr["bad"])
        + " (see STOCK.md)"
    )


def register_instance_counter() -> dict:
    return _instances.register_instance_counter(MODEL_MODULE, MODEL_CLASS)


def instance_check() -> Optional[str]:
    ic = _instances.instance_check(MODEL_MODULE, MODEL_CLASS)
    if ic["n"] > 0:
        return (
            f"a {MODEL_CLASS} was built before activation and would run without the optimizations (live={ic['n']}, "
            f"built={ic['built']}, {ic['method']})"
        )
    return None


def kit_levers_applied() -> Optional[str]:
    mod = sys.modules.get(LEVER_MODULE)
    if mod is not None and getattr(mod, "_STATE", {}).get("installed"):
        return f"{LEVER_MODULE}.install() has already run in this process"
    return None


class _ModuleFinder:
    """Meta-path finder that calls `before()`, executes `module_name`, and calls `on_loaded(module)`.

    Fires once, then removes itself.
    """

    def __init__(self, module_name, on_loaded, before=lambda: None):
        self.module_name, self.on_loaded, self.before, self.armed = module_name, on_loaded, before, True

    def find_spec(self, fullname, path=None, target=None):
        if not self.armed or fullname != self.module_name:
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
            self.before()
            _orig(module)
            # Disarm only after executing, since importlib.util.find_spec() requests a spec without importing.
            self.armed = False
            self.remove()
            self.on_loaded(module)

        spec.loader.exec_module = exec_module
        return spec

    def remove(self):
        try:
            sys.meta_path.remove(self)
        except ValueError:
            pass


def _on_runner_module(module) -> None:
    cls = getattr(module, RUNNER_CLASS, None)
    if isinstance(cls, type):
        _wrap_runner(cls)


def _wrap_runner(cls) -> bool:
    if _HOOK["wrapped"]:
        return True
    orig_load = getattr(cls, RUNNER_METHOD)

    @functools.wraps(orig_load)
    def load_checkpoint(self, *args, **kwargs):
        _HOOK["own"] = False
        out = orig_load(self, *args, **kwargs)
        try:
            apply_to(self)
        except ActivationError as e:
            _report.log(f"NOT ACTIVE: {e}")
            _REPORT["refusal_logged"] = True
            if (_REPORT or {}).get("trigger"):  # When autoloaded via PXDESIGN_OPT, exit with `EXIT_NOT_ACTIVE`.
                raise SystemExit(_report.EXIT_NOT_ACTIVE)
            raise
        return out

    load_checkpoint._pxdesign_opt_hook = True
    setattr(cls, RUNNER_METHOD, load_checkpoint)
    from . import input_checks

    input_checks.install(cls)
    guard.apply(levers=False)  # Apply guards now, since user code may load a model without load_checkpoint.
    # Until load_checkpoint is called, any model is the user's own and has these guards.
    _HOOK["own"] = not _model_built()
    _HOOK["wrapped"] = True
    return True


def arm_hook() -> str:
    """Wrap `InferenceRunner.load_checkpoint` now, or when its module is imported."""
    _HOOK["armed"] = True
    mod = sys.modules.get(RUNNER_MODULE)
    if mod is not None:
        _wrap_runner(getattr(mod, RUNNER_CLASS))
        return "wrapped (module imported)"
    if _HOOK["finder"] is None:
        _HOOK["finder"] = _ModuleFinder(RUNNER_MODULE, _on_runner_module)
        sys.meta_path.insert(0, _HOOK["finder"])
    return "wrap at import"


def _kit_module():
    mod = sys.modules.get(LEVER_MODULE)
    if mod is not None:
        return mod
    _home.place_on_sys_path([kit_home()])
    return importlib.import_module(LEVER_MODULE)


def classify(model, hoist, runner=None, package_levers=()) -> dict:
    """Check that `hoist.install()` succeeded and, if so, apply the remaining optimizations."""
    from protenix.model.modules.diffusion import DiffusionModule
    from protenix.model.modules.transformer import AttentionPairBias, ConditionedTransitionBlock
    import protenix.model.modules.primitives as PR
    import pxdesign.model.pxdesign as P

    dm = model.diffusion_module if hasattr(model, "diffusion_module") else model
    recs = {
        "installed": bool(hoist._STATE.get("installed")),
        "model_ready": bool(getattr(dm, "_pxd_hoist_ready", False)),
        "f_forward": DiffusionModule.f_forward is hoist._f_forward_hoisted,
        "apb_forward": AttentionPairBias.forward is hoist._apb_forward_hoisted,
        "ctb_forward": ConditionedTransitionBlock.forward is hoist._ctb_forward_hoisted,
        "sample_diffusion_wrapped": bool(getattr(P.sample_diffusion, "_pxd_hoist_wrapper", False)),
        # The hoisted `_local_attention` may have been wrapped.
        "local_attention": hoist._local_attention_hoisted
        in (getattr(PR, "_local_attention", None), getattr(getattr(PR, "_local_attention", None), "__wrapped__", None)),
        "mode": os.environ.get("PXD_HOIST_MODE"),
        "mask": os.environ.get("PXD_HOIST_MASK"),
    }
    need = {
        "h1": ("f_forward", "sample_diffusion_wrapped", "model_ready"),
        "h2": ("apb_forward", "model_ready"),
        "h3": ("f_forward", "model_ready"),
        "h4": ("apb_forward", "ctb_forward", "model_ready"),
        "h5": ("local_attention",),
    }
    applied, fallback, why = [], [], {}
    for name in LEVERS:
        ok = recs["installed"] and all(recs[k] for k in need[name])
        if ok:
            applied.append(name)
        else:
            fallback.append(name)
            why[name] = "install() did not set: " + ",".join(k for k in need[name] if not recs[k])
    pk = {"planned": list(package_levers), "applied": [], "fallback": [], "skipped": [], "fields": {}, "reasons": {}}
    if package_levers and fallback:
        pk["skipped"] = list(package_levers)
        pk["reasons"] = {name: "hoist install() incomplete: " + ",".join(fallback) for name in package_levers}
    elif package_levers:
        from . import sizeceil

        pk = sizeceil.apply(package_levers, hoist_mod=hoist)
    return {
        "levers_applied": applied,
        "levers_fallback": fallback,
        "fallback_reasons": why,
        "package": pk,
        "kit_records": recs,
    }


def apply_to(runner_or_model) -> dict:
    """Apply the active mode's optimizations to a loaded runner or model."""
    rep = _REPORT
    model = getattr(runner_or_model, "model", runner_or_model)
    runner = runner_or_model if hasattr(runner_or_model, "model") else None
    if rep is None or not rep.get("active") or rep.get("mode") == "off":
        return {"applied": False, "reason": "no active kit mode"}
    if host.LAYERNORM in host._LOST:
        register_exit_verdict()
    if rep.get("without_levers"):
        guard.apply(levers=False)
        rep["applied"] = "guards"
        _report.log(f"Running with --mode {rep.get('mode')}. Its speed-ups are off.")
        return {"applied": False, "reason": "the installed packages differ from the pinned ones"}
    package_levers = tuple(rep.get("package_levers") or ())
    hoist = _kit_module()
    stats = hoist.install(model)
    cl = classify(model, hoist, runner=runner, package_levers=package_levers)
    app = {
        "index": len(_HOOK["applications"]) + 1,
        "applied": stats is not None,
        **cl,
        "kit_version_line": KIT_VERSION_LINE,
    }
    if "tf32" not in package_levers:
        app["precision"] = _precision.attest()  # Record whether the precision settings match upstream's.
        rep["precision"] = dict(app["precision"])
    else:
        _precision.keep_positions(model)
    _HOOK["applications"].append(app)
    rep["applications"] = list(_HOOK["applications"])
    rep["applied"] = "installed"
    pk = cl["package"]
    rep["levers_applied"], rep["levers_fallback"], rep["fallback_reasons"] = (
        cl["levers_applied"],
        cl["levers_fallback"],
        cl["fallback_reasons"],
    )
    rep["package_levers_applied"], rep["package_levers_fallback"], rep["levers_skipped"] = (
        pk["applied"],
        pk["fallback"],
        pk["skipped"],
    )
    rep["partial"] = bool(cl["levers_fallback"] or pk["fallback"])
    if rep["partial"] or os.environ.get("MODEL_OPT_VERBOSE") == "1":
        _report.log_applied(app)
    else:
        _report.log(f"Running with --mode {rep.get('mode')}.")
    # Skip the guard if user code replaced the sampler after the first model load.
    if cl["levers_fallback"] == ["h1"] and app["index"] > 1 and not rep.get("apply_failed"):
        host.went_without("sampler", "your script's code", "customised: a script has replaced the kit's sampler")
        return app
    if cl["levers_fallback"] or {*pk["fallback"]} - SPARE:  # The sampler's patches only work together.
        rep["apply_failed"] = True
        reasons = {k: v for k, v in cl["fallback_reasons"].items() if k in cl["levers_fallback"]}
        reasons.update({k: v for k, v in pk["reasons"].items() if k in pk["fallback"]})
        rep["partial_reasons"] = dict(reasons)
        raise ActivationError(f"some optimizations could not be applied: {reasons}")
    for lever in pk["fallback"]:
        host.went_without(lever, guard.UPSTREAMS, pk["reasons"][lever])
    if "tf32" in pk["applied"] and not host._ALONE:
        rep["tf32_within_the_model"] = True
        _precision.within_the_model()
    guard.apply()
    return app


def _cc_string(g: dict) -> Optional[str]:
    cc = g.get("cc")
    if isinstance(cc, (tuple, list)):
        return ".".join(str(x) for x in cc)
    return None if cc is None else str(cc)


def environment_notes(base: dict) -> list:
    """Return warnings about the environment that do not block activation."""
    notes = []
    g = base["gpu"]
    cc = _cc_string(g)
    if g.get("name") and cc is not None and cc not in MEASURED_CC:
        notes.append(
            f"GPU {g['name']} (sm{cc.replace('.', '')}) is not one of the tested GPU types (sm80, sm90): "
            "accuracy and speed have not been measured on it"
        )
    want = (base.get("pinned_stack") or {}).get("torch")
    if want and g.get("torch") and g["torch"] != want:
        notes.append(f"torch {g['torch']} differs from the expected version {want} (stock/PINS.json)")
    if base["target_gpu"] and g.get("name") and base["target_gpu"].lower() not in g["name"].lower():
        notes.append(f"{ENV_TARGET_GPU}={base['target_gpu']} but the visible GPU is {g['name']}")
    tf32_env = _precision.override_words()
    if tf32_env:
        notes.append(
            f"TF32 override set in the environment ({tf32_env}), set MODEL_OPT_VERBOSE=1 to see the value in effect"
        )
    return notes


def _base(mode: str, trigger: Optional[str]) -> dict:
    base = {
        "active": False,
        "mode": mode,
        "trigger": trigger,
        "package_version": package_version(),
        "upstream": upstream_versions(),
        "gpu": gpu_probe(),
        "core_pin": core_pin_facts(),
        "kit": kit_status(),
        "tree_home": tree_home(),
        "kit_home": kit_home(),
        "target_gpu": os.environ.get(ENV_TARGET_GPU),
        "pinned_stack": _pinned_stack(),
        "notes": [],
        "applications": [],
    }
    base["notes"] = environment_notes(base)
    return base


def _pinned_stack() -> dict:
    try:
        return dict(((read_pins() or {}).get("pinned_stack") or {}).get("pinned") or {})
    except (OSError, ValueError, AttributeError, TypeError):
        return {}


def pins_line(rep: dict) -> str:
    stack = rep.get("stack") or {}
    words = f"pinned={int(bool(rep.get('pinned')))} stack={stack.get('status', 'unknown')}"
    if stack and not stack.get("equal", True):
        words += f" stack_differs={stack.get('differs')}"
    if not rep.get("pinned"):
        words += " differs=" + "; ".join(str(b) for b in (rep.get("bad") or []))
    return f"PINS {words}"


def precision_check() -> dict:
    rep = _REPORT or {}
    planned = _precision.policy_of(rep.get("mode") or "exact", rep.get("package_levers_applied") or [])
    return _precision.exit_check(planned)


def precision_gate() -> list:
    """Return problems if the applied TF32 settings are not in effect at exit."""
    return _precision.exit_problems(precision_check())


def runtime_census() -> dict:
    from . import sizeceil

    rep = _REPORT or {}
    applied = list(rep.get("package_levers_applied") or [])
    return {n: sizeceil.RUNTIME_CENSUS[n]() for n in applied if n in sizeceil.RUNTIME_CENSUS}


def runtime_gate() -> list:
    """Return any problems found by the applied optimizations' runtime checks."""
    from . import sizeceil

    rep = _REPORT or {}
    out = []
    for n in rep.get("package_levers_applied") or []:
        if n in sizeceil.RUNTIME_GATES:
            out += [f"{n}: {p}" for p in sizeceil.RUNTIME_GATES[n]()]
    return out


def lever_lines() -> list:
    from . import sdedup as _sdedup

    rep = _REPORT or {}
    planned = list(rep.get("package_levers") or [])
    fields = {}
    for app in rep.get("applications") or []:
        for k, v in ((app.get("package") or {}).get("fields") or {}).items():
            if k.startswith("tf32_"):
                fields[k[len("tf32_") :]] = v
    return [_precision.lever_line(TAG, fields, "tf32" in planned), _sdedup.lever_line(TAG, "sdedup" in planned)]


def sampler_prepares() -> Optional[int]:
    """Return how many times `hoist.prepare_cache` has run, or None if unknown."""
    mod = sys.modules.get(LEVER_MODULE)
    if mod is None:
        return None
    try:
        return int((mod.stats() or {}).get("prepares") or 0)
    except Exception:  # noqa: BLE001
        return None


def exit_census(produced: Optional[int] = None) -> dict:
    """Check at the end of a run that the mode's optimizations took effect.

    Calling this skips the atexit check, leaving the exit code to the caller.
    """
    rep = _REPORT or {}
    problems, precision_rec, census, prepares = [], None, {}, sampler_prepares()
    if rep.get("active") and rep.get("mode") not in (None, "off") and rep.get("applied") != "guards":
        problems += runtime_gate()
        precision_rec = precision_check()
        changed = [] if rep.get("tf32_within_the_model") else _precision.exit_problems(precision_rec)
        if changed and precision_rec.get("precision_live", "").startswith("highest/"):
            host.went_without("tf32", "full precision", "other code turned TF32 off during the run")
        else:
            problems += changed
        census = runtime_census()
        if not rep.get("applications"):
            problems.append(HOOK_NEVER_RAN)
        elif produced and not prepares and "sampler" not in host._LOST:
            problems.append(
                f"hoist: {produced} design(s) were written, but no sample_diffusion call used the "
                f"optimizations (prepares={prepares})"
            )
    if _REPORT is not None:
        _REPORT["exit_judged"] = True
        _REPORT["exit_problems"] = list(problems)
    return {"problems": problems, "precision": precision_rec, "package_census": census, "prepares": prepares}


def _model_built() -> bool:
    ic = _instances.instance_check(MODEL_MODULE, MODEL_CLASS)
    return int(ic.get("built") or 0) > 0 or int(ic.get("n") or 0) > 0


_ENV_ROUTE_EXIT = f"exiting with code {_report.EXIT_NOT_ACTIVE}. Set PXDESIGN_OPT=off to run the original PXDesign."


def exit_verdict() -> Optional[int]:
    """Return a nonzero exit code if the end-of-run check fails, else None."""
    rep = _REPORT
    if not rep or not rep.get("active") or rep.get("mode") in (None, "off") or rep.get("exit_judged"):
        return None
    only_slower = _HOOK["own"] and LEVER_MODULE not in sys.modules
    problems = exit_census()["problems"] if rep.get("applications") or _model_built() and not only_slower else []
    if not problems:
        lost = host._LOST if host._ALONE else host.LAYERNORM in host._LOST
        fell_back = not rep.get("applications") or rep.get("package_levers_fallback") or lost
        if fell_back and host._FAILED:  # Upstream exits 0 even when a task fails.
            _report.log(
                f"ERROR: {len(host._FAILED)} task(s) failed in this run, which had lost speed-ups. The first "
                f"error: {host._FAILED[0]}"
            )
            return _report.EXIT_FAIL
        return None
    _report.log("NOT ACTIVE: optimization runtime check failed: " + "; ".join(problems) + f" — {_ENV_ROUTE_EXIT}")
    return _report.EXIT_NOT_ACTIVE


def _exit_verdict_hook() -> None:
    """Exit with an error code if the end-of-run check fails.

    Uses os._exit, since an atexit hook cannot otherwise change the status.
    """
    try:
        code = exit_verdict()
    except Exception as e:  # noqa: BLE001
        _report.log(f"NOT ACTIVE: failed to check the optimizations at the end of the run ({e!r}), {_ENV_ROUTE_EXIT}")
        code = _report.EXIT_NOT_ACTIVE
    if code is not None:
        logging.shutdown()  # os._exit skips logging's own cleanup.
        _core_report.forced_exit(code)


def register_exit_verdict() -> bool:
    """Register the exit check with atexit once per process.

    Call after `register_exit_tally` so that the check runs before the exit summary.
    """
    if _VERDICT["registered"]:
        return False
    atexit.register(_exit_verdict_hook)
    _VERDICT["registered"] = True
    return True


def status() -> dict:
    if _REPORT is None:
        return {"active": False, "reason": "enable() has not run in this process"}
    return dict(_REPORT)


def _disarm_autoload() -> None:
    try:
        from . import _autoload

        _autoload.disarm()
    except Exception:  # noqa: BLE001
        return


def _resolve(mode: str, base: dict):
    res = resolve(mode)
    if base.get("without_levers"):
        res.levers, res.package_levers, res.env = (), (), {}
    return res


def _dry_run(mode: str, trigger: Optional[str], strict: bool) -> dict:
    base = _base(mode, trigger)
    base["dry_run"] = True
    if mode == "off":
        rep = dict(
            base,
            levers_planned=[],
            package_levers=[],
            env={},
            tier="stock",
            reason="dry run: mode off runs the original code, no optimizations would be applied",
        )
        _report.log_activation(rep)
        rep["logged"] = True
        return rep
    would_refuse = _stack_gates(base) or _stock_gate(base) or instance_check() or kit_levers_applied()
    res = _resolve(mode, base)
    rep = dict(
        base,
        levers_planned=res.levers_planned,
        package_levers=list(res.package_levers),
        tier=res.tier,
        env=dict(res.env),
        unset=res.dropped,
        notes=base["notes"] + res.notes,
        precision_policy=_precision.policy_of(mode, res.package_levers).name,
        would_refuse=would_refuse,
        reason=("dry run: resolved, but activation would fail: " + would_refuse)
        if would_refuse
        else "dry run: mode resolved and checked, nothing applied",
    )
    _report.log_activation(rep)
    rep["logged"] = True
    if strict and would_refuse:
        raise ActivationError(would_refuse)
    return rep


def activate(mode: str, strict: bool = False, trigger: Optional[str] = None, dry_run: bool = False) -> dict:
    """Activate a mode once per process and return the activation report.

    `dry_run` checks and reports without applying anything.
    """
    global _REPORT
    mode = check_mode(mode)
    if dry_run:
        return _dry_run(mode, trigger, strict)
    _disarm_autoload()
    if _REPORT is not None and (_REPORT.get("active") or _REPORT.get("apply_failed") or _REPORT.get("mode") == "off"):
        if _REPORT.get("mode") == mode:
            return dict(_REPORT)
        reason = f"already active with mode={_REPORT.get('mode')}, restart the process to change the mode"
        if strict:
            raise ActivationError(reason)
        return dict(_REPORT, active=False, refused=True, requested={"mode": mode}, reason=reason)
    base = _base(mode, trigger)
    if mode == "off":
        rep = dict(
            base,
            active=False,
            levers_planned=[],
            levers_applied=[],
            package_levers=[],
            env={},
            tier="stock",
            reason="mode off: running the original code, no optimizations applied",
        )
        _REPORT = rep
        _report.log_activation(rep)
        rep["logged"] = True
        return dict(rep)
    why = _stack_gates(base) or _stock_gate(base) or instance_check() or kit_levers_applied()
    if why:
        rep = dict(base, reason=why)
        _report.log_activation(rep)
        rep["logged"] = True
        if strict:
            raise ActivationError(why)
        return rep
    res = _resolve(mode, base)
    for k in res.dropped:  # The mode's settings override user-set environment variables.
        os.environ.pop(k, None)
    for k, v in res.env.items():
        os.environ[k] = v
    _report.register_exit_tally()
    if trigger or strict and base.get("without_levers"):
        register_exit_verdict()  # Run the end-of-run check at interpreter exit.
    if trigger and host.is_upstreams_infer():
        host.design_process()
    if NORM_MODULE not in sys.modules:  # Protenix chooses its LayerNorm when this module is imported.
        sys.meta_path.insert(0, _ModuleFinder(NORM_MODULE, guard.fix_layer_norm, host.load_fast_layernorm))
    counter = register_instance_counter()
    how = arm_hook()
    rep = dict(
        base,
        active=True,
        levers_planned=res.levers_planned,
        package_levers=list(res.package_levers),
        tier=res.tier,
        levers_applied=[],
        levers_fallback=[],
        levers_skipped=[],
        partial=False,
        env=dict(res.env),
        unset=res.dropped,
        notes=base["notes"] + res.notes,
        applied="deferred",
        hook=how,
        instance_counter=counter,
        kit_defaults=kit_switch_defaults(kit_home()),
        precision_policy=_precision.policy_of(mode, res.package_levers).name,
    )
    _REPORT = rep
    _report.log_activation(rep)
    rep["logged"] = True
    return dict(rep)


def reset_for_tests() -> None:
    global _REPORT
    _REPORT = None
    _HOOK.update(armed=False, wrapped=False, own=False, finder=None, applications=[])
    _instances._COUNTERS.clear(), host._LOST.clear(), host._ALONE.clear(), host._FAILED.clear()
    from . import sdedup as _sdedup

    _sdedup.reset_for_tests()
    for f in list(sys.meta_path):
        if isinstance(f, (_ModuleFinder, _instances._ClassFinder)):
            sys.meta_path.remove(f)
