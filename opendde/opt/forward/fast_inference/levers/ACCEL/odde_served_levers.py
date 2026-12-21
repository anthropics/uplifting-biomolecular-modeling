"""Install the kit's optimizations on the runner from `get_default_runner`.

An import hook wraps runner.batch_inference.get_default_runner, so the upstream `opendde pred` CLI
needs no edits.
"""

from opt_core.oom import is_oom
import os, sys, json, time, importlib.abc

__version__ = "0.2.0"
STATE = {
    "version": __version__,
    "active": False,
    "wrapped": False,
    "installs": [],
    "errors": {},
    "deterministic_forced": False,
}
_TARGET = "runner.batch_inference"


def _flag(k):
    return os.environ.get(k, "0") not in ("", "0")


def requested():
    arm = "U" if _flag("ODDE_ARM_U") else ("Z" if _flag("ODDE_ARM_Z") else None)
    return {
        "addon_levers": [x for x in os.environ.get("ODDE_ADDON_LEVERS", "").split(",") if x.strip()],
        "arm": arm,
        "deterministic": _flag("ODDE_SERVED_DETERMINISTIC"),
    }


def _banner(msg, rec=None):
    print(f"[odde_served_levers] {msg}", file=sys.stderr, flush=True)
    rp = os.environ.get("ODDE_SERVED_LEVERS_REPORT")
    if rp and rec is not None:
        try:
            with open(rp, "a") as f:
                f.write(json.dumps(dict(rec, t=time.time(), pid=os.getpid()), default=str) + "\n")
        except Exception:
            pass  # noqa: BLE001


def install_on_runner(runner):
    """Install the requested optimizations on a built runner and return STATE."""
    req = requested()
    model = runner.model
    rec = {"event": "install", "requested": req, "levers": {}}
    # cuEquivariance reads this variable itself, so just record it.
    rec["levers"]["kit.cueq_cache"] = os.environ.get("CUEQ_TRITON_CACHE_DIR") or False
    if req["addon_levers"]:
        try:
            import odde_addon

            already = getattr(odde_addon, "_ACTIVE", {})
            if already:
                rec["levers"]["ditfast"] = {"already_active": sorted(already)}
            else:
                info = odde_addon.install(model, req["addon_levers"])
                rec["levers"]["ditfast"] = {
                    k: (v if isinstance(v, (bool, int, float, str, type(None))) else "installed")
                    for k, v in info.items()
                }
            if os.environ.get("MODEL_OPT_VERBOSE") == "1":
                _banner(f"ACTIVE DITFAST levers {req['addon_levers']} -> {rec['levers']['ditfast']}")
        except Exception as e:  # noqa: BLE001
            if is_oom(e):
                raise
            STATE["errors"]["ditfast"] = repr(e)
            rec["levers"]["ditfast"] = {"error": repr(e)}
            _banner(f"Failed to install the DITFAST optimizations: {e!r}")
            if _flag("ODDE_SERVED_LEVERS_STRICT"):
                raise
    if req["arm"]:
        try:
            import odde_arm_t

            if odde_arm_t.COUNTS.get("installed"):
                rec["levers"]["odde_arm_t"] = {"already_installed": odde_arm_t.COUNTS.get("arm")}
            else:
                odde_arm_t.install(req["arm"], verbose=True, model=model)
                rec["levers"]["odde_arm_t"] = {
                    "arm": odde_arm_t.COUNTS.get("arm"),
                    "version": getattr(odde_arm_t, "__version__", "?"),
                    "composition": odde_arm_t.COUNTS.get("composition"),
                    "min_tokens": odde_arm_t.COUNTS.get("min_tokens"),
                }
            if os.environ.get("MODEL_OPT_VERBOSE") == "1":
                _banner(f"ACTIVE odde_arm_t arm {rec['levers']['odde_arm_t']}")
        except Exception as e:  # noqa: BLE001
            if is_oom(e):
                raise
            STATE["errors"]["odde_arm_t"] = repr(e)
            rec["levers"]["odde_arm_t"] = {"error": repr(e)}
            _banner(f"Failed to install the trunk's optimizations: {e!r}")
            if _flag("ODDE_SERVED_LEVERS_STRICT"):
                raise
    # Optional sampler attention optimization, which changes numerics.
    try:
        import odde_accel_v2 as _A2

        da = _A2.install_dit_attn(model)
        if da.get("installed"):
            rec["levers"]["accel_v2.dit_attn(TIER-2)"] = {"mode": da.get("mode"), "n_modules": da.get("n_modules")}
    except Exception as e:  # noqa: BLE001
        if is_oom(e):
            raise
        STATE["errors"]["accel_v2.dit_attn"] = repr(e)
        rec["levers"]["accel_v2.dit_attn(TIER-2)"] = {"error": repr(e)}
        _banner(f"Failed to install the sampler's optimizations: {e!r}")
        if _flag("ODDE_SERVED_LEVERS_STRICT"):
            raise
    STATE["installs"].append(rec)
    STATE["active"] = True
    if os.environ.get("ODDE_SERVED_LEVERS_REPORT") or os.environ.get("MODEL_OPT_VERBOSE") == "1":
        _banner("SUMMARY " + json.dumps(rec["levers"], default=str), rec)
    return STATE


def _wrap_module(mod):
    if getattr(mod.get_default_runner, "_served_levers_wrapped", False):
        return
    orig = mod.get_default_runner

    def get_default_runner(*a, **k):
        if _flag("ODDE_SERVED_DETERMINISTIC"):
            k["deterministic"] = True
            STATE["deterministic_forced"] = True
            if not os.environ.get("CUBLAS_WORKSPACE_CONFIG"):
                _banner(
                    "WARNING: ODDE_SERVED_DETERMINISTIC=1 is set, but CUBLAS_WORKSPACE_CONFIG was not exported "
                    "before starting Python. It will only be set later in the run."
                )
            _banner("Forcing deterministic=True because ODDE_SERVED_DETERMINISTIC is set.")
        runner = orig(*a, **k)
        if _flag("ODDE_SERVED_DETERMINISTIC"):
            # Apply deterministic torch settings once the runner is built, as in
            # opendde.utils.seed.seed_everything(deterministic=True).
            import torch

            torch.backends.cudnn.benchmark = False
            torch.backends.cudnn.deterministic = True
            torch.use_deterministic_algorithms(True)
            os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
        try:
            install_on_runner(runner)
        except Exception as e:  # noqa: BLE001
            if is_oom(e):
                raise
            _banner(f"failed to install the optimizations: {e!r}")
            if _flag("ODDE_SERVED_LEVERS_STRICT"):
                raise
        return runner

    get_default_runner._served_levers_wrapped = True
    get_default_runner.__wrapped__ = orig
    mod.get_default_runner = get_default_runner
    STATE["wrapped"] = True


class _Hook(importlib.abc.MetaPathFinder):
    _busy = False

    def find_spec(self, name, path=None, target=None):
        if name != _TARGET or _Hook._busy:
            return None
        _Hook._busy = True
        try:
            spec = None
            for f in sys.meta_path:
                if f is self or not hasattr(f, "find_spec"):
                    continue
                spec = f.find_spec(name, path, target)
                if spec is not None:
                    break
            if spec is None or spec.loader is None:
                return spec
            _orig_exec = spec.loader.exec_module

            def exec_module(module, _orig_exec=_orig_exec):
                _orig_exec(module)
                try:
                    sys.meta_path.remove(self)
                except ValueError:
                    pass
                _wrap_module(module)

            spec.loader.exec_module = exec_module
            return spec
        finally:
            _Hook._busy = False


def arm_hook():
    """Wrap get_default_runner now if its module is imported, else on import."""
    if _TARGET in sys.modules:
        _wrap_module(sys.modules[_TARGET])
    elif not any(isinstance(f, _Hook) for f in sys.meta_path):
        sys.meta_path.insert(0, _Hook())
    if os.environ.get("MODEL_OPT_VERBOSE") == "1":
        _banner(f"v{__version__} enabled (pid {os.getpid()}), requested: {json.dumps(requested())}")


def stats():
    out = dict(STATE)
    try:
        import odde_arm_t

        out["odde_arm_t"] = odde_arm_t.stats() if hasattr(odde_arm_t, "stats") else dict(odde_arm_t.COUNTS)
    except Exception:
        pass  # noqa: BLE001
    try:
        import odde_addon

        out["ditfast"] = odde_addon.stats() if hasattr(odde_addon, "stats") else None
    except Exception:
        pass  # noqa: BLE001
    return out
