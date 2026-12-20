"""Activate a mode by attaching the Flashzoi kit to Borzoi models.

A class-level hook on `Borzoi.forward` runs `kit.KitRunner` with the mode's arguments on each model
at its first forward. Models not on CUDA or not float32 keep upstream's forward.
"""

from __future__ import annotations

import gc
import atexit
import functools
import ctypes
import importlib
import importlib.metadata
import inspect
import json
import os
import platform
import sys
import threading
import time
import weakref
from typing import Optional

from .weights import absolute
from . import ActivationError, __version__
from . import report as _report
from .modes import (
    ENV_MODE,
    KIT_MODULE,
    KIT_RELPATH,
    KIT_KNOBS,
    MODES,
    Resolution,
    check_mode,
    kit_class_record,
    kit_class_rules,
    kit_table,
    kit_init_path,
    resolve,
    stack_key,
)

ENV_TREE = "MODEL_OPT"  # Overrides the path of the flashzoi/ directory.
PACKAGE_ENV = (ENV_MODE,)
KIT_ENV_SWITCHES = ()
# If set, these variables are reported but don't block activation.
TF32_OVERRIDE_ENV = ("NVIDIA_TF32_OVERRIDE", "TORCH_ALLOW_TF32_CUBLAS_OVERRIDE")
STRIPPED_ENV = PACKAGE_ENV + KIT_ENV_SWITCHES  # Removed from the environment of the upstream subprocess.
FORBIDDEN_ENV = KIT_ENV_SWITCHES
KIT_NAMESPACES = ("flashzoi_engines",)
STOCK_DIST = "borzoi-pytorch"
STOCK_MODULE, STOCK_CLASS = "borzoi_pytorch.pytorch_borzoi_model", "Borzoi"
STOCK_HELPER_MODULE = "borzoi_pytorch.pytorch_borzoi_helpers"
TRIGGER_PACKAGE = "borzoi_pytorch"
PINS_RELPATH = os.path.join("stock", "PINS.json")
PIN_DISTS = {"torch": "torch", "triton": "triton", "flash-attn": "flash-attn", "transformers": "transformers"}
PINS_SCHEMA = {
    "package": ("name", "version"),
    "stack": ("torch", "triton", "flash-attn", "transformers", "python"),
    "weights": (),
    "config_json_sha256": (),
}

_REPORT: Optional[dict] = None
_ACTIVATING = False
_HOOK = {"installed": False, "original": None, "owner": None}
_ATTACHED: dict = {}  # Attachment records keyed by id(model).
_RUNNERS: list = []
_MODELS: list = []
_RECORDS_LOCK = threading.RLock()
_INSTANCES_AT_ENABLE = {"n": None}


def opt_home() -> str:
    return os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def _is_another_kit(folder: str) -> bool:
    return os.path.isfile(os.path.join(folder, "opt", "pyproject.toml")) and not os.path.isdir(
        os.path.join(folder, "opt", "flashzoi_opt")
    )


def tree_home() -> str:
    """Return the flashzoi/ directory, from $MODEL_OPT unless it points to another kit."""
    for var in (ENV_TREE,):
        v = os.environ.get(var)
        if v and not _is_another_kit(v):
            if not os.path.isdir(v):
                raise FileNotFoundError(f"{var}={v!r} is not a directory")
            return absolute(v)
    return os.path.dirname(opt_home())


def kit_root() -> str:
    root = os.path.join(tree_home(), KIT_RELPATH)
    if not os.path.isfile(kit_init_path(root)):
        raise FileNotFoundError(
            f"{kit_init_path(root)} was not found. The flashzoi/ directory must include {KIT_RELPATH}"
        )
    return root


def pins_path() -> str:
    return os.path.join(tree_home(), PINS_RELPATH)


def read_pins(path: Optional[str] = None) -> dict:
    p = path or pins_path()
    if not os.path.isfile(p):
        raise FileNotFoundError(f"stock/PINS.json not found at {p} (set {ENV_TREE} to the flashzoi/ directory)")
    pins = json.load(open(p, encoding="utf-8"))
    for key, fields in PINS_SCHEMA.items():
        if key not in pins:
            raise KeyError(f"{p}: missing key {key!r}")
        for f in fields:
            if f not in pins[key]:
                raise KeyError(f"{p}: missing key {key}.{f}")
    return pins


def _dist_version(dist: str) -> Optional[str]:
    try:
        return importlib.metadata.version(dist)
    except importlib.metadata.PackageNotFoundError:
        return None


def installed_versions() -> dict:
    out = {STOCK_DIST: _dist_version(STOCK_DIST)}
    out.update({k: _dist_version(d) for k, d in PIN_DISTS.items()})
    out["python"] = platform.python_version()
    return out


def _public(v: Optional[str]) -> Optional[str]:
    return None if v is None else v.split("+")[0]


def stock_pin_check(pins: dict, installed: Optional[dict] = None) -> list:
    """Return any mismatch between the installed and pinned borzoi-pytorch versions."""
    inst = installed if installed is not None else installed_versions()
    want = pins["package"]["version"]
    have = inst.get(STOCK_DIST)
    return [f"{STOCK_DIST} is {have or 'not installed'}, but {want} is required"] if _public(have) != want else []


def pins_check(pins: dict, installed: Optional[dict] = None) -> list:
    """Return how installed library versions differ from PINS.json, ignoring local version tags."""
    inst = installed if installed is not None else installed_versions()
    bad = []
    for key in PIN_DISTS:
        want = pins["stack"].get(key)
        have = inst.get(key)
        if _public(have) != _public(want):
            bad.append(f"{key} {have or 'not installed'} (tested with {want})")
    py_want = str(pins["stack"].get("python") or "")
    py_have = ".".join(str(inst.get("python") or "").split(".")[:2])
    if py_want and ".".join(py_want.split(".")[:2]) != py_have:
        bad.append(f"python {py_have} (tested with {py_want})")
    return bad


@functools.cache
def warn_of_transformers_5() -> None:
    version = _dist_version("transformers") or "0"
    if int(version.split(".")[0]) >= 5:
        line = (
            f"{_report.PREFIX} WARNING: transformers {version} may not load the model properly, so results can be "
            "wrong in every mode. Run: pip install 'transformers<5'"
        )
        atexit.register(_report.emit, _report.emit(line))


def _gpu_by_the_driver() -> Optional[tuple]:
    """Query GPU 0 via the CUDA driver so torch doesn't read PYTORCH_CUDA_ALLOC_CONF yet."""
    driver, name, major, minor, memory = (
        ctypes.CDLL("libcuda.so.1"),
        ctypes.create_string_buffer(256),
        ctypes.c_int(),
        ctypes.c_int(),
        ctypes.c_size_t(),
    )
    failed = (
        driver.cuInit(0)
        or driver.cuDeviceGetName(name, len(name), 0)
        or driver.cuDeviceTotalMem_v2(ctypes.byref(memory), 0)
        or driver.cuDeviceGetAttribute(ctypes.byref(major), 75, 0)
        or driver.cuDeviceGetAttribute(ctypes.byref(minor), 76, 0)
    )
    return None if failed else (name.value.decode(), major.value, minor.value, memory.value)


def torch_gpu_info() -> dict:
    out = {
        "probe": "torch",
        "name": None,
        "cc": None,
        "sm": None,
        "memory_mib": None,
        "count": 0,
        "torch": None,
        "cuda": None,
        "error": None,
    }
    try:
        import torch
    except Exception as e:  # noqa: BLE001
        out["error"] = f"could not import torch: {e!r}"
        return out
    out["torch"] = getattr(torch, "__version__", None)
    out["cuda"] = getattr(getattr(torch, "version", None), "cuda", None)
    try:
        if not torch.cuda.is_available():
            out["error"] = "torch cannot find a CUDA GPU"
            return out
        out["count"] = int(torch.cuda.device_count())
        out["name"], maj, mnr, memory = _gpu_by_the_driver() or (
            torch.cuda.get_device_name(0),
            *torch.cuda.get_device_capability(0),
            torch.cuda.get_device_properties(0).total_memory,
        )
        out["cc"] = f"{maj}.{mnr}"
        out["sm"] = f"{maj}{mnr}"
        out["memory_mib"] = int(memory // (1024 * 1024))
    except Exception as e:  # noqa: BLE001
        out["error"] = f"could not query the GPU: {e!r}"
    return out


def env_hits(names, environ=None) -> list:
    environ = os.environ if environ is None else environ
    return sorted(k for k in environ if k in names)


def upstream_version() -> Optional[str]:
    return _dist_version(STOCK_DIST)


def read_multi_jobs(path: str) -> list:
    """Parse a jobs file of `input<TAB>out` lines into [(input, out), ...].

    Relative paths resolve against the file's directory.
    """
    if not os.path.isfile(path):
        raise ActivationError(f"{path!r} is not a file")
    base = absolute(os.path.dirname(path))
    jobs, seen = [], set()
    with open(path, "r", encoding="utf-8") as fh:
        for ln, line in enumerate(fh, 1):
            s = line.rstrip("\n")
            if not s.strip() or s.lstrip().startswith("#"):
                continue
            cols = s.split("\t")
            if len(cols) != 2 or not cols[0].strip() or not cols[1].strip():
                raise ActivationError(f"{path}:{ln}: expected two paths separated by a tab (input<TAB>out)")
            inp, out = (c.strip() for c in cols)
            inp = inp if os.path.isabs(inp) else os.path.join(base, inp)
            out = out if os.path.isabs(out) else os.path.join(base, out)
            if not os.path.exists(inp):
                raise ActivationError(f"{path}:{ln}: input {inp!r} does not exist")
            key = os.path.realpath(out)
            if key in seen:
                raise ActivationError(f"{path}:{ln}: output directory {out!r} is listed twice. Each job needs its own.")
            seen.add(key)
            jobs.append((inp, out))
    if not jobs:
        raise ActivationError(f"{path} lists no jobs")
    return jobs


def kit_sys_path(root: str) -> None:
    if root not in sys.path:
        sys.path.insert(0, root)
        # The `flashzoi_engines` package may already be imported.
        getattr(sys.modules.get("flashzoi_engines"), "__path__", []).append(os.path.join(root, "flashzoi_engines"))


def import_kit(root: str, table: dict):
    """Import the kit and check it against the constants parsed from its source."""
    kit_sys_path(root)
    kit = importlib.import_module(KIT_MODULE)
    if tuple(kit.LEVERS) != tuple(table["LEVERS"]):
        raise ActivationError(
            f"the imported code does not match its source file: it has the optimizations {tuple(kit.LEVERS)!r}, "
            f"expected {tuple(table['LEVERS'])!r}"
        )
    if tuple(kit.PINS.get("device_names") or ()) != tuple(table["PINS"].get("device_names") or ()):
        raise ActivationError("the imported code does not match its source file: it lists different GPUs")
    if getattr(kit, "ARM", None) != table.get("ARM"):
        raise ActivationError(
            f"the imported code does not match its source file: it is version {getattr(kit, 'ARM', None)!r}, "
            f"expected {table.get('ARM')!r}"
        )
    sig = inspect.signature(kit.KitRunner.__init__).parameters
    live = {k: sig[k].default for k in KIT_KNOBS if k in sig}
    if live != dict(table["knob_defaults"]):
        raise ActivationError(
            f"the imported code does not match its source file: it has the defaults {live!r}, expected "
            f"{table['knob_defaults']!r}"
        )
    return kit


def _model_class() -> Optional[type]:
    mod = sys.modules.get(STOCK_MODULE)
    cls = getattr(mod, STOCK_CLASS, None) if mod is not None else None
    return cls if isinstance(cls, type) else None


def model_instances() -> list:
    cls = _model_class()
    if cls is None:
        return []
    gc.collect()  # Collect first so that unreferenced models are not counted as live instances.
    # Avoid isinstance(), which triggers a __class__ lookup on lazy proxies.
    return [o for o in gc.get_objects() if issubclass(type(o), cls)]


def _runner_of(model):
    return model.__dict__.get("_flashzoi_kit_runner")


def _model_device(model):
    try:
        return next(model.parameters()).device
    except StopIteration:
        return None


def status() -> dict:
    return (
        dict(_REPORT)
        if _REPORT is not None
        else {"active": False, "reason": "flashzoi_opt.enable() has not run in this process"}
    )


def _base(mode: str, trigger: Optional[str] = None) -> dict:
    return {
        "active": False,
        "mode": mode,
        "variant": None,
        "components_planned": [],
        "components_applied": [],
        "components_fallback": [],
        "components_unavailable": [],
        "partial": False,
        "gpu": {"name": None, "cc": None},
        "borzoi_pytorch_version": upstream_version(),
        "package_version": __version__,
        "trigger": trigger,
        "applied": None,
        "models": [],
        "notes": [],
        "knobs": {},
        "knobs_line": "none",
        "apply_line": None,
        "numerics": None,
        "route_class": None,
        "class_label": None,
        "stack_key": None,
        "kit_arm": None,
        "kit_root": None,
        "env_checked": list(FORBIDDEN_ENV),
        "env_hits": env_hits(FORBIDDEN_ENV),
        "env_noted": env_hits(TF32_OVERRIDE_ENV),
        "drift": [],
        "multi": None,
    }


def _gates(base: dict, mode: str):
    """Run activation checks and return (reason, resolution, table, pins)."""
    try:
        root = kit_root()
    except FileNotFoundError as e:
        return str(e), None, None, None
    base["kit_root"] = root
    try:
        table = kit_table(root)
    except (FileNotFoundError, KeyError, SyntaxError) as e:
        return f"could not read the list of optimizations: {e}", None, None, None
    base["kit_arm"] = table.get("ARM")
    try:
        res = resolve(mode, root)
    except ValueError as e:
        return str(e), None, table, None
    base["components_planned"] = list(res.components)
    base["knobs"] = dict(res.knobs)
    base["knobs_line"] = res.knob_line
    base["apply_line"] = res.apply_line
    base["numerics"] = res.knobs.get("numerics")
    try:
        pins = read_pins()
    except (FileNotFoundError, KeyError, ValueError) as e:
        return str(e), res, table, None
    base["pins_path"] = pins_path()
    bad = stock_pin_check(pins)
    if bad:  # borzoi-pytorch must match its pinned version.
        return "unsupported setup: " + "; ".join(bad) + " in every mode", res, table, pins
    unc = base["drift"]
    unc += pins_check(pins)  # Other library version mismatches are recorded, not rejected.
    base["env_checked"] = list(FORBIDDEN_ENV)
    base["env_hits"] = env_hits(FORBIDDEN_ENV)
    base["env_noted"] = env_hits(TF32_OVERRIDE_ENV)
    sw = env_hits(KIT_ENV_SWITCHES)
    if sw:
        return f"unset these environment variables: {sw}", res, table, pins
    unc += [f"{k}={os.environ.get(k)}" for k in base["env_noted"]]
    g = torch_gpu_info()
    base["gpu"] = g
    if g.get("error"):
        return f"no usable GPU: {g['error']} (Flashzoi needs one in every mode)", res, table, pins
    base["stack_key"] = stack_key(g.get("cc"), installed_versions().get("triton"))
    if float(g["cc"]) < 8:
        return (
            f"exact mode and the original Flashzoi need FlashAttention-2, which does not run on the {g['name']}",
            res,
            table,
            pins,
        )
    # Skip this check in user scripts, which may choose another device.
    if base["trigger"] in ("pred", "check", "warm") and float(g["cc"]) >= 10:
        import torch

        try:
            torch.ones(1, device="cuda")
        except RuntimeError as e:
            if "no kernel image" in str(e):
                return f"torch {g['torch']} does not support this GPU", res, table, pins
    device_names = tuple(table["PINS"].get("device_names") or ())
    rules = kit_class_rules(table["kit_root"])
    pinned = (
        rules.pinned_serves(table["PINS"], g.get("name"), g.get("cc"), g.get("memory_mib"))
        if rules
        else g.get("name") in device_names
    )
    base["device_class"] = "pinned" if pinned else None
    if not pinned:
        rec = kit_class_record(table["kit_root"], g.get("name"), g.get("cc"), g.get("memory_mib"))
        if rec is None:
            base["device_class"] = "unpinned"
            unc.append(
                f"{g.get('name')} (compute capability {g.get('cc')}, {g.get('memory_mib')} MiB), where results are "
                "not confirmed to be identical to the original's"
            )
        else:
            base["device_class"] = "record"
            base["class_record"] = rec
    return None, res, table, pins


def _refuse(base: dict, reason: str, strict: bool, dry_run: bool = False) -> dict:
    global _REPORT
    rep = dict(base, reason=reason, dry_run=dry_run)
    if dry_run:
        rep["would_refuse"] = reason
        return rep
    _REPORT = rep
    _report.log_refusal(reason)
    if strict:
        raise ActivationError(reason)
    return dict(_REPORT)


def activate(
    mode: Optional[str] = None,
    strict: bool = False,
    trigger: Optional[str] = None,
    dry_run: bool = False,
    jobs: Optional[int] = None,
) -> dict:
    """Apply a mode once per process and return the activation report."""
    global _REPORT
    m = check_mode(mode)
    if not dry_run:
        _disarm_autoload()
    if (
        not dry_run
        and _REPORT is not None
        and (_REPORT.get("active") or _REPORT.get("apply_failed") or _REPORT.get("mode") == "off")
    ):
        if _REPORT.get("mode") == m:
            return dict(_REPORT)
        reason = (
            f"already active as mode={_REPORT.get('mode')}. The mode can only be set once per process. "
            f"Restart Python to change it."
        )
        if strict:
            raise ActivationError(reason)
        return dict(_REPORT, active=False, refused=True, requested={"mode": m}, reason=reason)
    if dry_run:
        return _dry_run(m, trigger)
    if _ACTIVATING:
        return {
            "active": False,
            "mode": m,
            "reason": "the optimizations are already being enabled, so this call was ignored",
        }
    return _activate_locked(m, strict, trigger, jobs)


def _dry_run(mode: str, trigger: Optional[str]) -> dict:
    base = _base(mode, trigger)
    if mode == "off":
        return dict(base, dry_run=True, reason="mode off runs the original borzoi-pytorch code, without optimizations")
    why, res, table, pins = _gates(base, mode)
    rep = dict(base, dry_run=True)
    if why:
        rep["would_refuse"] = why
    rep["instances"] = len(model_instances())
    return rep


def _disarm_autoload() -> None:
    from . import _autoload

    for f in list(sys.meta_path):
        if isinstance(f, _autoload.Finder):
            f.armed = False
            sys.meta_path.remove(f)


def _activate_locked(mode: str, strict: bool, trigger: Optional[str], jobs: Optional[int] = None) -> dict:
    global _ACTIVATING
    _ACTIVATING = True
    try:
        return _activate_body(mode, strict, trigger, jobs)
    finally:
        _ACTIVATING = False


def _activate_body(mode: str, strict: bool, trigger: Optional[str], jobs: Optional[int] = None) -> dict:
    global _REPORT
    base = _base(mode, trigger)
    base["multi"] = jobs
    if mode == "off":
        _REPORT = dict(base, reason="mode off runs the original borzoi-pytorch code, without optimizations")
        return dict(_REPORT)
    warn_of_transformers_5()
    why, res, table, pins = _gates(base, mode)
    if why:
        if trigger == "borzoi_pytorch" and pins and (other := stock_pin_check(pins)):
            _REPORT = dict(base, reason=f"{other[0]} for the optimizations")
            _report.log_fallback(_REPORT["reason"])
            return dict(_REPORT)
        if trigger == "borzoi_pytorch" and "FlashAttention-2" in why:
            why, strict = why + ". Continuing without optimizations, which only works for Borzoi models", False
        return _refuse(base, why, strict)
    instances = model_instances()
    _INSTANCES_AT_ENABLE["n"] = len(instances)
    foreign = [(m, _runner_of(m)) for m in instances if _runner_of(m) is not None]
    for m, r in foreign:
        knobs = {"numerics": getattr(r, "numerics_knob", None)}
        if knobs != dict(res.knobs):
            return _refuse(
                base,
                f"a model in this process is already optimized with the settings {knobs}, but mode {mode} uses "
                f"{dict(res.knobs)}. Restart Python to change the mode.",
                strict,
            )
    notes = list(base["notes"]) + list(res.notes)
    if instances:
        notes.append(
            f"{len(instances)} {STOCK_CLASS} model(s) already existed and will be optimized from their next call. "
            "Calls made earlier are not included in this report."
        )
    if KIT_MODULE in sys.modules:
        notes.append(f"{KIT_MODULE} was imported before the optimizations were enabled")
    # When `borzoi_pytorch` triggers activation, `strict` does not prevent falling back to upstream.
    _HOOK["strict"] = strict and trigger != "borzoi_pytorch"
    try:
        kit = import_kit(base["kit_root"], table)
        _install_hook()
    except Exception as e:  # noqa: BLE001
        _REPORT = dict(base, apply_failed=True, reason=f"could not enable the optimizations: {e!r}", notes=notes)
        if not (_HOOK["strict"] or trigger == "warm" or isinstance(e, ActivationError)):
            _REPORT["ran_original"] = True
            _report.log_fallback(_REPORT["reason"])
            return dict(_REPORT)
        _report.log_refusal(_REPORT["reason"])
        if strict:
            raise ActivationError(_REPORT["reason"]) from e
        return dict(_REPORT)
    os.environ[ENV_MODE] = mode  # Child processes autoload the same mode.
    _report.register_exit_tally(mode)
    _REPORT = dict(
        base,
        active=True,
        applied="deferred",
        components_applied=[],
        components_fallback=[],
        components_unavailable=[],
        partial=False,
        notes=notes,
        resolution=res,
        pins={"package": pins["package"], "stack": pins["stack"]},
        kit_table={k: table[k] for k in ("ARM", "LEVERS") if k in table},
        device_names=list(table["PINS"].get("device_names") or []),
        instances_at_enable=len(instances),
    )
    for m, r in foreign:
        _record_attach(m, r, trigger="adopted")
    return dict(_REPORT)


def _install_hook() -> None:
    """Wrap `Borzoi.forward` to run `apply_to` on a model at its first forward."""
    if _HOOK["installed"]:
        return
    mod = importlib.import_module(STOCK_MODULE)
    cls = getattr(mod, STOCK_CLASS)
    orig = cls.__dict__["forward"]

    def forward(self, x, *args, **kwargs):
        inst = self.__dict__.get("forward")
        if inst is not None and _runner_of(self) is not None:
            return inst(x, *args, **kwargs)
        if _REPORT is None or not _REPORT.get("active") or "_flashzoi_original" in self.__dict__:
            return orig(self, x, *args, **kwargs)
        changes = sys.modules.get(KIT_MODULE + "._changes")
        if changes is None:
            apply_to(self, trigger="forward")
        else:
            changes.attach_or_leave(self, x, lambda: apply_to(self, trigger="forward"), _not_for_the_kit)
        if "_flashzoi_original" in self.__dict__:
            return orig(self, x, *args, **kwargs)
        # Calls the kit's forward, or upstream's if the kit does not support the model.
        return self.forward(x, *args, **kwargs)

    forward.__wrapped__ = orig
    forward.__name__ = orig.__name__
    forward.__qualname__ = orig.__qualname__
    forward.__doc__ = orig.__doc__
    cls.forward = forward
    _HOOK.update(installed=True, original=orig, owner=cls)


def _uninstall_hook() -> None:
    if _HOOK["installed"] and _HOOK["owner"] is not None:
        _HOOK["owner"].forward = _HOOK["original"]
        _HOOK.update(installed=False, original=None, owner=None)


def _record_attach(model, runner, trigger: str) -> dict:
    global _REPORT
    kit = sys.modules[KIT_MODULE]
    apply_s = dict(getattr(runner, "apply_s", {}) or {})
    rec = {
        "model_index": len(_ATTACHED),
        "trigger": trigger,
        "device_name": getattr(runner, "device_name", None),
        "components_applied": sorted(getattr(runner, "levers", ())),
        "components_fallback": [],
        "knobs": {"numerics": getattr(runner, "numerics_knob", None)},
        "numerics": getattr(runner, "numerics_knob", None),
        "route_class": getattr(runner, "route_class", None),
        "class_label": getattr(runner, "class_label", None),
        "apply_s": apply_s,
        "apply_line": getattr(runner, "apply_line", None),
        "describe": kit.describe(getattr(runner, "levers", kit.ALL)),
        "served_surfaces": list(getattr(runner, "served_surfaces", []) or []),
        "helper_route": getattr(runner, "_helper_route", None),
        "_runner": runner,
    }
    _ATTACHED[id(model)] = rec
    _RUNNERS.append(runner)
    _MODELS.append(model)
    models = list(_REPORT.get("models") or []) + [
        {
            k: rec[k]
            for k in (
                "model_index", "trigger", "device_name", "components_applied", "components_fallback", "knobs",
                "numerics", "route_class", "class_label",
            )
        }
    ]
    _REPORT = dict(
        _REPORT,
        applied="attached",
        models=models,
        components_applied=rec["components_applied"],
        components_fallback=[],
        partial=False,
        numerics=rec["numerics"],
        route_class=rec["route_class"],
        class_label=rec["class_label"],
    )
    _report.log_activation(_REPORT)
    return _public_record(rec)


def _public_record(rec: dict) -> dict:
    return {k: v for k, v in rec.items() if not k.startswith("_")}


def _with_runners(function):
    """Hold a script's models only while the function runs, so that deleting one frees its GPU memory."""

    @functools.wraps(function)
    def call(*args, **kwargs):
        with _RECORDS_LOCK:
            # Free dropped models before attaching another. The four replicates skip this collection.
            if function.__name__ == "apply_to" and len(_ATTACHED) >= 4:
                model = args[0] if args else kwargs.get("model")
                if getattr(_ATTACHED.get(id(model), {}).get("_weak", list)(), "model", None) is not model:
                    gc.collect()
            for key, rec in list(_ATTACHED.items()):
                if ref := rec.pop("_weak", None):
                    if (runner := ref()) is None:
                        del _ATTACHED[key]
                    else:
                        rec["_runner"] = runner
                        _RUNNERS.append(runner)
            try:
                return function(*args, **kwargs)
            finally:
                for rec in _ATTACHED.values():
                    if not rec["trigger"].rstrip(")").endswith(("pred", "warm")) and (
                        runner := rec.pop("_runner", None)
                    ):
                        rec["_weak"] = weakref.ref(runner)
                        _RUNNERS.remove(runner)
                        _MODELS[:] = [model for model in _MODELS if model is not runner.model]

    return call


@_with_runners
def apply_to(model, trigger: str = "explicit") -> dict:
    """Attach the kit to `model` if it is supported, and return a record."""
    global _REPORT
    if _REPORT is None or not _REPORT.get("active"):
        raise ActivationError("no mode is active. Call flashzoi_opt.enable(mode) first.")
    prev = _ATTACHED.get(id(model))
    if prev is not None and not _detached(model):
        return _public_record(prev)
    r = _runner_of(model)
    if r is not None and prev is None:
        return _record_attach(model, r, trigger="adopted")
    aside = _not_for_the_kit(model)
    if aside is not None:
        return _step_aside(model, aside)
    kit = sys.modules[KIT_MODULE]
    res = _REPORT.get("resolution")
    kwargs = dict(getattr(res, "constructor_kwargs", None) or {})
    try:
        runner = kit.KitRunner(model, **kwargs)
        runner.strict = _HOOK["strict"] or trigger == "warm"
    except Exception as e:  # noqa: BLE001
        reason = f"the optimizations failed to start ({type(e).__name__}: {str(e)[:300]})"
        restored = _runner_of(model) is None and all(
            str(p.dtype) == "torch.float32" for p in getattr(model, "parameters", list)()
        )
        if restored and trigger in ("forward", "pred") and not _HOOK["strict"]:
            model._flashzoi_original = True
            _REPORT = dict(
                _REPORT, reason=reason, partial=True, components_fallback=list(_REPORT["components_planned"])
            )
            _report.log_fallback(reason)
            return {
                "model_index": None,
                "trigger": "aside",
                "aside": reason,
                "components_applied": [],
                "components_fallback": [],
            }
        reason += f", so mode {_REPORT.get('mode')} cannot run"
        _REPORT = dict(_REPORT, apply_failed=True, active=False, reason=reason)
        _report.log_refusal(reason)
        raise ActivationError(reason) from e
    if prev is not None:  # Re-attach after the kit detached itself, e.g. after `.to()`.
        old = prev.get("_runner")
        if old in _RUNNERS:
            _RUNNERS[_RUNNERS.index(old)] = runner
        else:
            _RUNNERS.append(runner)
        prev.update(
            _runner=runner,
            trigger=f"re-attached ({trigger})",
            apply_line=getattr(runner, "apply_line", None),
            served_surfaces=list(getattr(runner, "served_surfaces", []) or []),
        )
        return _public_record(prev)
    return _record_attach(model, runner, trigger)


def _detached(model) -> bool:
    """Return True if the kit detached itself from this model."""
    r = (_ATTACHED.get(id(model)) or {}).get("_runner")
    return r is not None and getattr(r, "detached", None) is not None and "forward" not in model.__dict__


def _not_for_the_kit(model):
    """Return why the kit cannot support this model, or None.

    The kit needs a CUDA model with float32 parameters.
    """
    dev = _model_device(model)
    if dev is None or getattr(dev, "type", None) != "cuda":
        return f"it is on device {dev}, not on a CUDA GPU"
    dt = _model_dtype(model)
    if dt is not None and str(dt) != "torch.float32":
        return f"its parameters are {dt}, not float32"
    return None


def _model_dtype(model):
    try:
        return next(model.parameters()).dtype
    except (StopIteration, AttributeError, TypeError):
        return None


_ASIDE: dict = {}


def _step_aside(model, reason: str) -> dict:
    """Use upstream's forward for a model the kit does not support."""
    import types

    orig = _HOOK.get("original")
    if orig is None:
        mod = importlib.import_module(STOCK_MODULE)
        orig = getattr(mod, STOCK_CLASS).__dict__["forward"]
        orig = getattr(orig, "__wrapped__", orig)
    model.forward = types.MethodType(orig, model)
    _watch_moves(model)
    if _ASIDE.get(id(model)) != reason:
        _ASIDE[id(model)] = reason
        _report.log_aside(len(_ASIDE) - 1, reason)
    return {
        "model_index": None,
        "trigger": "aside",
        "aside": reason,
        "components_applied": [],
        "components_fallback": [],
    }


def _watch_moves(model) -> None:
    """Wrap `.to()` and similar methods so the next forward retries attaching the kit."""

    def _wrapped(name):
        def f(*a, **k):
            for n_ in ("forward",) + _MOVE_NAMES:
                model.__dict__.pop(n_, None)
            _ASIDE.pop(id(model), None)
            return getattr(type(model), name)(model, *a, **k)

        return f

    for n in _MOVE_NAMES:
        if callable(getattr(type(model), n, None)):
            object.__setattr__(model, n, _wrapped(n))


_MOVE_NAMES = (
    "to", "cuda", "cpu", "half", "float", "bfloat16", "double", "type", "_apply", "__reduce_ex__",
    "_replicate_for_data_parallel",
)


@_with_runners
def runners() -> list:
    return list(_RUNNERS)


PARTIAL_DETECTION = (
    "After the run, each model's call counts are checked. Any optimization in components_planned "
    "that cannot be confirmed to have run "
    "is listed in components_fallback."
)
HELPER_MODULE = "flashzoi_engines.flashzoi.predict_tracks_fast"
PINNED_LANDINGS = ("direct", "pool", "staging")
_HELPER_CALLS: dict = {}
STAMP_READ = "_flashzoi_opt_read"  # Key that marks `predict_tracks_fast.LAST_CALL` as already counted.


def note_helper_call() -> dict:
    """Record which code path the last prediction took and return a copy of LAST_CALL."""
    m = sys.modules.get(HELPER_MODULE)
    lc = getattr(m, "LAST_CALL", None) if m is not None else None
    if lc is None:
        key = "no stamp"
    elif lc.get("landing_ran") == "stock (cpu)":
        # Check this first, since the fallback to upstream doesn't clear STAMP_READ.
        key = "stock (cpu)"
    elif lc.get(STAMP_READ):
        key = "stale stamp"
    else:
        key = lc.get("landing_ran") or "unstamped"
        lc[STAMP_READ] = True
    _HELPER_CALLS[key] = _HELPER_CALLS.get(key, 0) + 1
    return {k: v for k, v in (lc or {}).items() if k != STAMP_READ}


def helper_pinned_evidence(counts: dict, runner=None) -> tuple:
    n = int(counts.get("predict_calls") or 0)
    n_dev = int(counts.get("predict_device_calls") or 0)
    if _HELPER_CALLS:
        pinned = sum(v for k, v in _HELPER_CALLS.items() if k in PINNED_LANDINGS)
        other = sum(v for k, v in _HELPER_CALLS.items() if k not in PINNED_LANDINGS)
        ok = n > 0 and n_dev == n and pinned == n and other == 0
        return ok, (
            f"copies to the CPU by {HELPER_MODULE}: {dict(sorted(_HELPER_CALLS.items()))}, model calls: {n} "
            f"({n_dev} with output on the GPU), pinned memory used in every call: {ok}"
        )
    m = sys.modules.get(HELPER_MODULE)
    last = dict(getattr(m, "LAST_CALL", None) or {}) if m is not None else {}
    route = str(getattr(runner, "_helper_route", "") or "")
    routed = route.startswith(STOCK_HELPER_MODULE + ".predict_tracks -> helper")
    ok = n > 0 and n_dev == n and routed and last.get("landing_ran") in PINNED_LANDINGS
    return ok, (
        f"only the last copy to the CPU was checked. predict_tracks optimized: {routed} "
        f"({route or 'unknown'}), model calls: {n} ({n_dev} with output on the GPU), last copy: "
        f"{last.get('landing_ran')!r}, pinned memory used: {ok}"
    )


@_with_runners
def settle() -> dict:
    """Record which planned optimizations did not take effect and return the report."""
    global _REPORT
    if _REPORT is None or not _RUNNERS:
        return status()
    models = []
    union_fb = set()
    planned = list(_REPORT.get("components_planned") or [])
    for i, r in enumerate(_RUNNERS):
        try:
            eff = r.effective_flags()
        except Exception as e:  # noqa: BLE001
            eff = {"error": repr(e)}
        try:
            counts = r.all_counts()
        except Exception as e:  # noqa: BLE001
            counts = {"error": repr(e)}
        pinned_evidence = None
        if "pinned" in planned and "error" not in eff and not eff.get("pinned"):
            ok, pinned_evidence = helper_pinned_evidence(counts if "error" not in counts else {}, r)
            eff = dict(eff, pinned=ok)
        requested = list(planned) + [k for k in eff if k != "error" and k not in planned]
        fb = sorted(k for k in requested if not eff.get(k))
        union_fb |= set(fb)
        try:
            jit = r.jit_after_job()
        except Exception as e:  # noqa: BLE001
            jit = {"error": repr(e)}
        m = dict((_REPORT.get("models") or [{}])[i] if i < len(_REPORT.get("models") or []) else {"model_index": i})
        m.update(
            effective_flags=eff,
            components_fallback=fb,
            counts=counts,
            jit_after_job=jit,
            apply_s=dict(getattr(r, "apply_s", {}) or {}),
            pinned_evidence=pinned_evidence,
        )
        models.append(m)
    _REPORT = dict(
        _REPORT,
        models=models,
        components_fallback=sorted(union_fb),
        components_unavailable=sorted(union_fb),
        partial=bool(union_fb),
        components_applied=[lv for lv in planned if lv not in union_fb],
        partial_detection=PARTIAL_DETECTION,
    )
    return dict(_REPORT)


@_with_runners
def remove() -> dict:
    """Remove the kit from attached models and restore `Borzoi.forward`."""
    global _REPORT
    out = {}
    if _RUNNERS:
        kit = sys.modules[KIT_MODULE]
        out = kit.remove(list(_RUNNERS))
    _RUNNERS.clear()
    _ATTACHED.clear()
    _MODELS.clear()
    _ASIDE.clear()
    _HELPER_CALLS.clear()
    _uninstall_hook()
    if _REPORT is not None:
        _REPORT = dict(_REPORT, active=False, applied="removed", reason="the optimizations were removed", remove=out)
    return out
