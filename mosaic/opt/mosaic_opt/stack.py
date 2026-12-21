"""Activate a mode in the current process after checking pins, kit files and the GPU.

Activation is rejected once a Boltz2 model exists, or in `exact` mode once the JAX backend is initialized.
"""

import filecmp
import functools
import importlib
import importlib.machinery
import importlib.util
import json
import os
import sys
import weakref
from typing import Dict, List, Optional, Tuple

from opt_core.oom import is_oom

from . import ActivationError, __version__
from . import report as _report
from .inputs import features_state
from .modes import (
    AUTOTUNE_FILENAME,
    DRIVER_ONLY,
    KIT_MODES,
    MODES,
    describe_line,
    install_levers_of,
    p1_form,
    resolve,
    unknown_mode_message,
)
from .registry import CALL_SITE, IN_PROCESS, KIT_FAST_DIR, LEVERS

ENV_MODE, ENV_FORCE, ENV_HOME, ENV_KIT = "MOSAIC_OPT", "MOSAIC_OPT_FORCE", "MOSAIC_OPT_HOME", "MOSAIC_OPT_KIT"
ENV_CACHE_ROOT, ENV_CACHE_DIR = "MOSAIC_OPT_CACHE_ROOT", "MOSAIC_OPT_CACHE_DIR"
ENV_TREE = "MODEL_OPT"
ENV_TARGET_GPU = "MODEL_OPT_TARGET_GPU"
LIBRARY_CACHE_ENV = "MOSAIC_CACHE_DIR"
PACKAGE_ENV = (ENV_MODE, ENV_FORCE, ENV_CACHE_DIR)
PATH_ENV = (ENV_HOME, ENV_KIT, ENV_CACHE_ROOT)
CHECK_PINS_RELPATH = os.path.join("stock", "check_pins.py")
KIT_MARKER = os.path.join("tools", "public_design_run.py")
PINS_RELPATH = os.path.join("stock", "PINS.json")
UPSTREAM_DISTS = ("mosaic", "joltz", "boltz")
STACK_DISTS = ("jax", "jaxlib", "jax-cuda12-plugin", "jax-cuda12-pjrt", "equinox", "torch", "numpy")
CAMPAIGN_DIRNAME = "campaign"
P1_ASIDE_REASON = "MOSAIC_OPT_CACHE_ROOT unset"
WEIGHTS_RELPATH = os.path.join("boltz", "boltz2_conf.ckpt")
LOG = _report.PREFIX

MODEL_MODULE = "mosaic.models.boltz2"
MODEL_CLASS = "Boltz2"
_INSTANCES: dict = {"state": None, "finder": None}
_REPORT: Optional[dict] = None
_ACTIVATING = False


def tree_home() -> str:
    """Return the mosaic/ directory from MOSAIC_OPT_HOME, MODEL_OPT or the package location."""
    for var in (ENV_HOME, ENV_TREE):
        v = os.environ.get(var)
        # MODEL_OPT may point at another kit.
        if v and not (os.path.isfile(f"{v}/run.sh") and not os.path.isdir(f"{v}/opt/mosaic_opt")):
            if not os.path.isfile(os.path.join(v, PINS_RELPATH)):
                raise FileNotFoundError(
                    f"{var}={v} is not this repository's mosaic/ directory ({PINS_RELPATH} not found)"
                )
            return os.path.abspath(v)
    here = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
    if os.path.isfile(os.path.join(here, PINS_RELPATH)):
        return here
    raise FileNotFoundError(
        f"could not find the repository's mosaic/ directory from {__file__}. Install with `pip install -e "
        f"mosaic/opt`, or set {ENV_HOME} or {ENV_TREE} to that directory."
    )


def kit_home() -> str:
    """Return the kit directory: MOSAIC_OPT_KIT, else this package's directory."""
    v = os.environ.get(ENV_KIT)
    here = os.path.abspath(v) if v else os.path.dirname(os.path.abspath(__file__))
    if not os.path.isfile(os.path.join(here, KIT_MARKER)):
        raise FileNotFoundError(f"{ENV_KIT + '=' + v if v else here} holds no {KIT_MARKER}")
    return here


def kit_file(rel: str) -> str:
    return os.path.join(kit_home(), rel)


def opt_home() -> str:
    return os.path.join(tree_home(), "opt")


def core_pin_path() -> str:
    return os.path.join(opt_home(), "pyproject.toml")


def pins_path() -> str:
    return os.path.join(tree_home(), PINS_RELPATH)


@functools.lru_cache(maxsize=1)
def pins() -> dict:
    with open(pins_path(), "r", encoding="utf-8") as fh:
        return json.load(fh)


def stock_env_absent(p: Optional[dict] = None) -> List[str]:
    p = p or pins()
    return list((p.get("stock_environment") or {}).get("must_be_absent_prefixes") or [])


def stock_env_exceptions(p: Optional[dict] = None) -> List[str]:
    p = p or pins()
    return list((p.get("stock_environment") or {}).get("allowed_exceptions") or [])


def _check_pins_module():
    path = os.path.join(tree_home(), CHECK_PINS_RELPATH)
    spec = importlib.util.spec_from_file_location("mosaic_opt._check_pins", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _dist_version(name: str) -> Optional[str]:
    from opt_core.gates import dist_version

    return dist_version(name)


def upstream_versions() -> Dict[str, Optional[str]]:
    out = {name: _dist_version(name) for name in UPSTREAM_DISTS}
    out.update({name: _dist_version(name) for name in STACK_DISTS})
    return out


def pins_gate(p: dict, force: bool = False) -> Tuple[bool, Dict[str, dict], Optional[str]]:
    """Check that the upstream packages are at their pinned commits.

    MOSAIC_OPT_FORCE=1 turns a mismatch into a warning.
    """
    try:
        cp = _check_pins_module()
        bad, detail = cp.check(p.get("upstream") or {})
    except Exception as e:  # noqa: BLE001
        return False, {}, f"could not check the package versions ({CHECK_PINS_RELPATH}: {e!r})"
    if bad and not force:
        return (
            False,
            detail,
            "a required package is missing or at the wrong commit: "
            + "; ".join(bad)
            + f". Set {ENV_FORCE}=1 to run anyway.",
        )
    if bad:
        sys.stderr.write(f"{_report.PREFIX} WARNING: {'; '.join(bad)}. Continuing because {ENV_FORCE} is set.\n")
    return True, detail, None


def forced_word(detail) -> Optional[str]:
    """Return a label naming the upstream packages not at their pinned commits, or None."""
    off = sorted(n for n, d in (detail or {}).items() if isinstance(d, dict) and d.get("pinned") is False)
    return f"upstream_pins({','.join(off)})" if off else None


def forced_note(word: str) -> str:
    return f"forced={word}: running with unsupported versions of these packages because {ENV_FORCE} is set"


def version_gate(p: dict, force: bool = False) -> Tuple[bool, Dict[str, dict], Optional[str]]:
    """Compare installed versions to the kit's pins, returning a note rather than an error."""
    want = {k: (p.get("pins") or {}).get(k) for k in (p.get("pins_asserted_by_kit") or [])}
    detail, bad = {}, []
    for name, v in want.items():
        got = _dist_version(name)
        detail[name] = {"want": v, "got": got, "ok": got == v}
        if got != v:
            bad.append(f"{name} {got or 'not installed'} (expected {v})")
    if bad:
        return True, detail, "the installed versions differ from the tested ones: " + "; ".join(bad)
    return True, detail, None


def installed_mosaic_dir(modules=None) -> Optional[str]:
    """Locate the installed `mosaic` package without importing it or triggering the kit's import hook."""
    modules = sys.modules if modules is None else modules
    m = modules.get("mosaic")
    if m is not None and getattr(m, "__path__", None):
        return os.path.abspath(list(m.__path__)[0])
    spec = importlib.machinery.PathFinder.find_spec("mosaic")
    if spec is None or not spec.submodule_search_locations:
        return None
    return os.path.abspath(list(spec.submodule_search_locations)[0])


@functools.cache
def _warn_of_old_copy(path: str) -> None:
    _report.log(
        f"{_report.PREFIX} WARNING: the installed {path} differs from the kit's file. Run `bash run.sh "
        "install` to overwrite it."
    )


def installed_fast_check(kit: Optional[str] = None, mosaic_dir: Optional[str] = None) -> dict:
    kit = kit or kit_home()
    src = os.path.join(kit, KIT_FAST_DIR)
    md = installed_mosaic_dir() if mosaic_dir is None else mosaic_dir
    fast = os.path.join(md, "fast") if md else None
    installed = bool(fast and os.path.isdir(fast))
    out = {
        "mosaic_dir": md,
        "path": fast if installed else None,
        "installed": installed,
        "kit_files": os.path.join(kit, KIT_FAST_DIR),
        "files": {},
        "extra": [],
        "clean": True,
    }
    if not installed:
        return out
    for fn in ["__init__.py"]:
        got = os.path.join(fast, fn)
        if not os.path.isfile(got):
            out["files"][fn] = "absent"
            out["clean"] = False
        else:
            out["files"][fn] = "present"
            if not filecmp.cmp(os.path.join(src, fn), got, shallow=False):
                _warn_of_old_copy(got)
    out["extra"] = sorted(f for f in os.listdir(fast) if f.endswith(".py") and f not in os.listdir(src))
    return out


def installed_fast_label(fc: Optional[dict]) -> str:
    if not fc:
        return "unknown"
    if not fc.get("installed"):
        return "not-installed"
    if fc.get("clean"):
        return f"kit-bytes{('+' + str(len(fc['extra'])) + 'extra') if fc.get('extra') else ''}@{fc.get('path')}"
    bad = [k for k, v in (fc.get("files") or {}).items() if v == "absent"]
    return f"ABSENT({','.join(bad)})@{fc.get('path')}"


def installed_fast_refusal(fc: dict) -> str:
    return (
        f"the installed mosaic/fast does not match this version of mosaic_opt: {installed_fast_label(fc)}. "
        "Run `bash run.sh install`."
    )


GPU_KEYS = ("name", "cc", "sm", "memory_mib", "probe")


def nvidia_smi_probe() -> dict:
    """Return GPU 0's name, compute capability and memory from nvidia-smi."""
    from opt_core.gates import nvidia_smi_probe as core_probe

    return core_probe(keys=GPU_KEYS)


def gpu_identity() -> dict:
    return nvidia_smi_probe()


def target_gpu_note(gpu: dict) -> Optional[str]:
    """Return a note if MODEL_OPT_TARGET_GPU does not match the visible GPU."""
    tg = os.environ.get(ENV_TARGET_GPU)
    name = gpu.get("name") or ""
    if not tg or not name:
        return None
    if tg.lower() not in name.lower():
        return f"{ENV_TARGET_GPU}={tg} but this GPU is {name}. A cache built on another type of GPU can't be reused"
    return None


WEIGHTS_MISSING_MARKER = "boltz2_conf.ckpt absent"  # `cmd_warm` ignores dry-run errors that contain this substring.


def data_path_gate(env: Optional[dict] = None) -> Tuple[Optional[str], List[str]]:
    """Return an error unless the Boltz-2 checkpoint is staged in MOSAIC_CACHE_DIR.

    Boltz has no offline switch, so a missing checkpoint would be downloaded.
    """
    env = os.environ if env is None else env
    notes: List[str] = []
    root = env.get(LIBRARY_CACHE_ENV)
    if root and not os.path.isdir(root):
        return (
            f"{LIBRARY_CACHE_ENV}={root} does not exist. Set it to the directory that contains {WEIGHTS_RELPATH}."
        ), notes
    if not root:
        return (
            f"{LIBRARY_CACHE_ENV} is not set. Set it to the directory that contains {WEIGHTS_RELPATH}. "
            "To download the weights, run `bash run.sh install --weights DIR`."
        ), notes
    elif not os.path.isfile(os.path.join(root, WEIGHTS_RELPATH)):
        return (
            f"{WEIGHTS_MISSING_MARKER} (expected at {os.path.join(root, WEIGHTS_RELPATH)}). Download the weights with "
            "`bash run.sh install --weights DIR`."
        ), notes
    return None, notes


def turn_off_xla_rematerialization(environ) -> None:
    """Add rematerialization to the disabled HLO passes in XLA_FLAGS.

    Leave XLA_FLAGS unchanged when it names a flag file instead of listing flags, or sets an empty
    --xla_disable_hlo_passes=, which lets a model that barely fits keep that pass.
    """
    flag, flags = "--xla_disable_hlo_passes=", environ.get("XLA_FLAGS", "").strip()
    if flag in flags.split():
        from .report import PREFIX, log

        log(
            f"{PREFIX} WARNING: {flag} keeps XLA's rematerialization on, which can give wrong "
            "numbers if memory is tight."
        )
    elif flags[:1] in ("", "-") and not any(
        word.startswith(flag) and "rematerialization" in word for word in flags.split()
    ):
        environ["XLA_FLAGS"] = (
            flags.replace(flag, f"{flag}rematerialization,")
            if flag in flags
            else f"{flags} {flag}rematerialization".lstrip()
        )


def absolute(path: str) -> str:
    """Make `path` absolute, since the driver runs in another directory."""
    return path if os.path.isabs(path) else os.path.join(os.getcwd(), path)


def cache_root(env: Optional[dict] = None) -> Optional[str]:
    env = os.environ if env is None else env
    return absolute(env[ENV_CACHE_ROOT]) if env.get(ENV_CACHE_ROOT) else None


def p1_state(cache_dir: Optional[str], form: str = "pinned") -> dict:
    if not cache_dir:
        return {
            "cache_dir": None,
            "exists": False,
            "autotune_file": None,
            "autotune_present": False,
            "n_cache_entries": 0,
            "autotune": None,
            "form": form,
        }
    pcc = p1_lever()
    af = pcc.autotune_file_of(cache_dir)
    present = os.path.isfile(af)
    ident = pcc.identity_key(cache_dir, af)
    return {
        "cache_dir": cache_dir,
        "exists": os.path.isdir(cache_dir),
        "autotune_file": af,
        "autotune_present": present,
        "n_cache_entries": ident["n_cache_entries"],
        "autotune": ("load" if present else "dump") if form == "pinned" else "off",
        "form": form,
    }


def p1_lever():
    from opt_core.jax_design import pcc

    return pcc


def backend_initialised() -> Tuple[bool, str]:
    """Return whether the JAX backend is initialized, with a reason."""
    jax = sys.modules.get("jax")
    if jax is None:
        return False, "jax not imported"
    if p1_lever().backend_initialized(jax) is True:
        return True, "jax backend initialised"
    return False, "jax imported, no backend yet"


def kit_levers_applied() -> List[str]:
    """Describe any compilation cache (P1) settings already in effect in this process."""
    why = p1_lever().already_enabled()
    return [f"P1 ({why})"] if why else []


def _model_class():
    mod = sys.modules.get(MODEL_MODULE)
    cls = getattr(mod, MODEL_CLASS, None) if mod is not None else None
    return cls if isinstance(cls, type) else None


def jax_start_variables() -> Dict[str, str]:
    """Return the variables that set JAX's GPUs, memory pool and XLA flags at startup."""
    return {
        k: v
        for k, v in os.environ.items()
        if k.startswith(("CUDA_VISIBLE_DEVICES", "XLA_FLAGS", "XLA_PYTHON_CLIENT_", "XLA_CLIENT_"))
    }


def warn_of_late_variables() -> None:
    """Warn if JAX startup variables changed after this mode started JAX."""
    then = (_REPORT or {}).get("jax_started_with")
    if then is not None and (late := sorted({k for k, _ in then.items() ^ jax_start_variables().items()})):
        _report.log(
            f"{_report.PREFIX} WARNING: this process ignores the change to {', '.join(late)}, because "
            f"mode {_REPORT['mode']} had already started JAX. Make the change before importing mosaic or "
            "calling mosaic_opt.enable()."
        )


def _count_instances_of(cls, seed_from_gc: bool = False) -> bool:
    """Wrap `cls.__init__` to keep weak references to new instances."""
    state = _INSTANCES["state"]
    if state is not None and state["cls"] is cls and state["wrapped"]:
        return True
    refs: list = []
    state = {"cls": cls, "wrapped": False, "built": 0, "refs": refs, "weakref": True}

    def record(obj) -> None:
        try:
            refs.append(weakref.ref(obj))
        except TypeError:  # Type doesn't support weakrefs, so `instance_check` scans gc instead.
            state["weakref"] = False

    if seed_from_gc:
        import gc

        for o in gc.get_objects():
            if isinstance(o, cls):
                record(o)
    orig_init = cls.__init__

    @functools.wraps(orig_init)
    def __init__(self, *a, **kw):
        warn_of_late_variables()
        state["built"] += 1
        result = orig_init(self, *a, **kw)
        record(self)
        return result

    try:
        cls.__init__ = __init__
    except (TypeError, AttributeError):
        _INSTANCES["state"] = state
        return False
    state["wrapped"] = True
    _INSTANCES["state"] = state
    return True


class _ModelClassFinder:
    """Import hook that wraps the model constructor once its module loads, then removes itself."""

    def __init__(self):
        self.armed = True

    def find_spec(self, fullname, path=None, target=None):
        if not self.armed or fullname != MODEL_MODULE:
            return None
        spec = None
        for finder in sys.meta_path:
            if finder is self:
                continue
            try:
                spec = finder.find_spec(fullname, path, target)
            except Exception:
                spec = None
            if spec is not None:
                break
        if spec is None or spec.loader is None:
            return None
        self.armed = False
        orig = spec.loader.exec_module

        def exec_module(module, _orig=orig):
            _orig(module)
            self.remove()
            cls = getattr(module, MODEL_CLASS, None)
            if isinstance(cls, type):
                _count_instances_of(cls)

        spec.loader.exec_module = exec_module
        return spec

    def remove(self) -> None:
        try:
            sys.meta_path.remove(self)
        except ValueError:
            pass


def register_instance_counter() -> dict:
    """Start counting Boltz2 instances, now or once their module is imported."""
    cls = _model_class()
    if cls is not None:
        _count_instances_of(cls, seed_from_gc=True)
    elif _INSTANCES["finder"] is None or _INSTANCES["finder"] not in sys.meta_path:
        f = _ModelClassFinder()
        sys.meta_path.insert(0, f)
        _INSTANCES["finder"] = f
    return instance_check()


def instance_check() -> dict:
    """Return how many Boltz2 instances exist and how that was determined."""
    cls = _model_class()
    if cls is None:
        return {"n": 0, "method": "none", "built": 0}
    st = _INSTANCES["state"]
    same = st is not None and st["cls"] is cls
    if same and st["wrapped"] and st["weakref"]:
        st["refs"][:] = [r for r in st["refs"] if r() is not None]
        return {"n": len(st["refs"]), "method": "counted", "built": st["built"]}
    import gc

    return {
        "n": sum(1 for o in gc.get_objects() if isinstance(o, cls)),
        "method": "gc",
        "built": st["built"] if same else 0,
    }


def model_instances() -> int:
    return instance_check()["n"]


def status() -> dict:
    if _REPORT is None:
        return {"active": False, "reason": "mosaic_opt.enable() has not run in this process"}
    return dict(_REPORT)


CALL_SITE_REASON = "the faster weight load and the saved features are used only by `mosaic-opt design`"


def _base(mode: str, trigger: Optional[str]) -> dict:
    return {
        "active": False,
        "mode": mode,
        "route": None,
        "levers_applied": [],
        "levers_unavailable": [],
        "partial": False,
        "p1": {},
        "gpu": None,
        "upstream": upstream_versions(),
        "package_version": __version__,
        "trigger": trigger,
        "pid": os.getpid(),
    }


def _gates(base: dict, force: bool) -> Tuple[Optional[str], Optional[dict]]:
    """Run the pre-activation checks and return (error or None, pins)."""
    from . import core_gate

    core = core_gate()
    base["core"] = dict(core["installed"], ok=True, pinned=core["pinned"])
    try:
        kit = kit_home()
    except FileNotFoundError as e:
        return str(e), None
    base["kit_home"] = kit
    if not os.path.isfile(pins_path()):
        return f"file not found: {pins_path()}", None
    p = pins()
    ok, detail, why = pins_gate(p, force=force)
    base["pins"] = detail
    if not ok:
        return why, p
    _ok, vdetail, vnote = version_gate(p)
    base["stack_pins"] = vdetail
    base["gate_notes"] = [vnote] if vnote else []
    base["forced"] = forced_word(detail) if force else None
    if base["forced"]:
        base["gate_notes"].append(forced_note(base["forced"]))
    fc = installed_fast_check(kit)
    base["kit_install"] = fc
    if not fc["clean"]:
        return installed_fast_refusal(fc), p
    if fc.get("extra"):
        base["gate_notes"].append(f"{fc.get('path')} has {len(fc['extra'])} unused file(s): {','.join(fc['extra'])}")
    gpu = gpu_identity()
    base["gpu"] = gpu
    if not gpu.get("name"):
        return f"no GPU visible ({gpu.get('probe')}). This mode requires an NVIDIA GPU.", p
    return None, p


def levers_off() -> Tuple[str, ...]:
    """Return optimizations disabled by MODEL_OPT_LEVERS_OFF, rejecting unknown ids."""
    from . import levers as _levers

    try:
        return _levers.levers_off()
    except _levers.LeverError as e:
        raise ActivationError(str(e)) from None


def mode_needs(mode: str, off: Tuple[str, ...] = ()) -> dict:
    """Summarize what running `mode` needs, excluding optimizations in `off`."""
    lv = [l for l in KIT_MODES[mode]["levers"] if l not in off]
    form = p1_form(mode) if any(LEVERS[l].route == "env" for l in lv) else None
    return {
        "p1": form is not None,
        "p1_form": form,
        "populate": KIT_MODES[mode].get("populate") if form == "pinned" else None,
        "features": any("$F1" in (LEVERS[l].flag or "") for l in lv),
        "per_step": [l for l in install_levers_of(mode) if l not in off],
        "flag_levers": [l for l in lv if LEVERS[l].route == "flag"],
        "levers_off": [l for l in KIT_MODES[mode]["levers"] if l in off],
    }


def _creatable(d: str) -> bool:
    """Return whether `d` could be created, judged by its nearest existing ancestor."""
    parent = os.path.dirname(os.path.abspath(d))
    while parent and not os.path.isdir(parent):
        nxt = os.path.dirname(parent)
        if nxt == parent:
            break
        parent = nxt
    return os.access(parent or ".", os.W_OK)


def transparent_dir_unusable(d: str) -> Optional[str]:
    """Create the compilation cache directory if needed, returning an error message on failure.

    An existing directory counts as usable even if it isn't writable.
    """
    if os.path.isdir(d):
        return None
    try:
        os.makedirs(d, exist_ok=True)
        return None
    except OSError as e:
        return f"{ENV_CACHE_ROOT} not writable ({e.strerror or type(e).__name__}: {d})"


def _p1_dir_for(
    cache_dir: Optional[str], form: str = "pinned", mode: Optional[str] = None
) -> Tuple[Optional[str], Optional[str]]:
    """Return (cache directory, None), or (None, the reason why no cache can be used)."""
    d = cache_dir or os.environ.get(ENV_CACHE_DIR)
    if not d:
        root = cache_root()
        if not root:
            return None, P1_ASIDE_REASON
        d = os.path.join(root, CAMPAIGN_DIRNAME if form == "pinned" else f"{CAMPAIGN_DIRNAME}_{mode}")
    d = os.path.abspath(d)
    if form == "transparent":
        why_aside = transparent_dir_unusable(d)
        if why_aside:
            return None, why_aside
    elif os.path.isdir(d) and not os.access(d, os.W_OK) and not p1_state(d)["autotune_present"]:
        return None, f"{d} is not writable, and has no saved autotuning results"
    return d, None


def activate(
    mode: str,
    cache_dir: Optional[str] = None,
    strict: bool = False,
    trigger: Optional[str] = None,
    dry_run: bool = False,
    shape=None,
) -> dict:
    """Apply `mode` once per process and return the activation report."""
    mode = (mode or "").strip().lower()
    if mode not in MODES:
        raise ValueError(unknown_mode_message(mode))
    if not dry_run:
        _disarm_autoload()
    if _REPORT is not None and not dry_run:
        if _REPORT.get("mode") == mode:
            if not _REPORT.get("active") and mode != "off":
                if strict:
                    raise ActivationError(_REPORT.get("reason") or "not active")
                _report.log(
                    f"{_report.PREFIX} NOT ACTIVE: mode {mode} already failed to start in this process. Restart the "
                    f"process to try again. The reason was: {_REPORT.get('reason')}"
                )
            return dict(_REPORT)
        reason = (
            f"mode {_REPORT.get('mode')} was already selected in this process. Restart the process to change modes."
        )
        if strict:
            raise ActivationError(reason)
        if mode != (now := _REPORT["mode"] if _REPORT.get("active") else "off"):
            _report.log(
                f"{_report.PREFIX} NOT ACTIVE: cannot switch to mode {mode}, so this process stays in mode {now}. "
                "Restart it to change modes."
            )
        return dict(_REPORT, active=False, refused=True, requested={"mode": mode}, reason=reason)
    if dry_run:
        return _dry_run(mode, strict, cache_dir=cache_dir, shape=shape)
    if _ACTIVATING:
        return {"active": False, "mode": mode, "reason": "activation already under way (re-entrant call ignored)"}
    return _activate_locked(mode, cache_dir, strict, trigger)


def _disarm_autoload() -> None:
    from . import _autoload

    _autoload.disarm()


def _activate_locked(mode: str, cache_dir: Optional[str], strict: bool, trigger: Optional[str]) -> dict:
    global _ACTIVATING
    _ACTIVATING = True
    try:
        return _activate_body(mode, cache_dir, strict, trigger)
    finally:
        _ACTIVATING = False


def _activate_body(mode: str, cache_dir: Optional[str], strict: bool, trigger: Optional[str]) -> dict:
    global _REPORT
    base = _base(mode, trigger)
    base["route"] = "in-process"
    if mode == "off":
        _REPORT = dict(base, reason="mode off runs the original mosaic")
        return dict(_REPORT)

    def refuse(reason: str) -> dict:
        global _REPORT
        _REPORT = dict(base, reason=reason)
        _report.log_activation(_REPORT)
        _REPORT["logged"] = True
        if strict:
            raise ActivationError(reason)
        return dict(_REPORT)

    force = bool(os.environ.get(ENV_FORCE))
    why, p = _gates(base, force)
    if why:
        return refuse(why)
    from .det import precision_refusal

    why = precision_refusal()
    if why:
        return refuse(why)
    try:
        off = levers_off()
    except ActivationError as e:
        return refuse(str(e))
    needs = mode_needs(mode, off)
    applied = kit_levers_applied() if needs["p1"] else []
    started, _ = backend_initialised()  # XLA_FLAGS are read at backend initialization.
    d, aside = _p1_dir_for(cache_dir, needs["p1_form"], mode) if needs["p1"] else (None, None)
    if applied:
        d, aside = None, "this process keeps its own cache settings"
    elif started:
        d, aside = None, "JAX had already started"
    if aside and mode == "exact":
        _report.warn_unrepeatable(aside)
    notes: List[str] = list(base.get("gate_notes") or [])
    chk = register_instance_counter()
    if chk["n"]:
        return refuse(
            f"{chk['n']} Boltz2 instance(s) already exist in this process. Enable the mode before you build the model."
        )
    st = p1_state(d, needs["p1_form"])
    driver_only = {l: DRIVER_ONLY for l in needs["flag_levers"]}
    res = resolve(
        mode,
        cache_dir=d or "$C1",
        features="$F1",
        features_sha="$FSHA",
        phase=st["autotune"] or "warm",
        levers_off=off,
        p1_aside=aside,
        aside=driver_only,
    )
    applied_now: List[str] = []
    p1_rep: dict = {"aside": aside} if aside else {}
    info: dict = {}
    if mode in ("fast", "big"):
        turn_off_xla_rematerialization(os.environ)
        if started:  # XLA already read its flags, so patch compile options.
            from jax._src import compiler

            flags, before = (
                dict(word[2:].partition("=")[::2] for word in os.environ["XLA_FLAGS"].split()),
                compiler.get_compile_options,
            )
            mine = {name: value for name, value in flags.items() if name == "xla_disable_hlo_passes"}
            compiler.get_compile_options = lambda *args, env_options_overrides=None, **rest: before(
                *args, env_options_overrides=mine | (env_options_overrides or {}), **rest
            )
    if needs["p1"] and d:
        try:
            info = p1_lever().enable(d, autotune=st["autotune"])
        except Exception as e:  # noqa: BLE001
            if is_oom(e):
                raise  # Let OOM errors propagate instead of reporting a failed activation.
            return refuse(f"pcc.enable({d!r}) failed: {type(e).__name__}: {e}")
        if not needs["per_step"]:
            from .levers import allow_read_only_cache

            allow_read_only_cache()
        applied_now.append("P1")
        p1_rep = {
            "cache_dir": d,
            "autotune_file": info.get("autotune_file"),
            "autotune": st["autotune"],
            "xla_flags": info.get("xla_flags"),
            "form": needs["p1_form"],
            "activation": "opt_core.jax_design.pcc.enable()",
        }
    lever_state: dict = {}
    if needs["per_step"]:
        from . import changes, levers as _levers

        try:
            lever_state = changes.install(mode)
        except _levers.LeverError as e:
            return refuse(str(e))
        applied_now += list(lever_state["levers"])
        base["jax_started_with"] = jax_start_variables() if backend_initialised()[0] and not started else None
        if cache := sys.modules.get("jax._src.compilation_cache"):
            cache.reset_cache()  # Lets the user's code still choose its own cache.
    unavailable: List[str] = []
    stood_in = (
        " + ".join(
            (["pcc.enable()"] if (needs["p1"] and d) else []) + (["levers.install()"] if needs["per_step"] else [])
        )
        or "nothing"
    )
    rep = dict(
        base,
        active=True,
        levers_applied=applied_now,
        levers_unavailable=unavailable,
        partial=bool(unavailable),
        allow_partial=_report.allow_partial_env(),
        p1=p1_rep,
        row=res.row,
        row_line=f"{describe_line(res)} (applied by {stood_in})",
        notes=notes + list(n for n in res.notes if " is not used: " in n or "switched off" in n),
        levers_off=list(res.levers_off),
        levers_aside=dict(res.aside),
        levers_driver_only=list(driver_only),
        instances=chk,
        levers={k: LEVERS[k].title for k in res.levers},
        lever_lines=list(lever_state.get("lines", [])),
        levers_effective=dict(lever_state.get("effective", {})),
        env_required=dict(lever_state.get("env_required", {})),
    )
    if driver_only:
        rep["driver_only_reason"] = CALL_SITE_REASON
    tg = target_gpu_note(base["gpu"] or {})
    if tg:
        rep["notes"].append(tg)
    _REPORT = rep
    _report.log_activation(_REPORT)
    _REPORT["logged"] = True
    _report.register_exit_tally(
        lambda: _report.tally_line(
            mode, "in-process", d, autotune=st["autotune"], via=info.get("applied_via"), why_none=aside
        )
    )
    return dict(_REPORT)


def _dry_run(mode: str, strict: bool, cache_dir: Optional[str] = None, shape=None) -> dict:
    """Resolve a mode and run its checks without applying it."""
    base = _base(mode, None)
    base["dry_run"] = True
    if mode == "off":
        base["route"] = "driver"
        base["reason"] = "mode off runs the original mosaic"
        try:
            base["kit_home"] = kit_home()
            base["kit_install"] = installed_fast_check(base["kit_home"])
        except FileNotFoundError as e:
            base["reason"] = str(e)
        res = resolve("off")
        base.update(row=res.row, row_line=describe_line(res), levers_planned=[], env={}, flags=res.flags)
        base["stock_env_absent"] = stock_env_absent(pins()) if os.path.isfile(pins_path()) else None
        base["gpu"] = gpu_identity()
        if shape is not None:
            base["shape"] = {**shape.record(), "tokens": None}
            try:
                from .inputs import public_target

                base["shape"]["tokens"] = shape.tokens(public_target(kit_home())["length"])
            except Exception:  # noqa: BLE001
                pass
        why, notes = data_path_gate()
        base["notes"] = list(notes) + ([why] if why else [])
        return base
    would: List[str] = []
    force = bool(os.environ.get(ENV_FORCE))
    why, p = _gates(base, force)
    if why:
        would.append(why)
    why = None
    from .det import precision_refusal

    why = precision_refusal()
    if why:
        would.append(why)
    from .inputs import features_path, p1_dir

    root = cache_root()
    notes: List[str] = list(base.get("gate_notes") or [])
    try:
        off = levers_off()
    except ActivationError as e:
        off = ()
        would.append(str(e))
    needs = mode_needs(mode, off)
    base["levers_off"] = list(needs["levers_off"])
    if needs["per_step"]:
        from . import levers as _levers

        try:
            base["levers_plan"] = _levers.plan(mode)
            base["env_required"] = _levers.env_required(mode)
            wrong = [
                f"{k}={v!r} (found {os.environ.get(k)!r})"
                for k, v in base["env_required"].items()
                if shape is None and os.environ.get(k) != v
            ]
            if wrong:
                would.append("lever_env_required: export before the interpreter starts: " + "; ".join(wrong))
        except _levers.LeverError as e:
            would.append(str(e))
    if shape is not None:
        base["route"] = "driver"
        # The driver loads the model, so check the weights here.
        why, notes = data_path_gate()
        if why:
            would.append(why)
        feats, d, aside = None, None, None
        pinned = needs["p1_form"] == "pinned"
        if (needs["p1"] and pinned) or needs["features"]:
            if root:
                feats = features_path(root, shape) if needs["features"] else None
                d = p1_dir(root, shape) if needs["p1"] else None
        elif needs["p1"]:
            d, aside = (p1_dir(root, shape, mode), None) if root else (None, P1_ASIDE_REASON)
            if d and not os.path.isdir(d) and not _creatable(d):
                d, aside = None, f"{ENV_CACHE_ROOT} not writable ({d})"
        fs = features_state(feats)
        st = p1_state(d, needs["p1_form"] or "pinned")
        res = resolve(
            mode,
            cache_dir=d or "$C1",
            features=feats or "$F1",
            features_sha=fs["sha256"] or "$FSHA",
            phase="warm" if (st["autotune_present"] or not pinned) else "populate",
            levers_off=off,
            p1_aside=aside,
        )
        base.update(
            shape={**shape.record(), "tokens": None},
            features=fs,
            p1=dict(st, aside=aside) if aside else st,
            env=res.env,
            flags=res.flags,
            levers_aside=dict(res.aside),
        )
        try:
            from .inputs import public_target

            base["shape"]["tokens"] = shape.tokens(public_target(kit_home())["length"])
        except Exception:  # noqa: BLE001
            pass
        if (pinned and not st["autotune_present"]) or (needs["features"] and not fs["present"]):
            notes = list(notes) + [
                (
                    f"no finished warm-up for {shape.key} in {root or ENV_CACHE_ROOT}, so a design would compile and "
                    "compute features as the original does (without P1 and P3). To fill the cache, run `bash run.sh "
                    "warm` with the same inputs"
                )
            ]
    else:
        base["route"] = "in-process"
        d, aside = _p1_dir_for(cache_dir, needs["p1_form"], mode) if needs["p1"] else (None, None)
        st = p1_state(d, needs["p1_form"] or "pinned")
        driver_only = {l: DRIVER_ONLY for l in needs["flag_levers"]}
        res = resolve(
            mode,
            cache_dir=d or "$C1",
            features="$F1",
            features_sha="$FSHA",
            phase=st["autotune"] or "warm",
            levers_off=off,
            p1_aside=aside,
            aside=driver_only,
        )
        base.update(
            p1=dict(st, aside=aside) if aside else st,
            env=res.env,
            flags=res.flags,
            levers_unavailable=[],
            partial=False,
            allow_partial=False,
            levers_aside=dict(res.aside),
            levers_driver_only=list(driver_only),
        )
        if driver_only:
            base["driver_only_reason"] = CALL_SITE_REASON
    tg = target_gpu_note(base.get("gpu") or {})
    if tg:
        notes = list(notes) + [tg]
    base.update(
        row=res.row,
        row_line=describe_line(res),
        levers_planned=list(res.levers),
        notes=list(notes) + list(res.notes),
        would_refuse=would[0] if would else None,
        would_refuse_all=would,
        reason=("would refuse: " + would[0]) if would else "dry run: nothing applied",
    )
    if strict and would:
        raise ActivationError(would[0])
    return base
