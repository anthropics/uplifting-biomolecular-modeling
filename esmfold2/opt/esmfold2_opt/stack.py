"""Resolve a mode, check the installation, and apply optimizations to ESMFold2 models.

The kit's `configure()` runs at each model's first `fold()`, or when `apply_to()` is called.

A dry run (`check`) works without torch installed.
"""

import ast
import contextlib
import copy
import functools
import glob
import importlib
import inspect
import json
import os
import re
import shlex
import subprocess
import sys
import threading
import weakref
from typing import Dict, List, Optional, Sequence, Tuple

from . import ActivationError, __version__
from . import report as _report
from .modes import (
    MODES,
    VARIANTS,
    SERVER_RELPATH,
    SWITCHES,
    VARIANT_USES_MSA,
    Resolution,
    check_variant,
    describe_line,
    jit_cache_key,
    resolve,
    server_table,
)
from .ablation import env_text as ablation_text, foreign_note as ablation_foreign_note

UPSTREAM_DISTS = ("esm", "transformers")


def dist_version(name: str) -> Optional[str]:
    """Return an installed distribution's version without importing it, or None."""
    from opt_core.gates import dist_version as _dv

    return _dv(name)


def upstream_versions() -> dict:
    return {n: dist_version(n) for n in UPSTREAM_DISTS}


from .registry import LEVERS

ENV_MODE, ENV_VARIANT, ENV_FORCE, ENV_HOME, ENV_KIT = (
    "ESMFOLD2_OPT",
    "ESMFOLD2_VARIANT",
    "ESMFOLD2_OPT_FORCE",
    "ESMFOLD2_OPT_HOME",
    "ESMFOLD2_OPT_KIT",
)
ENV_TREE = "MODEL_OPT"
PACKAGE_ENV = (ENV_MODE, ENV_VARIANT, ENV_FORCE)
CHECK_PINS_RELPATH = os.path.join("stock", "check_pins.py")
KIT_CLASS_DIRS = ("forward",)
DRIVER_DIRNAME = "driver"
PINS_RELPATH = os.path.join("stock", "PINS.json")
KEY_SEP = "|"
LOG = _report.PREFIX

MODEL_MODULE = "transformers.models.esmfold2.modeling_esmfold2"
MODEL_CLASS = "ESMFold2Model"
_INSTANCES: dict = {"state": None, "finder": None}
_REPORT: Optional[dict] = None
_ACTIVATING = False
_HOOK = {"installed": False, "original": None, "owner": None}
_CONFIGURED: Dict[int, dict] = {}  # Results of apply_to(), keyed by id(model).


def opt_home() -> str:
    h = os.environ.get(ENV_HOME)
    if h:
        return os.path.abspath(h)
    return os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def tree_home() -> str:
    h = os.environ.get(ENV_TREE)
    if h and os.path.isfile(os.path.join(h, "run.sh")) and not os.path.isdir(os.path.join(h, "opt", "esmfold2_opt")):
        h = None  # Another kit's config set it.
    return os.path.abspath(h) if h else os.path.dirname(opt_home())


def kit_home() -> str:
    """Return the kit directory that contains driver/ef2_server.py."""
    k = os.environ.get(ENV_KIT)
    if k:
        if not os.path.isfile(os.path.join(k, SERVER_RELPATH)):
            raise FileNotFoundError(f"{ENV_KIT}={k}: {SERVER_RELPATH} not found in that directory")
        return os.path.abspath(k)
    hits = []
    for cls in KIT_CLASS_DIRS:
        hits += sorted(glob.glob(os.path.join(opt_home(), cls, "*", SERVER_RELPATH)))
    if not hits:
        raise FileNotFoundError(
            f"kit not found: no opt/{{{','.join(KIT_CLASS_DIRS)}}}/*/{SERVER_RELPATH} under {opt_home()}. Install "
            f"the package in editable mode from esmfold2/opt, or set {ENV_KIT}"
        )
    return os.path.dirname(os.path.dirname(hits[0]))


def driver_dirs(kit: Optional[str] = None) -> List[str]:
    """Return the driver directories for sys.path, starting with the one in `kit`."""
    kit = kit or kit_home()
    out = [os.path.join(kit, DRIVER_DIRNAME)]
    for cls in KIT_CLASS_DIRS:
        for d in sorted(glob.glob(os.path.join(opt_home(), cls, "*", DRIVER_DIRNAME))):
            if os.path.isdir(d) and os.path.abspath(d) not in [os.path.abspath(x) for x in out]:
                out.append(d)
    return out


def kit_sys_path(kit: Optional[str] = None) -> List[str]:
    return [os.path.abspath(d) for d in driver_dirs(kit)]


def _install_sys_path(entries: List[str]) -> None:
    from opt_core.home import place_on_sys_path

    place_on_sys_path(entries)


def pins_path() -> str:
    return os.path.join(tree_home(), PINS_RELPATH)


def pins() -> dict:
    with open(pins_path(), "r", encoding="utf-8") as fh:
        return json.load(fh)


def variant_repo(variant: str, p: Optional[dict] = None) -> str:
    p = p if p is not None else pins()
    v = (p.get("variants") or {}).get(variant) or {}
    repo = v.get("hf_repo")
    if not repo:
        raise ValueError(f"stock/PINS.json has no variants.{variant}.hf_repo")
    return repo


def stock_env_absent(p: Optional[dict] = None) -> Tuple[str, ...]:
    """Return environment variable names and prefixes that must be unset when running upstream."""
    p = p if p is not None else pins()
    spec = list((p.get("stock_environment") or {}).get("must_be_absent_prefixes") or ["EF2_"])
    for own in PACKAGE_ENV:
        if own not in spec:
            spec.append(own)
    return tuple(spec)


def version_gate(p: dict, force: bool = False) -> Tuple[bool, Dict[str, Optional[str]], Optional[str]]:
    """Check installed esm and transformers versions against stock/PINS.json."""
    have = upstream_versions()
    want = {n: ((p.get("upstream") or {}).get(n) or {}).get("version") for n in UPSTREAM_DISTS}
    missing = [n for n in UPSTREAM_DISTS if have[n] is None]
    if missing:
        return (
            False,
            have,
            (
                f"ESMFold2 package(s) not installed: {', '.join(missing)}. Install the versions "
                "listed in stock/PINS.json first"
            ),
        )
    diff = [f"{n} {have[n]}, expected {want[n]}" for n in UPSTREAM_DISTS if want[n] and have[n] != want[n]]
    if diff and not force:
        return (
            False,
            have,
            "installed version differs from stock/PINS.json: " + "; ".join(diff) + f" ({ENV_FORCE}=1 overrides)",
        )
    if diff:
        sys.stderr.write(f"{LOG} WARNING: {'; '.join(diff)}. {ENV_FORCE}=1 is set, continuing\n")
    return True, have, None


def _check_pins_module():
    import importlib.util

    path = os.path.join(tree_home(), CHECK_PINS_RELPATH)
    spec = importlib.util.spec_from_file_location("esmfold2_check_pins", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)  # type: ignore[union-attr]
    return mod


def pins_gate(p: dict, force: bool = False) -> Tuple[bool, Dict[str, dict], Optional[str]]:
    """Check that both upstream packages are at the pinned commits.

    Returns (ok, detail per package, reason).
    """
    try:
        cp = _check_pins_module()
        bad, detail = cp.check(p.get("upstream") or {})
    except Exception as e:  # noqa: BLE001
        return False, {}, f"failed to run the version check ({CHECK_PINS_RELPATH}: {e!r})"
    if bad and not force:
        return (
            False,
            detail,
            "ESMFold2 packages are not at the required commit: " + "; ".join(bad) + f" ({ENV_FORCE}=1 overrides)",
        )
    if bad:
        sys.stderr.write(f"{LOG} WARNING: {'; '.join(bad)}. {ENV_FORCE}=1 is set, continuing\n")
    return True, detail, None


GPU_KEYS = ("name", "cc", "sm", "probe")


def nvidia_smi_probe() -> dict:
    from opt_core.gates import nvidia_smi_probe as probe

    return probe(keys=GPU_KEYS)


def gpu_probe_record() -> dict:
    return nvidia_smi_probe()


def class_cc(base: dict) -> Optional[str]:
    """Return the visible GPU's compute capability, or else the target GPU's."""
    from .modes import target_cc

    g = base.get("gpu") or {}
    cc = g.get("cc")
    if cc:
        return str(cc)
    return target_cc(base.get("target_gpu") or os.environ.get("MODEL_OPT_TARGET_GPU"))


def torch_gpu_info() -> dict:
    from opt_core.gates import torch_gpu_probe

    return torch_gpu_probe(keys=GPU_KEYS)


def torch_version() -> Optional[str]:
    t = sys.modules.get("torch")
    return getattr(t, "__version__", None) if t is not None else dist_version("torch")


def triton_version() -> Optional[str]:
    return dist_version("triton")


def kernel_key(cc: Optional[str]) -> str:
    tv = triton_version()
    tmm = ".".join(tv.split(".")[:2]) if tv else "?"
    return f"{cc or '?'}{KEY_SEP}{tmm}"


def stack_key(cc: Optional[str]) -> str:
    return (
        f"torch{torch_version() or '?'}-{('sm' + cc.replace('.', '')) if cc else 'sm?'}-triton{triton_version() or '?'}"
    )


def weights_status(variant: Optional[str], p: Optional[dict] = None) -> dict:
    """Report where upstream will look for the variant's checkpoint."""
    hf_home = os.environ.get("HF_HOME")
    out = {
        "HF_HOME": hf_home,
        "HF_HUB_OFFLINE": os.environ.get("HF_HUB_OFFLINE"),
        "ESMCFOLD_CCD_PATH": os.environ.get("ESMCFOLD_CCD_PATH"),
    }
    if variant:
        try:
            repo = variant_repo(variant, p)
        except Exception as e:  # noqa: BLE001
            out["repo"] = None
            out["repo_error"] = repr(e)
            return out
        out["repo"] = repo
        if hf_home:
            d = os.path.join(hf_home, "hub", "models--" + repo.replace("/", "--"))
            out["snapshot_dir"] = d
            out["snapshot_present"] = os.path.isdir(d)
    if hf_home and os.path.isdir(hf_home):
        try:
            seen = _WEIGHTS_SEEN.get((hf_home, variant))
            absent, unknown = (
                (seen["absent"], seen["unknown"])
                if seen is not None
                else weight_files_check(hf_home, p if p is not None else pins(), variant, env=os.environ)
            )
            seen = _WEIGHTS_SEEN.get((hf_home, variant)) or {}
            out["word"] = WEIGHTS_ABSENT if absent else (WEIGHTS_UNKNOWN if unknown else WEIGHTS_PINNED)
            out["sha256"] = {os.path.basename(r): d for r, d in (seen.get("digests") or {}).items()}
            out["digest_source"] = {
                os.path.basename(r): ("checksum computed now" if u is None else f"cached checksum {u}")
                for r, u in sorted((seen.get("cached") or {}).items())
            }
            out["via"] = seen.get("via", "this process")
            out["memo"] = os.path.join(seen.get("memo_dir") or weights_memo_dir(), "weights_digests.json")
        except Exception as e:  # noqa: BLE001
            out["word"] = f"unread ({e!r})"
    return out


def _model_class() -> Optional[type]:
    mod = sys.modules.get(MODEL_MODULE)
    cls = getattr(mod, MODEL_CLASS, None) if mod is not None else None
    return cls if isinstance(cls, type) else None


def _count_instances_of(cls: type, seed_from_gc: bool = False) -> bool:
    """Wrap `cls.__new__` to count every instance created from now on.

    Returns False if the class can't be wrapped.
    """
    st = _INSTANCES["state"]
    if st is not None and st["cls"] is cls:
        return st["wrapped"]
    live: "weakref.WeakSet" = weakref.WeakSet()
    state = {"cls": cls, "wrapped": False, "live": live, "built": 0, "weakref": True, "gc_seeded": None}
    _INSTANCES["state"] = state
    orig_new = cls.__new__

    @functools.wraps(orig_new)
    def __new__(klass, *args, **kwargs):
        if watch := sys.modules.get(f"{__package__}.watch"):
            watch.free_deleted()
        obj = orig_new(klass) if orig_new is object.__new__ else orig_new(klass, *args, **kwargs)
        state["built"] += 1
        try:
            live.add(obj)
        except TypeError:  # The object doesn't support weak references.
            state["weakref"] = False
        return obj

    if "__new__" not in cls.__dict__:
        try:
            # Keep inspect.signature(cls) reporting __init__'s parameters.
            __new__.__signature__ = inspect.signature(cls.__init__)
        except (TypeError, ValueError):
            pass
    try:
        cls.__new__ = staticmethod(__new__)
    except (TypeError, AttributeError):
        state["live"] = None
        return False
    if seed_from_gc:
        import gc

        n = 0
        for o in gc.get_objects():
            if issubclass(type(o), cls):  # isinstance raises on a dead weakref.proxy
                n += 1
                try:
                    live.add(o)
                except TypeError:
                    state["weakref"] = False
        state["gc_seeded"] = n
    state["wrapped"] = True
    return True


class _ModelClassFinder:
    """Import hook that starts counting model instances once the model module loads."""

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
            except Exception:  # noqa: BLE001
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
    """Start counting model instances, now or when the model module is imported."""
    cls = _model_class()
    if cls is not None:
        _count_instances_of(cls, seed_from_gc=True)
    elif _INSTANCES["finder"] is None or _INSTANCES["finder"] not in sys.meta_path:
        f = _ModelClassFinder()
        sys.meta_path.insert(0, f)
        _INSTANCES["finder"] = f
    return instance_check()


def instance_check() -> dict:
    """Return the number of live ESMFold2Model objects and how they were counted."""
    cls = _model_class()
    if cls is None:
        return {"n": 0, "method": "none", "built": 0}
    st = _INSTANCES["state"]
    same = st is not None and st["cls"] is cls
    if same and st["wrapped"] and st["weakref"]:
        return {"n": len(st["live"]), "method": "counted", "built": st["built"]}
    import gc

    return {
        "n": sum(1 for o in gc.get_objects() if issubclass(type(o), cls)),
        "method": "gc",
        "built": st["built"] if same else 0,
    }


def model_instances() -> int:
    return instance_check()["n"]


# Modules in driver/ that kit_levers_applied() checks.
KIT_LEVER_MODULES = ("ef2_w4", "ef2_msa", "ef2_mk_sampler", "ef2_opt")


def kit_levers_applied() -> List[str]:
    """Return the imported kit modules that report an optimization as enabled."""
    out = []
    for name in KIT_LEVER_MODULES:
        m = sys.modules.get(name)
        if m is None:
            continue
        st = getattr(m, "_STATE", None)
        if isinstance(st, dict) and st.get("enabled"):
            out.append(name)
        elif name == "ef2_mk_sampler" and getattr(m, "_ENABLED", None):
            out.append(name)
        elif name == "ef2_opt" and isinstance(getattr(m, "_MODE", None), dict) and m._MODE.get("models"):
            out.append(name)
    return out


MK_MODULE = "ef2_mk_sampler"
MK_GUARD_NOTE = "installed but inactive at num_diffusion_samples>1"


def mk_plan_note(levers_planned, num_diffusion_samples) -> Optional[str]:
    """Return a note on whether the `mk` sampler optimization will be active."""
    if "mk" not in (levers_planned or ()):
        return None
    n = int(num_diffusion_samples or 1)
    return f"mk: {MK_GUARD_NOTE}" if n > 1 else "mk: installed; active at num_diffusion_samples=1"


def mk_after_run() -> Optional[dict]:
    """Return ef2_mk_sampler's counters, or None if the module was never imported."""
    mod = sys.modules.get(MK_MODULE)
    stats = getattr(mod, "STATS", None)
    if stats is None:
        return None
    fb, seen, side = (
        int(stats.get("fallback_batch_or_args", 0)),
        int(stats.get("folds_seen", 0)),
        int(stats.get("side_steps", 0)),
    )
    active = seen > 0
    note = (
        "the optimized sampler was used"
        if active
        else (
            (
                f"all {fb} step(s) fell back to the original code (num_diffusion_samples>1 or "
                "batch>1), so mk was not applied"
            )
            if fb
            else "no prediction reached the sampler"
        )
    )
    return {"fallback_batch_or_args": fb, "folds_seen": seen, "side_steps": side, "active": active, "note": note}


GUARDED_LEVERS = ("ro",)  # Roll-out optimization provided by ef2_dit.


def guards_plan_note(levers_planned, num_diffusion_samples) -> Optional[str]:
    """Return a note on whether the ef2_dit roll-out optimization will be active."""
    on = [n for n in GUARDED_LEVERS if n in (levers_planned or ())]
    if not on:
        return None
    n = int(num_diffusion_samples or 1)
    scope = "active at num_diffusion_samples=1" if n == 1 else f"installed but inactive at num_diffusion_samples={n}"
    return f"{','.join(on)}: {scope}"


def guards_after_run() -> dict:
    """Classify optimizations that fell back or were never reached in a run.

    Returns {name: (kind, note)}, where kind is 'gated', 'inactive' or 'unreached'.
    """
    out = {}
    dit = sys.modules.get("ef2_dit")
    if dit is not None and callable(getattr(dit, "applied_report", None)):
        r = dit.applied_report()
        folds, fb = int(r.get("rollout_folds", 0)), int(r.get("rollout_fallback", 0))
        if r.get("rollout_installed"):
            if folds == 0 and fb > 0:
                out["ro"] = (
                    "inactive",
                    (
                        f"every sample() call was outside the supported scope and ran the fallback sampler ({fb} "
                        f"call(s): {','.join(r.get('fallback_reasons') or [])})"
                    ),
                )
            elif folds == 0:
                out["ro"] = ("unreached", "no prediction reached the sampler")
            elif fb > 0:
                out["ro"] = (
                    "gated",
                    (
                        f"{fb} sample() call(s) outside the supported scope ran the fallback "
                        f"sampler ({','.join(r.get('fallback_reasons') or [])}). {folds} "
                        "prediction(s) used the optimized sampler"
                    ),
                )
        if r.get("dit_installed"):
            steps, dfb = int(r.get("dit_steps", 0)), int(r.get("dit_fallback", 0))
            if steps == 0 and dfb > 0:
                out["dit"] = (
                    "inactive",
                    (
                        f"every diffusion step used the unfused forward ({dfb} step(s): "
                        f"{','.join(r.get('dit_fallback_reasons') or [])})"
                    ),
                )
            elif steps == 0 and folds == 0:
                out["dit"] = ("unreached", "no step reached the fused forward")
            elif dfb > 0:
                out["dit"] = (
                    "gated",
                    (
                        f"{dfb} step(s) outside the supported scope used the unfused forward "
                        f"({','.join(r.get('dit_fallback_reasons') or [])}). {steps} step(s) used the fused forward"
                    ),
                )
    hoist = sys.modules.get("ef2_hoist")
    if hoist is not None:
        s = hoist.stats()
        for lever, key in (("trimul", "trimul_fallthrough"), ("glue", "glue_fallthrough")):
            if int(s.get(key, 0) or 0) > 0 and (s.get("levers") or {}).get(lever):
                out[lever] = (
                    "gated",
                    (
                        f"{int(s[key])} call(s) used the original code ({key}), "
                        f"{int(s.get(lever + '_calls', 0) or 0)} used the optimization"
                    ),
                )
    atom = sys.modules.get("ef2_atom")
    if atom is not None:
        s = dict(getattr(atom, "STATS", {}) or {})
        n = (
            int(s.get("a5_layout_fallbacks", 0) or 0)
            + int(s.get("a5_nonprefix_folds", 0) or 0)
            + int(s.get("a6_unsorted_folds", 0) or 0)
        )
        if n > 0:
            out["af"] = (
                "gated",
                (
                    f"{n} prediction(s) or call(s) with atom layouts not supported by the fused kernels used the "
                    f"unfused code path (a5_layout_fallbacks={int(s.get('a5_layout_fallbacks', 0) or 0)} "
                    f"a5_nonprefix_folds={int(s.get('a5_nonprefix_folds', 0) or 0)} "
                    f"a6_unsorted_folds={int(s.get('a6_unsorted_folds', 0) or 0)})"
                ),
            )
        if int(s.get("a2_nonprefix_folds", 0) or 0) > 0:
            out["ax"] = (
                "gated",
                (
                    f"a2 prefix var-len: {int(s['a2_nonprefix_folds'])} prediction(s) with a non-prefix atom layout "
                    "used the original gather, with identical results"
                ),
            )
    msa2 = sys.modules.get("ef2_msa_v2")
    if msa2 is not None:
        s = dict(getattr(msa2, "STATS", {}) or {})
        for lever in ("m15", "m16", "m17"):
            if int(s.get(lever + "_fallthrough", 0) or 0) > 0:
                out[lever] = (
                    "gated",
                    (
                        f"{int(s[lever + '_fallthrough'])} call(s) used the original code, "
                        f"{int(s.get(lever + '_calls', 0) or 0)} used the optimization"
                    ),
                )
    cute = sys.modules.get("ef2_transition_cute")
    if cute is not None and (cute.levers_on() or {}).get("t16"):
        cs = dict(getattr(cute, "STATS", {}) or {})
        served = int(cs.get("transition_calls", 0) or 0) + int(cs.get("pair_transition_calls", 0) or 0)
        fell = int(cs.get("fallthrough_transition", 0) or 0) + int(cs.get("fallthrough_pair_transition", 0) or 0)
        if served == 0:
            out["t16"] = (
                "unreached",
                (
                    "no Transition / PairTransition call reached the t16 kernel (transition_calls + "
                    f"pair_transition_calls = 0; fallthrough={fell})"
                ),
            )
        elif fell > 0:
            out["t16"] = (
                "gated",
                (
                    f"{fell} call(s) not supported by the kernel used the fallback code path "
                    f"(fallthrough_transition={int(cs.get('fallthrough_transition', 0) or 0)} "
                    f"fallthrough_pair_transition={int(cs.get('fallthrough_pair_transition', 0) or 0)}), "
                    f"{served} used the kernel"
                ),
            )
    pair = sys.modules.get("ef2_pair_v2")
    if pair is not None:
        sc = (getattr(pair, "_STATE", {}) or {}).get("t6s_selfcheck") or {}
        if sc and not sc.get("identical", True):
            out["t6s"] = (
                "inactive",
                (
                    f"bitwise self-check failed ({sc.get('word')}, {sc.get('origin')}), falling back to the "
                    "original statistics kernel"
                ),
            )
        if _report.N_GPU["P"] > 1 and (getattr(pair, "_STATE", {}) or {}).get("levers", {}).get("t15msa"):
            ps_ = dict(getattr(pair, "STATS", {}) or {})
            if int(ps_.get("t15_msa_pair_transition_calls", 0) or 0) == 0:
                out["t15msa"] = (
                    "unreached",
                    (
                        "no MSA pair-transition call used the t15 kernel in this multi-GPU run "
                        "(t15_msa_pair_transition_calls=0)"
                    ),
                )
    rci = sys.modules.get("esmfold2_opt.rowchunk.install")  # Row-chunking optimizations used with multiple GPUs.
    if rci is not None and callable(getattr(rci, "engagement", None)):
        for lever, kn in (rci.engagement() or {}).items():
            out[lever] = (str(kn[0]), str(kn[1]))
    return out


# Kinds of optimization that without_spare() can treat as optional.
SPARE_KINDS = ("msa", "msa2", "pair", "cute", "hoist", "ln", "xte")
# Other optional ones. The last two save memory on one rank, without changing what the ranks exchange.
SPARE_NAMES = ("tx", "injrows", "biasfree")


def warn_of_lost(rep: dict, names: Sequence[str]) -> None:
    if names:
        from opt_core import lost

        lost.go_on(LOG, rep.get("mode"), {name: (rep.get("fallback_reasons") or {}).get(name) for name in names})


ROUTINE_REFUSALS = ("cell_names_", "exact_vouch_below", "exact_rows_", "init_during_capture", "CUDA_out_of_memory")


def warn_of_refusals(mode: str) -> None:
    """Warn of kernels that fell back unexpectedly."""
    state = lambda module: getattr(sys.modules.get(module), "_STATE", {})
    refused = lambda module: [
        why for why in state(module).get("refused", ()) if not any(word in why for word in ROUTINE_REFUSALS)
    ]
    declined = getattr(getattr(sys.modules.get("opt_core.mem.rowpair.trimul_fused"), "LEDGER", None), "fallbacks", ())
    causes = {
        "t16": refused("ef2_transition_cute"),
        "fused transition": refused("ef2_pair_v2"),
        "xln": [*filter(None, [state("ef2_xln").get("refusal")])],
        "trimul_rows": [why for why in declined if not why.startswith(("below_gate", "env_torch", "c=", "dtype:"))],
    }
    if sampler := sys.modules.get("opt_core.mem.rowpair.diffusion"):  # OutOfResources is expected on small GPUs.
        for name, counts in ("dit_rows", sampler.dit_rows_census()), ("dit_bias", sampler.dit_bias_census()):
            causes[name] = re.findall(r":(launch:(?!OutOfResources)\w+|import|\w+Error)", counts)
    if any(causes.values()):
        from opt_core import lost

        lost.go_on(
            LOG, mode, {name: "the kernel declined (" + ", ".join(whys) + ")" for name, whys in causes.items() if whys}
        )


def without_spare(rep: dict, finished: bool = False) -> dict:
    """Warn of the unavailable optimizations that a one-GPU or finished run can do without.

    The returned report keeps only the others in `partial`.
    """
    partial = rep.get("partial") or []
    # On other GPUs, or before a multi-GPU run, the remaining kernels may not fit, so nothing is removed.
    tested = (finished or _report.N_GPU["P"] == 1) and rep.get("class_cc") in (None, "8.0", "9.0")
    spare = [name for name in partial if tested and (name in SPARE_NAMES or LEVERS[name].probe[0] in SPARE_KINDS)]
    warn_of_lost(rep, spare)
    return dict(rep, partial=[name for name in partial if name not in spare])


def settle_guards(rep: dict) -> dict:
    """Return the report updated with the results of guards_after_run()."""
    global _REPORT
    g = guards_after_run()
    if not g or rep is None:
        return rep
    out = dict(rep, guards={k: {"kind": v[0], "note": v[1]} for k, v in g.items()})
    applied = list(out.get("levers_applied") or [])
    for lever, (kind, note) in g.items():
        if kind == "gated":
            out["gated"] = list(out.get("gated") or []) + [f"{lever}: {note}"]
        elif kind == "inactive" and lever in applied:
            applied = [n for n in applied if n != lever]
            out["levers_gated"] = sorted(set(out.get("levers_gated") or []) | {lever})
            out["gated"] = list(out.get("gated") or []) + [f"{lever}: {note}"]
        elif kind == "unreached" and lever in applied:
            applied = [n for n in applied if n != lever]
            out["levers_fallback"] = list(out.get("levers_fallback") or []) + [lever]
            reasons = dict(out.get("fallback_reasons") or {})
            reasons[lever] = note
            out["fallback_reasons"] = reasons
            out["partial"] = sorted(set(out.get("partial") or []) | {lever})
    out["levers_applied"] = applied
    if _REPORT is not None and rep is _REPORT:
        _REPORT = out
    return out


def settle_mk(rep: dict, replaced_by: Optional[str] = None) -> dict:
    """Remove `mk` from `levers_applied` if no fold used it."""
    global _REPORT
    mk = mk_after_run()
    if mk is None or rep is None:
        return rep
    out = dict(rep, mk=mk)
    if "mk" in (out.get("levers_applied") or []) and not mk["active"]:
        out["levers_applied"] = [n for n in out["levers_applied"] if n != "mk"]
        if replaced_by and not mk["fallback_batch_or_args"] and not mk["folds_seen"]:
            out["levers_replaced"] = sorted(set(out.get("levers_replaced") or []) | {"mk"})
            out["gated"] = list(out.get("gated") or []) + [f"mk: replaced by {replaced_by}"]
            if _REPORT is not None and rep is _REPORT:
                _REPORT = out
            return out
        out["levers_fallback"] = list(out.get("levers_fallback") or []) + ["mk"]
        reasons = dict(out.get("fallback_reasons") or {})
        reasons["mk"] = mk["note"]
        out["fallback_reasons"] = reasons
        if mk["fallback_batch_or_args"]:
            out["gated"] = list(out.get("gated") or []) + [f"mk: {mk['note']}"]
        else:
            out["partial"] = sorted(set(out.get("partial") or []) | {"mk"})
    if _REPORT is not None and rep is _REPORT:
        _REPORT = out
    return out


def status() -> dict:
    if _REPORT is None:
        return {"active": False, "reason": "esmfold2_opt.enable() has not run in this process"}
    out = dict(_REPORT, seed_guard=dict(SEED_GUARD))
    out.update(_big.report())  # Add the state of the memory-saving optimizations.
    return out


def _base(mode: str, variant: Optional[str], trigger: Optional[str] = None) -> dict:
    return {
        "active": False,
        "mode": mode,
        "variant": variant,
        "server_mode": None,
        "levers_applied": [],
        "levers_fallback": [],
        "gpu": {"name": None, "sm": None},
        "package_version": __version__,
        "trigger": trigger,
        "upstream": upstream_versions(),
        "target_gpu": os.environ.get("MODEL_OPT_TARGET_GPU") or None,
        "models": [],
    }


def _effective_variant(variant: Optional[str]) -> Optional[str]:
    """Return the variant from the argument or $ESMFOLD2_VARIANT, which must agree."""
    env_v = (os.environ.get(ENV_VARIANT) or "").strip().lower() or None
    v = check_variant(variant)
    env_v = check_variant(env_v)
    if v and env_v and v != env_v:
        raise ValueError(f"--variant {v} disagrees with {ENV_VARIANT}={env_v}. Set only one of them.")
    return v or env_v


def _path_gates(base: dict, variant: Optional[str]) -> Tuple[Optional[str], Optional[dict]]:
    """Check that the kit and PINS.json exist and a variant is set.

    Returns (rejection reason or None, pins).
    """
    try:
        kit = kit_home()
    except FileNotFoundError as e:
        return str(e), None
    base["kit_home"] = kit
    if not os.path.isfile(pins_path()):
        return f"file of required versions not found: {pins_path()}", None
    p = pins()
    if variant is None:
        return (
            (
                f"a variant is required for mode {base['mode']!r}: pass --variant "
                f"{'|'.join(VARIANTS)} or set {ENV_VARIANT}"
            ),
            p,
        )
    return None, p


def pinned_weight_files(pins: dict, variant: Optional[str]) -> List[Tuple[str, str, int]]:
    """Return (repo, path under HF_HOME, size_bytes) for each weights file the variant loads."""
    repos = set(pins["weights"])
    if variant and variant in pins["variants"]:
        repos = {pins["variants"][variant]["hf_repo"]} | {r for r in pins["weights"] if "ESMC" in r}
    out = []
    for repo in sorted(repos):
        w = pins["weights"][repo]
        for name, d in sorted(w["files"].items()):
            out.append(
                (
                    repo,
                    os.path.join("hub", "models--" + repo.replace("/", "--"), "snapshots", w["snapshot_commit"], name),
                    int(d["size_bytes"]),
                )
            )
    return out


def pinned_weight_digests(pins: dict, variant: Optional[str]) -> Dict[str, str]:
    """Map each pinned weights file's path under HF_HOME to its pinned sha256."""
    out = {}
    for repo, rel, _size in pinned_weight_files(pins, variant):
        out[rel] = pins["weights"][repo]["files"][os.path.basename(rel)]["sha256"]
    return out


def file_sha256(path: str, chunk: int = 8 << 20) -> str:
    import hashlib

    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for b in iter(lambda: fh.read(chunk), b""):
            h.update(b)
    return h.hexdigest()


# Environment variable that overrides the weights hash cache directory.
ENV_WEIGHTS_MEMO_DIR = "ESMFOLD2_OPT_WEIGHTS_MEMO_DIR"
_WEIGHTS_AFRESH = {"on": False}  # Set by `check` to rehash every weights file and rewrite the cache.


def set_weights_afresh(on: bool = True) -> None:
    _WEIGHTS_AFRESH["on"] = bool(on)


def weights_memo_dir(env=None) -> str:
    """Return the directory for the weights hash cache.

    Use a per-user directory, never a fixed name in the shared temp directory.
    """
    env = os.environ if env is None else env
    d = env.get(ENV_WEIGHTS_MEMO_DIR)
    if d:
        return d
    t = (env.get("TRITON_CACHE_DIR") or "").rstrip("/")
    return t or os.path.join(os.path.expanduser("~"), ".cache", "esmfold2_opt")


def in_rank_process(env=None) -> bool:
    """Return True in a rank process started by the multi-GPU launcher."""
    env = os.environ if env is None else env
    return bool(str(env.get("ROWPAIR_RANK", "") or "").strip())


class WeightsMemoMiss(RuntimeError):
    """Raised when a rank process finds no weights hash cached by the launcher."""


def weights_memo_writable(memo_dir: str) -> Tuple[bool, Optional[str]]:
    """Return (writable, reason) for the memo directory."""
    probe = os.path.join(memo_dir, f".weights_digests.probe.{os.getpid()}")
    try:
        os.makedirs(memo_dir, exist_ok=True)
        with open(probe, "w") as fh:
            fh.write("probe")
        os.remove(probe)
        return True, None
    except OSError as e:
        return False, f"{type(e).__name__}: {e}"


# Last weights check result per (HF_HOME, variant), reused by the report.
_WEIGHTS_SEEN: Dict[Tuple[str, Optional[str]], dict] = {}


def weight_files_check(
    hf: str,
    pins: dict,
    variant: Optional[str],
    *,
    afresh: Optional[bool] = None,
    memo_dir: Optional[str] = None,
    env=None,
) -> Tuple[List[str], List[str]]:
    """Check the variant's weights against pinned hashes and return (missing files, warnings).

    Rank processes never hash, and raise WeightsMemoMiss if the launcher's cache lacks an entry.
    """
    import time
    from . import digest_memo, weights

    ccd = (env or {}).get("ESMCFOLD_CCD_PATH")
    env = os.environ if env is None else env
    afresh = _WEIGHTS_AFRESH["on"] if afresh is None else bool(afresh)
    memo_dir = memo_dir or weights_memo_dir(env)
    rank = in_rank_process(env)
    files = pinned_weight_files(pins, variant)
    pinned = pinned_weight_digests(pins, None)
    repos = {repo for repo, _rel, _size in files}
    for repo, rel, size in pinned_weight_files(pins, None):
        if rel.endswith("/ccd.pkl"):  # Every variant loads ccd.pkl, or the file at ESMCFOLD_CCD_PATH instead.
            name = os.path.join(os.getcwd(), ccd) if ccd and ccd != os.path.join(hf, rel) else rel
            pinned[name] = pinned[rel]
            if (repo, name, size) not in files and os.path.isfile(os.path.join(hf, name)):
                files.append((repo, name, size))
            if not ccd:
                repos.add(repo)
    absent = [rel for _repo, rel, _size in files if not os.path.isfile(os.path.join(hf, rel))]
    present = [(rel, size) for _repo, rel, size in files if rel not in absent]
    digests: Dict[str, str] = {}
    cached: Dict[str, Optional[str]] = {}
    hashed_bytes = 0
    t0 = time.perf_counter()
    misses = []
    writable, ro_reason = (True, None) if rank else weights_memo_writable(memo_dir)
    for rel, _size in present:
        path = os.path.join(hf, rel)
        digest_memo.real_path(path)  # Raises if loading could open a different file than the one hashed.
        if rank:
            try:
                digests[rel], cached[rel] = digest_memo.rank_digest(path, memo_dir)
            except RuntimeError as e:
                misses.append(str(e))
            continue
        if writable:
            digests[rel], cached[rel] = digest_memo.digest(path, memo_dir, refresh=afresh)
        else:  # Cache is read-only, so new hashes are not stored.
            hit = None
            if not afresh:
                try:
                    hit = digest_memo.rank_digest(path, memo_dir)  # Read-only lookup that raises on a miss.
                except RuntimeError:
                    hit = None
            digests[rel], cached[rel] = hit if hit is not None else (digest_memo.sha256_file(path), None)
        if cached[rel] is None:
            hashed_bytes += os.path.getsize(path)
    if misses:
        raise WeightsMemoMiss(f"{len(misses)} weights file(s) have no cached checksum in {memo_dir}: " + misses[0])
    dt = time.perf_counter() - t0
    unknown = []
    for rel, size in present:
        if digests[rel] != pinned[rel]:
            got = os.path.getsize(os.path.join(hf, rel))
            unknown.append(
                digest_memo.word(
                    f"{rel} sha256={digests[rel][:12]} (expected {pinned[rel][:12]})"
                    + (f", {got} bytes (expected {size})" if got != size else ""),
                    cached[rel],
                )
            )
    for repo in sorted(repos):
        unknown += weights.unverified(hf, repo, pins["weights"][repo])
    if re.search(r"\$[\w{]", hf):
        unknown.append("the '$' in HF_HOME can be read as a variable. Rename the directory")
    _WEIGHTS_SEEN[(hf, variant)] = {
        "absent": absent,
        "unknown": unknown,
        "digests": digests,
        "cached": cached,
        "dt": dt,
        "hashed_bytes": hashed_bytes,
        "memo_dir": memo_dir,
        "afresh": afresh,
        "via": "launcher memo" if rank else "this process",
        "memo_readonly": None if writable else ro_reason,
    }
    return absent, unknown


def weights_memo_relay_for_ranks(hf: str, variant: Optional[str]) -> Optional[str]:
    """Copy this process's hashes to a temp dir for rank processes if the cache is read-only.

    Returns the new directory, or None if none was needed.
    """
    import tempfile
    from . import digest_memo

    rec = _WEIGHTS_SEEN.get((hf, variant)) or {}
    if not rec.get("memo_readonly"):
        return None
    relay = tempfile.mkdtemp(prefix="esmfold2_opt_weights_memo_")
    for rel, hexdigest in (rec.get("digests") or {}).items():
        digest_memo.digest(os.path.join(hf, rel), relay, refresh=True, hasher=lambda _p, _d=hexdigest: _d)
    os.environ[ENV_WEIGHTS_MEMO_DIR] = relay
    sys.stderr.write(
        f"{LOG} WEIGHTS checksums shared with the rank processes through {relay}/{digest_memo.MEMO_NAME} "
        f"({len(rec.get('digests') or {})} entries) because {rec.get('memo_dir')} is not writable\n"
    )
    return relay


WEIGHTS_PINNED, WEIGHTS_UNKNOWN, WEIGHTS_ABSENT = (
    "pinned sha256 (the pinned checkpoint)",
    "unknown sha256 (not a pinned checkpoint); proceeding",
    "absent",
)


def weights_unknown_words(unknown: List[str]) -> str:
    return (
        f"WEIGHTS unknown: {len(unknown)} file(s) under HF_HOME or at ESMCFOLD_CCD_PATH do not match the checksums in "
        "stock/PINS.json, continuing: "
        + "; ".join(unknown[:4])
        + (f"; +{len(unknown) - 4} more" if len(unknown) > 4 else "")
    )


def weights_pinned_words(hf: str, variant: Optional[str]) -> str:
    from . import digest_memo

    rec = _WEIGHTS_SEEN.get((hf, variant)) or {
        "digests": {},
        "cached": {},
        "dt": 0.0,
        "hashed_bytes": 0,
        "afresh": False,
        "via": "this process",
    }
    dig, cached = rec["digests"], rec["cached"]
    hits = [u for u in cached.values() if u is not None]
    how = []
    if hits:
        how.append(digest_memo.word(f"{len(hits)}", max(hits)))
    if len(dig) > len(hits) or not dig:
        how.append(
            f"{len(dig) - len(hits)} checksummed, {rec['hashed_bytes'] / 2**30:.1f} GiB in {rec['dt']:.1f} s"
            + (" from scratch (check)" if rec["afresh"] else "")
        )
    return (
        f"WEIGHTS pinned sha256: {len(dig)} file(s) for variant {variant or '<any>'} ("
        + ", ".join(f"{os.path.basename(r)}={d[:12]}" for r, d in sorted(dig.items())[:4])
        + (f", +{len(dig) - 4} more" if len(dig) > 4 else "")
        + "); "
        + "; ".join(how)
        + (" via=launcher" if rec.get("via") == "launcher memo" else "")
    )


def data_path_gate(
    env: Optional[dict] = None, variant: Optional[str] = None, pins: Optional[dict] = None
) -> Tuple[Optional[str], List[str]]:
    """Check HF_HOME, the pinned weights files and the CCD path.

    HF_HOME must hold every file the variant loads. A hash mismatch only warns. Returns (rejection
    reason or None, notes).
    """
    env = os.environ if env is None else env
    notes: List[str] = []
    hf, ccd = env.get("HF_HOME"), env.get("ESMCFOLD_CCD_PATH")
    if not hf:
        return (
            (
                "HF_HOME is not set. Set it to the Hugging Face cache with the weights listed in stock/PINS.json. "
                "Nothing is fetched and the default cache is not used"
            ),
            notes,
        )
    if not os.path.isdir(hf):
        return (
            f"HF_HOME={hf} does not exist. Set HF_HOME to the Hugging Face cache that contains the weights listed "
            "in stock/PINS.json",
            notes,
        )
    if ccd and not os.path.isfile(ccd):
        return (
            (
                f"ESMCFOLD_CCD_PATH={ccd} does not exist. Set ESMCFOLD_CCD_PATH to the CCD pickle "
                "listed in stock/PINS.json"
            ),
            notes,
        )
    p = pins if pins is not None else globals()["pins"]()
    from .weights import _plain, newer_snapshot

    for repo in sorted({repo for repo, _rel, _size in pinned_weight_files(p, variant)}):
        if there := newer_snapshot(hf, repo):
            return (
                (
                    f"{_plain(there)} contains a checkpoint in the esm 3.4+ layout, which the required esm version "
                    f"cannot read. Run 'bash run.sh install --weights {shlex.quote(hf)}' to switch to compatible "
                    "weights, and set HF_HUB_OFFLINE=1 when loading the model to prevent this."
                ),
                notes,
            )
    try:
        absent, unknown = weight_files_check(hf, p, variant, env=env)
    except WeightsMemoMiss as e:  # Rank processes rely on hashes computed by the launcher.
        return (f"{e} (cannot continue)", notes)
    if absent:
        return (
            f"HF_HOME={hf} is missing weight files for variant {variant or '<any>'}: "
            + "; ".join(f"{rel} not found" for rel in absent[:6])
            + (f"; +{len(absent) - 6} more" if len(absent) > 6 else ""),
            notes,
        )
    if unknown:
        word = weights_unknown_words(unknown) + (" via=launcher" if in_rank_process(env) else "")
        notes.append(word)
        sys.stderr.write(
            f"{LOG} WARNING: {word}. Fast and big modes can be less accurate with other weights, "
            "so compare a few results with mode exact\n"
        )
    else:
        word = weights_pinned_words(hf, variant)
        notes.append(word)
        if os.environ.get("MODEL_OPT_VERBOSE") == "1":
            sys.stderr.write(f"{LOG} {word}\n")
    rec = _WEIGHTS_SEEN.get((hf, variant)) or {}
    if rec.get("memo_readonly"):
        ro = (
            "WEIGHTS checksums computed in this run are not cached: "
            f"{os.path.join(rec.get('memo_dir') or '?', 'weights_digests.json')} is not writable "
            f"({rec['memo_readonly']}). Set {ENV_WEIGHTS_MEMO_DIR} to a private, writable directory to enable caching"
        )
        notes.append(ro)
        sys.stderr.write(f"{LOG} {ro}\n")
    if not ccd:
        notes.append(
            "ESMCFOLD_CCD_PATH is not set, using ccd.pkl from the model snapshot under HF_HOME (expected "
            "checksum in stock/PINS.json)"
        )
    return None, notes


def _stack_gates(base: dict, p: dict) -> Optional[str]:
    """Check installed packages, the GPU and the data paths.

    Returns the rejection reason or None.
    """
    force = os.environ.get(ENV_FORCE, "") == "1"
    import io
    from ._core_gate import CoreGateRefused, gate as core_gate

    try:  # Check that the importable opt_core meets the minimum version in pyproject.toml.
        facts = core_gate(os.path.join(opt_home(), "pyproject.toml"), stream=io.StringIO())
    except CoreGateRefused as e:
        return e.line.split(" NOT ACTIVE: ", 1)[-1]
    base["core"] = {
        "pinned": dict(facts["pinned"]),
        "installed": {k: facts["installed"].get(k) for k in ("version", "root")},
    }
    from ._producers import refusal as _producers_refusal

    why = _producers_refusal()
    if why:
        return why
    ok, have, why = version_gate(p, force)
    base["upstream"] = have
    if not ok:
        return why
    ok, detail, why = pins_gate(p, force)
    base["upstream_pins"] = detail
    if not ok:
        return why
    # Read metadata only, to avoid importing torch before its allocator is configured.
    why = attn_gate(base, p, metadata_only=True)
    if why:
        return why
    g = gpu_probe_record()
    base["gpu"] = dict(g)
    if g["sm"] is None and not force:
        return (
            f"no CUDA device visible ({g.get('probe')}). The optimizations require an NVIDIA GPU. Set "
            f"{ENV_FORCE}=1 to apply them anyway"
        )
    if g["sm"] is None:
        sys.stderr.write(
            f"{LOG} WARNING: no CUDA device visible. {ENV_FORCE}=1 is set, enabling the optimizations anyway\n"
        )
    if base["target_gpu"] and g["name"] and base["target_gpu"].lower() not in g["name"].lower():
        base.setdefault("notes", []).append(
            f"MODEL_OPT_TARGET_GPU={base['target_gpu']} does not match the GPU ({g['name']})"
        )
    why, notes = data_path_gate(variant=base.get("variant"), pins=p)
    base.setdefault("notes", []).extend(notes)
    return why


def attn_gate(base: dict, p: dict, environ: Optional[dict] = None, metadata_only: bool = False) -> Optional[str]:
    """Record the attention backend settings and enforce ESMFOLD2_OPT_REQUIRE_FAST_ENV.

    With `metadata_only`, read package metadata only, without importing torch or upstream. Returns
    the rejection reason or None.
    """
    from . import attn as _attn

    environ = os.environ if environ is None else environ
    image = (p or {}).get("image") or {}
    try:
        if metadata_only or base.get("dry_run"):
            base["attn_metadata"] = _attn.metadata_words()
            return _attn.require_refusal_metadata(environ=environ, image=image)
        try:
            st = _attn.state(load=True)
        except ImportError as e:
            st = _attn.state()
            base.setdefault("notes", []).append(
                f"failed to read the attention and ESMC acceleration settings: {type(e).__name__}: {e}"
            )
        base["attn"] = st
        return _attn.require_refusal(st, environ=environ, image=image)
    except ValueError as e:  # ESMFOLD2_OPT_REQUIRE_FAST_ENV has a value other than 1 or 0.
        return str(e)


def _gates(base: dict, variant: Optional[str]) -> Tuple[Optional[str], Optional[dict]]:
    """Run the initial activation checks and return (rejection reason or None, pins)."""
    why, p = _path_gates(base, variant)
    if why:
        return why, p
    return _stack_gates(base, p), p


# (environment variable, report key) pairs for the CUDA graph settings.
GRAPH_SWITCH_KEYS = (
    ("EF2_GRAPH_BUDGET_TOKENS", "graph_budget_tokens"),
    ("EF2_GRAPH_LRU_SAMPLER", "graph_lru_sampler"),
    ("EF2_GRAPH_BUDGET_TOKENS_TRUNK", "graph_budget_tokens_trunk"),
    ("EF2_GRAPH_BUDGET_TOKENS_ENCODER", "graph_budget_tokens_encoder"),
    ("EF2_GRAPH_BUDGET_TOKENS_SAMPLER", "graph_budget_tokens_sampler"),
    ("EF2_RECYCLE_GRAPH_MAX_TOKENS", "recycle_graph_max_tokens"),
    ("EF2_GRAPH_CAPTURE", "graph_capture"),
)
SITE_KEYS = ("graph_budget_tokens_trunk", "graph_budget_tokens_encoder", "graph_budget_tokens_sampler")


def effective_graph_settings(res, environ=None) -> dict:
    """Return the CUDA graph settings in effect, each with its source.

    Precedence: mode override, caller environment, package default, driver default.
    """
    from .modes import GRAPH_ENV_DEFAULTS as _D

    _P = package_graph_defaults(res, environ)
    environ = os.environ if environ is None else environ
    overrides = dict(getattr(res, "overrides", None) or {})
    out = {}
    for env_name, key in GRAPH_SWITCH_KEYS:
        if env_name in overrides:
            val, src = overrides[env_name], "mode"
        elif (environ.get(env_name) or "").strip():
            val, src = environ[env_name].strip(), "env"
        elif env_name in _P:
            val, src = _P[env_name], "package"
        else:
            val, src = _D[env_name], "default"
        try:
            val = int(val)
        except (TypeError, ValueError):
            val = str(val)
        out[key] = val
        out[key + "_source"] = src
    for key in SITE_KEYS:  # Negative trunk, encoder and sampler budgets fall back to `graph_budget_tokens`.
        v = out[key]
        out[key + "_effective"] = v if isinstance(v, int) and v >= 0 else out["graph_budget_tokens"]
    return out


def package_graph_defaults(res, environ=None) -> dict:
    """Return the package's default graph budgets for the resolved mode."""
    from .modes import (
        PACKAGE_GRAPH_DEFAULTS,
        PACKAGE_GRAPH_BUDGET_FULL,
        FULL_BUDGET_MODES,
        FULL_BUDGET_SERVER_VARIANT,
        PACKAGE_GRAPH_BUDGET_FASTMODEL,
        FASTMODEL_BUDGET_SERVER_VARIANT,
        PACKAGE_GRAPH_BUDGET_SAMPLER,
        ENV_GRAPH_BUDGET,
    )

    environ = os.environ if environ is None else environ
    out = dict(PACKAGE_GRAPH_DEFAULTS)
    mode, sv = getattr(res, "mode", None), getattr(res, "server_variant", None)
    if mode in FULL_BUDGET_MODES and sv == FULL_BUDGET_SERVER_VARIANT:
        out.update(PACKAGE_GRAPH_BUDGET_FULL)
    caller_global = (environ.get(ENV_GRAPH_BUDGET) or "").strip() or (getattr(res, "overrides", None) or {}).get(
        ENV_GRAPH_BUDGET
    )
    if mode in FULL_BUDGET_MODES and sv == FASTMODEL_BUDGET_SERVER_VARIANT and not caller_global:
        out.update(PACKAGE_GRAPH_BUDGET_FASTMODEL)
    if mode in FULL_BUDGET_MODES and getattr(res, "line", None) is None and not caller_global:
        out.update(PACKAGE_GRAPH_BUDGET_SAMPLER)
    return out


def package_graph_exports(res, environ=None) -> dict:
    """Return the package graph defaults that neither the mode nor the caller sets."""
    eff = effective_graph_settings(res, environ)
    return {env_name: str(eff[key]) for env_name, key in GRAPH_SWITCH_KEYS if eff[key + "_source"] == "package"}


def activation_exports(res, environ=None) -> dict:
    """Return the mode overrides and package graph defaults that activation exports."""
    out = dict(getattr(res, "overrides", None) or {})
    out.update(package_graph_exports(res, environ))
    return out


def _resolution_fields(res: Resolution, cc: Optional[str], kit: str) -> dict:
    key = kernel_key(cc)
    out = {
        "server_mode": res.server_mode,
        "server_line": describe_line(res),
        "line": res.line,
        "server_entry": list(res.entry),
        "composition": res.composition,
        "effective": effective_graph_settings(res),
        "overrides": res.overrides,
        "levers_planned": res.levers_for_variant,
        "levers_not_for_variant": res.levers_not_for_variant,
        "levers_unknown": res.levers_unknown,
        "server_variant": res.server_variant,
        "levers_dropped": list(res.drop),
        "ablate": list(res.ablate),
        "ablate_tokens": list(res.ablate_tokens),
        "knobs": dict(res.knobs),
        "levers_off": list(res.levers_off),
        "levers_not_for_route": dict(res.not_for_route),
        "n_gpu": res.n_gpu,
        "levers_not_for_class": dict(res.not_for_class),
        "class_cc": res.cc,
        "use_msa": VARIANT_USES_MSA.get(res.variant) if res.variant else None,
        "kernel_key": key,
        "stack_key": stack_key(cc),
        "jit_cache_key": jit_cache_key(cc=cc or "unknown", strict=False),
        "sys_path": kit_sys_path(kit),
    }
    return out


def _dry_run(mode: str, variant: Optional[str], strict: bool, line: Optional[str] = None) -> dict:
    """Resolve, check and report without applying anything.

    Failed upstream version and GPU checks are reported as `would_refuse`, so `check` runs without a
    full installation.
    """
    base = _base(mode, variant)
    base["dry_run"] = True
    if mode == "off":
        rep = dict(
            base,
            reason=(
                "mode off: stock esmfold2 (the upstream API in a clean subprocess; no "
                "environment set, no lever applied)"
            ),
            weights=weights_status(variant, pins() if os.path.isfile(pins_path()) else None),
        )
        _report.log_activation(rep)
        rep["logged"] = True
        return rep
    why, p = _path_gates(base, variant)
    if why:
        rep = dict(base, reason=why)
        _report.log_activation(rep)
        rep["logged"] = True
        if strict:
            raise ActivationError(why)
        return rep
    would_refuse = _stack_gates(base, p)
    kit = base["kit_home"]
    try:
        res = resolve(
            mode, variant, kit, line=line, ablate=ablation_text(), n_gpu=_report.N_GPU["P"], cc=class_cc(base)
        )
    except Exception as e:  # noqa: BLE001
        from opt_core.oom import is_oom

        if is_oom(e):
            raise
        rep = dict(base, reason=f"failed to resolve the mode from the kit's mode table: {e!r}")
        _report.log_activation(rep)
        rep["logged"] = True
        if strict:
            raise ActivationError(rep["reason"])
        return rep
    fields = _resolution_fields(res, base["gpu"].get("cc"), kit)
    notes = list(base.get("notes", [])) + res.notes + [n for n in (ablation_foreign_note(),) if n]
    present = [k for k in SWITCHES if k in os.environ]
    if present:
        notes.append(f"the environment sets {present}, which activation removes so that the mode's own settings apply")
    rep = dict(
        base,
        **fields,
        levers_applied=list(fields["levers_planned"]),
        levers_fallback=[],
        partial=[],
        levers_unavailable=[],
        env=activation_exports(res),
        unset=present,
        weights=weights_status(variant, p),
        notes=notes,
        would_refuse=would_refuse,
        reason=("dry run: resolved, but activation would fail: " + would_refuse)
        if would_refuse
        else "dry run: mode resolved and checked, nothing applied",
    )
    if (
        would_refuse
        or any(not note.startswith("WEIGHTS pinned") for note in notes)
        or os.environ.get("MODEL_OPT_VERBOSE") == "1"
    ):
        _report.log_activation(rep)
    rep["logged"] = True
    if strict and would_refuse:
        raise ActivationError(would_refuse)
    return rep


def graph_lines_alloc_export(notes: list) -> dict:
    """Set the expandable-segments allocator policy for CUDA graph modes before any CUDA work.

    This avoids fragmentation around the graph pools, which can make a repeated large fold run out
    of memory.
    """
    from opt_core.mem import MemLeverRefused, torch_alloc

    try:
        return dict(torch_alloc.export(_big.ALLOC_POLICY, None, lever="es", graphs_on=True, allow_with_graphs=True))
    except MemLeverRefused as e:
        notes.append(f"failed to set the allocator policy: {e}")
        return {"alloc": _big.ALLOC_POLICY, "alloc_conf": _big.ALLOC_CONF_XL, "alloc_export": f"kept: {e}"}


def activate(
    mode: str,
    variant: Optional[str] = None,
    strict: bool = False,
    trigger: Optional[str] = None,
    dry_run: bool = False,
    line: Optional[str] = None,
) -> dict:
    """Apply a mode once per process and return the activation report.

    Args:
        strict: Raise ActivationError when activation is rejected or fails.
        line: Named configuration of mode `big`, or None for the default.
    """
    global _REPORT
    mode = (mode or "").strip().lower()
    line = (line or "").strip().lower() or None
    if mode not in MODES:
        if strict:
            rep = dict(_base(mode, variant, trigger), reason=f"unknown mode {mode!r}; expected one of {MODES}")
            _report.log_activation(rep)
            raise ActivationError(rep["reason"])
        raise ValueError(f"unknown mode {mode!r}; expected one of {MODES}")
    if not dry_run:
        _disarm_autoload()
    if not dry_run and _REPORT is not None and (_REPORT.get("active") or _REPORT.get("apply_failed")):
        req_variant = check_variant(variant) or _REPORT.get("variant")
        if (
            _REPORT.get("mode") == mode
            and req_variant == _REPORT.get("variant")
            and (line is None or line == _REPORT.get("line"))
        ):
            return dict(_REPORT)
        reason = (
            f"already active as mode={_REPORT.get('mode')} variant={_REPORT.get('variant')}. A process can run only "
            "one mode and one variant. Restart to change them"
        )
        if strict:
            raise ActivationError(reason)
        requested = {"mode": mode, "variant": variant}
        return dict(_REPORT, active=False, refused=True, requested=requested, reason=reason, logged=False)
    try:
        variant = _effective_variant(variant)
    except ValueError as e:
        if dry_run or not strict:
            rep = dict(_base(mode, variant, trigger), reason=str(e), dry_run=dry_run)
            _report.log_activation(rep)
            rep["logged"] = True
            if not dry_run:
                _REPORT = dict(rep)
            return rep
        raise ActivationError(str(e)) from e
    if dry_run:
        return _dry_run(mode, variant, strict, line)
    if _ACTIVATING:
        return {
            "active": False,
            "mode": mode,
            "variant": variant,
            "reason": "activation in progress (re-entrant call ignored)",
        }
    try:
        return _activate_locked(mode, variant, strict, trigger, line)
    except ImportError as e:
        missing = getattr(e, "name", None) or str(e)
        kind = "core_missing" if str(missing).split(".")[0] == "opt_core" else "import_failed"
        reason = (
            f"{kind}:{missing} ({e}). The kit requires opt_core. Install it with: pip install -e "
            "common/opt_core -e esmfold2/opt"
        )
        try:
            rep = dict(_base(mode, variant, trigger), reason=reason, apply_failed=True)
        except ImportError:  # _base may import the missing modules itself, so fall back to a minimal report.
            rep = {
                "active": False,
                "mode": mode,
                "variant": variant,
                "trigger": trigger,
                "package_version": __version__,
                "reason": reason,
                "apply_failed": True,
            }
        if not (_REPORT or {}).get("logged"):
            _report.log_activation(rep)
        rep["logged"] = True
        _REPORT = dict(rep)
        if strict:
            raise ActivationError(reason) from e
        return dict(rep)


def _disarm_autoload() -> None:
    from . import _autoload

    _autoload.disarm()


def _activate_locked(
    mode: str, variant: Optional[str], strict: bool, trigger: Optional[str], line: Optional[str] = None
) -> dict:
    global _ACTIVATING
    _ACTIVATING = True
    try:
        return _activate_body(mode, variant, strict, trigger, line)
    finally:
        _ACTIVATING = False


def _activate_body(
    mode: str, variant: Optional[str], strict: bool, trigger: Optional[str], line: Optional[str] = None
) -> dict:
    global _REPORT
    base = _base(mode, variant, trigger)
    if mode == "off":
        _REPORT = dict(
            base,
            reason=(
                "mode off: stock esmfold2 (the upstream API in a clean subprocess; no "
                "environment set, no lever applied)"
            ),
        )
        return dict(_REPORT)

    def refuse(reason: str) -> dict:
        global _REPORT
        _REPORT = dict(base, reason=reason)
        _report.log_activation(_REPORT)
        _REPORT["logged"] = True
        if strict:
            raise ActivationError(reason)
        return dict(_REPORT)

    why, p = _gates(base, variant)
    if why:
        return refuse(why)
    chk = register_instance_counter()
    if chk["n"]:  # Reject activation if a model already exists.
        return refuse(
            f"{chk['n']} ESMFold2Model instance(s) already exist in this process ({chk['method']}). Call enable() "
            "before creating a model, or that model runs without the optimizations"
        )
    applied = kit_levers_applied()
    if applied:
        return refuse(
            f"kit optimizations already applied in this process by {applied}: enable() cannot take over a process "
            "that the kit's own modules configured"
        )
    kit = base["kit_home"]
    try:
        res = resolve(
            mode, variant, kit, line=line, ablate=ablation_text(), n_gpu=_report.N_GPU["P"], cc=class_cc(base)
        )
    except Exception as e:  # noqa: BLE001
        from opt_core.oom import is_oom

        if is_oom(e):
            raise  # Propagate out-of-memory errors instead of reporting a rejection.
        return refuse(f"failed to resolve the mode from the kit's mode table: {e!r}")
    notes = list(base.get("notes", [])) + res.notes + [n for n in (ablation_foreign_note(),) if n]
    if chk["method"] == "gc":
        notes.append(f"{MODEL_CLASS} instances are counted by a gc scan: the class could not be wrapped")
    for m in ("ef2_server", "ef2_opt", "ef2_w4", "ef2_msa", "ef2_mk_sampler"):
        if m in sys.modules:
            notes.append(f"{m} was imported before activation")
    torch_mod = sys.modules.get("torch")
    if torch_mod is not None and getattr(getattr(torch_mod, "cuda", None), "is_initialized", lambda: False)():
        notes.append("CUDA was initialized before activation, so allocator settings cannot take effect in this process")
    # Unset EF2_MK and EF2_MSA, which would override the mode.
    dropped = {k: os.environ.pop(k) for k in SWITCHES if k in os.environ}
    if dropped:
        notes.append(f"removed {sorted(dropped)} from the environment so that the mode's own settings apply")
    exports = activation_exports(res)
    os.environ.update(exports)
    # A caller's EF2_CONF_PER_SAMPLE=0 takes precedence.
    if res.composition.get("conf_per_sample") and os.environ.get("EF2_CONF_PER_SAMPLE", "") != "0":
        os.environ["EF2_CONF_PER_SAMPLE"] = "1"
    # Mode `big` warns instead of failing if its allocator policy can't be exported.
    if res.composition.get("alloc_strict"):
        try:
            base["alloc"] = _big.alloc_export()
        except ActivationError as e:
            if "expandable_segments:True" not in os.environ.get("PYTORCH_CUDA_ALLOC_CONF", ""):
                from opt_core import lost

                lost.go_on(LOG, mode, {"expandable_segments": str(e)})
            base["alloc"] = graph_lines_alloc_export(notes)
    else:  # Otherwise, export the same allocator policy, but continue if that fails.
        base["alloc"] = graph_lines_alloc_export(notes)
    why = attn_gate(base, p)  # Must follow the allocator setup, since importing upstream may initialize CUDA.
    if why:
        for k in exports:  # Unset the mode overrides and graph defaults on rejection.
            os.environ.pop(k, None)
        os.environ.update(dropped)
        base["notes"] = notes
        return refuse(why)
    os.environ[ENV_MODE] = mode  # Child processes autoload the same mode and variant.
    os.environ[ENV_VARIANT] = variant
    entries = kit_sys_path(kit)
    _install_sys_path(entries)
    _report.register_exit_tally()
    try:
        srv = importlib.import_module("ef2_server")
        live = srv.MODES.get(res.server_mode)
        if live is None or tuple(live) != tuple(res.entry):
            raise ActivationError(
                f"kit mode table disagrees with its file: MODES[{res.server_mode!r}] = {live!r}, expected {res.entry!r}"
            )
        _install_hook()
        if mode in ("fast", "big"):
            from . import nan_atom, stray_hydrogens

            nan_atom.install()
            stray_hydrogens.install()
    except Exception as e:  # noqa: BLE001
        from opt_core.oom import is_oom

        if is_oom(e):
            raise
        _REPORT = dict(
            base, apply_failed=True, reason=f"failed to enable the optimizations: {e!r}", env=dict(exports), notes=notes
        )
        _report.log_activation(_REPORT)
        _REPORT["logged"] = True
        if strict:
            raise ActivationError(_REPORT["reason"]) from e
        return dict(_REPORT)
    try:
        g = torch_gpu_info()
        cur = base.get("gpu") or {}
        base["gpu"] = {
            "name": cur.get("name") or g["name"],
            "sm": cur.get("sm") or g["sm"],
            "cc": cur.get("cc") or g["cc"],
            "probe": cur.get("probe") if cur.get("name") else g["probe"],
            "torch": g,
        }
        if cur.get("cc") and g["cc"] and cur["cc"] != g["cc"]:
            notes.append(
                f"GPU probes disagree: {cur.get('probe')} reports {cur.get('name')} (cc {cur['cc']}), torch reports "
                f"{g['name']} (cc {g['cc']})"
            )
    except Exception as e:  # noqa: BLE001
        notes.append(f"torch GPU probe failed: {e!r}")
    fields = _resolution_fields(res, base["gpu"].get("cc"), kit)
    _REPORT = dict(
        base,
        active=True,
        **fields,
        levers_applied=[],
        levers_fallback=[],
        levers_substituted={},
        partial=[],
        levers_unavailable=[],
        fallback_reasons={},
        applied="deferred",
        env=dict(exports),
        unset=sorted(dropped),
        weights=weights_status(variant, p),
        notes=notes,
        resolution=res,
    )
    _report.log_activation(_REPORT)
    _REPORT["logged"] = True
    return dict(_REPORT)


SEED_GUARD = {"installed": 0, "smiles_inputs": 0, "smiles_calls": 0}


def _has_a_generator(x) -> bool:
    """Return whether the input contains an iterator, which can be read only once."""
    return any(
        hasattr(getattr(x, key, None), "__next__") for key in ("sequences", "modifications", "covalent_bonds")
    ) or any(map(_has_a_generator, getattr(x, "sequences", None) or ()))


def smiles_chain_ids(input) -> list:
    return [getattr(ch, "id", None) for ch in (getattr(input, "sequences", None) or []) if getattr(ch, "smiles", None)]


def guard_feature_cache(builder) -> bool:
    """Bypass the feature cache for inputs with SMILES ligands.

    Upstream seeds SMILES conformer generation, but the cache ignores the seed and would reuse one
    seed's features for another. Returns whether the guard was installed.
    """
    if (
        builder is None
        or not getattr(builder, "_ef2opt_fc", False)
        or getattr(builder, "_esmfold2_opt_seed_guard", False)
    ):
        return False
    cached, uncached, seen, lent = builder.prepare_input, type(builder).prepare_input, set(), {}

    @functools.wraps(cached)
    def prepare_input(input, seed=None, device=None):
        if _has_a_generator(input):
            return uncached(builder, input, seed=seed, device=device)
        ids = smiles_chain_ids(input)
        if not ids:
            if any(getattr(tensor(), "_version", was) != was for tensor, was in [*lent.values()]):
                _report.cache_clear()  # A hook edited a cached feature.
                lent.clear()
            made = cached(input, seed=seed, device=device)
            caller = sys._getframe(1)
            known = caller.f_globals.get("__name__", "").startswith(("esm.", "esmfold2_opt."))
            if not known or caller.f_code.co_name == "__call__":  # User code may edit what it gets.
                return copy.deepcopy(made)
            for tensor in made[0].values():
                if hasattr(tensor, "is_inference") and not tensor.is_inference():
                    lent[id(tensor)] = weakref.ref(tensor, lambda _, key=id(tensor): lent.pop(key, 0)), tensor._version
            return made
        SEED_GUARD["smiles_calls"] += 1
        if id(input) not in seen:
            seen.add(id(input))
            SEED_GUARD["smiles_inputs"] += 1
            sys.stderr.write(
                f"{_report.PREFIX} feature_cache: skipped for SMILES ligand chain(s) "
                f"{','.join(map(str, ids))}. ESMFold2 seeds the conformer generation, so features are "
                "computed for each seed and never reused across seeds\n"
            )
            sys.stderr.flush()
        return uncached(builder, input, seed=seed, device=device)

    builder.prepare_input = prepare_input
    builder._esmfold2_opt_seed_guard = True
    SEED_GUARD["installed"] += 1
    return True


@contextlib.contextmanager
def _outside_inference_mode(model):
    """On CUDA, clone inference-mode weights, which lack version counters."""
    if getattr(getattr(model, "device", None), "type", None) != "cuda":
        yield
        return
    import torch

    grad = torch.is_grad_enabled()
    with torch.inference_mode(False), torch.set_grad_enabled(grad):
        for module in model.modules():
            for name, weight in module._parameters.items():
                if weight is not None and weight.is_inference():
                    module._parameters[name] = torch.nn.Parameter(weight.detach().clone(), weight.requires_grad)
        yield


def _unwrapped(model):
    """Return the ESMFold2 model inside a wrapper."""
    layers = model.modules() if hasattr(model, "_modules") else ()
    return next((layer for layer in layers if "structure_head" in layer._modules), model)


def _install_hook() -> None:
    """Wrap ESMFold2InputBuilder.fold to configure each model at its first fold."""
    if _HOOK["installed"]:
        return
    from esm.models.esmfold2.processor import ESMFold2InputBuilder
    from opt_core.gates import wait_for
    from . import det

    det.settle_arctan()  # Must run before prepare_input, which may be called before any fold.
    orig = ESMFold2InputBuilder.fold

    @functools.wraps(orig)
    def fold(self, model, input, *args, **kwargs):
        # Unwrap torch.compile(model), which can't trace the kit anyway.
        if type(model).__name__ == "OptimizedModule" and not any(
            map(vars(model).get, ("_forward_hooks", "_forward_pre_hooks"))
        ):
            model = model._orig_mod
        given, model = model, _unwrapped(model)
        device = getattr(model, "device", None)  # The kit's buffers and kernels belong to the first model's GPU.
        elsewhere = getattr(device, "type", None) == "cuda" and _HOOK.setdefault("device", device) != device
        if id(model) not in _CONFIGURED and not elsewhere and _REPORT is not None and _REPORT.get("active"):
            torch = sys.modules.get("torch")
            # Keep apply_to() from changing the fold's RNG state on CUDA.
            with torch.random.fork_rng([model.device]) if getattr(
                getattr(model, "device", None), "type", None
            ) == "cuda" else contextlib.nullcontext(), _outside_inference_mode(model):
                apply_to(model, self, trigger="fold")
            _report.release_before_large_inputs(model)
        per_sample = getattr(sys.modules.get("ef2_conf"), "_STATE", {})
        per_sample["in_fold"] = threading.get_ident()  # fold() doesn't use the raw PAE and PDE logits.
        try:
            result = orig(self, given, input, *args, **kwargs)
        finally:
            per_sample["in_fold"] = None
        # The `pred` command warns after its last fold instead.
        if _CONFIGURED.get(id(model), {}).get("trigger", "pred") != "pred":
            warn_of_refusals((_REPORT or {}).get("mode"))
        return result

    @functools.wraps(orig)
    def in_turn(self, model, *args, _turn=threading.RLock(), **kwargs):
        # Serialize folds, which would otherwise share graph buffers.
        # Make the model's GPU current, since kernels and CUDA graphs use the current device.
        device = getattr(model, "device", None)
        on_its_gpu = (
            sys.modules["torch"].cuda.device(device)
            if getattr(device, "type", None) == "cuda"
            else contextlib.nullcontext()
        )
        with wait_for(_turn), on_its_gpu:
            return fold(self, model, *args, **kwargs)

    ESMFold2InputBuilder.fold = in_turn
    _HOOK.update(installed=True, original=orig, owner=ESMFold2InputBuilder)


def apply_to(model, builder=None, trigger: str = "explicit", samples: int = 1, out_dir: Optional[str] = None) -> dict:
    """Install the active mode's optimizations on `model`.

    Idempotent per model. `samples` is the fold's num_diffusion_samples.
    """
    global _REPORT
    if _REPORT is None or not _REPORT.get("active"):
        raise ActivationError("apply_to: no active mode (call esmfold2_opt.enable(mode, variant) first)")
    model = _unwrapped(model)
    if id(model) in _CONFIGURED:
        return dict(_CONFIGURED[id(model)])
    res: Resolution = _REPORT["resolution"]
    srv = sys.modules["ef2_server"]
    if os.environ.get(ENV_MODE) != res.mode:  # configure() chooses the mode's kernels from this variable.
        os.environ[ENV_MODE] = res.mode
        sys.stderr.write(
            f"{_report.PREFIX} NOTE: {ENV_MODE} was changed or unset after the kit was enabled, so it was reset to "
            f"{res.mode}. To stop a child process from inheriting it, omit it from the child's environment.\n"
        )
    from . import watch

    finish_watching = (
        watch.begin(model) if trigger != "pred" and hasattr(model, "register_forward_hook") else lambda: None
    )

    def add_fixes() -> None:
        if (
            res.mode in ("fast", "big")
            and getattr(model, "msa_encoder", None) is not None
            and hasattr(model, "register_forward_hook")
        ):
            from . import modified_residues

            modified_residues.install(model)
        guard_feature_cache(builder)

    def gave_way(error: Exception) -> bool:  # A script's fold() goes on with upstream's code.
        if trigger != "fold" or not hasattr(model, "register_forward_hook"):
            return False
        from opt_core.lost import raise_if_from_a_signal

        add_fixes()
        _CONFIGURED[id(model)] = {"trigger": trigger}
        _REPORT.update(applied="failed", reason=repr(error))
        finish_watching(f"the kit's setup failed ({type(error).__name__}: {error})")
        raise_if_from_a_signal(error)
        return True

    from .modes import KIT_MODES as _KIT_MODES, kit_mode as _kit_mode

    km = _kit_mode(res.mode, res.line) if res.mode in _KIT_MODES else None
    calls = []
    if km is not None and km.backend:
        from .stock_fold import model_calls as _model_calls

        calls = _model_calls(None, km.backend)
        for name, value in calls:
            getattr(model, name)(value)
        _REPORT = dict(_REPORT, model_calls=[list(c) for c in calls])
    try:
        mem = _big.apply(model, res, samples, out_dir)
    except ActivationError as e:
        if gave_way(e):
            return {}
        _REPORT = dict(_REPORT, apply_failed=True, active=False, reason=str(e))
        _report.log_activation(_REPORT)
        _REPORT["logged"] = True
        raise
    if mem:
        _REPORT = dict(_REPORT, **mem)
    try:
        desc = srv.configure(model, res.server_mode, builder, off=res.levers_off, knobs=res.knobs)
    except Exception as e:  # noqa: BLE001
        from opt_core.oom import is_oom

        if is_oom(e):
            raise
        if gave_way(e):
            return {}
        _REPORT = dict(
            _REPORT, apply_failed=True, active=False, reason=f"ef2_server.configure({res.server_mode!r}) raised {e!r}"
        )
        _report.log_activation(_REPORT)
        _REPORT["logged"] = True
        raise ActivationError(_REPORT["reason"]) from e
    add_fixes()
    if hasattr(model, "register_forward_hook"):
        from . import float16

        float16.install(model, res.knobs, can_rerun=trigger == "pred" and res.n_gpu == 1)
    rec = classify(res, model, desc)
    rec.update(
        trigger=trigger,
        model_index=len(_CONFIGURED),
        has_msa_encoder=getattr(model, "msa_encoder", None) is not None,
        seed_guard=dict(SEED_GUARD),
    )
    _CONFIGURED[id(model)] = rec
    finish_watching()
    models = list(_REPORT.get("models") or []) + [
        {k: rec[k] for k in ("model_index", "trigger", "has_msa_encoder", "levers_applied", "levers_fallback")}
    ]
    union_fb = sorted({n for m in models for n in m["levers_fallback"]})
    _REPORT = dict(
        _REPORT,
        applied="configured",
        models=models,
        levers_applied=rec["levers_applied"],
        levers_fallback=rec["levers_fallback"],
        levers_substituted=rec["levers_substituted"],
        fallback_reasons=rec["fallback_reasons"],
        levers_not_in_variant=rec["levers_not_for_variant"],
        levers_deferred=list(rec["levers_deferred"]),
        partial=list(union_fb),
        levers_unavailable=union_fb,
        configure_desc=desc,
        kit_records=rec["kit_records"],
    )
    from . import attn as _attn

    rec["attn"] = _attn.state(model)
    _CONFIGURED[id(model)] = rec
    _REPORT = dict(_REPORT, attn=rec["attn"])
    if _REPORT.get("partial") or os.environ.get("MODEL_OPT_VERBOSE") == "1":
        sys.stderr.write(_report.applied_line(_REPORT, rec) + "\n")
    else:
        sys.stderr.write(
            f"{LOG} Running with --mode {_REPORT.get('mode')}."
            + (
                "\n"
                if _REPORT.get("class_cc") in (None, "8.0", "9.0")
                else " These optimizations have not been tested on this GPU.\n"
            )
        )
    if trigger != "pred":
        warn_of_lost(_REPORT, union_fb)
    # With ESMFOLD2_OPT_REQUIRE_FAST_ENV=1, exit unless flash-attn and Transformer Engine are in use.
    why = _attn.require_refusal(rec["attn"], image=(pins() or {}).get("image"))
    if why:
        sys.stderr.write(_report.not_active_line(why) + "\n")
        raise SystemExit(_report.EXIT_NOT_ACTIVE)
    _attn.warn_of_slow_paths(LOG, rec["attn"])
    from opt_core.report import print_status

    print_status(*_report.lever_lines(_REPORT, rec, include_deferred=False))
    sys.stderr.flush()  # Deferred optimizations are logged later by settle_route().
    return dict(rec)


def settle_route(route: dict, model=None) -> dict:
    """Record which deferred row-chunking optimizations `rowpair.install_rank` installed.

    Those not enabled in `route` are recorded as fallbacks. Returns the updated report, or {} when
    no mode is active.
    """
    global _REPORT
    if _REPORT is None or not _REPORT.get("active"):
        return {}
    on = dict((route or {}).get("levers") or {})
    why = dict((route or {}).get("why") or {})
    rep = dict(_REPORT)
    deferred = [n for n in (rep.get("levers_deferred") or []) if n not in (rep.get("levers_applied") or [])]
    applied = list(rep.get("levers_applied") or [])
    fallback = list(rep.get("levers_fallback") or [])
    reasons = dict(rep.get("fallback_reasons") or {})
    partial = set(rep.get("partial") or [])
    for n in deferred:
        if on.get(n):
            applied.append(n)
        else:
            fallback.append(n)
            partial.add(n)
            reasons[n] = str(why.get(n) or "rowpair.install_rank did not enable it")
    rep.update(
        levers_applied=applied,
        levers_fallback=fallback,
        fallback_reasons=reasons,
        partial=sorted(partial),
        levers_unavailable=sorted(set(rep.get("levers_unavailable") or []) | (partial & set(deferred))),
        levers_deferred=[],
        route_levers=on,
    )
    rec = dict(_CONFIGURED.get(id(model)) or {}) if model is not None else {}
    rec.update(levers_applied=applied, levers_fallback=fallback, fallback_reasons=reasons, levers_deferred=[])
    if model is not None and id(model) in _CONFIGURED:
        _CONFIGURED[id(model)] = dict(
            _CONFIGURED[id(model)],
            levers_applied=applied,
            levers_fallback=fallback,
            fallback_reasons=reasons,
            levers_deferred=[],
        )
    _REPORT = rep
    names = set(deferred)
    lines = [l for l in _report.lever_lines(rep, rec) if any((" name=%s " % n) in l + " " for n in names)]
    if lines:
        sys.stderr.write("".join(l + "\n" for l in lines))
        sys.stderr.flush()
    return dict(rep)


def _install_info(desc: str) -> Optional[dict]:
    m = re.search(r"ef2_opt\.install\(\[.*?\]\) -> (\{.*\})", desc or "")
    if not m:
        return None
    try:
        v = ast.literal_eval(m.group(1))
        return v if isinstance(v, dict) else None
    except Exception:
        return None


def kit_records(model) -> dict:
    """Collect the kit modules' own state after configure()."""
    out: dict = {}
    w4 = sys.modules.get("ef2_w4")
    if w4 is not None:
        try:
            out["w4"] = w4.describe()
        except Exception as e:  # noqa: BLE001
            out["w4"] = {"error": repr(e)}
    msa = sys.modules.get("ef2_msa")
    if msa is not None:
        st = getattr(msa, "_STATE", None)
        out["msa"] = {k: v for k, v in st.items() if k != "models"} if isinstance(st, dict) else None
        out["msa_models"] = len(st.get("models") or []) if isinstance(st, dict) else None
    try:
        dm = model.structure_head.diffusion_module
        out["mk"] = bool(getattr(dm, "_mk_enabled", False))
    except Exception:
        out["mk"] = None
    for field_name, mod_name, reader in (
        ("atom", "ef2_atom", lambda m: m.groups_on()),
        ("feats", "ef2_feats", lambda m: bool(m.active())),
        ("msa2", "ef2_msa_v2", lambda m: list(m.levers_on())),
        ("pair", "ef2_pair_v2", lambda m: m.levers_on()),
        ("cute", "ef2_transition_cute", lambda m: m.levers_on()),
        ("hoist", "ef2_hoist", lambda m: dict(m.stats().get("levers") or {})),
        ("dit", "ef2_dit", lambda m: m.levers_on()),
        ("ln", "ef2_xln", lambda m: m.levers_on()),
        ("xte", "ef2_xte", lambda m: m.levers_on()),
    ):
        mod = sys.modules.get(mod_name)
        if mod is None:
            continue
        try:
            out[field_name] = reader(mod)
        except Exception as e:  # noqa: BLE001
            out[field_name] = {"error": repr(e)}
    return out


def classify(res: Resolution, model, desc: str) -> dict:
    """Sort planned optimizations into applied, fallback, deferred, substituted and out of scope."""
    recs = kit_records(model)
    info = _install_info(desc) or {}
    w4 = recs.get("w4") if isinstance(recs.get("w4"), dict) else {}
    disabled = {str(k).lower(): v for k, v in ((w4.get("device") or {}).get("disabled") or {}).items()}
    msa_state = recs.get("msa") or {}
    has_msa_enc = getattr(model, "msa_encoder", None) is not None
    applied, fallback, why, substituted, out_of_scope = [], [], {}, {}, {}
    deferred = []  # Row-chunking optimizations for n_gpu > 1 are installed later and checked in settle_route().
    for name in res.levers_for_variant:
        lv = LEVERS[name]
        kind, key = lv.probe
        ok = False
        if kind == "rc":
            deferred.append(name)
            continue
        if kind == "base":
            ok = "set_kernel_backend('fused')" in (desc or "")
        elif kind == "opt":
            ok = bool(info.get(key)) if info else (f"'{key}'" in (desc or ""))
            if name == "msa" and not has_msa_enc:
                ok = False
                why[name] = "model has no msa_encoder"
        elif kind == "w4":
            ok = bool(w4.get(key))
            if name in disabled:
                ok = False
                why[name] = disabled[name]
            elif name == "tx" and not ok and (cause := (w4.get("tx_state") or {}).get("why")):
                why[name] = cause
        elif kind == "msa":
            if not has_msa_enc:
                ok = False
                why[name] = "model has no msa_encoder (Fast variant), skipping"
            else:
                ok = bool(msa_state.get(key))
        elif kind == "mk":
            ok = bool(recs.get("mk"))
        elif kind in ("atom", "pair", "cute", "hoist", "dit", "ln", "xte"):
            rec = recs.get(kind)
            ok = isinstance(rec, dict) and bool(rec.get(key))
            if isinstance(rec, dict) and "error" in rec:
                why[name] = f"{kind} record unreadable: {rec['error']}"
            elif name == "xte" and not ok and sys.modules.get("ef2_xte") is not None:
                # Out of scope when the model has no eligible Transition module.
                word = sys.modules["ef2_xte"].refusal()
                if word:
                    out_of_scope[name] = f"off:{word}"
                    continue
            elif name == "xln" and not ok and sys.modules.get("ef2_xln") is not None:
                # Out of scope when the optimized LayerNorm kernel is unavailable.
                word = sys.modules["ef2_xln"].refusal()
                if word:
                    out_of_scope[name] = f"off:{word}"
                    continue
            elif name == "t6s" and not ok and sys.modules.get("ef2_pair_v2") is not None:
                sc = (getattr(sys.modules["ef2_pair_v2"], "_STATE", {}) or {}).get("t6s_selfcheck") or {}
                if sc and not sc.get("identical", True):
                    out_of_scope[name] = f"off:{sc.get('word')}"
                    continue
            elif name == "xtr" and not ok and sys.modules.get("ef2_pair_v2") is not None:
                xw = (getattr(sys.modules["ef2_pair_v2"], "_STATE", {}) or {}).get("xtr_words") or {}
                if xw and not any((e or {}).get("word") for e in xw.values()):
                    kinds = sorted({str(k) for e in xw.values() for k in ((e or {}).get("refused") or {}).values()})
                    out_of_scope[name] = "off:" + ("+".join(kinds) if kinds else "no_word")
                    continue
        elif kind == "feats":
            ok = bool(recs.get("feats"))
        elif kind == "msa2":
            if not has_msa_enc:
                ok = False
                why[name] = "model has no msa_encoder (Fast)"
            else:
                ok = key in (recs.get("msa2") or [])
        elif kind == "xl":
            ok = name in (_big.XL_STATE.get("levers") or [])
            if not ok:
                scope = _big.XL_STATE.get({"x2b": "x2b", "x4": "x4"}.get(name, ""))
                if scope and str(scope).startswith("off"):
                    out_of_scope[name] = scope
                    continue
                why[name] = "not installed"
        if ok:
            applied.append(name)
        else:
            fallback.append(name)
            why.setdefault(name, "not recorded as enabled after configure()")
    if "t6" in fallback and w4.get("transition_nolin") and "t6" in disabled and "t1" not in res.levers_for_variant:
        substituted["t6"] = "t1"
    if "t10" in fallback and w4.get("transition_nolin") and "t10" in disabled and "t1" not in res.levers_for_variant:
        substituted["t10"] = "t1"
    return {
        "levers_applied": applied,
        "levers_fallback": fallback,
        "fallback_reasons": why,
        "levers_substituted": substituted,
        "levers_deferred": deferred,
        "levers_not_for_variant": list(res.levers_not_for_variant),
        "install_info": info,
        "levers_out_of_scope": out_of_scope,
        "kit_records": recs,
        "configure_desc": desc,
    }


from . import big as _big  # noqa: E402

_BIG_NAMES = (
    "XL_RELPATH", "ALLOC_CONF", "ALLOC_CONF_XL", "xl_home", "xl_knobs", "xl_levers_on", "XL_STATE",
    "xl_install", "xl_stats", "XL_STOCK_CALLS", "XL_PROBES",
    "xl_stock_probes", "xl_gate", "XL_LM_TOKENS", "xl_lm_probe", "x4_census",
)


def __getattr__(name):
    """Expose names from big.py, which is imported last to avoid a circular import."""
    if name in _BIG_NAMES:
        return getattr(_big, name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
