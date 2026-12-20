"""Activate a mode: check installed files, pins and GPU, then set its environment variables.

The kit reads them once, when `rf3.graph_flags` is imported.
"""

from __future__ import annotations

import importlib
import importlib.metadata
import importlib.util
import json
import os
import re
import subprocess
import sys
import threading
from typing import Dict, Optional, Tuple

from . import ActivationError, __version__
from . import big as _big
from . import bonds as _bonds
from . import changes as _changes
from . import fallback as _fallback
from . import dtk as _dtk
from . import pf as _pf
from . import mkdit as _mkdit
from . import confhoist as _confhoist
from . import hostlean as _hostlean
from . import upstream as _upstream
from . import awrite as _awrite
from . import prefetch as _prefetch
from . import positions as _positions
from . import scripts as _scripts
from . import selections as _selections
from . import insertions as _insertions
from . import smiles as _smiles
from . import leversoff as _leversoff
from . import tgbudget as _tgb
from . import mem as _mem
from . import report as _report
from .modes import (
    DEFAULT_MODE,
    describe_line,
    FPF_ENV_PREFIXES,
    FPF_RELDIR,
    FPF_RUNTIME_MEMBERS,
    FPF_SYS_PATH,
    jit_cache_key,
    KIT_LEVERS,
    SUB_LEVERS,
    KIT_RELDIR,
    reach_env,
    Resolution,
    resolve,
)
from . import tree as _tree
from . import _core

_gates = _core.load("gates")
_home = _core.load("home")
_kernels = _core.load("kernels")

KERNELS = ("fpf_trimul_v4", "flash_triattn", "lnl_fused")  # Kernels imported from opt_core.kernels.

ENV_STOCK_PYTHON = "ROSETTAFOLD3_OPT_STOCK_PYTHON"  # Unmodified upstream interpreter (default: stock/venv/bin/python).
ENV_PYTHON = "ROSETTAFOLD3_OPT_PYTHON"
ENV_CKPT = "ROSETTAFOLD3_OPT_CKPT"
ENV_TALLY_FILE = "ROSETTAFOLD3_OPT_TALLY_FILE"
ENV_DIGEST_DIR = "ROSETTAFOLD3_OPT_DIGEST_DIR"
ENV_N_GPU = "ROSETTAFOLD3_OPT_N_GPU"
N_GPU_SUPPORTED = (1, 2, 4, 8)  # --n_gpu values the row-sharded pair stack supports.
BIG_MODE = "big"
ENV_NAMES = (ENV_STOCK_PYTHON, ENV_PYTHON, ENV_CKPT, ENV_TALLY_FILE, ENV_N_GPU, ENV_DIGEST_DIR)
KIT_TRIGGER = "rf3.graph_flags"  # The kit reads its settings when this module executes.
FPF_TRIGGER = "rf3.model.RF3_structure"  # FlashPairformer (FPF) optimizations are applied after this module executes.

STATE: Dict[str, object] = {"report": None}


class LateActivationError(ActivationError):
    """Raised when the patched modules were imported before activation."""


def opt_root() -> str:
    return os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def tree_root() -> str:
    """Return the kit's root directory, ignoring MODEL_OPT, which may name another checkout."""
    return _home.tree_home(__file__, env_home=None, env_tree=None, levels=2)


def kit_home() -> str:
    return os.path.join(opt_root(), KIT_RELDIR)


def stock_src() -> str:
    return os.path.join(tree_root(), "stock", "src")


def tree_digests():
    return _tree.digests(kit_home(), stock_src())


def fpf_home() -> str:
    return os.path.join(opt_root(), FPF_RELDIR)


def fpf_present() -> Dict[str, object]:
    fh = fpf_home()
    need = tuple(os.path.join(*p.split("/")) for p in FPF_RUNTIME_MEMBERS)
    missing = [f for f in need if not os.path.exists(os.path.join(fh, f))]
    return {"fpf_home": fh, "missing": missing, "ok": not missing, "sys_path": fpf_sys_path(fh)}


def fpf_sys_path(fh: str) -> list:
    return [os.path.join(fh, d) for d in FPF_SYS_PATH]


CORE_TRIMUL_TABLE = os.path.join(_kernels.KERNELS_DIR, "fpf_trimul_v4", "table.json")

KIT_LEVER_KERNELS = {"dtk": (_dtk.KERNEL,)}
ROUTED: list = []


def kernels_of(levers) -> Tuple[str, ...]:
    extra = [k for lv in (levers or []) for k in KIT_LEVER_KERNELS.get(lv, ()) if k not in KERNELS]
    return tuple(KERNELS) + tuple(dict.fromkeys(extra))


def kernels_route(fh: str, levers=None) -> Dict[str, dict]:
    """Redirect kernel imports to opt_core's copies and return each kernel's status."""
    names = kernels_of(levers)
    for name in names:
        _kernels.route(name)
    ROUTED[:] = list(names)
    os.environ.update(_kernels.exports("fpf_trimul_v4", cells=CORE_TRIMUL_TABLE))
    if "lnl_fused" in names:
        os.environ.update(
            _kernels.exports("lnl_fused", tiles=os.path.join(_kernels.KERNELS_DIR, "lnl_fused.tiles_by_arch.json"))
        )
    out = {}
    for name in names:
        g = _kernels.route_check(name, fpf_sys_path(fh))
        out[name] = {
            "ok": g.ok,
            "reason": g.reason,
            **{k: g.details.get(k) for k in ("resolved", "core_copy", "routed", "already_imported", "runtime_imports")},
        }
    return out


def kernels_imported() -> Dict[str, Optional[str]]:
    return {name: _kernels.resolve(name) if name in sys.modules else None for name in (ROUTED or KERNELS)}


def stock_python() -> str:
    return os.environ.get(ENV_STOCK_PYTHON) or os.path.join(tree_root(), "stock", "venv", "bin", "python")


def opt_python() -> str:
    return os.environ.get(ENV_PYTHON) or sys.executable


def checkpoint_path() -> Optional[str]:
    return os.environ.get(ENV_CKPT) or None


def kit_present() -> Dict[str, object]:
    kh = kit_home()
    need = ("install.sh",) + tuple(os.path.join(_tree.PATCHED_DIR, f) for f in _tree.RF3_FILES)
    missing = [f for f in need if not os.path.exists(os.path.join(kh, f))]
    return {"kit_home": kh, "missing": missing, "ok": not missing}


def pins() -> dict:
    p = os.path.join(tree_root(), "stock", "PINS.json")
    return json.load(open(p, "r", encoding="utf-8"))


def _check_pins_module():
    p = os.path.join(tree_root(), "stock", "check_pins.py")
    spec = importlib.util.spec_from_file_location("rosettafold3_stock_check_pins", p)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def pin_check(python: Optional[str] = None) -> dict:
    if python is None or os.path.realpath(python) == os.path.realpath(sys.executable):
        return _check_pins_module().check()
    p = os.path.join(tree_root(), "stock", "check_pins.py")
    r = subprocess.run([python, p, "--json"], capture_output=True, text=True, timeout=120)
    try:
        return json.loads(r.stdout.strip().splitlines()[-1])
    except Exception:
        return {"ok": False, "route": "error", "detail": (r.stderr or r.stdout).strip()[-400:]}


_CUEQ_PROBE = (
    "import json\n"
    "try:\n"
    "    import cuequivariance_torch as _c\n"
    "    out = {'version': getattr(_c, '__version__', '?'), 'error': None}\n"
    "except Exception as e:\n"
    "    out = {'version': None, 'error': (type(e).__name__ + ': ' + str(e))[:200]}\n"
    "print(json.dumps(out))\n"
)


def cueq_probe(python: str, timeout: float = 180) -> dict:
    """Check whether `cuequivariance_torch` imports under the interpreter `python`.

    Upstream silently falls back to its plain implementations when the import fails.
    """
    try:
        r = subprocess.run([python, "-c", _CUEQ_PROBE], capture_output=True, text=True, timeout=timeout)
        d = json.loads(r.stdout.strip().splitlines()[-1])
    except Exception as e:
        return {"ok": False, "version": None, "error": f"probe failed: {e}"[:200]}
    return {"ok": d.get("version") is not None, "version": d.get("version"), "error": d.get("error")}


def cueq_word(probe: Optional[dict]) -> str:
    if not probe:
        return "cueq=?"
    return f"cueq={probe['version']}" if probe.get("ok") else f"cueq=ABSENT({(probe.get('error') or '').split(':')[0]})"


def upstream_versions() -> Dict[str, Optional[str]]:
    out: Dict[str, Optional[str]] = {
        "foundry": None,
        "commit": None,
        "torch": None,
        "triton": None,
        "cuequivariance": None,
        "atomworks": None,
    }
    try:
        out["foundry"] = importlib.metadata.version("rc-foundry")
        d = importlib.metadata.distribution("rc-foundry")
        du = d.read_text("direct_url.json")
        if du:
            out["commit"] = (json.loads(du).get("vcs_info") or {}).get("commit_id")
    except Exception:
        pass
    for k, dist in (
        ("torch", "torch"),
        ("triton", "triton"),
        ("cuequivariance", "cuequivariance-torch"),
        ("atomworks", "atomworks"),
    ):
        try:
            out[k] = importlib.metadata.version(dist)
        except Exception:
            pass
    return out


GPU_KEYS = ("name", "cc", "sm", "memory_mib")


def gpu_info() -> Optional[Dict[str, object]]:
    g = _gates.nvidia_smi_probe()
    return None if not g.get("name") else {k: g[k] for k in GPU_KEYS}


WARM_LIBRARIES = ("torch", "cuequivariance_ops_torch", "cuequivariance_torch")


def warm_imports() -> dict:
    """Import torch, then cuEquivariance, so import cost is paid at activation."""
    try:
        import opt_core

        fn = getattr(opt_core, "warm_imports", None)
        if fn is None:
            return {"state": "absent:opt_core.warm_imports"}
        return {"state": "on", "report": dict(fn(libraries=WARM_LIBRARIES, origin="kit") or {})}
    except Exception as e:
        return {"state": f"error:{type(e).__name__}"}


def core_gate() -> dict:
    from ._core_gate import gate

    facts = gate(_core.__file__)
    inst = facts["installed"]
    return {
        "ok": True,
        "reason": None,
        "origin": _core.origin(),
        "pinned": {k: facts["pinned"][k] for k in ("path", "version")},
        "imported": {"version": inst.get("version"), "root": inst.get("root")},
    }


def env_conflicts(res: Resolution, environ=None) -> Dict[str, str]:
    """Return environment variables already set to values that contradict the mode."""
    environ = os.environ if environ is None else environ
    return {k: environ[k] for k, v in res.switches.items() if k in environ and environ[k].strip().lower() != v}


def undeclared_env(environ=None) -> Dict[str, str]:
    """Return ROSETTAFOLD3_OPT_* and ROSETTAFOLD3_BIG_* variables that this kit does not read."""
    from . import _autoload

    return _autoload.undeclared(environ)


def env_extras(environ=None) -> Dict[str, Dict[str, str]]:
    environ = os.environ if environ is None else environ
    return {"fpf_knobs_set": {k: v for k, v in environ.items() if k.startswith(FPF_ENV_PREFIXES)}}


def bytes_imported() -> Optional[str]:
    for m in (
        "rf3.graph_flags",
        "rf3.diffusion_samplers.inference_sampler",
        "rf3.model.RF3_structure",
        "rf3.model.layers.af3_diffusion_transformer",
    ):
        if m in sys.modules:
            return m
    return None


def fpf_imported() -> Optional[str]:
    for m in ("fpf_rf3_adapter", "fpf_trimul_v4", "flash_triattn", "lnl_fused"):
        if m in sys.modules:
            return m
    return None


def export_row(res: Resolution) -> Dict[str, str]:
    for k, v in res.switches.items():
        os.environ[k] = v
    return dict(res.switches)


def status() -> dict:
    rep = STATE["report"]
    return dict(rep) if rep else {"active": False, "reason": "enable() has not run in this process"}


def _base_report(res: Resolution, dry_run: bool, trigger: Optional[str]) -> dict:
    g = gpu_info()
    up = upstream_versions()
    rep = {
        "active": False,
        "dry_run": dry_run,
        "mode": res.mode,
        "row": res.row,
        "switches": dict(res.switches),
        "switch_line": describe_line(res),
        "levers": list(res.levers),
        "levers_off": list(res.levers_off),
        "levers_applied": [],
        **env_extras(),
        "tree_state": None,
        "tree_line": None,
        "site_packages": None,
        "gpu": g,
        "kernel_key": jit_cache_key(up.get("torch"), g.get("cc") if g else None),
        "upstream": up,
        "torch": up.get("torch"),
        "package_version": __version__,
        "python": sys.executable,
        "trigger": trigger,
        "applied": None,
        "reason": None,
        "target_gpu": os.environ.get("MODEL_OPT_TARGET_GPU") or None,
        "notes": list(res.notes),
        "n_gpu": 1,
        "sharding": "none",
        "visible_gpus": None,
        "absent": list(getattr(res, "absent", []) or []),
        "withheld": list(getattr(res, "withheld", []) or []),
        "fpf": (
            {
                "arm": res.fpf_arm,
                "components": list(res.fpf_components),
                "lever_state": res.fpf_lever_state,
                "home": fpf_home(),
                "sys_path": fpf_present()["sys_path"],
                "knobs": dict(res.fpf_knobs),
                "trigger": FPF_TRIGGER,
                "applied": None,
                "cfg": None,
                "reason": None,
            }
            if res.fpf_arm
            else None
        ),
    }
    if g and rep["target_gpu"] and rep["target_gpu"].lower() not in str(g.get("name", "")).lower():
        rep["notes"].append(f"MODEL_OPT_TARGET_GPU={rep['target_gpu']} does not match the GPU ({g.get('name')})")
    return rep


def visible_gpus() -> int:
    cvd = os.environ.get("CUDA_VISIBLE_DEVICES")
    if cvd is not None:
        return len([d for d in cvd.split(",") if d.strip() != ""])
    try:
        out = subprocess.run(
            ["nvidia-smi", "--query-gpu=index", "--format=csv,noheader"], capture_output=True, text=True, timeout=120
        )
    except Exception:  # noqa: BLE001
        return 0
    return len([ln for ln in out.stdout.splitlines() if ln.strip()]) if out.returncode == 0 else 0


def _rowpair_conflicts() -> Dict[str, str]:
    from . import rowpair as _rowpair

    return dict(_rowpair.CONFLICTS)


def in_rank_process() -> bool:
    """Return True inside a rank process started by the multi-GPU launcher."""
    launch = _core.load("mem.rowpair.launch")
    return os.environ.get(launch.ENV_RANK) is not None


def n_gpu_requested(n_gpu=None) -> int:
    ngpu = _core.load("mem.ngpu")
    raw = n_gpu if n_gpu is not None else (os.environ.get(ENV_N_GPU) or 1)
    try:
        return ngpu.check_n_gpu(raw)
    except ValueError as e:
        raise ActivationError(f"cannot start: {e}") from e


def n_gpu_gate(mode: str, n_gpu=None) -> dict:
    """Check the --n_gpu request and return {n_gpu, sharding, visible_gpus}."""
    ngpu = _core.load("mem.ngpu")
    p = n_gpu_requested(n_gpu)
    vis = None
    try:
        ngpu.refuse_unless_big(p, mode)
        if p not in N_GPU_SUPPORTED:
            raise ActivationError(
                f"n_gpu={p} is not supported on rosettafold3 (supported: {','.join(str(x) for x in N_GPU_SUPPORTED)})"
            )
        if p > 1 and not in_rank_process():  # Only the launching process checks that enough GPUs are visible.
            vis = visible_gpus()
            ngpu.refuse_unless_visible(p, vis)
    except ngpu.NGpuRefused as e:
        raise ActivationError(str(e.reason if hasattr(e, "reason") else e)) from e
    if p > 1 and not in_rank_process():
        try:
            from . import rowpair as _rowpair
        except ImportError as e:
            raise ActivationError(f"n_gpu={p}: failed to import the row-sharding adapter ({e})") from e
        plan = _rowpair.plan(p, mode)
        if not plan or plan.get("sharding") != ngpu.sharding_value(p) or not plan.get("installs"):
            raise ActivationError(
                f"n_gpu={p}: row sharding is not available for this configuration "
                f"({(plan or {}).get('reason') or 'nothing to install'})"
            )
    return {"n_gpu": p, "sharding": ngpu.sharding_value(p), "visible_gpus": vis if p > 1 else None}


def activate(
    mode: str,
    *,
    strict: bool = False,
    dry_run: bool = False,
    trigger: Optional[str] = None,
    n_gpu: Optional[int] = None,
) -> dict:
    """Activate `mode` and return the activation report.

    With `strict`, a failure raises ActivationError instead of returning the report.
    """
    rep_prev = STATE["report"]
    if rep_prev and not dry_run:
        if rep_prev["row"] == (mode or DEFAULT_MODE):
            return dict(rep_prev)
        raise ActivationError(
            f"mode {rep_prev['row']!r} is already active in this process, cannot switch to {mode!r} (settings "
            "are read once at import)"
        )
    try:
        res = resolve((mode or "").strip().lower() or DEFAULT_MODE, kit_home(), fpf_home=fpf_home())
    except _leversoff.WithholdError as e:
        res = _leversoff.without_request(
            resolve, (mode or "").strip().lower() or DEFAULT_MODE, kit_home(), fpf_home=fpf_home()
        )
        rep = _base_report(res, dry_run, trigger)
        rep["reason"] = str(e)
        if not dry_run:
            _report.print_not_active(rep)
        if strict:
            raise ActivationError(str(e)) from e
        return rep
    except ValueError as e:
        raise ActivationError(str(e)) from e
    rep = _base_report(res, dry_run, trigger)

    def fail(reason: str, exc=ActivationError):
        rep["reason"] = reason
        if not dry_run:
            _report.print_not_active(rep)
        if strict:
            raise exc(reason)
        return rep

    if res.row == "off":
        rep["reason"] = (
            "off: nothing to activate (off mode runs the original RoseTTAFold3 command in its own "
            "environment: pred --mode off)"
        )
        return rep
    rep["core"] = core_gate()
    if not rep["core"]["ok"]:
        return fail(rep["core"]["reason"])
    if not dry_run:
        rep["warm_imports"] = warm_imports()
    try:
        rep.update(n_gpu_gate(res.mode, n_gpu))
    except ActivationError as e:
        return fail(str(e))
    kp = kit_present()
    if not kp["ok"]:
        return fail(f"kit files not found under {kp['kit_home']}: {kp['missing']}")
    if res.fpf_arm:
        fp = fpf_present()
        if not fp["ok"]:
            return fail(f"FPF optimization files not found under {fp['fpf_home']}: {fp['missing']}")
        early = fpf_imported()
        if early and not dry_run:
            return fail(f"{early} is already imported. Activate the kit before importing it", LateActivationError)
        if not dry_run:
            rep["fpf"]["kernels"] = kernels_route(fp["fpf_home"], res.levers)
            bad_route = [f"{k}: {v['reason']}" for k, v in rep["fpf"]["kernels"].items() if not v["ok"]]
            if bad_route:
                return fail("kernel setup failed: " + "; ".join(bad_route))
        else:
            rep["fpf"]["kernels"] = {
                name: {"core_copy": _kernels.carried_path(name), "carry": _kernels.verify_carry(name)}
                for name in kernels_of(res.levers)
            }
        if rep["fpf_knobs_set"]:
            rep["notes"].append(
                "FPF settings found in the environment (this mode normally uses the default values): "
                + ",".join(f"{k}={v}" for k, v in rep["fpf_knobs_set"].items())
            )
    late = bytes_imported()
    if late and not dry_run:
        return fail(
            f"{late} is already imported. Activate the kit before the first import of rf3.graph_flags",
            LateActivationError,
        )
    try:
        lists = tree_digests()
        ts = _tree.classify(_tree.this_site_packages(), lists)
    except Exception as e:
        return fail(f"failed to check the installed files: {e}")
    rep.update(
        {
            "tree_state": ts.state,
            "tree_line": ts.line(),
            "site_packages": ts.site_packages,
            "tree_files": dict(ts.files),
        }
    )
    if ts.state != res.tree_state:
        return fail(
            f"this interpreter's RoseTTAFold3 installation is {ts.rf3_count}, expected {res.tree_state}. {res.row} "
            f"mode runs only in the {res.tree_state} environment (rosettafold3-opt install, opt/venv): {ts.line()}"
        )
    pc = pin_check()
    rep["pins"] = pc
    if not pc.get("ok"):
        return fail(f"required version check failed: {pc.get('detail')}")
    one_gpu = rep["n_gpu"] == 1
    if not dry_run and (missed := _tree.missed_edits(ts.site_packages)):
        edited = _tree.missed_edits(ts.site_packages, added=False)
        if edited and one_gpu and _tree.use_sources(ts.site_packages, edited):
            return _as_stock(
                rep,
                f"{edited[0]} has changed since the kit was installed, so your modified RoseTTAFold3 runs "
                "without any optimizations",
            )
        if not one_gpu and (
            network := [file for file in edited if re.search("/(rf3|foundry)/(model|diffusion_samplers)/", str(file))]
        ):
            _scripts.ask_for_one_gpu()
            return fail(
                f"{network[0]} has changed since the kit was installed, and a run on several GPUs would ignore the "
                "edits. Undo them, or run on one GPU"
            )
        if one_gpu or not edited:
            _tree.use_added(ts.site_packages, _scripts.ADDED)
        if ignored := edited or [file for file in missed if file.suffix != ".py"]:
            print(
                f"{_report.PREFIX} WARNING this mode ignores {ignored[0]}, because it runs a copy of "
                "RoseTTAFold3 made at install",
                file=sys.stderr,
                flush=True,
            )
    if not dry_run and (edited := _scripts.edited_model(ts.site_packages)):
        why = f"the network's code ({', '.join(edited)}) has been edited, and the kit's kernels would ignore the edits"
        _scripts.ask_for_one_gpu()
        return (
            _as_stock(rep, f"{why}, so the edited code in {ts.site_packages} runs without any optimizations")
            if one_gpu
            else fail(f"{why}. Run it on one GPU")
        )
    if (
        not dry_run
        and one_gpu
        and "cudaMallocAsync" in os.environ.get(name := _core.load("mem.torch_alloc").variable(), "")
    ):
        return _as_stock(
            rep,
            f"{name} is set to cudaMallocAsync, which the optimizations cannot use. Until you remove that "
            "setting, the original code runs",
            edited=False,
        )
    if not one_gpu and _core.load("mem.torch_alloc").custom_allocator():
        # A custom allocator keeps no statistics, so block sizes then depend only on the GPU's free memory.
        vars(sys.modules["torch"]._C).update(
            _cuda_memoryStats=lambda _: {},
            _cuda_resetPeakMemoryStats=lambda _: None,
            _cuda_getMemoryFraction=lambda _: 1.0,
        )
    no_gpu = not dry_run and one_gpu and rep["gpu"] is None
    conflicts = env_conflicts(res)
    # With no GPU, tolerate RF3_CUDAGRAPH=0 and RF3_HOIST=0 inherited from a GPU-less parent.
    if conflicts and not (no_gpu and os.environ.get("RF3_CUDAGRAPH") == os.environ.get("RF3_HOIST") == "0"):
        return fail(
            f"environment variables conflict with {res.row} mode: "
            + ", ".join(f"{k}={v!r} (expected {res.switches[k]!r})" for k, v in conflicts.items())
        )
    undeclared = undeclared_env()
    if undeclared:
        return fail(
            "unknown ROSETTAFOLD3_OPT_* / ROSETTAFOLD3_BIG_* variables in the environment (misspelled? supported: "
            + ", ".join(ENV_NAMES)
            + "): "
            + ", ".join(f"{k}={v!r}" for k, v in undeclared.items())
        )
    if no_gpu:
        return _as_stock(rep, "no CUDA GPU found (nvidia-smi), so the original code runs", edited=False)
    try:
        _mem.apply(rep)
    except _mem.MemPolicyError as e:
        return fail(str(e))
    if rep["gpu"] is None:
        if dry_run:
            rep["notes"].append("no CUDA GPU visible here: CUDA graph capture requires a CUDA device at run time")
        else:
            return fail("no CUDA GPU found (nvidia-smi)")
    if res.row == BIG_MODE:
        from . import big as _big

        try:
            _big.install(rep, arm=not dry_run)
        except _big.BigError as e:
            return fail(str(e))
        rep["levers"] = list(rep["levers"]) + [lv for lv in rep["big"]["expected"] if lv not in rep["levers"]]
        if rep["n_gpu"] > 1:
            rep["levers"] = list(rep["levers"]) + ["rowpair"]
    if dry_run:
        rep["applied"] = "dry-run"
        return rep
    export_row(res)
    for _k, _v in reach_env(rep.get("n_gpu", 1)).items():
        os.environ[_k] = _v
        rep["switches"][_k] = _v
    rep["active"] = True
    rep["applied"] = "deferred"
    if rep["fpf"]:
        rep["fpf"]["applied"] = "deferred"
    _begin(rep)
    _changes.before_levers(rep, _install_watch)
    _install_apply_watch(rep)
    if rep["fpf"]:
        _install_fpf_watch(rep)
    elif "xtr" in rep["levers"]:
        _install_watch(FPF_TRIGGER, lambda module: xtr_apply(rep), rep)
    if rep.get("n_gpu", 1) > 1:
        _install_rowpair_watch(rep)
    _install_template_gate(rep)
    if "fpf_tg" in rep["levers"]:
        _tgb.SAMPLES.watch(rep, _install_watch)
    _mem.WARM_UP.watch(rep, _install_watch)
    _positions.arm(rep, _install_watch)
    _bonds.arm(rep, _install_watch)
    _confhoist.arm(rep, _install_watch)
    _hostlean.arm(rep, _install_watch)
    _upstream.arm(rep, _install_watch)
    _selections.arm(rep, _install_watch)
    _insertions.arm(rep, _install_watch)
    _smiles.install(rep["mode"])
    _prefetch.arm(rep, _install_watch)
    _awrite.arm(rep, _install_watch)
    _fallback.arm(rep, _install_watch)
    _changes.after_levers(rep, _install_watch)
    _report.print_active(rep)
    if rep["fpf"]:
        _report.print_kernels(rep)
    _report.print_mem(rep)
    if rep.get("big"):
        _report.print_big(rep)
    return dict(rep)


def _begin(rep: dict) -> None:
    STATE["report"] = rep
    if tally_file := os.environ.get(ENV_TALLY_FILE):
        os.environ[ENV_TALLY_FILE] = os.devnull  # Stop child ranks from also writing this file.
    _report.register_exit_tally(rep, tally_file=tally_file)


def _on_gpu() -> bool:
    return "torch" not in sys.modules or sys.modules["torch"].cuda.is_available()


def _as_stock(rep: dict, why: str, edited: bool = True) -> dict:
    """Activate with no optimizations, so the patched files run upstream's code."""
    rep.update(active=True, applied="stock", levers=[], fpf=None, switches={"RF3_CUDAGRAPH": "0", "RF3_HOIST": "0"})
    os.environ.update(rep["switches"])
    _begin(rep)
    for part in _upstream, _bonds, _selections, _insertions:
        part.arm(rep, _install_watch)
    _smiles.install(rep["mode"])
    _install_watch(_awrite.ENGINE_MODULE, _awrite.order_only, rep)
    if not edited:
        _changes.FAILED.append(why)
        _positions.arm(rep, _install_watch)
        _install_template_gate(rep)
    _scripts.as_stock(why, _scripts.COST if edited else _fallback.cost(rep["row"], _on_gpu()))
    return dict(rep)


class _ImportWatch:
    """Meta-path finder that runs callbacks once, right after module `trigger` executes.

    It stays installed until then, since `find_spec` is not always followed by an import.
    """

    def __init__(self, trigger: str, on_executed, rep: dict):
        self.trigger = trigger
        self.callbacks = [on_executed]
        self.rep = rep
        self.fired = False
        self._busy = threading.local()  # Set while find_spec runs, so nested meta_path walks are ignored.

    def chain(self, on_executed) -> None:
        self.callbacks.append(on_executed)

    def on_executed(self, module) -> None:
        for cb in list(self.callbacks):
            cb(module)

    def find_spec(self, fullname, path=None, target=None):
        if fullname != self.trigger or self.fired or getattr(self._busy, "on", False):
            return None
        self._busy.on = True
        try:
            spec = None
            for finder in sys.meta_path:
                if finder is self:
                    continue
                try:
                    spec = finder.find_spec(fullname, path, target)
                except Exception as e:
                    self.rep.setdefault("finder_errors", []).append(f"{type(finder).__name__}: {e!r}")
                    spec = None
                if spec is not None:
                    break
        finally:
            self._busy.on = False
        if spec is None or spec.loader is None:
            return None
        orig = spec.loader.exec_module
        watch = self

        def exec_module(module, _orig=orig):
            _orig(module)
            if watch.fired:  # Loader was wrapped more than once, so callbacks already ran.
                nested = watch.rep.setdefault("watch_nested", [])
                nested.append(watch.trigger)
                return
            watch.fired = True
            try:
                sys.meta_path.remove(watch)
            except ValueError:
                pass
            watch.on_executed(module)

        spec.loader.exec_module = exec_module
        return spec


def _install_watch(trigger: str, on_executed, rep: dict) -> None:
    """Watch `trigger`, chaining `on_executed` after any callbacks already registered."""
    for f in sys.meta_path:
        if isinstance(f, _ImportWatch) and f.trigger == trigger:
            f.chain(on_executed)
            return
    sys.meta_path.insert(0, _ImportWatch(trigger, on_executed, rep))


def _install_fpf_watch(rep: dict) -> None:
    _install_watch(FPF_TRIGGER, lambda module: fpf_apply(rep), rep)


def _goes_on(rep: dict, error: Exception) -> bool:
    """Fall back to upstream code, if allowed."""
    if "loaded from" in str(error):  # A kernel loaded from an unexpected path must stop the run.
        return False
    if rep.get("n_gpu") != 1:  # One rank cannot fall back alone, so pred restarts them all.
        _fallback.tell_pred(error)
        return False
    no_gpu = "" if _on_gpu() else "PyTorch found no usable GPU, and "
    _fallback.give_up(f"{no_gpu}the optimizations could not start ({_fallback.cause(error)})", on_gpu=not no_gpu)
    return True


def fpf_apply(rep: dict) -> dict:
    """Apply the selected FPF variant through its adapter and check the resulting configuration."""
    f = rep["fpf"]
    if f.get("applied") == "configured":
        return rep
    for d in reversed(f["sys_path"]):
        if d not in sys.path:
            sys.path.insert(0, d)
    try:
        import fpf_rf3_adapter as adp

        cfg = adp.apply_arm(f["arm"])
        desc = adp.describe_v2()
        f["kernels_imported"] = kernels_imported()
    except Exception as e:
        f["applied"] = "error"
        f["reason"] = f"FPF apply_arm({f['arm']!r}) failed: {type(e).__name__}: {e}"
        if _goes_on(rep, e):
            return rep
        rep["active"] = False
        rep["reason"] = f["reason"]
        _report.print_not_active(rep)
        raise ActivationError(f["reason"]) from e
    f["cfg"] = {k: (v if isinstance(v, (str, int, float, bool, type(None))) else str(v)) for k, v in dict(cfg).items()}
    f["adapter_file"] = getattr(adp, "__file__", None)
    bad = fpf_cfg_mismatch(
        f["components"],
        dict(desc.get("cfg") or {}),
        trimul_mode=dict(adp.describe()).get("mode"),
        lever_state=f["lever_state"],
    )
    bad += [
        f"{k} is loaded from {v}, expected the opt_core copy {f['kernels'][k]['core_copy']}"
        for k, v in f["kernels_imported"].items()
        if v is not None and os.path.realpath(v) != os.path.realpath(f["kernels"][k]["core_copy"])
    ]
    gf = sys.modules.get(KIT_TRIGGER)
    if gf is not None:
        bad += kit_describe_mismatch(gf, rep["switches"])
    elif f["lever_state"] is not None:
        bad.append(
            f"{KIT_TRIGGER} is not imported, so the kit settings in the FPF configuration (@L) could not be applied"
        )
    if bad:
        f["applied"] = "mismatch"
        f["reason"] = "the FPF adapter's configuration does not match the requested optimizations: " + "; ".join(bad)
        rep["active"] = False
        rep["reason"] = f["reason"]
        _report.print_not_active(rep)
        raise ActivationError(f["reason"])
    from .modes import fpf_lever_subs as _fpf_lever_subs

    want_subs = _fpf_lever_subs(f["arm"])
    # The adapter may report `warm` as 'unavailable', so require exactly True.
    if "warm" in want_subs and f["cfg"].get("warm") is not True:
        f["applied"] = "mismatch"
        f["reason"] = f"failed to enable the warm optimization (adapter cfg warm={f['cfg'].get('warm')!r})"
        rep["active"] = False
        rep["reason"] = f["reason"]
        _report.print_not_active(rep)
        raise ActivationError(f["reason"])
    f["applied"] = "configured"
    if "tg" in (f.get("components") or []):
        try:
            f["tg_budget"] = _tgb.enable(adp)
        except Exception as e:
            f["applied"] = "error"
            f["reason"] = f"failed to install the trunk-graph token budget: {type(e).__name__}: {e}"
            rep["active"] = False
            rep["reason"] = f["reason"]
            _report.print_not_active(rep)
            raise ActivationError(f["reason"]) from e
    rep["levers_applied"] = list(
        dict.fromkeys(list(rep.get("levers_applied") or []) + [lv for lv in rep["levers"] if lv.startswith("fpf_")])
    )
    if "dtk" in (rep.get("levers") or []) and int(rep.get("n_gpu") or 1) > 1 and "dtk" in _rowpair_conflicts():
        # Skip the `dtk` attention kernel on multiple GPUs, where row-sharded attention runs instead.
        rep["dtk"] = _dtk.decline("n_gpu", _rowpair_conflicts()["dtk"])
    elif "dtk" in (rep.get("levers") or []):
        try:
            rep["dtk"] = _dtk.enable(kernel_file=(f["kernels"].get(_dtk.KERNEL) or {}).get("core_copy"))
        except Exception as e:
            rep["dtk"] = {"on": False, "reason": f"failed to enable the dtk optimization: {type(e).__name__}: {e}"}
            if _goes_on(rep, e):
                return rep
            rep["active"] = False
            rep["reason"] = rep["dtk"]["reason"]
            _report.print_not_active(rep)
            raise ActivationError(rep["reason"]) from e
        rep["levers_applied"] = list(dict.fromkeys(rep["levers_applied"] + ["dtk"]))
    if "mkdit" in (rep.get("levers") or []):
        try:
            rep["mkdit"] = _mkdit.enable(opt_root=opt_root(), gpu=rep.get("gpu"))
        except _mkdit.MkditRefused as e:
            rep["mkdit"] = {"on": False, "reason": f"failed to enable the mkdit optimization: {e}"}
            if _goes_on(rep, e):
                return rep
            rep["active"] = False
            rep["reason"] = rep["mkdit"]["reason"]
            _report.print_not_active(rep)
            raise ActivationError(rep["reason"]) from e
        rep["levers_applied"] = list(dict.fromkeys(rep["levers_applied"] + ["mkdit"]))
        _report.print_mkdit(rep)
    xtr_apply(rep)
    _report.print_fpf_applied(rep)
    return rep


def xtr_apply(rep: dict) -> dict:
    """Apply the `xtr` transition optimization if the mode enables it."""
    if "xtr" not in (rep.get("levers") or []) or (rep.get("xtr") or {}).get("on"):
        return rep
    try:
        rep["xtr"] = _pf.enable()
    except Exception as e:
        rep["xtr"] = {"on": False, "reason": f"failed to enable the xtr optimization: {type(e).__name__}: {e}"}
        if _goes_on(rep, e):
            return rep
        rep["active"] = False
        rep["reason"] = rep["xtr"]["reason"]
        _report.print_not_active(rep)
        raise ActivationError(rep["reason"]) from e
    if rep["xtr"].get("on"):
        rep["levers_applied"] = list(dict.fromkeys(list(rep.get("levers_applied") or []) + ["xtr"]))
    _report.print_xtr(rep)
    return rep


def fpf_cfg_mismatch(
    components, cfg: Dict[str, object], trimul_mode: Optional[str] = None, lever_state: Optional[bool] = None
) -> list:
    want: Dict[str, object] = {
        "trimul": "stock",
        "triattn": "stock",
        "transition": "stock",
        "apb": "stock",
        "trunk_graph": False,
        "dattn": False,
        "res": False,
        "msa": False,
        "smsa": False,
    }
    if lever_state is not None:
        want["levers"] = lever_state
    for p0 in components:
        p = p0.partition(".")[0]
        if p in ("stock", "fast"):
            want["trimul"] = p
        elif p == "gflash":
            want["triattn"] = p
        elif p == "ttr":
            want["transition"] = "triton"
        elif p == "apb":
            want["apb"] = "triton"
            if p0.partition(".")[2] and p0.partition(".")[2] != "stmt":
                want["apb_word"] = p0.partition(".")[2]
        elif p == "sapb":
            want["apb"] = "safe"
        elif p == "tg":
            want["trunk_graph"] = True
        elif p == "dattn":
            want["dattn"] = True
        elif p == "res":
            want["res"] = True
        elif p == "xmul":
            want["xmul"] = p0.partition(".")[2] or "exact"
        elif p == "xln":
            want["xln"] = p0.partition(".")[2] or "exact"
        elif p == "xatt":
            want["xatt"] = p0.partition(".")[2] or "exact"
        elif p == "msa":
            want["msa"] = p0.partition(".")[2] or "card"
        elif p == "smsa":
            want["smsa"] = True
    out = []
    for k, v in want.items():
        if k == "trimul":
            if trimul_mode is not None and trimul_mode != v:
                out.append(f"trimul: adapter={trimul_mode!r} arm={v!r}")
            continue
        if k == "levers":
            if cfg.get("levers") is not v:
                out.append(f"levers: adapter={cfg.get('levers')!r} arm=@L{int(v)} ({v!r})")
            continue
        if k in cfg and cfg[k] != v:
            out.append(f"{k}: adapter={cfg[k]!r} arm={v!r}")
        elif k not in cfg and v not in ("stock", False):
            out.append(f"{k}: not found in the adapter's cfg, expected {v!r}")
    return out


def _install_template_gate(rep: dict) -> None:
    """Wrap `apply_template_selection` to count template selections."""
    from . import templ as _templ

    rep["template"] = _templ.STATE
    mod = sys.modules.get(_templ.MODULE)
    if mod is not None:
        _templ.wrap(mod)
        return
    _install_watch(_templ.MODULE, lambda module: _templ.wrap(module), rep)


ROWPAIR_TRIGGER = "rf3.model.RF3"


def _install_rowpair_watch(rep: dict) -> None:
    """Install row-sharded forward methods when `rf3.model.RF3` is imported, or exit on failure."""

    def on_executed(module):
        from . import rowpair as _rowpair

        try:
            rep["rowpair"] = _rowpair.install(rep, int(rep["n_gpu"]))
        except Exception as e:  # noqa: BLE001  # Exit rather than run a partly sharded model.
            rep["reason"] = (
                f"n_gpu={rep['n_gpu']}: failed to install the row-sharding adapter ({type(e).__name__}: {e})"
            )
            _report.print_not_active(rep)
            sys.stderr.flush()
            os._exit(_core.load("report").EXIT_NOT_ACTIVE)
        if not (rep["rowpair"] or {}).get("installed"):
            rep["reason"] = (
                f"n_gpu={rep['n_gpu']}: the row-sharding adapter installed nothing "
                f"({(rep['rowpair'] or {}).get('reason')})"
            )
            _report.print_not_active(rep)
            sys.stderr.flush()
            os._exit(_core.load("report").EXIT_NOT_ACTIVE)

    _install_watch(ROWPAIR_TRIGGER, on_executed, rep)
    from .rowpair import save_on_rank0_only, skip_as_rank0

    _install_watch("rf3.utils.inference", skip_as_rank0, rep)
    _install_watch("rf3.inference_engines.rf3", save_on_rank0_only, rep)


def _install_apply_watch(rep: dict) -> None:
    """On import of `rf3.graph_flags`, check its settings and install any memory-policy hooks."""

    def on_executed(module):
        applied_check(module, rep)
        if rep.get("mem", {}).get("policy") not in (None, "off"):
            _mem.wrap(module)

    _install_watch(KIT_TRIGGER, on_executed, rep)


def expected_describe(switches: Dict[str, str]) -> Dict[str, object]:
    """Return the describe() values expected for the given environment variables.

    Must match how graph_flags.py parses RF3_CUDAGRAPH and RF3_HOIST.
    """
    want: Dict[str, object] = {}
    if "RF3_CUDAGRAPH" in switches:
        v = switches["RF3_CUDAGRAPH"]
        want["RF3_CUDAGRAPH"] = (
            "1"
            if v in ("1", "true", "on", "graph", "cudagraph")
            else ("replay" if v in ("replay", "eager", "predraw") else "0")
        )
    if "RF3_HOIST" in switches:
        want["RF3_HOIST"] = switches["RF3_HOIST"] in ("1", "true", "on")
    return want


def kit_describe_mismatch(gf_module, switches: Dict[str, str]) -> list:
    """Return each disagreement between the kit's describe() and the exported settings."""
    desc = dict(gf_module.describe())
    want = expected_describe(switches)
    return [f"{k}: kit={desc.get(k)!r} row={v!r}" for k, v in want.items() if desc.get(k) != v]


def applied_check(gf_module, rep: dict) -> dict:
    rep["describe"] = dict(gf_module.describe())
    bad = kit_describe_mismatch(gf_module, rep["switches"])
    if bad:
        rep["applied"] = "mismatch"
        rep["active"] = False
        rep["reason"] = "the kit read different settings than the ones exported: " + ", ".join(bad)
        _report.print_not_active(rep)
        raise ActivationError(rep["reason"])
    rep["applied"] = "configured"
    # FPF optimizations and others such as `dtk` and `xtr` are applied separately.
    rep["levers_applied"] = [
        lv for lv in rep["levers"] if not lv.startswith("fpf_") and lv not in KIT_LEVERS and lv not in SUB_LEVERS
    ]
    _report.print_applied(rep)
    return rep
