"""Check the BoltzGen version and GPU, then activate an optimization mode.

Activation fails if a `Boltz` model already exists.
"""

from __future__ import annotations

import atexit
import importlib
import importlib.metadata
import json
import logging
import os
import re
import shutil
import subprocess
import sys
import warnings
from typing import Dict, List, Optional, Tuple

from opt_core import home as core_home, instances as core_instances, jit_cache as core_jit_cache
from opt_core import lost
from opt_core.oom import is_oom
from opt_core.warm import warn_of_gpu_share

from . import modes, registry, report
from .codes import EXIT_NOT_ACTIVE

ENV_HOME = "BOLTZGEN_OPT_HOME"  # The opt/ directory.
ENV_HANDOVER = "BOLTZGEN_OPT_HANDOVER"  # Marks the xa_run.py child process started by `boltzgen-opt design`.
ENV_KERNELS = "BOLTZGEN_OPT_KERNELS"
# Tests only: "<name>,<memory MiB>[,<compute capability>]" replaces the GPU probe.
ENV_TEST_GPU = "BOLTZGEN_OPT_TEST_GPU"
ENV_CACHE = "BOLTZGEN_CACHE"  # Hugging Face cache directory, passed to upstream as `--cache`.
ENV_STEP = "BOLTZGEN_PIPELINE_STEP"
# Upstream steps that run the model on the GPU.
GPU_STEPS = ("design", "inverse_folding", "folding", "design_folding", "affinity")
CPU_STEPS = ("analysis", "filtering")
KIT_MODULE_PREFIXES = ("xa_", "bg_")
# The sitecustomize hook and the modules it imports.
HOOK_ROUTE_MODULES = ("sitecustomize", "bg_hook", "bg_graph_patch")
KIT_LAUNCH_FILES = {
    modes.KIT_STEP_RUNNER: (modes.RUNNER,),
    modes.KIT_INFERENCE: (
        modes.SITECUSTOMIZE,
        os.path.join("src", "bg_inproc.py"),
        os.path.join("src", "bg_hook.py"),
        os.path.join("src", "bg_graph_patch.py"),
    ),
}
BOLTZ_MODULE, BOLTZ_CLASS = "boltzgen.model.models.boltz", "Boltz"
INSTANCE_COUNTER_WORDS = {"counted": "new-wrap", "gc": "gc-scan", "none": "armed"}
PACKAGE_VERSION_FALLBACK = "0.0.0"

# Log lines that show an optimization was applied in a child process.
RUNNER_LINES = {
    # Also matches upstream's line when a step loads no model, or the warning from `arm_step_gate`.
    "fastinit": re.compile(
        r"^\[xa_fastinit\] coverage OK|^No predictions required|.*WARNING: .* optimizations: fastinit\."
    ),
    "hoist": re.compile(r"^\[xa_hoist\] installed"),
    "graph_sampler": re.compile(r"^\[bg_graph_patch\] mode=graph"),
    "td_chunk": re.compile(r"^\[levers\] TokenDistanceModule row-chunked, rows/block=\d+"),
    "cond_dedup": re.compile(r"^\[fl_levers\] cond_dedup installed"),
    "attn_bf16": re.compile(r"^\[fl_levers\] attn_bf16 installed"),
    "attn_cudnn": re.compile(r"^\[fl_levers\] attn_bf16 installed .*\bbackend=cudnn\b"),
    "dit_fused": re.compile(r"^\[fl_levers\] dit_fused installed"),
    "async_writer": re.compile(r"^\[hl_levers\] async_writer installed"),
}
CALLER_PROVEN_LEVERS = ("inproc",)  # Optimizations verified from output files rather than log lines.
RUNNER_DISABLED_LINES = {
    "fastinit": re.compile(
        r"^\[xa_fastinit\] (not installed|COVERAGE INCOMPLETE|coverage check failed|deferred inits replayed)"
    ),
    "hoist": re.compile(r"^\[xa_hoist\] DISABLED"),
    "graph_sampler": re.compile(r"^\[bg_graph_patch\] CAPTURE FAILED"),
    "cond_dedup": re.compile(r"^\[fl_levers\] cond_dedup (DISABLED|GATE-FAIL)"),
    "attn_bf16": re.compile(r"^\[fl_levers\] attn_bf16 (DISABLED|GATE-FAIL)"),
    # Same pattern as attn_bf16, because disabling attn_bf16 also disables the cuDNN backend.
    "attn_cudnn": re.compile(r"^\[fl_levers\] attn_bf16 (DISABLED|GATE-FAIL)"),
    "dit_fused": re.compile(r"^\[fl_levers\] dit_fused (DISABLED|GATE-FAIL)"),
    "async_writer": re.compile(r"^\[hl_levers\] async_writer GATE-FAIL"),
}
RUNNER_STATS_LINE = re.compile(
    r"^\[(?:xa_run|fl_levers|hl_levers)\] (xa_fastinit|xa_hoist|cond_dedup|attn_bf16|dit_fused|async_writer) stats: (.*)$"
)
RUNNER_OOM_LINE = re.compile(r'^\[sz\] \{"event": "oom"')


class ActivationError(RuntimeError):
    """Raised when a mode cannot be activated in this process."""


_REPORT: Optional[dict] = None


def opt_home() -> str:
    """Return the opt/ directory from `BOLTZGEN_OPT_HOME`, `MODEL_OPT` or the repository layout."""
    h = os.environ.get(ENV_HOME)
    if h:
        return os.path.abspath(h)
    return os.path.join(core_home.tree_home(__file__), "opt")


def tree_home() -> str:
    return os.path.dirname(opt_home())


def kit_dir(rel: str) -> str:
    return os.path.join(opt_home(), rel)


def kit_src(rel: str) -> str:
    return os.path.join(kit_dir(rel), "src")


def package_roots() -> List[str]:
    """Return the sys.path roots of this package and opt_core.

    Child processes use them to import the same copies.
    """
    import opt_core

    return [os.path.dirname(os.path.dirname(os.path.abspath(f))) for f in (__file__, opt_core.__file__)]


def kit_missing(rel: str) -> List[str]:
    """Return the kit's launch files that are missing on disk."""
    return [f for f in KIT_LAUNCH_FILES.get(rel, ()) if not os.path.isfile(os.path.join(kit_dir(rel), f))]


def pins_path() -> str:
    return os.path.join(tree_home(), "stock", "PINS.json")


_PINS: Optional[dict] = None


def pins() -> dict:
    global _PINS
    if _PINS is None:
        with open(pins_path(), "r", encoding="utf-8") as fh:
            _PINS = json.load(fh)
    return _PINS


def package_version() -> str:
    try:
        return importlib.metadata.version("boltzgen_opt")
    except Exception:
        return PACKAGE_VERSION_FALLBACK


def boltzgen_version() -> Optional[str]:
    try:
        return importlib.metadata.version("boltzgen")
    except importlib.metadata.PackageNotFoundError:
        return None


def _nvidia_smi_gpu() -> Optional[dict]:
    exe = shutil.which("nvidia-smi")
    if not exe:
        return None
    try:
        r = subprocess.run(
            [exe, "--query-gpu=name,memory.total,compute_cap", "--format=csv,noheader,nounits"],
            capture_output=True,
            text=True,
            timeout=120,
        )
    except Exception:
        return None
    if r.returncode != 0 or not r.stdout.strip():
        return None
    first = r.stdout.strip().splitlines()[0].split(",")
    name = first[0].strip()
    try:
        mem = int(float(first[1].strip()))
    except Exception:
        mem = None
    cap = first[2].strip() if len(first) > 2 else None
    return {
        "name": name,
        "memory_total_mib": mem,
        "compute_cap": cap,
        "count": len(r.stdout.strip().splitlines()),
        "source": "nvidia-smi",
    }


def _torch_gpu() -> Optional[dict]:
    torch = sys.modules.get("torch")
    if torch is None and any(map(os.path.exists, ("/dev/nvidiactl", "/dev/dxg"))):
        # Some containers have a GPU but no nvidia-smi. Probe in a subprocess to avoid initializing CUDA here.
        code = "import json, torch; from boltzgen_opt import stack; print(json.dumps(stack._torch_gpu()))"
        r = subprocess.run([sys.executable, "-P", "-c", code], capture_output=True, text=True)
        return None if r.returncode else json.loads(r.stdout.splitlines()[-1])
    if torch is None or not torch.cuda.is_available():
        return None
    p = torch.cuda.get_device_properties(0)
    return {
        "name": p.name,
        "memory_total_mib": int(round(p.total_memory / 2**20)),
        "compute_cap": f"{p.major}.{p.minor}",
        "count": torch.cuda.device_count(),
        "source": "torch",
    }


def gpu_probe() -> Optional[dict]:
    """Return the first GPU's properties, or None if no GPU is found."""
    t = os.environ.get(ENV_TEST_GPU)
    if t:
        name, mem, cap = ([x.strip() for x in t.split(",")] + ["", ""])[:3]
        return {
            "name": name,
            "memory_total_mib": int(mem) if mem.isdigit() else None,
            "compute_cap": cap or None,
            "count": 1,
            "source": "test",
        }
    return _nvidia_smi_gpu() or _torch_gpu()


def compute_cap_tuple(cap) -> Optional[Tuple[int, int]]:
    m = re.fullmatch(r"\s*(\d+)\.(\d+)\s*", str(cap)) if cap is not None else None
    return (int(m.group(1)), int(m.group(2))) if m else None


def gpu_gate(gpu: Optional[dict]) -> Tuple[bool, str, str]:
    """Compare the GPU with the one in PINS.json and return (ok, status, reason).

    The check fails only if there is no GPU.
    """
    rec = pins()["gpu_of_record"]
    if gpu is None:
        return False, "none", "no GPU found (nvidia-smi not found or no device). The optimizations require a GPU"
    mem, name = gpu.get("memory_total_mib"), gpu.get("name")
    if mem == rec["memory_total_mib"] and name == rec["name"]:
        return True, "ok", f"{name} ({mem} MiB), the reference GPU (stock/PINS.json gpu_of_record)"
    floor, cc = compute_cap_tuple(rec["min_compute_capability"]), compute_cap_tuple(gpu.get("compute_cap"))
    sm = f"sm_{cc[0]}{cc[1]}" if cc else "unreadable"
    if cc is not None and cc >= floor:
        return (
            True,
            "noted",
            (
                f"gpu={name} mem={mem}MiB differs from the reference GPU {rec['name']} ({rec['memory_total_mib']}MiB, "
                f"stock/PINS.json). Continuing (compute capability {sm})"
            ),
        )
    if cc is not None:
        why = f"compute capability {sm} is below the minimum tested version {rec['min_compute_capability']}"
    else:
        why = f"compute capability cannot be read (nvidia-smi compute_cap / torch reported {gpu.get('compute_cap')!r})"
    return (
        True,
        "noted",
        (
            f"gpu={name} mem={mem}MiB differs from the reference GPU {rec['name']} "
            f"({rec['memory_total_mib']}MiB, stock/PINS.json) and its {why}. Continuing. Optimizations that "
            "cannot run on this GPU report it in the log"
        ),
    )


def torch_dist_version() -> Optional[str]:
    try:
        return importlib.metadata.version("torch")
    except importlib.metadata.PackageNotFoundError:
        return None


def torch_dist_cuda() -> Optional[str]:
    try:
        path = importlib.metadata.distribution("torch").locate_file(os.path.join("torch", "version.py"))
        with open(path, "r", encoding="utf-8") as fh:
            m = re.search(r"^cuda\s*(?::\s*[^=]+)?=\s*(?:'([^']*)'|\"([^\"]*)\"|(None))", fh.read(), re.M)
    except Exception:
        return None
    if not m:
        return None
    return m.group(1) or m.group(2) or "none"


def stack_key(gpu: Optional[dict] = None) -> str:
    """Return the JIT cache key for the installed torch, CUDA and GPU.

    Pinned values are used only when torch or the GPU's compute capability is missing.
    """
    torch = sys.modules.get("torch")
    ver = torch.__version__ if torch is not None else torch_dist_version()
    rec = pins()["stack_of_record"]
    if ver is None:
        tv, cu = rec["torch"].split("+")[0], rec["cuda"].replace(".", "")
    else:
        tv, _, local = ver.partition("+")
        if local.startswith("cu") and local[2:].isdigit():
            cu = local[2:]
        elif torch is not None:
            cu = (getattr(getattr(torch, "version", None), "cuda", None) or "none").replace(".", "")
        else:
            cu = torch_dist_cuda()
            if cu is None:
                raise RuntimeError(
                    f"stack_key: torch version {ver!r} has no +cuXXX local tag, and the cuda string in "
                    "torch/version.py could not be read. Reinstall torch."
                )
            cu = cu.replace(".", "")
    if gpu is None:
        gpu = gpu_probe()
    cap = (gpu or {}).get("compute_cap") or pins()["gpu_of_record"]["compute_capability"]
    return core_jit_cache.key(version=tv, cuda=cu, cc=str(cap))


def mode_env(
    res: modes.Resolution, base: Optional[dict] = None, keep_pythonpath: bool = False, keep_package_env: bool = False
) -> Tuple[dict, List[str]]:
    """Return the mode's environment and the names of variables it drops."""
    base = dict(os.environ if base is None else base)
    dropped = []
    for k in list(base):
        if k.startswith(modes.KIT_SWITCH_PREFIXES) and k not in modes.OBSERVABILITY_SWITCHES:
            if base[k] != res.env.get(k):
                dropped.append(k)
            del base[k]
    hands_mode = bool(res.active and modes.KIT_MODES[res.mode].own_imports)
    if ENV_KERNELS in base and not keep_package_env:
        del base[ENV_KERNELS]
    if not keep_package_env:
        for k in (modes.ENV, ENV_HANDOVER):
            if k in base and not (hands_mode and k == modes.ENV and base[k] == res.mode):
                dropped.append(k)
                del base[k]
        if hands_mode:
            base[modes.ENV] = res.mode
            base[ENV_HANDOVER] = "1"
    if not res.active:
        return base, sorted(dropped)
    for k in ("PYTORCH_CUDA_ALLOC_CONF", "PYTORCH_ALLOC_CONF"):
        if "cudaMallocAsync" in base.get(k, ""):  # The kit needs PyTorch's native allocator, not cudaMallocAsync.
            dropped.append(k)
            del base[k]
    base.update(res.env)
    entries = [kit_src(k) for k in res.kits]
    # Let the child import the same package copies as this process.
    entries += [p for p in package_roots() if p not in entries]
    prev = base.pop("PYTHONPATH", None)
    if prev and keep_pythonpath:
        entries.extend(p for p in prev.split(os.pathsep) if p and p not in entries)
    elif prev:
        dropped.append("PYTHONPATH")
    base["PYTHONPATH"] = os.pathsep.join(entries)
    return base, sorted(set(dropped))


def kit_modules_loaded() -> List[str]:
    out = [n for n in sys.modules if n.startswith(KIT_MODULE_PREFIXES)]
    sc = sys.modules.get("sitecustomize")
    if sc is not None and _is_kit_sitecustomize(sc):
        out.append("sitecustomize")
    return sorted(out)


def _is_kit_sitecustomize(mod) -> bool:
    f = getattr(mod, "__file__", "") or ""
    return os.path.abspath(f).startswith(opt_home())


def boltz_class():
    mod = sys.modules.get(BOLTZ_MODULE)
    return getattr(mod, BOLTZ_CLASS, None) if mod is not None else None


def instance_count() -> int:
    """Count live upstream `Boltz` models in this process."""
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")  # isinstance on lazy proxies in gc can warn (torch.distributed)
        return core_instances.instance_check(BOLTZ_MODULE, BOLTZ_CLASS)["n"]


def models_built() -> int:
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        c = core_instances.instance_check(BOLTZ_MODULE, BOLTZ_CLASS)
    return int(c.get("built") or 0) or (int(c.get("n") or 0) if c.get("method") != "counted" else 0)


def arm_instance_counter() -> str:
    """Start counting `Boltz` instances and return how they are counted."""
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        try:
            # Import the model module first so the counter can wrap `Boltz` right away.
            importlib.import_module(BOLTZ_MODULE)
        except Exception:  # noqa: BLE001
            pass
        method = core_instances.register_instance_counter(BOLTZ_MODULE, BOLTZ_CLASS)["method"]
    return INSTANCE_COUNTER_WORDS[method]


def levers_already_applied() -> List[str]:
    out = []
    for name, lv in registry.LEVERS.items():
        if lv.probe is None:
            continue
        kind, module, key = lv.probe
        mod = sys.modules.get(module)
        if mod is None:
            continue
        if kind in ("stats", "mode"):
            st = getattr(mod, "STATS", {})
            v = st.get(key) if isinstance(st, dict) else None
            if (kind == "stats" and v) or (kind == "mode" and v not in (None, "off")):
                out.append(name)
        elif kind == "acc":
            acc = getattr(mod, "_acc", {})
            if isinstance(acc, dict) and acc.get(key):
                out.append(name)
    return out


def classify(res: modes.Resolution) -> dict:
    """Sort the mode's optimizations into applied, fallen back and unavailable."""
    applied, fallback, unavailable, why = [], [], [], {}
    for name in res.levers:
        lv = registry.LEVERS[name]
        if lv.probe is None:
            unavailable.append(name)
            why[name] = f"{lv.form} optimization ({lv.file}), only available with `boltzgen-opt design`"
            continue
        kind, module, key = lv.probe
        mod = sys.modules.get(module)
        if mod is None:
            fallback.append(name)
            why[name] = f"kit module {module} not imported"
            continue
        if kind == "stats":
            st = getattr(mod, "STATS", {})
            if st.get(key):
                applied.append(name)
            else:
                fallback.append(name)
                why[name] = str(st.get("disabled_reason") or f"kit record STATS[{key!r}] is not set")
        elif kind == "mode":
            st = getattr(mod, "STATS", {})
            want = res.env.get(lv.switch)
            if st.get(key) == want:
                applied.append(name)
            else:
                fallback.append(name)
                why[name] = f"kit record STATS[{key!r}]={st.get(key)!r}, expected {want!r}"
        elif kind == "acc":
            acc = getattr(mod, "_acc", {})
            if acc.get(key):
                applied.append(name)
            else:
                fallback.append(name)
                why[name] = f"optimization status _acc[{key!r}] is not set"
    return {
        "levers_applied": applied,
        "levers_fallback": fallback,
        "levers_unavailable": unavailable,
        "fallback_reasons": why,
        "partial": bool(fallback),
    }


def _base_report(res: modes.Resolution, gpu, dry_run: bool) -> dict:
    rep = {
        "active": False,
        "dry_run": dry_run,
        "mode": res.mode,
        "form": "inproc",
        "switches": modes.describe_line(res),
        "pythonpath": [kit_src(k) for k in res.kits],
        "imports": list(res.imports),
        "levers_planned": list(res.levers),
        "boltzgen_version": boltzgen_version(),
        "package_version": package_version(),
        "gpu": gpu,
        "stack_key": stack_key(gpu) if gpu else None,
        "python": sys.version.split()[0],
        "torch": getattr(sys.modules.get("torch"), "__version__", None),
        "notes": list(res.notes),
    }
    return rep


def gates(res: modes.Resolution, gpu) -> Tuple[Optional[str], str]:
    """Check the installation and GPU, and return (error message or None, GPU status)."""
    for k in res.kits:
        miss = kit_missing(k)
        if miss:
            return f"kit {k} not found in the checkout ({kit_dir(k)}): missing {miss}", "n/a"
    v = boltzgen_version()
    pin = pins()["boltzgen_version"]
    if v is None:
        return (
            (
                f"boltzgen is not installed (required version {pin}, see stock/PINS.json). Install "
                f"stock/boltzgen-{pin}-py3-none-any.whl"
            ),
            "n/a",
        )
    if v != pin:
        return f"boltzgen {v} is installed, but version {pin} is required (stock/PINS.json)", "n/a"
    ok, gate, reason = gpu_gate(gpu)
    if not ok:
        return reason, gate
    if gate == "noted":
        report.note(f"NOTE {reason}")
    return None, gate


def hook_line_mismatch(res: modes.Resolution) -> Optional[str]:
    """Return None if the loaded sitecustomize hook matches this mode, else the difference."""
    present = {
        k: v
        for k, v in os.environ.items()
        if k.startswith(modes.KIT_SWITCH_PREFIXES) and k not in modes.OBSERVABILITY_SWITCHES
    }
    present.update({k: os.environ[k] for k in res.env if k in os.environ})
    diffs = [f"{k}={present.get(k)!r}" for k in sorted(set(present) | set(res.env)) if present.get(k) != res.env.get(k)]
    if diffs:
        return f"kit settings {','.join(diffs)} do not match the mode's configuration {modes.describe_line(res)}"
    base_dir = kit_dir(modes.KIT_INFERENCE)
    for name in ("sitecustomize", "bg_hook"):
        mod = sys.modules.get(name)
        if mod is None:
            continue
        f = os.path.abspath(getattr(mod, "__file__", "") or "")
        if not f.startswith(base_dir):
            return f"{name} is not from this checkout ({f or 'no file'})"
    return None


def _late_activation_refusal(res: modes.Resolution) -> Tuple[Optional[str], bool]:
    """Check whether it is too late to activate a mode in this process."""
    loaded = kit_modules_loaded()
    hook_first = False
    if loaded:
        foreign = [m for m in loaded if m not in HOOK_ROUTE_MODULES]
        why = None if not foreign else f"{','.join(foreign)} is not the module that the kit's sitecustomize loads"
        why = why or hook_line_mismatch(res)
        if why:
            return (
                (
                    f"kit module(s) already imported in this process ({','.join(loaded)}): {why}. The kit was already "
                    "activated another way (PYTHONPATH/sitecustomize) and cannot be activated again"
                ),
                False,
            )
        hook_first = True
    applied = levers_already_applied()
    if hook_first:
        applied = [a for a in applied if registry.LEVERS[a].probe[1] not in HOOK_ROUTE_MODULES]
    if applied:
        return f"optimization(s) already applied in this process ({','.join(applied)})", False
    n = instance_count()
    if n:
        return (
            f"{n} {BOLTZ_CLASS} model instance(s) already exist in this process: activate before the model is built",
            False,
        )
    return None, hook_first


def warn_of_failed_weights(cache: Optional[str]) -> None:
    from opt_core import weights_folder
    from .report import PREFIX

    weights_folder.warn_of_failed(PREFIX, [f"{cache}/{w['file']}" for w in pins()["weights"]["files"]])


def activate(mode: Optional[str] = None, dry_run: bool = False, strict: bool = False) -> dict:
    """Resolve, check and, unless `dry_run`, apply a mode in this process.

    Once a mode is active, applying a different one raises ActivationError.
    """
    global _REPORT
    mode = modes.check_mode(mode)
    if _REPORT is not None and _REPORT.get("active") and not dry_run:
        if _REPORT["mode"] == mode:
            return _REPORT
        raise ActivationError(f"already active in mode {_REPORT['mode']!r}. A process can use only one mode")
    res = modes.resolve(mode, opt_home())
    gpu = gpu_probe()
    rep = _base_report(res, gpu, dry_run)
    if not res.active:
        rep["reason"] = (
            "mode off: no optimizations applied (`boltzgen-opt design --mode off` runs the original BoltzGen code)"
        )
        rep["gpu_gate"] = "n/a"
        if not dry_run:
            _REPORT = rep
        return rep
    reason, gate = gates(res, gpu)
    rep["gpu_gate"] = gate
    hook_first = False
    if reason is None and (not dry_run or kit_modules_loaded() or instance_count()):
        reason, hook_first = _late_activation_refusal(res)
    if reason is not None:
        rep["reason"] = reason
        if strict:
            raise ActivationError(reason)
        if not dry_run:
            report.emit(rep)
        return rep
    env, dropped = mode_env(res, keep_pythonpath=True, keep_package_env=True)
    rep["dropped_env"] = dropped
    rep["hook_first"] = hook_first
    if hook_first:
        rep["notes"].append(
            "bg_hook was already imported by the kit's sitecustomize under this mode (environment inherited from an "
            "activated parent process). Completed the remaining runner imports (xa_run.py)"
        )
    if dry_run:
        rep["would_export"] = dict(res.env)
        return rep
    warn_of_gpu_share()
    handover = os.environ.get(ENV_HANDOVER) is not None
    if not handover:
        warn_of_failed_weights(os.environ.get(ENV_CACHE))
        arm_exit_verdict()  # Registered before the exit hooks below so that atexit runs it after them.
    report.register_exit_tally()
    for k in dropped:
        os.environ.pop(k, None)
    for k, v in res.env.items():
        os.environ[k] = v
    os.environ[modes.ENV] = mode
    os.environ["PYTHONPATH"] = env["PYTHONPATH"]
    from . import census as _census

    # Upstream's `--use_kernels false` runs without cuEquivariance kernels.
    typed_off = "--use_kernels false" in " ".join(sys.argv[1:]).replace("=", " ")
    os.environ.setdefault(ENV_KERNELS, _census.payload(mode, "off:use_kernels=false" if typed_off else "on"))
    rep["kernels_census"] = dict(_census.arm(os.environ[ENV_KERNELS], print_if_unused=False))
    for p in reversed(rep["pythonpath"]):
        if p in sys.path:
            sys.path.remove(p)
        sys.path.insert(0, p)
    rep["instance_counter"] = arm_instance_counter()
    from . import changed_model

    imported = []
    try:
        for m in res.imports:
            importlib.import_module(m)
            imported.append(m)
            if m == res.imports[0]:
                before = changed_model.functions()
    except Exception as e:
        if is_oom(e):
            raise
        rep["reason"] = f"failed to import kit module {m!r} (after importing {imported}): {e!r}"
        _REPORT = rep
        if strict:
            raise ActivationError(rep["reason"]) from e
        report.emit(rep)
        return rep
    rep.update(classify(res))
    rep["active"] = True
    from . import command_faults, reuse, spec_faults, switch_rename

    spec_faults.install(mode)
    command_faults.install()
    reuse.install()
    changed_model.install(before)
    switch_rename.install(fix=mode in spec_faults.MODES)
    rep["step_gate"] = arm_step_gate(res)
    rep["exit_verdict"] = not handover
    rep["torch"] = getattr(sys.modules.get("torch"), "__version__", None)
    rep["gpu"] = gpu_probe() if gpu is None else gpu
    _REPORT = rep
    # When started by `boltzgen-opt design`, don't pass the mode on to subprocesses.
    if os.environ.pop(ENV_HANDOVER, None) is not None:
        os.environ.pop(modes.ENV, None)
    report.emit(rep)
    if rep["partial"]:
        reason = report.partial_reason(partial_levers(rep), rep["fallback_reasons"])
        if strict:
            raise ActivationError(reason)
        report.say(report.not_active_line(reason))
    return rep


IN_PROCESS_WHERE = (
    "during the run: the outputs of this process were not produced entirely in the requested mode, and may be wrong"
)
UPSTREAM_STEP_TASK = ("boltzgen.task.predict.predict", "Predict")


# Fallback reasons that only cost speed. Any other may mean wrong or missing results.
SAFE_FALLBACKS = {
    "graph_sampler": "CAPTURE FAILED[^:]*:|capture_error:",
    "hoist": "(?:DISABLED|disabled_reason):(?= (?:build|refresh|no hoist entry) )",
    **dict.fromkeys(
        ("attn_bf16", "attn_cudnn", "dit_fused"), r"DISABLED reason=|_disabled_reason:|GATE-FAIL \w+ disabled:"
    ),
}
GPU_FAULT = "illegal|device-side assert|launch failure|misaligned|ECC"


def _only_costs_speed(name: str, cause: str) -> bool:
    return name in SAFE_FALLBACKS and bool(re.search(SAFE_FALLBACKS[name], cause)) and not re.search(GPU_FAULT, cause)


def carries_on(mode: str, levers: List[str], reasons: Dict[str, str]) -> bool:
    causes = {name: reasons.get(name, "") for name in levers}
    if not all(_only_costs_speed(name, cause) for name, cause in causes.items()):
        return False
    lost.go_on(report.PREFIX, mode, {name: re.split(SAFE_FALLBACKS[name], cause)[-1] for name, cause in causes.items()})
    return bool(levers)


def runtime_fallbacks(res: modes.Resolution) -> Tuple[List[str], Dict[str, str]]:
    fallen, why = [], {}
    for name in res.levers:
        lv = registry.LEVERS[name]
        for kind, module, key in lv.fell_back:
            mod = sys.modules.get(module)
            if mod is None:
                continue
            reason = None
            if kind == "set":
                v = (getattr(mod, "STATS", None) or {}).get(key)
                if v:
                    reason = f"[{module}] {key}: {str(v).strip().splitlines()[-1][:240]}"
            elif kind == "gate":
                try:
                    probs = [str(p) for p in (mod.gate() or [])]
                except Exception as e:
                    if is_oom(e):
                        raise
                    probs = [f"gate() raised {type(e).__name__}: {e}"]
                if key:
                    probs = [p for p in probs if p.startswith(key)]
                else:
                    claimed = tuple(
                        k
                        for other in registry.LEVERS.values()
                        if other.name != name
                        for kd, md, k in other.fell_back
                        if kd == "gate" and md == module and k
                    )
                    probs = [p for p in probs if not (claimed and p.startswith(claimed))]
                if probs:
                    reason = f"[{module}] GATE-FAIL {' | '.join(probs)[:400]}"
            if reason and name not in why:
                fallen.append(name)
                why[name] = reason
            elif reason and _only_costs_speed(name, why[name]) and not _only_costs_speed(name, reason):
                why[name] = reason
    return fallen, why


def step_refusals(res: modes.Resolution, task) -> Dict[str, str]:
    out = {}
    for name in res.levers:
        sv = registry.LEVERS[name].serves
        mod = sys.modules.get(sv[0]) if sv else None
        fn = getattr(mod, sv[1], None) if mod is not None else None
        reason = fn(task) if fn is not None else None
        if reason:
            out[name] = str(reason)
    return out


def arm_step_gate(res: modes.Resolution) -> bool:
    try:
        cls = getattr(importlib.import_module(UPSTREAM_STEP_TASK[0]), UPSTREAM_STEP_TASK[1])
    except Exception as e:
        if is_oom(e):
            raise
        return False
    inner = cls.__dict__.get("run") or getattr(cls, "run")
    if getattr(inner, "_boltzgen_opt_step_gate", False):
        return False

    def step(self, *a, **kw):
        if (getattr(self, "override", None) or {}).get("use_kernels"):
            from . import census as _census

            _census.install()
            if re.match(_census.FAILED_IMPORT, why := _census.absent().get("cueq_trimul", "")):
                self.override["use_kernels"] = False
                report.say(
                    f"{report.PREFIX} WARNING: this step runs with use_kernels=false, because the kit can't use the "
                    f"cuEquivariance kernels. Cause: {why}. The step may be slower and need more GPU memory, and its "
                    "results may differ from a normal run with the same seed."
                )
        refused = step_refusals(res, self)
        if not refused:
            return inner(self, *a, **kw)
        lost.go_on(report.PREFIX, res.mode, refused)
        # Assumes fastinit is the only optimization that can reject a step, so only it is disabled.
        fastinit = sys.modules["xa_fastinit"].STATS
        fastinit["enabled"] = False
        try:
            return inner(self, *a, **kw)
        finally:
            fastinit["enabled"] = True

    def run(self, *a, **kw):
        out = step(self, *a, **kw)
        # Check fallbacks after each step, since the exit check comes too late in a notebook and
        # can't fail a multiprocessing worker.
        if status().get("exit_verdict"):
            fallen, why = runtime_fallbacks(res)
            if fallen and not carries_on(res.mode, fallen, why) and sys.modules["multiprocessing"].parent_process():
                raise ActivationError(report.partial_detail(fallen, why, IN_PROCESS_WHERE))
        return out

    run._boltzgen_opt_step_gate = True
    run.__wrapped__ = inner
    cls.run = run
    return True


def end_process(code: int, line: str) -> None:
    """Print the kernel statistics and `line`, then exit at once with `code`."""
    from . import census as _census

    _census.print_line()
    report.say(line)
    logging.shutdown()
    report.forced_exit(code)


def _exit_verdict() -> None:
    """Exit with `EXIT_NOT_ACTIVE` at shutdown if a model was built and optimizations fell back.

    Fallbacks that only cost speed get a warning instead.
    """
    try:
        rep = _REPORT
        if not rep or not rep.get("active") or rep.get("dry_run"):
            return
        if getattr(sys, "last_exc", None) is not None or getattr(sys, "last_value", None) is not None:
            return
        if models_built() == 0:
            return
        res = modes.resolve(rep["mode"], opt_home())
        fallen, why = runtime_fallbacks(res)
        for name in partial_levers(rep):
            if name not in why:
                fallen.insert(0, name)
                why[name] = str((rep.get("fallback_reasons") or {}).get(name) or "fell back at activation")
        if not fallen or carries_on(rep["mode"], fallen, why):
            return
        line = report.partial_exit_line(fallen, why, where=IN_PROCESS_WHERE)
    except Exception as e:
        line = report.not_active_line(
            f"failed to check the optimizations at exit: {e!r}. The outputs may not have been produced in the "
            f"requested mode (exit code {EXIT_NOT_ACTIVE})"
        )
    end_process(EXIT_NOT_ACTIVE, line)


def arm_exit_verdict() -> bool:
    global _EXIT_VERDICT_ARMED
    if _EXIT_VERDICT_ARMED:
        return False
    _EXIT_VERDICT_ARMED = True
    atexit.register(_exit_verdict)
    return True


_EXIT_VERDICT_ARMED = False


def partial_levers(rep) -> List[str]:
    rep = rep or {}
    return list(rep.get("levers_fallback") or []) if rep.get("partial") else []


def status() -> dict:
    return _REPORT if _REPORT is not None else {"active": False, "reason": "not activated in this process"}


def levers_from_lines(lines, res: modes.Resolution) -> dict:
    applied, fallback, why, stats = [], [], {}, {}
    for name in res.levers:
        if name in CALLER_PROVEN_LEVERS:
            continue
        rx = RUNNER_LINES.get(name)
        if rx is None:
            fallback.append(name)
            why[name] = "no kit line can confirm it in a child process (stack.RUNNER_LINES has no entry for it)"
            continue
        hit = any(rx.match(ln) for ln in lines)
        dis = RUNNER_DISABLED_LINES.get(name)
        # Strip the leading ^ because the line may follow a progress bar.
        causes = [m[0] for ln in lines if dis and (m := re.search(dis.pattern[1:] + ".*", ln))]
        # Each GPU's process logs its own fallback reason, so prefer one that may affect results.
        dis_line = min(causes, key=lambda cause: _only_costs_speed(name, cause), default=None)
        if hit and not dis_line:
            applied.append(name)
        else:
            fallback.append(name)
            why[name] = dis_line.strip() if dis_line else "no kit line confirms it"
    oom = False
    for ln in lines:
        m = RUNNER_STATS_LINE.match(ln)
        if m:
            stats[m.group(1)] = m.group(2).strip()
        elif RUNNER_OOM_LINE.match(ln):
            oom = True
    return {
        "levers_applied": applied,
        "levers_fallback": fallback,
        "fallback_reasons": why,
        "kit_stats_lines": stats,
        "oom": oom,
    }
