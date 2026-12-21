"""Check, apply and report ColabFold optimization modes, and hook `colabfold.batch.run`.

ColabFold builds its model runners inside `run`, so a mode applied before `run` in the same process
takes effect.
"""

from __future__ import annotations

import atexit
import contextlib
import functools
import glob
import importlib
import importlib.util
import inspect
import json
import logging
import os
import re
import shutil
import site
import subprocess
import sys
import sysconfig
import traceback
import types
from pathlib import Path
from typing import Dict, List, Optional

from opt_core import gates as _core_gates
from opt_core.oom import is_oom  # Lets broad exception handlers re-raise out-of-memory errors.

from . import (
    _autoload,
    ablation as _ablation,
    digest_memo,
    edits as _edits,
    inputs as _inputs,
    modes as _modes,
    registry as _registry,
    report as _report,
)

ENV_HOME, ENV_KIT, ENV_TREE, ENV_TARGET_GPU = (
    "COLABFOLD_OPT_HOME",
    "COLABFOLD_OPT_KIT",
    "MODEL_OPT",
    "MODEL_OPT_TARGET_GPU",
)
ENV_DATA = "COLABFOLD_OPT_DATA_DIR"
PACKAGE_ENV_PREFIXES = (_modes.ENV, _modes.KIT_SWITCH)  # Must match must_be_absent_prefixes in stock/PINS.json.
KIT_CLASS_DIRS = ("forward", "datapath", "serving")
KIT_PY_DIR = "af2_pallas_flash"
KIT_MODULE_FILE = os.path.join(KIT_PY_DIR, _modes.KIT_MODULE + ".py")
TRIGGER_MODULE = "colabfold.batch"
RUN_FUNCTION = "run"  # Hooked entry point, defined at colabfold/batch.py:1171.
PINS_RELPATH = os.path.join("stock", "PINS.json")
CHECK_PINS_RELPATH = os.path.join("stock", "check_pins.py")
PYPROJECT = "pyproject.toml"
MIN_COMPUTE_CAP = 8.0  # Lowest tested compute capability.
KIT_JAX_MIN, KIT_JAX_BELOW = (0, 5, 3), (0, 8)  # Tested jax range.
DISTS = {
    "colabfold": "colabfold",
    "alphafold_colabfold": "alphafold-colabfold",
    "jax": "jax",
    "jaxlib": "jaxlib",
    "dm_haiku": "dm-haiku",
}
CUDA_RUNTIME_DIST = "nvidia-cuda-runtime-cu12"

_STATE: Dict[str, object] = {"report": None, "running": 0, "manifest_dir": None, "hooked": None, "applied": None}
_CACHE: Dict[str, object] = {}


class ActivationError(RuntimeError):
    """Raised when activation fails under strict=True, or another mode is already set."""


def opt_home() -> str:
    h = os.environ.get(ENV_HOME)
    return os.path.abspath(h) if h else os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def tree_home() -> str:
    h = os.environ.get(ENV_TREE)
    if h and os.path.isfile(os.path.join(h, "run.sh")) and not os.path.isdir(os.path.join(h, "opt", "colabfold_opt")):
        h = None
    return os.path.abspath(h) if h else os.path.dirname(opt_home())


def kit_home() -> str:
    """Return the directory that contains af2_pallas_flash/, or $COLABFOLD_OPT_KIT if set."""
    k = os.environ.get(ENV_KIT)
    if k:
        if not os.path.isfile(os.path.join(k, KIT_MODULE_FILE)):
            raise FileNotFoundError(f"{KIT_MODULE_FILE} was not found in {ENV_KIT}={k}")
        return os.path.abspath(k)
    hits: List[str] = []
    for cls in KIT_CLASS_DIRS:
        hits += sorted(glob.glob(os.path.join(glob.escape(opt_home()), cls, "*", KIT_MODULE_FILE)))
    if len(hits) != 1:
        raise FileNotFoundError(
            f"expected exactly one opt/{{{','.join(KIT_CLASS_DIRS)}}}/*/{KIT_MODULE_FILE} under "
            f"{opt_home()}, but found {hits}. Run bash run.sh install, or set {ENV_KIT}"
        )
    return os.path.dirname(os.path.dirname(hits[0]))


def kit_pythonpath() -> str:
    return os.path.join(kit_home(), KIT_PY_DIR)


def pins_path() -> str:
    return os.path.join(tree_home(), PINS_RELPATH)


def pyproject_path() -> str:
    return os.path.join(opt_home(), PYPROJECT)


def pins() -> dict:
    if "pins" not in _CACHE:
        import json

        with open(pins_path(), encoding="utf-8") as f:
            _CACHE["pins"] = json.load(f)
    return _CACHE["pins"]  # type: ignore[return-value]


def check_pins_module():
    if "check_pins" not in _CACHE:
        path = os.path.join(tree_home(), CHECK_PINS_RELPATH)
        spec = importlib.util.spec_from_file_location("colabfold_opt_check_pins", path)
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)  # type: ignore[union-attr]
        _CACHE["check_pins"] = mod
    return _CACHE["check_pins"]


def data_dir_env() -> Optional[str]:
    d = os.environ.get(ENV_DATA)
    return str(Path(d).absolute()) if d else None  # Avoid abspath, which collapses `..` without following symlinks.


sha256_file = _core_gates.sha256_file


PTH_NAME = "colabfold_opt_autoload.pth"


def site_dirs(executable: Optional[str] = None) -> List[str]:
    dirs: List[str] = []
    for d in (
        list(getattr(site, "getsitepackages", lambda: [])())
        + ([site.getusersitepackages()] if getattr(site, "ENABLE_USER_SITE", False) else [])
        + [sysconfig.get_paths().get("purelib") or ""]
    ):
        d = os.path.abspath(d) if d else ""
        if d and d not in dirs:
            dirs.append(d)
    return dirs


HOOK_MODULE = "colabfold_opt._autoload"
_HOOK_PROBE = (
    "import sys, json; m = sys.modules.get(%r); print(json.dumps({'live': m is not None, 'file': "
    "getattr(m, '__file__', None)}))" % HOOK_MODULE
)


def autoload_pth_diagnostic(dirs_site: List[str]) -> str:
    for d in dirs_site:
        if os.path.isfile(os.path.join(d, PTH_NAME)):
            return f"{PTH_NAME} is in {d}, but was not loaded"
    others = [
        os.path.abspath(p)
        for p in (os.environ.get("PYTHONPATH", "").split(os.pathsep) + sys.path)
        if p and os.path.isdir(p)
    ]
    for d in others:
        if d not in dirs_site and os.path.isfile(os.path.join(d, PTH_NAME)):
            return f"{PTH_NAME} is in {d}, which is not a site-packages directory"
    return f"{PTH_NAME} was not found in site-packages ({', '.join(dirs_site) or 'no site directory'})"


def autoload_pth_check(executable: Optional[str] = None) -> tuple:
    """Check in a fresh interpreter that the autoload hook runs at startup.

    Returns (reasons, details). Without the hook, `colabfold_batch` silently ignores COLABFOLD_OPT.
    """
    py = executable or sys.executable
    env = {k: v for k, v in os.environ.items() if not k.startswith(PACKAGE_ENV_PREFIXES)}
    try:
        # Avoid isolated mode (-I) so the probe sees user site-packages and PYTHONPATH.
        r = subprocess.run([py, "-c", _HOOK_PROBE], capture_output=True, text=True, env=env, timeout=120)
        probe = (
            json.loads(r.stdout.strip().splitlines()[-1])
            if r.returncode == 0 and r.stdout.strip()
            else {"live": False, "file": None, "rc": r.returncode, "stderr": r.stderr[-300:]}
        )
    except Exception as e:  # noqa: BLE001
        probe = {"live": False, "file": None, "probe_failed": repr(e)}
    dirs = site_dirs()
    det = {"hook": HOOK_MODULE, "python": py, "probe": probe, "site": dirs, "pth": PTH_NAME}
    own = os.path.realpath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "_autoload.py"))
    if not probe.get("live"):
        return [
            f"{HOOK_MODULE} does not load when {py} starts: {autoload_pth_diagnostic(dirs)}. "
            "COLABFOLD_OPT would have no effect. Adding the package to PYTHONPATH is not enough, "
            "so install it with: bash run.sh install"
        ], det
    if probe.get("file") and os.path.realpath(probe["file"]) != own:
        return [
            f"Python loads a different copy of {HOOK_MODULE} at startup ({probe['file']} instead of {own}). "
            "Reinstall with: bash run.sh install"
        ], det
    return [], det


dist_version = _core_gates.dist_version


def versions() -> Dict[str, Optional[str]]:
    return {k: dist_version(d) for k, d in DISTS.items()}


def gpu_info(index: int = 0) -> Optional[dict]:
    if not shutil.which("nvidia-smi"):
        return None
    try:
        out = subprocess.run(
            ["nvidia-smi", "--query-gpu=name,memory.total,compute_cap", "--format=csv,noheader,nounits"],
            capture_output=True,
            text=True,
            timeout=120,
        )
    except (OSError, subprocess.SubprocessError):
        return None
    # If nvidia-smi reports an NVML error, query the GPU through CUDA.
    if "NVML" in out.stdout and (gpu := _core_gates.nvidia_smi_probe())["name"]:
        return {"name": gpu["name"], "memory_mib": gpu["memory_mib"], "compute_cap": float(gpu["cc"]), "count": None}
    lines = [ln for ln in out.stdout.splitlines() if ln.strip()]
    if out.returncode != 0 or len(lines) <= index:
        return None
    name, mem, cc = [x.strip() for x in (lines[index] if index else _core_gates.row_of_cuda_0(lines)).split(",")[:3]]
    # A MIG instance may report memory as a non-numeric value.
    number = lambda text: float(text) if text.replace(".", "", 1).isdigit() else None
    return {
        "name": name,
        "memory_mib": number(mem) and int(number(mem)),
        "compute_cap": number(cc),
        "count": len(lines),
    }


def cuda_runtime() -> Optional[str]:
    v = dist_version(CUDA_RUNTIME_DIST)
    return ".".join(v.split(".")[:2]) if v else None


def stack_key(cc: Optional[float] = None, jax_version: Optional[str] = None) -> str:
    """Return a jax, CUDA and GPU key, such as jax0.5.3-cu12.9-sm90."""
    if cc is None:
        g = gpu_info()
        cc = g["compute_cap"] if g else None
    sm = f"sm{str(cc).replace('.', '')}" if cc is not None else "smunknown"
    return f"jax{jax_version or versions()['jax'] or 'unknown'}-cu{cuda_runtime() or 'unknown'}-{sm}"


def kernel_key(cc: Optional[float], jax_version: Optional[str]) -> Optional[str]:
    """Return a key such as 9.0|0.5.3, or None if either part is unknown."""
    return f"{cc}|{jax_version}" if cc is not None and jax_version else None


def _vtuple(v: str) -> tuple:
    out = []
    for part in v.split("."):
        digits = "".join(ch for ch in part if ch.isdigit())
        if not digits:
            break
        out.append(int(digits))
    return tuple(out)


def gate_gpu(gpu: Optional[dict]) -> Optional[str]:
    if not gpu:
        return "no NVIDIA GPU visible (nvidia-smi)"
    return None


def gpu_note(gpu: Optional[dict]) -> Optional[str]:
    if gpu and gpu.get("compute_cap") is not None and gpu["compute_cap"] < MIN_COMPUTE_CAP:
        return (
            f"compute capability {gpu['compute_cap']} ({gpu['name']}) is below {MIN_COMPUTE_CAP}, so on one GPU modes "
            "fast and big run as exact"
        )
    return None


def gate_jax(v: Optional[str]) -> Optional[str]:
    if not v:
        return "jax is not installed"
    return None


def jax_note(v: Optional[str]) -> Optional[str]:
    if v and not (KIT_JAX_MIN <= _vtuple(v) < KIT_JAX_BELOW):
        return f"jax {v} is outside the tested range (0.5.3 to 0.7.x), continuing anyway"
    return None


def gate_switches(environ=None) -> Optional[str]:
    """Return an error listing the enabled variables in registry.REFUSED_SWITCHES, else None."""
    env = os.environ if environ is None else environ
    bad = [
        f"{n}={env[n]} is not supported: {why}"
        for n, why in _registry.REFUSED_SWITCHES.items()
        if env.get(n, "0") not in ("", "0")
    ]
    return "; ".join(bad) or None


def pins_check() -> tuple:
    """Check pinned package versions and files. Returns (reasons, details)."""
    cp = check_pins_module()
    p = pins()
    reasons, det = [], {}
    for key, up in p["upstream"].items():
        got = dist_version(up["package"])
        det[key] = {"version": got, "pinned": up["version"], "ok": got == up["version"]}
        if got is None:
            reasons.append(f"{up['package']} is not installed (version {up['version']} is required)")
        elif got != up["version"]:
            reasons.append(f"{up['package']} {got} is installed, but {up['version']} is required")
    files = cp.files_report(p)
    det["files"] = files["files"]
    if not files["ok"]:
        bad = [rel for rel, d in files["files"].items() if d["state"] != "ok"]
        reasons.append(
            f"these installed files are missing or differ from the originals in stock/src/: {', '.join(bad)}"
        )
    return reasons, det


def digest_memo_dir(environ=None) -> str:
    from . import xla_cache as _xla_cache  # noqa: PLC0415

    env = os.environ if environ is None else environ
    return env.get(_xla_cache.ROOT_ENV) or os.path.join(os.path.expanduser("~"), ".cache", "colabfold_opt", "jit")


def weights_digest(path: str, refresh: bool = False) -> str:
    """Return a parameter file's SHA-256, memoized on disk.

    Memo entries are keyed by path, size, mtime, ctime and inode.
    """
    real = os.path.realpath(path, strict=True)
    st = os.stat(path)
    key = (real, st.st_size, st.st_mtime_ns, st.st_ctime_ns, st.st_ino)
    cache = _CACHE.setdefault("weights_sha256", {})
    if refresh or key not in cache:
        note = None
        try:
            got, cached_utc = digest_memo.digest(
                path, digest_memo_dir(), refresh=refresh, hasher=_core_gates.sha256_file
            )
        except OSError as e:  # If the memo can't be written, hash directly and add a note.
            got, cached_utc, note = (
                _core_gates.sha256_file(path),
                None,
                f"could not cache the checksum: {type(e).__name__}",
            )
        cache[key] = {"sha256": got, "cached_utc": cached_utc, "note": note}
    return cache[key]["sha256"]


def _weights_memo_entry(path: str) -> dict:
    real = os.path.realpath(path, strict=True)
    st = os.stat(path)
    return _CACHE.get("weights_sha256", {}).get((real, st.st_size, st.st_mtime_ns, st.st_ctime_ns, st.st_ino), {})


def weights_check(data_dir: Optional[str], refresh: bool = False) -> tuple:
    """Check the parameter files under data_dir. Returns (reasons, details).

    Missing files are an error. Files whose hashes are not pinned are reported but allowed.
    """
    cp = check_pins_module()
    rep = cp.weights_report(pins(), data_dir, digest=True, digest_fn=functools.partial(weights_digest, refresh=refresh))
    for d in rep.get("files", {}).values():
        if isinstance(d, dict) and d.get("path"):
            m = _weights_memo_entry(d["path"])
            d["digest_cached_utc"], d["digest_memo_note"] = m.get("cached_utc"), m.get("note")
    reasons = []
    if rep["ok"] is None:
        reasons.append(rep["reason"])
    elif not rep["ok"]:
        missing = [rel for rel, d in rep["files"].items() if d["state"] == "missing"]
        parts = []
        if not rep["marker"]["present"]:
            parts.append(
                f"marker {rep['marker']['path']} missing (without it, ColabFold would download the parameters)"
            )
        if missing:
            parts.append("files missing: " + ", ".join(missing))
        reasons.append("parameters under " + str(data_dir) + ": " + "; ".join(parts))
    return reasons, rep


def weights_lines(details: Optional[dict]) -> List[str]:
    if not details:
        return []
    by_name = {os.path.basename(rel): d for rel, d in details.get("files", {}).items() if isinstance(d, dict)}
    out = []
    for line in check_pins_module().weights_lines(details, prefix=_report.PREFIX):
        name = line.split("weights=", 1)[1].split()[0] if "weights=" in line else None
        d = by_name.get(name, {})
        line = digest_memo.word(line, d.get("digest_cached_utc"))
        if d.get("digest_memo_note"):
            line += f" ({d['digest_memo_note']})"
        out.append(line)
    return out


def print_weights(details: Optional[dict], always: bool = False) -> None:
    always = (
        always
        or _report.verbose()
        or any(d.get("digest_memo_note") for d in (details or {}).get("files", {}).values() if isinstance(d, dict))
    )
    for line in weights_lines(details):
        if always or "NOT PINNED" in line:
            _report.emit(line)


def kit_state() -> Optional[dict]:
    m = sys.modules.get(_modes.KIT_MODULE)
    return getattr(m, "_STATE", None) if m is not None else None


def host_lever_state() -> Optional[dict]:
    m = sys.modules.get(_modes.HOST_LEVER_MODULE)
    return getattr(m, "_STATE", None) if m is not None else None


def tp_lever_state() -> Optional[dict]:
    m = sys.modules.get(_modes.TP_LEVER_MODULE)
    return m.state() if m is not None else None


KERNEL_SERVE = "opt_core.kernels.pallas_attn_serve"


def route_kernel_to_core():
    """Make `af2_flash_pallas` imports resolve to opt_core's copy of the kernel.

    Call this before importing `af2_pallas_attn`.
    """
    PAS = importlib.import_module(KERNEL_SERVE)
    name = PAS.KERNEL_FILE
    if name in sys.modules:
        return sys.modules[name]
    mod = PAS.kernel_module(require_gpu=False)
    sys.modules[name] = mod
    return mod


def msa_lever_state() -> Optional[dict]:
    m = sys.modules.get(_modes.MSA_LEVER_MODULE)
    return getattr(m, "_STATE", None) if m is not None else None


def col_lever_state() -> Optional[dict]:
    m = sys.modules.get(_modes.COL_LEVER_MODULE)
    return getattr(m, "_STATE", None) if m is not None else None


def apply_pair_word(kit, mode: str) -> str:
    """Make `af2_pallas_attn` use opt_core's attention op for `mode`."""
    from . import triattn_xla as _pair

    return _pair.bind(kit, _modes.tier_word(mode))


def compute_capability() -> Optional[str]:
    try:
        import jax

        for d in jax.devices():
            cc = getattr(d, "compute_capability", None)
            if cc:
                return str(cc)
    except Exception:  # noqa: BLE001
        return None
    return None


def trimul_lever_state() -> Optional[dict]:
    m = sys.modules.get(_modes.TRIMUL_LEVER_MODULE)
    return getattr(m, "_STATE", None) if m is not None else None


def triattn_lever_state() -> Optional[dict]:
    m = sys.modules.get(_modes.TRIATTN_LEVER_MODULE)
    return getattr(m, "_STATE", None) if m is not None else None


def transition_lever_state() -> Optional[dict]:
    m = sys.modules.get(_modes.TRANSITION_LEVER_MODULE)
    return getattr(m, "_STATE", None) if m is not None else None


def templ_lever_state() -> Optional[dict]:
    m = sys.modules.get(_modes.TEMPL_LEVER_MODULE)
    return getattr(m, "_STATE", None) if m is not None else None


def subbatch_lever_state() -> Optional[dict]:
    m = sys.modules.get(_modes.SUBBATCH_LEVER_MODULE)
    return getattr(m, "_STATE", None) if m is not None else None


def kit_lever_state() -> Optional[dict]:
    st = kit_state()
    if not isinstance(st, dict):
        return st
    m = sys.modules.get(_modes.TRIATTN_LEVER_MODULE)
    if m is None or not m._BIND.get("bound"):
        return st
    out = dict(st)
    out.update(m.bind_state())
    return out


def lever_states() -> dict:
    """Return each optimization's current state, or None if its module is not imported."""
    return {
        _modes.HOST_LEVER: host_lever_state(),
        _modes.SUBBATCH_LEVER: subbatch_lever_state(),
        _modes.TRIMUL_LEVER: trimul_lever_state(),
        _modes.LEVER: kit_lever_state(),
        _modes.MSA_LEVER: msa_lever_state(),
        _modes.TRIATTN_LEVER: triattn_lever_state(),
        _modes.COL_LEVER: col_lever_state(),
        _modes.TEMPL_LEVER: templ_lever_state(),
        _modes.TRANSITION_LEVER: transition_lever_state(),
        _modes.TP_LEVER: tp_lever_state(),
    }


def gate_n_gpu(mode: str, n_gpu: int, visible: Optional[int]) -> Optional[str]:
    """Return an error message for an unsupported `--n_gpu`, else None."""
    if int(n_gpu) == 1 and mode not in _modes.TP_MODES:
        return None
    try:
        big = importlib.import_module(_modes.TP_LEVER_MODULE)
    except ImportError as e:  # The installed opt_core lacks mem.ngpu or mem.rowpair_jax.
        import re as _re

        m = _re.search(r"cannot import name '(\w+)' from '([\w.]+)'", str(e))
        missing = f"{m.group(2)}.{m.group(1)}" if m else (getattr(e, "name", None) or str(e))
        return (
            f"core_missing:{missing} (--mode big and --n_gpu need opt_core.mem.ngpu and opt_core.mem.rowpair_jax. "
            "Run: bash run.sh install)"
        )
    return big.gate(mode, int(n_gpu), visible)


def process_mode() -> Optional[str]:
    """Return the mode chosen for this process, if any.

    An applied mode cannot be undone later in the same process.
    """
    return _STATE["applied"] or (_STATE["hooked"] or {}).get("mode") or getattr(_autoload.FINDER, "mode", None) or None


def late_activation_reason(mode: str) -> Optional[str]:
    for name, st in lever_states().items():
        if _STATE["report"] is None and st is not None and st.get("enabled"):
            return f"{name} was already enabled outside colabfold_opt"
    if _STATE["running"]:
        return f"a prediction run is in progress. Call enable() before {TRIGGER_MODULE}.{RUN_FUNCTION}"
    rep = _STATE["report"]
    if rep is not None and rep.get("active") and rep.get("mode") != mode:
        return f"mode {rep['mode']} is already active. Start a new process to use another mode"
    return None


def _pkg_version() -> str:
    from . import __version__

    return __version__


def _base_report(mode: str) -> dict:
    v = versions()
    return {
        "active": False,
        "mode": mode,
        "levers": [],
        "levers_applied": [],
        "levers_unavailable": [],
        "partial": [],
        "reason": None,
        "tokens_min": None,
        "tokens_max": None,
        "queries": None,
        "package_version": _pkg_version(),
        "colabfold_version": v["colabfold"],
        "alphafold_colabfold_version": v["alphafold_colabfold"],
        "jax_version": v["jax"],
        "jaxlib_version": v["jaxlib"],
        "dm_haiku_version": v["dm_haiku"],
        "gpu": None,
        "key": None,
        "stack_key": None,
        "kit": None,
        "kit_env": {},
        "notes": [],
        "route": None,
        "trigger": None,
        "data_dir": None,
        "pins": None,
        "weights": None,
        "kit_state": None,
        "core": None,
    }


def activate(
    mode: str,
    queries=None,
    strict: bool = False,
    dry_run: bool = False,
    trigger: Optional[str] = None,
    manifest_dir: Optional[str] = None,
    data_dir: Optional[str] = None,
    route: Optional[str] = None,
    print_line: bool = True,
    n_gpu: Optional[int] = None,
    refresh_digests: bool = False,
    predicts: bool = True,
) -> dict:
    """Check `mode`, apply it unless `dry_run` is set, then print and return the report.

    Under `strict`, raise ActivationError if activation fails. Reapplying an active mode returns the
    existing report.
    """
    from . import manifest as _manifest

    res = _modes.resolve(mode)
    n_gpu_reason = None
    if n_gpu is None:
        try:
            n_gpu = _modes.n_gpu_from_env()
        except ValueError as e:
            n_gpu, n_gpu_reason = 1, f"invalid number of GPUs: {e}"
    one_gpu = int(n_gpu) > 1 and not dry_run and not status().get("active") and _why_one_gpu(mode, int(n_gpu))
    if one_gpu:
        n_gpu = 1
        _warn(f"this run uses only one GPU, which is slower and fits only shorter inputs: {one_gpu}")
    if int(n_gpu) == 1 and _modes.TP_LEVER in res["levers"]:  # On one GPU, `big` runs without sharding.
        res = dict(res, levers=tuple(l for l in res["levers"] if l != _modes.TP_LEVER))
    dropped = {}
    for pm, pm_module in _modes.ONE_DEVICE_LEVERS:
        if int(n_gpu) > 1 and pm in res["levers"]:  # Drop single-GPU optimizations when the pair stack is sharded.
            res = dict(res, levers=tuple(l for l in res["levers"] if l != pm))
            dropped[pm] = importlib.import_module(pm_module).N_GPU_REASON
    if (
        _STATE["report"] is not None
        and _STATE["report"].get("mode") == mode
        and not dry_run
        and _STATE["report"].get("active")
    ):
        if queries is not None and status()["n_gpu"] == 1 and _modes.SUBBATCH_LEVER in status()["levers"]:
            longest = max([status()["tokens_max"] or 0, *map(_inputs.tokens, queries)])
            importlib.import_module(_modes.SUBBATCH_LEVER_MODULE).fit(
                longest, (status()["gpu"] or {}).get("memory_mib")
            )
        return dict(_STATE["report"])
    rep = _base_report(mode)
    rep.update(
        levers=list(res["levers"]),
        kit_env=dict(res["kit_env"]),
        levers_dropped=dict(dropped),
        route=route or ("dry-run" if dry_run else "in-process"),
        trigger=trigger,
        data_dir=data_dir or data_dir_env(),
        n_gpu=int(n_gpu),
    )
    rep["gpu"] = gpu_info()
    if one_gpu:
        rep["one_gpu_because"] = one_gpu
    if mode in _modes.TP_MODES or int(n_gpu) != 1:
        count = (rep["gpu"] or {}).get("count")
        if rep["gpu"] and count is None and dry_run and print_line:  # Without NVML, `check` vouches for only one GPU.
            count = 1
        g = n_gpu_reason or gate_n_gpu(mode, int(n_gpu), count)
        if g is None:
            rep["n_gpu_fields"] = importlib.import_module(_modes.TP_LEVER_MODULE).active_fields(int(n_gpu))
            rep["sharding"] = dict(rep["n_gpu_fields"]).get("sharding")
        else:
            rep.update(reason=g, levers_unavailable=list(res["levers"]))
            if dry_run:
                rep["would_refuse"] = g
            if not dry_run:
                _STATE["report"] = rep
            if print_line or not dry_run:
                _report.print_activation(rep, dry_run=dry_run)
            if manifest_dir and not dry_run:
                _manifest.write(manifest_dir, rep)
            if strict and not dry_run:
                raise ActivationError(g)
            return dict(rep)
    abl = _ablation.requested()  # MODEL_OPT_LEVERS_OFF removes the named optimizations from the mode.
    if abl:
        try:
            abl = _ablation.validate(mode, abl, res["levers"], int(n_gpu))
        except _ablation.AblationError as e:
            rep.update(reason=str(e), levers_unavailable=list(res["levers"]), levers_ablation_refused=list(abl))
            if dry_run:
                rep["would_refuse"] = str(e)
            else:
                _STATE["report"] = rep
            if dry_run and mode != "off":
                if print_line:
                    _report.print_activation(rep, dry_run=True)
            else:
                _report.emit(_report.NOT_ACTIVE_FMT.format(prefix=_report.PREFIX, reason=str(e)))
            if manifest_dir and not dry_run:
                _manifest.write(manifest_dir, rep)
            if strict and not dry_run:
                raise ActivationError(str(e))
            return dict(rep)
        res = _ablation.apply(res, abl)
        rep.update(levers=list(res["levers"]), kit_env=dict(res["kit_env"]), levers_ablated=list(abl))
        if not dry_run:
            # Unset environment variables that would re-enable the ablated optimizations.
            for k in _ablation.switches(abl):
                os.environ.pop(k, None)
    # Keep only `HOST_LEVER`, since the kernels need a suitable GPU.
    if not predicts and int(n_gpu) == 1 and (not rep["gpu"] or launched_by_pred()):
        res = dict(res, levers=tuple(l for l in res["levers"] if l == _modes.HOST_LEVER))
        rep["levers"] = list(res["levers"])
    cc = (rep["gpu"] or {}).get("compute_cap")
    rep["key"] = kernel_key(cc, rep["jax_version"])
    rep["stack_key"] = stack_key(cc, rep["jax_version"])
    target = os.environ.get(ENV_TARGET_GPU)
    if target and rep["gpu"] and target.lower() not in rep["gpu"]["name"].lower():
        rep["notes"].append(f"{ENV_TARGET_GPU}={target} but the visible GPU is {rep['gpu']['name']}")
    if mode == "off":
        if not dry_run:
            _STATE["report"] = rep
        if print_line or not dry_run:
            _report.print_activation(rep, dry_run=dry_run)
        return dict(rep)
    reasons: List[str] = []
    facts = _autoload.gate_core()
    rep["core"] = {"ok": True, "pinned": facts["pinned"], "installed": facts["installed"]}
    try:
        rep["kit"] = kit_home()
    except FileNotFoundError as e:
        reasons.append(str(e))
    try:  # Report an exception from any check as a rejection, not a traceback.
        pr, pdet = pins_check()
        rep["pins"] = pdet
        reasons += pr
        g = gate_jax(rep["jax_version"])
        if g:
            reasons.append(g)
        # Without a GPU, `check` fails, but a prediction goes on as in upstream.
        no_cpu = "cpu" not in (os.environ.get("JAX_PLATFORMS") or "cpu")
        g = predicts and (int(n_gpu) > 1 or no_cpu or dry_run and print_line) and gate_gpu(rep["gpu"])
        if g:
            reasons.append(g)
        rep["notes"] += [n for n in (jax_note(rep["jax_version"]), gpu_note(rep["gpu"])) if n]
        g = gate_switches()
        if g:
            reasons.append(g)
        wr, wdet = weights_check(rep["data_dir"], refresh=refresh_digests)
        rep["weights"] = wdet
        # In the process that runs the model, ColabFold checks for the files that it needs.
        reasons += wr if predicts and dry_run else []
        if print_line and not launched_by_pred():  # The `pred` command prints these lines once, in its own process.
            print_weights(wdet, always=dry_run)
    except Exception as e:  # noqa: BLE001
        if is_oom(e):
            raise
        reasons.append(f"could not check the installation: {type(e).__name__}: {e}")
    if not dry_run:
        late = late_activation_reason(mode)
        if late:
            reasons.append("too late to activate this mode: " + late)
    if reasons:
        rep["reason"] = "; ".join(reasons)
        rep["levers_unavailable"] = list(res["levers"])
        if dry_run:
            rep["would_refuse"] = rep["reason"]
            if print_line:
                _report.print_activation(rep, dry_run=True)
            return dict(rep)
        _STATE["report"] = rep
        _report.print_activation(rep)
        if manifest_dir:
            _manifest.write(manifest_dir, rep)
        if strict:
            raise ActivationError(rep["reason"])
        return dict(rep)
    counts = [_inputs.tokens(q) for q in queries] if queries is not None else []
    rep.update(
        tokens_min=min(counts) if counts else None,
        tokens_max=max(counts) if counts else None,
        queries=len(counts) if queries is not None else None,
    )
    if dry_run:
        if print_line:
            _report.print_activation(rep, dry_run=True)
        return dict(rep)
    spare = mode != "exact"
    if "alphafold.model.model" in _edits.edited_on_disk():
        _report.emit(
            f"{_report.PREFIX} NOTE the code of alphafold.model.model differs from ColabFold's release, "
            "so this run may be slower"
        )
    # Set up the compilation cache before any optimization compiles, unless `MODEL_OPT_LEVERS_OFF` disables it.
    _place_deployment(rep)
    share = os.environ.get("CUDA_MPS_ACTIVE_THREAD_PERCENTAGE", "")
    if re.match(r" *0*\d\d?(\D|$)", share):
        _warn(
            "CUDA_MPS_ACTIVE_THREAD_PERCENTAGE is below 100, so on an H100 or H200 results can be wrong with no error. "
            "On those GPUs, request a whole GPU"
        )
    if predicts and not rep["gpu"]:
        _warn("nvidia-smi shows no GPU. On a CPU, a prediction can take hours")
    res = _without_what_cannot_run(res, rep)
    _STATE["applied"] = mode  # Set even if an optimization fails below, because the others stay enabled.
    kit = None
    refused: Dict[str, str] = {}  # Collect failures from every optimization so one error lists them all.
    held: Dict[str, str] = {}
    try:
        if mode in _modes.TP_MODES and _modes.TP_LEVER not in res["levers"]:
            importlib.import_module(_modes.TP_LEVER_MODULE).apply(int(n_gpu))
        sparing = contextlib.ExitStack()
        if spare:
            sparing.enter_context(_edits.sparing_edited_layers())
        for name in res["levers"]:
            try:
                if name == _modes.HOST_LEVER:
                    importlib.import_module(_modes.HOST_LEVER_MODULE).enable()
                elif name == _modes.SUBBATCH_LEVER:
                    mem = (rep.get("gpu") or {}).get("memory_mib")
                    rep["subbatch"] = importlib.import_module(_modes.SUBBATCH_LEVER_MODULE).enable(
                        tokens=rep.get("tokens_max"), device_bytes=int(mem) * 2**20 if mem else None, n_gpu=int(n_gpu)
                    )
                elif name == _modes.TRIMUL_LEVER:
                    importlib.import_module(_modes.TRIMUL_LEVER_MODULE).enable(mode=mode)
                elif name == _modes.MSA_LEVER:
                    importlib.import_module(_modes.MSA_LEVER_MODULE).enable()
                elif name == _modes.TRIATTN_LEVER:
                    importlib.import_module(_modes.TRIATTN_LEVER_MODULE).enable()
                elif name == _modes.COL_LEVER:
                    importlib.import_module(_modes.COL_LEVER_MODULE).enable()
                elif name == _modes.TEMPL_LEVER:
                    importlib.import_module(_modes.TEMPL_LEVER_MODULE).enable()
                elif name == _modes.TRANSITION_LEVER:
                    importlib.import_module(_modes.TRANSITION_LEVER_MODULE).enable(mode=mode)
                elif name == _modes.TP_LEVER:
                    sparing.close()  # Sharding builds on the kernels, and stays on if they fail.
                    importlib.import_module(_modes.TP_LEVER_MODULE).apply(int(n_gpu))
                elif name == _modes.LEVER:
                    kp = kit_pythonpath()
                    if kp not in sys.path:
                        sys.path.insert(0, kp)
                    os.environ.update(res["kit_env"])
                    route_kernel_to_core()
                    # With these environment variables set, the kit module enables itself on import.
                    kit = importlib.import_module(_modes.KIT_MODULE)
                    st = kit_state()
                    if not (st and st.get("enabled")):
                        kit.enable()  # Enable explicitly if the module was imported before the variables were set.
                    rep["attn_word"] = apply_pair_word(kit, mode)
                else:
                    raise RuntimeError(f"mode {mode} has an unknown optimization: {name}")
            except Exception as e:  # noqa: BLE001
                if is_oom(e):  # Let out-of-memory errors propagate instead of recording them as failures.
                    raise
                refused[name] = repr(e)
        sparing.close()
    except Exception as e:  # noqa: BLE001
        if is_oom(e):
            raise
        refused[_modes.TP_LEVER] = repr(e)
    needed = _modes.HOST_LEVER, _modes.TP_LEVER
    if refused and spare and refused.keys().isdisjoint(needed) and not rep.get("jax_failed"):
        _edits._KERNELS["failed"] = True  # Bypass every kernel, since one may be half installed.
        rep["levers_dropped"].update({name: "failed_start" for name in res["levers"] if name not in needed})
        res = dict(res, levers=tuple(name for name in res["levers"] if name in needed))
        rep["levers"] = list(res["levers"])
        _warn(
            f"{', '.join(refused)} could not start, so this run goes on without the GPU kernels, which is slower and "
            f"needs more GPU memory: {next(iter(refused.values()))}"
        )
    elif refused:
        rep["reason"] = "could not enable " + "; ".join(f"{n}: {why}" for n, why in refused.items())
        rep["levers_unavailable"] = list(res["levers"])
        if held:
            rep["lever_fallbacks"] = dict(held)
        _STATE["report"] = rep
        _report.print_activation(rep)
        if manifest_dir:
            _manifest.write(manifest_dir, rep)
        if strict:
            raise ActivationError(rep["reason"]) from None
        return dict(rep)
    st = kit_state()
    rep["kit_state"] = dict(st) if st else None
    hs = host_lever_state()
    rep["lever_states"] = {n: (dict(s) if s else None) for n, s in lever_states().items() if n in res["levers"]}
    probes = _registry.applied(kit)
    rep["levers_applied"] = [n for n in res["levers"] if probes.get(n)]
    rep["levers_unavailable"] = [n for n in res["levers"] if not probes.get(n)]
    rep["patch_marker"] = _registry.patch_marker_present() if _modes.LEVER in res["levers"] else None
    rep["markers"] = {n: _registry.marker_present(n) for n in res["levers"]}
    rep["switches_not_wired"] = {n: probes.get(n) for n in _registry.NOT_WIRED}
    unmarked = [n for n in rep["levers_applied"] if not rep["markers"].get(n)]
    # A missing marker means the patch failed and upstream code would run.
    if not rep["levers_unavailable"] and unmarked:
        rep["levers_applied"], rep["levers_unavailable"] = [], list(res["levers"])
        m = _registry.MARKERS[unmarked[0]]
        rep["reason"] = (
            f"{unmarked[0]}: could not patch {m[1]}.{m[2]} ({m[3]} is not set), so the original code would run"
        )
        _STATE["report"] = rep
        _report.print_activation(rep)
        if manifest_dir:
            _manifest.write(manifest_dir, rep)
        if strict:
            raise ActivationError(rep["reason"])
        return dict(rep)
    if rep["levers_unavailable"] and held and all(n in held for n in rep["levers_unavailable"]):
        rep["lever_fallbacks"] = {n: held[n] for n in rep["levers_unavailable"]}
        rep.update(active=False, reason="lever_fallback: " + _report.lever_fallback_detail(rep))
        _STATE["report"] = rep
        _report.emit(_report.lever_refused_line(rep))
        if manifest_dir:
            _manifest.write(manifest_dir, rep)
        if strict:
            raise ActivationError(rep["reason"])
        return dict(rep)
    if rep["levers_unavailable"]:
        rep["reason"] = (
            f"these optimizations did not turn on: {', '.join(rep['levers_unavailable'])} "
            f"(states={rep['lever_states']!r})"
        )
        _STATE["report"] = rep
        _report.print_activation(rep)
        if strict:
            raise ActivationError(rep["reason"])
        return dict(rep)
    rep.update(active=True, reason=None)
    if _modes.LEVER in res["levers"]:
        _warn_of_untuned_jax(rep["jax_version"])
        atexit.register(_warn_of_failed_cudnn)
    _STATE["report"] = rep
    _report.print_activation(rep)
    _register_tally(manifest_dir)
    if manifest_dir:
        _manifest.write(manifest_dir, rep)
    return dict(rep)


def _warn(text: str) -> None:
    """Print a warning now and again at exit."""
    from opt_core.lost import _one_line

    _report.emit(line := f"{_report.PREFIX} WARNING: {_one_line(text)}")
    atexit.register(_report.emit, line)


def _why_one_gpu(mode: str, n_gpu: int) -> Optional[str]:
    """Return why a valid request for multiple GPUs has to run on one, if it does."""
    gpu = gpu_info()
    if not gpu or gate_n_gpu(mode, n_gpu, gpu.get("count")) or pins_check()[0]:
        return None
    if gpu.get("count", 0) is None:
        return "NVIDIA's monitoring library (NVML) cannot start"
    big = importlib.import_module(_modes.TP_LEVER_MODULE)
    return big.edit_in_the_way(importlib.import_module(big.MODEL).RunModel)


def _without_what_cannot_run(res: dict, rep: dict) -> dict:
    """Drop optimizations whose kernel requirements are not met, and warn."""
    for name, module in (
        (_modes.TRIMUL_LEVER, _modes.TRIMUL_LEVER_MODULE),
        (_modes.TRIATTN_LEVER, _modes.TRIATTN_LEVER_MODULE),
    ):
        if name not in res["levers"]:
            continue
        try:
            importlib.import_module(module).require()
        except Exception as why:  # noqa: BLE001
            if is_oom(why):
                raise
            if not hasattr(why, "kind"):  # Print the error now, since JAX may give its reason only once.
                _report.emit(f"{_report.PREFIX} ERROR: {why!r}")
                rep["jax_failed"] = True
                break
            as_exact = name == _modes.TRIMUL_LEVER  # The other kernels share this kernel's requirements.
            lost = [n for n in res["levers"] if n != _modes.HOST_LEVER] if as_exact else [name]
            res = dict(
                res, levers=tuple(n for n in res["levers"] if n not in lost), kit_env={} if as_exact else res["kit_env"]
            )
            rep.update(levers=list(res["levers"]), kit_env=dict(res["kit_env"]))
            rep["levers_dropped"].update(dict.fromkeys(lost, why.kind))
            effect = (
                (
                    f"mode {rep['mode']} runs as exact, which is slower and needs as much GPU memory "
                    "as the original ColabFold"
                )
                if as_exact
                else f"this run may be slower, because {name} is off"
            )
            _warn(f"{effect}: {str(why).split(' — ', 1)[-1].split('; fallback')[0]}")
    return res


def _warn_of_untuned_jax(version: str) -> None:
    tuned = getattr(sys.modules.get("opt_core.kernels.pallas"), "LINES", None)
    if tuned and ".".join(version.split(".")[:2]) not in tuned:
        _report.emit(
            f"{_report.PREFIX} WARNING: the fast kernels are not used with JAX {version}, so this run is slower and "
            "needs more GPU memory. Use JAX 0.5.3"
        )


def _warn_of_failed_cudnn() -> None:
    if "refused:cudnn:row_error" in getattr(sys.modules.get("opt_core.kernels.pallas.serve"), "COUNTS", ()):
        _report.emit(
            f"{_report.PREFIX} WARNING: cuDNN's attention failed, or doesn't support this input, "
            "so a slower kernel was used"
        )


def _place_deployment(rep: dict) -> None:
    """Enable the XLA compilation cache unless `MODEL_OPT_LEVERS_OFF` names it."""
    abl = set(rep.get("levers_ablated") or [])
    from . import xla_cache as _xla_cache

    if _xla_cache.NAME in abl:
        _xla_cache._STATE.update(
            enabled=False, state="off", reason=_ablation.REASON, detail=_ablation.ENV, source=None, dir=None
        )
        rep["xla_cache"] = dict(_xla_cache._STATE)
    else:
        _place_xla_cache(rep)


def _place_xla_cache(rep: dict) -> None:
    """Enable JAX's persistent compilation cache and record its state in the report."""
    from . import xla_cache as _xla_cache

    try:
        rep["xla_cache"] = _xla_cache.apply(stack_key())
    except Exception as e:  # noqa: BLE001
        if is_oom(e):
            raise
        _xla_cache._STATE.update(
            enabled=False, state="skipped", reason="placement_error", detail=repr(e), source=None, dir=None
        )
        rep["xla_cache"] = dict(_xla_cache._STATE)
    cache = rep["xla_cache"]
    if cache["state"] == "skipped" and cache["reason"] != "no_cache_root":
        _report.emit(
            f"{_report.PREFIX} WARNING: compiled programs cannot be cached ({cache['detail'] or cache['reason']}), so "
            "every run compiles again. Set COLABFOLD_OPT_JIT_ROOT to a private folder"
        )


def _register_tally(manifest_dir: Optional[str]) -> None:
    """Register the per-optimization status lines and manifest record written at exit."""
    from . import manifest as _manifest

    if manifest_dir:
        _STATE["manifest_dir"] = manifest_dir
    rep = _STATE["report"] or {}
    in_mode, applied = list(rep.get("levers") or []), list(rep.get("levers_applied") or [])
    skipped_reason = "activation_refused"
    states = lever_states()
    abl = set(rep.get("levers_ablated") or [])
    levers = {}
    for name in _registry.IN_MODE:
        if name in abl:
            levers[name] = ("off", _ablation.REASON, None)
        elif name not in in_mode:
            levers[name] = ("off", (rep.get("levers_dropped") or {}).get(name, "not_in_mode"), None)
        elif name in applied and rep.get("active"):
            levers[name] = ("on", None, functools.partial(_exit_evidence, name))
        elif name in (rep.get("lever_fallbacks") or {}):
            levers[name] = ("skipped", rep["lever_fallbacks"][name], None)
        else:
            levers[name] = ("skipped", skipped_reason, None)
    if rep.get("mode") in _modes.TP_MODES:
        levers[_modes.TP_LEVER] = (
            levers[_modes.TP_LEVER][0],
            levers[_modes.TP_LEVER][1],
            importlib.import_module(_modes.TP_LEVER_MODULE).exit_line,
        )
    from . import xla_cache as _xla_cache

    xs = _xla_cache._STATE
    if _xla_cache.NAME in abl:
        levers[_xla_cache.NAME] = ("off", _ablation.REASON, None)
    elif xs["state"] == "on":
        levers[_xla_cache.NAME] = ("on", None, _xla_cache.exit_evidence)
    else:
        levers[_xla_cache.NAME] = ("skipped", xs["reason"] if xs["state"] == "skipped" else skipped_reason, None)
    _report.register_exit_tally(
        kit_state() if _modes.LEVER in in_mode else None,
        _modes.KIT_MODULE if _modes.LEVER in in_mode else None,
        on_exit=lambda st: _manifest.record_exit(_STATE["manifest_dir"], st, lever_states())
        if _STATE["manifest_dir"]
        else None,
        levers=levers,
    )


def _exit_evidence(name: str):
    """Return an optimization's final state, noting if it was superseded or no model ran."""
    from . import manifest as _manifest

    st = lever_states().get(name)
    if not isinstance(st, dict):
        return st
    man = {
        "activation_report": _STATE["report"] or {},
        "lever_states_exit": {n: (dict(s) if isinstance(s, dict) else None) for n, s in lever_states().items()},
    }
    out = dict(st)
    word = _manifest.superseded_by(man, name)
    if word is not None:
        out["superseded_by"] = word
    case = _manifest.no_model_case(man)
    calls = st.get("calls")
    if case is not None and not (isinstance(calls, int) and calls >= 1):
        out["no_model_run"] = case
    return out if len(out) != len(st) else st


def status() -> dict:
    rep = _STATE["report"]
    return dict(rep) if rep is not None else {"active": False, "reason": "no mode has been activated in this process"}


def check(
    mode: str,
    data_dir: Optional[str] = None,
    print_line: bool = True,
    n_gpu: Optional[int] = None,
    refresh_digests: bool = False,
    predicts: bool = True,
) -> dict:
    """Run the activation checks without applying the mode."""
    return activate(
        mode,
        dry_run=True,
        data_dir=data_dir,
        print_line=print_line,
        n_gpu=n_gpu,
        refresh_digests=refresh_digests,
        predicts=predicts,
    )


def _asks_for_search(run, args: tuple, kwargs: dict) -> bool:
    passed = {**dict(zip(inspect.signature(run).parameters, args)), **kwargs}
    return "host_url" in passed or "mmseqs2" in str(passed.get("msa_mode")).lower()


def _chosen_servers() -> List[str]:
    """Return the search servers that the current call requests."""
    frames = [frame for frame, _ in traceback.walk_stack(sys._getframe())]
    running = {frame.f_code.co_name for frame in frames if frame.f_globals.get("__name__") == TRIGGER_MODULE}
    if "main" in running:
        return _inputs.chosen_servers(sys.argv[1:])
    asks = [
        _asks_for_search(*map(frame.f_locals.get, ("orig", "args", "kwargs")))
        for frame in frames
        if frame.f_code.co_name == "run" and frame.f_globals is globals()
    ]
    no_host = any(
        frame.f_locals.get("host_url") is default
        for frame in frames
        if frame.f_code.co_name == "run_mmseqs2" and frame.f_globals.get("__name__") == "colabfold.colabfold"
        for default in inspect.unwrap(frame.f_globals["run_mmseqs2"]).__defaults__ or ()
    )
    no_host |= any(
        frame.f_locals.get("host_url") is frame.f_globals.get("DEFAULT_API_SERVER")
        and "mmseqs2" not in str(frame.f_locals.get("msa_mode")).lower()
        for frame in frames
        if frame.f_code.co_name == "get_msa_and_templates" and frame.f_globals.get("__name__") == TRIGGER_MODULE
    )
    return [_inputs.PUBLIC_SERVER] * (
        all(asks) if asks else not no_host and running.isdisjoint(("run", "generate_af3_input"))
    )


def gate_servers(mode: str) -> None:
    if mode != "off":
        from opt_core import servers

        servers.gate(
            _report.TAG,
            "Or add --host-url to the command, or stay offline with an A3M file and without templates.",
            chosen=_chosen_servers,
        )


def hook_run_once_imported() -> None:
    """Hook `colabfold.batch.run` without importing it, since that import changes JAX's memory settings."""

    class Later(_autoload.Finder):
        def _fire(self, module):
            self.fired = module.__name__
            sys.meta_path.remove(self)
            hook_run(None, strict=False, module=module)

    if TRIGGER_MODULE in sys.modules:
        hook_run(None, strict=False)
    elif not any(isinstance(finder, _autoload.Finder) for finder in sys.meta_path):
        sys.meta_path.insert(0, Later(None))


def hook_run(mode: Optional[str], strict: bool = True, trigger: Optional[str] = None, module=None):
    """Wrap `colabfold.batch.run` to activate `mode` using the run's arguments.

    Under `strict`, a rejected activation exits with code 3 instead of running upstream.
    If `mode` is None, the hook activates nothing.
    """
    cb = module if module is not None else importlib.import_module(TRIGGER_MODULE)
    orig = getattr(cb, RUN_FUNCTION)
    how = {"mode": mode, "strict": strict, "trigger": trigger}
    if getattr(orig, "_colabfold_opt_hook", False):
        if mode and orig._colabfold_opt_how["mode"] is None:
            orig._colabfold_opt_how.update(how)
            _STATE["hooked"] = how
        return orig

    gate_servers(mode)
    # Callers may have imported `run` already, so patch its code in place.
    imported, defaults = None, getattr(orig, "__defaults__", None)
    if not trigger and getattr(orig, "__globals__", None) is vars(cb):
        imported, orig = orig, types.FunctionType(orig.__code__, orig.__globals__, argdefs=orig.__defaults__)
        cb._colabfold_opt_run, imported.__wrapped__ = lambda *args, **kwargs: run(*args, **kwargs), orig
        imported.__code__ = (lambda *args, **kwargs: globals()["_colabfold_opt_run"](*args, **kwargs)).__code__

    @functools.wraps(orig)
    def run(*args, **kwargs):
        nonlocal defaults
        if imported and orig.__defaults__ is defaults:  # A script may have changed a default, such as the server.
            orig.__defaults__ = defaults = imported.__defaults__
        given = functools.partial(run_argument, orig, args, kwargs)
        _inputs.refuse_databases(
            given("custom_template_path"),
            given("use_templates")
            and (cache := given("custom_template_cache_path"))
            and any(isinstance(query[3], Path) for query in given("queries"))
            and cache,
        )
        mode, strict = how["mode"] or status().get("active") and status()["mode"], how["strict"]
        if not mode:
            return orig(*args, **kwargs)
        queries = kwargs["queries"] if "queries" in kwargs else (args[0] if args else None)
        data_dir = given("data_dir")
        from . import manifest as _manifest

        census = no_model_run_census(orig, args, kwargs, queries, safe_filename=getattr(cb, "safe_filename", None))
        try:
            activate(
                mode,
                queries=queries,
                strict=strict,
                trigger=trigger,
                route="env" if trigger else "hook",
                predicts=census["case"] != _manifest.NUM_MODELS_0,
                manifest_dir=_manifest.work_dir(),
                data_dir=str(data_dir) if data_dir is not None else None,
            )
        except _modes.UnsupportedMode as e:
            _report.emit(_report.NOT_ACTIVE_FMT.format(prefix=_report.PREFIX, reason=str(e)))
            if strict:
                sys.exit(_report.EXIT_NOT_ACTIVE)
        except ActivationError:
            sys.exit(_report.EXIT_NOT_ACTIVE)
        record_no_model_run(census)
        if launched_by_pred() and census["case"] == _manifest.NUM_MODELS_0:  # `pred` hides the GPU from such runs.
            logging.getLogger(TRIGGER_MODULE).addFilter(lambda record: "no GPU detected" not in str(record.msg))
        _STATE["running"] += 1
        try:
            out = orig(*args, **kwargs)
        finally:
            _STATE["running"] -= 1
        all_failed = (
            (before := census.get("stamps"))
            and not census["case"]
            and _manifest.stamps(str(given("result_dir")), before) == before
        )
        # If all jobs failed, skip this check under `pred`, which reports the failure, and in user
        # code, which may go on to other inputs.
        if not all_failed or not launched_by_pred() and sys.argv[0].endswith(("colabfold_batch", "colabfold/batch.py")):
            now = _manifest.stamps(str(given("result_dir")), before or ())
            post_run_partial(
                strict,
                bool(now)
                and not all_failed
                and all(now[j] and (given("keep_existing_results", True) or now[j] != before[j]) for j in now),
            )
        return out

    hook = imported or run  # Reuse the original function object so that it can still be pickled.
    hook._colabfold_opt_hook, hook._colabfold_opt_stock = True, orig
    setattr(cb, RUN_FUNCTION, hook)
    hook._colabfold_opt_how = how
    if mode:
        _STATE["hooked"] = how
    return hook


def post_run_partial(strict: bool, complete: bool = False) -> None:
    """Check after the run for active optimizations that unexpectedly handled no calls.

    Under `strict`, this can exit the process with code 3.
    """
    from . import manifest as _manifest

    rep = _STATE["report"]
    if not rep or not rep.get("active"):
        return
    st = kit_state()
    man = {
        "activation_report": rep,
        "kit_state_exit": dict(st) if st else None,
        "lever_states_exit": {n: (dict(s) if s else None) for n, s in lever_states().items()},
    }
    case = _manifest.no_model_case(man)
    if case is not None:
        if strict and not launched_by_pred():
            idle = _manifest.idle_levers(man)
            _report.emit(
                _report.idle_line(
                    case,
                    idle,
                    rep.get("queries"),
                    _manifest.no_model_detail(
                        case, how=rep.get("no_model_run_how"), done=rep.get("no_model_run_done"), idle=idle
                    ),
                )
            )
        return
    # Edited upstream model code can leave the kernels unused.
    if (
        (_edits._KERNELS["failed"] and (host_lever_state() or {}).get("calls"))
        or _edits._note_own_network.cache_info().currsize
        or "alphafold.model.modules_multimer" in _edits.edited_on_disk()
    ):
        rep["edited_layers"] = True
        if _manifest.work_dir():
            _manifest.write(_manifest.work_dir(), rep)
    partial = _manifest.partial_levers(man)
    if partial and (complete or launched_by_pred()) and _manifest.only_slower(partial, man):
        if not launched_by_pred() and rep.get("warned_unused") != partial:
            rep["warned_unused"] = partial
            _report.emit(_manifest.unused_warning(partial, man))
        return
    if partial:
        if strict:
            _report.emit(_report.partial_exit_line(_manifest.engaged_detail(partial, man)))
            sys.exit(_report.EXIT_NOT_ACTIVE)
        return
    excess = _manifest.excess_fallbacks(man)
    if excess and strict and not launched_by_pred():
        _report.emit(
            _report.fallback_excess_line(
                _manifest.fallback_detail(
                    excess, _manifest.fallback_census(dict(st), _manifest.superseded_calls(man, _modes.LEVER))
                )
            )
        )


def launched_by_pred() -> bool:
    from . import manifest as _manifest

    return _manifest.ENV_LAUNCH_ID in os.environ


def run_argument(orig, args: tuple, kwargs: dict, name: str, default=None):
    """Return the value `run` receives for parameter `name` on this call."""
    if name in kwargs:
        return kwargs[name]
    try:
        params = inspect.signature(orig).parameters
    except (TypeError, ValueError):
        return default
    names = list(params)
    if name in names:
        i = names.index(name)
        if params[name].kind in (
            inspect.Parameter.POSITIONAL_ONLY,
            inspect.Parameter.POSITIONAL_OR_KEYWORD,
        ) and i < len(args):
            return args[i]
        if params[name].default is not inspect.Parameter.empty:
            return params[name].default
    return default


def no_model_run_census(orig, args: tuple, kwargs: dict, queries, safe_filename=None) -> dict:
    """Predict from `run`'s arguments whether it will build any model."""
    from . import manifest as _manifest

    out = {"case": None, "how": None, "done": {}}
    try:
        num_models = run_argument(orig, args, kwargs, "num_models")
        result_dir = run_argument(orig, args, kwargs, "result_dir")
        keep = run_argument(orig, args, kwargs, "keep_existing_results", True)
        prefix = run_argument(orig, args, kwargs, "jobname_prefix", None)
        names = _inputs.job_names(queries, prefix, safe_filename=safe_filename) if queries is not None else []
        rd = str(result_dir) if result_dir is not None else None
        done = {n: _manifest.completion(rd, n) for n in names}
        case = _manifest.no_model_run(num_models, names, rd, keep_existing=bool(keep))
        out.update(
            stamps=rd and _manifest.stamps(rd, names),
            case=case,
            how=(f"num_models={num_models}" if case == _manifest.NUM_MODELS_0 else None),
            done={n: a for n, a in done.items() if a} if case == _manifest.ALL_JOBS_DONE else {},
        )
    except Exception as e:  # noqa: BLE001
        if is_oom(e):
            raise
        out["error"] = repr(e)
    return out


def record_no_model_run(census: Optional[dict]) -> None:
    """Record the `no_model_run_census` result in the activation report and manifest."""
    from . import manifest as _manifest

    rep = _STATE["report"]
    if rep is None:
        return
    census = census or {}
    had = rep.get("no_model_run")
    rep["no_model_run"] = census.get("case")
    rep["no_model_run_how"] = census.get("how")
    rep["no_model_run_done"] = dict(census.get("done") or {})
    mdir = _manifest.work_dir()
    if (rep["no_model_run"] is not None or had is not None) and mdir and os.path.isfile(_manifest.path(mdir)):
        _manifest.write(mdir, rep)


def reset_for_tests() -> None:
    _STATE.update(report=None, running=0, manifest_dir=None, hooked=None, applied=None)
    _CACHE.clear()
    _edits._KERNELS.update(removable=False, failed=False)
    _report.reset_tally_for_tests()
    m = sys.modules.get(_modes.HOST_LEVER_MODULE)
    if m is not None:
        m.reset_for_tests()
    x = sys.modules.get("colabfold_opt.xla_cache")
    if x is not None:
        x.reset_for_tests()
    b = sys.modules.get(_modes.TP_LEVER_MODULE)
    if b is not None:
        b.reset_for_tests()
    for name in (
        _modes.SUBBATCH_LEVER_MODULE,
        _modes.TRIMUL_LEVER_MODULE,
        _modes.MSA_LEVER_MODULE,
        _modes.TRIATTN_LEVER_MODULE,
        _modes.COL_LEVER_MODULE,
        _modes.TEMPL_LEVER_MODULE,
        _modes.TRANSITION_LEVER_MODULE,
    ):
        lm = sys.modules.get(name)
        if lm is not None:
            lm.reset_for_tests()
