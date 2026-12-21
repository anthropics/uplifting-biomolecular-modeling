"""Resolve modes against the kit's files and check them before anything runs.

`exact` (the default) runs the kit's `optimized_scripts/borzoi_sad.py`, and `off` runs the pinned upstream
`borzoi_sad.py` in a clean subprocess. The kit's statistics writer is in `optimized_scripts/kitlib/writer.py` and
uses upstream's expressions.
"""

from __future__ import annotations

import importlib.metadata as _md
import importlib.machinery
import os
import platform
import shutil
import subprocess
import sys
from typing import Dict, Optional

from . import kit

MODES = ("off", "exact")
DEFAULT_MODE = "exact"
KIT_MODES = ("exact",)
from . import ENV

KIT_ENV_PREFIX = "KIT_"
TARGET_GPU_ENV = "MODEL_OPT_TARGET_GPU"
TESTED_GPU_CC = {"9.0": "H100", "8.0": "A100"}  # Compute capabilities covered by `configs/`. Other GPUs still run.
DET_RECIPE = {  # Environment for `--det 1`: pin numpy CPU dispatch and BLAS threads.
    "NPY_DISABLE_CPU_FEATURES": (
        "AVX512F,AVX512CD,AVX512_SKX,AVX512_CLX,AVX512_CNL,AVX512_ICL,AVX512_SPR,AVX2,FMA3,X86_V3,X86_V4"
    ),
    "OPENBLAS_CORETYPE": "Haswell",
    "OPENBLAS_NUM_THREADS": "1",
    "TF_CUDNN_USE_AUTOTUNE": "0",  # Use cuDNN's fixed heuristic, not per-process autotuning.
}

_LAST: Optional[dict] = None


class ActivationError(RuntimeError):
    """Raised when a requested mode is unknown or cannot be enabled."""


def _dist_version(name: str) -> Optional[str]:
    try:
        return _md.version(name)
    except _md.PackageNotFoundError:
        return None


def package_version() -> Optional[str]:
    v = _dist_version("borzoi_opt") or _dist_version("borzoi-opt")
    if v:
        return v
    pkg = sys.modules.get("borzoi_opt")
    return getattr(pkg, "__version__", None) if pkg is not None else None


def stack_versions() -> Dict[str, Optional[str]]:
    """Return installed versions of upstream dependencies without importing them."""
    return {
        k: _dist_version(k)
        for k in ("tensorflow", "baskerville", "borzoi", "numpy", "h5py", "pandas", "pysam", "scipy")
    }


def stack_drift(versions: Dict[str, Optional[str]], root: Optional[str] = None) -> list:
    """Describe installed versions that differ from `stock/PINS.json`, for information only."""
    try:
        p = kit.pins(root)
    except (OSError, ValueError, kit.KitError) as e:
        return [f"could not read the tested versions from stock/PINS.json ({type(e).__name__})"]
    tested = dict(p.get("pins") or {})
    if p.get("python"):
        tested["python"] = str(p["python"])
    found = dict(versions or {})
    found["python"] = platform.python_version()
    out = []
    for name in ("python",) + tuple(k for k in found if k != "python"):
        want = tested.get(name)
        if want is None:
            continue
        have = found.get(name)
        if have is None:
            out.append(f"{name} not installed (tested {want})")
        elif str(have) != str(want):
            out.append(f"{name} {have} (tested {want})")
    return out


def stock_importable() -> Dict[str, bool]:
    return {
        n: importlib.machinery.PathFinder.find_spec(n) is not None
        for n in ("tensorflow", "baskerville", "h5py", "pysam")
    }


def gpu_info() -> Optional[dict]:
    """Return name, memory and compute capability of the first GPU, or None."""
    smi = shutil.which("nvidia-smi")
    if not smi:
        return None
    try:
        out = subprocess.run(
            [smi, "--query-gpu=name,memory.total,compute_cap", "--format=csv,noheader,nounits"],
            capture_output=True,
            text=True,
            timeout=120,
        )
    except (OSError, subprocess.SubprocessError):
        return None
    if out.returncode != 0 or not out.stdout.strip():
        return None
    parts = [p.strip() for p in out.stdout.strip().splitlines()[0].split(",")]
    info: dict = {"name": parts[0] if parts else None}
    if len(parts) > 1:
        try:
            info["memory_mib"] = int(float(parts[1]))
        except ValueError:
            info["memory_mib"] = parts[1]
    if len(parts) > 2:
        info["cc"] = parts[2]
    return info


def gpu_matches_target(gpu: Optional[dict], target: Optional[str]) -> Optional[bool]:
    if not target or not gpu or not gpu.get("name"):
        return None
    return target.upper() in str(gpu["name"]).upper().replace(" ", "")


def kit_mode_table(root: Optional[str] = None) -> dict:
    """Return a dict that maps `exact` to its configuration, read from the kit's files."""
    wt = kit.writer_table(root)
    return {"exact": {"writer": wt["writer"], "env": dict(kit.KIT_COMPOSITION), "tier": wt["tier"]}}


def check_mode(mode: Optional[str]) -> str:
    m = (mode or DEFAULT_MODE).strip().lower()
    if m not in MODES:
        raise ActivationError(f"unknown mode {mode!r} (expected {'|'.join(MODES)})")
    return m


def drop_kit_variables() -> None:
    """Unset the variables that exact mode manages itself, so that they can't turn it off."""
    from . import report

    if not any(name.startswith(KIT_ENV_PREFIX) for name in os.environ):
        return
    for name in kit_env_overrides(os.environ):
        del os.environ[name]
        report.log(f"{report.PREFIX} WARNING: ignoring {name}, which exact mode sets itself.")


def kit_env_overrides(environ, root: Optional[str] = None) -> Dict[str, str]:
    names = set(kit.kit_env_names(root))
    return {k: v for k, v in sorted(environ.items()) if k in names}


def resolve(
    mode: Optional[str] = None,
    *,
    environ=None,
    root: Optional[str] = None,
    route: str = "cli",
    dry_run: bool = False,
    read_gpu: bool = True,
    det: bool = False,
) -> dict:
    """Check whether `mode` can run here and return a report, applying nothing.

    Raises for an unknown mode. GPU and package version mismatches become notes, not errors.
    """
    environ = os.environ if environ is None else environ
    m = check_mode(mode)
    rep: dict = {
        "mode": m,
        "route": route,
        "dry_run": dry_run,
        "det": bool(det),
        "package_version": package_version(),
        "versions": stack_versions(),
        "stock_importable": stock_importable(),
        "env_switch": environ.get(ENV),
        "ok": True,
        "reason": None,
        "notes": [],
    }
    gpu = gpu_info() if read_gpu else None
    target = environ.get(TARGET_GPU_ENV)
    rep["gpu"] = gpu
    rep["target_gpu"] = target
    rep["gpu_matches_target"] = gpu_matches_target(gpu, target)
    if rep["gpu_matches_target"] is False:
        rep["notes"].append(f"GPU {gpu.get('name')!r} does not match the configured target {target}")
    if gpu and gpu.get("cc") and str(gpu["cc"]) not in TESTED_GPU_CC:
        rep["notes"].append(
            f"GPU compute capability {gpu['cc']} ({gpu.get('name')}) is not among those tested "
            f"({', '.join(cc + ' ' + n for cc, n in TESTED_GPU_CC.items())}); using the same optimizations"
        )
    rep["stack_drift"] = stack_drift(rep["versions"], root)
    if rep["stack_drift"]:
        rep["notes"].append("versions differ from those tested: " + ", ".join(rep["stack_drift"]))
    stock = kit.check_stock(kit.ENTRY, root, environ)
    rep["stock"] = {k: stock.get(k) for k in ("entry", "sha256", "pinned", "reason")}
    if m == "off":
        rep["active"] = False
        rep["entry"] = stock["entry"]
        rep["kit"] = None
        rep["env"] = dict(DET_RECIPE) if det else {}
        rep["env_stripped"] = sorted(k for k in environ if k.startswith(KIT_ENV_PREFIX) or k == ENV)
        if not stock["ok"]:
            rep["ok"] = False
            rep["reason"] = stock["reason"]
        return _remember(rep)
    kv = kit.check_kit(root)
    rep["kit"] = {k: kv.get(k) for k in ("dir", "frozen", "frozen_dir", "entry", "declared_frozen_dirs", "reason")}
    rep["kit"]["name"] = kit.kit_name()
    if not kv["ok"]:
        rep.update(active=False, ok=False, reason=kv["reason"], entry=kv.get("entry"), env={})
        return _remember(rep)
    try:
        table = kit_mode_table(root)
    except (ActivationError, kit.KitError, OSError) as e:
        rep.update(active=False, ok=False, reason=str(e), entry=kv["entry"], env={})
        return _remember(rep)
    row = table[m]
    rep["entry"] = kv["entry"]
    rep["writer"] = row["writer"]
    rep["tier"] = row["tier"]
    rep["env"] = dict(row["env"])
    if det:
        rep["env"].update(DET_RECIPE)
    rep["levers"] = [name for name, lv in _registry().items() if m in lv.modes]
    rep["kit_env_overrides"] = kit_env_overrides(environ)
    # Reject user-set KIT_* variables that the kit reads, since they change the mode's configuration.
    if rep["kit_env_overrides"]:
        names = ", ".join(f"{k}={v}" for k, v in rep["kit_env_overrides"].items())
        rep.update(
            active=False,
            ok=False,
            reason=f"the environment sets {names}. Mode {m} manages these variables itself, so unset them.",
        )
        return _remember(rep)
    if not rep["stock_importable"]["baskerville"]:
        rep["notes"].append("cannot import baskerville; activate your Borzoi environment")
    if not stock["ok"]:
        rep["notes"].append(f"original script: {stock['reason']}")
    rep["active"] = not dry_run
    return _remember(rep)


def applied(rep: dict, stamp: Optional[dict]) -> dict:
    """Summarize which optimizations a kit run applied, from its `kit_stamp.json`."""
    levers = list(rep.get("levers") or [])
    evidence: Dict[str, str] = {}
    partial: list = []
    reasons: list = []
    gated: list = []
    gated_levers: list = []
    routed: list = []
    routed_levers: list = []

    def fell(name: str, why: str) -> None:
        if name not in partial:
            partial.append(name)
            reasons.append(f"{name}: {why}")

    if not stamp:
        return {
            "levers_applied": [],
            "partial": levers,
            "gated": [],
            "gated_levers": [],
            "routed": [],
            "routed_levers": [],
            "evidence": {},
            "partial_reasons": ["the job did not write its run record (kit_stamp.json)"],
        }
    st = stamp
    if "post_applies" not in st:  # The run ended before optimizations were set up.
        levers = []
    # Record optimizations that fell back, with their reasons.
    for aside in filter(None, ((st.get(part) or {}).get("aside") for part in ("onehot", "forward"))):
        routed.append(aside["line"])
        routed_levers.extend(aside["levers"])
        levers = [name for name in levers if name not in aside["levers"]]
    if "kit_stamp" in levers:
        evidence["kit_stamp"] = f"kit_stamp.json was written (kit={st.get('kit')})"
    if "onehot_lut" in levers:
        oh = st.get("onehot") if isinstance(st.get("onehot"), dict) else {}
        if oh.get("kit_onehot") == "LUT":
            evidence["onehot_lut"] = f"onehot.kit_onehot=LUT (replaced {oh.get('replaced')})"
        else:
            fell("onehot_lut", f"the one-hot lookup table was not installed (onehot={st.get('onehot')!r})")
    if "copy_free_forward" in levers:
        fw = st.get("forward") if isinstance(st.get("forward"), dict) else {}
        want = (rep.get("env") or {}).get("KIT_FWD") == "1"
        if want and not fw.get("enabled"):
            fell(
                "copy_free_forward",
                f"KIT_FWD=1 was requested, but the job reported kit_fwd={fw.get('kit_fwd', 'absent')}",
            )
        elif int(fw.get("n_stock_calls") or 0) > 0:
            n_stock, n_calls = int(fw.get("n_stock_calls") or 0), int(fw.get("n_calls") or 0)
            fell(
                "copy_free_forward",
                f"{n_stock} of {n_stock + n_calls} model calls used the original code, because they set head_i",
            )
        else:
            evidence["copy_free_forward"] = (
                f"forward.kit_fwd={fw.get('kit_fwd')} n_calls={fw.get('n_calls')} "
                f"n_copy_free={fw.get('n_copy_free')} n_stock_calls=0"
            )
    if "graph_forward" in levers:
        fw = st.get("forward") if isinstance(st.get("forward"), dict) else {}
        n_calls, n_graph, n_traces = (
            int(fw.get("n_calls") or 0),
            int(fw.get("n_graph_calls") or 0),
            int(fw.get("n_traces") or 0),
        )
        if not fw.get("enabled") or not str(fw.get("graph") or "").startswith(("tf.function", "armed")):
            fell(
                "graph_forward",
                f"graph execution was not enabled (forward.graph={fw.get('graph')!r}, "
                f"kit_fwd={fw.get('kit_fwd', 'absent')})",
            )
        elif n_calls >= 2 and n_graph != n_calls - 1:  # Every call after the first should run the traced graph.
            fell("graph_forward", f"{n_graph} of {n_calls - 1} calls after the first ran the traced graph")
        else:
            evidence["graph_forward"] = (
                f"forward.graph n_graph_calls={n_graph} n_eager_calls={fw.get('n_eager_calls')} n_traces={n_traces}"
            )
    post_levers = [n for n in ("pipelined_chunked_post", "post_writer") if n in levers]
    if post_levers:
        if not st.get("post_applies"):  # Unsupported options fall back to upstream's post-processing.
            routed_levers.extend(post_levers)
            routed.append(
                "post=original:options — "
                + ", ".join(post_levers)
                + ": using the original post-processing. The parallel version needs a targets file (-t) with a "
                "strand_pair column, and only per-track statistics in --stats, not REF or ALT"
            )
        else:
            post = st.get("post") if isinstance(st.get("post"), dict) else {}
            n_fb, n_var = int(post.get("n_fallback_stock_path") or 0), int(post.get("n_variants") or 0)
            if "pipelined_chunked_post" in levers:
                if str(post.get("kit_post") or "") != "column_chunked_threaded_pipelined":
                    fell(
                        "pipelined_chunked_post",
                        f"the job reported post-processing {post.get('kit_post')!r} instead of the parallel version",
                    )
                else:
                    if n_fb > 0:
                        routed.append(
                            f"post=original:shape — pipelined_chunked_post: {n_fb}/{n_fb + n_var} variants used the "
                            "original post-processing, because their predictions have an unsupported shape"
                        )
                    evidence["pipelined_chunked_post"] = (
                        f"post.kit_post={post.get('kit_post')} n_variants={n_var} n_fallback_stock_path={n_fb}"
                    )
            if "post_writer" in levers:
                w = post.get("writer")
                w = w.get("writer") if isinstance(w, dict) else w
                if w != rep.get("writer"):
                    fell("post_writer", f"the job reported statistics writer {w!r} instead of {rep.get('writer')!r}")
                else:
                    evidence["post_writer"] = f"post.writer={w}"
    return {
        "levers_applied": [n for n in levers if n in evidence],
        "partial": partial,
        "partial_reasons": reasons,
        "gated": gated,
        "gated_levers": gated_levers,
        "routed": routed,
        "routed_levers": routed_levers,
        "evidence": evidence,
    }


def _registry():
    from . import registry

    return registry.LEVERS


def _remember(rep: dict) -> dict:
    global _LAST
    _LAST = rep
    return rep


def status() -> dict:
    return (
        dict(_LAST)
        if _LAST is not None
        else {"active": False, "reason": "borzoi_opt.enable() has not run in this process"}
    )


def enable(mode: Optional[str] = None, *, strict: bool = False, root: Optional[str] = None) -> dict:
    """Enable the mode's forward-pass and one-hot optimizations in this process.

    Post-processing optimizations need `borzoi-opt sad` or `BORZOI_OPT=exact borzoi_sad.py`. With
    `strict`, raise unless the mode is active.
    """
    rep = resolve(mode, root=root, route="python")
    main = sys.modules.get("__main__")
    main_file = getattr(main, "__file__", None)
    if rep["mode"] == "off":
        rep["reason"] = (
            rep["reason"] or "mode off: nothing to enable. To run the original script, use `borzoi-opt sad --mode off`"
        )
    elif rep["ok"] and main_file and kit.is_kit_entry(main_file, kit.ENTRY, root):
        rep["active"] = True
        rep["reason"] = None
        rep["notes"].append(f"already running the optimized script {main_file}")
    elif rep["ok"]:
        from . import _autoload

        rep["levers_installed"] = _autoload.engage(rep["mode"], main_file or "python", rep)
        rep["active"] = True
        rep["reason"] = None
        rep["notes"].append(
            f"enabled {', '.join(_autoload.LIBRARY_LEVERS)} in this process. To also speed up post-processing in "
            f"{kit.ENTRY}, run `borzoi-opt sad --mode {rep['mode']}` or `{ENV}={rep['mode']} {kit.ENTRY}`"
        )
    else:
        from . import report

        report.log(report.activation_line(rep))
    _remember(rep)
    if strict and not rep.get("active"):
        raise ActivationError(rep["reason"] or "not active")
    return rep
