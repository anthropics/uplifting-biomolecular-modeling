"""Paths, version pins, GPU detection and mode activation for the ProGen2 kit."""

from __future__ import annotations

import functools
import hashlib
import importlib.metadata as _md
import importlib.util
import json
import os
import pathlib
import platform
import re
import stat
import subprocess
import sys
import tempfile
import threading
import time
import traceback
import weakref
import zipfile
from typing import Dict, Optional, Tuple

from . import modes, report

ENV_STOCK_DIR, ENV_WEIGHTS, ENV_RUN_DIR, ENV_PYTHON = (
    "PROGEN2_STOCK_DIR",
    "PROGEN2_WEIGHTS",
    "PROGEN2_RUN_DIR",
    "PROGEN2_PYTHON",
)
# Path variables allowed in the upstream process environment.
DATA_ENV = (ENV_STOCK_DIR, ENV_WEIGHTS, ENV_RUN_DIR, ENV_PYTHON)
PROCESS_TIMEOUT_S = 6 * 60 * 60  # Wall-clock limit for spawned upstream scripts and pin checks.
STOCK_SUBDIR = os.path.join("stock", "src", "progen2")
PINS_RELPATH = os.path.join("stock", "PINS.json")
STOCK_FILES = (
    "sample.py",
    "likelihood.py",
    "tokenizer.json",
    os.path.join("models", "progen", "modeling_progen.py"),
    os.path.join("models", "progen", "configuration_progen.py"),
    "requirements.txt",
)
STOCK_LINKS = ("sample.py", "likelihood.py", "tokenizer.json", "models", "requirements.txt", "README.md")
WEIGHT_FILES = ("pytorch_model.bin", "config.json")
STACK_LIBS = ("torch", "transformers", "tokenizers")

# Known GPU classes: name substring and memory sizes in MiB (nvidia-smi `memory.total`), matched within 1%.
GPU_CLASSES: Dict[str, Tuple[str, Tuple[int, ...]]] = {
    "h100": ("H100", (81559,)),
    "h200": ("H200", (143771,)),
    "b200": ("B200", (183359,)),
    "a100": ("A100", (81920, 40960)),
}
STACK_ID = "cu128"

_STATE: Dict[str, object] = {"report": None}
SAMPLING_HANDLES = weakref.WeakSet()
_LOCK = threading.RLock()


class ActivationError(RuntimeError):
    pass


def one_at_a_time(function):
    """Serialize calls across threads, which share the kit's buffers."""

    @functools.wraps(function)
    def locked(*args, **kwargs):
        with _LOCK:
            return function(*args, **kwargs)

    return locked


def refusal(reason: str) -> ActivationError:
    """Print `reason` to stderr and return an ActivationError to raise."""
    print(report.refused_line(reason, escape="stopping"), file=sys.stderr, flush=True)
    return ActivationError(reason)


def set_seed(script, seed: Optional[int], deterministic: bool, device) -> None:
    """Without a seed, use upstream's default of 42, unless torch is already seeded.

    Other GPUs keep their random state if they hold a sampling model that was given its own seed.
    """
    cuda, own = script.torch.cuda, script.torch.device(device).index
    own = cuda.current_device() if own is None else own
    first_load, _STATE["loaded"] = "loaded" not in _STATE, True
    in_use = {h.gpu for h in SAMPLING_HANDLES if h.seeded and not h.closed}
    others = {gpu: cuda.get_rng_state(gpu) for gpu in in_use - {own}}
    # Detect unseeded torch, whose CPU and CUDA seeds differ and are large.
    if seed is not None or first_load and script.torch.initial_seed() != cuda.initial_seed() >= 2**32:
        script.set_seed(42 if seed is None else int(seed), deterministic=bool(deterministic))
    for gpu, state in others.items():
        cuda.set_rng_state(state, gpu)


# Kinds of error that a fault in the optimized code raises. Others, such as a caller's timeout, are not retried.
RETRIED = AssertionError, AttributeError, LookupError, RuntimeError, TypeError


def retry(error: Exception, original_call, device):
    """Redo a failed call with the original code. If that fails too, raise the first `error`."""
    traceback.clear_frames(error.__traceback__)  # Free the failed call's tensors.
    try:
        sys.modules["torch"].cuda.synchronize(device)  # Raises if the GPU has faulted.
        result = original_call()
    except (*RETRIED, ValueError) as second:
        traceback.clear_frames(second.__traceback__)
        raise error from None
    report.warn(
        "mostly using the original code, which is slower, because the optimized code failed "
        f"({type(error).__name__}: {str(error)[:100]})"
    )
    return result


def package_home() -> str:
    return os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def tree_home() -> str:
    return os.path.dirname(package_home())


def python() -> str:
    """Return the interpreter for spawned processes: `$PROGEN2_PYTHON` or this one."""
    return os.environ.get(ENV_PYTHON) or sys.executable


def kit_dir(kind: str) -> str:
    rel = {
        "serving": modes.SERVING_KIT_RELPATH,
        "forward": modes.FORWARD_ROOT_RELPATH,
        "scoring": modes.SCORING_KIT_RELPATH,
        "ew": modes.EW_KIT_RELPATH,
    }[kind]
    return os.path.join(package_home(), rel)


def stock_dir() -> str:
    return os.path.abspath(os.environ.get(ENV_STOCK_DIR) or os.path.join(tree_home(), STOCK_SUBDIR))


def absolute(path: str) -> str:
    """Return an absolute path without resolving links or '..'.

    os.path.abspath would give the wrong folder for a '..' that follows a link.
    """
    return str(pathlib.Path(path).absolute())


def weights_dir() -> Optional[str]:
    w = os.environ.get(ENV_WEIGHTS)
    if w:
        return absolute(w)
    d = os.path.join(tree_home(), "weights")
    return d if os.path.isdir(d) else None


def pins_path() -> str:
    return os.path.join(tree_home(), PINS_RELPATH)


def pins() -> dict:
    with open(pins_path(), "r", encoding="utf-8") as fh:
        return json.load(fh)


def upstream_name(variant: str) -> str:
    return modes.UPSTREAM_NAME[modes.check_variant(variant)]


def variant_of_upstream(upstream: str) -> str:
    """Return the variant whose upstream checkpoint name is `upstream`."""
    for v, up in modes.UPSTREAM_NAME.items():
        if up == upstream:
            return v
    raise ValueError(f"unknown model {upstream!r}")


def variant_weights(variant: str) -> Optional[str]:
    w = weights_dir()
    return os.path.join(w, upstream_name(variant)) if w else None


def check_pins_argv(variant: Optional[str] = None) -> list:
    """Build the command-line arguments for `stock/check_pins.py`."""
    argv = ["--stock-dir", stock_dir()]
    wdir = weights_dir()
    if wdir and os.path.isdir(wdir):
        argv += ["--weights-dir", wdir]
        v = modes.check_variant(variant)
        if v:
            argv += ["--size", upstream_name(v)]
    return argv


_RUN_ROOTS: Dict[str, str] = {}


def temporary_root() -> str:
    """Return the temp dir, preferring /tmp if the default is writable by others and not sticky."""
    mode = os.stat(tempfile.gettempdir()).st_mode
    return "/tmp" if mode & 0o022 and not mode & stat.S_ISVTX and os.access("/tmp", os.W_OK) else tempfile.gettempdir()


def _own_run_root(root: str) -> str:
    """Return `root` if owned and writable only by this user, else a new private temp dir."""
    if root in _RUN_ROOTS:
        return _RUN_ROOTS[root]
    why = None
    try:
        os.mkdir(root, 0o700)
    except FileExistsError:
        pass
    except OSError as e:
        why = f"it cannot be created ({e.strerror})"
    if why is None:
        st = os.lstat(root)
        if stat.S_ISLNK(st.st_mode):
            why = "it is a symbolic link (remove it)"
        elif not stat.S_ISDIR(st.st_mode):
            why = "it is not a directory (remove it)"
        elif hasattr(os, "getuid") and st.st_uid != os.getuid():
            why = f"it belongs to uid {st.st_uid} and you are uid {os.getuid()} (ask its owner to remove it)"
        elif st.st_mode & 0o022:
            why = f"it is not private (mode {st.st_mode & 0o7777:04o}; fix it with chmod go-w)"
    use = root
    if why is not None:
        use = tempfile.mkdtemp(prefix=os.path.basename(root) + "-", dir=os.path.dirname(root))
        sys.stderr.write(
            f"[progen2-opt] run directory {root} cannot be used: {why}. Set {ENV_RUN_DIR} to a private directory. "
            f"Using {use} for now\n"
        )
        sys.stderr.flush()
    _RUN_ROOTS[root] = use
    return use


def _link(src: str, dst: str) -> None:
    try:
        os.symlink(src, dst)
    except FileExistsError:
        if not (os.path.islink(dst) and os.readlink(dst) == src):
            raise


def workdir(variant: Optional[str] = None, create: bool = True) -> str:
    """Create the upstream run directory with symlinks to the checkout and weights.

    Upstream scripts look for `./checkpoints/<name>` and `tokenizer.json` in the cwd.
    """
    sd = stock_dir()
    w = weights_dir()
    root = os.environ.get(ENV_RUN_DIR)
    if not root:
        root = os.path.join(temporary_root(), f"progen2-opt-{os.getuid() if hasattr(os, 'getuid') else 'u'}")
        # With create=False, the returned path is not ownership-checked, so do not read from it.
        root = _own_run_root(root) if create else root
    # Give each (checkout, weights) pair its own run directory so stale links to other weights are never used.
    run = os.path.join(os.path.abspath(root), "run-" + hashlib.sha256((sd + "|" + (w or "")).encode()).hexdigest()[:12])
    if not create:
        return run
    for folder in (os.path.dirname(run), run, os.path.join(run, "checkpoints")):
        # Code is imported from the run directory, so keep new folders private.
        os.makedirs(folder, mode=0o700, exist_ok=True)
    for name in STOCK_LINKS:
        src, dst = os.path.join(sd, name), os.path.join(run, name)
        if not os.path.exists(src):
            if name in STOCK_FILES:
                raise refusal(f"the original ProGen2 code at {sd} is missing {name}")
            continue
        _link(src, dst)
    if w:
        for v, up in modes.UPSTREAM_NAME.items():
            src, dst = os.path.join(w, up), os.path.join(run, "checkpoints", up)
            if os.path.isdir(src):
                _link(src, dst)
    if variant:
        from . import stock_compat

        ck = os.path.join(run, "checkpoints", upstream_name(variant))
        needed = (*stock_compat.weight_files(ck), stock_compat.CONFIG_FILE)
        unread = {p.name for pattern in ("*.safetensors", "[!.]*model*.bin") for p in pathlib.Path(ck).glob(pattern)}
        unread -= set(needed)
        unread |= {
            name for name in stock_compat.WEIGHTS_FILES if name != needed[0] and os.path.lexists(os.path.join(ck, name))
        }
        if unread:
            report.warn(
                f"loading {needed[0]} from {variant_weights(variant)} and ignoring {min(unread)}. Keep one model per "
                "folder",
            )
        if not all(os.path.isfile(os.path.join(ck, f)) for f in needed):
            if weights_dir() is None:
                raise refusal(
                    f"{ENV_WEIGHTS} is not set. For the {variant} model, ${ENV_WEIGHTS}/{upstream_name(variant)}/ "
                    f"must contain {WEIGHT_FILES}"
                )
            raise refusal(
                f"weights for {variant} not found: expected {needed} under "
                f"{variant_weights(variant)} (set {ENV_WEIGHTS})"
            )
        if ignored := [key for key in stock_compat.saved_settings(ck)[1] if key not in stock_compat.UNUSED_SETTINGS]:
            report.warn(
                f"sampling ignores {ignored} in {variant_weights(variant)}/generation_config.json. To use these "
                "settings, copy them into config.json"
            )
        for name in needed:
            if name.endswith(".bin"):
                _check_archive(os.path.join(ck, name), shown=os.path.join(variant_weights(variant) or ck, name))
    return run


def _check_archive(path: str, shown: str) -> None:
    if not zipfile.is_zipfile(path):
        return
    try:
        with zipfile.ZipFile(path) as archive:
            for member in archive.infolist():
                if member.compress_type:
                    raise refusal(
                        f"{shown} is compressed, which isn't supported; save it again with "
                        "torch.save(torch.load(FILE), NEW_FILE)"
                    )
                archive.open(member).close()
    except zipfile.BadZipFile as e:
        raise refusal(f"{shown} is damaged ({e}); download or save it again") from None


def import_stock(script: str, run: str):
    """Load a new copy of upstream's `sample` or `likelihood` script from `run`.

    Don't reuse sys.modules, since an earlier import may be another file or lack `stock_compat` patches.
    """
    from . import stock_compat

    if run not in sys.path:
        sys.path.insert(0, run)
    stock_compat.install()
    module = importlib.util.module_from_spec(
        importlib.util.spec_from_file_location(script, os.path.join(run, f"{script}.py"))
    )
    module.__spec__.loader.exec_module(module)
    return module


def _dist_version(name: str) -> Optional[str]:
    try:
        return _md.version(name)
    except _md.PackageNotFoundError:
        return None


def stack_versions() -> dict:
    out = {"python": platform.python_version()}
    for lib in STACK_LIBS:
        out[lib] = _dist_version(lib)
    return out


def stack_pins(p: dict) -> dict:
    return {k: v for k, v in (p.get("pins") or {}).items() if k in ("python",) + STACK_LIBS}


def stock_file_pins(p: dict) -> Dict[str, str]:
    digests = (p.get("stock_files") or {}).get("files") or {}
    return {(k[len("progen2/") :] if k.startswith("progen2/") else k): v for k, v in digests.items()}


def check_pins_module():
    spec = importlib.util.spec_from_file_location("check_pins", os.path.join(tree_home(), "stock", "check_pins.py"))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def weight_pins(p: dict, upstream: str) -> Dict[str, str]:
    """Return the pinned sha256 of each weight file for `upstream`."""
    w = (p.get("weights") or {}).get(upstream) or {}
    return {f: d.get("sha256") for f, d in (w.get("files") or {}).items() if isinstance(d, dict)}


STOCK_FILES_REFUSAL = "the original ProGen2 files are modified or missing ({detail})"
STOCK_FILES_ESCAPE = (
    f"restore {STOCK_SUBDIR} from the archive next to {PINS_RELPATH}, or set {ENV_STOCK_DIR} to an unmodified copy"
)
STACK_NOTE = "the optimizations were tested with other versions ({detail})"


def pins_gate(p: dict) -> Tuple[bool, dict, Optional[str]]:
    """Check upstream files against PINS.json hashes and note library version mismatches.

    Returns `(ok, detail, why)`.
    """
    st = stack_pins(p)
    want_files = stock_file_pins(p)
    if not st or not want_files:
        raise ActivationError(f"{pins_path()} is incomplete: 'pins' or 'stock_files.files' is missing")
    have = stack_versions()
    detail = {"have": have, "want": st, "mismatch": [], "files": {}}
    for k, want in st.items():
        if not want:
            continue
        got = have.get(k)
        if k == "python":
            ok = got is not None and ".".join(got.split(".")[:2]) == ".".join(str(want).split(".")[:2])
        else:
            ok = got == want
        if not ok:
            detail["mismatch"].append(f"{k} is {got}, tested with {want}")
    t0 = time.perf_counter()
    bad, fdet = check_pins_module().check_stock_files(p, stock_dir())
    detail["hash_ms"] = round((time.perf_counter() - t0) * 1000.0, 2)
    got = fdet.get("sha256") or {}
    for rel, want in want_files.items():
        g = got.get(rel)
        detail["files"][rel] = "ok" if g == want else ("missing" if g is None else f"{g[:8]} != {want[:8]}")
    if bad:
        named = [f"{rel}: {v}" for rel, v in detail["files"].items() if v != "ok"] or list(bad)
        return False, detail, STOCK_FILES_REFUSAL.format(detail="; ".join(named))
    return True, detail, None


def _nvidia_smi_cards() -> list:
    try:
        out = subprocess.run(
            ["nvidia-smi", "--query-gpu=name,memory.total,compute_cap", "--format=csv,noheader,nounits"],
            capture_output=True,
            text=True,
            timeout=120,
        )
    except Exception:  # noqa: BLE001
        return []
    rows = []
    for l in out.stdout.splitlines() if out.returncode == 0 else []:
        f = [x.strip() for x in l.split(",")]
        if len(f) >= 3 and f[0]:
            try:
                rows.append((f[0], int(float(f[1])), f[2]))
            except ValueError:  # Some GPUs, such as MIG slices, report a non-numeric memory total.
                rows.append((f[0], None, f[2]))
    return rows


def gpu_info() -> dict:
    """Describe GPU 0 using torch if it is imported and CUDA is available, else nvidia-smi.

    Memory comes from nvidia-smi `memory.total` when available, to match GPU_CLASSES.
    """
    t = sys.modules.get("torch")
    try:
        if t is not None and t.cuda.is_available():
            pr = t.cuda.get_device_properties(0)
            cc = f"{pr.major}.{pr.minor}"
            smi = [m for (n, m, _c) in _nvidia_smi_cards() if n == pr.name and m]
            mem = smi[0] if smi else int(round(pr.total_memory / (1024 * 1024)))
            return {
                "name": pr.name,
                "memory_mib": mem,
                "cc": cc,
                "sm": f"sm{pr.major}{pr.minor}",
                "count": t.cuda.device_count(),
                "source": "torch",
            }
    except Exception:  # noqa: BLE001
        pass
    rows = _nvidia_smi_cards()
    if rows:
        name, mem, cc = rows[0]
        return {
            "name": name,
            "memory_mib": mem,
            "cc": cc,
            "sm": "sm" + cc.replace(".", ""),
            "count": len(rows),
            "source": "nvidia-smi",
        }
    return {"name": None, "memory_mib": None, "cc": None, "sm": None, "count": 0, "source": None}


def card_class(name: Optional[str], memory_mib: Optional[int]) -> str:
    """Return the GPU class matching name and memory, else `other`, or `none` without a GPU."""
    if not name:
        return "none"
    for cls, (sub, mems) in GPU_CLASSES.items():
        if sub in name and memory_mib and any(abs(memory_mib - mem) <= mem * 0.01 for mem in mems):
            return cls
    return "other"


def stack_key(gpu: Optional[dict] = None) -> str:
    """Return `torch<version>-cu<cuda>-sm<cc>`, with `unknown:<reason>` for missing parts."""
    v = _dist_version("torch")
    if v is None:
        base, cuda = "unknown:no_torch", "unknown:no_torch"
    else:
        base, _, local = v.partition("+")
        runtime = _dist_version("nvidia-cuda-runtime-cu12")
        if local.startswith("cu"):
            cuda = local[2:]
        elif not local and runtime:
            cuda = "".join(runtime.split(".")[:2])
        else:
            cuda = "unknown:no_cuda_suffix"
    g = gpu or gpu_info()
    cc = g.get("cc")
    sm = cc.replace(".", "") if cc else "unknown:no_gpu"
    return f"torch{base}-cu{cuda}-sm{sm}"


def status() -> dict:
    rep = _STATE.get("report")
    return dict(rep) if rep else {"active": False, "reason": "no mode has been selected in this process"}


CUDA_ONLY = "the optimizations need an NVIDIA GPU"
DEVICE_CPU_REFUSAL = "--device {device}: " + CUDA_ONLY
NO_CUDA_REFUSAL = "no GPU found: " + CUDA_ONLY
CPU_ESCAPE = "use --mode off --device cpu to run the original code on the CPU"
SETTINGS_NOTE = "these settings differ from the tested defaults: {detail}"


def activate(
    mode: str,
    variant: Optional[str] = None,
    *,
    strict: bool = False,
    dry_run: bool = False,
    route: Optional[str] = None,
    device: Optional[str] = None,
    outside_defaults: Optional[list] = None,
) -> dict:
    """Check whether a mode can run, log the result and return a report.

    With `strict`, raise ActivationError on failure.
    """
    if re.match(r" *0*\d\d?(\D|$)", os.environ.get("CUDA_MPS_ACTIVE_THREAD_PERCENTAGE", "")):
        report.warn(
            "CUDA_MPS_ACTIVE_THREAD_PERCENTAGE is below 100, so on an H100 or H200 results can be wrong with no error. "
            "On those GPUs, request a whole GPU."
        )
    mode = (mode or "").strip().lower()
    prev = _STATE.get("report")
    if prev and not prev.get("refused") and not dry_run:
        if prev.get("mode") != mode:
            why = f"this process already uses mode {prev.get('mode')}; start a new process to change it"
            if strict:
                raise ActivationError(why)
            return dict(prev, refused=why)
        if not variant or prev.get("variant") in (None, modes.check_variant(variant)):
            return prev
    rep: dict = {
        "active": False,
        "mode": mode,
        "variant": None,
        "route": route,
        "dry_run": dry_run,
        "package_version": _dist_version("progen2_opt") or _dist_version("progen2-opt"),
        "stack": stack_versions(),
        "logged": False,
    }
    try:
        v = modes.check_variant(variant)
        rep["variant"] = v
        rep["upstream_name"] = modes.UPSTREAM_NAME[v] if v else None
        if mode not in modes.MODES:
            raise ActivationError(f"unknown mode {mode!r} (expected {'|'.join(modes.MODES)})")
        g = gpu_info()
        if not g["name"] and mode != "off" and _dist_version("torch"):  # Retry GPU detection through torch.
            importlib.import_module("torch")
            g = gpu_info()
        rep["gpu"] = g
        rep["card_class"] = card_class(g.get("name"), g.get("memory_mib"))
        rep["stack_key"] = stack_key(g)
        rep["stack_id"] = STACK_ID
        ok_p, pdet, why_p = pins_gate(pins())
        rep["pins"] = pdet
        if why_p:
            rep["escape"] = STOCK_FILES_ESCAPE  # Do not suggest mode `off`, which also rejects altered upstream files.
        if mode == "off":
            rep["kit_line"] = "stock"
            rep["optimizations"] = {"sample": [], "score": []}
            rep["reason"] = "mode off: running the original code"
            rep["active"] = False
            if dry_run:
                rep["would_refuse"] = why_p
            elif why_p:
                raise ActivationError(why_p)
        else:
            res = modes.resolve(mode, v, package_home())
            rep["resolution"] = res
            rep["kit_line"] = modes.describe_line(res, route)
            rep["optimizations"] = res.optimizations
            rep["kit_dirs"] = res.kit_dirs
            rep["package_home"] = package_home()
            rep["notes"] = list(res.notes)
            missing = [k for k, d in res.kit_dirs.items() if not os.path.isdir(d)]
            would = why_p or (f"parts of the kit are missing: {missing}. Reinstall it" if missing else None)
            if not would and v is None:
                would = f"no model given (use --model {'|'.join(modes.MODEL_NAMES)})"
            if pdet["mismatch"]:
                rep["notes"].append(STACK_NOTE.format(detail="; ".join(pdet["mismatch"])))
            if g.get("name") and rep["card_class"] == "other":
                rep["notes"].append(
                    f"{g.get('name')} ({g.get('memory_mib') or 'unknown'} MiB) is not one of the recognized GPUs "
                    f"({', '.join(GPU_CLASSES)}); exact mode's custom kernels were checked against the original only "
                    "on compute capability 9.0"
                )
            dev = str(device or "cuda:0")
            if not would and dev.split(":")[0] == "cpu":
                would, rep["escape"] = DEVICE_CPU_REFUSAL.format(device=dev), CPU_ESCAPE
            elif not (would or g.get("name") and (dry_run or importlib.import_module("torch").cuda.is_available())):
                would, rep["escape"] = NO_CUDA_REFUSAL, CPU_ESCAPE
            if outside_defaults:
                rep["notes"].append(SETTINGS_NOTE.format(detail=", ".join(outside_defaults)))
            if dry_run:
                rep["would_refuse"] = would
                rep["active"] = False
            elif would:
                raise ActivationError(would)
            else:
                rep["active"] = True
                rep["applied"] = "deferred"
    except ActivationError as e:
        rep["active"] = False
        rep["reason"] = rep["refused"] = str(e)
        report.log_activation(rep)
        rep["logged"] = True
        if not dry_run:
            _STATE["report"] = rep
        if strict:
            raise
        return rep
    report.log_activation(rep)
    rep["logged"] = True
    if not dry_run:
        _STATE["report"] = rep
    return rep
