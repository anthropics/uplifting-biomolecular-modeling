"""Resolve, check and activate an E1 optimization mode, and classify the GPU.

`activate()` checks the kit, the E1 install, the weights and the GPU, then prints one status line.
With `arm=True` it wraps `E1Predictor.__init__` so that the kit is applied at first construction.
"""

from __future__ import annotations

import contextlib
import filecmp
import gc
import importlib
import importlib.metadata as _md
import json
import os
import platform
import re
import shutil
import stat
import subprocess
import sys
import time
from pathlib import Path
from typing import List, Optional

from . import __version__ as PACKAGE_VERSION
from . import ActivationError, modes, registry, report

from ._names import (
    ENV,
    ENV_VARIANT,
    ENV_DET,
    ENV_HOME,
    ENV_TARGET_GPU,
    MUST_BE_ABSENT_PREFIXES,  # noqa: F401
    KIT_MODULE_PREFIXES,
    KIT_DIR_MARKERS,
    DET_VALUES,
)

KIT_RELDIR = os.path.join("e1_engines", "e1", "kits", "eager")
KIT_MODULE = "e1_engines.e1.kits.eager"
OWN_KERNEL = "stock/hub_kernel/triton_layer_norm/__init__.py"
MAC_FILES = ("._", ".DS_Store")
CONFIG_KEYS = set(
    """_name_or_path architectures bos_token_id clip_qkv dtype eos_token_id gated_mlp global_attention_every_n_layers gradient_checkpointing hidden_act
    hidden_size initializer_range intermediate_size max_num_positions_global max_num_positions_within_seq max_num_sequences model_type no_ffn_gradient_checkpointing
    num_attention_heads num_hidden_layers num_key_value_heads output_attentions output_hidden_states pad_token_id return_dict rms_norm_eps rope_theta_global
    rope_theta_within_seq tie_word_embeddings torch_dtype transformers_version use_cache vocab_size""".split()
)
KERNEL_CACHE_ENVS = ("KERNELS_CACHE", "HF_KERNELS_CACHE")

# GPU name -> (class, total MiB as reported by nvidia-smi).
CARDS = {
    "NVIDIA H100 80GB HBM3": ("h100", 81559),
    "NVIDIA H200": ("h200", 143771),
    "NVIDIA A100-SXM4-80GB": ("a100", 81920),
}
# (compute capability, memory.total MiB) -> class, for GPUs not matched by name.
CARD_CAPABILITY = {("9.0", 81559): "h100", ("9.0", 143771): "h200", ("8.0", 81920): "a100", ("8.0", 40960): "a100"}
CARD_MIB_TOLERANCE = 0.02  # Reported memory varies by driver and between torch and nvidia-smi.

_REPORT: Optional[dict] = None
_ARMED = {"done": False, "applied": None, "orig": {}}


def opt_home() -> str:
    return os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def _is_another_kit(folder: str) -> bool:
    """Return whether `folder` belongs to another kit.

    Other kits' configs also export MODEL_OPT, so it may point to one of their folders.
    """
    return os.path.isfile(os.path.join(folder, "opt", "pyproject.toml")) and not os.path.isdir(
        os.path.join(folder, "opt", "e1_opt")
    )


def tree_home() -> str:
    """Return the e1/ directory, from `ENV_HOME` if set and not another kit's."""
    env = os.environ.get(ENV_HOME)
    return os.path.abspath(env if env and not _is_another_kit(env) else os.path.dirname(opt_home()))


def forward_root() -> str:
    return os.path.join(tree_home(), "opt", "forward")


def kit_dir() -> str:
    return os.path.join(forward_root(), KIT_RELDIR)


def kit_entry() -> str:
    return os.path.join(kit_dir(), "__init__.py")


def pins_path() -> str:
    return os.path.join(forward_root(), registry.PINS_RELPATH)


def pins_json_path() -> str:
    return os.path.join(tree_home(), "stock", "PINS.json")


def stock_source_path() -> str:
    return os.path.join(tree_home(), "stock", "src", "E1", "tools", "score.py")


def paths() -> dict:
    return {
        "tree": tree_home(),
        "opt": opt_home(),
        "forward_root": forward_root(),
        "kit_dir": kit_dir(),
        "kit_entry": kit_entry(),
        "pins": pins_path(),
        "pins_json": pins_json_path(),
    }


def load_pins():
    return registry.load_pins(forward_root())


def kit_on_sys_path() -> str:
    root = forward_root()
    if root not in sys.path:
        sys.path.insert(0, root)
    return root


def kernel_cache_roots() -> List[str]:
    roots = []
    for k in KERNEL_CACHE_ENVS:
        v = os.environ.get(k)
        if v:
            roots.append(v)
    hf_home = os.environ.get("HF_HOME") or os.path.join(os.path.expanduser("~"), ".cache", "huggingface")
    roots.append(os.path.join(hf_home, "hub"))
    return roots


def own_kernel() -> Optional[Path]:
    file = Path(tree_home(), OWN_KERNEL)
    usable = (
        os.path.isfile(file)
        and not any(map(os.environ.get, KERNEL_CACHE_ENVS))
        and stack_versions()["kernels"] == load_pins().STACK["kernels"]
    )
    return file.parent if usable else None


def use_own_kernel() -> None:
    """Make E1 use the kit's copy of the RMSNorm kernel if it is usable and not overridden.

    Call before importing `E1.modeling`. Does nothing once a copy is loaded.
    """
    if any(name.startswith("triton_layer_norm_") for name in list(sys.modules)) or not (package := own_kernel()):
        return
    from kernels import utils

    pin, stock = load_pins().KERNEL, utils.install_kernel

    def install_kernel(repo_id, revision, *args, **kwargs):
        if repo_id == pin["repo"] and revision in ("main", pin["rev"]):
            # Comparing with the cached copy is best effort.
            with contextlib.suppress(Exception):
                name, folder = stock(repo_id, revision, local_files_only=True)
                if any(
                    filecmp.cmpfiles(
                        package,
                        folder / name,
                        [file.relative_to(package) for file in package.rglob("[!.]*.py")],
                        shallow=False,
                    )[1:]
                ):
                    report.emit(
                        f"{report.PREFIX} WARNING: Using the kit's RMSNorm kernel, not the different version in "
                        f"{str(folder)!a}. To use that version, run in mode off and set KERNELS_CACHE to its cache.",
                        sys.stderr,
                    )
            return package.name, package.parent
        return stock(repo_id, revision, *args, **kwargs)

    utils.install_kernel = install_kernel


def trusts_login(hf_home: str) -> bool:
    """Return True if the login in that directory is this user's own, or there is none."""
    token = Path(os.path.expandvars(os.path.expanduser(hf_home)), "token")
    if not os.path.lexists(token):
        return True
    # Accept a link to a login, and root's login. When run as root, as in a container, accept the directory owner's too.
    with contextlib.suppress(OSError):
        found, user = token.stat(), os.geteuid()
        if stat.S_ISREG(found.st_mode) and found.st_uid in (0, user, user or token.parent.stat().st_uid):
            if 0 < found.st_size < 4096 and re.fullmatch(rb"hf_[\w.-]+", token.read_bytes().strip()):
                return True
    found = token.lstat()
    return stat.S_ISREG(found.st_mode) and found.st_uid == os.geteuid() and found.st_nlink == 1


def use_own_login() -> None:
    """Ignore the Hugging Face login in HF_HOME if it can't be trusted."""
    if os.environ.get("HF_HOME") and "HF_TOKEN_PATH" not in os.environ and not trusts_login(os.environ["HF_HOME"]):
        os.environ["HF_TOKEN_PATH"] = "/proc/no-token"
        if constants := sys.modules.get("huggingface_hub.constants"):
            constants.HF_TOKEN_PATH = os.environ["HF_TOKEN_PATH"]
        if os.path.lexists(token := os.path.join(os.path.expanduser(os.environ["HF_HOME"]), "token")):
            report.emit(
                f"{report.PREFIX} WARNING: Ignoring the Hugging Face token in {token!a}. To log in, set HF_TOKEN.",
                sys.stderr,
            )


def read_ref(root: str, repo: str) -> Optional[str]:
    ref = os.path.join(root, "models--" + repo.replace("/", "--"), "refs", "main")
    if not (os.path.isfile(ref) and os.access(ref, os.R_OK)):
        return "(unreadable)" if os.path.lexists(ref) else None
    with open(ref, "rb") as file:
        return repr(file.read())[2:-1]


def foreign_settings(config: dict) -> list:
    return [key for key, value in config.items() if key not in CONFIG_KEYS or isinstance(value, dict)]


def check_folder(pins, size: str) -> None:
    folder, config = pins.weights_snapshot(size), {}
    if os.path.lexists(os.path.join(folder, "config.json")):
        with open(os.path.join(folder, "config.json"), encoding="utf-8") as file:
            config = json.load(file)
    if foreign_settings(config):
        raise pins.PinDrift(
            f"{os.path.dirname(os.path.dirname(folder))} has changed since it was downloaded. Move that directory "
            "aside and run 'run.sh install --weights DIR' again"
        )
    paths = sorted(Path(folder).iterdir()) if os.path.isdir(folder) else ()
    if others := [
        path
        for path in paths
        if path.name not in ("config.json", "model.safetensors")
        and path.suffix not in ("", ".md", ".txt", ".bak", ".db")
        and not path.name.startswith(MAC_FILES)
    ]:
        raise pins.PinDrift(
            f"the original checkpoint doesn't include {' or '.join(ascii(str(path)) for path in others)}. "
            "Move any such file elsewhere"
        )


def checked_weights(pins, size: str) -> dict:
    check_folder(pins, size)
    return pins.assert_weights(size)


def kernel_snapshot(pins) -> dict:
    k = pins.KERNEL
    rel = os.path.join("models--" + k["repo"].replace("/", "--"), "snapshots", k["rev"])
    searched = []
    for root in kernel_cache_roots():
        d = os.path.join(root, rel)
        searched.append(d)
        if os.path.isdir(d):
            ln = os.path.join(d, "build", "torch-universal", "triton_layer_norm", "layer_norm.py")
            ok = None
            if os.path.isfile(ln):
                ok = pins.sha256_file(ln) == k["layer_norm_py_sha256"]
            return {
                "present": True,
                "dir": d,
                "root": root,
                "layer_norm_py_sha256_ok": ok,
                "searched": searched,
                "rev": k["rev"],
            }
    return {
        "present": False,
        "dir": None,
        "root": None,
        "layer_norm_py_sha256_ok": None,
        "searched": searched,
        "rev": k["rev"],
    }


def probe_gpu_nvidia_smi() -> Optional[dict]:
    exe = shutil.which("nvidia-smi")
    if not exe:
        return None
    try:
        out = subprocess.run(
            [exe, "--query-gpu=name,memory.total,compute_cap", "--format=csv,noheader,nounits"],
            capture_output=True,
            text=True,
            timeout=120,
        )
    except (OSError, subprocess.SubprocessError):
        return None
    if out.returncode != 0 or not out.stdout.strip():
        return None
    parts = [p.strip() for p in out.stdout.strip().splitlines()[0].split(",")]
    if len(parts) < 3:
        return None
    try:
        mib = int(float(parts[1]))
    except ValueError:
        return None
    cc = parts[2]
    return {"name": parts[0], "mib": mib, "cc": cc, "sm": "sm" + cc.replace(".", ""), "source": "nvidia-smi"}


def probe_gpu_torch(force: bool = False) -> Optional[dict]:
    """Return the first GPU as torch reports it, or None.

    Without `force`, avoid creating a CUDA context.
    """
    torch = sys.modules.get("torch")
    if torch is None:
        return None
    try:
        if not force and not torch.cuda.is_initialized():
            return None
        if not torch.cuda.is_available():
            return None
        p = torch.cuda.get_device_properties(0)
        cc = f"{p.major}.{p.minor}"
        return {
            "name": torch.cuda.get_device_name(0),
            "mib": int(p.total_memory // (1 << 20)),
            "cc": cc,
            "sm": "sm" + cc.replace(".", ""),
            "source": "torch",
        }
    except Exception:  # noqa: BLE001
        return None


def probe_gpu() -> Optional[dict]:
    """Probe the GPU, creating a CUDA context only as a last resort."""
    return probe_gpu_torch() or probe_gpu_nvidia_smi() or probe_gpu_torch(force=True)


def card_gate(gpu: Optional[dict]) -> dict:
    """Classify the GPU and note anything unusual.

    Fail only when no GPU is visible.
    """
    if not gpu:
        return {
            "ok": False,
            "class": None,
            "notes": [],
            "reason": "no GPU found (nvidia-smi is missing or lists no device)",
        }
    name, mib, cc = gpu.get("name"), gpu.get("mib"), str(gpu.get("cc") or "")
    notes = []
    if name in CARDS:
        cls, want = CARDS[name]
    else:
        hit = next(
            (
                (c, m)
                for (c_cc, m), c in CARD_CAPABILITY.items()
                if c_cc == cc and mib is not None and abs(int(mib) - m) <= CARD_MIB_TOLERANCE * m
            ),
            None,
        )
        cls, want = hit if hit is not None else (None, None)
        if hit is None:
            notes.append(
                f"GPU {name!r} (compute capability {cc or '?'}, {mib} MiB) is not one of the tested types "
                f"({'|'.join(sorted(set(CARD_CAPABILITY.values())))}), and gets the optimizations that it supports"
            )
    if want is not None and (mib is None or abs(int(mib) - want) > CARD_MIB_TOLERANCE * want):
        notes.append(
            f"GPU {name!r} reports {mib} MiB, but type {cls} normally has {want} MiB (±{CARD_MIB_TOLERANCE:.0%})"
        )
    target = (os.environ.get(ENV_TARGET_GPU) or "").strip().lower()
    if target and target != (cls or ""):
        notes.append(
            f"using the config for {target} ({ENV_TARGET_GPU}) on a GPU of "
            f"{('type ' + cls) if cls else 'an untested type'}"
        )
    return {"ok": True, "class": cls, "notes": notes, "reason": None}


def stack_versions() -> dict:
    out = {}
    for dist, key in (
        ("torch", "torch"),
        ("triton", "triton"),
        ("transformers", "transformers"),
        ("tokenizers", "tokenizers"),
        ("kernels", "kernels"),
        ("flash-attn", "flash_attn"),
        ("E1", "E1"),
    ):
        try:
            out[key] = _md.version(dist)
        except _md.PackageNotFoundError:
            out[key] = None
    out["python"] = platform.python_version()
    return out


def stack_imports(pins) -> dict:
    """Report whether `flash_attn` and `kernels` can be imported.

    Upstream falls back silently if `flash_attn` fails to import.
    """
    got, notes = {}, []
    try:
        import flash_attn  # noqa: F401
        from flash_attn import flash_attn_func, flash_attn_varlen_func  # noqa: F401

        got["flash_attn_module"] = str(getattr(flash_attn, "__version__", None))
        got["flash_attn_2_cuda_loaded"] = "flash_attn_2_cuda" in sys.modules
        if got["flash_attn_module"] != pins.STACK["flash_attn"]:
            notes.append(f"flash_attn is version {got['flash_attn_module']} (expected {pins.STACK['flash_attn']})")
    except Exception as e:  # noqa: BLE001
        got["flash_attn_module"] = None
        notes.append(f"can't import flash_attn ({type(e).__name__}: {str(e)[:120]}), so E1 uses flex attention")
    try:
        import kernels

        getattr(kernels, "get_kernel")
        got["kernels_module"] = str(getattr(kernels, "__version__", None))
    except Exception as e:  # noqa: BLE001
        got["kernels_module"] = None
        notes.append(
            f"can't import kernels.get_kernel ({type(e).__name__}: {str(e)[:120]}), so E1 can't use the Triton "
            "RMSNorm kernel, and mode exact can't run"
        )
    got["notes"] = notes
    return got


def stack_key(gpu: Optional[dict] = None, versions: Optional[dict] = None) -> str:
    """Return a key such as torch2.8.0-cu128-sm90 for a persistent JIT cache."""
    versions = versions or stack_versions()
    tv = versions.get("torch") or "NA"
    base, _, local = tv.partition("+")
    cu = "NA"
    if local.startswith("cu"):
        cu = local[2:]
    torch = sys.modules.get("torch")
    if torch is not None and getattr(getattr(torch, "version", None), "cuda", None):
        cu = str(torch.version.cuda).replace(".", "")
    sm = (gpu or {}).get("sm") or "smNA"
    return f"torch{base}-cu{cu}-{sm}"


def jit_cache_key() -> str:
    return stack_key(probe_gpu())


def _gate(name: str, fn, checks: dict, refusals: list, refuse_as: Optional[str] = None) -> None:
    """Run one check and record any exception in `refusals`."""
    try:
        checks[name] = {"ok": True, "detail": fn()}
    except Exception as e:  # noqa: BLE001
        checks[name] = {"ok": False, "detail": f"{type(e).__name__}: {e}"}
        refusals.append(f"{refuse_as or name}: {e}")


def gates(variant: Optional[str], *, need_gpu: bool = True, hash_weights: bool = True) -> dict:
    """Run all checks without stopping at the first failure.

    Entries in `refusals` block activation. Entries in `notes` are informational.
    """
    checks, refusals, notes = {}, [], []
    pins = None
    ks = kit_entry()
    if not os.path.isfile(ks):
        checks["kit_tree"] = {
            "ok": False,
            "detail": f"kit files not found at {ks} (set {ENV_HOME} to the e1/ directory)",
        }
        refusals.append(f"kit files are missing: {ks}")
    else:
        checks["kit_tree"] = {"ok": True, "detail": ks}
    try:
        pins = load_pins()
        checks["pins_module"] = {"ok": True, "detail": pins_path()}
    except Exception as e:  # noqa: BLE001
        checks["pins_module"] = {"ok": False, "detail": f"{type(e).__name__}: {e}"}
        refusals.append(f"can't load pins.py: {e}")
    if os.path.isfile(ks):
        lock = modes.lock_check(kit_dir())
        checks["modes_lock"] = {"ok": not lock, "detail": lock}
        if lock:
            refusals.append("kit files are inconsistent: " + "; ".join(lock))
    if pins is not None:
        _gate("stock_commit", pins.assert_stock_commit, checks, refusals, "the supported version of E1 is required")
        sc = checks["stock_commit"].get("detail")
        if isinstance(sc, dict) and not sc.get("commit_recorded", True):
            notes.append(sc.get("why") or "the installed E1's commit is unknown")
        st = pins.stack_report()
        checks["stack"] = {"ok": not st["drift"], "detail": st}
        notes.extend(f"version mismatch: {d}" for d in st["drift"])
        si = stack_imports(pins)
        checks["stack_imports"] = {"ok": not si["notes"], "detail": si}
        notes.extend(si["notes"])
        pj = registry.cross_check(pins, pins_json_path())
        checks["pins_json"] = {"ok": not pj, "detail": pj or pins_json_path()}
        if pj:
            refusals.append("stock/PINS.json doesn't match pins.py: " + "; ".join(pj))
        kern = kernel_snapshot(pins)
        ok = kern["present"] and kern["layer_norm_py_sha256_ok"] is not False
        checks["kernel"] = {"ok": ok, "detail": kern}
        if not ok:
            notes.append(
                "RMSNorm kernel "
                + (
                    f"in {kern['dir']}: layer_norm.py has an unexpected checksum"
                    if kern["present"]
                    else (
                        f"revision {str(kern['rev'])[:12]} not found under {kern['searched']} (E1 downloads it, or "
                        "uses PyTorch's RMSNorm instead)"
                    )
                )
            )
            if own_kernel():
                notes.append("run.sh and E1_OPT=exact use the copy in stock/hub_kernel instead")
        if variant:
            if hash_weights:
                _gate("weights", lambda: checked_weights(pins, variant), checks, refusals, "weights")
            else:
                snap = registry.snapshot_dir(variant, pins)
                present = os.path.isfile(os.path.join(snap, "model.safetensors"))
                checks["weights"] = {
                    "ok": present,
                    "detail": {"snapshot": snap, "present": present, "sha256": "not hashed"},
                }
                if not present:
                    refusals.append(f"weights: {variant}: no model.safetensors at {snap}")
    gpu = probe_gpu() if need_gpu else None
    card = card_gate(gpu) if need_gpu else {"ok": True, "class": None, "notes": [], "reason": None}
    checks["card"] = {"ok": card["ok"] and not card["notes"], "detail": gpu if card["ok"] else card["reason"]}
    if need_gpu and not card["ok"]:
        refusals.append(card["reason"])
    notes.extend(card.get("notes") or [])
    return {
        "checks": checks,
        "refusals": refusals,
        "notes": notes,
        "gpu": gpu,
        "card": card,
        "pins": pins,
        "versions": stack_versions(),
    }


def _effective_variant(variant: Optional[str], pins) -> Optional[str]:
    """Return the variant from the argument or E1_VARIANT, rejecting a conflict."""
    env_v = (os.environ.get(ENV_VARIANT) or "").strip().lower() or None
    v = registry.check_variant(variant, pins) if variant else None
    if v and env_v and env_v != v:
        raise ValueError(f"variant {v} conflicts with {ENV_VARIANT}={env_v}")
    return v or (registry.check_variant(env_v, pins) if env_v else None)


def _mode_vs_env(mode: str) -> Optional[str]:
    env_m = (os.environ.get(ENV) or "").strip().lower() or None
    if env_m and env_m != mode:
        return f"mode {mode} conflicts with {ENV}={env_m}"
    return None


def det_level(environ=None) -> int:
    """Return the E1_OPT_DET level, rejecting any value but 0 or 1."""
    environ = os.environ if environ is None else environ
    v = (environ.get(ENV_DET) or "0").strip()
    if v not in DET_VALUES:
        raise ActivationError(f"{ENV_DET} must be 0 or 1, got {v!r}")
    return int(v)


def status() -> dict:
    return dict(_REPORT) if _REPORT else {"active": False, "reason": "enable() has not run in this process"}


def _instances_exist() -> List[str]:
    """Return names of E1 classes that already have live instances."""
    found = []
    for modname, cls in (("E1.predictor", "E1Predictor"), ("E1.scorer", "E1Scorer")):
        m = sys.modules.get(modname)
        c = getattr(m, cls, None) if m else None
        if c is None:
            continue
        for obj in gc.get_objects():
            if isinstance(obj, c):
                found.append(cls)
                break
    return found


def activate(
    mode: Optional[str],
    variant: Optional[str] = None,
    *,
    strict: bool = False,
    trigger: Optional[str] = None,
    arm: bool = False,
    dry_run: bool = False,
    route: Optional[str] = None,
    hash_weights: bool = True,
    extra: Optional[dict] = None,
    quiet: bool = False,
) -> dict:
    """Check a mode, print its status line, and optionally wrap the E1 constructors."""
    global _REPORT
    if _REPORT is not None and not dry_run and _REPORT.get("own_weights") != (extra or {}).get("own_weights"):
        _REPORT = None  # That report is about other weights.
    adds_a_size = variant and _REPORT and not _REPORT.get("variant") and _REPORT.get("mode") == modes.check_mode(mode)
    if _REPORT is not None and not dry_run and not adds_a_size:
        same = _REPORT.get("mode") == modes.check_mode(mode) and (variant is None or _REPORT.get("variant") == variant)
        if same:
            return dict(_REPORT)
        rep = dict(
            _REPORT,
            active=False,
            reason=f"already activated in this process as mode={_REPORT.get('mode')} variant={_REPORT.get('variant')}. "
            f"Start a new process to change the mode or variant",
        )
        if not quiet:
            report.emit(report.not_active_line(rep["reason"]))
        if strict:
            raise ActivationError(rep["reason"])
        return rep
    t0 = time.perf_counter()
    try:
        det_now, det_error = det_level(), None
    except ActivationError as e:
        det_now, det_error = None, str(e)
    rep = {
        "active": False,
        "mode": None,
        "variant": variant,
        "kit": None,
        "kit_mode": None,
        "gpu": None,
        "stack_key": None,
        "package_version": PACKAGE_VERSION,
        "reason": None,
        "route": route or ("env" if trigger else "api"),
        "trigger": trigger,
        "det": det_now,
        "dry_run": bool(dry_run),
        "would_refuse": None,
        "pins": None,
        "versions": None,
        "paths": paths(),
        "e1_opt_env": os.environ.get(ENV),
        "e1_variant_env": os.environ.get(ENV_VARIANT),
        "python": platform.python_version(),
    }
    if extra:
        rep.update(extra)

    def finish(reason: Optional[str], active: bool = False) -> dict:
        global _REPORT
        rep["active"] = active
        rep["reason"] = reason
        rep["t_s"] = round(time.perf_counter() - t0, 3)
        if dry_run:
            rep["would_refuse"] = reason if reason and reason != report.OFF_REASON else None
            rep["active"] = False
        else:
            _REPORT = dict(rep)
        if not quiet:
            report.emit(report.activation_line(rep))
        if strict and not dry_run and not active and reason != report.OFF_REASON:
            raise ActivationError(reason)
        return dict(rep)

    if det_error:
        return finish(det_error)
    try:
        m = modes.check_mode(mode)
    except ValueError as e:
        return finish(str(e))
    rep["mode"] = m
    entry = modes.MODE_TABLE[m]
    rep["kit_mode"] = entry.kit_mode
    try:
        rep["kit"] = modes.kit_version(kit_dir())
    except OSError:
        rep["kit"] = None
    dis = _mode_vs_env(m)
    if dis:
        return finish(dis)
    try:
        pins = load_pins()
    except Exception as e:  # noqa: BLE001
        return finish(f"kit files are missing: {e}")
    try:
        v = _effective_variant(variant, pins)
    except ValueError as e:
        return finish(str(e))
    if v is None and not arm:
        return finish(f"no variant given. Pass one ({'|'.join(registry.variants(pins))}) or set {ENV_VARIANT}")
    rep["variant"] = v
    rep["checkpoint"] = v and registry.checkpoint(v, pins)
    # A program may load weights of its own, so it needs neither a size nor the original weights.
    own = rep.get("own_weights") or arm and not (v and os.path.lexists(registry.snapshot_dir(v, pins)))
    g = gates(None if own else v, need_gpu=True, hash_weights=hash_weights)
    if arm and own and not quiet:
        report.emit(f"{report.PREFIX} NOTE: No installed size was named, so no weights were checked.", sys.stderr)
    for size in pins.WEIGHTS if arm and own else ():
        _gate("folder", lambda: check_folder(pins, size), g["checks"], g["refusals"], "weights")
    rep["pins"] = {k: c for k, c in g["checks"].items()}
    rep["versions"] = g["versions"]
    rep["gpu"] = g["gpu"]
    rep["card"] = g["card"]["class"] or ("untested" if g["gpu"] else None)
    rep["mib"] = (g["gpu"] or {}).get("mib")
    rep["sm"] = (g["gpu"] or {}).get("sm")
    rep["stack_key"] = stack_key(g["gpu"], g["versions"])
    rep["pins_ok"] = not g["refusals"] and not [n for n in g["notes"] if n not in (g["card"].get("notes") or [])]
    rep["pins_summary"] = "ok" if rep["pins_ok"] else ("drift" if not g["refusals"] else "refused")
    rep["notes"] = list(g["notes"])
    rep["pins"] = {"checks": g["checks"], "refusals": g["refusals"], "notes": g["notes"]}
    if arm and "E1.tools.score" in sys.orig_argv:
        from .cli import warn_of_repeated_headers

        warn_of_repeated_headers(sys.argv)
    if int((g["versions"]["transformers"] or "0").split(".")[0]) >= 5:
        report.warn_twice(
            f"E1 doesn't load properly under transformers {g['versions']['transformers']}, so results can be wrong in "
            f"every mode. Install transformers=={pins.STACK['transformers']}."
        )
    if re.match(r" *0*\d\d?(\D|$)", os.environ.get("CUDA_MPS_ACTIVE_THREAD_PERCENTAGE", "")):
        report.emit(
            f"{report.PREFIX} WARNING: CUDA_MPS_ACTIVE_THREAD_PERCENTAGE is below 100, so on an H100 or H200 results "
            "can be wrong with no error. On those GPUs, request a whole GPU.",
            sys.stderr,
        )
    wrec = (g["checks"].get("weights") or {}).get("detail")
    if not quiet and isinstance(wrec, dict) and wrec.get("word"):
        report.emit(report.weights_line(wrec, pins), sys.stderr)
        report.emit(
            f"{report.PREFIX} NOTE: That check covers only the cached model.safetensors and "
            f"config.json{', not what your program loads' if arm else ''}.",
            sys.stderr,
        )
    for pin in pins.WEIGHTS.values() if arm else ():
        if read_ref(kernel_cache_roots()[-1], pin["repo"]) not in (None, pin["rev"]):
            report.emit(
                f"{report.PREFIX} WARNING: In this cache, the name {pin['repo']} doesn't mean the checked weights.",
                sys.stderr,
            )
    if arm and g["refusals"] == [g["card"]["reason"]]:
        g["refusals"].clear()
        report.emit(
            f"{report.PREFIX} WARNING: No GPU was found, so the original E1 runs on the CPU, which is slow "
            "and needs USE_FLASH_ATTN=0.",
            sys.stderr,
        )
    if g["refusals"]:
        return finish("; ".join(g["refusals"]))
    if m == "off":
        return finish(report.OFF_REASON, active=False)
    if arm and not dry_run:
        if _ARMED["done"]:
            pass
        else:
            try:
                kit_on_sys_path()
                kit = importlib.import_module(KIT_MODULE)
            except Exception as e:  # noqa: BLE001
                return finish(f"can't import the kit from {forward_root()}: {type(e).__name__}: {e}")
            try:
                applied = bool(getattr(kit, "_state", {}).get("applied"))
            except Exception:  # noqa: BLE001
                applied = False
            if applied:
                return finish("the optimizations were already applied in this process")
            live = _instances_exist()
            if live:
                return finish(f"enable the kit before creating a predictor or scorer (found {','.join(live)})")
            try:
                _arm(rep, v)
            except Exception as e:  # noqa: BLE001
                return finish(f"can't set up the optimizations: {type(e).__name__}: {e}")
    return finish(None, active=True)


def _refuse_det_env(missing: list) -> None:
    reason = (
        "deterministic runs need other environment settings: "
        + ", ".join(f"{k}={v!r} (expected {w!r})" for k, v, w in missing)
        + ". Export them before starting Python (or export E1_OPT and E1_OPT_DET=1, which sets them), "
        "or run with E1_OPT_DET=0"
    )
    report.emit(report.not_active_line(reason))
    if _REPORT is not None:
        _REPORT["active"] = False
        _REPORT["reason"] = reason
    raise ActivationError(reason)


def apply_kit_once(model, variant: str, rep: Optional[dict] = None, det: Optional[bool] = None) -> Optional[dict]:
    """Apply the kit to `model` once per process.

    Returns the kit's record, or None if already applied or if the kit declines `model`.
    """
    width = getattr(getattr(model, "config", None), "hidden_size", None)
    named = variant  # The program may have loaded another size than it named.
    variant = next(
        (size for size, pin in load_pins().WEIGHTS.items() if pin["hidden_size"] == width), variant or "600m"
    )
    if _ARMED.setdefault("size", variant) != variant:
        sys.modules[KIT_MODULE].pin_another_size(_ARMED["size"], variant)
    if _ARMED["applied"] is not None:
        return None
    kit_on_sys_path()
    kit = importlib.import_module(KIT_MODULE)
    use_det = bool(det_level() if det is None else det)
    _ARMED["given"] = True
    if use_det and not _ARMED.get("seeded"):
        from . import det as _det

        _pins = load_pins()
        # Deterministic mode needs its environment variables set before NumPy or torch is imported.
        missing = _det.env_missing(_pins, 1)
        if missing:
            _refuse_det_env(missing)
        _det.apply_torch(_pins)  # Apply PyTorch's deterministic settings before the kit and before any forward pass.
    declined = hasattr(kit, "declines") and kit.declines(model, variant, use_det)
    rec = None if declined else kit.apply(model, size=variant, det=use_det)
    if named != variant:  # The program may still call another size directly.
        for size in load_pins().WEIGHTS:
            kit.pin_another_size(variant, size)
    if declined:
        _ARMED["declined"] = True
        _ARMED["seeded"] = use_det or _ARMED.get("seeded")
        return None
    _ARMED["applied"] = rec
    applied = {
        "kit": (rec or {}).get("kit"),
        "mode": (rec or {}).get("mode"),
        "size": (rec or {}).get("size"),
        "levers_on": (rec or {}).get("n_on"),
        "lines": (rec or {}).get("lines"),
    }
    if rep is not None:
        rep["applied"] = applied
    if _REPORT is not None:
        _REPORT["applied"] = applied
    return rec


def _wrap_init(cls, variant: str, rep: dict, name: str) -> None:
    orig = cls.__init__
    if getattr(orig, "_e1_opt_wrapped", False):
        return

    def __init__(self, model, *args, **kwargs):
        try:
            apply_kit_once(model, variant, rep, det=rep.get("det") if rep.get("child") else None)
        except ActivationError:
            sys.exit(3)
        except Exception as e:  # noqa: BLE001  # Exit rather than fall back to upstream or run a partially applied kit.
            report.emit(
                report.not_active_line(
                    f"couldn't apply the optimizations while creating {name}: {type(e).__name__}: {e}"
                )
            )
            sys.exit(3)
        orig(self, model, *args, **kwargs)

    __init__._e1_opt_wrapped = True
    __init__.__wrapped__ = orig
    _ARMED["orig"][name] = (cls, orig)
    cls.__init__ = __init__


def arm(mode: str, variant: str, det: Optional[bool] = None) -> dict:
    """Patch E1 without running the checks or printing the status line.

    Meant for the CLI child process, whose parent has already run the checks.
    """
    kit_on_sys_path()
    rep = {
        "mode": modes.check_mode(mode),
        "variant": variant,
        "kit_mode": modes.entry(mode).kit_mode,
        "det": det,
        "child": True,
    }
    if not _ARMED["done"]:
        _arm(rep, variant)
    return rep


def _warn_of_an_early_call() -> None:
    """Warn if E1 is called before the kit receives a model."""
    base, first = getattr(sys.modules.get("E1.modeling"), "E1PreTrainedModel", None), iter([True])

    def first_call(self, *args, **kwargs):
        if next(first, False):  # Only the first call gets True, even when several threads call at once.
            if vars(base).get("__call__") is first_call:
                del base.__call__
            if not _ARMED.get("given"):
                report.emit(
                    f"{report.PREFIX} WARNING: SPEED-UP OFF: all optimizations: the model was called before they were "
                    "applied. Create an E1Predictor or E1Scorer with the model, or call e1_opt.apply(model).",
                    sys.stderr,
                )
        return super(base, self).__call__(*args, **kwargs)

    if base and "__call__" not in vars(base):
        base.__call__ = first_call


def _arm(rep: dict, variant: str) -> None:
    """Wrap the E1 constructors so that the first construction applies the kit."""
    use_own_login()
    use_own_kernel()
    P = importlib.import_module("E1.predictor")
    from . import accel, det

    det.warm_cpu_cosine()
    accel.install(rep["mode"], rep["mode"], load_pins())  # `accel` runs its check after the kit is applied.
    _wrap_init(P.E1Predictor, variant, rep, "E1Predictor")
    S = sys.modules.get("E1.scorer")
    if S is not None and hasattr(S, "E1Scorer"):
        _wrap_init(S.E1Scorer, variant, rep, "E1Scorer")
    _warn_of_an_early_call()
    _ARMED["done"] = True
    rep["armed"] = sorted(_ARMED["orig"])


def _reset_for_tests() -> None:
    global _REPORT
    for name, (cls, orig) in list(_ARMED["orig"].items()):
        cls.__init__ = orig
    _ARMED.clear()
    _ARMED.update({"done": False, "applied": None, "orig": {}})
    _REPORT = None
    from . import accel

    accel._reset_for_tests()
