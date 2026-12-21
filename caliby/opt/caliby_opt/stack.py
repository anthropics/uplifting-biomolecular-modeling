"""Paths, version pins, environment and installed-file state shared by caliby_opt's modules.

Import opt_core only inside functions, so that its version check runs first.
"""

from __future__ import annotations

import hashlib
import importlib.metadata as _md
import importlib.util
import json
import os
import platform
import shutil
import sys
from typing import Dict, List, Optional, Tuple

from ._core_gate import gate as _gate

TAG = "caliby-opt"
ENV_MODE, ENV_VARIANT = "CALIBY_OPT", "CALIBY_VARIANT"
ENV_TREE = "MODEL_OPT"
ENV_STATE = "MODEL_OPT_STATE"
ENV_TARGET_GPU = "MODEL_OPT_TARGET_GPU"
PACKAGE_ENV = (ENV_MODE, ENV_VARIANT)
KIT_SWITCH_PREFIXES = ("CALIBY_FAST_", "CALIBY_X_")
STOCK_ABSENT_PREFIXES = KIT_SWITCH_PREFIXES + ("CALIBY_OPT", "CALIBY_VARIANT")
DATA_ENV = ("MODEL_PARAMS_DIR", "HF_HUB_OFFLINE", "PDB_MIRROR_PATH", "CCD_MIRROR_PATH")
KIT_FAST_INFERENCE, KIT_ADDON = "fast_inference", "model_overlay"
KIT_CLASS_DIRS = ("forward", "datapath")
PINS_RELPATH = os.path.join("stock", "PINS.json")
PYPROJECT_RELPATH = os.path.join("opt", "pyproject.toml")
CHECK_PINS_RELPATH = os.path.join("stock", "check_pins.py")
UPSTREAM_DISTS = ("caliby", "atomworks-caliby", "protpardelle")
# Modules whose files the kits replace. Once one is imported, replacing its file no longer affects this process.
LEVER_MODULES = (
    "caliby.api",
    "caliby.model.seq_denoiser.denoisers.seq_design.potts",
    "caliby.model.seq_denoiser.denoisers.atom_mpnn_denoiser",
    "caliby.eval.eval_utils.seq_des_utils",
    "caliby.eval.eval_utils.inference_dataloader",
    "chroma.layers.complexity",
    "protpardelle.core.models",
    "protpardelle.data.pdb_io",
)
TOUCHED = {
    "potts.py": ("caliby", "model/seq_denoiser/denoisers/seq_design/potts.py"),
    "atom_mpnn_denoiser.py": ("caliby", "model/seq_denoiser/denoisers/atom_mpnn_denoiser.py"),
    "api.py": ("caliby", "api.py"),
    "seq_des_utils.py": ("caliby", "eval/eval_utils/seq_des_utils.py"),
    "inference_dataloader.py": ("caliby", "eval/eval_utils/inference_dataloader.py"),
    "complexity.py": ("chroma", "layers/complexity.py"),
    "clean_pdbs.py": ("caliby", "data/preprocessing/atomworks/clean_pdbs.py"),
    "protpardelle_core_models.py": ("protpardelle", "core/models.py"),
    "protpardelle_data_pdb_io.py": ("protpardelle", "data/pdb_io.py"),
}
PP_FILES = ("protpardelle_core_models.py", "protpardelle_data_pdb_io.py")
# Never replaced by a kit, so its hash should match upstream's.
NEVER_REPLACED = ("clean_pdbs.py",)
STOCK_SRC = {
    "clean_pdbs.py": os.path.join(
        "stock", "src", "caliby", "caliby", "data", "preprocessing", "atomworks", "clean_pdbs.py"
    )
}
CORE_FILES = tuple(n for n in TOUCHED if n not in PP_FILES and n not in NEVER_REPLACED)


def opt_home() -> str:
    return os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def tree_home() -> str:
    """Return the model's directory: $MODEL_OPT, else the parent of opt_home()."""
    h = os.environ.get(ENV_TREE)
    if (
        h
        and os.path.isfile(os.path.join(h, "run.sh"))
        and not any(
            os.path.exists(os.path.join(h, "opt", part))
            for part in ("caliby_opt", "forward/model_overlay/fast/potts.py")
        )
    ):
        h = None  # Ignore $MODEL_OPT if it names another model's directory.
    return os.path.abspath(h) if h else os.path.dirname(opt_home())


def kit_dir(name: str) -> str:
    for cls in KIT_CLASS_DIRS:
        d = os.path.join(tree_home(), "opt", cls, name)
        if os.path.isdir(d):
            return d
    raise FileNotFoundError(
        f"{name} not found in {os.path.join(tree_home(), 'opt')}. Unset {ENV_TREE}, or set it to the caliby/ "
        "directory that contains run.sh."
    )


def state_dir() -> str:
    """Return the out-of-tree state directory, creating it if needed."""
    d = os.environ.get(ENV_STATE) or os.path.join(os.path.expanduser("~"), ".cache", "caliby_opt")
    os.makedirs(d, exist_ok=True)
    return d


def pins_path() -> str:
    return os.path.join(tree_home(), PINS_RELPATH)


def pyproject_path() -> str:
    return os.path.join(tree_home(), PYPROJECT_RELPATH)


def core_gate() -> dict:
    """Check the installed opt_core against the pinned minimum version."""
    return _gate(__file__, tag=TAG)


def pins() -> dict:
    with open(pins_path(), "r", encoding="utf-8") as fh:
        return json.load(fh)


def package_root(name: str) -> Optional[str]:
    """Return an installed package's directory without importing it."""
    try:
        spec = importlib.util.find_spec(name)
    except (ImportError, ValueError):
        return None
    if spec is None or not spec.submodule_search_locations:
        return None
    return list(spec.submodule_search_locations)[0]


def sha256_file(path: Optional[str]) -> Optional[str]:
    if not path or not os.path.isfile(path):
        return None
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def expected_digests() -> Dict[str, Dict[str, Optional[str]]]:
    """Return expected upstream and replacement hashes for each file in `TOUCHED`."""
    kx = kit_dir(KIT_ADDON)
    out: Dict[str, Dict[str, Optional[str]]] = {}
    for name in TOUCHED:
        if name in STOCK_SRC:
            up, addon = sha256_file(os.path.join(tree_home(), STOCK_SRC[name])), None
        else:
            up, addon = sha256_file(os.path.join(kx, "stock", name)), sha256_file(os.path.join(kx, "fast", name))
        out[name] = {"upstream": up, "addon": addon}
    return out


def installed_files() -> Dict[str, dict]:
    """Return {name: {path, sha256, state}} for each file in `TOUCHED`."""
    exp = expected_digests()
    roots = {p: package_root(p) for p in ("caliby", "chroma", "protpardelle")}
    out = {}
    for name, (pkg, rel) in TOUCHED.items():
        root = roots.get(pkg)
        path = os.path.join(root, rel) if root else None
        sha = sha256_file(path)
        if root is None:
            state = "package-absent"
        elif sha is None:
            state = "absent"
        elif sha == exp[name]["addon"]:
            state = "addon"
        elif sha == exp[name]["upstream"]:
            state = "upstream"
        else:
            state = "unknown"
        out[name] = {"path": path, "sha256": sha, "state": state}
    return out


def tree_state(files: Optional[Dict[str, dict]] = None) -> str:
    """Return one label that summarizes the states from installed_files()."""
    f = files if files is not None else installed_files()
    if f["api.py"]["state"] == "package-absent":
        return "absent"
    core = {n: f[n]["state"] for n in CORE_FILES}
    pp = {n: f[n]["state"] for n in PP_FILES}
    fixed = {n: f[n]["state"] for n in NEVER_REPLACED}
    if any(s != "upstream" for s in fixed.values()):
        return "unknown" if any(s == "unknown" for s in fixed.values()) else "mixed"
    if all(s == "upstream" for s in core.values()) and all(s in ("upstream", "package-absent") for s in pp.values()):
        return "stock"
    if all(s == "addon" for s in core.values()) and all(
        s in ("addon", "upstream", "package-absent") for s in pp.values()
    ):
        return "exact"
    if any(s == "unknown" for s in list(core.values()) + list(pp.values())):
        return "unknown"
    return "mixed"


DIGEST_TREES = ("caliby", "chroma", "protpardelle")


def tree_digest() -> Tuple[str, dict]:
    """Hash the installed caliby, chroma and protpardelle trees for comparison with PINS.json."""
    per = {}
    hall = hashlib.sha256()
    for name in sorted(DIGEST_TREES):
        root = package_root(name)
        h = hashlib.sha256()
        n = 0
        if root and os.path.isdir(root):
            for dp, dns, fns in os.walk(root):
                dns[:] = sorted(d for d in dns if d != "__pycache__")
                for fn in sorted(fns):
                    if fn.endswith((".pyc", ".pyo")):
                        continue
                    fp = os.path.join(dp, fn)
                    with open(fp, "rb") as fh:
                        fh_hex = hashlib.sha256(fh.read()).hexdigest()
                    h.update(f"{os.path.relpath(fp, root)}\0{fh_hex}\n".encode())
                    n += 1
        per[name] = {"root": root, "n_files": n, "sha256": h.hexdigest()}
        hall.update(f"{name}\0{per[name]['sha256']}\n".encode())
    return hall.hexdigest(), per


def lever_modules_loaded() -> List[str]:
    return [m for m in LEVER_MODULES if m in sys.modules]


def upstream_versions() -> dict:
    out = {}
    for name in UPSTREAM_DISTS:
        try:
            dist = _md.distribution(name)
            raw = dist.read_text("direct_url.json")
            info = json.loads(raw) if raw else {}
            out[name] = {"version": dist.version, "commit": (info.get("vcs_info") or {}).get("commit_id")}
        except _md.PackageNotFoundError:
            out[name] = None
    return out


def check_pins_detail() -> Tuple[List[str], dict]:
    path = os.path.join(tree_home(), CHECK_PINS_RELPATH)
    spec = importlib.util.spec_from_file_location("caliby_check_pins", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod.check(pins()["upstream"])


def kit_switches_in(env: Optional[dict] = None) -> Dict[str, str]:
    env = os.environ if env is None else env
    return {k: v for k, v in env.items() if k.startswith(KIT_SWITCH_PREFIXES)}


def dist_version(name: str) -> Optional[str]:
    try:
        from importlib import metadata

        return metadata.version(name)
    except Exception:  # noqa: BLE001
        return None


def strip_env(env: Optional[dict] = None, prefixes=STOCK_ABSENT_PREFIXES) -> Tuple[dict, List[str]]:
    env = dict(os.environ if env is None else env)
    removed = sorted(k for k in env if k.startswith(prefixes))
    for k in removed:
        env.pop(k)
    return env, removed


def stock_env_proof(env: Optional[dict] = None) -> dict:
    env = os.environ if env is None else env
    present = sorted(k for k in env if k.startswith(STOCK_ABSENT_PREFIXES))
    return {
        "must_be_absent_prefixes": list(STOCK_ABSENT_PREFIXES),
        "present": present,
        "clean": not present,
        "data_env": {k: env.get(k) for k in DATA_ENV if k in env},
    }


def gpu_info() -> dict:
    """Describe the first visible GPU.

    Imports torch.
    """
    try:
        import torch
    except Exception as e:  # noqa: BLE001
        return {
            "available": False,
            "name": None,
            "sm": None,
            "reason": f"torch import failed: {e}",
            "torch": None,
            "cuda": None,
        }
    # Avoid initializing CUDA when called from user code, which may still fork workers or set CUDA_VISIBLE_DEVICES.
    if f"{__package__}.cli" not in sys.modules and torch.cuda.device_count():
        from opt_core.gates import nvidia_smi_probe

        first = os.environ.get("CUDA_VISIBLE_DEVICES", "").split(",")[0]
        gpu = nvidia_smi_probe(index=int(first) if first.isdigit() else 0)
        if gpu["cc"] and gpu["memory_mib"]:
            return {
                "available": True,
                "name": gpu["name"],
                "sm": gpu["cc"],
                "memory_gb": round(gpu["memory_mib"] / 1024, 1),
                "torch": torch.__version__,
                "cuda": torch.version.cuda,
                "reason": None,
            }
    if not torch.cuda.is_available():
        return {
            "available": False,
            "name": None,
            "sm": None,
            "reason": "no CUDA device",
            "torch": torch.__version__,
            "cuda": torch.version.cuda,
        }
    cc = torch.cuda.get_device_capability(0)
    props = torch.cuda.get_device_properties(0)
    return {
        "available": True,
        "name": torch.cuda.get_device_name(0),
        "sm": f"{cc[0]}.{cc[1]}",
        "memory_gb": round(props.total_memory / 2**30, 1),
        "torch": torch.__version__,
        "cuda": torch.version.cuda,
        "reason": None,
    }


def stack_key(gpu: Optional[dict] = None) -> str:
    """Return the JIT cache key.

    Callers must not use an `unknown:<reason>` result as a cache key.
    """
    g = gpu or gpu_info()
    torch_v = g.get("torch")
    if not torch_v:
        reason = str(g.get("reason") or "no-torch")
        tag = "".join(c if (c.isalnum() or c in "_.-") else "_" for c in reason)[:40].strip("_") or "no-torch"
        return f"unknown:{tag}"
    from opt_core import jit_cache

    return jit_cache.key(version=torch_v, cuda=(g.get("cuda") or "cpu"), cc=(g.get("sm") or "none"))


def compiler() -> Optional[str]:
    return shutil.which("cc") or shutil.which("gcc") or shutil.which("clang")


def weights_gate(
    variant: str, p: Optional[dict] = None, env: Optional[dict] = None, ckpt: Optional[str] = None
) -> Tuple[Optional[str], dict]:
    """Check that the pinned weight files for `variant` and `ckpt` exist.

    Returns (error message or None, detail).
    """
    p = p or pins()
    env = os.environ if env is None else env
    ckpt = ckpt or p["weights"]["weight_set"]
    root = env.get("MODEL_PARAMS_DIR")
    detail = {"MODEL_PARAMS_DIR": root, "ckpt": ckpt, "files": {}}
    if not root:
        return (
            (
                'MODEL_PARAMS_DIR is not set. Set it to your weights directory, which contains '
                'caliby/ and protpardelle-1c/.'
            ),
            detail,
        )
    missing = []
    for rel, info in p["weights"]["files"].items():
        if variant not in info.get("used_by", []):
            continue
        if info.get("ckpt") is not None and info["ckpt"] != ckpt:
            continue
        path = os.path.join(root, rel)
        ok = os.path.isfile(path)
        detail["files"][rel] = {"path": path, "present": ok, "size_bytes": os.path.getsize(path) if ok else None}
        if not ok:
            missing.append(path)
    if missing:
        return "weights missing: " + ", ".join(missing), detail
    return None, detail


def python_version() -> str:
    return platform.python_version()
