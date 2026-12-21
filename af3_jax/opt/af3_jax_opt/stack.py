"""Paths, GPU and install checks, and activation reports for the AlphaFold 3 JAX kit.

The model runs in a separate Python interpreter.
"""

from __future__ import annotations

import glob
import json
import os
import pathlib
import shutil
import stat
import subprocess
import sys
import tempfile
from typing import Dict, List, Optional, Sequence

try:
    from opt_core import gates as _gates
except ImportError as _e:
    raise ImportError(
        f"can't import opt_core ({_e}). Install it with: pip install -e common/opt_core",
        name=getattr(_e, "name", None) or "opt_core",
    ) from _e

ENV_PREFIX = "AF3_JAX_"
ENV_MODE, ENV_VARIANT = "AF3_JAX_OPT", "AF3_JAX_VARIANT"
ENV_HOME, ENV_TREE = "AF3_JAX_OPT_HOME", "MODEL_OPT"
ENV_REPO, ENV_PY, ENV_PARAMS_ROOT, ENV_CACHE_ROOT = (
    "AF3_JAX_REPO",
    "AF3_JAX_PY",
    "AF3_JAX_PARAMS_ROOT",
    "AF3_JAX_CACHE_ROOT",
)
ENV_N_GPU = f"{ENV_PREFIX}N_GPU"
LEVER_SWITCH_ENV = (
    f"{ENV_PREFIX}DATTN",
    f"{ENV_PREFIX}TTR",
    f"{ENV_PREFIX}TRIATT_XLA",
    f"{ENV_PREFIX}SAMPLER_BF16",
    f"{ENV_PREFIX}ATOM_ATTN",
    f"{ENV_PREFIX}TRIMUL_CD",
    f"{ENV_PREFIX}LNP",
    f"{ENV_PREFIX}HOIST_LOGITS",
    f"{ENV_PREFIX}COND_SHARE",
    f"{ENV_PREFIX}ATOM_COND_HOIST",
)
# AF3_JAX_* variables the kit reads. Any other is rejected.
# Keep this set in sync with the one in _autoload.py.
DECLARED_ENV = (
    ENV_MODE, ENV_VARIANT, ENV_HOME, ENV_REPO, ENV_PY, ENV_PARAMS_ROOT, ENV_CACHE_ROOT, ENV_N_GPU,
) + LEVER_SWITCH_ENV


def undeclared_env(environ=None) -> List[str]:
    environ = os.environ if environ is None else environ
    return sorted(k for k in environ if k.startswith(ENV_PREFIX) and k not in DECLARED_ENV)


ENV_JIT_ROOT = "MODEL_OPT_JIT_ROOT"
# Per-user default cache root, checked before use.
DEFAULT_CACHE_ROOT = os.path.abspath(
    os.path.join(os.environ.get("TMPDIR") or "/tmp", f"model_opt_jit-uid{os.geteuid()}")
)
PRIVATE_CACHE_PREFIX = "af3_jax_opt_cache-"
KITS = {
    "fast_inference": (os.path.join("forward", "fast_inference"), os.path.join("patches", "patched_files", "run_alphafold.py")),
    "pallas": (os.path.join("forward", "pallas_addon"), os.path.join("patches", "af3_pallas_levers.py")),
    "fpf": (os.path.join("forward", "flashpairformer"), os.path.join("af3_flashpairformer", "__init__.py")),
}
STOCK_SCRIPT, FAST_SCRIPT = "run_alphafold.py", "run_alphafold_fast.py"
PINS_RELPATH = os.path.join("stock", "PINS.json")
MIN_MEMORY_GB, MIN_COMPUTE_CAP = 24.0, 8.0  # Devices below these get a warning.
SRC_PREFIX = "src/alphafold3/"

_REPORT: Optional[dict] = None
_LAUNCHED: List[dict] = []
_CACHE: Dict[str, object] = {}


class ActivationError(RuntimeError):
    """Raised if the mode, variant, GPU count or `region` changes after this process launched the model."""


def opt_home() -> str:
    h = os.environ.get(ENV_HOME)
    return os.path.abspath(h) if h else os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def core_dir() -> str:
    import opt_core

    return os.path.dirname(os.path.dirname(os.path.abspath(opt_core.__file__)))


def tree_home() -> str:
    h = os.environ.get(ENV_TREE)
    another_kits = os.path.isfile(f"{h}/run.sh") and not os.path.isdir(f"{h}/opt/af3_jax_opt")
    return os.path.abspath(h) if h and not another_kits else os.path.dirname(opt_home())


def kit_home(name: str = "fast_inference") -> str:
    if name not in KITS:
        raise KeyError(f"unknown kit {name!r}; kits: {' | '.join(KITS)}")
    rel, marker = KITS[name]
    d = os.path.join(opt_home(), rel)
    if not os.path.isfile(os.path.join(d, marker)):
        raise FileNotFoundError(
            f"kit {name!r} not found: {marker} is missing from {d}. Run 'pip install -e af3_jax/opt', or set {ENV_HOME}"
        )
    return d


def pins_path() -> str:
    return os.path.join(tree_home(), PINS_RELPATH)


def pins() -> dict:
    if "pins" not in _CACHE:
        with open(pins_path(), encoding="utf-8") as f:
            _CACHE["pins"] = json.load(f)
    return _CACHE["pins"]  # type: ignore[return-value]


def _folder(path: str) -> str:
    """Return the absolute path, with links resolved only if dropping a ".." would name another folder."""
    short, real = os.path.abspath(path), os.path.realpath(path)
    return short if os.path.realpath(short) == real else real


def repo_dir() -> str:
    """Return the path to the AlphaFold 3 checkout."""
    return _folder(os.environ.get(ENV_REPO) or pins()["image"]["repo_dir"])


def venv_python() -> str:
    return os.environ.get(ENV_PY) or pins()["image"]["python"]


def config_exports() -> str:
    """Return shell exports that default to the pinned image settings."""
    im = pins()["image"]
    kv = [(ENV_REPO, im["repo_dir"]), (ENV_PY, im["python"])] + list(im.get("env", {}).items())
    return "\n".join(f'export {k}="${{{k}:-{v}}}"' for k, v in kv)


def params_root() -> Optional[str]:
    r = os.environ.get(ENV_PARAMS_ROOT)
    return absolute(r) if r else None


def default_root_refusal(path: str) -> Optional[str]:
    """Return why the default cache root is unusable, or None.

    The root is created if missing. It must be a real directory owned by this user, not group- or
    world-writable.
    """
    uid = os.geteuid()
    try:
        os.makedirs(os.path.dirname(path), exist_ok=True)
        os.mkdir(path, 0o700)
    except FileExistsError:
        pass
    except OSError as e:
        return (
            f"{path} can't be created ({e.strerror or type(e).__name__}). Set {ENV_CACHE_ROOT} to a "
            "writable directory that you own"
        )
    try:
        st = os.lstat(path)
    except OSError as e:
        return (
            f"{path} can't be read ({e.strerror or type(e).__name__}). Set {ENV_CACHE_ROOT} to a "
            "writable directory that you own"
        )
    if stat.S_ISLNK(st.st_mode) or not stat.S_ISDIR(st.st_mode):
        return (
            f"{path} is a symbolic link or not a directory. Remove it, or set "
            f"{ENV_CACHE_ROOT} to a new private directory"
        )
    if st.st_uid != uid:
        return (
            f"{path} belongs to uid {st.st_uid}, not to you (uid {uid}). Remove it, or set {ENV_CACHE_ROOT} "
            "to a new private directory"
        )
    if st.st_mode & 0o022:
        return (
            f"{path} is writable by other users (mode {st.st_mode & 0o7777:04o}). Run 'chmod go-w {path}', or set "
            f"{ENV_CACHE_ROOT} to a new private directory"
        )
    return None


def cache_root() -> str:
    """Return the compile-cache root, or a private temp directory if the default is rejected."""
    named = os.environ.get(ENV_CACHE_ROOT) or os.environ.get(ENV_JIT_ROOT)
    if named:
        return _folder(named)
    if "cache_root" not in _CACHE:
        why = default_root_refusal(DEFAULT_CACHE_ROOT)
        root = DEFAULT_CACHE_ROOT
        if why is not None:
            root = os.path.abspath(tempfile.mkdtemp(prefix=PRIVATE_CACHE_PREFIX))
            from .report import PREFIX

            print(
                f"{PREFIX} CACHE REFUSED {DEFAULT_CACHE_ROOT}: {why}. Using {root} as the cache for this run only.",
                file=sys.stderr,
                flush=True,
            )
        _CACHE["cache_root"] = root
    return _CACHE["cache_root"]  # type: ignore[return-value]


sha256_file = _gates.sha256_file


def gpu_info() -> Optional[dict]:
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
    lines = [ln for ln in out.stdout.splitlines() if ln.strip()]
    if out.returncode != 0 or not lines:
        return None
    from opt_core.gates import row_of_cuda_0

    name, mem, cc = [x.strip() for x in row_of_cuda_0(lines).split(",")[:3]]
    return {
        # A MIG slice may report no memory size.
        "name": name,
        "memory_mib": int(mem) if mem.isdigit() else None,
        "compute_cap": float(cc) if cc[:1].isdigit() else None,
        "count": len(lines),
    }


def jax_build(py: Optional[str] = None) -> Optional[dict]:
    """Return jax, jaxlib, alphafold3 and Python versions of the model's interpreter, or None."""
    py = py or venv_python()
    key = ("jax_build", py)
    if key in _CACHE:
        return _CACHE[key]  # type: ignore[return-value]
    if not os.path.isfile(py):
        _CACHE[key] = None
        return None
    code = (
        "import json, sys, importlib.metadata as m\n"
        "def v(n):\n"
        "    try: return m.version(n)\n"
        "    except m.PackageNotFoundError: return None\n"
        "print(json.dumps({'python': sys.version.split()[0], 'jax': m.version('jax'), 'jaxlib': m.version('jaxlib'), "
        "'alphafold3': v('alphafold3'), 'executable': sys.executable}))"
    )
    try:
        out = subprocess.run([py, "-I", "-c", code], capture_output=True, text=True, timeout=120)
        res = json.loads(out.stdout.strip().splitlines()[-1]) if out.returncode == 0 and out.stdout.strip() else None
    except (OSError, subprocess.SubprocessError, ValueError):
        res = None
    _CACHE[key] = res
    return res


def slug(s: str) -> str:
    return "".join(c if c.isalnum() or c in ".+-" else "_" for c in s.strip())


def stack_reasons(repo: str, python: str, build: Optional[dict]) -> List[str]:
    reasons: List[str] = []
    if not os.path.isfile(os.path.join(repo, STOCK_SCRIPT)):
        reasons.append(f"{STOCK_SCRIPT} not found in {ENV_REPO}={repo}")
    if not os.path.isfile(python):
        reasons.append(f"Python not found at {ENV_PY}={python}")
    elif not build:
        reasons.append(f"{python} cannot import jax (set {ENV_PY} to the Python of your AlphaFold 3 environment)")
    return reasons


def cache_key(gpu: Optional[dict] = None, build: Optional[dict] = None) -> Optional[str]:
    """Return the autotune cache key for this GPU model and jax build, or None."""
    gpu = gpu if gpu is not None else gpu_info()
    build = build if build is not None else jax_build()
    if not gpu or not build:
        return None
    return f"{slug(gpu['name'])}__jax{build['jax']}_jaxlib{build['jaxlib']}"


def cache_dir(key: Optional[str] = None, mode: str = "off", region: Optional[str] = None) -> Optional[str]:
    """Return the default compile-cache directory for a mode, or a placeholder for `off`."""
    from .modes import cache_class_of
    from . import settings as _s

    if mode == "off":
        return _s.CWD_JAX_CACHE
    key = key or cache_key()
    return os.path.join(cache_root(), key + cache_class_of(mode, region=region)) if key else None


def gate_gpu(gpu: Optional[dict]) -> Optional[str]:
    if not gpu:
        return "no NVIDIA GPU found (check nvidia-smi)"
    return None


def gpu_notes(gpu: Optional[dict]) -> List[str]:
    notes: List[str] = []
    if not gpu:
        return notes
    mem_gb = (gpu["memory_mib"] or 0) * 1048576 / 1e9
    if gpu["memory_mib"] is not None and mem_gb < MIN_MEMORY_GB:
        notes.append(
            f"the {gpu['name']} has {mem_gb:.1f} GB of memory, less than the recommended {MIN_MEMORY_GB:g} GB, so "
            "large inputs may not fit"
        )
    if gpu["compute_cap"] is not None and gpu["compute_cap"] < MIN_COMPUTE_CAP:
        notes.append(
            f"the {gpu['name']} has compute capability {gpu['compute_cap']}, but Triton flash attention and the "
            f"Pallas kernels need {MIN_COMPUTE_CAP} (Ampere) or newer. Only mode off runs on this GPU"
        )
    return notes


def _site_dir(py: Optional[str] = None) -> Optional[str]:
    py = py or venv_python()
    key = ("site", py)
    if key in _CACHE:
        return _CACHE[key]  # type: ignore[return-value]
    res = None
    if os.path.isfile(py):
        try:
            out = subprocess.run(
                [py, "-I", "-c", "import alphafold3, os; print(os.path.dirname(alphafold3.__file__))"],
                capture_output=True,
                text=True,
                timeout=120,
            )
            res = out.stdout.strip().splitlines()[-1] if out.returncode == 0 and out.stdout.strip() else None
        except (OSError, subprocess.SubprocessError):
            res = None
    _CACHE[key] = res
    return res


def stock_file_path(rel: str, repo: Optional[str] = None, site: Optional[str] = None) -> Optional[str]:
    if rel.startswith(SRC_PREFIX):
        return os.path.join(site, rel[len(SRC_PREFIX) :]) if site else None
    return os.path.join(repo or repo_dir(), rel)


def install_state(repo: Optional[str] = None, py: Optional[str] = None) -> dict:
    """Report which pinned upstream files are present in the install."""
    repo = repo or repo_dir()
    site = _site_dir(py)
    per_file, counts = {}, {"present": 0, "missing": 0}
    for rel in pins().get("stock_files", ()):
        path = stock_file_path(rel, repo, site)
        state = "present" if path and os.path.isfile(path) else "missing"
        per_file[rel] = state
        counts[state] += 1
    n = len(per_file)
    overall = "present" if counts["present"] == n else ("absent" if counts["missing"] == n else "mixed")
    return {
        "install": overall,
        "repo": repo,
        "site": site,
        "files": per_file,
        "counts": counts,
        "run_alphafold_fast": os.path.isfile(os.path.join(repo, FAST_SCRIPT)),
    }


def status() -> dict:
    return dict(_REPORT) if _REPORT else {"active": False, "reason": "no mode has been activated in this process"}


def launched(mode: str, variant: str, n_gpu: int = 1, region: Optional[str] = None) -> None:
    _LAUNCHED.append({"mode": mode, "variant": variant, "n_gpu": int(n_gpu), "region": region})


PARTIAL_CONDITIONS = {
    "cold_cache": (
        "nothing is cached yet for this GPU and JAX version. The first run fills the cache, and later runs reuse it"
    ),
}


def activate(
    mode: str,
    variant: Optional[str] = None,
    strict: bool = True,
    gpu: Optional[dict] = None,
    build: Optional[dict] = None,
    n_gpu: int = 1,
    model_dir: Optional[str] = None,
    refresh_digest: bool = False,
    region: Optional[dict] = None,
    stated: Sequence[str] = (),
    caller_cache_dir: Optional[str] = None,
) -> dict:
    """Check that `mode` and `variant` can run on this machine, and return a report.

    With `strict`, changing the mode, variant, GPU count or `region` after a model launch raises
    ActivationError.
    """
    from ._autoload import TAG as _TAG
    from ._core_gate import gate as _core_gate

    core_facts = _core_gate(__file__, tag=_TAG)  # Exit if opt_core is missing or older than the pinned version.
    global _REPORT
    from . import ablation as _ablation, carry as _carry, modes as _modes, settings as _settings, variants as _variants

    up = pins().get("upstream", {})
    rep: dict = {
        "active": False,
        "mode": mode,
        "variant": variant,
        "package_version": _pkg_version(),
        "alphafold3_version": f"{up.get('tag')}@{str(up.get('commit', ''))[:8]}",
        "levers_applied": [],
        "partial": False,
        "partial_conditions": [],
        "gpu_notes": [],
        "reason": None,
        "n_gpu": None,
        "sharding": None,
        "superseded": [],
        "xla_pool": None,
        "levers_ablated": [],
        "region": (dict(region) if (region and mode == _modes.BIG) else None),
        "mode_effective": mode,
    }
    _missing = _modes.missing_producers()  # Report inactive if the installed opt_core lacks required modules.
    if _missing:
        rep["reason"] = _modes.producer_missing_reason(_missing)
        _REPORT = rep
        return dict(rep)
    try:
        from opt_core.mem import ngpu as _ngpu
    except ImportError as _e:
        rep["reason"] = _modes.producer_missing_reason([getattr(_e, "name", None) or "opt_core.mem.ngpu"])
        _REPORT = rep
        return dict(rep)
    if mode == _modes.BIG:
        from . import big as _big

        why = _big.gate()
        sel = None if why else _big.selection()
        if why or sel["refusals"]:
            rep["reason"] = why or "; ".join(sel["refusals"])
            _REPORT = rep
            return dict(rep)
        rep["big"] = sel
    try:
        line = _modes.effective_line(mode, n_gpu=n_gpu, record=region)
        rep["region"], rep["mode_effective"] = line["record"], line["mode_effective"]
        _region = line["region"]
    except (_modes.UnsupportedMode, ValueError) as e:
        raise ValueError(str(e)) from None
    # Check kit files first, since `resolve` reads settings from them.
    early_kits = _modes.KIT_MODES[line["mode_effective"]]["kits"]
    if early_kits:
        carry = _carry.carry_check(early_kits)
        if not carry["ok"]:
            rep["reason"] = (
                f"this mode needs the file opt/{carry['missing'][0]}, which is missing. Restore "
                "it or download the kit again"
            )
            _REPORT = rep
            return dict(rep)
    try:
        res = _modes.resolve(mode, region=_region, size=line["record"])
        res = _modes.with_n_gpu(res, n_gpu)
        res = _modes.with_levers_off(res, _ablation.requested(), n_gpu)
    except _ngpu.NGpuRefused as e:
        rep.update(n_gpu=int(n_gpu), reason=str(e.reason))
        _REPORT = rep
        return dict(rep)
    except _ablation.AblationError as e:
        rep.update(n_gpu=int(n_gpu), reason=f"invalid setting {e}")
        _REPORT = rep
        return dict(rep)
    except (_modes.UnsupportedMode, ValueError) as e:
        raise ValueError(str(e)) from None
    rep.update(
        n_gpu=res["n_gpu"],
        sharding=res["sharding"],
        superseded=res["superseded"],
        levers_ablated=list(res.get("ablated") or []),
    )
    rep.update(
        script=res["script"],
        row=res["row"],
        levers=res["levers"],
        launcher=[os.path.basename(x) for x in res["launcher"]][:1] or None,
        lever_env=res["env"],
        cache_class=res["cache_class"],
    )
    if _LAUNCHED and any(
        x["mode"] != mode or x["variant"] != variant or x.get("n_gpu", 1) != res["n_gpu"] or x.get("region") != _region
        for x in _LAUNCHED
    ):
        msg = (
            f"this Python process already ran the model with {_LAUNCHED[-1]}. Start a new process to change the mode, "
            "variant or number of GPUs"
        )
        if strict:
            raise ActivationError(msg)
        rep["reason"] = msg
        _REPORT = rep
        return dict(rep)
    if (
        _REPORT
        and _REPORT.get("active")
        and (
            _REPORT["mode"],
            _REPORT["variant"],
            (_REPORT.get("params") or {}).get("dir"),
            (_REPORT.get("region") or {}).get("region"),
        )
        == (
            mode,
            variant,
            _variants.params_dir(variant, model_dir=model_dir) if variant in _variants.VARIANTS else None,
            _region,
        )
    ):
        return dict(_REPORT)
    if variant not in _variants.VARIANTS:
        rep["reason"] = f"a variant is required (got {variant!r}). Pass --variant {'|'.join(_variants.VARIANTS)}"
        _REPORT = rep
        return dict(rep)
    rep["stated"] = _settings.stated(list(stated))
    rep["repo"], rep["python"] = repo_dir(), venv_python()
    gpu = gpu if gpu is not None else gpu_info()
    if res["n_gpu"] > 1:
        try:
            _ngpu.refuse_unless_visible(res["n_gpu"], int((gpu or {}).get("count") or 0))
        except _ngpu.NGpuRefused as e:
            rep["reason"] = str(e.reason)
            _REPORT = rep
            return dict(rep)
    rep["xla_pool"] = xla_pool_fraction(res["n_gpu"])
    if rep["xla_pool"]["refused"]:
        rep["reason"] = rep["xla_pool"]["refused"]
        _REPORT = rep
        return dict(rep)
    build = build if build is not None else jax_build()
    rep["gpu"] = gpu
    rep["jax_build"] = build
    rep["alphafold3_dist"] = (build or {}).get("alphafold3")
    rep["key"] = cache_key(gpu, build)
    rep["cache_dir"] = caller_cache_dir or (cache_dir(rep["key"], mode, region=_region) if rep["key"] else None)
    reasons = []
    inst = core_facts["installed"]
    rep["core"] = {
        "ok": True,
        "version": inst.get("version"),
        "package_dir": inst.get("package_dir"),
        "pinned": {k: core_facts["pinned"][k] for k in ("path", "version")},
    }
    g = gate_gpu(gpu)
    if g and not (mode == "off" and {"--norun_inference", "--jax_backend=cpu"} & set(stated)):
        reasons.append(g)
    rep["gpu_notes"] = gpu_notes(gpu)
    reasons.extend(stack_reasons(rep["repo"], rep["python"], build))
    rep["install"] = install_state(rep["repo"], rep["python"]) if not reasons else None
    if rep["install"] and rep["install"]["install"] != "present":
        bad = sorted(f"{k}={v}" for k, v in rep["install"]["files"].items() if v != "present")
        reasons.append(
            f"AlphaFold 3 is missing files ({rep['install']['install']}: {', '.join(bad)}). Reinstall the version "
            "listed in stock/PINS.json"
        )
    # Hash the weights. Only missing files block activation.
    pc = _variants.check_params(variant, digest=True, model_dir=model_dir, refresh=refresh_digest)
    rep["params"] = pc
    if not pc["present"] and "--norun_inference" not in stated:
        reasons.append(pc["reason"])
    kits = _modes.KIT_MODES[line["mode_effective"]]["kits"]
    if kits:
        carry = _carry.carry_check(kits)
        rep["carry"] = {k: carry[k] for k in ("kits", "files", "ok", "missing")}
        if not carry["ok"]:
            reasons.append(
                f"this mode needs the file opt/{carry['missing'][0]}, which is missing. Restore "
                "it or download the kit again"
            )
    if mode != "off" and not reasons:
        cold = not (os.path.isdir(rep["cache_dir"]) and os.listdir(rep["cache_dir"]))
        rep["cold_cache"] = cold
        rep["partial_conditions"] = [c for c in PARTIAL_CONDITIONS if rep[c]]
        rep["levers_applied"] = list(res["levers"])
        if rep["partial_conditions"]:  # An empty cache directory is reported as partial, not rejected.
            rep["partial"] = True
            rep["note"] = "; ".join(f"{c}: {PARTIAL_CONDITIONS[c]}" for c in rep["partial_conditions"])
    if reasons:
        rep["reason"] = "; ".join(reasons)
    else:
        rep["active"] = True
    _REPORT = rep
    return dict(rep)


def _pkg_version() -> str:
    from . import __version__

    return __version__


def check(
    mode: str,
    variant: Optional[str] = None,
    n_gpu: int = 1,
    model_dir: Optional[str] = None,
    refresh_digest: bool = False,
    region: Optional[dict] = None,
    stated: Sequence[str] = (),
) -> dict:
    """Run `activate` with `strict=False`, which reports instead of raising ActivationError."""
    return activate(
        mode,
        variant,
        strict=False,
        n_gpu=n_gpu,
        model_dir=model_dir,
        refresh_digest=refresh_digest,
        region=region,
        stated=stated,
    )


def _with_one_fraction(environ: Optional[dict]) -> dict:
    """Keep one XLA memory fraction variable, since JAX finds no GPU if both are set."""
    environ = dict(os.environ if environ is None else environ)
    if fraction := environ.pop("XLA_PYTHON_CLIENT_MEM_FRACTION", None):
        environ["XLA_CLIENT_MEM_FRACTION"] = fraction
    return environ


def xla_pool_fraction(n_gpu: int, environ: Optional[dict] = None) -> dict:
    """Choose the XLA memory pool fraction for a run on `n_gpu` GPUs.

    With many GPUs, the fraction is capped because NCCL allocates outside XLA's pool. A user
    override above the cap is rejected.
    """
    from opt_core.mem.peak import MEM_FRACTION_PRECEDENCE
    from opt_core.mem.rowpair_jax.mesh import MEM_FRACTION_VARS

    P = int(n_gpu or 1)
    from . import modes as _m

    ceiling = _m.rowpair_mem_fraction_ceiling(P)
    rec = {
        "applies": ceiling is not None,
        "n_gpu": P,
        "ceiling": ceiling,
        "name": None,
        "value": None,
        "source": None,
        "env": {},
        "refused": None,
    }
    if ceiling is None:
        return rec
    environ = _with_one_fraction(environ)
    image = dict(pins().get("image", {}).get("env", {}))
    names = [n for n in MEM_FRACTION_PRECEDENCE if n in MEM_FRACTION_VARS] + [
        n for n in MEM_FRACTION_VARS if n not in MEM_FRACTION_PRECEDENCE
    ]
    composed = {n: environ.get(n, image.get(n)) for n in names if environ.get(n, image.get(n)) is not None}
    user = {n: v for n, v in composed.items() if n in environ and environ[n] != image.get(n)}
    name, value = next(iter(composed.items())) if composed else (names[0], None)
    if user and os.environ.get("XLA_PYTHON_CLIENT_MEM_FRACTION"):
        name = "XLA_PYTHON_CLIENT_MEM_FRACTION"
    try:
        frac = float(value) if value is not None else None
    except ValueError:
        rec.update(
            name=name,
            value=value,
            source="user" if user else "image",
            refused=f"n_gpu={P}: {name}={value!r} is not a number",
        )
        return rec
    if frac is not None and frac <= ceiling:
        rec.update(name=name, value=value, source="user" if user else "image", env={})
        return rec
    if user:
        rec.update(
            name=name,
            value=value,
            source="user",
            refused=f"n_gpu={P} needs the XLA pool fraction <= {ceiling} to leave room for NCCL, but {name}={value}. "
            f"Unset it, or set it to {ceiling} or less",
        )
        return rec
    rec.update(name=name, value=f"{ceiling}", source="kit", env={name: f"{ceiling}"})
    return rec


def absolute(path: str) -> str:
    """Return an absolute path without collapsing "..".

    After a symlink, ".." refers to the target's parent.
    """
    return str(pathlib.Path(path).absolute())


def input_flag(path: str, is_file: bool) -> str:
    """Return `--json_path`, or a glob-escaped `--input_dir`."""
    return f"--json_path={absolute(path)}" if is_file else f"--input_dir={glob.escape(absolute(path))}"


def _has_room(folder: str) -> bool:
    try:
        with tempfile.TemporaryFile(dir=folder) as probe:
            return probe.write(b"x") > 0
    except OSError:
        return False


def avoid_shared_tmpdir() -> None:
    """Use a system temp directory if TMPDIR or a parent is group- or world-writable without the sticky bit."""
    folder = pathlib.Path(os.environ.get("TMPDIR") or "/tmp").resolve()
    if (
        os.path.isdir(folder)
        and any((mode := each.stat().st_mode) & 0o022 and not mode & 0o1000 for each in (folder, *folder.parents))
        and os.access("/tmp", os.W_OK)
    ):
        tempfile.tempdir = next(filter(_has_room, ("/tmp", "/var/tmp", "/dev/shm")), "/tmp")


def model_process_env(
    environ: Optional[dict] = None, mode_env: Optional[dict] = None, core_path: bool = False, n_gpu: int = 1
) -> dict:
    """Return the model process environment, dropping the caller's kit variables."""
    environ = _with_one_fraction(environ)
    prefixes = tuple(pins().get("stock_proof", {}).get("must_be_absent_prefixes", ["AF3_JAX_"]))
    env = {k: v for k, v in environ.items() if not k.startswith(prefixes)}
    for k, v in pins().get("image", {}).get("env", {}).items():
        env.setdefault(k, v)
    env.pop("PYTHONSAFEPATH", None)  # Launchers import from their own directory.
    env.setdefault("PYTHONUNBUFFERED", "1")
    env.setdefault("PYTHONDONTWRITEBYTECODE", "1")  # Keep .pyc files out of the kit directory.
    if core_path:  # Put opt_core first on PYTHONPATH, since the optimizations import its kernels.
        env["PYTHONPATH"] = core_dir() + (os.pathsep + env["PYTHONPATH"] if env.get("PYTHONPATH") else "")
    env.update(mode_env or {})
    env.update(xla_pool_fraction(n_gpu, environ)["env"])
    return env
