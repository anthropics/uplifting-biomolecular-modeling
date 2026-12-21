"""Locate the kit, interpreters, parameters and caches, and check that the kit can run."""

from __future__ import annotations

import ast
import glob
import hashlib
import json
import errno
import os
import pathlib
from typing import Dict, List, Optional, Tuple

from opt_core import gates as _cg
from opt_core import home as _ch
from opt_core import kernels as _ck
from opt_core import process as _cp
from opt_core import stock_proof as _csp

from . import digest_memo
from . import modes as _modes
from . import registry as _registry
from .outputs import sha256
from .report import PREFIX, activation_line, emit

PKG_DIR = os.path.dirname(os.path.abspath(__file__))
KIT_RELDIR = os.path.join("opt", "forward", "af3t")
DTK_RELDIR = os.path.join("opt", "forward", "dtk")  # DTK fused diffusion transformer.
PINS_RELPATH = os.path.join("stock", "PINS.json")
PYPROJECT_RELPATH = os.path.join("opt", "pyproject.toml")
ENV_HOME = "AF3_TORCH_OPT_HOME"
STRIP_PREFIXES = ("AF3_TORCH_OPT",)
DECLARED_ENV = ("AF3_TORCH_OPT", ENV_HOME, "AF3_TORCH_OPT_KIT", "AF3_TORCH_OPT_DTK")
REFUSED_PREFIXES = ("AF3_TORCH_BIG_",)
DEPLOYMENT = (
    "AF3_TORCH_PY",
    "AF3_TORCH_JAX_PY",
    "AF3_TORCH_JAX_REPO",
    "AF3_TORCH_STOCK_PY",
    "AF3_TORCH_PARAMS_DIR",
    "AF3_TORCH_CACHE_ROOT",
    "AF3_TORCH_GPU",
)
REQUIRED = {
    "AF3_TORCH_PY": "the Python interpreter of the environment with PyTorch and Triton",
    "AF3_TORCH_JAX_PY": "the Python interpreter of the environment with JAX and sokrypton/alphafold3",
    "AF3_TORCH_JAX_REPO": "your checkout of sokrypton/alphafold3",
}
RUN_ALPHAFOLD = "run_alphafold.py"


class ActivationError(RuntimeError):
    pass


def home() -> str:
    return _ch.tree_home(__file__, env_home=ENV_HOME, levels=2)


def absolute(path) -> str:
    """Like os.path.abspath, but resolve symlinks that come before '..'.

    Raise OSError if the resolved path is too long.
    """
    head, up, tail = f"{path}/".rpartition("/../")
    return os.path.abspath(
        os.path.join(os.path.realpath(head + up, strict=os.path.exists(head + up)), "./" + tail) if up else path
    )


def input_path(path: str) -> str:
    """Prefer the caller's directory for relative inputs.

    Apptainer's runscript changes to the kit's directory.
    """
    # Use the path as given, since the user bound this directory into the container.
    if os.path.ismount(os.path.normpath(path).split(os.sep)[0]):
        return path
    theirs = os.path.join(os.environ.get("KIT_CALLER_DIR", ""), path)
    # Don't let a bare `inputs` path fall back to the kit's example directory.
    our_examples = os.path.normpath(path) == "inputs"
    return theirs if our_examples or path and os.path.exists(theirs) else path


def kit_home() -> str:
    return os.environ.get("AF3_TORCH_OPT_KIT") or os.path.join(home(), KIT_RELDIR)


def dtk_home() -> str:
    return os.environ.get("AF3_TORCH_OPT_DTK") or os.path.join(home(), DTK_RELDIR)


def pins() -> dict:
    with open(os.path.join(home(), PINS_RELPATH), encoding="utf-8") as f:
        return json.load(f)


def checkpoint() -> str:
    return pins()["variants"]["p2"]["converted"]["file"]


_STATE: Dict[str, Optional[dict]] = {"report": None}


def torch_python() -> Optional[str]:
    return os.environ.get("AF3_TORCH_PY") or None


def jax_python() -> Optional[str]:
    return os.environ.get("AF3_TORCH_JAX_PY") or None


def params_dir() -> Optional[str]:
    return os.environ.get("AF3_TORCH_PARAMS_DIR") or None


# Appended to the warning for unpinned checkpoints.
UNPINNED_WORDS = "these weights can be used, but they are not the ones this package was tested with"
_WEIGHTS: Dict[tuple, dict] = {}
_WARNED: set = set()
_MEMO_WARNED: set = set()
_TOOL: Dict[str, object] = {}


def pins_tool():
    """Load stock/check_pins.py, which defines the checkpoint resolution rule."""
    if "m" not in _TOOL:
        import importlib.util

        spec = importlib.util.spec_from_file_location(
            "af3_torch_check_pins", os.path.join(home(), "stock", "check_pins.py")
        )
        m = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(m)
        _TOOL["m"] = m
    return _TOOL["m"]


def resolve_checkpoint(params_dir_: Optional[str] = None):
    """Return (path, None) for the checkpoint to run, or (None, reason)."""
    d = params_dir() if params_dir_ is None else params_dir_
    if not d:
        return (
            None,
            "AF3_TORCH_PARAMS_DIR is not set. Set it to the directory that contains the weights (*.bin.zst or *.bin)",
        )
    ck = checkpoint()
    path, _verdict = pins_tool().resolve_checkpoint(d, ck)
    if path:
        try:  # Ensure that hashing and loading will open the same file.
            if not os.path.samefile(path := absolute(path), os.path.realpath(path, strict=True)):
                raise OSError(errno.EINVAL, "the link points to one file but opens another")
        except OSError as e:
            return (
                None,
                (
                    f"the weights path {path} can't be resolved ({e.strerror}), so use the file itself "
                    "instead of a symbolic link"
                ),
            )
        return path, None
    if not os.path.isdir(d):
        return None, f"AF3_TORCH_PARAMS_DIR={d} is not a directory"
    return (
        None,
        (
            f"AF3_TORCH_PARAMS_DIR={d} contains no weights file "
            f"({' or '.join('*' + x for x in pins_tool().WEIGHT_SUFFIXES)}). To get {ck}, run "
            "'bash run.sh install --weights DIR --fetch'"
        ),
    )


def checkpoint_path() -> Optional[str]:
    return resolve_checkpoint()[0]


def weights_memo_dir() -> str:
    return cache_root()


def weights_record(path: str, refresh: bool = False) -> dict:
    """Return the checkpoint's hash and which pinned variant it matches, if any."""
    st = os.stat(path)
    key = (os.path.abspath(path), st.st_size, st.st_mtime_ns, st.st_ctime_ns)
    if not refresh and key in _WEIGHTS:
        return _WEIGHTS[key]
    hashed = {}

    def _hash(p):
        hashed["sha256"] = sha256(p)
        return hashed["sha256"]

    memo_dir = weights_memo_dir()
    memo_state = "ok"
    try:
        digest, cached_utc = digest_memo.digest(path, memo_dir, refresh=refresh, hasher=_hash)
    except OSError as e:  # If the hash cache is unwritable, warn and continue without it.
        digest, cached_utc = hashed.get("sha256") or sha256(path), None
        memo_state = f"unwritable:{errno.errorcode.get(e.errno, type(e).__name__)}"
        memo_unwritable(memo_dir, e)
    variant = next((v for v, spec in pins()["variants"].items() if spec["converted"]["sha256"] == digest), None)
    rec = {
        "file": os.path.abspath(path),
        "name": pins()["variants"][variant]["name"] if variant else os.path.basename(path),
        "sha256": digest,
        "bytes": st.st_size,
        "pinned": variant is not None,
        "variant": variant,
        "cached_utc": cached_utc,
        "memo": memo_state,
    }
    _WEIGHTS[key] = rec
    return rec


def memo_unwritable(memo_dir: str, exc: BaseException) -> None:
    if memo_dir in _MEMO_WARNED:
        return
    _MEMO_WARNED.add(memo_dir)
    emit(
        f"{PREFIX} weights checksum cache UNWRITABLE dir={memo_dir} "
        f"reason={errno.errorcode.get(getattr(exc, 'errno', None), type(exc).__name__)}: {exc}. The checksum will "
        "be recomputed on each run."
    )


def weights_word(rec: dict) -> str:
    return f"{rec['name']} sha256={rec['sha256'][:12]} ({'pinned' if rec['pinned'] else 'unpinned'})"


def weights_digest_token(rec: dict) -> str:
    return "fresh" if rec.get("cached_utc") is None else f"cached@{rec['cached_utc']}"


def weights_line(rec: dict) -> Optional[str]:
    """Return the notice for an unpinned checkpoint or a cached hash, or None."""
    if rec["pinned"]:
        if rec.get("cached_utc") is None:
            return None
        return digest_memo.word(f"{PREFIX} weights sha256={rec['sha256'][:12]} pinned", rec["cached_utc"])
    return digest_memo.word(
        f"{PREFIX} weights sha256={rec['sha256'][:12]} UNPINNED — {UNPINNED_WORDS}", rec.get("cached_utc")
    )


def jax_repo() -> Optional[str]:
    return os.environ.get("AF3_TORCH_JAX_REPO") or None


def gpu_target() -> Optional[str]:
    return os.environ.get("AF3_TORCH_GPU") or None


def config_exports() -> str:
    """Return shell lines that fail if a required variable is unset."""
    lines = []
    for var, what in REQUIRED.items():
        lines.append(
            f'[ -n "${{{var}:-}}" ] || {{ echo "af3_torch_opt: {var} is not set. Set it to {what}." >&2; return 3 '
            '2>/dev/null || exit 3; }'
        )
    return "\n".join(lines)


def cache_root() -> str:
    return os.environ.get("AF3_TORCH_CACHE_ROOT") or os.path.join(os.path.expanduser("~"), ".cache", "af3_torch_opt")


def cache_dirs(root: Optional[str] = None) -> Dict[str, str]:
    root = root or cache_root()
    return {
        "TRITON_CACHE_DIR": os.path.join(root, "triton"),
        "TORCHINDUCTOR_CACHE_DIR": os.path.join(root, "inductor"),
        "JAX_CACHE_DIR": os.path.join(root, "jax"),
        VERDICT_ENV: os.path.join(root, "verdict"),
    }


VERDICT_ENV = "OPT_CORE_VERDICT_DIR"  # Directory for opt_core's kernel self-test results.
CACHE_SEED_RELDIR = os.path.join("share", "af3_torch_cache")
CACHE_SEED_KINDS = ("triton", "inductor", "jax", "verdict")
CACHE_KERNEL_KINDS = ("triton", "inductor")
# Used only when nvidia-smi cannot report the compute capability.
GPU_TARGET_CC = {"H100": "90", "H200": "90", "GH200": "90", "A100": "80"}
CACHE_GROUP_PREFIX = "__grp__"  # Filename prefix of Triton group manifests, which record absolute paths.


def cache_seed_key(cc: str) -> str:
    P = pins()
    torch_v = str(P["check_packages"]["torch_python"]["torch"]).split("+")[0]
    cuda = str(P.get("cuda") or "").replace(".", "")
    return f"torch{torch_v}-cu{cuda}-sm{str(cc).replace('.', '')}"


def cache_seed_home() -> Optional[str]:
    """Return the torch venv's directory of prebuilt caches, or None.

    Avoid realpath here, since a venv's interpreter is a symlink.
    """
    py = torch_python()
    if not py:
        return None
    return os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(py))), CACHE_SEED_RELDIR)


def device_cc(environ: Optional[dict] = None) -> Optional[str]:
    """Return the GPU's compute capability digits without importing torch."""
    import shutil
    import subprocess

    exe = shutil.which("nvidia-smi")
    if exe:
        try:
            out = subprocess.run(
                [exe, "--query-gpu=compute_cap", "--format=csv,noheader"],
                capture_output=True,
                text=True,
                timeout=60,
                env=(None if environ is None else dict(environ)),
            )
            rows = [r.strip() for r in (out.stdout or "").splitlines() if r.strip()] if out.returncode == 0 else []
        except Exception:  # noqa: BLE001  # Fall back to AF3_TORCH_GPU if nvidia-smi fails.
            rows = []
        if rows and rows[0].replace(".", "").isdigit():
            return rows[0].replace(".", "")
    word = (gpu_target() or "").upper()
    for name, cc in GPU_TARGET_CC.items():
        if word.startswith(name):
            return cc
    return None


def _count_files(d: str) -> Tuple[int, int]:
    n = b = 0
    for dp, _dns, fns in os.walk(d):
        for fn in fns:
            try:
                b += os.path.getsize(os.path.join(dp, fn))
                n += 1
            except OSError:
                pass
    return n, b


def seed_cache_root(root: Optional[str] = None, cc: Optional[str] = None) -> dict:
    """Copy this GPU's prebuilt caches into `root` unless it already has compiled kernels."""
    import shutil
    import time

    root = os.path.abspath(root or cache_root())
    rec = {
        "state": "none", "key": None, "files": 0, "mb": 0.0, "seconds": 0.0, "src": None, "root": root, "reason": None,
        "groups_rewritten": 0, "children": 0, "children_ok": 0, "groups_dropped": 0, "first_dropped": None,
    }
    held = sum(_count_files(os.path.join(root, k))[0] for k in CACHE_KERNEL_KINDS)
    if held:
        rec.update(state="kept", files=held)
        return rec
    home_ = cache_seed_home()
    if not home_ or not os.path.isdir(home_):
        rec["reason"] = "no_seed_dir"
        return rec
    cc = cc or device_cc()
    if not cc:
        rec["reason"] = "cc_unknown"
        return rec
    key = cache_seed_key(cc)
    src = os.path.join(home_, key)
    rec.update(key=key, src=src)
    if not os.path.isdir(src):
        rec["reason"] = f"key_absent:{key}"
        return rec
    t0 = time.monotonic()
    files = nbytes = 0
    try:
        os.makedirs(root, exist_ok=True)
        for kind in CACHE_SEED_KINDS:
            s = os.path.join(src, kind)
            if not os.path.isdir(s):
                continue
            shutil.copytree(s, os.path.join(root, kind), dirs_exist_ok=True)
            n, b = _count_files(s)
            files += n
            nbytes += b
        groups = _relocate_groups(root)
    except OSError as e:
        rec.update(
            reason=f"unwritable:{errno.errorcode.get(e.errno, e.errno)}",
            files=files,
            seconds=round(time.monotonic() - t0, 1),
        )
        return rec
    rec.update(
        state="seeded", files=files, mb=round(nbytes / 1e6, 1), seconds=round(time.monotonic() - t0, 1), **groups
    )
    return rec


def _reroot_by_tail(recorded: str, root: str) -> Optional[str]:
    parts = str(recorded).replace("\\", "/").split("/")
    for i in range(len(parts) - 1, -1, -1):
        if parts[i] in CACHE_SEED_KINDS and i + 1 < len(parts):
            return os.path.join(root, parts[i], *parts[i + 1 :])
    return None


def _relocate_groups(root: str) -> dict:
    """Rewrite Triton group manifests to point at the copied files.

    Otherwise Triton treats the copied groups as cache misses.
    """
    out = {"groups_rewritten": 0, "children": 0, "children_ok": 0, "groups_dropped": 0, "first_dropped": None}
    for kind in CACHE_SEED_KINDS:
        top = os.path.join(root, kind)
        if not os.path.isdir(top):
            continue
        for dp, _dns, fns in os.walk(top):
            for fn in fns:
                if not (fn.startswith(CACHE_GROUP_PREFIX) and fn.endswith(".json")):
                    continue
                gp = os.path.join(dp, fn)
                try:
                    with open(gp, encoding="utf-8") as f:
                        data = json.load(f)
                    cps = data.get("child_paths") if isinstance(data, dict) else None
                except (OSError, ValueError):
                    cps = None
                if not isinstance(cps, dict):
                    out["groups_dropped"] += 1
                    out["first_dropped"] = out["first_dropped"] or os.path.relpath(gp, root)
                    continue
                new = {}
                missing = 0
                for member, recorded in cps.items():
                    out["children"] += 1
                    cand = os.path.join(dp, os.path.basename(str(recorded)))
                    if not os.path.isfile(cand):
                        alt = _reroot_by_tail(str(recorded), root)
                        cand = alt if alt and os.path.isfile(alt) else None
                    if cand is None:
                        missing += 1
                        new[member] = recorded
                    else:
                        out["children_ok"] += 1
                        new[member] = cand
                if new != cps:
                    data["child_paths"] = new
                    tmp = gp + ".seedtmp"
                    with open(tmp, "w", encoding="utf-8") as f:
                        json.dump(data, f)
                    os.replace(tmp, gp)  # Atomic replace, so no reader sees a partial manifest.
                if missing:
                    out["groups_dropped"] += 1
                    out["first_dropped"] = out["first_dropped"] or os.path.relpath(gp, root)
                else:
                    out["groups_rewritten"] += 1
    return out


def cache_seed_line(rec: dict) -> str:
    if rec["state"] == "seeded":
        dropped = f" groups_dropped={rec['groups_dropped']}:{rec['first_dropped']}" if rec.get("groups_dropped") else ""
        return (
            f"{PREFIX} CACHE cache_seed=seeded:{rec['key']} files={rec['files']} mb={rec['mb']} "
            f"seconds={rec['seconds']} groups_rewritten={rec.get('groups_rewritten', 0)} "
            f"children_ok={rec.get('children_ok', 0)}/{rec.get('children', 0)}{dropped} "
            f"from={rec['src']} root={rec['root']}"
        )
    if rec["state"] == "kept":
        return f"{PREFIX} CACHE cache_seed=kept files={rec['files']} root={rec['root']}"
    return f"{PREFIX} CACHE cache_seed=none:{rec['reason']} root={rec['root']}"


XFOLD_SUMS = ("52a1f21c68af87b7", "c6cf732f48d3b496")  # Known hashes of the xfold sources, as raw bytes or as ASTs.


def _code(x):
    """Return an AST as nested lists without docstrings.

    Empty fields are skipped so the hash stays the same across Python versions.
    """
    if isinstance(x, list):
        return [_code(y) for y in x if not (isinstance(y, ast.Expr) and isinstance(y.value, ast.Constant))]
    return (
        [type(x).__name__, *((k, _code(v)) for k, v in ast.iter_fields(x) if v not in (None, []) and k != "is_lazy")]
        if isinstance(x, ast.AST)
        else x
    )


def xfold_sum() -> str:
    top = pathlib.Path(kit_home(), "af3_torch", "xfold")
    files = sorted(top / name for name in glob.glob("**/*.py", root_dir=top, recursive=True))
    texts, digest = (
        [path.read_bytes() for path in files if path.is_file()],
        lambda x: hashlib.sha256(ascii(x).encode()).hexdigest()[:16],
    )
    return quick if (quick := digest(texts)) in XFOLD_SUMS else digest([_code(ast.parse(text)) for text in texts])


def forward_dir() -> str:
    return os.path.join(home(), "opt", "forward")


def touch_path(rel: str) -> str:
    if rel.startswith(_registry.CORE):
        return os.path.join(core_dir(), "opt_core", rel[len(_registry.CORE) :])
    return os.path.join(forward_dir(), rel)


def kernel_routes() -> List[str]:
    return list(_registry.KERNEL_ROUTES)


def kernel_exports() -> Dict[str, str]:
    env: Dict[str, str] = {}
    for name, r in _registry.KERNEL_ROUTES.items():
        env.update(
            _ck.exports(
                name, **{param: os.path.join(forward_dir(), rel) for param, rel in r.get("exports", {}).items()}
            )
        )
    return env


def kernel_route_gate() -> List[str]:
    """Return reasons the kit's opt_core kernels can't be used, or an empty list."""
    why = []
    for name, r in _registry.KERNEL_ROUTES.items():
        problems = _ck.verify_carry(name)
        if problems:
            why.append(
                f"the files of kernel {name} in opt_core failed their integrity check ({'; '.join(problems[:4])})"
            )
        for param, rel in r.get("exports", {}).items():
            p = os.path.join(forward_dir(), rel)
            if not os.path.isfile(p):
                why.append(f"kernel {name} needs {p} ({param}), which is missing")
    return why


def kit_sys_path(kit: Optional[str] = None, dtk: Optional[str] = None) -> List[str]:
    kit = kit or kit_home()
    return [
        os.path.join(kit, "af3_torch"),
        os.path.join(kit, "kernels"),
        os.path.join(kit, "kernels", "third_party"),
        dtk or dtk_home(),
    ]


def model_process_env(environ: Optional[dict] = None, jax: bool = False) -> dict:
    """Build a model process's environment without AF3_TORCH_OPT* variables."""
    src = os.environ if environ is None else environ
    exports = {**cache_dirs(), **({} if jax else kernel_exports())}
    if VERDICT_ENV in src:
        exports.pop(VERDICT_ENV)  # The user's own setting takes precedence.
    env = _cp.child_env(environ, strip_prefixes=STRIP_PREFIXES, export=exports)
    env.setdefault("PYTHONDONTWRITEBYTECODE", "1")  # Keep the bundled kit directories free of __pycache__.
    env.setdefault("PYTHONUNBUFFERED", "1")
    env.setdefault("KIT_CALLER_SAFEPATH", env.get("PYTHONSAFEPATH", ""))
    env["PYTHONSAFEPATH"] = "1"  # As in run.sh, since --n_gpu starts Python with -c.
    env["PYTHONIOENCODING"] = ":backslashreplace"  # Avoid a crash when printing undecodable file names.
    if jax:
        env.update(pins()["image"].get("env", {}))
        env["JAX_PLATFORMS"] = "cpu"
    return env


def proof(env: dict) -> dict:
    present = sorted(_csp.forbidden(env, STRIP_PREFIXES))
    return {
        "prefixes": list(STRIP_PREFIXES),
        "env_present": present,
        "deployment": sorted(k for k in DEPLOYMENT if k in env),
        "ok": not present,
    }


def tree_present() -> bool:
    return os.path.isfile(os.path.join(kit_home(), _modes.API_RELPATH)) and os.path.isfile(
        os.path.join(home(), PINS_RELPATH)
    )


def undeclared_env(environ=None) -> List[str]:
    """Return unknown AF3_TORCH_OPT* variables."""
    src = os.environ if environ is None else environ
    return sorted(
        k for k in src if (k.startswith(STRIP_PREFIXES) and k not in DECLARED_ENV) or k.startswith(REFUSED_PREFIXES)
    )


def core_dir() -> str:
    return os.path.dirname(_cg.imported_core()["package_dir"])


def padding_gate(policy: Optional[str]) -> Optional[str]:
    """Return why opt_core can't support the mode's padding policy, or None."""
    if policy == "kernel_tile":
        try:
            from opt_core import shape_policy as _sp
        except ImportError:
            import opt_core as _oc

            return (
                "this mode requires opt_core.shape_policy, which is missing from the installed opt_core "
                f"{getattr(_oc, '__version__', '?')}. Reinstall opt_core"
            )
        if not hasattr(_sp, "padded_len"):
            return "this mode requires opt_core.shape_policy.padded_len, which is missing. Reinstall opt_core"
    return None


def gates(need_params: bool = True) -> List[str]:
    """Return the reasons the kit can't run in this environment, or an empty list."""
    why = []
    why.extend(kernel_route_gate())
    undeclared = undeclared_env()
    if undeclared:
        why.append(f"unknown environment variable(s): {', '.join(undeclared)} (supported: {', '.join(DECLARED_ENV)})")
    pins_ok = os.path.isfile(os.path.join(home(), PINS_RELPATH))
    for label, py in (("AF3_TORCH_PY", torch_python()), ("AF3_TORCH_JAX_PY", jax_python())):
        if not py:
            why.append(f"{label} is not set. Set it to {REQUIRED[label]}")
        elif not (os.path.isfile(py) and os.access(py, os.X_OK)):
            why.append(f"{label}={py} is not an executable interpreter")
    repo = jax_repo()
    if not repo:
        why.append(f"AF3_TORCH_JAX_REPO is not set. Set it to {REQUIRED['AF3_TORCH_JAX_REPO']}")
    elif not os.path.isfile(os.path.join(repo, RUN_ALPHAFOLD)):
        why.append(
            f"AF3_TORCH_JAX_REPO={repo} does not contain {RUN_ALPHAFOLD}. Set it to {REQUIRED['AF3_TORCH_JAX_REPO']}"
        )
    for label, d in (("kit", kit_home()), ("dtk", dtk_home())):
        if not os.path.isdir(d):
            why.append(f"{label} directory {d} is missing")
    if not os.path.isfile(os.path.join(kit_home(), _modes.API_RELPATH)):
        why.append(f"required file {os.path.join(kit_home(), _modes.API_RELPATH)} is missing")
    if not os.path.isfile(os.path.join(home(), PINS_RELPATH)):
        why.append(
            f"{os.path.join(home(), PINS_RELPATH)} is missing. Set AF3_TORCH_OPT_HOME to the af3_torch directory"
        )
    if need_params:
        if not params_dir():
            why.append(resolve_checkpoint()[1])
        elif pins_ok:  # Skip when PINS.json is missing, since resolving the checkpoint reads it.
            ck_why = resolve_checkpoint()[1]
            if ck_why:
                why.append(ck_why)
    return why


from opt_core.mem import ngpu as _ngpu

ROWPAIR_MODULE = "opt_core.mem.rowpair"
SHARDING_SCHEME = "rowpair"


def visible_gpus(environ: Optional[dict] = None) -> Optional[int]:
    """Count GPUs visible to a model process without importing torch."""
    env = os.environ if environ is None else environ
    cvd = env.get("CUDA_VISIBLE_DEVICES")
    if cvd is not None:
        return len([x for x in cvd.split(",") if x.strip()])
    import shutil
    import subprocess

    exe = shutil.which("nvidia-smi")
    if not exe:
        return None
    try:
        out = subprocess.run(
            [exe, "--query-gpu=index", "--format=csv,noheader"], capture_output=True, text=True, timeout=60
        )
    except Exception:  # noqa: BLE001
        return None
    if out.returncode != 0:
        return None
    return len([l for l in out.stdout.splitlines() if l.strip()])


def n_gpu_gate(mode: str, n_gpu, environ: Optional[dict] = None) -> Tuple[int, Optional[str], Optional[int]]:
    """Validate `--n_gpu` and return (count, reason or None, visible GPUs or None)."""
    try:
        P = _ngpu.check_n_gpu(n_gpu if not isinstance(n_gpu, str) else n_gpu.strip())
    except ValueError as e:
        return 0, f"refused: {e}", None
    if isinstance(n_gpu, bool):
        return 0, f"refused: n_gpu={n_gpu!r}: a positive integer is required", None
    if P == 1:
        return 1, None, None
    try:
        _ngpu.refuse_unless_big(P, mode)
    except _ngpu.NGpuRefused as e:
        return P, e.reason, None
    if P not in _modes.N_GPU_SUPPORTED:
        return P, f"--n_gpu must be one of {', '.join(str(x) for x in _modes.N_GPU_SUPPORTED)}, got {P}", None
    k = visible_gpus(environ)
    try:
        _ngpu.refuse_unless_visible(P, 0 if k is None else k)
    except _ngpu.NGpuRefused as e:
        return (
            P,
            e.reason
            + (
                ""
                if k is not None
                else " (could not count the GPUs: nvidia-smi is unavailable and CUDA_VISIBLE_DEVICES is not set)"
            )
            + f". Lower --n_gpu, or make {P} GPUs visible with CUDA_VISIBLE_DEVICES",
            k,
        )
    return P, None, k


def n_gpu_fields(n_gpu: int) -> list:
    return _ngpu.active_pairs(int(n_gpu), SHARDING_SCHEME)


def core_version() -> str:
    try:
        from opt_core import __version__ as v
    except Exception:  # noqa: BLE001
        v = "unknown"
    return v


def activate(
    mode: Optional[str] = None, need_params: bool = True, quiet: bool = False, n_gpu=None, refresh_weights: bool = False
) -> dict:
    """Check the environment, print a summary line unless quiet, and return the report."""
    mode = mode or _modes.mode_from_env()
    if mode not in _modes.MODES:
        _modes.resolve(mode)
    why = gates(need_params=need_params)
    NG_P, ng_why, visible = n_gpu_gate(mode, _modes.N_GPU_DEFAULT if n_gpu is None else n_gpu)
    if ng_why:
        why.append(ng_why)
    tree_ok = tree_present()
    R = (
        _modes.resolve(mode)
        if tree_ok
        else {
            "lever_set": None,
            "levers": (),
            "dtk": None,
            "big": None,
            "package_levers": (),
            "padding": None,
            "levers_off": (),
        }
    )
    pad_why = padding_gate(R.get("padding"))
    if pad_why:
        why.append(pad_why)
    P = pins() if tree_ok else {"upstream": {}}
    rep = {
        "active": not why,
        "mode": mode,
        "lever_set": R["lever_set"],
        "levers": list(R["levers"]),
        "levers_label": _modes.levers_label(R["levers"]),
        "dtk": R["dtk"],
        "package_levers": list(R.get("package_levers") or ()),
        "padding": R.get("padding"),
        "big": R.get("big"),
        "levers_off": list(R.get("levers_off") or ()),
        "kit": kit_home(),
        "dtk_dir": dtk_home(),
        "torch_python": torch_python(),
        "jax_python": jax_python(),
        "jax_repo": jax_repo(),
        "params_dir": params_dir(),
        "cache_root": cache_root(),
        "gpu_target": gpu_target(),
        "upstream": P["upstream"].get("commit"),
        "n_gpu": NG_P,
        "sharding": dict(n_gpu_fields(NG_P)).get("sharding") if (NG_P >= 1 and not ng_why) else None,
        "visible_gpus": visible,
        "package_version": _version(),
        "reason": "; ".join(why) if why else None,
        "weights": None,
        "weights_word": None,
        "weights_digest": None,
    }
    if not why and need_params:
        rep["weights"] = weights_record(checkpoint_path(), refresh=refresh_weights)
        rep["weights_word"] = weights_word(rep["weights"])
        rep["weights_digest"] = weights_digest_token(rep["weights"])
    _STATE["report"] = rep
    if not quiet:
        emit(activation_line(rep))
    if rep["weights"]:
        warn_unpinned(rep["weights"])
    return rep


def warn_unpinned(rec: dict) -> None:
    """Print a notice once per checkpoint if it is unpinned or its hash was cached."""
    wl = weights_line(rec)
    if wl and rec["sha256"] not in _WARNED:
        _WARNED.add(rec["sha256"])
        emit(wl)


def check(mode: Optional[str] = None, n_gpu=None) -> dict:
    # Rehash the checkpoint and update its cached hash.
    return activate(mode, quiet=True, n_gpu=n_gpu, refresh_weights=True)


def status() -> Optional[dict]:
    return _STATE["report"]


def _version() -> str:
    from . import __version__

    return __version__
