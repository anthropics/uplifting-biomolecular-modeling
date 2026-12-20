"""Locate the Protenix kit, check its installation and weights, and parse optimization specs."""

from __future__ import annotations

import ast
import fnmatch
import hashlib
import os
import re
import sys
from pathlib import Path
from typing import List, Optional, Tuple

from opt_core import gates as G
from opt_core import home as H

ENV_KIT = "PROTENIX_V1_OPT_KIT"
ENV_TREE = "MODEL_OPT"
KIT_DIRNAME = "protenix_addon"
KIT_SYS_PATHS = ("lib", os.path.join("lib", "graphs_src"), "ptxfpf")
LEVERS_RELPATH = os.path.join("ptxfpf", "levers_ptx1.py")
LEVERS_MODULE = "levers_ptx1"
TRIATTN_FLOOR_ENV = "PTX_TRIATTN_MIN_TOKENS"
DETPATCH_RELPATHS = (
    os.path.join("lib", "detpatch", "det_segment_reduce.py"),
    os.path.join("lib", "detpatch", "scatter_utils.py"),
)
REQUIRED_RELPATHS = (LEVERS_RELPATH,) + DETPATCH_RELPATHS


def opt_home() -> str:
    return H.opt_home(__file__, env_tree=ENV_TREE, levels=2)


def tree_home() -> str:
    return H.tree_home(__file__, env_tree=ENV_TREE, levels=2)


def kit_home() -> str:
    env = os.environ.get(ENV_KIT)
    return os.path.abspath(env) if env else os.path.join(opt_home(), "forward", KIT_DIRNAME)


def kit_sys_paths(kit: Optional[str] = None) -> List[str]:
    kit = kit or kit_home()
    return [os.path.join(kit, p) for p in KIT_SYS_PATHS]


sha256_file = G.sha256_file

_IGNORED_DIRS = (
    "__pycache__", "*.egg-info", ".venv", ".pytest_cache", ".ruff_cache", ".mypy_cache", ".ipynb_checkpoints",
    ".idea", ".vscode", ".git",
)
_IGNORED_FILES = ("*.py[cod]", ".python-version", ".env", ".env.*", "*.pem", "*.key", ".DS_Store")


def _ignored_dir(name: str) -> bool:
    return any(fnmatch.fnmatchcase(name, p) for p in _IGNORED_DIRS + _IGNORED_FILES)


def _ignored_file(name: str) -> bool:
    return any(fnmatch.fnmatchcase(name, p) for p in _IGNORED_FILES)


MODEL_SHA256 = "7fbe3b8b8595507d9d909eb0b3ad76ca2001182ce6b442c4c135b5181efc5e3c"


def model_edited() -> bool:
    """Return whether the imported Protenix's model sources differ from the pinned release."""
    if not (file := getattr(sys.modules.get("protenix.metrics.clash"), "__file__", None)) or not os.path.isfile(file):
        return False
    files = [*sorted(Path(file).parents[1].glob("model/**/*.py")), Path(file)]
    # Skip editor backup and lock files.
    sources = (f.read_bytes() for f in files if f.stem.isidentifier() and os.access(f, os.R_OK))
    return hashlib.sha256(b"".join(sources)).hexdigest() != MODEL_SHA256


RUNNER_SHA256 = "692cea5be018e5e89c155b5558a0a5632d91e3cfd1f533b57ce41d9f22f1254d"


# Matches the names of upstream's classes and functions that the optimizations may skip, except small helpers.
_REPLACED = (
    "[Aa]ttention|Transition|Transformer|Triangle|Norm|Linear|TemplateEmbedder|Clash|DiffusionModule"
    "|DiffusionConditioning|dense_trunk|_attn|triangular|compute_full|^calculate_(?!norm|vdw)|logits_to_score"
)
# The same, for names that only some modes skip.
_REPLACED_BY = {
    **dict.fromkeys(("sg", "hoist"), "sample_diffusion$|augmentation"),
    "opm_fused": "OuterProduct",
    "pwa_fused": "WeightedAveraging",
}


def replaced_code_edited(levers) -> bool:
    """Return whether an edit, other than of comments, changed code that the optimizations may skip."""
    import zipfile

    replaced = "|".join([_REPLACED, *(names for lever, names in _REPLACED_BY.items() if lever in levers)])

    def meanings(source: bytes) -> set:
        tree, found = ast.parse(source), {}
        for node in ast.walk(tree):
            if isinstance(node, (ast.ClassDef, ast.FunctionDef)) and ast.get_docstring(node):
                del node.body[0]
        for node in tree.body:
            if isinstance(node, ast.ImportFrom):
                found |= {x.asname or x.name: f"{node.module} {x.name}" for x in node.names}
            else:  # An assignment to `Name.attribute` changes `Name` too.
                name = ast.unparse(node.targets[0]) if isinstance(node, ast.Assign) else getattr(node, "name", "")
                found[name] = found.get(name := str(name).partition(".")[0], "") + ast.dump(node)
        return {(name, meaning) for name, meaning in found.items() if re.search(replaced, name)}

    try:
        if not model_edited():
            return False
        root = Path(sys.modules["protenix.metrics.clash"].__file__).parents[2]
        # No mode's kernels can pass gradients back through the denoiser, as guidance may need.
        if re.search(rb"(requires|enable)_grad", (root / "protenix/model/generator.py").read_bytes()):
            return True
        with zipfile.ZipFile(max(Path(tree_home(), "stock").glob("protenix-*.whl"))) as wheel:
            return any(
                meanings(wheel.read(name)) - meanings((root / name).read_bytes())
                for name in [*fnmatch.filter(wheel.namelist(), "protenix/model/*.py"), "protenix/metrics/clash.py"]
                if not name.endswith("/loss.py") and "/tri_attention/" not in name
            )
    except Exception:  # If the files can't be compared, assume that such code was edited.
        return True


def runner_edited() -> bool:
    """Return whether the imported Protenix runner sources differ from the pinned release."""
    if not (file := getattr(sys.modules.get("runner.inference"), "__file__", None)) or not os.path.isfile(file):
        return False
    files = (Path(file), Path(file).with_name("batch_inference.py"))
    return hashlib.sha256(b"".join(f.read_bytes() for f in files if os.access(f, os.R_OK))).hexdigest() != RUNNER_SHA256


def tree_files(root: str) -> list:
    """Return the sorted relative paths of kit files under `root`."""
    out = []
    for d, dns, fns in os.walk(root):
        dns[:] = sorted(x for x in dns if not _ignored_dir(x))
        out += [os.path.relpath(os.path.join(d, f), root) for f in fns if not _ignored_file(f)]
    return sorted(out)


def autoload_pth_source() -> str:
    import glob as _glob

    pths = sorted(_glob.glob(os.path.join(opt_home(), "*_autoload.pth")))
    if len(pths) != 1:
        raise RuntimeError(f"expected exactly one *_autoload.pth under {opt_home()}, found {pths}")
    return pths[0]


class AutoloadHookError(RuntimeError):
    """Raised when the autoload hook is not active in a fresh interpreter.

    Without the hook, `PROTENIX_V1_OPT=<mode> protenix pred` would silently run upstream.
    """


HOOK_MODULE = "protenix_v1_opt._autoload"


def autoload_hook_probe() -> dict:
    """Report whether a fresh interpreter imports the autoload hook at startup.

    The interpreter runs without -I so that user site-packages load as usual.
    """
    import json as _json
    import subprocess as _sp

    code = (
        "import sys, site, json; print(json.dumps({'live': %r in sys.modules, 'site': list(site.getsitepackages()), "
        "'user_site': site.getusersitepackages(), 'user_enabled': bool(site.ENABLE_USER_SITE), 'prefix': sys.prefix}))"
        % HOOK_MODULE
    )
    env = {k: v for k, v in os.environ.items() if k != "PROTENIX_V1_OPT"}
    r = _sp.run([sys.executable, "-c", code], capture_output=True, text=True, env=env)
    if r.returncode != 0:
        raise AutoloadHookError(
            f"autoload: Python startup check ({sys.executable}) failed with exit code {r.returncode}: "
            f"{r.stderr.strip()[-300:]}"
        )
    return _json.loads(r.stdout.strip().splitlines()[-1])


def autoload_hook_diagnostic(probe: dict) -> str:
    """Explain why the autoload hook is not active."""
    src = autoload_pth_source()
    name = os.path.basename(src)
    want = open(src, "rb").read()
    user_site = probe.get("user_site")
    user_enabled = bool(probe.get("user_enabled"))
    searched = [d for d in list(probe.get("site") or []) if d] + ([user_site] if user_enabled and user_site else [])
    in_site = [os.path.join(d, name) for d in searched if os.path.isfile(os.path.join(d, name))]
    stale = [h for h in in_site if open(h, "rb").read() != want]
    if stale:
        return f"{', '.join(stale)} is out of date (differs from {src}). Reinstall with `run.sh install`."
    if in_site:
        return (
            f"{', '.join(in_site)} is installed but failed to import {HOOK_MODULE}. Run `python -c pass` to see the "
            "error, then reinstall with `run.sh install`."
        )
    if user_site and not user_enabled and os.path.isfile(os.path.join(user_site, name)):
        return (
            f"{os.path.join(user_site, name)} is in the user site directory, which is disabled (isolated venv, -s or "
            "PYTHONNOUSERSITE). Install into this interpreter's site-packages with `run.sh install`."
        )
    beside = []
    for d in [x for x in (os.environ.get("PYTHONPATH") or "").split(os.pathsep) if x] + [x for x in sys.path if x]:
        cand = os.path.join(d, name)
        if (
            os.path.isfile(cand)
            and cand not in beside
            and d not in searched
            and os.path.realpath(cand) != os.path.realpath(src)
        ):
            beside.append(cand)
    if beside:
        return (
            f"{', '.join(beside)} is not in a site-packages directory, so Python ignores it. "
            "Install with `run.sh install`."
        )
    return (
        "Autoload .pth file not found in site-packages "
        f"({', '.join(searched) or '-'}{'; user site ' + user_site if user_site else ''}). Install the package into "
        f"this environment ({probe.get('prefix') or sys.prefix}) with `run.sh install` (pip install -e "
        f"{os.path.join(tree_home(), '..', 'common', 'opt_core')} -e {opt_home()})."
    )


def autoload_hook_check() -> dict:
    """Raise AutoloadHookError unless the autoload hook is active."""
    probe = autoload_hook_probe()
    if not probe.get("live"):
        raise AutoloadHookError(
            f"autoload: {HOOK_MODULE} is not loaded when {sys.executable} starts, so `PROTENIX_V1_OPT=<mode> protenix "
            f"pred` would run without optimizations. {autoload_hook_diagnostic(probe)}"
        )
    return probe


def autoload_hook_main() -> None:
    from . import report as R

    try:
        autoload_hook_check()
    except AutoloadHookError as e:
        R.log(R.not_active_line(str(e)))
        sys.exit(R.EXIT_NOT_ACTIVE)


def stock_url_module() -> str:
    """Return the path of upstream's download-URL module without importing it."""
    import importlib.metadata
    from . import stack as S

    st = S.pins()["stock"]
    rel = st["data_urls_module"].split(" ")[0]
    return str(importlib.metadata.distribution(st["package"]).locate_file(rel))


class FrozenWeightsError(RuntimeError):
    """Raised when the weights root or upstream package is missing or incomplete."""


NOT_PINNED_WORDS = "NOT PINNED: these are not the expected weights, so the kit's accuracy and speed claims do not apply"
_DIGESTS: dict = {}
DIGEST_MEMO_ENV = "TRITON_CACHE_DIR"
# Default to a per-user directory for cached checkpoint hashes, not a shared temp directory.
DIGEST_MEMO_DEFAULT = os.path.join(os.path.expanduser("~"), ".cache", "protenix_v1_opt")
WEIGHTS_MEMO_ENV = "PROTENIX_V1_OPT_WEIGHTS_MEMO"
_ANNOUNCED: set = set()


def _stock_option(args, opt):
    """Return the last value of option `opt` in `args`, or None."""
    val = None
    for j, a in enumerate(args):
        if a == opt and j + 1 < len(args):
            val = args[j + 1]
        elif a.startswith(opt + "="):
            val = a.split("=", 1)[1]
    return val


def stock_model_name(argv=None) -> str:
    """Return the model name from `--model_name` or `-n`, or upstream's default."""
    from . import stack as S
    from .remote_msa import _option

    args = list(sys.argv[1:] if argv is None else argv)
    short = ("-n",) if argv is not None or args[:1] == ["pred"] else ()  # The user's own code may use -n differently.
    return _option(args, ("--model_name", *short), None) or S.pins()["stock"]["model_name"]


def stock_checkpoint(root: str, argv=None) -> str:
    """Return the checkpoint path that upstream would load for the given arguments.

    Follows runner/inference.py:338 and configs/configs_inference.py:23-29.
    """
    from . import stack as S

    args = list(sys.argv[1:] if argv is None else argv)
    ckdir = _stock_option(args, "--load_checkpoint_dir") or os.path.join(
        root, os.path.dirname(S.pins()["stock"]["checkpoint"])
    )
    return os.path.join(ckdir, f"{stock_model_name(argv)}.pt")


def digest_memo_dir() -> str:
    return os.environ.get(WEIGHTS_MEMO_ENV) or os.environ.get(DIGEST_MEMO_ENV) or DIGEST_MEMO_DEFAULT


def _launcher_digest(path: str, refresh: bool) -> Tuple[str, Optional[str]]:
    import tempfile
    from . import digest_memo as DM
    from . import report as R

    memo_dir = digest_memo_dir()
    computed = {}

    def hasher(p):
        if "sha256" not in computed:
            computed["sha256"] = sha256_file(p)
        return computed["sha256"]

    try:
        return DM.digest(path, memo_dir, refresh=refresh, hasher=hasher)
    except OSError as e:
        if "sha256" not in computed:  # The error came from reading the checkpoint.
            raise
        private = tempfile.mkdtemp(prefix="protenix_v1_opt_weights_memo_")
        got = DM.digest(path, private, refresh=True, hasher=hasher)
        os.environ[WEIGHTS_MEMO_ENV] = private  # Multi-GPU worker processes inherit this cache directory.
        R.log(
            f"{R.PREFIX} Cannot write the weights checksum cache at {memo_dir} ({e.__class__.__name__}: "
            f"{e.strerror or e}). Using {private} ({WEIGHTS_MEMO_ENV}) instead."
        )
        return got


def checkpoint_digest(path: str, refresh: bool = False) -> Tuple[str, Optional[str]]:
    """Return (sha256, cached_utc) for a checkpoint, using the on-disk hash cache."""
    from opt_core.mem.rowpair import launch as L
    from . import digest_memo as DM

    key = DM.stat_key(path)
    if refresh or key not in _DIGESTS:
        _DIGESTS[key] = (
            DM.rank_digest(path, digest_memo_dir()) if L.world_size() > 1 else _launcher_digest(path, refresh)
        )
    return _DIGESTS[key]


def weights_line(w: dict) -> str:
    from . import digest_memo as DM

    line = (
        f"weights={w['weights']} sha256={w['sha256'][:12]} (pinned)"
        if w["pinned"]
        else f"weights sha256={w['sha256'][:12]} {NOT_PINNED_WORDS}"
    )
    return DM.word(line, w.get("cached_utc"))


def frozen_weights_check(root: Optional[str] = None, argv=None, announce: bool = True, refresh: bool = False) -> dict:
    """Check the weights root, checkpoint and data caches, and hash the checkpoint.

    Missing files raise FrozenWeightsError, since upstream would download them at startup.
    """
    import importlib.metadata
    import importlib.util
    from . import stack as S

    st = S.pins()["stock"]
    root = root if root is not None else os.environ.get(st["root_env"])
    if not root or not os.path.isdir(root):
        raise FrozenWeightsError(
            f"{st['root_env']}={root!r} is not a directory, so Protenix would download the weights at startup. "
            "Mount the expected weights"
        )
    name = stock_model_name(argv)
    ckpt = stock_checkpoint(root, argv)
    if not os.path.isfile(ckpt):
        raise FrozenWeightsError(
            f"{ckpt} not found, so Protenix would download the checkpoint at startup. Mount the expected weights"
        )
    have = os.path.getsize(ckpt)
    try:
        url_py = stock_url_module()
    except importlib.metadata.PackageNotFoundError:
        raise FrozenWeightsError(
            f"package {st['package']} is not installed in this Python environment. Install the "
            "required library versions"
        )
    if not os.path.isfile(url_py):
        raise FrozenWeightsError(
            f"the installed {st['package']} does not contain {url_py}, so it is not the expected Protenix version"
        )
    mod_spec = importlib.util.spec_from_file_location("protenix_dependency_url", url_py)
    mod = importlib.util.module_from_spec(mod_spec)
    mod_spec.loader.exec_module(mod)
    caches = {}
    for cache_name in st["data_files"]:
        if cache_name not in mod.URL:  # Skip the optional template caches.
            continue
        # Cache path follows configs/configs_data.py:251-258.
        path = os.path.join(root, "common", os.path.basename(mod.URL[cache_name]))
        if not os.path.isfile(path) or os.path.getsize(path) == 0:
            raise FrozenWeightsError(
                f"{path} ({cache_name}) not found, so Protenix would download it at startup. Mount the expected weights"
            )
        caches[cache_name] = path
    digest, cached_utc = checkpoint_digest(ckpt, refresh=refresh)
    w = {
        "root": root,
        "checkpoint": ckpt,
        "checkpoint_bytes": have,
        "weights": name,
        "sha256": digest,
        "cached_utc": cached_utc,
        "pinned": digest == st["checkpoint_sha256"] and name == st["model_name"],
        "caches": caches,
    }
    if announce and digest not in _ANNOUNCED:
        from . import report as R

        _ANNOUNCED.add(digest)
        if not w["pinned"] or os.environ.get("MODEL_OPT_VERBOSE") == "1":
            R.log(f"{R.PREFIX} {weights_line(w)}")
    return w


def frozen_weights_main() -> None:
    """Run the weights check, and exit with an error if it fails."""
    import sys as _sys
    from . import report as R

    try:
        frozen_weights_check()
    except FrozenWeightsError as e:
        R.log(R.not_active_line(f"model weights check failed: {e}"))
        _sys.exit(R.EXIT_NOT_ACTIVE)


def check_files(kit: Optional[str] = None) -> dict:
    kit = kit or kit_home()
    missing = [rel for rel in REQUIRED_RELPATHS if not os.path.isfile(os.path.join(kit, rel))]
    return {"ok": not missing, "required": len(REQUIRED_RELPATHS), "missing": missing, "files": len(tree_files(kit))}


def levers_file(kit: Optional[str] = None) -> str:
    return os.path.join(kit or kit_home(), LEVERS_RELPATH)


def _levers_module(kit: Optional[str] = None) -> ast.Module:
    with open(levers_file(kit), "r", encoding="utf-8") as fh:
        return ast.parse(fh.read(), filename=levers_file(kit))


def _apply_function(kit: Optional[str] = None, tree: Optional[ast.Module] = None) -> ast.FunctionDef:
    tree = tree if tree is not None else _levers_module(kit)
    for node in tree.body:
        if isinstance(node, ast.FunctionDef) and node.name == "apply":
            return node
    raise RuntimeError(f"{levers_file(kit)}: no top-level `apply`")


def lever_grammar(kit: Optional[str] = None) -> Tuple[Tuple[str, ...], Tuple[str, ...]]:
    """Return (trimul options, optimization names) parsed from `levers_ptx1.py`."""
    tree = _levers_module(kit)
    fn = _apply_function(kit, tree)
    trimul: Optional[Tuple[str, ...]] = None
    levers: Optional[Tuple[str, ...]] = None
    for node in ast.walk(fn):
        if isinstance(node, ast.Compare) and trimul is None and len(node.ops) == 1 and isinstance(node.ops[0], ast.In):
            rhs = node.comparators[0]
            if (
                isinstance(rhs, ast.Tuple)
                and rhs.elts
                and all(isinstance(e, ast.Constant) and isinstance(e.value, str) for e in rhs.elts)
            ):
                trimul = tuple(e.value for e in rhs.elts)
    for node in tree.body:
        if (
            isinstance(node, ast.Assign)
            and any(isinstance(t, ast.Name) and t.id == "LEVER_NAMES" for t in node.targets)
            and isinstance(node.value, ast.Tuple)
            and node.value.elts
            and all(isinstance(e, ast.Constant) and isinstance(e.value, str) for e in node.value.elts)
        ):
            levers = tuple(e.value for e in node.value.elts)
    if trimul is None or levers is None:
        raise RuntimeError(
            f"{levers_file(kit)}: expected a literal tuple of trimul options in apply() and a literal `LEVER_NAMES = "
            "(...)` tuple in the module"
        )
    return trimul, levers


def parse_arm(arm: str, kit: Optional[str] = None) -> Tuple[str, Tuple[str, ...]]:
    """Parse a spec `<trimul>[+name...]` into (trimul, optimization names), or raise ValueError."""
    trimul_opts, lever_opts = lever_grammar(kit)
    parts = [p for p in arm.replace(",", "+").split("+") if p]
    if not parts or parts[0] not in trimul_opts:
        raise ValueError(f"invalid configuration {arm!r}: the first element must be one of {trimul_opts}")
    levers = tuple(parts[1:])
    unknown = sorted(set(levers) - set(lever_opts))
    if unknown:
        raise ValueError(
            f"invalid configuration {arm!r}: unknown optimizations {unknown}. Supported: {sorted(lever_opts)}"
        )
    if len(set(levers)) != len(levers):
        raise ValueError(f"invalid configuration {arm!r}: an optimization is repeated")
    return parts[0], levers
