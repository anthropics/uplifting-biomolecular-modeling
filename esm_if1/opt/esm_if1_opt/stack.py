"""Locate upstream's code and weights, probe installed libraries and the GPU, and build child environments."""

from __future__ import annotations

import atexit
import hashlib
import importlib.util
import os
import re
import shutil
import sys
import tempfile
from pathlib import Path
from typing import Mapping, Optional

from opt_core import gates, home

from . import ActivationError, __version__, modes
from .lines import PREFIX

UPSTREAM_REPO = "https://github.com/facebookresearch/esm"
UPSTREAM_COMMIT = "2b369911bb5b4b0dda914521b9475cad1656b2ac"
FAIR_ESM_VERSION = "2.0.1"
ARCHIVE = "stock/fair-esm-2b369911.tar.gz"
SCRIPT_REL = os.path.join("stock", "src", "examples", "inverse_folding", "sample_sequences.py")
SCRIPT_REST_SHA256 = "ba35ee5b399a18c467c51ac4c9e6cf706bb6a63e7b888e150a89d32128f1881b"  # With ? for each default.
SCRIPT_SHA256 = "a0cfa02d9908cd8191f75ec768bfd9b9e2f341052fa7423f77c4e0318c4998b7"
MODEL_NAME = "esm_if1_gvp4_t16_142M_UR50"
WEIGHTS_FILE = MODEL_NAME + ".pt"
WEIGHTS_ENDS_SHA256 = "cdd95c8d975ecfad37825e08bb0e0cee3c0f3603107bbc49526fe2e3ec2cb244"
WEIGHTS_BYTES = 1700450121
WEIGHTS_SHA256 = "be4ba36edec22a9bfaa4946ff6b2815f1f19d8a3d7e0eada8b796d5a0eae9fd4"  # Printed by `check`, not enforced.
ENV_WEIGHTS = "ESM_IF1_WEIGHTS"
ENV_STATE = "MODEL_OPT_STATE"
ENV_TARGET_GPU = "MODEL_OPT_TARGET_GPU"
INTERPRETER_ENV = ("PYTHONSAFEPATH",)  # Not passed to the upstream child process.
TIMING_ENV = "ESM_IF1_TIMING_JSONL"  # Must match lines.TIMING_ENV.
# Variables with these prefixes are removed from the upstream child's environment.
MUST_BE_ABSENT_PREFIXES = (modes.ENV_MODE, "ESM_IF1_KIT", "TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD")
_REPORT: Optional[dict] = None


def tree_home() -> str:
    # Ignore MODEL_OPT unless it points at this kit.
    ours = os.path.isdir(os.environ.get("MODEL_OPT", "") + "/opt/esm_if1_opt")
    return home.tree_home(__file__, require=(SCRIPT_REL, "opt"), environ=None if ours else {})


def stock_script() -> str:
    """Return the path of upstream's example script, which `--mode off` runs."""
    return os.path.join(tree_home(), SCRIPT_REL)


def script_defaults(script: str) -> dict:
    """Return the four defaults in upstream's script, or nothing if any other part of it was edited."""
    literal_default = rb"""(?<=default=)(None|-?[\d.]+(?:e-?\d+)?|'[^'\\]*'|"[^"\\]*")(?=,\n)"""
    parts = re.split(literal_default, Path(script).read_bytes())
    if hashlib.sha256(b"?".join(parts[::2])).hexdigest() != SCRIPT_REST_SHA256:
        return {}
    values = (None if part == b"None" else os.fsdecode(part).strip("'\"") for part in parts[1::2])
    return dict(zip(("chain", "temperature", "outpath", "num_samples"), values))


def followed(path: Optional[str]) -> Optional[str]:
    """Resolve paths like 'symlink/../file', which os.path.abspath gets wrong."""
    return (
        os.path.join(os.path.realpath(os.path.dirname(path)), os.path.basename(path))
        if path and ".." in path.split(os.sep)
        else path
    )


def absolute(path: str) -> str:
    """Make a path absolute without resolving '..', unlike os.path.abspath."""
    return str(Path(path).absolute())


def detour(path: str) -> Optional[str]:
    """Return an error message if `path` resolves through a procfs mount or is too long.

    `path` must be absolute.
    """
    here, parts, links = "/", path.split("/"), 0
    while parts and links <= 40:  # Linux follows at most 40 symlinks.
        here = os.path.normpath(os.path.join(here, parts.pop(0)))
        if here == "/proc" or os.path.islink(here + "/thread-self") or len(os.fsencode(here)) >= 4096:
            return (
                f"cannot check {path} because the path goes through unusual links. Use a direct "
                "path, or a copy of the file."
            )
        if os.path.islink(here):
            here, parts, links = (
                "/",
                os.path.join(os.path.dirname(here), os.readlink(here)).split("/") + parts,
                links + 1,
            )
    return None


def state_dir(environ: Optional[Mapping[str, str]] = None) -> str:
    env = os.environ if environ is None else environ
    return absolute(env.get(ENV_STATE) or os.path.join(os.path.expanduser("~"), ".cache", "esm_if1_opt"))


def looks_official(path: str) -> bool:
    """Check a checkpoint by its size, its pickle and its zip index, which has each tensor's checksum."""
    try:
        with open(path, "rb") as f:
            head = f.read(2**18)
            return (
                f.seek(-(2**18), os.SEEK_END) == WEIGHTS_BYTES - 2**18
                and hashlib.sha256(head + f.read()).hexdigest() == WEIGHTS_ENDS_SHA256
            )
    except OSError:
        return False


def torch_home(environ: Optional[Mapping[str, str]] = None) -> str:
    """Return the absolute torch.hub cache root, passed to children as `TORCH_HOME`."""
    env = os.environ if environ is None else environ
    stocks = absolute(
        os.path.expanduser(env.get("TORCH_HOME") or os.path.join(env.get("XDG_CACHE_HOME") or "~/.cache", "torch"))
    )
    first = os.path.join(state_dir(env), "torch_home")
    other_kits = (Path(stocks).parent / "caliby_opt", Path(os.path.expanduser("~/.cache/complexa_opt")))
    if Path(first).parent in other_kits and not os.path.isfile(hub_entry(first)):
        return torch_home({**env, ENV_STATE: ""})  # Those kits' configs leave this variable set in the shell.
    if (
        env.get("TORCH_HOME")
        or os.path.isfile(hub_entry(stocks))
        or not (env.get(ENV_STATE) or os.path.isfile(hub_entry(first)))
    ):
        return stocks
    # Ignore a symlinked checkpoint in the kit's cache unless it is the official one.
    entry = hub_entry(first)
    return stocks if os.path.islink(entry) and os.path.isfile(entry) and not looks_official(entry) else first


def hub_entry(th: Optional[str] = None) -> str:
    return os.path.join(th or torch_home(), "hub", "checkpoints", WEIGHTS_FILE)


def weights_env() -> Optional[str]:
    v = os.environ.get(ENV_WEIGHTS)
    return absolute(v) if v else None


def refusal() -> Optional[str]:
    if weights_env() and not os.path.isfile(weights_env()):
        return (
            f"{ENV_WEIGHTS} is set to {weights_env()}, which is not a file. Correct the path, fetch the file with "
            "'bash run.sh install --weights DIR', or unset the variable"
        )
    return None


def warn_of_download():
    if not weights_env() and not os.path.isfile(hub_entry()):
        print(
            f"{PREFIX} WARNING: {ENV_WEIGHTS} is not set and {hub_entry()} does not exist, so the design command will "
            "download the checkpoint (1.7 GB). If you already have it (for example, from 'run.sh install "
            f"--weights'), set {ENV_WEIGHTS} to its path.",
            file=sys.stderr,
        )


def others_control(folder: Path) -> bool:
    """Return whether another user could replace an entry in `folder`."""
    info = folder.lstat()
    if 0 < info.st_mode & 0o1022 < 0o1000:  # Group- or world-writable, and not sticky.
        return True
    return info.st_uid not in (0, 65534, os.geteuid())  # Rootless containers show root as 65534 (nobody).


def temp_root(*candidates: str) -> Optional[str]:
    """Return a writable folder where other users can't replace subfolders, preferring TMPDIR.

    Return None, after a warning, if no candidate qualifies.
    """
    for candidate in candidates or (tempfile.gettempdir(), "/tmp", "/var/tmp", os.path.expanduser("~")):
        folder = Path(os.path.realpath(candidate))
        if os.access(folder, os.W_OK) and not any(others_control(p) for p in (folder, *folder.parents) if p.name):
            return str(folder)
    print(
        f"{PREFIX} WARNING: other users could replace this run's temporary files. Set TMPDIR to a private folder.",
        file=sys.stderr,
    )
    return None


def stage_torch_home() -> dict:
    """Return a dict describing the weights, whose `torch_home` is the children's `TORCH_HOME`.

    If `ESM_IF1_WEIGHTS` is set, link it into a private temporary cache that no other run can read
    or change.
    """
    src, entry = weights_env(), hub_entry()
    if not src:
        if os.path.isfile(entry) and not looks_official(entry):
            print(
                f"{PREFIX} WARNING: loading {os.path.realpath(entry)}, which is not the official ESM-IF1 "
                f"checkpoint. If this is not what you want, set {ENV_WEIGHTS} to the checkpoint to use, or move "
                f"{entry} out of the cache.",
                file=sys.stderr,
            )
        return {
            "file": WEIGHTS_FILE,
            "torch_home": torch_home(),
            "hub_entry": "present" if os.path.isfile(entry) else "absent",
            "source": os.path.realpath(entry) if os.path.isfile(entry) and os.path.islink(entry) else "torch.hub",
        }
    if not looks_official(src):
        print(f"{PREFIX} NOTE: {src} is not the official ESM-IF1 checkpoint.", file=sys.stderr)
    try:
        th = os.path.abspath(tempfile.mkdtemp(prefix="esm_if1_opt-", dir=temp_root()))
    except OSError:
        os.makedirs(torch_home(), exist_ok=True)
        th = tempfile.mkdtemp(prefix="esm_if1_opt-", dir=temp_root(torch_home()) or torch_home())
    atexit.register(shutil.rmtree, th, ignore_errors=True)
    os.makedirs(os.path.dirname(hub_entry(th)))
    os.symlink(src, hub_entry(th))
    return {"file": WEIGHTS_FILE, "torch_home": th, "source": f"{ENV_WEIGHTS}={src}", "hub_entry": "linked"}


def cache_word(th: str) -> str:
    """Report whether the torch.hub cache still links to the `ESM_IF1_WEIGHTS` file."""
    src = weights_env()
    if not src or not os.path.isfile(src):
        return "na"
    entry = hub_entry(th)
    return "hit" if os.path.exists(entry) and os.path.realpath(entry) == os.path.realpath(src) else "miss"


def gpu() -> dict:
    return gates.nvidia_smi_probe(keys=("name", "cc", "memory_mib", "probe"))


def target_match(g: Optional[Mapping] = None) -> dict:
    target = os.environ.get(ENV_TARGET_GPU) or None
    if not target:
        return {"target": None, "match": None, "reason": None}
    gate = gates.gpu_class_check(g if g is not None else gpu(), target)
    return {"target": target, "match": gate.details["match"], "reason": gate.reason}


def stack_key() -> str:
    v = gates.dist_version("torch")
    if not v:
        return "unknown"
    base, _, local = v.partition("+")
    return f"torch{base}-{local or 'cpu'}"


def esm_version() -> Optional[str]:
    return gates.dist_version("fair-esm") or (
        "unknown" if any(os.path.isdir(Path(folder, "esm", "inverse_folding")) for folder in sys.path) else None
    )


def known_problem(g: Mapping) -> Optional[str]:
    """Return why a run would fail with these packages or the GPU `g`, if that shows without importing them."""
    for name in ("torch_geometric", "biotite", "scipy"):
        if not importlib.util.find_spec(name):
            return f"{name} is missing from this Python environment. See README.md for setup instructions"
    version = gates.dist_version("torch")
    too_new = re.match(r"\d\d\.", g["cc"] or "") and os.environ.get("CUDA_VISIBLE_DEVICES") not in ("", "-1")
    if too_new and re.fullmatch(r"(1\.\d+|2\.[0-6])\.\d+(\+cu(11\d|12[0-6]))?", version):
        return f"torch {version} doesn't support this GPU, so the design command only works with --nogpu"
    return None


def facts() -> dict:
    w = weights_env()
    entry = hub_entry()
    # A file named in `ESM_IF1_WEIGHTS` is used instead of the cached one.
    return {
        "upstream": {
            "repo": UPSTREAM_REPO,
            "commit": UPSTREAM_COMMIT,
            "distribution": "fair-esm",
            "version": FAIR_ESM_VERSION,
            "archive": ARCHIVE,
            "installed": esm_version(),
        },
        "script": SCRIPT_REL,
        "torch": gates.dist_version("torch"),
        "stack_key": stack_key(),
        "weights": {
            "file": WEIGHTS_FILE,
            "env": w,
            "env_is_file": bool(w and os.path.isfile(w)),
            "hub_entry": entry,
            "hub_entry_present": not w and os.path.isfile(entry),
            "torch_home": torch_home(),
        },
    }


def enable(mode: Optional[str] = None, environ=None) -> dict:
    """Resolve `mode` and return its activation report."""
    global _REPORT
    try:
        m = modes.resolve(mode, environ)
    except modes.ModeError as e:
        raise ActivationError(str(e)) from None
    if _REPORT is not None and _REPORT.get("mode") != m:
        raise ActivationError(
            f"cannot switch to mode '{m}' because this process already uses mode '{_REPORT['mode']}'. Start a "
            "new process to change modes"
        )
    missing = ["fair-esm"] * (not esm_version()) + ["torch"] * (not gates.dist_version("torch"))
    if missing:
        raise ActivationError(
            f"could not find {' or '.join(missing)} in this Python environment ({sys.executable}). See "
            "README.md for setup instructions"
        )
    levers = list(modes.levers(m))
    rep = {
        "mode": m,
        "route": modes.route_of(m),
        "active": bool(levers),
        "package_version": __version__,
        "levers": levers,
        "levers_applied": list(levers),
        "partial": [],
        "reason": f"mode {m}: {modes.WORDS[m]}",
    }
    _REPORT = rep
    return dict(rep)


def with_absolute_pythonpath(env: dict) -> dict:
    """Make PYTHONPATH entries absolute, because the child starts in another directory."""
    if env.get("PYTHONPATH"):
        entries = [os.path.abspath(entry) for entry in env["PYTHONPATH"].split(os.pathsep)]
        env["PYTHONPATH"] = os.pathsep.join(entry for entry in entries if os.pathsep not in entry)
        for entry in entries:
            if os.pathsep in entry:
                print(
                    f"{PREFIX} WARNING: {entry} is left out of PYTHONPATH because its path has a ':'. To use the code "
                    "in it, rename the directory.",
                    file=sys.stderr,
                )
    return env


def kit_env(out_dir: str, base: Optional[Mapping[str, str]] = None) -> dict:
    """Return the environment for the `fast` child process."""
    env = dict(os.environ if base is None else base)
    env.pop("PYTHONSAFEPATH", None)  # The child runs in the kit's directory and may import from it.
    env["TORCH_HOME"] = torch_home(env)
    env[TIMING_ENV] = os.path.join(os.path.abspath(out_dir), "timing.jsonl")
    env["PYTHONDONTWRITEBYTECODE"] = "1"
    return with_absolute_pythonpath(env)


def stock_env(out_dir: str, base: Optional[Mapping[str, str]] = None) -> tuple:
    """Return the upstream child's environment and the names removed from it.

    PYTHONPATH is inherited because the child runs as a module of this package.
    """
    from opt_core import stock_proof

    env, names = stock_proof.strip_env(os.environ if base is None else base, MUST_BE_ABSENT_PREFIXES, INTERPRETER_ENV)
    env["TORCH_HOME"] = torch_home(env)
    env[TIMING_ENV] = os.path.join(os.path.abspath(out_dir), "timing.jsonl")
    env["PYTHONDONTWRITEBYTECODE"] = "1"
    return with_absolute_pythonpath(env), sorted(names)


def status() -> dict:
    return (
        dict(_REPORT)
        if _REPORT is not None
        else {"active": False, "reason": "no mode has been selected in this process"}
    )
