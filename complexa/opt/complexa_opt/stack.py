"""Locate the kit directory, upstream checkout, weights and GPU on this machine."""

from __future__ import annotations

import importlib.util
import json
import os
import shutil
import sys
from typing import Optional

from opt_core import gates, home, jit_cache

from . import TAG, ActivationError, __version__, inputs, modes

ENV_UPSTREAM = "LOCAL_CODE_PATH"
ENV_WEIGHTS = "CKPT_PATH"  # Directory with complexa.ckpt and complexa_ae.ckpt.
ENV_TARGET_GPU = "MODEL_OPT_TARGET_GPU"
PACKAGE_ENV = (modes.ENV_MODE, modes.ENV_RECORD)
PTH_FILE = "complexa_opt_autoload.pth"  # Installed into site-packages to import complexa_opt._autoload at startup.
# The .pth imports these modules in every interpreter, including plain upstream runs.
PTH_MODULES = ("complexa_opt", "complexa_opt._autoload")
INTERPRETER_ENV = ("PYTHONSAFEPATH",)
CONSOLE_SCRIPT = "complexa"
PIPELINE_CONFIG = os.path.join("configs", "search_binder_local_pipeline.yaml")

_PINS = None
_CHECK_PINS = None


def tree_home() -> str:
    try:
        return home.tree_home(__file__, require=(os.path.join("stock", "PINS.json"), "opt"))
    except home.HomeError as e:
        raise ActivationError(str(e)) from None


def stock_dir() -> str:
    return os.path.join(tree_home(), "stock")


def package_dir() -> str:
    return os.path.dirname(os.path.abspath(__file__))


def pins() -> dict:
    global _PINS
    if _PINS is None:
        with open(os.path.join(stock_dir(), "PINS.json"), encoding="utf-8") as fh:
            _PINS = json.load(fh)
    return _PINS


def check_pins():
    global _CHECK_PINS
    if _CHECK_PINS is None:
        p = os.path.join(stock_dir(), "check_pins.py")
        spec = importlib.util.spec_from_file_location("complexa_check_pins", p)
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
        _CHECK_PINS = mod
    return _CHECK_PINS


def sha256(path: str) -> str:
    return gates.sha256_file(path)


def upstream_home(environ=None) -> str:
    """Return upstream's checkout from `$LOCAL_CODE_PATH`, raising if unset or invalid."""
    environ = os.environ if environ is None else environ
    p = environ.get(ENV_UPSTREAM)
    if not p:
        raise ActivationError(
            f"{ENV_UPSTREAM} is not set. Set it to the Proteina-Complexa source folder, which "
            f"contains {PIPELINE_CONFIG}"
        )
    p = inputs.absolute(p)
    if not os.path.isfile(os.path.join(p, PIPELINE_CONFIG)):
        raise ActivationError(
            f"{PIPELINE_CONFIG} not found in {p}. Set {ENV_UPSTREAM} to the Proteina-Complexa source folder"
        )
    return p


def pipeline_config(environ=None) -> str:
    return os.path.join(upstream_home(environ), PIPELINE_CONFIG)


def weights_dir(environ=None) -> str:
    environ = os.environ if environ is None else environ
    p = environ.get(ENV_WEIGHTS)
    if not p:
        raise ActivationError(
            f"{ENV_WEIGHTS} is not set. Set it to the folder that contains "
            f"{' and '.join(w['file'] for w in pins()['weights']['files'])}. To download them, run 'bash "
            "run.sh install --weights DIR'"
        )
    return inputs.absolute(p)


def weights_gate(environ=None, *, with_sha: bool = False) -> dict:
    """Check the weights directory against stock/PINS.json.

    Checks file sizes, and SHA-256 hashes only if `with_sha` is set.
    """
    d = weights_dir(environ)
    cp = check_pins()
    bad, detail = cp.check_weights(pins(), d, with_sha=with_sha)
    return {
        "dir": d,
        "files": {w["file"]: w["sha256"] for w in pins()["weights"]["files"]},
        "pinned": not bad,
        "bad": bad,
        "detail": detail,
        "line": cp.weights_line(pins(), d, pinned=not bad, with_sha=with_sha),
    }


def console_script() -> dict:
    """Return the path and interpreter of upstream's `complexa` console script."""
    p = shutil.which(CONSOLE_SCRIPT)
    if not p:
        raise ActivationError(
            f"the {CONSOLE_SCRIPT!r} command was not found on PATH. Activate its environment, or run 'pip "
            "install -e $LOCAL_CODE_PATH'"
        )
    interp = None
    try:
        with open(p, "rb") as fh:
            head = fh.readline().decode("utf-8", "replace").strip()
        if head.startswith("#!"):
            interp = head[2:].strip().split()[0]
    except OSError:
        pass
    # The shebang may name env or sh.
    return {
        "path": inputs.absolute(p),
        "interpreter": interp if os.path.basename(interp or "").startswith("python") else None,
    }


def gpu() -> dict:
    """Describe the GPU using nvidia-smi, without importing torch."""
    try:
        return gates.nvidia_smi_probe()
    except Exception as e:
        return {"name": None, "probe": f"nvidia-smi failed: {type(e).__name__}: {e}"}


def target_gate(g: Optional[dict] = None, environ=None) -> gates.Gate:
    environ = os.environ if environ is None else environ
    return gates.gpu_class_check(g if g is not None else gpu(), environ.get(ENV_TARGET_GPU) or None)


def stack_key() -> str:
    """Return a key like `torch<version>-cu<cuda>` for the installed torch, without importing it."""
    v = gates.dist_version("torch")
    if not v:
        return "unknown"
    base, _, local = v.partition("+")
    if not local:
        rt = gates.dist_version("nvidia-cuda-runtime-cu12") or ""
        parts = rt.split(".")
        local = f"cu{parts[0]}{parts[1]}" if len(parts) >= 2 and parts[0].isdigit() else "cpu"
    return f"torch{base}-{local}"


def jit_key() -> str:
    """Return the JIT cache key, or "unknown" if it can't be determined."""
    try:
        return jit_cache.key()
    except jit_cache.StackKeyUnknown as e:
        sys.stderr.write(
            f"[{TAG}] NOTE couldn't detect the GPU or the PyTorch or CUDA version, so compiled kernels will be cached "
            f"in $MODEL_OPT_JIT_ROOT/unknown. Details: {e}\n"
        )
        return "unknown"


def stock_report(mode: str) -> dict:
    return {
        "active": False,
        "mode": mode,
        "route": modes.route_of(mode),
        "reason": f"mode {mode} ({modes.route_of(mode)} route): a stock route activates nothing",
        "package_version": __version__,
        "levers": [],
    }


def hook_probe(env: dict, python: Optional[str] = None, cwd: Optional[str] = None) -> dict:
    """Run Python in a subprocess with `env` and report whether the autoload hook loaded."""
    import subprocess

    if python is None:
        try:
            python = console_script().get("interpreter") or sys.executable
        except ActivationError:
            python = sys.executable
    code = (
        "import json, os, site, sys\n"
        "m = sys.modules.get('complexa_opt._autoload')\n"
        "pk = sys.modules.get('complexa_opt')\n"
        "dirs = [d for d in (site.getsitepackages() + [site.getusersitepackages()]) if isinstance(d, str)]\n"
        f"pth = next((os.path.join(d, {PTH_FILE!r}) for d in dirs if os.path.isfile(os.path.join(d, {PTH_FILE!r}))), "
        "None)\n"
        "print(json.dumps({'python': sys.executable, 'pth': pth, 'autoload_loaded': m is not None, 'package': "
        "(os.path.dirname(pk.__file__) if pk is not None and getattr(pk, '__file__', None) else None), "
        "'finder_armed': bool(m is not None and getattr(m, 'FINDER', None) is not None and getattr(m.FINDER, "
        f"'armed', False)), 'present': sorted(k for k in os.environ if k in {list(PACKAGE_ENV)!r} or "
        "k.startswith('COMPLEXA_'))}))\n"
    )
    r = subprocess.run([python, "-c", code], env=env, cwd=cwd, capture_output=True, text=True, timeout=120)
    out = {
        "python": python,
        "pth": None,
        "autoload_loaded": False,
        "package": None,
        "finder_armed": False,
        "present": [],
        "rc": r.returncode,
        "stderr": r.stderr.strip()[-600:],
    }
    if r.returncode == 0:
        try:
            out.update(json.loads(r.stdout.strip().splitlines()[-1]))
        except (ValueError, IndexError):
            out["stderr"] = (out["stderr"] + " | stdout: " + r.stdout[-300:]).strip()
    return out
