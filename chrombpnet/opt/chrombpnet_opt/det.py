"""TensorFlow determinism settings and seed hook for mode `exact` and for `--mode off --det 1`.

The hook is a sitecustomize.py on PYTHONPATH, so don't start subprocesses with `python -I`.
"""

import os
from typing import Dict, Optional

ENV_SUBPROCESS = "CHROMBPNET_DET_SUBPROCESS"  # These two names must match the ones sitecustomize.py reads.
ENV_SEED = "CHROMBPNET_DET_SEED"
SEED = "0"
SITECUSTOMIZE_RELDIR = os.path.join("tf", "det_subprocess")
SITECUSTOMIZE = "sitecustomize.py"
TF_ENV = {
    "TF_DETERMINISTIC_OPS": "1",
    "TF_USE_DEFAULT_CONV_ALGO": "1",
    "TF_CUDNN_USE_AUTOTUNE": "1",
    "TF_XLA_FLAGS": "--tf_xla_auto_jit=0",
    "TF_CPP_MIN_LOG_LEVEL": "0",
    "TF_CPP_VMODULE": "gpu_utils=2",
}  # type: Dict[str, str]
K1_ENV = {"CUBLAS_WORKSPACE_CONFIG": ":4096:8"}
K1_ROUTE = "k1"
NAMES = (ENV_SUBPROCESS, ENV_SEED) + tuple(TF_ENV) + tuple(K1_ENV) + ("PYTHONPATH",)


def sitecustomize_dir(kit_home: str) -> str:
    return os.path.join(kit_home, SITECUSTOMIZE_RELDIR)


def requested(environ: Optional[dict] = None) -> bool:
    environ = os.environ if environ is None else environ
    return (environ.get("CHROMBPNET_OPT_DET") or "").strip() == "1"


def env(kit_home: str, base: Optional[dict] = None, route: Optional[str] = None) -> Dict[str, str]:
    """Return a copy of `base` with the determinism settings and seed hook added."""
    out = dict(os.environ if base is None else base)
    d = sitecustomize_dir(kit_home)
    if not os.path.isfile(os.path.join(d, SITECUSTOMIZE)):
        raise FileNotFoundError(
            "the file that sets TensorFlow's seed is missing: {}".format(os.path.join(d, SITECUSTOMIZE))
        )
    prev = [p for p in (out.get("PYTHONPATH") or "").split(os.pathsep) if p and p != d]
    out["PYTHONPATH"] = os.pathsep.join([d] + prev)
    out[ENV_SUBPROCESS] = "1"
    out[ENV_SEED] = SEED
    out.update(TF_ENV)
    if route == K1_ROUTE:
        out.update(K1_ENV)
    return out


def describe(environ: dict, on: bool, route: Optional[str] = None) -> dict:
    if not on:
        return {"on": False, "env": {}, "seed_hook": None}
    return {
        "on": True,
        "seed_hook": os.path.join(SITECUSTOMIZE_RELDIR, SITECUSTOMIZE),
        "route": route,
        "env": {k: environ.get(k) for k in NAMES if k in environ},
    }


def kit_hook_reads(kit_home: str) -> dict:
    """Report which variables and settings the seed hook's sitecustomize.py uses."""
    import re

    with open(os.path.join(sitecustomize_dir(kit_home), SITECUSTOMIZE), "r", encoding="utf-8") as fh:
        src = fh.read()
    names = re.findall(r"os\.environ\.get\(\"([A-Z0-9_]+)\"", src)
    return {
        "gate": names[0] if names else None,
        "seed": names[1] if len(names) > 1 else None,
        "applies_tf_seed": "tf.random.set_seed" in src,
        "enables_op_determinism": "enable_op_determinism" in src,
        "tf32_off": "enable_tensor_float_32_execution(False)" in src,
    }
