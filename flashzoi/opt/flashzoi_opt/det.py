"""Settings that make repeated runs bit-identical on one machine (`--det`).

TF32 settings stay at torch defaults so results match upstream's numerics.
"""

from __future__ import annotations

import os

CUBLAS_ENV = "CUBLAS_WORKSPACE_CONFIG"
CUBLAS_VALUE = ":4096:8"
CUBLAS_ACCEPTED = (":4096:8", ":16:8")
SEED = 0
RECIPE = {
    "seed": SEED,
    "deterministic_algorithms": True,
    "cudnn_deterministic": True,
    "cudnn_benchmark": False,
    "tf32": "PyTorch's defaults",
    "cublas_workspace_config": CUBLAS_VALUE,
    "batch": 1,
    "autocast": "cuda",
}


class DetRecipeError(RuntimeError):
    """Raised when CUBLAS_WORKSPACE_CONFIG is missing or invalid after CUDA has initialized."""


def export_env(environ=None) -> dict:
    """Set CUBLAS_WORKSPACE_CONFIG unless already valid.

    Call before CUDA is initialized.
    """
    environ = os.environ if environ is None else environ
    if environ.get(CUBLAS_ENV) not in CUBLAS_ACCEPTED:
        environ[CUBLAS_ENV] = CUBLAS_VALUE
    return {CUBLAS_ENV: environ[CUBLAS_ENV]}


def apply() -> dict:
    import torch

    if os.environ.get(CUBLAS_ENV) not in CUBLAS_ACCEPTED:
        if torch.cuda.is_initialized():
            raise DetRecipeError(
                f"{CUBLAS_ENV} must be set to :4096:8 before CUDA is initialized, but it is "
                f"{os.environ.get(CUBLAS_ENV)!r}"
            )
        export_env()
    torch.manual_seed(SEED)
    torch.use_deterministic_algorithms(True)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    from .settings import read_back

    out = read_back()
    out[CUBLAS_ENV] = os.environ.get(CUBLAS_ENV)
    out["seed"] = SEED
    return out
