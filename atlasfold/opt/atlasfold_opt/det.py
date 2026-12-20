"""Enable deterministic, run-to-run reproducible execution on one GPU."""

import os


def apply(det: int, tag: str = "atlasfold-opt") -> dict:
    facts = {"det": int(det or 0)}
    if not det:
        return facts
    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    import torch

    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    try:
        torch.use_deterministic_algorithms(True, warn_only=True)
        facts["deterministic_algorithms"] = "warn_only"
    except Exception as e:  # noqa: BLE001
        facts["deterministic_algorithms"] = f"unavailable:{type(e).__name__}"
    try:
        # Skip the per-allocation fill that deterministic mode enables, as it only adds cost.
        torch.utils.deterministic.fill_uninitialized_memory = False
        facts["fill_uninitialized_memory"] = bool(torch.utils.deterministic.fill_uninitialized_memory)
    except Exception as e:  # noqa: BLE001
        facts["fill_uninitialized_memory"] = f"unavailable:{type(e).__name__}"
    facts["cublas_workspace"] = os.environ.get("CUBLAS_WORKSPACE_CONFIG")
    return facts


def env_for_subprocess(det: int) -> dict:
    """Return environment variables an upstream subprocess needs when `det` is set."""
    return {"CUBLAS_WORKSPACE_CONFIG": ":4096:8"} if det else {}
