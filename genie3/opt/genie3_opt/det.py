"""Settings for `design --det 1`, under which `exact` aims for byte-identical PDB files.

Seeding follows src/genie3/generation/workflow.py:78,175-176. Deterministic kernel selection follows
workflow.py:183.
"""

from typing import Dict, Optional

LEVELS = (0, 1)
DEFAULT_LEVEL = 0
SEED = 0
SEED_KEY = ("experiment", "seed")
SEED_DOC = "every mode applies the seed as Genie 3 does"
DETERMINISM = {
    "stock": "lightning.Trainer(deterministic=True)",
    "driver": "torch.use_deterministic_algorithms(True), CUBLAS_WORKSPACE_CONFIG=:4096:8",
}
TF32 = {
    "driver": "off in exact mode, on in fast mode",
    "stock": "off (PyTorch's default)",
    "doc": "opt/genie3_opt/g3batch.py",
}
LOG_DIR_FLAG = "--log-dir"


def request_seed(request: dict, seed_override=None, det_level: int = DEFAULT_LEVEL) -> Optional[int]:
    """Return the seed: `seed_override`, then `experiment.seed`, then 0 if `det_level` >= 1."""
    if seed_override is not None:
        return int(seed_override)
    v = (request.get("experiment") or {}).get("seed")
    if v is not None:
        return int(v)
    return SEED if int(det_level) >= 1 else None


def recipe(det_level: int = DEFAULT_LEVEL):
    """Return the opt_core.det.Recipe for a determinism level."""
    from . import _core

    _core.ensure_importable()
    from opt_core.det import PRODUCTION, Recipe

    if int(det_level) == 0:
        return PRODUCTION
    return Recipe(level=1, note="seed 0 unless the config or --seed sets one")


def describe(seed, det_level: int = DEFAULT_LEVEL) -> Dict[str, object]:
    """Return the determinism settings as recorded in opt_manifest.json."""
    from opt_core.det import describe as _line

    return {
        "det": int(det_level),
        "line": _line(recipe(det_level)),
        "seed": seed,
        "seed_key": ".".join(SEED_KEY),
        "seed_doc": SEED_DOC,
        "determinism": dict(DETERMINISM),
        "tf32": dict(TF32),
        "process_rule": "one process for the whole run",
        "log_dir": "<out>/logs",
    }
