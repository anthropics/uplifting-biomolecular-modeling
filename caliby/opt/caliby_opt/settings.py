"""Build and describe the arguments for the Caliby design script."""

from __future__ import annotations

from typing import Dict, List, Optional

# `--det 1` requires `--seed` and sets cuDNN deterministic flags, following upstream's scripts' recipe.
DET_LEVELS = (0, 1)
DEFAULT_MODEL_NAME = "caliby"  # Default checkpoint, as in caliby/api.py load_model(model_name="caliby").
DEFAULT_NUM_SEQS_PER_PDB = 1  # Default count, as in caliby/api.py:100; inference.yaml:5.

PASS_THROUGH: Dict[str, str] = {
    "model_name": "value",
    "device": "value",
    "sampling_cfg_path": "value",
    "num_seqs_per_pdb": "value",
    "batch_size": "value",
    "omit_aas": "value",
    "temperature": "value",
    "num_workers": "value",
    "verbose": "bool",
    "sampling_overrides": "words",
    "pos_constraint_csv": "value",
    "clean_workers": "value",
}
ENSEMBLE_ONLY: Dict[str, str] = {
    "num_samples_per_pdb": "value",
    "pp_batch_size": "value",
    "sampling_yaml_path": "value",
    "max_num_conformers": "value",
    "include_primary_conformer": "bool",
    "use_primary_res_type": "bool",
}
ENSEMBLE_VARIANT = "ensemble32"


def ensemble_only_given(knobs: dict) -> List[str]:
    return [f"--{k}" for k in ENSEMBLE_ONLY if knobs.get(k) is not None]


def _fmt(kind: str, v) -> List[str]:
    if kind == "bool":
        return ["true" if v else "false"]
    if kind == "words":
        return [str(w) for w in v]
    return [str(v)]


def writer_args(
    variant: str, inputs: List[str], out_dir: str, *, seed: Optional[int] = None, det: int = 0, **knobs
) -> List[str]:
    """Return the design script's arguments, omitting unset options so upstream defaults apply."""
    unknown = sorted(set(knobs) - set(PASS_THROUGH) - set(ENSEMBLE_ONLY))
    if unknown:
        raise ValueError(f'Unknown design options: {unknown}')
    args = ["--inputs", *inputs, "--out_dir", out_dir, "--det", str(int(det or 0))]
    if seed is not None:
        args += ["--seed", str(int(seed))]
    if variant == ENSEMBLE_VARIANT:
        args += ["--ensemble"]
    table = {**PASS_THROUGH, **(ENSEMBLE_ONLY if variant == ENSEMBLE_VARIANT else {})}
    for k, kind in table.items():
        v = knobs.get(k)
        if v is None or (kind == "words" and not v):
            continue
        args += [f"--{k}", *_fmt(kind, v)]
    return args


def describe(variant: str, *, seed: Optional[int] = None, det: int = 0, **knobs) -> dict:
    given = {k: knobs[k] for k in list(PASS_THROUGH) + list(ENSEMBLE_ONLY) if knobs.get(k) is not None}
    return {
        "variant": variant,
        "ensemble": variant == ENSEMBLE_VARIANT,
        "seed": seed,
        "det": int(det or 0),
        "model_name": knobs.get("model_name") or DEFAULT_MODEL_NAME,
        "num_seqs_per_pdb": int(knobs.get("num_seqs_per_pdb") or DEFAULT_NUM_SEQS_PER_PDB),
        "given": given,
    }
