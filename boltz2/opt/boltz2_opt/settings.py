"""Validate `boltz predict` options and convert them to CLI arguments or worker settings."""

from __future__ import annotations

import os
from typing import Dict, List, Optional, Sequence

from . import modes, stack

KNOBS = (  # (name, kind) in boltz/main.py's declaration order. A "path" must exist, as with click.Path(exists=True).
    ("checkpoint", "path"),
    ("recycling_steps", int),
    ("sampling_steps", int),
    ("diffusion_samples", int),
    ("max_parallel_samples", int),
    ("step_scale", float),
    ("write_full_pae", "flag"),
    ("write_full_pde", "flag"),
    ("output_format", ("pdb", "mmcif")),
    ("num_workers", int),
    ("override", "flag"),
    ("seed", int),
    ("use_msa_server", "flag"),
    ("msa_server_url", str),
    ("msa_pairing_strategy", str),
    ("use_potentials", "flag"),
    ("method", str),
    ("preprocessing_threads", int),
    ("affinity_mw_correction", "flag"),
    ("sampling_steps_affinity", int),
    ("diffusion_samples_affinity", int),
    ("affinity_checkpoint", "path"),
    ("max_msa_seqs", int),
    ("subsample_msa", "flag"),
    ("num_subsampled_msa", int),
    ("no_kernels", "flag"),
    ("write_embeddings", "flag"),
)
KNOB_NAMES = tuple(k for k, _ in KNOBS)
KIND = dict(KNOBS)
FLAG_SPELLING = {"preprocessing_threads": "--preprocessing-threads"}
MINIMUM = {
    "recycling_steps": 0,
    "sampling_steps": 1,
    "diffusion_samples": 1,
    "max_parallel_samples": 1,
    "num_workers": 0,
    "preprocessing_threads": 1,
    "sampling_steps_affinity": 1,
    "diffusion_samples_affinity": 1,
    "max_msa_seqs": 1,
    "num_subsampled_msa": 1,
}
PREDICT_FLAGS = ("recycling_steps", "sampling_steps", "diffusion_samples", "max_parallel_samples")
PROCESS_INPUTS_KNOBS = (
    "use_msa_server",
    "msa_server_url",
    "msa_pairing_strategy",
    "preprocessing_threads",
    "max_msa_seqs",
)
MSA_ARGS_KNOBS = ("subsample_msa", "num_subsampled_msa")
AFFINITY_KNOBS = (
    "affinity_mw_correction",
    "sampling_steps_affinity",
    "diffusion_samples_affinity",
    "affinity_checkpoint",
)
OPTION_KNOBS = (
    ("checkpoint", "use_potentials", "method", "write_embeddings")
    + PROCESS_INPUTS_KNOBS
    + MSA_ARGS_KNOBS
    + AFFINITY_KNOBS
)
WORKER_KNOBS = (
    PREDICT_FLAGS
    + ("step_scale", "write_full_pae", "write_full_pde", "output_format", "override", "seed", "num_workers")
    + OPTION_KNOBS
)
WORKER_REFUSED = {
    "no_kernels": "fast and big modes run with Boltz kernels enabled. To disable kernels, use --mode off --no_kernels",
}


def flag(name: str) -> str:
    return FLAG_SPELLING.get(name, f"--{name}")


# Optimizations that are disabled when sample chunks differ in size.
SINGLE_SHAPE_LEVERS = ("rollout", "graph_sampler", "dit_hoist")


def upstream_sample_chunks(diffusion_samples: int, max_parallel_samples: int) -> List[int]:
    """Return the sizes of the chunks that upstream splits the diffusion samples into.

    Mirrors the chunking in boltz/model/modules/diffusionv2.py `sample`.
    """
    D, M = int(diffusion_samples), int(max_parallel_samples)
    n_req = D % M + 1
    size = -(-D // n_req)
    return [size] * (D // size) + ([D % size] if D % size else [])


BOLTZ2_STEP_SCALE = 1.5  # Default `step_scale` for Boltz-2, as in main.py predict.


def stock_defaults() -> dict:
    """Return main.py's click defaults for KNOBS, as recorded in PINS.json."""
    d = stack.load_pins()["cli_defaults"]
    out = {k: d[k] for k in KNOB_NAMES}
    out["use_kernels"] = bool(d.get("use_kernels", True))
    return out


def given(flags: Optional[dict]) -> dict:
    """Return the validated options that the caller set."""
    out = {}
    for k in KNOB_NAMES:
        v = (flags or {}).get(k)
        if v is None or (KIND[k] == "flag" and v is False):
            continue
        kind = KIND[k]
        if kind == "flag":
            if v is not True:
                raise ValueError(f"{flag(k)} is a flag and takes no value, got {v!r}")
        elif isinstance(kind, tuple):
            if v not in kind:
                raise ValueError(f"invalid {flag(k)} value {v!r}, expected one of {'|'.join(kind)}")
        elif kind is str:
            v = str(v)
            if k == "method":  # Reject unknown methods as boltz does, with its message, following main.py:1150-1157.
                try:
                    from boltz.data import const as _const
                except ImportError:
                    _const = None
                if _const is not None and v.lower() not in _const.method_types_ids:
                    raise ValueError(f"Method {v} not supported. Supported: {list(_const.method_types_ids.keys())}")
        elif kind == "path":
            v = str(v)
            if not os.path.exists(v):  # Reject a missing path up front, as boltz does with click.Path(exists=True).
                raise ValueError(f"{flag(k)} {v!r}: no such file or directory")
        else:
            try:
                v = kind(v)
            except (TypeError, ValueError):
                raise ValueError(f"--{k} {v!r} is not {'an integer' if kind is int else 'a number'}") from None
            if k in MINIMUM and v < MINIMUM[k]:
                raise ValueError(f"--{k} {v} is below {MINIMUM[k]}")
        out[k] = v
    unknown = sorted(set(flags or {}) - set(KNOB_NAMES))
    if unknown:
        raise ValueError(
            f"unknown boltz predict setting(s) {unknown}. Supported: {' '.join('--' + k for k in KNOB_NAMES)}"
        )
    return out


def stock_argv(flags: Optional[dict], order: Optional[Sequence[str]] = None) -> List[str]:
    """Return the given options as `boltz predict` arguments."""
    g = given(flags)
    names = [k for k in (order or []) if k in g] + [k for k in KNOB_NAMES if k in g and k not in (order or [])]
    seen, argv = set(), []
    for k in names:
        if k in seen:
            continue
        seen.add(k)
        argv += [flag(k)] if KIND[k] == "flag" else [flag(k), str(g[k])]
    return argv


def worker_settings(mode: str, flags: Optional[dict]) -> dict:
    """Return upstream's defaults overridden by the given options, for modes other than `off`.

    Raise ValueError for options the worker does not support.
    """
    g = given(flags)
    row = modes.resolve(mode)
    refused = [f"--{k}: {WORKER_REFUSED[k]}" for k in g if k in WORKER_REFUSED]
    if refused and row["mode"] != "exact":  # Exact mode falls back to upstream's layers instead of raising.
        raise ValueError(f"not supported in --mode {row['mode']}: " + "; ".join(refused))
    d = stock_defaults()
    eff = {k: g.get(k, d[k]) for k in WORKER_KNOBS if k not in ("seed", "num_workers") + OPTION_KNOBS}
    eff["num_workers"] = int(g["num_workers"]) if "num_workers" in g else None  # None keeps the worker's default.
    # Make checkpoint paths absolute.
    eff["options"] = {k: (os.path.abspath(g[k]) if KIND[k] == "path" else g[k]) for k in OPTION_KNOBS if k in g}
    # Optimizations disabled for this run because of its options or chunk sizes.
    eff["run_off"] = modes.run_drops_for(row["mode"], g)
    eff["step_scale"] = float(BOLTZ2_STEP_SCALE if eff["step_scale"] is None else eff["step_scale"])
    for k in ("write_full_pae", "write_full_pde", "override"):
        eff[k] = bool(eff[k])
    eff["kernels"] = modes.worker_args(mode)["kernels"]
    eff["given"] = [k for k in KNOB_NAMES if k in g]
    return eff


def settings_tokens(eff: dict) -> str:
    d = stock_defaults()
    d["step_scale"] = float(BOLTZ2_STEP_SCALE if d["step_scale"] is None else d["step_scale"])
    flat = {**{k: v for k, v in eff.items() if k not in ("options", "run_off")}, **(eff.get("options") or {})}
    words = []
    for k in WORKER_KNOBS:
        if k == "seed" or k not in flat or (k == "num_workers" and flat[k] is None):
            continue
        v, dv = flat[k], d[k]
        if (bool(v) != bool(dv)) if KIND[k] == "flag" else (v != dv):
            words.append(f"{k}={int(v) if KIND[k] == 'flag' else v}")
    return " ".join(words)


def settings_word(flags: Optional[dict]) -> str:
    return "flags" if given(flags) else "defaults"


def manifest_settings(mode: str, eff: dict, seeds: List[int], n_gpu: int) -> Dict:
    return {
        **{k: eff[k] for k in WORKER_KNOBS if k in eff and k != "seed"},
        "options": dict(eff.get("options") or {}),
        "run_off": dict(eff.get("run_off") or {}),
        "kernels": eff["kernels"],
        "given": list(eff["given"]),
        "seeds": list(seeds),
        "n_gpu": int(n_gpu),
        "source": (
            "boltz predict flags applied over the Boltz defaults from stock/PINS.json cli_defaults (same as "
            "boltz/main.py). Kernels are set by the mode."
        ),
    }
