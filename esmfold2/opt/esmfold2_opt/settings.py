"""Fold settings: upstream's fold and MSA-reading keywords, exposed as flags.

Fold and MSA defaults come from the installed library, else from stock/PINS.json.
"""

from __future__ import annotations

import ast
import json
import os
import re
from dataclasses import dataclass, asdict
from typing import Dict, List, Optional

from . import det as _det, modes

FOLD_KWARGS = (
    "num_loops",
    "num_sampling_steps",
    "num_diffusion_samples",
    "msa_max_depth",
    "lm_dropout",
    "msa_column_mask_rate",
)
SERVER_RELPATH = modes.SERVER_RELPATH

# Forwarded to fold() only when given.
SAMPLER_OVERRIDES = ("noise_scale", "step_scale", "max_inference_sigma", "lm_mask_pct", "early_exit")
MSA_READ_KWARGS = ("remove_insertions", "max_sequences")
STOCK_FLAGS = FOLD_KWARGS + SAMPLER_OVERRIDES + MSA_READ_KWARGS
_FLAG_TYPES = {
    "num_loops": int,
    "num_sampling_steps": int,
    "num_diffusion_samples": int,
    "msa_max_depth": int,
    "lm_dropout": float,
    "msa_column_mask_rate": float,
    "max_sequences": int,
    "noise_scale": float,
    "step_scale": float,
    "max_inference_sigma": float,
    "lm_mask_pct": float,
}


def _bool_word(text: str) -> bool:
    t = str(text).strip().lower()
    if t in ("1", "true", "yes"):
        return True
    if t in ("0", "false", "no"):
        return False
    raise ValueError(f"expected true|false, got {text!r}")


def add_stock_flags(parser) -> None:
    """Add upstream's fold and MSA-reading keywords as flags on `parser`."""
    g = parser.add_argument_group("prediction settings (same names and defaults as the ESMFold2 API)")
    for k in FOLD_KWARGS:
        g.add_argument(
            f"--{k}",
            type=_FLAG_TYPES[k],
            default=None,
            help=f"Passed to ESMFold2InputBuilder.fold as {k}. Default: same as ESMFold2",
        )
    for k in SAMPLER_OVERRIDES[:-1]:
        g.add_argument(
            f"--{k}",
            type=float,
            default=None,
            help=f"Passed to ESMFold2InputBuilder.fold as {k} (--mode off only). Default: the checkpoint's value",
        )
    g.add_argument(
        "--early_exit",
        type=_bool_word,
        default=None,
        metavar="true|false",
        help="Passed to ESMFold2InputBuilder.fold as early_exit (--mode off only). Default: false",
    )
    g.add_argument(
        "--remove_insertions",
        type=_bool_word,
        default=None,
        metavar="true|false",
        help="Whether to remove insertions when reading A3M files. Default: false",
    )
    g.add_argument(
        "--max_sequences",
        type=int,
        default=None,
        help="Maximum number of sequences to read from each A3M file. Default: all",
    )


def flags_given(args) -> Dict[str, object]:
    return {k: getattr(args, k) for k in STOCK_FLAGS if getattr(args, k, None) is not None}


def executed_steps_table(pins: Optional[dict] = None) -> Dict[int, int]:
    """Map `num_sampling_steps` to the number of denoising steps actually executed."""
    p = pins if pins is not None else _pins_or_none()
    tab = ((p or {}).get("library_defaults") or {}).get("executed_steps") or {}
    return {int(k): int(v) for k, v in tab.items() if k != "note"}


def _pins_or_none() -> Optional[dict]:
    try:
        from . import stack

        return stack.pins() if os.path.isfile(stack.pins_path()) else None
    except Exception:  # noqa: BLE001
        return None


class _ExecutedSteps:
    """Look up executed step counts in PINS.json on each use."""

    def get(self, n, default=None):
        return executed_steps_table().get(int(n), default)

    def table(self, pins: Optional[dict] = None) -> Dict[int, int]:
        return executed_steps_table(pins)


EXECUTED_STEPS = _ExecutedSteps()


@dataclass
class Settings:
    num_loops: int
    num_sampling_steps: int
    num_diffusion_samples: int
    msa_max_depth: Optional[int]
    lm_dropout: Optional[float]
    msa_column_mask_rate: Optional[float]
    kernel_backend: Optional[str]
    chunk_size: Optional[int]
    msa_remove_insertions: bool
    msa_read_depth: Optional[int]
    seeds: Optional[List[int]] = None  # Default seeds, overridden by --seeds or per-input seeds.
    source: str = ""
    executed_steps: Optional[int] = None
    fold_overrides: Optional[Dict[str, object]] = None

    def fold_kwargs(self, det: int = 0) -> dict:
        kw = {
            "num_loops": self.num_loops,
            "num_sampling_steps": self.num_sampling_steps,
            "num_diffusion_samples": self.num_diffusion_samples,
            "msa_max_depth": self.msa_max_depth,
        }
        if self.lm_dropout is not None:
            kw["lm_dropout"] = self.lm_dropout
        if self.msa_column_mask_rate is not None:
            kw["msa_column_mask_rate"] = self.msa_column_mask_rate
        for k in SAMPLER_OVERRIDES:
            if (self.fold_overrides or {}).get(k) is not None:
                kw[k] = self.fold_overrides[k]
        if det:
            kw.update({k: (self.fold_overrides or {}).get(k, v) for k, v in _det.fold_overrides(int(det)).items()})
        return kw

    def msa_read_kwargs(self) -> dict:
        return {"remove_insertions": self.msa_remove_insertions, "max_sequences": self.msa_read_depth}

    def as_dict(self) -> dict:
        return asdict(self)


def library_fold_defaults(pins: Optional[dict] = None) -> Optional[dict]:
    try:
        import inspect
        from esm.models.esmfold2 import ESMFold2InputBuilder  # type: ignore

        sig = inspect.signature(ESMFold2InputBuilder.fold)
        return {k: p.default for k, p in sig.parameters.items() if p.default is not inspect.Parameter.empty}
    except Exception:
        return dict(pins["library_defaults"]["fold"]) if pins else None


def library_msa_read_defaults(pins: Optional[dict] = None) -> Optional[dict]:
    try:
        import inspect
        from esm.utils.msa import MSA  # type: ignore

        sig = inspect.signature(MSA.from_a3m)
        return {k: sig.parameters[k].default for k in ("remove_insertions", "max_sequences")}
    except Exception:
        return dict(pins["library_defaults"]["msa_read"]) if pins else None


def library_model_defaults(pins: Optional[dict] = None) -> Optional[dict]:
    """Return the model's kernel backend and chunk size defaults from PINS.json."""
    if not pins:
        return None
    m = pins["library_defaults"]["model"]
    return {"kernel_backend": m["kernel_backend"], "chunk_size": m["chunk_size"]}


def upstream(pins: Optional[dict] = None) -> Settings:
    fd, mr, md = library_fold_defaults(pins), library_msa_read_defaults(pins), library_model_defaults(pins)
    if fd is None or mr is None or md is None:
        raise ValueError(
            "fold settings: the library defaults are required (esm must be importable, or stock/PINS.json must "
            "contain library_defaults)"
        )
    live = library_fold_defaults(None) is not None
    src = (
        "ESMFold2InputBuilder.fold / MSA.from_a3m signatures + stock/PINS.json library_defaults.model"
        if live
        else "stock/PINS.json library_defaults"
    )
    return Settings(
        fd["num_loops"], fd["num_sampling_steps"], fd["num_diffusion_samples"], fd["msa_max_depth"],
        fd.get("lm_dropout"), fd.get("msa_column_mask_rate"), md["kernel_backend"], md["chunk_size"],
        bool(mr["remove_insertions"]), mr["max_sequences"],
        seeds=None,
        source=src,
        executed_steps=EXECUTED_STEPS.get(fd["num_sampling_steps"]),
    )


_FUSED_BASE = re.compile(
    r"if base == 'fused':\s+model\.set_kernel_backend\((?P<backend>[^)]*)\)\s+model\.set_chunk_size\((?P<chunk>[^)]*)\)"
)


def kit_model_calls(server_path: str) -> dict:
    """Read the kernel backend and chunk size set for base `fused` from the kit server's source."""
    src = open(server_path, encoding="utf-8").read()
    m = _FUSED_BASE.search(ast.unparse(ast.parse(src)))
    if not m:
        raise ValueError(
            "set_kernel_backend and set_chunk_size calls for the fused configuration not found in "
            f"configure() in {server_path}"
        )
    return {"kernel_backend": ast.literal_eval(m.group("backend")), "chunk_size": ast.literal_eval(m.group("chunk"))}


def resolve(args=None, pins: Optional[dict] = None, **flags) -> Settings:
    """Return upstream's defaults, overridden by any flags the caller gave."""
    st = upstream(pins)
    given = dict(flags_given(args) if args is not None else {})
    given.update({k: v for k, v in flags.items() if v is not None})
    unknown = [k for k in given if k not in STOCK_FLAGS]
    if unknown:
        raise ValueError(f"unknown fold settings {unknown}, expected one of {STOCK_FLAGS}")
    for k, v in given.items():
        if k == "remove_insertions":
            st.msa_remove_insertions = bool(v)
        elif k == "max_sequences":
            st.msa_read_depth = int(v)
        elif k in SAMPLER_OVERRIDES:
            st.fold_overrides = dict(st.fold_overrides or {})
            st.fold_overrides[k] = bool(v) if k == "early_exit" else float(v)
        else:
            setattr(st, k, _FLAG_TYPES[k](v))
    if given:
        st.source += " + flags: " + " ".join(f"--{k} {given[k]}" for k in STOCK_FLAGS if k in given)
    # The executed step counts assume the default `max_inference_sigma`.
    st.executed_steps = (
        None
        if (st.fold_overrides or {}).get("max_inference_sigma") is not None
        else EXECUTED_STEPS.get(st.num_sampling_steps)
    )
    return st


def from_json(s: str) -> Settings:
    """Rebuild Settings from the JSON of `Settings.as_dict()`."""
    return Settings(**json.loads(s))
