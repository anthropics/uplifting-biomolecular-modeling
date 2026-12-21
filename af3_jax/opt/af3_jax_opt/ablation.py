"""Parse and validate MODEL_OPT_LEVERS_OFF, which disables individual optimizations."""

from __future__ import annotations

import os
from typing import List, Mapping, Optional, Sequence

ENV = "MODEL_OPT_LEVERS_OFF"
REASON = "ablated"
TOKEN = "ablated"
SWITCHLESS = {  # Optimizations that MODEL_OPT_LEVERS_OFF cannot disable, mapped to their error messages.
    "FIX1": "FIX1 is built into run_alphafold_fast.py and can't be disabled. Use --mode off to run the original script",
    "ROWPAIR": "ROWPAIR is required on multiple GPUs. Use --n_gpu 1 to run without it",
}


ROW_WORD_LEVER = "TRIATT_XLA"
ROW_WORD_PREFIX = "triattn_xla"
ROWS_OFF_TOKEN = "rows_off"


def is_row_word(tok: str) -> bool:
    t = (tok or "").strip().lower()
    return t == ROW_WORD_PREFIX or t.startswith(ROW_WORD_PREFIX + ":")


def row_words(environ: Optional[Mapping[str, str]] = None) -> List[str]:
    """Return the `triattn_xla:<kernel>` tokens in MODEL_OPT_LEVERS_OFF, in order, without duplicates."""
    env = os.environ if environ is None else environ
    out: List[str] = []
    for tok in (env.get(ENV) or "").split(","):
        tok = tok.strip()  # Keep the original case, since opt_core matches it case-sensitively.
        if tok and is_row_word(tok) and tok not in out:
            out.append(tok)
    return out


def core_rows() -> List[str]:
    try:
        from opt_core.kernels import triattn_xla as _tx

        return list(getattr(_tx, "ROWS", ()))
    except Exception:  # noqa: BLE001
        return []


def validate_row_words(
    mode: str, words: Sequence[str], composition: Sequence[str], kit_names: Sequence[str] = ()
) -> List[str]:
    """Check that each `triattn_xla:<kernel>` token names a kernel that can be disabled."""
    words = [w for w in words if w]
    if not words:
        return []
    shown = f"{ENV}={','.join(words)}"
    if mode == "off":
        raise AblationError(f"{shown}: mode off has no optimizations to disable. Unset {ENV}")
    spelled = [w for w in words if w != w.lower()]
    if spelled:
        raise AblationError(
            f"{shown}: {', '.join(spelled)}: kernel names must be lowercase, as in {ROW_WORD_PREFIX}:<kernel>"
        )
    bare = [w for w in words if w == ROW_WORD_PREFIX]
    if bare:
        raise AblationError(
            f"{shown}: use {ROW_WORD_LEVER} to disable the whole optimization, or {ROW_WORD_PREFIX}:<kernel> to "
            "disable one of its kernels"
        )
    if ROW_WORD_LEVER not in list(composition):
        raise AblationError(
            f"{shown}: mode {mode} doesn't use {ROW_WORD_LEVER}, so its kernels can't be disabled (it uses "
            f"{'+'.join(composition) or 'none'})"
        )
    if ROW_WORD_LEVER in list(kit_names):
        raise AblationError(f"{shown}: {ROW_WORD_LEVER} is already disabled, so don't list its kernels too")
    rows = core_rows()
    unknown = [w for w in words if w.split(":", 1)[1] not in rows]
    if unknown:
        raise AblationError(
            f"{shown}: {', '.join(unknown)}: unknown kernel (valid names: "
            f"{', '.join(rows) or 'none, because opt_core.kernels.triattn_xla failed to load'})"
        )
    return list(words)


class AblationError(ValueError):
    """Raised when MODEL_OPT_LEVERS_OFF names something that cannot be disabled."""


def _canon(name: str) -> str:
    from .registry import LEVERS

    by_upper = {k.upper(): k for k in LEVERS}
    return by_upper.get(name.strip().upper(), name.strip())


def requested(environ: Optional[Mapping[str, str]] = None) -> List[str]:
    """Return the optimizations listed in MODEL_OPT_LEVERS_OFF, in order, without duplicates."""
    env = os.environ if environ is None else environ
    out: List[str] = []
    for tok in (env.get(ENV) or "").split(","):
        tok = tok.strip()
        if not tok or is_row_word(tok):
            continue
        name = _canon(tok)
        if name not in out:
            out.append(name)
    return out


def validate(
    mode: str,
    names: Sequence[str],
    composition: Sequence[str],
    n_gpu: int = 1,
    environ: Optional[Mapping[str, str]] = None,
) -> List[str]:
    """Check `names` against the mode's optimizations, raising AblationError if invalid."""
    from .registry import LEVERS

    names = [n for n in names if n]
    validate_row_words(mode, row_words(environ), composition, names)
    if not names:
        return []
    shown = f"{ENV}={','.join(names)}"
    if mode == "off":
        raise AblationError(f"{shown}: mode off has no optimizations to disable. Unset {ENV}")
    unknown = [n for n in names if n not in LEVERS]
    if unknown:
        raise AblationError(f"{shown}: {', '.join(unknown)}: unknown optimization (valid names: {', '.join(LEVERS)})")
    comp = list(composition)
    outside = [n for n in names if n not in comp]
    if outside:
        axis = f" --n_gpu {n_gpu}" if int(n_gpu or 1) > 1 else ""
        raise AblationError(
            f"{shown}: {', '.join(outside)}: not used by mode {mode}{axis} (it uses {'+'.join(comp) or 'none'})"
        )
    fixed = [n for n in names if n in SWITCHLESS]
    if fixed:
        raise AblationError(f"{shown}: " + "; ".join(SWITCHLESS[n] for n in fixed))
    return list(names)


def token(names: Sequence[str], environ: Optional[Mapping[str, str]] = None) -> str:
    rw = row_words(environ)
    return (f" {TOKEN}={','.join(names)}" if names else "") + (f" {ROWS_OFF_TOKEN}={','.join(rw)}" if rw else "")
