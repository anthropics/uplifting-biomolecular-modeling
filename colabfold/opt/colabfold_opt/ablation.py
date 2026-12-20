"""Disable selected optimizations of a mode with MODEL_OPT_LEVERS_OFF."""

from typing import Dict, List, Mapping, Optional, Sequence, Tuple
import os

from . import modes as _modes
from .registry import DEPLOYMENT, LEVERS

ENV = "MODEL_OPT_LEVERS_OFF"
ROW_WORD_LEVERS = {"triattn_xla": _modes.TRIATTN_LEVER}
ROW_WORD_ROWS = {"triattn_xla": ("triattn_native", "cuda_sm90a", "cuda_80", "k2b_aot")}
PROVIDER = "opt_core.kernels.pallas"
PROVIDER_HEAD = "pallas"
PROVIDER_LEVERS: Tuple[str, ...] = (
    _modes.TRIMUL_LEVER,
    _modes.LEVER,
    _modes.MSA_LEVER,
    _modes.COL_LEVER,
    _modes.TRANSITION_LEVER,
)
ROW_WORD_LEVERS[PROVIDER_HEAD] = PROVIDER_LEVERS


def provider_rows() -> Tuple[str, ...]:
    """Return the kernel names in `opt_core.kernels.pallas`, or () if it can't be imported."""
    try:
        import importlib

        return tuple(str(r) for r in importlib.import_module(PROVIDER).ROWS)
    except Exception:  # noqa: BLE001
        return ()


def rows_of(head: str) -> Tuple[str, ...]:
    if head in ROW_WORD_ROWS:
        return tuple(ROW_WORD_ROWS[head])
    return provider_rows() if head == PROVIDER_HEAD else ()


def owners_of(head: str) -> Tuple[str, ...]:
    o = ROW_WORD_LEVERS.get(head)
    return () if o is None else ((o,) if isinstance(o, str) else tuple(o))


REASON = "ablated"
TOKEN = "ablated"


class AblationError(ValueError):
    """MODEL_OPT_LEVERS_OFF names something this run cannot disable."""


def requested(environ: Optional[Mapping[str, str]] = None) -> List[str]:
    """Return the names in MODEL_OPT_LEVERS_OFF in order, without duplicates."""
    env = os.environ if environ is None else environ
    out: List[str] = []
    for tok in (env.get(ENV) or "").split(","):
        tok = tok.strip()
        if tok and tok not in out:
            out.append(tok)
    return out


def validate(mode: str, names: Sequence[str], levers: Sequence[str], n_gpu: int = 1) -> List[str]:
    """Check `names` against the applied optimizations and return the names to ablate.

    Raises AblationError listing every problem at once.
    """
    names = list(names)
    if not names:
        return names
    if mode == "off":
        raise AblationError(f"{ENV}={','.join(names)}: mode off has no optimizations to turn off. Unset {ENV}")
    table = tuple(_modes.TABLE[mode][0])
    applied = tuple(levers)
    removable = tuple(l for l in applied if l != _modes.TP_LEVER) + tuple(DEPLOYMENT)
    problems: List[str] = []
    rows = [n for n in names if row_word(n) is not None]
    for n in rows:
        head, _, row = n.partition(":")
        owners = owners_of(head)
        owner = ",".join(owners)
        if not row:
            problems.append(f"{n}: no kernel is named. To turn off all of {owner}, set {ENV}={owner}")
        elif row not in rows_of(head):
            problems.append(
                f"{n}: not a kernel of {owner} (available: "
                f"{', '.join(rows_of(head)) or 'none, as opt_core cannot be imported'})"
            )
        elif not any(o in applied and o not in names for o in owners):
            problems.append(
                f"{n}: {owner} is not used in this run (mode {mode}"
                + (", turned off" if any(o in names for o in owners) else "")
                + ")"
            )
    names_all, names = names, [n for n in names if n not in rows]
    removable = removable + tuple(rows)
    unknown = [n for n in names if n not in LEVERS]
    if unknown:
        problems.append(
            f"unknown optimization {', '.join(unknown)} (available: {', '.join(n for n in removable if n in LEVERS)})"
        )
    axis = [n for n in names if n == _modes.TP_LEVER and n in table]
    if axis:
        problems.append(
            f"{_modes.TP_LEVER} cannot be turned off in mode {mode} "
            + (
                f"(--n_gpu {int(n_gpu)} requires it, so use --n_gpu 1 instead)"
                if int(n_gpu) > 1
                else "(it has no effect on one GPU)"
            )
        )
    dropped = [n for n in names if n in table and n not in applied and n != _modes.TP_LEVER]
    if dropped:
        problems.append(f"{', '.join(dropped)}: not used in mode {mode} with --n_gpu {int(n_gpu)}")
    outside = [n for n in names if n in LEVERS and n not in table and n not in DEPLOYMENT]
    if outside:
        problems.append(f"{', '.join(outside)}: not used in mode {mode} (which uses {','.join((*table, *DEPLOYMENT))})")
    # `TRIATTN_LEVER` is unreachable without `LEVER`, so ablate it as well.
    if _modes.LEVER in names and _modes.TRIATTN_LEVER in applied and _modes.TRIATTN_LEVER not in names:
        names.append(_modes.TRIATTN_LEVER)
        names_all = list(names_all) + [_modes.TRIATTN_LEVER]
    kept = [l for l in applied if l not in names]
    if not problems and not kept:
        problems.append(f"it turns off every optimization in mode {mode} ({','.join(applied)}). Use --mode off instead")
    if problems:
        raise AblationError(f"{ENV} is not valid: " + "; ".join(problems))
    names = names_all
    assert all(n in removable for n in names), (names, removable)
    return names


def _provider_rows() -> Tuple[str, ...]:
    try:
        import importlib

        return tuple(getattr(importlib.import_module("opt_core.kernels.pallas"), "ROW_NAMES", ()))
    except Exception:  # noqa: BLE001
        return ()


def row_word(name: str) -> Optional[str]:
    """Return the optimizations for a kernel name like `pallas:cudnn`, joined by '|', or None."""
    head = str(name).partition(":")[0]
    o = ROW_WORD_LEVERS.get(head)
    return "|".join(o) if isinstance(o, tuple) else o


def apply(res: Dict, names: Sequence[str]) -> Dict:
    """Remove ablated optimizations and their environment variable from a resolved mode."""
    names = set(names)
    kit_env = {
        k: v
        for k, v in dict(res.get("kit_env") or {}).items()
        if not (_modes.LEVER in names and k == _modes.KIT_SWITCH)
    }
    return dict(res, levers=tuple(l for l in res["levers"] if l not in names), kit_env=kit_env)


def switches(names: Sequence[str]) -> Tuple[str, ...]:
    """Return the environment variables to unset so that ablated optimizations stay off."""
    return (_modes.KIT_SWITCH,) if _modes.LEVER in set(names) else ()


def token(names: Sequence[str]) -> str:
    """Return the ` ablated=<names>` status token, or '' if none."""
    names = [n for n in names or [] if n]
    return f" {TOKEN}={','.join(names)}" if names else ""
