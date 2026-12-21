"""Optional row-chunked AlphaFold triangle multiplication for long inputs.

Parameter names match upstream, so checkpoints load unchanged.
"""

from __future__ import annotations

from typing import Dict, List, Optional, Tuple

from . import TAG

PRODUCER_ROWCHUNK = "opt_core.mem.rowpair_jax.rowchunk"
PRODUCER_HAIKU = "opt_core.mem.rowpair_jax.haiku"
_STATE: Dict[str, object] = {
    "installed": False,
    "trimul": None,
    "patches": None,
    "trimul_engaged": 0,
    "trimul_disengaged": 0,
    "trimul_shapes": {},
    "trimul_ledger": None,
    "trimul_shapes_list": None,
}


def parse_trimul(spec: Optional[str]) -> Optional[Tuple[int, int]]:
    """Parse `"<rows>:<min residues>"` into (rows, min_residues), or None if empty."""
    if spec is None or not str(spec).strip():
        return None
    try:
        rows_s, min_s = str(spec).split(":", 1)
        rows, min_res = int(rows_s), int(min_s)
    except ValueError:
        raise ValueError(f"-trimul_chunk {spec!r}: expected <rows>:<min residues>, two positive integers") from None
    if rows < 1 or min_res < 1:
        raise ValueError(f"-trimul_chunk {spec!r}: expected <rows>:<min residues>, two positive integers")
    return rows, min_res


def producers(trimul: Optional[Tuple[int, int]]) -> List[str]:
    """Return names of the opt_core modules that chunking needs."""
    return [PRODUCER_HAIKU, PRODUCER_ROWCHUNK] if trimul is not None else []


def _import(name: str):
    import importlib

    try:
        return importlib.import_module(name)
    except ImportError as e:
        raise RuntimeError(f"pairstack: cannot import {name} ({e}). Run run.sh install again") from None


def install(trimul: Optional[Tuple[int, int]] = None) -> dict:
    """Install the chunked TriangleMultiplication once, before the model runner is built."""
    from ._core_gate import gate

    gate(__file__, tag=TAG)  # Check the opt_core version pin before importing anything from opt_core.
    from opt_core.oom import is_oom

    try:
        return _install(trimul)
    except Exception as e:
        if is_oom(e):
            raise
        import sys

        reason = getattr(e, "reason", None) or f"{type(e).__name__}: {e}"
        print(f"[{TAG}] pairstack refused: {reason}", file=sys.stderr, flush=True)
        raise SystemExit(3) from e


def _install(trimul: Optional[Tuple[int, int]]) -> dict:
    if _STATE["installed"]:
        raise RuntimeError("pairstack.install called twice in one process")
    _STATE.update(trimul=trimul)
    if trimul is None:
        _STATE["installed"] = True
        return census()
    rp_hk = _import(PRODUCER_HAIKU)
    from alphafold.model import modules

    patches = rp_hk.PatchSet("pairstack")
    _STATE["patches"] = patches
    rows, min_res = trimul
    rowchunk = _import(PRODUCER_ROWCHUNK)
    from opt_core.mem import Ledger

    ledger = Ledger()
    shapes: List[dict] = []
    _STATE["trimul_ledger"], _STATE["trimul_shapes_list"] = ledger, shapes
    stock_cls = modules.TriangleMultiplication
    chunked_cls = rowchunk.chunked_class(stock_cls, rows, ledger, shapes, lever="trimul_chunk")

    class TriangleMultiplication(chunked_cls):
        def __call__(self, act, mask, is_training=True):
            n = int(act.shape[-3])
            if n < min_res:
                _STATE["trimul_disengaged"] = int(_STATE["trimul_disengaged"]) + 1
                return stock_cls.__call__(self, act, mask, is_training=is_training)
            _STATE["trimul_engaged"] = int(_STATE["trimul_engaged"]) + 1
            key = f"N{n}xR{rows}"
            _STATE["trimul_shapes"][key] = _STATE["trimul_shapes"].get(key, 0) + 1
            return chunked_cls.__call__(self, act, mask, is_training=is_training)

    patches.replace(modules, "TriangleMultiplication", TriangleMultiplication)
    _STATE["installed"] = True
    return census()


def census() -> dict:
    """Return the chunking settings and trace counters."""
    out = {"installed": bool(_STATE["installed"])}
    trimul = _STATE["trimul"]
    out["trimul_chunk"] = (
        None
        if trimul is None
        else {
            "rows": trimul[0],
            "min_residues": trimul[1],
            "engaged_traces": int(_STATE["trimul_engaged"]),
            "disengaged_traces": int(_STATE["trimul_disengaged"]),
            "shapes": dict(_STATE["trimul_shapes"]),
            "producer": PRODUCER_ROWCHUNK,
        }
    )
    return out


def lines() -> List[str]:
    """Return this optimization's status lines for stderr."""
    from opt_core import report as _core_report

    out: List[str] = []
    trimul = _STATE["trimul"]
    if trimul is not None:
        eng, dis = int(_STATE["trimul_engaged"]), int(_STATE["trimul_disengaged"])
        shapes = ",".join(f"{k}:{v}" for k, v in sorted(_STATE["trimul_shapes"].items())) or "none"
        if eng:
            out.append(
                _core_report.lever_line(
                    TAG,
                    "trimul_chunk",
                    "on",
                    impl=PRODUCER_ROWCHUNK,
                    origin="core",
                    strategy="F7.chunked_eval",
                    rows=trimul[0],
                    min_residues=trimul[1],
                    engaged_traces=eng,
                    disengaged_traces=dis,
                    shapes=shapes,
                )
            )
        else:
            out.append(
                _core_report.lever_line(
                    TAG,
                    "trimul_chunk",
                    "skipped",
                    reason=f"disengaged:no_compiled_length_reached_{trimul[1]}",
                    impl=PRODUCER_ROWCHUNK,
                    origin="core",
                    strategy="F7.chunked_eval",
                    rows=trimul[0],
                    min_residues=trimul[1],
                    engaged_traces=0,
                    disengaged_traces=dis,
                )
            )
    return out


def print_lines(stream=None) -> List[str]:
    import sys

    out = lines()
    for line in out:
        print(line, file=stream or sys.stderr, flush=True)
    return out
