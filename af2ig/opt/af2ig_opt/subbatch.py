"""Set the chunk size of AlphaFold's inference sub-batching (the `-subbatch` flag).

Changing the chunk size changes the compiled program, so outputs may not be bit-identical.
"""

from typing import Optional

from . import _fused

STOCK_ROWS = 4  # Upstream rows per chunk, as in alphafold/model/config.py global_config.subbatch_size.
POLICY = "opt_core.jax_design.subbatch_policy"
_STATE = {"requested": None, "records": []}


def _policy():
    try:
        from opt_core.jax_design import subbatch_policy as SBP  # noqa: WPS433
    except ImportError as e:
        raise RuntimeError(f"af2ig_opt.subbatch: core_missing:{POLICY} ({e})") from None
    return SBP


def setup(rows: int) -> dict:
    rows = int(rows)
    if rows < 1:
        raise SystemExit(
            f"predict_pdb.py: -subbatch {rows}: rows per chunk must be >= 1 (omit the flag for the stock {STOCK_ROWS})"
        )
    _policy()
    _fused.exit_if_layers_were_replaced()
    _STATE["requested"] = rows
    return {"rows": rows, "stock_rows": STOCK_ROWS, "policy": POLICY}


def rows() -> int:
    if _STATE["requested"] is None:
        raise RuntimeError(
            "af2ig_opt.subbatch: setup() was not called (predict_pdb.py calls it when -subbatch is given)"
        )
    return int(_STATE["requested"])


def record(tokens: int) -> dict:
    """Record and return the sub-batch settings for a given token count."""
    dec = _policy().choose(tokens=int(tokens), stock_value=STOCK_ROWS, requested=rows())
    d = dict(dec.as_dict())
    d["policy"] = POLICY
    _STATE["records"].append(d)
    return d


def records() -> list:
    return list(_STATE["records"])
