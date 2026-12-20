"""Log GPU memory use at each stage of a multi-GPU run.

Usage:
  python -m opt_core.mem.rowpair.census fit '{"1": 50, "2": 30, "4": 20}'
      Fit peak = a + b / P, given the peak memory use per GPU for two or more GPU counts P.

Logging is off by default. These variables control it when you run a model:
  OPT_CORE_TP_CENSUS=1             Print the memory use to stderr each time the kit calls mark(stage).
  OPT_CORE_TP_CENSUS_FILE=PREFIX   Also append those lines to PREFIX.rankN.jsonl, where N is the rank.
  OPT_CORE_TP_CENSUS_RESET=1       Measure each stage's peak separately. The peak that the kit reports at exit then no
                                   longer covers the whole run.

All sizes are in GB (1e9 bytes).
"""

from __future__ import annotations

import gc
import json
import os
import sys
import time
from typing import Any, Dict, List, Mapping, Optional, Sequence

__all__ = [
    "ENV_ON", "ENV_FILE", "ENV_RESET", "STAGES", "TOP_MIN_BYTES", "TOP_K", "enabled", "mark", "reset",
    "fit_peak_vs_P", "MARKER",
]

ENV_ON = "OPT_CORE_TP_CENSUS"  # Set to 1 to enable `mark`, which otherwise returns None.
ENV_FILE = "OPT_CORE_TP_CENSUS_FILE"  # If set, also append lines to <value>.rank<r>.jsonl.
ENV_RESET = "OPT_CORE_TP_CENSUS_RESET"  # "1" resets the peak after each mark, which changes the run's reported peak.
MARKER = "TPCENSUS"
STAGES = (
    "trunk_entry", "after_template", "after_msa", "after_pairstack", "after_gather", "no_gather", "distogram",
    "confidence", "diffusion_start", "diffusion_peak", "done",
)
TOP_MIN_BYTES = 64 * 1000 * 1000
TOP_K = 8
GB = 1e9
RANK_ENVS = ("ROWPAIR_RANK", "RANK")  # Fallback when opt_core's launcher can't be imported.
WORLD_ENVS = ("ROWPAIR_WORLD", "WORLD_SIZE")

_state: Dict[str, Any] = {"t0": None, "last_peak": {}, "n": 0}


def enabled() -> bool:
    return os.environ.get(ENV_ON, "") == "1"


def _rank_world() -> tuple:
    """Return (rank, world_size, source) from the launcher or environment, else (0, 1, "default")."""
    try:
        from opt_core.mem.rowpair import launch as _launch

        return int(_launch.rank()), int(_launch.world_size()), "opt_core.mem.rowpair.launch"
    except Exception:
        pass
    for rn, wn in zip(RANK_ENVS, WORLD_ENVS):
        if os.environ.get(rn) is not None:
            try:
                return int(os.environ[rn]), int(os.environ.get(wn) or 1), "env:" + rn
            except ValueError:
                continue
    return 0, 1, "default"


def _top_storages(torch, min_bytes: int = TOP_MIN_BYTES, k: int = TOP_K) -> List[list]:
    """Return [shape, dtype, storage_gb] for the largest CUDA storages of tensors found by gc."""
    seen: Dict[int, list] = {}
    try:
        objs = gc.get_objects()
    except Exception:
        return []
    for o in objs:
        try:
            if not isinstance(o, torch.Tensor) or not o.is_cuda:
                continue
            st = o.untyped_storage()
            nb = int(st.nbytes())
            if nb < min_bytes:
                continue
            ptr = int(st.data_ptr())
            cur = seen.get(ptr)
            if cur is None or o.numel() > cur[3]:
                seen[ptr] = [list(o.shape), str(o.dtype).replace("torch.", ""), round(nb / GB, 3), int(o.numel())]
        except Exception:
            continue
    top = sorted(seen.values(), key=lambda r: -r[2])[:k]
    return [r[:3] for r in top]


def mark(stage: str, **extra: Any) -> Optional[dict]:
    """Log memory stats for `stage` on this rank and return the record, or None if disabled."""
    if not enabled():
        return None
    rank, world, src = _rank_world()
    now = time.time()
    if _state["t0"] is None:
        _state["t0"] = now
    rec: Dict[str, Any] = {
        "rank": rank,
        "world": world,
        "stage": str(stage),
        "known": str(stage) in STAGES,
        "n": _state["n"],
        "t": round(now - _state["t0"], 2),
        "rank_source": src,
    }
    _state["n"] += 1
    try:
        import torch
    except Exception as e:
        rec.update({"cuda": False, "why": f"torch not importable ({type(e).__name__})"})
        _emit(rec, rank)
        return rec
    if not torch.cuda.is_available():
        rec.update({"cuda": False, "why": "torch.cuda.is_available() is False"})
        _emit(rec, rank)
        return rec
    try:
        dev = torch.cuda.current_device()
        torch.cuda.synchronize(dev)
        alloc = torch.cuda.memory_allocated(dev)
        peak = torch.cuda.max_memory_allocated(dev)
        reserved = torch.cuda.memory_reserved(dev)
        free_b, total_b = torch.cuda.mem_get_info(dev)
        last = _state["last_peak"].get(rank, 0)
        rec.update(
            {
                "cuda": True,
                "device": int(dev),
                "alloc_gb": round(alloc / GB, 3),
                "peak_gb": round(peak / GB, 3),
                "peak_delta_gb": round((peak - last) / GB, 3),
                "reserved_gb": round(reserved / GB, 3),
                "device_used_gb": round((total_b - free_b) / GB, 3),
                "device_total_gb": round(total_b / GB, 3),
                "top": _top_storages(torch),
            }
        )
        _state["last_peak"][rank] = peak
        if os.environ.get(ENV_RESET, "") == "1":
            torch.cuda.reset_peak_memory_stats(dev)
            rec["peak_reset"] = True
            _state["last_peak"][rank] = torch.cuda.memory_allocated(dev)
    except Exception as e:  # Record the error instead of failing the run.
        rec.update({"cuda": None, "why": f"{type(e).__name__}: {str(e)[:160]}"})
    if extra:
        rec["extra"] = {
            k: (v if isinstance(v, (int, float, str, bool)) or v is None else str(v)) for k, v in extra.items()
        }
    _emit(rec, rank)
    return rec


def reset() -> None:
    """Forget this process's mark history."""
    _state.update({"t0": None, "last_peak": {}, "n": 0})


def _emit(rec: Mapping[str, Any], rank: int) -> None:
    line = MARKER + " " + json.dumps(rec, sort_keys=True, default=str)
    try:
        print(line, file=sys.stderr, flush=True)
    except Exception:
        pass
    base = os.environ.get(ENV_FILE)
    if base:
        try:
            d = os.path.dirname(base)
            if d:
                os.makedirs(d, exist_ok=True)
            with open(f"{base}.rank{rank}.jsonl", "a", encoding="utf-8") as fh:
                fh.write(line + "\n")
        except Exception as e:
            print(f"{MARKER}_FILE_ERROR {type(e).__name__}: {str(e)[:160]}", file=sys.stderr, flush=True)


def fit_peak_vs_P(points: Mapping[Any, float]) -> dict:
    """Fit per-rank peak = a + b / P by least squares over {P: peak_gb}."""
    pts = {int(p): float(v) for p, v in points.items() if v is not None}
    if len(pts) < 2:
        raise ValueError(f"fit_peak_vs_P: expected peaks at >= 2 distinct values of P, got {sorted(pts)}")
    xs = [1.0 / p for p in sorted(pts)]
    ys = [pts[p] for p in sorted(pts)]
    n = len(xs)
    mx, my = sum(xs) / n, sum(ys) / n
    vx = sum((x - mx) ** 2 for x in xs)
    if vx == 0:
        raise ValueError("fit_peak_vs_P: all values of P are equal")
    b = sum((x - mx) * (y - my) for x, y in zip(xs, ys)) / vx
    a = my - b * mx
    fitted = {p: a + b / p for p in sorted(pts)}
    res = {p: round(pts[p] - fitted[p], 3) for p in sorted(pts)}
    ss_res = sum(v**2 for v in res.values())
    ss_tot = sum((y - my) ** 2 for y in ys)
    r2 = 1.0 - ss_res / ss_tot if ss_tot > 0 else 1.0
    return {
        "a": round(a, 3),
        "b": round(b, 3),
        "n": n,
        "residuals": res,
        "r2": round(r2, 4),
        "points": {p: pts[p] for p in sorted(pts)},
    }


def _main(argv: Sequence[str]) -> int:
    if len(argv) == 2 and argv[0] == "fit":
        print(json.dumps(fit_peak_vs_P(json.loads(argv[1])), indent=1, sort_keys=True))
        return 0
    print(__doc__, file=sys.stderr)
    return 2


if __name__ == "__main__":
    sys.exit(_main(sys.argv[1:]))
