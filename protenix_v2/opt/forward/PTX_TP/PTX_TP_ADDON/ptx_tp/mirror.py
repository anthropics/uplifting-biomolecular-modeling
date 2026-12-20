"""Log GPU memory at each phase of a job."""

from __future__ import annotations

import json
import os
import sys
import time
from typing import Optional


def _utc() -> str:
    return time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())


class PhaseLog:
    def __init__(self, path: str, rank: Optional[int] = None):
        self.rank = int(os.environ.get("RANK", "0")) if rank is None else rank
        if path.endswith(".jsonl"):
            self.path = path
        else:
            os.makedirs(path, exist_ok=True)
            self.path = os.path.join(path, f"phases_rank{self.rank}.jsonl")
        d = os.path.dirname(self.path)
        if d:
            os.makedirs(d, exist_ok=True)
        self.t0 = time.time()

    @classmethod
    def from_env(cls) -> "PhaseLog":
        return cls(os.environ.get("PTX_TP_PHASE_LOG", "out"))

    @staticmethod
    def cuda_mem(reset_peak: bool = False) -> dict:
        try:
            import torch

            if not torch.cuda.is_available():
                return {}
            G = float(2**30)
            d = {
                "alloc_GiB": round(torch.cuda.memory_allocated() / G, 3),
                "reserved_GiB": round(torch.cuda.memory_reserved() / G, 3),
                "max_alloc_GiB": round(torch.cuda.max_memory_allocated() / G, 3),
                "max_reserved_GiB": round(torch.cuda.max_memory_reserved() / G, 3),
            }
            free_b, total_b = torch.cuda.mem_get_info()
            d["dev_free_GiB"], d["dev_total_GiB"] = round(free_b / G, 3), round(total_b / G, 3)
            if reset_peak:
                torch.cuda.reset_peak_memory_stats()
            return d
        except Exception as e:  # torch absent or no device
            return {"err": repr(e)[:120]}

    def phase(self, name: str, reset_peak: bool = False, **extra) -> dict:
        rec = {
            "t": round(time.time(), 3),
            "dt": round(time.time() - self.t0, 3),
            "utc": _utc(),
            "rank": self.rank,
            "phase": name,
            "extra": extra,
            "cuda": self.cuda_mem(reset_peak=reset_peak),
        }
        with open(self.path, "a") as f:
            f.write(json.dumps(rec, default=str) + "\n")
        print(
            f"[ptx_tp phase r{self.rank}] {name} +{rec['dt']:.1f}s cuda={rec['cuda']} {extra if extra else ''}",
            file=sys.stderr,
            flush=True,
        )
        return rec
