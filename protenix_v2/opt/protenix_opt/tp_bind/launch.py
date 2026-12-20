"""Build torchrun commands with a file-based rendezvous and a loopback local address.

This avoids resolving the node's hostname.
"""

from __future__ import annotations

import sys
from typing import List, Optional

__all__ = ["torchrun_cmd", "LOCAL_ADDR", "RANK_MODULE", "NAME", "EVIDENCE"]

LOCAL_ADDR = "127.0.0.1"
RANK_MODULE = "ptx_tp.launch_core"
NAME = "torchrun_loopback"
EVIDENCE = f"TP-LAUNCH {NAME} rdzv=c10d@file local_addr={LOCAL_ADDR}"


def torchrun_cmd(
    nproc: int,
    rank_args: List[str],
    python: Optional[str] = None,
    extra: Optional[List[str]] = None,
    run_id: Optional[str] = None,
) -> List[str]:
    python = python or sys.executable
    if int(nproc) <= 1:
        return [python, "-m", RANK_MODULE, "--rank-side"] + list(rank_args)
    import uuid

    run_id = run_id or f"ptx2-{uuid.uuid4().hex[:12]}"
    sys.stderr.write(f"[protenix-opt] {EVIDENCE} run_id={run_id} nproc={int(nproc)}\n")
    sys.stderr.flush()
    return (
        [
            python, "-m", "torch.distributed.run", "--nnodes=1", f"--nproc_per_node={int(nproc)}",
            "--rdzv-backend=c10d", "--rdzv-endpoint=", "--rdzv-conf=store_type=file", f"--rdzv-id={run_id}",
            f"--local-addr={LOCAL_ADDR}", "--max-restarts=0",
        ]
        + list(extra or [])
        + ["-m", RANK_MODULE, "--rank-side"]
        + list(rank_args)
    )
