"""GPU numerics and NCCL launcher tests for opt_core.mem.rowpair.

Usage (needs two or more GPUs):
    python tests/test_rowpair_numerics_gpu.py
"""

from __future__ import annotations

import json
import os
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))
sys.path.insert(0, HERE)

import test_rowpair_logic as L  # noqa: E402
from opt_core.mem.rowpair import NGpuRefused, launch, refuse_unless_visible, visible_gpus  # noqa: E402


def _gpu(P, entry, *args, **kw):
    return launch.run_sharded(P, entry, *args, mode="big", nccl_timeout_s=300, run_timeout_s=1200, **kw)


def _entry_binding():
    import torch
    from opt_core.mem.rowpair import dist as D

    P, r = D.world()
    x = torch.full((3,), float(r), device="cuda")
    lay = D.Layout(3 * P, P, r, B=3)
    g = D.all_gather_rows(x, lay)
    return {
        "rank": r,
        "P": P,
        "current_device": torch.cuda.current_device(),
        "backend": torch.distributed.get_backend(),
        "gather_ok": bool(torch.equal(g.cpu(), torch.arange(P).repeat_interleave(3).float())),
    }


def _entry_nccl_fail():
    import torch
    from opt_core.mem.rowpair import dist as D

    P, r = D.world()
    if r == 1:
        raise RuntimeError("rank one fails before the collective")
    lay = D.Layout(256, P, r)
    # Rank 0 blocks here until teardown or the NCCL timeout.
    D.all_gather_rows(torch.zeros((lay.R, 4), device="cuda"), lay)
    return "unreachable"


def _with_tf32(flag: bool, entry, *args):
    import torch

    torch.backends.cuda.matmul.allow_tf32 = bool(flag)
    torch.backends.cudnn.allow_tf32 = bool(flag)
    return entry(*args)


def _b_for(N, P, B):
    """Return a row-block size up to B that shards N across P, or B if Layout.auto fails."""
    from opt_core.mem.rowpair.dist import Layout

    try:
        return Layout.auto(N, P, 0, candidates=tuple(b for b in (128, 64, 32, 16) if b <= B)).B
    except Exception:  # noqa: BLE001
        return B


def main():
    import torch

    results, fails = [], []
    K = visible_gpus()
    print(f"visible_gpus={K} names={[torch.cuda.get_device_name(i) for i in range(K)]} torch={torch.__version__}")
    assert K >= 2, "needs >= 2 CUDA devices"
    try:
        refuse_unless_visible(K + 1)
        fails.append("visible refusal did not fire")
    except NGpuRefused as e:
        assert e.reason == f"refused: not enough visible GPUs: n_gpu={K + 1} visible={K}", e.reason
        print("PASS refusal", e.reason)
    b = _gpu(2, _entry_binding)
    assert b["backend"] == "nccl" and b["current_device"] == 0 and b["gather_ok"], b
    print("PASS nccl binding", b)
    t0 = time.monotonic()
    try:
        _gpu(2, _entry_nccl_fail)
        fails.append("nccl failure not raised")
    except launch.RankFailed as e:
        assert e.rank == 1 and e.event == "rank_failed", (e.rank, e.event)
        print(f"PASS nccl rank failure teardown in {time.monotonic() - t0:.1f}s")
    assert time.monotonic() - t0 < 120
    import multiprocessing

    assert not multiprocessing.active_children()

    def run(name, P, entry, *args):
        t1 = time.monotonic()
        try:
            res = _gpu(P, entry, *args)
            res["wall_s"] = round(time.monotonic() - t1, 1)
            res["name"] = name
            print("RESULT " + json.dumps(res, sort_keys=True, default=str))
            results.append(res)
            if not res.get("ok"):
                fails.append(name)
        except Exception as e:  # noqa: BLE001
            print(f"FAIL {name} {e!r}"[:2000])
            fails.append(name)

    for P in [p for p in (2, 4, 8) if p <= K]:
        for case in ("gathers", "transpose", "ring"):
            for N, B in ((512, 128), (1000, 64)):
                run(f"dist/{case}/P{P}/N{N}/B{B}", P, L._entry_dist, case, N, B)
        for tf32 in (False, True):
            for dt in ("float32", "bfloat16"):
                if dt == "bfloat16" and tf32:
                    continue
                for N, C, B, RA, RB in ((256, 128, 128, 128, 128), (512, 128, 128, 128, 64), (1024, 64, 128, 256, 128)):
                    run(
                        f"trimul/P{P}/N{N}/C{C}/RA{RA}/RB{RB}/{dt}/tf32={tf32}", P, _with_tf32, tf32, L._entry_trimul,
                        N, C, _b_for(N, P, B), min(RA, N // P), RB, dt,
                    )
        for dt in ("float32", "bfloat16"):
            for N, C, H, B, q in ((256, 128, 4, 128, 0), (256, 128, 4, 128, 64), (512, 64, 4, 128, 128)):
                run(
                    f"triatt/P{P}/N{N}/C{C}/H{H}/q{q}/{dt}", P, _with_tf32, False, L._entry_triatt, N, C, H,
                    _b_for(N, P, B), q, dt,
                )
            for N, C, B in ((512, 128, 128), (1000, 128, 64)):
                run(
                    f"transition/P{P}/N{N}/C{C}/{dt}", P, _with_tf32, False, L._entry_transition, N,
                    C, _b_for(N, P, B), dt,
                )
        for finish in ("exact", "rowsum"):
            for N, nch, B in ((512, 3, 128), (1000, 5, 64)):
                run(
                    f"confidence/P{P}/N{N}/chains{nch}/{finish}", P, _with_tf32, False, L._entry_confidence, N, nch,
                    _b_for(N, P, B), finish,
                )
        run(f"bcast/P{P}", P, _with_tf32, False, L._entry_bcast)
    print("TOLTABLE " + json.dumps([{k: r.get(k) for k in ("name", "ok", "metrics")} for r in results], default=str))
    print(f"SUMMARY ran={len(results) + 3} failed={len(fails)}")
    for f in fails:
        print("FAILED", f)
    return 1 if fails else 0


if __name__ == "__main__":
    sys.exit(main())


def test_gpu_numerics_is_a_script_for_a_multi_gpu_box():
    import pytest

    pytest.skip("script: `python tests/test_rowpair_numerics_gpu.py` on two or more GPUs")
