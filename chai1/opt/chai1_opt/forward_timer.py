"""Time each Chai-1 fold with CUDA syncs around `run_folding_on_context`.

Peak memory stats are reset at the start of each fold.
"""

import os
import sys
import time
from typing import List, Optional

PHRASE = "(run_folding_on_context, cuda-synced)"
LOG: List[dict] = []
LEVER = "forward_timer"
GIB = float(2**30)


def line(prefix: str, item: str, out: str, tokens, crop, forward_s: float) -> str:
    return f"{prefix} FORWARD item={item} out={out} tokens={tokens} crop={crop} forward_s={forward_s:.3f} {PHRASE}"


def _allocator():
    import torch

    return torch.cuda if torch.cuda.is_available() else None


def reset_peak() -> bool:
    cuda = _allocator()
    if cuda is None:
        return False
    cuda.reset_peak_memory_stats()
    return True


def read_peak() -> Optional[dict]:
    """Return peak allocated and reserved GiB since `reset_peak`, or None without CUDA."""
    cuda = _allocator()
    if cuda is None:
        return None
    return {"alloc_gib": cuda.max_memory_allocated() / GIB, "reserved_gib": cuda.max_memory_reserved() / GIB}


def _tokens_and_crop(feature_context):
    tokens = crop = "na"
    try:
        tokens = int(feature_context.structure_context.num_tokens)
    except Exception:  # noqa: BLE001
        return tokens, crop
    try:
        from chai_lab.data.collate.utils import AVAILABLE_MODEL_SIZES, pad_size

        crop = int(pad_size(tokens, AVAILABLE_MODEL_SIZES))
    except Exception:  # noqa: BLE001  # pad_size raises for inputs above the largest model size.
        crop = "na"
    return tokens, crop


def install(chai1_mod, prefix: str, stream=None) -> bool:
    """Wrap `run_folding_on_context` with a timer, or return False if already wrapped."""
    cur = chai1_mod.run_folding_on_context
    if getattr(cur, "chai1_opt_lever", "") == LEVER:
        return False
    orig = cur

    def run_folding_on_context(feature_context, *args, **kw):
        import torch

        sync = torch.cuda.is_available()
        out_dir = kw.get("output_dir")
        reset_peak()  # Reset peak memory stats so they cover only this fold.
        if sync:
            torch.cuda.synchronize()
        t0 = time.perf_counter()
        result = orig(feature_context, *args, **kw)
        if sync:
            torch.cuda.synchronize()
        dt = time.perf_counter() - t0
        tokens, crop = _tokens_and_crop(feature_context)
        out = os.fspath(out_dir) if out_dir is not None else "na"
        rec = {
            "item": os.path.basename(os.path.dirname(out.rstrip("/"))) or "na" if out != "na" else "na",
            "out": os.path.basename(out.rstrip("/")) if out != "na" else "na",
            "tokens": tokens,
            "crop": crop,
            "forward_s": round(dt, 3),
        }
        LOG.append(rec)
        s = stream if stream is not None else sys.stderr
        if os.environ.get("MODEL_OPT_VERBOSE") == "1":
            s.write(line(prefix, rec["item"], rec["out"], tokens, crop, dt) + "\n")
        s.flush()
        return result

    run_folding_on_context.chai1_opt_lever = LEVER
    run_folding_on_context.__wrapped__ = orig
    chai1_mod.run_folding_on_context = run_folding_on_context
    return True


def uninstall(chai1_mod) -> None:
    cur = chai1_mod.run_folding_on_context
    if getattr(cur, "chai1_opt_lever", "") == LEVER:
        chai1_mod.run_folding_on_context = cur.__wrapped__


def last(n: int = 1) -> List[dict]:
    return LOG[-n:] if n > 0 else []


def total_s() -> float:
    return round(sum(r["forward_s"] for r in LOG), 3)


def tally_fields() -> List[str]:
    return [f"forward_calls={len(LOG)} forward_s_total={total_s()}"] if LOG else []
