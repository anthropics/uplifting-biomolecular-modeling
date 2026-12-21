"""In-process ProGen2 sampling for mode `exact`."""

from __future__ import annotations

import contextlib
import importlib
import os
import sys
import time
from typing import List, Optional

from . import modes, report, stack
from .outputs import SAMPLE_DEFAULTS, warn_of_dropped_characters

OUT_OF_MEMORY = "OutOfMemory"


def kit_module():
    """Import the generation kit, adding its directory to sys.path."""
    d = stack.kit_dir("serving")
    if d not in sys.path:
        sys.path.insert(0, d)
    return importlib.import_module(modes.GENERATION_MODULE)


def stock_module(workdir: str):
    """Import upstream's `sample` module from the run directory."""
    return stack.import_stock("sample", workdir)


def outside_defaults(fp16: bool, rng_deterministic: bool, device: str) -> list:
    out = []
    if not fp16:
        out.append("fp16=false")
    if not rng_deterministic:
        out.append("rng_deterministic=false")
    if str(device) not in ("cuda:0", "cuda") and str(device).split(":")[0] != "cpu":
        out.append(f"device={device}")
    return out


def load(
    model: str,
    *,
    fp16: bool = True,
    device: str = "cuda:0",
    rng_seed: int = 42,
    rng_deterministic: bool = True,
    max_length: int = SAMPLE_DEFAULTS["max_length"],
    shapes=None,
    sanity: bool = True,
    rep: Optional[dict] = None,
):
    """Load a ProGen2 model with the decode optimizations and return its handle."""
    variant = model if model in modes.VARIANTS else modes.variant_of_model(model)
    if rep is None:
        rep = stack.activate(
            "exact",
            variant,
            strict=True,
            route="sample",
            device=device,
            outside_defaults=outside_defaults(fp16, rng_deterministic, device),
        )
    t0 = time.monotonic()
    wd = stack.workdir(variant)
    up = stack.upstream_name(variant)
    shapes = [(int(shp[0]), int(shp[1])) for shp in (shapes or [])]
    L = max(shp[1] for shp in shapes) if shapes else int(max_length)
    kit = kit_module()
    h = kit.load(
        stock_module(wd),
        up,
        wd,
        fp16=bool(fp16),
        device=str(device),
        rng_seed=rng_seed,
        rng_deterministic=bool(rng_deterministic),
        max_length=L,
        sanity=bool(sanity),
    )
    planned, got = report.route_on(rep, "sample"), list(h.levers)
    if sorted(planned) != sorted(got):  # Raise if any optimization is missing or unexpected.
        missing = [(name, "it was not set up when the model loaded") for name in planned if name not in got] + [
            (name, "it is not part of this mode") for name in got if name not in planned
        ]
        line = report.refused_line(
            f"{report.cannot_run_words(missing)}. Nothing was generated", "exact", variant, "sample"
        )
        print(line, file=sys.stderr, flush=True)
        rep.update(active=False, refused=line)
        h.close()
        raise stack.ActivationError(line)
    rep["applied"] = "configured"
    report.log_active(rep, got)
    h.variant, h.rep = variant, rep
    if shapes:
        with contextlib.suppress(*stack.RETRIED):  # Each item tries again, and reports the error.
            h.hold(shapes)
    report.status(report.load_line(variant, h.load_s, h.held_batches(), h.kit.S.max_slots))
    print(report.ready_line(variant, time.monotonic() - t0), file=sys.stderr, flush=True)
    return h


class Sampled:
    """Result of one `sample` call: output text, token ids and stats."""

    def __init__(self, block: str, ids, record: dict):
        self.block, self.ids, self.record = block, ids, record


@stack.one_at_a_time
def sample(
    h,
    context: str = SAMPLE_DEFAULTS["context"],
    max_length: int = SAMPLE_DEFAULTS["max_length"],
    num_samples: int = SAMPLE_DEFAULTS["num_samples"],
    rng_seed: Optional[int] = None,
    t: float = SAMPLE_DEFAULTS["t"],
    p: float = SAMPLE_DEFAULTS["p"],
    rng_deterministic: bool = True,
) -> Sampled:
    """Run one sampling call on a loaded handle."""
    warn_of_dropped_characters({None: str(context)}, h.tokenizer)
    with h.torch.cuda.device(h.device):
        r = h.unit(
            context=str(context),
            max_length=int(max_length),
            num_samples=int(num_samples),
            rng_seed=rng_seed,
            t=float(t),
            p=float(p),
            rng_deterministic=bool(rng_deterministic),
        )
    return Sampled(r["block"], r["ids"], r["record"])


def close(h) -> dict:
    """Release the handle's KV caches."""
    return h.close()


def run_items(items: List[dict], variant: str, rep: dict, emit, settings: dict) -> dict:
    """Load the model, sample each item, and return a summary."""
    shapes = [(int(it["num_samples"]), int(it["max_length"])) for it in items]
    options = dict(
        fp16=settings["fp16"],
        device=settings["device"],
        rng_deterministic=settings["rng_deterministic"],
        shapes=shapes,
        sanity=settings["sanity"],
        rep=rep,
    )
    h = load(variant, **options)
    n_ok = 0
    for it in items:
        t0 = time.monotonic()
        try:
            # Upstream randomly initializes missing weights from the seed, so reload for each item.
            if getattr(h, "drew_weights", False):
                h.close()
                h = load(variant, rng_seed=it["rng_seed"], **options)
            r = h.unit(
                context=it["context"],
                max_length=it["max_length"],
                num_samples=it["num_samples"],
                rng_seed=it["rng_seed"],
                t=it["t"],
                p=it["p"],
                rng_deterministic=settings["rng_deterministic"],
            )
        except (RuntimeError, ValueError, AssertionError) as e:
            emit(it, "")
            print(
                report.item_line(it["item_id"], time.monotonic() - t0) + f" FAILED {str(e)[:600]}",
                file=sys.stderr,
                flush=True,
            )
            continue
        emit(it, r["block"])
        n_ok += 1
        print(report.item_line(it["item_id"], time.monotonic() - t0), file=sys.stderr, flush=True)
        report.status(report.peak_line(it["item_id"], *h.peak_gib(), os.getpid()))
    report.note_items(len(items))
    return {
        "n_items": len(items),
        "n_complete": n_ok,
        "rc": 0 if n_ok == len(items) else 1,
        "load_s": h.load_s,
        "held": h.held,
        "on": list(h.levers),
    }
