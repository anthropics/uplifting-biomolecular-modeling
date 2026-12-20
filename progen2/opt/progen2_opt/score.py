"""Score sequences in-process in mode `exact`, producing likelihood.py's result lines.

Left-to-right and right-to-left scores are averaged, as in likelihood.py L295-299.
"""

from __future__ import annotations

import importlib
import os
import sys
import time
from typing import List, Optional

from . import modes, report, stack
from .outputs import warn_of_dropped_characters, warn_of_odd_scores

PARTIAL_DETECTION = (
    "checks that the rotary embeddings match the original's, and that each sequence took two forward passes"
)
KIT_REFUSED = "KitRefused"
SANITY_DEFS, SANITY_FLAG = ("ce", "ll"), "sanity"
_STATE = {"model_index": 0}


def _forward_root_on_path() -> str:
    root = stack.kit_dir("forward")
    if root not in sys.path:
        sys.path.insert(0, root)
    return root


def kit_module():
    _forward_root_on_path()
    return importlib.import_module(modes.SCORING_KIT_MODULE)


def unsupported(model) -> Optional[str]:
    """Return why the fused kernels cannot handle this model, or None."""
    if {str(p.dtype) for p in model.parameters()} not in ({"torch.float16"}, {"torch.float32"}):
        return "the weights are neither all float16 nor all float32"
    if model.config.activation_function != "gelu_new" or model.config.rotary_dim is None:
        return "config.json has no rotary_dim, or an activation other than gelu_new"
    if any(type(block.mlp.act).__name__ != "NewGELUActivation" for block in model.transformer.h):
        return "transformers' gelu_new was replaced by another activation"
    ew = importlib.import_module(modes.EW_KIT_MODULE)
    if importlib.import_module("transformers").__version__ == ew.STACK["transformers"] and ew.stock_bytes()[1]:
        return "transformers/activations.py was edited"
    return None


def apply_kit(model, variant: str) -> dict:
    """Apply the scoring kit to a loaded model and summarize what it enabled."""
    kit = kit_module()
    up = stack.upstream_name(variant)
    if kit.applied_model() is not None:
        kit.remove(kit.applied_model())
    why = unsupported(model)
    try:
        rec = kit.apply(model, resident_fp16=False, ew=not why, size=up)
    except importlib.import_module(modes.EW_KIT_MODULE).KitRefused as e:  # The model is unchanged at this point.
        if model.device.type != "cuda":
            raise
        why = f"the custom kernels could not start ({e})"
        rec = kit.apply(model, resident_fp16=False, ew=False, size=up)
    _STATE["model_index"] += 1
    ew = rec.get("ew") or {}
    return {
        "kit": kit.KIT,
        "ew": bool(ew),
        "unsupported": why,
        "resident_fp16": False,
        "size": up,
        "model_index": _STATE["model_index"],
        "optimizations": list(modes.SCORING_OPTIMIZATIONS) + [f"ew:{n}" for n in (ew.get("levers") or [])],
        "notes": list(ew.get("notes") or []),
        "apply_record": rec,
    }


def stock_module(workdir: str):
    """Import upstream's likelihood module from the run directory."""
    return stack.import_stock("likelihood", workdir)


def boot(
    variant: str,
    workdir: str,
    seed: int = 42,
    fp16: bool = True,
    device: str = "cuda:0",
    rng_deterministic: bool = True,
):
    """Load the model and tokenizer with upstream's seeding and call order.

    The requested GPU is made current first because the kit runs on the current device.
    """
    lk = stock_module(workdir)
    import torch

    lk.set_env()
    stack.set_seed(lk, seed, rng_deterministic, device)
    dev = torch.device(device)
    if dev.type == "cuda" and dev.index is not None and dev.index != torch.cuda.current_device():
        torch.cuda.set_device(dev)
    t0 = time.monotonic()
    model = lk.create_model(ckpt=os.path.join(workdir, "checkpoints", stack.upstream_name(variant)), fp16=fp16).to(dev)
    tokenizer = lk.create_tokenizer_custom(file=os.path.join(workdir, "tokenizer.json"))
    return lk, model, tokenizer, dev, time.monotonic() - t0


def units_of(items: List[dict]) -> List[dict]:
    return [{"unit_key": it["item_id"], "seq": it["context"]} for it in items]


def block_of_row(row: dict) -> str:
    """Format an item's scores as the result lines of likelihood.py L298-299."""
    if not row.get("ok", True):
        return ""
    return f"ll_sum={row['ll_sum']}\nll_mean={row['ll_mean']}\n"


class _Untimed:
    """No-op replacement for print_time (likelihood.py L22-31) that keeps timings out of the results."""

    def __init__(self, desc):
        self.desc = desc

    def __enter__(self):
        return None

    def __exit__(self, *exc):
        return False


def stock_sanity_code(lk):
    """Compile the sanity section of likelihood.py main() from the upstream source."""
    import ast

    tree = ast.parse(open(lk.__file__, "r", encoding="utf-8").read(), filename=lk.__file__)
    main = next(n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == "main")
    body = [
        n
        for n in main.body
        if (isinstance(n, ast.FunctionDef) and n.name in SANITY_DEFS)
        or (isinstance(n, ast.If) and isinstance(n.test, ast.Attribute) and n.test.attr == SANITY_FLAG)
    ]
    if [type(n).__name__ for n in body] != ["FunctionDef", "FunctionDef", "If"]:
        raise RuntimeError(
            f"cannot find the expected sanity checks in likelihood.py (found {[type(n).__name__ for n in body]})"
        )
    return compile(ast.Module(body=body, type_ignores=[]), lk.__file__, "exec")


def run_stock_sanity(code, lk, model, tokenizer, device, upstream: str, fp16: bool, **names) -> str:
    """Run upstream's sanity section on this model and return its output."""
    import argparse
    import contextlib
    import io

    ns = dict(vars(lk))
    ns.update(
        model=model,
        tokenizer=tokenizer,
        device=device,
        args=argparse.Namespace(model=upstream, fp16=bool(fp16), sanity=True),
        print_time=_Untimed,
        **names,
    )
    buf = io.StringIO()
    with contextlib.redirect_stdout(buf):
        exec(code, ns)  # noqa: S102
    return buf.getvalue()


class Loaded:
    def __init__(self, **kw):
        self.__dict__.update(kw)
        self.n_ok = 0
        self.closed = False

    def close(self) -> dict:
        return finish(self)


class Scored:
    def __init__(self, block: str, row: dict, wall_s: float):
        self.block, self.row, self.wall_s = block, row, wall_s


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
    sanity: bool = False,
    rep: Optional[dict] = None,
) -> Loaded:
    """Load one model size with the kit applied and return a scoring handle."""
    variant = model if model in modes.VARIANTS else modes.variant_of_model(model)
    if rep is None:
        rep = stack.activate(
            "exact",
            variant,
            strict=True,
            route="score",
            device=device,
            outside_defaults=outside_defaults(fp16, rng_deterministic, device),
        )
    workdir = stack.workdir(variant)
    lk, mdl, tokenizer, dev, t_load = boot(
        variant, workdir, seed=rng_seed, fp16=fp16, device=device, rng_deterministic=rng_deterministic
    )
    rec = apply_kit(mdl, variant)
    rep["applied"], rep["apply_record"] = "configured", {k: v for k, v in rec.items() if k != "apply_record"}
    report.log_active(rep, rec["optimizations"], notes=rec["notes"])
    print(report.ready_line(variant, t_load), file=sys.stderr, flush=True)
    kit = kit_module()
    rep["partial"], rep["partial_detection"] = [], PARTIAL_DETECTION
    rot = kit.rotary_table_check(mdl)
    rep["rotary_check"] = rot
    if rot.get("n_mismatch"):
        rep["partial"].append(
            f"the rotary embeddings differ from the original's at {rot.get('n_mismatch')}/{rot.get('n')} sequence "
            f"lengths (starting with {rot.get('mismatch_lengths')})"
        )
    scorer = kit.Scorer(mdl, tokenizer, autocast=bool(fp16), max_rows=1)
    rep["scorer"] = {"autocast": bool(fp16), "max_rows": 1, "route": scorer.runner.record()["route"]}
    from .watch import Watch

    return Loaded(
        lk=lk,
        model=mdl,
        watch=Watch(mdl),
        unsupported=rec["unsupported"],
        tokenizer=tokenizer,
        device=dev,
        variant=variant,
        upstream_name=stack.upstream_name(variant),
        rep=rep,
        kit=kit,
        scorer=scorer,
        counters=dict.fromkeys(kit.COUNTERS, 0),
        seed=42 if rng_seed is None else int(rng_seed),
        fp16=bool(fp16),
        rng_deterministic=bool(rng_deterministic),
        t_load=t_load,
        record=rec,
        sanity_code=(stock_sanity_code(lk) if sanity else None),
    )


def score(h: Loaded, context: str, item_id: str = "item0000") -> Scored:
    """Score one item as a single likelihood.py run would.

    Items are never batched, since batched scores may not match upstream exactly.
    """
    warn_of_dropped_characters({None: context}, h.tokenizer)
    warn_of_odd_scores({None: context})
    # Disable the caller's autocast, since likelihood.py sets autocast itself.
    with h.lk.torch.cuda.device(h.device), h.lk.torch.autocast("cuda", enabled=False):
        return _score_one(h, context, item_id)


@stack.one_at_a_time
def _score_one(h: Loaded, context: str, item_id: str) -> Scored:
    try:
        return _attempt(h, context, item_id, optimized=True)
    except stack.RETRIED as e:
        if h.closed or not h.scorer.runner.served:
            raise
        return stack.retry(e, lambda: _attempt(h, context, item_id, optimized=False), h.device)


def _attempt(h: Loaded, context: str, item_id: str, optimized: bool) -> Scored:
    t0 = time.monotonic()
    pre = ""
    n_tok = len(h.tokenizer.encode(context).ids)
    if n_tok > h.scorer.n_positions:
        r = {"ok": False, "error": f"the sequence has {n_tok} tokens, but the model's limit is {h.scorer.n_positions}"}
    else:
        newest = h.kit.applied_model() is h.scorer.model
        if not newest:
            report.warn(
                "mostly using the original code, which is slower, because another scoring model was loaded later"
            )
        h.scorer.runner.model, h.scorer.runner.served = (
            h.model,
            optimized and newest and h.watch.serves(h.model, lambda: h.unsupported),
        )
        if h.sanity_code is not None:
            random = h.lk.random.Random(h.seed)  # Re-seed for each item to match the random state of a fresh process.
            with h.kit.fused_kernels(h.scorer.runner.served):
                pre = run_stock_sanity(
                    h.sanity_code, h.lk, h.model, h.tokenizer, h.device, h.upstream_name, h.fp16, random=random
                )
        before = h.kit.counters_snapshot()
        rows, meta = h.scorer.score_T(units_of([{"item_id": item_id, "context": context}]))
        for name, count in h.kit.counters_delta(before).items():
            h.counters[name] += count
        r = rows[0] if rows else {"ok": False, "error": "no score was returned"}
    h.n_ok += int(bool(r.get("ok")))
    return Scored((pre + block_of_row(r)) if r.get("ok") else "", r, time.monotonic() - t0)


def finish(h: Loaded) -> dict:
    """Check the kit's forward-pass counters and close the handle."""
    if h.closed:
        return dict(h.rep.get("counted_path") or {}, partial=list(h.rep.get("partial") or []))
    h.closed = True
    kit, rep = h.kit, h.rep
    rep["counters"] = kit.counters_snapshot()
    forwards = 2 * h.n_ok
    delta = h.counters
    try:
        kit.assert_counted_path(delta, n_forwards=forwards)
    except kit.KitRefused as e:
        rep["partial"].append(f"internal error: {e}")
    rep["counted_path"] = {"units": h.n_ok, "forwards": forwards, "counters": delta, "complete": not rep["partial"]}
    if not rep["partial"]:
        report.status(report.score_ok_line(h.n_ok, forwards, delta))
    if kit.applied_model() is h.scorer.model:
        kit.remove(h.scorer.model)
    h.model = h.scorer = h.watch = None
    return dict(rep["counted_path"], partial=list(rep["partial"]))


def run_items(
    items: List[dict],
    variant: str,
    rep: dict,
    emit,
    seed: int = 42,
    fp16: bool = True,
    device: str = "cuda:0",
    rng_deterministic: bool = True,
    sanity: bool = False,
) -> dict:
    """Score items with one loaded model and return the run summary."""
    h = load(
        variant, fp16=fp16, device=device, rng_seed=seed, rng_deterministic=rng_deterministic, sanity=sanity, rep=rep
    )
    for it in items:
        r = _score_one(h, it["context"], it["item_id"])
        emit(it, r.block)
        print(
            report.item_line(it["item_id"], r.wall_s) + ("" if r.row.get("ok") else f" FAILED {r.row.get('error')}"),
            file=sys.stderr,
            flush=True,
        )
    n_ok = h.n_ok
    report.note_items(len(items))
    fin = finish(h)
    return {
        "n_items": len(items),
        "n_complete": n_ok,
        "rc": 0 if n_ok == len(items) else 1,
        "t_load_s": h.t_load,
        "partial": fin["partial"],
        "on": list(h.record["optimizations"]),
        "notes": list(h.record["notes"]),
    }
