"""ProGen2 likelihood scoring kit, as in likelihood.py `ll()`.

Caches rotary tables per device, batches equal-length sequences in both directions without padding,
and overlaps host work with the GPU. Optionally casts Linear weights to fp16 once, rather than
through torch.autocast's cached_cast on every forward. Scores combine both directions following
likelihood.py's convention.
"""

from __future__ import annotations

import contextlib
import hashlib
import queue
import threading

import numpy as np
import torch

from progen2_engines.progen2.score import route

KIT = "fast_scoring"
ARM = "v0-score"
ROUTE = "likelihood"
COUNTERS = {
    "calls": 0,
    "eager": 0,
    "refusals": 0,
    "rot_builds": 0,
    "rot_hits": 0,
    "batches": 0,
    "post_rows": 0,
    "d2h": 0,
    "host_rows": 0,
    "ew_asserts": 0,
}
EXPECTED_PER_FORWARD = {"calls": 1, "eager": 1}
MAX_ROWS_DEFAULT = 64
_state = {
    "applied": False,
    "orig": None,
    "mp": None,
    "tables": {},
    "n_positions": None,
    "model": None,
    "fp32_linears": {},
    "resident_fp16": False,
    "ew": None,
    "ew_tables_checked": None,
}


class KitRefused(RuntimeError):
    pass


def counters_snapshot() -> dict:
    return dict(COUNTERS)


def counters_delta(before: dict) -> dict:
    return {k: COUNTERS[k] - before.get(k, 0) for k in COUNTERS}


def reset_counters() -> None:
    for k in COUNTERS:
        COUNTERS[k] = 0


def assert_counted_path(delta: dict, n_forwards: int) -> None:
    """Check that `delta` records exactly `n_forwards` forward passes and zero `refusals`."""
    want = {k: v * int(n_forwards) for k, v in EXPECTED_PER_FORWARD.items()}
    want["refusals"] = 0
    bad = {k: (delta.get(k), v) for k, v in want.items() if delta.get(k) != v}
    if bad:
        raise KitRefused(f"unexpected number of forward passes (got, expected): {bad}")


def sha256_bytes(a) -> str:
    a = a.detach().cpu().contiguous().numpy() if torch.is_tensor(a) else np.ascontiguousarray(a)
    return hashlib.sha256(a.tobytes()).hexdigest()


def _tables(x, dim: int):
    key = (str(x.device), int(dim))
    ent = _state["tables"].get(key)
    if ent is None:
        n = int(_state["n_positions"])
        sin, cos = _state["orig"](x, 1, seq_len=n)
        ent = {"sin": sin, "cos": cos, "n": n, "sin_sha": sha256_bytes(sin), "cos_sha": sha256_bytes(cos)}
        _state["tables"][key] = ent
        COUNTERS["rot_builds"] += 1
    COUNTERS["rot_hits"] += 1
    return ent


def _fixed_pos_embedding_resident(x, seq_dim=1, seq_len=None):
    """Return cached rotary (sin, cos) tables sliced to seq_len.

    Follows modeling_progen.fixed_pos_embedding's contract (L39-44).
    """
    dim = x.shape[-1]
    if seq_len is None:
        seq_len = x.shape[seq_dim]
    ent = _tables(x, dim)
    if seq_len > ent["n"]:
        COUNTERS["refusals"] += 1
        raise KitRefused(f"the sequence has {seq_len} tokens, but the model's limit is {ent['n']}")
    return ent["sin"][:seq_len], ent["cos"][:seq_len]


def _ew_apply(model, size: str, levers=None) -> dict:
    """Prepare fused_ops's fused kernels and return a summary."""
    from progen2_engines.progen2.kits import fused_ops as ew

    kw = {"size": size}
    if levers is not None:
        kw["levers"] = tuple(levers)
    rec = ew.apply(model, **kw)
    _state["ew"] = ew
    return {
        "levers": list(rec["levers"]),
        "notes": list(rec.get("notes") or []),
        "stock_bytes": rec.get("stock_bytes"),
    }


def ew_tables_check() -> dict:
    """Check that fused_ops's rotary tables match ours byte for byte."""
    ew = _state["ew"]
    if ew is None:
        return {"composed": False}
    theirs = ew.stamp()["rotary_tables"]
    mine = {
        f"{k[0]}/rd{k[1]}": {"cos_sha256": v["cos_sha"], "sin_sha256": v["sin_sha"], "rows": v["n"]}
        for k, v in _state["tables"].items()
    }
    if not theirs:
        raise KitRefused("the custom attention kernels did not run, so there are no rotary embeddings to check")
    for key, t in theirs.items():
        m = mine.get(key)
        if m is None or m != t:
            raise KitRefused(f"the custom kernels' rotary embeddings differ from the original's at {key}: {t} vs {m}")
    rec = {"composed": True, "equal": True, "tables": theirs}
    _state["ew_tables_checked"] = rec
    return rec


def ew_assert_path(snap: dict, n_forwards: int, autocast: bool) -> None:
    ew = _state["ew"]
    if ew is not None:
        ew.assert_counted_path(ew.counters_delta(snap), n_forwards=n_forwards, autocast=autocast)
        COUNTERS["ew_asserts"] += 1


def fused_kernels(enabled: bool = True):
    return _state["ew"].bound() if enabled and _state["ew"] is not None else contextlib.nullcontext()


def ew_snapshot():
    ew = _state["ew"]
    return ew.counters_snapshot() if ew is not None else None


def apply(model, resident_fp16: bool = False, ew: bool = False, size: str = None, ew_levers=None) -> dict:
    """Build cached rotary tables, optionally casting Linear weights to fp16."""
    import models.progen.modeling_progen as mp

    if _state["applied"]:
        raise KitRefused("the scoring optimizations are already applied")
    ew_rec = None
    if ew:
        if not size:
            raise KitRefused("ew=True also needs the size argument")
        ew_rec = _ew_apply(model, size, ew_levers)
    f = mp.fixed_pos_embedding
    _state.update(
        orig=f,
        mp=mp,
        n_positions=int(model.config.n_positions),
        model=model,
        tables={},
        fp32_linears={},
        resident_fp16=False,
    )
    _state["applied"] = True
    attn = model.transformer.h[0].attn
    dim = attn.rotary_dim if attn.rotary_dim is not None else attn.head_dim
    dev = next(model.parameters()).device
    ent = _tables(torch.zeros((1, 1, 1, dim), device=dev), dim)
    fp16_rec = {"enabled": False, "n_linear_cast": 0}
    if resident_fp16:
        n = 0
        for name, mod in model.named_modules():
            if isinstance(mod, torch.nn.Linear) and mod.weight.dtype == torch.float32:
                w, b = mod.weight.data, (mod.bias.data if mod.bias is not None else None)
                _state["fp32_linears"][name] = (w, b)
                mod.weight.data = w.to(torch.float16)  # Cast once here, as autocast would on every forward.
                if b is not None:
                    mod.bias.data = b.to(torch.float16)
                assert mod.weight.data.stride() == w.stride(), (name, mod.weight.data.stride(), w.stride())
                n += 1
        _state["resident_fp16"] = True
        fp16_rec = {
            "enabled": True,
            "n_linear_cast": n,
            "sample_stride": {
                k: list(model.get_submodule(k).weight.stride()) for k in list(_state["fp32_linears"])[:2]
            },
        }
    return {
        "kit": KIT,
        "arm": ARM,
        "rotary_dim": int(dim),
        "n_positions": _state["n_positions"],
        "device": str(dev),
        "tables": {
            f"{k[0]}:{k[1]}": {"n": v["n"], "sin_sha256": v["sin_sha"], "cos_sha256": v["cos_sha"]}
            for k, v in _state["tables"].items()
        },
        "resident_fp16": fp16_rec,
        "ew": ew_rec,
        "composition": (
            "the custom kernels, then the cached rotary embeddings; "
            "the kernels keep their own copy, which is checked after the first forward pass"
            if ew
            else None
        ),
    }


def applied_model():
    """Return the model that the optimizations are applied to, or None."""
    return _state["model"]


def remove(model=None) -> dict:
    if not _state["applied"]:
        raise KitRefused("the scoring optimizations are not applied")
    if _state["ew"] is not None and model is not None:
        _state["ew"].release(model)
        _state["ew"] = None
    mp = _state["mp"]
    n_restored = 0
    if _state["resident_fp16"] and model is not None:
        for name, (w, b) in _state["fp32_linears"].items():
            mod = model.get_submodule(name)
            mod.weight.data = w
            if b is not None:
                mod.bias.data = b
            n_restored += 1
    _state["ew_tables_checked"] = None
    _state.update(applied=False, orig=None, mp=None, tables={}, model=None, fp32_linears={}, resident_fp16=False)
    return {
        "restored": True,
        "fixed_pos_embedding_is_stock": mp.fixed_pos_embedding.__module__ == mp.__name__,
        "n_linear_restored": n_restored,
    }


def rotary_table_check(model, max_len: int = None) -> dict:
    """Compare cached rotary slices with upstream's for every length up to max_len."""
    from progen2_engines.compare.bit_equal import bit_equal

    attn = model.transformer.h[0].attn
    dim = attn.rotary_dim if attn.rotary_dim is not None else attn.head_dim
    n = int(max_len or _state["n_positions"])
    x = torch.zeros((1, 1, 1, dim), device=next(model.parameters()).device, dtype=next(model.parameters()).dtype)
    ok, bad = 0, []
    for L in range(1, n + 1):
        s0, c0 = _state["orig"](x, 1, seq_len=L)
        s1, c1 = _fixed_pos_embedding_resident(x, 1, seq_len=L)
        if bit_equal(s0, s1) and bit_equal(c0, c1):
            ok += 1
        else:
            bad.append(L)
    return {"n": n, "equal": ok, "n_mismatch": len(bad), "mismatch_lengths": bad[:20]}


class Runner:
    """Run the patched model eagerly under no_grad and optional autocast."""

    def __init__(self, model, *, autocast: bool):
        if not _state["applied"] or _state["model"] is not model:
            raise KitRefused("call apply(model) first")
        if _state["resident_fp16"] and not autocast:
            raise KitRefused("resident_fp16=True needs autocast, or the results would change")
        self.model, self.autocast = model, bool(autocast)
        self.served = True  # False runs upstream's forward, for example on a modified model.
        self.device = next(model.parameters()).device

    def _ctx(self):
        return torch.autocast("cuda", torch.float16, enabled=self.autocast, cache_enabled=False)

    def _forward(self, ids):
        with torch.no_grad(), self._ctx(), fused_kernels(self.served):
            if self.served:
                return self.model(input_ids=ids, use_cache=False).logits
            return torch.stack([self.model(row, labels=row).logits for row in ids])

    def run(self, ids_host: torch.Tensor):
        """Run one forward on pinned int64 ids [B, L] and return (logits, ids_dev)."""
        COUNTERS["calls"] += 1
        ids_dev = ids_host.to(self.device, non_blocking=True)
        COUNTERS["eager"] += 1
        snap = ew_snapshot() if self.served else None
        logits = self._forward(ids_dev)
        if snap is not None:
            ew_assert_path(snap, 1, self.autocast)
            if _state["ew_tables_checked"] is None:
                ew_tables_check()
        return logits, ids_dev

    def record(self) -> dict:
        return {"autocast": self.autocast, "route": "eager"}


rows_for_unit = route.rows_for_unit
bucket_rows = route.bucket_rows


def post_rows(logits, tg_dev, n_keep: int):
    """Return per-row cross-entropy [B, 2] (sum, mean) over the amino-acid logits.

    Computes cross_entropy per row on the same strided view as likelihood.py.
    """
    B = logits.shape[0]
    lg = logits[:, :n_keep, route.FIRST_TOKEN : route.LAST_TOKEN + 1]
    ce = []
    for b in range(B):
        l_b = lg[b]
        t_b = tg_dev[b]
        ce.append(
            torch.nn.functional.cross_entropy(
                input=l_b.view(-1, l_b.size(-1)),
                target=t_b.view(-1),
                weight=None,
                size_average=None,
                reduce=None,
                reduction='sum',
            )
        )
        ce.append(
            torch.nn.functional.cross_entropy(
                input=l_b.view(-1, l_b.size(-1)),
                target=t_b.view(-1),
                weight=None,
                size_average=None,
                reduce=None,
                reduction='mean',
            )
        )
    COUNTERS["post_rows"] += B
    return torch.stack(ce).view(B, 2)


class _Set:
    """Pinned host buffers for one batch, reused once its event completes."""

    @torch.inference_mode(False)  # Keep buffers writable outside inference mode.
    def __init__(self, max_rows: int, max_len: int, pin: bool = True):
        def buf(shape, dtype):
            t = torch.empty(shape, dtype=dtype, device="cpu")
            return t.pin_memory() if pin else t

        self.ids = buf((max_rows, max_len), torch.long)
        self.tg = buf((max_rows, max_len), torch.long)
        self.ce = buf((max_rows, 2), torch.float32)
        self.event = None
        self.meta = None


class _NoEvent:
    """CPU substitute for torch.cuda.Event."""

    def record(self, stream=None):
        pass

    def synchronize(self):
        pass

    def elapsed_time(self, other):
        return float("nan")


class Scorer:
    """Score sequences in batches grouped by length, overlapping host work with the GPU."""

    def __init__(
        self,
        model,
        tokenizer,
        *,
        autocast: bool,
        n_sets: int = 4,
        max_rows: int = MAX_ROWS_DEFAULT,
        max_tokens: int = None,
    ):
        self.model, self.tokenizer = model, tokenizer
        self.runner = Runner(model, autocast=autocast)
        self.n_positions = int(model.config.n_positions)
        self.max_rows, self.max_tokens, self.n_sets = int(max_rows), max_tokens, int(n_sets)
        self.cuda = self.runner.device.type == "cuda"
        self.sets, self.batch_clock = [], []

    def _event(self, timing: bool = False):
        return torch.cuda.Event(enable_timing=timing) if self.cuda else _NoEvent()

    def _sync(self):
        if self.cuda:
            torch.cuda.synchronize()

    def _ensure_sets(self, max_len: int):
        if not self.sets or self.sets[0].ids.shape[1] < max_len:
            self.sets = [_Set(self.max_rows, max_len, pin=self.cuda) for _ in range(self.n_sets)]
            self.free = queue.Queue()
            for s in self.sets:
                self.free.put(s)

    def run_batches(self, batches: list, on_rows) -> dict:
        """Run all batches, passing each batch's results to on_rows from a host thread."""
        if not batches:
            return {"n_batches": 0}
        max_len = max(b["L"] for b in batches)
        self._ensure_sets(max_len)
        work = queue.Queue(maxsize=self.n_sets)
        errors = []

        def host_loop():
            while True:
                item = work.get()
                if item is None:
                    return
                st, meta = item
                try:
                    st.event.synchronize()
                    B, n = meta["B"], meta["n_keep"]
                    ce = st.ce[:B].numpy().copy()
                    results = []
                    for b, r in enumerate(meta["rows"]):
                        results.append(
                            {
                                "unit_key": r["unit_key"],
                                "part": r["part"],
                                "n_keep": n,
                                "L": meta["L"],
                                "B": B,
                                "ce_sum": float(ce[b, 0]),
                                "ce_mean": float(ce[b, 1]),
                            }
                        )
                        COUNTERS["host_rows"] += 1
                    on_rows(results)
                except Exception as e:  # Report every row of a failed batch as an error.
                    errors.append((meta, f"{type(e).__name__}: {e}"))
                    on_rows(
                        [
                            {
                                "unit_key": r["unit_key"],
                                "part": r["part"],
                                "ok": False,
                                "error": f"{type(e).__name__}: {e}",
                            }
                            for r in meta["rows"]
                        ]
                    )
                finally:
                    self.free.put(st)

        th = threading.Thread(target=host_loop, daemon=True)
        th.start()
        stream = torch.cuda.current_stream() if self.cuda else None
        clocks = []
        try:
            for bi, batch in enumerate(batches):
                rows, L, n_keep, B = batch["rows"], batch["L"], batch["n_keep"], len(batch["rows"])
                st = self.free.get()
                ids_h, tg_h = st.ids[:B, :L], st.tg[:B, :n_keep]
                for b, r in enumerate(rows):
                    ids_h[b].copy_(torch.as_tensor(r["input_ids"], dtype=torch.long))
                    tg_h[b].copy_(torch.as_tensor(r["targets"], dtype=torch.long))
                e0, e1 = self._event(True), self._event(True)
                e0.record(stream)
                logits, ids_dev = self.runner.run(ids_h)
                tg_dev = tg_h.to(self.runner.device, non_blocking=True)
                ce = post_rows(logits, tg_dev, n_keep)
                st.ce[:B].copy_(ce, non_blocking=True)
                COUNTERS["d2h"] += 1
                e1.record(stream)
                st.event = self._event()
                st.event.record(stream)
                st.meta = {"B": B, "L": L, "n_keep": n_keep, "rows": rows}
                work.put((st, st.meta))
                COUNTERS["batches"] += 1
                clocks.append((B, L, e0, e1))
        finally:
            work.put(None)
            th.join()
        self._sync()
        out = {
            "n_batches": len(batches),
            "errors": errors,
            "batch_ms": [{"B": B, "L": L, "ms": e0.elapsed_time(e1)} for (B, L, e0, e1) in clocks],
        }
        self.batch_clock = out["batch_ms"]
        return out

    # Score a list of {unit_key, seq} dicts and return (results, batch metadata).
    def score_T(self, units: list) -> tuple:
        rows = []
        failed = []
        for u in units:
            try:
                rows.extend(route.rows_for_unit(self.tokenizer, u))
            except Exception as e:
                failed.append({"unit_key": u["unit_key"], "ok": False, "error": f"{type(e).__name__}: {e}"})
        batches = route.bucket_rows(rows, self.max_rows, self.max_tokens)
        parts = {}

        def on_rows(results):
            for r in results:
                parts.setdefault(r["unit_key"], {})[r["part"]] = r

        counted = counters_snapshot()
        try:
            clk = self.run_batches(batches, on_rows)
        except BaseException:
            # Restore the counters and reset the buffer pool, since an interrupted run returns no
            # results and may not return every buffer.
            COUNTERS.update(counted)
            self.sets = []
            raise
        out = []
        for u in units:
            if u["unit_key"] in [f["unit_key"] for f in failed]:
                continue
            p = parts.get(u["unit_key"], {})
            try:
                out.append(_assemble_T(u, p))
            except Exception as e:
                out.append({"unit_key": u["unit_key"], "ok": False, "error": f"{type(e).__name__}: {e}"})
        return out + failed, {
            "batches": [{"B": len(b["rows"]), "L": b["L"], "n_keep": b["n_keep"]} for b in batches],
            "clock": clk,
        }


def _part_fields(p: dict) -> dict:
    """Return ll = -cross_entropy per reduction, as in likelihood.py log_likelihood (L85)."""
    return {"ll_sum": -p["ce_sum"], "ll_mean": -p["ce_mean"]}


def _assemble_T(u: dict, p: dict) -> dict:
    for d in ("lr", "rl"):
        if d not in p or p[d].get("ok") is False:
            raise KitRefused(f"scoring failed in direction {d}: {p.get(d, {}).get('error')}")
    lr, rl = _part_fields(p["lr"]), _part_fields(p["rl"])
    comb = route.combine_T(lr, rl)
    return {
        "unit_key": u["unit_key"],
        "ok": True,
        "n_tokens": p["lr"]["L"],
        "n_pos": p["lr"]["n_keep"],
        "ll_lr_sum": lr["ll_sum"],
        "ll_rl_sum": rl["ll_sum"],
        "ll_lr_mean": lr["ll_mean"],
        "ll_rl_mean": rl["ll_mean"],
        "ll_sum": comb["ll_sum"],
        "ll_mean": comb["ll_mean"],
        "shape": {"B": p["lr"]["B"], "L": p["lr"]["L"]},
        "shape_rl": {"B": p["rl"]["B"], "L": p["rl"]["L"]},
    }
