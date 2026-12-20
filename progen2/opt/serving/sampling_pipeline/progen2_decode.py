"""Run ProGen2 sampling in-process, loading the model once and reusing static K/V slots.

Each `Handle.unit` call should match the output of one sample.py run.
"""

from __future__ import annotations

import contextlib
import gc
import hashlib
import inspect
import json
import os
import re
import sys
import time
import weakref

HERE = os.path.dirname(os.path.abspath(__file__))
if HERE not in sys.path:
    sys.path.insert(0, HERE)
from _oom import is_oom  # noqa: E402

AUTO_LEVERS = ("oneread_mmap", "sampler_exact")
KIT_BUCKETS = (256, 512, 1024, 2048)  # Static K/V lengths that max_length is rounded up to.
BLOCK_END = "done.\n"


def bucket(max_length: int, n_positions: int) -> int:
    """Return the static K/V length for `max_length`, capped at `n_positions`."""
    L = int(max_length)
    for b in KIT_BUCKETS:
        if b >= L:
            return min(b, int(n_positions))
    return int(n_positions)


def components(path: str = os.path.join(HERE, "components.json")) -> dict:
    with open(path, "r", encoding="utf-8") as fh:
        return json.load(fh)


STATIC_KV_FIT_MARGIN = 0.04  # Fraction of GPU memory kept free for activations.


def static_kv_fits(need_bytes, free_bytes, reserved_unused_bytes, total_bytes, margin=STATIC_KV_FIT_MARGIN):
    """Return whether `need_bytes` fits in free plus cached memory, less a margin."""
    return float(need_bytes) <= float(free_bytes) + float(reserved_unused_bytes) - float(margin) * float(total_bytes)


def kit_fits(kit, model, B, torch, margin=STATIC_KV_FIT_MARGIN):
    per_b = kit.kv_bytes_per_sample(model)
    if kit.allocated(B):
        return True, {"per_sample_bytes": per_b, "already_allocated": True}
    free, total = torch.cuda.mem_get_info()
    reserved_unused = torch.cuda.memory_reserved() - torch.cuda.memory_allocated()
    need = per_b * int(B) - kit.kv_bytes_held(int(B))
    return static_kv_fits(need, free, reserved_unused, total, margin), {
        "per_sample_bytes": per_b,
        "need_bytes": need,
        "free_bytes": free,
        "reserved_unused_bytes": reserved_unused,
        "total_bytes": total,
        "margin": margin,
    }


class Handle:
    def __init__(self, **kw):
        self.__dict__.update(kw)
        self.units = 0
        self.closed = False

    def held_batches(self) -> list:
        return self.kit.allocated_batches()

    def release(self, keep) -> dict:
        """Free this handle's caches for batch sizes not in `keep`, and other handles' caches on its GPU."""
        from progen2_opt.stack import SAMPLING_HANDLES

        for other in list(SAMPLING_HANDLES):
            if other is not self and other.gpu == self.gpu:
                other.kit.release(keep=())
        return self.kit.release(keep=keep)

    def resize(self, max_length: int, tight: bool = False) -> int:
        """Reinstall the decode kit sized for `max_length`, releasing all K/V slots."""
        kit, S = self.kit, self.kit.S
        kit.release(keep=())
        S.rot.clear()
        S.rot_il.clear()
        gc.collect()
        self.torch.cuda.empty_cache()
        kit.install(
            self.model,
            max_slots=int(max_length) if tight else bucket(int(max_length), self.n_positions),
            **self.install_kw,
        )
        return S.max_slots

    def ensure_slots(self, B: int, L: int, evict: bool = True):
        """Ensure static K/V slots exist for batch size `B` and length `L`.

        Returns (ok, mem_policy, oom_row).
        """
        kit, model, torch, S = self.kit, self.model, self.torch, self.kit.S
        pol = {}
        if int(L) > S.max_slots:
            pol["reinstalled_max_slots"] = self.resize(int(L))
        if kit.allocated(B):
            pol["fit_info"] = {"already_allocated": True, "held_batches": self.held_batches()}
            return True, pol, None
        fits, finfo = kit_fits(kit, model, B, torch)
        if not fits and evict:
            pol["evicted"] = self.release(keep={1, int(B)})
            fits, finfo = kit_fits(kit, model, B, torch)
            pol["fits_after_evict"] = fits
        if not fits and evict and 1 < L < S.max_slots:
            pol["reinstalled_max_slots"] = self.resize(L, tight=True)
            fits, finfo = kit_fits(kit, model, B, torch)
        pol["fit_info"] = {
            k: (round(v / 2**20, 1) if isinstance(v, (int, float)) and k.endswith("bytes") else v)
            for k, v in finfo.items()
        }
        where = f"num_samples={B} and max_length={L}"
        if not fits:
            msg = (
                f"the key/value cache for {B} samples of {S.max_slots} tokens needs {finfo['need_bytes'] / 2**30:.2f} "
                f"GiB, and the GPU has {(finfo['free_bytes'] + finfo['reserved_unused_bytes']) / 2**30:.2f} GiB free "
                f"of {finfo['total_bytes'] / 2**30:.2f} GiB (batch sizes already cached: "
                f"{batches_word(self.held_batches())})"
            )
            return False, pol, oom_row(where, msg, torch=torch, cuda=True, mem_policy=pol)
        t_a = time.monotonic()
        got, row = unit_call(
            lambda: kit.allocate(model, int(B)),
            f"{where}, while allocating the key/value cache",
            torch=torch,
            cuda=True,
            mem_policy=pol,
        )
        if row is not None:
            row["released_after"] = kit.release(keep={1})
            return False, pol, row
        pol["allocated"] = {
            "batch": int(B),
            "max_slots": S.max_slots,
            "gib": round(kit.kv_bytes_held(int(B)) / 2**30, 3),
            "seconds": round(time.monotonic() - t_a, 3),
            "held_batches": self.held_batches(),
        }
        return True, pol, None

    def hold(self, shapes) -> dict:
        """Preallocate static K/V caches for the given (num_samples, max_length) pairs."""
        rec = {"allocated": [], "not_allocated": [], "alloc_gib": 0.0, "alloc_seconds": 0.0}
        shapes = [(max(1, int(shp[0])), int(shp[1])) for shp in shapes]
        if shapes and max(L for (_, L) in shapes) > self.kit.S.max_slots:
            self.resize(max(L for (_, L) in shapes))
        for B in dict.fromkeys(B for (B, _) in shapes):
            ok, pol, row = self.ensure_slots(B, self.kit.S.max_slots, evict=False)
            if ok and pol.get("allocated"):
                rec["allocated"].append(B)
                rec["alloc_gib"] += pol["allocated"]["gib"]
                rec["alloc_seconds"] += pol["allocated"]["seconds"]
            elif not ok:
                rec["not_allocated"].append({"batch": B, "error": row["error"]})
        rec.update(
            held=self.held_batches(),
            max_slots=self.kit.S.max_slots,
            alloc_gib=round(rec["alloc_gib"], 3),
            alloc_seconds=round(rec["alloc_seconds"], 3),
        )
        self.held = rec
        return rec

    def sanity_witness(self) -> dict:
        """Run sample.py's --sanity cross-entropy check once per loaded model."""
        if self.sanity["ce"] is not None:
            return self.sanity
        stock, torch, model, tokenizer, device, fp16 = (
            self.stock,
            self.torch,
            self.model,
            self.tokenizer,
            self.device,
            self.fp16,
        )

        def ce(tokens):  # Cross-entropy of the sanity sequence, as in sample.py L157-167.
            with torch.no_grad():
                with torch.cuda.amp.autocast(enabled=fp16):
                    target = torch.tensor(tokenizer.encode(tokens).ids).to(device)
                    logits = model(target, labels=target).logits
                    logits = logits[:-1, ...]
                    target = target[1:]
                    return stock.cross_entropy(logits=logits, target=target).item()

        self.sanity["ce"] = ce(self.sanity["tokens"])
        self.sanity["when"] = "before the first sample"
        assert abs(self.sanity["ce"] - self.sanity["target"]) < 0.1, (
            f"sample.py's sanity check failed: the cross-entropy is {self.sanity['ce']:.2f}, but the original weights "
            f"give about {self.sanity['target']}. If you use your own weights, pass --sanity false (in Python: "
            "load(..., sanity=False))"
        )
        return self.sanity

    def unit(self, *args, **kwargs) -> dict:
        """Run `_attempt`, and again with the original code if the optimized code fails."""
        from progen2_opt.stack import RETRIED, retry

        def original_call():
            self.torch.cuda.set_rng_state(rng_state, self.device)
            return self._attempt(*args, **kwargs, optimized=False)

        self.served, rng_state = False, self.torch.cuda.get_rng_state(self.device)
        try:
            return self._attempt(*args, **kwargs)
        except RETRIED as e:
            if not self.served:
                raise
            return retry(e, original_call, self.device)

    def _attempt(
        self,
        context: str,
        max_length: int,
        num_samples: int,
        rng_seed,
        t: float,
        p: float,
        rng_deterministic: bool = True,
        optimized: bool = True,
    ) -> dict:
        """Run one upstream sample() call and return its output text, token ids and stats."""
        if self.closed:
            raise RuntimeError("the handle is closed")
        stock, torch, model, tokenizer, device, kit, S = (
            self.stock,
            self.torch,
            self.model,
            self.tokenizer,
            self.device,
            self.kit,
            self.kit.S,
        )
        t0 = time.monotonic()
        B, L = max(1, int(num_samples)), int(max_length)  # generate() also returns at least one sample.
        from progen2_opt.stack import set_seed
        from sampler_exact import unsupported

        def without_optimizations():
            from progen2_opt.report import warn

            warn(
                f"mostly using the original code for num_samples={B} and max_length={L}, which is slower, "
                "because there is not enough GPU memory with the kit's key/value cache. Use fewer samples "
                "per call to keep the speed-up"
            )
            return self._attempt(context, max_length, num_samples, rng_seed, t, p, rng_deterministic, optimized=False)

        served = self.served = optimized and self.watch.serves(
            model, lambda: unsupported(model, tokenizer.encode(context).ids, tokenizer.encode("<|pad|>").ids[0])
        )
        if not served:  # Free K/V slots for upstream's own cache.
            ok, mem_policy = True, {"evicted": self.release(keep=())}
        else:
            ok, mem_policy, _ = self.ensure_slots(B, L)
        if not ok:
            return without_optimizations()
        if rng_seed is not None:
            # Seed the RNGs as in sample.py L130, but for each call given a seed, not once per process.
            set_seed(stock, rng_seed, rng_deterministic, device)
            self.seeded = True
        rec, rng_state = {}, torch.cuda.get_rng_state(device)
        restore_sampler = _install_sampler(model, self.sampler if served else "stock", rec)
        try:
            _call = lambda: stock.sample(
                device=device,
                model=model,
                tokenizer=tokenizer,
                context=context,
                pad_token_id=tokenizer.encode("<|pad|>").ids[0],
                num_return_sequences=B,
                temp=float(t),
                top_p=float(p),
                max_length=L,
            )
            with kit.bound(model) if served else contextlib.nullcontext():
                completions, oom = unit_call(
                    _call, f"num_samples={B} and max_length={L}", torch=torch, cuda=True, mem_policy=mem_policy or None
                )
            if oom is not None:  # Free memory for later calls.
                oom["released_after"] = kit.release(keep={1})
        finally:
            restore_sampler()
        if completions is None and served:
            torch.cuda.set_rng_state(rng_state, device)
            return without_optimizations()
        if completions is None:
            raise OutOfMemory(oom)
        truncations = [stock.truncate(c, terminals=["1", "2"]) for c in completions]
        block = f"{context}\n" + "".join(f"\n{i}\n{tr}\n" for i, tr in enumerate(truncations)) + BLOCK_END
        self.units += 1
        assert rec.get("tokens_sha256") and rec.get("shadow_calls") == 1, (
            f"internal error: sample() did not call generate() exactly once: {rec}"
        )
        ids = rec.pop("ids")
        ms = torch.cuda.memory_stats()
        record = {
            "unit_s": round(time.monotonic() - t0, 3),
            "sampler": rec,
            "held_batches": self.held_batches(),
            "max_slots": S.max_slots,
            "mem_policy": mem_policy,
            "kit_stats": kit.stats(),
            "pid": os.getpid(),
            "mem_stats": {
                k: ms.get(k)
                for k in (
                    "num_alloc_retries",
                    "num_device_alloc",
                    "num_device_free",
                    "reserved_bytes.all.current",
                    "allocated_bytes.all.peak",
                    "reserved_bytes.all.peak",
                    "segment.all.current",
                )
            },
        }
        return {"block": block, "ids": ids, "record": record}

    def peak_gib(self):
        return self.torch.cuda.max_memory_allocated() / 2**30, self.torch.cuda.max_memory_reserved() / 2**30

    def close(self) -> dict:
        if self.closed:
            return {}
        self.closed = True
        r = self.kit.release(keep=())
        self.kit.S.__init__()
        self.model = self.watch = None
        gc.collect()
        self.torch.cuda.empty_cache()
        return r


def batches_word(bs) -> str:
    return ",".join(str(b) for b in bs) if bs else "-"


def load(
    stock,
    upstream_name: str,
    workdir: str,
    *,
    fp16: bool = True,
    device: str = "cuda:0",
    rng_seed: int = 42,
    rng_deterministic: bool = True,
    max_length: int = 256,
    sanity: bool = True,
) -> Handle:
    """Load a ProGen2 checkpoint as sample.py's main does, then install the decode optimizations."""
    import torch
    from progen2_opt.stack import SAMPLING_HANDLES, set_seed
    from progen2_opt.watch import Watch

    t0 = time.monotonic()
    stock.set_env()
    set_seed(stock, rng_seed, rng_deterministic, device)
    dev = torch.device(device)  # Target GPU, made current below so that memory readings use it.
    assert dev.type == "cuda" and torch.cuda.is_available(), (
        f"the optimizations need an NVIDIA GPU (got device {device!r})"
    )
    if dev.index is not None and dev.index != torch.cuda.current_device():
        torch.cuda.set_device(dev)
    ckpt = os.path.join(workdir, "checkpoints", upstream_name)
    from oneread_loader import create_model_oneread

    model, lacking = create_model_oneread(ckpt, fp16=bool(fp16)), None
    if model is None:
        from progen2_opt import report, stock_compat

        model = stock.create_model(ckpt=ckpt, fp16=bool(fp16))
        if lacking := dict(model.named_parameters()).keys() - stock_compat.read_weights(ckpt).keys():
            report.warn(
                f"the checkpoint lacks weights such as {min(lacking)}, so the original's loader fills "
                "them with untrained values"
            )
    model = model.to(dev)
    if not fp16:  # Make weights contiguous like upstream's, since a transposed layout can round differently.
        for weight in model.parameters():
            weight.data = weight.data.contiguous()
    tokenizer = stock.create_tokenizer_custom(file=os.path.join(workdir, "tokenizer.json"))
    t_weights = time.monotonic() - t0
    src = inspect.getsource(stock.main)
    seqs = dict(re.findall(r"(x_[a-z0-9]+) = '([^']+)'", src))
    m = re.search(r"'%s': \((x_[a-z0-9]+), ([0-9.]+)\)" % re.escape(upstream_name), src)
    witness = {"ce": None, "target": float(m.group(2)), "tokens": seqs[m.group(1)], "when": "not run"}
    comp = components()
    dk = comp["decode_kit"]
    comp_dir = os.path.join(HERE, "components", dk["dir"])
    if comp_dir not in sys.path:
        sys.path.insert(0, comp_dir)
    import importlib

    name = dk.get("module") or "kit_t1"
    sys.modules.pop(name, None)  # The module holds the caches, so each handle imports its own copy.
    kit = importlib.import_module(name)
    flags_before = _global_flags(torch)
    n_positions = int(model.config.n_positions)
    max_slots = bucket(int(max_length), n_positions)
    install_kw = dict(level=dk["level"], device=str(dev))
    t_k = time.monotonic()
    info = kit.install(model, max_slots=max_slots, **install_kw)
    torch.cuda.synchronize()
    flags_after = _global_flags(torch)
    residue = {k: (v, flags_after[k]) for k, v in flags_before.items() if flags_after[k] != v}
    # Check that the optimizations left global numerics flags unchanged.
    assert not residue, f"internal error: the optimizations changed global torch settings: {residue}"
    levers = tuple(AUTO_LEVERS) + tuple(
        dk["levers"] if info.get("level") == dk["level"] and kit.S.max_slots == max_slots else ()
    )
    handle = Handle(
        stock=stock,
        torch=torch,
        model=model,
        tokenizer=tokenizer,
        device=dev,
        gpu=torch.cuda.current_device(),
        seeded=rng_seed is not None,
        fp16=bool(fp16),
        upstream_name=upstream_name,
        kit=kit,
        sampler="exact",
        watch=Watch(model),
        drew_weights=bool(lacking),
        levers=levers,
        install_kw=install_kw,
        n_positions=n_positions,
        sanity=witness,
        kit_info=info,
        kv_per_sample_bytes=kit.kv_bytes_per_sample(model),
        held=None,
        load_s=round(time.monotonic() - t0, 3),
        weights_s=round(t_weights, 3),
        install_s=round(time.monotonic() - t_k, 3),
    )
    if sanity:
        handle.sanity_witness()
    SAMPLING_HANDLES.add(handle)
    weakref.finalize(handle, kit.S.kv.clear)
    return handle


def _global_flags(torch) -> dict:
    return {
        "matmul_allow_tf32": torch.backends.cuda.matmul.allow_tf32,
        "cudnn_allow_tf32": torch.backends.cudnn.allow_tf32,
        "cudnn_deterministic": torch.backends.cudnn.deterministic,
        "cudnn_benchmark": torch.backends.cudnn.benchmark,
        "float32_matmul_precision": torch.get_float32_matmul_precision(),
        "deterministic_algorithms": torch.are_deterministic_algorithms_enabled(),
    }


def _install_sampler(model, sampler, rec):
    """Replace model.generate and record sampled token ids, returning a function that undoes it."""
    had_inst = "generate" in model.__dict__
    prev_inst = model.__dict__.get("generate")
    orig = model.generate
    if sampler == "exact":
        from sampler_exact import generate_exact

        def gen(input_ids, **kw):
            return generate_exact(
                model,
                input_ids,
                max_length=kw["max_length"],
                temperature=kw["temperature"],
                top_p=kw["top_p"],
                num_return_sequences=kw.get("num_return_sequences", 1),
                pad_token_id=kw["pad_token_id"],
                top_k=kw.get("top_k"),
            )
    else:
        gen = orig

    def shadow(input_ids, **kw):
        rec["shadow_calls"] = rec.get("shadow_calls", 0) + 1
        out = gen(input_ids, **kw)
        host = out.detach().cpu()
        rec["ids"] = host
        rec["tokens_sha256"] = hashlib.sha256(host.numpy().tobytes()).hexdigest()
        rec["shape"] = list(out.shape)
        rec["sampler"] = sampler
        return out

    model.generate = shadow

    def restore():
        if had_inst:
            model.generate = prev_inst
        else:
            del model.generate

    return restore


OOM_POLICY = (
    "a call that runs out of memory is retried once, "
    "without the optimizations; "
    "if that fails too, it raises OutOfMemory, and that item fails"
)
OOM_ADVICE = "use fewer samples per call (--num-samples) or a shorter --max-length"
_OOM_MEM_STATS = (
    "num_alloc_retries",
    "allocated_bytes.all.current",
    "allocated_bytes.all.peak",
    "reserved_bytes.all.current",
    "reserved_bytes.all.peak",
    "segment.all.current",
)


class OutOfMemory(RuntimeError):
    """Raised when a sampling call runs out of GPU memory."""

    def __init__(self, row: dict):
        super().__init__(str((row or {}).get("error") or "OUT OF MEMORY"))
        self.row = row or {}


def oom_row(where, exc, *, torch=None, cuda=False, **fields):
    row = {"error": f"OUT OF MEMORY with {where}: {str(exc)[:300]}; {OOM_ADVICE}", "oom": True}
    row.update({k: v for k, v in fields.items() if v is not None})
    if cuda and torch is not None:
        ms = torch.cuda.memory_stats()
        row["mem_stats"] = {k: ms.get(k) for k in _OOM_MEM_STATS}
        row["mem_summary_head"] = torch.cuda.memory_summary(abbreviated=True)[:1500]
    return row


def unit_call(call, where, *, torch=None, cuda=False, **fields):
    """Run `call` once and return (result, None) or (None, oom_row) on out-of-memory."""
    try:
        return call(), None
    except Exception as e:  # noqa: BLE001
        if not is_oom(e):
            raise
        row = oom_row(where, e, torch=torch, cuda=cuda, **fields)
    gc.collect()  # Collect outside the except block so the failed call's tensors can be freed.
    if cuda and torch is not None:
        torch.cuda.empty_cache()
    return None, row
