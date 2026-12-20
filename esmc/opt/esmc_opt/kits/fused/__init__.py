"""Fused eager forward for ESM C models run through the SDK.

Call `apply(client.model)` to patch and `remove(client.model)` to restore upstream. Under bf16
autocast, outputs match upstream running with Transformer Engine, flash_attn and the Triton
rotary kernel.
"""

from __future__ import annotations

from esmc_opt._oom import is_oom
import os
import time

from ...report import verbose
from . import _patch

KIT = "fused"
REVISION = "r1"
ARM = "fused-eager"
PIECES = ("_patch",)
KIT_ENV = "ESMC_KIT"
HERE = os.path.dirname(os.path.abspath(__file__))
# `models` maps id(model) to its apply record. `record` is the latest one.
_state = {"applied": False, "record": None, "model_id": None, "models": {}, "model_refs": [], "item_modules": []}


class KitRefused(RuntimeError):
    pass


def counters_snapshot() -> dict:
    return _patch.counters_snapshot()


def counters_delta(before: dict) -> dict:
    return _patch.counters_delta(before)


def pins() -> dict:
    return _patch.pins()


REQUIRED_FILES = ("__init__.py", "_hs_write.py", "_patch.py")


def install_proof() -> dict:
    """Raise if any file in REQUIRED_FILES is missing."""
    missing = [name for name in REQUIRED_FILES if not os.path.isfile(os.path.join(HERE, name))]
    if missing:
        raise KitRefused(f"{KIT}: missing files {missing}. Reinstall esmc_opt")
    return {"n_files": len(REQUIRED_FILES), "files": list(REQUIRED_FILES)}


def _unwrap(model):
    if hasattr(model, "esmc"):
        return model
    if hasattr(model, "model") and hasattr(model.model, "esmc"):
        return model.model
    raise KitRefused(
        f"{KIT}: apply() expects an EsmcForMaskedLM (client.model) or an ESMC client; got {type(model).__name__}"
    )


def status_line(model=None) -> str:
    rec = _state["record"] or {}
    gpu = rec.get("gpu", "none/cpu")
    eng = rec.get("engage", {}).get("engaged", [])
    comp = rec.get("composed") or {}
    outs = "; ".join(f"{n} ({why})" for n, why in (comp.get("items_out") or [])) or "none"
    problems = [(rec.get("prime") or {}).get("note"), rec.get("qk_ladder", {}).get("error")]
    return (
        f"[{KIT}] GPU: {gpu} | model: {comp.get('size')} | optimizations: {'; '.join(eng)} | unavailable at this "
        f"size: {outs} | setup: {rec.get('apply_s', 0.0) * 1e3:.1f} ms"
        + "".join(f" | warm-up incomplete: {p}" for p in problems if p)
    )


# Supported ESM C sizes. Other models are rejected and left unpatched.
SERVED_CONFIGS = {
    "300m": {"hidden_size": 960, "num_hidden_layers": 30, "num_attention_heads": 15},
    "600m": {"hidden_size": 1152, "num_hidden_layers": 36, "num_attention_heads": 18},
    "6b": {"hidden_size": 2560, "num_hidden_layers": 80, "num_attention_heads": 40},
}
TESTED_CONFIG = SERVED_CONFIGS["6b"]
# Hidden sizes each optimization hook supports, and why.
ITEM_SERVES = {
    "esmc_opt.kits.residual_ln": {
        "residual": {"hidden_size": (8, 8192), "why": "needs a hidden size from 8 to 8192"},
        "residual_ln_qkv": {
            "hidden_size": (513, 8192),
            "why": (
                "residual_ln_te mirrors TE's general LayerNorm configs <1024|2048,4,1,16> (512 < N <= 2048: 960, "
                "1152) and <8192,1,4,16> (2048 < N <= 8192: 2560)"
            ),
        },
    },
    "esmc_opt.kits.qk_rotary": {
        "qk_ln_rotary": {
            "hidden_size": (8, 8192),
            "multiple_of": 4,
            "why": "needs a hidden size from 8 to 8192 that is a multiple of 4",
        },
    },
    "esmc_opt.kits.thin": {
        "attn": {"hidden_size": (8, 8192), "why": "needs a hidden size from 8 to 8192"},
        "ffn": {"hidden_size": (8, 8192), "why": "needs a hidden size from 8 to 8192"},
        "ln_qkv": {"hidden_size": (8, 8192), "why": "needs a hidden size from 8 to 8192"},
        "out_proj": {"hidden_size": (8, 8192), "why": "needs a hidden size from 8 to 8192"},
        "rotary": {"hidden_size": (8, 8192), "why": "needs a hidden size from 8 to 8192"},
    },
}
# Optimization modules applied on top of the base patch, in order.
COMPOSED_ITEMS = (
    ("esmc_opt.kits.residual_ln", ("residual", "residual_ln_qkv")),
    ("esmc_opt.kits.qk_rotary", ("qk_ln_rotary",)),
    ("esmc_opt.kits.thin", ("attn", "ffn", "ln_qkv", "out_proj", "rotary")),
)


def seam_serves(module: str, seam: str, hidden: int) -> bool:
    rule = (ITEM_SERVES.get(module) or {}).get(seam) or {}
    lo, hi = rule.get("hidden_size", (None, None))
    if lo is not None and not (lo <= int(hidden) <= hi):
        return False
    m = rule.get("multiple_of")
    return not (m and int(hidden) % int(m))


def composition_for(hidden: int):
    """Split COMPOSED_ITEMS into hooks enabled and disabled at this hidden size."""
    on, out = [], []
    for mod, seams in COMPOSED_ITEMS:
        keep = tuple(x for x in seams if seam_serves(mod, x, hidden))
        for x in seams:
            if x not in keep:
                out.append((f"{mod.rsplit('.', 1)[-1]}.{x}", ITEM_SERVES[mod][x]["why"]))
        if keep:
            on.append((mod, keep))
    return on, out


def size_of(got: dict):
    """Return the supported size whose config matches the model's, or None."""
    for name, cfg in SERVED_CONFIGS.items():
        if all(got.get(k) == v for k, v in cfg.items()):
            return name
    return None


def model_gate(m) -> dict:
    """Return the hooks to enable for this model, or why it is unsupported."""
    cfg = getattr(m, "config", None)
    got = {k: getattr(cfg, k, None) for k in TESTED_CONFIG}
    hd = None
    try:
        hd = int(got["hidden_size"]) // int(got["num_attention_heads"])
    except Exception:  # noqa: BLE001
        pass
    size = size_of(got)
    reasons = []
    if size is None:
        reasons.append(
            f"{KIT} supports only these ESM C sizes: "
            + "; ".join(f"{n}=" + ",".join(f"{k}={v}" for k, v in c.items()) for n, c in SERVED_CONFIGS.items())
            + "; got "
            + ", ".join(f"{k}={v}" for k, v in got.items())
        )
    elif hd != 64:
        reasons.append(f"head_dim must be 64; got {hd}")
    comp, out = composition_for(int(got["hidden_size"])) if not reasons else ([], [])
    return {
        "refused": bool(reasons),
        "model": got,
        "head_dim": hd,
        "size": size,
        "reasons": reasons,
        "composition": comp,
        "items_out": out,
    }


def refusal_line(gate) -> str:
    return f"[{KIT}] REFUSED: this model is not supported and was left unchanged ({' | '.join(gate['reasons'])})"


# Batch sizes used to precompile the fused q/k LayerNorm and rotary kernel.
QK_LADDER_N_SEQS = (1, 3, 7, 15, 31, 63, 127, 255, 16, 32, 64, 128)
QK_LADDER_SEQLEN_RO = (16, 18)  # Triton specializes on whether the rotary cache length is divisible by 16.


def _prewarm_qk_ladder(m) -> dict:
    """Precompile the fused q/k LayerNorm and rotary kernel on scratch tensors."""
    import torch

    merged = _patch._OPS.get("qk_ln_rotary")
    if merged is None:
        return {"warmed": [], "seconds": [], "hits": 0, "misses": 0, "s": 0.0, "note": "qk_ln_rotary is not in use"}
    blk = m.esmc.transformer.blocks[0].attn
    dev = next(m.parameters()).device
    H, Dh = int(blk.n_heads), int(blk.d_head)
    warmed, secs, labels, t0 = [], [], [], time.perf_counter()
    _run_ladder(m, blk, dev, H, Dh, merged, warmed, secs, labels, torch)
    hits = sum(1 for x in secs if x < 0.25)
    return {
        "warmed": warmed,
        "block_b_classes": sorted({max(2, 1 << (n + 1 - 1).bit_length()) for n in QK_LADDER_N_SEQS}),
        "seconds": secs,
        "hits": hits,
        "misses": len(secs) - hits,
        "s": round(time.perf_counter() - t0, 3),
        "classes": labels,
    }


def _run_ladder(m, blk, dev, H, Dh, merged, warmed, secs, labels, torch):
    with torch.no_grad():
        for ro in QK_LADDER_SEQLEN_RO:
            blk.rotary._update_cos_sin_cache(ro, device=dev, dtype=torch.bfloat16)
            for n in QK_LADDER_N_SEQS:
                L = 8
                qkv = torch.zeros((n * L, 3, H, Dh), dtype=torch.bfloat16, device=dev)
                cu = torch.arange(n + 1, device=dev, dtype=torch.int32) * L
                if dev.type == "cuda":
                    torch.cuda.synchronize()
                t1 = time.perf_counter()
                merged(blk.rotary, blk.q_ln, blk.k_ln, qkv, cu, L)
                if dev.type == "cuda":
                    torch.cuda.synchronize()
                secs.append(round(time.perf_counter() - t1, 3))
                warmed.append((ro, n))
                labels.append(
                    f"(n_seqs {n} [{'==1' if n == 1 else ('%16' if n % 16 == 0 else 'generic')}], BLOCK_B "
                    f"{max(2, 1 << (n + 1 - 1).bit_length())}, seqlen_ro {ro} "
                    f"[{'%16' if ro % 16 == 0 else 'generic'}]): " + ("COMPILED" if secs[-1] >= 0.25 else "cached")
                )


PRIME_TOKENS = 61  # Must differ from every model dimension so `thin` can identify the token axis.


def _prime_templates(m) -> dict:
    """Run a short forward so the `thin` hooks record their templates at apply time."""
    import torch

    t0 = time.perf_counter()
    try:
        dev = next(m.parameters()).device
        if dev.type != "cuda":
            return {"primed": False, "s": 0.0, "note": "model not on CUDA"}
        ids = torch.full((1, PRIME_TOKENS), 5, dtype=torch.long, device=dev)
        ids[0, 0] = 0
        ids[0, -1] = 2
        mask = torch.ones((1, PRIME_TOKENS), dtype=torch.bool, device=dev)
        # Use the same bf16 autocast as `ESMC.logits`.
        with torch.inference_mode(), torch.autocast(device_type="cuda", dtype=torch.bfloat16):
            m(input_ids=ids, attention_mask=mask)
        torch.cuda.synchronize(dev)
        return {"primed": True, "s": round(time.perf_counter() - t0, 4), "tokens": PRIME_TOKENS}
    except Exception as ex:  # noqa: BLE001  # Priming is optional. The first real call records the templates instead.
        if is_oom(ex):
            raise
        return {
            "primed": False,
            "s": round(time.perf_counter() - t0, 4),
            "note": f"{type(ex).__name__}: {str(ex)[:160]}",
        }


def _forget(stack_ref) -> None:
    """Clear layer self-references so a deleted model frees GPU memory without a GC pass."""
    from ..thin.thin_launch import disengage_te

    if (stack := stack_ref()) is not None:
        disengage_te(stack)


def apply(model, **opts) -> dict:
    if opts:
        raise KitRefused(f"{KIT}: apply(model) takes no options; got {sorted(opts)}")
    import torch, weakref

    m = _unwrap(model)
    if any(ref() is m for ref in _state["model_refs"]):
        raise KitRefused(f"{KIT}: already applied to this model. Call remove() first")
    gate = model_gate(m)
    if gate["refused"]:
        _state["last_refusal"] = gate
        print(refusal_line(gate), flush=True)
        raise KitRefused(f"{KIT}: this model is not supported and was left unchanged: " + "; ".join(gate["reasons"]))
    t0 = time.perf_counter()
    proof = install_proof()
    t_proof = time.perf_counter() - t0
    if any("forward" in vars(layer) for layer in m.esmc.transformer.modules()):
        raise KitRefused(f"{KIT}: a layer's forward method was replaced while the model loaded")
    engage = _patch.engage(m)
    import importlib

    composed = {"items": [], "size": gate["size"], "items_out": gate["items_out"]}
    for module, seams in gate["composition"]:
        mod = importlib.import_module(module)
        d = os.path.dirname(os.path.abspath(mod.__file__))
        ops = mod.ops(m)
        if set(ops) != set(seams):
            raise KitRefused(f"{KIT}: {module}.ops() returned {sorted(ops)}, expected {sorted(seams)}")
        unknown = sorted(
            set(ops) - set(_patch._OPS) - set(getattr(_patch, "OPTIONAL_SEAMS", ("residual_ln_qkv", "qk_ln_rotary")))
        )
        if unknown:
            raise KitRefused(f"{KIT}: {module} has unknown operations {unknown}")
        _patch._OPS.update(ops)
        composed["items"].append(
            {"module": module, "dir": d, "seams": sorted(ops), "ext_load": getattr(mod, "ext_load", lambda: None)()}
        )
        if mod not in _state["item_modules"]:
            _state["item_modules"].append(mod)
        engage["engaged"] = list(engage["engaged"]) + [f"{module.rsplit('.', 1)[-1]}: {', '.join(sorted(ops))}"]
    weakref.finalize(m.esmc, _forget, weakref.ref(m.esmc.transformer)).atexit = False
    with _patch.without_hooks(m):
        _patch.remember(m.esmc)
        prime = _prime_templates(m)
    try:
        ladder = _prewarm_qk_ladder(m)
    except Exception as ex:  # noqa: BLE001  # Without the warm-up, kernels compile on first use instead.
        if is_oom(ex):
            raise
        ladder = {
            "warmed": [],
            "block_b_classes": [],
            "seconds": [],
            "hits": 0,
            "misses": 0,
            "s": 0.0,
            "error": f"{type(ex).__name__}: {str(ex)[:160]}",
        }
    with _patch.without_hooks(m):
        _patch.check_outputs(m.esmc)
    rec = {
        "kit": KIT,
        "revision": REVISION,
        "arm": ARM,
        "engage": engage,
        "composed": composed,
        "install_proof": proof,
        "install_proof_s": t_proof,
        "qk_ladder": ladder,
        "prime": prime,
        "gpu": torch.cuda.get_device_name(next(m.parameters()).device) if next(m.parameters()).is_cuda else "none/cpu",
        "model_dtype": str(next(m.parameters()).dtype),
        "applied_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
    }
    rec["apply_s"] = time.perf_counter() - t0
    rec["model_index"] = len(_state["models"]) + 1
    _state["models"][id(m)] = rec
    _state["model_refs"].append(weakref.ref(m))
    _state.update({"applied": True, "record": rec, "model_id": id(m)})
    os.environ[KIT_ENV] = KIT
    if verbose():
        print(status_line(m), flush=True)
    return rec


def undo(model) -> None:
    """Undo a partially failed apply(), leaving already patched models unchanged."""
    if any(ref() is model for ref in _state["model_refs"]):
        return
    model.esmc._esmc_opt = None
    for layer in model.modules():
        _patch.drop_our_forward(layer)
        if hasattr(layer, "_seq_len_cached"):
            layer._seq_len_cached = 0  # Force the rotary cos/sin cache to be rebuilt.
    if not _state["applied"]:
        from ..thin.thin_launch import disengage

        disengage(model)
        _patch.disengage()


def remove(model=None) -> None:
    """Undo the kit on every model it was applied to."""
    if not _state["applied"]:
        return
    models = [r() for r in _state["model_refs"]]
    if model is not None:
        models.append(_unwrap(model))
    models = list({id(x): x for x in models if x is not None}.values())
    for mod in reversed(_state["item_modules"]):
        if hasattr(mod, "disengage"):
            for m in models or [None]:
                try:
                    mod.disengage(m)
                except Exception as ex:  # noqa: BLE001
                    print(f"[{KIT}] could not undo {mod.__name__}: {type(ex).__name__}: {ex}", flush=True)
    _patch.disengage(model)
    os.environ.pop(KIT_ENV, None)
    _state.update(
        {"applied": False, "record": None, "model_id": None, "models": {}, "model_refs": [], "item_modules": []}
    )


def restore() -> None:
    remove()


def is_applied() -> bool:
    return bool(_state["applied"])
