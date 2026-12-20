"""Detect which attention, RoPE and MLP kernels the ESM-C and ESMFold2 modules use.

Upstream chooses between flash-attn, xformers, Transformer Engine and PyTorch fallbacks at import or
model build time. This module reports those choices and checks them against the ones expected with
the pinned packages.
"""

from __future__ import annotations

import contextlib
import functools
import importlib
import sys
from typing import Dict, Iterable, Optional

ESMC_MODULE = "transformers.models.esmc.modeling_esmc"
FOLD_MODULE = "transformers.models.esmfold2.modeling_esmfold2_common"
FLASH_DIST = "flash-attn"
TE_DIST = "transformer_engine"
REQUIRE_VAR = "EF2INV_REQUIRE_FAST_ENV"
WORD_KEYS = ("esmc_mlp", "esmc_attn", "esmc_rope", "fold_atom_attn")
# Kernel choices expected with the pinned package versions.
FAST_ENV = {"esmc_mlp": "te", "esmc_attn": "xformers", "esmc_rope": "flash_triton", "fold_atom_attn": "flash_attn"}
TE_CLASSES = ("LayerNormMLP", "LayerNormLinear", "Linear")  # Transformer Engine classes in ESM-C blocks.
# PyTorch fallbacks for `LayerNormMLP` and `LayerNormLinear`.
TORCH_CLASSES = ("_PyTorchLayerNormMLP", "_PyTorchLayerNormLinear")


def _module(name: str, modules: Optional[Dict[str, object]] = None):
    if modules is not None:
        return modules.get(name)
    try:
        # Redirect upstream's import-time prints so stdout stays clean for JSON output.
        with contextlib.redirect_stdout(sys.stderr):
            return importlib.import_module(name)
    except Exception:  # noqa: BLE001  # A missing module is reported as `unread`.
        return None


def dist_version(name: str = FLASH_DIST) -> Optional[str]:
    try:
        from importlib import metadata

        return metadata.version(name)
    except Exception:  # noqa: BLE001
        return None


def xformers_facts() -> Optional[dict]:
    """Return the xformers version and which fmha forward ops are available, or None."""
    v = dist_version("xformers")
    if not v:
        return None
    ops = {}
    try:
        with contextlib.redirect_stdout(sys.stderr):
            from xformers.ops import fmha
        for name in ("flash", "cutlass"):
            op = getattr(getattr(fmha, name, None), "FwOp", None)
            if op is None:
                continue
            try:
                ok = bool(op.is_available())
            except Exception as e:  # noqa: BLE001
                ok = f"unknown ({type(e).__name__})"
            ops[str(getattr(op, "NAME", name))] = ok
    except Exception as e:  # noqa: BLE001
        ops["error"] = repr(e)[:200]
    return {"version": v, "fw_ops": ops}


def te_version() -> Optional[str]:
    """Return the installed transformer_engine version, or None."""
    for n in (TE_DIST, "transformer-engine", "transformer_engine_torch"):
        v = dist_version(n)
        if v:
            return v
    return None


def callable_word(fn) -> Optional[str]:
    """Return a function's qualified name, noting `deterministic=True` partials."""
    if fn is None:
        return None
    det = isinstance(fn, functools.partial) and fn.keywords.get("deterministic") is True
    f = fn.func if isinstance(fn, functools.partial) else fn
    return f"{getattr(f, '__module__', '?')}.{getattr(f, '__qualname__', getattr(f, '__name__', '?'))}" + (
        "(deterministic=True)" if det else ""
    )


def read(
    esmc_models: Iterable[object] = (),
    det: Optional[dict] = None,
    modules: Optional[Dict[str, object]] = None,
    flash_version: Optional[str] = None,
    te_ver: Optional[str] = None,
) -> dict:
    """Return which kernels the ESM-C and ESMFold2 modules use in this process."""
    E = _module(ESMC_MODULE, modules)
    C = _module(FOLD_MODULE, modules)
    rec: dict = {
        "flash_attn_version": flash_version if modules is not None else dist_version(),
        "transformer_engine_version": te_ver if modules is not None else te_version(),
        "xformers": xformers_facts() if modules is None else None,
        "modules_read": {
            "esmc": ESMC_MODULE if E is not None else None,
            "fold": FOLD_MODULE if C is not None else None,
        },
    }
    fold = {
        "FLASH_ATTN_AVAILABLE": bool(getattr(C, "FLASH_ATTN_AVAILABLE", False)) if C is not None else None,
        "flash_attn_func": callable_word(getattr(C, "flash_attn_func", None)) if C is not None else None,
        "flash_attn_varlen_func": callable_word(getattr(C, "flash_attn_varlen_func", None)) if C is not None else None,
    }
    esmc = {
        "_xformers_available": bool(getattr(E, "_xformers_available", False)) if E is not None else None,
        "_flash_attn_available": bool(getattr(E, "_flash_attn_available", False)) if E is not None else None,
        "_flash_attn_rotary_available": bool(getattr(E, "_flash_attn_rotary_available", False))
        if E is not None
        else None,
        "_te_available": bool(getattr(E, "_te_available", False)) if E is not None else None,
        "flash_attn_func": callable_word(getattr(E, "flash_attn_func", None)) if E is not None else None,
        "apply_triton_rotary": callable_word(getattr(E, "apply_triton_rotary", None)) if E is not None else None,
    }
    flash_cls = getattr(E, "_FlashMultiHeadAttention", None) if E is not None else None
    te = getattr(E, "te", None) if E is not None else None
    te_cls = (
        tuple(c for c in (getattr(te, n, None) for n in TE_CLASSES) if isinstance(c, type)) if te is not None else ()
    )
    torch_cls = (
        tuple(c for c in (getattr(E, n, None) for n in TORCH_CLASSES) if isinstance(c, type)) if E is not None else ()
    )
    n_models = n_flash_mha = n_te = n_torch = 0
    use_flags = []
    for m in esmc_models or ():
        n_models += 1
        use_flags.append(getattr(m, "_use_flash_attn", None))
        for sub in m.modules() if hasattr(m, "modules") else []:
            if flash_cls is not None and isinstance(sub, flash_cls):
                n_flash_mha += 1
            if te_cls and isinstance(sub, te_cls):
                n_te += 1
            elif torch_cls and isinstance(sub, torch_cls):
                n_torch += 1
    esmc.update(
        {
            "models_read": n_models,
            "use_flash_attn": use_flags,
            "flash_mha_modules": n_flash_mha,
            "te_modules": n_te,
            "torch_fallback_modules": n_torch,
        }
    )
    if C is None:
        fold_word = "unread"
    else:
        fold_word = (
            "flash_attn"
            if (fold["FLASH_ATTN_AVAILABLE"] and getattr(C, "flash_attn_func", None) is not None)
            else "sdpa"
        )
    if E is None:
        attn_word = rope_word = mlp_word = "unread"
    else:
        if n_models:  # Prefer the layer classes found in the loaded models over the availability flag.
            mlp_word = "te" if (n_te and not n_torch) else ("torch" if not n_te else "mixed")
        else:
            mlp_word = "te" if (esmc["_te_available"] and te_cls) else "torch"
        if n_flash_mha or any(bool(f) for f in use_flags):
            attn_word = "flash_attn"
        elif esmc["_xformers_available"]:
            attn_word = "xformers"
        elif esmc["_flash_attn_available"] and getattr(E, "flash_attn_func", None) is not None:
            attn_word = "flash_attn"
        else:
            attn_word = "sdpa"
        rope_word = "flash_triton" if esmc["_flash_attn_rotary_available"] else "torch"
    words = {"esmc_mlp": mlp_word, "esmc_attn": attn_word, "esmc_rope": rope_word, "fold_atom_attn": fold_word}
    if det and det.get("det_attn"):
        words["det_attn"] = det["det_attn"]
    rec.update({"fold": fold, "esmc": esmc, "words": words})
    return rec


def words(rec: dict) -> str:
    """Format the kernel choices as `key=value` pairs."""
    w = rec.get("words") or {}
    s = " ".join(f"{k}={w.get(k, 'unread')}" for k in WORD_KEYS)
    return s + (f" det_attn={w['det_attn']}" if w.get("det_attn") else "")


def guard_ruling(problems: list, mode_name: str) -> Optional[str]:
    """Return a notice about missing fast kernels, or None if `problems` is empty."""
    if not problems:
        return None
    from . import report as R

    return R.fast_env_line(mode_name, problems)


def require_problems(rec: dict, rope_pin: Optional[str] = None) -> list:
    """Return why the expected fast kernels are not in use, or an empty list.

    Kernels that were replaced on purpose are listed in `rec['require_exempt']` instead.
    """
    why = []
    if not rec.get("flash_attn_version"):
        why.append("flash_attn is not installed")
    if not rec.get("transformer_engine_version"):
        why.append("transformer_engine is not installed")
    w = rec.get("words") or {}
    exempt = []
    for k in WORD_KEYS:
        got, want = w.get(k, "unread"), FAST_ENV[k]
        if got == want:
            continue
        if k == "esmc_rope" and rope_pin == "torch" and got == "torch":
            exempt.append("esmc_rope=torch (the EF2INV-0003 fix uses the differentiable RoPE)")
            continue
        det_attn = w.get("det_attn")
        if det_attn == "flash_det" and k == "esmc_attn" and got == "flash_attn":
            exempt.append('esmc_attn=flash_attn (--det 1 uses deterministic flash-attn instead of xformers)')
            continue
        flag = {
            "esmc_mlp": "_te_available",
            "esmc_attn": "_xformers_available",
            "esmc_rope": "_flash_attn_rotary_available",
        }.get(k)
        src = (
            f"{FOLD_MODULE}.FLASH_ATTN_AVAILABLE={(rec.get('fold') or {}).get('FLASH_ATTN_AVAILABLE')}"
            if k == "fold_atom_attn"
            else f"{ESMC_MODULE}.{flag}={(rec.get('esmc') or {}).get(flag)}"
        )
        why.append(f"{k}={got} (expected {want}; {src})")
    rec["require_exempt"] = exempt
    if not why:
        return []
    return [f"{' and '.join(why)}. Install flash_attn, transformer_engine and xformers (STOCK.md, 'Stack')"]


def gpu_problems() -> list:
    """Return a problem if the installed flash-attn can't run on this GPU."""
    import torch

    fold = sys.modules.get(FOLD_MODULE)
    try:
        if getattr(fold, "FLASH_ATTN_AVAILABLE", False):
            fold.flash_attn_func(*torch.zeros(3, 1, 8, 1, 32, dtype=torch.float16, device="cuda"))
    except RuntimeError as error:
        if "no kernel image" in str(error) or "Ampere GPUs or newer" in str(error):
            return ["the installed flash-attn can't run on this GPU. STOCK.md says which build each GPU needs"]
    return []
