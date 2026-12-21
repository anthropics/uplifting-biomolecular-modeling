"""Report which attention, MLP and rotary kernels ESMFold2 runs in this process.

Kernels are inferred from upstream's availability flags and the model's module classes and forward
methods. ESMFOLD2_OPT_REQUIRE_FAST_ENV=1 makes missing fast kernels an error.
"""

from __future__ import annotations

import importlib
import importlib.metadata
import os
import sys
from typing import Dict, Iterable, List, Mapping, Optional, Tuple

COMMON_MODULE = "transformers.models.esmfold2.modeling_esmfold2_common"
ESMC_MODULE = "transformers.models.esmc.modeling_esmc"
FLAG = "FLASH_ATTN_AVAILABLE"
ATOM_CLASS = "SWA3DRoPEAttention"
ENV_REQUIRE = "ESMFOLD2_OPT_REQUIRE_FAST_ENV"
WORD_FLASH, WORD_SDPA, WORD_UNREAD = "flash_attn", "sdpa", "unread"
WORD_TE, WORD_TORCH = "te", "torch"
WORD_ROPE_TRITON = "flash_attn_triton"
WORD_ESMC_SDPA, WORD_ESMC_VARLEN = "sdpa(chain_mask)", "flash_attn_varlen"
STOCK_WORD, BANDED_WORD = "stock", "banded"
FORWARD_KERNEL: Dict[str, tuple] = {  # Kernel that each forward method runs, with and without flash-attn.
    STOCK_WORD: (WORD_FLASH, WORD_SDPA),
    "instance:_swa_forward_cached": (WORD_FLASH, WORD_SDPA),
    "class:_swa_forward_cached": (WORD_FLASH, WORD_SDPA),
    BANDED_WORD: (WORD_SDPA, WORD_SDPA),
}
PACKAGES: Dict[str, dict] = {  # Optional packages that upstream tries to import.
    "flash_attn": {"dists": ("flash-attn", "flash_attn"), "module": "flash_attn"},
    "transformer_engine": {
        "dists": ("transformer-engine", "transformer_engine", "transformer_engine_torch"),
        "module": "transformer_engine.pytorch",
    },
    "xformers": {"dists": ("xformers",), "module": "xformers.ops"},
}
REQUIRED: Tuple[Tuple[str, str, str], ...] = (  # Each entry is (key in `state()`, expected kernel, module it needs).
    ("atom_attn", WORD_FLASH, "flash_attn"),
    ("esmc_mlp", WORD_TE, "transformer_engine.pytorch"),
    ("esmc_rope", WORD_ROPE_TRITON, "flash_attn.ops.triton.rotary"),
)
TE_CLASS_PREFIX = "transformer_engine"
TORCH_MLP_CLASSES = ("_PyTorchLayerNormMLP", "_PyTorchLayerNormLinear")
ESMC_ATTN_CLASSES = {"MultiHeadAttention": WORD_ESMC_SDPA, "_FlashMultiHeadAttention": WORD_ESMC_VARLEN}
REQUIRE_VALUES = {"1": True, "0": False, "": False}


def dist_version(key: str) -> Optional[str]:
    for name in PACKAGES[key]["dists"]:
        try:
            return importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError:
            continue
    return None


def versions() -> Dict[str, Optional[str]]:
    return {k: dist_version(k) for k in PACKAGES}


def metadata_words(vers: Optional[Mapping] = None) -> str:
    vers = versions() if vers is None else vers
    return " ".join(f"{k}={vers.get(k) or 'absent'}" for k in PACKAGES)


def import_error(module: str) -> Optional[str]:
    """Return why importing `module` fails, or None if it imports."""
    try:
        importlib.import_module(module)
        return None
    except Exception as e:  # noqa: BLE001
        # Catch broadly, since a broken binary wheel can raise OSError rather than ImportError.
        return f"{type(e).__name__}: {e}"[:300]


def _module(name: str, load: bool = False):
    mod = sys.modules.get(name)
    if mod is None and load:
        mod = importlib.import_module(name)
    return mod


def common_module(load: bool = False):
    return _module(COMMON_MODULE, load)


def esmc_module(load: bool = False):
    return _module(ESMC_MODULE, load)


def flag_state(common=None, load: bool = False) -> dict:
    mod = common if common is not None else common_module(load)
    if mod is None:
        return {"available": None, "read": False, "module": COMMON_MODULE}
    if not hasattr(mod, FLAG):
        raise AttributeError(
            f"{getattr(mod, '__name__', COMMON_MODULE)} has no attribute {FLAG!r}: the flash-attn switch in the "
            "original ESMFold2 code has moved"
        )
    return {"available": bool(getattr(mod, FLAG)), "read": True, "module": getattr(mod, "__name__", COMMON_MODULE)}


def esmc_flags(esmc=None, load: bool = False) -> Optional[dict]:
    try:
        mod = esmc if esmc is not None else esmc_module(load)
    except ImportError:
        mod = None
    if mod is None:
        return None
    return {
        k: (bool(getattr(mod, k)) if hasattr(mod, k) else None)
        for k in ("_te_available", "_xformers_available", "_flash_attn_available", "_flash_attn_rotary_available")
    }


def _forward_name(f) -> str:
    return str(getattr(getattr(f, "__func__", f), "__name__", type(f).__name__))


def forward_resolution(instances: Iterable, words: Optional[Mapping] = None) -> Dict[str, int]:
    """Count module instances by which forward method they use."""
    words = dict(words or {})
    out: Dict[str, int] = {}
    for m in instances:
        f = vars(m).get("forward")
        fn, where = (getattr(type(m), "forward", None), "class") if f is None else (f, "instance")
        base = getattr(fn, "__func__", fn)
        if base in words:
            word = words[base]
        elif where == "class" and _forward_name(fn) == "forward":
            word = STOCK_WORD
        else:
            word = f"{where}:{_forward_name(fn)}"
        out[word] = out.get(word, 0) + 1
    return dict(sorted(out.items()))


def _modules(model) -> List:
    return list(model.modules()) if model is not None and callable(getattr(model, "modules", None)) else []


def atom_instances(model, class_name: str = ATOM_CLASS) -> List:
    return [m for m in _modules(model) if type(m).__name__ == class_name]


def banded_words() -> dict:
    """Map atom_swa's banded forward to its label, if that module is loaded."""
    swa = sys.modules.get((__package__ or "esmfold2_opt") + ".atom_swa")
    fb = getattr(swa, "_forward_banded", None) if swa is not None else None
    return {fb: BANDED_WORD} if fb is not None else {}


def kernel_word(available: Optional[bool], resolution: Mapping[str, int]) -> str:
    """Return the name of the kernel that `SWA3DRoPEAttention.forward` runs."""
    if available is None:
        return WORD_UNREAD
    if not resolution:
        return FORWARD_KERNEL[STOCK_WORD][0 if available else 1]
    kernels: Dict[str, int] = {}
    for word, n in resolution.items():
        k = FORWARD_KERNEL.get(word)
        kw = k[0 if available else 1] if k else f"unknown({word})"
        kernels[kw] = kernels.get(kw, 0) + int(n)
    if len(kernels) == 1:
        return next(iter(kernels))
    return "mixed(" + ",".join(f"{k}x{v}" for k, v in sorted(kernels.items())) + ")"


def esmc_bound(model) -> dict:
    """Count the ESMC MLP and attention modules by implementation."""
    mlp: Dict[str, int] = {}
    attn: Dict[str, int] = {}
    for m in _modules(model):
        cls = type(m)
        if (cls.__module__ or "").startswith(TE_CLASS_PREFIX):
            mlp[WORD_TE] = mlp.get(WORD_TE, 0) + 1
        elif cls.__name__ in TORCH_MLP_CLASSES:
            mlp[WORD_TORCH] = mlp.get(WORD_TORCH, 0) + 1
        if cls.__name__ in ESMC_ATTN_CLASSES:
            w = ESMC_ATTN_CLASSES[cls.__name__]
            attn[w] = attn.get(w, 0) + 1
    return {"mlp": dict(sorted(mlp.items())), "attn": dict(sorted(attn.items()))}


def _one_word(counts: Mapping[str, int], default: str) -> str:
    if not counts:
        return default
    if len(counts) == 1:
        return next(iter(counts))
    return "mixed(" + ",".join(f"{k}x{v}" for k, v in sorted(counts.items())) + ")"


def esmc_state(model=None, esmc=None, load: bool = False) -> dict:
    flags = esmc_flags(esmc, load)
    bound = esmc_bound(model) if model is not None else {"mlp": {}, "attn": {}}
    if flags is None and not bound["mlp"]:
        return {
            "esmc_mlp": WORD_UNREAD,
            "esmc_attn": WORD_UNREAD,
            "esmc_rope": WORD_UNREAD,
            "esmc_flags": None,
            "esmc_bound": bound,
            "esmc_source": "unread",
        }
    if bound["mlp"] or bound["attn"]:
        mlp = _one_word(bound["mlp"], WORD_UNREAD)
        attn_w = _one_word(bound["attn"], WORD_ESMC_SDPA)
        source = "bound"
    else:
        mlp = WORD_TE if (flags or {}).get("_te_available") else WORD_TORCH
        attn_w = WORD_ESMC_SDPA
        source = "module"
    rope = (
        WORD_ROPE_TRITON
        if (flags or {}).get("_flash_attn_rotary_available")
        else (WORD_TORCH if flags is not None else WORD_UNREAD)
    )
    lm = getattr(model, "_esmc", None) if model is not None else None
    impl = getattr(getattr(lm, "config", None), "_attn_implementation", None) if lm is not None else None
    return {
        "esmc_mlp": mlp,
        "esmc_attn": attn_w,
        "esmc_rope": rope,
        "esmc_flags": flags,
        "esmc_bound": bound,
        "esmc_source": source,
        "esmc_attn_implementation": impl,
    }


def state(model=None, common=None, load: bool = False) -> dict:
    """Return the kernels in use, package versions and import errors for this process."""
    fs = flag_state(common, load)
    inst = atom_instances(model) if model is not None else []
    res = forward_resolution(inst, banded_words()) if inst else {}
    out = {
        "atom_attn": kernel_word(fs["available"], res),
        "upstream_flag": fs["available"],
        "atom_forward": res,
        "atom_modules": len(inst),
        "module": fs["module"],
    }
    out.update(esmc_state(model, load=load))
    out["versions"] = versions()
    errs: Dict[str, str] = {}
    if fs["read"] or out.get("esmc_flags") is not None:
        for k, spec in PACKAGES.items():
            e = import_error(spec["module"])
            if e:
                errs[k] = e
    out["import_errors"] = errs
    return out


def forward_words(resolution: Mapping[str, int]) -> str:
    return ",".join(f"{k}x{v}" for k, v in resolution.items()) or "-"


def words(st: Mapping, forward: Optional[bool] = None) -> str:
    parts = [f"atom_attn={st.get('atom_attn', WORD_UNREAD)}"]
    res = st.get("atom_forward") or {}
    if forward or (forward is None and res):
        parts.append(f"atom_forward={forward_words(res)}")
    for k in ("esmc_mlp", "esmc_attn", "esmc_rope"):
        parts.append(f"{k}={st.get(k, WORD_UNREAD)}")
    parts.append(metadata_words(st.get("versions") or {}))
    return " ".join(parts)


def require_value(environ: Optional[Mapping] = None) -> bool:
    """Parse ESMFOLD2_OPT_REQUIRE_FAST_ENV, rejecting values other than 1, 0 or empty."""
    environ = os.environ if environ is None else environ
    raw = (environ.get(ENV_REQUIRE) or "").strip()
    if raw not in REQUIRE_VALUES:
        raise ValueError(
            f"{ENV_REQUIRE}={raw!r} is invalid, expected 1 (stop unless the accelerated code paths "
            "are available) or 0/unset"
        )
    return REQUIRE_VALUES[raw]


def pinned_image() -> dict:
    """Return the "image" entry of `stack.pins()`, or {} if it can't be read."""
    try:
        from . import stack  # Import lazily, since only error messages need the pins.

        return dict(stack.pins().get("image") or {})
    except Exception:  # noqa: BLE001
        return {}


def _image_phrase(image: Optional[Mapping]) -> str:
    img = pinned_image() if image is None else dict(image)
    pk = img.get("python_packages") or {}
    have = ", ".join(f"{k} {v}" for k, v in pk.items()) or "the required versions"
    return f'the accelerated packages ({have}, listed under "image" in stock/PINS.json) are not all active'


def failing_words(st: Mapping) -> List[Tuple[str, str, str, str]]:
    return [(w, str(st.get(w, WORD_UNREAD)), want, mod) for w, want, mod in REQUIRED if st.get(w, WORD_UNREAD) != want]


def warn_of_slow_paths(prefix: str, st: Mapping) -> None:
    if missing := sorted({module.split(".")[0] for _, got, _, module in failing_words(st) if got != WORD_UNREAD}):
        print(
            f"{prefix} WARNING: running without {' and '.join(missing)}, which is slower, can need more memory "
            "and rounds differently",
            file=sys.stderr,
            flush=True,
        )


def require_refusal(st: Mapping, environ: Optional[Mapping] = None, image: Optional[Mapping] = None) -> Optional[str]:
    """If `ENV_REQUIRE` is enabled, return an error message for missing required kernels."""
    if not require_value(environ):
        return None
    bad = failing_words(st)
    if not bad:
        return None
    errs = dict(st.get("import_errors") or {})
    named = []
    for w, got, want, mod in bad:
        key = mod.split(".")[0]
        err = errs.get(key) or import_error(mod)
        named.append(
            f"{w}={got} (expected {want}"
            + (
                f"; import {mod}: {err}"
                if err
                else f"; {mod} imports but the ESMFold2 switch for it is off in this process"
            )
            + ")"
        )
    return (
        f"{ENV_REQUIRE}=1 requires the accelerated code paths, but this interpreter has "
        + ", ".join(named)
        + f" and {_image_phrase(image)}. Stopping with exit code 3 instead of using the slower code paths"
    )


def require_refusal_metadata(
    environ: Optional[Mapping] = None, image: Optional[Mapping] = None, vers: Optional[Mapping] = None
) -> Optional[str]:
    """Like `require_refusal`, but check only package metadata, without importing torch."""
    if not require_value(environ):
        return None
    vers = versions() if vers is None else dict(vers)
    need = sorted({mod.split(".")[0] for _, _, mod in REQUIRED})
    missing = [k for k in need if not vers.get(k)]
    if not missing:
        return None
    return (
        f"{ENV_REQUIRE}=1 requires the accelerated code paths, but the installed packages do not include "
        + ", ".join(missing)
        + f" ({metadata_words(vers)}). In this environment, {_image_phrase(image)}. Stopping with exit code 3"
    )


__all__ = [
    "COMMON_MODULE", "ESMC_MODULE", "FLAG", "ATOM_CLASS", "ENV_REQUIRE", "WORD_FLASH", "WORD_SDPA", "WORD_UNREAD",
    "WORD_TE", "WORD_TORCH", "WORD_ROPE_TRITON", "WORD_ESMC_SDPA", "WORD_ESMC_VARLEN", "STOCK_WORD", "BANDED_WORD",
    "FORWARD_KERNEL", "PACKAGES", "REQUIRED", "dist_version", "versions", "metadata_words", "import_error",
    "common_module", "esmc_module", "flag_state", "esmc_flags", "forward_resolution", "atom_instances", "kernel_word",
    "esmc_bound", "esmc_state", "state", "words", "forward_words", "require_value", "pinned_image", "failing_words",
    "require_refusal", "require_refusal_metadata",
]
