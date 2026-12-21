"""Check which optional kernels a loaded ESM C model actually uses.

Each kernel gets a status such as `engaged:<impl>@<version>` or `fallback:<impl>:<why>`, which is
compared with the versions pinned in stock/PINS.json. A mismatch is reported but does not stop
the run.
"""

from __future__ import annotations

import importlib
import importlib.metadata as md
import importlib.util
import logging
import re
import sys
from typing import Dict, List, Optional, Tuple

from . import modes, report as _report

UPSTREAM_KERNELS = "esm.models.esmc.kernels"
UPSTREAM_LAYERS = "esm.models.esmc.layers"
FLASH_ATTN_CLASS = "EsmcFlashMultiHeadAttention"  # Subclass of the SDPA class, so it is checked first.
SDPA_ATTN_CLASS = "EsmcMultiHeadAttention"
FLAGS = ("TE_INSTALLED", "XFORMERS_INSTALLED", "FLASH_ATTN_INSTALLED", "FLASH_ATTN_ROTARY_INSTALLED")
BOUND_FUNCTIONS = (
    "flash_attn_varlen_qkvpacked_func",
    "flash_attn_func",
    "unpad_input",
    "pad_input",
    "apply_triton_rotary",
    "te",
    "xops",
)
VIAS = ("stock", "kit")

_WARNINGS: List[str] = []
_STATE: Dict[str, object] = {"records": {}, "last": None, "listening": False}


class _Catch(logging.Handler):
    def emit(self, record):  # noqa: D401
        try:
            _WARNINGS.append(record.getMessage())
        except Exception:  # noqa: BLE001  # Log capture must never break the run.
            pass


def listen() -> None:
    """Capture warnings logged by upstream's kernels module.

    Call before importing upstream.
    """
    if _STATE["listening"]:
        return
    logging.getLogger(UPSTREAM_KERNELS).addHandler(_Catch(level=logging.WARNING))
    _STATE["listening"] = True


def warnings_seen() -> List[str]:
    return list(_WARNINGS)


def _dist_version(name: str) -> Optional[str]:
    try:
        return md.version(name)
    except md.PackageNotFoundError:
        return None


def _importable(modname: str) -> bool:
    try:
        return importlib.util.find_spec(modname) is not None
    except Exception:  # noqa: BLE001
        return False


def _import_error(modname: str) -> Optional[str]:
    """Retry an import that upstream's try/except swallowed, returning the error text."""
    try:
        importlib.import_module(modname)
        return None
    except Exception as e:  # noqa: BLE001
        return f"{type(e).__name__}: {e}"


def _token(text, limit: int = 96) -> str:
    t = re.sub(r"\s+", "_", str(text)).strip("_")
    return t[:limit]


def _why_not(modname: str, dist: str) -> str:
    """Return why upstream did not import an optional kernel library."""
    if _dist_version(dist) is None and not _importable(modname.split(".")[0]):
        return "absent"
    err = _import_error(modname)
    return f"import-error({_token(err)})" if err else "importable-unbound"


def _module_version(top: str, dist: str) -> Optional[str]:
    mod = sys.modules.get(top)
    v = getattr(mod, "__version__", None) if mod is not None else None
    return str(v) if v else _dist_version(dist)


def _norm_version(v: Optional[str]) -> Optional[str]:
    return None if v is None else str(v).split("+", 1)[0].strip()


def _cls_id(t: type) -> str:
    return f"{t.__module__}.{t.__qualname__}"


def _model_of(x) -> Tuple[object, object]:
    """Return (top-level model, core EsmcModel) for an SDK client or a model."""
    m = getattr(x, "model", x)
    core = getattr(m, "esmc", m)
    return m, core


def census(x, rule: Optional[str] = None) -> dict:
    """Return a loaded model's layer classes and the status of each optional kernel.

    If flash attention was turned off, `rule` is reported as the reason.
    """
    K = sys.modules.get(UPSTREAM_KERNELS)
    L = sys.modules.get(UPSTREAM_LAYERS)
    if K is None or L is None:
        raise RuntimeError("esm has not been imported. Load a model before checking its kernels.")
    m, core = _model_of(x)
    blocks = list(getattr(getattr(core, "transformer", None), "blocks", None) or [])
    if not blocks:
        raise RuntimeError("Cannot check the kernels: the model has no esmc.transformer.blocks.")
    p0 = next(core.parameters())
    device, dtype = p0.device.type, str(p0.dtype).replace("torch.", "")
    flash_cls, sdpa_cls = getattr(L, FLASH_ATTN_CLASS), getattr(L, SDPA_ATTN_CLASS)
    attn = {type(b.attn) for b in blocks}
    qkv = {type(b.attn.layernorm_qkv) for b in blocks}
    outp = {type(b.attn.out_proj) for b in blocks}
    ffn = {type(b.ffn) for b in blocks}
    rot = {type(b.attn.rotary) for b in blocks}
    flags = {k: bool(getattr(K, k, False)) for k in FLAGS}
    funcs = {}
    for n in BOUND_FUNCTIONS:
        obj = getattr(K, n, None)
        # Unwrap wrappers that keep the original function as `orig` or `orig_packed`.
        obj = getattr(getattr(obj, "__self__", None), "orig_packed", getattr(obj, "orig", obj))
        funcs[n] = (
            None
            if obj is None
            else (getattr(obj, "__module__", None) or getattr(obj, "__name__", None) or type(obj).__name__)
        )
    use_flash = bool(getattr(core, "_use_flash_attn", False))
    attn_impl = getattr(getattr(m, "config", None), "attn_implementation", None) or getattr(
        getattr(core, "config", None), "attn_implementation", None
    )
    rec = {
        "device": device,
        "dtype": dtype,
        "n_blocks": len(blocks),
        "flags": flags,
        "functions": funcs,
        "use_flash_attn_resolved": use_flash,
        "attn_implementation_requested": attn_impl,
        "bound": {
            "attn": sorted(_cls_id(t) for t in attn),
            "layernorm_qkv": sorted(_cls_id(t) for t in qkv),
            "out_proj": sorted(_cls_id(t) for t in outp),
            "ffn": sorted(_cls_id(t) for t in ffn),
            "rotary": sorted(_cls_id(t) for t in rot),
        },
        "cuda_extensions": sorted(n for n in list(sys.modules) if n.startswith("flash_attn") and n.endswith("_cuda")),
        "versions": {
            "flash_attn": _module_version("flash_attn", "flash_attn"),
            "transformer_engine": _module_version("transformer_engine", "transformer_engine"),
            "xformers": _module_version("xformers", "xformers"),
        },
        "upstream_warnings": warnings_seen(),
    }
    A = modes.ACCELERATORS
    words: Dict[str, str] = {}
    all_flash = all(issubclass(t, flash_cls) for t in attn)
    all_sdpa = all(issubclass(t, sdpa_cls) and not issubclass(t, flash_cls) for t in attn)
    fa_fn = funcs.get("flash_attn_varlen_qkvpacked_func") or ""
    if all_flash and use_flash and flags["FLASH_ATTN_INSTALLED"] and fa_fn.startswith("flash_attn"):
        words["flash_attn"] = f"engaged:{A['flash_attn']['engaged']}@{rec['versions']['flash_attn']}"
    elif not flags["FLASH_ATTN_INSTALLED"]:
        words["flash_attn"] = f"fallback:{A['flash_attn']['fallback']}:{_why_not('flash_attn', 'flash_attn')}"
    elif all_sdpa:
        # The SDPA class can still run flash_attn_func on unmasked batches.
        dense = (funcs.get("flash_attn_func") or "").startswith("flash_attn")
        if attn_impl and attn_impl != "flash_attention_2" and rule and dense and device == "cuda":
            words["flash_attn"] = (
                f"off-by-rule:{rule}(use_flash_attn=False;sdpa-class;{A['flash_attn']['engaged']}@"
                f"{rec['versions']['flash_attn']})"
            )
        elif attn_impl and attn_impl != "flash_attention_2":
            words["flash_attn"] = f"off-by-route:sdpa-class:attn_implementation={_token(attn_impl)}" + (
                "" if dense else ";flash_attn_func-unbound"
            )
        else:
            words["flash_attn"] = f"fallback:sdpa-class:{'not-cuda' if device != 'cuda' else 'unresolved'}"
    else:
        words["flash_attn"] = f"fallback:mixed:{_token(','.join(sorted(t.__name__ for t in attn)))}"
    r_fn = funcs.get("apply_triton_rotary") or ""
    if flags["FLASH_ATTN_ROTARY_INSTALLED"] and r_fn.startswith("flash_attn") and device == "cuda":
        words["rotary"] = f"engaged:{A['rotary']['engaged']}@{rec['versions']['flash_attn']}"
    elif not flags["FLASH_ATTN_ROTARY_INSTALLED"]:
        words["rotary"] = f"fallback:{A['rotary']['fallback']}:{_why_not('flash_attn.ops.triton.rotary', 'flash_attn')}"
    else:
        words["rotary"] = (
            f"fallback:{A['rotary']['fallback']}:{'not-cuda' if device != 'cuda' else 'unbound(' + _token(r_fn) + ')'}"
        )
    te_sites = qkv | outp | ffn
    te_bound = all(t.__module__.startswith("transformer_engine") for t in te_sites)
    te_any = any(t.__module__.startswith("transformer_engine") for t in te_sites)
    if flags["TE_INSTALLED"] and te_bound and (funcs.get("te") or "").startswith("transformer_engine"):
        words["te"] = (
            f"engaged:{A['te']['engaged']}@{rec['versions']['transformer_engine']}("
            f"{','.join(sorted({t.__name__ for t in te_sites}))})"
        )
    elif not flags["TE_INSTALLED"]:
        words["te"] = f"fallback:{A['te']['fallback']}:{_why_not('transformer_engine.pytorch', 'transformer_engine')}"
    elif not te_any:
        words["te"] = f"fallback:{A['te']['fallback']}:{'not-cuda' if device != 'cuda' else 'unresolved'}"
    else:
        words["te"] = f"fallback:mixed:{_token(','.join(sorted(t.__name__ for t in te_sites)))}"
    if flags["XFORMERS_INSTALLED"]:
        words["xformers"] = f"present:{rec['versions']['xformers']}"
    elif _dist_version("xformers") is not None or _importable("xformers"):
        words["xformers"] = f"present-broken:{rec['versions']['xformers']}"
    else:
        words["xformers"] = "absent"
    assert tuple(words) == tuple(A), (tuple(words), tuple(A))
    rec["words"] = words
    rec["rule"] = rule
    return rec


def expected(p: dict, stack_name: str, call: Optional[dict] = None, rule: Optional[str] = None) -> Dict[str, str]:
    """Return each kernel's expected status, given the versions pinned in stock/PINS.json."""
    st = (p.get("stacks") or {}).get(stack_name)
    if st is None:
        raise modes.ResolveError(f"stock/PINS.json has no entry {stack_name!r} under 'stacks'")
    flash_off_by_rule = bool(rule) and (call or {}).get("use_flash_attn") is False
    out = {}
    for name, a in modes.ACCELERATORS.items():
        if a["pin"] is None:
            out[name] = "absent"
        elif st.get(a["pin"]):
            if name == "flash_attn" and flash_off_by_rule:
                out[name] = f"off-by-rule:{rule}(use_flash_attn=False;sdpa-class;{a['engaged']}@{st[a['pin']]})"
            else:
                out[name] = f"engaged:{a['engaged']}@{st[a['pin']]}"
        else:
            out[name] = f"fallback:{a['fallback']}:absent"
    return out


def _strip_local_versions(word: str) -> str:
    return re.sub(r"@([^;()+@]+)\+[^;()]*", r"@\1", word or "")


def word_matches(observed: str, exp: str) -> bool:
    """Return whether an observed status matches the expected one."""
    if exp.startswith("engaged:"):
        mo = re.match(r"^engaged:([^@]+)@([^()]*)(\(.*\))?$", observed or "")
        me = re.match(r"^engaged:([^@]+)@(.*)$", exp)
        return bool(
            mo and me and mo.group(1) == me.group(1) and _norm_version(mo.group(2)) == _norm_version(me.group(2))
        )
    return _strip_local_versions(observed) == _strip_local_versions(exp)


def differences(words: Dict[str, str], exp: Dict[str, str]) -> List[Tuple[str, str, str]]:
    return [(n, words.get(n, "unread"), e) for n, e in exp.items() if not word_matches(words.get(n, "unread"), e)]


def require(rec: dict, printer=print) -> dict:
    """Record and print each kernel whose status differs from the expected one."""
    diffs = differences(rec["words"], rec["expected"])
    rec["differences"] = [{"accelerator": n, "observed": o, "expected": e} for n, o, e in diffs]
    rec["verdict"] = "short" if diffs else "ok"
    if diffs:
        rec["short_line"] = _report.kernels_short_line(rec)
        printer(rec["short_line"])
    return rec


def prove_once(
    x,
    *,
    mode: str,
    via: str,
    regime: Optional[str] = None,
    call: Optional[dict] = None,
    rule: Optional[str] = None,
    p: Optional[dict] = None,
    printer=print,
) -> dict:
    """Check and report a model's kernels, once per model object.

    `call` holds the `from_pretrained` keywords used to load the model.
    """
    m, _core = _model_of(x)
    key = id(m)
    done = _STATE["records"].get(key)  # type: ignore[union-attr]
    if done is not None:
        return done
    if via not in VIAS:
        raise ValueError(f"via {via!r} is not one of {VIAS}")
    if p is None:
        from . import stack as _stack

        p = _stack.pins()
    sor = modes.pinned_stack(p)
    rec = census(x, rule=rule)
    rec.update(
        {
            "mode": modes.check_mode(mode),
            "route": modes.ROUTE_WORDS[modes.check_mode(mode)],
            "via": via,
            "regime": modes.check_regime(regime),
            "pinned_stack": sor,
            "stack_token": sor,
            "call": {k: str(v) for k, v in (call or {}).items()},
            "expected": expected(p, sor, call, rule),
        }
    )
    rec["line"] = _report.kernels_line(rec)
    if _report.verbose():
        printer(rec["line"])
    _STATE["records"][key] = rec  # type: ignore[index]
    _STATE["last"] = rec
    try:
        return require(rec, printer=printer)
    finally:
        sys.stdout.flush()


def record() -> Optional[dict]:
    """Return this process's last kernel check, or None."""
    return _STATE["last"]  # type: ignore[return-value]


def _reset_for_tests() -> None:
    _STATE["records"] = {}
    _STATE["last"] = None
    del _WARNINGS[:]
