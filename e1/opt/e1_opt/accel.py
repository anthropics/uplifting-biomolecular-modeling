"""Check which optional accelerators upstream E1 loaded in this process.

Prints the status of flash_attn, hub_layernorm (a Triton RMSNorm kernel) and compiled flex_attention
when the first `E1Predictor` is constructed. Modes other than `off` can exit if an unexpected kernel
is loaded.
"""

from __future__ import annotations

import importlib.util
import logging
import os
import re
import sys
from typing import Callable, Dict, List, Optional, Tuple

from . import modes, report, stack
from ._names import EXIT_NOT_ACTIVE

ACCELERATORS = ("flash_attn", "hub_layernorm", "flex_attention")
IMPL = {"flash_attn": "flash_attn", "hub_layernorm": "triton_layer_norm", "flex_attention": "torch.compile"}
STOCK_ROUTES = ("stock", "default")
ROUTES = STOCK_ROUTES + modes.KIT_MODES
assert (
    ACCELERATORS == modes.KERNELS_ALL == report.KERNELS_ACCELERATORS
    and tuple(IMPL) == ACCELERATORS
    and ROUTES == report.KERNELS_ROUTES
)

# Upstream fallback warnings per accelerator, as (logger name, message substring).
UPSTREAM_FALLBACK_LOGS = {"hub_layernorm": ("E1.modeling", "Failed to load triton layer norm kernel")}
FLASH_ENV = "USE_FLASH_ATTN"  # Upstream's flash-attention environment variable, read as in flash_attention.py L16.
_RE_SNAPSHOT = re.compile(r"snapshots[/\\]([0-9a-f]{40})[/\\]")
_TRAP = {"installed": False, "records": []}
_HOOK = {"installed": [], "fired": False, "result": None, "config": None, "finder": None}


def engaged(accel: str, version) -> str:
    return f"engaged:{IMPL[accel]}@{version}"


def _clean(s, n: int = 72) -> str:
    s = re.sub(r"[^A-Za-z0-9_.:=+@/<>-]+", "_", str(s)).strip("_")
    return s[:n]


def _qual(f) -> str:
    if f is None:
        return "None"
    return f"{getattr(f, '__module__', '?')}.{getattr(f, '__qualname__', getattr(f, '__name__', type(f).__name__))}"


def route_name(mode: str) -> str:
    return "stock" if mode == "off" else mode


class _Trap(logging.Handler):
    def emit(self, record):  # noqa: D401
        try:
            msg = record.getMessage()
        except Exception:  # noqa: BLE001
            msg = str(record.msg)
        for accel, (name, head) in UPSTREAM_FALLBACK_LOGS.items():
            if record.name == name and head in msg:
                _TRAP["records"].append((accel, msg))


def trap_upstream_logs() -> None:
    """Attach a handler for upstream fallback warnings.

    Call before importing upstream, which logs them at import.
    """
    if _TRAP["installed"]:
        return
    h = _Trap(level=logging.DEBUG)
    for _accel, (name, _head) in UPSTREAM_FALLBACK_LOGS.items():
        logging.getLogger(name).addHandler(h)
    _TRAP["installed"] = True


def trapped(accel: str) -> Optional[str]:
    for a, msg in reversed(_TRAP["records"]):
        if a == accel:
            return msg
    return None


def _is_compiled(f) -> bool:
    """Return whether `f` is a torch.compile wrapper."""
    return f is not None and (
        hasattr(f, "_torchdynamo_orig_callable")
        or type(f).__module__.startswith("torch._dynamo")
        or getattr(f, "__module__", "").startswith("torch._dynamo")
    )


def _read_flash_attn(FA, A, words: dict, details: dict) -> None:
    env = os.environ.get(FLASH_ENV, "1")
    if FA is None or A is None:
        words["flash_attn"] = "absent(E1.model.attention_not_loaded)"
        return
    fn = getattr(FA, "flash_attn_varlen_func", None)
    pkg = sys.modules.get("flash_attn")
    hop = getattr(A, "flash_attention_func", None) is getattr(FA, "flash_attention_func", None) is not None
    ext = "flash_attn_2_cuda" in sys.modules
    details["flash_attn"] = {
        FLASH_ENV: env,
        "varlen_func": _qual(fn),
        "hop_intact": hop,
        "flash_attn_2_cuda_loaded": ext,
        "package_version": getattr(pkg, "__version__", None),
        "package_file": getattr(pkg, "__file__", None),
    }
    if fn is None:
        try:
            spec = importlib.util.find_spec("flash_attn")
        except (ImportError, ValueError):
            spec = None
        words["flash_attn"] = (
            "absent(flash_attn_not_installed)" if spec is None else "fallback:flex(flash_attn_import_failed)"
        )
    elif env != "1":
        words["flash_attn"] = f"fallback:flex({FLASH_ENV}={_clean(env, 12)})"
    elif pkg is None or fn is not getattr(pkg, "flash_attn_varlen_func", None):
        words["flash_attn"] = f"fallback:unknown(varlen_func_is_{_clean(_qual(fn))})"
    elif not hop:
        words["flash_attn"] = (
            f"fallback:unknown(flash_attention_func_rebound_{_clean(_qual(getattr(A, 'flash_attention_func', None)))})"
        )
    elif not ext:
        words["flash_attn"] = "fallback:unknown(flash_attn_2_cuda_not_loaded)"
    else:
        words["flash_attn"] = engaged("flash_attn", getattr(pkg, "__version__", "unknown"))


def _read_site(A) -> str:
    """Return a label for the implementation of `Attention._flash_attn`."""
    if A is None or not hasattr(A, "Attention"):
        return "unknown(E1.model.attention_not_loaded)"
    per_call = getattr(sys.modules.get("e1_engines.e1.kits.eager.dispatch"), "_D", {}).get("on", {})
    f = per_call.get((A.Attention, "_flash_attn")) or A.Attention.__dict__.get("_flash_attn")
    mod = getattr(f, "__module__", "") or ""
    if mod == "E1.model.attention":
        return "stock"
    if mod.startswith("e1_engines.e1.kits.attn"):
        return "kit_attn"
    return f"other({_clean(_qual(f))})"


def _read_hub_layernorm(M, words: dict, details: dict) -> None:
    if M is None:
        words["hub_layernorm"] = "absent(E1.modeling_not_loaded)"
        return
    ln = getattr(M, "layer_norm", None)
    if ln is None:
        why = trapped("hub_layernorm") or "get_kernel_failed"
        details["hub_layernorm"] = {"loaded": False, "upstream_warning": trapped("hub_layernorm")}
        words["hub_layernorm"] = f"fallback:torch_rmsnorm({_clean(why.split(';')[0], 60)})"
        return
    fn = getattr(ln, "rms_norm_fn", None)
    f = getattr(ln, "__file__", None) or getattr(getattr(fn, "__code__", None), "co_filename", "") or ""
    m = _RE_SNAPSHOT.search(f)
    rev = stack.load_pins().KERNEL["rev"] if f.endswith(stack.OWN_KERNEL) else m and m.group(1)
    try:
        k = fn.__globals__.get("_layer_norm_fwd_1pass_kernel")  # Kernel that `rms_norm_fn` calls.
        kind = type(k).__name__
    except Exception:  # noqa: BLE001
        kind = "unreadable"
    details["hub_layernorm"] = {"loaded": True, "file": f, "rev": rev, "kernel_type": kind}
    if kind != "Autotuner":
        words["hub_layernorm"] = f"fallback:unknown(_layer_norm_fwd_1pass_kernel_is_{_clean(kind, 24)})"
    else:
        words["hub_layernorm"] = engaged("hub_layernorm", (rev or "unknown")[:8])


def _read_flex(FX, words: dict, details: dict) -> None:
    if FX is None:
        words["flex_attention"] = "absent(E1.model.flex_attention_not_loaded)"
        return
    f = getattr(FX, "flex_attention", None)
    torch = sys.modules.get("torch")
    details["flex_attention"] = {
        "callable": _qual(f),
        "type": _qual(type(f)) if f is not None else None,
        "compiled": _is_compiled(f),
    }
    if f is None:
        words["flex_attention"] = "absent(torch_flex_attention_import_failed)"
    elif _is_compiled(f):
        words["flex_attention"] = engaged("flex_attention", getattr(torch, "__version__", "unknown"))
    else:
        words["flex_attention"] = "fallback:eager(cuda_not_available_at_import)"


def read() -> dict:
    """Read accelerator status from modules already loaded in this process, importing nothing."""
    FA, A = sys.modules.get("E1.model.flash_attention"), sys.modules.get("E1.model.attention")
    M, FX = sys.modules.get("E1.modeling"), sys.modules.get("E1.model.flex_attention")
    words: Dict[str, str] = {}
    details: Dict[str, dict] = {}
    _read_flash_attn(FA, A, words, details)
    _read_hub_layernorm(M, words, details)
    _read_flex(FX, words, details)
    ups = None
    if FA is not None and hasattr(FA, "is_flash_attention_available"):
        try:
            ups = bool(FA.is_flash_attention_available())
        except Exception:  # noqa: BLE001
            ups = None
    return {"words": words, "site": _read_site(A), "upstream_says": ups, "details": details}


def expected(mode: str, pins) -> Dict[str, str]:
    """Return the status strings that `mode` should report at the pinned versions."""
    versions = {
        "flash_attn": pins.STACK["flash_attn"],
        "hub_layernorm": pins.KERNEL["rev"][:8],
        "flex_attention": pins.STACK["torch_version_str"],
    }
    return {a: engaged(a, versions[a]) for a in modes.kernels_expected(mode)}


def kernels_refusal_reason(mode: str, bad: List[Tuple[str, str, str]]) -> str:
    """Return the error message for unexpected kernels."""
    return (
        f"mode {mode} needs kernels that E1 isn't using here: "
        + ", ".join(f"{a}={w} (expected {x})" for a, w, x in bad)
        + ". Mode off can run without them"
    )


def fell_back(words: Dict[str, str], exp: Dict[str, str]) -> List[Tuple[str, str, str]]:
    """Return `(accel, status, expected)` for each accelerator whose status differs from expected."""
    return [(a, words.get(a, "absent(not_read)"), e) for a, e in exp.items() if words.get(a) != e]


def proof(mode: str, route: str, pins, emit: Optional[Callable[[str], None]] = None) -> dict:  # noqa: C901
    """Read, print and record accelerator status.

    Exit if an unexpected kernel is loaded, unless mode is `off`.
    """
    out = emit or (lambda s: report.should_print(s) and print(s, flush=True))
    res = read()
    exp = expected(mode, pins)
    bad = fell_back(res["words"], exp)
    out(report.kernels_line(mode, route, res["words"], res["site"], res["upstream_says"]))
    rec = {
        "mode": mode,
        "route": route,
        "words": res["words"],
        "site": res["site"],
        "upstream_says": res["upstream_says"],
        "expected": exp,
        "fell_back": [list(v) for v in bad],
        "details": res["details"],
    }
    _HOOK["result"] = rec
    if mode == "off" and any(a == "hub_layernorm" and w.startswith("engaged:") for a, w, _ in bad):
        out(
            f"{report.PREFIX} NOTE: E1 loaded another revision of the RMSNorm kernel "
            f"({res['words']['hub_layernorm'].rpartition('@')[2]}) than the expected one ({pins.KERNEL['rev'][:8]})."
        )
    # Accept any torch or flash-attn version, not only the pinned one.
    bad = [(a, w, x) for a, w, x in bad if a == "hub_layernorm" or not w.startswith("engaged:")]
    if stack._ARMED.get("declined"):  # Upstream code is running, so fail only on an unexpected RMSNorm kernel.
        bad = [
            (a, w, x) for a, w, x in bad if a == "hub_layernorm" and sys.modules["E1.modeling"].layer_norm is not None
        ]
    if bad and mode in modes.KIT_MODES:
        out(report.not_active_line(kernels_refusal_reason(mode, bad)))
        sys.stdout.flush()
        raise SystemExit(EXIT_NOT_ACTIVE)
    return rec


def result() -> Optional[dict]:
    return _HOOK["result"]


PREDICTOR_MODULE = "E1.predictor"


def install(mode: str, route: str, pins, emit: Optional[Callable[[str], None]] = None) -> None:
    """Hook `E1Predictor.__init__` to run the accelerator check once, without importing upstream."""
    if route not in ROUTES:
        raise ValueError(f"route {route!r} not in {ROUTES}")
    if (mode == "off" and route not in STOCK_ROUTES) or (mode != "off" and route != mode):
        raise ValueError(
            f"route {route!r} is not valid for mode {mode!r} (off: {'|'.join(STOCK_ROUTES)}; "
            "other modes: the mode's name)"
        )
    trap_upstream_logs()
    _HOOK["config"] = (mode, route, pins, emit)
    if PREDICTOR_MODULE in sys.modules:
        _wrap(sys.modules[PREDICTOR_MODULE])
        return
    if _HOOK.get("finder") is not None:
        return
    from ._autoload import Finder

    f = Finder(mode, on_fire=lambda _trigger: _wrap(sys.modules[PREDICTOR_MODULE]), triggers=(PREDICTOR_MODULE,))
    sys.meta_path.insert(0, f)
    _HOOK["finder"] = f


def _wrap(P) -> None:
    cls = P.E1Predictor
    orig = cls.__init__
    if getattr(orig, "_e1_opt_kernels", False):
        return
    mode, route, pins, emit = _HOOK["config"]

    def __init__(self, *args, **kwargs):
        orig(self, *args, **kwargs)
        if not _HOOK["fired"]:
            _HOOK["fired"] = True
            proof(mode, route, pins, emit)

    __init__._e1_opt_kernels = True
    __init__.__wrapped__ = orig
    cls.__init__ = __init__
    _HOOK["installed"].append((cls, orig))


def armed() -> bool:
    return bool(_HOOK["installed"]) or _HOOK.get("finder") is not None


def _reset_for_tests() -> None:
    for cls, orig in _HOOK["installed"]:
        cls.__init__ = orig
    f = _HOOK.get("finder")
    if f is not None:
        try:
            sys.meta_path.remove(f)
        except ValueError:
            pass
    _HOOK.update({"installed": [], "fired": False, "result": None, "config": None, "finder": None})
    _TRAP.update({"installed": False, "records": []})
