"""Run some of OpenDDE's LayerNorms on opt_core's Triton kernels.

Other calls run upstream's FusedLayerNorm. Outputs are close to upstream's, not bit-identical.
"""

from __future__ import annotations

import os
import sys
import threading

from opt_core.lost import raise_if_from_a_signal

TAG = "opendde-opt"
LEVER = "ln_core"
ENV = "ODDE_LN"
TARGET = "opendde.model.layer_norm.layer_norm"
ATTR = "FusedLayerNorm.forward"
SERVED_WIDTHS = (384,)  # Other widths fall back to upstream.
STATS = {"installed": False, "armed": False, "patch": None, "word": None, "calls": 0}
STEPGRAPH_MODULE = "opendde_opt.stepgraph"


WINDOW_WORDS = ("big",)  # Modes that fall back to upstream throughout a CUDA-graphed sampler call.


def _stepgraph_window() -> bool:
    return COUNTS.get("word") in WINDOW_WORDS and _sampler_is_graphed()


def _sampler_is_graphed() -> bool:
    sg = sys.modules.get(STEPGRAPH_MODULE)
    try:
        return bool(sg is not None and sg.planning())
    except Exception:  # pragma: no cover
        return False


COUNTS: dict = {
    "active": False, "word": None, "calls": 0, "stock_calls": 0, "rows": {}, "cells": {}, "asides": {}, "refusals": {},
    "errors": {}, "classes": 0, "dtypes": {}, "stack": None,
}
_LOCK = threading.Lock()
_CACHE: dict = {}
_ST = {"PL": None, "cc": None, "stack": None, "has_triton": None, "stock_rows": ()}


class ActivationError(RuntimeError):
    pass


def word(environ=None) -> str | None:
    if environ is None:
        w = (os.environ.get("ODDE_LN") or "").strip()
    else:
        w = (environ.get("ODDE_LN") or "").strip()
    return None if w in ("", "off", "0") else w


def _bump(section: str, key: str, n: int = 1) -> None:
    d = COUNTS[section]
    d[key] = int(d.get(key) or 0) + n


def _provider():
    if _ST["PL"] is None:
        from opt_core.kernels import ln as PL

        _ST["PL"] = PL
        _ST["stock_rows"] = tuple(getattr(PL, "STOCK_ROWS", ()))
        try:
            import triton  # noqa: F401

            _ST["has_triton"] = True
        except ImportError:
            _ST["has_triton"] = False
    return _ST["PL"]


def _decide(x, C: int, rows: int, aligned: bool):
    """Return the cached kernel choice for a call's shape, dtype and alignment."""
    key = (C, x.dtype, rows, aligned)
    hit = _CACHE.get(key)
    if hit is not None:
        return hit
    import torch

    PL = _provider()
    if _ST["cc"] is None:
        _ST["cc"] = tuple(torch.cuda.get_device_capability(x.device))
        try:
            _ST["stack"] = PL.stack_word(x.device)
        except Exception:  # noqa: BLE001
            _ST["stack"] = None
        COUNTS["stack"] = _ST["stack"]
    n_tok = int(round(rows**0.5))
    cw = PL.cell_for_rows(rows, n_tok, C)
    if cw is None:
        dec = ("stock", "no_cell_family:c%d" % C)
    else:
        try:
            sel = PL.select(
                _ST["cc"],
                x.dtype,
                cw,
                n_tok,
                word=STATS["word"],
                widen=False,
                out=None,
                C=C,
                has_triton=_ST["has_triton"],
                aligned=aligned,
                stack=_ST["stack"],
                rows=rows,
                capture=False,
            )
        except PL.Refusal as r:
            _bump("refusals", "%s:%s" % (getattr(r, "row", None) or STATS["word"], getattr(r, "kind", "refused")))
            dec = ("stock", "refused:%s" % (getattr(r, "kind", "refused"),))
        else:
            arm = PL.arm_word(sel.row, sel.variant)
            # `rfd` passes 16-bit inputs to PyTorch, which returns float32 under autocast.
            if sel.row in _ST["stock_rows"] or (sel.row == "rfd" and x.dtype != torch.float32):
                dec = ("stock", "stock_cell:%s" % arm)
            else:
                dec = ("serve", sel, arm)
                _bump("cells", str(sel.cell), 0)
    _CACHE[key] = dec
    COUNTS["classes"] = len(_CACHE)
    return dec


def make_forward(orig):
    """Wrap FusedLayerNorm.forward to run supported calls on the selected kernel."""
    import torch

    def _aside_reason(self, input):
        """Return why upstream handles this call, or None."""
        ns = self.normalized_shape
        C = int(ns[-1]) if len(ns) == 1 else None
        if C is None or C not in SERVED_WIDTHS:
            return "form:c%s" % ("x".join(str(int(v)) for v in ns) if C is None else C)
        if self.weight is None or self.bias is None:
            return "form:affine_%s" % (
                "none"
                if (self.weight is None and self.bias is None)
                else "weight_only"
                if self.bias is None
                else "bias_only"
            )
        if not input.is_cuda:
            return "cpu_tensor"
        if torch.is_grad_enabled() and (input.requires_grad or self.weight.requires_grad):
            return "autograd"
        if input.dtype not in (torch.bfloat16, torch.float32):
            return "dtype:%s" % str(input.dtype).replace("torch.", "")
        # The sampler's graph must use the same kernel as its other steps, or it fails its comparison with them.
        if torch.cuda.is_current_stream_capturing() and not _sampler_is_graphed():
            return "capturing"
        if _stepgraph_window():
            return "stepgraph_window"
        if input.numel() == 0:
            return "empty"
        return None

    from .smalln import below_now

    def forward(self, input):  # noqa: A002
        if STATS["word"] is None or below_now():
            return orig(self, input)
        y = None
        C = rows = aligned = None
        try:
            why = _aside_reason(self, input)
            if why is None:
                C = int(self.normalized_shape[-1])
                x = input.contiguous()  # Same as upstream's own first statement (FusedLayerNormAffineFunction.forward).
                rows = x.numel() // C
                aligned = (x.data_ptr() % 16 == 0) and ((C * x.element_size()) % 16 == 0)
                dec = _decide(x, C, rows, aligned)
                if dec[0] == "stock":
                    why = dec[1]
                else:
                    sel, arm = dec[1], dec[2]
                    d = x.dtype
                    y, _ = _ST["PL"].layer_norm(x, (C,), self.weight.to(d), self.bias.to(d), self.eps, selection=sel)
                    if y.dtype != d or y.shape != x.shape:
                        yd, ys, y = y.dtype, tuple(y.shape), None
                        raise TypeError(
                            "kernel %s returned %s%s for input %s%s"
                            % (arm, str(yd).replace("torch.", ""), ys, str(d).replace("torch.", ""), tuple(x.shape))
                        )
        except Exception as e:  # noqa: BLE001  # Later calls with the same shape, dtype and alignment go to upstream.
            raise_if_from_a_signal(e)
            y = None
            why = "error:%s" % type(e).__name__
            _bump("errors", type(e).__name__)
            if C and rows:
                _CACHE[(C, input.dtype, rows, aligned)] = ("stock", why)
            if int(sum(COUNTS["errors"].values())) <= 3:
                print(
                    f"[{TAG}] NOTE ln_core: {type(e).__name__}: {str(e)[:160]}. Falling back to the original OpenDDE "
                    "LayerNorm for this input shape.",
                    file=sys.stderr,
                    flush=True,
                )
        if y is None:  # Call upstream outside the try so its errors propagate.
            COUNTS["stock_calls"] += 1
            _bump("asides", why)
            return orig(self, input)
        COUNTS["calls"] += 1
        STATS["calls"] = COUNTS["calls"]
        _bump("rows", arm)
        _bump("cells", str(sel.cell))
        _bump("dtypes", str(d).replace("torch.", ""))
        return y.view(input.shape) if y.shape != input.shape else y

    forward.__wrapped__ = orig
    forward._odde_ln_core = True
    return forward


def _sync() -> None:
    p = STATS.get("patch")
    if p is not None:
        STATS["installed"], STATS["armed"] = p.state == "installed", p.state == "armed"


def install(environ=None) -> None:
    """Patch FusedLayerNorm.forward now or when its module is imported, if `ODDE_LN` enables it."""
    from opt_core import autoload

    w = word(environ)
    STATS["word"] = w
    COUNTS["word"] = w
    COUNTS["active"] = w is not None
    if w is None:
        return
    _sync()
    if STATS["installed"] or STATS["armed"]:
        return
    try:
        STATS["patch"] = autoload.patch_attr_at_import(TARGET, ATTR, make_forward, tag=TAG, name=LEVER)
    except autoload.PatchError as e:
        raise ActivationError(str(e)) from None
    _sync()


def bound() -> bool:
    lm = sys.modules.get(TARGET)
    cls = getattr(lm, "FusedLayerNorm", None) if lm is not None else None
    f = getattr(cls, "forward", None) if cls is not None else None
    return bool(getattr(f, "_odde_ln_core", False))


def aside_word() -> str | None:
    c = COUNTS
    if int(c.get("calls") or 0) > 0 or int(c.get("stock_calls") or 0) == 0 or c.get("errors"):
        return None
    return "aside:" + ",".join(f"{k}:{v}" for k, v in sorted((c.get("asides") or {}).items()))


def fallbacks(planned) -> list:
    out = []
    if LEVER not in (planned or []) or STATS["word"] is None:
        return out
    _sync()
    if sys.modules.get(TARGET) is not None and not bound():
        out.append(
            f"{LEVER}:FusedLayerNorm.forward not patched (patch state {getattr(STATS.get('patch'), 'state', None)})"
        )
    if COUNTS.get("errors"):
        out.append(f"{LEVER}:served_row_errors=" + ",".join(f"{k}:{v}" for k, v in sorted(COUNTS["errors"].items())))
    return out


def describe() -> dict:
    return {
        "word": COUNTS.get("word"),
        "calls": int(COUNTS.get("calls") or 0),
        "stock_calls": int(COUNTS.get("stock_calls") or 0),
        "rows": dict(COUNTS.get("rows") or {}),
        "cells": {k: v for k, v in (COUNTS.get("cells") or {}).items() if v},
        "asides": dict(COUNTS.get("asides") or {}),
        "refusals": dict(COUNTS.get("refusals") or {}),
        "errors": dict(COUNTS.get("errors") or {}),
        "classes": int(COUNTS.get("classes") or 0),
        "dtypes": dict(COUNTS.get("dtypes") or {}),
        "stack": COUNTS.get("stack"),
        "widths": ",".join(str(c) for c in SERVED_WIDTHS),
        "bound": bound(),
    }


def kit_stats() -> dict:
    return describe()


def reset_counts() -> None:
    for k in ("calls", "stock_calls", "classes"):
        COUNTS[k] = 0
    for k in ("rows", "cells", "asides", "refusals", "errors", "dtypes"):
        COUNTS[k] = {}
    _CACHE.clear()
    STATS["calls"] = 0


def _reset() -> None:
    reset_counts()
    STATS.update({"installed": False, "armed": False, "patch": None, "word": None})
    COUNTS.update({"active": False, "word": None, "stack": None})
    _ST.update({"PL": None, "cc": None, "stack": None, "has_triton": None, "stock_rows": ()})
