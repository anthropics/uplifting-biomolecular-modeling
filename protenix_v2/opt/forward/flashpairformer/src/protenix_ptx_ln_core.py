"""Use opt_core LayerNorm kernels for Protenix's FusedLayerNorm in modes `fast` and `big`.

Calls with bf16 input and fp32 weight use the selected kernel. Other calls, and shapes without
a kernel, run upstream's fast_layernorm.
"""

import os
import sys

# Modes that patch FusedLayerNorm. `exact` keeps upstream's fast_layernorm because no
# opt_core kernel is bit-identical to it.
WORDS = ("fast", "big")
ENV = "PTX_LN_TIER"
MARK = "LNCORE"

_STATE = {"installed": False, "word": None, "reason": None, "opt_core": None, "stack": None, "cc": None}
_STATS = {
    "calls": 0,
    "core": 0,
    "byname": 0,
    "byname_form": 0,
    "byname_stock": 0,
    "byname_uncovered": 0,
    "byname_refused": 0,
    "classes": 0,
}
_ROWS = {}
_BYNAME = {}
_UNCOVERED = {}
_MEMO = {}
_ORIG = {}


class Unavailable(Exception):
    pass


def word():
    return (os.environ.get(ENV) or "").strip()


def enabled():
    return bool(word())


def _decide(FACE, cc, x, C, rows, has_w, has_b):
    """Choose an opt_core kernel for one call shape, or return the reason to fall back.

    `capture=False` is deliberate so that kernel selection is the same inside and outside CUDA graphs.
    """
    import torch

    n = int(round(rows**0.5))
    cw = FACE.cell_for_rows(rows, n, C)
    if cw is None:
        return ("byname", "uncovered")
    try:
        import triton  # noqa: F401

        has_triton = True
    except ImportError:
        has_triton = False
    try:
        sel = FACE.select(
            cc,
            torch.bfloat16,
            cw,
            n,
            word=_STATE["word"],
            widen=True,
            out="bf16",
            capture=False,
            C=C,
            rows=rows,
            has_triton=has_triton,
            aligned=bool(FACE._rows_aligned(x, C)) if hasattr(FACE, "_rows_aligned") else True,
        )
    except FACE.Refusal as e:
        return ("byname", "refused:%s" % (getattr(e, "kind", None) or str(e))[:48].replace(" ", "_"))
    row = getattr(sel, "row", None)
    if row in getattr(FACE, "STOCK_ROWS", ()) or row is None:
        return ("byname", "stock:%s" % row)
    return ("core", sel)


def stock_values(module, dtype):
    """Return weight and bias as upstream uses them for this dtype."""
    import torch

    pair = module.weight, getattr(module, "bias", None)
    if dtype != torch.bfloat16 or pair[0] is None:
        return pair
    # Cache entries are never evicted, since CUDA graphs may hold their addresses.
    kept = vars(module).setdefault("_ptx_rounded", {})
    key = tuple((x.data_ptr(), x.is_inference() or x._version) for x in pair if x is not None)
    if (rounded := kept.get(key)) is None:
        rounded = tuple(x if x is None else x.detach().bfloat16().to(x.dtype) for x in pair)
        if not (pair[0].is_cuda and torch.cuda.is_current_stream_capturing()):
            kept[key] = rounded
    return rounded


def _make_forward(FACE, LNM, cc):
    import torch

    orig = LNM.FusedLayerNorm.forward

    def forward(self, input):
        _STATS["calls"] += 1
        w, b = self.weight, self.bias
        if input.dtype != torch.bfloat16 or w is None or w.dtype != torch.float32 or not input.is_cuda:
            _STATS["byname"] += 1
            _STATS["byname_form"] += 1
            return orig(self, input)
        C = int(self.normalized_shape[-1])
        if len(self.normalized_shape) != 1 or input.shape[-1] != C:
            _STATS["byname"] += 1
            _STATS["byname_form"] += 1
            return orig(self, input)
        rows = input.numel() // C if C else 0
        key = (C, rows, True, b is not None)
        dec = _MEMO.get(key)
        if dec is None:
            _STATS["classes"] += 1
            try:
                dec = _decide(FACE, cc, input, C, rows, True, b is not None)
            except Exception as e:  # Fall back to upstream rather than fail on a selection error.
                dec = ("byname", "error:%s" % type(e).__name__)
            _MEMO[key] = dec
            if dec[0] == "byname" and dec[1] == "uncovered":
                _UNCOVERED["bf16o|C%d|rows%d" % (C, rows)] = 0
        if dec[0] == "core":
            sel = dec[1]
            try:
                y, _ = FACE.layer_norm(
                    input,
                    (C,),
                    *stock_values(self, input.dtype),
                    self.eps,
                    selection=sel,
                    out_dtype=torch.bfloat16,
                    capture=False,
                )
            except FACE.Refusal as e:  # Kernel rejected this input, so use upstream for this shape from now on.
                _MEMO[key] = ("byname", "refused:%s" % (getattr(e, "kind", None) or str(e))[:48].replace(" ", "_"))
                print(
                    f"[FPF] LNCORE: Kernel {getattr(sel, 'row', '?')} does not support C={C} rows={rows} ({e}). "
                    "Falling back to fast_layernorm for this shape.",
                    file=sys.stderr,
                    flush=True,
                )
                _STATS["byname"] += 1
                _STATS["byname_refused"] += 1
                return orig(self, input)
            _STATS["core"] += 1
            arm = "%s%s" % (sel.row, (":" + sel.variant) if getattr(sel, "variant", None) else "")
            _ROWS[arm] = _ROWS.get(arm, 0) + 1
            return y
        why = dec[1]
        _STATS["byname"] += 1
        if why == "uncovered":
            _STATS["byname_uncovered"] += 1
            _UNCOVERED["bf16o|C%d|rows%d" % (C, rows)] = _UNCOVERED.get("bf16o|C%d|rows%d" % (C, rows), 0) + 1
        elif why.startswith("stock:"):
            _STATS["byname_stock"] += 1
        else:
            _STATS["byname_refused"] += 1
        _BYNAME[why] = _BYNAME.get(why, 0) + 1
        return orig(self, input)

    return orig, forward


def install():
    """Patch FusedLayerNorm.forward to use opt_core, or raise Unavailable with the reason."""
    if _STATE["installed"]:
        return dict(_STATE)
    w = word()
    if w not in WORDS:
        raise Unavailable(
            f"{ENV}={w!r} is not supported, expected one of {'|'.join(WORDS)} (exact mode uses fast_layernorm directly)"
        )
    if os.environ.get("LAYERNORM_TYPE", "fast_layernorm") != "fast_layernorm":
        raise Unavailable(
            f"LAYERNORM_TYPE={os.environ.get('LAYERNORM_TYPE')!r}: the model uses torch.nn.LayerNorm, but this "
            "optimization requires fast_layernorm"
        )
    import torch

    if not torch.cuda.is_available():
        raise Unavailable("no CUDA device")
    try:
        import opt_core
        from opt_core.kernels import ln as FACE
    except Exception as e:
        raise Unavailable(f"opt_core.kernels.ln not importable: {e!r}"[:160])
    for name in ("select", "layer_norm", "cell_for_rows", "Refusal", "STOCK_ROWS"):
        if not hasattr(FACE, name):
            raise Unavailable(
                f"opt_core {getattr(opt_core, '__version__', '?')} is too old: kernels.ln is missing {name}"
            )
    try:
        import protenix.model.layer_norm.layer_norm as LNM
    except Exception as e:
        raise Unavailable(f"protenix.model.layer_norm.layer_norm not importable: {e!r}"[:160])
    dev = torch.cuda.current_device()
    cc = tuple(torch.cuda.get_device_capability(dev))
    orig, fwd = _make_forward(FACE, LNM, cc)
    _ORIG["forward"] = orig
    LNM.FusedLayerNorm.forward = fwd
    try:
        stack = FACE.stack_word(dev)
    except Exception:
        stack = "?"
    _STATE.update(
        installed=True,
        word=w,
        reason=None,
        opt_core=getattr(opt_core, "__version__", "?"),
        stack=stack,
        cc="%d.%d" % cc,
    )
    if os.environ.get("MODEL_OPT_VERBOSE") == "1":
        print(
            f"[FPF] LNCORE:on word={w} (compute capability {_STATE['cc']}, environment {stack}). "
            f"FusedLayerNorm.forward uses opt_core {_STATE['opt_core']} kernels.ln for supported bfloat16 calls and "
            "fast_layernorm for all other calls.",
            file=sys.stderr,
            flush=True,
        )
    return dict(_STATE)


def uninstall():
    if _STATE["installed"] and "forward" in _ORIG:
        import protenix.model.layer_norm.layer_norm as LNM

        LNM.FusedLayerNorm.forward = _ORIG.pop("forward")
        _STATE["installed"] = False


def report():
    """Return the install state and call counters."""
    return {
        "installed": bool(_STATE["installed"]),
        "word": _STATE["word"],
        "opt_core": _STATE["opt_core"],
        "stack": _STATE["stack"],
        "cc": _STATE["cc"],
        **{k: int(v) for k, v in _STATS.items()},
        "rows": dict(_ROWS),
        "byname_reasons": dict(_BYNAME),
        "uncovered": dict(_UNCOVERED),
    }


def summary_line():
    r = report()
    rows = ",".join(f"{k}:{v}" for k, v in sorted(r["rows"].items())) or "none"
    unc = ",".join(sorted(r["uncovered"])) or "none"
    return (
        f"[FPF] LNCORE summary: word={r['word']} calls={r['calls']} core={r['core']} rows={rows} byname={r['byname']} "
        f"(form={r['byname_form']} stock={r['byname_stock']} uncovered={r['byname_uncovered']} "
        f"refused={r['byname_refused']}) classes={r['classes']} uncovered_cells={unc}"
    )
