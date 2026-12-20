"""Patch Protenix Transition layers to use opt_core's transition kernels."""

from opt_core import lost
from opt_core.oom import is_oom
import math
import os
import sys

import torch

WORDS = ("exact", "fast", "big")
MARK = "TRCORE:"
PAIR_C = (128, 256)
_ST = {
    "word": None,
    "asked": None,
    "installed": False,
    "opt_core": None,
    "calls": 0,
    "served": 0,
    "module": 0,
    "errors": 0,
    "rows": {},
    "module_reasons": {},
    "selections": {},
}
_SEL = {}  # Cache from (c, hidden, family, n_tokens, residual, timing) to a kernel or fallback reason.
_ONCE = set()
_ORIG = {}


def _T():
    from opt_core.kernels import transition as T

    return T


def _stackgraph_planning():
    """Return True while fpf_stackgraph needs the kernels that a CUDA graph would use."""
    for name in ("fpf_stackgraph.stackgraph", "fpf_stackgraph"):
        f = getattr(sys.modules.get(name), "planning", None)
        if f is not None:
            try:
                return bool(f())
            except Exception:  # noqa: BLE001
                return False
    return False


def timing_word(word, capturing):
    """Return `graph` if the call is part of a CUDA graph capture, else `eager`.

    In `fast` and `big` modes this includes fpf_stackgraph's eager runs of the same call, so they
    select the same kernel as the capture.
    """
    planned = bool(capturing) or (word != "exact" and _stackgraph_planning())
    return "graph" if planned else "eager"


def _give_up(key, error):
    """Warn of a failed kernel, and leave later calls of this kind to the original module."""
    # Ignore errors during graph capture. A broken kernel already failed in the run before it.
    if torch.cuda.is_current_stream_capturing():
        return
    # Keep trying if memory ran out, and on several GPUs, which must all use the same kernel.
    if "out of memory" not in str(error).lower().replace("_", " ") and not torch.distributed.is_initialized():
        _SEL[key] = ("module", "error:%s" % type(error).__name__)
    word = _ST["word"]
    lost.go_on("[protenix-opt]", word, {"transition_core" + "_exact" * (word == "exact"): error})


def _say_once(key, line):
    if key not in _ONCE:
        _ONCE.add(key)
        print(line, file=sys.stderr, flush=True)


def _count(d, k, n=1):
    d[k] = d.get(k, 0) + n


def classify(x, c):
    """Return (family, n_tokens, rows) used to select a kernel for x [..., c]."""
    rows = x.numel() // c if c else 0
    square = x.dim() >= 3 and int(x.shape[-2]) == int(x.shape[-3])
    if c == 64:
        fam = "rows"
    elif c in PAIR_C:
        fam = "pair"
    else:
        fam = "single"
    if fam == "single":
        n = rows
    else:
        n = int(x.shape[-2]) if square else int(round(math.sqrt(rows)))
    return fam, max(int(n), 1), rows


def weights(module, T):
    W = getattr(module, "_ptx_trcore_W", None)
    if W is None:
        ln = module.layernorm1
        ln_w, ln_b = getattr(ln, "weight", None), getattr(ln, "bias", None)
        # In `fast` and `big` the kernels apply LayerNorm themselves, so round its parameters to
        # bfloat16 as upstream does.
        if _ST["word"] in ("fast", "big"):
            ln_w, ln_b = (x if x is None else x.detach().bfloat16().to(x.dtype) for x in (ln_w, ln_b))
        W = T.pack(
            w_o=module.linear_no_bias.weight,
            w_a=module.linear_no_bias_a.weight,
            w_b=module.linear_no_bias_b.weight,
            ln_w=ln_w,
            ln_b=ln_b,
            eps=float(getattr(ln, "eps", 1e-5)),
            device=module.linear_no_bias.weight.device,
        )
        try:
            module._ptx_trcore_W = W
        except Exception:  # noqa: BLE001
            pass
    return W


def _eligible(module, x):
    if module.training:
        return "training"
    if not x.is_cuda:
        return "cpu"
    if x.dtype != torch.bfloat16 or not torch.is_autocast_enabled():
        return "not_bf16_autocast"
    return None


def serve(module, x, residual=False):
    """Run one Transition call through opt_core, or return None to fall back.

    If `residual` is set, `x` is added to the output.
    """
    st = _ST
    if not st["installed"]:
        return None
    st["calls"] += 1
    c = int(x.shape[-1])
    why = _eligible(module, x)
    if why is not None:
        st["module"] += 1
        _count(st["module_reasons"], why)
        return None
    word = st["word"]
    T = _T()
    hidden = int(module.linear_no_bias_a.weight.shape[0])
    fam, n, rows = classify(x, c)
    if T.cell_word(c, hidden, fam) is None:
        r = "no_cell_word:c%d_h%d_%s" % (c, hidden, fam)
        st["module"] += 1
        _count(st["module_reasons"], r)
        if os.environ.get("MODEL_OPT_VERBOSE") == "1":
            _say_once(
                ("ncw", c, hidden, fam),
                "[FPF] TRCORE word=%s c=%d hidden=%d family=%s falling back to the original module (no tuned "
                "configuration for this shape)" % (word, c, hidden, fam),
            )
        return None
    capturing = bool(torch.cuda.is_current_stream_capturing())
    timing = timing_word(word, capturing)  # May be `graph` even when not capturing.
    key = (c, hidden, fam, n, bool(residual), timing)
    d = _SEL.get(key)
    if d is None:  # On a cache miss, select a kernel or fall back to the module's own forward.
        try:
            sel = T.select(word, c=c, hidden=hidden, n_tokens=n, dtype="bf16", family=fam, residual=bool(residual), rows_count=rows,
                           ln_given=(word == "exact"), timing=timing, capture=capturing, device=x.device)
            arm = (
                sel.row
                + ((":" + sel.variant) if sel.variant else "")
                + (("@" + T.cfg_word(sel.cfg)) if (sel.cfg and sel.row == "v2") else "")
            )
            if sel.row in T.STOCK_ROWS:
                d = ("module", "stock_cell" if sel.cell_key else "stock_word")
            else:
                d = ("serve", arm)
            st["selections"]["%s:c%dx%d:%s" % (fam, c, hidden, "res" if residual else "nores")] = sel.line()
            if os.environ.get("MODEL_OPT_VERBOSE") == "1":
                _say_once(
                    ("sel", c, hidden, fam, d),
                    "[FPF] TRCORE word=%s c=%d hidden=%d family=%s n_tokens=%d using %s (%s)"
                    % (
                        word,
                        c,
                        hidden,
                        fam,
                        n,
                        ("kernel " + arm) if d[0] == "serve" else "the original module",
                        sel.line(),
                    ),
                )
        except T.Refusal as r:
            d = ("module", "refused:%s" % r.kind)
            if os.environ.get("MODEL_OPT_VERBOSE") == "1":
                _say_once(
                    ("ref", c, hidden, fam, r.kind),
                    "[FPF] TRCORE word=%s c=%d hidden=%d family=%s n_tokens=%d falling back to the original module "
                    "(call not supported: %s, suggested fallback kernel: %s)"
                    % (word, c, hidden, fam, n, r.kind, r.fallback),
                )
        _SEL[key] = d
    if d[0] == "module":
        st["module"] += 1
        _count(st["module_reasons"], d[1])
        return None
    W = weights(module, T)
    x_ln = module.layernorm1(x) if word == "exact" else None
    try:
        y, sel = T.transition(x, W, word=word, residual=bool(residual), x_ln=x_ln, n_tokens=n, family=fam, timing=timing, capture=capturing)
    except T.Refusal as r:
        st["module"] += 1
        _count(st["module_reasons"], "refused:%s" % r.kind)
        failed_to_load = r.kind.startswith(("import:", "flash_sm90a:", "esm_t16:")) and "rows" not in r.kind
        if failed_to_load or "build_failed" in r.kind:
            lost.raise_if_from_a_signal(r)
            return _give_up(key, r)
        _say_once(
            ("ref2", c, hidden, fam, r.kind),
            "[FPF] TRCORE word=%s c=%d hidden=%d family=%s falling back to the original module "
            "for unsupported calls (%s)" % (word, c, hidden, fam, r.kind),
        )
        return None
    except Exception as e:  # noqa: BLE001
        if is_oom(e):
            raise
        lost.raise_if_from_a_signal(e)
        st["errors"] += 1
        st["module"] += 1
        _count(st["module_reasons"], "error:%s" % type(e).__name__)
        return _give_up(key, e)
    arm = (
        sel.row
        + ((":" + sel.variant) if sel.variant else "")
        + (("@" + T.cfg_word(sel.cfg)) if (sel.cfg and sel.row == "v2") else "")
    )
    st["served"] += 1
    _count(st["rows"], "%s@%s" % (arm, sel.cell_key or "none"))
    return y


def transition_forward(self, x):
    orig = _ORIG["forward"]
    if self.training:
        return orig(self, x)
    y = serve(self, x, residual=False)
    return y if y is not None else orig(self, x)


def module_forward(module, x):
    f = _ORIG.get("forward")
    return f(module, x) if f is not None else module(x)


def block_pair_transition(module, z):
    """Return z + pair_transition(z), as a new tensor if a kernel runs, else in place."""
    if _ST["installed"]:
        y = serve(module, z, residual=True)
        if y is not None:
            return y
    z += module_forward(module, z)
    return z


def apply(word):
    """Patch Transition.forward for mode `word` and return a status marker."""
    _ST["asked"] = word
    if word not in WORDS:
        return MARK + "refused(word=%s not one of %s)" % (word, "|".join(WORDS))
    try:
        T = _T()
        import opt_core

        core_v = getattr(opt_core, "__version__", "?")
    except Exception as e:  # noqa: BLE001
        return MARK + "unavailable(%s: %s)" % (type(e).__name__, str(e)[:120])
    if word not in getattr(T, "TIER_WORDS", ()):
        return MARK + "refused(word=%s not a tier word of opt_core %s kernels.transition)" % (word, core_v)
    import protenix.model.modules.primitives as PR

    if "forward" not in _ORIG:
        _ORIG["forward"] = PR.Transition.forward
    PR.Transition.forward = transition_forward
    _ST.update(word=word, installed=True, opt_core=core_v)
    return (
        MARK + "on(word=%s bind=tier:%s provider=opt_core.kernels.transition opt_core=%s "
        "sites=Transition.forward+block_pair_transition)" % (word, word, core_v)
    )


def report():
    st = _ST
    return {
        "word": st["word"],
        "asked": st["asked"],
        "installed": st["installed"],
        "opt_core": st["opt_core"],
        "calls": st["calls"],
        "served": st["served"],
        "module": st["module"],
        "errors": st["errors"],
        "rows": dict(st["rows"]),
        "module_reasons": dict(st["module_reasons"]),
        "selections": dict(st["selections"]),
    }
