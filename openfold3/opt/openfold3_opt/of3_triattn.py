"""Send OpenFold3's triangle attention calls to the opt_core triattn dispatcher.

Exact class: unless the cell table selects the `triattn_exact` kernel, word `exact` is answered with
the stock cuEquivariance library call itself — where the cell table says so the same library kernel
is issued one head at a time (`exact_headsplit`: identical bits, less transient memory), elsewhere
the library call as stock makes it, by name; a kernel row offered on word exact serves a call shape
only after its first eager call proved `torch.equal` against the library on the call's own operands
(`proven=`; `bits_differ:S<n>` refuses it for the process, `unproven_in_capture` inside a
CUDA-graph capture).
"""

import os
import sys
import threading
from typing import Any, Callable, Dict, Optional, Sequence, Tuple

PREFIX = "[openfold3-opt/triattn]"
CONFIGURABLE = ("PREFIX",)

TIER_PAIR = "fast"  # Default mode for pair_core().
FORM_KEYPAD, FORM_BIAS = "keypad", "bias_only"  # Call forms: key-padding mask, or bias only.
TERMINAL_PAIR = "flash_triattn"  # Last-resort kernel for pair_core().


def configure(**kw) -> None:
    for k, v in kw.items():
        if k not in CONFIGURABLE:
            raise TypeError(f"of3_triattn.configure: unknown setting {k!r} (configurable: {', '.join(CONFIGURABLE)})")
        globals()[k] = v


def _log(msg: str) -> None:
    sys.stderr.write(f"{PREFIX} {msg}\n")


def stock_cueq() -> Optional[Callable]:
    """Return cuEquivariance's triangle_attention, or None if not installed."""
    try:
        from cuequivariance_torch.primitives.triangle import triangle_attention as fn
    except Exception:
        return None
    return fn


def _cc_word(cc) -> str:
    return f"{int(cc[0])}.{int(cc[1])}"


class Router:
    """Bind one model call site to the triattn dispatcher.

    Args:
        `word`: Mode (`fast`, `exact` or `big`), kernel name or setting passed to the dispatcher, whose table picks the kernel for each call's shape, dtype and form.
        `stock`: Callable with cuEquivariance's signature, needed by the upstream and exact kernels.
        `terminal`: (name, fn(q, k, v, bias, mask, scale)) used when neither the selected kernel nor its named fallback can run.
        `prove_exact`: Check each call signature bitwise before an exact kernel replaces upstream's op, as in `exact` mode.
    """

    def __init__(
        self,
        tag: str,
        word: str,
        *,
        stock: Optional[Callable] = None,
        terminal: Optional[Tuple[str, Callable]] = None,
        prove_exact: bool = False,
    ):
        self.tag, self.word, self.stock, self.terminal, self.prove_exact = tag, word, stock, terminal, prove_exact
        self.served: Dict[str, int] = {}
        self.refused: Dict[str, int] = {}
        self.fallback_calls = 0
        self.cells: Dict[str, str] = {}
        self.proven: Dict[tuple, bool] = {}
        self.errors: list = []
        self._memo: Dict[tuple, Any] = {}
        self._lock = threading.Lock()
        self._stack_key = None

    def _facts(self, q, k, mask=None):
        import torch

        dt = q.dtype
        if torch.is_autocast_enabled():
            dt = torch.get_autocast_dtype("cuda")
        dtype = {torch.bfloat16: "bf16", torch.float16: "fp16", torch.float32: "fp32"}.get(dt, str(dt))
        cc = torch.cuda.get_device_capability(q.device) if q.is_cuda else (0, 0)
        heads = int(q.shape[-3]) if q.dim() >= 3 else 1
        grad = bool(torch.is_grad_enabled() and (q.requires_grad or k.requires_grad))
        return (
            tuple(cc),
            dtype,
            int(q.shape[-1]),
            heads,
            int(k.shape[-2]),
            grad,
            FORM_KEYPAD if mask is not None else FORM_BIAS,
        )

    def _stack(self, cc):
        if tuple(cc) != (9, 0):
            return None
        if self._stack_key is None:
            from opt_core.kernels.triattn import cuda_sm90a as C

            self._stack_key = C.stack_key()
        return self._stack_key

    def _select(self, facts):
        """Select a kernel or fallback for a call signature, caching the result."""
        hit = self._memo.get(facts)
        if hit is not None:
            return hit
        from opt_core.kernels import triattn as T

        cc, dtype, D, H, S, grad, form = facts
        try:
            sel = T.select(
                cc, dtype, D, H, S, T.FWDBWD if grad else T.FWD, word=self.word, stack=self._stack(cc), form=form
            )
            hit = ("row", sel)
            if sel.cell and sel.cell not in self.cells:
                self.cells[sel.cell] = sel.row
        except T.Refusal as r:
            hit = ("fallback", r.kind, r.fallback)
            _log(
                f"{self.tag}: word={self.word} not supported for {_cc_word(cc)}|{dtype}|D{D}|H{H}|S{S} ({r.kind}). "
                f"Falling back to {r.fallback or 'terminal'}."
            )
        self._memo[facts] = hit
        return hit

    def _bump(self, d: Dict[str, int], key: str) -> None:
        d[key] = d.get(key, 0) + 1

    def _serve_named(self, row: Optional[str], q, k, v, bias, mask, scale):
        from opt_core.kernels import triattn as T

        if row in ("cueq", "ds4sci") and self.stock is not None:
            self._bump(self.served, row)
            return self.stock(q, k, v, bias, mask=mask, scale=scale)
        if row in ("k2b", "k2", "flash", "sdpa"):
            try:
                out = T.triangle_attention(q, k, v, bias, mask, scale, word=row, stock=self.stock)
                self._bump(self.served, row)
                return out
            except T.Refusal as r2:
                self._bump(self.refused, r2.kind)
        if self.terminal is not None:
            name, fn = self.terminal
            self._bump(self.served, name)
            return fn(q, k, v, bias, mask, scale)
        if self.stock is not None:
            self._bump(self.served, "cueq")
            return self.stock(q, k, v, bias, mask=mask, scale=scale)
        raise RuntimeError(f"{PREFIX} {self.tag}: no kernel supports this call and no fallback is available")

    def _prove(self, sel, facts, q, k, v, bias, mask, scale, out):
        """Check an exact kernel bitwise against upstream's op, once per call signature.

        Returns None during CUDA graph capture if the signature is not yet checked.
        """
        import torch

        cls = (facts, tuple(q.shape[:-3]), mask is not None)
        ok = self.proven.get(cls)
        if ok is not None:
            return ok
        if torch.cuda.is_current_stream_capturing():
            self._bump(self.refused, "unproven_in_capture")
            return None
        ref = self.stock(q, k, v, bias, mask=mask, scale=scale)
        ok = bool(out.shape == ref.shape and out.dtype == ref.dtype and torch.equal(out, ref))
        self.proven[cls] = ok
        if not ok:
            _log(
                f"{self.tag}: output of kernel {sel.row} differs from {sel.exact_vs or 'the original operation'} for "
                f"S{facts[4]}. Falling back to the original operation for this shape."
            )
        return ok

    def __call__(self, q, k, v, bias, mask=None, scale=None):
        from opt_core.kernels import triattn as T

        if q.dim() == 4:  # Add a batch dimension when q is [N, H, S, D].
            q, k, v = q.unsqueeze(0), k.unsqueeze(0), v.unsqueeze(0)
            if bias.dim() == 4:
                bias = bias.unsqueeze(0)
            if mask is not None and mask.dim() == 4:
                mask = mask.unsqueeze(0)
        facts = self._facts(q, k, mask)
        hit = self._select(facts)
        if hit[0] == "fallback":
            _, kind, fb = hit
            self._bump(self.refused, kind)
            self.fallback_calls += 1
            return self._serve_named(fb, q, k, v, bias, mask, scale)
        sel = hit[1]
        if sel.cls == "stock":
            return self._serve_named(sel.row, q, k, v, bias, mask, scale)
        if self.prove_exact and sel.cls == "exact" and self.stock is not None:
            cls = (facts, tuple(q.shape[:-3]), mask is not None)
            if self.proven.get(cls) is False:
                self.fallback_calls += 1
                return self._serve_named(sel.exact_vs or "cueq", q, k, v, bias, mask, scale)
        try:
            out = T.triangle_attention(
                q, k, v, bias, mask, scale, word=self.word, stock=self.stock, selection=sel, form=facts[6]
            )
        except T.Refusal as r:
            if r.kind not in self.refused:
                _log(f"the {sel.row} attention kernel cannot run this call ({r.kind}), so a slower one is used")
            self._bump(self.refused, r.kind)
            self.fallback_calls += 1
            return self._serve_named(r.fallback, q, k, v, bias, mask, scale)
        if self.prove_exact and sel.cls == "exact" and self.stock is not None:
            ok = self._prove(sel, facts, q, k, v, bias, mask, scale, out)
            if ok is not True:
                self.fallback_calls += 1
                return self._serve_named(sel.exact_vs or "cueq", q, k, v, bias, mask, scale)
        self._bump(self.served, sel.row)
        return out

    def fields(self) -> str:
        rows = ",".join(f"{r}:{n}" for r, n in sorted(self.served.items())) or "none"
        cells = "|".join(f"{c}:{r}" for c, r in sorted(self.cells.items())) or "none"
        refused = " ".join(f"fallback:{k}={n}" for k, n in sorted(self.refused.items()))
        out = (
            f"word={self.word} rows={rows} fallback={self.fallback_calls}"
            + (f" {refused}" if refused else "")
            + f" cells={cells}"
        )
        if self.prove_exact:
            proven = ",".join(sorted({f"S{c[0][4]}" for c, ok in self.proven.items() if ok})) or "none"
            differ = ",".join(sorted({f"S{c[0][4]}" for c, ok in self.proven.items() if ok is False})) or "none"
            out += f" proven={proven} bits_differ={differ}"
        return out


PAIR: Dict[str, Any] = {"router": None, "spec": None}


def parse_pair_spec(spec: str) -> str:
    """Return the setting in `provider:<setting>`, or the default mode for plain `provider`."""
    spec = (spec or "").strip()
    if spec == "provider":
        return TIER_PAIR
    if spec.startswith("provider:") and spec[len("provider:") :].strip():
        return spec[len("provider:") :].strip()
    raise ValueError(f"of3_triattn: invalid pair core spec {spec!r}, expected 'provider' or 'provider:<word>'")


def pair_core(spec: str, tag: str = "triatt_provider") -> Router:
    """Return the process-wide Router that computes attention for `opt_core.attn.pair_fused`."""
    if PAIR["router"] is not None and PAIR["spec"] == spec:
        return PAIR["router"]
    word = parse_pair_spec(spec)

    def _terminal(q, k, v, bias, mask, scale):
        from opt_core.attn import pair_fused as PF

        return PF.core_attention(q, k, v, bias, mask, core=TERMINAL_PAIR, scale=scale)

    # Fall back to pair_fused's flash attention kernel rather than cuEquivariance.
    PAIR["router"] = Router(tag, word, stock=None, terminal=(TERMINAL_PAIR, _terminal))
    PAIR["spec"] = spec
    return PAIR["router"]


EXACT: Dict[str, Any] = {"installed": False, "state": "off", "reason": "", "router": None, "module": None, "orig": None}


def install_exact(module_name: str, word: str = "exact", tag: str = "triatt_exact") -> Dict[str, Any]:
    """Wrap `<module_name>.triangle_attention` in a Router that falls back to the original.

    Patches nothing if cuEquivariance or CUDA is missing. Idempotent.
    """
    if EXACT["installed"]:
        return EXACT
    import importlib

    M = importlib.import_module(module_name)
    orig = getattr(M, "triangle_attention", None)
    if orig is None or not callable(orig):
        EXACT.update(installed=True, state="refused", reason="no_cueq:triangle_attention", module=module_name)
        _log(
            f"{tag}: {module_name} has no cuEquivariance `triangle_attention` (library not installed). Falling back "
            "to the original OpenFold3 code."
        )
        return EXACT
    try:
        import torch

        has_cuda = torch.cuda.is_available()
    except Exception:
        has_cuda = False
    if not has_cuda:
        EXACT.update(installed=True, state="refused", reason="no_cuda_device", module=module_name)
        _log(f"{tag}: no CUDA device. Falling back to the original code.")
        return EXACT
    router = Router(
        tag,
        word,
        stock=orig,
        terminal=("cueq", lambda q, k, v, bias, mask, scale: orig(q, k, v, bias, mask=mask, scale=scale)),
        prove_exact=True,
    )

    def triangle_attention(q, k, v, bias, mask=None, scale=None):
        if "failed" in EXACT and EXACT["failed"] & {"all shapes", q.shape}:
            return orig(q, k, v, bias, mask=mask, scale=scale)
        try:
            return router(q, k, v, bias, mask, scale)
        except Exception as e:  # noqa: BLE001
            from opt_core.oom import is_oom

            cause, where = repr(e), q.shape if is_oom(e) else "all shapes"
        # OpenFold3's chunk tuner would pick smaller chunks after this error, changing results.
        out = orig(q, k, v, bias, mask=mask, scale=scale)  # Raises if upstream also fails.
        EXACT.setdefault("failed", set()).add(where)
        _log(f"WARNING: the attention kernel failed ({cause}). Using the original attention kernel instead.")
        return out

    triangle_attention._of3opt_triattn = True
    triangle_attention.__wrapped__ = orig
    M.triangle_attention = triangle_attention
    EXACT.update(installed=True, state="on", reason="", router=router, module=module_name, orig=orig)
    return EXACT
