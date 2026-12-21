"""Pair-bias attention kernels for the diffusion transformer.

Replaces `atlasfold.model.network.attention:Attention.forward` (attention.py L42-100) for inputs
[B, N, L, c], where N indexes diffusion samples. The bias is computed as in upstream's two
statements: `(~mask) * -inf`, then `+ pair_bias`. The exact kernel in opt_core replicates PyTorch's
fp32 memory-efficient SDPA, not the MATH one that upstream uses, and is not verified on this kit's
library versions, so `exact` mode falls back to the wrapped forward.
"""

import os
from typing import Dict, Optional, Tuple

from opt_core.counters import Ledger

from . import Installed, graph_context, kernel_error, rebind

LEVER = "dit_apb"
NAME = "LOCAL.atlasfold.dit_apb"
# Kernel or mode name to use instead of the default. Set to 0, off or none to disable this optimization.
ENV = "AFO_DIT_APB_WORD"
CELL = "dit_h16d48"  # Kernel table key for 16 heads of size 48.
TIER_OF_MODE = {"exact": "exact", "fast": "fast", "big": "big"}
EXACT_TIER_WORDS = ("exact",)
STATEMENT_ARM = "sdpa:math"
TARGET = "atlasfold.model.network.attention"
EXPECTED = ("disabled", "rank", "high_precision", "kv_lead", "bias_form", "cpu", "no_core", "stock_row:", "refused:")
# `override` is set by diffusion_fp16 for a float32 run.
_STATE: Dict[str, Optional[str]] = {"override": None, "mode": None}


def tier_word(mode: Optional[str]) -> str:
    return TIER_OF_MODE.get(str(mode or ""), "fast")


def word(mode: Optional[str] = None) -> str:
    """Return the kernel or mode name to use, or '' if disabled."""
    mode = mode if mode is not None else _STATE["mode"]
    o = _STATE["override"]
    if o is not None:
        w = o
    else:
        w = os.environ.get(ENV)
        w = tier_word(mode) if w is None or not w.strip() else w
    w = (w or "").strip()
    return "" if w.lower() in ("0", "off", "none") else w


def expected(reason: str, words=EXPECTED) -> bool:
    """Return whether a fallback reason matches an expected prefix."""
    return any(reason == w or reason.startswith(w) for w in words)


def gate_for(ledger, words=EXPECTED):
    """Return a check that fails on kernel errors or unexpected fallback reasons."""

    def gate():
        from opt_core.gates import Gate

        f = ledger.fields()
        if f["errors"]:
            return ledger.gate(require_served=False)
        unexp = {r: n for r, n in f["fallback_by"].items() if not expected(r, words)}
        if unexp:
            return Gate(
                name=ledger.name,
                ok=False,
                reason="unexpected fallback: " + ",".join(f"{k}:{v}" for k, v in sorted(unexp.items())),
                details=f,
                words=tuple(f["words"]),
            )
        return Gate(name=ledger.name, ok=True, details=f, words=tuple(f["words"]))

    return gate


class Binding:
    """Cache kernel selections by dtype, shape and CUDA graph capture state."""

    def __init__(self, APB, ledger, w: str, tier: str):
        self.APB, self.ledger, self.word, self.tier = APB, ledger, w, tier
        self.exact = tier == "exact"
        self.decided: Dict[Tuple, Tuple] = {}
        self.plan: Dict[str, str] = {}
        self.rows: Dict[str, int] = {}
        self.refused: Dict[str, str] = {}
        self.heads: Dict[Tuple, str] = {}
        self._cc = self._stack = self._abi = None

    def _device_facts(self, dev):
        if self._cc is None:
            import torch

            self._cc = tuple(torch.cuda.get_device_capability(dev)) if dev.type == "cuda" else (0, 0)
            if self.exact:
                try:
                    self._stack = self.APB.stack_word(dev)
                except Exception:  # noqa: BLE001
                    self._stack = None
                try:
                    self._abi = self.APB.dit_exact_abi()
                except Exception:  # noqa: BLE001
                    self._abi = None
        return self._cc

    def arm(self, sel) -> str:
        return f"{sel.row}{(':' + sel.variant) if getattr(sel, 'variant', None) else ''}"

    def _publish(self):
        L = self.ledger
        L.set("plan", ",".join(f"{k}:{v}" for k, v in sorted(self.plan.items())) or "none")
        L.set("rows", ",".join(f"{k}:{v}" for k, v in sorted(self.rows.items())) or "none")
        L.set("refused", ",".join(f"{k}:{v}" for k, v in sorted(self.refused.items())) or "none")

    def decide(self, dtype: str, device, Lq: int, S: int, g: bool, H: int, D: int):
        """Return the kernel selection for this dtype, shape and capture state, or a fallback reason."""
        APB = self.APB
        key = (dtype, Lq, S, g, H, D)
        got = self.decided.get(key)
        if got is not None:
            return got
        cc = self._device_facts(device)
        tag = f"{Lq}{'g' if g else 'e'}{'' if dtype == 'bf16' else ':' + dtype}"
        try:
            w = self.word
            if dtype == "fp16" and w in ("fast", "big"):
                w = (
                    "sdpa"
                    if APB.select(cc, "bf16", CELL, Lq, word=w, samples=S, capture=g, head_dim=D, heads=H).row == "sdpa"
                    else "apb_attn"
                )
            sel = APB.select(
                cc,
                dtype,
                CELL,
                Lq,
                word=w,
                samples=S,
                capture=g,
                head_dim=D,
                heads=H,
                stack=self._stack if self.exact else None,
                abi=self._abi if self.exact else None,
            )
        except APB.Refusal as e:
            row = str(getattr(e, "row", None) or self.word).replace(" ", "_")
            self.refused[row] = str(getattr(e, "kind", e)).replace(" ", "_").replace("=", "~")[:60]
            got = ("below", "refused:" + row.split(":")[0])
            self.plan[tag] = "refused/" + row
        else:
            arm = self.arm(sel)
            if self.exact and not (
                sel.row in getattr(APB, "EXACT_ROWS", ()) and getattr(sel, "exact_vs", None) == STATEMENT_ARM
            ):
                # In `exact` mode, fall back unless the kernel is verified bit-identical to the SDPA math backend.
                got = ("below", "stock_row:" + arm)
                self.plan[tag] = "stock_row/" + arm
                if "vouch not recorded" in str(getattr(sel, "reason", "")):
                    self.refused.setdefault("exact_word", f"vouch_not_recorded_on:{self._stack}")
                elif sel.row in getattr(APB, "EXACT_ROWS", ()):
                    self.refused.setdefault("exact_word", f"{arm}_replicates:{getattr(sel, 'exact_vs', None)}")
            else:
                got = ("serve", sel, self.word)
                self.plan[tag] = arm
        self.decided[key] = got
        self._publish()
        return got

    def follow(self, key, e, tag):
        """After a kernel rejects a call, switch to its suggested fallback or the previously installed forward."""
        APB = self.APB
        row = str(getattr(e, "row", None) or self.word)
        fb = getattr(e, "fallback", None)
        kind = str(getattr(e, "kind", e)).replace(" ", "_").replace("=", "~")[:48]
        self.heads.setdefault(key, row)
        prev = self.decided.get(key)
        already_followed = prev is not None and prev[0] == "serve" and prev[2] != self.word
        if fb and not already_followed:
            try:
                cc = self._cc if self._cc is not None else (0, 0)
                dtype, Lq, S, g, H, D = key
                sel = APB.select(cc, dtype, CELL, Lq, word=fb, samples=S, capture=g, head_dim=D, heads=H)
            except APB.Refusal:
                sel = None
            if sel is not None:
                self.refused[row] = f"{kind}->{self.arm(sel)}"
                self.decided[key] = ("serve", sel, fb)
                self.plan[tag] = self.arm(sel)
                self._publish()
                return self.decided[key]
        self.refused[row] = kind
        head = self.heads.get(key, row)
        self.decided[key] = ("below", "refused:" + head.split(":")[0])
        self.plan[tag] = "refused/" + head
        self._publish()
        return None

    def served(self, sel, n: int = 1):
        a = self.arm(sel)
        if not self.rows and self.ledger.get("row") is None:
            self.ledger.set("row", a)
            self.ledger.set("cls", getattr(sel, "cls", None))
        self.rows[a] = self.rows.get(a, 0) + n
        self.ledger.set("rows", ",".join(f"{k}:{v}" for k, v in sorted(self.rows.items())))


def install(mode, tag, ctx):
    import torch

    A = __import__(TARGET, fromlist=["Attention"])
    cls = A.Attention
    below = cls.forward
    _STATE["mode"] = str(mode) if mode is not None else None
    tier = tier_word(mode)
    w0 = word(mode)
    if str(mode) == "exact" and w0 and w0 not in EXACT_TIER_WORDS:
        return Installed(LEVER, False, reason=f"not_an_exact_word:{w0}")
    try:
        from opt_core.kernels import apb as APB

        if not hasattr(APB, "pair_bias_attention") or not hasattr(APB, "select"):
            raise ImportError("opt_core.kernels.apb is missing pair_bias_attention or select")
        no_core = None
    except Exception as e:  # noqa: BLE001
        APB, no_core = None, f"{type(e).__name__}:{str(e)[:40]}".replace(" ", "_")
    ledger = Ledger(
        NAME,
        impl=(f"opt_core.kernels.apb:{w0 or 'off'}" if APB is not None else "aside(no_core)"),
        origin="kit",
        expected=EXPECTED,
    )
    ledger.set("word", w0 or "off")
    if APB is None:
        ledger.word("no_core", no_core)
    bindings: Dict[str, Binding] = {}

    def binding_of(w: str) -> Binding:
        b = bindings.get(w)
        if b is None:
            b = bindings[w] = Binding(APB, ledger, w, tier)
            b.exact = tier == "exact" or w in EXACT_TIER_WORDS
        return b

    binding = binding_of(w0) if (APB is not None and w0) else None
    caches: Dict[Tuple, dict] = {}

    def forward(self, a_q, a_k, mask, pair_bias):
        w = word()
        if not w:
            ledger.fallback("disabled")
            return below(self, a_q, a_k, mask, pair_bias)
        if APB is None:
            kernel_error(LEVER, ImportError(f"opt_core.kernels.apb ({no_core})"))
            ledger.fallback("no_core")
            return below(self, a_q, a_k, mask, pair_bias)
        if self.use_high_precision:
            ledger.fallback("high_precision")
            return below(self, a_q, a_k, mask, pair_bias)
        if a_q.dim() != 4 or a_k.dim() != 4:
            ledger.fallback("rank")
            return below(self, a_q, a_k, mask, pair_bias)
        if a_k.shape[:2] != a_q.shape[:2]:
            ledger.fallback("kv_lead")
            return below(self, a_q, a_k, mask, pair_bias)
        if not a_q.is_cuda and not getattr(APB, "SERVES_CPU", False):
            ledger.fallback("cpu")
            return below(self, a_q, a_k, mask, pair_bias)
        if not isinstance(mask, torch.Tensor) or mask.dim() != 4 or mask.shape[1] != 1:
            ledger.fallback("bias_form")
            return below(self, a_q, a_k, mask, pair_bias)
        b = binding_of(w)
        B, N, Lq, _ = a_q.shape
        Lk = a_k.shape[-2]
        H, D = self.num_heads, self.head_dim
        g = bool(graph_context(a_q))  # True during CUDA graph warm-up and capture, so both select the same kernel.
        wd = torch.get_autocast_dtype("cuda") if (a_q.is_cuda and torch.is_autocast_enabled("cuda")) else a_q.dtype
        got = b.decide(APB.dtype_word(wd), a_q.device, int(Lq), int(N), g, int(H), int(D))
        if got[0] == "below":
            ledger.fallback(got[1])
            return below(self, a_q, a_k, mask, pair_bias)
        q = self.linear_q(a_q)
        k = self.linear_k(a_k)
        v = self.linear_v(a_k)
        if APB.dtype_word(q.dtype) != APB.dtype_word(wd):
            got = b.decide(APB.dtype_word(q.dtype), q.device, int(Lq), int(N), g, int(H), int(D))
            if got[0] == "below":
                ledger.fallback(got[1])
                return below(self, a_q, a_k, mask, pair_bias)
        q = q.view(B, N, Lq, H, D).permute(0, 1, 3, 2, 4)  # [B, N, H, L, D] views, no copy.
        k = k.view(B, N, Lk, H, D).permute(0, 1, 3, 2, 4)
        v = v.view(B, N, Lk, H, D).permute(0, 1, 3, 2, 4)
        attn_bias = ((~mask).to(q.dtype) * (-self.inf)).unsqueeze(-3)  # Build the bias with upstream's two statements.
        if pair_bias is not None:
            attn_bias = attn_bias + pair_bias.to(q.dtype)
        if (
            not isinstance(attn_bias, torch.Tensor)
            or attn_bias.dim() != 5
            or attn_bias.shape[0] != B
            or attn_bias.shape[1] != 1
            or attn_bias.shape[2] not in (1, H)
            or attn_bias.shape[3] not in (1, Lq)
            or attn_bias.shape[4] != Lk
        ):
            ledger.fallback("bias_form")
            return below(self, a_q, a_k, mask, pair_bias)
        bias5 = attn_bias.expand(B, 1, H, Lq, Lk)  # One bias per batch element, shared by its N samples.
        if bias5.stride(-2) == 0 or (H > 1 and bias5.stride(-3) == 0):
            ledger.fallback("bias_form")
            return below(self, a_q, a_k, mask, pair_bias)
        key = (APB.dtype_word(q.dtype), int(Lq), int(N), g, int(H), int(D))
        tagk = f"{Lq}{'g' if g else 'e'}{'' if key[0] == 'bf16' else ':' + key[0]}"
        while True:
            _, sel, sw = got
            cache = caches.setdefault((sw, key), {})
            try:
                outs = []
                for bi in range(B):
                    o, _s = APB.pair_bias_attention(
                        q[bi],
                        k[bi],
                        v[bi],
                        bias5[bi],
                        None,
                        None,
                        word=sw,
                        selection=sel,
                        layout="shnd",
                        cell=CELL,
                        capture=g,
                        cache=cache,
                    )
                    outs.append(o)
                out = outs[0].unsqueeze(0) if B == 1 else torch.stack(outs)
                break
            except APB.Refusal as e:
                if str(e.kind).startswith("import:"):
                    kernel_error(LEVER, e)
                got = b.follow(key, e, tagk)
                if got is None:
                    ledger.fallback(b.decided[key][1])
                    return below(self, a_q, a_k, mask, pair_bias)
            except Exception as e:  # noqa: BLE001
                from opt_core.oom import is_oom

                if is_oom(e):
                    raise
                ledger.error(kernel_error(LEVER, e))
                b.decided[key] = ("below", "kernel_error")  # Don't try this shape again.
                return below(self, a_q, a_k, mask, pair_bias)
        b.served(sel)
        ledger.serve(f"L{Lq}xN{N}xB{B}{'g' if g else 'e'}")
        return out.permute(0, 1, 3, 2, 4).reshape(B, N, Lq, H * D)

    forward.__qualname__ = "Attention.forward[atlasfold_opt:dit_apb]"
    rebind(cls, "forward", forward, below)
    return Installed(
        LEVER,
        True,
        lines=[lambda: ledger.line(tag)],
        gates=[gate_for(ledger)],
        facts={
            "impl": getattr(ledger, "impl", None),
            "word": w0 or "off",
            "tier": tier,
            "ledger": ledger,
            "binding": binding,
            "bindings": bindings,
        },
    )
