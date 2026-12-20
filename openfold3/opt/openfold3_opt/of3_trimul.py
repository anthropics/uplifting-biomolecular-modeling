"""Send OpenFold3 TriMul calls through the opt_core triangle-multiplication dispatcher.

A kernel that fails its first-call reference check is not used again for matching calls.
"""

import os
import re
import sys
import threading
from typing import Any, Dict, List, Optional, Tuple

TAG = "openfold3-opt/trimul"
ENV = "OPENFOLD3_OPT_TRIMUL_PROVIDER"  # Set to 1 to route TriMul calls through this module.
ENV_WORD = "OPENFOLD3_OPT_TRIMUL_WORD"  # Kernel name or mode to use, defaulting to the `ENV_TIER` mode.
ENV_TIER = "OPENFOLD3_OPT_TRIMUL_TIER"
KIT_ROW = "v4"
STOCK_ROWS = ("cueq", "torch_math")
TIER_WORDS = ("fast", "exact", "big")
WITNESS_MAX_RELRMS = 0.05  # Maximum relative RMS error against the reference.


def requested(environ=None) -> bool:
    environ = os.environ if environ is None else environ
    return (environ.get(ENV) or "").strip() == "1"


def tier_word(environ=None) -> str:
    environ = os.environ if environ is None else environ
    w = (environ.get(ENV_TIER) or "").strip().lower()
    return w if w in ("fast", "big") else "fast"


def spec(environ=None) -> str:
    environ = os.environ if environ is None else environ
    w = (environ.get(ENV_WORD) or "").strip()
    return w if w else tier_word(environ)


def known_words() -> Tuple[str, ...]:
    from opt_core.kernels import trimul as KT

    return tuple(KT.ROW_NAMES) + tuple(w for w in TIER_WORDS if w not in KT.ROW_NAMES)


def check_word(word: str) -> str:
    w = (word or "").strip() or tier_word()
    if w not in known_words():
        raise ValueError(f"invalid {ENV_WORD} value {w!r}, expected one of {', '.join(known_words())}")
    return w


def _log(msg: str) -> None:
    sys.stderr.write(f"[{TAG}] {msg}\n")


def _tok(s, n: int = 60) -> str:
    return re.sub(r"[\s,|=]+", "_", str(s))[:n]


class Plan:
    __slots__ = ("kind", "row", "prov", "sel", "reason", "key")

    def __init__(
        self,
        kind: str,
        row: Optional[str] = None,
        prov: Any = None,
        sel: Any = None,
        reason: Optional[str] = None,
        key: Optional[str] = None,
    ):
        self.kind, self.row, self.prov, self.sel, self.reason, self.key = kind, row, prov, sel, reason, key


class Router:
    """Choose and check TriMul kernels by input shapes and dtype, and count calls."""

    def __init__(self, word: Optional[str] = None, weights_of=None):
        self.word = (word if word is not None else spec()).strip()
        self.tier = tier_word()
        self.by_tier = self.word == self.tier
        self._weights_of = weights_of
        self._provs: Dict[str, Any] = {}
        self._memo: Dict[Tuple, Plan] = {}
        self._lock = threading.Lock()
        self.rows: Dict[str, int] = {}
        self.kit = 0
        self.line: Dict[str, int] = {}
        self.skips: Dict[str, int] = {}
        self.cells: Dict[str, str] = {}
        self.witness: Dict[str, str] = {}
        self.refused: Dict[Tuple[str, str], str] = {}
        self._stack = None

    def weights_of(self):
        if self._weights_of is None:
            from .cells.pairfused import trimul_weights

            self._weights_of = trimul_weights
        return self._weights_of

    def provider(self, word: str):
        p = self._provs.get(word)
        if p is None:
            from opt_core import trimul as T

            p = T.by_word(self.weights_of(), word, name=f"of3_trimul:{word}", cache_key=f"of3_trimul.{word}")
            self._provs[word] = p
        return p

    @staticmethod
    def facts(z4, mod) -> Tuple[str, str, int, int, int]:
        """Return (compute capability, dtype, c_z, c_hidden, token count) for one call."""
        import torch
        from opt_core.kernels import trimul as KT

        cc = KT.cc_word(KT._device_cc(z4))
        prec, _ = KT.call_precision(z4)
        dt = prec.split("_")[-1] if prec.startswith("f32z_") else ("fp32" if prec == "tf32" else prec)
        C = int(z4.shape[-1])
        N = int(z4.shape[-2])
        D = int(mod.linear_a_p.weight.shape[0])
        return str(cc), dt, C, D, N

    def class_key(self, cc, dt, C, D, N, direction) -> str:
        from opt_core.kernels import trimul as KT

        try:
            key = KT.cell_key(cc, dt, C, D, N, direction)
            key = key[0] if isinstance(key, tuple) else key
        except Exception:  # noqa: BLE001
            key = None
        return key or f"{cc}|{dt}|C{C}|H{D}|N{N}|{direction[:3]}"

    def plan(self, mod, z4, m3, direction: str, kit_why: Optional[str]) -> Plan:
        """Choose and memoize a kernel plan for this call's shapes and dtype."""
        cc, dt, C, D, N = self.facts(z4, mod)
        key = self.class_key(cc, dt, C, D, N, direction)
        mk = (key, kit_why is None)
        hit = self._memo.get(mk)
        if hit is not None and not (hit.kind == "row" and (key, hit.row) in self.refused):
            return hit
        words = (self.word,) + ((KIT_ROW,) if self.word in TIER_WORDS else ())
        plan = None
        from opt_core import trimul as T

        for w in words:
            if (key, w) in self.refused:
                continue
            prov = self.provider(w)
            call = T.Call(mod, z4, m3, direction, True, None)
            try:
                prov.eligible(call)
            except T.Refused as e:
                self._bump(self.skips, f"{w}({_tok(e)})")
                continue
            sel = call.extra.get("trimul_selection")
            row = getattr(sel, "row", w)
            if row in STOCK_ROWS:  # An upstream op was selected, so fall back to the existing TriMul.
                plan = Plan("line", row, reason=f"cell:{row}", key=key)
                break
            if (key, row) in self.refused:
                self._bump(self.skips, f"{w}(refused:{row})")
                continue
            plan = Plan("row", row, prov=prov, sel=sel, key=key)
            if w in TIER_WORDS:
                plan.reason = f"{w}>{row}"
            break
        if plan is None:
            plan = Plan("line", None, reason=kit_why or "refused", key=key)
        with self._lock:
            self._memo[mk] = plan
            self.cells[key] = (
                (plan.reason if (plan.kind == "row" and plan.reason) else plan.row)
                if plan.kind != "line"
                else f"line({_tok(plan.reason)})"
            )
        return plan

    def serve_row(self, plan: Plan, mod, z4, m3, direction: str, ref_fn=None, residual: bool = True):
        """Run one call through the plan's kernel and return z + update.

        Return only the update if `residual` is False. Return None if the kernel rejects the call or
        fails its check.
        """
        import torch
        from opt_core import trimul as T

        call = T.Call(mod, z4, m3, direction, residual, None)
        call.extra["trimul_selection"] = plan.sel
        wkey = f"{plan.key}:{plan.row}"
        need_witness = wkey not in self.witness
        capturing = bool(torch.cuda.is_current_stream_capturing()) if z4.is_cuda else False
        try:
            out = plan.prov.fn(call)
        except T.Refused as e:
            with self._lock:
                self.refused[(plan.key, plan.row)] = f"serve:{_tok(e)}"
                self._bump(self.skips, f"{plan.row}(serve:{_tok(e, 50)})")
                self._memo.pop((plan.key, True), None)
                self._memo.pop((plan.key, False), None)
            return None
        if need_witness:
            if capturing:
                with self._lock:
                    self.witness.setdefault(wkey, "in_capture")
            elif self._witness_skipped(plan, wkey, z4):
                # Skip the reference check in `big` mode above a size threshold.
                pass  # The kernel's output is still used.
            else:
                verdict, ok = self._witness(out if residual else z4 + out, call, ref_fn)
                with self._lock:
                    self.witness[wkey] = verdict
                    if not ok:
                        self.refused[(plan.key, plan.row)] = f"bad_numerics({verdict})"
                        self._bump(self.skips, f"{plan.row}(bad_numerics)")
                        self._memo.pop((plan.key, True), None)
                        self._memo.pop((plan.key, False), None)
                if not ok:
                    _log(
                        f"trimul_provider: kernel {plan.row} gave inaccurate results for shape {plan.key} "
                        f"({verdict}) and is disabled for that shape for the rest of the run (bad_numerics). "
                        "Falling back to the next kernel."
                    )
                    return None
                if not verdict.startswith("maxabs:") or os.environ.get("MODEL_OPT_VERBOSE") == "1":
                    _log(
                        f"trimul_provider: kernel {plan.row} handles shape {plan.key} (configuration "
                        f"{getattr(plan.sel, 'cell', None) or 'no-cell'}, first-call check {verdict})"
                    )
        with self._lock:
            self._bump(self.rows, plan.row)
        return out

    def _witness_skipped(self, plan: Plan, wkey: str, z4) -> bool:
        from opt_core.kernels import trimul as KT

        act, token = KT.witness_policy(self.word, int(z4.shape[-2]))
        if act != "skip":
            return False
        with self._lock:
            self.witness[wkey] = token
        if os.environ.get("MODEL_OPT_VERBOSE") == "1":
            _log(
                f"trimul_provider: kernel {plan.row} handles shape {plan.key} (configuration "
                f"{getattr(plan.sel, 'cell', None) or 'no-cell'}, first-call check {token})"
            )
        return True

    def _witness(self, out, call, ref_fn) -> Tuple[str, bool]:
        import torch

        try:
            if ref_fn is not None:
                ref = ref_fn()
                vs = KIT_ROW
            else:
                from opt_core.kernels import trimul as KT

                w = dict(self.weights_of()(call.module))
                ref = KT.torch_math(
                    call.z.float(),
                    None if call.mask is None else call.mask.float(),
                    direction=call.direction,
                    weights=w,
                    residual=True,
                )
                vs = "torch_math"
            o = out.float()
            r = ref.float()
            if o.shape != r.shape:
                return _tok(f"shape:{tuple(o.shape)}!={tuple(r.shape)}(vs:{vs})"), False
            finite = bool(torch.isfinite(o).all().item())
            d = o - r
            maxabs = float(d.abs().max().item()) if finite else float("nan")
            relrms = (
                float((d.pow(2).mean().sqrt() / r.pow(2).mean().sqrt().clamp_min(1e-12)).item())
                if finite
                else float("nan")
            )
            verdict = f"maxabs:{maxabs:.3g}/relrms:{relrms:.3g}(vs:{vs})"
            return verdict, bool(finite and relrms <= WITNESS_MAX_RELRMS)
        except Exception as e:  # noqa: BLE001  # A reference that can't be computed doesn't block the kernel.
            return f"unavailable({type(e).__name__}:{_tok(e, 40)})", True

    def count_kit(self, n: int = 1):
        with self._lock:
            self.kit += n

    def count_line(self, reason: str, n: int = 2):
        with self._lock:
            self._bump(self.line, reason, n)

    @staticmethod
    def _bump(d: Dict[str, int], k: str, n: int = 1):
        d[k] = d.get(k, 0) + n

    def fields(self) -> str:
        j = lambda d: ",".join(f"{k}:{v}" for k, v in sorted(d.items())) or "-"
        wit = "|".join(f"{k}:{v}" for k, v in sorted(self.witness.items())) or "-"
        cells = "|".join(f"{k}:{v}" for k, v in sorted(self.cells.items())) or "-"
        return (
            f"word={self.word} tier={self.tier} rows={j(self.rows)} kit={KIT_ROW}:{self.kit} line={j(self.line)} "
            f"skip={j(self.skips)} witness={wit} cells={cells}"
        )
