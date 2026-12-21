"""Run the Chai-1 trunk's Transition layers with opt_core transition kernels.

The first call for each shape is checked against a PyTorch reference. In `exact` mode, kernels take
the reference's LayerNorm output so that results can match bitwise.

The reference is the export re-expressed.
"""

import os
import sys

__all__ = [
    "TransitionBinding", "new_ledger", "TIER", "tier_for", "family_of", "NAME", "STRATEGY",
    "PROVIDER", "EXPECTED_FALLBACKS",
]
__version__ = "2"
NAME = "transition"
STRATEGY = "LOCAL.chai1.transition"
TAG = "[chai1-opt]"
PROVIDER = "opt_core.kernels.transition"
EXPECTED_FALLBACKS = ("stock", "no_cell", "refused", "class_differs")
TIER = {"exact": "exact", "fast": "fast", "big": "big"}
REL_RMS_MAX = 5e-2  # Maximum relative RMS error for the first-call check in fast and big modes.


def tier_for(mode: str) -> str:
    return TIER[str(mode)]


def family_of(x, c: int) -> str:
    """Return the kernel family: 'rows' (MSA, c=64), 'pair' or 'single'."""
    if int(c) == 64:
        return "rows"
    return "pair" if x.dim() >= 4 else "single"


def new_ledger(expected=EXPECTED_FALLBACKS):
    """Create counters for kernel calls and fallbacks."""
    from opt_core.counters import Ledger

    class TransitionLedger(Ledger):
        def gate(self, name=None, *, require_served=False):
            return Ledger.gate(self, name, require_served=require_served)

    return TransitionLedger(STRATEGY, impl=PROVIDER, origin="core", expected=tuple(expected))


class TransitionBinding:
    """Callable Transition implementation for one mode."""

    chai1_opt_lever = NAME

    def __init__(self, TR, ledger, mode: str, selftest: bool = True):
        from opt_core.kernels import transition as T

        self.T, self.TR, self.ledger, self.mode = T, TR, ledger, str(mode)
        self.tier = tier_for(self.mode)
        self.exact = self.tier == "exact"
        self.selftest = bool(selftest)
        try:
            import torch

            mj, mn = torch.cuda.get_device_capability()
            self.cc = f"{mj}.{mn}"
        except Exception:  # No usable CUDA device.
            self.cc = "none"
        try:
            self.stack = T.stack_word() if self.cc != "none" else "none"
        except Exception:
            self.stack = "none"
        self.packs = {}
        self.decisions = {}
        self.classes = {}
        self.refused = {}
        self.stock = {}
        self.served_rows = {}
        self.facts = {
            "provider": PROVIDER,
            "core": getattr(__import__("opt_core"), "__version__", "?"),
            "mode": self.mode,
            "tier": self.tier,
        }

    def describe(self) -> dict:
        cl = {f"c{k[0]}h{k[1]}r{k[2]}:{k[3]}": v for k, v in self.classes.items()}
        return dict(
            self.facts,
            cc=self.cc,
            stack=self.stack,
            rows=dict(self.served_rows) or "none",
            classes=cl or "none",
            refused=dict(self.refused) or "none",
            stock=dict(self.stock) or "none",
        )

    def _weights(self, mod):
        ent = self.packs.get(id(mod))
        if ent is not None and ent[0] is mod:
            return ent[1]
        W = self.T.pack(
            w_ab=mod.linear_no_bias_ab.weight,
            w_o=mod.linear_out.weight,
            ln_w=mod.layer_norm.weight,
            ln_b=mod.layer_norm.bias,
            eps=float(mod.layer_norm.eps),
            device=mod.linear_out.weight.device,
        )
        self.packs[id(mod)] = (mod, W)
        return W

    def _decide(self, c, h, fam, n_tokens, rows, device):
        """Select a kernel for one shape, caching the result."""
        key = (c, h, fam, n_tokens, rows)
        d = self.decisions.get(key)
        if d is not None:
            return d
        T = self.T
        name = f"c{c}h{h}:{fam}@{n_tokens}"
        try:
            sel = T.select(
                self.tier,
                c=c,
                hidden=h,
                n_tokens=n_tokens,
                dtype="bf16",
                direction="fwd",
                timing="eager",
                family=fam,
                device=device,
                rows_count=rows,
                ln_given=self.exact,
            )
        except T.Refusal as e:
            kind = str(e.kind)
            d = ("no_cell", kind) if kind.startswith("no_cell") else ("refused", kind)
            self.refused[name] = kind
            sys.stderr.write(
                f"{TAG} TRANSITION class c={c} h={h} {fam} N={n_tokens}: shape not supported in mode {self.tier!r} "
                f"({kind}; fallback {e.fallback}). Falling back to the original Chai-1 code for this shape.\n"
            )
            sys.stderr.flush()
        else:
            if sel.row in T.STOCK_ROWS:
                d = ("stock", sel.row)
                self.stock[name] = sel.row
                if os.environ.get("MODEL_OPT_VERBOSE") == "1":
                    sys.stderr.write(
                        f"{TAG} TRANSITION class c={c} h={h} {fam} N={n_tokens}: mode {self.tier!r} resolves to the "
                        f"library op {sel.row}, using the original Chai-1 code. cell={sel.cell_key}\n"
                    )
                sys.stderr.flush()
            else:
                d = ("row", sel.row + ((":" + sel.variant) if sel.variant else ""))
        self.decisions[key] = d
        return d

    def __call__(self, mod, x):
        import torch

        if x.dtype != torch.bfloat16 or not x.is_cuda:
            self.ledger.fallback("refused")
            return NotImplemented
        c = int(mod.c)
        h = int(mod.linear_out.weight.shape[1])
        fam = family_of(x, c)
        n_tokens = self._n_tokens(x, fam)
        n = self.TR.n_chunks_for(x, mod.linear_no_bias_ab.weight)
        W = None
        outs = []
        for ch in torch.chunk(x, n, -2):
            rows = ch.numel() // c
            kind, what = self._decide(c, h, fam, n_tokens, rows, ch.device)
            if kind != "row":
                outs.append(self._statement_chunk(mod, ch, c))
                self.ledger.fallback(kind)
                continue
            xln = self.TR.ln_bf16(ch, c, mod.layer_norm.weight, mod.layer_norm.bias) if self.exact else None
            state = self.classes.get((c, h, rows, what))
            if state == "differs":
                outs.append(self._statement_chunk_from_ln(mod, xln))
                self.ledger.fallback("class_differs")
                continue
            if W is None:
                W = self._weights(mod)
            try:
                y, sel = self.T.transition(ch, W, word=self.tier, x_ln=xln, n_tokens=n_tokens, family=fam)
            except self.T.Refusal as e:  # Kernel rejected at call time, so use PyTorch for this shape.
                self.decisions[(c, h, fam, n_tokens, rows)] = ("refused", str(e.kind))
                self.refused[f"c{c}h{h}:{fam}@{n_tokens}"] = str(e.kind)
                sys.stderr.write(
                    f"{TAG} TRANSITION class c={c} h={h} {fam} N={n_tokens}: the kernel for mode "
                    f"{self.tier!r} cannot run this call ({e.kind}; fallback {e.fallback}). Falling back to "
                    "the original Chai-1 code for this shape.\n"
                )
                sys.stderr.flush()
                outs.append(
                    self._statement_chunk_from_ln(mod, xln) if xln is not None else self._statement_chunk(mod, ch, c)
                )
                self.ledger.fallback("refused")
                continue
            except Exception as e:  # noqa: BLE001
                # Kernel failed to build or launch, for example under an older Triton.
                from opt_core.lost import raise_if_from_a_signal
                from opt_core.oom import is_oom

                raise_if_from_a_signal(e)
                if is_oom(e):
                    raise  # noqa: E701
                if "failed" not in self.ledger.unexpected():
                    sys.stderr.write(
                        f"{TAG} WARNING: a transition kernel failed to run, falling back to PyTorch "
                        f"({type(e).__name__}: {str(e)[:200]})\n"
                    )
                self.decisions[(c, h, fam, n_tokens, rows)] = ("failed", None)
                outs.append(self._statement_chunk(mod, ch, c))
                self.ledger.fallback("failed")
                continue
            row = sel.row + ((":" + sel.variant) if sel.variant else "")
            ckey = (c, h, rows, row)
            verdict = self.classes.get(ckey) or self._first_call_check(mod, ch, c, xln, y, ckey, sel)
            if verdict == "differs":
                outs.append(
                    self._statement_chunk_from_ln(mod, xln) if xln is not None else self._statement_chunk(mod, ch, c)
                )
                self.ledger.fallback("class_differs")
                continue
            if verdict == "wild":
                outs.append(self._statement_chunk(mod, ch, c))
                self.ledger.fallback("wild")
                continue
            self.served_rows[row] = self.served_rows.get(row, 0) + 1
            self.ledger.serve(f"c{c}h{h}", impl=f"transition:{row}")
            outs.append(y)
        return outs[0] if len(outs) == 1 else torch.concatenate(outs, -2)

    @staticmethod
    def _n_tokens(x, fam):
        if fam == "pair" and x.dim() >= 3:
            return int(x.shape[-2])
        if fam == "rows" and x.dim() >= 2:
            return int(x.shape[-2])
        if fam == "single" and x.dim() >= 2:
            return int(x.shape[-2])
        return None

    def _statement_chunk(self, mod, ch, c):
        xn = self.TR.ln_bf16(ch, c, mod.layer_norm.weight, mod.layer_norm.bias)
        return self._statement_chunk_from_ln(mod, xn)

    def _statement_chunk_from_ln(self, mod, xn):
        import torch
        import torch.nn.functional as F

        ab = F.linear(xn, self.TR.bfw(mod.linear_no_bias_ab.weight))
        a, b = torch.chunk(ab, 2, -1)
        prod = F.silu(a).mul_(b)
        del a, b, ab
        return F.linear(prod, self.TR.bfw(mod.linear_out.weight))

    def _first_call_check(self, mod, ch, c, xln, y, ckey, sel):
        """Check a kernel's first output for a shape against the reference."""
        import torch

        ref = self._statement_chunk_from_ln(mod, xln) if xln is not None else self._statement_chunk(mod, ch, c)
        roww = ckey[3]
        fin = bool(torch.isfinite(y).all())
        if not fin and not torch.isfinite(ref).all():
            from chai1_opt.report import warn

            warn("the model computed NaN, so this prediction may be wrong. Check any restraints, or try mode off")
            # The NaN came from before this kernel, so check the kernel on a later call.
            return "differs" if self.exact else "unchecked"  # Until then, exact mode uses the reference.
        if self.exact and self.selftest:
            ok = bool(torch.equal(y, ref))
            self.classes[ckey] = "pass" if ok else "differs"
            if not ok or os.environ.get("MODEL_OPT_VERBOSE") == "1":
                sys.stderr.write(
                    f"{TAG} {'' if ok else 'WARNING: '}TRANSITION class c={ckey[0]} h={ckey[1]} rows={ckey[2]} "
                    f"tier={self.tier!r} uses {roww} cell={sel.cell_key}: compared with the original code: "
                    f"{'BITWISE' if ok else 'DIFFERS (falling back to the original code for this shape)'}\n"
                )
            sys.stderr.flush()
            del ref
            return "pass" if ok else "differs"
        d = y.float() - ref.float()
        rr = float(d.pow(2).mean().sqrt() / ref.float().pow(2).mean().sqrt().clamp_min(1e-30))
        verdict = "checked" if (fin and rr < REL_RMS_MAX) else "wild"
        self.classes[ckey] = verdict if verdict == "wild" else f"checked:relrms={rr:.1e}"
        if verdict != "checked" or os.environ.get("MODEL_OPT_VERBOSE") == "1":
            sys.stderr.write(
                f"{TAG} TRANSITION class c={ckey[0]} h={ckey[1]} rows={ckey[2]} tier={self.tier!r} uses {roww} "
                f"cell={sel.cell_key}: rel-RMS vs the original code {rr:.2e} finite={fin}, result: {verdict}\n"
            )
        sys.stderr.flush()
        del ref, d
        return verdict
