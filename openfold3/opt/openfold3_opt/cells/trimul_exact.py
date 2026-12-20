"""Run OpenFold3's triangle multiplicative updates on kernels matching upstream bitwise.

Enabled by OPENFOLD3_OPT_TRIMUL_EXACT=1.

For calls with `use_cueq_triangle_kernels` set, the kernel is chosen as follows. Per call class
(GPU, precision, c_z, c_hidden, token bucket, direction) the provider names the exact-class row the
table marks bitwise AND at or above the line's own op; the line's own cuEquivariance call (`cueq`)
everywhere else -- served, by name, as the line runs it. With this kit's pinned libraries, all of
these calls use cuEquivariance.

Other calls, such as the template pair stack's, run upstream's code unless
OPENFOLD3_OPT_TRIMUL_EXACT_FORM=1 is also set. That enables a kernel that repeats the upstream
module's inference code on the whole tensor.

A kernel handles a call configuration only after its first eager call matches upstream on the same
inputs (`torch.equal`). For cuEquivariance calls, one check covers the whole token bucket. Other
calls are checked once per token count. A mismatch is logged, and that configuration falls back to
upstream for the rest of the process. During CUDA graph capture, an unchecked configuration falls
back for that call.

Below `per_sample_token_cutoff`, the confidence head runs its pairformer on S diffusion samples (5
by default) as one batch. cuEquivariance's batched call is not bit-identical to S single-sample
calls, so a match at batch size 1 never covers it. The batch size is passed to opt_core's select(),
which falls back to cuEquivariance for unverified sizes (`exact_batch_unvouched`). Each batch size
gets its own first-call check. The exit log lists batched configurations (`cells=…|B5:<row>`) and
counts the batched calls that upstream handles (`line=batched_cell:<row>:<n>`).
"""

import atexit
import os
import sys
import threading

ENV = "OPENFOLD3_OPT_TRIMUL_EXACT"
PREFIX = "[openfold3-opt/trimul_exact]"
VALUES = ("1",)
WORD = "exact"
LINE_ROWS = ("cueq", "torch_math")  # Kernel names that mean running upstream's own implementation.
STATE = {
    "installed": False,
    "state": "off",
    "reason": None,
    "served": {},
    "line": {},
    "proven": [],
    "bits_differ": {},
    "cells": {},
    "calls": 0,
    "form": "off",
}
_UNITS = set()  # Keys from `trimul_form.proof_unit` whose kernels matched upstream exactly.
_LOCK = threading.Lock()
BATCH_TAG = "|B"  # Key suffix for calls with batch size > 1.


def batch_extent(shape) -> int:
    """Return the product of the leading dims of a `[..., N, N, c]` pair tensor."""
    b = 1
    for d in tuple(shape)[:-3]:
        b *= int(d)
    return max(1, b)


def batch_key(key: str, b: int) -> str:
    return f"{key}{BATCH_TAG}{int(b)}" if int(b) > 1 else str(key)


def plan_class(KT, F, *, cc, prec, C, D, N, B, direction, statement, stack, use_form):
    """Choose a kernel or upstream's implementation for this shape and precision.

    Returns `(hit, cell_entry)`, where `hit[0]` is `"row"` for a kernel and `"line"` otherwise.
    """
    if statement == F.MODULE_TAG and not use_form:
        return ("line", "form_off"), None
    dt = prec.split("_")[-1] if prec.startswith("f32z_") else ("fp32" if prec == "tf32" else prec)
    pword = F.provider_word(statement)
    try:
        sel = KT.select(
            cc,
            dt,
            C,
            D,
            N,
            direction,
            word="exact",
            form=(F.FORM if statement == F.MODULE_TAG else None),
            residency=("fp32" if prec.startswith("f32z_") else None),
            stack=stack,
            tf32=(prec == "tf32"),
            has_cueq=True,
            batch=int(B),
        )
        row, cell = sel.row, (sel.cell or "no-cell")
    except KT.Refusal as e:
        why = "".join(ch if (ch.isalnum() or ch in "._:<>=-|") else "_" for ch in f"{e.kind}")[:72]
        return ("line", f"declined:{why}"), None
    ccell = batch_key(cell, B)
    line_reason = f"cell:{row}" if int(B) <= 1 else f"batched_cell:{row}"
    if statement == F.MODULE_TAG:
        hit = ("row", row, cell, pword) if row == F.ROW else ("line", line_reason)
        return hit, (ccell, 1)
    hit = ("line", line_reason) if row in LINE_ROWS else ("row", row, cell, row)
    return hit, (ccell, row)


def requested(environ=None) -> bool:
    v = ((os.environ if environ is None else environ).get(ENV) or "").strip()
    if not v:
        return False
    if v not in VALUES:
        raise ValueError(f"{ENV}={v!r} is not one of {'|'.join(VALUES)}")
    return True


def serving() -> bool:
    return bool(STATE.get("installed")) and STATE.get("state") == "on"


def _bump(d, k, n=1):
    with _LOCK:
        d[k] = d.get(k, 0) + n


def fields() -> str:
    j = lambda d: ",".join(f"{k}:{v}" for k, v in sorted(d.items())) or "none"
    return (
        f"word={WORD} form={STATE.get('form', 'off')} rows={j(STATE['served'])} line={j(STATE['line'])} "
        f"proven={','.join(STATE['proven']) or 'none'} bits_differ="
        f"{','.join(f'{k}({v})' for k, v in sorted(STATE['bits_differ'].items())) or 'none'} "
        f"cells={'|'.join(f'{k}:{v}' for k, v in sorted(STATE['cells'].items())) or 'none'}"
    )


def census_line() -> str:
    body = fields() if STATE.get("state") == "on" else f"reason={STATE.get('reason') or 'not_installed'}"
    return f"{PREFIX} LEVER name=trimul_exact state={STATE.get('state', 'off')} {body}"


def _log(msg):
    sys.stderr.write(f"{PREFIX} {msg}\n")


def install(environ=None) -> dict:
    """Patch `PairBlock.tri_mul_out_in` to use verified exact kernels, falling back to upstream."""
    if STATE.get("installed") or not requested(environ):
        return STATE
    env = os.environ if environ is None else environ
    import torch

    if not torch.cuda.is_available():
        STATE.update(installed=True, state="refused", reason="no_cuda_device")
        atexit.register(lambda: sys.stderr.write(census_line() + "\n"))
        return STATE
    from opt_core.kernels import trimul as KT
    from opt_core import trimul as T
    from openfold3.core.model.latent.base_blocks import PairBlock
    from openfold3.core.model.layers.triangular_multiplicative_update import (
        TriangleMultiplicationOutgoing,
        TriangleMultiplicationIncoming,
    )
    from .pairfused import trimul_weights
    from . import trimul_form as F

    TMU = (TriangleMultiplicationOutgoing, TriangleMultiplicationIncoming)
    _inner = PairBlock.tri_mul_out_in  # Upstream implementation, used as reference and fallback.
    use_cueq_line = (env.get("OF3T_TRIMUL") or "").strip() == "cueq"
    use_form = F.arm(KT, env)
    STATE["form"] = F.STATE.get("state", "off")
    stack = {"word": None}
    providers = {}
    memo = {}

    def _provider(word):
        p = providers.get(word)
        if p is None:
            p = providers[word] = T.by_word(trimul_weights, word, name=f"openfold3:trimul_exact:{word}")
        return p

    def _class(zz, mod, direction, statement):
        cc = KT._device_cc(zz)
        prec, _ = KT.call_precision(zz if zz.dim() == 4 else zz.reshape(-1, *zz.shape[-3:]))
        C = int(zz.shape[-1])
        D = int(mod.linear_a_p.weight.shape[0])
        N = int(zz.shape[-2])
        B = batch_extent(zz.shape)
        key = KT.cell_key(
            cc,
            prec.split("_")[-1] if prec.startswith("f32z_") else ("fp32" if prec == "tf32" else prec),
            C,
            D,
            N,
            direction,
            residency=("fp32" if prec.startswith("f32z_") else None),
            tf32=(prec == "tf32"),
        )
        key = key[0] if isinstance(key, tuple) else str(key)
        return batch_key(F.class_key(key, statement), B), cc, prec, C, D, N, B

    def _select(key, cc, prec, C, D, N, direction, statement, B=1):
        hit = memo.get(key)
        if hit is not None:
            return hit
        if stack["word"] is None and not (statement == F.MODULE_TAG and not use_form):
            stack["word"] = KT.stack_word()
        hit, cell_entry = plan_class(
            KT,
            F,
            cc=cc,
            prec=prec,
            C=C,
            D=D,
            N=N,
            B=B,
            direction=direction,
            statement=statement,
            stack=stack["word"],
            use_form=use_form,
        )
        if cell_entry is not None:
            (F.STATE if statement == F.MODULE_TAG else STATE)["cells"][cell_entry[0]] = cell_entry[1]
        memo[key] = hit
        return hit

    def _line(self, z, pair_mask, inplace_safe, uck, utk, why, n=2, form=False):
        _bump(STATE["line"], why, n)
        if form:
            F.bump("line", why, n)
        return _inner(self, z, pair_mask, inplace_safe, use_cueq_triangle_kernels=uck, use_triton_triangle_kernels=utk)

    def tri_mul_out_in(
        self, z, pair_mask, inplace_safe, use_cueq_triangle_kernels=False, use_triton_triangle_kernels=False
    ):
        mods = ((self.tri_mul_out, "outgoing"), (self.tri_mul_in, "incoming"))
        uck = True if use_cueq_line else use_cueq_triangle_kernels
        utk = use_triton_triangle_kernels
        statement = F.statement_word(bool(uck))
        fm = statement == F.MODULE_TAG and use_form
        if self.training:
            return _line(self, z, pair_mask, inplace_safe, uck, utk, "training", form=fm)
        if not all(type(m) in TMU for m, _ in mods):
            return _line(self, z, pair_mask, inplace_safe, uck, utk, "module", form=fm)
        if z.dim() < 3 or not z.is_cuda:
            return _line(self, z, pair_mask, inplace_safe, uck, utk, "rank_or_device", form=fm)
        # Upstream's Triton path computes differently from the kernel, so fall back to upstream.
        if statement == F.MODULE_TAG and utk:
            return _line(self, z, pair_mask, inplace_safe, uck, utk, "triton_flag", form=fm)
        # Upstream's out-of-place path uses a different operation order.
        if statement == F.MODULE_TAG and not inplace_safe:
            return _line(self, z, pair_mask, inplace_safe, uck, utk, "not_inplace", form=fm)
        hits = []
        for mod, direction in mods:
            key, cc, prec, C, D, N, B = _class(z, mod, direction, statement)
            hits.append((mod, direction, key, _select(key, cc, prec, C, D, N, direction, statement, B), N))
        STATE["calls"] += 2
        if any(h[3][0] == "line" for h in hits):  # If either direction falls back, use upstream's code for both.
            for h in hits:
                _bump(STATE["line"], h[3][1] if h[3][0] == "line" else "partner_on_line")
                if fm:
                    F.bump("line", h[3][1] if h[3][0] == "line" else "partner_on_line")
            return _inner(
                self, z, pair_mask, inplace_safe, use_cueq_triangle_kernels=uck, use_triton_triangle_kernels=utk
            )
        keys = tuple(h[2] for h in hits)
        if any(k in STATE["bits_differ"] for k in keys):
            return _line(self, z, pair_mask, inplace_safe, uck, utk, "bits_differ", form=fm)
        lead = z.shape[:-3]
        z4 = z.reshape(-1, *z.shape[-3:])
        m3 = None
        if pair_mask is not None:
            try:
                m3 = torch.broadcast_to(pair_mask, z.shape[:-1]).reshape(-1, *z.shape[-3:-1])
            except RuntimeError:
                return _line(self, z, pair_mask, inplace_safe, uck, utk, "mask_shape", form=fm)
        calls = []
        for mod, direction, key, hit, N in hits:
            prov = _provider(hit[3])
            call = T.Call(mod, z4, m3, direction, False, lambda: None)
            try:
                prov.eligible(call)
            except T.Refused as e:
                if fm:
                    F.bump("refused", str(e).replace(" ", "_")[:60], 2)
                return _line(self, z, pair_mask, inplace_safe, uck, utk, f"declined:{str(e)[:52]}".replace(" ", "_"))
            calls.append((prov, call, hit[1], key, F.proof_unit(key, statement, N)))
        units = tuple(c[4] for c in calls)
        proven = all(u in _UNITS for u in units)
        # Unverified kernels can't be checked during CUDA graph capture, so fall back.
        if not proven and torch.cuda.is_current_stream_capturing():
            return _line(self, z, pair_mask, inplace_safe, uck, utk, "unproven_in_capture", form=fm)
        try:  # Add the outgoing update, then the incoming one, in upstream's order without modifying z.
            zz = z4
            for prov, call, row, key, unit in calls:
                call.z = zz
                zz = zz + prov.fn(call)
        except T.Refused as e:
            if fm:
                F.bump("refused", str(e).replace(" ", "_")[:60], 2)
            return _line(self, z, pair_mask, inplace_safe, uck, utk, f"declined:{str(e)[:52]}".replace(" ", "_"))
        except Exception as e:  # If an unverified kernel raises, stop using it for these shapes.
            if proven:
                raise  # Failures after verification are real errors.
            word = f"error:{type(e).__name__}"
            for k in keys:
                STATE["bits_differ"].setdefault(k, word)
            if fm:
                F.bump("refused", word, 2)
            _log(
                f"kernel {'+'.join(r for _, _, r, _, _ in calls)} raised {type(e).__name__} on its first call for "
                f"{keys[0]} ({str(e).splitlines()[0][:80] if str(e) else ''}). Falling back to the original "
                "implementation for these shapes."
            )
            return _line(self, z, pair_mask, inplace_safe, uck, utk, "row_error", form=fm)
        got = zz.reshape(*lead, *zz.shape[-3:])
        if proven:
            for _, _, row, _, _ in calls:
                _bump(STATE["served"], row)
            if fm:
                F.bump("served", "calls", 2)
            return got
        # Run upstream after the kernels, since it may update z in place.
        ref = _inner(self, z, pair_mask, inplace_safe, use_cueq_triangle_kernels=uck, use_triton_triangle_kernels=utk)
        rows = "+".join(r for _, _, r, _, _ in calls)
        if got.dtype == ref.dtype and got.shape == ref.shape and torch.equal(got, ref):
            with _LOCK:
                _UNITS.update(units)
                for k in keys:
                    if k not in STATE["proven"]:
                        STATE["proven"].append(k)
            if fm:
                for _, _, _, key, unit in calls:
                    F.note_proven(key, unit)
        else:
            d = (got.float() - ref.float()).abs().max().item() if got.shape == ref.shape else float("nan")
            for k in keys:
                STATE["bits_differ"][k] = f"maxabs={d:.3g}"
            if fm:
                F.bump("refused", "bits_differ", 2)
            _log(
                f"kernel {rows} output differs from the original implementation on {keys[0]} ({statement} code path, "
                f"{hits[0][4]} tokens, max abs {d:.3g}). Falling back to the original implementation for these shapes."
            )
        _bump(STATE["line"], "first_call_proof", 2)
        if fm:
            F.bump("line", "first_call_proof", 2)
        return ref

    PairBlock.tri_mul_out_in = tri_mul_out_in
    STATE.update(installed=True, state="on", reason=None)
    if os.environ.get("MODEL_OPT_VERBOSE") == "1":
        _log(
            f"installed: PairBlock.tri_mul_out_in uses opt_core.kernels.trimul (word={WORD} for cuEquivariance calls, "
            f"{F.WORD} for other calls, form={STATE['form']}). For each kind of call, the kernel is verified against "
            f"the model's {'cuEquivariance' if use_cueq_line else 'own'} implementation before use."
        )
    atexit.register(
        lambda: (any(k.startswith("declined:") for k in STATE["line"]) or os.environ.get("MODEL_OPT_VERBOSE") == "1")
        and sys.stderr.write(census_line() + "\n")
    )
    return STATE
