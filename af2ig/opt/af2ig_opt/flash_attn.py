"""Flash-attention core for AlphaFold's `Attention` module, dispatched through opt_core.

Results are not bit-identical to upstream.
"""

from __future__ import annotations

from typing import Optional

from . import TAG

FACE = "attention"
IMPL = "opt_core.pallas.serve.attention"
_STATE = {"ledger": None, "gate": None, "serve": None, "all_calls": False, "op": None}


def EXPECTED_FALLBACKS(F1) -> tuple:
    return (F1.BELOW_SIZE_RULE, F1.NO_PAIR_BIAS, F1.HEAD_DIM_LT_16)


def _serve():
    if _STATE["serve"] is None:
        try:
            from opt_core.kernels import pallas_attn_serve as F1
        except ImportError as e:
            raise RuntimeError(
                f"-flash_attn: cannot import opt_core.kernels.pallas_attn_serve ({e}). Run run.sh install again"
            ) from None
        _STATE["serve"] = F1
    return _STATE["serve"]


def configure() -> dict:
    F1 = _serve()
    all_calls = False
    _STATE.update(
        gate=None,
        all_calls=all_calls,
        ledger=F1.ledger(min_tokens=0, expected=EXPECTED_FALLBACKS(F1), origin=F1.kernel_origin()),
    )
    return {"min_tokens": 0, "all_calls": all_calls, "gate_source": "provider"}


def setup() -> dict:
    from . import _fused

    _fused.exit_if_layers_were_replaced()
    conf = configure()
    F1 = _serve()
    try:
        probe = dict(F1.require())
    except F1.Refusal as r:
        word = f"cannot_run:{r.kind}(pallas_attn)"
        try:
            line = _ledger().line(TAG, state="skipped", reason=word, lever="L8", flag="-flash_attn", dtype="f32")
        except ValueError:  # Without Pallas there is no kernel origin to report.
            line = f"[{TAG}] LEVER name=L8 state=skipped reason={word}"
        _fused.refuse("L8", "-flash_attn", word, r, line)
    from . import _fused, modes

    P, PS = _fused.provider()
    word = modes.tier_word()

    def op(q, k, v, pair, key_mask, scale, *, kind, n_seq=None):
        return PS.attention(q, k, v, pair, key_mask, scale, word=word, kind=kind, n_seq=n_seq, layout="BSHD")

    _STATE["op"] = op
    probe.update(conf)
    probe.update(word=word, binding=IMPL)
    return probe


def _ledger():
    if _STATE["ledger"] is None:
        raise RuntimeError(
            "af2ig_opt.flash_attn: setup() was not called before the model was traced (predict_pdb.py calls it "
            "when -flash_attn is given)"
        )
    return _STATE["ledger"]


def census() -> dict:
    from . import _fused, modes

    out = dict(_ledger().fields())
    out.pop("facts", None)
    out["gate_source"] = "provider"
    out["all_calls"] = bool(_STATE["all_calls"])
    out.update(precision=modes.F32_PRODUCTS, word=modes.tier_word(), providers=_fused.served_arms(FACE))
    return out


def _precision_word() -> str:
    from . import modes

    return modes.F32_PRODUCTS


def providers_word() -> str:
    from . import _fused

    return _fused.arms_word(_fused.served_arms(FACE))


def line() -> str:
    return _ledger().line(
        TAG,
        lever="L8",
        flag="-flash_attn",
        dtype="f32",
        scope="all" if _STATE["all_calls"] else "pair_bias",
        precision=_precision_word(),
        providers=providers_word(),
    )


def emit() -> str:
    return _serve().emit_line(
        _ledger(),
        TAG,
        lever="L8",
        flag="-flash_attn",
        dtype="f32",
        scope="all" if _STATE["all_calls"] else "pair_bias",
        precision=_precision_word(),
        providers=providers_word(),
    )


def reason_for(
    key_dim: int, value_dim: int, has_pair_bias: bool, bias_shape: tuple, n_keys: int, backend: Optional[str] = None
) -> Optional[str]:
    """Return why a call falls back to upstream, or None if the kernel handles it."""
    F1 = _serve()
    return F1.ineligible(
        key_dim,
        value_dim,
        has_pair_bias=has_pair_bias,
        mask_bias_shape=bias_shape,
        all_calls=bool(_STATE["all_calls"]),
        backend=backend,
    )


def kind_for(n_heads: int, head_dim: int) -> str:
    """Infer the attention `kind` from the number of heads and the head dim."""
    if int(n_heads) == 8:
        return "extramsa" if int(head_dim) < 16 else "msarow"
    if int(n_heads) == 4 and int(head_dim) == 16:
        return "tmpl"
    return "tri"


def core(q, k, v, bias, nonbatched_bias, key_dim: int, value_dim: int):
    """Compute the attention core of one `Attention` call, or return None to use upstream ops."""
    import jax.numpy as jnp

    F1 = _serve()
    ledger = _ledger()
    why = reason_for(
        key_dim, value_dim, nonbatched_bias is not None, tuple(int(x) for x in bias.shape), int(k.shape[1])
    )
    if why is not None:
        ledger.fallback(why)
        return None
    key_mask = bias[:, 0, 0, :] > -1e8  # The module's mask bias is 1e9 * (mask - 1).
    b, sq, h, d = (int(x) for x in q.shape)
    pair = None if nonbatched_bias is None else nonbatched_bias.astype(q.dtype)
    op = _STATE["op"]
    if op is None:
        raise RuntimeError(
            "af2ig_opt.flash_attn: setup() was not called before the model was traced (predict_pdb.py calls it "
            "when -flash_attn is given)"
        )
    kind = kind_for(h, d)
    # q is already scaled by d**-0.5.
    out = op(q, k, v, pair, key_mask, 1.0, kind=kind, n_seq=(b if kind in ("msarow", "extramsa") else None))
    ledger.serve(F1.shape_key(jnp.swapaxes(q, 1, 2)))
    return out.astype(q.dtype)  # [b, sq, h, d]
