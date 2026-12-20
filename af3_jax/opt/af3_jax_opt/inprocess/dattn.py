"""Run AlphaFold 3's dense attention with pair bias through opt_core's attention kernels.

This covers the diffusion transformer and the pairformer's single attention. Calls that opt_core
rejects fall back to upstream's core.

Outside the attention core, the adaptive layer norm, the q/k/v/gate projections (names and shapes,
hence the parameters read), the gating and the adaptive-zero output are upstream's code.
"""

import os
import re

ENV_SWITCH = "AF3_JAX_DATTN"
REBINDS = ("alphafold3.model.network.diffusion_transformer:self_attention",)
DEFAULT_WORD = "fast"
BIG_WORD = "big"
TIER_WORDS = ("fast", "exact", "big")  # Must match opt_core.kernels.pallas.TIER_WORDS.
KINDS = {"diffusion": "af3_dit", "pairformer_single": "af3_single"}
FACE = "attention"
LINE_TAG = "DATTN"
PREFIX = "[af3-jax-opt]"
LINE_RX = re.compile(
    r"\[af3-jax-opt\] DATTN word=(?P<word>\S+) served=(?P<served>\w+) rows=(?P<rows>\S+) aside=(?P<aside>\S+) uncovered=(?P<uncovered>\S+)"
)
_STATE = {
    "installed": False,
    "traced": 0,
    "sites": {},
    "rows": {},
    "aside": {},
    "uncovered": {},
    "word": None,
    "stock": None,
}


def wanted(environ=os.environ) -> bool:
    return (environ.get(ENV_SWITCH, "") or "").strip() not in ("", "0")


def word(environ=os.environ) -> str:
    """Return the kernel setting from AF3_JAX_DATTN, where `1` means `fast`."""
    v = (environ.get(ENV_SWITCH, "") or "").strip()
    return DEFAULT_WORD if v in ("", "1") else v


def _fmt(d: dict) -> str:
    return ",".join(f"{k}:{v}" for k, v in sorted(d.items())) or "none"


def _parse(text: str) -> dict:
    out = {}
    for tok in (text or "").split(","):
        if ":" in tok and tok != "none":
            k, n = tok.rsplit(":", 1)
            try:
                out[k] = out.get(k, 0) + int(n)
            except ValueError:
                out[k] = out.get(k, 0)
    return out


def census_line(rep: dict = None) -> str:
    r = report() if rep is None else rep
    return (
        f"{PREFIX} {LINE_TAG} word={r.get('word') or 'none'} served={int(r.get('traced') or 0)} "
        f"rows={_fmt(r.get('rows') or {})} aside={_fmt(r.get('aside') or {})} "
        f"uncovered={_fmt(r.get('uncovered') or {})}"
    )


def scan(lines) -> dict:
    """Parse the last DATTN summary line in `lines`, or return None."""
    last = None
    for ln in lines or ():
        m = LINE_RX.search(ln)
        if m:
            last = m
    if last is None:
        return None
    served = last.group("served")
    return {
        "word": last.group("word"),
        "served": int(served) if served.isdigit() else 0,
        "rows": _parse(last.group("rows")),
        "aside": _parse(last.group("aside")),
        "uncovered": _parse(last.group("uncovered")),
        "line": last.group(0),
    }


def census_impls(rows) -> list:
    out = set()
    for arm in rows or ():
        base = str(arm).split(":", 1)[0]
        row, _, setting = base.partition("@")
        if row == "tokamax":
            out.add(setting or "None")
    return sorted(out)


def _word(text: str) -> str:
    return "".join(ch if (ch.isalnum() or ch in "._-@") else "_" for ch in str(text))[:60].strip("_") or "unknown"


def _aside(reason: str) -> None:
    key = _word(reason)
    _STATE["aside"][key] = _STATE["aside"].get(key, 0) + 1


def refusal_word(exc) -> str:
    row, kind = getattr(exc, "row", None), getattr(exc, "kind", None)
    if kind:
        return f"{row or 'none'}:{kind}"
    return type(exc).__name__


def attention_core(q, k, v, pair_logits, mask, key_dim, *, site: str):
    """Run the attention core through opt_core, or return None to fall back.

    q and k are [B..., N, H, D], v is [B..., N, H, Dv], pair_logits is [H, N, N] or None, mask
    is [B..., N].
    """
    import math
    from opt_core.kernels import pallas as P
    from opt_core.kernels.pallas import Refusal
    from opt_core.kernels.pallas import serve as PS

    lead = tuple(int(s) for s in q.shape[:-3])
    N, H, D = (int(s) for s in q.shape[-3:])
    Dv = int(v.shape[-1])
    B = int(math.prod(lead)) if lead else 1
    bias = pair_logits
    if bias is not None and bias.ndim != 3:
        if bias.ndim > 3 and all(int(s) == 1 for s in bias.shape[:-3]):
            bias = bias.reshape(bias.shape[-3:])
        else:  # Per-batch pair bias is not supported.
            _aside(f"bias_rank:{bias.ndim}")
            return None
    q4, k4, v4 = q.reshape((B, N, H, D)), k.reshape((B, N, H, D)), v.reshape((B, N, H, Dv)).astype(q.dtype)
    key_mask = mask.reshape((B, N)) > 0.5
    w = _STATE["word"] or word()
    kind = KINDS[site]
    selection = None
    if w in TIER_WORDS:
        try:
            fam = P.family("attn", kind=kind, heads=H, head_dim=D, n_seq=(B if kind in PS.kinds_with_depth() else None))
            selection = PS.resolve(
                "attn",
                fam,
                "bfloat16" if q4.dtype == "float16" else q4.dtype,
                N,
                word=w,
                direction="fwd",
                key_masked=True,
            )
        except Refusal as e:
            _aside(refusal_word(e))
            return None
        if getattr(selection, "cell_key", None) is None:
            _STATE["uncovered"][fam] = _STATE["uncovered"].get(fam, 0) + 1
    before = {k_: n for k_, n in PS.COUNTS.items() if k_.startswith(f"served:{FACE}:")}
    try:
        out = PS.attention(
            q4,
            k4,
            v4,
            bias,
            key_mask,
            float(key_dim) ** -0.5,
            word=w,
            kind=kind,
            direction="fwd",
            layout="BSHD",
            selection=selection,
        )
    except Refusal as e:
        _aside(refusal_word(e))
        return None
    except NotImplementedError as e:
        _aside("trace:" + type(e).__name__)
        return None
    served = [
        k_.split(":", 2)[2] for k_, n in PS.COUNTS.items() if k_.startswith(f"served:{FACE}:") and n > before.get(k_, 0)
    ]
    arm = served[0] if served else w
    _STATE["traced"] += 1
    _STATE["rows"][arm] = _STATE["rows"].get(arm, 0) + 1
    _STATE["sites"][site] = _STATE["sites"].get(site, 0) + 1
    return out.reshape(lead + (N, H, Dv)).astype(q.dtype)


def stock_core(q, k, v, pair_logits, mask, key_dim, dtype):
    """Compute upstream's attention core, as in diffusion_transformer.py self_attention."""
    import jax
    import jax.numpy as jnp

    bias = (1e9 * (mask - 1.0))[..., None, None, :]
    q = q.astype(jnp.float32)
    k = k.astype(jnp.float32)
    bias = bias.astype(jnp.float32)
    logits = jnp.einsum("...qhc,...khc->...hqk", q * key_dim ** (-0.5), k) + bias
    if pair_logits is not None:
        logits += pair_logits
    weights = jax.nn.softmax(logits, axis=-1)
    weights = jnp.asarray(weights, dtype=dtype)
    return jnp.einsum("...hqk,...khc->...qhc", weights, v)


def _make_self_attention(DT):
    """Build the replacement `self_attention` function.

    It is upstream's `self_attention` with its einsum/softmax core run by opt_core; every other line
    is upstream's.
    """
    import jax
    import jax.numpy as jnp

    hm = DT.hm

    def self_attention(x, mask, pair_logits, config, global_config, single_cond=None, name=""):
        assert len(mask.shape) == len(x.shape) - 1, f"{mask.shape}, {x.shape}"
        site = "pairformer_single" if str(name).startswith("single_attention") else "diffusion"

        x = DT.adaptive_layernorm(x, single_cond, name=name)

        num_channels = x.shape[-1]
        key_dim = config.key_dim if config.key_dim is not None else num_channels
        value_dim = config.value_dim if config.value_dim is not None else num_channels
        num_head = config.num_head
        assert key_dim % num_head == 0, f"{key_dim=} % {num_head=} != 0"
        assert value_dim % num_head == 0, f"{value_dim=} % {num_head=} != 0"
        key_dim = key_dim // num_head
        value_dim = value_dim // num_head

        qk_shape = (num_head, key_dim)
        q = hm.Linear(qk_shape, use_bias=True, name=f"{name}q_projection")(x)
        k = hm.Linear(qk_shape, use_bias=False, name=f"{name}k_projection")(x)
        v_shape = (num_head, value_dim)
        v = hm.Linear(v_shape, use_bias=False, name=f"{name}v_projection")(x)

        weighted_avg = attention_core(q, k, v, pair_logits, mask, key_dim, site=site)
        if weighted_avg is None:
            weighted_avg = stock_core(q, k, v, pair_logits, mask, key_dim, x.dtype)
        weighted_avg = jnp.asarray(weighted_avg, dtype=x.dtype)
        weighted_avg = jnp.reshape(weighted_avg, weighted_avg.shape[:-2] + (-1,))

        gate_logits = hm.Linear(num_head * value_dim, bias_init=1.0, initializer="zeros", name=f"{name}gating_query")(x)
        weighted_avg *= jax.nn.sigmoid(gate_logits)

        return DT.adaptive_zero_init(weighted_avg, num_channels, single_cond, global_config, name)

    return self_attention


def _print_census() -> None:
    import sys

    try:
        sys.stdout.write(census_line() + "\n")
        sys.stdout.flush()
    except Exception:  # noqa: BLE001  # Never raise during interpreter shutdown.
        pass


def install() -> bool:
    """Patch `diffusion_transformer.self_attention` and print a summary at exit."""
    if _STATE["installed"]:
        return True
    import atexit
    from alphafold3.model.network import diffusion_transformer as DT

    _STATE["word"] = word()
    _STATE["stock"] = DT.self_attention
    DT.self_attention = _make_self_attention(DT)
    _STATE["installed"] = True
    atexit.register(_print_census)
    return True


def uninstall() -> None:
    if _STATE["installed"]:
        from alphafold3.model.network import diffusion_transformer as DT

        DT.self_attention = _STATE["stock"]
        _STATE["installed"] = False


def report() -> dict:
    rows = dict(_STATE["rows"])
    return {
        "installed": _STATE["installed"],
        "word": _STATE["word"] or word(),
        "traced": _STATE["traced"],
        "sites": dict(_STATE["sites"]),
        "rows": rows,
        "aside": dict(_STATE["aside"]),
        "uncovered": dict(_STATE["uncovered"]),
        "implementation": ",".join(census_impls(rows)) or "none",
    }
