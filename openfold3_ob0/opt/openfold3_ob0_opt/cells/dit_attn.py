"""Flash attention with pair bias for OpenFold3's diffusion transformer.

Patches `Attention.forward` so that supported `DiffusionAttentionPairBias` calls with 16-bit
operands and enough tokens use a fused kernel. Other calls run upstream's code. Calls that use
the kernel ignore `use_high_precision` and are not bitwise identical to upstream.
"""

from __future__ import annotations

import atexit
import os
import sys
from typing import Any, Dict

from opt_core.of3_sampler import dit_rows as DR

from . import apb_word

PREFIX = "[openfold3_ob0-opt/dit_attn]"
ENV = "OPENFOLD3_OB0_OPT_DIT"
ENV_MIN = "OPENFOLD3_OB0_OPT_DIT_MIN_TOKENS"
ENV_CORE = "OPENFOLD3_OB0_OPT_DIT_CORE"
MIN_DEFAULT = 256
VALUES = ("flash_bias_attn",)
CORE_VALUES = ("auto", "dtk")
DTYPE_WORD = "dtype16"
KERNEL = "dtk_kernels"
CORE_PREF = {"auto": "auto", "dtk": "dtk_loop"}
STATE: Dict[str, Any] = {
    "installed": False,
    "impl": None,
    "first": None,
    "first_gated_dtype": None,
    "errors": [],
    "hp_asked": 0,
    "hp_overridden": 0,
    "dtype_gated": 0,
    "core_pref": "auto",
    "core": None,
    "core_served": 0,
    "core_refused": {},
    "modes": {},
}
GATE = None
_CORE: Dict[str, Any] = {"mod": None, "tried": False, "why": ""}


def _bias_planes(pair, nb: int, H: int, N: int):
    """Return the pair bias as [nb, H, N, N] with unit stride on the key axis."""
    pb = pair.reshape(nb, H, N, N)
    return pb if pb.stride(-1) == 1 else pb.contiguous()


def _apb_core():
    """Return the cached pair-bias attention backend, or None if unavailable."""
    if not _CORE["tried"]:
        _CORE["tried"] = True
        _CORE["mod"], _CORE["why"] = DR.resolve_apb_core(CORE_PREF.get(STATE["core_pref"], STATE["core_pref"]))
        STATE["core"] = "apb" if _CORE["mod"] is not None else "stock(%s)" % _CORE["why"]
    return _CORE["mod"]


def _log(msg: str) -> None:
    sys.stderr.write(f"{PREFIX} {msg}\n")


def requested(environ=None) -> bool:
    environ = os.environ if environ is None else environ
    v = (environ.get(ENV) or "").strip()
    if not v:
        return False
    if v not in VALUES:
        raise ValueError(f"{ENV}={v!r} is not one of {'|'.join(VALUES)}")
    c = (environ.get(ENV_CORE) or "auto").strip().lower()
    if c not in CORE_VALUES:
        raise ValueError(f"{ENV_CORE}={c!r} is not one of {'|'.join(CORE_VALUES)}")
    return True


def projected_dtype(x, linear):
    """Return the dtype of `linear(x)` for a `primitives.linear.Linear`, without computing it.

    Follows the dtype logic of upstream's `Linear.forward`.
    """
    import torch

    if getattr(linear, "precision", None) is not None or x.dtype is torch.bfloat16:
        return x.dtype
    dev = x.device.type
    if torch.is_autocast_enabled(dev):
        return torch.get_autocast_dtype(dev)
    return x.dtype


def serves_dtype(dtype) -> bool:
    """Return whether the kernel is used for this operand dtype (bf16 or fp16)."""
    import torch

    return dtype in (torch.bfloat16, torch.float16)


def gate_pairs():
    """Return call counters, including calls skipped for dtype, as (key, value) pairs."""
    c = GATE.census()
    dg = int(STATE["dtype_gated"])
    pairs = [
        ("gate.dit_attn", f"{GATE.bounds_word()},{DTYPE_WORD}"),
        ("calls", c["calls"] + dg),
        ("served", c["served"]),
        ("gated", c["gated"] + dg),
        ("fallback", c["fallback"]),
    ]
    if c["fallback_by"]:
        pairs.append(("fallback_by", dict(sorted(c["fallback_by"].items()))))
    pairs.append(("gated_by", {"lt_min": int(c["gated_by"].get("lt_min", 0)), "dtype_fp32": dg}))
    return pairs


def fallbacks() -> Dict[str, int]:
    """Return fallback counts by reason."""
    if GATE is None:
        return {}
    return {reason: n for reason, n in sorted(GATE.census()["fallback_by"].items()) if n}


def _core_census():
    try:
        return _CORE["mod"].census()
    except Exception:  # noqa: BLE001
        return None


def census_line() -> str:
    if GATE is None:
        fields = "gate=none"
    else:
        from opt_core import report

        fields = report.kv(*gate_pairs())
    return (
        f"{PREFIX} LEVER name=dit_attn state={'on' if STATE['installed'] else 'off'} impl={STATE['impl']} {fields} "
        f"high_precision_asked={STATE['hp_asked']} high_precision_overridden={STATE['hp_overridden']}"
        f" core={STATE['core'] or ('pending:' + STATE['core_pref'])} core_served={STATE['core_served']}"
        f" core_refused={','.join('%s:%d' % kv for kv in sorted(STATE['core_refused'].items())) or 'none'}"
        f" modes={','.join('%s:%d' % kv for kv in sorted(STATE['modes'].items())) or 'none'}"
        + (f" core_census={_core_census()}" if _CORE["mod"] is not None else "")
        + (f" first={STATE['first']}" if STATE["first"] else "")
    )


def install(environ=None) -> dict:
    """Patch `Attention.forward` for diffusion transformer attention. Idempotent."""
    global GATE
    environ = os.environ if environ is None else environ
    if STATE["installed"] or not requested(environ):
        return STATE
    apb_word.bind(environ)  # Bind the kernel choice before `_apb_core()` resolves and caches the attention backend.
    STATE["core_pref"] = (environ.get(ENV_CORE) or "auto").strip().lower()
    core0 = _apb_core()
    from opt_core.attn import size_gate

    GATE = size_gate.from_env("dit_attn", min_var=ENV_MIN, default_min=MIN_DEFAULT, environ=environ)
    import torch
    from openfold3.core.model.primitives.attention import Attention, DEFAULT_LMA_KV_CHUNK_SIZE, DEFAULT_LMA_Q_CHUNK_SIZE
    from openfold3.core.model.layers.attention_pair_bias import DiffusionAttentionPairBias

    _apb_forward = DiffusionAttentionPairBias.forward

    def apb_forward(self, a, *args, **kw):
        if not getattr(self.mha, "_of3v2_dit", False):
            self.mha._of3v2_dit = True  # Flag `self.mha` for the patched Attention.forward.
        return _apb_forward(self, a, *args, **kw)

    DiffusionAttentionPairBias.forward = apb_forward

    _orig = Attention.forward

    def forward(
        self,
        q_x,
        kv_x,
        biases=None,
        use_deepspeed_evo_attention=False,
        use_cueq_triangle_kernels=False,
        use_triton_triangle_kernels=False,
        use_lma=False,
        lma_q_chunk_size=DEFAULT_LMA_Q_CHUNK_SIZE,
        lma_kv_chunk_size=DEFAULT_LMA_KV_CHUNK_SIZE,
        use_high_precision=False,
    ):
        stock = lambda: _orig(
            self,
            q_x,
            kv_x,
            biases=biases,
            use_deepspeed_evo_attention=use_deepspeed_evo_attention,  # noqa: E731
            use_cueq_triangle_kernels=use_cueq_triangle_kernels,
            use_triton_triangle_kernels=use_triton_triangle_kernels,
            use_lma=use_lma,
            lma_q_chunk_size=lma_q_chunk_size,
            lma_kv_chunk_size=lma_kv_chunk_size,
            use_high_precision=use_high_precision,
        )
        if not getattr(self, "_of3v2_dit", False):
            return stock()
        if (
            use_deepspeed_evo_attention
            or use_cueq_triangle_kernels
            or use_triton_triangle_kernels
            or use_lma
            or q_x is not kv_x
            or not q_x.is_cuda
            or biases is None
            or len(biases) != 2
            or self.training
        ):
            GATE.fallback("not_eager_selfattn_2bias", rebook=False)
            return stock()
        N = int(q_x.shape[-2])
        H = self.no_heads
        D = self.c_hidden
        if not GATE.admits(N):
            GATE.decide(N)
            return stock()
        dt = projected_dtype(q_x, self.linear_q)
        if not serves_dtype(dt):
            STATE["dtype_gated"] += 1
            if STATE["first_gated_dtype"] is None:
                STATE["first_gated_dtype"] = f"a{tuple(q_x.shape)}:{str(dt).replace('torch.', '')}"
                _log(
                    f"first call with fp32 operands (a={tuple(q_x.shape)}): using the original attention core, since "
                    "the kernel supports only 16-bit operands (gated_by dtype_fp32)"
                )
            return stock()
        GATE.decide(N)
        mask_bias, pair = biases
        lead = tuple(q_x.shape[:-2])
        n = 1
        for s_ in lead:
            n *= int(s_)
        nb = 1
        for s_ in tuple(pair.shape[:-3]):
            nb *= int(s_)
        why = None
        if D > 128:
            why = f"head_dim:{D}"
        elif pair.dim() < 3 or tuple(pair.shape[-3:]) != (H, N, N) or nb not in (1, n):
            why = "bias_shape"
        elif mask_bias.shape[-1] != N or mask_bias.shape[-2] != 1 or mask_bias.numel() // N not in (1, n):
            why = "mask_shape"
        if why is not None:
            GATE.fallback(why)
            _log(
                f"unsupported shapes (pair bias {tuple(pair.shape)}, mask {tuple(mask_bias.shape)}, input "
                f"{tuple(q_x.shape)}). Falling back to the original attention core (fallback:{why})"
            ) if why not in STATE["errors"] else None
            STATE["errors"].append(why)
            return stock()
        q, k, v = self._prep_qkv(q_x, kv_x, apply_scale=True)  # [*, H, N, D], q pre-scaled by 1/sqrt(c_hidden).
        if use_high_precision:
            STATE["hp_asked"] += 1
            if q.dtype != torch.float32:
                STATE["hp_overridden"] += 1
        qb, kb, vb = (t.reshape(n, H, N, D) for t in (q, k, v))
        pb = _bias_planes(pair, nb, H, N)
        mb = mask_bias.reshape(-1, N)  # The mask bias is 0 for unmasked keys.
        nm = mb.shape[0]
        o = torch.empty((n, N, H, D), dtype=q.dtype, device=q.device)
        # For 16-bit operands, fuse the gate where possible, since rounding before gating worsens bond lengths.
        gate = None if self.linear_g is None or q.dtype == torch.float32 else self.linear_g(q_x).reshape(n, N, H * D)
        core = _apb_core()
        if core is None:
            GATE.fallback("core_unavailable")
            return stock()
        try:
            core.pair_bias_attention(
                qb,
                kb,
                vb,
                pb,
                (mb == 0),
                gate=gate,
                num_samples=n,
                num_heads=H,
                layout="shnd",
                out=o.view(n, N, H * D),
                scale=1.0,
            )
            STATE["core_served"] += 1
            STATE["modes"]["core:bias_direct"] = STATE["modes"].get("core:bias_direct", 0) + 1
        except core.Unsupported as e:
            ev = getattr(e, "event", type(e).__name__)
            STATE["core_refused"][ev] = STATE["core_refused"].get(ev, 0) + 1
            if ev not in STATE["errors"]:
                STATE["errors"].append(ev)
                _log(
                    f"pair-bias attention kernel does not support this call ({ev}: {e}). Falling back to the "
                    "original attention core."
                )
            GATE.fallback(f"core:{ev}")
            return stock()
        if STATE["first"] is None:
            STATE["first"] = (
                f"a{tuple(q_x.shape)}:{str(q.dtype).replace('torch.', '')}:n{n}:hp{int(bool(use_high_precision))}"
            )
            if os.environ.get("MODEL_OPT_VERBOSE") == "1":
                _log(
                    f"first call handled: a={tuple(q_x.shape)} {q.dtype} heads={H}x{D} samples={n} "
                    f"bias={'shared' if nb == 1 else 'per-sample'} core={getattr(core, 'word', 'direct')} "
                    f"counts={_core_census()} use_high_precision={bool(use_high_precision)} ("
                    f"{'overridden: ' + str(q.dtype).replace('torch.', '') + ' operands' if use_high_precision and q.dtype != torch.float32 else 'kept: fp32 operands' if use_high_precision else 'not requested'})"
                )
        return (
            self._wrap_up(o.reshape(*lead, N, H, D), q_x) if gate is None else self.linear_o(o.reshape(*lead, N, H * D))
        )

    Attention.forward = forward
    STATE["installed"] = True
    STATE["impl"] = getattr(core0.kernel() if core0 is not None else DR, "__file__", None)
    if core0 is None or os.environ.get("MODEL_OPT_VERBOSE") == "1":
        _log(
            "installed: Attention.forward uses the pair-bias attention kernel ("
            f"{'provider word=' + core0.word if hasattr(core0, 'word') else ('direct entry' if core0 is not None else 'unavailable: ' + _CORE['why'])}) "
            f"from {STATE['impl']} for DiffusionAttentionPairBias with 16-bit operands. Calls with fp32 operands use "
            "the original attention core. use_high_precision is ignored on calls the kernel handles. Limits: "
            f"{GATE.bounds_word()},{DTYPE_WORD}"
        )
    from opt_core.report import print_status

    atexit.register(lambda: print_status(census_line()))
    return STATE
