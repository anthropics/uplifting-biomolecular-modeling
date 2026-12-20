"""Run the diffusion transformer's pair-bias attention on an opt_core kernel.

`Attention.forward` is patched for the whole class but acts only on the attention inside AdaLN
`AttentionPairBias` layers. Other calls, short sequences and unsupported shapes run upstream's code.
Outputs are close to, but not bit-identical with, upstream's einsum path.
"""

from __future__ import annotations

import atexit
import os
import sys
from typing import Any, Dict

from opt_core.of3_sampler import dit_rows as DR

from . import apb_word

PREFIX = "[openfold3-opt/dit_attn]"
ENV = "OPENFOLD3_OPT_DIT"
ENV_MIN = "OPENFOLD3_OPT_DIT_MIN_TOKENS"
ENV_CORE = "OPENFOLD3_OPT_DIT_CORE"
MIN_DEFAULT = 256
VALUES = ("flash_bias_attn",)
CORE_VALUES = ("auto", "dtk")
KERNEL = "dtk_kernels"
CORE_PREF = {"auto": "auto", "dtk": "dtk_loop"}
STATE: Dict[str, Any] = {
    "installed": False,
    "impl": None,
    "first": None,
    "errors": [],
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
    """Resolve the opt_core pair-bias attention backend once and return it, or None."""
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


def _core_census():
    try:
        return _CORE["mod"].census()
    except Exception:  # noqa: BLE001
        return None


def census_line() -> str:
    fields = GATE.fields() if GATE is not None else "gate=none"
    return (
        f"{PREFIX} LEVER name=dit_attn state={'on' if STATE['installed'] else 'off'} impl={STATE['impl']} {fields}"
        f" core={STATE['core'] or ('pending:' + STATE['core_pref'])} core_served={STATE['core_served']}"
        f" core_refused={','.join('%s:%d' % kv for kv in sorted(STATE['core_refused'].items())) or 'none'}"
        f" modes={','.join('%s:%d' % kv for kv in sorted(STATE['modes'].items())) or 'none'}"
        + (f" core_census={_core_census()}" if _CORE["mod"] is not None else "")
        + (f" first={STATE['first']}" if STATE["first"] else "")
    )


def install(environ=None) -> dict:
    """Patch the attention forward methods if OPENFOLD3_OPT_DIT is set. Idempotent."""
    global GATE
    environ = os.environ if environ is None else environ
    if STATE["installed"] or not requested(environ):
        return STATE
    apb_word.bind(environ)  # Bind the kernel selection first, because _apb_core() resolves and caches it once.
    from opt_core.attn import size_gate

    GATE = size_gate.from_env("dit_attn", min_var=ENV_MIN, default_min=MIN_DEFAULT, environ=environ)
    STATE["core_pref"] = (environ.get(ENV_CORE) or "auto").strip().lower()
    core0 = _apb_core()  # Resolve the backend at install, not mid-prediction.
    import torch
    from openfold3.core.model.primitives.attention import Attention
    from openfold3.core.model.layers.attention_pair_bias import AttentionPairBias

    _apb_forward = AttentionPairBias.forward

    def apb_forward(self, a, *args, **kw):
        if self.use_ada_layer_norm and not getattr(self.mha, "_of3v2_dit", False):
            self.mha._of3v2_dit = True  # Tag the AdaLN attention so only it takes the flash path.
        return _apb_forward(self, a, *args, **kw)

    AttentionPairBias.forward = apb_forward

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
        **kw,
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
            **kw,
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
        if not GATE.decide(N).served:
            return stock()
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
        # [*, H, N, D], with q already scaled by 1/sqrt(c_hidden).
        q, k, v = self._prep_qkv(q_x, kv_x, apply_scale=True)
        qb, kb, vb = (t.reshape(n, H, N, D) for t in (q, k, v))
        pb = _bias_planes(pair, nb, H, N)
        mb = mask_bias.reshape(-1, N)  # Additive key mask, where 0 means keep.
        nm = mb.shape[0]
        o = torch.empty((n, N, H, D), dtype=q.dtype, device=q.device)
        core = _apb_core()
        if core is None:
            GATE.fallback("core_unavailable")
            return stock()
        try:
            core.pair_bias_attention(
                qb, kb, vb, pb, (mb == 0), num_samples=n, num_heads=H, layout="shnd", out=o.view(n, N, H * D), scale=1.0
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
            STATE["first"] = f"a{tuple(q_x.shape)}:{str(q.dtype).replace('torch.', '')}:n{n}"
            if os.environ.get("MODEL_OPT_VERBOSE") == "1":
                _log(
                    f"first call handled: a={tuple(q_x.shape)} {q.dtype} heads={H}x{D} samples={n} "
                    f"bias={'shared' if nb == 1 else 'per-sample'} (dispatcher={getattr(core, 'word', 'direct')} "
                    f"counts={_core_census()})"
                )
        return self._wrap_up(o.reshape(*lead, N, H, D), q_x)

    Attention.forward = forward
    STATE["installed"] = True
    STATE["impl"] = getattr(core0.kernel() if core0 is not None else DR, "__file__", None)
    if core0 is None or os.environ.get("MODEL_OPT_VERBOSE") == "1":
        _log(
            "installed: Attention.forward uses the pair-bias attention kernel ("
            f"{'provider word=' + core0.word if hasattr(core0, 'word') else ('direct entry' if core0 is not None else 'unavailable: ' + _CORE['why'])}) "
            f"from {STATE['impl']} for the diffusion transformer's AttentionPairBias (AdaLN instances). Size "
            f"limits: {GATE.bounds_word()}"
        )
    from opt_core.report import print_status

    atexit.register(lambda: print_status(census_line()))
    return STATE
