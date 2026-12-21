"""Run AlphaFold's TriangleAttention through the opt_core kernel dispatcher.

Results are close to upstream's, not bit-identical.
"""

from __future__ import annotations

import os
from typing import Optional

from . import _fused

TAG = _fused.TAG
LEVER = "L10"
FLAG = "-fused_triattn"
NAME = "F1.fpf_pallas_triattn"
IMPL = "opt_core.pallas.serve.triangle_attention_block"
FACE = "triangle_attention_block"
FORM = "af2"
KEY_MASK = "by_line"  # As in AlphaFold, keys are masked by the pair_mask entries of the attended row or column.
ENDING_BIAS_TRANSPOSED = True  # AlphaFold layout of the ending node's pair bias
F32, DTYPE = "float32", "dtype"  # Supported activation dtype, and the fallback reason for others.


def _dtype_word(dt) -> str:
    return getattr(dt, "name", None) or str(dt)


EXPECTED_FALLBACKS = (DTYPE,)
NO_GATING = "no_gating"
PROJECTION_DIMS = "projection_dims"

ENV_CORE_DTYPE = "AF2IG_OPT_TRIATTN_CORE_DTYPE"  # Compute dtype, which `fast` and `big` set to bf16 by default.
CORE_DTYPE_WORDS = {
    "": "float32",
    "fp32": "float32",
    "f32": "float32",
    "float32": "float32",
    "bf16": "bfloat16",
    "bfloat16": "bfloat16",
}
BRIDGE = "triattn_xla"
_STATE = {
    "orig": None,
    "patches": None,
    "serve": None,
    "ledger": None,
    "probe": None,
    "bridge": None,
    "core_dtype_applied": None,
}


def _dtype_word(dt) -> str:
    return getattr(dt, "name", None) or str(dt)


def core_dtype(environ=None) -> str:
    """Return the compute dtype set in the environment, or float32 if unset or unrecognized."""
    import os as _os

    environ = _os.environ if environ is None else environ
    return CORE_DTYPE_WORDS.get(str(environ.get(ENV_CORE_DTYPE, "") or "").strip().lower(), "float32")


def core_dtype_note(environ=None) -> Optional[str]:
    import os as _os

    environ = _os.environ if environ is None else environ
    raw = str(environ.get(ENV_CORE_DTYPE, "") or "").strip().lower()
    return None if raw in CORE_DTYPE_WORDS else f"unknown_word:{raw}->float32"


def _serve():
    if _STATE["serve"] is None:
        _STATE["serve"] = _fused.serve("triattn")
    return _STATE["serve"]


def _ledger():
    return _fused.ledger(_STATE, NAME, IMPL, EXPECTED_FALLBACKS)


def setup(environ=None) -> dict:
    """Check requirements, register triattn_xla's FFI targets and patch TriangleAttention."""
    from . import modes

    _fused.exit_if_layers_were_replaced()
    S = _serve()
    try:
        probe = dict(S.require())
        _fused.f32_rows(S, "triattn")
    except S.Refusal as r:
        word = _fused.refusal_word(S, r, "triattn")
        if word is None:
            raise
        _fused.refuse(
            LEVER, FLAG, word, r, _ledger().line(TAG, state="skipped", reason=word, lever=LEVER, flag=FLAG, dtype="f32")
        )
    _fused.provider()
    _STATE["bridge"] = bridge_probe(probe.get("cc"), environ, register=True)
    _STATE["core_dtype_applied"] = core_dtype(environ)
    _ledger()
    install()
    probe.update(
        precision=modes.F32_PRODUCTS,
        key_mask=KEY_MASK,
        word=modes.tier_word(environ),
        core_dtype=_STATE["core_dtype_applied"],
        bridge=dict(_STATE["bridge"]),
    )
    _STATE["probe"] = probe
    return probe


def bridge_probe(cc, environ=None, register: bool = False) -> dict:
    environ = os.environ if environ is None else environ
    reg = bridge_register() if register else "not_requested"
    portable, why = bridge_programs_portable()
    return {
        "launcher": reg,
        "portable": bool(portable),
        "process_local": (None if portable else why),
        "cc": (str(cc) if cc is not None else None),
        "core_dtype": core_dtype(environ),
        "core_dtype_note": core_dtype_note(environ),
    }


def bridge_on() -> bool:
    return any(BRIDGE in arm for arm in _fused.served_arms(FACE))


PROCESS_LOCAL = "triattn_xla_ffi_specs"
SELF_DESCRIBING_TARGET = "triattn_xla_run"


def bridge_programs_portable(TX=None) -> tuple:
    """Return whether other processes can reuse compiled programs that call triattn_xla, and why."""
    try:
        if TX is None:
            from opt_core.kernels import triattn_xla as TX
        launch = getattr(TX, "_launch", None)
        if launch is None:
            import importlib

            launch = importlib.import_module(TX.__name__ + "._launch")
        target = getattr(launch, "TARGET_RUN", None)
        ver = str(getattr(TX, "__version__", "") or "?")
    except Exception:  # noqa: BLE001
        return False, PROCESS_LOCAL
    if target:
        return True, f"portable:{target}@{ver}"
    return False, PROCESS_LOCAL


def process_local_word() -> Optional[str]:
    if _STATE.get("orig") is None and _STATE.get("probe") is None:
        return None
    portable, why = bridge_programs_portable()
    return None if portable else PROCESS_LOCAL


def programs_word() -> str:
    portable, why = bridge_programs_portable()
    return "portable" if portable else f"process_local:{why}"


def bridge_register(TX=None) -> str:
    """Register triattn_xla's FFI targets so serialized XLA programs that call them can be loaded."""
    try:
        if TX is None:
            from opt_core.kernels import triattn_xla as TX
        loader = getattr(TX, "load_launcher", None)
        if loader is None:
            from opt_core.kernels.triattn_xla import _launch

            loader = _launch.load
        loader()
        return "registered"
    except Exception as e:  # noqa: BLE001
        return f"{type(e).__name__}:{str(e)[:160]}"


def bridge_facts(cc: str = "", environ=None) -> dict:
    return bridge_probe(cc or None, environ, register=False)


def install() -> None:
    from alphafold.model import modules

    _fused.rebind(_STATE, modules.TriangleAttention, fused_call, "triattn")


def uninstall() -> None:
    _fused.unbind(_STATE)


def reason_for(config, pair_act, pair_mask) -> Optional[str]:
    """Return why a call falls back to upstream, or None."""
    S = _serve()
    C = int(pair_act.shape[-1])
    if _dtype_word(pair_act.dtype) != F32:
        return DTYPE
    if not bool(config.gating):
        return NO_GATING
    if int(config.get("key_dim", C)) != C or int(config.get("value_dim", C)) != C:
        return PROJECTION_DIMS
    return S.served_reason("triattn", pair_act.shape, pair_act.dtype, pair_mask.shape, num_head=int(config.num_head))


def _shape_key(pair_act, num_head: int) -> str:
    n, _, c = (int(s) for s in pair_act.shape)
    return f"N{n}xC{c}xH{num_head}"


def fused_call(self, pair_act, pair_mask, is_training=False):
    """Patched TriangleAttention.__call__, returning [N, N, C]."""
    import haiku as hk
    import jax.numpy as jnp
    from . import modes

    _serve()
    led = _ledger()
    c = self.config
    assert len(pair_act.shape) == 3 and len(pair_mask.shape) == 2, (pair_act.shape, pair_mask.shape)
    assert c.orientation in ("per_row", "per_column"), c.orientation
    why = reason_for(c, pair_act, pair_mask)
    if why is not None:
        led.fallback(why)
        return _STATE["orig"](self, pair_act, pair_mask, is_training)
    C = int(pair_act.shape[-1])
    H = int(c.num_head)
    D = C // H
    dt = pair_act.dtype
    # Placeholder initializers. Parameters come from the checkpoint.
    zeros, ones = hk.initializers.Constant(0.0), hk.initializers.Constant(1.0)
    Reader = _fused.param_reader()
    ln = Reader(name="query_norm")({"scale": ([C], ones), "offset": ([C], zeros)}, dt)
    bias_w = hk.get_parameter("feat_2d_weights", [C, H], dt, init=zeros)
    at = Reader(name="attention")(
        {
            "query_w": ([C, H, D], zeros),
            "key_w": ([C, H, D], zeros),
            "value_w": ([C, H, D], zeros),
            "gating_w": ([C, H, D], zeros),
            "gating_b": ([H, D], ones),
            "output_w": ([H, D, C], zeros),
            "output_b": ([C], zeros),
        },
        dt,
    )
    params = dict(
        ln_scale=ln["scale"],
        ln_offset=ln["offset"],
        q_w=at["query_w"],
        k_w=at["key_w"],
        v_w=at["value_w"],
        bias_w=bias_w,
        gate_w=at["gating_w"],
        out_w=at["output_w"],
        gate_b=at["gating_b"],
        out_b=at["output_b"],
    )
    core_dt = _STATE.get("core_dtype_applied") or core_dtype()
    act_in, mask_in = pair_act, pair_mask.astype(dt)
    if core_dt == "bfloat16":
        act_in = pair_act.astype(jnp.bfloat16)
        mask_in = pair_mask.astype(jnp.bfloat16)
        params = {k_: (v_.astype(jnp.bfloat16) if v_ is not None else None) for k_, v_ in params.items()}
    P, PS = _fused.provider()
    word = modes.tier_word()
    try:
        out = PS.triangle_attention_block(
            act_in,
            mask_in,
            params,
            orientation=c.orientation,
            form=FORM,
            word=word,
            input_precision=modes.F32_PRODUCTS,
            ending_bias_transposed=ENDING_BIAS_TRANSPOSED,
            key_mask=KEY_MASK,
            pad=True,
        )
    except P.Refusal as r:  # Cannot fall back here because upstream's Haiku submodule names are already taken.
        led.error(r)
        raise RuntimeError(
            f"af2ig_opt.triattn: no kernel can run shape {_shape_key(pair_act, H)} with orientation {c.orientation} "
            f"in mode {word}: {getattr(r, 'kind', type(r).__name__)} ({r})"
        ) from None
    led.serve(
        _shape_key(pair_act, H),
        first={"orientation": c.orientation, "word": word, "core_dtype": core_dt} if led.first is None else None,
    )
    return out.astype(dt)


def census() -> dict:
    from . import modes

    out = _fused.census(_ledger(), _STATE["probe"], precision=modes.F32_PRODUCTS, key_mask=KEY_MASK)
    out.update(
        word=modes.tier_word(),
        providers=_fused.served_arms(FACE),
        bridge=bridge_word(),
        bridge_report=bridge_report(),
        programs=programs_word(),
        core_dtype=_STATE.get("core_dtype_applied") or core_dtype(),
    )
    return out


def bridge_word() -> str:
    arms = _fused.served_arms(FACE)
    br = sorted(a for a in arms if BRIDGE in a)
    core = "" if (_STATE.get("core_dtype_applied") or core_dtype()) == "float32" else "+core_bfloat16"
    return f"on:{br[0]}{core}" if br else f"none{core}"


def bridge_report() -> Optional[dict]:
    try:
        from opt_core.kernels import triattn_xla as TX

        r = dict(TX.report())
        return {k: r.get(k) for k in ("served", "launcher", "cubins", "last_refusal", "ffi_api") if k in r} or r
    except Exception as e:  # noqa: BLE001
        return {"error": str(e)[:120]}


def providers_word() -> str:
    return _fused.arms_word(_fused.served_arms(FACE))


def line() -> str:
    from . import modes

    p = _STATE["probe"] or {}
    return _ledger().line(
        TAG,
        lever=LEVER,
        flag=FLAG,
        dtype="f32",
        precision=modes.F32_PRODUCTS,
        tiles=p.get("tiles"),
        word=modes.tier_word(),
        providers=providers_word(),
        bridge=bridge_word(),
    )


def emit() -> str:
    return _fused.emit(line())
