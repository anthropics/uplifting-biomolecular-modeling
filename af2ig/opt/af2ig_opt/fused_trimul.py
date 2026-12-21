"""Fused triangle multiplication for AlphaFold's TriangleMultiplication module.

Patches the upstream method at run time. Unsupported calls fall back to the upstream code.

Not used in `exact` mode, since outputs are not bit-identical to upstream.
"""

from typing import Optional

from . import _fused

TAG = _fused.TAG
LEVER = "L11"
FLAG = "-fused_trimul"
NAME = "F2.fpf_pallas_trimul"
IMPL = "opt_core.pallas.serve.triangle_multiplication"
FACE = "triangle_multiplication"
FORM = "af2"
F32, DTYPE = "float32", "dtype"


def _dtype_word(dt) -> str:
    return getattr(dt, "name", None) or str(dt)


EXPECTED_FALLBACKS = (DTYPE,)
INTERMEDIATE_DIMS = "intermediate_dims"
EQUATIONS = {"ikc,jkc->ijc": "outgoing", "kjc,kic->ijc": "incoming"}
UNKNOWN_EQUATION = "unknown_equation"

_STATE = {"orig": None, "patches": None, "serve": None, "ledger": None, "probe": None}


def _serve():
    if _STATE["serve"] is None:
        _STATE["serve"] = _fused.serve("trimul")
    return _STATE["serve"]


def _ledger():
    return _fused.ledger(_STATE, NAME, IMPL, EXPECTED_FALLBACKS)


def setup(environ=None) -> dict:
    """Check that the fused kernel is available, then patch it in."""
    _fused.exit_if_layers_were_replaced()
    S = _serve()
    try:
        probe = dict(S.require())
        _fused.f32_rows(S, "trimul")
    except S.Refusal as r:
        word = _fused.refusal_word(S, r, "trimul")
        if word is None:
            raise
        _fused.refuse(
            LEVER, FLAG, word, r, _ledger().line(TAG, state="skipped", reason=word, lever=LEVER, flag=FLAG, dtype="f32")
        )
    _ledger()
    install()
    probe.update(precision=_precision_word(), word=_word())
    _STATE["probe"] = probe
    return probe


def install() -> None:
    from alphafold.model import modules

    _fused.rebind(_STATE, modules.TriangleMultiplication, fused_call, "fused_trimul")


def uninstall() -> None:
    _fused.unbind(_STATE)


def reason_for(config, act, mask) -> Optional[str]:
    """Return why a call falls back to upstream, or None if fused."""
    S = _serve()
    C = int(act.shape[-1])
    if _dtype_word(act.dtype) != F32:
        return DTYPE
    if config.equation not in EQUATIONS:
        return UNKNOWN_EQUATION
    if int(config.num_intermediate_channel) != C:
        return INTERMEDIATE_DIMS
    return S.served_reason("trimul", act.shape, act.dtype, mask.shape)


def _shape_key(act) -> str:
    n, _, c = (int(s) for s in act.shape)
    return f"N{n}xC{c}"


def fused_call(self, act, mask, is_training=True):
    """Run TriangleMultiplication.__call__ with the fused kernel."""
    import haiku as hk

    S = _serve()
    led = _ledger()
    c = self.config
    assert len(act.shape) == 3 and len(mask.shape) == 2, (act.shape, mask.shape)
    why = reason_for(c, act, mask)
    if why is not None:
        led.fallback(why)
        return _STATE["orig"](self, act, mask, is_training)
    C = int(act.shape[-1])
    Ci = int(c.num_intermediate_channel)
    dt = act.dtype
    # These initializers are placeholders, since all parameters come from the checkpoint.
    zeros, ones = hk.initializers.Constant(0.0), hk.initializers.Constant(1.0)
    Reader = _fused.param_reader()
    ln_in = Reader(name="layer_norm_input")({"scale": ([C], ones), "offset": ([C], zeros)}, dt)
    lin = {
        name: Reader(name=name)(
            {"weights": ([C, Ci], zeros), "bias": ([Ci], ones if name.endswith("gate") else zeros)}, dt
        )
        for name in ("left_projection", "right_projection", "left_gate", "right_gate")
    }
    ln_c = Reader(name="center_layer_norm")({"scale": ([Ci], ones), "offset": ([Ci], zeros)}, dt)
    out_p = Reader(name="output_projection")({"weights": ([Ci, C], zeros), "bias": ([C], zeros)}, dt)
    gate = Reader(name="gating_linear")({"weights": ([C, C], zeros), "bias": ([C], ones)}, dt)
    params = dict(
        ln_in_scale=ln_in["scale"],
        ln_in_offset=ln_in["offset"],
        left_w=lin["left_projection"]["weights"],
        left_b=lin["left_projection"]["bias"],
        right_w=lin["right_projection"]["weights"],
        right_b=lin["right_projection"]["bias"],
        left_gate_w=lin["left_gate"]["weights"],
        left_gate_b=lin["left_gate"]["bias"],
        right_gate_w=lin["right_gate"]["weights"],
        right_gate_b=lin["right_gate"]["bias"],
        ln_c_scale=ln_c["scale"],
        ln_c_offset=ln_c["offset"],
        out_w=out_p["weights"],
        out_b=out_p["bias"],
        gate_w=gate["weights"],
        gate_b=gate["bias"],
    )
    P, PS = _fused.provider()
    from . import modes

    word = modes.tier_word()
    try:
        out = PS.triangle_multiplication(
            act,
            mask.astype(dt),
            params,
            equation=EQUATIONS[c.equation],
            form=FORM,
            word=word,
            input_precision=modes.F32_PRODUCTS,
        )
    except P.Refusal as r:  # Can't fall back, since upstream's Haiku submodule names are already taken.
        led.error(r)
        raise RuntimeError(
            f"af2ig_opt.fused_trimul: no kernel can run shape {_shape_key(act)} with equation {c.equation} in mode "
            f"{word}: {getattr(r, 'kind', type(r).__name__)} ({r})"
        ) from None
    led.serve(_shape_key(act), first={"equation": EQUATIONS[c.equation]} if led.first is None else None)
    return out


def census() -> dict:
    out = _fused.census(_ledger(), _STATE["probe"], precision=_precision_word())
    out.update(providers=_fused.served_arms(FACE), word=_word())
    return out


def line() -> str:
    p = _STATE["probe"] or {}
    return _ledger().line(
        TAG,
        lever=LEVER,
        flag=FLAG,
        dtype="f32",
        precision=_precision_word(),
        tiles=p.get("tiles"),
        word=_word(),
        providers=providers_word(),
    )


def emit() -> str:
    return _fused.emit(line())


def _word() -> str:
    from . import modes

    return modes.tier_word()


def _precision_word() -> str:
    """Return the float32 matmul precision passed to the kernel."""
    from . import modes

    return modes.F32_PRODUCTS


def providers_word() -> str:
    return _fused.arms_word(_fused.served_arms(FACE))
