"""Run AF2-Multimer `TriangleMultiplication`, outgoing and incoming, on fused Pallas kernels.

Follows Jumper et al. Suppl. Alg. 11/12 with fused projection weights. LayerNorm follows upstream's
`_layer_norm`: modules.py:913-923. Results are close to upstream's, not bit-identical.
"""

from __future__ import annotations

from typing import Optional

from opt_core import report as _core_report
from opt_core.counters import Ledger

from ..names import TAG
from ..outline import patches
from ..report import status
from . import provider

LEVER = "trimul"
LINE_NAME = "trimul_pallas"
KERNEL = "trimul_pallas"
ORIGIN = "core"
EQ_OUT, EQ_IN = "ikc,jkc->ijc", "kjc,kic->ijc"
NUMERICS = "precision"
NOT_FUSED = "not_fused"
EXPECTED_FALLBACKS = (NOT_FUSED, "shape", "dtype", "equation", "patched")
MARKER = "_colabdesign_opt_trimul"
LEDGER: Optional[Ledger] = None
_IMPL: Optional[str] = None
_K = None
_PRECISIONS: set = set()


class Refusal(RuntimeError):
    """Raised when the fused kernels cannot run on this backend."""


REFUSALS = (Refusal,)


def kernel_impl() -> str:
    global _IMPL
    if _IMPL is None:
        _IMPL = provider.kernel_word(LEVER)
    return _IMPL


def require() -> dict:
    """Check for Pallas Triton on a GPU and resolve the kernel, else raise `Refusal`."""
    global _K
    try:
        import jax
        from jax.experimental import pallas as pl  # noqa: F401
        from jax.experimental.pallas import triton as plgpu
    except Exception as e:  # pragma: no cover
        raise Refusal(f"trimul: could not import Pallas ({type(e).__name__}: {e})") from None
    if not (hasattr(plgpu, "TritonCompilerParams") or hasattr(plgpu, "CompilerParams")):
        raise Refusal("trimul: its kernels need jax 0.5 or later")
    if jax.default_backend() != "gpu":
        raise Refusal(f"trimul: it needs a GPU, but jax is using the {jax.default_backend()}")
    try:
        _K = provider.admit(LEVER)
    except provider.ProviderRefusal as e:
        raise Refusal(f"trimul: {e}") from None
    return {
        "jax": jax.__version__,
        "backend": jax.default_backend(),
        "row": provider.BINDINGS[LEVER].admitted.row,
        "word": provider.BINDINGS[LEVER].word,
    }


def _precision_word(dtype) -> str:
    import jax.numpy as jnp

    return "bf16" if dtype == jnp.bfloat16 else ("tf32" if dtype == jnp.float32 else str(dtype))


def precision_word() -> str:
    return "+".join(sorted(_PRECISIONS)) if _PRECISIONS else "bf16"


def _eligible(module, act) -> Optional[str]:
    """Return None if the fused kernels can handle this call, else the fallback reason."""
    c = module.config
    if set(patches()) - {"residue_constants"}:  # The fused kernel would bypass patched Linear or LayerNorm modules.
        return "patched"
    if not c.get("fuse_projection_weights", False):
        return NOT_FUSED
    cz, ci = int(act.shape[-1]), int(c.num_intermediate_channel)
    pow2 = lambda v: v >= 16 and (v & (v - 1)) == 0
    if act.ndim != 3 or act.shape[0] != act.shape[1] or not pow2(cz) or not pow2(ci):
        return "shape"
    if str(act.dtype) not in ("bfloat16", "float32"):
        return "dtype"
    if c.equation not in ("ikc,jkc->ijc", "kjc,kic->ijc"):
        return "equation"
    return None


def _resolve(module, left_act):
    """Return (kernel module or None, launch config) for this call's shape."""
    c = module.config
    cz, ci, n = int(left_act.shape[-1]), int(c.num_intermediate_channel), int(left_act.shape[0])
    return provider.resolve(
        LEVER,
        n,
        _precision_word(left_act.dtype).replace("tf32", "f32"),
        form="af2",
        unit=("tmpl" if cz == 64 else "pair"),
        c=cz,
        c_hidden=ci,
        equation=("outgoing" if c.equation == EQ_OUT else "incoming"),
    )


def _served_call(module, left_act, left_mask, K, cfg):
    """Create the parameters of _fused_triangle_multiplication, then run the fused kernel.

    Parameter names, shapes, dtypes and initializers match upstream, for loading AlphaFold weights
    and for haiku `init`.
    """
    import haiku as hk
    from colabdesign.af.alphafold.model import common_modules, utils

    c, gc = module.config, module.global_config
    cz = int(left_act.shape[-1])
    ci = int(c.num_intermediate_channel)
    dt = left_act.dtype
    f32 = "float32"

    _P = _holder_class()

    def linear(name, n_in, n_out, initializer, bias_init=0.0):
        w_init = common_modules.get_initializer_scale(initializer, (n_in,))
        got = _P(name=name)(
            {"weights": ((n_in, n_out), dt, w_init), "bias": ((n_out,), dt, hk.initializers.Constant(bias_init))}
        )
        return {"weights": got["weights"], "bias": got["bias"]}

    def layer_norm(name, n):
        got = _P(name=name)(
            {"scale": ((n,), f32, hk.initializers.Constant(1.0)), "offset": ((n,), f32, hk.initializers.Constant(0.0))}
        )
        return {"scale": got["scale"], "offset": got["offset"]}

    params = {
        "left_norm_input": layer_norm("left_norm_input", cz),
        "projection": linear("projection", cz, 2 * ci, "linear"),
        "gate": linear("gate", cz, 2 * ci, utils.final_init(gc), bias_init=1.0),
        "center_norm": layer_norm("center_norm", ci),
        "output_projection": linear("output_projection", ci, cz, utils.final_init(gc)),
        "gating_linear": linear("gating_linear", cz, cz, utils.final_init(gc), bias_init=1.0),
    }
    if LEDGER is not None:
        LEDGER.serve(f"N{int(left_act.shape[0])}xC{cz}xE{0 if c.equation == EQ_OUT else 1}")
    _PRECISIONS.add(_precision_word(dt))
    return K.triangle_multiplication(left_act, left_mask, params, equation=c.equation, cfg=(cfg or None))


_HOLDER = None


def _holder_class():
    global _HOLDER
    if _HOLDER is None:
        import haiku as hk

        class _P(hk.Module):
            def __call__(self, specs):
                return {k: hk.get_parameter(k, shape, dtype, init=init) for k, (shape, dtype, init) in specs.items()}

        _HOLDER = _P
    return _HOLDER


def _rebound_class(A: type) -> type:
    stock_call = A.__call__

    class TriangleMultiplication(A):  # noqa: D101  # Define `__call__` in the class body so haiku wraps it.
        _stock_cls = A

        def __call__(self, left_act, left_mask):
            reason = _eligible(self, left_act)
            if reason is None:
                K, cfg = _resolve(self, left_act)
                if K is not None:
                    return _served_call(self, left_act, left_mask, K, cfg)
                c = self.config
                reason = provider.fallback_word(
                    LEVER,
                    int(left_act.shape[0]),
                    _precision_word(left_act.dtype).replace("tf32", "f32"),
                    form="af2",
                    unit=("tmpl" if int(left_act.shape[-1]) == 64 else "pair"),
                    c=int(left_act.shape[-1]),
                    c_hidden=int(c.num_intermediate_channel),
                    equation=("outgoing" if c.equation == EQ_OUT else "incoming"),
                )
            if LEDGER is not None:
                LEDGER.fallback(reason)
            return stock_call(self, left_act, left_mask)

    setattr(TriangleMultiplication, MARKER, True)
    TriangleMultiplication.__qualname__ = "TriangleMultiplication"
    TriangleMultiplication.__module__ = A.__module__
    return TriangleMultiplication


def install() -> dict:
    """Install the fused `TriangleMultiplication`.

    Call before the model function is traced.
    """
    global LEDGER
    facts = require()
    from colabdesign.af.alphafold.model import modules as CDM

    if LEDGER is None:
        LEDGER = Ledger(LINE_NAME, impl=kernel_impl(), origin=ORIGIN, expected=EXPECTED_FALLBACKS)
    A = CDM.TriangleMultiplication
    if not getattr(A, MARKER, False):
        CDM.TriangleMultiplication = _rebound_class(A)
    from . import register_exit_line

    try:
        register_exit_line(LEVER, exit_line)
    except ValueError:
        import atexit

        atexit.register(lambda: status(exit_line()))
    return {
        "impl": kernel_impl(),
        "origin": ORIGIN,
        "numerics": NUMERICS,
        "expected_fallbacks": list(EXPECTED_FALLBACKS),
        **facts,
        "provider": provider.provider_word(),
    }


def uninstall() -> None:
    import sys

    mods = sys.modules.get("colabdesign.af.alphafold.model.modules")
    A = getattr(mods, "TriangleMultiplication", None) if mods else None
    if A is not None and getattr(A, MARKER, False):
        mods.TriangleMultiplication = A._stock_cls


def installed() -> bool:
    import sys

    mods = sys.modules.get("colabdesign.af.alphafold.model.modules")
    return bool(mods and getattr(getattr(mods, "TriangleMultiplication", None), MARKER, False))


def off_line(reason: str) -> str:
    return _core_report.lever_line(TAG, LINE_NAME, "off", reason=reason, impl=kernel_impl(), origin=ORIGIN)


def exit_line() -> str:
    if LEDGER is None:
        return off_line("not_installed")
    for k, v in provider.facts(LEVER).items():
        LEDGER.set(k, v)
    return LEDGER.line(TAG, numerics=NUMERICS, precision=precision_word(), source="exit")


def evidence() -> dict:
    if LEDGER is None:
        return {}
    g = LEDGER.gate()
    return {
        **LEDGER.fields(),
        "numerics": NUMERICS,
        "precision": precision_word(),
        "gate_ok": bool(g.ok),
        "gate_reason": g.reason,
        "binding": provider.report(LEVER),
    }
