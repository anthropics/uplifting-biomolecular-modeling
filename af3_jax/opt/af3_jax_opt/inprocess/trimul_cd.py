"""Run AlphaFold 3's triangle multiplication through opt_core.kernels.pallas.

Unsupported calls fall back to the code that would otherwise run. Outputs are not bit-identical
to upstream.
"""

import os

ENV_SWITCH = "AF3_JAX_TRIMUL_CD"
# Patch this class before importing FlashPairformer, which subclasses it.
REBINDS = ("alphafold3.model.network.modules:TriangleMultiplication",)
DEFAULT_WORD = "fast"
TIER_WORDS = ("fast", "exact", "big")  # Copy of TIER_WORDS in opt_core.kernels.pallas.
FORM = "af3"
EQUATIONS = ("ikc,jkc->ijc", "kjc,kic->ijc")
FACE = "triangle_multiplication"
_STATE = {
    "installed": False,
    "traced": 0,
    "rows": {},
    "sites": {},
    "aside": {},
    "uncovered": {},
    "stock": None,
    "cls": None,
    "word": None,
}


def wanted(environ=os.environ) -> bool:
    return environ.get(ENV_SWITCH, "") not in ("", "0")


def word(environ=os.environ) -> str:
    """Return the setting from AF3_JAX_TRIMUL_CD, treating `1` as `fast`."""
    v = (environ.get(ENV_SWITCH, "") or "").strip()
    return DEFAULT_WORD if v in ("", "1") else v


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


def early_aside(act, mask, equation):
    """Return a fallback reason based on the inputs alone, or None."""
    import jax.numpy as jnp

    if act.dtype != jnp.bfloat16:
        return f"dtype:{act.dtype}"
    if act.ndim != 3 or int(act.shape[0]) != int(act.shape[1]):
        return f"rank:act{act.ndim}"
    if mask is None or mask.ndim != 2 or tuple(int(x) for x in mask.shape) != (int(act.shape[0]), int(act.shape[1])):
        return "mask:" + ("none" if mask is None else "x".join(str(int(x)) for x in mask.shape))
    if equation not in EQUATIONS:
        return f"equation:{equation}"
    return None


def note_aside(reason: str) -> None:
    _aside(reason)


def trimul_row(act, mask, params, equation, *, site: str):
    """Run opt_core's triangle multiplication, or return None to fall back.

    Shapes: act [N, N, C] bf16, mask [N, N], output [N, N, C].
    """
    from opt_core.kernels import pallas as P
    from opt_core.kernels.pallas import Refusal
    from opt_core.kernels.pallas import serve as PS

    why = early_aside(act, mask, equation)
    if why is not None:
        _aside(why)
        return None
    w = _STATE["word"] or word()
    C, Ch = int(act.shape[-1]), int(params["left_w"].shape[1])
    fam = P.family("trimul", form=FORM, unit=("tmpl" if C <= 64 else "pair"), c=C, c_hidden=Ch, equation=equation)
    try:
        selection = PS.resolve("trimul", fam, act.dtype, int(act.shape[0]), word=w, direction="fwd")
    except Refusal as e:
        _aside(refusal_word(e))
        return None
    if getattr(selection, "cell_key", None) is None:
        _STATE["uncovered"][fam] = _STATE["uncovered"].get(fam, 0) + 1
    before = {k: v for k, v in PS.COUNTS.items() if k.startswith(f"served:{FACE}:")}
    try:
        out = PS.triangle_multiplication(
            act, mask, params, equation=equation, form=FORM, word=w, direction="fwd", selection=selection
        )
    except Refusal as e:
        _aside(refusal_word(e))
        return None
    except NotImplementedError as e:
        _aside("trace:" + type(e).__name__)
        return None
    served = [
        k.split(":", 2)[2] for k, v in PS.COUNTS.items() if k.startswith(f"served:{FACE}:") and v > before.get(k, 0)
    ]
    arm = served[0] if served else (getattr(selection, "arm", None) or w)
    _STATE["traced"] += 1
    _STATE["rows"][arm] = _STATE["rows"].get(arm, 0) + 1
    _STATE["sites"][site] = _STATE["sites"].get(site, 0) + 1
    return out.astype(act.dtype)


def _make_class(stock_tm, modules):
    """Build a TriangleMultiplication subclass that falls back to upstream when needed."""
    import haiku as hk
    import jax.numpy as jnp

    hm = modules.hm

    class CdTriangleMultiplication(stock_tm):
        __wrapped__ = stock_tm

        @hk.transparent  # Adds no Haiku scope, so parameter names match upstream's.
        def trimul_cd_row(self, act, mask, site="fused"):
            eq = getattr(self.config, "equation", None)
            # Check before fetching parameters, so the fallback doesn't fetch them twice.
            why = early_aside(act, mask, eq)
            if why is not None:
                note_aside(why)
                return None
            c = act.shape[-1]
            w_proj, _ = hm.haiku_linear_get_params(act, num_output=2 * c, name="projection")
            w_gate, _ = hm.haiku_linear_get_params(
                act, num_output=2 * c, initializer=self.global_config.final_init, name="gate"
            )
            with hk.name_scope("left_norm_input"):
                s_in = hk.get_parameter("scale", (c,), jnp.float32, init=jnp.ones)
                o_in = hk.get_parameter("offset", (c,), jnp.float32, init=jnp.zeros)
            with hk.name_scope("center_norm"):
                s_c = hk.get_parameter("scale", (c,), jnp.float32, init=jnp.ones)
                o_c = hk.get_parameter("offset", (c,), jnp.float32, init=jnp.zeros)
            w_out, _ = hm.haiku_linear_get_params(
                act, num_output=c, initializer=self.global_config.final_init, name="output_projection"
            )
            w_gl, _ = hm.haiku_linear_get_params(act, num_output=c, name="gating_linear")
            # Upstream interleaves left and right channels in the columns.
            p = dict(
                ln_in_scale=s_in,
                ln_in_offset=o_in,
                left_w=w_proj[:, 0::2],
                right_w=w_proj[:, 1::2],
                left_gate_w=w_gate[:, 0::2],
                right_gate_w=w_gate[:, 1::2],
                ln_c_scale=s_c,
                ln_c_offset=o_c,
                out_w=w_out,
                gate_w=w_gl,
            )
            out = trimul_row(act, mask, p, eq, site=site)
            if out is None:
                # Free the submodules' names, since the fallback creates them again.
                from haiku._src.base import current_frame

                current_frame().used_names_stack.peek().clear()
                current_frame().counter_stack.peek().clear()
            return out

        def __call__(self, act, mask):
            out = self.trimul_cd_row(act, mask, site="module")
            if out is None:
                return super().__call__(act, mask)
            return out

    CdTriangleMultiplication.__name__ = CdTriangleMultiplication.__qualname__ = "CdTriangleMultiplication"
    return CdTriangleMultiplication


def install() -> bool:
    if _STATE["installed"]:
        return True
    import alphafold3.model.network.modules as modules
    from opt_core.kernels.pallas import serve as PS  # noqa: F401

    _STATE["word"] = word()
    _STATE["stock"] = modules.TriangleMultiplication
    _STATE["cls"] = _make_class(modules.TriangleMultiplication, modules)
    modules.TriangleMultiplication = _STATE["cls"]
    _STATE["installed"] = True
    return True


def uninstall() -> None:
    if _STATE["installed"]:
        import alphafold3.model.network.modules as modules

        modules.TriangleMultiplication = _STATE["stock"]
        _STATE["installed"] = False


def report() -> dict:
    core = {}
    try:
        from opt_core.kernels.pallas import serve as PS

        r = PS.report()
        core = {
            "counts": {k: v for k, v in (r.get("counts") or {}).items() if FACE in k or k.startswith("refused:")},
            "last_refusal": r.get("last_refusal"),
        }
    except Exception as e:  # noqa: BLE001
        core = {"error": f"{type(e).__name__}: {e}"}
    return {
        "installed": _STATE["installed"],
        "word": _STATE["word"] or word(),
        "traced": _STATE["traced"],
        "rows": dict(_STATE["rows"]),
        "sites": dict(_STATE["sites"]),
        "aside": dict(_STATE["aside"]),
        "uncovered": dict(_STATE["uncovered"]),
        "core": core,
    }
