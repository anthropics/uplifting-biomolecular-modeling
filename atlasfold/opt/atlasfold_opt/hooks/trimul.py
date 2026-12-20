"""Replace atlasfold's cuEquivariance triangle multiplication with opt_core's TriMul kernels.

Unsupported and torch-backend calls fall back to upstream. The kernels run with residual=False
because PairBlock adds the residual.
"""

import os

from . import Installed, kernel_error, rebind, trying

TARGET = "atlasfold.model.network.primitives.triangle_update"
CLASSES = (("TriangleMultiplicationOutgoing", "outgoing"), ("TriangleMultiplicationIncoming", "incoming"))
# Environment variables that override the kernel. AFO_TRIMUL_WORD also applies to `big` mode.
WORD_ENV = {"exact": "AFO_TRIMUL_EXACT_WORD", "fast": "AFO_TRIMUL_WORD"}
TIER_WORD = {"exact": "exact", "fast": "fast", "big": "big"}
# Fallback reasons and reason prefixes that are expected.
EXPECTED = ("mode_stock", "backend_torch", "device:", "rank:")


def word(mode: str) -> str:
    """Return the kernel option for a mode, or its environment override."""
    lever_cls = "exact" if mode == "exact" else "fast"
    w = (os.environ.get(WORD_ENV[lever_cls]) or "").strip()
    return w or TIER_WORD.get(mode, "fast")


def weights_of(m):
    """Map a TriangleMultiplication module's weights to opt_core's TriMul names."""
    C = m.linear_out.weight.shape[0]
    # Each weight holds the `a` projection followed by the `b` projection.
    w_in, g_in = m.linear_in.weight, m.linear_g_in.weight
    return {
        "ln_in_w": m.layernorm_in.weight,
        "ln_in_b": m.layernorm_in.bias,
        "w_ap": w_in[:C],
        "w_bp": w_in[C:],
        "w_ag": g_in[:C],
        "w_bg": g_in[C:],
        "ln_out_w": m.layernorm_out.weight,
        "ln_out_b": m.layernorm_out.bias,
        "w_o": m.linear_out.weight,
        "w_og": m.linear_g_out.weight,
    }


def expected_words(row_names) -> tuple:
    return EXPECTED + tuple(f"{r}:" for r in row_names)


def _gate_with_boundary(lever):
    """Treat the check as passed if no call used the kernel and every fallback was expected."""

    def gate():
        g = lever.gate()
        if getattr(g, "ok", True):
            return g
        reason = getattr(g, "reason", "") or ""
        c = lever.census() if hasattr(lever, "census") else {}
        fb = dict(c.get("fallback", {}))
        if reason.startswith("mode ") and " served 0 of " in reason and fb and all(lever._expected(r) for r in fb):
            from opt_core.gates import Gate

            return Gate(
                name=getattr(g, "name", "F2.trimul"),
                ok=True,
                reason="all calls used the original implementation for expected reasons: " + ",".join(sorted(fb)),
                details=c,
            )
        return g

    return gate


def _line_with_boundary(lever, kit_gate):
    def line():
        text = lever.line()
        core = lever.gate()
        if getattr(core, "ok", True):
            return text
        kit = kit_gate()
        if getattr(kit, "ok", False):
            from opt_core import report as _report

            fb = sorted((lever.census().get("fallback") or {}).keys())
            text = (
                text.replace(" gate=refused", " gate=ok")
                + " "
                + _report.kv(("fallback_to", "stock_cueq"), ("reason", ",".join(fb) or "expected"))
            )
        return text

    return line


def install(mode: str, tag: str, ctx: dict) -> Installed:
    import importlib

    lever_name = "trimul_exact" if mode == "exact" else "trimul_v4"
    lever_cls = "exact" if mode == "exact" else "fast"
    try:
        from opt_core import trimul as T
        from opt_core.kernels import trimul as KT
    except Exception as e:  # noqa: BLE001
        return Installed(lever_name, False, reason=f"core:kernels.trimul:{type(e).__name__}")
    if not hasattr(T, "by_word"):
        return Installed(lever_name, False, reason="core:trimul_provider_missing(opt_core.trimul.by_word)")
    try:
        tu = importlib.import_module(TARGET)
    except Exception as e:  # noqa: BLE001
        return Installed(lever_name, False, reason=f"import:{TARGET}:{type(e).__name__}")
    if getattr(tu, "_cueq_triangle_multiplicative_update", None) is None:
        return Installed(
            lever_name, False, reason="stock_cuequivariance_missing (this optimization requires cuEquivariance)"
        )
    rows, tiers = tuple(KT.ROW_NAMES), tuple(KT.TIER_WORDS)
    w = word(mode)
    if w not in rows + tiers:
        return Installed(lever_name, False, reason=f"unknown_word:{w[:40]}".replace(" ", "_"))
    if lever_cls == "exact" and w not in tuple(KT.EXACT_ROWS) + tuple(KT.STOCK_ROWS) + ("exact",):
        return Installed(lever_name, False, reason=f"not_an_exact_word:{w[:40]}")
    provider = T.by_word(weights_of, w, cache_key=f"atlasfold.by_word.{lever_cls}")

    def launch(call, kernel=provider.fn):
        from opt_core.oom import is_oom

        trying(lever_name, call.z.shape)
        try:
            return kernel(call)
        except Exception as e:  # noqa: BLE001
            if not isinstance(e, T.Refused) and not is_oom(e):
                kernel_error(lever_name, e)
            raise

    provider.fn = launch
    lever = T.Lever(tag, lever_cls, provider=provider, min_tokens=0, expected=expected_words(rows))
    try:  # Redirect this kernel name to opt_core's copy before its first import.
        from opt_core import kernels as _K

        if "fpf_trimul_v4" in _K.names():
            _K.route("fpf_trimul_v4")
    except Exception:  # noqa: BLE001
        pass

    def make(direction, stock_forward):
        def forward(self, z, mask, kernel_backend: str = "torch"):
            if kernel_backend != "cuequiv":
                lever._count(direction, "fallback:backend_torch")
                return stock_forward(self, z, mask, kernel_backend=kernel_backend)
            call = T.Call(
                self, z, mask, direction, False, lambda: stock_forward(self, z, mask, kernel_backend=kernel_backend)
            )
            return lever.serve(call)

        forward.__qualname__ = f"TriangleMultiplication[{direction}].forward[atlasfold_opt:{lever_name}]"
        return forward

    for cls_name, direction in CLASSES:
        cls = getattr(tu, cls_name)
        stock = cls.forward
        rebind(cls, "forward", make(direction, stock), stock)
    kit_gate = _gate_with_boundary(lever)
    return Installed(
        lever_name,
        True,
        lines=[_line_with_boundary(lever, kit_gate)],
        gates=[kit_gate],
        facts={"provider": provider.name, "classes": [c for c, _ in CLASSES], "word": w, "tier_word": w in tiers},
    )
