"""Pair-track optimizations for Chai-1's eager trunk.

`v4trimul` runs the outgoing and incoming triangle multiplications separately and sums their
outputs, which matches upstream's merged module up to rounding. The incoming direction uses the
transposed pair mask, as upstream does.
"""

from __future__ import annotations

import importlib
import importlib.util
import os
import sys
from typing import Dict, Optional, Tuple

LEVERS = ("v4trimul", "templ_empty", "exactln", "triattn", "msa_pad", "transition", "trunk_n")
NAME_EXACTLN = "exactln"
TAG = "chai1-opt"
EXPECTED_FALLBACKS = {
    "v4trimul": (),
    "templ_empty": ("templates_present",),
    "exactln": ("statement", "refused"),
    "triattn": ("stock_statement", "no_cell", "row_error"),
    "msa_pad": ("no_tail",),
    "transition": ("stock", "no_cell", "refused", "class_differs"),
    "trunk_n": ("no_pad", "layout"),
}
_STATE: Dict[str, object] = {
    "installed": (),
    "trimul": None,
    "pf_ledgers": {},
    "orig": {},
    "errors": {},
    "exactln": None,
    "msa_pad": None,
}
_HERE = os.path.dirname(os.path.abspath(__file__))
TRIMUL_WORDS = {"exact": "exact", "fast": "fast", "big": "big"}  # Name passed to opt_core.trimul.by_word for each mode.
TRIMUL_LADDER = {"exact": "exact", "fast": "fast", "big": "fast"}  # Accuracy level for each mode.
SURFACE = (
    "LEVERS", "TRIMUL_WORDS", "install", "trimul_word", "trimul_binding", "_trimul_hook", "_trimul_weights",
    "_trimul_provider", "_trimul_levers", "_templ_forward", "_exactln_module", "evidence",
)
# LayerNorm adapter module in the kit directory.
EXACTLN_SERVE = os.path.normpath(os.path.join(_HERE, "..", "forward", "chai1_exactln", "serve.py"))
SERVE_MODULE = "opt_core.kernels.ln"


class LeverUnavailable(RuntimeError):
    pass


def _trunk_module(S):
    """Return the `trunk` module in the same package as `S`."""
    return importlib.import_module(S.__name__.rpartition(".")[0] + ".trunk")


def _trimul_weights(m, d: int):
    """Return the weights for one direction of a merged TriangleMultiplication.

    d=0 is outgoing, d=1 incoming.
    """
    import torch

    D, C = m.d, m.c
    assert m.merged_linear_p.bias is None and m.merged_linear_g.bias is None and m.linear_z_out.bias is None, (
        "unexpected TriMul bias"
    )
    assert tuple(m.merged_linear_p.weight.shape) == (4 * D, C) and tuple(m.merged_linear_g.weight.shape) == (
        4 * D + C,
        C,
    ), "unexpected TriMul weight shapes"
    assert m.layernorm_z_in.weight is not None and m.layernorm_z_in.bias is not None
    Wp, Wg = m.merged_linear_p.weight, m.merged_linear_g.weight
    one = torch.ones(D, device=Wp.device, dtype=torch.float32)
    zero = torch.zeros(D, device=Wp.device, dtype=torch.float32)
    o = 2 * D * d
    return dict(
        ln_in_w=m.layernorm_z_in.weight,
        ln_in_b=m.layernorm_z_in.bias,
        w_ap=Wp[o : o + D],
        w_bp=Wp[o + D : o + 2 * D],
        w_ag=Wg[o : o + D],
        w_bg=Wg[o + D : o + 2 * D],
        ln_out_w=one,
        ln_out_b=zero,
        w_o=m.linear_z_out.weight,
        w_og=Wg[4 * D : 4 * D + C],
    )


def trimul_word(mode: str) -> str:
    """Return the name to pass to opt_core.trimul.by_word for `mode`."""
    if mode not in TRIMUL_WORDS:
        raise LeverUnavailable(f"v4trimul: mode {mode!r} not supported, expected one of {', '.join(TRIMUL_WORDS)}")
    return TRIMUL_WORDS[mode]


def _library_trimul(z, **kwargs):
    """Run cuEquivariance's TriMul under autocast, since `z` is bf16 and the weights are fp32."""
    import torch
    from cuequivariance_torch import triangle_multiplicative_update

    with torch.autocast("cuda", torch.bfloat16):
        return triangle_multiplicative_update(z, **kwargs)


def _trimul_provider(T, d: int, word: str):
    """Return the opt_core.trimul.Provider for direction `d` (0 outgoing, 1 incoming)."""
    if not hasattr(T, "by_word"):
        raise LeverUnavailable(
            "v4trimul: opt_core.trimul.by_word not found. The installed opt_core is older than the "
            "version this kit requires."
        )
    stock = _library_trimul if importlib.util.find_spec("cuequivariance_torch") else None
    cache_key = f"F2.by_word.{word}.{'out' if d == 0 else 'in'}"
    return T.by_word(lambda m: _trimul_weights(m, d), word, stock=stock, cache_key=cache_key)


def _trimul_levers(mode: str):
    """Return (opt_core.trimul, outgoing dispatcher, incoming dispatcher) for `mode`."""
    from opt_core import trimul as T

    word = trimul_word(mode)
    ladder = TRIMUL_LADDER[mode]
    L_out = T.Lever(
        TAG + ":trimul_out",
        ladder,
        provider=_trimul_provider(T, 0, word),
        min_tokens=0,
        expected=EXPECTED_FALLBACKS["v4trimul"],
    )
    L_in = T.Lever(
        TAG + ":trimul_in",
        ladder,
        provider=_trimul_provider(T, 1, word),
        min_tokens=0,
        expected=EXPECTED_FALLBACKS["v4trimul"],
    )
    L_out.chai1_word = L_in.chai1_word = word
    for L in (L_out, L_in):
        reg = getattr(L, "register_exit_line", None)
        if callable(reg):
            try:
                reg(verbose_only=True)
            except Exception:  # noqa: BLE001
                pass
    return T, L_out, L_in


def trimul_binding() -> dict:
    """Return the trimul mode and kernel per direction, or {} if not installed."""
    tm = _STATE["trimul"]
    if tm is None:
        return {}
    _, L_out, L_in = tm
    out = {"binding": "by_word", "word": str(getattr(L_out, "chai1_word", "?"))}
    for d, L in (("out", L_out), ("in", L_in)):
        prov = getattr(L, "provider", None)
        kern, ver = getattr(prov, "kernel", None), getattr(prov, "version", None)
        out[f"row_{d}"] = str(kern) if (kern and ver) else "pending"
        out[f"cell_{d}"] = str(ver) if ver else "pending"
    return out


def _trimul_hook(T, L_out, L_in):
    import torch

    errors = {}  # Record build failures so a broken kernel is not rebuilt every call.

    def trimul_impl(mod, z, mask):
        """Run TriMul as two directions, or return NotImplemented to fall back."""
        if errors:
            return NotImplemented
        mask_t = mask.transpose(-1, -2).contiguous() if mask is not None else None
        u_out = L_out.serve(T.Call(mod, z, mask, "outgoing", residual=False, orig=lambda: NotImplemented))
        if u_out is NotImplemented:
            # Count the fallback for the incoming direction too.
            L_in.serve(T.Call(mod, z, mask_t, "incoming", residual=False, orig=lambda: NotImplemented))
            errors.update(L_out.census()["errors"])
            return NotImplemented
        u_in = L_in.serve(T.Call(mod, z, mask_t, "incoming", residual=False, orig=lambda: NotImplemented))
        if u_in is NotImplemented:
            return NotImplemented
        return torch.add(u_out, u_in)

    trimul_impl.chai1_opt_lever = "v4trimul"
    return trimul_impl


def _exactln_module():
    """Import the LayerNorm adapter module from the kit directory once."""
    name = "chai1_exactln_serve"
    if name not in sys.modules:
        if not os.path.isfile(EXACTLN_SERVE):
            raise LeverUnavailable(f"exactln: bundled module not found: {EXACTLN_SERVE}")
        spec = importlib.util.spec_from_file_location(name, EXACTLN_SERVE)
        mod = importlib.util.module_from_spec(spec)
        sys.modules[name] = mod
        spec.loader.exec_module(mod)
    return sys.modules[name]


def _templ_forward(ledger, orig_forward):
    import torch

    def forward(self, z, template_input_feats, template_input_masks, token_pair_mask):
        if bool(torch.any(template_input_masks).item()):
            ledger.fallback("templates_present")
            return orig_forward(self, z, template_input_feats, template_input_masks, token_pair_mask)
        assert self.proj_out[1].bias is None  # Returning z is only correct when proj_out has no bias.
        ledger.serve(f"{tuple(z.shape)}:slots={int(template_input_masks.shape[1])}")
        return z

    forward.chai1_opt_lever = "templ_empty"
    return forward


def install(handle, S, levers: Tuple[str, ...], mode: str = "fast") -> dict:
    """Install the optimizations in `levers` on the eager trunk and return their details.

    Raises LeverUnavailable if one cannot be installed.
    """
    unknown = [l for l in levers if l not in LEVERS]
    if unknown:
        raise LeverUnavailable(f"unknown pair-track optimizations {unknown}, supported: {LEVERS}")
    twice = [l for l in levers if l in _STATE["installed"]]
    if twice:
        raise LeverUnavailable(f"pair-track optimizations {twice} are already installed in this process")
    tw = (handle.parts or {}).get("trunk")
    if tw is None:
        raise LeverUnavailable(
            "the pair-track optimizations require the eager trunk of the tier1 mode, but the "
            "installed handle has no trunk"
        )
    TR = _trunk_module(S)
    facts = {}
    if "v4trimul" in levers:
        T, L_out, L_in = _trimul_levers(mode)
        hook = _trimul_hook(T, L_out, L_in)
        base_cfg = tw.cfg_fn

        def cfg_fn():
            if base_cfg is not None:
                base_cfg()
            TR.CFG["trimul_impl"] = hook

        cfg_fn.chai1_opt_lever = getattr(base_cfg, "chai1_opt_lever", "") + "+v4trimul"
        tw.cfg_fn = cfg_fn
        cfg_fn()
        _STATE["trimul"] = (T, L_out, L_in)
        facts["v4trimul_impl"] = (
            L_out.provider.describe() if hasattr(L_out.provider, "describe") else "opt_core.trimul.by_word"
        )
        facts["v4trimul_word"] = L_out.chai1_word
    if "exactln" in levers:
        SV = _exactln_module()
        try:
            facts["exactln"] = SV.install(mode)
        except RuntimeError as e:
            raise LeverUnavailable(f"exactln unavailable: {e}") from None
        base_cfg2 = tw.cfg_fn

        def cfg_fn2():
            if base_cfg2 is not None:
                base_cfg2()
            TR.CFG["ln_impl"] = SV.ln

        cfg_fn2.chai1_opt_lever = getattr(base_cfg2, "chai1_opt_lever", "") + "+exactln"
        tw.cfg_fn = cfg_fn2
        cfg_fn2()
        # Bind the LayerNorm adapter to the confidence head when it first loads.
        if (handle.parts or {}).get("flat_rest"):
            inner_load = handle.loader

            def load_exported(comp_key, device, _inner=inner_load):
                part = _inner(comp_key, device)
                if str(comp_key) == "confidence_head.pt" and not SV.conf_fields().get("bound"):
                    flat = getattr(part, "flat", None) or getattr(getattr(part, "inner", None), "flat", None)
                    if flat is not None:
                        SV.bind_flat(flat, "confidence_head")
                return part

            load_exported.chai1_opt_lever = NAME_EXACTLN
            if getattr(handle.C1, "load_exported", None) is inner_load:
                handle.C1.load_exported = load_exported
            handle.loader = load_exported
        _STATE["exactln"] = SV
    if "templ_empty" in levers:
        from opt_core.counters import Ledger

        led = Ledger(
            "F5.templ_empty", impl="chai1_opt.pairtrack", origin="kit", expected=EXPECTED_FALLBACKS["templ_empty"]
        )
        _STATE["orig"]["templ_empty"] = TR.TemplateEmbedder.forward
        TR.TemplateEmbedder.forward = _templ_forward(led, TR.TemplateEmbedder.forward)
        _STATE["pf_ledgers"]["templ_empty"] = led
    if "triattn" in levers:
        from . import triattn_core

        led = triattn_core.new_ledger(EXPECTED_FALLBACKS["triattn"])
        try:
            facts["triattn"] = triattn_core.install(tw, TR, led, mode=mode)
        except LookupError as e:
            raise LeverUnavailable(str(e)) from None
        _STATE["pf_ledgers"]["triattn"] = led
    if "msa_pad" in levers:
        MK = importlib.import_module(S.__name__.rpartition(".")[0] + ".msa_kernels")
        led = MK.new_ledger(EXPECTED_FALLBACKS["msa_pad"])
        impl = MK.MsaPad(TR, led)
        base_cfg3 = tw.cfg_fn

        def cfg_fn3():
            if base_cfg3 is not None:
                base_cfg3()
            TR.CFG["msa_impl"] = impl

        cfg_fn3.chai1_opt_lever = getattr(base_cfg3, "chai1_opt_lever", "") + "+msa_pad"
        tw.cfg_fn = cfg_fn3
        cfg_fn3()
        _STATE["pf_ledgers"]["msa_pad"] = led
        _STATE["msa_pad"] = impl
        facts["msa_pad"] = impl.describe()
    if "transition" in levers:
        TC = importlib.import_module(S.__name__.rpartition(".")[0] + ".transition_core")
        led_t = TC.new_ledger(EXPECTED_FALLBACKS["transition"])
        impl_t = TC.TransitionBinding(TR, led_t, mode)
        base_cfg4 = tw.cfg_fn

        def cfg_fn4():
            if base_cfg4 is not None:
                base_cfg4()
            TR.CFG["transition_impl"] = impl_t

        cfg_fn4.chai1_opt_lever = getattr(base_cfg4, "chai1_opt_lever", "") + "+transition"
        tw.cfg_fn = cfg_fn4
        cfg_fn4()
        _STATE["pf_ledgers"]["transition"] = led_t
        _STATE["transition"] = impl_t
        facts["transition"] = impl_t.describe()
    if "trunk_n" in levers:
        from . import trunk_n as TN

        led_n = TN.new_ledger(EXPECTED_FALLBACKS["trunk_n"])
        impl_n = TN.TrunkN(led_n)
        TN.reclass(tw, impl_n)
        _STATE["pf_ledgers"]["trunk_n"] = led_n
        _STATE["trunk_n"] = impl_n
        facts["trunk_n"] = impl_n.describe()
    _STATE["installed"] = tuple(l for l in LEVERS if l in levers or l in _STATE["installed"])
    facts["pairtrack_levers"] = list(_STATE["installed"])
    return facts


def reset_for_tests() -> None:
    TR = sys.modules.get("chai1_eager.trunk")
    for name, attr in (("templ_empty", "TemplateEmbedder"),):
        orig = _STATE["orig"].pop(name, None)
        if orig is not None and TR is not None and hasattr(TR, attr):
            getattr(TR, attr).forward = orig
    if _STATE.get("exactln") is not None:
        _STATE["exactln"].reset()
        if TR is not None and isinstance(getattr(TR, "CFG", None), dict):
            TR.CFG["ln_impl"] = None
    if TR is not None and isinstance(getattr(TR, "CFG", None), dict) and "msa_impl" in TR.CFG:
        TR.CFG["msa_impl"] = None
    if TR is not None and isinstance(getattr(TR, "CFG", None), dict) and "transition_impl" in TR.CFG:
        TR.CFG["transition_impl"] = None
    _STATE.update(
        installed=(),
        trimul=None,
        pf_ledgers={},
        orig={},
        errors={},
        exactln=None,
        msa_pad=None,
        transition=None,
        trunk_n=None,
    )


def applied() -> Tuple[str, ...]:
    return tuple(_STATE["installed"])


def census() -> dict:
    out = {}
    tm = _STATE["trimul"]
    if tm is not None:
        _, L_out, L_in = tm
        out["v4trimul"] = {"out": L_out.census(), "in": L_in.census()}
    for name, led in _STATE["pf_ledgers"].items():
        out[name] = led.fields()
    if _STATE["exactln"] is not None:
        c = _STATE["exactln"].census()
        out["exactln"] = {
            "served": c["served"],
            "fallback": c["fallback"],
            "fallback_by": c["fallback_by"],
            "classes": c.get("classes", len(c["selftest"])),
            "selftest": c["selftest"],
            "word": c.get("word"),
            "rows_served": c.get("rows_served", {}),
            "statement": c.get("statement", {}),
            "conf": (_STATE["exactln"].conf_fields() if hasattr(_STATE["exactln"], "conf_fields") else {}),
        }
    return out


def failures() -> dict:
    """Return failure reasons keyed by optimization name."""
    bad = {}
    tm = _STATE["trimul"]
    if tm is not None:
        for L in tm[1:]:
            g = L.gate()
            if not g.ok:
                bad[L.tag] = g.reason
    for name, led in _STATE["pf_ledgers"].items():
        g = led.gate(require_served=False)
        if not g.ok:
            bad[name] = g.reason
    if _STATE["exactln"] is not None:
        ok, why = _STATE["exactln"].gate()
        if not ok:
            bad["exactln"] = why
    return bad


def miscomputed() -> bool:
    """Return whether a kernel failed a check that suggests its earlier outputs may be wrong."""
    if _STATE["exactln"] is not None and "MISMATCH" in _STATE["exactln"].census()["selftest"].values():
        return True
    return any("wild" in ledger.unexpected() for ledger in _STATE["pf_ledgers"].values())


def gate() -> Tuple[bool, str]:
    """Check for errors and unexpected fallbacks, and return (ok, reason)."""
    bad = failures()
    return (not bad), ";".join(f"{name}:{why}" for name, why in bad.items())


def verdict() -> Optional[str]:
    """Return None if every installed optimization passes `gate()`, else the reason."""
    if not _STATE["installed"]:
        return None
    ok, why = gate()
    return None if ok else why


def evidence(name: str) -> dict:
    if name not in _STATE["installed"]:
        return {}
    if name == "v4trimul" and _STATE["trimul"] is not None:
        _, L_out, L_in = _STATE["trimul"]
        co, ci = L_out.census(), L_in.census()
        return {
            "served_out": co.get("served", 0),
            "served_in": ci.get("served", 0),
            "fallback_out": sum((co.get("fallback") or {}).values()),
            "fallback_in": sum((ci.get("fallback") or {}).values()),
            "fallback_by": dict(sorted({**(co.get("fallback") or {}), **(ci.get("fallback") or {})}.items())),
            **trimul_binding(),
        }
    if name == "exactln" and _STATE["exactln"] is not None:
        c = _STATE["exactln"].census()
        return {
            "served": c["served"],
            "fallback": c["fallback"],
            "fallback_by": c["fallback_by"],
            "classes": c.get("classes", len(c["selftest"])),
            "word": c.get("word"),
            "rows_served": c.get("rows_served", {}),
            "statement": c.get("statement", {}),
            "selftest": (
                "all_pass"
                if c["selftest"] and all(v == "pass" for v in c["selftest"].values())
                else (c["selftest"] or "-")
            ),
            **{k: c["facts"].get(k) for k in ("torch", "cc", "stack", "provider")},
        }
    led = _STATE["pf_ledgers"].get(name)
    if led is None:
        return {}
    f = led.fields()
    out = {
        "served": f["served"],
        "fallback": f["fallback"],
        "fallback_by": dict(sorted(f["fallback_by"].items())),
        "shapes": f["shapes"],
    }
    if name == "msa_pad" and _STATE.get("msa_pad") is not None:
        d = _STATE["msa_pad"].describe()
        out.update(classes=(d["classes"] or "none"), grid=f"{d['block_mod']}/{d['block_opm']}")
    if name == "transition" and _STATE.get("transition") is not None:
        d = _STATE["transition"].describe()
        out.update(
            mode=d["mode"],
            tier=d["tier"],
            rows=d["rows"],
            classes=d["classes"],
            refused=d["refused"],
            stock=d["stock"],
            core=d["core"],
            cc=d["cc"],
        )
    if name == "trunk_n" and _STATE.get("trunk_n") is not None:
        d = _STATE["trunk_n"].describe()
        out.update(grid=d["grid"], last=d["last"])
    return out


def lines(tag: str = TAG) -> list:
    out = []
    tm = _STATE["trimul"]
    if tm is not None:
        out += [tm[1].line(), tm[2].line()]
    for name, led in _STATE["pf_ledgers"].items():
        out.append(led.line(tag))
    if _STATE["exactln"] is not None:
        out.append(_STATE["exactln"].line(tag))
    return out


def tally_fields() -> list:
    """Return the trunk optimizations' counters as log fields."""
    c = census()
    f = []
    for name, v in c.items():
        if name == "v4trimul":
            for d in ("out", "in"):
                cc = v[d]
                fb = cc.get("fallback") or {}
                f.append(
                    f"v4trimul_{d}_served={cc.get('served', 0)} v4trimul_{d}_fallback={sum(fb.values())}"
                    + (f" v4trimul_{d}_fallback_by={','.join(f'{k}:{n}' for k, n in sorted(fb.items()))}" if fb else "")
                )
            b = trimul_binding()
            if b:
                f.append(
                    f"v4trimul_binding={b['binding']} v4trimul_word={b['word']} v4trimul_row_out={b.get('row_out')} "
                    f"v4trimul_row_in={b.get('row_in')}"
                )
        elif name == "exactln":
            f.append(
                f"exactln_word={v.get('word')} exactln_served={v['served']} exactln_fallback={v['fallback']} "
                f"exactln_classes={v['classes']}"
                + (
                    f" exactln_rows={','.join(f'{k}:{n}' for k, n in sorted(v['rows_served'].items()))}"
                    if v.get("rows_served")
                    else ""
                )
                + (
                    f" exactln_statement={','.join(f'{k}:{n}' for k, n in sorted(v['statement'].items()))}"
                    if v.get("statement")
                    else ""
                )
                + (
                    f" exactln_conf_wcast_hit={v['conf']['wcast_hit']} exactln_conf_ln_calls={v['conf']['ln_calls']}"
                    if v.get("conf", {}).get("bound")
                    else ""
                )
                + (
                    f" exactln_fallback_by={','.join(f'{k}:{n}' for k, n in sorted(v['fallback_by'].items()))}"
                    if v["fallback_by"]
                    else ""
                )
            )
        else:
            f.append(
                f"{name}_served={v.get('served', 0)} {name}_fallback={v.get('fallback', 0)}"
                + (
                    f" {name}_fallback_by={','.join(f'{k}:{n}' for k, n in sorted(v.get('fallback_by', {}).items()))}"
                    if v.get("fallback_by")
                    else ""
                )
            )
    return f
