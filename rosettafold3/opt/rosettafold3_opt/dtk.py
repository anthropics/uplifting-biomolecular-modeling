"""Flash attention for rf3.model.layers.af3_diffusion_transformer.AttentionPairBiasDiffusion.

A Triton kernel with pair bias replaces the einsums that build the [I, I, H] logits. Results are
close to upstream's, not bit-identical.
"""

from __future__ import annotations

import os
import sys
from typing import Optional

from . import _core

MIN_I = 400  # Below this many tokens, use upstream's attention.
BIAS_LAYOUT = "relayout"
KERNEL = "dtk_kernels"
ADAPTER = "fpf_rf3_adapter"
_NEW = """            A_I = _rf3opt_dtk_attn(Q_IH, K_IH, V_IH, B_IIH, G_IH, self.c)  # [rosettafold3_opt dtk] flash attention with pair bias
"""

STATE = {"on": False, "impl": None, "bias": None, "error": None, "conflict": None, "conflict_reason": None}
GATE = None


class DtkRefused(RuntimeError):
    """Raised when the optimization cannot be installed in this process."""


def make_gate(min_tokens: int = MIN_I):
    sg = _core.load("attn.size_gate")
    return sg.SizeGate(name="dtk", min_tokens=min_tokens)


def _stock_block(Q, K, V, B, G, c):
    """Upstream's attention block, with its arithmetic verbatim (af3_diffusion_transformer.py)."""
    import numpy as np
    import torch

    Q = Q / np.sqrt(c)
    A_IIH = torch.softmax(torch.einsum("...ihd,...jhd->...ijh", Q, K) + B, dim=-2)
    A_I = torch.einsum("...ijh,...jhc->...ihc", A_IIH, V)
    return (G * A_I).flatten(start_dim=-2)


def attn(Q, K, V, B, G, c):
    """Compute gated attention with pair bias.

    Q, K, V, G are [..., I, H, D]. B is [..., I, J, H], shared or per sample. Returns [..., I, H*D].
    """
    import math
    import torch

    I_, H_, D_ = Q.shape[-3], Q.shape[-2], Q.shape[-1]
    if not GATE.decide(int(I_)).served:
        return _stock_block(Q, K, V, B, G, c)
    lead = tuple(Q.shape[:-3])
    n = 1
    for s in lead:
        n *= int(s)
    Qb, Kb, Vb, Gb = (t.reshape(n, I_, H_, D_) for t in (Q, K, V, G))
    nb = 1
    for s in tuple(B.shape[:-3]):
        nb *= int(s)
    if B.dim() < 3 or nb not in (1, n) or tuple(B.shape[-3:]) != (I_, I_, H_):
        GATE.fallback("bias_shape")
        return _stock_block(Q, K, V, B, G, c)
    Bb = B.reshape(nb, I_, I_, H_)
    dt = torch.get_autocast_dtype("cuda") if torch.is_autocast_enabled() else Vb.dtype
    if dt not in (torch.bfloat16, torch.float16):
        dt = Vb.dtype
    scale = 1.0 / math.sqrt(c)
    dk = sys.modules[KERNEL]
    out = None
    bias_h = None
    for i in range(n):
        q = Qb[i].to(dt).permute(1, 0, 2)
        k = Kb[i].to(dt).permute(1, 0, 2)
        v = Vb[i].to(dt).permute(1, 0, 2)
        if bias_h is None or nb != 1:
            bm = Bb[0 if nb == 1 else i].permute(2, 0, 1)
            bias_h = bm.to(dt).contiguous()
        o = dk.flash_bias_attn(q, k, v, bias=bias_h, out_dtype=dt, scale=scale)
        g = Gb[i] * o.view(I_, H_, D_)
        if out is None:
            out = torch.empty((n, I_, H_ * D_), dtype=g.dtype, device=g.device)
        out[i] = g.flatten(start_dim=-2)
    return out.reshape(*lead, I_, H_ * D_) if lead else out[0]


def enable(kernel_file: Optional[str] = None) -> dict:
    """Patch `AttentionPairBiasDiffusion.forward` to call :func:`attn`.

    Requires `fpf_rf3_adapter` to be imported, with its `dattn` optimization off.
    """
    global GATE
    import importlib
    import inspect
    import textwrap

    if STATE["on"]:
        return describe()
    adp = sys.modules.get(ADAPTER)
    if adp is None or not hasattr(adp, "_DATTN_BLOCK") or not hasattr(adp, "_ORIG"):
        raise DtkRefused(
            f"{ADAPTER} is not imported (or is missing _DATTN_BLOCK/_ORIG): dtk must be installed through the "
            "FPF adapter after apply_arm"
        )
    if (getattr(adp, "DATTN", None) or {}).get("on"):
        raise DtkRefused("dtk and dattn cannot both be enabled (they replace the same attention block)")
    STATE["bias"] = BIAS_LAYOUT
    GATE = make_gate()
    try:
        dk = importlib.import_module(KERNEL)
    except Exception as e:
        raise DtkRefused(f"{KERNEL} not importable: {type(e).__name__}: {e}") from e
    STATE["impl"] = getattr(dk, "__file__", None)
    if kernel_file and STATE["impl"] and os.path.realpath(STATE["impl"]) != os.path.realpath(kernel_file):
        raise DtkRefused(f"{KERNEL} is loaded from {STATE['impl']}, expected the opt_core copy {kernel_file}")
    import rf3.model.layers.af3_diffusion_transformer as DT
    from foundry.training.checkpoint import activation_checkpointing

    cls = DT.AttentionPairBiasDiffusion
    # Share the saved upstream forward with the adapter's `dattn` optimization.
    orig = adp._ORIG.setdefault("dattn_forward", cls.forward)
    inner = getattr(orig, "__wrapped__", None)
    if inner is None and getattr(orig, "__closure__", None):
        for cell in orig.__closure__:
            try:
                if inspect.isfunction(cell.cell_contents) and cell.cell_contents.__name__ == "forward":
                    inner = cell.cell_contents
                    break
            except ValueError:
                pass
    inner = inner or orig
    src = textwrap.dedent(inspect.getsource(inner))
    src = "\n".join(ln for ln in src.splitlines() if not ln.strip().startswith("@"))
    blk = textwrap.dedent(adp._DATTN_BLOCK)
    blk8 = "\n".join(("        " + ln if ln else ln) for ln in blk.splitlines()) + "\n"
    new8 = "\n".join(("        " + ln if ln else ln) for ln in textwrap.dedent(_NEW).splitlines()) + "\n"
    if blk8 not in src:
        raise DtkRefused(
            f"the original attention block ({ADAPTER}._DATTN_BLOCK) was not found in {cls.__name__}.forward "
            f"({inspect.getsourcefile(inner)}): the installed rf3 version is not supported"
        )
    ns = dict(DT.__dict__)
    ns["_rf3opt_dtk_attn"] = attn
    exec(compile(src.replace(blk8, new8), f"<rosettafold3_opt.dtk:{inspect.getsourcefile(inner)}>", "exec"), ns)  # noqa: S102
    cls.forward = activation_checkpointing(ns["forward"])
    STATE["on"] = True
    return describe()


def decline(conflict: str, reason: str) -> dict:
    """Record why the optimization stays off, without installing it."""
    STATE["conflict"] = str(conflict)
    STATE["conflict_reason"] = str(reason)
    return describe()


def problems() -> list:
    """Return any problems, such as fallbacks or an installed patch that never ran."""
    if not STATE["on"] or GATE is None:
        return []
    out = GATE.problems(allow_fallback=False)
    c = GATE.census()
    if c["calls"] == 0:
        out.append(
            "no AttentionPairBiasDiffusion call reached dtk in this process (the rewrite is installed but never ran)"
        )
    return out


def describe() -> dict:
    census = GATE.census() if GATE is not None else None
    if not STATE["on"] and STATE["conflict"]:
        return {
            "on": False,
            "impl": None,
            "origin": "core",
            "bias": None,
            "min_tokens": None,
            "census": None,
            "conflict": STATE["conflict"],
            "ok": True,
            "reason": f"off:conflict:{STATE['conflict']}: {STATE['conflict_reason']}",
        }
    bad = problems()
    return {
        "on": STATE["on"],
        "impl": STATE["impl"],
        "origin": "core",
        "bias": STATE["bias"],
        "min_tokens": (GATE.min_tokens if GATE is not None else None),
        "census": census,
        "ok": STATE["on"] and not bad,
        "reason": ("; ".join(bad) if bad else (None if STATE["on"] else "not installed")),
    }


def lever_evidence() -> list:
    pairs = [("impl", STATE["impl"]), ("origin", "core"), ("bias", STATE["bias"])]
    if GATE is not None:
        pairs += GATE.lever_evidence()
    return pairs
