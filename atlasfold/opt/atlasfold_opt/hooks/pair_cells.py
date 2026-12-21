"""Check and enable opt_core's fused pair kernels for AtlasFold (c_z = 128, 4 heads of dim 32)."""

from typing import Dict, List, Optional, Sequence, Tuple

TRUNK_C, TRUNK_H, TRUNK_D, TRUNK_N = 128, 4, 32, 4  # c_z, attention heads, head dim, transition factor.
MIN_TOKENS = 512  # Below this, the fused block is slower than upstream.
IMPL, CORE, LN = "fpf", "default", "fused"

# Fused kernel stages and shapes that each optimization needs.
PIECES: Dict[str, List[Tuple[str, str, Tuple[int, ...]]]] = {
    "triatt_block": [(IMPL, "prologue", (TRUNK_C, TRUNK_H, TRUNK_D)), (IMPL, "epilogue", (TRUNK_C, TRUNK_H, TRUNK_D))],
    "pair_transition": [(IMPL, "transition", (TRUNK_C, TRUNK_N * TRUNK_C))],
    "triatt_block_exact": [
        (IMPL, "prologue", (TRUNK_C, TRUNK_H, TRUNK_D)),
        (IMPL, "epilogue", (TRUNK_C, TRUNK_H, TRUNK_D)),
    ],
}
KERNELS: Dict[str, Tuple[str, ...]] = {  # Kernel imports that `route` redirects for each optimization.
    "triatt_block": ("fpf_triatt_pro", "fpf_triatt_epi", "flash_triattn"),
    "pair_transition": ("fpf_transition",),
    "triatt_block_exact": ("fpf_triatt_pro", "fpf_triatt_epi"),
}
_CORE_PICKER: List = [None]


def set_core_picker(picker) -> None:
    _CORE_PICKER[0] = picker


def core_pick(module, z4, ending: bool) -> str:
    p = _CORE_PICKER[0]
    if p is None:
        return CORE
    try:
        return p.pick(module, z4, ending)
    except Exception:  # noqa: BLE001
        return CORE


def core_result(core: str, outcome: str, word: Optional[str], shape: str) -> None:
    p = _CORE_PICKER[0]
    if p is not None and core != CORE:
        try:
            p.result(core, outcome, word, shape)
        except Exception:  # noqa: BLE001
            pass


SHAPE_WORD = {
    "triatt_block": f"c_z={TRUNK_C},H={TRUNK_H}",
    "pair_transition": f"c_z={TRUNK_C},n={TRUNK_N}",
    "triatt_block_exact": f"c_z={TRUNK_C},H={TRUNK_H}",
}


def route(lever: str) -> None:
    """Redirect the optimization's kernel imports to opt_core's copies, where available.

    Call this before the kernels are first imported.
    """
    try:
        from opt_core import kernels as _K
    except Exception:  # noqa: BLE001
        return
    for name in KERNELS[lever]:
        try:
            if name in _K.names():
                _K.route(name)
        except Exception:  # noqa: BLE001
            pass


def verdict(lever: str, device=None, stack: Optional[Tuple[str, str]] = None) -> dict:
    """Report whether opt_core's fused kernels can run the optimization on this GPU."""
    from opt_core.attn import pair_fused as PF

    if stack is None:
        import torch

        if not torch.cuda.is_available():
            return {"served": None, "cells": None, "cell_rows": None, "settings": None, "reason": "no_cuda_device"}
        device = device if device is not None else torch.device("cuda", torch.cuda.current_device())
    ds = PF.preflight(PIECES[lever], device, stack=stack)
    refused = [d for d in ds if not d.served]
    if refused:
        return {"served": False, "cells": None, "cell_rows": None, "settings": None, "reason": refused[0].reason}
    safe = [d for d in ds if d.safe]
    if safe:
        return {
            "served": True,
            "cells": "safe",
            "cell_rows": None,
            "settings": safe[0].word(SHAPE_WORD[lever]),
            "reason": "",
        }
    keys = "+".join(sorted({d.served_by for d in ds}))
    rows = "+".join(str(d.row.get("id", "?")) for d in ds)
    return {"served": True, "cells": keys, "cell_rows": rows, "settings": None, "reason": ""}


def epilogue_word(PF=None) -> str:
    """Summarize which implementation ran the fused epilogue in this process."""
    if PF is None:
        from opt_core.attn import pair_fused as PF
    served = getattr(PF, "SERVED_PIECES", None) or {}
    n = 0
    whys = []
    for tag, count in served.items():
        if str(tag).startswith("epilogue=fpf>lnl(off:"):
            n += int(count)
            why = str(tag)[len("epilogue=fpf>lnl(off:") :].split(")", 1)[0]
            if why and why not in whys:
                whys.append(why)
    if n == 0:
        return "fpf"
    return "cell:off(%s)>lnl:%d" % ("+".join(whys) or "not-measured", n)


def set_piece_words(ledger, PF=None) -> None:
    try:
        ledger.set("epilogue", epilogue_word(PF))
    except Exception as e:  # noqa: BLE001
        ledger.set("epilogue", f"unknown:{type(e).__name__}")


def record(ledger, v: dict) -> None:
    ledger.set("cells", v["cells"] if v.get("served") else "none")
    if v.get("cell_rows"):
        ledger.set("cell_rows", v["cell_rows"])
    if v.get("settings"):
        ledger.set("settings", v["settings"])


def expected(reason: str, words: Sequence[str]) -> bool:
    """Return whether a fallback reason matches or starts with one of `words`."""
    return any(reason == w or reason.startswith(w) for w in words)


def gate_for(ledger, words: Sequence[str]):
    """Return a check that fails on kernel errors or unexpected fallbacks."""

    def gate():
        from opt_core.gates import Gate

        f = ledger.fields()
        if f["errors"]:
            return ledger.gate(require_served=False)
        unexp = {r: n for r, n in f["fallback_by"].items() if not expected(r, words)}
        if unexp:
            from opt_core.report import kv

            return Gate(
                name=ledger.name,
                ok=False,
                reason="unexpected fallback: " + kv(fallback_by=dict(sorted(unexp.items()))),
                details=f,
                words=tuple(f["words"]),
            )
        return Gate(name=ledger.name, ok=True, details=f, words=tuple(f["words"]))

    return gate
