"""Run RoseTTAFold3's Transition layers through opt_core's transition dispatcher in `exact` mode."""

import sys
import threading
from typing import Dict, Optional, Tuple

from . import _core

KERNELS = ("fpf_transition", "fpf_glue_v2")
WORD = "exact"
PROVIDER = "opt_core.kernels.transition"
STATE = {
    "on": False,
    "impl": None,
    "serve": (),
    "routes": {},
    "rows": {},
    "error": None,
    "cells_sha256": None,
    "reason": None,
    "cc": None,
    "stack": None,
}
CPU_PROCESS = "no CUDA device in this process (a CPU helper process of a GPU run)"
CENSUS: Dict[str, int] = {}
_LOCK = threading.Lock()
_PREV = {}
_DECISIONS: Dict[tuple, tuple] = {}


class XtrRefused(RuntimeError):
    """Raised when the optimization cannot be enabled in this process."""


def _count(key: str) -> None:
    with _LOCK:
        CENSUS[key] = CENSUS.get(key, 0) + 1


def _key(C: int, HID: int) -> str:
    return f"{C}x{HID}"


def _word(text: str) -> str:
    return str(text).split(" ")[0].replace(",", ";").replace("=", "~")[:96]


def family_of(TR, shape, C: int, HID: int) -> str:
    """Return the kernel family, 'pair' or 'single', for one call's input shape."""
    shape = tuple(int(d) for d in shape)
    square = len(shape) >= 3 and shape[-3] == shape[-2]
    if not square and TR.cell_word(int(C), int(HID), "single") is not None:
        return "single"
    return "pair"


def decide(
    TR, C: int, HID: int, n_tokens: int, rows: int, cc: str, stack: Optional[str], family: str = "pair"
) -> Tuple[bool, str, Optional[str]]:
    """Return (use_kernel, counter_key, kernel_name) for a call shape, memoized."""
    memo = (C, HID, int(n_tokens), int(rows), cc, stack, family)
    hit = _DECISIONS.get(memo)
    if hit is not None:
        return hit
    key = _key(C, HID)
    try:
        sel = TR.select(
            WORD,
            c=C,
            hidden=HID,
            n_tokens=int(n_tokens),
            dtype="bf16",
            direction="fwd",
            timing="eager",
            family=family,
            residual=False,
            cc=cc,
            stack=stack,
            rows_count=int(rows),
            ln_given=True,
        )
    except TR.Refusal as e:
        out = (False, f"route:{key}:{_word(e)}", None)
    else:
        if sel.row in TR.STOCK_ROWS:
            out = (False, f"route:{key}:stock:{sel.row}", sel.row)
        else:
            out = (True, f"served:{key}", sel.row + ((":" + sel.variant) if sel.variant else ""))
    _DECISIONS[memo] = out
    return out


TTR_ROUTE = "route:prev:fpf_ttr"
TTR_ADAPTER = "fpf_rf3_adapter"


def ttr_keys(prev, routes=("128x512", "128x256", "64x256", "64x128")) -> Tuple[str, ...]:
    """Return the layer sizes reserved for fpf_rf3_adapter's Triton transition, if it is enabled."""
    adp = sys.modules.get(TTR_ADAPTER)
    if adp is None or getattr(prev, "__module__", None) != TTR_ADAPTER:
        return ()
    if (getattr(adp, "CFG2", None) or {}).get("transition") != "triton":
        return ()
    out = []
    for key in routes:
        try:
            C, HID = (int(x) for x in key.split("x"))
        except ValueError:
            continue
        if C in (64, 128) and HID % 128 == 0:
            out.append(key)
    return tuple(out)


def _weights(TR, m):
    c = m.__dict__.get("_rf3opt_xtr")
    if c is None:
        # Reject biases, since the packed weights would silently drop them.
        for lin in (m.linear_1, m.linear_2, m.linear_3):
            if getattr(lin, "bias", None) is not None:
                raise TR.Refusal("mapper:linear-bias", WORD, "torch_swiglu")
        c = TR.pack(
            w_o=m.linear_3.weight,
            w_a=m.linear_1.weight,
            w_b=m.linear_2.weight,
            ln_w=m.layer_norm_1.weight,
            ln_b=m.layer_norm_1.bias,
            eps=m.layer_norm_1.eps,
        )
        m.__dict__["_rf3opt_xtr"] = c
    return c


def forward(self, X):
    import torch

    C = int(self.linear_1.weight.shape[1])
    HID = int(self.linear_1.weight.shape[0])
    key = _key(C, HID)
    if key in STATE["routes"] and STATE["routes"][key] == TTR_ROUTE:
        _count("route:" + key + ":" + TTR_ROUTE)
        return _PREV["forward"](self, X)
    if not (X.is_cuda and torch.is_autocast_enabled() and torch.get_autocast_dtype("cuda") == torch.bfloat16):
        _count("route:" + key + ":no-bf16-autocast")
        return _PREV["forward"](self, X)
    TR = sys.modules[PROVIDER]
    n_tok = int(X.shape[-2]) if X.dim() >= 2 else 1
    rows = X.numel() // C
    fam = family_of(TR, X.shape, C, HID)
    serve, word, row = decide(TR, C, HID, n_tok, rows, STATE["cc"], STATE["stack"], fam)
    if not serve:
        _count(word)
        return _PREV["forward"](self, X)
    n32 = self.layer_norm_1(X)  # Upstream LayerNorm, fp32 under autocast.
    n16 = n32.to(torch.bfloat16)  # Match the bf16 cast that autocast applies before linear_1.
    if n16.stride(-1) != 1:
        n16 = n16.contiguous()
    try:
        Y, sel = TR.transition(
            n16,
            _weights(TR, self),
            word=WORD,
            residual=False,
            x_ln=n16,
            n_tokens=n_tok,
            family=fam,
            stack=STATE["stack"],
        )
    except TR.Refusal as e:  # problems() reports this fallback as a warning.
        _count("fallback:" + key + ":" + _word(e))
        return _PREV["forward"](self, X)
    _count("served:" + key)
    with _LOCK:
        STATE["rows"][key] = sel.row + ((":" + sel.variant) if sel.variant else "")
        if key not in STATE["serve"]:
            STATE["serve"] = tuple(STATE["serve"]) + (key,)
    return Y


def enable() -> dict:
    """Install the optimization on Transition once and return describe()."""
    if STATE["on"]:
        return describe()
    try:
        import torch

        TR = _core.load("kernels.transition")
    except Exception as e:
        raise XtrRefused(f"{PROVIDER} not importable: {type(e).__name__}: {e}") from e
    if not torch.cuda.is_available():
        STATE.update(on=False, reason=CPU_PROCESS)
        return describe()
    dev = torch.device("cuda", torch.cuda.current_device())
    cc = "%d.%d" % tuple(torch.cuda.get_device_capability(dev))
    try:
        stack = TR.stack_word(dev)
    except Exception:
        stack = None
    import rf3.model.layers.layer_utils as LU

    cls = LU.Transition
    _PREV["forward"] = cls.forward
    routes: Dict[str, str] = {}
    for k in ttr_keys(_PREV["forward"]):
        routes[k] = TTR_ROUTE
    cls.forward = forward
    sha = None
    try:
        PF = _core.load("attn.pair_fused")
        sha = PF.cells_sha256()
    except Exception:
        pass
    STATE.update(
        on=True,
        impl=getattr(TR, "__file__", None),
        serve=(),
        routes=routes,
        rows={},
        cells_sha256=sha,
        cc=cc,
        stack=stack,
        prev=getattr(_PREV["forward"], "__module__", "?") + "." + getattr(_PREV["forward"], "__qualname__", "?"),
    )
    return describe()


def census() -> dict:
    with _LOCK:
        c = dict(CENSUS)
    served = sum(v for k, v in c.items() if k.startswith("served:"))
    routed = sum(v for k, v in c.items() if k.startswith("route:"))
    fallback = sum(v for k, v in c.items() if k.startswith("fallback:"))
    return {"calls": served + routed + fallback, "served": served, "routed": routed, "fallback": fallback, "by_key": c}


def problems() -> list:
    """Return the reasons the optimization failed, or an empty list if none."""
    if not STATE["on"]:
        return []
    c = census()
    out = []
    if c["fallback"]:
        out.append(
            "xtr fallbacks (the transition kernel failed at launch): "
            + ", ".join(f"{k}={v}" for k, v in c["by_key"].items() if k.startswith("fallback:"))
        )
    if c["calls"] == 0:
        out.append("xtr was enabled but no Transition call reached it in this process")
    return out


def routed_by_name(c: Optional[dict] = None) -> bool:
    c = census() if c is None else c
    return bool(STATE["on"] and c.get("calls") and not c.get("served") and not c.get("fallback"))


below_floor = routed_by_name


def describe() -> dict:
    bad = problems()
    return {
        "on": STATE["on"],
        "impl": STATE["impl"],
        "origin": "core",
        "construction": f"kernels.transition(word={WORD},x_ln=given)",
        "serve": list(STATE["serve"]),
        "rows": dict(STATE.get("rows") or {}),
        "routes": STATE["routes"],
        "stack": STATE.get("stack"),
        "cells_sha256": STATE["cells_sha256"],
        "prev": STATE.get("prev"),
        **({"below_floor": True} if STATE["on"] and routed_by_name() else {}),
        "census": census() if STATE["on"] else None,
        "ok": STATE["on"] and not bad,
        "reason": ("; ".join(bad) if bad else (None if STATE["on"] else (STATE.get("reason") or "not installed"))),
    }


def lever_evidence() -> list:
    c = census()
    rows = ",".join(f"{k}:{v}" for k, v in sorted((STATE.get("rows") or {}).items()))
    return [
        ("impl", STATE["impl"]),
        ("origin", "core"),
        ("word", WORD),
        ("serve", ",".join(STATE["serve"])),
        ("rows", rows or "none"),
        ("calls", c["calls"]),
        ("served", c["served"]),
        ("routed", c["routed"]),
        ("fallback", c["fallback"]),
    ]
