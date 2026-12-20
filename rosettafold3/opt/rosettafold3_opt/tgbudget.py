"""Token limit for replaying RF3's pairformer stack as a CUDA graph.

The stack runs eagerly above the limit, or when its graph may not fit in GPU memory. Each graph
keeps a memory pool that grows with the pair tensor.
"""

import sys
from collections import Counter

from .swaps import Swaps

MAX_I = 1000
MAX_I_FAST = 300
BUDGETS = {"stock": MAX_I, "fast": MAX_I_FAST}
CARD_BUDGETS = {(8, 0): {"fast": 0}}  # Use no CUDA graph with the fast trunk kernels on compute capability 8.0.
STATE = {"on": False, "max_i": None, "reason": None, "card": None}
CENSUS = Counter()


class TgBudgetRefused(RuntimeError):
    """Raised when the CUDA-graphed `Recycler.forward` is not installed."""


def compute_capability():
    try:
        import torch

        if torch.cuda.is_available():
            return tuple(int(x) for x in torch.cuda.get_device_capability())
    except Exception:
        pass
    return None


def budget_for(adapter, cc="probe") -> int:
    """Return the token budget for the adapter's trimul mode and GPU."""
    try:
        mode = (adapter.describe() or {}).get("mode")
    except Exception:
        mode = None
    cc = compute_capability() if cc == "probe" else (tuple(cc) if cc else None)
    card = CARD_BUDGETS.get(cc) or {}
    if mode in card:
        STATE["card"] = "cc%d.%d:%s:max_i=%d" % (cc[0], cc[1], mode, card[mode])
        return int(card[mode])
    STATE["card"] = None
    return BUDGETS.get(mode, MAX_I)


SAMPLES = Swaps()


@SAMPLES("rf3.model.RF3", "RF3WithConfidence.forward")
def _count_samples(stock, self, input, *args, **kwargs):
    STATE["samples"] = len(input["t"])
    graphs, f = getattr(sys.modules.get("fpf_rf3_adapter"), "TG", {}).get("graphs"), input["f"]
    if graphs and _lacks_room(len(f["asym_id"]), f["asym_id"], f):
        graphs.clear()  # Free graphs captured for earlier inputs to release GPU memory.
    return stock(self, input, *args, **kwargs)


def _bytes_needed(tokens: int, atoms: int) -> int:
    """Estimate a prediction's GPU memory in bytes.

    The terms are the weights and MSA, the graph, and the larger of the sampler and the confidence head.
    """
    return (7 << 30) + 4000 * tokens**2 + max(130 * atoms**2, 1500 * STATE.get("samples", 5) * tokens**2)


def _lacks_room(n: int, pairs, f) -> bool:
    """Return whether the graph may not fit in GPU memory."""
    if n <= 450 or not pairs.is_cuda:
        return False
    from torch import cuda

    available = cuda.mem_get_info(pairs.device)[0] + cuda.memory_reserved(pairs.device)
    return _bytes_needed(n, len(f.get("atom_to_token_map", ()))) > available


def enable(adapter, max_i: int = None) -> dict:
    """Wrap `Recycler.forward` to use the graph only up to `max_i` tokens."""
    import rf3.model.RF3_structure as RS

    max_i = budget_for(adapter) if max_i is None else int(max_i)
    graph_forward = RS.Recycler.forward
    eager_forward = (getattr(adapter, "_ORIG", {}) or {}).get("rec_forward")
    if eager_forward is None or graph_forward is eager_forward:
        raise TgBudgetRefused(
            "the trunk CUDA graph optimization is not installed on Recycler.forward (the configuration does not "
            "include tg, or apply_arm did not run)"
        )

    def forward(self, f, S_inputs_I, S_init_I, Z_init_II, S_I, Z_II):
        n = int(Z_II.shape[-2])
        if n > max_i or _lacks_room(n, Z_II, f):
            CENSUS[f"skipped:{n}"] += 1
            return eager_forward(self, f, S_inputs_I, S_init_I, Z_init_II, S_I, Z_II)
        CENSUS[f"graphed:{n}"] += 1
        return graph_forward(self, f, S_inputs_I, S_init_I, Z_init_II, S_I, Z_II)

    forward.__name__ = "recycler_forward_tg_budget"
    forward.__wrapped_graph__ = graph_forward
    RS.Recycler.forward = forward
    STATE.update({"on": True, "max_i": max_i, "reason": None})
    return describe()


def census() -> dict:
    c = dict(CENSUS)
    return {
        "graphed": sum(v for k, v in c.items() if k.startswith("graphed:")),
        "skipped": sum(v for k, v in c.items() if k.startswith("skipped:")),
        "by_key": c,
    }


def describe() -> dict:
    return {
        "on": STATE["on"],
        "max_i": STATE["max_i"],
        "card": STATE.get("card"),
        "rule": (
            "tg:budget (when I > max_i, Recycler.forward runs without the CUDA graph and the "
            "call is counted as skipped)"
        ),
        "census": census() if STATE["on"] else None,
        "reason": STATE["reason"],
    }


def lever_evidence() -> list:
    c = census()
    return [("budget_max_i", STATE["max_i"]), ("graphed", c["graphed"]), ("skipped", c["skipped"])]
