"""Optional determinism patches for ESMFold2, enabled with `--det 1` in any mode.

Replaces `scatter_atom_to_token`, which uses atomics, with a deterministic segment mean, makes the
flash-attn backward deterministic, and disables xformers in ESM-C.

Repeats within one process are bitwise identical, but autotuned kernel choices can differ
between processes.
"""

import functools
from typing import Dict, Optional

LEVELS = (0, 1)
DET_ATTN = "flash_det"
LEVEL_WHAT = {
    0: "off",
    1: (
        'deterministic scatter_atom_to_token (segment mean), deterministic flash-attn instead of xformers '
        '(det_attn=flash_det), and deterministic, unpadded Inductor kernels (TORCHINDUCTOR_SHAPE_PADDING=0, '
        'TORCHINDUCTOR_DETERMINISTIC=1)'
    ),
}
FLASH_CALLABLES = {
    "transformers.models.esmfold2.modeling_esmfold2_common": ("flash_attn_func", "flash_attn_varlen_func"),
    "transformers.models.esmc.modeling_esmc": ("flash_attn_func", "flash_attn_varlen_qkvpacked_func"),
}
FLASH_FLAGS = {
    "transformers.models.esmfold2.modeling_esmfold2_common": "FLASH_ATTN_AVAILABLE",
    "transformers.models.esmc.modeling_esmc": "_flash_attn_available",
}
# ESM-C flag set to False to avoid xformers' nondeterministic flash backward.
XFORMERS_FLAG = ("transformers.models.esmc.modeling_esmc", "_xformers_available")
FUNCTION_TEXT = '''def det_scatter_atom_to_token(atom_features, atom_to_token_idx, n_tokens, atom_mask=None):
    oh = torch.nn.functional.one_hot(atom_to_token_idx.long(), n_tokens).to(atom_features.dtype)
    if atom_mask is not None: oh = oh * atom_mask.unsqueeze(-1).to(oh.dtype)
    summed = torch.einsum("...at,...ad->...td", oh, atom_features); cnt = oh.sum(-2).clamp(min=1).unsqueeze(-1)
    return summed / cnt
'''


def level(value) -> int:
    lv = int(value or 0)
    if lv not in LEVELS:
        raise ValueError(f'--det must be one of {LEVELS} (got {value!r}): 0 = off, 1 = deterministic')
    return lv


def make_det_scatter(torch):
    """Compile `FUNCTION_TEXT` into a function bound to the given torch module."""
    ns: Dict[str, object] = {"torch": torch}
    exec(FUNCTION_TEXT, ns)
    return ns["det_scatter_atom_to_token"]


def apply_attn(modules: Optional[Dict[str, object]] = None) -> dict:
    import importlib

    rebound, flags = [], {}
    for modname, names in FLASH_CALLABLES.items():
        mod = modules.get(modname) if modules is not None else importlib.import_module(modname)
        if mod is None:
            continue
        flag = FLASH_FLAGS[modname]
        if (modname, XFORMERS_FLAG[1]) == XFORMERS_FLAG and getattr(mod, XFORMERS_FLAG[1], False):
            setattr(mod, XFORMERS_FLAG[1], False)
            rebound.append(f"{modname}.{XFORMERS_FLAG[1]}=False")
        if modname == XFORMERS_FLAG[0]:
            flags[f"{modname}.{XFORMERS_FLAG[1]}"] = bool(getattr(mod, XFORMERS_FLAG[1], False))
        for n in names:
            fn = getattr(mod, n, None)
            if fn is None or (isinstance(fn, functools.partial) and fn.keywords.get("deterministic") is True):
                continue
            setattr(mod, n, functools.partial(fn, deterministic=True))
            rebound.append(f"{modname}.{n}")
        flags[f"{modname}.{flag}"] = bool(getattr(mod, flag, False))
    return {"det_attn": DET_ATTN, "rebound": rebound, "flags": flags}


def apply(lv: int) -> dict:
    """At level 1, patch the scatter and attention for determinism and return what was rebound."""
    if level(lv) < 1:
        return {}
    import torch
    from transformers.models.esmfold2 import modeling_esmfold2_common as C, modeling_esmfold2_experimental as E

    orig = C.scatter_atom_to_token
    det = make_det_scatter(torch)
    C.scatter_atom_to_token = det
    rebound = []
    for mod in (C, E):
        for name in dir(mod):
            o = getattr(mod, name)
            if (
                getattr(o, "__module__", "")
                and hasattr(o, "__globals__")
                and o.__globals__.get("scatter_atom_to_token") is orig
            ):
                o.__globals__["scatter_atom_to_token"] = det
                rebound.append(f"{mod.__name__}.{name}")
    attn = apply_attn()
    return {
        "scatter_atom_to_token": "segment-mean (det.FUNCTION_TEXT)",
        "rebound_in": rebound,
        "det_attn": attn["det_attn"],
        "det_attn_rebound": attn["rebound"],
        "det_attn_flags": attn["flags"],
    }
