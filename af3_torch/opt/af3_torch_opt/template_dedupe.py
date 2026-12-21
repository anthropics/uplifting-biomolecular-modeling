"""Evaluate each distinct template slot once in the template embedder.

Slots with identical features are embedded once and added once per slot in upstream's order, so
outputs match upstream bitwise. The code mirrors `xfold/nn/template.py` `TemplateEmbedding.forward`
in the kit's copy of xfold.
"""

from __future__ import annotations

import dataclasses
import types

COUNTS = {"calls": 0, "slots": 0, "evaluated": 0, "scans": 0}
_MEMO = {"key": None, "reps": None}
# Index tables that upstream copies to the device on every slot evaluation.
TABLES = ("RESTYPE_RIGIDGROUP_DENSE_ATOM_IDX", "RESTYPE_PSEUDOBETA_INDEX")
TABLES_MODULE = "xfold.protein_data_processing"


def take() -> dict:
    out = dict(COUNTS)
    for k in COUNTS:
        COUNTS[k] = 0
    begin_item()
    return out


def begin_item() -> None:
    """Clear the cached duplicate-template map, which is keyed by tensor addresses.

    Call before each new input.
    """
    _MEMO["key"] = None
    _MEMO["reps"] = None


def _slot_key(fields, num_templates: int):
    return (int(num_templates),) + tuple(
        (k, v.data_ptr(), tuple(v.shape), str(v.dtype), str(v.device)) for k, v in fields
    )


def _slot_fields(templates):
    import torch

    if dataclasses.is_dataclass(templates):
        items = [(f.name, getattr(templates, f.name)) for f in dataclasses.fields(templates)]
    else:
        items = sorted(vars(templates).items())
    return [(k, v) for k, v in items if torch.is_tensor(v)]


def distinct_slots(templates, num_templates: int):
    """Map each template slot to the first slot with identical features."""
    import torch

    fields = _slot_fields(templates)
    key = _slot_key(fields, num_templates)
    if _MEMO["key"] == key and _MEMO["reps"] is not None:
        return list(_MEMO["reps"])
    reps = []
    for t in range(num_templates):
        r = t
        for u in sorted(set(reps)):
            if all(torch.equal(v[t], v[u]) for _, v in fields):
                r = u
                break
        reps.append(r)
    COUNTS["scans"] += 1
    _MEMO["key"] = key
    _MEMO["reps"] = tuple(reps)
    return reps


def place_tables(model) -> dict:
    import importlib
    import torch

    dev = None
    params = getattr(model, "parameters", None)
    if callable(params):
        for prm in params():
            dev = prm.device
            break
    if dev is None or dev.type != "cuda":
        return {"tables": [], "device": None if dev is None else str(dev)}
    mod = importlib.import_module(TABLES_MODULE)
    placed = []
    for name in TABLES:
        t = getattr(mod, name, None)
        if not torch.is_tensor(t):
            raise RuntimeError(
                f"template_dedupe: {TABLES_MODULE}.{name} is not a tensor. xfold's code may have been modified."
            )
        if t.device != dev:
            setattr(mod, name, t.to(device=dev))
            placed.append(name)
    return {"tables": placed, "device": str(dev)}


def forward(self, query_embedding, templates, padding_mask_2d, multichain_mask_2d):
    import torch

    num_templates = templates.aatype.shape[0]
    num_res, _, _ = query_embedding.shape

    summed_template_embeddings = query_embedding.new_zeros(
        num_res, num_res, self.num_channels)

    reps = distinct_slots(templates, num_templates)
    evaluated = {}
    for template_idx in range(num_templates):
        r = reps[template_idx]
        if r not in evaluated:
            evaluated[r] = self.single_template_embedding(
                query_embedding, templates[r], padding_mask_2d, multichain_mask_2d
            )
        template_embedding = evaluated[r]

        summed_template_embeddings += template_embedding

    COUNTS["calls"] += 1
    COUNTS["slots"] += int(num_templates)
    COUNTS["evaluated"] += len(evaluated)

    embedding = summed_template_embeddings / (1e-7 + num_templates)

    embedding = torch.relu(embedding)

    embedding = self.output_linear(embedding)

    return embedding


def install(model) -> dict:
    """Patch the template embedder and move xfold's index tables onto the model's GPU, if any."""
    te = model.evoformer.template_embedding
    if getattr(te, "_template_dedupe", False):
        return {"installed": True, "already": True, "tables": [], "device": None}
    for name in ("single_template_embedding", "output_linear", "num_channels"):
        if not hasattr(te, name):
            raise RuntimeError(
                f"template_dedupe: {type(te).__name__} has no {name!r}. xfold's code may have been modified."
            )
    placed = place_tables(model)
    te.forward = types.MethodType(forward, te)
    te._template_dedupe = True
    begin_item()
    return {"installed": True, "already": False, **placed}
