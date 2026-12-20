"""Embed identical template slots once in OpenDDE's `TemplateEmbedder.forward`.

Follows the method (`opendde/model/modules/pairformer.py:2135-2193`, OpenDDE 1.1.1)
`TemplateEmbedder.forward`. Padding and dummy template slots are often bit-identical, so slots with
equal features share one pair-stack evaluation. Then upstream's accumulation loop runs VERBATIM over
all T slots, keeping the addends and their order, so the output matches upstream's bit for bit. Slot
groups are cached across recycles to avoid a device sync each recycle.

Every other statement is upstream's method body, restated.
"""

from __future__ import annotations

import sys

TARGET = "opendde.model.modules.pairformer"
CLASS, METHOD = "TemplateEmbedder", "forward"
TAG = "opendde-opt"
SLOT_KEYS = (
    "template_aatype",
    "template_distogram",
    "template_pseudo_beta_mask",
    "template_unit_vector",
    "template_backbone_frame_mask",
)
STATS = {
    "installed": False,
    "armed": False,
    "calls": 0,
    "slots": 0,
    "distinct": 0,
    "saved": 0,
    "decisions": 0,
    "memo_hits": 0,
    "bypass": 0,
    "bypass_reasons": {},
}
_MEMO = {"refs": None, "versions": None, "rep": None}


class ActivationError(RuntimeError):
    """Raised when `TemplateEmbedder.forward` cannot be patched."""


def _bypass(reason: str) -> None:
    STATS["bypass"] += 1
    STATS["bypass_reasons"][reason] = STATS["bypass_reasons"].get(reason, 0) + 1


def slot_classes(feats: dict, n_slots: int, equal) -> list:
    """Return `rep`, where `rep[t]` is the first slot whose features equal slot t's."""
    rep = []
    for t in range(n_slots):
        r = t
        for s in range(t):
            if rep[s] != s:
                continue
            if all(equal(feats[k][t], feats[k][s]) for k in SLOT_KEYS):
                r = s
                break
        rep.append(r)
    return rep


def slot_classes_device(feats: dict, n_slots: int, torch) -> list:
    """Compute `slot_classes` on the device with a single host transfer."""
    if n_slots <= 1:
        return list(range(n_slots))
    pairs = [(s_, t) for t in range(n_slots) for s_ in range(t)]
    flags = torch.stack(
        [torch.stack([(feats[k][t] == feats[k][s_]).all() for k in SLOT_KEYS]).all() for (s_, t) in pairs]
    )
    same = dict(zip(pairs, flags.tolist()))
    return slot_classes(
        {k: list(range(n_slots)) for k in SLOT_KEYS}, n_slots, lambda t_, s__: same[(min(t_, s__), max(t_, s__))]
    )


def _memo_lookup(feats: dict):
    """Return the cached `rep` if the slot tensors are unchanged, else None."""
    refs, vers = _MEMO["refs"], _MEMO["versions"]
    if refs is None:
        return None
    for k, r, v in zip(SLOT_KEYS, refs, vers):
        t = feats.get(k)
        if r() is not t or getattr(t, "_version", None) != v:
            return None
    return _MEMO["rep"]


def _memo_store(feats: dict, rep: list) -> None:
    import weakref

    try:
        _MEMO["refs"] = tuple(weakref.ref(feats[k]) for k in SLOT_KEYS)
        _MEMO["versions"] = tuple(getattr(feats[k], "_version", None) for k in SLOT_KEYS)
        _MEMO["rep"] = list(rep)
    # Skip the cache for inference tensors (no `_version`) and objects without weakref support.
    except (TypeError, RuntimeError):
        _MEMO["refs"] = _MEMO["versions"] = _MEMO["rep"] = None


def classes_for(feats: dict, n_slots: int, torch) -> list:
    rep = _memo_lookup(feats)
    if rep is not None and len(rep) == n_slots:
        STATS["memo_hits"] += 1
        return rep
    rep = slot_classes_device(feats, n_slots, torch)
    STATS["decisions"] += 1
    _memo_store(feats, rep)
    return rep


def make_wrapper(orig):
    """Wrap `orig` so that identical template slots are embedded once."""
    import torch

    def forward(
        self,
        input_feature_dict,
        z,
        pair_mask=None,
        triangle_attention="torch",
        triangle_multiplicative="torch",
        inplace_safe=False,
        chunk_size=None,
    ):
        if "template_aatype" not in input_feature_dict or getattr(self, "n_blocks", 0) < 1:
            _bypass("no_templates_or_zero_blocks")
            return orig(
                self,
                input_feature_dict,
                z,
                pair_mask=pair_mask,
                triangle_attention=triangle_attention,
                triangle_multiplicative=triangle_multiplicative,
                inplace_safe=inplace_safe,
                chunk_size=chunk_size,
            )
        if torch.is_grad_enabled() or not torch.is_tensor(z) or z.dim() != 3:
            _bypass("grad_enabled" if torch.is_grad_enabled() else "pair_not_NxNxc")
            return orig(
                self,
                input_feature_dict,
                z,
                pair_mask=pair_mask,
                triangle_attention=triangle_attention,
                triangle_multiplicative=triangle_multiplicative,
                inplace_safe=inplace_safe,
                chunk_size=chunk_size,
            )
        num_templates = input_feature_dict["template_aatype"].shape[0]
        for k in SLOT_KEYS:
            t = input_feature_dict.get(k)
            if not torch.is_tensor(t) or t.dim() < 1 or t.shape[0] != num_templates:
                _bypass(f"slot_key_unreadable:{k}")
                return orig(
                    self,
                    input_feature_dict,
                    z,
                    pair_mask=pair_mask,
                    triangle_attention=triangle_attention,
                    triangle_multiplicative=triangle_multiplicative,
                    inplace_safe=inplace_safe,
                    chunk_size=chunk_size,
                )
        # Repeats upstream's code (pairformer.py:2164-2193), with the slot loop deduplicated.
        asym_id = input_feature_dict["asym_id"]
        multichain_mask = (asym_id[:, None] == asym_id[None, :]).to(z.dtype)
        num_residues = z.shape[0]
        query_num_channels = z.shape[-1]
        if pair_mask is None:
            pair_mask = z.new_ones(z.shape[:-1])
        z = self.layernorm_z(z)
        rep = classes_for(input_feature_dict, num_templates, torch)
        v_of = {}
        for template_id in range(num_templates):
            if rep[template_id] == template_id:
                v_of[template_id] = self.single_template_forward(
                    template_id=template_id,
                    input_feature_dict=input_feature_dict,
                    z=z,
                    pair_mask=pair_mask,
                    multichain_mask=multichain_mask,
                    triangle_attention=triangle_attention,
                    triangle_multiplicative=triangle_multiplicative,
                    inplace_safe=inplace_safe,
                    chunk_size=chunk_size,
                )
        u = 0
        for template_id in range(num_templates):
            u = u + v_of[rep[template_id]]
        u = u / (1e-7 + num_templates)
        u = self.linear_no_bias_u(self.relu(u))
        assert u.shape == (num_residues, num_residues, query_num_channels)
        distinct = len(v_of)
        STATS["calls"] += 1
        STATS["slots"] += int(num_templates)
        STATS["distinct"] += distinct
        STATS["saved"] += int(num_templates) - distinct
        return u

    forward._tmpl_dedup = True
    forward._orig = orig
    return forward


def _sync() -> None:
    p = STATS.get("patch")
    if p is not None:
        STATS["installed"], STATS["armed"] = p.state == "installed", p.state == "armed"


def install() -> None:
    """Patch `TemplateEmbedder.forward` now, or when its module is imported."""
    _sync()
    if STATS["installed"] or STATS["armed"]:
        return
    from opt_core import autoload

    try:
        STATS["patch"] = autoload.patch_attr_at_import(
            TARGET, f"{CLASS}.{METHOD}", make_wrapper, tag=TAG, name="tmpl_dedup"
        )
    except autoload.PatchError as e:
        raise ActivationError(str(e)) from None
    _sync()


def _reset() -> None:
    patch = STATS.get("patch")
    if patch is not None:
        for undo in (getattr(patch, "disarm", None), getattr(patch, "restore", None)):
            try:
                undo and undo()
            except Exception:  # noqa: BLE001
                pass
    try:
        from opt_core import autoload

        autoload._PATCHES.pop((TARGET, f"{CLASS}.{METHOD}"), None)
    except Exception:  # noqa: BLE001
        pass
    STATS["patch"] = None
    for k in ("calls", "slots", "distinct", "saved", "decisions", "memo_hits", "bypass"):
        STATS[k] = 0
    STATS["bypass_reasons"].clear()
    STATS["installed"] = STATS["armed"] = False
    _MEMO.update(refs=None, versions=None, rep=None)


def kit_stats() -> dict:
    _sync()
    return {k: (dict(v) if isinstance(v, dict) else v) for k, v in STATS.items() if k != "patch"}


def fallbacks(planned) -> list:
    if "tmpl_dedup" not in (planned or ()):
        return []
    _sync()
    out = []
    m = sys.modules.get(TARGET)
    if m is not None and not STATS["installed"]:
        out.append("tmpl_dedup: the pairformer module is imported but TemplateEmbedder.forward is not wrapped")
    elif m is not None:
        f = getattr(getattr(m, CLASS, None), METHOD, None)
        if f is not None and not getattr(f, "_tmpl_dedup", False):
            out.append(
                "tmpl_dedup: TemplateEmbedder.forward was replaced by another module after the "
                "optimization was installed"
            )
    return out
