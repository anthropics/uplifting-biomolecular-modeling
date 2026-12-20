"""FlashPairformer registry for patching Protenix forward methods with custom ops.

`enable_from_env` enables ops listed in FPF_OPS="name=pkg.mod:fn,...".
"""

import os, importlib, torch

_TARGETS = {
    "trimul_out": ("protenix.model.triangular.triangular", "TriangleMultiplicationOutgoing", "forward"),
    "trimul_in": ("protenix.model.triangular.triangular", "TriangleMultiplicationIncoming", "forward"),
    # Handles both starting and ending nodes.
    "triatt": ("protenix.model.triangular.triangular", "TriangleAttention", "forward"),
    # Pair, single, MSA and template transitions.
    "transition": ("protenix.model.modules.primitives", "Transition", "forward"),
    "single_attention_pb": ("protenix.model.modules.transformer", "AttentionPairBias", "forward"),
    "outer_product_mean": ("protenix.model.triangular.layers", "OuterProductMean", "forward"),
    "msa_pair_weighted_avg": ("protenix.model.modules.pairformer", "MSAPairWeightedAveraging", "forward"),
    "pairformer_block": ("protenix.model.modules.pairformer", "PairformerBlock", "forward"),
}
_ORIG = {}
STATS = {}


def targets():
    return dict(_TARGETS)


def enable(ops):
    """Patch upstream methods with callables of the form fn(module, *args, **kwargs).

    Callables must match the upstream signature and return value.
    """
    for name, fn in ops.items():
        modname, clsname, attr = _TARGETS[name]
        cls = getattr(importlib.import_module(modname), clsname)
        if (name, attr) not in _ORIG:
            _ORIG[(name, attr)] = (cls, getattr(cls, attr))
        orig = _ORIG[(name, attr)][1]

        def make(fn, orig, name):
            def f(self, *a, **kw):
                STATS[name] = STATS.get(name, 0) + 1
                return fn(self, *a, **kw)

            f._fpf_orig = orig
            return f

        setattr(cls, attr, make(fn, orig, name))
    return report()


def disable(names=None):
    for (name, attr), (cls, orig) in list(_ORIG.items()):
        if names is None or name in names:
            setattr(cls, attr, orig)
            del _ORIG[(name, attr)]


def original(name):
    """Return the method as it was before `enable`, for fallbacks."""
    modname, clsname, attr = _TARGETS[name]
    if (name, attr) in _ORIG:
        return _ORIG[(name, attr)][1]
    return getattr(getattr(importlib.import_module(modname), clsname), attr)


def report():
    return {"enabled": sorted(n for n, _ in _ORIG), "calls": dict(STATS)}


def enable_from_env():
    spec = os.environ.get("FPF_OPS", "").strip()
    if not spec:
        return None
    ops = {}
    for item in spec.split(","):
        name, target = item.split("=")
        modpath, attr = target.split(":")
        ops[name.strip()] = getattr(importlib.import_module(modpath.strip()), attr.strip())
    return enable(ops)


def dims(model):
    """Return the layer dimensions of a built Protenix model."""
    import protenix.model.modules.pairformer as PF

    out = {}
    pb = model.pairformer_stack.blocks[0]
    out["pairformer"] = {
        "n_blocks": len(model.pairformer_stack.blocks),
        "c_z": pb.tri_mul_out.c_z,
        "trimul_c_hidden": pb.tri_mul_out.c_hidden,
        "triatt_heads": pb.tri_att_start.no_heads,
        "triatt_c_hidden": pb.tri_att_start.c_hidden,
        "triatt_c_in": pb.tri_att_start.c_in,
        "pair_transition": {"c_in": pb.pair_transition.c_in, "n": pb.pair_transition.n},
        "single": None
        if pb.c_s <= 0
        else {
            "c_s": pb.c_s,
            "apb_heads": pb.attention_pair_bias.n_heads,
            "single_transition": {"c_in": pb.single_transition.c_in, "n": pb.single_transition.n},
        },
    }
    mm = model.msa_module
    mb = mm.blocks[0]
    out["msa_module"] = {
        "n_blocks": mm.n_blocks,
        "c_m": mm.c_m,
        "opm_c_hidden": mb.outer_product_mean_msa.c_hidden,
        "opm_c_z": mb.outer_product_mean_msa.c_z,
        "pwa": None
        if mb.is_last_block
        else {
            "c": mb.msa_stack.msa_pair_weighted_averaging.c,
            "heads": mb.msa_stack.msa_pair_weighted_averaging.n_heads,
            "c_z": mb.msa_stack.msa_pair_weighted_averaging.c_z,
        },
        "transition_m": None
        if mb.is_last_block
        else {"c_in": mb.msa_stack.transition_m.c_in, "n": mb.msa_stack.transition_m.n},
        "pair_stack": {
            "c_z": mb.pair_stack.tri_mul_out.c_z,
            "trimul_c_hidden": mb.pair_stack.tri_mul_out.c_hidden,
            "triatt_heads": mb.pair_stack.tri_att_start.no_heads,
            "triatt_c_hidden": mb.pair_stack.tri_att_start.c_hidden,
        },
        "msa_configs": dict(getattr(mm, "msa_configs", {})),
    }
    te = model.template_embedder
    tb = te.pairformer_stack.blocks[0] if te.n_blocks > 0 else None
    out["template_embedder"] = {
        "n_blocks": te.n_blocks,
        "c": te.c,
        "c_z": te.c_z,
        "pair_stack": None
        if tb is None
        else {
            "c_z": tb.tri_mul_out.c_z,
            "trimul_c_hidden": tb.tri_mul_out.c_hidden,
            "triatt_heads": tb.tri_att_start.no_heads,
            "triatt_c_hidden": tb.tri_att_start.c_hidden,
            "transition": {"c_in": tb.pair_transition.c_in, "n": tb.pair_transition.n},
        },
    }
    out["N_cycle"] = None
    return out
