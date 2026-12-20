"""Registry of ESMFold2 kit optimizations, keyed by flag name."""

from dataclasses import dataclass
from typing import Dict, Optional, Tuple

FIELD_BASE, FIELD_OPT, FIELD_W4, FIELD_MK, FIELD_MSA = "base", "opt", "w4", "mk", "msa"
FIELD_ATOM, FIELD_FEATS, FIELD_MSA2, FIELD_PAIR, FIELD_HOIST, FIELD_DIT = (
    "atom",
    "feats",
    "msa2",
    "pair",
    "hoist",
    "dit",
)
FIELD_TRIMUL = "trimul"
FIELD_LN = "ln"
CLASS_SM90: Tuple[str, ...] = ("9.0",)
FIELD_RC = "rc"  # Row-chunking optimizations for multi-GPU runs.
FIELD_XL = "xl"  # XL memory optimizations.
ALL_VARIANTS: Tuple[str, ...] = ("fast", "full_msa", "full_nomsa")
FULL_MODEL: Tuple[str, ...] = ("full_msa", "full_nomsa")  # Full-model variants, which have an MSA encoder.


@dataclass(frozen=True)
class Lever:
    name: str
    field: str  # Optimization group, one of the FIELD_* constants.
    kit_file: str  # File or module that implements the optimization.
    class_4: str  # Kind of optimization, such as `forward` or `datapath`.
    tier_vs_kit_line: str  # Numerics relative to the fused-kernel baseline.
    tier_vs_stock: str  # Numerics vs upstream with library defaults.
    probe: Tuple[str, Optional[str]]
    variants: Tuple[str, ...] = ALL_VARIANTS  # Model variants the optimization applies to.
    classes: Optional[Tuple[str, ...]] = None  # Compute capabilities it runs on, or None for all.


LEVERS: Dict[str, Lever] = {
    # Fused-kernel baseline.
    "fused": Lever("fused", FIELD_BASE, "ef2_server.py", "forward", "n/a (kit baseline)", "T2", ("base", None)),
    # Optimizations applied by ef2_opt.install().
    "tg": Lever("tg", FIELD_OPT, "ef2_opt.py", "serving", "T1 replay", "T2", ("opt", "trunk_graphs")),
    "sg": Lever("sg", FIELD_OPT, "ef2_opt.py", "serving", "T1 replay", "T2", ("opt", "sampler_graphs")),
    "eg": Lever("eg", FIELD_OPT, "ef2_opt.py", "serving", "T1 replay", "T2", ("opt", "encoder_graphs")),
    "ec": Lever("ec", FIELD_OPT, "ef2_opt.py", "datapath", "T1 (cache)", "T2", ("opt", "esmc_cache")),
    "fc": Lever("fc", FIELD_OPT, "ef2_opt.py", "datapath", "T1 (cache)", "T2", ("opt", "feature_cache")),
    "pb": Lever("pb", FIELD_OPT, "ef2_opt.py", "serving", "T1 (cache)", "T2", ("opt", "pair_bias_cache_blocks")),
    "msa": Lever(
        "msa", FIELD_OPT, "ef2_opt.py", "forward", "T2", "T2", ("opt", "msa_fused_trimul_blocks"), variants=FULL_MODEL
    ),
    # Optimizations applied by ef2_w4.enable().
    "t1": Lever("t1", FIELD_W4, "ef2_w4.py", "forward", "bitwise", "T2", ("w4", "transition_nolin")),
    "t3": Lever("t3", FIELD_W4, "ef2_w4.py", "forward", "bitwise", "T2", ("w4", "tiles")),
    "t5": Lever("t5", FIELD_W4, "ef2_w4.py", "forward", "bitwise", "T2", ("w4", "weight_cache")),
    "t6": Lever("t6", FIELD_W4, "ef2_w4.py", "forward", "bitwise", "T2", ("w4", "transition_rowblock")),
    "t10": Lever("t10", FIELD_W4, "ef2_w4.py", "forward", "T2", "T2", ("w4", "transition_fused")),
    # Sampler and MSA optimizations.
    "mk": Lever("mk", FIELD_MK, "ef2_mk_sampler.py", "forward", "exact", "T2", ("mk", None)),
    "t11": Lever("t11", FIELD_MSA, "ef2_msa.py", "forward", "T2", "T2", ("msa", "msa_transition"), variants=FULL_MODEL),
    "t12": Lever("t12", FIELD_MSA, "ef2_msa.py", "forward", "bitwise", "T2", ("msa", "opm"), variants=FULL_MODEL),
    "t13": Lever("t13", FIELD_MSA, "ef2_msa.py", "forward", "T2", "T2", ("msa", "pwa"), variants=FULL_MODEL),
    "t14": Lever("t14", FIELD_MSA, "ef2_msa.py", "forward", "T2", "T2", ("msa", "ln_bf16"), variants=FULL_MODEL),
    # Recycle loop optimizations applied by ef2_opt.install().
    "ls": Lever("ls", FIELD_OPT, "ef2_opt.py", "serving", "bitwise", "T2", ("opt", "loop_static")),
    # Fast model only, since the Full model's `mh` optimization can't run inside the captured graph.
    "rg": Lever(
        "rg", FIELD_OPT, "ef2_opt.py", "serving", "T1 replay", "T2", ("opt", "recycle_graph"), variants=("fast",)
    ),
    # Other optimizations, grouped by module.
    "ax": Lever("ax", FIELD_ATOM, "ef2_atom.py", "forward", "bitwise", "T2", ("atom", "ax")),
    "af": Lever("af", FIELD_ATOM, "ef2_atom.py", "forward", "T2", "T2", ("atom", "af")),
    "fz": Lever("fz", FIELD_FEATS, "ef2_feats.py", "datapath", "bitwise", "T2", ("feats", None)),
    "m15": Lever("m15", FIELD_MSA2, "ef2_msa_v2.py", "forward", "T2", "T2", ("msa2", "m15"), variants=FULL_MODEL),
    "m16": Lever("m16", FIELD_MSA2, "ef2_msa_v2.py", "forward", "T2", "T2", ("msa2", "m16"), variants=FULL_MODEL),
    "m17": Lever("m17", FIELD_MSA2, "ef2_msa_v2.py", "forward", "T2", "T2", ("msa2", "m17"), variants=FULL_MODEL),
    "mh": Lever("mh", FIELD_MSA2, "ef2_msa_v2.py", "forward", "bitwise", "T2", ("msa2", "mh"), variants=("full_msa",)),
    "t15": Lever("t15", FIELD_PAIR, "ef2_pair_v2.py", "forward", "T2", "T2", ("pair", "t15")),
    "t15msa": Lever(
        "t15msa", FIELD_PAIR, "ef2_pair_v2.py", "forward", "T2", "T2", ("pair", "t15msa"), variants=FULL_MODEL
    ),
    "xtr": Lever("xtr", FIELD_PAIR, "ef2_pair_v2.py", "forward", "bitwise", "T2", ("pair", "xtr"), variants=FULL_MODEL),
    # the trunk's fused inference Transition (every d=256 / h=1024 C.Transition: folding trunk,
    # lm_encoder, parcae coda, confidence trunk; both models) through the shared core's transition
    # provider (opt_core.kernels.transition) row esm_fused_exact by word: upstream's
    # LayerNorm-statistics + x_hat + SwiGLU kernel and its residual addmm as ONE kernel with the
    # same rounding points and summation order (bitwise vs the statement and vs t6 / t6s / t6i;
    # the residual in place when t6i is in the set); resolved once per
    # class (9.0), steps aside by name on a class / core without the row (t6 / t6s / t6i serve)
    "xte": Lever("xte", FIELD_PAIR, "ef2_xte.py", "forward", "bitwise", "T2", ("xte", "xte")),
    "t16": Lever(
        "t16", FIELD_PAIR, "ef2_transition_cute.py", "forward", "T2", "T2", ("cute", "t16"), classes=CLASS_SM90
    ),
    "tx": Lever("tx", FIELD_TRIMUL, "ef2_w4.py", "forward", "T2", "T2", ("w4", "tx")),
    "trimul": Lever(
        "trimul", FIELD_HOIST, "ef2_hoist.py", "forward", "bitwise", "T2", ("hoist", "trimul"), variants=FULL_MODEL
    ),
    "glue": Lever(
        "glue", FIELD_HOIST, "ef2_hoist.py", "forward", "bitwise", "T2", ("hoist", "glue"), variants=FULL_MODEL
    ),
    "disto": Lever("disto", FIELD_HOIST, "ef2_hoist.py", "datapath", "bitwise", "T2", ("hoist", "disto")),
    "xln": Lever("xln", FIELD_LN, "ef2_xln.py", "forward", "bitwise", "T2", ("ln", "xln")),
    "ro": Lever("ro", FIELD_DIT, "ef2_dit.py", "serving", "bitwise", "T2", ("dit", "ro")),
    "kd": Lever("kd", FIELD_DIT, "ef2_dit.py", "forward", "T2", "T2", ("dit", "kd")),
    "dit": Lever("dit", FIELD_DIT, "ef2_dit.py", "forward", "T2", "T2", ("dit", "dit")),
}
ABLATION_KNOBS: Dict[str, Tuple[str, ...]] = {  # Allowed values of each `<optimization>.<knob>` ablation setting.
    "af.gemm": ("fp32", "tf32", "tf32x3", "bf16"),
    "dit.gemm": ("fp32", "tf32", "tf32x3", "bf16x3", "bf16"),
    "dit.cond": ("fp32", "tf32", "tf32x3", "bf16x3", "bf16"),
    "dit.attn": ("flash", "sdpa"),
    "dit.attn_precision": ("ieee", "tf32", "tf32x3", "bf16"),
}

XL_FILE = "../large_inputs/ef2_xl.py"
XL_LEVERS: Dict[str, Lever] = {
    "x2b": Lever("x2b", FIELD_XL, XL_FILE, "forward", "bitwise", "bitwise", ("xl", "free_events")),
    "x3": Lever("x3", FIELD_XL, XL_FILE, "forward", "bitwise", "bitwise", ("xl", "cond_xl_calls")),
    "x6": Lever("x6", FIELD_XL, XL_FILE, "forward", "bitwise", "bitwise", ("xl", "s2p_xl_calls")),
    "x7": Lever("x7", FIELD_XL, XL_FILE, "forward", "bitwise", "bitwise", ("xl", "relpos_xl_calls")),
    "x8": Lever("x8", FIELD_XL, XL_FILE, "forward", "bitwise", "bitwise", ("xl", "init_xl_calls")),
    "x10": Lever("x10", FIELD_XL, XL_FILE, "forward", "bitwise", "bitwise", ("xl", "disto_cpu_events")),
    "x4": Lever("x4", FIELD_XL, XL_FILE, "datapath", "bitwise", "bitwise", ("xl", "esmc_offload_events")),
}
LEVERS.update(XL_LEVERS)

RC_PKG = "esmfold2_opt.rowchunk"
RC_LEVERS: Dict[str, Lever] = {  # Row-chunking optimizations, installed after the pair stack is sharded across GPUs.
    "injrows": Lever("injrows", FIELD_RC, "esmfold2_opt.rowpair", "forward", "T2", "T2", ("rc", "injrows")),
    "confrows": Lever("confrows", FIELD_RC, RC_PKG + ".confrows", "forward", "T2", "T2", ("rc", "confrows")),
    "confbf16": Lever("confbf16", FIELD_RC, RC_PKG + ".confrows", "forward", "T2", "T2", ("rc", "confbf16")),
    "pdeskip": Lever("pdeskip", FIELD_RC, RC_PKG + ".confrows", "forward", "bitwise", "T2", ("rc", "pdeskip")),
    "confmem": Lever("confmem", FIELD_RC, RC_PKG + ".confrows", "forward", "bitwise", "T2", ("rc", "confmem")),
    "biasfree": Lever("biasfree", FIELD_RC, RC_PKG + ".confmem", "serving", "bitwise", "T2", ("rc", "biasfree")),
    "zbf16": Lever("zbf16", FIELD_RC, RC_PKG + ".zbf16rows", "forward", "T2", "T2", ("rc", "zbf16")),
}
LEVERS.update(RC_LEVERS)

# Strategy ID logged for each optimization.
STRATEGY: Dict[str, str] = {
    "fused": "F4.autocast_policy",
    "tg": "F3.cuda_graph_trunk",
    "sg": "F3.cuda_graph_sampler",
    "eg": "F3.cuda_graph_trunk",
    "ec": "F6.feature_cache",
    "fc": "F6.feature_cache",
    "pb": "LOCAL.step_invariant_hoist",
    "msa": "LOCAL.esmfold2.msa_vendor_fused_trimul",
    "t1": "LOCAL.fused_transition",
    "t3": "LOCAL.esmfold2.tile_table",
    "t5": "F4.bf16_weight_precast",
    "t6": "LOCAL.fused_transition",
    "t10": "LOCAL.fused_transition",
    "mk": "LOCAL.step_invariant_hoist",
    "t11": "F5.fpf_msa_kernels",
    "t12": "F5.fpf_msa_kernels",
    "t13": "F5.fpf_msa_kernels",
    "t14": "LOCAL.layernorm_kernel",
    "ls": "LOCAL.esmfold2.loop_static_io",
    "rg": "F3.cuda_graph_trunk",
    "ax": "LOCAL.step_invariant_hoist",
    "af": "LOCAL.esmfold2.atom_block_fused",
    "fz": "LOCAL.esmfold2.msa_features_vectorised",
    "m15": "F5.fpf_msa_kernels",
    "m16": "F5.fpf_msa_kernels",
    "m17": "F5.fpf_msa_kernels",
    "mh": "LOCAL.step_invariant_hoist",
    "t15": "LOCAL.fused_transition",
    "t15msa": "LOCAL.fused_transition",
    "xtr": "LOCAL.fused_transition",
    "xte": "LOCAL.fused_transition",
    "t16": "LOCAL.fused_transition",
    "tx": "F2.fpf_trimul_fast",
    "trimul": "LOCAL.esmfold2.msa_trimul_replumb",
    "glue": "LOCAL.esmfold2.msa_trimul_replumb",
    "disto": "F6.output_overlap",
    "xln": "F5.row_layernorm",
    "ro": "F3.cuda_graph_sampler",
    "kd": "F6.host_sync_elimination",
    "dit": "LOCAL.dit_fused_kernels",
    "x2b": "F7.chunked_eval",
    "x3": "F7.chunked_eval",
    "x6": "F7.chunked_eval",
    "x7": "F7.chunked_eval",
    "x8": "LOCAL.esmfold2.lean_init",
    "x10": "LOCAL.esmfold2.disto_to_host",
    "x4": "LOCAL.esmfold2.lm_host_offload",
    "injrows": "F7.chunked_eval",
    "confrows": "F7.chunked_eval",
    "confmem": "F7.chunked_eval",
    "confbf16": "LOCAL.esmfold2.bf16_pair_rows",
    "zbf16": "LOCAL.esmfold2.bf16_pair_rows",
    "pdeskip": "LOCAL.esmfold2.pde_not_computed",
    "biasfree": "LOCAL.esmfold2.pair_bias_release",
}


# An optimization is dropped on the listed compute capability if its replacement is also enabled.
SUPERSEDED_ON: Dict[str, Dict[str, str]] = {
    "t15": {"9.0": "t16"},
    "t15msa": {"9.0": "t16"},
    "t10": {"9.0": "t16"},
}


def acts_on(lever: Lever, variant: Optional[str]) -> bool:
    """Return whether `lever` supports `variant`, treating None as any variant."""
    return variant is None or variant in lever.variants


# Optimizations to drop on GPUs where they are slower than the op they replace.
STEPS_ASIDE_ON: Dict[str, Dict[str, str]] = {}


def class_word(cc: Optional[str]) -> str:
    """Format a compute capability such as '9.0' as 'sm90'."""
    return ("sm" + str(cc).replace(".", "")) if cc else "unknown"


def class_excludes(lever: Lever, cc: Optional[str]) -> Optional[str]:
    """Return why `lever` is excluded on compute capability `cc`, or None."""
    if cc and lever.classes is not None and str(cc) not in lever.classes:
        return "serves_" + "+".join(class_word(c) for c in lever.classes)
    if cc:
        return (STEPS_ASIDE_ON.get(lever.name) or {}).get(str(cc))
    return None


def superseded_on(lever: Lever, cc: Optional[str], in_set) -> Optional[str]:
    """Return `superseded_by_<name>` if an optimization in `in_set` replaces `lever` on `cc`."""
    sup = (SUPERSEDED_ON.get(lever.name) or {}).get(str(cc)) if cc else None
    return f"superseded_by_{sup}" if (sup and sup in in_set) else None


def not_on_class(lever: Lever, cc: Optional[str], in_set=()) -> Optional[str]:
    """Return why `lever` is dropped on compute capability `cc`, or None to keep it.

    Nothing is dropped if `cc` is None.
    """
    return class_excludes(lever, cc) or superseded_on(lever, cc, in_set or ())
