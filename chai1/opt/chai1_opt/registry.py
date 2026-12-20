"""Registry of the kit's optimizations, keyed by name.

Each entry records the file that installs it, what it changes, its effect on numerics, and a `probe`
that shows it was applied.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Tuple


@dataclass(frozen=True)
class Lever:
    name: str
    kit_file: str
    what: str
    cls: str  # Category of the change, such as `forward` or `datapath`.
    tier: str  # How the optimization affects numerical results.
    default_on: bool  # True only for DRIVER_LEVERS and POSTPROC_LEVERS.
    probe: Tuple
    lines: str = ""


LEVERS: Dict[str, Lever] = {
    "W1": Lever(
        "W1",
        "kit/chai_worker.py",
        "loads the model components once per process and keeps ESM2-3B on the GPU between calls",
        "serving",
        "does not change the computation, so output is identical with deterministic settings",
        True,
        ("attr", "chai_lab.chai1", "load_exported", "load_exported_cached"),
        lines="chai_worker.py: W1 block",
    ),
    "W2": Lever(
        "W2",
        "kit/chai_worker.py",
        "builds the features once per input and reuses them for every seed",
        "datapath",
        "exact: the features are identical for every seed",
        True,
        ("row", "features_reused_from_seed"),
        lines="chai_worker.py: the per-input loop",
    ),
    "W5": Lever(
        "W5",
        "kit/chai_worker.py",
        "caches the ESM embedding of each sequence and reuses it across inputs in the same process",
        "datapath",
        "reuses the same embedding per sequence (without deterministic settings, TorchScript profiling makes "
        "the first ESM call differ numerically from later calls)",
        True,
        ("attr", "chai_lab.data.dataset.embeddings.esm", "_get_esm_contexts_for_sequences", "_get_ctx_cached"),
        lines="chai_worker.py: W5 block",
    ),
}

EAGER_LEVERS: Dict[str, Lever] = {
    "tier1": Lever(
        "tier1",
        "chai1_eager/stack.py",
        "runs the model in eager PyTorch, precomputes step-independent denoiser work and uses CUDA graphs (no graphs "
        "with deterministic settings)",
        "forward",
        "output is identical to the original with deterministic settings and the expected torch and CUDA versions, "
        "but may differ otherwise",
        False,
        ("eager", "tier1"),
        lines="stack.py:install,build_parts; trunk.py; hoist.py; ts2eager.py",
    ),
}
DSTEP_LEVERS: Dict[str, Lever] = {
    "hoist2": Lever(
        "hoist2",
        "chai1_eager/hoist.py",
        "runs more step-independent denoiser operations once per sample instead of at every step, at "
        "the cost of extra memory",
        "forward",
        "exact: with --det 1, structures and scores are identical to those from --mode off",
        False,
        ("dstep", "hoist2"),
        lines=(
            "hoist.py:HoistedForward2,partition_value; chai1_eager/stack.py:HoistedDiffusionWrapper(hoister=); "
            "stackx.py:build_lever_parts,HOIST_LEVERS"
        ),
    ),
    "compiled": Lever(
        "compiled",
        "chai1_eager/hoist.py",
        "compiles the denoiser step with torch.compile on first use of each crop size, falling back to eager "
        "execution if compilation fails",
        "forward",
        "fused reductions reorder fp32 sums, so results are not bitwise identical to the original code",
        False,
        ("dstep", "compiled"),
        lines=(
            "hoist.py:HoistedForward.compile; chai1_eager/stack.py:HoistedDiffusionWrapper._run; "
            "stackx.py:COMPILE_LEVERS"
        ),
    ),
    "dit_attn": Lever(
        "dit_attn",
        "chai1_fastln/dit_attn.py",
        "runs pair-biased attention in the diffusion transformer with the opt_core kernel "
        "selected for fast or big mode",
        "forward",
        "the memory-efficient kernel reorders softmax reductions, so results are not bitwise "
        "identical to the original code",
        False,
        ("dstep", "dit_attn"),
        lines=(
            "dit_attn.py:Router,admits,_row_for_impl,row_decision,_serve4,patch_flat; "
            "stackx.py:ATTN_LEVERS,TIER_WORD,build_lever_parts"
        ),
    ),
}
OPTIN_LEVERS: Dict[str, Lever] = {
    "tf32": Lever(
        "tf32",
        "chai1_opt/precision.py",
        "enables TF32 for all fp32 matrix multiplications in the process "
        "(torch.backends.cuda.matmul.allow_tf32 = True)",
        "forward",
        "uses TF32 for fp32 matrix multiplications, so results are not bitwise identical to the original code",
        False,
        ("flag", "backends.cuda.matmul.allow_tf32"),
        lines="precision.py:apply,probe",
    ),
    "alloc": Lever(
        "alloc",
        "chai1_opt/alloc.py",
        "sets PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True (unavailable if the variable is set to another value "
        "or CUDA is already initialized)",
        "serving",
        "only affects memory placement, so output is unchanged",
        False,
        ("env", "PYTORCH_CUDA_ALLOC_CONF"),
        lines="alloc.py:export,env_row",
    ),
}

PAIRTRACK_LEVERS: Dict[str, Lever] = {  # Optimizations of the eager trunk (pairtrack.py).
    "templ_empty": Lever(
        "templ_empty",
        "chai1_opt/pairtrack.py",
        "skips the template embedder when there are no templates",
        "forward",
        "exact: empty templates add nothing to the pair representation",
        False,
        ("pairtrack", "templ_empty"),
        lines="pairtrack.py:_templ_forward",
    ),
    "v4trimul": Lever(
        "v4trimul",
        "chai1_opt/pairtrack.py",
        "runs triangle multiplication in the trunk with opt_core kernels, falling back to the reference "
        "implementation for unsupported calls",
        "forward",
        "the fused kernels round differently, so results are not bitwise identical to the original code "
        "(fast and big modes only)",
        False,
        ("pairtrack", "v4trimul"),
        lines="pairtrack.py:_trimul_hook,_trimul_weights,_trimul_provider,_trimul_levers,trimul_word",
    ),
    "exactln": Lever(
        "exactln",
        "chai1_opt/pairtrack.py",
        "runs LayerNorm in the trunk and confidence head with the implementation that opt_core "
        "selects for the mode and shape",
        "forward",
        "results are bitwise identical in exact mode and may differ slightly in fast and big modes",
        False,
        ("pairtrack", "exactln"),
        lines="pairtrack.py:install; chai1_exactln/serve.py:ln,bind_flat,cast_cached",
    ),
    "triattn": Lever(
        "triattn",
        "chai1_opt/triattn_core.py",
        "runs triangle attention in the pairformer, MSA module and template stack with the implementation that "
        "opt_core selects for the mode and shape",
        "forward",
        "tier 2 (bf16 tensor-core products, fp32 accumulation and online softmax: the arithmetic class of the cuDNN "
        "/ flash SDPA backends the statement runs on, not their bits; the core's class 'fast')",
        False,
        ("pairtrack", "triattn"),
        lines="triattn_core.py:make_impl,install; pairtrack.py:install",
    ),
    "msa_pad": Lever(
        "msa_pad",
        "chai1_opt/pairtrack.py",
        "skips trailing blocks of MSA rows that contain only padding",
        "forward",
        "exact: the skipped rows are fully masked, and the first call for each shape is compared bitwise "
        "with the full computation",
        False,
        ("pairtrack", "msa_pad"),
        lines="pairtrack.py:install; chai1_eager/msa_kernels.py:MsaPad",
    ),
    "transition": Lever(
        "transition",
        "chai1_opt/pairtrack.py",
        "runs the transition layers in the trunk with opt_core kernels, falling back to the reference "
        "implementation for unsupported calls",
        "forward",
        "results are bitwise identical in exact mode and may differ in fast and big modes",
        False,
        ("pairtrack", "transition"),
        lines="pairtrack.py:install; chai1_eager/transition_core.py:TransitionBinding",
    ),
    "trunk_n": Lever(
        "trunk_n",
        "chai1_opt/trunk_n.py",
        "runs the trunk on the actual token count, rounded up to a multiple of 64, instead of the padded crop size",
        "forward",
        "changes the size of reductions in the trunk, so results may differ from the original code "
        "(fast and big modes only)",
        False,
        ("pairtrack", "trunk_n"),
        lines="pairtrack.py:install; trunk_n.py:TrunkN",
    ),
}

MEMORY_LEVERS: Dict[str, Lever] = {  # Memory optimizations used by mode `big` (big.py).
    "msa_rows": Lever(
        "msa_rows",
        "chai1_opt/big.py",
        "runs the MSA module only on non-padding MSA rows instead of all 16384 rows",
        "forward",
        "results are bitwise identical for shallow MSAs and may differ slightly for deep MSAs",
        False,
        ("big", "msa_rows"),
        lines="big.py:_slice_msa_rows",
    ),
    "msa_chunk": Lever(
        "msa_chunk",
        "chai1_opt/big.py",
        "computes MSA pair-weighted averaging in chunks of 1024 MSA rows",
        "forward",
        "bitwise identical: rows are computed independently",
        False,
        ("big", "msa_chunk"),
        lines="big.py:_pwa_class",
    ),
    "trunk_chunk": Lever(
        "trunk_chunk",
        "chai1_opt/big.py",
        "computes triangle multiplication and triangle attention in the pairformer in chunks "
        "of 256 rows when N >= 1536",
        "forward",
        "triangle multiplication is bitwise identical to trimul_bmm, but triangle attention results differ slightly, "
        "even with deterministic settings",
        False,
        ("big", "trunk_chunk"),
        lines="big.py:_trimul_chunked,_triattn_chunked",
    ),
    "opm_chunk": Lever(
        "opm_chunk",
        "chai1_opt/big.py",
        "computes the outer product mean in the MSA module in chunks of 256 rows when N >= 1536",
        "forward",
        "the operation alone is bitwise identical, but results in the full model may differ slightly",
        False,
        ("big", "opm_chunk"),
        lines="big.py:_opm_class",
    ),
    "nograph": Lever(
        "nograph",
        "chai1_opt/big.py",
        "runs the denoiser step without a CUDA graph to save memory",
        "serving",
        "bitwise identical to fast mode without CUDA graphs",
        False,
        ("big", "nograph"),
        lines="big.py:_install_nograph,_gate_nograph,_check_nograph,graphed_override",
    ),
}

DRIVER_LEVERS: Dict[str, Lever] = dict(LEVERS)  # Optimizations in chai_worker.py (W1, W2, W5).

POSTPROC_LEVERS: Dict[str, Lever] = {  # Post-processing and feature-build optimizations.
    "rankcc": Lever(
        "rankcc",
        "chai1_opt/postproc.py",
        "skips padding atoms when counting inter-chain clashes to rank samples",
        "serving",
        "exact: clash counts and scores are identical to the original code",
        True,
        ("attr", "chai_lab.chai1", "rank", "rank_cc"),
        lines="postproc.py:clash_scores_cc",
    ),
    "tailasync": Lever(
        "tailasync",
        "chai1_opt/postproc.py",
        "writes CIF files and the MSA plot in a background thread while the next sample is ranked",
        "serving",
        "only changes when files are written, not their contents",
        True,
        ("attr", "chai_lab.chai1", "save_to_cif", "save_to_cif_async"),
        lines="postproc.py:_make_writers",
    ),
    "confmemo": Lever(
        "confmemo",
        "chai1_opt/featfast.py",
        "loads the reference conformer library once per process instead of once per input",
        "serving",
        "exact: reuses the same objects that the original code builds",
        True,
        ("attr", "chai_lab.chai1", "load_chains_from_raw", "load_chains_from_raw_confmemo"),
        lines="featfast.py:_make_chains",
    ),
    "prefetch": Lever(
        "prefetch",
        "chai1_opt/featfast.py",
        "precomputes the next input's features (kit driver only, skipped with ESM embeddings or "
        "the MSA or template server)",
        "datapath",
        "exact: runs the original feature code with the same inputs and arguments",
        True,
        ("attr", "chai_lab.chai1", "make_all_atom_feature_context", "make_all_atom_feature_context_prefetch"),
        lines="featfast.py:_make_prefetch",
    ),
}

LEVERS.update(EAGER_LEVERS)  # Merge the groups into one table of all optimizations.
LEVERS.update(DSTEP_LEVERS)
LEVERS.update(OPTIN_LEVERS)
LEVERS.update(PAIRTRACK_LEVERS)
LEVERS.update(POSTPROC_LEVERS)
LEVERS.update(MEMORY_LEVERS)

# Strategy families: F1 triangle attention, F2 triangle multiplication, F3 graph capture and
# compilation, F4 precision, F5 attention and LayerNorm, F6 host overhead, F7 memory, `LOCAL`
# everything else.
FAMILY: Dict[str, str] = {
    "compiled": "F3",
    "dit_attn": "F5",
    "hoist2": "LOCAL",
    "rankcc": "F6",
    "tailasync": "F6",
    "confmemo": "F6",
    "prefetch": "F6",
    "W1": "F6",
    "W2": "F6",
    "W5": "F6",
    "tier1": "F3",
    "msa_rows": "F7",
    "msa_chunk": "F7",
    "trunk_chunk": "F7",
    "opm_chunk": "F7",
    "nograph": "F7",
    "tf32": "F4",
    "alloc": "F7",
    "templ_empty": "LOCAL",
    "v4trimul": "F2",
    "exactln": "F5",
    "msa_pad": "LOCAL",
    "transition": "LOCAL",
    "trunk_n": "LOCAL",
    "triattn": "F1",
}
assert set(FAMILY) == set(LEVERS), set(FAMILY) ^ set(LEVERS)
# Whether the mechanism lives in opt_core or in this kit.
ORIGIN: Dict[str, str] = {
    n: (
        "core"
        if n in ("alloc", "msa_chunk", "trunk_chunk", "opm_chunk", "nograph", "v4trimul", "triattn", "exactln")
        else "kit"
    )
    for n in LEVERS
}
# Strategy ids used in the per-optimization log lines.
STRATEGY: Dict[str, str] = {
    "compiled": "F3.inductor_step",
    "dit_attn": "F5.apb_dit",
    "hoist2": "LOCAL.chai1.hoist2",
    "rankcc": "LOCAL.chai1.rankcc",
    "tailasync": "F6.output_overlap",
    "confmemo": "F6.weights_residency_init",
    "prefetch": "F6.item_ordering_prefetch",
    "W1": "F6.weights_residency_init",
    "W2": "F6.feature_cache",
    "W5": "F6.feature_cache",
    "tier1": "LOCAL.chai1_ts2eager",
    "tf32": "F4.autocast_policy",
    "alloc": "F7.expandable_segments",
    "msa_rows": "LOCAL.chai1.msa_rows",
    "msa_chunk": "F7.chunked_eval",
    "trunk_chunk": "F7.chunked_eval",
    "opm_chunk": "F7.chunked_eval",
    "nograph": "F7.graph_pool_budget",
    "templ_empty": "LOCAL.deadskip",
    "v4trimul": "F2.trimul",
    "exactln": "F5.row_layernorm",
    "msa_pad": "LOCAL.chai1.msa_pad",
    "transition": "LOCAL.chai1.transition",
    "trunk_n": "LOCAL.chai1.trunk_n",
    "triattn": "F1.flash_triatt",
}
assert set(STRATEGY) == set(LEVERS), set(STRATEGY) ^ set(LEVERS)

ATTR_PROBES = {n: lv.probe for n, lv in LEVERS.items() if lv.probe[0] == "attr"}
EAGER_PROBES = {n: lv.probe for n, lv in LEVERS.items() if lv.probe[0] == "eager"}
DSTEP_PROBES = {n: lv.probe for n, lv in LEVERS.items() if lv.probe[0] == "dstep"}
FLAG_PROBES = {n: lv.probe for n, lv in LEVERS.items() if lv.probe[0] == "flag"}
ENV_PROBES = {n: lv.probe for n, lv in LEVERS.items() if lv.probe[0] == "env"}
BIG_PROBES = {n: lv.probe for n, lv in LEVERS.items() if lv.probe[0] == "big"}
PAIRTRACK_PROBES = {n: lv.probe for n, lv in LEVERS.items() if lv.probe[0] == "pairtrack"}
