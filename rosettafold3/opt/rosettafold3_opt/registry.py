"""Registry of the RoseTTAFold3 kit's optimizations."""

from dataclasses import dataclass, replace
from typing import Dict, Optional, Tuple

from . import _core

CLASS_FORWARD, CLASS_SERVING, CLASS_MEMORY = "forward", "serving", "memory"


@dataclass(frozen=True)
class Lever:
    name: str
    switch: Optional[str]  # Environment variable, or None. The ROSETTAFOLD3_BIG_* names below are rejected if set.
    kit: str  # Directory of the implementing code, relative to opt/.
    kit_files: Tuple[str, ...]  # Implementing files, relative to `kit`.
    what: str
    cls: str  # One of the CLASS_* constants or "datapath".
    tier: str  # Numerical equivalence to upstream when scatter_mean is deterministic.
    probe: Tuple  # How to check that the optimization ran; see report._probe_count().
    doc: str = ""
    wired: bool = True
    component: Optional[str] = None  # FlashPairformer (FPF) component that enables the optimization, or None.
    strategy: str = ""  # Id of the technique, from a vocabulary shared across kits.


ADDON = "forward/rf3_sampler_addon"
PACKAGE = "rosettafold3_opt"  # `kit` value for optimizations implemented in this package.
FPF = "forward/rf3_fpf_trimul_addon"
MKDIT = "forward/rf3_mk_dit_addon"  # Bundled MK-DiT megakernel, used by the `mkdit` optimization.
_FPF_ADAPTER = "rf3fpf/fpf_rf3_adapter.py"
_FPF_TIER2 = "Tier 2 (same precision as the original code but not bitwise identical to it, reproducible between runs)"

LEVERS: Dict[str, Lever] = {
    "graph": Lever(
        "graph",
        "RF3_CUDAGRAPH",
        ADDON,
        (
            "patched/rf3/diffusion_samplers/inference_sampler.py",
            "patched/rf3/graph_flags.py",
            "patched/rf3/model/layers/af3_diffusion_transformer.py",
            "patched/rf3/loss/loss.py",
        ),
        "captures one CUDA graph per sampler call and replays it for the diffusion steps, with random "
        "numbers drawn in advance",
        CLASS_FORWARD,
        "Tier 1 (identical output when scatter_mean is deterministic)",
        ("describe", "RF3_CUDAGRAPH", "1"),
        doc="graph_flags.py; the [rf3_cudagraph] edits of the patched files",
    ),
    "graph_safe_ops": Lever(
        "graph_safe_ops",
        None,
        ADDON,
        ("patched/rf3/model/layers/af3_diffusion_transformer.py",),
        "rewrites operations in the atom attention encoder and atom transformer to allow CUDA graph capture (enabled "
        "by RF3_CUDAGRAPH=1)",
        CLASS_FORWARD,
        "Tier 1 (bitwise-equal rewrites)",
        ("describe", "RF3_GRAPH_SAFE_OPS", True),
        doc="graph_flags.py GRAPH_SAFE_OPS",
    ),
    "hoist": Lever(
        "hoist",
        "RF3_HOIST",
        ADDON,
        (
            "patched/rf3/graph_flags.py",
            "patched/rf3/diffusion_samplers/inference_sampler.py",
            "patched/rf3/model/RF3_structure.py",
            "patched/rf3/model/layers/af3_diffusion_transformer.py",
        ),
        "computes the step-invariant parts of the denoiser once per sampling run and reuses "
        "them for the remaining steps",
        CLASS_FORWARD,
        "Tier 1 (identical output when scatter_mean is deterministic)",
        ("stats", "entries_last"),
        doc="graph_flags.py hoist_begin / hoist_end",
    ),
    # FPF optimizations patch model classes at runtime without editing files or weights.
    "fpf_trimul": Lever(
        "fpf_trimul",
        None,
        FPF,
        (_FPF_ADAPTER,),
        "runs triangle multiplication with a fast kernel selected for the shape and GPU, except for "
        "templates and small inputs",
        CLASS_FORWARD,
        _FPF_TIER2,
        ("fpf_served", None),
        doc="fpf_rf3_adapter.py _fast_forward / enable",
        component="fast",
    ),
    "fpf_gflash": Lever(
        "fpf_gflash",
        None,
        FPF,
        (_FPF_ADAPTER,),
        "runs triangle attention with a fused LayerNorm and projection and a fast kernel selected for the GPU",
        CLASS_FORWARD,
        _FPF_TIER2,
        ("fpf_count", "triattn", "served:"),
        doc="fpf_rf3_adapter.py _tri_forward_v2",
        component="gflash",
    ),
    "fpf_ttr": Lever(
        "fpf_ttr", None, FPF, (_FPF_ADAPTER,),
        "runs the pair and MSA transitions with fused kernels selected for the shape and GPU",
        CLASS_FORWARD, _FPF_TIER2, ("fpf_count", "transition", "served:"),
        doc="fpf_rf3_adapter.py _transition_forward_v2",
        component="ttr",
    ),
    "fpf_apb": Lever(
        "fpf_apb", None, FPF, (_FPF_ADAPTER,),
        "computes the LayerNorm and pair bias for pairformer attention in one Triton kernel",
        CLASS_FORWARD, _FPF_TIER2, ("fpf_count", "apb", "served:triton"),
        doc="fpf_rf3_adapter.py _apb_forward_v2 (triton)",
        component="apb",
    ),
    "fpf_sapb": Lever(
        "fpf_sapb",
        None,
        FPF,
        (_FPF_ADAPTER,),
        "caches a constant tensor in attention with pair bias so that the block can be captured in a CUDA graph",
        CLASS_FORWARD,
        "Tier 1 (original operations, bitwise identical)",
        ("fpf_count", "apb", "served:safe"),
        doc="fpf_rf3_adapter.py _apb_forward_v2 (safe)",
        component="sapb",
    ),
    "fpf_xmul": Lever(
        "fpf_xmul",
        None,
        FPF,
        (_FPF_ADAPTER, "rf3fpf/fpf_rf3_trimul_rows.py"),
        "the exact tier's triangle multiplication: the stock TriangleMultiplication statement untouched, its "
        "cuequivariance call served by the shared core's provider (opt_core.kernels.trimul) exact row — "
        "native_exact (bitwise == the library op) where the core's cell table selects it for this card and size, "
        "else the stock op BY NAME (cueq); arm sub-word xmul.<row>",
        CLASS_FORWARD,
        "Tier 1 (the stock op's bits: torch.equal per call on cc 9.0 and 8.0; the stock op itself elsewhere)",
        ("fpf_v2", "xmul", "served"),
        doc="fpf_rf3_trimul_rows.py serve_xmul / CuetTrimulProxy",
        component="xmul",
    ),
    "fpf_xln": Lever(
        "fpf_xln",
        None,
        FPF,
        (_FPF_ADAPTER, "rf3fpf/fpf_rf3_ln_rows.py"),
        "runs supported nn.LayerNorm calls with custom kernels, which are bitwise identical to PyTorch by default",
        CLASS_FORWARD,
        "Tier 1 (xln.exact is bitwise identical to PyTorch on compute capability 8.0 and 9.0, results may differ "
        "slightly with xln.fast|big|fastln|ln_rows)",
        ("fpf_v2", "xln", "served"),
        doc="fpf_rf3_ln_rows.py _ln_forward",
        component="xln",
    ),
    "fpf_tg": Lever(
        "fpf_tg",
        None,
        FPF,
        (_FPF_ADAPTER,),
        "replays the pairformer stack as one CUDA graph per recycle, up to a token limit",
        CLASS_FORWARD,
        "Tier 1 with the original kernels (bitwise identical when scatter_mean is deterministic), otherwise the "
        "tier of the kernels in use",
        ("fpf_v2", "trunk_graph", "replays"),
        doc="fpf_rf3_adapter.py _recycler_forward_tg",
        component="tg",
    ),
    "fpf_xatt": Lever(
        "fpf_xatt",
        None,
        FPF,
        (_FPF_ADAPTER, "rf3fpf/fpf_rf3_triattn.py"),
        "FPF arm component xatt: the EXACT tier's triangle attention (the stock statement's cuet.triangle_attention "
        "call, bias only) through the shared core's provider by the word exact — the stock op by name, or "
        "exact_headsplit (the stock op called per head, bitwise) where the core's table names it (cc 8.0: above 800 "
        "tokens, x1.05 / 1.35 at 1200 / 2048); the template track (head_dim 64) and sequences at or below "
        "cuEquivariance's own reference-path threshold stay on the stock op by name; a row the provider refuses is "
        "bound to the stock op by name on the census line. Bitwise: composed exact == --mode off on the four "
        "deterministic test cases (76/76 files)",
        CLASS_FORWARD,
        "Tier 1 (bitwise identical to the original operation)",
        ("fpf_v2", "xatt", "served"),
        doc="rf3fpf/fpf_rf3_triattn.py CuetProxy / opt_core.kernels.triattn word=exact",
        component="xatt",
        strategy="F1.triattn_exact",
    ),
    "fpf_msa": Lever(
        "fpf_msa",
        None,
        FPF,
        (_FPF_ADAPTER, "rf3fpf/fpf_rf3_msa_rows.py"),
        "runs MSA pair-weighted averaging and the outer product mean with fused Triton kernels on "
        "supported shapes and GPUs",
        CLASS_FORWARD,
        _FPF_TIER2,
        ("fpf_v2", "msa", "served"),
        doc="fpf_rf3_msa_rows.py _opm_forward / _pwa_forward",
        component="msa",
    ),
    "fpf_smsa": Lever(
        "fpf_smsa",
        None,
        FPF,
        (_FPF_ADAPTER, "rf3fpf/fpf_rf3_msa_rows.py"),
        "the exact tier's MSA pair-weighted averaging (arm component smsa): RF3's own pair-side statements (norm, "
        "bias projection, softmax) and the shared core's exact-replica kernels (opt_core.ops.msa_pwa2) on the MSA "
        "side (LN -> v|gate, the K = I contraction issued in a cuBLAS summation structure, the output projection), "
        "served per (I, S) class only after the class's first call compared every candidate structure torch.equal "
        "against the stock statements on the real activations and locked the equal one; a class without an equal "
        "candidate, and every call below the size floor (S < 16 or S*I < 65,536 rows), runs the stock statements BY "
        "NAME (bitcmp_failed:<I>x<S> / floor)",
        CLASS_FORWARD,
        "Tier 1 (checked for bitwise equality on the first call for each shape, otherwise falls "
        "back to the original code)",
        ("fpf_v2", "smsa", "served"),
        doc="fpf_rf3_msa_rows.py _pwa_exact_forward",
        component="smsa",
    ),
    "fpf_res": Lever(
        "fpf_res",
        None,
        FPF,
        (_FPF_ADAPTER,),
        "fuses residual additions in each pairformer block into the triangle multiplication and transition kernels",
        CLASS_FORWARD,
        _FPF_TIER2,
        ("fpf_v2", "res", "fused"),
        doc="fpf_rf3_adapter.py _pf_block_forward_res",
        component="res",
    ),
    "fpf_dattn": Lever(
        "fpf_dattn",
        None,
        FPF,
        (_FPF_ADAPTER,),
        "runs diffusion transformer attention with scaled_dot_product_attention for inputs of at least 400 tokens",
        CLASS_FORWARD,
        _FPF_TIER2,
        ("fpf_v2_sum", "dattn", ("calls", "fallback")),
        doc="fpf_rf3_adapter.py _fpf_dattn / enable_dattn",
        component="dattn",
    ),
    "dtk": Lever(
        "dtk",
        None,
        PACKAGE,
        ("dtk.py",),
        "runs diffusion transformer attention with a Triton flash attention kernel for inputs of at least 400 tokens",
        CLASS_FORWARD,
        "Tier 2 (online softmax with precision similar to SDPA, not bitwise identical to the original code)",
        ("dtk", "served"),
        doc="dtk.py and rf3fpf/fpf_rf3_adapter.py _DATTN_BLOCK (replaces mkdit in big mode)",
    ),
    "warm": Lever(
        "warm",
        None,
        ADDON,
        ("patched/rf3/graph_flags.py", "patched/rf3/diffusion_samplers/inference_sampler.py"),
        "reduces sampler warm-up from 3 steps to 1 after the first CUDA graph capture in a process",
        CLASS_FORWARD,
        "Tier 1 (same arithmetic as the original code, with identical output in exact mode when "
        "scatter_mean is deterministic)",
        ("graph_levers", "warm"),
        doc="graph_flags.py GRAPH_WARM; fpf_rf3_adapter.py LEVER_SUBS",
    ),
    "hostlean": Lever(
        "hostlean",
        None,
        PACKAGE,
        ("hostlean.py",),
        "skips symmetry resolution in validation_step when no configured metric needs ground truth",
        CLASS_FORWARD,
        "Tier 1 (identical output, skips only unused computations)",
        ("hostlean", "skipped"),
        doc="hostlean.py",
    ),
    "prefetch": Lever(
        "prefetch",
        None,
        PACKAGE,
        ("prefetch.py", "sidecar.py"),
        "featurizes the next input in a helper process during the current prediction (single GPU "
        "only, uses more host memory)",
        "datapath",
        "Tier 1 (identical output, runs the same code from the same RNG state)",
        ("prefetch", "helper"),
        doc="prefetch.py",
    ),
    "awrite": Lever(
        "awrite",
        None,
        PACKAGE,
        ("awrite.py", "sidecar.py"),
        "writes output files in a separate process while the next prediction runs (single GPU only)",
        CLASS_SERVING,
        "Tier 1 (identical files from the original writer functions, flushed before exit)",
        ("awrite", "files_done"),
        doc="awrite.py",
    ),
    "xtr": Lever(
        "xtr",
        None,
        PACKAGE,
        ("pf.py",),
        "runs the SwiGLU transitions with a fused kernel where it is known to be bitwise "
        "identical to the original code",
        CLASS_FORWARD,
        "Tier 1 candidate (bitwise identical to the unfused bf16 SwiGLU on compute capability 9.0)",
        ("xtr", "served"),
        doc="pf.py; the exact mode",
    ),
    "mkdit": Lever(
        "mkdit",
        None,
        PACKAGE,
        ("mkdit.py",),
        "runs the token diffusion transformer as one Triton kernel for larger inputs "
        "(requires compute capability >= 9.0)",
        CLASS_FORWARD,
        "Tier 2 (same precision as the original code but not bitwise identical to it, deterministic)",
        ("mkdit", "served"),
        doc=(
            "mkdit.py and forward/rf3_mk_dit_addon/mkdit/{mk2,mkrf3}.py (used in fast mode, "
            "replaced by dtk in big mode)"
        ),
    ),
    "confhoist": Lever(
        "confhoist",
        None,
        PACKAGE,
        ("confhoist.py",),
        "preprocesses the shared inputs of the confidence head once per prediction and reuses them "
        "for every diffusion sample",
        CLASS_FORWARD,
        "Tier 1 (bitwise identical, runs the same computation once instead of once per sample)",
        ("confhoist", "reused"),
        doc="confhoist.py (requires the source of ConfidenceHead.forward to match the expected version)",
    ),
    "confln": Lever(
        "confln",
        None,
        PACKAGE,
        ("confhoist.py",),
        "computes the three whole-tensor layer norms in the confidence head with torch.var_mean",
        CLASS_FORWARD,
        "Tier 2 (different fp32 summation order, so results may differ slightly)",
        ("confln", "calls"),
        doc="confhoist.py (_whole_layer_norm), requires confhoist",
    ),
    "mem": Lever(
        "mem",
        None,
        PACKAGE,
        ("mem.py",),
        "reduces reserved GPU memory by freeing cached blocks before and after sampling, configuring the allocator "
        "and limiting the trunk graph cache",
        CLASS_MEMORY,
        "no effect on results (changes memory allocation only)",
        ("mem", "releases"),
        doc="mem.py and opt/forward/rf3_sampler_addon/patched/rf3/graph_flags.py hoist_begin / hoist_end",
    ),
    "big_atom_pair_local": Lever(
        "big_atom_pair_local",
        "ROSETTAFOLD3_BIG_ATOM_PAIR_LOCAL",
        PACKAGE,
        ("big.py", "levers.py"),
        "builds the atom-pair conditioning P_LL in the atom transformer's windowed form instead of the dense [L, L, c] tensor "
        "(big mode only)",
        CLASS_MEMORY,
        "pointwise operations on each pair, not yet verified to match exactly",
        ("big", "atom_pair_local"),
        doc="big.py; levers.py",
    ),
    "big_opm_chunk": Lever(
        "big_opm_chunk",
        "ROSETTAFOLD3_BIG_OPM_CHUNK",
        PACKAGE,
        ("big.py", "levers.py"),
        "computes the MSA outer product mean in row blocks (big mode only)",
        CLASS_MEMORY,
        "computed separately for each pair, not yet verified to match exactly",
        ("big", "opm_chunk"),
        doc="big.py; levers.py",
    ),
    "big_cond_chunk": Lever(
        "big_cond_chunk",
        "ROSETTAFOLD3_BIG_COND_CHUNK",
        PACKAGE,
        ("big.py", "levers.py"),
        "computes the diffusion pair conditioning in row blocks (big mode only)",
        CLASS_MEMORY,
        "computed separately for each pair, not yet verified to match exactly",
        ("big", "cond_chunk"),
        doc="big.py; levers.py",
    ),
    "big_confidence_offload": Lever(
        "big_confidence_offload",
        "ROSETTAFOLD3_BIG_CONFIDENCE_OFFLOAD",
        PACKAGE,
        ("big.py", "levers.py"),
        "moves pae/pde logits to host memory and processes them one sample at a time on the GPU (big mode only)",
        CLASS_MEMORY,
        "expected to match exactly: copies tensors and runs the original code on each sample",
        ("big", "confidence_offload"),
        doc="big.py; levers.py",
    ),
    "big_transition_chunk": Lever(
        "big_transition_chunk",
        "ROSETTAFOLD3_BIG_TRANSITION_CHUNK",
        PACKAGE,
        ("big.py", "levers.py"),
        "runs the pair, MSA and single transitions in row blocks (big mode only, cannot be combined with ttr)",
        CLASS_MEMORY,
        "row blocks may select a different GEMM kernel for the linear layers, so results may differ slightly from "
        "the unchunked computation",
        ("big", "transition_chunk"),
        doc="big.py; levers.py",
    ),
    "big_feature_park": Lever(
        "big_feature_park",
        "ROSETTAFOLD3_BIG_FEATURE_PARK",
        PACKAGE,
        ("big.py", "levers.py"),
        "moves trunk-only input features to pinned host memory between uses and after the trunk (big mode only)",
        CLASS_MEMORY,
        "not yet verified to match exactly: offloaded tensors come back unchanged and the "
        "original cast is done earlier",
        ("big", "feature_park"),
        doc="big.py; levers.py",
    ),
    "big_triatt_chunk": Lever(
        "big_triatt_chunk",
        "ROSETTAFOLD3_BIG_TRIATT_CHUNK",
        PACKAGE,
        ("big.py", "levers.py"),
        "runs the trunk's triangle attention in query-row blocks (big mode only, cannot be combined with gflash)",
        CLASS_MEMORY,
        "not yet verified to match exactly: the projection GEMMs run on row blocks and may use different kernels",
        ("big", "triatt_chunk"),
        doc="big.py; levers.py",
    ),
    "rowpair": Lever(
        "rowpair",
        None,
        PACKAGE,
        ("rowpair.py", "fold.py", "stack.py"),
        "shards the pair representation by rows across GPUs (big mode only, requires --n_gpu > 1)",
        CLASS_MEMORY,
        "within fast mode tolerance but not bitwise identical, since sharding changes the summation order (not "
        "supported in exact or fast mode)",
        ("rowpair",),
        doc="rowpair.py; README.md (--n_gpu P)",
    ),
}
STRATEGY_OF: Dict[str, str] = {  # Optimization name -> strategy id.
    "graph": "F3.cuda_graph_sampler",
    "graph_safe_ops": "F3.cuda_graph_sampler",
    "hoist": "LOCAL.step_invariant_hoist",
    "fpf_trimul": "F2.fpf_trimul_fast",
    "fpf_gflash": "F1.triattn_rows",
    "fpf_ttr": "LOCAL.fused_transition",
    "fpf_apb": "LOCAL.layernorm_kernel",
    "fpf_sapb": "F3.cuda_graph_trunk",
    "fpf_tg": "F3.cuda_graph_trunk",
    "fpf_res": "F5.kernel_glue_gates",
    "fpf_xatt": "F1.triattn_exact",
    "fpf_msa": "F5.fpf_msa_kernels",
    "fpf_smsa": "F5.fpf_msa_kernels",
    "fpf_xmul": "F2.trimul",
    "fpf_xln": "LOCAL.layernorm_kernel",
    "fpf_dattn": "F5.flash_attn_dense",
    "dtk": "F5.flash_attn_dense",
    "xtr": "LOCAL.fused_transition",
    "mkdit": "LOCAL.dit_fused_kernels",
    "mem": "F7.expandable_segments",
    "confhoist": "LOCAL.step_invariant_hoist",
    "warm": "LOCAL.sampler_warm_once",
    "hostlean": "LOCAL.host_sync_removal",
    "prefetch": "F6.item_ordering_prefetch",
    "awrite": "F6.output_overlap",
    "confln": "LOCAL.layernorm_kernel",
    "big_atom_pair_local": "F7.chunked_eval",
    "big_opm_chunk": "F7.chunked_eval",
    "big_cond_chunk": "F7.chunked_eval",
    "big_transition_chunk": "F7.chunked_eval",
    "big_triatt_chunk": "F7.chunked_eval",
    "big_confidence_offload": "F7.pair_offload",
    "big_feature_park": "F7.pair_offload",
    "rowpair": _core.load("mem.ngpu").TP_LEVER,
}
IMPL_OF: Dict[str, Tuple[str, str]] = {  # Optimization name -> (implementing file or module, "kit" or "core").
    "graph": ("patched/rf3/diffusion_samplers/inference_sampler.py", "kit"),
    "graph_safe_ops": ("patched/rf3/graph_flags.py", "kit"),
    "hoist": ("patched/rf3/model/layers/af3_diffusion_transformer.py", "kit"),
    "fpf_trimul": ("opt_core.kernels.fpf_trimul_v4", "core"),
    "fpf_gflash": ("opt_core.kernels.triattn", "core"),
    "fpf_ttr": ("opt_core.kernels.transition", "core"),
    "fpf_apb": ("opt_core.kernels.lnl_fused", "core"),
    "fpf_sapb": ("rf3fpf/fpf_rf3_adapter.py", "kit"),
    "fpf_tg": ("rf3fpf/fpf_rf3_adapter.py", "kit"),
    "fpf_res": ("opt_core.kernels.transition+fpf_trimul_v4", "core"),
    "fpf_dattn": ("rf3fpf/fpf_rf3_adapter.py", "kit"),
    "fpf_xmul": ("opt_core.kernels.trimul", "core"),
    "fpf_xln": ("opt_core.kernels.ln", "core"),
    "fpf_xatt": ("opt_core.kernels.triattn", "core"),
    "fpf_msa": ("rf3fpf/fpf_rf3_msa_rows.py", "kit"),
    "fpf_smsa": ("rf3fpf/fpf_rf3_msa_rows.py", "kit"),
    "dtk": ("opt_core.kernels.dtk_kernels", "core"),
    "xtr": ("opt_core.kernels.transition", "core"),
    "mkdit": ("forward/rf3_mk_dit_addon/mkdit/mk2.py", "kit"),
    "mem": ("opt_core.mem.torch_alloc+mem.py", "core"),
    "confhoist": ("confhoist.py", "kit"),
    "warm": ("rf3_sampler_addon/patched/rf3/graph_flags.py", "kit"),
    "hostlean": ("hostlean.py", "kit"),
    "prefetch": ("prefetch.py", "kit"),
    "awrite": ("awrite.py", "kit"),
    "confln": ("confhoist.py", "kit"),
    "big_atom_pair_local": ("levers.py", "kit"),
    "big_opm_chunk": ("opt_core.mem.chunk+levers.py", "core"),
    "big_cond_chunk": ("opt_core.mem.chunk+levers.py", "core"),
    "big_transition_chunk": ("opt_core.mem.chunk+levers.py", "core"),
    "big_triatt_chunk": ("opt_core.mem.chunk+levers.py", "core"),
    "big_confidence_offload": ("opt_core.mem.offload+levers.py", "core"),
    "big_feature_park": ("opt_core.mem.offload+levers.py", "core"),
    "rowpair": ("opt_core.mem.rowpair+rowpair.py", "core"),
}
LEVERS = {n: replace(lv, strategy=STRATEGY_OF[n]) for n, lv in LEVERS.items()}
FPF_LEVERS: Dict[str, Lever] = {n: lv for n, lv in LEVERS.items() if lv.kit == FPF}


def switches() -> Tuple[str, ...]:
    return tuple(lv.switch for lv in LEVERS.values() if lv.switch)
