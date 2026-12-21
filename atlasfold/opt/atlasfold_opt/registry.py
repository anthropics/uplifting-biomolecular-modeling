"""Registry of the optimizations in modes.MODES and where each one applies.

`expected` lists fallback reasons that the end-of-run checks allow.
"""

from typing import Dict

KIT = "atlasfold"
TU = "atlasfold.model.network.primitives.triangle_update"

LEVERS: Dict[str, dict] = {
    "alloc_expandable": dict(
        cls="exact",
        strategy="F7.expandable_segments",
        module="atlasfold_opt.hooks.alloc_expandable",
        provider=(
            "opt_core.mem.torch_alloc.write_conf (sets PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True in the "
            "running allocator and in os.environ for worker processes)"
        ),
        site="the CUDA caching allocator of the kit process (an allocator setting; no model code is changed)",
        expected=("AFO_ALLOC_EXPANDABLE=0", "user_conf:", "graph_lever_in_row:", "write:"),
    ),
    "trimul_exact": dict(
        cls="exact",
        strategy="F2.trimul",
        provider=(
            "opt_core.kernels.trimul: triangle multiplication with a bit-identical kernel where verified, otherwise "
            "the original cuEquivariance kernel"
        ),
        site=(
            f"{TU}:TriangleMultiplicationOutgoing.forward + TriangleMultiplicationIncoming.forward "
            "(triangle_update.py L141-201 / L228-290; the cuequiv branch)"
        ),
        expected=(
            "mode_stock", "backend_torch", "device:", "rank:", "cueq:", "torch_math:", "native_exact:",
            "tx_sm90a_exact:",
        ),
    ),
    "trimul_v4": dict(
        cls="fast",
        strategy="F2.trimul",
        provider=(
            "opt_core.kernels.trimul: triangle multiplication with the fastest supported kernel for fast or big mode"
        ),
        site=f"{TU}:TriangleMultiplicationOutgoing.forward + TriangleMultiplicationIncoming.forward",
        expected=(
            "mode_stock", "backend_torch", "device:", "rank:", "v4:", "native:", "tx_sm90a:",
            "esm_v5_fwd:", "esm_v61:", "esm_shapes:", "cueq:", "torch_math:",
        ),
    ),
    "flash_triattn": dict(
        cls="fast",
        strategy="F1.flash_triattn",
        module="atlasfold_opt.hooks.triatt",
        provider=(
            "opt_core.kernels.triattn (uses the tuned kernel for the mode, fast or big, by GPU, "
            "dtype, D, H, N and call form)"
        ),
        site=f"{TU}:cueq_tri_attn (L94-116; called by TriangleAttentionStartingNode/EndingNode.forward L483-491)",
        expected=(
            "stock_row:", "rank", "no_calls", "no_cell:", "no_row:", "unknown_word:", "dtype_", "arch:", "head_dim_",
            "single_head", "no_candidate_admitted",
        ),
    ),
    "triatt_block": dict(
        cls="fast",
        strategy="LOCAL.atlasfold.triatt_block",
        module="atlasfold_opt.hooks.triatt_block",
        provider="opt_core.attn.pair_fused impl=fpf core=<triattn_core pick | default> ln=fused",
        site=(
            f"{TU}:TriangleAttentionStartingNode.forward + TriangleAttentionEndingNode.forward (triangle_update.py "
            "L314-399 / L425-515; the whole block: LN, qkv|g|bias, attention, gate, output)"
        ),
        expected=("backend_torch", "training", "dtype:", "rank", "c:", "below_min_tokens", "cpu", "no-cell:"),
    ),
    "triattn_core": dict(
        cls="fast",
        strategy="LOCAL.atlasfold.triattn_core",
        module="atlasfold_opt.hooks.triattn_core",
        provider=(
            "opt_core.kernels.triattn through opt_core.attn.pair_fused core='tier:<mode>' (the tuned kernel by GPU, "
            "dtype, D, H, keys and mask form)"
        ),
        site=(
            f"{TU}:TriangleAttentionStartingNode.forward + TriangleAttentionEndingNode.forward through "
            "triatt_block (hooks/pair_cells.core_pick selects the attention core for the calls that triatt_block "
            "handles; no patch site of its own)"
        ),
        requires=("triatt_block",),
        expected=("index_2p31", "no_calls"),
    ),
    "triattn_exact": dict(
        cls="exact",
        strategy="LOCAL.atlasfold.triattn_exact",
        module="atlasfold_opt.hooks.triattn_exact",
        provider="opt_core.kernels.triattn: triangle attention with output identical to the original cuEquivariance op",
        site=(
            f"{TU}:cueq_tri_attn (the cuequiv branch of TriangleAttentionStartingNode / EndingNode.forward; in fast "
            "mode it runs beneath triatt_block and above flash_triattn)"
        ),
        expected=(
            "stock_row:", "dtype_", "arch:", "rank", "head_dim_", "single_head", "no_candidate_admitted",
            "no_calls", "tier_beneath:",
        ),
    ),
    # the exact-class construction of the fused triangle-attention surround (prologue and epilogue
    # kernels around the stock attention call): the module's own LayerNorm as installed (stock,
    # ln_bf16's or exactln's), then opt_core.attn.pair_fused.tri_attn_block(ln='stock', x_ln=<it>,
    # residual=False) — ONE prologue kernel x_ln -> q|k|v|g|pair bias with stock rounding, the STOCK
    # attention call (module-global cueq_tri_attn, looked up per call), ONE epilogue kernel
    # sigmoid(g)*o @ W_o — byte-identical to the stock statement; bf16 z at c_z=128, 4x32 heads, N
    # >= AFO_TRIATT_BLOCK_EXACT_MIN_TOKENS (512) and B*N*N <= AFO_TRIATT_BLOCK_EXACT_MAX_ROWS
    # (1280^2, the largest byte-checked call) on cc 9.0; cc 8.0 under the measured row-count rule
    # (hooks/card_rows.py); other cards arch:smNN; cells = the core table's fpf prologue / epilogue
    # rows at (128, 4, 32)
    "triatt_block_exact": dict(
        cls="exact",
        strategy="LOCAL.atlasfold.triatt_block_exact",
        module="atlasfold_opt.hooks.triatt_block_exact",
        provider=(
            "opt_core.attn.pair_fused impl=fpf ln=stock core=<the original cueq_tri_attn call: the original "
            "cuEquivariance op or the exact kernel of triattn_exact>"
        ),
        site=(
            f"{TU}:TriangleAttentionStartingNode.forward + TriangleAttentionEndingNode.forward (optimizes the code "
            "around the original attention call)"
        ),
        expected=(
            "backend_torch", "training", "dtype:", "rank", "c:", "below_min_tokens", "above_proven_rows", "cpu",
            "arch:", "card_rows:", "no-cell:", "below_min_rows", "above_max_rows", "trailing_piece",
        ),
    ),
    "pair_block_residual": dict(
        cls="fast",
        strategy="LOCAL.atlasfold.pair_block_residual",
        module="atlasfold_opt.hooks.pair_block_residual",
        provider="opt_core.attn.pair_fused impl=fpf residual=True (tri_attn_block epilogue + transition epilogue)",
        site=(
            "atlasfold.model.network.block:PairBlock.forward (block.py L240-283: the pair-to-pair step's z += "
            "tri_attn_start / tri_attn_end / transition_z adds and z * pair_mask)"
        ),
        requires=("triatt_block", "pair_transition"),
        expected=("backend_torch", "training", "dtype:", "rank", "c:", "below_min_tokens", "cpu", "no_calls"),
    ),
    "pair_transition": dict(
        cls="fast",
        strategy="LOCAL.atlasfold.pair_transition",
        module="atlasfold_opt.hooks.pair_transition_fused",
        provider="opt_core.kernels.transition: pair transition with the tuned kernel for fast or big mode",
        site=(
            "atlasfold.model.network.primitives.transition:Transition.forward (outermost: installed after "
            "conf_transition_chunk, pair_transition_chunk and transition_exact, and wraps them)"
        ),
        expected=("training", "dtype:", "rank", "c:", "factor:", "cpu", "stock_row:", "refused:"),
    ),
    "lm_sdpa": dict(
        cls="fast",
        strategy="LOCAL.atlasfold.lm_sdpa",
        site=(
            "atlaslm.layers.attention:MultiHeadAttention.forward (L97-105: eager logits kept for export; softmax*V "
            "via F.scaled_dot_product_attention)"
        ),
        expected=("no_logits_requested",),
    ),
    "transition_exact": dict(
        cls="exact",
        strategy="LOCAL.fused_transition",
        module="atlasfold_opt.hooks.transition_exact",
        provider=(
            "opt_core.kernels.transition: transition with the kernel selected for the mode, "
            "keeping the original LayerNorm"
        ),
        site="atlasfold.model.network.primitives.transition:Transition.forward (optimizes the SwiGLU transitions)",
        expected=("training", "dtype:", "rank", "cpu", "stock_row:", "refused:", "above_proven_rows", "no_calls"),
    ),
    "ln_bf16": dict(
        cls="exact",
        strategy="LOCAL.atlasfold.ln_bf16",
        module="atlasfold_opt.hooks.ln_bf16",
        site="atlasfold.model.network.primitives.normalization:LayerNorm.forward (L31-43)",
        expected=("fp32_input", "fp32_params", "cpu"),
    ),
    "diffusion_fp16": dict(
        cls="fast",
        strategy="LOCAL.atlasfold.diffusion_fp16",
        site=(
            "atlasfold.model.network.diffusion_head:DiffusionHead.sample (model.py L316-319 "
            "disables autocast around it)"
        ),
        expected=(),
    ),
    "atom_sdpa": dict(
        cls="fast",
        strategy="LOCAL.atlasfold.atom_sdpa",
        module="atlasfold_opt.hooks.atom_sdpa",
        site="atlasfold.model.network.attention:Attention.forward (rank-5 calls from the atom encoder and decoder)",
        expected=("disabled", "rank", "high_precision", "kv_lead", "bias_form"),
    ),
    "atom_tf32": dict(
        cls="fast",
        strategy="LOCAL.atlasfold.atom_tf32",
        module="atlasfold_opt.hooks.atom_tf32",
        site=(
            "atlasfold.model.network.atom_attention:AtomAttentionStack.forward (called by AtomEncoder and "
            "AtomDecoder) + rel_pos_encoding:AtomRelativePositionEncoding.forward (guard)"
        ),
        expected=("disabled", "cpu", "cc<8"),
    ),
    "denoiser_graph": dict(
        cls="fast",
        strategy="LOCAL.atlasfold.denoiser_graph",
        module="atlasfold_opt.hooks.denoiser_graph",
        site=(
            "atlasfold.model.network.diffusion_head:DiffusionModule.forward (L122-181) + DiffusionHead.sample "
            "(L283-373: one CUDA graph per sampling run)"
        ),
        expected=("above_gate", "cpu"),
    ),
    "graph_reuse": dict(
        cls="fast",
        strategy="LOCAL.atlasfold.graph_reuse",
        module="atlasfold_opt.hooks.graph_reuse",
        requires=("denoiser_graph",),
        site=(
            "atlasfold_opt.hooks.denoiser_graph:RollOut (hook points adopt, before_capture, after_capture and owns, "
            "through ROLLOUT_FACTORY) + atlasfold.model.model(_multimer):AtlasFold(_Multimer).inference (before the "
            "trunk, drops graphs kept for another (B, L))"
        ),
        expected=("first", "key", "disabled"),
    ),
    "pae_stream": dict(
        cls="exact",
        strategy="LOCAL.atlasfold.pae_stream",
        module="atlasfold_opt.hooks.pae",
        site=(
            "atlasfold.model.network.confidence_head:ConfidenceHead_Monomer.forward + "
            "atlasfold.model.utils.confidence_metrics:compute_pae/compute_ptm"
        ),
    ),
    "pae_stream_m": dict(
        cls="exact",
        strategy="LOCAL.atlasfold.pae_stream_m",
        module="atlasfold_opt.hooks.pae_multimer",
        site=(
            "atlasfold.model.network.confidence_head:ConfidenceHead_Multimer.forward + "
            "atlasfold.model.utils.confidence_metrics:compute_pde/compute_*_from_probs"
        ),
    ),
    "conf_transition_chunk": dict(
        cls="exact",
        strategy="LOCAL.atlasfold.conf_transition_chunk",
        module="atlasfold_opt.hooks.transition_chunk",
        site=(
            "atlasfold.model.network.primitives.transition:Transition.forward (only under "
            "ConfidenceHead_{Monomer,Multimer}.forward)"
        ),
    ),
    "pair_transition_chunk": dict(
        cls="exact",
        strategy="LOCAL.atlasfold.pair_transition_chunk",
        module="atlasfold_opt.hooks.transition_chunk",
        site=(
            "atlasfold.model.network.primitives.transition:Transition.forward outside the confidence heads (LMStack "
            "+ Pairformer blocks block.py L281, diffusion PairConditioning transitions diffusion_transformer.py L137)"
        ),
    ),
    "distogram_offload": dict(
        cls="exact",
        strategy="LOCAL.atlasfold.distogram_offload",
        module="atlasfold_opt.hooks.distogram",
        site="atlasfold.model.network.distogram_head:DistogramHead.forward",
    ),
    "relpos_lazy": dict(
        cls="exact",
        strategy="LOCAL.atlasfold.relpos_lazy",
        module="atlasfold_opt.hooks.relpos",
        site=(
            "atlasfold.model.model:AtlasFold.compute_rel_pos_encoding (+multimer) -> LinearNoBias.forward / "
            "PairConditioning.forward / AtomAttentionStack.forward"
        ),
    ),
    "sampler_hostsync": dict(
        cls="exact",
        strategy="LOCAL.atlasfold.sampler_hostsync",
        module="atlasfold_opt.hooks.sampler_hostsync",
        site=(
            "atlasfold.model.network.diffusion_head:DiffusionHead.sample (reduces host synchronization during sampling)"
        ),
        expected=("disabled",),
    ),
    "sampler_hoist": dict(
        cls="exact",
        strategy="LOCAL.atlasfold.sampler_hoist",
        module="atlasfold_opt.hooks.sampler_hoist",
        site=(
            "atlasfold.model.network.diffusion_head:DiffusionHead.sample (reuses conditioning state "
            "within each sampling run)"
        ),
        expected=("disabled", "atom_bias:atom_sdpa"),
    ),
    "exactln": dict(
        cls="exact",
        strategy="LOCAL.atlasfold.exactln",
        module="atlasfold_opt.hooks.exactln",
        provider=(
            "opt_core.kernels.ln: LayerNorm with a bit-identical kernel in exact mode or a tuned "
            "kernel in fast and big modes"
        ),
        site=(
            "atlasfold.model.network.primitives.normalization:LayerNorm.forward (optimizes LayerNorm "
            "calls throughout the model)"
        ),
        expected=(
            "disabled", "cpu", "dtype:", "param_form", "normalized_shape", "stock_row:", "no_affine:",
            "refused:", "no_core:",
        ),
    ),
    "atom_kdedup": dict(
        cls="exact",
        strategy="LOCAL.atlasfold.atom_kdedup",
        module="atlasfold_opt.hooks.atom_kdedup",
        site=(
            "atlasfold.model.network.attention:CrossAttention.forward (avoids duplicate key and value "
            "computation in atom cross attention)"
        ),
        expected=("disabled", "below_exact_min_rows"),
    ),
    "dit_apb": dict(
        cls="fast",
        strategy="LOCAL.atlasfold.dit_apb",
        module="atlasfold_opt.hooks.dit_apb",
        provider="opt_core.kernels.apb: diffusion transformer attention with the tuned kernel for the mode",
        site=(
            "atlasfold.model.network.attention:Attention.forward, the rank-4 [B,N,L,c] calls of the diffusion "
            "transformer (rank-3 and rank-5 calls pass through unchanged)"
        ),
        expected=(
            "disabled", "rank", "high_precision", "kv_lead", "bias_form", "cpu", "no_core", "stock_row:", "refused:",
        ),
    ),
    "atom_bf16": dict(
        cls="fast",
        strategy="LOCAL.atlasfold.atom_bf16",
        module="atlasfold_opt.hooks.atom_bf16",
        site=(
            "atlasfold.model.network.atom_attention:AtomAttentionStack.forward (called by AtomEncoder and "
            "AtomDecoder) + atlasfold.model.network.rel_pos_encoding:AtomRelativePositionEncoding.forward (guard)"
        ),
        expected=("disabled", "cpu"),
    ),
    "atom_rows": dict(
        cls="fast",
        strategy="LOCAL.atlasfold.atom_rows",
        module="atlasfold_opt.hooks.atom_rows",
        site=(
            "atlasfold.model.network.diffusion_transformer:ConditionedTransitionBlock.forward (optimizes the "
            "conditioned transition of the atom blocks)"
        ),
        expected=("disabled", "cpu", "rank"),
    ),
    "lever_report": dict(
        cls="exact",
        strategy="LOCAL.atlasfold.lever_report",
        site="atexit",
        expected=(),
    ),
    "output_overlap": dict(
        cls="exact",
        strategy="LOCAL.atlasfold.output_overlap",
        module="atlasfold_opt.hooks.output_overlap",
        site=(
            "atlasfold.runner_multimer:MultimerFoldingRunner.fold_iter_batch (runs the host-side work of each "
            "multimer batch in a worker process)"
        ),
        expected=("disabled", "runner:monomer", "patched"),
    ),
}


def describe(name: str) -> dict:
    if name not in LEVERS:
        raise KeyError(f"unknown optimization {name!r}, expected one of {sorted(LEVERS)}")
    return dict(LEVERS[name], name=name)
