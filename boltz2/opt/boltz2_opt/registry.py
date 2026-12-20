"""Registry of the Boltz-2 kit's optimizations, keyed by name.

Entries describe optimizations and do not apply them. `switch` is the environment variable that the
kit reads, and `value` is its setting.
"""

from __future__ import annotations

from typing import Dict

TRUNK = "forward/trunk_levers"
DIT = "forward/dit_hoist"
ADAPTER = "boltz2_opt"

LEVERS: Dict[str, dict] = {
    # LayerNorm replacement (boltz2_opt/exactln.py).
    # every CUDA LayerNorm call of >= 2**20 elements whose ATen dispatch is the vectorized kernel
    # (the pair track's [N,N,128] LayerNorms of every Pairformer stack, incl. the ending node's
    # transposed input read strided, the MSA / template modules' C=64 ones) runs the carried
    # bit-for-bit replica of ATen's layer_norm forward (opt_core kernels.ln exactln/exactln_fwd.cu)
    # one warp per row instead of one CTA per row, the pair-track adapters' LayerNorm->bf16 cast
    # fused into its store (exactln.ln_to_bf16); smaller calls, CUDA-graph capture of an uncompiled
    # shape and autograd take torch's kernel by census word
    "exactln": {"kit": ADAPTER, "file": f"{ADAPTER}/exactln.py", "switch": "BOLTZ_EXACTLN", "value": "core", "tier": 1},
    "exactln_resid": {
        "kit": ADAPTER,
        "file": f"{ADAPTER}/exactln.py",
        "switch": "BOLTZ_EXACTLN_RESID",
        "value": "on",
        "tier": 1,
    },
    # Class-level patches of the Pairformer and MSA trunk.
    "resid": {
        "kit": TRUNK,
        "file": f"{TRUNK}/boltz_trunk_levers.py",
        "switch": "BOLTZ_LEVERS",
        "value": "resid",
        "tier": 1,
    },
    "mask2": {
        "kit": TRUNK,
        "file": f"{TRUNK}/boltz_trunk_levers.py",
        "switch": "BOLTZ_LEVERS",
        "value": "mask2",
        "tier": 1,
    },
    "flash_triattn": {
        "kit": TRUNK,
        "file": f"{TRUNK}/boltz_flash_triattn_patch.py",
        "switch": "BOLTZ_TRIATTN",
        "value": "flash",
        "tier": 2,
    },
    # CUDA graph capture, plus caching of step-invariant diffusion work.
    "graph_sampler": {
        "kit": DIT,
        "file": f"{DIT}/src/boltz_graph_patch.py",
        "switch": "BOLTZ_GRAPH_DIFFUSION",
        "value": "graph",
        "tier": 1,
    },
    "graph_trunk": {
        "kit": "forward/graph",
        "file": "forward/graph/boltz_graph_trunk.py",
        "switch": "BOLTZ_GRAPH_TRUNK",
        "value": "pf,pfnoseq,templ,sovl",
        "tier": 1,
    },
    "dit_hoist": {
        "kit": DIT,
        "file": f"{DIT}/src/boltz_dit_hoist.py",
        "switch": "BOLTZ_DIT_HOIST",
        "value": "2",
        "tier": 1,
    },
    # Diffusion sampler optimizations (boltz2_opt/sampler.py).
    "rollout": {
        "kit": ADAPTER,
        "file": f"{ADAPTER}/sampler.py",
        "switch": "BOLTZ_SAMPLER_ROLLOUT",
        "value": "graph",
        "tier": 1,
        "words": ("BOLTZ_SAMPLER_MAX_TOKENS",),
    },
    "align_jacobi64": {
        "kit": ADAPTER,
        "file": f"{ADAPTER}/sampler.py",
        "switch": "BOLTZ_SAMPLER_ALIGN",
        "value": "jacobi64",
        "tier": 2,
    },
    "align_aligncap": {
        "kit": ADAPTER,
        "file": f"{ADAPTER}/sampler.py",
        "switch": "BOLTZ_SAMPLER_ALIGN",
        "value": "aligncap",
        "tier": 1,
    },
    "dit_fused": {
        "kit": ADAPTER,
        "file": f"{ADAPTER}/sampler.py",
        "switch": "BOLTZ_SAMPLER_DIT",
        "value": "bf16",
        "tier": 2,
    },
    # Exact token-transformer scheduling and fused kernels (boltz2_opt/ditexact.py).
    "dit_par": {
        "kit": ADAPTER,
        "file": f"{ADAPTER}/ditexact.py",
        "switch": "BOLTZ_DIT_EXACT",
        "value": "par",
        "tier": 1,
    },
    "dit_mask": {
        "kit": ADAPTER,
        "file": f"{ADAPTER}/ditexact.py",
        "switch": "BOLTZ_DIT_EXACT",
        "value": "mask",
        "tier": 1,
    },
    "dit_sba": {
        "kit": ADAPTER,
        "file": f"{ADAPTER}/ditexact.py",
        "switch": "BOLTZ_DIT_EXACT",
        "value": "sba",
        "tier": 1,
    },
    "dit_smx": {
        "kit": ADAPTER,
        "file": f"{ADAPTER}/ditexact.py",
        "switch": "BOLTZ_DIT_EXACT",
        "value": "smx",
        "tier": 1,
    },
    "dit_glue": {
        "kit": ADAPTER,
        "file": f"{ADAPTER}/ditexact.py",
        "switch": "BOLTZ_DIT_EXACT",
        "value": "glue",
        "tier": 1,
    },
    # Triangle multiplication through the opt_core TriMul dispatcher.
    "fpf_trimul": {
        "kit": ADAPTER,
        "file": f"{ADAPTER}/trimul.py",
        "switch": "BOLTZ_FPF_TRIMUL",
        "value": "1",
        "tier": 2,
    },
    "fpf_trimul_exact": {
        "kit": ADAPTER,
        "file": f"{ADAPTER}/trimul.py",
        "switch": "BOLTZ_FPF_TRIMUL",
        "value": "exact",
        "tier": 1,
    },
    # Fused pair-representation kernels, and skipping the template module when all templates are dummies.
    "fused_transition": {
        "kit": ADAPTER,
        "file": f"{ADAPTER}/transition.py",
        "switch": "BOLTZ_TRANSITION",
        "value": "exact | fast | big",
        "tier": 1,
    },
    "pairblock": {
        "kit": ADAPTER,
        "file": f"{ADAPTER}/pairblock.py",
        "switch": "BOLTZ_PAIRBLOCK",
        "value": "cueq | default",
        "tier": 1,
    },
    "triattn_exact": {
        "kit": ADAPTER,
        "file": f"{ADAPTER}/triattn_exact.py",
        "switch": "BOLTZ_TRIATTN_EXACT",
        "value": "1",
        "tier": 1,
    },
    "templ_skip": {
        "kit": ADAPTER,
        "file": f"{ADAPTER}/templskip.py",
        "switch": "BOLTZ_TEMPL_SKIP",
        "value": "1",
        "tier": 1,
    },
    "pairblock_c64": {
        "kit": ADAPTER,
        "file": f"{ADAPTER}/pairblock.py",
        "switch": "BOLTZ_PAIRBLOCK_C64",
        "value": "1",
        "tier": 2,
    },
    # Fused layers for the 128-channel pair stacks.
    "pairfuse": {
        "kit": "forward/pairfuse",
        "file": "forward/pairfuse/bz_pairfuse.py",
        "switch": "BOLTZ_PAIRFUSE",
        "value": "bf16",
        "tier": 2,
    },
    # Memory optimizations.
    "xl_trans": {"kit": ADAPTER, "file": f"{ADAPTER}/big.py", "switch": "BOLTZ_XL_LEVERS", "value": "trans", "tier": 1},
    "xl_cond": {"kit": ADAPTER, "file": f"{ADAPTER}/big.py", "switch": "BOLTZ_XL_LEVERS", "value": "cond", "tier": 1},
    "xl_free": {"kit": ADAPTER, "file": f"{ADAPTER}/big.py", "switch": "BOLTZ_XL_LEVERS", "value": "free", "tier": 1},
    "relpos_lazy": {
        "kit": ADAPTER,
        "file": f"{ADAPTER}/big.py",
        "switch": "BOLTZ_XL_LEVERS",
        "value": "relpos",
        "tier": 1,
    },
    "expandable_segments": {
        "kit": ADAPTER,
        "file": f"{ADAPTER}/big.py",
        "switch": "PYTORCH_CUDA_ALLOC_CONF",
        "value": "expandable_segments:True",
        "tier": 1,
    },
    "rowpair_tp": {
        "kit": ADAPTER,
        "file": f"{ADAPTER}/rowpair.py",
        "switch": "BOLTZ_TP",
        "value": "<P>",
        "tier": 2,
        "sync_switch": "ROWPAIR_DIFF_NOISE_SYNC",
        "sync_default": "bcast",
    },
    # Atom attention in the diffusion module (forward/atom).
    "atom_keys_gather": {
        "kit": "forward/atom",
        "file": "forward/atom/src/boltz_atom.py",
        "switch": "BOLTZ_ATOM",
        "value": "keys",
        "tier": 1,
    },
    "atom_glue_hoist": {
        "kit": "forward/atom",
        "file": "forward/atom/src/boltz_atom.py",
        "switch": "BOLTZ_ATOM",
        "value": "glue",
        "tier": 1,
    },
    "atom_fused": {
        "kit": "forward/atom",
        "file": "forward/atom/src/boltz_atom_kernels.py",
        "switch": "BOLTZ_ATOM",
        "value": "fused",
        "tier": 2,
        "words": ("BOLTZ_ATOM_RELEASE",),
    },
    "atom_gemm": {
        "kit": "forward/atom",
        "file": "forward/atom/src/boltz_atom_kernels.py",
        "switch": "BOLTZ_ATOM_GEMM",
        "value": "bf16",
        "tier": 2,
    },
    # Exact optimizations of the MSA module's chunked paths, used above 384 tokens, and of model
    # construction. The chunked paths are boltz 2.2.1's code, verbatim, plus the hoists.
    "waste_chunkcast": {
        "kit": "forward/exact_speedups",
        "file": "forward/exact_speedups/boltz_waste_levers.py",
        "switch": "BOLTZ_WASTE",
        "value": "chunkcast",
        "tier": 1,
    },
    "waste_opmmask": {
        "kit": "forward/exact_speedups",
        "file": "forward/exact_speedups/boltz_waste_levers.py",
        "switch": "BOLTZ_WASTE",
        "value": "opmmask",
        "tier": 1,
    },
    "waste_opmdiv": {
        "kit": "forward/exact_speedups",
        "file": "forward/exact_speedups/boltz_waste_levers.py",
        "switch": "BOLTZ_WASTE",
        "value": "opmdiv",
        "tier": 1,
    },
    "waste_ctorskip": {
        "kit": "forward/exact_speedups",
        "file": "forward/exact_speedups/boltz_waste_levers.py",
        "switch": "BOLTZ_WASTE",
        "value": "ctorskip",
        "tier": 1,
    },
    # Fused dim-64 Transition and PairWeightedAveraging kernels.
    "msa_trans2": {"kit": ADAPTER, "file": f"{ADAPTER}/msa2.py", "switch": "BOLTZ_MSA2", "value": "trans2", "tier": 2},
    # the same kernel in stock-rounding mode (forward/msa2/trans2.py MODE=1): the stock nn.LayerNorm
    # statement, then ONE kernel = autocast's bf16 cast + fc1/fc2 slice GEMMs (tl.dot, bit-identical
    # to cuBLAS's bf16 GEMM for K=64/32/256 at every M tested on sm_90 — by a probe) + ATen's silu
    # (x/(1+expf(-x)), div.rn, libdevice expf: exhaustively bit-identical over all bf16) + bf16
    # product + fc3 slice GEMMs + the bf16 partial-sum chain, in the caller's hidden chunking (32)
    # or unchunked (K=256); RUN-TIME bit comparison: the first eager call of every (M rows, dtype,
    # chunking) class runs the stock statements and the kernel on the same operand and torch.equal's
    # them — equal serves the class for the process, unequal refuses it by name (the stock
    # statements serve it, counted by class), a class first met under capture is served by stock
    # (capture_unverified); pin refusal at apply (torch / cc); per-box test
    # tests/test_msa2_trans2.py
    "msa_trans2_exact": {
        "kit": ADAPTER,
        "file": f"{ADAPTER}/msa2.py",
        "switch": "BOLTZ_MSA2",
        "value": "trans2x",
        "tier": 1,
    },
    "msa_pwa_exact": {
        "kit": ADAPTER,
        "file": f"{ADAPTER}/msa2.py",
        "switch": "BOLTZ_MSA2",
        "value": "pwa2x",
        "tier": 1,
    },
    # Conditioning, template and MSA optimizations.
    "condproj": {
        "kit": ADAPTER,
        "file": "forward/conf/cond_levers.py",
        "switch": "BOLTZ_CONF",
        "value": "condproj",
        "tier": 2,
    },
    "tfeat": {
        "kit": ADAPTER,
        "file": "forward/conf/template_levers.py",
        "switch": "BOLTZ_CONF",
        "value": "tfeat",
        "tier": 1,
    },
    "tdummy": {
        "kit": ADAPTER,
        "file": "forward/conf/template_levers.py",
        "switch": "BOLTZ_CONF",
        "value": "tdummy",
        "tier": 1,
    },
    "fpf_opm": {
        "kit": ADAPTER,
        "file": f"{ADAPTER}/msa_kernels.py",
        "switch": "BOLTZ_FPF_MSA",
        "value": "opm",
        "tier": 2,
    },
    # Background output writing, input prefetching and fused pair-weighted averaging.
    "writer_overlap": {
        "kit": ADAPTER,
        "file": f"{ADAPTER}/writer.py",
        "switch": "BOLTZ_WRITER",
        "value": "overlap",
        "tier": 1,
    },
    "prefetch": {
        "kit": ADAPTER,
        "file": f"{ADAPTER}/prefetch.py",
        "switch": "BOLTZ_PREFETCH",
        "value": "persistent",
        "tier": 1,
    },
    "fpf_pwa": {
        "kit": ADAPTER,
        "file": f"{ADAPTER}/msa_kernels.py",
        "switch": "BOLTZ_FPF_MSA",
        "value": "pwa",
        "tier": 2,
    },
    # Reduced-precision options where upstream runs fp32.
    "dit_tf32": {
        "kit": ADAPTER,
        "file": f"{ADAPTER}/precision.py",
        "switch": "BOLTZ_PRECISION",
        "value": "dit_tf32",
        "tier": 2,
    },
    "dit_bf16": {
        "kit": ADAPTER,
        "file": f"{ADAPTER}/precision.py",
        "switch": "BOLTZ_PRECISION",
        "value": "dit_bf16",
        "tier": 2,
    },
    "dit_attn_bf16": {
        "kit": ADAPTER,
        "file": f"{ADAPTER}/precision.py",
        "switch": "BOLTZ_PRECISION",
        "value": "dit_attn_bf16",
        "tier": 2,
    },
    "seq_bf16": {
        "kit": ADAPTER,
        "file": f"{ADAPTER}/precision.py",
        "switch": "BOLTZ_PRECISION",
        "value": "seq_bf16",
        "tier": 2,
    },
}


# Strategy ID, origin (`kit` or `core`) and implementation of each optimization.
LEVER_IDS: Dict[str, dict] = {
    "resid": {"strategy": "LOCAL.boltz2.eval_residual_fold", "origin": "kit"},
    "mask2": {"strategy": "LOCAL.boltz2.trivial_mask_elision", "origin": "kit"},
    "flash_triattn": {
        "strategy": "F1.flash_triatt",
        "origin": "core",
        "impl": "opt_core.attn.pair_fused:core(default|k2b|flash_triattn)",
    },
    "graph_sampler": {"strategy": "F3.cuda_graph_sampler", "origin": "kit"},
    "dit_hoist": {"strategy": "LOCAL.step_invariant_hoist", "origin": "kit"},
    "fpf_trimul": {"strategy": "F2.fpf_trimul_fast", "origin": "core", "impl": "opt_core.trimul:by_word(fast|big)"},
    "fpf_trimul_exact": {"strategy": "F2.fpf_trimul_exact", "origin": "core", "impl": "opt_core.trimul:by_word(exact)"},
    "fused_transition": {"strategy": "LOCAL.fused_transition", "origin": "core", "impl": "opt_core.kernels.transition"},
    "pairblock": {
        "strategy": "F1.triatt_lean_exact",
        "origin": "core",
        "impl": "opt_core.attn.pair_fused:tri_attn_block",
    },
    "triattn_exact": {
        "strategy": "LOCAL.boltz2.triattn_exact",
        "origin": "core",
        "impl": "opt_core.kernels.triattn:triangle_attention(word=exact)",
    },
    "templ_skip": {"strategy": "LOCAL.boltz2.templ_skip", "origin": "kit", "impl": "boltz2_opt/templskip.py"},
    "pairblock_c64": {
        "strategy": "LOCAL.boltz2.pairblock_c64",
        "origin": "core",
        "impl": "opt_core.attn.pair_fused:tri_attn_block",
    },
    "xl_trans": {"strategy": "F7.chunked_eval", "origin": "core", "impl": "opt_core.mem.chunk:pair_transition_chunked"},
    "xl_cond": {"strategy": "F7.chunked_eval", "origin": "core", "impl": "opt_core.mem.chunk:chunk_rows"},
    "xl_free": {"strategy": "F7.chunked_eval", "origin": "kit", "impl": f"{ADAPTER}.big:xl_free"},
    "relpos_lazy": {"strategy": "F7.chunked_eval", "origin": "kit", "impl": f"{ADAPTER}.big:relpos_lazy"},
    "expandable_segments": {"strategy": "F7.expandable_segments", "origin": "core", "impl": "opt_core.mem.allocator"},
    "rowpair_tp": {"strategy": "F7.tensor_parallel", "origin": "core", "impl": "opt_core.mem.rowpair"},
    "fpf_opm": {
        "strategy": "LOCAL.boltz2.fused_outer_product_mean",
        "origin": "core",
        "impl": "opt_core.ops.msa_opm:forward_mask_norm",
    },
    "fpf_pwa": {
        "strategy": "LOCAL.boltz2.fused_pair_weighted_averaging",
        "origin": "core",
        "impl": "opt_core.ops.msa_pwa:forward_masked",
    },
    "exactln": {
        "strategy": "LOCAL.boltz2.exact_layer_norm_replica",
        "origin": "core",
        "impl": "opt_core.kernels.ln:exactln/exactln_fwd.cu",
    },
    "exactln_resid": {
        "strategy": "LOCAL.boltz2.exact_residual_layer_norm_fusion",
        "origin": "core",
        "impl": "opt_core.kernels.ln:exactln/exactln_fwd.cu",
    },
    "graph_trunk": {"strategy": "LOCAL.boltz2.cuda_graph_trunk", "origin": "kit"},
    "rollout": {
        "strategy": "LOCAL.boltz2.rollout_boundary_graph",
        "origin": "kit",
        "impl": f"{ADAPTER}.sampler:rollout",
    },
    "align_jacobi64": {
        "strategy": "LOCAL.boltz2.align_jacobi64",
        "origin": "kit",
        "impl": f"{ADAPTER}.sampler:align_jacobi64",
    },
    "align_aligncap": {
        "strategy": "LOCAL.boltz2.align_aligncap",
        "origin": "kit",
        "impl": f"{ADAPTER}.sampler:align_aligncap",
    },
    "dit_fused": {"strategy": "LOCAL.boltz2.dit_fused_bf16", "origin": "kit", "impl": f"{ADAPTER}.sampler:dit_fused"},
    "dit_par": {
        "strategy": "LOCAL.boltz2.dit_parallel_branches",
        "origin": "kit",
        "impl": "forward/ditexact/src/dx_token.py:Schedule",
    },
    "dit_mask": {
        "strategy": "LOCAL.boltz2.dit_token_mask_elision",
        "origin": "kit",
        "impl": "forward/ditexact/src/dx_token.py:Schedule",
    },
    "dit_sba": {
        "strategy": "LOCAL.boltz2.dit_fused_scale_bias_mask",
        "origin": "kit",
        "impl": "forward/ditexact/src/dx_token.py:scale_bias_mask",
    },
    "dit_smx": {
        "strategy": "LOCAL.boltz2.dit_fused_softmax_replica",
        "origin": "kit",
        "impl": "forward/ditexact/src/dx_token.py:softmax_scale_bias_mask",
    },
    "dit_glue": {
        "strategy": "LOCAL.boltz2.dit_fused_glue_replicas",
        "origin": "kit",
        "impl": "forward/ditexact/src/dx_token.py:glue_affine",
    },
    "pairfuse": {"strategy": "LOCAL.boltz2.pairfuse", "origin": "kit", "impl": "forward/pairfuse/bz_pairfuse.py"},
    "atom_keys_gather": {
        "strategy": "LOCAL.boltz2.onehot_gather",
        "origin": "kit",
        "impl": "forward/atom/src/boltz_atom.py:GatherToKeys",
    },
    "atom_glue_hoist": {
        "strategy": "LOCAL.step_invariant_hoist",
        "origin": "kit",
        "impl": "forward/atom/src/boltz_atom.py:_encoder_glue",
    },
    "atom_fused": {
        "strategy": "LOCAL.dit_fused_kernels",
        "origin": "kit",
        "impl": "forward/atom/src/boltz_atom_kernels.py",
    },
    "atom_gemm": {
        "strategy": "F4.bf16_weight_precast",
        "origin": "kit",
        "impl": "forward/atom/src/boltz_atom_kernels.py:_mm",
    },
    "waste_chunkcast": {
        "strategy": "LOCAL.boltz2.msa_chunk_cast_hoist",
        "origin": "kit",
        "impl": "forward/exact_speedups/boltz_waste_levers.py:_make_pwa_forward",
    },
    "waste_opmmask": {
        "strategy": "LOCAL.boltz2.opm_num_mask_hoist",
        "origin": "kit",
        "impl": "forward/exact_speedups/boltz_waste_levers.py:_make_opm_forward",
    },
    "waste_opmdiv": {
        "strategy": "LOCAL.boltz2.opm_div_into_contiguous",
        "origin": "kit",
        "impl": "forward/exact_speedups/boltz_waste_levers.py:_make_opm_forward",
    },
    "waste_ctorskip": {
        "strategy": "LOCAL.boltz2.constructor_init_draws_only",
        "origin": "kit",
        "impl": "forward/exact_speedups/boltz_waste_levers.py:_trunc_normal_init_rng_only",
    },
    "msa_trans2": {
        "strategy": "LOCAL.boltz2.fused_transition64",
        "origin": "kit",
        "impl": "forward/msa2/trans2.py:transition64",
    },
    "msa_trans2_exact": {
        "strategy": "LOCAL.boltz2.fused_transition64_exact",
        "origin": "kit",
        "impl": "forward/msa2/trans2.py:transition64",
    },
    "msa_pwa_exact": {
        "strategy": "LOCAL.boltz2.fused_pair_weighted_averaging_exact",
        "origin": "core",
        "impl": "opt_core.ops.msa_pwa2:pwa_forward",
    },
    "condproj": {
        "strategy": "LOCAL.boltz2.cond_shared_ln_folded_projection",
        "origin": "kit",
        "impl": "forward/conf/cond_levers.py:forward_condproj",
    },
    "tfeat": {
        "strategy": "LOCAL.boltz2.template_featurize_hoist",
        "origin": "kit",
        "impl": "forward/conf/template_levers.py:forward_conf",
    },
    "tdummy": {
        "strategy": "LOCAL.boltz2.template_all_dummy_elision",
        "origin": "kit",
        "impl": "forward/conf/template_levers.py:forward_conf",
    },
    "writer_overlap": {"strategy": "LOCAL.boltz2.writer_overlap", "origin": "kit", "impl": f"{ADAPTER}.writer"},
    "prefetch": {"strategy": "LOCAL.boltz2.persistent_featurizer", "origin": "kit", "impl": f"{ADAPTER}.prefetch"},
    "dit_tf32": {
        "strategy": "LOCAL.boltz2.precision_dit_tf32",
        "origin": "kit",
        "impl": "forward/precision/boltz2_precision.py:_dm_call",
    },
    "dit_bf16": {
        "strategy": "LOCAL.boltz2.precision_dit_bf16",
        "origin": "kit",
        "impl": "forward/precision/boltz2_precision.py:_dm_call",
    },
    "dit_attn_bf16": {
        "strategy": "LOCAL.boltz2.precision_dit_attn_bf16",
        "origin": "kit",
        "impl": "forward/precision/boltz2_precision.py:_apb_token_bf16",
    },
    "seq_bf16": {
        "strategy": "LOCAL.boltz2.precision_seq_bf16",
        "origin": "kit",
        "impl": "forward/precision/boltz2_precision.py:_apb_call",
    },
}
for _name, _row in LEVERS.items():
    _ident = LEVER_IDS[_name]
    _row["strategy"], _row["origin"] = _ident["strategy"], _ident["origin"]
    _row["impl"] = _ident.get("impl", _row["file"])
MEMORY_LEVERS = tuple(n for n, r in LEVERS.items() if r["file"] == f"{ADAPTER}/big.py")


def tier_of(levers) -> int:
    """Return the highest tier among `levers`, or 0 if there are none."""
    if not levers:
        return 0
    return max(LEVERS[n]["tier"] for n in levers)
