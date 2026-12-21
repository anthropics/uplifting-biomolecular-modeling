"""Registry of this kit's optimizations: kind, family and files touched.

This module applies nothing itself. Paths in `touches` are relative to opt/forward/, and a `core:`
path is relative to the opt_core package.
"""

from __future__ import annotations

KIT = "af3t"  # Kit directory with the model, API and kernels.
PKG = "../af3_torch_opt"  # This package, relative to opt/forward/.
DTK = "dtk"  # Directory with the fused diffusion transformer.
CORE = "core:"  # Prefix for paths inside the opt_core package.

LEVERS = {
    "bf16w": {"kind": "runtime", "family": "F4", "touches": [f"{KIT}/af3_torch/af3_torch_api.py"]},
    "trimul": {
        "kind": "kernel",
        "family": "F2",
        "touches": [f"{KIT}/kernels/af3_kernels.py", f"{CORE}kernels/trimul/"],
    },
    "triattn": {
        "kind": "kernel",
        "family": "F1",
        "touches": [
            f"{KIT}/kernels/af3_kernels.py",
            f"{CORE}kernels/triattn/",
            f"{CORE}kernels/flash_triattn.py",
            f"{CORE}kernels/fpf_triatt_k2b/",
        ],
    },
    "resid_fold": {
        "kind": "kernel",
        "family": "F5",
        "touches": [f"{KIT}/kernels/af3_kernels.py", f"{CORE}kernels/fpf_trimul_v4/", f"{CORE}kernels/transition/"],
    },
    # bitwise the statements it replaces (torch.equal vs lnl_fused.gate_transpose + F.linear + the
    # in-place add on the kit's adapter at 256-1216 tokens, both directions, H100; a multimer
    # input's five samples bitwise whole-forward against attn_epi off); inside triattn's bf16 class
    # against off
    "attn_epi": {
        "kind": "kernel",
        "family": "F5",
        "touches": [
            f"{KIT}/kernels/af3_kernels.py",
            f"{CORE}kernels/fpf_triatt_epi/",
            f"{CORE}attn/pair_fused_cells.json",
        ],
    },
    "tmpl_trimul": {
        "kind": "kernel",
        "family": "F2",
        "touches": [f"{KIT}/kernels/af3_kernels.py", f"{CORE}kernels/trimul/"],
    },
    "trimul_exact": {
        "kind": "kernel",
        "family": "F2",
        "touches": [f"{KIT}/kernels/af3_kernels.py", f"{CORE}kernels/trimul/", f"{CORE}kernels/trimul/af3t_form.py"],
    },
    "pwa_lnl": {
        "kind": "kernel",
        "family": "F5",
        "touches": [f"{KIT}/kernels/af3_kernels.py", f"{KIT}/kernels/third_party/lnl_fused.py"],
    },
    "pwa_msa": {
        "kind": "kernel",
        "family": "F5",
        "touches": [f"{KIT}/kernels/af3_kernels.py", f"{KIT}/kernels/third_party/lnl_fused.py"],
    },
    "opm": {
        "kind": "kernel",
        "family": "F5",
        "touches": [f"{KIT}/kernels/af3t_msa.py", f"{KIT}/kernels/third_party/af3t_opm.py"],
    },
    # tier 2 (same class: bf16 operands, fp32 accumulation, the stock graph's rounding points;
    # accumulation order differs from cuBLAS's); never in exact (exact's transition = xfold's own
    # kernels + lever glu_proj, bitwise)
    "transition": {
        "kind": "kernel",
        "family": "LOCAL",
        "touches": [f"{KIT}/kernels/af3_kernels.py", f"{CORE}kernels/transition/"],
    },
    # bitwise (the stock kernels' rounding points and accumulation order; a shape whose cuBLAS
    # statement differs is served by stock, by name)
    "glu_proj": {
        "kind": "kernel",
        "family": "LOCAL",
        "touches": [f"{KIT}/kernels/af3_kernels.py", f"{KIT}/kernels/af3t_glu_proj.py"],
    },
    "apb": {
        "kind": "kernel",
        "family": "F5",
        "touches": [
            f"{KIT}/kernels/af3_kernels.py",
            f"{DTK}/dtk_modules.py",
            f"{CORE}kernels/apb/__init__.py",
            f"{CORE}kernels/apb_attn.py",
        ],
    },
    "stepgraph": {
        "kind": "runtime",
        "family": "F3",
        "touches": [f"{KIT}/af3_torch/xfold/nn/diffusion_head.py", f"{KIT}/af3_torch/af3_torch_api.py"],
    },
    "hoist": {
        "kind": "runtime",
        "family": "F3",
        "touches": [f"{KIT}/af3_torch/af3_torch_api.py", f"{KIT}/af3_torch/xfold/nn/diffusion_head.py"],
    },
    "compile": {"kind": "runtime", "family": "F3", "touches": [f"{KIT}/af3_torch/af3_torch_api.py"]},
    "sbatch": {
        "kind": "runtime",
        "family": "LOCAL",
        "touches": [
            f"{KIT}/af3_torch/xfold/alphafold3.py",
            f"{KIT}/af3_torch/xfold/nn/diffusion_head.py",
            f"{KIT}/af3_torch/xfold/nn/diffusion_transformer.py",
            f"{KIT}/af3_torch/xfold/nn/atom_cross_attention.py",
            f"{DTK}/dtk_modules.py",
            f"{KIT}/af3_torch/af3_torch_api.py",
            f"{PKG}/canonical_noise.py",
            CORE + "attn/apb_core.py",
            CORE + "kernels/apb_attn.py",
        ],
    },
    # the kernels' stated class: fp32 in / out, TF32 round-to-nearest tensor-core dots (cuBLAS-TF32
    # class), fp32 softmax — at or inside the bf16-autocast route's distance from an fp32 reference
    # (tests/test_atom_window.py); not bitwise vs off
    "atom_window": {
        "kind": "kernel",
        "family": "F5",
        "touches": [
            f"{CORE}kernels/atom_window.py",
            f"{KIT}/af3_torch/xfold/nn/diffusion_transformer.py",
            f"{KIT}/af3_torch/xfold/nn/diffusion_head.py",
            f"{KIT}/af3_torch/xfold/nn/atom_cross_attention.py",
            f"{KIT}/af3_torch/af3_torch_api.py",
        ],
    },
    "token_agg": {
        "kind": "kernel",
        "family": "F5",
        "touches": [
            f"{DTK}/af3t_token_agg.py",
            f"{KIT}/af3_torch/xfold/nn/atom_cross_attention.py",
            f"{KIT}/af3_torch/af3_torch_api.py",
        ],
    },
    "atom_rows": {
        "kind": "runtime",
        "family": "LOCAL",
        "touches": [f"{KIT}/af3_torch/xfold/nn/diffusion_transformer.py", f"{KIT}/af3_torch/af3_torch_api.py"],
    },
    "prologue": {
        "kind": "runtime",
        "family": "LOCAL",
        "touches": [
            f"{KIT}/af3_torch/xfold/alphafold3.py",
            f"{KIT}/af3_torch/xfold/nn/diffusion_head.py",
            f"{KIT}/af3_torch/af3_torch_api.py",
        ],
    },
    "dtk": {
        "kind": "kernel",
        "family": "LOCAL",
        "touches": [f"{DTK}/dtk_modules.py", f"{PKG}/forward.py", f"{CORE}kernels/dtk_kernels.py"],
    },
    "template_dedupe": {
        "kind": "runtime",
        "family": "LOCAL",
        "touches": [f"{PKG}/template_dedupe.py", f"{KIT}/af3_torch/xfold/nn/template.py"],
    },
    "dev_scalars": {
        "kind": "runtime",
        "family": "F6",
        "touches": [
            f"{PKG}/dev_scalars.py",
            f"{KIT}/af3_torch/xfold/geometry.py",
            f"{KIT}/af3_torch/xfold/alphafold3.py",
        ],
    },
    "tri_layout": {
        "kind": "runtime",
        "family": "F2",
        "touches": [f"{PKG}/tri_layout.py", f"{KIT}/af3_torch/xfold/nn/triangle_multiplication.py"],
    },
    "ln_rows": {
        "kind": "runtime",
        "family": "F5",
        "touches": [f"{PKG}/ln_rows.py", f"{KIT}/af3_torch/xfold/fastnn/layer_norm.py"],
    },
    "attn_layout": {
        "kind": "runtime",
        "family": "F2",
        "touches": [
            f"{PKG}/attn_layout.py",
            f"{KIT}/af3_torch/xfold/nn/attention.py",
            f"{KIT}/af3_torch/xfold/fastnn/attention.py",
        ],
    },
    # fused gating glue: the pair stack's `x *= mask`, `torch.sigmoid(gate)`, `x *= sig` statements
    # (triangle multiplication: two gates per call; grid self-attention: one) as one Triton kernel
    # per group with the stock rounding points — the masked product rounded to bf16, the sigmoid on
    # libdevice's expf (the function ATen's kernel calls) rounded to bf16, then the gate product —
    # instead of three ATen passes over an [N, N, 128…256] tensor; composes on tri_layout /
    # attn_layout, which call it where the stock statements stand
    "gate_fuse": {
        "kind": "runtime",
        "family": "F2",
        "touches": [f"{PKG}/gate_fuse.py", f"{PKG}/tri_layout.py", f"{PKG}/attn_layout.py"],
    },
    "castcache": {"kind": "runtime", "family": "F4", "touches": [f"{PKG}/castcache.py"]},
    "canonical_noise": {
        "kind": "runtime",
        "family": "LOCAL",
        "touches": [f"{PKG}/canonical_noise.py", f"{KIT}/af3_torch/xfold/alphafold3.py"],
    },
    "prefetch": {
        "kind": "runtime",
        "family": "F6",
        "touches": [f"{PKG}/pipeline_stream.py", f"{PKG}/cli.py", f"{PKG}/featurise.py", f"{PKG}/forward.py"],
    },
    "write_behind": {
        "kind": "runtime",
        "family": "F6",
        "touches": [f"{PKG}/pipeline_stream.py", f"{PKG}/cli.py", f"{PKG}/postprocess.py", f"{PKG}/forward.py"],
    },
    "autotune_cache": {"kind": "runtime", "family": "F3", "touches": [f"{PKG}/cli.py", f"{PKG}/forward.py"]},
    "feat_par": {"kind": "runtime", "family": "F6", "touches": [f"{PKG}/pipeline_stream.py", f"{PKG}/cli.py"]},
}

# Optimizations this package applies on top of the kit's model.
PACKAGE_LEVERS = (
    "template_dedupe", "dev_scalars", "tri_layout", "ln_rows", "attn_layout", "gate_fuse", "castcache",
    "canonical_noise", "prefetch", "write_behind", "autotune_cache", "feat_par",
)

# Kit optimizations kept in `exact`, each bit-identical to `off`.
# `bf16w` is excluded because the fastnn GLU kernel reads the fp32 weights directly.
EXACT = ("stepgraph", "glu_proj", "trimul_exact")
BITWISE_EVIDENCE = {
    "bf16w": {"bitwise_vs_off": True, "bitwise_vs_stock_kernels": False, "kept": True},
    "stepgraph": {"bitwise_vs_off": True, "bitwise_vs_stock_kernels": True, "kept": True},
    "glu_proj": {"bitwise_vs_off": True, "bitwise_vs_stock_kernels": True, "kept": True},
    "trimul_exact": {
        "bitwise_vs_off": True,
        "bitwise_vs_stock_kernels": True,
        "kept": True,
        "why": (
            "served only inside the provider's vouch records for the running stack (row af3t_form byte-identical to "
            "the module at every admitted size); every other call is the module's own statement, refused by name"
        ),
    },
    "hoist": {
        "bitwise_vs_off": True,
        "bitwise_vs_stock_kernels": True,
        "kept": False,
        "why": "implied by stepgraph (build_model enables the hoist under stepgraph)",
    },
    "template_dedupe": {"bitwise_vs_off": True, "bitwise_vs_stock_kernels": True, "kept": True},
    "dev_scalars": {"bitwise_vs_off": True, "bitwise_vs_stock_kernels": True, "kept": True},
    "tri_layout": {"bitwise_vs_off": True, "bitwise_vs_stock_kernels": True, "kept": True},
    "ln_rows": {"bitwise_vs_off": True, "bitwise_vs_stock_kernels": True, "kept": True},
    "attn_layout": {"bitwise_vs_off": True, "bitwise_vs_stock_kernels": True, "kept": True},
    "gate_fuse": {"bitwise_vs_off": True, "bitwise_vs_stock_kernels": True, "kept": True},
    "castcache": {"bitwise_vs_off": True, "bitwise_vs_stock_kernels": True, "kept": True},
    "canonical_noise": {
        "bitwise_vs_off": True,
        "kept": False,
        "why": (
            "a no-op without padding (off / exact: the model length is the token count); it rides the "
            "kernel_tile policy of fast / big"
        ),
    },
    "prefetch": {"bitwise_vs_off": True, "bitwise_vs_stock_kernels": True, "kept": True},
    "write_behind": {"bitwise_vs_off": True, "bitwise_vs_stock_kernels": True, "kept": True},
    "autotune_cache": {
        "bitwise_vs_off": True,
        "bitwise_vs_stock_kernels": True,
        "kept": True,
        "why": (
            "the cached choice is the tuner's own first measurement per key; exact's equality to off already assumes "
            "that choice is stable per key across processes"
        ),
    },
    "feat_par": {"bitwise_vs_off": True, "bitwise_vs_stock_kernels": True, "kept": True},
}
# Not bit-identical to `off`.
NOT_BITWISE = (
    "trimul", "triattn", "transition", "apb", "resid_fold", "attn_epi", "tmpl_trimul", "pwa_lnl", "opm", "pwa_msa",
    "compile", "sbatch", "atom_window", "token_agg", "atom_rows", "prologue", "dtk",
)


# Kernels loaded from opt_core rather than from the kit.
# `kit_copy` names the kit's own copy, or None if there is none.
KERNEL_ROUTES = {
    # Triton triangle-attention kernels used by `triattn`.
    "flash_triattn": {"levers": ("triattn",), "exports": {}, "kit_copy": None},
    "fpf_triatt_k2b": {"levers": ("triattn",), "exports": {}, "kit_copy": None},
    # Fused gate, output projection and residual add for `attn_epi`.
    "fpf_triatt_epi": {"levers": ("attn_epi",), "exports": {}, "kit_copy": None},
    "dtk_kernels": {"levers": ("dtk",), "exports": {}, "kit_copy": None},
    # Pair-bias attention used by `apb` and the batched sampler.
    "apb_attn": {"levers": ("sbatch", "apb"), "exports": {}, "kit_copy": None},
    "atom_window": {"levers": ("atom_window",), "exports": {}, "kit_copy": None},
}
# Kernels in KERNEL_ROUTES whose opt_core copy differs from the kit's, with the reason.
KERNEL_PARITY: dict = {}


# Where the run report shows that each optimization actually ran.
EVIDENCE = {
    "bf16w": "applied",
    "trimul": "census",
    "trimul_exact": "census",
    "triattn": "census",
    "transition": "census",
    "glu_proj": "census",
    "apb": "census",
    "resid_fold": "census",
    "attn_epi": "census",
    "tmpl_trimul": "census",
    "pwa_lnl": "census",
    "pwa_msa": "census",
    "opm": "census",
    "stepgraph": "graph_captures",
    "hoist": "applied",
    "compile": "compiled",
    "sbatch": "applied",
    "atom_window": "census",
    "token_agg": "census",
    "atom_rows": "census",
    "prologue": "applied",
    "dtk": "dtk",
    "template_dedupe": "package",
    "dev_scalars": "package",
    "tri_layout": "package",
    "ln_rows": "package",
    "attn_layout": "package",
    "gate_fuse": "package",
    "castcache": "package",
    "canonical_noise": "package",
    "prefetch": "package",
    "write_behind": "package",
    "autotune_cache": "package",
    "feat_par": "package",
}
# Implementation of each optimization, and whether opt_core or the kit provides it.
IMPL = {
    "bf16w": ("build_model.bf16w", "kit"),
    "trimul": ("opt_core.kernels.trimul", "core"),
    "trimul_exact": ("opt_core.kernels.trimul:exact+af3t_module", "core"),
    "triattn": ("opt_core.kernels.triattn", "core"),
    "transition": ("opt_core.kernels.transition:tier", "core"),
    "glu_proj": ("af3t_glu_proj.glu_proj", "kit"),
    "resid_fold": ("af3_kernels._residual_call", "kit"),
    "attn_epi": ("fpf_triatt_epi", "core"),
    "tmpl_trimul": ("opt_core.kernels.trimul", "core"),
    "pwa_lnl": ("lnl_fused.ln_linear", "kit"),
    "pwa_msa": ("lnl_fused.ln_linear", "kit"),
    "opm": ("af3t_opm", "kit"),
    "apb": ("opt_core.kernels.apb:tier", "core"),
    "stepgraph": ("diffusion_head.step_graph", "kit"),
    "hoist": ("diffusion_head.hoist", "kit"),
    "compile": ("torch.compile", "kit"),
    "sbatch": ("alphafold3._sample_diffusion_batched", "kit"),
    "atom_window": ("atom_window", "core"),
    "token_agg": ("af3t_token_agg.token_mean_relu", "kit"),
    "atom_rows": ("diffusion_transformer.forward_windowed_rows", "kit"),
    "prologue": ("diffusion_head.augment_and_noise_batched", "kit"),
    "dtk": ("dtk_kernels", "core"),
    "template_dedupe": ("template_dedupe.forward", "kit"),
    "dev_scalars": ("dev_scalars.install", "kit"),
    "tri_layout": ("tri_layout.forward", "kit"),
    "ln_rows": ("ln_rows.forward", "kit"),
    "attn_layout": ("attn_layout._attention", "kit"),
    "gate_fuse": ("gate_fuse.gated_", "kit"),
    "castcache": ("castcache.install", "kit"),
    "canonical_noise": ("canonical_noise._sample_diffusion", "kit"),
    "prefetch": ("pipeline_stream.await_batch", "kit"),
    "write_behind": ("pipeline_stream.await_results", "kit"),
    "autotune_cache": ("triton.knobs.autotuning.cache", "kit"),
    "feat_par": ("pipeline_stream.merge_featurise_reports", "kit"),
    "graph_drop": ("big.build_levers", "kit"),
    "diff_free": ("forward._reset_item_state", "kit"),
    "expandable_segments": ("opt_core.mem.torch_alloc", "core"),
    "prev_free": ("forward_impl._run_trunk_prev_free", "kit"),
    "paircond_chunk": ("paircond_rows.pair_conditioning_rows", "kit"),
    "rowpair": ("opt_core.mem.rowpair", "core"),
}
LEVERS_OFF = "levers_off"  # Reason reported for an optimization disabled by MODEL_OPT_LEVERS_OFF.
STRATEGY = {
    "bf16w": "F4.bf16_weight_precast",
    "trimul": "F2.fpf_trimul_fast",
    "trimul_exact": "F2.fpf_trimul_exact",
    "triattn": "F1.flash_triatt",
    "transition": "LOCAL.fused_transition",
    "glu_proj": "LOCAL.af3_torch.glu_proj",
    "resid_fold": "F5.kernel_glue_gates",
    "attn_epi": "F5.kernel_glue_gates",
    "tmpl_trimul": "F2.fpf_trimul_fast",
    "pwa_lnl": "F5.fpf_msa_kernels",
    "pwa_msa": "F5.fpf_msa_kernels",
    "opm": "F5.fpf_msa_kernels",
    "apb": "F5.flash_attn_dense",
    "stepgraph": "F3.cuda_graph_sampler",
    "hoist": "LOCAL.step_invariant_hoist",
    "compile": "F3.torch_compile",
    "sbatch": "LOCAL.af3_torch.sample_batch",
    "atom_window": "LOCAL.af3_torch.atom_window",
    "token_agg": "LOCAL.af3_torch.token_agg",
    "atom_rows": "LOCAL.af3_torch.atom_rows",
    "prologue": "LOCAL.af3_torch.batched_prologue",
    "dtk": "LOCAL.dit_fused_kernels",
    "template_dedupe": "LOCAL.af3_torch.template_distinct_slots",
    "dev_scalars": "F6.host_sync_elimination",
    "tri_layout": "F2.trimul_tperm_exact",
    "ln_rows": "LOCAL.af3_torch.ln_rows",
    "attn_layout": "LOCAL.af3_torch.attn_layout",
    "gate_fuse": "LOCAL.af3_torch.gate_fuse",
    "castcache": "LOCAL.af3_torch.castcache",
    "canonical_noise": "LOCAL.af3_torch.canonical_noise",
    "prefetch": "F6.item_ordering_prefetch",
    "write_behind": "F6.output_overlap",
    "autotune_cache": "F3.jit_cache_keyed",
    "feat_par": "F6.item_ordering_prefetch",
    "graph_drop": "F7.graph_pool_budget",
    "diff_free": "F7.chunked_eval",
    "expandable_segments": "F7.expandable_segments",
    "prev_free": "F7.chunked_eval",
    "paircond_chunk": "F7.chunked_eval",
    "rowpair": "F7.tensor_parallel",
}


# Placeholder for the token threshold in fallback counter keys such as `fallback:N<16`.
SIZE_GATE = "{lt}"
ARCH_GATE = "{sm}"  # Placeholder for the capability in `fallback:arch=sm_<cc>`.
ARCH_CELL_MAJORS = {"opm": (8, 9)}  # Compute capability major versions with tuned kernel configs, by optimization.
ROW_WORD = "{row}"  # Placeholder for the implementation name in `stock_row` fallback keys.
# Characters allowed in the implementation name that fills `{row}`.
_ROW_CHARS = frozenset("ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789_.@:+-")
EXPECTED_FALLBACKS = {"trimul": ("fallback:c=64", "fallback:N<" + SIZE_GATE, "fallback:stock_row:" + ROW_WORD), "tmpl_trimul": ("fallback:stock_row:" + ROW_WORD,),
                      "triattn": ("fallback:N<" + SIZE_GATE, "fallback:refused:" + ROW_WORD + ":stock_row"),
                      "transition": ("fallback:c=384,stock-row", "fallback:c=128,stock-row", "fallback:c=64,stock-row", "fallback:c=64,no_cell"),
                      "glu_proj": ("fallback:c=384", "fallback:c=128,rows<16384", "fallback:c=64,rows<16384", "fallback:c=64,card-off", "fallback:superseded:transition"),
                      "trimul_exact": ("fallback:unvouched", "fallback:superseded:trimul", "fallback:stock_row:" + ROW_WORD), "opm": ("fallback:arch=sm_" + ARCH_GATE,)}


# Reproducibility per mode across fresh processes, run order and an empty kernel cache.
# `fast` and `big` autotune Triton kernels, so tile choices can differ between runs.
DETERMINISM = {
    "off": {"same_position": True, "position_independent": True, "fresh_kernel_cache": True},
    "exact": {"same_position": True, "position_independent": True, "fresh_kernel_cache": True},
    "fast": {"same_position": False, "position_independent": False, "fresh_kernel_cache": False},
    "big": {"same_position": False, "position_independent": False, "fresh_kernel_cache": False},
}


def size_gate_threshold(lever: str, key: str):
    """Return the threshold in an expected size-gated fallback key, or None."""
    for pat in EXPECTED_FALLBACKS.get(lever, ()):
        if SIZE_GATE not in pat:
            continue
        head, tail = pat.split(SIZE_GATE, 1)
        if key.startswith(head) and key.endswith(tail) and len(key) > len(head) + len(tail):
            num = key[len(head) : len(key) - len(tail)] if tail else key[len(head) :]
            if num.isdigit():
                return int(num)
    return None


def arch_gate_word(lever: str, key: str):
    """Return the GPU architecture (e.g. `sm_100`) in an expected fallback key, or None."""
    for pat in EXPECTED_FALLBACKS.get(lever, ()):
        if ARCH_GATE not in pat:
            continue
        head, tail = pat.split(ARCH_GATE, 1)
        if key.startswith(head) and key.endswith(tail) and len(key) > len(head) + len(tail):
            digits = key[len(head) : len(key) - len(tail)] if tail else key[len(head) :]
            if digits.isdigit() and len(digits) >= 2 and int(digits[:-1]) not in ARCH_CELL_MAJORS.get(lever, ()):
                return "sm_" + digits
    return None


def stock_row_word(lever: str, key: str):
    """Return the implementation name in an expected `stock_row` fallback key, or None."""
    for pat in EXPECTED_FALLBACKS.get(lever, ()):
        if ROW_WORD not in pat:
            continue
        head, tail = pat.split(ROW_WORD, 1)
        if key.startswith(head) and key.endswith(tail) and len(key) > len(head) + len(tail):
            row = key[len(head) : len(key) - len(tail)] if tail else key[len(head) :]
            if row and all(ch in _ROW_CHARS for ch in row):
                return row
    return None


def fallback_expected(lever: str, key: str, bucket=None) -> bool:
    """Return whether a fallback counter key is expected for this optimization.

    A size-gated key is expected only if `bucket`, the padded token count, is below its threshold.
    """
    if key in EXPECTED_FALLBACKS.get(lever, ()):
        return True
    if arch_gate_word(lever, key) is not None or stock_row_word(lever, key) is not None:
        return True
    t = size_gate_threshold(lever, key)
    return t is not None and bucket is not None and int(bucket) < t


def fallback_split(events: dict, bucket=None) -> tuple:
    """Split fallback counters {name: {key: count}} into (expected, unexpected)."""
    exp, unexp = {}, {}
    for lever, counts in (events or {}).items():
        for k, v in counts.items():
            (exp if fallback_expected(lever, k, bucket) else unexp).setdefault(lever, {})[k] = v
    return exp, unexp


def fallback_account(records, events: dict) -> dict:
    """Classify each item's fallback counters as expected or unexpected at that item's size.

    A size-gated fallback that belongs to no item is unexpected.
    """
    exp, unexp, levers, seen = {}, {}, {}, {}

    def add(dst, lever, k, v):
        dst.setdefault(lever, {})
        dst[lever][k] = dst[lever].get(k, 0) + v

    for rec in records or ():
        for lever, counts in (rec.get("fallbacks") or {}).items():
            for k, v in counts.items():
                v = int(v)
                add(seen, lever, k, v)
                lv = levers.setdefault(lever, {"observed": 0, "accounted": 0, "size_gated": {}})
                lv["observed"] += v
                if fallback_expected(lever, k, rec.get("bucket")):
                    add(exp, lever, k, v)
                    lv["accounted"] += v
                    if size_gate_threshold(lever, k) is not None and rec.get("name") not in lv["size_gated"].setdefault(
                        k, []
                    ):
                        lv["size_gated"][k].append(rec.get("name"))
                else:
                    add(unexp, lever, k, v)
    for lever, counts in (events or {}).items():  # Counts not attributed to any item.
        for k, v in counts.items():
            rest = int(v) - seen.get(lever, {}).get(k, 0)
            if rest <= 0:
                continue
            lv = levers.setdefault(lever, {"observed": 0, "accounted": 0, "size_gated": {}})
            lv["observed"] += rest
            if fallback_expected(lever, k, None):
                add(exp, lever, k, rest)
                lv["accounted"] += rest
            else:
                add(unexp, lever, k, rest)
    return {"expected": exp, "unexpected": unexp, "levers": levers}


# Memory optimizations of `big`.
BIG_LEVERS = {
    "graph_drop": {"family": "F7", "kind": "setting"},
    "diff_free": {"family": "F7", "kind": "setting"},
    "expandable_segments": {"family": "F7", "kind": "allocator"},
    "prev_free": {"family": "F7", "kind": "setting"},
    "paircond_chunk": {"family": "F7", "kind": "setting"},
}

# Multi-GPU `big`: `--n_gpu P` row-shards the pair representation over P GPUs.
N_GPU_LEVER = {
    "rowpair": {
        "family": "F7",
        "kind": "sharding",
        "impl": "opt_core.mem.rowpair",
        "scheme": "rowpair",
        "sites": (
            "trunk + MSA-stack pair ops + template pair stack + the single track's pair logits, row-sharded; "
            "diffusion sampler, confidence head and distogram head dense on rank 0 (the P > 1 ceiling term)"
        ),
    },
}


# GPU architectures the optimizations are certified for.
ARCH_TESTED = ("sm80", "sm90")
# Each value holds keyword arguments for opt_core.arch.declare.
ARCH = {lever: {"certified": ARCH_TESTED, "min_sm": "sm80"} for lever in (*LEVERS, *BIG_LEVERS, *N_GPU_LEVER)}


def arch_lever_id(lever: str) -> str:
    """Return the opt_core.arch id for an optimization."""
    return f"af3_torch.{lever}"


def declare_arch():
    """Declare each optimization's GPU support in opt_core.arch and return {name: Support}."""
    from opt_core import arch

    return {lever: arch.declare(arch_lever_id(lever), **row) for lever, row in ARCH.items()}


def card_table(sms=None):
    """Return {name: {sm: status}} from opt_core.arch.card_table."""
    from opt_core import arch

    declare_arch()
    t = arch.card_table([arch_lever_id(l) for l in ARCH], sms)
    return {lever: t[arch_lever_id(lever)] for lever in ARCH}
