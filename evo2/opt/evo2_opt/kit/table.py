"""Optimizations enabled on each FP8 code path, and why others do not apply there."""

ROUTES = ("torch-conv", "vortex-kernels")

LEVERS_BY_ROUTE = {
    "torch-conv": (
        "L1b_hcl_filter_cache",
        "E10_persistent_padded_fft_buffer",
        "L1c_hcm_filter_spectrum_cache",
        "E8_bf16_depthwise_fir",
        "E7_triton_fir3_featurizer",
        "E11_fused_rmsnorm_tail",
        "E9a_hcl_fftconv_epilogue",
        "E9b_hcm_fftconv_epilogue",
        "E59E60_direct_cufft_plans",
        "C_SPEC_compact_half_spectrum",
        "C2R_OUT_c2r_output_aliases_spectrum_storage",
        "W1_fp8_weight_workspace_cache",
        "E50_out_filter_dense_matmul_on_transposed_view",
        "E56_fused_bias_residual",
        "E65_attention_residual_norm",
        "E66_residual_into_next_pre_norm",
        "T9_cublaslt_config_selection",
        "E61_general_gemm_out_buffer",
        "E63_pre_norm_fp8_emit",
        "R1_rotary_table_reuse",
        "GATE_forward_gate_shape_manager",
        "G1_forward_graph_replay",
    ),
    "vortex-kernels": (
        "L1d_hcl_filter_spectrum_cache",
        "L1c_hcm_filter_spectrum_cache",
        "E10_persistent_padded_fft_buffer",
        "E59E60_direct_cufft_plans",
        "C2R_OUT_c2r_output_aliases_spectrum_storage",
        "E9k_strided_conv_epilogues",
        "E7_triton_fir3_featurizer",
        "E7k_featurizer_fir_inline_hcl_hcm",
        "E62_fused_hcs_gate_conv",
        "E11_fused_rmsnorm_tail",
        "W1_fp8_weight_workspace_cache",
        "E50_out_filter_dense_matmul_on_transposed_view",
        "E56_fused_bias_residual",
        "E65_attention_residual_norm",
        "E66_residual_into_next_pre_norm",
        "T9_cublaslt_config_selection",
        "E61_general_gemm_out_buffer",
        "E63_pre_norm_fp8_emit",
        "E64_channels_first_projection",
        "R1_rotary_table_reuse",
        "GATE_forward_gate_shape_manager",
        "G1_forward_graph_replay",
    ),
}
NOT_APPLICABLE = {
    "torch-conv": {},
    "vortex-kernels": {
        **{
            n: "with use_kernels=True, vortex's own kernels compute this step"
            for n in ("E8_bf16_depthwise_fir", "E9a_hcl_fftconv_epilogue", "E9b_hcm_fftconv_epilogue")
        },
        "C_SPEC_compact_half_spectrum": "vortex's kernels already use a one-sided FFT",
        "L1b_hcl_filter_cache": "the long filter's spectrum is cached instead of the filter",
    },
}
