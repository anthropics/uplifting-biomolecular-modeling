# Origins of opt_core

This page adds more credits and details to the [third-party notices](THIRD_PARTY_NOTICES.md). Paths start in `opt_core/`, and "stock" means the original model's code and libraries. Most of these notes come from the docs of our September release.

## Numerics

In triangle multiplication, K1 is our kernel before the cuBLAS product, and K3 is the one after it.

### kernels/trimul/native

Fast variant (`native`, `native:f32in`): with bf16 z above 100 tokens, the rounding sequence of cuequivariance_torch 0.11.1 `triangle_multiplicative_update` up to reduction order, but for the LayerNorm statistics at width 384 (on sm_90a, K1 computes them with `row_mean` and `row_scale` of `tmn_math.cuh`). LayerNorm statistics fp32 per row (two-pass, centred variance, `rsqrt.approx`), affine in fp32, output rounded ONCE to bf16; bf16 x bf16 -> fp32 MMAs whose accumulators are never rounded before the gate; the sigmoid of `exact_math.cuh`; gate*proj(*mask) rounded once to bf16 (the planes; the update); residual: bf16 z -> bf16(z + update) rounded once, fp32 z -> the fp32 sum.

Exact variant (`native_exact`): bitwise identity with cuequivariance_torch 0.11.1 comes from three choices, all inside K1 / K3 and the op assembly (`ops.trimul_plane_exact`, `sm80_ops._serve_exact`): (1) both LayerNorms are evaluated in the reference library's fp32 summation trees (name field `l2` / `l3`, and `l5` for K1 at width 384; the transposing LN_out has two trees, selected by N % 4); (2) K1 writes UNPADDED planes `[2*c_hidden, N, N]` in the (i, k) orientation for both directions and the contraction is issued as the reference `einsum` expression on `[c_hidden, 1, N, N]` chunk views, hence the same cuBLAS problem, kernel and bits (N % 8 != 0: planes are written 16-token-padded and packed by one strided copy, and the result is pad-copied once for K3's 16-byte rows -- both copies are bitwise-neutral); (3) projection / gating / residual arithmetic in the reference order, with the module's separate residual add. Identity is a measured property, at the square widths; the provider serves the word `exact` through this row only where `TRIMUL_CELLS.json` records the bitwise result for the caller's stack, refuses it below 101 tokens (the reference library takes its own torch path there) and at c_hidden != c_z (no reference result), and names `cueq` as fallback.

### kernels/trimul/native/pkg/v5 and kernels/trimul_xla/pkg/v1

Default builds keep `--use_fast_math` off; sigmoid and LayerNorm are evaluated in fp32 with approximate instructions such as `rcp.approx`, `ex2.approx` and `rsqrt.approx`, products rounded to bf16 once where the reference op rounds.

The reference for the tolerance class is cuequivariance_torch 0.11.1 `triangle_multiplicative_update`; an exact configuration reproduces the reference bit for bit where the schedule allows it.

### kernels/trimul/native/pkg/v5

Version 1.2.3 rounds differently in the fast variant at c_z 384 on sm_90a. It is untested on the A100, and the figures in `CELLS.json` are from earlier versions.

On the sm_80 member the exact word is served at the square pairs whose reference-order kernels are compiled in (see `describe()`); elsewhere it is refused by name.

The exact word is refused by name below 101 tokens (`exact_small_n:<N>`) and at pairs with c_hidden != c_z (`exact_no_reference:<c_z>x<c_hidden>`), where the reference library defines no result; the fast variant serves those calls.

### kernels/trimul/tx_sm90a

Exact assembly (`ops.trimul_exact`): K1 with the LayerNorm variant whose bf16 output is bitwise identical to the stock LayerNorm's (`ln_cueq` in the source) writing UNPADDED planes `[512, N, N]` (`ops.k1_stock_order`: N % 8 == 0 written directly with 16-byte rows, otherwise 16-token-padded and packed by one strided copy); the contraction as the stock `einsum` expression on `[256, 1, N, N]` chunk views (`ops.contract_stock`), hence the stock cuBLAS problem, kernel and bits; K3 with the transposing-LayerNorm variant bitwise identical to the stock one (two arithmetic variants; N % 4 != 0 selects the second, template `LNM = 3`) and the module's residual arithmetic (update rounded to bf16, added in fp32, rounded once).

Fast tier: tolerance class = the cuEquivariance rounding points (LN output -> bf16; gate*proj(*mask) on fp32 accumulators -> bf16; bf16 GEMM, fp32 accumulate, bf16 out; residual folded into K3), LayerNorm statistics fp32 (two-pass, centred) in the kernels' own summation order, sigmoid via `ex2.approx`; no TF32 anywhere. Exact tier: output == the stock module's output bit for bit by the construction above.

Bitwise equality of the exact tier's LayerNorm variants with the installed cuEquivariance build (0.11.1 here) is an observed property of that build; the live check (run by `trimul_exact.py`, but not by the shared row `tx_sm90a_exact`) refuses by name if a future build returns different bytes, and the exact provider then stays off until its LayerNorm variants are re-established against the new build.

### kernels/fpf_trimul_v4

Tolerance class, not bit-identical to the stock op: bf16 tensor-core GEMMs with fp32 accumulation, fp32 LayerNorm statistics (two-pass), fp32 gating, and the rounding points of the cuEquivariance op under bf16 autocast (LN_in out -> bf16 | gated projection -> bf16 AFTER gating (+ bias) on the fp32 accumulators | contraction bf16 in / fp32 accumulate / bf16 out | LN_out out -> bf16 | gated output -> bf16 | residual add in fp32 -> input dtype).

### kernels/triattn_exact

Its results are bitwise identical to the cuEquivariance triangle-attention op's for the supported shapes: every (library version, ops build, card class, dtype, head dim, shape class, environment) cell that `CELLS.json` marks `proven`.

- Import name `triattn_exact` (routed to this directory by `opt_core.kernels.route`); the one entry point is `triattn_exact.face.triangle_attention(q, k, v, bias, mask=None, scale=None, return_aux=False, *, kv_lengths=None)` — the library's signature and semantics (forward only; `return_aux=True` is refused), 5-D output.
- First call per (process, device, library version, route) self-checks a few small shapes against the live library and poisons the route for the process on any mismatch. The provider runs this at resolve time, outside any served call or captured region.
- Rows of `S <= CUEQ_TRIATTN_FALLBACK_THRESHOLD` (a library setting, default 100) are refused by name and the library itself serves them; no bitwise cell is claimed for that range.

### kernels/triattn/triattn_native/pkg/v11

With bf16 inputs, fully-masked pair rows yield the uniform average of `v` (the convention of cuequivariance_ops_torch's triangle_attention).

Error on the measured cells (bf16 output vs an fp64 reference): ≤ 6.8 ulp above the bf16 rounding floor on cc 9.0, and ≤ 4.6 ulp on cc 8.0 (`ulpe_max` in CELLS.json).

### kernels/triattn/triattn_native/pkg/v11/triattn_pkg/cuda_80

Its D = 32 instantiations compile at the 255-register cap with an 8–120 B stack whose loads/stores all sit outside the pipelined key-loop bodies (SASS census; the general + lse small-tile kernel, used only for the log-sum-exp output, is the one exception with 3 stack loads per half step).

### kernels/triattn/headsplit

Not a new attention kernel: a CALL PATTERN around cuEquivariance's public `triangle_attention` plus a head-major variant of the fused triangle-attention prologue. The call pattern is served as the shared row `exact_headsplit`.

In the exact tier's triangle-attention statement (prologue → cuEquivariance `triangle_attention` → epilogue), above `N_SPLIT` tokens the attention core is called ONCE PER HEAD instead of once for all H heads, and the per-head outputs are concatenated into the `[R, H, J, D]` tensor the epilogue reads (one extra pass over `o`).

Why: the library's kernel re-reads the fp32 pair bias `[H, N, N]` per row tile; once the all-heads bias (H·N²·4 bytes) exceeds a fraction of the device's L2 it streams from HBM on every tile, while one head's slice (N²·4 bytes) stays L2-resident. Every CTA of the library kernel computes exactly what it computes in the full call — same operands, same arithmetic, same reduction order — so the outputs are bitwise equal; nothing arch-specific is involved.

### kernels/apb/atom_exact

**`atom_exact`** (`atom_exact/`; EXACT) — the windowed atom attention (32-query × 128-key windows at stride 32, zero padding, pad mask + pair bias, fp32) in ONE Triton launch reproducing the bits of the chunked math-SDPA statement: S = q·kᵀ as cuBLAS runs it — cutlass s1688 TF32 (operands RNE-rounded to tf32, sequential-K fp32 accumulation from +0) or, when cuBLAS's heuristic picks it for a remainder chunk, the FFMA fp32 kernel (acc = fma(q_d, k_d, acc), d ascending) —, S += (mask + bias), P = the warp softmax's order (row max; `expf(x − max)`; per-lane sums of the 4 lane-strided elements from 0; xor butterfly 16, 8, 4, 2, 1; IEEE division), O = P·v (TF32, K = 128 sequential); output written directly in the `[.., N, H, 32]` layout the caller transposes to. Which GEMM numerics cuBLAS uses for a given chunk batch count is determined per process before the first launch (`torch.matmul` on the exact shapes compared with both variants); a count matching neither, or a digest mismatch on the `vectors.json` load-check cases, refuses by name and the statement serves.

### kernels/transition/flash_sm90a

Variant LN=0 consumes the module's own LayerNorm output; variant LN=1 computes the LayerNorm in the prologue with the arithmetic of the engine's `fast_layernorm` extension kernel — the same bits as that module (route `module-ln` when a module's LayerNorm is not that class). **Numerics EXACT**: the statement's bf16-autocast chain bit for bit — bf16 × bf16 products accumulated in fp32 in ascending K (equal to the cuBLAS result at these shapes), a = bf16(acc), silu(a) → bf16, b·silu(a) → bf16, u = bf16(acc2), out = bf16(fp32(z) + fp32(u)); SiLU of a bf16 value = a·rcp(1 + 2^(−a·log2e)) with ex2.approx / rcp.approx, compared with torch's `F.silu` on all 65536 bf16 inputs by `load_check()`, which the shared row `flash_sm90a` does not run.

### kernels/transition/esm_fused

**`esm_fused_exact`** (`esm_fused/__init__.py`) — the ESM-family fork's FUSED INFERENCE statement in ONE Triton kernel, bit for bit: per-row statistics as the fork's `_ln_stats_kernel` stores them, x_hat stepwise in bf16 (four roundings), a|b = x_hat @ W12 with fp32 accumulation over K = 256 in four ascending 64-chunks, h = bf16(silu(a)·b), y = bf16(h @ W3ᵀ) accumulated in the chained K order cuBLAS's non-split kernels use at these shapes, out = bf16(x + y) ROUND-THEN-ADD (on sm_80, x is added before the rounding).

### mem/rowpair

| primitive | communication | order of sums vs dense | class at fixed P |
|---|---|---|---|
| fused triangle kernels on row blocks (`trimul_fused` K1/K3 through the streamed schedule; `attention_core` flash / cuEq per row block) | as the two rows above (no new communication) | the fused single-GPU kernels' rounding points (bf16 LN output / gated planes / contraction operands / LN_out / gated output, fp32 accumulators; online softmax in fp32) on the sharded schedule's blocks and tiles | tolerance class (Tier 2) vs the torch statements and vs the single-GPU fused kernel; run-to-run repeatable (fixed cells, no atomics, no split-K); never claims bit-exactness |
| replication guards (checksums), slot de-duplication agreement, Philox rejection-round agreement (`rng`) | all-gather / max-allreduce of integers | none | exact |
| rows of pair-shaped CUDA Philox draws (`rng.trunc_normal_rows`, `dropout_rows`) | none (one int64 allreduce for the round count) | the stock kernel at the stock launch geometry and generator offset | bit-exact vs the stock full-tensor draw (CUDA); refused on CPU |

### mem/rowpair/rng.py

| module | layer | contents |
|---|---|---|
| `rowpair.rng` | L2 (rows of pair-shaped random draws, CUDA) | rows `[g0, g1)` of a stock full-tensor CUDA Philox draw, bit-identical to the single-device call with the generator left where the stock call leaves it (the stock kernels re-issued at the stock launch geometry; nothing emulated): `trunc_normal_rows(L, C, g0, g1, *, std, mean=, a=, b=, device=, generator=, base_offset=, out_dtype=, elems_budget=)`, `trunc_normal_shard(layout, C, *, std, …)` (+ `agree_rounds(rounds)` — one int64 max-allreduce of the rejection-round count — and `finish_generator`), `dropout_rows(x_rows, L, C, g0, g1, *, p, generator=, base_offset=, return_mask=, finish=)`, `launch_plan / LaunchPlan`, `dropout_plan / DropoutPlan`, `stock_round_increment`, `trunc_normal_algorithm` (an inverse-CDF `trunc_normal_` — the form torch ≤ 2.8 ships — is refused by name: the rows replica exists for the rejection-sampling form only; on such a torch, the ESMFold2 kit swaps in a rejection sampler), `cuda_default_generator / get_offset / set_offset`, `selfcheck`; CPU / no-CUDA refused by name |

### mem/rowpair/trimul_fused.py

Triangle multiplication: build the module's torch `TriMulFns` as today, then hand `trimul_update_` `trimul_fused.fused_trimul_fns(weights_of(module), stock_fns, eps=<the module's LayerNorm eps>, cells=<the kit's fpf_trimul_v4 cells row for this device>, stock_round=<True when stock adds the residual to a bf16 kernel output>, min_tokens=<default 2048: below it the statements run>)` instead — `weights_of` is the kit's existing single-GPU `fpf_v4` weight shim (`opt_core.trimul.WEIGHT_KEYS`).

## Other sources

### kernels/pallas_attn

`pallas_attn/af2_flash_pallas.py` (row `pallas_attn`, through `kernels.pallas_attn_serve`) -- flash attention with per-head pair bias `[H,Sq,Sk]` shared over B and key mask `[B,Sk]`, heads-major `[B,H,S,D]`, FORWARD + BACKWARD (`jax.custom_vjp`): exact online softmax forward, FlashAttention-2 recomputation backward, dQ in its own kernel (no atomics, run-to-run bitwise), d bias = per-batch dS partials reduced by XLA or summed over B inside a third kernel (`dbias='kernel'`).
