# Protenix v1: versions and other ways to install

## Pin

`stock/` contains an unmodified copy of [`protenix`](https://github.com/bytedance/Protenix) 1.1.0. `run.sh install --weights` downloads the `protenix_base_default_v1.0.0` weights and reference data from ByteDance, and verifies the checksums in `stock/PINS.json`. The code and weights are under the Apache 2.0 license.

## Stack

The kit uses Python 3.11 and PyTorch 2.13 (see `environment/requirements.lock`). Templates need Kalign, and searches for templates or RNA MSAs need HMMER. The image includes only Kalign.

### Install without Docker

You need [uv](../INSTALL.md#without-docker) and driver 580 or newer. Both installing and running need g++ and CUDA toolkit 12.8 or newer. With an older toolkit, Protenix may not build its kernel for your GPU, and results can be wrong without an error. The optimizations in `exact` also need glibc 2.32 or newer, as in Ubuntu 22.04. Run this from `protenix_v1/`:

```bash
uv venv --seed --managed-python --python 3.11.5 ~/venvs/protenix_v1
source ~/venvs/protenix_v1/bin/activate
tmp=$(mktemp -d) && grep -v -E '^(#|protenix==|torch==|triton==|nvidia-[a-z-]+-cu13==)' environment/requirements.lock > "$tmp/pass1.txt" && pip install --no-deps -r "$tmp/pass1.txt"
grep -E '^(torch==|triton==|nvidia-[a-z-]+-cu13==)' environment/requirements.lock > "$tmp/pass2.txt" && pip install --no-deps -r "$tmp/pass2.txt"
pip install --no-deps stock/protenix-1.1.0-py3-none-any.whl
mkdir -p -m 700 ~/kit-cache
export PROTENIX_ROOT_DIR=~/weights/protenix_v1 MODEL_OPT_JIT_ROOT=~/kit-cache
bash run.sh install --weights "$PROTENIX_ROOT_DIR"
```

Continue with [Run](README.md#run), replacing `/inputs` with a writable folder of your own. Repeat the `source` and `export` lines in each new shell.

### Install with Apptainer

On a machine with [Docker and Apptainer](../INSTALL.md#apptainer), [build the image](README.md#setup) and convert it:

```bash
apptainer build protenix_v1-kit.sif protenix_v1/environment/apptainer.def
```

Copy that file to your cluster, and run this next to it in each new shell or job:

```bash
mkdir -p weights inputs out
mkdir -p -m 700 cache cache/jit
export PROTENIX_ROOT_DIR=/weights/protenix_v1 MODEL_OPT_JIT_ROOT=/cache/jit
unset CC CXX CUDA_HOME CUDA_PATH
kit() {
  apptainer run --nv --bind "$PWD/weights":/weights/protenix_v1 --bind "$PWD/cache":/cache \
    --bind "$PWD/inputs":/inputs --bind "$PWD/out":/kit/protenix_v1/out protenix_v1-kit.sif "$@"
}
```

Then type `kit` in place of `bash run.sh`. Download the weights, and continue with [Run](README.md#run):

```bash
kit install --weights /weights/protenix_v1
```

## Offline GPU nodes

To get MSAs, run this in the virtual environment on a login node, with a new `-o` folder each time. It sends your sequences to Protenix's public server.

```bash
LAYERNORM_TYPE=torch PROTENIX_REMOTE_MSA=1 protenix msa -i job.json -o "$PWD/out/search"
```

A failed search still writes `.a3m` files, so check them for hits. Then fold `job-update-msa.json`, which is written next to `job.json`.

## Stock exceptions

Even with `--mode off`, the kit adds three safeguards to the original:

- If two different inputs in a run share a name and seed, the second is renamed.
- A run stops before contacting a public MSA server that you haven't allowed, and explains how to allow it. In the kit's environment, this also applies to Protenix's own commands and some scripts that import it, but not to other programs.
- On an RTX 50 or RTX PRO, the kit sets `LAYERNORM_TYPE=torch`. Set it yourself to run Protenix without the kit, or results can be silently wrong.

## Origins

<details>
<summary>How parts of our code were built (mostly from the docs of our September release)</summary>

These notes are about `opt/forward/protenix_addon/`.

- `exact` — TriangleMultiplication (c 128) through the core's TriMul provider (`opt_core.kernels.trimul`) `exact` word. Kernel: FlashPairformer triangle multiplication via the shared core — CUDA-native (sm_90 / sm_80), exact variant, for most bf16 trunk keys | cuEquivariance 0.11.1 for the fp32 confidence-head keys. Steps aside: a key the provider refuses keeps upstream's statement (`stock:trimul:<refusal>`, `reason=aside`).
- `gblock` — TriangleAttention as the core's fused block (`opt_core.attn.pair_fused`: stock LayerNorm → one-kernel q|k|v|g|bias prologue → the stock attention call (cuEquivariance 0.11.1, as upstream configures it) → one-kernel gate·o @ W_o epilogue). Kernel: FlashPairformer fused projection kernels via the shared core; the attention itself is the stock call unless `triexact` (below) serves it. Steps aside: `reason=above_ceiling` above 2,048 tokens (upstream row-chunks there).
- `triexact` — rides `gblock`: its attention call by the core's triangle-attention provider `exact` word (`opt_core.kernels.triattn`): the bit-identical row `triattn_exact` where the core's table admits the running stack and the call's shape lies inside the row's proven cells (for example, H100 on this kit's stack: `row=triattn_exact member=<served>/<calls>`), the stock call by name for any other shape, stack or card (`row=cueq`). Numerics: bitwise.
- `xtr` — pair Transition (128 → 512 → 128) on the stock LayerNorm output. Kernel: FlashPairformer transition via the shared core (`opt_core.kernels.transition`), exact variant. Steps aside: a stock answer keeps the module (`reason=aside aside=stock:xtr:row=<row>`).
- `dit_attn_exact`, `atom_attn_exact` — the DiT fp32 pair-bias attention (16 × 48) on the core's bit-exact CUDA kernel (`opt_core.kernels.apb` row `dit_exact`, sm_90) and the atom transformers' 32 × 128 local-window attention on one Triton launch reproducing the stock arithmetic (row `atom_exact`), each behind a load-time bitwise check. Steps aside: `dit_attn_exact` `reason=card_off` on a card without the kernel (sm_80); `atom_attn_exact` `reason=aside` wherever the core's exact word for the atom cell names the stock kernel (`sdpa_gather`: this stack's sm_90 and sm_80 tables).
- `template_dedupe`, `tmpl_triatt`, `tmpl_xtr`, `tmpl_trimul_exact` (`ptxfpf/ptx1_templ.py`) — the template embedder's pair stack: each distinct template slot evaluated once per recycle; its triangle attention through `gblock` and `triexact` as above, its pair transition (c 64) through `opt_core.attn.pair_fused`, and its triangle multiplication (64 → 128) through the provider's `exact` word (the stock torch path by name today).
- sm_80 (`--config a100`): `gblock`, `xtr`, `tmpl_xtr` serve only the pair-row counts of the core's exact band (`attn/pair_fused_cells.json` "exact_rows"; `range=` / `gated_by=stock:below_min_rows|above_max_rows` on the line): cuBLAS's summation order there changes with the row count.

</details>
