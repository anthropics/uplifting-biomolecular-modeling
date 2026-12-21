# ESMFold2 binder design: versions and other ways to install

## Pin

The install fetches [`esm`](https://github.com/Biohub/esm) 3.4.0 (commit `d0207ea3`, MIT) and Biohub's fork of `transformers` 4.57.6 (commit `ef32577f`, Apache 2.0). `stock/` contains unmodified parts of `esm`.

### Weights

ESMC-6B, ESMFold2 and four ESMFold2-Experimental models come from [Biohub](https://huggingface.co/biohub). The original's 15 extra scoring models ("scaling critics") aren't downloaded, or run by default.

Use only a weights folder that you trust. Checkpoints must be made for this fork, in the same file format as the default ones.

## Stack

The kit uses Python 3.12, PyTorch 2.11 and CUDA 12.8, with flash-attn, Transformer Engine and xformers. Package versions are in `environment/requirements.lock`.

The default image is for an H100 or H200. For an A100, build it with `--build-arg STACK=img_ef2inv_a100`.

### Install without Docker

You need the CUDA 12.8 toolkit (with `nvcc` on your `PATH`), [uv](../INSTALL.md#without-docker), git and g++. Only the original's antibody mode and `--binder-sequence` need HMMER.

Start at the top of the repository. Compiling can take 30 minutes or more. For an H100 or H200, you can remove `--stack img_ef2inv_a100`. On a cluster, add `--jobs N` to `build_wheels.sh`, and request N cores with 14 GB of RAM each.

```bash
uv venv --seed --managed-python --python 3.12.14 ~/venvs/ef2inv
source ~/venvs/ef2inv/bin/activate
tmp=$(mktemp -d) && grep -v -E '^(#|flash-attn==|transformer-engine==)' ef2inv/environment/requirements.lock > "$tmp/stack.txt" && pip install --no-deps -r "$tmp/stack.txt"
git clone https://github.com/Biohub/esm esm && git -C esm checkout d0207ea3c8cbf072679ece3bb332787d25e06852 && pip install --no-deps -e ./esm
bash ef2inv/environment/build_wheels.sh --stack img_ef2inv_a100
mkdir -p -m 700 "$HOME/kit-cache"
export XFORMERS_IGNORE_FLASH_VERSION_CHECK=1 NVTE_FRAMEWORK=pytorch HF_HOME=~/weights/ef2inv MODEL_OPT_JIT_ROOT=~/kit-cache
cd ef2inv
bash run.sh install --weights "$HF_HOME"
export HF_TOKEN_PATH=~/.cache/huggingface/token
```

Continue with [Run](README.md#run). Repeat the `source`, `export` and `cd` lines in each shell or job. Runs need the CUDA toolkit too. If it isn't in `/usr/local/cuda`, export `CUDA_HOME` each time.

### Install with Apptainer

On a machine with [Docker and Apptainer](../INSTALL.md#apptainer), [build the image](README.md#setup) for your cluster's GPU and convert it:

```bash
apptainer build ef2inv-kit.sif ef2inv/environment/apptainer.def
```

Copy `ef2inv-kit.sif` to your [cluster](../INSTALL.md#clusters), and run this in its folder:

```bash
mkdir -p weights out
mkdir -p -m 700 cache cache/jit
unset CC CXX CUDA_HOME CUDA_PATH
kit() { apptainer run --nv --bind "$PWD/weights":/weights/ef2inv/hf --bind "$PWD/cache":/cache --bind "$PWD/out":/kit/ef2inv/out --env HF_HOME=/weights/ef2inv/hf ef2inv-kit.sif "$@"; }
export MODEL_OPT_JIT_ROOT=/cache/jit
kit install --weights /weights/ef2inv/hf
```

Then type `kit` in place of `bash run.sh`. Repeat the `unset`, `kit()` and `export` lines in each shell or job.

## Variables

`HF_HOME` is the weights folder, and `MODEL_OPT_JIT_ROOT` is the [compile cache](../INSTALL.md#compile-cache).

## How stock is run

`--mode off` runs the original script on your own GPU. `exact` matches `--mode off --chunk-size none --kernel-backend cuequivariance` when both use `--det 1`.

## Stock exception

To prevent a crash, every mode replaces these lines of the original's `Transition._addmm_residual` at run time:

```python
out = torch.addmm(
    x.contiguous().view(-1, x_shape[-1]),
    hidden.view(-1, hidden.shape[-1]),
    ffn.w3.weight.t(),
)
return out.view(x_shape)
```

## Tuned tiles

On an H100 (and probably an H200 or A100), the `cueq_tiles` optimization gives cuEquivariance's kernels faster tile sizes, which don't change the results. From about 256 residues, it speeds up `exact` and the final scoring folds. It has no effect if cuEquivariance logs "Failed to get GPU information".

Except in `off` mode, `run.sh` points `CUEQ_TRITON_CACHE_DIR` at `opt/forward/design_speedups/cueq_tiles`. In your own script, do the same before you import the model. To use your own tuning instead, set any `CUEQ_TRITON_*` variable or `MODEL_OPT_LEVERS_OFF=cueq_tiles`.

## Origins

<details>
<summary>How parts of our code were built (mostly from the docs of our September release)</summary>

`ef2_trimul.py` adapts some of Biohub's own ("vendored") kernels.

- `variant="fused"`: the four gated-GEMM launches through the per-compute-capability table `_GG_BY_CC` (sm_90: the kit's persistent weight-resident TMA kernels `_k_gg_dual_fwd` / `_k_gg_dual_bwd` — the vendored `fused_dual_gemm.py` kernels' arithmetic (the pinned transformers fork) re-laid as weight-chunk-resident row walks — and tuned tiles on the vendored `trimul_with_residual.py` kernels; tensor-equal to the vendored launches, `test_gemm_table_bitwise`; sm_80: the vendored kernels with tuned tiles; other cards: the vendored launches, `h.gemm` names it).

</details>
