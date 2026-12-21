# AlphaFold 3 (PyTorch): versions and other ways to install

## Pin

`stock/` contains an unmodified archive of [xfold](https://github.com/Shenggan/xfold) (commit `22bdeedf`). We keep the per-file notices of its AlphaFold 3-derived files as found. Installing downloads [a fork of AlphaFold 3](https://github.com/sokrypton/alphafold3) (commit `bc32b22f`), which handles inputs and outputs.

### Weights

`run.sh install --weights FOLDER --fetch` downloads the OpenFold3-preview2 weights from `openfold.s3.amazonaws.com` and converts them. The code and weights are under the Apache 2.0 license.

To use your own OpenFold3 checkpoint, convert it and pass `--model_dir out/my_weights`:

```bash
"$AF3_TORCH_JAX_PY" "$AF3_TORCH_JAX_REPO/convert_of3_weights.py" \
  --of3_checkpoint /my_inputs/my_checkpoint.pt --output_dir out/my_weights
```

## Stack

The kit uses Python 3.12, PyTorch 2.13, CUDA 13.0 and JAX 0.10.2.

### Install without Docker

You need 16 GB of RAM (12 GB to install), [uv](../INSTALL.md#without-docker), gcc and g++ (11 and 13 work), make, git, patch, zstd and the zlib headers. You don't need a CUDA toolkit, and can install without a GPU. Run this from `af3_torch/`:

```bash
mkdir -p -m 700 ~/kit-cache
export AF3_TORCH_PY=~/venvs/af3_torch/model/bin/python
export AF3_TORCH_JAX_PY=~/venvs/af3_torch/data/bin/python
export AF3_TORCH_JAX_REPO=~/venvs/af3_torch/alphafold
export AF3_TORCH_PARAMS_DIR=~/weights/af3_torch MODEL_OPT_JIT_ROOT=~/kit-cache PYTHONHASHSEED=0

uv venv --managed-python --python 3.12 ~/venvs/af3_torch/model
tmp=$(mktemp -d) && grep -v '^#' environment/requirements-torch.lock > "$tmp/torch.txt"
uv pip install --python "$AF3_TORCH_PY" --no-deps -r "$tmp/torch.txt"

uv venv --managed-python --python 3.12 ~/venvs/af3_torch/data
grep -v -E '^(#|alphafold3-open==)' environment/requirements-jax.lock > "$tmp/jax.txt"
uv pip install --python "$AF3_TORCH_JAX_PY" --no-deps -r "$tmp/jax.txt"

git clone https://github.com/sokrypton/alphafold3 "$AF3_TORCH_JAX_REPO" &&
  git -C "$AF3_TORCH_JAX_REPO" checkout bc32b22ff5902e3daffd5d1f7203d7f2ab6cb997 &&
  rm -rf "$AF3_TORCH_JAX_REPO/.git"
patch -d "$AF3_TORCH_JAX_REPO" -p1 < stock/patches/04_of3_empty_template_restype_gap.diff
grep -E '^numpy==' "$tmp/jax.txt" > "$tmp/constraints.txt"
CC=gcc CXX=g++ uv build --wheel --python 3.12 --build-constraint "$tmp/constraints.txt" \
  --out-dir "$tmp/wheels" "$AF3_TORCH_JAX_REPO"
uv pip install --python "$AF3_TORCH_JAX_PY" --no-deps \
  "$tmp/wheels/alphafold3_open-3.1.4-cp312-cp312-linux_x86_64.whl"
~/venvs/af3_torch/data/bin/build_data

uv venv --seed --managed-python --python 3.12 ~/venvs/af3_torch/kit
source ~/venvs/af3_torch/kit/bin/activate
bash run.sh install --weights "$AF3_TORCH_PARAMS_DIR" --fetch
```

Then continue with [Run](README.md#run), using your own input paths. Repeat the `source` and `export` lines in each new shell. Database searches need HMMER on your `PATH`.

### Install with Apptainer

The Apptainer image can't search for MSAs. To search, [install without Docker](#install-without-docker).

On a machine with [Docker and Apptainer](../INSTALL.md#apptainer), [build the image](README.md#setup) and convert it:

```bash
apptainer build af3_torch.sif af3_torch/environment/apptainer.def
```

Copy that file to your cluster, and run this next to it:

```bash
mkdir -p weights/af3_torch out
mkdir -p -m 700 cache cache/jit
unset CC CXX CUDA_HOME CUDA_PATH
kit() { apptainer run --nv --bind "$PWD/weights/af3_torch":/weights/af3_torch --bind "$PWD/cache":/cache --bind "$PWD/out":/kit/af3_torch/out af3_torch.sif "$@"; }
export AF3_TORCH_PARAMS_DIR=/weights/af3_torch MODEL_OPT_JIT_ROOT=/cache/jit
kit install --weights /weights/af3_torch --fetch
```

Then type `kit` instead of `bash run.sh`, and give your own files as absolute paths. Repeat the `unset`, `kit()` and `export` lines in each new shell or job.

## Variables

| Variable | What it sets |
|---|---|
| `AF3_TORCH_PARAMS_DIR` | The weights folder |
| `AF3_TORCH_PY` | The PyTorch environment's Python |
| `AF3_TORCH_JAX_PY` | The JAX environment's Python |
| `AF3_TORCH_JAX_REPO` | The fork's source folder |

## Stock exceptions

The kit runs [a modified copy of xfold](opt/forward/af3t/af3_torch/xfold), with entry points for our optimizations and these changes:

- It handles the OpenFold3 weights and atom cross-attention as sokrypton/alphafold3 does.
- It fills unused template slots with gaps instead of alanine. Installing patches sokrypton/alphafold3 to match.
- Like AlphaFold 3, it runs `num_recycles + 1` passes, adds Gaussian noise during diffusion, and keeps coordinates in float32.
- Its kernels use 64-bit offsets, which large inputs need.

We also apply each `userCCD` only to its own input.

## Origins

<details>
<summary>How parts of our code were built (mostly from the docs of our September release)</summary>

These notes are about `opt/forward/af3t/` and `opt/af3_torch_opt/`.

- `trimul_exact` — triangle multiplication (every pair stack) through the shared core's TriMul provider's `exact` row (the module statement, whole-tensor, fixed layout). Kernel: the shared core's `af3t_form`, which is cuBLAS calls and small Triton kernels. Numerics: bitwise. Steps aside per shape where the provider's table does not state the row byte-equal for the card; `trimul` supersedes it under `fast` / `big`.
- lever `glu_proj` — the transition's gated linear unit + output projection (+ the block's residual add) as one Triton kernel with xfold's rounding points and accumulation order, checked byte-equal per shape in process. Bitwise. Steps aside by name (`c=384`, `c=128,rows<16384`, `c=64,…`); `transition` supersedes it under `fast` / `big`.

</details>
