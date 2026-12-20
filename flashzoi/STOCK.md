# Flashzoi: versions and other ways to install

## Pin

`stock/` contains [`borzoi-pytorch`](https://github.com/johahi/borzoi-pytorch) 0.5.1 (commit `8a05eb15`, Apache 2.0 license), which is installed unmodified. `run.sh install --weights` downloads `johahi/flashzoi-replicate-0` to `-3` (MIT license) from Hugging Face, unless the folder already has them. It then checks them against the checksums in `stock/PINS.json`.

## Stack

The kit uses Python 3.11, PyTorch 2.5.1 and CUDA 12.4. All versions are in `environment/requirements.lock`.

### Install without Docker

You need the NVIDIA driver, but not the CUDA toolkit. You can install on a login node with no GPU, and then run offline.

Every prediction job needs gcc (`build-essential` on Ubuntu). Unless you have [uv](../INSTALL.md#without-docker) 0.13.4 or newer, install it:

```bash
f=$(mktemp) && \
  curl -LsSf -o "$f" https://astral.sh/uv/0.13.4/install.sh && \
  echo "1f5390d273b0158bd5eaa3527ae049f3667baa881abb1e7c883dd637d84432f9  $f" | sha256sum -c - && \
  sh "$f" && rm -f "$f" && export PATH="$HOME/.local/bin:$PATH"
```

Run this from `flashzoi/`:

```bash
uv venv --seed --managed-python --python 3.11 ~/venvs/flashzoi
source ~/venvs/flashzoi/bin/activate
f=$(mktemp) && grep -v -E '^(#|pip==|borzoi-pytorch==)' environment/requirements.lock > "$f" && python -m pip install --no-deps -r "$f"
python -m pip install --no-deps stock/borzoi_pytorch-0.5.1-py3-none-any.whl
export FLASHZOI_WEIGHTS=~/weights/flashzoi HF_HUB_OFFLINE=1; unset HF_HUB_CACHE
HF_HUB_OFFLINE=0 HF_HUB_DISABLE_TELEMETRY=1 bash run.sh install --weights "$FLASHZOI_WEIGHTS"
mkdir -p in
```

Then continue with [Run](README.md#run). Repeat the `source` and `export` lines in each new shell.

### Install with Apptainer

On a machine with [Docker and Apptainer](../INSTALL.md#apptainer), [build the image](README.md#setup), then run this from the top of the repository:

```bash
apptainer build flashzoi-kit.sif flashzoi/environment/apptainer.def
```

Copy that file to your cluster, and run this next to it:

```bash
mkdir -p weights in out
mkdir -p -m 700 cache cache/jit
unset CC CXX CUDA_HOME CUDA_PATH HF_HUB_CACHE
kit() { apptainer exec --nv --pwd /kit/flashzoi --bind "$PWD/weights":/weights/flashzoi --bind "$PWD/cache":/cache --bind "$PWD/in":/kit/flashzoi/in --bind "$PWD/out":/kit/flashzoi/out flashzoi-kit.sif "$@"; }
export FLASHZOI_WEIGHTS=/weights/flashzoi MODEL_OPT_JIT_ROOT=/cache/jit HF_HUB_OFFLINE=1
kit env HF_HUB_OFFLINE=0 HF_HUB_DISABLE_TELEMETRY=1 bash run.sh install --weights /weights/flashzoi
```

Then continue with [Run](README.md#run), putting `kit` before each `bash` or `python` command. Keep using `in/` and `out/` for your files. Repeat the `unset`, `kit()` and `export` lines in each new shell or job script. To run your own script:

```bash
kit bash -c 'source configs/h100.env && FLASHZOI_OPT=exact python in/your_script.py'
```

## Variables

- `FLASHZOI_WEIGHTS` (required) is the weights folder.
- `FLASHZOI_OPT` sets the mode. Without it, your own scripts run the original code.
- `MODEL_OPT_JIT_ROOT` is the [compile cache](../INSTALL.md#compile-cache), unless you set `TRITON_CACHE_DIR`.

## Reproducing the original

Run again with `--mode off` and a new `--out`. Check that the results are identical, especially if your GPU isn't an H100. If they differ and you need the original's numbers, use `off`.

### How stock is run

Internally, `off` runs:

```python
models = [Borzoi.from_pretrained(name, revision=pin).to("cuda").eval() for name, pin in replicates]
with torch.autocast("cuda"):
    y = predict_tracks(models, sequence_one_hot, slices)
```

In either mode, `--det` turns on PyTorch's deterministic settings.

## Origins

<details>
<summary>How parts of our code were built (mostly from the docs of our September release)</summary>

These notes are about the kernels in `opt/forward/flashzoi_kit/flashzoi_engines/flashzoi/kits/v1_25/fz_exact.py`, and "stock" means the original.

- The kernels are the kit's own Triton kernels (`kits/v1_25/fz_exact.py`, compiled per card at first launch); they keep stock's fp16 activation dtype and reproduce each intermediate fp16 rounding of the stock op chain as an explicit round-to-nearest conversion (inline PTX, with floating-point contraction disabled), which is how every lever returns stock's bytes.
- `stage1` — the one-hot stem as one Triton kernel (`k_stage1_mma`): the DNA convolution as a tensor-core dot in cuDNN's reduction order with bias, max-pool, BatchNorm and GELU fused.
- `decoder_fused` — the decoder's BatchNorm→GELU sites as one Triton pass (`k_bn_gelu`) instead of cuDNN BatchNorm + ATen GELU.

</details>
