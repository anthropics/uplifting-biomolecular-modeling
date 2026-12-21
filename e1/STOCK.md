# Profluent-E1: versions and other ways to install

## Pin

The kit installs [Profluent-E1](https://github.com/Profluent-AI/E1) 1.0.0 (commit `bfd2620a`) from GitHub, without patches. `stock/` contains unmodified copies of that code and of [its normalization kernel](stock/hub_kernel/SOURCE.md).

## Weights

`run.sh install --weights` downloads `E1-150m`, `E1-300m` and `E1-600m` from [Hugging Face](https://huggingface.co/Profluent-Bio), and checks them against the checksums in `stock/PINS.json`. The code and weights are under the [Profluent-E1 Clickthrough License Agreement](stock/src/LICENSE).

Don't add or edit files in these models' folders, or the kit can stop with an error. To use your own weights, pass `--model-name FOLDER` to `run.sh score`, or load them [from Python](README.md#from-python).

## Stack

The kit uses Python 3.12, PyTorch 2.8 and CUDA 12.8. Don't upgrade to `transformers` 5, which can give wrong results.

### Install without Docker

Use these steps, or [Apptainer](#install-with-apptainer). You can install on a login node, without a GPU.

You need git, gcc and glibc 2.32 or newer (Ubuntu 22.04 or RHEL 9). A cluster's GPU nodes need gcc too. Unless you have uv 0.13.4 or newer, install it:

```bash
mkdir -p -m 700 ~/.cache
f=$(mktemp) && \
  curl -LsSf -o "$f" https://astral.sh/uv/0.13.4/install.sh && \
  echo "1f5390d273b0158bd5eaa3527ae049f3667baa881abb1e7c883dd637d84432f9  $f" | sha256sum -c - && \
  sh "$f" && rm -f "$f" && export PATH="$HOME/.local/bin:$PATH"
```

Run these commands in `e1/`. You need all of them, even if you already have the weights.

```bash
uv venv --seed --managed-python --python 3.12 ~/venvs/e1
source ~/venvs/e1/bin/activate
python -m pip install --no-deps -r <(grep -v '^pip==' environment/requirements.lock)
bash run.sh install --weights ~/weights/e1/hf_home
mkdir -p -m 700 ~/kit-cache
export HF_HOME=~/weights/e1/hf_home HF_HUB_OFFLINE=1 MODEL_OPT_JIT_ROOT=~/kit-cache
```

Then continue with [Run](README.md#run), using your own input paths. In each new shell or job, go to `e1/` and repeat the `source` and `export` lines.

### Install with Apptainer

On a machine with [Docker and Apptainer](../INSTALL.md#apptainer), [build the image](README.md#setup). Then convert it, from the top of this repository:

```bash
apptainer build e1-kit.sif e1/environment/apptainer.def
```

Copy `e1-kit.sif` to your cluster, and run these commands in the same folder. Then type `kit` in place of `bash run.sh`, and give your inputs as absolute paths.

```bash
unset CC CXX CUDA_HOME CUDA_PATH
mkdir -p weights out
mkdir -p -m 700 cache cache/jit
kit() { apptainer run --nv --bind "$PWD/weights":/weights --bind "$PWD/cache":/cache --bind "$PWD/out":/kit/e1/out e1-kit.sif "$@"; }
kit install --weights /weights/e1/hf_home
export HF_HOME=/weights/e1/hf_home HF_HUB_OFFLINE=1 MODEL_OPT_JIT_ROOT=/cache/jit
```

Repeat the `unset`, `kit()` and `export` lines in each new shell or job. To run your own script from that folder:

```bash
apptainer exec --nv --bind "$PWD/weights":/weights --bind "$PWD/cache":/cache e1-kit.sif \
  bash -c 'source /kit/e1/configs/h100.env && E1_OPT=exact E1_VARIANT=600m python your_script.py'
```

## Variables

`HF_HOME` is the weights folder, and `MODEL_OPT_JIT_ROOT` is the [compile cache](../INSTALL.md#compile-cache). The image and `--config` set `HF_HUB_OFFLINE=1`, so runs stay offline.

On a T4, the model only runs if you set `USE_FLASH_ATTN=0` (with `--env` in Apptainer), and it gets no speedup.
