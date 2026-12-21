# ESM C: versions and other ways to install

## Pin

The kit installs [`esm`](https://github.com/Biohub/esm) 3.4.0 (commit `43ccece2`, MIT license) and Biohub's fork of `transformers` 4.57.6 (commit `ef32577f`, Apache 2.0) from GitHub, without patches. It doesn't support the versions on PyPI. `stock/` contains an unmodified copy of `esm`.

## Weights

`run.sh install --weights DIR` downloads `biohub/ESMC-300M`, `biohub/ESMC-600M` or `biohub/ESMC-6B` from Hugging Face to `DIR/hf`, and checks it against the checksums in `stock/PINS.json`.

The weights are under the MIT license. The model cards also list "other", linking to [this notice](stock/src/esm/THIRD_PARTY_NOTICE.md).

## Stack

The kit uses Python 3.12, PyTorch 2.11 and CUDA 13.0. Don't add `xformers`, which doesn't work with them. After you add any other package, run `pip install nvidia-cublas==13.10.0.20`, or `esm` can fail to import.

### Install without Docker

Use these steps on Ubuntu 22.04 or 24.04, and [Apptainer](#install-with-apptainer) on other systems. You can install on a login node, without a GPU.

You need git, g++ and the CUDA 13.0 toolkit. A cluster's GPU nodes need gcc. Unless you have uv 0.13.4 or newer, install it:

```bash
mkdir -p -m 700 ~/.cache
f=$(mktemp) && \
  curl -LsSf -o "$f" https://astral.sh/uv/0.13.4/install.sh && \
  echo "1f5390d273b0158bd5eaa3527ae049f3667baa881abb1e7c883dd637d84432f9  $f" | sha256sum -c - && \
  sh "$f" && rm -f "$f" && export PATH="$HOME/.local/bin:$PATH"
```

On Ubuntu 22.04, use conda to get a newer C++ library:

```bash
conda create -y -p ~/libstdcxx -c conda-forge 'libstdcxx-ng>=14'
export LD_LIBRARY_PATH="$HOME/libstdcxx/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
```

Run these commands in `esmc/`. You need all of them, even if you already have the weights.

```bash
uv venv --seed --managed-python --python 3.12 ~/venvs/esmc
source ~/venvs/esmc/bin/activate
python -m pip install --no-deps -r environment/requirements.lock
bash run.sh install --weights ~/weights/esmc --variant 600m
export HF_HOME=~/weights/esmc/hf HF_HUB_OFFLINE=1
```

Then continue with [Run](README.md#run), leaving `/kit/esmc/` out of the paths. In each new shell or job, go to `esmc/` and repeat the `source` and `export` lines, including `LD_LIBRARY_PATH` on Ubuntu 22.04.

### Install with Apptainer

On a machine with [Docker and Apptainer](../INSTALL.md#apptainer), [build the image](README.md#setup). Then convert it, from the top of this repository:

```bash
apptainer build esmc-kit.sif esmc/environment/apptainer.def
```

Copy `esmc-kit.sif` to a folder on your cluster. In that folder, download the weights:

```bash
unset CC CXX CUDA_HOME CUDA_PATH
mkdir -p weights
apptainer run --bind "$PWD/weights":/weights esmc-kit.sif install --weights /weights/esmc --variant 600m
```

On a GPU node, this writes `embeddings.pt` to the same folder:

```bash
unset CC CXX CUDA_HOME CUDA_PATH
apptainer exec --nv --bind "$PWD/weights":/weights --bind "$PWD":/work \
  --env HF_HOME=/weights/esmc/hf --env ESMC_OPT=exact \
  esmc-kit.sif python /kit/esmc/examples/embed.py /kit/esmc/examples/ubiquitin.fasta /work/embeddings.pt
```

## Variables

`HF_HOME` is the weights' `hf` folder. The compile cache is in your home folder, and you can move part of it with `TRITON_CACHE_DIR` (not `MODEL_OPT_JIT_ROOT`). The image sets `HF_HUB_OFFLINE=1`, so your scripts can't download other models.

## Origins

<details>
<summary>How parts of our code were built (mostly from the docs of our September release)</summary>

In this note on `opt/esmc_opt/kits/`, "TE" is NVIDIA's Transformer Engine:

- `residual_ln` — `x + y / sf` in one launch (ATen's opmath form) and residual + LayerNorm as CUDA C++ kernels from one source (`kernels.cu`; recipe `build.py`, flags `EXTENSION.json`), the LayerNorm mirroring the Transformer Engine forward template TE's own dispatch selects for the hidden size (one warp per row for 512 < d ≤ 2048, four warps per row for 2048 < d ≤ 8192) with the same contraction set; compiled once per machine by torch's extension builder with `nvcc` into `~/.cache/esmc_sdkfused/<ABI key>__<source+recipe sha>/` (by `run.sh install`, else at the first apply) and imported from there by every later process.

</details>
