# ESMFold2: versions and other ways to install

## Pin

`stock/` contains unmodified sources of [`esm`](https://github.com/Biohub/esm) 3.3.0 (commit `26b0bc2b`, MIT license) and Biohub's fork of `transformers` 4.57.6 (commit `ef32577f`, Apache 2.0), whose repository is no longer public. The install fetches both commits unchanged, from `Biohub/esm` and `huggingface/transformers`. `run.sh install --weights` downloads ESMFold2, ESMFold2-Fast and ESMC-6B from [Biohub](https://huggingface.co/biohub).

## Stack

The kit uses Python 3.12, PyTorch 2.13 and CUDA 13.0. Package versions are in `environment/requirements.lock`.

### Install without Docker

You need curl, git, g++ and the CUDA 13.0 toolkit. Unless you have uv 0.13.4 or newer, install it:

```bash
mkdir -p -m 700 ~/.cache
f=$(mktemp) && \
  curl -LsSf -o "$f" https://astral.sh/uv/0.13.4/install.sh && \
  echo "1f5390d273b0158bd5eaa3527ae049f3667baa881abb1e7c883dd637d84432f9  $f" | sha256sum -c - && \
  sh "$f" && rm -f "$f" && export PATH="$HOME/.local/bin:$PATH"
```

The `build_wheels.sh` step below needs internet but no GPU, and can take over an hour. For an H100 or H200, you can remove `--stack img_esmfold2_a100`. On a cluster, add `--jobs N`, and request N cores with 14 GB of RAM each.

Run this from `esmfold2/`, with your own path in `CUDA_HOME`:

```bash
uv venv --seed --managed-python --python 3.12.10 ~/venvs/esmfold2
source ~/venvs/esmfold2/bin/activate
grep -E '^pip==' environment/requirements.lock | xargs pip install --no-deps
sed -i '/emSign ECC Root CA - G3/,/END CERT/d' "$(python -m pip._vendor.certifi)"   # for CVE-2026-144304
grep -v -E '^(#|(flash_attn|transformer_engine|xformers)==)' environment/requirements.lock > "$VIRTUAL_ENV/stack.txt"
pip install --no-deps -r "$VIRTUAL_ENV/stack.txt"
CUDA_HOME=/usr/local/cuda-13.0 bash environment/build_wheels.sh --stack img_esmfold2_a100
export PYTHONHASHSEED=0 NVTE_FRAMEWORK=pytorch XFORMERS_IGNORE_FLASH_VERSION_CHECK=1
bash run.sh install --weights ~/weights/esmfold2
export HF_HOME=~/weights/esmfold2 HF_HUB_OFFLINE=1 HF_TOKEN_PATH=~/.cache/huggingface/token
mkdir -p -m 700 ~/kit-cache
export MODEL_OPT_JIT_ROOT=~/kit-cache
```

Then continue with [Run](README.md#run), using your own input paths. Repeat the `source` and `export` lines in each new shell. Folding also needs g++.

### Install with Apptainer

On a machine with [Docker and Apptainer](../INSTALL.md#apptainer), [build the image](README.md#setup) and convert it:

```bash
apptainer build esmfold2-kit.sif esmfold2/environment/apptainer.def
```

Copy `esmfold2-kit.sif` to your cluster, and run this in its folder:

```bash
mkdir -p weights/esmfold2 my_inputs out
mkdir -p -m 700 jit
unset CC CXX CUDA_HOME CUDA_PATH
kit() { apptainer run --nv --env HF_HOME=/weights/esmfold2 --bind "$PWD/weights/esmfold2":/weights/esmfold2 --bind "$PWD/my_inputs":/my_inputs --bind "$PWD/out":/kit/esmfold2/out esmfold2-kit.sif "$@"; }
export MODEL_OPT_JIT_ROOT="$PWD/jit"
kit install --weights /weights/esmfold2
```

Then continue with [Run](README.md#run), typing `kit` instead of `bash run.sh`. Repeat the `unset`, `kit()` and `export` lines in each new shell or job.

Your own scripts need a shell in the image. To open one, change `apptainer run` to `apptainer shell --pwd /kit/esmfold2` in `kit()`, and type `kit`.

## Variables

`HF_HOME` is the weights folder, and `MODEL_OPT_JIT_ROOT` is the [compile cache](../INSTALL.md#compile-cache).

## How stock is run

`--mode off` runs the original with its default settings. `--mode exact --det 1` [matches](../INSTALL.md#reproducing-the-original) `--mode off --backend fused --det 1`. The `--det 1` option needs a seed, and changes the model's default dropout and MSA masking.

## Differences from the original

With `--backend fused`, `off` can give wrong results for large inputs. The other modes include a fix.

Fixes in `fast` and `big` can change results if you use certain `ccd` codes, `--lm_dropout 0`, an MSA in aligned FASTA format, or an MSA pasted into the JSON. In single-GPU runs, they can also affect inputs with modified residues. With your own weights, bond lengths can be slightly less accurate than the original's.

In your own scripts, use only one GPU per process.
