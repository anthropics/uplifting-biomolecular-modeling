# BoltzGen: versions and other ways to install

## Pin

`stock/` contains an unmodified copy of [BoltzGen](https://github.com/HannesStark/boltzgen) 0.3.2 (commit `31d9d9b9`). `run.sh install --weights` downloads the weights (`boltzgen-1`) and molecule data (`inference-data`) from [Hugging Face](https://huggingface.co/boltzgen), at the snapshots in `stock/PINS.json`. After that, the kit runs offline. The code and weights are under the MIT license.

## Stack

The kit uses Python 3.11, PyTorch 2.13 and CUDA 13.0. All versions are in `environment/requirements.lock`.

### Install without Docker

You need [uv](../INSTALL.md#without-docker), gcc and g++, but no CUDA toolkit. Run this from `boltzgen/`:

```bash
uv venv --seed --managed-python --python 3.11.5 ~/venvs/boltzgen
source ~/venvs/boltzgen/bin/activate
grep -E '^(setuptools|wheel)==' environment/requirements.lock | xargs python -m pip install --no-deps
f=$(mktemp) && grep -v -E '^(#|pip==|boltzgen==)' environment/requirements.lock > "$f" && python -m pip install --no-deps -r "$f"
python -m pip install --no-deps stock/boltzgen-0.3.2-py3-none-any.whl
export BOLTZGEN_CACHE=~/weights/boltzgen PYTHONHASHSEED=0 CFLAGS=-g0
bash run.sh install --weights "$BOLTZGEN_CACHE"
```

Then continue with [Run](README.md#run), using your own input paths. Repeat the `source` and `export` lines in each new shell.

If your environment already has pip and an unmodified BoltzGen 0.3.2 from PyPI, start at the `export` line. The kit may stop with an error if your package versions differ from `requirements.lock`.

### Install with Apptainer

On a machine with [Docker and Apptainer](../INSTALL.md#apptainer), [build the image](README.md#setup) and convert it:

```bash
apptainer build boltzgen-kit.sif boltzgen/environment/apptainer.def
```

Copy `boltzgen-kit.sif` to your cluster, and run this in its folder:

```bash
mkdir -p weights runs
mkdir -p -m 700 jit
unset CC CXX CUDA_HOME CUDA_PATH
kit() { apptainer run --nv --bind "$PWD/weights":/weights/boltzgen --bind "$PWD/runs":/kit/boltzgen/runs boltzgen-kit.sif "$@"; }
export BOLTZGEN_CACHE=/weights/boltzgen MODEL_OPT_JIT_ROOT="$PWD/jit"
kit install --weights /weights/boltzgen
```

From that folder, type `kit` instead of `bash run.sh`, with absolute input paths. Repeat the `unset`, `kit()` and `export` lines in each new shell or job.

## Variables

Set `BOLTZGEN_CACHE` to the folder that contains the weights.

## Running the original (how stock is run)

`--mode off` runs BoltzGen's own steps, with an optional `--seed`.

## Libraries (stock exceptions)

Every mode uses cuEquivariance's build for CUDA 13 instead of 12. On an H100, H200 or A100, ignore its warning about an `SM100f` kernel.

## Differences from the original

`fast` and `big` load the `adherence` checkpoint differently, so their scores can differ. As in the original, a run of `exact` or `off` on several GPUs doesn't use that checkpoint.

`fast` and `big` also fix some bugs in how specs are read, and tell you if yours is affected. `exact` only warns.

If a run on several GPUs fails, its latest designs may not be saved. With `--reuse`, every mode but `off` keeps finished sequences, and may add designs to make up for missing or deleted ones.

In `exact` and `off`, write residue lists without spaces, as in `60,62`.

If you set `compile_pairformer=true` or compile the model yourself, `exact` may not match `off`.
