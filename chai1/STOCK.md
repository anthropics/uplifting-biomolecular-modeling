# Chai-1: versions and other ways to install

## Pin

`stock/` contains an unmodified copy of [`chai_lab`](https://github.com/chaidiscovery/chai-lab) 0.6.1 (commit `8d5ac0f9`). `run.sh install --weights` downloads Chai-1's weights (`models_v2/`), its conformer library and ESM-2 3B from Chai Discovery, and verifies their checksums (`stock/PINS.json`). Chai-1's code and weights are under the Apache 2.0 license, and ESM-2 is under the MIT license.

## Stack

The kit uses Python 3.11, PyTorch 2.13 and CUDA 13.0.

### Install without Docker

You need [uv](../INSTALL.md#without-docker), gcc, g++, Kalign (for templates) and the CUDA 13.0 toolkit. Set `CUDA_HOME` below to the toolkit's folder, and run this from `chai1/`:

```bash
uv venv --seed --managed-python --python 3.11.5 ~/venvs/chai1-kit
source ~/venvs/chai1-kit/bin/activate
tmp=$(mktemp -d) && grep -v -E '^(#|chai_lab==)' environment/requirements.lock > "$tmp/stack.txt" && python -m pip install --no-deps -r "$tmp/stack.txt"
python -m pip install --no-deps stock/chai_lab-0.6.1-py3-none-any.whl
mkdir -p -m 700 ~/kit-cache
export CUDA_HOME=/usr/local/cuda-13.0 CHAI_DOWNLOADS_DIR=~/weights/chai1 MODEL_OPT_JIT_ROOT=~/kit-cache
bash run.sh install --weights "$CHAI_DOWNLOADS_DIR"
```

Then continue with [Run](README.md#run), using your own input paths. Repeat the `source` and `export` lines in each new shell. With templates, end your command with `< /dev/null`, or Ubuntu 22.04's Kalign can hang.

### Install with Apptainer

On a machine with [Docker and Apptainer](../INSTALL.md#apptainer), [build the image](README.md#setup) and convert it:

```bash
apptainer build chai1-kit.sif chai1/environment/apptainer.def
```

Copy `chai1-kit.sif` to your cluster, and run this in its folder:

```bash
mkdir -p weights/chai1 out
mkdir -p -m 700 cache cache/jit
unset CC CXX CUDA_HOME CUDA_PATH
kit() { apptainer run --nv --bind "$PWD/weights/chai1":/weights/chai1 --bind "$PWD/cache":/cache --bind "$PWD/out":/kit/chai1/out chai1-kit.sif "$@"; }
export CHAI_DOWNLOADS_DIR=/weights/chai1 MODEL_OPT_JIT_ROOT=/cache/jit
kit install --weights /weights/chai1
```

From that folder, type `kit` instead of `bash run.sh`, with absolute paths to your files. Repeat the `unset`, `kit()` and `export` lines in each shell or job.

## Your own MSAs

Make `.a3m` files locally with [`colabfold_search`](https://github.com/sokrypton/ColabFold), searching each protein separately. Put each file in its own folder, and convert it:

```bash
chai-lab a3m-to-pqt /inputs/your_protein --output-directory /inputs/msas
```

Then pass `--msa-directory /inputs/msas`. These MSAs aren't paired across chains.

Or reuse the folder that `--use-msa-server` saves, such as `seed_42/msas/`. Don't mix the server's files across complexes, unless each has one protein chain.

## Templates

With the template server, list each protein once before any copies, or later proteins lose their templates.

## Restraints

Give each restraint a maximum distance, or the structures can contain NaN.

## Stock exceptions

`chai_lab` asks for a PyTorch older than 2.7, but every mode runs it on 2.13. You can ignore the messages about that.

`pred` has the settings and defaults of `chai-lab fold`. In `fast` and `big`, it ignores `--msa-directory` if an input has no protein.

On an A100, `exact` may differ from the original above 1,024 tokens (residues plus ligand atoms).

## Variables

`CHAI_DOWNLOADS_DIR` (required) is the weights folder, and `MODEL_OPT_JIT_ROOT` is the [compile cache](../INSTALL.md#compile-cache).
