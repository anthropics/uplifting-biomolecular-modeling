# ColabFold: versions and other ways to install

## Pin

`stock/` contains unmodified wheels of [`colabfold`](https://github.com/sokrypton/ColabFold) 1.6.1 (MIT license) and [`alphafold-colabfold`](https://github.com/sokrypton/alphafold) 2.3.13 (Apache 2.0). Each includes one data file from OpenStructure (LGPL 3.0).

`run.sh install --weights` downloads the AlphaFold2-Multimer v3 weights (CC BY 4.0) from DeepMind.

## Stack

The kit uses Python 3.11, JAX 0.5.3 and CUDA 12. All versions are in `environment/requirements.lock`. We turn off ColabFold's unified memory, because runs can stall with it.

### Install without Docker

You need [uv](../INSTALL.md#without-docker). Templates also need HH-suite and Kalign. You don't need a CUDA toolkit, and can install without a GPU. Run this from `colabfold/`:

```bash
uv venv --seed --managed-python --python 3.11 ~/venvs/colabfold
source ~/venvs/colabfold/bin/activate
pip install --no-deps -r environment/requirements.lock
export COLABFOLD_OPT_DATA_DIR=~/weights/af2_params
export TF_FORCE_UNIFIED_MEMORY=0 XLA_PYTHON_CLIENT_MEM_FRACTION=0.95
bash run.sh install --weights "$COLABFOLD_OPT_DATA_DIR"
```

Then continue with [Run](README.md#run), using your own input paths. Repeat the `source` and `export` lines in each new shell.

If your GPU nodes are offline, first do any MSA server search on a login node, with the same `pred` command and results folder. Add `--msa-only`, and leave out `--mode` and `--zip`. Your first monomer run needs internet access, because ColabFold downloads those weights then. To stay offline, add `--model-type alphafold2_multimer_v3`, which uses the Multimer model instead.

### Install with Apptainer

On a machine with [Docker and Apptainer](../INSTALL.md#apptainer), [build the image](README.md#setup) and convert it:

```bash
apptainer build colabfold-kit.sif colabfold/environment/apptainer.def
```

Copy that file to your cluster, and run this next to it:

```bash
mkdir -p weights/af2_params out
kit() { apptainer run --nv --bind "$PWD/weights/af2_params":/weights/af2_params --bind "$PWD/out":/kit/colabfold/out colabfold-kit.sif "$@"; }
export COLABFOLD_OPT_DATA_DIR=/weights/af2_params
kit install --weights /weights/af2_params
```

Then type `kit` instead of `bash run.sh`, and give your own files as absolute paths. Repeat the `kit()` and `export` lines in each new shell or job.

If your GPU nodes are offline, see [the note above](#install-without-docker).

## Variables

- `COLABFOLD_OPT_DATA_DIR` is required, and names the folder that contains `params/`. An existing ColabFold data folder works if it has the Multimer v3 weights. Don't skip `run.sh install`. It can overwrite weights that you changed, so back those up first.
- Outside Docker, compiled code is saved in `~/.cache/colabfold_opt/jit`. To move it, set `COLABFOLD_OPT_JIT_ROOT` to a private folder. `off` doesn't use it, so it compiles on every run.

## Reproducing the original

For `exact` and `off` to match, set these before both runs, and give each run a new results folder:

```bash
export XLA_FLAGS="--xla_gpu_autotune_level=0 --xla_gpu_deterministic_ops=true"
export JAX_COMPILATION_CACHE_DIR=$(mktemp -d)
```
