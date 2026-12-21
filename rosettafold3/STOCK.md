# RoseTTAFold3: versions and other ways to install

## Pin

The install fetches RF3 from [foundry](https://github.com/RosettaCommons/foundry) at commit `4010e3e2e`, under the BSD 3-Clause license. `stock/` contains an unmodified copy of that code.

`run.sh install --weights` downloads `rf3_foundry_01_24_latest_remapped.ckpt` from foundry's server, under that project's terms. Its address and checksum are in `stock/PINS.json`. You can pass RF3's other checkpoints with `--ckpt`, but we haven't tested them.

## Stack

The kit uses Python 3.12, PyTorch 2.13 and CUDA 13.0 (driver 580 or newer). All versions are in `environment/requirements.lock`.

### Install without Docker

You need [uv](../INSTALL.md#without-docker), git, gcc and g++, but no CUDA toolkit. You can install on a login node. Compute nodes also need gcc. Run this from `rosettafold3/`:

```bash
uv venv --seed --managed-python --python 3.12.1 ~/venvs/rosettafold3
source ~/venvs/rosettafold3/bin/activate
t=$(mktemp) && grep -v '^#' environment/requirements.lock > "$t" && python -m pip install --no-deps -r "$t"
python -m pip install --no-deps --force-reinstall nvidia-cudnn-cu13==9.20.0.48 nvidia-nccl-cu13==2.29.7
mkdir -p -m 700 "$HOME/kit-cache"
export PYTHONHASHSEED=0 CFLAGS=-g0 MODEL_OPT_JIT_ROOT="$HOME/kit-cache"
export ROSETTAFOLD3_OPT_STOCK_PYTHON="$(command -v python)"
export ROSETTAFOLD3_OPT_CKPT="$HOME/weights/rosettafold3/rf3_foundry_01_24_latest_remapped.ckpt"
bash run.sh install --make-venv --weights "$HOME/weights/rosettafold3"
```

Then continue with [Run](README.md#run), using your own input and output paths. Repeat the `source` and `export` lines in each new shell or job.

### Install with Apptainer

On a machine with [Docker and Apptainer](../INSTALL.md#apptainer), [build the image](README.md#setup) and convert it:

```bash
apptainer build rosettafold3.sif rosettafold3/environment/apptainer.def
```

Copy that file to your cluster, and run this next to it. The last line downloads the weights.

```bash
mkdir -p weights out
mkdir -p -m 700 jit
unset CC CXX CUDA_HOME CUDA_PATH
kit() { apptainer run --nv --bind "$PWD/weights":/weights --bind "$PWD/out":/kit/rosettafold3/out rosettafold3.sif "$@"; }
export MODEL_OPT_JIT_ROOT="$PWD/jit" ROSETTAFOLD3_OPT_CKPT=/weights/rosettafold3/rf3_foundry_01_24_latest_remapped.ckpt
apptainer exec --env PYTHONSAFEPATH=1 --bind "$PWD/weights":/weights rosettafold3.sif /kit/rosettafold3/opt/venv/bin/python -m rosettafold3_opt.weights /weights/rosettafold3
```

Then continue with [Run](README.md#run). Type `kit` in place of `bash run.sh`, and give your own inputs as absolute paths. Repeat the `unset`, `kit()` and `export` lines in each new shell or job.

## GPU cards

The H200 runs the H100's code. On an A100, the kit skips a few optimizations, which isn't an error.

## Variables

| Variable | What it sets |
|---|---|
| `ROSETTAFOLD3_OPT_CKPT` | The weights file for `run.sh` |
| `ROSETTAFOLD3_OPT` | The mode, if you don't pass `--mode` |
| `ROSETTAFOLD3_OPT_STOCK_PYTHON` | The Python that runs `off` |
| `MODEL_OPT_JIT_ROOT` | The [compile cache](../INSTALL.md#compile-cache) folder |

If you use RF3's own variables, such as `LOCAL_MSA_DIRS`, export them in your shell, or the kit may miss them.

## Changes to RF3

`off` runs the untouched original. The other modes run a second copy in `opt/venv`, where the install [replaces four files and adds one](opt/forward/rf3_sampler_addon/NOTICE). This kit has no `--det` option for identical reruns.

Use `fast` or `big` for inputs with insertion codes, residue selections or very large SMILES ligands. The other modes can misread them.

With `off` or `--n_gpu`, `skip_existing=true` can skip an input whose results were only partly written.
