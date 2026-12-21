# AlphaFold 3 (JAX): versions and other ways to install

## Pin

`stock/` contains an unmodified archive of [sokrypton/alphafold3](https://github.com/sokrypton/alphafold3) 3.1.4 (commit `bc32b22f`), with its Apache 2.0 license and notices.

`run.sh install --weights FOLDER` downloads the OpenFold3-preview2 weights (Apache 2.0) from `openfold.s3.amazonaws.com` and converts them, unless `FOLDER/p2/` already has weights. The kit doesn't include, download or use Google DeepMind's weights.

To use your own OpenFold3 checkpoint, convert it and pass `--model_dir out/my_weights` along with `--variant p2`:

```bash
"${AF3_JAX_PY:-/alphafold3_venv/bin/python}" "${AF3_JAX_REPO:-/app/alphafold}/convert_of3_weights.py" \
  --of3_checkpoint /inputs/my_checkpoint.pt --output_dir out/my_weights
```

## Stack

The kit uses Python 3.12, JAX 0.10.2 and CUDA 12.

### Install without Docker

You need 24 GB of RAM (12 GB to install), [uv](../INSTALL.md#without-docker), gcc and g++ (11 and 13 work), make, git, patch, zstd and the zlib headers. You don't need a CUDA toolkit, and can install without a GPU. From `af3_jax/`, build AlphaFold 3:

```bash
uv venv --seed --managed-python --python 3.12.1 ~/venvs/af3_jax/model
source ~/venvs/af3_jax/model/bin/activate
pip install --no-deps -r environment/requirements.lock
pip install --no-deps --target ~/venvs/af3_jax/model/msa_client \
  requests==2.34.2 urllib3==2.7.0 idna==3.19 certifi==2026.10.18 charset-normalizer==3.5.1
bash stock/unpack_src.sh ~/venvs/af3_jax/alphafold
(tmp=$(mktemp -d) && cp -a ~/venvs/af3_jax/alphafold "$tmp/af3src" &&
  cd "$tmp/af3src" && pip wheel --no-deps -w "$OLDPWD/stock/wheels" .)
pip install --no-deps stock/wheels/alphafold3_open-3.1.4-cp312-cp312-linux_x86_64.whl && build_data
```

Install the kit in a second environment. In each new shell or job, repeat the `source` and `export` lines below.

```bash
uv venv --seed --managed-python --python 3.12 ~/venvs/af3_jax/kit
source ~/venvs/af3_jax/kit/bin/activate
mkdir -p -m 700 ~/kit-cache
export AF3_JAX_REPO=~/venvs/af3_jax/alphafold AF3_JAX_PY=~/venvs/af3_jax/model/bin/python
export AF3_JAX_PARAMS_ROOT=~/weights/af3 MODEL_OPT_JIT_ROOT=~/kit-cache PYTHONHASHSEED=0
bash run.sh install --config h100 --weights "$AF3_JAX_PARAMS_ROOT"
```

Then continue with [Run](README.md#run), using your own input paths. `--use_msa_server` needs a GPU node with internet access. On a shared machine, keep passwords out of your options.

### Install with Apptainer

The Apptainer image can't search local databases. For that, [install without Docker](#install-without-docker).

On a machine with [Docker and Apptainer](../INSTALL.md#apptainer), [build the image](README.md#setup) and convert it:

```bash
apptainer build af3_jax.sif af3_jax/environment/apptainer.def
```

Copy that file to your cluster, and run this next to it:

```bash
mkdir -p weights/af3 out
mkdir -p -m 700 cache cache/jit
unset CC CXX CUDA_HOME CUDA_PATH
kit() { apptainer run --nv --bind "$PWD/weights/af3":/weights/af3 --bind "$PWD/cache":/cache --bind "$PWD/out":/kit/af3_jax/out af3_jax.sif "$@"; }
export AF3_JAX_PARAMS_ROOT=/weights/af3 MODEL_OPT_JIT_ROOT=/cache/jit
kit install --weights /weights/af3
```

Then type `kit` instead of `bash run.sh`, and give your own files as absolute paths. Repeat the `unset`, `kit()` and `export` lines in each new shell or job.

## Variables

| Variable | What it sets |
|---|---|
| `AF3_JAX_PARAMS_ROOT` | The weights folder, which contains `p2/` |
| `AF3_JAX_CACHE_ROOT` | The compile cache, instead of `MODEL_OPT_JIT_ROOT` |
| `AF3_JAX_PY`, `AF3_JAX_REPO` | AlphaFold 3's Python and source folder, outside a container |

## Stock exceptions

Installing applies [one patch](stock/patches/04_of3_empty_template_restype_gap.diff) to the original's `template_modules.py`. It fills unused template slots with gaps instead of alanine, as the OpenFold3 weights expect. `stock/src/` has this patch too.

Every mode also [pads inputs differently](README.md#notes) than the original. Except in `off`, we apply each `userCCD` only to its own input.
