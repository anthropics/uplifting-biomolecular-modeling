# Mosaic: versions and other ways to install

## Pin

The kit needs these exact commits, which it installs from GitHub. `stock/` contains unmodified copies of their packages.

- [Mosaic](https://github.com/escalante-bio/mosaic) 0.1.0 (`70fec525`), which includes the ProteinMPNN weights
- [joltz](https://github.com/nboyd/joltz) 0.1.0 (`ed0f0425`)
- [Escalante Bio's fork of Boltz](https://github.com/escalante-bio/boltz) 2.2.1 (`1acc397b`)

Installing the kit adds our optimizations to Mosaic as the subpackage `mosaic.fast`. `run.sh install --weights` downloads Boltz-2's weights (MIT license) from Boltz's server or Hugging Face.

## Stack

The kit uses Python 3.12, JAX 0.10.2 and CUDA 12. For either install below, driver 550 is enough.

### Install without Docker

You need [uv](../INSTALL.md#without-docker), git, gcc and g++, but no CUDA toolkit. Run this from `mosaic/`:

```bash
uv venv --seed --managed-python --python 3.12.1 ~/venvs/mosaic-kit
source ~/venvs/mosaic-kit/bin/activate
mkdir -p -m 700 ~/kit-cache
export PYTHONHASHSEED=0 MOSAIC_CACHE_DIR=~/weights/mosaic MODEL_OPT_JIT_ROOT=~/kit-cache
python -m pip install $(grep -E '^(setuptools|wheel)==' environment/requirements.lock)
python -m pip install --no-deps -r <(grep -v '^pip==' environment/requirements.lock)
bash run.sh install --weights "$MOSAIC_CACHE_DIR"
```

Then continue with [Run](README.md#run), using your own input paths. Repeat the `source` and `export` lines in each new shell or job.

### Install with Apptainer

On a machine with [Docker and Apptainer](../INSTALL.md#apptainer), [build the image](README.md#setup) and convert it:

```bash
apptainer build mosaic-kit.sif mosaic/environment/apptainer.def
```

Copy the `.sif` file to your cluster, and run the commands below in its folder. Then type `kit` in place of `bash run.sh`, and give your inputs as absolute paths. Repeat the `unset`, `kit()` and `export` lines in each new shell or job.

```bash
mkdir -p weights out
mkdir -p -m 700 cache cache/jit
unset CC CXX CUDA_HOME CUDA_PATH
kit() { apptainer run --nv --bind "$PWD/weights":/weights/mosaic --bind "$PWD/cache":/cache --bind "$PWD/out":/kit/mosaic/out mosaic-kit.sif "$@"; }
export MOSAIC_CACHE_DIR=/weights/mosaic MODEL_OPT_JIT_ROOT=/cache/jit
kit install --weights /weights/mosaic
```

To run your own script there:

```bash
apptainer exec --nv --bind "$PWD/weights":/weights/mosaic --bind "$PWD/cache":/cache mosaic-kit.sif \
  bash -c 'source /kit/mosaic/configs/h100.env && MOSAIC_OPT=fast python your_script.py'
```

## Variables

- `MOSAIC_CACHE_DIR` is the weights folder.
- `MOSAIC_OPT_CACHE_ROOT` is the cache folder, which `warm` needs. `--config` or `source configs/h100.env` puts it under `MODEL_OPT_JIT_ROOT`.
- `MOSAIC_OPT_CACHE_DIR` gives a script its own cache folder.
- `MOSAIC_OPT_FORCE=1` lets a script use commits other than those above.

## Using an MSA file in a script

Use this in place of `model.binder_features`. It contacts no server, as long as every protein has an `msa` line. The `.a3m` file is ignored unless its first sequence is exactly your target. Keep each sequence on one line.

```python
from mosaic.losses.boltz2 import load_features_and_structure_writer

features, writer = load_features_and_structure_writer(f"""
version: 1
sequences:
  - protein:
      id: [A]
      sequence: {"X" * binder_length}
      msa: empty
  - protein:
      id: [B]
      sequence: {target_sequence}
      msa: /inputs/target.a3m
""")
```

## Repeating a design

As in the original, the same seed can give different designs. To make `run.sh design` repeatable, use `--mode exact`, and first run your command once with `warm` in place of `design`. Keep the same `--seed`, inputs and GPU model. `warm` tries to download the example's PDB entry, but works without it.
