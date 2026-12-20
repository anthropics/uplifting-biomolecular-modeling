# AF2 initial guess: versions and other ways to install

## Pin

`stock/` contains an unmodified archive of [dl_binder_design](https://github.com/nrbennet/dl_binder_design) (commit `cafa3853`, MIT license), which includes the AlphaFold2 code (Apache 2.0).

`run.sh install --weights FOLDER` downloads DeepMind's `alphafold_params_2022-12-06.tar`, and keeps only `params_model_1_ptm.npz` (373 MB), in `FOLDER/params/`. DeepMind publishes these weights under [CC BY 4.0](https://github.com/google-deepmind/alphafold#model-parameters-license). The CC BY-NC 4.0 license in the original's `af2_initial_guess/README.md` refers to the 2021 weights.

## Stack

The kit uses Python 3.11, JAX 0.5.3 and CUDA 12. All versions are in `environment/requirements.lock`.

### Install without Docker

You need [uv](../INSTALL.md#without-docker), tar and patch. You don't need a CUDA toolkit, and can install without a GPU. Run this from `af2ig/`:

```bash
uv venv --seed --managed-python --python 3.11 ~/venvs/af2ig
source ~/venvs/af2ig/bin/activate
grep -v '^#' environment/requirements.lock | python -m pip install --no-deps -r /dev/stdin
export AF2IG_DIR=$PWD/dl_binder_design/af2_initial_guess AF2_PARAMS=~/weights/af2ig PYTHONHASHSEED=0
bash run.sh install --weights "$AF2_PARAMS"
```

Then continue with [Run](README.md#run), using your own input paths. In each new shell or job, go to `af2ig/` and repeat the `source` and `export` lines.

### Install with Apptainer

On a machine with [Docker and Apptainer](../INSTALL.md#apptainer), [build the image](README.md#setup) and convert it:

```bash
apptainer build af2ig-kit.sif af2ig/environment/apptainer.def
```

Copy that file to your cluster, and run this next to it:

```bash
mkdir -p weights/af2ig out
kit() { apptainer run --nv --bind "$PWD/weights/af2ig":/weights/af2ig --bind "$PWD/out":/kit/af2ig/out af2ig-kit.sif "$@"; }
export AF2_PARAMS=/weights/af2ig
kit install --weights /weights/af2ig
```

Then type `kit` instead of `bash run.sh`, and give your own files as absolute paths. Repeat the `kit()` and `export` lines in each new shell or job.

## Differences from the original

`run.sh install` unpacks the original into `dl_binder_design/` and applies [our patches](opt/forward/af2ig_kit/patches). They update two imports, and add our optimizations and the script `predict_pdb.py`.

Every mode, including `off`, runs that script in place of `predict.py`. It has the same model settings and score definitions, but doesn't use PyRosetta. It reads and writes PDB files itself, and builds missing side chains and backbone oxygens.

## Origins

<details>
<summary>How parts of our code were built (mostly from the docs of our September release)</summary>

Our patches apply to this code, whose license files are in `opt/forward/af2ig_kit/upstream/`.

- nrbennet/dl_binder_design @ `cafa3853ac94dceb1b908c8d9e6954d71749871a` (2024-01-10), MIT licence (`LICENSE.dl_binder_design.MIT.txt`); its `af2_initial_guess/alphafold/` is DeepMind's AlphaFold 2 with the initial-guess modification, Apache-2.0 (`LICENSE.alphafold.Apache-2.0.txt`).

</details>
