# Genie 3: versions and other ways to install

## Pin

The install fetches [Genie 3](https://github.com/aqlaboratory/genie3) (commit `d77ae5ac`, Apache 2.0), and `stock/` contains part of it. Neither is modified. The `v1` weights come from [Hugging Face](https://huggingface.co/yeqinglin/genie3).

## Stack

The kit uses Python 3.10, PyTorch 2.7.1 and CUDA 12.6. All versions are in `environment/requirements.lock`. Don't upgrade PyTorch, because newer versions change the designs in every mode.

### Install without Docker

You need curl, git, gcc, g++ and [uv](../INSTALL.md#without-docker) 0.13.4 or newer. Run this from `genie3/`. The first line installs uv if you don't have it.

```bash
command -v uv >/dev/null || { f=$(mktemp) && curl -LsSf -o "$f" https://astral.sh/uv/0.13.4/install.sh && echo "1f5390d273b0158bd5eaa3527ae049f3667baa881abb1e7c883dd637d84432f9  $f" | sha256sum -c - && sh "$f" && rm -f "$f" && export PATH="$HOME/.local/bin:$PATH"; }
uv venv --seed --managed-python --python 3.10 ~/venvs/genie3
source ~/venvs/genie3/bin/activate
pip install -U pip
t=$(mktemp) && grep -v -E '^(#|-e |pip==)' environment/requirements.lock > "$t" && pip install --no-deps -r "$t"
pip install --no-deps --no-build-isolation --src ~/venvs/genie3/src $(grep '^-e ' environment/requirements.lock)
export GENIE3_ROOT=~/venvs/genie3/src/genie3 GENIE3_WEIGHTS=~/weights/genie3/pretrained/v1 PYTHONHASHSEED=0 CFLAGS=-g0
bash run.sh install --weights ~/weights/genie3
```

Then continue with [Run](README.md#run). Repeat the `source` and `export` lines in each new shell.

### Install with Apptainer

On a machine with [Docker and Apptainer](../INSTALL.md#apptainer), [build the image](README.md#setup) and convert it:

```bash
apptainer build genie3-kit.sif genie3/environment/apptainer.def
```

Copy `genie3-kit.sif` to your [cluster](../INSTALL.md#clusters), and run this in its folder:

```bash
mkdir -p weights inputs out lightning_logs
mkdir -p -m 700 cache cache/jit
unset CC CXX CUDA_HOME CUDA_PATH
kit() { apptainer run --nv --bind "$PWD/weights":/weights/genie3 --bind "$PWD/cache":/cache --bind "$PWD/inputs":/inputs --bind "$PWD/out":/kit/genie3/out --bind "$PWD/lightning_logs":/opt/genie3/lightning_logs genie3-kit.sif "$@"; }
export GENIE3_ROOT=/opt/genie3 GENIE3_WEIGHTS=/weights/genie3/pretrained/v1 MODEL_OPT_JIT_ROOT=/cache/jit
kit install --weights /weights/genie3
```

Then type `kit` in place of `bash run.sh`. Repeat the `unset`, `kit()` and `export` lines in each shell or job.

### Install with conda

These steps add the kit to your own conda install of Genie 3, which must be commit `d77ae5ac`, unedited. We haven't tested them. Run this from this repository's `genie3/` folder:

```bash
export GENIE3_ROOT=/path/to/your/genie3
conda activate genie3
bash run.sh install --weights "$GENIE3_ROOT"
```

Then continue with [Run](README.md#run). Repeat the `export` and `conda` lines in each new shell. Run `prepare.py` and `genie3` commands from `$GENIE3_ROOT`.

#### Getting sequences and scores

After the README's example, run this from `genie3/`. It only works on backbones made with the conda install. It uses ColabFold, so [keep it offline for confidential sequences](../SECURITY.md#network).

```bash
request=$PWD/out/example/request.yaml
(cd "$GENIE3_ROOT" && genie3 evaluate -c "$request" && genie3 evaluate --reduce -c "$request")
```

The [results](stock/src/README.md#evaluation-results-2) go in `out/example/01_bhrf1/results/`. `info.csv` has the scores, and the PDB files in `v0_success/` have the passing designs' sequences.

## Variables

`GENIE3_ROOT` is Genie 3's folder. `GENIE3_WEIGHTS` is the folder with `config.yaml` and `checkpoints/step=600000.ckpt`. If it isn't set, and your experiment file names no weights, the kit uses `$GENIE3_ROOT/pretrained/v1`. You usually need `MODEL_OPT_SERVERS` to [send sequences](README.md#your-own-target), even without `GENIE3_OPT`.

## Notes

On several GPUs, `off` can leave some designs out of its output tables.
