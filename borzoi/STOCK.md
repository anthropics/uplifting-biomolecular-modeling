# Borzoi: versions and other ways to install

## Pin

`stock/` contains [Borzoi](https://github.com/calico/borzoi) (commit `5c93582`) and its library Baskerville 1.0.0 (commit `544073b`). Both are installed unmodified. `exact` runs our own modified copy of `borzoi_sad.py`.

`run.sh install --weights` downloads [the first of four human replicates](https://storage.googleapis.com/seqnn-share/borzoi/f0/model0_best.h5) from Calico, and checks it against the checksum in `stock/PINS.json`. If you use Calico's other weights, compare a few scores with `off`.

## Stack

The kit uses Python 3.10, TensorFlow 2.15.1 and CUDA 12.2, which may not work on Blackwell GPUs (B200, RTX 50). All versions are in `environment/requirements.lock`.

### Install without Docker

You need the NVIDIA driver, but not the CUDA toolkit. You can install on a login node with no GPU, and then run offline.

You also need [uv](../INSTALL.md#without-docker) and these system packages, mainly bedtools and a compiler. If your cluster lacks them, [use Apptainer](#install-with-apptainer).

```bash
sudo apt-get update && sudo apt-get install -y curl bedtools build-essential gfortran git libbz2-dev libcurl4-openssl-dev liblzma-dev libssl-dev zlib1g-dev
```

Run this from `borzoi/`:

```bash
uv venv --seed --managed-python --python 3.10.17 ~/venvs/borzoi
source ~/venvs/borzoi/bin/activate
export BORZOI_DIR=~/venvs/borzoi/src/borzoi BASKERVILLE_DIR=~/venvs/borzoi/src/baskerville
export PATH="$BORZOI_DIR/src/scripts:$PATH"
pip install --no-deps $(grep -E '^(pip|setuptools)==' environment/requirements.lock)
sed -i '/emSign ECC Root CA - G3/,/END CERT/d' "$(python -m pip._vendor.certifi)"   # for CVE-2026-144304
c=$(mktemp) && echo 'setuptools==84.0.0' > "$c"
PIP_CONSTRAINT="$c" pip install --no-deps -r <(grep -v -E '^(#|-e |setuptools==)' environment/requirements.lock)
mkdir -p "$BORZOI_DIR" "$BASKERVILLE_DIR" ~/weights/borzoi out
tar -xzf stock/baskerville-544073b.tar.gz -C "$BASKERVILLE_DIR" --strip-components=1 --skip-old-files
tar -xzf stock/borzoi-5c93582.tar.gz -C "$BORZOI_DIR" --strip-components=1 --skip-old-files
chmod +x "$BORZOI_DIR"/src/scripts/*.py
PIP_CONSTRAINT="$c" SETUPTOOLS_SCM_PRETEND_VERSION_FOR_BASKERVILLE=1.0.0 SETUPTOOLS_SCM_PRETEND_VERSION_FOR_BORZOI=1.0.1.dev7+g5c9358222 \
  pip install --no-deps -e "$BASKERVILLE_DIR" -e "$BORZOI_DIR"
bash run.sh install --weights ~/weights/borzoi
curl -L https://storage.googleapis.com/seqnn-share/helper/dependencies/hg38.ml.fa.gz | gunzip -c > ~/weights/borzoi/hg38.ml.fa
```

Then continue with [Run](README.md#run), using `~/weights/borzoi` in place of `/weights`. Your VCF files can be anywhere. In each new shell, go to `borzoi/` and repeat the `source` and `export` lines.

### Install with Apptainer

On a machine with [Docker and Apptainer](../INSTALL.md#apptainer), [build the image](README.md#setup), then run this from the top of the repository:

```bash
apptainer build borzoi-kit.sif borzoi/environment/apptainer.def
```

Copy that file to your cluster, and run this next to it:

```bash
mkdir -p weights inputs out
unset CC CXX CUDA_HOME CUDA_PATH
kit() { apptainer exec --nv --pwd /kit/borzoi --bind "$PWD/weights":/weights --bind "$PWD/inputs":/kit/borzoi/inputs --bind "$PWD/out":/kit/borzoi/out borzoi-kit.sif "$@"; }
export BORZOI_DIR=/opt/borzoi
kit bash run.sh install --weights /weights
curl -L https://storage.googleapis.com/seqnn-share/helper/dependencies/hg38.ml.fa.gz | gunzip -c > weights/hg38.ml.fa
```

Then continue with [Run](README.md#run), putting `kit` before each `bash` or `python` command. Keep using `inputs/` and `out/` for your files. Repeat the `unset`, `kit()` and `export` lines in each new shell or job script. To use `srun`, put it before `apptainer`.

## Variables

`BORZOI_DIR` names the folder with Borzoi's code, and `PATH` includes its scripts.

## Reproducing the original

Scores can vary between runs unless you add `--det 1` right after `sad`. For your own scripts, set `TF_CUDNN_USE_AUTOTUNE=0` instead. To compare, run `exact` and `off` that way, into two folders. With all tracks, `off` needs 16 GB of RAM. Check that the results are identical, especially if your GPU isn't an H100. If they differ and you need the original's numbers, use `off`.
