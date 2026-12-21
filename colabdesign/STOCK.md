# BindCraft and ColabDesign: versions and other ways to install

## Pin

`stock/` contains unmodified copies of [ColabDesign](https://github.com/sokrypton/ColabDesign) 1.1.3 (commit `e31a56fe`) and [BindCraft](https://github.com/martinpacesa/BindCraft) (commit `efb5bfeb`). We leave out two prebuilt programs: `DAlphaBall.gcc`, which the kit doesn't use, and `dssp`.

Installing the kit downloads `dssp` to `stock/src/bindcraft/functions/`. `run.sh install --weights DIR` downloads DeepMind's five AlphaFold-Multimer v3 models to `DIR/params/params_model_{1..5}_multimer_v3.npz`, if they're missing. For manual downloads, `stock/PINS.json` has the URLs and checksums.

## Stack

The kit uses Python 3.10, JAX 0.6.0 and CUDA 12.9.

### Install without Docker

You need git, wget, gcc, g++, and glibc 2.34 or newer. If `ldd --version` shows an older one, use Apptainer.

If you don't have micromamba, install it:

```bash
f=$(mktemp) &&
  wget -qO "$f" https://github.com/mamba-org/micromamba-releases/releases/download/2.1.1-0/micromamba-linux-64 &&
  echo "0d2dd49fb0171f27a63175e2c21941aafabdd6e46f521c498620b4b14ff604d8  $f" | sha256sum -c - &&
  mkdir -p ~/.local/bin && install -m 755 "$f" ~/.local/bin/micromamba && rm -f "$f" &&
  ~/.local/bin/micromamba shell init -s bash -r ~/micromamba
eval "$("$HOME/.local/bin/micromamba" shell hook -s bash)"
```

Run this from `colabdesign/`. Ignore micromamba's `ERROR:` lines about binutils, cuda-nvcc and gdk-pixbuf.

```bash
micromamba create -y -n bindcraft-kit -f environment/conda-linux-64.lock
micromamba activate bindcraft-kit
sed -i '/emSign ECC Root CA - G3/,/END CERT/d' "$(python -m pip._vendor.certifi)"   # for CVE-2026-144304
python -m pip install --no-deps -r environment/requirements.lock
python -m pip install --no-deps --ignore-installed nvidia-cublas-cu12==12.9.3.13
for name in libcublas.so.12 libcublasLt.so.12; do
  f="$CONDA_PREFIX/lib/python3.10/site-packages/nvidia/cublas/lib/$name"
  [ -f "$f" ] && ln -sf "$f" "$(realpath "$CONDA_PREFIX/lib/$name")"
done
mkdir -p -m 700 ~/kit-cache
export COLABDESIGN_PARAMS_DIR=~/weights/af2 MODEL_OPT_JIT_ROOT=~/kit-cache
bash run.sh install --weights "$COLABDESIGN_PARAMS_DIR"
```

Then continue with [Run](README.md#run), using your own input paths. Repeat the `eval`, `activate` and `export` lines in each new shell or job.

### Install with Apptainer

On a machine with [Docker and Apptainer](../INSTALL.md#apptainer), [build the image](README.md#setup) and convert it:

```bash
apptainer build colabdesign.sif colabdesign/environment/apptainer.def
```

Copy the `.sif` file to your cluster, and run the commands below in its folder. Then type `kit` in place of `bash run.sh`, and give your own inputs as absolute paths. Repeat the `unset`, `kit()` and `export` lines in each new shell or job.

```bash
mkdir -p weights out
mkdir -p -m 700 cache cache/jit
unset CC CXX CUDA_HOME CUDA_PATH
kit() { apptainer run --nv --bind "$PWD/weights":/weights/af2 --bind "$PWD/cache":/cache --bind "$PWD/out":/kit/colabdesign/out colabdesign.sif "$@"; }
export COLABDESIGN_PARAMS_DIR=/weights/af2 MODEL_OPT_JIT_ROOT=/cache/jit
kit install --weights /weights/af2
```

## Variables

`design` loads the weights in `COLABDESIGN_PARAMS_DIR`, unless your `--advanced` file names another folder.

## Licences

BindCraft is under the MIT license, and ColabDesign is under the Beerware license. AlphaFold2's code is under Apache 2.0, and its weights are under CC BY 4.0. The [third-party notices](THIRD_PARTY_NOTICES.md) cover other components.
