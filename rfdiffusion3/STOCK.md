# RFdiffusion3: versions and other ways to install

## Pin

`stock/` contains unmodified source code from [foundry](https://github.com/RosettaCommons/foundry), RFdiffusion3's repository, at commit `4010e3e2`. It is under the BSD 3-Clause license. `run.sh install --weights` uses foundry's installer to download `rfd3_latest.ckpt` from the Institute for Protein Design, and checks it against the checksum in `stock/PINS.json`.

## Stack

The kit uses Python 3.12, PyTorch 2.13 and CUDA 13.0 (driver 580 or newer). All versions are in `environment/requirements.lock`. The install also compiles NVIDIA's apex library, whose `FusedRMSNorm` RFdiffusion3 then uses.

The kit [patches](opt/forward/model_overlay/NOTICE) the installed `rfd3` package, so `--mode off` runs in a second, unmodified environment.

### Install without Docker

You need [uv](../INSTALL.md#without-docker), git, g++ and the CUDA 13.0 toolkit. Run this from the top of this repository, with your own path in `CUDA_HOME`. It can take an hour, and needs no GPU. With 16 GB of memory or less, first run `export MAX_JOBS=4`.

```bash
export CUDA_HOME=/usr/local/cuda-13.0
git clone https://github.com/RosettaCommons/foundry.git
git -C foundry checkout 4010e3e2e7350edada3e25a45c908c6bf407df4d
git clone https://github.com/NVIDIA/apex.git
git -C apex checkout a1d527a857e8da64c4e7237ca89ec699fb4d9eaf
wheel=rfdiffusion3/stock/wheels/apex-0.1-cp312-cp312-linux_x86_64.whl
grep -vE '^(apex|pip|rc-foundry)==' rfdiffusion3/environment/requirements.lock > rfd3-requirements.txt
for venv in ~/venvs/rfd3-original ~/venvs/rfd3-kit; do
  uv venv --seed --managed-python --python 3.12.1 "$venv"
  source "$venv/bin/activate" || break
  pip install --no-deps -r rfd3-requirements.txt ./foundry
  [ -f "$wheel" ] || (cd apex && pip install ninja==1.13.0 &&
    APEX_CPP_EXT=1 APEX_CUDA_EXT=1 TORCH_CUDA_ARCH_LIST="8.0;9.0+PTX" \
    pip wheel --no-deps --no-build-isolation -w ../rfdiffusion3/stock/wheels .)
  pip install --no-deps "$wheel"
  bash rfdiffusion3/run.sh install
  python -I rfdiffusion3/stock/check_pins.py --expect pristine
done
cd rfdiffusion3 && mkdir -p out
PYTHONSAFEPATH=1 ~/venvs/rfd3-kit/bin/python -m rfdiffusion3_opt.install apply
bash run.sh install --weights ~/weights/rfd3
mkdir -p -m 700 ~/kit-cache
python -c "import torch, fused_layer_norm_cuda"
```

If the last line fails, check the apex build's output. Otherwise, run these lines now, and in each new shell or job:

```bash
source ~/venvs/rfd3-kit/bin/activate
export RFDIFFUSION3_STOCK_PYTHON=$HOME/venvs/rfd3-original/bin/python
export RFD3_CKPT=$HOME/weights/rfd3/rfd3_latest.ckpt MODEL_OPT_JIT_ROOT=$HOME/kit-cache PYTHONHASHSEED=0
```

Then continue with [Run](README.md#run) from `rfdiffusion3/`. Use this environment instead of the container, and your own folder instead of `/inputs`. Runs need g++ too.

### Install with Apptainer

On a machine with [Docker and Apptainer](../INSTALL.md#apptainer), [build the image](README.md#setup) and convert it:

```bash
apptainer build rfdiffusion3-kit.sif rfdiffusion3/environment/apptainer.def
```

Copy `rfdiffusion3-kit.sif` to your cluster, and run this in its folder (a login node is fine):

```bash
mkdir -p weights/rfd3 inputs out
mkdir -p -m 700 cache cache/jit
unset CC CXX CUDA_HOME CUDA_PATH
kit() { apptainer run --nv --bind "$PWD/weights/rfd3":/weights/rfd3 --bind "$PWD/cache":/cache --bind "$PWD/inputs":/inputs --bind "$PWD/out":/kit/rfdiffusion3/out rfdiffusion3-kit.sif "$@"; }
export RFD3_CKPT=/weights/rfd3/rfd3_latest.ckpt MODEL_OPT_JIT_ROOT=/cache/jit
kit install --weights /weights/rfd3
apptainer exec rfdiffusion3-kit.sif tar -xzf /kit/rfdiffusion3/stock/foundry-4010e3e.tar.gz -C out foundry-4010e3e2/models/rfd3/docs
```

Then continue with [Run](README.md#run), but skip its `tar` line, and type `kit` instead of `bash run.sh`. Repeat the `unset`, `kit()` and `export` lines in each new shell or job.

## Variables

| Variable | What it sets |
|---|---|
| `RFD3_CKPT` | The [weights file](#pin) for `run.sh` |
| `RFDIFFUSION3_OPT` | The mode, if you don't pass `--mode` |
| `RFDIFFUSION3_STOCK_PYTHON` | The Python that runs `off` |
| `MODEL_OPT_JIT_ROOT` | The [compile cache](../INSTALL.md#compile-cache) folder |

## Reproducing the original

To get [the same designs](../INSTALL.md#reproducing-the-original) from `exact` and `off`, give both runs `--det 1` and the same `seed=`. On large inputs, `exact` can still differ or stop with an error. On an 80 GB GPU, that starts near 600 residues, unless you lower `diffusion_batch_size`.

## Origins

<details>
<summary>How parts of our code were built (mostly from the docs of our September release)</summary>

These notes are about `opt/forward/model_overlay/patched/rfd3/model/`.

- `RFD3_FZT` — fused SwiGLU transition: `Transition._forward_impl` for the (c, n·c) cells (128,256), (128,512), (256,512), (256,1024) on CUDA under bf16 autocast in eval mode, with gradients off and the layer unaltered, is served by the shared core's FlashPairformer transition kernel `opt_core.attn.pair_fused.transition` (Triton, impl `fpf`, `ln='stock'`: the module's own RMSNorm output in, stock's bf16 rounding points kept, the n·c hidden never written to memory; `layers/layer_utils.py`). Numerics: bitwise on the pinned stack. Steps aside, by name: on compute capability 7.5, always; on 8.0, row counts outside `FZT_ROWS_BY_CC` (`128x256` below 16384 rows, the other cells below 4096, any cell above 1048544) run the stock body — counted `cells_stock['rows<MIN:<cell>']` / `['rows>MAX:<cell>']`, named `rows_cc=8.0 rows_served=…` on the `APPLIED … layer_utils` line, by design; a cell the core's table does not serve on this compute capability / Triton runs the stock body under one `FALLBACK lever=RFD3_FZT reason=no-cell …` line. Both lines print with `MODEL_OPT_VERBOSE=1`.

| switch | file(s) | what it does |
|---|---|---|
| `RFD3_FZT` | `layers/layer_utils.py` | `Transition` served by the shared core's fused SwiGLU kernel (`opt_core.attn.pair_fused.transition`, impl fpf): the module's own RMSNorm output is the kernel's input, upstream's bf16 rounding points are kept, the hidden activation is never written to memory; served at the row counts of the running card's range (`FZT_ROWS_BY_CC`: every row count on compute capability 9.0; floors and a 1048544-row ceiling on 8.0, outside which upstream's statement runs by name, counted `rows<MIN` / `rows>MAX`) |

</details>
