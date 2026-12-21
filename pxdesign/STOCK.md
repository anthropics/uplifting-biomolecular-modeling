# PXDesign: versions and other ways to install

## Pin

The kit installs three packages from GitHub, without patching them:

| Package | Version | Commit |
|---|---|---|
| [PXDesign](https://github.com/bytedance/PXDesign) | 0.1.0 | `f7884413` |
| [Protenix](https://github.com/bytedance/Protenix) | 0.5.0+pxd | `d18aa1da` |
| [PXDesignBench](https://github.com/bytedance/PXDesignBench) | 0.1.2 | `f6d0d724` |

`stock/` contains unmodified parts of PXDesign and Protenix, which are under the Apache 2.0 license. Both `stock/` and the Docker image omit PXDesign's two proprietary fonts. PXDesignBench isn't in this repository, and has [its own license](THIRD_PARTY_NOTICES.md).

`run.sh install --weights` downloads `pxdesign_v0.1.0.pt` from ByteDance, along with the three Protenix checkpoints and the data files that PXDesign expects. They are checked against `stock/PINS.json`.

## Stack

The kit uses Python 3.11, PyTorch 2.3.1 and CUDA 12.1. All versions are in `environment/requirements.lock`.

### Install without Docker

You need [uv](../INSTALL.md#without-docker), git, the CUDA 12.1 toolkit with `nvcc` on your `PATH`, and version 11 of gcc and g++. On Ubuntu 24.04, install `g++-11` and run `export CC=gcc-11 CXX=g++-11`. Then run this from `pxdesign/`:

```bash
uv venv --seed --managed-python --python 3.11 ~/venvs/pxdesign
source ~/venvs/pxdesign/bin/activate
tmp=$(mktemp -d) && grep -v '^#' environment/requirements.lock > "$tmp/stack.txt" && pip install --no-deps --src "$HOME/src" -r "$tmp/stack.txt"
export PXDESIGN_CKPT_DIR=~/weights/pxdesign/checkpoint PROTENIX_DATA_ROOT_DIR=~/weights/pxdesign/ccd_cache
bash run.sh install --weights ~/weights/pxdesign
```

Continue with [Run](README.md#run) in the same folder. Replace `/inputs` with your own path, in the YAML file too.

The first run spends a few minutes compiling, so keep those compilers available. Repeat the `source` and `export` lines in each new shell.

### Install with Apptainer

On a machine with [Docker and Apptainer](../INSTALL.md#apptainer), [build the image](README.md#setup) and convert it:

```bash
apptainer build pxdesign-kit.sif pxdesign/environment/apptainer.def
```

Copy `pxdesign-kit.sif` to your cluster, and run this in its folder:

```bash
mkdir -p weights/pxdesign out
unset CC CXX CUDA_HOME CUDA_PATH
kit() { apptainer run --nv --bind "$PWD/weights/pxdesign":/weights/pxdesign --bind "$PWD/out":/kit/pxdesign/out pxdesign-kit.sif "$@"; }
export PXDESIGN_CKPT_DIR=/weights/pxdesign/checkpoint PROTENIX_DATA_ROOT_DIR=/weights/pxdesign/ccd_cache
kit install --weights /weights/pxdesign
```

Then type `kit` instead of `bash run.sh`. For `pxdesign parse-target`, use `apptainer exec` with the options in `kit()`. Replace `/inputs` with your folder's absolute path, in the YAML file too. Repeat the `unset`, `kit()` and `export` lines in each new shell or job.

## Variables

| Variable | Meaning |
|---|---|
| `PXDESIGN_CKPT_DIR` | The downloaded `checkpoint/` folder (required) |
| `PROTENIX_DATA_ROOT_DIR` | The downloaded `ccd_cache/` folder (required) |
| `PXDESIGN_OPT` | The mode |
| `MODEL_OPT_SERVERS` | `protenix-server.com` lets PXDesign send sequences to that public server |

## Differences from the original

Use `fast` or `big` if you have more than 26 chains, or if different targets in one run have the same file name. The other modes follow the original, which can mix them up.

## Origins

<details>
<summary>How parts of our code were built (mostly from the docs of our September release)</summary>

These notes are about `opt/forward/hoist/`.

| env | default | meaning |
|---|---|---|
| `PXD_HOIST_MODE` | `shape` | `shape`: hoisted ops are evaluated once on `N_sample`-expanded rows exactly like stock and the first slice is cached (or the whole tensor, if the slices differ) — the same values per element as stock; `rows`: evaluate on un-expanded rows (cheaper one-time prepare; last-ulp differences from cuBLAS choosing kernels by M) |

With `shape`, the add-on computes these **once per `sample_diffusion` call and sample-chunk size, by calling the stock sub-modules on the stock inputs in the stock shapes**, caches them, and replays them at every step.

</details>
