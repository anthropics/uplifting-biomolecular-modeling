# RFdiffusion: versions and other ways to install

## Pin

`stock/` contains the unmodified source code of RFdiffusion 1.1.0 (commit `86507b65`), without its examples or helper scripts. RFdiffusion's code and weights are under the BSD 3-Clause license, and its copy of NVIDIA's SE(3)-Transformer is under the MIT license.

`run.sh install --weights` downloads `Base_ckpt.pt` and `Complex_base_ckpt.pt` from the Institute for Protein Design, and checks them against `stock/PINS.json`. For other checkpoints, download them over HTTPS into the same folder, using the links in [RFdiffusion's README](https://github.com/RosettaCommons/RFdiffusion). Then repeat that command to check them.

## Stack

The kit uses Python 3.11, PyTorch 2.4.0 and CUDA 12.1, which are newer than RFdiffusion asks for. All versions are in `environment/requirements.lock`.

The kit installs an unofficial copy of the DGL library from Hugging Face. That copy is checked against the official file's checksum.

### Install without Docker

You need [uv](../INSTALL.md#without-docker), git, gcc and g++, but no CUDA toolkit. Run this from the top of this repository:

```bash
uv venv --seed --managed-python --python 3.11.5 ~/venvs/rfdiffusion1
source ~/venvs/rfdiffusion1/bin/activate
pip install --no-deps -r rfdiffusion1/environment/requirements.lock
git clone https://github.com/RosettaCommons/RFdiffusion && git -C RFdiffusion checkout 86507b6538f51fce57b5a72477165f03999ed7ae
pip install --no-deps -e RFdiffusion/env/SE3Transformer -e RFdiffusion
export PYTHONHASHSEED=0 CFLAGS=-g0 CC=gcc CXX=g++ WEIGHTS=~/weights/rfdiffusion
cd rfdiffusion1
bash run.sh install --weights "$WEIGHTS"
```

Then continue with [Run](README.md#run) in `rfdiffusion1/`, using your own input paths. Repeat the `source` and `export` lines in each new shell or job.

### Install with Apptainer

On a machine with [Docker and Apptainer](../INSTALL.md#apptainer), [build the image](README.md#setup) and convert it:

```bash
apptainer build rfdiffusion1-kit.sif rfdiffusion1/environment/apptainer.def
```

Copy `rfdiffusion1-kit.sif` to your cluster, and run this in its folder:

```bash
mkdir -p weights/rfdiffusion out/schedules
mkdir -p -m 700 cache cache/jit
unset CC CXX CUDA_HOME CUDA_PATH
kit() { apptainer run --nv --bind "$PWD/weights/rfdiffusion":/weights/rfdiffusion --bind "$PWD/cache":/cache --bind "$PWD/out":/kit/rfdiffusion1/out --bind "$PWD/out/schedules":/opt/rfd/schedules rfdiffusion1-kit.sif "$@"; }
export WEIGHTS=/weights/rfdiffusion MODEL_OPT_JIT_ROOT=/cache/jit
kit install --weights "$WEIGHTS"
```

Then type `kit` instead of `bash run.sh`. For your own target, set `inference.input_pdb` to the file's absolute path. With `--mode off`, also pass `hydra.run.dir=out/hydra`. Repeat the `unset`, `kit()` and `export` lines in each new shell or job.

## Variables

The installs above set `WEIGHTS` (the folder of checkpoints), and don't need `RFD_ROOT` (RFdiffusion's folder). `MODEL_OPT_JIT_ROOT` is the folder for the [compile cache](../INSTALL.md#compile-cache).

## Origins

<details>
<summary>How parts of our code were built (mostly from the docs of our September release)</summary>

This note is about `opt/forward/se3fast_addon/`.

- `T2` — dense SE(3)-Transformer layer (`se3fast_addon/rfd_se3fast/`, `RFD_SE3FAST=t2`): a destination-major dense formulation of the SE(3) layer with two fused Triton kernels (the radial-MLP trunk; the last radial layer × per-edge contraction) in all 40 structure-module calls per step, armed in the driver process before the model imports. It allocates dense (L, L, ·) edge tensors, which is why `fast` reaches shorter maximum lengths than `exact`. Numerics: fp32 re-association (`tl.dot` at ieee precision), run-to-run deterministic. Kernel: the kit's `rfd_se3fast/kernels.py` (Triton; launch geometry per compute capability in `geometry.py` — rows for 9.0 and 8.0, other capabilities take the 9.0 row).

</details>
