# ChromBPNet: versions and other ways to install

## Pin

`stock/` contains an unmodified copy of [ChromBPNet](https://github.com/kundajelab/chrombpnet) 1.0.1 (commit `eaa0fe58`), which is under the MIT license.

## Weights

[The example](README.md#run) uses fold 0 of ENCODE's model [ENCFF142IOR](https://www.encodeproject.org/files/ENCFF142IOR/) (experiment ENCSR637XSC), with two sequences from ChromBPNet's repository. To compare predictions on [its tutorial's hg38](https://storage.googleapis.com/chrombpnet_data/input_files/hg38.genome.fa) with the measured signal, download [ENCFF180XQC](https://www.encodeproject.org/files/ENCFF180XQC/@@download/ENCFF180XQC.bigWig) (1.2 GB) and pass it with `-bw`.

This environment's TensorFlow can't load ENCODE's combined model file. That affects `off` on any GPU, every mode on T4 and Blackwell GPUs, and any run that lacks a GPU, PyTorch or Triton. It also affects `exact` on an A100, and `fast` on an L4, L40 or RTX 40. For the example's model only, `run.sh install --weights DIR` rebuilds that file from `bias_scaled.h5` and `nobias.h5` in `DIR/GM12878_ATAC/fold_0/`. It verifies only these three files.

ENCODE names no license for the model, but its [data use policy](https://www.encodeproject.org/help/citing-encode/) applies. Acknowledge the ENCODE Consortium and the producing lab, and cite the accessions.

## Stack

The kit uses Python 3.8, TensorFlow 2.8 and PyTorch 2.4.1. All versions are in `environment/`.

### Install without Docker

You need [uv](../INSTALL.md#without-docker), gcc (also at run time), Cairo, Pango, and the CUDA 11 and cuDNN 8 libraries (ideally 11.2 and 8.1). If your cluster lacks these, [use Apptainer](#install-with-apptainer).

From `chrombpnet/`, first install ChromBPNet. If you already have 1.0.1 (commit `eaa0fe58`) on Python 3.8, you can activate that environment instead.

```bash
uv venv --seed --managed-python --python 3.8 ~/venvs/chrombpnet
source ~/venvs/chrombpnet/bin/activate
sed -i '/emSign ECC Root CA - G3/,/END CERT/d' "$(python -m pip._vendor.certifi)"   # for CVE-2026-144304
grep -E '^(pip|setuptools)==' environment/requirements.lock | xargs python3 -m pip install
f=$(mktemp) && grep -v -E '^(#|$)' environment/requirements.lock > "$f" && python3 -m pip install --no-deps -r "$f"
python3 -m pip install six==1.14.0 requests==2.22.0 urllib3==1.25.8 idna==2.8 chardet==3.0.4 certifi==2026.10.18 wheel==0.34.2
tar -xzf stock/chrombpnet-eaa0fe58.tar.gz -C ~/venvs/chrombpnet
python3 -m pip install --no-deps ~/venvs/chrombpnet/chrombpnet-eaa0fe58
```

Then add PyTorch and Triton (5 GB), and the kit:

```bash
python3 -m pip install --no-deps --target ~/venvs/chrombpnet-torch -r environment/requirements-opt-torch.lock
export PYTHONPATH="$HOME/venvs/chrombpnet-torch${PYTHONPATH:+:$PYTHONPATH}"
mkdir -p -m 700 ~/kit-cache
export PYTHONHASHSEED=0 CFLAGS=-g0 MODEL_OPT_JIT_ROOT=~/kit-cache CUDA_CACHE_MAXSIZE=4294967296
bash run.sh install
mkdir -p out
```

Continue with [Run](README.md#run). In each new shell or job, go to `chrombpnet/` and repeat the `source` and `export` lines. Messages about the Python and `typing_extensions` versions are harmless.

### Install with Apptainer

On a machine with [Docker and Apptainer](../INSTALL.md#apptainer), [build the image](README.md#setup) and convert it:

```bash
apptainer build chrombpnet-kit.sif chrombpnet/environment/apptainer.def
```

Copy `chrombpnet-kit.sif` to your cluster, and run this in its folder:

```bash
mkdir -p inputs out
mkdir -p -m 700 ~/kit-cache
unset CC CXX CUDA_HOME CUDA_PATH
kit() { apptainer exec --nv --pwd /kit/chrombpnet --bind "$PWD/inputs":/kit/chrombpnet/inputs --bind "$PWD/out":/kit/chrombpnet/out chrombpnet-kit.sif "$@"; }
export MODEL_OPT_JIT_ROOT=~/kit-cache CUDA_CACHE_MAXSIZE=4294967296
```

Then continue with [Run](README.md#run), putting `kit` before each `bash` or `chrombpnet` command. Paths under `inputs/` and `out/` work as written. Repeat those lines in each new shell or job.

## Notes

- If you edit a function that the kit replaces, the original runs instead, with a warning. It loads the model with Keras, which [can run code](../SECURITY.md#weights). The kit also uses Keras in other cases, such as when it lacks a GPU, PyTorch or Triton.
- If you change a `-cm` model's counts function or edit its file by hand, use `--mode off`, since the other modes can give wrong results, sometimes without warning.
- With several models, the `-os` file has the last one's statistics, as in the original. The kit saves the others' too, with each model's suffix in the name.

## Origins

<details>
<summary>How parts of our code were built (mostly from the docs of our September release)</summary>

The Triton kernels are the kit's own (`opt/kit/torch/chrombpnet_k1/`). In `exact`'s convolutions, every output element is one sequential fp32 FMA chain in the reduction order TensorFlow 2.8 / cuDNN 8.1's default algorithm uses (sm_90, sm_89).

</details>
