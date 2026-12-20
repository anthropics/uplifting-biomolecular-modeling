# Evo 2: versions and other ways to install

## Pin

`stock/` contains unmodified copies of [`evo2`](https://pypi.org/project/evo2/0.6.0/) 0.6.0 and [`vtx`](https://pypi.org/project/vtx/1.1.0/) 1.1.0. `run.sh install --weights` downloads a model from [the Arc Institute](https://huggingface.co/arcinstitute). The code and weights are under the Apache 2.0 license, apart from [some bundled code](THIRD_PARTY_NOTICES.md).

| `--model_name` | Disk | Needs |
|---|---|---|
| `evo2_7b` | 14 GB | One GPU |
| `evo2_40b` | 82 GB (165 while installing) | Exactly two H100s (`--gpus '"device=0,1"'`) |
| `evo2_1b_base` | 2.7 GB | One H100 |

Other models download on first use, but the kit is built for `evo2_7b` and `evo2_40b`. Don't pass `use_kernels=True` with several GPUs, where it can give NaN or wrong scores.

## Stack

The kit uses Python 3.11, PyTorch 2.7.1 and CUDA 12.8, and doesn't run on a B300.

If you have several GPUs and no job scheduler, pick one with `export CUDA_VISIBLE_DEVICES=0` (`0,1` for the 40B model).

### Install without Docker

If you already have `evo2` 0.6.0 and `vtx` 1.1.0 from PyPI, run `bash run.sh install` from `evo2/`. The full speedup needs PyTorch 2.7.1 and `transformer_engine` 2.3.

For a new environment, first install [uv](../INSTALL.md#without-docker), unless you have 0.13.4 or newer:

```bash
mkdir -p -m 700 ~/.cache
f=$(mktemp) && \
  curl -LsSf -o "$f" https://astral.sh/uv/0.13.4/install.sh && \
  echo "1f5390d273b0158bd5eaa3527ae049f3667baa881abb1e7c883dd637d84432f9  $f" | sha256sum -c - && \
  sh "$f" && rm -f "$f" && export PATH="$HOME/.local/bin:$PATH"
```

Next, run this from `evo2/`. You need Ubuntu 22.04, RHEL 9 or newer, and gcc (in jobs too). An H100 or H200 also needs g++ and the CUDA 12.8 toolkit. If that isn't in `/usr/local/cuda`, add `export CUDA_HOME=/path/to/cuda-12.8` to the `export` lines. For other GPUs, change `img_full` to `img_a100` in the first line.

```bash
lock=environment/requirements-img_full.lock
uv venv --seed --managed-python --python 3.11 ~/venvs/evo2
mkdir -p -m 700 ~/kit-cache

source ~/venvs/evo2/bin/activate
export EVO2_LIBS="$(python -I -c 'import sysconfig; print(sysconfig.get_paths()["purelib"])')/nvidia"
export LD_LIBRARY_PATH="$EVO2_LIBS/cudnn/lib:$EVO2_LIBS/cublas/lib:/usr/local/cuda/lib64${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
export EVO2_OPT_WEIGHTS=~/weights/evo2 MODEL_OPT_JIT_ROOT=~/kit-cache

tmp=$(mktemp -d) && grep -v -E '^(#|evo2==|vtx==|transformer-engine-torch==)' "$lock" > "$tmp/stack.txt" &&
  python -m pip install --no-deps -r "$tmp/stack.txt"
grep -E '^transformer-engine-torch==' "$lock" > "$tmp/te.txt" &&
  CUDNN_PATH="$EVO2_LIBS/cudnn" CC=gcc CXX=g++ NVTE_CUDA_ARCHS=90 MAX_JOBS=$(nproc) \
  python -m pip install --no-deps --no-build-isolation -r "$tmp/te.txt"
python -m pip install --no-deps stock/vtx-1.1.0-py3-none-any.whl stock/evo2-0.6.0-py3-none-any.whl
bash run.sh install --weights "$EVO2_OPT_WEIGHTS" --model_name evo2_7b
```

Then follow [Run](README.md#run), using your own paths. In each new shell or job, go to `evo2/` and repeat the `source` and `export` lines.

### Install with Apptainer

On a machine with [Docker and Apptainer](../INSTALL.md#apptainer), [build the image](README.md#setup) and convert it:

```bash
apptainer build evo2-kit.sif evo2/environment/apptainer.def
```

Copy that file to `evo2/` on your cluster, and download the weights there:

```bash
mkdir -p weights inputs out
mkdir -p -m 700 ~/kit-cache
export EVO2_OPT_WEIGHTS=/weights/evo2 MODEL_OPT_JIT_ROOT=~/kit-cache
unset CC CXX CUDA_HOME CUDA_PATH
kit() { apptainer run --nv --bind "$PWD/weights":/weights/evo2 --bind "$PWD/inputs":/inputs evo2-kit.sif "$@"; }
kitpy() { apptainer exec --nv --bind "$PWD/weights":/weights/evo2 --bind "$PWD/inputs":/inputs evo2-kit.sif python "$@"; }
kitpy -P -m evo2_opt.weights /weights/evo2 --model_name evo2_7b
```

Then follow [Run](README.md#run), typing `kit` for `bash run.sh` and `kitpy` for `python`. Repeat all but the last line in each new shell or job.

## Differences from the original

After a prompt of under six bases, only `fast` samples from the model's probabilities, unless it falls back to the original code. For `run.sh score`, see [Modes](README.md#modes).

## Origins

<details>
<summary>How parts of our code were built (mostly from the docs of our September release)</summary>

The `fast` mode uses speculative sampling (Leviathan et al. 2023; Chen et al. 2023).

In this note on `opt/evo2_opt/`, "TE" is NVIDIA's Transformer Engine:

- `E63_pre_norm_fp8_emit` (TE routes), `E64_channels_first_projection` (vortex-kernels) — the pre_norm launch writes Transformer Engine's e4m3 GEMM input with TE's own cast arithmetic and the module's input scale, replacing its cast-and-pad copy; the projection is TE's `general_gemm` on the same operands (E64 swaps operand roles — the same TN GEMM and K order — so channels come out contiguous along L).

</details>
