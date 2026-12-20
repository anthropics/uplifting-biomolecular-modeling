# GPN-Star: versions and other ways to install

## Pin

`stock/` contains an unmodified copy of [`gpn`](https://github.com/songlab-cal/gpn) 0.9.0 (commit `6f28c81b`). `run.sh install --weights DIR --model NAME` downloads a model from Hugging Face, checks it against `stock/PINS.json`, and prints the snapshot folder to use as `--model-path`. The code and these weights are under the MIT license.

| `--model` | Genome | `--window-size` |
|---|---|---|
| `songlab/gpn-star-hg38-v100-200m` (default) | Human, with vertebrates | 128 |
| `songlab/gpn-star-hg38-m447-200m` | Human, with mammals | 256 |
| `songlab/gpn-star-hg38-p243-200m` | Human, with primates | 256 |
| `songlab/gpn-star-ce11-n135-25m` | *C. elegans* | 128 |
| `songlab/gpn-star-tair10-b18-25m` | *Arabidopsis* | 128 |

[GPN's docs](https://github.com/songlab-cal/gpn) name each model's MSA. Point `--msa-path` at that MSA's own folder, or scores can be wrong without an error. The human MSAs are under the MIT license, and the other two state no license.

## Stack

The kit uses Python 3.13, PyTorch 2.13 and CUDA 13.0. All versions are in `environment/requirements.lock`. Keep `transformers` at 5.15.0, since some other versions silently load random weights.

### Install without Docker

You need gcc wherever you run the kit, but no CUDA toolkit. On Ubuntu, install `gcc` and `libc6-dev`. Unless you have [uv](../INSTALL.md#without-docker) 0.13.4 or newer, install it:

```bash
mkdir -p -m 700 ~/.cache
f=$(mktemp) && \
  curl -LsSf -o "$f" https://astral.sh/uv/0.13.4/install.sh && \
  echo "1f5390d273b0158bd5eaa3527ae049f3667baa881abb1e7c883dd637d84432f9  $f" | sha256sum -c - && \
  sh "$f" && rm -f "$f" && export PATH="$HOME/.local/bin:$PATH"
```

Run this from the top of this repository:

```bash
uv venv --seed --managed-python --python 3.13 ~/venvs/gpnstar
source ~/venvs/gpnstar/bin/activate
python -m pip install --no-deps -r <(grep -v '^pip==' gpnstar/environment/requirements.lock)
cd gpnstar
export HF_HOME=~/weights/gpnstar HF_TOKEN_PATH=~/.cache/huggingface/token
export HF_HUB_OFFLINE=1 HF_HUB_DISABLE_TELEMETRY=1
bash run.sh install --weights "$HF_HOME"
```

Then continue with [Run](README.md#run), using your own folders in place of `/inputs` and `/data/msa` (130 GB, six million files). Repeat the `source`, `cd` and `export` lines in each new shell or job.

### Install with Apptainer

On a machine with [Docker and Apptainer](../INSTALL.md#apptainer), [build the image](README.md#setup) and convert it:

```bash
apptainer build gpnstar-kit.sif gpnstar/environment/apptainer.def
```

Copy that file to your cluster, and open a shell in it:

```bash
mkdir -p weights msa inputs out
unset CC CXX CUDA_HOME CUDA_PATH
apptainer exec --nv --pwd /kit/gpnstar --scratch /kit/gpnstar/trainer_output \
  --bind "$PWD/weights":/weights/gpnstar --env HF_HOME=/weights/gpnstar --env HF_HUB_OFFLINE=1 \
  --bind "$PWD/msa":/data/msa \
  --bind "$PWD/inputs":/inputs --bind "$PWD/out":/kit/gpnstar/out \
  gpnstar-kit.sif bash --norc
```

Then [download the weights](README.md#setup) and continue as with Docker. For a batch job, save your commands as `job.sh` in `inputs/`, and add `/inputs/job.sh` after `--norc`.

## Numerics

The kit follows your precision settings. Identical results are only verified with `--tf32`, so if you leave it out, compare a few with `off`.

## Differences from the original

`exact` also writes results for a few inputs where the original stops with an error, such as a single variant.

## Origins

<details>
<summary>How parts of our code were built (mostly from the docs of our September release)</summary>

These notes are about two optimizations ("levers") in `opt/gpnstar_opt/accel/`, and "stock" means the original.

- `colattn.py` and `fused_col.py`: Every lever changes where data lives and how many rows reach stock's own GEMMs, never the arithmetic; two of them carry small kernels of their own for that data movement and re-summation: `colattn` three Triton kernels (two gathers and one fma accumulation) and `fusedattn` five CUDA kernels compiled at first use through torch's NVRTC bindings (no CUDA toolkit), each lever reproducing cuBLAS's own fp32 summation order and each guarded per batch shape by whole-tensor equality against the stock ops on the run's data; weights, dtype and every other operation are untouched.
- `colattn.py`: attn·V goes one step further where the card allows: cuBLAS's batched gemv sums each output element as one fp32 fma chain over the clades in increasing order (for every problem of a full 65 535-problem chunk; the trailing problems get their own launch and heuristic), so a Triton kernel reproduces that chain reading the distinct value rows from the (L2-resident) table — V is never materialised — and the trailing problems go to `torch.matmul` on rows gathered for them alone. That summation order is an observed property of the library, not a documented one, so it is decided per batch shape: the shape's first forward computes layer 0's context both ways and compares with `torch.equal`; a shape that does not compare equal keeps the by-construction operand + cuBLAS.
- `fusedattn` (accel/fused_col.py) — on top of `colattn`: the column cross-attention reads the reduced key/value rows THROUGH the gather index instead of gathering them to full size: per layer, one kernel computes the (B, L, heads, clades) scores and one the context, each output as the fp32 FMA chain the cuBLAS batched-GEMV kernel of stock's SDPA math backend runs at these shapes (increasing index from +0.0; the remainder of cuBLAS's 65,535-matrix chunking under that smaller call's own summation tree, decoded per shape from a fixed candidate list), with SDPA's q·√scale / k·√scale roundings and mask add folded in; `_safe_softmax` stays the stock ATen op. Guard: the first forward of a batch shape on this route rebuilds, at one layer or more, the materialised stock ops on the real data and keeps the route only if fused scores, fused context and the whole attention output are `torch.equal` to them (the remainder tree is chosen by that equality); a shape that does not reproduce them runs the `colattn` route, warned once (`WARNING: the fused column attention could not be confirmed to match …`); a card or driver where the kernels do not compile disables the lever, loudly, and the route stays exact.
- `fusedattn` — where the batch shape's first forward proves it equal, the attention read straight from the distinct rows in cuBLAS's own summation order, without materialising K/V at all.
- `fusedattn` reproduces the summation order cuBLAS runs on the H100 class; on the A100 class its per-shape guard steps aside (warned once per shape) and the attention runs on the `colattn` operands, exact either way.

</details>
