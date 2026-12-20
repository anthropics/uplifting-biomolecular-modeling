# Enformer (PyTorch): versions and other ways to install

## Pin

`stock/` contains [`enformer-pytorch`](https://github.com/lucidrains/enformer-pytorch) 0.8.12 (commit `29cd2529`, MIT license), which is installed unmodified. The weights (CC BY 4.0) come from [`EleutherAI/enformer-official-rough`](https://huggingface.co/EleutherAI/enformer-official-rough) on Hugging Face. Their checksum is in `stock/PINS.json`.

## Stack

The kit uses Python 3.11, PyTorch 2.13 and CUDA 13.0. Keep those versions, since `exact` is compiled for them. The full list is in `environment/requirements.lock`.

### Install without Docker

You need NVIDIA driver 580 or newer, but not the CUDA toolkit. You can install on a login node with no GPU, and then run offline.

`exact` needs glibc 2.32 or newer (as in Ubuntu 22.04 or RHEL 9). On older systems, use Apptainer.

Unless you have [uv](../INSTALL.md#without-docker) 0.13.4 or newer, install it:

```bash
mkdir -p -m 700 ~/.cache
f=$(mktemp) && \
  curl -LsSf -o "$f" https://astral.sh/uv/0.13.4/install.sh && \
  echo "1f5390d273b0158bd5eaa3527ae049f3667baa881abb1e7c883dd637d84432f9  $f" | sha256sum -c - && \
  sh "$f" && rm -f "$f" && export PATH="$HOME/.local/bin:$PATH"
```

From the top of this repository, install the kit and download the weights to your Hugging Face cache (`HF_HUB_CACHE`):

```bash
uv venv --seed --managed-python --python 3.11.12 ~/venvs/enformer
source ~/venvs/enformer/bin/activate
pip install --no-deps -r <(grep -v '^pip==' enformer/environment/requirements.lock)
bash enformer/run.sh install
export HF_HUB_OFFLINE=1
HF_HUB_OFFLINE=0 HF_HUB_DISABLE_TELEMETRY=1 hf download EleutherAI/enformer-official-rough
```

Then continue with [Run](README.md#run). In each new shell, go to the top of this repository and repeat the `source` and `export` lines.

### Install with Apptainer

On a machine with [Docker and Apptainer](../INSTALL.md#apptainer), [build the image](README.md#setup), then run this from the top of the repository:

```bash
apptainer build enformer-kit.sif enformer/environment/apptainer.def
```

Copy that file to the top of this repository on your cluster, and download the weights there:

```bash
mkdir -p weights
unset CC CXX CUDA_HOME CUDA_PATH
kit() { apptainer exec --nv --bind "$PWD/weights":/weights --env HF_HUB_CACHE=/weights/hub --bind "$PWD":/work --pwd /work enformer-kit.sif "$@"; }
export HF_HUB_OFFLINE=1
kit env HF_HUB_OFFLINE=0 HF_HUB_DISABLE_TELEMETRY=1 hf download EleutherAI/enformer-official-rough
```

Then continue with [Run](README.md#run), putting `kit` before each `python`, as in `ENFORMER_OPT=exact kit python enformer_torch.py example.fa`. In each new shell or job script, go to the top of this repository and repeat the `unset`, `kit()` and `export` lines.

## Reproducing the original

To compare `exact` with `off`, use the same batch size and PyTorch's default settings. Check that the results are identical, especially if your GPU isn't an H100. If they differ and you need the original's numbers, use `off`.

## Origins

<details>
<summary>How parts of our code were built (mostly from the docs of our September release)</summary>

This note is about our attention kernel, and "stock" means the original.

- `xattn` — each layer's relative-position attention chain (positional logits, `relative_shift`, add, softmax) as one kernel sequence from `enformer_xattn_ext.so` (CUDA C++, sm_90 / sm_80): a band GEMM computing only the n x n band `relative_shift` keeps, accumulated over the 64-wide key dimension in cuBLAS's order, then a fused add + softmax in ATen's reduction order; the content GEMM, `attn @ v` and `to_out` remain stock's cuBLAS calls (instance forward on every `Attention`).

</details>
