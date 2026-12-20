# OpenDDE: versions and other ways to install

## Pin

`stock/` contains [OpenDDE](https://github.com/aurekaresearch/OpenDDE) 1.1.1's unmodified code, under the Apache 2.0 license. `run.sh install --weights` downloads `opendde.pt` and four data files from [Hugging Face](https://huggingface.co/aurekaresearch/OpenDDE), under the terms published there.

## Stack

The kit uses Python 3.11, PyTorch 2.7.1 and CUDA 12.6. All versions are in `environment/requirements.lock`.

### Install without Docker

You need [uv](../INSTALL.md#without-docker), g++ and the CUDA 12.6 toolkit. Some runs also need glibc 2.32 or newer. For full speed on an A100, `fast` and `big` need libstdc++ 13 or newer (on Ubuntu 22.04, install `libstdc++6` from `ppa:ubuntu-toolchain-r/test`).

You can install on a login node, but jobs also need g++ and CUDA. Run this from `opendde/`:

```bash
uv venv --seed --managed-python --python 3.11 ~/venvs/opendde
source ~/venvs/opendde/bin/activate
tmp=$(mktemp -d) && grep -v -E '^(#|opendde==)' environment/requirements.lock > "$tmp/stack.txt" && python -m pip install --no-deps -r "$tmp/stack.txt"
python -m pip install --no-deps stock/opendde-1.1.1-py3-none-any.whl
export PYTHONHASHSEED=0 OPENDDE_ROOT_DIR="$HOME/weights/opendde"
bash run.sh install --weights "$OPENDDE_ROOT_DIR"
```

The last line also installs the kit, so run it even if you have the weights. Then continue with [Run](README.md#run), using your own input paths. Repeat the `source` and `export` lines in each new shell or job.

### Install with Apptainer

On a machine with [Docker and Apptainer](../INSTALL.md#apptainer), [build the image](README.md#setup) and convert it:

```bash
apptainer build opendde-kit.sif opendde/environment/apptainer.def
```

Copy that file to your cluster, and run this next to it:

```bash
mkdir -p weights out
unset CC CXX CUDA_HOME CUDA_PATH
kit() { apptainer run --nv --bind "$PWD/weights":/weights/opendde --bind "$PWD/out":/kit/opendde/out opendde-kit.sif "$@"; }
export OPENDDE_ROOT_DIR=/weights/opendde
kit install --weights /weights/opendde
```

Then type `kit` in place of `bash run.sh`, and give your own inputs as absolute paths. To search for MSAs, put `apptainer exec opendde-kit.sif` just before `opendde msa`. Repeat the `unset`, `kit()` and `export` lines in each new shell or job.

## Offline GPU nodes

If you need MSAs and your sequences aren't confidential, run [`opendde msa`](README.md#your-own-inputs) on the login node. It sends them to the public ColabFold server.

## Templates

Add `--use_template true`, and give every protein a `templatesPath` with [its template hits](stock/src/docs/msa_template_pipeline.md). Put all of those files and their structures, such as `1abc.cif`, in one folder. Outside a container, also install Kalign.

## Variables

| Variable | Meaning |
|---|---|
| `OPENDDE_ROOT_DIR` | The weights folder (required) |
| `OPENDDE_OPT` | The mode |
| `OPENDDE_REMOTE_MSA` | `1` lets OpenDDE's commands and Python functions send sequences to the public ColabFold server, and download templates from PDBe. It also lets `run.sh pred` send your protein sequences for a search, so set it for one command at a time. |
| `MMSEQS_SERVICE_HOST_URL` | Your own MSA server. OpenDDE's commands search it even without `OPENDDE_REMOTE_MSA`. `run.sh pred` needs both, and uses the public server if this one isn't set, as in a new container. |
| `MODEL_OPT_JIT_ROOT` | The compile cache |

## Origins

<details>
<summary>How parts of our code were built (mostly from the docs of our September release)</summary>

These notes are about `opt/forward/fast_inference/levers/`.

- Numerics per lever: exact = bitwise-identical to the stock statement it replaces; tier 2 = different by construction (lower precision or another reduction order).
- `fpf_trimul_exact` + `trimul_exact` — both triangle-multiplication forwards. Kernel: FlashPairformer triangle multiplication via the shared core (`opt_core.kernels.trimul`) — CUDA-native (sm_90a / sm_80); exact variant where the provider's table lists one for the running card, stack, width and dtype, the stock op by name everywhere else. Exact.
- `triattn_exact` + `triattn_conf` — the triangle-attention site of every pair stack (trunk, MSA module, template stack, structure refiner, confidence head), bound to the shared core's provider (`opt_core.kernels.triattn`) with the word `exact`: the stock op serves, named on the LEVER line, unless the provider's cell records a row as bitwise to it on the running card and stack. Exact.
- `transition_exact` — the bf16 pair transitions of shape 384 → 1536 → 384. Kernel: the kit's `sep16` (`fpf_transition_odde`), which is the stock cuBLAS calls and one Triton kernel. Exact.
- `dit_attn_exact` — the sampler's fp32 attention through `opt_core.kernels.apb`'s `exact` tier where the provider lists a bit-exact kernel for the card and stack, the stock statement by name otherwise (`reason=aside:provider_exact_names_stock:…`). Exact.
- `cueq_tuned_cache` exports cuEquivariance's tuning-cache location (`levers/KIT/cueq_cache_shipped/`); no tile table is shipped — the library's own packaged per-card tiles apply, the same the stock route reads; users may add their own tuned entries there.

</details>
