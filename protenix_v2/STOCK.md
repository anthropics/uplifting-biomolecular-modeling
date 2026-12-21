# Protenix v2: versions and other ways to install

## Pin

`stock/` contains an unmodified copy of [`protenix`](https://github.com/bytedance/Protenix) 2.0.0 (commit `2475421`). `run.sh install --weights` downloads reference data from ByteDance, and verifies that data and your weights (`protenix-v2.pt`) against the checksums in `stock/PINS.json`. It doesn't download the weights, which ByteDance doesn't currently offer. For their terms, see [the README](README.md#setup).

## Stack

The kit uses Python 3.11 and PyTorch 2.13 (see `environment/requirements.lock`). Templates need Kalign, and searches for templates or RNA MSAs need HMMER. The image includes only Kalign.

### Install without Docker

Full speed needs glibc 2.34 or newer (Ubuntu 22.04, RHEL 9). You need [uv](../INSTALL.md#without-docker), g++, the CUDA 13.0 toolkit and driver 580 or newer. [Save the weights](README.md#setup), and run this from `protenix_v2/`:

```bash
uv venv --seed --managed-python --python 3.11.5 ~/venvs/protenix_v2
source ~/venvs/protenix_v2/bin/activate
tmp=$(mktemp -d) && grep -v -E '^(#|pip==|protenix==)' environment/requirements.lock > "$tmp/stack.txt"
pip install --no-deps -r "$tmp/stack.txt"
pip install --no-deps stock/protenix-2.0.0-py3-none-any.whl
python -c "import protenix.model.layer_norm.layer_norm"
mkdir -p -m 700 ~/kit-cache
export PROTENIX_ROOT_DIR=~/weights/protenix MODEL_OPT_JIT_ROOT=~/kit-cache
bash run.sh install --weights "$PROTENIX_ROOT_DIR"
```

Continue with [Run](README.md#run), replacing `/inputs` with a writable folder of your own. Repeat the `source` and `export` lines in each new shell.

To rebuild Protenix's fused LayerNorm, delete `fast_layer_norm_cuda_v2.so` from the installed `protenix` package, and repeat the `python -c` line.

### Install with Apptainer

On a machine with [Docker and Apptainer](../INSTALL.md#apptainer), [build the image](README.md#setup) and convert it:

```bash
apptainer build protenix_v2.sif protenix_v2/environment/apptainer.def
```

Copy that file to your cluster, and run this next to it in each new shell or job:

```bash
mkdir -p ~/weights/protenix/checkpoint inputs out
mkdir -p -m 700 cache cache/jit
export PROTENIX_ROOT_DIR=/weights/protenix MODEL_OPT_JIT_ROOT=/cache/jit
unset CC CXX CUDA_HOME CUDA_PATH
kit() {
  apptainer run --nv --bind "$HOME/weights/protenix":/weights/protenix --bind "$PWD/cache":/cache \
    --bind "$PWD/inputs":/inputs --bind "$PWD/out":/kit/protenix_v2/out protenix_v2.sif "$@"
}
```

Then [save the weights](README.md#setup), and type `kit` in place of `bash run.sh`. Download the reference data, and continue with [Run](README.md#run):

```bash
kit install --weights /weights/protenix
```

## Offline GPU nodes

To get MSAs, run this in the virtual environment on a login node, with a new `-o` folder each time. It sends your sequences to Protenix's public server.

```bash
LAYERNORM_TYPE=torch PROTENIX_REMOTE_MSA=1 protenix msa -i job.json -o "$PWD/out/search"
```

A failed search still writes `.a3m` files, so check them for hits. Then fold `job-update-msa.json`, which is written next to `job.json`.

## Variables

| Variable | Value |
|---|---|
| `PROTENIX_ROOT_DIR` (required) | The folder with `checkpoint/protenix-v2.pt` and `common/` |

## Notes

- `fast` and `big` count clashes more precisely.
- For inputs of 16 residues or fewer, `exact` and `off` need `--triatt_kernel torch`. Only `big` accepts over 2,560 tokens (residues plus ligand atoms).
- As in the original, `--msa_server_mode colabfold` folds complexes without paired MSAs.
- With `--dtype fp32` or `--dtype fp16`, some optimizations are skipped.

## Safeguards

- In every mode, `run.sh pred` renames an input that shares its name and seed with a different one in the same run. Give each run a new `--out_dir`, or it can overwrite earlier results.
- In the kit's environment, Protenix stops before contacting a public MSA server that you haven't allowed.

## Origins

<details>
<summary>How parts of our code were built (mostly from the docs of our September release)</summary>

These notes are about `opt/forward/flashpairformer/`.

| arm | what runs | class |
|---|---|---|
| **ARM E (default)** | tuned cuEquivariance TriMul tiles + template distinct-evaluation + DEADSKIP + the fused block path (row-chunked above the memory policy's token threshold) + the pair-stack TriMul and the transitions through the shared core by the word `exact` + CUDA-graph replay of the 48-block stack for small inputs | EXACT: equal to stock bitwise under the deterministic recipe |

| stack (cc \| triton) | E\* (EXACT) |
|---|---|
| 9.0 \| 3.3 (H100: torch 2.7.1 / triton 3.3.1) | `ARM=E; PTX_E_PAD8=1 PTX_GLUE_V2=1 PTX_E_PAD8_MIN_TOKENS=512 PTX_DIT_ATTN_EXACT=1 PTX_TRIATT_EXACT=1 PTX_ATOM_ATTN_EXACT=1 PTX_TRIATT_PROCUDA=1` (dit_attn_exact: the exact composition's DiT attention kernel, sm_90 prebuilt — this cc only; triatt_exact: the pair stacks' triangle attention through opt_core.kernels.triattn by the tier word exact — the provider's bit-identical row where its cell table vouches for this stack, the library op by name elsewhere) |
| 8.0 \| 3.7 (A100: torch 2.13 / triton 3.7.1) | `ARM=E; PTX_GLUE_V2=1 PTX_MK_PF=F1 PTX_TRIATT_EXACT=1` (triatt_exact: the pair stacks' triangle attention through opt_core.kernels.triattn by the tier word exact — the provider's bit-identical row where its cell table vouches for this card's stack, else the library op by name; the transitions through opt_core.kernels.transition and the TriMul through opt_core.kernels.trimul by the tier word, the BLK2 block path on its 8.0 cells; the block core's fused tri-attention statement engages from CELLS.json blk2_triatt_min_tokens (400 tokens) up — MK-PF F1 prologue, the attention kernel that triatt_exact selects, GLUE_V2 epilogue_v3, on the shared core's 8.0 cells — and steps aside by name to the stock statement below the floor (tally blk_triatt_below_tokens); PAD8 is not set on this card) |
| 10.0 \| 3.7 (B200) | `ARM=E; PTX_GLUE_V2=1 PTX_MK_PF=F1,F3` (PAD8 is OFF on cc>=10 by design) |

- PTX_E_PAD8=1 (`fpf_cueq_pad8exact`): the stock cuEquivariance triangle attention (or, with PTX_TRIATT_EXACT=1, the kernel that triatt_exact selects) on a copy padded to a multiple of 8, cc 8.x/9.x only, when N%8 != 0 and N >= PTX_E_PAD8_MIN_TOKENS; the provider refuses kv_len < 104.
- cu13 cuEquivariance builds on cc 10.x: PAD8 is off there by design (the table above).

</details>
