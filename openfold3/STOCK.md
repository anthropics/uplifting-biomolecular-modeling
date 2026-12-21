# OpenFold3: versions and other ways to install

## Pin

`stock/` contains an unmodified copy of [OpenFold3](https://github.com/aqlaboratory/openfold-3) 0.4.1 (commit `d12f5955`). The weights (`of3-p2-155k.pt`) come from OpenFold's S3 bucket. Both are under the Apache 2.0 license.

Ligands given as `ccd_codes` come from Biotite's bundled dictionary, not the one that the original's `setup_openfold` downloads.

## Stack

The kit uses Python 3.11, PyTorch 2.10 and CUDA 12.8. For a B200 or B300, replace `8.0;9.0` with `8.0;9.0;10.0` when you install.

### Install without Docker

You need [uv](../INSTALL.md#without-docker), g++, the CUDA 12.8 toolkit, and system libraries (on Ubuntu, `libxrender1 libxext6 libsm6 libgl1`).

With no other environment active, run this from `openfold3/`, using your own path for CUDA:

```bash
uv python install 3.11
"$(uv python find --managed-python 3.11)" -m venv ~/venvs/openfold3
source ~/venvs/openfold3/bin/activate
uv pip install -U pip
export CUDA_HOME=/usr/local/cuda-12.8 PYTHONHASHSEED=0
export OPENFOLD3_CKPT="$HOME/weights/openfold3/of3-p2-155k.pt"
tmp=$(mktemp -d) && grep -v -E '^(#|openfold3==|deepspeed==)' environment/requirements.lock > "$tmp/stack.txt" && python -m pip install --no-deps -r "$tmp/stack.txt"
python -m pip install --no-deps stock/openfold3-0.4.1-py3-none-any.whl
CC=gcc CXX=g++ DS_ACCELERATOR=cuda DS_BUILD_EVOFORMER_ATTN=1 TORCH_CUDA_ARCH_LIST="8.0;9.0" \
  python -m pip install --no-cache-dir --no-deps --no-build-isolation --no-binary deepspeed deepspeed==0.19.2
bash run.sh install --weights "$HOME/weights/openfold3"
```

Continue with [Run](README.md#run), using your own paths. Repeat the `source` and `export` lines in each new shell.

### Install with Apptainer

On a machine with [Docker and Apptainer](../INSTALL.md#apptainer), [build the image](README.md#setup) and convert it:

```bash
apptainer build openfold3-kit.sif openfold3/environment/apptainer.def
```

Copy that file to your cluster, and run this next to it:

```bash
mkdir -p weights inputs out
mkdir -p -m 700 cache cache/jit
unset CC CXX CUDA_HOME CUDA_PATH
kit() {
  apptainer run --nv --bind "$PWD/weights":/weights/openfold3 --bind "$PWD/cache":/cache \
    --bind "$PWD/inputs":/inputs --bind "$PWD/out":/kit/openfold3/out openfold3-kit.sif "$@"
}
export OPENFOLD3_CKPT=/weights/openfold3/of3-p2-155k.pt MODEL_OPT_JIT_ROOT=/cache/jit
kit install --weights /weights/openfold3
```

Then type `kit` in place of `bash run.sh`, with the same paths. Repeat the `unset`, `kit()` and `export` lines in each new shell or job.

### GPU nodes without internet

You can [fetch MSAs beforehand](../openfold3_ob0/stock/src/docs/source/inference.md#running-the-msa-server-separately), which sends your sequences and template names to public servers. Use a new folder each time. Then remove the template keys from the new query file, and fold with `--use-msa-server false --use-templates false`. With Apptainer, put `apptainer exec openfold3-kit.sif` before `run_openfold`, and use absolute paths.

## Settings

Save settings as `runner.yml` in `inputs/`, and add `--runner-yaml /inputs/runner.yml`. To run `exact` or `off` in 32-bit, which is slower:

```yaml
pl_trainer_args: {precision: 32-true}
```

For 10 recycles instead of 3:

```yaml
model_update: {presets: [predict], custom: {architecture: {shared: {num_recycles: 10}}}}
```

To download templates from the RCSB without a public search, set `MODEL_OPT_SERVERS=rcsb.org`.

## Differences from the original

`off` and `exact` turn on OpenFold3's cuEquivariance and `bf16-mixed` settings.

`fast` and `big` also:

- Use templates, paired MSA files (unless `OPENFOLD3_OPT_MSA_PAIRS=0`) and the chirality of `ccd_codes` ligands (unless `OPENFOLD3_OPT_CCD_STEREO=0`)
- Rank clashing structures last
- Keep chains' MSAs apart when their folders share a name
- Prevent unrelated MSA or template settings from turning on random subsampling

## Origins

<details>
<summary>How parts of our code were built (mostly from the docs of our September release)</summary>

These notes are about `opt/openfold3_opt/`.

- Exact class = the stock statement's operands, operations and order (bitwise).
- `triatt_exact`, `trimul_exact`, `trimul_form` — the pair stacks' cuEquivariance triangle-attention and triangle-multiplication calls bound to `opt_core.kernels.triattn` / `opt_core.kernels.trimul` on word `exact`: triangle attention is answered by the core's exact-class row — a fused kernel whose outputs are bit-identical to the engine's library call — for the pair stacks' calls on the cards (H100, H200, A100 80GB) and cuEquivariance versions the core's table lists, after a first-call `torch.equal` check, and with the engine's own library call everywhere else: other cards and versions, the template stack's calls, shapes outside the row's cells (issued one head at a time where the core's cell table says so — identical bits, less transient memory); triangle multiplication is served by the core's exact-class row, where the table names one for the call class (with the pinned libraries, it names none), after a first-call `torch.equal` proof against the engine's statement on the call's own operands — a class whose bits differ is refused for the process by name and the engine's statement serves it. Bitwise the line without them; the LEVER lines name the rows served, the proofs and any refusal. `trimul_form` (the template pair stack's c_z 64 module statement, form `of3_module`) ships on no mode: `OPENFOLD3_OPT_TRIMUL_EXACT_FORM=1` arms it under the same proof.
- `transition_exact` — the trunk's SwiGLU transitions bound to `opt_core.kernels.transition` on word `exact` under this engine's statement form (`LigerSiLUMulFunction(linear_a(x), linear_b(x))` → `linear_out`), fed the module's own LayerNorm output; launched where the table names a kernel row bitwise for the call class on the running stack, the module's statement counted elsewhere (the c 384 single transition and the MSA transition always).
- `--det 1` — the deterministic recipe (torch deterministic algorithms, `CUBLAS_WORKSPACE_CONFIG=:4096:8`, DS4Sci attention off) on every mode; the arithmetic of `off` and `exact` changes identically, which is why they agree bit for bit only when both carry it.

</details>
