# OpenBind-0: versions and other ways to install

## Pin

`stock/` contains an unmodified copy of [OpenFold3](https://github.com/aqlaboratory/openfold-3) 0.5.0 (commit `c4771653`). The weights (`of3-ob-2025-06-30-174k.pt`) and ligand dictionary come from OpenFold's S3 bucket. The code is under the Apache 2.0 license. For the weights' terms, see [OpenBind's announcement](https://openbind.uk/news/blog-openbind-0-advancing-open-molecular-structure-prediction/).

## Stack

The kit uses Python 3.11, PyTorch 2.10 and CUDA 12.8.

### Install without Docker

You need [uv](../INSTALL.md#without-docker), g++, the CUDA 12.8 toolkit, and system libraries (on Ubuntu, `libxrender1 libxext6 libsm6 libgl1`).

Run this from `openfold3_ob0/`, using your own path for CUDA:

```bash
uv venv --seed --managed-python --python 3.11 ~/venvs/openfold3_ob0
source ~/venvs/openfold3_ob0/bin/activate
export CUDA_HOME=/usr/local/cuda-12.8 PYTHONHASHSEED=0 CFLAGS=-g0
export OPENFOLD3_OB0_CKPT="$HOME/weights/openfold3_ob0/of3-ob-2025-06-30-174k.pt"
tmp=$(mktemp -d) && grep -v -E '^(#|openfold3==|deepspeed==)' environment/requirements.lock > "$tmp/stack.txt" && python -m pip install --no-deps -r "$tmp/stack.txt"
python -I stock/install_upstream.py --wheel-only
CC=gcc CXX=g++ DS_ACCELERATOR=cuda DS_BUILD_EVOFORMER_ATTN=1 TORCH_CUDA_ARCH_LIST="8.0;9.0" \
  python -m pip install --no-cache-dir --no-deps --no-build-isolation --no-binary deepspeed deepspeed==0.19.2
bash run.sh install --weights "$HOME/weights/openfold3_ob0"
```

If the last command can't download the [ligand dictionary](https://openfold3-data.s3.amazonaws.com/components.bcif), give it a copy with `--ccd FILE`.

Continue with [Run](README.md#run), using your own paths. Repeat the `source` and `export` lines in each new shell.

### Install with Apptainer

On a machine with [Docker and Apptainer](../INSTALL.md#apptainer), [build the image](README.md#setup) and convert it:

```bash
apptainer build openfold3_ob0.sif openfold3_ob0/environment/apptainer.def
```

Copy that file to your cluster, and run this next to it:

```bash
mkdir -p weights inputs out
mkdir -p -m 700 cache cache/jit
unset CC CXX CUDA_HOME CUDA_PATH
kit() {
  apptainer run --nv --bind "$PWD/weights":/weights --bind "$PWD/cache":/cache \
    --bind "$PWD/inputs":/inputs --bind "$PWD/out":/kit/openfold3_ob0/out openfold3_ob0.sif "$@"
}
export OPENFOLD3_OB0_CKPT=/weights/of3-ob-2025-06-30-174k.pt MODEL_OPT_JIT_ROOT=/cache/jit
kit install --weights /weights
```

Then type `kit` in place of `bash run.sh`, with the same paths. Repeat the `unset`, `kit()` and `export` lines in each new shell or job.

### GPU nodes without internet

You can [fetch MSAs beforehand](stock/src/docs/source/inference.md#running-the-msa-server-separately), which sends your sequences and template names to public servers. Then remove the template keys from the new query file, and fold with `--use-msa-server false --use-templates false`. With Apptainer, put `apptainer exec openfold3_ob0.sif` before `run_openfold`, and use absolute paths.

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

`off` and `exact` turn on OpenFold3's cuEquivariance, `bf16-mixed` and fixed chunk size settings.

`fast` and `big` also:

- Use the coordinates in `template_cif_paths`
- Fix other template issues, except for templates already in your `cache_directory`
- Detect clashes more precisely when ranking structures
- Keep chains' MSAs apart when their folders share a name
- Prevent unrelated MSA or template settings from turning on random subsampling
