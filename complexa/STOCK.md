# Proteina-Complexa: versions and other ways to install

## Pin

`stock/` contains [Proteina-Complexa](https://github.com/NVIDIA-BioNeMo/Proteina-Complexa) 1.1.0 (commit `916eaaed`, Apache 2.0 license). `run.sh install --weights` downloads `complexa.ckpt` and `complexa_ae.ckpt` from NVIDIA's NGC (`api.ngc.nvidia.com`), under the NVIDIA Open Model License. Scoring also needs [AlphaFold2's weights](README.md#designing-with-scores).

## Stack

The kit uses Python 3.12, PyTorch 2.7 and CUDA 12.6. All versions are in `environment/requirements.lock`.

### Install without Docker

You need Ubuntu 22.04, RHEL 9 or newer, with the system packages `build-essential`, `gfortran`, `git`, `curl`, `wget`, `libxrender1` and `libxext6`. If you can't get those, use Apptainer. No CUDA toolkit is needed.

Install uv, unless you have version 0.13.4 or newer:

```bash
mkdir -p -m 700 ~/.cache
f=$(mktemp) && \
  curl -LsSf -o "$f" https://astral.sh/uv/0.13.4/install.sh && \
  echo "1f5390d273b0158bd5eaa3527ae049f3667baa881abb1e7c883dd637d84432f9  $f" | sha256sum -c - && \
  sh "$f" && rm -f "$f" && export PATH="$HOME/.local/bin:$PATH"
```

Run this from `complexa/`:

```bash
uv venv --seed --managed-python --python 3.12.10 ~/venvs/complexa-kit
source ~/venvs/complexa-kit/bin/activate
export LOCAL_CODE_PATH=~/src/proteina-complexa-916eaaed CKPT_PATH=~/weights/complexa AF2_DIR=~/weights/complexa/af2
t=$(mktemp) && grep -v -E '^(-e |pip==)' environment/requirements.lock > "$t" && python -m pip install --no-deps -r "$t"
mkdir -p ~/src && tar -xzf stock/proteina-complexa-916eaaed.tar.gz -C ~/src --skip-old-files
python -m pip install --no-deps -e "$LOCAL_CODE_PATH" -e "$LOCAL_CODE_PATH/community_models/colabdesign"
bash run.sh install --weights "$CKPT_PATH"
```

Then continue with [Run](README.md#run), replacing `/inputs` with your own folder. Repeat the `source` and `export` lines in each new shell.

### Add to an existing install

Your install must be at commit `916eaaed`, with no edits under `src/`. Activate it, and run this from `complexa/`:

```bash
bash run.sh install
```

Then run `uv pip install --no-deps atomworks==2.2.1 hydride==1.2.3 dm-haiku==0.0.16` to get the required package versions.

To use `run.sh design` too, export the three [variables](#variables), as absolute paths.

If you use the ligand or enzyme pipeline, add `++generation.filter.delete_non_top_n_samples=false`, or it deletes all but the best 1,000 designs. These pipelines skip some optimizations.

### Install with Apptainer

On a machine with [Docker and Apptainer](../INSTALL.md#apptainer), [build the image](README.md#setup) and convert it:

```bash
apptainer build complexa-kit.sif complexa/environment/apptainer.def
```

Copy `complexa-kit.sif` to your cluster, and run this in its folder. The last line downloads the weights.

```bash
mkdir -p weights out
unset CC CXX CUDA_HOME CUDA_PATH
kit() { apptainer run --nv --bind "$PWD/weights":/weights/complexa --bind "$PWD/out":/kit/complexa/out complexa-kit.sif "$@"; }
export LOCAL_CODE_PATH=/opt/pc CKPT_PATH=/weights/complexa AF2_DIR="$PWD/weights/af2"
apptainer exec --bind "$PWD/weights":/weights/complexa complexa-kit.sif python -P -m complexa_opt.weights /weights/complexa
```

Then type `kit` instead of `bash run.sh`, with an [absolute path](../INSTALL.md#apptainer) for `--input`. Repeat the `unset`, `kit()` and `export` lines in each new shell or job.

## Variables

Set `LOCAL_CODE_PATH` to the folder of the original's code, `CKPT_PATH` to its weights, and `AF2_DIR` to AlphaFold2's weights. For your own checkpoint, leave `CKPT_PATH` alone, pass `++ckpt_path=/full/path/to/folder ++ckpt_name=my.ckpt`, and [check your results](../INSTALL.md#checking-your-results). Check them too if you edit the model's code or add hooks, since our kit can miss those changes.

If scoring runs out of GPU memory, try `export XLA_PYTHON_CLIENT_ALLOCATOR=platform`.

With `++gen_njobs=N` above 1 and no `--job-id`, the jobs run on GPUs 0 to N-1, whatever `CUDA_VISIBLE_DEVICES` says.

## Stock exceptions

No original file is modified. We leave out one third-party executable, `src/proteinfoundation/result_analysis/sc`. To score shape complementarity, get that tool as the original's README describes, and export `SC_EXEC=/full/path/to/sc`.
