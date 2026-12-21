# Caliby: versions and other ways to install

## Pin

`stock/` contains unmodified parts of three repositories, as listed in `stock/PINS.json`.

| Package | Version | Commit | License |
|---|---|---|---|
| [Caliby](https://github.com/ProteinDesignLab/caliby) | 0.1 | `41d31560` | Apache 2.0 |
| [atomworks-caliby](https://github.com/richardshuai/atomworks-caliby) | 1.0.0 | `ea2c998a` | BSD 3-Clause |
| [Protpardelle-1c](https://github.com/ProteinDesignLab/protpardelle-1c) | 1.3.2 | `7962da09` | MIT |

### Weights

`run.sh install --weights` downloads the Caliby, SolubleCaliby and Protpardelle-1c weights from [Hugging Face](https://huggingface.co/ProteinDesignLab/caliby-weights), and verifies their checksums. They are under the Apache 2.0 license there, and Protpardelle-1c's are [also published](https://zenodo.org/records/16817230) under CC BY 4.0. The download also includes ProteinMPNN's weights.

## Stack

The kit uses Python 3.12, PyTorch 2.6 and CUDA 12.4. All versions are in `environment/requirements.lock`.

### Install without Docker

You need [uv](../INSTALL.md#without-docker), but no CUDA toolkit. The install needs gcc, and later runs are slower without it. Run this from `caliby/`:

```bash
uv venv --seed --managed-python --python 3.12.10 ~/venvs/caliby-kit
source ~/venvs/caliby-kit/bin/activate
t=$(mktemp) && grep -v -E '^#|^pip==| @ git\+' environment/requirements.lock > "$t" && python -m pip install --no-deps -r "$t"
python -m pip install --no-deps stock/atomworks-caliby-ea2c998a.tar.gz stock/protpardelle-1c-7962da09.tar.gz stock/caliby-41d31560.tar.gz
export MODEL_PARAMS_DIR="$HOME/weights/caliby" PYTHONHASHSEED=0
bash run.sh install --weights "$MODEL_PARAMS_DIR"
```

Then continue with [Run](README.md#run), replacing `/inputs` with your own folder. Repeat the `source` and `export` lines in each new shell or job.

### Install with Apptainer

On a machine with [Docker and Apptainer](../INSTALL.md#apptainer), [build the image](README.md#setup) and convert it:

```bash
apptainer build caliby-kit.sif caliby/environment/apptainer.def
```

Copy `caliby-kit.sif` to your cluster, and run this next to it:

```bash
mkdir -p weights inputs out
mkdir -p -m 700 cache cache/jit
unset CC CXX CUDA_HOME CUDA_PATH
kit() {
  apptainer run --nv --bind "$PWD/weights":/weights/caliby --bind "$PWD/cache":/cache \
    --bind "$PWD/inputs":/inputs --bind "$PWD/out":/kit/caliby/out caliby-kit.sif "$@"
}
export MODEL_PARAMS_DIR=/weights/caliby MODEL_OPT_JIT_ROOT=/cache/jit
kit install --weights /weights/caliby
```

Then continue with [Run](README.md#run), typing `kit` in place of `bash run.sh`. Repeat the `unset`, `kit()` and `export` lines in each new shell or job.

## Variables

`MODEL_PARAMS_DIR` must point to the weights folder. `MODEL_OPT_JIT_ROOT` optionally sets the [compile cache](../INSTALL.md#compile-cache).

## Differences from the original

If a protein chain contains an unknown residue (`UNK`), use `fast`. It indexes the atoms after that residue differently, so its designs differ from the original's. In `fast`, `run.sh design` also accepts a numeric `pdb_key`, such as 0001.

## Preparing your files

Residues need coordinates and standard names (MET, not MSE), in `ATOM` records. Others may be left out without a warning. Renumber any chain that has insertion codes.

Chain letters sometimes change, for example when Caliby builds an mmCIF file's full complex. If fixed residues changed, rerun on the files in the output's `cleaned/` folder, with a new `--out_dir`. Use their chain letters and residue numbers.

In Python, list your input structure first in each ensemble, or fixed residues can change. A job that runs as `off` may not warn you about mistakes in your constraints.

## Origins

<details>
<summary>How parts of our code were built (mostly from the docs of our September release)</summary>

This note is about `opt/forward/model_overlay/fast/`.

- `CALIBY_X_LCP` (replaces `chroma/layers/complexity.py`) — the low-complexity penalty's entropy lines as one fused Triton kernel, float32, bitwise equal to the lines it replaces on compute capability 8.0 and 9.0 (its divisions never enter the subnormal range where `tl.div_rn` and torch's float32 division differ); compiled at first call, cached under `TRITON_CACHE_DIR`; launch geometry fixed (`_X_LCP_GEOMETRY`).

</details>
