# ProGen2: versions and other ways to install

## Pin

`stock/` contains an unmodified copy of [ProGen2](https://github.com/salesforce/progen) (commit `c27a419c`, [BSD 3-Clause license](THIRD_PARTY_NOTICES.md)).

## Weights

`run.sh install --weights` downloads [Salesforce's weights](stock/src/progen2/README.md#models), and checks them against the checksums in `stock/PINS.json`. Without `--model`, it downloads all seven models (28 GB).

## Stack

The kit uses Python 3.12, PyTorch 2.8, CUDA 12.8 and `transformers` 4.57.6. You can install it on a login node, without a GPU.

### Install without Docker

Install [uv](../INSTALL.md#without-docker), then run these commands in `progen2/`. You need all of them, even if you already have the weights.

```bash
uv venv --seed --managed-python --python 3.12 ~/venvs/progen2-kit
source ~/venvs/progen2-kit/bin/activate
python -m pip install --no-deps -r environment/requirements.lock
export PROGEN2_WEIGHTS=~/weights/progen2
bash run.sh install --weights "$PROGEN2_WEIGHTS" --model progen2-large
```

Then continue with [Run](README.md#run), using your own input paths. In each new shell or job, go to `progen2/` and repeat the `source` and `export` lines.

### Install with Apptainer

On a machine with [Docker and Apptainer](../INSTALL.md#apptainer), [build the image](README.md#setup). Then convert it, from the top of this repository:

```bash
apptainer build progen2-kit.sif progen2/environment/apptainer.def
```

Copy `progen2-kit.sif` to your cluster, and run these commands in the same folder. Then type `kit` in place of `bash run.sh`, and give your inputs as absolute paths.

```bash
mkdir -p weights out
kit() { apptainer run --nv --bind "$PWD/weights":/weights --bind "$PWD/out":/kit/progen2/out --env PROGEN2_WEIGHTS=/weights progen2-kit.sif "$@"; }
kit install --weights /weights --model progen2-large
```

Repeat the `kit()` line in each new shell or job.

## Variables

Set `PROGEN2_WEIGHTS` to a weights folder that only you can write to. It can be the original's `checkpoints/`. Each model has a subfolder there, such as `progen2-large/`, that contains `config.json` and `pytorch_model.bin`.

For your own weights, point `PROGEN2_WEIGHTS` at a new folder with the same layout, and pass `--sanity false`. A `model.safetensors` from `save_pretrained` also works.

With Docker or Apptainer, just replace the first path after `-v` or `--bind` with your folder.

Leave `PROGEN2_RUN_DIR` unset, or point it at an empty, private folder.

## Stock exceptions (differences from the original)

ProGen2 asks for PyTorch 1.9, `transformers` 4.16.2 and `tokenizers` 0.10.3. Both modes run on newer versions, and a small wrapper adapts the model to them. The newer PyTorch rounds slightly differently, which can change the samples for a given seed. Your prompt must also be shorter than `--max-length`.
