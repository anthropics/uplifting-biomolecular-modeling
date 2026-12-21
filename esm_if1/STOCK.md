# ESM-IF1: versions and other ways to install

## Pin

`stock/` contains an unmodified archive of [`fair-esm`](https://github.com/facebookresearch/esm) 2.0.1 (commit `2b369911`), which is under the MIT license. `run.sh install --weights` downloads `esm_if1_gvp4_t16_142M_UR50.pt` from Meta, and checks it against the checksum in `stock/PINS.json`.

## Stack

The kit uses Python 3.11, PyTorch 2.4 and CUDA 12.1. All versions are in `environment/requirements.lock`.

### Install without Docker

You need [uv](../INSTALL.md#without-docker), but no CUDA toolkit. Unless you have uv 0.13.4 or newer, install it:

```bash
mkdir -p -m 700 ~/.cache
f=$(mktemp) && \
  curl -LsSf -o "$f" https://astral.sh/uv/0.13.4/install.sh && \
  echo "1f5390d273b0158bd5eaa3527ae049f3667baa881abb1e7c883dd637d84432f9  $f" | sha256sum -c - && \
  sh "$f" && rm -f "$f" && export PATH="$HOME/.local/bin:$PATH"
```

Run this from `esm_if1/`:

```bash
uv venv --seed --managed-python --python 3.11 ~/venvs/esm_if1
source ~/venvs/esm_if1/bin/activate
tmp=$(mktemp) && grep -v -E '^(#|fair-esm @)' environment/requirements.lock > "$tmp" && python -m pip install --no-deps -r "$tmp"
python -m pip install --no-deps stock/fair-esm-2b369911.tar.gz
bash run.sh install --weights ~/weights/esm_if1
export ESM_IF1_WEIGHTS=~/weights/esm_if1/esm_if1_gvp4_t16_142M_UR50.pt
```

Then follow [Run](README.md#run) from `esm_if1/`, with your own folder in place of `/inputs`. Repeat the `source` and `export` lines in each new shell or job.

### Install with Apptainer

On a machine with [Docker and Apptainer](../INSTALL.md#apptainer), [build the image](README.md#setup) and convert it:

```bash
apptainer build esm_if1-kit.sif esm_if1/environment/apptainer.def
```

Copy that file to your cluster, and run this next to it:

```bash
mkdir -p weights inputs out
unset CC CXX CUDA_HOME CUDA_PATH
kit() { apptainer run --nv --bind "$PWD/weights":/weights --bind "$PWD/inputs":/inputs --bind "$PWD/out":/kit/esm_if1/out esm_if1-kit.sif "$@"; }
export ESM_IF1_WEIGHTS=/weights/esm_if1/esm_if1_gvp4_t16_142M_UR50.pt
kit install --weights /weights/esm_if1
```

Then follow [Run](README.md#run), typing `kit` in place of `bash run.sh`. Repeat the `unset`, `kit()` and `export` lines in each new shell or job. To unpack the example, use:

```bash
apptainer exec --bind "$PWD/out":/kit/esm_if1/out esm_if1-kit.sif \
  tar -xzf /kit/esm_if1/stock/fair-esm-2b369911.tar.gz -C /kit/esm_if1/out --strip-components=3 examples/inverse_folding/data/5YH2.pdb
```

## Variables

`ESM_IF1_WEIGHTS` is the checkpoint file to load, which can be your own. If it isn't set, the kit uses the one in PyTorch's cache, or downloads Meta's.

## Scoring

In Docker or a virtual environment, you can score designs with the original's script, which isn't sped up. Use the same `--chain` and `--multichain-backbone` as for design. A score closer to 0 is better.

```bash
hub=$(mktemp -d) && mkdir -p "$hub/hub/checkpoints" &&
  ln -s "$ESM_IF1_WEIGHTS" "$hub/hub/checkpoints/esm_if1_gvp4_t16_142M_UR50.pt"
tar -xzf stock/fair-esm-2b369911.tar.gz -C "$hub" --strip-components=2 examples/inverse_folding
TORCH_HOME="$hub" python "$hub/score_log_likelihoods.py" out/5YH2.pdb \
  out/example/seqs/5YH2.fasta --chain C --outpath out/example/scores.csv
```
