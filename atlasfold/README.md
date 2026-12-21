# AtlasFold

This kit speeds up [AtlasFold](https://github.com/SeonghwanSeo/atlasfold) 1.0.0, which predicts the structures of proteins and protein complexes from their sequences alone. It uses the [original weights](STOCK.md#pin) and file formats. In [our September 2026 benchmarks](https://doi.org/10.64898/2026.11.29.770035) on an H100, the multimer model ran about 2.8× faster than the original, not counting startup and most data handling. For inputs under about 400 residues, like the example below, each fold can be slower with the kit.

## Setup

You need Linux, [uv](../INSTALL.md#without-docker), gcc, and an NVIDIA GPU with driver 570 or newer (580 for full speed). This kit doesn't use Docker.

From the top of this repository, create an environment (on an A100, skip the last line):

```bash
cd atlasfold
uv venv --seed --managed-python --python 3.11 ~/venvs/atlasfold
source ~/venvs/atlasfold/bin/activate
pip install torch==2.7.1 --index-url https://download.pytorch.org/whl/cu128
pip install cuequivariance-torch==0.10.0 cuequivariance-ops-torch-cu12==0.10.0 \
  numpy==1.26.4 scipy==1.17.1 einops==0.8.0 gemmi==0.7.5 omegaconf==2.3.0 \
  numba==0.61.0 huggingface_hub==0.36.2
pip install --no-deps nvidia-cublas-cu12==12.9.3.13
```

Then download the weights (8 GB) and install the kit:

```bash
export ATLASFOLD_WEIGHTS_DIR="$HOME/weights/atlasfold"
for r in atlaslm-3b-base atlasfold-260703 atlasfold-m-260725; do
  HF_HUB_DISABLE_TELEMETRY=1 hf download "SeonghwanSeo/$r" --local-dir "$ATLASFOLD_WEIGHTS_DIR/$r"
done
pip install -e ../common/opt_core
bash run.sh install --weights "$ATLASFOLD_WEIGHTS_DIR"
```

Repeat the `cd`, `source` and `export` lines in each new shell. Each job needs gcc, but no internet connection.

## Run

Fold the example, barnase bound to barstar. Set `--config` to `h100`, `h200` or `a100` for [your GPU](../INSTALL.md#gpus). (`b300` needs a CUDA 13 environment, which the steps above don't create.)

```bash
bash run.sh pred --config h100 --mode fast -- multimer --input-fasta examples/complex.fasta --out-dir out
```

This writes five structures to `out/barnase_barstar/`. The best is copied to `*_ranked_model.cif`, and the confidence scores are in `*_summary.csv`. Expect an `avg_plddt` of about 98.

### Your own inputs

Write a FASTA file with one record per complex, and `:` between its chains. For single chains, as in `examples/monomer.fasta`, use `monomer` in place of `multimer`.

Everything after `--` goes to the original `atlasfold` command, so [its options](stock/src/docs/inference.md) work too, such as `--seed 1 2 3`. Records that are already finished in `--out-dir` are skipped unless you add `--overwrite`.

### Your own scripts

Put `ATLASFOLD_OPT=fast` (or another mode) in front of your command. Scripts download the weights again unless you pass the `.pth` files to `load_model()` as `model_path` and `lm_path`.

```bash
ATLASFOLD_OPT=fast python your_script.py
```

## Modes

Choose one with `--mode`, before the `--`. If you leave it out, you get no speedup.

| Mode | What it does |
|---|---|
| `fast` | Runs fastest, with small numerical differences |
| `exact` | Runs slower than `fast`, and is designed to [match the original](../INSTALL.md#reproducing-the-original). To compare it with `off`, add `--det 1` (repeatable results) before the `--` in both runs. |
| `big` | Uses less GPU memory, for large inputs |
| `off` (default) | Runs the original code |

## Notes

- Inspect very large predictions, since they can be wrong.
- On very large inputs, `exact` avoids a PyTorch issue, so it can differ from the original.

## License

Our code is under the Apache 2.0 license. AtlasFold's code and weights are under the MIT license (see the [third-party notices](THIRD_PARTY_NOTICES.md)).
