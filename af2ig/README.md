# AF2 initial guess

This kit speeds up AF2 initial guess from [dl_binder_design](https://github.com/nrbennet/dl_binder_design), which scores designed binders by predicting their complexes with AlphaFold2. It uses the original weights, and doesn't need PyRosetta. In [our September 2026 benchmarks](https://doi.org/10.64898/2026.11.29.770035) on an H100, the model ran about 5.0× faster than the original, not counting startup and most data handling.

## Setup

You need Linux, [Docker](../INSTALL.md#docker), and an NVIDIA GPU with driver 550 or newer (580 recommended). You can also [install without Docker](STOCK.md#install-without-docker). Either way, the kit installs its own [patched copy](STOCK.md#differences-from-the-original) of dl_binder_design.

From the top of this repository, build the image and open a shell in it:

```bash
docker build -f af2ig/environment/Dockerfile -t af2ig-kit:dev .
mkdir -p inputs
docker run --rm -it --gpus all \
  -v /weights/af2ig:/weights/af2ig -e AF2_PARAMS=/weights/af2ig \
  -v "$PWD/cache":/cache -e MODEL_OPT_JIT_ROOT=/cache/jit \
  -v "$PWD/inputs":/inputs -v "$PWD/out":/kit/af2ig/out \
  af2ig-kit:dev bash
```

In that shell, download the weights (5.6 GB). They are saved to `/weights/af2ig` on your machine, so you only do this once.

```bash
bash run.sh install --weights /weights/af2ig
```

## Run

To check the install, score the original's 40 example designs. Set `--config` to `h100`, `h200` or `a100` for [your GPU](../INSTALL.md#gpus).

```bash
bash run.sh pred --config h100 --out out/example \
  --pdbdir dl_binder_design/examples/inputs/proteinmpnn_output_pdbs
```

This writes the predicted complexes to `out/example/pdbs/`, and their scores to `out/example/out.sc`. A lower `pae_interaction` is better, and about 12 of these designs should score below 10.

Like the original, the kit compiles the model for each complex length. That takes a few minutes per length, so allow about 20 minutes for the example. Later runs at the same lengths are much faster.

### Your own designs

Put one PDB file per complex in the `inputs/` folder that you made. The binder must be the first chain in the file, and all later chains count as the target. Each chain needs its own ID. Include the target's side chains if you have them.

```bash
bash run.sh pred --config h100 --out out/designs --pdbdir /inputs
```

A rerun skips designs already tried in that `--out` folder, even if they failed or you changed the files or options. Give each parallel job its own folder. In Docker, keep `--out` under `out/`, or you lose the results when you exit.

`pred` replaces the original's `predict.py`. To pass that script's options, put them after `--`, as in `-- -recycle 5`.

## Modes

Choose one with `--mode`.

| Mode | What it does |
|---|---|
| `fast` (default) | Runs fastest, with slightly less precise scores, so a borderline design can cross your cutoff |
| `exact` | Speeds up only startup and data handling, and the model itself can run up to 9% slower. It [matches `off`](../INSTALL.md#reproducing-the-original) if you add `--det 1` to both runs. |
| `big` | Can help if `fast` runs out of GPU memory |
| `off` | Runs without our optimizations |

## Notes

- Rosetta silent files aren't supported.
- Keep `-recycle` at 1 or more. At 0, the model doesn't use your structure as its initial guess. The original does the same.
- Where side chains are missing or have all-zero coordinates, every mode builds them without PyRosetta, so scores can be higher or lower than the original's.
- Results for very large complexes may be unreliable.

## License

Our code and the AlphaFold2 code are under the Apache 2.0 license, dl_binder_design is under MIT, and DeepMind's weights are under CC BY 4.0 (see the [third-party notices](THIRD_PARTY_NOTICES.md)).
